"""Experiment runner: isolation, event logging, resume, and validity gates.

One (case, condition) run = one workspace dir + one events JSONL file. The events
file is the single source of truth consumed by `analysis/`; a `done` record marks
completion and enables resume.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from . import deploy
from .browser import BrowserWorker
from .config import AGENTIC_MAX_ITERS, DEV_MAX_ITERS, JUDGE, RUNS_DIR, Combo, oc_steps
from .dev_agents import APIDevAgent, OpenCodeDevAgent
from .llm import LLMClient, Usage
from .oc_conditions import mode as oc_mode
from .strategies import STRATEGIES, Evaluator, app_health_outcome, oc_session
from .tester import run_test

log = logging.getLogger("tddev.runner")

_worker_local = threading.local()


def _browser() -> BrowserWorker:
    if getattr(_worker_local, "browser", None) is None:
        _worker_local.browser = BrowserWorker()
    return _worker_local.browser


class Events:
    """Append-only JSONL event stream for one (case, condition) run."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(path, "a")

    def log(self, kind: str, **fields) -> None:
        rec = {"t": round(time.time(), 3), "kind": kind, **fields}
        self._f.write(json.dumps(rec) + "\n")
        self._f.flush()

    def close(self) -> None:
        self._f.close()


def _is_done(events_path: Path) -> bool:
    """A cell is complete if its log contains a `done` record. Post-hoc analysis
    (e.g. re-run finals) may legitimately append events after it, so scan all
    lines rather than only the last one."""
    if not events_path.exists():
        return False
    for line in reversed(events_path.read_text().strip().splitlines()):
        try:
            if json.loads(line).get("kind") == "done":
                return True
        except json.JSONDecodeError:
            continue
    return False


@dataclass
class RunSpec:
    combo: Combo
    case: dict           # {id, instruction, test_cases: [...]}
    condition: str
    run_dir: Path
    defer_oracle: bool = False

    @property
    def dev_tcs(self) -> list[dict]:
        """The suite the DEVELOPER targets (implement/fix prompts + loop feedback).

        Normally the converted WebGen suite; `--testgen single` replaces it with a
        generated suite (`dev_test_cases`). The scored final always runs on
        `gt_test_cases`, so runs stay comparable on one fixed yardstick either way.
        """
        return spec_dev_tcs(self.case)


def spec_dev_tcs(case: dict) -> list[dict]:
    # load_webgen already refuses cases without a converted suite, so an empty
    # fallback here only ever shows up in tests that build bare case stubs.
    return case.get("dev_test_cases") or case.get("test_cases") or []


def run_case_condition(spec: RunSpec) -> str:
    """Execute one (case, condition). Returns 'done' | 'skipped' | 'crashed'."""
    cid, cond = spec.case["id"], spec.condition
    events_path = spec.run_dir / "events" / f"{cid}_{cond}.jsonl"
    if _is_done(events_path):
        return "skipped"
    if events_path.exists():  # partial run: preserve its history (crashes, tokens)
        n = 0
        while Path(f"{events_path}.{n}.superseded").exists():
            n += 1
        events_path.rename(f"{events_path}.{n}.superseded")

    workspace = spec.run_dir / "workspaces" / f"{cid}_{cond}"
    if workspace.exists():
        shutil.rmtree(workspace)
    workspace.mkdir(parents=True)

    events = Events(events_path)
    usage = Usage()
    events.log("start", case=cid, condition=cond, combo=spec.combo.name,
               model=spec.combo.model, n_tcs=len(spec.dev_tcs))
    cleanup = None
    try:
        agent = _make_agent(spec, workspace, usage, events)
        cleanup = getattr(agent, "_tdd_cleanup", None)
        # In-loop feedback tester = combination backbone (part of the system under
        # test), or an explicit feedback model for hybrid combos. The single scored
        # `final` evaluation = pinned judge (uniform oracle) either way.
        feedback_llm = LLMClient(spec.combo.fb_provider, spec.combo.fb_model, usage,
                                 phase="tester_feedback")
        judge_llm = LLMClient(JUDGE["provider"], JUDGE["model"], usage, phase="tester_final")
        evaluator = Evaluator(workspace, feedback_llm, judge_llm, _browser(), events,
                              gt_test_cases=spec.case.get("gt_test_cases"),
                              defer_oracle=spec.defer_oracle)
        # OpenCode drives every condition in ONE autonomous session; the strategy lives
        # inside it, shaped by the MCP feedback tools (see tddev/oc_conditions.py).
        strategy = oc_session if spec.combo.agent_kind == "opencode" else STRATEGIES[cond]
        try:
            strategy(agent, evaluator, spec.dev_tcs)
        finally:
            if cleanup:  # stop any agent-side server left running (e.g. loop cap mid-TDD)
                cleanup()
        _ingest_mcp_calls(workspace, events, usage)
        flags = getattr(agent, "flags", [])
        events.log("done", tokens=usage.by_phase, flags=flags)
        return "done"
    except Exception as e:  # noqa: BLE001 — recorded, never silently dropped
        log.exception("run crashed: case=%s cond=%s", cid, cond)
        # Ingest before recording the crash: on the OpenCode path the MCP audit file is
        # the cell's ONLY record of what the agent was told and what it spent, and a
        # crashed session would otherwise be scored with no trace at all.
        _ingest_mcp_calls(workspace, events, usage)
        events.log("crashed", error=f"{type(e).__name__}: {e}", tokens=usage.by_phase)
        return "crashed"
    finally:
        events.close()


def _ingest_mcp_calls(workspace: Path, events: Events, usage: Usage | None = None) -> None:
    """Fold the MCP server's audit file into the event log.

    On the OpenCode path that server owns the loop, so its records ARE the cell's
    loop-tier history: `test_eval` per evaluation plus the feature lifecycle. They use
    the same schema `Evaluator` writes, so this is a verbatim re-emit and `analysis/`
    cannot tell the two agent paths apart.

    The server also runs as a separate process, so its token usage arrives here as data
    rather than in the shared Usage object. The LAST record carries the cumulative
    totals; folding them in keeps the agent-side tester's cost visible instead of
    reporting only the dev agent's share.
    """
    f = workspace / ".tddev_mcp_calls.jsonl"
    if not f.exists():
        return
    last_tokens: dict = {}
    for line in f.read_text().splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("tokens"):
            last_tokens = rec["tokens"]
        rec.pop("tokens", None)
        # the MCP timestamp is kept under its own key: the manipulation checks need
        # when the agent tested, not when the runner happened to read the file.
        rec["t_mcp"] = rec.pop("t", None)
        events.log(rec.pop("kind", "agent_tool"), **rec)
    if usage is not None:
        # Merge the subprocess's own per-phase totals. `Usage.record` counts ONE call,
        # which flattened 147 tester calls to 1 — the tokens were right, the call counts
        # were not, and calls are what cost-per-call comparisons are built on.
        for phase, v in last_tokens.items():
            slot = usage.by_phase.setdefault(f"mcp_{phase}",
                                             {"input": 0, "output": 0, "calls": 0})
            for key in ("input", "output", "calls"):
                slot[key] += v.get(key, 0)


def _make_agent(spec: RunSpec, workspace: Path, usage: Usage, events: Events):
    combo, cond = spec.combo, spec.condition
    instruction = spec.case["instruction"]
    if combo.agent_kind == "apidev":
        # 16k output so large single-file writes don't get clipped into chunked retries
        llm = LLMClient(combo.provider, combo.model, usage, phase="dev", max_tokens=16384)
        tdd_tools = _make_tdd_tools(spec, workspace, usage, events) if cond == "C" else None
        # Non-TDD is ONE call that must build the whole app, so it gets the same headroom
        # as Agentic-TDD; A and B keep the per-call cap because they get K attempts.
        # (D has never hit the old 30 cap in 55 measured cells, so this only removes a
        # ceiling that could otherwise be mistaken for a limit on the baseline.)
        iters = AGENTIC_MAX_ITERS if cond == "D" else DEV_MAX_ITERS
        agent = APIDevAgent(llm, workspace, instruction, tdd_tools=tdd_tools, max_iters=iters)
        if tdd_tools:
            agent._tdd_cleanup = tdd_tools["stop_app"]
        return agent
    # A, B and C all get acceptance-test tools; only the Non-TDD baseline has none, and
    # its guarantee is that the server is never spawned.
    mcp_config = _mcp_config(spec, workspace) if oc_mode(cond) else None
    return OpenCodeDevAgent(combo.provider, combo.model, workspace, instruction,
                            mcp_config=mcp_config, usage=usage, condition=cond,
                            max_steps=oc_steps(cond, len(spec.dev_tcs)))


def _make_tdd_tools(spec: RunSpec, workspace: Path, usage: Usage, events: Events) -> dict:
    """In-process deploy/test tools for APIDevAgent under Agentic-TDD.
    Agent-side test runs are logged with phase=agent_side and are NOT scored."""
    state: dict = {"app": None}
    # same feedback model as A/B, so a hybrid is consistent across all conditions
    tester_llm = LLMClient(spec.combo.fb_provider, spec.combo.fb_model, usage,
                           phase="tester_agent_side")

    def start_app() -> str:
        if state["app"]:  # always redeploy so the agent's code edits take effect
            state["app"].stop()
            state["app"] = None
        try:
            state["app"] = deploy.start(workspace)
            events.log("agent_tool", tool="start_app", ok=True)
            return json.dumps({"url": state["app"].url})
        except deploy.DeployError as e:
            events.log("agent_tool", tool="start_app", ok=False)
            return f"start_app failed: {e.report}"

    def run_tests() -> str:
        app = state["app"]
        if not app:
            return "error: app is not running — call start_app first"
        results = []
        for tc in spec.dev_tcs:
            # An app that died is an APP failure, not a harness failure — same
            # classification A/B use, so C's feedback points at the real bug.
            crash = app_health_outcome(app, tc["test_id"])
            if crash:
                results.append({"test_id": crash.test_id, "verdict": "fail",
                                "report": crash.report})
                continue
            out = run_test(tester_llm, _browser(), tc, app.url)
            if out.is_error:  # same retry-once policy as the harness evaluator
                crash = app_health_outcome(app, tc["test_id"])
                out = crash or run_test(tester_llm, _browser(), tc, app.url)
            if out.is_error:
                results.append({"test_id": out.test_id, "verdict": "error", "report":
                                f"testing infrastructure issue ({out.error_cause}), not an "
                                "app failure — you may run_tests again"})
            else:
                results.append({"test_id": out.test_id, "verdict": out.verdict,
                                "report": out.report})
        events.log("agent_tool", tool="run_tests",
                   verdicts={r["test_id"]: r["verdict"] for r in results})
        return json.dumps({"results": results})

    def stop_app() -> str:
        if state["app"]:
            state["app"].stop()
            state["app"] = None
        events.log("agent_tool", tool="stop_app", ok=True)
        return "stopped"

    return {"start_app": start_app, "run_tests": run_tests, "stop_app": stop_app}


def _mcp_config(spec: RunSpec, workspace: Path) -> dict:
    """MCP server config injected into OpenCode for the conditions that get test tools.

    `--mode` is what makes A and B different experiments: the server decides whether a
    run_tests call reveals the whole suite or the current feature plus its regressions,
    and refuses once the attempt budget is spent.
    """
    import sys
    tests_file = workspace / ".tddev_tests.json"
    tests_file.write_text(json.dumps(spec.dev_tcs))
    # Effectively no MCP timeout (24h). A run_tests batch drives a browser through every
    # test case; any finite limit reports a batch that later COMPLETES as an error, and
    # the agent re-queues duplicate work it has already paid for. Testing is bounded by
    # the tester's own iteration budget, not by elapsed time.
    return {"tdd_tools": {"type": "local", "enabled": True, "timeout": 86_400_000, "command": [
        sys.executable, "-m", "tddev.mcp_server",
        "--project-dir", str(workspace), "--tests-file", str(tests_file),
        # the loop-feedback model, matching the APIDev path: under a hybrid combo the
        # two agent arms must not test with different models.
        "--provider", spec.combo.fb_provider, "--model", spec.combo.fb_model,
        "--mode", oc_mode(spec.condition)]}}


# -- top-level entry ----------------------------------------------------------


def _acquire_lock(run_dir: Path) -> Path:
    """Take the run directory's lock, reclaiming it if its owner is gone.

    The lock records the owning PID, because a run killed with SIGKILL cannot release
    it and recovering should not require deleting a file by hand. Teardown is installed
    here too: SIGTERM terminates outright, so on `pkill` neither the caller's `finally`
    nor atexit runs — which left both the lock and every deployed app behind.
    """
    lock = run_dir / ".lock"
    if lock.exists():
        owner = lock.read_text().strip()
        first = owner.split()[0] if owner.split() else ""
        if first.isdigit() and _pid_alive(int(first)):
            raise RuntimeError(f"{run_dir} is locked by a LIVE process ({owner})")
        log.warning("taking over stale lock from a dead process (%s)", owner or "unknown")
    lock.write_text(f"{os.getpid()} {time.strftime('%Y-%m-%dT%H:%M:%S')}")
    deploy.install_teardown(also=lambda: lock.unlink(missing_ok=True))
    return lock


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def run_experiment(combo_name: str, cases: list[dict], conditions: list[str],
                   run_id: str, workers: int = 4, defer_oracle: bool = False) -> Path:
    combo = Combo.resolve(combo_name)
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    lock = _acquire_lock(run_dir)
    try:
        # inside the try: a manifest-validation failure (wrong combo, changed
        # commit/K/caps) must still release the lock, or the next attempt fails
        # with a misleading "locked by another process" instead of the real reason.
        _write_manifest(run_dir, combo_name, combo, cases, conditions, workers)
        specs = [RunSpec(combo, case, cond, run_dir, defer_oracle)
                 for case in cases for cond in conditions]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_run_logged, specs))
        summary = {s.case["id"] + "_" + s.condition: r
                   for s, r in zip(specs, results, strict=True)}
        log.info("run %s finished: %s", run_id, summary)
        return run_dir
    finally:
        lock.unlink(missing_ok=True)


def _write_manifest(run_dir: Path, combo_name: str, combo: Combo, cases: list[dict],
                    conditions: list[str], workers: int) -> None:
    """Provenance-bearing manifest; resume validates identity instead of clobbering."""
    import platform
    import subprocess
    from importlib import metadata

    from .config import AGENTIC_MAX_ITERS, DEV_MAX_ITERS, MAX_ATTEMPTS, SEED

    mf = run_dir / "manifest.json"
    identity = {"combo": combo_name, "model": combo.model, "provider": combo.provider,
                "feedback_model": combo.fb_model}
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                cwd=Path(__file__).parent.parent, capture_output=True,
                                text=True, timeout=10).stdout.strip() or "?"
    except Exception:  # noqa: BLE001
        commit = "?"
    # Everything that changes what a number MEANS. Resuming across a change to any
    # of these would silently blend harness versions into one directory and relabel
    # the old cells with the new commit, so it is refused outright.
    # The developer-facing suite is part of the measurement: a run that regenerated its
    # suites on resume would compare against a different target than the cells already
    # in the directory. Hash pins the exact suites, not just the mode.
    dev_suites = {c["id"]: spec_dev_tcs(c) for c in cases}
    if combo.agent_kind == "opencode":
        # The CLI is a material dependency: its agent/permission/provider config keys
        # are version-specific, so a version change can silently alter what was run.
        try:
            measurement_extra = {"opencode": subprocess.run(
                ["opencode", "--version"], capture_output=True, text=True,
                timeout=15).stdout.strip() or "?"}
        except Exception:  # noqa: BLE001
            measurement_extra = {"opencode": "?"}
    else:
        measurement_extra = {}
    measurement = {**measurement_extra,
                   "commit": commit, "temperature": 0, "seed": SEED, "K": MAX_ATTEMPTS,
                   "dev_max_iters": DEV_MAX_ITERS, "agentic_max_iters": AGENTIC_MAX_ITERS,
                   "judge": JUDGE,
                   "dev_suite_sha": hashlib.sha256(
                       json.dumps(dev_suites, sort_keys=True).encode()).hexdigest()[:12]}
    resumes: list[str] = []
    cases_all = [c["id"] for c in cases]
    conditions_all = list(conditions)
    if mf.exists():
        prev = json.loads(mf.read_text())
        for key, want in identity.items():
            if prev.get(key) is not None and prev[key] != want:
                raise RuntimeError(f"resume mismatch: manifest has {key}={prev[key]!r}, "
                                   f"this run uses {want!r} — wrong run dir?")
        for key, want in measurement.items():
            got = prev.get("provenance", {}).get(key)
            if got is not None and got != want:
                raise RuntimeError(
                    f"resume refused: {key}={got!r} in the manifest, {want!r} now. "
                    f"Completed cells were measured under the old setting; resuming would "
                    f"mix harness versions in one run dir and relabel them. Use a NEW --run-id.")
        resumes = prev.get("resumes", []) + [time.strftime("%Y-%m-%dT%H:%M:%S")]
        # a resume EXTENDS the run: completeness expectations are the union, never narrowed
        cases_all = prev.get("cases", []) + [c for c in cases_all if c not in prev.get("cases", [])]
        conditions_all = prev.get("conditions", []) + [c for c in conditions_all
                                                       if c not in prev.get("conditions", [])]

    def _v(pkg: str) -> str:
        try:
            return metadata.version(pkg)
        except Exception:  # noqa: BLE001
            return "?"

    mf.write_text(json.dumps({
        "combo": combo_name, "conditions": conditions_all, "cases": cases_all,
        "model": combo.model, "provider": combo.provider, "workers": workers,
        "feedback_model": combo.fb_model,
        "resumes": resumes,
        "dev_suites": dev_suites,   # exactly what the developer was asked to satisfy

        "provenance": {**measurement,
                       "python": platform.python_version(),
                       "deps": {p: _v(p) for p in ("anthropic", "openai", "playwright", "mcp")}},
    }, indent=2))


def _run_logged(spec: RunSpec) -> str:
    t0 = time.time()
    log.info("START %s %s %s", spec.combo.name, spec.case["id"], spec.condition)
    status = run_case_condition(spec)
    log.info("END   %s %s %s -> %s (%.0fs)", spec.combo.name, spec.case["id"],
             spec.condition, status, time.time() - t0)
    return status
