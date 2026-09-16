"""OpenCode path: combo resolution, failure propagation, generated config, MCP tokens.

None of this was covered before, and every case here corresponds to a defect that
silently corrupted results rather than producing an error.
"""
import json
import subprocess
import tempfile
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tddev.config import NO_THINKING_MODELS, Combo
from tddev.dev_agents import OpenCodeDevAgent
from tddev.llm import Usage


class FakePopen:
    """Stands in for the opencode CLI. `_spawn` uses Popen (not run) so a timeout can
    kill the whole process group, so tests intercept at that seam."""

    seen: list = []

    def __init__(self, args, **kw):
        self.args, self.returncode = args, FakePopen.returncode
        self.pid = 4242
        # Record only `opencode run ...`; the agent also shells out to lsof when it
        # sweeps for strays, and that would otherwise show up as a CLI invocation.
        if len(args) > 1 and args[1] == "run":
            FakePopen.seen.append({"args": args, "env": kw.get("env", {}),
                                   "cwd": kw.get("cwd"),
                                   "new_session": kw.get("start_new_session")})

    def communicate(self, timeout=None):
        if FakePopen.raises:
            raise subprocess.TimeoutExpired(self.args, timeout or 0)
        return FakePopen.stdout, ""

    # subprocess.run() drives Popen as a context manager; the agent also shells out to
    # `git init` (project isolation) and `lsof` (stray sweep) through it.
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def poll(self):
        return self.returncode

    def kill(self):
        pass


def _patch_cli(monkeypatch, returncode=0, stdout="ok", raises=False):
    FakePopen.seen, FakePopen.returncode, FakePopen.stdout, FakePopen.raises = \
        [], returncode, stdout, raises
    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    monkeypatch.setattr("tddev.config.api_key", lambda p: "test-key")
    monkeypatch.setattr("os.killpg", lambda *a: None)
    monkeypatch.setattr("os.getpgid", lambda pid: pid)
    return FakePopen.seen


def test_minimax_combos_resolve():
    """A missing combo fails only at run time, after the run dir is already created."""
    for name, provider, agent in (("opencode_minimax_m3or", "openrouter", "opencode"),
                                  ("opencode_minimax_m3", "together", "opencode"),
                                  ("apidev_minimax_m3or", "openrouter", "apidev")):
        c = Combo.resolve(name)
        assert c.provider == provider and c.agent_kind == agent
        assert "minimax" in c.model.lower()
        assert c.model in NO_THINKING_MODELS, "MiniMax reasons by default; must be disabled"


def test_run_raises_after_retries(tmp_path, monkeypatch):
    """A failed opencode invocation must CRASH the cell, not score a partial workspace.

    Regression: `_run` logged a warning and returned, so the strategy deployed and
    tested whatever half-written files remained, recorded `done`, and resume skipped
    the cell forever — a harness failure permanently recorded as a model failure.
    """
    agent = OpenCodeDevAgent("openrouter", "minimax/minimax-m3", tmp_path, "build an app")
    calls = _patch_cli(monkeypatch, returncode=1, stdout="")
    with pytest.raises(RuntimeError, match="opencode failed after"):
        agent._run("do the thing")
    assert len(calls) == 2, "should retry once before raising"


def test_run_raises_on_timeout(tmp_path, monkeypatch):
    agent = OpenCodeDevAgent("openrouter", "minimax/minimax-m3", tmp_path, "build an app")
    _patch_cli(monkeypatch, raises=True)
    with pytest.raises(RuntimeError):
        agent._run("do the thing")


def _config_written(tmp_path, monkeypatch, provider, model):
    """Capture the opencode.json the agent generates for a run."""
    agent = OpenCodeDevAgent(provider, model, tmp_path, "build an app")
    return _captured_config(agent, monkeypatch)


def _captured_config(agent, monkeypatch):
    seen = {}
    real_write = Path.write_text

    def spy(self, text, *a, **kw):
        if self.name == "opencode.json":
            seen["config"] = json.loads(text)
        return real_write(self, text, *a, **kw)

    monkeypatch.setattr(Path, "write_text", spy)
    _patch_cli(monkeypatch)
    agent._run("do the thing")
    return seen["config"]


def test_config_pins_temperature_and_disables_reasoning(tmp_path, monkeypatch):
    """OpenCode bypasses LLMClient, so temperature 0 / no-reasoning must be re-declared.

    Without this the manifest claims temperature 0 while the CLI runs at the provider
    default, and the OpenCode combination silently becomes a different experiment from
    the API-agent one on the same weights.
    """
    cfg = _config_written(tmp_path, monkeypatch, "openrouter", "minimax/minimax-m3")
    prov = cfg["provider"]["openrouter"]
    # Only the openai-compatible npm forwards model options into the request body;
    # the default @openrouter/ai-sdk-provider silently drops them — a whole pilot ran
    # with reasoning ON (35,278 tokens measured) while the manifest claimed it off.
    assert prov["npm"] == "@ai-sdk/openai-compatible"
    assert prov["options"]["baseURL"] == "https://openrouter.ai/api/v1"
    opts = prov["models"]["minimax/minimax-m3"]["options"]
    assert opts["temperature"] == 0
    assert opts["reasoning"] == {"enabled": False}
    # OpenRouter fans out across ~9 upstreams and at least one ignores the disable
    # flag, so the model is pinned to a measured-compliant upstream.
    assert opts["provider"] == {"order": ["deepinfra/fp8", "minimax/fp8"],
                                "allow_fallbacks": False}


def test_config_denies_process_management(tmp_path, monkeypatch):
    """OpenCode's bash tool is unrestricted by default; the API agent's denylist is
    enforced in-process, so the CLI path needs equivalent permission rules or workers
    kill each other's servers (the documented cause of the historical contamination)."""
    cfg = _config_written(tmp_path, monkeypatch, "openrouter", "minimax/minimax-m3")
    bash = cfg["permission"]["bash"]
    for pattern in ("pkill*", "killall*", "lsof*"):
        assert bash[pattern] == "deny", f"{pattern} must be denied"
    assert any(v == "deny" and "node" in k for k, v in bash.items()), \
        "backgrounded servers must be denied"


def test_mcp_tokens_reach_the_runner(tmp_path):
    """Condition C's tester runs in the MCP subprocess; its tokens arrive as data."""
    from tddev.runner import Events, _ingest_mcp_calls

    (tmp_path / ".tddev_mcp_calls.jsonl").write_text(
        json.dumps({"tool": "run_tests", "result_head": "x",
                    "tokens": {"mcp_tester": {"input": 10, "output": 2, "calls": 1}}}) + "\n"
        + json.dumps({"tool": "run_tests", "result_head": "y",
                      "tokens": {"mcp_tester": {"input": 30, "output": 5, "calls": 2}}}) + "\n")
    usage = Usage()
    events = Events(tmp_path / "ev.jsonl")
    _ingest_mcp_calls(tmp_path, events, usage)
    events.close()
    # cumulative snapshot from the LAST record, not the sum of overlapping snapshots
    assert usage.by_phase["mcp_mcp_tester"]["input"] == 30
    assert usage.by_phase["mcp_mcp_tester"]["output"] == 5
    kinds = [json.loads(l)["kind"] for l in (tmp_path / "ev.jsonl").read_text().splitlines()]
    assert kinds.count("agent_tool") == 2


def test_project_dir_is_passed_via_pwd(tmp_path, monkeypatch):
    """OpenCode resolves its project root from PWD, not the process cwd.

    Regression: inheriting the parent's PWD made OpenCode write the generated app into
    the repo instead of the per-case workspace — and every parallel worker into the
    same place. Verified empirically before this test was written.
    """
    agent = OpenCodeDevAgent("openrouter", "minimax/minimax-m3", tmp_path, "build an app")
    seen = _patch_cli(monkeypatch)
    agent._run("do the thing")
    assert seen[0]["env"]["PWD"] == str(tmp_path)
    assert Path(seen[0]["cwd"]) == tmp_path
    assert seen[0]["new_session"] is True, "must run in its own process group"


def test_step_cap_reaches_the_config(tmp_path, monkeypatch):
    """OpenCode runs until the model stops unless agent.build.steps is set.

    Regression: the manifest claimed 30/100 iteration caps while nothing enforced
    them — the pilot's condition C made 199 run_tests calls against a broken tool.
    """
    agent = OpenCodeDevAgent("openrouter", "minimax/minimax-m3", tmp_path, "x", max_steps=100)
    cfg = _captured_config(agent, monkeypatch)
    assert cfg["agent"]["build"]["steps"] == 100


def test_prompts_differ_only_in_the_workflow_paragraph(tmp_path):
    """Prompt parity is the claim that A-D are the same experiment bar one variable.

    No condition may deploy or probe its own app — in the pilot, D ran a curl test suite
    against itself, self-testing inside the NON-TDD baseline. The shell policy is
    therefore identical everywhere; only the workflow paragraph and whether the MCP
    tools exist may differ.
    """
    from tddev.dev_agents import _CONTRACT, _NO_SELF_DEPLOY
    from tddev.oc_conditions import CONDITIONS

    tcs = [{"test_id": "TC-01", "feature": "f", "steps": ["s"], "expected": "e"}]
    sent = {}
    for cond in "ABCD":
        agent = OpenCodeDevAgent("openrouter", "minimax/minimax-m3", tmp_path, "an app",
                                 condition=cond)
        agent._run = lambda p, c=cond, **kw: sent.__setitem__(c, p)
        agent.run_session(tcs)

    for cond, prompt in sent.items():
        assert _NO_SELF_DEPLOY in prompt, f"{cond} must forbid self-deployment"
        assert _CONTRACT in prompt, f"{cond} must carry the technical contract"
        assert CONDITIONS[cond][1] in prompt

    # strip the one intended difference: what remains must be byte-identical
    stripped = {c: p.replace(CONDITIONS[c][1], "") for c, p in sent.items()}
    assert len(set(stripped.values())) == 1, "prompts differ beyond the workflow paragraph"


def test_only_the_baseline_lacks_test_tools(tmp_path):
    """A, B and C are distinguished by what run_tests REVEALS, so all three need the
    server; D's guarantee is that it is never spawned."""
    from tddev.oc_conditions import mode

    assert [mode(c) for c in "ABC"] == ["whole", "incremental", "agentic"]
    assert mode("D") is None


def test_step_budget_scales_with_suite_size_for_incremental():
    """Incremental does n_features x the work, so one flat cap starves it.

    Measured on the four APIDev n=20 runs: B spent 37-111 turns per test case (max
    1112) while A is cap-bound at 150. A single session capped at 100 or 150 would
    finish roughly one feature in six.
    """
    from tddev.config import oc_steps

    assert oc_steps("A", 6) == 150
    assert oc_steps("B", 6) == 900 and oc_steps("B", 10) == 1500
    assert oc_steps("C", 6) == oc_steps("D", 6) == 100


def test_workspace_is_its_own_git_project(tmp_path, monkeypatch):
    """`permission.external_directory` only covers paths OUTSIDE the detected worktree,
    and cells live inside the tddev repo — so without a private git dir every sibling
    cell is an ordinary project file the agent may read."""
    import tddev.dev_agents as da

    ws = tmp_path / "workspaces" / "000001_A"
    ws.mkdir(parents=True)
    agent = OpenCodeDevAgent("openrouter", "minimax/minimax-m3", ws, "x")
    inited = []
    monkeypatch.setattr(da, "_isolate_project", lambda d: inited.append(d) or True)
    _patch_cli(monkeypatch)
    agent._run("do the thing")
    assert inited == [ws]

    cfg = _captured_config(
        OpenCodeDevAgent("openrouter", "minimax/minimax-m3", ws, "x"), monkeypatch)
    assert cfg["permission"]["external_directory"] == "deny", "second layer must be set"


def test_failed_isolation_is_flagged_not_silent(tmp_path, monkeypatch):
    """Losing isolation changes what the agent can see, so it must reach the event log."""
    import tddev.dev_agents as da

    agent = OpenCodeDevAgent("openrouter", "minimax/minimax-m3", tmp_path, "x")
    monkeypatch.setattr(da, "_isolate_project", lambda d: False)
    _patch_cli(monkeypatch)
    agent._run("do the thing")
    assert any("not isolated" in f for f in agent.flags)


def test_token_harvest_does_not_double_count(tmp_path):
    """OpenCode's session DB is cumulative and is re-read after every retry."""
    agent = OpenCodeDevAgent("openrouter", "minimax/minimax-m3", tmp_path, "x", usage=Usage())
    agent._record_delta("dev", 100, 10, 4)   # first harvest: 4 agent turns
    agent._record_delta("dev", 150, 15, 6)   # after a retry: only the increment is new
    assert agent.usage.by_phase["dev"] == {"input": 150, "output": 15, "calls": 6}


def test_timeout_kills_the_process_group(tmp_path, monkeypatch):
    """subprocess.run's timeout kills only the immediate child; opencode's MCP server
    survived, kept the pipes, and went on spending tokens (an orphan from a killed
    pilot was still running 18 minutes later, ~490 tester calls in)."""
    agent = OpenCodeDevAgent("openrouter", "minimax/minimax-m3", tmp_path, "x")
    _patch_cli(monkeypatch, raises=True)
    killed = []
    monkeypatch.setattr("os.killpg", lambda pgid, sig: killed.append((pgid, sig)))
    monkeypatch.setattr("os.getpgid", lambda pid: pid)
    with pytest.raises(RuntimeError):
        agent._run("do the thing")
    assert killed, "the process GROUP must be signalled, not just the child"


def test_token_harvest_resets_between_calls(tmp_path):
    """Each _run gets a fresh state dir, so OpenCode's session DB restarts at zero.
    Carrying the previous call's cumulative total subtracted it from the next one and
    erased earlier usage."""
    agent = OpenCodeDevAgent("openrouter", "minimax/minimax-m3", tmp_path, "x", usage=Usage())
    agent._record_delta("dev", 100, 10, 4)  # call 1
    agent._harvested = (0, 0, 0)            # what _run does at the top of call 2
    agent._record_delta("dev", 80, 8, 3)    # call 2, fresh DB
    assert agent.usage.by_phase["dev"] == {"input": 180, "output": 18, "calls": 7}


def test_mcp_config_sets_a_generous_timeout():
    """A run_tests batch drives a browser through every test and takes minutes;
    OpenCode's 60s default reported a COMPLETED batch as MCP error -32001."""
    from tddev.config import Combo
    from tddev.runner import RunSpec, _mcp_config

    spec = RunSpec(Combo.resolve("opencode_minimax_m3"),
                   {"id": "000001", "instruction": "x", "test_cases": []}, "C", Path("."))
    cfg = _mcp_config(spec, Path(tempfile.mkdtemp()))
    assert cfg["tdd_tools"]["timeout"] >= 300_000


def test_apps_are_registered_and_stopped_together(monkeypatch):
    """A killed run must not orphan its apps. Apps run in their OWN session so a dev
    agent's group kill cannot take them down, which means nothing reaps them if the
    runner dies — five app trees survived two interrupted pilots."""
    from tddev import deploy

    stopped = []

    class FakeApp:
        def stop(self):
            stopped.append(self)
            if self in deploy._LIVE:
                deploy._LIVE.remove(self)

    monkeypatch.setattr(deploy, "_LIVE", [])
    a, b = FakeApp(), FakeApp()
    deploy._LIVE.extend([a, b])
    deploy.stop_all()
    assert stopped == [a, b] and deploy._LIVE == []
    deploy.stop_all()  # idempotent
    assert len(stopped) == 2


def test_stale_lock_is_reclaimed_but_a_live_one_is_not(tmp_path, monkeypatch):
    """A run killed with SIGKILL cannot release its lock; recovery should not need
    manual file deletion. A lock held by a LIVE pid must still block."""
    import os

    from tddev.runner import _acquire_lock

    monkeypatch.setattr("tddev.deploy.install_teardown", lambda also=None: None)
    (tmp_path / ".lock").write_text("999999 2026-01-01T00:00:00")  # dead pid
    _acquire_lock(tmp_path)                                        # reclaimed, no raise
    assert (tmp_path / ".lock").read_text().startswith(str(os.getpid()))

    (tmp_path / ".lock").write_text(f"{os.getpid()} now")           # live pid
    with pytest.raises(RuntimeError, match="locked by a LIVE process"):
        _acquire_lock(tmp_path)


def test_group_is_reaped_after_a_successful_session(tmp_path, monkeypatch):
    """A session that backgrounded a server leaves it running when opencode exits, and
    it is in no registry that normal completion would clean up."""
    agent = OpenCodeDevAgent("openrouter", "minimax/minimax-m3", tmp_path, "x")
    _patch_cli(monkeypatch)
    reaped = []
    monkeypatch.setattr("tddev.dev_agents._reap_group", lambda pgid: reaped.append(pgid))
    monkeypatch.setattr("tddev.dev_agents._reap_workspace", lambda d: [])
    agent._run("do the thing")
    assert reaped, "the session's process group must be reaped on success too"


def test_workspace_strays_are_reaped_and_flagged(tmp_path, monkeypatch):
    """Agents have backgrounded servers DESPITE the prompt and deny rules, and
    OpenCode's bash tool detaches them from opencode's process group, so
    `_reap_group` never reaches them. One survivor (PPID 1, port 3456) made
    ANOTHER cell's deploy fail with EADDRINUSE. cwd scopes the sweep to this
    cell only; every condition gets the insurance."""
    import tddev.dev_agents as da

    swept = []
    monkeypatch.setattr(da, "_reap_workspace", lambda d: swept.append(d) or [1234])
    monkeypatch.setattr(da, "_reap_group", lambda pgid: None)

    agent = OpenCodeDevAgent("openrouter", "minimax/minimax-m3", tmp_path, "x")
    _patch_cli(monkeypatch)
    agent._run("build it")
    assert swept == [tmp_path]
    assert any("left running" in f for f in agent.flags), "strays must be flagged, not silent"


def test_session_logs_live_outside_the_workspace(tmp_path, monkeypatch):
    """Harness bookkeeping must not become project files the agent can read.

    Written into the workspace, the transcripts did exactly that: one cell spent a
    whole session re-reading `.opencode_out_21.log`, `_20`, `_19`, ..., emitted no
    final message, and was then scored as a failed invocation.
    """
    ws = tmp_path / "runs" / "r" / "workspaces" / "000001_B"
    ws.mkdir(parents=True)
    agent = OpenCodeDevAgent("openrouter", "minimax/minimax-m3", ws, "x")
    _patch_cli(monkeypatch)
    agent._run("do the thing")
    assert not list(ws.glob("*opencode_out*")), "no harness logs inside the workspace"
    assert list((tmp_path / "runs" / "r" / "agent_logs" / "000001_B").glob("*.log"))


def test_empty_final_message_is_a_flag_not_a_failure(tmp_path, monkeypatch):
    """Exhausting the step budget ends a session with no closing message. The work
    still happened; retrying doubled the cost and then crashed the cell."""
    agent = OpenCodeDevAgent("openrouter", "minimax/minimax-m3", tmp_path, "x")
    calls = _patch_cli(monkeypatch, returncode=0, stdout="")
    agent._run("do the thing")  # must not raise
    assert len(calls) == 1, "no retry for a successful exit"
    assert any("no final message" in f for f in agent.flags)


# -- Feedback: the state machine that makes A and B different experiments ------


def _tcs(n):
    return [{"test_id": f"TC-{i:02d}", "feature": "f", "steps": ["s"], "expected": "e"}
            for i in range(1, n + 1)]


def _err(tc_id):
    """An infra error, which is a verdict of `error` — not a fail with a cause set."""
    from tddev.tester import TestOutcome
    return TestOutcome(tc_id, "error", report="r", error_cause="browser_crash")


def _out(tc_id, verdict):
    from tddev.tester import TestOutcome
    return TestOutcome(tc_id, verdict, report="r")


def _fb(mode, n=3):
    from tddev.mcp_server import Feedback
    return Feedback(mode, _tcs(n))


def test_whole_reveals_the_full_suite_and_refuses_after_K():
    """A's budget is HARD: five test runs, then the tool stops answering. Without a
    refusal the K=5 attempt budget is a suggestion and cost is not comparable."""
    fb = _fb("whole")
    for _ in range(5):
        assert [t["test_id"] for t in fb.suite()] == ["TC-01", "TC-02", "TC-03"]
        fb.record([_out("TC-01", "fail"), _out("TC-02", "fail"), _out("TC-03", "fail")])
    assert fb.suite() is None
    assert "all 5 test runs" in fb.refusal()


def test_incremental_reveals_only_the_current_feature_plus_admitted():
    """B cannot obtain whole-suite feedback however it prompts itself: the tool shows
    the feature under construction plus the features already accepted."""
    fb = _fb("incremental")
    assert [t["test_id"] for t in fb.suite()] == ["TC-01"]
    ev = fb.record([_out("TC-01", "pass")])
    assert ev["kind"] == "feature_admitted" and ev["level"] == "pass"
    assert [t["test_id"] for t in fb.suite()] == ["TC-01", "TC-02"], "regressions come along"


def test_partial_is_admitted_and_a_drop_below_it_is_a_regression():
    """Admission at `partial` was decided from data: 8% of batches were blocked only by
    a current-feature partial, and only 1 of 3 partials ever became a pass."""
    fb = _fb("incremental")
    assert fb.record([_out("TC-01", "partial")])["kind"] == "feature_admitted"
    assert fb.cursor == 1
    # TC-01 dropping partial -> fail blocks TC-02 from being admitted
    ev = fb.record([_out("TC-01", "fail"), _out("TC-02", "pass")])
    assert ev is None and fb.cursor == 1, "a regression must not admit the new feature"


def test_a_feature_is_abandoned_after_K_valid_failures():
    fb = _fb("incremental")
    for _ in range(5):
        ev = fb.record([_out("TC-01", "fail")])
    assert ev["kind"] == "feature_abandoned"
    assert fb.cursor == 1 and fb.attempt == 0, "the loop moves on to the next feature"


def test_infra_errors_do_not_consume_the_attempt_budget():
    """A batch with no genuine verdicts is a WASH. Letting infrastructure errors eat K
    depresses conditions non-uniformly — the contamination the old codebase shipped."""
    fb = _fb("whole")
    fb.record([_err("TC-01")] * 3)
    assert fb.attempt == 0, "a wash must not consume an attempt"
    assert fb.suite() is not None
    fb.record([_err("TC-01")] * 3)   # persistent: close, do not loop
    assert fb.suite() is None


def test_persistent_infra_errors_exclude_a_feature_rather_than_failing_it():
    fb = _fb("incremental")
    fb.record([_err("TC-01")])
    ev = fb.record([_err("TC-01")])
    assert ev["kind"] == "feature_excluded" and ev["cause"] == "infra_error"
    assert fb.cursor == 1


def test_agentic_is_bounded_only_by_a_safety_ceiling():
    from tddev.config import AGENTIC_MAX_BATCHES

    fb = _fb("agentic")
    for _ in range(AGENTIC_MAX_BATCHES):
        assert fb.suite() is not None
        fb.record([_out("TC-01", "pass")])
    assert fb.suite() is None, "runaway protection must still bind"


def test_phases_and_snapshot_tags_match_what_analysis_parses():
    """`analysis/gt_bestk.py` splits `incr:<tc_id>` and looks up `attempt_N` /
    `<tc_id>_attempt_N`; a different string silently yields no snapshots."""
    whole, incr = _fb("whole"), _fb("incremental")
    assert whole.phase() == "whole" and whole.snapshot_tag(2) == "attempt_2"
    assert incr.phase() == "incr:TC-01" and incr.snapshot_tag(3) == "TC-01_attempt_3"


def test_budget_is_reported_on_every_response():
    """OpenCode has no per-turn injection point, so the remaining budget rides on tool
    responses — the APIDev agent gets the same note on every iteration."""
    fb = _fb("whole")
    assert "1 of 5" in fb.status() and "5 remaining" in fb.status()
    fb.record([_out("TC-01", "fail")])
    assert "2 of 5" in fb.status() and "4 remaining" in fb.status()


def test_mcp_records_are_reemitted_as_loop_events(tmp_path):
    """The MCP audit file IS the loop-tier history on the OpenCode path: it must arrive
    in the event log under the same schema Evaluator writes, or RQ4 curves, calibration
    and abandonment analysis have nothing to read."""
    from tddev.runner import Events, _ingest_mcp_calls

    (tmp_path / ".tddev_mcp_calls.jsonl").write_text("\n".join(json.dumps(r) for r in [
        {"t": 1.0, "kind": "test_eval", "attempt": 1, "phase": "incr:TC-01",
         "judge": "backbone", "tc": "TC-01", "verdict": "error", "cause": "browser_crash",
         "infra_try": 0, "report": "r", "n_actions": 3},
        {"t": 2.0, "kind": "test_eval", "attempt": 1, "phase": "incr:TC-01",
         "judge": "backbone", "tc": "TC-01", "verdict": "pass", "cause": "",
         "infra_try": 1, "report": "r", "n_actions": 5,
         "tokens": {"tester_agent_side": {"input": 9, "output": 1, "calls": 2}}},
        {"t": 3.0, "kind": "feature_admitted", "tc": "TC-01", "attempt": 1,
         "level": "pass", "phase": "incr:TC-01"},
    ]) + "\n")
    usage = Usage()
    events = Events(tmp_path / "ev.jsonl")
    _ingest_mcp_calls(tmp_path, events, usage)
    events.close()

    recs = [json.loads(l) for l in (tmp_path / "ev.jsonl").read_text().splitlines()]
    evals = [r for r in recs if r["kind"] == "test_eval"]
    assert [r["infra_try"] for r in evals] == [0, 1], "the retried attempt must survive"
    assert any(r["kind"] == "feature_admitted" for r in recs)
    assert recs[0]["t_mcp"] == 1.0, "MCP timing drives the manipulation checks"
    assert usage.by_phase["mcp_tester_agent_side"]["calls"] == 2


def test_session_title_is_pinned_and_compaction_is_left_alone(tmp_path, monkeypatch):
    """Two sides of the same rule: harness metadata must not cost model calls, and the
    agent's own features must not be configured away.

    OpenCode generates a session title with `small_model` unless one is given, and that
    reply is an assistant message in the same session DB — so it would be counted as dev
    tokens and as an agent turn, under a different model. Compaction, by contrast, is the
    agent's own context management and stays at its default.
    """
    ws = tmp_path / "000001_B"
    ws.mkdir()
    agent = OpenCodeDevAgent("openrouter", "minimax/minimax-m3", ws, "x")
    cfg = _captured_config(agent, monkeypatch)   # re-patches the CLI, so read seen after
    args = FakePopen.seen[0]["args"]
    assert "--title" in args, "an LLM-generated title would pollute the counters"
    assert args[args.index("--title") + 1] == "000001_B"
    assert "compaction" not in cfg, "compaction is the agent's own feature; leave defaults"


def test_current_feature_error_is_a_wash_even_when_regressions_pass():
    """The wash test is "nothing to repair", not "no genuine verdicts".

    Regression: an admitted feature passing genuinely made the batch look productive, so
    a current feature whose test merely ERRORED consumed one of B's five attempts.
    Repeated tester errors could then abandon a feature the agent was never shown a
    problem with — infrastructure noise scored as a model failure.
    """
    fb = _fb("incremental")
    fb.record([_out("TC-01", "pass")])                    # TC-01 admitted, cursor -> TC-02
    ev = fb.record([_out("TC-01", "pass"), _err("TC-02")])
    assert ev["kind"] == "attempt_washed"
    assert fb.attempt == 0, "an unreportable batch must not consume an attempt"
    assert fb.cursor == 1, "and must not advance past the feature"


def test_a_regression_still_consumes_an_attempt_when_the_current_test_errors():
    """The other side of the same rule: a regression IS something to repair, so the
    batch is productive even though the current feature's verdict is missing."""
    fb = _fb("incremental")
    fb.record([_out("TC-01", "pass")])
    fb.record([_out("TC-01", "fail"), _err("TC-02")])     # TC-01 regressed below admitted
    assert fb.attempt == 1 and fb.washes == 0


def test_agentic_ceiling_counts_failed_batches_too():
    """The ceiling is runaway protection, so it must not be bypassable by failing.

    Regression: all-error batches skipped the counter, so a session testing through a
    broken environment could exceed the ceiling and burn its whole step budget retrying.
    """
    from tddev.config import AGENTIC_MAX_BATCHES

    fb = _fb("agentic")
    for _ in range(AGENTIC_MAX_BATCHES):
        assert fb.suite() is not None
        fb.record([_err("TC-01"), _err("TC-02"), _err("TC-03")])
    assert fb.suite() is None, "errored batches must still count against the ceiling"


def test_admission_reports_a_one_based_attempt():
    """APIDev counts attempts from 1, so a feature admitted on its first batch is
    `attempt 1`. Reporting 0 would silently shift every admission-attempt statistic
    on the OpenCode arm by one relative to the APIDev arm.
    """
    fb = _fb("incremental")
    assert fb.record([_out("TC-01", "pass")])["attempt"] == 1

    fb.record([_out("TC-01", "pass"), _out("TC-02", "fail")])          # 2nd feature, try 1
    ev = fb.record([_out("TC-01", "pass"), _out("TC-02", "pass")])     # admitted on try 2
    assert ev["kind"] == "feature_admitted" and ev["attempt"] == 2

    # a wash in between must not inflate the number it eventually reports
    fb2 = _fb("incremental")
    fb2.record([_err("TC-01")])
    assert fb2.record([_out("TC-01", "pass")])["attempt"] == 1


def test_dev_calls_are_agent_turns_not_harvests():
    """An OpenCode session's tokens arrive in one bulk harvest, so recording them as a
    single call reported a 50-turn session as `calls: 1` — right tokens, wrong
    denominator for every cost-per-call comparison against the APIDev arm.
    """
    agent = OpenCodeDevAgent("openrouter", "minimax/minimax-m3", Path("."), "x",
                             usage=Usage())
    agent._record_delta("dev", 250_000, 12_000, 47)
    assert agent.usage.by_phase["dev"]["calls"] == 47


def test_reasoning_that_should_be_off_is_noted(tmp_path):
    """Disabling reasoning is a cost measure, so this only records what happened. It
    exists because two misconfigurations each ran a whole pilot with reasoning fully on
    while the manifest said off, and neither was visible until a session DB was read by
    hand — the failure costs tokens without erroring."""
    a = OpenCodeDevAgent("openrouter", "minimax/minimax-m3", tmp_path, "x", usage=Usage())
    a._check_reasoning(35_278)
    assert a.flags == ["reasoning not disabled: 35278 reasoning tokens"]
    a._check_reasoning(35_290)          # cumulative re-reads keep ONE flag
    assert len(a.flags) == 1 and "35290" in a.flags[0]

    clean = OpenCodeDevAgent("openrouter", "minimax/minimax-m3", tmp_path, "x", usage=Usage())
    clean._check_reasoning(0)
    assert clean.flags == []


def test_forced_and_unforced_calls_pin_differently(monkeypatch):
    """Pinning a forced-tool call leaves OpenRouter with no endpoint and it 404s.

    Audited 2026-08-02: forced `tool_choice: required` WITH images is served only by
    Parasail, which is not reasoning-compliant, so the reasoning-compliant pin excludes
    every usable endpoint. In a 5-case pilot that 404'd 100% of tester calls — every
    evaluation became an infra error and features were excluded wholesale, while the
    dev agents (which do not force tool choice) ran fine.
    """
    from tddev.llm import LLMClient, Usage

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")  # the client is never called
    sent = []

    class FakeCompletions:
        def create(self, **kw):
            sent.append(kw)
            raise RuntimeError("stop here — we only inspect the request")

    llm = LLMClient("openrouter", "minimax/minimax-m3", Usage(), phase="p")
    llm._client.chat.completions = FakeCompletions()
    tools = [{"name": "verdict", "description": "d", "parameters": {"type": "object"}}]

    for force in (True, False):
        sent.clear()
        try:
            llm._chat_openai([{"role": "user", "content": "x"}], None, tools, force)
        except Exception:
            pass
        body = sent[0]["extra_body"]
        assert body["reasoning"] == {"enabled": False}, "the flag rides on every call"
        # BOTH shapes pin now, but for different reasons and to different upstreams:
        # unforced pins for reasoning compliance, forced pins for capability.
        order = body["provider"]["order"]
        if force:
            assert order == ["venice/fp8", "parasail/fp8", "morph"], \
                "forced tool calls must pin to upstreams that can serve that shape"
        else:
            assert order == ["deepinfra/fp8", "minimax/fp8"], \
                "unforced calls pin to reasoning-compliant upstreams"
