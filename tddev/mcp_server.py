"""Stdio MCP server exposing start_app / run_tests / stop_app to OpenCode.

Launched by OpenCode itself from the injected config; parameters arrive via CLI args.

On the OpenCode path this process owns the orchestration strategy. OpenCode is
autonomous, so the agent decides WHEN to test — but `Feedback` decides WHAT a test run
reveals and refuses once the attempt budget is spent. Whole-Project and Incremental
therefore differ in the information channel, not in prose the agent may ignore.

Everything this process observes is written to `.tddev_mcp_calls.jsonl`, which the runner
folds into the cell's event log. The records mirror `Evaluator`'s schema field for field
so `analysis/` cannot tell the two paths apart.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import mcp.server.stdio
from mcp.server import Server
from mcp.types import TextContent, Tool

from . import deploy
from .browser import BrowserWorker
from .config import AGENTIC_MAX_BATCHES, INFRA_RETRIES, MAX_ATTEMPTS
from .llm import LLMClient, Usage
from .strategies import _incremental_check, app_health_outcome, snapshot_workspace
from .tester import TestOutcome, run_test


@dataclass
class Feedback:
    """Which tests a run_tests call reveals, and what it costs.

    This is where Whole-Project and Incremental actually differ: whole-suite feedback
    cannot be obtained under `incremental`, and incremental feedback cannot be obtained
    under `whole`, however the agent chooses to work. Admission and regression rules are
    imported from `strategies`, never restated, so the two agent arms agree by
    construction.
    """
    mode: str
    test_cases: list[dict]
    admitted: list[tuple[dict, str]] = field(default_factory=list)  # (tc, admitted level)
    cursor: int = 0      # incremental: index of the feature under construction
    attempt: int = 0     # batches consumed (per feature, under incremental)
    washes: int = 0
    closed: bool = False

    # -- what the agent may see -------------------------------------------------

    def suite(self) -> list[dict] | None:
        """Tests to run now, or None when the budget is spent."""
        if self.closed:
            return None
        if self.mode == "agentic":   # runaway protection only, never the budget
            return None if self.attempt >= AGENTIC_MAX_BATCHES else self.test_cases
        if self.mode == "whole":
            return None if self.attempt >= MAX_ATTEMPTS else self.test_cases
        if self.cursor >= len(self.test_cases):
            return None
        return [t for t, _ in self.admitted] + [self.test_cases[self.cursor]]

    def refusal(self) -> str:
        if self.mode == "whole":
            return (f"You have used all {MAX_ATTEMPTS} test runs. Finish your work and "
                    "stop; no further test runs are available.")
        if self.mode == "incremental":
            return "Every feature has been attempted. Finish your work and stop."
        return (f"Test-run safety ceiling of {AGENTIC_MAX_BATCHES} reached. Finish your "
                "work and stop.")

    def status(self) -> str:
        """Remaining budget, reported on EVERY tool response — the only per-turn channel
        into an autonomous session. The APIDev agent gets the same note every iteration,
        so this is prompt parity, not decoration."""
        if self.mode == "agentic":
            return f"{self.attempt} test runs used; no fixed limit."
        if self.mode == "whole":
            return (f"Test run {min(self.attempt + 1, MAX_ATTEMPTS)} of {MAX_ATTEMPTS}; "
                    f"{MAX_ATTEMPTS - self.attempt} remaining.")
        cur = self.current_id() or "-"
        return (f"Feature {min(self.cursor + 1, len(self.test_cases))} of "
                f"{len(self.test_cases)} ({cur}), attempt "
                f"{min(self.attempt + 1, MAX_ATTEMPTS)} of {MAX_ATTEMPTS}; "
                f"{len(self.admitted)} feature(s) accepted.")

    def current_id(self) -> str | None:
        if self.mode != "incremental" or self.cursor >= len(self.test_cases):
            return None
        return self.test_cases[self.cursor]["test_id"]

    def phase(self) -> str:
        """Matches the APIDev phase strings exactly — `analysis/gt_bestk.py` parses
        `incr:<tc_id>` to group Incremental snapshots."""
        cur = self.current_id()
        return f"incr:{cur}" if cur else self.mode

    def snapshot_tag(self, attempt: int) -> str | None:
        """The tags `gt_bestk` looks for; agentic sessions have no attempt structure."""
        if self.mode == "whole":
            return f"attempt_{attempt}"
        cur = self.current_id()
        return f"{cur}_attempt_{attempt}" if cur else None

    # -- state transitions ------------------------------------------------------

    def record(self, outcomes: list[TestOutcome]) -> dict | None:
        """Advance the state machine; return one lifecycle event, or None.

        Mirrors `strategies.whole_project` / `strategies.incremental`: a batch that gives
        the agent nothing to repair is a WASH — it does not consume K and is retried once
        before the feature (or the loop) closes as infra-excluded. Letting infrastructure
        errors eat the attempt budget depresses conditions non-uniformly, which is exactly
        the contamination the old codebase shipped.
        """
        if self.mode == "agentic":
            # Runaway protection counts CALLS, not useful ones. A batch that errors out
            # still costs minutes of browser time, so an unhealthy environment must not
            # buy the agent unlimited retries against the safety ceiling.
            self.attempt += 1
            return None
        tc_id = self.current_id()
        if self.mode == "incremental":
            levels = {t["test_id"]: lvl for t, lvl in self.admitted}
            ok, report = _incremental_check(outcomes, levels, tc_id)
            # "Nothing to repair" is the wash test, NOT "no genuine verdicts": admitted
            # regressions can pass genuinely while the current feature's test errors, and
            # that batch still tells the agent nothing. Counting it would let repeated
            # tester errors abandon a feature the agent was never shown a problem with.
            productive = ok or bool(report)
        else:
            # Whole-Project has no admission step, so every genuine verdict is a real
            # result and only a batch with none at all is a wash.
            ok, productive = False, any(not o.is_error for o in outcomes)
        if not productive:
            self.washes += 1
            if self.washes > 1:
                return self._close("feature_excluded", tc_id, cause="infra_error")
            return {"kind": "attempt_washed", "tc": tc_id, "attempt": self.attempt + 1}
        # ONE increment site, before any outcome is reported: attempts are 1-based in the
        # APIDev loop, so a feature admitted on its first batch must say attempt 1.
        self.washes = 0
        self.attempt += 1
        if ok:
            level = next(o.verdict for o in outcomes
                         if o.test_id == tc_id and not o.is_error)
            self.admitted.append((self.test_cases[self.cursor], level))
            return self._close("feature_admitted", tc_id, level=level)
        if self.mode == "incremental" and self.attempt >= MAX_ATTEMPTS:
            return self._close("feature_abandoned", tc_id)
        return None

    def _close(self, kind: str, tc_id: str | None, **extra) -> dict:
        ev = {"kind": kind, "tc": tc_id, "attempt": self.attempt, **extra}
        if self.mode == "incremental":
            self.cursor += 1
            self.attempt = self.washes = 0
        else:
            self.closed = True   # whole: two washes end the loop; K is NOT reset
        return ev


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-dir", required=True)
    ap.add_argument("--tests-file", required=True)
    ap.add_argument("--provider", required=True)   # loop-feedback tester, not the backbone
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", default="agentic",
                    choices=["whole", "incremental", "agentic"])
    ap.add_argument("--session-db", help="OpenCode session DB, for the turn counter")
    ap.add_argument("--max-steps", type=int, default=0)
    args = ap.parse_args()

    project_dir = Path(args.project_dir)
    audit_file = project_dir / ".tddev_mcp_calls.jsonl"
    tests_file = Path(args.tests_file)
    # The experiment runner always writes the suite beforehand. Standalone use (a
    # developer pointing a coding agent at their own project) may not have one yet,
    # in which case a `generate_tests` tool turns the requirement into the suite.
    test_cases = json.loads(tests_file.read_text()) if tests_file.exists() else []
    state: dict = {"app": None, "browser": None}
    usage = Usage()
    fb = Feedback(args.mode, test_cases)

    server = Server("tddev")

    @server.list_tools()
    async def list_tools() -> list[Tool]:
        empty = {"type": "object", "properties": {}}
        gen = [] if tests_file.exists() else [Tool(
            name="generate_tests",
            description="Turn a natural-language requirement into structured acceptance "
                        "tests (Stage 1 of TDDev). Call once, before start_app/run_tests.",
            inputSchema={"type": "object", "properties": {
                "requirement": {"type": "string"}}, "required": ["requirement"]})]
        return gen + [
            Tool(name="start_app", description="Deploy the project (restarts a running instance "
                 "so your code changes take effect); returns the app URL.", inputSchema=empty),
            Tool(name="run_tests", description="Run the acceptance tests against the deployed "
                 "app; returns per-test verdicts and failure reports.", inputSchema=empty),
            Tool(name="stop_app", description="Stop the deployed app.", inputSchema=empty),
        ]

    # Sync Playwright cannot run on the asyncio loop thread AND is not thread-safe:
    # one instance belongs to one thread. asyncio.to_thread hands work to an arbitrary
    # pool thread, so a browser built on one thread was driven from another — in the
    # pilot that produced browser_crash on 195 of 199 run_tests calls. A single-worker
    # executor gives every dispatch the same thread for the process's lifetime.
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tddev-mcp")

    @server.call_tool()
    async def call_tool(name: str, arguments: dict) -> list[TextContent]:
        try:
            result = await asyncio.get_running_loop().run_in_executor(
                pool, _dispatch, name, arguments or {})
        except Exception as e:  # noqa: BLE001 — server must never crash
            result = json.dumps({"error": f"{type(e).__name__}: {e}"})
        return [TextContent(type="text", text=result)]

    def _audit(rec: dict) -> None:
        """Append one record for the runner to fold into the cell's event log.

        Token usage rides along because this server is a separate PROCESS — its Usage
        object is unreachable from the runner, so the agent-side tester's tokens would
        otherwise vanish and understate the condition's cost.
        """
        with open(audit_file, "a") as f:
            f.write(json.dumps({"t": round(time.time(), 3), **rec,
                                "tokens": usage.by_phase}) + "\n")

    def _steps_used() -> int | None:
        """Agent turns consumed so far, read from OpenCode's own session DB.

        This process cannot see OpenCode's step counter, but every agent turn is an
        assistant message in that DB (readers see committed WAL frames without a
        checkpoint). Reported back so the agent knows its session budget.
        """
        if not args.session_db or not Path(args.session_db).exists():
            return None
        try:
            con = sqlite3.connect(f"file:{args.session_db}?mode=ro", uri=True)
            n = con.execute("select count(*) from message where "
                            "json_extract(data,'$.role')='assistant'").fetchone()[0]
            con.close()
            return int(n)
        except Exception:  # noqa: BLE001 — a missing count must never fail a tool call
            return None

    def _dispatch(name: str, arguments: dict) -> str:
        result = _dispatch_inner(name, arguments)
        used = _steps_used()
        obj = json.loads(result)
        obj["budget"] = fb.status() + (
            f" Session: {used} of {args.max_steps} turns used." if used is not None else "")
        result = json.dumps(obj)
        _audit({"kind": "agent_tool", "tool": name, "via": "mcp",
                "result_head": result[:200]})
        return result

    def _dispatch_inner(name: str, arguments: dict) -> str:
        if name == "generate_tests":
            return _generate_tests(arguments.get("requirement", ""))
        if name == "start_app":
            if state["app"]:  # always redeploy so code edits take effect
                state["app"].stop()
                state["app"] = None
            try:
                state["app"] = deploy.start(project_dir)
                return json.dumps({"url": state["app"].url})
            except deploy.DeployError as e:
                return json.dumps({"error": e.report})
        if name == "run_tests":
            return _run_tests()
        if name == "stop_app":
            if state["app"]:
                state["app"].stop()
                state["app"] = None
            return json.dumps({"stopped": True})
        return json.dumps({"error": f"unknown tool {name}"})

    def _generate_tests(requirement: str) -> str:
        from . import testgen
        if not requirement.strip():
            return json.dumps({"error": "requirement is empty"})
        llm = LLMClient(args.provider, args.model, usage, phase="testgen")
        suite = testgen.single(llm, requirement)
        tests_file.write_text(json.dumps(suite, indent=1))
        fb.test_cases[:] = suite
        return json.dumps({"tests_file": str(tests_file), "test_cases": suite})

    def _run_tests() -> str:
        app = state["app"]
        if not app:
            return json.dumps({"error": "app is not running — call start_app first"})
        if not fb.test_cases:
            return json.dumps({"error": "no acceptance tests yet — call generate_tests "
                                        "(or provide --tests-file) first"})
        suite = fb.suite()
        if suite is None:
            return json.dumps({"error": fb.refusal()})
        if state["browser"] is None:
            state["browser"] = BrowserWorker()
        llm = LLMClient(args.provider, args.model, usage, phase="tester_agent_side")
        # Captured BEFORE record() advances the cursor, so the phase, the attempt number,
        # the snapshot tag and the scope label all describe the batch that just ran.
        # `scope` in particular: taken afterwards it read "Feature 2 of 6" above a list of
        # feature 1's results, mislabelling the results the agent has to act on.
        attempt, phase = fb.attempt + 1, fb.phase()
        tag, scope = fb.snapshot_tag(attempt), fb.status()
        outcomes = [_evaluate_one(llm, app, tc, attempt, phase) for tc in suite]
        if tag:
            snapshot_workspace(project_dir, tag)
        ev = fb.record(outcomes)
        if ev:
            _audit({**ev, "phase": phase})
        results = [{"test_id": o.test_id,
                    "verdict": "error" if o.is_error else o.verdict,
                    "report": (f"testing infrastructure issue ({o.error_cause}), not an "
                               "app failure — you may run_tests again")
                    if o.is_error else o.report}
                   for o in outcomes]
        return json.dumps({"scope": scope, "results": results})

    def _evaluate_one(llm, app, tc: dict, attempt: int, phase: str) -> TestOutcome:
        """Mirror of `Evaluator._evaluate_one`: same retry-once policy, same records.

        Every evaluation is audited, including the first attempt of a retried pair —
        collapsing to one verdict per test case would erase the infra error rate that
        the validity gates read.
        """
        for infra_try in range(INFRA_RETRIES + 1):
            # An app that died is an APP failure, not a harness failure — the same
            # classification A/B use, so the agent repairs the real bug.
            crash = app_health_outcome(app, tc["test_id"])
            if crash:
                _audit_eval(crash, attempt, phase, infra_try,
                            "app_crashed" if not app.alive() else "app_unresponsive")
                return crash
            out = run_test(llm, state["browser"], tc, app.url)
            _audit_eval(out, attempt, phase, infra_try, out.error_cause)
            if not out.is_error:
                return out
            if out.error_cause == "browser_crash":
                # Rebuild ONLY for a dead driver, and close the old one first:
                # replacing it on every error leaked a Chromium per failure.
                _close_browser()
                state["browser"] = BrowserWorker()
        _audit({"kind": "test_excluded", "attempt": attempt, "phase": phase,
                "judge": "backbone", "tc": tc["test_id"], "cause": out.error_cause})
        return out

    def _audit_eval(out: TestOutcome, attempt: int, phase: str, infra_try: int,
                    cause: str) -> None:
        _audit({"kind": "test_eval", "attempt": attempt, "phase": phase,
                "judge": "backbone", "tc": out.test_id,
                "verdict": "error" if out.is_error else out.verdict, "cause": cause or "",
                "infra_try": infra_try, "report": out.report[:600],
                "n_actions": len(out.trajectory)})

    def _close_browser() -> None:
        try:
            if state["browser"]:
                state["browser"].close()
        except Exception:  # noqa: BLE001 — teardown must never mask a verdict
            pass
        state["browser"] = None

    def _cleanup() -> None:
        # OpenCode may exit without calling stop_app, and the harness kills this whole
        # process group when a cell times out — release everything we own so no Chromium,
        # executor thread, or deployed app is left behind. deploy.install_teardown wires
        # this to atexit AND to SIGTERM/SIGINT, which plain atexit does not cover.
        _close_browser()
        pool.shutdown(wait=False)
        if state["app"]:
            state["app"].stop()
            state["app"] = None

    deploy.install_teardown(also=_cleanup)

    async def run() -> None:
        async with mcp.server.stdio.stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    asyncio.run(run())


if __name__ == "__main__":
    main()
