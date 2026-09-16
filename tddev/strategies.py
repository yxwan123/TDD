"""The four orchestration strategies (paper conditions A–D).

A  Whole-Project : implement all -> [deploy -> test all -> fix] x K
B  Incremental   : per feature: implement -> [deploy -> test feature+regressions -> fix] x K
C  Agentic-TDD   : one agent call with deploy/test tools; one final external evaluation
D  Non-TDD       : one agent call; one final external evaluation

Error policy (decided 2026-07-15): tester `error` outcomes are retried once per
evaluation; persistent errors are logged as excluded and neither consume attempt
budgets nor appear in failure reports. `Evaluator` owns deployment + testing so
all strategies share identical measurement machinery.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from . import deploy
from .config import INFRA_RETRIES, MAX_ATTEMPTS
from .tester import TestOutcome, run_test

RANK = {"pass": 2, "partial": 1, "fail": 0}

log = logging.getLogger("tddev.strategy")


def app_health_outcome(app, tc_id: str) -> TestOutcome | None:
    """None if the app is usable; a genuine-FAIL outcome if it crashed or hung.

    An app that dies mid-run is an app defect, not a harness defect: it was
    reachable at deploy time, so whatever killed it came from the generated code.
    Shared by the A/B/D evaluator and condition C's agent-facing `run_tests` so a
    crash is classified identically in every strategy (it previously reached C's
    agent as "testing infrastructure issue", which is feedback for the wrong bug).
    """
    if app.healthy():
        return None
    if app.alive() and app.healthy(timeout=20):
        return None  # slow under load, not broken
    detail = ("exited rc=" + str(app.proc.returncode) if not app.alive()
              else "alive but not answering HTTP within 20s")
    return TestOutcome(tc_id, "fail", report=(
        f"The application became unusable while tests were running ({detail}; "
        "it was reachable at deploy time). Server output:\n"
        + (app.project_dir / ".server.log").read_text()[-1500:]))


@dataclass
class Evaluator:
    """Deploys the project and evaluates test cases, with infra-error retry.

    Two testers: `feedback_llm` (the combination's backbone — part of the system
    under test; drives the A/B fix loops) and `judge_llm` (the pinned oracle).
    Scored final evaluations run single-shot at temperature 0 on the
    GROUND-TRUTH benchmark tests (`gt_test_cases`); loop evaluations run
    single-shot on the converted suites.
    """
    project_dir: Path
    feedback_llm: object   # LLMClient (backbone)
    judge_llm: object      # LLMClient (pinned judge, scored evals only)
    browser_worker: object  # BrowserWorker
    events: object          # runner.Events
    gt_test_cases: list | None = None
    defer_oracle: bool = False   # skip the scored final (run oracle separately later)

    def evaluate(self, test_cases: list[dict], attempt: int, phase: str,
                 scored: bool = False) -> list[TestOutcome]:
        """One deployment, all given test cases. Deploy failure yields genuine
        `fail` outcomes (agent-caused) unless the project was never written."""
        judge = "judge" if scored else "backbone"
        if scored and self.defer_oracle:
            # backbone build + feedback already ran; defer the paid oracle pass.
            # The shipped workspace is preserved for a later scored run.
            self.events.log("final_deferred", attempt=attempt, phase=phase,
                            n_tcs=len(test_cases))
            return []
        try:
            app = deploy.start(self.project_dir)
        except deploy.DeployError as e:
            self.events.log("deploy_failed", attempt=attempt, phase=phase, judge=judge,
                            detail=str(e)[:500])
            outcomes = [TestOutcome(tc["test_id"], "fail",
                                    report=f"Server failed to start.\n{e.report}") for tc in test_cases]
            for o in outcomes:  # every scored/feedback outcome must reach the event log
                self.events.log("test_eval", attempt=attempt, phase=phase, judge=judge,
                                tc=o.test_id, verdict="fail", cause="", infra_try=0,
                                report=o.report[:600], n_actions=0)
            return outcomes
        try:
            outcomes = []
            for tc in test_cases:
                outcomes.append(self._evaluate_one(app, tc, attempt, phase, scored))
            return outcomes
        finally:
            app.stop()

    def _evaluate_one(self, app, tc: dict, attempt: int, phase: str, scored: bool) -> TestOutcome:
        llm = self.judge_llm if scored else self.feedback_llm
        judge = "judge" if scored else "backbone"
        for infra_try in range(INFRA_RETRIES + 1):
            crash = self._app_health_outcome(app, tc, attempt, phase, judge, infra_try)
            if crash:
                return crash
            out = run_test(llm, self.browser_worker, tc, app.url)
            self.events.log("test_eval", attempt=attempt, phase=phase, judge=judge,
                            tc=tc["test_id"], verdict=out.verdict, cause=out.error_cause,
                            infra_try=infra_try, report=out.report[:600],
                            n_actions=len(out.trajectory))
            if not out.is_error:
                return out
        self.events.log("test_excluded", attempt=attempt, phase=phase, judge=judge,
                        tc=tc["test_id"], cause=out.error_cause)
        return out  # still `error`; caller must exclude it

    def _app_health_outcome(self, app, tc, attempt, phase, judge, infra_try) -> TestOutcome | None:
        """None if the app is usable; a genuine-fail outcome if it crashed/hung."""
        out = app_health_outcome(app, tc["test_id"])
        if out is None:
            return None
        self.events.log("test_eval", attempt=attempt, phase=phase, judge=judge,
                        tc=tc["test_id"], verdict="fail",
                        cause="app_crashed" if not app.alive() else "app_unresponsive",
                        infra_try=infra_try, report=out.report[:600], n_actions=0)
        return out


    def snapshot(self, tag: str) -> None:
        snapshot_workspace(self.project_dir, tag)



def snapshot_workspace(project_dir: Path, tag: str) -> None:
    """Preserve a workspace state (sans node_modules) for post-hoc re-scoring.

    Module-level so the MCP server — which owns the loops on the OpenCode path — can
    write snapshots under the SAME tags `analysis/gt_bestk.py` looks for:
    `attempt_{n}` for Whole-Project, `{tc_id}_attempt_{n}` for Incremental.
    """
    import shutil
    dst = project_dir.parent / f"{project_dir.name}_snapshots" / tag
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(project_dir, dst, ignore=shutil.ignore_patterns(
        # .git: OpenCode cells are their own git repos (project isolation), and the
        # object store would otherwise be copied into every snapshot.
        "node_modules", ".server.log", "*_snapshots", ".git"))


def _genuine(outcomes: list[TestOutcome]) -> list[TestOutcome]:
    return [o for o in outcomes if not o.is_error]


def _all_pass(outcomes: list[TestOutcome]) -> bool:
    g = _genuine(outcomes)
    return bool(g) and all(o.verdict == "pass" for o in g)


def _report(outcomes: list[TestOutcome], regression_ids: set[str]) -> str:
    """Failure report for the dev agent: genuine failures only, deduplicated."""
    fails = [o for o in _genuine(outcomes) if o.verdict != "pass"]
    lines, seen = [], set()
    for o in fails:
        tag = "REGRESSION (this previously passed)" if o.test_id in regression_ids else "failure"
        head = o.report.splitlines()[0] if o.report else ""
        key = (tag, head)
        if key in seen:
            lines.append(f"[{o.test_id}] {tag}: same as above")
            continue
        seen.add(key)
        lines.append(f"[{o.test_id}] {tag} ({o.verdict}):\n{o.report}")
    return "\n\n".join(lines)


# -- strategies --------------------------------------------------------------


def whole_project(agent, evaluator: Evaluator, test_cases: list[dict]) -> None:
    agent.implement(test_cases)
    attempt, washes = 1, 0
    while attempt <= MAX_ATTEMPTS:
        outcomes = evaluator.evaluate(test_cases, attempt, phase="whole")  # backbone feedback
        evaluator.snapshot(f"attempt_{attempt}")
        if _all_pass(outcomes):
            break
        report = _report(outcomes, regression_ids=set())
        if not report:  # no genuine verdicts (all errored): wash — attempt not consumed
            washes += 1
            evaluator.events.log("attempt_washed", attempt=attempt, phase="whole")
            if washes > 1:
                break  # environment persistently broken; exclusions are on record
            continue
        if attempt < MAX_ATTEMPTS:  # no wasted fix() after the final loop evaluation
            agent.fix(report)
        attempt += 1
    evaluator.evaluate(evaluator.gt_test_cases or test_cases, attempt=1, phase="final", scored=True)


def incremental(agent, evaluator: Evaluator, test_cases: list[dict]) -> None:
    """A feature is admitted once its test reaches at least `partial`; each admitted
    feature carries its admitted level, and a regression is a drop BELOW that level
    (pass->partial/fail, partial->fail). Admitted-partial features therefore never
    poison later batches."""
    admitted: list[tuple[dict, str]] = []  # (test case, admitted level)
    for tc in test_cases:
        agent.implement_feature(tc, test_cases)
        attempt, washes, admitted_now = 1, 0, False
        while attempt <= MAX_ATTEMPTS:
            suite = [t for t, _ in admitted] + [tc]  # full regression suite
            outcomes = evaluator.evaluate(suite, attempt, phase=f"incr:{tc['test_id']}")
            evaluator.snapshot(f"{tc['test_id']}_attempt_{attempt}")
            levels = {t["test_id"]: lvl for t, lvl in admitted}
            ok, report = _incremental_check(outcomes, levels, tc["test_id"])
            if ok:
                cur = next(o.verdict for o in outcomes
                           if o.test_id == tc["test_id"] and not o.is_error)
                admitted.append((tc, cur))
                evaluator.events.log("feature_admitted", tc=tc["test_id"], level=cur,
                                     attempt=attempt)
                admitted_now = True
                break
            if not report:  # current feature excluded by infra, no genuine problems:
                washes += 1  # wash — attempt not consumed, no fix on an empty report
                evaluator.events.log("attempt_washed", attempt=attempt,
                                     phase=f"incr:{tc['test_id']}")
                if washes > 1:
                    evaluator.events.log("feature_excluded", tc=tc["test_id"],
                                         cause="infra_error")
                    break
                continue
            if attempt < MAX_ATTEMPTS:
                agent.fix(report)
            attempt += 1
        if not admitted_now and washes <= 1 and attempt > MAX_ATTEMPTS:
            evaluator.events.log("feature_abandoned", tc=tc["test_id"])
    evaluator.evaluate(evaluator.gt_test_cases or test_cases, attempt=1, phase="final", scored=True)


def _incremental_check(outcomes: list[TestOutcome], admitted_levels: dict[str, str],
                       current_id: str) -> tuple[bool, str]:
    """Admission check + level-aware failure report for one Incremental batch."""
    genuine = {o.test_id: o for o in _genuine(outcomes)}
    cur = genuine.get(current_id)
    problems = []
    for tid, level in admitted_levels.items():
        o = genuine.get(tid)
        if o is not None and RANK[o.verdict] < RANK[level]:
            problems.append((o, f"REGRESSION (was {level}, now {o.verdict})"))
    if cur is None:
        return False, _lines(problems)  # current excluded by infra error: cannot admit
    if RANK[cur.verdict] < RANK["partial"]:
        problems.append((cur, f"failure ({cur.verdict})"))
    return (not problems, _lines(problems))


def _lines(problems: list[tuple[TestOutcome, str]]) -> str:
    lines, seen = [], set()
    for o, tag in problems:
        head = o.report.splitlines()[0] if o.report else ""
        if (tag, head) in seen:
            lines.append(f"[{o.test_id}] {tag}: same as above")
            continue
        seen.add((tag, head))
        lines.append(f"[{o.test_id}] {tag}:\n{o.report}")
    return "\n\n".join(lines)


def agentic(agent, evaluator: Evaluator, test_cases: list[dict]) -> None:
    agent.implement(test_cases, tdd=True)
    getattr(agent, "_tdd_cleanup", lambda: None)()  # agent's server must not outlive its session
    evaluator.evaluate(evaluator.gt_test_cases or test_cases, attempt=1, phase="final", scored=True)


def baseline(agent, evaluator: Evaluator, test_cases: list[dict]) -> None:
    agent.implement(test_cases)
    evaluator.evaluate(evaluator.gt_test_cases or test_cases, attempt=1, phase="final", scored=True)


def oc_session(agent, evaluator: Evaluator, test_cases: list[dict]) -> None:
    """OpenCode: EVERY condition is one autonomous session, then the scored final.

    An autonomous CLI agent cannot be driven through an external attempt loop without
    fighting it, so the loop moves inside: the agent decides when to test, while the MCP
    server decides what a test reveals (full suite / current feature + regressions /
    anything) and refuses once the attempt budget is spent. Loop-internal verdicts reach
    the event log through the MCP audit file, so `analysis/` sees the same `test_eval`
    records it sees on the APIDev path.
    """
    agent.run_session(test_cases)
    evaluator.evaluate(evaluator.gt_test_cases or test_cases, attempt=1,
                       phase="final", scored=True)


STRATEGIES = {"A": whole_project, "B": incremental, "C": agentic, "D": baseline}
# independent repeats of the Non-TDD baseline (best-of-k comparison vs the loops' K=5)
STRATEGIES.update({f"D{i}": baseline for i in range(2, 6)})
