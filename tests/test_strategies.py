"""Strategy loop semantics with mocked agent/evaluator (no LLM, browser, or server)."""
from unittest.mock import MagicMock

from tddev.strategies import incremental, whole_project, _report
from tddev.tester import TestOutcome
from tddev.config import MAX_ATTEMPTS

TCS = [{"test_id": f"TC-0{i}", "feature": f"f{i}", "steps": ["s"], "expected": "e"} for i in (1, 2)]


class ScriptedEvaluator:
    """Evaluator stub: scripted outcomes for loop (feedback) evals; records calls."""

    gt_test_cases = None  # strategies fall back to the converted suite

    def __init__(self, script):
        self.script = list(script)
        self.calls = []           # (suite_ids, scored)
        self.events = MagicMock()

    def evaluate(self, suite, attempt, phase, scored=False):
        self.calls.append(([tc["test_id"] for tc in suite], scored))
        if scored:
            return [TestOutcome(tc["test_id"], "pass") for tc in suite]
        return self.script.pop(0)

    def snapshot(self, tag):
        pass


def test_whole_project_stops_on_pass_then_final_oracle_eval():
    agent = MagicMock()
    ev = ScriptedEvaluator([
        [TestOutcome("TC-01", "fail", report="r"), TestOutcome("TC-02", "pass")],
        [TestOutcome("TC-01", "pass"), TestOutcome("TC-02", "pass")],
    ])
    whole_project(agent, ev, TCS)
    assert agent.implement.call_count == 1
    assert agent.fix.call_count == 1
    assert [s for _, s in ev.calls] == [False, False, True]  # loop, loop, final oracle


def test_whole_project_no_fix_after_last_attempt():
    agent = MagicMock()
    ev = ScriptedEvaluator([[TestOutcome("TC-01", "fail", report="r")] for _ in range(MAX_ATTEMPTS)])
    whole_project(agent, ev, TCS[:1])
    feedback_calls = [c for c in ev.calls if not c[1]]
    assert len(feedback_calls) == MAX_ATTEMPTS
    assert agent.fix.call_count == MAX_ATTEMPTS - 1  # never after the final loop evaluation
    assert ev.calls[-1][1] is True                    # oracle eval still happens


def test_incremental_full_regression_suite_abandon_and_final_eval():
    agent = MagicMock()

    def script():
        while True:
            yield None
    ev = ScriptedEvaluator([])

    def evaluate(suite, attempt, phase, scored=False):
        ev.calls.append(([tc["test_id"] for tc in suite], scored, phase))
        if scored:
            return [TestOutcome(tc["test_id"], "pass") for tc in suite]
        if phase.endswith("TC-01"):
            return [TestOutcome("TC-01", "pass")]
        return [TestOutcome(tc["test_id"], "fail", report="r") for tc in suite]
    ev.evaluate = evaluate
    incremental(agent, ev, TCS)
    feedback = [(ids, ph) for ids, s, ph in ev.calls if not s]
    assert feedback[0] == (["TC-01"], "incr:TC-01")
    assert all(ids == ["TC-01", "TC-02"] for ids, _ in feedback[1:])  # full regression suite
    assert len(feedback) == 1 + MAX_ATTEMPTS      # TC-02 exhausted its budget
    assert agent.fix.call_count == MAX_ATTEMPTS - 1
    final = [c for c in ev.calls if c[1]]
    assert len(final) == 1 and final[0][0] == ["TC-01", "TC-02"] and final[0][2] == "final"


def test_error_outcomes_do_not_reach_fix_report():
    outcomes = [TestOutcome("TC-01", "error", error_cause="browser_crash"),
                TestOutcome("TC-02", "fail", report="genuine failure")]
    rep = _report(outcomes, regression_ids=set())
    assert "TC-01" not in rep and "genuine failure" in rep



def test_partial_admits_immediately_and_does_not_poison():
    agent = MagicMock()
    calls = []

    def evaluate(suite, attempt, phase, scored=False):
        ids = [tc["test_id"] for tc in suite]
        calls.append((ids, scored, phase, attempt))
        if scored:
            return [TestOutcome(tc["test_id"], "pass") for tc in suite]
        if phase.endswith("TC-01"):
            return [TestOutcome("TC-01", "partial", report="half works")]
        # TC-02's batches: admitted TC-01 still partial (not a regression), TC-02 passes
        return [TestOutcome("TC-01", "partial"), TestOutcome("TC-02", "pass")]

    ev = ScriptedEvaluator([])
    ev.evaluate = evaluate
    incremental(agent, ev, TCS)
    feedback = [c for c in calls if not c[1]]
    assert len(feedback) == 2            # TC-01 admitted at attempt 1 despite partial
    assert agent.fix.call_count == 0     # no fix loops at all


def test_drop_below_admitted_level_is_regression():
    agent = MagicMock()

    def evaluate(suite, attempt, phase, scored=False):
        if scored:
            return [TestOutcome(tc["test_id"], "pass") for tc in suite]
        if phase.endswith("TC-01"):
            return [TestOutcome("TC-01", "pass")]
        return [TestOutcome("TC-01", "fail", report="broke it"),
                TestOutcome("TC-02", "pass")]  # pass->fail must block admission

    ev = ScriptedEvaluator([])
    ev.evaluate = evaluate
    incremental(agent, ev, TCS)
    assert agent.fix.call_count == MAX_ATTEMPTS - 1
    assert "REGRESSION" in agent.fix.call_args[0][0]


def test_all_error_batch_is_washed_not_fixed():
    from tddev.strategies import whole_project
    agent = MagicMock()
    err = [TestOutcome("TC-01", "error", error_cause="api_error"),
           TestOutcome("TC-02", "error", error_cause="api_error")]
    ev = ScriptedEvaluator([err, err])  # two washes -> loop gives up
    whole_project(agent, ev, TCS)
    assert agent.fix.call_count == 0                    # never fix("")
    feedback = [c for c in ev.calls if not c[1]]
    assert len(feedback) == 2                           # one retry, then stop


def test_incremental_current_error_is_washed_then_excluded():
    agent = MagicMock()
    logged = []

    def evaluate(suite, attempt, phase, scored=False):
        if scored:
            return [TestOutcome(tc["test_id"], "pass") for tc in suite]
        if phase.endswith("TC-01"):
            return [TestOutcome("TC-01", "error", error_cause="browser_crash")]
        return [TestOutcome("TC-02", "pass")]  # TC-01 excluded, not in suite

    ev = ScriptedEvaluator([])
    ev.evaluate = evaluate
    ev.events.log = lambda kind, **f: logged.append(kind)
    incremental(agent, ev, TCS)
    assert agent.fix.call_count == 0
    assert logged.count("attempt_washed") == 2
    assert "feature_excluded" in logged
    assert "feature_abandoned" not in logged
