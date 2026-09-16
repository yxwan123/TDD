"""Validity-gate regressions: unscorable cells must never look like zeros."""
import json



def _cell(tmp_path, name, evals, kinds=("done",)):
    """Write a minimal events file: evals = [(judge, verdict), ...]."""
    d = tmp_path / "events"
    d.mkdir(exist_ok=True)
    lines = []
    for i, (judge, verdict) in enumerate(evals):
        lines.append(json.dumps({"kind": "test_eval", "judge": judge, "tc": f"T{i}",
                                 "verdict": verdict, "phase": "final" if judge == "judge" else "whole"}))
    for k in kinds:
        lines.append(json.dumps({"kind": k, "tokens": {"dev": {"input": 10, "output": 5}}}))
    (d / f"{name}.jsonl").write_text("\n".join(lines) + "\n")
    return d / f"{name}.jsonl"


def test_oracle_incomplete_cell_is_not_scored_zero(tmp_path):
    """A cell whose every ORACLE evaluation errored is unscorable, not 0%.

    Regression: healthy loop verdicts pooled with a failed oracle final hid the
    failure from the error-rate gate, and metrics reported 0.0 — indistinguishable
    from an app that genuinely failed every test.
    """
    from analysis.gates import check_run
    from analysis.metrics import case_metrics
    from analysis.oracle_pass import pending

    f = _cell(tmp_path, "000001_A",
              [("backbone", "pass")] * 20 + [("judge", "error")] * 3)
    (tmp_path / "manifest.json").write_text(json.dumps(
        {"cases": ["000001"], "conditions": ["A"],
         "provenance": {"commit": "abc1234", "K": 5}}))

    m = case_metrics(f)
    assert m["final_acc"] is None, "unscorable cell must not report a number"
    assert m["oracle_incomplete"] is True
    assert m["final_n_valid"] == 0

    problems = check_run(tmp_path)
    assert any("ORACLE-INCOMPLETE" in p for p in problems), problems
    assert pending(tmp_path) == ["000001_A"], "must stay eligible for re-grading"


def test_scored_cell_still_passes(tmp_path):
    """The new gate must not fire on a healthy cell."""
    from analysis.gates import check_run
    from analysis.metrics import case_metrics

    f = _cell(tmp_path, "000001_A",
              [("backbone", "pass")] * 4 + [("judge", "pass"), ("judge", "fail")])
    (tmp_path / "manifest.json").write_text(json.dumps(
        {"cases": ["000001"], "conditions": ["A"],
         "provenance": {"commit": "abc1234", "K": 5}}))
    assert case_metrics(f)["final_acc"] == 50.0
    assert not any("ORACLE-INCOMPLETE" in p for p in check_run(tmp_path))


def test_per_tier_error_rate(tmp_path):
    """A failed oracle tier must be flagged even when the loop tier is healthy."""
    from analysis.gates import check_run
    _cell(tmp_path, "000001_A",
          [("backbone", "pass")] * 30 + [("judge", "error")] * 2 + [("judge", "pass")])
    (tmp_path / "manifest.json").write_text(json.dumps(
        {"cases": ["000001"], "conditions": ["A"], "provenance": {"commit": "abc1234"}}))
    problems = check_run(tmp_path)
    assert any("oracle final evaluations are infra errors" in p for p in problems), problems


def test_deferred_cell_not_flagged_as_missing_evaluations(tmp_path):
    """--defer-oracle: C and D legitimately log no test_eval; only DEFERRED should fire.

    Regression: D's only evaluation is the deferred final and C records agent-side
    testing as `agent_tool`, so the 'no test evaluations logged' gate fired on every
    deferred C/D cell — noise that made 'gates pass' harder to read.
    """
    from analysis.gates import check_run
    d = tmp_path / "events"; d.mkdir()
    (d / "000001_D.jsonl").write_text("\n".join([
        json.dumps({"kind": "start"}),
        json.dumps({"kind": "final_deferred", "attempt": 1}),
        json.dumps({"kind": "done", "tokens": {"dev": {"input": 10, "output": 5}}}),
    ]) + "\n")
    (tmp_path / "manifest.json").write_text(json.dumps(
        {"cases": ["000001"], "conditions": ["D"], "provenance": {"commit": "abc1234"}}))
    problems = check_run(tmp_path)
    assert not any("no test evaluations" in p for p in problems), problems
    assert any("DEFERRED" in p for p in problems), problems


def test_oracle_pass_resolves_case_ids_not_count(tmp_path):
    """gt_suites must key off the manifest's case ids, not their count.

    Regression: a --case-ids run holds an arbitrary subset, but oracle_pass did
    load_webgen(len(cases)) — the FIRST n of the seeded sample, a disjoint set.
    All 12 deferred Qwen cells died with KeyError before this was fixed.
    """
    from analysis.oracle_pass import gt_suites
    from tddev.data import load_webgen
    # a subset that is NOT a prefix of the seeded sample
    subset = [c["id"] for c in load_webgen(20)][10:15]
    prefix = {c["id"] for c in load_webgen(len(subset))}
    assert not (set(subset) & prefix), "test needs a non-prefix subset to be meaningful"
    (tmp_path / "manifest.json").write_text(json.dumps({"cases": subset}))
    suites = gt_suites(tmp_path)
    assert set(suites) == set(subset)
    assert all(suites[c] for c in subset), "every case must carry a GT suite"


def test_killed_session_fails_gates(tmp_path):
    """A wall-clock kill restarts the agent over partially edited files, so the cell is
    two sessions and the killed one's token snapshot is lost. It recorded `done`, so
    nothing else would have flagged it."""
    from analysis.gates import check_run

    (tmp_path / "events").mkdir()
    (tmp_path / "manifest.json").write_text(json.dumps(
        {"cases": ["000001"], "conditions": ["C"], "provenance": {}}))
    (tmp_path / "events" / "000001_C.jsonl").write_text("\n".join(json.dumps(e) for e in [
        {"kind": "start"},
        {"kind": "agent_tool", "tool": "run_tests"},
        {"kind": "test_eval", "judge": "judge", "verdict": "pass", "tc": "GT-01"},
        {"kind": "done", "tokens": {"dev": {"input": 5, "output": 1, "calls": 1}},
         "flags": ["opencode timed out (900s)"]},
    ]))
    problems = check_run(tmp_path)
    assert any("KILLED mid-run" in p for p in problems)
