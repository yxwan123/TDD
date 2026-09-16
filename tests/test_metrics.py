"""Unit tests for the two-tier metrics and the error-exclusion policy."""
import json

from analysis.metrics import case_metrics
from analysis.gates import check_run


def _write_events(tmp_path, records, name="000001_A.jsonl"):
    d = tmp_path / "events"
    d.mkdir(exist_ok=True)
    f = d / name
    f.write_text("\n".join(json.dumps(r) for r in records))
    return f


def _eval(tc, verdict, attempt=1, phase="whole", judge="backbone"):
    return {"t": 0, "kind": "test_eval", "tc": tc, "verdict": verdict,
            "attempt": attempt, "phase": phase, "judge": judge}


def _final(tc, verdict):
    return _eval(tc, verdict, phase="final", judge="judge")


DONE = {"t": 0, "kind": "done", "tokens": {"dev": {"input": 100, "output": 10, "calls": 1}}, "flags": []}


def test_headline_uses_only_oracle_final_eval(tmp_path):
    f = _write_events(tmp_path, [
        _eval("TC-01", "fail", 1), _eval("TC-01", "pass", 2),   # loop-internal
        _final("TC-01", "fail"),                                 # oracle disagrees
        _final("TC-02", "pass"), DONE])
    m = case_metrics(f)
    assert m["final_acc"] == 50.0            # oracle verdicts only
    assert m["curve_acc"][1] == 0.0 and m["curve_acc"][2] == 100.0  # backbone curve
    assert m["final_n_valid"] == 2


def test_curve_acc_at_k_and_partial(tmp_path):
    f = _write_events(tmp_path, [
        _eval("TC-01", "fail", 1), _eval("TC-01", "partial", 2),
        _eval("TC-02", "pass", 1),
        _final("TC-01", "partial"), _final("TC-02", "pass"), DONE])
    m = case_metrics(f)
    assert m["curve_acc"][1] == 50.0
    assert m["curve_acc"][2] == 75.0
    assert m["final_acc"] == 75.0


def test_error_outcomes_excluded_from_final(tmp_path):
    f = _write_events(tmp_path, [
        _final("TC-01", "pass"),
        _eval("TC-02", "error", phase="final", judge="judge"),
        _eval("TC-02", "error", phase="final", judge="judge"), DONE])
    m = case_metrics(f)
    assert m["final_n_valid"] == 1 and m["excluded"] == ["TC-02"]
    assert m["final_acc"] == 100.0


def test_gate_requires_oracle_final_eval(tmp_path):
    _write_events(tmp_path, [_eval("TC-01", "pass", 1), DONE])
    problems = check_run(tmp_path)
    assert any("no scored (oracle) final evaluation" in p for p in problems)


def test_gate_flags_missing_condition_c_tool_calls(tmp_path):
    _write_events(tmp_path, [_final("TC-01", "pass"), DONE], name="000001_C.jsonl")
    problems = check_run(tmp_path)
    assert any("never called the TDD test tool" in p for p in problems)


def test_gate_passes_condition_c_with_tool_calls(tmp_path):
    import json as j
    (tmp_path / "manifest.json").write_text(j.dumps(
        {"cases": ["000001"], "conditions": ["C"]}))
    _write_events(tmp_path, [
        {"t": 0, "kind": "agent_tool", "tool": "run_tests", "verdicts": {}},
        _final("TC-01", "pass"), DONE], name="000001_C.jsonl")
    assert not check_run(tmp_path)


def test_gate_flags_missing_cells_from_manifest(tmp_path):
    import json as j
    (tmp_path / "manifest.json").write_text(j.dumps(
        {"cases": ["000001", "000002"], "conditions": ["A", "B"]}))
    _write_events(tmp_path, [_final("TC-01", "pass"), DONE], name="000001_A.jsonl")
    problems = check_run(tmp_path)
    assert any("3 cells MISSING" in p for p in problems)


def test_gate_flags_absent_manifest(tmp_path):
    _write_events(tmp_path, [_final("TC-01", "pass"), DONE])
    assert any("no manifest.json" in p for p in check_run(tmp_path))


def test_is_done_tolerates_post_hoc_appends(tmp_path):
    import json as j
    from tddev.runner import _is_done
    f = tmp_path / "x.jsonl"
    f.write_text(j.dumps({"kind": "start"}) + "\n")
    assert not _is_done(f)
    with open(f, "a") as fh:
        fh.write(j.dumps({"kind": "done", "tokens": {}}) + "\n")
    assert _is_done(f)
    with open(f, "a") as fh:  # post-hoc refinal append must not un-complete the cell
        fh.write(j.dumps({"kind": "test_eval", "tc": "GT-01", "verdict": "pass",
                          "phase": "final", "judge": "judge", "refinal": "x"}) + "\n")
    assert _is_done(f)
    assert not _is_done(tmp_path / "missing.jsonl")


def test_defer_oracle_skips_scored_final(tmp_path):
    """defer_oracle: scored final logs final_deferred and never touches the judge."""
    from tddev.strategies import Evaluator

    class Boom:
        def chat(self, *a, **k):
            raise AssertionError("judge_llm must NOT be called when defer_oracle=True")

    logged = []
    class Ev:
        def log(self, kind, **f): logged.append((kind, f))

    ev = Evaluator(tmp_path, feedback_llm=None, judge_llm=Boom(),
                   browser_worker=None, events=Ev(), gt_test_cases=None,
                   defer_oracle=True)
    out = ev.evaluate([{"test_id": "GT-01"}], attempt=1, phase="final", scored=True)
    assert out == []
    assert logged and logged[0][0] == "final_deferred"
    assert logged[0][1]["n_tcs"] == 1


def test_hybrid_combo_routes_feedback_to_a_different_model():
    """apidev_qwen397or_fbsonnet: Qwen builds, Sonnet gives loop feedback."""
    from tddev.config import Combo
    plain = Combo.resolve("apidev_qwen397or")
    assert plain.fb_model == plain.model and not plain.is_hybrid   # default: backbone
    hy = Combo.resolve("apidev_qwen397or_fbsonnet")
    assert hy.model == plain.model and hy.provider == plain.provider  # same builder
    assert hy.fb_model == Combo.resolve("apidev_sonnet").model        # Sonnet feedback
    assert hy.fb_provider == "anthropic" and hy.is_hybrid


def test_resume_refuses_commit_mismatch(tmp_path, monkeypatch):
    """Resuming across a harness change must raise, not relabel old cells.

    Regression: the manifest validated combo/model but not the commit, so reusing
    a run id after a code change skipped the old cells, overwrote the recorded
    commit with the current one, and presented mixed data as new-harness data.
    """
    import json
    import pytest
    from tddev.config import Combo
    from tddev.runner import _write_manifest

    combo = Combo.resolve("apidev_sonnet")
    cases = [{"id": "000001"}]
    _write_manifest(tmp_path, "apidev_sonnet", combo, cases, ["A"], workers=1)
    mf = json.loads((tmp_path / "manifest.json").read_text())
    original_commit = mf["provenance"]["commit"]

    # same commit -> resume is allowed and extends the run
    _write_manifest(tmp_path, "apidev_sonnet", combo, cases, ["B"], workers=1)
    assert json.loads((tmp_path / "manifest.json").read_text())["conditions"] == ["A", "B"]

    # a different commit -> refused, and the manifest is left untouched
    mf["provenance"]["commit"] = "deadbee"
    (tmp_path / "manifest.json").write_text(json.dumps(mf))
    with pytest.raises(RuntimeError, match="resume refused"):
        _write_manifest(tmp_path, "apidev_sonnet", combo, cases, ["A"], workers=1)
    after = json.loads((tmp_path / "manifest.json").read_text())
    assert after["provenance"]["commit"] == "deadbee" != original_commit


def test_resume_refuses_changed_attempt_budget(tmp_path):
    """K is part of what a number means: changing it must also block resume."""
    import json
    import pytest
    from tddev.config import Combo
    from tddev.runner import _write_manifest

    combo = Combo.resolve("apidev_sonnet")
    _write_manifest(tmp_path, "apidev_sonnet", combo, [{"id": "000001"}], ["A"], workers=1)
    mf = json.loads((tmp_path / "manifest.json").read_text())
    mf["provenance"]["K"] = 2
    (tmp_path / "manifest.json").write_text(json.dumps(mf))
    with pytest.raises(RuntimeError, match="resume refused: K=2"):
        _write_manifest(tmp_path, "apidev_sonnet", combo, [{"id": "000001"}], ["A"], workers=1)


def test_lock_released_when_manifest_validation_fails(tmp_path, monkeypatch):
    """A refused resume must not strand the run's .lock.

    Regression: lock.write_text() and _write_manifest() sat outside the
    try/finally, so the provenance guard raising left the lock behind and the
    NEXT attempt failed with "locked by another process" — hiding the real cause.
    """
    import json
    import pytest
    from tddev import runner
    from tddev.config import RUNS_DIR

    run_id = "unit_lock_release"
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "manifest.json").write_text(json.dumps(
        {"combo": "apidev_sonnet", "model": "claude-sonnet-4-6", "provider": "anthropic",
         "feedback_model": "claude-sonnet-4-6", "cases": [], "conditions": [],
         "provenance": {"commit": "deadbee"}}))          # forces a commit mismatch
    try:
        with pytest.raises(RuntimeError, match="resume refused"):
            runner.run_experiment("apidev_sonnet", [{"id": "000001"}], ["A"], run_id, workers=1)
        assert not (run_dir / ".lock").exists(), "lock must be released on a refused resume"
    finally:
        import shutil
        shutil.rmtree(run_dir, ignore_errors=True)
