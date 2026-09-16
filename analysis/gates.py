"""Automated validity gates (from rq2_plan.md's framework). Run after every
experiment; a run whose gates fail must not be reported."""
from __future__ import annotations

import json
from pathlib import Path

from .metrics import read_events


def check_run(run_dir: Path) -> list[str]:
    """Returns a list of human-readable violations (empty = all gates pass)."""
    problems = []
    files = sorted((run_dir / "events").glob("*.jsonl"))
    if not files:
        return ["no events files at all"]
    manifest = run_dir / "manifest.json"
    if manifest.exists():
        m = json.loads(manifest.read_text())
        have = {f.stem for f in files}
        missing = [f"{c}_{cond}" for c in m.get("cases", [])
                   for cond in m.get("conditions", []) if f"{c}_{cond}" not in have]
        if missing:
            problems.append(f"{len(missing)} cells MISSING entirely: {', '.join(missing[:8])}"
                            + (" …" if len(missing) > 8 else ""))
    else:
        problems.append("no manifest.json — completeness cannot be verified")
    for f in files:
        case_cond = f.stem
        cond = case_cond.rsplit("_", 1)[1]
        events = read_events(f)
        kinds = [e["kind"] for e in events]
        if "done" not in kinds:
            problems.append(f"{case_cond}: no done record ({'crashed' if 'crashed' in kinds else 'incomplete'})")
            continue
        done = next(e for e in events if e["kind"] == "done")
        # A wall-clock kill restarts the agent over partially edited files, so the cell
        # is really two sessions and its token accounting loses the killed one. Such a
        # cell must not pass silently just because it eventually recorded `done`.
        flags = done.get("flags", []) or []
        stale = [f for f in flags if "timed out" in f]
        if stale:
            problems.append(f"{case_cond}: agent session was KILLED mid-run and restarted "
                            f"({'; '.join(stale)}) — the cell spans two sessions and its "
                            f"token totals are incomplete; re-run it")
        tokens = done.get("tokens", {})
        if not any(v.get("input", 0) > 0 for v in tokens.values()):
            problems.append(f"{case_cond}: zero tokens recorded — LLM never called")
        evals = [e for e in events if e["kind"] == "test_eval"]
        deferred = "final_deferred" in kinds
        # Under --defer-oracle a cell can legitimately log no test_eval at all:
        # D's only evaluation IS the deferred final, and C records its agent-side
        # testing as `agent_tool`. The DEFERRED gate below already reports those,
        # so flagging them here too was a false positive.
        if not evals and "judge_eval" not in kinds and not deferred:
            problems.append(f"{case_cond}: no test evaluations logged")
        if evals and not any(e.get("judge") == "judge" for e in evals) and not deferred:
            problems.append(f"{case_cond}: no scored (oracle) final evaluation")
        if deferred and not any(e.get("judge") == "judge" for e in evals):
            problems.append(f"{case_cond}: ORACLE FINAL DEFERRED — not yet scored (run oracle pass)")
        if cond == "B":
            phases = {e.get("phase", "") for e in evals}
            if not any(p.startswith("incr:") for p in phases):
                problems.append(f"{case_cond}: condition B shows no per-feature granularity")
        if cond == "C":
            tool_calls = [e for e in events if e["kind"] == "agent_tool"]
            if not any(e.get("tool") in ("run_tests", "run_judge") for e in tool_calls):
                problems.append(f"{case_cond}: condition C — agent never called the TDD test tool")
        # Error rates are checked PER TIER. Pooling them let a healthy loop tier
        # (dozens of good verdicts) mask an oracle final that failed outright.
        for tier, tier_evals in (("loop", [e for e in evals if e.get("judge") == "backbone"]),
                                 ("oracle final", [e for e in evals if e.get("judge") == "judge"])):
            err = [e for e in tier_evals if e.get("verdict") == "error"]
            if tier_evals and len(err) > 0.5 * len(tier_evals):
                problems.append(f"{case_cond}: >50% of {tier} evaluations are infra errors "
                                f"({len(err)}/{len(tier_evals)}) — environment unhealthy")
        # The decisive one: the oracle ran but never produced a single genuine
        # verdict, so this cell has no score at all. Without this gate it reports
        # as 0.0% and passes — indistinguishable from an app that failed everything.
        oracle_evals = [e for e in evals if e.get("judge") == "judge"]
        if oracle_evals and not any(e.get("verdict") in ("pass", "partial", "fail")
                                    for e in oracle_evals):
            problems.append(f"{case_cond}: ORACLE-INCOMPLETE — {len(oracle_evals)} oracle "
                            f"evaluations, none produced a verdict; cell is unscorable. "
                            f"Re-grade with: python -m analysis.oracle_pass <run_dir>")
    return problems
