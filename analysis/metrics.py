"""Canonical metrics from events JSONL. Single definition used by every table.

Two tiers of evaluation (see strategies.Evaluator):
- HEADLINE accuracy: the single scored `final` evaluation per (case, condition),
  judged by the pinned oracle model. This is what the paper's main tables report.
- LOOP-INTERNAL curves (RQ4 / acc@k): the A/B fix-loops' own evaluations, judged by
  the combination backbone (part of the system under test). Labeled as such.

Within a tier: for each test case take its genuine (non-error) verdicts in
chronological order; its result at budget k is the best among the first k
(pass > partial > fail). accuracy = (N_pass + 0.5*N_partial) / N_valid * 100,
where N_valid excludes test cases that produced only error outcomes.
"""
from __future__ import annotations

import json
from pathlib import Path

RANK = {"pass": 2, "partial": 1, "fail": 0}
SCORE = {"pass": 1.0, "partial": 0.5, "fail": 0.0}
K_MAX = 5


def read_events(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def _verdicts(events: list[dict], judge: str) -> dict[str, list[str]]:
    """tc_id -> chronological genuine verdicts for one judge tier."""
    out: dict[str, list[str]] = {}
    for e in events:
        if e.get("kind") == "test_eval" and e.get("judge") == judge and e.get("verdict") in RANK:
            out.setdefault(e["tc"], []).append(e["verdict"])
    return out


def _acc_at_k(verdicts: dict[str, list[str]], k: int) -> float | None:
    """None when there is nothing to score — NOT 0.0. A cell whose every evaluation
    was an infrastructure error (e.g. the oracle ran out of credit) scored 0.0 under
    the old behaviour, which is indistinguishable from an app that genuinely failed
    every test. Unscorable cells must be excluded and re-graded, not counted as zero."""
    if not verdicts:
        return None
    total = sum(SCORE[max(vs[:k], key=RANK.get, default="fail")] for vs in verdicts.values())
    return round(100.0 * total / len(verdicts), 1)


def case_metrics(events_path: Path) -> dict:
    """Metrics for one (case, condition) events file."""
    events = read_events(events_path)
    final = _verdicts(events, "judge")
    curve = _verdicts(events, "backbone")
    all_tcs = {e["tc"] for e in events if e.get("kind") == "test_eval"}
    # excluded = TCs the ORACLE saw but never got a genuine verdict for
    final_seen = {e["tc"] for e in events
                  if e.get("kind") == "test_eval" and e.get("judge") == "judge"}
    done = next((e for e in events if e["kind"] in ("done", "crashed")), {})
    tokens = done.get("tokens", {})
    return {
        "final_acc": _acc_at_k(final, 1),
        "final_n_valid": len(final),
        # the oracle produced no genuine verdict for ANY test case: unscorable, and
        # still eligible for re-grading against the preserved workspace
        "oracle_incomplete": not final,
        "excluded": sorted(final_seen - set(final)),
        "curve_acc": {k: _acc_at_k(curve, k) for k in range(1, K_MAX + 1)} if curve else None,
        "curve_n_valid": len(curve),
        "n_total": len(all_tcs),
        "crashed": done.get("kind") == "crashed" if done else True,
        "flags": done.get("flags", []),
        "tokens": tokens,
        "tokens_total": sum(v["input"] + v["output"] for v in tokens.values()) if tokens else 0,
        # RQ4 cost basis: development + loop testing. The scored oracle final is a
        # measurement cost, identical in every condition, so it is excluded.
        "build_tokens": sum(v["input"] + v["output"] for ph, v in tokens.items()
                            if ph != "tester_final") if tokens else 0,
    }


def run_metrics(run_dir: Path) -> dict:
    """{(case_id, condition): case_metrics} for every events file."""
    out = {}
    for f in sorted((run_dir / "events").glob("*.jsonl")):
        case_id, cond = f.stem.rsplit("_", 1)
        out[(case_id, cond)] = case_metrics(f)
    return out


def condition_summary(run_dir: Path) -> dict:
    """Per-condition means across cases: headline final acc + loop-internal curve."""
    per = run_metrics(run_dir)
    conds = sorted({c for _, c in per})
    summary = {}
    for cond in conds:
        live = [(cid, m) for (cid, c), m in per.items() if c == cond and not m["crashed"]]
        crashed = [cid for (cid, c), m in per.items() if c == cond and m["crashed"]]
        # unscorable cells are reported, never averaged in as zeros
        unscored = [cid for cid, m in live if m["oracle_incomplete"]]
        cells = [m for cid, m in live if not m["oracle_incomplete"]]
        if not cells:
            summary[cond] = {"crashed_cases": crashed, "oracle_incomplete_cases": unscored}
            continue
        curve_cells = [m for m in cells if m["curve_acc"]]
        summary[cond] = {
            "n_cases": len(cells),
            "crashed_cases": crashed,
            "oracle_incomplete_cases": unscored,
            "final_acc": round(sum(m["final_acc"] for m in cells) / len(cells), 1),
            "curve_acc": {k: round(sum(m["curve_acc"][k] for m in curve_cells) / len(curve_cells), 1)
                          for k in range(1, K_MAX + 1)} if curve_cells else None,
            "n_valid": sum(m["final_n_valid"] for m in cells),
            "n_excluded": sum(len(m["excluded"]) for m in cells),
            "tokens_total": sum(m["tokens_total"] for m in cells),
            "build_tokens": sum(m["build_tokens"] for m in cells),
        }
    return summary
