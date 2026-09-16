"""Grade deferred finals: run the pinned oracle on preserved workspaces.

Used when a run was built with `--defer-oracle` (e.g. to postpone paid judge
calls). Reuses the production Evaluator so the appended finals are identical in
semantics to in-run ones (retry-once, exclusion, event format).

Usage: python -m analysis.oracle_pass <run_dir> [--workers N]
"""
from __future__ import annotations

import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tddev.browser import BrowserWorker
from tddev.config import JUDGE
from tddev.data import load_webgen
from tddev.llm import LLMClient, Usage
from tddev.runner import Events, _is_done
from tddev.strategies import Evaluator

_local = threading.local()


def browser() -> BrowserWorker:
    """One Playwright browser per worker thread; contexts are per test case."""
    if getattr(_local, "b", None) is None:
        _local.b = BrowserWorker()
    return _local.b


def pending(run_dir: Path) -> list[str]:
    """Completed cells that carry no oracle score yet.

    Two ways to get here: the final was deferred (`--defer-oracle`), or it ran and
    every evaluation errored out (rate limit, exhausted credit, browser crash) —
    which leaves the cell unscorable rather than zero, so it must be re-gradable.
    """
    out = []
    for f in sorted((run_dir / "events").glob("*.jsonl")):
        events = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        deferred = any(e.get("kind") == "final_deferred" for e in events)
        oracle = [e for e in events if e.get("kind") == "test_eval" and e.get("judge") == "judge"]
        scored = any(e.get("verdict") in ("pass", "partial", "fail") for e in oracle)
        if (deferred or oracle) and not scored and _is_done(f):
            out.append(f.stem)
    return out


def grade(run_dir: Path, cell: str, gt_by_case: dict) -> str:
    case = cell.rsplit("_", 1)[0]
    usage = Usage()
    events = Events(run_dir / "events" / f"{cell}.jsonl")
    try:
        judge = LLMClient(JUDGE["provider"], JUDGE["model"], usage, phase="tester_final")
        ev = Evaluator(run_dir / "workspaces" / cell, judge, judge, browser(), events,
                       gt_test_cases=gt_by_case[case])
        events.log("oracle_pass_start", note="deferred final graded post-build")
        ev.evaluate(gt_by_case[case], attempt=1, phase="final", scored=True)
        events.log("oracle_pass_done", tokens=usage.by_phase)
        return f"{cell}: graded"
    except Exception as e:  # noqa: BLE001 — recorded, never silently dropped
        events.log("oracle_pass_crashed", error=f"{type(e).__name__}: {e}")
        return f"{cell}: CRASHED {e}"
    finally:
        events.close()


def gt_suites(run_dir: Path) -> dict:
    """Ground-truth suites for THIS run's cases, keyed by case id.

    Must be driven by the manifest's case list, not by len(cases): a run built
    with `--case-ids` holds an arbitrary subset, while load_webgen(n) returns the
    FIRST n of the seeded sample. Using the count made the two sets disjoint and
    every grade died with a KeyError. Pool size mirrors run.py's --case-ids path.
    """
    want = json.loads((run_dir / "manifest.json").read_text())["cases"]
    pool = {c["id"]: c["gt_test_cases"] for c in load_webgen(max(25, len(want)))}
    missing = [c for c in want if c not in pool]
    if missing:
        raise SystemExit(f"cases not found in the seeded pool: {missing}")
    return {c: pool[c] for c in want}


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    workers = 2
    for a in sys.argv[1:]:
        if a.startswith("--workers"):
            workers = int(a.split("=", 1)[1]) if "=" in a else workers
    run_dir = Path(args[0])
    gt_by_case = gt_suites(run_dir)
    todo = pending(run_dir)
    print(f"{len(todo)} cells to grade: {todo}", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(lambda c: grade(run_dir, c, gt_by_case), todo):
            print(res, flush=True)
    print("oracle pass complete", flush=True)


if __name__ == "__main__":
    main()
