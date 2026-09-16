"""Benchmark loading and reproducible sampling."""
from __future__ import annotations

import json
import random
from pathlib import Path

from .config import DATA_DIR, SEED


def load_webgen(n: int, seed: int = SEED,
                bench: Path = DATA_DIR / "test.jsonl",
                converted: Path = DATA_DIR / "converted_test_cases.jsonl",
                require_converted: bool = True) -> list[dict]:
    """Sample n WebGen-Bench cases (fixed seed) joined with their converted test cases.

    `require_converted=False` for consumers that only need the requirement and the
    ground-truth criteria (Stage-1 coverage). Converted suites exist for a subset of
    the benchmark and are the RQ2 development target; demanding them everywhere would
    cap Stage-1 evaluation at that subset for no reason.
    """
    items = [json.loads(l) for l in bench.read_text().splitlines() if l.strip()]
    tcs = {r["id"]: r["test_cases"] for r in
           (json.loads(l) for l in converted.read_text().splitlines() if l.strip())}
    sample = random.Random(seed).sample(items, min(n, len(items)))
    for it in sample:
        it["test_cases"] = tcs.get(it["id"], [])
        # Ground-truth benchmark tests (raw ui_instruct): the scored final oracle
        # evaluation runs on THESE; the converted suites drive development/loops.
        it["gt_test_cases"] = [
            {"test_id": f"GT-{i + 1:02d}", "feature": (u.get("task") or "")[:80],
             "steps": [u.get("task", "")], "expected": u.get("expected_result", "")}
            for i, u in enumerate(it.get("ui_instruct", []))]
    missing = [it["id"] for it in sample if not it["test_cases"]]
    if missing and require_converted:
        raise RuntimeError(f"cases without converted test cases: {missing}")
    return sample
