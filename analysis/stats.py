"""Statistics for the paper: significance, variance, loop dynamics."""
from __future__ import annotations

import statistics
from pathlib import Path

from scipy.stats import wilcoxon

from .metrics import _verdicts, read_events, run_metrics


def bootstrap_ci(deltas: list[float], iters: int = 10000, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean of paired differences.

    Per-case scores swing widely at temperature 0, so a bare point estimate
    overstates what a 20-case sample can resolve; every reported delta gets an
    interval alongside it.
    """
    import random
    if not deltas:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(deltas)
    means = sorted(sum(rng.choices(deltas, k=n)) / n for _ in range(iters))
    return (round(means[int(alpha / 2 * iters)], 1),
            round(means[int((1 - alpha / 2) * iters)], 1))


def wilcoxon_deltas(deltas: list[float], alternative: str = "two-sided") -> float:
    """Wilcoxon signed-rank p on paired differences (1.0 if every pair is tied)."""
    if not deltas or all(d == 0 for d in deltas):
        return 1.0
    return float(wilcoxon(deltas, alternative=alternative).pvalue)


def paired_wilcoxon(run_dir: Path, cond: str, baseline: str = "D") -> dict:
    """One-sided Wilcoxon signed-rank on per-case FINAL (oracle) accuracy: cond > baseline."""
    per = run_metrics(run_dir)
    cases = sorted({cid for (cid, c) in per})
    # a cell is pairable only if both sides ran AND both carry a real oracle score
    # (final_acc is None when every oracle evaluation errored — never treat that as 0)
    pairs = [(per[(cid, cond)]["final_acc"], per[(cid, baseline)]["final_acc"])
             for cid in cases if (cid, cond) in per and (cid, baseline) in per
             and not per[(cid, cond)]["crashed"] and not per[(cid, baseline)]["crashed"]
             and per[(cid, cond)]["final_acc"] is not None
             and per[(cid, baseline)]["final_acc"] is not None]
    if not pairs:
        return {"n": 0, "p": None, "mean_delta": None}
    a, b = zip(*pairs, strict=True)
    if all(x == y for x, y in pairs):
        return {"n": len(pairs), "p": 1.0, "mean_delta": 0.0}
    stat, p = wilcoxon(a, b, alternative="greater")
    return {"n": len(pairs), "p": float(p),
            "mean_delta": round(sum(a) / len(a) - sum(b) / len(b), 1)}


def variance_across_runs(run_dirs: list[Path], cond: str) -> dict:
    """σ of the condition's mean final accuracy across repeated runs."""
    from .metrics import condition_summary
    means = [condition_summary(d)[cond]["final_acc"] for d in run_dirs]
    return {"means": means,
            "sigma": round(statistics.stdev(means), 1) if len(means) > 1 else None}


def loop_dynamics(run_dir: Path, cond: str) -> dict:
    """Pass->fail regressions, fail->pass recoveries, mean attempts to first pass
    (over the loop-internal backbone verdict sequences)."""
    regress = recover = n_tc = n_tc_regressed = 0
    first_pass_attempts = []
    for f in sorted((run_dir / "events").glob(f"*_{cond}.jsonl")):
        for verdicts in _verdicts(read_events(f), "backbone").values():
            n_tc += 1
            seen_pass = seen_fail_after_pass = ever_regressed = False
            for i, v in enumerate(verdicts):
                if v == "pass":
                    if not seen_pass:
                        first_pass_attempts.append(i + 1)
                    if seen_fail_after_pass:
                        recover += 1
                        seen_fail_after_pass = False
                    seen_pass = True
                elif seen_pass and not seen_fail_after_pass:
                    regress += 1
                    seen_fail_after_pass = ever_regressed = True
            n_tc_regressed += ever_regressed
    # `regress` counts EPISODES and a test case can regress more than once, so dividing
    # it by the number of test cases produced rates above 100% (109.1% was observed).
    # Report the episode count and the share of test cases that ever regressed.
    return {
        "n_test_cases": n_tc,
        "regression_episodes": regress,
        "test_cases_regressed_pct": round(100.0 * n_tc_regressed / n_tc, 1) if n_tc else 0,
        "fail_to_pass_recoveries": recover,
        "mean_attempts_to_first_pass": round(statistics.mean(first_pass_attempts), 2)
        if first_pass_attempts else None,
    }
