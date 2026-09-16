"""Render paper-ready markdown tables from run directories."""
from __future__ import annotations

from pathlib import Path

from .metrics import K_MAX, condition_summary

COND_NAMES = {"A": "Whole-Project", "B": "Incremental", "C": "Agentic", "D": "Non-TDD"}


def summary_table(run_dirs: dict[str, Path]) -> str:
    """Headline table: final accuracy per (combo, condition), judged by the pinned oracle."""
    lines = ["| Combination | Cond | final acc | n_cases | n_valid | excluded | crashed "
             "| unscored | tokens (M) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, run_dir in run_dirs.items():
        summary = condition_summary(run_dir)
        for cond, s in sorted(summary.items()):
            # cells the oracle never scored are counted here, never averaged in as 0
            unscored = len(s.get("oracle_incomplete_cases", []))
            if "final_acc" not in s:
                lines.append(f"| {name} | {COND_NAMES.get(cond, cond)} | — | 0 | — | — "
                             f"| {len(s.get('crashed_cases', []))} | {unscored} | — |")
                continue
            lines.append(
                f"| {name} | {COND_NAMES.get(cond, cond)} | {s['final_acc']} | {s['n_cases']} "
                f"| {s['n_valid']} | {s['n_excluded']} | {len(s['crashed_cases'])} "
                f"| {unscored} | {s['tokens_total'] / 1e6:.1f} |")
    return "\n".join(lines)


def acc_at_k_table(run_dirs: dict[str, Path], conditions: tuple[str, ...] = ("A", "B")) -> str:
    """RQ4: loop-internal acc@k curves (judged by the combination backbone — the
    loop's own tester), plus the oracle-judged final accuracy for reference."""
    lines = ["| Combination | Cond | " + " | ".join(f"k={k}" for k in range(1, K_MAX + 1)) +
             " | final (oracle) |",
             "|---" * (K_MAX + 3) + "|"]
    for name, run_dir in run_dirs.items():
        summary = condition_summary(run_dir)
        for cond in conditions:
            s = summary.get(cond, {})
            if s.get("curve_acc"):
                accs = " | ".join(str(s["curve_acc"][k]) for k in range(1, K_MAX + 1))
                final = s.get("final_acc")
                lines.append(f"| {name} | {COND_NAMES[cond]} | {accs} "
                             f"| {'—' if final is None else final} |")
    return "\n".join(lines)


def cost_table(run_dirs: dict[str, Path], baseline: str = "D") -> str:
    """RQ4: accuracy gain over the Non-TDD baseline per million additional BUILD
    tokens (development + loop testing; the oracle final is excluded)."""
    lines = ["| Combination | Cond | final acc | gain (pp) | build tok/app (M) | extra tok/app (M) "
             "| pp per M extra tokens |",
             "|---|---|---|---|---|---|---|"]
    for name, run_dir in run_dirs.items():
        summary = condition_summary(run_dir)
        base = summary.get(baseline, {})
        if "final_acc" not in base:
            continue
        base_per = base["build_tokens"] / base["n_cases"] / 1e6
        for cond, s in sorted(summary.items()):
            if "final_acc" not in s:
                continue
            per = s["build_tokens"] / s["n_cases"] / 1e6
            gain, extra = s["final_acc"] - base["final_acc"], per - base_per
            eff = "—" if cond == baseline or extra <= 0 else f"{gain / extra:.2f}"
            lines.append(f"| {name} | {COND_NAMES.get(cond, cond)} | {s['final_acc']} "
                         f"| {gain:+.1f} | {per:.2f} | {extra:+.2f} | {eff} |")
    return "\n".join(lines)
