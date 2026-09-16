#!/usr/bin/env python3
"""tddev CLI — the single entry point.

  tddev smoke                                   end-to-end plumbing check (1 tiny app, real LLM)
  tddev rq1 [--part coverage|tester|all]        RQ1.1 test-generation coverage + RQ1.2 tester accuracy
  tddev rq2 --combo apidev_sonnet --cases 20    RQ2-4 experiment (strategies A-D)
  tddev analyze runs/<id> [runs/<id2> ...]      tables + statistics + validity gates for runs
  tddev mcp --project-dir <app> [--tests-file]  the TDDev MCP server (start_app/run_tests/stop_app)
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path


def _setup_logging(run_id: str | None = None) -> None:
    from tddev.config import RUNS_DIR
    handlers = [logging.StreamHandler()]
    handlers[-1].setLevel(logging.INFO)
    if run_id:
        (RUNS_DIR / run_id).mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(RUNS_DIR / run_id / "debug.log")
        fh.setLevel(logging.DEBUG)
        handlers.append(fh)
    logging.basicConfig(level=logging.DEBUG, handlers=handlers,
                        format="%(asctime)s %(levelname).1s %(name)s: %(message)s")
    for noisy in ("httpx", "httpcore", "openai", "anthropic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


# -- RQ2-4 ------------------------------------------------------------------


def cmd_rq2(args) -> None:
    from analysis.gates import check_run
    from analysis.tables import acc_at_k_table, cost_table, summary_table
    from tddev.data import load_webgen
    from tddev.runner import run_experiment

    run_id = args.run_id or f"rq2_{args.combo}_{time.strftime('%Y%m%d_%H%M%S')}"
    _setup_logging(run_id)
    cases = load_webgen(args.cases, seed=args.seed)
    if args.case_ids:  # explicit subset (diagnostic pilots), drawn from the same sample
        want = set(args.case_ids)
        cases = [c for c in load_webgen(max(args.cases, 25), seed=args.seed) if c["id"] in want]
        missing = want - {c["id"] for c in cases}
        if missing:
            raise SystemExit(f"case ids not in the seed-{args.seed} sample: {sorted(missing)}")
    if args.testgen != "gt":
        cases = _regenerate_dev_suites(cases, args)
    run_dir = run_experiment(args.combo, cases, args.conditions, run_id, workers=args.workers,
                             defer_oracle=args.defer_oracle)
    problems = check_run(run_dir)
    print("\n== validity gates ==")
    print("\n".join(problems) if problems else "all gates pass")
    print("\n== headline: oracle-scored final accuracy ==")
    print(summary_table({args.combo: run_dir}))
    print("\n== loop-internal acc@k (RQ3 curves) ==")
    print(acc_at_k_table({args.combo: run_dir}))
    print("\n== cost efficiency (RQ4) ==")
    print(cost_table({args.combo: run_dir}))
    print(f"\nrun dir: {run_dir}")


def _regenerate_dev_suites(cases, args):
    """The DEV agent targets generated suites instead of the converted ones; the scored
    final still runs on the ground-truth suite, so runs stay comparable.

    Suites are generated ONCE and cached on disk. Stage-1 generation is itself an LLM
    call, so regenerating on resume would hand the second half of a run a different
    target than the first.
    """
    from tddev import testgen
    from tddev.config import RUNS_DIR, Combo
    from tddev.llm import LLMClient, Usage

    combo = Combo.resolve(args.combo)
    cache_dir = RUNS_DIR / "_dev_suites"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"{args.testgen}_{combo.model.replace('/', '_')}.json"
    suites = json.loads(cache.read_text()) if cache.exists() else {}
    usage = Usage()
    for case in cases:
        if case["id"] not in suites:
            llm = LLMClient(combo.provider, combo.model, usage, phase="testgen")
            suites[case["id"]] = testgen.single(llm, case["instruction"])
            cache.write_text(json.dumps(suites, indent=1))  # checkpoint per case
        case["dev_test_cases"] = suites[case["id"]]
    sizes = [len(suites[c["id"]]) for c in cases]
    print(f"testgen '{args.testgen}': {len(cases)} suites "
          f"({sum(sizes)} test cases, {min(sizes)}-{max(sizes)} per case) "
          f"from {cache}; tokens={usage.by_phase}")
    return cases


# -- RQ1 ---------------------------------------------------------------------


def cmd_rq1(args) -> None:
    from tddev.config import RUNS_DIR

    run_id = args.run_id or f"rq1_{time.strftime('%Y%m%d_%H%M%S')}"
    _setup_logging(run_id)
    out_dir = RUNS_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.part in ("coverage", "all"):
        _rq1_coverage(args, out_dir)
    if args.part in ("tester", "all"):
        _rq1_tester(args, out_dir)
    print(f"\nrun dir: {out_dir}")


def _rq1_coverage(args, out_dir: Path) -> None:
    """RQ1.1 — Stage-1 test generation: coverage of the benchmark's human-authored
    acceptance criteria.

    Runs BEFORE any development loop. Generation is two steps (`testgen.draft` ->
    `testgen.expand`); coverage is judged on the natural-language drafts, which are
    the same shape as the reference criteria, so the judgement is about content, not
    format. The judge is a pinned model that is never the generator.
    """
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from tddev import coverage, testgen
    from tddev.config import Combo
    from tddev.data import load_webgen
    from tddev.llm import LLMClient, Usage

    combo = Combo.resolve(args.combo)
    # Stage 1 needs only the requirement and the ground-truth criteria; converted
    # suites are the RQ2 dev target and exist for a subset of the benchmark.
    cases = load_webgen(args.n, seed=args.seed, require_converted=False)
    cases = [c for c in cases if c["gt_test_cases"]]
    usage = Usage()
    out_file = out_dir / "coverage.jsonl"
    done = {json.loads(l)["case"] for l in out_file.read_text().splitlines()
            if l.strip()} if out_file.exists() else set()
    lock = threading.Lock()

    def one(case):
        if case["id"] in done:
            return None
        gen_llm = LLMClient(combo.provider, combo.model, usage, phase="testgen")
        ref = case["gt_test_cases"]
        expanded = None
        try:
            drafts = testgen.draft(gen_llm, case["instruction"])
            expanded = testgen.expand(gen_llm, case["instruction"], drafts)
            generated = [{"test_id": f"TC-{i + 1:02d}", **d} for i, d in enumerate(drafts)]
            if args.no_judge:
                row = {"n_ref": len(ref), "n_gen": len(generated),
                       "instruction": case["instruction"], "reference": ref}
            else:
                judge = LLMClient(args.judge_provider, args.judge_model, usage, phase="matcher")
                matches, ballots = coverage.match(ref, generated, judge, votes=args.votes)
                row = coverage.score(ref, generated, matches) | {"ballots": ballots}
        except Exception as e:  # noqa: BLE001 — recorded, never silently dropped
            row = {"error": f"{type(e).__name__}: {e}", "n_ref": len(ref)}
            generated = []
        row |= {"case": case["id"], "generated": generated}
        if expanded is not None:
            row["expanded"] = expanded
        with lock, out_file.open("a") as f:
            f.write(json.dumps(row) + "\n")
        return row

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(one, cases):
            if row:
                print(f"{row['case']} "
                      + (row["error"] if "error" in row else
                         f"generated {row['n_gen']} tests (reference has {row['n_ref']})"
                         if args.no_judge else
                         f"cov {row['coverage']:5.1f}%  ({row['covered']}/{row['n_ref']})  "
                         f"gen={row['n_gen']}  extra={row['unmatched_gen']}  "
                         f"split={row['split_votes']}"),
                      flush=True)
    print(f"\ntokens: {usage.by_phase}\nwrote {out_file}")
    if args.no_judge:
        print("generation only (--no-judge): no coverage scored")
        return
    coverage_report(out_file)


def coverage_report(out_file: Path) -> None:
    import statistics as st

    from analysis.stats import bootstrap_ci

    rows = [json.loads(l) for l in out_file.read_text().splitlines() if l.strip()]
    ok = [r for r in rows if "error" not in r]
    print(f"\n== RQ1.1 Stage-1 coverage ({len(ok)} cases, {len(rows) - len(ok)} errors) ==")
    if not ok:
        return
    cov = [r["coverage"] for r in ok]
    lo, hi = bootstrap_ci(cov)
    pooled = 100 * sum(r["covered"] for r in ok) / sum(r["n_ref"] for r in ok)
    print(f"per-app coverage {st.mean(cov):5.1f}%  95% CI [{lo:.1f}, {hi:.1f}]  "
          f"pooled {pooled:.1f}%  100%-apps {sum(c == 100 for c in cov)}/{len(ok)}\n"
          f"suite {st.mean(r['n_gen'] for r in ok):4.1f} tests vs reference "
          f"{st.mean(r['n_ref'] for r in ok):4.1f}  "
          f"unmatched/suite {st.mean(r['unmatched_gen'] for r in ok):4.1f}  "
          f"split votes/case {st.mean(r.get('split_votes', 0) for r in ok):4.2f}")


def _rq1_tester(args, out_dir: Path) -> None:
    """RQ1.2 — testing-agent accuracy on the fixture apps: 10 apps x {correct, broken}
    x 2 test cases = 40 evaluations against predetermined verdicts."""
    from tddev import deploy
    from tddev.browser import BrowserWorker
    from tddev.config import FIXTURES_DIR, JUDGE
    from tddev.llm import LLMClient, Usage
    from tddev.tester import run_test

    usage = Usage()
    llm = LLMClient(JUDGE["provider"], JUDGE["model"], usage, phase="tester")
    worker = BrowserWorker()
    rows = []
    apps = sorted(d for d in (FIXTURES_DIR / "rq1_apps").iterdir() if d.is_dir())[:args.apps]
    try:
        for app_dir in apps:
            spec = json.loads((app_dir / "test_cases.json").read_text())
            for variant in ("correct", "broken"):
                app = deploy.start(app_dir / variant)
                try:
                    for tc in spec["test_cases"]:
                        out = run_test(llm, worker, tc, app.url)
                        expected = tc[f"expected_verdict_{variant}"]
                        rows.append({"app": app_dir.name, "variant": variant, "tc": out.test_id,
                                     "verdict": out.verdict, "expected": expected,
                                     "correct": out.verdict == expected,
                                     "report": out.report[:300],
                                     # what the tester actually did, so a wrong verdict
                                     # can be attributed (e.g. reaching the outcome by
                                     # a path the test steps did not prescribe)
                                     "actions": [t.get("action") for t in out.trajectory
                                                 if t.get("action")]})
                        print(f"{app_dir.name:18s} {variant:8s} {out.test_id}: "
                              f"{out.verdict:8s} (expected {expected}) "
                              f"{'ok' if rows[-1]['correct'] else 'WRONG'}", flush=True)
                finally:
                    app.stop()
    finally:
        worker.close()
    (out_dir / "tester.json").write_text(json.dumps(rows, indent=1))
    print(f"\n== RQ1.2 testing-agent accuracy ({JUDGE['model']}) ==")
    for variant in ("correct", "broken", "overall"):
        sel = [r for r in rows if variant == "overall" or r["variant"] == variant]
        n_ok = sum(r["correct"] for r in sel)
        print(f"{variant:8s} {n_ok:3d}/{len(sel):<3d} {100 * n_ok / max(1, len(sel)):5.1f}%")
    print(f"tokens: {usage.totals()}")


# -- analysis ------------------------------------------------------------------


def cmd_analyze(args) -> None:
    from analysis.gates import check_run
    from analysis.stats import loop_dynamics, paired_wilcoxon
    from analysis.tables import acc_at_k_table, cost_table, summary_table

    _setup_logging()
    dirs = {Path(d).name: Path(d) for d in args.run_dirs}
    print("== headline: oracle-scored final accuracy ==")
    print(summary_table(dirs), "\n")
    print("== loop-internal acc@k (RQ3 curves, judged by the loop's own tester) ==")
    print(acc_at_k_table(dirs), "\n")
    print("== cost efficiency (RQ4) ==")
    print(cost_table(dirs), "\n")
    for name, d in dirs.items():
        problems = check_run(d)
        print(f"== gates: {name} ==\n" + ("\n".join(problems) if problems else "all pass"))
        for cond in ("A", "B"):
            try:
                print(f"  dynamics {cond}: {loop_dynamics(d, cond)}")
            except Exception:  # noqa: BLE001
                pass
        for cond in ("A", "B", "C"):
            try:
                print(f"  wilcoxon {cond} > D: {paired_wilcoxon(d, cond)}")
            except Exception:  # noqa: BLE001
                pass


# -- smoke ---------------------------------------------------------------------


def cmd_smoke(args) -> None:
    """Deploy a tiny static app and run one real test case through the tester."""
    import tempfile

    from tddev import deploy
    from tddev.browser import BrowserWorker
    from tddev.config import Combo
    from tddev.llm import LLMClient, Usage
    from tddev.tester import run_test

    _setup_logging()
    combo = Combo.resolve(args.combo)
    html = """<!doctype html><title>Todo</title><input id="t" placeholder="task">
<button id="add" onclick="const li=document.createElement('li');li.textContent=
document.getElementById('t').value;document.getElementById('list').appendChild(li)">Add</button>
<ul id="list"></ul>"""
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "index.html").write_text(html)
        app = deploy.start(Path(d))
        worker = BrowserWorker()
        try:
            usage = Usage()
            out = run_test(
                LLMClient(combo.fb_provider, combo.fb_model, usage, phase="tester"), worker,
                {"test_id": "TC-01", "feature": "add a task",
                 "steps": ["Fill the task input with 'Buy milk'", "Click the Add button"],
                 "expected": "'Buy milk' appears in the task list"}, app.url)
            print(f"verdict={out.verdict} cause={out.error_cause!r} tokens={usage.totals()}")
            print("SMOKE OK" if out.verdict == "pass" else "SMOKE FAILED")
            sys.exit(0 if out.verdict == "pass" else 1)
        finally:
            worker.close()
            app.stop()


# -- MCP server ------------------------------------------------------------------


def cmd_mcp(args) -> None:
    """Run the TDDev MCP server for an arbitrary project (stdio transport).

    This is the same server the OpenCode experiments inject; here it is started by
    hand (or by a coding agent's MCP config) against any project directory. Without
    a tests file it also exposes `generate_tests`, which turns a requirement into an
    acceptance-test suite and saves it next to the project.
    """
    from tddev import mcp_server
    sys.argv = ["tddev-mcp", "--project-dir", args.project_dir,
                "--tests-file", args.tests_file or str(Path(args.project_dir) / ".tddev_tests.json"),
                "--provider", args.provider, "--model", args.model, "--mode", args.mode]
    mcp_server.main()


# -- argument parsing ------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(prog="tddev", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("rq2", help="RQ2-4: one agent+model combination, strategies A-D")
    p.add_argument("--combo", default="apidev_sonnet")
    p.add_argument("--cases", type=int, default=20)
    p.add_argument("--conditions", nargs="+", default=["A", "B", "C", "D"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-id", default=None)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--testgen", choices=["gt", "single"], default="gt",
                   help="dev agent targets the converted benchmark suite (gt) or a "
                        "suite generated by Stage 1 (single); the oracle final is unchanged")
    p.add_argument("--case-ids", nargs="+", default=None,
                   help="run only these case ids (must be in the sample); overrides --cases")
    p.add_argument("--defer-oracle", action="store_true",
                   help="run build loops only; grade later with `python -m analysis.oracle_pass`")
    p.set_defaults(fn=cmd_rq2)

    p = sub.add_parser("rq1", help="RQ1.1 generation coverage and RQ1.2 tester accuracy")
    p.add_argument("--part", choices=["coverage", "tester", "all"], default="all")
    p.add_argument("--combo", default="apidev_sonnet", help="generator model (RQ1.1)")
    p.add_argument("--n", type=int, default=101, help="WebGen-Bench cases for RQ1.1")
    p.add_argument("--apps", type=int, default=10, help="fixture apps for RQ1.2")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--judge-model", default="claude-sonnet-5")
    p.add_argument("--judge-provider", default="anthropic")
    p.add_argument("--votes", type=int, default=1,
                   help="coverage-judge calls per case; per-item majority decides")
    p.add_argument("--no-judge", action="store_true", help="generate suites only")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--run-id", default=None)
    p.set_defaults(fn=cmd_rq1)

    p = sub.add_parser("analyze", help="tables, statistics and validity gates for run dirs")
    p.add_argument("run_dirs", nargs="+")
    p.set_defaults(fn=cmd_analyze)

    p = sub.add_parser("smoke", help="one real test through deploy + browser + tester")
    p.add_argument("--combo", default="apidev_sonnet")
    p.set_defaults(fn=cmd_smoke)

    p = sub.add_parser("mcp", help="run the TDDev MCP server against a project")
    p.add_argument("--project-dir", required=True)
    p.add_argument("--tests-file", default=None,
                   help="acceptance tests JSON; if absent, a generate_tests tool is offered")
    p.add_argument("--provider", default="anthropic")
    p.add_argument("--model", default="claude-sonnet-4-6")
    p.add_argument("--mode", default="agentic", choices=["whole", "incremental", "agentic"])
    p.set_defaults(fn=cmd_mcp)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
