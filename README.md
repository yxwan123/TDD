# TDDev: From Runnable Code to Shippable Applications

**Test-Driven Development for Full-Stack Web Application Generation**
*41st IEEE/ACM International Conference on Automated Software Engineering (ASE '26),
Munich, Germany*

[Yuxuan Wan](mailto:yxwan@link.cuhk.edu.hk)\*, Tingshuo Liang\*, Jiakai Xu,
Jingyu Xiao, [Yintong Huo](mailto:ythuo@smu.edu.sg)†, Michael R. Lyu
— Chinese University of Hong Kong, Columbia University, Singapore Management University
<br><sub>\*equal contribution · †corresponding author</sub>

📄 **Paper:** [10.1145/3832783.3834388](https://doi.org/10.1145/3832783.3834388)

This repository contains:

- **The TDDev framework** — acceptance-test generation, isolated deployment, an
  LLM-driven Playwright testing agent, and failure-guided repair, wired into three TDD
  orchestration strategies. It is also packaged as an **MCP server** so any coding agent
  (Claude Code, OpenCode, Cursor, ...) can test-drive the web app it is writing.
- **The experiment harness** that reproduces every research question of the paper:
  RQ1 (module reliability), RQ2 (TDD effectiveness), RQ3 (comparison of implementations)
  and RQ4 (cost efficiency).
- **The analysis pipeline** — canonical accuracy metrics, paired statistics and
  automated validity gates, computed from a run's event logs.

🚀 [Quick start](#-quick-start) · 🔌 [MCP tool](#-use-tddev-as-an-mcp-tool) ·
🔬 [Run RQ1](#-run-rq1-module-reliability) · 📊 [Run RQ2–RQ4](#-run-rq2rq4) ·
📈 [Analysis](#-analysis) · 🧭 [How it works](#-how-tddev-works) · 📁 [Repository layout](#-repository-layout)

## What it does

TDDev closes the test-driven development loop around a coding agent that is building a
full-stack web application. It turns a natural-language requirement into executable
acceptance tests, deploys whatever the agent writes, exercises it in a real browser, and
hands the agent back a structured report of what failed — then repeats under whichever
orchestration strategy you select.

The same machinery runs in two ways: as an **MCP server** you attach to your own coding
agent, and as an **experiment harness** that runs a coding agent across many applications
and strategies under controlled conditions, with isolation, resume, provenance manifests
and automated validity gates.

<p align="center"><img src="docs/method_overview.png" width="85%" alt="The TDDev loop and the four orchestration strategies"></p>

## 🚀 Quick start

Requirements: Python ≥ 3.11, Node.js ≥ 18 with `npm` (the generated apps are Express
servers), and API access to at least one backbone model.

```bash
git clone <this repo> && cd tdd_github
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/playwright install chromium

cp key.txt.example key.txt        # add your keys, or export the env vars below
.venv/bin/python -m pytest -q     # unit tests, no network needed
.venv/bin/tddev smoke             # deploys a tiny app and runs one real test through the tester
```

`key.txt` is gitignored and holds one `provider: key` per line. The environment variables
`ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY` and `TOGETHER_API_KEY` take precedence over it.

All commands below assume the virtualenv is active (`source .venv/bin/activate`), or use
`.venv/bin/tddev`.

```
tddev smoke      one real test through deploy + browser + tester
tddev rq1        RQ1.1 test-generation coverage, RQ1.2 testing-agent accuracy
tddev rq2        RQ2-RQ4: one agent+model combination under all four strategies
tddev analyze    tables, statistics and validity gates for run directories
tddev mcp        run the TDDev MCP server against a project
```

## 🔌 Use TDDev as an MCP tool

The closed loop — generate tests, deploy, test in a browser, report failures — is exposed
as four MCP tools over stdio: `generate_tests`, `start_app`, `run_tests`, `stop_app`.

```bash
tddev mcp --project-dir /path/to/my-app                 # Sonnet 4.6 drives the tester
tddev mcp --project-dir /path/to/my-app --mode incremental --tests-file tests.json
```

Register it with your agent, for example in Claude Code:

```bash
claude mcp add tddev -- /path/to/tdd_github/.venv/bin/tddev mcp --project-dir "$PWD"
```

then ask the agent to *"build the app and use the TDDev tools until the acceptance tests
pass"*. It will call `generate_tests` with your requirement, write the code, `start_app`,
`run_tests`, repair what failed, and repeat. `--mode whole|incremental|agentic` selects
the orchestration strategy the server enforces.

See [docs/mcp.md](docs/mcp.md) for the tool contract, the test-case schema, OpenCode and
Claude Code configuration, and a script that exercises all four tools end to end.

## 🔬 Run RQ1: module reliability

**RQ1.1 — test-generation coverage.** Stage 1 turns each WebGen-Bench requirement into
acceptance tests (`testgen.draft` → natural language, `testgen.expand` → executable
steps). Coverage is the fraction of the benchmark's human-written acceptance criteria the
generated suite covers, judged per criterion by a pinned model that is never the
generator.

```bash
tddev rq1 --part coverage --n 101 --votes 3     # all 101 cases, 3-vote judge
tddev rq1 --part coverage --n 10                # quick look
```

**RQ1.2 — testing-agent accuracy.** The browser testing agent runs against 10
hand-written micro-apps, each in a *correct* and a *broken* variant (one observable defect
each) with 2 test cases, and its verdicts are compared with the predetermined ones.

```bash
tddev rq1 --part tester                         # 10 apps x 2 variants x 2 tests
tddev rq1                                       # both parts
```

Both write to `runs/rq1_<timestamp>/` and print a summary. `coverage.jsonl` has one row
per case with the generated tests and the judge's per-criterion ballots; `tester.json` has
one row per evaluation with the expected verdict, the agent's verdict, and the actions it
took to reach it. The fixture apps and their injected defects are in
`fixtures/rq1_apps/<app>/`.

Useful flags: `--apps N` (fewer fixtures), `--votes N` (coverage-judge calls per case),
`--judge-model`, `--no-judge` (generate suites without scoring them), `--workers N`.

## 📊 Run RQ2–RQ4

One `tddev rq2` run evaluates one *combination* (coding agent × backbone model) under all
four strategies on a seeded sample of WebGen-Bench:

| condition | strategy | what happens |
|---|---|---|
| **A** | Whole-Project TDD | implement everything → [deploy → test all → fix] × K=5 |
| **B** | Incremental TDD | per feature: implement → [deploy → test feature + regressions → fix] × K=5 |
| **C** | Agentic TDD | one self-directed agent session with `start_app` / `run_tests` / `stop_app` |
| **D** | Vanilla (no TDD) | one implementation call, no feedback |

Each (case, condition) cell ends with one scored evaluation by the pinned oracle (Claude
Sonnet 4.6 with vision, identical for every combination) on the ground-truth WebGen-Bench
tests. The A/B fix loops are driven by a separate tester using the combination's own
backbone, and those loop-internal verdicts produce the acc@k curves.

```bash
# one combination, 20 cases, all four strategies (hours to a day)
tddev rq2 --combo apidev_sonnet     --cases 20 --workers 2
tddev rq2 --combo apidev_minimax_m3 --cases 20 --workers 4

# a small check first
tddev rq2 --combo apidev_sonnet --cases 3 --workers 2
```

Combinations (`--combo`):

| combo | coding agent | backbone (builds the app) | loop feedback tester |
|---|---|---|---|
| `apidev_sonnet` | minimal API agent | Claude Sonnet 4.6 | same |
| `apidev_minimax_m3` / `apidev_minimax_m3or` | minimal API agent | MiniMax M3 (Together / OpenRouter) | same |
| `apidev_qwen397or` | minimal API agent | Qwen-3.5-397B (OpenRouter) | same |
| `apidev_qwen397or_fbsonnet` | minimal API agent | Qwen-3.5-397B | **Claude Sonnet 4.6** |
| `opencode_minimax_m3or` / `opencode_minimax_m3` | [OpenCode](https://opencode.ai) CLI | MiniMax M3 | same |
| `opencode_sonnet` | OpenCode CLI | Claude Sonnet 4.6 | same |

The *minimal API agent* (`tddev/dev_agents.py:APIDevAgent`) is a plain tool loop over the
model API with `write_file` / `read_file` / `bash`, plus the TDD tools under condition C.
On the OpenCode path every condition is one autonomous `opencode run`, and the strategy is
enforced by which MCP tools exist and by what a test run reveals
(`tddev/oc_conditions.py`); that path needs the `opencode` CLI on `PATH`.

A `_fb<model>` suffix is a hybrid: one model writes the code while another drives the
loop's tester, which separates feedback quality from repair ability. The scored oracle is
the same in every case, so hybrids stay comparable to the rest.

Useful flags:

```
--workers N        parallel cells (Anthropic subscriptions: 2; OpenRouter/Together: 4-6)
--cases N          sample size; --seed changes the sample
--case-ids ...     an explicit subset of the sample
--conditions A C   a subset of strategies
--defer-oracle     build only; grade later with `python -m analysis.oracle_pass runs/<id>`
--testgen single   the dev agent targets a Stage-1-generated suite instead of the
                   benchmark's converted suite (the oracle final is unchanged)
--run-id ID        resume: completed cells are skipped, identity and harness are validated
```

Each cell writes an append-only `runs/<run_id>/events/<case>_<cond>.jsonl`, which is the
only input `analysis/` reads. `manifest.json` records provenance (git commit, seed, K,
iteration caps, judge, dependency versions); resuming across a harness change is refused
rather than silently mixing versions into one directory.

## 📈 Analysis

```bash
tddev analyze runs/<run_id> [runs/<run_id2> ...]
```

`tddev analyze` prints the oracle-scored accuracy per strategy, the loop-internal acc@k
curves, the cost-efficiency table, paired Wilcoxon tests against the Vanilla baseline, and
loop dynamics (regressions, recoveries, attempts to first pass). It then runs the validity
gates: completeness against the manifest, token accounting, condition differentiation,
presence of the scored oracle final, and per-tier infrastructure-error rates.

Pass several run directories at once to compare combinations side by side. Everything is
computed from the events JSONL, so any number you report can be traced back to the
evaluation that produced it.

## 📁 Repository layout

```
run.py            the `tddev` CLI: smoke | rq1 | rq2 | analyze | mcp
tddev/            the framework
  config.py         models, combinations, budgets, keys, paths
  llm.py            one client for Anthropic and OpenAI-compatible APIs (retries, usage)
  deploy.py         framework detection, isolated app lifecycle, health checks
  browser.py        Playwright session, selector handling, page settling
  tester.py         the testing agent: one test case -> a tri-state verdict
  testgen.py        acceptance-test generation (draft -> expand) and benchmark conversion
  coverage.py       semantic coverage of a generated suite against a reference
  dev_agents.py     APIDevAgent (raw model API) and OpenCodeDevAgent (the CLI)
  strategies.py     the four orchestration strategies
  oc_conditions.py  what distinguishes the four OpenCode conditions, and nothing else
  runner.py         case x condition orchestration, isolation, events, resume, manifest
  mcp_server.py     the stdio MCP server
analysis/         metrics (acc@k) · stats · tables · gates · oracle_pass
data/             WebGen-Bench and its converted acceptance-test suites
fixtures/         the 10 RQ1.2 micro-apps (correct and broken variants)
runs/             output of your own runs (gitignored)
tests/            unit tests (mocked, no network) and an MCP end-to-end script
docs/             MCP usage guide
```

## Inputs

`tddev rq2` and `tddev rq1` read their applications from `data/test.jsonl`
([WebGen-Bench](https://huggingface.co/datasets/luzimu/WebGen-Bench)), one JSON object per
line with an `id`, an `instruction`, and a list of `ui_instruct` acceptance criteria.
`data/converted_test_cases.jsonl` holds the same criteria restructured into the executable
schema, keyed by `id`. `tddev.data.load_webgen` joins the two and draws a sample with
`random.Random(seed).sample`, so a given `--cases` and `--seed` always select the same
applications.

The testing agent executes test cases in this shape, whether they come from a file or from
`tddev.testgen`:

```json
{"test_id": "TC-01", "feature": "Add a task",
 "steps": ["Fill 'Buy milk' in the task input", "Click the Add button"],
 "expected": "'Buy milk' appears in the task list"}
```

## Citation

```bibtex
@inproceedings{wan2026tddev,
  author    = {Wan, Yuxuan and Liang, Tingshuo and Xu, Jiakai and Xiao, Jingyu
               and Huo, Yintong and Lyu, Michael R.},
  title     = {From Runnable Code to Shippable Applications: Test-Driven Development
               for Full-Stack Web Application Generation},
  booktitle = {Proceedings of the 41st IEEE/ACM International Conference on Automated
               Software Engineering (ASE '26)},
  year      = {2026},
  location  = {Munich, Germany},
  publisher = {Association for Computing Machinery},
  doi       = {10.1145/3832783.3834388},
  isbn      = {979-8-4007-2882-2}
}
```

