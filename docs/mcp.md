# Using the TDDev MCP server with your own coding agent

TDDev's acceptance-testing loop is exposed as a
[Model Context Protocol](https://modelcontextprotocol.io) server over stdio, so any
MCP-capable coding agent (Claude Code, OpenCode, Cursor, Cline, ...) can use it to
test-drive a web application it is writing. This is exactly the server the paper's
OpenCode experiments inject; the only difference in standalone use is the optional
`generate_tests` tool.

## Tools

| tool | what it does |
|---|---|
| `generate_tests(requirement)` | Stage 1: turns a natural-language requirement into a structured acceptance-test suite and saves it as `.tddev_tests.json` in the project. Offered only when no tests file exists yet. |
| `start_app()` | Detects the framework (`npm start` / `npm run dev` / `node server.js` / static HTML), installs dependencies, starts the app on a free port, waits for it to answer. Always restarts a running instance so code edits take effect. |
| `run_tests()` | Drives a headless Chromium through every acceptance test with the LLM testing agent and returns per-test verdicts (`pass` / `partial` / `fail`) with failure reports. Infrastructure errors are retried once and then reported as such, never as app failures. |
| `stop_app()` | Stops the deployed app. |

Every response carries a `budget` field (attempt budget left, session turns used) so the
agent can pace itself.

## Modes

`--mode` selects which orchestration strategy the server enforces (paper Section 3.3):

| mode | `run_tests` reveals | budget |
|---|---|---|
| `agentic` (default) | the whole suite, whenever the agent asks | safety ceiling of 25 runs |
| `whole` | the whole suite | refuses after K=5 runs |
| `incremental` | the current feature plus every feature already admitted | K=5 runs per feature; a feature is admitted at `partial` or better |

## Running it by hand

```bash
tddev mcp --project-dir /path/to/my-app                      # Claude Sonnet 4.6 tester
tddev mcp --project-dir /path/to/my-app --tests-file tests.json --mode whole
tddev mcp --project-dir /path/to/my-app --provider openrouter --model qwen/qwen3.5-397b-a17b
```

`tests.json` is a list of test cases in the schema `run_tests` executes:

```json
[
  {"test_id": "TC-01", "feature": "Add a task",
   "steps": ["Fill 'Buy milk' in the task input", "Click the Add button"],
   "expected": "'Buy milk' appears in the task list"}
]
```

The tester needs credentials for whichever model drives it (`ANTHROPIC_API_KEY`,
`OPENROUTER_API_KEY` or `TOGETHER_API_KEY`, or the corresponding line in `key.txt`).

## Claude Code

```bash
claude mcp add tddev -- /path/to/tdd_github/.venv/bin/tddev mcp --project-dir "$PWD"
```

or in `.mcp.json` at the project root:

```json
{
  "mcpServers": {
    "tddev": {
      "command": "/path/to/tdd_github/.venv/bin/tddev",
      "args": ["mcp", "--project-dir", "/path/to/my-app"],
      "env": {"ANTHROPIC_API_KEY": "..."}
    }
  }
}
```

## OpenCode

`opencode.json`:

```json
{
  "mcp": {
    "tddev": {
      "type": "local",
      "enabled": true,
      "timeout": 86400000,
      "command": ["/path/to/tdd_github/.venv/bin/tddev", "mcp",
                  "--project-dir", "/path/to/my-app", "--mode", "incremental"]
    }
  }
}
```

The generous timeout matters: one `run_tests` call drives a browser through every test
case and can take several minutes; a short MCP timeout would report a batch that later
completes as an error.

## A typical session

1. Ask the agent to build the app and to use the TDDev tools.
2. The agent calls `generate_tests` with the requirement (or you supply `tests.json`).
3. It writes the code, calls `start_app`, then `run_tests`.
4. It repairs what failed and repeats until the suite passes or the budget is spent.
5. `stop_app`.

Everything the server observed is appended to `.tddev_mcp_calls.jsonl` inside the
project: every evaluation, every verdict, every token spent. Delete that file (and
`.tddev_tests.json`) before shipping the project.

## Verifying the server

`tests/mcp_standalone_smoke.py` drives all four tools end to end as an MCP client, with
no coding agent involved: it generates a suite from a requirement, deploys a small app,
runs the tests in a browser, and stops it. It needs a real API key.

```bash
TOGETHER_API_KEY=... .venv/bin/python tests/mcp_standalone_smoke.py /tmp/tddev_mcp_app
```
