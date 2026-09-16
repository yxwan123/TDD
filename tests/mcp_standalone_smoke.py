"""Standalone `tddev mcp` smoke test (run by hand, needs a real API key): generate_tests -> start_app -> run_tests -> stop_app.

Drives the MCP server directly as a client (no coding agent), so every tool is
exercised against a real app with the MiniMax M3 tester on Together.
"""
import asyncio
import json
import os
import shutil
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

REPO = Path(__file__).resolve().parent.parent
PROJ = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/tddev_mcp_app")
TDDEV = str(REPO / ".venv" / "bin" / "tddev")

APP = """<!doctype html>
<html><head><meta charset="utf-8"><title>Todo</title></head><body>
<h1>Todo List</h1>
<input id="task" aria-label="Task" placeholder="Enter a task">
<button id="add" aria-label="Add">Add</button>
<ul id="list" aria-label="Task list"></ul>
<script>
document.getElementById('add').addEventListener('click', function () {
  var v = document.getElementById('task').value.trim();
  if (!v) return;
  var li = document.createElement('li');
  li.textContent = v;
  var del = document.createElement('button');
  del.textContent = 'Delete';
  del.setAttribute('aria-label', 'Delete ' + v);
  del.addEventListener('click', function () { li.remove(); });
  li.appendChild(del);
  document.getElementById('list').appendChild(li);
  document.getElementById('task').value = '';
});
</script></body></html>
"""

REQUIREMENT = ("A single-page todo list. The user types a task into the input, clicks "
               "the Add button, and the task appears in the list below. Each task has a "
               "Delete button that removes it from the list.")

ENV = {**os.environ,
       "TOGETHER_API_KEY": os.environ["TOGETHER_API_KEY"],
       "NO_PROXY": "127.0.0.1,localhost"}


def params(tests_file: Path | None):
    args = ["mcp", "--project-dir", str(PROJ),
            "--provider", "together", "--model", "MiniMaxAI/MiniMax-M3",
            "--mode", "agentic"]
    if tests_file:
        args += ["--tests-file", str(tests_file)]
    return StdioServerParameters(command=TDDEV, args=args, env=ENV)


async def call(session, name, args=None):
    res = await session.call_tool(name, args or {})
    return json.loads(res.content[0].text)


async def phase1(tests_file: Path) -> list:
    """No tests file yet: the server must offer generate_tests and write a valid suite."""
    async with stdio_client(params(tests_file)) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            names = [t.name for t in (await s.list_tools()).tools]
            print("phase 1 tools:", names)
            assert "generate_tests" in names, "generate_tests must be offered when no suite exists"
            out = await call(s, "generate_tests", {"requirement": REQUIREMENT})
            suite = out["test_cases"]
            print(f"generate_tests -> {len(suite)} test cases, saved to {out['tests_file']}")
            for tc in suite[:3]:
                print(f"  {tc['test_id']}: {tc['feature']} | steps={len(tc['steps'])} "
                      f"| expected: {tc['expected'][:70]}")
            assert all({"test_id", "feature", "steps", "expected"} <= set(tc) for tc in suite)
            return suite


async def phase2(tests_file: Path):
    """With a suite on disk: deploy, test in a browser, stop."""
    async with stdio_client(params(tests_file)) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            names = [t.name for t in (await s.list_tools()).tools]
            print("\nphase 2 tools:", names)
            assert "generate_tests" not in names, "suite exists: generate_tests must be hidden"

            early = await call(s, "run_tests")
            print("run_tests before start_app:", early.get("error"))
            assert "start_app" in early.get("error", "")

            started = await call(s, "start_app")
            print("start_app ->", started)
            assert started.get("url"), started

            results = await call(s, "run_tests")
            print("run_tests scope:", results["scope"])
            for x in results["results"]:
                print(f"  {x['test_id']}: {x['verdict']}"
                      + (f" — {x['report'][:90]}" if x["report"] else ""))
            print("budget:", results.get("budget"))

            print("stop_app ->", await call(s, "stop_app"))
            return results["results"]


async def main():
    if PROJ.exists():
        shutil.rmtree(PROJ)
    PROJ.mkdir(parents=True)
    (PROJ / "index.html").write_text(APP)
    tests_file = PROJ / ".tddev_tests.json"

    suite = await phase1(tests_file)
    # Keep the smoke test short: run the first two generated tests in the browser.
    full = tests_file.with_suffix(".full.json")
    tests_file.rename(full)
    small = PROJ / "tests_small.json"
    small.write_text(json.dumps(suite[:2], indent=1))
    results = await phase2(small)

    audit = PROJ / ".tddev_mcp_calls.jsonl"
    kinds = [json.loads(l)["kind"] for l in audit.read_text().splitlines()] if audit.exists() else []
    print(f"\naudit file: {len(kinds)} records -> {sorted(set(kinds))}")
    ok = all(x["verdict"] in ("pass", "partial", "fail") for x in results)
    print("MCP SMOKE OK" if ok and results else "MCP SMOKE FAILED")
    sys.exit(0 if ok and results else 1)


asyncio.run(main())
