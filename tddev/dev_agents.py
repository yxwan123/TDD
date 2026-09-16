"""Development agents.

APIDevAgent — minimal tool loop over the raw model API (write_file/read_file/bash,
plus deploy/test tools under Agentic-TDD). This is the paper's "ClaudeSDK" agent.

OpenCodeDevAgent — drives the `opencode` CLI with per-invocation isolated state
directories so parallel invocations cannot tear each other down.
"""
from __future__ import annotations

import copy
import json
import logging
import os
import re
import signal
import subprocess
import tempfile
import time
from pathlib import Path

from .config import AGENTIC_MAX_ITERS, DEV_MAX_ITERS
from .llm import LLMClient
from .oc_conditions import workflow

log = logging.getLogger("tddev.dev")


def _reap_group(pgid: int) -> None:
    """Terminate anything still alive in a finished session's process group."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pgid, sig)
        except (ProcessLookupError, PermissionError):
            return
        time.sleep(0.5)


def _reap_workspace(project_dir: Path) -> list[int]:
    """Kill processes whose working directory IS this cell's workspace.

    A self-testing agent backgrounds servers through OpenCode's bash tool, which
    detaches them from opencode's process group — so `_reap_group` never reaches them.
    One survived a finished session on port 3456 with PPID 1 and made ANOTHER cell's
    deploy fail with EADDRINUSE, scoring that cell 0.0 for a harness reason.

    cwd is the right handle: it is exactly the set of processes this cell started, so
    the sweep cannot touch a concurrent worker's app.
    """
    try:
        out = subprocess.run(["lsof", "-a", "-d", "cwd", "-Fpn"], capture_output=True,
                             text=True, timeout=30).stdout
    except Exception:  # noqa: BLE001 — best effort; lsof may be absent
        return []
    target, pid, killed = str(project_dir.resolve()), None, []
    for line in out.splitlines():
        if line.startswith("p"):
            pid = int(line[1:])
        elif line.startswith("n") and pid and line[1:] == target and pid != os.getpid():
            killed.append(pid)
    for pid in killed:
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    return killed


def _isolate_project(project_dir: Path) -> bool:
    """Make the workspace its own project root; False if that could not be established.

    `permission.external_directory` only covers paths OUTSIDE the detected worktree, and
    cells live under `runs/` INSIDE the tddev git repo — so without this, OpenCode treats
    the whole repo as one project and sibling A/B/C/D workspaces are ordinary project
    files it may read. A private git dir stops the upward walk here.
    """
    if (project_dir / ".git").exists():
        return True
    try:
        return subprocess.run(["git", "init", "-q"], cwd=project_dir,
                              capture_output=True, timeout=30).returncode == 0
    except Exception:  # noqa: BLE001 — never fail a run over this; the caller flags it
        return False


def _mcp_with_session(mcp_config: dict, db: Path, max_steps: int) -> dict:
    """Tell the MCP server where OpenCode's session DB is, so every tool response can
    report how much of the turn budget is left — the APIDev agent gets the same note on
    every iteration. The runner declares WHICH tools exist; only the agent knows where
    its own state dir lives, so the path is appended here rather than there."""
    cfg = copy.deepcopy(mcp_config)
    cfg["tdd_tools"]["command"] += ["--session-db", str(db), "--max-steps", str(max_steps)]
    return cfg


def _budget(i: int, max_iters: int) -> str:
    """Iteration budget shown to the agent, carried in the message stream (not the
    system prompt, which is prompt-cached and must stay byte-stable). States the
    budget only — how to spend it is the agent's decision."""
    return f"\n\n[Budget: iteration {i + 1} of {max_iters}, {max_iters - i} left.]"


def _trim_history(messages: list[dict]) -> None:
    """Bound context growth, but never trim the newest read of a file page: the
    agent needs that content in hand to write its edit. Trimming it made fix()
    calls re-page the same file until the iteration cap, writing nothing.
    Keyed per (path, offset) — reads are paginated, so pages differ in content."""
    newest = {m["file"]: i for i, m in enumerate(messages) if m.get("file")}
    protected = set(newest.values())
    for i, m in enumerate(messages[:-8]):
        if m["role"] == "tool_result" and i not in protected and len(m["content"]) > 400:
            m["content"] = m["content"][:400] + "\n[...trimmed]"

# Process/system management is the harness's job; these wrecked past runs
# (agents pkill'd each other's servers and the Playwright driver).
_BASH_DENY = re.compile(  # re.M: agents send multi-line scripts, so `$` must match line ends
    r"\b(pkill|killall|kill\s|shutdown|reboot)\b|lsof\s.*-t|find\s+/\s|node\s+[^|;&]*&\s*$", re.M)

_TOOL_TIMEOUT = 90
# No wall-clock limit on an `opencode run` invocation, matching APIDevAgent: work is
# bounded by agent.build.steps, not by elapsed time. A wall-clock kill mid-session
# produced TWO independent sessions over one workspace (the restart resumed from
# partially edited files), lost the killed session's MCP token snapshot, and left its
# app running. `_spawn` still kills the group on demand — the timeout just never fires.
_OC_TIMEOUT = None

_BASE_TOOLS = [
    {"name": "write_file", "description": "Write a file (overwrites). Paths are relative to the project root.",
     "parameters": {"type": "object", "properties": {
         "path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}},
    {"name": "read_file", "description": "Read a file. Long files are paginated; pass offset to continue.",
     "parameters": {"type": "object", "properties": {
         "path": {"type": "string"}, "offset": {"type": "integer", "description": "character offset, default 0"}},
         "required": ["path"]}},
    {"name": "bash", "description": "Run a shell command in the project root (e.g. npm install). "
     "Do NOT start, background, or kill servers/processes — the harness deploys and tests the app.",
     "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}},
]

_READ_PAGE = 8000


class APIDevAgent:
    """One instance per (case, condition). implement()/fix() each run a fresh
    conversation; a compact memo of prior attempts carries context across calls."""

    def __init__(self, llm: LLMClient, project_dir: Path, instruction: str,
                 tdd_tools: dict | None = None, max_iters: int | None = None):
        self.llm, self.project_dir, self.instruction = llm, Path(project_dir), instruction
        self.tdd_tools = tdd_tools or {}  # {"start_app": fn, "run_tests": fn, "stop_app": fn}
        self.max_iters = max_iters or DEV_MAX_ITERS  # per implement()/fix() call
        self.memo: list[str] = []  # short lines summarizing previous calls
        self.flags: list[str] = []  # anomalies for the events log (cap hits etc.)

    # -- public API used by strategies --------------------------------------

    def implement(self, test_cases: list[dict], tdd: bool = False) -> None:
        tcs = _fmt_tcs(test_cases)
        prompt = (f"Build a full-stack web application for this requirement:\n\n{self.instruction}\n\n"
                  f"The app must satisfy these acceptance test cases:\n{tcs}\n\n" + _CONTRACT)
        if tdd:
            prompt += (_TDD_WORKFLOW if "run_tests" in self.tdd_tools else
                       "\n\nYou also have a `run_judge` tool: after writing the artifact, call it, "
                       "fix the failed checklist items it reports, and repeat until the score is "
                       "satisfactory (or you judge further progress impossible).")
        self._loop(prompt, tdd=tdd)
        self.memo.append("implement() completed")

    def implement_feature(self, test_case: dict, all_test_cases: list[dict]) -> None:
        prompt = (f"You are building a web application incrementally.\n\nOverall requirement:\n"
                  f"{self.instruction}\n\nFull acceptance suite (for context):\n{_fmt_tcs(all_test_cases)}\n\n"
                  f"{self._memo_block()}Implement ONLY this feature now, extending the existing project "
                  f"without breaking features that already pass:\n{_fmt_tcs([test_case])}\n\n" + _CONTRACT)
        self._loop(prompt)
        self.memo.append(f"implemented feature {test_case.get('test_id')}")

    def fix(self, report: str) -> None:
        prompt = (f"You are fixing a web application that failed acceptance testing.\n\n"
                  f"Original requirement:\n{self.instruction}\n\n{self._memo_block()}"
                  f"Latest test results:\n{report}\n\n"
                  "Inspect the relevant project files, find the cause, and fix it. "
                  "Apply the smallest targeted change that resolves the failures — do not "
                  "rewrite or restructure parts that work. Then stop: do not re-read or "
                  "re-verify the rest of the project after making the fix.\n\n" + _CONTRACT)
        self._loop(prompt)
        self.memo.append(f"fix() ran for: {report.splitlines()[0][:100]}")

    # -- internals -----------------------------------------------------------

    def _memo_block(self) -> str:
        if not self.memo:
            return ""
        return "History of your previous work on this project:\n" + \
            "\n".join(f"- {m}" for m in self.memo[-8:]) + "\n\n"

    def _loop(self, prompt: str, tdd: bool = False) -> None:
        tools = list(_BASE_TOOLS)
        if tdd and self.tdd_tools:
            tools += [{"name": n, "description": _TDD_TOOL_DESCRIPTIONS[n],
                       "parameters": {"type": "object", "properties": {}}}
                      for n in self.tdd_tools]
        max_iters = AGENTIC_MAX_ITERS if tdd else self.max_iters
        messages = [{"role": "user", "content": prompt + _budget(0, max_iters)}]
        last_call_key = None
        for i in range(max_iters):
            reply = self.llm.chat(messages, system=_DEV_SYSTEM, tools=tools)
            if reply.stop_reason == "length" and not reply.tool_calls:
                messages.append({"role": "assistant", "content": reply.text})
                messages.append({"role": "user", "content":
                                 "Your reply was truncated. Continue, and write large files in "
                                 "several smaller write_file calls."})
                continue
            if not reply.tool_calls:
                return  # model finished
            messages.append({"role": "assistant_tool_calls", "text": reply.text,
                             "tool_calls": reply.tool_calls})
            for j, call in enumerate(reply.tool_calls):
                key = (call.name, json.dumps(call.args, sort_keys=True)[:500])
                if key == last_call_key:
                    result = "You already made this exact call; its result has not changed. Move on."
                else:
                    result = self._dispatch(call.name, call.args)
                last_call_key = key
                content = result[:12000]
                if j == len(reply.tool_calls) - 1:  # remaining budget, where the agent is reading
                    content += _budget(i + 1, max_iters)
                msg = {"role": "tool_result", "tool_call_id": call.id, "content": content}
                if call.name == "read_file":
                    msg["file"] = f"{call.args.get('path')}@{call.args.get('offset', 0)}"
                messages.append(msg)
            _trim_history(messages)
        self.flags.append(f"dev loop hit {max_iters} iterations")
        log.warning("dev loop hit iteration cap")

    def _dispatch(self, name: str, args: dict) -> str:
        try:
            if "_malformed" in args:
                return ("error: your tool call JSON was truncated/invalid. Retry with valid JSON; "
                        "write large files in several smaller write_file calls.")
            if name == "write_file":
                p = self._safe_path(args["path"])
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(args["content"])
                return f"wrote {len(args['content'])} chars to {args['path']}"
            if name == "read_file":
                p = self._safe_path(args["path"])
                text = p.read_text()
                off = int(args.get("offset", 0))
                chunk = text[off:off + _READ_PAGE]
                more = f"\n[...{len(text) - off - _READ_PAGE} more chars; call again with offset={off + _READ_PAGE}]" \
                    if len(text) > off + _READ_PAGE else ""
                return chunk + more
            if name == "bash":
                cmd = args["command"]
                if _BASH_DENY.search(cmd):
                    return ("error: process/server management commands are not allowed. "
                            "The harness deploys and tests the app for you.")
                r = subprocess.run(cmd, shell=True, cwd=self.project_dir, capture_output=True,
                                   text=True, timeout=_TOOL_TIMEOUT,
                                   env={**os.environ, "NO_PROXY": "127.0.0.1,localhost"})
                out = (r.stdout + r.stderr)[-4000:]
                return f"exit={r.returncode}\n{out}"
            if name in self.tdd_tools:
                return self.tdd_tools[name](**args)
            return f"error: unknown tool {name}"
        except KeyError as e:
            return f"error: missing required argument {e}"
        except subprocess.TimeoutExpired:
            return f"error: command timed out after {_TOOL_TIMEOUT}s"
        except Exception as e:  # noqa: BLE001 — tool errors go back to the model
            return f"error: {type(e).__name__}: {str(e)[:300]}"

    def _safe_path(self, rel: str) -> Path:
        p = (self.project_dir / rel).resolve()
        if not str(p).startswith(str(self.project_dir.resolve())):
            raise ValueError(f"path escapes project dir: {rel}")
        return p


_DEV_SYSTEM = """You are an expert full-stack web developer working non-interactively.
You build complete, working web applications using the provided tools. Work efficiently:
plan briefly, write the files, install dependencies if needed, and stop. Do not start
servers or verify the deployment yourself — the harness deploys and tests your code."""

# APIDevAgent carries this in its system prompt; OpenCode has no system-prompt hook, so
# the same prohibition is prepended to every OpenCode prompt. Without it the pilot's A
# ran `PORT=3000 node server.js &` and D ran a full curl test suite against its own app —
# self-testing inside the NON-TDD baseline, which is exactly what D must not do.
# Byte-identical across A-D: whether deploy/test tools exist is the condition, the shell
# policy is not. That is what makes the prompt-parity claim checkable.
_NO_SELF_DEPLOY = """Never run or probe the app with your own shell — no `node`,
`npm start`, `curl`, or background processes; anything you start collides with the
harness. Deploying and testing happen only through the tools you are given, if any."""

_CONTRACT = """Technical contract (required):
- Entry point `server.js` and `package.json` at the PROJECT ROOT (not a subdirectory).
- The server must listen on `process.env.PORT`.
- Use Node.js with express (plain JS, no build step). Serve the frontend from the same server.
- All frontend links and fetch/AJAX calls must use RELATIVE URLs (e.g. /api/items).
  Never hardcode localhost or a port in frontend code — the deploy port is not fixed.
- Run `npm install` via bash if you add dependencies.
When you are done writing the application, reply with a short summary and stop."""

_TDD_WORKFLOW = """

You also have deploy/test tools and should follow a test-driven workflow:
1. Write the application code.
2. `start_app` to deploy it; then `run_tests` to check the acceptance tests.
3. Fix failures and repeat until tests pass (or you judge further progress impossible).
4. `stop_app` before finishing."""

_TDD_TOOL_DESCRIPTIONS = {
    "start_app": "Deploy the project (restarts a running instance so your code "
                 "changes take effect); returns the app URL.",
    "run_tests": "Run all acceptance test cases against the deployed app; "
                 "returns per-test verdicts and failure reports.",
    "stop_app": "Stop the deployed app.",
    "run_judge": "Deploy the artifact and judge it against the checklist; "
                 "returns the score and failed items.",
}


def _fmt_tcs(test_cases: list[dict]) -> str:
    out = []
    for tc in test_cases:
        steps = "; ".join(tc.get("steps", []))
        out.append(f"- [{tc.get('test_id')}] {tc.get('feature')}: {steps} => EXPECTED: {tc.get('expected')}")
    return "\n".join(out)


# ---------------------------------------------------------------------------


class OpenCodeDevAgent:
    """Runs the `opencode` CLI once per implement/fix call, with fully isolated
    XDG state dirs so concurrent invocations cannot kill each other's daemon."""

    def __init__(self, provider: str, model: str, project_dir: Path, instruction: str,
                 mcp_config: dict | None = None, binary: str = "opencode", usage=None,
                 max_steps: int | None = None, condition: str = "D"):
        self.condition = condition
        self.provider = provider
        self.model = model                     # bare id: config keys, NO_THINKING lookup
        self.model_id = f"{provider}/{model}"  # what `opencode run --model` expects
        self.project_dir, self.instruction = Path(project_dir), instruction
        self.mcp_config = mcp_config
        self.binary = binary
        self.usage = usage  # llm.Usage — dev tokens harvested from OpenCode's session DB
        # OpenCode runs until the model stops unless `agent.build.steps` is set. Without
        # it the manifest's iteration caps were fiction: the pilot's C made 199 run_tests
        # calls against a broken tool with nothing to stop it.
        self.max_steps = max_steps or DEV_MAX_ITERS
        self._harvested = (0, 0, 0)  # cumulative (in, out, calls) already recorded
        self.flags: list[str] = []

    def run_session(self, test_cases: list[dict]) -> None:
        """One autonomous session per cell — the condition is the workflow paragraph
        plus which tools exist, not an external re-invocation loop.

        Driving an autonomous CLI agent through repeated invocations fought it: each
        restart resumed from partially edited files with no memory of why. Here the loop
        lives inside the session and the MCP server shapes what each test run reveals.
        """
        self._run(f"{_NO_SELF_DEPLOY}\n\n{workflow(self.condition)}\n\n"
                  f"You have at most {self.max_steps} turns in this session.\n\n"
                  f"Build a full-stack web application for this requirement:\n\n"
                  f"{self.instruction}\n\nIt must satisfy these acceptance tests:\n"
                  f"{_fmt_tcs(test_cases)}\n\n{_CONTRACT}")

    def _model_config(self) -> dict:
        """Per-model entry for the generated opencode.json.

        OpenCode bypasses LLMClient, so nothing here is inherited: without it the
        manifest would claim temperature 0 while the CLI ran at the provider default.

        These options only reach the request body under the `@ai-sdk/openai-compatible`
        npm — OpenCode's default OpenRouter provider silently drops them, which is why
        `_run` declares OpenRouter as an openai-compatible provider (measured: a live
        session emitted 35,278 reasoning tokens while the manifest claimed thinking off).
        On OpenRouter the model is additionally PINNED to a measured-compliant upstream:
        routing fans out across ~9 providers and at least one (Parasail) ignores the
        reasoning disable, so an unpinned run reasons at random. `_harvest_tokens` flags
        any recurrence — the outcome is checked, never just the setting.
        """
        from .config import NO_THINKING_MODELS, openrouter_routing
        opts: dict = {"temperature": 0}
        if self.model in NO_THINKING_MODELS:
            opts["reasoning"] = {"enabled": False}
            if self.provider == "openrouter" and (r := openrouter_routing(self.model)):
                opts["provider"] = r
        return {"options": opts}

    def _log_dir(self) -> Path:
        """Session transcripts live OUTSIDE the workspace.

        Written inside it, they became project files the agent then read: one cell
        spent a whole session re-reading `.opencode_out_21.log`, `_20`, `_19`, ...,
        produced no output, and was scored as a failed invocation. Harness bookkeeping
        must never be visible to the agent as part of its project.
        """
        d = self.project_dir.parent.parent / "agent_logs" / self.project_dir.name
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _bash_rules(self) -> dict:
        """No condition may run, probe, or manage processes itself — deploy/test belong
        to the harness (C tests through the MCP tools). The prompt alone did not hold:
        agents curl'd their own app and backgrounded servers, and process management
        wrecked past runs (agents pkill'd each other's servers and the Playwright
        driver). Mirrors APIDevAgent's in-process denylist."""
        return {"*": "allow",
                "pkill*": "deny", "killall*": "deny", "kill *": "deny",
                "shutdown*": "deny", "reboot*": "deny",
                "lsof*": "deny", "fuser*": "deny", "find /*": "deny",
                "*node *&*": "deny", "*npm start*": "deny", "*npm run dev*": "deny",
                "*serve*&*": "deny",
                "curl*": "deny", "wget*": "deny", "*| curl*": "deny"}

    def _run(self, prompt: str, retries: int = 1) -> None:
        from .config import OPENROUTER_BASE_URL, TOGETHER_BASE_URL, anthropic_auth, api_key
        with tempfile.TemporaryDirectory(prefix="oc_state_") as state:
            config = {
                "$schema": "https://opencode.ai/config.json",
                # OpenCode's bash tool is unrestricted by default. The API agent enforces
                # the same denylist in-process; without these rules OpenCode workers start
                # background servers and pkill each other's processes, which is what
                # contaminated the historical OpenCode runs.
                "agent": {"build": {"steps": self.max_steps}},
                # external_directory is the second layer only: sibling cells live inside
                # the same git repo, so `_isolate_project` is what actually separates them.
                "permission": {"bash": self._bash_rules(),
                               "external_directory": "deny"},
            }
            if self.provider == "anthropic":
                auth = anthropic_auth()
                cred = ({"ANTHROPIC_AUTH_TOKEN": auth["auth_token"]} if "auth_token" in auth
                        else {"ANTHROPIC_API_KEY": auth["api_key"]})
                config["provider"] = {"anthropic": {
                    "models": {self.model: self._model_config()}}}
            elif self.provider == "together":
                cred = {"TOGETHER_API_KEY": api_key("together")}
                # Together serverless: declare an explicit OpenAI-compatible provider
                config["provider"] = {"together": {
                    "npm": "@ai-sdk/openai-compatible",
                    "options": {"baseURL": TOGETHER_BASE_URL, "apiKey": "{env:TOGETHER_API_KEY}"},
                    "models": {self.model_id.split("/", 1)[1]: self._model_config()}}}
            else:
                cred = {"OPENROUTER_API_KEY": api_key("openrouter")}
                # openai-compatible npm, NOT the default @openrouter/ai-sdk-provider:
                # only this npm forwards model options into the request body, and the
                # body is the only place OpenRouter's reasoning and provider-routing
                # controls exist (verified 3/3 reasoning=0 with this shape, against a
                # baseline that reasons every time).
                config["provider"] = {"openrouter": {
                    "npm": "@ai-sdk/openai-compatible",
                    "options": {"baseURL": OPENROUTER_BASE_URL,
                                "apiKey": "{env:OPENROUTER_API_KEY}"},
                    "models": {self.model: self._model_config()}}}
            env = {**os.environ,
                   # OpenCode resolves its project root from PWD, not from the process
                   # cwd. Inheriting the parent's PWD made it write the generated app
                   # into the REPO instead of the per-case workspace — verified: a probe
                   # with cwd=/tmp/... created the file under the repo root, and every
                   # parallel worker would have written to that same place.
                   "PWD": str(self.project_dir),
                   "XDG_DATA_HOME": f"{state}/data", "XDG_CONFIG_HOME": f"{state}/config",
                   "XDG_CACHE_HOME": f"{state}/cache", "XDG_STATE_HOME": f"{state}/state",
                   "NO_PROXY": "127.0.0.1,localhost", **cred}
            cfg_dir = Path(state) / "config" / "opencode"
            cfg_dir.mkdir(parents=True)
            db = Path(state) / "data" / "opencode" / "opencode.db"
            if self.mcp_config:
                config["mcp"] = _mcp_with_session(self.mcp_config, db, self.max_steps)
            (cfg_dir / "opencode.json").write_text(json.dumps(config))
            if not _isolate_project(self.project_dir):
                self.flags.append("workspace not isolated (git init failed): "
                                  "sibling cells may be visible to the agent")
            # NOTE: OpenCode cannot use Claude subscription OAuth (provider policy;
            # third-party subscription login was removed). opencode_sonnet requires
            # ANTHROPIC_API_KEY (env or key.txt 'anthropic: sk-ant-api...').
            # (3) each _run gets a FRESH state dir, so the session DB restarts from
            # zero; carrying the previous call's total would subtract it from this one.
            self._harvested = (0, 0, 0)
            for attempt in range(retries + 1):
                try:
                    r = self._spawn(prompt, env)
                except subprocess.TimeoutExpired:  # only if a timeout is configured
                    self.flags.append(f"opencode timed out ({_OC_TIMEOUT}s)")
                    self._harvest_tokens(db)
                    continue
                self._n_calls = getattr(self, "_n_calls", 0) + 1
                self._log_dir().joinpath(f"{self._n_calls:02d}.log").write_text(
                    f"# exit={r.returncode}\n{r.stdout}\n--- stderr ---\n{r.stderr}")
                self._harvest_tokens(db)
                if r.returncode == 0:
                    if not r.stdout.strip():
                        # Exhausting the step budget ends the session with no closing
                        # message. The work still happened, so this is a flag, not a
                        # failure — retrying it doubled the cost and then crashed the cell.
                        self.flags.append("opencode produced no final message "
                                          "(step budget likely exhausted)")
                    return
                self.flags.append(f"opencode exit={r.returncode} stdout={len(r.stdout)}B "
                                  f"stderr={r.stderr.strip()[-300:]!r} (attempt {attempt + 1})")
        # Every attempt failed. RAISE — returning here let the strategy deploy and score
        # whatever half-written workspace was left, record `done`, and be skipped forever
        # on resume: a harness failure scored as a model failure, permanently.
        raise RuntimeError(f"opencode failed after {retries + 1} attempts: "
                           f"{self.flags[-1] if self.flags else 'no output'}")

    def _spawn(self, prompt: str, env: dict) -> subprocess.CompletedProcess:
        """Run the CLI in its own process group and kill the GROUP on timeout.

        `subprocess.run(timeout=...)` kills only the immediate child; opencode's own
        children (notably the MCP server) survive, keep the pipes open, and go on
        spending tokens. An orphan from a killed pilot was still running 18 minutes
        later, having made ~490 tester calls.
        """
        # An explicit --title keeps OpenCode from generating one with `small_model`:
        # that reply is an assistant message in the same session DB, so it would land in
        # the dev-token totals and the turn counter under a DIFFERENT model. Compaction
        # is deliberately left at its default (auto) — it is the agent's own feature and
        # part of what a single-session operationalization means.
        proc = subprocess.Popen(
            [self.binary, "run", "--model", self.model_id,
             "--title", self.project_dir.name, prompt],
            cwd=self.project_dir, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, env=env, start_new_session=True)
        pgid = proc.pid  # start_new_session makes the child its own group leader
        try:
            out, err = proc.communicate(timeout=_OC_TIMEOUT)
        except subprocess.TimeoutExpired:
            # SIGTERM first so the group's own handlers run — the MCP server owns a
            # deployed app, and SIGKILL gave it no chance to stop it (an app survived
            # a timed-out cell with PPID 1). SIGKILL then sweeps whatever ignored it.
            for sig, grace in ((signal.SIGTERM, 10), (signal.SIGKILL, 5)):
                try:
                    os.killpg(os.getpgid(proc.pid), sig)
                except (ProcessLookupError, PermissionError):
                    proc.kill()
                try:
                    proc.communicate(timeout=grace)
                    break
                except subprocess.TimeoutExpired:
                    continue
            raise
        finally:
            # Reap the group even on SUCCESS: a session that backgrounded a server
            # (condition D may) leaves it running when opencode itself exits, and it
            # is in no registry that normal completion would clean up.
            _reap_group(pgid)
            # Violation insurance: agents have backgrounded servers DESPITE the prompt
            # and the deny rules, and one survivor made another cell's deploy fail with
            # EADDRINUSE. Anything still rooted in this workspace is killed and flagged.
            strays = _reap_workspace(self.project_dir)
            if strays:
                self.flags.append(f"killed {len(strays)} process(es) the agent left running")
        return subprocess.CompletedProcess(proc.args, proc.returncode, out, err)

    def _record_delta(self, phase: str, tin: int, tout: int, ncalls: int = 1) -> None:
        """OpenCode's session DB is CUMULATIVE and is re-read after every retry, so
        recording its totals each time counted a failed attempt again on the next
        pass. Record only the increment since the last harvest — including the CALL
        count, which is the agent's real turn count rather than one per harvest."""
        d_in, d_out = tin - self._harvested[0], tout - self._harvested[1]
        d_calls = ncalls - self._harvested[2]
        self._harvested = (tin, tout, ncalls)
        if d_in or d_out:
            self.usage.record(phase, d_in, d_out, max(d_calls, 0))

    def _check_reasoning(self, nreason: int) -> None:
        """Note reasoning that the config asked to disable.

        Disabling reasoning is a cost measure, not a validity gate, so this only
        records what happened — occasional stray reasoning is fine. It exists because
        two misconfigurations each ran a whole pilot with reasoning fully on while the
        manifest said off, and neither was visible until a session DB was read by hand:
        the failure costs tokens without erroring, so the outcome is worth checking.
        """
        from .config import NO_THINKING_MODELS
        if not (nreason and self.model in NO_THINKING_MODELS):
            return
        head = "reasoning not disabled"      # cumulative DB totals: keep one flag
        self.flags = [f for f in self.flags if not f.startswith(head)]
        self.flags.append(f"{head}: {nreason} reasoning tokens")
        log.warning("%s produced %d reasoning tokens despite config", self.model, nreason)

    def _harvest_tokens(self, db_path: Path) -> None:
        """Sum assistant-message token usage from OpenCode's session DB into Usage."""
        if self.usage is None or not db_path.exists():
            return
        try:
            import sqlite3
            con = sqlite3.connect(db_path)
            con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            tin = tout = ncalls = nreason = 0
            for (data,) in con.execute("select data from message"):
                d = json.loads(data)
                t = d.get("tokens") or {}
                if d.get("role") == "assistant" and t:
                    tin += t.get("input", 0) + (t.get("cache", {}) or {}).get("read", 0)
                    # reasoning is a SEPARATE field here (total = input + output +
                    # reasoning), so leaving it out under-reports what was generated
                    nreason += t.get("reasoning", 0)
                    tout += t.get("output", 0) + t.get("reasoning", 0)
                    ncalls += 1   # one billed model call, i.e. one agent turn
            con.close()
            self._check_reasoning(nreason)
            if tin or tout:
                self._record_delta("dev", tin, tout, ncalls)
        except Exception as e:  # noqa: BLE001 — accounting must never kill a run
            self.flags.append(f"token harvest failed: {e}")
