"""Testing agent: executes one structured test case against a live app in a browser.

Outcomes are tri-state: a genuine verdict (pass/partial/fail), or `error` with a
cause. Errors are infrastructure problems (browser crash, API failure, unreachable
server, no verdict) — the runner retries them and they never reach the dev agent
or the accuracy metric.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from . import browser as br
from .config import VISION_MODELS, tester_iters
from .llm import LLMClient, LLMError, image_block

log = logging.getLogger("tddev.tester")

VERDICTS = ("pass", "partial", "fail")
# `blocked` is a verdict the model may give but maps to an error outcome:
# retried once by the Evaluator, then excluded from N_valid.
ERROR_CAUSES = ("server_unreachable", "browser_crash", "api_error", "no_verdict", "tester_blocked")


@dataclass
class TestOutcome:
    test_id: str
    verdict: str                 # pass | partial | fail | error
    report: str = ""             # failure report (genuine verdicts only)
    error_cause: str = ""        # set iff verdict == "error"
    trajectory: list = field(default_factory=list)

    @property
    def is_error(self) -> bool:
        return self.verdict == "error"


_SYSTEM = """You are a web application tester. You interact with a live web app in a browser
to check whether ONE test case passes. Each turn you see the test case, the actions taken so
far with their results, and the current page's accessibility tree (plus a screenshot when
provided — use the screenshot to verify visual properties such as colors, styling, and layout).

Call exactly one tool per turn:
- `act` to perform the next browser action needed to follow the test steps.
- `verdict` once you have enough evidence. Use "pass" if the expected outcome is observed,
  "fail" if it is not, "partial" if it is partially satisfied. Judge the OUTCOME, not exact
  wording — equivalent phrasing or layout still passes. Steps that only require looking at
  the page need no action; verify them from the accessibility tree.

Account handling: if the task requires being logged in and no credentials are specified,
FIRST register a new account (email testuser@example.com, password Test@1234, name "Test
User", pick any required role), then log in with it. Report a login failure only if both
registration and login genuinely do not work.

Verdict rules:
- If an element or feature the steps require is ABSENT from the application, that is a
  genuine "fail" (missing functionality), not a blocked test.
- If the APPLICATION malfunctions — data never finishes loading, submissions have no
  effect, pages error or hang — that is a genuine "fail" (broken functionality). Do not
  keep retrying a broken flow and do not call it blocked; fail it with what you observed.
- Use "blocked" ONLY when you cannot complete the steps for reasons that may be your own
  limitation: the accessibility tree shows the element exists and reacts normally but your
  actions on it keep erroring. A blocked test is re-run later; never use it to avoid
  committing to a supported verdict.

Target syntax is strict: `target` carries the selector and NOTHING else — no explanation,
no parenthetical note such as "(in Categories)", no surrounding or escaped quotes, no
trailing text. Prefer role=<role>[name="<accessible name>"], which maps directly onto the
accessibility tree; text=<visible text> and CSS (#id, .class) also work.
  correct:   role=button[name="Add item"]
  incorrect: button[name="Add item"] (in Categories)

Dropdowns use select_option with TWO parts — the dropdown element in `target`, the
option's visible label in `value`:
  correct:   kind=select_option, target=role=combobox[name="Sort by:"], value=Date
  incorrect: target=role=combobox[name="Sort by:"]|option:nth-of-type(2)
Never invent option-selection syntax inside the target.

If an action fails, correct the target using what the accessibility tree actually shows.
Never repeat a target that has already failed — switch to a different form (role= to
text= to CSS). If none of them work on an element that is visibly present, say so in a
`blocked` verdict rather than retrying it further.

Stay on the application under test: it lives at the URL you started on. If a link leads to
an unreachable address (connection refused) or a different host/port, that is a genuine
navigation defect of the app — record it as evidence toward "fail", navigate back to the
starting URL, and continue checking what remains. Never guess other ports."""

_TOOLS = [
    {"name": "act", "description": "Perform one browser action.", "parameters": br.ACTIONS_SCHEMA},
    {"name": "verdict", "description": "Finish testing with a verdict.", "parameters": {
        "type": "object",
        "properties": {
            "verdict": {"type": "string", "enum": list(VERDICTS) + ["blocked"]},
            "report": {"type": "string", "description":
                       "For fail/partial: what was attempted, where it failed, what was observed "
                       "instead of the expected outcome. For blocked: what stopped you. "
                       "Empty for pass."},
        },
        "required": ["verdict"],
    }},
]


def _pending_nav_url(crash_msg: str) -> str | None:
    """Pending navigation target from a Playwright timeout call log, if any."""
    import re
    m = re.search(r'waiting for"? (https?://\S+?)"? navigation', crash_msg.replace("\n", " "))
    return m.group(1) if m else None


def _dead_navigation(current_url: str | None, app_url: str) -> str | None:
    """The URL the app steered the browser to, if it points away from the app.

    Sound ONLY because br.act() refuses tester-initiated foreign navigation:
    any pending foreign-origin navigation must come from app content (a link,
    redirect, or script) — an app defect (relative-URL contract), not infra."""
    if current_url and br.foreign_origin(current_url, app_url):
        return current_url
    return None


def run_test(llm: LLMClient, worker: br.BrowserWorker, test_case: dict, app_url: str) -> TestOutcome:
    tid = test_case.get("test_id", "?")
    trajectory: list[dict] = []
    max_iters = tester_iters(len(test_case.get("steps", [])))
    vision = llm.model in VISION_MODELS
    try:
        with worker.page(app_url) as page:
            for i in range(max_iters):
                last = i == max_iters - 1
                content = [{"type": "text",
                            "text": _context(test_case, trajectory, br.observe(page), last)}]
                if vision and (shot := br.screenshot_jpeg(page)):
                    content.append(image_block(llm.provider, shot))
                reply = llm.chat(
                    [{"role": "user", "content": content}],
                    system=_SYSTEM, tools=_TOOLS if not last else _TOOLS[1:], force_tool=True)
                call = next(iter(reply.tool_calls), None)
                if call is None:
                    trajectory.append({"note": "model returned no tool call"})
                    continue
                if call.name == "verdict":
                    v = call.args.get("verdict")
                    if v == "blocked":
                        return TestOutcome(tid, "error", error_cause="tester_blocked",
                                           report=call.args.get("report", ""), trajectory=trajectory)
                    if v not in VERDICTS:
                        trajectory.append({"note": f"invalid verdict {v!r}"})
                        continue
                    report = call.args.get("report", "") if v != "pass" else ""
                    if v != "pass" and _selector_blocked(trajectory):
                        return TestOutcome(
                            tid, "error", error_cause="tester_blocked", trajectory=trajectory,
                            report="every element-targeting action was rejected as an "
                                   f"unusable selector. Tester report: {report[:300]}")
                    return TestOutcome(tid, v, report=_final_report(test_case, trajectory, report),
                                       trajectory=trajectory)
                result = br.act(page, call.args, app_url)
                trajectory.append({"action": call.args, "result": result})
        return TestOutcome(tid, "error", error_cause="no_verdict", trajectory=trajectory)
    except br.BrowserCrash as e:
        # page.url when the crash fired; if a navigation never committed it still shows
        # the old URL, so also parse the pending target from Playwright's call log
        dead = _dead_navigation(getattr(e, "url", None), app_url) \
            or _dead_navigation(_pending_nav_url(str(e)), app_url)
        if dead:  # app content steered the browser to a dead absolute URL — genuine defect
            return TestOutcome(tid, "fail",
                               report=f"Following the app's own content led the browser to {dead}, "
                                      "which is not the app's address, and the page never loaded — "
                                      "a hardcoded absolute URL in the app instead of a relative one.",
                               trajectory=trajectory)
        return TestOutcome(tid, "error", error_cause="browser_crash", report=str(e), trajectory=trajectory)
    except LLMError as e:
        return TestOutcome(tid, "error", error_cause="api_error", report=str(e), trajectory=trajectory)
    except Exception as e:  # noqa: BLE001 — e.g. app died between health check and page open
        msg = str(e).splitlines()[0][:300]
        cause = "server_unreachable" if "ERR_CONNECTION" in msg or "CONNECTION_REFUSED" in msg \
            else "browser_crash"
        return TestOutcome(tid, "error", error_cause=cause, report=msg, trajectory=trajectory)


def _selector_blocked(trajectory: list) -> bool:
    """True when the run ENDED on unusable selectors, i.e. every element-targeting
    action since the last successful interaction was rejected as one.

    A non-pass verdict reached that way is evidence about the tester's selector syntax,
    not about the app — and it is worse than an exclusion, because the report is handed
    to the dev agent as a repair request for a bug that does not exist.

    Measuring the tail rather than the whole run matters: a test that logs in
    successfully and only then cannot express the next link is exactly the case that
    produces a false app failure. A single genuine error in the tail (a timeout, a
    missing element) means the app really was exercised, so the verdict stands.
    """
    tail: list = []
    for t in trajectory:
        if "action" not in t or t["action"].get("kind") in (None, "navigate"):
            continue
        if str(t.get("result", "")).startswith("ok"):
            tail = []            # a real interaction: everything before it is settled
        else:
            tail.append(t)
    return bool(tail) and all(br.BAD_SELECTOR in str(t.get("result", "")) for t in tail)


def _context(tc: dict, trajectory: list, tree: str, last: bool) -> str:
    steps = "\n".join(f"  {i + 1}. {s}" for i, s in enumerate(tc.get("steps", [])))
    traj = "\n".join(f"  - {t.get('action')} -> {t.get('result', t.get('note'))}" for t in trajectory) or "  (none)"
    warn = ("\nThis is your FINAL turn: you MUST call `verdict` now based on the evidence so far."
            if last else "")
    return (f"# Test case {tc.get('test_id')}\nFeature: {tc.get('feature')}\nSteps:\n{steps}\n"
            f"Expected outcome: {tc.get('expected')}\n\n# Actions so far\n{traj}\n\n"
            f"# Current page (accessibility tree)\n{tree[:12000]}{warn}")


def _final_report(tc: dict, trajectory: list, reason: str) -> str:
    if not reason:
        return ""
    done = [t for t in trajectory if t.get("result") == "ok"]
    return (f"Feature: {tc.get('feature')}\nExpected: {tc.get('expected')}\n"
            f"Observed failure: {reason}\nSteps completed before failure: {len(done)}")
