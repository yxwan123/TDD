"""Playwright wrapper: one browser per worker, one context per test case.

All teardown paths are guarded — a close failure must never destroy a verdict.
"""
from __future__ import annotations

import logging
import re
from contextlib import contextmanager

from playwright.sync_api import sync_playwright

from .config import ACTION_TIMEOUT_MS

log = logging.getLogger("tddev.browser")


class BrowserCrash(Exception):
    """Playwright driver/browser died — infrastructure error, not an app verdict.

    Carries the page URL at crash time (when obtainable) so the tester can tell
    a genuine driver death from the app navigating into a dead absolute URL."""

    def __init__(self, msg: str, url: str | None = None):
        super().__init__(msg)
        self.url = url


class BrowserWorker:
    """Owned by exactly one worker thread. Launches Chromium once, hands out
    fresh contexts per test case."""

    def __init__(self):
        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(headless=True)

    @contextmanager
    def page(self, url: str):
        ctx = None
        try:
            ctx = self._browser.new_context()
            page = ctx.new_page()
            page.set_default_timeout(ACTION_TIMEOUT_MS)
            page.goto(url, timeout=15000)
            yield page
        finally:
            if ctx is not None:
                try:
                    ctx.close()
                except Exception as e:  # noqa: BLE001 — never let teardown override a verdict
                    log.warning("context close failed (ignored): %s", e)

    def close(self) -> None:
        for fn in (self._browser.close, self._pw.stop):
            try:
                fn()
            except Exception:  # noqa: BLE001
                pass


def foreign_origin(url: str | None, app_url: str) -> bool:
    """True if url points away from the app under test (other host or port).
    localhost and 127.0.0.1 are treated as the same host."""
    if not url or not url.startswith(("http://", "https://")):
        return False  # about:blank / chrome-error = not a navigation target
    from urllib.parse import urlsplit
    a, c = urlsplit(app_url), urlsplit(url)
    local = {"localhost", "127.0.0.1"}
    same_host = c.hostname in local and a.hostname in local
    return not (same_host and (c.port or 80) == (a.port or 80))


def observe(page) -> str:
    """ARIA snapshot of the page (first body — LLM HTML sometimes has several)."""
    try:
        snap = page.locator("body").first.aria_snapshot()
        return snap if snap.strip() else "(page is empty — no rendered content)"
    except Exception as e:  # noqa: BLE001
        try:
            url = page.url
        except Exception:  # noqa: BLE001
            url = None
        raise BrowserCrash(f"observe failed: {e}", url=url) from e


def screenshot_jpeg(page) -> bytes | None:
    """Viewport screenshot for vision-capable testers; None on failure (not fatal)."""
    try:
        return page.screenshot(type="jpeg", quality=55)
    except Exception:  # noqa: BLE001
        return None


ACTIONS_SCHEMA = {
    "type": "object",
    "properties": {
        "kind": {"type": "string", "enum": ["navigate", "click", "fill", "press", "select_option"]},
        "target": {"type": "string", "description":
                   "For navigate: a relative path. Otherwise the selector ALONE — no commentary, "
                   "no parenthetical note, no surrounding quotes, no escaped quotes. One of: "
                   "role=<role>[name=\"<accessible name>\"] (preferred; mirrors the accessibility "
                   "tree), text=<visible text>, or a CSS selector such as #add-btn. "
                   "Valid: role=button[name=\"Add item\"]  —  Invalid: "
                   "button[name=\"Add\"] (in Categories). "
                   "For select_option the target is the DROPDOWN ELEMENT ITSELF, e.g. "
                   "role=combobox[name=\"Sort by:\"] — never the option, and never any "
                   "option syntax appended to it."},
        "value": {"type": "string", "description":
                  "Text for fill, key for press. For select_option: the option's visible "
                  "label, e.g. \"Date\" — the option goes HERE, not in target."},
    },
    "required": ["kind"],
}


SETTLE_IDLE_MS = 1500   # cap on waiting for in-flight requests
SETTLE_RENDER_MS = 300  # frame budget for the re-render those requests trigger


def _settle(page) -> None:
    """Let the page finish reacting before the next observation reads it.

    `observe()` snapshots the accessibility tree immediately after an action, so
    on a re-rendering SPA a click returns before the DOM it triggers exists and
    the tester judges the PREVIOUS page. The screenshot is captured after the
    tree, which is why reports contradicted themselves — one said the Home page
    was still showing while the image beside it showed the new route.

    This was masked until selector handling became tolerant: roughly a third of
    targeting attempts used to fail, and the retry turns incidentally gave the
    app time to render. Fixing the selectors removed the accidental wait and
    turned correct pages into failures — measured at -5.2 and -9.5 accuracy
    points across two datasets re-scored on byte-identical workspaces.
    """
    try:
        page.wait_for_load_state("networkidle", timeout=SETTLE_IDLE_MS)
    except Exception:  # noqa: BLE001 — a busy page is not an error, just not idle
        pass
    try:
        page.wait_for_timeout(SETTLE_RENDER_MS)
    except Exception:  # noqa: BLE001 — page/context gone; the caller reports it
        pass


def act(page, action: dict, app_url: str) -> str:
    """Execute one action. Returns a short result string; raises BrowserCrash on
    driver death. Ordinary action errors (bad selector, timeout) are returned as
    text so the LLM can self-correct."""
    kind = action.get("kind")
    target = action.get("target", "")
    value = action.get("value", "")
    try:
        if kind == "navigate":
            if _NON_HTTP_SCHEME.match(target):
                # `javascript:void(getComputedStyle(...))` was concatenated onto the app
                # URL, the server answered "Cannot GET /javascript:...", and the tester
                # concluded the app had failed its colour-theme test. A tester-tool limit
                # must never be reported as an application defect.
                return ("error: only http(s) pages can be opened — scripting, data and "
                        "file URLs are unsupported. To check styling, colours or computed "
                        "CSS, read the screenshot and the accessibility tree instead.")
            url = target if target.startswith("http") else app_url.rstrip("/") + "/" + target.lstrip("/")
            if foreign_origin(url, app_url):
                return (f"error: refusing to navigate to {url} — it is not the app under test "
                        f"(the app is served ONLY at {app_url}; never guess other hosts or ports). "
                        "Use a relative path instead.")
            page.goto(url, timeout=15000)
        else:
            loc = _locate(page, target)
            if kind == "click":
                loc.click()
            elif kind == "fill":
                loc.fill(value)
            elif kind == "press":
                page.keyboard.press(value or target)
            elif kind == "select_option":
                try:
                    loc.select_option(label=value)   # native <select>
                except Exception as e:  # noqa: BLE001
                    if "Connection closed" in str(e) or "has been closed" in str(e):
                        raise
                    # Open-then-click ONLY for elements confirmed non-native: Playwright's
                    # select_option cannot drive a custom combobox no matter how
                    # well-formed the target is. A NATIVE <select> that failed has a real
                    # problem (the option is missing or disabled) — falling back there
                    # would click some unrelated role=option elsewhere on the page and
                    # mask a genuine app failure as success.
                    if _tag(loc) == "select":
                        raise
                    loc.click()
                    page.get_by_role("option", name=value).first.click()
            else:
                return f"error: unknown action kind {kind!r}"
        _settle(page)
        return "ok"
    except Exception as e:  # noqa: BLE001
        msg = str(e).splitlines()[0][:300]
        if "Connection closed" in msg or "has been closed" in msg:
            raise BrowserCrash(msg) from e
        if _bad_selector(msg):
            # Marked so the tester can tell "the app did not respond" apart from
            # "I could not express what to click" — see tester._selector_blocked.
            # The correction is spelled out because a bare rejection produced blind
            # retry spirals (11 identical attempts on one malformed target).
            return (f"error: {BAD_SELECTOR}: {msg}. Write the target EXACTLY as the "
                    'accessibility tree shows it, e.g. role=combobox[name="Sort by:"]. '
                    "For dropdowns use kind=select_option with the option label in value.")
        return f"error: {msg}"


_ROLE_NAME = re.compile(r'(?:role=)?([a-zA-Z-]+)(?:\[name="?(.*?)"?\])?$')

BAD_SELECTOR = "unusable selector"

# Named explicitly rather than "anything with a scheme": `localhost:3000/x` also parses
# as one, and that is a host guess the foreign-origin check should answer, not this.
_NON_HTTP_SCHEME = re.compile(r"^(javascript|data|blob|file|about|chrome|view-source):",
                              re.I)


def _tag(loc) -> str | None:
    """Element tag name, or None when it cannot be determined. Callers treat None as
    'do not guess': an element we cannot even inspect is not a safe fallback target."""
    try:
        return loc.evaluate("el => el.tagName.toLowerCase()")
    except Exception:  # noqa: BLE001
        return None


def _bad_selector(msg: str) -> bool:
    """Playwright rejected the selector string itself, rather than the page failing."""
    m = msg.lower()
    return ("invalidselectorerror" in m or "not a valid selector" in m
            or ("selector" in m and "unexpected token" in m))


def _clean_target(target: str) -> str:
    """Canonicalize a model-written target WITHOUT changing which element it names.

    Targets arrive as JSON string values and models leave the artifacts in: escaped
    quotes (`a[href=\\"/x\\"]`), escaped whitespace as the two LITERAL characters `\\n`,
    a lone trailing backslash, wrapping quotes, a stray `</target>` tag. Playwright
    rejects the result with InvalidSelectorError, and a tester that cannot click anything
    returns `blocked` — 76% of all evaluations in the first OpenCode pilot, which
    excluded condition A entirely. Only formatting is repaired here; the role and name
    the model stated are preserved exactly.
    """
    t = target.replace('\\"', '"').replace("\\'", "'")
    # `\n` arriving as backslash-plus-n is not whitespace to strip() and does not end in
    # a backslash for rstrip() — it has to be substituted before either can help.
    t = re.sub(r"\\[nrt]", " ", t)
    t = re.sub(r"</?target>", "", t).strip().rstrip("\\ ").strip()
    # A prose gloss appended to an otherwise valid selector:
    # `button[name="Wallpapers"] (in Categories)`. A CSS pseudo-class parenthesis never
    # has whitespace before it (`li:nth-child(2)`, `button:not(.disabled)`), so a
    # SPACE-separated trailing parenthetical is always commentary, never selector syntax.
    t = re.sub(r"\s+\([^()]*\)\s*$", "", t).strip()
    if len(t) > 1 and t[0] == t[-1] and t[0] in "\"'":   # the whole target re-quoted
        t = t[1:-1].strip()
    return t


def _count(loc) -> int:
    """Match count, treating an unusable selector as "matches nothing"."""
    try:
        return loc.count()
    except Exception:  # noqa: BLE001 — invalid selectors are the caller's fallback signal
        return 0


def _locate(page, target: str):
    """Resolve a target string to a Playwright locator (strict-safe via .first).

    The literal reading always wins when it matches something. When it matches nothing
    (or does not even parse), fall back to `_salvage`: the tester usually KNOWS the
    element — its failure reports name it correctly — and fails only at spelling the
    selector, so a resolvable role+name buried in a mangled string must still locate.
    """
    target = _clean_target(target)
    if target.startswith("text="):
        return page.get_by_text(target[5:], exact=False).first
    m = _ROLE_NAME.match(target)
    if target.startswith("role=") and m:
        role, name = m.group(1), m.group(2)
        loc = (page.get_by_role(role, name=name) if name else page.get_by_role(role)).first
        # A well-formed role= target can still miss: models truncate or half-quote long
        # accessible names ("Search policies (e.g. Test Item)...").
        return loc if _count(loc) else (_salvage(page, target) or loc)
    loc = page.locator(target).first
    # `link[name="Food Donations"]` is VALID CSS — it matches an HTML <link> carrying a
    # name attribute — so a model writing it for the ARIA role fails silently rather than
    # erroring. Retry as a role only when the literal reading matches nothing (an invalid
    # selector counts as nothing), so a genuine CSS selector is never reinterpreted.
    if m and m.group(2) and _count(loc) == 0:
        alt = page.get_by_role(m.group(1), name=m.group(2)).first
        if _count(alt):
            return alt
    if _count(loc) == 0:
        return _salvage(page, target) or loc
    return loc


# Two shapes: our bracket form (role=textbox[name="X"], however mangled) and raw
# ARIA-snapshot syntax (textbox "X") — the oracle wrote the latter verbatim from the
# tree it reads, and it is not CSS, so without this it can only ever error.
_SALVAGE_RX = re.compile(r'(?:role=)?([a-zA-Z-]+)\s*(?:\[\s*name\s*=\s*|\s+)"([^"]+)"')


def _salvage(page, target):
    """Best-effort resolution of a mangled target; None if nothing matches.

    Extracts the role and the quoted name fragment from whatever the model wrote —
    ignoring appended junk like `|option:nth-of-type(2)`, doubled `"]"]`, or prose —
    then resolves by role+name (exact, then substring, since long names arrive
    truncated), then by placeholder/label/text for form fields. 37% of loop
    evaluations in one run were thrown away as `blocked` over selector spelling while
    the reports named the right element.
    """
    m = _SALVAGE_RX.search(target)
    if not m:
        return None
    role, frag = m.group(1), m.group(2)
    pat = re.compile(re.escape(frag), re.I)
    for loc in (page.get_by_role(role, name=frag, exact=True),
                page.get_by_role(role, name=pat),
                page.get_by_placeholder(pat),
                page.get_by_label(pat),
                page.get_by_text(pat)):
        # Salvage is a guess, so its bar is higher than the literal path's: accept only
        # a UNIQUE match. A truncated name like "Search" can match several controls, and
        # silently picking the first would test the wrong one — worse than staying
        # blocked, because it produces a confident verdict about the wrong element.
        if _count(loc) == 1:
            return loc.first
    return None
