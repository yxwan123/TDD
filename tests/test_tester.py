

def test_dead_navigation_classification():
    from tddev.tester import _dead_navigation
    app = "http://127.0.0.1:54321"
    assert _dead_navigation("http://localhost:3000/", app) == "http://localhost:3000/"
    assert _dead_navigation("http://localhost:54321/page", app) is None   # same app, alias host
    assert _dead_navigation("http://127.0.0.1:54321/x", app) is None
    assert _dead_navigation("about:blank", app) is None                    # crash, not navigation
    assert _dead_navigation(None, app) is None
    assert _dead_navigation("https://example.com/", app) == "https://example.com/"


def test_act_refuses_foreign_navigation():
    from tddev import browser as br
    out = br.act(None, {"kind": "navigate", "target": "http://localhost:3000/"},
                 "http://127.0.0.1:54321")
    assert out.startswith("error: refusing to navigate")
    out2 = br.act(None, {"kind": "navigate", "target": "https://example.com/x"},
                  "http://127.0.0.1:54321")
    assert out2.startswith("error: refusing to navigate")


def test_pending_nav_url_extraction():
    from tddev.tester import _pending_nav_url
    msg = ('observe failed: Locator.aria_snapshot: Timeout 5000ms exceeded.\n'
           'Call log:\n  - waiting for locator("body").first\n'
           '    - waiting for" http://localhost:3000/" navigation to finish')
    assert _pending_nav_url(msg) == "http://localhost:3000/"
    assert _pending_nav_url("observe failed: something else") is None


# -- selector tolerance at the tool boundary ---------------------------------
#
# Targets arrive as JSON string values and models leave formatting artifacts in them.
# Playwright rejects the result with InvalidSelectorError, so the tester cannot click
# anything and returns `blocked`: 76% of ALL evaluations in the first OpenCode pilot,
# which excluded condition A entirely. Canonicalization repairs formatting only — the
# role and name the model stated are never reinterpreted.


def test_targets_are_canonicalized_at_the_tool_boundary():
    from tddev.browser import _clean_target

    cases = [
        (r'a[href=\"/donations\"]', 'a[href="/donations"]'),          # escaped quotes
        ('role=link[name="Food Donations"]\\', 'role=link[name="Food Donations"]'),
        ('role=button[name="Save"]</target>', 'role=button[name="Save"]'),
        ('  #add-btn \n ', '#add-btn'),                               # stray whitespace
        (r'role=link[name="Login"]\n', 'role=link[name="Login"]'),   # LITERAL backslash-n
        (r'\n#add-btn\t', '#add-btn'),
        ('"role=link[name=\'Home\']"', "role=link[name='Home']"),     # whole target re-quoted
        # a prose gloss appended to a valid selector (31% of loop evals in one pilot)
        ('button[name="Wallpapers"] (in Categories)', 'button[name="Wallpapers"]'),
        ('role=link[name="Home"]  (top nav) ', 'role=link[name="Home"]'),
        # ...but a CSS pseudo-class parenthesis is SELECTOR SYNTAX and must survive
        ('li:nth-child(2)', 'li:nth-child(2)'),
        ('button:not(.disabled)', 'button:not(.disabled)'),
        ('.card > button:nth-of-type(1)', '.card > button:nth-of-type(1)'),
    ]
    for raw, want in cases:
        assert _clean_target(raw) == want, f"{raw!r} -> {_clean_target(raw)!r}"


class _FakeLoc:
    def __init__(self, n):
        self.n, self.first = n, self

    def count(self):
        return self.n


class _FakePage:
    """Records what `_locate` resolved to. `css_hits` is how many nodes CSS matches."""

    def __init__(self, css_hits=0, role_hits=1, placeholder_hits=0, text_hits=1):
        self.css_hits, self.role_hits = css_hits, role_hits
        self.placeholder_hits, self.text_hits = placeholder_hits, text_hits
        self.seen = {}

    def locator(self, sel):
        self.seen["css"] = sel
        return _FakeLoc(self.css_hits)

    def get_by_role(self, role, name=None, exact=False):
        self.seen["role"] = (role, name)
        return _FakeLoc(self.role_hits)

    def get_by_text(self, text, exact=False):
        self.seen["text"] = text
        return _FakeLoc(self.text_hits)

    def get_by_placeholder(self, text):
        self.seen["placeholder"] = text
        return _FakeLoc(self.placeholder_hits)

    def get_by_label(self, text):
        self.seen["label"] = text
        return _FakeLoc(0)


def test_escaped_target_still_resolves_to_the_stated_role():
    from tddev.browser import _locate

    p = _FakePage(css_hits=1)
    _locate(p, r'role=link[name=\"Food Donations\"]')
    assert p.seen["role"] == ("link", "Food Donations"), "escaping must not mangle the name"

    p = _FakePage(css_hits=1)
    _locate(p, r'a[href=\"/donations\"]')
    assert p.seen["css"] == 'a[href="/donations"]', "a CSS target must reach Playwright clean"


def test_aria_role_written_as_css_falls_back_only_when_it_matches_nothing():
    """`link[name="Food Donations"]` is VALID CSS — it matches an HTML <link> carrying a
    name attribute — so a model writing it for the ARIA role fails SILENTLY instead of
    erroring, which is worse than a rejection."""
    from tddev.browser import _locate

    p = _FakePage(css_hits=0)
    _locate(p, 'link[name="Food Donations"]')
    assert p.seen["role"] == ("link", "Food Donations"), "should retry as a role"

    # ...but a CSS selector that actually matches must never be reinterpreted:
    # button[name="submit"] legitimately means <button name="submit">, whose accessible
    # name is its visible text, not "submit".
    p = _FakePage(css_hits=1)
    _locate(p, 'button[name="submit"]')
    assert "role" not in p.seen and p.seen["css"] == 'button[name="submit"]'


def test_a_fail_built_only_on_unusable_selectors_becomes_an_error():
    """A verdict reached without ever interacting with the page is evidence about the
    tester's selector syntax, not the app — and it is worse than an exclusion, because
    the report is handed to the dev agent as a repair request for a bug that does not
    exist. Condition C logged three such "application failures" in the pilot.
    """
    from tddev.browser import BAD_SELECTOR
    from tddev.tester import _selector_blocked

    bad = f"error: {BAD_SELECTOR}: InvalidSelectorError"
    click = {"kind": "click", "target": "x"}

    assert _selector_blocked([{"action": click, "result": bad},
                              {"action": click, "result": bad}])

    # the tail is what counts: logging in successfully and THEN being unable to express
    # the next link is exactly the case that produces a false app failure
    assert _selector_blocked([{"action": click, "result": "ok"},
                              {"action": click, "result": bad},
                              {"action": click, "result": bad}])
    # ...but a successful interaction AFTER the bad selectors settles them
    assert not _selector_blocked([{"action": click, "result": bad},
                                  {"action": click, "result": "ok"}])
    # a genuine error anywhere in the tail means the app really was exercised
    assert not _selector_blocked([{"action": click, "result": "ok"},
                                  {"action": click, "result": bad},
                                  {"action": click, "result": "error: Timeout 5000ms"}])
    # a genuine failure to find an element is not a selector problem
    assert not _selector_blocked([{"action": click, "result": "error: Timeout 5000ms exceeded"}])
    # navigation needs no selector, and an observation-only test targets nothing
    assert not _selector_blocked([{"action": {"kind": "navigate"}, "result": bad}])
    assert not _selector_blocked([])


def test_invalid_selector_errors_are_marked_for_the_guard():
    from tddev.browser import BAD_SELECTOR, _bad_selector

    assert _bad_selector('"link[name=x]\\" is not a valid selector')
    assert _bad_selector("InvalidSelectorError: unexpected token")
    assert not _bad_selector("Timeout 5000ms exceeded waiting for locator")
    assert BAD_SELECTOR


def test_scripting_urls_are_refused_with_a_tool_error():
    """MiniMax tried to read computed CSS with `javascript:void(getComputedStyle(...))`.
    Not starting with http, it was concatenated onto the app URL, the server answered
    "Cannot GET /javascript:...", and the tester recorded a colour-theme FAILURE against
    an app that was fine. A tester-tool limit must not read as an application defect.
    """
    from tddev import browser as br

    for target in ("javascript:void(getComputedStyle(document.body))",
                   "data:text/html,<b>x</b>", "file:///etc/passwd", "about:blank"):
        out = br.act(None, {"kind": "navigate", "target": target}, "http://127.0.0.1:5432")
        assert "only http(s) pages can be opened" in out, target
        assert "screenshot" in out, "the tester needs to be told what to do instead"

    # a host:port guess is a different mistake, answered by the foreign-origin check
    out = br.act(None, {"kind": "navigate", "target": "http://localhost:3000/"},
                 "http://127.0.0.1:5432")
    assert out.startswith("error: refusing to navigate")


def test_mangled_targets_salvage_to_the_named_element():
    """The tester usually KNOWS the element — its blocked reports name it correctly —
    and fails only at selector spelling. 37% of loop evaluations in one run were thrown
    away over that. A resolvable role+name buried in a mangled string must still locate;
    these are the three shapes observed verbatim in that run's reports.
    """
    from tddev.browser import _locate

    # invented option syntax appended to a valid role target
    p = _FakePage()
    _locate(p, 'role=combobox[name="Sort by:"]|option:nth-of-type(2)')
    role, name = p.seen["role"]
    name = getattr(name, "pattern", name).replace("\\", "")   # regex-escaped or plain
    assert role == "combobox" and "Sort by:" in name

    # doubled trailing quote-bracket junk
    p = _FakePage()
    _locate(p, 'role=textbox[name="Search policies (e.g. Test Item)..."]"]"')
    assert p.seen["role"][0] == "textbox"

    # role exists but the (truncated) name matches nothing -> falls through to
    # substring role match, then placeholder
    p = _FakePage(role_hits=0, placeholder_hits=1)
    _locate(p, 'role=textbox[name="Search policies"]')
    assert "placeholder" in p.seen, "must keep degrading until something matches"


def test_select_option_falls_back_to_clicking_a_custom_dropdown():
    """Playwright's select_option drives only native <select>; app-generated dropdowns
    are often custom comboboxes, where the correct interaction is open-then-click."""
    from tddev import browser as br

    class Loc:
        first = property(lambda self: self)

        def __init__(self):
            self.clicked = []

        def count(self):
            return 1

        def select_option(self, label=None):
            raise ValueError("Element is not a <select> element")

        def evaluate(self, script):
            return "div"          # custom combobox, not a native <select>

        def click(self):
            self.clicked.append(True)

    class Page:
        def __init__(self):
            self.loc, self.option_clicks = Loc(), []

        def locator(self, sel):
            return self.loc

        def get_by_role(self, role, name=None, exact=False):
            if role == "option":
                page_self = self

                class Opt:
                    first = property(lambda s: s)

                    def click(s):
                        page_self.option_clicks.append(name)

                return Opt()
            return self.loc

    pg = Page()
    out = br.act(pg, {"kind": "select_option",
                      "target": 'role=combobox[name="Sort by:"]', "value": "Date"}, "http://x")
    assert out == "ok"
    assert pg.loc.clicked, "the dropdown must be opened"
    assert pg.option_clicks == ["Date"], "the option must be clicked by its label"


def test_unusable_selector_error_teaches_the_correction():
    from tddev.browser import BAD_SELECTOR
    from tddev import browser as br

    class Loc:
        first = property(lambda self: self)

        def count(self):
            return 0

        def click(self):
            raise ValueError('"x|y" is not a valid selector')

    class Page:
        def locator(self, sel):
            return Loc()

        def get_by_role(self, *a, **k):
            return Loc()

        def get_by_placeholder(self, *a):
            return Loc()

        def get_by_label(self, *a):
            return Loc()

        def get_by_text(self, *a, **k):
            return Loc()

    out = br.act(Page(), {"kind": "click", "target": "x|y"}, "http://x")
    assert BAD_SELECTOR in out and "select_option" in out and "accessibility tree" in out


def test_native_select_failures_stay_genuine_errors():
    """A native <select> that fails select_option has a REAL problem — the option is
    missing or disabled. Falling back to open-then-click there would click some
    unrelated role=option elsewhere on the page and mask an app failure as success."""
    from tddev import browser as br

    class Loc:
        first = property(lambda self: self)

        def __init__(self):
            self.clicked = []

        def count(self):
            return 1

        def select_option(self, label=None):
            raise ValueError('did not find some options: ["Missing Option"]')

        def evaluate(self, script):
            return "select"        # NATIVE

        def click(self):
            self.clicked.append(True)

    class Page:
        def __init__(self):
            self.loc, self.option_clicks = Loc(), []

        def locator(self, sel):
            return self.loc

        def get_by_role(self, role, name=None, exact=False):
            if role == "option":
                raise AssertionError("must not reach for a global option on a native select")
            return self.loc

    pg = Page()
    out = br.act(pg, {"kind": "select_option", "target": "#sort", "value": "Missing Option"},
                 "http://x")
    assert out.startswith("error:") and "did not find" in out
    assert not pg.loc.clicked, "the select must not be blindly clicked open"


def test_salvage_refuses_ambiguous_matches():
    """Salvage is a guess, so its bar is higher than the literal path's: a truncated
    name matching SEVERAL controls must stay unresolved rather than silently testing
    the first one — a confident verdict about the wrong element is worse than blocked."""
    from tddev.browser import _salvage

    ambiguous = _FakePage(role_hits=2, text_hits=2)   # "Search" matches two controls
    assert _salvage(ambiguous, 'role=textbox[name="Search"]"]"') is None

    unique = _FakePage(role_hits=1)
    assert _salvage(unique, 'role=textbox[name="Search"]"]"') is not None


def test_aria_snapshot_syntax_salvages_to_the_role():
    """The oracle writes selectors straight from the tree it reads: `textbox "Name"`.
    That is ARIA-snapshot syntax, not CSS — it excluded a GT test from n_valid twice
    (000070_C, 000012_D would-be) because nothing could ever parse it."""
    from tddev.browser import _salvage

    p = _FakePage(role_hits=1)
    assert _salvage(p, 'textbox "Name"') is not None
    role, name = p.seen["role"]
    assert role == "textbox" and "Name" in getattr(name, "pattern", str(name))
