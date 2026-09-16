"""Semantic coverage of a generated test suite against a human-authored reference.

Stage 1 is positioned as a test-*authoring* aid: its output goes to a human for
revision before any development happens. So the thing to measure is how much of
the reference acceptance criteria a generator recovers — not what an agent later
builds from it.

The matcher is a pinned judge, never the generator: a model grading its own output
would flatter it.
"""
from __future__ import annotations

import json
import re

from .llm import LLMClient, extract_json

_PROMPT = """Reference acceptance tests:
{ref}

Generated acceptance tests:
{gen}

For each reference test, determine whether the generated suite covers all its essential \
actions, required details, and observable outcomes.

Multiple generated tests may jointly cover one reference test. Count it as covered only \
when their combined checks cover the complete reference requirement.

Return ONLY a JSON array, one object per reference test, in the original order:

{{"ref_id":"GT-01","covered_by":["TC-02","TC-05"],"reason":"Together these tests cover \
the required action and outcome."}}

Use an empty list when coverage is incomplete:

{{"ref_id":"GT-02","covered_by":[],"reason":"The generated tests open the page but do \
not verify successful submission."}}

Use only IDs present in the supplied tests. Include every generated test that materially \
contributes to complete coverage."""


def _render(t: dict) -> str:
    """One test as a line, whatever shape it is in.

    Natural-language tests carry task/expected_result; structured ones carry
    feature/steps/expected. Both sides of the comparison render the same way, so the
    judge is never asked to reconcile two different formats — a difference in shape is
    not a difference in coverage.
    """
    what = t.get("task") or t.get("feature") or ""
    steps = t.get("steps") or []
    if steps and "; ".join(steps) != what:
        what = f'{what} | steps: {"; ".join(steps)}' if what else "; ".join(steps)
    outcome = t.get("expected_result") or t.get("expected") or ""
    return f'- {t["test_id"]}: {what} -> expected: {outcome}'


def _match_once(reference: list[dict], generated: list[dict], judge: LLMClient) -> dict:
    """One ballot. Raises if the reply cannot be read as a verdict on this reference.

    A ballot that yields no recognized reference id is a FAILED CALL, never a vote
    of "nothing is covered" — conflating the two scored 28% of ballots as zero
    coverage and produced entirely fictitious 0.0% cells.
    """
    ref = "\n".join(_render(r) for r in reference)
    gen = "\n".join(_render(g) for g in generated)
    text = judge.chat([{"role": "user", "content": _PROMPT.format(ref=ref, gen=gen)}]).text
    # Models asked for "a JSON array" sometimes answer with one object per line. That is
    # a well-formed verdict in a different wrapper, not a failed call — rejecting it
    # would drop whole applications over a formatting preference. Note extract_json does
    # not raise on that input: it returns the FIRST object, so a dict result (or anything
    # that is not a list of objects) has to fall through to the scan as well.
    try:
        rows = extract_json(text)
    except ValueError:
        rows = None
    if not (isinstance(rows, list) and any(isinstance(r, dict) for r in rows)):
        rows = [json.loads(m) for m in re.findall(r"\{[^{}]*\}", text)]
    # Trust the reference list, not the model's bookkeeping: a dropped or invented
    # row would silently change the denominator.
    valid = {g["test_id"] for g in generated}
    ballot = {}
    for r in rows:
        if not isinstance(r, dict):
            continue
        cb = r.get("covered_by")
        cb = [] if cb is None else ([cb] if isinstance(cb, str) else list(cb))
        # Drop ids the suite does not contain: an invented id would otherwise count
        # as coverage supplied by a test that does not exist.
        ballot[r.get("ref_id")] = {"ids": [c for c in cb if c in valid],
                                   "reason": r.get("reason", "")}
    known = {r["test_id"] for r in reference}
    if not known & set(ballot):
        raise ValueError(f"ballot names no reference id; reply began: {text[:200]!r}")
    return ballot


def match(reference: list[dict], generated: list[dict], judge: LLMClient,
          votes: int = 3) -> tuple[list[dict], list[dict]]:
    """Per reference item: is it covered, by majority vote of `votes` judge calls.

    Voting is not decoration. The judge cannot be pinned to temperature 0 (Sonnet 5
    rejects the parameter), and a single call intermittently returns a degenerate
    all-null verdict — one suite that genuinely covers 8/8 was scored 0/8. Majority
    over independent calls removes that mode. Raw ballots are returned for auditability.
    """
    ballots, failures = [], []
    for _ in range(votes * 3):  # retry budget; unparseable replies are not verdicts
        if len(ballots) == votes:
            break
        try:
            ballots.append(_match_once(reference, generated, judge))
        except Exception as e:  # noqa: BLE001 — kept for the run record
            failures.append(str(e)[:200])
    # Quorum: tolerate one lost ballot only when voting, never demand more ballots than
    # were asked for (votes=1 previously required 2 and could never be satisfied).
    if len(ballots) < (votes - 1 if votes >= 3 else votes):  # no quorum -> unscorable, not 0%
        raise ValueError(f"judge produced {len(ballots)}/{votes} usable ballots: {failures}")
    out = []
    for r in reference:
        picks = [b.get(r["test_id"], {"ids": [], "reason": ""}) for b in ballots]
        yes = [p for p in picks if p["ids"]]
        covered = bool(picks) and len(yes) * 2 > len(picks)  # strict majority say covered
        # Union of what the covering ballots credited — a joint cover is a SET of
        # tests, so keeping only one of them would misreport how it was covered.
        ids = sorted({i for p in yes for i in p["ids"]})
        out.append({"ref_id": r["test_id"],
                    "covered_by": ids if covered else [],
                    "reasons": [p["reason"] for p in picks if p["reason"]],
                    "votes": [bool(p["ids"]) for p in picks]})
    return out, ballots


def score(reference: list[dict], generated: list[dict], matches: list[dict]) -> dict:
    """Coverage, plus suite size so coverage can be read against review burden.

    No size-matched (first-N) variant: truncating a suite to N measures how the suite is
    ordered, not how much it covers.
    """
    ids = [g["test_id"] for g in generated]
    covered = [m for m in matches if m["covered_by"]]
    used = {i for m in covered for i in m["covered_by"]}
    # How often the judge's ballots disagreed on an item — reported so matcher
    # reliability is visible in the data rather than assumed.
    split = sum(1 for m in matches if len(set(m.get("votes", []))) > 1)
    return {
        "n_ref": len(reference),
        "n_gen": len(generated),
        "covered": len(covered),
        "coverage": round(100 * len(covered) / len(reference), 1),
        # candidates that contribute to no reference item: extra tests a human reviews
        "unmatched_gen": len(set(ids) - used),
        "split_votes": split,
        "matches": matches,
    }


def suite_json(tcs: list[dict]) -> str:
    return json.dumps(tcs, indent=1)
