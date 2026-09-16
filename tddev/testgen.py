"""Acceptance-test generation (Stage 1).

Generation is two steps. `draft()` writes acceptance tests as natural language —
one sentence of what the tester does, one of what they should observe — which is the
form a human reviews and the same form the benchmark's own criteria take. `expand()`
then turns each into the step-wise structure the browser agent executes.

Coverage is measured on the DRAFTS, not the expansion: it is the requirement-derivation
step being evaluated, and comparing like-formatted text against like keeps the judgement
about content rather than about shape.

convert()   — WebGen-Bench ui_instruct entries -> structured test cases (the fixed
              evaluation suite for RQ2-4).
draft()     — requirement -> natural-language acceptance tests.
expand()    — natural-language acceptance tests -> structured, executable test cases.
single()    — draft() then expand(); the generation mode used end to end.
"""
from __future__ import annotations


from .llm import LLMClient, extract_json

# Enumeration guidance for draft() only — expand() must preserve the drafts, not
# re-enumerate. Each clause exists because generation was losing a class of requirement:
# anything the requirement asks for that is not a "feature", or budget spent re-walking
# one behaviour with different data.
_COVERAGE_NOTE = """Enumerate this application's distinct behaviours and write one
acceptance test for each. Include navigation between major sections, any visual
properties the requirement specifies, read-only browsing states, and behaviours it
implies but does not state. Prefer breadth over repeating one behaviour with
different data."""

_SCHEMA_NOTE = """Each test case is a JSON object:
{"test_id": "TC-01", "feature": "<short name>", "steps": ["<concrete browser action>", ...],
 "expected": "<one observable outcome in the rendered page>"}
Use these fixed values where inputs are needed: email testuser@example.com, password Test@1234,
name "Test User", generic text "Test Item". Return ONLY a JSON array of test cases."""


def convert(llm: LLMClient, instruction: str, ui_instruct: list[dict]) -> list[dict]:
    items = "\n".join(f"- task: {u.get('task')}\n  expected: {u.get('expected_result')}"
                      for u in ui_instruct)
    reply = llm.chat([{"role": "user", "content":
                       f"Application requirement:\n{instruction}\n\nConvert each of these user-facing "
                       f"tasks into one structured test case (same order, ids TC-01..):\n{items}\n\n"
                       + _SCHEMA_NOTE}])
    return _validate(extract_json(reply.text))


def draft(llm: LLMClient, instruction: str) -> list[dict]:
    """Step 1 — acceptance tests in natural language, the form a reviewer reads."""
    reply = llm.chat([{"role": "user", "content":
                       f"Application requirement:\n{instruction}\n\n"
                       + _COVERAGE_NOTE + "\n\n"
                       'Return ONLY a JSON array of {"task": "<what the tester does>", '
                       '"expected_result": "<what the tester should observe>"}.'}])
    out = [t for t in extract_json(reply.text)
           if isinstance(t, dict) and t.get("task") and t.get("expected_result")]
    if not out:
        raise ValueError("draft generation returned no usable test cases")
    return out


def expand(llm: LLMClient, instruction: str, drafts: list[dict]) -> list[dict]:
    """Step 2 — the same tests, restructured for the browser agent to execute."""
    items = "\n".join(f"- task: {d['task']}\n  expected: {d['expected_result']}" for d in drafts)
    reply = llm.chat([{"role": "user", "content":
                       f"Application requirement:\n{instruction}\n\nExpand each acceptance test "
                       f"into one structured test case, same order, ids TC-01..:\n{items}\n\n"
                       "Do not add, drop, merge, or reorder tests.\n\n" + _SCHEMA_NOTE}])
    return _validate(extract_json(reply.text))


def single(llm: LLMClient, instruction: str) -> list[dict]:
    """Generation end to end: natural-language drafts, then structured expansion."""
    return expand(llm, instruction, draft(llm, instruction))


def _validate(tcs) -> list[dict]:
    if not isinstance(tcs, list) or not tcs:
        raise ValueError("test generation returned no test cases")
    out = []
    for i, tc in enumerate(tcs):
        if not all(k in tc for k in ("feature", "steps", "expected")):
            raise ValueError(f"test case missing fields: {tc}")
        tc["test_id"] = f"TC-{i + 1:02d}"
        out.append(tc)
    return out
