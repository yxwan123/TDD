"""What distinguishes the four OpenCode conditions — and nothing else.

OpenCode is an autonomous agent, so a condition cannot be an externally driven loop the
way it is for APIDevAgent. It is enforced where enforcement is possible — which tools
exist, and what a test run reveals — and merely suggested where it is not: when to test
and when to stop. Deviation from the suggested pacing is a measured outcome, not a
failure, so results are read by assigned condition (intent-to-treat).

Everything shared across conditions lives in `dev_agents` (`_NO_SELF_DEPLOY`, `_CONTRACT`,
the bash denylist). Keeping only the differences here makes prompt parity checkable by
reading one file.
"""
from __future__ import annotations

WHOLE = """Build the complete application first, then verify it: write all the files,
then start_app and run_tests, repair what fails, and repeat. You have at most 5 test
runs; every tool response tells you how many remain."""

INCREMENTAL = """Build the application one feature at a time. Implement the current
feature, then start_app and run_tests. run_tests reports the feature you are on plus the
features already accepted, so a regression in earlier work surfaces immediately. A
feature is accepted once its test reaches partial or pass; move on once it is accepted."""

AGENTIC = """Build the application, using start_app and run_tests whenever you consider
it useful."""

NONE = """Write the files and stop."""

# condition -> (feedback mode for mcp_server, workflow paragraph).
# mode None means NO MCP server is spawned: the Non-TDD baseline's guarantee is that the
# acceptance tester does not exist, which is stronger than any permission rule.
CONDITIONS = {
    "A": ("whole", WHOLE),
    "B": ("incremental", INCREMENTAL),
    "C": ("agentic", AGENTIC),
    "D": (None, NONE),
}


def mode(cond: str) -> str | None:
    return CONDITIONS[cond][0]


def workflow(cond: str) -> str:
    return CONDITIONS[cond][1]
