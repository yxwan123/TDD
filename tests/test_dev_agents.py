

def test_trim_history_protects_newest_read_per_file():
    from tddev.dev_agents import _trim_history
    big = "X" * 5000
    msgs = [{"role": "user", "content": "go"}]
    # two reads of a.js (older must trim, newest must survive) + one of b.js
    # reads are paginated: same path at a different offset is a DIFFERENT page
    for key, n in (("a.js@0", 0), ("b.js@0", 1), ("a.js@0", 2), ("a.js@8000", 3)):
        msgs.append({"role": "tool_result", "tool_call_id": str(n),
                     "content": big, "file": key})
    msgs.append({"role": "tool_result", "tool_call_id": "x", "content": big})  # non-read
    msgs += [{"role": "user", "content": "pad"} for _ in range(8)]  # push all past the -8 window
    _trim_history(msgs)
    by_id = {m.get("tool_call_id"): m for m in msgs if m["role"] == "tool_result"}
    assert len(by_id["0"]["content"]) < 500, "superseded read of a.js@0 should trim"
    assert len(by_id["2"]["content"]) == 5000, "newest read of a.js@0 must be protected"
    assert len(by_id["1"]["content"]) == 5000, "only read of b.js@0 must be protected"
    assert len(by_id["3"]["content"]) == 5000, "a.js@8000 is a distinct page: protected"
    assert len(by_id["x"]["content"]) < 500, "non-read results still trim"


def test_budget_note_states_budget_without_directing():
    from tddev.dev_agents import _budget
    assert "iteration 1 of 30, 30 left" in _budget(0, 30)
    assert "iteration 28 of 30, 3 left" in _budget(27, 30)
    # states the budget only; spending it is the agent's decision
    assert "NOW" not in _budget(27, 30) and "Stop" not in _budget(27, 30)


def test_bash_denylist_blocks_multiline_backgrounded_server():
    """Agents send multi-line scripts; the deny regex must match per line."""
    from tddev.dev_agents import _BASH_DENY
    assert _BASH_DENY.search("node server.js &\nsleep 1\ncurl -s http://localhost:3000/")
    assert _BASH_DENY.search("PORT=3001 node server.js &\nsleep 2\ncurl -s http://localhost")
    assert _BASH_DENY.search("node server.js &")
    assert _BASH_DENY.search("pkill -f node")
    # legitimate work must still pass
    assert not _BASH_DENY.search("npm install 2>&1 | tail -5")
    assert not _BASH_DENY.search("sed -i 's/a/b/' public/index.html")
    assert not _BASH_DENY.search("node --version")
