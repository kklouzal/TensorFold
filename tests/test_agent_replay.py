"""Agent-session replay scoring contracts on synthetic results; no server is needed."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"


@pytest.fixture(scope="module")
def ar():
    spec = importlib.util.spec_from_file_location("agent_replay_under_test", TOOLS / "agent_replay.py")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(TOOLS))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    return module


def result(turns, errors=(), **args):
    def turn(session, index, decode_s, tokens=101):
        return {"session": session, "turn": index, "ttft_s": 0.5, "end_s": 0.5 + decode_s, "decode_s": decode_s,
                "decode_tps": (tokens - 1) / decode_s if decode_s else None, "completion_tokens": tokens,
                "server": None}
    return {"label": "x", "total_s": 10.0, "errors": list(errors), "turns": [turn(*t) for t in turns],
            "args": {"sessions": 1, "turns": 3, "context_chars": 1000, "max_tokens": 100, "stagger_s": 0.0,
                     "mode": "greedy", **args}}


def test_a_turn_without_a_decode_interval_adds_no_tokens(ar):
    summary = ar.summarize(result([(0, 0, 1.0), (0, 1, 1.0), (0, 2, 0.0, 9)]))
    assert summary["warm_decode_tps"] == 100.0 and summary["untimed_warm_turns"] == 1


def test_compare_refuses_errored_or_different_turn_sets(ar, tmp_path, capsys):
    complete = result([(0, 0, 1.0), (0, 1, 1.0), (0, 2, 1.0)])
    # The errored session stopped after turn 1: fewer, shorter turns would otherwise look faster.
    errored = result([(0, 0, 1.0), (0, 1, 0.5)], [{"session": 0, "turn": 2, "error": "boom"}])
    paths = []
    sampled = result([(0, 0, 1.0), (0, 1, 1.0), (0, 2, 1.0)], mode="sampled")
    for name, data in (("ref", complete), ("cand", errored), ("other", sampled)):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(data))
        paths.append(str(path))
    assert ar.main(["compare", paths[0], paths[1]]) == 2
    message = capsys.readouterr().err
    assert "candidate has 1 error(s)" in message and "1 only in the reference" in message
    assert ar.main(["compare", paths[0], paths[2]]) == 2
    assert "--mode differs" in capsys.readouterr().err
    assert ar.main(["compare", paths[0], paths[0]]) == 0
