"""DeepSeek-V4.1 replay of earlier reasoning: accepted field names and recall of reasoning a client dropped."""

import json
import os
from pathlib import Path

import pytest

from providerone.families.deepseek_v4.serving_v41 import ReasoningMemory

MODEL = Path(os.environ.get("PROVIDERONE_DS41_MODEL", ""))
TOOLS = [{"type": "function", "function": {"name": "run_shell", "parameters": {
    "type": "object", "properties": {"command": {"type": "string"}}}}}]
THOUGHT = "I should list the files first to see the layout."
CALL = {"id": "call_1", "type": "function", "function": {"name": "run_shell", "arguments": "{\"command\": \"ls\"}"}}


def history(system="You are an agent.", user="What does this project do?"):
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def turn(**fields):
    return {"role": "assistant", "content": "", "tool_calls": [dict(CALL)], **fields}


def follow(messages, assistant):
    return [*messages, assistant, {"role": "tool", "tool_call_id": "call_1", "content": "README.md\nsrc\n"}]


@pytest.mark.parametrize("field", ["reasoning_content", "reasoning", "thinking"])
def test_accepted_reasoning_fields(field):
    out, _ = ReasoningMemory().restore(follow(history(), turn(**{field: THOUGHT})))
    assert out[2]["reasoning_content"] == THOUGHT


def test_dropped_reasoning_is_recalled_for_the_same_conversation_only():
    memory = ReasoningMemory()
    memory.remember(ReasoningMemory.conversation(history()), {"role": "assistant", "content": None,
                                                              "tool_calls": [CALL]}, THOUGHT)
    # the client drops the reasoning, renumbers the call and re-serializes its arguments
    replay = turn()
    replay["tool_calls"] = [{"id": "x9", "type": "function",
                             "function": {"name": "run_shell", "arguments": json.dumps({"command": "ls"}, indent=2)}}]
    assert memory.restore(follow(history(), replay))[0][2]["reasoning_content"] == THOUGHT
    # an identical call in another conversation recalls nothing
    other, _ = memory.restore(follow(history(user="Something else entirely."), turn()))
    assert "reasoning_content" not in other[2]
    # a client's own reasoning wins over the remembered one
    own, _ = memory.restore(follow(history(), turn(reasoning_content="mine")))
    assert own[2]["reasoning_content"] == "mine"
    # an empty field counts as dropped
    assert memory.restore(follow(history(), turn(reasoning_content="")))[0][2]["reasoning_content"] == THOUGHT


def test_memory_is_bounded_least_recently_used_first():
    memory = ReasoningMemory(entries=2, characters=1 << 20)
    for i in range(3):
        memory.remember(ReasoningMemory.conversation(history(user=f"q{i}")),
                        {"role": "assistant", "content": "a", "tool_calls": None}, f"t{i}")
    recall = lambda i: memory.restore([*history(user=f"q{i}"), {"role": "assistant", "content": "a"}])[0][2]
    assert "reasoning_content" not in recall(0)
    assert recall(1)["reasoning_content"] == "t1" and recall(2)["reasoning_content"] == "t2"
    small = ReasoningMemory(entries=10, characters=5)
    small.remember(ReasoningMemory.conversation(history()), {"role": "assistant", "content": "a"}, "toolong")
    assert "reasoning_content" not in small.restore([*history(), {"role": "assistant", "content": "a"}])[0][2]


def test_restore_digest_is_the_conversation_chain():
    """The digest ``restore`` hands back (what a render carries to ``remember_reply``) is the hash chain over
    every message's canonical identity, as the key was always derived."""
    import hashlib

    from providerone.families.deepseek_v4.serving_v41 import _canonical

    messages = follow(history(), turn(reasoning_content=THOUGHT))
    expected = b""
    for message in messages:
        expected = hashlib.sha256(expected + _canonical(message)).digest()
    assert ReasoningMemory().restore(messages)[1] == expected == ReasoningMemory.conversation(messages)
    assert ReasoningMemory().restore([])[1] == b"" == ReasoningMemory.conversation([])


@pytest.mark.skipif(not (MODEL / "tokenizer.json").exists(),
                    reason="set PROVIDERONE_DS41_MODEL to the served DeepSeek-V4.1 model directory")
def test_template_renders_aliased_and_recalled_reasoning():
    pytest.importorskip("tokenizers")
    from providerone.families.deepseek_v4.serving_v41 import V41ChatTemplate

    template = V41ChatTemplate(MODEL)
    render = lambda messages: str(template.render(messages, tools=TOOLS, enable_thinking=True))
    full = render(follow(history(), turn(reasoning_content=THOUGHT)))
    assert THOUGHT in full
    assert render(follow(history(), turn(reasoning=THOUGHT))) == full
    assert render(follow(history(), turn(thinking=THOUGHT))) == full
    assert THOUGHT not in render(follow(history(), turn()))
    template.remember_reply(history(), "", [CALL], THOUGHT)
    assert render(follow(history(), turn())) == full
    # the digest a render hands out keys the reply as rehashing the messages would
    carried = []
    template.render(history(user="Another task."), tools=TOOLS, enable_thinking=True, conversation=carried.append)
    assert carried == [ReasoningMemory.conversation(history(user="Another task."))]
    template.remember_reply(None, "", [CALL], "carried thought", conversation=carried[0])
    assert "carried thought" in render(follow(history(user="Another task."), turn()))
