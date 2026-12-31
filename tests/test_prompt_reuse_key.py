"""``PromptReuse.key`` digests messages as ``marshal`` bytes: it tells apart what their JSON told apart."""

import json
import random
import sys

from providerone.cuda import prompt_reuse
from providerone.cuda.prompt_reuse import PromptReuse

TEXTS = ["", "plain words", 'a "quoted" \\ path\n\t', "caf\u00e9 \u20ac", "\U0001f600 wide", "\ud83d", '{"messages": [{}]}', "}, {", "]}",
         "\x00\x1f", "data:image/png;base64,AAAA", "\\u0041"]
VALUES = [0, 1, 1.0, True, False, None, -0.0, 1e400, float("nan"), 12345678901234567890, [], {}, [{}, []]]


def message(rng):
    out = {"role": rng.choice(("user", "assistant", "tool")), "content": rng.choice(TEXTS) * rng.randrange(1, 4)}
    if rng.random() < 0.4:
        out["tool_calls"] = [{"id": "c", "function": {"arguments": json.dumps({"a": rng.choice(TEXTS)})}}]
    if rng.random() < 0.3:
        out[rng.choice(("x", "messages", "content"))] = rng.choice(VALUES)
    items = list(out.items())
    rng.shuffle(items)
    return dict(items)


class _Template:
    def render_state(self):
        return "s"


def _key(messages, **changes):
    options = dict(tools=[], thinking=True, kwargs={}, add_generation_prompt=True, max_render_bytes=None)
    return PromptReuse.key(_Template(), messages=messages, **{**options, **changes})[0]


def test_equal_messages_have_equal_keys_and_others_do_not():
    word = "".join(["ro", "le"])
    assert _key([{sys.intern("role"): "user", "a": "x"}]) == _key([{word: "user", "a": "".join(["x"])}])
    shared = {"b": 1}
    assert _key([{"a": shared, "c": shared}]) == _key([{"a": {"b": 1}, "c": {"b": 1}}])
    values = [1, 1.0, True, "1", None, [], {}, 0.0, -0.0, {"a": 1, "b": 2}, {"b": 2, "a": 1}, [1, [2]], [[1], 2], "é", "e\u0301"]
    keys = [_key([{"role": "user", "content": v}]).digest for v in values]
    assert len(set(keys)) == len(values)
    assert _key([{"a": 1}, {"b": 2}]).digest != _key([{"a": 1, "b": 2}]).digest
    assert _key([{"content": "\ud83d"}]) is None and _key([{"content": "\ud83d\ude00"}]) is None     # never encoded
    assert _key([{"content": "\ud55c\ud0a0" * 300}]) is not None                                      # Hangul, not surrogates
    assert _key([{"content": object()}]) is None


def test_a_keys_size_is_never_less_than_the_arguments_json(monkeypatch):
    rng = random.Random(3)
    for limit in (prompt_reuse.BOUNDED, 0):                      # by the bound, and counted
        monkeypatch.setattr(prompt_reuse, "BOUNDED", limit)
        for _ in range(200):
            messages = [message(rng) for _ in range(rng.randrange(1, 5))]
            messages.append({"n": rng.choice((True, 10 ** 40, -1.2345678901234567e-300, "\x01" * 50, [None] * 40))})
            key = _key(messages)
            if key is not None:
                size = sum(len(json.dumps(m, ensure_ascii=False, separators=(",", ":")).encode()) for m in messages)
                assert key.size >= size and (limit or key.size < size + 200)


def test_a_message_that_is_no_plain_json_value_is_digested_as_json():
    class Text(str):                                         # (a subclass: marshal takes none)
        pass

    one, two = (_key([{"role": "user", "content": Text(t)}, {"role": "assistant", "content": "b"}]) for t in "ac")
    assert one.digest != two.digest and one.marks[0][1] != two.marks[0][1]
    assert one == _key([{"role": "user", "content": Text("a")}, {"role": "assistant", "content": "b"}])
