"""A body that sends a kept chat again parses to the same value, is digested to the same key and makes the same prompt."""
import copy
import json
import random

import pytest

from providerone.cuda.prompt_reuse import PromptReuse
from providerone.server.long_chats import HELD, MOST, LongChats
from providerone.server.request_body import loads
from tests.test_deepseek_v41_serving import TOOLS, app_for, model_dir  # noqa: F401

TEXTS = ("", "x", 'a "quoted" line\n', "é日本語🙂", "}, {", '"messages": [', "\\", "\u2028", "[[[{{{", "0", 'url("data:x")')


def message(rng):
    role = rng.choice(("user", "assistant", "tool", "system"))
    out = {"role": role, "content": rng.choice(TEXTS) * rng.randrange(1, 4)}
    if role == "assistant" and rng.random() < .5:
        out["tool_calls"] = [{"id": "c1", "function": {"name": "f", "arguments": rng.choice(TEXTS)}}]
    if rng.random() < .1:
        out["content"] = [{"type": "text", "text": rng.choice(TEXTS)}]
    if rng.random() < .05:
        out["task"] = "action"
    return out


def body_of(rng, messages, **dumps):
    """The messages in a request, its other fields on either side of them."""
    fields = {"model": "m", "stream": rng.random() < .5, "tools": [{"name": "f", "messages": [1]}], "max_tokens": rng.randrange(99)}
    names = rng.sample(sorted(fields), rng.randrange(len(fields) + 1))
    cut = rng.randrange(len(names) + 1)
    ordered = {**{n: fields[n] for n in names[:cut]}, "messages": messages, **{n: fields[n] for n in names[cut:]}}
    return json.dumps(ordered, **dumps).encode()


def key(messages, chats=None, **changes):
    class Template:
        def render_state(self):
            return "s"

    options = dict(tools=[], thinking=True, kwargs={}, add_generation_prompt=True, max_render_bytes=None)
    return PromptReuse.key(Template(), messages=messages, chats=chats, **{**options, **changes})[0]


@pytest.mark.parametrize("dumps", [{}, {"ensure_ascii": False, "separators": (",", ":")}, {"indent": 1}])
def test_growing_and_branching_chats_read_as_whole_bodies_do(dumps):
    rng = random.Random(5)
    chats, reused = LongChats(3, least=0), 0
    conversations = [[message(rng)] for _ in range(4)]
    for _ in range(600):
        chat = rng.choice(conversations)
        if rng.random() < .1 and len(chat) > 1:
            del chat[rng.randrange(1, len(chat)):]                                   # another turn from there
        if rng.random() < .6:
            chat += [message(rng) for _ in range(rng.randrange(1, 4))]
        before = {id(m) for kept in chats._chats for m in kept.messages}
        raw = body_of(rng, chat, **dumps)
        got = chats.loads(raw)
        assert got == loads(raw) and list(got) == list(loads(raw))
        reused += sum(id(m) in before for m in got["messages"])
        options = {"thinking": rng.random() < .8, "add_generation_prompt": rng.random() < .8}
        assert key(got["messages"], chats, **options) == key(got["messages"], **options)
        assert len(chats._chats) <= 3
    assert reused > 1000 or dumps.get("indent")             # an indented body is read whole


def test_what_is_not_a_plain_chat_is_read_whole_with_its_own_refusal():
    def attempt(read, raw):
        try:
            return repr(read(raw))
        except (ValueError, RecursionError) as error:
            return type(error), str(error)

    first = b'{"model":"m","messages":[{"role":"user","content":"a"}'
    image = b'{"role":"user","content":[{"type":"image_url","image_url":{"url":"http://x/y.png"}}]}'
    chats = LongChats(least=0)
    for raw in (first + b"]}", first + b',{"role":"assistant"}]}', first + b"]", first + b",]}", first + b"]}x", first + b',{"a":\xff}]}',
                first + b'],"messages":[{"role":"user","content":"other"}]}', first + b'],"messages":3}', first + b',1,"s",null]}',
                *(first + tail + b"]}" for tail in (b".5", b"e5", b'.5,{"role":"user"}', b"5", b'"', b'""', b"[]", b"null")),
                first + b'],"a":NaN}', first + b',{"content":"\\ud83d"}]}', first + b"," + image + b"]}",
                *(first + b"," + b"[" * deep + b"]" * deep + b"]}" for deep in (9998, 9999, 10001)),
                first + b'],"deep":' + b"[" * 10001 + b"]" * 10001 + b"}",
                b'{"messages":[{"role":"user","content":"data:image/png;base64,AA"}]}', b'{"messages":[]}', b'{"messages":"[1]"}', b'{"a":{"messages":[{"b":1}]}}', b'{"a":"\\"messages\\":[1]"}',
                b'{"a":[{"messages":[{"role":"user"}]}],"messages":[{"role":"tool"}]}', b'[{"messages":[{}]}]', b'{"messages":[{}'):
        assert attempt(chats.loads, raw) == attempt(loads, raw)
    for chat in chats._chats:                       # none was kept wrong
        assert list(chat.messages) == json.loads(chat.raw + b"]") and b"image" not in chat.raw


def test_short_and_huge_bodies_and_host_credits_keep_nothing(model_dir):
    chats = LongChats()
    for text in ("a", "a" * MOST):
        raw = json.dumps({"messages": [{"role": "user", "content": text}]}).encode()
        assert chats.loads(raw) == loads(raw)
    assert not chats._chats
    app = app_for(model_dir)
    app._prompt_reuse.chats.least, app.host_payload_pool = 0, object()
    app.chat_body(b'{"messages":[{"role":"user","content":"a"}]}')
    assert not app._prompt_reuse.chats._chats


def test_what_the_kept_chats_hold_is_bounded():
    def body(k, content):
        return json.dumps({"messages": [{"role": "user", "content": str(k)}, {"role": "user", "content": content}]}).encode()

    chats = LongChats(least=0)
    for k in range(6):
        chats.loads(body(k, "a" * (HELD // 5)))
        assert sum(chat.cost for chat in chats._chats) <= HELD
    assert [chat.messages[0]["content"] for chat in chats._chats] == ["2", "3", "4", "5"]       # the oldest went
    small = body(7, [[] for _ in range(HELD // 64)])            # many lists in few bytes: no chat goes for it, and it is not kept
    assert len(small) < MOST and chats.loads(small) == loads(small)
    assert len(chats._chats) == 4
    grown = chats._chats[-1]
    twin = type(grown)(bytes(bytearray(grown.raw)), tuple(map(dict, grown.messages)), grown.cost)
    chats._keep(None, twin)                     # the same body parsed by two requests at once
    assert len(chats._chats) == 4 and chats._chats[-1] is twin


def test_a_count_its_chat_and_the_next_turns_make_the_prompts_of_a_fresh_server(model_dir):
    """And nothing that prepares, runs or remembers a request writes into its messages, which later ones share."""
    app, fresh = (app_for(model_dir, "need it</think>Done.", default_thinking=True) for _ in range(2))
    app._prompt_reuse.chats.least, fresh._prompt_reuse = 0, PromptReuse(0)
    messages = [{"role": "system", "content": "Be brief."}]
    for turn in range(4):
        messages += [{"role": "user", "content": [{"type": "text", "text": f"Weather {turn}?"}] if turn % 2 else f"Weather {turn}?"}]
        body = {"messages": messages, "tools": TOOLS, "max_tokens": 64}
        raw = json.dumps(body).encode()
        counted = app.chat_body(raw)
        ids = app.tokenize(counted)["tokens"]
        sent = app.chat_body(json.dumps({**body, "stream": True}).encode())
        assert all(a is b for a, b in zip(counted["messages"], sent["messages"], strict=True))
        prepared = app.prepare(sent, True)
        whole = fresh.prepare(copy.deepcopy(body), True)
        assert list(prepared.prompt) == list(whole.prompt) == list(ids)
        reply = app.run(sent, True, lambda d: True, prepared=prepared)
        fresh.run(copy.deepcopy(body), True, lambda d: True, prepared=whole)
        assert sent["messages"] == counted["messages"] == messages
        assert [list(m) for m in sent["messages"]] == [list(m) for m in messages]
        messages += [{"role": "assistant", "content": reply["content"],
                      "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}]},
                     {"role": "tool", "tool_call_id": "c1", "content": "Sunny"}]
