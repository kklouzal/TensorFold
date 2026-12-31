"""Gemma 4 SM70 reply-start boundaries and reply ends (families/gemma4/sm70/prefix.py ``turn_marks``,
``_keep_header``, ``keep_reply``) against the recording fake engine of ``test_gemma4_sm70_prefix``: which points a
prompt and its reply keep, where the next request resumes, the ledger, eviction and the host tier. The last test
renders an agent session with the deployed template and the checkpoint's tokenizer (skipped without it). No GPU."""

import os
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import pytest

from providerone.families.gemma4.sm70 import ops
from providerone.families.gemma4.sm70.engine import Decoder
from providerone.families.gemma4.sm70.prefix import state_at, turn_marks
from tests.test_gemma4_sm70_prefix import LOGITS, SNAP, FakeEngine, Owner, fill, ledger

CH, CLOSE, TURN, EOS, TOOL = 100, 101, 106, 1, 50     # <|channel>, <channel|>, <turn|>, <eos>, <|tool_response>
THOUGHT = (200, 201)                                   # "thought", "\n"


class Tokenizer:
    """The control tokens ``turn_marks`` reads; ``thought\\n`` encodes as two ids."""

    ids: ClassVar[dict] = {"<|channel>": CH, "<channel|>": CLOSE, "<turn|>": TURN, "<eos>": EOS}

    def token_to_id(self, text):
        return self.ids.get(text)

    def encode(self, text, add_special_tokens=False):
        assert text == "thought\n" and not add_special_tokens
        return SimpleNamespace(ids=list(THOUGHT))


HEADER, REPLY = turn_marks(Tokenizer())
OPEN = [CH, *THOUGHT]                                  # thinking on: the channel opened
EMPTY = [CH, *THOUGHT, CLOSE]                          # thinking off: the empty channel


def stream(prompt, out=(), *, drafts=True, done=True, publish=True):
    return SimpleNamespace(prompt=list(prompt), count=64, draft=True, st=None, slot=None, cached=0, pos=0, head=None,
                           stops=[], vision=None, out=list(out), drafts=drafts, done=done, error=None,
                           publish=publish)


def owner(budget=10**9, host=0, **kwargs):
    e = FakeEngine(budget=budget, **kwargs)
    o = Owner(e, host=host)
    o.rerendered, o.reply_rerendered = HEADER, REPLY
    return e, o


def turn(o, s, capacity=8192):
    """Admit (``prepare_prompt``: hash, points and header off the scheduler thread), prefill, then retain the finished
    request as the scheduler does (``Decoder.finish`` + ``retain_finished``)."""
    o.prepare_prompt(s)
    o.place(s, capacity, True, publish=s.publish)
    fill(o, s)
    Decoder.finish(o, [s])
    Decoder.retain_finished(o, [s])
    return s


def kept(o):
    return sorted((len(k[0]), state_at(k[2]), bool(k[2].get("exact"))) for k in o.kept)


def test_turn_marks_find_the_thought_opener_and_judge_replies():
    assert HEADER([5] * 10 + OPEN) == 10 and HEADER([5] * 10 + EMPTY) == 10
    assert HEADER([5] * 10) is None and HEADER(OPEN) is None and HEADER([5, CH, 200]) is None
    assert REPLY([7, 8, 9, TOOL])                       # a tool-call step without thinking: rendered back
    assert not REPLY([7, 8, TURN]) and not REPLY([7, 8, EOS])       # its turn closed
    assert not REPLY([7, CLOSE, 8, TOOL]) and not REPLY([CH, 7, CLOSE, 8, TOOL])    # reasoning: never verbatim
    verbatim = turn_marks(Tokenizer(), reasoning_verbatim=True)[1]    # a T5 template renders reasoning back
    assert verbatim([7, CLOSE, 8, TOOL]) and verbatim([CH, 7, CLOSE, 8, TOOL]) and not verbatim([7, CLOSE, 8, TURN])
    assert turn_marks(SimpleNamespace(token_to_id=lambda text: None)) == (None, None)


def test_the_reply_start_boundary_is_kept_after_the_last_chunk_and_resumed_by_the_next_turn():
    e, o = owner()
    turn(o, stream([5] * 2500 + OPEN, [7] * 40 + [CLOSE, 8, 9, TURN]))
    # aligned stop 2048, the header at 2500 (a snapshot at its length), the exact end (state at 2503); no reply end
    assert kept(o) == [(2048, 2048, False), (2500, 2500, False), (2502, 2503, True)]
    assert any(op[0] == ops.OP_SNAP and op[2] == 2500 for op in e.ops)
    assert o.held == ledger(o)
    # The next turn renders the reply without its reasoning: it shares the prompt up to the header, not its end.
    b = stream([5] * 2500 + [9, 8] * 30 + [TURN, 3] + [4] * 600 + OPEN)
    o.prepare_prompt(b)
    o.place(b, 8192, True)
    assert b.cached == 2500 and b.head is None and o.prefix_counters["fork_tokens"] == 2500    # (the chain is longer)
    assert b.stops == [3072]                             # chunks realign: 2500..3072, then the boundary's chunk
    fill(o, b)
    assert (3072, 3072, False) in kept(o)
    assert o.held == ledger(o)


def test_an_exact_repeat_keeps_one_copy_of_each_point_and_no_header_below_its_resume():
    e, o = owner()
    turn(o, stream([5] * 1500 + EMPTY, [7, 8, TOOL]))
    # an exact repeat (the chain's reply end lies past its end: a fork into a free slot) computes no prompt row
    b = turn(o, stream([5] * 1500 + EMPTY, [7, 8, TOOL]))
    assert b.cached == 1504 and b.head is LOGITS and o.prefix_counters["fork_hits"] == 1
    assert sum(op[0] == ops.OP_SNAP and op[2] == 1500 for op in e.ops) == 1    # the header: below its resume
    assert sorted(length for length, _at, _exact in kept(o)) == [1024, 1500, 1503, 1506]    # one each
    assert o.held == ledger(o)


def test_a_tool_step_keeps_its_reply_end_and_the_next_step_resumes_past_it():
    e, o = owner()
    prompt, reply = [5] * 1500 + EMPTY, [7] * 30 + [TOOL]
    turn(o, stream(prompt, reply))
    n = len(prompt) + len(reply)
    assert (n - 1, n - 1, False) in kept(o)               # prompt + reply less its unfed last token
    assert any(op[0] == ops.OP_SNAP and op[2] == n - 1 for op in e.ops)
    assert o.held == ledger(o)
    step = prompt + reply + [51, 6, 6, 6] + EMPTY          # the results, then the next generation prompt
    b = stream(step, [7, 7, TOOL])
    o.prepare_prompt(b)
    o.place(b, 8192, True)
    assert b.cached == n - 1 and o.prefix_counters["resume_hits"] == 1 and o.prefix_counters["resume_tokens"] == n - 1
    fill(o, b)
    Decoder.finish(o, [b])
    Decoder.retain_finished(o, [b])
    assert (len(step) + 2, len(step) + 2, False) in kept(o)
    assert o.held == ledger(o)


@pytest.mark.parametrize("case", ["closed", "reasoning", "one token", "failed", "no reuse", "continuation",
                                  "no drafter context"])
def test_replies_that_no_request_renders_back_keep_no_end(case):
    e, o = owner()
    reply = {"closed": [7, 8, TURN], "reasoning": [7, CLOSE, 8, TOOL], "one token": [TOOL]}.get(case, [7, 8, TOOL])
    s = stream([5] * 1500 + EMPTY, reply, drafts=case != "no drafter context", publish=case != "continuation")
    if case == "no drafter context":
        e.head = object()                                # a drafter whose context this stream did not feed
    if case == "failed":
        s.error = RuntimeError("failed")
    o.prepare_prompt(s)
    o.place(s, 8192, case != "no reuse", publish=s.publish)
    fill(o, s)
    Decoder.finish(o, [s])
    Decoder.retain_finished(o, [s])
    assert all(length < 1504 for length, _at, _exact in kept(o))
    assert o.held == ledger(o)


def test_a_yielded_stream_keeps_its_reply_end_for_its_continuation():
    """``Scheduler._yield``: the stream gives up its lane mid-reply (not done; whatever its last token) and its
    continuation (prompt + reply so far, ``publish`` False) resumes at the reply end."""
    _e, o = owner()
    prompt, sent = [5] * 1500 + OPEN, [7] * 20 + [CLOSE, 8]       # mid-reply, after its reasoning
    turn(o, stream(prompt, sent, done=False))
    n = len(prompt) + len(sent)
    assert (n - 1, n - 1, False) in kept(o)
    c = stream(prompt + sent, publish=False)
    o.place(c, 8192, True, publish=False)
    assert c.cached == n - 1


def test_reply_and_header_points_are_evicted_spilled_and_restored_with_their_chain(monkeypatch):
    from providerone.families.gemma4.sm70 import prefix_host
    monkeypatch.setattr(prefix_host, "_to_slab", lambda slab, offset, tensor: tensor)
    # Room for one 2,048-row conversation and a few snapshots: the next one evicts (spills) the first chain.
    e, o = owner(budget=2048 * 10 + 6 * SNAP, host=64 << 20)
    prompt, reply = [5] * 1500 + EMPTY, [7] * 30 + [TOOL]
    turn(o, stream(prompt, reply), capacity=2048)
    assert len(o.snap_ids) == 4 and o.held == ledger(o)   # stop 1024, header, exact end, reply end
    turn(o, stream([9] * 1600 + EMPTY, [6, 6, TOOL]), capacity=2048)
    assert o.held == ledger(o) <= e.budget and len(e.snaps) == len(o.snap_ids)
    (entry,) = o.host_tier.entries
    n = len(prompt) + len(reply)
    assert sorted(len(ids) for ids, _m in entry["points"]) == [1024, 1500, 1503, n - 1]
    step = prompt + reply + [51, 6, 6] + EMPTY
    c = stream(step)
    o.prepare_prompt(c)
    o.place(c, 2048, True)                                # the reply end, restored from host
    assert c.cached == n - 1 and o.prefix_counters["host_hits"] == 1
    assert o.held == ledger(o) <= e.budget


def test_streams_retained_together_never_evict_each_others_unretired_slots():
    """Two streams finish in one round (``retain_finished`` gets both): the first reply end's snapshot needs room,
    and the only idle-looking chain is the second stream's, whose slot is not retired yet. It must not be evicted
    (released and freed while that stream still owns it, then given a reply end): every kept point's slot stays out
    of the free list and the ledger holds."""
    _e, o = owner(budget=2 * 2048 * 10 + 6 * SNAP, streams=2)
    a, b = stream([5] * 1500 + EMPTY, [7] * 30 + [TOOL]), stream([9] * 1600 + EMPTY, [6] * 30 + [TOOL])
    for s in (a, b):
        o.prepare_prompt(s)
        o.place(s, 2048, True)
        fill(o, s)
        o.streams[id(s)] = s
        s.sid = id(s)
    Decoder.finish(o, [a, b])
    Decoder.retain_finished(o, [a, b])
    assert not any(k[1] is st for k in o.kept for st in o.free)
    assert all(st.capacity for st in {id(k[1]): k[1] for k in o.kept}.values())
    assert o.held == ledger(o) <= o.e.budget


def test_a_header_beyond_the_rings_slack_is_not_kept():
    """The rings hold ``prompt_rows`` rows past the window: a header farther than that from the prompt end has no
    snapshot after the last chunk (never for Gemma's three- and four-token openers; the bound is checked)."""
    _e, o = owner()
    o.rerendered = lambda ids: len(ids) - 1500
    s = stream([5] * 3000)
    o.prepare_prompt(s)
    o.place(s, 8192, True)
    fill(o, s)
    assert 1500 not in [length for length, _at, _exact in kept(o)]


# ----------------------------------------------------------------------------------- the deployed template, end to end
MODEL = Path(os.environ.get("GEMMA4_MODEL_DIR", "/models/hf/hub/models--AEON-7--Gemma-4-26B-A4B-it-Uncensored-NVFP4/"
                                                "snapshots/90c8601b1a439497bc15d8fba9e52990b45ea0cb"))
TEMPLATES = Path(__file__).resolve().parents[1] / "deploy" / "gb10"
WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}


@pytest.mark.skipif(not (MODEL / "tokenizer.json").exists(), reason="Gemma 4 26B-A4B tokenizer not available")
@pytest.mark.parametrize("name", ["gemma4-chat-template-harness-20261119-t4.jinja",
                                  "gemma4-chat-template-harness-20261208-t4.jinja",
                                  "gemma4-chat-template-providerone-20261218.jinja"])
@pytest.mark.parametrize("echo", [False, True], ids=["reasoning-dropped", "reasoning-returned"])
@pytest.mark.parametrize("thinking", [False, True], ids=["thinking-off", "thinking-on"])
def test_an_agent_session_on_the_deployed_template_resumes_at_the_kept_points(thinking, echo, name):
    """Two tool steps and a new user turn, rendered by the server's template path (harness -t4, its -20261208 T5 variant
    and -providerone-20261218) and encoded by the checkpoint's tokenizer; replies are the tokens of what the model would
    write (thinking on: its reasoning, without and then with a final newline, closed by ``<channel|>``), split as the
    server splits them. Each next request resumes where the template lets it: thinking off, past the previous step's
    reply (T2 renders the empty channel back); thinking on, at the previous step's reply-start boundary when the client
    drops the reasoning, and when it returns it at its exact end with the -20261119 template (it renders ``reasoning +
    '\\n<channel|>'``, which the generated tokens never equal) or past its reply with T5 (as generated). A new user turn
    closes the agent turn: its messages are rendered without the empty channels (thinking off) and without returned
    reasoning, so it resumes at the first step's reply-start boundary; with thinking on and no reasoning returned they
    render as before, so it resumes at the last step's. -providerone-20261218 renders the empty channels in every turn
    (T8): with thinking off the new turn resumes at the last prompt's exact end."""
    from providerone.cuda.chat_template import prepare_chat_template
    from providerone.families.gemma4.sm70.prefix import renders_reasoning_verbatim
    from providerone.server.gemma_values import split_gemma_thinking
    from providerone.token_metadata import load_tokenizer

    tok = load_tokenizer(MODEL)
    template = prepare_chat_template(MODEL, template_file=TEMPLATES / name)
    verbatim = renders_reasoning_verbatim(template)
    assert verbatim == ("20261119" not in name)
    _e, o = owner()
    o.rerendered, o.reply_rerendered = turn_marks(tok, reasoning_verbatim=verbatim)
    messages = [{"role": "system", "content": "You are terse. " * 200},
                {"role": "user", "content": "Weather in Paris, then Rome?"}]
    previous = None
    for step, city in enumerate(("Paris", "Rome", None)):
        prompt = template.encode(tok, template.render(messages, tools=[WEATHER], enable_thinking=thinking))
        s = stream(prompt)
        o.prepare_prompt(s)
        o.place(s, 8192, True)
        if previous is not None:
            p, reply, header = previous
            if not thinking or echo and verbatim:
                want = len(p) + len(reply) - 1            # past the previous step's reply
            elif echo:
                want = len(p)                             # its exact end (the reasoning re-rendered differs)
            else:
                want = header
            assert s.cached == want, (step, s.cached, want)
        thought = f"The user asks about {city}.{'' if step == 0 else chr(10)}<channel|>" if thinking else ""
        text = (f'<|tool_call>call:get_weather{{city:<|"|>{city}<|"|>}}<tool_call|><|tool_response>' if city
                else "Sunny in both.<turn|>")
        s.out = tok.encode(thought + text, add_special_tokens=False).ids
        fill(o, s)
        Decoder.finish(o, [s])
        Decoder.retain_finished(o, [s])
        header = o.rerendered(prompt)
        assert header is not None and header < len(prompt)
        if step == 0:
            first_header = header
        assert any(len(k[0]) == header for k in o.kept)
        assert any(len(k[0]) == len(prompt) + len(s.out) - 1 for k in o.kept) == (
            city is not None and (not thinking or verbatim))
        previous = (prompt, s.out, header)
        reasoning, _answer = split_gemma_thinking(tok.decode(s.out, skip_special_tokens=False), finished=True,
                                                  opened=thinking, expect_thinking=thinking, allow_tool_calls=True)
        message = {"role": "assistant", "content": "" if city else "Sunny in both."}
        if echo and reasoning:
            message["reasoning_content"] = reasoning
        if city is not None:
            message["tool_calls"] = [{"id": f"c{step}", "type": "function",
                                      "function": {"name": "get_weather", "arguments": {"city": city}}}]
            messages = messages + [message, {"role": "tool", "tool_call_id": f"c{step}", "content": "sunny"}]
        else:
            messages = messages + [message, {"role": "user", "content": "Thanks. Tomorrow?"}]
    final = stream(template.encode(tok, template.render(messages, tools=[WEATHER], enable_thinking=thinking)))
    o.prepare_prompt(final)
    o.place(final, 8192, True)
    if not thinking and "providerone" in name:
        assert final.cached == len(prompt)
    else:
        assert final.cached == (header if thinking and not echo else first_header)
    assert o.held == ledger(o)
