"""``GemmaThinkingReader`` and ``GemmaCallHider`` (the CUDA server's streamed Gemma channel split and call hiding)
equal ``split_gemma_thinking`` and ``hide_gemma_calls`` on every round of a reply arriving token by token (no GPU).

Oracle: the whole-text ``split_gemma_thinking`` of each round's visible text. Streams: generated token sequences
over Gemma's channel, call and control markers split at every boundary, quotes, code fences, partial markers and
prose; scripted agent replies (thinking then calls, calls with quoted markers, code in reasoning, thought markup in
answers); each also through the request's stop strings (``StopStrings.visible(extends=True)``, as the server does),
under every prompt state the server passes (opened thought, thinking requested, tools offered), with occasional
caller-proved answer starts.
"""
from __future__ import annotations

import random

import pytest

from providerone.cuda.reply_text import StopStrings
from providerone.server import gemma_values
from providerone.server.gemma_values import (GemmaCallHider, GemmaThinkingReader, hide_gemma_calls,
                                            split_gemma_thinking)

PIECES = ["<|channel>", "thought", "\n", "<channel|>", "<|tool_call>", "call:get_weather{", "city:", '<|"|>',
          "London", "}", "<tool_call|>", "```", "`", "~~~", '"', "<", ">", "|", "<|turn>", "<turn|>", "</think>",
          "<|think|>", "<tool_call>", "</tool_call>", "<|chan", "nel>", "<chan", "nel|>", "<|tool_", "call>", "<tool_",
          "call|>", "{", "[", "]", ":", ",", " ", "  ", "\n\n", "\r\n", "the", " weather", " is", " fine.", "x", "\\",
          '{"name": "f", "arguments": {}}', "<function=f>", "</function>", "<parameter=a>", "</parameter>", "ns:",
          "<ns", ":tool_call>", "</ns:tool_call>", "final", "\t", "é", "日本"]
PROSE = ["The", " user", " wants", " the", " weather", ".", " I", " should", " call", " the", " tool", " first", ",",
         " then", " answer", " briefly", "\n", " Let", " me", " think", " about", " edge", " cases", " here", "."]
STOPS = [(), ("Observation:",), ("<turn|>", "STOP"), ("\n\n\n",)]


def _scripted(rng):
    """An agent-like reply: long prose thinking (with code, quotes and an inline call mention), a close, an answer
    with zero or more native calls whose values quote channel markers."""
    think = []
    for _ in range(rng.randrange(20, 120)):
        think.append(rng.choice(PROSE))
        r = rng.random()
        if r < 0.03:
            think += ["\n```python\n", "def", " f", "(x", "):", "\n", "    return", ' "', "<channel|>", '"', "\n```\n"]
        elif r < 0.05:
            think += [" `", "<|tool_call>", "`", " is", " the", " opener"]
        elif r < 0.06:
            think += ["<|tool_call>", "call:get_weather{", "city:", '<|"|>', "Oslo", '<|"|>', "}", "<tool_call|>"]
    reply = ["<|channel>", "thought", "\n", *think, "<channel|>"] if rng.random() < 0.8 else list(think)
    for _ in range(rng.randrange(0, 3)):
        reply += ["<|tool_call>", "call:get_weather{", "city:", '<|"|>', rng.choice(["London", "<|channel>x",
                  "a<channel|>b"]), '<|"|>', "}", "<tool_call|>"]
    reply += [rng.choice(PROSE) for _ in range(rng.randrange(0, 40))]
    return reply


def _random(rng):
    return [rng.choice(PIECES if rng.random() < 0.5 else PROSE) for _ in range(rng.randrange(1, 160))]


def _rounds(rng, tokens):
    """The reply's text at each round: one to four tokens arrive per round (drafted rounds take several)."""
    text, at, out = "", 0, []
    while at < len(tokens):
        step = rng.randrange(1, 5)
        text += "".join(tokens[at:at + step])
        at += step
        out.append(text)
    return out


def _check(rng, tokens, opened, thinking, tools, stops):
    stop = StopStrings(stops, None)
    reader = GemmaThinkingReader(opened=opened, expect_thinking=thinking, allow_tool_calls=tools)
    hider = GemmaCallHider()
    rounds = _rounds(rng, tokens)
    for index, text in enumerate(rounds):
        finished = index == len(rounds) - 1
        raw = stop.visible(text, partial=not finished, extends=not finished) if stops else text
        answer_start = None
        if tools and not finished and rng.random() < 0.02:
            answer_start = rng.randrange(len(raw) + 1)            # a caller-proved call start (rare in serving)
        want = split_gemma_thinking(raw, finished=finished, opened=opened, expect_thinking=thinking,
                                    allow_tool_calls=tools, answer_start=answer_start)
        got = reader(raw, finished=finished, answer_start=answer_start)
        assert got == want, (tokens, index, raw)
        assert hider(got[1], finished=finished) == hide_gemma_calls(want[1], finished=finished), (tokens, index)


@pytest.mark.parametrize("seed", range(40))
def test_the_streamed_split_equals_the_whole_text_split_every_round(seed):
    rng = random.Random(seed)
    for _ in range(25):
        tokens = _scripted(rng) if rng.random() < 0.5 else _random(rng)
        _check(rng, tokens, rng.random() < 0.3, rng.random() < 0.5, rng.random() < 0.8, rng.choice(STOPS))


def test_prose_rounds_take_the_incremental_path(monkeypatch):
    """Rounds of plain prose after a settled read lex nothing: in a long thinking reply most rounds append."""
    rng = random.Random(7)
    tokens = ["<|channel>", "thought", "\n"] + [rng.choice(PROSE) for _ in range(3000)]
    tokens += ["\n```python\n", "x", " =", ' "a"', "\n```\n"] + [rng.choice(PROSE) for _ in range(500)]
    tokens += ["<channel|>", "Done", "."]
    rounds = _rounds(rng, tokens)
    want = [split_gemma_thinking(text, finished=index == len(rounds) - 1, expect_thinking=True)
            for index, text in enumerate(rounds)]
    calls = []
    whole = gemma_values._split_gemma
    monkeypatch.setattr(gemma_values, "_split_gemma", lambda *args: calls.append(1) or whole(*args))
    reader = GemmaThinkingReader(opened=False, expect_thinking=True, allow_tool_calls=True)
    assert [reader(text, finished=index == len(rounds) - 1) for index, text in enumerate(rounds)] == want
    assert len(calls) < len(rounds) // 20


@pytest.mark.parametrize("text, settled", [
    ("<|channel>thought\nab<|chan", False), ("<|channel>thought\nx <|tool_call>call:f{a:<|\"|>v", False),
    ("a<turn|>", False), ("<|channel>thought\nsee <ns", False), ("<|channel>thought\n", False),
    ("<|channel>thought\nab<|channel>", False), ("<|channel>thought\n```\ncode\n```", True),
    ("<|channel>thought\n`", True), ('<|channel>thought\nsay "x', True), ('<|channel>thought\nsay "<channel|>', False),
    ("<|channel>thought\na < b", True), ("<|channel>thought\na <b", False),
    ("<|channel>thought\na <b" + " c" * 40, True)])
def test_a_read_appends_only_after_a_settled_end(text, settled):
    """Unsettled ends (a possible marker prefix, an unfinished call, a header or control marker at the end) read the
    whole text next; settled ones (code and quotes included: only call payloads keep marker bytes literal) append."""
    for extension in ("nel>", "x", "  y\n", "|>", '"`~ ```\n', "> z"):
        reader = GemmaThinkingReader(opened=False, expect_thinking=True, allow_tool_calls=True)
        reader(text, finished=False)
        assert (reader._side is not None) == settled
        assert reader(text + extension, finished=False) == split_gemma_thinking(
            text + extension, finished=False, expect_thinking=True)


def test_every_marker_the_split_reads_starts_and_spans_as_the_reader_assumes():
    """``_settled`` treats a tail from the last ``<`` as a possible marker only when it starts like one
    (``_MARKER_START``) and is no longer than ``_MARKER_SPAN`` (namespace openers: ``partial_call_suffix``)."""
    from providerone.markup_lex import CALL_MARKS, GEMMA_STRING, partial_call_suffix

    markers = [*(marker for pair in CALL_MARKS for marker in pair), GEMMA_STRING, *gemma_values._CONTROL,
               gemma_values.THOUGHT_CLOSE, "</think>", "<parameter=", "</parameter>", "<function=", "</function>",
               "<｜DSML｜parameter ", "</｜DSML｜parameter>", "<｜DSML｜ parameter ", "</｜DSML｜ parameter>",
               '<｜DSML｜invoke name="', "<TOOL_CALL>"]
    for marker in markers:
        assert gemma_values._MARKER_START.match(marker) and len(marker) <= gemma_values._MARKER_SPAN, marker
    long = "<" + "n" * 100 + ":tool_call>"
    for cut in range(1, len(long)):
        assert gemma_values._MARKER_START.match(long[:cut]) and partial_call_suffix(long[:cut]) == cut


def test_a_marker_joined_by_control_removal_is_not_settled():
    """Removing a control marker can join a possible call opener (DeepSeek V4.1's ``<｜DSML｜ calls>`` holds a space)
    that the cleaned answer holds back although neither the raw text nor the shown answer ends with one."""
    text = 'P "q<|channel>thought\nR<channel|>B "<｜DSML｜<|turn> call'
    reader = GemmaThinkingReader(opened=False, expect_thinking=False, allow_tool_calls=True)
    assert reader(text, finished=False) == split_gemma_thinking(text, finished=False)
    assert reader._side is None
    assert reader(text + "s>", finished=False) == split_gemma_thinking(text + "s>", finished=False)
