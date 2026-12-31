"""DeepSeek-V4.1-Flash on the CUDA OpenAI server: prompts and tool calls in DeepSeek's own V4.1 format.

``V41ChatTemplate`` stands where the server holds a checkpoint's Jinja template (``cuda.chat_template.ChatTemplate``,
same methods): it renders ProviderOne's version of DeepSeek's V4.1 encoder (``prompts_v41``; the checkpoint's Jinja
export is not that authority), and ``calls`` reads the replies' DSML blocks::

    <｜DSML｜ calls>
    <｜DSML｜ invoke name="NAME">
    <｜DSML｜ parameter name="KEY" string="true|false">VALUE</｜DSML｜ parameter>
    </｜DSML｜ invoke>
    </｜DSML｜ calls>

A block is read by the vendored encoder's ``parse_tool_calls`` (DeepSeek's exact framing, which ``_framed`` restores
where a reply wrote other blanks between its generated tags; string="false" values are JSON), whole or not at all: a
block that does not parse, or that ``_refused`` names a reason for, stays reply text.
Streams send a block's calls once it closes, so streamed and final calls are the same.
"""

from __future__ import annotations

import hashlib
import json
import re
from array import array
from bisect import bisect_left
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path
from typing import Any

from providerone.markup_lex import DSML41_CALLS, MarkupRegion, markup_regions

from . import prompts_v41
from .prompts_v41 import SOURCE, render_literals
from .vendor import encoding_dsv41 as native

OPENER, CLOSER = DSML41_CALLS
_PARAMETER_END = f"/{native.dsml_token}{native.tool_parameter_tag_name}"
_TAG_SUFFIXES = tuple(name + following
                     for name in (native.tool_calls_block_name, native.tool_call_tag_name,
                                  native.tool_parameter_tag_name) for following in (" ", ">"))
_INVOKE = f"<{native.dsml_token}{native.tool_call_tag_name} "
_BLANKS = re.compile(r"\s*")
# a function's name as a client may define one: Anthropic's 1-128 letters, digits, "_" and "-" (OpenAI allows 64), MCP's
# dots, and at most one namespace
_NAME = re.compile(r"(?=.{1,128}\Z)[\w-][\w.-]*(?:::[\w-][\w.-]*)?", re.ASCII)
EFFORTS = frozenset(prompts_v41.EFFORTS)   # the effort names the encoder hears
# the renderer's identity (chat_template_sha256, provenance): every module that turns a request into prompt ids,
# from message normalization through the origin-tracking encoder (literal_prompts' origin view and templates) to
# the literal-protected tokenization (server prompt_origin and prompt_literals)
_SOURCES = ("prompts_v41.py", "literal_prompts_v41.py", "literal_prompts.py", "vendor/encoding_dsv41.py",
            "serving_v41.py", "../../server/messages.py", "../../server/prompt_origin.py",
            "../../server/prompt_literals.py")
# what the server's startup note and late-system probe read in place of Jinja source
_DESCRIPTION = (f"{SOURCE}: thinking by enable_thinking (chat_template_kwargs.thinking), reasoning_effort "
                "none/low/medium/high/xhigh/max or 1-100")


def _no_constant(name: str) -> Any:
    raise ValueError(f"{name} is not a JSON value")


class _GeneratedBlock(str):
    """Let the native parser find only generated DSML delimiters.

    Its delimiter reader searches this whole block and takes ordinary string
    slices for values. A slice keeps the original, unmodified argument bytes.
    """

    def __new__(cls, text, offsets):
        block = super().__new__(cls, text)
        block.offsets = frozenset(offsets)
        block.tags = sorted(offset for offset in block.offsets
                            if (text[offset - 1:offset] == "<" or text[offset - 2:offset] == "</")
                            and text.startswith(_TAG_SUFFIXES, offset + len(native.dsml_token)))
        return block

    def find(self, value, start=0, end=None):
        marker = value.find(native.dsml_token)
        at = start - 1
        while (at := super().find(value, at + 1, end)) >= 0:
            if marker < 0 or at + marker in self.offsets:
                if value == _PARAMETER_END:
                    # Skipping a literal closer cannot swallow the next
                    # generated parameter/invoke as part of the raw value.
                    first = bisect_left(self.tags, start)
                    if first < len(self.tags) and self.tags[first] < at + marker:
                        raise ValueError("a generated DSML tag preceded the parameter closer")
                return at
        return -1


def _framed(block: _GeneratedBlock) -> _GeneratedBlock:
    """``block`` with one newline between its generated tags, the only framing DeepSeek's parser reads. A sampled
    reply may write other blanks there, or none: they carry nothing. Anything but blanks between two tags (which the
    parser refuses) keeps its bytes, and so does a value: one with a generated tag inside is refused (``find``)."""

    gaps = []
    for tag, following in zip(block.tags, block.tags[1:]):
        if block[tag - 1] == "<" and block.startswith(native.tool_parameter_tag_name, tag + len(native.dsml_token)):
            continue                                     # a parameter's value follows its opener
        end = following - (1 if block[following - 1] == "<" else 2)
        start = tag + len(block[tag:end].rstrip())
        if block[start - 1] == ">" and block[start:end] != "\n":
            gaps.append((start, end))
    if not gaps:
        return block
    starts, ends = zip(*gaps)
    moved = (0, *accumulate(start + 1 - end for start, end in gaps))
    return _GeneratedBlock("\n".join(block[end:start] for end, start in zip((0, *ends), (*starts, len(block)))),
                           (offset + moved[bisect_left(starts, offset)] for offset in block.offsets))


def decode_block(block: str) -> list[tuple[str, dict[str, Any]]] | None:
    """A complete ``<｜DSML｜ calls>`` block's calls as (name, arguments), or None where DeepSeek's parser refuses it,
    it holds no call, or an argument object is not JSON (a namespaced call keeps its ``NAMESPACE::NAME``)."""

    if not block.startswith(OPENER):
        return None
    try:
        # the vendored parser starts after "<｜DSML｜ calls" and checks the ">\n" framing itself
        end, stop, found = native.parse_tool_calls(len(OPENER) - 1, block)
    except (ValueError, AssertionError):
        return None
    if stop != CLOSER or end != len(block) or not found:
        return None
    calls = []
    for call in found:
        name = call["name"] if call.get("namespace") is None else f"{call['namespace']}::{call['name']}"
        try:
            arguments = json.loads(call["arguments"], parse_constant=_no_constant)
        except ValueError:
            return None
        if not isinstance(arguments, dict):
            return None
        calls.append((name, arguments))
    return calls


def _namespace(tool):
    function = tool.get("function", tool)
    if not isinstance(function, dict):
        raise ValueError("a DSML tool requires a function object")
    namespace = tool.get("namespace")
    if namespace is None:
        namespace = function.get("namespace")
    if isinstance(namespace, dict):
        namespace = namespace.get("name")
        if namespace is None:
            raise ValueError("a DSML namespace object requires a name")
    if namespace is not None and (not isinstance(namespace, str) or not namespace or "::" in namespace):
        raise ValueError("a DSML namespace requires a nonempty unqualified name")
    return namespace


def tool_name(tool):
    """The qualified name written by the native tool renderer."""
    from providerone.server.tools import tool_spec_name

    try:
        return native._tool_name_for_encoding({"name": tool_spec_name(tool), "namespace": _namespace(tool)})
    except AssertionError as exc:
        raise ValueError(str(exc)) from exc


def wire_name(tool, qualified):
    """Keep explicit protocol namespaces and existing qualified OpenAI names."""
    namespace = _namespace(tool)
    return (qualified if namespace is None else qualified.split("::", 1)[1]), namespace


def _known(tools: list[dict[str, Any]] | None):
    result = {}
    for tool in tools or ():
        name = tool_name(tool)
        if name.lower() in result:
            raise ValueError("offered DSML tool names must be unique")
        result[name.lower()] = wire_name(tool, name)
    return result


def _refused(found, known, withheld=()) -> str | None:
    """Why a decoded block (``decode_block``) is not calls, or None. A tool the request does not offer goes to the
    client as the model wrote it: the client's error lets the model correct itself, where text would end the turn. One
    of ``withheld`` (lowercase) exists but this request forbids it, so the client might run it: that block is text,
    and so is a placeholder such as ``$TOOL_NAME``."""

    if not found:
        return "malformed"
    unoffered = [name for name, _ in found if name.lower() not in known]
    if any(name.lower() in withheld for name in unoffered):
        return "withheld"
    return None if all(map(_NAME.fullmatch, unoffered)) else "placeholder"


def _call(name, arguments, known):
    from providerone.server.tools import _openai_tool_call

    wire, namespace = known.get(name.lower(), (name, None))
    result = _openai_tool_call(name, arguments, {name.lower(): wire})
    if namespace is not None:
        result["namespace"] = namespace
    return result


def _frame(text: str, positions, index: int, opaque: bool, finished: bool) -> MarkupRegion | None:
    """The frame of the generated opener at ``positions[index]``, or None once it is text for good.

    It ends at the first generated closer: a value may spell whole blocks with ordinary tokens, and one with a
    generated tag inside is refused (``_GeneratedBlock.find``), so no readable block ends later. An opener that no
    invoke follows is a mention of the tag.

    ``opaque``: the prose lexer reads the opener as quoted or as code. An unmatched quote or fence before a call does
    that too, so the reply's end decides: a call ends the reply. An example's closing mark, more prose or another
    generated block follows the example. Until then the block is held."""

    start = positions[index] - 1
    payload = start + len(OPENER)
    at = _BLANKS.match(text, payload).end()
    if not _INVOKE.startswith(text[at:at + len(_INVOKE)]):
        return None
    later = positions[index + 1:]
    if opaque and any(text.startswith(OPENER, offset - 1) for offset in later):
        return None
    close = next((offset - 2 for offset in later if text.startswith(CLOSER, offset - 2)), None)
    if close is None:
        if finished and (opaque or text.find(CLOSER, payload) >= 0):
            return None                                  # its only closer is spelled with ordinary tokens
        return MarkupRegion("call", start, len(text), OPENER, CLOSER, payload, len(text), False)
    end = close + len(CLOSER)
    if opaque:
        if _BLANKS.match(text, end).end() < len(text):
            return None
        if not finished:
            return MarkupRegion("call", start, len(text), OPENER, CLOSER, payload, close, False)
    return MarkupRegion("call", start, end, OPENER, CLOSER, payload, close)


def _blocks(text: str, finished: bool, positions=None):
    if positions is not None:
        end = 0
        unquoted = None
        for index, token in enumerate(positions):
            start = token - 1
            if start < end or not text.startswith(OPENER, start):
                continue
            opaque = False
            if start:
                if unquoted is None:
                    unquoted = {region.start for region in _blocks(text, finished)}
                opaque = start not in unquoted
            frame = _frame(text, positions, index, opaque, finished)
            if frame is not None:
                yield frame
                end = frame.end
        return
    yield from (region for region in markup_regions(text, finished=finished)
                if region.kind == "call" and region.opener == OPENER)


class Frames:
    """One streamed answer's frames (``_blocks`` with its generated DSML ``positions``, unfinished), read a round
    at a time: a round's answer extends the last one, so the decisions that no extension can change are kept and
    only the positions after them are read again. Kept: complete frames (nothing past their closer decides them), the
    skips before them, and each frame start's lexer status (``markup_regions`` reaches an opener that is whole in
    the text the same way in every extension). The hide and the call stream of a round
    read one answer: its frames are read once. A finished answer, or one that does not extend the last, is read
    whole (``_blocks``)."""

    def __init__(self) -> None:
        self._reset()
        self._round = None           # (answer, positions, frames) of the last read

    def _reset(self) -> None:
        self.text = ""               # the answer the kept decisions were read from
        self.kept: list[MarkupRegion] = []
        self.end = 0                 # ``_blocks``' ``end`` after the kept frames
        self.read = ()               # the positions decided for good
        self.opaque: dict[int, bool] = {}    # frame start -> not a call region the lexer reaches

    def __call__(self, text: str, finished: bool, positions) -> list[MarkupRegion]:
        if finished:
            return list(_blocks(text, finished, positions))
        last = self._round
        if last is not None and last[0] is text and last[1] is positions:
            return last[2]
        if not text.startswith(self.text) or positions[:len(self.read)] != self.read:
            self._reset()
        frames, end, final, unquoted, length = list(self.kept), self.end, True, None, len(text)
        for index in range(len(self.read), len(positions)):
            start = positions[index] - 1
            if start < end:
                continue
            if not text.startswith(OPENER, start):
                final = final and start + len(OPENER) <= length      # a partial opener may still complete
                continue
            opaque = False
            if start:
                opaque = self.opaque.get(start)
                if opaque is None:
                    if unquoted is None:
                        unquoted = {region.start for region in _blocks(text, finished)}
                    opaque = self.opaque[start] = start not in unquoted
            frame = _frame(text, positions, index, opaque, finished)
            if frame is None:
                if final:
                    self.read = positions[:index + 1]
                continue
            frames.append(frame)
            end = frame.end
            final = final and frame.complete
            if final:
                self.kept.append(frame)
                self.end, self.read = end, positions[:index + 1]
        if final:
            self.read = positions
        self.text = text
        self._round = (text, positions, frames)
        return frames


def _decode_region(text, region, positions):
    block = text[region.start:region.end]
    if positions is not None:
        block = _framed(_GeneratedBlock(block, (offset - region.start for offset in positions
                                                if region.start <= offset < region.end)))
    return decode_block(block)


def parse(text: str, tools: list[dict[str, Any]], *, max_calls: int | None = None,
          finished: bool = True, positions=None, withheld=()) -> tuple[str, list[dict[str, Any]] | None]:
    """(content, OpenAI calls or None) of a finished reply's answer, as ``server.tools.parse_tool_calls_from_content``
    reads other formats: content is the text outside the parsed blocks; a one-call request keeps the first call."""

    if not tools:
        return text, None
    known = _known(tools)
    calls: list[dict[str, Any]] = []
    residue: list[str] = []
    cursor = 0
    for region in _blocks(text, finished, positions):
        if not region.complete:
            continue
        residue.append(text[cursor:region.start])
        cursor = region.end
        if max_calls is not None and len(calls) >= max_calls:
            continue
        found = _decode_region(text, region, positions)
        if _refused(found, known, withheld):
            if max_calls is None:           # the block is the reply's content
                residue.append(text[region.start:region.end])
            continue
        for name, arguments in found:
            if max_calls is None or len(calls) < max_calls:
                calls.append(_call(name, arguments, known))
    residue.append(text[cursor:])
    return "".join(residue).strip(), calls or None


def hide(text: str, *, finished: bool, positions=None, frames: Frames | None = None) -> str:
    """The answer without its DSML blocks; while streaming, a tail that may begin one is held back. ``frames``:
    the reply's ``Frames`` (its rounds read incrementally)."""

    from providerone.server.text import _partial_tag, hide_tool_calls

    if positions is None:
        return hide_tool_calls(text, finished=finished, openers=(OPENER, OPENER.lower()))
    parts, cursor = [], 0
    for region in (_blocks(text, finished, positions) if frames is None else frames(text, finished, positions)):
        parts.append(text[cursor:region.start])
        cursor = region.end
    tail = text[cursor:]
    if not finished:
        tail = tail[:len(tail) - _partial_tag(tail, OPENER)]
    return "".join((*parts, tail))


def reply_parts(text, *, thinking, finished, controls, normal_end=False, allow_calls=True):
    """Split generated control tokens and return DSML offsets in the answer."""
    from providerone.server.text import _partial_tag

    start = 0
    reasoning = ""
    dsml = controls[native.dsml_token] if allow_calls else ()
    if thinking:
        close = next((p for p in controls[native.thinking_end_token]
                      if text.startswith(native.thinking_end_token, p)), None)
        if close is not None:
            reasoning = text[:close]
            start = close + len(native.thinking_end_token)
        else:
            frame = next(_blocks(text, normal_end, dsml), None)
            if frame is None or (finished and not frame.complete):
                held = _partial_tag(text, OPENER) if allow_calls and not finished else 0
                return text[:len(text) - held], "", ()
            if not finished:
                return text[:frame.start], "", ()
            reasoning = text[:frame.start]
            start = frame.start
        while start < len(text) and text[start] == "\n":
            start += 1
    return reasoning, text[start:], tuple(p - start for p in dsml if start <= p < len(text))


def complete(text, positions, *, finished):
    return all(frame.complete for frame in _blocks(text, finished, positions))


def text_reason(text, tools, positions, *, finished, withheld=()) -> str:
    """Why a finished answer keeps a ``<｜DSML｜ calls>`` opener as text, for the server's log: ``literal`` (its opener
    or closer is spelled with ordinary tokens), ``cut`` (the block, or the reply around it, never ended),
    ``malformed``, ``placeholder`` (a name that is no function's), ``withheld`` (a tool this request forbids) or
    ``quoted`` (an example or a mention)."""

    known = _known(tools)
    regions = list(_blocks(text, finished, positions))
    for region in regions:
        if not region.complete:
            return "cut"
        if reason := _refused(_decode_region(text, region, positions), known, withheld):
            return reason
    called = {region.start for region in regions}
    kept = [offset - 1 for offset in positions if text.startswith(OPENER, offset - 1) and offset - 1 not in called]
    if not kept:
        return "literal"
    if not text.startswith(_INVOKE, _BLANKS.match(text, kept[-1] + len(OPENER)).end()):
        return "quoted"
    closer = text.find(CLOSER, kept[-1])
    return "cut" if closer < 0 else "quoted" if closer + 2 in positions else "literal"


def unoffered(calls, tools) -> int:
    """How many of ``parse``'s calls name a tool the request does not offer, for the server's log."""

    known = _known(tools)
    names = (f"{call['namespace']}::{call['function']['name']}" if "namespace" in call else call["function"]["name"]
             for call in calls or ())
    return sum(name.lower() not in known for name in names)


class CallStreamer:
    """A streamed reply's calls as OpenAI deltas, each block's once it closes and parses (the final parser's calls)."""

    complete = True              # calls are sent only from closed blocks

    def __init__(self, tools: list[dict[str, Any]] | None, withheld=()) -> None:
        self.known = _known(tools)
        self.withheld = withheld
        self.pos = 0                 # the answer offset read so far
        self.index = -1              # the last call sent
        self.streamed = False

    def feed(self, text: str, *, finished: bool = False, positions=None,
             frames: Frames | None = None) -> list[dict[str, Any]]:
        from providerone.server.tools import stream_tool_call_deltas

        out: list[dict[str, Any]] = []
        for region in (_blocks(text, finished, positions) if frames is None or positions is None
                       else frames(text, finished, positions)):
            if region.start < self.pos:
                continue
            if not region.complete:
                break
            self.pos = region.end
            found = _decode_region(text, region, positions)
            if _refused(found, self.known, self.withheld):
                continue
            for name, arguments in found:
                self.index += 1
                self.streamed = True
                for delta in stream_tool_call_deltas([_call(name, arguments, self.known)]):
                    for part in delta["tool_calls"]:
                        part["index"] = self.index
                    out.append(delta)
        return out


class Calls:
    """The server's call grammar for DeepSeek-V4.1 replies (``App.run`` reads it from ``template.calls``)."""

    parse = staticmethod(parse)
    hide = staticmethod(hide)
    opener = OPENER
    text_reason = staticmethod(text_reason)
    unoffered = staticmethod(unoffered)
    streamer = CallStreamer
    frames = Frames              # a streamed reply's incremental frame reader (``hide`` and ``streamer.feed``)
    controls = (native.thinking_end_token, native.dsml_token)
    reply_parts = staticmethod(reply_parts)
    complete = staticmethod(complete)
    tool_name = staticmethod(tool_name)


@dataclass(frozen=True)
class _Source:
    name: str
    source: str
    origin: str
    sha256: str


class _Probe:
    """``route.template``: the Jinja-like ``render(**values)`` the CUDA server's marker probes call."""

    def __init__(self, owner: "V41ChatTemplate") -> None:
        self._owner = owner

    def render(self, *, messages, tools=None, add_generation_prompt=False, enable_thinking=False, **values) -> str:
        extra = {"reasoning_effort": values["reasoning_effort"]} if "reasoning_effort" in values else None
        return str(self._owner.render(messages, tools=tools, enable_thinking=enable_thinking, extra=extra,
                                      add_generation_prompt=add_generation_prompt))


@dataclass(frozen=True)
class _Route:
    source: _Source
    template: _Probe
    efforts: frozenset[str]
    late_system: str
    sha256: str
    numeric_efforts: bool = True     # reasoning_effort may be an integer 1-100


REASONING_FIELDS = ("reasoning_content", "reasoning", "thinking")   # DeepSeek's field, then vLLM's and the template's


def _replayed_reasoning(message: dict[str, Any]) -> str | None:
    """An assistant turn's reasoning under any accepted field name (DeepSeek's ``reasoning_content`` first)."""
    for field in REASONING_FIELDS:
        value = message.get(field)
        if isinstance(value, str) and value:
            return value
    return None


def _canonical(message: dict[str, Any]) -> bytes:
    """A message's identity for reasoning recall: role, text, tool names with parsed arguments and tool results.
    Reasoning fields and call ids are left out, so a client that drops, trims or renames the reasoning, renumbers
    calls or re-serializes arguments still names the same turn."""
    content = message.get("content")
    if isinstance(content, list) and all(isinstance(p, dict) and p.get("type") == "text" for p in content):
        content = "".join(str(p.get("text", "")) for p in content)
    if isinstance(content, list):
        content = [hashlib.sha256(json.dumps(part, sort_keys=True, default=str).encode()).hexdigest()
                   for part in content]
    elif isinstance(content, str):
        content = content.strip()
    calls = []
    for call in message.get("tool_calls") or ():
        function = (call or {}).get("function") or {}
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                pass
        calls.append([function.get("name"), arguments])
    return json.dumps([message.get("role"), content or None, calls], sort_keys=True, ensure_ascii=False,
                      default=str).encode()


class ReasoningMemory:
    """Reasoning this server generated, recalled when a client sends that reply back without it.

    DeepSeek-V4.1 keeps every assistant turn's reasoning once tools are advertised; a client that drops it makes
    each earlier tool call follow an empty thought, which the model never saw in training. A turn is identified by
    a hash chain over the whole conversation up to and including it (``_canonical`` per message), so only the same
    conversation recalls it. Bounded by entries and stored characters, least recently used first; process memory
    only (a restart forgets, and those turns render as before)."""

    def __init__(self, entries: int = 8192, characters: int = 64 << 20) -> None:
        import threading
        from collections import OrderedDict

        self._items: OrderedDict[bytes, str] = OrderedDict()
        self._entries, self._characters, self._held = entries, characters, 0
        self._lock = threading.Lock()
        self.generation = 0      # advances on every change of what ``restore`` can recall (``render_state``)

    @staticmethod
    def chain(messages: list[dict[str, Any]], digest: bytes = b""):
        """The digest after each message, in order, from the ``digest`` of what came before."""
        for message in messages:
            digest = hashlib.sha256(digest + _canonical(message)).digest()
            yield digest

    @classmethod
    def conversation(cls, messages: list[dict[str, Any]]) -> bytes:
        """The chain's digest after the last message (``remember``'s ``conversation``)."""
        digest = b""
        for digest in cls.chain(messages):
            pass
        return digest

    def remember(self, conversation: bytes, reply: dict[str, Any], reasoning: str) -> None:
        """Keep ``reasoning`` for ``reply`` to the conversation whose chain ends in ``conversation``."""
        if not reasoning:
            return
        key = hashlib.sha256(conversation + _canonical(reply)).digest()
        with self._lock:
            self.generation += 1
            old = self._items.pop(key, None)
            if old is not None:
                self._held -= len(old)
            self._items[key] = reasoning
            self._held += len(reasoning)
            while self._items and (len(self._items) > self._entries or self._held > self._characters):
                _, dropped = self._items.popitem(last=False)
                self._held -= len(dropped)

    def restore(self, messages: list[dict[str, Any]], *, after: bytes = b"",
                looked: list | None = None) -> tuple[list[dict[str, Any]], bytes]:
        """``messages`` with each assistant turn's reasoning under ``reasoning_content``: its own (any accepted
        field) or, when it has none, the reasoning this server generated for that turn of this conversation; and
        the chain's last digest (``conversation``), so a reply to these messages is remembered without rehashing.
        ``after``: the digest of the messages before these. ``looked`` gets each lookup and what it found
        (``unchanged``)."""
        out, digest = [], after
        for message, digest in zip(messages, self.chain(messages, after)):
            if message.get("role") == "assistant":
                reasoning = _replayed_reasoning(message)
                if reasoning is None:
                    with self._lock:
                        reasoning = self._items.get(digest)
                        if reasoning is not None:
                            self._items.move_to_end(digest)
                    if looked is not None:
                        looked.append((digest, reasoning))
                if reasoning is not None and message.get("reasoning_content") != reasoning:
                    message = {**message, "reasoning_content": reasoning}
            out.append(message)
        return out, digest

    def unchanged(self, looked) -> bool:
        """Whether every lookup of an earlier ``restore`` would still find the same (each counts as used)."""
        with self._lock:
            if any(self._items.get(digest) != reasoning for digest, reasoning in looked):
                return False
            for digest, reasoning in looked:
                if reasoning is not None:
                    self._items.move_to_end(digest)
            return True


class V41ChatTemplate:
    """DeepSeek-V4.1 prompts for the CUDA server (``prompts_v41``; ``cuda.chat_template.ChatTemplate``'s methods).
    Tools join the first system message, as DeepSeek's ``load_cases`` attaches them."""

    options = (None, None)           # no --chat-template selection: the encoder is the only renderer
    calls = Calls
    # The native encoder drops older reasoning on plain requests and keeps it
    # when tools are advertised. Clients may discover before they add tools.
    reasoning_replay_routes = (False, True)
    # The 1017 card recommends temperature 1.0 for minimal inference.
    default_temperature = 1.0
    segment_opener = native.USER_SP_TOKEN
    shows_response_format = True     # ``extra["response_format"]`` is written into the prompt (``grammar.shown_format``)

    @staticmethod
    def strict_tool_plan(tools, *, required, parallel, offered):
        from .strict_tools_v41 import Plan

        return Plan(tools, required=required, parallel=parallel, offered=offered)

    def __init__(self, model_dir: str | Path) -> None:
        from tokenizers import Tokenizer

        from providerone.server.prompt_literals import PromptLiterals
        from providerone.token_metadata import tokenizer_json

        from .literal_prompts_v41 import reserved_tokens

        text = tokenizer_json(model_dir)
        self.specials: dict[str, str] = {}
        self.literals = PromptLiterals(json.loads(text), [SOURCE], reserved_tokens(Tokenizer.from_str(text)))
        digest = hashlib.sha256()
        here = Path(__file__).parent
        for name in _SOURCES:
            digest.update(name.encode())
            digest.update((here / name).read_bytes())
        sha = digest.hexdigest()
        self._route = _Route(_Source("deepseek_v41", _DESCRIPTION, SOURCE, sha), _Probe(self), EFFORTS, "system", sha)
        self.reasoning = ReasoningMemory()
        self._splits = None              # (tokenizer, whether it splits text at the reply prefix: ``continues``)

    @staticmethod
    def _normalized(messages: Any, images: bool) -> list[dict[str, Any]]:
        """The request's messages as DeepSeek's encoder takes them: each system message its own turn, a message's text
        parts joined with a blank line, image parts only where the server's vision frontend asks for them."""
        from providerone.server.messages import normalize_messages

        return normalize_messages(messages, allow_images=images, preserve_text_parts=True, merge_leading=False,
                                  part_separator="\n\n")

    @staticmethod
    def prompt_order(messages: list[Any]) -> list[Any]:
        """``messages`` with each turn's tool results in the order of its calls, where DeepSeek's encoder writes them.
        The server reads a request's images in message order and gives them to the prompt's placeholders in turn, so an
        image request is put in this order first: otherwise results sent in another order swap their images."""

        at = [i for i, message in enumerate(messages) if isinstance(message, dict) and message.get("role") == "tool"]
        if len(at) < 2 or not all(isinstance(message, dict) for message in messages):
            return messages
        turns = native.sort_tool_results_by_call_order(native.merge_tool_messages(
            [{**{key: message[key] for key in ("role", "task", "tool_calls", "tool_call_id") if key in message},
              "content": i} for i, message in enumerate(messages)]))
        order = [block["content"] for turn in turns for block in turn.get("content_blocks", ())
                 if block["type"] == "tool_result"]
        out = list(messages)
        for i, source in zip(at, order, strict=True):
            out[i] = messages[source]
        return out

    def remember_reply(self, messages, content, calls, reasoning, *, conversation: bytes | None = None) -> None:
        """Keep a finished reply's reasoning for ``render``'s recall (``ReasoningMemory``). ``conversation`` is the
        digest ``render``'s ``conversation`` callback gave for these same ``messages``; without it they are
        normalized and hashed here."""
        from providerone.server.messages import RequestError

        if not reasoning:
            return
        if conversation is None:
            if not isinstance(messages, list) or not messages:
                return
            try:
                history = self._normalized(messages, True)
            except RequestError:
                return                   # a history ``render`` refuses is never recalled either
            conversation = ReasoningMemory.conversation(history)
        reply = {"role": "assistant", "content": content or None, "tool_calls": calls or None}
        self.reasoning.remember(conversation, reply, reasoning)

    def selected(self, *, tools=False) -> _Route:
        return self._route

    def render_state(self):
        """What ``render`` reads besides its arguments: only the reasoning memory (``cuda.prompt_reuse``)."""
        return self._route.sha256, self.reasoning.generation

    def provenance(self, *, tools=False) -> dict[str, str]:
        return {"name": "deepseek_v41", "source": SOURCE, "sha256": self._route.sha256}

    def render(self, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None, enable_thinking: bool,
               extra: dict[str, Any] | None = None, allow_images: bool = False, allow_audio: bool = False,
               max_render_bytes: int | None = None, add_generation_prompt: bool = True, render_credit=None,
               render_time=None, conversation=None, looked: list | None = None) -> Any:
        """The prompt (a ``RenderedPrompt``); ``extra`` (chat_template_kwargs) gives ``reasoning_effort`` and the
        server's ``response_format``, its other keys are unread. ``conversation``, when given, is called with the
        messages' reasoning-recall digest (``remember_reply``'s ``conversation``), and ``looked`` gets the recall's
        lookups (``render_rest``). Refusals raise jinja2's ``TemplateError``, as the Jinja renderer's do (HTTP 400)."""

        from jinja2.exceptions import TemplateError

        from providerone.server.prompt_literals import MAX_RENDER_BYTES, PromptEncodingError

        if allow_audio:
            raise TemplateError("DeepSeek-V4.1 takes no audio inputs")
        messages = self._normalized(messages, bool(allow_images))
        messages, digest = self.reasoning.restore(messages, looked=looked)
        if conversation is not None:
            conversation(digest)
        limit = MAX_RENDER_BYTES if max_render_bytes is None else max_render_bytes
        try:
            if extra is not None and not isinstance(extra, dict):
                raise PromptEncodingError("chat template kwargs must be a mapping")
            if type(add_generation_prompt) is not bool:
                raise PromptEncodingError("generation prompt mode must be a boolean")
            _known(tools)
            if render_credit is not None:
                render_credit(0, 0)
            text = render_literals(messages, self.literals, tools=tools or None, thinking=bool(enable_thinking),
                                   reasoning_effort=(extra or {}).get("reasoning_effort"),
                                   add_generation_prompt=add_generation_prompt, max_bytes=limit,
                                   images=bool(allow_images), response_format=(extra or {}).get("response_format"))
            if render_credit is not None:
                render_credit(len(text), 1)
            if len(str.__str__(text).encode("utf-8")) > limit:
                raise PromptEncodingError("rendered prompt exceeds the chat-render byte budget")
            return text
        except (ValueError, AssertionError, NotImplementedError, KeyError) as exc:
            # the encoder's own refusals (bad effort, role, tool name or namespace) and literal-encoding limits
            raise TemplateError(str(exc)) from exc

    def continues(self, tokenizer, *, tools, enable_thinking) -> bool:
        """Whether a prompt ending in a user turn or tool results starts every later prompt of its conversation, and
        ``tokenizer`` splits the two at its reply prefix. Without tools the encoder drops older turns' reasoning."""
        from providerone.server.segments import SegmentEncoder

        if self._splits is None or self._splits[0] is not tokenizer:
            # by the identity route, which also proves that no other token begins with this one
            self._splits = tokenizer, all(SegmentEncoder.qualifies(tokenizer, token, identity_normalized=True)
                                          for token in ("<think>", "</think>"))
        return self._splits[1] and (bool(tools) or not enable_thinking)

    def render_rest(self, messages: list[dict[str, Any]], *, after: bytes, enable_thinking: bool,
                    extra: dict[str, Any] | None = None, add_generation_prompt: bool = True,
                    allow_images: bool = False):
        """What ``render`` writes after the prompt of the messages before these, whose recall digest is ``after``:
        (text, digest, recall lookups). ``messages`` start with the reply to that prompt."""
        looked: list = []
        messages, digest = self.reasoning.restore(self._normalized(messages, allow_images), after=after, looked=looked)
        text = render_literals(messages, self.literals, thinking=bool(enable_thinking), continued=True,
                               reasoning_effort=(extra or {}).get("reasoning_effort"), images=allow_images,
                               add_generation_prompt=add_generation_prompt)
        return text, digest, looked

    def encode(self, tokenizer, text, *, segments=None, ids_credit=None, cache_credit=None, compact=False):
        """The prompt's token ids, request text never becoming a control token: a list, or (``compact``) one
        ``array('i')`` of the same ids (the server's ``PreparedRequest.prompt_ids``). Such an array is a prompt the
        server encoded before (``App._chat_ids``)."""
        if isinstance(text, array):
            return text if compact else text.tolist()
        return self.literals.encode(tokenizer, text, segments=segments, ids_credit=ids_credit,
                                    cache_credit=cache_credit, compact=compact)


def chat_template(model_dir: str | Path, *, template_file=None, template_name=None) -> V41ChatTemplate:
    if template_file is not None or template_name is not None:
        raise ValueError("DeepSeek-V4.1 prompts are rendered by ProviderOne's own version of DeepSeek's encoder, whose "
                         "DSML the server reads tool calls in: drop --chat-template and --chat-template-name")
    return V41ChatTemplate(model_dir)
