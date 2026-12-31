"""Streamed token decoding, stop strings, and tool-call parsing for CUDA replies."""

from __future__ import annotations

import json
import uuid
from typing import Any

from providerone.server.stopping import held_stop, visible_before_stop
from providerone.server.text import hide_tool_calls as _hide_calls
from providerone.server.tools import (_TOOL_FUNCTION_BLOCK_RE, normalize_qwen_tool_markup, parse_glm_tool_call_block,
                                     _tool_json_object, tool_spec_name)
from providerone.markup_lex import markup_regions, xml_parameter_fields
from providerone.tool_parameters import decode_parameter, parameter_schemas

_CALL_OPEN = "<tool_call>"


class StreamDecoder:
    """Decode a shared token window to preserve leading spaces and byte boundaries, deferring incomplete characters."""

    def __init__(self, tok, skip: tuple[int, ...] = (), *, literal: bool = False, controls=()):
        self.tok = tok
        # Structured output is data: only its actual stop IDs are framing.
        # Keep the same incremental UTF8 decoder, without presentation cleanup.
        self.skip = (frozenset(skip) if literal else
                     frozenset(skip) | getattr(tok, "control_token_ids", frozenset())
                     | getattr(tok, "unused_token_ids", frozenset()))
        self.ids: list[int] = []
        self.text = ""
        self.prefix = 0             # window start
        self.read = 0               # tokens already reflected in ``text``
        self._controls = {token: text for text in controls if (token := tok.token_to_id(text)) is not None}
        self.control_offsets = {text: [] for text in controls}

    def _decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=False)

    def _record_controls(self, before, after):
        if self._controls:
            for index in range(self.read, len(self.ids)):
                marker = self._controls.get(self.ids[index])
                if marker is not None:
                    offset = len(self._decode(self.ids[self.prefix:index]))
                    position = len(self.text) + offset - len(before)
                    if after.startswith(marker, offset) and offset >= len(before):
                        offsets = self.control_offsets[marker]
                        if not offsets or offsets[-1] < position:
                            offsets.append(position)

    def add(self, new: list[int]) -> str:
        self.ids.extend(t for t in new if t not in self.skip)
        before = self._decode(self.ids[self.prefix:self.read])
        after = self._decode(self.ids[self.prefix:])
        if len(after) > len(before) and not after.endswith("\ufffd"):
            self._record_controls(before, after)
            self.text += after[len(before):]
            self.prefix, self.read = self.read, len(self.ids)
        return self.text

    def final(self) -> str:
        """Everything, including a trailing partial character (as decoding it all at once gives)."""

        before = self._decode(self.ids[self.prefix:self.read])
        after = self._decode(self.ids[self.prefix:])
        self._record_controls(before, after)
        return self.text + after[len(before):]


class StopStrings:
    """A request's ``stop`` strings, decided token by token, so a reply cuts at the same token however its tokens arrive."""

    def __init__(self, strings: tuple[str, ...], tok, skip: tuple[int, ...] = ()):
        self.strings, self.tok = strings, tok
        self.skip = (frozenset(skip) | getattr(tok, "control_token_ids", frozenset())
                     | getattr(tok, "unused_token_ids", frozenset()))
        # Keep the longest stop string's UTF-8 length in tokens and eight tokens of surrounding context.
        self.tail = max((len(s.encode()) for s in strings), default=0) + 8
        self._read = 0              # characters of the stream's text searched for stops (``visible(extends=True)``)
        self._found = {}            # stop -> its first offset in that text

    def hit(self, tokens: list[int]) -> bool:
        """Whether the text through the newest token holds a stop string (earlier tokens were checked already)."""

        if not self.strings:
            return False
        text = self.tok.decode(self.tail_ids(tokens), skip_special_tokens=False)
        return any(stop in text for stop in self.strings)

    def tail_ids(self, tokens, *, start=0, limit=None) -> list[int]:
        """Bound visible context in tokens[start:] without copying a retained history."""
        limit = self.tail if limit is None else limit
        if limit == 0:
            return []
        tail = []
        for index in range(len(tokens) - 1, start - 1, -1):
            token = tokens[index]
            if token not in self.skip:
                tail.append(token)
                if len(tail) == limit:
                    break
        tail.reverse()
        return tail

    def visible(self, text: str, *, partial: bool = False, extends: bool = False) -> str:
        """``visible_before_stop``. ``extends``: ``text`` extends the last text given with ``extends`` (a streamed
        reply's append-only ``StreamDecoder.text``), so each stop is looked for only where it could end in the new
        characters (a stop's first offset never moves once found)."""
        if not extends:
            return visible_before_stop(text, self.strings, partial=partial)
        for stop in self.strings:
            if stop not in self._found and (at := text.find(stop, max(0, self._read - len(stop) + 1))) >= 0:
                self._found[stop] = at
        self._read = len(text)
        if self._found:
            return text[:min(self._found.values())]
        return text[:len(text) - held_stop(text, self.strings)] if partial else text


def stop_prefix_limit(stops: StopStrings, baseline, prefix: list[int], new: list[int]) -> tuple[int, bool]:
    """Pure precommit cut, including a stop at the exact end of a verified block.

    ``baseline`` is generated text carried into a gated continuation; ``prefix``
    is this generation run's output. Keep only the tail used by StopStrings,
    rather than copying an arbitrarily long generated history on each token.
    The tokenizer and stop strings are shared immutable request inputs.
    """
    if not stops.strings or not any(token not in stops.skip for token in new):
        return len(new), False
    tail = stops.tail_ids(prefix)
    if len(tail) < stops.tail:
        tail = [*stops.tail_ids(baseline, limit=stops.tail - len(tail)), *tail]
    for count, token in enumerate(new, 1):
        if token in stops.skip:
            continue
        tail.append(token)
        if stops.hit(tail):
            return count, True
        if len(tail) > stops.tail:
            del tail[:-stops.tail]
    return len(new), False


def hide_tool_calls(text: str, *, finished: bool) -> str:
    return _hide_calls(text, finished=finished, openers=(_CALL_OPEN,))


def parse_tool_calls(text: str, tools: list[dict[str, Any]], *, max_calls: int | None = None, finished: bool = True) -> tuple[str, list[dict[str, Any]] | None]:
    """Qwen ``<function=name><parameter=k>v</parameter></function>``, GLM ``name<arg_key>..`` or JSON calls."""

    if not tools:
        return text, None
    known = {tool_spec_name(t).lower(): tool_spec_name(t) for t in tools}
    schemas = parameter_schemas(tools)
    text = normalize_qwen_tool_markup(text, finished=finished)
    calls: list[dict[str, Any]] = []
    residue: list[str] = []
    cursor = 0
    for region in markup_regions(text, finished=finished):
        if region.kind != 'call' or region.opener.lower() != _CALL_OPEN or not region.complete:
            continue
        residue.append(text[cursor:region.start])
        cursor = region.end
        if max_calls is not None and len(calls) >= max_calls:
            continue                                  # a one-call request drops the calls past its first
        block = text[region.payload_start:region.payload_end].strip()
        name, args = None, {}
        try:
            payload = json.loads(block)
            if isinstance(payload, dict):
                fn = payload.get("function") if isinstance(payload.get("function"), dict) else payload
                name = fn.get("name")
                args = fn.get("arguments", fn.get("parameters", {}))
                if isinstance(args, str):
                    args = json.loads(args) if args.strip() else {}
        except (json.JSONDecodeError, AttributeError):
            m = _TOOL_FUNCTION_BLOCK_RE.match(block)
            if m:
                fields, remainder = xml_parameter_fields(m.group(2), finished=finished)
                if max_calls is not None and remainder.strip():
                    residue.append(text[region.start:region.end])
                    continue
                name = m.group(1).strip()
                # Decode typed parameters according to the tool's schema.
                props = schemas.get(name.lower(), {})
                args = {key: decode_parameter(value, props.get(key, {}))
                        for key, value in fields}
            else:
                glm = parse_glm_tool_call_block(block, tools, complete=max_calls is not None)
                if glm is not None:
                    name, args = glm
        # a block that is not a call of an offered tool stays text, in either mode; a one-call request's content
        # filter hides tool markup, and the server shows this text only when nothing else would answer
        if not name or str(name).lower() not in known:
            residue.append(text[region.start:region.end])
            continue
        try:
            args = _tool_json_object(args)
            json.dumps(args, allow_nan=False)
        except (ValueError, TypeError):
            residue.append(text[region.start:region.end])
            continue
        calls.append({"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
                      "function": {"name": known[str(name).lower()],
                                   "arguments": json.dumps(args, ensure_ascii=False, separators=(",", ":"))}})
    residue.append(text[cursor:])
    return "".join(residue).strip(), calls or None
