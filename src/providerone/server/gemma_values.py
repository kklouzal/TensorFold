"""Gemma's native tool-value codec; strings are raw between checkpoint sentinel tokens."""
from __future__ import annotations

import json
import logging
from bisect import bisect_right
from dataclasses import replace
import math
import re
from typing import Any

from providerone.server.text import _partial_tag
from providerone.markup_lex import GEMMA_STRING, CALL_MARKS, markup_regions, partial_call_suffix

GEMMA_OPEN, GEMMA_CLOSE = "<|tool_call>", "<tool_call|>"
GEMMA_KEY = re.compile(r"[A-Za-z_][\w.-]*")
THOUGHT_OPEN, THOUGHT_CLOSE = "<|channel>thought", "<channel|>"
# A template's spelling of null in call values: Google's launch template (47b6801b, as AEON ships it) falls through
# to Jinja's Python ``None``; its current template (35b4173c and later) writes JSON ``null``. Discovery selects one.
GEMMA_NULLS = ("None", "null")


def gemma_value(value: Any, *, null: str) -> str:
    """The template's recursive spelling with its ``null`` word; refuse values its delimiters cannot represent."""

    if isinstance(value, str):
        if GEMMA_STRING in value:
            raise ValueError("a Gemma string cannot contain its <|\"|> delimiter")
        return GEMMA_STRING + value + GEMMA_STRING
    if value is None:
        return null
    if type(value) is bool:
        return "true" if value else "false"
    if isinstance(value, dict):
        if any(not isinstance(key, str) or not GEMMA_KEY.fullmatch(key) for key in value):
            raise ValueError("a Gemma object key cannot be written in bare-key call markup")
        return "{" + ",".join(key + ":" + gemma_value(value[key], null=null)
                              for key in sorted(value, key=str.lower)) + "}"
    if isinstance(value, list):
        return "[" + ",".join(gemma_value(item, null=null) for item in value) + "]"
    if type(value) not in (int, float) or isinstance(value, float) and not math.isfinite(value):
        raise ValueError("a Gemma value must be finite JSON data")
    return str(value)


def gemma_json(text: str) -> str:
    """Transcode native Gemma values to JSON, leaving strings uninterpreted.

    Publisher templates spell null as Python None (launch) or JSON null (current,
    passed through) and write object keys bare; this lenient reader accepts either.
    A lexical pass avoids placeholder collisions and replacing None, keys
    or apparent call delimiters within a quoted value. The JSON decoder remains
    responsible for value syntax, nesting and complete-document validation.
    """

    parts, at = [], 0
    decoder = json.JSONDecoder()
    while at < len(text):
        if text.startswith(GEMMA_STRING, at):
            start = at + len(GEMMA_STRING)
            end = text.find(GEMMA_STRING, start)
            if end < 0:
                raise ValueError("unfinished Gemma string")
            parts.append(json.dumps(text[start:end], ensure_ascii=False))
            at = end + len(GEMMA_STRING)
        elif text[at] == '"':
            # Retain the JSON-string spelling already accepted by the lenient
            # parser, without mistaking its contents for bare Gemma tokens.
            value, end = decoder.raw_decode(text, at)
            if not isinstance(value, str):
                raise ValueError("invalid Gemma string")
            parts.append(text[at:end])
            at = end
        elif text[at].isspace() or text[at] in "{}[],:":
            parts.append(text[at])
            at += 1
        else:
            end = at + 1
            while end < len(text) and not text[end].isspace() and text[end] not in "{}[],:":
                end += 1
            word = text[at:end]
            after = end
            while after < len(text) and text[after].isspace():
                after += 1
            if after < len(text) and text[after] == ":" and GEMMA_KEY.fullmatch(word):
                word = json.dumps(word, ensure_ascii=False)
            elif word == "None":
                word = "null"
            parts.append(word)
            at = end
    return "".join(parts)


def hide_gemma_calls(text: str, *, finished: bool) -> str:
    """Hide only lexical native calls, never quoted examples or opaque strings."""
    return _hide_gemma_calls(text, finished)[0]


class GemmaCallHider:
    """``hide_gemma_calls`` of one streamed answer, read a round at a time as ``GemmaThinkingReader`` reads the
    reply: an answer extending the last by text without ``<``, after a settled read, appends it; any other round
    reads the whole answer. Equal to ``hide_gemma_calls`` on every round (tests/test_gemma_thinking_reader.py)."""

    def __init__(self) -> None:
        self._text, self._shown, self._settled = "", "", False

    def __call__(self, text: str, *, finished: bool) -> str:
        last = self._text
        if (self._settled and not finished and len(text) >= len(last) and text.startswith(last)
                and text.find('<', len(last)) < 0):
            shown = self._shown + text[len(last):]
        else:
            shown, self._settled = _hide_gemma_calls(text, finished)
        self._text, self._shown = text, shown
        return shown


def _hide_gemma_calls(text, finished):
    """``hide_gemma_calls``, and whether an extension of ``text`` without ``<`` is shown appended to it (no
    unfinished call or possible marker at the end, ``_settled``; no tail hidden as a call's trailing space)."""
    parts, at = [], 0
    for region in markup_regions(text, finished=finished):
        if region.kind == 'call' and region.opener == GEMMA_OPEN:
            parts.append(text[at:region.start])
            at = region.end
    tail = text[at:]
    protected = markup_regions(tail)
    quoted_tail = bool(protected and protected[-1].end == len(tail) and protected[-1].kind != 'call')
    trailing = bool(at) and GEMMA_CLOSE.startswith(tail.lstrip())     # a call's trailing space: hidden
    if not finished and not quoted_tail:
        if trailing:
            tail = ''
        else:
            held = max(_partial_tag(tail, GEMMA_OPEN), _partial_tag(tail, GEMMA_CLOSE))
            tail = tail[:len(tail) - held]
    parts.append(tail)
    return ''.join(parts), not finished and not trailing and _settled(text)


def prompt_opens_thought(prompt: str) -> bool:
    """Recognize only a trusted generation suffix consisting of a native header.

    Every name (including empty/unknown) is nonfinal in the Gemma template.
    Callers establish the generation-turn boundary; this helper does not infer
    state from history, a thinking flag, or body text following an old opener.
    """
    start = prompt.rfind('<|channel>')
    if start < 0:
        return False
    suffix = prompt[start + len('<|channel>'):]
    if any(marker in suffix for marker in _CONTROL):
        return False
    return re.fullmatch(r'[ \t]*[^\s]*\s*', suffix) is not None


def prompt_ids_open_thought(tok, ids, *, header_tokens: int = 64) -> bool:
    """``prompt_opens_thought`` for a raw (untemplated) token prompt: its last real ``<|channel>`` token is followed
    only by a short header, with no control token after it. Typed text spelling a marker is not a channel."""
    opener = tok.token_to_id('<|channel>')
    if opener is None:
        return False
    tail = []
    for token in reversed(ids):
        if token == opener:
            break
        tail.append(token)
        if len(tail) > header_tokens:
            return False
    else:
        return False
    controls = {tok.token_to_id(marker) for marker in _CONTROL} - {None}
    if any(token in controls for token in tail):
        return False
    return prompt_opens_thought('<|channel>' + tok.decode(tail[::-1], skip_special_tokens=False))


_LOGGER = logging.getLogger(__name__)
_CHANNEL = re.compile(r'<\|channel>|<channel\|>')

_CONTROL = ('<|channel>', '<channel|>', '<|turn>', '<turn|>', '<|think|>')


def _safe_join(parts):
    """Removing reasoning/framing cannot manufacture a new executable call opener."""
    text = ''.join(part[0] for part in parts)
    boundaries, total = [], 0
    for previous, current in zip(parts, parts[1:]):
        total += len(previous[0])
        if previous[2] != current[1]:
            boundaries.append(total)
    if not boundaries:
        return text  # No removed source gap can have manufactured a call opener.
    split = set()
    for region in markup_regions(text):
        if region.kind != 'call':
            continue
        first = bisect_right(boundaries, region.start)
        for boundary in boundaries[first:]:
            if boundary >= region.start + len(region.opener):
                break
            split.add(boundary)
    for boundary in sorted(split, reverse=True):
        text = text[:boundary] + ' ' + text[boundary:]
    return text


def _clean_controls(text, *, finished):
    return _cleaned(text, finished)[0]


def _cleaned(text, finished):
    """``_clean_controls``, and how many characters it held back (a possible marker at the end of the cleaned text,
    which can begin before a removed control marker: ``_split_gemma``'s side check)."""
    parts, at = [], 0
    for region in markup_regions(text):
        plain = text[at:region.start]
        parts.append(_clean_plain(plain))
        parts.append(text[region.start:region.end])
        at = region.end
    parts.append(_clean_plain(text[at:]))
    result = ''.join(parts)
    protected = markup_regions(result)
    opaque_tail = bool(protected and protected[-1].end == len(result))
    if not finished and not opaque_tail:
        held = max((_partial_tag(result, marker) for marker in (*_CONTROL, '</think>', *(o for o, _ in CALL_MARKS))), default=0)
        return result[:len(result) - held], held
    return result, 0


def _clean_plain(text):
    while True:
        before = text
        for marker in _CONTROL:
            start = text.find(marker)
            while start >= 0:
                left, right = text[:start], text[start + len(marker):]
                # A framing boundary must not concatenate unrelated text into
                # a tool opener; separating adjacent non-whitespace is faithful
                # to that boundary rather than creating executable syntax.
                space = ' ' if left and right and not left[-1].isspace() and not right[0].isspace() else ''
                text = left + space + right
                start = text.find(marker)
        if text == before:
            return text


def split_gemma_thinking(text: str, *, finished: bool, opened: bool = False,
                         expect_thinking: bool = False, reasoning_only: bool = False,
                         allow_tool_calls: bool = True, answer_start: int | None = None) -> tuple[str, str]:
    """Route structural channels while preserving genuine quoted tool data.

    Native headers select nonfinal reasoning; only native close or allowed
    tool recovery/known intent selects answer. A foreign Qwen close cannot end
    an active native channel. No named final channel is invented.
    Unknown/empty names and headers in Markdown/ordinary quotes are structural.
    Genuine tool quoted values alone preserve literal channel bytes. Ambiguous
    headers are withheld rather than published then retracted during streaming.
    ``reasoning_only`` is a caller-proved phase, not an invented prompt opener.
    """
    return _split_gemma(text, finished, opened, expect_thinking, reasoning_only, allow_tool_calls, answer_start)[:2]


# Every marker, tag and call opener the lexer, the split and the control cleanup read starts with ``<`` and one of
# these (``<|channel>``, ``</think>``, ``<｜DSML｜...``, ``<tool_call>``, ``<parameter=``, a ``<name:tool_call>``
# namespace ...), and is shorter than ``_MARKER_SPAN`` unless it is a namespace opener. A tail from the last ``<``
# without ``>`` that starts so and is not longer may still become one.
_MARKER_START = re.compile(r'<(?:[|/｜A-Za-z_]|$)')
_MARKER_SPAN = 64


def _settled(text: str, *, calls: bool = True) -> bool:
    """Whether every decision the Gemma split (``_split_gemma``) or its presentation (``_safe_join``,
    ``_clean_controls``) made from ``text`` holds for ``text`` + any extension without ``<``: every marker, tag and
    call opener starts with ``<`` (so the extension holds none), and no other lexical span can change how a marker
    in ``text`` is read (only a call payload keeps marker bytes literal). Not when an unfinished call region ends
    it (its payload reads every later character; ``calls`` False: the caller checked), a possible marker or opener
    prefix ends it, or a control marker ends it (its removal reads the character after it)."""
    if calls:
        regions = markup_regions(text)
        if regions and regions[-1].kind == 'call' and not regions[-1].complete:
            return False
    start = text.rfind('<')
    if start >= 0:
        tail = text[start:]
        if ('>' not in tail and _MARKER_START.match(tail)
                and (len(tail) <= _MARKER_SPAN or partial_call_suffix(tail) == len(tail))):
            return False
    return not text.endswith(_CONTROL)


class GemmaThinkingReader:
    """``split_gemma_thinking`` of one streamed reply, read a round at a time. A round whose text extends the last
    round's by text without ``<`` (no marker, tag or call opener starts there), after a read whose every decision
    such an extension cannot change (``_settled``: the text and the side its end went to), appends them
    to that side (reasoning, answer, or the undecided prefix neither shows yet): O(new text) instead of a lexical
    pass over the whole reply. Any other round (a ``<``, a finished reply, a caller-proved
    ``answer_start``, a text that does not extend the last) reads the whole text. Equal to ``split_gemma_thinking``
    on every round (tests/test_gemma_thinking_reader.py)."""

    def __init__(self, *, opened: bool = False, expect_thinking: bool = False, allow_tool_calls: bool = True):
        self._options = opened, expect_thinking, False, allow_tool_calls
        self._text, self._parts, self._side = "", ("", ""), None

    def __call__(self, text: str, *, finished: bool, answer_start: int | None = None) -> tuple[str, str]:
        side, last = self._side, self._text
        if (side is not None and not finished and answer_start is None and len(text) >= len(last)
                and text.startswith(last) and text.find('<', len(last)) < 0):
            reasoning, answer = self._parts
            if side == 'reason':
                reasoning += text[len(last):]
            elif side == 'answer':
                answer += text[len(last):]
        else:
            reasoning, answer, self._side = _split_gemma(text, finished, *self._options, answer_start)
        self._text, self._parts = text, (reasoning, answer)
        return reasoning, answer


def _split_gemma(text, finished, opened, expect_thinking, reasoning_only, allow_tool_calls, answer_start):
    """``split_gemma_thinking``'s (reasoning, answer), and the side (``'reason'``, ``'answer'``, ``'pending'``) an
    extension of ``text`` without ``<`` would go to with every earlier decision unchanged, or None when such an
    extension could change one (``GemmaThinkingReader``)."""
    if answer_start is not None and (type(answer_start) is not int or not 0 <= answer_start <= len(text)):
        raise ValueError('Gemma answer_start must be a character offset within the current literal text')
    if answer_start is not None and (not allow_tool_calls or reasoning_only):
        raise ValueError('Gemma answer_start requires caller-proved tool intent in an answer-capable phase')
    answer_started = False

    def call_payload(region):
        if region.kind != 'call':
            return None
        raw_body = text[region.payload_start:region.payload_end]
        body = raw_body.lstrip()
        body_start = region.payload_start + len(raw_body) - len(body)
        if not region.complete and not finished:
            repeat, repeat_prefix = body, region.opener
            if region.opener.lower() == '<tool_call>':
                repeat, repeat_prefix = repeat.lower(), repeat_prefix.lower()
            pending_header = not body or repeat_prefix.startswith(repeat)
            if region.opener == GEMMA_OPEN:
                pending_header = (pending_header or 'call:'.startswith(body) or ':'.startswith(body)
                                  or re.fullmatch(r'(?:call)?:[\w.-]*\s*', body) is not None)
            elif region.opener == '<｜DSML｜tool_calls>':
                lead = '<｜DSML｜invoke name="'
                pending_header = (pending_header or lead.startswith(body)
                                  or re.fullmatch(r'<｜DSML｜invoke name="[^"<>]*', body) is not None)
            else:
                pending_header = (pending_header or '<function='.startswith(body.lower())
                                  or re.fullmatch(r'<function=[^<>\s]*', body, re.IGNORECASE) is not None)
            if pending_header:
                # A bare opener can still acquire a wrapped/named payload.
                # Publishing it as thought now would retract on the next delta.
                return region.start, region.end
        if body.startswith(('{', '[')):
            try:
                value, end = json.JSONDecoder().raw_decode(body)
            except ValueError:
                # A partial wrapped call may still acquire its name/arguments;
                # hold it while ambiguous, never retroactively move sent data.
                return (region.start, region.end) if not region.complete and not finished else None
            pending = [value]
            while pending:
                item = pending.pop()
                if isinstance(item, list):
                    pending.extend(item)
                elif isinstance(item, dict):
                    function = item.get('function')
                    named = (function.get('name') or function.get('tool') or function.get('function')
                             if isinstance(function, dict) else
                             item.get('name') or item.get('tool') or function or item.get('call'))
                    if named:
                        return body_start, body_start + end
            return None
        if region.opener == GEMMA_OPEN:
            actual = re.match(r'(?:call)?:[\w.-]+\s*\{', body) is not None
        elif region.opener == '<｜DSML｜tool_calls>':
            actual = re.match(r'<｜DSML｜invoke name="[^"]+">', body) is not None
        else:
            actual = re.match(r'<function=[^>\s]+>', body, re.IGNORECASE) is not None
        return (region.start, region.end) if actual else None

    open_call = False                   # an unfinished call region: its payload reads every later character

    def scan(start):
        nonlocal open_call
        regions = [replace(region, start=region.start + start, end=region.end + start,
                           payload_start=region.payload_start + start, payload_end=region.payload_end + start)
                   for region in markup_regions(text[start:], finished=finished)]
        open_call = open_call or bool(regions and regions[-1].kind == 'call' and not regions[-1].complete)
        # Channel tokens are structural even in ordinary Markdown/JSON quotes.
        # Only genuine tool-frame quoted data keeps these bytes literal.
        protected = []
        for region in regions:
            if region.kind != 'call' or call_payload(region) is None:
                continue
            body = region.payload_start
            for quote in markup_regions(text[body:region.payload_end], finished=finished):
                if quote.kind == 'string':
                    protected.append((body + quote.start, body + quote.end))
        channels = [match.start() for match in _CHANNEL.finditer(text, start)
                    if not any(left <= match.start() < right for left, right in protected)]
        closes = [at for at in channels if text.startswith(THOUGHT_CLOSE, at)]
        return regions, [region.start for region in regions], channels, closes, protected

    regions, region_starts, channels, closes, protected = scan(0)
    unknown, suppressed = set(), False

    def header(start):
        # Horizontal padding belongs to the header; an immediate line break
        # is the empty-name header. Body indentation after a resolved name is
        # framing whitespace, not a reason to leak an undecided name.
        limit = answer_start if answer_start is not None and not answer_started and start <= answer_start else len(text)
        name_start = start
        while name_start < limit and text[name_start] in ' \t':
            name_start += 1
        end = name_start
        while end < limit and not text[end].isspace() and not _CHANNEL.match(text, end):
            end += 1
        if end == len(text) and end != answer_start and not finished:
            return None
        name = text[name_start:end]
        while end < limit and text[end].isspace():
            end += 1
        return name, end

    def unknown_channel(name):
        nonlocal suppressed
        if not finished or name == 'thought' or name in unknown:
            return
        if len(unknown) < 8:
            unknown.add(name)
            _LOGGER.warning('Unknown Gemma channel %r treated as reasoning', name[:80])
        elif not suppressed:
            suppressed = True
            _LOGGER.warning('Further unknown Gemma channel names suppressed')

    reason, answer, pending = [], [], []
    mode = 'reason' if opened or reasoning_only else 'answer'
    native_active = opened
    unframed = expect_thinking and mode == 'answer'
    at = 0
    def emit(piece):
        if reasoning_only or mode == 'reason':
            reason.append((piece, at, at + len(piece)))
        elif unframed:
            pending.append((piece, at, at + len(piece)))
        else:
            answer.append((piece, at, at + len(piece)))
    while at < len(text):
        if answer_start is not None and not answer_started and at == answer_start:
            if unframed:
                reason.extend(pending)
                pending.clear()
            mode, unframed, answer_started = 'answer', False, True
            native_active = False
            # A trusted token boundary starts an independent call phase even
            # when earlier thought prose left Markdown or a quote unfinished.
            regions, region_starts, channels, closes, protected = scan(at)
        index = bisect_right(region_starts, at) - 1
        region = regions[index] if index >= 0 and at < regions[index].end else None
        if region is not None:
            boundary_index = bisect_right(channels, at - 1)
            boundary = channels[boundary_index] if boundary_index < len(channels) else len(text)
            if answer_start is not None and not answer_started and at < answer_start:
                boundary = min(boundary, answer_start)
            if boundary < region.end:
                if boundary > at:
                    emit(text[at:boundary])
                    at = boundary
                    continue
                region = None  # Structural channel beats ordinary quoted/code framing.
        if region is not None:
            if mode == 'reason' and at == region.start:
                payload = call_payload(region)
                close = text.find(THOUGHT_CLOSE, at, region.end)
                while close >= 0 and any(left <= close < right for left, right in protected):
                    close = text.find(THOUGHT_CLOSE, close + len(THOUGHT_CLOSE), region.end)
                if close >= 0:
                    emit(text[at:close])
                    at = close
                    continue
                if payload is None:
                    held = _partial_tag(text[at:region.end], THOUGHT_CLOSE) if not finished else 0
                    emit(text[at:region.end - held])
                    at = region.end
                    if held:
                        break
                    continue
            if region.kind == 'call' and at == region.start and not reasoning_only and (mode != 'answer' or unframed):
                later_close = any(position >= region.end for position in closes)
                if (not later_close and finished and region.complete and allow_tool_calls
                        and (answer_start is None or answer_started)):
                    if pending:
                        reason.extend(pending)
                        pending.clear()
                    mode, unframed = 'answer', False
                    native_active = False  # Existing allowed-tool recovery exited this phase.
                elif not later_close and not finished and (answer_start is None or answer_started):
                    # A later real thought close can still make this a mention.
                    break
            emit(text[at:region.end])
            at = region.end
            continue
        if text.startswith('<|channel>', at):
            parsed = header(at + len('<|channel>'))
            if parsed is None:
                break  # Hold the entire undecided header, including its name.
            name, body = parsed
            unknown_channel(name)
            if mode == 'answer' and pending:
                answer.extend(pending)
                pending.clear()
            mode, unframed = 'reason', False
            native_active = True
            at = body
            continue
        if text.startswith(THOUGHT_CLOSE, at):
            if unframed:
                # A requested mode is not proof the prompt opened a channel.
                # Without an actual opener this is stray framing, not authority
                # to move previously visible/ordinary text into reasoning.
                answer.extend(pending)
                pending.clear()
            mode, unframed = ('reason' if reasoning_only else 'answer'), False
            native_active = False
            at += len(THOUGHT_CLOSE)
            while at < len(text) and text[at] in '\r\n':
                at += 1
            # Thought Markdown/quotes do not carry into the answer's own
            # independent lexical phase after a real native close.
            regions, region_starts, channels, closes, protected = scan(at)
            continue
        if not native_active and text.startswith('</think>', at):
            line = text.rfind('\n', 0, at) + 1
            end = text.find('\n', at)
            complete_line = end >= 0 or finished
            end = len(text) if end < 0 else end
            if complete_line and text[line:end].strip() == '</think>':
                if unframed:
                    reason.extend(pending)
                    pending.clear()
                mode, unframed = ('reason' if reasoning_only else 'answer'), False
                at = end + (1 if end < len(text) else 0)
                continue
            if not complete_line and text[line:end].strip() == '</think>':
                break
        if text.startswith('<|think|>', at):
            if mode == 'answer' and pending:
                answer.extend(pending)
                pending.clear()
            mode, unframed = 'reason', False
            at += len('<|think|>')
            continue
        marker = next((marker for marker in ('<|turn>', '<turn|>') if text.startswith(marker, at)), None)
        if marker is not None:
            at += len(marker)
            continue
        # Ordinary source characters share one mode until a control opener,
        # lexical region or trusted answer boundary. Coalescing adjacent source
        # spans preserves every discontinuity used by _safe_join below.
        stop = text.find('<', at + 1)
        stop = len(text) if stop < 0 else stop
        if index + 1 < len(region_starts):
            stop = min(stop, region_starts[index + 1])
        if answer_start is not None and not answer_started and at < answer_start:
            stop = min(stop, answer_start)
        emit(text[at:stop])
        at = stop
    if answer_start is not None and not answer_started and at == answer_start:
        if unframed:
            reason.extend(pending)
            pending.clear()
        mode, unframed, answer_started = 'answer', False, True
        native_active = False
    if finished and pending:
        (reason if reasoning_only else answer).extend(pending)
    def presentation(parts):
        joined = _safe_join(parts)
        if not finished and parts:
            # Markdown/ordinary quotes do not expose partial channel tokens.
            # A genuine tool string remains byte-for-byte data at every cut.
            held = max(_partial_tag(joined, '<|channel>'), _partial_tag(joined, THOUGHT_CLOSE))
            end = parts[-1][2]
            if held and not any(left <= end - held < right for left, right in protected):
                return (*_cleaned(joined[:-held], finished), joined)
        return (*_cleaned(joined, finished), joined)

    r, r_held, r_joined = presentation(reason)
    a, a_held, a_joined = ('', 0, '') if reasoning_only else presentation(answer)
    side = None
    if not finished and answer_start is None and not open_call and at == len(text):
        last = max((parts[-1][2] for parts in (reason, answer, pending) if parts), default=-1)
        if last == len(text) and _settled(text, calls=False):
            side = 'reason' if reasoning_only or mode == 'reason' else 'pending' if unframed else 'answer'
            if side != 'pending':
                # the cleaned text, nothing held: removing a control marker can join a possible marker that neither
                # ``joined`` nor ``shown`` ends with (``<｜DSML｜`` + ``<|turn>`` + `` call``)
                shown, held, joined = (r, r_held, r_joined) if side == 'reason' else (a, a_held, a_joined)
                if held or not (_settled(joined) and _settled(shown)):
                    side = None
    return r, a, side


class GemmaJSONStream:
    """An incremental lexical transcoder; buffers only an incomplete token/string delimiter.

    ``null`` is the captured template's null word (one of ``GEMMA_NULLS``); the other word is refused.
    """
    def __init__(self, *, null: str):
        if null not in GEMMA_NULLS:
            raise ValueError(f"a Gemma null word is one of {GEMMA_NULLS}")
        self.pending, self.quoted, self.null = "", False, null

    def feed(self, text: str, *, finished=False) -> str:
        self.pending += text
        out, at = [], 0
        while at < len(self.pending):
            if self.quoted:
                end = self.pending.find(GEMMA_STRING, at)
                upto = end if end >= 0 else len(self.pending) - _partial_tag(self.pending[at:], GEMMA_STRING)
                out.append(json.dumps(self.pending[at:upto], ensure_ascii=False)[1:-1])
                at = upto
                if end < 0:
                    break
                out.append('"')
                self.quoted = False
                at += len(GEMMA_STRING)
            elif self.pending.startswith(GEMMA_STRING, at):
                self.quoted = True
                out.append('"')
                at += len(GEMMA_STRING)
            elif GEMMA_STRING.startswith(self.pending[at:]):
                break
            elif self.pending[at].isspace() or self.pending[at] in "{}[],:":
                out.append(self.pending[at])
                at += 1
            else:
                end = at + 1
                while end < len(self.pending) and not self.pending[end].isspace() and self.pending[end] not in "{}[],:":
                    end += 1
                after = end
                while after < len(self.pending) and self.pending[after].isspace():
                    after += 1
                if after == len(self.pending) and not finished:
                    break
                word = self.pending[at:end]
                if after < len(self.pending) and self.pending[after] == ":" and GEMMA_KEY.fullmatch(word):
                    word = json.dumps(word, ensure_ascii=False)
                elif word == self.null:
                    word = "null"
                elif word in GEMMA_NULLS:
                    raise ValueError(f"Gemma's captured template spells null as {self.null}")
                out.append(word)
                at = end
        self.pending = self.pending[at:]
        if finished and (self.pending or self.quoted):
            raise ValueError("unfinished Gemma value")
        return "".join(out)
