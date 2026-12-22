"""Strings with length bounds in a reply's grammar: xgrammar follows the text, this module counts it.

A context-free grammar that counts (``server.strict_grammar.string_length``) puts every character in a rule of its own.
xgrammar caches a rule's token mask only for tokens that end inside the rule, so there it checks nearly the whole
vocabulary for every mask: 0.4 s for a JSON string and 16 s for a raw DSML tool value (DeepSeek-V4.1's 129280 tokens,
one CPU core, 2026-12-22), while every other stream of the server waits. Here the grammar leaves the string free, its
masks stay cached (0.03 ms), and ``Matcher`` counts the characters and drops the tokens that break the bounds.

``json_string`` and ``raw_text`` write such strings. Each also offers one end that no reply can take, the string's own
end followed by ``MARK`` and the bounds: a matcher that accepts this end is inside that string, which is how ``Matcher``
finds where a string opens and what bounds it has. All the readings of a reply that are open at a counted string must
have the same bounds there (branches of an ``anyOf`` can differ): the writer keeps ``string_length`` for the others.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

MARK = b"\x01"            # not in any JSON text; free text may hold it, but never right after a counted string's end
ROOM = 32                 # a string with more room than this admits every plain token of up to this many characters

# the colon ends xgrammar's hexadecimal escape; a quote after a blank opens a literal, so no literal's text holds this
_JSON = re.compile(r' "\\"\\x01:([0-9]+),([0-9]*);"')
_RAW = re.compile(r"\x01:([0-9]+),([0-9]*),([0-9]+);\Z")


def json_string(low: int, high: int | None, *, null: bool = False) -> str:
    """EBNF of a JSON string (or null) of ``low`` to ``high`` characters, the characters left to ``Matcher``."""

    end = f'"\\"\\x01:{low},{"" if high is None else high};"'
    return ("root ::= " + ('"null" | ' if null else "") + '"\\"" text\n'
            # one right-recursive rule: xgrammar's cached masks then cover every token inside the string
            f'text ::= "\\"" | [^"\\\\\\x00-\\x1f] text | "\\\\" escape text | {end}\n'
            'escape ::= ["\\\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]')


def raw_text(low: int, high: int | None, exclude: str, opener: str, end: str) -> dict[str, Any]:
    """The structural-tag format of ``low`` to ``high`` raw characters without ``exclude``, the characters left to
    ``Matcher``. ``opener`` is the (ASCII) character before the text and ``end`` what follows it: ``exclude``, or a
    longer text that ends with it. A grammar has one ``end`` for each ``opener``."""

    assert end[0] not in end[1:], "Matcher does not follow a delimiter that can overlap itself"
    text = {"type": "any_text", "excludes": [exclude]}
    mark = f'{end}{MARK.decode()}:{low},{"" if high is None else high},{ord(opener)};'
    return {"type": "or", "elements": [text, {"type": "sequence", "elements": [
        text, {"type": "const_string", "value": mark}]}]}


@dataclass(frozen=True)
class Bound:
    """One kind of counted string in a grammar."""

    low: int
    high: float                     # inf: no upper bound
    end: bytes                      # what ends it: a quote (JSON), or a raw value's delimiter
    opener: bytes                   # the byte before its first character
    mark: bytes                     # the end no reply can take
    heads: tuple[int, ...] = ()     # raw: characters begun in the delimiter's first n bytes

    @property
    def json(self) -> bool:
        return self.end == b'"'


def _json_bounds(ebnf: str) -> list[Bound]:
    return [Bound(int(low), int(high) if high else float("inf"), b'"', b'"', b'"' + MARK + f":{low},{high};".encode())
            for low, high in _JSON.findall(ebnf)]


def bounds(text: str, *, tag: bool) -> tuple[Bound, ...]:
    """The counted strings of a grammar (EBNF), or of a structural ``tag`` (JSON): there only ``raw_text``'s own
    formats and embedded grammars count, never a request's literals or schemas that look like them."""

    if "\\x01:" not in text and "\\u0001:" not in text:
        return ()
    if not tag:
        return tuple(dict.fromkeys(_json_bounds(text)))
    found: dict[Bound, None] = {}
    stack = [json.loads(text)]
    while stack:
        node = stack.pop()
        if isinstance(node, list):
            stack.extend(node)
            continue
        if not isinstance(node, dict) or node.get("type") == "json_schema":        # a schema's annotations are any data
            continue
        stack.extend(node.values())
        if node.get("type") == "grammar" and isinstance(node.get("grammar"), str):
            found.update(dict.fromkeys(_json_bounds(node["grammar"])))
        match node:
            case {"type": "or", "elements": [{"type": "any_text"} as own, {"type": "sequence", "elements": [
                    {"type": "any_text"} as same, {"type": "const_string", "value": str(value)}]}]} if own == same:
                if (hit := _RAW.search(value)) is None:
                    continue
                low, high, opener = hit.groups()
                end, heads = value[:hit.start()].encode(), [0]
                for byte in end:
                    heads.append(heads[-1] + (byte & 0xC0 != 0x80))
                found[Bound(int(low), int(high) if high else float("inf"), end, bytes([int(opener)]), value.encode(),
                            tuple(heads))] = None
    return tuple(found)


def _due(byte: int) -> tuple[int, int, int] | None:
    """After a character's first UTF-8 byte: how many bytes are due, and the range of the next (surrogates pass, as in
    xgrammar's own character classes). None: not a first byte."""

    if byte < 0x80:
        return 0, 0, 0
    if 0xC2 <= byte < 0xF5:
        return 1 + (byte >= 0xE0) + (byte >= 0xF0), {0xE0: 0xA0, 0xF0: 0x90}.get(byte, 0x80), (
            0x8F if byte == 0xF4 else 0xBF)
    return None


def _utf8(data: bytes, due: tuple[int, int, int] = (0, 0, 0)) -> tuple[int, int, int] | None:
    """What is ``due`` after ``data``, which may end inside a character; None when it is not UTF-8."""

    for byte in data:
        more, least, most = due
        due = _due(byte) if not more else (more - 1, 0x80, 0xBF) if least <= byte <= most else None
        if due is None:
            return None
    return due


def _characters(data: bytes) -> int:
    return sum(byte & 0xC0 != 0x80 for byte in data)


class Vocabulary:
    """What counting needs of each token: its bytes, and how many characters it begins. Its later lookups
    (``holding``, ``opening``, ``ending``) are kept, and belong to ``Counted``'s construction under the compiler's lock;
    the decoding thread reads the arrays only."""

    def __init__(self, decoded, silent=()) -> None:
        """``decoded``: every token's text (str or bytes); ``silent``: the tokens a matcher reads as a signal, not as
        text (its stop tokens)."""

        import numpy as np

        self.data = [t if isinstance(t, bytes) else t.encode() for t in decoded]
        for t in silent:
            if 0 <= t < len(self.data):
                self.data[t] = b""
        self.words = (len(self.data) + 31) // 32
        sizes = np.fromiter(map(len, self.data), np.int64, len(self.data))
        lead = np.concatenate(([0], np.cumsum(np.frombuffer(b"".join(self.data), np.uint8) & 0xC0 != 0x80)))
        ends = np.cumsum(sizes)
        self.chars = lead[ends] - lead[ends - sizes]
        self.long = np.flatnonzero(self.chars > ROOM)
        # row n: at most n characters; the last ones are for tokens that begin inside an escape
        self.fits = np.stack([self.packed(self.chars <= n) for n in range(ROOM + 5)])
        self._holding: dict[bytes, Any] = {}
        self._opening: dict[tuple[bytes, bytes], tuple[Any, ...]] = {}
        self._ending: dict[bytes, tuple[Any, ...]] = {}
        self.marks, self.quotes = self.holding(MARK), self.holding(b'"')
        # a closing quote and what must be checked after it: ``MARK``, or another string (a raw one opens past a ">")
        self.requotes = np.array([t for t in self.quotes.tolist() if self.data[t].count(b'"') > 1
                                  or MARK in self.data[t] or b">" in self.data[t]], np.int64)
        # a backslash and no quote: such a token may hold fewer characters than it shows
        self.escapes = np.setdiff1d(self.holding(b"\\"), self.quotes)
        self.hexadecimal = np.array([i for i, t in enumerate(self.data) if t[:1] == b"u"], np.int64)
        # xgrammar's free text takes any bytes; a raw value must be UTF-8 to have a length
        broken = [i for i, t in enumerate(self.data) if not t.isascii() and _utf8(t) is None]
        utf8 = np.ones(len(self.data), bool)
        utf8[broken] = False
        self.utf8 = self.packed(utf8)
        self.inner = np.array([i for i, t in enumerate(self.data) if t[:1] and 0x80 <= t[0] < 0xC0], np.int64)
        self.inner_mask = self.packed(self.inner)

    def holding(self, byte: bytes):
        """The tokens that hold ``byte``, ascending."""

        import numpy as np

        if byte not in self._holding:
            self._holding[byte] = np.array([i for i, t in enumerate(self.data) if byte in t], np.int64)
        return self._holding[byte]

    def packed(self, chosen):
        """The ``chosen`` tokens (their numbers, or a flag for each token) as one row of xgrammar's int32 mask."""

        import numpy as np

        flags = np.zeros(self.words * 32, np.uint8)
        flags[:len(self.data)][chosen] = 1
        return np.packbits(flags, bitorder="little").view(np.int32)

    def opening(self, bound: Bound):
        """The tokens that may open such a string and break its bounds themselves."""

        import numpy as np

        key = bound.opener, bound.end
        if key not in self._opening:
            ids = self.holding(bound.opener)
            rests = [self.data[t].partition(bound.opener)[2] for t in ids.tolist()]
            self._opening[key] = (ids, np.array([_characters(r) for r in rests], np.int64),
                                  np.array([bound.end in r for r in rests], bool),
                                  np.array([not bound.json and _utf8(r) is None for r in rests], bool))
        ids, after, ends, broken = self._opening[key]
        return ids[(after > bound.high) | broken | (ends if bound.low else False)]

    def ending(self, end: bytes):
        """For each number of the delimiter ``end``'s bytes that a raw value may end with (0 to all but the last): the
        tokens that leave the value inside the delimiter or complete it, those that complete it, and those of them
        with more text that a matcher must check (``MARK``, or anything that can open another string)."""

        import numpy as np

        if end not in self._ending:
            first: dict[int, list[int]] = {}
            for i, t in enumerate(self.data):
                if t and t[0] in end:
                    first.setdefault(t[0], []).append(i)
            begin = [i for i in self.holding(end[:1]).tolist()
                     if end.startswith(self.data[i][self.data[i].rfind(end[:1]):])]
            whole = {i: self.data[i].partition(end)[2] for i in self.holding(end[:1]).tolist() if end in self.data[i]}
            found = []
            for n in range(len(end)):
                rest = end[n:]
                near = first.get(rest[0], ())
                done = whole | {i: self.data[i][len(rest):] for i in near if self.data[i].startswith(rest)}
                on = [i for i in near if rest.startswith(self.data[i])] if n else []
                found.append(tuple(np.unique(np.array(ids, np.int64)) for ids in (
                    [*begin, *on, *done], [*done], [i for i, tail in done.items() if tail])))
            self._ending[end] = tuple(found)
        return self._ending[end]


class Counted:
    """A compiled grammar with counted strings."""

    def __init__(self, compiled, found: tuple[Bound, ...], vocabulary: Vocabulary) -> None:
        import numpy as np

        self.compiled, self.bounds, self.vocabulary = compiled, found, vocabulary
        self.openers = {b.opener: b.end for b in found}
        self.endings = {b.end: vocabulary.ending(b.end) for b in found if not b.json}
        self.opening = np.unique(np.concatenate([vocabulary.marks, *map(vocabulary.opening, found)]))
        # Free text ends with a tag, and every tag here with a word and ">" (<tool_call>, </parameter>): only a token
        # that holds this and an opener after it can lead from free text into a counted string
        tag = re.compile(rb"(?:\A|[a-z])>.*[" + b"".join(map(re.escape, sorted(self.openers))) + rb"]", re.DOTALL)
        self.leaving = np.array([t for t in self.opening.tolist() if tag.search(vocabulary.data[t])], np.int64)


@dataclass(frozen=True, slots=True)
class _Inside:
    """A place in a counted string: ``count`` characters so far."""

    bound: Bound
    count: int = 0
    escape: bytes = b""       # JSON: an unfinished escape, counted from its backslash on unless ``high``
    high: bool = False        # JSON: a high surrogate escape came last; a low one right after it adds no character
    matched: int = 0          # raw: how many of the delimiter's bytes the text ends with
    due: tuple[int, int, int] = (0, 0, 0)      # raw: the rest of an unfinished character (``_due``)


_ENDED = _Inside(Bound(0, 0, b"", b"", b""))      # right after a counted string: the only place its mark could follow


def _walk(at: _Inside, data: bytes, i: int):
    """``at`` moved over ``data`` from byte ``i``: (the new place, _ENDED past the string's end, or None when the
    bounds break; the next byte)."""

    return (_json_walk if at.bound.json else _raw_walk)(at, data, i)


def _json_walk(at: _Inside, data: bytes, i: int):
    low, high = at.bound.low, at.bound.high
    count, escape, surrogate = at.count, at.escape, at.high
    while i < len(data):
        c = data[i]
        i += 1
        if escape:
            if len(escape) > 1 and c not in b"0123456789abcdefABCDEF":
                return None, i                                      # the grammar refuses it too
            escape += bytes((c,))
            if len(escape) == 2 and c != 0x75:                      # a one-letter escape
                count += surrogate
                escape, surrogate = b"", False
            elif len(escape) == 6:
                value = int(escape[2:], 16)
                count += surrogate and not 0xDC00 <= value <= 0xDFFF
                escape, surrogate = b"", 0xD800 <= value <= 0xDBFF
            elif surrogate and count >= high and (len(escape) == 3 and c not in b"dD"
                                                  or len(escape) == 4 and c not in b"cdefCDEF"):
                return None, i                                      # only a low surrogate still fits
        elif c == 0x5C:
            count += not surrogate
            escape = b"\\"
        elif c == 0x22:
            return (_ENDED if count >= low else None), i
        else:
            count += c & 0xC0 != 0x80
            surrogate = False
        if count > high:
            return None, i
    return _Inside(at.bound, count, escape, surrogate), i


def _raw_walk(at: _Inside, data: bytes, i: int):
    b, count, matched, due = at.bound, at.count, at.matched, at.due
    while i < len(data):
        c = data[i]
        due = _utf8(data[i:i + 1], due)
        i += 1
        if due is None:
            return None, i
        count += c & 0xC0 != 0x80
        matched = matched + 1 if matched and c == b.end[matched] else int(c == b.end[0])
        text = count - b.heads[matched]                             # the value, if the delimiter has begun
        if matched == len(b.end):
            return (_ENDED if b.low <= text <= b.high else None), i
        if count > b.high and not (matched and b.low <= text <= b.high):
            return None, i
    return _Inside(b, count, matched=matched, due=due), i


class Matcher:
    """xgrammar's ``GrammarMatcher`` of a ``Counted`` grammar, with the bounds enforced."""

    def __init__(self, xgr, counted: Counted) -> None:
        self.m, self.counted = xgr.GrammarMatcher(counted.compiled), counted
        self.at: _Inside | None = None
        self._past: list[tuple[_Inside | None, int]] = []       # before each accepted unit: the place; and m's steps

    def is_terminated(self) -> bool:
        return self.m.is_terminated()

    def is_completed(self) -> bool:
        return self.m.is_completed()

    def rollback(self, units: int = 1) -> None:
        for _ in range(units):
            self.at, steps = self._past.pop()
            self.m.rollback(steps)

    def accept_token(self, token: int) -> bool:
        data = self.counted.vocabulary.data
        return self._accept(data[token] if 0 <= token < len(data) else b"", self.m.accept_token, token)

    def accept_string(self, text: str | bytes) -> bool:
        data = text.encode() if isinstance(text, str) else text
        return self._accept(data, self.m.accept_string, data)

    def _accept(self, data: bytes, accept, unit) -> bool:
        start, at, i = self.at, None, 0
        if start is not None:
            if start is not _ENDED:
                at, i = _walk(start, data, 0)
                if at is None:
                    return False
                if at is _ENDED and i < len(data):
                    at = None                                       # what follows the string is in this unit too
            if at is None and data.startswith(MARK, i):
                return False                                        # the end no reply can take
        if not accept(unit):                                        # the token itself: a special one is not its text
            return False
        steps = 1
        if at is None and any(opener in data[i:] for opener in self.counted.openers):
            self.m.rollback(1)
            at, steps = self._outside(data, i)
            if not steps:
                return False
        self._past.append((start, steps))
        self.at = at
        return True

    def _outside(self, data: bytes, i: int):
        """Accept ``data``, whose bytes from ``i`` on may open counted strings: (the place after it, m's steps; 0:
        refused)."""

        m, steps, fed, at = self.m, 0, 0, None
        while (j := min((k for o in self.counted.openers if (k := data.find(o, i)) >= 0), default=-1)) >= 0:
            if not m.accept_string(data[fed:j + 1]):
                break
            steps, fed, i = steps + 1, j + 1, j + 1
            bound = self._opened(data[j:j + 1])
            if bound is None:
                continue
            at, i = _walk(_Inside(bound), data, i)
            if at is None or data.startswith(MARK, i):
                break
            if at is not _ENDED or i == len(data):
                j = -1
                break
            at = None                                               # it ended inside the unit: look on
        if j < 0:
            if fed == len(data):
                return at, steps
            if m.accept_string(data[fed:]):
                return at, steps + 1
        if steps:
            m.rollback(steps)
        return None, 0

    def _opened(self, opener: bytes) -> Bound | None:
        """The counted string that begins here, right after ``opener``."""

        marked = self.counted.openers[opener] + MARK
        if not self._takes(marked) or self._takes(marked + b"!"):               # free text takes any mark
            return None
        return next((b for b in self.counted.bounds if b.opener == opener and self._takes(b.mark)), None)

    def _takes(self, text: bytes) -> bool:
        if not self.m.accept_string(text):
            return False
        self.m.rollback(1)
        return True

    def fill_next_token_bitmask(self, bits, index: int = 0) -> None:
        """The tokens the grammar and the bounds admit next, as xgrammar's mask words in ``bits[index]``."""

        import numpy as np

        c, at = self.counted, self.at
        v = c.vocabulary
        self.m.fill_next_token_bitmask(bits, index)
        row = bits[index]
        if at is None or at is _ENDED:
            self._check(row, c.leaving if self._takes(MARK + b"!") else c.opening)
            return
        b, room = at.bound, at.bound.high - at.count
        over = v.long[v.chars[v.long] > room]                       # looked at only while room > ROOM
        if b.json:
            if room > ROOM:
                self._check(row, v.requotes if at.count >= b.low else v.quotes, over)
            elif not at.escape:
                self._limit(row, int(room), v.quotes)
            elif not at.high or len(at.escape) == 1:
                # the rest of the escape was counted with its backslash, but not yet after a high surrogate
                rest = 0 if at.high else 1 if len(at.escape) == 1 else 6 - len(at.escape)
                self._limit(row, int(room) + rest, v.quotes, v.hexadecimal)
            else:                             # rare: hexadecimal digits that make a low surrogate, or one more character
                self._check(row, np.flatnonzero(np.unpackbits(row.view(np.uint8), bitorder="little")))
            return
        if at.due[0]:
            row &= v.inner_mask
            self._check(row, v.inner)
            return
        row &= v.utf8
        ending, done, more = c.endings[b.end][at.matched]
        if at.count - b.heads[at.matched] >= b.low:
            done = more                                             # the value may end here
        if room <= ROOM:
            over = ending[v.chars[ending] > room]                   # beyond the bound only inside the delimiter
            row &= v.fits[int(room)] | v.packed(over) if room >= 0 else v.packed(over)
        self._check(row, done, over)

    def _limit(self, row, room: int, *ids) -> None:
        """Keep the tokens of at most ``room`` characters, and of the ``ids`` and the longer tokens with escapes those
        that fit."""

        import numpy as np

        v = self.counted.vocabulary
        some = np.concatenate([*ids, v.escapes[v.chars[v.escapes] > room]])
        row &= v.fits[room] | v.packed(some)
        self._check(row, some)

    def _fits(self, token: int) -> bool:
        """Whether the bounds admit a ``token`` that the grammar admits."""

        if self.at is not None and self.at is not _ENDED:
            data = self.counted.vocabulary.data[token]
            at, i = _walk(self.at, data, 0)
            if at is None or at is not _ENDED or i == len(data):
                return at is not None
        if not self.accept_token(token):
            return False
        self.rollback()
        return True

    def _check(self, row, *ids) -> None:
        """Clear the ``ids`` that ``row`` admits and the bounds do not."""

        import numpy as np

        words = row.view(np.uint32)
        for some in ids:
            if not len(some):
                continue
            for t in some[(words[some >> 5] >> (some & 31).astype(np.uint32)) & 1 != 0].tolist():
                if not self._fits(t):
                    words[t >> 5] &= np.uint32(0xFFFFFFFF ^ (1 << (t & 31)))


__all__ = ["Bound", "Counted", "Matcher", "Vocabulary", "bounds", "json_string", "raw_text"]
