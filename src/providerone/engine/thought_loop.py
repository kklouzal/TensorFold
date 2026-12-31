"""The thinking loop guard's detector: whether a reply's thought has started repeating itself.

The thought's text is read a unit at a time. A line shorter than ``chunk_tokens`` tokens is one unit. A longer line
(text with no newline, such as a paragraph looping on itself) is cut into chunks at content-defined anchors, so a loop
without newlines still repeats whole units, with its own period (below). Each unit is normalized (lower case, no list
marker, punctuation as spaces, whitespace collapsed); units that normalize to nothing are skipped. Only the last
``window`` units count: loops repeat densely, while a long legitimate thought repeats lines far apart. The detector
fires when, inside the window,

* one unit of at least ``min_chars`` normalized characters has been seen ``single_repeats`` times (rule ``single``),
* two consecutive units (together at least ``min_chars``) ``pair_repeats`` times (``pair``), or
* three consecutive units (together at least ``min_chars``) ``triple_repeats`` times (``triple``).

A looped block of three or more units meets ``triple`` on its third copy, as soon as its first three units come
round again, provided the window still holds the first copy's first three units: blocks up to
``(window - 3) // 2`` units (510 with the default 1,024-unit window, about 5-6K tokens of typical reasoning text) are
caught, while counting only inside that recent window keeps lines repeated far apart in a very long thought (100K
tokens) from adding up. A key counts while its first unit is inside the window.

Anchors (winnowing): each position of a long line has the hash of the ``anchor_tokens`` token ids ending there; of
every ``anchor_window`` consecutive positions, the rightmost one with the smallest hash is an anchor, and a cut falls
after it. A chunk is cut at the first anchor at least ``min_chunk_tokens`` tokens after its start; every
``anchor_window`` positions hold an anchor, and the configuration keeps that window within the span from
``min_chunk_tokens`` to ``chunk_tokens``, so every chunk ends at an anchor by ``chunk_tokens`` tokens. Anchors
depend only on the token ids around them, so text repeating with a period of ``p`` tokens has anchors repeating with
period ``p``, and its chunks repeat with it: one chunk per period (of distinct k-grams) when ``min_chunk_tokens <= p
<= anchor_window``, the fewest whole periods of at least ``min_chunk_tokens`` tokens when ``p`` is shorter (so even a
one-token loop makes units that count), and, when ``p`` is longer, a few chunks a period that settle into repeating
every period (tests/test_thought_loop.py checks every period up to 120 tokens). Token-id k-gram hashes are integer
tuple hashes, which are not salted: the same ids always cut the same way.

Cost: O(1) amortized per token (one cached newline lookup and an append; on a long line, one k-gram hash and a
monotonic-deque step); each completed unit is decoded once, normalized in time linear in its text, and updates at
most three table entries. Memory is bounded by the window, plus fewer than ``chunk_tokens`` pending tokens. Unit
hashes are Python's string hashes (per-process salt): nothing is kept beyond a reply.

The thresholds were calibrated offline on Gemma 4 roleplay thoughts only (docs/api.md, "Thinking loop guard").
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields

RULES = ("single", "pair", "triple")

_MARKER = re.compile(r"^\s*(?:[-*•>]+|\d+[.)])\s*")
_NON_WORD = re.compile(r"[^\w\s]")


@dataclass(frozen=True, slots=True)
class LoopGuardConfig:
    """The detector's thresholds (module docstring)."""

    chunk_tokens: int = 64          # the longest unit; a longer line is cut at anchors
    min_chunk_tokens: int = 8       # the shortest chunk of a long line (a one-token loop still makes 20-character units)
    anchor_tokens: int = 4          # the token k-gram an anchor's hash covers
    anchor_window: int = 32         # every anchor_window positions hold an anchor (the rightmost smallest hash)
    window: int = 1024      # three copies of a looped block must fit: blocks up to 510 units are caught
    min_chars: int = 20
    single_repeats: int = 5
    pair_repeats: int = 4
    triple_repeats: int = 3

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) is not int or value < 1:
                raise ValueError(f"LoopGuardConfig.{field.name} must be a positive integer")
        # an anchor in every anchor_window positions must fall from min_chunk_tokens to chunk_tokens after a chunk's
        # start, so every chunk of a long line ends at an anchor and stays within chunk_tokens (ThoughtLoop._cut)
        if self.anchor_window > self.chunk_tokens - self.min_chunk_tokens + 1 or self.anchor_tokens > self.chunk_tokens:
            raise ValueError("LoopGuardConfig needs anchor_window <= chunk_tokens - min_chunk_tokens + 1 and "
                             "anchor_tokens <= chunk_tokens")


DEFAULT = LoopGuardConfig()


def normalize(text: str) -> str:
    """A unit's comparable form: lower case, no leading list marker, punctuation as spaces, whitespace collapsed."""

    return " ".join(_NON_WORD.sub(" ", _MARKER.sub("", text.lower(), count=1)).split())


class NewlineTokens:
    """Which token ids decode to text holding a newline, each id decoded once. One server shares it across replies:
    entries are immutable booleans bounded by the vocabulary, so concurrent first lookups only repeat a decode.
    ``decode`` is the tokenizer's, for the replies' detectors to decode their units with the same tokenizer."""

    def __init__(self, decode: Callable[[Sequence[int]], str]) -> None:
        self.decode, self._known = decode, {}

    def __call__(self, token: int) -> bool:
        known = self._known.get(token)
        if known is None:
            known = self._known[token] = "\n" in self.decode([token])
        return known


class _Unit:
    __slots__ = ("hash", "keys", "length")

    def __init__(self, digest: int, length: int, keys: list) -> None:
        # keys: the 1-, 2- and 3-unit window keys counted when this unit arrived (None: too short to count)
        self.hash, self.length, self.keys = digest, length, keys


class ThoughtLoop:
    """One reply's detector: ``feed`` each committed token of the thought, in order; it returns the rule that fired
    (``RULES``), then keeps returning it, else None. ``decode`` turns ids into text; ``newline`` says whether one
    id's text holds a newline (``NewlineTokens``)."""

    def __init__(self, decode: Callable[[Sequence[int]], str], newline: Callable[[int], bool],
                 config: LoopGuardConfig = DEFAULT) -> None:
        self.config = config
        self._decode, self._newline = decode, newline
        self._ids: list[int] = []        # the open unit's ids: the current line's from position _start on
        self._carry = ""                 # its text before them: what followed a newline token's last newline
        self._start = 0                  # the line position of _ids[0]
        self._long = False               # the line reached chunk_tokens: it is cut at anchors
        self._gram: deque[int] = deque(maxlen=config.anchor_tokens)    # the long line's last ids
        self._minima: deque[tuple[int, int]] = deque()   # (hash, position): increasing hashes, the front the window's
        self._anchors: deque[int] = deque()              # announced cut positions (after an anchor) not yet used
        self._announced = 0              # the last cut position announced on this line
        self._units: deque[_Unit] = deque()
        self._counts: dict = {}          # window key -> occurrences inside the window
        self.rule: str | None = None

    def feed(self, token: int) -> str | None:
        if self.rule is not None:
            return self.rule
        token = int(token)
        if self._newline(token):         # the line's rest (shorter than chunk_tokens) is its last unit
            parts = (self._carry + self._decode([*self._ids, token])).split("\n")
            self._carry = parts.pop()
            for part in parts:
                if self._unit(part):
                    break
            self._ids.clear()
            self._start, self._long, self._announced = 0, False, 0
            self._gram.clear()
            self._minima.clear()
            self._anchors.clear()
            return self.rule
        self._ids.append(token)
        if self._long:
            self._anchor(self._start + len(self._ids) - 1, token)
            self._cut()
        elif len(self._ids) >= self.config.chunk_tokens:   # an ordinary line stays whole; this one is cut at anchors
            self._long = True
            for position, earlier in enumerate(self._ids):
                self._anchor(position, earlier)
            self._cut()
        return self.rule

    def _anchor(self, position: int, token: int) -> None:
        """Take the long line's token at ``position``: winnowing over its k-gram hashes announces each new anchor (the
        rightmost smallest hash of the last ``anchor_window`` positions) as a cut after it."""

        gram, minima = self._gram, self._minima
        gram.append(token)
        if len(gram) < gram.maxlen:
            return
        digest = hash(tuple(gram))       # an int tuple's hash: not salted
        while minima and minima[-1][0] >= digest:      # ties: the rightmost position wins
            minima.pop()
        minima.append((digest, position))
        if minima[0][1] <= position - self.config.anchor_window:
            minima.popleft()
        cut = minima[0][1] + 1
        if cut > self._announced:
            self._announced = cut
            self._anchors.append(cut)

    def _cut(self) -> None:
        """Emit the long line's chunks decided so far: each ends at the first anchor at least ``min_chunk_tokens``
        after its start. Anchors are announced in position order, so the first one announced past that minimum is
        the first one there; one always comes by ``chunk_tokens`` (``LoopGuardConfig``), so the open unit stays
        shorter than ``chunk_tokens``."""

        anchors, shortest = self._anchors, self.config.min_chunk_tokens
        while self.rule is None:
            while anchors and anchors[0] - self._start < shortest:
                anchors.popleft()
            if not anchors:
                return
            cut = anchors.popleft()
            text = self._carry + self._decode(self._ids[:cut - self._start])
            del self._ids[:cut - self._start]
            self._carry, self._start = "", cut
            self._unit(text)

    def _unit(self, text: str) -> bool:
        """Add one completed unit; True when a rule fired."""

        text = normalize(text)
        if not text:
            return False
        config, units = self.config, self._units
        if len(units) == config.window:
            self._expire()
        digest, length = hash(text), len(text)
        keys: list = [None, None, None]
        span, key = length, digest       # the 1-unit key is the hash; longer keys are tuples of hashes
        for k, repeats in enumerate((config.single_repeats, config.pair_repeats, config.triple_repeats)):
            if k:
                if len(units) < k:
                    break
                earlier = units[-k]
                span += earlier.length
                key = (earlier.hash, *key) if k > 1 else (earlier.hash, digest)
            if span >= config.min_chars:
                count = self._counts[key] = self._counts.get(key, 0) + 1
                keys[k] = key
                if count >= repeats and self.rule is None:
                    self.rule = RULES[k]
        units.append(_Unit(digest, length, keys))
        return self.rule is not None

    def _expire(self) -> None:
        """Drop the oldest unit and the window keys that start at it (its 1-unit key, the next unit's 2-unit key and
        the one after's 3-unit key)."""

        units = self._units
        gone = units.popleft()
        for k, unit in enumerate((gone, *(units[i] for i in range(min(2, len(units)))))):
            key = unit.keys[k]
            if key is not None:
                count = self._counts[key] - 1
                if count:
                    self._counts[key] = count
                else:
                    del self._counts[key]


__all__ = ["DEFAULT", "RULES", "LoopGuardConfig", "NewlineTokens", "ThoughtLoop", "normalize"]
