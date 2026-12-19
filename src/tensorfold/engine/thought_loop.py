"""The thinking loop guard's detector: whether a reply's thought has started repeating itself.

The thought's text is read a unit at a time: a line, or ``chunk_tokens`` tokens without a newline (so a loop with
no newlines still repeats whole units). Each unit is normalized (lower case, no list marker, punctuation as spaces,
whitespace collapsed); units that normalize to nothing are skipped. Only the last ``window`` units count: loops
repeat densely, while a long legitimate thought repeats lines far apart. The detector fires when, inside the window,

* one unit of at least ``min_chars`` normalized characters has been seen ``single_repeats`` times (rule ``single``),
* two consecutive units (together at least ``min_chars``) ``pair_repeats`` times (``pair``), or
* three consecutive units (together at least ``min_chars``) ``triple_repeats`` times (``triple``).

A looped block of three or more units meets ``triple`` on its third copy, as soon as its first three units come
round again, provided the window still holds the first copy's first three units: blocks up to
``(window - 3) // 2`` units (510 with the default 1,024-unit window, about 5-6K tokens of typical reasoning text) are
caught, while counting only inside that recent window keeps lines repeated far apart in a very long thought (100K
tokens) from adding up. A key counts while its first unit is inside the window.

Cost: O(1) amortized per token (one cached newline lookup and an append); each completed unit is decoded once,
normalized in time linear in its text, and updates at most three table entries. Memory is bounded by the window.
Hashes are Python's (per-process salt): nothing is kept beyond a reply.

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

    chunk_tokens: int = 64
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
        self._ids: list[int] = []        # the open unit's ids (at most chunk_tokens)
        self._carry = ""                 # its text before them: what followed a newline token's last newline
        self._units: deque[_Unit] = deque()
        self._counts: dict = {}          # window key -> occurrences inside the window
        self.rule: str | None = None

    def feed(self, token: int) -> str | None:
        if self.rule is not None:
            return self.rule
        token = int(token)
        if self._newline(token):
            parts = (self._carry + self._decode([*self._ids, token])).split("\n")
            self._ids.clear()
            self._carry = parts.pop()
            for part in parts:
                if self._unit(part):
                    break
            return self.rule
        self._ids.append(token)
        if len(self._ids) >= self.config.chunk_tokens:
            text = self._carry + self._decode(self._ids)
            self._ids.clear()
            self._carry = ""
            self._unit(text)
        return self.rule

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
