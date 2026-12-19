"""The thinking loop guard's detector: whether a reply's thought has started repeating itself.

The thought's text is read a unit at a time: a line, or ``chunk_tokens`` tokens without a newline (so a loop with
no newlines still repeats whole units). Each unit is normalized (lower case, no list marker, punctuation as spaces,
whitespace collapsed); units that normalize to nothing are skipped. Only the last ``window`` units count: loops
repeat densely, while a long legitimate thought repeats lines far apart. The detector fires when, inside the window,

* one unit of at least ``min_chars`` normalized characters has been seen ``single_repeats`` times (rule ``single``),
* two consecutive units (together at least ``min_chars``) ``pair_repeats`` times (``pair``),
* three consecutive units (together at least ``min_chars``) ``triple_repeats`` times (``triple``), or
* a run of consecutive units of at least ``block_chars`` normalized characters matches an earlier run that was
  itself a repeat, ``block_repeats`` repeats in all (``block``: a redraft that repeats a long block once is
  ordinary; three identical copies are a loop).

The block rule extends matches backward: a unit's run against an earlier occurrence ``j`` of the same text is the
previous unit's run against ``j - 1`` plus this unit's length, over the last ``max_occurrences`` occurrences only
(the bound keeps the cost per unit constant: a loop repeating one line thousands of times is not quadratic).

Cost: O(1) amortized per token (one cached newline lookup and an append); each completed unit is decoded once,
normalized in time linear in its text, and updates a bounded number of table entries. Memory is bounded by the
window. Hashes are Python's (per-process salt): nothing is kept beyond a reply.

The defaults were calibrated offline on Gemma 4 roleplay thoughts only (docs/api.md, "Thinking loop guard").
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields

RULES = ("single", "pair", "triple", "block")

_MARKER = re.compile(r"^\s*(?:[-*•>]+|\d+[.)])\s*")
_NON_WORD = re.compile(r"[^\w\s]")


@dataclass(frozen=True, slots=True)
class LoopGuardConfig:
    """The detector's thresholds (module docstring)."""

    chunk_tokens: int = 64
    window: int = 512
    min_chars: int = 20
    single_repeats: int = 5
    pair_repeats: int = 4
    triple_repeats: int = 3
    block_chars: int = 1500
    block_repeats: int = 2
    max_occurrences: int = 64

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
    __slots__ = ("copies", "hash", "keys", "length")

    def __init__(self, digest: int, length: int, keys: list, copies: int) -> None:
        # keys: the 1-, 2- and 3-unit window keys counted when this unit arrived (None: too short to count)
        self.hash, self.length, self.keys, self.copies = digest, length, keys, copies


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
        self._occurrences: dict[int, deque[int]] = {}   # unit hash -> its latest indexes inside the window
        self._runs: dict[int, int] = {}  # the last unit's run lengths, by the earlier index it matched
        self._index = 0                  # nonempty units seen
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
        index, digest, length = self._index, hash(text), len(text)
        self._index += 1
        keys: list = [None, None, None]
        fired = None
        span, key = length, None
        for k, repeats in enumerate((config.single_repeats, config.pair_repeats, config.triple_repeats)):
            if k:
                if len(units) < k:
                    break
                earlier = units[-k]
                span += earlier.length
                key = (earlier.hash, *key) if k > 1 else (earlier.hash, digest)
            if span >= config.min_chars:
                counted = digest if k == 0 else key
                count = self._counts.get(counted, 0) + 1
                self._counts[counted] = count
                keys[k] = counted
                if count >= repeats and fired is None:
                    fired = RULES[k]
        runs: dict[int, int] = {}
        copies = 1
        seen = self._occurrences.get(digest)
        if seen:
            first = index - len(units)              # the index of units[0]
            previous = self._runs
            for j in seen:
                run = previous.get(j - 1, 0) + length
                runs[j] = run
                if run >= config.block_chars:
                    copies = max(copies, units[j - first].copies + 1)
            seen.append(index)
        else:
            self._occurrences[digest] = deque((index,), maxlen=config.max_occurrences)
        self._runs = runs
        units.append(_Unit(digest, length, keys, copies))
        if fired is None and copies > config.block_repeats:
            fired = RULES[3]
        self.rule = fired
        return fired is not None

    def _expire(self) -> None:
        """Drop the oldest unit and the window keys that start at it."""

        units = self._units
        index = self._index - len(units)
        gone = units.popleft()
        for k, unit in enumerate((gone, *(units[i] for i in range(min(2, len(units)))))):
            self._uncount(unit.keys[k])
        seen = self._occurrences.get(gone.hash)
        if seen and seen[0] == index:
            seen.popleft()
            if not seen:
                del self._occurrences[gone.hash]

    def _uncount(self, key) -> None:
        if key is None:
            return
        count = self._counts[key] - 1
        if count:
            self._counts[key] = count
        else:
            del self._counts[key]


__all__ = ["DEFAULT", "RULES", "LoopGuardConfig", "NewlineTokens", "ThoughtLoop", "normalize"]
