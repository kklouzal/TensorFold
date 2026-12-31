"""A text batch without padding: its inputs lie end to end in ``bins`` rows of tokens, and a table tells each token its position
and the keys it may look at.

The documents of a rerank request begin with the same tokens (the prompt's head and the query). A bin holds those once, in
front of the documents' own tokens, which look at them and at their own document. With causal attention that is the
same computation as one prompt a document."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SHARED, UNUSED = -1, -2         # pieces without an answer: tokens several inputs begin with, and a bin's end that holds nothing
POSITION = 0                    # the table's first line


class Packing:
    """Rank 0's filling of ``bins`` bins of ``length`` tokens, in order of arrival."""

    def __init__(self, length: int, bins: int = 1):
        self.length, self.bins = length, bins
        self.pieces: list[tuple[int, int, int, int]] = []       # (tokens, first shared key, shared keys, input or SHARED or UNUSED)
        self.tokens: list[np.ndarray] = []
        self.inputs = self.asked = 0                            # inputs placed, and their tokens as if none were shared
        self.opened = self.used = 0                             # bins begun, tokens in the last one
        self.head: tuple | None = None                          # whose shared tokens lie in the last bin, and where

    @property
    def rows(self) -> int:
        """The batch's rows, those that hold nothing included."""
        return self.opened * self.width

    @property
    def width(self) -> int:
        """The rows of a bin in the batch: a single one ends with its last token."""
        return self.used if self.opened == 1 else self.length

    def add(self, ids, shared: int = 0, owner=None) -> bool:
        """Place an input if it fits. The inputs of one ``owner`` begin with the same ``shared`` tokens, fewer than any has."""
        own = len(ids) - shared
        begun = shared > 0 and self.head is not None and self.head[0] is owner
        if not self.opened or self.used + own + (0 if begun else shared) > self.length:
            if self.opened == self.bins or len(ids) > self.length:
                return False
            if self.opened and self.used < self.length:
                self._piece(np.zeros(self.length - self.used, np.int32), 0, 0, UNUSED)
            self.opened, self.used, self.head, begun = self.opened + 1, 0, None, False
        if shared and not begun:
            self.head = owner, self.used
            self._piece(ids[:shared], 0, 0, SHARED)
        self._piece(ids[shared:], self.head[1] if shared else 0, shared, self.inputs)
        self.inputs += 1
        self.asked += len(ids)
        return True

    def _piece(self, ids, first: int, shared: int, what: int) -> None:
        self.pieces.append((len(ids), first, shared, what))
        self.tokens.append(ids)
        self.used += len(ids)

    def words(self, media=()) -> list[int]:
        """The batch as a BEGIN's integers. ``media``: (bin, position, feature handle) of each piece."""
        length = self.width
        pieces, tokens = list(self.pieces), list(self.tokens)
        if self.opened > 1 and self.used < length:
            pieces.append((length - self.used, 0, 0, UNUSED))
            tokens.append(np.zeros(length - self.used, np.int32))
        return [self.opened, length, len(pieces), len(media), *(v for piece in pieces for v in piece),
                *(v for piece in media for v in piece), *np.concatenate(tokens).tolist()]


@dataclass(frozen=True)
class Batch:
    """What every rank reads from the words. ``ids`` [bins, length]. ``table`` [5, bins, length]: each token's position, its
    own keys' first and end and its shared keys' first and end, all counted within its bin. ``spans`` [2, inputs]: the first
    and end of each input's own tokens, counted over all bins."""

    ids: np.ndarray
    table: np.ndarray
    spans: np.ndarray
    media: tuple[tuple[int, int, int], ...] = ()

    @classmethod
    def of(cls, words, *, causal: bool) -> Batch:
        bins, length, count, media = words[:4]
        at = 4 + 4 * count
        size, shared_first, shared, what = np.asarray(words[4:at], dtype=np.int64).reshape(count, 4).T
        pieces = tuple(tuple(words[i:i + 3]) for i in range(at, at + 3 * media, 3))
        ids = np.asarray(words[at + 3 * media:], dtype=np.int64)
        end = np.cumsum(size)
        first = end - size
        if bins < 1 or length < 1 or len(ids) != bins * length or not count or (size < 1).any() or end[-1] != len(ids) \
                or (first // length != (end - 1) // length).any() or (shared < 0).any() or (shared_first < 0).any() \
                or (shared_first + shared > first % length).any() or (what < UNUSED).any():
            raise ValueError("a companion batch's pieces do not cover its tokens")
        inputs = what >= 0
        if not inputs.any() or (what[inputs] != np.arange(inputs.sum())).any():
            raise ValueError("a companion batch's inputs are not in order")
        within = np.arange(len(ids)) - np.repeat(first, size)           # each token's place in its piece
        own = np.repeat(first % length, size)
        table = np.stack([within + np.repeat(shared, size), own, own + within + 1 if causal else own + np.repeat(size, size),
                          np.repeat(shared_first, size), np.repeat(shared_first + shared, size)]).astype(np.int32)
        table[:, np.repeat(what == UNUSED, size)] = 0
        return cls(ids.reshape(bins, length), table.reshape(5, bins, length), np.stack([first[inputs], end[inputs]]).astype(np.int32),
                   pieces)
