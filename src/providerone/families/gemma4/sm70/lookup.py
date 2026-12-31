"""Copy proposals for Gemma 4 SM70 lookup rounds (prompt lookup decoding): the tokens that followed the most recent
earlier occurrence of a stream's last ``match`` tokens in its prompt and reply so far.

The context lives in one growing int32 array, searched with vectorized comparisons (no per-token n-gram index), so
a 100K-token prompt costs one array copy at the first proposal and tens of microseconds per proposal after it.
Proposals only choose which rows a round verifies: the target decides every token, and a lookup round's rows score
bitwise as serial steps do (``engine`` LOOKUP_ROWS), so proposals never change a reply.
"""

from __future__ import annotations

import numpy as np


class CopyLookup:
    """A stream's token context (its prompt, then its decided reply tokens) and its copy proposals."""

    def __init__(self, prompt, match: int):
        if match < 1:
            raise ValueError("a copy match needs at least one token")
        self.match = match
        self.buf = np.asarray(prompt, dtype=np.int32).copy()
        self.n = len(self.buf)

    def extend(self, tokens) -> None:
        """Append decided tokens (the context only grows: reply tokens are never taken back)."""
        k = len(tokens)
        if self.n + k > len(self.buf):
            grown = np.empty(max(2 * len(self.buf), self.n + k, 64), dtype=np.int32)
            grown[:self.n] = self.buf[:self.n]
            self.buf = grown
        self.buf[self.n:self.n + k] = tokens
        self.n += k

    def propose(self, rows: int) -> list[int]:
        """Up to ``rows`` tokens following the most recent earlier occurrence of the last ``match`` tokens (an
        occurrence ending before the last token, so at least one token follows it), or [] without one."""
        m, n = self.match, self.n
        if rows < 1 or n <= m:
            return []
        ctx = self.buf[:n]
        # candidate ends i (ctx[i] == the last token) with a full match ending there and a token after it
        ends = np.flatnonzero(ctx[m - 1:n - 1] == ctx[n - 1]) + (m - 1)
        for j in range(1, m):
            if not len(ends):
                return []
            ends = ends[ctx[ends - j] == ctx[n - 1 - j]]
        if not len(ends):
            return []
        i = int(ends[-1])
        return ctx[i + 1:i + 1 + rows].tolist()
