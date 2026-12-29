"""Copy-ahead drafts: a reply that repeats earlier text of its own request (a file rewritten with one change, the old
text of an edit) continues as that text did. Host only, no model: the target verifies these drafts like any others."""

from __future__ import annotations

import numpy as np

_BASE, _MASK = 0x9E3779B97F4A7C15, (1 << 64) - 1


class CopySource:
    """One stream's tokens, prompt then reply, and where each run of ``match`` of them last ended.

    ``index`` hashes and sorts the prompt's runs once (numpy, outside the GIL: another thread may do it while the
    prompt fills); until it returned, ``drafts`` finds nothing. ``extend`` follows the reply a token at a time. Hashes
    only locate candidates: ``drafts`` compares the tokens themselves. Memory: 4 bytes per possible token, and 16 per
    prompt token plus a dictionary entry per reply token.

    Built for long prompts (one CPU core, 2026-12-21): ``drafts`` takes 2-6 us from 8K to 1M tokens. A scan of the whole
    context (``gemma4.sm70.lookup.CopyLookup``) takes 0.05-0.23 ms a round at 200K tokens and 0.3-1.6 ms at 1M; an index
    built inside the first proposal (``qwen3_5.cuda.decode.CopyIndex``) stalls that round for 38 ms and 245 ms.

    ``shorter``: where the last ``match`` tokens never occurred before, so many of them may point to a place instead. The
    longer match goes first: the latest place of a short one is often another line that only begins alike.
    Its runs take the same memory and the same time again."""

    def __init__(self, prompt, room: int, match: int, shorter: int = 0):
        if match < 1 or room < 0:
            raise ValueError("copy-ahead needs a positive match length and a nonnegative reply room")
        if not 0 <= shorter < match:
            raise ValueError("copy-ahead's second match length must be below the first")
        self.match, self.n = match, len(prompt)
        self.ids = np.empty(self.n + room, dtype=np.int32)
        self.ids[:self.n] = np.frombuffer(prompt, dtype=np.int32) if self.n else 0
        self._prompt = self.n
        self._sorted = None                     # (hashes ascending, the run end of each; equal hashes by end)
        self._ends: dict[int, int] = {}         # hash -> the latest run end in the reply, the newest run excluded
        self._drop = pow(_BASE, match, 1 << 64)
        self._hash = 0
        for token in self.ids[max(0, self.n - match):self.n].tolist():
            self._hash = (self._hash * _BASE + token + 1) & _MASK
        self.shorter = CopySource(prompt, room, shorter) if shorter else None
        if shorter:
            self.shorter.ids = self.ids         # one table: both write the same tokens to it

    def index(self) -> None:
        """Index the prompt's runs, its last one excluded (it is the reply's first search)."""
        if self.shorter is not None:            # first: until the longer runs are there, nothing is found
            self.shorter.index()
        m, n = self.match, self._prompt
        if n <= m:
            self._sorted = np.empty(0, np.uint64), np.empty(0, np.int64)
            return
        words = self.ids[:n - 1].astype(np.uint64) + np.uint64(1)
        hashes, base = np.zeros(n - m, np.uint64), np.uint64(_BASE)
        for j in range(m):
            hashes *= base                      # modulo 2^64, as ``extend`` rolls it
            hashes += words[j:n - m + j]
        order = np.argsort(hashes, kind="stable")
        self._sorted = hashes[order], order + m

    def extend(self, tokens) -> None:
        if self.shorter is not None:
            self.shorter.extend(tokens)
        for token in tokens:
            if self.n >= self.match:
                self._ends[self._hash] = self.n
            self._hash = (self._hash * _BASE + token + 1) & _MASK
            if self.n >= self.match:
                self._hash = (self._hash - self._drop * (int(self.ids[self.n - self.match]) + 1)) & _MASK
            self.ids[self.n] = token
            self.n += 1

    def _end(self) -> int | None:
        """Where the last ``match`` tokens, or else the last ``shorter.match``, ended before most recently (None: nowhere)."""
        if self._sorted is None:
            return None
        end = self._last()
        return self.shorter._last() if end is None and self.shorter is not None else end

    def _last(self) -> int | None:
        m, n = self.match, self.n
        if n <= m:
            return None
        end = self._ends.get(self._hash)
        if end is None:
            hashes, ends = self._sorted
            at = int(np.searchsorted(hashes, np.uint64(self._hash), side="right")) - 1
            if at < 0 or int(hashes[at]) != self._hash:
                return None
            end = int(ends[at])
        return end if np.array_equal(self.ids[end - m:end], self.ids[n - m:n]) else None

    def matched(self, most: int) -> int:
        """How many of the last tokens, at most ``most``, the place that ``drafts`` continues has too (0: no place)."""
        end, n = self._end(), self.n
        if end is None:
            return 0
        same = self.shorter.match if self.shorter is not None else self.match
        while same < min(most, end) and self.ids[end - same - 1] == self.ids[n - same - 1]:
            same += 1
        return same

    def drafts(self, count: int) -> list[int] | None:
        """The ``count`` tokens that followed the last ``match`` tokens (or ``shorter``) where they ended before most
        recently, or None if they never did. A copy that reaches the present repeats its period."""
        end, n = self._end(), self.n
        if end is None:
            return None
        found = self.ids[end:min(end + count, n)].tolist()
        period = n - end
        while len(found) < count:
            found.append(found[len(found) - period])
        return found
