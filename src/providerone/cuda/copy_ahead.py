"""Copy-ahead drafts: a reply that repeats earlier text of its own request (a file rewritten with one change, the old
text of an edit) continues as that text did. Host only, no model: the target verifies these drafts like any others."""

from __future__ import annotations

from contextlib import contextmanager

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
    built inside the first proposal (``qwen3_5.cuda.decode.CopyIndex``) stalls that round for 38 ms and 245 ms."""

    def __init__(self, prompt, room: int, match: int):
        if match < 1 or room < 0:
            raise ValueError("copy-ahead needs a positive match length and a nonnegative reply room")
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

    def index(self) -> None:
        """Index the prompt's runs, its last one excluded (it is the reply's first search)."""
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
        for token in tokens:
            if self.n >= self.match:
                self._ends[self._hash] = self.n
            self._hash = (self._hash * _BASE + token + 1) & _MASK
            if self.n >= self.match:
                self._hash = (self._hash - self._drop * (int(self.ids[self.n - self.match]) + 1)) & _MASK
            self.ids[self.n] = token
            self.n += 1

    @contextmanager
    def behind(self, tokens):
        """The same searches as if ``tokens``, which may yet be refused, stood behind the text. They need room there."""
        n, last, ends = self.n, self._hash, {}
        try:
            for token in tokens:
                if self.n >= self.match:
                    ends.setdefault(self._hash, self._ends.get(self._hash))
                self.extend((token,))
            yield
        finally:
            self.n, self._hash = n, last
            for key, end in ends.items():
                if end is None:
                    self._ends.pop(key, None)
                else:
                    self._ends[key] = end

    def _end(self) -> int | None:
        """Where the last ``match`` tokens ended before most recently (None: nowhere)."""
        m, n = self.match, self.n
        if n <= m or self._sorted is None:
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
        most = min(most, end)
        differ = np.flatnonzero(self.ids[end - most:end] != self.ids[n - most:n])
        return most - 1 - int(differ[-1]) if len(differ) else most

    def drafts(self, count: int) -> list[int] | None:
        """The ``count`` tokens that followed the last ``match`` tokens where they ended before most recently, or None
        if they never did. A copy that reaches the present repeats its period."""
        end, n = self._end(), self.n
        if end is None:
            return None
        found = self.ids[end:min(end + count, n)].tolist()
        period = n - end
        while len(found) < count:
            found.append(found[len(found) - period])
        return found
