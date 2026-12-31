"""Copy-ahead drafts: a reply that repeats earlier text of its own request (a file rewritten with one change, the old
text of an edit) continues as that text did. Host only, no model: the target verifies these drafts like any others."""

from __future__ import annotations

import numpy as np

_BASE, _MASK = 0x9E3779B97F4A7C15, (1 << 64) - 1
PLACES = 16         # the latest places of a run that are compared; of these the one with the longest match is copied
LONGEST = 512       # tokens a match is followed back for


class CopySource:
    """One stream's tokens, prompt then reply, and where each run of ``match`` of them ended before.

    The text most likely goes on as it did where the most tokens before it were the same: of the last ``PLACES`` places
    of the newest run, that one is copied (the latest of equal ones). Against the latest place, simulated rounds of
    public agent sessions take 5.7% less time (runs of 8), and 6.4% with runs of 5 (2026-12-31).

    ``index`` hashes and sorts the prompt's runs once (numpy, outside the GIL: another thread may do it while the
    prompt fills); until it returned, ``drafts`` finds nothing. ``extend`` follows the reply a token at a time. Hashes
    only locate candidates: the tokens themselves are compared. Memory: 4 bytes per possible token, and 16 per
    prompt token plus two dictionary entries per reply token.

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
        self._before: dict[int, int] = {}       # run end in the reply -> the one before it with the same hash
        self._found = -1, None, 0               # (tokens it was looked up at, place, matched tokens): ``_place``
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
                earlier = self._ends.get(self._hash)
                if earlier is not None:
                    self._before[self.n] = earlier
                self._ends[self._hash] = self.n
            self._hash = (self._hash * _BASE + token + 1) & _MASK
            if self.n >= self.match:
                self._hash = (self._hash - self._drop * (int(self.ids[self.n - self.match]) + 1)) & _MASK
            self.ids[self.n] = token
            self.n += 1

    def _candidates(self):
        """Where runs with the newest one's hash ended, the latest first, at most ``PLACES``."""
        left, end = PLACES, self._ends.get(self._hash)
        while end is not None and left:
            yield end
            left, end = left - 1, self._before.get(end)
        hashes, ends = self._sorted
        at = int(np.searchsorted(hashes, np.uint64(self._hash), side="right"))
        for place in range(at - 1, max(at - left, 0) - 1, -1):
            if int(hashes[place]) != self._hash:
                return
            yield int(ends[place])

    def _place(self) -> tuple[int | None, int]:
        """(where the last tokens ended before, how many that place shares with them, at most ``LONGEST``), or (None, 0)
        without a run of ``match``."""
        ids, n = self.ids, self.n
        if self._found[0] == n:
            return self._found[1:]
        if n <= self.match or self._sorted is None:
            return None, 0
        best, length = None, self.match - 1
        for end in self._candidates():
            if end <= length or ids[end - 1 - length] != ids[n - 1 - length]:
                continue                        # not longer than the best
            most = min(LONGEST, end)
            differ = np.flatnonzero(ids[end - most:end] != ids[n - most:n])
            same = most - 1 - int(differ[-1]) if len(differ) else most
            if same > length:
                best, length = end, same
                if same == LONGEST:
                    break
        self._found = n, best, length if best is not None else 0
        return self._found[1:]

    def matched(self) -> int:
        """How many of the last tokens, at most ``LONGEST``, the place that ``drafts`` continues has too (0: no place)."""
        return self._place()[1]

    def drafts(self, count: int) -> list[int] | None:
        """The ``count`` tokens that followed the newest tokens at the place that shares the most of them, or None where
        fewer than ``match`` are shared. A copy that reaches the present repeats its period."""
        end, n = self._place()[0], self.n
        if end is None:
            return None
        found = self.ids[end:min(end + count, n)].tolist()
        period = n - end
        while len(found) < count:
            found.append(found[len(found) - period])
        return found
