"""Cost estimates for the DeepSeek-V4.1 SM70 Decoder's prompt layer groups (rank 0, host-side, pure Python).

A prompt chunk running while streams decode pauses between units (``Target.layers``: each layer's attention, then
its experts) so a decoding stream waits about one group plus one decode round. The groups are cut from these
estimates (``tensorfold.cuda.geometry.UnitCosts``, shared with Gemma 4 SM70) and the decode round costs below; they
change no kernel or row, so estimate errors only move the decode gap and the prefill share."""

from __future__ import annotations

DEFAULT_ROUND_MS = 50.0     # a decode round's GPU time before any round of a comparable batch was measured
# An index scan's GPU time per prompt row and key before one was measured in parts: 0.45 ms per 1,000 keys for the
# 8192 rows of a full chunk (synthetic 131K-token prompt, 8x V100, 32K-98K context), measured with the former torch.mm
# scan and so an upper bound for ``ds41_index_scan``.
DEFAULT_SCAN_MS = 0.45 / (8192 * 1000)


class RoundCosts:
    """GPU time (ms) of a decode round per batch bucket: an exponential average of the measured rounds; for a
    bucket not measured yet, the tightest bound the measured buckets give (a wider bucket's time, or a narrower
    one's scaled by the width ratio: a round's time grows at most in proportion to its rows)."""

    def __init__(self):
        self.ms: dict[int, float] = {}

    def add(self, bucket: int, ms: float) -> None:
        old = self.ms.get(bucket)
        self.ms[bucket] = ms if old is None else 0.8 * old + 0.2 * ms

    def estimate(self, bucket: int) -> float:
        if bucket in self.ms:
            return self.ms[bucket]
        bounds = [ms if b > bucket else ms * bucket / b for b, ms in self.ms.items()]
        return min(bounds) if bounds else DEFAULT_ROUND_MS


class ScanCosts:
    """The part of a prompt chunk's unit times that grows with its context: the index layers score every row against
    every visible key, so at 700K positions one layer's scan costs more than the rest of its attention tenfold.
    ``UnitCosts`` knows a chunk's rows only; with this split it keeps the times without the scans (``split``), and a
    chunk's scans are predicted from its own end (``predict``), at each layer's measured time per row and key (its
    last scan that paused, whose inner parts hold nothing else; until then the other layers' mean, or
    ``DEFAULT_SCAN_MS``)."""

    def __init__(self, target):
        self.target = target
        self.rate: dict[int, float] = {}

    def _scan(self, i: int, part: int | None, rows: int, end: int) -> tuple[int, int]:
        """(keys, pauses) of the index scan in unit (``i``, ``part``) of the chunk (``Target.scan``)."""
        layer = self.target.w.layers[i]
        return self.target.scan(layer, rows, end) if part is not None and layer.has_indexer else (0, 0)

    def _work(self, rows: int, end: int) -> list[float]:
        """Rows times keys each unit scores for a chunk of ``rows`` rows ending at position ``end``."""
        work = []
        for i, part in self.target.plan:
            keys, pauses = self._scan(i, part, rows, end)
            work.append(rows * keys / (pauses + 1) if keys and part <= pauses else 0.0)
        return work

    def starts(self, rows: int, end: int, at: int) -> list[int]:
        """The units from ``at`` on that run something. The chunk leaves the later parts of a scan that does not
        pause empty: a group cut among them would hold no work and cost the prompt a decode round."""
        return [u for u, (i, part) in enumerate(self.target.plan)
                if u >= at and (not part or part <= self._scan(i, part, rows, end)[1])]

    def predict(self, rows: int, end: int) -> list[float]:
        """Milliseconds of index scan in each unit of the chunk."""
        default = sum(self.rate.values()) / len(self.rate) if self.rate else DEFAULT_SCAN_MS
        return [work * self.rate.get(i, default)
                for work, (i, _) in zip(self._work(rows, end), self.target.plan, strict=True)]

    def split(self, rows: int, end: int, ms: list[float]) -> list[float]:
        """The measured unit times ``ms`` of a finished chunk without its scans, after learning their rates."""
        inner: dict[int, tuple[float, float]] = {}
        for t, work, (i, part) in zip(ms, self._work(rows, end), self.target.plan, strict=True):
            if work and part and part < self.target.scan_pauses:
                spent, done = inner.get(i, (0.0, 0.0))
                inner[i] = spent + t, done + work
        self.rate.update((i, spent / done) for i, (spent, done) in inner.items())
        return [max(0.0, t - scan) for t, scan in zip(ms, self.predict(rows, end), strict=True)]
