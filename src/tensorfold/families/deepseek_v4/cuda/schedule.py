"""Cost estimates for the DeepSeek-V4.1 SM70 Decoder's prompt layer groups (rank 0, host-side, pure Python).

A prompt chunk running while streams decode pauses between units (``Target.layers``: each layer's attention, then
its experts) so a decoding stream waits about one group plus one decode round. The groups are cut from these
estimates (``tensorfold.cuda.geometry.UnitCosts``, shared with Gemma 4 SM70) and the decode round costs below; they
change no kernel or row, so estimate errors only move the decode gap and the prefill share."""

from __future__ import annotations

DEFAULT_ROUND_MS = 50.0     # a decode round's GPU time before any round of a comparable batch was measured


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
