"""Cost estimates for the DeepSeek-V4.1 SM70 Decoder's prompt layer groups (rank 0, host-side, pure Python).

A prompt chunk running while streams decode pauses between units (``Target.layers``: each layer's attention, then
its experts) so a decoding stream waits about one group plus one decode round. The groups are cut from these
estimates (``tensorfold.cuda.geometry.UnitCosts``, shared with Gemma 4 SM70) and the decode round costs below; they
change no kernel or row, so estimate errors only move the decode gap and the prefill share.

``PromptTurns`` picks the prompt each group belongs to. Any paused chunk may continue, or another prompt's begin, at
each group: a paused forward owns its tensors and its slot, so the order of the groups changes no result either."""

from __future__ import annotations

import time

DEFAULT_ROUND_MS = 50.0     # a decode round's GPU time before any round of a comparable batch was measured
GROUP_MS = 80.0             # a prompt group's target while no stream decodes (what an arriving prompt waits for)
GROUPS_AHEAD = 2            # prompt groups launched and unfinished at most: one runs, one keeps the device busy
PAUSED_MAX = 3              # prompt chunks paused at once: each holds its rows' activations on every GPU
PASS_RATIO = 2.0            # prompt time others of its class get at most per unit of a waiting prompt's own
BACKGROUND_SHARE = 0.1      # of the time foreground work takes, what background prompts are guaranteed beside it
BACKGROUND_BURST_MS = 400.0     # what they may run at once beside it: a short prompt (a subagent's turn) never waits
BACKGROUND_GROUP_MS = 40.0  # and their groups' target while foreground streams decode


class PromptTurns:
    """The prompt whose group runs next (rank 0). Foreground prompts go before background ones, and a long background
    prompt also holds while a foreground stream decodes: a group beside it costs that stream several rounds. Within a
    class the prompt with the fewest tokens left goes first. Two guarantees keep every prompt moving whatever arrives:
    a prompt that others of its class passed by ``PASS_RATIO`` times its own next chunk's cost goes before them (from
    then on it gets at least 1 / (1 + PASS_RATIO) of the class's prompt time), and background prompts get
    ``BACKGROUND_SHARE`` of the prompt time foreground prompts take before them (``lent``) and of the wall time
    foreground streams decode (``credit``, up to ``BACKGROUND_BURST_MS`` saved)."""

    def __init__(self, clock=time.perf_counter):
        self.clock = clock
        self.at, self.credit = clock(), BACKGROUND_BURST_MS
        self.lent = 0.0

    @staticmethod
    def foreground(streams) -> bool:
        return any(not s.background and not s.done for s in streams)

    def _refill(self) -> float:
        now = self.clock()
        self.credit = min(BACKGROUND_BURST_MS, self.credit + 1e3 * (now - self.at) * BACKGROUND_SHARE)
        self.at = now
        return self.credit

    def held(self, filling, streams) -> bool:
        """Whether every waiting prompt is a background one that decoding foreground streams hold back now."""
        return (bool(filling) and self.foreground(streams) and not self.foreground(filling)
                and self._refill() < BACKGROUND_GROUP_MS)

    def next(self, filling, streams, paused, chunk_ms):
        """The stream of ``filling`` whose group runs next, or None (none waits, or ``held``). ``paused``: the ids
        (``sid``) with a paused chunk; ``chunk_ms(s)``: the cost of ``s``'s next chunk."""
        if not filling or self.held(filling, streams):
            return None
        front = [s for s in filling if not s.background]
        back = [s for s in filling if s.background]
        behind = bool(back) and (not front or self.lent >= BACKGROUND_GROUP_MS)
        pool = back if behind else front
        if len(paused) >= PAUSED_MAX - behind:       # no chunk may begin (the last place is a foreground one's)
            pool = ([s for s in pool if s.sid in paused] or [s for s in front if s.sid in paused]
                    or [s for s in back if s.sid in paused])
        passed = [s for s in pool if s.passed_ms > 0.0 and s.passed_ms >= PASS_RATIO * chunk_ms(s)]
        if passed:
            return max(passed, key=lambda s: s.passed_ms)
        return min(pool, key=lambda s: len(s.prompt) - s.pos)      # equal: the one that waits longest in ``filling``

    def ran(self, s, ms: float, filling, streams) -> None:
        """``ms`` of prompt work of ``s`` was launched."""
        if s.background:
            if self.foreground(streams) or self.foreground(filling):
                self.credit = self._refill() - ms
            self.lent = max(0.0, self.lent - ms)
        else:
            self.lent = self.lent + ms * BACKGROUND_SHARE if any(x.background for x in filling) else 0.0
        s.passed_ms = max(0.0, s.passed_ms - PASS_RATIO * ms)
        for other in filling:
            if other is not s and other.background == s.background:
                other.passed_ms += ms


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
