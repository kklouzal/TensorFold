"""Prompt scheduling for the DeepSeek-V4.1 SM70 Decoder (rank 0, host-side, pure Python): cost estimates for the groups
prompt chunks are cut into, and whose group runs next.

A prompt chunk pauses between units (``Target.layers``: each layer's attention, then its experts), so a decoding stream
waits about one group plus one decode round, and another prompt for the groups already launched. The groups are cut from
these estimates (``providerone.cuda.geometry.UnitCosts``, shared with Gemma 4 SM70) and the decode round costs below;
they change no kernel or row, so estimate errors only move the decode gap and the prefill share.

``PromptTurns`` picks the prompt each group belongs to. Any paused chunk may continue, or another prompt's begin, at
each group: a paused forward owns its tensors and its slot, so the order of the groups changes no result either."""

from __future__ import annotations

import time

from providerone.cuda.geometry import UnitCosts

DEFAULT_ROUND_MS = 50.0     # a decode round's GPU time before any round of a comparable batch was measured
GROUP_MS = 80.0             # a prompt group's target while no stream decodes (what an arriving prompt waits for)
GROUPS_AHEAD = 2            # prompt groups launched and unfinished at most: one runs, one keeps the device busy
PAUSED_MAX = 3              # prompt chunks paused at once: each holds its rows' activations on every GPU
PASS_RATIO = 2.0            # prompt time of a class's shortest prompt per unit of the prompts it passes, together
BACKGROUND_SHARE = 0.1      # of the time foreground work takes, what background prompts are guaranteed beside it
BACKGROUND_BURST_MS = 400.0     # what they may run at once beside it: a short prompt (a subagent's turn) never waits
BACKGROUND_GROUP_MS = 40.0  # and their groups' target while foreground streams decode


class PromptTurns:
    """The prompt whose group runs next (rank 0). Foreground prompts go before background ones, and a long background
    prompt also holds while a foreground stream decodes: a group beside it costs that stream several rounds. Within a
    class the prompt with the fewest tokens left goes first. Two guarantees keep every prompt moving whatever arrives:

    - The prompts it passes get 1 / (1 + PASS_RATIO) of their class's prompt time together (``owed``), the first in
      ``filling`` first. A prompt goes to the back there after each chunk and new ones join behind, so each one's turn
      comes, while a new short prompt has the rest of that time to itself however many long ones wait.
    - Background prompts get ``BACKGROUND_SHARE`` of the prompt time foreground prompts take before them (``lent``) and
      of the wall time foreground streams decode (``credit``, up to ``BACKGROUND_BURST_MS`` saved)."""

    def __init__(self, clock=time.perf_counter):
        self.clock = clock
        self.at, self.credit = clock(), BACKGROUND_BURST_MS
        self.lent = 0.0
        self.owed = {False: 0.0, True: 0.0}         # by ``background``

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

    def next(self, filling, streams, paused):
        """The stream of ``filling`` whose group runs next, or None (none waits, or ``held``). ``paused``: the ids
        (``sid``) with a paused chunk."""
        if not filling or self.held(filling, streams):
            return None
        front = [s for s in filling if not s.background]
        back = [s for s in filling if s.background]
        behind = bool(back) and (not front or self.lent >= BACKGROUND_GROUP_MS)
        pool = back if behind else front
        if len(paused) >= PAUSED_MAX - behind:       # no chunk may begin (the last place is a foreground one's)
            pool = [s for s in pool if s.sid in paused] or [s for s in front if s.sid in paused]
        shortest = min(pool, key=_left)              # equal: the first in ``filling``
        if self.owed[shortest.background] >= GROUP_MS:
            return next((s for s in pool if s is not shortest), shortest)
        return shortest

    def ran(self, s, ms: float, filling, streams) -> None:
        """``ms`` of prompt work of ``s`` (still in ``filling``) was launched."""
        if s.background:
            if self.foreground(streams):
                self.credit = self._refill() - ms
            self.lent = self.lent - ms if self.foreground(filling) else 0.0
        else:
            self.lent = self.lent + ms * BACKGROUND_SHARE if any(x.background for x in filling) else 0.0
        peers = [x for x in filling if x.background == s.background]
        if len(peers) == 1:
            self.owed[s.background] = 0.0
        elif s is min(peers, key=_left):
            self.owed[s.background] += ms / PASS_RATIO
        else:
            self.owed[s.background] = max(0.0, self.owed[s.background] - ms)


def _left(s) -> int:
    return len(s.prompt) - s.pos


class ChunkCosts:
    """GPU time (ms) of each unit of a prompt chunk by the rows it runs (``unit_rows``: the decoder layers of most chunks run
    fewer): one ``UnitCosts`` a unit, 0 for a unit without rows."""

    def __init__(self, rows: int, ms: list[float]):
        self.units = [UnitCosts(rows, [m]) for m in ms]

    def add(self, rows: list[int], ms: list[float]) -> None:
        for unit, r, m in zip(self.units, rows, ms, strict=True):
            if r:
                unit.add(r, [m])

    def predict(self, rows: list[int]) -> list[float]:
        return [unit.predict(r)[0] if r else 0.0 for unit, r in zip(self.units, rows, strict=True)]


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
