"""Measure prefill credit on the scheduler's ordered CUDA stream."""


class PrefillShareBudget:
    """Let completed decode rounds fund prefill while both queues have work.

    One admitted prefill slice may overrun its estimate or contain an indivisible
    work unit. Account for the actual duration before admitting another slice.
    The scheduler records these events and its decode events on the same stream.
    """

    __slots__ = ("_factor", "_limit", "_start", "_end", "_pending", "_credit")

    def __init__(self, share: float, limit: float, events: tuple):
        if not 0.0 < share < 1.0 or not limit > 0.0:
            raise ValueError("experiment prefill share must be between zero and one, with a positive gap limit")
        self._factor = share / (1.0 - share)
        self._limit = limit
        self._start, self._end = events
        self.reset()

    def reset(self) -> None:
        self._credit = 0.0
        self._pending = False

    def add_decode(self, elapsed: float) -> None:
        self._credit += elapsed * self._factor
        if not self._pending:
            self._credit = min(self._limit, self._credit)

    def begin(self) -> bool:
        if self._pending:
            if not self._end.query():
                return False
            # Debit the earlier slice before capping the new decode credit.
            self._credit = min(self._limit, self._credit - self._start.elapsed_time(self._end))
            self._pending = False
        if self._credit <= 0.0:
            return False
        self._start.record()
        return True

    def end(self) -> None:
        self._end.record()
        self._pending = True

    def limit(self, estimate: float) -> float:
        # Prefill-only work does not have to earn credit.
        return min(estimate, self._credit) if self._credit > 0.0 else estimate
