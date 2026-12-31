"""Python garbage-collection pauses on the serving processes: telemetry, and the startup heap frozen.

A collection holds the GIL, so every thread (HTTP, scheduler, decode loop) waits for it, and a tensor-parallel
follower's pause stalls every rank at the next collective. ``gc.callbacks`` times each collection (monotonic
``perf_counter``, start to stop, callback overhead of a few microseconds included) with its generation; on rank 0
/stats ``gc`` and the /metrics ``gc_*`` families report counts, summed and largest seconds per generation and the p99
over the last ``SAMPLES`` collections; on every rank a pause over ``SLOW_S`` is logged with its generation and the
objects it collected (``label``: the rank). Collections never overlap (the interpreter serializes them), so the
callback owns its state; readers on other threads take scalars and one list copy, as the other /stats readers do.

``freeze_startup``: once a rank has started (weights, graphs, a restored prefix tier), its objects live until exit,
so the cyclic collector need not walk them again: one collection drops startup's garbage, then ``gc.freeze`` moves
the survivors to the permanent generation (still freed by reference counting; a cycle among them that becomes
garbage later is never collected). A full collection then walks only what serving allocated since: ~89 -> 18 ms in
tools/bench_prefix_gc.py (CPU, 221K startup objects).
"""

from __future__ import annotations

import gc
import sys
import time
from collections.abc import Callable
from typing import Any

SAMPLES = 1024              # recent collections kept for the p99
SLOW_S = 0.1                # seconds: a pause logged on its own
GENERATIONS = 3


class GcPauses:
    def __init__(self, *, slow_s: float = SLOW_S, clock: Callable[[], float] = time.perf_counter,
                 log: Callable[[str], None] | None = None, label: str = "") -> None:
        self.slow_s, self.clock, self.label = slow_s, clock, label
        self.log = log if log is not None else (lambda line: print(line, file=sys.stderr, flush=True))
        self.count = [0] * GENERATIONS
        self.total = [0.0] * GENERATIONS
        self.max = [0.0] * GENERATIONS
        self.slow = 0
        self._ring = [0.0] * SAMPLES
        self._seen = 0
        self._start: float | None = None
        self._installed = False

    def install(self) -> GcPauses:
        """Start timing this process's collections (``close`` stops)."""
        if not self._installed:
            gc.callbacks.append(self._callback)
            self._installed = True
        return self

    def close(self) -> None:
        if self._installed:
            gc.callbacks.remove(self._callback)
            self._installed = False

    def _callback(self, phase: str, info: dict[str, Any]) -> None:
        if phase == "start":
            self._start = self.clock()
            return
        if self._start is None:                     # installed mid-collection: its start was not seen
            return
        seconds = self.clock() - self._start
        self._start = None
        generation = info["generation"]             # 0-2 (the interpreter's callback contract)
        self.count[generation] += 1
        self.total[generation] += seconds
        self.max[generation] = max(self.max[generation], seconds)
        self._ring[self._seen % SAMPLES] = seconds
        self._seen += 1
        if seconds > self.slow_s:
            self.slow += 1
            self.log(f"[providerone] {self.label}GC pause {seconds:.3f} s: generation {generation}, collected "
                     f"{info.get('collected', 0)}, uncollectable {info.get('uncollectable', 0)}")

    def record(self) -> dict[str, Any]:
        """/stats ``gc`` (read on another thread: scalars and one copy of the recent samples)."""
        seen = self._seen
        recent = sorted(self._ring[:min(seen, SAMPLES)])
        p99 = recent[min(len(recent) - 1, int(0.99 * len(recent)))] if recent else None
        return {"collections": sum(self.count), "seconds_total": round(sum(self.total), 6),
                "max_seconds": round(max(self.max), 6), "slow": self.slow, "slow_threshold_seconds": self.slow_s,
                "recent_p99_seconds": None if p99 is None else round(p99, 6), "recent_samples": len(recent),
                "frozen_objects": gc.get_freeze_count(),
                "by_generation": {str(g): {"collections": self.count[g], "seconds_total": round(self.total[g], 6),
                                           "max_seconds": round(self.max[g], 6)} for g in range(GENERATIONS)}}


def freeze_startup() -> None:
    """End of a serving rank's startup, before its ``GcPauses`` is installed (this collection is not a serving
    pause): collect startup's garbage, then freeze what survives (module docstring)."""
    gc.collect()
    gc.freeze()
