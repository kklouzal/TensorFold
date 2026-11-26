"""Sample expert routes and hand one detached snapshot at a time to history."""

from concurrent.futures import ThreadPoolExecutor
from random import Random
from time import monotonic

import torch

from tensorfold.cleanup import finish

from .expert_usage import DECODE, PREFILL, ExpertUsage


class ExpertObserver:
    """Run the DeepSeek route sampling cadence with a parameterized device counter.

    Only the rank-zero scheduler owns this object after startup. The history
    collaborator records detached CPU counts and owns rolling load, durable
    storage and placement policy. A finish or placement fence must occur after
    previously accepted serving work on the stream is retired.
    """

    def __init__(self, device, history, *, layers: int, experts: int, top_k: int, sample_every: int = 64,
                 after_flush=None):
        if type(sample_every) is not int or sample_every <= 0:
            raise ValueError("expert usage sample interval must be a positive integer")
        if after_flush is not None and not callable(after_flush):
            raise TypeError("expert history publication requires a callable")
        self.usage = ExpertUsage(device, layers=layers, experts=experts, top_k=top_k)
        self.history = history
        self.sample_every = sample_every
        self._after_flush = after_flush
        self._random = Random(0)
        self._worker = ThreadPoolExecutor(1, thread_name_prefix="expert-history")
        self._write = None
        self._active = False
        self._closed = False
        self._copy_pending = False
        self._next_poll = monotonic() + 60

    def sample(self, phase: int, *, may_copy: bool) -> int:
        """Return a phase plus one when selected, or zero for an unsampled batch."""
        if type(phase) is not int or phase not in (PREFILL, DECODE):
            raise ValueError("invalid expert usage phase")
        if not self._active:
            return 0
        if may_copy and (now := monotonic()) >= self._next_poll:
            self._advance(now)
        return phase + 1 if self._random.randrange(self.sample_every) == 0 else 0

    def _advance(self, now: float) -> None:
        if self._write is not None:
            if not self._write.done():
                self._next_poll = now + 1
                return
            self._retire_write()
        if self._copy_pending:
            snapshot = self.usage.poll_snapshot()
            if snapshot is None:
                self._next_poll = now + 1
                return
            self._copy_pending = False
            self._write = self._worker.submit(self._record, snapshot, publish=True)
            self._next_poll = now + 60
        else:
            if not self.usage.request_snapshot():
                raise RuntimeError("expert usage snapshot already owns its landing buffer")
            self._copy_pending = True
            self._next_poll = now + 1

    def _retire_write(self) -> None:
        if self._write is not None:
            self._write.result()
            self._write = None

    def _record(self, snapshot, *, publish=False) -> None:
        if self.history.record(snapshot.tolist()):
            self.history.flush()
            if publish and self._after_flush is not None:
                self._after_flush()

    def _read_fenced_snapshot(self):
        snapshot = self.usage.poll_snapshot()
        if snapshot is None:
            raise RuntimeError("expert usage snapshot did not finish at the serving stream fence")
        self._copy_pending = False
        return snapshot

    def _drain(self) -> None:
        self._retire_write()
        if self._copy_pending:
            self._record(self._read_fenced_snapshot())
        if not self.usage.request_snapshot():
            raise RuntimeError("expert usage snapshot already owns its landing buffer")
        self._copy_pending = True
        torch.cuda.current_stream(self.usage.counts.device).synchronize()
        self._record(self._read_fenced_snapshot())

    def pause_for_placement(self) -> None:
        """Drain old-epoch counts after the scheduler fenced previously submitted work."""
        if not self._active:
            raise RuntimeError("cannot pause an inactive expert observer")
        self._active = False
        self._drain()

    def resume_after_placement(self) -> None:
        """Enable sampling after startup or after the next placement becomes active."""
        if self._closed or self._active or self._copy_pending or self._write is not None:
            raise RuntimeError("expert observer must be open, inactive and drained before resuming")
        self._next_poll = monotonic() + 60
        self._active = True

    def abort_startup(self) -> None:
        """Release the worker and writer before model-serving observations begin."""
        if self._active or self._copy_pending or self._write is not None:
            raise RuntimeError("cannot abort startup with expert observations in flight")
        if not self._closed:
            self._closed = True
            finish((self._worker.shutdown, self.history.close))

    def finish(self) -> None:
        """Flush and close after the scheduler fences its last serving work."""
        if not self._closed:
            self._active = False
            self._closed = True
            finish((self._drain_and_flush, self._worker.shutdown, self.history.close))

    def retire_failed(self) -> None:
        """Close CPU owners without touching a failed cohort's device stream."""
        if not self._closed:
            self._active = False
            self._closed = True
            finish((self._worker.shutdown, self.history.close))

    def _drain_and_flush(self) -> None:
        self._drain()
        self.history.flush()
