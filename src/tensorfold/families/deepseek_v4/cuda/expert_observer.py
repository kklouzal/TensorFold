"""Sample routed expert loads and retire one asynchronous history write at a time."""

import os
from concurrent.futures import ThreadPoolExecutor
from random import Random
from time import monotonic

import torch

from tensorfold.cleanup import finish
from .expert_usage import ExpertUsage


def _test_rebalances():
    """TENSORFOLD_DS41_TEST_EXPERT_REBALANCES=N (developer test arms only, not a serving option): instead of the
    balance gates, every snapshot (about one a minute while requests run) proposes a fixed expert swap until the
    committed epoch reaches N (``ExpertBalanceState.test_recommendation``), so a live rebalance can be triggered
    deterministically. It commits test placements to the --expert-balance-state file: use a scratch one."""
    value = os.environ.get("TENSORFOLD_DS41_TEST_EXPERT_REBALANCES")
    if value is None:
        return None
    if not value.isdigit() or not 0 < int(value) < 1 << 20:
        raise ValueError("TENSORFOLD_DS41_TEST_EXPERT_REBALANCES must be a positive integer (the epoch to stop at)")
    return int(value)


TEST_REBALANCES = _test_rebalances()


class ExpertObserver:
    def __init__(self, device, history, *, sample_every: int, minimum_routes: int):
        self.usage = ExpertUsage(device)
        self.history = history
        self.minimum_routes = minimum_routes
        self.sample_every = sample_every
        self.random = Random(0)
        self.eager_flags = torch.arange(3, dtype=torch.int64, device=device)
        self.worker = ThreadPoolExecutor(1, thread_name_prefix="ds41-expert-history")
        self.write = None
        self.active = False
        self.publish_live = None
        self.copy_pending = False
        self.next_poll = monotonic() + 60

    def sample(self, phase: int) -> int:
        """The next forward's sample flag (0: not counted), after any snapshot step now due. A paused prompt forward may
        be part-way: its layers counted so far land in this snapshot and the rest in the next (``ExpertUsage``)."""
        if not self.active:
            return 0
        if (now := monotonic()) >= self.next_poll:
            self._advance(now)
        return phase + 1 if self.random.randrange(self.sample_every) == 0 else 0

    def _advance(self, now: float) -> None:
        if self.write is not None:
            if not self.write.done():
                self.next_poll = now + 1
                return
            self.write.result()
            self.write = None
        if self.copy_pending:
            snapshot = self.usage.poll_snapshot()
            if snapshot is None:
                self.next_poll = now + 1
                return
            self.copy_pending = False
            self.write = self.worker.submit(self._record, snapshot)
            self.next_poll = now + 0.25
        else:
            if not self.usage.request_snapshot():
                raise RuntimeError("expert usage snapshot buffer is already owned")
            self.copy_pending = True
            self.next_poll = now + 0.05

    def _record(self, snapshot, *, closing=False) -> None:
        if self.history.record(snapshot.tolist()) or closing:
            self.history.flush()
        # Check the gate on every snapshot, not only on flushes: a flush follows
        # ``fresh_routes`` of new routes, which the persisted gate may not need.
        if not closing and self.publish_live is not None:
            proposal = None
            if os.path.exists("/state/place.json"):
                import json
                from .expert_transfer import plan_expert_transfers
                with open("/state/place.json") as asked:
                    wanted = tuple(map(tuple, json.load(asked)))
                os.remove("/state/place.json")
                epoch, active = self.history.placement_snapshot()
                size = 192          # who stays in its group keeps the slot
                rows = []
                for old, new in zip(active, wanted):
                    row = []
                    for start in (0, size):
                        inside = set(new[start:start + size])
                        coming = iter(sorted(inside - set(old[start:start + size])))
                        row += [e if e in inside else next(coming) for e in old[start:start + size]]
                    rows.append(tuple(row))
                proposal = epoch, plan_expert_transfers(active, tuple(rows), etp=4)
            if proposal is not None:
                self.publish_live(proposal)

    def pause_for_placement(self) -> None:
        """Finish old-epoch observations after the scheduler has fenced serving work."""
        self.active = False
        if self.write is not None:
            self.write.result()
            self.write = None
        if self.copy_pending:
            # The scheduler fenced the serving stream, not the snapshot's private copy stream: wait for its landing.
            self.usage.synchronize_snapshot()
            snapshot = self.usage.poll_snapshot()
            if snapshot is None:
                raise RuntimeError("expert usage snapshot was not ready at the placement fence")
            self.history.record(snapshot.tolist())
            self.copy_pending = False
        if not self.usage.request_snapshot():
            raise RuntimeError("expert usage snapshot already owns the placement boundary buffer")
        self.usage.synchronize_snapshot()
        snapshot = self.usage.poll_snapshot()
        if snapshot is None:
            raise RuntimeError("expert usage could not finish the placement boundary snapshot")
        self.history.record(snapshot.tolist())

    def resume_after_placement(self) -> None:
        self.next_poll = monotonic() + 0.25
        self.active = True

    def abort_startup(self) -> None:
        """Release CPU owners before serving, when no snapshot writes can have started."""
        if self.active or self.write is not None or self.copy_pending:
            raise RuntimeError("cannot abort an active expert observer as startup")
        finish((self.worker.shutdown, self.history.close))

    def finish(self) -> None:
        """Called after admission closes and the engine fences its last model work."""
        self.active = False
        finish((self._finish_pending, self.worker.shutdown, self.history.close))

    def _finish_pending(self) -> None:
        if self.write is not None:
            self.write.result()
        if self.copy_pending:
            self.usage.synchronize_snapshot()       # its private copy stream, whatever fence the caller made
            snapshot = self.usage.poll_snapshot()
            if snapshot is None:
                raise RuntimeError("final expert usage snapshot did not finish behind the device fence")
            self.history.record(snapshot.tolist())
        if not self.usage.request_snapshot():
            raise RuntimeError("final expert usage snapshot buffer is already owned")
        self.usage.synchronize_snapshot()
        snapshot = self.usage.poll_snapshot()
        if snapshot is None:
            raise RuntimeError("final expert usage snapshot did not finish after synchronization")
        self._record(snapshot, closing=True)
