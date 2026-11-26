"""Cohort placement transactions on Gemma's scheduler-owned device stream."""

from dataclasses import dataclass
from enum import IntEnum
from hashlib import sha256
from itertools import chain
import struct
from threading import Lock

from tensorfold.cuda.expert_transfer import plan_expert_transfers


class Phase(IntEnum):
    READY = 1
    APPLIED = 2
    ABORTED = 3


_RECEIPT = struct.Struct("<4sBBBBqqq32s32s")
_VERSION = b"GE01"
MAX_EPOCH = (1 << 63) - 1


def _digest(placement, etp):
    rows, width = len(placement), len(placement[0])
    digest = sha256(b"tensorfold.gemma4-sm70.nvfp4-placement.v1\0")
    digest.update(struct.pack("<III", etp, rows, width))
    row_bytes = struct.Struct(f"<{width}H")
    for row in placement:
        digest.update(row_bytes.pack(*row))
    return digest.digest()


@dataclass(frozen=True, slots=True)
class Transaction:
    current: int
    target: int
    nonce: int
    source: bytes
    destination: bytes

    def values(self):
        return self.current, self.target, self.nonce

    def receipt(self, phase, rank, etp, *, refused=False):
        return _RECEIPT.pack(_VERSION, phase, rank, etp, int(refused), *self.values(), self.source, self.destination)


@dataclass(slots=True)
class _Prepared:
    transaction: Transaction
    movement: object | None


class LiveExpertPlacement:
    def __init__(self, engine, mover, *, epoch, operation):
        self.engine = engine
        self.mover = mover
        self.etp = engine.expert_tensor_parallel_size
        self.epoch = epoch
        self.operation = operation
        self.nonce = 0
        self.prepared = None

    def _transaction(self, proposed, nonce):
        return Transaction(self.epoch, self.epoch + 1, nonce, _digest(self.mover.placement, self.etp),
                           _digest(proposed, self.etp))

    def _round_trip(self, phase, transaction, ids=()):
        engine = self.engine
        local = engine.announce(self.operation, int(phase), *transaction.values(), ids)
        receipts = (local, *engine.pipes.acknowledgments())
        if len(receipts) != engine.world:
            raise RuntimeError("Gemma expert placement requires one receipt from every rank")
        refused = []
        for rank, actual in enumerate(receipts):
            if actual == transaction.receipt(phase, rank, self.etp):
                continue
            if phase == Phase.READY and actual == transaction.receipt(phase, rank, self.etp, refused=True):
                refused.append(rank)
                continue
            raise RuntimeError(f"Gemma expert placement received a mismatched {phase.name} receipt from rank {rank}")
        return refused

    def apply(self, plan, *, expected_epoch, history):
        """Leader only, after the scheduler holds arrivals and drains borrowers."""
        engine = self.engine
        if engine.rank != 0 or self.prepared is not None or engine.part is not None:
            raise RuntimeError("Gemma expert placement requires the drained leader")
        if not history.validate_live_placement(plan, expected_epoch=expected_epoch):
            return False
        if expected_epoch != self.epoch or plan.current != self.mover.placement or plan.etp != self.etp:
            raise RuntimeError("Gemma expert placement disagrees with the durable epoch")
        if self.epoch == MAX_EPOCH or self.nonce == MAX_EPOCH:
            return False

        transaction = self._transaction(plan.proposed, self.nonce + 1)
        try:
            refused = self._round_trip(Phase.READY, transaction, tuple(chain.from_iterable(plan.proposed)))
            if refused:
                self._round_trip(Phase.ABORTED, transaction)
                return False
            engine.decoder.retire_placement_prefixes()
            self._round_trip(Phase.APPLIED, transaction)
            if history.commit_live_placement(plan, expected_epoch=expected_epoch) != self.epoch:
                raise RuntimeError("Gemma durable expert placement disagrees with the applied epoch")
        except BaseException as error:
            engine.decoder.broken = error
            raise
        return True

    def handle(self, phase_code, current, target, nonce, ids):
        """Apply or acknowledge a single bounded command on this rank."""
        phase = Phase(phase_code)
        if phase == Phase.READY:
            return self._prepare(current, target, nonce, ids)
        pending = self.prepared
        if ids or pending is None or pending.transaction.values() != (current, target, nonce):
            raise RuntimeError("Gemma expert placement command does not match a prepared transfer")
        if phase == Phase.ABORTED:
            if pending.movement is not None:
                self.mover.abort(pending.movement)
        else:
            if pending.movement is None or self.engine.part is not None:
                raise RuntimeError("Gemma expert placement cannot apply a refused or active transfer")
            self.engine.fence_expert_placement()
            self.engine.release_expert_host_prefixes()
            self.engine.expert_memory_sample("decode-resources-retained")
            self.mover.apply(pending.movement)
            self.engine.comm.barrier()
            self.engine.expert_memory_sample("weights-moved")
            self.engine.refresh_expert_decode()
            self.epoch = target
        self.prepared = None
        return pending.transaction.receipt(phase, self.engine.rank, self.etp)

    def _prepare(self, current, target, nonce, ids):
        from torch import OutOfMemoryError

        engine = self.engine
        if (self.prepared is not None or engine.part is not None or current != self.epoch
                or target != current + 1 or target > MAX_EPOCH or not self.nonce < nonce <= MAX_EPOCH):
            raise RuntimeError("Gemma expert placement prepare found stale or active rank work")
        layers, experts = len(self.mover.placement), len(self.mover.placement[0])
        if len(ids) != layers * experts:
            raise ValueError("Gemma expert placement frame has the wrong geometry")
        proposed = tuple(tuple(ids[i:i + experts]) for i in range(0, len(ids), experts))
        plan = plan_expert_transfers(self.mover.placement, proposed, etp=self.etp)
        transaction = self._transaction(proposed, nonce)
        self.nonce = nonce
        engine.fence_expert_placement()
        engine.verify_expert_decode_resources()
        try:
            movement = self.mover.prepare(plan)
        except OutOfMemoryError:
            # Preflight allocates only staging maps. A refused rank leaves its
            # placement and mover untouched and participates in the abort.
            movement = None
        self.prepared = _Prepared(transaction, movement)
        return transaction.receipt(Phase.READY, engine.rank, self.etp, refused=movement is None)


class ExpertMaintenance:
    """Coalesce proposals from the history writer until the scheduler can drain."""

    def __init__(self, engine, history, *, minimum_routes):
        self.engine = engine
        self.history = history
        self.minimum_routes = minimum_routes
        self._lock = Lock()
        self._pending = None
        self._refused = None

    def after_flush(self):
        """The history writer plans on CPU and publishes at most one pending plan."""
        engine = self.engine
        scheduler = engine.scheduler
        if engine._closed or scheduler is None:
            return
        proposal = self.history.live_recommendation(minimum_routes=self.minimum_routes)
        if proposal is None:
            return

        def publish():
            epoch, plan = proposal
            with self._lock:
                if self._refused != (epoch, plan.proposed):
                    self._pending = proposal

        try:
            scheduler.request_runtime(publish)
        except RuntimeError:
            if not engine._closed:
                raise

    def boundary(self, closing, occupied):
        """Run from the worker with publication and transport locks released."""
        with self._lock:
            if closing:
                self._pending = None
            if self._pending is None:
                return False
            epoch, plan = self._pending
            if self._refused == (epoch, plan.proposed):
                self._pending = None
                return False
            if occupied:
                return True
            self._pending = None
        engine = self.engine
        placement = engine.live_expert_placement
        if placement.epoch != epoch or placement.mover.placement != plan.current:
            return False
        try:
            engine.fence_expert_placement()
            engine.expert_observer.pause_for_placement()
            if not placement.apply(plan, expected_epoch=epoch, history=self.history):
                with self._lock:
                    self._refused = epoch, plan.proposed
            engine.expert_observer.resume_after_placement()
        except BaseException as error:
            engine.decoder.broken = error
            raise
        return False
