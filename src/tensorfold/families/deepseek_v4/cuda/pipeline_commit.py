"""Private TP4+PP2 commit protocol for one prepared speculative frame.

The logical frame comes from the cohort's prepared verification. Its live
slots are in Step order. A stage owner can translate those decisions to its
own page table and synthesize skip counts for dead scratch rows. The protocol
neither creates backups nor repairs partially applied commits.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
import struct
from threading import Lock
import time
from typing import NamedTuple

from tensorfold.cuda.rank_protocol import MAX_MESSAGE_BYTES

from .pipeline_transport import _MAX_SEQUENCE, _MAX_STORE_TIMEOUT_S, _WORLD, _agree

_SLOT = struct.Struct("<II")
_SEQUENCE = struct.Struct("<Q")
_ENVELOPE = struct.Struct("<II")
_MAX_FIELD = (1 << 32) - 1


@dataclass(frozen=True, slots=True)
class PipelineVerifyFrame:
    sequence: int
    logical_frame: bytes
    inputs: tuple[tuple[int, int], ...]  # (live slot, actual verified inputs including the anchor)


class PipelineCommitReceipt(NamedTuple):
    sequence: int
    decisions: tuple[tuple[int, int], ...]  # (live slot, kept inputs including the anchor if retained)


class PipelineCommit:
    """Validate on both stages, then hold the lease through all eight fences.

    Only rank zero supplies decisions. All owners first check the same
    ordered tuple without writing. All-rank agreement then permits those
    writes. Each owner submits its receipt only after its local fence proves
    completion. The returned receipt permits output publication on rank zero
    and release of the associated speculative scratch on every rank.

    Callers hold the same stage owner and scratch from prepare through the
    receipt. A failed commit poisons this owner. It may already have partial
    state changes, so callers abort and fence the cohort before
    releasing retained owners. Native blocking calls still need process
    containment owned by the cohort.
    """

    def __init__(self, world, namespace: bytes, *, slots: int, max_inputs: int,
                 max_frame_bytes: int, timeout_s: float):
        if (type(world.world) is not int or world.world != _WORLD or type(world.rank) is not int
                or not 0 <= world.rank < _WORLD or type(namespace) is not bytes or len(namespace) != 16):
            raise ValueError("DeepSeek PP2 commit requires eight ordered ranks in a fresh cohort")
        if (type(slots) is not int or not 0 < slots <= _MAX_FIELD
                or type(max_inputs) is not int or not 0 < max_inputs <= _MAX_FIELD
                or type(max_frame_bytes) is not int or not 0 < max_frame_bytes
                <= MAX_MESSAGE_BYTES - _ENVELOPE.size - _SEQUENCE.size - 2 * _SLOT.size * slots):
            raise ValueError("DeepSeek PP2 commit requires bounded slot, input and byte capacities")
        if type(timeout_s) not in (float, int) or not 0 < timeout_s <= _MAX_STORE_TIMEOUT_S:
            raise ValueError("DeepSeek PP2 commit timeout exceeds the positive signed-millisecond Store envelope")
        self._world = world
        self._prefix = f"tensorfold/ds41/pp2-commit/v1/{namespace.hex()}"
        self._slots, self._max_inputs, self._max_frame_bytes = slots, max_inputs, max_frame_bytes
        self._timeout_s = timeout_s
        self._entry = Lock()
        self._pending = None
        self._next = 0
        self._failed = self._closed = False

    def prepare(self, frame: PipelineVerifyFrame, *, check, apply, fence):
        """Hold the frame until its commit and every peer's receipt completes.

        ``check(frame, decisions)`` validates the local owner and rejects a
        poisoned preparation without mutation. ``apply(frame, decisions)``
        submits its local commit. ``fence(deadline)`` must return True only
        after proving completion and checking sticky device errors. It must
        keep scratch leased through cohort acknowledgement.
        The deadline is absolute monotonic seconds. Keep ownership until the
        receipt returns, even if the delegate's local work has completed.
        """
        if not self._entry.acquire(blocking=False):
            raise RuntimeError("DeepSeek PP2 commit frame is still owned by a caller")
        try:
            if self._closed or self._failed or self._pending is not None:
                raise RuntimeError("DeepSeek PP2 commit is retired, poisoned or already prepared")
            if (type(frame) is not PipelineVerifyFrame or type(frame.sequence) is not int
                    or frame.sequence != self._next or frame.sequence > _MAX_SEQUENCE
                    or type(frame.logical_frame) is not bytes or not 0 < len(frame.logical_frame) <= self._max_frame_bytes
                    or type(frame.inputs) is not tuple or not 0 < len(frame.inputs) <= self._slots
                    or not all(callable(callback) for callback in (check, apply, fence))):
                raise ValueError("DeepSeek PP2 invalid verification frame, sequence or stage owner")
            seen = set()
            for item in frame.inputs:
                if type(item) is not tuple or len(item) != 2:
                    raise ValueError("DeepSeek PP2 verification requires ordered slot/input pairs")
                slot, inputs = item
                if (type(slot) is not int or not 0 <= slot < self._slots or slot in seen
                        or type(inputs) is not int or not 0 < inputs <= self._max_inputs):
                    raise ValueError("DeepSeek PP2 verification requires distinct live slots and bounded inputs")
                seen.add(slot)
            self._pending = (frame, check, apply, fence)
        finally:
            self._entry.release()

    def _validate_decisions(self, frame, decisions):
        if type(decisions) is not tuple or len(decisions) != len(frame.inputs):
            raise ValueError("DeepSeek PP2 decisions must match the prepared slot count")
        for item, (slot, inputs) in zip(decisions, frame.inputs, strict=True):
            if (type(item) is not tuple or len(item) != 2 or type(item[0]) is not int or item[0] != slot
                    or type(item[1]) is not int or not 0 <= item[1] <= inputs):
                raise ValueError("DeepSeek PP2 decisions must match prepared slot order and input counts")

    @staticmethod
    def _remaining(deadline):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("DeepSeek PP2 commit timed out")
        return remaining

    def commit(self, sequence: int, decisions=None) -> PipelineCommitReceipt:
        if not self._entry.acquire(blocking=False):
            raise RuntimeError("DeepSeek PP2 commit frame is still owned by a caller")
        try:
            if self._closed or self._failed:
                raise RuntimeError("DeepSeek PP2 commit is retired or poisoned")
            if self._pending is None or type(sequence) is not int or sequence != self._next:
                raise ValueError("DeepSeek PP2 commit requires the current prepared sequence")
            frame, check, apply, fence = self._pending
            world = self._world
            deadline = time.monotonic() + self._timeout_s
            remaining = lambda: self._remaining(deadline)
            key = f"{self._prefix}/decisions/{sequence}"
            identity = _SEQUENCE.pack(sequence)
            if not world.rank:
                self._validate_decisions(frame, decisions)
                wire = identity + b"".join(_SLOT.pack(*item) for item in decisions)
                world.store.set(key, wire)
            else:
                if decisions is not None:
                    raise ValueError("DeepSeek PP2 commit decisions belong to rank zero")
                world.store.wait([key], timedelta(seconds=remaining()))
                wire = world.store.get(key)
                if (len(wire) != _SEQUENCE.size + _SLOT.size * len(frame.inputs)
                        or not wire.startswith(identity)):
                    raise ValueError("DeepSeek PP2 decision frame belongs to another sequence or slot count")
                decisions = tuple(_SLOT.iter_unpack(wire[_SEQUENCE.size:]))
                self._validate_decisions(frame, decisions)

            remaining()
            check(frame, decisions)
            admission = (_ENVELOPE.pack(len(frame.logical_frame), len(frame.inputs)) + frame.logical_frame
                         + b"".join(_SLOT.pack(*item) for item in frame.inputs) + wire)
            _agree(world, self._prefix + "/prepare", sequence, admission, remaining,
                   mismatch="DeepSeek PP2 prepared commit frames disagree")
            # Peers have decoded the decision by the time they offer admission bytes.
            if not world.rank:
                world.store.delete_key(key)
            remaining()
            apply(frame, decisions)
            if fence(deadline) is not True:
                raise RuntimeError("DeepSeek PP2 stage commit did not finish its local fence")
            remaining()
            _agree(world, self._prefix + "/receipt", sequence, wire, remaining,
                   mismatch="DeepSeek PP2 fenced commit receipts disagree")
            remaining()
            self._pending = None
            self._next += 1
            return PipelineCommitReceipt(sequence, decisions)
        except BaseException:
            if not self._closed:
                self._failed = True
            raise
        finally:
            self._entry.release()

    def poison(self):
        """Refuse further operations after an outer verification or cohort error."""
        if not self._entry.acquire(blocking=False):
            raise RuntimeError("DeepSeek PP2 commit frame is still owned by a caller")
        try:
            if not self._closed:
                self._failed = True
        finally:
            self._entry.release()

    def close(self):
        """Drop a prepared or poisoned owner's callbacks only after fenced retirement."""
        if not self._entry.acquire(blocking=False):
            raise RuntimeError("DeepSeek PP2 commit frame is still owned by a caller")
        try:
            if (self._failed or self._pending is not None) and not self._world.retired:
                raise RuntimeError("DeepSeek PP2 commit needs an aborted and fenced cohort")
            self._closed = True
            self._pending = None
        finally:
            self._entry.release()
