"""Private stage-owned PP2 proposal and verdict receipts for one pending lane."""

from contextlib import contextmanager
from datetime import timedelta
from hashlib import sha256
import struct
from threading import Lock
from time import monotonic

from tensorfold.cleanup import raise_failures
from tensorfold.cuda.rank_protocol import MAX_MESSAGE_BYTES

from .pipeline_commit import PipelineCommitReceipt
from .pipeline_transport import _MAX_SEQUENCE, _MAX_STORE_TIMEOUT_S
from .weights import LOCAL_PIPELINE_TP


_OUTPUT = LOCAL_PIPELINE_TP
_WORLD = 2 * _OUTPUT
_HEADER = struct.Struct("<QBBBBI32s")  # sequence, phase, depth, room, count, slot, command digest
_PROPOSAL, _VERDICT = 1, 2


class PipelineDraftReceipts:
    """Borrow the cohort Store and its unique namespace until retirement.

    Output ranks agree on proposal IDs. Only the output stage leader
    publishes the target verdict. Every rank receives both before returning
    its prepared lease to PipelineDispatch. The existing commit receipt
    proves all ranks consumed both packets, with no additional ACK.
    """

    def __init__(self, world, namespace: bytes, *, slots: int, vocabulary: int, timeout_s: float):
        if (type(world.world) is not int or world.world != _WORLD or type(world.rank) is not int
                or not 0 <= world.rank < _WORLD or world.retired
                or type(namespace) is not bytes or len(namespace) != 16
                or type(slots) is not int or not 0 < slots <= 32
                or type(vocabulary) is not int or not 0 < vocabulary <= 1 << 24
                or type(timeout_s) not in (int, float) or not 0 < timeout_s <= _MAX_STORE_TIMEOUT_S):
            raise ValueError("DeepSeek PP2 draft receipts require a bounded live cohort")
        self._world, self._rank = world, world.rank
        self._slots, self._vocabulary, self._timeout_s = slots, vocabulary, timeout_s
        self._prefix = f"tensorfold/ds41/pp2-draft-ids/v1/{namespace.hex()}"
        self._next = 0
        self._binding = self._proposals = self._emitted = None
        self._entry = Lock()
        self._closed = self._failed = False

    @contextmanager
    def _exclusive(self):
        if not self._entry.acquire(blocking=False):
            raise RuntimeError("DeepSeek PP2 draft receipts are still owned by a caller")
        try:
            yield
        finally:
            self._entry.release()

    def _root(self, phase):
        return f"{self._prefix}/{self._next}/{phase}"

    def _require_live(self):
        if self._closed or self._failed or self._world.retired:
            raise RuntimeError("DeepSeek PP2 draft receipts are retired or poisoned")

    def _header(self, phase, count):
        slot, depth, room, digest = self._binding
        return _HEADER.pack(self._next, phase, depth, room, count, slot, digest)

    def _tokens(self, values, phase):
        _, depth, room, _ = self._binding
        exact = phase == _PROPOSAL
        if (type(values) is not tuple or not (len(values) == depth if exact else 1 <= len(values) <= room)
                or any(type(token) is not int or not 0 <= token < self._vocabulary for token in values)):
            raise ValueError("DeepSeek PP2 draft receipt contains invalid token IDs or count")
        if not exact and values[:-1] != self._proposals[:len(values) - 1]:
            raise ValueError("DeepSeek PP2 verdict does not retain its verified proposal prefix")

    def _encode(self, phase, values):
        self._tokens(values, phase)
        return self._header(phase, len(values)) + struct.pack(f"<{len(values)}I", *values)

    def _decode(self, phase, packet):
        if not _HEADER.size <= len(packet) <= _HEADER.size + 24:
            raise ValueError("DeepSeek PP2 draft receipt has a truncated or oversized packet")
        count = _HEADER.unpack_from(packet)[4]
        if packet[:_HEADER.size] != self._header(phase, count) or len(packet) != _HEADER.size + count * 4:
            raise ValueError("DeepSeek PP2 draft receipt names another command or phase")
        if not count:
            raise ValueError("DeepSeek PP2 output leader rejected the draft receipt")
        result = struct.unpack_from(f"<{count}I", packet, _HEADER.size)
        self._tokens(result, phase)
        return result

    @staticmethod
    def _remaining(deadline):
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("DeepSeek PP2 draft receipt exceeded its deadline")
        return timedelta(seconds=remaining)

    def _reject(self, key, phase, primary):
        try:
            self._world.store.set(key, self._header(phase, 0))
        except BaseException as cleanup:
            raise_failures(primary, [cleanup])

    def _publish(self, phase, local, deadline):
        store, root = self._world.store, self._root(phase)
        key = root + "/result"
        try:
            packet = self._encode(phase, local)
            if phase == _PROPOSAL:
                peers = [f"{root}/{rank}" for rank in range(_OUTPUT + 1, _WORLD)]
                store.wait(peers, self._remaining(deadline))
                replies = store.multi_get(peers)
                if len(replies) != len(peers) or any(reply != packet for reply in replies):
                    raise ValueError("DeepSeek PP2 output ranks disagree on proposed tokens")
                for peer in peers:
                    if not store.delete_key(peer):
                        raise RuntimeError("DeepSeek PP2 proposal offer lost before retirement")
            self._remaining(deadline)
        except BaseException as primary:
            self._reject(key, phase, primary)
            raise
        # A failed set may have delivered. Keep its result immutable. The
        # existing commit cannot admit a missing local owner.
        store.set(key, packet)
        self._remaining(deadline)
        return local

    def _exchange(self, phase, local):
        store = self._world.store
        root = self._root(phase)
        deadline = monotonic() + self._timeout_s
        if self._rank == _OUTPUT:
            return self._publish(phase, local, deadline)
        if phase == _PROPOSAL and self._rank > _OUTPUT:
            key = f"{root}/{self._rank}"
            try:
                packet = self._encode(phase, local)
            except ValueError as primary:
                self._reject(key, phase, primary)
                raise
            store.set(key, packet)
        elif local is not None:
            raise ValueError("DeepSeek PP2 rank cannot publish this stage's draft result")
        key = root + "/result"
        store.wait([key], self._remaining(deadline))
        packet = store.get(key)
        self._remaining(deadline)
        result = self._decode(phase, packet)
        if phase == _PROPOSAL and self._rank > _OUTPUT and result != local:
            raise ValueError("DeepSeek PP2 proposal result differs from this output rank's proposal")
        return result

    def proposals(self, sequence: int, command: bytes, *, slot: int, depth: int, room: int, local=None):
        with self._exclusive():
            self._require_live()
            if (self._binding is not None or type(sequence) is not int or sequence != self._next
                    or sequence > _MAX_SEQUENCE or type(command) is not bytes or not 0 < len(command) <= MAX_MESSAGE_BYTES
                    or type(slot) is not int or not 0 <= slot < self._slots
                    or type(depth) is not int or not 1 <= depth <= 5 or type(room) is not int or not 1 <= room <= depth + 1):
                raise ValueError("DeepSeek PP2 proposal receipt does not match the next bounded command")
            self._binding = slot, depth, room, sha256(command).digest()
            try:
                self._proposals = self._exchange(_PROPOSAL, local)
            except BaseException:
                self._failed = True
                raise
            return self._proposals

    def verdict(self, sequence: int, local=None):
        with self._exclusive():
            self._require_live()
            if type(sequence) is not int or sequence != self._next or self._proposals is None or self._emitted is not None:
                raise ValueError("DeepSeek PP2 verdict requires the current pending proposal receipt")
            try:
                self._emitted = self._exchange(_VERDICT, local)
            except BaseException:
                self._failed = True
                raise
            return self._emitted

    def retire(self, receipt: PipelineCommitReceipt):
        """Called by the prepared lease only after the actual fenced commit."""
        with self._exclusive():
            self._require_live()
            if (self._emitted is None or type(receipt) is not PipelineCommitReceipt or receipt.sequence != self._next
                    or receipt.decisions not in (((self._binding[0], 0),), ((self._binding[0], len(self._emitted)),))):
                raise ValueError("DeepSeek PP2 draft receipts need the current same-slot fenced commit")
            try:
                if self._rank == _OUTPUT:
                    for phase in (_PROPOSAL, _VERDICT):
                        if not self._world.store.delete_key(self._root(phase) + "/result"):
                            raise RuntimeError("DeepSeek PP2 committed draft receipt disappeared before retirement")
            except BaseException:
                self._failed = True
                raise
            self._binding = self._proposals = self._emitted = None
            self._next += 1

    def close(self):
        with self._exclusive():
            if (self._failed or self._binding is not None) and not self._world.retired:
                raise RuntimeError("DeepSeek PP2 draft receipts require an aborted and fenced cohort")
            # The Store is borrowed. On abort, its owner retires at most this
            # one frame's keys, and the namespace is never reused.
            self._closed = True
            self._binding = self._proposals = self._emitted = None
