"""Private, same-host D0 command owner for one eager TP4+PP2 cohort.

Rank zero supplies the only command stream. Physical pages never cross a
rank boundary. A command enters the next round only after all eight owners
complete it. A partial operation poisons the cohort; its launcher must abort
and fence the borrowed communicators before retiring target storage.
"""

from dataclasses import dataclass
from hashlib import sha256
import struct
from threading import Lock
from typing import Callable

import torch

from tensorfold.cuda.control_pipes import ControlPipes
from tensorfold.cuda.sampling import validate_policy
from tensorfold.engine.exact_sampling import Sampling

from .pipeline_commit import PipelineCommit, PipelineCommitReceipt, PipelineVerifyFrame
from .pipeline_decode import DecodeRow, PipelineDecode
from .pipeline_transport import _MAX_SEQUENCE
from .target import BLOCK, DECODE_MAX, Step
from .weights import LOCAL_PIPELINE_TP

_WORLD = 2 * LOCAL_PIPELINE_TP
_ATTACH, _STEP, _DETACH, _STOP, _PREFILL = range(5)
_VERIFY = 6  # 5 is reserved by the independent two-ready D0 diagnostic.
_DRAFT = struct.Struct("<IQII?")
_EOS_DIGEST_BYTES = 32
_COMMAND = struct.Struct("<QB")
_HANDLE = struct.Struct("<IQ")
_WIDTH = struct.Struct("<I")
_POLICY = struct.Struct("<?QdIdd")
_NO_POLICY = (False, 0, 0.0, 0, 0.0, 0.0)


@dataclass(frozen=True, slots=True)
class PipelineSlot:
    slot: int
    generation: int


@dataclass(frozen=True, slots=True)
class PipelineInput:
    handle: PipelineSlot
    ids: tuple[int, ...]
    sampling: Sampling | None = None


@dataclass(frozen=True, slots=True)
class PipelineDraftRequest:
    handle: PipelineSlot
    position: int
    anchor: int
    depth: int
    room: int
    stop_eos: bool
    sampling: Sampling | None = None


@dataclass(frozen=True, slots=True)
class PipelinePreparedDraft:
    """One borrowed stage lease, retained through retire or cohort abort.

    Each producer returns the reachable emission prefix, stopping at the first
    EOS when requested under the cohort's admitted EOS table.
    """

    proposed: tuple[int, ...]
    emitted: tuple[int, ...]
    check: Callable[[int], None]
    apply: Callable[[int], None]
    fence: Callable[[float], bool]
    retire: Callable[[PipelineCommitReceipt], None]


@dataclass(frozen=True, slots=True)
class PipelineCapacity:
    slots: int
    pages: int
    context: int
    max_tokens: int
    vocabulary: int


@dataclass(slots=True)
class _Live:
    capacity: int
    cursor: int = 0
    prefill_done: bool = False
    owed: int | None = None


class PipelineDispatch:
    """One serialized leader or follower per rank, with exclusive use of a fresh target.

    A prompt uses one lane. It may span ordered unscored chunks before its
    final, scored step. Decode accepts one owed token per lane. Capacity
    includes the last emitted token even though that choice need not be fed
    back. Cancellation is an ordered detach at a command boundary. STOP
    succeeds only after every attached slot retires.

    The launcher must bind one checkpoint and geometry across the cohort
    before constructing this owner, including context, ETP, slots, page count
    and token bounds. It also owns the worker watchdog and communicator abort.
    """

    def __init__(self, world, target, namespace: bytes, *, vocabulary: int, timeout_s: float, prepare_draft=None,
                 draft_eos: tuple[int, ...] = (), native_draft=None):
        stage = target.w.stage
        group = target.c
        slots, max_tokens = target.slots - 1, target.max_tokens
        if (world.world != _WORLD or not 0 <= world.rank < _WORLD or stage is None
                or stage.index != world.rank // LOCAL_PIPELINE_TP or target.device != world.device
                or group.size != LOCAL_PIPELINE_TP or group.world.rank != world.rank % LOCAL_PIPELINE_TP
                or group.world.device != world.device or group.world.retired or world.retired
                or not 0 < slots <= 32 or not slots <= max_tokens <= 8192 or target.pool.owned
                or not 1 <= target.context <= 1_048_576 or target.index_context != target.context):
            raise ValueError("DeepSeek PP2 dispatch requires a fresh stage target and bounded same-host geometry")
        self._native_draft = native_draft
        if native_draft is not None:
            from .pipeline_native_draft import PipelineNativeDraft

            if (type(native_draft) is not PipelineNativeDraft or not native_draft.ready
                    or native_draft.target is not target or native_draft.world is not world
                    or native_draft.eos != draft_eos or slots != 1 or prepare_draft is not None):
                raise ValueError("DeepSeek PP2 native draft setup does not own this dispatcher")
            prepare_draft = self._prepare_native_draft
        if prepare_draft is not None and (not callable(prepare_draft) or max_tokens < 2):
            raise ValueError("DeepSeek PP2 needs an explicit stage-local draft preparation owner")
        if (type(draft_eos) is not tuple or draft_eos and prepare_draft is None
                or any(type(token) is not int or not 0 <= token < vocabulary for token in draft_eos)):
            raise ValueError("DeepSeek PP2 requires the bound draft producer's EOS token table")
        self._draft_eos = draft_eos
        self._draft_eos_stamp = (sha256(struct.pack(f"<{len(draft_eos)}I", *draft_eos)).digest()
                                 if prepare_draft is not None else None)
        self._world, self._target, self._slot_count = world, target, slots
        self._max_tokens, self._vocabulary, self._timeout_s = max_tokens, vocabulary, timeout_s
        step_bytes = _WIDTH.size + slots * (_HANDLE.size + _WIDTH.size + _POLICY.size) + max_tokens * 4
        frame_bytes = _COMMAND.size + step_bytes
        if prepare_draft is not None:
            frame_bytes = max(frame_bytes, _COMMAND.size + _HANDLE.size + _DRAFT.size + _POLICY.size + _EOS_DIGEST_BYTES)
        self._decode = PipelineDecode(world, group if stage.owns_output else None, namespace,
                                      max_tokens=max_tokens, max_rows=slots,
                                      max_frame_bytes=frame_bytes + 4096, vocabulary=vocabulary, timeout_s=timeout_s)
        try:
            self._draft_commit = (PipelineCommit(world, namespace, slots=slots, max_inputs=6,
                                                 max_frame_bytes=frame_bytes + 64, timeout_s=timeout_s)
                                  if prepare_draft is not None else None)
            self._pipes = ControlPipes(world.store, world.rank, _WORLD, timeout_s=timeout_s,
                                       max_frame=frame_bytes, max_ack=32)
        except BaseException:
            self._decode.close()
            raise
        self._prepare_draft = prepare_draft
        self._draft_sequence = 0
        self._live: dict[PipelineSlot, _Live] = {}
        self._generations = [0] * slots
        self._sequence = self._step_sequence = 0
        self._lock = Lock()
        self._failed = self._stopped = self._closed = False

    @property
    def capacity(self) -> PipelineCapacity:
        if self._world.rank != 0:
            raise RuntimeError("only the DeepSeek PP2 leader reserves scheduler capacity")
        return PipelineCapacity(self._slot_count, self._target.pool.pages, self._target.context,
                                self._max_tokens, self._vocabulary)

    def _handle(self, handle):
        if (type(handle) is not PipelineSlot or type(handle.slot) is not int
                or not 0 <= handle.slot < self._slot_count or type(handle.generation) is not int
                or not 0 < handle.generation <= _MAX_SEQUENCE):
            raise ValueError("invalid DeepSeek PP2 slot identity")
        return _HANDLE.pack(handle.slot, handle.generation)

    def _attach(self, handle, capacity):
        payload = self._handle(handle)
        slot = handle.slot
        if (handle.generation != self._generations[slot] + 1 or slot in self._target.pool.owned
                or type(capacity) is not int or not 2 <= capacity <= self._target.context):
            raise ValueError("invalid DeepSeek PP2 slot grant")
        if -(-capacity // BLOCK) > len(self._target.pool.free):
            raise MemoryError("DeepSeek PP2 slot grant exceeds local page capacity")
        return payload + _WIDTH.pack(capacity)

    def _set_slot(self, handle, capacity):
        target = self._target
        target.pool.attach(handle.slot, capacity)
        target.reset_slot(handle.slot)
        if self._native_draft is not None:
            self._native_draft.reset_slot(handle.slot)
        torch.cuda.current_stream(target.device).synchronize()
        self._generations[handle.slot] = handle.generation
        self._live[handle] = _Live(capacity)

    def _drop_slot(self, handle):
        target = self._target
        target.reset_slot(handle.slot)
        if self._native_draft is not None:
            self._native_draft.reset_slot(handle.slot)
        torch.cuda.current_stream(target.device).synchronize()
        target.pool.detach(handle.slot)
        del self._live[handle]

    def _step(self, inputs, *, unscored=False):
        if (type(inputs) is not tuple or not 0 < len(inputs) <= self._slot_count
                or unscored and len(inputs) != 1):
            raise ValueError("invalid DeepSeek PP2 input row count")
        payload = bytearray(_WIDTH.pack(len(inputs)))
        seen, rows, ends = set(), [], []
        total = 0
        for item in inputs:
            if type(item) is not PipelineInput:
                raise ValueError("invalid DeepSeek PP2 input lane")
            handle_bytes = self._handle(item.handle)
            live = self._live.get(item.handle)
            if (live is None or item.handle in seen or type(item.ids) is not tuple
                    or not 0 < len(item.ids) <= self._max_tokens - total
                    or any(type(token) is not int or not 0 <= token < self._vocabulary for token in item.ids)):
                raise ValueError("invalid DeepSeek PP2 input token row")
            if (not live.prefill_done and len(inputs) != 1
                    or live.prefill_done and (unscored or len(item.ids) != 1
                                               or self._world.rank == 0 and item.ids[0] != live.owed)):
                raise ValueError("DeepSeek PP2 needs a prompt chunk or a committed continuation token")
            seen.add(item.handle)
            count = len(item.ids)
            end = live.cursor + count
            if end + int(unscored) >= live.capacity:
                raise ValueError("DeepSeek PP2 input or next token exceeds its slot grant")
            total += count
            policy = item.sampling
            if policy is not None and (unscored or type(policy) is not Sampling):
                raise ValueError("invalid DeepSeek PP2 sampling policy")
            if not unscored:
                validate_policy((end,), policy)
                rows.append(DecodeRow(total - 1, end, policy))
            controls = _NO_POLICY if policy is None else (
                True, policy.seed & _MAX_SEQUENCE, policy.temperature, min(policy.top_k, self._vocabulary),
                policy.top_p, policy.min_p)
            payload.extend(handle_bytes)
            payload.extend(_WIDTH.pack(count))
            payload.extend(_POLICY.pack(*controls))
            payload.extend(struct.pack(f"<{count}I", *item.ids))
            ends.append(end)
        return bytes(payload), tuple(rows), tuple(ends), total

    def _read_step(self, payload):
        (size,) = _WIDTH.unpack_from(payload)
        if not 0 < size <= self._slot_count:
            raise ValueError("invalid DeepSeek PP2 step count")
        inputs, offset, remaining = [], _WIDTH.size, self._max_tokens
        for _ in range(size):
            handle = PipelineSlot(*_HANDLE.unpack_from(payload, offset))
            offset += _HANDLE.size
            (count,) = _WIDTH.unpack_from(payload, offset)
            offset += _WIDTH.size
            if not 0 < count <= remaining:
                raise ValueError("invalid DeepSeek PP2 request token count")
            present, *controls = _POLICY.unpack_from(payload, offset)
            offset += _POLICY.size
            ids = struct.unpack_from(f"<{count}I", payload, offset)
            offset += count * 4
            remaining -= count
            inputs.append(PipelineInput(handle, ids, Sampling(*controls) if present else None))
        if offset != len(payload):
            raise ValueError("invalid DeepSeek PP2 step length")
        return tuple(inputs)

    def _materialize(self, inputs, ends):
        target = self._target
        ids, positions, offsets, requests, slots, pages = [], [], [0], [], [], []
        prefill, decode = [], []
        for index, (item, end) in enumerate(zip(inputs, ends, strict=True)):
            count = len(item.ids)
            start = offsets[-1]
            ids.extend(item.ids)
            positions.extend(range(end - count, end))
            requests.extend([index] * count)
            offsets.append(start + count)
            slots.append(item.handle.slot)
            pages.append(target.pool.owned[item.handle.slot])
            if count > DECODE_MAX:
                prefill.append((index, start, start + count, end - 1))
            else:
                decode.extend(range(start, start + count))
        width = max(map(len, pages))
        table = [row + [-1] * (width - len(row)) for row in pages]
        def tensor(values, dtype):
            return torch.tensor(values, dtype=dtype, device=target.device)

        pos = tensor(positions, torch.long)
        return Step(ids=tensor(ids, torch.long), positions=pos, valid=torch.ones_like(pos, dtype=torch.bool),
                    token_req=tensor(requests, torch.int32), qsl=tensor(offsets, torch.int32), qsl_cpu=offsets,
                    num_reqs=len(slots), req_slot=tensor(slots + [target.slots - 1] * 8, torch.int32),
                    block_table=tensor(table, torch.int32), prefill=prefill,
                    decode_index=tensor(decode, torch.long) if prefill else None,
                    single_token_slots=self._live[inputs[0].handle].prefill_done)

    def _forward(self, wire, inputs, prepared):
        _, rows, ends, total = prepared
        target = self._target

        def compute(incoming, score_rows):
            step = self._materialize(inputs, ends)
            if target.w.stage.owns_input:
                return target.forward_stage(step)
            scores = torch.tensor(score_rows, dtype=torch.long, device=target.device) if rows else None
            if self._native_draft is not None:
                return self._native_draft.ordinary_output(step, scores, incoming, ends[0])
            return target.forward_stage(step, scores, boundary=incoming)

        # Scored rows already bind their absolute positions. For an unscored
        # chunk bind its locally derived end as part of transport agreement.
        frame = wire if rows else wire + _WIDTH.pack(ends[0])
        result = self._decode.execute(self._step_sequence, total, frame, rows, compute)
        # The decode fence completed GPU work. The outer command ACK still
        # holds choices until every rank has checked its sticky device status.
        target.lattice.check()
        if (target.rotor_cache is not None and int(target.rotor_cache.status[0])
                or target.hash_state is not None and int(target.hash_state.err)
                or any(int(state.err) for state in target.c2.values())):
            raise RuntimeError("DeepSeek PP2 target reported invalid device state")
        self._step_sequence += 1
        for i, (item, end) in enumerate(zip(inputs, ends, strict=True)):
            live = self._live[item.handle]
            live.cursor = end
            if rows:
                live.prefill_done = True
                if self._world.rank == 0:
                    live.owed = result[i].token
        return result

    @property
    def draft_settlement_enabled(self) -> bool:
        return self._draft_commit is not None

    @property
    def draft_eos(self) -> tuple[int, ...]:
        return self._draft_eos

    def _draft_payload(self, request):
        if type(request) is not PipelineDraftRequest or self._draft_commit is None:
            raise ValueError("DeepSeek PP2 requires a bound speculative owner and request")
        handle = self._handle(request.handle)
        live = self._live.get(request.handle)
        p, anchor, depth, room = request.position, request.anchor, request.depth, request.room
        if (live is None or not live.prefill_done or type(p) is not int or p != live.cursor
                or type(anchor) is not int or not 0 <= anchor < self._vocabulary
                or self._world.rank == 0 and anchor != live.owed):
            raise ValueError("DeepSeek PP2 speculative request has stale slot, cursor or owed anchor")
        if (type(depth) is not int or not 1 <= depth <= min(5, self._max_tokens - 1)
                or type(room) is not int or not 1 <= room <= depth + 1
                or type(request.stop_eos) is not bool or p + max(depth, room) >= live.capacity
                or p + max(depth, 4) >= self._target.context
                or p + depth >= BLOCK * len(self._target.pool.owned[request.handle.slot])):
            raise ValueError("DeepSeek PP2 speculative request exceeds depth, paid room or owned positions")
        policy = request.sampling
        if policy is not None and type(policy) is not Sampling:
            raise ValueError("invalid DeepSeek PP2 speculative sampling policy")
        validate_policy(tuple(range(p + 1, p + depth + 2)), policy)
        controls = _NO_POLICY if policy is None else (
            True, policy.seed & _MAX_SEQUENCE, policy.temperature, min(policy.top_k, self._vocabulary),
            policy.top_p, policy.min_p)
        return (handle + _DRAFT.pack(anchor, p, depth, room, request.stop_eos) + _POLICY.pack(*controls)
                + self._draft_eos_stamp)

    def _read_draft(self, body):
        if len(body) != _HANDLE.size + _DRAFT.size + _POLICY.size + _EOS_DIGEST_BYTES:
            raise ValueError("invalid DeepSeek PP2 speculative command size")
        handle = PipelineSlot(*_HANDLE.unpack_from(body))
        anchor, p, depth, room, stop_eos = _DRAFT.unpack_from(body, _HANDLE.size)
        present, *policy = _POLICY.unpack_from(body, _HANDLE.size + _DRAFT.size)
        request = PipelineDraftRequest(handle, p, anchor, depth, room, stop_eos, Sampling(*policy) if present else None)
        if self._draft_payload(request) != body:
            raise ValueError("DeepSeek PP2 speculative command or EOS table differs from its canonical receipt")
        return request

    def _settle_draft(self, wire, request, cancelled=None):
        # The producer returns the same bounded verdict and holds its own
        # prepared stage until retire; no stage may commit from preparation.
        sequence = self._draft_sequence
        pending = self._prepare_draft(sequence, wire, request)
        if (type(pending) is not PipelinePreparedDraft or type(pending.proposed) is not tuple
                or len(pending.proposed) != request.depth or type(pending.emitted) is not tuple
                or not 0 < len(pending.emitted) <= request.room or pending.emitted[:-1] != pending.proposed[:len(pending.emitted) - 1]
                or any(type(token) is not int or not 0 <= token < self._vocabulary
                       for token in (*pending.proposed, *pending.emitted))
                or not all(callable(callback) for callback in (pending.check, pending.apply, pending.fence, pending.retire))):
            raise ValueError("DeepSeek PP2 prepared draft exceeds its agreed emission limits")
        if request.stop_eos and any(token in self._draft_eos for token in pending.emitted[:-1]):
            raise ValueError("DeepSeek PP2 prepared draft includes outputs after its first EOS")
        slot = request.handle.slot
        count = len(pending.emitted)
        # The ready offers bind every emitted ID as well as the kept count.
        # A follower cannot advance using a foreign stage-one verdict.
        logical = wire + struct.pack(f"<I{request.depth + count}I", count, *pending.proposed, *pending.emitted)
        frame = PipelineVerifyFrame(sequence, logical, ((slot, request.depth + 1),))

        def check(_frame, decisions):
            (owner, kept), = decisions
            if owner != slot or kept not in (0, count):
                raise ValueError("DeepSeek PP2 received a foreign speculative settlement")
            pending.check(kept)

        def apply(_frame, decisions):
            pending.apply(decisions[0][1])

        self._draft_commit.prepare(frame, check=check, apply=apply, fence=pending.fence)
        # Rank zero's observation linearizes cancellation immediately before
        # publishing the decision. Later cancellation cannot change the count.
        decision = None if self._world.rank else ((slot, 0 if cancelled() else count),)
        receipt = self._draft_commit.commit(sequence, decision)
        pending.retire(receipt)
        kept = receipt.decisions[0][1]
        result = pending.emitted[:kept]
        live = self._live[request.handle]
        live.cursor += kept
        live.owed = result[-1] if result else None
        self._draft_sequence += 1
        return result

    def _prepare_native_draft(self, sequence, wire, request):
        def materialize(ids):
            return self._materialize((PipelineInput(request.handle, ids),), (request.position + len(ids),))

        return self._native_draft.prepare_draft(sequence, wire, request, materialize)

    def speculate(self, request: PipelineDraftRequest, cancelled):
        """Private synchronous settlement. Expose no tokens until the outer eight-rank ACK."""
        with self._lock, torch.inference_mode():
            self._ready(leader=True)
            if not callable(cancelled):
                raise ValueError("DeepSeek PP2 speculative requests need a rank-zero cancellation observation")
            payload = self._draft_payload(request)
            return self._exchange(_VERIFY, payload, lambda wire: self._settle_draft(wire, request, cancelled))

    def _retire_protocols(self):
        self._decode.close()
        if self._draft_commit is not None:
            self._draft_commit.close()
        if self._native_draft is not None:
            self._native_draft.close()

    def _exchange(self, opcode, payload, apply):
        if self._sequence >= _MAX_SEQUENCE:
            raise OverflowError("DeepSeek PP2 command sequence exhausted")
        wire = _COMMAND.pack(self._sequence, opcode) + payload
        try:
            if self._sequence == 0 and self._pipes.piped() != frozenset(range(1, _WORLD)):
                raise RuntimeError("DeepSeek PP2 dispatch needs all seven local followers")
            self._pipes.send(wire)
            result = apply(wire)
            if self._pipes.acknowledgments() != [sha256(wire).digest()] * (_WORLD - 1):
                raise ValueError("DeepSeek PP2 dispatch acknowledgment differs from the command")
            self._sequence += 1
            return result
        except BaseException:
            self._failed = True
            self._pipes.broken = True
            raise

    def _ready(self, *, leader):
        if self._closed or self._stopped or self._failed or (self._world.rank == 0) != leader:
            raise RuntimeError("DeepSeek PP2 dispatch is retired, poisoned, or owned by another rank")

    def attach(self, slot: int, capacity: int):
        with self._lock, torch.inference_mode():
            self._ready(leader=True)
            if type(slot) is not int or not 0 <= slot < self._slot_count:
                raise ValueError("invalid DeepSeek PP2 slot")
            handle = PipelineSlot(slot, self._generations[slot] + 1)
            payload = self._attach(handle, capacity)
            self._exchange(_ATTACH, payload, lambda _: self._set_slot(handle, capacity))
            return handle

    def step(self, inputs: tuple[PipelineInput, ...]):
        with self._lock, torch.inference_mode():
            self._ready(leader=True)
            prepared = self._step(inputs)
            return self._exchange(_STEP, prepared[0], lambda wire: self._forward(wire, inputs, prepared))

    def append_prompt(self, handle: PipelineSlot, ids: tuple[int, ...]) -> None:
        """Commit a nonterminal prompt chunk, leaving a token for final prefill."""
        with self._lock, torch.inference_mode():
            self._ready(leader=True)
            inputs = (PipelineInput(handle, ids),)
            prepared = self._step(inputs, unscored=True)
            self._exchange(_PREFILL, prepared[0], lambda wire: self._forward(wire, inputs, prepared))

    def detach(self, handle: PipelineSlot):
        with self._lock, torch.inference_mode():
            self._ready(leader=True)
            payload = self._handle(handle)
            if handle not in self._live:
                raise ValueError("DeepSeek PP2 slot is no longer owned")
            self._exchange(_DETACH, payload, lambda _: self._drop_slot(handle))

    def stop(self):
        with self._lock:
            self._ready(leader=True)
            if self._live:
                raise RuntimeError("DeepSeek PP2 cannot stop with live slots")
            self._exchange(_STOP, b"", lambda _: self._retire_protocols())
            self._stopped = True

    def follow(self, *, wait_idle=False):
        """Run the follower. A scheduler can permit idle waits between complete commands."""
        with self._lock, torch.inference_mode():
            self._ready(leader=False)
            try:
                if not self._pipes.joined:
                    raise RuntimeError("DeepSeek PP2 follower must share the leader's control pipes")
                while not self._stopped:
                    try:
                        wire = self._pipes.receive(self._timeout_s)
                    except TimeoutError:
                        if not wait_idle or self._pipes.broken:
                            raise
                        continue
                    if wire is None:
                        raise RuntimeError("DeepSeek PP2 leader departed without STOP")
                    sequence, opcode = _COMMAND.unpack_from(wire)
                    if sequence != self._sequence:
                        raise ValueError("DeepSeek PP2 command arrived out of order")
                    body = wire[_COMMAND.size:]
                    if opcode == _ATTACH and len(body) == _HANDLE.size + _WIDTH.size:
                        handle = PipelineSlot(*_HANDLE.unpack_from(body))
                        (capacity,) = _WIDTH.unpack_from(body, _HANDLE.size)
                        self._attach(handle, capacity)
                        self._set_slot(handle, capacity)
                    elif opcode in (_STEP, _PREFILL):
                        inputs = self._read_step(body)
                        prepared = self._step(inputs, unscored=opcode == _PREFILL)
                        if prepared[0] != body:
                            raise ValueError("DeepSeek PP2 command must use canonical step bytes")
                        self._forward(wire, inputs, prepared)
                    elif opcode == _DETACH and len(body) == _HANDLE.size:
                        handle = PipelineSlot(*_HANDLE.unpack(body))
                        if handle not in self._live:
                            raise ValueError("DeepSeek PP2 slot is no longer owned")
                        self._drop_slot(handle)
                    elif opcode == _STOP and not body and not self._live:
                        self._retire_protocols()
                        self._stopped = True
                    elif opcode == _VERIFY and self._draft_commit is not None:
                        self._settle_draft(wire, self._read_draft(body))
                    else:
                        raise ValueError("invalid DeepSeek PP2 command")
                    self._pipes.acknowledge(sha256(wire).digest())
                    self._sequence += 1
            except BaseException:
                self._failed = True
                self._pipes.broken = True
                raise

    def close(self):
        with self._lock:
            if self._closed:
                return
            if not self._stopped or self._failed:
                if not self._world.retired or not self._target.c.world.retired:
                    raise RuntimeError("DeepSeek PP2 needs STOP or an aborted and fenced cohort before retirement")
                self._retire_protocols()
            self._pipes.close()
            self._closed = True
