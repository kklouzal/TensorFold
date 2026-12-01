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

import torch

from tensorfold.cuda.control_pipes import ControlPipes
from tensorfold.cuda.sampling import validate_policy
from tensorfold.cuda.sm70.ds41_lattice_moe import MIN_TOKENS
from tensorfold.engine.exact_sampling import Sampling

from .pipeline_decode import DecodeRow, PipelineDecode
from .pipeline_transport import _MAX_SEQUENCE
from .target import BLOCK, DECODE_MAX, Step
from .weights import LOCAL_PIPELINE_TP

_WORLD = 2 * LOCAL_PIPELINE_TP
_ATTACH, _STEP, _DETACH, _STOP, _PREFILL = range(5)
_COMMAND = struct.Struct("<QB")
_HANDLE = struct.Struct("<IQ")
_WIDTH = struct.Struct("<I")
_POLICY = struct.Struct("<?QdIdd")
_NO_POLICY = (False, 0, 0.0, 0, 0.0, 0.0)
_STATUS_STRIDE = 4  # Keep each int32 kernel status pointer 16-byte aligned.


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

    def __init__(self, world, target, namespace: bytes, *, vocabulary: int, timeout_s: float,
                 leader_only_sampling: bool = False, ordered_unfiltered_sampling: bool = False,
                 unsorted_unfiltered_sampling: bool = False, ordered_uint64_sort: bool = False):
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
        self._world, self._target, self._slot_count = world, target, slots
        self._max_tokens, self._vocabulary, self._timeout_s = max_tokens, vocabulary, timeout_s
        self._input_status = None
        if stage.owns_input:
            states = (target.hash_state, *target.c2.values())
            status = torch.zeros((len(states) + 1) * _STATUS_STRIDE, dtype=torch.int32, device=target.device)
            lanes = status.view(-1, _STATUS_STRIDE).unbind()
            error_words = tuple(lane[:1] for lane in lanes[:-1])
            rotor_status = lanes[-1][:2]
            for state, word in zip(states, error_words, strict=True):
                word.copy_(state.err)
            rotor_status.copy_(target.rotor_cache.status)
            # Kernels borrow these views for this exclusive target. Finish the
            # startup copies before the scheduler can use them on another thread.
            torch.cuda.current_stream(target.device).synchronize()
            for state, word in zip(states, error_words, strict=True):
                state.err = word
            target.rotor_cache.status = rotor_status
            self._input_status = status
        step_bytes = _WIDTH.size + slots * (_HANDLE.size + _WIDTH.size + _POLICY.size) + max_tokens * 4
        frame_bytes = _COMMAND.size + step_bytes
        self._decode = PipelineDecode(world, group if stage.owns_output else None, namespace,
                                      max_tokens=max_tokens, max_rows=slots,
                                      max_frame_bytes=frame_bytes + 4096, vocabulary=vocabulary, timeout_s=timeout_s,
                                      leader_only_sampling=leader_only_sampling,
                                      ordered_unfiltered_sampling=ordered_unfiltered_sampling,
                                      unsorted_unfiltered_sampling=unsorted_unfiltered_sampling,
                                      ordered_uint64_sort=ordered_uint64_sort)
        try:
            self._pipes = ControlPipes(world.store, world.rank, _WORLD, timeout_s=timeout_s,
                                       max_frame=frame_bytes, max_ack=32)
        except BaseException:
            self._decode.close()
            raise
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
        torch.cuda.current_stream(target.device).synchronize()
        self._generations[handle.slot] = handle.generation
        self._live[handle] = _Live(capacity)

    def _drop_slot(self, handle):
        target = self._target
        target.reset_slot(handle.slot)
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
            return target.forward_stage(step, scores, boundary=incoming)

        # Scored rows already bind their absolute positions. For an unscored
        # chunk bind its locally derived end as part of transport agreement.
        frame = wire if rows else wire + _WIDTH.pack(ends[0])
        result = self._decode.execute(self._step_sequence, total, frame, rows, compute)
        # The decode fence completed GPU work. The outer command ACK still
        # holds choices until every rank has checked its sticky device status.
        # The target gives the lattice only full-frame batches at or above its
        # row threshold. After the first successful check, smaller steps
        # leave that same sticky status untouched.
        if self._step_sequence == 0 or total >= MIN_TOKENS:
            target.lattice.check()
        if self._input_status is not None:
            # Only the first word of each lane is an error. This single
            # contiguous read leaves RotorQuant's diagnostic word out of the check.
            invalid = any(self._input_status.tolist()[::_STATUS_STRIDE])
        else:
            invalid = (target.rotor_cache is not None and int(target.rotor_cache.status[0])
                       or target.hash_state is not None and int(target.hash_state.err)
                       or any(int(state.err) for state in target.c2.values()))
        if invalid:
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
            self._exchange(_STOP, b"", lambda _: self._decode.close())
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
                        self._decode.close()
                        self._stopped = True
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
                self._decode.close()
            self._pipes.close()
            self._closed = True
