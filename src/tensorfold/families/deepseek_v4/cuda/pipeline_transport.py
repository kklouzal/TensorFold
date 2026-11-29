"""Private eager transport for the fixed DeepSeek TP4+PP2 lane map.

The cohort owner provides a fresh shared namespace, one serialized caller per
rank, a bound checkpoint, and the canonical logical Step frame. The callback
uses only the current CUDA stream on the communicator device. Its stage-local
page table can differ across stages, but its logical Step must derive from the
agreed frame. The caller joins all rank results before publication and provides
process containment for a stuck native Store or NCCL call.
"""

from __future__ import annotations

from datetime import timedelta
from math import prod
import struct
import sys
from threading import Lock
import time

import torch

from tensorfold.cleanup import raise_failures
from tensorfold.cuda.rank_protocol import MAX_MESSAGE_BYTES

from .target import PIPELINE_OPERANDS, SP_MIN, PipelineBoundary, Shard
from .weights import LOCAL_PIPELINE_TP

_WORLD = 2 * LOCAL_PIPELINE_TP
_HEADER = struct.Struct("<BQ")  # wire kind, logical token count
_PAIR_WIDTHS = struct.Struct("<II")
_MHC, _EMBEDDING, _MHC_PAIR = range(3)
_MAX_SEQUENCE = (1 << 64) - 1
_MAX_STORE_TIMEOUT_S = ((1 << 31) - 1) / 1000  # Pinned TCPStore's socket poll takes signed int milliseconds.
_LAYOUT = tuple((shape, dtype, prod(shape) * dtype.itemsize) for _, shape, dtype in PIPELINE_OPERANDS)
_ROW_BYTES = sum(width for _, _, width in _LAYOUT)


def _agree(world, prefix, sequence, frame, remaining, *, mismatch):
    """Join exact control bytes from all eight ranks for one private phase."""
    root = f"{prefix}/{sequence}"
    store = world.store
    verdict = root + "/verdict"
    if world.rank:
        store.set(f"{root}/{world.rank}", frame)
        store.wait([verdict], timedelta(seconds=remaining()))
        if store.get(verdict) != b"accepted":
            raise ValueError(mismatch)
        return

    offers = [f"{root}/{rank}" for rank in range(1, _WORLD)]
    store.wait(offers, timedelta(seconds=remaining()))
    if any(offer != frame for offer in store.multi_get(offers)):
        primary = ValueError(mismatch)
        try:
            store.set(verdict, b"rejected")
        except BaseException as error:
            raise_failures(primary, [error])
        raise primary
    for key in offers:
        store.delete_key(key)
    if sequence:
        # All peers must have consumed the previous verdict to offer this one.
        store.delete_key(f"{prefix}/{sequence - 1}/verdict")
    remaining()
    store.set(verdict, b"accepted")


def _views(packet, rows):
    """The donor's field-major byte layout, including native FP32 residuals."""
    offset = 0
    views = []
    for shape, dtype, width in _LAYOUT:
        end = offset + rows * width
        views.append(packet[offset:end].view(dtype).view(rows, *shape))
        offset = end
    return views


class PipelineTransport:
    """One operation per rank, with all-rank host admission and one NCCL pair.

    The global communicator and its Store are borrowed. A failure poisons this
    transport. Keep it alive until the cohort owner aborts and fences its
    communicators, or until process containment retires the worker.
    """

    def __init__(self, world, namespace: bytes, *, max_tokens: int, max_frame_bytes: int, timeout_s: float):
        if type(world.world) is not int or world.world != _WORLD or type(world.rank) is not int \
                or not 0 <= world.rank < _WORLD:
            raise ValueError("DeepSeek PP2 transport requires one of eight ordered global ranks")
        if type(namespace) is not bytes or len(namespace) != 16:
            raise ValueError("DeepSeek PP2 transport requires a fresh 16-byte cohort identity")
        if (type(max_tokens) is not int or not 0 < max_tokens <= sys.maxsize // _ROW_BYTES
                or type(max_frame_bytes) is not int or not 0 < max_frame_bytes <= MAX_MESSAGE_BYTES - _HEADER.size):
            raise ValueError("DeepSeek PP2 transport requires positive bounded token and frame capacities")
        if type(timeout_s) not in (float, int) or not 0 < timeout_s <= _MAX_STORE_TIMEOUT_S:
            raise ValueError("DeepSeek PP2 timeout exceeds the positive signed-millisecond Store envelope")
        self._world = world
        self._prefix = f"tensorfold/ds41/pp2/v2/{namespace.hex()}"
        self._rank = world.rank
        self._local = world.rank % LOCAL_PIPELINE_TP
        self._peer = world.rank ^ LOCAL_PIPELINE_TP
        self._max_tokens, self._max_frame_bytes = max_tokens, max_frame_bytes
        self._timeout_s = timeout_s
        self._next = 0
        self._entry = Lock()
        self._failed = self._closed = False
        self._packet = self._boundary = self._result = None

    @staticmethod
    def _remaining(deadline):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("DeepSeek PP2 forward timed out")
        return remaining

    def _admit(self, sequence, frame, deadline):
        _agree(self._world, self._prefix, sequence, frame, lambda: self._remaining(deadline),
               mismatch="DeepSeek PP2 ranks disagree on logical frame")

    def _fence(self, stream, deadline):
        fence = torch.cuda.Event()
        fence.record(stream)
        while not fence.query():
            self._world.check()
            self._remaining(deadline)
            time.sleep(0)
        self._world.check()
        self._remaining(deadline)

    def execute(self, sequence: int, tokens: int, logical_frame: bytes, compute, *, observe=None):
        """Admit one immutable logical Step, then run the rank's eager callback.

        Stage zero calls ``compute(None)`` to produce its PipelineBoundary.
        Stage one calls ``compute(boundary)`` on the same stream as receipt and
        consumes the boundary exactly once. A successful return fences local
        work including callback consumers. It does not attest peer completion.

        An optional diagnostic observer may read the completed packed bytes.
        It must neither mutate nor retain the packet. On the receiver the
        observation precedes the in-place residual transition.
        """
        def move(world, device, stream, deadline):
            rows = tokens if tokens < SP_MIN else Shard.of(tokens, self._local, LOCAL_PIPELINE_TP).rows
            self._move_boundary(world, device, stream, deadline, tokens, rows, compute, observe=observe)

        return self._run(sequence, tokens, logical_frame, _MHC, move)

    def _move_boundary(self, world, device, stream, deadline, tokens, rows, compute, *, packet=None, observe=None):
        sends = self._rank < LOCAL_PIPELINE_TP
        if sends:
            self._boundary = compute(None)
            if type(self._boundary) is not PipelineBoundary:
                raise ValueError("DeepSeek PP2 input stage must produce its deferred mHC boundary")
            operands = self._boundary.take(self._local, tokens, rows, device)
            self._remaining(deadline)
        if packet is None:
            self._packet = packet = torch.empty(rows * _ROW_BYTES, dtype=torch.uint8, device=device)
        views = _views(packet, rows)
        if sends:
            for dst, src in zip(views, operands, strict=True):
                dst.copy_(src)
            self._remaining(deadline)
            world.send(packet, self._peer)
        else:
            self._remaining(deadline)
            world.recv(packet, self._peer)
            if observe is not None:
                self._fence(stream, deadline)
                observe(packet)
                self._remaining(deadline)
            self._boundary = PipelineBoundary(self._local, tokens, *views)
            self._result = compute(self._boundary)
            if not self._boundary._consumed:
                raise ValueError("DeepSeek PP2 output stage must consume its received boundary")

        self._fence(stream, deadline)
        if sends and observe is not None:
            observe(packet)
            self._remaining(deadline)

    def execute_pair(self, sequence, logical_frame, frames, after_frame):
        """Run two admitted decode-only frames on one stream, with one packet credit.

        The frame binds both row counts in order. Each stage consumes its own
        local fence before reusing storage. No step waits for the other stage's
        result before enqueueing the second handoff.
        """
        first, second = frames
        tokens = (first[0], second[0])
        if any(type(count) is not int or not 0 < count < SP_MIN for count in tokens):
            raise ValueError("DeepSeek PP2 paired transport requires two bounded decode frames")
        frame = _PAIR_WIDTHS.pack(*tokens) + logical_frame

        def move(world, device, stream, deadline):
            self._packet = torch.empty(max(tokens) * _ROW_BYTES, dtype=torch.uint8, device=device)
            results = []
            for count, compute in frames:
                packet = self._packet[:count * _ROW_BYTES]
                self._move_boundary(world, device, stream, deadline, count, count, compute, packet=packet)
                after_frame()
                self._remaining(deadline)
                results.append(self._result)
                self._boundary = self._result = None
            self._result = tuple(results)

        return self._run(sequence, sum(tokens), frame, _MHC_PAIR, move)

    def exchange_embeddings(self, sequence: int, tokens: int, logical_frame: bytes, *, embed, consume,
                            preflight=None):
        """Move the original target's ordered FP16 rows without a packed copy.

        Only the input-stage producer evaluates ``embed()``. Its CUDA rows
        are retained through paired completion. The output-stage consumer
        receives owned rows produced by the corresponding input rank and
        uses them on the current stream. Its work completes before return.
        The agreed frame must identify the exact input token IDs and policy.
        Any local slot or tap checks run under the same lease before admission.
        """
        sends = self._rank < LOCAL_PIPELINE_TP

        def check():
            if sends and (not callable(embed) or consume is not None):
                raise ValueError("DeepSeek PP2 embedding input rank requires only its local producer")
            if not sends and (embed is not None or not callable(consume)):
                raise ValueError("DeepSeek PP2 embedding output rank requires only its local consumer")
            if preflight is not None:
                preflight()

        def move(world, device, stream, deadline):
            from .dspark_weights import HIDDEN

            shape = (tokens, HIDDEN)
            if sends:
                self._packet = embed()
                rows = self._packet
                if (not isinstance(rows, torch.Tensor) or rows.shape != shape or rows.dtype != torch.float16
                        or rows.device != device or not rows.is_contiguous() or rows.is_neg()):
                    raise ValueError("DeepSeek PP2 embedding producer must return ordered contiguous FP16 rows")
                self._remaining(deadline)
                world.send(rows, self._peer)
            else:
                self._packet = torch.empty(shape, dtype=torch.float16, device=device)
                self._remaining(deadline)
                world.recv(self._packet, self._peer)
                self._result = consume(self._packet)
            self._fence(stream, deadline)

        return self._run(sequence, tokens, logical_frame, _EMBEDDING, move, preflight=check)

    def _run(self, sequence, tokens, logical_frame, kind, move, *, preflight=None):
        if not self._entry.acquire(blocking=False):
            raise RuntimeError("DeepSeek PP2 transport already has an owner")
        try:
            if self._closed or self._failed:
                raise RuntimeError("DeepSeek PP2 transport is retired or poisoned")
            if (type(sequence) is not int or sequence != self._next or sequence > _MAX_SEQUENCE
                    or type(tokens) is not int or not 0 < tokens <= self._max_tokens
                    or type(logical_frame) is not bytes or not 0 < len(logical_frame) <= self._max_frame_bytes):
                raise ValueError("DeepSeek PP2 invalid sequence, token count or logical frame")

            world = self._world
            device = world.device
            stream = torch.cuda.current_stream(device)
            with torch.cuda.stream(stream):
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("DeepSeek PP2 eager transport cannot run during capture")
                deadline = time.monotonic() + self._timeout_s
                if preflight is not None:
                    preflight()
                    self._remaining(deadline)
                self._admit(sequence, _HEADER.pack(kind, tokens) + logical_frame, deadline)
                self._remaining(deadline)
                move(world, device, stream, deadline)
            result = self._result
            self._packet = self._boundary = self._result = None
            self._next += 1
            return result
        except BaseException:
            if not self._closed:
                self._failed = True
            raise
        finally:
            self._entry.release()

    def close(self):
        """Release retained buffers after normal completion or fenced owner retirement."""
        if not self._entry.acquire(blocking=False):
            raise RuntimeError("DeepSeek PP2 operation is still owned by a caller")
        try:
            if self._failed and not self._world.retired:
                raise RuntimeError("DeepSeek PP2 poisoned transport needs an aborted and fenced communicator")
            self._closed = True
            self._packet = self._boundary = self._result = None
        finally:
            self._entry.release()
