"""Private sequential TP4+PP2 result publication after both stages complete."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from hashlib import sha256
from math import isfinite
import struct
from threading import Lock
from typing import NamedTuple

import torch

from tensorfold.cleanup import raise_failures
from tensorfold.cuda.sampling import sample_rows, validate_policy
from tensorfold.engine.exact_sampling import Sampling

from .pipeline_transport import PipelineTransport, _MAX_SEQUENCE, _PAIR_WIDTHS
from .round_sampling import compact_packet, greedy_tokens
from .weights import LOCAL_PIPELINE_TP

_WORLD = 2 * LOCAL_PIPELINE_TP
_HEADER = struct.Struct("<IIII")
_FRAME_BYTES = struct.Struct("<I")
_ROW = struct.Struct("<IQ?QdIdd")
_CHOICE = struct.Struct("<If")


@dataclass(frozen=True, slots=True)
class DecodeRow:
    """One scored input row and the absolute position of its next token."""

    source: int
    position: int
    sampling: Sampling | None = None


class DecodeChoice(NamedTuple):
    token: int
    score: float                     # selected token's raw FP32 target logit


def _agree_frame(frame, rows, tokens, vocabulary):
    # The policy and score-row order participate in the existing transport's
    # all-rank agreement before either stage may mutate its target state.
    payload = bytearray(_HEADER.pack(len(frame), tokens, len(rows), vocabulary))
    payload.extend(frame)
    used = set()
    for row in rows:
        if (type(row) is not DecodeRow or type(row.source) is not int or not 0 <= row.source < tokens
                or row.source in used or type(row.position) is not int):
            raise ValueError("DeepSeek PP2 requires distinct input rows and keyed positions")
        used.add(row.source)
        policy = row.sampling
        validate_policy((row.position,), policy)
        controls = (0, 0.0, 0, 0.0, 0.0) if policy is None else (
            policy.seed & _MAX_SEQUENCE, policy.temperature, min(policy.top_k, vocabulary), policy.top_p, policy.min_p)
        payload.extend(_ROW.pack(row.source, row.position, policy is not None, *controls))
    return bytes(payload)


def _choose(local, rows, group):
    """Stage-one peer collective. Only its first rank makes host decisions."""
    rank = group.world.rank
    greedy, sampled = [], []
    for i, row in enumerate(rows):
        (greedy if row.sampling is None or row.sampling.temperature <= 0 else sampled).append(i)
    compact = group.gather_rank_major(compact_packet(local[greedy] if sampled else local, rank)) if greedy else None
    complete = group.gather(local[sampled] if greedy else local) if sampled else None
    if rank:
        return None                 # The enclosing eager transport fences every submitted operation.
    choices = [None] * len(rows)
    if greedy:
        host = compact.cpu()
        for index, (i, (token, error)) in enumerate(zip(greedy, greedy_tokens(host, len(greedy)), strict=True)):
            if error is not None:
                raise error
            choices[i] = DecodeChoice(token, float(host[token // local.shape[1], index, 0]))
    for index, i in enumerate(sampled):
        row = rows[i]
        token, = sample_rows(complete[index:index + 1], (row.position,), row.sampling)
        choices[i] = DecodeChoice(token, float(complete[index, token].item()))
    return tuple(choices)


class PipelineDecode:
    """A bounded, ordered D0 decode owner for the fixed eight-rank cohort.

    ``compute`` receives ``(boundary, score_rows)``. The input-stage callback
    receives ``(None, ())`` and returns the outgoing boundary. The output-stage
    callback consumes its incoming boundary and returns the requested local
    FP32 vocabulary rows in ``score_rows`` order. The trusted coordinator
    derives the frame and next-token positions from one logical Step. Row
    selection, sampled policy, and positions are bound to that frame before
    compute. Each phase has the supplied timeout, with native call containment
    owned by the cohort as for ``PipelineTransport``.

    No result is returned on global rank zero until all eight ranks have
    completed the same frame. A failure poisons the decode owner. Its caller
    aborts and retires the cohort before reusing any affected target storage.
    """

    def __init__(self, world, stage_group, namespace: bytes, *, max_tokens: int, max_rows: int,
                 max_frame_bytes: int, vocabulary: int, timeout_s: float):
        self._transport = PipelineTransport(world, namespace, max_tokens=max_tokens, max_frame_bytes=max_frame_bytes,
                                            timeout_s=timeout_s)
        if (type(vocabulary) is not int or not 0 < vocabulary <= 1 << 24 or vocabulary % LOCAL_PIPELINE_TP
                or max_tokens > (1 << 32) - 1 or type(max_rows) is not int or not 0 < max_rows <= max_tokens
                or _HEADER.size + max_rows * _ROW.size >= max_frame_bytes):
            raise ValueError("DeepSeek PP2 decode requires a bounded frame and exactly sharded vocabulary")
        rank = world.rank
        if rank < LOCAL_PIPELINE_TP:
            if stage_group is not None:
                raise ValueError("DeepSeek PP2 decode uses result collectives only on the output stage")
        elif (stage_group is None or stage_group.size != LOCAL_PIPELINE_TP
              or stage_group.world.rank != rank - LOCAL_PIPELINE_TP or stage_group.world.device != world.device):
            raise ValueError("DeepSeek PP2 output stage requires its local vocabulary group")
        self._world, self._group, self._rank = world, stage_group, rank
        self._prefix = f"tensorfold/ds41/pp2-feedback/v1/{namespace.hex()}"
        self._max_tokens, self._max_rows, self._max_frame_bytes = max_tokens, max_rows, max_frame_bytes
        self._vocabulary, self._timeout_s = vocabulary, timeout_s
        self._entry = Lock()
        self._failed = self._closed = False

    def _decode_choices(self, payload, count):
        if len(payload) != count * _CHOICE.size:
            raise ValueError("DeepSeek PP2 decode result has the wrong row count")
        choices = tuple(DecodeChoice(*item) for item in _CHOICE.iter_unpack(payload))
        if any(not 0 <= item.token < self._vocabulary or not isfinite(item.score) for item in choices):
            raise ValueError("DeepSeek PP2 decode result contains an invalid token or logit")
        return choices

    def _complete(self, sequence, stamp, count, result):
        store = self._world.store
        root = f"{self._prefix}/{sequence}"
        verdict = root + "/verdict"
        if self._rank:
            payload = stamp
            if self._rank == LOCAL_PIPELINE_TP:
                payload += b"".join(_CHOICE.pack(*item) for item in result)
            store.set(f"{root}/{self._rank}", payload)
            store.wait([verdict], timedelta(seconds=self._timeout_s))
            if store.get(verdict) != stamp:
                raise ValueError("DeepSeek PP2 decode result publication refused")
            return None

        offers = [f"{root}/{rank}" for rank in range(1, _WORLD)]
        store.wait(offers, timedelta(seconds=self._timeout_s))
        try:
            for rank, offer in enumerate(store.multi_get(offers), start=1):
                if rank == LOCAL_PIPELINE_TP:
                    if not offer.startswith(stamp):
                        raise ValueError("DeepSeek PP2 decode feedback belongs to another frame")
                    choices = self._decode_choices(offer[len(stamp):], count)
                elif offer != stamp:
                    raise ValueError("DeepSeek PP2 decode completion belongs to another frame")
            for key in offers:
                store.delete_key(key)
            if sequence:
                store.delete_key(f"{self._prefix}/{sequence - 1}/verdict")
        except BaseException as primary:
            try:
                store.set(verdict, b"rejected")
            except BaseException as error:
                raise_failures(primary, [error])
            raise
        store.set(verdict, stamp)
        return choices

    def _callback(self, rows, compute):
        source_rows = tuple(row.source for row in rows)

        def callback(boundary):
            if self._group is None:
                return compute(boundary, ())
            local = compute(boundary, source_rows)
            shape = (len(rows), self._vocabulary // LOCAL_PIPELINE_TP)
            if (not isinstance(local, torch.Tensor) or local.dtype != torch.float32 or local.shape != shape
                    or local.device != self._world.device):
                raise ValueError("DeepSeek PP2 output stage needs the ordered local FP32 score rows")
            return _choose(local, rows, self._group)

        return callback

    def execute(self, sequence: int, tokens: int, logical_frame: bytes, rows: tuple[DecodeRow, ...], compute,
                *, observe=None):
        return self._execute(sequence, logical_frame, ((tokens, rows, compute),), observe=observe)

    def execute_pair(self, sequence, logical_frame, frames, after_frame):
        first, second = frames
        return self._execute(sequence, logical_frame, (first, second), after_frame=after_frame)

    def _execute(self, sequence, logical_frame, frames, *, observe=None, after_frame=None):
        if not self._entry.acquire(blocking=False):
            raise RuntimeError("DeepSeek PP2 decode already has an owner")
        try:
            if self._closed or self._failed:
                raise RuntimeError("DeepSeek PP2 decode is retired or poisoned")
            if (type(sequence) is not int or not 0 <= sequence <= _MAX_SEQUENCE
                    or type(logical_frame) is not bytes or not logical_frame
                    or any(type(tokens) is not int or not 0 < tokens <= self._max_tokens
                           or type(rows) is not tuple or not 0 < len(rows) <= min(tokens, self._max_rows)
                           for tokens, rows, _ in frames)):
                raise ValueError("DeepSeek PP2 decode frame exceeds its sequence, row or byte bounds")
            count = sum(len(rows) for _, rows, _ in frames)
            if len(frames) == 1:
                tokens, rows, compute = frames[0]
                if _HEADER.size + len(logical_frame) + _ROW.size * count > self._max_frame_bytes:
                    raise ValueError("DeepSeek PP2 decode frame exceeds its sequence, row or byte bounds")
                frame = _agree_frame(logical_frame, rows, tokens, self._vocabulary)
                result = self._transport.execute(sequence, tokens, frame, self._callback(rows, compute), observe=observe)
                return self._complete(sequence, sha256(frame).digest(), count, result)

            size = _PAIR_WIDTHS.size + _FRAME_BYTES.size + 2 * _HEADER.size + len(logical_frame) + _ROW.size * count
            if (count > self._max_rows or any(tokens != len(rows) for tokens, rows, _ in frames)
                    or size > self._max_frame_bytes):
                raise ValueError("DeepSeek PP2 paired decode requires bounded continuation rows")
            # The command contains both input frames. Each following self-delimiting
            # score frame describes one stage batch and its own source-row order.
            frame = (_FRAME_BYTES.pack(len(logical_frame)) + logical_frame
                     + b"".join(_agree_frame(b"", rows, tokens, self._vocabulary)
                                for tokens, rows, _ in frames))
            callbacks = tuple((tokens, self._callback(rows, compute)) for tokens, rows, compute in frames)
            replies = self._transport.execute_pair(sequence, frame, callbacks, after_frame)
            result = replies[0] + replies[1] if self._rank == LOCAL_PIPELINE_TP else None
            choices = self._complete(sequence, sha256(frame).digest(), count, result)
            if self._rank == 0:
                split = len(frames[0][1])
                return choices[:split], choices[split:]
            return None
        except BaseException:
            if not self._closed:
                self._failed = True
            raise
        finally:
            self._entry.release()

    def close(self):
        if not self._entry.acquire(blocking=False):
            raise RuntimeError("DeepSeek PP2 decode frame is still owned by a caller")
        try:
            if self._failed and not self._world.retired:
                raise RuntimeError("DeepSeek PP2 poisoned decode needs an aborted and fenced communicator")
            self._transport.close()
            self._closed = True
        finally:
            self._entry.release()
