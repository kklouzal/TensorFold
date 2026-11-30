"""Private sequential TP4+PP2 result publication after both stages complete."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from hashlib import sha256
from math import isfinite
import struct
from threading import Lock
from typing import NamedTuple

import numpy as np
import torch

from tensorfold.cleanup import raise_failures
from tensorfold.cuda.sampling import MASS, sample_rows, validate_policy
from tensorfold.engine.exact_sampling import Sampling, uniform

from .pipeline_transport import PipelineTransport, _MAX_SEQUENCE
from .round_sampling import compact_packet, greedy_tokens
from .weights import LOCAL_PIPELINE_TP

_WORLD = 2 * LOCAL_PIPELINE_TP
_HEADER = struct.Struct("<IIII")
_ROW = struct.Struct("<IQ?QdIdd")
_CHOICE = struct.Struct("<If")
_ROOT_SAMPLING = b"\x01"
_ORDERED_UNFILTERED_SAMPLING = 2
_MAX_UNFILTERED_VOCAB = np.iinfo(np.int64).max // int(MASS)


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


def _ordered_unfiltered_rows(complete, rows):
    """Draw from complete FP32 rows with the legacy unfiltered score/ID order."""
    for raw, row in zip(complete.detach().cpu().numpy(), rows, strict=True):
        maximum = raw.max()
        if np.isnan(maximum) or np.isposinf(maximum):
            raise ValueError("a rank's sampling scores contain NaN or positive infinity")
        if not np.isfinite(maximum):
            raise ValueError("a complete vocabulary row needs at least one finite score")
        scaled = raw.astype(np.float64) - np.float64(maximum)
        # Column order is already ascending global token ID. Retain it for
        # equal centered logits, and pass the same ordered values to both logs.
        order = np.argsort(-scaled, kind="stable")
        values = scaled[order]
        scores = (values - values[0]) - np.log(-np.log(uniform(row.sampling.seed, row.position, order)))
        token = int(order[scores.argmax()])
        yield DecodeChoice(token, float(raw[token]))


def _choose(local, rows, group, root_gather=None, *, ordered_unfiltered_sampling=False):
    """Stage-one peer collective. Only its first rank makes host decisions."""
    rank = group.world.rank
    greedy, sampled = [], []
    for i, row in enumerate(rows):
        (greedy if row.sampling is None or row.sampling.temperature <= 0 else sampled).append(i)
    compact = group.gather_rank_major(compact_packet(local[greedy] if sampled else local, rank)) if greedy else None
    complete = None
    fixed = False
    if sampled:
        fixed = (root_gather is not None or ordered_unfiltered_sampling) and all(
            rows[i].sampling.temperature == 1.0 and rows[i].sampling.top_p == 1.0
            and rows[i].sampling.top_k == 0 and rows[i].sampling.min_p == 0.0 for i in sampled)
        gather = root_gather if fixed and root_gather is not None else group.gather
        complete = gather(local[sampled] if greedy else local)
    if rank:
        return None                 # The enclosing eager transport fences every submitted operation.
    choices = [None] * len(rows)
    if greedy:
        host = compact.cpu()
        for index, (i, (token, error)) in enumerate(zip(greedy, greedy_tokens(host, len(greedy)), strict=True)):
            if error is not None:
                raise error
            choices[i] = DecodeChoice(token, float(host[token // local.shape[1], index, 0]))
    if ordered_unfiltered_sampling and fixed and complete.shape[1] <= _MAX_UNFILTERED_VOCAB:
        draws = _ordered_unfiltered_rows(complete, (rows[i] for i in sampled))
        for i, choice in zip(sampled, draws, strict=True):
            choices[i] = choice
    else:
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

    No scored result is returned on global rank zero until all eight ranks
    have completed the same frame. An empty row tuple requests an unscored
    forward. Its output-stage callback returns None and the caller joins all
    eight local fences. No feedback is published for that frame. A failure
    poisons the owner. Its caller aborts and retires the cohort before reusing
    any affected target storage.
    """

    def __init__(self, world, stage_group, namespace: bytes, *, max_tokens: int, max_rows: int,
                 max_frame_bytes: int, vocabulary: int, timeout_s: float, leader_only_sampling: bool = False,
                 ordered_unfiltered_sampling: bool = False):
        self._transport = PipelineTransport(world, namespace, max_tokens=max_tokens, max_frame_bytes=max_frame_bytes,
                                            timeout_s=timeout_s)
        if type(leader_only_sampling) is not bool or type(ordered_unfiltered_sampling) is not bool:
            raise ValueError("DeepSeek PP2 sampling options must be boolean")
        flags = (_ROOT_SAMPLING[0] if leader_only_sampling else 0)
        if ordered_unfiltered_sampling:
            flags |= _ORDERED_UNFILTERED_SAMPLING
        self._sampling_wire = bytes((flags,)) if flags else b""
        if (type(vocabulary) is not int or not 0 < vocabulary <= 1 << 24 or vocabulary % LOCAL_PIPELINE_TP
                or max_tokens > (1 << 32) - 1 or type(max_rows) is not int or not 0 < max_rows <= max_tokens
                or _HEADER.size + max_rows * _ROW.size + len(self._sampling_wire) >= max_frame_bytes):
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
        self._last_scored = None
        self._leader_only_sampling = leader_only_sampling
        self._ordered_unfiltered_sampling = ordered_unfiltered_sampling
        self._sample_borrow = None
        if leader_only_sampling and stage_group is not None:
            stage_group.world.prepare_root_gather()

    def _root_gather(self, part):
        comm = self._group.world
        sent = part.contiguous()
        receive = sent.new_empty((self._group.size, *sent.shape)) if comm.rank == 0 else None
        # No rank drops staging storage before the outer transport fence.
        self._sample_borrow = (sent, receive)
        comm.gather_to_root(sent, receive, 0)
        return torch.cat(list(receive.unbind(0)), dim=-1) if receive is not None else None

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
            if self._last_scored is not None:
                # A later scored offer proves all followers received this
                # verdict, even with intervening unscored transport frames.
                store.delete_key(f"{self._prefix}/{self._last_scored}/verdict")
        except BaseException as primary:
            try:
                store.set(verdict, b"rejected")
            except BaseException as error:
                raise_failures(primary, [error])
            raise
        store.set(verdict, stamp)
        self._last_scored = sequence
        return choices

    def execute(self, sequence: int, tokens: int, logical_frame: bytes, rows: tuple[DecodeRow, ...], compute,
                *, observe=None):
        if not self._entry.acquire(blocking=False):
            raise RuntimeError("DeepSeek PP2 decode already has an owner")
        try:
            if self._closed or self._failed:
                raise RuntimeError("DeepSeek PP2 decode is retired or poisoned")
            if (type(sequence) is not int or not 0 <= sequence <= _MAX_SEQUENCE
                    or type(logical_frame) is not bytes or not logical_frame or type(rows) is not tuple
                    or type(tokens) is not int or not 0 < tokens <= self._max_tokens
                    or len(rows) > min(tokens, self._max_rows)
                    or _HEADER.size + len(logical_frame) + _ROW.size * len(rows) + len(self._sampling_wire)
                    > self._max_frame_bytes):
                raise ValueError("DeepSeek PP2 decode frame exceeds its sequence, row or byte bounds")
            frame = _agree_frame(logical_frame, rows, tokens, self._vocabulary)
            if self._sampling_wire:
                # Bind both the collective and the leader's selection rule before compute.
                frame += self._sampling_wire
            source_rows = tuple(row.source for row in rows)

            def callback(boundary):
                if self._group is None:
                    return compute(boundary, ())
                local = compute(boundary, source_rows)
                if not rows:
                    if local is not None:
                        raise ValueError("DeepSeek PP2 unscored output stage must omit the vocabulary head")
                    return None
                shape = (len(rows), self._vocabulary // LOCAL_PIPELINE_TP)
                if (not isinstance(local, torch.Tensor) or local.dtype != torch.float32 or local.shape != shape
                        or local.device != self._world.device):
                    raise ValueError("DeepSeek PP2 output stage needs the ordered local FP32 score rows")
                return _choose(local, rows, self._group, self._root_gather if self._leader_only_sampling else None,
                               ordered_unfiltered_sampling=self._ordered_unfiltered_sampling)

            result = self._transport.execute(sequence, tokens, frame, callback, observe=observe)
            if self._sample_borrow is not None:
                self._group.world.check()
                self._sample_borrow = None
            if rows:
                return self._complete(sequence, sha256(frame).digest(), len(rows), result)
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
            if self._sample_borrow is not None and not self._group.world.retired:
                raise RuntimeError("DeepSeek PP2 sampling storage still belongs to its stage communicator")
            self._transport.close()
            self._sample_borrow = None
            self._closed = True
        finally:
            self._entry.release()
