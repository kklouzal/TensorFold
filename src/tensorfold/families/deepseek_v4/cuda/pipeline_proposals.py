"""Private eager PP2 proposals from the input-stage target embedding.

The caller binds the model and FT checkpoint identities in the startup
frame and keeps the stage targets alive through cohort retirement. The
output-stage caller supplies committed context taps through the draft head's
ring API or explicitly restarts a draft window at its anchor. This owner
neither verifies candidate tokens nor retires target or draft history.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
import struct

import torch

from . import dspark_serving, dspark_weights as dw
from .pipeline_transport import PipelineTransport
from .weights import LOCAL_PIPELINE_TP, LocalPipelineStage

_OP = struct.Struct("<II")  # opaque frame length and proposal depth, or depth zero at startup
_LANE = struct.Struct("<IQQqq")  # slot, position, anchor, signed seed, FP64 inverse temperature bits
_TOKEN = struct.Struct("<I")
_BITS = struct.Struct("<q")
_F64 = struct.Struct("<d")
_INT64_MIN, _INT64_MAX = -(1 << 63), (1 << 63) - 1


@dataclass(frozen=True, slots=True)
class PipelineProposalLane:
    slot: int
    position: int
    anchor: int
    noise: tuple[int, int] | None = None  # device_sampling.lane_noise output, if sampled


class PipelineProposals:
    """All eight ranks exchange native target rows, then only stage 1 drafts.

    Call ``prepare`` once on all ranks with local FT weights on stage 1 and
    ``None`` on stage 0. ``head`` then exposes the output-stage ring owner.
    Each subsequent call uses the same ordered host lanes on all ranks and
    returns that output rank's completed draft IDs. The caller joins all
    ranks before reusing the frame or distributing the resulting IDs.
    """

    def __init__(self, world, target, namespace: bytes, *, max_anchors: int,
                 max_frame_bytes: int, timeout_s: float):
        w = target.w
        if (type(world.rank) is not int or not 0 <= world.rank < 2 * LOCAL_PIPELINE_TP
                or type(w.stage) is not LocalPipelineStage or w.stage.index != world.rank // LOCAL_PIPELINE_TP
                or w.tp != LOCAL_PIPELINE_TP or w.rank != world.rank % LOCAL_PIPELINE_TP
                or target.c.world.rank != w.rank or target.c.world.world != w.tp
                or world.device != target.device or target.c.world.device != target.device
                or target.g.vocab != dw.VOCAB or target.g.hidden != dw.HIDDEN):
            raise ValueError("DeepSeek PP2 proposals require the two ordered TP4 target owners")
        if w.stage.owns_input:
            if w.embed is None or w.embed_type != 13 or w.embed_first != w.rank * (dw.VOCAB // w.tp):
                raise ValueError("DeepSeek PP2 proposal input requires the local GGUF embedding shard")
        elif w.embed is not None or w.head is None or target.rotor_cache is None:
            raise ValueError("DeepSeek PP2 proposal output requires its RotorQuant head owner")
        if (type(max_anchors) is not int or not 0 < max_anchors <= 65535 // dw.BLOCK
                or type(max_frame_bytes) is not int or not 0 < max_frame_bytes < 1 << 32):
            raise ValueError("DeepSeek PP2 proposals require bounded anchors and frame bytes")
        self._target = target
        self._input = w.stage.owns_input
        self._max_anchors, self._max_frame_bytes = max_anchors, max_frame_bytes
        self._transport = PipelineTransport(world, namespace, max_tokens=max_anchors, timeout_s=timeout_s,
                                            max_frame_bytes=_OP.size + max_frame_bytes + max_anchors * _LANE.size)
        self._pending_ids = self._pending_rows = None
        self._prepared = False
        self.head = None

    def _frame(self, frame, depth):
        if type(frame) is not bytes or not 0 < len(frame) <= self._max_frame_bytes:
            raise ValueError("DeepSeek PP2 proposal frame exceeds its byte bounds")
        return _OP.pack(len(frame), depth) + frame

    def _lookup(self, ids):
        rows, anchors = self._pending_rows, self._pending_ids
        if rows is None:
            raise RuntimeError("DeepSeek PP2 proposal head did not have prepared native embedding rows")
        if anchors is None:
            # The installed ProposalEmbedding constructor queries NOISE once.
            if (ids.shape != (1,) or ids.dtype != torch.int64 or ids.device != self._target.device
                    or ids.item() != dw.NOISE):
                raise ValueError("DeepSeek PP2 proposal startup requires the target's exact NOISE ID")
        elif ids is not anchors:
            raise ValueError("DeepSeek PP2 proposal embedding requested a foreign anchor vector")
        self._pending_rows = None
        return rows

    def _exchange(self, sequence, frame, ids, consume, *, preflight=None):
        # These fresh device IDs are identical on every input rank because
        # the caller included them in the exact host admission frame.
        embed = lambda: self._target.embed(torch.tensor(ids, dtype=torch.int64, device=self._target.device))
        return self._transport.exchange_embeddings(sequence, len(ids), frame,
                                                   embed=embed if self._input else None,
                                                   consume=None if self._input else consume, preflight=preflight)

    def _validate_owners(self, lanes, depth):
        pool = self._target.pool
        for lane in lanes:
            pages = pool.owned.get(lane.slot, ())
            if lane.position + depth >= len(pages) * pool.layout.block_size:
                raise ValueError("DeepSeek PP2 proposal requires its attached stage pages through the last candidate")
        if self._input:
            return

        from .dspark_head import WINDOW

        head = self.head
        # A full covered window needs no device read. Otherwise the actual
        # draft cursor says which rows may be read after an explicit restart.
        missing = [lane for lane in lanes if lane.position
                   and not head.covers(lane.slot, max(0, lane.position - WINDOW), lane.position, lane.position)]
        if not missing:
            return
        slots = torch.tensor([lane.slot for lane in missing], dtype=torch.int64, device=self._target.device)
        starts = head.window_start.index_select(0, slots).tolist()
        for lane, start in zip(missing, starts, strict=True):
            first = max(start, lane.position - WINDOW)
            if (not 0 <= start <= lane.position or first < lane.position
                    and not head.covers(lane.slot, first, lane.position, lane.position)):
                raise ValueError("DeepSeek PP2 proposal requires committed draft tap coverage or a restarted window")

    def prepare(self, logical_frame: bytes, weights=None):
        if self._prepared or (weights is None) != self._input:
            raise ValueError("DeepSeek PP2 proposal startup needs FT weights only on the output ranks")

        def consume(rows):
            self._pending_rows = rows
            try:
                head = dspark_serving.prepare_pipeline_draft_head(self._target, weights, target_embed=self._lookup)
                if self._pending_rows is not None:
                    raise RuntimeError("DeepSeek PP2 proposal head did not consume its native NOISE row")
                return head
            finally:
                self._pending_rows = None

        frame = self._frame(logical_frame, 0) + _TOKEN.pack(dw.NOISE)
        self.head = self._exchange(0, frame, (dw.NOISE,), consume)
        self._prepared = True

    def draft(self, sequence: int, logical_frame: bytes, lanes: tuple[PipelineProposalLane, ...], *, depth: int):
        if not self._prepared:
            raise RuntimeError("DeepSeek PP2 proposal head requires its startup embedding")
        if (type(depth) is not int or not 1 <= depth <= dw.BLOCK or type(lanes) is not tuple
                or not 0 < len(lanes) <= self._max_anchors):
            raise ValueError("DeepSeek PP2 invalid proposal depth or lane count")
        target = self._target
        frame = bytearray(self._frame(logical_frame, depth))
        seen, anchors, positions, slots, seeds, inverses = set(), [], [], [], [], []
        for lane in lanes:
            if (type(lane) is not PipelineProposalLane or type(lane.slot) is not int
                    or not 0 <= lane.slot < min(target.slots - 1, 1 << 32) or lane.slot in seen
                    or type(lane.position) is not int or not 0 <= lane.position <= _INT64_MAX
                    or lane.position + max(depth, dw.BLOCK - 1) >= target.context
                    or type(lane.anchor) is not int or not 0 <= lane.anchor < dw.VOCAB):
                raise ValueError("DeepSeek PP2 proposal requires distinct live slots and in-context anchor rows")
            noise = lane.noise
            if noise is None:
                seed = inverse = 0
            else:
                if (type(noise) is not tuple or len(noise) != 2
                        or any(type(word) is not int or not _INT64_MIN <= word <= _INT64_MAX for word in noise)):
                    raise ValueError("DeepSeek PP2 proposal requires signed64 sampling words")
                seed, inverse = noise
                value, = _F64.unpack(_BITS.pack(inverse))
                if not isfinite(value) or value <= 0:
                    raise ValueError("DeepSeek PP2 proposal requires positive finite inverse temperature")
            seen.add(lane.slot)
            frame.extend(_LANE.pack(lane.slot, lane.position, lane.anchor, seed, inverse))
            anchors.append(lane.anchor)
            positions.append(lane.position)
            slots.append(lane.slot)
            seeds.append(seed)
            inverses.append(inverse)

        def consume(rows):
            def tensor(values):
                return torch.tensor(values, dtype=torch.int64, device=target.device)

            ids = tensor(anchors)
            self._pending_ids, self._pending_rows = ids, rows
            try:
                noise = (tensor(seeds), tensor(inverses).view(torch.float64)) if any(inverses) else None
                result = self.head.draft(ids, tensor(positions), tensor(slots), None,
                                         lambda x: target._linear(x, target.w.head).float(), depth=depth, noise=noise)
                if self._pending_rows is not None:
                    raise RuntimeError("DeepSeek PP2 draft did not consume its native anchor rows")
                return result
            finally:
                self._pending_ids = self._pending_rows = None

        return self._exchange(sequence, bytes(frame), tuple(anchors), consume,
                              preflight=lambda: self._validate_owners(lanes, depth))

    def close(self):
        """Release the local owner after caller-owned tap operations retire."""
        self._transport.close()
        self.head = None
        self._prepared = False
