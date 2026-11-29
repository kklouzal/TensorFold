"""DeepSeek-V4.1-Flash forward on one SM70 rank: the 1Cat-vLLM DS41 forward with the friend's multi-request
packed attention (overlay patches 85/87), on TensorFold-owned KV pages, slots and collectives.

Order and arithmetic follow 1Cat-vLLM 4d57473d ``vllm/models/deepseek_v41/model.py`` (``_forward_fused``:
VLLM_V41_HC_FUSED=1, VLLM_V41_ROUTER_FUSED=1) with patch 87's ``attention_forward`` (packed FP4 KV rows on the
GPU, per-slot window rings, row-wise decode indexer, single-request prefill indexer). Kernels are the vendored
1Cat/overlay Triton kernels (``.kernels``), the 1Cat SM70 GGUF expert ops (``tensorfold.cuda.sm70.onecat_ds41``) and,
below the grouped-prefill threshold, the friend's expert-major decode experts (``ds41_decode_moe``, patch 240 EM3).

TensorFold changes, recorded: TP8 attention/dense (8 query heads, 1 output group, 4 indexer heads per rank)
and routed experts in ETP4 x EP2, ETP2 x EP4 or ETP1 x EP8. A layer's routed and shared partials form one 8-rank sum.
Every cross-rank sum is accumulated in FP32
and rounded once (upstream sums FP16 partials of 4 ranks); the decode indexer's per-rank head sums stay FP32.
Q8_0 / Q5_K dense projections stay quantized as 1Cat dmv13 planes (``tensorfold.cuda.sm70.ds41_dense``: dmv13 /
patch 112 for <= 32 rows, bounded restore + cuBLAS above); the embedding is vocabulary-sharded (one FP16 sum). The Engram rows come from mapped host memory (``engram.py``).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import torch

from .collectives import Collectives
from .weights import WORLD, ETP, Geometry, Weights

if TYPE_CHECKING:
    from .speculation import Speculation


DECODE_MAX = 8                 # patch 85: requests with more tokens take the single-request prefill indexer
BLOCK = 64                     # KV page: tokens per page (the friend's production --block-size 64)
# Version of the stored KV representation: the packed latent/indexer page rows, the window rings, the C2 partials, the
# Engram history and the prefix snapshot layout (prefix.SlotState) as written by this lane's kernels. It is part of a
# persisted KV image's identity (engine._kv_identity, kv_persist), so bump it whenever a change alters what any of
# them stores for the same tokens (encoding, quantization, row order, layout, semantics); a deploy that keeps the
# representation keeps it and restores its images. The source revision is deliberately not part of the identity.
KV_FORMAT = 1
# Fewest step tokens for the fused sparse attention (ds41_sparse_attention), from single-GPU timings at 180 W
# (attn-1 eager, attn-2 inside CUDA graphs): compressed layers keep patch 87's gather + bmm for graph-replayed decode
# buckets (<= 32 rows: 19-140 us vs the fused 43-147 us split / 108-168 us unsplit) and take the fused kernel above
# (eager 8192-row chunks 36 ms -> 8 ms; 48 graph rows 224 -> 199 us); window-only layers take it from 2 rows.
FUSED_MIN_COMPRESSED = 33
FUSED_MIN_WINDOW = 2
# Fewest step tokens for sequence-parallel HC (Shard): prompt chunks from here keep the FP32 HC residual, its
# transitions, the Engram gate and routing on 1/8 of the rows per rank; decode rows and graphs never take it.
SP_MIN = 1024
DRAFT_TAP_LAYERS = (37, 38, 39)


@dataclass(frozen=True)
class Shard:
    """Megatron-style sequence parallelism of one forward's rows: rank r owns rows [first, first + rows) with
    ``first`` = r * size, size = ceil(tokens / world) (the last ranks' shards may be shorter).
    Cross-rank sums of row partials are FP32 reduce-scatters (rounded once to FP16 per shard,
    as the FP32 all-reduce rounds), followed by FP16 all-gathers of the normalized next-sublayer inputs."""

    tokens: int
    size: int
    first: int
    rows: int
    world: int

    @classmethod
    def of(cls, tokens: int, rank: int, world: int):
        size = -(-tokens // world)
        first = rank * size
        return cls(tokens, size, first, max(0, min(tokens, first + size) - first), world)

    def take(self, x):
        return x[self.first:self.first + self.rows]

    def padded(self, partial):
        """[world * size, dims] FP32 copy of [tokens, dims] partials, zero rows past ``tokens``."""
        out = torch.empty(self.size * self.world, partial.shape[-1], dtype=torch.float32, device=partial.device)
        out[:self.tokens].copy_(partial)
        out[self.tokens:].zero_()
        return out


# --------------------------------------------------------------------------------------------- batch view
@dataclass
class Step:
    """One forward's batch: requests in row order, each a contiguous run of tokens (patch 85's MuStep)."""

    ids: torch.Tensor            # [T] int64
    positions: torch.Tensor      # [T] int64
    valid: torch.Tensor          # [T] bool
    token_req: torch.Tensor      # [T] int32 request row of each token (-1 padding)
    qsl: torch.Tensor            # [R + 1] int32 query start offsets
    qsl_cpu: list
    num_reqs: int
    req_slot: torch.Tensor       # [rows] int32 slot of each request row (scratch for padding rows)
    block_table: torch.Tensor    # [R, pages] int32 page ids of each request row
    prefill: list                # [(r, s0, s1, last position)]: requests with > DECODE_MAX tokens (host values)
    decode_index: torch.Tensor | None   # token rows of the other requests (None: all rows)
    # Image input (vision.py): rows of image spans (ids IMAGE_TOKEN_ID), their mask and their FP16 features; None
    # in every text step, whose forward is then exactly the text model's
    image: torch.Tensor | None = None          # [T] bool
    image_rows: torch.Tensor | None = None     # [V] int64, ascending
    features: torch.Tensor | None = None       # [V, 5120] FP16
    single_token_slots: bool = False           # decode graph: one row per live slot, scratch rows never commit
    pack_window_ring: bool = False             # ordinary graph opts in; transactional forwards commit after attention
    spec: Speculation | None = None            # verify only: the caller settles per-slot state
    expert_sample: torch.Tensor | None = None  # device scalar: 0 off, 1 prefill, 2 decode
    expert_prefill_phase: int | None = None   # eager sampled phase for sequence/vision routing (0 prefill, 1 decode)
    round_w576_routed: torch.Tensor | None = None  # experimental graph scalar: 1 stock local FP16, 0 retain FP32


def normalize_verify_step(step: Step, live_slots: int) -> Step:
    """Mask dead verify rows after the caller admits the request and slot tensors."""
    req = step.token_req
    slot = step.req_slot.index_select(0, req.clamp(0, step.num_reqs - 1))
    valid = step.valid if step.image is None else step.valid & ~step.image
    valid = valid & (req >= 0) & (req < step.num_reqs) & (slot >= 0) & (slot < live_slots)
    return replace(step, valid=valid)


# Field order, trailing extents and dtypes of one deferred pipeline row.
PIPELINE_OPERANDS = (
    ("hidden", (4, 5120), torch.float32),
    ("y", (5120,), torch.float16),
    ("pre", (4,), torch.float32),
    ("post", (4,), torch.float32),
    ("comb", (4, 4), torch.float32),
)


@dataclass(slots=True)
class PipelineBoundary:
    """Deferred layer-19 FFN transition, in that TP4 lane's original row order.

    Transport must match the entire logical Step separately. The receiver owns
    completed, writable CUDA storage for one call, since the transition updates
    its residual in place. A different owning rank cannot consume a lane's rows.
    """

    rank: int
    tokens: int
    hidden: torch.Tensor
    y: torch.Tensor
    pre: torch.Tensor
    post: torch.Tensor
    comb: torch.Tensor
    _consumed: bool = field(init=False, default=False, repr=False)

    def take(self, rank, tokens, rows, device):
        if (self._consumed or type(self.rank) is not int or self.rank != rank
                or type(self.tokens) is not int or self.tokens != tokens):
            raise ValueError("DeepSeek-V4.1 pipeline boundary belongs to another rank, step size or completed forward")
        operands = []
        spans = []
        for name, shape, dtype in PIPELINE_OPERANDS:
            tensor = getattr(self, name)
            if (not isinstance(tensor, torch.Tensor) or tensor.shape != (rows, *shape) or tensor.dtype != dtype
                    or tensor.device != device or not tensor.is_contiguous() or tensor.is_neg()):
                raise ValueError("DeepSeek-V4.1 pipeline boundary requires exact contiguous mHC operands")
            operands.append(tensor)
            start = tensor.data_ptr()
            spans.append((start, start + tensor.numel() * tensor.element_size()))
        spans.sort()
        if any(left[1] > right[0] for left, right in zip(spans, spans[1:])):
            raise ValueError("DeepSeek-V4.1 pipeline boundary operands overlap")
        self._consumed = True
        return tuple(operands)


def window_ring_bytes(rotorquant: bool) -> int:
    from .kernels.kv_pack import C_DIM, ROTOR_ROW
    from .kernels.mu_packed import RING

    return RING * (ROTOR_ROW if rotorquant else C_DIM * 2)


class Pool:
    """Packed latent/index pages and one FP16 or RotorQuant window ring per layer and slot."""

    def __init__(self, geometry: Geometry, pages: int, slots: int, device, *, layout=None, layer_ids=None):
        from .kernels.kv_pack import C_DIM, ROTOR_ROW
        from .kernels.mu_packed import PackedLayout, RING
        owned = range(geometry.layers) if layer_ids is None else layer_ids
        if layout is None:
            sources = {layer: geometry.compress_ratios[layer] for layer in geometry.kv_sources if layer in owned}
            layout = PackedLayout(sources, BLOCK)
        self.layout = layout
        self.pages = pages
        self.cache = torch.zeros(pages, self.layout.page_bytes, dtype=torch.uint8, device=device)
        width, dtype = (ROTOR_ROW, torch.uint8) if layout.rotorquant else (C_DIM, torch.float16)
        self._owned_rings = [torch.zeros(slots, RING, width, dtype=dtype, device=device) for _ in owned]
        # Attention indexes by absolute layer ID. Slot retirement touches only the local owners.
        self.rings = [None] * owned.start + self._owned_rings if owned.start else self._owned_rings
        self.free = list(range(pages - 1, -1, -1))    # lowest page first (pop from the end)
        self.owned: dict[int, list[int]] = {}

    def token_bytes(self) -> int:
        return self.layout.bytes_per_token

    def attach(self, slot: int, tokens: int) -> list[int]:
        need = -(-tokens // BLOCK)
        have = self.owned.setdefault(slot, [])
        if need > len(have) + len(self.free):
            raise MemoryError(f"KV pool exhausted: {need - len(have)} more pages needed, {len(self.free)} free")
        while len(have) < need:
            have.append(self.free.pop())
        return have

    def detach(self, slot: int) -> None:
        for page in reversed(self.owned.pop(slot, [])):
            self.free.append(page)
        self.free.sort(reverse=True)

    def reset_ring(self, slot: int) -> None:
        for ring in self._owned_rings:
            ring[slot].zero_()


@dataclass(frozen=True, slots=True)
class PipelineDraftOutput:
    """Output-stage logits and owned device taps for the caller's ordered full-step rows."""

    logits: torch.Tensor | None
    tap_rows: tuple[int, ...]
    tap_positions: torch.Tensor
    taps: torch.Tensor


# ------------------------------------------------------------------------------------------------ the model
class Target:
    def __init__(self, w: Weights, comm: Collectives, *, slots: int, pages: int, max_tokens: int, context: int,
                 engram, device, lattice, rope, layout, bias_vl=None, fp32_sp=False):
        stage = w.stage
        if comm.size != w.tp:
            raise ValueError("DeepSeek-V4.1 target weights and communicator have different TP widths")
        layer_ids = None if stage is None else stage.layer_ids
        if stage is not None:
            sources = {i: w.geometry.compress_ratios[i] for i in w.geometry.kv_sources if i in layer_ids}
            active = {} if layout is None else {i: region[0] for i, region in layout.regions.items()}
            if (comm.world.rank != w.rank or bias_vl is not None or fp32_sp
                    or layout is None or not layout.rotorquant or layout.block_size != BLOCK or active != sources
                    or [ly.index for ly in w.layers] != list(layer_ids)
                    or stage.owns_input != (engram is not None)):
                raise ValueError("DeepSeek-V4.1 pipeline target requires its local H64 text stage and KV owners")
        from .kernels import quant_rope, mu_state
        self.w, self.c, self.g = w, comm, w.geometry
        self.device = device
        self.slots = slots                    # the last slot is scratch (padding rows)
        self.context = context
        # positions the decode indexer's score rows cover (its FP32 cross-rank sum and top-512 read width //
        # ratio): the admitted context, or a smaller startup graph class (graphs.py) every row of the batch fits
        self.index_context = context
        self.max_tokens = max_tokens
        self.fp32_sp = fp32_sp
        self.pool = Pool(self.g, pages, slots, device, layout=layout, layer_ids=layer_ids)
        self.rotor_cache = None
        if layout.rotorquant:
            from .rotor_cache import RotorCache

            self.rotor_cache = RotorCache(device)
        self.engram = engram
        self.window_rope = quant_rope.rope_table(rope=rope, device=device)
        self.compressed_rope = quant_rope.rope_table(compressed=True, rope=rope, device=device)
        g = self.g
        self.hash_state = self.engram_rows = None
        if stage is None or stage.owns_input:
            self.hash_state = mu_state.MuEngramHashState(
                w.engram_token_map, w.engram_primes, w.engram_offsets, w.engram_multipliers, slots=slots - 1,
                pad_token_id=g.engram_pad, max_tokens=max_tokens, max_context=max(16384, context), trap=True)
        self.c2 = {}
        for layer in w.layers:
            if layer.owns_kv and layer.ratio == 2:
                self.c2[layer.index] = mu_state.MuC2State(layer.comp_norm, slots=slots - 1, trap=True)
        self.local = w.local_experts
        if self.hash_state is not None:
            self.engram_rows = torch.empty(max_tokens, 24 * 256, dtype=torch.float16, device=device)
        from tensorfold.cuda.sm70 import ds41_decode_moe
        # Routed experts below the grouped-prefill threshold.
        self.decode_moe = (ds41_decode_moe.Workspace(device) if w.expert_tensor_parallel_size == ETP
                           else ds41_decode_moe.Workspace(device, intermediate=g.moe_inter // w.expert_tensor_parallel_size))
        # Prefill routed experts (>= MIN_TOKENS rows): the friend's TurboMind lattice path (ds41_lattice_moe); its
        # canonical-bank workspace is the caller's (allocated before the KV pool is sized).
        self.lattice = lattice
        self.bias_vl = bias_vl             # [layers, experts] FP32: image rows' router bias (--vision), else None
        self.expert_usage = None          # rank 0's optional global-route counts, set before graph capture
        # Engram lookup telemetry for the deferred hot-row VRAM cache candidate (off unless the variable names a
        # file; rank 0 only, since every rank looks up the same rows): appends each forward's valid hashed row ids
        # (int64 [tokens, 2 tables, 24 heads], table-local) for offline hit-rate / churn analysis.
        import os
        trace = os.environ.get("TENSORFOLD_DS41_ENGRAM_TRACE") if w.rank == 0 and self.hash_state is not None else None
        self.engram_trace = open(trace, "ab") if trace else None

    # ---- slot lifecycle (every rank, same order)
    def reset_slot(self, slot: int) -> None:
        self.pool.reset_ring(slot)
        if self.hash_state is not None:
            self.hash_state.reset_slot(slot)
        for state in self.c2.values():
            state.reset_slot(slot)

    # ---- small pieces
    def _norm(self, x, weight):
        from .kernels.norm import rms_norm
        return rms_norm(x, weight, self.g.eps)

    @staticmethod
    def _linear(x, weight):
        from tensorfold.cuda.sm70.ds41_dense import Group
        if isinstance(weight, Group):
            return weight(x)[0]
        return torch.matmul(x, weight.t())

    def embed(self, ids):
        """Vocabulary-shard lookup, followed by one exact FP16 sum over the local TP ranks."""
        from tensorfold.cuda.sm70 import ds41_dense as dense
        rows = torch.empty(ids.shape[0], self.g.hidden, dtype=torch.float16, device=ids.device)
        dense.q5k_rows(self.w.embed, ids, self.w.embed_first, rows)
        return self.c.exact_sum_half(rows)

    # ---- attention (patch 87 attention_forward)
    def attention(self, ly, x, step: Step, table, shared, shard=None):
        from .kernels import quant_rope as qr_ops
        from .kernels import mu_packed as pk
        from .kernels.rope_qdq import decode_window_rope, rope_qdq
        tokens = x.shape[0]
        positions = step.positions
        q_low, kv_low = ly.qa_kv(x)
        qr = self._norm(q_low, ly.q_norm)
        query = qr_ops.apply_rope(self._linear(qr, ly.wq_b).view(tokens, -1, 512), positions, table)
        pool = self.pool
        ring = pool.rings[ly.index]
        rotor = self.rotor_cache
        cold = shared.get("rotor_cold_legacy")
        valid = step.valid
        # A one-row request reads the current value from window; the prior
        # RING-1 positions never alias the ring row being written here.
        ordinary_decode = step.single_token_slots and step.spec is None
        decode_ring = (ring, step.req_slot, step.valid) if rotor is None and ordinary_decode else None
        h64_ring = None
        if rotor is not None:
            valid = shared["rotor_valid"]
            if cold is None:
                query = rotor.rotate(query, valid, ly.index)
                if ordinary_decode and step.pack_window_ring:
                    h64_ring = (ring, positions, step.req_slot)
            if cold is None and ordinary_decode and 1 <= tokens <= 64:
                physical_window = decode_window_rope(kv_low, positions, table, ly.kv_norm, self.g.eps)
            else:
                normalized_window = self._norm(kv_low, ly.kv_norm)
                physical_window = qr_ops.apply_rope(normalized_window, positions, table)
            window = rotor.pack(physical_window, valid, ly.index, decode_ring=h64_ring)
        elif decode_ring is not None and 1 <= tokens <= 64:
            window = rope_qdq(kv_low, positions, table, group=qr_ops.ATTENTION_FP8_GROUP, decode_ring=decode_ring,
                              decode_norm=(ly.kv_norm, self.g.eps))
        else:
            window = rope_qdq(self._norm(kv_low, ly.kv_norm), positions, table,
                              group=qr_ops.ATTENTION_FP8_GROUP, decode_ring=decode_ring)
        decode_keys = (ordinary_decode and rotor is not None and cold is None
                       and ly.ratio != 0 and tokens < FUSED_MIN_COMPRESSED)
        if decode_keys and (ly.owns_kv or ly.has_indexer):
            # A source write or index selection ends the current compressed key lifetime.
            shared.pop("decode_key_selection", None)
        extra = {}
        if ly.ratio:
            if ly.owns_kv:
                latent = self._compress(ly, x, step)
                key = self._norm(self._linear(latent, ly.idx_wk), ly.idx_k_norm)
                key = qr_ops.apply_rope(key, (positions - (ly.ratio - 1)).clamp_min(0), table)
                pk.insert_rows(pool.cache, key, positions, valid, step.token_req, step.block_table,
                               layout=pool.layout, layer=ly.index, compressed=False)
                compact = qr_ops.apply_rope(latent, (positions - ly.ratio + 1).clamp_min(0), table)
                if rotor is not None:
                    live = valid if ly.ratio == 1 else valid & ((positions + 1) % ly.ratio == 0)
                    if cold is not None:
                        # Consumers read only the latest source. Keep its scratch pages across a layer pause.
                        scratch = pk.PackedLayout({ly.index: ly.ratio}, pool.layout.block_size)
                        pages = torch.empty(cold["table"].numel(), scratch.page_bytes, device=x.device,
                                            dtype=torch.uint8)
                        pk.insert_rows(pages, compact, positions, valid, step.token_req, cold["table"],
                                       layout=scratch, layer=ly.index, compressed=True)
                        cold["source"] = (ly.index, pages, scratch)
                    compact = rotor.pack(compact, live, ly.index)
                pk.insert_rows(pool.cache, compact, positions, valid, step.token_req, step.block_table,
                               layout=pool.layout, layer=ly.index, compressed=True)
            if ly.has_indexer:
                shared["topk"] = self._select(ly, x, qr, step, table, shared)
            if cold is None:
                extra = dict(cache=pool.cache, block_table=step.block_table, layout=pool.layout, layer=ly.source,
                             topk=shared["topk"])
            else:
                source, pages, scratch = cold["source"]
                if source != ly.source:
                    raise RuntimeError("DeepSeek cold prefill lost its compact source")
                extra = dict(cache=pages, block_table=cold["table"], layout=scratch, layer=source,
                             topk=shared["topk"])
        if cold is None:
            if decode_keys:
                topk = shared["topk"]
                buffers = shared.get("decode_key_buffers")
                if buffers is None:
                    # One full-stride workspace inside the captured forward.
                    buffers = shared["decode_key_buffers"] = pk.gather_buffers(
                        tokens, pk.WINDOW + topk.shape[1], query.device)
                selection = shared.get("decode_key_selection")
                reuse = selection is not None and selection[0] == ly.source and selection[1] is topk
                extra.update(key_buffers=buffers, reuse_compressed=reuse)
            output = self._attend(query, step, ring, window, ly.sink, **extra)
            if decode_keys and not reuse:
                shared["decode_key_selection"] = (ly.source, topk)
        else:
            # This cold path uses an FP8 window and E2M1 compact attention operands.
            window_operand = rope_qdq(normalized_window, positions, table, group=qr_ops.ATTENTION_FP8_GROUP)
            torch._assert_async(torch.isfinite(query).all(), f"DeepSeek layer {ly.index}: nonfinite cold attention query")
            output = self._attend(query, step, cold["ring"], window_operand, ly.sink, **extra)
            torch._assert_async(torch.isfinite(output).all(), f"DeepSeek layer {ly.index}: nonfinite cold attention output")
        if decode_ring is None and h64_ring is None:
            if step.spec is not None:
                step.spec.backup_ring(ly.index, step)
            pk.insert_ring(ring, window, positions, valid, step.token_req, step.qsl, step.req_slot)
        if rotor is not None and cold is None:
            output = rotor.rotate(output, valid, ly.index, inverse=True)
        # Each original output group keeps its contiguous, 32-channel-aligned heads.
        output = rope_qdq(output, positions, table, inverse=True, group=qr_ops.ATTENTION_FP8_GROUP)
        if isinstance(ly.wo_a, tuple):
            # The two original output groups project their own eight heads.
            projected = torch.cat([self._linear(output[:, i * 8:(i + 1) * 8].reshape(tokens, -1).contiguous(), weights)
                                   for i, weights in enumerate(ly.wo_a)], dim=1)
        else:
            projected = self._linear(output.reshape(tokens, -1), ly.wo_a)
        partial = self._linear(projected, ly.wo_b)
        if shard is not None:
            return self.c.scatter_sum(shard.padded(partial), shard)
        return self.c.sum(partial)

    def _compress(self, ly, x, step):
        if ly.ratio == 1:
            return self._norm(self._linear(x, ly.comp_wkv), ly.comp_norm)
        xf = x.float()
        values, scores = self._linear(xf, ly.comp_wkv), self._linear(xf, ly.comp_wgate)
        state = self.c2[ly.index]
        latent, _ = state(values, scores, step.positions, step.token_req, step.qsl, step.req_slot,
                          commit_single=step.single_token_slots and step.spec is None)
        if step.spec is not None:
            step.spec.snapshot_c2(ly.index, values, scores, step)
        elif not step.single_token_slots:
            state.commit_all(values, scores, step.positions, step.qsl, step.req_slot, step.num_reqs, step.token_req)
        return latent

    def _select(self, ly, x, qr, step, table, shared):
        """Top-512 compressed positions per token, with the checkpoint's decoder candidate pool."""
        from .kernels import index_shard
        from .kernels import mu_packed as pk
        from .kernels.rope_qdq import rope_qdq
        tokens = x.shape[0]
        query = self._linear(qr, ly.idx_wq_b).view(tokens, -1, 128)
        query = rope_qdq(query, step.positions, table, fp4=True, group=32)
        weights = self._linear(x, ly.idx_proj) * (1.0 / 64.0)
        width = self.index_context // ly.ratio
        hierarchy = None
        block = self.g.candidate_block
        blocks = self.g.candidate_blocks
        candidate_source = self.g.candidate_source
        if 0 <= candidate_source <= ly.index:
            # Prefill uses the host-known extent. Decode uses its fixed
            # graph width because per-replay positions remain device-owned.
            prefill_rows = sum(s1 - s0 for _, s0, s1, _ in step.prefill)
            extent = max((last + 1 for _, _, _, last in step.prefill), default=0) // ly.ratio
            if prefill_rows < tokens:
                extent = max(extent, width)
            if extent > blocks * block:
                publish = ly.index == candidate_source
                if publish:
                    shared["index_candidates"] = torch.empty((tokens, blocks), dtype=torch.int32, device=query.device)
                candidates = shared["index_candidates"]
                if ly.index == self.g.index_sources[-1]:
                    del shared["index_candidates"]
                hierarchy = candidates, block, publish
        if (not step.prefill and step.decode_index is None
                and index_shard.eligible(query.shape[1], self.w.tp, width)):
            # decode rows: every rank scores all 32 heads over its 1/8 of the key blocks (K4, index_shard). One row
            # also takes it: the head-sharded scores pad 4 heads to a 16-head tile over every key and all-reduce a
            # full-width FP32 row, 15.5 vs 14.1 ms per token at 4K and 19.8 vs 15.5 ms at 512K (2026-11-28).
            return index_shard.select_decode(query, weights, step.positions, step.valid, step.token_req,
                                             self.pool.cache, step.block_table, layout=self.pool.layout,
                                             source=ly.source, ratio=ly.ratio, width=width, rank=self.w.rank,
                                             comm=self.c.world, hierarchy=hierarchy)
        return pk.select_positions(query, weights, step.positions, step, self.pool.cache, step.block_table,
                                   layout=self.pool.layout, source=ly.source, ratio=ly.ratio,
                                   width=width, all_reduce=self._sum_half,
                                   score_dtype=torch.float32, row_split=(self.w.rank, self.w.tp, self.c.world.all_gather),
                                   hierarchy=hierarchy)

    def _sum_half(self, scores):
        """The indexer's TP sum: FP32 (decode) or FP16 (prefill tiles) per-rank scores, one FP16 rounding."""
        return self.c.sum(scores, torch.float16)

    def _attend(self, query, step, ring, window, sink, *, cache=None, block_table=None, layout=None, layer=None,
                topk=None, key_buffers=None, reuse_compressed=False):
        """Sparse attention [T, local heads, 512]: the fused kernel (patch 181, ``ds41_sparse_attention``: keys
        streamed from the ring / pages, no gathered key buffer) from FUSED_MIN_* step tokens, else patch 87's
        gather + bmm passes (decode buckets of compressed layers); both read the same keys and FP16 probabilities."""
        if query.shape[0] >= (FUSED_MIN_COMPRESSED if cache is not None else FUSED_MIN_WINDOW):
            from tensorfold.cuda.sm70 import ds41_sparse_attention as fused
            tokens = query.shape[0]
            # Reusing decoded rows pays off with compressed attention, and resumed chunks need more rows
            # to amortize the expansion across the old-window seam.
            decode_window = (cache is not None and fused.CURRENT_WINDOW_MIN <= tokens <= fused.CURRENT_WINDOW_MAX
                             and ring.dtype == torch.uint8 and step.image is None and step.num_reqs == 1
                             and len(step.prefill) == 1 and step.prefill[0][:3] == (0, 0, tokens)
                             and (step.prefill[0][3] == tokens - 1 or tokens >= 4096))
            window = window.contiguous()
            if query.shape[1] == 16:
                # The SM70 extension is exactly H8, with a shared single KV latent.
                return torch.cat([fused.attend(query[:, first:first + 8].contiguous(), step.positions, step,
                                               step.req_slot, ring, window, sink[first:first + 8],
                                               cache=cache, block_table=block_table, layout=layout, source=layer,
                                               topk=topk, decode_window=decode_window)
                                  for first in (0, 8)], dim=1)
            return fused.attend(query.contiguous(), step.positions, step, step.req_slot, ring, window,
                                sink, cache=cache, block_table=block_table, layout=layout, source=layer, topk=topk,
                                decode_window=decode_window)
        from .kernels import mu_packed as pk
        centroids = (self.rotor_cache.centroids
                     if cache is not None and ring.dtype == torch.uint8 and not reuse_compressed else None)
        return pk.attend(query, step.positions, step, step.req_slot, ring, window, sink, cache=cache,
                         block_table=block_table, layout=layout, source=layer, topk=topk, rotor_centroids=centroids,
                         key_buffers=key_buffers, reuse_compressed=reuse_compressed)

    # ---- MoE
    def moe(self, ly, x, image=None, shard=None, x_rows=None, *, step=None):
        """Experts for ``x`` [T, H]; ``image``: bool [T] rows that route with the vision bias; with ``shard``,
        routing runs on this rank's rows ``x_rows`` (gathered after) and the result is this rank's FP16 shard rows."""
        from tensorfold.cuda.sm70 import ds41_lattice_moe as lattice_moe
        from tensorfold.cuda.sm70 import onecat_ds41 as native
        from .kernels.band import add_halves, route_local
        from .kernels.mhc import fp32_projection
        g = self.g
        round_routed = step.round_w576_routed if step is not None else None
        logits = fp32_projection(x if shard is None else x_rows, ly.gate)
        mask = image if image is None or shard is None else shard.take(image)
        expert_to_local = getattr(ly, "expert_to_local", None)
        if mask is None and shard is None:
            # The router epilogue maps global IDs to this group's local experts.
            if step is not None and step.expert_sample is not None:
                local, weights = route_local(
                    logits, ly.gate_bias, g.top_k, g.routed_scale, self.local.start, len(self.local),
                    expert_to_local=expert_to_local, expert_counts=self.expert_usage.counts[:, ly.index],
                    expert_sample=step.expert_sample, req_slot=step.req_slot if step.single_token_slots else None,
                    scratch_slot=self.slots - 1,
                )
            elif expert_to_local is None:
                local, weights = route_local(logits, ly.gate_bias, g.top_k, g.routed_scale, self.local.start,
                                             len(self.local))
            else:
                local, weights = route_local(logits, ly.gate_bias, g.top_k, g.routed_scale, self.local.start,
                                             len(self.local), expert_to_local=expert_to_local)
        else:
            if mask is None:
                from .kernels.router import route_topk

                probabilities, ids = route_topk(logits, ly.gate_bias, g.top_k, g.routed_scale)
            else:       # image rows route with the vision bias (upstream Gate.bias_vl; weights stay unbiased)
                from .vision import route_with_vision

                probabilities, ids = route_with_vision(logits, ly.gate_bias, self.bias_vl[ly.index], mask,
                                                       g.top_k, g.routed_scale)
            ids = ids.to(torch.int32)
            if shard is not None:
                # Share global routes before applying the receiving rank's own expert mapping.
                ids = self.c.gather_rows(ids, shard)
                probabilities = self.c.gather_rows(probabilities, shard)
            if step is not None and step.expert_prefill_phase is not None:
                self.expert_usage.count_routes(ids, layer=ly.index, phase=step.expert_prefill_phase)
            if expert_to_local is None:
                first = self.local.start
                local = ids - first
                mine = (local >= 0) & (local < len(self.local))
                local = torch.where(mine, local, torch.zeros_like(local)).contiguous()
                weights = torch.where(mine, probabilities.float(),
                                      torch.zeros_like(probabilities, dtype=torch.float32)).contiguous()
            else:
                from .kernels.band import place_routes

                local, weights = place_routes(ids, probabilities, expert_to_local)
        if round_routed is not None and ly.expert_groups_changed:
            if (shard is not None or image is not None or not step.single_token_slots or not step.pack_window_ring
                    or x.shape[0] >= lattice_moe.MIN_TOKENS):
                raise RuntimeError("experimental W576 combine requires a captured ordinary H64 text row batch")
            # Independent dense scratch lives on the same stream. Its fresh FP16 down rows outlive native combine.
            hidden = native.shared_swiglu(*ly.sh_gu(x))
            shared_out = self._linear(hidden, ly.sh_down)
            send = self.decode_moe.experts(x.contiguous(), local, weights, ly.exp_gate, ly.exp_up, ly.exp_down,
                                           ly.gate_up_type, ly.down_type, ly.down_left,
                                           fragment_down=self.w.compact_expert_down,
                                           shared=shared_out, round_routed=round_routed)
            return self.c.sum(send, torch.float16)
        padded_rows = None
        if x.shape[0] >= lattice_moe.MIN_TOKENS:   # grouped lattice GEMMs (no host sync)
            if (self.fp32_sp and ly.expert_groups_changed and shard is not None and image is None
                    and SP_MIN <= shard.tokens == x.shape[0] <= self.max_tokens):
                padded_rows = shard.size * 8
            out = lattice_moe.experts(x.contiguous(), local, weights, ly.exp_gate, ly.exp_up, ly.exp_down,
                                      ly.gate_up_type, ly.down_type, ly.down_left, self.lattice,
                                      fragment_down=self.w.compact_expert_down,
                                      fp32_sp_rows=padded_rows)
        else:  # EM3 expert-major decode is graph-capturable.
            out = self.decode_moe.experts(x.contiguous(), local, weights, ly.exp_gate, ly.exp_up, ly.exp_down,
                                          ly.gate_up_type, ly.down_type, ly.down_left,
                                          fragment_down=self.w.compact_expert_down)
        hidden = native.shared_swiglu(*ly.sh_gu(x))
        if shard is not None:
            total = out if padded_rows is not None else shard.padded(out)
            total[:shard.tokens] += self._linear(hidden, ly.sh_down)
            return self.c.scatter_sum(total, shard)
        return self.c.sum(add_halves(out, self._linear(hidden, ly.sh_down)), torch.float16)

    # ---- Engram
    def engram_layer(self, ly, hidden, hashes, valid, shard=None):
        from .kernels.engram import apply_engram_gate
        tokens = hashes.shape[0]        # every row of the step (with a shard, hidden holds only this rank's)
        channel = self.g.engram_layers.index(ly.index)
        rows = self.engram.lookup(hashes, channel, self.engram_rows[:tokens])
        projected = self.c.gather(self._linear(rows, ly.engram_wkv))
        if shard is not None:       # every rank projects all rows (column-sharded weight); gates its own rows
            projected, valid = shard.take(projected), shard.take(valid)
        return apply_engram_gate(hidden, projected, ly.engram_q, ly.engram_k, valid, inplace=True)

    # ---- the whole forward (begin / layers / end: a prompt chunk may pause between layers while decode rounds run)
    def forward(self, step: Step, logits_rows: torch.Tensor | None):
        """Run every layer for ``step``; return this rank's vocabulary-shard logits [rows, vocab / 8] (FP32) of
        ``logits_rows`` (None: no logits)."""
        if self.w.stage is not None:
            raise ValueError("DeepSeek-V4.1 use forward_stage for a pipeline target")
        state = self.begin(step)
        self.layers(state, self.units)
        return self.end(state, logits_rows)

    def forward_stage(self, step: Step, logits_rows: torch.Tensor | None = None, *,
                      boundary: PipelineBoundary | None = None,
                      draft_taps: tuple[tuple[int, int], ...] | None = None,
                      vision_rows: tuple[int, ...] | None = None, vision_features: torch.Tensor | None = None
                      ) -> PipelineBoundary | PipelineDraftOutput | torch.Tensor | None:
        """Private eager TP4 stage. The caller matches Step identity and retires both stages' slots.

        Output-stage ``draft_taps`` names distinct live full-step rows and their expected positions,
        in agreed caller order on all four ranks. It returns a ``PipelineDraftOutput`` with tensors
        owned by the caller and ready on the current stream. No draft ring or transaction is updated.

        The private vision witness supplies agreed full-Step image rows; only
        the input stage receives its borrowed, immutable FP16 feature span.
        """
        stage = self.w.stage
        if (stage is None or step.spec is not None or step.image is not None or step.expert_sample is not None
                or step.expert_prefill_phase is not None or step.round_w576_routed is not None):
            raise ValueError("DeepSeek-V4.1 pipeline forward requires a fixed text stage")
        tokens = step.ids.shape[0]
        if not 0 < tokens <= self.max_tokens:
            raise ValueError("DeepSeek-V4.1 pipeline forward exceeds its planned row capacity")
        if vision_rows is not None:
            if draft_taps is not None:
                raise ValueError("DeepSeek PP2 image prefill cannot request draft taps")
            step = self._stage_image(step, vision_rows, vision_features)
        elif vision_features is not None:
            raise ValueError("DeepSeek PP2 image features require agreed image rows")
        if stage.owns_input:
            if boundary is not None or logits_rows is not None or draft_taps is not None:
                raise ValueError("DeepSeek-V4.1 input stage accepts tokens and produces only the mHC boundary")
            state = self.begin(step)
        else:
            if type(boundary) is not PipelineBoundary:
                raise ValueError("DeepSeek-V4.1 output stage requires its incoming mHC boundary")
            if draft_taps is not None:
                return self._forward_stage_with_draft_taps(step, boundary, logits_rows, draft_taps)
            state = self._resume_stage(step, boundary)
        self.layers(state, self.units)
        return state["boundary"] if stage.owns_input else self.end(state, logits_rows)

    def _stage_image(self, step, rows, features):
        from .vision import MAX_TOKENS, OUT_DIM

        tokens = step.ids.shape[0]
        if (step.single_token_slots or step.num_reqs != 1 or type(rows) is not tuple
                or not 0 < len(rows) <= min(tokens, MAX_TOKENS)
                or any(type(row) is not int or not 0 <= row < tokens for row in rows)
                or any(i >= j for i, j in zip(rows, rows[1:]))):
            raise ValueError("DeepSeek PP2 image prefill needs ordered distinct live rows")
        bias = self.bias_vl
        if (not isinstance(bias, torch.Tensor) or bias.shape != (self.g.layers, self.g.experts)
                or bias.device != self.device or bias.dtype != torch.float32):
            raise ValueError("DeepSeek PP2 image prefill needs local vision routing bias")
        if self.w.stage.owns_input:
            if (not isinstance(features, torch.Tensor) or features.shape != (len(rows), OUT_DIM)
                    or features.device != self.device or features.dtype != torch.float16 or not features.is_contiguous()):
                raise ValueError("DeepSeek PP2 input stage needs its ordered contiguous FP16 vision span")
        elif features is not None:
            raise ValueError("DeepSeek PP2 output stage consumes the image mask without features")
        indices = torch.tensor(rows, dtype=torch.long, device=self.device)
        mask = torch.zeros(tokens, dtype=torch.bool, device=self.device)
        mask[indices] = True
        return replace(step, image=mask, image_rows=indices if self.w.stage.owns_input else None, features=features)

    def _forward_stage_with_draft_taps(self, step, boundary, logits_rows, requested):
        tokens = step.ids.shape[0]
        if (type(requested) is not tuple or not 0 < len(requested) <= tokens
                or any(type(pair) is not tuple or len(pair) != 2
                       or type(pair[0]) is not int or not 0 <= pair[0] < tokens
                       or type(pair[1]) is not int or not 0 <= pair[1] < self.context for pair in requested)):
            raise ValueError("DeepSeek-V4.1 pipeline taps require valid full-step row and position pairs")
        rows, expected = zip(*requested, strict=True)
        if len(set(rows)) != len(rows):
            raise ValueError("DeepSeek-V4.1 pipeline tap rows must be distinct")
        cuts = self._draft_tap_cuts()
        indices = torch.tensor(rows, dtype=torch.int64, device=self.device)
        positions = step.positions.index_select(0, indices)
        expected = torch.tensor(expected, dtype=torch.int64, device=self.device)
        if type(step.num_reqs) is not int or not 0 < step.num_reqs <= step.req_slot.numel():
            raise ValueError("DeepSeek-V4.1 pipeline taps require a valid Step request owner map")
        requests = step.token_req.index_select(0, indices).to(torch.int64)
        owners = (requests >= 0) & (requests < step.num_reqs)
        slots = step.req_slot.index_select(0, requests.clamp(0, step.num_reqs - 1))
        live = step.valid.index_select(0, indices) & owners & (slots >= 0) & (slots < self.slots - 1)
        # This eager binding rejects a foreign or dead row before consuming the one-shot boundary.
        if not (live & (positions == expected)).all().item():
            raise ValueError("DeepSeek-V4.1 pipeline tap rows do not match live Step positions")
        out = torch.empty((len(rows), len(cuts) * self.g.hidden), dtype=torch.float16, device=self.device)
        state = self._resume_stage(step, boundary)
        self._advance_with_draft_taps(state, self.units, indices, out, cuts, None)
        return PipelineDraftOutput(self.end(state, logits_rows), rows, positions, out)

    def begin(self, step: Step) -> dict:
        """Hash and embed ``step``'s tokens; the returned state runs through ``layers`` then ``end``. A paused
        state holds only its own tensors: per-slot KV, rings, Engram history and C2 partials are written in layer
        order, so other forwards may run between its layers (they touch other slots)."""
        spec = step.spec
        if spec is not None:
            spec.validate_step(self, step)
            if getattr(getattr(self, "w", None), "stage", None) is not None:
                raise ValueError("PP2 input verification requires begin_pipeline_verify with the normalized lease")
            step = normalize_verify_step(step, self.slots - 1)
        # Image-span rows are dead Engram n-gram members (upstream: valid & ~image into the hash state, its commit
        # and the Engram gate); KV and attention keep every row.
        valid = step.valid if step.image is None else step.valid & ~step.image
        return self._begin_step(step, valid)

    def begin_pipeline_verify(self, step: Step) -> dict:
        """Enter the private input verify from the owner's already-normalized Step lease."""
        from .speculation import PipelineInputSpeculation

        spec = step.spec
        if type(spec) is not PipelineInputSpeculation:
            raise ValueError("PP2 input verification requires its prepared local speculation owner")
        spec.validate_step(self, step)
        return self._begin_step(step, step.valid)

    def _begin_step(self, step: Step, valid: torch.Tensor) -> dict:
        g = self.g
        spec = step.spec
        tokens = step.ids.shape[0]
        if step.single_token_slots and spec is None:
            hashes = self.hash_state(step.ids, step.positions, valid, step.token_req, step.qsl, step.req_slot,
                                     commit_single=True)
        else:
            hashes = self.hash_state(step.ids, step.positions, valid, step.token_req, step.qsl, step.req_slot)
            if spec is not None:
                spec.snapshot_hash(step)
            else:
                self.hash_state.commit_all(step.ids, step.positions, valid, step.qsl, step.req_slot, step.num_reqs,
                                           step.token_req)
        if self.engram_trace is not None:
            self.engram_trace.write(hashes[valid].cpu().numpy().tobytes())
        hidden = self.embed(step.ids)
        if step.image is not None:        # the tower's FP16 span rows replace the image token's embedding
            if self.bias_vl is None:
                raise RuntimeError("an image step on an engine without the vision router bias")
            hidden.index_copy_(0, step.image_rows, step.features)
        shard = Shard.of(tokens, self.w.rank, self.w.tp) if tokens >= SP_MIN else None
        if shard is not None:       # this rank's rows of the HC residual
            hidden = shard.take(hidden)
        # FP16 cannot carry the HC residual range of valid special tokens: the stream stays FP32 (upstream)
        hidden = hidden.float()[:, None].expand(-1, g.hc, -1).contiguous()
        pre = torch.zeros(hidden.shape[0], g.hc, device=hidden.device, dtype=torch.float32)
        pre[:, 0] = 1
        return self._initial_state(step, hidden, pre, hashes, valid, shard)

    def _initial_state(self, step, hidden, pre, hashes, valid, shard):
        tokens = step.ids.shape[0]
        shared = {"topk": None}
        if self.rotor_cache is not None:
            from .rotor_cache import live_rows

            shared["rotor_valid"] = live_rows(step, self.slots - 1) if step.spec is None else valid
            if (9 <= tokens < 1024 and step.image is None and step.num_reqs == 1
                    and step.prefill == [(0, 0, tokens, tokens - 1)]):
                from .kernels.kv_pack import C_DIM
                from .kernels.mu_packed import RING

                block_size = self.pool.layout.block_size
                blocks = -(-tokens // block_size)
                shared["rotor_cold_legacy"] = {
                    "table": torch.arange(blocks, device=hidden.device, dtype=torch.int32).view(1, blocks),
                    # Starts at position zero, so historical ring operands are always masked.
                    "ring": torch.empty((1, RING, C_DIM), device=hidden.device, dtype=torch.float16),
                }
        return {"step": step, "hashes": hashes, "hidden": hidden, "pre": pre, "shared": shared,
                "mix": None, "half": None, "next": 0, "result": None, "valid": valid,
                "image": step.image, "shard": shard}

    def _resume_stage(self, step: Step, boundary: PipelineBoundary):
        from .kernels.mhc_fused import hc_transition

        tokens = step.ids.shape[0]
        shard = Shard.of(tokens, self.w.rank, self.w.tp) if tokens >= SP_MIN else None
        rows = tokens if shard is None else shard.rows
        hidden, y, pre, post, comb = boundary.take(self.w.rank, tokens, rows, self.device)
        first = self.w.layers[0]
        inputs, mix = hc_transition(hidden, y, post, comb, pre, first.attn_norm,
                                    first.hc["attn_fn"], first.hc["attn_scale"], first.hc["attn_base"])
        state = self._initial_state(step, hidden, pre, None, step.valid, shard)
        state["mix"] = (inputs if shard is None else self.c.gather_rows(inputs, shard), mix)
        return state

    @property
    def units(self) -> int:
        """Pause points of a forward: two units per layer (attention, then experts)."""
        return 2 * len(self.w.layers)

    def layers(self, st: dict, stop: int, marks: list | None = None) -> None:
        """Advance ``st`` through units [st["next"], stop): unit 2i is layer i's attention (with its Engram and
        HC transition), unit 2i+1 its experts (with the transition into layer i+1). A pause at either changes no
        kernel or row, so a paused prompt forward computes exactly what an unpaused one does. ``marks``: append
        (first unit, CUDA events at the start and after each unit) for the caller's per-unit cost estimate."""
        from .kernels.mhc import collapse_hc, expand_hc, hc_mixes
        from .kernels.mhc_fused import hc_transition
        w = self.w
        layers = w.layers
        step, hashes, shared, shard = st["step"], st["hashes"], st["shared"], st["shard"]
        moe_step = step if step is not None and (
            step.round_w576_routed is not None or getattr(self, "expert_usage", None) is not None) else None
        # with a shard, HC state (hidden, pre, mixes) holds this rank's rows; sublayer inputs are gathered whole
        full = (lambda rows: rows) if shard is None else (lambda rows: self.c.gather_rows(rows, shard))
        hidden, pre, state, half = st["hidden"], st["pre"], st["mix"], st["half"]
        events = None
        if marks is not None:
            events = [torch.cuda.Event(enable_timing=True)]
            events[0].record()
            marks.append((st["next"], events))
        for u in range(st["next"], stop):
            i, second = divmod(u, 2)
            ly = layers[i]
            if not second:
                if ly.engram_wkv is not None:
                    hidden = self.engram_layer(ly, hidden, hashes, st["valid"], shard)
                    state = None
                if state is None:
                    attn_mix = hc_mixes(hidden, ly.hc["attn_fn"], ly.hc["attn_scale"], ly.hc["attn_base"])
                    inputs = full(collapse_hc(hidden, pre, ly.attn_norm))
                else:
                    inputs, attn_mix = state
                table = self.compressed_rope if ly.ratio else self.window_rope
                y = self.attention(ly, inputs, step, table, shared, shard)
                rows, ffn_mix = hc_transition(hidden, y, attn_mix[1], attn_mix[2], attn_mix[0], ly.ffn_norm,
                                              ly.hc["ffn_fn"], ly.hc["ffn_scale"], ly.hc["ffn_base"])
                half = (full(rows), ffn_mix, rows)
            else:
                inputs, ffn_mix, rows = half
                half = None
                if moe_step is None:
                    y = self.moe(ly, inputs, st["image"], shard, rows)
                else:
                    y = self.moe(ly, inputs, st["image"], shard, rows, step=moe_step)
                pre = ffn_mix[0]
                following = layers[i + 1] if i + 1 < len(layers) else None
                if following is not None and following.engram_wkv is None:
                    inputs, mix = hc_transition(hidden, y, ffn_mix[1], ffn_mix[2], pre, following.attn_norm,
                                                following.hc["attn_fn"], following.hc["attn_scale"],
                                                following.hc["attn_base"])
                    state = (full(inputs), mix)
                elif following is not None:
                    hidden = expand_hc(y, hidden, ffn_mix[1], ffn_mix[2], inplace=True)
                    state = None
                elif getattr(w, "stage", None) is not None and w.stage.owns_input:
                    # Stage B owns the next attention weights. Do not collapse the delayed residual here.
                    st["boundary"] = PipelineBoundary(w.rank, step.ids.shape[0], hidden, y, pre, ffn_mix[1], ffn_mix[2])
                else:
                    st["result"], _ = hc_transition(hidden, y, ffn_mix[1], ffn_mix[2], pre, w.norm)
            if events is not None:
                events.append(torch.cuda.Event(enable_timing=True))
                events[-1].record()
        st.update(hidden=hidden, pre=pre, mix=state, half=half, next=max(st["next"], stop))

    def layers_with_draft_taps(self, st: dict, stop: int, tap_rows: torch.Tensor, out: torch.Tensor,
                               marks: list | None = None) -> None:
        """Advance an opt-in forward and copy each crossed draft tap into caller-owned FP16 out.

        tap_rows names full-step rows in caller order and must agree across the tensor-parallel
        ranks. The output has shape [len(tap_rows), 3 * hidden],
        with consecutive columns for layers 37, 38, and 39. This call writes the slices whose attention
        units lie in [st["next"], stop). To fill every slice, use this method for every segment which
        crosses a tap and keep the same rows and output through the last one. Buffers must stay valid,
        nonaliasing and stream-ordered until consumed. The target keeps no tap state.
        """
        cuts = self._draft_tap_cuts()
        if not st["next"] <= stop <= self.units:
            raise ValueError("DSpark tap segment is outside the remaining forward")
        hidden_size = self.g.hidden
        rows = tap_rows.numel()
        if (tap_rows.ndim != 1 or tap_rows.dtype != torch.int64 or not rows or tap_rows.device != self.device
                or out.shape != (rows, len(DRAFT_TAP_LAYERS) * hidden_size) or out.dtype != torch.float16
                or out.device != self.device or not out.is_contiguous()):
            raise ValueError("DSpark taps require int64 row indices and a contiguous FP16 destination")
        tokens = st["step"].ids.numel()
        torch._assert_async(((tap_rows >= 0) & (tap_rows < tokens)).all(),
                            "DSpark tap row is outside the forward")
        self._advance_with_draft_taps(st, stop, tap_rows, out, cuts, marks)

    def _draft_tap_cuts(self):
        layers = self.w.layers
        stage = getattr(self.w, "stage", None)
        first = 0 if stage is None else stage.layer_ids.start
        local = tuple(layer - first for layer in DRAFT_TAP_LAYERS)
        if (stage is not None and not stage.owns_output) or any(
            not 0 <= i < len(layers) or layers[i].index != layer or layers[i].engram_wkv is not None
            for i, layer in zip(local, DRAFT_TAP_LAYERS, strict=True)
        ):
            raise ValueError("DSpark taps require the trained DeepSeek-V4.1 target layers on this owner")
        return tuple(2 * i for i in local)

    def _advance_with_draft_taps(self, st, stop, tap_rows, out, cuts, marks):
        rows = tap_rows.numel()
        hidden_size = self.g.hidden
        shard = st["shard"]
        for column, cut in enumerate(cuts):
            if st["next"] <= cut < stop:
                if st["next"] < cut:
                    self.layers(st, cut, marks)
                # The preceding layer expanded the HC residual in place. Neither this layer's collapse nor
                # the terminal HC collapse/head projection is part of the trained auxiliary output.
                hidden = st["hidden"]
                if shard is None:
                    selected = hidden.index_select(0, tap_rows)
                else:
                    # Gather only requested FP16 rows, then take the original owner without a sum/round.
                    local_rows = (tap_rows - shard.first).clamp(0, shard.rows - 1)
                    selected = hidden.index_select(0, local_rows)
                tap = selected.mean(1).mul_(2.0 ** -6).half()
                if shard is not None:
                    gathered = torch.empty((shard.world, rows, hidden_size), device=self.device, dtype=torch.float16)
                    self.c.world.all_gather(tap, gathered)
                    tap = gathered[tap_rows // shard.size, torch.arange(rows, device=self.device)]
                out[:, column * hidden_size:(column + 1) * hidden_size].copy_(tap)
        self.layers(st, stop, marks)

    def end(self, st: dict, logits_rows: torch.Tensor | None):
        if st["next"] != self.units:
            raise RuntimeError("a DeepSeek-V4.1 forward ended before its last layer")
        if logits_rows is None:
            return None
        result = st["result"] if st["shard"] is None else self.c.gather_rows(st["result"], st["shard"])
        rows = result.index_select(0, logits_rows)
        return self._linear(rows, self.w.head).float()
