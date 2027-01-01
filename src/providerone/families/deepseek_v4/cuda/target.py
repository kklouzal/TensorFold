"""DeepSeek-V4.1-Flash forward on one SM70 rank: the 1Cat-vLLM DS41 forward with the friend's multi-request
packed attention (overlay patches 85/87), on ProviderOne-owned KV pages, slots and collectives.

Order and arithmetic follow 1Cat-vLLM 4d57473d ``vllm/models/deepseek_v41/model.py`` (``_forward_fused``:
VLLM_V41_HC_FUSED=1, VLLM_V41_ROUTER_FUSED=1) with patch 87's ``attention_forward`` (packed FP4 KV rows on the
GPU, per-slot window rings, row-wise decode indexer, single-request prefill indexer). Kernels are the vendored
1Cat/overlay Triton kernels (``.kernels``), the 1Cat SM70 GGUF expert ops (``providerone.cuda.sm70.onecat_ds41``) and,
below the grouped-prefill threshold, the friend's expert-major decode experts (``ds41_decode_moe``, patch 240 EM3).

ProviderOne changes, recorded: TP8 attention/dense (8 query heads, 1 output group, 4 indexer heads per rank)
and routed experts in ETP4 x EP2, ETP2 x EP4 or ETP1 x EP8. A layer's routed and shared partials form one 8-rank sum.
Every cross-rank sum is accumulated in FP32
and rounded once (upstream sums FP16 partials of 4 ranks); the decode indexer's per-rank head sums stay FP32.
Q8_0 / Q5_K dense projections stay quantized as 1Cat dmv13 planes (``providerone.cuda.sm70.ds41_dense``: dmv13 /
patch 112 for <= 32 rows, bounded restore + cuBLAS above); the embedding is vocabulary-sharded (one FP16 sum). The Engram rows come from mapped host memory (``engram.py``).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch

from .collectives import EXPERT_SCALE, Collectives, PendingSum
from .engram import shared_bytes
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
# 2: a RotorQuant window ring's rows hold 8-bit codes, 528 bytes instead of 272.
KV_FORMAT = 2
# FP16 rings: fewest step tokens for the fused sparse attention (ds41_sparse_attention), from single-GPU timings at
# 180 W (attn-1 eager, attn-2 inside CUDA graphs): compressed layers keep patch 87's gather + bmm for graph-replayed
# decode buckets (<= 32 rows: 19-140 us vs the fused 43-147 us) and take the fused kernel above (eager 8192-row chunks
# 36 ms -> 8 ms; 48 graph rows 224 -> 199 us); window-only layers take it from 2 rows. RotorQuant rows always take it.
FUSED_MIN_COMPRESSED = 33
FUSED_MIN_WINDOW = 2
# RotorQuant rings: most step tokens whose attention spreads each token over several blocks and turns the output back in
# the same launch (``ds41_sparse_attention.attend``'s ``split`` and ``turn``), decode rows included; with more, one block
# a token and then a launch that turns the output back. The split form turns FP32 sums, not their FP16 rounding, so some
# FP8 values of the output differ by a step. One V100, 2027-01-01, a whole attention call, us, one block / split: 80 rows
# 419 / 402 (window only) and 488 / 460, 112 rows 551 / 542 and 624 / 615, 127 rows 555 / 552 and 627 / 632.
SPLIT_MAX = 112
# Ratio-2 compressor (kv + gate, BF16 [512, 5120] each) row bands of Target._fp32_linear: the row grid up to
# FP32_GRID_ROWS, ds41_gate's projection up to FP32_TREE_ROWS, ds41_gate.rows up to its ROWS_MAX, cuBLAS above.
# One V100, 185 W, CUDA graphs of the three layers' calls, median us per layer call (both projections), 4 mirrored
# rounds (tests/cuda/deepseek_v41/ds41_minor_vram_bench.py, 2026-12-05), row grid / projection / rows: M1 19.8 /
# 26.2 / 57.3; M2 22.4 / 25.8 / 53.1; M4 32.3 / 28.3 / 52.8; M8 60.8 / 35.5 / 52.8; M12 - / 46.1 / 49.9; M16 - /
# 51.0 / 50.2 (a tie within the rounds' +-3 us; the tree is the more accurate); M24 - / 70.5 / 53.4.
FP32_GRID_ROWS, FP32_TREE_ROWS = 2, 16
# Fewest step tokens for sequence-parallel HC (Shard): prompt chunks from here keep the FP32 HC residual, its
# transitions, the Engram gate and routing on 1/8 of the rows per rank; decode rows and graphs never take it. Every shard
# needs more than 64 rows, where the kernels for whole requests end (``Target.begin``'s native HC, ``_prompt_rows``): of
# 577 rows the last rank has 66.
SP_MIN = 576
# Rows from which a cold prompt (one chunk from position 0) leaves the FP8 window and E2M1 compact operands of
# ``Target.begin``'s ``rotor_cold_legacy`` for the stored RotorQuant ones, sharded or not.
COLD_MAX = 1024
# Fewest rows whose decode MoE (EM3, no sequence shard) runs the shared expert on a forked stream: captured, a fork
# and join become parallel graph branches (the shared expert beside the router and routed experts). Target.moe on one
# V100 in 12-layer graphs (real rank-0 shared rows, synthetic IQ2_XXS ETP4 banks, identity cross-rank sum;
# ds41_shared_overlap_bench.py layer, 2026-12-05), us per layer inline -> forked: M1 81.5 -> 82.0, M2 91.2 -> 92.5,
# M3 115.9 -> 112.5, M4 135.2 -> 131.7, M8 217.0 -> 210.4, M16 357.0 -> 342.8, M24 501.7 -> 468.7,
# M32 598.2 -> 573.6, M64 992.8 -> 955.9, M96 1519.9 -> 1487.2.
SHARED_FORK_MIN = 3
# Fewest rows that route with ds41_route's one launch instead of the gate projection and the router epilogue. One V100,
# 200 W, CUDA graphs, 2026-12-22, us, separate / one launch: M1 12.0 / 14.2, M2 12.7 / 14.3, M4 16.4 / 14.7, M8 24.2 /
# 15.6, M16 23.4 / 17.8, M32 34.9 / 23.7, M64 58.4 / 38.5.
ROUTE_MIN = 3
DRAFT_TAP_LAYERS = (37, 38, 39)
# Prompt rows of the decoder layers. DeepSeek-V4.1's layers from DECODER_FIRST on add nothing to the compressed KV after
# that layer's own (written from every row's input), so a prompt row passes them only for what is read at the next position
# the slot's state must serve: the last row's logits, the drafter's taps (the last 128 rows before layers 37-39) and each
# layer's window ring. A row reads the 127 rows before it in every layer, so the last layer needs the last 128 rows, and
# each layer before it 127 more, 2,541 in layer 20. The last layer runs 128 rows, each one before it HALO_STEP more, none more
# than HALO_MOST (``prompt_rows``). With less than 127 and 2,541 the first rows that a layer runs read incomplete windows: what
# the rows before them had from layer 20 on is missing. The last row could read it only through the windows of several layers;
# it still reads every row's compressed KV, which layer 20 stores. DeepSeek runs the last 128 rows in all these layers ("Decoder
# SWA Bounded Replay", DeepSeek-V4.1 report, 2.2): measured here, 0.18% more perplexity over the first 512 tokens after a prompt.
# Rows are dropped where a layer selects its own keys (DECODER_TRIMS), so that no selection of the dropped rows is left over, and
# only TRIM_MIN or more at a time. The last of these layers must run 191 rows at least: a chunk of up to 64 rows runs whole and
# reads whole windows, 127 rows of the chunk before it.
DECODER_FIRST = 20
DECODER_TRIMS = (20, 24, 28, 32, 36)
TRIM_MIN = 128
HALO_STEP, HALO_MOST = 127, 640


@dataclass(frozen=True)
class Shard:
    """Megatron-style sequence parallelism of one forward's rows: rank r owns rows [first, first + rows) with
    ``first`` = r * size, size = ceil(tokens / 8) (the last ranks' shards may be shorter; every rank has >= 1 row
    above 56 tokens). Cross-rank sums of row partials are FP16 reduce-scatters (``Collectives.scatter_sum``,
    ``sum_experts``), followed by all-gathers of the normalized expert inputs and of the attention inputs' row
    projections (``Target._prompt_rows``; the attention input itself stays on its rank)."""

    tokens: int
    size: int
    first: int
    rows: int

    @classmethod
    def of(cls, tokens: int, rank: int, world: int):
        size = -(-tokens // world)
        first = rank * size
        return cls(tokens, size, first, max(0, min(tokens, first + size) - first))

    def take(self, x):
        return x[self.first:self.first + self.rows]

    def send(self, dims, device):
        """[world * size, dims] FP16 reduce-scatter send buffer: rows past ``tokens`` zero, the first ``tokens`` rows
        the caller's to write."""
        out = torch.empty(self.size * 8, dims, dtype=torch.float16, device=device)
        out[self.tokens:].zero_()
        return out


# --------------------------------------------------------------------------------------------- batch view
@dataclass
class Step:
    """One forward's batch: requests in row order, each a contiguous run of tokens (patch 85's MuStep)."""

    ids: torch.Tensor            # [T] int64
    positions: torch.Tensor      # [T] int64
    valid: torch.Tensor          # [T] bool
    token_req: torch.Tensor      # [T] int32 request row of each token (-1: no request; the engine's builders give
                                 # every row one: padding rows are scratch-slot rows, graphs.py / dspark_graph)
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
    window_from: int = 0         # the first position whose window row the decoder layers may read (``prompt_rows``)
    gap: bool = False            # the chunk before left rows out of the decoder layers: their rings lack those rows
    kv_stored: bool = False      # a trimmed chunk: ``Target._trim`` stored its compressed KV


def prompt_rows(tokens: int, after: int | None, layers: int) -> list[int]:
    """The last rows of a prompt chunk of ``tokens`` rows that each layer runs, when the next position whose state is needed
    lies ``after`` rows past the chunk's end (``DECODER_FIRST``'s comment; None: every row). 0: none, except that layer
    ``DECODER_FIRST`` first stores every row's compressed KV."""
    rows, out = tokens, []
    for i in range(layers):
        if after is not None and i in DECODER_TRIMS:
            left = max(0, _needed(i, layers) - after)
            left = left and max(left, TRIM_MIN)         # (the kernels for up to 64 rows take whole requests)
            if not left or rows - left >= TRIM_MIN:
                rows = min(rows, left)
        out.append(rows)
    return out


def unit_rows(tokens: int, after: int | None, units: int) -> list[int]:
    """The rows of each unit (``Target.units``) of such a chunk: ``prompt_rows`` for a layer's attention and experts, every
    row where the attention unit of layer ``DECODER_FIRST`` stores their compressed KV."""
    rows = [r for r in prompt_rows(tokens, after, units // 2) for _ in range(2)]
    if len(rows) > 2 * DECODER_FIRST:
        rows[2 * DECODER_FIRST] = tokens
    return rows


def _needed(layer: int, layers: int) -> int:
    """The last rows before a position whose state must serve that ``layer`` runs (``HALO_STEP``, ``HALO_MOST``)."""
    return min(128 + HALO_STEP * (layers - 1 - layer), HALO_MOST)


def window_from(layer: int, end: int, rows: int, after: int, layers: int) -> int:
    """The first position whose window row a chunk's last ``rows`` rows (up to position ``end``) may read from decoder layer
    ``layer`` on, where this chunk or the one before left rows out: the first one needed, or the first of these rows if that
    comes earlier. The ring's rows below it were left out (0: none is within these rows' windows)."""
    first = min(end + after - _needed(layer, layers), end - rows)
    return max(0, first) if first > end - rows - 127 else 0


def window_ring_bytes(rotorquant: bool) -> int:
    from .kernels.kv_pack import C_DIM, WINDOW_ROW
    from .kernels.mu_packed import RING

    return RING * (WINDOW_ROW if rotorquant else C_DIM * 2)


class Pool:
    """Packed latent/index pages and one FP16 or RotorQuant window ring per layer and slot."""

    def __init__(self, geometry: Geometry, pages: int, slots: int, device, *, layout):
        from .kernels.kv_pack import C_DIM, WINDOW_ROW
        from .kernels.mu_packed import RING
        self.layout = layout
        self.pages = pages
        self.cache = torch.zeros(pages, self.layout.page_bytes, dtype=torch.uint8, device=device)
        width, dtype = (WINDOW_ROW, torch.uint8) if layout.rotorquant else (C_DIM, torch.float16)
        self.rings = [torch.zeros(slots, RING, width, dtype=dtype, device=device)
                      for _ in range(geometry.layers)]
        self.free = list(range(pages - 1, -1, -1))    # a stack: every rank frees and takes the same pages in turn
        self.owned: dict[int, list[int]] = {}

    def token_bytes(self) -> int:
        return self.layout.bytes_per_token

    def attach(self, slot: int, tokens: int) -> list[int]:
        need = -(-tokens // BLOCK)
        have = self.owned.setdefault(slot, [])
        if need > len(have) + len(self.free):
            raise MemoryError(f"KV pool exhausted: {need - len(have)} more pages needed, {len(self.free)} free")
        if need > len(have):
            first = len(self.free) - (need - len(have))
            have += reversed(self.free[first:])
            del self.free[first:]
        return have

    def detach(self, slot: int) -> None:
        self.free += reversed(self.owned.pop(slot, []))

    def reset_ring(self, slot: int) -> None:
        torch._foreach_zero_([ring[slot] for ring in self.rings])     # one launch


ENGRAM_WIDTH = 24 * 256             # FP16 values of a row's Engram lookups
# Fewest rows whose Engram lookups the ranks share (``HostEngram.lookup``) where the forward waits for them, the fewest measured.
# us a table on 8x V100-SXM2 of every rank reading all rows / its eighth with the exchange and the decode, 2026-12-30: in graphs
# 6 rows 34 / 26, 16 79 / 31, 32 150 / 43, 64 291 / 65; eager 384 1,716 / 324, 2,048 8,662 / 1,261, 8,192 34,575 / 4,809.
ENGRAM_SHARE_MIN = 6
# Where a captured decode or verify forward makes each Engram table's projected rows ahead of the layer that adds them
# (``Target._engram_ahead``): (the layer beside whose attention shared_stream reads the table's rows, the layer beside whose
# attention it projects them). The side launches lie beside the scores, the values and the two output projections, whose CTAs
# do not wait for each other (``ds41_meeting.cuh``: beside the other launches they could hold up a whole meeting).
ENGRAM_AHEAD = ((0, 0), (8, 9))
# For which rows: up to the first number, which every rank reads itself, and from the second on, which the ranks share on the
# forward's stream just before the projection (an exchange stays on that stream). A round of verify frames in one server by
# turns, 2026-12-31, ahead against not: 3 rows -.53 %, 5 -.42, 6 -.12; 8 +.1 to +.2, 12 +.1, 16 +.4; 24 -.1 to -.2, 32 -.2 to -.4.
# Every GPU had the whole residual then; not yet measured with a shared one (``begin``).
ENGRAM_AHEAD_ROWS = (6, 24)


def scratch_bytes(max_tokens: int) -> int:
    """Bytes of the ``scratch`` a Target of ``max_tokens`` rows a step takes."""
    from providerone.cuda.sm70.ds41_dense import RESTORE_BYTES

    return RESTORE_BYTES + max_tokens * ENGRAM_WIDTH * 2


def hc_mix(ly, branch):
    """The operands of the mixes of a layer's ``branch`` ("attn", "ffn"), as the HC transition before it takes them."""
    return ly.hc[f"{branch}_fn"], ly.hc[f"{branch}_scale"], ly.hc[f"{branch}_base"]


# ------------------------------------------------------------------------------------------------ the model
class Target:
    def __init__(self, w: Weights, comm: Collectives, *, slots: int, pages: int, max_tokens: int, context: int,
                 engram, device, scratch, rope, layout, bias_vl=None, fp32_sp=False):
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
        # The HC stream's first pre-mix row (1, 0, ..., 0), repeated per token by one copy kernel: a zero fill is a
        # memset node in decode graphs, and V100 serving traces (2026-12-03, 8x ETP4) idle 20-120 us around it.
        self.hc_pre0 = torch.eye(1, self.g.hc, dtype=torch.float32, device=device)
        # The meeting counter (ds41_meeting.cuh) of the HC transition and router launches, all on the forward's stream.
        self.meeting = torch.zeros(1, dtype=torch.int64, device=device)
        self.native_hc = w.layers[0].engram_wkv is None
        # The weights of an Engram layer's keys in the gates of a residual that the GPUs of a half share (``begin``).
        self.engram_weights = {}
        if self.native_hc:
            comm.share_residuals(device)
            self.engram_weights = {ly.index: ly.engram_q * ly.engram_k for ly in w.layers if ly.engram_wkv is not None}
        # layer index -> its decode rows' attention up to the scores' operands, in one launch, whose projections the linked
        # GPUs share
        self.decode_query = {}
        if layout.rotorquant:
            from providerone.cuda.sm70.ds41_query import QueryRows, Shares
            shares = Shares(device, comm.world)
            self.decode_query = {
                ly.index: QueryRows(ly.qa_kv, ly.wq_b, ly.q_norm, ly.kv_norm, self.g.eps,
                                    (ly.idx_wq_b, ly.idx_proj) if ly.has_indexer else None, shares) for ly in w.layers}
        from providerone.cuda.sm70 import ds41_index_select
        self.selection = ds41_index_select.Selection(device)       # the decode indexer's top k
        self.pool = Pool(self.g, pages, slots, device, layout=layout)
        self.rotor_cache = None
        if layout.rotorquant:
            from .rotor_cache import RotorCache

            self.rotor_cache = RotorCache(device)
        self.engram = engram
        self.window_rope = quant_rope.rope_table(rope=rope, device=device)
        self.compressed_rope = quant_rope.rope_table(compressed=True, rope=rope, device=device)
        g = self.g
        self.hash_state = mu_state.MuEngramHashState(
            w.engram_token_map, w.engram_primes, w.engram_offsets, w.engram_multipliers, slots=slots - 1,
            pad_token_id=g.engram_pad, max_tokens=max_tokens, max_context=max(16384, context), trap=True)
        self.c2 = {}
        for layer in w.layers:
            if layer.owns_kv and layer.ratio == 2:
                self.c2[layer.index] = mu_state.MuC2State(layer.comp_norm, slots=slots - 1, trap=True)
        # layer index -> the compressor of its decode rows, from the attention's input rows to the pages in one launch
        self.compressors = {}
        if layout.rotorquant:
            from providerone.cuda.sm70 import ds41_compress
            for ly in w.layers:
                if ly.owns_kv and ds41_compress.admits(ly.ratio, ly.comp_wkv, ly.comp_shifts):
                    pooled = (dict(scores=ly.comp_wgate, shifts=ly.comp_shifts, state=self.c2[ly.index])
                              if ly.ratio == 2 else {})
                    self.compressors[ly.index] = ds41_compress.CompressRows(
                        ly.comp_wkv, ly.comp_norm, ly.idx_wk, ly.idx_k_norm, self.g.eps, ly.wq_b.scratch, **pooled)
        self.local = w.local_experts
        from providerone.cuda.sm70 import ds41_decode_moe
        # Routed experts below the grouped-prefill threshold.
        self.decode_moe = (ds41_decode_moe.Workspace(device) if w.expert_tensor_parallel_size == ETP
                           else ds41_decode_moe.Workspace(device, intermediate=g.moe_inter // w.expert_tensor_parallel_size))
        if w.compact_expert_down:       # decode rows whose cross-rank sum adds up the routes' rows itself
            from providerone.cuda.sm70 import ds41_experts

            self.route_experts = ds41_experts.Workspace(self.decode_moe)
        # The decode MoE's shared-expert branch (``moe``), which also joins the Engram rows made beside an attention
        # (``_engram_ahead``), and a verify frame's context rows beside the head (``dspark_graph.SpecShape._verify``), joined
        # before the next frame's fork; created here, outside any graph capture.
        self.shared_stream = torch.cuda.Stream(device)
        from providerone.cuda.sm70 import ds41_dense, ds41_lattice_moe
        # Layer index -> its Engram projection for that stream, over the same weights but with a Scratch of its own: the
        # attention beside it uses theirs.
        side_scratch = ds41_dense.Scratch(device, 0)
        self.engram_projections = {ly.index: ds41_dense.Group(ly.engram_wkv.members, side_scratch)
                                   for ly in w.layers if ly.engram_wkv is not None}
        self.lattice = ds41_lattice_moe.Tables()      # of the prompt's routed experts (>= MIN_TOKENS rows)
        # ``scratch`` (``scratch_bytes``, the caller's: allocated before the KV pool is sized) holds nothing between uses, all
        # in the forward's stream order; expert movement borrows all of it while no forward runs. Its head is the dmv13 GEMM
        # band's FP16 restore chunk (ds41_dense's contract). After it lie a prompt step's Engram rows, written by the lookup and
        # read by the next projection only (which restores its weights into the chunk). Steps of fewer than MIN_TOKENS rows
        # (decode, verify and draft graphs, short prompt tails) keep their own rows buffer.
        self.scratch = scratch
        w.dense_scratch.borrow_restore(scratch)
        self.engram_rows = torch.empty(min(max_tokens, ds41_lattice_moe.MIN_TOKENS - 1), ENGRAM_WIDTH,
                                       dtype=torch.float16, device=device)
        end = scratch_bytes(max_tokens)
        if scratch.numel() < end or shared_bytes(max_tokens, WORLD) > ds41_dense.RESTORE_BYTES:
            raise ValueError(f"a scratch of {scratch.numel()} B cannot hold the restore chunk and {max_tokens} Engram rows "
                             f"({end} B), or the chunk not their raw bytes")
        self.engram_prompt_rows = scratch[ds41_dense.RESTORE_BYTES:end].view(torch.float16).view(max_tokens, ENGRAM_WIDTH)
        self.bias_vl = bias_vl             # [layers, experts] FP32: image rows' router bias (--vision), else None
        self.expert_usage = None          # rank 0's optional global-route counts, set before graph capture
        # Engram lookup telemetry for the deferred hot-row VRAM cache candidate (off unless the variable names a
        # file; rank 0 only, since every rank looks up the same rows): appends each forward's valid hashed row ids
        # (int64 [tokens, 2 tables, 24 heads], table-local) for offline hit-rate / churn analysis.
        import os
        trace = os.environ.get("PROVIDERONE_DS41_ENGRAM_TRACE") if w.rank == 0 else None
        self.engram_trace = open(trace, "ab") if trace else None

    # ---- slot lifecycle (every rank, same order)
    def reset_slot(self, slot: int) -> None:
        self.pool.reset_ring(slot)
        self.hash_state.reset_slot(slot)
        for state in self.c2.values():
            state.reset_slot(slot)

    # ---- small pieces
    def _norm(self, x, weight):
        from .kernels.norm import rms_norm
        return rms_norm(x, weight, self.g.eps)

    @staticmethod
    def _linear(x, weight, out=None):
        """FP16 x @ weight^T: new rows, or ``out`` (more than ``ROWS_BAND`` rows)."""
        from providerone.cuda.sm70.ds41_dense import Group
        if isinstance(weight, Group):
            return (weight(x) if out is None else weight.gemm(x, [out]))[0]
        return torch.matmul(x, weight.t(), out=out)

    @staticmethod
    def _fp32_linear(x, *weights, shifts=(), tokens=None):
        """FP32 [rows, n_i] = x @ w_i.T for FP16 rows and FP32 coefficients (``Loader.fp32_coefficients``: BF16
        when exact). BF16 coefficients and up to ``ds41_gate.ROWS_MAX`` rows: the row grid (<= FP32_GRID_ROWS),
        ds41_gate's projection (the row grid's bits, <= FP32_TREE_ROWS) or one ``ds41_gate.rows`` launch for both
        weights; each a row's value independent of the row count within its band. More rows with every weight's
        ``shifts`` entry (ds41_gate.fp16_shift): one ``ds41_gate.tensor_rows`` launch (tensor cores, FP64 chunk
        sums; each row independent of the row count). Otherwise cuBLAS over the widened operands (the former
        FP32-coefficient path's bits). ``tokens``: the row count that selects the band (default x's); a sequence
        shard passes its forward's, so its rows take the path, and with tensor_rows the bits, of the whole."""
        from providerone.cuda.sm70 import ds41_gate
        m = x.shape[0] if tokens is None else tokens
        if m <= ds41_gate.ROWS_MAX and ds41_gate.rows_admit(x, weights):
            if m <= FP32_GRID_ROWS:
                from .kernels.mhc import fp32_projection
                return [fp32_projection(x, w) for w in weights]
            if m <= FP32_TREE_ROWS and x.shape[1] % 1024 == 0:
                return [ds41_gate.projection(x, w) for w in weights]
            return ds41_gate.rows(x, weights)
        if ds41_gate.tensor_admit(x, weights, shifts):
            return ds41_gate.tensor_rows(x, weights, shifts)
        xf = x.float()
        return [torch.matmul(xf, w.float().t()) for w in weights]

    def embed(self, ids):
        """Vocabulary-shard lookup: this rank decodes the rows of the ids it owns (others +0), one exact FP16 sum
        over the 8 ranks (exactly one rank contributes each row)."""
        return self.c.exact_sum_half(self.embed_terms(ids, torch.float16))

    def embed_terms(self, ids, dtype=torch.float32):
        """This rank's rows of that lookup, FP16 or with the same values FP32: the operand of a sum over the ranks."""
        from providerone.cuda.sm70 import ds41_dense as dense

        rows = torch.empty(ids.shape[0], self.g.hidden, dtype=dtype, device=ids.device)
        return dense.q5k_rows(self.w.embed, ids, self.w.embed_first, rows)

    # ---- attention (patch 87 attention_forward)
    def attention(self, ly, x, step: Step, table, shared, shard=None):
        """Attention sublayer of FP16 input rows ``x`` [T, hidden]; with ``shard``, ``x`` holds only this rank's
        rows and their row-wise projections are gathered (``_prompt_rows``)."""
        from .kernels import quant_rope as qr_ops
        from .kernels import mu_packed as pk
        from .kernels import index_shard
        from .kernels.rope_qdq import rope_qdq
        positions = step.positions
        # Decode rows of RotorQuant pages: from the input rows to the query in the basis and the packed window row in one
        # launch.
        fused = (self.decode_query.get(ly.index) if shard is None and x.shape[0] <= 64
                 and shared.get("rotor_cold_legacy") is None else None)
        if shard is None:
            tokens = x.shape[0]
            qr = normalized_window = head = compressed = index_query = None
            if fused is None:
                q_low, kv_low = ly.qa_kv(x)
                qr = self._norm(q_low, ly.q_norm)
        else:
            tokens, index_query = shard.tokens, None
            qr, normalized_window, head, compressed = self._prompt_rows(ly, x, shard, not step.kv_stored)
            x = None        # every later use of the input rows reads the gathered projections
        query = self._linear(qr, ly.wq_b).view(tokens, -1, 512) if fused is None else None
        pool = self.pool
        ring = pool.rings[ly.index]
        rotor = self.rotor_cache
        cold = shared.get("rotor_cold_legacy")
        # H64 (not cold): the query's RoPE + basis and the output's basis + RoPE + QDQ run as one launch each
        # (RotorCache.rope_rotate / unrotate_rope_qdq: the separate kernels' bits).
        fused_rotor = rotor is not None and cold is None
        # The split attention reads whole windows: a prompt tail's may start after rows that were left out.
        turned = fused_rotor and not step.window_from and tokens <= SPLIT_MAX
        rope_cs = None
        if fused is not None:
            # Decode rows: every layer turns them by the same cosines and sines, of its own table (``ds41_query.rope_rows``).
            from providerone.cuda.sm70 import ds41_query

            if "rope_rows" not in shared:
                shared["rope_rows"] = ds41_query.rope_rows(positions, (self.window_rope, self.compressed_rope))
            rope_cs = shared["rope_rows"][int(table is self.compressed_rope)]
        elif fused_rotor:
            # Prompt rows, at least ``rotor_rope.PROMPT_ROWS``: the split attention and the native chains of every layer
            # with this table take one rope_cs (positions are fixed for the forward), kept in ``shared`` with the table
            # it was computed from, like the compressed-live rows.
            from .kernels import rotor_rope

            entry = shared.get(("rope_cs", id(table)))
            if entry is None or entry[0] is not table:
                entry = shared[("rope_cs", id(table))] = (table, rotor_rope.rope_cs(positions, table))
            rope_cs = entry[1]
        if not fused_rotor:
            query = qr_ops.apply_rope(query, positions, table)
        valid = step.valid
        # A one-row request reads the current value from window; the prior
        # RING-1 positions never alias the ring row being written here.
        ordinary_decode = step.single_token_slots and step.spec is None
        decode_ring = (ring, step.req_slot, step.valid) if rotor is None and ordinary_decode else None
        stored, kept = decode_ring is not None, None      # ``stored``: the window rows went into their rings already
        if step.spec is not None:       # this layer's window rows, which layers() stores after the last layer
            if "verify_windows" not in shared:
                shared["verify_windows"] = step.spec.windows(tokens)
            kept = shared["verify_windows"][ly.index]
        if fused is not None:
            valid = shared["rotor_valid"]
            # An ordinary graph's frame reads the current value from ``window`` too, so its rings take it here.
            stored = ordinary_decode and step.pack_window_ring
            if ly.has_indexer:
                index_query = index_shard.query_buffer(tokens, ly.idx_proj.shape[0], x.device)
            query, window = fused(x, positions, rope_cs, valid, status=rotor.status, layer=ly.index, window=kept,
                                  ring=(ring, step.req_slot) if stored else None,
                                  index=index_query[0] if ly.has_indexer else None)
        elif rotor is not None:
            valid = shared["rotor_valid"]
            if fused_rotor:
                query = rotor.rope_rotate(query, positions, table, valid, ly.index, rope_cs)
            if normalized_window is None:
                normalized_window = self._norm(kv_low, ly.kv_norm)
            window = rotor.pack_window(qr_ops.apply_rope(normalized_window, positions, table), valid, ly.index, out=kept)
        elif decode_ring is not None and 1 <= tokens <= 64:
            window = rope_qdq(kv_low, positions, table, group=qr_ops.ATTENTION_FP8_GROUP, decode_ring=decode_ring,
                              decode_norm=(ly.kv_norm, self.g.eps))
        else:
            if normalized_window is None:
                normalized_window = self._norm(kv_low, ly.kv_norm)
            window = rope_qdq(normalized_window, positions, table,
                              group=qr_ops.ATTENTION_FP8_GROUP, decode_ring=decode_ring)
        extra = {}
        if ly.ratio:
            if ly.owns_kv and fused is not None and ly.index in self.compressors:
                self._store_compressed(ly, x, step, table, valid)
            elif ly.owns_kv and not step.kv_stored:
                self._store_kv(ly, x, step, table, shared, compressed)
            if ly.has_indexer:
                shared["topk"] = self._select(ly, x, qr, step, table, shared, head, index_query)
            if cold is None:
                extra = dict(cache=pool.cache, block_table=step.block_table, layout=pool.layout, layer=ly.source,
                             topk=shared["topk"])
            else:
                source, pages, scratch = cold["source"]
                if source != ly.source:
                    raise RuntimeError("DeepSeek cold prefill lost its compact source")
                extra = dict(cache=pages, block_table=cold["table"], layout=scratch, layer=source,
                             topk=shared["topk"])
        if "engram" in shared:
            self._engram_ahead(ly.index, *shared["engram"])
        if fused is not None:
            # Where the rows' keys lie: the same in every layer until the next one selects.
            placed = "places" in shared and not ly.has_indexer
            if "places" not in shared:
                shared["places"] = torch.empty(tokens, 640, dtype=torch.int32, device=query.device)
            extra["places"] = shared["places"], placed
        if cold is None:
            if turned:
                extra["turn"] = rope_cs, rotor.status, ly.index
            output = self._attend(query, step, ring, window, ly.sink, **extra)
        else:
            # This cold path uses an FP8 window and E2M1 compact attention operands.
            window_operand = rope_qdq(normalized_window, positions, table, group=qr_ops.ATTENTION_FP8_GROUP)
            torch._assert_async(torch.isfinite(query).all(), f"DeepSeek layer {ly.index}: nonfinite cold attention query")
            output = self._attend(query, step, cold["ring"], window_operand, ly.sink, **extra)
            torch._assert_async(torch.isfinite(output).all(), f"DeepSeek layer {ly.index}: nonfinite cold attention output")
        if kept is not None:
            if rotor is None:
                kept.copy_(window)
        elif not stored:
            pk.insert_ring(ring, window, positions, valid, step.token_req, step.qsl, step.req_slot)
        # TP8: the heads of each local output group are contiguous and 32-channel aligned.
        if turned:
            pass                        # in the attention's launch
        elif fused_rotor:
            output = rotor.unrotate_rope_qdq(output, positions, table, valid, ly.index, rope_cs)
        else:
            output = rope_qdq(output, positions, table, inverse=True, group=qr_ops.ATTENTION_FP8_GROUP)
        projected = self._linear(output.reshape(tokens, -1), ly.wo_a)
        from providerone.cuda.sm70.ds41_dense import ROWS_BAND, Group
        if tokens <= ROWS_BAND:
            if isinstance(ly.wo_b, Group):
                # dense_rows writes the FP16-rounded partial widened to FP32: the bits the sum's .float() made of the
                # FP16 partial, without that pass
                partial = torch.empty(tokens, ly.wo_b.widths[0], dtype=torch.float32, device=projected.device)
                ly.wo_b(projected, [partial])
            else:
                partial = self._linear(projected, ly.wo_b).float()
            return self._branch_sum(partial)
        # The GEMM band (prompt rows; SP_MIN > ROWS_BAND): cuBLAS writes the partial from its FP32 accumulator straight
        # into the cross-rank sum's send buffer, in the dtype that crosses the links.
        if shard is not None:
            send = shard.send(self.g.hidden, projected.device)
            ly.wo_b.gemm(projected, [send[:tokens]])
            return self.c.scatter_sum(send, shard)
        dtype = self.c.part_dtype(tokens, self.g.hidden)
        partial = torch.empty(tokens, self.g.hidden, dtype=dtype, device=projected.device)
        ly.wo_b.gemm(projected, [partial])
        return self.c.sum_parts(partial, torch.float16)

    def _prompt_rows(self, ly, x, shard: Shard, stores_kv=True):
        """Sequence-parallel prompt rows: every row-wise operation of the attention input runs on this rank's
        rows ``x`` [shard.rows, hidden], and the results, not the 5120-wide input, are gathered whole (exact
        copies; 1792 instead of 5120 FP16 per row in most layers): the q_a / kv projections after their RMS
        norms; in indexer layers the head weights of all 8 ranks' heads (each rank's [4, hidden] ``idx_proj``
        slice in its own product, then this rank's heads of every row are kept); in KV-source layers the
        compressor projection (ratio 1: the normalized latent; ratio 2: FP32 values and scores, the band the whole
        forward takes). Shard rows exceed every row-count band (rms_norm 64, head_weights 64; SP_MIN / 8 - 6 =
        66 rows at least), so each operation runs the full-row path's kernel; cuBLAS may pick another tiling
        for the smaller M (the only possible bit difference). Returns (normalized q_a, normalized kv, head
        weights or None, compressor projection or None), every tensor [shard.tokens, ...]."""
        def gather(rows):
            return self.c.gather_rows(rows, shard)

        q_low, kv_low = ly.qa_kv(x)
        qr, kv = gather(self._norm(q_low, ly.q_norm)), gather(self._norm(kv_low, ly.kv_norm))
        head = compressed = None
        if ly.has_indexer:
            from .kernels import index_shard
            heads = ly.idx_proj.shape[0]
            rows = torch.cat([index_shard.head_weights(x, ly.idx_proj_all[r * heads:(r + 1) * heads])
                              for r in range(WORLD)], dim=1)
            head = gather(rows).view(shard.tokens, WORLD, heads)[:, self.w.rank].contiguous()
        if ly.owns_kv and stores_kv:
            compressed = self._compressor_rows(ly, x, shard)
        return qr, kv, head, compressed

    def _compressor_rows(self, ly, x, shard: Shard):
        """``_compress``'s projection of this rank's rows ``x``, gathered whole."""
        if ly.ratio == 1:
            return self.c.gather_rows(self._norm(self._linear(x, ly.comp_wkv), ly.comp_norm), shard)
        values, scores = self._fp32_linear(x, ly.comp_wkv, ly.comp_wgate, shifts=ly.comp_shifts, tokens=shard.tokens)
        return self.c.gather_rows(values, shard), self.c.gather_rows(scores, shard)

    def _trim(self, st: dict, ly, hidden, inputs, mix, left: int):
        """A prompt chunk goes on at the decoder layer ``ly`` with the last ``left`` of its rows, after layer
        ``DECODER_FIRST`` stored the compressed KV of all of them. Returns the rest's (hidden, inputs, mix), Nones for no
        rows; ``st`` takes its step, shard and shared state."""
        step, shard, shared = st["step"], st["shard"], st["shared"]
        tokens = step.positions.shape[0]
        if ly.owns_kv:
            self._store_kv(ly, inputs, step, self.compressed_rope, shared,
                           None if shard is None else self._compressor_rows(ly, inputs, shard))
        st["hidden"] = st["mix"] = None
        if not left:
            return None, None, None
        cut = tokens - left
        after = Shard.of(left, self.w.rank, WORLD) if left >= SP_MIN else None
        first, count = (0, left) if after is None else (after.first, after.rows)

        def rest(rows):         # this rank's rows of those left
            if shard is None:
                return rows[cut:].clone()
            each = min(shard.size, left)            # the most of them that one rank holds
            own = rows[max(cut - shard.first, 0):]
            part = rows.new_zeros((each,) + tuple(rows.shape[1:]))
            part[:own.shape[0]].copy_(own)
            parts = self.c.gather_rank_major(part)
            held = [max(0, min(tokens, (r + 1) * shard.size) - max(cut, r * shard.size)) for r in range(WORLD)]
            return torch.cat([parts[r, :n] for r, n in enumerate(held) if n])[first:first + count].clone()

        residual = hidden.new_empty((count,) + tuple(hidden.shape[1:]))
        for copy in range(residual.shape[1]):       # one of the four 20 KiB copies of a row at a time over the links
            residual[:, copy].copy_(rest(hidden[:, copy]))
        kept = {k: v for k, v in shared.items() if not isinstance(k, tuple)}    # less what is computed from the positions
        for name in ("rotor_valid", "index_candidates"):
            if name in kept:
                kept[name] = kept[name][cut:]
        last = step.prefill[0][3]
        # [0, left], made on the device: a copy from the host would wait for everything launched before it
        qsl = torch.arange(0, 2 * left, left, dtype=step.qsl.dtype, device=step.qsl.device)
        st["skipped"] += cut
        st["shared"] = kept
        st["step"] = replace(step, ids=step.ids[cut:], positions=step.positions[cut:], valid=step.valid[cut:],
                             token_req=step.token_req[cut:], qsl=qsl, qsl_cpu=[0, left],
                             prefill=[(0, 0, left, last)], kv_stored=True, image_rows=None, features=None,
                             image=None if step.image is None else step.image[cut:])
        st["image"], st["shard"] = st["step"].image, after
        return residual, rest(inputs), tuple(rest(part) for part in mix)

    def _store_kv(self, ly, x, step, table, shared, compressed=None):
        """The compressed rows and index keys of input rows ``x`` (or their gathered projection ``compressed``)."""
        from .kernels import mu_packed as pk
        from .kernels import quant_rope as qr_ops

        pool, rotor, cold = self.pool, self.rotor_cache, shared.get("rotor_cold_legacy")
        positions, valid = step.positions, step.valid if self.rotor_cache is None else shared["rotor_valid"]
        latent = self._compress(ly, x, step, compressed)
        key = self._norm(self._linear(latent, ly.idx_wk), ly.idx_k_norm)
        # Index key and compressed latent rotate at the window's first position, max(p - (ratio - 1), 0).
        key = qr_ops.apply_rope(key, positions, table, shift=ly.ratio - 1)
        pk.insert_rows(pool.cache, key, positions, valid, step.token_req, step.block_table,
                       layout=pool.layout, layer=ly.index, compressed=False)
        compact = qr_ops.apply_rope(latent, positions, table, shift=ly.ratio - 1)
        if rotor is not None:
            # Rows that complete a compressed window: the same for every KV-owning layer of a ratio in this
            # forward (valid and positions are fixed for it), so computed once and kept in ``shared``.
            live = valid if ly.ratio == 1 else shared.get(("compressed_live", ly.ratio))
            if live is None:
                live = shared[("compressed_live", ly.ratio)] = valid & ((positions + 1) % ly.ratio == 0)
            if cold is not None:
                # Consumers read only the latest source. Keep its scratch pages across a layer pause.
                scratch = pk.PackedLayout({ly.index: ly.ratio}, pool.layout.block_size)
                pages = torch.empty(cold["table"].numel(), scratch.page_bytes, device=positions.device,
                                    dtype=torch.uint8)
                pk.insert_rows(pages, compact, positions, valid, step.token_req, cold["table"],
                               layout=scratch, layer=ly.index, compressed=True)
                cold["source"] = (ly.index, pages, scratch)
            compact = rotor.pack(compact, live, ly.index)
        pk.insert_rows(pool.cache, compact, positions, valid, step.token_req, step.block_table,
                       layout=pool.layout, layer=ly.index, compressed=True)

    def _compress(self, ly, x, step, projected=None):
        """Compressed latent rows of input rows ``x``; ``projected``: their row projection gathered by
        ``_prompt_rows`` instead (ratio 1: the normalized latent; ratio 2: the FP32 values and scores)."""
        if ly.ratio == 1:
            return self._norm(self._linear(x, ly.comp_wkv), ly.comp_norm) if projected is None else projected
        values, scores = (self._fp32_linear(x, ly.comp_wkv, ly.comp_wgate, shifts=ly.comp_shifts)
                          if projected is None else projected)
        state = self.c2[ly.index]
        latent, _ = state(values, scores, step.positions, step.token_req, step.qsl, step.req_slot,
                          commit_single=step.single_token_slots and step.spec is None)
        if step.spec is not None:
            step.spec.snapshot_c2(ly.index, values, scores, step)
        elif not step.single_token_slots:
            state.commit_all(values, scores, step.positions, step.qsl, step.req_slot, step.num_reqs, step.token_req)
        return latent

    def _store_compressed(self, ly, x, step, table, valid):
        """``_compress`` of up to 64 rows and what ``attention`` makes of the latent, in one launch (ds41_compress)."""
        more, projected = {}, None
        if ly.ratio == 2:
            single = step.single_token_slots and step.spec is None
            if step.spec is None and not single:
                projected = torch.empty((2, x.shape[0], 512), dtype=torch.float32, device=x.device)
            more = dict(requests=(step.qsl, step.req_slot), commit=single, projected=projected,
                        kept=None if step.spec is None else step.spec.kept_c2(ly.index))
        self.compressors[ly.index](x, step.positions, table, valid, step.token_req, self.pool.cache, step.block_table,
                                   layout=self.pool.layout, status=self.rotor_cache.status, layer=ly.index, **more)
        if projected is not None:
            self.c2[ly.index].commit_all(*projected, step.positions, step.qsl, step.req_slot, step.num_reqs, step.token_req)

    def _select(self, ly, x, qr, step, table, shared, head=None, index_query=None):
        """Top-512 compressed positions per token, with the checkpoint's decoder candidate pool. ``head``: this
        rank's head weights of every row gathered by ``_prompt_rows`` (prompt rows; ``x`` is then None).
        ``index_query``: the rows' ``index_shard.query_buffer``, which the query launch filled from ``x``."""
        from .kernels import index_shard
        from .kernels import mu_packed as pk
        from .kernels.rope_qdq import rope_qdq
        tokens = step.positions.shape[0]
        heads = ly.idx_proj.shape[0]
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
                    shared["index_candidates"] = torch.empty((tokens, blocks), dtype=torch.int32,
                                                             device=step.positions.device)
                candidates = shared["index_candidates"]
                if ly.index == self.g.index_sources[-1]:
                    del shared["index_candidates"]
                hierarchy = candidates, block, publish
        query = self._linear(qr, ly.idx_wq_b).view(tokens, -1, 128) if index_query is None else None
        if not step.prefill and step.decode_index is None and index_shard.eligible(heads, WORLD, width):
            # decode rows: every rank scores all 32 heads over its 1/8 of the key blocks (K4, index_shard). One row
            # also takes it: the head-sharded scores pad 4 heads to a 16-head tile over every key and all-reduce a
            # full-width FP32 row, 15.5 vs 14.1 ms per token at 4K and 19.8 vs 15.5 ms at 512K (2026-11-28).
            # The query and head weights are written straight into the all-gather operand.
            if index_query is None:
                index_query = index_shard.query_buffer(tokens, heads, query.device)
                rope_qdq(query, step.positions, table, fp4=True, group=32, out=index_query[1])
                index_shard.head_weights(x, ly.idx_proj, out=index_query[2])
            return index_shard.select_decode(index_query[0], step.positions, step.valid, step.token_req,
                                             self.pool.cache, step.block_table, layout=self.pool.layout,
                                             source=ly.source, ratio=ly.ratio, width=width, rank=self.w.rank,
                                             comm=self.c.world, selection=self.selection, hierarchy=hierarchy)
        if index_query is None:
            query = rope_qdq(query, step.positions, table, fp4=True, group=32)
            weights = index_shard.head_weights(x, ly.idx_proj) if head is None else head
        else:
            query, weights = index_query[1].contiguous(), index_query[2].contiguous()
        return pk.select_positions(query, weights, step.positions, step, self.pool.cache, step.block_table,
                                   layout=self.pool.layout, source=ly.source, ratio=ly.ratio,
                                   width=width, all_reduce=self._sum_half,
                                   score_dtype=torch.float32, row_split=(self.w.rank, 8, self.c.world.all_gather),
                                   hierarchy=hierarchy)

    def _sum_half(self, scores):
        """The indexer's TP sum: FP32 (decode) or FP16 (prefill tiles) per-rank scores, one FP16 rounding."""
        return self.c.sum(scores, torch.float16)

    def _attend(self, query, step, ring, window, sink, *, cache=None, block_table=None, layout=None, layer=None,
                topk=None, turn=None, places=None):
        """Sparse attention [T, 8, 512]: the fused kernel (patch 181 at TP8, ``ds41_sparse_attention``: keys
        streamed from the ring / pages, no gathered key buffer) from FUSED_MIN_* step tokens, else patch 87's
        gather + bmm passes (FP16 rings: compressed layers' decode rows); both read the same keys and FP16 probabilities.
        ``turn``, ``places``: the output rotated and quantized inside the fused kernel's split launch, and where the keys
        lie (its ``attend``)."""
        if turn is not None or query.shape[0] >= (FUSED_MIN_COMPRESSED if cache is not None else FUSED_MIN_WINDOW):
            from providerone.cuda.sm70 import ds41_sparse_attention as fused
            tokens = query.shape[0]
            # Reusing decoded rows pays off with compressed attention, and resumed chunks need more rows
            # to amortize the expansion across the old-window seam.
            decode_window = (cache is not None and fused.CURRENT_WINDOW_MIN <= tokens <= fused.CURRENT_WINDOW_MAX
                             and ring.dtype == torch.uint8 and step.image is None and step.num_reqs == 1
                             and len(step.prefill) == 1 and step.prefill[0][:3] == (0, 0, tokens)
                             and (step.prefill[0][3] == tokens - 1 or tokens >= 4096))
            return fused.attend(query.contiguous(), step.positions, step, step.req_slot, ring, window.contiguous(),
                                sink, cache=cache, block_table=block_table, layout=layout, source=layer, topk=topk,
                                decode_window=decode_window, split=turn is not None, turn=turn, places=places)
        from .kernels import mu_packed as pk
        return pk.attend(query, step.positions, step, step.req_slot, ring, window, sink, cache=cache,
                         block_table=block_table, layout=layout, source=layer, topk=topk)

    def _branch_sum(self, partial, *more):
        """The cross-rank sum of a branch's decode rows (``Collectives.pending``'s operands): a ``PendingSum``, which the HC
        transition that adds the branch makes in its own launch, where both can; else the summed rows."""
        if self.native_hc and (later := self.c.pending(partial, *more)) is not None:
            return later
        if not more:
            return self.c.sum_half(partial)     # FP32 on the NCCL path: hc_transition rounds it as it loads
        shared, *weights = more
        return self.c.sum_terms_pair(partial, *weights, shared) if weights else self.c.sum_half_pair(partial, shared)

    # ---- MoE
    def _route(self, ly, x, step, first, count, expert_to_local):
        """fp32_projection + route_local of a captured text step's rows in one launch (ds41_route)."""
        from providerone.cuda.sm70 import ds41_route

        g, counted, more = self.g, step is not None and step.expert_sample is not None, {}
        if counted:
            drafted = step.spec is not None
            more = dict(expert_counts=self.expert_usage.counts[:, ly.index], expert_sample=step.expert_sample,
                        req_slot=step.req_slot if step.single_token_slots or drafted else None,
                        token_req=step.token_req if drafted else None, scratch_slot=self.slots - 1)
        return ds41_route.route(x.contiguous(), ly.gate, ly.gate_shift, ly.gate_bias, g.top_k, g.routed_scale, first, count,
                                meeting=self.meeting, expert_to_local=expert_to_local, **more)

    def moe(self, ly, x, image=None, shard=None, x_rows=None, *, step=None):
        """Experts for ``x`` [T, H]; ``image``: bool [T] rows that route with the vision bias; with ``shard``,
        routing runs on this rank's rows ``x_rows`` (gathered after) and the result is this rank's FP16 shard rows."""
        from providerone.cuda.sm70 import ds41_lattice_moe as lattice_moe
        from providerone.cuda.sm70 import onecat_ds41 as native
        from providerone.cuda.sm70.ds41_dense import ROWS_BAND

        from .kernels.band import route_local
        from .kernels.mhc import fp32_projection
        g = self.g
        round_routed = step.round_w576_routed if step is not None else None
        fused_shared = round_routed is not None and ly.expert_groups_changed
        # Up to 64 rows whose cross-rank sum adds up the routes' rows itself: ds41_experts takes the routes to all experts
        # (``local`` keeps the global ids) and finds this group's.
        added = (not fused_shared and shard is None and self.w.compact_expert_down and x.shape[0] <= 64
                 and self.c.sums_terms(*x.shape))
        first, count, expert_to_local = ((0, g.experts, None) if added else
                                         (self.local.start, len(self.local), getattr(ly, "expert_to_local", None)))
        # Decode rows: the shared expert (independent of routing until the final add) runs on shared_stream, forked
        # here and joined before the cross-rank sum, so the kernels and the FP32 sum are the inline path's. Ownership
        # (one forward stream at a time, as the dense Scratch already requires): x was written on the current stream
        # before the fork and is released by the caller after the join; the branch's tensors are allocated on
        # shared_stream and, once freed, reused only by shared_stream work that a later fork orders after this
        # layer's cross-rank sum. Between fork and join the main stream launches no ds41_dense Group (router and
        # experts only), so the Groups' shared Scratch still has one user at a time.
        fork = (shard is None and not fused_shared
                and SHARED_FORK_MIN <= x.shape[0] < lattice_moe.MIN_TOKENS)
        if fork:
            main, side = torch.cuda.current_stream(), self.shared_stream
            side.wait_stream(main)
            with torch.cuda.stream(side):
                shared_out = self._linear(native.shared_swiglu(*ly.sh_gu(x)), ly.sh_down)
        routed = (self._route(ly, x, step, first, count, expert_to_local)
                  if image is None and shard is None and ROUTE_MIN <= x.shape[0] <= 64 and ly.gate_shift is not None else None)
        logits = fp32_projection(x if shard is None else x_rows, ly.gate, shift=ly.gate_shift) if routed is None else None
        mask = image if image is None or shard is None else shard.take(image)
        if routed is not None:
            local, weights = routed
        elif mask is None and shard is None:
            # The router epilogue maps global IDs to this group's local experts (``added``: to themselves).
            if step is not None and step.expert_sample is not None:
                # Padding rows sit at the scratch slot: one row per request in the decode graph and a depth-0 verify
                # frame (req_slot[row]); a lane's anchor and drafts in a drafted one (req_slot[token_req[row]]).
                # Eager steps have no padding rows and count every row.
                drafted = step.spec is not None
                local, weights = route_local(
                    logits, ly.gate_bias, g.top_k, g.routed_scale, first, count,
                    expert_to_local=expert_to_local, expert_counts=self.expert_usage.counts[:, ly.index],
                    expert_sample=step.expert_sample,
                    req_slot=step.req_slot if step.single_token_slots or drafted else None,
                    token_req=step.token_req if drafted else None, scratch_slot=self.slots - 1,
                )
            else:
                local, weights = route_local(logits, ly.gate_bias, g.top_k, g.routed_scale, first, count,
                                             expert_to_local=expert_to_local)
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
                local = ids - first
                mine = (local >= 0) & (local < count)
                local = torch.where(mine, local, torch.zeros_like(local)).contiguous()
                weights = torch.where(mine, probabilities.float(),
                                      torch.zeros_like(probabilities, dtype=torch.float32)).contiguous()
            else:
                from .kernels.band import place_routes

                local, weights = place_routes(ids, probabilities, expert_to_local)
        if fused_shared:
            if (shard is not None or image is not None or not step.single_token_slots or not step.pack_window_ring
                    or x.shape[0] >= lattice_moe.MIN_TOKENS):
                raise RuntimeError("experimental W576 combine requires a captured ordinary H64 text row batch")
            # Independent dense scratch lives on the same stream. Its fresh FP16 down rows outlive native combine.
            hidden = native.shared_swiglu(*ly.sh_gu(x))
            shared_out = self._linear(hidden, ly.sh_down)
            send = self.decode_moe.experts(x.contiguous(), local, weights, ly.exp_gate, ly.exp_up, ly.exp_down,
                                           ly.gate_up_type, ly.down_type, ly.down_left,
                                           shared=shared_out, round_routed=round_routed)
            return self._branch_sum(send)
        if x.shape[0] >= lattice_moe.MIN_TOKENS:   # grouped lattice GEMMs (no host sync)
            # The shared expert's rows lie in what will cross the links, and one launch adds each row's routes to them,
            # rounded once (fp32: the routes' sum is not rounded before).
            fp32 = (self.fp32_sp and ly.expert_groups_changed and shard is not None and image is None
                    and SP_MIN <= shard.tokens == x.shape[0] <= self.max_tokens)
            send = x.new_empty(x.shape) if shard is None else shard.send(x.shape[1], x.device)
            rows = send[:x.shape[0]]
            self._linear(native.shared_swiglu(*ly.sh_gu(x)), ly.sh_down, rows)
            lattice_moe.experts(x.contiguous(), local, weights, ly.exp_gate, ly.exp_up, ly.exp_down, ly.gate_up_type,
                                ly.down_type, ly.down_left, self.lattice, rows, scale=EXPERT_SCALE, fp32=fp32)
            return self.c.sum_experts(send, shard)
        elif added:
            terms, weights = self.route_experts.partials(x.contiguous(), local, weights, ly.exp_place, self.w.group,
                                                         *ly.exp_banks, ly.gate_up_type, ly.down_type, ly.down_left)
            if fork:
                main.wait_stream(side)
            else:
                shared_out = self._linear(native.shared_swiglu(*ly.sh_gu(x)), ly.sh_down)
            return self._branch_sum(terms, shared_out, weights)
        else:  # EM3 expert-major decode is graph-capturable.
            out = self.decode_moe.experts(x.contiguous(), local, weights, ly.exp_gate, ly.exp_up, ly.exp_down,
                                          ly.gate_up_type, ly.down_type, ly.down_left)
        if fork:
            main.wait_stream(side)
        else:
            shared_out = self._linear(native.shared_swiglu(*ly.sh_gu(x)), ly.sh_down)
        # Above the rows band only prompts: their partials cross NCCL in FP16, as attention's do.
        return (self.c.sum_parts_pair if x.shape[0] > ROWS_BAND else self._branch_sum)(out, shared_out)

    # ---- Engram
    def _engram_ahead(self, layer, hashes, parts):
        """What ``ENGRAM_AHEAD`` places beside the attention of ``layer``, launched on shared_stream just before the
        attention's scores; ``parts`` takes this rank's columns of a table's projected rows under the layer that adds them.

        Ownership: ``hashes`` are the forward's until it ends. shared_stream writes and reads ``engram_rows`` in its own
        order, table after table, and a shared lookup writes them before the fork of their projection. Each fork is joined by
        the same layer's ``moe`` (``begin`` admits only forwards whose every ``moe`` forks), so the later layer may read its
        part without a join of its own. The part's memory is shared_stream's, reused behind a fork after that layer."""
        side, tokens = self.shared_stream, hashes.shape[0]
        rows = self.engram_rows[:tokens]
        alone = tokens <= ENGRAM_AHEAD_ROWS[0]
        for channel, (user, project) in enumerate(self.engram_projections.items()):
            reads, projects = ENGRAM_AHEAD[channel]
            if layer == projects and not alone:
                self.engram.lookup(hashes, channel, rows, self.c.world)
            if layer == projects or layer == reads and alone:
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    if layer == reads and alone:
                        self.engram.lookup(hashes, channel, rows)
                    if layer == projects:
                        parts[user], = project(rows)

    def engram_rows_of(self, ly, hashes, shared):
        """FP16 [ranks, T, 3200]: the step's rows of an Engram layer's keys and value, 5 x 5,120 columns in the ranks' order.
        This rank's are the part that ``_engram_ahead`` left in ``shared``, in a forward for which ``begin`` asked it to; else
        they are looked up and projected here."""
        if "engram" in shared:
            part = shared["engram"][1].pop(ly.index)
        else:
            tokens = hashes.shape[0]        # every row of the step, with a shard too
            channel = self.g.engram_layers.index(ly.index)
            buffer = self.engram_rows if tokens <= self.engram_rows.shape[0] else self.engram_prompt_rows
            if tokens < ENGRAM_SHARE_MIN:
                rows = self.engram.lookup(hashes, channel, buffer[:tokens])
            else:       # a prompt's raw rows lie in the restore chunk, which the projection below overwrites
                rows = self.engram.lookup(hashes, channel, buffer[:tokens], self.c.world,
                                          None if buffer is self.engram_rows else self.scratch)
            part = self._linear(rows, ly.engram_wkv)
        return self.c.gather_rank_major(part)

    def engram_layer(self, ly, hidden, hashes, valid, shared, shard=None):
        from .kernels.engram import apply_engram_gate

        projected = torch.cat(list(self.engram_rows_of(ly, hashes, shared).unbind(0)), dim=-1)
        if shard is not None:       # every rank projects all rows (column-sharded weight); gates its own rows
            projected, valid = shard.take(projected), shard.take(valid)
        return apply_engram_gate(hidden, projected, ly.engram_q, ly.engram_k, valid, inplace=True)

    # ---- the whole forward (begin / layers / end: a prompt chunk may pause between layers while decode rounds run)
    def forward(self, step: Step, logits_rows: torch.Tensor | None):
        """Run every layer for ``step``; return this rank's vocabulary-shard logits [rows, vocab / 8] (FP32) of
        ``logits_rows`` (None: no logits)."""
        state = self.begin(step)
        self.layers(state, self.units)
        return self.end(state, logits_rows)

    def begin(self, step: Step, after: int | None = None) -> dict:
        """Hash and embed ``step``'s tokens; the returned state runs through ``layers`` then ``end``. A paused
        state holds only its own tensors: per-slot KV, rings, Engram history and C2 partials are written in layer
        order, so other forwards may run between its layers (they touch other slots). ``after``, for one
        request's prompt chunk of more than 64 rows: the rows between its end and the next position the slot's state must
        serve. The decoder layers then run only the rows that position needs (``prompt_rows``): the draft taps may ask for
        rows among the last 128 before it, and ``end`` for the row right before it. None: every row runs every layer."""
        g = self.g
        spec = step.spec
        if after is not None and (step.num_reqs != 1 or step.ids.shape[0] <= 64 or spec is not None or after < 0):
            raise ValueError("only one request's prompt chunk leaves rows out of the decoder layers")
        if spec is not None:
            spec.validate_step(self, step)
        tokens = step.ids.shape[0]
        # Image-span rows are dead Engram n-gram members (upstream: valid & ~image into the hash state, its commit
        # and the Engram gate); KV and attention keep every row.
        valid = step.valid if step.image is None else step.valid & ~step.image
        if spec is not None:
            # Graph padding can occupy a whole multirow request at the scratch slot.
            from .kernels.band import spec_valid

            valid = spec_valid(valid, step.token_req, step.req_slot, step.num_reqs, self.slots - 1)
            step = replace(step, valid=valid)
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
        shard = Shard.of(tokens, self.w.rank, 8) if tokens >= SP_MIN else None
        # The GPUs of a half share the residual of a captured step (a decode round, a verify frame), which runs every unit in
        # one go, where the communicator has the lines for its rows. A prompt chunk keeps whole ones: it may pause between two
        # units for such a step, whose transitions would overwrite the logits that the chunk's next one waits for.
        from . import ab    # experiment only
        residual = None
        if self.native_hc and step.image is None and (spec is not None or step.single_token_slots or ab.eager):
            residual = self.c.residual(tokens, g.hidden)
        mix = pre = hidden = None
        # experiment only: the form before made this sum in the first transition up to 6 rows
        embedded = (None if residual is not None else self.c.pending(self.embed_terms(step.ids)) if ab.whole() and tokens <= 6
                    else self.embed(step.ids))
        if step.image is not None:        # the tower's FP16 span rows replace the image token's embedding
            if self.bias_vl is None:
                raise RuntimeError("an image step on an engine without the vision router bias")
            embedded.index_copy_(0, step.image_rows, step.features)
        if shard is not None:       # this rank's rows of the HC residual
            embedded = shard.take(embedded)
        if residual is not None:
            first = self.w.layers[0]
            mix = residual.transition(self.c.pending(self.embed_terms(step.ids)), first.attn_norm, *hc_mix(first, "attn"))
        else:
            # FP16 cannot carry the HC residual range of valid special tokens: the stream stays FP32 (upstream)
            hidden = torch.empty((tokens if shard is None else shard.rows, g.hc, g.hidden), dtype=torch.float32,
                                 device=step.ids.device)
            if self.native_hc and hidden.shape[0] <= 64:
                from providerone.cuda.sm70 import ds41_hc

                first = self.w.layers[0]
                mix = ds41_hc.transition(hidden, embedded, None, first.attn_norm, self.meeting, *hc_mix(first, "attn"))
            else:
                hidden.copy_(embedded[:, None].expand(-1, g.hc, -1))   # one widening copy
                pre = (self.hc_pre0.repeat(hidden.shape[0], 1),)
        shared = {"topk": None}
        from providerone.cuda.sm70.ds41_dense import ROWS_BAND

        # ``_engram_ahead``: for the frames of the graphs (never a prompt's rows, whose forward may pause while another one
        # writes ``engram_rows``) whose every ``moe`` forks and joins shared_stream.
        if ((step.single_token_slots or spec is not None) and step.round_w576_routed is None
                and SHARED_FORK_MIN <= tokens <= ROWS_BAND
                and (tokens <= ENGRAM_AHEAD_ROWS[0] or tokens >= ENGRAM_AHEAD_ROWS[1])):
            shared["engram"] = hashes, {}
        if self.rotor_cache is not None:
            from .rotor_cache import live_rows

            shared["rotor_valid"] = live_rows(step, self.slots - 1) if spec is None else valid
            if (9 <= tokens < COLD_MAX and step.image is None and step.num_reqs == 1
                    and step.prefill == [(0, 0, tokens, tokens - 1)]):
                from .kernels.kv_pack import C_DIM
                from .kernels.mu_packed import RING

                block_size = self.pool.layout.block_size
                blocks = -(-tokens // block_size)
                shared["rotor_cold_legacy"] = {
                    "table": torch.arange(blocks, device=step.ids.device, dtype=torch.int32).view(1, blocks),
                    # Starts at position zero, so historical ring operands are always masked.
                    "ring": torch.empty((1, RING, C_DIM), device=step.ids.device, dtype=torch.float16),
                }
        # "mix": the first layer's input rows and mixes; of a shared residual the rows alone, its mixes stay with it
        return {"step": step, "hashes": hashes, "hidden": hidden, "residual": residual, "taps": None, "pre": pre,
                "shared": shared, "mix": mix, "half": None, "next": 0, "result": None, "valid": valid,
                "image": step.image, "shard": shard, "after": after, "skipped": 0,
                "rows": prompt_rows(tokens, after, len(self.w.layers))}

    @property
    def units(self) -> int:
        """Pause points of a forward: two units per layer (attention, then experts)."""
        return 2 * len(self.w.layers)

    def store_windows(self, step, shared: dict) -> None:
        """Store the window rows that a verify frame's attention layers kept: once, after the last layer."""
        if "verify_windows" in shared:
            step.spec.backup_insert_rings(step, shared.pop("verify_windows"),
                                          step.valid if self.rotor_cache is None else shared["rotor_valid"])

    def layers(self, st: dict, stop: int, marks: list | None = None) -> None:
        """Advance ``st`` through units [st["next"], stop): unit 2i is layer i's attention (with its Engram and
        HC transition), unit 2i+1 its experts (with the transition into layer i+1). A pause at either changes no
        kernel or row, so a paused prompt forward computes exactly what an unpaused one does. ``marks``: append
        (first unit, CUDA events at the start and after each unit) for the caller's per-unit cost estimate. A step whose
        residual the GPUs of a half share (``begin``) takes all its units at once, unmarked."""
        if st["residual"] is not None:
            return self._shared_layers(st, stop, marks)
        from .kernels.mhc import collapse_hc, expand_hc, hc_mixes
        from .kernels.mhc_fused import hc_transition
        w = self.w
        # A boundary's mixes: (pre, post, comb), or the logits ds41_hc's next transition solves them from.
        native_hc = self.native_hc and st["hidden"] is not None and st["hidden"].shape[0] <= 64
        if native_hc:
            from providerone.cuda.sm70 import ds41_hc

            transition = lambda hidden, y, mix, norm, *next_mix: ds41_hc.transition(hidden, y, mix, norm, self.meeting,
                                                                                   *next_mix)
        else:
            transition = lambda hidden, y, mix, norm, *next_mix: hc_transition(hidden, y, mix[1], mix[2], mix[0], norm,
                                                                               *next_mix)
        layers = w.layers
        step, hashes, shared, shard = st["step"], st["hashes"], st["shared"], st["shard"]
        for_moe = lambda step: step if step is not None and (
            step.round_w576_routed is not None or getattr(self, "expert_usage", None) is not None) else None
        moe_step = for_moe(step)
        # with a shard, HC state (hidden, pre, mixes) and the attention inputs hold this rank's rows (attention
        # gathers their projections, _prompt_rows); the expert inputs are gathered whole
        full = lambda rows: rows if shard is None else self.c.gather_rows(rows, shard)
        hidden, pre, state, half = st["hidden"], st["pre"], st["mix"], st["half"]
        events = None
        if marks is not None:
            events = [torch.cuda.Event(enable_timing=True)]
            events[0].record()
            marks.append((st["next"], events))
        for u in range(st["next"], stop):
            i, second = divmod(u, 2)
            ly = layers[i]
            if not st["rows"][i] and (second or i > DECODER_FIRST):     # no later position reads any row from here on
                hidden = pre = state = half = None
            elif not second:
                if ly.engram_wkv is not None:
                    hidden = self.engram_layer(ly, hidden, hashes, st["valid"], shared, shard)
                    state = None
                if state is None and native_hc:
                    inputs, attn_mix = transition(hidden, None, pre, ly.attn_norm, *hc_mix(ly, "attn"))
                elif state is None:
                    attn_mix = hc_mixes(hidden, *hc_mix(ly, "attn"))
                    inputs = collapse_hc(hidden, pre[0], ly.attn_norm)
                else:
                    inputs, attn_mix = state
                if st["after"] is not None and i in DECODER_TRIMS:
                    left, end = st["rows"][i], step.prefill[0][3] + 1
                    if left < step.positions.shape[0]:
                        hidden, inputs, attn_mix = self._trim(st, ly, hidden, inputs, attn_mix, left)
                        shared, shard = st["shared"], st["shard"]
                    # Without a row left out the rings hold every row before these, needed or not.
                    step = st["step"]
                    step = st["step"] = replace(step, window_from=window_from(i, end, left, st["after"], len(layers))
                                                if st["skipped"] or step.gap else 0)
                    moe_step = for_moe(step)
                if hidden is not None:
                    table = self.compressed_rope if ly.ratio else self.window_rope
                    y = self.attention(ly, inputs, step, table, shared, shard)
                    rows, ffn_mix = transition(hidden, y, attn_mix, ly.ffn_norm, *hc_mix(ly, "ffn"))
                    half = (full(rows), ffn_mix, rows)
            else:
                inputs, ffn_mix, rows = half
                half = None
                if moe_step is None:
                    y = self.moe(ly, inputs, st["image"], shard, rows)
                else:
                    y = self.moe(ly, inputs, st["image"], shard, rows, step=moe_step)
                pre = ffn_mix
                following = layers[i + 1] if i + 1 < len(layers) else None
                if following is not None and following.engram_wkv is None:
                    state = transition(hidden, y, ffn_mix, following.attn_norm, *hc_mix(following, "attn"))
                elif following is not None:
                    # expand_hc takes an FP32 x unrounded: round sum_half's FP32 total (the NCCL path) first
                    y = y.now() if isinstance(y, PendingSum) else y if y.dtype == torch.float16 else y.half()
                    _, post, comb = ds41_hc.mixes(ffn_mix) if native_hc else ffn_mix
                    hidden = expand_hc(y, hidden, post, comb, inplace=True)
                    state = None
                else:
                    st["result"], _ = transition(hidden, y, ffn_mix, w.norm)
            if u + 1 == self.units:
                self.store_windows(step, shared)
            if events is not None:
                events.append(torch.cuda.Event(enable_timing=True))
                events[-1].record()
        st.update(hidden=hidden, pre=pre, mix=state, half=half, next=max(st["next"], stop))

    def _shared_layers(self, st: dict, stop: int, marks) -> None:
        """``layers`` of a step whose residual the GPUs of a half share: its transitions are that residual's alone."""
        if stop != self.units or st["next"] or marks is not None:
            raise ValueError("a step whose residual the GPUs of a half share runs all its units at once, unmarked")
        layers, step, shared, residual = self.w.layers, st["step"], st["shared"], st["residual"]
        counted = step.round_w576_routed is not None or getattr(self, "expert_usage", None) is not None
        inputs = st["mix"]
        for i, ly in enumerate(layers):
            y = self.attention(ly, inputs, step, self.compressed_rope if ly.ratio else self.window_rope, shared)
            rows = residual.transition(y, ly.ffn_norm, *hc_mix(ly, "ffn"))
            y = self.moe(ly, rows, step=step if counted else None)
            if i + 1 == len(layers):
                st["result"] = residual.transition(y, self.w.norm)
                break
            following, engram, tap = layers[i + 1], None, None
            if following.engram_wkv is not None:
                engram = self.engram_rows_of(following, st["hashes"], shared), self.engram_weights[following.index], st["valid"]
            if st["taps"] is not None and i + 1 in DRAFT_TAP_LAYERS:
                tap = st["taps"][0][:, DRAFT_TAP_LAYERS.index(i + 1)]
            inputs = residual.transition(y, following.attn_norm, *hc_mix(following, "attn"), engram=engram, tap=tap)
        self.store_windows(step, shared)
        st.update(mix=None, next=stop)

    def layers_with_draft_taps(self, st: dict, stop: int, tap_rows: torch.Tensor, out: torch.Tensor,
                               marks: list | None = None) -> None:
        """Advance an opt-in forward and copy each crossed draft tap into caller-owned FP16 out.

        tap_rows names full-step rows in caller order and must agree across the tensor-parallel
        ranks. The output has shape [len(tap_rows), 3 * hidden],
        with consecutive columns for layers 37, 38, and 39. This call writes the slices whose attention
        units lie in [st["next"], stop). To fill every slice, use this method for every segment which
        crosses a tap and keep the same rows and output through the last one. Buffers must stay valid,
        nonaliasing and stream-ordered until consumed. The target keeps no tap state.

        A step whose residual the GPUs of a half share (``begin``) copies every row in order, as many as tap_rows
        names, and leaves each GPU its own columns: ``join_draft_taps`` then fills out, and ``end`` refuses a step without it.
        """
        from .kernels.band import draft_tap

        layers = self.w.layers
        if len(layers) <= DRAFT_TAP_LAYERS[-1] or any(
            layers[i].index != i or layers[i].engram_wkv is not None for i in DRAFT_TAP_LAYERS
        ):
            raise ValueError("DSpark taps require the full trained DeepSeek-V4.1 target layers")
        if not st["next"] <= stop <= self.units:
            raise ValueError("DSpark tap segment is outside the remaining forward")
        hidden_size = self.g.hidden
        rows = tap_rows.numel()
        if (tap_rows.ndim != 1 or tap_rows.dtype != torch.int64 or not rows or tap_rows.device != self.device
                or out.shape != (rows, len(DRAFT_TAP_LAYERS) * hidden_size) or out.dtype != torch.float16
                or out.device != self.device or not out.is_contiguous()):
            raise ValueError("DSpark taps require int64 row indices and a contiguous FP16 destination")
        if st["residual"] is not None:
            columns = st["residual"].columns
            if rows != len(columns):
                raise ValueError("a step whose residual the GPUs of a half share has the DSpark taps of all its rows")
            st["taps"] = columns.new_empty((rows, len(DRAFT_TAP_LAYERS), columns.shape[-1]), dtype=torch.float16), out
            return self.layers(st, stop, marks)
        for column, layer in enumerate(DRAFT_TAP_LAYERS):
            cut = 2 * layer
            if st["next"] <= cut < stop:
                if st["next"] < cut:
                    self.layers(st, cut, marks)
                # The preceding layer expanded the HC residual in place. Neither this layer's collapse nor
                # the terminal HC collapse/head projection is part of the trained auxiliary output.
                hidden, shard = st["hidden"], st["shard"]
                at = tap_rows - st["skipped"]
                if shard is not None:       # (unsharded taps check their rows on the device, in draft_tap)
                    torch._assert_async(((at >= 0) & (at < shard.tokens)).all(), "DSpark tap row is outside the forward")
                columns = out[:, column * hidden_size:(column + 1) * hidden_size]
                if shard is None:
                    draft_tap(hidden, at, columns)
                else:
                    # Gather only requested FP16 rows, then take the original owner without a sum/round.
                    local_rows = (at - shard.first).clamp(0, shard.rows - 1)
                    tap = draft_tap(hidden, local_rows, torch.empty((rows, hidden_size), device=self.device,
                                                                    dtype=torch.float16))
                    gathered = torch.empty((WORLD, rows, hidden_size), device=self.device, dtype=torch.float16)
                    self.c.world.all_gather(tap, gathered)
                    columns.copy_(gathered[at // shard.size, torch.arange(rows, device=self.device)])
        self.layers(st, stop, marks)

    def join_draft_taps(self, st: dict) -> None:
        """Fill ``layers_with_draft_taps``' out where the GPUs of a half still have their own columns of it: one launch on the
        current stream, which waits for the same launch of the other GPUs. Elsewhere out is filled already. ``st`` keeps the
        columns: on another stream than theirs the launch may still read them when this returns, and a caller drops ``st``
        only after their stream waited for that one."""
        if st["taps"] is not None:
            from providerone.cuda.sm70 import ds41_hc_quarter

            part, out = st["taps"]
            ds41_hc_quarter.joined(part, out, st["residual"].state, self.c.world)
            st["taps"], st["joined"] = None, part

    def end(self, st: dict, logits_rows: torch.Tensor | slice | None, out: torch.Tensor | None = None):
        """This rank's vocabulary-shard logits of ``logits_rows`` (int64 indices, ``slice(None)``: every row in order,
        None: no logits), in contiguous FP32 ``out`` when given."""
        if st["next"] != self.units:
            raise RuntimeError("a DeepSeek-V4.1 forward ended before its last layer")
        if st["taps"] is not None:
            raise RuntimeError("a DeepSeek-V4.1 forward ended with draft taps that no GPU has whole")
        if logits_rows is None:
            return None
        result = st["result"] if st["shard"] is None else self.c.gather_rows(st["result"], st["shard"])
        if isinstance(logits_rows, slice):
            if logits_rows != slice(None) or st["skipped"]:
                raise ValueError("DeepSeek-V4.1 logits rows are indices or every row (slice(None))")
            rows = result
        else:
            rows = result.index_select(0, logits_rows - st["skipped"] if st["skipped"] else logits_rows)
        return self.head_logits(rows, out)

    def head_logits(self, rows: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        """This rank's vocabulary-shard logits, FP32 (the head's FP16 values widened), of the normalized FP16 ``rows``, in
        contiguous FP32 ``out`` when given."""
        from providerone.cuda.sm70.ds41_dense import ROWS_BAND, Group

        head = self.w.head
        if isinstance(head, Group) and rows.shape[0] <= ROWS_BAND:      # dense_rows writes the FP16 values widened
            if out is None:
                out = torch.empty(rows.shape[0], head.widths[0], dtype=torch.float32, device=rows.device)
            return head(rows, [out])[0]
        logits = self._linear(rows, head).float()
        return logits if out is None else out.copy_(logits)
