"""DeepSeek-V4.1-Flash-1017 DSpark head (3 stages, block 5) on one SM70 rank of the TP8 x (ETP4 x EP2) lane.

Port of 1Cat-vLLM 4d57473d ``vllm/models/deepseek_v41/dspark.py`` (V41DraftModel / V41DraftAttention /
V41DraftMoE / DSparkDeepseekV41ForCausalLM), ``markov_fused.py`` and the DSpark parts of
``vllm/v1/spec_decode/{dspark,dflash}.py`` + ``utils.copy_and_expand_dflash_inputs_kernel`` (SAMPLE_FROM_ANCHOR).
Kernels are the vendored 1Cat Triton kernels (``.kernels``: mHC, RoPE/QDQ, router, sink softmax, SwiGLU, Markov)
and the TensorFold MXFP4 expert op (``tensorfold.cuda.sm70.mxfp4_ds41``).

Equations (upstream):
- context rows (target-verified tokens at positions t): ``states = main_norm(main_proj(taps))`` with
  ``taps = cat(mean_hc(h_37), mean_hc(h_38), mean_hc(h_39)) * 2^-6`` in FP16, h_i the FP32 HC residual entering
  target layer i (pre-block, ``DeepseekV41TextConfig.eagle_aux_hidden_state_layer_ids == dspark_target_layer_ids``);
  per stage ``kv = qdq(rope(kv_norm(wkv(states)), t))`` is stored in that stage's window at t. The context rows are
  NOT run through the draft stages.
- proposal for anchor a (the target's newly sampled token) at position p: query ids [a, noise x4] at p..p+4,
  embedded with the TARGET embedding, HC-expanded (4 FP32 streams, pre=[1,0,0,0]); each stage is V41Block's
  unfused order (attention collapse uses the previous sub-layer's pre-mix); attention is non-causal over the 128
  window rows p-128..p-1 plus the 5 query KVs (own sinks, MQA latent 512, scale 512^-0.5); MoE = 128 experts top-3
  (sqrtsoftplus, scale 1.5) + shared expert, partials summed in FP32. Output ``h = collapse_hc(hidden, pre)``
  (FP32, unnormalized); logits = TARGET head(fp16(norm(h))); all 5 rows are sampled: row j proposes the token at
  p+1+j. Markov: ``logits_j + W_head @ embed(prev_j)`` with prev_0 = a, prev_j = draft_{j-1}; greedy = argmax
  (lowest index on ties). Confidence logit_j = ``w_conf . cat(h_j, embed(prev_j))``: sigmoid(logit_j) estimates the
  chance that draft j is kept given that the drafts before it are.
TensorFold changes, recorded:
- TP8 dense/attention (8 heads, 1 output group per rank) and ETP4 x EP2 experts instead of TP4; every cross-rank sum
  in FP32 (``Comm.sum``). On stage 0 with FP16 expert activations, the routed expert slots and shared branch
  use separate planes in one all-reduce so their complete-output FP16 rounding boundaries remain independent.
- Window: a per-slot ring [slots, 3, 256, 512] FP16 indexed by position mod 256 instead of the paged draft cache
  (same rows; reads p-128..p-1 only). Rows of rejected positions may stay in the ring: they lie at >= p and are
  never read before being overwritten. Positions past 16K rotate on the fly (upstream VLLM_V41_PACKED_KV=1 mode).
- Requests are batched: B requests x 5 rows in one pass; row-sensitive reductions (RMS norms, mHC and gate FP32
  projections) launch upstream's M<=6 row kernels over all rows, so every row has upstream's M<=6 reduction
  boundaries in stages 1 and 2. Stage 0 attention and HC (and, at TP8, stages 1-2 attention) keep the FP32
  arithmetic and the original FP16 cut points, batched over the requests (``dspark_stage0``: one request is
  bit-identical to the per-request form; several may differ in last FP32 bits). All stages use the native batched
  expert-major MoE. The last stage's routed experts run only the rows the requested draft depth reads.
- Markov embedding in its exact BF16 (upstream rounds it to FP16: 1 flushed, ~350 rounded values, see the audit).
- TP8 vocabulary: the target head is vocabulary-sharded (rank r: rows [V/8 r, +V/8)), so the Markov head is too;
  each greedy step takes every rank's local maximum (lowest index on ties) and one small all-gather picks the
  first rank holding the global maximum: exactly upstream's argmax over the concatenated row. ``main_proj`` is
  row-sharded (640 output features per rank, all-gathered): 137 MiB less replicated memory per rank.
- MXFP4 experts: exact weight decode, FP32 accumulation (see mxfp4_ds41).
"""

from __future__ import annotations

import torch

from . import dspark_stage0 as stage0
from . import dspark_weights as dw

RING = dw.RING
WINDOW = stage0.WINDOW
EPS = 1e-20
# The most requests for which the first stage runs its mHC mixes / collapse / expand and MoE through the fused kernels
# of the later stages (its attention stays requestwise either way); more requests take the exact FP32 stage-0 path
# (_first_stage). Serving windows
# D0 / D0B / D0C (2026-12-21, 8x V100 TP8/ETP4, ms/round B vs mean A, greedy / sampled): C1 -0.6..-0.7%, C2 -0.6..-0.75%,
# C4 -0.4..-0.7%, C8 -0.25..-0.45% with tokens per lane-round unchanged; C9 0.0 / 0.0%, C12 -0.15..0.0 / -0.05..+0.15%
# with C12 acceptance 0.8-1.3% lower in both windows (within noise, not a demonstrated gain) -> the fused stage from
# C1 to C8 only. A CUDA graph has a fixed request count, so the choice is static per graph.
FUSED_STAGE0_MAX_REQUESTS = 8


class LocalComm:
    """world == 1: the FP32 'sum' is the identity (the partial is already the total), the gather a copy."""

    def sum(self, partial, dtype=None):
        return partial.float().to(dtype or partial.dtype)

    def gather(self, part):
        return part.contiguous()


class DSparkHead:
    """One rank's DSpark head: the per-slot draft window ring and the batched proposal forward.

    ``comm``: the lane's ``Collectives`` (FP32 sums rounded once, rank-order gathers) for TP8, ``LocalComm`` for
    world 1. ``vocab_first``: this rank's first vocabulary row (the target head's shard).
    ``target_embed`` optionally prepares one NOISE row from the installed target before graph capture."""

    def __init__(self, w: dw.DSparkWeights, *, slots: int, comm=None, device="cuda",
                 vocab_first: int = 0, target_embed=None, window_rope=None):
        from .kernels import quant_rope
        self.w, self.comm = w, comm or LocalComm()
        if w.layout.world > 1 and comm is None:
            raise ValueError("a TP8 DSpark head needs the lane's 8-rank FP32 communicator")
        self.device = torch.device(device)
        self._pre0 = torch.eye(1, 4, dtype=torch.float32, device=self.device)   # Target.hc_pre0: no memset node
        self._use_stage0_exact_loop = False
        if (w.layout.world == 8 and self.device.type == "cuda"
                and torch.version.git_version == stage0.SINKHORN_TORCH_GIT):
            from .kernels.triton_utils import INTERPRET, triton

            self._use_stage0_exact_loop = (
                not INTERPRET and triton.__version__ == stage0.SINKHORN_TRITON_VERSION
                and torch.cuda.get_device_capability(self.device) == (7, 0)
            )
        if window_rope is not None and (window_rope.ndim != 2 or window_rope.shape[1] != 64
                                        or window_rope.dtype != torch.float32 or window_rope.device != self.device
                                        or not window_rope.is_contiguous()):
            raise ValueError("DSpark requires the installed target's contiguous FP32 window RoPE table")
        self.rope = quant_rope.rope_table(device=self.device) if window_rope is None else window_rope
        # Split-K scratch of the requestwise projections (dspark_stage0._bank). Every draft forward of this head runs
        # in one stream order (its captures replay one at a time), which the workspace contract requires.
        self._bank_workspace = None
        if self.device.type == "cuda" and torch.cuda.get_device_capability(self.device) == (7, 0):
            from tensorfold.cuda.sm70 import dense_small
            self._bank_workspace = dense_small.Workspace(self.device)
        self.stage0_frequencies = stage0.frequencies(self.device)
        self._block_rows = torch.arange(dw.BLOCK, device=self.device)     # row j of each request's block
        self.ring = torch.zeros(slots, dw.STAGES, RING, 512, dtype=torch.float16, device=self.device)
        # First position whose ring row a slot's proposals may read. Ordinary decode writes no ring rows, so a
        # stream that resumes drafting after it masks the rows it did not refresh (proposal quality only: the
        # verification decides every emitted token). Graph inputs read it in place.
        self.window_start = torch.zeros(slots, dtype=torch.int64, device=self.device)
        # Host bookkeeping per slot of the ring rows its current chain holds: (lo, hi, top) = rows for positions
        # [lo, hi) are valid and readable (lo >= window_start), and top is the highest position written since the
        # last reset (rows wrap modulo RING, so a later write can overwrite an older valid row).
        self.coverage = {}
        self._proposal_embed = None
        if target_embed is not None:
            from .dspark_embedding import ProposalEmbedding
            self._proposal_embed = ProposalEmbedding(target_embed, self.ring.device)
        self.vocab_first = vocab_first
        self.first = w.first_expert
        self.local = len(w.layout.experts)
        self.fused = self.tokens = None
        if w.packed is not None:
            from .dspark_fused import Forward
            self.fused = Forward(w, w.packed, self.comm, self.ring, self.window_start, self.stage0_frequencies)
            from tensorfold.cuda.sm70 import ds41_draft_tokens
            world = getattr(self.comm, "world", None)
            if ds41_draft_tokens.admitted(world):
                self.tokens = ds41_draft_tokens.Tokens(world, w.markov_head, w.markov_embed, w.confidence, vocab_first)

    # ------------------------------------------------------------------ small pieces (upstream V41Norm etc.)
    # Row-sensitive reductions (RMS norms, the mHC and gate FP32 projections) launch the upstream M <= 6 row kernels
    # over every row of the batch at once: each program reduces one row with fixed boundaries, so a row's bits are
    # those of a one-request (5-row) launch, with one launch for all B requests.
    @staticmethod
    def _norm1(x, weight, dtype=None):
        """FP16 rows: the upstream row kernel; other inputs: the FP32 torch arithmetic (``stage0.rms_norm``), in
        ``dtype`` (default x.dtype)."""
        from .kernels.norm import _short_rms
        from .kernels.triton_utils import triton
        if (x.dtype == torch.float16 and dtype in (None, torch.float16) and x.ndim == 2 and x.shape[0] >= 1
                and x.shape[1] in (128, 512, 1280, 5120) and x.is_contiguous() and x.is_cuda):
            out = torch.empty_like(x)
            _short_rms[(x.shape[0],)](x, weight, out, H=x.shape[1], EPS=EPS, BLOCK=triton.next_power_of_2(x.shape[1]),
                                      num_warps=4, enable_fp_fusion=False)
            return out
        return stage0.rms_norm(x, weight, dtype)

    def _norm(self, x, weight, dtype=None):
        return self._norm1(x.contiguous(), weight, dtype)

    @staticmethod
    def _projection(x, weight, normalized=False, eps=1e-20):
        """``fp32_projection``'s M <= 6 kernels for any M (row programs)."""
        from .kernels.mhc import _hc_projection_finish, _hc_projection_parts, _row_projection
        from .kernels.triton_utils import triton
        m = x.shape[0]
        result = torch.empty(m, weight.shape[0], dtype=torch.float32, device=x.device)
        if normalized and weight.shape == (24, 20480):
            dots = torch.empty(20, m, 24, dtype=torch.float32, device=x.device)
            squares = torch.empty_like(dots)
            _hc_projection_parts[(m, 24, 8)](x, weight, dots, squares, m, 8, num_warps=4, enable_fp_fusion=False)
            _hc_projection_finish[(triton.cdiv(result.numel(), 128),)](dots, squares, result, result.numel(), eps,
                                                                       num_warps=4, enable_fp_fusion=False)
            return result
        bits = weight.dtype == torch.bfloat16
        _row_projection[(m, weight.shape[0])](x, weight.view(torch.int16) if bits else weight, result, K=x.shape[1],
                                              N=weight.shape[0], NORMALIZE=normalized, EPS=eps, BLOCK=1024,
                                              BF16_BITS=bits, enable_fp_fusion=False)
        return result

    @classmethod
    def _mixes(cls, hidden, fn, scale, base, hc_eps=1e-6, iters=20):
        """``hc_mixes`` with the row-kernel projection."""
        from .kernels.mhc import _split_sinkhorn
        m = hidden.shape[0]
        mixes = cls._projection(hidden.flatten(1), fn, normalized=True)
        pre = torch.empty(m, 4, device=hidden.device, dtype=torch.float32)
        post, comb = torch.empty_like(pre), torch.empty(m, 4, 4, device=hidden.device, dtype=torch.float32)
        _split_sinkhorn[(m,)](mixes, scale, base, pre, post, comb, EPS=hc_eps, ITERS=iters, enable_fp_fusion=False)
        return pre, post, comb

    @staticmethod
    def _linear(x, weight):
        return torch.matmul(x, weight.t())

    # ------------------------------------------------------------------ context (precompute_and_store_context_kv)
    def combine(self, taps):
        """FP16 [T, 15360] pre-scaled taps (2^-6) -> FP16 [T, 5120] draft context states."""
        if taps.dtype != torch.float16 or taps.ndim != 2 or taps.shape[1] != 3 * dw.HIDDEN:
            raise ValueError("DSpark taps are FP16 [T, 3 * 5120] (layers 37, 38, 39 HC means times 2^-6)")
        # this rank's output rows, gathered in rank order (each element is one rank's dot product)
        states = self.comm.gather(self._linear(taps.contiguous(), self.w.main_proj))
        # FP32 RMS per row (the row kernel for every row count; upstream: FP32 torch above 6 rows)
        return self._norm1(states, self.w.main_norm)

    def context_kv(self, states, positions):
        """Per stage FP16 [T, 512] window rows for context states at positions."""
        from .kernels import quant_rope as qr
        return [qr.attention_qdq(qr.apply_rope(self._norm1(self._linear(states, s.wkv), s.kv_norm), positions,
                                               self.rope), group=128) for s in self.w.stages]

    def insert_context(self, slots, taps, positions, *, padding=None):
        """Store context rows: slots int64 [T] (one slot per row), FP16 taps [T, 15360], positions int64 [T].
        The positions for each live slot must be distinct modulo RING. Verify blocks and the final WINDOW
        prompt positions have this property. A graph may supply (scratch slot, distinct scratch rows) for the
        padded lanes. Those destinations do not change the rotary positions. Graph-capturable."""
        if not (slots.shape == positions.shape == (taps.shape[0],)):
            raise ValueError("DSpark context rows need one slot and position per tap row")
        if taps.shape[0] == 0:
            return
        if self.fused is not None:
            self.fused.store_context(slots, taps, positions, padding)
            return
        rows = self.context_kv(self.combine(taps), positions)
        from .kernels.triton_utils import on_triton_device
        if on_triton_device(self.ring) and slots.dtype == positions.dtype == torch.int64:
            from .dspark_stage0_kernels import ring_insert
            ring_insert(self.ring, [kv.contiguous() for kv in rows], slots, positions, padding)
            return
        at = positions % RING
        if padding is not None:
            slot, scratch_rows = padding
            at = torch.where(slots == slot, scratch_rows, at)
        for i, kv in enumerate(rows):
            self.ring[slots, i, at] = kv

    def reset_slot(self, slot):
        self.ring[slot].zero_()
        self.window_start[slot] = 0
        self.coverage.pop(slot, None)

    def truncate(self, slot, position):
        """The slot's chain resumed at ``position`` (its own snapshot): rows past it may belong to the abandoned
        continuation, so coverage ends there."""
        old = self.coverage.get(slot)
        if old is not None:
            self.coverage[slot] = (old[0], max(old[0], min(old[1], position)), old[2])

    def note_rows(self, slot, lo, hi):
        """Rows for positions [lo, hi) of the slot's current chain were written. Rows past ``hi`` from an earlier
        write may belong to a diverged continuation, so a write never extends coverage beyond its own end."""
        if hi <= lo:
            return
        old = self.coverage.get(slot)
        top = hi if old is None else max(old[2], hi)
        if old is not None and old[0] <= lo <= old[1]:
            self.coverage[slot] = (old[0], hi, top)
        else:
            self.coverage[slot] = (lo, hi, top)

    def covers(self, slot, lo, hi, end):
        """Do valid rows cover positions [lo, hi) for a window ending at ``end`` (no newer write wrapped onto
        them: every write since the reset lies below lo + RING)?"""
        c = self.coverage.get(slot)
        return c is not None and c[0] <= lo and c[1] >= hi and c[2] <= lo + RING and hi <= end

    def masks(self, slot, lo):
        """May the slot's window start lie past position ``lo`` (an earlier restart at a later anchor, e.g. of a
        continuation the slot's chain rewound past)? It never exceeds the coverage's lo: restarts set both, and
        resets clear both (``FixedDraftDecoder._admitted`` restarts the window before a prompt writes below it)."""
        c = self.coverage.get(slot)
        return c is not None and c[0] > lo

    def restart_window(self, slots, starts):
        """Proposals for each slot read only ring rows at or after its start position (a resumed stream's anchor, or
        the first row a newly admitted prompt's window may read). Rows already written from ``start`` on stay covered."""
        self.window_start[torch.tensor(slots, dtype=torch.int64, device=self.device)] = torch.tensor(
            starts, dtype=torch.int64, device=self.device)
        for slot, start in zip(slots, starts):
            old = self.coverage.get(slot)
            if old is not None and old[0] <= start <= old[1]:
                self.coverage[slot] = (start, old[1], old[2])
            else:
                self.coverage[slot] = (start, start, start if old is None else old[2])

    def _window(self, slots, anchor_pos):
        """Ring positions anchor-128 .. anchor-1 per request and which of them hold readable rows."""
        at = anchor_pos[:, None] - WINDOW + torch.arange(WINDOW, device=self.device)
        return at, at >= self.window_start[slots][:, None]

    # ------------------------------------------------------------------ one stage
    def _requestwise_attention(self, s, inputs, positions, slots, anchor_pos, rope=None):
        """inputs FP16 [B, 5, H] -> FP16 [B*5, H] (stage 0's FP32 arithmetic, batched over the requests). ``rope``:
        the forward's RoPE cos/sin list (``stage0.attention_partials``), shared by its stages."""
        partial = stage0.attention_partials(s, inputs, positions.view(-1, dw.BLOCK), self.ring[:, s.index], slots,
                                            anchor_pos, self.window_start, self.stage0_frequencies,
                                            self._bank_workspace, rope)
        return self.comm.sum(partial.view(-1, partial.shape[-1]), torch.float16)

    def _attention(self, s, x, positions, slots, anchor_pos, rope=None):
        # Stage 0 keeps its exact path's requestwise attention on the fused path too; the TP8 trace finds same-input
        # attention drift in both later stages.
        if s.index == 0 or self.w.layout.world == 8:
            return self._requestwise_attention(s, x.view(-1, dw.BLOCK, x.shape[-1]), positions, slots, anchor_pos,
                                               rope)

        from .kernels import quant_rope as qr
        from .kernels.attention_ops import _attend_fused
        n = x.shape[0]
        heads = s.sink.shape[0]
        qrow = self._norm(self._linear(x, s.wq_a), s.q_norm)
        q = qr.apply_rope(self._linear(qrow, s.wq_b).view(n, heads, 512).contiguous(), positions, self.rope)
        kv = qr.attention_qdq(qr.apply_rope(self._norm(self._linear(x, s.wkv), s.kv_norm), positions, self.rope),
                              group=128)
        b = slots.shape[0]
        at, live = self._window(slots, anchor_pos)                                        # [B, 128]
        window = self.ring[slots[:, None], s.index, at % RING]                            # [B, 128, 512]
        window = torch.where(live[..., None], window, torch.zeros((), dtype=window.dtype, device=x.device))
        queries = kv.view(b, dw.BLOCK, 512)
        keys = torch.cat((window, queries), 1)                                            # [B, 133, 512]
        keys = keys[:, None].expand(b, dw.BLOCK, WINDOW + dw.BLOCK, 512).reshape(n, WINDOW + dw.BLOCK, 512)
        unused = (~live)[:, None].expand(b, dw.BLOCK, WINDOW)
        unused = torch.cat((unused, torch.zeros(b, dw.BLOCK, dw.BLOCK, dtype=torch.bool, device=x.device)), -1)
        unused = unused.reshape(n, WINDOW + dw.BLOCK).contiguous()
        scores = torch.empty(n, heads, WINDOW + dw.BLOCK, dtype=torch.float32, device=x.device)
        out = torch.empty_like(q)
        _attend_fused(q, keys.contiguous(), unused, 512 ** -0.5, s.sink, out, scores)
        out = qr.apply_rope(out, positions, self.rope, inverse=True)
        out = qr.attention_qdq(out.reshape(n, s.wo_a.shape[0], -1).contiguous(), group=128)
        projected = torch.bmm(out.transpose(0, 1), s.wo_a.transpose(1, 2)).transpose(0, 1).reshape(n, -1)
        return self.comm.sum(self._linear(projected, s.wo_b))

    def _moe(self, s, x, used=None):
        """``used``: optional bool [rows]; routed experts skip the other rows (their routed output is zero)."""
        from tensorfold.cuda.sm70 import mxfp4_ds41 as mx

        from .kernels.activations import swiglu
        from .kernels.router import route_topk
        from .kernels.triton_utils import on_triton_device
        logits = self._projection(x.contiguous(), s.gate)
        probs, ids = route_topk(logits, s.gate_bias, dw.TOP_K, 1.5)
        local = self._local_routes(ids, used)
        if s.index == 0 and self.w.layout.world == 8:
            partials = torch.empty((dw.TOP_K + 1, x.shape[0], s.exp_down.shape[1]), dtype=torch.float32,
                                   device=x.device)
            mx.experts_partials(x.contiguous(), local, s.exp_gate, s.exp_gate_scale, s.exp_up, s.exp_up_scale,
                                s.exp_down, s.exp_down_scale, out=partials[:-1])
            shared = swiglu(self._linear(x, s.sh_gate), self._linear(x, s.sh_up))
            torch.mm(shared, s.sh_down.t(), out_dtype=torch.float32, out=partials[-1])
            return mx.finish_partials(self.comm.sum(partials), ids, probs, experts=s.gate.shape[0])
        routed = mx.experts(x.contiguous(), local, probs.contiguous(), s.exp_gate, s.exp_gate_scale, s.exp_up,
                            s.exp_up_scale, s.exp_down, s.exp_down_scale)
        shared = self._linear(swiglu(self._linear(x, s.sh_gate), self._linear(x, s.sh_up)), s.sh_down)
        if on_triton_device(routed):
            from .kernels.band import add_halves
            return self.comm.sum(add_halves(routed, shared))
        return self.comm.sum(routed.float() + shared.float())

    def _local_routes(self, ids, used):
        """int64 global ids [rows, K] -> int32 ids local to this rank, -1 for other ranks' experts and unused rows."""
        from .kernels.triton_utils import on_triton_device
        if on_triton_device(ids):
            from .dspark_stage0_kernels import local_routes
            return local_routes(ids.contiguous(), self.first, self.local, used)
        local = ids - self.first
        mine = (local >= 0) & (local < self.local)
        if used is not None:
            mine &= used[:, None]
        return torch.where(mine, local, torch.full_like(local, -1)).to(torch.int32).contiguous()

    def _first_stage(self, s, hidden, positions, previous_pre, slots, anchor_pos, rope=None):
        hc = s.hc
        b = slots.shape[0]
        fuse = self._use_stage0_exact_loop
        hidden = hidden.view(b, dw.BLOCK, *hidden.shape[1:])
        pre, post, comb = stage0.mixes(hidden, hc["attn_fn"], hc["attn_scale"], hc["attn_base"],
                                       fuse_normalization=fuse)
        inputs = stage0.collapse(hidden, previous_pre.view(b, dw.BLOCK, -1), s.attn_norm)
        outputs = self._requestwise_attention(s, inputs, positions, slots, anchor_pos, rope)
        hidden = stage0.expand(outputs.view(b, dw.BLOCK, -1), hidden, post, comb)
        next_pre, post, comb = stage0.mixes(hidden, hc["ffn_fn"], hc["ffn_scale"], hc["ffn_base"],
                                            fuse_normalization=fuse)
        outputs = self._moe(s, stage0.collapse(hidden, pre, s.ffn_norm).view(b * dw.BLOCK, -1))
        hidden = stage0.expand(outputs.view(b, dw.BLOCK, -1), hidden, post, comb)
        return hidden.view(b * dw.BLOCK, *hidden.shape[2:]), next_pre.view(b * dw.BLOCK, -1)

    def _stage(self, s, hidden, positions, previous_pre, slots, anchor_pos, used=None, rope=None):
        if s.index == 0 and slots.shape[0] > FUSED_STAGE0_MAX_REQUESTS:
            if used is not None:
                raise ValueError("every row of the first DSpark stage feeds the later stages' attention")
            return self._first_stage(s, hidden, positions, previous_pre, slots, anchor_pos, rope)
        from .kernels.mhc import collapse_hc, expand_hc
        hc = s.hc
        pre, post, comb = self._mixes(hidden, hc["attn_fn"], hc["attn_scale"], hc["attn_base"])
        inputs = collapse_hc(hidden, previous_pre, s.attn_norm)
        hidden = expand_hc(self._attention(s, inputs, positions, slots, anchor_pos, rope), hidden, post, comb)
        next_pre, post, comb = self._mixes(hidden, hc["ffn_fn"], hc["ffn_scale"], hc["ffn_base"])
        inputs = collapse_hc(hidden, pre, s.ffn_norm)
        return expand_hc(self._moe(s, inputs, used), hidden, post, comb), next_pre

    # ------------------------------------------------------------------ proposal
    def _proposal_rows(self, anchors, embed):
        if embed is None:
            if self._proposal_embed is None:
                raise ValueError("DSpark needs an installed target embedding or a standalone embedding callback")
            return self._proposal_embed(anchors)
        b = anchors.shape[0]
        ids = torch.full((b, dw.BLOCK), dw.NOISE, dtype=torch.int64, device=self.device)
        ids[:, 0] = anchors
        x = embed(ids.reshape(-1))
        if x.dtype != torch.float16 or x.shape != (b * dw.BLOCK, dw.HIDDEN):
            raise ValueError("the target embedding callback returns FP16 [B*5, 5120]")
        return x

    def forward(self, anchors, anchor_pos, slots, embed, *, depth: int = dw.BLOCK):
        """Draft hidden for B requests with anchors, anchor positions and slots as int64 [B].

        Pass ``embed(ids [B*5]) -> FP16 [B*5, 5120]`` for standalone use or ``None`` for the installed target.
        The installed path takes contiguous anchor IDs from the proposal input buffer.
        Only rows j < ``depth`` of each request are exact: the last stage's routed experts skip the others.
        Everything after the last attention is row-wise, so the kept rows are unchanged bit for bit.
        """
        from .kernels.mhc import collapse_hc
        b = anchors.shape[0]
        positions = (anchor_pos[:, None] + self._block_rows).reshape(-1)
        x = self._proposal_rows(anchors, embed)
        hidden = torch.empty((x.shape[0], 4, x.shape[1]), dtype=torch.float32, device=x.device).copy_(
            x[:, None].expand(-1, 4, -1))                         # one widening copy
        pre = self._pre0.repeat(b * dw.BLOCK, 1)
        used = None
        if depth < dw.BLOCK:
            used = (self._block_rows < depth).repeat(b)
        rope = []       # the stages' RoPE cos/sin of these positions, computed once
        for s in self.w.stages:
            last = s.index == len(self.w.stages) - 1
            hidden, pre = self._stage(s, hidden, positions, pre, slots, anchor_pos, used if last else None, rope)
        return collapse_hc(hidden, pre)                           # FP32 [B*5, 5120], unnormalized

    def head_input(self, h):
        """fp16(norm(h)): the target head's input (upstream compute_logits)."""
        return self._norm(h, self.w.norm, torch.float16)

    def _sharded(self):
        from .dspark_markov import ShardedMarkov
        if getattr(self, "_markov_sharded", None) is None:
            gather = self.comm.gather_rank_major if self.w.layout.world == 8 else None
            self._markov_sharded = ShardedMarkov(self.w.markov_head, self.w.markov_embed, self.vocab_first,
                                                 gather, self.w.layout.world)
        return self._markov_sharded

    def draft(self, anchors, anchor_pos, slots, embed, head, *, depth: int = dw.BLOCK, noise=None, out=None,
              confidence: bool = False):
        """Drafts int64 [B, depth] (positions p+1 .. p+depth; greedy, or keyed ``noise`` rows), graph-capturable.

        Depth is fixed for the graph and shared by every rank. The bidirectional forward and target head retain
        all five rows per request, except that the last stage's routed experts run only the requested prefix
        rows (the rest is row-wise and unread). The sequential Markov steps are limited to that prefix.
        ``head(fp16 [B*5, 5120]) -> FP32 [B*5, V_local]`` is this rank's vocabulary shard of the target head.
        ``noise``: (seeds int64 [B], inverse temperatures FP64 [B]): rows with a positive inverse temperature propose
        the keyed Gumbel maximum the target's sampler draws at each draft position (coupled proposals).
        ``out``: int64 [B, depth] (any strides) receives the tokens and is returned.
        ``confidence``: return (tokens, FP32 [B, depth] confidence logits, rank 0's on every rank) instead.
        """
        if type(depth) is not int or not 1 <= depth <= dw.BLOCK:
            raise ValueError(f"DSpark draft depth must be an integer in [1, {dw.BLOCK}]")
        b = anchors.shape[0]
        pre = None
        if self.fused is not None:
            inputs, h, pre = self.fused.draft_rows(self._proposal_rows(anchors, embed), slots, anchor_pos)
        else:
            h = self.forward(anchors, anchor_pos, slots, embed, depth=depth)
            inputs = self.head_input(h)
        base = head(inputs)
        tokens = torch.empty(b, depth, dtype=torch.int64, device=self.device) if out is None else out
        if tokens.shape != (b, depth) or tokens.dtype != torch.int64 or tokens.device != self.device:
            raise ValueError("DSpark drafts go to int64 [B, depth] on the head's device")
        keyed = None if noise is None else (noise[0], noise[1], anchor_pos)
        if self.tokens is not None:
            scores = self.tokens.draft(base, anchors, tokens, noise=keyed, **(dict(residual=h, pre=pre) if confidence else {}))
            return (tokens, scores) if confidence else tokens
        base, prev, markov = base.view(b, dw.BLOCK, -1), anchors, self._sharded()
        for step in range(depth - 1 if confidence else depth):  # each token lands in its column, the next step's prev
            prev = markov.step(base[:, step], prev, keyed, offset=1 + step, out=tokens[:, step])
        if not confidence:
            return tokens
        return tokens, markov.last_step(base[:, depth - 1], prev, keyed, depth, tokens[:, depth - 1], h,
                                        self.w.confidence, anchors, tokens, pre)
