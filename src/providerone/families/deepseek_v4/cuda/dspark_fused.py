"""The DSpark head's forward and context rows on the target's decode kernels (SM70, TP8 x ETP4).

Weights: every dense projection as exact 8-bit planes (``ds41_dense`` E8: the published FP8 codes and block scales; a
checkpoint fine-tuned off that grid is rounded to it, counted in ``Weights.inexact``), the experts as ``ds41_draft_experts``
banks, the router gates padded to ``ds41_route``'s expert count with a bias of -inf.

A stage: HC transition (expand, the next mixes, the normalized collapse; ``ds41_hc``, or ``ds41_hc_quarter`` where the GPUs of
a half share the residual, as in the target's decode steps), attention (projections,
``ds41_draft_attention``, output projections, cross-rank sum), HC transition, router and experts beside the shared
expert, cross-rank sum. Every product is of FP16 activations and exact weights with FP32 sums, cut to FP16 between the
kernels as in the target's layers. Drafts only decide which tokens the target verifies, never a token's value.

Rows do not depend on the batch. Everything is enqueued on the current stream, the shared expert on a second one between a
fork and a join (one stream order per head: the dense Scratch and the meeting counters are shared; the context rows have
their own Scratch, so they may run beside other work of the target's), and is graph-capturable after ``prepare``.
"""

from __future__ import annotations

import torch

from . import dspark_weights as dw
from .kernels.triton_utils import jit, tl, triton

EPS = 1e-20
MAX_CONTEXT_ROWS = 1024      # context rows of one call (dense_rows passes; decode and prompt windows have <= 128)


def prepare():
    from providerone.cuda.sm70 import (
        ds41_dense, ds41_draft_attention, ds41_draft_context, ds41_draft_experts, ds41_hc, ds41_hc_quarter, ds41_route,
    )

    for module in (ds41_dense, ds41_draft_attention, ds41_draft_context, ds41_draft_experts, ds41_hc, ds41_hc_quarter,
                   ds41_route):
        module.prepare()


class StageKernels:
    """One stage's packed projections, experts and gate."""

    def __init__(self, s: dw.Stage, pack, group):
        from providerone.cuda.sm70 import ds41_draft_experts, ds41_gate, ds41_route

        self.wkv = pack(s.wkv)
        self.qa_kv = group([pack(s.wq_a), self.wkv])
        self.wq_b, self.wo_a, self.wo_b = (group([pack(w)]) for w in (s.wq_b, s.wo_a[0], s.wo_b))
        self.shared_in, self.shared_down = group([pack(s.sh_gate), pack(s.sh_up)]), group([pack(s.sh_down)])
        self.experts = ds41_draft_experts.Bank(s.exp_gate, s.exp_gate_scale, s.exp_up, s.exp_up_scale, s.exp_down,
                                               s.exp_down_scale)
        gate = s.gate.to(torch.bfloat16)
        self.gate_shift = ds41_gate.fp16_shift(gate)
        if self.gate_shift is None or not torch.equal(gate.float(), s.gate):
            raise ValueError("the DSpark router gates must be BF16 values that one power of two brings into FP16")
        rest = ds41_route.EXPERTS - gate.shape[0]
        self.gate = torch.cat((gate, gate.new_zeros(rest, gate.shape[1])))
        self.gate_bias = torch.cat((s.gate_bias, s.gate_bias.new_full((rest,), float("-inf"))))


class Weights:
    """The packed head. Takes the storage of ``w``'s projections, gates and expert banks: they are released as they
    are packed."""

    def __init__(self, w: dw.DSparkWeights, scratch):
        from providerone.cuda.sm70 import ds41_dense, ds41_draft_context

        if w.layout.world != 8:
            raise ValueError("the packed DSpark head is a TP8 x ETP4 rank's")
        self.inexact = 0

        def pack(weight):
            planes = ds41_dense.Planes(ds41_dense.E8, *weight.shape, weight.device)
            self.inexact += not planes.pack_e8(weight)
            return planes

        def group(members, scratch=scratch):
            return ds41_dense.Group(members, scratch)

        self.stages = []
        for s in w.stages:
            self.stages.append(StageKernels(s, pack, group))
            for name in ("wq_a", "wkv", "wq_b", "wo_a", "wo_b", "sh_gate", "sh_up", "sh_down", "gate", "gate_bias",
                         "exp_gate", "exp_gate_scale", "exp_up", "exp_up_scale", "exp_down", "exp_down_scale"):
                setattr(s, name, None)
        # The context rows' own: a verify frame makes them beside the target's head, whose Group works in `scratch`.
        self.context_scratch = ds41_dense.Scratch(scratch.device, 0)
        self.main_proj = group([pack(w.main_proj)], self.context_scratch)
        w.main_proj = None
        self.context_kv = group([s.wkv for s in self.stages], self.context_scratch)
        self.context = ds41_draft_context.ContextRows([s.wkv for s in self.stages], w.main_norm,
                                                      [s.kv_norm for s in w.stages], EPS, self.context_scratch)


@jit
def _gathered_norm(parts, weight, out, T, H: tl.constexpr, WORLD: tl.constexpr, BLOCK: tl.constexpr,
                   EPS_: tl.constexpr):
    """Row t of the ranks' column blocks ``parts`` [WORLD, T, H], RMS-normalized: out [T, WORLD * H]."""
    t = tl.program_id(0)
    c = tl.arange(0, BLOCK)[None, :]
    r = tl.arange(0, WORLD)[:, None]
    inside = c < H
    x = tl.load(parts + (r * T + t) * H + c, inside, 0.0).to(tl.float32)
    mean = tl.sum(tl.sum(x * x, 1), 0) / (WORLD * H)
    y = x * tl.rsqrt(mean + EPS_) * tl.load(weight + r * H + c, inside, 0.0)
    tl.store(out + t * (WORLD * H) + r * H + c, y.to(tl.float16), inside)


def gathered_norm(parts, weight):
    world, rows, width = parts.shape
    out = torch.empty(rows, world * width, dtype=torch.float16, device=parts.device)
    _gathered_norm[(rows,)](parts, weight, out, rows, H=width, WORLD=world, BLOCK=triton.next_power_of_2(width),
                            EPS_=EPS, num_warps=8)
    return out


class WholeResidual:
    """The FP32 residual ``hidden`` [rows, 4, 5120] of new rows like ``x`` on every GPU, with the last transition's mixes."""

    def __init__(self, x, meeting):
        self.hidden = torch.empty(x.shape[0], 4, dw.HIDDEN, dtype=torch.float32, device=x.device)
        self.mix, self.meeting = None, meeting

    def transition(self, y, norm, *next_mix):
        """``ds41_hc.transition`` of this residual; the last one, without ``next_mix``, keeps the mixes that it solved."""
        from providerone.cuda.sm70 import ds41_hc

        x, following = ds41_hc.transition(self.hidden, y, self.mix, norm, self.meeting, *next_mix)
        if next_mix:
            self.mix = following
        return x

    def pre(self):
        """FP32 [rows, 4]: the weights with which the last transition added the streams up. They are a sigmoid of logits of
        their own, so the passes over the other mixes are not needed."""
        from providerone.cuda.sm70 import ds41_hc

        return ds41_hc.mixes(self.mix, iters=1)[0]


class Forward:
    """The head's two device programs over its window ring [slots, 3, RING, 512] and window starts [slots]."""

    def __init__(self, w: dw.DSparkWeights, packed: Weights, comm, ring, window_start):
        from providerone.cuda.sm70 import ds41_hc

        prepare()
        self.w, self.packed, self.comm = w, packed, comm
        self.ring, self.window_start = ring, window_start
        self.frequencies = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32, device=ring.device) / 64))
        self.meeting = ds41_hc.gate(ring.device)
        self.shared_stream = torch.cuda.Stream(ring.device)

    def store_context(self, slots, taps, positions, padding=None):
        """``DSparkHead.insert_context`` for contiguous FP16 taps [T, 15360]: a decode frame's rows in one launch after the
        gather, a prompt window's (more rows) by the GEMMs of the dense kernels."""
        from providerone.cuda.sm70 import ds41_draft_attention, ds41_draft_context

        part, = self.packed.main_proj(taps, max_rows=MAX_CONTEXT_ROWS)
        parts = self.comm.gather_rank_major(part)
        if taps.shape[0] <= ds41_draft_context.CONTEXT_ROWS:
            self.packed.context(parts, self.frequencies, self.ring, slots.contiguous(), positions.contiguous(), padding=padding)
            return
        states = gathered_norm(parts, self.w.main_norm)
        rows = self.packed.context_kv(states, max_rows=MAX_CONTEXT_ROWS)
        ds41_draft_attention.store(rows, [s.kv_norm for s in self.w.stages], self.frequencies, self.ring,
                                   slots.contiguous(), positions.contiguous(), padding=padding, eps=EPS)

    def _attention(self, s, k, x, slots, anchors):
        from providerone.cuda.sm70 import ds41_draft_attention

        from .kernels.norm import _short_rms
        rows = x.shape[0]
        latent, kv = k.qa_kv(x, max_rows=rows)
        q = torch.empty_like(latent)
        _short_rms[(rows,)](latent, s.q_norm, q, H=dw.Q_LORA, EPS=EPS, BLOCK=triton.next_power_of_2(dw.Q_LORA),
                            num_warps=4, enable_fp_fusion=False)
        queries, = k.wq_b(q, max_rows=rows)
        values = ds41_draft_attention.attend(queries, kv, s.kv_norm, s.sink, self.frequencies, self.ring[:, s.index],
                                             slots, anchors, self.window_start, eps=EPS)
        latent, = k.wo_a(values, max_rows=rows)
        partial = torch.empty(rows, dw.HIDDEN, dtype=torch.float32, device=x.device)
        k.wo_b(latent, [partial], max_rows=rows)
        return self.comm.pending(partial) or self.comm.sum_half(partial)

    def _experts(self, k, x):
        from providerone.cuda.sm70 import ds41_route, onecat_ds41

        rows, first = x.shape[0], self.w.first_expert
        local, weights = ds41_route.route(x, k.gate, k.gate_shift, k.gate_bias, dw.TOP_K, 1.5, first,
                                          len(self.w.layout.experts), meeting=self.meeting)
        # The shared expert runs beside the routed ones, which leave SMs free: forked before them, joined before the sum.
        # `x` is written before the fork; the branch's tensors are allocated on its stream and used again only by later
        # work of that stream, which the next fork orders after this sum. The routed experts use no dense Group, so the
        # Groups' Scratch keeps one user at a time.
        main, side = torch.cuda.current_stream(), self.shared_stream
        side.wait_stream(main)
        with torch.cuda.stream(side):
            shared, = k.shared_down(onecat_ds41.shared_swiglu(*k.shared_in(x, max_rows=rows)), max_rows=rows)
        routed = k.experts(x, local, weights)
        main.wait_stream(side)
        return self.comm.pending(routed, shared) or self.comm.sum_half_pair(routed, shared)

    def stage(self, s, k, residual, y, slots, anchors):
        """One stage over ``residual`` (``WholeResidual`` or ``ds41_hc_quarter.Residual``): takes the previous branch's output
        ``y``, still to be added, and returns its own."""
        for branch, norm in (("attn", s.attn_norm), ("ffn", s.ffn_norm)):
            x = residual.transition(y, norm, *(s.hc[f"{branch}_{part}"] for part in ("fn", "scale", "base")))
            y = self._attention(s, k, x, slots, anchors) if branch == "attn" else self._experts(k, x)
        return y

    def draft_rows(self, x, slots, anchors, shared=None):
        """FP16 embeddings [B * 5, 5120] of the requests' rows at positions anchors[b] + j -> (the target head's FP16 input
        [B * 5, 5120], what the confidences need of the residual: ``ds41_draft_tokens.Tokens.draft``'s operands by name).
        ``shared``: the new residual that the GPUs of a half share (``Collectives.residual``); ``x`` is then this rank's FP32
        part of the embeddings' cross-rank sum, which the first transition makes."""
        residual = WholeResidual(x, self.meeting) if shared is None else shared
        y = x if shared is None else self.comm.pending(x)
        for s, k in zip(self.w.stages, self.packed.stages):
            y = self.stage(s, k, residual, y, slots, anchors)
        if shared is None:
            return residual.transition(y, self.w.norm), {"residual": residual.hidden, "pre": residual.pre()}
        from providerone.cuda.sm70 import ds41_hc_quarter

        sums = torch.empty(x.shape[0], ds41_hc_quarter.QUADS, dtype=torch.float32, device=x.device)
        return residual.transition(y, self.w.norm, probe=(self.w.confidence[0, :dw.HIDDEN], sums)), {"sums": sums}
