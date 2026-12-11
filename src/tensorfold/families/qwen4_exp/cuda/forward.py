"""Flash Next forward on CUDA: every kernel treats each row alone, so a window row equals the serial step."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import triton
import triton.language as tl

from tensorfold.cuda import pdl
from tensorfold.cuda.pdl import wait as pdl_wait
from tensorfold.cuda.streams import mark_cohort_agreed

from tensorfold.cuda import moe as moe_mod
from tensorfold.cuda import experts as grouped
from tensorfold.cuda.expert_cache import CachedExperts
from tensorfold.cuda.expert_window import ExpertWindow
from tensorfold.cuda.kernels import gdn as shared_gdn

from . import attention as attn_mod
from . import gdn as gdn_mod
from . import attn_multi, bf16, gdn_io, gdn_multi, glue, nvfp4_moe, qmm
from . import image_rows
from . import history_runtime
from .hc_check import fuser as _hc_fuser
from .state import ATT_ROWS, CAND, Buffers, State, KVNumericError, _MoECfg
from .weights import HC, LayerW, Weights


def _family(b):
    return getattr(b, 'native_family', None) or glue


def _gather(w: Weights, b: Buffers, part: torch.Tensor, flat: torch.Tensor, R: int) -> torch.Tensor:
    """All ranks' fp32 partials [R, D] in rank order: [world, R, D] (summed rank 0 first by the consumer).

    Where the communicator's small row all-reduce admits the shape it returns [1, R, D] FP16: the same
    rank-ordered FP32 sums, rounded once to FP16 as every mode-3 consumer rounds them first (bitwise the
    same branch), while each rank receives about a quarter of the gathered bytes.
    """

    d = part.shape[1]
    reduce = getattr(w.comm, "all_reduce_rows", None)
    if reduce is not None:
        summed = flat[:R * d // 2].view(torch.float16).view(R, d)
        # Prompt rows keep their NCCL sums (below) where only the bulk all-reduce would admit them.
        if reduce(part[:R], summed, bulk=not b.prefill):
            return summed.view(1, R, d)
    if b.prefill and getattr(w.comm, "all_reduce_half", None) is not None:
        # Prompt rows past the small gather: an NCCL FP32 sum moves ~2/world of the gathered bytes and its
        # consumer reads one FP16 row set instead of world FP32 partials (NCCL's sum order, same on every rank).
        summed = flat[:R * d // 2].view(torch.float16).view(R, d)
        if w.comm.all_reduce_half(part[:R], summed):
            return summed.view(1, R, d)
    out = flat[:b.world * R * d]
    w.comm.all_gather(part[:R], out)
    return out.view(b.world, R, d)


def _mm(x: torch.Tensor, q: qmm.Q4, xs: torch.Tensor, out: torch.Tensor, b: Buffers, **kw) -> torch.Tensor:
    f32 = out.dtype == torch.float32              # unrounded sums: tensor-parallel partials and the head's logits
    dense = getattr(b, "dense_linears", None)
    if dense is not None:
        result = dense.matmul(x, q, out)
        if result is not None:
            return result
    prepared = getattr(b, "padded_linears", None)
    if prepared is not None:
        result = prepared.matmul(x, q, out)
        if result is not None:
            return result
    if getattr(q, "kernel", "qmm") in ("gguf", "sm70_dense"):
        return q.matmul(x, out=out, f32=f32)
    if getattr(q, "kernel", "qmm") == "b16":      # an NVFP4 checkpoint's BF16 linear (non-experts)
        return bf16.matmul(x, q, out=out, f32=f32)
    if not isinstance(q, qmm.Q4):                 # EXL3 (``exl3_mm``) and FP8 matrices write out's dtype
        return q.prefill(x, out) if b.prefill else q(x, out)
    mm = qmm.prefill_matmul if b.prefill else qmm.matmul
    return mm(x, q, xs, out=out, part=b.part, f32=f32, **kw)


def _embed(w: Weights, ids: torch.Tensor, copies: int, out: torch.Tensor, *, edit: bool = True) -> torch.Tensor:
    """Token rows (``copies`` copies each); a residual edit (``Weights.edit``) projects them unless ``edit`` is False
    (a separate draft model borrowing the table)."""
    if len(w.embed) == 1:     # an unquantized embedding: an EXL3 pack's, or an NVFP4 checkpoint's BF16 table
        if hasattr(w.embed[0], "lookup"):
            out = w.embed[0].lookup(ids, copies=copies, out=out)
        else:
            from .exl3_mm import embed

            out = embed(ids, w.embed[0], w.cfg.hidden, copies, out)
    else:
        out = glue.embed(ids, *w.embed, w.cfg.hidden, copies=copies, out=out)
    residual = getattr(w, "edit", None) if edit else None
    if residual is not None:
        residual(out.view(-1, w.cfg.hidden))
    return out


def _hc_writeback(b, h, hout, pss, streams, mode, branch=None, inject=None, y=None, wts=None):
    # No CUDA capture/capability query on the hot path: the existing execution
    # owner publishes graph policy, and split is the captured-forward boundary.
    prepared = getattr(b, 'hc_writeback', None)
    if prepared is not None and b.owner_graph_family == 'uncaptured':
        graph_only = getattr(b, 'hc_writeback_graph_only', False)
        if getattr(b, 'hc_writeback_target_eager', False):
            allowed = (not b.prefill and ((b.owner_role == 'decode' and b.split is None)
                or (graph_only and b.split is not None and getattr(b, 'exact_graph_handoffs', False))))
        elif graph_only:
            allowed = (not b.prefill and b.split is not None and getattr(b, 'exact_graph_handoffs', False))
        else:
            allowed = b.split is None
        if allowed and prepared.run(h, hout, pss, streams, mode, branch, inject, y, wts):
            return
    return _family(b).hc_writeback(h, hout, pss, streams, mode, branch=branch, inject=inject, y=y, wts=wts)


def hc_block(hc: HC, b: Buffers, R: int, eps: float, streams: int, low: int, mode: int, inject_prev,
             inject_out, h: torch.Tensor, branch=None, y=None, wts=None) -> None:
    """Write the pending branch back into the streams h (in place), then the hyper-connection's read-out: b.mixed [R, D] (+ group sums), and its inject gates into ``inject_out``."""

    if b.prefill and R > FUSED_ROWS and isinstance(hc.down, qmm.Q4):
        fused = _hc_fuser(h.device)
        if fused is not None:
            fused(h[:R], b.pss[:R], hc.scale, b.normed[:R], b.xs_normed[:R], streams, eps, mode,
                  branch=branch, inject=inject_prev, y=y, wts=wts)
            _readout_plain(hc, b, h, R, eps, streams, low, inject_out[:R] if hc.inject else None, normed=True)
            return
    _hc_writeback(b, h[:R], h[:R], b.pss[:R], streams, mode, branch=branch, inject=inject_prev, y=y, wts=wts)
    _readout(hc, b, h, R, eps, streams, low, inject_out[:R] if hc.inject else None)


# prompt chunks of more rows take the fused write-back and norm (``hc_check.fuser``) when it is enabled; every decode
# window takes the separate read-out kernels: on dev-01 (sm_120) they ran faster than a fused down/up read-out at
# 1-20 rows, with the same bits
FUSED_ROWS = 16


def _readout(hc: HC, b: Buffers, h: torch.Tensor, R: int, eps: float, streams: int, low: int, inject) -> None:
    """normed streams -> down -> SiLU / inject -> up -> mix: b.mixed [R, D] and its group sums."""

    if getattr(hc.down, "kernel", "qmm") == "b16":     # an NVFP4 checkpoint: the same steps, bf16 kernels
        _readout_b16(hc, b, h, R, eps, streams, low, inject)
    else:
        _readout_plain(hc, b, h, R, eps, streams, low, inject)


def _readout_b16(hc: HC, b: Buffers, h: torch.Tensor, R: int, eps: float, streams: int, low: int, inject) -> None:
    """The read-out on the bf16 kernels: norm, down, activation and inject gates, up, the mix; same bits per row."""

    _family(b).hc_normed(h[:R], b.pss[:R], hc.scale, b.normed[:R], b.xs_normed[:R], streams, eps)
    got = bf16.matmul(b.normed[:R], hc.down.b, out=torch.empty((R, hc.down.n), dtype=torch.float32,
                                                               device=h.device), f32=True)
    _family(b).hc_act(got, b.act[:R], b.xs_act[:R], inject, streams, low)
    _mm(b.act[:R], hc.up, b.xs_act[:R], b.up[:R], b)
    _family(b).hc_mix(b.up[:R], b.normed[:R], b.mixed[:R], b.xs_mixed[:R], streams)


def _readout_plain(hc: HC, b: Buffers, h: torch.Tensor, R: int, eps: float, streams: int, low: int, inject,
                   normed: bool = False) -> None:
    """The norm, the down projection with SiLU and the inject gates, the up projection, the mix: separate kernels."""

    if b.hc_plans is not None and b.hc_plans.enabled:
        handled = b.hc_plans(hc, h, R, eps, streams, low, inject, normed=normed)
        if handled is not False:  # Legacy F16 plans return None after handling.
            return
    if not normed:
        _family(b).hc_normed(h[:R], b.pss[:R], hc.scale, b.normed[:R], b.xs_normed[:R], streams, eps)
    _down_act(hc, b, R, streams, low, inject)
    if b.prefill and R >= 512 and streams == 4 and low == 320 and isinstance(hc.up, qmm.Q4) and hc.up.n == 10240:
        upmix = _hc_fuser(h.device, upmix=True)
        if upmix is not None:
            upmix(b.act[:R], hc.up, b.normed[:R], b.mixed[:R], b.xs_mixed[:R], streams)
            return
    _mm(b.act[:R], hc.prefill_up if b.prefill and hc.prefill_up is not None else hc.up,
        b.xs_act[:R], b.up[:R], b)
    _family(b).hc_mix(b.up[:R], b.normed[:R], b.mixed[:R], b.xs_mixed[:R], streams)


def _down_act(hc: HC, b: Buffers, R: int, streams: int, low: int, inject) -> None:
    """A hyper-connection's down projection, then SiLU and the inject gates: b.act, b.xs_act (and ``inject``). With a split K the slice sum is fused into the activation kernel (the same bits as reduce, then act)."""

    out = b.dn[:R] if hc.down.n == b.dn.shape[1] else b.dn_mix[:R]
    dense = getattr(b, "dense_linears", None)
    got = None
    if dense is not None:
        got = (dense.matmul(b.normed[:R], hc.down, out) if b.prefill
               else dense.partials(hc.down, b.normed[:R]))
    if got is None:
        if isinstance(hc.down, qmm.Q4):
            got = _mm(b.normed[:R], hc.prefill_down if b.prefill and hc.prefill_down is not None else hc.down,
                      b.xs_normed[:R], out, b, reduce=False)
        elif b.prefill:                               # an EXL3 pack's fp16 matrix: summed slices, any row count
            got = hc.down(b.normed[:R], out)
        else:
            prepared = getattr(b, "padded_linears", None)
            got = None if prepared is None else prepared.partials(hc.down, b.normed[:R])
            if got is None:
                got = hc.down.partials(b.normed[:R])  # fp32 slices [SK, R, N] summed in order
    if got.dim() == 3:
        _family(b).hc_reduce_act(got, b.act[:R], b.xs_act[:R], inject, streams, low)
    else:
        _family(b).hc_act(got, b.act[:R], b.xs_act[:R], inject, streams, low)


Seg = tuple[State, int, int]     # a stream's committed state and its rows [a0, a1) of the window


@dataclass
class Cut:
    """A kept point ``row`` rows into the prompt piece at buffer row ``at``: its DeltaNet states and conv windows."""

    row: int
    at: int = 0
    rec: torch.Tensor | None = None          # [linear layers, heads, dv, dk], filled layer by layer
    conv: torch.Tensor | None = None         # [linear layers, taps, channels]


def gdn_block(layer: LayerW, w: Weights, segs: Sequence[Seg], b: Buffers, R: int, cuts: Sequence[Cut] = (),
              edit=None):
    c = w.cfg
    g = layer.gdn
    li = segs[0][0].lin_index[layer.index]
    if b.prefill:
        _mm(b.mixed[:R], g.proj, b.xs_mixed[:R], b.proj[0, :R], b)
        at: dict[int, list[Cut]] = {}
        for cut in sorted(cuts, key=lambda cut: cut.row):
            at.setdefault(cut.at, []).append(cut)
        for st, a0, a1 in segs:
            _prefill_chain(g, st, li, b, a0, a1, c, at.get(a0, ()))
        return _out_proj(w, b, b.gout[:R], g.out, b.gxs[:R], R, edit)
    _mm(b.mixed[:R], g.proj, b.xs_mixed[:R], b.proj[li, :R], b)
    operands = getattr(b, 'gdn_capture_operands', None)
    value8 = getattr(b, 'gdn_value8_capture', None)
    if b.split is not None and getattr(b, 'exact_graph_handoffs', False) and value8 is not None:
        if (g.a_log is None) == (g.a_neg is None):
            raise ValueError('GDN requires exactly one declared decay representation')
        value8[li].chain_prepared(g.conv, g.a_log if g.a_neg is None else g.a_neg,
            g.dt_bias, g.norm, c.eps, negative_decay=g.a_neg is not None)
    elif b.split is not None and getattr(b, 'exact_graph_handoffs', False) and operands is not None:
        from tensorfold.cuda.sm70.gdn_native import batch_chain_prepared

        if (g.a_log is None) == (g.a_neg is None):
            raise ValueError('GDN requires exactly one declared decay representation')
        # The exact owner validated these fixed descriptor views on its actor
        # stream before capture. Submission reads their live GPU contents; no
        # State/frame/stream-dependent Python operation belongs in this piece.
        batch_chain_prepared(b.proj[li, :R], g.conv, g.a_log if g.a_neg is None else g.a_neg,
            g.dt_bias, g.norm, c.eps, operands[li], b.gout[:R], b.gxs[:R], negative_decay=g.a_neg is not None)
    elif b.split is not None and getattr(b, "exact_graph_handoffs", False):
        b.split(("gdn_chain", layer, R))
    else:
        gdn_chain(layer, w, segs, b, R)
    return _out_proj(w, b, b.gout[:R], g.out, b.gxs[:R], R, edit)


def gdn_chain(layer: LayerW, w: Weights, segs: Sequence[Seg], b: Buffers, R: int) -> None:
    """The original recurrent chain, on this frame's live State pointers."""
    c, g = w.cfg, layer.gdn
    li = segs[0][0].lin_index[layer.index]
    tables = getattr(b, "gdn_tables", None)           # a concurrent round: every stream in one launch a step
    if tables is not None and b.h.dtype == torch.float16:
        from tensorfold.cuda.sm70.gdn_native import batch_chain

        if (g.a_log is None) == (g.a_neg is None):
            raise ValueError("GDN requires exactly one declared decay representation")
        batch_chain(b.proj[li, :R], g.conv, g.a_log if g.a_neg is None else g.a_neg,
                    g.dt_bias, g.norm, c.eps, tables, li, b.gout[:R], b.gxs[:R], negative_decay=g.a_neg is not None)
        return
    if tables is not None and b.h.dtype != torch.float16:
        gdn_multi.block(g, li, tables, b.proj[li, :R], c.eps, b.gout[:R], b.gxs[:R], c.nk)
        return
    for st, a0, a1 in segs:
        cur = st.cur[li]
        gdn_mod.chain(b.proj[li, a0:a1], st.conv[li], g.conv, st.rec[cur, li], g.a_log, g.dt_bias, g.norm, c.eps,
                      a1 - a0, st.scratch[li], st.rec[1 - cur, li], b.gout[a0:a1], b.gxs[a0:a1], a_neg=g.a_neg)


def _prefill_chain(g, st: State, li: int, b: Buffers, a0: int, a1: int, c, cuts: Sequence[Cut] = ()) -> None:
    """A prompt chunk's DeltaNet; the layer commits at once (a chunk keeps every row). Each kept point (rows strictly
    inside, ascending) splits the chain: the rows before it, its state copied out, then on from it."""

    n, p, cur = a1 - a0, b.proj[0, a0:a1], st.cur[li]
    g3 = getattr(b,'g3_prefill_owner',None)
    if g3 is not None:
        frame = getattr(b,'g3_target_frame',None)
        if frame is None or p.dtype != torch.float16:
            raise RuntimeError('selected G3 requires its explicit accepted-target-prefill frame')
        g3.submit(frame,g,st,li,b,a0,a1,c)
        return
    if p.dtype == torch.float16:
        start = 0
        for cut in (*cuts, None):
            end = n if cut is None else cut.row
            conv = st.conv[li].clone()
            if start:
                shift_windows(conv[None], p[None, :start], start, c.conv_dim, family=getattr(b, "native_family", None))
            gdn_mod.chain(p[start:end], conv, g.conv, st.rec[cur, li], g.a_log, g.dt_bias, g.norm, c.eps,
                          end - start, b.prefill_gdn_scratch, st.rec[1 - cur, li], b.gout[a0 + start:a0 + end],
                          b.gxs[a0 + start:a0 + end], a_neg=g.a_neg)
            cur = 1 - cur
            if cut is not None:
                if cut.rec is None:
                    cut.rec, cut.conv = torch.empty_like(st.rec[0]), torch.empty_like(st.conv)
                cut.rec[li].copy_(st.rec[cur, li])
                cut.conv[li].copy_(st.conv[li])
                shift_windows(cut.conv[li:li + 1], p[None, :end], end, c.conv_dim, family=getattr(b, "native_family", None))
            start = end
        st.cur[li] = cur
        shift_windows(st.conv[li:li + 1], p[None], n, c.conv_dim, family=getattr(b, "native_family", None))
        return
    b.conv_ptr.fill_(st.conv[li].data_ptr())
    q, k, v, gt, beta = gdn_io.front(p, b.conv_ptr, b.sid[:n], b.windows[:n], g.conv, g.a_log, g.dt_bias, c.nk)
    start = 0
    for cut in (*cuts, None):                    # the launches alternate the state's two buffers
        end = n if cut is None else cut.row
        y = shared_gdn.chain(q[start:end], k[start:end], v[start:end], gt[start:end], beta[start:end],
                             st.rec[cur, li], st.rec[1 - cur, li])
        gdn_io.back(y, p[start:end], g.norm, c.eps, b.gout[a0 + start:a0 + end], b.gxs[a0 + start:a0 + end])
        cur = 1 - cur
        if cut is not None:
            if cut.rec is None:
                cut.rec, cut.conv = torch.empty_like(st.rec[0]), torch.empty_like(st.conv)
            cut.rec[li].copy_(st.rec[cur, li])
            cut.conv[li].copy_(st.conv[li])
            shift_windows(cut.conv[li:li + 1], b.proj[0:1, a0:a0 + end], end, c.conv_dim, family=getattr(b, "native_family", None))
            start = end
    st.cur[li] = cur
    shift_windows(st.conv[li:li + 1], b.proj[0:1, a0:a1], n, c.conv_dim, family=getattr(b, "native_family", None))


def _out_proj(w: Weights, b: Buffers, x: torch.Tensor, q: qmm.Q4, xs: torch.Tensor, R: int, edit=None):
    """A block's output projection: (1, bf16 branch) on one GPU; (3, gathered fp32 partials) across ranks.
    ``edit`` (a residual edit or None) projects the branch, rank partials or K slices before they are summed."""

    if getattr(q, "kernel", "qmm") in ("gguf", "sm70_dense") and w.comm is not None:
        _mm(x, q, xs, b.part_branch[:R], b)
        if edit is not None:
            edit(b.part_branch[:R])
        return 3, _gather(w, b, b.part_branch, b.g_branch, R)
    if not isinstance(q, qmm.Q4):      # an NVFP4 checkpoint's BF16 face, or an EXL3 pack (one GPU): the bf16 branch
        got = _mm(x, q, xs, b.branch[:R], b)
        if edit is not None:
            edit(got)
        return 1, got
    if w.comm is None:
        got = _mm(x, q, xs, b.branch[:R], b, reduce=False)
        if edit is not None:
            edit(got)
        if got.dim() == 3:
            return 4, got            # K slices: the write-back sums them in order (the bits of reduce, then round)
        return 1, got
    _mm(x, q, xs, b.part_branch[:R], b)
    if edit is not None:
        edit(b.part_branch[:R])
    return 3, _gather(w, b, b.part_branch, b.g_branch, R)


def _caches(layer: LayerW, st: State, mtp: bool) -> tuple:
    """The layer's caches and committed length (on the device and on the host)."""

    if mtp:
        return st.mtp_kc, st.mtp_ikc, st.mtp_pooled, st.mtp_pos, st.mtp_len
    ai = st.att_index[layer.index]
    return st.kc[ai], st.ikc[ai], st.pooled[ai], st.pos_dev, st.pos


def attn_block(layer: LayerW, w: Weights, segs: Sequence[Seg], b: Buffers, R: int, mtp: bool,
               context: int | None = None, edit=None):
    """Attention over each stream's own caches; ``context`` bounds the launches (a graph's bucket)."""

    c = w.cfg
    a = layer.attn
    _mm(b.mixed[:R], a.proj, b.xs_mixed[:R], b.pa[:R], b)
    scale = c.head_dim ** -0.5
    rope_scale = c.rope_attention_factor
    sections = getattr(c, "mrope_section", (11, 11, 10))
    inv_freq = w.inv_freq
    if getattr(w, "positions", None) is not None:
        from ..position_profile import position_for

        position = position_for(w, mtp=mtp)
        inv_freq, rope_scale, sections = position.inv_freq, position.amplitude, position.sections
    if getattr(b, "history_owner", None) is not None:
        from .history_owner import attention_layer

        if b.split is not None and getattr(b, "owner_round_capture", False):
            # Round capture: State operands come from the owner's round tables,
            # published once per replay by OwnerBuffers.stage_round.
            from .history_owner import captured_attention_layer

            o = captured_attention_layer(layer, w, len(segs), b, R)
        elif b.split is not None:
            # The packed-history owner validates the current issued coordinates
            # and live State bounds between graph pieces. No padded row or
            # captured host position may stand in for this handoff.
            b.split(("owner_attention", layer, R, mtp))
            o = b.attn_o[:R]
        else:
            o = attention_layer(layer, w, segs, b, R, mtp=mtp)
        _family(b).attn_gate(o, b.pa[:R], b.gated[:R], b.xs_gated[:R], q_heads=c.heads, head_dim=c.head_dim)
        return _out_proj(w, b, b.gated[:R], a.o, b.xs_gated[:R], R, edit)
    step = None if b.prefill or b.h.dtype == torch.float16 else getattr(b, "attn_step", None)
    if step is not None:
        o = attn_multi.layer(layer, w, b, step, scale)
        _family(b).attn_gate(o[:R], b.pa[:R], b.gated[:R], b.xs_gated[:R], q_heads=c.heads, head_dim=c.head_dim)
        return _out_proj(w, b, b.gated[:R], a.o, b.xs_gated[:R], R, edit)
    for st, a0, a1 in segs:
        cache, ikc, pooled, pos, host_pos = _caches(layer, st, mtp)
        history = {}
        if getattr(st, "indexer_history_owner", None) is not None:
            if not b.attn.qsa:
                raise ValueError("RAM indexer history requires Flash Next pooled sparse attention")
            history = {"history_kind": "prefill" if b.prefill else "decode",
                       "history_capacity": cache.capacity}
        keys = context if context is not None else host_pos + a1 - a0
        rope = st.image_positions
        length = 0 if rope is None else rope.shape[0]
        delta = st.rope_delta_dev if rope is not None or st.rope_delta else None
        glue.attn_prep(b.pa[a0:a1], pos, a.q_scale, a.k_scale, a.iq_scale, inv_freq, b.q[a0:], cache.k, cache.v,
                       b.iq[a0:], ikc, c.eps, q_heads=c.heads, kv_heads=c.kv_heads, head_dim=c.head_dim,
                       index_heads=c.index_heads, index_dim=c.index_dim, ks=cache.ks, vs=cache.vs,
                       k_bits=st.kv_key_bits, k_codec=st.kv_key_codec,
                       v_bits=st.kv_value_bits, v_codec=st.kv_value_codec,
                       status=st.kv_status, layer=layer.index,
                       valid_rows=getattr(st, "graph_rows", None), independent_rows=not b.prefill,
                       rope=rope, delta=delta, length=length, sections=sections, rope_scale=rope_scale,
                       centroids=b.attn.centroids, thresholds=b.attn.thresholds, **history)
        pool_history = ({**history, "status": st.kv_status, "layer": layer.index,
                         "valid_rows": getattr(st, "graph_rows", None)} if history else {})
        if b.prefill:
            if b.attn.qsa:
                attn_mod.qsa_pool(ikc, pooled, pos, a.ik_scale, inv_freq, c.eps, b.attn, a1 - a0, rope=rope,
                                  delta=delta, length=length, sections=sections, rope_scale=rope_scale,
                                  **pool_history)
            for r0 in range(a0, a1, ATT_ROWS):
                n = min(ATT_ROWS, a1 - r0)
                b.pos_blk.fill_(host_pos + r0 - a0)
                ends = host_pos + r0 - a0 + n
                if b.attn.qsa:
                    attn_mod.qsa_rows(b.iq[r0:r0 + n], pooled, b.pos_blk, b.attn, n, context=ends,
                                      status=st.kv_status, layer=layer.index, prompt=True)
                attn_mod.attention(b.q[r0:r0 + n], cache.k, cache.v, b.pos_blk, b.attn, n, scale,
                                   out=b.attn_o[r0:r0 + n], context=ends, ks=cache.ks, vs=cache.vs,
                                   k_bits=st.kv_key_bits, k_codec=st.kv_key_codec,
                                   v_bits=st.kv_value_bits, v_codec=st.kv_value_codec, rotor_lookup=b.rotor_lookup,
                                   prompt=True)
            continue
        if b.attn.qsa:
            attn_mod.qsa_select(b.iq[a0:a1], ikc, pooled, pos, a.ik_scale, inv_freq, c.eps, b.attn, a1 - a0,
                                context=keys, rope=rope, delta=delta, length=length, sections=sections,
                                rope_scale=rope_scale,
                                **(pool_history or {"status": st.kv_status, "layer": layer.index}))
        # Unqualified decode windows use the original Torch operator at each
        # query's actual end. Padded keys must not select a different GEMM tree.
        if b.h.dtype == torch.float16 and getattr(st, "graph_rows", None) is None:
            from tensorfold.cuda.sm70.attention_qualification import active, allows

            if active() and not allows(w, [host_pos], a1-a0, keys):
                from copy import copy
                from tensorfold.cuda.sm70 import family_ops as half_ops

                for row in range(a1-a0):
                    view = copy(b.attn)
                    view.ids = b.attn.ids[row:row+1]
                    view.nk = b.attn.nk[row:row+1]
                    view.sparse = b.attn.sparse[row:row+1]
                    row_pos = pos if row == 0 else pos + row
                    half_ops.attention(b.q[a0+row:a0+row+1], cache.k, cache.v, row_pos,
                                       view, 1, scale, out=b.attn_o[a0+row:a0+row+1],
                                       context=host_pos+row+1, ks=cache.ks, vs=cache.vs,
                                       k_bits=st.kv_key_bits, k_codec=st.kv_key_codec,
                                       v_bits=st.kv_value_bits, v_codec=st.kv_value_codec,
                                       rotor_lookup=b.rotor_lookup, _native_allowed=False)
                o = b.attn_o[a0:a1]
                continue
        o = attn_mod.attention(b.q[a0:a1], cache.k, cache.v, pos, b.attn, a1 - a0, scale, context=keys,
                               ks=cache.ks, vs=cache.vs, k_bits=st.kv_key_bits, k_codec=st.kv_key_codec,
                               v_bits=st.kv_value_bits, v_codec=st.kv_value_codec, rotor_lookup=b.rotor_lookup)
        if len(segs) > 1:                       # the scratch output is the next stream's too
            b.attn_o[a0:a1].copy_(o[:a1 - a0])
    o = b.attn_o if b.prefill or len(segs) > 1 else o
    _family(b).attn_gate(o[:R], b.pa[:R], b.gated[:R], b.xs_gated[:R], q_heads=c.heads, head_dim=c.head_dim)
    return _out_proj(w, b, b.gated[:R], a.o, b.xs_gated[:R], R, edit)


def ple_block(layer: LayerW, w: Weights, segs: Sequence[Seg], b: Buffers, R: int, edit=None) -> None:
    """h += the n-gram embedding branch, each stream through its own conv tail (rows staged by ``stage``)."""

    c = w.cfg
    p = layer.ple
    assert p is not None                             # ple_block only runs on a layer that carries one
    if w.x3 is not None:                              # an EXL3 pack: the rows' codec, fp16 key/value weights
        from .exl3_mm import ple_rows

        emb = ple_rows(R, w.x3.ple_dev, p.table.head_bias, p.ngram.heads, p.ngram.dims, p.table.bits,
                       w.x3.ple_emb[:R])
        _mm(emb, p.key, None, b.ple_keys[:R], b)
        _mm(emb, p.value, None, b.ple_vals[:R], b)
    elif getattr(p.table, "iq4nl_rows", False):       # a GGUF table's packed IQ4_NL rows, decoded here
        _family(b).ple_embed_iq4nl(R, b.ple_q, p.ngram.heads, p.ngram.dims, b.ple_emb[:R], b.xs_ple[:R],
                                   scale=p.table.weight_scale)
        _mm(b.ple_emb[:R], p.key, b.xs_ple[:R], b.ple_keys[:R], b)
        _mm(b.ple_emb[:R], p.value, b.xs_ple[:R], b.ple_vals[:R], b)
    elif getattr(p.table, "bits", 4) == 16:           # the published revision's rows: bf16, nothing to unpack
        _family(b).ple_embed_bf16(R, b.ple_v, p.ngram.heads, p.ngram.dims, b.ple_emb[:R], b.xs_ple[:R],
                            scale=getattr(p.table, "weight_scale", 1.0))
        _mm(b.ple_emb[:R], p.key, b.xs_ple[:R], b.ple_keys[:R], b)
        _mm(b.ple_emb[:R], p.value, b.xs_ple[:R], b.ple_vals[:R], b)
    else:
        glue.ple_embed(R, b.ple_w, b.ple_s, b.ple_b, p.ngram.heads, p.ngram.dims, b.ple_emb[:R], b.xs_ple[:R],
                       scale=getattr(p.table, "weight_scale", 1.0))
        _mm(b.ple_emb[:R], p.key, b.xs_ple[:R], b.ple_keys[:R], b)
        _mm(b.ple_emb[:R], p.value, b.xs_ple[:R], b.ple_vals[:R], b)
    if edit is not None:                              # the value projection is a residual writer
        edit(b.ple_vals[:R])
    _family(b).ple_gate(b.ple_keys[:R], b.ple_vals[:R], b.h[:R], p.norm_key, p.norm_query, b.ple_gated[:R],
                  b.ple_pss[:R], c.eps, c.streams, valid_rows=getattr(b, "graph_rows", None),
                  independent_rows=not b.prefill)
    if b.split is not None:                           # a captured forward: each stream's tail runs between pieces
        b.split(("ple_conv", layer))
    else:
        ple_conv_streams(layer, w, segs, b)


def ple_conv_streams(layer: LayerW, w: Weights, segs: Sequence[Seg], b: Buffers) -> None:
    """Each stream's n-gram conv over its own tail (a pointer of its State, so one launch a stream)."""

    c, p = w.cfg, layer.ple
    for st, a0, a1 in segs:
        _family(b).ple_conv(b.ple_gated[a0:a1], b.ple_pss[a0:a1], p.norm_conv, st.ple_tail, p.conv, b.h[a0:a1],
                      b.h[a0:a1], b.ple_nrow[a0:a1], c.eps, c.streams, c.ngram_size)


def stage_ple_rows(p, b: Buffers, ids: np.ndarray, at: int = 0) -> None:
    """Copy the rows' n-gram table entries (host memory map) to the GPU buffers, from staging row ``at``."""

    if getattr(p.table, "iq4nl_rows", False):              # packed IQ4_NL rows: the forward decodes them
        packed = p.table.gather(ids)
        rows = slice(at, at + packed.shape[0])
        b.ple_hq[rows].numpy()[:] = packed
        b.ple_q[rows].copy_(b.ple_hq[rows], non_blocking=True)
        return
    if getattr(p.table, "bits", 4) == 16:                  # a bf16 table: the rows go over as they are
        values = p.table.gather(ids)
        if b.ple_hv.dtype == torch.float16:
            values = np.asarray(values, dtype=np.float16).reshape(-1, b.ple_hv.shape[1])
        rows = slice(at, at + values.shape[0])
        b.ple_hv[rows].view(torch.int16).numpy()[:] = values.view(np.int16)
        b.ple_v[rows].copy_(b.ple_hv[rows], non_blocking=True)
        return
    words, scales, biases = p.table.gather(ids)
    n = words.shape[0]
    rows = slice(at, at + n)
    b.ple_hw[rows].numpy()[:] = words.view(np.int32)
    b.ple_hs[rows].numpy()[:] = scales.view(np.int16)
    b.ple_hb[rows].numpy()[:] = biases.view(np.int16)
    b.ple_w[rows].copy_(b.ple_hw[rows], non_blocking=True)
    b.ple_s[rows].copy_(b.ple_hs[rows].view(torch.bfloat16), non_blocking=True)
    b.ple_b[rows].copy_(b.ple_hb[rows].view(torch.bfloat16), non_blocking=True)


def _moe_pending(w: Weights, b: Buffers, y: torch.Tensor, wts: torch.Tensor, R: int, edit) -> tuple:
    """The MoE's pending write-back from its slots: (2, slots, weights) on one GPU, (3, gathered fp32 partials, None)
    across ranks. ``edit`` projects every slot, or this rank's partial before the reduction."""

    if w.comm is None:
        if edit is not None:
            edit(y)
        return 2, y, wts
    _family(b).moe_partial(y, wts, b.part_moe, R)
    if edit is not None:
        edit(b.part_moe[:R])
    return 3, _gather(w, b, b.part_moe, b.g_moe, R), None


def moe_block(layer: LayerW, w: Weights, b: Buffers, R: int, edit=None) -> tuple:
    """Routed experts + the shared expert. Returns the pending write-back: (2, slots y, weights) on one GPU, (3, gathered fp32 partials, None) across ranks."""

    m = layer.moe
    if getattr(m.experts, "kernel", "qmm") in ("gguf", "sm70_dense"):
        buf = b.moe
        moe_mod.router(b.mixed[:R], m.router, buf.logits[:R], independent_rows=not b.prefill)
        moe_mod.select_rows(buf.logits[:R], buf, w.cfg.top_k, w.cfg.experts)
        owned = getattr(b, "owned_experts", None)
        if w.meta.get("owned_expert_plan") is not None:
            if owned is None:
                raise ValueError("exclusive owned expert execution lacks its admitted arena")
            owned.execute(m.experts, b.mixed[:R], buf.pick[:R], buf.y[:R])
        else:
            execute = m.experts.forward
            if b.prefill:
                execute = getattr(m.experts, "forward_prefill", execute)
            execute(b.mixed[:R], buf.pick[:R], out=buf.y[:R])
        return _moe_pending(w, b, buf.y[:R], buf.wts[:R], R, edit)
    if getattr(m.experts, "kernel", "qmm") == "expert_parallel":
        buf = b.moe
        moe_mod.router(b.mixed[:R], m.router, buf.logits[:R])
        moe_mod.select_rows(buf.logits[:R], buf, w.cfg.top_k, w.cfg.experts)
        m.experts.session.run(m.experts, b.mixed[:R], buf.pick[:R], buf.y[:R], prefill=buf.plan.prefill)
        if edit is not None:
            edit(buf.y[:R])
        return 2, buf.y[:R], buf.wts[:R]
    if getattr(m.experts, "kernel", "qmm") == "nvfp4":      # an NVFP4 checkpoint: the FP4 experts
        buf = b.moe
        nvfp4_moe.moe(b.mixed[:R], b.xs_mixed[:R], m.router, m.experts, buf, _MoECfg(w.cfg))
    elif w.x3 is not None:                              # an EXL3 pack: each expert at its own width, one GPU
        mode, y, wts = _exl3_moe(m, w, b, R)
        if edit is not None:
            edit(y)
        return mode, y, wts
    elif isinstance(m.experts, CachedExperts):
        buf = _cached_moe(b.mixed[:R], m, b.moe, w.cfg.top_k, w.cfg.experts)
    else:
        buf = moe_mod.moe(b.mixed[:R], m.router, m.experts, b.moe, w.cfg.top_k, w.cfg.experts)
    return _moe_pending(w, b, buf.y[:R], buf.wts[:R], R, edit)


def _cached_moe(x: torch.Tensor, m, buf, top_k: int, experts: int):
    """Run every logical pair with its native kernel, in bounded resident item windows."""

    rows = x.shape[0]
    moe_mod.router(x, m.router, buf.logits[:rows])
    moe_mod.select(buf.logits[:rows], buf, top_k, experts)
    scratch = getattr(buf, "expert_window", None)
    if scratch is None:
        scratch = buf.expert_window = ExpertWindow(buf.plan)
    items = scratch.read(buf.plan)
    cached = m.experts
    at = 0
    while at < items.shape[0]:
        end, ids, seen = at, [], set()
        while end < items.shape[0]:
            expert = int(items[end, 0])
            if expert not in seen:
                if len(ids) == cached.capacity:
                    break
                ids.append(expert)
                seen.add(expert)
            end += 1
        with cached.lease(ids) as (hot, mapping):
            window = scratch.stage(items[at:end], mapping, cached.capacity)
            grouped.gate_up(x, hot, window, buf.act.view(-1, hot.width), rows)
            grouped.down(buf.act.view(-1, hot.width), hot, window, buf.y.view(-1, hot.dims), rows)
        at = end
    return buf


def _exl3_moe(m, w: Weights, b: Buffers, R: int) -> tuple:
    """Routed and shared experts on the grouped EXL3 kernel in windows (rows are independent); prompts keep bf16 slots."""

    from tensorfold.cuda.exl3.experts import routed
    from tensorfold.cuda.exl3.host_experts import CachedExl3Experts, routed_cached

    from .exl3_pack import MOE_WINDOW

    buf = b.moe
    moe_mod.router(b.mixed[:R], m.router, buf.logits[:R])
    moe_mod.select_rows(buf.logits[:R], buf, w.cfg.top_k, w.cfg.experts)
    call = routed_cached if isinstance(m.experts, CachedExl3Experts) else None
    if not b.prefill and R <= MOE_WINDOW:
        y = (call(b.mixed[:R], buf.pick[:R], m.experts, w.x3.moe, R) if call is not None else
             routed(b.mixed[:R], buf.pick[:R], None, m.experts, w.x3.moe, None, R))
        return 2, y.view(R, buf.slots, -1), buf.wts[:R]
    for r0 in range(0, R, MOE_WINDOW):
        n = min(MOE_WINDOW, R - r0)
        y = (call(b.mixed[r0:r0 + n], buf.pick[r0:r0 + n], m.experts, w.x3.moe, n) if call is not None else
             routed(b.mixed[r0:r0 + n], buf.pick[r0:r0 + n], None, m.experts, w.x3.moe, None, n))
        buf.y[r0:r0 + n].copy_(y.view(n, buf.slots, -1))
    return 2, buf.y[:R], buf.wts[:R]


def _writeback(h: torch.Tensor, b: Buffers, R: int, c, pending, *, pss=None) -> None:
    """Apply a pending branch to the streams (in place), no read-out."""

    mode, a, wts, inj = pending
    pss = b.pss[:R] if pss is None else pss
    if mode == 2:
        _hc_writeback(b, h[:R], h[:R], pss, c.streams, 2, inject=inj[:R], y=a, wts=wts)
    else:
        _hc_writeback(b, h[:R], h[:R], pss, c.streams, mode, branch=a, inject=inj[:R])


def _pre_moe(layer: LayerW, w: Weights, segs: Sequence[Seg], b: Buffers, R: int, pending, *, mtp: bool = False,
             context: int | None = None, cuts: Sequence[Cut] = ()) -> None:
    """A decoder layer up to its experts' input b.mixed[:R]: the n-gram branch, the mixer and both hyper-connections."""

    c = w.cfg
    h = b.h
    edit = None if mtp else getattr(w, "edit", None)     # the MTP head's own layer is no edit site
    if layer.ple is not None:
        if b.split is not None:                      # a captured forward: the late n-gram rows go between pieces
            b.split(("ple_stage", layer))
        elif b.ple_late is not None:                 # the window's n-gram rows (stage(late=True)): read, copied
            stage_late(w, b)
        if pending is not None:
            _writeback(h, b, R, c, pending)
            pending = None
        ple_block(layer, w, segs, b, R, edit)
    if pending is None:
        hc_block(layer.attn_hc, b, R, c.eps, c.streams, c.low, 0, None, b.inj_a, h)
    else:
        mode, a, wts, inj = pending
        if mode == 2:
            hc_block(layer.attn_hc, b, R, c.eps, c.streams, c.low, 2, inj[:R], b.inj_a, h, y=a, wts=wts)
        else:
            hc_block(layer.attn_hc, b, R, c.eps, c.streams, c.low, mode, inj[:R], b.inj_a, h, branch=a)
    tap = None if mtp else getattr(b, "dflash2_capture", None)
    if tap is not None:
        tap.attention_mix(layer.index, b.mixed)
    if layer.linear:
        mode, branch = gdn_block(layer, w, segs, b, R, cuts, edit)
    else:
        mode, branch = attn_block(layer, w, segs, b, R, mtp, context, edit)
    hc_block(layer.mlp_hc, b, R, c.eps, c.streams, c.low, mode, b.inj_a[:R], b.inj_m, h, branch=branch)


def layer_forward(layer: LayerW, w: Weights, segs: Sequence[Seg], b: Buffers, R: int, pending, *,
                  mtp: bool = False, context: int | None = None, cuts: Sequence[Cut] = ()):
    """One decoder layer on b.h[:R]; ``pending`` = the previous MoE's (mode, branch, weights, inject) or None. Returns the new pending write-back."""

    _pre_moe(layer, w, segs, b, R, pending, mtp=mtp, context=context, cuts=cuts)
    moe_mode, a, wts = moe_block(layer, w, b, R, None if mtp else getattr(w, "edit", None))
    return (moe_mode, a, wts, b.inj_m)


def finish(w: Weights, mixer: HC, b: Buffers, R: int, pending, logits: bool = True,
           ends: Sequence[int] = ()) -> torch.Tensor | None:
    """The last write-back, mixer and head; a prompt pass heads only its ``ends`` rows."""

    c = w.cfg
    b.streams[:R].copy_(b.h[:R])
    _writeback(b.streams, b, R, c, pending)
    if b.prefill and mixer is w.mixer and getattr(b, "score_rows", None):
        plan, b.score_rows = b.score_rows, None           # one pass's plan, consumed by its one head
        _score_rows(w, mixer, b, R, plan)
    if b.prefill:
        if len(ends) > 1:
            at = torch.tensor(list(ends), dtype=torch.long, device=b.pss.device)
            b.pss[:len(ends)].copy_(b.pss.index_select(0, at))
            rows = b.streams.index_select(0, at)
        else:
            last = ends[0] if ends else R - 1
            b.pss[0].copy_(b.pss[last])
            rows = b.streams[last:last + 1]
        R = max(1, len(ends))
        _readout(mixer, b, rows, R, c.eps, c.streams, c.low, None)
    else:
        _readout(mixer, b, b.streams, R, c.eps, c.streams, c.low, None)
    if not logits:
        return None
    out = _mm(b.mixed[:R], w.head, b.xs_mixed[:R], b.logits[:R], b)
    if w.comm is not None and getattr(w, "dflash2", None) is None:
        candidates(w, b, out, R, offset=int(w.meta["vocab_offset"]))
    return out


def _score_rows(w: Weights, mixer: HC, b: Buffers, R: int, plan) -> None:
    """Private teacher-forced scoring of prompt rows (``teacher_scoring``), before the ends path reuses pss/logits.

    ``plan`` lists (first pass row, targets, positions, sink). Each group of up to ENDS rows takes the ends path's
    own read-out and head (the rows' pss copied to the front, as ``finish`` does), so the scored logits are what
    this pass would serve had those rows ended prompts. pss is restored; streams and the KV are only read.
    """

    from .state import ENDS
    from .teacher_scoring import shard_logprobs

    c = w.cfg
    saved = b.pss[:R].clone()
    try:
        for first, targets, positions, sink in plan:
            if first < 0 or first + len(targets) > R:
                raise ValueError("scored prompt rows lie outside the pass")
            for at in range(0, len(targets), ENDS):
                k = min(ENDS, len(targets) - at)
                b.pss[:k].copy_(saved[first + at:first + at + k])
                _readout(mixer, b, b.streams[first + at:first + at + k], k, c.eps, c.streams, c.low, None)
                out = _mm(b.mixed[:k], w.head, b.xs_mixed[:k], b.logits[:k], b)
                values, ids, scores = shard_logprobs(w, out, targets[at:at + k], sink.top)
                sink.add_prompt(positions[at:at + k], targets[at:at + k], values, ids, scores)
    finally:
        b.pss[:R].copy_(saved)


def candidates(w: Weights, b: Buffers, logits: torch.Tensor, R: int, *, id_map: torch.Tensor | None = None,
               offset: int = 0) -> None:
    """Gather each rank's top CAND values, global ids as int32 bits and log-sum-exp into b.cand_all [world, R, 2 CAND + 1] inside the step graph, avoiding a sampling collective."""

    scratch = getattr(b, 'row_sampling_scratch', None)
    if scratch is not None:
        scratch.pack(w, b, logits, R, id_map=id_map, offset=offset)
        w.comm.all_gather(b.cand[:R], b.cand_all[:b.world * R * (2 * CAND + 1)])
        return
    lf = logits.float()
    kept = min(CAND, lf.shape[-1])
    c = b.cand[:R]
    canonical = getattr(w, "meta", {}).get("execution_provider") == "sm70"
    spans = ((row, row + 1) for row in range(R)) if canonical else ((0, R),)
    for row, end in spans:
        # CUDA reductions change their tree with the number of output rows.
        # A compact aligned row also preserves the serial tree for pruned
        # heads whose odd width makes later source rows unaligned.
        scores = lf[row:end].clone() if canonical else lf
        vals, idx = torch.topk(scores, kept, dim=-1, sorted=False)
        ids = (id_map[idx] if id_map is not None else idx + offset).to(torch.int32)
        c[row:end, :kept] = vals
        c[row:end, CAND:CAND + kept] = ids.view(torch.float32)
        if kept < CAND:
            c[row:end, kept:CAND] = -float("inf")
            c[row:end, CAND + kept:2 * CAND].view(torch.int32).fill_(-1)
        c[row:end, 2 * CAND:] = torch.logsumexp(scores, dim=-1, keepdim=True)
    w.comm.all_gather(c, b.cand_all[:b.world * R * (2 * CAND + 1)])


def stage(w: Weights, b: Buffers, windows: Sequence[tuple[State, Sequence[int]]], *, late: bool = False) -> list[Seg]:
    context = b.input_preparation_context
    if context is None:
        return _stage(w, b, windows, late=late)
    return context.prepare("target-stage", lambda: _stage(w, b, windows, late=late))


def _stage(w: Weights, b: Buffers, windows: Sequence[tuple[State, Sequence[int]]], *, late: bool = False) -> list[Seg]:
    """Host work before a forward (token ids, n-gram rows into static buffers); returns each stream's segment.

    ``late`` (a concurrent round's window): the rows' n-gram ids are found now, but their table reads (an SSD read with
    --ple-on-ssd) and copies wait for ``stage_late``, which the forward calls when it reaches the first n-gram layer:
    the reads overlap the GPU work of the layers before it, and the copies still precede every read of the rows."""

    segs: list[Seg] = []
    for st, tokens in windows:
        a0 = segs[-1][2] if segs else 0
        if st.pos + len(tokens) > st.capacity:
            raise ValueError("context past the cache capacity")
        segs.append((st, a0, a0 + len(tokens)))
    R = segs[-1][2]
    if R > b.rows:
        raise ValueError(f"window of {R} rows, buffers hold {b.rows}")
    from .compact_indexer import stage_text_indexer_frame

    stage_text_indexer_frame(b, segs)
    b.staged.synchronize()               # the previous step's copies out of the pinned buffers are done
    b.ids_host_array[:R] = np.asarray([t for _, tokens in windows for t in tokens], dtype=np.int32)
    b.ids[:R].copy_(b.ids_host[:R], non_blocking=True)
    rows = []
    ple = [layer.ple for layer in w.layers if layer.ple is not None]
    if ple:
        toks = [np.asarray(tokens, dtype=np.int64) for _, tokens in windows]
        histories = [st.ple_history for st, _ in windows]
        for p in ple:
            # Every window's rows in one call; segments are contiguous from row 0, so they stage from entry 0.
            ids = p.ngram.ids_many(histories, toks)                                     # ids [R, heads]
            if late:
                rows.append((p, ids, 0))
            else:
                _stage_rows(w, b, p, ids, 0)
        for (st, _), history, tokens in zip(windows, histories, toks):
            st.ple_last = (history, tokens)
    b.staged.record()
    b.ple_late = rows or None
    return segs


def _stage_rows(w: Weights, b: Buffers, p, ids: np.ndarray, at: int) -> None:
    if w.x3 is not None:
        from .exl3_pack import stage_ple

        stage_ple(p.table, w.x3, ids, at=at)
    else:
        stage_ple_rows(p, b, ids, at=at)


def stage_late(w: Weights, b: Buffers) -> None:
    """The n-gram rows ``stage(late=True)`` left: read now and copied behind the GPU work already queued (the pinned
    buffers are free: ``stage`` waited for the previous step's copies, which the event records again after these)."""

    rows, b.ple_late = b.ple_late, None
    for p, ids, at in rows:
        _stage_rows(w, b, p, ids, at)
    b.staged.record()


def read_ahead(w: Weights, history: np.ndarray, tokens: Sequence[int]) -> None:
    """Start reading n-gram rows a later stage of ``tokens`` after ``history`` will look up."""

    if not len(tokens):
        return
    toks = np.asarray(tokens, dtype=np.int64)
    for layer in w.layers:
        ple = layer.ple
        start = getattr(getattr(ple, "table", None), "read_ahead", None) if ple is not None and getattr(w, "x3", None) is None else None
        if start is not None:
            start(ple.ngram.ids(history, toks))


def compute_stage(w: Weights, segs: Sequence[Seg], b: Buffers, *, input_hc=None,
                  context: int | None = None, ends: Sequence[int] = (), cuts: Sequence[Cut] = (),
                  logits: bool = True, check: bool = True):
    """Execute a privately prepared PP2 target stage on already-staged rows.

    Stage zero returns a borrowed ``[rows,4,hidden]`` view of complete HC after
    the final pending MoE writeback, without readout/head. The caller must retain
    and not reuse this storage until its bounded transport/copy has completed.
    Stage one consumes that exact layout and runs the ordinary final readout.
    This component does not implement transport or a distributed round commit.
    """
    from ..pipeline_stage import for_weights
    from .compact_indexer import validate_target_indexer_frame
    from .input_preparation import reject_prepared

    try:
        stage = for_weights(w)
    except ValueError as error:
        reject_prepared(b, error)
    if stage is None or getattr(b, "pipeline_stage", None) != stage:
        reject_prepared(b, ValueError("stage execution requires matching prepared stage weights and buffers"))
    if (w.comm is None or w.comm.world != 8 or w.comm.rank != w.meta["rank"]
            or w.x3 is not None or b.split is not None
            or getattr(w, "dspark", None) is not None or getattr(w, "dflash2", None) is not None):
        reject_prepared(b, ValueError("private PP2 stage execution requires its uncaptured TP8 target plan; draft feature transport is pending"))
    if not segs:
        reject_prepared(b, ValueError("stage execution requires a nonempty staged row window"))
    R, c = segs[-1][2], w.cfg
    if type(R) is not int or not 0 < R <= b.rows:
        reject_prepared(b, ValueError("stage rows exceed the prepared buffer envelope"))
    if c.streams != 4 or b.h.dtype != torch.float16 or w.meta.get("indexer_history", "gpu") != "gpu":
        reject_prepared(b, ValueError("private PP2 stages require four-stream FP16 HC and GPU histories"))
    if stage.owns_input:
        if input_hc is not None:
            reject_prepared(b, ValueError("the input stage owns embedding; it cannot consume a pipeline HC boundary"))
    elif (not isinstance(input_hc, torch.Tensor) or input_hc.shape != (R, c.streams, c.hidden)
            or input_hc.dtype != b.h.dtype or input_hc.device != b.h.device
            or input_hc.requires_grad or not input_hc.is_contiguous()):
        reject_prepared(b, ValueError("pipeline HC must retain all four streams in the exact staged dtype/device/layout"))
    validate_target_indexer_frame(b, segs)
    _kv_begin(segs)
    if stage.owns_input:
        _embed(w, b.ids[:R], c.streams, b.h[:R])
        if b.prefill:
            image_rows.embed(segs, b, c.streams)
    else:
        b.h[:R].copy_(input_hc.view(R, c.streams * c.hidden))
    pending = None
    for layer in w.layers:
        pending = layer_forward(layer, w, segs, b, R, pending, context=context, cuts=cuts)
    if stage.owns_output:
        result = finish(w, w.mixer, b, R, pending, logits, ends)
    else:
        # GGUF hc_block stores Half before its next readout. Recomputing PSS
        # on receipt uses those same stored values, without an extra rounding.
        b.streams[:R].copy_(b.h[:R])
        _writeback(b.streams, b, R, c, pending)
        result = b.streams[:R].view(R, c.streams, c.hidden)
    if check:
        _kv_check(segs, comm=w.comm)
    return result


def compute(w: Weights, segs: Sequence[Seg], b: Buffers, *, logits: bool = True, context: int | None = None,
            ends: Sequence[int] = (), cuts: Sequence[Cut] = (), features=None, check: bool = True,
            input_embeddings: torch.Tensor | None = None):
    """The forward's GPU work on staged rows (capturable); ``context`` bounds attention, ``ends`` get the head, ``cuts`` keep states.
    ``check=False``: the codec status stays pending for the caller's check (``_kv_check`` or ``KVWords``) before any
    of the frame's rows are used."""

    R = segs[-1][2]
    if input_embeddings is not None and (
            not isinstance(input_embeddings, torch.Tensor) or input_embeddings.shape != (R, w.cfg.hidden)
            or input_embeddings.dtype != b.h.dtype or input_embeddings.device != b.h.device
            or input_embeddings.requires_grad):
        from .input_preparation import reject_prepared

        reject_prepared(b, ValueError("merged target inputs must cover the admitted window on its exact dtype/device"))
    exact_capture = b.split is not None and getattr(b, 'exact_graph_handoffs', False)
    if not exact_capture:
        from .compact_indexer import validate_target_indexer_frame

        validate_target_indexer_frame(b, segs)
    runtime = getattr(w, "dspark", None)
    dflash2 = getattr(w, "dflash2", None)
    if runtime is not None and dflash2 is not None:
        raise ValueError("one homogeneous speculative method may own target conditioning")
    archive = getattr(w, "meta", {}).get("indexer_history") == "ram"
    graph_taps = runtime is not None and getattr(b, "dspark_graph", False)
    capture = (runtime.begin_graph(b, R) if graph_taps else runtime.begin(segs, b)) if runtime is not None else None
    dflash_capture = dflash2.begin(segs, b) if dflash2 is not None else None
    b.dflash2_capture = dflash_capture
    g3_owner = getattr(b,'g3_prefill_owner',None) if b.prefill else None
    g3_frame = None
    if g3_owner is not None:
        if not check or getattr(b,'g3_target_frame',None) is not None:
            raise ValueError('private G3 requires one accepted target frame with the original final codec check')
        g3_frame = g3_owner.begin(w,b,segs,cuts)
        b.g3_target_frame = g3_frame
    try:
        if g3_frame is not None:
            g3_frame.target_started()
        if archive:
            history_runtime.begin(segs, prefill=b.prefill)
        # The exact owner validated this live frame and retired transfer
        # readers before _pieces began capture. State entry is a host handoff;
        # replay performs it again eagerly on the current actual States.
        if not exact_capture:
            _kv_begin(segs)
        c = w.cfg
        if input_embeddings is None:
            _embed(w, b.ids[:R], c.streams, b.h[:R])
            if b.prefill:
                image_rows.embed(segs, b, c.streams)
        else:
            b.h[:R].view(R, c.streams, c.hidden).copy_(input_embeddings[:, None, :])
        if features is not None:
            target, source = features
            b.h.index_copy_(0, target, source.to(b.h.dtype).repeat(1, c.streams))
        pending = None
        for layer in w.layers:
            if capture is not None:
                capture.before_layer(layer.index, b.h[:R], pending)
            pending = layer_forward(layer, w, segs, b, R, pending, context=context, cuts=cuts)
            if dflash_capture is not None:
                dflash_capture.completed_layer(layer.index, w, pending)
        result = finish(w, w.mixer, b, R, pending, logits=logits, ends=ends)
        if archive:
            history_runtime.enqueue(segs, prefill=b.prefill)
            history_runtime.submitted(segs, prefill=b.prefill)
        if g3_frame is not None:
            g3_frame.seal()
        if check:
            _kv_check(segs, comm=w.comm)
        if g3_frame is not None:
            g3_frame.mark_validated()
            g3_frame.wait_native_reuse()  # One accepted-piece boundary; never inside a layer/segment.
        if runtime is not None:
            if graph_taps:
                runtime.finish_graph_capture(capture, segs, b)
            else:
                runtime.finish(capture, segs)
        if dflash_capture is not None:
            dflash2.finish(dflash_capture, segs)
        return result
    except BaseException as primary:
        if g3_frame is not None:
            # Retain borrowers for the existing cohort fatal/drain path. A
            # local stream wait here can deadlock before peers abort NCCL.
            g3_frame.fail(primary)
        if runtime is not None:
            try:
                runtime.abort(capture, segs)
            except BaseException as cleanup:
                from tensorfold.cleanup import raise_failures
                raise_failures(primary, [cleanup])
        if dflash2 is not None:
            try:
                dflash2.abort(dflash_capture, segs)
            except BaseException as cleanup:
                from tensorfold.cleanup import raise_failures
                raise_failures(primary, [cleanup])
        raise
    finally:
        b.dflash2_capture = None
        if g3_frame is not None:
            b.g3_target_frame = None  # MTP absorb reuses pbuf after this target phase.


def _kv_begin(segs: Sequence[Seg]) -> None:
    """Mark each codec sequence's next frame as requiring a validation readback."""

    for st, _, _ in segs:
        if st.kv_status is not None:
            st.kv_begin()


def _kv_check(segs: Sequence[Seg], *, comm=None, workspace=None) -> None:
    """Latch every numeric failure before exposing any participant's frame."""

    states = [st for st, _, _ in segs if st.kv_status is not None]
    if not states or (states[0].kv_status.is_cuda and torch.cuda.is_current_stream_capturing()):
        return
    if workspace is not None:
        return workspace.check(states, comm=comm)
    first = None
    for st in states:
        try:
            st.kv_check()
        except KVNumericError as error:
            if first is None:
                first = error
    if comm is not None:
        if len(states) != 1 and any(getattr(st, "execution_dtype", torch.bfloat16) != torch.float16 for st in states):
            raise ValueError("tensor-parallel RotorQuant validation requires one sequence")
        # TP half requests share the scheduler's rank-identical segment order.
        # Complete every participant's collective before raising any frame error.
        for st in states:
            peers = st._kv_peer_status
            if peers is None or peers.shape != (comm.world, 2):
                raise ValueError("KV peer validation buffer does not match the tensor-parallel world")
            comm.all_gather(st.kv_status, peers)
            for rank, (bits, layer) in enumerate(peers.cpu().tolist()):
                if bits:
                    if first is None:
                        first = KVNumericError(f"K={st.kv_key_dtype}, V={st.kv_value_dtype} numeric validation failed on rank {rank}: "
                                               f"bits={bits}, layer={'MTP' if layer == -1 else layer}, pos={st.pos}; "
                                               "this sequence requires reset")
                    st._kv_error = first
                    break
    if first is not None:
        # after the gathers every rank raises (its own or a peer's failure): the same outcome at the same point
        raise first if comm is None else mark_cohort_agreed(first)


class KVWords:
    """A frame's codec status words read back behind a caller's other results, in its single host wait.

    ``queue`` copies each pending state's two words into pinned ``host`` rows on the current stream (no wait);
    ``check``, after the caller has synchronized that stream, latches them as ``_kv_check`` does: every state in
    order, the first failure raised. ``settle`` queues (once), waits and checks: a caller's failure before its own
    wait reports a failed frame first, as a check right after the forward would have. One GPU (no peer status)."""

    def __init__(self, segs: Sequence[Seg], host: torch.Tensor, after=None) -> None:
        self.states = [st for st, _, _ in segs if st.kv_status is not None]
        if len(self.states) > host.shape[0]:
            raise ValueError(f"{len(self.states)} status words exceed the {host.shape[0]} host rows")
        self.host, self.after, self.queued, self.checked = host, after, False, False

    def queue(self) -> None:
        for i, st in enumerate(self.states):
            if st._kv_pending and st._kv_error is None:
                self.host[i].copy_(st.kv_status, non_blocking=True)
        self.queued = True

    def check(self) -> None:
        """Latch the words (the caller waited past ``queue``); then ``after`` (what the valid frame allows). Once."""

        if self.checked:
            return
        self.checked = True
        first = None
        for st, (bits, layer) in zip(self.states, self.host[:len(self.states)].tolist()):
            try:
                st.kv_check_words(bits, layer)
            except KVNumericError as error:
                if first is None:
                    first = error
        if first is not None:
            raise first
        if self.after is not None:
            self.after()

    def settle(self) -> None:
        if self.checked:
            return
        if self.states:
            if not self.queued:
                self.queue()
            # TP may already have completed its collective status check. Its
            # validation clears pending; another stream wait has no words to
            # settle. Keep check/after ordering and every latched error intact.
            if any(st._kv_pending and st._kv_error is None for st in self.states):
                torch.cuda.current_stream(self.states[0].kv_status.device).synchronize()
        self.check()


def converges(w: Weights) -> bool:
    """Whether a decode window and a prompt pass can share each layer's expert launch (grouped 4-bit experts, one GPU)."""

    return w.comm is None and getattr(w, "x3", None) is None and all(
        getattr(getattr(getattr(layer, "moe", None), "experts", None), "kernel", "qmm") == "qmm" for layer in w.layers)


def compute_mixed(w: Weights, dsegs: Sequence[Seg], db: Buffers, psegs: Sequence[Seg], pb: Buffers, *,
                  ends: Sequence[int] = (), cuts: Sequence[Cut] = (),
                  prefill_embeddings: torch.Tensor | None = None) -> tuple:
    """A decode window and a prompt pass in one forward, each on its own kernels and bits, experts read once."""

    from .compact_indexer import validate_target_indexer_frame

    validate_target_indexer_frame(db, dsegs)
    validate_target_indexer_frame(pb, psegs)
    dflash2 = getattr(w, "dflash2", None)
    _check_merged_embeddings(pb, prefill_embeddings, psegs[-1][2], w.cfg.hidden)
    d_capture = p_capture = None
    try:
        if dflash2 is not None:
            d_capture = dflash2.begin(dsegs, db)
            p_capture = dflash2.begin(psegs, pb)
            db.dflash2_capture, pb.dflash2_capture = d_capture, p_capture

        archive = getattr(w, "meta", {}).get("indexer_history") == "ram"
        if archive:
            history_runtime.begin(dsegs, prefill=False)
            history_runtime.begin(psegs, prefill=True)
        _kv_begin(dsegs)
        _kv_begin(psegs)
        c = w.cfg
        Rd, Rp = dsegs[-1][2], psegs[-1][2]
        if Rp + Rd > pb.rows:
            raise ValueError(f"a pass of {Rp} rows and a window of {Rd} exceed the prompt buffers' {pb.rows}")
        _embed(w, db.ids[:Rd], c.streams, db.h[:Rd])
        if prefill_embeddings is None:
            _embed(w, pb.ids[:Rp], c.streams, pb.h[:Rp])
            image_rows.embed(psegs, pb, c.streams)
        else:
            pb.h[:Rp].view(Rp, c.streams, c.hidden).copy_(prefill_embeddings[:, None, :])
        dp = pp = None
        for layer in w.layers:
            _pre_moe(layer, w, dsegs, db, Rd, dp)
            _pre_moe(layer, w, psegs, pb, Rp, pp, cuts=cuts)
            pb.mixed[Rp:Rp + Rd].copy_(db.mixed[:Rd])
            mode, y, wts = moe_block(layer, w, pb, Rp + Rd, getattr(w, "edit", None))
            dp, pp = (mode, y[Rp:], wts[Rp:], db.inj_m), (mode, y[:Rp], wts[:Rp], pb.inj_m)
            if d_capture is not None:
                d_capture.completed_layer(layer.index, w, dp)
            if p_capture is not None:
                p_capture.completed_layer(layer.index, w, pp)
        result = finish(w, w.mixer, db, Rd, dp), finish(w, w.mixer, pb, Rp, pp, logits=bool(ends), ends=ends)
        if archive:
            history_runtime.enqueue(dsegs, prefill=False)
            history_runtime.enqueue(psegs, prefill=True)
            history_runtime.submitted(dsegs, prefill=False)
            history_runtime.submitted(psegs, prefill=True)
        _kv_check([*dsegs, *psegs], comm=w.comm)
        if dflash2 is not None:
            dflash2.finish(d_capture, dsegs)
            dflash2.finish(p_capture, psegs)
        return result
    except BaseException as primary:
        if dflash2 is not None:
            failures = []
            for capture, segs in ((d_capture, dsegs), (p_capture, psegs)):
                try:
                    dflash2.abort(capture, segs)
                except BaseException as error:
                    failures.append(error)
            if failures:
                from tensorfold.cleanup import raise_failures
                raise_failures(primary, failures)
        raise
    finally:
        db.dflash2_capture = pb.dflash2_capture = None


def merges(w: Weights) -> bool:
    """Whether a tensor-parallel decode window can ride a prompt pass's rows (``compute_merged``)."""

    return (w.comm is not None and getattr(w, "x3", None) is None and getattr(w, "dspark", None) is None
            and getattr(w, "dflash2", None) is None and getattr(w, "meta", {}).get("indexer_history", "gpu") != "ram"
            and getattr(w, "_private_g3_prefill", None) is None
            and all(getattr(getattr(getattr(layer, "moe", None), "experts", None), "kernel", None) in ("gguf", "sm70_dense")
                    for layer in w.layers))


def _ple_rows(p, src: Buffers, dst: Buffers, rows: int, at: int) -> None:
    """Copy the first ``rows`` rows' staged n-gram table entries of ``src`` to ``dst`` from row ``at`` (``stage_ple_rows``)."""

    k = src.ple_w.shape[0] // src.rows                       # table entries per buffer row
    names = (("ple_q",) if getattr(p.table, "iq4nl_rows", False) else ("ple_v",)
             if getattr(p.table, "bits", 4) == 16 else ("ple_w", "ple_s", "ple_b"))
    for name in names:
        getattr(dst, name)[at * k:(at + rows) * k].copy_(getattr(src, name)[:rows * k])


def compute_merged(w: Weights, dsegs: Sequence[Seg], db: Buffers, psegs: Sequence[Seg], pb: Buffers, *,
                   ends: Sequence[int] = (), cuts: Sequence[Cut] = (),
                   prefill_embeddings: torch.Tensor | None = None) -> tuple:
    """A decode window riding a prompt pass under tensor parallelism: one forward over the pass's rows [0, Rp) and the
    window's rows [Rp, Rp + Rd) of ``pb``.

    Every row-wise operation (embedding, n-gram branch, hyper-connections, projections, router, experts, their
    reductions) runs once on all rows with the prompt pass's kernels. Only the sequence mixers stay per frame: the
    window's attention and DeltaNet chain run on ``db`` (the decode owner, its tentative per-row states), their
    inputs copied from and outputs copied back to ``pb``. The window's streams, n-gram rows, DeltaNet projections and
    logits/candidates end in ``db``, where the round's sampling, acceptance, ``commit`` and MTP drafting read them.
    The window's rows therefore take the prompt pass's arithmetic (the computation every prompt row gets), not the
    decode kernels' bits. Both frames' codec status stays pending (``_kv_begin``); the caller checks it."""

    from .compact_indexer import validate_target_indexer_frame
    from .history_owner import attention_layer

    if not merges(w):
        raise ValueError("a merged window needs tensor-parallel GGUF experts without draft-feature runtimes")
    validate_target_indexer_frame(db, dsegs)
    validate_target_indexer_frame(pb, psegs)
    c = w.cfg
    Rd, Rp = dsegs[-1][2], psegs[-1][2]
    R = Rp + Rd
    if R > pb.rows:
        raise ValueError(f"a pass of {Rp} rows and a window of {Rd} exceed the prompt buffers' {pb.rows}")
    if dsegs[0][1] != 0 or psegs[0][1] != 0:
        raise ValueError("merged frames start at row 0 of their buffers")
    _check_merged_embeddings(pb, prefill_embeddings, Rp, c.hidden)
    _kv_begin(dsegs)
    _kv_begin(psegs)
    if db.ple_late is not None:                          # the window's n-gram rows, before they are copied
        stage_late(w, db)
    if prefill_embeddings is None:
        _embed(w, pb.ids[:Rp], c.streams, pb.h[:Rp])
        image_rows.embed(psegs, pb, c.streams)
    else:
        pb.h[:Rp].view(Rp, c.streams, c.hidden).copy_(prefill_embeddings[:, None, :])
    _embed(w, db.ids[:Rd], c.streams, pb.h[Rp:R])
    copied_ple = False
    pending = None
    edit = getattr(w, "edit", None)
    for layer in w.layers:
        h = pb.h
        if layer.ple is not None:
            if not copied_ple:
                _ple_rows(layer.ple, db, pb, Rd, Rp)
                copied_ple = True
            if pending is not None:
                _writeback(h, pb, R, c, pending)
                pending = None
            _merged_ple(layer, w, psegs, dsegs, db, pb, Rp, R, edit)
        if pending is None:
            hc_block(layer.attn_hc, pb, R, c.eps, c.streams, c.low, 0, None, pb.inj_a, h)
        else:
            mode, a, wts, inj = pending
            if mode == 2:
                hc_block(layer.attn_hc, pb, R, c.eps, c.streams, c.low, 2, inj[:R], pb.inj_a, h, y=a, wts=wts)
            else:
                hc_block(layer.attn_hc, pb, R, c.eps, c.streams, c.low, mode, inj[:R], pb.inj_a, h, branch=a)
        if layer.linear:
            g = layer.gdn
            li = dsegs[0][0].lin_index[layer.index]
            _mm(pb.mixed[:R], g.proj, pb.xs_mixed[:R], pb.proj[0, :R], pb)
            at: dict[int, list[Cut]] = {}
            for cut in sorted(cuts, key=lambda cut: cut.row):
                at.setdefault(cut.at, []).append(cut)
            for st, a0, a1 in psegs:
                _prefill_chain(g, st, li, pb, a0, a1, c, at.get(a0, ()))
            db.proj[li, :Rd].copy_(pb.proj[0, Rp:R])
            gdn_chain(layer, w, dsegs, db, Rd)
            pb.gout[Rp:R].copy_(db.gout[:Rd])
            pb.gxs[Rp:R].copy_(db.gxs[:Rd])
            mode, branch = _out_proj(w, pb, pb.gout[:R], g.out, pb.gxs[:R], R, edit)
        else:
            a = layer.attn
            _mm(pb.mixed[:R], a.proj, pb.xs_mixed[:R], pb.pa[:R], pb)
            o = attention_layer(layer, w, psegs, pb, Rp)
            if o.data_ptr() != pb.attn_o.data_ptr():
                pb.attn_o[:Rp].copy_(o[:Rp])
            db.pa[:Rd].copy_(pb.pa[Rp:R])
            pb.attn_o[Rp:R].copy_(attention_layer(layer, w, dsegs, db, Rd)[:Rd])
            _family(pb).attn_gate(pb.attn_o[:R], pb.pa[:R], pb.gated[:R], pb.xs_gated[:R], q_heads=c.heads,
                                  head_dim=c.head_dim)
            mode, branch = _out_proj(w, pb, pb.gated[:R], a.o, pb.xs_gated[:R], R, edit)
        hc_block(layer.mlp_hc, pb, R, c.eps, c.streams, c.low, mode, pb.inj_a[:R], pb.inj_m, h, branch=branch)
        moe_mode, a, wts = moe_block(layer, w, pb, R, edit)
        pending = (moe_mode, a, wts, pb.inj_m)
    # The last write-back on every row; then the window's rows leave for the decode buffers before the prompt's
    # head re-indexes pb.pss.
    pb.streams[:R].copy_(pb.h[:R])
    _writeback(pb.streams, pb, R, c, pending)
    db.streams[:Rd].copy_(pb.streams[Rp:R])
    db.pss[:Rd].copy_(pb.pss[Rp:R])
    _readout(w.mixer, db, db.streams, Rd, c.eps, c.streams, c.low, None)
    logits = _mm(db.mixed[:Rd], w.head, db.xs_mixed[:Rd], db.logits[:Rd], db)
    candidates(w, db, logits, Rd, offset=int(w.meta["vocab_offset"]))
    heads = None
    if ends:
        heads = _prompt_head(w, pb, ends)
    return logits, heads


def prompt_begin(w: Weights, segs: Sequence[Seg], b: Buffers) -> None:
    """``compute``'s entry for a prompt pass run in layer groups (``prompt_layers``, then ``finish``): the frame's
    check, codec status pending, embedding. Only where ``merges(w)``: no draft-feature runtime or RAM history owns
    the pass, so these steps with ``prompt_layers`` and ``finish`` are ``compute``'s own, kernel for kernel."""

    from .compact_indexer import validate_target_indexer_frame

    if not b.prefill or b.split is not None or getattr(b, "g3_prefill_owner", None) is not None or not merges(w):
        raise ValueError("a grouped prompt pass needs eager prompt buffers on a merged-round target")
    validate_target_indexer_frame(b, segs)
    _kv_begin(segs)
    R, c = segs[-1][2], w.cfg
    _embed(w, b.ids[:R], c.streams, b.h[:R])
    image_rows.embed(segs, b, c.streams)


def prompt_layers(w: Weights, segs: Sequence[Seg], b: Buffers, pending, l0: int, l1: int, *,
                  cuts: Sequence[Cut] = (), marks: list | None = None):
    """Layers [l0, l1) of a grouped prompt pass; returns the pending write-back (``layer_forward``), which lives in
    ``b`` (its MoE gather/partials and injections), so other frames may run before the next group. ``marks``: a
    CUDA timing event is recorded after each layer."""

    R = segs[-1][2]
    for layer in w.layers[l0:l1]:
        pending = layer_forward(layer, w, segs, b, R, pending, cuts=cuts)
        if marks is not None:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            marks.append(event)
    return pending


def _merged_ple(layer: LayerW, w: Weights, psegs, dsegs, db: Buffers, pb: Buffers, Rp: int, R: int,
                edit=None) -> None:
    """``ple_block`` on all merged rows; the window's conv tails write their n-gram rows to ``db`` (``commit``)."""

    c, p = w.cfg, layer.ple
    if getattr(p.table, "iq4nl_rows", False):
        _family(pb).ple_embed_iq4nl(R, pb.ple_q, p.ngram.heads, p.ngram.dims, pb.ple_emb[:R], pb.xs_ple[:R],
                                    scale=p.table.weight_scale)
    elif getattr(p.table, "bits", 4) == 16:
        _family(pb).ple_embed_bf16(R, pb.ple_v, p.ngram.heads, p.ngram.dims, pb.ple_emb[:R], pb.xs_ple[:R],
                                   scale=getattr(p.table, "weight_scale", 1.0))
    else:
        glue.ple_embed(R, pb.ple_w, pb.ple_s, pb.ple_b, p.ngram.heads, p.ngram.dims, pb.ple_emb[:R], pb.xs_ple[:R],
                       scale=getattr(p.table, "weight_scale", 1.0))
    _mm(pb.ple_emb[:R], p.key, pb.xs_ple[:R], pb.ple_keys[:R], pb)
    _mm(pb.ple_emb[:R], p.value, pb.xs_ple[:R], pb.ple_vals[:R], pb)
    if edit is not None:
        edit(pb.ple_vals[:R])
    _family(pb).ple_gate(pb.ple_keys[:R], pb.ple_vals[:R], pb.h[:R], p.norm_key, p.norm_query, pb.ple_gated[:R],
                         pb.ple_pss[:R], c.eps, c.streams, valid_rows=None, independent_rows=False)
    ple_conv_streams(layer, w, psegs, pb)
    for st, a0, a1 in dsegs:
        r0, r1 = Rp + a0, Rp + a1
        _family(pb).ple_conv(pb.ple_gated[r0:r1], pb.ple_pss[r0:r1], p.norm_conv, st.ple_tail, p.conv, pb.h[r0:r1],
                             pb.h[r0:r1], db.ple_nrow[a0:a1], c.eps, c.streams, c.ngram_size)


def _check_merged_embeddings(pb: Buffers, embeddings, rows: int, hidden: int) -> None:
    """Raise (through reject_prepared) on prepared prompt embeddings that differ from the merged pass's admitted window."""

    if embeddings is not None and (
            not isinstance(embeddings, torch.Tensor) or embeddings.shape != (rows, hidden)
            or embeddings.dtype != pb.h.dtype or embeddings.device != pb.h.device or embeddings.requires_grad):
        from .input_preparation import reject_prepared

        reject_prepared(pb, ValueError("merged mixed-prefill inputs differ from the admitted window"))


def _prompt_head(w: Weights, b: Buffers, ends: Sequence[int]) -> torch.Tensor:
    """``finish``'s prompt head on already written-back streams: the ``ends`` rows' read-out and logits."""

    c = w.cfg
    if len(ends) > 1:
        at = torch.tensor(list(ends), dtype=torch.long, device=b.pss.device)
        b.pss[:len(ends)].copy_(b.pss.index_select(0, at))
        rows = b.streams.index_select(0, at)
    else:
        b.pss[0].copy_(b.pss[ends[0]])
        rows = b.streams[ends[0]:ends[0] + 1]
    n = len(ends)
    _readout(w.mixer, b, rows, n, c.eps, c.streams, c.low, None)
    out = _mm(b.mixed[:n], w.head, b.xs_mixed[:n], b.logits[:n], b)
    candidates(w, b, out, n, offset=int(w.meta["vocab_offset"]))
    return out


@torch.no_grad()
def forward(w: Weights, st: State, b: Buffers, tokens: Sequence[int], *, logits: bool = True,
            cut: Cut | None = None, features=None):
    """Rows for ``tokens`` at positions st.pos .. st.pos + R - 1: logits [R, V] fp32 (a view of b.logits) and the residual streams b.streams[:R]. The committed state is unchanged until ``commit``; ``cut`` (a prompt chunk): keeps each DeltaNet layer's state at its row."""

    if cut is not None and not (b.prefill and cut.at == 0 and 0 < cut.row < len(tokens)):
        raise ValueError(f"a prompt chunk of {len(tokens)} rows has no kept point at row {cut.row}")
    windows = [(st, tokens)]
    segs = stage(w, b, windows)
    if b.prefill:
        from .media_mtp import target_inputs

        with target_inputs(w, b, windows, segs) as merged:
            return compute(w, segs, b, logits=logits, cuts=() if cut is None else (cut,), features=features,
                           **({"input_embeddings": merged} if merged is not None else {}))
    return compute(w, segs, b, logits=logits, cuts=() if cut is None else (cut,), features=features)


@triton.jit
def _shift_windows(OLD, NEW, keep, OLD_L, NEW_L, NEW_ROW, C: tl.constexpr, T: tl.constexpr, TP: tl.constexpr,
                   BLOCK: tl.constexpr, PDL: tl.constexpr = False):
    """Program (layer, channel block): window rows j < T become rows keep + j of [old (T rows); new rows]."""

    pdl_wait(PDL)
    li = tl.program_id(0).to(tl.int64)
    cb = tl.program_id(1)
    ch = cb * BLOCK + tl.arange(0, BLOCK)
    j = tl.arange(0, TP)
    src = keep + j
    from_old = src < T
    ok = j < T
    old = tl.load(OLD + li * OLD_L + tl.where(from_old, src, 0)[:, None] * C + ch[None, :],
                  mask=(ok & from_old)[:, None], other=0.0)
    new = tl.load(NEW + li * NEW_L + tl.where(from_old, 0, src - T)[:, None] * NEW_ROW + ch[None, :],
                  mask=(ok & ~from_old)[:, None], other=0.0)
    rows = tl.where(from_old[:, None], old, new)
    tl.debug_barrier()
    tl.store(OLD + li * OLD_L + j[:, None] * C + ch[None, :], rows, mask=ok[:, None])


def shift_windows(old: torch.Tensor, new: torch.Tensor, keep: int, channels: int, *, family=None) -> None:
    """old [L, T, C] (in place), new [L, R, W >= C] (the first C columns of each row are the window's)."""

    if old.dtype == torch.float16:
        from tensorfold.cuda.sm70.family_ops import shift_windows as half_shift

        return (half_shift if family is None else family.shift_windows)(old, new, keep, channels)
    layers, taps, _ = old.shape
    block = 256
    _shift_windows[(layers, triton.cdiv(channels, block))](
        old, new, keep, old.stride(0), new.stride(0), new.stride(1), C=channels, T=taps,
        TP=triton.next_power_of_2(taps), BLOCK=block, num_warps=4, PDL=pdl.ON, launch_pdl=pdl.ON)


@torch.no_grad()
def commit(w: Weights, st: State, b: Buffers, R: int, keep: int, at: int = 0, states: bool = True,
           *, commit_dflash: bool = True, inflight: bool = False) -> None:
    """Keep the accepted prefix; states=False means gdn_multi committed recurrence.

    commit_dflash=False leaves the bounded feature lease for the coordinator's
    commit_many; it must resolve that lease before reusing buffers or proposing.
    ``inflight``: issued while this State's MTP refresh runs (``State.kv_check``).
    """

    try:
        st.kv_check(inflight=inflight)
        if b.h.dtype == torch.float16:
            states = True  # FP16 recurrence owns per-segment state, rather than pending pointer-table folds.
        c = w.cfg
        if not 1 <= keep <= R or (b.prefill and keep != R):
            raise ValueError("keep must be in 1..R, and all of a prompt chunk")
        if getattr(w, "dflash2", None) is not None:
            w.dflash2.validate_commit(st, keep)  # before recurrence, tails or target positions mutate
        n = 0 if b.prefill else len(st.cur)          # a prompt chunk's DeltaNet layers committed during the forward
        if n:
            # FP16 SM70 States replay all layers in one launch (bitwise the per-layer replay).
            many = False
            if (states and keep < R and b.h.dtype == torch.float16 and st.rec.is_cuda
                    and w.meta.get("execution_provider") == "sm70"):
                from tensorfold.cuda.sm70.gdn_replay_many import replay_state

                many = replay_state(st, keep)
            for li in range(n if states else 0):
                cur = st.cur[li]
                if keep < R and not many:
                    gdn_mod.replay(st.rec[cur, li], st.scratch[li], keep, st.rec[1 - cur, li])
                st.cur[li] = 1 - cur
            shift_windows(st.conv, b.proj[:, at:at + R], keep, c.conv_dim, family=getattr(b, "native_family", None))
        if st.ple_last is not None:
            history, tokens = st.ple_last
            st.ple_history = np.concatenate([history, tokens[:keep]])[-(c.ngram_size - 1):]
            st.ple_last = None
            tail = st.ple_tail
            shift_windows(tail[None], b.ple_nrow[None, at:at + R], keep, tail.shape[1], family=getattr(b, "native_family", None))
        st.set_pos(st.pos + keep, inflight=inflight)
        if getattr(w, "dspark", None) is not None:
            w.dspark.commit(st, keep)
        if commit_dflash and getattr(w, "dflash2", None) is not None:
            w.dflash2.commit(st, keep)
    except BaseException:
        if getattr(st, "dflash2", None) is not None:
            st.dflash2.poisoned = True
        raise


def cut_snapshot(w: Weights, st: State, b: Buffers, cut: Cut, mtp_len: int, *, mtp_boundary=...,
                 defer_media: bool = False) -> dict:
    """``State.snapshot`` at a kept point inside a prompt piece, before ``commit``: the n-gram windows after its rows."""

    c = w.cfg
    tail, history = st.ple_tail.clone(), st.ple_history
    if st.ple_last is not None:
        before, tokens = st.ple_last
        history = np.concatenate([before, tokens[:cut.row]])[-(c.ngram_size - 1):]
        shift_windows(tail[None], b.ple_nrow[None, cut.at:cut.at + cut.row], cut.row, tail.shape[1], family=getattr(b, "native_family", None))
    media = {}
    if getattr(st, "media_profile_identity", None) is not None and not defer_media:
        from .media_mtp import snapshot_state

        media = snapshot_state(st, position=st.pos + cut.row, mtp_len=mtp_len, boundary=mtp_boundary)
    return {"pos": st.pos + cut.row, "rec": cut.rec, "conv": cut.conv, "ple_tail": tail,
            "ple_history": None if history is None else history.copy(), "mtp_len": mtp_len,
            **st.kv_snapshot_metadata(), **media,
            **(w.dspark.snapshot(st, st.pos + cut.row) if getattr(w, "dspark", None) is not None else {}),
            **({"dflash2": w.dflash2.snapshot(st, st.pos + cut.row)} if getattr(w, "dflash2", None) is not None else {})}
