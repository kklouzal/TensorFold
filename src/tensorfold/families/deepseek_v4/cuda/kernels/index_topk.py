# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Provenance: 1Cat-vLLM 4d57473db67eb77a13018d179e4d95169e82044f
#   vllm/models/deepseek_v41/index_topk.py (blob af2ac70f9e48e7cc8e0fbbbafb763b3a057bbf0c)
# TensorFold changes (kernel arithmetic verbatim):
# - @triton.jit -> triton_utils.jit: the same JITFunction; launches add the SM70 Triton 3.2 profile options
#   (ptx_version=83, needed with CUDA 12.9 ptxas). Kernel arithmetic unchanged.
# - vllm.triton_utils -> triton_utils.
# - Triton 3.2 rewrite: tl.histogram has no `mask` argument in Triton 3.2 (upstream targets 3.6). Every masked
#   tl.histogram(x, 256, mask=m) is _masked_histogram(x, m, 256): the histogram of where(m, x, 0) minus the number
#   of masked-off lanes from bin 0. Integer counts, identical result (x is always in [0, 256) here).
# - TensorFold additions (2026-12-04; selection arithmetic unchanged, only where a score is read and what index is
#   stored): every kernel reads score i of a row through _score_at, either a [rows, width] row (i itself) or the
#   all-gathered rank-major shards [ranks, rows, width / ranks] of the position-sharded indexer (index_shard), so
#   no position-order copy of the row is made; _index_topk's CB mode (candidate_topk) ranks the compact slots of the
#   decoder candidate pool, computing the live slot prefix in its prologue and storing positions instead of slots
#   (mu_reindex's candidate_lengths / compact_to_positions arithmetic).
"""Dynamic-length top-k for the V4.1 indexer (fp16 scores, ascending output)."""

import torch

from .triton_utils import jit, tl, triton


@jit
def _masked_histogram(x, mask, NUM_BINS: tl.constexpr):
    hist = tl.histogram(tl.where(mask, x, 0), NUM_BINS)
    dropped = tl.sum(tl.where(mask, 0, 1), 0)
    return hist - tl.where(tl.arange(0, NUM_BINS) == 0, dropped, 0)


@jit
def _orderable(x):
    bits = x.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    return tl.where(bits >= 0x8000, 0xFFFF - bits, bits | 0x8000)


@jit
def _score_at(idx, rank_stride, RANKS: tl.constexpr, GROUP: tl.constexpr):
    """Offset of score idx from its row's start: idx in a [rows, width] row (RANKS == 1); in rank-major shards
    [RANKS, rows, width / RANKS], key block b = idx // GROUP of the row is block b // RANKS of shard b % RANKS."""
    if RANKS == 1:
        return idx
    else:
        b = idx // GROUP
        return (b // RANKS) * GROUP + idx % GROUP + (b % RANKS).to(tl.int64) * rank_stride


@jit
def _slot_position(cand, idx, live, CB: tl.constexpr):
    """Position of compact candidate slot idx (live lanes): cand[idx // CB] * CB + idx % CB, int64 then int32
    (compact_to_positions' arithmetic)."""
    blk = tl.load(cand + idx // CB, live, 0).to(tl.int64)
    return (blk * CB + idx % CB).to(tl.int32)


@jit(do_not_specialize=["width", "rank_stride", "limit", "n_cand"])
def _index_topk(
    scores,
    out,
    positions,
    valid,
    width,
    stride,
    out_stride,
    rank_stride,
    cand,
    cand_stride,
    n_cand,
    limit,
    RATIO: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    RANKS: tl.constexpr,
    GROUP: tl.constexpr,
    CB: tl.constexpr,
):
    row = tl.program_id(0)
    if CB:
        # Compact candidate slots (candidate_topk): the live prefix of the row's slots is
        # (count - 1) * CB + tail for count = #(cand >= 0), the visible length clamped to [0, limit] and tail the
        # rows of its newest block (1..CB; CB when the length is 0), as candidate_lengths computes it; the slots
        # are ranked over min(prefix, width) for valid rows.
        crow = cand + row.to(tl.int64) * cand_stride
        pos = tl.load(positions + row).to(tl.int64)
        live = tl.load(valid + row) != 0
        length = tl.where(live, tl.minimum(tl.maximum((pos + 1) // RATIO, 0), limit), 0)
        tail = tl.where(length > 0, (length - 1) % CB + 1, CB)
        count = 0
        for start in range(0, n_cand, BLOCK):
            idx = start + tl.arange(0, BLOCK)
            count += tl.sum((tl.load(crow + idx, idx < n_cand, -1) >= 0).to(tl.int32), 0)
        prefix = tl.where(count > 0, (count - 1).to(tl.int64) * CB + tail, 0)
        n = tl.where(live, tl.minimum(prefix, width), 0).to(tl.int32)
    else:
        pos = tl.load(positions + row).to(tl.int32)
        n = tl.minimum((pos + 1) // RATIO, width)
        n = tl.where(tl.load(valid + row) != 0, n, 0)
    lanes = tl.arange(0, K)
    dst = out + row * out_stride
    if n <= K:
        if CB:
            tl.store(dst + lanes, tl.where(lanes < n, _slot_position(crow, lanes, lanes < n, CB), -1))
        else:
            tl.store(dst + lanes, tl.where(lanes < n, lanes, -1))
    else:
        src = scores + row.to(tl.int64) * stride
        bins = tl.arange(0, 256)
        # pass 1: high byte
        hist = tl.zeros((256,), dtype=tl.int32)
        for start in range(0, n, BLOCK):
            idx = start + tl.arange(0, BLOCK)
            m = idx < n
            u = _orderable(tl.load(src + _score_at(idx, rank_stride, RANKS, GROUP), mask=m, other=0.0))
            hist += _masked_histogram(u >> 8, m, 256)
        total = tl.sum(hist, 0)
        suffix = total - (tl.cumsum(hist, 0) - hist)
        hi = tl.max(tl.where(suffix >= K, bins, -1), 0)
        want = K - tl.sum(tl.where(bins > hi, hist, 0), 0)
        # pass 2: low byte among the high-byte matches
        hist = tl.zeros((256,), dtype=tl.int32)
        for start in range(0, n, BLOCK):
            idx = start + tl.arange(0, BLOCK)
            m = idx < n
            u = _orderable(tl.load(src + _score_at(idx, rank_stride, RANKS, GROUP), mask=m, other=0.0))
            hist += _masked_histogram(u & 255, m & ((u >> 8) == hi), 256)
        total = tl.sum(hist, 0)
        suffix = total - (tl.cumsum(hist, 0) - hist)
        lo = tl.max(tl.where(suffix >= want, bins, -1), 0)
        want = want - tl.sum(tl.where(bins > lo, hist, 0), 0)
        threshold = hi * 256 + lo
        written = 0
        ties = 0
        for start in range(0, n, BLOCK):
            idx = start + tl.arange(0, BLOCK)
            m = idx < n
            u = _orderable(tl.load(src + _score_at(idx, rank_stride, RANKS, GROUP), mask=m, other=0.0))
            gt = (m & (u > threshold)).to(tl.int32)
            eq = (m & (u == threshold)).to(tl.int32)
            rank = ties + tl.cumsum(eq, 0) - eq
            take = gt | (eq & (rank < want).to(tl.int32))
            at = written + tl.cumsum(take, 0) - take
            if CB:
                tl.store(dst + at, _slot_position(crow, idx, take != 0, CB), mask=take != 0)
            else:
                tl.store(dst + at, idx, mask=take != 0)
            written += tl.sum(take, 0)
            ties += tl.sum(eq, 0)


def score_rows(scores, group=None):
    """(rows, width, row stride, rank stride, RANKS, GROUP) of a score operand: FP16 [rows, width] (unit column
    stride), or the rank-major shards [ranks, rows, width / ranks] whose key block b of ``group`` positions is block
    b // ranks of shard b % ranks (``index_shard``'s all-gathered rows; a contiguous rank chunk when ``group`` is
    width / ranks)."""
    if scores.dtype != torch.float16 or scores.stride(-1) != 1:
        raise ValueError("index top-k reads FP16 scores with unit column stride")
    if scores.ndim == 2:
        return scores.shape[0], scores.shape[1], scores.stride(0), 0, 1, 1
    if scores.ndim != 3 or group is None or group <= 0 or scores.shape[2] % group:
        raise ValueError("rank-major index scores need a key block that divides each shard")
    ranks, rows, part = scores.shape
    return rows, ranks * part, scores.stride(1), scores.stride(0), ranks, group


def index_topk(out, scores, positions, valid, ratio, k=512, *, group=None):
    """out[r] = ascending indices of the top-k of scores[r, :n_r], -1 padded,
    n_r = (positions[r] + 1) // ratio (0 for invalid rows). ``scores``: see ``score_rows``."""
    rows, width, stride, rank_stride, ranks, group = score_rows(scores, group)
    assert out.shape[1] == k
    _index_topk[(rows,)](
        scores,
        out,
        positions,
        valid,
        width,
        stride,
        out.stride(0),
        rank_stride,
        None,
        0,
        0,
        0,
        RATIO=ratio,
        K=k,
        BLOCK=1024,
        RANKS=ranks,
        GROUP=group,
        CB=0,
        num_warps=8,
    )
    return out


def candidate_topk(out, scores, positions, valid, ratio, limit, candidates, block, *, group=None):
    """Top-k positions (ascending, -1 padded) of the decoder candidate pool's compact slots: slot j of row r is
    position candidates[r, j // block] * block + j % block (``scores``: [rows, C * block] compact slot scores, or
    their rank-major shards, see ``score_rows``). One _index_topk launch computes mu_reindex's former glue
    exactly: lengths = where(valid, clamp((positions + 1) // ratio, 0, limit), 0); the ranked prefix
    candidate_lengths(candidates, lengths, block) (valid rows; capped at the compact width); slots mapped to
    positions as compact_to_positions does."""
    rows, width, stride, rank_stride, ranks, group = score_rows(scores, group)
    if (candidates.dtype != torch.int32 or candidates.stride(1) != 1 or candidates.shape[0] < rows
            or width != candidates.shape[1] * block or out.dtype != torch.int32 or out.stride(1) != 1):
        raise ValueError("candidate top-k needs int32 candidates covering the compact slots and int32 output")
    _index_topk[(rows,)](
        scores,
        out,
        positions,
        valid,
        width,
        stride,
        out.stride(0),
        rank_stride,
        candidates,
        candidates.stride(0),
        candidates.shape[1],
        limit,
        RATIO=ratio,
        K=out.shape[1],
        BLOCK=1024,
        RANKS=ranks,
        GROUP=group,
        CB=block,
        num_warps=8,
    )
    return out


SEG = 8192


@jit
def _row_length(positions, valid, width, row, RATIO: tl.constexpr):
    pos = tl.load(positions + row).to(tl.int32)
    n = tl.minimum((pos + 1) // RATIO, width)
    return tl.where(tl.load(valid + row) != 0, n, 0)


@jit(do_not_specialize=["width", "rank_stride"])
def _seg_hist(
    scores,
    positions,
    valid,
    width,
    stride,
    rank_stride,
    hist,
    meta,
    PASS: tl.constexpr,
    RATIO: tl.constexpr,
    K: tl.constexpr,
    SEGMENT: tl.constexpr,
    BLOCK: tl.constexpr,
    RANKS: tl.constexpr,
    GROUP: tl.constexpr,
):
    row, seg = tl.program_id(0), tl.program_id(1)
    n = _row_length(positions, valid, width, row, RATIO)
    first = seg * SEGMENT
    if (n > K) & (first < n):
        src = scores + row.to(tl.int64) * stride
        hi = tl.load(meta + row * 4)
        acc = tl.zeros((256,), dtype=tl.int32)
        for start in range(first, tl.minimum(first + SEGMENT, n), BLOCK):
            idx = start + tl.arange(0, BLOCK)
            m = idx < tl.minimum(first + SEGMENT, n)
            u = _orderable(tl.load(src + _score_at(idx, rank_stride, RANKS, GROUP), mask=m, other=0.0))
            if PASS == 1:
                acc += _masked_histogram(u >> 8, m, 256)
            else:
                acc += _masked_histogram(u & 255, m & ((u >> 8) == hi), 256)
        tl.atomic_add(hist + row * 256 + tl.arange(0, 256), acc)


@jit(do_not_specialize=["width"])
def _seg_select(
    hist,
    meta,
    out,
    positions,
    valid,
    width,
    out_stride,
    PASS: tl.constexpr,
    RATIO: tl.constexpr,
    K: tl.constexpr,
):
    row = tl.program_id(0)
    n = _row_length(positions, valid, width, row, RATIO)
    lanes = tl.arange(0, K)
    if n <= K:
        if PASS == 1:
            tl.store(out + row * out_stride + lanes, tl.where(lanes < n, lanes, -1))
    else:
        bins = tl.arange(0, 256)
        h = tl.load(hist + row * 256 + bins)
        total = tl.sum(h, 0)
        suffix = total - (tl.cumsum(h, 0) - h)
        want = K if PASS == 1 else tl.load(meta + row * 4 + 1)
        pick = tl.max(tl.where(suffix >= want, bins, -1), 0)
        left = want - tl.sum(tl.where(bins > pick, h, 0), 0)
        if PASS == 1:
            tl.store(meta + row * 4, pick)
            tl.store(meta + row * 4 + 1, left)
        else:
            tl.store(meta + row * 4 + 2, tl.load(meta + row * 4) * 256 + pick)
            tl.store(meta + row * 4 + 3, left)


@jit(do_not_specialize=["width", "rank_stride"])
def _seg_count(
    scores,
    positions,
    valid,
    width,
    stride,
    rank_stride,
    meta,
    counts,
    NSEG,
    RATIO: tl.constexpr,
    K: tl.constexpr,
    SEGMENT: tl.constexpr,
    BLOCK: tl.constexpr,
    RANKS: tl.constexpr,
    GROUP: tl.constexpr,
):
    row, seg = tl.program_id(0), tl.program_id(1)
    n = _row_length(positions, valid, width, row, RATIO)
    first = seg * SEGMENT
    gt = 0
    eq = 0
    if (n > K) & (first < n):
        src = scores + row.to(tl.int64) * stride
        threshold = tl.load(meta + row * 4 + 2)
        stop = tl.minimum(first + SEGMENT, n)
        for start in range(first, stop, BLOCK):
            idx = start + tl.arange(0, BLOCK)
            m = idx < stop
            u = _orderable(tl.load(src + _score_at(idx, rank_stride, RANKS, GROUP), mask=m, other=0.0))
            gt += tl.sum((m & (u > threshold)).to(tl.int32), 0)
            eq += tl.sum((m & (u == threshold)).to(tl.int32), 0)
    tl.store(counts + (row * NSEG + seg) * 2, gt)
    tl.store(counts + (row * NSEG + seg) * 2 + 1, eq)


@jit(do_not_specialize=["width", "rank_stride"])
def _seg_write(
    scores,
    out,
    positions,
    valid,
    width,
    stride,
    rank_stride,
    out_stride,
    meta,
    counts,
    NSEG,
    RATIO: tl.constexpr,
    K: tl.constexpr,
    SEGMENT: tl.constexpr,
    BLOCK: tl.constexpr,
    SEGS: tl.constexpr,
    RANKS: tl.constexpr,
    GROUP: tl.constexpr,
):
    row, seg = tl.program_id(0), tl.program_id(1)
    n = _row_length(positions, valid, width, row, RATIO)
    first = seg * SEGMENT
    if (n > K) & (first < n):
        j = tl.arange(0, SEGS)
        before = (j < seg) & (j < NSEG)
        gt_before = tl.sum(
            tl.where(before, tl.load(counts + (row * NSEG + j) * 2, j < NSEG, 0), 0), 0
        )
        eq_before = tl.sum(
            tl.where(
                before, tl.load(counts + (row * NSEG + j) * 2 + 1, j < NSEG, 0), 0
            ),
            0,
        )
        threshold = tl.load(meta + row * 4 + 2)
        want = tl.load(meta + row * 4 + 3)
        src = scores + row.to(tl.int64) * stride
        dst = out + row * out_stride
        stop = tl.minimum(first + SEGMENT, n)
        for start in range(first, stop, BLOCK):
            idx = start + tl.arange(0, BLOCK)
            m = idx < stop
            u = _orderable(tl.load(src + _score_at(idx, rank_stride, RANKS, GROUP), mask=m, other=0.0))
            g = (m & (u > threshold)).to(tl.int32)
            e = (m & (u == threshold)).to(tl.int32)
            ge = gt_before + tl.cumsum(g, 0) - g
            ee = eq_before + tl.cumsum(e, 0) - e
            take = (g != 0) | ((e != 0) & (ee < want))
            tl.store(dst + ge + tl.minimum(ee, want), idx, mask=take)
            gt_before += tl.sum(g, 0)
            eq_before += tl.sum(e, 0)


_SEG_WORK = {}


def index_topk_parallel(out, scores, positions, valid, ratio, k=512, *, group=None):
    """Same output as index_topk; segments of SEG scores run in parallel (few rows)."""
    rows, width, stride, rank_stride, ranks, group = score_rows(scores, group)
    assert out.shape[1] == k
    nseg = triton.cdiv(width, SEG)
    key = (scores.device, rows, nseg)
    if key not in _SEG_WORK:
        _SEG_WORK[key] = (
            torch.zeros(2, rows, 256, dtype=torch.int32, device=scores.device),
            torch.zeros(rows, 4, dtype=torch.int32, device=scores.device),
            torch.zeros(rows, nseg, 2, dtype=torch.int32, device=scores.device),
        )
    hist, meta, counts = _SEG_WORK[key]
    hist.zero_()
    grid = (rows, nseg)
    common = {"RATIO": ratio, "K": k}
    layout = {"RANKS": ranks, "GROUP": group}
    _seg_hist[grid](
        scores,
        positions,
        valid,
        width,
        stride,
        rank_stride,
        hist[0],
        meta,
        PASS=1,
        SEGMENT=SEG,
        **layout,
        BLOCK=1024,
        **common,
    )
    _seg_select[(rows,)](
        hist[0], meta, out, positions, valid, width, out.stride(0), PASS=1, **common
    )
    _seg_hist[grid](
        scores,
        positions,
        valid,
        width,
        stride,
        rank_stride,
        hist[1],
        meta,
        PASS=2,
        SEGMENT=SEG,
        **layout,
        BLOCK=1024,
        **common,
    )
    _seg_select[(rows,)](
        hist[1], meta, out, positions, valid, width, out.stride(0), PASS=2, **common
    )
    _seg_count[grid](
        scores,
        positions,
        valid,
        width,
        stride,
        rank_stride,
        meta,
        counts,
        nseg,
        SEGMENT=SEG,
        **layout,
        BLOCK=1024,
        **common,
    )
    _seg_write[grid](
        scores,
        out,
        positions,
        valid,
        width,
        stride,
        rank_stride,
        out.stride(0),
        meta,
        counts,
        nseg,
        SEGMENT=SEG,
        **layout,
        BLOCK=1024,
        SEGS=triton.next_power_of_2(nseg),
        **common,
    )
    return out
