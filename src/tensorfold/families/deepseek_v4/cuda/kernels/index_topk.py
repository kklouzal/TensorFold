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
# - TensorFold additions (2026-12-05): index_topk_rows (_rows_hist / _rows_write), the same selection with every
#   row split over programs, for decode-sized frames; _index_topk's prologue and short-row store moved into the
#   shared helpers _row_extent / _store_short (same expressions).
"""Dynamic-length top-k for the V4.1 indexer (fp16 scores, ascending output)."""

import torch

from .triton_utils import jit, multiprocessors, tl, triton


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


@jit
def _local_count(n, rank, GROUP: tl.constexpr, WORLD: tl.constexpr):
    """How many of a row's first n scores (rank-major key blocks of GROUP: block b on rank b % WORLD, as block
    b // WORLD of its shard) ``rank`` holds: its blocks before n // GROUP and, if it holds that block, the n % GROUP
    scores of the partial one. They are the leading n_local scores of the rank's shard row."""
    n = tl.maximum(n, 0)
    full = n // GROUP
    return (full + WORLD - 1 - rank) // WORLD * GROUP + tl.where(full % WORLD == rank, n % GROUP, 0)


@jit
def _pack(u, idx, PACK: tl.constexpr):
    """A rank-local candidate: orderable score u (16 bits) above the shard index idx; int32 (PACK 16, idx < 2^16)
    or int64 (PACK 32)."""
    if PACK == 16:
        return (u << 16) | idx
    else:
        return (u.to(tl.int64) << 32) | idx.to(tl.int64)


@jit
def _row_extent(positions, valid, width, cand, cand_stride, n_cand, limit, row, rank, RATIO: tl.constexpr,
                BLOCK: tl.constexpr, CB: tl.constexpr, LOCAL: tl.constexpr, WORLD: tl.constexpr,
                PINNED: tl.constexpr):
    """The number of leading scores of the row that are ranked. Plain rows: min((position + 1) // RATIO, width) in int32 (0 for invalid rows); with LOCAL (a key-block size), ``rank``'s
    share of them in its shard row (``_local_count``; ``width`` is then the whole row's). Compact candidate slots
    (candidate_topk): the live prefix of the row's slots is (count - 1) * CB + tail for count = #(cand >= 0), the
    visible length clamped to [0, limit] and tail the rows of its newest block (1..CB; CB when the length is 0), as
    candidate_lengths computes it; the slots are ranked over min(prefix, width) for valid rows. Without PINNED the
    ascending candidates need not hold the newest visible block: tail is then CB for a row that does not."""
    if CB:
        crow = cand + row.to(tl.int64) * cand_stride
        pos = tl.load(positions + row).to(tl.int64)
        live = tl.load(valid + row) != 0
        length = tl.where(live, tl.minimum(tl.maximum((pos + 1) // RATIO, 0), limit), 0)
        tail = tl.where(length > 0, (length - 1) % CB + 1, CB)
        count = 0
        if PINNED:
            for start in range(0, n_cand, BLOCK):
                idx = start + tl.arange(0, BLOCK)
                count += tl.sum((tl.load(crow + idx, idx < n_cand, -1) >= 0).to(tl.int32), 0)
        else:
            newest = tl.where(length > 0, (length - 1) // CB, -2).to(tl.int32)
            held = 0
            for start in range(0, n_cand, BLOCK):
                idx = start + tl.arange(0, BLOCK)
                blk = tl.load(crow + idx, idx < n_cand, -1)
                count += tl.sum((blk >= 0).to(tl.int32), 0)
                held += tl.sum((blk == newest).to(tl.int32), 0)
            tail = tl.where(held > 0, tail, CB)
        prefix = tl.where(count > 0, (count - 1).to(tl.int64) * CB + tail, 0)
        n = tl.where(live, tl.minimum(prefix, width), 0).to(tl.int32)
    else:
        pos = tl.load(positions + row).to(tl.int32)
        n = tl.minimum((pos + 1) // RATIO, width)
        n = tl.where(tl.load(valid + row) != 0, n, 0)
        if LOCAL:
            n = _local_count(n, rank, LOCAL, WORLD)
    return n


@jit
def _store_short(dst, src, cand, cand_stride, row, n, K: tl.constexpr, CB: tl.constexpr, PACK: tl.constexpr):
    """A row of at most K ranked scores: all of them, ascending, then -1 (PACK: packed with their scores, read
    from the row ``src``)."""
    lanes = tl.arange(0, K)
    if CB:
        crow = cand + row.to(tl.int64) * cand_stride
        tl.store(dst + lanes, tl.where(lanes < n, _slot_position(crow, lanes, lanes < n, CB), -1))
    elif PACK:
        u = _orderable(tl.load(src + lanes, lanes < n, 0.0))
        tl.store(dst + lanes, tl.where(lanes < n, _pack(u, lanes, PACK), -1))
    else:
        tl.store(dst + lanes, tl.where(lanes < n, lanes, -1))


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
    PINNED: tl.constexpr,
):
    row = tl.program_id(0)
    n = _row_extent(positions, valid, width, cand, cand_stride, n_cand, limit, row, 0, RATIO, BLOCK, CB, 0, 1, PINNED)
    dst = out + row * out_stride
    if n <= K:
        _store_short(dst, scores, cand, cand_stride, row, n, K, CB, 0)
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
                tl.store(dst + at, _slot_position(cand + row.to(tl.int64) * cand_stride, idx, take != 0, CB),
                         mask=take != 0)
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
        PINNED=True,
        num_warps=8,
    )
    return out


def candidate_topk(out, scores, positions, valid, ratio, limit, candidates, block, *, group=None, pinned=True):
    """Top-k positions (ascending, -1 padded) of the decoder candidate pool's compact slots: slot j of row r is
    position candidates[r, j // block] * block + j % block (``scores``: [rows, C * block] compact slot scores, or
    their rank-major shards, see ``score_rows``). Up to ROWS_MAX rows ``index_topk_rows``, else one _index_topk
    launch, computes mu_reindex's former glue exactly: lengths = where(valid, clamp((positions + 1) // ratio, 0, limit), 0); the ranked prefix
    candidate_lengths(candidates, lengths, block) (valid rows; capped at the compact width); slots mapped to
    positions as compact_to_positions does. ``pinned=False``: ascending visible candidates that, unlike the pool, may
    lack a row's newest visible block; every slot of such a row is ranked."""
    rows, width, stride, rank_stride, ranks, group = score_rows(scores, group)
    if (candidates.dtype != torch.int32 or candidates.stride(1) != 1 or candidates.shape[0] < rows
            or width != candidates.shape[1] * block or out.dtype != torch.int32 or out.stride(1) != 1):
        raise ValueError("candidate top-k needs int32 candidates covering the compact slots and int32 output")
    if rows <= ROWS_MAX:
        return index_topk_rows(out, scores, positions, valid, ratio, out.shape[1], group=group,
                               candidates=candidates, block=block, limit=limit, pinned=pinned)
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
        PINNED=pinned,
        num_warps=8,
    )
    return out


# ------------------------------------------------------------------------------------- decode rows (2026-12-05)
# Decode and verify frames have few rows, so _index_topk's one program per row leaves most SMs idle while it walks
# the row three times. index_topk_rows gives every row P programs (``rows_programs``); each takes a contiguous
# segment of the row's live scores (ceil(n / P) rounded up to BLOCK, from the row's length n on the device, so a
# short row in a wide class still spreads over its programs), in three launches: (1) high-byte histograms summed into the row's histogram; (2) low-byte histograms of the
# high-byte matches, stored per segment with the segment's count above the high byte; (3) the writes. The last
# program of a row to finish launch 1 or 2 (its ticket on the row's arrival counter) turns the sums into the next
# launch's inputs: launch 1's high byte and remainder, launch 2's threshold, remainder and every segment's
# (greater, equal) prefix. That is _index_topk's selection rule with its integer counts gathered across programs,
# so the output is identical. Each counter and row histogram is zero between calls (allocated zeroed, reset by the
# last program after use); no program waits for another.
ROWS_MAX = 64           # rows per call that take index_topk_rows (decode / verify frames)
SEGMENT_MIN = 1024      # programs per row: at most one per SEGMENT_MIN scores of the width, ...
SEGMENTS_MAX = 128      # ... at most this many, ...
ROWS_WAVE = 4           # ... and about this many per SM over all rows, but at least 16 per row
_HIST = 257             # a launch-2 segment record: 256 low-byte bins, then the count above the high byte
_CHUNK = 16             # segment records the last program reads per step


@jit
def _segment(n, BLOCK: tl.constexpr):
    """Scores per program of a row of n ranked scores: ceil(n / P) rounded up to BLOCK (P = programs per row)."""
    per = (n + tl.num_programs(1) - 1) // tl.num_programs(1)
    return (per + BLOCK - 1) // BLOCK * BLOCK


@jit(do_not_specialize=["width", "rank_stride", "limit", "n_cand", "segments", "rank"])
def _rows_hist(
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
    row_hist,
    seg_hist,
    prefix,
    meta,
    arrive,
    segments,
    rank,
    PASS: tl.constexpr,
    RATIO: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    RANKS: tl.constexpr,
    GROUP: tl.constexpr,
    CB: tl.constexpr,
    CHUNK: tl.constexpr,
    LOCAL: tl.constexpr,
    WORLD: tl.constexpr,
    PACK: tl.constexpr,
    PINNED: tl.constexpr,
):
    row, seg = tl.program_id(0), tl.program_id(1)
    n = _row_extent(positions, valid, width, cand, cand_stride, n_cand, limit, row, rank, RATIO, BLOCK, CB, LOCAL,
                    WORLD, PINNED)
    segment = _segment(n, BLOCK)
    first = seg * segment
    if n <= K:
        if PASS == 1:  # noqa: SIM102 (a compile-time pass, then a runtime segment test)
            if seg == 0:
                _store_short(out + row * out_stride, scores + row.to(tl.int64) * stride, cand, cand_stride, row, n,
                             K, CB, PACK)
    elif first < n:
        bins = tl.arange(0, 256)
        stop = tl.minimum(first + segment, n)
        src = scores + row.to(tl.int64) * stride
        if PASS == 2:
            hi = tl.load(meta + row * 4)        # launch 1's high byte
        else:
            hi = 0                              # (launch 1's last program writes it: not read there)
        acc = tl.zeros((256,), dtype=tl.int32)
        above = 0
        for start in range(first, stop, BLOCK):
            idx = start + tl.arange(0, BLOCK)
            m = idx < stop
            u = _orderable(tl.load(src + _score_at(idx, rank_stride, RANKS, GROUP), mask=m, other=0.0))
            if PASS == 1:
                acc += _masked_histogram(u >> 8, m, 256)
            else:
                acc += _masked_histogram(u & 255, m & ((u >> 8) == hi), 256)
                above += tl.sum((m & ((u >> 8) > hi)).to(tl.int32), 0)
        record = seg_hist + (row * segments + seg).to(tl.int64) * 257
        if PASS == 1:
            tl.atomic_add(row_hist + row * 256 + bins, acc, sem="relaxed")
        else:
            tl.store(record + bins, acc)
            tl.store(record + 256, above)
        # every thread's histogram writes precede the ticket (barrier, then the ticket's gpu-scope release); the
        # last program's reads follow its acquire (L2 reads: .cg)
        tl.debug_barrier()
        ticket = tl.atomic_add(arrive + row * 2 + (PASS - 1), 1, sem="acq_rel", scope="gpu")
        live_segments = (n + segment - 1) // segment
        if ticket == live_segments - 1:
            if PASS == 1:
                hist = tl.load(row_hist + row * 256 + bins, cache_modifier=".cg")
                tl.store(row_hist + row * 256 + bins, tl.zeros((256,), dtype=tl.int32))
                total = tl.sum(hist, 0)
                suffix = total - (tl.cumsum(hist, 0) - hist)
                pick = tl.max(tl.where(suffix >= K, bins, -1), 0)
                tl.store(meta + row * 4, pick)
                tl.store(meta + row * 4 + 1, K - tl.sum(tl.where(bins > pick, hist, 0), 0))
            else:
                want = tl.load(meta + row * 4 + 1)
                chunk = tl.arange(0, CHUNK)
                base = seg_hist + (row * segments).to(tl.int64) * 257
                hist = tl.zeros((256,), dtype=tl.int32)
                for c0 in range(0, live_segments, CHUNK):
                    s = c0 + chunk
                    tile = tl.load(base + (s * 257)[:, None] + bins[None, :], (s < live_segments)[:, None], 0,
                                   cache_modifier=".cg")
                    hist += tl.sum(tile, 0)
                total = tl.sum(hist, 0)
                suffix = total - (tl.cumsum(hist, 0) - hist)
                lo = tl.max(tl.where(suffix >= want, bins, -1), 0)
                tl.store(meta + row * 4 + 2, hi * 256 + lo)
                tl.store(meta + row * 4 + 3, want - tl.sum(tl.where(bins > lo, hist, 0), 0))
                # every segment's count of scores above / at the threshold, then their exclusive prefix
                greater_carry = 0
                equal_carry = 0
                for c0 in range(0, live_segments, CHUNK):
                    s = c0 + chunk
                    live = s < live_segments
                    tile = tl.load(base + (s * 257)[:, None] + bins[None, :], live[:, None], 0, cache_modifier=".cg")
                    greater = tl.load(base + s * 257 + 256, live, 0, cache_modifier=".cg") + tl.sum(
                        tl.where(bins[None, :] > lo, tile, 0), 1)
                    equal = tl.sum(tl.where(bins[None, :] == lo, tile, 0), 1)
                    at = prefix + (row * segments + s).to(tl.int64) * 2
                    tl.store(at, greater_carry + tl.cumsum(greater, 0) - greater, live)
                    tl.store(at + 1, equal_carry + tl.cumsum(equal, 0) - equal, live)
                    greater_carry += tl.sum(greater, 0)
                    equal_carry += tl.sum(equal, 0)
            tl.store(arrive + row * 2 + (PASS - 1), 0)


@jit(do_not_specialize=["width", "rank_stride", "limit", "n_cand", "segments", "rank"])
def _rows_write(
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
    prefix,
    meta,
    segments,
    rank,
    RATIO: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    RANKS: tl.constexpr,
    GROUP: tl.constexpr,
    CB: tl.constexpr,
    LOCAL: tl.constexpr,
    WORLD: tl.constexpr,
    PACK: tl.constexpr,
    PINNED: tl.constexpr,
):
    row, seg = tl.program_id(0), tl.program_id(1)
    n = _row_extent(positions, valid, width, cand, cand_stride, n_cand, limit, row, rank, RATIO, BLOCK, CB, LOCAL,
                    WORLD, PINNED)
    segment = _segment(n, BLOCK)
    first = seg * segment
    if (n > K) & (first < n):
        threshold = tl.load(meta + row * 4 + 2)
        want = tl.load(meta + row * 4 + 3)
        at = prefix + (row * segments + seg).to(tl.int64) * 2
        greater = tl.load(at)
        equal = tl.load(at + 1)
        src = scores + row.to(tl.int64) * stride
        dst = out + row * out_stride
        stop = tl.minimum(first + segment, n)
        for start in range(first, stop, BLOCK):
            idx = start + tl.arange(0, BLOCK)
            m = idx < stop
            u = _orderable(tl.load(src + _score_at(idx, rank_stride, RANKS, GROUP), mask=m, other=0.0))
            g = (m & (u > threshold)).to(tl.int32)
            e = (m & (u == threshold)).to(tl.int32)
            ge = greater + tl.cumsum(g, 0) - g
            ee = equal + tl.cumsum(e, 0) - e
            take = (g != 0) | ((e != 0) & (ee < want))
            if CB:
                tl.store(dst + ge + tl.minimum(ee, want),
                         _slot_position(cand + row.to(tl.int64) * cand_stride, idx, take, CB), mask=take)
            elif PACK:
                tl.store(dst + ge + tl.minimum(ee, want), _pack(u, idx, PACK), mask=take)
            else:
                tl.store(dst + ge + tl.minimum(ee, want), idx, mask=take)
            greater += tl.sum(g, 0)
            equal += tl.sum(e, 0)


class _RowsWork:
    """index_topk_rows' scratch on one device, zeroed at allocation (row histograms and counters stay zero
    between calls). Grows outside graph capture only; a replaced set is kept, since captured graphs hold its
    addresses. One stream at a time (as every caller: the forward's stream)."""

    def __init__(self):
        self.sets = []

    def get(self, device, rows, segments):
        need = (rows * 256, rows * segments * _HIST, rows * segments * 2, rows * 4, rows * 2)
        if not self.sets or any(have.numel() < n for have, n in zip(self.sets[-1], need)):
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                raise RuntimeError("index_topk_rows scratch must be allocated by an eager run before graph capture")
            sizes = need if not self.sets else [max(have.numel(), n) for have, n in zip(self.sets[-1], need)]
            self.sets.append(tuple(torch.zeros(n, dtype=torch.int32, device=device) for n in sizes))
        return self.sets[-1]


_ROWS_WORK = {}


def rows_programs(rows, width, device):
    """Programs per row of index_topk_rows (rows of ``width`` scores). Beyond filling the SMs more programs only
    add histogram atomics and longer last-program reductions (measured 2026-12-05: 6 rows of 320K scores took
    137 us at 128 programs per row against 110 us for the former 40 segments)."""
    wave = triton.cdiv(ROWS_WAVE * multiprocessors(device), rows)
    return max(1, min(triton.cdiv(width, SEGMENT_MIN), SEGMENTS_MAX, max(16, wave)))


def index_topk_rows(out, scores, positions, valid, ratio, k=512, *, group=None, candidates=None, block=0, limit=0,
                    pinned=True, local=None):
    """index_topk (or, with ``candidates``, candidate_topk's compact-slot ranking) with every row split over
    segment programs: the same output (see the section comment). ``scores``: see ``score_rows``.

    ``local = (rank, world, group, width)``: ``scores`` [rows, width / world] is one rank's shard of rows of
    ``width`` scores (key block b of ``group`` scores is block b // world of shard b % world) and each row ranks the
    shard's share of the row's leading (position + 1) // ratio scores (``_local_count``); ``out`` (int32 for shards
    up to 2^16 scores, else int64) receives the top k as ``_pack``ed (orderable score, shard index) candidates in
    ascending shard order, -1 padded (``merge_topk``'s input)."""
    rows, width, stride, rank_stride, ranks, group = score_rows(scores, group)
    pack = 0 if local is None else (16 if width <= 1 << 16 else 32)
    dtype = {0: torch.int32, 16: torch.int32, 32: torch.int64}[pack]
    if out.shape[0] < rows or out.shape[1] != k or out.dtype != dtype or out.stride(1) != 1:
        raise ValueError(f"index top-k writes {dtype} [rows, k] with unit column stride")
    if local is not None and (candidates is not None or ranks != 1):
        raise ValueError("a rank-local top-k ranks one plain shard row per row")
    if not rows:
        return out
    segments = rows_programs(rows, width, scores.device)
    work = _ROWS_WORK.setdefault(scores.device, _RowsWork())
    row_hist, seg_hist, prefix, meta, arrive = work.get(scores.device, rows, segments)
    cb = 0 if candidates is None else block
    cand = (candidates, candidates.stride(0), candidates.shape[1]) if cb else (None, 0, 0)
    rank, world, local_group, width = (0, 1, 0, width) if local is None else local
    common = {"RATIO": ratio, "K": k, "BLOCK": 1024, "RANKS": ranks, "GROUP": group, "CB": cb, "LOCAL": local_group,
              "WORLD": world, "PACK": pack, "PINNED": pinned, "num_warps": 8}
    head = (scores, out, positions, valid, width, stride, out.stride(0), rank_stride, *cand, limit)
    for step in (1, 2):
        _rows_hist[(rows, segments)](*head, row_hist, seg_hist, prefix, meta, arrive, segments, rank, PASS=step,
                                     CHUNK=_CHUNK, **common)
    _rows_write[(rows, segments)](*head, prefix, meta, segments, rank, **common)
    return out


# ---------------------------------------------------------------------------- rank-local candidates (2026-12-05)
# The position-sharded decode indexer (index_shard) holds every row's scores split by key blocks over the ranks. The
# selection is the top K of the row under (orderable score descending, index ascending), a strict total order, so it
# lies in the union of every rank's top K of its own share (index_topk_rows with ``local``: the same order, since a
# shard keeps its scores in ascending index order). merge_topk ranks the gathered candidates (at most K per rank)
# and writes the selection exactly as the dense top-k does: ascending indices, -1 padded, all of a row's indices
# when it has at most K.
@jit
def _merge_load(cand, row, lists, j, n, rank_stride, row_stride, KC: tl.constexpr, GROUP: tl.constexpr,
                WORLD: tl.constexpr, PACK: tl.constexpr):
    """Candidates j of ranks ``lists`` (gathered [WORLD, rows, KC]) of ``row`` (n ranked scores): (live, orderable
    score, whole-row index). Rank r has min(_local_count(n, r), KC) candidates."""
    live = j < tl.minimum(_local_count(n, lists, GROUP, WORLD), KC)
    key = tl.load(cand + lists.to(tl.int64) * rank_stride + row.to(tl.int64) * row_stride + j, live, 0)
    if PACK == 16:
        u = (key >> 16) & 0xFFFF
        local = key & 0xFFFF
    else:
        u = (key >> 32).to(tl.int32) & 0xFFFF
        local = key.to(tl.int32)
    g = ((local // GROUP) * WORLD + lists) * GROUP + local % GROUP
    # candidates come from another process: an index outside the row never addresses the cells (memory bound
    # only; well-formed candidates are all inside)
    return live & (g >= 0) & (g < n), u, g


@jit(do_not_specialize=["width", "rank_stride", "row_stride", "out_stride", "cells_stride"])
def _merge_candidates(cand, out, positions, valid, cells, width, rank_stride, row_stride, out_stride, cells_stride,
                      RATIO: tl.constexpr, K: tl.constexpr, KC: tl.constexpr, LISTS: tl.constexpr,
                      GROUP: tl.constexpr, WORLD: tl.constexpr, PACK: tl.constexpr, CT: tl.constexpr):
    """One program per row. Rows of at most K scores: _store_short. Otherwise _index_topk's rule over the
    candidates: (1) two byte passes give the K-th largest orderable score T and how many of its ties are taken
    (``want``, lowest indices first); (2) the output slot of a candidate is _rows_write's ge + min(ee, want) with
    ge / ee its numbers of candidates above / at T with a smaller index. Those come from cells = the row's key
    blocks (block c on rank c % WORLD holds a run of that rank's ascending candidates): per-cell counts (one atomic
    per candidate at or above T, above in the high 16 bits, at in the low 16), the counts of all earlier cells
    minus the same rank's earlier cells, plus the candidates before it in its rank's list. ``cells`` [rows,
    >= ceil(width / GROUP)] is zeroed by the program itself (only this program uses its row)."""
    row = tl.program_id(0)
    n = _row_extent(positions, valid, width, None, 0, 0, 0, row, 0, RATIO, 1024, 0, 0, 1, True)
    dst = out + row * out_stride
    if n <= K:
        _store_short(dst, None, None, 0, row, n, K, 0, 0)
    else:
        lane = tl.arange(0, LISTS * KC)
        bins = tl.arange(0, 256)
        hist = tl.zeros((256,), dtype=tl.int32)
        for first in range(0, WORLD, LISTS):
            live, u, g = _merge_load(cand, row, first + lane // KC, lane % KC, n, rank_stride, row_stride, KC, GROUP,
                                     WORLD, PACK)
            hist += _masked_histogram(u >> 8, live, 256)
        total = tl.sum(hist, 0)
        suffix = total - (tl.cumsum(hist, 0) - hist)
        hi = tl.max(tl.where(suffix >= K, bins, -1), 0)
        want = K - tl.sum(tl.where(bins > hi, hist, 0), 0)
        hist = tl.zeros((256,), dtype=tl.int32)
        for first in range(0, WORLD, LISTS):
            live, u, g = _merge_load(cand, row, first + lane // KC, lane % KC, n, rank_stride, row_stride, KC, GROUP,
                                     WORLD, PACK)
            hist += _masked_histogram(u & 255, live & ((u >> 8) == hi), 256)
        total = tl.sum(hist, 0)
        suffix = total - (tl.cumsum(hist, 0) - hist)
        lo = tl.max(tl.where(suffix >= want, bins, -1), 0)
        want = want - tl.sum(tl.where(bins > lo, hist, 0), 0)
        threshold = hi * 256 + lo
        # per-cell counts (packed: above << 16 | at; at most K above and WORLD * KC at, so no field overflows)
        crow = cells + row.to(tl.int64) * cells_stride
        groups = (n + GROUP - 1) // GROUP
        tile = tl.arange(0, CT)[:, None] * WORLD + tl.arange(0, WORLD)[None, :]
        for c0 in range(0, groups, CT * WORLD):
            tl.store(crow + c0 + tile, tl.zeros((CT, WORLD), dtype=tl.int32), c0 + tile < groups)
        tl.debug_barrier()
        for first in range(0, WORLD, LISTS):
            live, u, g = _merge_load(cand, row, first + lane // KC, lane % KC, n, rank_stride, row_stride, KC, GROUP,
                                     WORLD, PACK)
            tl.atomic_add(crow + g // GROUP, tl.where(u > threshold, 65536, 1), mask=live & (u >= threshold),
                          sem="relaxed")
        tl.debug_barrier()
        mine = tl.zeros((WORLD,), dtype=tl.int32)
        every = 0
        for c0 in range(0, groups, CT * WORLD):
            counts = tl.load(crow + c0 + tile, c0 + tile < groups, 0, cache_modifier=".cg")
            sums = tl.sum(counts, 1)
            before = every + tl.cumsum(sums, 0) - sums
            earlier = before[:, None] + tl.cumsum(counts, 1) - counts
            own = mine[None, :] + tl.cumsum(counts, 0) - counts
            tl.store(crow + c0 + tile, earlier - own, c0 + tile < groups)
            mine += tl.sum(counts, 0)
            every += tl.sum(sums, 0)
        tl.debug_barrier()
        lists = tl.arange(0, LISTS)[:, None]
        j = tl.arange(0, KC)[None, :]
        for first in range(0, WORLD, LISTS):
            live, u, g = _merge_load(cand, row, first + lists, j, n, rank_stride, row_stride, KC, GROUP, WORLD, PACK)
            flag = tl.where(live & (u > threshold), 65536, tl.where(live & (u == threshold), 1, 0))
            ahead = tl.load(crow + g // GROUP, flag != 0, 0, cache_modifier=".cg") + tl.cumsum(flag, 1) - flag
            ge = ahead >> 16
            ee = ahead & 0xFFFF
            take = (flag == 65536) | ((flag == 1) & (ee < want))
            slot = ge + tl.minimum(ee, want)
            tl.store(dst + slot, g, mask=take & (slot >= 0) & (slot < K))     # bound: as above


def candidate_columns(k, part):
    """Candidates per rank of a rank-local top k over shards of ``part`` scores: k, or a shard's whole (padded)
    width when that is smaller."""
    return min(k, triton.next_power_of_2(part))


def candidate_dtype(part):
    return torch.int32 if part <= 1 << 16 else torch.int64


def merge_topk(out, cand, positions, valid, ratio, width, *, group):
    """out[r] = the top-k (k = out.shape[1]) ascending indices, -1 padded, of rows of ``width`` scores of which
    (positions + 1) // ratio are ranked (0 for invalid rows), from ``cand`` [WORLD, rows, KC]: every rank's
    ``index_topk_rows(..., local=(rank, WORLD, group, width))`` candidates (KC = ``candidate_columns``), gathered.
    Equal to index_topk / mu_topk.topk over the whole rows."""
    world, rows, kc = cand.shape
    k = out.shape[1]
    part = width // world
    if (cand.dtype != candidate_dtype(part) or cand.stride(2) != 1 or kc != candidate_columns(k, part)
            or width % (world * group) or out.dtype != torch.int32 or out.stride(1) != 1 or out.shape[0] < rows
            or k & (k - 1) or world * kc >= 1 << 16):
        raise ValueError("rank-local candidates do not match the merged top-k")
    if not rows:
        return out
    cells = torch.empty(rows, width // group, dtype=torch.int32, device=cand.device)
    # One program per row walks 4,096 candidates per step. Measured 2026-12-05 (8x V100 bench, 1M class at 175K
    # positions, 1 / 6 / 32 rows): the pool's 16,384 block candidates took 73-80 us at 16 warps against about
    # 105-110 us at 8 (4 warps: 152-156 us; 32: 88-124 us); the 4,096 position candidates 20-22 us at 8 and 16 warps
    # alike (4: 50 us). The output does not depend on the warps (integer arithmetic; checked in that bench).
    _merge_candidates[(rows,)](
        cand, out, positions, valid, cells, width, cand.stride(0), cand.stride(1), out.stride(0), cells.stride(0),
        RATIO=ratio, K=k, KC=kc, LISTS=min(world, max(1, 4096 // kc)), GROUP=group, WORLD=world,
        PACK=16 if cand.dtype == torch.int32 else 32, CT=128, num_warps=16 if world * kc > 4096 else 8)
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
