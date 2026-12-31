# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Provenance: 1Cat-vLLM 4d57473db67eb77a13018d179e4d95169e82044f
#   vllm/models/deepseek_v41/index_topk.py (blob af2ac70f9e48e7cc8e0fbbbafb763b3a057bbf0c)
# ProviderOne changes (kernel arithmetic verbatim):
# - @triton.jit -> triton_utils.jit: the same JITFunction; launches add the SM70 Triton 3.2 profile options
#   (ptx_version=83, needed with CUDA 12.9 ptxas). Kernel arithmetic unchanged.
# - vllm.triton_utils -> triton_utils.
# - Triton 3.2 rewrite: tl.histogram has no `mask` argument in Triton 3.2 (upstream targets 3.6). Every masked
#   tl.histogram(x, 256, mask=m) is _masked_histogram(x, m, 256): the histogram of where(m, x, 0) minus the number
#   of masked-off lanes from bin 0. Integer counts, identical result (x is always in [0, 256) here).
# - ProviderOne additions (2026-12-04; selection arithmetic unchanged, only where a score is read and what index is
#   stored): every kernel reads score i of a row through _score_at, either a [rows, width] row (i itself) or the
#   all-gathered rank-major shards [ranks, rows, width / ranks] of the position-sharded indexer (index_shard), so
#   no position-order copy of the row is made; _index_topk's CB mode (candidate_topk) ranks the compact slots of the
#   decoder candidate pool, computing the live slot prefix in its prologue and storing positions instead of slots
#   (mu_reindex's candidate_lengths / compact_to_positions arithmetic).
# - ProviderOne additions (2026-12-05): index_topk_rows (_rows_hist / _rows_write), the same selection with every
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
def _row_extent(positions, valid, width, cand, cand_stride, n_cand, limit, row, RATIO: tl.constexpr,
                BLOCK: tl.constexpr, CB: tl.constexpr, PINNED: tl.constexpr):
    """The number of leading scores of the row that are ranked. Plain rows: min((position + 1) // RATIO, width) in
    int32 (0 for invalid rows). Compact candidate slots (candidate_topk): the live prefix of the row's slots is
    (count - 1) * CB + tail for count = #(cand >= 0), the visible length clamped to [0, limit] and tail the rows of
    its newest block (1..CB; CB when the length is 0), as candidate_lengths computes it; the slots are ranked over
    min(prefix, width) for valid rows. Without PINNED the ascending candidates need not hold the newest visible
    block: tail is then CB for a row that does not."""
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
    return n


@jit
def _store_short(dst, cand, cand_stride, row, n, K: tl.constexpr, CB: tl.constexpr):
    """A row of at most K ranked scores: all of them, ascending, then -1."""
    lanes = tl.arange(0, K)
    if CB:
        crow = cand + row.to(tl.int64) * cand_stride
        tl.store(dst + lanes, tl.where(lanes < n, _slot_position(crow, lanes, lanes < n, CB), -1))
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
    n = _row_extent(positions, valid, width, cand, cand_stride, n_cand, limit, row, RATIO, BLOCK, CB, PINNED)
    dst = out + row * out_stride
    if n <= K:
        _store_short(dst, cand, cand_stride, row, n, K, CB)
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
    launch, computes mu_reindex's former glue exactly: lengths = where(valid, clamp((positions + 1) // ratio, 0,
    limit), 0); the ranked prefix candidate_lengths(candidates, lengths, block) (valid rows; capped at the compact
    width); slots mapped to positions as compact_to_positions does. ``pinned=False``: ascending visible candidates
    that, unlike the pool, may lack a row's newest visible block; every slot of such a row is ranked."""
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
# short row in a wide class still spreads over its programs), in three launches: (1) high-byte histograms summed into
# the row's histogram; (2) low-byte histograms of the high-byte matches, stored per segment with the segment's count
# above the high byte; (3) the writes. The last program of a row to finish launch 1 or 2 (its ticket on the row's
# arrival counter) turns the sums into the next launch's inputs: launch 1's high byte and remainder, launch 2's
# threshold, remainder and every segment's (greater, equal) prefix. That is _index_topk's selection rule with its
# integer counts gathered across programs, so the output is identical. Each counter and row histogram is zero between
# calls (allocated zeroed, reset by the last program after use); no program waits for another.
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


@jit(do_not_specialize=["width", "rank_stride", "limit", "n_cand", "segments"])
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
    PASS: tl.constexpr,
    RATIO: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    RANKS: tl.constexpr,
    GROUP: tl.constexpr,
    CB: tl.constexpr,
    CHUNK: tl.constexpr,
    PINNED: tl.constexpr,
):
    row, seg = tl.program_id(0), tl.program_id(1)
    n = _row_extent(positions, valid, width, cand, cand_stride, n_cand, limit, row, RATIO, BLOCK, CB, PINNED)
    segment = _segment(n, BLOCK)
    first = seg * segment
    if n <= K:
        if PASS == 1:  # noqa: SIM102 (a compile-time pass, then a runtime segment test)
            if seg == 0:
                _store_short(out + row * out_stride, cand, cand_stride, row, n, K, CB)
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


@jit(do_not_specialize=["width", "rank_stride", "limit", "n_cand", "segments"])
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
    RATIO: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    RANKS: tl.constexpr,
    GROUP: tl.constexpr,
    CB: tl.constexpr,
    PINNED: tl.constexpr,
):
    row, seg = tl.program_id(0), tl.program_id(1)
    n = _row_extent(positions, valid, width, cand, cand_stride, n_cand, limit, row, RATIO, BLOCK, CB, PINNED)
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
        # Whole steps of 32 rows of 16 segments: prompt tiles have any row count, and each growth keeps a set.
        records, rows = -(-rows * segments // 512) * 512, -(-rows // 32) * 32
        need = (rows * 256, records * _HIST, records * 2, rows * 4, rows * 2)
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
                    pinned=True):
    """index_topk (or, with ``candidates``, candidate_topk's compact-slot ranking) with every row split over
    segment programs: the same output (see the section comment). ``scores``: see ``score_rows``."""
    rows, width, stride, rank_stride, ranks, group = score_rows(scores, group)
    if out.shape[0] < rows or out.shape[1] != k or out.dtype != torch.int32 or out.stride(1) != 1:
        raise ValueError("index top-k writes int32 [rows, k] with unit column stride")
    if not rows:
        return out
    segments = rows_programs(rows, width, scores.device)
    work = _ROWS_WORK.setdefault(scores.device, _RowsWork())
    row_hist, seg_hist, prefix, meta, arrive = work.get(scores.device, rows, segments)
    cb = 0 if candidates is None else block
    cand = (candidates, candidates.stride(0), candidates.shape[1]) if cb else (None, 0, 0)
    common = {"RATIO": ratio, "K": k, "BLOCK": 1024, "RANKS": ranks, "GROUP": group, "CB": cb, "PINNED": pinned,
              "num_warps": 8}
    head = (scores, out, positions, valid, width, stride, out.stride(0), rank_stride, *cand, limit)
    for step in (1, 2):
        _rows_hist[(rows, segments)](*head, row_hist, seg_hist, prefix, meta, arrive, segments, PASS=step,
                                     CHUNK=_CHUNK, **common)
    _rows_write[(rows, segments)](*head, prefix, meta, segments, **common)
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
