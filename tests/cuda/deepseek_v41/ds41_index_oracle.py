"""Test oracle: the decode index pipeline's kernels as they were before the 2026-12-05 occupancy changes (ProviderOne
python-0.6 af01a846, verbatim apart from the wrapper names below), kept to prove the replacements bit-exact.

- ``_shard_scores`` / ``shard_scores``: index_shard's position-sharded scores, 4 key blocks per program;
- ``_rx_scores`` / ``candidate_scores``: mu_reindex's candidate-slot scores, DECODE_BLOCKS (mu_packed's 4) tiles
  of 64 slots per program, contiguous candidate columns, no dead-tile skip;
- ``_index_topk`` / ``index_topk`` / ``candidate_topk``: index_topk's one program per row (with its helpers);
- ``topk``: mu_topk.topk's former dispatch (``index_topk_parallel`` above 16384 scores, else ``index_topk``);
- ``select_decode``: index_shard.select_decode / select_gathered / _select_candidates for all 8 ranks at once
  (contiguous candidate chunks per rank), the collectives replaced by stacking the ranks' operands.
"""

import torch

from providerone.families.deepseek_v4.cuda.kernels import mu_packed as pk
from providerone.families.deepseek_v4.cuda.kernels.attention_ops import _e2m1_bits
from providerone.families.deepseek_v4.cuda.kernels.index_topk import index_topk_parallel, score_rows
from providerone.families.deepseek_v4.cuda.kernels.mu_reindex import LOG, query_heads, select_ranked
from providerone.families.deepseek_v4.cuda.kernels.triton_utils import fma_dot, jit, tl, triton

WORLD = 8
BN = 64
HEADS = 32
SEG_MIN = 16384
DECODE_BLOCKS = 4         # mu_packed.DECODE_BLOCKS at af01a846


# --------------------------------------------------------------------------------------- index_shard (scores)
@jit(do_not_specialize=["N_OUT", "TABLE_STRIDE", "Q_ROW", "Q_GROUP", "W_ROW", "W_GROUP"])
def _shard_scores(q, w, cache, block_table, positions, valid_tokens, token_req, out, N_OUT, TABLE_STRIDE, RANK,
                  Q_ROW, Q_GROUP, W_ROW, W_GROUP,
                  PAGE: tl.constexpr, BLOCK_SIZE: tl.constexpr, RATIO: tl.constexpr, OFFSET: tl.constexpr,
                  H: tl.constexpr, HR: tl.constexpr, BN_: tl.constexpr, BLOCKS: tl.constexpr, WORLD_: tl.constexpr):
    """Scores of token t over its request's key blocks RANK, RANK + WORLD, ... into out[t, j * BN + i] (block j of
    this rank); _pk_index_scores' per-block arithmetic over H heads. Head h's query row is
    q + t * Q_ROW + (h // HR) * Q_GROUP + (h % HR) * 128, its weight likewise in w (``mu_reindex.query_heads``)."""
    t, part = tl.program_id(0), tl.program_id(1)
    r = tl.load(token_req + t).to(tl.int64)
    position = tl.load(positions + t).to(tl.int64)
    live = (tl.load(valid_tokens + t) != 0) & (r >= 0)
    end = tl.where(live, (position + 1) // RATIO, 0)
    ROWS: tl.constexpr = BLOCK_SIZE // RATIO
    first_j = part * BLOCKS
    for _ in range(((first_j * WORLD_ + RANK) * BN_ < end).to(tl.int32)):
        h = tl.arange(0, H)
        d = tl.arange(0, 32)
        row = (t.to(tl.int64) * Q_ROW + (h // HR) * Q_GROUP + (h % HR) * 128)[:, None]
        qv0 = tl.load(q + row + d[None, :])
        qv1 = tl.load(q + row + 32 + d[None, :])
        qv2 = tl.load(q + row + 64 + d[None, :])
        qv3 = tl.load(q + row + 96 + d[None, :])
        wv = tl.load(w + t.to(tl.int64) * W_ROW + (h // HR) * W_GROUP + h % HR).to(tl.float32)
        for j in range(first_j, first_j + BLOCKS):
            n0 = (j * WORLD_ + RANK) * BN_
            for _live in range((n0 < end).to(tl.int32)):      # 0/1-trip loop around the dots (sm70 codegen, as upstream)
                n = n0 + tl.arange(0, BN_)
                inside = n < end
                page = tl.load(block_table + r * TABLE_STRIDE + n // ROWS, inside, -1).to(tl.int64)
                inside &= page >= 0
                base = cache + page * PAGE + OFFSET + (n % ROWS).to(tl.int64) * 68
                b16 = tl.arange(0, 16)
                acc = tl.zeros((H, BN_), tl.float32)
                for g in tl.static_range(4):
                    qv = qv0 if g == 0 else (qv1 if g == 1 else (qv2 if g == 2 else qv3))
                    byte = tl.load(base[:, None] + g * 16 + b16[None, :], inside[:, None], 0).to(tl.int32)
                    lo = _e2m1_bits(byte & 7) | (((byte >> 3) & 1).to(tl.uint32) << 31)
                    hi = _e2m1_bits((byte >> 4) & 7) | (((byte >> 7) & 1).to(tl.uint32) << 31)
                    pair = tl.join(lo.to(tl.float32, bitcast=True), hi.to(tl.float32, bitcast=True))
                    kv = tl.reshape(pair, (BN_, 32)).to(tl.float16)  # unscaled E2M1, exact
                    piece = fma_dot(qv, tl.trans(kv))
                    exponent = tl.load(base + 64 + g, inside, 127).to(tl.int32)
                    acc += piece * (exponent << 23).to(tl.float32, bitcast=True)[None, :]
                score = tl.maximum(acc.to(tl.float16).to(tl.float32), 0.0)
                score = (score * wv[:, None]).to(tl.float16).to(tl.float32)
                total = tl.sum(score, 0)
                tl.store(out + t.to(tl.int64) * N_OUT + j * BN_ + tl.arange(0, BN_), total.to(tl.float16), n < end)


def shard_scores(q, w, cache, block_table, positions, valid, token_req, out, *, layout, source, rank):
    """This rank's key blocks (b % WORLD == rank) of every row's scores, all heads, into FP16 out [T, width / WORLD]
    (``q`` / ``w``: ``mu_reindex.query_heads``)."""
    q, w, q_row, q_group, w_row, w_group, heads, per = query_heads(q, w)
    tokens, part = out.shape
    if q.dtype != torch.float16 or heads != HEADS or out.dtype != torch.float16 or out.stride(1) != 1 or part % BN:
        raise ValueError("position-sharded indexer scores need FP16 queries of all heads and FP16 key-block rows")
    ratio, _rows, _c, i_offset = layout.regions[source]
    blocks = part // BN
    per_program = 4
    if tokens:
        _shard_scores[(tokens, triton.cdiv(blocks, per_program))](
            q, w, cache, block_table, positions, valid, token_req, out, out.stride(0), block_table.stride(0), rank,
            q_row, q_group, w_row, w_group, PAGE=layout.page_bytes, BLOCK_SIZE=layout.block_size, RATIO=ratio,
            OFFSET=i_offset, H=HEADS, HR=per, BN_=BN, BLOCKS=per_program, WORLD_=WORLD, num_warps=8)
    return out


# ---------------------------------------------------------------------------------- mu_reindex (pool scores)
@jit(do_not_specialize=["N_OUT", "TABLE_STRIDE", "CAND_STRIDE", "Q_ROW", "Q_GROUP", "W_ROW", "W_GROUP"])
def _rx_scores(
    q,
    w,
    cache,
    block_table,
    positions,
    valid_tokens,
    token_req,
    cand,
    out,
    N_OUT,
    TABLE_STRIDE,
    CAND_STRIDE,
    Q_ROW,
    Q_GROUP,
    W_ROW,
    W_GROUP,
    PAGE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    RATIO: tl.constexpr,
    OFFSET: tl.constexpr,
    H: tl.constexpr,
    HB: tl.constexpr,
    HR: tl.constexpr,
    BN: tl.constexpr,
    BLOCKS: tl.constexpr,
    CB: tl.constexpr,
    FILL: tl.constexpr,
):
    """Reindex scores of token t at its candidate slots j: position cand[t, j // CB]
    * CB + j % CB. Per key block: local_mu_packed._pk_index_scores' arithmetic
    verbatim (unscaled E2M1 FP16 keys, one dot per 32-group, FP32 power-of-two
    scaling, FP16 round, ReLU, x weight, FP16 round, head sum, FP16 store).
    ProviderOne: head h's query row is q + t * Q_ROW + (h // HR) * Q_GROUP + (h % HR) * 128 (its weight likewise
    in w), so the all-gathered per-rank head groups are read in place; FILL stores -inf at every slot the
    scores do not cover (dead slots and dead rows) instead of leaving it unset."""
    t, part = tl.program_id(0), tl.program_id(1)
    r = tl.load(token_req + t).to(tl.int64)
    position = tl.load(positions + t).to(tl.int64)
    live = (tl.load(valid_tokens + t) != 0) & (r >= 0)
    end = tl.where(live, (position + 1) // RATIO, 0)
    first = part * BLOCKS * BN
    stop = tl.minimum(first + BLOCKS * BN, N_OUT)
    ROWS: tl.constexpr = BLOCK_SIZE // RATIO
    # 0/1-trip loop instead of a branch around the dots (sm70 codegen).
    for _ in range(((end > 0) & (first < N_OUT)).to(tl.int32)):
        h = tl.arange(0, HB)
        d = tl.arange(0, 32)
        head = (h < H)[:, None]
        row = (t.to(tl.int64) * Q_ROW + (h // HR) * Q_GROUP + (h % HR) * 128)[:, None]
        qv0 = tl.load(q + row + d[None, :], head, 0.0)
        qv1 = tl.load(q + row + 32 + d[None, :], head, 0.0)
        qv2 = tl.load(q + row + 64 + d[None, :], head, 0.0)
        qv3 = tl.load(q + row + 96 + d[None, :], head, 0.0)
        wv = tl.load(w + t.to(tl.int64) * W_ROW + (h // HR) * W_GROUP + h % HR, h < H, 0.0).to(tl.float32)
        for j0 in range(first, stop, BN):
            j = j0 + tl.arange(0, BN)
            blk = tl.load(cand + t.to(tl.int64) * CAND_STRIDE + j // CB, j < N_OUT, -1).to(tl.int64)
            n = blk * CB + j % CB
            inside = (blk >= 0) & (n < end)
            page = tl.load(
                block_table + r * TABLE_STRIDE + n // ROWS, inside, -1
            ).to(tl.int64)
            inside &= page >= 0
            base = cache + page * PAGE + OFFSET + (n % ROWS).to(tl.int64) * 68
            b16 = tl.arange(0, 16)
            acc = tl.zeros((HB, BN), tl.float32)
            for g in tl.static_range(4):
                qv = qv0 if g == 0 else (qv1 if g == 1 else (qv2 if g == 2 else qv3))
                byte = tl.load(
                    base[:, None] + g * 16 + b16[None, :], inside[:, None], 0
                ).to(tl.int32)
                lo = _e2m1_bits(byte & 7) | (((byte >> 3) & 1).to(tl.uint32) << 31)
                hi = _e2m1_bits((byte >> 4) & 7) | (((byte >> 7) & 1).to(tl.uint32) << 31)
                pair = tl.join(
                    lo.to(tl.float32, bitcast=True), hi.to(tl.float32, bitcast=True)
                )
                kv = tl.reshape(pair, (BN, 32)).to(tl.float16)  # unscaled E2M1, exact
                piece = fma_dot(qv, tl.trans(kv))
                exponent = tl.load(base + 64 + g, inside, 127).to(tl.int32)
                acc += piece * (exponent << 23).to(tl.float32, bitcast=True)[None, :]
            score = tl.maximum(acc.to(tl.float16).to(tl.float32), 0.0)
            score = (score * wv[:, None]).to(tl.float16).to(tl.float32)
            total = tl.sum(tl.where(head, score, 0.0), 0)
            # FP16 out: the overlay's FP16 store; FP32 out (TP8): the unrounded head sum (see mu_packed).
            if FILL:
                tl.store(out + t.to(tl.int64) * N_OUT + j,
                         tl.where(inside, total, float("-inf")).to(out.dtype.element_ty), j < N_OUT)
            else:
                tl.store(out + t.to(tl.int64) * N_OUT + j, total.to(out.dtype.element_ty), inside)
    if FILL:
        for _ in range(((end <= 0) & (first < N_OUT)).to(tl.int32)):
            for j0 in range(first, stop, BN):
                j = j0 + tl.arange(0, BN)
                tl.store(out + t.to(tl.int64) * N_OUT + j,
                         tl.full((BN,), float("-inf"), tl.float32).to(out.dtype.element_ty), j < N_OUT)


def candidate_scores(q, weights, cache, block_table, positions, valid_tokens, token_req, cand, *, layout, layer, block, out,
                     fill=False):
    """Rank-local reindex scores [T, cand.shape[1] * block] FP16, or FP32 unrounded head sums (dead slots unset;
    -inf with ``fill``). ``q`` / ``weights``: see ``query_heads``."""
    pk._check(cache, block_table, layout.page_bytes)
    ratio, _rows, _c, i_offset = layout.regions[layer]
    tokens = q.shape[0]
    q, weights, q_row, q_group, w_row, w_group, heads, per = query_heads(q, weights)
    width = cand.shape[1] * block
    if (
        q.dtype != torch.float16
        or out.shape[0] < tokens
        or out.shape[1] != width
        or out.dtype not in (torch.float16, torch.float32)
        or out.stride(1) != 1
        or out.stride(0) != width        # _rx_scores' N_OUT is both the row stride and the slot count
        or cand.dtype != torch.int32
        or cand.stride(1) != 1
        or heads > 64
    ):
        raise ValueError(f"{LOG}: reindex score shapes")
    bn = 64
    if tokens:
        _rx_scores[(tokens, triton.cdiv(width, bn * DECODE_BLOCKS))](
            q,
            weights,
            cache,
            block_table,
            positions,
            valid_tokens,
            token_req,
            cand,
            out,
            out.stride(0),
            block_table.stride(0),
            cand.stride(0),
            q_row,
            q_group,
            w_row,
            w_group,
            PAGE=layout.page_bytes,
            BLOCK_SIZE=layout.block_size,
            RATIO=ratio,
            OFFSET=i_offset,
            H=heads,
            HB=max(16, triton.next_power_of_2(heads)),
            HR=per,
            BN=bn,
            BLOCKS=DECODE_BLOCKS,
            CB=block,
            FILL=fill,
            num_warps=8,  # as 87's indexer (sm_70: 128 registers)
        )
    return out


# ------------------------------------------------------------------------------------------------ index_topk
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


def topk(out, scores, positions, valid, ratio, k=512, *, group=None):
    """mu_topk.topk's former dispatch."""
    if score_rows(scores, group)[1] > SEG_MIN:
        return index_topk_parallel(out, scores, positions, valid, ratio, k, group=group)
    return index_topk(out, scores, positions, valid, ratio, k, group=group)


# ------------------------------------------------------------------------------- the former select_decode
def select_decode(q_all, w_all, positions, valid, token_req, cache, block_table, *, layout, source, ratio, width,
                  k=512, hierarchy=None):
    """[T, k] of the former 8-rank pipeline from the all-gathered queries / weights (``query_heads`` layouts);
    publishing layers fill ``hierarchy[0]``. Also returns the gathered score rows [WORLD, T, part]."""
    tokens = q_all.shape[0]
    device = q_all.device
    result = torch.empty(tokens, k, dtype=torch.int32, device=device)
    if hierarchy is not None and not hierarchy[2]:
        candidates, block, _ = hierarchy
        per = candidates.shape[1] // WORLD
        rows = torch.empty((WORLD, tokens, per * block), dtype=torch.float16, device=device)
        for rank in range(WORLD):
            candidate_scores(q_all, w_all, cache, block_table, positions, valid, token_req,
                             candidates[:, rank * per:(rank + 1) * per], layout=layout, layer=source, block=block,
                             out=rows[rank], fill=True)
        return candidate_topk(result, rows, positions, valid, ratio, width, candidates, block,
                              group=per * block), rows
    # the slots shard_scores leaves unwritten (a request-less row's too) rank -inf, not whatever the memory held
    rows = torch.full((WORLD, tokens, width // WORLD), float("-inf"), dtype=torch.float16, device=device)
    for rank in range(WORLD):
        shard_scores(q_all, w_all, cache, block_table, positions, valid, token_req, rows[rank], layout=layout,
                     source=source, rank=rank)
    if hierarchy is not None:
        candidates, block, publish = hierarchy
        return select_ranked(result, rows, positions, valid, ratio, topk, candidates=candidates, block=block,
                             publish=publish, group=BN), rows
    return topk(result, rows, positions, valid, ratio, k, group=BN), rows
