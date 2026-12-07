# SPDX-License-Identifier: Apache-2.0
"""Position-sharded decode indexer for TP8 (TensorFold-owned; ledger candidate K4): every rank scores all 32
indexer heads over every 8th key block instead of its 4 heads over every key.

The TP8 layout gives each rank 4 of the 32 indexer heads (``idx_wq_b`` / ``idx_proj`` column shards). The
head-sharded decode scores (``mu_packed.index_scores``: 4 heads padded to a 16-head tile) unpack every packed
FP4 key on every rank and sum the per-rank partials with an FP32 all-reduce of [rows, width]. Here the ranks first
all-gather the rows' queries and head weights (FP16, 8 x [rows, 4 x 128 + 4]); rank r then scores the key blocks
b (BN = 64 compressed positions) with b % 8 == r for all 32 heads (``_shard_scores``: ``_pk_index_scores``'
arithmetic per key block and head: unscaled E2M1 keys, one FP32 dot per 32-wide group, power-of-two scaling, FP16
round, ReLU, x weight, FP16 round), sums the 32 heads in FP32 and rounds once to FP16 (the head-sharded path sums
4 heads per rank, then the 8 rank partials, in FP32, and rounds once: the same values, summed in another order).
An FP16 all-gather of the [rows, width / 8] shards (a quarter of the FP32 all-reduce's bytes per rank) gives
every rank the whole row in rank-major block order, and the head-sharded path's own selection (``mu_topk.topk``:
index_topk / index_topk_parallel) picks the top k, reading the rank-major shards in place
(``index_topk.score_rows``). Each rank unpacks 1/8 of the keys and runs 4x fewer head dots than the padded
head-sharded kernel. The rank's queries and head weights are written straight into the gather operand
(``query_buffer``) and the kernels read the gathered per-rank head groups through strides
(``mu_reindex.query_heads``): no packing or reordering copies. From RANK_LOCAL_MIN positions per row (the long
context classes) the shards are not gathered: each rank ranks its own shard and the ranks gather and merge only
their candidates (``select_rank_local``), with the same selection.
"""

import torch

from . import mu_topk
from .attention_ops import _e2m1_bits
from .triton_utils import fma_dot, jit, multiprocessors, on_triton_device, tl, triton

WORLD = 8
BN = 64                 # compressed positions per key block (the shard unit)
HEADS = 32


HEAD_WEIGHT_ROWS = 64     # decode / verify frames up to 64 rows; larger frames and prompt chunks keep cuBLAS


@jit(do_not_specialize=["X_STRIDE", "OUT_STRIDE"])
def _head_weights(x, w, out, X_STRIDE, OUT_STRIDE, K: tl.constexpr, BLOCK: tl.constexpr):
    """out[t, h] = FP16(sum_k x[t, k] w[h, k] / 64): one program per (row, head), FP32 products and sum."""
    t, h = tl.program_id(0), tl.program_id(1)
    index = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), tl.float32)
    for first in range(triton.cdiv(K, BLOCK)):
        k = first * BLOCK + index
        a = tl.load(x + t.to(tl.int64) * X_STRIDE + k, k < K, 0).to(tl.float32)
        acc += a * tl.load(w + h * K + k, k < K, 0).to(tl.float32)
    tl.store(out + t * OUT_STRIDE + h, (tl.sum(acc, 0) * (1.0 / 64.0)).to(tl.float16))


def head_weights(x, weight, out=None):
    """The indexer's per-head weights ``(x @ weight.T) / 64`` as FP16 [rows, heads] (``weight``: this rank's FP16
    [heads, hidden] ``idx_proj`` shard), into ``out`` (any row stride; e.g. ``query_buffer``'s view) or a new
    tensor. cuBLAS runs the decode-sized product as one 32-thread block (~89 us per call on V100, 8 indexer layers
    per step); one program per (row, head) takes a few us. Up to HEAD_WEIGHT_ROWS rows, a row's value is independent
    of the row count (one FP32 reduction order per row); more rows keep cuBLAS (rounded to FP16, then scaled: the
    same up to rounding order)."""
    rows, k = x.shape
    if out is not None and (out.shape != (rows, weight.shape[0]) or out.dtype != torch.float16 or out.stride(1) != 1):
        raise ValueError("indexer head weights are written to FP16 [rows, heads] with unit column stride")
    if not on_triton_device(x) or rows > HEAD_WEIGHT_ROWS or x.stride(1) != 1 or not weight.is_contiguous():
        weights = torch.matmul(x, weight.t()) * (1.0 / 64.0)
        return weights if out is None else out.copy_(weights)
    if out is None:
        out = torch.empty(rows, weight.shape[0], dtype=torch.float16, device=x.device)
    if rows:
        _head_weights[(rows, weight.shape[0])](x, weight, out, x.stride(0), out.stride(0), K=k, BLOCK=1024)
    return out


@jit(do_not_specialize=["N_OUT", "SHARD_BLOCKS", "TABLE_STRIDE", "Q_ROW", "Q_GROUP", "W_ROW", "W_GROUP"])
def _shard_scores(q, w, cache, block_table, positions, valid_tokens, token_req, out, N_OUT, SHARD_BLOCKS,
                  TABLE_STRIDE, RANK, Q_ROW, Q_GROUP, W_ROW, W_GROUP,
                  PAGE: tl.constexpr, BLOCK_SIZE: tl.constexpr, RATIO: tl.constexpr, OFFSET: tl.constexpr,
                  H: tl.constexpr, HR: tl.constexpr, BN_: tl.constexpr, WORLD_: tl.constexpr):
    """Scores of token t over its request's key blocks RANK, RANK + WORLD, ... into out[t, j * BN + i] (block j of
    this rank); _pk_index_scores' per-block arithmetic over H heads. Head h's query row is
    q + t * Q_ROW + (h // HR) * Q_GROUP + (h % HR) * 128, its weight likewise in w (``mu_reindex.query_heads``).
    The row's P = num_programs(1) programs stride over its live blocks (j = part, part + P, ...: the blocks whose
    first position is before the row's end, at most SHARD_BLOCKS), so live work spreads over every program whatever
    the row's length; programs past the live blocks only read the row's coordinates.
    A valid row without a request (token_req < 0: padding under the Step contract) reads no keys, but the
    selection ranks its (position + 1) // RATIO slots like any valid row's (it reads ``valid`` and ``positions``,
    not token_req): those slots are set to -inf (the dead-slot value of ``mu_reindex.candidate_scores``) in a
    loop of their own, so no slot the selection reads is left unwritten. TensorFold's Step builders give every
    row a request (decode-graph padding rows are position 0 of the scratch slot: no slot to rank), so the fill
    loop runs no iteration in serving."""
    t, part = tl.program_id(0), tl.program_id(1)
    r = tl.load(token_req + t).to(tl.int64)
    position = tl.load(positions + t).to(tl.int64)
    valid = tl.load(valid_tokens + t) != 0
    end = tl.where(valid & (r >= 0), (position + 1) // RATIO, 0)
    unowned = tl.where(valid & (r < 0), (position + 1) // RATIO, 0)
    unowned_blocks = tl.minimum(tl.maximum(unowned - RANK * BN_ + WORLD_ * BN_ - 1, 0) // (WORLD_ * BN_), SHARD_BLOCKS)
    for j in range(part, unowned_blocks, tl.num_programs(1)):
        n = (j * WORLD_ + RANK) * BN_ + tl.arange(0, BN_)
        tl.store(out + t.to(tl.int64) * N_OUT + j * BN_ + tl.arange(0, BN_),
                 tl.full((BN_,), float("-inf"), tl.float16), n < unowned)
    ROWS: tl.constexpr = BLOCK_SIZE // RATIO
    # live blocks j: (j * WORLD + RANK) * BN < end, j < SHARD_BLOCKS
    blocks = tl.minimum(tl.maximum(end - RANK * BN_ + WORLD_ * BN_ - 1, 0) // (WORLD_ * BN_), SHARD_BLOCKS)
    for _ in range((part < blocks).to(tl.int32)):      # 0/1-trip loop around the dots (sm70 codegen, as upstream)
        h = tl.arange(0, H)
        d = tl.arange(0, 32)
        row = (t.to(tl.int64) * Q_ROW + (h // HR) * Q_GROUP + (h % HR) * 128)[:, None]
        qv0 = tl.load(q + row + d[None, :])
        qv1 = tl.load(q + row + 32 + d[None, :])
        qv2 = tl.load(q + row + 64 + d[None, :])
        qv3 = tl.load(q + row + 96 + d[None, :])
        wv = tl.load(w + t.to(tl.int64) * W_ROW + (h // HR) * W_GROUP + h % HR).to(tl.float32)
        for j in range(part, blocks, tl.num_programs(1)):
            n = (j * WORLD_ + RANK) * BN_ + tl.arange(0, BN_)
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


def eligible(heads: int, world: int, width: int) -> bool:
    return heads * world == HEADS and world == WORLD and width % (WORLD * BN) == 0


def shard_scores(q, w, cache, block_table, positions, valid, token_req, out, *, layout, source, rank):
    """This rank's key blocks (b % WORLD == rank) of every row's scores, all heads, into FP16 out [T, width / WORLD]
    (``q`` / ``w``: ``mu_reindex.query_heads``)."""
    from .mu_reindex import query_heads

    q, w, q_row, q_group, w_row, w_group, heads, per = query_heads(q, w)
    tokens, part = out.shape
    if q.dtype != torch.float16 or heads != HEADS or out.dtype != torch.float16 or out.stride(1) != 1 or part % BN:
        raise ValueError("position-sharded indexer scores need FP16 queries of all heads and FP16 key-block rows")
    ratio, _rows, _c, i_offset = layout.regions[source]
    if tokens:
        _shard_scores[(tokens, shard_programs(tokens, part // BN, out.device))](
            q, w, cache, block_table, positions, valid, token_req, out, out.stride(0), part // BN,
            block_table.stride(0), rank,
            q_row, q_group, w_row, w_group, PAGE=layout.page_bytes, BLOCK_SIZE=layout.block_size, RATIO=ratio,
            OFFSET=i_offset, H=HEADS, HR=per, BN_=BN, WORLD_=WORLD, num_warps=8)
    return out


SHARD_WAVE = 16     # programs per SM a launch aims for (rows x programs per row)


def shard_programs(tokens, blocks, device):
    """Programs per row of ``_shard_scores``: one per key block of the shard while rows x blocks fit SHARD_WAVE
    programs per SM, else that many programs in all, each striding over the row's live blocks. The kernel holds one
    8-warp program per V100 SM (255 registers) and a block takes ~15 us, so long rows want many programs to even
    out the last wave, while programs past every row's live blocks still cost a launch slot each (measured
    2026-12-05, 8x V100 bench: 16 per SM beat 4 and 8 at 175K-640K positions and equalled them at 8K; one program per
    block of the 1M class was 2-3x slower at 8K)."""
    return max(1, min(blocks, triton.cdiv(SHARD_WAVE * multiprocessors(device), tokens)))


def query_buffer(tokens, heads, device):
    """``select_decode``'s gather operand [T, heads * 128 + heads] FP16 and its two parts, written in place by the
    caller: this rank's indexer queries [T, heads, 128] (``rope_qdq(..., out=)``) and head weights [T, heads]
    (``head_weights(..., out=)``)."""
    packed = torch.empty(tokens, heads * 129, dtype=torch.float16, device=device)
    return packed, packed[:, :heads * 128].unflatten(1, (heads, 128)), packed[:, heads * 128:]


def select_decode(packed, positions, valid, token_req, cache, block_table, *, layout, source, ratio, width,
                  rank, comm, out=None, k=512, hierarchy=None):
    """Top-k compressed positions [T, k] int32 (ascending, -1 padded) of decode rows from this rank's indexer
    heads: ``packed`` (``query_buffer``) holds the queries [T, 4, 128] FP16 (after RoPE + FP4 QDQ) and weights
    [T, 4] FP16; ``comm.all_gather`` is the 8-rank gather (every rank calls this with the same shapes)."""
    tokens = packed.shape[0]
    heads = packed.shape[1] // 129
    device = packed.device
    # 1. queries and head weights of all 32 heads (global head 4 r + i), one FP16 gather, read in place
    gathered = torch.empty((WORLD,) + tuple(packed.shape), dtype=torch.float16, device=device)
    comm.all_gather(packed, gathered)
    q_all = gathered[:, :, :heads * 128].unflatten(2, (heads, 128)).permute(1, 0, 2, 3)   # [T, WORLD, heads, 128]
    w_all = gathered[:, :, heads * 128:].permute(1, 0, 2)                                 # [T, WORLD, heads]
    if hierarchy is not None and not hierarchy[2]:
        return _select_candidates(q_all, w_all, positions, valid, token_req, cache, block_table, layout=layout,
                                  source=source, ratio=ratio, width=width, rank=rank, comm=comm, out=out, k=k,
                                  hierarchy=hierarchy)
    # 2. this rank's key blocks, all heads
    shard = torch.empty(tokens, width // WORLD, dtype=torch.float16, device=device)
    shard_scores(q_all, w_all, cache, block_table, positions, valid, token_req, shard, layout=layout, source=source,
                 rank=rank)
    if width >= RANK_LOCAL_MIN:
        return select_rank_local(shard, positions, valid, ratio, width, rank=rank, comm=comm, out=out, k=k,
                                 hierarchy=hierarchy)
    # 3. every rank: the whole rows (rank-major blocks, read in place), then the head-sharded path's selection
    rows = torch.empty((WORLD,) + tuple(shard.shape), dtype=torch.float16, device=device)
    comm.all_gather(shard, rows)
    return select_gathered(rows, positions, valid, ratio, out=out, k=k, hierarchy=hierarchy)


# Index widths (compressed positions per row) from which select_decode selects from rank-local candidates
# (select_rank_local) instead of all-gathering the whole score rows. Single-GPU bench 2026-12-05
# (ds41_rank_local_topk_bench, gathers estimated): at the 32K class (widths 16,384 / 32,768) the gathered rows are
# 4-8 KiB per row and rank, as small as the candidates, and the dense top-k is faster than the local top-k + merge;
# at the 1M class (524,288 / 1,048,576) the gather shrinks 21-64x and the round (kernels + estimated gathers) is
# 0.1-3.6 ms faster at 1-32 rows, except 1 row at 30-40K positions (equal within 20 us).
RANK_LOCAL_MIN = 1 << 16


def select_rank_local(shard, positions, valid, ratio, width, *, rank, comm, out=None, k=512, hierarchy=None):
    """``select_gathered``'s selection without gathering the rows: each rank ranks its own shard (the top k of its
    share of every row, ``index_topk.index_topk_rows`` with ``local``; for the pool source also its top blocks of
    the block maxima, ``mu_reindex.local_block_scores``), one all-gather assembles every rank's candidates (at most
    k (+ the pool size) per row and rank, whatever the width), and every rank merges them (``merge_topk``). The
    selection of a row is the top k under (orderable score desc, position asc), a strict total order, so it lies in
    the union of the ranks' own top k: the result and the published pool are those of select_gathered, bit for bit.
    The collective's shape depends only on the frame (rows, width, k, pool), so every rank issues the same one."""
    from .index_topk import candidate_columns, candidate_dtype, index_topk_rows, merge_topk

    tokens, part = shard.shape
    device = shard.device
    columns = candidate_columns(k, part)
    words = 2 if candidate_dtype(part) == torch.int64 else 1        # int32 words per position candidate
    publish = hierarchy is not None
    if publish:
        from .mu_reindex import local_block_scores

        candidates, block, _ = hierarchy
        if BN % block or width % block:
            raise ValueError("the decoder candidate pool's blocks must split the key blocks")
        bpart = part // block
        block_columns = candidate_columns(candidates.shape[1], bpart)
        if candidate_dtype(bpart) != torch.int32:
            raise ValueError("rank-local pool blocks are packed into int32 candidates")
    send = torch.empty(tokens, columns * words + (block_columns if publish else 0), dtype=torch.int32, device=device)
    mine = send[:, :columns * words].view(candidate_dtype(part))
    index_topk_rows(mine, shard, positions, valid, ratio, columns, local=(rank, WORLD, BN, width))
    if publish:
        scores, reach = local_block_scores(shard, positions, valid, ratio, width, rank, block, world=WORLD, group=BN)
        index_topk_rows(send[:, columns * words:], scores, reach, valid, 1, block_columns,
                        local=(rank, WORLD, BN // block, width // block))
    gathered = torch.empty((WORLD,) + tuple(send.shape), dtype=torch.int32, device=device)
    comm.all_gather(send, gathered)
    result = out if out is not None else torch.empty(tokens, k, dtype=torch.int32, device=device)
    merge_topk(result, gathered[:, :, :columns * words].view(candidate_dtype(part)), positions, valid, ratio, width,
               group=BN)
    if publish:
        merge_topk(candidates, gathered[:, :, columns * words:], reach, valid, 1, width // block, group=BN // block)
    return result


def select_gathered(rows, positions, valid, ratio, *, out=None, k=512, hierarchy=None):
    """Top-k [T, k] of the all-gathered shards rows [WORLD, T, width / WORLD] (rank-major key blocks of BN
    positions: the selection reads them in place, ``index_topk.score_rows``)."""
    tokens = rows.shape[1]
    result = out if out is not None else torch.empty(tokens, k, dtype=torch.int32, device=rows.device)
    if hierarchy is not None:
        from .mu_reindex import select_ranked

        candidates, block, publish = hierarchy
        return select_ranked(result, rows, positions, valid, ratio, mu_topk.topk,
                             candidates=candidates, block=block, publish=publish, group=BN)
    return mu_topk.topk(result, rows, positions, valid, ratio, k, group=BN)


def _select_candidates(q_all, w_all, positions, valid, token_req, cache, block_table, *, layout, source, ratio, width,
                       rank, comm, out, k, hierarchy):
    """A consumer layer of the decoder candidate pool: score only the pool's slots. Rank r scores the candidate
    blocks c with c % 8 == r for all 32 heads (``mu_reindex._rx_scores`` over the strided view
    ``candidates[:, r::8]``: ``_shard_scores``' per-key arithmetic, FP32 head sum, one FP16 round; -inf at dead
    slots and rows), one FP16 all-gather assembles the compact slots rank-major (candidate block c is block c // 8
    of shard c % 8), and ``index_topk.candidate_topk`` (``mu_reindex.select_ranked``'s compact ranker) picks the top
    k from them in place. The compact scores equal those ``select_ranked`` compacts from the full row (dead slots
    -inf), so the selection is the same; each rank scores 1/8 of the pool instead of 1/8 of every visible key.
    The pool's live blocks are a prefix (ascending ids, -1 padded), so interleaving gives every rank an eighth of
    them whatever the context, and ``_rx_scores`` skips the dots of the dead tiles."""
    from .index_topk import candidate_topk
    from .mu_reindex import candidate_scores

    candidates, block, _ = hierarchy
    tokens, blocks = candidates.shape
    if blocks % WORLD:
        raise ValueError("the decoder candidate pool must split evenly over the ranks")
    per = blocks // WORLD
    shard = torch.empty((tokens, per * block), dtype=torch.float16, device=q_all.device)
    candidate_scores(q_all, w_all, cache, block_table, positions, valid, token_req, candidates[:, rank::WORLD],
                     layout=layout, layer=source, block=block, out=shard, fill=True)
    rows = torch.empty((WORLD, tokens, per * block), dtype=torch.float16, device=q_all.device)
    comm.all_gather(shard, rows)
    result = out if out is not None else torch.empty((tokens, k), dtype=torch.int32, device=q_all.device)
    return candidate_topk(result, rows, positions, valid, ratio, width, candidates, block, group=block)
