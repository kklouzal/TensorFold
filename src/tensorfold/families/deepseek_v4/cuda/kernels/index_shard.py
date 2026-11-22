# SPDX-License-Identifier: Apache-2.0
"""Position-sharded decode indexer for TP8 (TensorFold-owned; ledger candidate K4): every rank scores all 32
indexer heads over every 8th key block instead of its 4 heads over every key.

The TP8 layout gives each rank 4 of the 32 indexer heads (``idx_wq_b`` / ``idx_proj`` column shards). The
head-sharded decode scores (``mu_packed.index_scores``: 4 heads padded to a 16-head tile) unpack every packed
FP4 key on every rank and sum the per-rank partials with an FP32 all-reduce of [rows, width]. Here the ranks first
all-gather the rows' queries and head weights (FP16, 8 x [rows, 520] including alignment padding), used in place
without materializing a separate query/weight layout. Rank r then scores the key blocks
b (BN = 64 compressed positions) with b % 8 == r for all 32 heads (``_shard_scores``: ``_pk_index_scores``'
arithmetic per key block and head: unscaled E2M1 keys, one FP32 dot per 32-wide group, power-of-two scaling, FP16
round, ReLU, x weight, FP16 round), sums the 32 heads in FP32 and rounds once to FP16 (the head-sharded path sums
4 heads per rank, then the 8 rank partials, in FP32, and rounds once: the same values, summed in another order).
An FP16 all-gather of the [rows, width / 8] shards (a quarter of the FP32 all-reduce's bytes per rank) gives
every rank the whole row in rank-major block order; one copy restores position order and the head-sharded path's
own selection (``mu_topk.topk``: index_topk / index_topk_parallel) picks the top k. Each rank unpacks 1/8 of the keys and runs 4x fewer head dots than the padded head-sharded kernel.
"""

import torch

from .attention_ops import _e2m1_bits
from . import mu_topk
from .triton_utils import fma_dot, jit, tl, triton

WORLD = 8
BN = 64                 # compressed positions per key block (the shard unit)
HEADS = 32
QUERY_COLUMNS = 4 * 128
QUERY_PACKET = 520       # four FP16 weights plus padding for 16-byte rank/row alignment


@jit
def _pack_queries(query, weights, out, COLUMNS: tl.constexpr, STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    query_value = tl.load(query + row * COLUMNS + col, col < COLUMNS, 0.0)
    weight_value = tl.load(weights + row * 4 + col - COLUMNS, (col >= COLUMNS) & (col < COLUMNS + 4), 0.0)
    tl.store(out + row * STRIDE + col, tl.where(col < COLUMNS, query_value, weight_value), col < STRIDE)


def pack_queries(query, weights):
    if (query.ndim != 3 or query.shape[1:] != (4, 128) or query.dtype != torch.float16
            or weights.shape != (query.shape[0], 4) or weights.dtype != torch.float16
            or weights.device != query.device or not query.is_contiguous() or not weights.is_contiguous()):
        raise ValueError("V4.1 sharded indexer requires contiguous FP16 queries and weights for four heads")
    packet = torch.empty((query.shape[0], QUERY_PACKET), dtype=torch.float16, device=query.device)
    if query.shape[0]:
        _pack_queries[(query.shape[0],)](query, weights, packet, COLUMNS=QUERY_COLUMNS, STRIDE=QUERY_PACKET,
                                       BLOCK=1024, num_warps=4)
    return packet


@jit(do_not_specialize=["N_OUT", "TABLE_STRIDE"])
def _shard_scores(q, w, cache, block_table, positions, valid_tokens, token_req, out, N_OUT, TABLE_STRIDE, RANK,
                  PAGE: tl.constexpr, BLOCK_SIZE: tl.constexpr, RATIO: tl.constexpr, OFFSET: tl.constexpr,
                  H: tl.constexpr, BN_: tl.constexpr, BLOCKS: tl.constexpr, WORLD_: tl.constexpr,
                  Q_STRIDE: tl.constexpr = 0):
    """Scores of token t over its request's key blocks RANK, RANK + WORLD, ... into out[t, j * BN + i] (block j of
    this rank); _pk_index_scores' per-block arithmetic over H heads."""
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
        if Q_STRIDE:
            # Four consecutive heads belong to one rank; keep the gather's physical rank order.
            rank_row = ((h // 4) * tl.num_programs(0) + t) * Q_STRIDE
            row = (rank_row + (h % 4) * 128)[:, None]
            wv = tl.load(q + rank_row + 4 * 128 + h % 4).to(tl.float32)
        else:
            row = (t * H + h)[:, None] * 128
            wv = tl.load(w + t * H + h).to(tl.float32)
        qv0 = tl.load(q + row + d[None, :])
        qv1 = tl.load(q + row + 32 + d[None, :])
        qv2 = tl.load(q + row + 64 + d[None, :])
        qv3 = tl.load(q + row + 96 + d[None, :])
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


def eligible(heads: int, world: int, width: int) -> bool:
    return heads * world == HEADS and world == WORLD and width % (WORLD * BN) == 0


def select_decode(query, weights, positions, valid, token_req, cache, block_table, *, layout, source, ratio, width,
                  rank, comm, out=None, k=512):
    """Top-k compressed positions [T, k] int32 (ascending, -1 padded) of decode rows from this rank's indexer
    heads query [T, 4, 128] FP16 (after RoPE + FP4 QDQ) and weights [T, 4] FP16; ``comm.all_gather`` is the
    8-rank gather (every rank calls this with the same shapes)."""
    tokens = query.shape[0]
    device = query.device
    # 1. queries and head weights of all 32 heads (global head 4 r + i), one FP16 gather
    packed = pack_queries(query, weights)
    gathered = torch.empty((WORLD,) + tuple(packed.shape), dtype=torch.float16, device=device)
    comm.all_gather(packed, gathered)
    # 2. this rank's key blocks, all heads
    part = width // WORLD
    shard = torch.empty(tokens, part, dtype=torch.float16, device=device)
    ratio_, _rows, _c, i_offset = layout.regions[source]
    blocks = part // BN
    per = 4
    _shard_scores[(tokens, triton.cdiv(blocks, per))](
        gathered, None, cache, block_table, positions, valid, token_req, shard, shard.stride(0),
        block_table.stride(0), rank, PAGE=layout.page_bytes, BLOCK_SIZE=layout.block_size, RATIO=ratio_,
        OFFSET=i_offset, H=HEADS, BN_=BN, BLOCKS=per, WORLD_=WORLD, Q_STRIDE=QUERY_PACKET, num_warps=8)
    # 3. every rank: the whole rows (rank-major blocks -> position order), then the head-sharded path's selection
    rows = torch.empty((WORLD, tokens, part), dtype=torch.float16, device=device)
    comm.all_gather(shard, rows)
    return select_gathered(rows, positions, valid, ratio, out=out, k=k)


def select_gathered(rows, positions, valid, ratio, *, out=None, k=512):
    """Top-k [T, k] of the all-gathered shards rows [WORLD, T, width / WORLD] (rank-major key blocks)."""
    _, tokens, part = rows.shape
    scores = rows.view(WORLD, tokens, part // BN, BN).permute(1, 2, 0, 3).reshape(tokens, WORLD * part)
    result = out if out is not None else torch.empty(tokens, k, dtype=torch.int32, device=rows.device)
    return mu_topk.topk(result, scores, positions, valid, ratio, k)
