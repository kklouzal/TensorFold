# SPDX-License-Identifier: Apache-2.0
"""Position-sharded decode indexer for TP8 (TensorFold-owned; ledger candidate K4): every rank scores all 32
indexer heads over every 8th key block instead of its 4 heads over every key.

The TP8 layout gives each rank 4 of the 32 indexer heads (``idx_wq_b`` / ``idx_proj`` column shards). The
head-sharded decode scores (``mu_packed.index_scores``: 4 heads padded to a 16-head tile) unpack every packed
FP4 key on every rank and sum the per-rank partials with an FP32 all-reduce of [rows, width]. Here the ranks first
all-gather the rows' queries and head weights (FP16, 8 x [rows, 4 x 128 + 4]); rank r then scores the key blocks
b (BN = 64 compressed positions) with b % 8 == r for all 32 heads (``shard_scores``: ``_pk_index_scores``'
arithmetic per key block and head: unscaled E2M1 keys, one exact dot per 32-wide group, power-of-two scaling, FP16
round, ReLU, x weight, FP16 round; on the tensor cores, ``cuda/sm70/ds41_index_scores.cu``), sums the 32 heads in
FP32 and rounds once to FP16 (the head-sharded path sums 4 heads per rank, then the 8 rank partials, in FP32, and
rounds once: the same values, summed in another order).
An FP16 all-gather of the [rows, width / 8] shards (a quarter of the FP32 all-reduce's bytes per rank) gives
every rank the whole row in rank-major block order, and one launch picks the top k, reading the rank-major shards in
place (``ds41_index_select``: ``index_topk``'s order and output). Each rank unpacks 1/8 of the keys and runs 4x fewer
head dots than the padded head-sharded kernel. The rank's queries and head weights are written straight into the gather operand
(``query_buffer``) and the kernels read the gathered per-rank head groups through strides
(``mu_reindex.query_heads``): no packing or reordering copies. From RANK_LOCAL_MIN positions per row (the long
context classes) the shards are not gathered: each rank ranks its own shard and the ranks gather and merge only
their candidates (``select_rank_local``), with the same selection. Rows that fit the launch below take that instead.

Where the rows fit on the device together and their queries and scores in the gather's mailbox (on a V100 up to 64 rows of at
most 16,384 keys or pool slots, 50 of 32,768, 27 of 65,536, 14 of 131,072, 7 of 262,144 and none of 524,288), one launch does
all of this instead, with the same result (``ds41_indexer``). Whole rows that do not fit so take the launch's wide form, in which
the ranks exchange their own top k only (up to 40 rows of 524,288 keys, 20 of 1,048,576, 11 of these that publish a pool); the
steps above serve the rest.
"""

import torch

from .triton_utils import jit, on_triton_device, tl, triton

WORLD = 8
BN = 64                 # compressed positions per key block (the shard unit)
HEADS = 32
# Bytes a rank gathers without NCCL: 64 rows of the 32K class's shards (8 KiB a row), or of the 1M class's candidates (8) and
# pool blocks (4), in one gather up to 43 rows. In whole lines of 120 bytes: a row's shard takes 69 of them.
GATHER_BYTES = 64 * 69 * 120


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


def eligible(heads: int, world: int, width: int) -> bool:
    return heads * world == HEADS and world == WORLD and width % (WORLD * BN) == 0


def shard_scores(q, w, cache, block_table, positions, valid, token_req, out, *, layout, source, rank, used=None):
    """This rank's key blocks (b % WORLD == rank) of every row's scores, all heads, into FP16 out [T, width / WORLD]
    (``q`` / ``w``: ``mu_reindex.query_heads``). A valid row without a request (token_req < 0: padding under the Step
    contract) reads no keys, but the selection ranks its (position + 1) // ratio slots like any valid row's: they are
    set to -inf. Slots past a row's length, and invalid rows, stay unwritten. ``used``: ``ds41_index_scores.shard``."""
    from tensorfold.cuda.sm70 import ds41_index_scores

    from .mu_reindex import query_heads

    q, w, *_, heads, _per = query_heads(q, w)
    if (q.dtype != torch.float16 or heads != HEADS or out.dtype != torch.float16 or out.stride(1) != 1
            or out.shape[1] % BN):
        raise ValueError("position-sharded indexer scores need FP16 queries of all heads and FP16 key-block rows")
    ratio, _rows, _c, i_offset = layout.regions[source]
    return ds41_index_scores.shard(q, w, cache, block_table, positions, valid, token_req, out, ratio=ratio,
                                   block_size=layout.block_size, offset=i_offset, rank=rank, used=used)


def query_buffer(tokens, heads, device):
    """``select_decode``'s gather operand [T, heads * 128 + heads] FP16 and its two parts, written in place by the
    caller: this rank's indexer queries [T, heads, 128] (``rope_qdq(..., out=)``) and head weights [T, heads]
    (``head_weights(..., out=)``)."""
    packed = torch.empty(tokens, heads * 129, dtype=torch.float16, device=device)
    return packed, packed[:, :heads * 128].unflatten(1, (heads, 128)), packed[:, heads * 128:]


def select_decode(packed, positions, valid, token_req, cache, block_table, *, layout, source, ratio, width,
                  rank, comm, selection, out=None, k=512, hierarchy=None):
    """Top-k compressed positions [T, k] int32 (ascending, -1 padded) of decode rows from this rank's indexer
    heads: ``packed`` (``query_buffer``) holds the queries [T, 4, 128] FP16 (after RoPE + FP4 QDQ) and weights
    [T, 4] FP16; ``comm`` makes the 8-rank gathers (every rank calls this with the same shapes, and so takes the same
    path: ``ds41_indexer``'s one launch, or the steps below); ``selection``: ``ds41_index_select.Selection``."""
    tokens = packed.shape[0]
    heads = packed.shape[1] // 129
    device = packed.device
    from tensorfold.cuda.sm70 import ds41_indexer

    reads = hierarchy is not None and not hierarchy[2]      # a consumer layer of the pool: its rows are the pool's slots
    slots = hierarchy[0].shape[1] * hierarchy[1] if reads else width
    one = ds41_indexer.admitted(comm, tokens, slots)
    wide = not one and not reads and ds41_indexer.admitted(comm, tokens, slots, wide=True, publishes=hierarchy is not None)
    if one or wide:
        _ratio, _rows, _c, offset = layout.regions[source]
        pool = _pool(hierarchy, publish=not reads)
        result = out if out is not None else torch.empty(tokens, k, dtype=torch.int32, device=device)
        return ds41_indexer.select(packed, positions, valid, token_req, cache, block_table, result, comm=comm,
                                   scratch=selection.scratch, ratio=ratio, block_size=layout.block_size, offset=offset,
                                   width=width, pool=pool if reads else None, blocks=None if reads else pool, wide=wide)
    # 1. queries and head weights of all 32 heads (global head 4 r + i), one FP16 gather, read in place
    gathered = torch.empty((WORLD,) + tuple(packed.shape), dtype=torch.float16, device=device)
    comm.all_gather(packed, gathered)
    q_all = gathered[:, :, :heads * 128].unflatten(2, (heads, 128)).permute(1, 0, 2, 3)   # [T, WORLD, heads, 128]
    w_all = gathered[:, :, heads * 128:].permute(1, 0, 2)                                 # [T, WORLD, heads]
    if reads:
        return _select_candidates(q_all, w_all, positions, valid, token_req, cache, block_table, layout=layout,
                                  source=source, ratio=ratio, width=width, rank=rank, comm=comm, selection=selection,
                                  out=out, k=k, hierarchy=hierarchy)
    # 2. this rank's key blocks, all heads
    shard = torch.empty(tokens, width // WORLD, dtype=torch.float16, device=device)
    used = torch.empty(tokens, dtype=torch.int32, device=device) if width < RANK_LOCAL_MIN else None
    shard_scores(q_all, w_all, cache, block_table, positions, valid, token_req, shard, layout=layout, source=source,
                 rank=rank, used=used)
    if width >= RANK_LOCAL_MIN:
        return select_rank_local(shard, positions, valid, ratio, width, rank=rank, comm=comm, selection=selection,
                                 out=out, k=k, hierarchy=hierarchy)
    # 3. every rank: the rows as far as they are filled (rank-major blocks, read in place), then their selection
    rows = torch.empty((WORLD,) + tuple(shard.shape), dtype=torch.float16, device=device)
    comm.all_gather(shard, rows, used)
    return select_gathered(rows, positions, valid, ratio, selection=selection, out=out, k=k, hierarchy=hierarchy)


# Index widths (compressed positions per row) from which select_decode selects from rank-local candidates
# (select_rank_local) instead of all-gathering the whole score rows. Single-GPU bench 2026-12-05 of the Triton kernels
# that ds41_index_select replaced (gathers estimated): at the 32K class (widths 16,384 / 32,768) the gathered rows are
# 4-8 KiB per row and rank, as small as the candidates, and the dense top-k is faster than the local top-k + merge;
# at the 1M class (524,288 / 1,048,576) the gather shrinks 21-64x and the round (kernels + estimated gathers) is
# 0.1-3.6 ms faster at 1-32 rows, except 1 row at 30-40K positions (equal within 20 us).
RANK_LOCAL_MIN = 1 << 16


def _pool(hierarchy, publish=True):
    """The decoder candidate pool that a layer publishes (or reads), or None."""
    from tensorfold.cuda.sm70.ds41_index_select import BLOCK

    if hierarchy is None:
        return None
    if hierarchy[1] != BLOCK or hierarchy[2] != publish:
        raise ValueError(f"the decoder candidate pool has blocks of {BLOCK} positions, which one layer publishes")
    return hierarchy[0]


def candidate_columns(k, part):
    """Candidates a rank sends of its top k over a share of ``part`` scores: k, or the share's scores where they are fewer,
    padded to a power of two (the merge splits a list evenly over its threads)."""
    return min(k, triton.next_power_of_2(part))


def candidate_dtype(part):
    """A candidate is its score above its index in the share: INT32 up to 2^16 scores, else INT64."""
    return torch.int32 if part <= 1 << 16 else torch.int64


def select_rank_local(shard, positions, valid, ratio, width, *, rank, comm, selection, out=None, k=512, hierarchy=None):
    """``select_gathered``'s selection without gathering the rows: each rank ranks its own shard (the top k of its
    share of every row; for the pool source also its top blocks by their largest score), an all-gather assembles every
    rank's candidates (at most k (+ the pool size) per row and rank, whatever the width), and every rank merges them.
    Positions and blocks that exceed the small all-gather's mailbox (``comm.gather_bytes``) together, not each, take one
    all-gather each: NCCL's waits on an event, which the conditional graph nodes of a row menu cannot run
    (``dspark_graph.SpecShape._menu``).
    The selection of a row is the top k under (orderable score desc, position asc), a strict total order, so it lies
    in the union of the ranks' own top k: the result and the published pool are those of select_gathered, bit for
    bit. The collectives' shapes depend only on the frame (rows, width, k, pool) and the communicator's mailbox, so
    every rank issues the same ones."""
    from tensorfold.cuda.sm70 import ds41_index_select

    tokens, part = shard.shape
    device = shard.device
    columns = candidate_columns(k, part)
    words = 2 if candidate_dtype(part) == torch.int64 else 1        # int32 words per position candidate
    pool = _pool(hierarchy)
    lists = [columns * words]                                       # int32 columns of each candidate list
    if pool is not None:
        blocks = part // ds41_index_select.BLOCK
        lists.append(candidate_columns(pool.shape[1], blocks))
        if candidate_dtype(blocks) != torch.int32:
            raise ValueError("rank-local pool blocks are packed into int32 candidates")
    separate = 4 * tokens * max(lists) <= comm.gather_bytes < 4 * tokens * sum(lists)
    operands = [torch.empty(tokens, wide, dtype=torch.int32, device=device)
                for wide in (lists if separate else [sum(lists)])]
    sends = operands if separate else operands[0].split(lists, 1)
    selection.rank(sends[0].view(candidate_dtype(part)), shard, positions, valid, ratio, width, group=BN, world=WORLD,
                   rank=rank, blocks=None if pool is None else sends[1])
    gathered = []
    for operand in operands:
        gathered.append(torch.empty((WORLD,) + tuple(operand.shape), dtype=torch.int32, device=device))
        comm.all_gather(operand, gathered[-1])
    if not separate:
        gathered = gathered[0].split(lists, 2)
    result = out if out is not None else torch.empty(tokens, k, dtype=torch.int32, device=device)
    return ds41_index_select.merge(result, gathered[0].view(candidate_dtype(part)), positions, valid, ratio, width,
                                   group=BN, blocks=None if pool is None else gathered[1], blocks_out=pool)


def select_gathered(rows, positions, valid, ratio, *, selection, out=None, k=512, hierarchy=None):
    """Top-k [T, k] of the all-gathered shards rows [WORLD, T, width / WORLD] (rank-major key blocks of BN
    positions: the selection reads them in place), and the pool a source layer publishes."""
    tokens, part = rows.shape[1:]
    result = out if out is not None else torch.empty(tokens, k, dtype=torch.int32, device=rows.device)
    return selection.rank(result, rows, positions, valid, ratio, WORLD * part, group=BN, blocks=_pool(hierarchy))


def _select_candidates(q_all, w_all, positions, valid, token_req, cache, block_table, *, layout, source, ratio, width,
                       rank, comm, selection, out, k, hierarchy):
    """A consumer layer of the decoder candidate pool: score only the pool's slots. Rank r scores the candidate
    blocks c with c % 8 == r for all 32 heads (``mu_reindex.candidate_scores`` over the strided view
    ``candidates[:, r::8]``: ``shard_scores``' per-key arithmetic, FP32 head sum, one FP16 round; -inf at dead
    slots and rows), one FP16 all-gather assembles the compact slots rank-major (candidate block c is block c // 8
    of shard c % 8), and the selection picks the top k from them in place. The compact scores equal those
    ``select_ranked`` compacts from the full row (dead slots -inf), so the selection is the same; each rank scores 1/8
    of the pool instead of 1/8 of every visible key. The pool's live blocks are a prefix (ascending ids, -1 padded),
    so interleaving gives every rank an eighth of them whatever the context, and the kernel skips the dots of the dead
    blocks."""
    from .mu_reindex import candidate_scores

    candidates, block = _pool(hierarchy, publish=False), hierarchy[1]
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
    return selection.rank(result, rows, positions, valid, ratio, width, group=block, pool=candidates)
