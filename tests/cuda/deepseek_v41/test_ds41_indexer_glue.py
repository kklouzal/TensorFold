"""Bit-exactness of the decode indexer glue fusions (2026-12-04) against the expressions they replaced, kept here
verbatim as the oracle (CUDA, or CPU under TRITON_INTERPRET=1):

- top-k reading the all-gathered rank-major shards in place vs the position-order copy;
- index_topk.candidate_topk vs mu_reindex's lengths + candidate_lengths + top-k + compact_to_positions;
- candidate_scores' -inf fill and strided head reads vs the -inf-filled shard over permuted query / weight copies;
- index_shard.select_decode (8 ranks simulated) vs the former cat / permute / copy pipeline, end to end;
- the in-place query / weight gather operand vs torch.cat;
- quant_rope.apply_rope(shift=) vs the clamped shifted positions tensor.
"""

import pytest
import torch
from test_ds41_index_shard import build

from providerone.cuda.sm70.ds41_index_select import Selection
from providerone.families.deepseek_v4.cuda.kernels import index_shard as ish
from providerone.families.deepseek_v4.cuda.kernels import mu_reindex, mu_topk
from providerone.families.deepseek_v4.cuda.kernels.index_topk import candidate_topk, index_topk, index_topk_parallel
from providerone.families.deepseek_v4.cuda.kernels.quant_rope import apply_rope, rope_table
from providerone.families.deepseek_v4.cuda.kernels.rope_qdq import rope_qdq
from providerone.families.deepseek_v4.cuda.kernels.triton_utils import INTERPRET

DEVICE = "cpu" if INTERPRET else "cuda"
pytestmark = pytest.mark.skipif(not INTERPRET and not torch.cuda.is_available(), reason="CUDA or TRITON_INTERPRET")
WORLD, BN = ish.WORLD, ish.BN


# ------------------------------------------------------------------------- oracle: the replaced expressions
def old_lengths(positions, valid, ratio, width):
    return torch.where(valid != 0, ((positions + 1) // ratio).clamp(min=0, max=width), 0)


def old_candidate_lengths(cand, n, block):
    count = (cand >= 0).sum(1).to(torch.int64)
    last = torch.div(n - 1, block, rounding_mode="floor")
    tail = n - last * block
    return torch.where(count > 0, (count - 1) * block + tail, torch.zeros_like(count))


def old_compact_to_positions(picked, cand, block):
    j = picked.to(torch.int64)
    safe = j.clamp_min(0)
    blk = cand.to(torch.int64).gather(1, torch.div(safe, block, rounding_mode="floor"))
    position = blk * block + safe % block
    return torch.where(j >= 0, position, torch.full_like(position, -1)).to(torch.int32)


def old_position_order(rows):
    world, tokens, part = rows.shape
    return rows.view(world, tokens, part // BN, BN).permute(1, 2, 0, 3).reshape(tokens, world * part)


def old_candidate_rank(compact, positions, valid, ratio, width, cand, block, k):
    picked = torch.empty((compact.shape[0], k), dtype=torch.int32, device=compact.device)
    lengths = old_lengths(positions, valid, ratio, width)
    mu_topk.topk(picked, compact.contiguous(), old_candidate_lengths(cand, lengths, block) - 1, valid, 1, k)
    return old_compact_to_positions(picked, cand, block)


def old_query_heads(gathered, heads):
    tokens = gathered.shape[1]
    q_all = gathered[:, :, :heads * 128].reshape(WORLD, tokens, heads, 128).permute(1, 0, 2, 3).reshape(
        tokens, WORLD * heads, 128).contiguous()
    w_all = gathered[:, :, heads * 128:].permute(1, 0, 2).reshape(tokens, WORLD * heads).contiguous()
    return q_all, w_all


def bits(x):
    return x.view(torch.int16) if x.dtype == torch.float16 else x.view(torch.int32)


def tied_scores(shape, seed):
    """FP16 scores with many ties and some -inf."""
    g = torch.Generator().manual_seed(seed)
    scores = (torch.randint(-12, 12, shape, generator=g).half() * 0.25)
    scores[torch.rand(shape, generator=g) < 0.05] = float("-inf")
    return scores.to(DEVICE)


# ----------------------------------------------------------------------------------------------- top-k reads
@pytest.mark.parametrize("rows,part", [(5, 512), (3, 4096)])
def test_rank_major_topk_reads_the_shards_in_place(rows, part):
    shards = tied_scores((WORLD, rows, part), part)
    width = WORLD * part
    positions = torch.tensor([width - 1, width + 100, 700, 0, 2 * width - 3][:rows], device=DEVICE)
    valid = torch.tensor([True, True, True, True, False][:rows], device=DEVICE)
    for ratio in (1, 2):
        for topk in (index_topk, index_topk_parallel, mu_topk.topk):
            want = torch.empty(rows, 512, dtype=torch.int32, device=DEVICE)
            got = torch.empty_like(want)
            topk(want, old_position_order(shards), positions, valid, ratio, 512)
            topk(got, shards, positions, valid, ratio, 512, group=BN)
            assert torch.equal(got, want), (topk.__name__, ratio)


@pytest.mark.skipif(INTERPRET, reason="the selection is a CUDA kernel")
def test_rank_major_publish_and_consume_match_the_position_order_copy():
    rows, part, blocks, block = 4, 256, 64, 8
    width = WORLD * part
    positions = torch.tensor([width - 1, 1500, 515, 9], device=DEVICE)
    valid = torch.tensor([True, True, True, False], device=DEVICE)
    published = None
    for seed, publish in ((1, True), (2, False)):
        shards = tied_scores((WORLD, rows, part), seed)
        want_cand = torch.full((rows, blocks), -7, dtype=torch.int32, device=DEVICE)
        got_cand = want_cand.clone()
        if not publish:
            want_cand.copy_(published)
            got_cand.copy_(published)
        want = torch.empty(rows, 128, dtype=torch.int32, device=DEVICE)
        got = torch.empty_like(want)
        mu_reindex.select_ranked(want, old_position_order(shards), positions, valid, 1, mu_topk.topk,
                                 candidates=want_cand, block=block, publish=publish)
        if not publish:      # the replaced consumer tail, from select_ranked's own compact scores
            lengths = old_lengths(positions, valid, 1, width)
            slot = torch.arange(blocks * block, device=DEVICE)
            blk = want_cand.to(torch.int64).gather(1, (slot // block).expand(rows, -1))
            position = blk * block + slot % block
            live = (blk >= 0) & (position < width) & (position < lengths[:, None])
            full = old_position_order(shards)
            compact = torch.where(live, full.gather(1, position.clamp(0, width - 1)), float("-inf")).half()
            assert torch.equal(want, old_candidate_rank(compact, positions, valid, 1, width, want_cand, block, 128))
        if publish:
            ish.select_gathered(shards, positions, valid, 1, selection=Selection(DEVICE), out=got,
                                hierarchy=(got_cand, block, publish))
        else:
            Selection(DEVICE).rank(got, compact, positions, valid, 1, width, group=block, pool=got_cand)
        assert torch.equal(got, want) and torch.equal(got_cand, want_cand)
        published = want_cand.clone()


# --------------------------------------------------------------------------------------- candidate ranking
def candidate_rows(blocks, block, lengths, seed):
    """Per-row candidate pools: ascending visible blocks with the newest pinned last, -1 padded; one row empty
    and one unordered with interleaved -1 (any input must match the replaced glue)."""
    g = torch.Generator().manual_seed(seed)
    out = torch.full((len(lengths), blocks), -1, dtype=torch.int32)
    for row, length in enumerate(lengths):
        reach = max(1, -(-length // block))
        if row == 2:
            continue
        if row == 3:
            out[row] = torch.randint(-1, reach + 40, (blocks,), generator=g, dtype=torch.int32)
            continue
        older = torch.randperm(reach - 1, generator=g)[:blocks - 1 - row * 7].sort().values
        ids = torch.cat([older, torch.tensor([reach - 1])]).to(torch.int32)
        out[row, :len(ids)] = ids
    return out.to(DEVICE)


@pytest.mark.parametrize("ratio", [1, 2])
def test_candidate_topk_equals_the_replaced_glue(ratio):
    blocks, block, k, limit = 128, 8, 512, 4096
    lengths = [4096, 3000, 2000, 2500, 1800, 1, 4096, 700]
    cand = candidate_rows(blocks, block, lengths, ratio)
    positions = torch.tensor([n * ratio - 1 for n in lengths], device=DEVICE)
    positions[5] = -1               # visible length 0: the newest block's tail is a whole block
    positions[6] = 3 * limit * ratio    # clamped to the limit
    positions[7] = -5
    valid = torch.ones(len(lengths), dtype=torch.bool, device=DEVICE)
    valid[4] = False
    compact = tied_scores((len(lengths), blocks * block), 10 + ratio)
    want = old_candidate_rank(compact, positions, valid, ratio, limit, cand, block, k)
    got = torch.empty_like(want)
    candidate_topk(got, compact, positions, valid, ratio, limit, cand, block)
    assert torch.equal(got, want)
    # the rank-major chunks of the all-gathered compact shards (index_shard's consumer layers)
    per = blocks * block // WORLD
    shards = compact.view(len(lengths), WORLD, per).permute(1, 0, 2).contiguous()
    got.fill_(-9)
    candidate_topk(got, shards, positions, valid, ratio, limit, cand, block, group=per)
    assert torch.equal(got, want)


# ----------------------------------------------------------------------------------- scores and end to end
def gather_operands(q, w):
    """Each rank's former torch.cat gather operand (heads 4 r .. 4 r + 3) and their all-gather."""
    tokens = q.shape[0]
    packed = [torch.cat([q[:, 4 * r:4 * r + 4].reshape(tokens, 512), w[:, 4 * r:4 * r + 4].reshape(tokens, 4)], 1)
              .contiguous() for r in range(WORLD)]
    return packed, torch.stack(packed)


def gathered_views(gathered, heads=4):
    q4 = gathered[:, :, :heads * 128].unflatten(2, (heads, 128)).permute(1, 0, 2, 3)
    return q4, gathered[:, :, heads * 128:].permute(1, 0, 2)


def adverse(table, valid, req):
    table[0, 3] = -1       # an unmapped page inside row 0's visible range: its slots stay dead
    valid[2] = False       # a dead row
    req[3] = -1            # a padding row


def test_reindex_scores_fill_and_read_the_gathered_heads():
    lengths, blocks, block = (2000, 1500, 900, 600), 64, 8
    layout, cache, table, q, w, pos, valid, req = build(lengths, 2048, 7, 1)
    adverse(table, valid, req)
    cand = candidate_rows(blocks, block, list(lengths), 3)
    cand[1, 5] = 400       # a block past row 1's end
    _, gathered = gather_operands(q, w)
    q_old, w_old = old_query_heads(gathered, 4)
    assert torch.equal(q_old, q) and torch.equal(w_old, w)
    q4, w3 = gathered_views(gathered)
    per = blocks // WORLD
    for rank in range(WORLD):
        part = cand[:, rank * per:(rank + 1) * per]
        want = torch.full((len(lengths), per * block), float("-inf"), dtype=torch.float16, device=DEVICE)
        mu_reindex.candidate_scores(q_old, w_old, cache, table, pos, valid, req, part, layout=layout, layer=0,
                                    block=block, out=want)
        got = torch.full_like(want, 7.0)
        mu_reindex.candidate_scores(q4, w3, cache, table, pos, valid, req, part, layout=layout, layer=0, block=block,
                                    out=got, fill=True)
        assert torch.equal(bits(got), bits(want)), rank
        assert bool(torch.isinf(want).any()) and bool(torch.isfinite(want).any())
    # FP32 sums without the fill (the head-sharded TP8 path) keep unset slots unset
    want32 = torch.zeros(len(lengths), blocks * block, dtype=torch.float32, device=DEVICE)
    got32 = torch.zeros_like(want32)
    mu_reindex.candidate_scores(q_old[:, :4].contiguous(), w_old[:, :4].contiguous(), cache, table, pos, valid, req,
                                cand, layout=layout, layer=0, block=block, out=want32)
    mu_reindex.candidate_scores(q4[:, 0], w3[:, 0], cache, table, pos, valid, req, cand, layout=layout, layer=0,
                                block=block, out=got32)
    assert torch.equal(bits(got32), bits(want32))


class Gather:
    """One rank's view of the 8-rank all-gathers: each call checks this rank's operand (where ``written``: the
    position-sharded score shards leave slots past a row's end unset) and returns the stack of every rank's
    operands, precomputed by the oracle."""

    def __init__(self, rank, stacks, written):
        self.rank, self.stacks, self.written = rank, list(stacks), list(written)

    def all_gather(self, send, recv, used=None):
        stack, written = self.stacks.pop(0), self.written.pop(0)
        want = stack[self.rank]
        if written is not None:
            send, want = torch.where(written[self.rank], send, 0), torch.where(written[self.rank], want, 0)
        assert torch.equal(bits(send), bits(want))
        recv.copy_(stack)


def written_shards(pos, valid, req, ratio, width):
    """[WORLD, T, width / WORLD]: the shard slots shard_scores scores (positions before each live row's end; a
    valid row without a request ranks -inf instead, which the comparisons replace with the former values as they
    do the unscored slots)."""
    end = torch.where(valid & (req >= 0), (pos + 1) // ratio, 0)
    part = width // WORLD
    slot = torch.arange(part, device=pos.device)
    rank = torch.arange(WORLD, device=pos.device)[:, None]
    position = ((slot // BN) * WORLD + rank) * BN + slot % BN
    return position[:, None, :] < end[None, :, None]


def old_select_decode(q, w, pos, valid, req, cache, table, *, layout, ratio, width, k, hierarchy):
    """The former select_decode / select_gathered / _select_candidates for all 8 ranks: (result, gathered stacks)."""
    _, gathered = gather_operands(q, w)
    q_all, w_all = old_query_heads(gathered, 4)
    tokens = q.shape[0]
    if hierarchy is not None and not hierarchy[2]:
        candidates, block, _ = hierarchy
        per = candidates.shape[1] // WORLD
        shards = []
        for rank in range(WORLD):      # rank r scores candidate blocks r, r + 8, ... (2026-12-05)
            shard = torch.full((tokens, per * block), float("-inf"), dtype=torch.float16, device=DEVICE)
            mu_reindex.candidate_scores(q_all, w_all, cache, table, pos, valid, req,
                                        candidates[:, rank::WORLD].contiguous(), layout=layout, layer=0,
                                        block=block, out=shard)
            shards.append(shard)
        rows = torch.stack(shards)
        compact = rows.view(WORLD, tokens, per, block).permute(1, 2, 0, 3).reshape(tokens, -1)
        return old_candidate_rank(compact, pos, valid, ratio, width, candidates, block, k), (gathered, rows)
    shards = []
    for rank in range(WORLD):
        shard = torch.empty(tokens, width // WORLD, dtype=torch.float16, device=DEVICE)
        ish.shard_scores(q_all, w_all, cache, table, pos, valid, req, shard, layout=layout, source=0, rank=rank)
        shards.append(shard)
    rows = torch.stack(shards)
    scores = old_position_order(rows)
    result = torch.empty(tokens, k, dtype=torch.int32, device=DEVICE)
    if hierarchy is not None:
        mu_reindex.select_ranked(result, scores, pos, valid, ratio, mu_topk.topk, candidates=hierarchy[0],
                                 block=hierarchy[1], publish=True)
    else:
        mu_topk.topk(result, scores, pos, valid, ratio, k)
    return result, (gathered, rows)


@pytest.mark.skipif(INTERPRET, reason="the selection is a CUDA kernel")
@pytest.mark.parametrize("mode", ["plain", "publish", "consume"])
def test_select_decode_equals_the_former_pipeline(mode):
    ratio = 2 if mode == "plain" else 1
    width, blocks, block, k = 2048, 64, 8, 128
    lengths = (4096, 3000, 1200, 2000) if ratio == 2 else (2048, 1900, 700, 1000)
    layout, cache, table, q, w, pos, valid, req = build(lengths, width, 11, ratio)
    adverse(table, valid, req)
    hierarchy = None
    if mode != "plain":
        pool = (candidate_rows(blocks, block, [n // ratio for n in lengths], 5) if mode == "consume"
                else torch.full((len(lengths), blocks), -3, dtype=torch.int32, device=DEVICE))
        hierarchy = (pool.clone(), block, mode == "publish")
    want, stacks = old_select_decode(q, w, pos, valid, req, cache, table, layout=layout, ratio=ratio, width=width,
                                     k=k, hierarchy=hierarchy)
    packed, _ = gather_operands(q, w)
    for rank in (0, 5):
        mine = None if hierarchy is None else (pool.clone(), block, mode == "publish")
        written = (None, None if mode == "consume" else written_shards(pos, valid, req, ratio, width))
        got = ish.select_decode(packed[rank], pos, valid, req, cache, table, layout=layout, source=0, ratio=ratio,
                                width=width, rank=rank, comm=Gather(rank, stacks, written), selection=Selection(DEVICE),
                                k=k, hierarchy=mine)
        assert torch.equal(got, want), (mode, rank)
        if mode == "publish":
            assert torch.equal(mine[0], hierarchy[0])


# ------------------------------------------------------------------------------------ operand and positions
@pytest.mark.parametrize("rows", [5, 70])
def test_gather_operand_is_written_in_place(rows):
    torch.manual_seed(rows)
    x = (torch.randn(rows, 4100, device=DEVICE) * 0.5).half()
    weight = (torch.randn(4, 4100, device=DEVICE) * 0.05).half()
    query = (torch.randn(rows, 4, 128, device=DEVICE) * 2).half()
    positions = torch.randint(0, 20000, (rows,), device=DEVICE)
    table = rope_table(16384, compressed=True, device=DEVICE)
    want = torch.cat([rope_qdq(query, positions, table, fp4=True, group=32).reshape(rows, 512),
                      ish.head_weights(x, weight).reshape(rows, 4)], 1).contiguous()
    packed, query_out, weights_out = ish.query_buffer(rows, 4, DEVICE)
    rope_qdq(query, positions, table, fp4=True, group=32, out=query_out)
    ish.head_weights(x, weight, out=weights_out)
    assert torch.equal(bits(packed), bits(want))


def test_rope_shift_equals_the_clamped_positions():
    torch.manual_seed(0)
    table = rope_table(64, compressed=True, device=DEVICE)
    positions = torch.tensor([0, 1, 2, 3, 63, 64, 65, 500, -2], device=DEVICE)
    for dim in (128, 512):
        x = torch.randn(len(positions), dim, device=DEVICE).half()
        for shift in (0, 1, 3):
            want = apply_rope(x, (positions - shift).clamp_min(0), table)
            assert torch.equal(bits(apply_rope(x, positions, table, shift=shift)), bits(want)), (dim, shift)
