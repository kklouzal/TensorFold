"""Bit-exactness of the rank-local decode top-k (index_shard.select_rank_local, 2026-12-05) against the dense
selection over the all-gathered rows, kept as the oracle (``ds41_index_oracle``: the af01a846 top-k kernels and the
former select_decode). CUDA; a small subset under TRITON_INTERPRET=1.

- ``index_topk_rows(..., local=)`` on every rank's shard + ``merge_topk`` select exactly what the dense top-k selects
  on adverse FP16 rows: ties within and across rank boundaries, all-equal rows, +-0, +-inf, NaN of both signs,
  subnormals, live lengths around K, the shard and the width, positions past the width and negative, invalid rows,
  key blocks of 64 positions (the score shards) and of 8 (the pool's block maxima), K 512 and 2048, packed int32
  and int64 candidates, 1..32 rows;
- the pool source's rank-local blocks (``local_block_scores`` + local top-2048 + merge) publish select_ranked's
  candidates, with blocks holding +-0 / NaN / -inf mixes;
- ``index_shard.select_decode`` through the rank-local path (8 ranks simulated, collectives recorded and replayed)
  returns the former pipeline's selection and pool on every rank for plain, publishing and consuming layers at the
  8K, 32K and 1M classes, ratios 1 / 2 / 4, with the same collectives (count, order, shape, dtype) on every rank;
- the rank-local selection replays from a CUDA graph with changed inputs.
"""

import math

import ds41_index_oracle as oracle
import pytest
import torch
from test_ds41_index_occupancy import Recorder, adverse_lengths, adverse_scores, frame, generator
from test_ds41_indexer_glue import gather_operands, written_shards

from tensorfold.cuda.sm70.ds41_index_select import Selection
from tensorfold.families.deepseek_v4.cuda.kernels import index_shard as ish
from tensorfold.families.deepseek_v4.cuda.kernels import index_topk as itk
from tensorfold.families.deepseek_v4.cuda.kernels import mu_reindex
from tensorfold.families.deepseek_v4.cuda.kernels.quant_rope import attention_qdq
from tensorfold.families.deepseek_v4.cuda.kernels.triton_utils import INTERPRET

DEVICE = "cpu" if INTERPRET else "cuda"
pytestmark = pytest.mark.skipif(not INTERPRET and not torch.cuda.is_available(), reason="CUDA or TRITON_INTERPRET")
WORLD, BN = ish.WORLD, ish.BN
POOL, CB = 2048, 8
CLASSES = (2048,) if INTERPRET else (8192, 32768, 1 << 20)
FRAMES = (1, 3) if INTERPRET else tuple(range(1, 33))


def shards_of(scores, group):
    """Rank-major shards [WORLD, rows, width / WORLD] of position-order rows (key block b of ``group`` on shard
    b % WORLD)."""
    rows = scores.shape[0]
    return scores.view(rows, -1, WORLD, group).permute(2, 0, 1, 3).contiguous().view(WORLD, rows, -1)


def rank_local(out, shards, positions, valid, ratio, width, group):
    """Every rank's candidates, gathered, merged into ``out``."""
    k, part = out.shape[1], shards.shape[2]
    columns = itk.candidate_columns(k, part)
    cand = torch.full((WORLD, shards.shape[1], columns), -5, dtype=itk.candidate_dtype(part), device=DEVICE)
    for rank in range(WORLD):
        itk.index_topk_rows(cand[rank], shards[rank], positions, valid, ratio, columns,
                            local=(rank, WORLD, group, width))
    return itk.merge_topk(out, cand, positions, valid, ratio, width, group=group)


def cross_rank_ties(rows, width, seed):
    """Rows whose top values are equal and spread over every rank's blocks: few distinct values (one per key
    block of 64 at most), so the K-th value is tied across rank boundaries."""
    g = generator(seed)
    levels = torch.randint(0, 6, (rows, width // 64), generator=g).half() * 0.5
    scores = levels.repeat_interleave(64, 1)
    scores[:, ::7] = 3.0                                    # the same top value in every block and rank
    return scores.to(DEVICE)


# ------------------------------------------------------------------------------------------------- merge
def merge_widths():
    return (2048, 4096) if INTERPRET else (4096, 8192, 16384, 32768, 131072, 1 << 19, 1 << 20)


@pytest.mark.parametrize("width", merge_widths())
def test_merged_candidates_equal_the_dense_selection(width):
    frames = FRAMES if width <= 32768 else (1, 2, 6, 16, 32)
    for rows in frames:
        for kind in ("adverse", "ties"):
            scores = adverse_scores(rows, width, rows) if kind == "adverse" else cross_rank_ties(rows, width, rows)
            for k, group in ((512, BN), (2048, CB)) if width >= 4096 else ((512, BN),):
                for ratio in (1, 2, 4):
                    lengths = adverse_lengths(rows, width, k, rows + ratio)
                    positions = (torch.tensor(lengths) * ratio - 1 + torch.arange(rows) % ratio).to(DEVICE)
                    positions[rows // 2] = -1 - ratio
                    valid = (torch.arange(rows) % 5 != 3).to(DEVICE)
                    want = torch.full((rows, k), -7, dtype=torch.int32, device=DEVICE)
                    oracle.topk(want, scores, positions, valid, ratio, k)
                    got = torch.full_like(want, -9)
                    rank_local(got, shards_of(scores, group), positions, valid, ratio, width, group)
                    assert torch.equal(got, want), (rows, kind, k, group, ratio)


@pytest.mark.parametrize("width", (2048,) if INTERPRET else (32768, 1 << 20))
def test_published_pool_equals_select_ranked(width):
    """The pool source: rank-local block maxima + top blocks + merge == select_ranked(publish) on the gathered rows
    (blocks of 8 positions holding +-0, NaN and -inf mixes)."""
    blocks = 64 if INTERPRET else POOL
    for rows in ((1, 3) if INTERPRET else (1, 2, 5, 6, 13, 16, 32)):
        scores = adverse_scores(rows, width, rows + 17)
        g = generator(rows)
        signed_zero = torch.tensor([0x0000, 0x8000, 0x7E00, 0xFE00, 0xFC00], dtype=torch.int32).to(torch.int16)
        zeros = torch.rand(rows, width, generator=g) < 0.3
        scores = torch.where(zeros.to(DEVICE), signed_zero.view(torch.float16).to(DEVICE)[
            torch.randint(0, 5, (rows, width), generator=g).to(DEVICE)], scores)
        lengths = adverse_lengths(rows, width, 512, rows)
        lengths[-1] = blocks * CB + 9
        positions = (torch.tensor(lengths) - 1).to(DEVICE)
        valid = (torch.arange(rows) % 4 != 1).to(DEVICE)
        shards = shards_of(scores, BN)
        want = torch.full((rows, 512), -7, dtype=torch.int32, device=DEVICE)
        want_pool = torch.full((rows, blocks), -3, dtype=torch.int32, device=DEVICE)
        mu_reindex.select_ranked(want, shards, positions, valid, 1, oracle.topk, candidates=want_pool, block=CB,
                                 publish=True, group=BN)
        got_pool = torch.full_like(want_pool, -11)
        part = width // WORLD
        columns = itk.candidate_columns(blocks, part // CB)
        cand = torch.full((WORLD, rows, columns), -5, dtype=torch.int32, device=DEVICE)
        reaches = []
        for rank in range(WORLD):
            bscores, reach = mu_reindex.local_block_scores(shards[rank], positions, valid, 1, width, rank, CB,
                                                           world=WORLD, group=BN)
            itk.index_topk_rows(cand[rank], bscores, reach, valid, 1, columns,
                                local=(rank, WORLD, BN // CB, width // CB))
            reaches.append(reach)
        assert all(torch.equal(r, reaches[0]) for r in reaches)
        itk.merge_topk(got_pool, cand, reaches[0], valid, 1, width // CB, group=BN // CB)
        assert torch.equal(got_pool, want_pool), rows


# ---------------------------------------------------------------------------------------------- end to end
def run_rank_local(monkeypatch, q, w, pos, valid, req, cache, table, *, layout, ratio, width, hierarchy,
                   former_rows):
    """index_shard.select_decode on all 8 ranks with every width taking the rank-local path. The shard slots
    shard_scores does not score (past a row's end; every slot of a padding row, which the selection still ranks
    over its position's length: unset in the former pipeline, -inf now) take the former pipeline's values, so both
    rank identical bits."""
    monkeypatch.setattr(ish, "RANK_LOCAL_MIN", 0)
    shard_scores = ish.shard_scores
    if hierarchy is None or hierarchy[2]:
        written = written_shards(pos, valid, req, ratio, width)

        def filled(*args, rank, **kwargs):
            out = shard_scores(*args, rank=rank, **kwargs)
            out.copy_(torch.where(written[rank], out, former_rows[rank]))
            return out

        monkeypatch.setattr(ish, "shard_scores", filled)
    packed, _ = gather_operands(q, w)
    record, calls = {0: list(packed)}, []
    for _phase in range(2):
        results, pools = [], []
        for rank in range(WORLD):
            mine = None if hierarchy is None else (hierarchy[0].clone(), hierarchy[1], hierarchy[2])
            results.append(ish.select_decode(packed[rank], pos, valid, req, cache, table, layout=layout, source=0,
                                             ratio=ratio, width=width, rank=rank,
                                             comm=Recorder(rank, record, calls, None), selection=Selection(DEVICE),
                                             hierarchy=mine))
            pools.append(None if mine is None else mine[0])
    monkeypatch.setattr(ish, "shard_scores", shard_scores)
    return results, pools, calls


@pytest.mark.skipif(INTERPRET, reason="the selection is a CUDA kernel")
@pytest.mark.parametrize("index_class", CLASSES)
@pytest.mark.parametrize("ratio,mode", [(1, "random"), (2, "random"), (4, "random"), (1, "ties"), (2, "poison")])
def test_select_decode_rank_local_equals_the_former_pipeline(monkeypatch, index_class, ratio, mode):
    width = index_class // ratio
    if width % (WORLD * BN):
        pytest.skip("not a position-sharded width")
    hierarchical = width > POOL * CB
    frames = FRAMES if index_class <= 32768 else (1, 6, 16, 32)
    for rows in frames:
        layout, cache, table, q, w, pos, valid, req = frame(rows, index_class, ratio, 200 + rows, mode)
        layers = [(q, w, None)]
        if hierarchical:
            g = generator(rows + 1)
            q2 = attention_qdq((torch.randn(rows * 32, 128, generator=g) * 0.5).half().to(DEVICE), fp4=True,
                               group=32).view(rows, 32, 128)
            w2 = (torch.randn(rows, 32, generator=g) * 0.2).half().to(DEVICE)
            layers = [(q, w, True), (q2, w2, False)]
        pool_old = torch.full((rows, POOL), -3, dtype=torch.int32, device=DEVICE)
        pool_new = pool_old.clone()
        for lq, lw, publish in layers:
            hier_old = None if publish is None else (pool_old, CB, publish)
            want, old_rows = oracle.select_decode(lq.view(rows, WORLD, 4, 128), lw.view(rows, WORLD, 4), pos, valid,
                                                  req, cache, table, layout=layout, source=0, ratio=ratio,
                                                  width=width, hierarchy=hier_old)
            hier_new = None if publish is None else (pool_new, CB, publish)
            results, pools, calls = run_rank_local(monkeypatch, lq, lw, pos, valid, req, cache, table, layout=layout,
                                                   ratio=ratio, width=width, hierarchy=hier_new, former_rows=old_rows)
            for rank in range(WORLD):
                assert torch.equal(results[rank], want), (rows, publish, rank)
            if publish:
                for rank in range(WORLD):
                    assert torch.equal(pools[rank], pool_old), (rows, rank)
                pool_new.copy_(pools[0])
            per_rank = [[c[1:] for c in calls if c[0] == r] for r in range(WORLD)]
            assert all(log == per_rank[0] for log in per_rank)
            # queries and candidates of each phase; the pool source's 12 KiB a row of positions and blocks take two
            # gathers from 22 rows, each within the mailbox: no operand of a 32-row frame leaves it
            separate = publish and index_class > 1 << 16 and rows >= 22
            assert len(per_rank[0]) == (6 if separate else 4), (rows, publish)
            assert all(math.prod(shape) * dtype.itemsize <= Recorder.small_gather_bytes for _, shape, dtype in per_rank[0])


# ------------------------------------------------------------------------------------------------ graphs
@pytest.mark.skipif(INTERPRET, reason="CUDA graphs")
def test_rank_local_selection_replays_from_a_graph():
    """Every rank's local top-k (positions and pool blocks) and both merges captured in one graph (the per-call
    scratch is allocated in the capture), replayed with changed scores, positions and validity."""
    rows, width = 16, 1 << 19
    shards = shards_of(adverse_scores(rows, width, 3), BN)
    positions = torch.full((rows,), width - 1, device=DEVICE)
    valid = torch.ones(rows, dtype=torch.bool, device=DEVICE)
    out = torch.empty(rows, 512, dtype=torch.int32, device=DEVICE)
    pool = torch.empty(rows, POOL, dtype=torch.int32, device=DEVICE)
    part = width // WORLD
    columns, block_columns = itk.candidate_columns(512, part), itk.candidate_columns(POOL, part // CB)
    cand = torch.empty(WORLD, rows, columns, dtype=itk.candidate_dtype(part), device=DEVICE)
    bcand = torch.empty(WORLD, rows, block_columns, dtype=torch.int32, device=DEVICE)

    def select():
        for rank in range(WORLD):
            itk.index_topk_rows(cand[rank], shards[rank], positions, valid, 1, columns,
                                local=(rank, WORLD, BN, width))
            bscores, reach = mu_reindex.local_block_scores(shards[rank], positions, valid, 1, width, rank, CB,
                                                           world=WORLD, group=BN)
            itk.index_topk_rows(bcand[rank], bscores, reach, valid, 1, block_columns,
                                local=(rank, WORLD, BN // CB, width // CB))
        itk.merge_topk(out, cand, positions, valid, 1, width, group=BN)
        itk.merge_topk(pool, bcand, reach, valid, 1, width // CB, group=BN // CB)

    select()          # eager first: compiles and allocates the rows top-k scratch
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        select()
    for trial in range(6):
        g = generator(50 + trial)
        positions.copy_(torch.randint(-3, width + 40, (rows,), generator=g))
        valid.copy_(torch.rand(rows, generator=g) < 0.85)
        shards.copy_(shards_of(adverse_scores(rows, width, 60 + trial), BN))
        graph.replay()
        want = torch.empty_like(out)
        want_pool = torch.empty_like(pool)
        mu_reindex.select_ranked(want, shards, positions, valid, 1, oracle.topk, candidates=want_pool, block=CB,
                                 publish=True, group=BN)
        torch.cuda.synchronize()
        assert torch.equal(out, want) and torch.equal(pool, want_pool), trial
