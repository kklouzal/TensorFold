"""``index_shard.select_decode`` through the rank-local path (``select_rank_local``; 8 ranks simulated, collectives recorded
and replayed) against the former pipeline, kept as the oracle (``ds41_index_oracle``: the af01a846 top-k kernels and the
former select_decode): the same selection and pool on every rank for plain, publishing and consuming layers at the 8K, 32K
and 1M classes, ratios 1 / 2 / 4, with the same collectives (count, order, shape, dtype) on every rank. The kernels alone:
``test_ds41_index_select.py``."""

import math

import ds41_index_oracle as oracle
import pytest
import torch
from test_ds41_index_occupancy import Recorder, frame, generator
from test_ds41_indexer_glue import gather_operands, written_shards

from tensorfold.cuda.sm70.ds41_index_select import Selection
from tensorfold.families.deepseek_v4.cuda.kernels import index_shard as ish
from tensorfold.families.deepseek_v4.cuda.kernels.quant_rope import attention_qdq

DEVICE = "cuda"
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
WORLD, BN = ish.WORLD, ish.BN
POOL, CB = 2048, 8
CLASSES = (8192, 32768, 1 << 20)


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


def ordered_pool(shards, pos, valid, ratio):
    """The published pool by its definition: the POOL blocks of highest score, the lower one of equal ones, the newest
    position's block at +inf, ascending. A NaN ranks by its bits, the positive ones above +inf, as in the selection of
    the keys; the former kernel's maximum dropped it."""
    rows = shards.shape[1]
    scores = shards.view(WORLD, rows, -1, BN).permute(1, 2, 0, 3).reshape(rows, -1)
    length = torch.where(valid, (pos + 1) // ratio, 0).clamp(max=scores.shape[1])
    bits = scores.view(torch.int16).long() & 0xFFFF
    order = torch.where(bits >= 0x8000, 0xFFFF - bits, bits | 0x8000)
    order[torch.arange(scores.shape[1], device=DEVICE) >= length[:, None]] = -1
    blocks = order.view(rows, -1, CB).amax(-1)
    newest = length > 0
    blocks[newest, (length[newest] - 1) // CB] = 0xFC00
    index = torch.arange(blocks.shape[1], device=DEVICE)
    best = ((blocks << 20) - index).topk(POOL, dim=1).indices
    return torch.where(blocks.gather(1, best) >= 0, best, 1 << 30).sort(1).values.int().masked_fill_(
        torch.arange(POOL, device=DEVICE) >= (blocks >= 0).sum(1, keepdim=True), -1)


@pytest.mark.parametrize("index_class", CLASSES)
@pytest.mark.parametrize("ratio,mode", [(1, "random"), (2, "random"), (4, "random"), (1, "ties"), (2, "poison")])
def test_select_decode_rank_local_equals_the_former_pipeline(monkeypatch, index_class, ratio, mode):
    width = index_class // ratio
    if width % (WORLD * BN):
        pytest.skip("not a position-sharded width")
    hierarchical = width > POOL * CB
    frames = range(1, 33) if index_class <= 32768 else (1, 6, 16, 32)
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
            if publish and mode == "poison":
                pool_old.copy_(ordered_pool(old_rows, pos, valid, ratio))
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
