"""ds41_pool_scores on SM70: every live candidate slot's score equals the full scan's (the former torch.mm + head
combine, ``ds41_index_scan_torch``) bit for bit on FP4 operands, dead slots are not written, and a pool consumer's prompt rows select what the full scan selects."""

import pytest
import torch

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
    pytest.skip("SM70 required", allow_module_level=True)

from ds41_index_scan_torch import full_scores
from providerone.cuda.sm70 import ds41_pool_scores
from providerone.families.deepseek_v4.cuda.kernels import attention_ops as ops
from providerone.families.deepseek_v4.cuda.kernels import mu_reindex
from providerone.families.deepseek_v4.cuda.kernels.index_topk import index_topk

BLOCKS, BLOCK, HEADS = 2048, 8, 32


def _fp4(g, *shape, low=-4, high=1):
    """FP4 (E2M1) values under one power-of-two scale per 32 channels, as the indexer's QDQ'd operands."""
    grid = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    values = grid[torch.randint(0, 8, shape, generator=g)] * (torch.randint(0, 2, shape, generator=g) * 2 - 1)
    scale = torch.exp2(torch.randint(low, high, (*shape[:-1], 4), generator=g).float()).repeat_interleave(32, -1)
    return (values * scale).half().cuda()


def _pool(g, positions, ratio):
    """Ascending random pools whose last block is each row's newest; a row with fewer blocks keeps -1 behind them."""
    pool = torch.full((len(positions), BLOCKS), -1, dtype=torch.int32)
    for r, position in enumerate(positions.tolist()):
        newest = ((position + 1) // ratio - 1) // BLOCK
        if newest < 0:
            continue
        others = torch.randperm(newest, generator=g)[:BLOCKS - 1].sort().values
        pool[r, :len(others)] = others
        pool[r, len(others)] = newest
    return pool.cuda()


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("rounds", [1, 4, 16])
def test_live_slots_equal_the_full_scan_and_dead_slots_are_untouched(ratio, rounds):
    g = torch.Generator().manual_seed(rounds)
    rows, n = 70, 40_003
    q, keys = _fp4(g, rows, HEADS, 128), _fp4(g, n, 128)
    w = (torch.randn(rows, HEADS, generator=g) * 0.3).half().cuda()
    w[:, 7] = 0
    positions = torch.randint(20_000 * ratio, n * ratio, (rows,), generator=g)
    positions[:4] = torch.tensor([0, 5 * ratio, 9_000 * ratio + 1, n * ratio - 1])
    pool, positions = _pool(g, positions, ratio), positions.cuda()
    out = torch.full((rows, BLOCKS * BLOCK), 0x7E57, dtype=torch.int16, device="cuda").view(torch.float16)
    ds41_pool_scores.extension().scores(q, w, keys, pool, BLOCK, positions, ratio, rounds, out)
    slot = torch.arange(BLOCKS * BLOCK, device="cuda")
    block = pool.long()[:, slot // BLOCK]
    at = block * BLOCK + slot % BLOCK
    live = (block >= 0) & (at < ((positions + 1) // ratio)[:, None])
    want = full_scores(q, w, keys).gather(1, at.clamp(0, n - 1)).view(torch.int16)
    got = out.view(torch.int16)
    assert live.any(1).tolist() == [ratio == 1] + [True] * (rows - 1)
    assert torch.equal(got[live], want[live]) and (got[~live] == 0x7E57).all()


@pytest.mark.parametrize("tokens", [9, 65, 128, 1031])
def test_pool_consumer_prompt_rows_select_what_the_full_scan_selects(tokens):
    g = torch.Generator().manual_seed(tokens)
    end = 50_000
    first = end - tokens
    q, keys = _fp4(g, tokens, HEADS, 128), _fp4(g, end, 128)
    w = (torch.randn(tokens, HEADS, generator=g) * 0.3).half().cuda()
    positions = torch.arange(first, end)
    pool, positions = _pool(g, positions, 1), positions.cuda()
    valid = torch.ones(tokens, dtype=torch.bool, device="cuda")

    want = torch.empty(tokens, 512, dtype=torch.int32, device="cuda")
    mu_reindex.select_ranked(want, full_scores(q, w, keys), positions, valid, 1, index_topk, candidates=pool, block=BLOCK,
                             publish=False)

    def select(rank):
        calls = []

        def all_gather(send, recv):              # every rank's heads of every row, then this rank's selections
            calls.append(None)
            recv.copy_(send)
            if len(calls) <= 2:
                full = q if len(calls) == 1 else w
                for src in range(8):
                    recv[src][:tokens].copy_(full[:, 4 * src:4 * src + 4])

        out = ops.select_rows_split(q[:, 4 * rank:4 * rank + 4].contiguous(), w[:, 4 * rank:4 * rank + 4].contiguous(),
                                    keys, positions, valid, 1, first_position=first, rank=rank, world=8,
                                    all_gather=all_gather, hierarchy=(pool, BLOCK, False))
        _, group = ops.split_groups(tokens, 8)
        mine = torch.tensor([r for r in range(tokens) if r // group % 8 == rank], device="cuda")
        return out[mine], want[mine]

    for rank in (0, 3):
        got, full = select(rank)
        assert torch.equal(got, full) and (full >= 0).all()
