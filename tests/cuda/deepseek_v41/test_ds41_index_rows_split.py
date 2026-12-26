"""Row-split prefill indexer (patch 180 at TP8, attention_ops.select_rows_split): the eight simulated ranks' merged
selections equal index_topk over the TP8 reference scores (per-rank FP16 4-head sums of relu(q.k) * w, then the
FP32 rank-ordered sum rounded to FP16), ranked from whole score rows and from block maxima. Runs on CUDA, or on CPU
under TRITON_INTERPRET=1 (the SM70 scores are then ``ds41_index_scan_torch``'s)."""

import os

import pytest
import torch

import tensorfold.families.deepseek_v4.cuda.kernels.attention_ops as ops

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
pytestmark = pytest.mark.skipif(DEVICE == "cpu" and os.environ.get("TRITON_INTERPRET") != "1",
                                reason="CUDA or the Triton interpreter required")
WORLD = 8
# FP16 bits (a, b, c, d) with fp16(((a + b) + c) + d) != fp16(((a + b) + d) + c) in FP32
ORDERED = [[0x8009, 0x4380, 0x8004, 0x444F], [0x2EC9, 0xBCC3, 0x3D50, 0x0001], [0x433B, 0x0003, 0xC2B5, 0x3FC9], [0x378C, 0x0003, 0x8001, 0x4031]]


def _reference(q, w, keys, positions, valid, ratio):
    tokens = q.shape[0]
    scores = torch.mm(q.reshape(-1, 128), keys.T).view(tokens, 32, -1)
    scores = scores.relu().mul(w[:, :, None])
    total = None
    for g in range(WORLD):           # one rank's Tensor.sum(1) over its 4 heads, FP16; FP32 sum in rank order
        part = scores[:, 4 * g:4 * g + 4].sum(1).float()
        total = part if total is None else total + part
    out = torch.empty(tokens, 512, dtype=torch.int32, device=q.device)
    return ops.index_topk(out, total.half().contiguous(), positions, valid, ratio, 512)


@pytest.mark.parametrize("tokens,first,ratio,row_tiles,in_blocks", [
    (300, 2000, 4, False, False), (256, 2100, 4, False, True), (700, 1500, 2, False, False),
    (257, 2500, 1, True, False), (300, 9000, 2, False, True), (257, 5200, 1, True, True),
])
def test_row_split_selections_equal_the_tp8_reference(tokens, first, ratio, row_tiles, in_blocks, monkeypatch):
    g = torch.Generator(device="cpu").manual_seed(tokens)
    # FP4-like grid values: every FP32 dot is exact (as for the model's FP4-QDQ'd queries and keys), so scores do
    # not depend on the GEMM's blocking
    q = (torch.randint(-6, 7, (tokens, 32, 128), generator=g) * 0.25).half().to(DEVICE)
    w = (torch.randn(tokens, 32, generator=g) * 0.2).half().to(DEVICE)
    end = (first + tokens) // ratio
    keys = (torch.randint(-6, 7, (max(end, 512), 128), generator=g) * 0.25).half().to(DEVICE)
    positions = torch.arange(first, first + tokens, device=DEVICE)
    valid = torch.ones(tokens, dtype=torch.bool, device=DEVICE)
    if row_tiles:
        valid[2::17] = False
    want = _reference(q, w, keys, positions, valid, ratio)
    if in_blocks:                 # rank from block maxima however few keys are visible
        monkeypatch.setattr(ops, "block_rank_min", lambda rows: 0)

    picks = {}

    def run(rank, phase):
        def all_gather(send, recv):
            calls.append(send.shape)
            if len(calls) <= 2:       # queries, then weights: every rank's heads of every row
                full = q if len(calls) == 1 else w
                for src in range(WORLD):
                    part = full[:, 4 * src:4 * src + 4]
                    recv[src][:tokens].copy_(part)
                    recv[src][tokens:].zero_()
            else:                     # selections: the other ranks' picks from the first phase
                picks[rank] = send.clone()
                for src in range(WORLD):
                    recv[src].copy_(picks.get(src, send) if phase else send)
        calls = []
        return ops.select_rows_split(q[:, 4 * rank:4 * rank + 4].contiguous(), w[:, 4 * rank:4 * rank + 4].contiguous(),
                                     keys, positions, valid, ratio, first_position=first, rank=rank, world=WORLD,
                                     all_gather=all_gather)

    tiles = []
    if row_tiles:                 # a budget of 32 rows per tile: every rank ranks its two groups of 17 rows in two tiles
        monkeypatch.setattr(ops, "_ROW_TILE_BYTES", 1 << 14)
        name = "_rank_in_blocks" if in_blocks else "index_topk_rows"
        select = getattr(ops, name)
        monkeypatch.setattr(ops, name, lambda *args: (tiles.append(args[0].shape[0]), select(*args))[1])
    for rank in range(WORLD):
        run(rank, 0)
    for rank in range(WORLD):
        got = run(rank, 1)
        assert torch.equal(got, want), rank
    assert tiles == ([32, 2] * 2 * WORLD if row_tiles else [])


def test_every_chunk_length_splits_into_groups_that_hold_it():
    """A rank never waits for one with more than 32 rows a group, and an 8,192-row chunk keeps groups of 32."""
    for tokens in range(1, 8193):
        groups, group = ops.split_groups(tokens, WORLD)
        assert 1 <= group <= 32 and (groups - 1) * 256 < tokens <= groups * group * WORLD < tokens + groups * WORLD
    assert [ops.split_groups(n, WORLD) for n in (9, 65, 128, 129, 256, 257, 8192)] == [
        (1, 2), (1, 9), (1, 16), (1, 17), (1, 32), (2, 17), (32, 32)]


def test_the_ranking_scratch_grows_in_few_steps():
    """Chunks of every length up to 8,192 rows leave two sets of ``index_topk_rows``' scratch, not one for each row count."""
    from tensorfold.families.deepseek_v4.cuda.kernels import index_topk

    work = index_topk._RowsWork()
    for tokens in range(9, 8193):
        groups, group = ops.split_groups(tokens, WORLD)
        for rows in {groups * group % 1024} & set(range(1, ops.ROWS_MAX + 1)):
            segments = max(16, -(-4 * 80 // rows))            # ``rows_programs`` of the longest rows on 80 SMs
            row_hist, seg_hist, *_ = work.get("cpu", rows, min(128, segments))
            assert row_hist.numel() >= rows * 256 and seg_hist.numel() >= rows * min(128, segments) * 257
    assert len(work.sets) == 2


@pytest.mark.parametrize("rows,split", [(8, False), (9, True), (64, True), (128, True)])
def test_which_prompt_chunks_are_split(monkeypatch, rows, split):
    from types import SimpleNamespace

    from tensorfold.families.deepseek_v4.cuda.kernels import mu_packed
    from tensorfold.families.deepseek_v4.cuda.target import DECODE_MAX

    assert ops.ROW_SPLIT_MIN == DECODE_MAX + 1       # no request of a step's ``prefill`` list is left out
    ways = []
    picks = lambda name: lambda q, *_, **__: (ways.append(name), torch.zeros(len(q), 512, dtype=torch.int32, device=q.device))[1]
    monkeypatch.setattr(mu_packed, "unpack_request_index", lambda *_, **__: None)
    monkeypatch.setattr(mu_packed, "select_rows_split", picks("rows"))
    monkeypatch.setattr(mu_packed, "select_compressed_positions", picks("heads"))
    query, weights = torch.empty(rows, 4, 128, device=DEVICE), torch.empty(rows, 4, device=DEVICE)
    mu_packed.select_positions(query, weights, torch.arange(rows, device=DEVICE),
                               SimpleNamespace(prefill=[(0, 0, rows, rows - 1)], valid=torch.ones(rows, device=DEVICE)), None,
                               [None], layout=None, source=2, ratio=2, width=4096, all_reduce=None, row_split=(0, WORLD, None))
    assert ways == ["rows" if split else "heads"]


@pytest.mark.parametrize("layer", ["full", "publishes", "reads"])
@pytest.mark.parametrize("tokens", [9, 33, 65, 127])
def test_a_short_prompt_selects_the_same_split_by_rows_or_by_heads(monkeypatch, tokens, layer):
    """``select_positions`` on eight ranks: a chunk split by rows selects, and publishes, what each rank selected from its
    heads' scores of every row and their cross-rank sum. Every rank makes the same gathers, also those with padding only."""
    from types import SimpleNamespace

    from ds41_index_scan_torch import plain_scores
    from tensorfold.families.deepseek_v4.cuda.kernels import mu_packed

    blocks, block, first = 128, 8, 1500 - tokens // 2
    g = torch.Generator().manual_seed(tokens)
    q = (torch.randint(-6, 7, (tokens, 32, 128), generator=g) * 0.25).half().to(DEVICE)
    w = (torch.randn(tokens, 32, generator=g) * 0.2).half().to(DEVICE)
    end = first + tokens
    keys = (torch.randint(-6, 7, (end, 128), generator=g) * 0.25).half().to(DEVICE)
    keys[1::3] = keys[0]                          # ties
    positions = torch.arange(first, end, device=DEVICE)
    valid = torch.ones(tokens, dtype=torch.bool, device=DEVICE)
    valid[4::7] = False
    step = SimpleNamespace(prefill=[(0, 0, tokens, end - 1)], decode_index=None, valid=valid,
                           token_req=torch.zeros(tokens, dtype=torch.int32, device=DEVICE))
    pool = torch.full((tokens, blocks), -1, dtype=torch.int32, device=DEVICE)
    for row, newest in zip(pool, (positions // block).tolist(), strict=True):
        row[:] = torch.cat((torch.randperm(newest, generator=g)[:blocks - 1].sort().values, torch.tensor([newest]))).to(row)
    monkeypatch.setattr(mu_packed, "unpack_request_index", lambda *_, **__: keys)
    total = plain_scores(q, w, keys)

    def select(rank, least, all_gather=None, all_reduce=None):
        monkeypatch.setattr(mu_packed, "ROW_SPLIT_MIN", least)
        hierarchy = None if layer == "full" else (pool.clone(), block, layer == "publishes")
        picked = mu_packed.select_positions(
            q[:, 4 * rank:4 * rank + 4].contiguous(), w[:, 4 * rank:4 * rank + 4].contiguous(), positions, step, None,
            [None], layout=None, source=20, ratio=1, width=4096, all_reduce=all_reduce,
            row_split=(rank, WORLD, all_gather), hierarchy=hierarchy)
        return picked, None if hierarchy is None else hierarchy[0]

    done = 0

    def all_reduce(local):
        nonlocal done
        done += len(local)
        return total[done - len(local):done].contiguous()

    want, published = select(3, tokens + 1, all_reduce=all_reduce)
    assert done == tokens and (want[valid] >= 0).any(1).all() and (want[~valid] == -1).all()
    sent = {}

    def split(rank, phase):
        calls = []

        def all_gather(send, recv):
            call = len(calls)
            calls.append((tuple(send.shape), send.dtype))
            if call < 2:                          # queries, then weights
                recv.zero_()
                for src in range(WORLD):
                    recv[src][:tokens].copy_((q, w)[call][:, 4 * src:4 * src + 4])
            elif phase:
                recv.copy_(torch.stack([sent[src, call] for src in range(WORLD)]))
            else:
                sent[rank, call] = send.clone()
                recv.copy_(send)

        return *select(rank, tokens, all_gather), calls

    assert len({tuple(split(rank, 0)[2]) for rank in range(WORLD)}) == 1
    for rank in (0, WORLD - 1):
        got, pools, calls = split(rank, 1)
        assert torch.equal(got, want), rank
        assert len(calls) == (4 if layer == "publishes" else 3)
        assert layer == "full" or torch.equal(pools[valid], published[valid])


def test_the_plain_scores_are_the_former_scan():
    """``ds41_index_scan_torch``: the torch arithmetic standing in for the SM70 scan under the interpreter equals the
    former torch.mm + Triton head combine bit for bit: signed zeros, the largest and smallest weights, NaN queries, and
    head weights whose FP16-rounded sum depends on the order they are added in."""
    from ds41_index_scan_torch import full_scores, plain_scores

    g = torch.Generator(device="cpu").manual_seed(3)
    q = (torch.randint(-6, 7, (12, 32, 128), generator=g) * 0.25).half()
    keys = (torch.randint(-6, 7, (70, 128), generator=g) * 0.25).half()
    w = (torch.randn(12, 32, generator=g) * 0.2).half()
    bits = torch.tensor([0, -0x8000, 0x7BFF, -0x401, 1, -0x7FFF, 0x3FF], dtype=torch.int16).view(torch.float16)
    w[4:8] = bits[torch.randint(0, 7, (4, 32), generator=g)]
    q[3, 5, 7] = torch.nan
    keys[:, 0], q[8:] = 1.0, 0.0
    q[8:, :, 0] = 1.0                            # every dot is 1: a group's score is its weights' own sum
    ordered = torch.tensor(ORDERED, dtype=torch.int32).to(torch.int16).view(torch.float16)
    w[8:] = 0
    for r, quad in enumerate(ordered):
        w[8 + r, 4 * r:4 * r + 4] = quad
    swapped = w[8:].clone()
    for r in range(4):
        swapped[r, 4 * r + 2:4 * r + 4] = ordered[r].flip(0)[:2]
    q, w, keys, swapped = (x.to(DEVICE) for x in (q, w, keys, swapped))
    want, got = full_scores(q, w, keys), plain_scores(q, w, keys)
    same = (want.view(torch.int16) == got.view(torch.int16)) | (want.isnan() & got.isnan())
    assert same.all() and want[:4].isfinite().all()
    assert (plain_scores(q[8:], swapped, keys) != got[8:]).all()
