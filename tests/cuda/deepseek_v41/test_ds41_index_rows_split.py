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
    if row_tiles:                 # a budget of one 32-row group per tile: every rank ranks its 64 rows in two tiles
        monkeypatch.setattr(ops, "_ROW_TILE_BYTES", 1 << 14)
        name = "_rank_in_blocks" if in_blocks else "index_topk_rows"
        select = getattr(ops, name)
        monkeypatch.setattr(ops, name, lambda *args: (tiles.append(args[0].shape[0]), select(*args))[1])
    for rank in range(WORLD):
        run(rank, 0)
    for rank in range(WORLD):
        got = run(rank, 1)
        assert torch.equal(got, want), rank
    assert tiles == ([32] * 2 * 2 * WORLD if row_tiles else [])


@pytest.mark.parametrize("tokens,pauses", [(700, 2), (700, 5), (300, 3)])
def test_a_paused_scan_yields_as_often_as_asked_and_selects_the_same(tokens, pauses):
    """select_rows_steps pauses exactly ``pauses`` times between its collectives, also with more parts than 32-row
    groups on the rank, and returns the unpaused selections."""
    g = torch.Generator(device="cpu").manual_seed(tokens + pauses)
    q = (torch.randint(-6, 7, (tokens, 32, 128), generator=g) * 0.25).half().to(DEVICE)
    w = (torch.randn(tokens, 32, generator=g) * 0.2).half().to(DEVICE)
    keys = (torch.randint(-6, 7, (900, 128), generator=g) * 0.25).half().to(DEVICE)
    first = 1800 - tokens
    positions = torch.arange(first, 1800, device=DEVICE)
    valid = torch.ones(tokens, dtype=torch.bool, device=DEVICE)

    def steps(pauses):
        calls = []

        def all_gather(send, recv):              # rank 0's view: every rank's heads, then its own selections
            calls.append(send.shape)
            recv.copy_(send)
            if len(calls) <= 2:
                full = q if len(calls) == 1 else w
                for src in range(WORLD):
                    recv[src][:tokens].copy_(full[:, 4 * src:4 * src + 4])

        run = ops.select_rows_steps(q[:, :4].contiguous(), w[:, :4].contiguous(), keys, positions, valid, 2,
                                    first_position=first, rank=0, world=WORLD, all_gather=all_gather, pauses=pauses)
        seen = []
        while True:
            try:
                next(run)
            except StopIteration as done:
                return done.value, seen
            seen.append(len(calls))

    want, none = steps(0)
    got, seen = steps(pauses)
    assert none == [] and seen == [2] * pauses   # after both exchanges, before the selections' gather
    mine = torch.tensor([r for r in range(tokens) if r // 32 % WORLD == 0], device=DEVICE)
    assert torch.equal(got[mine], want[mine]) and (got[mine] >= 0).any()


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
