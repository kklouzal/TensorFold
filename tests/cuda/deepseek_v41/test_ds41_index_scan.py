"""ds41_index_scan on SM70: every visible key's score, and every block's maximum, equal the former torch.mm scan's
(``ds41_index_scan_torch``) bit for bit on FP4 operands, nothing else is written, and ``select_rows_split`` selects and
publishes what the former selection did, ranked from whole score rows and from block maxima alike."""

import pytest
import torch

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
    pytest.skip("SM70 required", allow_module_level=True)

from ds41_index_scan_torch import block_maxima, former_select, full_scores, orderable
from tensorfold.cuda.sm70 import ds41_index_scan
from tensorfold.families.deepseek_v4.cuda.kernels import attention_ops as ops

HEADS, WORLD, BLOCKS, BLOCK = 32, 8, 2048, 8
SENTINEL = 0x7E57


def fp4(g, *shape, low=-4, high=1):
    """FP4 (E2M1) values under one power-of-two scale per 32 channels, as the indexer's QDQ'd operands."""
    grid = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    values = grid[torch.randint(0, 8, shape, generator=g)] * (torch.randint(0, 2, shape, generator=g) * 2 - 1)
    scale = torch.exp2(torch.randint(low, high, (*shape[:-1], 4), generator=g).float()).repeat_interleave(32, -1)
    return (values * scale).half().cuda()


def key_rows(g, n, kind):
    keys = fp4(g, n, 128)
    if kind == "ties":                                   # a handful of distinct keys: thousands of equal scores
        keys = keys[torch.randint(0, 5, (n,), generator=g).cuda()]
    elif kind == "runs":                                 # equal neighbours across block borders
        keys = keys[torch.arange(n, device="cuda") // 13]
    elif kind == "zeros":
        keys[torch.rand(n, generator=g).cuda() < 0.5] = 0
    return keys


def head_weights(g, rows, kind="random"):
    w = (torch.randn(rows, HEADS, generator=g) * 0.3).half()
    if kind == "negative":
        w = -w.abs()
    elif kind == "special":                              # signed zeros, the largest and the smallest FP16 values
        bits = torch.tensor([0, -0x8000, 0x7BFF, -0x401, 1, -0x7FFF, 0x3FF, 0x3C00], dtype=torch.int16)
        special = bits.view(torch.float16)[torch.randint(0, len(bits), w.shape, generator=g)]
        w = torch.where(torch.rand(w.shape, generator=g) < 0.4, special, w)
    return w.cuda()


@pytest.mark.parametrize("rounds", [1, 3, 16])
@pytest.mark.parametrize("kind,weights", [("random", "random"), ("ties", "special"), ("zeros", "negative"), ("runs", "random")])
def test_scores_and_block_maxima_equal_the_former_scan(kind, weights, rounds):
    g = torch.Generator().manual_seed(rounds)
    rows, n, width = 70, 20_011, 20_003
    q, w = fp4(g, rows, HEADS, 128), head_weights(g, rows, weights)
    keys = key_rows(g, n, kind)
    lengths = torch.randint(0, width + 1, (rows,), generator=g)
    lengths[:14] = torch.tensor([0, 1, 7, 8, 9, 63, 64, 65, 511, 512, 513, width - 1, width, 4096])
    lengths[14:30] = width - torch.arange(16)            # neighbours of one chunk
    lengths = lengths.int().cuda()
    want = full_scores(q, w, keys, width)
    keys[width:] = torch.nan                             # past the scan: never read
    live = torch.arange(width, device="cuda")[None] < lengths[:, None]
    out = torch.full((rows, width + 13), SENTINEL, dtype=torch.int16, device="cuda")
    ds41_index_scan.extension().scan(q, w, keys, lengths, width, False, rounds, out[:, :width].view(torch.float16))
    assert torch.equal(out[:, :width][live], want.view(torch.int16)[live])
    assert (out[:, :width][~live] == SENTINEL).all() and (out[:, width:] == SENTINEL).all()
    count = -(-width // BLOCK)
    out = torch.full((rows, count + 13), SENTINEL, dtype=torch.int16, device="cuda")
    ds41_index_scan.extension().scan(q, w, keys, lengths, width, True, rounds, out[:, :count].view(torch.float16))
    seen = torch.arange(count, device="cuda")[None] * BLOCK < lengths[:, None]
    assert torch.equal(out[:, :count][seen], block_maxima(want, lengths).view(torch.int16)[seen])
    assert (out[:, :count][~seen] == SENTINEL).all() and (out[:, count:] == SENTINEL).all()


@pytest.mark.parametrize("rows,width", [(1, 512), (3, 77), (257, 4_097), (1024, 16_384), (32, 524_288)])
def test_the_wrappers_scan_every_shape(rows, width):
    g = torch.Generator().manual_seed(rows)
    q, w, keys = fp4(g, rows, HEADS, 128), head_weights(g, rows), key_rows(g, width, "random")
    lengths = torch.full((rows,), width, dtype=torch.int32, device="cuda")
    want = full_scores(q, w, keys)
    assert torch.equal(ds41_index_scan.scores(q, w, keys, lengths, width).view(torch.int16), want.view(torch.int16))
    assert torch.equal(orderable(ds41_index_scan.block_maxima(q, w, keys, lengths, width).contiguous()),
                       orderable(block_maxima(want, lengths).contiguous()))


def _split(q, w, keys, positions, valid, ratio, rank, hierarchy=None, pauses=0):
    """One rank's ``select_rows_steps``: its own rows' selections and (publishing) pools, and the pauses it took."""
    tokens, calls = q.shape[0], []

    def all_gather(send, recv):                  # every rank's heads of every row, then this rank's rows
        calls.append(None)
        recv.copy_(send)
        if len(calls) <= 2:
            full = q if len(calls) == 1 else w
            for src in range(WORLD):
                recv[src][:tokens].copy_(full[:, 4 * src:4 * src + 4])

    run = ops.select_rows_steps(q[:, 4 * rank:4 * rank + 4].contiguous(), w[:, 4 * rank:4 * rank + 4].contiguous(), keys,
                                positions, valid, ratio, first_position=int(positions[0]), rank=rank, world=WORLD,
                                all_gather=all_gather, hierarchy=hierarchy, pauses=pauses)
    taken = 0
    while True:
        try:
            next(run)
            taken += 1
        except StopIteration as done:
            return done.value, taken


@pytest.mark.parametrize("in_blocks", [False, True])
@pytest.mark.parametrize("tokens,end,ratio,kind,pauses", [
    (128, 3_000, 2, "random", 0), (300, 20_000, 1, "ties", 0), (1031, 40_000, 2, "runs", 3), (2048, 66_000, 1, "random", 7),
    (256, 262_144, 1, "zeros", 0), (300, 1_048_576, 2, "random", 2),
])
def test_prompt_rows_select_and_publish_what_the_former_scan_did(monkeypatch, tokens, end, ratio, kind, pauses, in_blocks):
    g = torch.Generator().manual_seed(tokens)
    q, w = fp4(g, tokens, HEADS, 128), head_weights(g, tokens)
    keys = key_rows(g, max(end // ratio, 512), kind)
    positions = torch.arange(end - tokens, end, device="cuda")
    valid = torch.ones(tokens, dtype=torch.bool, device="cuda")
    valid[5::97] = False
    monkeypatch.setattr(ops, "block_rank_min", lambda rows: 0 if in_blocks else 1 << 30)
    lengths = [(p + 1) // ratio for p in range(end - tokens, end)]
    for rank in (0, 5):
        mine = torch.tensor([r for r in range(tokens) if r // 32 % WORLD == rank], dtype=torch.long, device="cuda")
        if not len(mine):
            continue
        seen = [lengths[r] for r in mine.tolist()]
        for publish in (False, True):
            want = torch.empty(len(mine), 512, dtype=torch.int32, device="cuda")
            pool = torch.empty(tokens, BLOCKS, dtype=torch.int32, device="cuda")
            pools = pool.new_empty((len(mine), BLOCKS))
            former_select(want, q[mine], w[mine], keys, positions[mine], valid[mine], seen, ratio,
                          (pools, BLOCK, True) if publish else None)
            got, taken = _split(q, w, keys, positions, valid, ratio, rank, (pool, BLOCK, True) if publish else None, pauses)
            assert taken == pauses and torch.equal(got[mine], want) and (want[valid[mine]] >= 0).any()
            assert not publish or torch.equal(pool[mine], pools)


def test_the_warm_up_compiles_the_wide_ranking():
    ops.warm_rank_in_blocks(torch.device("cuda"))
