"""Bit-exactness of the tensor-core index scores (``cuda/sm70/ds41_index_scores``) over the decode grid, against the
Triton kernels kept in ``ds41_index_oracle`` (CUDA, SM70 only):

- ``index_shard.shard_scores``: both index classes (32K and 1M positions), ratios 1 and 2, 1-64 rows, rows at 4K-1M
  positions, equal and mixed lengths, including which slots stay unwritten;
- ``mu_reindex.candidate_scores(fill=True)``: the same frames over a 2048 x 8 candidate pool, a rank's strided share;
- keys: random, tied (three distinct rows), poison (infinite, zero and huge group scales, all-zero groups), every
  exponent byte, and only the extreme codes. Queries: FP4 QDQ outputs at ordinary scales and at group scales from
  FP16 underflow to overflow. Head weights: ordinary, spread over 2^+-12 (the FP32 head sum then rounds, so its order
  shows), negative, and special values (+-0, +-inf, subnormals, the FP16 maximum);
- frames of 5+ rows hold an invalid row, a valid row without a request and a row with an unmapped page;
- launches of 1 to 200 programs per SM, and frames past one launch's 64 rows;
- a CUDA graph of both entry points replayed with changed lengths, rows, pages, queries and candidates.
"""

import ds41_index_oracle as oracle
import pytest
import torch
from test_ds41_index_occupancy import CB, POOL, SENTINEL, WORLD, bits, generator, key_cache, unowned_slots
from test_ds41_indexer_glue import candidate_rows

from providerone.cuda.sm70 import ds41_index_scores
from providerone.families.deepseek_v4.cuda.kernels import index_shard as ish
from providerone.families.deepseek_v4.cuda.kernels import mu_reindex
from providerone.families.deepseek_v4.cuda.kernels.quant_rope import attention_qdq
from providerone.families.deepseek_v4.cuda.kernels.triton_utils import INTERPRET

pytestmark = pytest.mark.skipif(
    INTERPRET or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0), reason="SM70 only")
K = 1024
ROWS = (1, 5, 6, 10, 15, 16, 24, 32, 48, 64)
CONTEXTS = (4 * K, 8 * K, 32 * K, 128 * K, 256 * K, 512 * K, 1024 * K)
CLASSES = (32 * K, 1024 * K)
KEYS = ("random", "ties", "poison", "exponents", "extreme")
PAGES = 4096                             # distinct physical pages the rows' tables draw from


def keys_for(ratio, mode, seed):
    """(layout, cache) of PAGES pages of packed keys: ``key_cache``'s modes, and two more."""
    layout, cache = key_cache(ratio, PAGES, seed, mode if mode in ("ties", "poison") else "random")
    _, rows, _, offset = layout.regions[0]
    keys = cache[:, offset:offset + rows * 68].view(PAGES, rows, 68)
    g = torch.Generator("cuda").manual_seed(seed)
    if mode == "exponents":
        keys[..., 64:] = torch.randint(0, 256, (PAGES, rows, 4), generator=g, dtype=torch.uint8, device="cuda")
    elif mode == "extreme":              # +-6, +-0.5 and +-0 only
        codes = torch.tensor([0x77, 0xFF, 0x7F, 0xF7, 0x11, 0x99, 0x00, 0x88], dtype=torch.uint8, device="cuda")
        keys[..., :64] = codes[torch.randint(0, 8, (PAGES, rows, 64), generator=g, device="cuda")]
    elif mode == "poison":
        keys[torch.rand((PAGES, rows), generator=g, device="cuda") < 0.01] = 0
    return layout, cache


def row_lengths(rows, index_class):
    """(name, positions + 1 per row): every context of the class (rows a few positions apart), and mixed frames."""
    for context in CONTEXTS:
        if context <= index_class:
            yield f"{context // K}K", [max(0, context - 37 * i) for i in range(rows)]
    if rows > 1:
        yield "one long row", [index_class] + [4 * K + 5 * i for i in range(rows - 1)]
        yield "ladder", [max(1, (index_class >> (i % 10)) - i) for i in range(rows)]


def operands(rows, index_class, seed):
    """(q [T, 8, 4, 128], w [T, 8, 4]) read in place from an all-gather operand, table, valid, req; the query and
    weight mode follow ``seed``."""
    g = torch.Generator("cuda").manual_seed(seed)
    x = torch.randn((rows, 32, 4, 32), generator=g, device="cuda") * 0.5
    if seed % 3 == 1:
        x *= torch.exp2(torch.randint(-26, 17, (rows, 32, 4, 1), generator=g, device="cuda").float())
    q = attention_qdq(x.clamp(-65504, 65504).half().view(rows * 32, 128).contiguous(), fp4=True, group=32)
    w = torch.randn((rows, 32), generator=g, device="cuda") * 0.2
    if seed % 4 == 1:
        w *= torch.exp2(torch.randint(-12, 13, (rows, 32), generator=g, device="cuda").float())
    elif seed % 4 == 2:
        w = -w.abs()
    w = w.half()
    if seed % 4 == 3:
        special = torch.tensor([0, -0x8000, 0x7BFF, -0x401, 1, 0x3FF, 0x7C00, -0x400], dtype=torch.int16, device="cuda")
        pick = torch.rand((rows, 32), generator=g, device="cuda") < 0.2
        special = special.view(torch.float16)[torch.randint(0, 8, (rows, 32), generator=g, device="cuda")]
        w = torch.where(pick, special, w)
    packed = torch.empty(WORLD, rows, 4 * 129, dtype=torch.float16, device="cuda")
    packed[:, :, :512] = q.view(rows, WORLD, 512).transpose(0, 1)
    packed[:, :, 512:] = w.view(rows, WORLD, 4).transpose(0, 1)
    table = torch.randint(0, PAGES, (rows, index_class // 64), generator=g, dtype=torch.int32, device="cuda")
    valid = torch.ones(rows, dtype=torch.bool, device="cuda")
    req = torch.randperm(rows, generator=g, device="cuda").int()
    if rows >= 5:
        valid[1], req[2] = False, -1
        table[:, 7] = -1
    return (packed[:, :, :512].unflatten(2, (4, 128)).permute(1, 0, 2, 3), packed[:, :, 512:].permute(1, 0, 2),
            table, valid, req)


def positions_of(lengths, ratio):
    return torch.tensor([n - 1 for n in lengths], dtype=torch.int64, device="cuda")


def expect_shard(q, w, cache, table, pos, valid, req, layout, ratio, width, rank):
    want = torch.full((pos.numel(), width // WORLD), SENTINEL, dtype=torch.int16, device="cuda").view(torch.float16)
    oracle.shard_scores(q, w, cache, table, pos, valid, req, want, layout=layout, source=0, rank=rank)
    want[unowned_slots(pos, valid, req, ratio, width)[rank]] = float("-inf")      # the oracle predates this fill
    return want


def expect_candidates(q, w, cache, table, pos, valid, req, cand, layout):
    want = torch.empty(pos.numel(), cand.shape[1] * CB, dtype=torch.float16, device="cuda")
    oracle.candidate_scores(q, w, cache, table, pos, valid, req, cand.contiguous(), layout=layout, layer=0, block=CB,
                            out=want, fill=True)
    return want


@pytest.mark.parametrize("mode", KEYS)
@pytest.mark.parametrize("ratio", (1, 2))
@pytest.mark.parametrize("index_class", CLASSES)
def test_shard_scores_over_the_grid(index_class, ratio, mode):
    width = index_class // ratio
    layout, cache = keys_for(ratio, mode, index_class + ratio)
    finite = cell = 0
    for rows in ROWS:
        for name, lengths in row_lengths(rows, index_class):
            cell += 1
            q, w, table, valid, req = operands(rows, index_class, cell)
            pos = positions_of(lengths, ratio)
            for rank in (range(WORLD) if max(lengths) <= 128 * K else (0, 1 + cell % 6, 7)):
                want = expect_shard(q, w, cache, table, pos, valid, req, layout, ratio, width, rank)
                got = torch.full_like(bits(want), SENTINEL).view(torch.float16)
                ish.shard_scores(q, w, cache, table, pos, valid, req, got, layout=layout, source=0, rank=rank)
                assert torch.equal(bits(got), bits(want)), (rows, name, rank, cell)
                if rank == 0:
                    finite += int((torch.isfinite(want) & (want != 0) & (bits(want) != SENTINEL)).sum())
    assert finite > 1_000               # the grid compares real scores, not only fills and specials


@pytest.mark.parametrize("mode", KEYS)
@pytest.mark.parametrize("index_class", CLASSES)
def test_candidate_scores_over_the_grid(index_class, mode):
    layout, cache = keys_for(1, mode, index_class)
    finite = cell = 0
    for rows in ROWS:
        for name, lengths in row_lengths(rows, index_class):
            cell += 1
            q, w, table, valid, req = operands(rows, index_class, cell)
            pos = positions_of(lengths, 1)
            cand = candidate_rows(POOL, CB, lengths, cell)
            if rows > 2:
                cand[rows - 1, 6] = index_class // CB - 1                      # past a shorter row's length
            for rank in (0, 1 + cell % 6, 7):
                want = expect_candidates(q, w, cache, table, pos, valid, req, cand[:, rank::WORLD], layout)
                got = torch.empty_like(want)
                mu_reindex.candidate_scores(q, w, cache, table, pos, valid, req, cand[:, rank::WORLD], layout=layout,
                                            layer=0, block=CB, out=got, fill=True)
                assert torch.equal(bits(got), bits(want)), (rows, name, rank, cell)
                finite += int((torch.isfinite(want) & (want != 0)).sum())
    assert finite > 1_000


@pytest.mark.parametrize("wave", (1, 3, 200))
def test_scores_do_not_depend_on_the_launch(monkeypatch, wave):
    """Any program count, and frames past one launch's 64 rows (65, 130)."""
    monkeypatch.setattr(ds41_index_scores, "WAVE", wave)
    for index_class, ratio in ((32 * K, 2), (1024 * K, 1)):
        layout, cache = keys_for(ratio, "random", ratio)
        for rows in (1, 6, 64, 65, 130):
            for cell, (name, lengths) in enumerate(row_lengths(rows, index_class)):
                if max(lengths) > 128 * K and "K" in name:
                    continue
                q, w, table, valid, req = operands(rows, index_class, cell)
                pos = positions_of(lengths, ratio)
                want = expect_shard(q, w, cache, table, pos, valid, req, layout, ratio, index_class // ratio, 3)
                got = torch.full_like(bits(want), SENTINEL).view(torch.float16)
                ish.shard_scores(q, w, cache, table, pos, valid, req, got, layout=layout, source=0, rank=3)
                assert torch.equal(bits(got), bits(want)), (rows, name)
                if ratio == 1:
                    cand = candidate_rows(POOL, CB, lengths, cell)[:, 3::WORLD]
                    want = expect_candidates(q, w, cache, table, pos, valid, req, cand, layout)
                    got = torch.empty_like(want)
                    mu_reindex.candidate_scores(q, w, cache, table, pos, valid, req, cand, layout=layout, layer=0,
                                                block=CB, out=got, fill=True)
                    assert torch.equal(bits(got), bits(want)), (rows, name, "candidates")


@pytest.mark.parametrize("rows", (1, 6, 32, 64))
@pytest.mark.parametrize("index_class", CLASSES)
def test_scores_replay_from_a_graph(index_class, rows):
    ds41_index_scores.prepare()
    layout, cache = keys_for(1, "random", rows)
    q, w, table, valid, req = (x.contiguous() for x in operands(rows, index_class, 0))
    pos = positions_of([index_class] * rows, 1)
    pool = candidate_rows(POOL, CB, [index_class] * rows, 0)
    shard = torch.empty(rows, index_class // WORLD, dtype=torch.float16, device="cuda")
    compact = torch.empty(rows, POOL // WORLD * CB, dtype=torch.float16, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ish.shard_scores(q, w, cache, table, pos, valid, req, shard, layout=layout, source=0, rank=5)
        mu_reindex.candidate_scores(q, w, cache, table, pos, valid, req, pool[:, 5::WORLD], layout=layout, layer=0,
                                    block=CB, out=compact, fill=True)
    g = generator(rows)
    for trial in range(8):
        top = index_class >> (trial % 4 * 3)                                   # long and short frames alternate
        lengths = [int(n) for n in torch.randint(1, top + 1, (rows,), generator=g)]
        for held, new in zip((q, w, table, valid, req), operands(rows, index_class, 10 + trial)):
            held.copy_(new)
        pos.copy_(positions_of(lengths, 1))
        pool.copy_(candidate_rows(POOL, CB, lengths, trial))
        bits(shard).fill_(SENTINEL)
        bits(compact).fill_(SENTINEL)
        graph.replay()
        want = expect_shard(q, w, cache, table, pos, valid, req, layout, 1, index_class, 5)
        assert torch.equal(bits(shard), bits(want)), trial
        want = expect_candidates(q, w, cache, table, pos, valid, req, pool[:, 5::WORLD], layout)
        assert torch.equal(bits(compact), bits(want)), trial
