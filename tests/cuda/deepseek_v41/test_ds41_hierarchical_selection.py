"""Checkpoint decoder hierarchy over the native selector score boundary."""
import os
from types import SimpleNamespace

import pytest
import torch

from providerone.cuda.sm70.ds41_index_select import Selection
from providerone.families.deepseek_v4.cuda.kernels import attention_ops, index_shard, mu_packed, mu_reindex, mu_topk

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
pytestmark = pytest.mark.skipif(DEVICE == "cpu" and os.environ.get("TRITON_INTERPRET") != "1",
                                reason="CUDA or Triton interpreter required")


def _reference(source, scores, positions, valid, blocks, block):
    picks = torch.full((len(source), 512), -1, dtype=torch.int32)
    candidates = torch.full((len(source), blocks), -1, dtype=torch.int32)
    for row, (position, live) in enumerate(zip(positions.tolist(), valid.tolist(), strict=True)):
        if not live:
            continue
        length = position + 1
        complete, last = divmod(length - 1, block)
        block_scores = [source[row, j * block:(j + 1) * block].max().item() for j in range(complete)]
        ranking = sorted(range(complete), key=lambda j: (-block_scores[j], j))
        retained = sorted([complete, *ranking[:blocks - 1]])
        candidates[row, :len(retained)] = torch.tensor(retained)
        visible = [i for j in retained for i in range(j * block, min((j + 1) * block, length))]
        wins = sorted(sorted(visible, key=lambda i: (-scores[row, i].item(), i))[:512])
        picks[row, :len(wins)] = torch.tensor(wins)
        assert 0 <= last < block
    return candidates.to(source.device), picks.to(source.device)


def test_official_pool_boundary_and_replay():
    blocks, block, width = 2048, 8, 16400
    positions = torch.tensor([16383, 16384, 16391, 16399], device=DEVICE)
    valid = torch.tensor([True, True, True, False], device=DEVICE)
    column = torch.arange(width, device=DEVICE)
    source = (column // block).half().expand(4, -1).contiguous()
    # The newest block would be the worst, and the padding after it has
    # poisonous values. Neither may change the previously visible block scores.
    source[1, 16384] = -1
    source[1, 16385:16392] = torch.nan
    later = -(column // block).half().expand(4, -1).contiguous()
    candidates = torch.empty(4, blocks, dtype=torch.int32, device=DEVICE)
    full = torch.empty(4, 512, dtype=torch.int32, device=DEVICE)
    restricted = torch.empty_like(full)

    def select():
        mu_reindex.select_ranked(full, source, positions, valid, 1, mu_topk.topk,
                                 candidates=candidates, block=block, publish=True)
        mu_reindex.select_ranked(restricted, later, positions, valid, 1, mu_topk.topk,
                                 candidates=candidates, block=block, publish=False)

    def check():
        expected, picks = _reference(source.cpu(), later.cpu(), positions.cpu(), valid.cpu(), blocks, block)
        assert torch.equal(candidates.cpu(), expected)
        assert torch.equal(restricted.cpu(), picks)

    select()
    check()
    assert candidates[1, -1].item() == 2048
    assert restricted[0, 0].item() == 0 and restricted[1, 0].item() == 8
    if DEVICE == "cuda":
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            select()
        positions[1] = 16383
        valid[0] = False
        graph.replay()
        check()
        assert restricted[1, 0].item() == 0


def test_mixed_selector_writes_candidate_rows_back_in_step_order(monkeypatch):
    blocks, block, width = 128, 8, 1032
    positions = torch.tensor([1030, 1022, 1023, 1024, 0], device=DEVICE)
    valid = torch.tensor([True, True, True, True, False], device=DEVICE)
    source = (torch.arange(width, device=DEVICE) // block).half().expand(5, -1).contiguous()
    later = -source
    q = torch.zeros(5, 4, 128, dtype=torch.float16, device=DEVICE)
    weights = torch.zeros(5, 4, dtype=q.dtype, device=DEVICE)
    req = torch.tensor([0, 1, 1, 1, 2], dtype=torch.int32, device=DEVICE)
    decode = torch.tensor([0, 4], device=DEVICE)
    step = SimpleNamespace(prefill=[(1, 1, 4, 1024)], decode_index=decode, valid=valid, token_req=req)
    candidates = torch.empty(5, blocks, dtype=torch.int32, device=DEVICE)
    values = source

    def fake_index(*args, out, **kwargs):
        out.copy_(values.index_select(0, decode))

    def fake_candidates(q, weights, cache, block_table, pos, live, token_req, cand, *, layout, layer, block, out):
        # A pool consumer scores only the pool's slots (``mu_reindex.candidate_scores``): slot s of row t is
        # position cand[t, s // block] * block + s % block. Dead slots are unset by contract; poison them.
        assert torch.equal(pos, positions[decode]) and torch.equal(live, valid[decode])
        assert torch.equal(cand, candidates.index_select(0, decode)) and layer == 20
        slot = torch.arange(out.shape[1], device=out.device)
        blk = cand.to(torch.int64).gather(1, (slot // block).expand(len(cand), -1))
        position = blk * block + slot % block
        inside = (blk >= 0) & (position < (pos + 1)[:, None]) & live[:, None]
        scores = values.index_select(0, decode).gather(1, position.clamp(0, width - 1)).to(out.dtype)
        out.copy_(torch.where(inside, scores, torch.full_like(scores, float("nan"))))

    def fake_prefill(q, weights, keys, pos, valid, ratio, all_reduce, *, hierarchy):
        target = torch.empty(len(q), 512, dtype=torch.int32, device=q.device)
        cand, group, publish = hierarchy
        assert torch.equal(pos, positions[1:4])
        return mu_reindex.select_ranked(target, values[1:4, :1025].contiguous(), pos, valid, 1,
                                        mu_topk.topk, candidates=cand, block=group, publish=publish)

    monkeypatch.setattr(mu_packed, "index_scores", fake_index)
    monkeypatch.setattr(mu_reindex, "candidate_scores", fake_candidates)
    monkeypatch.setattr(mu_packed, "unpack_request_index", lambda *args, **kw: None)
    monkeypatch.setattr(mu_packed, "select_compressed_positions", fake_prefill)
    for publish in (True, False):
        output = mu_packed.select_positions(
            q, weights, positions, step, None, [None] * 3, layout=None, source=20, ratio=1,
            width=width, all_reduce=lambda x: x, hierarchy=(candidates, block, publish),
        )
        values = later
    expected, picks = _reference(source.cpu(), later.cpu(), positions.cpu(), valid.cpu(), blocks, block)
    assert torch.equal(candidates.cpu(), expected)
    assert torch.equal(output.cpu(), picks)


@pytest.mark.skipif(DEVICE == "cpu", reason="the selection is a CUDA kernel")
def test_position_sharded_reindex_uses_globally_gathered_scores():
    blocks, block, width, ranks = 128, 8, 1536, 8
    from providerone.families.deepseek_v4.cuda.kernels.index_shard import BN
    positions = torch.tensor([1024, width - 1], device=DEVICE)
    valid = torch.ones(2, dtype=torch.bool, device=DEVICE)
    source = (torch.arange(width, device=DEVICE) // block).half().expand(2, -1).contiguous()
    later = -source
    candidates, selection = torch.empty(2, blocks, dtype=torch.int32, device=DEVICE), Selection(DEVICE)
    rows = source.view(2, -1, ranks, BN).permute(2, 0, 1, 3).reshape(ranks, 2, -1)
    index_shard.select_gathered(rows, positions, valid, 1, selection=selection, hierarchy=(candidates, block, True))
    slots = later.view(2, -1, block)[torch.arange(2, device=DEVICE)[:, None], candidates.long().clamp(min=0)]
    got = selection.rank(torch.empty(2, 512, dtype=torch.int32, device=DEVICE),
                         slots.view(2, -1, ranks, block).permute(2, 0, 1, 3).reshape(ranks, 2, -1), positions, valid, 1,
                         width, group=block, pool=candidates)
    expected, picks = _reference(source.cpu(), later.cpu(), positions.cpu(), valid.cpu(), blocks, block)
    assert torch.equal(candidates.cpu(), expected)
    assert torch.equal(got.cpu(), picks)


def test_row_split_prefill_restores_candidate_rows_in_request_order():
    blocks, block, width = 128, 8, 1056
    tokens, first, world = 33, 1023, 2
    positions = torch.arange(first, first + tokens, device=DEVICE)
    valid = torch.ones(tokens, dtype=torch.bool, device=DEVICE)
    valid[31] = False
    q = torch.zeros(tokens, 32 // world, 128, dtype=torch.float16, device=DEVICE)
    q[:, 0, 0] = 1
    weights = torch.zeros(tokens, 32 // world, dtype=q.dtype, device=DEVICE)
    weights[:, 0] = 0.5
    keys = torch.zeros(width, 128, dtype=q.dtype, device=DEVICE)
    source = (torch.arange(width, device=DEVICE) // block).half().expand(tokens, -1).contiguous()
    later = source.amax() - source
    expected, picks = _reference(source.cpu(), later.cpu(), positions.cpu(), valid.cpu(), blocks, block)
    _, full = _reference(source.cpu(), source.cpu(), positions.cpu(), valid.cpu(), width // block, block)
    # The oracle's layer-20 result ranks all visible positions.
    gathered_outputs = {blocks: expected, 512: full}

    for rank in range(world):
        for publish, scores, wanted in ((True, source, full), (False, later, picks)):
            candidates = torch.empty(tokens, blocks, dtype=torch.int32, device=DEVICE) if publish else expected.to(DEVICE)
            keys[:, 0].copy_(scores[0])
            calls = 0

            def all_gather(send, recv):
                nonlocal calls
                calls += 1
                if calls <= 2:
                    recv.copy_(send)
                    return
                expected_rows = gathered_outputs[send.shape[1]] if publish else picks
                groups, group = attention_ops.split_groups(tokens, world)
                assert groups == 1
                framed = torch.full((world * group, send.shape[1]), -1, dtype=send.dtype, device=send.device)
                framed[:tokens].copy_(expected_rows)
                framed = framed.view(world, group, -1)
                assert torch.equal(send, framed[rank])
                recv.copy_(framed)

            actual = attention_ops.select_rows_split(q, weights, keys, positions, valid, 1, first_position=first,
                                                     rank=rank, world=world, all_gather=all_gather,
                                                     hierarchy=(candidates, block, publish))
            assert torch.equal(actual.cpu(), wanted)
            assert torch.equal(candidates.cpu(), expected)
            assert calls == (4 if publish else 3)


@pytest.mark.parametrize("rows", [6, 70])
@pytest.mark.parametrize("levels", [3, 4000])
def test_block_maxima_rank_the_same_positions_and_pool_as_every_score(monkeypatch, levels, rows):
    """attention_ops._rank_in_blocks against a sort of every visible score: the full layers' top 512 and the publishing
    layer's pool and top 512, with many ties (3 score levels) and with selections spread over about as many blocks as
    they are (4,000), a newest block that is the worst of all and one that is the best, rows shorter than the pool and
    than the top 512, and dead rows. Whatever the kernels leave uninitialized is NaN."""
    from ds41_index_scan_torch import block_maxima
    from providerone.cuda.sm70 import ds41_index_scan, ds41_pool_scores

    blocks, block, width = 1024, 8, 10_000
    g = torch.Generator().manual_seed(levels)
    source = (torch.randint(-levels // 4, levels, (6, width), generator=g) / 8.0).half()
    source[1, 9992:] = -1.0
    source[1, 9991] = levels             # the best key ends the last ranked block; the newest, partial one is not ranked
    source[2, 9000:] = levels
    source = source.repeat(-(-rows // 6), 1)[:rows].to(DEVICE)
    lengths = torch.tensor([10_000, 9_995, 9_003, 8_167, 601, 9_000], device=DEVICE).repeat(-(-rows // 6))[:rows]
    valid = torch.arange(rows, device=DEVICE) % 6 != 5
    visible = torch.where(valid, lengths, 0)

    def maxima(q, weights, keys, seen, columns):
        assert seen.dtype == torch.int32 and columns == width
        return block_maxima(source, seen)

    def slots(q, weights, keys, pool, size, positions, ratio):
        assert size == block and pool.shape[1] == 512          # the best blocks only, also inside the published pool
        slot = torch.arange(pool.shape[1] * size, device=DEVICE)
        at = pool.long()[:, slot // size] * size + slot % size
        live = (at >= 0) & (at < ((positions + 1) // ratio)[:, None])
        return torch.where(live, source[:len(pool)].gather(1, at.clamp(0, width - 1)), torch.nan)

    monkeypatch.setattr(ds41_index_scan, "block_maxima", maxima)
    monkeypatch.setattr(ds41_pool_scores, "scores", slots)
    _, full = _reference(source.cpu(), source.cpu(), (lengths - 1).cpu(), valid.cpu(), width // block, block)
    published, _ = _reference(source.cpu(), source.cpu(), (lengths - 1).cpu(), valid.cpu(), blocks, block)
    keys = torch.empty(width, 128, device=DEVICE)
    q = torch.empty(rows, 32, 128, device=DEVICE)
    for ratio in (1, 2):
        for pool in (None, torch.empty(rows, blocks, dtype=torch.int32, device=DEVICE)):
            picked = torch.empty(rows, 512, dtype=torch.int32, device=DEVICE)
            attention_ops._rank_in_blocks(picked, q, q[:, :, 0], keys, lengths * ratio - 1, valid, visible, width, ratio,
                                          pool)
            assert torch.equal(picked.cpu(), full.cpu())
            assert pool is None or torch.equal(pool.cpu(), published.cpu())
    with pytest.raises(ValueError, match="more pool blocks than selections"):
        attention_ops._rank_in_blocks(picked, q, q[:, :, 0], keys, lengths - 1, valid, visible, width, 1, pool[:, :512])


@pytest.mark.parametrize("first", [2000, 1000])
def test_a_pool_consumers_prompt_rows_read_only_their_pool(monkeypatch, first):
    """select_rows_split: a consumer hands its rows' pools to ds41_pool_scores, scans nothing, and selects the top 512
    of the full scan's scores inside the pool, also in a chunk that crosses the pool cutoff (1,024 positions), whose
    first rows see fewer blocks than the pool holds."""
    from ds41_index_scan_torch import _pool_scores, plain_scores
    from providerone.cuda.sm70 import ds41_index_scan, ds41_pool_scores

    blocks, block, tokens, world = 128, 8, 40, 2
    end = first + tokens
    g = torch.Generator().manual_seed(11)
    q = (torch.randint(-6, 7, (tokens, 4, 128), generator=g) * 0.25).half().to(DEVICE)
    w = (torch.randn(tokens, 4, generator=g) * 0.2).half().to(DEVICE)
    keys = (torch.randint(-6, 7, (end, 128), generator=g) * 0.25).half().to(DEVICE)
    positions = torch.arange(first, end, device=DEVICE)
    valid = torch.ones(tokens, dtype=torch.bool, device=DEVICE)
    newest = positions // block
    pool = torch.full((tokens, blocks), -1, dtype=torch.int32, device=DEVICE)
    for row, n in zip(pool, newest.tolist(), strict=True):
        others = torch.randperm(n, generator=g)[:blocks - 1].sort().values
        row[:len(others) + 1] = torch.cat((others, torch.tensor([n]))).to(row)
    pool[3, 60:] = -1                            # fewer blocks than the pool holds
    calls = []

    def scores(q, weights, keys, candidates, size, at, ratio):
        assert q.shape[1:] == (world * 4, 128) and q.is_contiguous() and size == block and ratio == 1
        calls.append(q.shape[0])
        return _pool_scores(q, weights, keys, candidates, size, at, ratio)

    monkeypatch.setattr(ds41_pool_scores, "scores", scores)
    monkeypatch.setattr(ds41_index_scan, "scores", None)
    monkeypatch.setattr(ds41_index_scan, "block_maxima", None)
    full = plain_scores(q.repeat(1, world, 1), w.repeat(1, world), keys)
    want = torch.empty(tokens, 512, dtype=torch.int32, device=DEVICE)
    mu_reindex.select_ranked(want, full, positions, valid, 1, mu_topk.topk, candidates=pool, block=block,
                             publish=False)
    _, group = attention_ops.split_groups(tokens, world)
    for rank in range(world):
        def all_gather(send, recv):
            recv.copy_(send)                     # both ranks hold the same heads; the other rank's rows are unread

        got = attention_ops.select_rows_split(q, w, keys, positions, valid, 1, first_position=first, rank=rank,
                                              world=world, all_gather=all_gather, hierarchy=(pool, block, False))
        mine = [r for r in range(tokens) if r // group % world == rank]
        assert torch.equal(got[mine], want[mine]) and (want >= 0).any()
    assert calls == [20, 20]


def test_target_publish_consume_and_reset_per_forward(monkeypatch):
    from providerone.families.deepseek_v4.cuda.kernels import rope_qdq
    from providerone.families.deepseek_v4.cuda.target import Target

    monkeypatch.setattr(rope_qdq, "rope_qdq", lambda q, *args, **kwargs: q)
    monkeypatch.setattr(index_shard, "head_weights", lambda x, weight, out=None: out)
    selected = []

    def selector(name):
        def select(*args, hierarchy, **kwargs):
            selected.append((name, hierarchy))
        return select

    # Decode rows without a decode_index take the position-sharded indexer, prefill the packed selector.
    monkeypatch.setattr(index_shard, "select_decode", selector("shard"))
    monkeypatch.setattr(mu_packed, "select_positions", selector("packed"))
    target = SimpleNamespace(
        g=SimpleNamespace(candidate_source=20, candidate_blocks=2048, candidate_block=8,
                          index_sources=(2, 8, 14, 20, 24, 28, 32, 36)),
        index_context=131072, pool=SimpleNamespace(cache=None, layout=None), _linear=lambda x, weight: x,
        c=SimpleNamespace(world=SimpleNamespace(all_gather=None)), w=SimpleNamespace(rank=0),
        _sum_half=lambda x: x, selection=None,
    )
    q = torch.zeros(1, 512, device=DEVICE)
    step = SimpleNamespace(prefill=[], positions=torch.zeros(1, dtype=torch.int64, device=DEVICE), block_table=None,
                           decode_index=None, valid=None, token_req=None)
    layer = SimpleNamespace(index=20, ratio=1, source=20, idx_wq_b=None, idx_proj=torch.zeros(4, 512, device=DEVICE))
    shared = {}
    Target._select(target, layer, q, q, step, None, shared)
    pool = shared["index_candidates"]
    assert selected.pop() == ("shard", (pool, 8, True))
    for index in (24, 28, 32, 36):
        layer.index = index
        Target._select(target, layer, q, q, step, None, shared)
        assert selected.pop() == ("shard", (pool, 8, False))
    assert "index_candidates" not in shared
    layer.index = 20
    Target._select(target, layer, q, q, step, None, {})
    name, hierarchy = selected.pop()
    assert name == "shard" and hierarchy[0] is not pool

    step.prefill = [(0, 0, 1, 16383)]
    Target._select(target, layer, q, q, step, None, {})
    assert selected.pop() == ("packed", None)
