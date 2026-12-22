"""Checkpoint decoder hierarchy over the native selector score boundary."""
import os
from types import SimpleNamespace

import pytest
import torch

from tensorfold.families.deepseek_v4.cuda.kernels import attention_ops, index_shard, mu_packed, mu_reindex, mu_topk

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


def test_position_sharded_reindex_uses_globally_gathered_scores():
    blocks, block, width, ranks = 128, 8, 1536, 8
    from tensorfold.families.deepseek_v4.cuda.kernels.index_shard import BN
    positions = torch.tensor([1024, width - 1], device=DEVICE)
    valid = torch.ones(2, dtype=torch.bool, device=DEVICE)
    source = (torch.arange(width, device=DEVICE) // block).half().expand(2, -1).contiguous()
    later = -source
    candidates = torch.empty(2, blocks, dtype=torch.int32, device=DEVICE)
    for scores, publish in ((source, True), (later, False)):
        rows = scores.view(2, -1, ranks, BN).permute(2, 0, 1, 3).reshape(ranks, 2, -1)
        got = index_shard.select_gathered(rows, positions, valid, 1, hierarchy=(candidates, block, publish))
    expected, picks = _reference(source.cpu(), later.cpu(), positions.cpu(), valid.cpu(), blocks, block)
    assert torch.equal(candidates.cpu(), expected)
    assert torch.equal(got.cpu(), picks)


@pytest.mark.parametrize("key_tiled", [False, True])
def test_row_split_prefill_restores_candidate_rows_in_request_order(monkeypatch, key_tiled):
    if key_tiled:
        monkeypatch.setattr(attention_ops, "_ROW_TILE_BYTES", 1 << 18)
    blocks, block, width = 128, 8, 1056
    tokens, first, world = 33, 1023, 2
    positions = torch.arange(first, first + tokens, device=DEVICE)
    valid = torch.ones(tokens, dtype=torch.bool, device=DEVICE)
    valid[31] = False
    q = torch.zeros(tokens, 4, 128, dtype=torch.float16, device=DEVICE)
    q[:, 0, 0] = 1
    weights = torch.zeros(tokens, 4, dtype=q.dtype, device=DEVICE)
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
                framed = torch.full((world * 32, send.shape[1]), -1, dtype=send.dtype, device=send.device)
                framed[:tokens].copy_(expected_rows)
                framed = framed.view(world, 32, -1)
                assert torch.equal(send, framed[rank])
                recv.copy_(framed)

            actual = attention_ops.select_rows_split(q, weights, keys, positions, valid, 1, first_position=first,
                                                     rank=rank, world=world, all_gather=all_gather,
                                                     hierarchy=(candidates, block, publish))
            assert torch.equal(actual.cpu(), wanted)
            assert torch.equal(candidates.cpu(), expected)
            assert calls == (4 if publish else 3)


@pytest.mark.parametrize("levels", [3, 4000])
def test_the_publishing_layer_ranks_the_same_positions_inside_its_pool(levels):
    """select_ranked(within_pool=True): the top 512 of every visible score all lie in the 1,024-block pool chosen from
    the same scores, with many ties (3 score levels) and with selections spread over about as many blocks as they
    are (4,000), a newest block that is the worst of all, and a row shorter than the pool."""
    blocks, block, width = 1024, 8, 10_000
    g = torch.Generator().manual_seed(levels)
    source = (torch.randint(0, levels, (4, width), generator=g) / 8.0).half().to(DEVICE)
    source[1, 9992:] = -1.0
    positions = torch.tensor([9999, 9994, 8166, 600], device=DEVICE)
    valid = torch.tensor([True, True, True, True], device=DEVICE)
    picks, pools = [], []
    for within_pool in (False, True):
        candidates = torch.empty(4, blocks, dtype=torch.int32, device=DEVICE)
        out = torch.empty(4, 512, dtype=torch.int32, device=DEVICE)
        mu_reindex.select_ranked(out, source, positions, valid, 1, mu_topk.topk, candidates=candidates, block=block,
                                 publish=True, within_pool=within_pool)
        picks.append(out)
        pools.append(candidates)
    assert torch.equal(picks[0], picks[1]) and torch.equal(pools[0], pools[1])
    wanted = source[0].cpu().float()
    order = sorted(range(width), key=lambda i: (-wanted[i].item(), i))[:512]
    assert picks[1][0].tolist() == sorted(order)
    with pytest.raises(ValueError, match="more pool blocks than selections"):
        mu_reindex.select_ranked(out, source, positions, valid, 1, mu_topk.topk, candidates=candidates[:, :512],
                                 block=block, publish=True, within_pool=True)


@pytest.mark.parametrize("first", [2000, 1000])
def test_a_pool_consumers_prompt_rows_read_only_their_pool(monkeypatch, first):
    """select_rows_split: a consumer hands its rows' pools to ds41_pool_scores (here the scores of the full scan at
    those slots, every other slot NaN) and selects what the full scan (``pool_min`` past the context) selects, also
    in a chunk that crosses the pool cutoff (1,024 positions), whose first rows see fewer blocks than the pool holds."""
    from tensorfold.cuda.sm70 import ds41_pool_scores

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
        dots = torch.einsum("rhd,nd->rhn", q.float(), keys.float()).half().relu()
        parts = (dots * weights[:, :, None]).float().view(len(q), world, 4, -1).sum(2).half().float()
        full = parts.sum(1).half()
        slot = torch.arange(candidates.shape[1] * size, device=q.device)
        position = candidates.long()[:, slot // size] * size + slot % size
        inside = (candidates[:, slot // size] >= 0) & (position < at[:, None] + 1)
        got = full.gather(1, position.clamp(0, len(keys) - 1))
        return torch.where(inside, got, torch.full_like(got, float("nan"))).contiguous()

    monkeypatch.setattr(ds41_pool_scores, "scores", scores)
    monkeypatch.setattr(ds41_pool_scores, "admits", lambda q: True)

    def select(rank, pool_min):
        def all_gather(send, recv):
            recv.copy_(send)                     # both ranks hold the same heads; the other rank's rows are unread

        got = attention_ops.select_rows_split(q, w, keys, positions, valid, 1, first_position=first, rank=rank,
                                              world=world, all_gather=all_gather, hierarchy=(pool, block, False),
                                              pool_min=pool_min)
        mine = [r for r in range(tokens) if r // 32 % world == rank]
        return got[mine]

    for rank in range(world):
        want = select(rank, end + 1)
        assert not calls
        assert torch.equal(select(rank, None), want) and calls == [32]
        assert (want >= 0).any()
        calls.clear()


def test_target_publish_consume_and_reset_per_forward(monkeypatch):
    from tensorfold.families.deepseek_v4.cuda.kernels import rope_qdq
    from tensorfold.families.deepseek_v4.cuda.target import Target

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
        _sum_half=lambda x: x,
    )
    q = torch.zeros(1, 512, device=DEVICE)
    step = SimpleNamespace(prefill=[], positions=None, block_table=None, decode_index=None, valid=None, token_req=None)
    layer = SimpleNamespace(index=20, ratio=1, source=20, idx_wq_b=None, idx_proj=None)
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
