"""Packed DeepSeek pipeline handoff ownership and sequence row geometry on CPU."""
from types import SimpleNamespace

import pytest
import torch

from tensorfold.families.deepseek_v4.cuda.target import BLOCK, PipelineBoundary, Pool, Shard, Target
from tensorfold.families.deepseek_v4.cuda.weights import Geometry, LocalPipelineStage


def test_pipeline_stage_defers_the_actual_transition_to_the_output_owner(monkeypatch):
    from tensorfold.families.deepseek_v4.cuda.kernels import mhc_fused

    hidden = torch.zeros(2, 4, 5120, dtype=torch.float32)
    moe = torch.full((2, 5120), 3, dtype=torch.float16)
    pre, post, comb = torch.ones(2, 4), torch.full((2, 4), 2.0), torch.zeros(2, 4, 4)
    step = SimpleNamespace(ids=torch.zeros(2, dtype=torch.long), valid=torch.ones(2, dtype=torch.bool),
                           spec=None, image=None, expert_sample=None, expert_prefill_phase=None,
                           round_w576_routed=None)
    a = Target.__new__(Target)
    a.w = SimpleNamespace(stage=LocalPipelineStage(0), layers=[object()], rank=1, norm=None)
    a.moe = lambda *_args: moe
    a.max_tokens = 2
    a.begin = lambda _: {"step": step, "hashes": None, "shared": {}, "shard": None, "hidden": hidden,
                         "pre": pre, "mix": None, "half": (moe, (pre, post, comb), moe), "next": 1, "image": None}

    def unexpected(*_args):
        pytest.fail("the input stage performed the output stage's mHC transition")

    monkeypatch.setattr(mhc_fused, "hc_transition", unexpected)
    outgoing = a.forward_stage(step)
    assert (outgoing.hidden, outgoing.y, outgoing.pre, outgoing.post, outgoing.comb) == (hidden, moe, pre, post, comb)

    b = Target.__new__(Target)
    first = SimpleNamespace(index=20, attn_norm=object(), hc={key: object() for key in (
        "attn_fn", "attn_scale", "attn_base")})
    b.w = SimpleNamespace(stage=LocalPipelineStage(1), layers=[first], rank=1, tp=4)
    b.device, b.rotor_cache, b.max_tokens = torch.device("cpu"), None, 2
    received = PipelineBoundary(1, 2, hidden.clone(), moe.clone(), pre.clone(), post.clone(), comb.clone())
    inputs = torch.zeros(2, 5120, dtype=torch.float16)
    next_mix = (object(), object(), object())
    calls = []

    def transition(residual, y, post_arg, comb_arg, pre_arg, norm, fn, scale, base):
        assert (residual, y, pre_arg, post_arg, comb_arg) == (
            received.hidden, received.y, received.pre, received.post, received.comb)
        assert (norm, fn, scale, base) == (first.attn_norm, *first.hc.values())
        residual.fill_(7)
        return inputs, next_mix

    def output_layers(state, stop):
        assert state["mix"] == (inputs, next_mix)
        assert state["shared"] == {"topk": None} and state["hashes"] is None
        assert state["step"] is step and state["next"] == 0 and stop == 2
        calls.append("layers")

    monkeypatch.setattr(mhc_fused, "hc_transition", transition)
    b.layers = output_layers
    b.end = lambda _state, _rows: "logits"
    assert b.forward_stage(step, logits_rows=torch.tensor([1]), boundary=received) == "logits"
    assert calls == ["layers"] and torch.count_nonzero(hidden) == 0
    assert (received.hidden == 7).all()
    with pytest.raises(ValueError, match="completed forward"):
        b.forward_stage(step, boundary=received)

    step.spec = object()
    with pytest.raises(ValueError, match="fixed text stage"):
        a.forward_stage(step)


def test_pipeline_boundary_refuses_aliases_and_foreign_rank():
    hidden = torch.zeros(2, 4, 5120, dtype=torch.float32)
    y = torch.zeros(2, 5120, dtype=torch.float16)
    pre = torch.zeros(2, 4)
    comb = torch.zeros(2, 4, 4)
    boundary = PipelineBoundary(2, 2, hidden, y, pre, pre, comb)
    with pytest.raises(ValueError, match="another rank"):
        boundary.take(1, 2, 2, hidden.device)
    with pytest.raises(ValueError, match="operands overlap"):
        boundary.take(2, 2, 2, hidden.device)


def test_pipeline_boundary_refuses_a_logically_negated_operand_before_use():
    hidden = torch.zeros(2, 4, 5120, dtype=torch.float32)
    y = torch.zeros(2, 5120, dtype=torch.float16)
    pre, post = torch.zeros(2, 4), torch.ones(2, 4)
    comb = torch.zeros(2, 4, 4)
    boundary = PipelineBoundary(2, 2, hidden, torch._neg_view(y), pre, post, comb)
    with pytest.raises(ValueError, match="exact contiguous mHC operands"):
        boundary.take(2, 2, 2, hidden.device)
    boundary.y = y
    assert boundary.take(2, 2, 2, hidden.device)[1] is y


def test_pipeline_attention_reuses_each_eight_head_kernel_on_the_matching_slice(monkeypatch):
    from tensorfold.cuda.sm70 import ds41_sparse_attention

    counts = []
    query = torch.arange(16, dtype=torch.float16).view(1, 16, 1).expand(2, -1, 512).contiguous()
    sink = torch.arange(16, dtype=torch.float32)
    ring = torch.empty(0, dtype=torch.uint8)
    window = torch.ones(2, 272, dtype=torch.uint8)
    step = SimpleNamespace(positions=object(), req_slot=object(), image=None, num_reqs=2, prefill=[])

    def attend(local, positions, _step, slots, ring_arg, window_arg, local_sink, **kw):
        assert _step is step and positions is step.positions and slots is step.req_slot
        assert ring_arg is ring and window_arg is window and kw["decode_window"] is False
        assert local.shape == (2, 8, 512) and local.is_contiguous() and local_sink.shape == (8,)
        assert torch.equal(local[0, :, 0].float(), local_sink)
        counts.append(local_sink[0].item())
        return local

    monkeypatch.setattr(ds41_sparse_attention, "attend", attend)
    assert torch.equal(Target._attend(None, query, step, ring, window, sink), query)
    assert counts == [0, 8]


@pytest.mark.parametrize("world,padded_rows", [(4, 1028), (8, 1032)])
def test_shard_zero_pads_exactly_to_its_own_group_size(world, padded_rows):
    shard = Shard.of(1025, world - 1, world)
    part = torch.ones(1025, 1, dtype=torch.float16)
    padded = shard.padded(part)
    assert padded.shape == (padded_rows, 1) and padded.dtype == torch.float32
    assert torch.equal(padded[:1025], part.float()) and not torch.count_nonzero(padded[1025:])
    assert shard.take(padded).shape[0] == 1025 - (world - 1) * shard.size


@pytest.mark.parametrize("stage,sources,page_bytes", [(0, {2: 2, 8: 2, 14: 2}, 32640), (1, {20: 1}, 21760)])
def test_pipeline_pool_owns_only_local_packed_pages_and_rings(stage, sources, page_bytes):
    from tensorfold.families.deepseek_v4.cuda.kernels.mu_packed import PackedLayout

    geometry = Geometry(compress_ratios=(0, 0) + (2,) * 18 + (1,) * 20)
    layers = LocalPipelineStage(stage).layer_ids
    pool = Pool(geometry, 2, 2, "cpu", layout=PackedLayout(sources, BLOCK, rotorquant=True), layer_ids=layers)
    assert pool.cache.shape == (2, page_bytes)
    assert [i for i, ring in enumerate(pool.rings) if ring is not None] == list(layers)
    for layer in layers:
        pool.rings[layer].fill_(3)
    pool.reset_ring(0)
    assert all(not torch.count_nonzero(pool.rings[i][0]) and (pool.rings[i][1] == 3).all() for i in layers)
    assert pool.attach(0, BLOCK + 1) == [0, 1]
    pool.detach(0)
    assert pool.owned == {} and pool.free == [1, 0]


def test_pipeline_index_candidate_source_and_consumers_stay_with_stage_one(monkeypatch):
    from tensorfold.families.deepseek_v4.cuda.kernels import mu_packed, rope_qdq

    geometry = Geometry()
    target = Target.__new__(Target)
    target.g, target.index_context = geometry, 131072
    target.w = SimpleNamespace(tp=4, rank=2)
    target.c = SimpleNamespace(world=SimpleNamespace(all_gather=object()))
    target.pool = SimpleNamespace(cache=object(), layout=object())
    target._linear = lambda _value, weight: weight
    step = SimpleNamespace(positions=object(), valid=object(), token_req=object(), prefill=[], decode_index=None,
                           block_table=object())
    hidden = torch.zeros(2, geometry.hidden, dtype=torch.float16)
    query = torch.zeros(2, 8 * 128, dtype=torch.float16)
    weights = torch.zeros(2, 8, dtype=torch.float16)
    shared, calls = {}, []

    def select(_query, _weights, _positions, received, _pool, _table, **kw):
        assert received is step
        assert kw["row_split"] == (2, 4, target.c.world.all_gather)
        calls.append(kw["hierarchy"])

    monkeypatch.setattr(mu_packed, "select_positions", select)
    monkeypatch.setattr(rope_qdq, "rope_qdq", lambda q, *_args, **_kw: q)
    for layer in (14, 20, 24, 36):
        ly = SimpleNamespace(index=layer, ratio=2 if layer == 14 else 1, source=geometry.source_of(layer),
                             idx_wq_b=query, idx_proj=weights)
        target._select(ly, hidden, hidden, step, None, shared)
    assert calls[0] is None
    candidate_rows, block, publish = calls[1]
    assert publish and block == 8 and candidate_rows.shape == (2, 2048)
    assert all(rows is candidate_rows and b == block and not pub for rows, b, pub in calls[2:])
    assert "index_candidates" not in shared


def test_packed_index_reduce_receives_initialized_causal_tails(monkeypatch):
    from tensorfold.families.deepseek_v4.cuda.kernels import mu_packed

    query = torch.empty(2, 8, 128, dtype=torch.float16)
    weights = torch.empty(2, 8, dtype=torch.float16)
    positions = torch.tensor([1, 7])
    step = SimpleNamespace(prefill=[], decode_index=None, valid=torch.tensor([True, False]), token_req=None)

    def score(*args, out, **kwargs):
        out[0, :2] = torch.tensor([-3.0, 8.0], dtype=out.dtype)

    def reduce(scores):
        assert scores.dtype == torch.float32 and scores.shape == (2, 512)
        assert scores[0, :2].tolist() == [-3.0, 8.0]
        assert not torch.count_nonzero(scores[0, 2:]) and not torch.count_nonzero(scores[1])
        return scores

    empty = torch.empty

    def allocate_with_poison(*shape, **kwargs):
        out = empty(*shape, **kwargs)
        return out.fill_(float("nan")) if out.shape == (2, 512) and out.dtype == torch.float32 else out

    monkeypatch.setattr(torch, "empty", allocate_with_poison)
    monkeypatch.setattr(mu_packed, "index_scores", score)
    monkeypatch.setattr(mu_packed, "_topk", lambda *_args: None)
    mu_packed.select_positions(query, weights, positions, step, None, None, layout=None, source=20,
                               ratio=1, width=512, all_reduce=reduce, score_dtype=torch.float32)
