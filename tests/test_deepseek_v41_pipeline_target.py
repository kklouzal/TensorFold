"""Packed DeepSeek pipeline handoff ownership and sequence row geometry on CPU."""
from types import SimpleNamespace

import pytest
import torch

from tensorfold.families.deepseek_v4.cuda.target import PipelineBoundary, Shard, Target
from tensorfold.families.deepseek_v4.cuda.weights import LocalPipelineStage


def test_pipeline_stage_defers_the_actual_transition_to_the_output_owner(monkeypatch):
    from tensorfold.families.deepseek_v4.cuda.kernels import mhc_fused

    hidden = torch.zeros(2, 4, 5120, dtype=torch.float32)
    moe = torch.full((2, 5120), 3, dtype=torch.float16)
    pre, post, comb = torch.ones(2, 4), torch.full((2, 4), 2.0), torch.zeros(2, 4, 4)
    step = SimpleNamespace(ids=torch.zeros(2, dtype=torch.long), valid=torch.ones(2, dtype=torch.bool),
                           image=None, expert_sample=None, expert_prefill_phase=None, round_w576_routed=None)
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
