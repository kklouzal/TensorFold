"""CPU contract checks for exact stage graph replay and owned PP2 buffers."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from tensorfold.families.deepseek_v4.cuda.pipeline_decode import DecodeChoice, DecodeRow
from tensorfold.families.deepseek_v4.cuda.pipeline_dispatch import PipelineDispatch, PipelineInput, PipelineSlot
from tensorfold.families.deepseek_v4.cuda.pipeline_graph import CONTEXT, PAGES, PipelineStageGraph
from tensorfold.families.deepseek_v4.cuda.target import PIPELINE_OPERANDS, PipelineBoundary
from tensorfold.families.deepseek_v4.cuda.weights import LocalPipelineStage


def boundary(value):
    return PipelineBoundary(0, 1, *(torch.full((1, *shape), value, dtype=dtype) for _, shape, dtype in PIPELINE_OPERANDS))


@pytest.fixture
def stage_graph(monkeypatch):
    zeros, full = torch.zeros, torch.full
    monkeypatch.setattr(torch, "zeros", lambda *a, pin_memory=False, **kw: zeros(*a, **kw))
    monkeypatch.setattr(torch, "full", lambda *a, pin_memory=False, **kw: full(*a, **kw))
    events = []
    stream = SimpleNamespace(wait_stream=lambda _: events.append("wait"), synchronize=lambda: events.append("fence"))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: stream)
    monkeypatch.setattr(torch.cuda, "Stream", lambda **_: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "graph", lambda *_, **kw: nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: SimpleNamespace(
        replay=lambda: events.append("replay"), reset=lambda: events.append("reset")))

    def make(stage, forward):
        target = SimpleNamespace(w=SimpleNamespace(stage=LocalPipelineStage(stage), rank=0),
                                 context=CONTEXT, index_context=CONTEXT, device=torch.device("cpu"), slots=2,
                                 pool=SimpleNamespace(owned={0: list(range(PAGES))}),
                                 rotor_cache=SimpleNamespace(status=[0]), lattice=SimpleNamespace(check=lambda: None),
                                 engram_trace=None, hash_state=None, c2={}, forward_stage=forward)
        return PipelineStageGraph(target), events

    return make


def test_input_capture_owns_fresh_boundary_per_replay_and_fences_before_reset(stage_graph):
    static = boundary(0)
    calls = []

    def forward(step):
        assert step.req_slot.tolist() == [1] * 9
        assert not bool(step.valid[0]) and not step.pack_window_ring
        assert step.single_token_slots and step.block_table.shape == (1, 136)
        calls.append(step)
        return static

    g, events = stage_graph(0, forward)
    g.capture()
    assert len(calls) == 2 and g.replays == 0  # warm + capture body, separately one scratch replay
    a = g.run(0, 8192, 11, None)
    assert g.step.ids.tolist() == [11] and g.step.positions.tolist() == [8192]
    assert g.step.req_slot.tolist() == [0] + [1] * 8
    assert g.step.block_table[0].tolist() == list(range(PAGES))
    with pytest.raises(RuntimeError, match="not ready"):
        g.run(0, 8193, 12, None)
    with pytest.raises(RuntimeError, match="process containment"):
        g.close()
    a.take(0, 1, 1, torch.device("cpu"))
    g.complete()
    b = g.run(0, 8193, 12, None)
    assert b is not a and a._consumed and not b._consumed
    assert b.hidden.data_ptr() == a.hidden.data_ptr() == static.hidden.data_ptr()
    b.take(0, 1, 1, torch.device("cpu"))
    g.complete()
    g.close()
    assert events[-2:] == ["fence", "reset"] and g.step is None and g.replays == 2


def test_output_graph_copies_fresh_mutable_inputs_and_rejects_consumed_packet(stage_graph):
    def forward(step, rows, *, boundary):
        assert rows.tolist() == [0]
        boundary.take(0, 1, 1, torch.device("cpu"))
        return torch.zeros(1, 16, dtype=torch.float32)

    g, _ = stage_graph(1, forward)
    g.capture()
    a = boundary(2)
    assert g.run(0, 8192, 13, a) is g.output
    assert a._consumed and g.inbound[0].data_ptr() != a.hidden.data_ptr()
    g.inbound[0].zero_()  # Model the captured in-place residual update.
    assert bool((a.hidden == 2).all())
    g.complete()
    b = boundary(4)
    g.run(0, 8193, 14, b)
    assert bool((g.inbound[0] == 4).all())
    g.complete()
    with pytest.raises(ValueError, match="completed forward"):
        g.run(0, 8194, 15, b)
    with pytest.raises(RuntimeError, match="process containment"):
        g.close()


@pytest.mark.parametrize("ordinary", [False, True])
def test_dispatch_binds_graph_choice_and_waits_for_transport_before_releasing(ordinary):
    calls = []
    target = SimpleNamespace(w=SimpleNamespace(stage=LocalPipelineStage(0)),
                             pool=SimpleNamespace(owned={0: list(range(PAGES))}),
                             lattice=SimpleNamespace(check=lambda: None), rotor_cache=None, hash_state=None, c2={},
                             forward_stage=lambda _: calls.append("eager"))
    graph = SimpleNamespace(run=lambda *args: calls.append(("graph", args)), complete=lambda: calls.append("release"))
    slot = PipelineSlot(0, 1)
    dispatch = PipelineDispatch.__new__(PipelineDispatch)
    dispatch._target, dispatch._stage_graph = target, graph
    dispatch._step_sequence = 0
    dispatch._live = {slot: SimpleNamespace(prefill_done=ordinary)}
    dispatch._world = SimpleNamespace(rank=0)
    dispatch._materialize = lambda *_: None

    class Decode:
        def execute(self, sequence, rows, frame, choices, compute):
            calls.append(frame)
            compute(None, ())
            calls.append("fenced")
            return (DecodeChoice(6, 2.0),)

    dispatch._decode = Decode()
    dispatch._forward(b"ready", (PipelineInput(slot, (9,)),), (b"", (DecodeRow(0, 8193),), (8193,), 1))
    assert calls[0] == b"readyDS41-G1" + bytes([ordinary])
    assert calls[1:] == ([("graph", (0, 8192, 9, None)), "fenced", "release"] if ordinary else ["eager", "fenced"])
