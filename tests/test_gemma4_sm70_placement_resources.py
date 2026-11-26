"""Held Gemma expert placement retires prefix and graph resources across both runtime modes."""
from types import SimpleNamespace

import pytest
import torch

from tensorfold.families.gemma4.sm70.engine import Gemma4SM70Engine, SAFETY
from tensorfold.families.gemma4.sm70 import ops, prefix_host
from tests.test_gemma4_sm70_prefix import FakeEngine, Owner, SNAP, TOKEN, fill, finish, stream


def drained_prefix_owner(monkeypatch):
    monkeypatch.setattr(prefix_host, "_to_slab", lambda slab, offset, tensor: tensor)
    engine = FakeEngine(budget=2048 * TOKEN + 3 * SNAP)
    engine.part = None
    owner = Owner(engine, host=64 << 20)
    owner.inflight, owner.split = [], None
    for ids in (range(1600), [17] * 1600):
        request = stream(ids)
        owner.place(request, 2048, True)
        fill(owner, request)
        finish(owner, request)
    assert owner.kept and owner.snap_ids and owner.host_tier.entries and any(owner.host_tier.taken)
    return engine, owner


@pytest.mark.parametrize("borrower", ["live", "filling", "inflight", "split", "paused-rank"])
def test_retirement_refuses_any_outstanding_request_owner(monkeypatch, borrower):
    engine, owner = drained_prefix_owner(monkeypatch)
    if borrower == "live":
        owner.streams[0] = object()
    elif borrower == "paused-rank":
        engine.part = object()
    else:
        setattr(owner, borrower, [object()])
    snap_ids, operations = set(owner.snap_ids), list(engine.ops)
    with pytest.raises(RuntimeError, match="drained prefix owner"):
        owner.retire_placement_prefixes()
    assert owner.snap_ids == snap_ids
    assert engine.ops == operations


def test_prefix_retirement_drops_all_vram_and_host_exact_ends(monkeypatch):
    engine, owner = drained_prefix_owner(monkeypatch)
    tier = owner.host_tier
    next_id, statistics = tier.next_id, dict(tier.counters)
    for slot in owner.slots:
        slot.host_rows = object()
    operations = len(engine.ops)
    snapshot_count = len(owner.snap_ids)
    capacity_count = sum(bool(slot.capacity) for slot in owner.slots)
    owner.retire_placement_prefixes()
    opcodes = [op[0] for op in engine.ops[operations:]]
    assert opcodes == [ops.OP_DROP] * snapshot_count + [ops.OP_DETACH] * capacity_count
    assert not owner.kept and not owner.snap_ids and not owner.used and owner.held == 0
    assert not engine.snaps
    assert owner.free == list(reversed(owner.slots))
    assert all(not slot.capacity and slot.host_rows is None for slot in owner.slots)
    assert not tier.entries and not any(tier.taken) and tier.extents == 0 and not tier._gone
    assert tier.next_id == next_id and tier.counters == statistics
    assert tier.record()["used_bytes_per_rank"] == 0
    for ids in (range(1600), [17] * 1600):
        cold = stream(ids)
        owner.place(cold, 2048, True)
        assert cold.cached == 0
        fill(owner, cold)
        finish(owner, cold)
    assert tier.next_id > next_id and tier.entries


def test_prefix_retirement_refuses_inconsistent_ledger_before_any_effect(monkeypatch):
    engine, owner = drained_prefix_owner(monkeypatch)
    owner.held += 1
    before = list(engine.ops)
    with pytest.raises(RuntimeError, match="inconsistent prefix memory ledger"):
        owner.retire_placement_prefixes()
    assert engine.ops == before


def make_rank(graphs=True):
    class Graph:
        graph = out = local = full_rows = object()

        def __init__(self, shape):
            self.count = shape[1]
            self.log = []
            self.key = shape

        def stage(self, slots, positions, anchors):
            self.log.append((slots, positions, anchors))

        def capture(self, pool):
            self.graph = pool
            captured.append(self.key)

    captured = []
    rank = Gemma4SM70Engine.__new__(Gemma4SM70Engine)
    rank.part, rank.pad, rank.graphs = None, 2, graphs
    rank._expert_graphs_released = False
    rank.expert_memory_sample = lambda *args, **kwargs: None
    rank.comm = SimpleNamespace(check=lambda: None)
    rank.host_layout, rank.host_extents = {0: "old snapshot"}, {1: "old extent"}
    rank.snaps = {}
    rank.target = SimpleNamespace(device=torch.device("cpu"), frozen=graphs, pool=SimpleNamespace(
        capacity=[0, 0, 8], full=[None, None, torch.ones(4)], ring_p=torch.zeros((1, 3, 2)),
    ))
    rank.head = SimpleNamespace(full=[None, None, torch.ones(4)], ring_p=torch.zeros((1, 3, 2)))
    rank.shapes = {key: Graph(key) for key in ((2, 2), (1, 1), (1, 2))}
    rank.budget, rank.limit, rank.costs = 1000, 1024, {"old": 5}
    rank.warm_layer_ms = [0.1, 0.2]
    rank.decoder = SimpleNamespace(costs=rank.costs, layer_ms=[1, 2], round_ms=100, measuring=object())
    return rank, captured


@pytest.mark.parametrize("graphs", [False, True])
def test_recapture_reuses_pad_and_keeps_original_budget_and_shape_order(monkeypatch, graphs):
    rank, captured = make_rank(graphs)
    pool = object()
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: pool)

    def warm(*, memory_phase):
        assert memory_phase == "after-move"
        for cache in (rank.target.pool, rank.head):
            assert not torch.count_nonzero(cache.full[rank.pad])
            assert torch.all(cache.ring_p[:, rank.pad] == -1)
            assert not torch.count_nonzero(cache.ring_p[:, :rank.pad])
        assert rank.target.frozen is graphs
        return 64

    costs = {(2, 2): 4.0, (1, 1): 1.0, (1, 2): 2.0}
    rank._warm_prompt = warm
    rank._measure_decode_costs = lambda: costs
    received = []
    rank._remaining_kv_budget = lambda transient, *, phase: received.append((transient, phase)) or rank.budget

    with pytest.raises(RuntimeError, match="prior decode graph"):
        rank.recapture_expert_graphs()
    rank.release_expert_host_prefixes()
    assert not rank.host_layout and not rank.host_extents
    rank.release_expert_graphs()
    with pytest.raises(RuntimeError, match="already been released"):
        rank.release_expert_graphs()
    assert all(shape.graph is shape.out is shape.local is shape.full_rows is None for shape in rank.shapes.values())
    rank.recapture_expert_graphs()
    assert captured == ([(1, 2), (2, 2), (1, 1)] if graphs else [])
    assert all(shape.graph is (pool if graphs else None) for shape in rank.shapes.values())
    assert rank.budget == 1000 and rank.limit == 1024 and received == [(64, "recaptured")]
    assert rank.decoder.costs == costs and rank.decoder.round_ms == 4.0
    assert rank.decoder.layer_ms == rank.warm_layer_ms and rank.decoder.measuring is None


def test_recapture_cannot_resume_requests_if_a_rank_lost_budget(monkeypatch):
    rank, _ = make_rank()
    rank.world = 2
    exchanged = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    free, total = SAFETY + 1500, 1 << 40
    allocated, reserved = total - free - 2048, total - free - 1792
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free - 1000 * bool(exchanged), total))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: allocated)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: reserved + 1000 * bool(exchanged))

    def all_gather(mine, every):
        exchanged.append(int(mine[0]))
        every.copy_(torch.stack((mine[0], mine[0] - 500)))

    records = []
    rank.comm.all_gather = all_gather
    rank.expert_memory_sample = lambda phase, **kw: records.append((phase, kw))
    rank._warm_prompt = lambda *, memory_phase: 1
    rank._capture_decode_graphs = lambda: None
    rank._measure_decode_costs = lambda: {(2, 2): 4.0}
    rank.release_expert_graphs()
    with pytest.raises(RuntimeError, match=r"sustain the admitted KV budget \(available 999 bytes, admitted 1000 bytes\)"):
        rank.recapture_expert_graphs()
    assert rank.budget == 1000 and rank.limit == 1024 and rank.costs == {"old": 5}
    assert rank._expert_graphs_released
    assert exchanged == [1499]
    assert records == [
        ("prompt-warmed", {"transient": 1}),
        ("recaptured", {"transient": 1, "sample": (free, total, allocated, reserved),
                        "local_budget": 1499, "budget": 999}),
    ]


def test_prompt_workspace_trace_keeps_peak_minus_final_reserve(monkeypatch, capsys):
    rank, _ = make_rank()
    rank.rank, rank.prompt_rows = 1, 1024
    forwarded = []
    rank._forward = lambda *args: forwarded.append(args)
    allocated = iter((1024, 2048))
    reserved = iter((4096, 8192))
    free = iter((32768, 28672))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: next(allocated))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: next(reserved))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (next(free), 1 << 22))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 3072)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 9216)

    assert rank._warm_prompt(memory_phase="startup-repeat") == 1024
    assert len(forwarded) == 1 and forwarded[0][:3] == (rank.pad, 0, rank.prompt_rows)
    assert rank.layer_marks is None
    trace = capsys.readouterr().out
    assert "rank=1 phase=startup-repeat rows=1024" in trace
    assert "allocated_before=1024 allocated_peak=3072 allocated_after=2048" in trace
    assert "reserved_before=4096 reserved_peak=9216 reserved_after=8192" in trace
    assert "free_before=32768 free_after=28672" in trace


def test_placement_fence_and_local_retirement_fail_closed_on_live_state(monkeypatch):
    rank, _ = make_rank()
    effects = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: effects.append(("sync", device)))
    rank.comm.check = lambda: effects.append(("check", None))
    rank.part = object()
    with pytest.raises(RuntimeError, match="paused prompt"):
        rank.fence_expert_placement()
    assert not effects
    rank.part = None
    rank.fence_expert_placement()
    assert effects == [("sync", rank.target.device), ("check", None)]
    for stash in (rank.target.pool.full, rank.head.full):
        stash[0] = torch.ones(1)
        with pytest.raises(RuntimeError, match="retained"):
            rank.release_expert_host_prefixes()
        assert rank.host_extents and rank.host_layout
        stash[0] = None
