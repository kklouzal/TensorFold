"""Held Gemma expert placement retires prefix and graph resources across both runtime modes."""
from types import SimpleNamespace

import pytest
import torch

from tensorfold.families.gemma4.sm70.engine import Decoder, Gemma4SM70Engine, SAFETY
from tensorfold.families.gemma4.sm70 import ops, prefix_host
from tensorfold.families.gemma4.sm70.graphs import MODE_ROUND
from tensorfold.families.gemma4.sm70.rings import RingLeases, SlidingRings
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


@pytest.mark.parametrize("borrower", ["live", "filling", "split", "paused-rank"])
def test_retirement_refuses_any_outstanding_request_owner(monkeypatch, borrower):
    engine, owner = drained_prefix_owner(monkeypatch)
    pending = object()
    owner.inflight.append(pending)
    if borrower == "live":
        owner.streams[0] = object()
    elif borrower == "paused-rank":
        engine.part = object()
    else:
        setattr(owner, borrower, [object()])
    snap_ids, operations = set(owner.snap_ids), list(engine.ops)
    with pytest.raises(RuntimeError, match="drained prefix owner"):
        owner.retire_placement_prefixes()
    assert owner.inflight == [pending]
    assert owner.snap_ids == snap_ids
    assert engine.ops == operations


def test_fenced_retirement_discards_the_last_cancelled_decode_batch(monkeypatch):
    engine, owner = drained_prefix_owner(monkeypatch)
    request = stream([17] * 1600)
    request.sid, request.done = 0, True
    owner.place(request, 2048, True)
    owner.streams[request.sid] = request
    batch = (MODE_ROUND, 1, [request], [(request.slot, 1600, 17)], [], object(), 0.0)
    owner.inflight.append(batch)

    Decoder.finish(owner, [request])
    assert not owner.streams and not owner.filling and request.st is None
    assert owner.inflight == [batch]
    start = len(engine.ops)
    owner.retire_placement_prefixes()
    assert not owner.inflight and not owner.snap_ids and not owner.kept and owner.held == 0
    assert engine.ops[start:] and all(op[0] in (ops.OP_DROP, ops.OP_DETACH) for op in engine.ops[start:])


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


def make_rank(graphs=True, leased=False):
    class Graph:
        def __init__(self, shape):
            self.gather_all = shape[0] == 1
            self.graph = object() if graphs else None
            self.out = (object(), None) if graphs else None
            self.local = object()
            self.full_rows = object() if self.gather_all else None

    rank = Gemma4SM70Engine.__new__(Gemma4SM70Engine)
    rank.part, rank.pad, rank.graphs = None, 4 if leased else 2, graphs
    rank.streams = 2
    rank.ring_leases = RingLeases(rank.streams, rank.pad) if leased else None

    def make_cache():
        physical_slots = rank.streams + 1 if leased else None
        rings = SlidingRings((0,), 1, rank.pad + 1, 2, 1, "cpu", physical_slots=physical_slots)
        rings.positions.zero_()
        return SimpleNamespace(capacity=[0] * rank.pad + [8], full=[None] * rank.pad + [torch.ones(4)],
                               sliding_rings=rings)

    rank.expert_memory_sample = lambda *args, **kwargs: None
    rank.comm = SimpleNamespace(check=lambda: None)
    rank.host_layout, rank.host_extents = {0: "old snapshot"}, {1: "old extent"}
    rank.snaps = {}
    rank.target = SimpleNamespace(device=torch.device("cpu"), frozen=graphs, pool=make_cache())
    rank.head = make_cache()
    if leased:
        rank._bind_rings(rank.pad, rank.ring_leases.physical(rank.pad))
    rank.shapes = {(mode, count): Graph((mode, count)) for mode in (1, 2, 3) for count in (1, 2)}
    rank.budget, rank.limit, rank.costs = 1000, 1024, {"old": 5}
    rank.warm_layer_ms = [0.1, 0.2]
    rank.decoder = SimpleNamespace(costs=rank.costs, layer_ms=[1, 2], round_ms=100, measuring=object())
    return rank


@pytest.mark.parametrize("graphs", [False, True])
@pytest.mark.parametrize("leased", [False, True])
def test_placement_refresh_keeps_pad_storage_and_original_decode_owners(monkeypatch, graphs, leased):
    rank = make_rank(graphs, leased)
    caches = (rank.target.pool, rank.head)
    pad = tuple(cache.full[rank.pad] for cache in caches)
    pad_lane = rank.streams if leased else rank.pad
    tables = [(table, table.clone()) for cache in caches for table in cache.sliding_rings.tables]

    def unexpected_capture():
        pytest.fail("live placement should retain the original decode captures")

    monkeypatch.setattr(rank, "_capture_decode_graphs", unexpected_capture)

    def warm():
        for current, cache in zip(pad, caches, strict=True):
            assert cache.full[rank.pad] is current
            assert not torch.count_nonzero(current)
            positions = cache.sliding_rings.positions
            assert torch.all(positions[:, pad_lane] == -1)
            assert not torch.count_nonzero(positions[:, :pad_lane])
        assert rank.target.frozen is graphs
        return 64

    costs = {key: float(key[1]) for key in rank.shapes}
    rank._warm_prompt = warm
    rank._measure_decode_costs = lambda: costs
    received = []
    rank._remaining_kv_budget = lambda transient, *, phase: received.append((transient, phase)) or rank.budget
    rank.verify_expert_decode_resources()
    rank.release_expert_host_prefixes()
    assert not rank.host_layout and not rank.host_extents
    owners = {key: (shape, shape.graph, shape.out, shape.local, shape.full_rows) for key, shape in rank.shapes.items()}
    rank.refresh_expert_decode()
    assert all(torch.equal(table, original) for table, original in tables)
    assert all((shape, shape.graph, shape.out, shape.local, shape.full_rows) == owners[key]
               for key, shape in rank.shapes.items())
    assert rank.budget == 1000 and rank.limit == 1024 and received == [(64, "decode-refreshed")]
    assert rank.decoder.costs == costs and rank.decoder.round_ms == 2.0
    assert rank.decoder.layer_ms == rank.warm_layer_ms and rank.decoder.measuring is None


@pytest.mark.parametrize("missing", ["frozen", "shape", "graph", "out", "local", "full_rows"])
def test_live_placement_refuses_incomplete_capture_resources(missing):
    rank = make_rank()
    if missing == "frozen":
        rank.target.frozen = False
    elif missing == "shape":
        del rank.shapes[(1, 1)]
    else:
        setattr(rank.shapes[(1, 1)], missing, None)
    with pytest.raises(RuntimeError, match="complete frozen decode catalogue"):
        rank.verify_expert_decode_resources()


def test_graph_retention_cannot_resume_requests_if_a_rank_lost_budget(monkeypatch):
    rank = make_rank()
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
    rank._warm_prompt = lambda: 1
    rank._capture_decode_graphs = lambda: None
    rank._measure_decode_costs = lambda: {(2, 2): 4.0}
    with pytest.raises(RuntimeError, match=r"sustain the admitted KV budget \(available 999 bytes, admitted 1000 bytes\)"):
        rank.refresh_expert_decode()
    assert rank.budget == 1000 and rank.limit == 1024 and rank.costs == {"old": 5}
    assert all(shape.graph is not None for shape in rank.shapes.values())
    assert exchanged == [1499]
    assert records == [
        ("prompt-warmed", {"transient": 1}),
        ("decode-refreshed", {"transient": 1, "sample": (free, total, allocated, reserved),
                        "local_budget": 1499, "budget": 999}),
    ]


def test_placement_fence_and_local_retirement_fail_closed_on_live_state(monkeypatch):
    rank = make_rank()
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


def test_live_placement_refuses_a_sliding_lease_even_without_linear_cache():
    rank = make_rank(leased=True)
    slot = rank.pad - 1
    rank._bind_rings(slot, rank.ring_leases.bind(slot))
    with pytest.raises(RuntimeError, match="active sliding KV bank"):
        rank.release_expert_host_prefixes()
    assert rank.host_extents and rank.host_layout
    rank._release_rings(slot)
    rank.release_expert_host_prefixes()
    assert not rank.host_extents and not rank.host_layout
