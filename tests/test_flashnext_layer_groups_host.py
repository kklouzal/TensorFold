"""Flash Next prompt passes in layer groups while replies decode (MultiDecoder host logic, no GPU): the shared group
plan, the rank-identical stops, a grouped pass's progress/completion, and cancellation/settling."""

from types import SimpleNamespace

import pytest
import torch

from tensorfold.cuda.geometry import group_target, layer_costs, layer_groups, note_layer_cost
from tensorfold.families.qwen4_exp.cuda import multi as M

L = 8


def test_layer_groups_keep_groups_under_target_and_end_with_every_layer():
    cost = [10.0] * L
    assert layer_groups(cost, 100.0) == [L]
    stops = layer_groups(cost, 30.0)
    edges = [0] + stops
    assert stops[-1] == L and stops == sorted(set(stops))
    assert max(sum(cost[a:b]) for a, b in zip(edges, edges[1:])) <= 30.0


class Event:
    clock = 0.0

    def __init__(self, enable_timing=False):
        self.t = None

    def record(self):
        Event.clock += 2.0                              # every layer: 2 ms
        self.t = Event.clock

    def query(self):
        return True

    def elapsed_time(self, other):
        return other.t - self.t


def decoder(monkeypatch, gap=100.0):
    calls = []

    def layers(w, segs, b, pending, l0, l1, *, cuts=(), marks=None):
        calls.append((l0, l1))
        for _ in range(l0, l1):
            event = Event()
            event.record()
            marks.append(event)
        return ("pending", l1)

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(M, "prompt_layers", layers)
    monkeypatch.setattr(M, "prompt_begin", lambda w, segs, b: calls.append("begin"))
    monkeypatch.setattr(M, "finish", lambda w, mixer, b, R, pending, logits, ends: calls.append(("finish", pending))
                        or torch.zeros(4, 3))
    monkeypatch.setattr(M, "_kv_check", lambda segs, comm=None: None)
    d = object.__new__(M.MultiDecoder)
    d.w = SimpleNamespace(layers=[object()] * L, mixer=None, comm=None)
    d.gap_ms, d.group_round_ms, d._gap_inputs = gap, None, None
    d.layer_samples, d.layer_notes = [[] for _ in range(L)], []
    d._grouped = d._grouped_ready = None
    d.row_s = d.round_s = None
    d.controller, d.passed = None, {}
    d.pbuf = SimpleNamespace(rotor_lookup=True)
    s = SimpleNamespace(sid=1, prompt=list(range(4096)), cancel=None, carry=None)
    d.filling = [s]
    d._prepare_pass = lambda pieces: (None, [("state", 0, 1024)], [], [])
    d._absorb = lambda pieces, segs, cuts: ["last"]
    d._joined = lambda pieces, heads, lasts, spent: calls.append(("joined", lasts)) or []
    return d, s, calls


def test_stops_need_measured_costs_and_follow_the_leaders_estimates(monkeypatch):
    d, _, _ = decoder(monkeypatch, gap=175.0)          # the stops below are this gap's
    assert d._layer_stops(1024) is None                 # nothing measured yet: a merged whole pass
    d.row_s, d.round_s = 0.32e-3, 0.065                 # 1,024 rows: 328 ms a pass; 65 ms a round
    stops = d._layer_stops(1024)
    assert stops == [2, 4, 6, L]                        # 110 ms groups: two 41 ms layers each
    assert d._layer_stops(256) is None                  # 82 ms: one group, so the window rides it (merged)
    d._gap_inputs = {"row_ms": 0.32, "round_ms": 160.0}          # the leader's, sent with the round
    assert len(d._layer_stops(1024)) == 8               # target floor gap/4: every rank cuts the same layers


def test_grouped_pass_runs_one_group_a_round_then_completes_and_measures(monkeypatch):
    d, s, calls = decoder(monkeypatch)
    d._group_start([(s, 0, 1024)], [3, 6, L])
    assert d.pbuf.rotor_lookup is False and calls == ["begin"]
    marks, done = d._group()
    assert done is None and d._grouped.layer == 3 and d._grouped.pending == ("pending", 3)
    d._group_timed(marks, 0.050)                        # the group's 3 layers took 6 ms of a 50 ms round
    assert layer_costs(d.layer_samples, 1024) == [2.0] * 3 + [None] * 5
    assert d.group_round_ms == pytest.approx(44.0)
    marks, done = d._group()
    assert done is None
    d._group_timed(marks, 0.050)
    marks, (g, heads, lasts) = d._group()
    assert d._grouped is None and lasts == ["last"] and heads is None
    assert calls[1:] == [(0, 3), (3, 6), (6, L), ("finish", ("pending", L))]
    d._group_timed(marks, 0.050)
    assert layer_costs(d.layer_samples, 1024) == [2.0] * L


def test_cancel_waits_for_the_grouped_pass_and_the_next_round_settles_it(monkeypatch):
    d, s, calls = decoder(monkeypatch)
    d._group_start([(s, 0, 1024)], [3, 6, L])
    d._group()
    assert d.cancel([s]) == [] and d.filling == [s]     # its DeltaNet states hold 3 layers: not cancelled mid-pass
    s.cancel = SimpleNamespace(is_set=lambda: True)
    assert d._group_settle([object()]) == []            # a cancelled prompt in it: the remaining layers at once
    assert calls[-3:] == [(3, L), ("finish", ("pending", L)), ("joined", ["last"])]
    assert d._grouped is None and d._grouped_ready is None


def test_without_decoding_replies_the_pass_completes_before_any_other(monkeypatch):
    d, s, calls = decoder(monkeypatch)
    d._group_start([(s, 0, 1024)], [3, 6, L])
    d._group()
    d._group_settle([])
    assert calls[-3:] == [(3, L), ("finish", ("pending", L)), ("joined", ["last"])] and d._grouped is None


# ------------------------------------------------------------------------------------- layer costs by planned rows
# One layer's affine cost (Gemma 4 SM70 V100 TP8 order of magnitude, per layer of 30): a near-fixed weight pass plus
# a per-row share. A chunk's cost per row then falls with its rows.

def affine(rows, fixed=1.65, per_row=0.0057):
    return fixed + per_row * rows


def test_short_samples_then_a_long_pass_estimates_the_long_cost():
    samples = [[] for _ in range(L)]
    for rows in (60, 121, 33, 90, 25):
        note_layer_cost(samples, rows, 0, [affine(rows)] * L)
    # the latest chunk's cost per row times the rows (the earlier model) put 1,024 rows at ~10x their cost
    assert affine(25) / 25 * 1024 > 9 * affine(1024)
    assert layer_costs(samples, 1024) == pytest.approx([affine(1024)] * L)
    note_layer_cost(samples, 1024, 0, [affine(1024)] * L)
    assert layer_costs(samples, 700) == pytest.approx([affine(700)] * L)      # between two samples: the line


def test_long_samples_then_a_short_pass_estimates_the_short_cost():
    samples = [[] for _ in range(2)]
    note_layer_cost(samples, 1024, 0, [affine(1024)] * 2)
    assert layer_costs(samples, 25) == pytest.approx([affine(1024) * 25 / 1024] * 2)    # one sample: scaled by rows
    note_layer_cost(samples, 512, 0, [affine(512)] * 2)
    assert layer_costs(samples, 25) == pytest.approx([affine(25)] * 2)
    assert layer_costs(samples, 4096) == pytest.approx([affine(4096)] * 2)


def test_extensions_stay_within_the_monotone_bounds():
    samples = [[[100, 50.0], [200, 40.0]]]             # inconsistent (e.g. another context): the larger pass cheaper
    assert layer_costs(samples, 400) == [40.0]           # never below the largest sample's cost
    assert layer_costs(samples, 50) == [50.0]            # never above the smallest sample's cost
    samples = [[[100, 10.0], [200, 30.0]]]               # cost per row rising: no negative fixed cost
    assert layer_costs(samples, 50) == [5.0]             # at least the smallest sample's per-row rate
    assert layer_costs(samples, 400) == [60.0]           # at most the largest sample's per-row rate


def test_samples_stay_bounded_one_per_row_class():
    samples = [[]]
    for _ in range(3):
        for rows in range(17, 4097):
            note_layer_cost(samples, rows, 0, [affine(rows)])
    assert [r for r, _ in samples[0]] == [31, 63, 127, 255, 511, 1023, 2047, 4095, 4096]   # each class's latest
    for _ in range(5):
        note_layer_cost(samples, 1024, 0, [9.0])         # identical rows: one sample, the latest
    assert len(samples[0]) == 9 and samples[0][6] == [1024, 9.0] and layer_costs(samples, 1024) == [9.0]


def test_layer_cost_inputs_are_checked_and_unmeasured_layers_are_none():
    samples = [[] for _ in range(3)]
    assert layer_costs(samples, 64) == [None] * 3
    note_layer_cost(samples, 1, 1, [0.5, 0.5])          # one row, layers 1-2
    assert layer_costs(samples, 1) == [None, 0.5, 0.5] and layer_costs(samples, 3) == [None, 1.5, 1.5]
    for rows, first, ms in ((0, 0, [1.0]), (-4, 0, [1.0]), (8.0, 0, [1.0]), (8, 2, [1.0, 1.0]), (8, -1, [1.0])):
        with pytest.raises(ValueError):
            note_layer_cost(samples, rows, first, ms)


def test_every_rank_cuts_the_same_layers_from_the_leaders_samples(monkeypatch):
    """Under tensor parallelism the leader's measured samples ride its next round frame; every other rank adds them
    to its copy of the leader's table (never its own measurements), so all ranks cut a pass at the same layers."""
    import json

    leader, s, _ = decoder(monkeypatch, gap=175.0)
    follower, _, _ = decoder(monkeypatch, gap=175.0)
    leader.w.comm, follower.w.comm = SimpleNamespace(rank=0), SimpleNamespace(rank=1)
    leader.row_s, leader.round_s = 0.32e-3, 0.065
    note_layer_cost(leader.layer_samples, 1024, 0, [41.0] * L)     # an earlier full pass (shipped before)
    note_layer_cost(follower.layer_samples, 1024, 0, [41.0] * L)
    for d in (leader, follower):                                     # a short grouped pass, on every rank
        Event.clock = 0.0
        d._prepare_pass = lambda pieces: (None, [("state", 0, 64)], [], [])
        d._group_start([(s, 0, 64)], [3, L])
        d._group_timed(d._group()[0], 0.050)
        d._group_timed(d._group()[0], 0.050)
    assert follower.layer_samples == [[[1024, 41.0]]] * L            # its own measurements stay out
    assert leader.layer_samples == [[[64, 2.0], [1024, 41.0]]] * L and len(leader.layer_notes) == 2
    frame = leader.gap_frame()                                       # the next round's frame
    assert len(frame["layer_notes"]) == 2 and len(leader.gap_frame()["layer_notes"]) == 2   # kept until published
    before = [list(layer) for layer in leader.layer_samples]
    leader.take_gap_frame(frame)                                     # published: every rank dispatches it
    follower.take_gap_frame(json.loads(json.dumps(frame)))
    assert leader.layer_notes == [] and leader.gap_frame()["layer_notes"] == []
    assert leader.layer_samples == before == follower.layer_samples
    stops = [leader._layer_stops(rows) for rows in (1024, 300, 64)]
    target = group_target(175.0, leader.gap_inputs()["round_ms"])
    assert stops[0] == layer_groups([41.0] * L, target) != [L]        # the full pass's own cost
    assert [follower._layer_stops(rows) for rows in (1024, 300, 64)] == stops
