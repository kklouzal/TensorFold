"""What a DeepSeek-V4.1 verify frame launches, in which stream and behind what: the drafter's context beside the target."""
from types import SimpleNamespace

import pytest
import torch

from providerone.cuda.sm70 import ds41_hc, onecat_ds41
from providerone.families.deepseek_v4.cuda import ab
from providerone.families.deepseek_v4.cuda.dspark_fused import Forward
from providerone.families.deepseek_v4.cuda.dspark_graph import SpecShape
from providerone.families.deepseek_v4.cuda.dspark_head import DSparkHead
from providerone.families.deepseek_v4.cuda.kernels import band, mhc
from providerone.families.deepseek_v4.cuda.target import DRAFT_TAP_LAYERS, SHARED_FORK_MIN, Target

LAYERS = 40


class Stream:
    """``done``: the launches that have ended before the stream's next one starts."""

    def __init__(self):
        self.done = set()

    def wait_stream(self, other):
        self.done |= other.done


class Launches:
    """Every launch of a frame. One may read a resource only behind its last write, and write it only behind that write and
    every read since. ``MAIL``, the mailboxes of the gathers and sums, counts as written by each of them, so those have one
    order, the one they are submitted in on every rank."""

    def __init__(self, monkeypatch):
        self.main, self.side = Stream(), Stream()
        self.streams, self.past, self.used = [self.main], {}, {}
        monkeypatch.setattr(torch.cuda, "current_stream", lambda: self.streams[-1])
        monkeypatch.setattr(torch.cuda, "stream", self.on)

    def on(self, stream):
        launches = self

        class On:
            def __enter__(self):
                launches.streams.append(stream)

            def __exit__(self, *_):
                launches.streams.pop()
        return On()

    def __call__(self, name, reads=(), writes=()):
        done = self.streams[-1].done
        for resource in reads:
            assert self.used[resource][0] in done, f"{name} reads {resource} too early"
            self.used[resource].append(name)
        for resource in writes:
            assert set(self.used.get(resource, ())) <= done, f"{name} writes {resource} too early"
            self.used[resource] = [name]
        assert name not in self.past
        self.past[name] = frozenset(done)
        done.add(name)

    def beside(self, name):
        """The launches that may run at the same time."""
        return {other for other, past in self.past.items()
                if other != name and other not in self.past[name] and name not in past}


MAIL, DENSE, CONTEXT = "mailboxes", "the target's dense Scratch", "the context rows' Scratch"


def frame(monkeypatch, rows):
    """The launches of one ``SpecShape._verify`` of ``rows`` rows: the real order of ``Target`` and the head over stand-ins
    for their kernels."""
    launch = Launches(monkeypatch)
    table = torch.zeros(rows, 2)
    state = {"layer": 0}

    def transition(hidden, y, mix, norm, *_):
        i = state["layer"]
        launch(f"transition {i}", reads=[y], writes=["residual", MAIL])
        state["layer"] += 1
        return table, None

    def draft_tap(hidden, at, out):
        launch(f"tap {state['layer']}", reads=["residual"], writes=["taps" if state["layer"] // 2 == 39 else "earlier taps"])

    def dense(name, *scratch, reads=(), writes=()):
        return lambda *_args, **_more: launch(name, reads, [*writes, *scratch]) or [table, table]

    monkeypatch.setattr(ds41_hc, "transition", transition)
    monkeypatch.setattr(band, "draft_tap", draft_tap)
    monkeypatch.setattr(onecat_ds41, "shared_swiglu", lambda *_: table)
    monkeypatch.setattr(mhc, "fp32_projection", lambda *_args, **_more: None)
    monkeypatch.setattr(band, "route_local", lambda *_args, **_more: (None, None))
    monkeypatch.setattr(torch.Tensor, "is_cuda", True, raising=False)

    t = object.__new__(Target)
    t.device, t.index_context, t.native_hc, t.meeting, t.shared_stream = torch.device("cpu"), 8192, True, None, launch.side
    t.g = SimpleNamespace(hidden=2, experts=4, top_k=1, routed_scale=1.0)
    t.pool = SimpleNamespace(rings=[None] * LAYERS, cache=None, layout=None)
    t.rotor_cache, t.compressed_rope, t.window_rope = SimpleNamespace(status=None), object(), object()
    t.c = SimpleNamespace(sums_terms=lambda *_: True)
    t.w = SimpleNamespace(compact_expert_down=True, group=0, norm=None, layers=[])
    t.local = range(4)
    for i in range(LAYERS):
        hc = {f"{branch}_{part}": None for branch in ("attn", "ffn") for part in ("fn", "scale", "base")}
        t.w.layers.append(SimpleNamespace(
            index=i, engram_wkv=None, ratio=0, has_indexer=False, sink=None, attn_norm=None, ffn_norm=None, hc=hc, gate=None,
            gate_shift=0, gate_bias=None, expert_groups_changed=False, exp_place=None, exp_banks=(), gate_up_type=0,
            down_type=0, down_left=0, wo_a=dense(f"output {i}", DENSE, writes=["partial"]), wo_b=lambda x: [x],
            sh_gu=dense(f"shared expert {i}", DENSE), sh_down=dense(f"shared down {i}", DENSE, writes=[f"shared {i}"])))
    t.decode_query = {i: lambda *_args, layer, **_more: launch(f"queries {layer}", writes=["windows", DENSE]) or (table, None)
                      for i in range(LAYERS)}
    t._attend = lambda *_args, turn, **_more: launch(f"attention {turn[2]}", reads=["windows"]) or torch.zeros(rows, 1, 2)
    t._linear = lambda x, weight: weight(x)[0]
    t._route = lambda *_: (None, None)
    t.route_experts = SimpleNamespace(partials=lambda *_: launch(f"experts {state['layer'] // 2}") or (table, None))

    t._branch_sum = lambda _, *more: f"shared {state['layer'] // 2}" if more else "partial"     # what the next transition reads
    t.head_logits = lambda *_args, **_more: launch("head", reads=["residual"], writes=[DENSE, "logits"]) or table
    spec = SimpleNamespace(windows=lambda _: [table] * LAYERS,
                           backup_insert_rings=lambda *_: launch("store windows", reads=["windows"]))
    step = SimpleNamespace(ids=torch.zeros(rows), positions=torch.arange(rows), valid=None, single_token_slots=False, spec=spec,
                           req_slot=None, round_w576_routed=None, prefill=[])
    launch("embedding", writes=["residual", MAIL])
    t.begin = lambda _step: {
        "step": step, "hashes": None, "hidden": torch.zeros(rows, 4, 2), "pre": None, "mix": (table, None), "half": None,
        "next": 0, "image": None, "shard": None, "after": None, "skipped": 0, "rows": [rows] * LAYERS,
        "shared": {"topk": None, "rope_rows": (None, None), "rotor_valid": None}}

    def gather(part):
        launch("gather", reads=["part"], writes=["parts", MAIL])
        return part

    head, head.fused = object.__new__(DSparkHead), object.__new__(Forward)
    head.fused.packed = SimpleNamespace(
        main_proj=dense("projection", CONTEXT, reads=["taps"], writes=["part"]),
        context=lambda *_args, **_more: launch("context rows", reads=["parts"], writes=["draft ring", CONTEXT]))
    head.fused.comm, head.fused.frequencies, head.fused.ring = SimpleNamespace(gather_rank_major=gather), None, None
    shape = object.__new__(SpecShape)
    shape.target, shape.head, shape.scratch, shape.depth, shape.rejection = t, head, 9, 5, False
    shape.index_context, shape._logits, shape.packets, shape.row_of = 8192, None, None, None
    shape.row_indices, shape.owners, shape._staged = torch.arange(rows), torch.zeros(rows), torch.zeros(3, 1)
    shape.taps = torch.zeros(rows, 2 * len(DRAFT_TAP_LAYERS), dtype=torch.float16)
    shape._packet = lambda *_: launch("finish", reads=["logits", "draft ring"])
    shape.engine = SimpleNamespace(comm=SimpleNamespace(all_gather=lambda *_: launch("packets", writes=[MAIL])))
    shape._verify(step, None)
    assert launch.main.done == set(launch.past)             # the frame's end waits for the second stream
    return launch


@pytest.mark.parametrize("rows", [2, 3, 6, 40])
def test_the_drafters_context_runs_beside_the_last_attention_and_the_head(monkeypatch, rows):
    """``Launches`` checks every buffer's order; here, what may run at the same time as each launch of the context."""
    monkeypatch.setattr(ab, "current", "beside")
    launch = frame(monkeypatch, rows)
    order, last = list(launch.past), f"transition {2 * LAYERS - 1}"
    forks = rows >= SHARED_FORK_MIN
    # The projection is launched once the last taps are written and the same layer's queries, which fill the SMs, are out.
    at = order.index("projection")
    assert order[at - 2:at + 2] == ["tap 78", "queries 39", "projection", "attention 39"]
    if forks:                   # that layer's shared expert, next on the stream, ends the overlap
        assert launch.beside("projection") == {"attention 39", "output 39", "transition 78", "experts 39"}
    # The gather waits for the other GPUs: nothing beside it may do so too, or need every SM for blocks that meet.
    assert launch.beside("gather") == launch.beside("context rows") == {"store windows", "head"}
    assert last in launch.past["gather"] and {"store windows", last} <= launch.past["head"]
    # It is out before the head, whose blocks would go first otherwise.
    assert order[order.index(last) + 1:] == ["gather", "context rows", "store windows", "head", "finish", "packets"]
    # The layers' own branches are as they were.
    assert all(("experts 7" in launch.beside(f"shared {part} 7")) == forks for part in ("expert", "down"))


@pytest.mark.parametrize("rows", [2, 3, 6, 40])
def test_the_frames_of_base_keep_the_order_before(monkeypatch, rows):
    """Experiment only."""
    monkeypatch.setattr(ab, "current", "base")
    launch = frame(monkeypatch, rows)
    order, last = list(launch.past), f"transition {2 * LAYERS - 1}"
    assert order[order.index(last):] == [last, "store windows", "projection", "gather", "context rows", "head", "finish", "packets"]
    assert all(launch.beside(name) == {"head"} for name in ("projection", "gather", "context rows"))


def test_work_beside_the_last_tap_needs_a_segment_that_crosses_it(monkeypatch):
    t = object.__new__(Target)
    t.device, t.g = torch.device("cpu"), SimpleNamespace(hidden=2)
    t.w = SimpleNamespace(layers=[SimpleNamespace(index=i, engram_wkv=None) for i in range(LAYERS)])
    rows, out = torch.arange(3), torch.zeros(3, 6, dtype=torch.float16)
    for first, stop in ((0, 78), (79, 80)):
        with pytest.raises(ValueError, match="before the work beside its last tap"):
            t.layers_with_draft_taps({"next": first}, stop, rows, out, beside=lambda: None)
