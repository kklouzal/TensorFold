"""The residual that the GPUs of a half share (``ds41_hc_quarter.Residual``) without a GPU: what its chain of launches refuses,
which steps have one, and how the target's forward and the drafter hand it every sum, Engram layer and draft tap."""

import threading
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from providerone.cuda import comm as comm_module
from providerone.cuda.sm70 import ds41_hc_quarter
from providerone.families.deepseek_v4.cuda import dspark_weights as dw
from providerone.families.deepseek_v4.cuda.collectives import Collectives, PendingSum
from providerone.families.deepseek_v4.cuda.target import DRAFT_TAP_LAYERS, Step, Target

HIDDEN, PART = ds41_hc_quarter.HIDDEN, ds41_hc_quarter.PART


class Native:
    def __init__(self):
        self.calls, self.refuse = [], False

    def transition(self, residual, sums, norm, fn, scale, base, out, parts, dots, arrived, gate, engram, tap, probe, *constants):
        if self.refuse:
            raise ValueError("refused")
        self.calls.append((residual, sums, fn, scale, base, (parts, dots, arrived, gate), engram, tap, probe))

    def joined(self, part, box, out, gate):
        self.calls.append(("joined", part, box, out))


@pytest.fixture
def native(monkeypatch):
    native = Native()
    monkeypatch.setattr(ds41_hc_quarter, "extension", lambda: native)
    return native


class Sum:
    @contextmanager
    def call(self):
        yield b"sum"


def test_the_words_of_a_new_state_are_of_no_launch():
    """A word holds the number of its launch, and the first is launch 1: storage that was not zeroed could pass for its words."""
    state = ds41_hc_quarter.State("cpu")
    assert not state.gate.any() and not state.arrived.any() and not state.parts.any()
    assert (state.parts.shape, state.dots.shape) == ((24, 22, 32), (128, 22, 32))       # a row's logits, and its gates in the second half
    assert [x.dtype for x in (state.gate, state.parts, state.dots, state.arrived)] == [torch.int64, torch.int64, torch.float32, torch.int32]


def test_a_chain_is_of_one_residual_from_its_first_transition_to_its_last(native):
    state, norm = ds41_hc_quarter.State("cpu"), object()
    one, other = (ds41_hc_quarter.Residual(rows, state) for rows in (3, 5))
    assert one.columns.shape == (3, 4, PART) and one.columns.dtype == torch.float32
    first, second = [(object(), object(), object()) for _ in range(2)]
    assert one.transition(Sum(), norm, *first).shape == (3, HIDDEN)
    native.refuse = True
    with pytest.raises(ValueError, match="refused"):        # no launch: the chain stands where it stood
        one.transition(Sum(), norm, *second)
    native.refuse = False
    one.transition(Sum(), norm, *second, engram="rows")
    one.transition(Sum(), norm, probe="weights")
    assert all(call[0] is one.columns and call[1] == b"sum" for call in native.calls)
    # every launch solves the mixes whose logits the one before left: with that one's scale and base
    assert [call[2:5] for call in native.calls] == [(first[0], None, None), (second[0], *first[1:]), (None, *second[1:])]
    shared = state.parts, state.dots, state.arrived, state.gate     # of every launch, whatever its rows and form
    assert all(mine is given for call in native.calls for mine, given in zip(shared, call[5], strict=True))
    assert [call[6:] for call in native.calls] == [(None, None, None), ("rows", None, None), (None, None, "weights")]
    with pytest.raises(RuntimeError, match="after its last one"):
        one.transition(Sum(), norm, *first)
    other.transition(Sum(), norm, *first)
    late = ds41_hc_quarter.Residual(3, state)
    late.transition(Sum(), norm, *first)                    # a forward that raised leaves its residual open: a new one may begin
    with pytest.raises(RuntimeError, match="after another residual began"):
        other.transition(Sum(), norm, *first)               # its logits are gone, and no peer would send them
    assert len(native.calls) == 5


@pytest.mark.parametrize("closed", [False, True])
def test_the_communicator_lends_its_rows_mailbox_without_a_sum(monkeypatch, closed):
    log = []
    monkeypatch.setattr(torch._C, "_cuda_getCurrentRawStream", lambda index: 7, raising=False)
    small = SimpleNamespace(begin=lambda stream: log.append(("begin", stream)) or "capture", hier128_box=lambda: b"box",
                            finish=lambda *args: log.append(("finish", *args)))
    comm = comm_module.NCCL.__new__(comm_module.NCCL)
    vars(comm).update(closed=closed, _opened=True, small_gather=small, device=SimpleNamespace(index=0))
    comm._close_lock = threading.RLock()
    if closed:
        with pytest.raises(RuntimeError, match="lines128_call"), comm.lines128_call():
            pass
        return
    with comm.lines128_call() as box:
        assert box == b"box" and log == [("begin", 7)]
    assert log == [("begin", 7), ("finish", 7, "capture")]


@contextmanager
def lent():
    yield b"box"


def collectives(monkeypatch, units=True):
    monkeypatch.setattr(comm_module, "_SMALL_ALLREDUCE", True)
    small = SimpleNamespace(hier128_units=lambda rows, dims, f32=False: int(units and rows <= 80))
    c = Collectives(SimpleNamespace(small_gather=small, lines128_call=lent))
    c.share_residuals("cpu")
    return c


def test_which_rows_have_a_shared_residual(monkeypatch):
    c = collectives(monkeypatch)
    assert [c.residual(rows, HIDDEN) is not None for rows in (1, 64, 65, 80)] == [True, True, False, False]
    assert c.residual(8, 2 * HIDDEN) is None and collectives(monkeypatch, units=False).residual(8, HIDDEN) is None
    assert c.residual(1, HIDDEN).state is c.residual(2, HIDDEN).state           # one mailbox, one state
    c.residuals = None
    assert c.residual(8, HIDDEN) is None


class Shared:
    """Stands for ``Residual``: its transitions in ``log``, rows numbered as they are made."""

    def __init__(self, rows, state):
        self.columns, self.state, self.log, self.made = torch.empty(rows, 4, PART), state, [], 0

    def transition(self, y, norm, fn=None, scale=None, base=None, *, engram=None, tap=None, probe=None):
        assert isinstance(y, PendingSum)
        self.log.append((y.operands[0], norm, fn, scale, base, engram, tap, probe))
        self.made += 1
        if tap is not None:
            tap.fill_(self.made)
        return torch.full((len(self.columns), HIDDEN), float(self.made), dtype=torch.float16)


LAYERS, ENGRAM = 40, (1, 14)


def target(monkeypatch, c):
    made = []
    monkeypatch.setattr(ds41_hc_quarter, "Residual", lambda rows, state: made.append(Shared(rows, state)) or made[-1])
    t = object.__new__(Target)
    hc = lambda i: {f"{branch}_{part}": (branch, i, part) for branch in ("attn", "ffn") for part in ("fn", "scale", "base")}
    t.w = SimpleNamespace(norm="norm", rank=0, layers=[
        SimpleNamespace(index=i, engram_wkv=object() if i in ENGRAM else None, ratio=0, hc=hc(i), attn_norm=("attn", i),
                        ffn_norm=("ffn", i)) for i in range(LAYERS)])
    t.g, t.c, t.slots, t.device = SimpleNamespace(hidden=HIDDEN, hc=4), c, 99, torch.device("cpu")
    t.native_hc, t.rotor_cache, t.engram_trace, t.expert_usage = True, None, None, None
    t.meeting, t.window_rope, t.compressed_rope = None, "window", "compressed"
    t.engram_weights = {i: f"weight {i}" for i in ENGRAM}
    t.hash_state = type("Hashes", (), {"__call__": lambda *_, **__: "hashes", "commit_all": lambda *_: None, "max_tokens": 128,
                                       "history": torch.empty(100, 4, dtype=torch.int64)})()
    partial = lambda rows: torch.zeros(rows, HIDDEN)
    sums = []

    def branch(name, rows):
        sums.append((name, partial(rows)))
        return t._branch_sum(sums[-1][1])

    def embed_terms(ids, dtype=torch.float32):
        sums.append(("embedding", partial(len(ids)).to(dtype)))
        return sums[-1][1]

    t.embed_terms = embed_terms
    t.attention = lambda ly, x, step, table, shared: branch(("attention", ly.index, float(x[0, 0])), len(x))
    t.moe = lambda ly, x, step=None: branch(("experts", ly.index, float(x[0, 0])), len(x))
    t.engram_rows_of = lambda ly, hashes, shared: (ly.index, hashes)
    t.store_windows = lambda step, shared: sums.append(("windows", None))
    return t, made, sums


def step(rows, **options):
    return Step(ids=torch.arange(rows), positions=torch.arange(rows), valid=torch.ones(rows, dtype=torch.bool),
                token_req=torch.arange(rows, dtype=torch.int32), qsl=torch.arange(rows + 1, dtype=torch.int32),
                qsl_cpu=list(range(rows + 1)), num_reqs=rows, req_slot=torch.zeros(rows + 8, dtype=torch.int32),
                block_table=torch.zeros(rows, 1, dtype=torch.int32), prefill=[], decode_index=None, **options)


def test_a_captured_steps_residual_takes_every_sum_engram_layer_and_tap(monkeypatch, native):
    t, made, sums = target(monkeypatch, collectives(monkeypatch))
    rows = 6
    st = t.begin(step(rows, single_token_slots=True))
    (residual,), out = made, torch.zeros(rows, 3 * HIDDEN, dtype=torch.float16)
    with pytest.raises(ValueError, match="all its units at once"):
        t.layers(st, 4)
    with pytest.raises(ValueError, match="the DSpark taps of all its rows"):
        t.layers_with_draft_taps(st, t.units, torch.arange(rows - 1), out[1:])
    t.layers_with_draft_taps(st, t.units, torch.arange(rows), out)
    with pytest.raises(RuntimeError, match="no GPU has whole"):
        t.end(st, None)
    part = st["taps"][0]
    t.join_draft_taps(st)
    (_, joined, box, whole), = native.calls
    assert joined is part and whole is out and box == b"box" and st["taps"] is None
    assert st["joined"] is part                             # a launch beside the head may still read it
    t.join_draft_taps(st)                                   # nothing is left to join
    assert len(native.calls) == 1 and t.end(st, None) is None

    log = residual.log
    assert len(log) == 2 * LAYERS + 1 and sums[-1] == ("windows", None)
    assert [name for name, _ in sums[:-1]] == ["embedding", *(
        (kind, i, 2. * i + 1 + (kind == "experts")) for i in range(LAYERS) for kind in ("attention", "experts"))]
    assert all(call[0] is partial for call, (_, partial) in zip(log, sums))     # each transition adds the branch before it
    place = [(branch, i) for i in range(LAYERS) for branch in ("attn", "ffn")]
    assert [call[1] for call in log] == [*place, "norm"]
    assert [call[2:5] for call in log] == [*(tuple((*at, part) for part in ("fn", "scale", "base")) for at in place), (None,) * 3]
    assert {k: call[5] for k, call in enumerate(log) if call[5]} == {
        2 * i: ((i, "hashes"), f"weight {i}", st["valid"]) for i in ENGRAM}
    assert [k for k, call in enumerate(log) if call[6] is not None] == [2 * i for i in DRAFT_TAP_LAYERS]
    assert part[0, :, 0].tolist() == [2. * i + 1 for i in DRAFT_TAP_LAYERS] and not any(call[7] for call in log)


@pytest.mark.parametrize("form", ["shared", "whole", "prompt"])
@pytest.mark.parametrize("rows", [1, 3, 6, 7, 23, 24, 64])
def test_a_step_makes_every_engram_tables_rows_once_and_uses_them(monkeypatch, native, rows, form):
    """A whole forward with the target's own attention, Engram steps and gathers, whether the GPUs share the residual or not:
    every table is looked up once and projected once, on either stream, the layer that adds it gets that projection, and no
    part made ahead is left over. Results show neither a second projection nor an unused one: only the round gets longer."""
    from providerone.cuda.sm70 import ds41_hc, ds41_query
    from providerone.families.deepseek_v4.cuda import rotor_cache
    from providerone.families.deepseek_v4.cuda.kernels import engram as gates
    from providerone.families.deepseek_v4.cuda.kernels import mhc, mu_packed

    c = collectives(monkeypatch)
    if form != "shared":
        c.residuals = None
    t, made, _ = target(monkeypatch, c)
    side, where, events, added = SimpleNamespace(wait_stream=lambda other: None), ["main"], [], []

    @contextmanager
    def on(stream):
        where.append("side" if stream is side else "main")
        yield
        where.pop()

    def lookup(hashes, channel, out, comm=None, raw=None):
        events.append(("lookup", channel, where[-1]))
        return out.fill_(channel + 1)

    def projection(layer):
        return lambda x: events.append(("project", layer, where[-1])) or [x * layer]

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: where[-1])
    monkeypatch.setattr(torch.cuda, "stream", on)
    monkeypatch.setattr(ds41_query, "rope_rows", lambda *_: (None, None))
    monkeypatch.setattr(mu_packed, "insert_ring", lambda *_: None)
    monkeypatch.setattr(rotor_cache, "live_rows", lambda step, scratch: step.valid)
    monkeypatch.setattr(ds41_hc, "transition", lambda hidden, *_: (torch.zeros(rows, HIDDEN), "mixes"))
    monkeypatch.setattr(ds41_hc, "mixes", lambda mix: (None, None, None))
    monkeypatch.setattr(mhc, "expand_hc", lambda y, hidden, *_, inplace: hidden)
    monkeypatch.setattr(PendingSum, "now", lambda self: self.operands[0])
    monkeypatch.setattr(gates, "apply_engram_gate", lambda hidden, rows, *_, inplace: added.append(rows) or hidden)
    c.world.all_gather = lambda part, parts: events.append(("gather", float(part[0, 0]), where[-1])) or parts.copy_(part)
    for name in ("attention", "engram_rows_of"):
        delattr(t, name)                                    # the class's own
    t.g.engram_layers, t.shared_stream, t.engram = ENGRAM, side, SimpleNamespace(lookup=lookup)
    t.engram_rows = torch.empty(127, 6, dtype=torch.float16)
    t.engram_projections = {layer: projection(layer) for layer in ENGRAM}
    hashes = torch.zeros(rows, 2, 24, dtype=torch.int64)
    type(t.hash_state).__call__ = lambda *_, **__: hashes
    t.embed = lambda ids: torch.zeros(len(ids), HIDDEN, dtype=torch.float16)
    t.rotor_cache = SimpleNamespace(status=None, unrotate_rope_qdq=lambda output, *_: output)
    t.pool = SimpleNamespace(rings=[None] * LAYERS)
    t.decode_query = {i: lambda *_, **__: (torch.empty(rows, 8, 512), None) for i in range(LAYERS)}
    t._attend = lambda query, *_, **__: query
    t._linear = lambda x, weight: torch.zeros(rows, HIDDEN) if weight is None else weight(x)[0]
    t.moe = lambda ly, x, *_, **__: t._branch_sum(torch.zeros(rows, HIDDEN))
    for ly in t.w.layers:
        vars(ly).update(has_indexer=False, owns_kv=False, sink=None, wo_a=None, wo_b=None, engram_q=None, engram_k=None)
        if ly.index in ENGRAM:
            ly.engram_wkv = projection(ly.index)

    st = t.begin(step(rows, single_token_slots=form != "prompt"))
    t.layers(st, t.units)
    assert len(made) == (form == "shared") and t.end(st, None) is None
    if made:
        added = [call[5][0] for call in made[0].log if call[5]]
    assert sorted(event[:2] for event in events if event[0] != "gather") == [
        ("lookup", 0), ("lookup", 1), ("project", 1), ("project", 14)]
    assert [value for name, value, _ in events if name == "gather"] == [1, 28]      # (table + 1) * layer
    assert [float(rows.min()) for rows in added] == [float(rows.max()) for rows in added] == [1, 28]
    assert not st["shared"].get("engram", (None, {}))[1]
    ahead = form != "prompt" and (3 <= rows <= 6 or rows >= 24)
    assert all((stream == "side") == ahead for name, _, stream in events if name == "project")
    assert all(stream == "main" for name, _, stream in events if name == "gather")


@pytest.mark.parametrize("rows, options", [(65, {"single_token_slots": True}), (6, {}), (1, {})])
def test_wider_steps_and_prompt_rows_keep_whole_residuals(monkeypatch, rows, options):
    from providerone.cuda.sm70 import ds41_hc

    t, made, _ = target(monkeypatch, collectives(monkeypatch))
    t.hc_pre0, t.embed = torch.eye(1, 4), lambda ids: torch.zeros(len(ids), HIDDEN, dtype=torch.float16)
    monkeypatch.setattr(ds41_hc, "transition", lambda hidden, *_: ("rows", "mixes"))
    st = t.begin(step(rows, **options))
    assert not made and st["residual"] is None and st["hidden"].shape == (rows, 4, HIDDEN)
    assert st["mix"] == (("rows", "mixes") if rows <= 64 else None)


@pytest.mark.parametrize("shared", [True, False])
def test_the_drafters_last_transition_leaves_what_the_confidences_need(monkeypatch, shared):
    from providerone.cuda.sm70 import ds41_hc
    from providerone.families.deepseek_v4.cuda.dspark_fused import Forward

    c, log = collectives(monkeypatch), []
    monkeypatch.setattr(ds41_hc_quarter, "Residual", Shared)
    monkeypatch.setattr(ds41_hc, "transition", lambda hidden, y, mix, norm, gate, *operands: log.append((y, mix, norm, *operands))
                        or (torch.full((10, HIDDEN), float(len(log))), ("mix", len(log)) if operands else None))
    monkeypatch.setattr(ds41_hc, "mixes", lambda mix, iters: (("pre", mix, iters), None, None))
    forward = Forward.__new__(Forward)
    hc = {f"{branch}_{part}": (branch, part) for branch in ("attn", "ffn") for part in ("fn", "scale", "base")}
    forward.w = SimpleNamespace(stages=[SimpleNamespace(attn_norm=("attn", i), ffn_norm=("ffn", i), hc=hc) for i in range(dw.STAGES)],
                                norm="norm", confidence=torch.arange(HIDDEN + 256.)[None])
    forward.packed, forward.comm, forward.meeting = SimpleNamespace(stages=[None] * dw.STAGES), c, None
    forward._attention = forward._experts = lambda *args: c.pending(torch.zeros(10, HIDDEN))
    x = torch.zeros(10, HIDDEN, dtype=torch.float32 if shared else torch.float16)
    residual = c.residual(10, HIDDEN) if shared else None
    rows, needed = forward.draft_rows(x, None, None, residual)
    assert float(rows[0, 0]) == 7
    norms = [(branch, i) for i in range(dw.STAGES) for branch in ("attn", "ffn")] + ["norm"]
    if not shared:
        assert log[0][0] is x and [call[1] for call in log] == [None, *(("mix", k) for k in range(1, 7))]
        assert [call[2] for call in log] == norms
        assert needed["pre"] == ("pre", ("mix", 6), 1) and needed["residual"].shape == (10, 4, HIDDEN)
        return
    assert residual.log[0][0] is x and [call[1] for call in residual.log] == norms and not log
    weights, sums = residual.log[-1][-1]
    assert torch.equal(weights, torch.arange(HIDDEN + 0.)) and sums.shape == (10, ds41_hc_quarter.QUADS)
    assert list(needed) == ["sums"] and needed["sums"] is sums
