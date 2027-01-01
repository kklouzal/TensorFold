"""DeepSeek-V4.1 SM70 prompt layer groups on CPU: the half-layer pause points of ``Target.layers`` (a paused
forward runs the same operations on the same values as an unpaused one), the cost estimates the Decoder cuts
groups from (``schedule``) and its per-round cut."""

import inspect
from collections import deque
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from providerone.cuda.streams import Stream  # noqa: E402


def test_w576_experimental_math_flag_is_independent_of_packet_format():
    from providerone.families.deepseek_v4.cuda.engine import DS41Engine, F_AHEAD, F_COMPACT, F_DRAFT_ROWS, F_LAST, F_SCORE, F_W576_FP32
    from providerone.families.deepseek_v4.cuda.graphs import Shape

    engine = object.__new__(DS41Engine)
    engine.target = SimpleNamespace(device=torch.device("cpu"), rotor_cache=object(), expert_usage=object(),
                                    pool=SimpleNamespace(owned={0: [1]}))
    engine.expert_observer = None
    engine._experimental_w576_fp32 = True
    engine.geometry = SimpleNamespace(bos=7)
    engine.slots, engine.rank, engine.slot_pages = 2, 1, SimpleNamespace(width=2)
    shape = Shape(engine, 1, 131072)
    entries, ids, stored = [(0, 3, 1)], [42], []

    def replay(entries, ids, compact, *, full, ahead, expert_sample, retain_routed, sample=None, draft_rows=False):
        stored.append(draft_rows)
        shape.stage(entries, ids, 2, retain_routed=retain_routed)
        return (compact, ahead, shape.step.round_w576_routed.item(), shape.step.expert_sample.item(),
                shape.step.ids.item())

    engine.graphs = SimpleNamespace(sizes=[1], run=replay)
    assert engine._step(entries, ids, [0], 0) == (False, False, 1, 2, 42)
    assert engine._step(entries, ids, [0], F_COMPACT) == (True, False, 1, 2, 42)
    assert engine._step(entries, ids, [0], F_W576_FP32) == (False, False, 0, 2, 42)
    assert engine._step(entries, ids, [0], F_COMPACT | F_AHEAD | F_W576_FP32) == (True, True, 0, 2, 42)
    assert engine._step(entries, ids, [0], F_COMPACT) == (True, False, 1, 2, 42)
    with pytest.raises(ValueError, match="continuation frames"):
        engine._step(entries, ids, [0], F_SCORE | F_W576_FP32)
    with pytest.raises(ValueError, match="continuation frames"):
        engine._step(entries, ids, [0], F_LAST | F_W576_FP32)
    assert not any(stored)          # F_DRAFT_ROWS shares F_LAST's bit: a compact round takes it, with this arithmetic too
    assert engine._step(entries, ids, [0], F_COMPACT | F_DRAFT_ROWS | F_W576_FP32) == (True, False, 0, 2, 42) and stored[-1]

    engine._experimental_w576_fp32 = False
    stock = Shape(engine, 1, 131072)
    stock.stage(entries, ids, 2)
    assert stock.step.round_w576_routed is None and stock.host.shape == (4, 1)
    with pytest.raises(ValueError, match="continuation frames"):
        engine._step(entries, ids, [0], F_W576_FP32)


def test_one_row_scored_chunk_never_replays_a_decode_graph():
    """A scored chunk's logits_rows are its rows' next tokens: a one-row last chunk scored against token 0 matches
    the decode-graph row pattern [0] but must run eagerly (the graph returns no prompt scores)."""
    from providerone.families.deepseek_v4.cuda.engine import F_LAST, F_SCORE, DS41Engine

    class Eager(Exception):
        pass

    def begin(step, after):
        raise Eager

    engine = object.__new__(DS41Engine)
    engine.target = SimpleNamespace(device=torch.device("cpu"), pool=SimpleNamespace(owned={0: [1]}), begin=begin)
    engine.expert_observer = None
    engine._experimental_w576_fp32 = False
    engine.slots = 2
    engine.graphs = SimpleNamespace(sizes=[1], run=lambda *args, **options: pytest.fail("decode graph replayed"))
    with pytest.raises(Eager):
        engine._step([(0, 3, 1)], [42], [0], F_SCORE | F_LAST)
    with pytest.raises(Eager):
        engine._step([(0, 3, 1)], [42], [0], F_SCORE)


# ----------------------------------------------------------------------------------------------- schedule

def test_unit_costs_interpolate_inside_and_bound_outside_the_anchors():
    from providerone.cuda.geometry import UnitCosts
    c = UnitCosts(256, [10.0, 20.0])
    assert c.predict(512) == [20.0, 40.0]               # one anchor: proportional above it (an overestimate)
    assert c.predict(64) == [10.0, 20.0]                # and its own time below it (a unit never gets dearer)
    c.add(4096, [100.0, 40.0])
    got = c.predict(2048)                                # linear between (256, a) and (4096, b)
    assert got[0] == pytest.approx(10 + 90 * (2048 - 256) / 3840)
    assert got[1] == pytest.approx(20 + 20 * (2048 - 256) / 3840)
    assert c.predict(8192) == pytest.approx([200.0, 80.0])   # above the large anchor: its time per row
    c.add(1000, [1.0, 1.0])                              # neither anchor's size: no change
    assert c.small[0] == 256 and c.large[0] == 4096
    c.add(300, [1.0, 1.0])                               # at most twice the small anchor's rows: the small one
    assert c.small == (300, [1.0, 1.0])
    c.add(8192, [200.0, 80.0])
    assert c.large == (8192, [200.0, 80.0])
    c.add(5000, [1.0, 1.0])                              # at least half the large anchor's rows: the large one
    assert c.large[0] == 5000
    with pytest.raises(ValueError):
        c.add(512, [1.0])
    # a measured large chunk cheaper per unit than the warm-up never predicts below the warm-up
    d = UnitCosts(256, [50.0])
    d.add(1024, [40.0])
    assert d.predict(512) == [50.0] and d.predict(8192) == [320.0]


def test_small_chunks_never_set_the_cost_of_a_large_one():
    """Short chat turns (14..57 rows) cost the fixed launch time per unit, flat within noise; their two anchors' slope
    put a 4096-row chunk near their own cost, so it ran in one group (a 1.4 s stall) while streams decoded. The
    estimate beyond the largest measured chunk is now that chunk's time per row, and the warm-up stays an anchor."""
    from providerone.cuda.geometry import UnitCosts
    warm = [2.2] * 80                                    # 256 rows
    c = UnitCosts(256, warm)
    for rows, ms in ((18, 1.26), (14, 1.25), (35, 1.27), (31, 1.24), (44, 1.24), (57, 1.21)):
        c.add(rows, [ms + 0.02 * (u % 3) for u in range(80)])     # noise across units
    assert sum(c.predict(4096)) >= sum(warm) * 4096 / 256
    big = [17.0] * 80
    c.add(4096, big)
    c.add(40, [1.25] * 80)                               # a later short turn keeps the large anchor
    assert c.large == (4096, big) and c.predict(4096) == big


def test_round_costs_bounds_for_unmeasured_buckets():
    from providerone.families.deepseek_v4.cuda.schedule import DEFAULT_ROUND_MS, RoundCosts
    r = RoundCosts()
    assert r.estimate(8) == DEFAULT_ROUND_MS
    r.add(16, 66.0)
    assert r.estimate(16) == 66.0
    assert r.estimate(24) == pytest.approx(66.0 * 24 / 16)       # narrower bucket scaled: an upper bound
    assert r.estimate(8) == 66.0                                 # a wider bucket's time bounds a narrower one
    r.add(24, 81.0)
    assert r.estimate(24) == 81.0
    r.add(24, 91.0)
    assert r.estimate(24) == pytest.approx(0.8 * 81 + 0.2 * 91)
    assert r.estimate(20) == pytest.approx(min(r.estimate(24), 66.0 * 20 / 16))


# ----------------------------------------------------------------------------------------------- unit pauses

def _fake_target(monkeypatch, layers=5, engram=(2,)):
    from providerone.families.deepseek_v4.cuda import target as T
    from providerone.families.deepseek_v4.cuda.kernels import mhc, mhc_fused
    log = []

    def hc_mixes(hidden, fn, scale, base):
        log.append(("mixes", fn))
        s = torch.tanh(hidden.mean(-1))
        return (s * scale, s + base, s * 0.5)

    def collapse_hc(hidden, pre, norm):
        log.append(("collapse", norm))
        return torch.tanh((hidden * pre[..., None]).sum(1) * norm)

    def hc_transition(hidden, y, post, comb, pre, norm, fn=None, scale=None, base=None):
        log.append(("transition", norm, fn))
        hidden.copy_(torch.tanh(hidden + y[:, None] * post[..., None] + comb[..., None]))   # in place, as the kernel
        inputs = torch.tanh((hidden * pre[..., None]).sum(1) * norm)
        if fn is None:
            return inputs, None
        s = torch.tanh(hidden.mean(-1))
        return inputs, (s * scale, s + base, s * 0.25)

    def expand_hc(y, hidden, post, comb, inplace=True):
        log.append(("expand",))
        hidden.copy_(torch.tanh(hidden + y[:, None] * post[..., None] - comb[..., None]))
        return hidden

    monkeypatch.setattr(mhc, "hc_mixes", hc_mixes)
    monkeypatch.setattr(mhc, "collapse_hc", collapse_hc)
    monkeypatch.setattr(mhc, "expand_hc", expand_hc)
    monkeypatch.setattr(mhc_fused, "hc_transition", hc_transition)
    t = object.__new__(T.Target)
    hc = lambda i: {k: float(i + j) / 7 for j, k in enumerate(
        ("attn_fn", "attn_scale", "attn_base", "ffn_fn", "ffn_scale", "ffn_base"))}
    t.w = SimpleNamespace(norm=0.75, layers=[
        SimpleNamespace(index=i, engram_wkv=object() if i in engram else None, ratio=i % 2, hc=hc(i),
                        attn_norm=1 + i / 10, ffn_norm=1 - i / 20) for i in range(layers)])
    t.compressed_rope, t.window_rope, t.native_hc = "compressed", "window", False
    t.attention = lambda ly, x, step, table, shared, shard: (log.append(("attention", ly.index, table)), x * (1 + ly.index / 9) + 1)[1]
    t.moe = lambda ly, x, image, shard, rows: (log.append(("moe", ly.index)), x * 0.5 - ly.index / 3)[1]
    t.engram_layer = lambda ly, hidden, hashes, valid, shared, shard: (log.append(("engram", ly.index)), hidden * 1.01 + 0.5)[1]
    return t, log


def _run(t, stops):
    g = torch.Generator().manual_seed(3)
    hidden = torch.randn(6, 4, 8, generator=g, dtype=torch.float64)
    pre = torch.zeros(6, 4, dtype=torch.float64)
    pre[:, 0] = 1
    st = {"step": None, "hashes": None, "hidden": hidden, "pre": (pre,), "shared": {"topk": None}, "mix": None,
          "half": None, "next": 0, "result": None, "residual": None,
          "valid": None, "image": None, "shard": None, "after": None, "rows": [6] * len(t.w.layers)}
    for stop in stops:
        t.layers(st, stop)
    assert st["next"] == t.units
    return st["result"], st["hidden"]


@pytest.mark.parametrize("stops", [[1], [2, 3], [1, 2, 3, 4, 5, 6, 7, 8, 9], [3, 4, 7], [5, 6, 9]])
def test_paused_forward_runs_the_same_operations_on_the_same_values(monkeypatch, stops):
    t, log = _fake_target(monkeypatch)
    assert t.units == 10
    want, want_hidden = _run(t, [t.units])
    assert torch.isfinite(want).all()
    want_log = list(log)
    log.clear()
    got, got_hidden = _run(t, [s for s in stops if s < t.units] + [t.units])
    assert log == want_log
    assert torch.equal(got, want) and torch.equal(got_hidden, want_hidden)


def test_marks_time_each_unit(monkeypatch):
    t, _ = _fake_target(monkeypatch, layers=2, engram=())

    class Event:
        def __init__(self, **_):
            pass

        def record(self):
            pass

    monkeypatch.setattr(torch.cuda, "Event", Event)
    st = {"step": None, "hashes": None, "hidden": torch.ones(2, 4, 8), "pre": torch.ones(2, 4), "shared": {},
          "mix": None, "half": None, "next": 0, "result": None, "residual": None,
          "valid": None, "image": None, "shard": None, "after": None, "rows": [2] * 2}
    marks = []
    t.layers(st, 1, marks)
    t.layers(st, 4, marks)
    assert [(first, len(events)) for first, events in marks] == [(0, 2), (1, 4)]


# ----------------------------------------------------------------------------------------------- the cut

class _Event:
    def __init__(self, at, done=True):
        self.at, self.done = at, done

    def query(self):
        return self.done

    def elapsed_time(self, other):
        return other.at - self.at


def _decoder(units=8, streams=1):
    from providerone.families.deepseek_v4.cuda.engine import Decoder
    from providerone.families.deepseek_v4.cuda.schedule import ChunkCosts, PromptTurns, RoundCosts
    d = object.__new__(Decoder)
    d.e = SimpleNamespace(units=units, graphs=SimpleNamespace(sizes=(1, 2, 4, 8, 16, 24, 32)),
                          free_device_bytes=lambda: 1 << 30)
    d.device_free_min = None
    d.decode_math = 0                           # Stock Decoder.__init__ mode.
    d.GAP_MS = 175.0
    d.streams = {i: _prompt() for i in range(streams)}
    d.costs = ChunkCosts(100, [25.0] * units)          # 100 rows: 25 ms per unit
    d.rounds = RoundCosts()
    d.rounds.add(1, 75.0)                              # target 100 ms: four units per group
    d.turns = PromptTurns()
    return d


def _prompt(background=False):
    return SimpleNamespace(background=background, done=False, waiting=False)


def test_a_cut_without_decoding_streams_leaves_room_for_the_next_prompt():
    d = _decoder(streams=0)
    assert d._stop(_prompt(), [100] * 8, 0, []) == 3         # 25 ms units, at most GROUP_MS (80) a group
    assert d._stop(_prompt(), [100] * 8, 6, []) == 8


def test_a_background_prompts_cut_beside_a_foreground_stream_is_short():
    d = _decoder()
    assert d._stop(_prompt(background=True), [100] * 8, 0, []) == 1             # at most BACKGROUND_GROUP_MS (40)
    d.streams = {0: _prompt(background=True)}                             # beside background streams: the gap
    assert d._stop(_prompt(background=True), [100] * 8, 0, []) == 4


def test_cut_follows_the_gap_and_this_chunks_measured_progress():
    d, s, marks = _decoder(), _prompt(), []
    assert d._stop(s, [100] * 8, 0, marks) == 4              # 8 x 25 ms in groups of at most 100 ms
    # the first group took twice its prediction (a later chunk of a long prompt): the rest is cut finer
    marks.append((0, [_Event(0.0)] + [_Event(50.0 * k) for k in range(1, 5)]))
    assert d._stop(s, [100] * 8, 4, marks) == 6
    # an unfinished group is not read (never waits)
    marks[0] = (0, [_Event(0.0)] + [_Event(50.0 * k, done=k < 4) for k in range(1, 5)])
    assert d._stop(s, [100] * 8, 4, marks) == 8
    # a wider decode batch (bucket 24, never measured: bounded by bucket 1 x 24) leaves the floor, a quarter gap
    d.streams = {i: _prompt() for i in range(20)}
    assert d._stop(s, [100] * 8, 0, []) == 1                 # 25 ms units under a 43.75 ms target


def test_bucket():
    d = _decoder()
    assert [d._bucket(n) for n in (1, 3, 9, 17, 32)] == [1, 4, 16, 24, 32]
    d.e.graphs = None
    assert d._bucket(9) == 9


@pytest.mark.parametrize("tokens", [57, 64, 576, 577, 1024, 1031, 4100, 8192])
def test_shards_cover_every_row_once_and_none_is_empty(tokens):
    from providerone.families.deepseek_v4.cuda.target import Shard
    shards = [Shard.of(tokens, r, 8) for r in range(8)]
    assert all(s.rows >= 1 and s.size == shards[0].size for s in shards)
    covered = [i for s in shards for i in range(s.first, s.first + s.rows)]
    assert covered == list(range(tokens))
    send = shards[0].send(2, "cpu")
    assert send.shape == (8 * shards[0].size, 2) and send.dtype == torch.float16 and not send[tokens:].any()


def test_a_prompts_raw_engram_rows_lie_beside_its_decoded_ones():
    """The raw rows that the ranks exchange take the restore chunk at the scratch's head, the decoded rows what is behind it."""
    from providerone.cuda.sm70.ds41_dense import RESTORE_BYTES
    from providerone.families.deepseek_v4.cuda.engine import MAX_TOKENS
    from providerone.families.deepseek_v4.cuda.engram import HEADS, ROW_BYTES, ROW_VALUES, shared_bytes
    from providerone.families.deepseek_v4.cuda.target import scratch_bytes
    assert shared_bytes(MAX_TOKENS, 8) == MAX_TOKENS * HEADS * ROW_BYTES <= RESTORE_BYTES
    assert scratch_bytes(MAX_TOKENS) == RESTORE_BYTES + MAX_TOKENS * HEADS * ROW_VALUES * 2 == 136 << 20
    assert shared_bytes(9, 8) == 16 * HEADS * ROW_BYTES         # equal parts of whole tokens


@pytest.mark.parametrize("prompt", [False, True])
def test_engram_layer_with_a_shard_looks_up_every_row_and_gates_its_own(monkeypatch, prompt):
    """K15: the column-sharded Engram projection needs every row on every rank; the gate takes the shard's rows."""
    from providerone.families.deepseek_v4.cuda import target as T
    from providerone.families.deepseek_v4.cuda.kernels import engram as kengram
    tokens, h = 64, 4
    shard = T.Shard.of(tokens, 3, 8)
    seen = {}

    class Engram:
        def lookup(self, hashes, channel, out, comm, raw):
            assert out.shape[0] == hashes.shape[0] == tokens and out.is_contiguous()
            assert comm is t.c.world                        # shared from ENGRAM_SHARE_MIN rows on
            assert raw is (t.scratch if prompt else None)   # more rows than the small buffer's: a prompt's
            out.copy_(hashes[:, 0, :1].to(out.dtype).expand_as(out))      # row r carries r
            return out

    def gate(hidden, projected, q, k, valid, inplace=False):
        seen.update(hidden=hidden.shape, projected=projected.clone(), valid=valid.clone())
        return hidden

    monkeypatch.setattr(kengram, "apply_engram_gate", gate)
    t = object.__new__(T.Target)
    t.g = SimpleNamespace(engram_layers=(1,))
    t.engram = Engram()
    t.engram_rows = torch.empty(tokens - prompt, 6, dtype=torch.float16)
    t.engram_prompt_rows = torch.empty(tokens, 6, dtype=torch.float16)
    t.scratch = object()
    t.c = SimpleNamespace(gather_rank_major=lambda x: x[None], world=object())
    t._linear = lambda x, w: x
    hashes = torch.arange(tokens)[:, None, None].expand(tokens, 2, 24).contiguous()
    step = SimpleNamespace(valid=torch.arange(tokens) % 5 != 0)
    hidden = torch.zeros(shard.rows, 4, h)
    ly = SimpleNamespace(index=1, engram_wkv=None, engram_q=None, engram_k=None)
    t.engram_layer(ly, hidden, hashes, step.valid, {}, shard)
    rows = torch.arange(shard.first, shard.first + shard.rows)
    assert seen["hidden"] == (shard.rows, 4, h)
    assert torch.equal(seen["projected"][:, 0], rows.half())
    assert torch.equal(seen["valid"], step.valid[rows])


@pytest.mark.parametrize("rows", [3, 6, 24, 64])
def test_engram_rows_ahead_are_the_layers_own_and_ordered_before_every_use(monkeypatch, rows):
    """A whole forward's Engram work: every read of a buffer comes after its write by stream order, forks and joins; no
    exchange leaves the forward's stream; the gates take the values of the path without shared_stream."""
    from providerone.families.deepseek_v4.cuda import target as T
    from providerone.families.deepseek_v4.cuda.kernels import engram as kengram

    class Stream:           # ``seen``: the launches that are done before the stream's next one
        def __init__(self):
            self.seen = set()

        def wait_stream(self, other):
            self.seen |= other.seen

    main, side = Stream(), Stream()
    where, launches, written, gated = [main], [], {}, []

    class On:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            where.append(self.stream)

        def __exit__(self, *exc):
            where.pop()

    def launch(name, *reads, writes=None):
        """One launch: it needs the last write of what it reads, and every earlier use of what it writes."""
        stream = where[-1]
        for tensor in reads:
            assert written[tensor][0] in stream.seen, name
        if writes is not None:
            assert set(written.get(writes, ())) <= stream.seen, name
            written[writes] = [len(launches)]
        for tensor in reads:
            written[tensor].append(len(launches))
        stream.seen.add(len(launches))
        launches.append((name, "side" if stream is side else "main"))

    class Engram:
        def lookup(self, hashes, channel, out, comm=None, raw=None):
            launch(f"shared{channel}" if comm is not None else f"lookup{channel}", "hashes", writes="rows")
            return out.copy_(hashes[:, channel, :1].to(out.dtype).expand_as(out))

    def project(layer, out):
        def run(x):
            launch(f"project{layer}", "rows", writes=out)
            return [x * layer]
        return run

    def gather(part):
        launch("gather", part_name[0])
        return part[None]

    def gate(hidden, projected, q, k, valid, inplace=False):
        gated.append(projected.clone())
        return hidden

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: where[-1])
    monkeypatch.setattr(torch.cuda, "stream", On)
    monkeypatch.setattr(kengram, "apply_engram_gate", gate)
    t = object.__new__(T.Target)
    t.g, t.engram, t.shared_stream = SimpleNamespace(engram_layers=(1, 14)), Engram(), side
    t.c = SimpleNamespace(gather_rank_major=gather, world=object())
    t.engram_rows = torch.empty(127, 6, dtype=torch.float16)
    t.engram_projections = {1: project(1, "part1"), 14: project(14, "part14")}
    t._linear = lambda x, group: group(x)[0]
    hashes, hidden = torch.arange(rows * 48).view(rows, 2, 24), torch.zeros(rows, 4, 4)

    def forward(ahead):
        shared = {"engram": (hashes, {})} if ahead else {}
        launch("hash", writes="hashes")
        for i in range(16):
            if i in (1, 14):
                part_name[:] = [f"part{i}"]
                ly = SimpleNamespace(index=i, engram_wkv=t.engram_projections[i], engram_q=None, engram_k=None)
                t.engram_layer(ly, hidden, hashes, None, shared)
            if ahead:
                t._engram_ahead(i, *shared["engram"])
            launch(f"attention{i}")
            side.wait_stream(main)      # moe's fork and join
            main.wait_stream(side)
        assert not ahead or not shared["engram"][1]

    part_name = []
    forward(False)
    want, launched = list(gated), [n for n, _ in launches]
    assert all(where == "main" for _, where in launches)
    gated.clear()
    launches_before = len(launches)
    forward(True)
    assert len(want) == len(gated) == 2 and all(map(torch.equal, gated, want))
    ran = launches[launches_before:]
    assert all((where == "side") == name.startswith(("lookup", "project")) for name, where in ran)
    order = [n for n, _ in ran]
    beside = lambda name: next(n for n in order[order.index(name):] if n.startswith("attention"))
    alone = rows <= T.ENGRAM_AHEAD_ROWS[0]
    for channel, (layer, (reads, projects)) in enumerate(zip((1, 14), T.ENGRAM_AHEAD, strict=True)):
        assert reads <= projects < layer
        assert beside(f"project{layer}") == f"attention{projects}"
        assert beside(f"lookup{channel}" if alone else f"shared{channel}") == f"attention{reads if alone else projects}"
    assert sorted(n.replace("shared", "lookup") for n in order) == sorted(n.replace("shared", "lookup") for n in launched)


@pytest.mark.parametrize("tokens, frame, ahead", [
    (2, "ordinary", False), (3, "ordinary", True), (64, "ordinary", True), (65, "ordinary", False),
    (2, "verify", False), (3, "verify", True), (6, "verify", True), (7, "verify", False), (23, "verify", False),
    (24, "verify", True), (32, "verify", True), (32, "prompt", False), (32, "w576", False)])
def test_engram_rows_are_ahead_only_in_the_graphs_frames_that_fork_every_moe(monkeypatch, tokens, frame, ahead):
    from providerone.families.deepseek_v4.cuda import target as T
    from providerone.families.deepseek_v4.cuda.kernels import band

    monkeypatch.setattr(band, "spec_valid", lambda valid, *_: valid)
    t = object.__new__(T.Target)
    t.g, t.w, t.slots, t.device = SimpleNamespace(hidden=2, hc=4), SimpleNamespace(rank=0, layers=[None]), 5, "cpu"
    t.native_hc, t.rotor_cache, t.engram_trace, t.hc_pre0 = False, None, None, torch.eye(1, 4)
    hashes = object()

    class Hashes:
        def __call__(self, *_, **__):
            return hashes

        def commit_all(self, *_):
            pass

    t.hash_state = Hashes()
    t.embed = lambda ids: torch.zeros(len(ids), 2, dtype=torch.float16)
    spec = SimpleNamespace(validate_step=lambda *_: None, snapshot_hash=lambda *_: None) if frame == "verify" else None
    rows = torch.arange(tokens)
    step = T.Step(ids=rows, positions=rows, valid=rows >= 0, token_req=rows.int(), qsl=rows.int(), qsl_cpu=[],
                  num_reqs=tokens, req_slot=rows.int(), block_table=rows, decode_index=None, spec=spec,
                  prefill=[(0, 0, tokens, tokens - 1)] if frame == "prompt" else [],
                  single_token_slots=frame in ("ordinary", "w576"),
                  round_w576_routed=torch.zeros(1) if frame == "w576" else None)
    shared = t.begin(step)["shared"]
    assert ("engram" in shared) == ahead
    if ahead:
        assert shared["engram"] == (hashes, {})


# ----------------------------------------------------------------------------------------------- the round timeline

class _Timeline:
    """One GPU stream and the rank-0 host on a modelled clock (ms): work queues behind the stream's last work;
    an event completes when the work queued before it did; a host wait advances the host to it."""

    def __init__(self):
        self.now = self.gpu = 0.0

    def run(self, ms, host=0.2):
        self.now += host
        self.gpu = max(self.gpu, self.now) + ms
        return self.gpu


def _timeline_decoder(monkeypatch, unit_ms, round_ms=20.0, units=8, warm_rows=256, kind="Decoder"):
    """The real Decoder (engine.``kind``) over a fake engine: decode rounds of ``round_ms``, prompt units of ``unit_ms(rows)``."""
    from providerone.cuda import tp_rows
    from providerone.families.deepseek_v4.cuda import engine as E
    from providerone.families.deepseek_v4.cuda.schedule import GROUPS_AHEAD, ChunkCosts, PromptTurns, RoundCosts
    from providerone.families.deepseek_v4.cuda.target import unit_rows
    clock = _Timeline()

    class Event:
        def __init__(self, **_):
            self.t = None

        def record(self):
            self.t = max(clock.gpu, clock.now)

        def query(self):
            return clock.now >= self.t

        def synchronize(self):
            clock.now = max(clock.now, self.t)

        def elapsed_time(self, other):
            return other.t - self.t

    class Logits:                                   # a chunk's last-row logits: reading them waits for the chunk
        def __init__(self):
            self.t = clock.gpu

        def __getitem__(self, _):
            return self

    class Engine:
        def __init__(self):
            self.units, self.graphs, self.layer_marks, self.image_features = units, SimpleNamespace(sizes=(1, 2, 4)), None, None
            self.spent = {}                         # slot -> ms of its prompt work
            self.chunks, self.ran = {}, []          # slot -> [rows of each unit, next unit] of a paused chunk; every group
            self.device = []                        # in launch order: "batch", or a group's slot

        def free_device_bytes(self):
            return 1 << 30

        def _units(self, slot, stop):
            rows, at = self.chunks[slot]
            self.ran.append((slot, at, stop))
            self.device.append(slot)
            events = None
            if self.layer_marks is not None:
                events = [Event()]
                events[0].record()
                self.layer_marks.append((at, events))
            for count in rows[at:stop]:
                ms = unit_ms(count) if count else 0.0
                clock.run(ms)
                self.spent[slot] = self.spent.get(slot, 0.0) + ms
                if events is not None:
                    events.append(Event())
                    events[-1].record()
            self.chunks[slot][1] = stop
            if stop < self.units:
                return None
            del self.chunks[slot]
            return Logits()

        def step(self, entries, ids, logits_rows, flags=0, *, sample=None, after=None, tap_from=None):
            if flags & E.F_COMPACT:
                self.device.append("batch")
                clock.run(round_ms)
                return ("packet", None, None)
            stop = flags & 0xFFFF
            (slot, _, rows), = entries
            assert slot not in self.chunks
            self.chunks[slot] = [unit_rows(rows, after, self.units), 0]
            return self._units(slot, stop if 0 < stop < self.units else self.units)

        def announce(self, op, stop, slot, *_):
            assert op == E.OP_LAYERS
            if stop < 0:
                del self.chunks[slot]
                return None
            return self._units(slot, stop)

    monkeypatch.setattr(E, "time", SimpleNamespace(perf_counter=lambda: clock.now / 1e3))
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(tp_rows, "greedy_tokens", lambda packet, n: [(7, None)] * n)
    d = object.__new__(getattr(E, kind))
    d.device_free_min = None
    d.e = Engine()
    d.decode_math = 0                           # Stock Decoder.__init__ mode.
    d.GAP_MS, d.streams, d.filling, d._broken, d.eos = 175.0, {}, [], None, ()
    d.inflight = d.ahead = d.finishing = None
    d.paused, d.groups = {}, deque(maxlen=GROUPS_AHEAD)
    d.turns = PromptTurns(clock=lambda: clock.now / 1e3)
    d.timed = []
    d.costs = ChunkCosts(warm_rows, [unit_ms(warm_rows)] * units)
    d.rounds = RoundCosts()
    d.events = [(Event(), Event()) for _ in range(2)]
    d.flip = 0
    d.keep_before = lambda s, start: None

    def choose(s, row, position, emitted=0):          # sampling the first token reads the chunk's logits
        clock.now = max(clock.now, row.t)
        return 7
    d._choose = choose
    return d, clock


class _Stream:
    def __init__(self, sid, rows, count, clock):
        self.sid, self.slot, self.prompt, self.count, self.bounds, self.clock = sid, sid, [1] * rows, count, [], clock
        self.whole, self.cached = (), 0
        self.pos, self.head, self.vision, self.background, self.probabilities = 0, None, None, False, None
        self.prefill_s, self.keep_end, self.on_fill, self.forced = 0.0, False, None, None
        self.constraint = self.history = self.sampling = None
        self.done, self.stop_eos, self.out, self.times = False, False, [], []
        self.cancel, self.draft_seed, self.waiting = None, True, False
        self.st, self.claim = SimpleNamespace(capacity=rows + count), rows + count      # its whole claim (``reply_pages``)
        self.fill_started = self.started = self.ready = self.first_taken = 0.0    # Stream's prefill timeline
        self.prefill_device_s = self.prefill_marks = self.prefill_gpu = None

    prefill_chunk = Stream.prefill_chunk           # the real stream's GPU prompt-time accounting
    settle_prefill = Stream._settle_prefill

    def take(self, new, eos=()):
        self.first_taken = self.first_taken or self.clock.now / 1e3
        self.out += new
        self.times += [self.clock.now] * len(new)
        self.done = len(self.out) >= self.count

    def counted(self, rows):
        pass


def _drafting_decoder(monkeypatch, unit_ms, verify_ms=30.0, **options):
    """``_timeline_decoder`` with drafts: verify vectors of ``verify_ms`` that keep three tokens a stream, run ahead beside no
    prompt, and are read before any later group is launched."""
    from providerone.families.deepseek_v4.cuda.schedule import RoundCosts
    d, clock = _timeline_decoder(monkeypatch, unit_ms, kind="LoadAdaptiveDraftDecoder", **options)
    d.draft_bypass_width, d.draft_fill_bypass_width, d.draft_bypass_rounds = 13, 6, 0
    d.verifies, d._draft_round_ms = RoundCosts(), None
    d.e._draft_verify, d.e.prompt_rows, d.e.settle_draft = SimpleNamespace(bucket=12), 8192, lambda: None
    unread, units = [], d.e._units

    def group(slot, stop):
        assert not unread, "a prompt group was queued behind a verify whose result was not read"
        return units(slot, stop)

    def launch(live, entries=None):
        d.e.device.append("batch")
        unread.append(SimpleNamespace(live=live, depth=5, end=clock.run(verify_ms)))       # the drafter's own drafts alone
        return unread[-1]

    def collect(vector):
        assert unread.pop(0) is vector
        clock.now = max(clock.now, vector.end)
        lanes = [s for s in vector.live if not s.done]
        for s in lanes:
            s.take([7] * min(3, s.count - len(s.out)))
        return [s for s in lanes if s.done]

    d.e._units, d._launch_vector, d._collect_vector = group, launch, collect
    d._launch_vector_ahead = lambda vector: launch(vector.live)
    d._can_run_ahead_vector = lambda vector: (d.finishing is None and d.inflight is None and (not d.filling or d._held())
                                              and list(vector.live) == [s for s in d.streams.values() if not s.done])
    d._mask = d._restart_windows = lambda _: None
    d._draft_entry, d._draft_rows = lambda s: (s.slot, 0, 0), lambda live: 0
    return d, clock


def _serve(d, streams):
    d.filling += streams
    while d.live():
        for s in d.round():
            d.streams.pop(s.sid, None)


def test_a_cancelled_one_row_prompt_does_not_supply_run_ahead_tokens(monkeypatch):
    from providerone.families.deepseek_v4.cuda import engine as E

    d, clock = _timeline_decoder(monkeypatch, lambda rows: 1.0)
    step = d.e.step
    last_graph_slot = None

    def replay(entries, ids, logits_rows, flags=0, *, sample=None, after=None):
        nonlocal last_graph_slot
        if len(entries) == 1 and entries[0][2] == 1 and logits_rows == [0]:
            slot = entries[0][0]
            if flags & E.F_AHEAD:
                assert last_graph_slot == slot, "run-ahead took a token from another stream's replay"
            last_graph_slot = slot
        return step(entries, ids, logits_rows, flags)

    d.e.step = replay
    decoding = _Stream(0, 64, 10, clock)
    d.filling.append(decoding)
    while not decoding.out:
        d.round()

    cancelled = _Stream(1, 1, 2, clock)
    d.filling.append(cancelled)
    d.grouped = True                            # behind another prompt's group: its own ends the round
    d.round()
    assert d.inflight is not None and last_graph_slot == cancelled.slot
    assert d.cancel([cancelled]) == [cancelled]

    _serve(d, [])
    assert decoding.out == [7] * decoding.count and cancelled.out == []


def test_a_chunk_behind_one_that_left_rows_out_says_so(monkeypatch):
    from providerone.families.deepseek_v4.cuda import engine as E

    d, clock = _timeline_decoder(monkeypatch, lambda rows: 1.0)
    step, seen = d.e.step, []

    def chunk(entries, ids, logits_rows, flags=0, *, sample=None, after=None):
        if not flags & E.F_COMPACT:
            seen.append((entries[0][1], after, bool(flags & E.F_GAP)))
        return step(entries, ids, logits_rows, flags, after=after)

    d.e.step = chunk
    s = _Stream(0, 2300, 1, clock)
    s.pos = s.cached = 300                                    # resumed: whole rings
    s.bounds, s.whole = [800, 1300, 1700], (1300,)            # the state serves at 1,300 and at the end
    _serve(d, [s])
    assert seen == [(300, 500, False), (800, 0, True), (1300, 600, False), (1700, 0, True)]


def test_a_prompt_reports_its_whole_gpu_time_and_wall_span_when_its_first_token_is_taken(monkeypatch):
    """prefill_device_s sums the stream's own chunk events and ``ready`` ends their GPU span (not the host's early
    read of the last chunk's still running result). Both settle from completed events when the stream reports, even
    when the decoder's own cost read has not taken the last chunk yet: that read keeps its production timing."""
    d, clock = _timeline_decoder(monkeypatch, lambda rows: 10.0)
    s = _Stream(0, 64, 1, clock)
    d.filling.append(s)
    while not s.out:
        d.round()
    assert len(d.timed) == 1 and s.prefill_device_s is None          # unread by the cost model: no early read
    s.settle_prefill()
    assert s.prefill_device_s == pytest.approx(0.08, abs=0.001)       # 8 units of 10 ms, one chunk
    assert s.ready - s.fill_started == pytest.approx(0.08, abs=0.005)  # ready when its GPU span ended
    d._absorb()                                                       # the cost model's read, later as ever
    assert d.timed == [] and s.prefill_device_s == pytest.approx(0.08, abs=0.001)   # counted once


def _cost_trace(monkeypatch):
    """Every cost-model update (unit costs, round costs) and group cut, with the modelled host time it happened
    at, while one stream decodes and eight prompts of mixed sizes fill."""
    d, clock = _timeline_decoder(monkeypatch, lambda rows: 40.0 * rows / 4096)
    trace = []
    add_cost, add_round, stop = d.costs.add, d.rounds.add, d._stop

    def cost(rows, ms):
        trace.append(("unit", round(clock.now, 3), rows, tuple(round(m, 3) for m in ms)))
        return add_cost(rows, ms)

    def rounds(bucket, ms):
        trace.append(("round", round(clock.now, 3), bucket, round(ms, 3)))
        return add_round(bucket, ms)

    def cut(s, rows, at, marks):
        unit = stop(s, rows, at, marks)
        trace.append(("stop", round(clock.now, 3), rows, at, unit))
        return unit

    d.costs.add, d.rounds.add, d._stop = cost, rounds, cut
    decoding = _Stream(0, 64, 60, clock)
    d.filling.append(decoding)
    while not decoding.out:
        d.round()
    _serve(d, [_Stream(1 + i, 1024 * (1 + i % 3) + 64 * i, 2 + i % 2, clock) for i in range(8)])
    return trace


def test_stream_prefill_accounting_leaves_the_cost_model_timing_as_in_production(monkeypatch):
    """The per-stream prefill timings must not move the scheduler's cost-model reads: reading a stream's chunk
    events at its first token fed UnitCosts a round earlier, changed group cuts and lost draft acceptance on GPU.
    The trace is the same without that accounting."""
    trace = _cost_trace(monkeypatch)
    kinds = [entry[0] for entry in trace]
    assert kinds.count("unit") >= 6 and kinds.count("round") >= 50 and kinds.count("stop") >= 14
    monkeypatch.setattr(_Stream, "prefill_chunk", lambda self, marks: None)
    monkeypatch.setattr(_Stream, "settle_prefill", lambda self: None)
    assert _cost_trace(monkeypatch) == trace


def test_a_chunks_last_group_does_not_hold_back_a_decoded_token(monkeypatch):
    """A decoding stream waits about one group plus a round between tokens, also where a prompt chunk ends: the
    chunk's result is read after the round's decided tokens are delivered, not before (which held the token decided
    behind the previous group until the last group finished as well: two groups and a round)."""
    unit = 40.0
    d, clock = _timeline_decoder(monkeypatch, lambda rows: unit * rows / 4096)
    decoding = _Stream(0, 64, 40, clock)
    _serve(d, [decoding])                       # learns the unit cost of a 64-row chunk, decodes to the end
    decoding = _Stream(1, 64, 60, clock)
    d.filling.append(decoding)
    while not decoding.out:
        d.round()
    filling = [_Stream(2 + i, 4096, 2, clock) for i in range(3)]
    _serve(d, filling)
    assert all(s.done for s in filling)
    gaps = [b - a for a, b in zip(decoding.times, decoding.times[1:])]
    # groups of at most 175 - 20 ms: 3 units (120 ms); one group, one round and host work per gap
    assert max(gaps) <= 3 * unit + 20.0 + 10.0, gaps


def test_a_chunk_measurement_unread_when_the_next_chunk_starts_is_kept(monkeypatch):
    """A chunk whose last groups the host did not wait for is still running when the next one starts; its per-unit
    costs are read once its events complete instead of being replaced by the next chunk's."""
    d, clock = _timeline_decoder(monkeypatch, lambda rows: 10.0)
    read = []
    add = d.costs.add
    d.costs.add = lambda rows, ms: (read.append((rows, ms)), add(rows, ms))
    for rows in (4096, 8192):
        timing = ([rows] * d.e.units, [])
        d.e.layer_marks = timing[1]
        d.e.chunks[0] = [[rows] * d.e.units, 0]
        d.e._units(0, d.e.units)
        d._timed(timing)
        d._absorb()                              # still running: nothing read yet, nothing dropped
        assert read == []
    clock.now = clock.gpu
    d._absorb()
    assert d.timed == [] and [rows for rows, _ in read] == [[4096] * 8, [8192] * 8]     # both read, oldest first
    assert all(ms == pytest.approx([10.0] * 8, abs=0.5) for _, ms in read)


def test_the_warm_up_cost_sample_is_not_the_first_prompt_forward(monkeypatch):
    """The first prompt forward of the process carries first-use host stalls on its first units (kernel loads and
    compiles, library handles, allocator growth). Timed as the Decoder's first cost sample (the small anchor that
    4096-row chunks were planned from in a session without short prompts), it cut unit 0 and unit 1 alone and then,
    the chunk's progress scaled by their inflated predictions, ran every other unit in one group: 1.0-1.4 s decode
    gaps at C24 4K (fin-h2, i5-h2). The sample is timed on a second identical chunk."""
    from providerone.cuda.sm70 import (ds41_gate, ds41_hc, ds41_hc_prompt, ds41_hc_quarter, ds41_index_scan, ds41_index_scores,
                                      ds41_lattice_moe, ds41_pool_scores, ds41_route, ds41_sparse_attention,
                                      onecat_ds41)
    from providerone.families.deepseek_v4.cuda import engine as E
    from providerone.families.deepseek_v4.cuda.kernels import attention_ops
    for module in (ds41_gate, ds41_hc, ds41_hc_prompt, ds41_hc_quarter, ds41_index_scan, ds41_index_scores, ds41_lattice_moe,
                   ds41_pool_scores, ds41_route, ds41_sparse_attention, onecat_ds41):
        monkeypatch.setattr(module, "prepare", lambda: None)
    monkeypatch.setattr(attention_ops, "warm_rank_in_blocks", lambda device: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    e = object.__new__(E.DS41Engine)
    e.rank, e.tower, e.companions, e.geometry, e.layer_marks = 0, None, None, SimpleNamespace(bos=0), None
    e.target = SimpleNamespace(device="cuda")
    from providerone.families.deepseek_v4.cuda.startup import Timeline
    e.timeline = Timeline(0)                # the startup phase clock _warm reports into (ds41-start)
    prompts = []

    class Event:
        def __init__(self, at):
            self.at = at

        def elapsed_time(self, other):
            return other.at - self.at

    def step(entries, ids, rows, stop=0, *, sample=None):
        if entries[0][2] > 1:
            first = not prompts
            prompts.append(e.layer_marks is not None)
            if e.layer_marks is not None:            # first-use stalls inflate the first forward's first units
                e.layer_marks.append((0, [Event(t) for t in ([0, 900, 1800] if first else [0, 2, 4])]))
    draws = []
    e._step, e._attach, e._detach = step, lambda slot, tokens: None, lambda slot: None
    e._warm_draws = lambda: draws.append(len(prompts))
    e._warm()
    assert prompts[0] is False and prompts.count(True) == 1 and draws == [2]
    assert e.warm_unit_ms[1] == [2, 2]


def test_generate_takes_only_in_vocabulary_python_int_ids_and_hands_submit_one_tuple():
    import numpy as np

    from providerone.families.deepseek_v4.cuda.engine import DS41Engine

    submitted = []
    engine = object.__new__(DS41Engine)
    engine.rank, engine.vocab, engine.context, engine._closed, engine.tower = 0, 10, 1 << 20, False, None
    engine.scheduler = SimpleNamespace(submit=lambda prompt, *args, **kwargs: submitted.append(prompt) or {})
    for good in ([0, 9, 3], (5,)):
        engine.generate(good, 1, None, lambda ids: None)
        # the Stream's prompt: one immutable tuple (submit keeps a tuple as it is): a tuple passes as it is
        assert type(submitted[-1]) is tuple and submitted[-1] == tuple(good)
        assert (submitted[-1] is good) is (type(good) is tuple)
    for bad in ([], [0, 10], [-1], [1 << 64], [0, True], [np.int64(3)], [1.0], "abc", None):
        with pytest.raises(ValueError, match="nonempty list of in-vocabulary prompt token IDs"):
            engine.generate(bad, 1, None, lambda ids: None)


# ------------------------------------------------------------------------------ a prompt that arrives beside replies

def _replies(d, clock, count, tokens, first=1000):
    """``count`` streams that decode, a few rounds after the last of them began."""
    replies = [_Stream(first + i, 64, tokens, clock) for i in range(count)]
    d.filling += replies
    while not all(s.out for s in replies):
        d.round()
    for _ in range(5):
        d.round()
    return replies


def _gaps(s):
    return [b - a for a, b in zip(s.times, s.times[1:])]


@pytest.mark.parametrize("rows", (512, 4096))
@pytest.mark.parametrize("decoder,replying,batch", ((_timeline_decoder, 2, 20.0), (_drafting_decoder, 2, 30.0),
                                                  (_drafting_decoder, 14, 20.0)))      # 14: rounds without drafts
def test_an_arriving_prompts_first_group_goes_before_the_next_batch(monkeypatch, decoder, replying, batch, rows):
    """Its first token comes one batch sooner than behind that batch, whether its chunk runs in one group or in several;
    the replies wait for one group and one batch as before, and get the same tokens."""
    from providerone.families.deepseek_v4.cuda.engine import Decoder

    def arrive():
        d, clock = decoder(monkeypatch, lambda rows: 40.0 * rows / 4096)
        replies = _replies(d, clock, replying, 200)
        assert not d.grouped
        launched, arrived = len(d.e.device), clock.now
        prompt = _Stream(1, rows, 5, clock)
        _serve(d, [prompt])
        assert all(s.out == [7] * 200 for s in replies)
        return (d.e.device[launched:], prompt.first_taken * 1e3 - arrived, prompt.fill_started * 1e3 - arrived,
                max(gap for s in replies for gap in _gaps(s)))

    device, first, waited, gap = arrive()
    monkeypatch.setattr(Decoder, "_leads", lambda self: False)
    behind, first_behind, waited_behind, gap_behind = arrive()
    assert device[0] == 1 and behind[0] == "batch" and device.count(1) == behind.count(1) == (1 if rows == 512 else 3)
    assert first_behind - first == pytest.approx(batch, abs=2.0)
    assert waited <= waited_behind and gap <= max(gap_behind, 175.0) + 2.0


@pytest.mark.parametrize("decoder", (_timeline_decoder, _drafting_decoder))
def test_an_arriving_prompts_first_group_leaves_room_for_the_batch_behind_it(monkeypatch, decoder):
    """It is cut before the batch of its gap has run: from the measured rounds of these streams, drafted or not."""
    drafting = decoder is _drafting_decoder
    options = {"verify_ms": 80.0} if drafting else {"round_ms": 80.0}
    d, clock = decoder(monkeypatch, lambda rows: 10.0, units=32, **options)
    replies = _replies(d, clock, 3, 400)
    costs, bucket = (d.verifies, 3) if drafting else (d.rounds, 4)
    assert costs.ms[bucket] == pytest.approx(80.0, abs=0.5)
    began = len(d.e.ran)
    for s in replies:
        del s.times[:-1]
    _serve(d, [_Stream(1, 64, 2, clock)])
    assert d.e.ran[began] == (1, 0, 8)              # 32 units of 10 ms in four groups: at most 175 - 80 ms each
    assert max(gap for s in replies for gap in _gaps(s)) <= 175.0


@pytest.mark.parametrize("decoder", (_timeline_decoder, _drafting_decoder))
def test_a_cancelled_prompts_group_still_counts_for_the_replies_gap(monkeypatch, decoder):
    """The group of a prompt whose client left runs on: one that arrives in the same gap waits behind the next batch."""
    d, clock = decoder(monkeypatch, lambda rows: 40.0 * rows / 4096)
    d._release_tower_handles = lambda s: None
    _replies(d, clock, 2, 200)
    gone = _Stream(1, 8192, 2, clock)
    d.filling.append(gone)
    d.round()
    assert d.cancel([gone]) == [gone] and not d.paused and d.grouped
    launched = len(d.e.device)
    _serve(d, [_Stream(2, 512, 2, clock)])
    assert d.e.device[launched:launched + 2] == ["batch", 2]


@pytest.mark.parametrize("decoder", (_timeline_decoder, _drafting_decoder))
@pytest.mark.parametrize("seed", range(6))
def test_replies_never_wait_for_two_prompt_groups_whatever_arrives_or_leaves(monkeypatch, decoder, seed):
    import random

    rng = random.Random(seed)
    d, clock = decoder(monkeypatch, lambda rows: max(1.0, 40.0 * rows / 4096), units=16)
    d.costs.add([8192] * 16, [80.0] * 16)
    d._release_tower_handles = lambda s: None
    units, launches = d.e._units, []

    def group(slot, stop):
        launches.append((len(d.e.device), any(not s.done for s in d.streams.values())))
        return units(slot, stop)

    d.e._units = group
    everyone, sid = [], 0
    while sid < 60 or d.live():
        for _ in range(rng.choice((0, 0, 0, 0, 1, 1, 2)) if sid < 60 else 0):
            rows = rng.choice((1, 40, 300, 1500, 9000))
            s = _Stream(sid, rows, rng.choice((1, 5, 40, 120)), clock)
            s.bounds, s.background, s.draft_seed = [8192] if rows > 8192 else [], rng.random() < 0.2, rng.random() < 0.9
            if rng.random() < 0.1:                          # an exact repeat: its kept logits, no group
                s.pos, s.head = rows, type("Kept", (), {"t": 0.0, "__getitem__": lambda self, _: self})()
            everyone.append(s)
            d.filling.append(s)
            sid += 1
        if d.filling and rng.random() < 0.05:
            d.cancel([rng.choice(d.filling)])
        for s in d.round():
            d.streams.pop(s.sid, None)
    beside = [at for at, replying in launches if replying]
    assert len(beside) > 20 and all(d.e.device[at - 1] == "batch" for at in beside)
    assert all(s.out == [7] * s.count for s in everyone if s.out)
    # one group of at most the gap less the round, the round, what one unit may add to a cut, and host work
    assert max((gap for s in everyone for gap in _gaps(s)), default=0) <= 175.0 + 80.0 + 10.0


@pytest.mark.parametrize("decoder,batch", ((_timeline_decoder, 20.0), (_drafting_decoder, 30.0)))
def test_short_prompts_without_end_hold_up_neither_the_replies_nor_a_long_prompt(monkeypatch, decoder, batch):
    """Each short prompt arrives as the last one ends, so each one's group goes first: the replies still get a batch for
    every group, and a long prompt its share of the prompt time (``PASS_RATIO``)."""
    from providerone.families.deepseek_v4.cuda.schedule import PASS_RATIO

    d, clock = decoder(monkeypatch, lambda rows: max(1.0, 100.0 * rows / 8192), units=16)
    d.costs.add([8192] * 16, [100.0] * 16)
    replies = _replies(d, clock, 2, 100_000)
    launched, began, sid = len(d.e.device), clock.now, 1
    short = None
    while sid < 60:                                         # one at a time, no other prompt
        if short is None or short.out:
            short = _Stream(sid, 1024, 1, clock)
            d.filling.append(short)
            sid += 1
        for s in d.round():
            d.streams.pop(s.sid, None)
    device = d.e.device[launched:]
    assert device[0] == 1 and device.count("batch") >= len(device) // 2
    alone = (clock.now - began) / (sid - 1)
    assert alone < 16 * 12.5 + 3 * batch + 10.0             # a prompt of 200 ms, in two groups

    long = _Stream(0, 3 * 8192, 1, clock)
    long.bounds, own = [8192, 16384], 3 * 16 * 100.0
    d.filling.append(long)
    launched, began = len(d.e.device), clock.now
    while not long.out:
        while sum(s is not long for s in d.filling) < 2:
            d.filling.append(_Stream(sid, 1024, 1, clock))
            sid += 1
        for s in d.round():
            d.streams.pop(s.sid, None)
    device = d.e.device[launched:]
    assert abs(device.count("batch") - (len(device) - device.count("batch"))) <= 1
    groups = len(device) - device.count("batch")
    assert clock.now - began < 1.15 * (1 + PASS_RATIO) * own + groups * (batch + 3.0)
    assert max(gap for s in replies for gap in _gaps(s)) <= 175.0 + 10.0


# ------------------------------------------------------------------------------------------ whose prompt runs next

def _chunks_whole(ran, units=8):
    """Every chunk ran each of its units once, in order, whatever ran between its groups."""
    at = {}
    for slot, first, stop in ran:
        assert first == at.get(slot, 0) < stop
        at[slot] = stop % units
    return not any(at.values())


def test_a_short_prompt_passes_a_long_one_inside_its_chunk(monkeypatch):
    """A prompt that arrives beside a long one waits for the groups launched (at most ``GROUPS_AHEAD``), not for the
    long prompt's chunk, and the chunk set aside goes on where it paused."""
    from providerone.families.deepseek_v4.cuda.schedule import GROUP_MS, GROUPS_AHEAD

    d, clock = _timeline_decoder(monkeypatch, lambda rows: 170.0 * rows / 8192 / 8, units=64)
    d.costs.add([8192] * 64, [170.0 / 8] * 64)
    d.costs.add([100] * 64, [1.25] * 64)
    long = _Stream(0, 3 * 8192, 1, clock)
    long.bounds = [8192, 16384]
    d.filling.append(long)
    for _ in range(4):
        d.round()
    assert d.paused and not long.out
    short, arrived = _Stream(1, 100, 1, clock), clock.now
    d.filling.append(short)
    while not short.out:
        for s in d.round():
            d.streams.pop(s.sid, None)
    assert short.first_taken * 1e3 - arrived < (GROUPS_AHEAD + 1) * GROUP_MS + 64 * 1.25
    assert long.sid in d.paused or long in d.filling
    _serve(d, [])
    assert long.done and _chunks_whole(d.e.ran, 64) and not d.e.chunks


@pytest.mark.parametrize("background", (False, True))
def test_a_steady_stream_of_short_prompts_never_holds_up_a_long_one(monkeypatch, background):
    """Short prompts that keep arriving take at most ``PASS_RATIO`` times the prompt time of the long one of their
    class, and a long background prompt keeps ``BACKGROUND_SHARE`` beside foreground ones."""
    from providerone.families.deepseek_v4.cuda.schedule import BACKGROUND_SHARE, PASS_RATIO

    d, clock = _timeline_decoder(monkeypatch, lambda rows: max(1.0, 100.0 * rows / 8192), units=16)
    d.costs.add([8192] * 16, [100.0] * 16)
    long = _Stream(0, 6 * 8192, 1, clock)
    long.bounds, long.background = [8192 * k for k in range(1, 6)], background
    own = 6 * 16 * 100.0
    d.filling.append(long)
    sid = 1
    while not long.out:
        while sum(s is not long for s in d.filling) < 2:           # always two short ones waiting
            s = _Stream(sid, 1024, 1, clock)
            d.filling.append(s)
            sid += 1
        for s in d.round():
            d.streams.pop(s.sid, None)
    bound = 1.0 / BACKGROUND_SHARE + 1.0 if background else 1.0 + PASS_RATIO
    assert sid > 20 and clock.now < 1.15 * bound * own, (clock.now / own, sid)


@pytest.mark.parametrize("longs", (2, 5, 9))
def test_a_short_prompt_never_waits_for_what_many_long_ones_are_owed(monkeypatch, longs):
    """However many long prompts fill, a short one gets PASS_RATIO / (1 + PASS_RATIO) of the device as it arrives."""
    from providerone.families.deepseek_v4.cuda.schedule import GROUP_MS, GROUPS_AHEAD, PASS_RATIO

    d, clock = _timeline_decoder(monkeypatch, lambda rows: max(1.0, 20.0 * rows / 8192), units=80)
    d.costs.add([8192] * 80, [20.0] * 80)
    long = [_Stream(i, 4 * 8192, 1, clock) for i in range(longs)]
    for s in long:
        s.bounds = [8192 * k for k in range(1, 4)]
    d.filling += long
    waits, sid = [], longs
    while any(not s.out for s in long):
        for _ in range(30):
            for s in d.round():
                d.streams.pop(s.sid, None)
        short, arrived = _Stream(sid, 1024, 1, clock), clock.now
        sid += 1
        d.filling.append(short)
        while not short.out:
            for s in d.round():
                d.streams.pop(s.sid, None)
        waits.append(short.first_taken * 1e3 - arrived)
    own = 80 * 2.5
    assert len(waits) > longs
    assert max(waits) < own * (1 + 1 / PASS_RATIO) + (GROUPS_AHEAD + 2) * GROUP_MS, waits


def test_equal_prompts_all_move(monkeypatch):
    """Long prompts that arrive together finish within the time of all of them, and none waits for another's end."""
    d, clock = _timeline_decoder(monkeypatch, lambda rows: 100.0 * rows / 8192, units=16)
    prompts = [_Stream(i, 4 * 8192, 1, clock) for i in range(5)]
    for s in prompts:
        s.bounds = [8192 * k for k in range(1, 4)]
    d.filling += prompts
    moved = {}
    while d.live():
        for s in d.round():
            d.streams.pop(s.sid, None)
        assert len(d.paused) <= 3
        for s in prompts:
            if s.pos and s.sid not in moved:
                moved[s.sid] = clock.now
    assert _chunks_whole(d.e.ran, 16)
    assert max(moved.values()) < 0.75 * clock.now and clock.now < 5 * 4 * 16 * 100.0 * 1.05


def _decoding(d, clock, count, background=False):
    s = _Stream(90, 64, count, clock)
    s.background = background
    d.filling.append(s)
    while not s.out:
        d.round()
    return s


def test_a_long_background_prompt_leaves_a_foreground_reply_its_speed(monkeypatch):
    """Beside a decoding foreground stream a background prompt gets its saved allowance, then a tenth of the time;
    beside a background stream, or once the reply ends, it runs as any other."""
    from providerone.families.deepseek_v4.cuda.schedule import BACKGROUND_BURST_MS

    d, clock = _timeline_decoder(monkeypatch, lambda rows: 20.0 * rows / 8192, round_ms=20.0, units=64)
    reply = _decoding(d, clock, 200)
    d.costs.add([8192] * 64, [20.0] * 64)
    long = _Stream(1, 8 * 8192, 1, clock)
    long.bounds, long.background = [8192 * k for k in range(1, 8)], True
    began = clock.now
    d.filling.append(long)
    while not reply.done:
        for s in d.round():
            d.streams.pop(s.sid, None)
    wall = clock.now - began
    prompt = d.e.spent[1]
    assert 0.1 * wall <= prompt <= BACKGROUND_BURST_MS + 0.1 * wall + d.GAP_MS       # (the last group: the reply had ended)
    ended = clock.now
    _serve(d, [])
    assert long.done and clock.now - ended < 1.05 * 8 * 64 * 20.0

    d, clock = _timeline_decoder(monkeypatch, lambda rows: 20.0 * rows / 8192, round_ms=20.0, units=64)
    _decoding(d, clock, 2000, background=True)
    long = _Stream(1, 8192, 1, clock)
    long.background = True
    d.filling.append(long)
    began = clock.now
    while not long.out:
        d.round()
    assert clock.now - began < 2 * 64 * 20.0


def test_a_short_background_prompt_never_waits_for_a_foreground_reply(monkeypatch):
    d, clock = _timeline_decoder(monkeypatch, lambda rows: 1.25, round_ms=20.0, units=64)
    reply = _decoding(d, clock, 500)
    turn = _Stream(1, 200, 2, clock)
    turn.background = True
    d.filling.append(turn)
    began = clock.now
    while not turn.out:
        d.round()
    assert not reply.done and clock.now - began < 64 * 1.25 + 5 * 25.0


def test_the_last_paused_place_is_a_foreground_prompts(monkeypatch):
    from providerone.families.deepseek_v4.cuda.schedule import PAUSED_MAX, PromptTurns

    turns = PromptTurns(clock=lambda: 0.0)
    prompt = lambda sid, n, background: SimpleNamespace(       # noqa: E731
        sid=sid, prompt=[0] * n, pos=0, background=background, done=False)
    back = [prompt(i, 1000 + i, True) for i in range(4)]
    paused = {back[2].sid: 0, back[3].sid: 0}
    assert len(paused) == PAUSED_MAX - 1
    assert turns.next(back, [], paused) is back[2]            # none of them begins a chunk
    front = prompt(9, 5000, False)
    assert turns.next([*back, front], [], paused) is front    # it does


def test_the_accounts_stay_bounded_and_hold_their_shares():
    """Overspending a share is paid back, and background groups beside foreground prompts alone cost nothing of the
    allowance beside foreground streams."""
    from providerone.families.deepseek_v4.cuda.schedule import (BACKGROUND_BURST_MS, BACKGROUND_SHARE, GROUP_MS,
                                                               PASS_RATIO, PromptTurns)

    now = 0.0
    turns = PromptTurns(clock=lambda: now / 1e3)
    filling = [SimpleNamespace(sid=i, prompt=[0] * (10_000 * (1 + i)), pos=0, background=i > 1, done=False)
               for i in range(4)]
    spent = [0.0] * 4
    for _ in range(4000):                                   # no chunk ends: the shares alone
        s = turns.next(filling, [], {})
        now += GROUP_MS
        spent[s.sid] += GROUP_MS
        turns.ran(s, GROUP_MS, filling, [])
        assert abs(turns.lent) <= GROUP_MS and all(0 <= owed <= GROUP_MS * 1.5 for owed in turns.owed.values())
    assert sum(spent[2:]) == pytest.approx(BACKGROUND_SHARE * sum(spent[:2]), rel=0.01)
    assert spent[0] == pytest.approx(PASS_RATIO * spent[1], rel=0.01)
    assert spent[2] == pytest.approx(PASS_RATIO * spent[3], rel=0.05)
    reply = [SimpleNamespace(background=False, done=False)]
    assert not turns.held(filling[2:], reply) and turns.credit == BACKGROUND_BURST_MS


def test_a_held_background_prompts_paused_chunk_can_be_cancelled(monkeypatch):
    d, clock = _timeline_decoder(monkeypatch, lambda rows: 20.0 * rows / 8192, round_ms=20.0, units=64)
    reply = _decoding(d, clock, 200)
    d.costs.add([8192] * 64, [20.0] * 64)
    waiting = _Stream(1, 8192, 1, clock)
    waiting.background = True
    d.filling.append(waiting)
    while not d._held():
        d.round()
    assert set(d.paused) == set(d.e.chunks) == {1} and not d.quiescent() and not d.idle()
    d._release_tower_handles = lambda s: None
    assert d.cancel([waiting]) == [waiting]
    assert not d.paused and not d.e.chunks and not d._held()
    _serve(d, [])
    assert reply.out == [7] * 200 and not waiting.out


def test_cancelling_one_of_two_paused_prompts_leaves_the_other(monkeypatch):
    d, clock = _timeline_decoder(monkeypatch, lambda rows: 100.0 * rows / 8192, units=16)
    first, second = _Stream(0, 8192, 1, clock), _Stream(1, 4096, 1, clock)
    d.filling.append(first)
    d.round()
    d.filling.append(second)
    d.round()
    assert set(d.paused) == set(d.e.chunks) == {0, 1}
    d._release_tower_handles = lambda s: None
    assert d.cancel([first]) == [first]
    assert set(d.paused) == set(d.e.chunks) == {1}
    _serve(d, [])
    assert second.done and not first.out and not d.e.chunks


@pytest.mark.parametrize("context,rows", ((1 << 20, 8192), (6000, 3000)))
def test_startup_runs_full_prompt_chunks_once_every_graph_is_recorded(monkeypatch, context, rows):
    from providerone.families.deepseek_v4.cuda import engine as E

    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    e, log = object.__new__(E.DS41Engine), []
    e.prompt_rows, e.context, e.geometry = 8192, context, SimpleNamespace(bos=0)
    e._attach, e._detach = lambda slot, tokens: log.append(tokens), lambda slot: log.append("detached")
    e._step = lambda entries, ids, scored: log.append((*entries[0], len(ids), scored))
    e._warm_full_chunks()
    assert log == [2 * rows, (0, 0, rows, rows, [rows - 1]), (0, rows, rows, rows, [rows - 1]), "detached"]
    # A capture empties the allocator's cache: the chunks behind the last one, or their memory is mapped again while replies wait.
    source = inspect.getsource(E.DS41Engine._initialize)
    assert source.index("self._warm_full_chunks()") > max(source.rindex("_capture_draft_graphs("), source.rindex("DecodeGraphs("))
