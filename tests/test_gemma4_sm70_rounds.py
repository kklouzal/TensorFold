"""Gemma 4 SM70 Decoder rounds against a recording fake engine (no GPU): the last prompt chunk's result read in the
next round, the chunk-timing queue, the TTFT decomposition, the capacity readings and the drafting counters."""

import hashlib
from types import SimpleNamespace

import pytest

from tensorfold.cuda.geometry import UnitCosts, group_target, layer_groups
from tensorfold.cuda.streams import Stream
from tensorfold.families.gemma4.sm70 import engine as E
from tensorfold.families.gemma4.sm70.graphs import MODE_ROUND, buckets
from tensorfold.families.gemma4.sm70.ops import OP_BATCH, OP_FORWARD, OP_LAYERS

L = 6
BLOCK = 3
STREAMS = 8


def target(pos, token):
    """The fake model: the token after ``token`` at position ``pos`` (no other state)."""
    return (token * 31 + pos * 7) % 997 + 3


class Event:
    """A CUDA event of the fake device: ``done`` says whether the work before it finished; 40 ms apart."""

    def __init__(self, done=True, at=0.0):
        self.done, self.at = done, at

    def record(self):
        pass

    def query(self):
        return self.done

    def synchronize(self):
        pass

    def elapsed_time(self, other):
        return other.at - self.at if other.at or self.at else 40.0


class Logits:
    """A last chunk's (or a kept prompt end's) last-row logits: reading them samples ``token``."""

    def __init__(self, token, log=None, sid=None):
        self.token, self.log, self.sid = token, log, sid


class Packet:
    def __init__(self, rows):
        self.rows, self.shape = rows, (8, len(rows), 3)

    def cpu(self):
        return self


class Proposals:
    def __init__(self, rows):
        self.rows = rows

    def view(self, bucket, width):
        return self

    def tolist(self):
        return self.rows


class FakeEngine:
    """Records every operation the leader announces (what every rank runs, in order) and answers like the model
    ``target``: a prompt's last chunk returns its last-row logits, a batch its tokens (DFlash: the drafter proposes
    the target's token except at positions divisible by 5, so verify rows accept some drafts and reject others)."""

    prompt_rows, layer_count, block, streams, vocab, context_window = 64, L, BLOCK, STREAMS, 1000, 4096
    eos = ()

    def __init__(self):
        self.head = object()
        self.ops, self.layer_marks, self.part, self.marks = [], None, None, [0.0, 0.0, 0.0]
        self.paused = None
        self.free = [5 << 30]

    def free_device_bytes(self):
        return self.free[0]

    def _marks(self, first, stop):
        if self.layer_marks is not None:
            self.layer_marks.append((first, [Event() for _ in range(first, stop + 1)]))

    def announce(self, op, a=0, b=0, c=0, d=0, ids=()):
        self.ops.append((op, a, b, c, d, tuple(ids)))
        if op == OP_FORWARD:
            slot, start, rows, flags = a, b, c, d
            stop = flags >> E.STOP_SHIFT
            ids = list(ids)[:rows]
            out = Logits(target(start + rows - 1, ids[-1])) if flags & E.F_LOGITS_LAST else None
            if rows > 16 and 0 < stop < L:
                self._marks(0, stop)
                self.paused = (stop, out)
                return None
            self._marks(0, L)
            return out
        if op == OP_LAYERS:
            if a < 0:
                self.paused = None
                return None
            at, out = self.paused
            self._marks(at, a)
            if a < L:
                self.paused = (a, out)
                return None
            self.paused = None
            return out
        if op == OP_BATCH:
            mode, bucket, count = a, b, c
            n = BLOCK if mode == MODE_ROUND else 1
            entries = [ids[3 * i:3 * i + 3] for i in range(count)]
            rows, proposals = [], []
            for slot, pos, last in entries:
                inputs = [last]
                for r in range(n - 1):
                    good = target(pos + r, inputs[-1])
                    inputs.append(good if (pos + r) % 5 else good + 1)
                rows += [(target(pos + r, token), None) for r, token in enumerate(inputs)]
                proposals.append(inputs[1:])
            proposals += [[0] * (n - 1)] * (bucket - count)
            return Packet(rows), Proposals(proposals) if n > 1 else None, None, True, None
        return None


def decoder(monkeypatch, engine=None):
    """The real Decoder's round code over ``FakeEngine`` (the prefix-cache owner surface stubbed: keep_before and
    keep_end record their place among the operations)."""
    from tensorfold.cuda import sampling, tp_rows
    monkeypatch.setattr(E, "time", SimpleNamespace(perf_counter=lambda: 0.0))
    monkeypatch.setattr(tp_rows, "greedy_tokens", lambda packet, n: packet.rows[:n])

    def sample_rows(logits, positions, policy):
        if logits.log is not None:
            logits.log.append(("read", logits.sid))
        return [logits.token]
    monkeypatch.setattr(sampling, "sample_rows", sample_rows)
    d = object.__new__(E.Decoder)
    d.e = engine or FakeEngine()
    d.streams, d.filling, d.next_id, d._broken, d.eos = {}, [], 0, None, ()
    d.tokens_per_round, d.serial_rounds, d.trace = float(BLOCK), 0, {}
    d.costs = {(m, b): 10.0 for m in (1, 2, 3) for b in buckets(STREAMS)}
    d.inflight, d.split, d.finishing, d.round_ms = [], None, None, 20.0
    d.prompt_costs = UnitCosts(64, [40.0] * L)
    d.timing, d.timed, d.measuring = None, [], None          # measuring: the base revision's name (trace digest)
    d.memory_waits, d.device_free_min = 0, None
    d.draft_fill_bypass_width, d.draft_bypass_rounds = E.fill_bypass_width(), 0
    d.verify_rounds_by_active = [0] * (STREAMS + 1)
    d.accepted_by_active = [[]] + [[0] * BLOCK for _ in range(STREAMS)]
    d.events = [Event(), Event(), Event()]
    d.keep_before = lambda s, start: d.e.ops.append(("keep_before", s.sid, start))
    d.keep_end = lambda s, logits: d.e.ops.append(("keep_end", s.sid, logits.token))
    return d


def stream(sid, n, count, *, drafts=True, emit=None, head=None):
    s = Stream([(sid * 13 + i) % 900 + 5 for i in range(n)], count, None, draft=drafts, stop_eos=False, emit=emit)
    s.sid = s.slot = sid
    s.st, s.pos = SimpleNamespace(capacity=0), 0
    s.head, s.keep_end, s.forced, s.constraint, s.history = head, True, None, None, None
    s.drafts, s.full, s.draw, s.greedy = drafts, False, None, True
    return s


def serial(s):
    """Its reply as serial steps of ``target`` would make it."""
    tokens, last = [], s.prompt[-1]
    for pos in range(len(s.prompt) - 1, len(s.prompt) - 1 + s.count):
        last = target(pos, last)
        tokens.append(last)
    return tokens


class LastChunk:
    """The base revision's prompt cost model: the last measured chunk's per-row cost, scaled by the rows."""

    def __init__(self, per_row):
        self.per_row = per_row

    def add(self, rows, ms):
        self.per_row = [x / rows for x in ms]

    def predict(self, rows):
        return [x * rows for x in self.per_row]


def scenario(monkeypatch, *, base=False):
    """Requests of several sizes arriving over time (drafting and serial, exact chunk multiples, tails, one-token
    replies, an exact repeat, a stop by the client's own check, one cancelled mid-chunk) served to the end.
    ``base``: the scheduling policies added after the trace digest's base revision are held at that revision's
    behaviour (no fill bypass, the last chunk's per-row prompt cost)."""
    d = decoder(monkeypatch)
    if base:
        d.draft_fill_bypass_width = E.MAX_STREAMS + 1
        d.prompt_costs = LastChunk([40.0 / 64] * L)
    stopped = []

    def stop_after_seven(new):
        stopped.extend(new)
        return len(stopped) >= 7

    arrivals = {0: [stream(0, 150, 20)], 1: [stream(1, 40, 15, drafts=False)], 2: [stream(2, 130, 30,
                emit=stop_after_seven)], 3: [stream(3, 200, 12)], 5: [stream(4, 10, 5)],
                6: [stream(5, 300, 10), stream(6, 192, 1)], 9: [stream(7, 70, 9, head=Logits(0))],
                14: [stream(8, 64, 6, drafts=False), stream(9, 129, 25)]}
    arrivals[9][0].head = Logits(target(69, arrivals[9][0].prompt[-1]))
    everyone = [s for group in arrivals.values() for s in group]
    cancel = everyone[5]
    rounds = 0
    while rounds < 400 and (any(k >= rounds for k in arrivals) or d.live()):
        for s in arrivals.get(rounds, ()):
            d.filling.append(s)
        if d.split is not None and d.split[0] is cancel and cancel.pos == 64:
            d.e.ops.append(("cancel", cancel.sid))
            d.finish(d.cancel([cancel]))
        done = d.round()
        d.finish(done)
        rounds += 1
    assert not d.live() and rounds < 400
    return d, everyone, cancel


def test_last_chunk_read_moves_no_operation_and_no_token(monkeypatch):
    """Every rank runs the same operations in the same order, with the same arguments, as the base revision
    (d1f4d294, which read a last chunk's logits in the round that launched it), and every reply is the serial one.
    The digest was taken from the base revision's Decoder on this rig."""
    d, everyone, cancel = scenario(monkeypatch, base=True)
    for s in everyone:
        if s is cancel:
            assert s.out == [] and s.done
        elif s.emit is not None:
            assert s.out == serial(s)[:7]
        else:
            assert s.out == serial(s), s.sid
    trace = repr((d.e.ops, [s.out for s in everyone])).encode()
    assert (len(d.e.ops), hashlib.sha256(trace).hexdigest()) == (
        BASE_OPS, BASE_DIGEST)


BASE_OPS, BASE_DIGEST = 115, "8f214143fb774d575ef192f399826db6cd24cb6b8ef856c38993857e96614050"


def test_a_decoded_token_is_delivered_before_the_last_chunk_is_read(monkeypatch):
    """The round after a last chunk was launched delivers its decided tokens first and only then reads the chunk's
    logits (which wait for the chunk behind that batch), then launches the next batch with the new stream."""
    log = []
    d = decoder(monkeypatch)
    decoding = stream(0, 40, 50)
    decoding.emit = lambda new: log.append(("take", 0)) and None
    d.filling.append(decoding)
    while not decoding.out:
        d.round()
    filling = stream(1, 100, 4)
    d.filling.append(filling)
    while d.finishing is None:
        d.round()
    assert d.finishing[0] is filling and filling in d.filling and filling.sid not in d.streams
    d.finishing[2].log, d.finishing[2].sid = log, 1
    ops = len(d.e.ops)
    del log[:]
    d.round()
    assert log == [("take", 0), ("read", 1)]                       # delivered, then read
    assert d.e.ops[ops][0] == "keep_end" and d.e.ops[ops + 1][0] == OP_BATCH
    assert d.e.ops[ops + 1][3] == 2                                 # one batch: the decoding and the new stream
    assert filling.out == [target(99, filling.prompt[-1])] and d.streams[1] is filling


def test_a_cancelled_finishing_prompt_is_not_read(monkeypatch):
    d = decoder(monkeypatch)
    decoding, filling = stream(0, 40, 30), stream(1, 100, 4)
    d.filling.append(decoding)
    while not decoding.out:
        d.round()
    d.filling.append(filling)
    while d.finishing is None:
        d.round()
    assert d.cancel([filling]) == [filling] and d.finishing is None and filling.done
    d.finish([filling])
    while d.live():
        d.finish(d.round())
    assert filling.out == [] and decoding.out == serial(decoding)


def test_cancel_retires_every_request_after_the_fallible_operations(monkeypatch):
    """A failing OP_LAYERS for a later cancelled split stream leaves the earlier cancelled one in ``filling`` for
    drop() (DeepSeek-V4.1 51acced7)."""
    d = decoder(monkeypatch)
    a, b = stream(0, 300, 4), stream(1, 300, 4)
    d.filling = [a, b]
    d.split = (b, (0, 64, False, None, True), [L])

    def fail(*_args, **_kw):
        raise RuntimeError("pipe")
    d.e.announce = fail
    with pytest.raises(RuntimeError):
        d.cancel([a, b])
    assert set(map(id, d.drop())) == {id(a), id(b)} and not a.done


# ------------------------------------------------------------------------------------------------- chunk timings

def test_a_chunk_measurement_unread_when_the_next_chunk_starts_is_kept(monkeypatch):
    """Under load a chunk run whole is still running when the next one is planned: its per-layer costs are read
    once its events complete (oldest first), not dropped."""
    d = decoder(monkeypatch)
    s = stream(0, 300, 4)
    s.prefill_marks = []
    pending = [(0, [Event(False, 0.0)] + [Event(False, 10.0 * (j + 1)) for j in range(L)])]
    later = [(0, [Event(True, 0.0)] + [Event(True, 20.0 * (j + 1)) for j in range(L)])]
    s.prefill_marks += [pending, later]
    d.timed = [(100, pending, s), (50, later, s)]
    d._absorb()
    assert (d.prompt_costs.small, d.prompt_costs.large) == ((64, [40.0] * L), None) and len(d.timed) == 2
    for event in pending[0][1]:                                     # the first is still running: nothing read
        event.done = True
    d._plan(64)
    assert d.timed == []                                            # both read, oldest first: 100 rows, then 50
    assert (d.prompt_costs.small, d.prompt_costs.large) == ((50, [20.0] * L), (100, [10.0] * L))
    assert s.prefill_gpu[0] == pytest.approx(60.0 + 120.0)


def test_tails_feed_the_stream_time_but_not_the_layer_costs(monkeypatch):
    d = decoder(monkeypatch)
    s = stream(0, 10, 2)
    s.prefill_marks = [[(0, [Event(True, 0.0), Event(True, 5.0)])]]
    d.timed = [(10, s.prefill_marks[0], s)]
    d._absorb()
    assert (d.prompt_costs.small, d.prompt_costs.large) == ((64, [40.0] * L), None) and s.prefill_gpu[0] == 5.0


def test_a_short_suffix_does_not_oversplit_the_next_full_chunk(monkeypatch):
    """DeepSeek-V4.1's two-anchor cost model (UnitCosts): a short resumed suffix, whose time is mostly fixed per
    layer, becomes the small anchor; a full chunk is still predicted from the full-chunk anchor instead of the short
    chunk's per-row cost scaled up (which cut it into needlessly many groups)."""
    d = decoder(monkeypatch)
    d.streams = {9: stream(9, 4, 4)}
    full = d._plan(64)
    s = stream(0, 300, 4)
    marks = [(0, [Event(True, 0.0)] + [Event(True, 30.0 * (j + 1)) for j in range(L)])]   # 30 ms a layer, 20 rows
    s.prefill_marks = [marks]
    d.timed = [(20, marks, s)]
    assert d._plan(64) == full and d.prompt_costs.small == (20, [30.0] * L)
    base = LastChunk([40.0 / 64] * L)
    base.add(20, [30.0] * L)
    assert len(layer_groups(base.predict(64), group_target(d.GAP_MS, d.round_ms))) > len(full)   # the old cut
    assert len(d._plan(32)) <= len(full)                            # between the anchors: interpolated


def test_a_tail_is_one_group_whatever_its_predicted_cost(monkeypatch):
    """A prompt tail of at most 16 rows runs whole on every rank (decode arithmetic never pauses): a split plan for
    it would send OP_LAYERS to ranks with no paused forward. The two-anchor model predicts a tail at the small
    anchor's whole time, so this was reachable."""
    d = decoder(monkeypatch)
    d.streams = {9: stream(9, 4, 40)}
    d.prompt_costs = UnitCosts(64, [400.0] * L)
    assert len(d._plan(64)) == L and d._plan(16) == [L]
    s = stream(0, 10, 2)
    d.filling = [s]
    d._fill()
    assert d.split is None and d.finishing is not None and OP_LAYERS not in [op[0] for op in d.e.ops]


def test_fence_reads_every_queued_measurement(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    d = decoder(monkeypatch)
    s = stream(0, 300, 4)
    marks = [(0, [Event(True, 0.0)] + [Event(True, 1.0 * (j + 1)) for j in range(L)])]
    s.prefill_marks = [marks]
    d.timed = [(100, marks, s)]
    d.fence_idle()
    assert d.timed == []
    d.timed = [(100, [(0, [Event(False)])], s)]
    with pytest.raises(RuntimeError, match="unread prompt events"):
        d.fence_idle()


def test_every_computed_chunk_is_timed_and_queued_once_launched(monkeypatch):
    d = decoder(monkeypatch)
    d.streams = {9: stream(9, 4, 4)}                               # a decoding stream: chunks run in groups
    s = stream(0, 150, 4)
    d.filling = [s]
    d._fill()
    assert d.split is not None and d.timing[2] is s and d.e.layer_marks is d.timing[1]
    while d.split is not None:
        d._fill()
    assert d.timing is None and d.e.layer_marks is None and len(d.timed) == 1
    assert d.timed[0][0] == 64 and s.prefill_marks == [d.timed[0][1]] and len(d.timed[0][1]) > 1


# ------------------------------------------------------------------------------------------------- TTFT

def test_a_prompt_reports_its_ttft_decomposition(monkeypatch):
    """fill_started at the decoder's first turn to the prompt, prefill_device_s and ready from its chunks' events,
    first_token_s from ready to the first token (Stream.stats, as DeepSeek-V4.1)."""
    d = decoder(monkeypatch)
    clock = [10.0]
    monkeypatch.setattr(E, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    times = iter(range(0, 1000, 5))

    def marks(first, stop):
        if d.e.layer_marks is not None:
            d.e.layer_marks.append((first, [Event(True, float(next(times))) for _ in range(first, stop + 1)]))
    d.e._marks = marks
    s = stream(0, 100, 3)
    s.admitted = 9.5
    d.filling.append(s)
    while not s.out:
        clock[0] += 0.001
        d.round()
    stats = s.stats()
    assert s.fill_started == pytest.approx(10.001) and stats["fill_wait_s"] == pytest.approx(0.501)
    # two chunks (64 + 36 rows) of 6 layers, 5 ms apart: 30 ms each
    assert stats["prefill_device_s"] == pytest.approx(0.06)
    assert stats["prefill_wall_s"] == pytest.approx(0.065)        # first chunk's start to the last one's end
    assert "first_token_s" in stats


def test_an_exact_repeat_is_ready_when_its_first_token_is_sampled(monkeypatch):
    d = decoder(monkeypatch)
    monkeypatch.setattr(E, "time", SimpleNamespace(perf_counter=lambda: 3.0))
    s = stream(0, 70, 3, head=Logits(5))
    s.admitted = 2.0
    d.filling.append(s)
    d.round()
    stats = s.stats()
    assert s.out == [5] and d.finishing is None and d.timed == []      # no chunk computed, read at once
    assert (stats["fill_wait_s"], stats["prefill_device_s"]) == (1.0, 0.0) and s.ready == s.started == 3.0


# ------------------------------------------------------------------------------------------------- capacity

def test_gemma_usage_reports_the_shared_pool_reading(monkeypatch):
    from tensorfold.cuda.memory_gate import NoRoom
    d = decoder(monkeypatch)
    e = d.e
    e.budget, e.token_bytes, e.target = 100 * 4096, 64, SimpleNamespace(alloc=4096)
    e.slot_bytes = lambda capacity: capacity * 64
    d.held, d.kept, d.snap_bytes = 60 * 4096, [], 4096
    d.prefix_usage = lambda: {"entries": 0}
    live = stream(0, 100, 4)
    live.st, live.pos, live.out = SimpleNamespace(capacity=1024), 100, [7, 8]     # context: 100 prompt rows + 2
    d.streams = {0: live}

    def place(*_a, **_k):
        raise NoRoom("full")
    d.place = place
    with pytest.raises(NoRoom):
        d.admit(stream(1, 100, 4))
    d.note_device_free()
    e.free[0] = 3 << 30
    d.note_device_free()
    e.free[0] = 4 << 30
    d.note_device_free()
    usage = d.usage()
    kv = usage["kv"]
    assert (usage["memory_waits"], usage["memory_stops"]) == (1, 0)
    assert kv["memory"] == {"device_free_min_bytes": 3 << 30}
    assert kv["pool_tokens"] == 6400 and kv["reserved_tokens"] == 1024 and kv["context_tokens"] == 102
    assert kv["prefix_cache_tokens"] == 60 * 64 - 1024 and kv["available_tokens"] == 6400 - 1024
    assert kv["max_request_tokens"] == 4096 and kv["usage_ratio"] == 0.16
    from tensorfold.cuda.server import App
    app = SimpleNamespace(engine=SimpleNamespace(scheduler=SimpleNamespace(decoder=d)))
    assert App._kv_reading(app, 104) == {"context_tokens": 104, "pool_tokens": 6400, "reserved_tokens": 1024,
                                         "available_tokens": 5376, "max_request_tokens": 4096}


def test_the_watermark_is_read_after_every_prompt_chunk(monkeypatch):
    d = decoder(monkeypatch)
    seen = []
    d.note_device_free = lambda: seen.append(len(d.e.ops))
    s = stream(0, 150, 2)
    d.filling.append(s)
    while not s.out:
        d.round()
    assert len(seen) == 3                                          # 64 + 64 + 22 rows


# ------------------------------------------------------------------------------------------------- drafting counters

def test_dflash_rounds_and_accepted_drafts_are_counted_by_width(monkeypatch, tmp_path):
    from test_server_stats import concurrent_app

    from tensorfold.server import stats
    d, everyone, _ = scenario(monkeypatch)
    rounds, accepted = d.verify_rounds_by_active, d.accepted_by_active
    assert sum(rounds) > 0 and rounds[0] == 0 and all(len(h) == BLOCK for h in accepted[1:])
    # every stream of a DFlash round is counted once at its width, unless it ended after the launch
    assert 0 < sum(map(sum, accepted[1:])) <= sum(w * rounds[w] for w in range(1, STREAMS + 1))
    assert accepted[1][0] and accepted[1][BLOCK - 1]                 # rejections and full acceptances both occur
    app = concurrent_app(tmp_path)
    app.engine.scheduler.decoder = d
    d.usage = lambda: None
    reading = stats.snapshot(app)
    assert "dspark" not in reading
    assert reading["dflash"] == {"verify_rounds_by_active": {str(w): rounds[w] for w in range(1, STREAMS + 1)},
                                 "accepted_by_active": {str(w): accepted[w] for w in range(1, STREAMS + 1)},
                                 "bypass_width": None, "fill_bypass_width": E.DRAFT_FILL_BYPASS_WIDTH,
                                 "bypass_rounds": d.draft_bypass_rounds}
    assert d.draft_bypass_rounds > 0                                  # the scenario's long prompts fill beside replies


# ------------------------------------------------------------------------------------------------- mode costs

def test_mode_costs_are_each_group_s_own_device_time(monkeypatch):
    """DeepSeek-V4.1 RoundCosts (D-ST10): a batch's DFlash and serial groups update their (mode, bucket) costs from
    their own CUDA events, and round_ms from the batch's first to last event; host time since launch (which would
    include a prompt group queued ahead) is not used."""
    from tensorfold.families.gemma4.sm70.graphs import MODE_SERIAL
    d = decoder(monkeypatch)
    clock = iter(range(0, 10 ** 6, 1000))                           # 1,000 s between host readings
    monkeypatch.setattr(E, "time", SimpleNamespace(perf_counter=lambda: float(next(clock))))
    a, b = stream(0, 20, 9), stream(1, 20, 9, drafts=False)
    for s in (a, b):
        s.out = [7]
        d.streams[s.sid] = s
    d.events = [Event(at=100.0), Event(at=130.0), Event(at=145.0)]
    d._launch([a, b], {})
    assert [g[0] for g in d.inflight] == [MODE_ROUND, MODE_SERIAL]
    d._collect()
    assert d.costs[(MODE_ROUND, 1)] == pytest.approx(0.9 * 10.0 + 0.1 * 30.0)
    assert d.costs[(MODE_SERIAL, 1)] == pytest.approx(0.9 * 10.0 + 0.1 * 15.0)
    assert d.round_ms == pytest.approx(0.8 * 20.0 + 0.2 * 45.0)


# ------------------------------------------------------------------------------------------------- fill bypass

def modes_of(d, sid):
    """The modes of the batches that carried stream ``sid``, in launch order."""
    out = []
    for op in d.e.ops:
        if op[0] == OP_BATCH and sid in op[5][0:3 * op[3]:3]:
            out.append(op[1])
    return out


def test_drafting_streams_decode_serially_while_a_long_prompt_fills(monkeypatch):
    """DeepSeek-V4.1's fill bypass: from two admitted requests, a long fill (a chunk paused across rounds, or more
    than prompt_rows rows left) turns the drafting streams' rounds serial (taps kept); they draft again once it
    filled. Replies stay the serial ones."""
    from tensorfold.families.gemma4.sm70.graphs import MODE_SERIAL_TAPS
    d = decoder(monkeypatch)
    decoding = stream(0, 20, 60)
    d.filling.append(decoding)
    while not decoding.out:
        d.round()
    d.filling.append(stream(1, 200, 3))                          # 200 rows: 3 chunks of 64, then a tail
    seen = []
    while d.live():
        bypass, ops = d._fill_bypass(), len(d.e.ops)              # the state the round's first launch sees
        d.finish(d.round())
        seen += [(bypass, op[1]) for op in d.e.ops[ops:] if op[0] == OP_BATCH and 0 in op[5][0:3 * op[3]:3]]
    assert (True, MODE_SERIAL_TAPS) in seen and (False, MODE_ROUND) in seen
    assert all(mode == (MODE_SERIAL_TAPS if bypass else MODE_ROUND) for bypass, mode in seen)
    assert d.draft_bypass_rounds == sum(bypass for bypass, _ in seen)
    assert decoding.out == serial(decoding) and d.e.ops[-1][1] == MODE_ROUND


def test_a_short_fill_and_a_lone_request_keep_drafting(monkeypatch):
    d = decoder(monkeypatch)
    decoding = stream(0, 20, 40)
    d.filling.append(decoding)
    while not decoding.out:
        d.round()
    d.filling.append(stream(1, 10, 2))                           # a tail: one eager forward, never paused
    while d.live():
        d.finish(d.round())
    assert set(modes_of(d, 0)) == {MODE_ROUND} and d.draft_bypass_rounds == 0
    d = decoder(monkeypatch)
    d.draft_fill_bypass_width = 3                                  # two admitted requests: below the width
    decoding = stream(0, 20, 40)
    d.filling.append(decoding)
    while not decoding.out:
        d.round()
    d.filling.append(stream(1, 200, 2))
    while d.live():
        d.finish(d.round())
    assert set(modes_of(d, 0)) == {MODE_ROUND} and d.draft_bypass_rounds == 0


def test_a_cancelled_request_does_not_count_toward_the_width(monkeypatch):
    import threading
    d = decoder(monkeypatch)
    d.streams = {0: stream(0, 20, 40)}
    d.split = (stream(1, 200, 2), None, [])
    d.filling = [d.split[0]]
    assert d._fill_bypass()
    d.filling[0].cancel = threading.Event()
    d.filling[0].cancel.set()
    assert not d._fill_bypass()


def test_the_fill_bypass_width_override(monkeypatch):
    monkeypatch.delenv(E.DRAFT_FILL_BYPASS_WIDTH_ENV, raising=False)
    assert E.fill_bypass_width() == E.DRAFT_FILL_BYPASS_WIDTH == 2
    monkeypatch.setenv(E.DRAFT_FILL_BYPASS_WIDTH_ENV, "5")
    assert E.fill_bypass_width() == 5
    for bad in ("0", "33", "2.0", " 2", ""):
        monkeypatch.setenv(E.DRAFT_FILL_BYPASS_WIDTH_ENV, bad)
        with pytest.raises(ValueError, match="1 to 32"):
            E.fill_bypass_width()
