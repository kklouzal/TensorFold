"""Gemma 4 SM70 Decoder rounds against a recording fake engine (no GPU): the last prompt chunk's result read in the
next round, the chunk-timing queue, the TTFT decomposition, the capacity readings, the drafting counters, the fill
bypass, the mode costs and run-ahead rounds (the fake stages them with the engine's own ``graphs.successor``)."""

import hashlib
from types import SimpleNamespace

import pytest
import torch

from tensorfold.cuda.geometry import UnitCosts, group_target, layer_groups
from tensorfold.cuda.streams import Stream
from tensorfold.families.gemma4.sm70 import engine as E
from tensorfold.families.gemma4.sm70.graphs import MODE_ROUND, buckets, successor, verify_rows
from tensorfold.families.gemma4.sm70.ops import OP_AHEAD, OP_BATCH, OP_FORWARD, OP_LAYERS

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
    """A round's compact packet: ``rows`` [(token, error)] as the host reads it, and the device tensor of one rank
    (value 1, or NaN for a failed row; the token as its column) the run-ahead successor reads."""

    def __init__(self, rows, bucket_rows=None):
        self.rows, self.shape = rows, (8, len(rows), 3)
        pad = (bucket_rows or len(rows)) - len(rows)
        self.tensor = torch.tensor([[[float("nan") if err else 1.0, float(tok or 0), 1.0 if err else 0.0]
                                     for tok, err in rows] + [[1.0, 0.0, 0.0]] * pad])

    def to(self, *_args, **_kw):                   # Decoder._landing's pinned copy
        return self


class Proposals:
    def __init__(self, rows):
        self.rows = rows
        self.tensor = torch.tensor([t for row in rows for t in row], dtype=torch.int64)

    def view(self, bucket, width):
        return self

    def tolist(self):
        return self.rows

    def to(self, *_args, **_kw):
        return self


class FakeEngine:
    """Records every operation the leader announces (what every rank runs, in order) and answers like the model
    ``target``: a prompt's last chunk returns its last-row logits, a batch its tokens (DFlash: the drafter proposes
    the target's token except at positions divisible by 5, so verify rows accept some drafts and reject others)."""

    prompt_rows, layer_count, block, streams, vocab, context_window = 64, L, BLOCK, STREAMS, 1000, 4096
    eos = ()
    round_rows = E.draft_rows(BLOCK, buckets(STREAMS))     # the bucket of 8 verifies 2 rows, narrower ones BLOCK (3)

    def __init__(self):
        self.head = object()
        self.ops, self.layer_marks, self.part, self.marks = [], None, None, [0.0, 0.0, 0.0]
        self.paused = None
        self.free = [5 << 30]
        self.last = {}              # per shape: (streams, entries, packet, proposals, draws): the device's last round
        self.ran = []               # every round's rows as the device ran them: (mode, bucket, entries)
        self.bad = set()            # (slot, position) of verify rows whose packet row fails (NaN)
        self.diverge = None         # a hook that alters a run-ahead round's staged anchors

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
            from tensorfold.families.gemma4.sm70.graphs import looks_up
            mode, bucket, count = a, b, c
            entries = [tuple(ids[3 * i:3 * i + 3]) for i in range(count)]
            rest, staged = list(ids[3 * count + d:]), None
            if looks_up(mode):                                          # lookup rows: n - 1 per entry
                k = verify_rows(self.round_rows, mode, bucket) - 1
                staged, rest = [rest[i * k:(i + 1) * k] for i in range(count)], rest[count * k:]
            return self._round(mode, bucket, entries, rest, staged)
        if op == OP_AHEAD:
            mode, bucket, k = a, b, c
            n = verify_rows(self.round_rows, mode, bucket)
            count, entries, packet, proposals, draws = self.last[(mode, bucket)]
            assert count == k
            counts, anchors = successor(packet.tensor, None if proposals is None else proposals.tensor, k, n,
                                        draws and (draws[2], draws[0]), self.vocab)
            if self.diverge is not None:
                anchors = self.diverge(anchors)
            entries = [(slot, pos + int(c), int(t)) for (slot, pos, _), c, t in zip(entries, counts, anchors)]
            out = self._round(mode, bucket, entries, ids)
            return (*out, (torch.tensor([e[1] for e in entries]), anchors))
        return None

    def _round(self, mode, bucket, entries, records, staged=None):
        """A batch over ``entries`` as the device runs it: verify rows' tokens (the drafter proposes the target's
        token except at positions divisible by 5; a lookup round verifies the ``staged`` rows instead), and the device
        draws of the segments in ``records`` (the target's token too; their packet rows hold token 1, which a
        successor reading them instead of the draws would take)."""
        n = verify_rows(self.round_rows, mode, bucket)
        self.ran.append((mode, bucket, entries))
        drawn = [records[i] for i in range(0, len(records), E.DRAW_RECORD)]
        rows, proposals, draw_rows = [], [], {}
        for g, (slot, pos, last) in enumerate(entries):
            inputs = [last]
            for r in range(n - 1):
                good = target(pos + r, inputs[-1])
                inputs.append(good if (pos + r) % 5 else good + 1)
            if staged is not None:
                inputs = [last] + staged[g]
            mine = [(target(pos + r, token), "nan" if (slot, pos + r) in self.bad else None)
                    for r, token in enumerate(inputs)]
            if g in drawn:
                draw_rows[g] = mine
                mine = [(1, err) for _, err in mine]
            rows += mine
            proposals.append(inputs[1:])
        proposals += [[0] * (n - 1)] * (bucket - len(entries))
        packet = Packet(rows, bucket * n)
        draws = None
        if drawn:
            got = [row for g in drawn for row in draw_rows[g]]
            draws = (torch.tensor([t for t, _ in got]), Packet(got),
                     torch.tensor([g * n + r for g in drawn for r in range(n)]))
        proposals = Proposals(proposals) if n > 1 and staged is None else None
        self.last[(mode, bucket)] = (len(entries), entries, packet, proposals, draws)
        return packet, proposals, None, True, draws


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
    d.tokens_per_round, d.serial_rounds, d.trace = {n: float(n) for n in set(d.e.round_rows.values())}, 0, {}
    d.costs = {(m, b): 10.0 for m in (1, 2, 3) for b in buckets(STREAMS)}
    d.depth_keys, d.decide_ms, d.lookup_buckets = {}, 0.0, frozenset()
    d.draft_counts = {"lookup_rounds": 0, "lookup_tokens": 0, "lookup_breaks": 0}
    d.inflight, d.split, d.finishing, d.round_ms = [], None, None, 20.0
    d.prompt_costs = UnitCosts(64, [40.0] * L)
    d.timing, d.timed, d.measuring = None, [], None          # measuring: the base revision's name (trace digest)
    d.memory_waits, d.device_free_min = 0, None
    d.draft_fill_bypass_width, d.draft_bypass_rounds = E.fill_bypass_width(), 0
    d.verify_rounds_by_active = [0] * (STREAMS + 1)
    d.accepted_by_active = [[]] + [[0] * d.e.round_rows[next(b for b in buckets(STREAMS) if b >= w)]
                                   for w in range(1, STREAMS + 1)]
    d.events, d.flip = [[Event(), Event(), Event()], [Event(), Event(), Event()]], 0
    d.keep_before = lambda s, start: d.e.ops.append(("keep_before", s.sid, start))
    d.keep_end = lambda s, logits: d.e.ops.append(("keep_end", s.sid, logits.token))
    return d


def stream(sid, n, count, *, drafts=True, emit=None, head=None, stop_eos=False):
    s = Stream([(sid * 13 + i) % 900 + 5 for i in range(n)], count, None, draft=drafts, stop_eos=stop_eos, emit=emit)
    s.sid = s.slot = sid
    s.st, s.pos = SimpleNamespace(capacity=0), 0
    s.head, s.keep_end, s.forced, s.constraint, s.history = head, True, None, None, None
    s.drafts, s.full, s.draw, s.greedy, s.acceptance = drafts, False, None, True, E.ACCEPT_PRIOR
    s.lookup, s.copied, s.proposal, s.staged, s.anchor = None, E.LOOKUP_PRIOR, (None, []), [], None
    return s


def serial(s, extra=0):
    """Its reply as serial steps of ``target`` would make it (``extra`` tokens past its count: the chain's rows a
    run-ahead round may compute after the reply ended)."""
    tokens, last = [], s.prompt[-1]
    for pos in range(len(s.prompt) - 1, len(s.prompt) - 1 + s.count + extra):
        last = target(pos, last)
        tokens.append(last)
    return tokens


def on_chain(d, everyone):
    """Every row the device ran for a stream is its serial chain's: the anchor at each segment's start is the chain's
    token there (run-ahead rows included, even past a reply that ended)."""
    chains = {s.sid: list(s.prompt) + serial(s, 2 * BLOCK) for s in everyone}
    for mode, _, entries in d.e.ran:
        for slot, start, anchor in entries:
            assert chains[slot][start] == anchor, (mode, slot, start)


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
    behaviour (no fill bypass, the last chunk's per-row prompt cost, no run-ahead)."""
    d = decoder(monkeypatch)
    if base:
        d.draft_fill_bypass_width = E.MAX_STREAMS + 1
        d.prompt_costs = LastChunk([40.0 / 64] * L)
        d.RUN_AHEAD = False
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
    assert sum(rounds) > 0 and rounds[0] == 0
    assert [len(h) for h in accepted[1:]] == [BLOCK] * 6 + [2] * 2   # widths 7-8: the bucket of 8 verifies 2 rows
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
                                 "bypass_rounds": d.draft_bypass_rounds,
                                 "lookup_rounds": 0, "lookup_tokens": 0, "lookup_breaks": 0}
    assert d.draft_bypass_rounds > 0                                  # the scenario's long prompts fill beside replies


# ------------------------------------------------------------------------------------------------- mode costs

def test_mode_costs_are_each_group_s_own_device_time(monkeypatch):
    """DeepSeek-V4.1 RoundCosts (D-ST10): a batch's DFlash and serial groups update their (mode, bucket) costs from
    their own CUDA events, and round_ms from the batch's first to last event; host time since launch (which would
    include a prompt group queued ahead) is not used."""
    from tensorfold.families.gemma4.sm70.graphs import MODE_SERIAL, depth_mode
    d = decoder(monkeypatch)
    d.costs[(depth_mode(2), 1)] = d.costs[(depth_mode(2), 2)] = 8.0  # shallower depths of buckets 1 and 2
    d.depth_keys = {b: [(MODE_ROUND, b), (depth_mode(2), b)] for b in (1, 2)}
    clock = iter(range(0, 10 ** 6, 1000))                           # 1,000 s between host readings
    monkeypatch.setattr(E, "time", SimpleNamespace(perf_counter=lambda: float(next(clock))))
    a, b = stream(0, 20, 9), stream(1, 20, 9, drafts=False)
    for s in (a, b):
        s.out = [7]
        d.streams[s.sid] = s
    d.events = [[Event(at=100.0), Event(at=130.0), Event(at=145.0)]] * 2
    d._launch([a, b], {})
    assert [g[0] for g in d.inflight] == [MODE_ROUND, MODE_SERIAL]
    d._collect()
    assert d.costs[(MODE_ROUND, 1)] == pytest.approx(0.9 * 10.0 + 0.1 * 30.0)
    assert d.costs[(MODE_SERIAL, 1)] == pytest.approx(0.9 * 10.0 + 0.1 * 15.0)
    # the untimed shallower depth of bucket 1 scales with the timed full depth; bucket 2's does not move
    assert d.costs[(depth_mode(2), 1)] == pytest.approx(8.0 * 12.0 / 10.0) and d.costs[(depth_mode(2), 2)] == 8.0
    assert d.round_ms == pytest.approx(0.8 * 20.0 + 0.2 * 45.0)


# ------------------------------------------------------------------------------------------------- fill bypass

def modes_of(d, sid, since=0):
    """The modes of the batches (host-staged or run-ahead) that carried stream ``sid``, in launch order."""
    return [mode for mode, _, entries in d.e.ran[since:] if sid in [slot for slot, _, _ in entries]]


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
        bypass, ran = d._fill_bypass(), len(d.e.ran)              # the state the round's first launch sees
        d.finish(d.round())
        seen += [(bypass, mode) for mode in modes_of(d, 0, ran)]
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


def test_draft_rows_by_bucket_width_and_their_override(monkeypatch):
    monkeypatch.delenv(E.DRAFT_ROWS_ENV, raising=False)
    widths = buckets(32)
    assert E.draft_rows(5, widths) == {w: 5 if w < 3 else 3 if w < 8 else 2 for w in widths}
    assert E.draft_rows(3, widths) == {w: 3 if w < 8 else 2 for w in widths}
    assert E.draft_rows(2, widths) == dict.fromkeys(widths, 2)
    monkeypatch.setenv(E.DRAFT_ROWS_ENV, "5,4,3")                    # the last entry for every wider bucket
    assert E.draft_rows(5, widths) == {w: {1: 5, 2: 4}.get(w, 3) for w in widths}
    for bad in ("", "1", "6", "3,", " 3", "3.0", ",".join(["3"] * 33)):
        monkeypatch.setenv(E.DRAFT_ROWS_ENV, bad)
        with pytest.raises(ValueError, match="from 2 to --draft-rows 5"):
            E.draft_rows(5, widths)


# ------------------------------------------------------------------------------------------------- run-ahead

def test_run_ahead_rounds_keep_every_row_on_its_serial_chain(monkeypatch):
    """The scenario (arrivals between rounds, a cancel mid-chunk, a client stop, an exact repeat, drafting and
    serial requests) with run-ahead: replies are the serial ones, every row the device ran (run-ahead rows staged by
    ``graphs.successor`` included) is on its stream's serial chain, and each stream's rounds start where they did
    with every round host-staged (a stream may have one more: its run-ahead round after it ended)."""
    d, everyone, cancel = scenario(monkeypatch)
    for s in everyone:
        if s is cancel:
            assert s.out == [] and s.done
        elif s.emit is not None:
            assert s.out == serial(s)[:7]
        else:
            assert s.out == serial(s), s.sid
    assert sum(op[0] == OP_AHEAD for op in d.e.ops) > 20
    on_chain(d, everyone)
    monkeypatch.setattr(E.Decoder, "RUN_AHEAD", False)
    ref, again, _ = scenario(monkeypatch)
    assert [s.out for s in again] == [s.out for s in everyone]
    assert not any(op[0] == OP_AHEAD for op in ref.e.ops)

    def starts(dec, sid):
        return [(mode, start) for mode, _, entries in dec.e.ran for slot, start, _ in entries if slot == sid]
    for s in everyone:
        mine, base = starts(d, s.sid), starts(ref, s.sid)
        assert mine[:len(base)] == base and len(mine) - len(base) <= 1, s.sid


def test_a_lone_stream_runs_ahead_until_its_count_could_end_it(monkeypatch):
    d = decoder(monkeypatch)
    s = stream(0, 20, 40)
    d.filling.append(s)
    while d.live():
        d.finish(d.round())
    kinds = [op[0] for op in d.e.ops if op[0] in (OP_BATCH, OP_AHEAD)]
    assert kinds[0] == OP_BATCH and set(kinds[1:]) == {OP_AHEAD}            # host-staged once, then on the device
    assert s.out == serial(s)
    # a round runs ahead only while the count cannot end the stream: every row inside its admitted capacity
    assert max(start for _, _, entries in d.e.ran for _, start, _ in entries) + BLOCK <= len(s.prompt) + s.count
    on_chain(d, [s])


def test_an_end_token_wastes_one_run_ahead_round_and_the_rest_continue(monkeypatch):
    a, b = stream(0, 20, 60, stop_eos=True), stream(1, 30, 60)
    eos = serial(a)[12]
    assert eos not in serial(a)[:12]
    d = decoder(monkeypatch)
    d.eos = (eos,)
    d.filling += [a, b]
    while d.live():
        d.finish(d.round())
    assert a.out == serial(a)[:13] and b.out == serial(b)
    rows_a = [start for _, _, entries in d.e.ran for slot, start, _ in entries if slot == 0]
    assert rows_a[-1] > len(a.prompt) + len(a.out) - 1                      # a run-ahead round past its reply
    assert rows_a[-1] + BLOCK - 1 < len(a.prompt) + a.count + BLOCK         # inside its admitted capacity
    on_chain(d, [a, b])


def test_a_yielded_stream_s_run_ahead_rows_are_skipped(monkeypatch):
    """Scheduler._yield finishes a decoding stream between rounds while its run-ahead round is in flight."""
    d = decoder(monkeypatch)
    a, b = stream(0, 20, 60), stream(1, 30, 60)
    d.filling += [a, b]
    while len(a.out) < 20:
        d.finish(d.round())
    assert d.inflight and any(op[0] == OP_AHEAD for op in d.e.ops[-3:])
    taken = list(a.out)
    d.finish([a])
    while d.live():
        d.finish(d.round())
    assert a.out == taken and b.out == serial(b)
    on_chain(d, [a, b])


def test_sampled_streams_run_ahead_on_their_device_draws(monkeypatch):
    """Device-drawn streams run ahead from their draws (their packet rows hold another token: a successor that read
    the greedy choice instead would diverge and fail the round)."""
    d = decoder(monkeypatch)
    a, b = stream(0, 20, 40), stream(1, 30, 40)
    for s in (a, b):
        s.full, s.greedy, s.draw = True, False, [E.DRAW_KEYED] + [0] * 9
    d.filling += [a, b]
    while d.live():
        d.finish(d.round())
    assert sum(op[0] == OP_AHEAD for op in d.e.ops) > 10
    assert a.out == serial(a) and b.out == serial(b)
    on_chain(d, [a, b])


def test_a_failed_row_fails_its_stream_alone_under_run_ahead(monkeypatch):
    d = decoder(monkeypatch)
    a, b = stream(0, 20, 40), stream(1, 30, 40)
    d.e.bad.add((0, 30))                                          # a NaN in a verify row of a's reply
    d.filling += [a, b]
    while d.live():
        d.finish(d.round())
    assert isinstance(a.error, ValueError) and 0 < len(a.out) < 40 and a.out == serial(a)[:len(a.out)]
    assert b.out == serial(b) and sum(op[0] == OP_AHEAD for op in d.e.ops) > 5


def test_a_divergent_run_ahead_round_fails_the_cohort(monkeypatch):
    d = decoder(monkeypatch)
    a = stream(0, 20, 40)
    d.filling.append(a)
    while not any(op[0] == OP_AHEAD for op in d.e.ops):
        d.finish(d.round())
    d.e.diverge = lambda anchors: anchors + 1
    with pytest.raises(RuntimeError, match="diverged"):
        while True:
            d.finish(d.round())
    assert d.broken is not None and d.drop() == [a]
    with pytest.raises(RuntimeError, match="out of step"):
        d.round()


def test_a_failed_run_ahead_launch_breaks_the_decoder(monkeypatch):
    d = decoder(monkeypatch)
    a = stream(0, 20, 40)
    d.filling.append(a)
    while not a.out:
        d.round()
    announce = d.e.announce

    def fail(op, *args, **kw):
        if op == OP_AHEAD:
            raise RuntimeError("pipe")
        return announce(op, *args, **kw)
    d.e.announce = fail
    with pytest.raises(RuntimeError, match="pipe"):
        d.round()
    assert d.broken is not None and d.drop() == [a]


def test_an_idle_fence_collects_an_orphan_run_ahead_round(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    a = stream(0, 20, 60, stop_eos=True)
    d = decoder(monkeypatch)
    d.eos = (serial(a)[12],)
    d.filling.append(a)
    while d.live():
        d.finish(d.round())
    assert d.idle() and d.inflight and d.inflight[0][3] != [None]     # its run-ahead round, never collected
    d.fence_idle()
    assert d.inflight == []


def test_what_does_not_run_ahead(monkeypatch):
    """A stream added, a stream decided on the host (complete rows), a count that could end it, a shape that gathers
    complete rows, or a mode change (a long fill starts) keep the next round host-staged."""
    from tensorfold.families.gemma4.sm70.graphs import MODE_SERIAL

    def ready(*streams):
        d = decoder(monkeypatch)
        for s in streams:
            s.out = [7]
            d.streams[s.sid] = s
        d._launch(list(streams), {})
        return d
    a, b = stream(0, 20, 40), stream(1, 20, 40)
    assert ready(a, b)._can_run_ahead()
    d = ready(a)
    d.streams[1] = b
    assert not d._can_run_ahead()                                  # b joined after the launch
    d = ready(a, b)
    b.full = True
    assert not d._can_run_ahead()                                  # b's token needs its complete row
    b.full, a.count = False, 1 + BLOCK
    assert not d._can_run_ahead()                                  # a's count could end it this round
    a.count = 40
    c = stream(2, 20, 40, drafts=False)
    d = ready(c)
    assert d.inflight[0][0] == MODE_SERIAL and not d._can_run_ahead()   # one tile of serial rows: gathered whole
    d = ready(a, b)
    d.split = (stream(3, 300, 2), None, [])
    d.filling = [d.split[0]]
    serial_rounds, bypassed = d.serial_rounds, d.draft_bypass_rounds
    assert not d._can_run_ahead()                                  # the fill bypass makes the next round serial
    assert (d.serial_rounds, d.draft_bypass_rounds) == (serial_rounds, bypassed)   # asking commits nothing


def test_successor_is_the_host_acceptance():
    """``graphs.successor`` against ``accepted_prefix`` (no room or end cut) over every 3-row verify of a small
    alphabet, with the greedy rule over two ranks' packets and device draws replacing some rows."""
    import itertools

    from tensorfold.engine.draft_acceptance import accepted_prefix
    n = 3
    cases = list(itertools.product(range(3), repeat=2 * n - 1))
    k = len(cases)
    tokens = torch.tensor([c[:n] for c in cases]).reshape(-1)
    proposals = torch.tensor([c[n:] for c in cases]).reshape(-1)
    compact = torch.zeros((2, k * n + 6, 3))                        # padding rows past k segments
    compact[0, :k * n, 0], compact[1, :k * n, 0] = 1.0, 1.0         # a tie: the first rank's column wins
    compact[0, :k * n, 1], compact[1, :k * n, 1] = tokens.float(), 7.0
    counts, anchors = successor(compact, proposals, k, n)
    for i, c in enumerate(cases):
        chosen = accepted_prefix(list(c[:n]), [9, *c[n:]], 99, ())
        assert (counts[i].item(), anchors[i].item()) == (len(chosen), chosen[-1])
    compact[1, :k * n, 0] = 2.0                                     # the second rank holds every maximum
    counts, anchors = successor(compact, proposals, k, n)
    assert counts.tolist() == [1] * k and anchors.tolist() == [7] * k
    index = torch.tensor([0, 1, 2, 5])                              # draws: segment 0, and segment 1's last row
    drawn = torch.tensor([4, 5, -1, 10 ** 9])                       # out of range draws (failed rows) embed 0
    compact[1, :k * n, 0] = 0.0
    counts, anchors = successor(compact, proposals, k, n, (index, drawn), vocab=6)
    assert (counts[0].item(), anchors[0].item()) == (1, 4)         # 4 != the first proposal: the first row's draw
    assert anchors[1].item() == accepted_prefix([0, 0, 0], [9, 0, 0], 99, ())[-1] == 0
    single, last = successor(compact[:, :4], None, 4, 1)
    assert single.tolist() == [1] * 4 and last.tolist() == tokens[:4].tolist()


@pytest.mark.parametrize("n,heads", [(BLOCK, (2, 4)), (1, (2,))])
def test_advance_stages_the_host_s_next_round(n, heads):
    """``Shape.advance`` writes the device tables the host's ``stage`` would write for the next round (positions
    moved on by each segment's accepted count, the decided anchor), the rest untouched."""
    from tensorfold.families.gemma4.sm70.graphs import Shape
    from tensorfold.families.gemma4.sm70.target import Layout
    count, k = 4, 3
    slots, starts = [5, 2, 9, 0], [40, 17, 300, 0]
    mask = 77

    def staged(positions, anchors):
        lay = Layout("cpu", n, count, heads)
        ids = [mask] * (n * count)
        ids[0::n] = anchors
        lay.stage(slots, positions, ids)
        lay.upload()
        return lay
    shape = object.__new__(Shape)
    shape.n, shape.count = n, count
    shape.lay = staged(starts, [11, 12, 13, 0])
    tokens = [[21, 22, 23], [31, 32, 33], [41, 42, 43]][:k]
    proposals = [[21, 22], [31, 99], [98, 42]] if n > 1 else None
    compact = torch.zeros((1, count * n, 3))
    compact[0, :k * n, 0] = 1.0
    compact[0, :k * n, 1] = torch.tensor([t for row in tokens for t in row[:n]], dtype=torch.float32)
    flat = None if proposals is None else torch.tensor([p for row in proposals for p in row] + [0] * (n - 1))
    new, anchors = shape.advance(k, compact, flat)
    counts = [3, 2, 1] if n > 1 else [1, 1, 1]
    want = [a + c for a, c in zip(starts[:k], counts)]
    assert new.tolist() == want and anchors.tolist() == [tokens[g][counts[g] - 1] for g in range(k)]
    assert torch.equal(shape.lay.dev, staged(want + starts[k:], anchors.tolist() + [0]).dev)


def test_an_ahead_without_its_previous_round_is_refused():
    engine = object.__new__(E.Gemma4SM70Engine)
    engine.shapes = {(MODE_ROUND, 2): SimpleNamespace(gather_all=False)}
    engine.last = {}
    with pytest.raises(RuntimeError, match="previous round of the same rows"):
        engine._run(OP_AHEAD, MODE_ROUND, 2, 2, 0, [])
    engine.last[(MODE_ROUND, 2)] = (1, None, None, None)                # another stream count
    with pytest.raises(RuntimeError, match="previous round of the same rows"):
        engine._run(OP_AHEAD, MODE_ROUND, 2, 2, 0, [])
    from tensorfold.families.gemma4.sm70.graphs import lookup_mode
    engine.shapes[(lookup_mode(8), 2)] = SimpleNamespace(gather_all=False)   # host-staged rows, split attention
    engine.last[(lookup_mode(8), 2)] = (2, None, None, None)
    with pytest.raises(RuntimeError, match="previous round of the same rows"):
        engine._run(OP_AHEAD, lookup_mode(8), 2, 2, 0, [])


def test_adaptive_depth_takes_the_round_of_more_expected_tokens_per_ms(monkeypatch):
    """With short rounds (one verify row fewer) the decoder picks the depth whose expected tokens per measured ms
    are higher from each stream's draft acceptance, learns that acceptance from its rounds (switching depth as it
    does), and every reply and every row the device ran stays on the serial chain."""
    from tensorfold.families.gemma4.sm70.graphs import depth_mode
    MODE_SHORT = depth_mode(2)                                       # the rig's 3-row buckets, one row fewer
    d = decoder(monkeypatch)
    for b in buckets(STREAMS):
        if d.e.round_rows[b] >= 3:
            d.costs[(MODE_SHORT, b)] = 10.0
    sure, unsure = stream(0, 20, 0), stream(1, 20, 0)
    sure.acceptance, unsure.acceptance = (9.0, 1.0), (1.0, 9.0)
    # equal costs: three rows always expect more tokens; a cheaper short round wins once acceptance is low
    assert d._depth([unsure], 1) == MODE_ROUND
    d.costs[(MODE_SHORT, 1)] = 8.0
    assert d._depth([sure], 1) == MODE_ROUND and d._depth([unsure], 1) == MODE_SHORT
    assert d._depth([sure, unsure], 2) == MODE_ROUND                 # bucket 2 costs equal
    # the rig's drafter proposes the target's token except at positions divisible by 5: acceptance about 3/4
    d.costs[(MODE_SHORT, 1)] = 7.5                                   # 2.21/10 vs 1.75/7.5: three rows
    s = stream(2, 20, 60)
    s.acceptance = (1.0, 9.0)                                        # starts short, learns, deepens
    d.filling.append(s)
    while d.live():
        d.finish(d.round())
    modes = modes_of(d, 2)
    assert modes[0] == MODE_SHORT and modes[-1] == MODE_ROUND and set(modes) == {MODE_SHORT, MODE_ROUND}
    kept, missed = s.acceptance
    assert 0.6 < kept / (kept + missed) < 0.9
    assert s.out == serial(s)
    on_chain(d, [s])


def test_adaptive_depth_chooses_among_every_shallower_depth(monkeypatch):
    """A bucket of several shallower depths takes the one of most expected tokens per ms (the deeper on a tie)."""
    from tensorfold.families.gemma4.sm70.graphs import MODE_SERIAL, depth_mode, drafts
    d = decoder(monkeypatch)
    monkeypatch.setattr(d.e, "round_rows", {1: 6})
    d.costs.update({(MODE_ROUND, 1): 10.0, (depth_mode(3), 1): 7.0, (depth_mode(4), 1): 8.0,
                    (depth_mode(5), 1): 9.0})
    rated = lambda a: SimpleNamespace(acceptance=(a, 1.0 - a))
    # a 0.9: 1 + .9 + ... expects 4.69 tokens at 6 rows (0.469/ms) against 3.44/8 and 4.10/9: the deepest
    assert d._depth([rated(0.9)], 1) == MODE_ROUND
    # a 0.5: 1.75/7 = 0.250/ms at 3 rows beats 1.875/8, 1.94/9 and 1.97/10
    assert d._depth([rated(0.5)], 1) == depth_mode(3)
    # a 0.75: 2.73/8 = 0.342 at 4 rows beats 2.31/7 = 0.330 and 3.05/9 = 0.339
    assert d._depth([rated(0.75)], 1) == depth_mode(4)
    # a 0.8: 3.36/9 = 0.374 at 5 rows beats 2.95/8 = 0.369 at 4; a run-ahead at 4 rows keeps 4 rows while the gain
    # does not pay the host decision switching would expose (3.36/9.5 = 0.354)
    assert d._depth([rated(0.8)], 1) == depth_mode(5)
    d.decide_ms = 0.5
    assert d._depth([rated(0.8)], 1, current=depth_mode(4)) == depth_mode(4)
    assert d._depth([rated(0.8)], 1, current=depth_mode(5)) == depth_mode(5)
    # every draft kept and costs proportional to rows: every depth ties at 0.5 tokens per ms, and the deepest wins
    d.decide_ms = 0.0
    d.costs.update({(MODE_ROUND, 1): 12.0, (depth_mode(3), 1): 6.0, (depth_mode(4), 1): 8.0,
                    (depth_mode(5), 1): 10.0})
    assert d._depth([rated(1.0)], 1) == MODE_ROUND
    assert [verify_rows({1: 6}, m, 1) for m in (MODE_ROUND, depth_mode(3), MODE_SERIAL)] == [6, 3, 1]
    assert drafts(depth_mode(3)) and drafts(MODE_ROUND) and not drafts(MODE_SERIAL)


def test_copy_lookup_proposes_what_followed_the_last_match():
    from tensorfold.families.gemma4.sm70.lookup import CopyLookup
    ix = CopyLookup([1, 2, 3, 4, 5, 6, 7, 2, 3], match=2)
    assert ix.propose(3) == [4, 5, 6]                                # after the earlier (2, 3)
    ix.extend([4, 9, 2, 3])
    assert ix.propose(4) == [4, 9, 2, 3]                             # the most recent earlier occurrence
    assert ix.propose(0) == [] and CopyLookup([1, 2, 3], match=2).propose(4) == []
    run = CopyLookup([5] * 4, match=3)
    assert run.propose(5) == [5]                                     # what followed, up to the context's end
    ix.extend(list(range(100, 300)))                                 # growth keeps the context
    assert ix.n == 13 + 200 and ix.propose(2) == []


def test_lookup_rounds_verify_copy_proposals_and_keep_the_serial_reply(monkeypatch):
    """A reply that repeats its prompt: the copy acceptance learned from DFlash rounds makes lookup rounds win
    (their rows fit the stream's capacity), each verifies the staged copy rows, and the reply and every row the
    device ran stay on the serial chain."""
    import sys

    from tensorfold.families.gemma4.sm70.graphs import looks_up, lookup_mode
    module = sys.modules[__name__]
    monkeypatch.setattr(module, "target", lambda pos, token: (token * 7 + 3) % 61)   # no position: a cycle
    d = decoder(monkeypatch)
    for rows in E.LOOKUP_ROWS:
        d.costs[(lookup_mode(rows), 1)] = 12.0
    d.lookup_buckets = frozenset({1})
    cycle = [5]
    for _ in range(60):
        cycle.append(module.target(0, cycle[-1]))
    s = Stream(cycle * 3, 90, None)
    s.sid = s.slot = 0
    s.st, s.pos = SimpleNamespace(capacity=0), 0
    s.head, s.keep_end, s.forced, s.constraint, s.history = None, True, None, None, None
    s.drafts, s.full, s.draw, s.greedy, s.acceptance = True, False, None, True, E.ACCEPT_PRIOR
    s.lookup, s.copied, s.proposal, s.staged, s.anchor = None, E.LOOKUP_PRIOR, (None, []), [], None
    d.filling.append(s)
    while d.live():
        d.finish(d.round())
    modes = modes_of(d, 0)
    assert any(looks_up(m) for m in modes) and d.draft_counts["lookup_rounds"] > 0
    kept, missed = s.copied
    assert kept / (kept + missed) > 0.9                              # the copy proposals were the chain
    assert s.out == serial(s)
    on_chain(d, [s])
    assert all(len(entry) == 3 for _, _, entries in d.e.ran for entry in entries)


def test_copy_proposals_of_a_media_prompt_hold_only_its_own_tokens():
    """A media prompt's visual block carries cache ids >= the vocabulary (``_media_key``), which no decode row can
    embed: a reply repeating the text before the block is proposed the block's placeholder tokens instead."""
    vocab, image = 100, 7
    own = [1, 2, 3, 4, 5, image, image, image, 9]
    s = SimpleNamespace(prompt=own[:5] + [vocab + 11, vocab + 12, vocab + 13] + own[8:], token_ids=tuple(own),
                        vision=object(), out=[1, 2, 3, 4], lookup=None, proposal=(None, []))
    d = object.__new__(E.Decoder)
    d._propose(s, [5])
    assert s.proposal == (len(own) + 4, [image, image, image, 9, 1, 2, 3, 4, 5])


def test_lookup_round_wins_only_when_no_stream_is_slower(monkeypatch):
    """A lookup round needs more expected tokens per ms in total and at least each stream's DFlash pace: a stream
    without a copy run sharing the round with one keeps its DFlash round."""
    from tensorfold.families.gemma4.sm70.graphs import lookup_mode
    d = decoder(monkeypatch)
    monkeypatch.setattr(d.e, "round_rows", {2: 3})
    d.costs.update({(MODE_ROUND, 2): 10.0, (lookup_mode(8), 2): 12.0})
    copying = lambda c, n: SimpleNamespace(acceptance=(0.5, 0.5), copied=(c, 1.0 - c), proposal=(10, [7] * n),
                                           prompt=[0] * 8, count=100, anchor=10)
    # DFlash: 1.75 tokens each per 10 ms (0.175/ms); copy at 0.9 with 7 proposals: 5.70 per 12 ms (0.475/ms) each
    assert d._depth([copying(0.9, 7), copying(0.9, 7)], 2) == lookup_mode(8)
    # one stream without proposals would get 1/12 = 0.083/ms < 0.175: the total (0.558 > 0.35) does not decide
    assert d._depth([copying(0.9, 7), copying(0.9, 0)], 2) == MODE_ROUND
    # three proposals: 3.44 per 12 ms (0.287/ms) wins a host-staged round; a run-ahead check counts only the one the
    # DFlash round in flight leaves (3 - 1.75 expected tokens): 1.9/12 = 0.158 < 0.175 keeps the run-ahead
    assert d._depth([copying(0.9, 3), copying(0.9, 3)], 2) == lookup_mode(8)
    assert d._depth([copying(0.9, 3), copying(0.9, 3)], 2, current=MODE_ROUND) == MODE_ROUND
    # a proposal made at an earlier anchor counts as full (``_launch`` then makes it current and decides again)
    stale = copying(0.9, 0)
    stale.anchor = 12
    assert d._depth([copying(0.9, 7), stale], 2) == lookup_mode(8)
    # rows past the stream's capacity (prompt + count + block) rule the lookup round out
    tight = copying(0.9, 7)
    tight.count = 10 + 8 - 8 - d.e.block - 1
    assert d._depth([copying(0.9, 7), tight], 2) == MODE_ROUND


def test_split_layout_attends_in_one_tile_parts():
    """A split layout of 16 rows a segment (two heads) attends as two 8-row parts of one tile each, at the segment's
    slot and consecutive positions; unsplit and narrow layouts keep one entry a segment."""
    import torch

    from tensorfold.families.gemma4.sm70.target import Layout
    lay = Layout(torch.device("cpu"), 16, 2, (2, 4), split=True)
    lay.stage([5, 9], [100, 300], [0] * 32)
    lay.upload()
    assert lay.parts == {2: 2, 4: 4} and lay.small == {2: True, 4: True} and lay.tiles == {2: 4, 4: 8}
    seg = lay.seg(2)
    assert seg[0, :4].tolist() == [5, 5, 9, 9] and seg[1, :4].tolist() == [100, 108, 300, 308]
    assert seg[2, :4].tolist() == [8] * 4 and seg[3, :4].tolist() == [0, 8, 16, 24]
    assert seg[4, :4].tolist() == [0, 1, 2, 3] and seg[5, :4].tolist() == [0] * 4
    assert lay.seg(4)[1, :8].tolist() == [100, 104, 108, 112, 300, 304, 308, 312]
    assert lay.row_pos.tolist()[:3] == [100, 101, 102] and lay.row_slot.tolist()[16] == 9
    whole = Layout(torch.device("cpu"), 16, 1, (2,))
    assert whole.parts == {2: 1} and not whole.small[2] and whole.tiles == {2: 2}
    narrow = Layout(torch.device("cpu"), 6, 3, (2,), split=True)
    assert narrow.parts == {2: 1} and narrow.small[2] and narrow.tiles == {2: 3}
