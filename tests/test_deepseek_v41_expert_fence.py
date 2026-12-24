"""DeepSeek-V4.1 live expert rebalance at a round boundary, on CPU: the decoder's fence (the work in flight finishes,
none starts, the live streams continue afterwards exactly where they paused), the engine's maintenance state
machine (hold admissions, fence, apply, resume; superseded, closing, idle), the scheduler around it (a running
request survives the rebalance, a queued one is admitted after it, a client leaving during the hold), the apply's
kept-captures path and the developer test trigger."""

import threading
from types import SimpleNamespace

import pytest

from tests.test_cuda_scheduler_maintenance import Decoder as _SchedulerDecoder
from tests.test_cuda_scheduler_maintenance import finished, scheduler, submit, wait

torch = pytest.importorskip("torch")


# ------------------------------------------------------------------------------------------- the real Decoder
def _fenceable(monkeypatch):
    """The real Decoder over ``test_deepseek_v41_sched``'s modelled GPU timeline; its launches are recorded as
    (kind, entries)."""
    from tests.test_deepseek_v41_sched import _timeline_decoder

    d, clock = _timeline_decoder(monkeypatch, lambda rows: 10.0 * rows / 1024)
    d.e.parts, d.e.target = {}, SimpleNamespace(device="gpu")
    monkeypatch.setattr(torch.cuda, "current_stream",
                        lambda device: SimpleNamespace(synchronize=lambda: setattr(clock, "now", max(clock.now,
                                                                                                    clock.gpu))))
    launches = []
    step, announce = d.e.step, d.e.announce

    def recorded_step(entries, ids, logits_rows, flags=0, *, sample=None):
        from tensorfold.families.deepseek_v4.cuda import engine as E
        launches.append(("decode" if flags & E.F_COMPACT else "chunk", list(entries)))
        return step(entries, ids, logits_rows, flags, sample=sample)

    def recorded_announce(op, stop, *rest):
        launches.append(("group", stop))
        return announce(op, stop, *rest)

    d.e.step, d.e.announce = recorded_step, recorded_announce
    return d, clock, launches


def test_a_fence_finishes_the_work_in_flight_starts_none_and_the_streams_continue(monkeypatch):
    from tests.test_deepseek_v41_sched import _Stream

    d, clock, launches = _fenceable(monkeypatch)
    decoding = _Stream(0, 64, 30, clock)
    d.filling.append(decoding)
    while not decoding.out:
        d.round()
    filling = _Stream(1, 4096, 3, clock)                  # one 4096-row chunk, run in groups while 0 decodes
    d.filling.append(filling)
    while not d.paused:
        d.round()
    assert d.inflight is not None and not d.quiescent()
    tokens, launched = len(decoding.out), len(launches)

    d.fencing = True
    assert d.round() == []
    fenced = launches[launched:]
    assert all(kind == "group" for kind, _ in fenced)     # the paused chunk's remaining units, no decode batch
    assert fenced and fenced[-1][1] == d.e.units          # ... run to its end
    assert d.quiescent() and not d.paused and d.finishing is None and d.e.layer_marks is None
    assert len(decoding.out) == tokens + 1                # the batch in flight was decided and delivered
    assert filling.pos == len(filling.prompt) and filling.sid in d.streams and len(filling.out) == 1
    assert d.round() == [] and len(launches) == launched + len(fenced)     # still fenced: nothing starts

    d.fencing = False
    while d.live():
        for s in d.round():
            d.streams.pop(s.sid, None)
    assert decoding.out == [7] * decoding.count and filling.out == [7] * filling.count
    # every decode row of stream 0 one position past the last: none skipped or repeated across the fence
    rows = [position for kind, entries in launches if kind == "decode" for slot, position, _ in entries if slot == 0]
    assert rows == list(range(rows[0], rows[0] + len(rows)))


def test_a_fence_finishes_every_paused_chunk(monkeypatch):
    from tests.test_deepseek_v41_sched import _Stream

    d, clock, launches = _fenceable(monkeypatch)
    prompts = [_Stream(i, 8192 >> i, 2, clock) for i in range(3)]        # each passes the one before it
    for s in prompts:
        d.filling.append(s)
        d.round()
    assert set(d.paused) == {0, 1, 2} and not d.quiescent()
    launched = len(launches)
    d.fencing = True
    assert d.round() == []
    assert launches[launched:] and all(kind == "group" for kind, _ in launches[launched:])
    assert d.quiescent() and not d.paused and not d.e.chunks
    assert [len(s.out) for s in prompts] == [1, 1, 1]                    # their results were read
    d.fencing = False
    while d.live():
        for s in d.round():
            d.streams.pop(s.sid, None)
    assert all(s.done for s in prompts)


def test_a_stream_cancelled_while_fenced_leaves_and_the_others_continue(monkeypatch):
    from tests.test_deepseek_v41_sched import _Stream

    d, clock, _launches = _fenceable(monkeypatch)
    decoding = _Stream(0, 64, 12, clock)
    d.filling.append(decoding)
    while not decoding.out:
        d.round()
    waiting = _Stream(1, 64, 4, clock)                    # admitted, not yet filled: cancelled during the hold
    d.filling.append(waiting)
    d.fencing = True
    d.round()
    assert d.quiescent()
    assert d.cancel([waiting]) == [waiting] and waiting not in d.filling
    d.fencing = False
    while d.live():
        for s in d.round():
            d.streams.pop(s.sid, None)
    assert decoding.out == [7] * decoding.count and waiting.out == []


def test_a_dspark_fence_settles_the_vector_in_flight_first(monkeypatch):
    from tensorfold.families.deepseek_v4.cuda.engine import Decoder, FixedDraftDecoder

    d = object.__new__(FixedDraftDecoder)
    order = []
    d.vector = object()

    def settle():
        order.append("settle")
        d.vector = None
        return ["vector lane"]

    d._settle = settle
    monkeypatch.setattr(Decoder, "fence", lambda self: order.append("fence") or ["batch"])
    monkeypatch.setattr(Decoder, "quiescent", lambda self: True)
    assert not d.quiescent()                              # a run-ahead vector is device work in flight
    d.fencing = True
    assert d.round() == ["vector lane", "batch"] and order == ["settle", "fence"]
    assert d.quiescent()


# ------------------------------------------------------------------------------------------- engine maintenance
class _Live:
    def __init__(self, on_apply=None):
        self.epoch, self.placement, self.timing, self.applied = 0, "P0", (0.2, None), []
        self.on_apply = on_apply

    def apply(self, plan, *, expected_epoch, history):
        assert expected_epoch == self.epoch and plan.current == self.placement
        if self.on_apply is not None:
            self.on_apply()
        self.applied.append(plan.proposed)
        self.epoch, self.placement = self.epoch + 1, plan.proposed
        return True


def _engine(decoder, live=None):
    from tensorfold.families.deepseek_v4.cuda.engine import DS41Engine

    engine = object.__new__(DS41Engine)
    engine.decoder, engine.expert_live = decoder, live or _Live()
    engine._expert_proposal_lock = threading.Lock()
    engine._expert_proposal = engine._expert_refused = engine._expert_held_at = None
    engine._expert_events = dict.fromkeys(("proposed", "committed", "refused", "superseded", "startup_committed"), 0)
    engine.expert_observer = SimpleNamespace(pause_for_placement=lambda: decoder.log.append("pause"),
                                             resume_after_placement=lambda: decoder.log.append("resume"),
                                             history=object())
    engine._closed = False
    return engine


def _plan(current="P0", proposed="P1"):
    return SimpleNamespace(current=current, proposed=proposed, rounds=((1,),))


class _Quiet:
    """A decoder surface for the maintenance alone: ``busy`` is device work in flight."""

    def __init__(self, live=2, busy=True):
        self.fencing, self.busy, self.streams, self.log = False, busy, list(range(live)), []

    def quiescent(self):
        return not self.busy

    def live(self):
        return len(self.streams)

    def drain_idle_work(self, purpose, *, live=False):
        assert purpose == "expert placement" and not self.fencing
        assert self.quiescent() if live else not self.streams
        self.log.append(("drain", live))


def test_maintenance_fences_then_applies_with_the_streams_live(capsys):
    decoder = _Quiet()
    engine = _engine(decoder)
    assert engine._expert_maintenance(False, 2) is False              # nothing pending
    engine._expert_proposal = (0, _plan())
    assert engine._expert_maintenance(False, 2) is True and decoder.fencing
    held = engine._expert_held_at
    assert engine._expert_maintenance(False, 2) is True and engine._expert_held_at == held
    decoder.busy = False                                               # the fence round ran
    assert engine._expert_maintenance(False, 2) is False
    assert not decoder.fencing and engine._expert_proposal is None
    assert decoder.log == [("drain", True), "pause", "resume"] and engine.expert_live.applied == ["P1"]
    assert engine._expert_events["committed"] == 1
    out = capsys.readouterr().out
    assert "epoch 1 committed" in out and "captures kept" in out and "2 live requests resume" in out


def test_maintenance_applies_at_once_when_nothing_is_in_flight_or_idle():
    decoder = _Quiet(busy=False)                                       # e.g. a DSpark vector collected in-round
    engine = _engine(decoder)
    engine._expert_proposal = (0, _plan())
    assert engine._expert_maintenance(False, 2) is False and decoder.log[0] == ("drain", True)
    idle = _Quiet(live=0, busy=True)                                   # an EOS-orphaned successor: the idle drain
    engine = _engine(idle)
    engine._expert_proposal = (0, _plan())
    assert engine._expert_maintenance(False, 0) is False and idle.log[0] == ("drain", False)
    assert not idle.fencing


def test_closing_or_a_superseded_proposal_ends_the_fence():
    decoder = _Quiet()
    engine = _engine(decoder)
    engine._expert_proposal = (0, _plan())
    assert engine._expert_maintenance(False, 2) is True and decoder.fencing
    assert engine._expert_maintenance(True, 2) is False
    assert not decoder.fencing and engine._expert_proposal is None and decoder.log == []

    engine._expert_proposal = (0, _plan(current="older"))
    assert engine._expert_maintenance(False, 2) is True and decoder.fencing
    decoder.busy = False
    assert engine._expert_maintenance(False, 2) is False
    assert not decoder.fencing and engine._expert_events["superseded"] == 1 and decoder.log == []


# ------------------------------------------------------------------------------------------- with the scheduler
class _Decoder(_SchedulerDecoder):
    """The scheduler test decoder with a DS41-shaped round: a round delivers the token decided by the batch in
    flight and launches the next one; a fence round delivers it and launches nothing."""

    fencing = False

    def __init__(self):
        super().__init__()
        self.inflight, self.log = None, []

    def admit(self, stream):
        super().admit(stream)
        self.log.append(("admit", stream.sid))

    def quiescent(self):
        return self.inflight is None

    def _deliver(self):
        for sid in self.inflight or ():
            stream = self.streams.get(sid)
            if stream is not None and not stream.done:
                stream.take([stream.prompt[0] + 10])
        self.inflight = None

    def round(self):
        if self.streams:
            self.first_round.set()
            wait(self.allow_rounds)
        self._deliver()
        if self.fencing:
            self.log.append("fence")
        else:
            self.inflight = [sid for sid, stream in self.streams.items() if not stream.done] or None
            if self.inflight:
                self.log.append("launch")
        return [stream for stream in self.streams.values() if stream.done]

    def finish(self, streams):
        super().finish(streams)
        if not self.streams:
            self.inflight = None

    def drain_idle_work(self, purpose, *, live=False):
        assert self.quiescent() and not self.fencing
        assert live == bool(self.streams)
        self.log.append(("drain", live))


@pytest.mark.parametrize("policy", ["legacy", "fifo"])
def test_a_running_request_survives_a_rebalance_and_a_queued_one_follows_it(policy, monkeypatch):
    decoder = _Decoder()
    applied = threading.Event()
    seen = {}

    def on_apply():
        seen.update(live=decoder.live(), inflight=decoder.inflight, out=len(decoder.streams[1].out),
                    log=list(decoder.log))
        decoder.log.append("apply")
        applied.set()

    engine = _engine(decoder, _Live(on_apply))
    owner, events = scheduler(policy, decoder, engine._expert_maintenance, monkeypatch)
    engine.scheduler = owner
    try:
        running = submit(owner, events, 1, count=40)
        wait(decoder.first_round)                         # its first round is running
        engine._publish_expert_proposal((0, _plan()))
        queued = submit(owner, events, 3, count=2)
        decoder.allow_rounds.set()
        wait(applied)
        assert seen["live"] == 1 and seen["inflight"] is None and 0 < seen["out"] < 40
        assert seen["log"][-3:] == ["fence", ("drain", True), "pause"] and ("admit", 3) not in seen["log"]
        finished(running)
        finished(queued)
        assert running.output == [11] * 40 and queued.output == [13] * 2
        log = decoder.log
        assert log.index("apply") < log.index(("admit", 3))
        assert log.count("fence") == 1 and log[log.index("fence") + 1:log.index("apply")] == [("drain", True), "pause"]
        assert engine._expert_events == {"proposed": 1, "committed": 1, "refused": 0, "superseded": 0,
                                         "startup_committed": 0}
        assert not decoder.fencing
    finally:
        decoder.allow_rounds.set()
        owner.close()


def test_a_client_leaving_during_the_hold_ends_its_request_and_admission_resumes(monkeypatch):
    decoder = _Decoder()
    applied = threading.Event()

    def on_apply():
        decoder.streams[1].cancel.set()                   # the client leaves while the placement applies
        applied.set()

    engine = _engine(decoder, _Live(on_apply))
    owner, events = scheduler("legacy", decoder, engine._expert_maintenance, monkeypatch)
    engine.scheduler = owner
    try:
        running = submit(owner, events, 1, count=40)
        wait(decoder.first_round)
        engine._publish_expert_proposal((0, _plan()))
        queued = submit(owner, events, 3, count=2)
        decoder.allow_rounds.set()
        wait(applied)
        finished(running)
        finished(queued)
        assert len(running.output) < 40 and queued.output == [13] * 2
        assert decoder.streams == {} and not decoder.fencing
    finally:
        decoder.allow_rounds.set()
        owner.close()


# ------------------------------------------------------------------------------------------- apply: captures
@pytest.mark.parametrize("combine", (False, True))
def test_live_placements_keep_the_captures_unless_the_combine_path_changes(monkeypatch, combine):
    from tensorfold.families.deepseek_v4.cuda.expert_live import LiveExpertPlacement
    from tensorfold.families.deepseek_v4.cuda.expert_rebalance_wire import placement_digest
    from tensorfold.families.deepseek_v4.cuda.expert_transfer import local_expert_layout, plan_expert_transfers

    monkeypatch.setattr(torch.cuda, "current_stream", lambda _device: SimpleNamespace(synchronize=lambda: None))
    group = 192                                                            # 384 experts, ETP4: two groups
    canonical = tuple(range(2 * group))
    rest = (canonical,) * 38

    def swapped(row, *pairs):
        row = list(row)
        for a, b in pairs:
            row[a], row[b] = row[b], row[a]
        return tuple(row)

    first = (swapped(canonical, (0, group)), canonical, *rest)              # layer 0 leaves its canonical groups
    second = (swapped(first[0], (1, group + 1)), canonical, *rest)
    within = (second[0], swapped(canonical, (0, 1)), *rest)                 # layer 1 changes inside group 0 only
    restored = (canonical, canonical, *rest)                                # canonical again: its map stays
    for rank in (0, 5):                                                     # ETP4: groups 0 and 1
        def route_map(row, owner=rank // 4):
            return local_expert_layout(row, owner=owner, group_slots=group, canonical_map=True)[1]

        layers = [SimpleNamespace(expert_to_local=torch.tensor(route_map(canonical), dtype=torch.int32),
                                  expert_groups_changed=False) for _ in range(40)]
        maps = [layer.expert_to_local for layer in layers]
        actions = []
        engine = SimpleNamespace(rank=rank, expert_tensor_parallel_size=4, graphs="startup",
                                 _experimental_w576_fp32=combine,
                                 w=SimpleNamespace(group=rank // 4, layers=layers, expert_copies=0),
                                 comm=SimpleNamespace(device="cpu", check=lambda: None, barrier=lambda: None))

        def capture(engine=engine, actions=actions):
            assert engine.graphs is None
            actions.append("capture")
            engine.graphs = "recaptured"

        engine.recapture_expert_graphs = capture
        live = LiveExpertPlacement(engine, epoch=0, placement=(canonical,) * 40, operation=33)
        for epoch, proposed in enumerate((first, second, within, restored), 1):
            plan = plan_expert_transfers(live.placement, proposed, etp=4)
            actions.append("move")
            live._apply_prepared(SimpleNamespace(
                plan=plan, movement=SimpleNamespace(enqueue=lambda: None),
                transaction=SimpleNamespace(target_epoch=epoch, target_digest=placement_digest(proposed, etp=4))))
            assert live.placement == proposed
            assert (live.timing[1] is not None) == (combine and epoch in (1, 4))
            for layer, before, row in zip(layers, maps, proposed, strict=True):
                assert layer.expert_to_local is before                      # rewritten in place, never replaced
                assert layer.expert_to_local.tolist() == route_map(row)
        assert actions == (["move", "capture", "move", "move", "move", "capture"] if combine else ["move"] * 4)


def test_the_developer_trigger_swaps_layer_zero_until_its_epoch(tmp_path):
    from tensorfold.families.deepseek_v4.cuda.expert_balance_state import ExpertBalanceState

    history = ExpertBalanceState(tmp_path / "expert-load.json", checkpoint="fixture", etp=4, layers=2, experts=8,
                                 half_life_routes=4)
    try:
        for epoch in range(2):
            got, plan = history.test_recommendation(limit=2)
            assert got == epoch and plan.current[1] == plan.proposed[1]
            assert history.validate_live_placement(plan, expected_epoch=epoch)
            assert history.commit_live_placement(plan, expected_epoch=epoch) == epoch + 1
        assert history.placement_snapshot()[1][0] == (4, 5, 2, 3, 0, 1, 6, 7)
        assert history.test_recommendation(limit=2) is None
    finally:
        history.close()
