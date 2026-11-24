"""Exercise the opt-in DeepSeek DSpark serving protocol without native GPU work."""

from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensorfold.cuda.streams import Stream
from tensorfold.families import deepseek_v4
from tensorfold.families.deepseek_v4.cuda import engine, round_sampling
from tensorfold.families.deepseek_v4.cuda.dspark_serving import DraftFlight, DraftOwner, FixedDraftOwner, decide, load_weights


def test_cuda_family_draft_request_is_explicit(monkeypatch, tmp_path):
    from tensorfold import families, hub
    from tensorfold.cli import _drafter

    calls = []
    monkeypatch.setattr(families, "read_config", lambda _: {"model_type": "deepseek_v41"})
    monkeypatch.setattr(engine, "DS41Engine", lambda *a, **kw: calls.append(kw))
    monkeypatch.setattr(hub, "cached", lambda repo: pytest.fail(f"unexpected CUDA auto lookup {repo}"))
    family = SimpleNamespace(package=deepseek_v4, model_type="deepseek_v41")
    assert _drafter(family, "auto", "cuda", model_dir=tmp_path) == ""
    deepseek_v4.cuda_engine(tmp_path, drafter=str(tmp_path))
    assert calls[-1]["draft_root"] is calls[-1]["draft_depth"] is None
    deepseek_v4.cuda_engine(tmp_path, drafter=str(tmp_path), draft_method="dspark", mtp_drafts=3)
    assert calls[-1]["draft_root"] == tmp_path and calls[-1]["draft_depth"] == 3
    deepseek_v4.cuda_engine(tmp_path, draft_method="dspark", no_drafts=True)
    assert calls[-1]["draft_root"] is calls[-1]["draft_depth"] is None
    with pytest.raises(ValueError, match="requires --drafter"):
        deepseek_v4.cuda_engine(tmp_path, draft_method="dspark")


@pytest.mark.parametrize("smoke_layers", ("0", "3"))
def test_draft_startup_uses_the_effective_smoke_layer_count(monkeypatch, tmp_path, smoke_layers):
    from tensorfold import checkpoint_metadata
    from tensorfold.families.deepseek_v4.cuda import weights

    class DeviceReached(Exception):
        pass

    def stop_before_device(_):
        raise DeviceReached

    monkeypatch.setenv("TENSORFOLD_DS41_SMOKE_LAYERS", smoke_layers)
    monkeypatch.delenv("TENSORFOLD_DS41_ENGRAM_TRACE", raising=False)
    monkeypatch.setattr(checkpoint_metadata, "read_config", lambda _: {})
    monkeypatch.setattr(weights.Geometry, "from_config", lambda _: SimpleNamespace(
        vocab=129280, rope_parameters=lambda _: SimpleNamespace(factor=16.0, context_limit=65536)))
    monkeypatch.setattr(torch.cuda, "set_device", stop_before_device)
    options = dict(rank=1, tp=8, kv_dtype=deepseek_v4.ROTOR_KV_DTYPE,
                   draft_root=tmp_path, draft_depth=3)
    if smoke_layers == "0":
        with pytest.raises(DeviceReached):
            engine.DS41Engine(tmp_path, **options)
    else:
        with pytest.raises(ValueError, match="requires H64 CUDA graphs, the full model"):
            engine.DS41Engine(tmp_path, **options)


def test_serving_requests_widened_requestwise_banks(monkeypatch, tmp_path):
    from tensorfold.families.deepseek_v4.cuda import dspark_weights

    weights = object()

    def load(folder, *, layout, device, config_dir, keep_requestwise_fp32):
        assert folder == tmp_path / "ft" and config_dir == tmp_path / "official"
        assert layout == dspark_weights.Layout(0, 8, 4)
        assert device == torch.device("cpu") and keep_requestwise_fp32 is True
        return weights

    monkeypatch.setattr(dspark_weights, "load", load)
    assert load_weights(tmp_path, 0, 8, torch.device("cpu")) is weights


def test_seeded_prompt_frame_and_paused_window_publish_once():
    e = object.__new__(engine.DS41Engine)
    events = []
    e.announce = lambda *args: e._run(*args)
    e._step = lambda entries, ids, rows, flags, tap: events.append((entries, ids, rows, flags, tap))
    e.step([(2, 128, 4)], [101, 102, 103, 104], [3], 17, tap_from=1)
    assert events == [([(2, 128, 4)], [101, 102, 103, 104], [3], 17, 1)]
    e.units = 80
    e.drafter = SimpleNamespace(head=SimpleNamespace(insert_context=lambda *args: events.append(args)))
    e.target = SimpleNamespace(layers_with_draft_taps=lambda *args: events.append((args[1], args[2].tolist())))
    rows, taps = torch.arange(1, 4), torch.empty(3, 5)
    state = {"step": SimpleNamespace(positions=torch.arange(128, 132)), "draft_context": (2, rows, taps)}
    e._advance_layers(state, 77, None)
    e._advance_layers(state, 80, None)
    assert events[1:3] == [(77, [1, 2, 3]), (80, [1, 2, 3])]
    slots, values, positions = events[3]
    assert slots.tolist() == [2, 2, 2] and positions.tolist() == [129, 130, 131] and values is taps


def test_draft_owner_enforces_exactly_one_commit_and_discard():
    owner = object.__new__(DraftOwner)
    owner.depth, owner.pending = 3, None
    owner._slot = torch.empty(1, dtype=torch.int32)
    owner._count = torch.empty(1, dtype=torch.int64)
    actions = []
    owner.shape = SimpleNamespace(run=lambda entries: actions.append(entries[0]))
    owner.spec = SimpleNamespace(commit=lambda slot, count: actions.append((int(slot[0]), int(count[0]))))
    owner.target = SimpleNamespace(hash_state=SimpleNamespace(err=torch.zeros(1)), c2={})
    owner.verify(4, 127, 9)
    assert owner.pending == 4
    with pytest.raises(RuntimeError, match="unresolved"):
        owner.verify(5, 255, 8)
    with pytest.raises(RuntimeError, match="invalid owner"):
        owner.commit(4, 5)
    owner.commit(4, 2)
    owner.verify(5, 255, 8)
    owner.discard(4)
    owner.discard(5)
    owner.discard(5)
    assert actions[1::2] == [(4, 2), (5, 0)] and owner.pending is None


@pytest.mark.parametrize(("eos", "count"), (((12,), 5), ((), 3)))
def test_only_consumed_scores_choose_and_settle_before_stream_delivery(monkeypatch, eos, count):
    e = SimpleNamespace(drafter=SimpleNamespace(depth=3, pending=4))
    actions = []
    e.announce = lambda op, slot, count: actions.append((op, slot, count))
    d = object.__new__(engine.Decoder)
    d.e, d.eos = e, eos
    stream = Stream([99], count, sid=2, out=[10], cancel=Event())
    d.streams = {2: stream}
    monkeypatch.setattr(round_sampling, "greedy_tokens", lambda _, n: [
        (11, None), (12, None), (None, ValueError("unconsumed")), (None, ValueError("unconsumed")),
    ])
    flight = DraftFlight(stream, 4, 10, SimpleNamespace(compact=torch.empty(1), drafts=torch.tensor([[11, 12, 13]])),
                         SimpleNamespace(synchronize=lambda: actions.append("wait")))
    assert d._collect_draft(flight) == [(stream, [11, 12])]
    assert actions == ["wait", (engine.OP_DRAFT_COMMIT, 4, 2)]
    assert stream.out == [10] and stream.rounds == 1 and stream.drafted == 3
    stream.take([11, 12], eos)
    assert stream.done and stream.accepted == 2
    with pytest.raises(ValueError, match="consumed"):
        decide([(11, None), (None, ValueError("consumed"))], 10, [11], 2, ())


def test_cancelled_flight_does_not_observe_or_count_proposals():
    e = SimpleNamespace(drafter=SimpleNamespace(depth=3, pending=4))
    actions = []
    e.announce = lambda op, slot, count: actions.append((op, slot, count))
    d = object.__new__(engine.Decoder)
    d.e, d.eos = e, ()
    stream = Stream([99], 5, sid=2, out=[10], cancel=Event())
    d.streams = {2: stream}
    stream.cancel.set()
    flight = DraftFlight(stream, 4, 10, None, SimpleNamespace(synchronize=lambda: actions.append("wait")))
    assert d._collect_draft(flight) == [(stream, None)]
    assert actions == ["wait", (engine.OP_DRAFT_COMMIT, 4, 0)]
    assert stream.done and stream.rounds == stream.drafted == stream.accepted == 0


def test_http_stop_prefix_limiter_keeps_one_row_and_the_delivery_callback():
    from inspect import signature
    from tensorfold.cuda.reply_text import StopStrings, stop_prefix_limit

    class Characters:
        def decode(self, ids, **kwargs):
            return "".join(map(chr, ids))

    stops = StopStrings(("AB",), Characters())
    limiter = lambda new, prefix: stop_prefix_limit(stops, (), prefix, new)
    e = object.__new__(engine.DS41Engine)
    e.rank, e.vocab, e.context, e._closed = 0, 500, 256, False
    e.drafter, e.budget, e.slot_bytes = object(), 1000, lambda rows: rows
    forwarded = []
    e.scheduler = SimpleNamespace(submit=lambda *args, **kw: forwarded.append(kw))
    assert "token_limit" in signature(e.generate).parameters  # CUDA App's stop-policy boundary
    e.generate([90, 91], 5, None, lambda _: None, token_limit=limiter)
    assert forwarded[0]["token_limit"] is limiter
    d = object.__new__(engine.Decoder)
    d.e, d.filling, d.next_id, d._broken = e, [], 0, None
    d._cap = lambda rows: rows
    d.place = lambda *args: None
    emitted = []
    stream = Stream([90, 91], 5, token_limit=limiter, emit=emitted.append, out=[65])
    stream.head, stream.pos = None, 0
    d.admit(stream)
    assert not stream.draft_seed
    selected = d._limit_token(stream, 66)
    assert selected == [66] and stream.done and stream.out == [65]
    stream.take(selected)
    assert emitted == [[66]] and stream.out == [65, 66]


def test_ordinary_mixed_fallback_drops_draft_window_eligibility():
    streams = [Stream([90], 4, sid=i, out=[10]) for i in range(2)]
    for stream in streams:
        stream.slot, stream.draft_seed, stream.forced = stream.sid, True, None
    e = SimpleNamespace(drafter=object(), graphs=SimpleNamespace(sizes=(2,)))
    ops = []
    e.step = lambda *args: (ops.append(args) or object(), None)
    d = object.__new__(engine.Decoder)
    d.e, d.filling = e, []
    event = SimpleNamespace(record=lambda: None)
    d._events = lambda: (event, event)
    d._launch(streams, {})
    assert ops == [([(0, 1, 1), (1, 1, 1)], [10, 10], [0, 1], engine.F_COMPACT)]
    assert not any(stream.draft_seed for stream in streams)
    assert not isinstance(d.inflight, DraftFlight)


def test_c1_launch_and_retirement_settle_the_owned_slot_first():
    e = SimpleNamespace(drafter=SimpleNamespace(depth=5, pending=None), context=256,
                        target=SimpleNamespace(pool=SimpleNamespace(owned={4: [0, 1]})))
    events = []

    def announce(op, slot, *args):
        events.append((op, slot, *args))
        e.drafter.pending = slot if op == engine.OP_DRAFT_VERIFY else None

    e.announce = announce
    d = object.__new__(engine.Decoder)
    d.e, d.filling, d._broken = e, [], None
    fake_event = SimpleNamespace(record=lambda: None)
    d._events = lambda: (fake_event, fake_event)
    request = Stream([90] * 80, 32, sid=2, out=[42], st=object())
    request.slot, request.draft_seed = 4, True
    d.streams = {request.sid: request}
    d._launch([request], {})
    assert isinstance(d.inflight, DraftFlight) and e.drafter.pending == 4
    d.retire_slot = lambda s: events.append(("retire", s.slot, e.drafter.pending))
    d.finish([request])
    assert events == [(engine.OP_DRAFT_VERIFY, 4, 80, 42), (engine.OP_DRAFT_COMMIT, 4, 0),
                      ("retire", None, None)]


def test_commit_publication_waits_for_local_fence_and_all_reply_frames(monkeypatch):
    import os
    from tensorfold.cuda.control_pipes import ControlPipes, PeerDeparted

    events = []
    frame = engine._HEAD.pack(engine.OP_DRAFT_COMMIT, 3, 2, 0, 0)
    monkeypatch.setattr(torch.cuda, "current_stream",
                        lambda: SimpleNamespace(synchronize=lambda: events.append("device-fence")))
    e = object.__new__(engine.DS41Engine)
    e.rank, e.world = 0, 8
    e.drafter = SimpleNamespace(commit=lambda slot, count: events.append(("commit", slot, count)))

    def replies():
        events.append("join")
        return [frame] * 7

    e.pipes = SimpleNamespace(send=lambda data: events.append(("send", data)), acknowledgments=replies)
    e.announce(engine.OP_DRAFT_COMMIT, 3, 2)
    assert events == [("send", frame), ("commit", 3, 2), "device-fence", "join"]
    e.pipes.acknowledgments = lambda: [frame] * 6
    with pytest.raises(RuntimeError, match="invalid DeepSeek DSpark commit"):
        e.announce(engine.OP_DRAFT_COMMIT, 3, 2)

    read_fd, write_fd = os.pipe()
    os.set_blocking(read_fd, False)
    os.close(write_fd)
    pipes = object.__new__(ControlPipes)
    pipes.peers = frozenset({1})
    pipes.readers = {1: read_fd}
    pipes.broken, pipes.timeout_s, pipes.max_ack = False, 0.1, len(frame)
    pipes.send = lambda data: None     # the departed follower already received its command
    e.pipes = pipes
    try:
        with pytest.raises(PeerDeparted):
            e.announce(engine.OP_DRAFT_COMMIT, 3, 2)
        assert pipes.broken
    finally:
        os.close(read_fd)


@pytest.mark.parametrize("fail", (False, True))
def test_follower_only_acknowledges_after_its_device_settles(monkeypatch, fail):
    from tensorfold.cuda import cohort

    events = []
    frames = iter((engine._HEAD.pack(engine.OP_DRAFT_COMMIT, 3, 2, 0, 0), None))
    e = object.__new__(engine.DS41Engine)
    e.rank = 1
    e.target = SimpleNamespace(rotor_cache=object())
    e.drafter = SimpleNamespace(commit=lambda slot, count: events.append(("commit", slot, count)))
    e.pipes = SimpleNamespace(receive=lambda *_: next(frames), acknowledge=lambda data: events.append(("ack", data)))

    def fence():
        events.append("device-fence")
        if fail:
            raise RuntimeError("simulated follower device error")

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace(synchronize=fence))
    monkeypatch.setattr(cohort, "notify_failure", lambda: events.append("cohort-failure"))
    if fail:
        with pytest.raises(RuntimeError, match="follower device error"):
            e.follow()
        assert events == [("commit", 3, 2), "device-fence", "cohort-failure"]
    else:
        e.follow()
        assert events == [("commit", 3, 2), "device-fence",
                          ("ack", engine._HEAD.pack(engine.OP_DRAFT_COMMIT, 3, 2, 0, 0))]


def test_follower_close_discards_pending_before_releasing_graphs(monkeypatch):
    events = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: events.append("fence"))
    e = object.__new__(engine.DS41Engine)
    e.rank, e._closed, e.graphs, e.engram = 1, False, object(), None
    e.drafter = SimpleNamespace(pending=4, discard=lambda slot: events.append(("discard", slot)))
    e.close()
    e.close()
    assert events == [("discard", 4), "fence"]
    assert e.graphs is e.drafter is None


def _fixed_protocol_owner(events, bucket=3, depth=3):
    owner = object.__new__(FixedDraftOwner)
    owner.bucket, owner.depth, owner.pending, owner.next_sequence = bucket, depth, None, 0
    owner._slot = torch.full((bucket,), 7, dtype=torch.int32)
    owner._count = torch.full((bucket,), -1, dtype=torch.int64)
    owner._host_slot = np.empty(bucket, dtype=np.int32)
    owner._host_count = np.empty(bucket, dtype=np.int64)
    owner.shape = SimpleNamespace(scratch=7, run=lambda entries: events.append(("verify", entries)))
    owner.spec = SimpleNamespace(commit=lambda slots, counts: events.append(("commit", slots.tolist(), counts.tolist())))
    owner.target = SimpleNamespace(hash_state=SimpleNamespace(err=torch.zeros(1)), c2={})
    return owner


def test_fixed_vector_rejects_stale_or_reordered_commit_and_guards_slot_retirement():
    events = []
    owner = _fixed_protocol_owner(events)
    entries = ((4, 127, 9), (1, 255, 8))
    owner.verify_batch(0, entries)
    assert owner.pending == (0, (4, 1))
    assert tuple((e.slot, e.position, e.anchor) for e in events[0][1]) == entries
    assert all(e.pending is None for e in events[0][1])
    with pytest.raises(RuntimeError, match="vector must settle"):
        owner.discard(4)
    owner.discard(5)
    for sequence, decisions in ((1, ((4, 2), (1, 0))), (0, ((1, 0), (4, 2))),
                                (0, ((4, 2),)), (0, ((4, 5), (1, 0)))):
        with pytest.raises(RuntimeError, match="invalid fixed DSpark commit"):
            owner.commit_batch(sequence, decisions)
        assert owner.pending == (0, (4, 1)) and len(events) == 1
    owner.commit_batch(0, ((4, 2), (1, 0)))
    assert events[-1] == ("commit", [4, 1, 7], [2, 0, -1])
    assert owner.pending is None
    owner.discard(4)
    with pytest.raises(RuntimeError, match="verify sequence"):
        owner.verify_batch(0, entries)
    owner.verify_batch(1, ((1, 46, 81),))
    owner.commit_batch(1, ((1, 4),))
    assert events[-1] == ("commit", [1, 7, 7], [4, -1, -1])


@pytest.mark.parametrize("count", (0, 1, 4))
def test_fixed_single_owner_uses_same_verify_inputs_and_commit_as_scalar(count):
    fixed_events, scalar_events = [], []
    fixed = _fixed_protocol_owner(fixed_events, bucket=1)
    scalar = object.__new__(DraftOwner)
    scalar.depth, scalar.pending = fixed.depth, None
    scalar._slot = torch.full_like(fixed._slot, 7)
    scalar._count = torch.full_like(fixed._count, -1)
    scalar.shape = SimpleNamespace(run=lambda entries: scalar_events.append(("verify", entries)))
    scalar.spec = SimpleNamespace(
        commit=lambda slots, counts: scalar_events.append(("commit", slots.tolist(), counts.tolist())))
    scalar.target = fixed.target
    scalar.verify(4, 127, 9)
    fixed.verify_batch(0, ((4, 127, 9),))
    scalar.commit(4, count)
    fixed.commit_batch(0, ((4, count),))
    assert fixed_events == scalar_events
    assert fixed.pending is scalar.pending is None


@pytest.mark.parametrize("depth", (1, 2, 3, 4, 5))
def test_fixed_vector_acknowledges_complete_frame_after_fence(monkeypatch, depth):
    import array

    e = object.__new__(engine.DS41Engine)
    e.rank, e.world = 0, 8
    events = []
    e.drafter = _fixed_protocol_owner(events, depth=depth)
    monkeypatch.setattr(torch.cuda, "current_stream",
                        lambda: SimpleNamespace(synchronize=lambda: events.append("device-fence")))
    verify = (4, 127, 9, 1, 256, 8)
    decisions = (4, depth + 1, 1, 0)
    frame = engine._HEAD.pack(engine.OP_DRAFT_COMMIT_BATCH, 0, 2, 0, 0) + array.array("i", decisions).tobytes()

    def replies():
        events.append("join")
        return [frame] * 7

    e.pipes = SimpleNamespace(send=lambda value: events.append(("send", value)), acknowledgments=replies)
    e.part = object()
    with pytest.raises(RuntimeError, match="requires a completed prefill"):
        e._run(engine.OP_DRAFT_VERIFY_BATCH, 0, 2, 0, 0, list(verify))
    assert not events and e.drafter.pending is None
    e.part = None
    e.announce(engine.OP_DRAFT_VERIFY_BATCH, 0, 2, ids=iter(verify))
    with pytest.raises(RuntimeError, match="settle before another target command"):
        e._run(engine.OP_DETACH, 1, 0, 0, 0, [])
    e.announce(engine.OP_DRAFT_COMMIT_BATCH, 0, 2, ids=decisions)
    assert events[-4:] == [("send", frame), ("commit", [4, 1, 7], [depth + 1, 0, -1]), "device-fence", "join"]

    # Every follower independently fences before echoing the identical vector.
    e.rank = 6
    e.pipes.acknowledge = lambda value: events.append(("ack", value))
    e._run(engine.OP_DRAFT_VERIFY_BATCH, 1, 2, 0, 0, list(verify))
    follower_frame = engine._HEAD.pack(engine.OP_DRAFT_COMMIT_BATCH, 1, 2, 0, 0) + array.array("i", decisions).tobytes()
    with pytest.raises(ValueError, match="invalid fixed DSpark control frame"):
        e._run(engine.OP_DRAFT_COMMIT_BATCH, 1, 2, 0, 0, list(decisions[:-1]))
    assert e.drafter.pending == (1, (4, 1))
    e._run(engine.OP_DRAFT_COMMIT_BATCH, 1, 2, 0, 0, list(decisions))
    assert events[-3:] == [("commit", [4, 1, 7], [depth + 1, 0, -1]), "device-fence", ("ack", follower_frame)]


def _fixed_decoder(events):
    d = object.__new__(engine.FixedDraftDecoder)
    d.e = SimpleNamespace(drafter=_fixed_protocol_owner(events), context=131072,
                          target=SimpleNamespace(pool=SimpleNamespace(owned={4: [0, 1], 1: [2, 3]})))
    d._broken = None
    d.inflight = d.split = d.finishing = None
    d.filling = []
    d.eos = (12,)
    r = Stream([90] * 80, 6, sid=10, out=[9], cancel=Event())
    s = Stream([91] * 90, 9, sid=11, out=[8], cancel=Event())
    r.slot, s.slot = 4, 1
    r.draft_seed = s.draft_seed = True
    d.streams = {r.sid: r, s.sid: s}
    d.verify_rounds_by_active = [0] * 4
    d.prefill_wait_rounds = 0
    event = SimpleNamespace(record=lambda: None, synchronize=lambda: events.append("scores-ready"),
                            elapsed_time=lambda _: 2.0)
    d._events = lambda: (event, event)
    d.rounds = SimpleNamespace(add=lambda bucket, duration: events.append(("cost", bucket, duration)))
    return d, r, s


@pytest.mark.parametrize("ending", ("eos", "cap"))
@pytest.mark.parametrize("second", ("cancel", "reachable-error"))
def test_fixed_serving_commits_each_owner_before_publication(ending, second):
    events = []
    d, r, s = _fixed_decoder(events)
    if ending == "cap":
        r.count, r.stop_eos = 3, False
    else:
        s.stop_eos = False
    drafts = torch.tensor([[11, 12, 13], [21, 22, 23], [0, 0, 0]])
    packet = torch.zeros((8, 12, 3))
    packet[:, :, 1] = torch.tensor([11, 12, 79, 80, 21, 22, 23, 24, 1, 1, 1, 1])
    packet[5, 2, 2] = 1  # After A's EOS/cap, this target score is unreachable.
    if second == "reachable-error":
        packet[5, 4, 2] = 1

    def announce(op, sequence, active, *, ids):
        values = tuple(ids)
        if op == engine.OP_DRAFT_VERIFY_BATCH:
            assert (sequence, active, values) == (0, 2, (4, 80, 9, 1, 90, 8))
            d.e.drafter.pending = (0, (4, 1))
            if second == "cancel":
                s.cancel.set()
            events.append("launch")
            return SimpleNamespace(compact=packet, drafts=drafts)
        assert op == engine.OP_DRAFT_COMMIT_BATCH
        assert (sequence, active, values) == (0, 2, (4, 2, 1, 0))
        assert r.rounds == s.rounds == 0 and not r.done and not s.done
        assert d.e.drafter.pending is not None
        d.e.drafter.pending = None
        events.append("seven-acks")

    d.e.announce = announce

    def emit(values):
        assert d.e.drafter.pending is None and "seven-acks" in events
        events.append(("publish", values))

    r.emit = emit
    s.emit = lambda values: pytest.fail(f"retired owner published {values}")
    assert d.round() == [r, s]
    assert d.inflight is None and d.e.drafter.pending is None
    assert events == ["launch", "scores-ready", ("cost", 3, 2.0), "seven-acks", ("publish", [11, 12])]
    assert r.done and (r.out, r.rounds, r.accepted, r.drafted, r.min_rows) == ([9, 11, 12], 1, 2, 3, 4)
    assert s.done and (s.out, s.rounds, s.accepted) == ([8], 0, 0)
    assert (s.error is not None) == (second == "reachable-error")
    assert d.verify_rounds_by_active == [0, 0, 1, 0]


def test_fixed_serving_defers_only_for_admitted_prefill_and_retires_cancelled_peer(monkeypatch):
    events = []
    d, r, s = _fixed_decoder(events)
    monkeypatch.setattr(engine.Decoder, "round", lambda self: events.append("ordinary-round") or [])
    monkeypatch.setattr(engine.Decoder, "_launch", lambda self, live, pending: events.append(("ordinary-launch", live)))
    monkeypatch.setattr(engine.Decoder, "_can_run_ahead", lambda self: True)
    d.e.announce = lambda *args, **kwargs: pytest.fail("issued a vector while prefill or cancellation was pending")

    assert d._can_run_ahead()
    d.filling.append(object())
    assert not d._can_run_ahead()
    d._launch([r, s], {})
    assert events == [] and d.prefill_wait_rounds == 1 and r.draft_seed and s.draft_seed
    assert d.round() == [] and events == ["ordinary-round"]
    d.filling.clear()

    s.cancel.set()
    assert d.round() == [s] and s.done and r.draft_seed
    assert d._fixed_entries([r]) == [(4, 80, 9)]
    # The one remaining peer needs no synthetic additional admission.
    d._fixed_round = lambda live, entries: events.append(("active", len(entries))) or []
    assert d.round() == [] and events[-1] == ("active", 1)

    # Near-boundary W4 does not fit the existing physical allocation.
    d.e.target.pool.owned[r.slot] = [0]
    d._launch([r], {})
    assert events[-1] == ("ordinary-launch", [r])


def test_fixed_serving_ack_failure_poisoned_before_any_publication(monkeypatch):
    from tensorfold.cuda import cohort

    events = []
    d, s, _ = _fixed_decoder(events)
    d.streams = {s.sid: s}
    monkeypatch.setattr(cohort, "notify_failure", lambda: events.append("notify"))
    s.emit = lambda _: pytest.fail("failed commit published an output")
    packet = torch.zeros((8, 12, 3))
    packet[:, :4, 1] = torch.tensor([11, 12, 13, 14])

    def announce(op, sequence, active, *, ids):
        assert (sequence, active) == (0, 1)
        if op == engine.OP_DRAFT_VERIFY_BATCH:
            assert tuple(ids) == (4, 80, 9)
            return SimpleNamespace(compact=packet, drafts=torch.tensor([[11, 12, 13]]))
        assert op == engine.OP_DRAFT_COMMIT_BATCH and tuple(ids) == (4, 2)
        raise RuntimeError("bad vector ACK")

    d.e.announce = announce
    with pytest.raises(RuntimeError, match="bad vector ACK") as error:
        d.round()
    assert d.broken is error.value and events[-1] == "notify"
    assert s.out == [9] and s.rounds == 0 and d.verify_rounds_by_active == [0, 0, 0, 0]


@pytest.mark.parametrize("mode", ("serving", "unresolved", "direct"))
def test_fixed_close_joins_http_owner_before_stop_and_keeps_direct_rollback(monkeypatch, mode):
    events = []
    e = object.__new__(engine.DS41Engine)
    e.rank, e._closed, e.graphs, e.engram = 0, False, object(), None
    e.drafter = _fixed_protocol_owner(events)
    e.drafter.pending = (2, (4, 1))
    e.pipes = SimpleNamespace(send=lambda frame: events.append(("stop", engine._HEAD.unpack(frame))))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: events.append("fence"))

    def join():
        assert e.drafter.pending == (2, (4, 1)) and not events
        events.append("join")
        if mode == "serving":
            e.drafter.pending = None

    def announce(op, sequence, active, *, ids):
        assert mode == "direct" and (op, sequence, active) == (engine.OP_DRAFT_COMMIT_BATCH, 2, 2)
        assert tuple(ids) == (4, 0, 1, 0)
        events.append("direct-commit")
        e.drafter.pending = None

    e.announce = announce
    e.scheduler = None if mode == "direct" else SimpleNamespace(close=join)
    if mode == "unresolved":
        with pytest.raises(RuntimeError, match="scheduler stopped with an unresolved vector"):
            e.close()
        assert events == ["join"] and e.graphs is not None and e.drafter.pending is not None
    else:
        e.close()
        before = "direct-commit" if mode == "direct" else "join"
        assert events == [before, ("stop", (engine.OP_STOP, 0, 0, 0, 0)), "fence"]
        assert e.drafter is e.graphs is None


@pytest.mark.parametrize("entries,flags,tracks_owner", (
    ([(1, 0, 9)], 0, True),
    ([(1, 0, 8)], 0, False),
    ([(1, 0, 9), (4, 0, 1)], 0, False),
    ([(1, 0, 9)], engine.F_SCORE, False),
))
def test_only_single_plain_prefill_records_a_resumable_page_owner(entries, flags, tracks_owner):
    runner = object.__new__(engine.DS41Engine)
    pages = {1: [3], 4: [5]}
    runner.target = SimpleNamespace(device=torch.device("cpu"), pool=SimpleNamespace(owned=pages),
                                    begin=lambda step: {"step": step, "next": 0})
    runner.slots, runner.units, runner.part = 8, 80, None
    runner.layer_marks = runner.drafter = runner.graphs = None
    runner.draft_prefill_overlap = True
    runner._advance_layers = lambda state, stop, marks: state.update(next=stop)
    ids = list(range(sum(count for _, _, count in entries)))
    assert runner._step(entries, ids, [], 2 | flags) is None
    state, _ = runner.part
    assert state["next"] == 2
    assert runner._paused_text_prefill_slot() == (1 if tracks_owner else None)
    if tracks_owner:
        assert state["paused_text_owner"][1] is pages[1]
        pages[1] = [3]  # Recreating a numeric slot/page list doesn't preserve the paused owner.
        assert runner._paused_text_prefill_slot() is None


@pytest.mark.parametrize("case", ("opt-out", "unknown", "stale", "not-paused", "same-slot", "two-owners"))
def test_fixed_paced_verify_rejects_unproved_paused_ownership(case):
    events = []
    runner = object.__new__(engine.DS41Engine)
    runner.units = 80
    page_owner = [0, 1]
    runner.target = SimpleNamespace(pool=SimpleNamespace(owned={1: page_owner, 4: [2, 3]}))
    state = {"next": 2, "paused_text_owner": (1, page_owner)}
    runner.part = (state, None)
    runner.draft_prefill_overlap = case != "opt-out"
    runner.drafter = _fixed_protocol_owner(events, bucket=2)
    rows = [4, 80, 9]
    if case == "unknown":
        state.pop("paused_text_owner")
    elif case == "stale":
        runner.target.pool.owned[1] = page_owner.copy()
    elif case == "not-paused":
        state["next"] = runner.units
    elif case == "same-slot":
        rows[0] = 1
    elif case == "two-owners":
        rows.extend((3, 64, 8))
    with pytest.raises(RuntimeError, match="requires a completed prefill"):
        runner._run(engine.OP_DRAFT_VERIFY_BATCH, 0, len(rows) // 3, 0, 0, rows)
    assert events == [] and runner.drafter.pending is None


def test_fixed_paced_follower_fences_vector_before_resuming_paused_prompt(monkeypatch):
    events = []
    runner = object.__new__(engine.DS41Engine)
    runner.rank, runner.units = 7, 80
    page_owner = [0, 1]
    runner.target = SimpleNamespace(pool=SimpleNamespace(owned={1: page_owner, 4: [2, 3]}))
    runner.part = ({"next": 2, "paused_text_owner": (1, page_owner)}, None)
    runner.draft_prefill_overlap = True
    runner.drafter = _fixed_protocol_owner(events, bucket=2)
    runner.pipes = SimpleNamespace(acknowledge=lambda frame: events.append("ACK"))
    runner._layers = lambda stop: events.append(("resume", stop))
    monkeypatch.setattr(torch.cuda, "current_stream",
                        lambda: SimpleNamespace(synchronize=lambda: events.append("device-fence")))

    runner._run(engine.OP_DRAFT_VERIFY_BATCH, 0, 1, 0, 0, [4, 80, 9])
    assert runner.drafter.pending == (0, (4,))
    with pytest.raises(RuntimeError, match="settle before another target command"):
        runner._run(engine.OP_LAYERS, 4, 0, 0, 0, [])
    runner._run(engine.OP_DRAFT_COMMIT_BATCH, 0, 1, 0, 0, [4, 2])
    runner._run(engine.OP_LAYERS, 4, 0, 0, 0, [])
    assert events[1:] == [("commit", [4, 7], [2, -1]), "device-fence", "ACK", ("resume", 4)]


@pytest.mark.parametrize("case", ("eligible", "unknown", "multiple", "finishing", "unseeded", "ending"))
def test_paced_scheduler_advances_one_original_group_after_verified_owner(case, monkeypatch):
    events = []
    d, active, peer = _fixed_decoder(events)
    d.streams = {active.sid: active}
    d.filling = [peer]
    d.split = (peer, object(), 2)
    d.e.draft_prefill_overlap = True
    d.e._paused_text_prefill_slot = lambda: None if case == "unknown" else peer.slot
    monkeypatch.setattr(engine.Decoder, "round", lambda self: events.append("defer") or [])
    d._fixed_round = lambda live, entries: events.append((entries, "publish-after-ACK")) or (
        [active] if case == "ending" else [])
    d._fill = lambda: events.append("one-prefill-group") or []
    if case == "multiple":
        d.filling.append(object())
    elif case == "finishing":
        d.finishing = (peer, object(), None)
    elif case == "unseeded":
        active.draft_seed = False
    if case in ("eligible", "ending"):
        assert d.round() == ([active] if case == "ending" else [])
        expected = [([(4, 80, 9)], "publish-after-ACK")]
        if case == "eligible":
            expected.append("one-prefill-group")
        assert events == expected
    else:
        assert d.round() == [] and events == ["defer"]
