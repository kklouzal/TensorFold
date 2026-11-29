"""Real FIFO output/mailbox and eight PP2 pipe/commit peers with modeled target preparation."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
import time

import pytest

from tensorfold.cuda.scheduler import Scheduler
from tensorfold.engine.exact_sampling import Sampling
from tensorfold.families.deepseek_v4.cuda.pipeline_dispatch import (
    PipelineDraftRequest, PipelineInput, PipelinePreparedDraft,
)
from tensorfold.families.deepseek_v4.cuda.pipeline_draft_receipts import PipelineDraftReceipts
from tensorfold.families.deepseek_v4.cuda.pipeline_scheduler import PipelineSpeculativeDecoder

from test_deepseek_v41_pipeline_dispatch import expected_choice, open_cohort
from test_deepseek_v41_pipeline_scheduler import retire


def stage_model(records, *, gate=None, phase="prepare", foreign=None, eos=()):
    def factory(rank, target, world):
        receipts = PipelineDraftReceipts(world, bytes(16), slots=target.slots - 1, vocabulary=64, timeout_s=1)

        def prepare(sequence, wire, request):
            r = request
            assert r.handle.slot in target.pool.owned
            assert r.position + r.depth < len(target.pool.owned[r.handle.slot]) * 64
            records[rank].append(("prepared", sequence, r))
            if gate is not None and phase == "prepare" and rank == 0:
                entered, released = gate
                entered.set()
                assert released.wait(4)

            seed = r.sampling.seed if r.sampling else None
            expected, previous = [], r.anchor
            for at in range(r.position + 1, r.position + r.depth + 2):
                previous = expected_choice(previous, at, seed)
                expected.append(previous)
            proposed = tuple(expected[:-1])
            proposed = receipts.proposals(sequence, wire, slot=r.handle.slot, depth=r.depth, room=r.room,
                                          local=proposed if rank >= 4 else None)
            emitted = tuple(expected[:r.room])
            if r.stop_eos:
                stop = next((i + 1 for i, token in enumerate(emitted) if token in eos), len(emitted))
                emitted = emitted[:stop]
            emitted = receipts.verdict(sequence, emitted if rank == 4 else None)
            if rank == foreign:
                emitted = (*emitted[:-1], (emitted[-1] + 1) % 64)

            def check(count):
                assert count in (0, len(emitted))
                records[rank].append(("checked", sequence, count))

            def apply(count):
                records[rank].append(("applied", sequence, count))
                if gate is not None and phase == "apply" and rank == 0:
                    entered, released = gate
                    entered.set()
                    assert released.wait(4)

            def fence(_deadline):
                records[rank].append(("fenced", sequence, None))
                return True

            def release(receipt):
                assert receipt.sequence == sequence
                receipts.retire(receipt)
                records[rank].append(("retired", sequence, None))

            return PipelinePreparedDraft(proposed, emitted, check, apply, fence, release)
        return prepare
    return factory


def start(open_cohort, depth, *, gate=None, phase="prepare", output_capacity=None, eos=()):
    records = [[] for _ in range(8)]
    cohort = open_cohort(1, 2, wait_idle=True, draft_eos=eos,
                         draft_factory=stage_model(records, gate=gate, phase=phase, eos=eos))
    decoder = PipelineSpeculativeDecoder(cohort[0][0], depth=depth, eos=eos)
    capacity = depth + 1 if output_capacity is None else output_capacity
    scheduler = Scheduler(decoder, max_streams=1, max_pending_requests=2, admission_policy="fifo",
                          max_waiting_input_bytes=1 << 20, output_queue_tokens=capacity).start()
    return scheduler, decoder, cohort, records


@pytest.mark.parametrize("depth", range(1, 6))
def test_fifo_pays_for_full_verification_bonus_and_final_single_token(open_cohort, depth):
    scheduler, decoder, (owners, ranks, calls, followers, errors), events = start(open_cohort, depth)
    chunks = []
    sampling = Sampling(123, top_k=0, top_p=1) if depth % 2 else None
    try:
        stats = scheduler.submit([7] * 32, depth + 3, sampling, True, lambda new: chunks.append(tuple(new)), False)
    finally:
        scheduler.close()
    retire(owners, ranks, followers)
    assert [len(chunk) for chunk in chunks] == [1, depth + 1, 1]
    output, prev = [], 7
    for pos in range(32, 32 + depth + 3):
        prev = expected_choice(prev, pos, None if sampling is None else sampling.seed)
        output.append(prev)
    assert tuple(x for chunk in chunks for x in chunk) == tuple(output)
    assert stats["committed_output_tokens"] == depth + 3 and stats["rounds"] == 2
    prepared = events[0][0][2]
    assert (prepared.position, prepared.anchor, prepared.depth, prepared.room) == (32, output[0], depth, depth + 1)
    assert all(rank == events[0] for rank in events)
    assert all([call.first for call in rank] == [0, 32 + depth + 1] for rank in calls)
    assert decoder.live() == 0 and not errors


def test_output_delivery_blocks_speculation_without_paid_room(open_cohort):
    scheduler, decoder, (owners, ranks, _calls, followers, errors), events = start(open_cohort, 5)
    entered, released = Event(), Event()
    def receive(new):
        if new and not entered.is_set():
            entered.set()
            assert released.wait(4)
    try:
        with ThreadPoolExecutor(max_workers=1) as app:
            future = app.submit(scheduler.submit, [7] * 16, 7, None, True, receive, False)
            try:
                assert entered.wait(3)
                deadline = time.monotonic() + 3
                while time.monotonic() < deadline:
                    if decoder.streams[0].admission_status.blocked_reason == "output":
                        break
                    time.sleep(0.005)
                else:
                    pytest.fail("FIFO did not observe caller-held output credit")
                assert not events[0]
            finally:
                released.set()
            assert future.result(timeout=4)["committed_output_tokens"] == 7
    finally:
        scheduler.close()
    retire(owners, ranks, followers)
    assert events[0][0][2].room == 6 and not errors


@pytest.mark.parametrize("phase, kept", [("prepare", 0), ("apply", 6)])
def test_cancel_linearizes_before_or_after_commit_authority(open_cohort, phase, kept):
    entered, released = Event(), Event()
    scheduler, decoder, (owners, ranks, _calls, followers, errors), events = start(
        open_cohort, 5, gate=(entered, released), phase=phase)
    outputs = []
    try:
        with ThreadPoolExecutor(max_workers=1) as app:
            future = app.submit(scheduler.submit, [7] * 16, 8, None, True, outputs.extend, False)
            try:
                assert entered.wait(3)
                stream = decoder.streams[0]
                handle = stream.st.handle
                assert all(handle in owner._live and owner._live[handle].cursor == 16 for owner in owners)
                scheduler._request_cancel(stream.cancel)
            finally:
                released.set()
            assert future.result(timeout=4)["committed_output_tokens"] == 1
    finally:
        scheduler.close()
    retire(owners, ranks, followers)
    assert len(outputs) == 1
    for event in events:
        assert [item[0] for item in event] == ["prepared", "checked", "applied", "fenced", "retired"]
        assert event[2] == ("applied", 0, kept)
    assert not errors and not decoder.live() and all(not target.pool.owned for _, target in ranks)


def test_dispatch_refuses_stale_generation_wrong_anchor_and_short_room(open_cohort):
    events = [[] for _ in range(8)]
    owners, ranks, _calls, followers, errors = open_cohort(1, 2, draft_factory=stage_model(events))
    leader = owners[0]
    stale = leader.attach(0, 32)
    leader.detach(stale)
    handle = leader.attach(0, 4)
    choice, = leader.step((PipelineInput(handle, (7,)),))
    with pytest.raises(ValueError, match="stale slot"):
        leader.speculate(PipelineDraftRequest(stale, 1, choice.token, 1, 2, False), lambda: False)
    with pytest.raises(ValueError, match="owed anchor"):
        leader.speculate(PipelineDraftRequest(handle, 1, (choice.token + 1) % 64, 1, 2, False), lambda: False)
    with pytest.raises(ValueError, match="paid room"):
        leader.speculate(PipelineDraftRequest(handle, 1, choice.token, 5, 6, False), lambda: False)
    assert not events[0]
    committed = leader.speculate(PipelineDraftRequest(handle, 1, choice.token, 1, 2, False), lambda: False)
    assert len(committed) == 2 and all(owner._live[handle].cursor == 3 for owner in owners)
    leader.detach(handle)
    leader.stop()
    retire(owners, ranks, followers)
    assert not errors


def test_unagreed_emitted_ids_poisons_before_any_stage_apply(open_cohort):
    events = [[] for _ in range(8)]
    owners, ranks, _calls, followers, errors = open_cohort(1, 2, timeout_s=1, draft_factory=stage_model(events, foreign=7))
    leader = owners[0]
    handle = leader.attach(0, 8)
    choice, = leader.step((PipelineInput(handle, (7,)),))
    with pytest.raises(ValueError, match="prepared commit frames disagree"):
        leader.speculate(PipelineDraftRequest(handle, 1, choice.token, 3, 4, False), lambda: False)
    assert all(not any(item[0] == "applied" for item in rank) for rank in events)
    assert all(owner._live[handle].cursor == 1 for owner in owners)
    with pytest.raises(RuntimeError, match="aborted and fenced"):
        leader.close()
    retire(owners, ranks, followers, abort=True)
    assert 7 in errors


def test_second_round_clamps_requested_depth_to_remaining_room(open_cohort):
    scheduler, decoder, (owners, ranks, calls, followers, errors), events = start(open_cohort, 5)
    outputs = []
    try:
        result = scheduler.submit([7] * 32, 9, None, True, outputs.extend, False)
    finally:
        scheduler.close()
    retire(owners, ranks, followers)
    requests = [(sequence, request.depth, request.room, request.position, request.anchor)
                for action, sequence, request in events[0] if action == "prepared"]
    assert requests == [(0, 5, 6, 32, outputs[0]), (1, 1, 2, 38, outputs[6])]
    assert all(rank == events[0] for rank in events)
    assert not any("pp2-draft-ids" in key for key in ranks[0][0].store.values)
    assert all(len(rank) == 1 for rank in calls)
    assert result["committed_output_tokens"] == 9 and decoder.live() == 0 and not errors


@pytest.mark.parametrize("output_capacity, widths", [(1, [1, 1, 1, 1, 1, 1]), (2, [1, 2, 2, 1])])
def test_narrow_mailbox_does_not_park_a_valid_d5_request(open_cohort, output_capacity, widths):
    scheduler, decoder, (owners, ranks, _calls, followers, errors), events = start(
        open_cohort, 5, output_capacity=output_capacity)
    chunks = []
    try:
        with ThreadPoolExecutor(max_workers=1) as app:
            future = app.submit(scheduler.submit, [7] * 16, 6, None, True,
                                lambda new: chunks.append(tuple(new)), False)
            try:
                result = future.result(timeout=4)
            finally:
                if not future.done():
                    scheduler._request_cancel(decoder.streams[0].cancel)
    finally:
        scheduler.close()
    retire(owners, ranks, followers)
    assert [len(chunk) for chunk in chunks if chunk] == widths
    assert result["committed_output_tokens"] == 6 and decoder.live() == 0 and not errors
    requests = [request for phase, _, request in events[0] if phase == "prepared"]
    if output_capacity == 1:
        assert not requests
    else:
        assert [(r.depth, r.room, r.position) for r in requests] == [(1, 2, 16), (1, 2, 18)]


def test_requested_eos_commits_only_through_first_terminal_draw(open_cohort):
    eos = (18,)
    scheduler, decoder, (owners, ranks, _calls, followers, errors), events = start(open_cohort, 5, eos=eos)
    outputs = []
    try:
        result = scheduler.submit([7] * 16, 8, None, True, outputs.extend, True)
    finally:
        scheduler.close()
    retire(owners, ranks, followers)
    assert outputs == [37, 0, 18]
    assert result["committed_output_tokens"] == 3
    assert all(("applied", 0, 2) in rank for rank in events)
    assert decoder.live() == 0 and not errors


def test_producer_eos_violation_poisoned_before_any_apply(open_cohort):
    records = [[] for _ in range(8)]
    owners, ranks, _calls, followers, errors = open_cohort(
        1, 2, timeout_s=1, draft_factory=stage_model(records), draft_eos=(18,))
    leader = owners[0]
    slot = leader.attach(0, 32)
    choice, = leader.step((PipelineInput(slot, (7,) * 16),))
    request = PipelineDraftRequest(slot, 16, choice.token, 5, 6, True)
    with pytest.raises(ValueError, match="after its first EOS"):
        leader.speculate(request, lambda: False)
    assert all(not any(item[0] == "applied" for item in rank) for rank in records)
    assert all(owner._live[slot].cursor == 16 for owner in owners)
    with pytest.raises(RuntimeError, match="aborted and fenced"):
        leader.close()
    retire(owners, ranks, followers, abort=True)
    assert errors
