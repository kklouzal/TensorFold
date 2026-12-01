"""The real FIFO Scheduler driving eight actual pipe owners with modeled targets."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
import time

import pytest

from tensorfold.cuda.scheduler import Scheduler
from tensorfold.engine.exact_sampling import Sampling
from tensorfold.families.deepseek_v4.cuda.pipeline_scheduler import PipelineD0Decoder

from test_deepseek_v41_pipeline_dispatch import expected_choice, open_cohort


def scheduling(decoder, *, output_queue_tokens=1):
    return Scheduler(decoder, max_streams=decoder.capacity.slots, max_pending_requests=4,
                     admission_policy="fifo", max_waiting_input_bytes=1 << 20,
                     output_queue_tokens=output_queue_tokens).start()


def retire(owners, ranks, followers, *, abort=False):
    for thread in followers:
        thread.join(4)
        assert not thread.is_alive()
    for owner, (world, target) in zip(owners, ranks, strict=True):
        if abort:
            world.retired = target.c.world.retired = True
        owner.close()


def test_fifo_executes_chunked_prompt_and_cancels_after_committed_output(open_cohort):
    owners, ranks, calls, followers, errors = open_cohort(2, 4, wait_idle=True)
    decoder = PipelineD0Decoder(owners[0], chunk_tokens=32)
    scheduler = scheduling(decoder)
    outputs, progress = [], []
    policy = Sampling(11, top_k=0, top_p=1)

    def receive(values):
        outputs.extend(values)
        return len(outputs) == 2

    try:
        # Unsupported ingress and requests larger than the whole pool fail
        # before a Slot handle can cross the control boundary.
        with pytest.raises(ValueError, match="target-only"):
            scheduler.submit([1], 2, None, True, lambda _: False)
        with pytest.raises(ValueError, match="entire shared KV"):
            scheduler.submit([1] * 256, 1, None, False, lambda _: False)
        result = scheduler.submit([4] * 66, 4, policy, False, receive, stop_eos=False,
                                  progress=lambda _total, _cached, done, _ms: progress.append(done))
    finally:
        scheduler.close()
    retire(owners, ranks, followers)
    wanted = expected_choice(4, 66, policy.seed)
    assert outputs == [wanted, expected_choice(wanted, 67, policy.seed)]
    assert result["committed_output_tokens"] == 2 and result["rounds"] == 1
    assert progress == sorted(progress) and progress[-1] == 66
    assert decoder.stopped and decoder.live() == 0 and not errors
    for rank, rank_calls in enumerate(calls):
        assert [(r.first, r.last, r.ordinary, r.scored) for r in rank_calls] == [
            (0, 31, False, False), (32, 63, False, False),
            (64, 65, False, rank >= 4), (66, 66, True, rank >= 4)]
    assert all(not t.pool.owned and len(t.pool.free) == 4 for _, t in ranks)


def test_fifo_cancellation_retires_once_while_another_lane_decodes(open_cohort, monkeypatch):
    owners, ranks, calls, followers, errors = open_cohort(2, 4, wait_idle=True)
    decoder = PipelineD0Decoder(owners[0])
    scheduler = scheduling(decoder, output_queue_tokens=2)
    delivering, release, cancelled = Event(), Event(), Event()
    survivor, replacement = [], []
    scan_cancelled = scheduler._cancelled

    def hold_first_output(_values):
        delivering.set()
        assert release.wait(4)

    def cancel_with_runnable_survivor():
        # Align the disconnect with the first round after both final prefills.
        # Two mailbox credits give the survivor room to decode in this round.
        if not cancelled.is_set():
            decoding = decoder.streams
            first, second = decoding.get(0), decoding.get(1)
            if first is not None and second is not None:
                scheduler._request_cancel(first.cancel)
                cancelled.set()
        return scan_cancelled()

    monkeypatch.setattr(scheduler, "_cancelled", cancel_with_runnable_survivor)
    try:
        with ThreadPoolExecutor(max_workers=2) as callers:
            first = callers.submit(scheduler.submit, [5] * 63, 64, None, False, hold_first_output, False)
            try:
                assert delivering.wait(3)
                second = callers.submit(scheduler.submit, [6] * 63, 4, None, False, survivor.extend, False)
                assert cancelled.wait(3)
            finally:
                release.set()
            assert 1 <= first.result(timeout=4)["committed_output_tokens"] < 64
            assert second.result(timeout=4)["committed_output_tokens"] == 4
        assert scheduler.submit([7] * 63, 1, None, False, replacement.extend, False)[
            "committed_output_tokens"] == 1
    finally:
        scheduler.close()
    retire(owners, ranks, followers)
    assert len(survivor) == 4 and replacement == [expected_choice(7, 63, None)]
    assert all(sum(call.slot == 1 and call.ordinary for call in rank_calls) == 3 for rank_calls in calls)
    assert all(t.resets == {0: 4, 1: 2} and not t.pool.owned and len(t.pool.free) == 4 for _, t in ranks)
    assert decoder.stopped and not errors


def test_fifo_funds_the_whole_reply_before_attaching_a_second_lane(open_cohort):
    owners, ranks, calls, followers, errors = open_cohort(2, 3, wait_idle=True)
    decoder = PipelineD0Decoder(owners[0])
    scheduler = scheduling(decoder)
    delivering, release = Event(), Event()
    first, second = [], []

    def hold(values):
        if values and not first:
            delivering.set()
            assert release.wait(4)
        first.extend(values)

    try:
        with ThreadPoolExecutor(max_workers=2) as callers:
            a = callers.submit(scheduler.submit, [5] * 63, 2, None, False, hold, False)
            try:
                assert delivering.wait(3)
                b = callers.submit(scheduler.submit, [6] * 63, 2, None, False, second.extend, False)
                deadline = time.monotonic() + 3
                while time.monotonic() < deadline:
                    _, queued = scheduler.waiting.requests()
                    if any(s.admission_status.blocked_reason == "gpu_capacity" for _, _, (s, _) in queued):
                        break
                    time.sleep(0.005)
                else:
                    pytest.fail("FIFO did not hold the second full-page reservation")
                assert not b.done()
                assert all(len(t.pool.owned) == 1 and len(t.pool.free) == 1 for _, t in ranks)
            finally:
                release.set()
            assert a.result(timeout=4)["committed_output_tokens"] == 2
            assert b.result(timeout=4)["committed_output_tokens"] == 2
    finally:
        scheduler.close()
    retire(owners, ranks, followers)
    assert len(first) == len(second) == 2
    assert all([r.slot for r in rank_calls] == [0] * 4 for rank_calls in calls)
    assert all(t.resets[0] == 4 and not t.pool.owned for _, t in ranks)
    assert decoder.stopped and not errors


@pytest.mark.parametrize("operation", ["attach", "step", "detach"])
def test_fifo_poisoned_operations_fail_the_scheduler_and_retain_the_claim(open_cohort, operation):
    owners, ranks, calls, followers, errors = open_cohort(
        1, 2, timeout_s=1, fail_rank=None if operation == "step" else 7,
        fail_on_reset=2 if operation == "detach" else 1)
    if operation == "step":
        ranks[7][1].rotor_cache = type("Sticky", (), {"status": [1]})()
    decoder = PipelineD0Decoder(owners[0])
    scheduler = scheduling(decoder)
    outputs = []
    with pytest.raises((TimeoutError, RuntimeError)):
        scheduler.submit([7] * 64, 1, None, False, outputs.extend, False)
    with pytest.raises(RuntimeError, match="scheduler worker failed"):
        scheduler.close()
    assert scheduler.decoder is decoder and not decoder.stopped
    assert decoder.live() == 1 and decoder._pages == 2
    assert len(outputs) <= (1 if operation == "detach" else 0)
    assert bool(calls[0]) is (operation != "attach")
    assert ranks[7][1].pool.owned
    with pytest.raises(RuntimeError, match="aborted and fenced"):
        owners[0].close()
    retire(owners, ranks, followers, abort=True)
    assert 7 in errors
