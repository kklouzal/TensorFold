from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest

from tensorfold.families.deepseek_v4.cuda.pipeline_commit import (
    PipelineCommit,
    PipelineCommitReceipt,
    PipelineVerifyFrame,
)

from test_deepseek_v41_pipeline_transport import Mailboxes


_ACCEPTED = ((3, 2), (1, 0))


def cohort(*, timeout=5, store=None):
    store = Mailboxes() if store is None else store
    worlds = [SimpleNamespace(rank=rank, world=8, store=store, retired=False) for rank in range(8)]
    owners = [PipelineCommit(world, bytes(16), slots=4, max_inputs=6, max_frame_bytes=32, timeout_s=timeout)
              for world in worlds]
    return worlds, owners


def prepare(owners, sequence=0, *, failed=None, delayed=None, distinct=None):
    calls = [[] for _ in owners]
    for rank, owner in enumerate(owners):
        frame = PipelineVerifyFrame(sequence, b"foreign" if rank == distinct else b"step", ((3, 4), (1, 6)))

        def check(prepared, decisions, *, rank=rank, frame=frame):
            assert frame is prepared and decisions == _ACCEPTED
            calls[rank].append("check")

        def apply(prepared, decisions, *, rank=rank, frame=frame):
            assert frame is prepared and decisions == _ACCEPTED
            calls[rank].append("apply")
            if failed == (rank, "apply"):
                raise RuntimeError("partially applied fixture")

        def fence(deadline, *, rank=rank):
            assert deadline > 0
            calls[rank].append("fence")
            if delayed is not None and rank == delayed[0]:
                _, waiting, advance = delayed
                waiting.set()
                assert advance.wait(timeout=5)
            return failed != (rank, "fence")

        owner.prepare(frame, check=check, apply=apply, fence=fence)
    return calls


def commit_all(pool, owners, sequence=0):
    return [pool.submit(owner.commit, sequence, _ACCEPTED if rank == 0 else None)
            for rank, owner in enumerate(owners)]


def test_exact_receipt_releases_lease_and_previous_control_keys():
    worlds, owners = cohort()
    with ThreadPoolExecutor(8) as pool:
        for sequence in (0, 1):
            calls = prepare(owners, sequence)
            with pytest.raises(RuntimeError, match="already prepared"):
                prepare(owners, sequence)
            with pytest.raises(RuntimeError, match="aborted and fenced"):
                owners[0].close()
            assert [job.result() for job in commit_all(pool, owners, sequence)] == [
                PipelineCommitReceipt(sequence, _ACCEPTED)
            ] * 8
            assert calls == [["check", "apply", "fence"]] * 8
            keys = set(worlds[0].store.values)
            assert len(keys) == 2 and all(key.endswith(f"/{sequence}/verdict") for key in keys)
    for owner in owners:
        owner.close()


def test_delayed_output_stage_keeps_receipts_and_scratch_lease_pending():
    _, owners = cohort()
    waiting, advance = Event(), Event()
    prepare(owners, delayed=(7, waiting, advance))
    with ThreadPoolExecutor(8) as pool:
        jobs = commit_all(pool, owners)
        try:
            assert waiting.wait(timeout=5)
            assert not any(job.done() for job in jobs)
            with pytest.raises(RuntimeError, match="still owned"):
                prepare(owners, sequence=1)
            with pytest.raises(RuntimeError, match="still owned"):
                owners[0].close()
        finally:
            advance.set()
        assert [job.result() for job in jobs] == [PipelineCommitReceipt(0, _ACCEPTED)] * 8


@pytest.mark.parametrize("decisions", [((1, 0), (3, 2)), ((3, 5), (1, 0)), ((3, -1), (1, 0)),
                                       ((3, True), (1, 0)), ((3, 2),), [(3, 2), (1, 0)]])
def test_bad_rank_zero_counts_never_start_stage_work(decisions):
    worlds, owners = cohort()
    calls = prepare(owners)
    with pytest.raises(ValueError, match="decisions must match prepared|decisions must match the prepared"):
        owners[0].commit(0, decisions)
    assert not any(calls) and not worlds[0].store.values
    with pytest.raises(RuntimeError, match="poisoned"):
        owners[0].commit(0, _ACCEPTED)


def test_mismatched_prepared_frame_stops_both_stages_before_apply():
    _, owners = cohort()
    calls = prepare(owners, distinct=6)
    with ThreadPoolExecutor(8) as pool:
        for job in commit_all(pool, owners):
            with pytest.raises(ValueError, match="prepared commit frames disagree"):
                job.result()
    assert calls == [["check"]] * 8


@pytest.mark.parametrize("failure", ["apply", "fence"])
def test_partial_stage_work_never_publishes_and_requires_fenced_retirement(failure):
    worlds, owners = cohort(timeout=0.5)
    calls = prepare(owners, failed=(6, failure))
    with ThreadPoolExecutor(8) as pool:
        jobs = commit_all(pool, owners)
        with pytest.raises(RuntimeError, match="partially applied|local fence"):
            jobs[6].result()
        for rank, job in enumerate(jobs):
            if rank != 6:
                with pytest.raises(TimeoutError):
                    job.result()
    assert calls[0] == ["check", "apply", "fence"]
    assert not any(key.endswith("/receipt/0/verdict") for key in worlds[0].store.values)
    with pytest.raises(RuntimeError, match="poisoned"):
        prepare(owners, sequence=1)
    for world, owner in zip(worlds, owners, strict=True):
        with pytest.raises(RuntimeError, match="aborted and fenced"):
            owner.close()
        world.retired = True
        owner.close()


def test_corrupted_fenced_receipt_refuses_publication_even_after_all_applies():
    class WrongSequence(Mailboxes):
        def set(self, key, value):
            if key.endswith("/receipt/0/4"):
                value = b"\x01" + value[1:]
            super().set(key, value)

    _, owners = cohort(store=WrongSequence())
    calls = prepare(owners)
    with ThreadPoolExecutor(8) as pool:
        for job in commit_all(pool, owners):
            with pytest.raises(ValueError, match="fenced commit receipts disagree"):
                job.result()
    assert calls == [["check", "apply", "fence"]] * 8


def test_outer_verification_failure_poison_keeps_prepared_owner_until_world_retirement():
    worlds, owners = cohort()
    calls = prepare(owners)
    owners[0].poison()
    with pytest.raises(RuntimeError, match="poisoned"):
        owners[0].commit(0, _ACCEPTED)
    with pytest.raises(RuntimeError, match="aborted and fenced"):
        owners[0].close()
    worlds[0].retired = True
    owners[0].close()
    assert not any(calls)
