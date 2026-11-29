"""CPU control-pipe tests for the private DeepSeek stage dispatcher."""

from collections import Counter
from dataclasses import dataclass
from threading import Barrier, Condition, Thread
from types import SimpleNamespace

import pytest
import torch

from tensorfold.cuda import control_pipes
from tensorfold.engine.exact_sampling import Sampling
from tensorfold.families.deepseek_v4.cuda import pipeline_dispatch as dispatch
from tensorfold.families.deepseek_v4.cuda.pipeline_decode import DecodeChoice
from tensorfold.families.deepseek_v4.cuda.target import Pool
from tensorfold.families.deepseek_v4.cuda.weights import LocalPipelineStage


class Store:
    def __init__(self):
        self.changed = Condition()
        self.values = {}

    def set(self, key, value):
        with self.changed:
            self.values[key] = value.encode() if isinstance(value, str) else value
            self.changed.notify_all()

    def get(self, key):
        with self.changed:
            return self.values[key]

    def wait(self, keys, timeout):
        with self.changed:
            if not self.changed.wait_for(lambda: all(key in self.values for key in keys), timeout.total_seconds()):
                raise TimeoutError("test store key timed out")

    def delete_key(self, key):
        with self.changed:
            return self.values.pop(key, None) is not None


class LocalPool:
    attach, detach = Pool.attach, Pool.detach

    def __init__(self, pages, rotation):
        self.free = list(range(pages - 1, -1, -1))
        self.free = self.free[rotation:] + self.free[:rotation]
        self.owned = {}


def expected_choice(token, position, seed):
    return (token * 3 + position + (0 if seed is None else seed)) % 64


@dataclass
class ForwardRecord:
    slot: int
    token: int
    first: int
    last: int
    page: int
    ordinary: bool


@pytest.fixture
def open_cohort(monkeypatch):
    monkeypatch.setattr(control_pipes, "RECEIVE_SPIN_SECONDS", 0)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: SimpleNamespace(synchronize=lambda: None))

    def start(slots, pages, *, fail_rank=None, timeout_s=10):
        store, joined = Store(), Barrier(8, timeout=5)
        active_frames, calls = [None] * 8, [[] for _ in range(8)]
        ranks, owners, errors = [], [], {}

        class Decode:
            def __init__(self, world, *_args, **_kwargs):
                self.rank = world.rank

            def execute(self, sequence, total, wire, rows, compute):
                active_frames[self.rank] = sequence, total, wire, rows
                if self.rank >= 4:
                    local = compute(object(), tuple(r.source for r in rows))
                else:
                    local = compute(None, ())
                joined.wait()
                assert all(value == active_frames[0] for value in active_frames)
                if self.rank == 0:
                    selected = calls[0][-len(rows):]
                    result = tuple(DecodeChoice(expected_choice(lane.token, row.position,
                                                                row.sampling.seed if row.sampling else None), 1.0)
                                   for lane, row in zip(selected, rows, strict=True))
                else:
                    result = None
                joined.wait()
                assert local is (None if self.rank >= 4 else input_boundary)
                return result

            def execute_pair(self, sequence, wire, frames, after_frame):
                results = []
                for total, rows, compute in frames:
                    results.append(self.execute(sequence, total, wire, rows, compute))
                    after_frame()
                return tuple(results) if self.rank == 0 else None

            def close(self):
                pass

        input_boundary = object()
        monkeypatch.setattr(dispatch, "PipelineDecode", Decode)

        def make_target(rank, world):
            pool = LocalPool(pages, rank if pages > rank else 0)
            resets = Counter()

            def reset(slot):
                if rank == fail_rank:
                    raise RuntimeError("deliberate rank-local reset failure")
                resets[slot] += 1

            def forward(step, score_rows=None, *, boundary=None):
                stage = rank // 4
                assert (score_rows is None) is (stage == 0)
                assert (boundary is None) is (stage == 0)
                ids, positions = step.ids.tolist(), step.positions.tolist()
                req_slot, tables = step.req_slot.tolist(), step.block_table.tolist()
                for row in range(step.num_reqs):
                    slot, start, end = req_slot[row], step.qsl_cpu[row], step.qsl_cpu[row + 1]
                    assert tables[row][:len(pool.owned[slot])] == pool.owned[slot]
                    if score_rows is not None:
                        assert int(score_rows[row]) == end - 1
                    calls[rank].append(ForwardRecord(slot, ids[end - 1], positions[start], positions[end - 1],
                                                     tables[row][0], step.single_token_slots))
                return None if stage else input_boundary

            group = SimpleNamespace(size=4, world=SimpleNamespace(rank=rank % 4, device=world.device,
                                                                 retired=False))
            return SimpleNamespace(w=SimpleNamespace(stage=LocalPipelineStage(rank // 4)), c=group,
                                   slots=slots + 1, max_tokens=8192, context=1_048_576, device=world.device,
                                   index_context=1_048_576,
                                   pool=pool, reset_slot=reset, resets=resets, forward_stage=forward,
                                   lattice=SimpleNamespace(check=lambda: None), rotor_cache=None,
                                   hash_state=None, c2={})

        for rank in range(8):
            world = SimpleNamespace(rank=rank, world=8, device=torch.device("cpu"), store=store, retired=False)
            target = make_target(rank, world)
            ranks.append((world, target))
            owners.append(dispatch.PipelineDispatch(world, target, bytes(16), vocabulary=64, timeout_s=timeout_s))

        def follow(rank, owner):
            try:
                owner.follow()
            except BaseException as error:
                errors[rank] = error

        followers = [Thread(target=follow, args=(rank, owner), daemon=True)
                     for rank, owner in enumerate(owners[1:], start=1)]
        for thread in followers:
            thread.start()
        return owners, ranks, calls, followers, errors

    return start


def test_two_ready_cohorts_preserve_independent_frontiers_and_require_ack(open_cohort):
    owners, ranks, calls, followers, errors = open_cohort(3, 8, timeout_s=1)
    leader = owners[0]
    handles = [leader.attach(i, 16) for i in range(3)]
    initial = [dispatch.PipelineInput(handle, (i,) * (3 + i)) for i, handle in enumerate(handles)]
    with pytest.raises(ValueError, match="disjoint ready decode"):
        leader.step_pair((initial[0],), (initial[1],))
    tokens = [leader.step((item,))[0].token for item in initial]
    inputs = [dispatch.PipelineInput(handle, (token,)) for handle, token in zip(handles, tokens, strict=True)]
    with pytest.raises(ValueError, match="disjoint ready decode"):
        leader.step_pair((inputs[0],), (inputs[0],))
    result = leader.step_pair((inputs[0],), (inputs[1], inputs[2]))
    assert tuple(tuple(choice.token for choice in part) for part in result) == (
        (expected_choice(tokens[0], 4, None),),
        tuple(expected_choice(token, position, None) for token, position in zip(tokens[1:], (5, 6), strict=True)),
    )
    assert all([(row.slot, row.first) for row in rank_calls[-3:]] == [(0, 3), (1, 4), (2, 5)]
               for rank_calls in calls)

    def fail_last_frame():
        if calls[7][-1].slot == 2:
            raise RuntimeError("paired remote status failure")

    ranks[7][1].lattice.check = fail_last_frame
    first = (dispatch.PipelineInput(handles[0], (result[0][0].token,)),)
    second = tuple(dispatch.PipelineInput(handle, (choice.token,))
                   for handle, choice in zip(handles[1:], result[1], strict=True))
    with pytest.raises(TimeoutError):
        leader.step_pair(first, second)
    with pytest.raises(RuntimeError, match="poisoned"):
        leader.detach(handles[0])
    with pytest.raises(RuntimeError, match="aborted and fenced"):
        leader.close()
    assert all(target.pool.owned for _, target in ranks)
    for thread in followers:
        thread.join(5)
        assert not thread.is_alive()
    assert str(errors[7]) == "paired remote status failure"
    for owner, (world, target) in zip(owners, ranks, strict=True):
        world.retired = target.c.world.retired = True
        owner.close()


def test_exact_8k_512_d0_uses_all_cohort_owners_and_rank_local_pages(open_cohort):
    slots, prompt, outputs = 32, 8192, 512
    owners, ranks, calls, followers, errors = open_cohort(slots, slots * 136)
    leader = owners[0]
    handles = tuple(leader.attach(slot, prompt + outputs) for slot in range(slots))
    policies = tuple(Sampling(slot, top_k=0, top_p=1.0) if slot % 2 else None for slot in range(slots))
    expected, chosen = [], []
    for slot, (handle, policy) in enumerate(zip(handles, policies, strict=True)):
        choice, = leader.step((dispatch.PipelineInput(handle, (slot,) * prompt, policy),))
        chosen.append(choice.token)
        expected.append(expected_choice(slot, prompt, slot if policy else None))
    assert chosen == expected
    with pytest.raises(ValueError, match="committed continuation"):
        leader.step((dispatch.PipelineInput(handles[0], ((chosen[0] + 1) % 64,), None),))
    for index in range(1, outputs):
        result = leader.step(tuple(dispatch.PipelineInput(handle, (token,), policy)
                                   for handle, token, policy in zip(handles, chosen, policies, strict=True)))
        chosen = [choice.token for choice in result]
        expected = [expected_choice(token, prompt + index, slot if policies[slot] else None)
                    for slot, token in enumerate(expected)]
        assert chosen == expected
    with pytest.raises(ValueError, match="slot grant"):
        leader.step((dispatch.PipelineInput(handles[0], (chosen[0],)),))
    with pytest.raises(RuntimeError, match="live slots"):
        leader.stop()
    for handle in handles:
        leader.detach(handle)
    replacement = leader.attach(0, 2)
    assert replacement.generation == handles[0].generation + 1
    with pytest.raises(ValueError, match="no longer owned"):
        leader.detach(handles[0])
    leader.step((dispatch.PipelineInput(replacement, (4,)),))
    leader.detach(replacement)
    leader.stop()
    for thread in followers:
        thread.join(5)
        assert not thread.is_alive()
    for owner in owners:
        owner.close()
    assert not errors
    assert len(set(rank_calls[0].page for rank_calls in calls)) == 8
    for rank_calls, (_, target) in zip(calls, ranks, strict=True):
        assert len(rank_calls) == slots * outputs + 1 and not target.pool.owned
        assert len(target.pool.free) == slots * 136
        assert rank_calls[slots - 1].last == prompt - 1
        assert rank_calls[slots].first == prompt and rank_calls[slots].ordinary
        assert rank_calls[-2].last == prompt + outputs - 2 and rank_calls[-2].ordinary
        assert rank_calls[-1].first == 0 and not rank_calls[-1].ordinary
        assert target.resets == Counter({slot: 4 if slot == 0 else 2 for slot in range(slots)})


@pytest.mark.parametrize("operation", ["attach", "step"])
def test_failed_remote_operation_prevents_publication_and_reuse_until_retired(open_cohort, operation):
    owners, ranks, _, followers, errors = open_cohort(2, 3, fail_rank=7 if operation == "attach" else None,
                                                    timeout_s=1)
    leader = owners[0]
    if operation == "step":
        handle = leader.attach(0, 65)
        ranks[7][1].rotor_cache = SimpleNamespace(status=[1])
        with pytest.raises(TimeoutError):
            leader.step((dispatch.PipelineInput(handle, (4,)),))
    else:
        with pytest.raises(TimeoutError):
            leader.attach(0, 65)
    with pytest.raises(RuntimeError, match="poisoned"):
        leader.attach(1, 2)
    with pytest.raises(RuntimeError, match="aborted and fenced"):
        leader.close()
    assert ranks[0][1].pool.owned and ranks[7][1].pool.owned
    for thread in followers:
        thread.join(5)
        assert not thread.is_alive()
    expected = ("deliberate rank-local reset failure" if operation == "attach"
                else "DeepSeek PP2 target reported invalid device state")
    assert str(errors[7]) == expected
    for owner, (world, target) in zip(owners, ranks, strict=True):
        world.retired = True
        with pytest.raises(RuntimeError, match="aborted and fenced"):
            owner.close()
        target.c.world.retired = True
        owner.close()
