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

    def multi_get(self, keys):
        with self.changed:
            return [self.values[key] for key in keys]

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
        self.pages = pages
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
    scored: bool
    decode_index_context: int | None


@pytest.fixture
def open_cohort(monkeypatch):
    monkeypatch.setattr(control_pipes, "RECEIVE_SPIN_SECONDS", 0)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: SimpleNamespace(synchronize=lambda: None))

    def start(slots, pages, *, fail_rank=None, fail_on_reset=1, timeout_s=10, wait_idle=False,
              short_decode_index=False, different_mode_rank=None):
        store, joined = Store(), Barrier(8, timeout=5)
        active_frames, calls = [None] * 8, [[] for _ in range(8)]
        ranks, owners, errors = [], [None] * 8, {}

        class Decode:
            def __init__(self, world, *_args, **_kwargs):
                self.rank = world.rank

            def execute(self, sequence, total, wire, rows, compute):
                active_frames[self.rank] = sequence, total, wire, rows
                joined.wait()
                if any(value != active_frames[0] for value in active_frames):
                    raise ValueError("test transport refused foreign frame")
                if self.rank >= 4:
                    local = compute(object(), tuple(r.source for r in rows))
                else:
                    local = compute(None, ())
                if self.rank == 0 and rows:
                    selected = calls[0][-len(rows):]
                    result = tuple(DecodeChoice(expected_choice(lane.token, row.position,
                                                                row.sampling.seed if row.sampling else None), 1.0)
                                   for lane, row in zip(selected, rows, strict=True))
                else:
                    result = None
                joined.wait()
                assert local is (None if self.rank >= 4 else input_boundary)
                return result

            def close(self):
                pass

        input_boundary = object()
        monkeypatch.setattr(dispatch, "PipelineDecode", Decode)

        def make_target(rank, world):
            pool = LocalPool(pages, rank if pages > rank else 0)
            resets = Counter()

            def reset(slot):
                resets[slot] += 1
                if rank == fail_rank and resets[slot] == fail_on_reset:
                    raise RuntimeError("deliberate rank-local reset failure")

            def forward(step, score_rows=None, *, boundary=None):
                stage = rank // 4
                if stage == 0:
                    assert score_rows is None
                assert (boundary is None) is (stage == 0)
                ids, positions = step.ids.tolist(), step.positions.tolist()
                req_slot, tables = step.req_slot.tolist(), step.block_table.tolist()
                for row in range(step.num_reqs):
                    slot, start, end = req_slot[row], step.qsl_cpu[row], step.qsl_cpu[row + 1]
                    assert tables[row][:len(pool.owned[slot])] == pool.owned[slot]
                    if score_rows is not None:
                        assert int(score_rows[row]) == end - 1
                    calls[rank].append(ForwardRecord(slot, ids[end - 1], positions[start], positions[end - 1],
                                                     tables[row][0], step.single_token_slots, score_rows is not None,
                                                     step.decode_index_context))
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

        def connect(rank, world, target):
            try:
                choice = not short_decode_index if rank == different_mode_rank else short_decode_index
                owners[rank] = dispatch.PipelineDispatch(world, target, bytes(16), vocabulary=64, timeout_s=timeout_s,
                                                         short_decode_index=choice)
            except BaseException as error:
                errors[rank] = error

        constructors = [Thread(target=connect, args=(rank, world, target), daemon=True)
                        for rank, (world, target) in enumerate(ranks)]
        for thread in constructors:
            thread.start()
        for thread in constructors:
            thread.join(timeout_s + 1)
        assert not any(thread.is_alive() for thread in constructors)
        if errors:
            return owners, ranks, calls, [], errors

        def follow(rank, owner):
            try:
                owner.follow(wait_idle=wait_idle)
            except BaseException as error:
                errors[rank] = error

        followers = [Thread(target=follow, args=(rank, owner), daemon=True)
                     for rank, owner in enumerate(owners[1:], start=1)]
        for thread in followers:
            thread.start()
        return owners, ranks, calls, followers, errors

    return start


def test_short_decode_index_agrees_before_any_rank_can_dispatch(open_cohort):
    owners, ranks, calls, followers, errors = open_cohort(1, 1, short_decode_index=True, different_mode_rank=7)
    assert owners == [None] * 8 and not followers and set(errors) == set(range(8))
    assert all(isinstance(error, ValueError) and "disagree on the decode index" in str(error)
               for error in errors.values())
    assert not any(calls) and all(not target.pool.owned for _, target in ranks)


def test_short_decode_index_uses_exclusive_cursor_and_recovers_after_long_lane(open_cohort):
    cap = dispatch.PP2_SHORT_DECODE_CONTEXT
    owners, _, calls, followers, errors = open_cohort(2, cap // 64 + 4, short_decode_index=True)
    assert not errors
    leader = owners[0]
    long = leader.attach(0, cap + 32)
    short = leader.attach(1, 32)
    for count in (8192, 8192, 8192, 8190):
        leader.append_prompt(long, (3,) * count)
    long_choice, = leader.step((dispatch.PipelineInput(long, (4,)),))
    short_choice, = leader.step((dispatch.PipelineInput(short, (5,)),))
    assert all(not any(row.decode_index_context is not None for row in entries) for entries in calls)
    for position, expected in ((cap - 1, cap), (cap, None)):
        long_choice, short_choice = leader.step((dispatch.PipelineInput(long, (long_choice.token,)),
                                                  dispatch.PipelineInput(short, (short_choice.token,))))
        assert all(entries[-2].last == position and entries[-1].last < position
                   and all(row.decode_index_context == expected for row in entries[-2:]) for entries in calls)
    leader.detach(long)
    leader.step((dispatch.PipelineInput(short, (short_choice.token,)),))
    assert all(entries[-1].decode_index_context == cap for entries in calls)
    leader.detach(short)
    leader.stop()
    for thread in followers:
        thread.join(5)
    assert not errors and all(owner.short_decode_index_steps == 2 for owner in owners)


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


def test_nonterminal_chunks_commit_positions_without_scoring_or_entering_decode(open_cohort):
    owners, ranks, calls, followers, errors = open_cohort(1, 129)
    leader = owners[0]
    slot = leader.attach(0, 8196)
    with pytest.raises(ValueError, match="input token row"):
        leader.append_prompt(slot, (23,) * 8193)
    assert leader.append_prompt(slot, (23,) * 8192) is None
    assert leader.append_prompt(slot, (24,)) is None
    with pytest.raises(ValueError, match="slot grant"):
        leader.append_prompt(slot, (25, 26))
    choice, = leader.step((dispatch.PipelineInput(slot, (27,), Sampling(7, top_k=0)),))
    assert choice.token == expected_choice(27, 8194, 7)
    with pytest.raises(ValueError, match="committed continuation"):
        leader.append_prompt(slot, (choice.token,))
    following, = leader.step((dispatch.PipelineInput(slot, (choice.token,)),))
    assert following.token == expected_choice(choice.token, 8195, None)
    with pytest.raises(ValueError, match="slot grant"):
        leader.step((dispatch.PipelineInput(slot, (following.token,)),))
    leader.detach(slot)
    leader.stop()
    for thread in followers:
        thread.join(5)
        assert not thread.is_alive()
    for owner in owners:
        owner.close()
    assert not errors
    for rank, (rank_calls, (_, target)) in enumerate(zip(calls, ranks, strict=True)):
        assert [(r.first, r.last, r.ordinary) for r in rank_calls] == [
            (0, 8191, False), (8192, 8192, False), (8193, 8193, False), (8194, 8194, True)]
        assert [r.scored for r in rank_calls] == [False, False, rank >= 4, rank >= 4]
        assert not target.pool.owned and len(target.pool.free) == 129


def test_unscored_wire_detects_a_foreign_absolute_frontier_before_forward(open_cohort):
    owners, ranks, calls, followers, errors = open_cohort(1, 2)
    handle = owners[0].attach(0, 65)
    owners[7]._live[handle].cursor = 1
    with pytest.raises(ValueError, match="foreign frame"):
        owners[0].append_prompt(handle, (7, 8))
    for thread in followers:
        thread.join(5)
        assert not thread.is_alive()
    assert len(errors) == 7 and not any(calls)
    for owner, (world, target) in zip(owners, ranks, strict=True):
        world.retired = target.c.world.retired = True
        owner.close()


@pytest.mark.parametrize("operation", ["attach", "step", "append_prompt"])
def test_failed_remote_operation_prevents_publication_and_reuse_until_retired(open_cohort, operation):
    owners, ranks, _, followers, errors = open_cohort(2, 3, fail_rank=7 if operation == "attach" else None,
                                                    timeout_s=1)
    leader = owners[0]
    if operation != "attach":
        handle = leader.attach(0, 65)
        ranks[7][1].rotor_cache = SimpleNamespace(status=[1])
        with pytest.raises(TimeoutError):
            if operation == "step":
                leader.step((dispatch.PipelineInput(handle, (4,)),))
            else:
                leader.append_prompt(handle, (4,))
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
