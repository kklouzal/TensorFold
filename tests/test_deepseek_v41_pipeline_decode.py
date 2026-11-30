"""Host-only sequential PP2 decode and feedback witness."""

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from math import copysign
from threading import Condition, Event, Lock
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensorfold.engine.exact_sampling import Sampling
from tensorfold.families.deepseek_v4.cuda import pipeline_decode as decode
from tensorfold.families.deepseek_v4.cuda.round_sampling import compact_packet


class Store:
    def __init__(self):
        self.data = {}
        self.changed = Condition()

    def set(self, key, value):
        with self.changed:
            self.data[key] = value
            self.changed.notify_all()

    def wait(self, keys, timeout):
        with self.changed:
            if not self.changed.wait_for(lambda: all(key in self.data for key in keys), timeout.total_seconds()):
                raise TimeoutError(keys)

    def get(self, key):
        with self.changed:
            return self.data[key]

    def multi_get(self, keys):
        return [self.get(key) for key in keys]

    def delete_key(self, key):
        with self.changed:
            return self.data.pop(key, None) is not None


FULL = torch.tensor([
    [0.0, 3.0, 0.0, 0.0, 3.0, 3.0, 0.0, 0.0],
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, -7.0, 8.0],
], dtype=torch.float32)
ROWS = (decode.DecodeRow(2, 12), decode.DecodeRow(0, 77, Sampling(seed=23, top_k=0, top_p=0.95)))


def group(rank, full=FULL):
    def packet(local):
        expected = compact_packet(full[:1, rank * 2:rank * 2 + 2], rank)
        assert torch.equal(local, expected)
        return torch.stack([compact_packet(full[:1, k * 2:k * 2 + 2], k) for k in range(4)])

    def gather(local):
        assert torch.equal(local, full[1:, rank * 2:rank * 2 + 2])
        return full[1:]

    return SimpleNamespace(size=4, world=SimpleNamespace(rank=rank, device=torch.device("cpu")),
                           gather_rank_major=packet, gather=gather)


def test_stage_one_reuses_greedy_ties_and_sampling_position(monkeypatch):
    calls = []

    def sample(logits, positions, sampling):
        assert torch.equal(logits, FULL[1:])
        calls.append((positions, sampling))
        return [6]

    monkeypatch.setattr(decode, "sample_rows", sample)
    for rank in (3, 2, 1, 0):
        result = decode._choose(FULL[:, rank * 2:rank * 2 + 2], ROWS, group(rank))
        if rank:
            assert result is None
        else:
            assert result == (decode.DecodeChoice(1, 3.0), decode.DecodeChoice(6, -7.0))
    assert calls == [((77,), ROWS[1].sampling)]


def test_greedy_refuses_invalid_shards_and_preserves_chosen_score_bits():
    for value, message in ((float("nan"), "NaN"), (float("inf"), "positive infinity"),
                           (float("-inf"), "one finite score")):
        full = torch.full((1, 8), value, dtype=torch.float32)
        all_parts = torch.stack([compact_packet(full[:, k * 2:k * 2 + 2], k) for k in range(4)])
        collectives = SimpleNamespace(world=SimpleNamespace(rank=0), gather_rank_major=lambda _: all_parts)
        with pytest.raises(ValueError, match=message):
            decode._choose(full[:, :2], ROWS[:1], collectives)
    parts = torch.tensor([[[-0.0, 0.0, 0.0]], [[0.0, 2.0, 0.0]], [[0.0, 4.0, 0.0]], [[0.0, 6.0, 0.0]]])
    collectives = SimpleNamespace(world=SimpleNamespace(rank=0), gather_rank_major=lambda _: parts)
    choice, = decode._choose(torch.zeros(1, 2), ROWS[:1], collectives, ordered_unfiltered_sampling=True)
    assert choice.token == 0 and copysign(1.0, choice.score) == -1.0


def test_agreed_bytes_bind_scored_locations_and_sampling_controls():
    frame = decode._agree_frame(b"fixed Step", ROWS, 3, 8)
    for changed in ((decode.DecodeRow(1, 12), ROWS[1]), (decode.DecodeRow(2, 13), ROWS[1]),
                    (ROWS[0], decode.DecodeRow(0, 77, Sampling(seed=24, top_k=0, top_p=0.95))), ROWS[::-1]):
        assert decode._agree_frame(b"fixed Step", changed, 3, 8) != frame
    assert decode._agree_frame(b"another Step", ROWS, 3, 8) != frame
    assert decode._agree_frame(b"fixed Step", ROWS, 4, 8) != frame
    assert decode._agree_frame(b"fixed Step", ROWS, 3, 16) != frame
    with pytest.raises(ValueError, match="distinct input rows"):
        decode._agree_frame(b"fixed Step", (ROWS[0], ROWS[0]), 3, 8)


def test_bound_nccl_gather_has_one_rank_major_destination(monkeypatch):
    from tensorfold.cuda.comm import NCCL

    calls = []

    def native(*args):
        calls.append(args)
        return 0

    comm = NCCL.__new__(NCCL)
    comm._close_lock = Lock()
    comm.closed, comm._opened = False, True
    comm.rank, comm.world, comm.device, comm.comm = 0, 4, torch.device("cpu"), 13
    comm.lib = SimpleNamespace()
    with pytest.raises(RuntimeError, match="ncclGather"):
        comm.prepare_root_gather()
    comm.lib.ncclGather = native
    comm.prepare_root_gather()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: SimpleNamespace(cuda_stream=17))
    send, recv = torch.zeros(2), torch.empty(4, 2)
    comm.gather_to_root(send, recv, 0)
    assert calls[-1][:3] == (send.data_ptr(), recv.data_ptr(), 2) and calls[-1][4:] == (0, 13, 17)
    with pytest.raises(ValueError, match="disjoint"):
        comm.gather_to_root(recv[0], recv, 0)
    with pytest.raises(ValueError, match="complete receive"):
        comm.gather_to_root(send, recv[:3], 0)
    comm.rank = 1
    comm.gather_to_root(send, None, 0)
    assert calls[-1][:3] == (send.data_ptr(), send.data_ptr(), 2)
    with pytest.raises(ValueError, match="only on the root"):
        comm.gather_to_root(send, recv, 0)
    assert len(calls) == 2


@pytest.mark.parametrize("invalid, message", [(None, None), (float("nan"), "NaN"), (float("inf"), "positive infinity"),
                                               (float("-inf"), "one finite score")])
def test_root_sample_gather_keeps_host_key_and_remote_raw_bits(monkeypatch, invalid, message):
    from tensorfold.cuda import sampling

    monkeypatch.setattr(sampling, "validate_rows", lambda values, positions, policy: sampling.validate_policy(positions, policy))
    rows = (decode.DecodeRow(0, 8192, Sampling(seed=-2, top_k=0, top_p=1)),)
    scores = torch.full((1, 8), float("-inf"))
    scores[0, 6] = -0.0 if invalid is None else invalid
    parts, sends = {}, []

    def local_group(rank):
        def root_gather(send, dest, root):
            assert root == 0 and send.dtype == torch.float32 and send.is_contiguous()
            parts[rank] = send
            sends.append((rank, dest is not None))
            if dest is not None:
                for peer in range(4):
                    dest[peer].copy_(parts[peer])
            else:
                assert rank

        return SimpleNamespace(size=4, world=SimpleNamespace(rank=rank, gather_to_root=root_gather),
                               gather=lambda part: pytest.fail("fixed sampled rows used all-gather"))

    def run(rank):
        receiver = decode.PipelineDecode.__new__(decode.PipelineDecode)
        receiver._group = local_group(rank)
        local = scores[:, rank * 2:rank * 2 + 2]
        choice = decode._choose(local, rows, receiver._group, receiver._root_gather)
        assert receiver._sample_borrow[0] is parts[rank]
        return choice

    for rank in (3, 2, 1):
        assert run(rank) is None
    if message:
        with pytest.raises(ValueError, match=message):
            run(0)
    else:
        choice, = run(0)
        reference, = decode._choose(scores[:, :2], rows, SimpleNamespace(world=SimpleNamespace(rank=0),
                                                                         gather=lambda _: scores))
        assert choice == reference == decode.DecodeChoice(6, -0.0)
        assert copysign(1.0, choice.score) == -1.0
    assert sends == [(3, False), (2, False), (1, False), (0, True)]


def test_nonfixed_sample_policy_keeps_allgather_even_with_opt_in(monkeypatch):
    monkeypatch.setattr(decode, "sample_rows", lambda *_args: [7])
    choice = decode._choose(FULL[:, :2], ROWS, group(0),
                            lambda _: pytest.fail("nonfixed sample policy entered root gather"),
                            ordered_unfiltered_sampling=True)
    assert choice[-1] == decode.DecodeChoice(7, 8.0)


def test_ordered_unfiltered_mixed_frame_uses_fixed_policy_and_preserves_score_bits(monkeypatch):
    full = torch.stack((FULL[0], torch.tensor([-2.0, -0.0, 0.0, -1.0, -2.0, -3.0, -4.0, -5.0])))
    rows = (ROWS[0], decode.DecodeRow(1, 77, Sampling(5, 1.0, 0, 1.0, 0.0)))
    orders = []

    def constant(seed, position, ids):
        assert (seed, position) == (5, 77)
        orders.append(ids.tolist())
        return np.full(ids.shape, 0.5, dtype=np.float64)

    monkeypatch.setattr(decode, "uniform", constant)
    monkeypatch.setattr(decode, "sample_rows", lambda *_: pytest.fail("fixed sample used the legacy path"))
    result = decode._choose(full[:, :2], rows, group(0, full), ordered_unfiltered_sampling=True)
    assert orders == [[1, 2, 3, 0, 4, 5, 6, 7]]
    assert result == (decode.DecodeChoice(1, 3.0), decode.DecodeChoice(1, -0.0))
    assert copysign(1.0, result[1].score) == -1.0


def test_unfiltered_order_uses_centered_values_and_rejects_first_invalid_row(monkeypatch):
    policy = Sampling(7, 1.0, 0, 1.0, 0.0)
    rows = (decode.DecodeRow(0, 5, policy), decode.DecodeRow(1, 6, policy))
    high = torch.finfo(torch.float32).max
    scores = torch.tensor([[1.0, 2.0, high, -1.0], [-float("inf")] * 4])

    def fixed(_seed, _position, ids):
        assert ids.tolist() == [2, 0, 1, 3]
        return np.full(ids.shape, 0.5, dtype=np.float64)

    monkeypatch.setattr(decode, "uniform", fixed)
    draws = decode._ordered_unfiltered_rows(scores, rows)
    assert next(draws) == decode.DecodeChoice(2, high)
    with pytest.raises(ValueError, match="one finite score"):
        next(draws)
    scores[0, 0] = float("nan")
    with pytest.raises(ValueError, match="NaN or positive infinity"):
        next(decode._ordered_unfiltered_rows(scores, rows))


def test_opt_in_profile_binding_precedes_compute(monkeypatch):
    frames = []

    class Transport:
        def __init__(self, *_args, **_kwargs):
            pass

        def execute(self, sequence, tokens, frame, callback, *, observe=None):
            frames.append(frame)  # Production matches this exact wire before the callback.

    monkeypatch.setattr(decode, "PipelineTransport", Transport)
    for rooted, ordered in ((False, False), (True, False), (False, True), (True, True)):
        actor = decode.PipelineDecode(SimpleNamespace(rank=0), None, b"n" * 16, max_tokens=3, max_rows=2,
                                     max_frame_bytes=512, vocabulary=8, timeout_s=1, leader_only_sampling=rooted,
                                     ordered_unfiltered_sampling=ordered)
        assert actor.execute(0, 2, b"prefill", (), lambda *_args: pytest.fail("unadmitted compute")) is None
    assert frames[0] == decode._agree_frame(b"prefill", (), 2, 8)
    assert frames[1] == frames[0] + decode._ROOT_SAMPLING
    assert frames[2:] == [frames[0] + b"\x02", frames[0] + b"\x03"]


def test_failed_root_gather_cannot_drop_storage_before_both_communicators_retire(monkeypatch):
    sent = []
    global_world = SimpleNamespace(rank=5, device=torch.device("cpu"), retired=False)
    stage_world = SimpleNamespace(rank=1, device=global_world.device, retired=False,
                                  prepare_root_gather=lambda: None,
                                  gather_to_root=lambda send, receive, root: sent.append(send.data_ptr()))

    class Transport:
        def __init__(self, *_args, **_kwargs):
            pass

        def execute(self, sequence, tokens, frame, callback, *, observe=None):
            assert callback(object()) is None
            raise TimeoutError("modeled fence failure")

        def close(self):
            pass

    monkeypatch.setattr(decode, "PipelineTransport", Transport)
    actor = decode.PipelineDecode(global_world, SimpleNamespace(size=4, world=stage_world), b"n" * 16,
                                 max_tokens=1, max_rows=1, max_frame_bytes=512, vocabulary=8, timeout_s=1,
                                 leader_only_sampling=True)
    row = decode.DecodeRow(0, 12, Sampling(seed=17, top_k=0, top_p=1))
    with pytest.raises(TimeoutError, match="fence failure"):
        actor.execute(0, 1, b"score", (row,), lambda *_: torch.zeros(1, 2))
    assert actor._sample_borrow[0].data_ptr() == sent[0]
    with pytest.raises(RuntimeError, match="aborted and fenced"):
        actor.close()
    global_world.retired = True
    with pytest.raises(RuntimeError, match="stage communicator"):
        actor.close()
    stage_world.retired = True
    actor.close()
    assert actor._sample_borrow is None


def test_sequential_feedback_waits_for_both_stages_and_refuses_foreign_results(monkeypatch):
    store = Store()
    delayed = Event()
    permit = Event()
    incoming = object()
    namespace = b"d" * 16
    root = f"tensorfold/ds41/pp2-feedback/v1/{namespace.hex()}"

    class Transport:
        def __init__(self, world, _namespace, **_bounds):
            self.rank, self.next = world.rank, 0

        def execute(self, sequence, tokens, wire, compute, *, observe=None):
            assert sequence == self.next and tokens == 3 and wire
            self.next += 1
            if sequence == 0 and self.rank == 1:
                delayed.set()
                assert permit.wait(2)
            if observe is not None and self.rank >= 4:
                observe(incoming)
            result = compute(None if self.rank < 4 else incoming)
            if observe is not None and self.rank < 4:
                observe(incoming)
            return None if self.rank < 4 else result

        def close(self):
            pass

    monkeypatch.setattr(decode, "PipelineTransport", Transport)
    monkeypatch.setattr(decode, "sample_rows", lambda *_args: [6])
    worlds = [SimpleNamespace(rank=rank, device=torch.device("cpu"), store=store, retired=False) for rank in range(8)]
    actors = [decode.PipelineDecode(world, group(rank - 4) if rank >= 4 else None, namespace, max_tokens=3,
                                   max_rows=2, max_frame_bytes=512, vocabulary=8, timeout_s=2)
              for rank, world in enumerate(worlds)]

    def run(rank, sequence, frame=b"fixed Step", rows=ROWS):
        def compute(boundary, score_rows):
            if rank < 4:
                assert boundary is None and score_rows == ()
                return object()
            assert boundary is incoming and score_rows == ((2, 0) if rows else ())
            if not rows:
                return None
            first = 2 * (rank - 4)
            return FULL[:, first:first + 2]

        observed = []
        result = actors[rank].execute(sequence, 3, frame, rows, compute, observe=observed.append)
        assert observed == [incoming]
        return result

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(run, rank, 0) for rank in range(8)]
        assert delayed.wait(2)
        store.wait([f"{root}/0/4"], timedelta(seconds=2))
        with store.changed:
            assert not futures[0].done() and f"{root}/0/verdict" not in store.data
        permit.set()
        result = futures[0].result(timeout=2)
        assert result == (decode.DecodeChoice(1, 3.0), decode.DecodeChoice(6, -7.0))
        assert all(f.result(timeout=2) is None for f in futures[1:])

        futures = [pool.submit(run, rank, 1, b"unscored prompt chunk", ()) for rank in range(8)]
        assert all(f.result(timeout=2) is None for f in futures)
        assert set(store.data) == {f"{root}/0/verdict"}

        futures = [pool.submit(run, rank, 2) for rank in range(8)]
        assert futures[0].result(timeout=2) == result
        assert all(f.result(timeout=2) is None for f in futures[1:])
        assert set(store.data) == {f"{root}/2/verdict"}

        futures = [pool.submit(run, rank, 3, b"foreign Step" if rank == 4 else b"fixed Step") for rank in range(8)]
        with pytest.raises(ValueError, match="feedback belongs to another frame"):
            futures[0].result(timeout=2)
        for f in futures[1:]:
            with pytest.raises(ValueError, match="publication refused"):
                f.result(timeout=2)

    with pytest.raises(RuntimeError, match="retired or poisoned"):
        run(0, 3)
    with pytest.raises(RuntimeError, match="aborted and fenced"):
        actors[0].close()
    worlds[0].retired = True
    actors[0].close()
