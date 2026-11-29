"""Host-only sequential PP2 decode and feedback witness."""

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from math import copysign
from threading import Condition, Event
from types import SimpleNamespace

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
    choice, = decode._choose(torch.zeros(1, 2), ROWS[:1], collectives)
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

    def run(rank, sequence, frame=b"fixed Step"):
        def compute(boundary, score_rows):
            if rank < 4:
                assert boundary is None and score_rows == ()
                return object()
            assert boundary is incoming and score_rows == (2, 0)
            first = 2 * (rank - 4)
            return FULL[:, first:first + 2]

        observed = []
        result = actors[rank].execute(sequence, 3, frame, ROWS, compute, observe=observed.append)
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

        futures = [pool.submit(run, rank, 1) for rank in range(8)]
        assert futures[0].result(timeout=2) == result
        assert all(f.result(timeout=2) is None for f in futures[1:])
        assert set(store.data) == {f"{root}/1/verdict"}

        futures = [pool.submit(run, rank, 2, b"foreign Step" if rank == 4 else b"fixed Step") for rank in range(8)]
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


def test_paired_decode_joins_all_ranks_and_separates_independent_choice_rows(monkeypatch):
    store, second_waiting, permit = Store(), Event(), Event()
    namespace = b"p" * 16
    prefix = f"tensorfold/ds41/pp2-feedback/v1/{namespace.hex()}/0"

    class Transport:
        def __init__(self, world, *_args, **_kw):
            self.rank = world.rank

        def execute_pair(self, sequence, frame, callbacks, after_frame):
            assert sequence == 0 and b"ordered pair" in frame
            assert tuple(tokens for tokens, _ in callbacks) == (1, 2)
            results = []
            for index, (tokens, callback) in enumerate(callbacks):
                if self.rank == 1 and index == 1:
                    second_waiting.set()
                    assert permit.wait(2)
                results.append(callback(None if self.rank < 4 else index))
                after_frame()
            return tuple(results)

    monkeypatch.setattr(decode, "PipelineTransport", Transport)
    monkeypatch.setattr(
        decode, "_choose", lambda local, rows, group: None if group.world.rank else
        tuple(decode.DecodeChoice(row.position, float(local[index, 0])) for index, row in enumerate(rows)),
    )

    def run(rank):
        world = SimpleNamespace(rank=rank, device=torch.device("cpu"), store=store, retired=False)
        actor = decode.PipelineDecode(world, group(rank - 4) if rank >= 4 else None, namespace, max_tokens=3,
                                     max_rows=3, max_frame_bytes=512, vocabulary=8, timeout_s=2)
        rows = ((decode.DecodeRow(0, 4),), (decode.DecodeRow(0, 7), decode.DecodeRow(1, 2)))
        seen = []

        def compute(incoming, source_rows, stamp):
            if rank < 4:
                assert incoming is None and not source_rows
                return None
            assert incoming == stamp and source_rows == tuple(range(len(rows[stamp])))
            return torch.full((len(source_rows), 2), stamp + 10, dtype=torch.float32)

        frames = tuple((len(part), part, lambda boundary, source, i=i: compute(boundary, source, i))
                       for i, part in enumerate(rows))
        result = actor.execute_pair(0, b"ordered pair", frames, lambda: seen.append(len(seen)))
        assert seen == [0, 1]
        return result

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(run, rank) for rank in range(8)]
        assert second_waiting.wait(2)
        store.wait([f"{prefix}/4"], timedelta(seconds=2))
        with store.changed:
            assert not futures[0].done() and f"{prefix}/verdict" not in store.data
        permit.set()
        assert futures[0].result(timeout=2) == ((decode.DecodeChoice(4, 10.0),),
                                               (decode.DecodeChoice(7, 11.0), decode.DecodeChoice(2, 11.0)))
        assert all(f.result(timeout=2) is None for f in futures[1:])
