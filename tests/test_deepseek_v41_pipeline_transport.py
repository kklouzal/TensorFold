from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from queue import Queue
from threading import Condition, Event
from types import SimpleNamespace

import pytest
import torch

from tensorfold.families.deepseek_v4.cuda.pipeline_transport import PipelineTransport
from tensorfold.families.deepseek_v4.cuda.target import PipelineBoundary


class Mailboxes:
    def __init__(self):
        self.values = {}
        self.changed = Condition()

    def set(self, key, value):
        with self.changed:
            self.values[key] = value
            self.changed.notify_all()

    def wait(self, keys, timeout):
        with self.changed:
            if not self.changed.wait_for(lambda: all(key in self.values for key in keys), timeout.total_seconds()):
                raise TimeoutError("fixture mailbox timed out")

    def get(self, key):
        with self.changed:
            return self.values[key]

    def multi_get(self, keys):
        with self.changed:
            return [self.values[key] for key in keys]

    def delete_key(self, key):
        with self.changed:
            return self.values.pop(key, None) is not None


@pytest.fixture
def cohort(monkeypatch):
    stream = object()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _device: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda _stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def record(actual):
        assert actual is stream

    monkeypatch.setattr(torch.cuda, "Event", lambda: SimpleNamespace(record=record, query=lambda: True))
    store, wire = Mailboxes(), Mailboxes()

    def send(packet, peer):
        # The independent donor wire is one uint8 buffer with 92,256 bytes per row.
        assert packet.dtype == torch.uint8 and packet.shape == (92256,)
        wire.set(peer, packet.clone())

    def recv(rank, packet, peer):
        assert peer == rank - 4
        with wire.changed:
            assert wire.changed.wait_for(lambda: rank in wire.values, timeout=5)
            packet.copy_(wire.values.pop(rank))

    worlds = [SimpleNamespace(rank=rank, world=8, store=store, device=torch.device("cpu"),
                              send=send, recv=lambda packet, peer, rank=rank: recv(rank, packet, peer),
                              check=lambda: None, retired=False) for rank in range(8)]
    transports = [PipelineTransport(world, bytes(16), max_tokens=16, max_frame_bytes=64, timeout_s=5)
                  for world in worlds]
    return worlds, transports, wire


def boundary(rank, salt):
    return PipelineBoundary(
        rank, 1,
        torch.full((1, 4, 5120), rank + salt, dtype=torch.float32),
        torch.full((1, 5120), rank + salt + 1, dtype=torch.float16),
        torch.full((1, 4), rank + salt + 2, dtype=torch.float32),
        torch.full((1, 4), rank + salt + 3, dtype=torch.float32),
        torch.full((1, 4, 4), rank + salt + 4, dtype=torch.float32),
    )


def test_two_decode_frames_overlap_compute_and_reuse_only_retired_packet(cohort):
    worlds, transports, _ = cohort
    queues = [Queue(maxsize=1) for _ in range(4)]
    entering_second = [Event() for _ in range(4)]
    entering_first_output = [Event() for _ in range(4)]
    packets = [[] for _ in worlds]

    def send(rank, packet, peer):
        assert peer == rank + 4
        packets[rank].append(packet.data_ptr())
        queues[rank].put(packet.clone(), timeout=3)

    def recv(rank, packet, peer):
        assert peer == rank - 4
        packets[rank].append(packet.data_ptr())
        packet.copy_(queues[peer].get(timeout=3))

    def run(rank):
        world, transport, local = worlds[rank], transports[rank], rank % 4
        ready = []

        def compute(incoming, index):
            assert ready == list(range(index))
            if rank < 4:
                assert incoming is None
                if index == 1:
                    assert entering_first_output[local].wait(3)
                    entering_second[local].set()
                return boundary(local, index * 10)
            if index == 0:
                entering_first_output[local].set()
                assert entering_second[local].wait(3)
            actual = incoming.take(local, 1, 1, world.device)
            assert actual[0][0, 0, 0].item() == local + index * 10
            actual[0].fill_(-1)
            return index

        world.send = lambda packet, peer: send(rank, packet, peer)
        world.recv = lambda packet, peer: recv(rank, packet, peer)
        frames = ((1, lambda incoming: compute(incoming, 0)), (1, lambda incoming: compute(incoming, 1)))
        result = transport.execute_pair(0, b"two ordered frames", frames, lambda: ready.append(len(ready)))
        assert ready == [0, 1]
        return result

    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(run, range(8))) == [(None, None)] * 4 + [(0, 1)] * 4
    assert all(len(views) == 2 and views[0] == views[1] for views in packets)
    assert all(queue.empty() for queue in queues)


def test_paired_partial_failure_retains_packet_and_refuses_second_frame(cohort, monkeypatch):
    worlds, transports, _ = cohort
    world, transport = worlds[0], transports[0]
    monkeypatch.setattr(transport, "_admit", lambda *_: None)
    monkeypatch.setattr(world, "send", lambda *_: None)

    def failed():
        raise RuntimeError("sticky first-frame failure")

    frames = ((1, lambda _: boundary(0, 0)), (1, lambda _: pytest.fail("ran the second frame after failure")))
    with pytest.raises(RuntimeError, match="sticky first-frame"):
        transport.execute_pair(0, b"two ordered frames", frames, failed)
    assert transport._packet is not None
    with pytest.raises(RuntimeError, match="poisoned"):
        transport.execute_pair(0, b"two ordered frames", frames, failed)
    with pytest.raises(RuntimeError, match="aborted and fenced"):
        transport.close()
    world.retired = True
    transport.close()
    assert transport._packet is None


@pytest.mark.parametrize("observed", [False, True])
def test_paired_transport_preserves_all_operand_bytes_and_retires_previous_verdict(cohort, observed):
    worlds, transports, wire = cohort

    def run(rank, sequence):
        local = rank % 4
        expected = boundary(local, sequence * 9)
        seen = False

        def observe(packet):
            nonlocal seen
            payload = torch.cat([value.reshape(-1).view(torch.uint8) for value in
                                 (expected.hidden, expected.y, expected.pre, expected.post, expected.comb)])
            assert not seen and torch.equal(packet, payload)
            seen = True

        def compute(incoming):
            if rank < 4:
                assert incoming is None
                return expected
            assert seen == observed
            for actual, reference in zip(incoming.take(local, 1, 1, worlds[rank].device),
                                         expected.take(local, 1, 1, worlds[rank].device), strict=True):
                assert torch.equal(actual.view(torch.uint8), reference.view(torch.uint8))
                actual.zero_()
            return rank + 100

        result = transports[rank].execute(sequence, 1, b"step", compute, observe=observe if observed else None)
        assert seen == observed
        return result

    with ThreadPoolExecutor(8) as pool:
        for sequence in (0, 1):
            results = list(pool.map(lambda rank: run(rank, sequence), range(8)))
            assert results == [None] * 4 + list(range(104, 108))
            assert not wire.values
            assert len(worlds[0].store.values) == 1
            assert next(iter(worlds[0].store.values)).endswith(f"/{sequence}/verdict")
    for transport in transports:
        transport.close()
        with pytest.raises(RuntimeError, match="retired"):
            transport.execute(2, 1, b"step", lambda _: pytest.fail("closed lane was reused"))
        transport.close()


@pytest.mark.parametrize("different_tokens", [False, True])
def test_any_rank_disagreement_prevents_all_stage_compute(cohort, different_tokens):
    worlds, transports, wire = cohort

    def run(rank):
        frame = b"wrong" if rank == 5 and not different_tokens else b"step"
        tokens = 2 if rank == 5 and different_tokens else 1
        with pytest.raises(ValueError, match="disagree on logical frame"):
            transports[rank].execute(0, tokens, frame, lambda _: pytest.fail("stage mutated before agreement"))

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(run, range(8)))
    assert not wire.values
    with pytest.raises(RuntimeError, match="poisoned"):
        transports[0].execute(0, 1, b"step", lambda _: pytest.fail("failed stage restarted"))
    with pytest.raises(RuntimeError, match="aborted and fenced"):
        transports[0].close()
    worlds[0].retired = True
    transports[0].close()


@pytest.mark.parametrize("bad", [(1, 1, b"step"), (0, 17, b"step"), (0, True, b"step"), (0, 1, b""),
                                 (0, 1, b"x" * 65), (0, 1, bytearray(b"step"))])
def test_local_envelope_refusal_does_not_publish_or_allocate(cohort, bad):
    worlds, transports, _ = cohort
    with pytest.raises(ValueError, match="invalid sequence, token count or logical frame"):
        transports[0].execute(*bad, lambda _: pytest.fail("invalid forward reached a stage"))
    assert not worlds[0].store.values


def test_native_submission_failure_requires_fenced_owner_retirement(cohort, monkeypatch):
    worlds, transports, _ = cohort
    transport = transports[0]
    monkeypatch.setattr(transport, "_admit", lambda *_: None)
    payload = []

    def send(packet, _peer):
        from weakref import ref

        payload.append(ref(packet))
        raise RuntimeError("ambiguous native submission")

    worlds[0].send = send
    with pytest.raises(RuntimeError, match="ambiguous native submission"):
        transport.execute(0, 1, b"step", lambda _: boundary(0, 0))
    assert payload[0]() is not None
    with pytest.raises(RuntimeError, match="aborted and fenced"):
        transport.close()
    assert payload[0]() is not None
    worlds[0].retired = True
    transport.close()
    assert payload[0]() is None


def test_wire_matches_donor_field_order_and_reports_deferred_failure(cohort, monkeypatch):
    worlds, transports, _ = cohort
    transport = transports[0]
    monkeypatch.setattr(transport, "_admit", lambda *_: None)
    outgoing = boundary(0, 3)
    expected = torch.cat([x.reshape(-1).view(torch.uint8) for x in [outgoing.hidden, outgoing.y, outgoing.pre,
                                                                    outgoing.post, outgoing.comb]])

    def send(packet, peer):
        assert peer == 4 and torch.equal(packet, expected)

    def check():
        raise RuntimeError("deferred NCCL failure")

    worlds[0].send, worlds[0].check = send, check
    with pytest.raises(RuntimeError, match="deferred NCCL failure"):
        transport.execute(0, 1, b"step", lambda _: outgoing)
    with pytest.raises(RuntimeError, match="aborted and fenced"):
        transport.close()


def test_completion_timeout_poisoning_and_exclusive_callback_ownership(cohort, monkeypatch):
    from tensorfold.families.deepseek_v4.cuda import pipeline_transport as source

    _, transports, _ = cohort
    transport = transports[0]
    monkeypatch.setattr(transport, "_admit", lambda *_: None)
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(source, "time", SimpleNamespace(monotonic=lambda: clock.now,
                                                       sleep=lambda _: setattr(clock, "now", 6.0)))
    monkeypatch.setattr(torch.cuda, "Event", lambda: SimpleNamespace(record=lambda _: None, query=lambda: False))

    def compute(_):
        with pytest.raises(RuntimeError, match="still owned"):
            transport.close()
        with pytest.raises(RuntimeError, match="already has an owner"):
            transport.execute(0, 1, b"step", lambda _: pytest.fail("recursive frame ran"))
        return boundary(0, 1)

    with pytest.raises(TimeoutError, match="forward timed out"):
        transport.execute(0, 1, b"step", compute)
    with pytest.raises(RuntimeError, match="aborted and fenced"):
        transport.close()


def test_native_store_timeout_envelope_and_late_admission(cohort, monkeypatch):
    from tensorfold.families.deepseek_v4.cuda import pipeline_transport as source

    worlds, transports, _ = cohort
    with pytest.raises(ValueError, match="signed-millisecond Store envelope"):
        PipelineTransport(worlds[0], bytes(16), max_tokens=1, max_frame_bytes=8, timeout_s=(1 << 31) / 1000)

    transport = transports[0]
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(source, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(transport, "_admit", lambda *_: setattr(clock, "now", 6.0))
    with pytest.raises(TimeoutError, match="forward timed out"):
        transport.execute(0, 1, b"step", lambda _: pytest.fail("expired admission reached a stage"))
