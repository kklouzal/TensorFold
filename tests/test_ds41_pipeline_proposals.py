from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import struct
from types import MethodType, SimpleNamespace

import pytest
import torch

from tensorfold.families.deepseek_v4.cuda import dspark_weights as dw, pipeline_proposals as source
from tensorfold.families.deepseek_v4.cuda.dspark_head import DSparkHead
from tensorfold.families.deepseek_v4.cuda.weights import LocalPipelineStage

from test_deepseek_v41_pipeline_transport import Mailboxes


def _rows(ids):
    return torch.remainder(ids, 97).half()[:, None].expand(-1, dw.HIDDEN).contiguous()


@pytest.fixture
def cohort(monkeypatch):
    stream = object()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _device: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda _stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "Event", lambda: SimpleNamespace(record=lambda _: None, query=lambda: True))
    store, wire = Mailboxes(), Mailboxes()
    lookups, projections, received = [[] for _ in range(8)], [[] for _ in range(8)], [[] for _ in range(8)]
    device = torch.device("cpu")

    def send(rows, peer):
        assert rows.dtype == torch.float16 and rows.ndim == 2 and rows.shape[1] == dw.HIDDEN
        wire.set(peer, rows.clone())

    def recv(rank, rows, peer):
        assert peer == rank - 4
        with wire.changed:
            assert wire.changed.wait_for(lambda: rank in wire.values, timeout=3)
            rows.copy_(wire.values.pop(rank))

    def owner(rank):
        local, stage = rank % 4, LocalPipelineStage(rank // 4)
        world = SimpleNamespace(rank=rank, world=8, device=device, store=store, send=send, retired=False,
                                recv=lambda rows, peer: recv(rank, rows, peer), check=lambda: None)
        w = SimpleNamespace(tp=4, rank=local, stage=stage, head=None if rank < 4 else object(),
                            embed=object() if rank < 4 else None, embed_type=13 if rank < 4 else None,
                            embed_first=local * (dw.VOCAB // 4) if rank < 4 else None)
        target = SimpleNamespace(w=w, g=SimpleNamespace(vocab=dw.VOCAB, hidden=dw.HIDDEN), device=device,
                                 c=SimpleNamespace(world=SimpleNamespace(rank=local, world=4, device=device)),
                                 pool=SimpleNamespace(owned={0: [3], 2: [0, 1, 2]},
                                                      layout=SimpleNamespace(block_size=64)),
                                 slots=4, context=256, rotor_cache=object(), rank=rank)

        def embed(ids):
            assert rank < 4
            lookups[rank].append(ids.tolist())
            return _rows(ids)

        def linear(value, weight):
            assert rank >= 4 and weight is w.head
            projections[rank].append(value)
            return torch.zeros((value.shape[0], 8), dtype=torch.float16)

        target.embed, target._linear = embed, linear
        return world, target

    def load_head(target, weights, *, target_embed):
        rank = target.rank
        assert rank >= 4 and weights is not None
        noise = torch.tensor([dw.NOISE], dtype=torch.int64)
        assert torch.equal(target_embed(noise), _rows(noise))

        def draft(ids, positions, slots, embed, project, *, depth, noise):
            assert embed is None
            rows = target_embed(ids)
            assert torch.equal(rows, _rows(ids))
            projected = project(rows)
            assert projected.dtype == torch.float32
            received[rank].append((ids.tolist(), positions.tolist(), slots.tolist(), depth,
                                   None if noise is None else (noise[0].tolist(), noise[1].tolist())))
            return (ids[:, None] + torch.arange(1, depth + 1)).contiguous()

        head = SimpleNamespace(draft=draft, device=device,
                               window_start=torch.zeros(target.slots, dtype=torch.int64),
                               coverage={0: (0, 52, 52), 2: (0, 127, 127)})
        for method in ("covers", "restart_window", "note_rows"):
            setattr(head, method, MethodType(getattr(DSparkHead, method), head))
        return head

    monkeypatch.setattr(source.dspark_serving, "prepare_pipeline_draft_head", load_head)
    pairs = [owner(rank) for rank in range(8)]
    ops = [source.PipelineProposals(world, target, bytes(16), max_anchors=2, max_frame_bytes=32, timeout_s=3)
           for world, target in pairs]
    return pairs, ops, lookups, projections, received


def _prepare(pool, ops):
    return list(pool.map(lambda rank: ops[rank].prepare(b"checkpoint-pair", None if rank < 4 else object()),
                         range(8)))


def _mixed():
    inverse, = struct.unpack("<q", struct.pack("<d", 1.25))
    return (source.PipelineProposalLane(2, 127, 45), source.PipelineProposalLane(0, 52, 7, (-19, inverse)))


def test_native_row_adapter_consumes_startup_noise_and_ordered_anchor_batch(cohort):
    _, ops, lookups, projections, received = cohort
    with ThreadPoolExecutor(8) as pool:
        _prepare(pool, ops)
        assert all(op.head is None for op in ops[:4]) and all(op.head is not None for op in ops[4:])
        result = list(pool.map(lambda op: op.draft(1, b"lanes", _mixed(), depth=3), ops))
    assert result[:4] == [None] * 4
    assert all(value.tolist() == [[46, 47, 48], [8, 9, 10]] for value in result[4:])
    assert lookups == [[[dw.NOISE], [45, 7]]] * 4 + [[] for _ in range(4)]
    assert all(len(values) == 1 for values in projections[4:])
    assert received[4:] == [[([45, 7], [127, 52], [2, 0], 3, ([0, -19], [0.0, 1.25]))]] * 4
    for op in ops:
        op.close()


def test_anchor_disagreement_precedes_target_lookup_or_output_head(cohort):
    _, ops, lookups, projections, _ = cohort
    good = _mixed()
    wrong = (source.PipelineProposalLane(2, 127, 46), good[1])
    with ThreadPoolExecutor(8) as pool:
        _prepare(pool, ops)
        tasks = [pool.submit(op.draft, 1, b"same-frame", wrong if rank == 6 else good, depth=3)
                 for rank, op in enumerate(ops)]
        for task in tasks:
            with pytest.raises(ValueError, match="disagree on logical frame"):
                task.result()
    assert lookups == [[[dw.NOISE]]] * 4 + [[] for _ in range(4)]
    assert not any(projections)


@pytest.mark.parametrize(("rank", "fault", "message"), [
    (0, "detached", "attached stage pages"),
    (4, "short grant", "attached stage pages"),
    (7, "stale draft window", "committed draft tap coverage"),
])
def test_owner_failure_prevents_any_payload_or_proposal_and_poisons_the_operation(cohort, rank, fault, message):
    pairs, ops, lookups, projections, _ = cohort
    with ThreadPoolExecutor(8) as pool:
        _prepare(pool, ops)
        if fault == "detached":
            del pairs[rank][1].pool.owned[2]
        elif fault == "short grant":
            pairs[rank][1].pool.owned[2].pop()
        else:
            ops[rank].head.coverage[2] = (0, 127, 257)  # Wrapped past the readable row zero.
        for op in ops:
            op._transport._timeout_s = 0.25
        jobs = [pool.submit(op.draft, 1, b"lanes", _mixed(), depth=3) for op in ops]
        for peer, job in enumerate(jobs):
            if peer == rank:
                with pytest.raises(ValueError, match=message):
                    job.result()
            else:
                with pytest.raises(TimeoutError):
                    job.result()
    assert lookups == [[[dw.NOISE]]] * 4 + [[] for _ in range(4)]
    assert not any(projections)
    for op in ops:
        with pytest.raises(RuntimeError, match="poisoned"):
            op.draft(1, b"lanes", _mixed(), depth=3)


def test_proposal_accepts_an_explicit_restart_or_its_covered_suffix(cohort):
    _, ops, _, _, _ = cohort
    with ThreadPoolExecutor(8) as pool:
        _prepare(pool, ops)
        for op in ops[4:]:
            op.head.restart_window([2, 0], [127, 51])
            op.head.note_rows(0, 51, 52)
        result = list(pool.map(lambda op: op.draft(1, b"lanes", _mixed(), depth=3), ops))
    assert result[:4] == [None] * 4
    assert all(value.tolist() == [[46, 47, 48], [8, 9, 10]] for value in result[4:])


def test_wire_kind_disagreement_refuses_before_either_native_payload(cohort):
    pairs, _, _, _, _ = cohort
    from tensorfold.families.deepseek_v4.cuda.pipeline_transport import PipelineTransport

    transports = [PipelineTransport(world, bytes(16), max_tokens=1, max_frame_bytes=8, timeout_s=3)
                  for world, _ in pairs]

    def invalid(*_):
        pytest.fail("mismatched wire kind should not enter any tensor callback")

    def run(rank, transfer):
        if rank == 7:
            return transfer.execute(0, 1, b"same", invalid)
        return transfer.exchange_embeddings(0, 1, b"same", embed=invalid if rank < 4 else None,
                                            consume=None if rank < 4 else invalid)

    with ThreadPoolExecutor(8) as pool:
        tasks = [pool.submit(run, rank, transfer) for rank, transfer in enumerate(transports)]
        for task in tasks:
            with pytest.raises(ValueError, match="disagree on logical frame"):
                task.result()


@pytest.mark.parametrize("bad", [
    source.PipelineProposalLane(2, 128, 6),        # slot repeats first lane
    source.PipelineProposalLane(3, 128, 6),        # reserved scratch
    source.PipelineProposalLane(0, 253, 6),        # full bidirectional block runs past context
    source.PipelineProposalLane(0, 128, dw.VOCAB),
    source.PipelineProposalLane(0, 128, 6, (1, 0)),  # zero inverse is reserved for greedy
])
def test_invalid_lane_is_refused_before_embedding_submission(cohort, bad):
    _, ops, lookups, _, _ = cohort
    with ThreadPoolExecutor(8) as pool:
        _prepare(pool, ops)
    with pytest.raises(ValueError, match="distinct live slots|inverse temperature"):
        ops[0].draft(1, b"bad-lane", (_mixed()[0], bad), depth=3)
    assert lookups[0] == [[dw.NOISE]]


def test_pipeline_output_owner_refuses_a_local_target_embedding_bank(cohort):
    pairs, _, _, _, _ = cohort
    world, target = pairs[4]
    target.w.embed = object()
    with pytest.raises(ValueError, match="output requires its RotorQuant head owner"):
        source.PipelineProposals(world, target, bytes(16), max_anchors=2, max_frame_bytes=32, timeout_s=3)
