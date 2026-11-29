"""Host-only witnesses for the private eager pipeline actor's wire and receipts."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import local_pipeline_actual as actor


def test_deferred_packet_retains_independent_typed_views():
    from tensorfold.families.deepseek_v4.cuda.target import PipelineBoundary

    packet = torch.empty(2 * actor.WIRE_ROW_BYTES, dtype=torch.uint8)
    named_views = actor.byte_views(packet, 2)
    for value, (_name, tensor) in enumerate(named_views):
        tensor.fill_(value + 1)
    hidden, y, pre, post, comb = [view for _name, view in actor.byte_views(packet.clone(), 2)]
    boundary = PipelineBoundary(0, 2, hidden, y, pre, post, comb)
    received = boundary.take(0, 2, 2, torch.device("cpu"))
    assert all(torch.equal(source, result) for (_, source), result in zip(named_views, received, strict=True))
    assert actor.packet_sha(packet) == actor.packet_sha(packet.clone())
    with pytest.raises(ValueError, match="packet geometry"):
        actor.byte_views(packet[:-1], 2)


@pytest.mark.parametrize("degree", [1, 2, 4])
@pytest.mark.parametrize("compare_transports", [False, True])
def test_comparator_validates_exact_score_and_wire_receipts(tmp_path, monkeypatch, degree, compare_transports):
    monkeypatch.setattr(actor, "VOCAB", 16)
    frames = tuple(actor.Frame(label, ((0, 0, 1),), (3,), ((0, 3),))
                   for label in ("prefill", "short", "reset"))
    workers = []
    for rank in range(8):
        record = {"rank": rank, "pid": rank + 100}
        for role in actor.roles(compare_transports):
            width = 8 if role == "tp8" else 4
            first = 0 if role == "tp8" else 20 * (rank // 4)
            layers = range(first, first + (40 if role == "tp8" else 20))
            records = []
            for frame in frames:
                wire = None
                if role != "tp8":
                    wire = {"peer": rank ^ 4, "rows": 1, "bytes": actor.WIRE_ROW_BYTES, "sha256": "a" * 64}
                details = {"label": frame.label, "probes": frame.probes, "wire": wire}
                if role == "tp8" or rank >= 4:
                    columns = actor.VOCAB // width
                    offset = rank % width * columns
                    path = tmp_path / f"{role}-{rank}-{frame.label}.f32"
                    np.arange(offset, offset + columns, dtype="<f4").tofile(path)
                    details["logits"] = {"path": path.name, "shape": [1, columns], "sha256": actor.digest(path)}
                records.append(details)
            record[role] = {
                "checkpoint": "same model", "checkpoint_files": [], "model": {"rope": {"factor": 16}},
                "owned_layers": list(layers), "pages_retired": True, "pages": 130,
                "page_bytes": 54400 if role == "tp8" else 32640 if rank < 4 else 21760,
                "sources": {str(i): ratio for i, ratio in ((2, 2), (8, 2), (14, 2), (20, 1)) if i in layers},
                "slot_grants": [list(range(129)), [129]], "source_sha256": {}, "native": {},
                "frames": records, "engram_owner": role == "tp8" or rank < 4,
                "local_experts": 384 * degree // width, "compact_w576": degree == 4,
            }
        workers.append(record)
        actor.write(tmp_path / f"rank-{rank}.json", record)
    verdict = actor.compare(tmp_path, frames, degree, compare_transports)
    assert verdict["all_paired_boundaries_exact"] and verdict["same_layout_short_reuse_exact"]
    assert all(score["exact_fp32_values"] == 16 and score["tp8"] == score["pp2"] for score in verdict["scores"])
    assert verdict.get("agreed_frame_matches_donor_wire_and_logits", False) is compare_transports

    rank_receipt = tmp_path / "rank-4.json"
    rank_receipt.unlink()
    workers[4]["pp2"]["frames"][0]["wire"]["sha256"] = "b" * 64
    actor.write(rank_receipt, workers[4])
    with pytest.raises(ValueError, match="exact deferred mHC byte handoff"):
        actor.compare(tmp_path, frames, degree, compare_transports)

    rank_receipt.unlink()
    workers[4]["pp2"]["frames"][0]["wire"]["sha256"] = "a" * 64
    actor.write(rank_receipt, workers[4])
    if compare_transports:
        # The new arm has valid per-peer hashes that still differ from the donor.
        for rank in (0, 4):
            path = tmp_path / f"rank-{rank}.json"
            path.unlink()
            workers[rank]["pp2-agreed"]["frames"][0]["wire"]["sha256"] = "b" * 64
            actor.write(path, workers[rank])
        with pytest.raises(ValueError, match="changed the donor wire bytes"):
            actor.compare(tmp_path, frames, degree, True)

        for rank in (0, 4):
            path = tmp_path / f"rank-{rank}.json"
            path.unlink()
            workers[rank]["pp2-agreed"]["frames"][0]["wire"]["sha256"] = "a" * 64
        agreed_score = tmp_path / "pp2-agreed-4-prefill.f32"
        np.arange(1, 5, dtype="<f4").tofile(agreed_score)
        workers[4]["pp2-agreed"]["frames"][0]["logits"]["sha256"] = actor.digest(agreed_score)
        actor.write(tmp_path / "rank-0.json", workers[0])
        actor.write(rank_receipt, workers[4])
        with pytest.raises(ValueError, match="changed the donor logits bytes"):
            actor.compare(tmp_path, frames, degree, True)

    (tmp_path / "pp2-4-prefill.f32").write_bytes(b"wrong size")
    with pytest.raises(ValueError, match="matching forced score shard"):
        actor.compare(tmp_path, frames, degree, compare_transports)


@pytest.mark.parametrize("admitted", [True, False])
@pytest.mark.parametrize("input_probe", [False, True])
def test_agreed_frame_prepares_slots_only_inside_the_admitted_callback(monkeypatch, admitted, input_probe):
    frame = actor.Frame("reset", ((1, 0, 1),), (23,), ((0, 24),), (1,))
    calls = []
    packet = torch.zeros(actor.WIRE_ROW_BYTES, dtype=torch.uint8)
    incoming = object()

    def prepare(target, observed_frame, progress, *, score):
        assert observed_frame is frame and progress == [0, 8] and score is not input_probe
        calls.append("retire then build")
        progress[1] = 0
        return 11, 12

    def forward(step, logits, *, boundary):
        assert (step, logits, boundary) == (11, 12, incoming)
        calls.append("forward")
        return 13

    def probe(step, observed_frame):
        assert step == 11 and observed_frame is frame
        calls.append("projection probe")
        return 13

    def execute(sequence, tokens, data, compute, *, observe):
        assert (sequence, tokens) == (4, 1)
        assert json.loads(data) == {"label": "reset", "entries": [[1, 0, 1]], "ids": [23],
                                   "probes": [[0, 24]], "reset": [1]}
        calls.append("agreement")
        if not admitted:
            raise ValueError("rejected fixture frame")
        observe(packet)
        return compute(None if input_probe else incoming)

    monkeypatch.setattr(actor, "frame_inputs", prepare)
    target = SimpleNamespace(forward_stage=forward)
    stage = SimpleNamespace(owns_input=input_probe, owns_output=not input_probe)
    transport = SimpleNamespace(execute=execute)
    progress = [0, 8]
    rank = 0 if input_probe else 4
    if admitted:
        logits, receipt = actor.agreed_step(rank, target, frame, 4, progress, stage, transport,
                                            input_probe=probe if input_probe else None)
        assert calls == ["agreement", "retire then build", "projection probe" if input_probe else "forward"]
        assert logits == 13 and receipt == actor.wire_receipt(packet, rank)
    else:
        with pytest.raises(ValueError, match="rejected fixture frame"):
            actor.agreed_step(rank, target, frame, 4, progress, stage, transport,
                              input_probe=probe if input_probe else None)
        assert calls == ["agreement"] and progress == [0, 8]


def test_timed_out_worker_group_is_killed_then_joined(monkeypatch):
    ticks = iter([0.0, 0.0, 6.0])
    monkeypatch.setattr(actor, "monotonic", lambda: next(ticks))
    calls = []

    class Process:
        pid = 42
        alive = True

        def is_alive(self):
            return self.alive

        def kill(self):
            calls.append("kill")
            self.alive = False

        def join(self, *, timeout):
            calls.append(("join", timeout))

    workers = SimpleNamespace(processes=[Process()], join=lambda *, timeout: False)
    with pytest.raises(TimeoutError, match="worker group exceeded"):
        actor.join_workers(workers, 5)
    assert calls == ["kill", ("join", 10)]
