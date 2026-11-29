"""Host-only witnesses for the private eager pipeline actor's wire and receipts."""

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
def test_comparator_validates_exact_score_and_wire_receipts(tmp_path, monkeypatch, degree):
    monkeypatch.setattr(actor, "VOCAB", 16)
    frames = tuple(actor.Frame(label, ((0, 0, 1),), (3,), ((0, 3),))
                   for label in ("prefill", "short", "reset"))
    workers = []
    for rank in range(8):
        record = {"rank": rank, "pid": rank + 100}
        for role in ("tp8", "pp2"):
            width = 8 if role == "tp8" else 4
            first = 0 if role == "tp8" else 20 * (rank // 4)
            layers = range(first, first + (40 if role == "tp8" else 20))
            records = []
            for frame in frames:
                wire = None
                if role == "pp2":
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
    verdict = actor.compare(tmp_path, frames, degree)
    assert verdict["all_paired_boundaries_exact"] and verdict["same_layout_short_reuse_exact"]
    assert all(score["exact_fp32_values"] == 16 and score["tp8"] == score["pp2"] for score in verdict["scores"])

    rank_receipt = tmp_path / "rank-4.json"
    rank_receipt.unlink()
    workers[4]["pp2"]["frames"][0]["wire"]["sha256"] = "b" * 64
    actor.write(rank_receipt, workers[4])
    with pytest.raises(ValueError, match="exact deferred mHC byte handoff"):
        actor.compare(tmp_path, frames, degree)

    rank_receipt.unlink()
    workers[4]["pp2"]["frames"][0]["wire"]["sha256"] = "a" * 64
    actor.write(rank_receipt, workers[4])
    (tmp_path / "pp2-4-prefill.f32").write_bytes(b"wrong size")
    with pytest.raises(ValueError, match="matching forced score shard"):
        actor.compare(tmp_path, frames, degree)
