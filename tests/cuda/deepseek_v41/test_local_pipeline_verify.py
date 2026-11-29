"""Host witnesses for native PP2 forced verification plans and receipts."""

from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import local_pipeline_verify as verify


@pytest.mark.parametrize("depth", [1, 2, 3, 4, 5])
def test_forced_plan_keeps_only_committed_prefixes(depth):
    tape = tuple(range(160))
    count = depth + 1
    prefix, packed, accepted, continued = verify.verify_plan(tape, depth, (depth, 0))
    assert prefix.ids == tape[:127] * 2
    assert packed.entries == ((0, 127, count), (1, 127, count))
    assert packed.ids == tape[127:127 + 2 * count]
    assert accepted.entries == ((0, 127, depth),) and accepted.ids == packed.ids[:depth]
    assert continued.entries == ((0, 127 + depth, 1), (1, 127, 1))
    with pytest.raises(ValueError, match="rejected input"):
        verify.verify_plan(tape, depth, (count, count))


def test_exact_restore_checks_accepted_rejected_and_outside_rows():
    before = torch.zeros(2, 2, 128, 3, dtype=torch.uint8)
    proposed = before.clone()
    proposed[:, :, [127, 0, 1]] = 1
    committed = before.clone()
    committed[:, 0, [127, 0]] = 1
    assert verify.check_window(before, proposed, committed, 3, (2, 0)) == 24
    committed[:, 0, 1] = 1
    with pytest.raises(ValueError, match="restoration differed"):
        verify.check_window(before, proposed, committed, 3, (2, 0))
    committed[:, 0, 1] = 0
    proposed[:, 1, 2] = 1
    with pytest.raises(ValueError, match="window writes"):
        verify.check_window(before, proposed, committed, 3, (2, 0))


def test_commit_callbacks_hold_owner_until_fenced(monkeypatch):
    events = []
    completed = iter((False, True))
    owner = SimpleNamespace(validate_commit=lambda n: events.append(("validate", n)),
                            commit=lambda n: events.append(("apply", n)), commit_complete=lambda: next(completed))
    world = SimpleNamespace(check=lambda: events.append(("check",)))
    monkeypatch.setattr(verify, "monotonic", lambda: 3)
    monkeypatch.setattr(verify, "sleep", lambda seconds: events.append(("yield", seconds)))
    callbacks = verify.commit_callbacks(owner, world)
    callbacks["check"](None, ((0, 4), (1, 0)))
    callbacks["apply"](None, ((0, 4), (1, 0)))
    assert callbacks["fence"](4) is True
    assert events == [("validate", (4, 0)), ("apply", (4, 0)), ("check",), ("yield", 0), ("check",)]


def test_comparator_requires_exact_packed_receipts_and_measures_continuation(tmp_path, monkeypatch):
    monkeypatch.setattr(verify.actor, "VOCAB", 8)
    keep = (2, 0)
    plan = verify.verify_plan(tuple(value % 8 for value in range(160)), 2, keep)
    prompt, packed, accepted, continued = plan
    records = []
    for rank in range(8):
        rank_record = {"rank": rank, "pid": 100 + rank}
        stage_identity = {
            "checkpoint": "same", "checkpoint_files": [], "model": {}, "source_sha256": {},
            "owned_layers": list(range(0, 20) if rank < 4 else range(20, 40)), "engram_owner": rank < 4,
            "compact_w576": True, "page_bytes": 32640 if rank < 4 else 21760,
            "sources": {"2": 2, "8": 2, "14": 2} if rank < 4 else {"20": 1},
            "pages": 130, "slot_grants": [[0, 1, 2], [3, 4, 5]],
            "local_experts": 384, "native": {}, "pages_retired": True,
        }
        for role in verify.ROLES:
            arm = {**stage_identity}
            temporal = {"history": "a" * 64 if rank < 4 else None,
                        "c2_committed": {layer: [129, 127] for layer in ("2", "8", "14")} if rank < 4 else {}}
            if role == verify.ROLES[0]:
                arm["restore"] = {"sequence": 0, "decisions": [[0, 2], [1, 0]], "changed_rejected_bytes": 1,
                                  "exact_window_restore": True, "temporal": temporal}
                frames = (("prefix", prompt), ("packed", packed), ("continued", continued))
            elif role == verify.ROLES[1]:
                frames = (("prefix", prompt), ("packed", packed))
            else:
                arm["temporal"] = temporal
                frames = (("prefix", prompt), ("accepted", accepted), ("continued", continued))
            for label, frame in frames:
                n = len(frame.ids)
                receipt = {"logical_sha256": sha256(verify.actor.logical_frame(frame)).hexdigest(),
                           "wire": {"peer": rank ^ 4, "rows": n, "bytes": n * verify.actor.WIRE_ROW_BYTES,
                                    "sha256": "a" * 64}}
                if rank >= 4 and frame.probes:
                    shape = (len(frame.probes), 2)
                    scores = np.full(shape, 0.25 if label == "continued" and role == verify.ROLES[0] else 0,
                                     dtype="<f4")
                    path = tmp_path / f"{role}-{rank}-{frame.label}.f32"
                    scores.tofile(path)
                    receipt["logits"] = {"path": path.name, "shape": list(shape), "sha256": verify.actor.digest(path)}
                arm[label] = receipt
            rank_record[role] = arm
        records.append(rank_record)
        verify.actor.write(tmp_path / f"rank-{rank}.json", rank_record)

    verdict = verify.compare(tmp_path, plan, keep, 4)
    assert verdict["same_shape_packed_wire_and_logits_exact"] and verdict["engram_history_and_c2_counts_match_accepted_replay"]
    assert verdict["accepted_ids"] == accepted.ids
    assert all(row["max_abs_logit_delta"] == 0.25 for row in verdict["continuation"])

    target = tmp_path / "rank-0.json"
    target.unlink()
    for role in verify.ROLES:
        records[0][role]["slot_grants"] = [[0, 1, 2], [2, 4, 5]]
    verify.actor.write(target, records[0])
    with pytest.raises(ValueError, match="stage ownership"):
        verify.compare(tmp_path, plan, keep, 4)

    target.unlink()
    for role in verify.ROLES:
        records[0][role]["slot_grants"] = [[0, 1, 2], [3, 4, 5]]
    wrong = {layer: [130, 127] for layer in ("2", "8", "14")}
    records[0][verify.ROLES[0]]["restore"]["temporal"]["c2_committed"] = wrong
    records[0][verify.ROLES[2]]["temporal"]["c2_committed"] = wrong
    verify.actor.write(target, records[0])
    with pytest.raises(ValueError, match="committed logical history"):
        verify.compare(tmp_path, plan, keep, 4)

    target.unlink()
    correct = {layer: [129, 127] for layer in ("2", "8", "14")}
    records[0][verify.ROLES[0]]["restore"]["temporal"]["c2_committed"] = correct
    records[0][verify.ROLES[2]]["temporal"]["c2_committed"] = correct
    verify.actor.write(target, records[0])
    target = tmp_path / "rank-4.json"
    target.unlink()
    records[4][verify.ROLES[0]]["restore"]["temporal"]["history"] = "rejected candidate leaked"
    verify.actor.write(target, records[4])
    with pytest.raises(ValueError, match="committed logical history"):
        verify.compare(tmp_path, plan, keep, 4)
