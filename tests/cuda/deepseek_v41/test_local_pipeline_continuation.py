"""Host witnesses for bounded DeepSeek PP2 continuation receipts."""

from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest

import local_pipeline_actual as actor


def test_continuation_plan_and_feedback_build_causal_frames():
    prompt = tuple(range(actor.SHORT))
    first = actor.continuation_frame(prompt, 0)
    assert first.ids == prompt + prompt and first.entries == ((0, 0, 33), (1, 0, 33))
    assert first.probes == ((32, None), (65, None))
    default = actor.describe((first,), 4, True)
    opted = actor.describe((first,), 4, True, 3)
    assert "continuation" not in default and default["arms"] == opted["arms"]
    assert opted["continuation"]["rounds"] == 3 and opted["worker_timeout_s"] > default["worker_timeout_s"]

    data = {}

    def wait(keys, timeout):
        assert timeout.total_seconds() == 240 and all(key in data for key in keys)

    store = SimpleNamespace(set=data.__setitem__, get=data.__getitem__, wait=wait)
    choices = [SimpleNamespace(token=19), SimpleNamespace(token=7)]
    for rank in (0, 6):
        next_ids = actor.continuation_tokens(SimpleNamespace(rank=rank, store=store), "round-0",
                                             choices if rank == 0 else None)
        following = actor.continuation_frame(prompt, 1, next_ids)
        assert following.ids == (19, 7) and following.entries == ((0, 33, 1), (1, 33, 1))
        assert following.probes == ((0, None), (1, None))
    data["round-0"] = b"short"
    with pytest.raises(ValueError, match="handoff size"):
        actor.continuation_tokens(SimpleNamespace(rank=4, store=store), "round-0", None)


def test_replay_binds_choice_bits_to_independent_shards_and_later_frames(tmp_path, monkeypatch):
    monkeypatch.setattr(actor, "VOCAB", 8)
    scores = np.array([[0, 5, 0, 0, 5, 5, 0, 0], [1, 2, 3, 4, 5, 6, -7, 8]], dtype="<f4")
    prompt = (2,) * actor.SHORT
    wanted = (1, 6)
    frames = [actor.continuation_frame(prompt, 0), actor.continuation_frame(prompt, 1, wanted)]
    workers = []
    for rank in range(8):
        record = {"rank": rank, "pid": 100 + rank}
        stage_identity = {
            "checkpoint": "checkpoint", "checkpoint_files": [], "model": {}, "source_sha256": {},
            "owned_layers": list(range(0, 20) if rank < 4 else range(20, 40)), "engram_owner": rank < 4,
            "local_experts": 384, "compact_w576": True, "page_bytes": 32640 if rank < 4 else 21760,
            "sources": {}, "pages": 130, "slot_grants": [list(range(129)), [129]], "native": {},
            "pages_retired": True,
        }
        record["pp2"] = stage_identity
        for role in actor.CONTINUATION_ROLES:
            receipt = {**stage_identity, "frames": []}
            for frame in frames:
                n = len(frame.ids)
                row = {"logical_sha256": sha256(actor.logical_frame(frame)).hexdigest(), "wire": {
                    "peer": rank ^ 4, "rows": n, "bytes": n * actor.WIRE_ROW_BYTES, "sha256": "a" * 64,
                }}
                if rank == 0 and role == actor.CONTINUATION_ROLES[0]:
                    row["choices"] = [[1, 5.0], [6, -7.0]]
                if rank >= 4:
                    path = tmp_path / f"{role}-{rank}-{frame.label}.f32"
                    scores[:, (rank - 4) * 2:(rank - 3) * 2].tofile(path)
                    row["logits"] = {"path": path.name, "shape": [2, 2], "sha256": actor.digest(path)}
                receipt["frames"].append(row)
            record[role] = receipt
        workers.append(record)
        actor.write(tmp_path / f"rank-{rank}.json", record)

    sampled_positions = []

    def sampled(full, position):
        assert np.array_equal(full, scores[1])
        sampled_positions.append(position)
        return 6

    result = actor.compare_continuation(tmp_path, prompt, 2, sampled)
    assert sampled_positions == [33, 34] and all(row["tokens"] == wanted for row in result["rounds"])
    path = tmp_path / "rank-0.json"
    source = workers[0][actor.CONTINUATION_ROLES[0]]["frames"]
    path.unlink()
    source[1]["logical_sha256"] = "b" * 64
    actor.write(path, workers[0])
    with pytest.raises(ValueError, match="disagrees with the prior token"):
        actor.compare_continuation(tmp_path, prompt, 2, sampled)

    path.unlink()
    source[1]["logical_sha256"] = sha256(actor.logical_frame(frames[1])).hexdigest()
    source[0]["choices"][1][1] = -7.5
    actor.write(path, workers[0])
    with pytest.raises(ValueError, match="feedback differs from replay token or score"):
        actor.compare_continuation(tmp_path, prompt, 2, sampled)
