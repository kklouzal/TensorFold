"""Host tests for the native proposal/verdict witness's independent oracles."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import local_pipeline_proposal_verify as witness


@pytest.mark.parametrize("lanes,depth", [(1, 1), (1, 5), (2, 3), (2, 5)])
def test_packed_candidates_and_continuation_come_from_native_receipts(lanes, depth):
    tape = tuple(range(200))
    prefix = witness.prefix_frame(tape, lanes)
    assert prefix.ids == tape[:127] * lanes
    assert prefix.probes == tuple((126 + 127 * slot, None) for slot in range(lanes))
    anchors = tuple(800 + slot for slot in range(lanes))
    proposals = tuple(tuple(900 + lane * depth + row for row in range(depth)) for lane in range(lanes))
    packed = witness.pack_frame(anchors, proposals, depth)
    assert packed.ids == tuple(token for a, row in zip(anchors, proposals, strict=True) for token in (a, *row))
    emitted = tuple((*row[:depth - 1], 1000 + slot) for slot, row in enumerate(proposals))
    accepted, continued, keep = witness.accepted_frames(packed, emitted, tape)
    assert keep == (depth,) * lanes
    assert accepted.ids == tuple(token for a, row in zip(anchors, proposals, strict=True) for token in (a, *row[:-1]))
    assert continued.ids == tuple(row[-1] for row in emitted)
    assert continued.entries == tuple((slot, 127 + depth, 1) for slot in range(lanes))
    if depth > 1:
        with pytest.raises(ValueError, match="matching proposal prefix"):
            witness.accepted_frames(packed, ((444, 555), *emitted[1:]), tape)


def test_independent_oracle_checks_mixed_keyed_positions_and_room():
    lane_policies = witness.policies(2, "mixed")
    proposals = ((2, 3, 4), (5, 6, 7))
    logits = np.zeros((8, 16), dtype=np.float32)
    logits[np.arange(4), [2, 3, 4, 9]] = 1.

    def sampled(rows, positions, sampling):
        assert np.array_equal(rows, logits[4:])
        assert positions == (128, 129, 130, 131)
        assert (sampling.seed, sampling.temperature, sampling.top_k, sampling.top_p) == (20261129, 1., 0, 0.95)
        return [5, 11, 6, 7]

    assert witness.reference_verdict(logits, proposals, 3, lane_policies, sampled) == ((2, 3, 4), (5, 11))


def test_exchange_refuses_disagreement_before_using_rank_receipts():
    store = SimpleNamespace(multi_get=lambda _: [b"[[11,12]]", b"[[13,12]]", b"[[11,12]]", b"[[11,12]]"])
    world = SimpleNamespace(rank=0, store=store)
    fence = SimpleNamespace(wait=lambda: None)
    with pytest.raises(ValueError, match="ranks disagree"):
        witness.exchange_tokens(world, fence, "draft", (4, 5, 6, 7), None, 1, 2)


@pytest.mark.parametrize("changed", [None, "loaded identity", "shard incarnation"])
def test_stage_one_ft_reader_checks_loaded_identity_and_file_incarnation(monkeypatch, changed):
    from tensorfold.families.deepseek_v4.cuda import dspark_weights as dw
    from tensorfold.families.deepseek_v4.cuda.weights import LocalPipelineStage

    stage = LocalPipelineStage(1)
    target = SimpleNamespace(w=SimpleNamespace(rank=3, tp=4), g=SimpleNamespace(vocab=129280), device="test-device")
    identity = "/fixture/ft:['one.safetensors']"
    metadata = {"weights_identity": identity, "shards": [["/fixture/ft/one.safetensors", 1, 2, 3, 4, 5]]}
    weights = SimpleNamespace(identity="other" if changed == "loaded identity" else identity)
    seen = []

    def load(root, geometry, **kwargs):
        assert root == "/fixture" and geometry is target.g
        assert kwargs == {"rank": 3, "world": 4, "vocab_first": 96960, "device": target.device, "stage": stage}
        seen.append("load")
        return weights

    def check(root):
        assert root == "/fixture" and seen == ["load"]
        if changed == "shard incarnation":
            return {**metadata, "shards": [["/fixture/ft/one.safetensors", 1, 6, 3, 4, 5]]}
        return metadata

    monkeypatch.setattr(dw, "load_ft", load)
    monkeypatch.setattr(witness, "ft_metadata", check)
    if changed is None:
        assert witness.load_bound_ft("/fixture", target, stage, metadata) is weights
    else:
        with pytest.raises(ValueError, match="identity or file incarnation changed"):
            witness.load_bound_ft("/fixture", target, stage, metadata)


def test_native_prefix_uses_physical_tap_metadata_in_matching_slots(tmp_path, monkeypatch):
    from tensorfold.families.deepseek_v4.cuda import pipeline_decode
    from tensorfold.families.deepseek_v4.cuda.target import PipelineDraftOutput

    frame = witness.prefix_frame(tuple(range(200)), 2)
    wanted = tuple((row, row % 127) for row in range(254))
    positions = torch.tensor([pos for _, pos in wanted])
    taps = torch.ones(254, 4, dtype=torch.float16)
    raw = torch.ones(2, 8, dtype=torch.float32)
    notes = []

    class Decode:
        def __init__(self, *_args, **_kwargs):
            pass

        def execute(self, sequence, tokens, _, rows, compute, *, observe):
            assert (sequence, tokens) == (0, 254) and tuple(r.source for r in rows) == (126, 253)
            assert compute("boundary", (126, 253)) is raw
            observe("packet")

        def close(self):
            pass

    def forward(step, logits, *, boundary, draft_taps):
        assert step == "step" and boundary == "boundary" and draft_taps == wanted
        assert logits.tolist() == [126, 253]
        return PipelineDraftOutput(raw, tuple(range(254)), positions, taps)

    def insert(slots, actual_taps, actual_positions):
        assert slots.tolist() == [0] * 127 + [1] * 127
        assert actual_taps is taps and actual_positions is positions

    target = SimpleNamespace(device=torch.device("cpu"), c=object(), forward_stage=forward)
    head = SimpleNamespace(insert_context=insert, note_rows=lambda *args: notes.append(args),
                           covers=lambda slot, start, end, _pos: (slot, start, end) in notes,
                           ring=torch.zeros(3, 2))
    monkeypatch.setattr(pipeline_decode, "PipelineDecode", Decode)
    monkeypatch.setattr(witness.actor, "step_for", lambda *_args: "step")
    monkeypatch.setattr(witness.actor, "wire_receipt", lambda *_args: "wire")
    monkeypatch.setattr(witness.verify, "_record", lambda *args: args[-1])
    monkeypatch.setattr(witness, "exchange_tokens", lambda *_args: ((800,), (801,)))
    record, anchors, receipt = witness.native_prefix(
        4, tmp_path, target, SimpleNamespace(owns_input=False, owns_output=True), object(), object(), {},
        b"a" * 16, frame, head, (None, None))
    assert record is raw and anchors == (800, 801)
    assert notes == [(0, 0, 127), (1, 0, 127)]
    assert receipt["positions"] == positions.tolist() and receipt["rows"] == list(range(254))
