"""CPU tests of the private vision frame and actual stage ownership contracts."""

from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import local_pipeline_actual as actor
import local_pipeline_vision_prefill as witness
from tensorfold.families.deepseek_v4.cuda import vision
from tensorfold.families.deepseek_v4.cuda.kernels import mhc_fused
from tensorfold.families.deepseek_v4.cuda.target import PipelineBoundary, Target
from tensorfold.families.deepseek_v4.cuda.weights import LocalPipelineStage


@pytest.fixture
def prepared(tmp_path):
    bias = np.arange(40 * 384, dtype="<f4").reshape(40, 384)
    bias_path = tmp_path / "bias.f32"
    bias_path.write_bytes(bias.tobytes())
    pixels = np.zeros((9, 3, 14, 14), dtype=np.uint8)
    image = vision.ImageFrame(pixels, 3, 3, sha256(pixels.tobytes()).hexdigest())
    prompt = vision.expand_placeholders((4, vision.IMAGE_TOKEN_ID, 5), [image])
    span = np.broadcast_to(np.arange(image.tokens, dtype="<f2")[:, None], (image.tokens, vision.OUT_DIM)).copy()
    data = span.tobytes()
    frame = witness.VisionPrefill.from_prepared(prompt, 0, 122, sha256(data).digest(), sha256(bias.tobytes()).digest())
    return frame, data, bias_path


def target_for(stage, pages):
    target = Target.__new__(Target)
    target.w = SimpleNamespace(stage=LocalPipelineStage(stage), rank=0, tp=4,
                               layers=[SimpleNamespace(attn_norm=None, hc=dict.fromkeys(("attn_fn", "attn_scale", "attn_base")))])
    target.g = SimpleNamespace(hc=4, layers=40, experts=384)
    target.device = torch.device("cpu")
    target.max_tokens, target.context, target.slots = 8192, 1_048_576, 2
    target.pool = SimpleNamespace(owned={0: pages})
    target.bias_vl = target.engram_trace = target.rotor_cache = None
    return target


def test_exact_vision_frame_binds_opaque_assets_row_positions_and_budget(prepared):
    frame, _, _ = prepared
    assert len(frame.ids) == 6 and frame.start == 1 and frame.end == 5
    asserts = [(dict(reply_tokens=121), None), (dict(slot=1), None),
               (dict(span_sha256=bytes(32)), None), (dict(bias_sha256=bytes(32)), None),
               (dict(image_sha256=bytes(32)), None), (dict(ids=(6, *frame.ids[1:])), None),
               (dict(start=0), "placeholder interval"), (dict(ids=(vision.IMAGE_TOKEN_ID, *frame.ids[1:])), "placeholder interval"),
               (dict(end=7), "invalid private"), (dict(reply_tokens=1_048_572), "invalid private")]
    for changes, error in asserts:
        if error:
            with pytest.raises(ValueError, match=error):
                replace(frame, **changes)
        else:
            assert replace(frame, **changes).wire() != frame.wire()


def test_same_frame_replaces_only_input_features_and_carries_mask_with_actual_boundary(prepared, monkeypatch):
    frame, data, bias = prepared
    a, b = target_for(0, [7, 12]), target_for(1, [8, 13])
    tokens = len(frame.ids)
    expected_mask = [False, True, True, True, True, False]
    hash_calls = []

    class Hash:
        def __call__(self, ids, positions, valid, *_args):
            assert ids.tolist() == list(frame.ids) and positions.tolist() == list(range(tokens))
            assert valid.tolist() == [not v for v in expected_mask]
            hash_calls.append("hash")
            return torch.zeros(tokens, 1, dtype=torch.int64)

        def commit_all(self, ids, positions, valid, *_args):
            assert valid.tolist() == [not v for v in expected_mask]
            hash_calls.append("commit")

    a.hash_state = Hash()
    a.embed = lambda ids: torch.full((tokens, 5120), 7.0, dtype=torch.float16)

    def stage0(st, stop):
        assert stop == a.units and st["step"].valid.all()
        assert st["step"].block_table.tolist() == [[7, 12]]
        assert st["image"].tolist() == expected_mask
        assert a.bias_vl[0, 3].item() == 3
        assert st["hidden"][:, 0, 0].tolist() == [7.0, 0.0, 1.0, 2.0, 3.0, 7.0]
        st["boundary"] = PipelineBoundary(0, tokens, st["hidden"], torch.zeros(tokens, 5120, dtype=torch.float16),
                                          st["pre"], torch.ones(tokens, 4), torch.zeros(tokens, 4, 4))

    def stage1(st, stop):
        assert stop == b.units and st["step"].valid.all()
        assert st["step"].block_table.tolist() == [[8, 13]]
        assert st["image"].tolist() == expected_mask and st["step"].positions.tolist() == list(range(tokens))
        assert st["step"].features is None and st["step"].image_rows is None and st["hashes"] is None
        assert b.bias_vl[20, 3].item() == 7683

    a.layers, b.layers = stage0, stage1
    b.end = lambda _state, rows: rows.tolist()
    monkeypatch.setattr(mhc_fused, "hc_transition", lambda *_args: (torch.zeros(tokens, 5120), object()))
    received, history = [], []

    class Decode:
        def __init__(self, input_stage):
            self.input = input_stage

        def execute(self, sequence, count, wire, rows, compute):
            assert sequence == 7 and count == tokens and rows[0].source == tokens - 1
            history.append(wire)
            if self.input:
                received.append(compute(None, ()))
                return None
            assert wire == history[0]
            return compute(received[0], (rows[0].source,))

    assert witness.execute(Decode(True), 7, a, frame, span_bytes=data, bias_file=bias) is None
    assert witness.execute(Decode(False), 7, b, frame, span_bytes=None, bias_file=bias) == [tokens - 1]
    assert received[0]._consumed and hash_calls == ["hash", "commit"]


def test_bad_span_bias_owner_and_grant_fail_before_admission(prepared):
    frame, data, bias = prepared
    a, b = target_for(0, [7, 12]), target_for(1, [8, 13])

    class Unused:
        def execute(self, *_args):
            pytest.fail("invalid vision frame reached stage agreement")

    with pytest.raises(ValueError, match="agreed FP16 asset"):
        witness.execute(Unused(), 0, a, frame, span_bytes=data[:-1] + b"\xff", bias_file=bias)
    with pytest.raises(ValueError, match="agreed asset"):
        witness.execute(Unused(), 0, a, replace(frame, bias_sha256=bytes(32)), span_bytes=data, bias_file=bias)
    with pytest.raises(ValueError, match="must not retain"):
        witness.execute(Unused(), 0, b, frame, span_bytes=data, bias_file=bias)
    with pytest.raises(ValueError, match="shared grant"):
        witness.execute(Unused(), 0, target_for(0, [7]), frame, span_bytes=data, bias_file=bias)
    span = np.full((4, 5120), float("nan"), dtype="<f2").tobytes()
    with pytest.raises(ValueError, match="span must be finite"):
        witness.execute(Unused(), 0, a, replace(frame, span_sha256=sha256(span).digest()), span_bytes=span, bias_file=bias)
    assert a.bias_vl is None and b.bias_vl is None


def test_unadmitted_frame_does_not_touch_target_and_private_stage_rejects_wrong_shape(prepared):
    frame, data, bias = prepared
    a = target_for(0, [7, 12])

    class Refused:
        def execute(self, sequence, tokens, wire, rows, compute):
            assert wire == frame.wire()
            raise RuntimeError("different rank vision identity")

    with pytest.raises(RuntimeError, match="different rank"):
        witness.execute(Refused(), 0, a, frame, span_bytes=data, bias_file=bias)
    assert a.bias_vl is None
    request = actor.Frame("pixels", ((0, 0, len(frame.ids)),), frame.ids, ())
    step = actor.step_for(a, request, [0, 0])
    a.bias_vl = torch.zeros(40, 384)
    with pytest.raises(ValueError, match="ordered distinct"):
        a.forward_stage(step, vision_rows=(1, 1))
    with pytest.raises(ValueError, match="contiguous FP16"):
        a.forward_stage(step, vision_rows=(1, 2), vision_features=torch.zeros(2, 5120))
    with pytest.raises(ValueError, match="fixed text stage"):
        a.forward_stage(replace(step, image=torch.zeros(len(frame.ids), dtype=torch.bool)))
