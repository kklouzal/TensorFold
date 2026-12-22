"""CPU checks of the DeepSeek-V4.1 DSpark head loader pieces (decode tables, layout, index reader, verification)."""

from dataclasses import replace
import json
import math
import struct
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensorfold.cuda.sm70 import mxfp4_ds41 as mx
from tensorfold.families.deepseek_v4.cuda import dspark_weights as dw


def test_target_verify_validates_static_shape_and_masks_a_local_step_before_snapshot():
    from tensorfold.families.deepseek_v4.cuda.speculation import MAX_ROWS, Speculation
    from tensorfold.families.deepseek_v4.cuda.target import Step, Target

    events = []

    class Hash:
        history = torch.empty(3, 4, dtype=torch.int64)
        max_tokens = 8

        def __call__(self, ids, _positions, valid, *_metadata):
            events.append(("hash", valid))
            return torch.empty(len(ids), 2, 24, dtype=torch.int64)

        def commit_all(self, *_args):
            events.append(("commit", None))

    target = Target.__new__(Target)
    target.g = SimpleNamespace(hc=4)
    target.hc_pre0 = torch.eye(1, 4)
    target.slots = 3
    target.hash_state = Hash()
    target.rotor_cache, target.native_hc = object(), False
    target.engram_trace = None
    target.embed = lambda ids: torch.empty(len(ids), 512, dtype=torch.float16)
    spec = Speculation.__new__(Speculation)
    spec._target = target
    spec.slots, spec.max_rows = 2, MAX_ROWS
    spec.hash_state = target.hash_state
    spec.snapshot_hash = lambda step: events.append(("snapshot", step))
    staged = Step(ids=torch.arange(4), positions=torch.tensor([127, 128, 0, 1]),
                  valid=torch.ones(4, dtype=torch.bool), token_req=torch.tensor([0, 0, 1, 1], dtype=torch.int32),
                  qsl=torch.tensor([0, 2, 4], dtype=torch.int32), qsl_cpu=[0, 2, 4], num_reqs=2,
                  req_slot=torch.tensor([0, 2] + [2] * 8, dtype=torch.int32),
                  block_table=torch.tensor([[0], [-1]], dtype=torch.int32), prefill=[], decode_index=None, spec=spec)

    with pytest.raises(ValueError, match="belongs to another target"):
        Target.begin(SimpleNamespace(g=target.g), staged)
    for kwargs, error in (
        ({"qsl_cpu": [0, 0, 4]}, "bounded token rows"),
        ({"qsl_cpu": [0, 2, 3]}, "bounded token rows"),
        ({"single_token_slots": True}, "bounded token rows"),
        ({"token_req": staged.token_req.long()}, "row metadata"),
        ({"req_slot": staged.req_slot[:1]}, "slot and page tables"),
        ({"image": staged.valid}, "text decode step"),
    ):
        with pytest.raises(ValueError, match=error):
            target.begin(replace(staged, **kwargs))
    assert events == []

    result = target.begin(staged)
    assert [name for name, _ in events] == ["hash", "snapshot"]
    updated = result["step"]
    assert updated is not staged and updated is events[1][1]
    assert updated.valid is events[0][1] is result["shared"]["rotor_valid"]
    assert updated.valid.tolist() == [True, True, False, False] and staged.valid.all()
    assert updated.ids is staged.ids and updated.req_slot is staged.req_slot

    events.clear()
    ordinary = replace(staged, spec=None)
    result = target.begin(ordinary)
    assert [name for name, _ in events] == ["hash", "commit"]
    assert result["step"] is ordinary and result["shared"]["rotor_valid"] is ordinary.valid


def e4m3fn(code):
    sign = -1.0 if code & 0x80 else 1.0
    e, m = (code >> 3) & 15, code & 7
    return sign * (m / 8 * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7))


def test_fp8_block_decode_every_code_and_scale():
    valid = np.array([c for c in range(256) if (c & 0x7F) != 0x7F], dtype=np.uint8)
    codes = np.resize(valid, (32, 64))                           # every finite code, in two 32x32 blocks
    scales = np.array([[0, 140]], dtype=np.uint8)
    got = dw.fp8_block_decode(codes, scales)
    for (r, c), code in np.ndenumerate(codes):
        assert float(got[r, c]) == e4m3fn(int(code)) * 2.0 ** (int(scales[r // 32, c // 32]) - 127)
    with pytest.raises(ValueError):
        dw.fp8_block_decode(np.full((32, 32), 0x7F, dtype=np.uint8), np.zeros((1, 1), dtype=np.uint8))


def test_audit_counts_fp16_effects():
    exact = torch.tensor([1.0, 2.0 ** -20, 2.0 ** -26, 70000.0, 1 + 2.0 ** -12, -0.0])
    half, a = dw.audit_fp16("t", "F32", exact)
    assert half.dtype == torch.float16
    assert (a.overflow, a.flushed, a.subnormal, a.nonzero) == (1, 1, 1, 5)
    assert a.inexact == 3          # overflow, flush and the 1 + 2^-12 rounding


def test_mxfp4_decode_table():
    codes = torch.arange(256, dtype=torch.uint8).view(1, 16, 16).reshape(16, 16)
    scales = torch.full((16, 1), 127 - 3, dtype=torch.uint8)
    got = mx.decode(codes, scales, torch.float64)
    for r in range(16):
        for j in range(16):
            b = int(codes[r, j])
            assert got[r, 2 * j] == mx.E2M1[b & 15] / 8 and got[r, 2 * j + 1] == mx.E2M1[b >> 4] / 8


def test_mxfp4_from_gguf_inverts_llama_cpp_block_repack():
    """llama.cpp ``repack_mxfp4_blocks``: per 32-element group one scale byte, then byte j = element j (low nibble)
    | element j + 16 (high); this lane keeps byte k = element 2k | element 2k + 1."""
    gen = torch.Generator().manual_seed(7)
    rows, groups = 5, 3
    elements = torch.randint(0, 16, (rows, groups, 32), generator=gen, dtype=torch.uint8)
    scales = torch.randint(0, 256, (rows, groups), generator=gen, dtype=torch.uint8)
    lane = (elements[..., 0::2] | (elements[..., 1::2] << 4)).flatten(-2)
    blocks = torch.cat((scales[..., None], elements[..., :16] | (elements[..., 16:] << 4)), dim=-1)
    codes, got_scales = dw.mxfp4_from_gguf(blocks)
    assert torch.equal(codes, lane) and torch.equal(got_scales, scales)
    assert torch.equal(mx.decode(codes, got_scales, torch.float64), mx.decode(lane, scales, torch.float64))


def _dflash_metadata():
    a = "dflash."
    return {"general.architecture": "dflash", a + "block_count": 3, a + "embedding_length": 5120,
            a + "feed_forward_length": 2304, a + "expert_feed_forward_length": 2304, a + "attention.head_count": 64,
            a + "attention.head_count_kv": 1, a + "attention.key_length": 512, a + "attention.value_length": 512,
            a + "attention.q_lora_rank": 1280, a + "attention.sliding_window": 128,
            a + "attention.output_group_count": 8, a + "attention.output_lora_rank": 1024,
            a + "attention.compress_ratios": (0, 0, 0), a + "rope.dimension_count": 64, a + "expert_count": 128,
            a + "expert_used_count": 3, a + "expert_shared_count": 1, a + "expert_weights_norm": True,
            a + "expert_gating_func": 4, a + "hyper_connection.count": 4,
            a + "hyper_connection.sinkhorn_iterations": 20, a + "hyper_connection.single_pass": True,
            a + "block_size": 5, a + "target_layers": (37, 38, 39), a + "has_confidence_head": True,
            a + "expert_weights_scale": 1.5, a + "rope.freq_base": 10000.0,
            a + "attention.layer_norm_rms_epsilon": 9.999999682655225e-21,
            a + "hyper_connection.epsilon": 9.999999974752427e-07, a + "swiglu_clamp_exp": (10.0,) * 3,
            a + "swiglu_clamp_shexp": (10.0,) * 3, "tokenizer.ggml.tokens": ("",) * 129280}


@pytest.mark.parametrize("key, value", [(None, None), ("dflash.target_layers", (36, 37, 38)),
                                        ("dflash.block_size", 4), ("dflash.expert_gating_func", 2),
                                        ("dflash.hyper_connection.single_pass", 1),
                                        ("dflash.rope.freq_base", 50000.0), ("tokenizer.ggml.mask_token_id", 2),
                                        ("dflash.sample_from_anchor", False)])
def test_dspark_gguf_metadata_admits_only_the_v41_head(key, value):
    metadata = _dflash_metadata()
    if key is None:
        dw.check_gguf_metadata(metadata)
        dw.check_gguf_metadata(metadata | {"tokenizer.ggml.mask_token_id": dw.NOISE, "dflash.sample_from_anchor": True})
        return
    metadata[key] = value
    with pytest.raises(ValueError, match="differs from the admitted V4.1 DSpark head"):
        dw.check_gguf_metadata(metadata)


def test_layout_partitions_every_rank():
    seen_experts = {}
    for rank in range(8):
        lay = dw.Layout(rank, 8, 4)
        assert lay.heads == 8 and len(lay.experts) == 64 and len(lay.expert_rows) == 576
        for e in lay.experts:
            seen_experts.setdefault(e, set()).add((lay.expert_rows.start, lay.expert_rows.stop))
    assert sorted(seen_experts) == list(range(128))
    assert all(len(v) == 4 and sorted(v)[0][0] == 0 and sorted(v)[-1][1] == 2304 for v in seen_experts.values())
    one = dw.Layout()
    assert one.heads == 64 and len(one.experts) == 128 and len(one.expert_rows) == 2304
    with pytest.raises(ValueError):
        dw.Layout(0, 8, 1)


def write_checkpoint(tmp_path, tensors):
    header, blobs, offset = {}, [], 0
    for name, (kind, arr) in tensors.items():
        raw = arr.tobytes()
        header[name] = {"dtype": kind, "shape": list(arr.shape), "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    body = json.dumps(header).encode()
    (tmp_path / "x.safetensors").write_bytes(struct.pack("<Q", len(body)) + body + b"".join(blobs))
    index = {name: "x.safetensors" for name in tensors}
    index["embed"] = "missing.safetensors"
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    return dw.Checkpoint(tmp_path)


def test_checkpoint_reader_index(tmp_path):
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    b = np.array([1, 2, 3], dtype=np.uint8)
    ck = write_checkpoint(tmp_path, {"mtp.0.a": ("F32", a), "mtp.0.b": ("U8", b)})
    assert np.array_equal(ck.array("mtp.0.a"), a) and ck.shape("mtp.0.b") == (3,)
    assert math.prod(ck.shape("mtp.0.a")) == 6


def test_dense_owned_blocks_decode_to_exact_full_bank_slices(tmp_path):
    name = "mtp.0.dense"
    finite_codes = [code for code in range(256) if code & 0x7f != 0x7f]
    codes = np.resize(np.array(finite_codes, dtype=np.uint8), (65, 70))
    scales = np.array([[0, 100, 120], [101, 117, 127], [106, 129, 130]], dtype=np.uint8)
    ck = write_checkpoint(tmp_path, {name + ".weight": ("F8_E4M3", codes), name + ".scale": ("F8_E8M0", scales)})
    full = dw.fp8_block_decode(codes, scales).half().view(torch.int16)
    for rows, cols in ((None, None), (slice(32, 64), None), (None, slice(32, 64)), (slice(32, 65), slice(64, 70))):
        part_codes, part_scales = dw._dense_fp8_arrays(ck, name, codes.shape, rows, cols)
        assert np.shares_memory(part_codes, ck.array(name + ".weight")) and not part_codes.flags.writeable
        assert np.shares_memory(part_scales, ck.array(name + ".scale")) and not part_scales.flags.writeable
        got = dw.fp8_block_decode(part_codes, part_scales).half()
        assert got.untyped_storage().nbytes() == got.numel() * got.element_size()
        assert torch.equal(got.view(torch.int16), full[rows or slice(None), cols or slice(None)])
    with pytest.raises(ValueError, match="invalid FP8 block ownership"):
        dw._dense_fp8_arrays(ck, name, codes.shape, slice(31, 64), None)


def test_dense_owned_blocks_validate_full_scale_metadata(tmp_path):
    name = "mtp.0.dense"
    codes = np.zeros((64, 64), dtype=np.uint8)
    scales = np.full((1, 2), 127, dtype=np.uint8)
    ck = write_checkpoint(tmp_path, {name + ".weight": ("F8_E4M3", codes), name + ".scale": ("F8_E8M0", scales)})
    with pytest.raises(ValueError, match="FP8 weight shape"):
        dw._dense_fp8_arrays(ck, name, (32, 64), slice(0, 32), None)
    with pytest.raises(ValueError, match="scales do not cover"):
        dw._dense_fp8_arrays(ck, name, codes.shape, slice(0, 32), None)


def test_greedy_draft_depth_keeps_full_projection_and_markov_prefix():
    from tensorfold.families.deepseek_v4.cuda.dspark_head import DSparkHead

    b, vocab = 3, 13
    anchors = torch.arange(2 * b)[::2]
    positions = torch.arange(2 * b)[1::2]
    slots = torch.arange(2 * b)[::2]
    hidden = torch.full((b * dw.BLOCK, dw.HIDDEN), 0.12345, dtype=torch.float32)
    normalized = hidden * 1.25
    base = torch.arange(b * dw.BLOCK * (vocab + 1), dtype=torch.float32).view(-1, vocab + 1)[:, 1:]
    norm_weight, embed = object(), object()
    state = DSparkHead.__new__(DSparkHead)
    state.fused = state.tokens = None
    state.device = torch.device("cpu")
    state.w = SimpleNamespace(norm=norm_weight)
    calls, steps = [], []

    def forward(ids, pos, slot_ids, embedding, *, depth):
        assert (ids is anchors and pos is positions and slot_ids is slots and embedding is embed)
        assert all(not t.is_contiguous() for t in (ids, pos, slot_ids))
        calls.append(("forward", depth))
        return hidden

    def norm(h, weight, dtype=None):
        assert h is hidden and weight is norm_weight and dtype == torch.float16
        calls.append("norm")
        return normalized.half()

    def head(h):
        assert h.dtype == torch.float16 and h.shape == (b * dw.BLOCK, dw.HIDDEN)
        assert torch.equal(h, normalized.half())
        calls.append("head")
        return base

    def step(rows, previous, noise=None, offset=0, out=None):
        assert rows.shape == (b, vocab) and rows.stride() == ((vocab + 1) * dw.BLOCK, 1)
        assert not rows.is_contiguous()
        # the step's token lands in its own draft column (offset = its distance from the anchor)
        assert offset == len(steps) + 1 and out.shape == (b,) and out.storage_offset() == offset - 1
        calls.append("markov")
        steps.append((rows.clone(), previous.clone()))
        return out.copy_((rows[:, 0].to(torch.int64) + previous * 3) % 97)

    state.forward = forward
    state._norm = norm
    state._sharded = lambda: SimpleNamespace(step=step)
    args = anchors, positions, slots, embed, head
    full = state.draft(*args)
    assert full.shape == (b, dw.BLOCK) and full.dtype == torch.int64
    assert calls == [("forward", dw.BLOCK), "norm", "head"] + ["markov"] * dw.BLOCK
    full_steps = steps.copy()
    for i, (rows, previous) in enumerate(full_steps):
        assert torch.equal(rows, base.view(b, dw.BLOCK, vocab)[:, i])
        assert torch.equal(previous, anchors if i == 0 else full[:, i - 1])

    for depth in range(1, dw.BLOCK + 1):
        calls.clear()
        steps.clear()
        drafted = state.draft(*args, depth=depth)
        assert drafted.dtype == full.dtype and torch.equal(drafted, full[:, :depth])
        assert calls == [("forward", depth), "norm", "head"] + ["markov"] * depth
        for (rows, previous), (expected_rows, expected_previous) in zip(steps, full_steps[:depth], strict=True):
            assert torch.equal(rows, expected_rows) and torch.equal(previous, expected_previous)

    calls.clear()
    for depth in (0, -1, dw.BLOCK + 1, True, 3.0, None):
        with pytest.raises(ValueError, match="DSpark draft depth must be an integer"):
            state.draft(*args, depth=depth)
    assert not calls
