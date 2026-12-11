"""Fused abliteration (``--abliteration-lora``): adapter admission and the projection's algebra, on the CPU."""

import time
from pathlib import Path

import numpy as np
import pytest
import torch
from gguf_fixture import write

from tensorfold.families.qwen4_exp.abliteration import A_TOLERANCE, admit, residual_writers
from tensorfold.families.qwen4_exp.cuda.residual_edit import reference
from tensorfold.gguf_file import GGUFCheckpoint

HIDDEN, VOCAB, EXPERTS = 16, 8, 2
# Main layers 0 (DeltaNet + n-gram) and 1 (attention); layer 2 is the MTP block (nextn), whose writers are no site.
TARGET = {
    "token_embd.weight": (VOCAB, HIDDEN),
    "blk.0.ssm_out.weight": (HIDDEN, 12),
    "blk.0.ple_value.weight": (HIDDEN, 6),
    "blk.0.ffn_down_exps.weight": (EXPERTS, HIDDEN, 10),
    "blk.0.ffn_down_shexp.weight": (HIDDEN, 10),
    "blk.1.attn_output.weight": (HIDDEN, 12),
    "blk.1.ffn_down_exps.weight": (EXPERTS, HIDDEN, 10),
    "blk.1.ffn_down_shexp.weight": (HIDDEN, 10),
    "blk.2.attn_output.weight": (HIDDEN, 12),
    "blk.2.ffn_down_exps.weight": (EXPERTS, HIDDEN, 10),
    "blk.2.ffn_down_shexp.weight": (HIDDEN, 10),
}
SITES = [name for name in TARGET if not name.startswith("blk.2.")]
REAL_LORA = Path("/models/hf/qwen4-35b-a3b/lora/Qwen4-35B-A3B-Uncensored-LoRA.gguf")
REAL_TARGET = Path("/models/hf/qwen4-35b-a3b/gguf/Qwen4-35B-A3B-AD-Q5-Quality-00001-of-00002.gguf")


def _f32(array):
    return np.ascontiguousarray(array, dtype="<f4").view(np.uint8).reshape(-1)


def _weights(seed=3):
    rng = np.random.default_rng(seed)
    return {name: rng.standard_normal(shape).astype(np.float32) for name, shape in TARGET.items()}


def _target(path, weights, *, arch="qwen4exp"):
    tensors = [(name, w.shape, 0, _f32(w)) for name, w in weights.items()]
    return write(path, tensors, {"general.architecture": arch, "general.type": "model",
                                 f"{arch}.block_count": 3, f"{arch}.nextn_predict_layers": 1})


def _direction(seed=5):
    u = np.random.default_rng(seed).standard_normal(HIDDEN)
    return (u / np.linalg.norm(u)).astype(np.float32)


def _f16(array):
    return np.ascontiguousarray(array, dtype="<f2").view(np.uint8).reshape(-1)


def _adapter(path, weights, u, *, sites=SITES, arch="qwen4exp", rank=1, alpha=1.0, b_for=None, a_for=None,
             b_half=False):
    """A llama.cpp-layout abliteration adapter (NumPy order shapes; GGUF stores them reversed)."""
    tensors = []
    for site in sites:
        w = weights[site]
        b = u if b_for is None else b_for(site, u)
        if site == "token_embd.weight":
            a = -(w @ u)[:, None]
            bb = b[:, None]
        elif w.ndim == 3:
            a = -np.einsum("o,eoi->ei", u, w)[:, None, :]
            bb = np.broadcast_to(b[None, :, None], (w.shape[0], HIDDEN, 1))
        else:
            a = -(u @ w)[None, :]
            bb = b[:, None]
        if rank == 2:                               # a second, zero component: still not rank 1
            a = np.concatenate([a, np.zeros_like(a)], axis=-2 if site != "token_embd.weight" else -1)
            bb = np.concatenate([bb, np.zeros_like(bb)], axis=-1)
        if a_for is not None:
            a = a_for(site, a)
        b_tensor = (site + ".lora_b", bb.shape, 1, _f16(bb)) if b_half else (site + ".lora_b", bb.shape, 0, _f32(bb))
        tensors += [(site + ".lora_a", a.shape, 0, _f32(a)), b_tensor]
    return write(path, tensors, {"general.architecture": arch, "general.type": "adapter", "adapter.type": "lora",
                                 "adapter.lora_alpha": alpha})


@pytest.fixture
def model(tmp_path):
    weights = _weights()
    return weights, _target(tmp_path / "target.gguf", weights), _direction()


def test_admits_the_projection_adapter_with_llama_cpp_scale(model, tmp_path):
    weights, target, u = model
    edit = admit(_adapter(tmp_path / "a.gguf", weights, u, alpha=2.0), target, 1.8)
    assert edit.scale == pytest.approx(3.6) and edit.user_scale == 1.8 and edit.alpha == 2.0
    assert edit.sites[0] == "token_embd.weight" and set(edit.sites) == set(SITES)
    assert [site for site, _ in edit.checked] == list(edit.sites) and not edit.unchecked
    assert max(error for _, error in edit.checked) < 1e-6
    np.testing.assert_array_equal(edit.direction, u)
    assert edit.layer_kinds(0) == {"ssm_out", "ple_value", "ffn_down_exps", "ffn_down_shexp"}
    assert edit.layer_kinds(2) == frozenset()
    no_alpha = admit(_adapter(tmp_path / "b.gguf", weights, u, alpha=0.0), target, 1.8)
    assert no_alpha.scale == 1.8                      # llama.cpp: alpha 0 leaves the user scale alone
    assert no_alpha.identity["direction_sha256"] == edit.identity["direction_sha256"]


def test_writers_exclude_the_mtp_block(model):
    target = model[1]
    assert sorted(residual_writers(GGUFCheckpoint.open(target))) == sorted(SITES)


@pytest.mark.parametrize("case,match", [
    ("rank2", "not rank 1"),
    ("differing_b", "differs from the edit direction"),
    ("scaled_b", "not a unit vector"),
    ("missing", "missing"),
    ("extra_mtp", "extra"),
    ("wrong_arch", "architecture"),
    ("wrong_a", "not -\\(u\\^T W\\)"),
    ("half_b", "lora_b must be F32"),
])
def test_refuses_adapters_the_fused_form_does_not_equal(model, tmp_path, case, match):
    weights, target, u = model
    other = _direction(9)
    kwargs = {
        "rank2": {"rank": 2},
        "differing_b": {"b_for": lambda site, u: other if site == "blk.1.attn_output.weight" else u},
        "scaled_b": {"b_for": lambda site, u: 2 * u},
        "missing": {"sites": [s for s in SITES if s != "blk.0.ple_value.weight"]},
        "extra_mtp": {"sites": SITES + ["blk.2.attn_output.weight"]},
        "wrong_arch": {"arch": "qwen35"},
        "half_b": {"b_half": True},
        "wrong_a": {"a_for": lambda site, a: a * (1 + 3 * A_TOLERANCE) if site == "blk.0.ssm_out.weight" else a},
    }[case]
    with pytest.raises(ValueError, match=match):
        admit(_adapter(tmp_path / "bad.gguf", weights, u, **kwargs), target, 1.8)


def test_refuses_a_zero_or_nonfinite_scale_and_a_model_file(model, tmp_path):
    weights, target, u = model
    adapter = _adapter(tmp_path / "a.gguf", weights, u)
    for scale in (0.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite nonzero"):
            admit(adapter, target, scale)
    with pytest.raises(ValueError, match="not a GGUF LoRA adapter"):
        admit(target, target, 1.0)


def _close(actual, expected):
    """The projection computes in FP32 (one dot product of HIDDEN terms, then y - (s d) u): its error against a
    float64 oracle is a few FP32 roundings of the operands' magnitude, amplified by at most 1 + s; 64 eps covers
    HIDDEN = 16 accumulated terms with that factor."""
    bound = 64 * torch.finfo(torch.float32).eps * float(expected.abs().max())
    assert float((actual.double() - expected).abs().max()) <= bound


def test_projected_outputs_equal_explicitly_edited_weights():
    """P (W x) = (P W) x, sum_k w_k P y_k = P sum_k w_k y_k and sum_r P p_r = P sum_r p_r (P = I - s u u^T), and the
    embedding row (P e), each against float64 explicitly edited weights."""
    rng = np.random.default_rng(11)
    u32 = torch.tensor(_direction())
    u = u32.double()
    s = 1.8
    P = torch.eye(HIDDEN, dtype=torch.float64) - s * torch.outer(u, u)
    W = torch.tensor(rng.standard_normal((HIDDEN, 12)))
    x = torch.tensor(rng.standard_normal((5, 12)))
    _close(reference((x @ W.T).float(), u32, s), x @ (P @ W).T)
    slots, weights = torch.tensor(rng.standard_normal((5, 3, HIDDEN))), torch.tensor(rng.random((5, 3)))
    _close((reference(slots.float(), u32, s).double() * weights[..., None]).sum(1),
           (slots * weights[..., None]).sum(1) @ P.T)
    partials = torch.tensor(rng.standard_normal((8, 5, HIDDEN)))
    _close(reference(partials.float(), u32, s).double().sum(0), partials.sum(0) @ P.T)
    E = torch.tensor(rng.standard_normal((VOCAB, HIDDEN)))
    _close(reference(E.float(), u32, s), E @ P.T)
    # s = 1 removes the u component: rows end orthogonal to u
    assert float(reference(E.float(), u32, 1.0).double().matmul(u).abs().max()) < 1e-5


@pytest.mark.skipif(not (REAL_LORA.is_file() and REAL_TARGET.is_file()), reason="needs the Qwen4-35B-A3B files")
def test_real_uncensored_adapter_is_admitted_for_the_q5_target():
    started = time.perf_counter()
    edit = admit(REAL_LORA, REAL_TARGET, 1.8)
    seconds = time.perf_counter() - started
    assert len(edit.sites) == 122 and edit.scale == pytest.approx(1.8)
    kinds = {site.split(".")[-2] for site in edit.unchecked}
    assert kinds == {"ffn_down_exps", "token_embd"} and len(edit.unchecked) == 41        # Q6_K/Q5_K experts, Q8_0 table
    assert len(edit.checked) == 81                                                       # BF16 writers
    errors = dict(edit.checked)
    assert max(error for site, error in errors.items() if "ple_value" not in site) < 1e-5
    assert errors["blk.1.ple_value.weight"] < A_TOLERANCE
    expected = np.load("/scratch/refusal-direction-u.npy") if Path("/scratch/refusal-direction-u.npy").is_file() else None
    if expected is not None:
        np.testing.assert_array_equal(edit.direction, expected.astype(np.float32))
    print(edit.describe(), f"admission {seconds:.2f} s")


def test_engine_factory_admits_before_the_engine_and_refuses_a_lone_scale(model, tmp_path, monkeypatch):
    import tensorfold.families.qwen4_exp as family
    import tensorfold.families.qwen4_exp.cuda.serving_profiles as profiles
    from tensorfold.families.qwen4_exp.cuda import engine

    weights, target, u = model
    adapter = _adapter(tmp_path / "a.gguf", weights, u)
    monkeypatch.setattr(profiles, "validate_service_options", lambda *a: None)
    calls = []
    monkeypatch.setattr(engine, "FlashNextEngine", lambda directory, **kw: calls.append(kw) or kw)
    options = family.cuda_engine(str(target), no_drafts=True, kv_dtype="fp16", abliteration_lora=adapter,
                                 abliteration_scale=1.8)
    edit = options["residual_edit"]
    assert len(calls) == 1 and edit.scale == pytest.approx(1.8) and set(edit.sites) == set(SITES)
    family.cuda_engine(str(target), no_drafts=True, kv_dtype="fp16")
    assert "residual_edit" not in calls[-1]                 # off: the engine receives nothing new
    monkeypatch.setattr(engine, "FlashNextEngine", lambda *a, **kw: pytest.fail("refused options reached the engine"))
    with pytest.raises(ValueError, match="requires --abliteration-lora"):
        family.cuda_engine(str(target), no_drafts=True, kv_dtype="fp16", abliteration_scale=1.8)
    with pytest.raises(ValueError, match="does not edit exactly"):
        family.cuda_engine(str(target), no_drafts=True, kv_dtype="fp16",
                           abliteration_lora=_adapter(tmp_path / "b.gguf", weights, u, sites=SITES[1:]))


def test_cli_passes_the_flags():
    from tensorfold.cli import build_parser

    args = build_parser().parse_args(["serve", "m", "--abliteration-lora", "x.gguf", "--abliteration-scale", "1.8"])
    assert args.abliteration_lora == Path("x.gguf") and args.abliteration_scale == 1.8
    args = build_parser().parse_args(["serve", "m"])
    assert args.abliteration_lora is None and args.abliteration_scale is None
