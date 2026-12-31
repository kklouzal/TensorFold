"""The Torch reference of Gemma 4 RotorQuant layout L1 against float64 attention (CPU).

Proves the layout's algebra (column parts, folded k_norm weight, rotated-basis values, one inverse rotation) is
exact attention without quantization, and that quantized L1 attention stays within the derived bound of the BF16
path's float64 oracle. The GPU tests hold the kernels to this reference.
"""

import pytest

torch = pytest.importorskip("torch")

import gemma_rotorquant_reference as ref

from providerone.families.gemma4.cuda.state import full_format
from providerone.families.qwen4_exp.cuda import rotorquant_ref as rq

FORMATS = ("rotorquant8-norm", "rotorquant-iso64-norm4")
EPS = 1e-6


def inverse_freq():
    inv = torch.pow(1e6, -torch.arange(0, 512, 2, dtype=torch.float32) / 512)
    inv[64:] = 0
    return inv


def stream(total, rows, seed, hk=2, heads=16):
    g = torch.Generator().manual_seed(seed)
    raw = (torch.randn(total, hk, 512, generator=g) * 3).to(torch.bfloat16)
    weight = (torch.randn(512, generator=g) * 0.3 + 1).to(torch.bfloat16)
    keys, values = ref.bf16_kv(raw, weight, inverse_freq(), torch.arange(total), EPS)
    # Production queries are RMS-normalized and RoPE'd: unit-RMS BF16 rows of that scale.
    q = torch.randn(rows, heads, 512, generator=g).to(torch.bfloat16)
    return keys, values, weight, q


def test_group_columns_partition_the_head_like_the_bf16_kernel_parts():
    cols = ref.group_columns()
    assert sorted(cols.flatten().tolist()) == list(range(512))
    # attention._global_columns: ca, cb = [0,64), [256,320); c0 = [64,192); c1 = [192,256) U [320,384); c2 = [384,512)
    assert cols[0].tolist() == [*range(64), *range(256, 320)]
    assert cols[1].tolist() == list(range(64, 192))
    assert cols[2].tolist() == [*range(192, 256), *range(320, 384)]
    assert cols[3].tolist() == list(range(384, 512))


@pytest.mark.parametrize("name", FORMATS)
def test_layout_algebra_is_exact_attention_without_quantization(name):
    """Float64, unquantized: folded scores and rotated values reproduce plain attention to rounding of float64
    and the FP32 rotation coefficients (forward then inverse: identity to 2^-23)."""
    keys, values, weight, q = stream(96, 8, seed=1)
    groups = ref.sources(keys, values).double()
    m, mi = ref.rotation(name), ref.rotation(name, inverse=True)
    assert torch.allclose(m @ mi, torch.eye(128, dtype=torch.float64), atol=2.0 ** -22)
    rotated = groups @ m
    cols = ref.group_columns()
    parts = q.double()[..., cols]
    parts[..., 1:, :] *= weight.double()[cols[1:]]
    folded = parts @ m
    positions = torch.arange(88, 96)
    exact_keys = values.double() * weight.double()
    exact_keys[..., cols[0]] = keys.double()[..., cols[0]]
    expected = ref.oracle(q, exact_keys, values, positions)
    scores_keys = torch.cat((rotated[:, :, 4:5], rotated[:, :, 1:4]), 2).repeat_interleave(8, 1)
    scores = torch.einsum("rhgc,khgc->hrk", folded, scores_keys)
    mask = torch.arange(96)[None, :] <= positions[:, None]
    p = torch.softmax(scores.masked_fill(~mask[None], float("-inf")), -1)
    out = torch.empty_like(expected)
    out[..., cols] = torch.einsum("hrk,khgc->rhgc", p, rotated[:, :, :4].repeat_interleave(8, 1)) @ mi
    assert (out - expected).abs().max() <= 2.0 ** -18 * values.double().abs().max()


@pytest.mark.parametrize("name", FORMATS)
def test_groups_encode_independently_in_group_major_order(name):
    keys, values, _, _ = stream(5, 1, seed=2)
    bits, variant = ref.codec(name)
    groups = ref.sources(keys, values)
    codes, scales = ref.encode(groups, name)
    width = 128 * bits // 8
    assert codes.shape == (5, 2, 5 * width) and scales.shape == (5, 2, 5)
    assert codes.numel() // 10 + scales.numel() * 4 // 10 == {8: 660, 4: 340}[bits]
    for g in range(5):
        alone, scale = rq.quantize_ref(groups[:, :, g], bits, variant)
        assert torch.equal(codes[..., g * width:(g + 1) * width], alone)
        assert torch.equal(scales[..., g], scale[..., 0])
    assert full_format(name).rotor.variant == variant


@pytest.mark.parametrize("name", FORMATS)
@pytest.mark.parametrize("seed", [3, 4])
def test_quantized_l1_attention_stays_within_the_derived_bound_of_the_bf16_oracle(name, seed):
    total, rows = 700, 16          # keys cross a 512-key chunk; the queries are the last rows
    keys, values, weight, q = stream(total, rows, seed)
    # Random unit-RMS queries score keys with standard deviation ~sqrt(512): a near-argmax softmax, where any
    # worst-case bound over the visible keys is vacuous. Scaling by 2^-4 (exact in BF16) gives scores of order one.
    q = q * 0.0625
    positions = torch.arange(total - rows, total)
    decoded = ref.decode(*ref.encode(ref.sources(keys, values), name), name)
    folded = ref.fold_queries(q, weight, name)
    got = ref.attention(folded, decoded, positions, name)
    expected = ref.oracle(q, keys, values, positions)
    bound = ref.quantization_bound(q, keys, values, decoded, weight, folded, positions, name)
    err = (got - expected).abs().amax(-1)
    assert (err <= bound).all(), (err.max().item(), bound.min().item())
    if name == "rotorquant8-norm":
        # Not vacuous for Q8: below the value scale. Q4's ~16x coarser codes make this worst-case-over-keys bound
        # exceed the value scale here; its quality gate is the model-level evaluation, not this bound.
        assert bound.max() < values.double().abs().max()
