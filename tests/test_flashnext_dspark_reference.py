"""Independent tiny CPU FP64/scalar oracles for the DSpark reference equations (``dspark_reference``)."""

import math
from types import SimpleNamespace

import pytest
import torch
from test_flashnext_dspark_metadata import target, write_tiny

from providerone.families.qwen4_exp.cuda import dspark_reference as ref
from providerone.families.qwen4_exp.cuda.dspark_weights import load_reference


@pytest.fixture
def reference(tmp_path):
    config, _ = write_tiny(tmp_path)
    weights = load_reference(tmp_path, target=target(config), chunk_bytes=128)
    torch.manual_seed(23)
    embedding = (torch.randn(config.vocab, config.hidden) * 0.25).half()
    return SimpleNamespace(weights=weights, config=config, embedding=embedding)


def committed_context(reference, rows=3):
    """Target-derived context K/V for ``rows`` committed rows starting at position 0."""
    torch.manual_seed(29)
    features = torch.randn(rows, len(reference.config.taps) * reference.config.hidden).half() * 0.1
    return ref.context_kv(reference.weights, features, 0)


def test_gqa_attention_matches_scalar_fp64_and_is_bidirectional():
    torch.manual_seed(31)
    q = torch.randn(3, 4, 4).half() * 0.2
    k = torch.randn(5, 2, 4).half() * 0.2
    v = torch.randn(5, 2, 4).half()
    out = ref.attend(q, k, v).double().reshape(3, 4, 4)
    expected = torch.empty_like(out)
    for row in range(3):
        for head in range(4):
            kv = head // 2
            logits = [sum(float(q[row, head, d]) * float(k[col, kv, d]) for d in range(4)) / 2 for col in range(5)]
            denom = sum(math.exp(x - max(logits)) for x in logits)
            for dim in range(4):
                expected[row, head, dim] = sum(
                    math.exp(logits[col] - max(logits)) / denom * float(v[col, kv, dim]) for col in range(5)
                )
    torch.testing.assert_close(out, expected, rtol=0.001, atol=5e-5)
    changed = v.clone()
    changed[-1] += 2
    assert not torch.equal(ref.attend(q, k, v)[0], ref.attend(q, k, changed)[0])


def test_rope_matches_scalar_neox_and_ordinary_gamma():
    x = torch.tensor([[[1.0, 2.0, 3.0, 4.0]], [[0.5, 1.0, 1.5, 2.0]]], dtype=torch.float16)
    positions = torch.tensor([3, 11])
    out = ref.rope(x, positions, 10000)
    expected = x.clone()
    for row, p in enumerate(positions.tolist()):
        for d in range(2):
            angle = p * 10000 ** (-2 * d / 4)
            a, b = float(x[row, 0, d]), float(x[row, 0, d + 2])
            expected[row, 0, d] = a * math.cos(angle) - b * math.sin(angle)
            expected[row, 0, d + 2] = a * math.sin(angle) + b * math.cos(angle)
    assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))
    # Ordinary gamma=1 must not become the stock MTP centered parameter+1.
    torch.testing.assert_close(
        ref.rms(x, torch.ones(4), 1e-6).double(),
        x.double() / torch.sqrt(x.double().square().mean(-1, keepdim=True) + 1e-6),
        rtol=0.001,
        atol=0.0001,
    )


def test_context_kv_uses_projected_target_features(reference):
    torch.manual_seed(29)
    c = reference.config
    t = reference.weights.tensors
    features = torch.randn(3, len(c.taps) * c.hidden).half() * 0.1
    _keys, values = ref.context_kv(reference.weights, features, 0)
    # Independent FP64 projection, then explicit FP16 boundaries.
    projected = (features.double() @ t["fc.weight"].double().T).half()
    projected = (
        projected.double()
        / torch.sqrt(projected.double().square().mean(-1, keepdim=True) + c.eps)
        * t["hidden_norm.weight"].double()
    ).half()
    first_v = (projected.double() @ t["layers.0.self_attn.v_proj.weight"].double().T).half().view(3, 2, 4)
    assert torch.equal(values[0].view(torch.uint8), first_v.view(torch.uint8))


def test_fused_add_norm_keeps_unrounded_sum_for_variance():
    x = torch.tensor([[1.0, 0.0003]], dtype=torch.float16)
    res = torch.tensor([[0.0004, 1.0]], dtype=torch.float16)
    out, saved = ref.add_norm(x, res, torch.ones(2), 1e-6)
    value = x.double() + res.double()
    expected = (value / torch.sqrt(value.square().mean(-1, keepdim=True) + 1e-6)).half()
    assert torch.equal(saved, (x.float() + res.float()).half())
    assert torch.equal(out, expected)


def test_full_backbone_against_independent_fp64_block_oracle(reference):
    keys, values = committed_context(reference)
    length = keys.shape[1]
    c, t = reference.config, reference.weights.tensors
    x = reference.embedding[torch.tensor([4, c.mask, c.mask])]
    residual = None
    pos = list(range(length, length + 3))

    def mat(a, w):
        return (a.double() @ w.double().T).half()

    def norm(a, w):
        a = a.double()
        return (a / torch.sqrt(a.square().mean(-1, keepdim=True) + c.eps) * w.double()).half()

    def addnorm(a, r, w):
        value = a.double() if r is None else a.double() + r.double()
        return norm(value, w), a if r is None else value.half()

    def rotate(a):
        out = a.clone()
        for row, p in enumerate(pos):
            for head in range(a.shape[1]):
                for d in range(c.head_dim // 2):
                    angle = p * c.theta ** (-2 * d / c.head_dim)
                    u = float(a[row, head, d])
                    v = float(a[row, head, d + c.head_dim // 2])
                    out[row, head, d] = u * math.cos(angle) - v * math.sin(angle)
                    out[row, head, d + c.head_dim // 2] = u * math.sin(angle) + v * math.cos(angle)
        return out

    for layer in range(c.layers):
        base = f"layers.{layer}."
        ab = base + "self_attn."
        z, residual = addnorm(x, residual, t[base + "input_layernorm.weight"])
        q = rotate(norm(mat(z, t[ab + "q_proj.weight"]).view(3, c.heads, c.head_dim), t[ab + "q_norm.weight"]))
        k = rotate(norm(mat(z, t[ab + "k_proj.weight"]).view(3, c.kv_heads, c.head_dim), t[ab + "k_norm.weight"]))
        v = mat(z, t[ab + "v_proj.weight"]).view(3, c.kv_heads, c.head_dim)
        k = torch.cat((keys[layer], k))
        v = torch.cat((values[layer], v))
        att = torch.empty(3, c.heads, c.head_dim, dtype=torch.float16)
        for row in range(3):
            for head in range(c.heads):
                kh = head // (c.heads // c.kv_heads)
                scores = [
                    sum(float(q[row, head, d]) * float(k[col, kh, d]) for d in range(c.head_dim))
                    / math.sqrt(c.head_dim)
                    for col in range(k.shape[0])
                ]
                probs = [math.exp(s - max(scores)) for s in scores]
                denom = sum(probs)
                for d in range(c.head_dim):
                    att[row, head, d] = sum(probs[col] * float(v[col, kh, d]) / denom for col in range(k.shape[0]))
        x = mat(att.flatten(1), t[ab + "o_proj.weight"])
        z, residual = addnorm(x, residual, t[base + "post_attention_layernorm.weight"])
        gate = mat(z, t[base + "mlp.gate_proj.weight"]).double()
        up = mat(z, t[base + "mlp.up_proj.weight"]).double()
        active = (gate / (1 + (-gate).exp()) * up).half()
        x = mat(active, t[base + "mlp.down_proj.weight"])
    expected = addnorm(x, residual, t["norm.weight"])[0]
    actual = ref.block_hidden(
        reference.weights, reference.embedding[torch.tensor([4, c.mask, c.mask])], keys, values, length
    )
    torch.testing.assert_close(actual, expected, rtol=0.001, atol=5e-5)


def test_reference_components_never_initialize_cuda(reference):
    assert not torch.cuda.is_initialized()
    keys, values = committed_context(reference)
    c = reference.config
    ref.block_hidden(reference.weights, reference.embedding[torch.tensor([4, c.mask, c.mask])], keys, values, 3)
    assert not torch.cuda.is_initialized()


def test_context_piece_and_row_regrouping_keep_identical_stored_bytes(reference):
    torch.manual_seed(41)
    features = torch.randn(4, len(reference.config.taps) * reference.config.hidden).half()
    batched = ref.context_kv(reference.weights, features, 0)
    singles = [ref.context_kv(reference.weights, features[i : i + 1], i) for i in range(4)]
    for side in range(2):
        serial = torch.cat([value[side] for value in singles], dim=1)
        assert torch.equal(batched[side].view(torch.uint8), serial.view(torch.uint8))
