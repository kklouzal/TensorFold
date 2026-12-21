"""DSpark glue kernels (``dspark_stage0_kernels``) are bit-identical to the torch expressions they replaced.

The oracle below is the pre-glue code verbatim (``dspark_stage0`` and ``dspark_head`` at 91c1a685: requestwise
attention with the head's window gather, mHC mixes/collapse/expand, the head's FP32 RMS, the MoE local-id glue and
the FP32 sum of the routed and shared expert halves). Every output is compared bit for bit (NaN only by position)
over random and adverse inputs: FP16 overflow and underflow, zeros, block maxima at 448 * 2^k, every FP16 value
through the attention output's FP16 cut / inverse RoPE / QDQ, windows partly or fully masked, one and several
requests, one and two output groups. Exception: the attention rows (dspark_stage0_kernels.stage_attention, one
launch with its own FP32 accumulations) are bounded against an FP64 evaluation instead, and the requestwise identity
test runs them inside its oracle on the oracle's operands.

On CUDA this is the gate (run it on the V100 serving stack: the pinned torch/Triton enables the fused mHC loop).
Under TRITON_INTERPRET=1 the same comparisons run on CPU (necessary, not sufficient: CPU ATen reductions and the
interpreter's NumPy arithmetic are not the GPU's); the pinned-stack mHC case is CUDA only.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from tensorfold.families.deepseek_v4.cuda import dspark_stage0 as stage0

INTERPRET = os.environ.get("TRITON_INTERPRET", "0") == "1"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
pytestmark = pytest.mark.skipif(DEVICE == "cpu" and not INTERPRET, reason="CUDA or TRITON_INTERPRET=1 required")

EPS = 1e-20
RING = 256
WINDOW = 128


# ------------------------------------------------------------------------------------------- oracle (91c1a685)
def _rms(x, weight):
    values = x.float()
    return (values * torch.rsqrt(values.square().mean(-1, keepdim=True) + EPS) * weight).to(x.dtype)


def _shared(rows, matrix):
    return (rows.reshape(-1, rows.shape[-1]) @ matrix).view(*rows.shape[:-1], matrix.shape[-1])


def _rope(x, cos, sin):
    shape = x.shape[:2] + (1,) * (x.ndim - 3) + (32,)
    cos, sin = cos.view(shape), sin.view(shape)
    a, b = x[..., -64::2].float(), x[..., -63::2].float()
    out = x.clone()
    out[..., -64::2] = (a * cos - b * sin).half()
    out[..., -63::2] = (a * sin + b * cos).half()
    return out


def _qdq(x):
    values = x.float().view(*x.shape[:-1], -1, 128)
    amax = values.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    mantissa, exponent = torch.frexp(amax / 448.0)
    scale = torch.ldexp(torch.ones_like(mantissa), torch.where(mantissa == 0.5, exponent - 1, exponent))
    codes = (values / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    return (codes.float() * scale).view(x.shape).half()


def _mixes(residual, fn, scale, base, *, iters=20, eps=1e-6):
    flat = residual.flatten(2)
    mixed = _shared(flat, fn.t()) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + EPS)
    pre = torch.sigmoid(mixed[..., :4] * scale[0] + base[:4]) + eps
    post = 2 * torch.sigmoid(mixed[..., 4:8] * scale[1] + base[4:8])
    comb = torch.softmax((mixed[..., 8:] * scale[2] + base[8:]).view(*mixed.shape[:-1], 4, 4), -1)
    comb = comb + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb


def _collapse(residual, pre, weight):
    return _rms((residual * pre[..., None]).sum(-2), weight).half()


def _expand(x, residual, post, comb):
    return torch.einsum("btij,btih->btjh", comb, residual) + post[..., None] * x[:, :, None].float()


def _attention_rows(q, kv, window, live, sink):
    b, n, heads, dim = q.shape
    keys = torch.cat((torch.where(live[..., None], window, torch.zeros_like(window)), kv), 1).float()
    valid = torch.cat((live, torch.ones(b, n, dtype=torch.bool, device=kv.device)), 1)
    scores = torch.bmm(q.float().view(b, n * heads, dim), keys.transpose(1, 2)) * 512 ** -0.5
    scores = scores.view(b, n, heads, -1).masked_fill(~valid[:, None, None], float("-inf"))
    sink = sink.view(1, 1, -1, 1)
    maximum = torch.maximum(scores.amax(-1, keepdim=True), sink)
    numerator = torch.exp(scores - maximum)
    probability = (numerator / (numerator.sum(-1, keepdim=True) + torch.exp(sink - maximum))).half()
    return torch.bmm(probability.float().view(b, n * heads, -1), keys).half().view(b, n, heads, dim)


def _matmul(rows, weight):
    return _shared(rows.float(), weight.float().t())


def _device_attention(q, kv, window, live, sink):
    """_attention_rows' operands through the device's stage_attention (its own FP32 summation orders: checked against
    FP64 by test_stage_attention_is_within_one_fp16_step_of_fp64, not bit for bit)."""
    from tensorfold.families.deepseek_v4.cuda import dspark_stage0_kernels as k

    b, n, heads, dim = q.shape
    keys = torch.cat((torch.where(live[..., None], window, torch.zeros_like(window)), kv), 1).contiguous()
    slots = torch.arange(b, dtype=torch.int64, device=q.device)
    anchor = torch.full((b,), WINDOW, dtype=torch.int64, device=q.device)
    # window_start per request from live (rows anchor-WINDOW+j, j < WINDOW; live is a suffix of the window)
    start = (WINDOW - live.sum(-1)).to(torch.int64)
    out = k.stage_attention(q.reshape(b, n * heads, dim).contiguous(), keys, sink, slots, anchor, start, n=n,
                            window=WINDOW, scale=512 ** -0.5)
    return out.view(b, n, heads, dim)


def _attention_partials(stage, inputs, positions, windows, live, freqs, gemm=_matmul, attention=_attention_rows):
    """``gemm(rows, bank) -> FP32``: the projection GEMM (default the 91c1a685 FP32 matmul); ``attention``: the
    attention rows (default the 91c1a685 expression)."""
    b, n = positions.shape
    query = gemm(_rms(gemm(inputs, stage.wq_a).half(), stage.q_norm), stage.wq_b).half()
    kv = gemm(inputs, stage.wkv).half()
    angles = positions.float()[..., None] * freqs
    cos, sin = torch.cos(angles), torch.sin(angles)
    q = _rope(query.view(b, n, stage.sink.numel(), 512), cos, sin)
    k = _qdq(_rope(_rms(kv, stage.kv_norm), cos, sin))
    out = attention(q, k, windows, live, stage.sink)
    groups = stage.wo_a.shape[0]
    values = _qdq(_rope(out, cos, -sin).reshape(b, n, groups, -1)).float()
    projected = torch.stack([gemm(values[:, :, g], stage.wo_a[g]) for g in range(groups)], 2).half()
    return gemm(projected.reshape(b, n, -1), stage.wo_b)


def _head_attention(stage, ring, window_start, inputs, positions, slots, anchor_pos, gemm=_matmul,
                    attention=_attention_rows):
    """dspark_head._requestwise_attention's window gather (before the cross-rank sum)."""
    at = anchor_pos[:, None] - WINDOW + torch.arange(WINDOW, device=anchor_pos.device)
    live = at >= window_start[slots][:, None]
    windows = ring[slots[:, None], stage.index, at % RING]
    return _attention_partials(stage, inputs, positions, windows, live, stage0.frequencies(inputs.device), gemm,
                               attention)


def _local_routes(ids, first, count, used):
    local = ids - first
    mine = (local >= 0) & (local < count)
    if used is not None:
        mine &= used[:, None]
    return torch.where(mine, local, torch.full_like(local, -1)).to(torch.int32).contiguous()


# ------------------------------------------------------------------------------------------- helpers
def _same(got, want):
    """Bit identity; NaN payloads are compared by position only."""
    assert got.dtype == want.dtype and got.shape == want.shape, (got.dtype, want.dtype, got.shape, want.shape)
    if not got.is_floating_point():
        assert torch.equal(got, want)
        return
    gn, wn = torch.isnan(got), torch.isnan(want)
    assert torch.equal(gn, wn), f"NaN positions differ at {int((gn != wn).sum())} places"
    bits = {torch.float32: torch.int32, torch.float16: torch.int16}[got.dtype]
    g, w = got.view(bits)[~gn], want.view(bits)[~wn]
    bad = (g != w).nonzero()
    assert bad.numel() == 0, (f"{bad.numel()} of {g.numel()} values differ; first got {got[~gn][bad[0]].item()!r} "
                              f"want {want[~wn][bad[0]].item()!r}")


def _generator(seed):
    return torch.Generator().manual_seed(seed)


def _randn(*shape, scale=1.0, seed=0, dtype=torch.float32):
    return (torch.randn(*shape, generator=_generator(seed)) * scale).to(dtype).to(DEVICE)


def _stage(hidden, heads, groups, *, seed, wq_dtype=torch.float32, index=0):
    k = 1 + seed * 16
    return SimpleNamespace(
        index=index,
        wq_a=_randn(1280, hidden, scale=hidden ** -0.5, seed=k, dtype=wq_dtype),
        q_norm=_randn(1280, scale=0.5, seed=k + 1).abs() + 0.5,
        wq_b=_randn(heads * 512, 1280, scale=1280 ** -0.5, seed=k + 2, dtype=wq_dtype),
        wkv=_randn(512, hidden, scale=hidden ** -0.5, seed=k + 3, dtype=torch.float16),
        kv_norm=_randn(512, scale=0.5, seed=k + 4).abs() + 0.5,
        wo_a=_randn(groups, 1024, heads * 512 // groups, scale=(heads * 512 // groups) ** -0.5, seed=k + 5,
                    dtype=wq_dtype),
        wo_b=_randn(hidden, groups * 1024, scale=(groups * 1024) ** -0.5, seed=k + 6, dtype=wq_dtype),
        sink=_randn(heads, scale=2.0, seed=k + 7),
    )


def _adverse_inputs(b, hidden, kind, seed):
    x = torch.randn(b, 5, hidden, generator=_generator(seed))
    if kind == "large":            # GEMM outputs past FP16: inf/NaN rows
        x = x * 3000.0
    elif kind == "tiny":           # FP16 subnormals and RMS of near-zero rows
        x = x * 1e-6
    elif kind == "mixed":
        x[:, 1] = 0.0
        x[:, 2] *= 1e-5
        x[:, 3] *= 60.0
        x[0, 4, :7] = torch.tensor([448.0, -448.0, 65504.0, -65504.0, 6.0e-8, -0.0, 2.0 ** -14])
    return x.half().to(DEVICE)


CASES = [  # (requests, groups, input kind, weight dtype)
    (1, 1, "normal", torch.float32),
    (3, 1, "normal", torch.float32),
    (2, 2, "normal", torch.float16),
    (3, 1, "mixed", torch.float32),
    (2, 1, "large", torch.float32),
    (2, 1, "tiny", torch.float16),
]


SM70 = DEVICE == "cuda" and torch.cuda.get_device_capability() == (7, 0)


@pytest.mark.parametrize("k16", [False, pytest.param(True, marks=pytest.mark.skipif(not SM70, reason="SM70 only"))])
@pytest.mark.parametrize("b,groups,kind,wdtype", CASES)
def test_requestwise_attention_is_bit_identical(b, groups, kind, wdtype, k16):
    """Glue identity for both projection paths: the device-generic FP32 matmul (oracle: the 91c1a685 GEMMs) and the
    SM70 FP16-bank k16 GEMM (oracle: the same GEMM on the oracle's operands; its numerics are
    tests/cuda/test_sm70_dense_small.py's). The oracle's attention rows run the device's stage_attention on the
    oracle's operands (its numerics: test_stage_attention_is_within_one_fp16_step_of_fp64)."""
    hidden, heads, slots = 512, 8, 4
    workspace, gemm = None, _matmul
    if k16:
        from tensorfold.cuda.sm70 import dense_small
        workspace = dense_small.Workspace(DEVICE)
        wdtype = torch.float16

        def gemm(rows, weight):
            return stage0._bank(rows.half().contiguous(), weight, workspace)
    for seed in range(2 if DEVICE == "cuda" else 1):
        stage = _stage(hidden, heads, groups, seed=seed, wq_dtype=wdtype, index=1)
        ring = _randn(slots, 3, RING, 512, scale=0.7, seed=100 + seed, dtype=torch.float16)
        ring[1, 1, 5] = float("nan")                       # a NaN row: masked (zero) unless live
        inputs = _adverse_inputs(b, hidden, kind, seed)
        slot_ids = torch.tensor([3, 1, 0][:b], dtype=torch.int64, device=DEVICE)
        # anchors below the window (negative ring positions), across the ring wrap, and far past it
        anchor_pos = torch.tensor([40, 300, 70001][:b], dtype=torch.int64, device=DEVICE)
        window_start = torch.tensor([0, 250, 7, 69950], dtype=torch.int64, device=DEVICE)
        positions = (anchor_pos[:, None] + torch.arange(5, device=DEVICE)).reshape(-1)
        want = _head_attention(stage, ring, window_start, inputs, positions.view(-1, 5), slot_ids, anchor_pos, gemm,
                               _device_attention)
        got = stage0.attention_partials(stage, inputs, positions.view(-1, 5), ring[:, stage.index], slot_ids,
                                        anchor_pos, window_start, stage0.frequencies(inputs.device), workspace)
        _same(got, want)


def _fp16_step(x):
    """The FP16 spacing at |x| (FP64): 2^(e - 11) for |x| = m 2^e, m in [0.5, 1), at least 2^-24."""
    _, exponent = torch.frexp(x.abs())
    return torch.ldexp(torch.ones_like(x), exponent - 11).clamp_min(2.0 ** -24)


@pytest.mark.parametrize("sigma", [0.35, 0.9, 1.4])
def test_stage_attention_is_within_one_fp16_step_of_fp64(sigma):
    """stage_attention keeps the expression's operations and FP16 cuts; its tensor-core dots and row sum only change
    the FP32 accumulation (the products of FP16 operands are exact), an error far below an FP16 step. So against an FP64
    evaluation of the same expression each probability cut lands within one FP16 step of the FP64 probability, and
    each output within one step of the FP64 output plus one probability step times |key| per key:
    |o - o64| <= step(o64) + sum_j step(p64_j) |k_j|. The 91c1a685 FP32 expression meets the same bound (checked
    alongside); score scales from flat to peaked, windows fully, partly and not live."""
    b, n, heads = 6, 5, 8
    g = _generator(int(sigma * 100))
    q = (torch.randn(b, n * heads, 512, generator=g) * sigma).half().to(DEVICE)
    keys = (torch.randn(b, WINDOW + n, 512, generator=g) * sigma).half().to(DEVICE)
    sink = torch.randn(heads, generator=g).to(DEVICE)
    starts = [0, WINDOW // 3, WINDOW, 1, WINDOW - 1, 0]
    live = torch.arange(WINDOW, device=DEVICE)[None, :] >= torch.tensor(starts, device=DEVICE)[:, None]
    keys[:, :WINDOW] = torch.where(live[..., None], keys[:, :WINDOW], torch.zeros((), dtype=keys.dtype, device=DEVICE))
    q4 = q.view(b, n, heads, 512)
    got = _device_attention(q4, keys[:, WINDOW:], keys[:, :WINDOW], live, sink).view(b, n * heads, 512)
    old = _attention_rows(q4, keys[:, WINDOW:], keys[:, :WINDOW], live, sink).view(b, n * heads, 512)

    kd = keys.double()
    s = torch.bmm(q.double(), kd.transpose(1, 2)) * 512 ** -0.5
    valid = torch.cat((live, torch.ones(b, n, dtype=torch.bool, device=DEVICE)), 1)
    s = s.masked_fill(~valid[:, None], float("-inf"))
    z = sink.double().repeat(n)[None, :, None]
    m = torch.maximum(s.amax(-1, keepdim=True), z)
    e = torch.exp(s - m)
    p = e / (e.sum(-1, keepdim=True) + torch.exp(z - m))
    want = torch.bmm(p, kd)
    bound = _fp16_step(want) + torch.bmm(_fp16_step(p), kd.abs())
    for name, out in (("stage_attention", got), ("91c1a685", old)):
        assert torch.isfinite(out).all(), name
        excess = (out.double() - want).abs() - bound
        assert excess.max() <= 0, f"{name}: {int((excess > 0).sum())} outputs beyond the bound, worst {excess.max():.3g}"


def test_attention_output_cut_rope_and_qdq_cover_every_fp16_value():
    """Every FP16 bit pattern (inf and NaN included) through f16 -> inverse RoPE -> QDQ -> FP32, with block maxima
    placed exactly on 448 * 2^k (the frexp mantissa 0.5 boundary) and on the E4M3 rounding ties."""
    from tensorfold.families.deepseek_v4.cuda import dspark_stage0_kernels as k

    b, n, heads = 4, 5, 8
    values = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16).view(torch.float16)
    count = b * n * heads * 512
    values = values[torch.randperm(values.numel(), generator=_generator(7))]
    values = torch.cat((values, values[:count - values.numel()])).float().view(b, n * heads, 512)
    for i, e in enumerate(range(-14, 8)):                 # rows 0..21: one block max of 448 * 2^e each
        row = values[0, i]
        row[:] = torch.randn(512, generator=_generator(i)) * 2.0 ** e
        row[3] = 448.0 * 2.0 ** e
        row[130] = -448.0 * 2.0 ** e
        row[300:304] = torch.tensor([0.0, -0.0, 2.0 ** -24, -(2.0 ** -24)])
        row[460] = 9.0 * 2.0 ** (e - 3) * 2.0 ** -6      # odd multiples of half an E4M3 step: RNE ties
    positions = torch.arange(b * n, dtype=torch.int64).view(b, n) * 977 + 3
    values, positions = values.half().float().to(DEVICE), positions.to(DEVICE)
    angles = positions.float()[..., None] * stage0.frequencies(DEVICE)
    cos, sin = torch.cos(angles), torch.sin(angles)
    want = _qdq(_rope(values.half().view(b, n, heads, 512), cos, -sin).reshape(b, n, 1, -1))
    got = k.attention_values(values, cos.view(-1, 32), sin.view(-1, 32), n)
    _same(got.view(want.shape), want)


@pytest.mark.parametrize("b", [1, 3])
def test_stage0_mhc_and_rms_are_bit_identical(b):
    hidden = 5120
    residual = _randn(b, 5, 4, hidden, seed=11)
    residual[0, 2, 1, :100] = 0.0
    fn = _randn(24, 4 * hidden, scale=(4 * hidden) ** -0.5, seed=12)
    scale, base = _randn(3, seed=13), _randn(24, seed=14)
    norm = _randn(hidden, scale=0.3, seed=15).abs() + 0.7
    fused = DEVICE == "cuda" and torch.version.git_version == stage0.SINKHORN_TORCH_GIT
    pre, post, comb = _mixes(residual, fn, scale, base)
    for got, want in zip(stage0.mixes(residual, fn, scale, base, fuse_normalization=fused), (pre, post, comb)):
        _same(got, want)
    _same(stage0.collapse(residual, pre, norm), _collapse(residual, pre, norm))
    for x in (_randn(b, 5, hidden, seed=16, dtype=torch.float16), _randn(b, 5, hidden, scale=40.0, seed=17)):
        _same(stage0.expand(x, residual, post, comb), _expand(x, residual, post, comb))
    h = _randn(b * 5, hidden, scale=3.0, seed=18)
    h[0] = 0.0
    h[1, :10] = 1e30                                       # FP16 overflow after normalization
    _same(stage0.rms_norm(h.contiguous(), norm, torch.float16), _rms(h.contiguous(), norm).half())


@pytest.mark.skipif(DEVICE != "cuda", reason="the fused mHC loop restates the pinned CUDA ATen 4x4 sum order")
def test_pinned_stack_runs_the_fused_mhc_path():
    if torch.version.git_version != stage0.SINKHORN_TORCH_GIT:
        pytest.skip("the fused mHC loop is enabled only on the pinned torch build")
    from tensorfold.families.deepseek_v4.cuda import dspark_stage0_kernels as k
    calls = []
    original = k.mix_finish
    k.mix_finish = lambda *a, **kw: calls.append(1) or original(*a, **kw)
    try:
        residual = _randn(2, 5, 4, 256, seed=21)
        stage0.mixes(residual, _randn(24, 1024, seed=22), _randn(3, seed=23), _randn(24, seed=24),
                     fuse_normalization=True)
    finally:
        k.mix_finish = original
    assert calls == [1]


@pytest.mark.parametrize("used", [None, "prefix"])
def test_moe_glue_is_bit_identical(used):
    from tensorfold.families.deepseek_v4.cuda import dspark_stage0_kernels as k
    from tensorfold.families.deepseek_v4.cuda.kernels.band import add_halves

    rows = 15
    ids = torch.randint(0, 128, (rows, 3), generator=_generator(31)).to(DEVICE)
    mask = None if used is None else ((torch.arange(rows) % 5) < 3).to(DEVICE)
    for first, count in ((0, 64), (64, 64), (16, 16)):
        _same(k.local_routes(ids, first, count, mask), _local_routes(ids, first, count, mask))
    a = _randn(rows, 640, scale=1000.0, seed=32, dtype=torch.float16)
    c = _randn(rows, 640, scale=1000.0, seed=33, dtype=torch.float16)
    _same(add_halves(a, c), a.float() + c.float())


@pytest.mark.parametrize("padded", [False, True])
def test_ring_insert_is_the_index_put_expression(padded):
    """dspark_stage0_kernels.ring_insert == DSparkHead.insert_context's former remainder / padding select / three
    index_put writes (distinct destinations; untouched rows kept)."""
    from tensorfold.families.deepseek_v4.cuda.dspark_stage0_kernels import ring_insert

    torch.manual_seed(3)
    slots_n, ring_rows, t = 5, 256, 12
    ring = torch.randn(slots_n, 3, ring_rows, 512, device=DEVICE).half()
    want = ring.clone()
    slots = torch.tensor([1, 1, 1, 1, 4, 4, 4, 4, 2, 2, 2, 2], device=DEVICE)
    positions = torch.tensor([254, 255, 256, 257, 7, 8, 9, 10, 1000, 1001, 1002, 1003], device=DEVICE)
    rows = [torch.randn(t, 512, device=DEVICE).half() for _ in range(3)]
    padding = (2, torch.arange(t, device=DEVICE)) if padded else None
    ring_insert(ring, rows, slots, positions, padding)
    at = positions % ring_rows
    if padded:
        at = torch.where(slots == padding[0], padding[1], at)
    for i, kv in enumerate(rows):
        want[slots, i, at] = kv
    assert torch.equal(ring.view(torch.int16), want.view(torch.int16))
