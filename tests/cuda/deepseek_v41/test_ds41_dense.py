"""dmv13 dense projections (providerone.cuda.sm70.ds41_dense): plane packing, restore, small-M and GEMM bands,
the vocabulary-shard Q5_K lookup. Synthetic GGUF rows; the real-checkpoint check needs PROVIDERONE_DS41_MODEL, the served
model directory."""

import os
from pathlib import Path

import numpy as np
import pytest
import torch

cuda = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
                          reason="SM70 CUDA required")
pytestmark = cuda

MODEL = os.environ.get("PROVIDERONE_DS41_MODEL")


def _q8_rows(rng, n, k):
    raw = np.zeros((n, k // 32, 34), np.uint8)
    d = (rng.random((n, k // 32)) * 0.02 + 1e-4).astype(np.float16)
    raw[..., :2] = d.view(np.uint8).reshape(n, k // 32, 2)
    raw[..., 2:] = rng.integers(-128, 128, (n, k // 32, 32)).astype(np.int8).view(np.uint8)
    return raw.reshape(n, -1)


def _q5k_rows(rng, n, k):
    raw = rng.integers(0, 256, (n, k // 256, 176)).astype(np.uint8)
    d = (rng.random((n, k // 256)) * 0.002 + 1e-5).astype(np.float16)
    dmin = (rng.random((n, k // 256)) * 0.004 + 1e-5).astype(np.float16)
    raw[..., 0:2] = d.view(np.uint8).reshape(n, -1, 2)
    raw[..., 2:4] = dmin.view(np.uint8).reshape(n, -1, 2)
    return raw.reshape(n, -1)


def _q5k_fields(raw, k):
    n = raw.shape[0]
    b = raw.reshape(n, k // 256, 176)
    d = b[..., 0:2].copy().view(np.float16)[..., 0].astype(np.float32)
    dmin = b[..., 2:4].copy().view(np.float16)[..., 0].astype(np.float32)
    s = b[..., 4:16].astype(np.int32)
    sc = np.empty(s.shape[:-1] + (8,), np.int32)
    mn = np.empty_like(sc)
    for j in range(4):
        sc[..., j], mn[..., j] = s[..., j] & 63, s[..., j + 4] & 63
    for j in range(4, 8):
        sc[..., j] = (s[..., j + 4] & 0xF) | ((s[..., j - 4] >> 6) << 4)
        mn[..., j] = (s[..., j + 4] >> 4) | ((s[..., j] >> 6) << 4)
    qh, qs = b[..., 16:48].astype(np.int32), b[..., 48:176].astype(np.int32)
    q = np.empty((n, k // 256, 256), np.int32)
    for i in range(4):
        c = qs[..., 32 * i:32 * i + 32]
        q[..., 64 * i:64 * i + 32] = (c & 0xF) | (((qh >> (2 * i)) & 1) << 4)
        q[..., 64 * i + 32:64 * i + 64] = (c >> 4) | (((qh >> (2 * i + 1)) & 1) << 4)
    return d, dmin, sc, mn, q


def dmv13_weights(raw, gtype, k):
    """The FP16 weights 1Cat's dmv13 multiplies (gguf_dmv13_dense.reconstruct; FMA evaluated exactly)."""
    n = raw.shape[0]
    if gtype == 8:
        b = raw.reshape(n, k // 32, 34)
        d = b[..., :2].copy().view(np.float16).astype(np.float64)
        q = b[..., 2:].copy().view(np.int8).astype(np.float64)
        return (q * d).astype(np.float16).reshape(n, k)
    d, dmin, sc, mn, q = _q5k_fields(raw, k)
    s16 = (d[..., None] * sc).astype(np.float32).astype(np.float16).astype(np.float64)
    m16 = (-(dmin[..., None] * mn)).astype(np.float32).astype(np.float16).astype(np.float64)
    w = q.reshape(n, k // 256, 8, 32) * s16[..., None] + m16[..., None]
    return w.astype(np.float16).reshape(n, k)


def ggml_fp32(raw, gtype, k):
    """ggml-quants.c FP32 dequantization (the exact model value of each weight)."""
    n = raw.shape[0]
    if gtype == 8:
        b = raw.reshape(n, k // 32, 34)
        d = b[..., :2].copy().view(np.float16).astype(np.float32)
        return (b[..., 2:].copy().view(np.int8).astype(np.float32) * d).reshape(n, k)
    d, dmin, sc, mn, q = _q5k_fields(raw, k)
    d1 = (d[..., None] * sc).astype(np.float32)
    m1 = (dmin[..., None] * mn).astype(np.float32)
    return (d1[..., None] * q.reshape(n, k // 256, 8, 32).astype(np.float32) - m1[..., None]).reshape(n, k)


def _planes(raw, gtype, k, first_step=0):
    from providerone.cuda.sm70 import ds41_dense as dense
    planes = dense.Planes(dense.FORMAT[gtype], raw.shape[0], k, "cuda")
    planes.pack(torch.from_numpy(raw).cuda(), gtype, first_step)
    return planes


@pytest.mark.parametrize("gtype,n,k,first", [(8, 100, 5120, 0), (8, 64, 1024, 32), (13, 96, 1280, 0),
                                              (13, 40, 288, 27), (13, 64, 4096, 0)])
def test_pack_restore_exact(gtype, n, k, first):
    from providerone.cuda.sm70 import ds41_dense as dense
    from providerone.cuda.sm70 import onecat_ds41 as native
    rng = np.random.default_rng(gtype * 1000 + n + k)
    total = (first * 32 + k + 255) // 256 * 256
    raw = (_q8_rows if gtype == 8 else _q5k_rows)(rng, n, total)
    planes = _planes(raw, gtype, k, first)
    got = planes.restore(torch.empty(n, k, dtype=torch.float16, device="cuda")).cpu().numpy()
    # the restore is exactly the ggml FP16 decode (Q5_K: FP32 coefficients from the kept super-block headers)
    expect = ggml_fp32(raw, gtype, total).astype(np.float16)[:, first * 32:first * 32 + k]
    assert np.array_equal(got.view(np.uint16), expect.view(np.uint16))
    ref = native.dequantize(torch.from_numpy(raw).cuda(), gtype, total)[:, first * 32:first * 32 + k]
    assert torch.equal(ref.cpu(), torch.from_numpy(got))
    # partial restore by tiles
    if n > 32:
        part = planes.restore(torch.empty(n - 32, k, dtype=torch.float16, device="cuda"), tile0=1)
        assert np.array_equal(part.cpu().numpy().view(np.uint16), expect[32:].view(np.uint16))
    blocks = 0 if gtype == 8 else (first + k // 32 + 7) // 8 - first // 8
    assert planes.nbytes == sum(dense.plane_bytes(planes.fmt, n, k)) + n * 16 * blocks


def test_q8_compact_scale_plane():
    """The Q8_0 scale plane holds each step's original FP16 scale word once (lane order of dmv13's rows), for
    chunked packs and an odd column window; restore and dense_rows read it (signed zeros, subnormals kept)."""
    from providerone.cuda.sm70 import ds41_dense as dense
    n, k, first, total = 69, 160, 3, 256
    raw = _q8_rows(np.random.default_rng(4917), n, total)
    words = raw.reshape(n, total // 32, 34)[..., :2]
    words[0, first:first + 4] = np.array([0, 0x8000, 1, 0x8001], np.uint16).view(np.uint8).reshape(4, 2)
    planes = dense.Planes(dense.Q8, n, k, "cuda")
    source = torch.from_numpy(raw).cuda()
    for start in range(0, n, 32):
        planes.pack(source[start:start + 32], 8, first, start // 32)
    steps = np.zeros((n, 8), np.uint16)             # 5 steps of the window, padded to 2 K-groups of 4
    steps[:, :5] = words[:, first:first + 5].copy().view(np.uint16).reshape(n, 5)
    expect = np.zeros((3, 2, 32, 4), np.uint16)     # [tile, K-group, lane, step]
    for tile in range(3):
        for lane in range(32):
            row = tile * 32 + ((lane >> 2) & 3) * 8 + (lane & 3) + 4 * (lane // 16)
            if row < n:
                expect[tile, :, lane, :] = steps[row].reshape(2, 4)
    assert planes.scale.numel() == expect.nbytes == dense.plane_bytes(dense.Q8, n, k)[2]
    assert np.array_equal(planes.scale.cpu().numpy().view(np.uint16).reshape(expect.shape), expect)
    want = ggml_fp32(raw, 8, total).astype(np.float16)[:, first * 32:first * 32 + k]
    got = planes.restore(torch.empty(n, k, dtype=torch.float16, device="cuda")).cpu().numpy()
    assert np.array_equal(got.view(np.uint16), want.view(np.uint16))
    group = dense.Group([planes], dense.Scratch("cuda", restore_bytes=1 << 20))
    x = torch.randn(8, k, dtype=torch.float16, device="cuda")
    ref = x.double() @ torch.from_numpy(want).cuda().double().t()
    out = group(x)[0].double()
    bound = ref.abs() * 2 ** -10 + k * 2 ** -22 * (x.double().abs() @ torch.from_numpy(want).cuda().double().abs().t())
    assert bool(((out - ref).abs() <= bound + 1e-6).all())


def _group(specs, seed):
    from providerone.cuda.sm70 import ds41_dense as dense
    rng = np.random.default_rng(seed)
    scratch = dense.Scratch("cuda", restore_bytes=8 << 20)
    members, weights, exact = [], [], []
    for gtype, n, k in specs:
        total = (k + 255) // 256 * 256
        raw = (_q8_rows if gtype == 8 else _q5k_rows)(rng, n, total)
        members.append(_planes(raw, gtype, k))
        weights.append(torch.from_numpy(dmv13_weights(raw, gtype, total)[:, :k]).cuda())
        exact.append(torch.from_numpy(ggml_fp32(raw, gtype, total).astype(np.float16)[:, :k]).cuda())
    return dense.Group(members, scratch), weights, exact


@pytest.mark.parametrize("specs", [[(8, 1280, 5120), (8, 512, 5120)], [(13, 4096, 1280)], [(13, 5120, 288)],
                                   [(13, 288, 5120), (13, 288, 5120)], [(13, 1024, 4096)], [(13, 512, 5120), (8, 96, 5120)]])
def test_rows_band(specs):
    group, weights, _ = _group(specs, len(specs) + specs[0][1])
    k = specs[0][2]
    torch.manual_seed(0)
    x32 = torch.randn(64, k, dtype=torch.float16, device="cuda")
    full = group(x32)
    for m in (1, 3, 8, 9, 16, 17, 23, 24, 25, 32, 33, 40, 41, 48, 49, 64):
        outs = group(x32[:m].clone())
        for got, ref_all, w in zip(outs, full, weights):
            # every row equals its row in any other launch (1Cat dmv13 rows are batch invariant; patch 112)
            assert torch.equal(got, ref_all[:m])
            ref = x32[:m].double() @ w.double().t()
            err = (got.double() - ref).abs()
            bound = ref.abs() * 2 ** -10 + k * 2 ** -22 * (x32[:m].double().abs() @ w.double().abs().t())
            assert bool((err <= bound + 1e-6).all()), float(err.max())


@pytest.mark.parametrize("specs", [[(13, 5120, 1024)], [(8, 1280, 5120), (8, 512, 5120)], [(13, 4096, 1280)],
                                   [(13, 288, 5120), (13, 288, 5120)], [(13, 512, 5120), (8, 96, 5120)]])
def test_rows_band_fp32_outputs_are_the_fp16_outputs_widened(specs):
    """Caller-owned FP32 outputs (attention's wo_b partial, [5120, 1024] Q5_K first): each element is the FP16 output
    widened, bit for bit, at every pass shape (1 to 4 tiles, paired halves of 3 and 4), split and warps; padding past M and
    past n untouched; the output row stride honoured."""
    group, _, _ = _group(specs, 7 + specs[0][1])
    k = specs[0][2]
    torch.manual_seed(1)
    x = torch.randn(64, k, dtype=torch.float16, device="cuda")
    x[0, :8] *= 4096.0                        # large partials: FP16 rounding of big values, possible overflow to inf
    for m in (1, 3, 6, 8, 9, 12, 16, 17, 23, 24, 25, 32, 33, 40, 41, 48, 49, 64):
        half = group(x[:m].clone())
        wide = [torch.full((m + 2, n + 64), float("nan"), dtype=torch.float32, device="cuda") for n in group.widths]
        outs = group(x[:m].clone(), [w[:m, :n] for w, n in zip(wide, group.widths)])
        for got, ref, w, n in zip(outs, half, wide, group.widths):
            assert got.dtype == torch.float32 and torch.equal(got.view(torch.int32), ref.float().view(torch.int32))
            assert bool(w[m:].isnan().all()) and bool(w[:, n:].isnan().all())


def _legacy_shape(tiles, k):
    """Commit 83d6126a's launch shape (split, warps, tp): the reference the current rule must not be less accurate
    than."""
    groups = -(-(k // 32) // 4)
    split = max(1, min(8, round(80 / tiles), groups // 4))
    split = max(c for c in (1, 2, 3, 4, 6, 8) if c <= split)
    return (split, 8, 1) if split > 1 else (1, 4, 1)


def _accuracy(outs, x, weights):
    """(rel L2, outputs that are not the correctly rounded FP16 value) vs the FP64 product."""
    num = den = 0.0
    wrong = 0
    for got, w in zip(outs, weights):
        ref = x.double() @ w.double().t()
        num += float(((got.double() - ref) ** 2).sum())
        den += float((ref ** 2).sum())
        wrong += int((got != ref.half()).sum())
    return (num / den) ** 0.5, wrong


# DeepSeek-V4.1 TP8 rank shapes: qa_kv, wq_b, wo_a, wo_b, sh_gu, sh_down, engram_wkv
@pytest.mark.parametrize("specs", [[(8, 1280, 5120), (8, 512, 5120)], [(13, 4096, 1280)], [(13, 1024, 4096)],
                                   [(13, 5120, 1024)], [(13, 288, 5120), (13, 288, 5120)], [(13, 5120, 288)],
                                   [(13, 3200, 6144)]])
def test_launch_shape_no_less_accurate_than_legacy(specs):
    from providerone.cuda.sm70 import ds41_dense as dense
    group, weights, _ = _group(specs, 100 + len(specs) + specs[0][1])
    legacy = dense.Group(group.members, group.scratch)
    legacy.split, legacy.warps, tp = _legacy_shape(group.tiles, group.k)
    legacy.tp = {1: tp, 2: tp, 3: tp, 4: tp}
    torch.manual_seed(1)
    x = torch.randn(64, group.k, dtype=torch.float16, device="cuda")
    if (group.split, group.warps) == (legacy.split, legacy.warps):
        # tiles per CTA share activation loads only: the same FP32 summation order, the same bits
        for m in (1, 6, 8, 16, 24, 32, 48, 64):
            assert all(torch.equal(a, b) for a, b in zip(group(x[:m].clone()), legacy(x[:m].clone())))
    else:
        # another summation order: over all 64 rows (each row is the same in any row count, test_rows_band)
        new_err, old_err = _accuracy(group(x), x, weights), _accuracy(legacy(x), x, weights)
        assert new_err[0] <= old_err[0] and new_err[1] <= old_err[1], (new_err, old_err)


def test_rows_k_bound_ignores_columns_past_k():
    group, _, _ = _group([(13, 5120, 288)], 7)
    wide = torch.full((8, 384), float("nan"), dtype=torch.float16, device="cuda")
    wide[:, :288] = torch.randn(8, 288, dtype=torch.float16, device="cuda")
    got = group(wide[:, :288])[0]
    assert bool(torch.isfinite(got).all())
    assert torch.equal(got, group(wide[:, :288].contiguous())[0])


def test_gemm_band_matches_restored_weights():
    group, _, weights = _group([(13, 3200, 6144)], 11)    # 3200 x 6144 > 8 MiB restore chunk: two chunks
    x = torch.randn(80, 6144, dtype=torch.float16, device="cuda")
    got = group(x)[0]
    ref = torch.matmul(x, weights[0].t())        # cuBLAS may pick other kernels per chunk width: tolerance
    exact = x.double() @ weights[0].double().t()
    assert float((got.double() - exact).abs().max()) <= 1.5 * float((ref.double() - exact).abs().max()) + 1e-3


@pytest.mark.parametrize("rows", (1, 80, 1024))
def test_gemm_outputs_within_the_fp32_accumulation_bound(rows):
    """Group.gemm (prompt wo_b): cuBLAS's FP32 accumulator unrounded, per restore chunk (two here), within
    gamma_k |x| |W| of the FP64 product and no farther from it than the FP16 band's outputs; its FP16 outputs about as near
    as those (cuBLAS may take another kernel for another output stride: a tolerance, not the same bits)."""
    group, _, weights = _group([(13, 3200, 6144)], 12)
    torch.manual_seed(rows)
    x = torch.randn(rows, 6144, dtype=torch.float16, device="cuda")
    out = torch.full((rows, 3200), float("nan"), device="cuda")
    assert group.gemm(x, [out])[0] is out
    w = weights[0].double()
    exact = x.double() @ w.t()
    k = 6144
    bound = k * 2.0 ** -24 / (1 - k * 2.0 ** -24) * (x.double().abs() @ w.abs().t())
    err = (out.double() - exact).abs()
    assert bool((err <= bound).all()), float((err - bound).max())
    band = float((group(x, max_rows=0)[0].double() - exact).abs().max())
    assert float(err.max()) <= band
    half = torch.full((rows, 3200), float("nan"), dtype=torch.float16, device="cuda")
    assert group.gemm(x, [half])[0] is half
    assert float((half.double() - exact).abs().max()) <= 1.5 * band + 1e-3


@pytest.mark.parametrize("rows", (65, 128, 450, 1024))
def test_joined_group_is_one_product_of_both_members(rows):
    """The shared expert's gate and up above the row band, with no room to split K: one cuBLAS product of the stacked
    weights, in views of one matrix, no farther from the exact products than two; rows of the band as without the flag."""
    from providerone.cuda.sm70 import ds41_dense as dense
    group, _, weights = _group([(13, 288, 5120), (13, 288, 5120)], 17)
    full = dense.Scratch("cuda", restore_bytes=2 * 576 * 5120)
    group, joined = (dense.Group(group.members, full, joined=one) for one in (False, True))
    torch.manual_seed(rows)
    x = torch.randn(rows, 5120, dtype=torch.float16, device="cuda")
    outs = joined(x)
    assert [tuple(o.shape) for o in outs] == [(rows, 288)] * 2 and {o.stride() for o in outs} == {(576, 1)}
    assert outs[1].data_ptr() - outs[0].data_ptr() == 2 * 288
    assert torch.equal(torch.cat(outs, dim=-1), torch.matmul(x, torch.cat(weights).t()))
    got, two = _accuracy(outs, x, weights), _accuracy(group(x), x, weights)
    assert got[0] <= 1.05 * two[0], (got, two)
    assert all(torch.equal(a, b) for a, b in zip(joined(x[:16]), group(x[:16])))


@pytest.mark.parametrize("ranges,rows", ((2, 65), (5, 216), (16, 1000)))
def test_join_ranges_adds_in_order_and_rounds_once(ranges, rows):
    from providerone.cuda.sm70 import ds41_dense as dense
    torch.manual_seed(ranges)
    sums = torch.randn(ranges, rows, 192, device="cuda") * 2.0 ** torch.randint(-8, 8, (ranges, rows, 192), device="cuda")
    want = sums[0].clone()
    for part in sums[1:]:
        want += part
    outs = [torch.full((rows, n + gap), 7.0, dtype=torch.float16, device="cuda") for n, gap in ((128, 64), (4, 0), (60, 4))]
    dense.extension().join_ranges(sums, [o[:, :n] for o, n in zip(outs, (128, 4, 60))])
    for got, whole in zip(outs, want.split((128, 4, 60), dim=-1)):
        n = whole.shape[1]
        assert torch.equal(got[:, :n], whole.half()) and bool((got[:, n:] == 7).all())


@pytest.fixture
def engine_sums():
    """cuBLAS adds no partial sums in FP16, as the engine sets it (the property takes no monkeypatch)."""
    matmul = torch.backends.cuda.matmul
    was = matmul.allow_fp16_reduced_precision_reduction
    matmul.allow_fp16_reduced_precision_reduction = False
    yield
    matmul.allow_fp16_reduced_precision_reduction = was


def _peak(call):
    """What a call returns, and the most bytes that it had allocated at once."""
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    return call(), torch.cuda.max_memory_allocated() - before


@pytest.mark.parametrize("specs,joined,rows", [
    *((specs, joined, rows) for specs, joined in (([(8, 1280, 5120), (8, 512, 5120)], False), ([(13, 288, 5120)] * 2, True),
                                                  ([(13, 1024, 4096)], False)) for rows in (72, 216, 450)),
    *(([(13, 3200, 6144)], False, rows) for rows in (65, 96))])        # Engram: the chunk has no room for more rows
def test_split_k_is_as_exact_as_whole_products(engine_sums, specs, joined, rows):
    """The model's products that the GEMM band splits by K: no farther from the exact products than whole ones, the same bits
    again, every output a matrix of its own, and nothing allocated beside them but the workspace that PyTorch lends cuBLAS
    for every product (the operands are read in place)."""
    from providerone.cuda.sm70 import ds41_dense as dense
    made, _, weights = _group(specs, 19)
    bank = dense.Scratch("cuda")
    full = dense.Scratch("cuda", restore_bytes=2 * sum(w.numel() for w in weights))
    split, whole = (dense.Group(made.members, scratch, joined=joined) for scratch in (bank, full))
    assert split._ranges(rows) > 1 and whole._ranges(rows) == 1
    torch.manual_seed(rows)
    x = torch.randn(rows, specs[0][2], dtype=torch.float16, device="cuda")
    small = torch.ones(8, 8, dtype=torch.float16, device="cuda")
    split(x), small @ small
    (_, workspace), (outs, taken) = _peak(lambda: small @ small), _peak(lambda: split(x))
    assert taken <= workspace + sum(2 * o.numel() for o in outs) + 4096
    assert all(o.is_contiguous() for o in outs) and all(torch.equal(a, b) for a, b in zip(outs, split(x)))
    got, one = _accuracy(outs, x, weights), _accuracy(whole(x), x, weights)
    assert got[0] <= 1.05 * one[0], (got, one)


def test_borrowed_restore_chunk_serves_the_gemm_band():
    """The engine's Scratch borrows its restore chunk (Target: its scratch's head): same outputs as an own one."""
    from providerone.cuda.sm70 import ds41_dense as dense
    group, _, _ = _group([(13, 3200, 6144)], 13)
    bank = torch.empty(dense.RESTORE_BYTES + 4096, dtype=torch.uint8, device="cuda")
    borrowed = dense.Scratch("cuda", restore_bytes=0)
    borrowed.borrow_restore(bank)
    x = torch.randn(80, 6144, dtype=torch.float16, device="cuda")
    own = dense.Group(group.members, dense.Scratch("cuda"))
    assert torch.equal(dense.Group(group.members, borrowed)(x)[0], own(x)[0])


def test_q5k_rows_vocab_shard():
    from providerone.cuda.sm70 import ds41_dense as dense
    from providerone.cuda.sm70 import onecat_ds41 as native
    rng = np.random.default_rng(5)
    table = torch.from_numpy(_q5k_rows(rng, 50, 5120)).cuda()
    ids = torch.tensor([100, 120, 149, 99, 150, 0, 125], dtype=torch.int64, device="cuda")
    out = dense.q5k_rows(table, ids, 100, torch.empty(7, 5120, dtype=torch.float16, device="cuda"))
    ref = native.dequantize(table, 13, 5120)
    for i, token in enumerate(ids.tolist()):
        if 100 <= token < 150:
            assert torch.equal(out[i], ref[token - 100])
        else:
            assert bool((out[i] == 0).all()) and not bool(torch.signbit(out[i]).any())
    wide = dense.q5k_rows(table, ids, 100, torch.empty(7, 5120, device="cuda"))
    assert torch.equal(wide.view(torch.int32), out.float().view(torch.int32))


@pytest.mark.skipif(not MODEL, reason="set PROVIDERONE_DS41_MODEL to the served DeepSeek-V4.1 model directory")
def test_real_projections_against_fp16_decode():
    import json
    from providerone.families.deepseek_v4.cuda.staging import Staging
    from providerone.families.deepseek_v4.cuda.weights import Loader, Shards
    config = json.loads((Path(MODEL) / "config.json").read_text())
    shards = Shards(Path(config["gguf_file"]), Path(config["engram_file"]))
    staging = Staging()
    try:
        loader = Loader(shards, 3, torch.device("cuda"), staging)
        for name, kind in (("blk.0.attn_q_a.weight", None), ("blk.0.attn_kv.weight", None),
                           ("blk.0.ffn_down_shexp.weight", "row"), ("blk.0.attn_q_b.weight", "column"),
                           ("blk.3.attn_output_b.weight", "row"), ("blk.3.ffn_up_shexp.weight", "column")):
            planes = (loader.planes(name) if kind is None else loader.row_planes(name) if kind == "row"
                      else loader.column_planes(name))
            fp16 = loader.dense(name) if kind is None else loader.row(name) if kind == "row" else loader.column(name)
            got = planes.restore(torch.empty(planes.n, planes.k, dtype=torch.float16, device="cuda"))
            assert torch.equal(got, fp16)   # the prefill weights are the ggml FP16 decode (Q5_K: exact coefficients)
    finally:
        staging.close()


def test_router_gate_bf16_matches_fp32():
    from providerone.families.deepseek_v4.cuda.kernels.mhc import fp32_projection
    torch.manual_seed(3)
    w32 = torch.randn(384, 5120, device="cuda").to(torch.bfloat16).float()   # BF16-exact FP32 coefficients
    w16 = w32.to(torch.bfloat16)
    for m in (1, 2, 5, 6, 8, 64):
        x = torch.randn(m, 5120, dtype=torch.float16, device="cuda")
        assert torch.equal(fp32_projection(x, w16), fp32_projection(x, w32))
