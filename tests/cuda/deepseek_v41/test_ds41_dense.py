"""dmv13 dense projections (tensorfold.cuda.sm70.ds41_dense): plane packing, restore, small-M and GEMM bands,
the vocabulary-shard Q5_K lookup. Synthetic GGUF rows; the real-checkpoint checks skip without the model."""

from pathlib import Path

import numpy as np
import pytest
import torch

cuda = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
                          reason="SM70 CUDA required")
pytestmark = cuda

MODEL = Path("/home/kklouzal/models/ds41-tf/config.json")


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
    from tensorfold.cuda.sm70 import ds41_dense as dense
    planes = dense.Planes(dense.FORMAT[gtype], raw.shape[0], k, "cuda")
    planes.pack(torch.from_numpy(raw).cuda(), gtype, first_step)
    return planes


@pytest.mark.parametrize("gtype,n,k,first", [(8, 100, 5120, 0), (8, 64, 1024, 32), (13, 96, 1280, 0),
                                              (13, 40, 288, 27), (13, 64, 4096, 0)])
def test_pack_restore_exact(gtype, n, k, first):
    from tensorfold.cuda.sm70 import ds41_dense as dense
    from tensorfold.cuda.sm70 import onecat_ds41 as native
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


def _calibrated_pair(q, target, slope, bias):
    """Independent half rounding and exact squared-error oracle for one sub-block."""
    with np.errstate(over="ignore", invalid="ignore"):
        stock_s, stock_b = np.float16(slope), np.float16(bias)
        best_pair = stock_s, stock_b
        if not np.isfinite(target).all() or not all(np.isfinite(best_pair)):
            return best_pair
        target_units = (target.astype(np.float64) * 2**24).astype(np.int64)

        def score(s, b):
            # A half times a five-bit integer plus a half fits exactly in
            # binary64. Casting once gives the decoder's binary16 FMA result.
            actual = (np.float64(s) * q + np.float64(b)).astype(np.float16)
            if not np.isfinite(actual).all():
                return 1 << 63
            delta = (actual.astype(np.float64) * 2**24).astype(np.int64) - target_units
            if np.max(np.abs(delta)) >= 1 << 29:
                return 1 << 63
            return int(delta @ delta)

        best = score(*best_pair)
        if best == 0 or best == 1 << 63:
            return best_pair

        def adjacent(value):
            return (value, np.nextafter(value, np.float16(-np.inf)), np.nextafter(value, np.float16(np.inf)))

        for s in adjacent(stock_s):
            if not np.isfinite(s):
                continue
            center = np.float16(np.mean(target.astype(np.float64) - np.float64(s) * q))
            for b in (stock_b, *adjacent(center)):
                if np.isfinite(b):
                    loss = score(s, b)
                    if loss < best:
                        best, best_pair = loss, (s, b)
        return best_pair


def test_loader_q5k_calibrates_only_the_half_coefficients():
    from types import SimpleNamespace

    from tensorfold.families.deepseek_v4.cuda.weights import Loader

    n, k, first = 35, 288, 27
    total = ((first * 32 + k + 255) // 256) * 256
    raw = _q5k_rows(np.random.default_rng(8124), n, total)
    raw[0].reshape(-1, 176)[:, :4] = 0  # Every pair ties on this row. Keep the stock half words.
    device = torch.device("cuda")
    weights = torch.from_numpy(raw).to(device)
    tensor = SimpleNamespace(ggml_type=13, rows=n, shape=(n, total), row_bytes=raw.shape[1])
    loader = Loader(SimpleNamespace(tensors={"w": tensor}), 0, device, staging=None)
    loader.CHUNK_BYTES = 32 * tensor.row_bytes
    loader._rows = lambda _, start, count: weights[start:start + count]
    got = loader.planes("w", cols=(first * 32, k))
    stock = _planes(raw, 13, k, first)
    assert got.nbytes == stock.nbytes
    for name in ("codes", "high", "head"):
        assert torch.equal(getattr(got, name), getattr(stock, name))
    assert not torch.equal(got.scale, stock.scale)

    targets = ggml_fp32(raw, 13, total).astype(np.float16).reshape(n, -1, 32)
    d, dmin, sc, mn, q = _q5k_fields(raw, total)
    slopes = (d[..., None] * sc).astype(np.float32).reshape(n, -1)
    biases = (-(dmin[..., None] * mn)).astype(np.float32).reshape(n, -1)
    codes = q.reshape(n, -1, 32)
    scale = got.scale.view(torch.int32).cpu().numpy().view(np.uint32).reshape(got.tiles, -1, 32, 4)
    expected = np.zeros_like(scale)
    for tile in range(got.tiles):
        for lane in range(32):
            row = 32 * tile + (lane // 4 % 4) * 8 + lane % 4 + (4 if lane & 16 else 0)
            if row >= n:
                continue
            for step in range(k // 32):
                j = first + step
                s, b = _calibrated_pair(codes[row, j], targets[row, j], slopes[row, j], biases[row, j])
                expected[tile, step // 4, lane, step % 4] = int(s.view(np.uint16)) | (int(b.view(np.uint16)) << 16)
    assert np.array_equal(scale, expected)
    restored = got.restore(torch.empty(n, k, dtype=torch.float16, device=device)).cpu().numpy()
    exact = targets[:, first:first + k // 32].reshape(n, k)
    assert np.array_equal(restored.view(np.uint16), exact.view(np.uint16))


def test_q5k_pack_rejects_overflowing_window():
    from tensorfold.cuda.sm70 import ds41_dense as dense

    raw = torch.zeros((1, 176), dtype=torch.uint8, device="cuda")
    planes = dense.Planes(dense.Q5K, 1, 32, "cuda")
    ext = dense.extension()
    outputs = planes.codes, planes.high, planes.scale
    for first, steps in ((2**63 - 1, 1), (0, 2**63 - 1), (2**31 - 1, 1)):
        with pytest.raises(RuntimeError, match="column window exceeds the pack index range"):
            ext.pack_planes(raw, 13, first, steps, *outputs)
        with pytest.raises(RuntimeError, match="column window exceeds the pack index range"):
            ext.pack_q5k_calibrated(raw, first, steps, *outputs)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs a second CUDA device")
def test_q5k_pack_rejects_mixed_devices():
    from tensorfold.cuda.sm70 import ds41_dense as dense

    raw = torch.zeros((1, 176), dtype=torch.uint8, device="cuda:0")
    plans = dense.Planes(dense.Q5K, 1, 32, "cuda:1")
    with torch.cuda.device(0):
        ext = dense.extension()
        outputs = plans.codes, plans.high, plans.scale
        with pytest.raises(RuntimeError, match="pack planes and raw rows must use the same CUDA device"):
            ext.pack_planes(raw, 13, 0, 1, *outputs)
        with pytest.raises(RuntimeError, match="pack planes and raw rows must use the same CUDA device"):
            ext.pack_q5k_calibrated(raw, 0, 1, *outputs)


def _group(specs, seed):
    from tensorfold.cuda.sm70 import ds41_dense as dense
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
    for m in (1, 3, 8, 9, 16, 17, 24, 32, 33, 48, 64):
        outs = group(x32[:m].clone())
        for got, ref_all, w in zip(outs, full, weights):
            # every row equals its row in any other launch (1Cat dmv13 rows are batch invariant; patch 112)
            assert torch.equal(got, ref_all[:m])
            ref = x32[:m].double() @ w.double().t()
            err = (got.double() - ref).abs()
            bound = ref.abs() * 2 ** -10 + k * 2 ** -22 * (x32[:m].double().abs() @ w.double().abs().t())
            assert bool((err <= bound + 1e-6).all()), float(err.max())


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


def test_q5k_rows_vocab_shard():
    from tensorfold.cuda.sm70 import ds41_dense as dense
    from tensorfold.cuda.sm70 import onecat_ds41 as native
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


@pytest.mark.skipif(not MODEL.exists(), reason="DeepSeek-V4.1 lane model absent")
def test_real_projections_against_fp16_decode():
    import json
    from tensorfold.families.deepseek_v4.cuda.staging import Staging
    from tensorfold.families.deepseek_v4.cuda.weights import Loader, Shards
    config = json.loads(MODEL.read_text())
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
    from tensorfold.families.deepseek_v4.cuda.kernels.mhc import fp32_projection
    torch.manual_seed(3)
    w32 = torch.randn(384, 5120, device="cuda").to(torch.bfloat16).float()   # BF16-exact FP32 coefficients
    w16 = w32.to(torch.bfloat16)
    for m in (1, 2, 5, 6, 8, 64):
        x = torch.randn(m, 5120, dtype=torch.float16, device="cuda")
        assert torch.equal(fp32_projection(x, w16), fp32_projection(x, w32))
