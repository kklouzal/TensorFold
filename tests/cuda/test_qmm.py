"""The shared 4-bit lane matmul: rows never depend on the row count, and the 27B's Triton kernel's bits."""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("CUDA only", allow_module_level=True)

from providerone.cuda.kernels import qmm  # noqa: E402
from kernel_inputs import wide as _wide  # noqa: E402

ROWS = [1, 2, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 127, 128, 129, 200, 256, 384, 512, 700, 1024, 1500, 2048]


def _weights(n: int, k: int, gs: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    words = torch.randint(-(2 ** 31), 2 ** 31 - 1, (n, k // 8), generator=g, device="cuda", dtype=torch.int64)
    scales = (torch.rand((n, k // gs), generator=g, device="cuda") * 0.02 + 0.001).to(torch.bfloat16)
    biases = (torch.randn((n, k // gs), generator=g, device="cuda") * 0.05).to(torch.bfloat16)
    return words.to(torch.int32), scales, biases


def _dequant(words, scales, biases, gs):
    n, k8 = words.shape
    w = words.to(torch.int64) & 0xFFFFFFFF
    q = ((w[:, :, None] >> (torch.arange(8, device=w.device) * 4)) & 0xF).reshape(n, k8 * 8).float()
    return q * scales.float().repeat_interleave(gs, 1) + biases.float().repeat_interleave(gs, 1)


@pytest.mark.parametrize("exponent", [21, 23])
@pytest.mark.parametrize("sign", [-1, 1])
def test_group_epilogues_preserve_the_exact_cancellation_residual(exponent, sign):
    """Exact dyadics distinguish the specified FMA order from rounded multiply/add."""

    from fractions import Fraction

    from providerone.families.qwen3_5.cuda import qmm as triton_qmm
    from providerone.families.qwen3_5.cuda.distributed import row_partial
    from providerone.families.qwen3_5.cuda.weights import QLinear

    # First group contributes sign*(-1-2^-7+delta). The second contributes
    # sign*(1-delta)*(1+2^-7), so exact arithmetic leaves -sign*delta*2^-7.
    # Both group dots and the first accumulator are exactly representable in
    # FP32; rounding the second product before cancellation erases the residual.
    delta = Fraction(1, 2**exponent)
    scale = 1 + Fraction(1, 128)
    expected = sign * ((-scale + delta) + (1-delta)*scale)
    assert expected == -sign * delta / 128
    n, k = 128, 128
    words = torch.zeros((n, k//8), device="cuda", dtype=torch.int32)
    words[:, 8] = 0x11  # group1's first two unpacked quantized weights are one
    scales = torch.zeros((n, k//64), device="cuda", dtype=torch.bfloat16)
    biases = torch.zeros_like(scales)
    scales[:, 1] = float(scale)
    biases[:, 0] = 1
    x = torch.zeros((1, k), device="cuda", dtype=torch.bfloat16)
    x[0, 0], x[0, 1], x[0, 2] = -sign, -sign/128, sign*float(delta)
    x[0, 64], x[0, 65] = sign, -sign*float(delta)
    want = torch.full((1, n), float(expected), device="cuda", dtype=torch.bfloat16)
    assert torch.equal(qmm.matmul(x, qmm.pack(words, scales, biases, 64)), want)
    assert torch.equal(triton_qmm.lane_matmul(x, words, scales, biases), want)
    partial = row_partial(x, QLinear(words, scales, biases))
    assert torch.equal(partial, want.float())


@pytest.mark.parametrize("n,k,gs", [(48, 5120, 64), (1024, 5120, 64), (5120, 6144, 64), (200, 1024, 32),
                                    (1536, 2048, 32)])
def test_pack_round_trip(n, k, gs):
    w = _weights(n, k, gs, n + k)
    back = qmm.unpack(qmm.pack(*w, gs))
    assert all(torch.equal(a, b) for a, b in zip(back, w))


@pytest.mark.parametrize("n,k,gs", [(48, 5120, 64), (1024, 5120, 64), (5120, 17408, 64), (200, 1024, 32),
                                    (1536, 2048, 32)])
def test_rows_do_not_depend_on_row_count(n, k, gs):
    q = qmm.pack(*_weights(n, k, gs, 3 * n + k), gs)
    x = torch.randn((max(ROWS), k), generator=torch.Generator(device="cuda").manual_seed(7), device="cuda").bfloat16()
    alone = torch.cat([qmm.matmul(x[r:r + 1], q) for r in range(max(ROWS))])
    for m in ROWS:
        assert torch.equal(qmm.matmul(x[:m], q), alone[:m]), f"{n}x{k}: rows differ at M={m}"
    perm = torch.randperm(max(ROWS), generator=torch.Generator().manual_seed(3)).cuda()
    assert torch.equal(qmm.matmul(x[perm], q), alone[perm])
    f32 = qmm.matmul(x[:40], q, f32=True)
    assert torch.equal(torch.cat([qmm.matmul(x[r:r + 1], q, f32=True) for r in range(40)]), f32)


@pytest.mark.parametrize("n,k", [(48, 5120), (1024, 5120), (5120, 6144), (10240, 5120), (5120, 17408)])
def test_27b_triton_bits(n, k):
    """Groups of 64 give the 27B's stored-layout Triton kernel's bits (its serial reference) at every row count."""

    from providerone.families.qwen3_5.cuda import qmm as triton_qmm

    w = _weights(n, k, 64, 5 * n + k)
    q = qmm.pack(*w, 64)
    x = torch.randn((128, k), device="cuda").bfloat16()
    for m in (1, 7, 16, 17, 32, 64, 100, 128):
        assert torch.equal(qmm.matmul(x[:m], q), triton_qmm.lane_matmul(x[:m], *w)), (n, k, m)


@pytest.mark.parametrize("n,k,gs", [(1024, 5120, 64), (512, 2048, 32)])
def test_accuracy_matches_fp32_reference(n, k, gs):
    w = _weights(n, k, gs, 11 * n + k)
    x = torch.randn((16, k), device="cuda").bfloat16()
    y = qmm.matmul(x, qmm.pack(*w, gs)).float()
    ref = x.float() @ _dequant(*w, gs).T
    assert (y - ref).abs().max().item() <= ref.abs().max().item() * 2 ** -7


def test_split_depends_only_on_shape():
    for n, k in [(48, 5120), (1024, 5120), (5120, 6144), (17408, 5120), (5120, 17408), (248320, 5120)]:
        sk = qmm.split_k(n, k)
        assert sk == qmm.split_k(n, k) and (k // 64) % sk == 0


def test_strided_rows_buffers_and_unreduced_slices():
    n, k, gs = 5120, 17408, 64
    q = qmm.pack(*_weights(n, k, gs, 17), gs)
    wide = torch.randn((24, k + 64), device="cuda").bfloat16()
    x = wide[:, :k]                                   # rows 16-byte aligned, stride k + 64
    want = qmm.matmul(x.contiguous(), q)
    assert torch.equal(qmm.matmul(x, q), want)
    out = torch.empty_like(want)
    assert qmm.matmul(x, q, out=out) is out and torch.equal(out, want)
    sk = qmm.split_k(n, k)
    assert sk > 1
    slices = qmm.matmul(x, q, reduce=False, f32=True)
    assert slices.shape == (sk, 24, n)
    total = slices[0]
    for s in range(1, sk):
        total = total + slices[s]
    assert torch.equal(total, qmm.matmul(x, q, f32=True))


@pytest.mark.parametrize("n,k,gs", [(128, 5120, 64), (200, 1024, 32)])
def test_every_nibble_decodes_exactly(n, k, gs):
    """One-hot rows read back each stored nibble (scale 1, bias 0): pair() and every K split are exact on any GPU."""

    words = _weights(n, k, gs, 29)[0]
    ones = torch.ones((n, k // gs), device="cuda").bfloat16()
    zeros = torch.zeros_like(ones)
    q = qmm.pack(words, ones, zeros, gs)
    want = _dequant(words, ones, zeros, gs).T.contiguous()                                  # (k, n): every q, 0-15
    eye = torch.eye(k, device="cuda").bfloat16()
    assert qmm.split_k(n, k, gs) > 1 and set(want.unique().tolist()) == set(range(16))
    for f32 in (False, True):
        assert torch.equal(qmm.matmul(eye, q, f32=f32).float(), want), f32
        assert torch.equal(qmm.prefill_matmul(eye, q, f32=f32).float(), want), f32


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("n,k,sk", [(16480, 2560, 1), (13952, 2560, 1), (10240, 2560, 1), (2560, 6144, 8),
                                    (2560, 2560, 4), (79591, 2560, 1), (248320, 2560, 1), (1000, 2560, 2)])
def test_every_lane_block_and_slice_sum_keep_the_bits(n, k, sk, wide):
    """Every lane block (PROVIDERONE_QMM_LANE_TILES), with a reduced split K in a cluster or in the buffer and reduce
    kernel, gives the row bucket's bits: bf16 and fp32 outputs and unreduced K slices, 1-20 rows and past a block's
    rows, on normal and wide-range inputs and weights (every shape of Flash Next's lane table, among them the head and
    the draft head's odd n, and a ragged n)."""

    words, scales, biases = _weights(n, k, 32, 13 * n + k)
    if wide:
        scales, biases = _wide(scales.shape, -30, 6, 1), _wide(biases.shape, -30, 6, 2)
    q = qmm.pack(words, scales, biases, 32)
    tiles = [t[0] for t in qmm._ext().lane_tiles()]
    assert tiles[:3] == [qmm.BUCKET_TILES[b] for b in (16, 32, 64)]
    for m in list(range(1, 21)) + [33, 64, 80]:
        x = _wide((m, k), -30, 10, m) if wide else torch.randn((m, k), device="cuda").bfloat16()
        xs = qmm.group_sums(x, 32)
        for f32, reduce in ((False, True), (True, True), (True, False)):
            if not reduce and sk == 1:
                continue
            want = qmm.matmul(x, q, xs, sk=sk, f32=f32, reduce=reduce).view(torch.int32 if f32 else torch.int16)
            for tile in tiles:
                for clusters in (True, False):
                    got = qmm.matmul(x, q, xs, sk=sk, f32=f32, reduce=reduce, tile=tile, clusters=clusters)
                    assert torch.equal(got.view(want.dtype), want), (m, f32, reduce, tile, clusters)
