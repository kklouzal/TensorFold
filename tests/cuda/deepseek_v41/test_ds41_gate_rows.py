"""ds41_gate.rows: the ratio-2 compressor's FP32 projections over BF16 coefficients (decode rows), ds41_gate.
tensor_rows (prompt rows of the router gate and the compressor on tensor cores), and the Target._fp32_linear /
fp32_projection dispatch around them."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
                                reason="SM70 CUDA required")


def _operands(rows, seed, n=(512, 512)):
    g = torch.Generator(device="cuda").manual_seed(seed)
    # hidden-row magnitudes: RMS-normalized, a few outlier channels
    h = torch.randn(rows, 5120, generator=g, device="cuda")
    h[:, ::331] *= 30
    x = (h * torch.rsqrt(h.square().mean(-1, keepdim=True))).half()
    weights = [(torch.randn(c, 5120, generator=g, device="cuda") * 0.03).to(torch.bfloat16) for c in n]
    return x, weights


def test_rows_bound_and_row_count_independence():
    from tensorfold.cuda.sm70 import ds41_gate
    x, weights = _operands(70, 1, n=(512, 128))
    full = ds41_gate.rows(x, weights)
    for m in (1, 2, 7, 16, 17, 33, 64, 70):       # every row tile (16 / 32 / 64) and a second 64-row tile
        got = ds41_gate.rows(x[:m], weights)
        assert all(torch.equal(a, b[:m]) for a, b in zip(got, full))
    single = ds41_gate.rows(x, weights[1:])
    assert torch.equal(single[0], full[1])
    for out, w in zip(full, weights):
        ref = x.double() @ w.double().t()
        # 32-element FMA chains, 16 chain sums per split, 10 split sums: < 72 roundings per output
        bound = 72 * 2 ** -24 * (x.double().abs() @ w.double().abs().t())
        assert bool(((out.double() - ref).abs() <= bound).all())


def test_rows_graph_replay():
    from tensorfold.cuda.sm70 import ds41_gate
    x, weights = _operands(24, 2)
    expect = ds41_gate.rows(x, weights)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        ds41_gate.rows(x, weights)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got = ds41_gate.rows(x, weights)
    x.mul_(-0.5)
    graph.replay()
    want = ds41_gate.rows(x, weights)
    assert all(torch.equal(a, b) for a, b in zip(got, want))
    assert not torch.equal(want[0], expect[0])


def test_rows_no_less_accurate_than_the_fp32_gemm():
    """vs the former path (FP32 coefficients, cuBLAS SGEMM): rel L2 to the FP64 product over decode row counts."""
    from tensorfold.cuda.sm70 import ds41_gate
    num = {"rows": 0.0, "sgemm": 0.0}
    den = 0.0
    for m in (1, 4, 8, 16, 32, 64):
        x, weights = _operands(m, 10 + m)
        outs = {"rows": ds41_gate.rows(x, weights),
                "sgemm": [torch.matmul(x.float(), w.float().t()) for w in weights]}
        for i, w in enumerate(weights):
            ref = x.double() @ w.double().t()
            den += float((ref ** 2).sum())
            for name, o in outs.items():
                num[name] += float(((o[i].double() - ref) ** 2).sum())
    assert num["rows"] <= num["sgemm"], num


def test_fp32_linear_dispatch():
    from tensorfold.cuda.sm70 import ds41_gate
    from tensorfold.families.deepseek_v4.cuda.kernels.mhc import fp32_projection
    from tensorfold.families.deepseek_v4.cuda.target import FP32_GRID_ROWS, FP32_TREE_ROWS, Target
    x, weights = _operands(ds41_gate.ROWS_MAX + 16, 3)
    wide = [w.float() for w in weights]
    for m in sorted({1, FP32_GRID_ROWS, FP32_GRID_ROWS + 1, FP32_TREE_ROWS, FP32_TREE_ROWS + 1, ds41_gate.ROWS_MAX}):
        got = Target._fp32_linear(x[:m], *weights)
        if m <= FP32_TREE_ROWS:      # the row grid's bits (ds41_gate's projection reproduces them)
            want = [fp32_projection(x[:m], w) for w in weights]
        else:
            want = ds41_gate.rows(x[:m], weights)
        assert all(torch.equal(a, b) for a, b in zip(got, want)), m
    for m in (ds41_gate.ROWS_MAX + 1, ds41_gate.ROWS_MAX + 16):   # more rows: cuBLAS over the widened operands,
        # the FP32-coefficient (former) path's bits
        got = Target._fp32_linear(x[:m], *weights)
        assert all(torch.equal(a, torch.matmul(x[:m].float(), w.t())) for a, w in zip(got, wide))
        assert all(torch.equal(a, b) for a, b in zip(got, Target._fp32_linear(x[:m], *wide)))


def _wide_weights(seed, n=(384, 128)):
    """BF16 coefficients spanning ~36 binades (the checkpoint's gates span 27-37), so the FP16 image has subnormals."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    out = []
    for c in n:
        w = torch.randn(c, 5120, generator=g, device="cuda")
        w = torch.where(w.abs() < 0.25, 0.25 * w.sign(), w) * 0.03
        w *= torch.exp2(-torch.randint(0, 27, (c, 5120), generator=g, device="cuda").float())
        out.append(w.to(torch.bfloat16))
    return out


def test_fp16_shift_is_exact_or_none():
    from tensorfold.cuda.sm70 import ds41_gate
    for w in _wide_weights(20):
        shift = ds41_gate.fp16_shift(w)
        assert shift is not None
        h = (w.float() * 2.0 ** shift).half()
        assert torch.equal(h.float() * 2.0 ** -shift, w.float())
        assert float(h.float().abs().max()) >= 2 ** 15          # the largest value in FP16's top binade
        assert bool(((h.view(torch.int16) & 0x7C00) == 0).logical_and(h != 0).any())   # and FP16 subnormals
    span = torch.tensor([[1.0, 2.0 ** -40] * 32], device="cuda").to(torch.bfloat16)
    assert ds41_gate.fp16_shift(span) is None                   # 41 binades: not one FP16 scaling
    assert ds41_gate.fp16_shift(span.float()) is None           # FP32 coefficients never take it


def test_tensor_rows_accuracy_row_independence_and_graph():
    from tensorfold.cuda.sm70 import ds41_gate
    x, _ = _operands(1100, 21)
    weights = _wide_weights(22)
    shifts = [ds41_gate.fp16_shift(w) for w in weights]
    full = ds41_gate.tensor_rows(x, weights, shifts)
    for m in (65, 97, 300, 1100):          # partial tiles: each row independent of M
        got = ds41_gate.tensor_rows(x[:m], weights, shifts)
        assert all(torch.equal(a, b[:m]) for a, b in zip(got, full)), m
    assert torch.equal(ds41_gate.tensor_rows(x, weights[1:], shifts[1:])[0], full[1])
    num = {"tensor": 0.0, "sgemm": 0.0}
    for out, w in zip(full, weights):
        ref = x.double() @ w.double().t()
        # exact products; 8 truncating HMMA k4 steps per 32-value chunk, FP64 chunk sums, one rounding
        bound = 256 * 2 ** -24 * (x.double().abs() @ w.double().abs().t())
        assert bool(((out.double() - ref).abs() <= bound).all())
        num["tensor"] += float(((out.double() - ref) ** 2).sum())
        num["sgemm"] += float(((torch.matmul(x.float(), w.float().t()).double() - ref) ** 2).sum())
    assert num["tensor"] <= num["sgemm"], num
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        ds41_gate.tensor_rows(x[:300], weights, shifts)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    rows = x[:300].clone()
    with torch.cuda.graph(graph):
        got = ds41_gate.tensor_rows(rows, weights, shifts)
    rows.mul_(-0.5)
    graph.replay()
    want = ds41_gate.tensor_rows(rows, weights, shifts)
    assert all(torch.equal(a, b) for a, b in zip(got, want))


def test_tensor_rows_dispatch():
    from tensorfold.cuda.sm70 import ds41_gate
    from tensorfold.families.deepseek_v4.cuda.kernels.mhc import fp32_projection
    from tensorfold.families.deepseek_v4.cuda.target import Target
    x, _ = _operands(max(ds41_gate.ROWS_MAX + 40, ds41_gate.GATE_TENSOR_ROWS), 23)
    weights = _wide_weights(24, n=(512, 512))
    shifts = tuple(ds41_gate.fp16_shift(w) for w in weights)
    for m in (ds41_gate.ROWS_MAX, ds41_gate.ROWS_MAX + 1, ds41_gate.ROWS_MAX + 40):
        got = Target._fp32_linear(x[:m], *weights, shifts=shifts)
        want = (ds41_gate.tensor_rows(x[:m], weights, shifts) if m > ds41_gate.ROWS_MAX
                else ds41_gate.rows(x[:m], weights))
        assert all(torch.equal(a, b) for a, b in zip(got, want)), m
    gate, shift = weights[0][:384].contiguous(), shifts[0]
    assert ds41_gate.fp16_shift(gate) == shift
    first, last = ds41_gate.GATE_SPLIT_ROWS
    for m in (ds41_gate.MAX_ROWS + 1, first - 1, first, last, last + 1, ds41_gate.GATE_TENSOR_ROWS - 1,
              ds41_gate.GATE_TENSOR_ROWS):
        got = fp32_projection(x[:m], gate, shift=shift)
        if m >= ds41_gate.GATE_TENSOR_ROWS:
            want = ds41_gate.tensor_rows(x[:m], [gate], [shift])[0]
        elif first <= m <= last:
            want = ds41_gate.rows(x[:m], [gate])[0]
        else:
            want = fp32_projection(x[:m], gate)                     # the sgemm (no shift: not the gate's bands)
        assert torch.equal(got, want), m
