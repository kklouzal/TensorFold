"""SM70 small-M dense projection (``dense_small``) numerics vs FP64 on the served TP8 shapes.

Bound per element (any summation order, split-K included): FP16 x FP16
products are exact, and V100 tensor cores add four products to the FP32
accumulator with truncated alignment and normalization (Fasi et al., "Numerical
behavior of NVIDIA tensor cores", PeerJ CS 2021): at most five truncations of
2^-23 relative to the step's largest magnitude, i.e. under 1.25 * K * 2^-23 *
sum|x||w| over K terms. The test uses gamma_K with u = 2^-22 (2 * K * 2^-23),
which also covers the IEEE FP32 split-K reduction. The final rounding to the
output dtype adds its unit roundoff times |result| plus half its smallest
subnormal spacing. A violation means a lost or duplicated partial, a wrong
row/column or a nondeterministic reduction, not a tolerance miss.
"""

import pytest
import torch

from tensorfold.cuda.sm70 import dense_small

pytestmark = pytest.mark.skipif(torch.cuda.get_device_capability() != (7, 0), reason="needs an SM70 GPU")

# (name, N, K, FP32 output): Qwen4-exp TP8 projections served through PaddedLinears.
SHAPES = [("hc_down", 324, 10240, True), ("hc_up", 10240, 320, False), ("attention_in", 2688, 2560, False),
          ("gdn_in", 2060, 2560, False), ("attention_out", 2560, 768, True), ("ple", 10240, 2560, False),
          ("head", 31040, 2560, True)]
ROWS = [1, 2, 5, 16, 17, 32]
SENTINEL = 7.0


@pytest.fixture(scope="module")
def workspace():
    return dense_small.Workspace(torch.device("cuda"))


@pytest.mark.parametrize("name,n,k,fp32", SHAPES, ids=[shape[0] for shape in SHAPES])
def test_logical_rows_are_within_the_fp32_accumulation_bound_and_deterministic(workspace, name, n, k, fp32):
    generator = torch.Generator(device="cuda").manual_seed(n * 131 + k)
    weight = (torch.randn(n, k, device="cuda", generator=generator) * k ** -0.5).half()
    dtype = torch.float32 if fp32 else torch.float16
    u_out, tiny = (2.0 ** -24, 2.0 ** -150) if fp32 else (2.0 ** -11, 2.0 ** -25)
    gamma = k * 2.0 ** -22 / (1 - k * 2.0 ** -22)
    exact, absolute = weight.double().T, weight.double().abs().T
    panel = torch.zeros(32, k, dtype=torch.float16, device="cuda")
    for rows in ROWS:
        panel.zero_()
        panel[:rows].normal_(generator=generator)
        x = panel[:rows]
        out = torch.full((32, n), SENTINEL, dtype=dtype, device="cuda")
        dense_small.matmul(x, weight, out[:rows], workspace)
        first = out.clone()
        dense_small.matmul(x, weight, out[:rows], workspace)
        torch.cuda.synchronize()
        assert torch.equal(first, out), f"{name} rows={rows}: nondeterministic"
        assert torch.all(out[rows:] == SENTINEL), f"{name} rows={rows}: padding rows were written"
        reference = x.double() @ exact
        magnitude = x.double().abs() @ absolute
        bound = gamma * magnitude * (1 + u_out) + u_out * reference.abs() + tiny
        error = (out[:rows].double() - reference).abs()
        assert torch.isfinite(out[:rows]).all() and torch.all(error <= bound), (
            f"{name} rows={rows}: max excess {(error - bound).max().item():.3e}")


# (name, N, K): DeepSeek-V4.1 DSpark TP8 rank banks of the requestwise attention (dspark_stage0._bank).
K16_SHAPES = [("wq_a", 1280, 5120), ("wkv", 512, 5120), ("wq_b", 4096, 1280), ("wo_a", 1024, 4096),
              ("wo_b", 5120, 1024)]
K16_ROWS = [1, 5, 16, 17, 33, 40, 48, 49, 64]
# Draft forwards: 5 rows per request.
DRAFT_ROWS = [5, 20, 40]
# Predeclared from the served drafter's weights and recorded draft operands (ds41_draft_bank_bench.py, 2026-12-05):
# k16's summed absolute error against FP64 was 0.89x cuBLAS FP32 SGEMM's over all banks and 5/20/40 rows (per bank
# and row count 0.75x..1.08x); the accumulations it replaced or rejected measured 1.27x (16-K partials added one
# by one) and 2.5x (chained tensor-core accumulator). On those operands the gate admits the measured per-cell
# spread and rejects both. This test's Gaussian operands put k16 at 0.52x (V100, 2026-12-06); the rejected
# accumulations were not run on them, so its power to reject them here is unmeasured.
K16_SGEMM_RATIO = 1.1


def _bank_operands(n, k, rows, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    weight = (torch.randn(n, k, device="cuda", generator=generator) * k ** -0.5).half()
    x = torch.randn(rows, k, device="cuda", generator=generator).half()
    return x, weight


@pytest.mark.parametrize("name,n,k", K16_SHAPES, ids=[shape[0] for shape in K16_SHAPES])
def test_k16_rows_are_within_the_fp32_accumulation_bound_and_deterministic(workspace, name, n, k):
    """matmul_k16 under the module's bound (each 16-K tensor-core partial errs by at most its truncations, the
    round-to-nearest adds by gamma), deterministic, padding rows untouched, at 1..64 rows."""
    generator = torch.Generator(device="cuda").manual_seed(n * 7 + k)
    weight = (torch.randn(n, k, device="cuda", generator=generator) * k ** -0.5).half()
    gamma = k * 2.0 ** -22 / (1 - k * 2.0 ** -22)
    exact, absolute = weight.double().T, weight.double().abs().T
    panel = torch.zeros(64, k, dtype=torch.float16, device="cuda")
    for rows in K16_ROWS:
        panel.zero_()
        panel[:rows].normal_(generator=generator)
        x = panel[:rows]
        out = torch.full((64, n), SENTINEL, dtype=torch.float32, device="cuda")
        dense_small.matmul_k16(x, weight, out[:rows], workspace)
        first = out.clone()
        dense_small.matmul_k16(x, weight, out[:rows], workspace)
        torch.cuda.synchronize()
        assert torch.equal(first, out), f"{name} rows={rows}: nondeterministic"
        assert torch.all(out[rows:] == SENTINEL), f"{name} rows={rows}: padding rows were written"
        reference = x.double() @ exact
        bound = gamma * (x.double().abs() @ absolute) * (1 + 2.0 ** -24) + 2.0 ** -24 * reference.abs() + 2.0 ** -150
        error = (out[:rows].double() - reference).abs()
        assert torch.isfinite(out[:rows]).all() and torch.all(error <= bound), (
            f"{name} rows={rows}: max excess {(error - bound).max().item():.3e}")


def test_k16_is_in_the_accuracy_class_of_fp32_sgemm(workspace):
    """Summed over the five banks and the draft row counts, matmul_k16's absolute error against FP64 stays within
    K16_SGEMM_RATIO of cuBLAS FP32 SGEMM's over the same (widened) operands: the replaced DSpark path."""
    k16_total = sgemm_total = 0.0
    for name, n, k in K16_SHAPES:
        for rows in DRAFT_ROWS:
            x, weight = _bank_operands(n, k, rows, seed=n * 31 + k + rows)
            reference = x.double() @ weight.double().T
            out = torch.empty(rows, n, dtype=torch.float32, device="cuda")
            dense_small.matmul_k16(x, weight, out, workspace)
            k16_total += float((out.double() - reference).abs().sum())
            sgemm_total += float(((x.float() @ weight.float().T).double() - reference).abs().sum())
    print(f"\nk16 / SGEMM summed abs error vs FP64: {k16_total / sgemm_total:.3f}")
    assert k16_total <= K16_SGEMM_RATIO * sgemm_total, (k16_total, sgemm_total)
