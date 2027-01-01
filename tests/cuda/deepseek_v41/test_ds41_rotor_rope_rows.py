"""Native H64 attention chains at prompt rows (providerone.cuda.sm70.ds41_rotor_rope, rotor_rope from PROMPT_ROWS)
against the Triton one-group kernels they replace there, bit for bit, plus exhaustive checks of the two places where
the native QDQ is not an operation-for-operation restatement (ds41_rotor_rope.cuh):

* ``e4m3_round`` against the vendored ``fp8_e4m3fn_bits_to_fp32_bitcast(fp32_to_fp8_e4m3fn_bits(x))`` (libdevice
  log2f binade search) for all 2^32 FP32 inputs;
* ``qdq_scale`` for every FP16 group maximum, and ``qdq_value`` (multiplication by the exact inverse scale) against
  ``div_rn`` for every FP16 value at every scale ``qdq_scale`` can produce.

Chain inputs: magnitudes 1e-5..3e2 per column, FP16 extremes, signed zeros, all-zero rows, NaN in masked rows,
pairs near 65504 in the RoPE columns (their rotation leaves FP16 and the QDQ meets +-inf), positions across the
RoPE table end up to 1M, head counts whose rows do not fill a warp, row counts that do not fill a CTA, strided,
column-strided (scalar loads) and misaligned attention outputs, both load modes, a shared ``rope_cs`` operand,
graph replay, and live faults (trap) at prompt rows.
"""

import subprocess
import sys

import pytest
import torch

from providerone.families.deepseek_v4.cuda.kernels import rotor_rope
from providerone.families.deepseek_v4.cuda.kernels.fp8_software import (
    fp8_e4m3fn_bits_to_fp32_bitcast,
    fp32_to_fp8_e4m3fn_bits,
)
from providerone.families.deepseek_v4.cuda.kernels.quant_rope import _ceil_power_two, rope_table
from providerone.families.deepseek_v4.cuda.kernels.triton_utils import INTERPRET, jit, tl

GPU = not INTERPRET and torch.cuda.is_available() and torch.cuda.get_device_capability() == (7, 0)
pytestmark = pytest.mark.skipif(not GPU, reason="SM70 CUDA required (native kernels)")
DEVICE = "cuda"
STARTS = (0, 127, 16_200, 65_535, 999_000)


# ------------------------------------------------------------------------------------------------ references
def _triton(kind, x, positions, table, valid, status, layer):
    """The Triton one-group kernels (the decode launches) at any row count: the reference bits."""
    rows, heads = x.shape[0], x.shape[1]
    out = torch.empty((rows, heads, 512), dtype=torch.float16, device=x.device)
    if kind == "query":
        rotor_rope._rope_rotate[(rows, heads * 4)](
            x, positions, table, valid, out, status, table.shape[0] - 1, layer, valid.stride(0), HEADS=heads,
            num_warps=1, enable_fp_fusion=False)
    else:
        rotor_rope._rotate_rope_qdq[(rows, heads * 4)](
            x, positions, table, valid, out, status, table.shape[0] - 1, layer, x.stride(0), x.stride(1),
            x.stride(2), valid.stride(0), HEADS=heads, num_warps=1, enable_fp_fusion=False)
    return out


def _native(kind, x, positions, table, valid, status, layer, *, scalar=False):
    from providerone.cuda.sm70 import ds41_rotor_rope as native

    out = torch.empty(x.shape, dtype=torch.float16, device=x.device)
    return native.rows(x, rotor_rope.rope_cs(positions, table), valid, out, status, output=kind == "output",
                       layer=layer, scalar=scalar)


def _values(rows, heads, seed, top=2.5):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn((rows, heads, 512), generator=generator) * torch.logspace(-5, top, 512)
    x[0, 0, 0:4] = torch.tensor([65504.0, -65504.0, 2.0**-24, -0.0])
    x[:, :, 128:192] = -0.0
    x[:, :, 300] = 2.0**-24
    x[2] = 0.0
    return x.half().to(DEVICE)


def _basis(x):
    """The forward H64 basis (p1_rq4::rotate_component<11>) in FP32 on [..., 512]."""
    shape = x.shape
    x = x.reshape(*shape[:-1], 4, 128)
    for low in (1, 4, 16):
        inner = x.shape
        a, b, c, d = x.reshape(*inner[:-1], 128 // (4 * low), 4, low).unbind(-2)
        x = (torch.stack((((a - b) - c) - d, ((a + b) - c) + d, ((a + b) + c) - d, ((a - b) + c) + d), -2)
             * 0.5).reshape(inner)
    return x.reshape(shape)


def _overflowing_outputs(rows, heads, seed):
    """Attention outputs whose inverse basis puts (60000, -60000) on four RoPE pairs of every other row (each basis
    value stays within FP16): rotated, such a pair leaves FP16, so the QDQ meets +-inf (+inf scales, NaN quotients)
    after the error checks."""
    generator = torch.Generator().manual_seed(seed)
    wanted = torch.randn((rows, heads, 512), generator=generator)
    for column in (448, 466, 484, 502):
        wanted[1::2, :, column] = 60000.0
        wanted[1::2, :, column + 1] = -60000.0
    return _basis(wanted).half().to(DEVICE)


def _holes(rows, values):
    valid = (torch.arange(rows) % 3 != 1).to(DEVICE)
    values[~valid] = float("nan")                # never read
    return valid


def _same(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert torch.equal(a.view(torch.int16), b.view(torch.int16))


def _status():
    return torch.tensor([0, -2], dtype=torch.int32, device=DEVICE)


# ------------------------------------------------------------------------------------------------ chains
@pytest.mark.parametrize("rows", (65, 81, 127, 200, 256, 300, 1031, 4096))
@pytest.mark.parametrize("compressed", (False, True))
def test_prompt_chains_match_triton(rows, compressed):
    table = rope_table(16384, compressed=compressed, device=DEVICE)
    wide = _values(rows, 16, 300 + rows)
    valid = _holes(rows, wide)
    status = _status()
    strided_mask = torch.stack((valid, ~valid), 1).reshape(-1)[::2]
    query = wide[:, :8].contiguous()
    for start in STARTS:
        positions = (torch.arange(rows, dtype=torch.int64) + start).to(DEVICE)
        for mask in (valid, strided_mask):
            _same(rotor_rope.rope_rotate(query, positions, table, mask, status=status, layer=3),
                  _triton("query", query, positions, table, mask, status, 3))
        # Outputs: contiguous, head-strided (16-byte rows), column-strided and misaligned (scalar loads).
        transposed = wide[:, :8].transpose(1, 2).contiguous().transpose(1, 2)
        flat = torch.empty(rows * 8 * 512 + 1, dtype=torch.float16, device=DEVICE)
        flat[1:].copy_(wide[:, :8].reshape(-1))
        misaligned = flat[1:].view(rows, 8, 512)
        cs = rotor_rope.rope_cs(positions, table)               # one operand for every output chain
        for output in (query, wide[:, ::2], transposed, misaligned):
            _same(rotor_rope.rotate_rope_qdq(output, positions, table, valid, status=status, layer=5, cs=cs),
                  _triton("output", output, positions, table, valid, status, 5))
        loud = _overflowing_outputs(rows, 8, rows)
        expected = _triton("output", loud, positions, table, valid, status, 5)
        assert bool((~torch.isfinite(expected)).any())
        _same(rotor_rope.rotate_rope_qdq(loud, positions, table, valid, status=status, layer=5), expected)
    assert status.tolist() == [0, -2]


@pytest.mark.parametrize("heads", (1, 3, 8))
@pytest.mark.parametrize("scalar", (False, True))
def test_both_loads_and_every_head_count_keep_the_bits(heads, scalar):
    table = rope_table(16384, device=DEVICE)
    status = _status()
    for rows in (257, 1000):
        values = _values(rows, heads, 700 + rows + heads)
        valid = _holes(rows, values)
        positions = (torch.arange(rows, dtype=torch.int64) * 37 + 16_000).to(DEVICE)
        loud = _overflowing_outputs(rows, heads, rows + heads)
        for kind, x in (("query", values), ("output", values), ("output", loud)):
            _same(_native(kind, x, positions, table, valid, status, 2, scalar=scalar),
                  _triton(kind, x, positions, table, valid, status, 2))
    assert status.tolist() == [0, -2]


def test_int32_positions():
    table = rope_table(16384, compressed=True, device=DEVICE)
    rows = 512
    values = _values(rows, 8, 9)
    valid = _holes(rows, values)
    status = _status()
    positions = (torch.arange(rows, dtype=torch.int32) * 1999).to(DEVICE)
    _same(rotor_rope.rope_rotate(values, positions, table, valid, status=status, layer=1),
          _triton("query", values, positions, table, valid, status, 1))
    _same(rotor_rope.rotate_rope_qdq(values, positions, table, valid, status=status, layer=1),
          _triton("output", values, positions, table, valid, status, 1))
    assert status.tolist() == [0, -2]


def test_prompt_chains_replay_in_a_graph():
    rows = 384
    table = rope_table(16384, device=DEVICE)
    generator = torch.Generator(device=DEVICE).manual_seed(5)
    query = torch.zeros((rows, 8, 512), dtype=torch.float16, device=DEVICE)
    output = torch.zeros_like(query)
    positions = torch.zeros(rows, dtype=torch.int64, device=DEVICE)
    valid = torch.zeros(rows, dtype=torch.bool, device=DEVICE)
    status = _status()

    def forward():
        return (rotor_rope.rope_rotate(query, positions, table, valid, status=status, layer=4),
                rotor_rope.rotate_rope_qdq(output, positions, table, valid, status=status, layer=4))

    forward()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = forward()
    for epoch, start in enumerate((5, 16_300, 700_000)):
        query.copy_(torch.randn(query.shape, device=DEVICE, generator=generator) * 30)
        output.copy_(torch.randn(output.shape, device=DEVICE, generator=generator) * 30)
        positions.copy_((torch.arange(rows, dtype=torch.int64, device=DEVICE) + start) * (epoch + 1))
        valid.copy_(torch.arange(rows, device=DEVICE) % (epoch + 2) != 0)
        query[~valid] = float("nan")
        output[~valid] = float("nan")
        expected = (_triton("query", query, positions, table, valid, status, 4),
                    _triton("output", output, positions, table, valid, status, 4))
        graph.replay()
        for actual, want in zip(captured, expected, strict=True):
            _same(actual, want)
    assert status.tolist() == [0, -2]


# ------------------------------------------------------------------------------------------------ without the basis
@pytest.mark.parametrize("rows", (9, 66, 217, 900, 1023, 4096))
@pytest.mark.parametrize("heads", (1, 8))
@pytest.mark.parametrize("compressed", (False, True))
def test_turns_match_the_separate_triton_kernels(rows, heads, compressed):
    """``turn``: the bits of ``apply_rope`` and of ``rope_qdq`` in groups of 32, both ways, for the window's rows (no head
    axis) and eight heads, with rows left out and with pairs that leave FP16 when they are turned back."""
    from providerone.cuda.sm70.ds41_rotor_rope import turn
    from providerone.families.deepseek_v4.cuda.kernels.quant_rope import apply_rope
    from providerone.families.deepseek_v4.cuda.kernels.rope_qdq import rope_qdq

    table = rope_table(16384, compressed=compressed, device=DEVICE)
    every = torch.ones(rows, dtype=torch.bool, device=DEVICE)
    x = _values(rows, heads, 900 + rows + heads)
    loud = x.clone()
    loud[1::2, :, 448::18] = 60000.0
    loud[1::2, :, 449::18] = -60000.0
    holed = x.clone()
    some = _holes(rows, holed)
    zeroed = torch.where(some[:, None, None], holed, 0.0)
    if heads == 1:
        x, loud, holed, zeroed = (value[:, 0].contiguous() for value in (x, loud, holed, zeroed))
    for start in STARTS:
        positions = (torch.arange(rows, dtype=torch.int64) + start).to(DEVICE)
        cs = rotor_rope.rope_cs(positions, table)
        for value, valid, whole in ((x, every, x), (holed, some, zeroed)):
            fp8 = torch.empty_like(value)
            _same(turn(value, cs, valid, layer=3, fp8=fp8), apply_rope(whole, positions, table))
            _same(fp8, rope_qdq(whole, positions, table, group=32))
            _same(turn(value, cs, valid, layer=3), apply_rope(whole, positions, table))
            _same(turn(value, cs, valid, layer=3, back=True), rope_qdq(whole, positions, table, inverse=True, group=32))
        expected = rope_qdq(loud, positions, table, inverse=True, group=32)
        assert bool((~torch.isfinite(expected)).any())
        _same(turn(loud, cs, every, layer=3, back=True), expected)


# ------------------------------------------------------------------------------------------------ exhaustive QDQ
_ORACLE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include "ds41_rotor_rope.cuh"

__global__ void e4m3_kernel(float* out, int64_t start, int64_t count) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) out[i] = ds41_rotor::e4m3_round(__uint_as_float(unsigned(start + i)));
}

__global__ void qdq_kernel(const __half* values, const float* amax, __half* out, float* scales, int count, int groups) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, g = blockIdx.y;
  const float scale = ds41_rotor::qdq_scale(amax[g]);
  if (i == 0) scales[g] = scale;
  if (i < count) out[int64_t(g) * count + i] = ds41_rotor::qdq_value(__half2float(values[i]), scale,
                                                                      ds41_rotor::qdq_inverse(scale));
}

void e4m3(torch::Tensor out, int64_t start) {
  e4m3_kernel<<<(out.numel() + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(out.data_ptr<float>(), start,
                                                                                       out.numel());
}

void qdq(torch::Tensor values, torch::Tensor amax, torch::Tensor out, torch::Tensor scales) {
  const int count = values.numel(), groups = amax.numel();
  qdq_kernel<<<dim3((count + 255) / 256, groups), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __half*>(values.data_ptr()), amax.data_ptr<float>(),
      reinterpret_cast<__half*>(out.data_ptr()), scales.data_ptr<float>(), count, groups);
}
"""


def _oracle():
    from pathlib import Path

    from torch.utils.cpp_extension import load_inline

    from providerone.cuda.sm70 import ds41_rotor_rope as native

    here = Path(native.__file__).parent
    return load_inline("p1_ds41_rotor_rope_qdq_check", cpp_sources="void e4m3(torch::Tensor, int64_t);\n"
                       "void qdq(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor);",
                       cuda_sources=_ORACLE, functions=["e4m3", "qdq"], extra_include_paths=[str(here)],
                       extra_cuda_cflags=[*native.CUDA_FLAGS, "-gencode=arch=compute_70,code=sm_70"])


@jit
def _e4m3_reference(out, start, COUNT, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = (start + i).to(tl.int32).to(tl.float32, bitcast=True)
    tl.store(out + i, fp8_e4m3fn_bits_to_fp32_bitcast(fp32_to_fp8_e4m3fn_bits(x)), i < COUNT)


@jit
def _qdq_reference(values, amax, out, scales, COUNT, BLOCK: tl.constexpr):
    """rotor_rope._rotate_rope_qdq's QDQ (verbatim) of every value at the scale of the group maximum amax[g]."""
    g = tl.program_id(1)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    scale = _ceil_power_two(tl.maximum(tl.load(amax + g), 1e-4) * (1.0 / 448.0))
    tl.store(scales + g, scale, tl.program_id(0) == 0)
    v = tl.load(values + i, i < COUNT).to(tl.float32)
    quant = fp8_e4m3fn_bits_to_fp32_bitcast(fp32_to_fp8_e4m3fn_bits(tl.div_rn(v, scale)))
    tl.store(out + g * COUNT + i, (quant * scale).to(tl.float16), i < COUNT)


def test_e4m3_round_matches_the_triton_encoder_for_every_fp32():
    oracle = _oracle()
    chunk = 1 << 28
    native = torch.empty(chunk, dtype=torch.float32, device=DEVICE)
    reference = torch.empty_like(native)
    for start in range(0, 1 << 32, chunk):
        oracle.e4m3(native, start)
        _e4m3_reference[(chunk // 1024,)](reference, start, chunk, BLOCK=1024, enable_fp_fusion=False)
        differ = native.view(torch.int32) != reference.view(torch.int32)
        if bool(differ.any()):
            first = int(differ.nonzero()[0])
            raise AssertionError(f"{int(differ.sum())} differ from {start:#x}; first input {start + first:#x}: "
                                 f"{native[first].item()} vs {reference[first].item()}")


def test_qdq_matches_the_triton_qdq_for_every_fp16_value_and_scale():
    oracle = _oracle()
    values = torch.arange(65536, dtype=torch.int32, device=DEVICE).to(torch.int16).view(torch.float16)
    # Group maxima: every nonnegative FP16 (|v| of a group; finite or +inf), which gives every reachable scale.
    amax = torch.arange(0x7C01, dtype=torch.int32, device=DEVICE).to(torch.int16).view(torch.float16).float()
    scales_native = torch.empty_like(amax)
    scales_reference = torch.empty_like(amax)
    one = torch.empty((amax.numel(), 1), dtype=torch.float16, device=DEVICE)
    oracle.qdq(values[:1], amax, one, scales_native)
    _qdq_reference[(1, amax.numel())](values, amax, torch.empty_like(one), scales_reference, 1, BLOCK=1024,
                                      enable_fp_fusion=False)
    assert torch.equal(scales_native.view(torch.int32), scales_reference.view(torch.int32))
    # One group maximum per distinct scale, then every FP16 value at each.
    distinct = torch.unique(scales_reference)
    assert distinct.numel() == 32                 # 2^-22 .. 2^8 and +inf
    representative = torch.stack([amax[scales_reference == s][0] for s in distinct])
    native = torch.empty((representative.numel(), 65536), dtype=torch.float16, device=DEVICE)
    reference = torch.empty_like(native)
    oracle.qdq(values, representative, native, torch.empty_like(representative))
    _qdq_reference[(64, representative.numel())](values, representative, reference,
                                                 torch.empty_like(representative), 65536, BLOCK=1024,
                                                 enable_fp_fusion=False)
    assert torch.equal(native.view(torch.int16), reference.view(torch.int16))


# ------------------------------------------------------------------------------------------------ errors
def _fault(kind):
    status = _status()
    table = rope_table(16384, device="cuda")
    rows = 300
    positions = torch.arange(rows, dtype=torch.int64, device="cuda")
    valid = torch.ones(rows, dtype=torch.bool, device="cuda")
    valid[200] = False
    values = torch.ones((rows, 8, 512), dtype=torch.float16, device="cuda")
    if kind == "query":
        values[200, 2, 7] = float("nan")
        run = lambda: rotor_rope.rope_rotate(values, positions, table, valid, status=status, layer=6)
    else:
        # A column of the forward basis at +-65504 inverts to a finite value beyond FP16.
        unit = torch.zeros((1, 1, 512), dtype=torch.float16, device="cuda")
        unit[0, 0, 0] = 1
        column = rotor_rope.rope_rotate(unit, positions[:1], table, valid[:1], status=status, layer=0)[0, 0, :128]
        values[200, 5, :128] = torch.where(column < 0, -65504.0, 65504.0)
        run = lambda: rotor_rope.rotate_rope_qdq(values, positions, table, valid, status=status, layer=6)
    run()
    torch.cuda.synchronize()
    assert status.tolist() == [0, -2]
    valid[200] = True
    try:
        run()
        torch.cuda.synchronize()
    except RuntimeError as error:
        assert any(reason in str(error).lower() for reason in
                   ("illegal instruction", "launch failure", "device-side assert")), error
        print(f"native H64 chain rejected a live {kind} fault", flush=True)
    else:
        raise AssertionError(f"native H64 chain completed after a live {kind} fault")


@pytest.mark.parametrize("kind", ["query", "output"])
def test_prompt_chains_trap_on_live_faults_only(kind):
    invoke = "import runpy, sys; runpy.run_path(sys.argv[1])['_fault'](sys.argv[2])"
    child = subprocess.run((sys.executable, "-B", "-c", invoke, __file__, kind), check=False, capture_output=True,
                           text=True, timeout=300)
    assert child.returncode == 0, child.stdout + child.stderr
    assert f"native H64 chain rejected a live {kind} fault" in child.stdout
