"""DeepSeek-V4.1 FP32-coefficient projections on SM70 (``ds41_gate.cu``): the router gate for decode rows, the
ratio-2 compressor rows, and both on tensor cores for prompt rows (``tensor_rows``).

``projection(x, weight)``: FP32 ``x @ weight.T`` for FP16 x [M, K] (M <= MAX_ROWS, K % 1024 == 0) and BF16 / FP32
coefficients [N, K], both 16-byte aligned, every value bit-identical to ``mhc._row_projection`` (Triton, the former
<= 12-row gate path, as specialized for 16-byte-aligned operands) for that row alone, so a row's logits, and its
routes, do not depend on M. Each weight block is read once per row tile (the row grid read the whole gate once per
row).

Contract: a call allocates its output and an FP32 [K / 1024, M, N] partial buffer from the current stream's
caching allocator and enqueues two kernels; no host synchronization and no state across calls, so calls are
graph-capturable once the extension is built (``prepare`` before capture). The caller retains operands until
current-stream completion.
"""

import hashlib
from functools import cache, lru_cache
from pathlib import Path

import torch

# Tiles (rows per CTA, weight rows per CTA) from the first row count they serve, and the row band. One V100-SXM2
# 32 GB, 185 W, CUDA graph of 40 calls on 40 distinct BF16 [384, 5120] gates (HBM-resident), median us per call
# over 5 interleaved rounds (2026-12-04, router-gemv run 3), selected vs the former path (row grid <= 12 rows,
# FP32 cuBLAS GEMM above):
#   M1 9.2 / 8.5 and M2 9.2 / 8.4 (row grid: one launch, the same bits) -> MIN_ROWS 3; M4 (4,4) 10.4 / 11.6;
#   M6 (8,4) 12.0 / 15.0; M8 (8,4) 13.1 / 20.7; M12 (4,8) 18.4 / 32.5; M16 (8,4) 21.0 / 45.2; M24 (4,8) 28.3 / 46.1;
#   M32 (4,8) 35.0 / 47.4; M48 (4,8) 49.4 / 64.1; M64 (4,8) 63.2 / 65.8.
# Row counts between the measured ones take the tile of the next larger measured count. Every tile gives the same
# bits at every M (1..64 checked); MIN_ROWS is a speed choice of fp32_projection's dispatch (admits): node profiles
# of serving decode (2026-12-04, 8x V100 ETP4) measured this kernel slower than the row grid there at 6 rows (18.6 +
# 3.0 vs 16.8 us per call) and 8 rows (18.5 + 3.1 vs 21.0), so the row grid keeps up to 8 rows.
TILES = ((1, (4, 4)), (5, (8, 4)), (9, (4, 8)), (13, (8, 4)), (17, (4, 8)))
MIN_ROWS, MAX_ROWS = 9, 64
# rows() row bound of rows_admit: above it cuBLAS over coefficients widened per call (ratio-2 compressor, us per
# layer call, rows / widened: M65 150 / 198, M128 158 / 238, M256 317 / 354, M512 625 / 620, M2048 2467 / 2017;
# tests/cuda/deepseek_v41/ds41_minor_vram_bench.py). Its FP32 partials take 20 KiB per row (5 MiB at 256 rows).
ROWS_MAX = 256
CUDA_FLAGS = ("-O3", "--fmad=false")


@lru_cache(maxsize=1)
def extension():
    from tensorfold.cuda import build

    from .source_cache import stage_sources, update_source_digest

    if torch.cuda.get_device_capability() != (7, 0) or "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("the DeepSeek-V4.1 gate projection requires a Volta-enabled PyTorch build and SM70")
    here = Path(__file__).parent
    sources = [here / "ds41_gate.cpp", here / "ds41_gate.cu"]
    identity = hashlib.sha256(repr(CUDA_FLAGS).encode())
    update_source_digest(identity, sources)
    staged = stage_sources(sources)
    return build.load("tf_ds41_gate_" + identity.hexdigest()[:20], staged, need=(7, 0),
                      extra_cflags=["-O3"], extra_cuda_cflags=list(CUDA_FLAGS))


def prepare():
    """Build/load the extension before serving and graph capture (otherwise the first call does)."""
    return extension()


@cache
def _sm70(device):
    return torch.cuda.get_device_capability(device) == (7, 0)


def admits(x, weight):
    """Whether ``projection`` takes these (already shape-checked, contiguous, same-device) operands."""
    return (x.is_cuda and MIN_ROWS <= x.shape[0] <= MAX_ROWS and x.dtype == torch.float16 and x.shape[1] % 1024 == 0
            and weight.dtype in (torch.bfloat16, torch.float32) and x.data_ptr() % 16 == 0
            and weight.data_ptr() % 16 == 0 and _sm70(x.device))


def projection(x, weight):
    m, n, k = x.shape[0], weight.shape[0], x.shape[1]
    rt, eb = next(chosen for first, chosen in reversed(TILES) if m >= first)
    out = torch.empty(m, n, dtype=torch.float32, device=x.device)
    parts = torch.empty(k // 1024, m, n, dtype=torch.float32, device=x.device)
    extension().projection(x, weight, parts, out, rt, eb)
    return out


def rows_admit(x, weights):
    """Whether ``rows`` takes these operands: 1..ROWS_MAX contiguous 16-byte-aligned FP16 rows [M, K % 512 == 0] and
    one or two contiguous 16-byte-aligned BF16 [N % 64 == 0, K] on the same SM70 device."""
    return (x.is_cuda and 1 <= x.shape[0] <= ROWS_MAX and x.dtype == torch.float16 and x.ndim == 2
            and x.is_contiguous() and x.shape[1] % 512 == 0 and x.data_ptr() % 16 == 0 and 1 <= len(weights) <= 2
            and all(w.dtype == torch.bfloat16 and w.ndim == 2 and w.is_contiguous() and w.shape[1] == x.shape[1]
                    and w.shape[0] % 64 == 0 and w.shape[0] > 0 and w.data_ptr() % 16 == 0 and w.device == x.device
                    for w in weights) and _sm70(x.device))


def rows(x, weights):
    """FP32 [M, N_i] = x @ w_i.T, x FP16 [M, K], w_i BF16 [N_i, K] (``rows_admit``), one launch plus the split sum.

    Not the row grid's summation (``projection``): per output, 32-element FMA chains summed per 512-element K split,
    the splits summed in K order; every output is a function of its row and column operands only (independent of M).
    Allocates the outputs and an FP32 [K / 512, M, sum N_i] partial buffer from the current stream's caching
    allocator; graph-capturable once the extension is built; the caller retains operands until stream completion."""
    m, k = x.shape
    outs = [torch.empty(m, w.shape[0], dtype=torch.float32, device=x.device) for w in weights]
    parts = torch.empty(k // 512, m, sum(w.shape[0] for w in weights), dtype=torch.float32, device=x.device)
    extension().rows(x, list(weights), parts, outs)
    return outs


def fp16_shift(weight):
    """The power-of-two shift a with ``weight * 2^a`` exactly FP16 for every value of a BF16 matrix (largest exponent
    to FP16's top binade), or None when its values span too many binades for that (synchronizes; once at load)."""
    if weight.dtype != torch.bfloat16 or weight.ndim != 2 or weight.numel() == 0:
        return None
    exponents = (weight.view(torch.int16).int() >> 7) & 255
    top = int(exponents.max()) - 127
    shift = 15 - top
    if exponents.max() == 255 or not -100 <= shift <= 100:
        return None
    widened = weight.float()
    exact = (widened * 2.0 ** shift).half()
    return shift if bool(torch.isfinite(exact).all()) and torch.equal(exact.float() * 2.0 ** -shift, widened) else None


# Router-gate prompt rows (fp32_projection with the gate's shift): rows() from GATE_SPLIT_ROWS[0] through
# GATE_SPLIT_ROWS[1], tensor_rows from GATE_TENSOR_ROWS, cuBLAS FP32 sgemm otherwise (65 rows up). prefill2 call 5
# (one V100, 185 W, BF16 [384, 5120], A B B A means, us, sgemm / tensor_rows): 384 rows 249 / 178, 1024 404 / 214,
# 8192 3275 / 1283. rotor-prompt call 2 (the 40 real gates in turn, mirrored rounds, us per gate, sgemm / rows /
# tensor_rows): 65 67 / 64 / 160, 97 85 / 69 / 164, 129 94 / 100 / 163, 145 99 / 106 / 170, 161 120 / 107 / 175,
# 193 134 / 104 / 167, 225 143 / 107 / 174, 256 142 / 111 / 179, 257 173 / 145 / 176, 273 175 / 142 / 173, 289
# 184 / 144 / 178, 320 190 / 148 / 179, 353 252 / 175 / 174, 383 256 / 177 / 180. Admissible = relative L2 and largest
# absolute error vs FP64 at most sgemm's on all 80 real rank-0 gate inputs (40 layers x 2 prompts) at the same row
# count, measured every 16 rows from 65 (each sgemm kernel bucket): rows() at 161..256 (L2 <= 0.66x, max abs
# <= 0.89x) but not at 65..128 (max abs up to 1.50x) or 257..370 (1.08x); tensor_rows at 97..145 and 193..383 (L2
# <= 0.51x, max abs <= 0.97x) but not at 65..81 (1.92x) or 161..177 (1.04x). No routing flips anywhere. Fastest
# admissible: sgemm to 160, rows() 161..256, sgemm 257..288 (tensor_rows ties at 273), tensor_rows from 289. The
# compressor takes tensor_rows above ROWS_MAX (Target._fp32_linear): 384 rows 450 / 210 (both weights).
GATE_SPLIT_ROWS = (161, ROWS_MAX)
GATE_TENSOR_ROWS = 289


def tensor_admit(x, weights, shifts):
    """Whether ``tensor_rows`` takes these operands: contiguous 16-byte-aligned FP16 rows [M, K % 64 == 0] and one
    or two contiguous 16-byte-aligned BF16 [N % 64 == 0, K] with fp16_shift shifts (callers choose the row bands)."""
    return (x.is_cuda and x.shape[0] >= 1 and x.dtype == torch.float16 and x.ndim == 2
            and x.is_contiguous() and x.shape[1] % 64 == 0 and x.data_ptr() % 16 == 0 and 1 <= len(weights) <= 2
            and len(shifts) == len(weights) and all(a is not None for a in shifts)
            and all(w.dtype == torch.bfloat16 and w.ndim == 2 and w.is_contiguous() and w.shape[1] == x.shape[1]
                    and w.shape[0] % 64 == 0 and w.shape[0] > 0 and w.data_ptr() % 16 == 0 and w.device == x.device
                    for w in weights) and _sm70(x.device))


def tensor_rows(x, weights, shifts):
    """FP32 [M, N_i] = x @ w_i.T on tensor cores (``tensor_admit``; numerics: ds41_gate.cu tensor_rows): exact
    products, 32-value HMMA chunks summed in FP64 and rounded once; every output a function of
    its row and column operands only. Allocates the outputs; graph-capturable once built; the caller retains
    operands until stream completion."""
    outs = [torch.empty(x.shape[0], w.shape[0], dtype=torch.float32, device=x.device) for w in weights]
    extension().tensor_rows(x, list(weights), [int(a) for a in shifts], outs)
    return outs
