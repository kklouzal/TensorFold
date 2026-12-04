"""DeepSeek-V4.1 router gate projection for decode rows on SM70 (``ds41_gate.cu``).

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
