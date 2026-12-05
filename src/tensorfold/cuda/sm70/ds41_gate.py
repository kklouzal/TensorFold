"""DeepSeek-V4.1 FP32-coefficient projections on SM70 (``ds41_gate.cu``): the fused decode router (``Router``), the
router gate projection for other row sets and the ratio-2 compressor rows.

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


# Router: CTA warps (8 experts each) from the first row count they serve. Scheduling only: every warp count gives
# the same bits at every M.
ROUTE_WARPS = ((1, 6),)
ROUTE_COUNTERS = 65             # ds41_gate.cu RT_COUNTERS
ROUTE_EXPERTS, ROUTE_CHUNK = 384, 256


class Router:
    """The fused decode router: FP32 logits of x [M <= 64, K] FP16 against the BF16 gate [384, K], sqrt(softplus)
    scores, top_k by (score + bias descending, expert ascending), weights score / (sum + 1e-20) * scale, optional
    usage counts, and this rank's local expert map (``band.route_local``'s contract), in one launch.

    Numerics (not ``_row_projection``'s bits): each logit sums its 32-lane x 8-element K chunks as two FMA chains of
    four products per lane, a fixed 32-lane tree, then the K / 256 chunk sums in FP64 rounded once; scores use
    log1pf / expf / sqrtf (torch's softplus form). Every value is a function of its row alone, so a row's routes do
    not depend on M (1..64) or on the warp schedule.

    Ownership: the instance owns int32 arrival counters that each launch leaves at zero; launches through one
    instance must be stream ordered (one forward stream, as the decode graphs and prompt chunks are). A call
    allocates its outputs and an FP32 [(K / 256 + 2), M, 384] scratch from the current stream's caching allocator;
    graph-capturable once the extension is built (``prepare``); the caller retains operands until stream completion.
    """

    def __init__(self, device):
        self.counters = torch.zeros(ROUTE_COUNTERS, dtype=torch.int32, device=device)

    @staticmethod
    def admits(x, gate):
        """Whether ``__call__`` takes these operands (otherwise the projection + route_local path)."""
        return (x.is_cuda and x.ndim == 2 and 1 <= x.shape[0] <= MAX_ROWS and x.dtype == torch.float16
                and x.is_contiguous() and x.shape[1] % ROUTE_CHUNK == 0 and x.data_ptr() % 16 == 0
                and gate.dtype == torch.bfloat16 and gate.shape == (ROUTE_EXPERTS, x.shape[1])
                and gate.is_contiguous() and gate.data_ptr() % 16 == 0 and gate.device == x.device
                and _sm70(x.device))

    def __call__(self, x, gate, bias, top_k, scale, first, count, *, expert_to_local=None, expert_counts=None,
                 expert_sample=None, req_slot=None, scratch_slot=0, warps=None):
        """(local int32 [M, top_k], weights FP32 [M, top_k], logits FP32 [M, 384]); ``expert_counts`` [2, 384]
        int64 counts the global choices of rows whose ``req_slot`` lies in [0, scratch_slot) (all rows without it)
        into phase ``expert_sample`` - 1 when that device scalar is 1 or 2."""
        m, k = x.shape
        n = ROUTE_EXPERTS
        if warps is None:
            warps = next(chosen for first_rows, chosen in reversed(ROUTE_WARPS) if m >= first_rows)
        scratch = torch.empty(k // ROUTE_CHUNK + 2, m, n, dtype=torch.float32, device=x.device)
        local = torch.empty(m, top_k, dtype=torch.int32, device=x.device)
        weights = torch.empty(m, top_k, dtype=torch.float32, device=x.device)
        extension().route(x, gate, bias, self.counters, scratch, local, weights, expert_to_local, expert_counts,
                          expert_sample, req_slot, first, count, scratch_slot, scale, warps)
        return local, weights, scratch[k // ROUTE_CHUNK]
