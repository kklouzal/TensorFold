"""Row-invariant affine 4-bit projections preserve MLX packing and sum fp32 group dot products and bias corrections in shape-fixed slice order, independent of row count or tile bucket."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorfold.cuda.kernels.slice_sum import slice_sum

BN = 64                   # output columns per program


def bucket(m: int) -> int:
    """The row tile; past 128 rows, 128-row tiles side by side (a row's sum never depends on the tile)."""

    if m < 1:
        raise ValueError("lane matmul takes at least one row")
    for b in (16, 32, 64):
        if m <= b:
            return b
    return 128


def split_k(n: int, k: int) -> int:
    """K slices for an (n, k) weight: fixed by the shape, never by the row count."""

    tiles = -(-n // BN)
    groups = k // 64
    sk = 1
    while sk < 8 and tiles * sk < 192 and groups % (sk * 2) == 0 and groups // (sk * 2) >= 8:
        sk *= 2
    return sk


@triton.jit
def _group_sums(X, XS, K: tl.constexpr, KG: tl.constexpr, GB: tl.constexpr):
    """XS[m, g] = fp32 sum of x[m, 64g:64g+64], one program per (row, block of GB groups)."""

    m = tl.program_id(0)
    gb = tl.program_id(1)
    g = gb * GB + tl.arange(0, GB)
    k = tl.arange(0, 64)
    ok = g < KG
    x = tl.load(X + m * K + g[:, None] * 64 + k[None, :], mask=ok[:, None], other=0.0).to(tl.float32)
    tl.store(XS + m * KG + g, tl.sum(x, axis=1), mask=ok)


@triton.jit
def slice_dots(X, XS, W, S, B, M, rm, rn, pid_s, N: tl.constexpr, K: tl.constexpr, SK: tl.constexpr,
               BM: tl.constexpr, BLOCK_N: tl.constexpr):
    """Rows ``rm`` x columns ``rn`` of x (M, K) bf16 times the packed (N, K) weight over K slice ``pid_s``: fp32 sums
    of the slice's 64-input groups in group order (the lane matmul's and the TP row partial's shared K loop), and
    the row and column masks. Operations in the kernels' original order: each compiles to the PTX it had."""

    KG: tl.constexpr = K // 64
    PER: tl.constexpr = KG // SK
    K8: tl.constexpr = K // 8
    rk = tl.arange(0, 64)
    rw = tl.arange(0, 8)
    shifts = tl.arange(0, 8) * 4
    m_ok = rm < M
    n_ok = rn < N
    acc = tl.zeros((BM, BLOCK_N), dtype=tl.float32)
    for i in range(PER):
        g = pid_s * PER + i
        x = tl.load(X + rm[:, None] * K + (g * 64 + rk)[None, :], mask=m_ok[:, None], other=0.0)
        words = tl.load(W + rn[:, None] * K8 + (g * 8 + rw)[None, :], mask=n_ok[:, None], other=0)
        q = (words[:, :, None] >> shifts[None, None, :]) & 0xF
        q = tl.reshape(q, (BLOCK_N, 64)).to(tl.bfloat16)
        p = tl.dot(x, tl.trans(q))
        s = tl.load(S + rn * KG + g, mask=n_ok, other=0.0).to(tl.float32)
        b = tl.load(B + rn * KG + g, mask=n_ok, other=0.0).to(tl.float32)
        xs = tl.load(XS + rm * KG + g, mask=m_ok, other=0.0)
        # Match the native CUDA contract explicitly: scale into acc, then add the bias correction.
        # Compiler-dependent contraction must not change a stored-layout row or TP partial.
        acc = tl.fma(xs[:, None], b[None, :], tl.fma(p, s[None, :], acc))
    return acc, m_ok, n_ok


@triton.jit
def _qmm(X, XS, W, S, B, OUT, PART, M,
         N: tl.constexpr, K: tl.constexpr, SK: tl.constexpr, BM: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_n = tl.program_id(1)
    pid_s = tl.program_id(2)
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc, m_ok, n_ok = slice_dots(X, XS, W, S, B, M, rm, rn, pid_s, N, K, SK, BM, BLOCK_N)
    out_mask = m_ok[:, None] & n_ok[None, :]
    if SK == 1:
        tl.store(OUT + rm[:, None] * N + rn[None, :], acc.to(tl.bfloat16), mask=out_mask)
    else:
        tl.store(PART + (pid_s * M + rm[:, None]) * N + rn[None, :], acc, mask=out_mask)


def group_sums(x: torch.Tensor) -> torch.Tensor:
    """(M, K) bf16 -> (M, K/64) fp32 sums of each 64-input group."""

    if (not torch.is_tensor(x) or x.dim() != 2 or x.dtype != torch.bfloat16 or not x.is_cuda or not x.is_contiguous()
            or x.shape[0] <= 0 or x.shape[1] <= 0 or x.shape[1] % 64):
        raise ValueError("group_sums: contiguous CUDA bf16 rows with positive K divisible by 64 required")
    m, k = x.shape
    kg = k // 64
    xs = torch.empty((m, kg), dtype=torch.float32, device=x.device)
    gb = 16
    _group_sums[(m, triton.cdiv(kg, gb))](x, xs, K=k, KG=kg, GB=gb, num_warps=2)
    return xs


def lane_matmul(x: torch.Tensor, weight: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor,
                xs: torch.Tensor | None = None, sk: int | None = None,
                bm: int | None = None) -> torch.Tensor:
    """x (M, K) bf16 times the packed 4-bit ``weight`` (N, K/8) transposed -> (M, N) bf16."""

    if (not torch.is_tensor(x) or any(not torch.is_tensor(value) for value in (weight, scales, biases))
            or (xs is not None and not torch.is_tensor(xs))):
        raise ValueError("lane_matmul: tensor inputs required")
    if x.dtype != torch.bfloat16 or x.dim() != 2 or not x.is_cuda:
        raise ValueError("lane_matmul: x must be a 2-D CUDA bf16 tensor")
    m, k = x.shape
    if m <= 0 or k <= 0 or k % 64:
        raise ValueError("lane_matmul: positive rows and K divisible by 64 required")
    if (weight.dim() != 2 or weight.dtype not in (torch.int32, torch.uint32)
            or weight.shape[0] <= 0 or weight.shape[1] * 8 != k):
        raise ValueError("lane_matmul: positive packed32-bit weight rows must match K")
    n, kg = weight.shape[0], k // 64
    if any(value.device != x.device or not value.is_contiguous() for value in (weight, scales, biases)):
        raise ValueError("lane_matmul: weights, scales and biases must be contiguous on x's CUDA device")
    if any(value.dtype not in (torch.bfloat16, torch.float16, torch.float32, torch.float64) or tuple(value.shape) != (n, kg) for value in (scales, biases)):
        raise ValueError("lane_matmul: scales and biases must be floating with one value per 64-input group")
    if xs is not None and (xs.dtype != torch.float32 or xs.device != x.device or not xs.is_contiguous()
                           or tuple(xs.shape) != (m, kg)):
        raise ValueError("lane_matmul: supplied group sums must be contiguous fp32 on x's device with shape(M,K/64)")
    bm = bucket(m) if bm is None else int(bm)
    if bm not in (16, 32, 64, 128):
        raise ValueError("lane_matmul: row tile must be 16,32,64 or 128")
    sk = int(sk) if sk else split_k(n, k)
    if sk <= 0 or kg % sk:
        raise ValueError("lane_matmul: positive split count must divide the 64-input group count")
    x = x.contiguous()
    if xs is None:
        xs = group_sums(x)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    part = out if sk == 1 else torch.empty((sk, m, n), dtype=torch.float32, device=x.device)
    grid = (triton.cdiv(m, bm), triton.cdiv(n, BN), sk)
    _qmm[grid](x, xs, weight, scales, biases, out, part, m, N=n, K=k, SK=sk, BM=bm, BLOCK_N=BN,
               num_warps=4 if bm <= 32 else 8, num_stages=3)
    if sk > 1:
        total = m * n
        block = 1024
        slice_sum[(triton.cdiv(total, block),)](part, out, total, SK=sk, BLOCK=block, F32=False, num_warps=4)
    return out


def dequantize(weight: torch.Tensor, scales: torch.Tensor | None, biases: torch.Tensor | None,
               bits: int = 4, gs: int = 64) -> torch.Tensor:
    """Diagnostic reference only; serving kernels read packed words directly."""

    if scales is None:
        return weight.float()
    n = weight.shape[0]
    k = scales.shape[1] * gs
    words = weight.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    offsets = torch.arange(k, device=weight.device, dtype=torch.int64) * bits
    index, shifts = offsets // 32, offsets % 32
    padded = torch.cat([words, words.new_zeros((n, 1))], dim=1)
    low, high = padded[:, index], padded[:, index + 1]
    q = ((low >> shifts) | torch.where(shifts + bits > 32, high << (32 - shifts), 0)) & ((1 << bits) - 1)
    q = q.to(torch.float32)
    s = scales.to(torch.float32).repeat_interleave(gs, dim=1)
    b = biases.to(torch.float32).repeat_interleave(gs, dim=1)
    return q * s + b
