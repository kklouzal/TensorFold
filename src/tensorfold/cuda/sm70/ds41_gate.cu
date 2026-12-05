// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1 router gate projection for decode rows (SM70), TensorFold-owned.
//
// out[r, n] = sum_k x[r, k] * w[n, k] in FP32, x FP16 [M <= 64, K], w BF16 (bit patterns) or FP32 [N, K],
// K % 1024 == 0, x and w 16-byte aligned. Every value is bit-identical to mhc._row_projection's (Triton 3.2,
// num_warps=4, enable_fp_fusion=False, 16-byte-aligned operands) for that row alone, at any M. _row_projection's
// arithmetic, read from its PTX for that specialization (sizePerThread 8: 128-bit loads):
//   * K in 1024-element blocks; the block's thread t (= 32 warp + lane, 0..127) owns elements 8 t .. 8 t + 7;
//   * products mul.rn.f32 of the exactly widened operands; each thread folds its 8 products in element order
//     (p0 + p1, + p2, ..., + p7; no FMA);
//   * the 128 thread sums reduce with the warp butterfly (lane offsets 16, 8, 4, 2, 1), then across warps as
//     (w0 + w2) + (w1 + w3);
//   * the row's value is ((((0.0 + block 0) + block 1) + ...) in K order.
// FP32 addition is commutative, so the butterfly is the fixed tree "leaf l + leaf l + 16, then + 8, ...".
//
// Here one CTA (128 threads, thread t = leaf t) owns a K block, RT rows and EB weight rows: it reads its weight
// block once per row tile and its activation tile once (128-bit loads), folds every (row, weight row) pair's
// leaves in registers, and four threads per pair evaluate the same tree from shared memory (one warp's 32
// leaves each, then the cross-warp pairs by shuffle). gate_finish adds the blocks in K order. The launch is a
// pure function of (M, N, K, RT, EB); no state survives a call (graph-capturable).
//
// ds41_rows_projection (the ratio-2 compressor's kv / gate): out_i[r, n] = sum_k x[r, k] * w_i[n, k] in FP32 for
// FP16 x [M, K] and one or two BF16 [N_i, K] (N_i % 64 == 0, K % 512 == 0), any M. Not the row grid's order:
// a SIMT GEMM (64-column x MT-row CTA tiles, MT 16 / 32 / 64 by M) over 512-element K splits (two steps of
// global loads in flight per thread). Each output is a fixed function of its row and column operands: within a
// split, every 32-element step is an FMA chain from its first exact product, added to the split's sum (the first
// step exact); rows_finish adds the splits in K order. So a row's value does not depend on M or MT, and the
// two-level sum errs less than one 512- or 5120-long chain.
#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <vector>

namespace {

constexpr int BLOCK = 1024;
constexpr int LEAVES = 128;
constexpr int PER = BLOCK / LEAVES;   // elements per leaf (thread)
constexpr int PITCH = 33;             // [pair][warp][33]: conflict-free stores (by lane) and tree reads (by pair)

template <bool BF16>
__device__ __forceinline__ void widen8(const void* weight, int64_t at, float* out) {
    if constexpr (BF16) {
        const uint4 v = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(weight) + at);
        const uint32_t word[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            out[2 * i] = __uint_as_float(word[i] << 16);
            out[2 * i + 1] = __uint_as_float(word[i] & 0xffff0000u);
        }
    } else {
        const float4* v = reinterpret_cast<const float4*>(static_cast<const float*>(weight) + at);
        const float4 lo = v[0], hi = v[1];
        out[0] = lo.x, out[1] = lo.y, out[2] = lo.z, out[3] = lo.w;
        out[4] = hi.x, out[5] = hi.y, out[6] = hi.z, out[7] = hi.w;
    }
}

// The butterfly's value for one warp's 32 leaves (any lane's: addition is commutative).
__device__ __forceinline__ float lane_tree(const float* leaf) {
    float s[16];
#pragma unroll
    for (int l = 0; l < 16; ++l) s[l] = __fadd_rn(leaf[l], leaf[l + 16]);
#pragma unroll
    for (int l = 0; l < 8; ++l) s[l] = __fadd_rn(s[l], s[l + 8]);
#pragma unroll
    for (int l = 0; l < 4; ++l) s[l] = __fadd_rn(s[l], s[l + 4]);
#pragma unroll
    for (int l = 0; l < 2; ++l) s[l] = __fadd_rn(s[l], s[l + 2]);
    return __fadd_rn(s[0], s[1]);
}

template <bool BF16, int RT, int EB>
__global__ void __launch_bounds__(LEAVES) gate_blocks(const __half* __restrict__ x, const void* __restrict__ weight,
                                                      float* __restrict__ parts, int m, int n, int k) {
    __shared__ float leaves[RT * EB][4][PITCH];
    const int t = threadIdx.x;
    const int col0 = blockIdx.x * EB, block = blockIdx.y, row0 = blockIdx.z * RT;
    const int64_t at = int64_t(block) * BLOCK + PER * t;
    float w[EB][PER];
#pragma unroll
    for (int e = 0; e < EB; ++e) {
        if (col0 + e < n) {
            widen8<BF16>(weight, int64_t(col0 + e) * k + at, w[e]);
        } else {
#pragma unroll
            for (int j = 0; j < PER; ++j) w[e][j] = 0.f;
        }
    }
    uint4 a[RT];
#pragma unroll
    for (int r = 0; r < RT; ++r) {
        a[r] = row0 + r < m ? *reinterpret_cast<const uint4*>(x + int64_t(row0 + r) * k + at) : make_uint4(0, 0, 0, 0);
    }
    float acc[RT][EB];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
#pragma unroll
        for (int r = 0; r < RT; ++r) {
            const uint32_t words[4] = {a[r].x, a[r].y, a[r].z, a[r].w};   // little-endian: element 2 i in the low half
            const uint32_t word = words[j / 2];
            const float xv = __half2float(__ushort_as_half(static_cast<unsigned short>(j % 2 ? word >> 16 : word)));
#pragma unroll
            for (int e = 0; e < EB; ++e) {
                const float p = __fmul_rn(xv, w[e][j]);
                acc[r][e] = j == 0 ? p : __fadd_rn(acc[r][e], p);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RT; ++r) {
#pragma unroll
        for (int e = 0; e < EB; ++e) leaves[r * EB + e][t >> 5][t & 31] = acc[r][e];
    }
    __syncthreads();
    // Thread (pair, q): warp q's lane tree; then (w0 + w2) + (w1 + w3) across the pair's four threads.
    const int q = t & 3;
#pragma unroll
    for (int first = 0; first < RT * EB; first += LEAVES / 4) {
        const int pair = first + (t >> 2);
        const bool live = pair < RT * EB;
        const float v = live ? lane_tree(leaves[pair][q]) : 0.f;
        float u = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
        u = __fadd_rn(u, __shfl_xor_sync(0xffffffffu, u, 1));
        const int r = row0 + pair / EB, e = col0 + pair % EB;
        if (live && q == 0 && r < m && e < n) parts[(int64_t(block) * m + r) * n + e] = u;
    }
}

__global__ void gate_finish(const float* __restrict__ parts, float* __restrict__ out, int64_t size, int blocks) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size) return;
    float dot = 0.f;
    for (int b = 0; b < blocks; ++b) dot = __fadd_rn(dot, parts[int64_t(b) * size + i]);
    out[i] = dot;
}

template <bool BF16, int RT, int EB>
void launch(const at::Tensor& x, const void* weight, at::Tensor& parts, int m, int n, int k, cudaStream_t stream) {
    const dim3 grid((n + EB - 1) / EB, k / BLOCK, (m + RT - 1) / RT);
    gate_blocks<BF16, RT, EB><<<grid, LEAVES, 0, stream>>>(
        reinterpret_cast<const __half*>(x.data_ptr<at::Half>()), weight, parts.data_ptr<float>(), m, n, k);
}

template <bool BF16>
bool dispatch(int64_t rt, int64_t eb, const at::Tensor& x, const void* weight, at::Tensor& parts, int m, int n,
              int k, cudaStream_t stream) {
#define TF_GATE_TILE(R, E)                                         \
    if (rt == R && eb == E) {                                      \
        launch<BF16, R, E>(x, weight, parts, m, n, k, stream);     \
        return true;                                               \
    }
    TF_GATE_TILE(4, 4) TF_GATE_TILE(8, 4) TF_GATE_TILE(4, 8)   // ds41_gate.TILES (measured)
#undef TF_GATE_TILE
    return false;
}

constexpr int ROWS_BN = 64;       // weight rows (output columns) per CTA
constexpr int ROWS_KS = 32;       // K elements per step (shared tile)
constexpr int ROWS_KC = 512;      // K elements per split (blockIdx.y)
constexpr int ROWS_THREADS = 256;

// One CTA: MT x 64 outputs over K split blockIdx.y. Thread (ty, tx) = (t / 16, t % 16) owns rows ty * R .. + R - 1
// and columns tx * 4 .. + 3 (R = MT / 16). Global -> shared: weight row c = t / 4, 8 elements (t % 4) * 8 .. of the
// step (one uint4, widened BF16 -> FP32 exactly); activation row t / 4 likewise for t < 4 MT (FP16 -> FP32 exact).
template <int MT>
__global__ void __launch_bounds__(ROWS_THREADS) rows_parts(const __half* __restrict__ x,
                                                          const uint16_t* __restrict__ w0,
                                                          const uint16_t* __restrict__ w1, int n0, int ntot,
                                                          float* __restrict__ parts, int m, int k) {
    constexpr int R = MT / 16;
    constexpr int STEPS = ROWS_KC / ROWS_KS;
    static_assert(STEPS % 2 == 0, "rows_parts: steps alternate the two register slots");
    __shared__ __align__(16) float xs[2][ROWS_KS][MT];
    __shared__ __align__(16) float ws[2][ROWS_KS][ROWS_BN];
    const int t = threadIdx.x, tx = t & 15, ty = t >> 4;
    const int col0 = blockIdx.x * ROWS_BN, row0 = blockIdx.z * MT;
    const uint16_t* w = col0 < n0 ? w0 + int64_t(col0) * k : w1 + int64_t(col0 - n0) * k;
    const int64_t k0 = int64_t(blockIdx.y) * ROWS_KC + (t & 3) * 8;
    const int lr = t >> 2, lk = (t & 3) * 8;          // loader: tile row / column, first step element
    const bool xl = t < 4 * MT && row0 + lr < m;
    const uint16_t* wp = w + int64_t(lr) * k + k0;
    const __half* xp = xl ? x + int64_t(row0 + lr) * k + k0 : x;
    // Two register slots: at the start of step s one holds step s + 1 (fetched, not staged), the other is free.
    uint4 wa, wb, xa = make_uint4(0, 0, 0, 0), xb = make_uint4(0, 0, 0, 0);
    auto fetch = [&](int step, uint4& wr, uint4& xr) {
        wr = __ldg(reinterpret_cast<const uint4*>(wp + step * ROWS_KS));
        if (xl) xr = __ldg(reinterpret_cast<const uint4*>(xp + step * ROWS_KS));
    };
    auto stage = [&](int b, const uint4& wr, const uint4& xr) {
        const uint32_t ww[4] = {wr.x, wr.y, wr.z, wr.w}, xw[4] = {xr.x, xr.y, xr.z, xr.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            ws[b][lk + 2 * i][lr] = __uint_as_float(ww[i] << 16);
            ws[b][lk + 2 * i + 1][lr] = __uint_as_float(ww[i] & 0xffff0000u);
        }
        if (t < 4 * MT) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&xw[i]));
                xs[b][lk + 2 * i][lr] = f.x;
                xs[b][lk + 2 * i + 1][lr] = f.y;
            }
        }
    };
    float acc[R][4] = {};
    auto iterate = [&](int step, const uint4& hw, const uint4& hx, uint4& fw, uint4& fx) {
        const int b = step & 1;
        if (step + 2 < STEPS) fetch(step + 2, fw, fx);
        float part[R][4];
#pragma unroll
        for (int kk = 0; kk < ROWS_KS; ++kk) {
            float a[R];
            if constexpr (R == 4) {
                const float4 v = *reinterpret_cast<const float4*>(&xs[b][kk][ty * 4]);
                a[0] = v.x, a[1] = v.y, a[2] = v.z, a[3] = v.w;
            } else if constexpr (R == 2) {
                const float2 v = *reinterpret_cast<const float2*>(&xs[b][kk][ty * 2]);
                a[0] = v.x, a[1] = v.y;
            } else {
                a[0] = xs[b][kk][ty];
            }
            const float4 v = *reinterpret_cast<const float4*>(&ws[b][kk][tx * 4]);
            const float c[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    part[r][j] = kk == 0 ? __fmul_rn(a[r], c[j]) : __fmaf_rn(a[r], c[j], part[r][j]);
        }
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[r][j] = step == 0 ? part[r][j] : __fadd_rn(acc[r][j], part[r][j]);
        if (step + 1 < STEPS) stage(b ^ 1, hw, hx);
        __syncthreads();
    };
    fetch(0, wa, xa);
    stage(0, wa, xa);
    fetch(1, wa, xa);
    __syncthreads();
#pragma unroll 1
    for (int step = 0; step < STEPS; step += 2) {
        iterate(step, wa, xa, wb, xb);
        iterate(step + 1, wb, xb, wa, xa);
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + ty * R + r;
        if (row < m)
            *reinterpret_cast<float4*>(parts + (int64_t(blockIdx.y) * m + row) * ntot + col0 + tx * 4) =
                make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
    }
}

// out0 / out1 = the splits of parts [splits, M, n0 + n1] added in K order.
__global__ void rows_finish(const float* __restrict__ parts, float* __restrict__ out0, float* __restrict__ out1,
                            int m, int n0, int ntot, int splits) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x, size = int64_t(m) * ntot;
    if (i >= size) return;
    float dot = parts[i];
    for (int b = 1; b < splits; ++b) dot = __fadd_rn(dot, parts[int64_t(b) * size + i]);
    const int64_t r = i / ntot;
    const int c = int(i % ntot);
    if (c < n0)
        out0[r * n0 + c] = dot;
    else
        out1[r * (ntot - n0) + c - n0] = dot;
}

}  // namespace

void ds41_gate_projection(const at::Tensor& x, const at::Tensor& weight, at::Tensor parts, at::Tensor out,
                          int64_t rt, int64_t eb) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.dim() == 2 && x.is_contiguous(),
                "ds41_gate: x must be contiguous CUDA FP16 [M, K]");
    const bool bf16 = weight.scalar_type() == at::kBFloat16;
    TORCH_CHECK(weight.device() == x.device() && (bf16 || weight.scalar_type() == at::kFloat) && weight.dim() == 2 &&
                    weight.is_contiguous() && weight.size(1) == x.size(1),
                "ds41_gate: weight must be contiguous BF16/FP32 [N, K] on x's device");
    const int64_t m = x.size(0), n = weight.size(0), k = x.size(1);
    TORCH_CHECK(m >= 1 && m <= 64 && n >= 1 && n <= (int64_t(1) << 24) && k >= BLOCK && k % BLOCK == 0 &&
                    k / BLOCK <= 65535,
                "ds41_gate: shape outside 1 <= M <= 64, K % 1024 == 0");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16 == 0,
                "ds41_gate: x and weight must be 16-byte aligned");
    TORCH_CHECK(parts.device() == x.device() && parts.scalar_type() == at::kFloat && parts.is_contiguous() &&
                    parts.dim() == 3 && parts.size(0) == k / BLOCK && parts.size(1) == m && parts.size(2) == n,
                "ds41_gate: parts must be contiguous FP32 [K / 1024, M, N]");
    TORCH_CHECK(out.device() == x.device() && out.scalar_type() == at::kFloat && out.is_contiguous() &&
                    out.dim() == 2 && out.size(0) == m && out.size(1) == n,
                "ds41_gate: out must be contiguous FP32 [M, N]");
    const c10::cuda::CUDAGuard guard(x.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const bool known = bf16 ? dispatch<true>(rt, eb, x, weight.data_ptr(), parts, int(m), int(n), int(k), stream)
                            : dispatch<false>(rt, eb, x, weight.data_ptr(), parts, int(m), int(n), int(k), stream);
    TORCH_CHECK(known, "ds41_gate: no instantiated tile ", rt, " x ", eb);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const int64_t size = m * n;
    gate_finish<<<unsigned((size + 255) / 256), 256, 0, stream>>>(parts.data_ptr<float>(), out.data_ptr<float>(),
                                                                   size, int(k / BLOCK));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void ds41_rows_projection(const at::Tensor& x, const std::vector<at::Tensor>& weights, at::Tensor parts,
                          const std::vector<at::Tensor>& outs) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.dim() == 2 && x.is_contiguous() &&
                    reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
                "ds41_rows: x must be 16-byte aligned contiguous CUDA FP16 [M, K]");
    const int64_t m = x.size(0), k = x.size(1);
    TORCH_CHECK(m >= 1 && k >= ROWS_KC && k % ROWS_KC == 0 && k / ROWS_KC <= 65535 && k <= (int64_t(1) << 26),
                "ds41_rows: shape outside M >= 1, K % 512 == 0");
    TORCH_CHECK((weights.size() == 1 || weights.size() == 2) && outs.size() == weights.size(),
                "ds41_rows: one or two weights and outputs");
    int64_t n[2] = {0, 0};
    for (size_t i = 0; i < weights.size(); ++i) {
        const at::Tensor& w = weights[i];
        TORCH_CHECK(w.device() == x.device() && w.scalar_type() == at::kBFloat16 && w.dim() == 2 && w.is_contiguous() &&
                        w.size(1) == k && w.size(0) >= ROWS_BN && w.size(0) % ROWS_BN == 0 &&
                        reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
                    "ds41_rows: weights must be 16-byte aligned contiguous BF16 [N, K], N % 64 == 0");
        n[i] = w.size(0);
        TORCH_CHECK(outs[i].device() == x.device() && outs[i].scalar_type() == at::kFloat && outs[i].is_contiguous() &&
                        outs[i].dim() == 2 && outs[i].size(0) == m && outs[i].size(1) == n[i],
                    "ds41_rows: outputs must be contiguous FP32 [M, N]");
    }
    const int64_t ntot = n[0] + n[1], splits = k / ROWS_KC;
    TORCH_CHECK(ntot / ROWS_BN <= 65535 && m * ntot <= (int64_t(1) << 31) / splits,
                "ds41_rows: output too large");
    TORCH_CHECK(parts.device() == x.device() && parts.scalar_type() == at::kFloat && parts.is_contiguous() &&
                    parts.dim() == 3 && parts.size(0) == splits && parts.size(1) == m && parts.size(2) == ntot,
                "ds41_rows: parts must be contiguous FP32 [K / 512, M, N0 + N1]");
    const c10::cuda::CUDAGuard guard(x.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const __half* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
    const uint16_t* w0 = reinterpret_cast<const uint16_t*>(weights[0].data_ptr());
    const uint16_t* w1 = weights.size() == 2 ? reinterpret_cast<const uint16_t*>(weights[1].data_ptr()) : w0;
    const int mt = m <= 16 ? 16 : m <= 32 ? 32 : 64;
    const dim3 grid(unsigned(ntot / ROWS_BN), unsigned(splits), unsigned((m + mt - 1) / mt));
    TORCH_CHECK(grid.z <= 65535, "ds41_rows: too many rows");
    float* pp = parts.data_ptr<float>();
    if (mt == 16)
        rows_parts<16><<<grid, ROWS_THREADS, 0, stream>>>(xp, w0, w1, int(n[0]), int(ntot), pp, int(m), int(k));
    else if (mt == 32)
        rows_parts<32><<<grid, ROWS_THREADS, 0, stream>>>(xp, w0, w1, int(n[0]), int(ntot), pp, int(m), int(k));
    else
        rows_parts<64><<<grid, ROWS_THREADS, 0, stream>>>(xp, w0, w1, int(n[0]), int(ntot), pp, int(m), int(k));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const int64_t size = m * ntot;
    rows_finish<<<unsigned((size + 255) / 256), 256, 0, stream>>>(
        pp, outs[0].data_ptr<float>(), outs.size() == 2 ? outs[1].data_ptr<float>() : nullptr, int(m), int(n[0]),
        int(ntot), int(splits));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
