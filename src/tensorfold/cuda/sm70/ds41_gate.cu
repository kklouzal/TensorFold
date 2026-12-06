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
//
// ds41_tensor_rows (prompt rows of the router gate and the ratio-2 compressor): the same products on HMMA. Every
// BF16 coefficient matrix w_i is exactly h_i * 2^-a_i with h_i FP16 (one power-of-two shift per matrix, checked at
// load by ds41_gate.fp16_shift), so the tensor cores' FP16 x FP16 products of FP16 x and h_i are the exact FP32
// products of x and w_i times 2^a_i. The tensor cores' FP32 accumulation is not round-to-nearest: on V100 each k4
// step aligns its terms to the largest and truncates. One 5120-long HMMA chain was 1.6x less accurate than cuBLAS's
// FP32 sgemm vs FP64 (biased toward zero), and 64-value HMMA chunks summed in FP32 were still 1.3x less accurate on
// real hidden rows (their outlier channels set the alignment of the rest of their chunk and of the running sum). So
// each warp runs TC_CHUNK (32) K values of HMMA into a fresh accumulator (zero C) and adds that chunk into an
// FP64 total (its rounding, under K / 32 x 2^-53 of the chunks' magnitudes, is far below the output's FP32 rounding);
// the output is the total times 2^-a_i (exact), rounded once to FP32. A CTA (4 warps) owns a 64 x 64
// output tile: per 32-value K step it loads the FP16 x tile and the BF16 w tile (converted exactly to h in registers)
// into the other of two shared-memory stages, and each warp runs 2 x 2 wmma 16x16x16 tiles per 16 K. Each output is
// a fixed function of its row and column operands (independent of M). No state across calls.
#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cstdint>
#include <cmath>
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

constexpr int TC_BN = 64, TC_KALIGN = 64;

// BM x 64 outputs per CTA, BK K values per stage, WARPS_M x 2 warps of (BM / WARPS_M) x 32 outputs, two
// shared-memory stages (the next stage's global loads in flight during the MMAs), CHUNK-value HMMA chunks.
// prefill2 call 5 (one V100, 185 W, real router / compressor rows vs FP64): rel L2 / cuBLAS sgemm's, median (max)
// over 80 gate and 12 compressor matrices: CHUNK 16 0.30 (0.40) / 0.16 (0.46), 32 0.33 (0.51) / 0.20 (0.51), 64 0.54
// (0.66) / 0.28 (0.58) but max abs error above sgemm's on 3 gates; 32 is faster than 16 (e.g. router 8192 rows 1283
// vs 1447 us). BK 64 (220-254 registers, 2 CTAs / SM) beat BK 32 (168, 3 CTAs / SM) only in some single-wave sizes.
constexpr int TC_BM = 64, TC_BK = 32, TC_WARPS_M = 2, TC_CHUNK = 32, TC_THREADS = 64 * TC_WARPS_M;
// Every admitted K (a multiple of TC_KALIGN) is whole stages and whole chunks: the last chunk is added to the total.
static_assert(TC_KALIGN % TC_BK == 0 && TC_KALIGN % TC_CHUNK == 0);

template <int BM, int BK, int WARPS_M, int CHUNK>
__global__ void __launch_bounds__(64 * WARPS_M) tensor_rows(const __half* __restrict__ x, int m, int k,
                                                          const uint16_t* __restrict__ w0,
                                                          const uint16_t* __restrict__ w1, int tiles0, float scale0,
                                                          float scale1, float* __restrict__ out0,
                                                          float* __restrict__ out1, int n0, int n1) {
    using namespace nvcuda;
    constexpr int THREADS = 64 * WARPS_M, LD = BK + 8;
    constexpr int FM = BM / WARPS_M / 16;            // 16-row fragments per warp
    constexpr int A_LOADS = BM * BK / 8 / THREADS, B_LOADS = TC_BN * BK / 8 / THREADS;
    constexpr int STAGE = (BM + TC_BN) * LD;         // halves per shared-memory stage
    constexpr int IN_BYTES = 2 * STAGE * 2, OUT_BYTES = BM * TC_BN * 4;
    static_assert(FM >= 1 && A_LOADS >= 1 && B_LOADS >= 1 && CHUNK % 16 == 0 && (BK % CHUNK == 0 || CHUNK % BK == 0));
    __shared__ __align__(128) unsigned char smem[IN_BYTES > OUT_BYTES ? IN_BYTES : OUT_BYTES];
    __half* stages = reinterpret_cast<__half*>(smem);
    float* sc = reinterpret_cast<float*>(smem);

    const bool second = int(blockIdx.y) >= tiles0;
    const uint16_t* w = second ? w1 : w0;
    const int n_base = (second ? int(blockIdx.y) - tiles0 : int(blockIdx.y)) * TC_BN;
    const float scale = second ? scale1 : scale0;
    const int row0 = int(blockIdx.x) * BM;
    const int warp = int(threadIdx.x) / 32, wm = warp / 2, wn = warp % 2;

    using Acc = wmma::fragment<wmma::accumulator, 16, 16, 16, float>;
    constexpr int E = Acc::num_elements;
    Acc acc[FM][2], zero;
    wmma::fill_fragment(zero, 0.0f);
    double total[FM][2][E];
    for (int i = 0; i < FM; ++i)
        for (int j = 0; j < 2; ++j)
            for (int t = 0; t < E; ++t) total[i][j][t] = 0.0;
    uint4 ra[A_LOADS], rb[B_LOADS];
    auto load = [&](int k0) {
        for (int l = 0; l < A_LOADS; ++l) {
            const int i = int(threadIdx.x) + l * THREADS, r = i / (BK / 8), c = i % (BK / 8) * 8;
            ra[l] = row0 + r < m ? *reinterpret_cast<const uint4*>(x + int64_t(row0 + r) * k + k0 + c)
                                 : make_uint4(0, 0, 0, 0);
        }
        for (int l = 0; l < B_LOADS; ++l) {
            const int i = int(threadIdx.x) + l * THREADS, r = i / (BK / 8), c = i % (BK / 8) * 8;
            rb[l] = *reinterpret_cast<const uint4*>(w + int64_t(n_base + r) * k + k0 + c);
        }
    };
    auto store = [&](__half* stage) {
        __half* sa = stage;
        __half* sb = stage + BM * LD;
        for (int l = 0; l < A_LOADS; ++l) {
            const int i = int(threadIdx.x) + l * THREADS, r = i / (BK / 8), c = i % (BK / 8) * 8;
            *reinterpret_cast<uint4*>(sa + r * LD + c) = ra[l];
        }
        for (int l = 0; l < B_LOADS; ++l) {
            const int i = int(threadIdx.x) + l * THREADS, r = i / (BK / 8), c = i % (BK / 8) * 8;
            const uint32_t in[4] = {rb[l].x, rb[l].y, rb[l].z, rb[l].w};
            uint32_t outw[4];
            for (int q = 0; q < 4; ++q) {
                // BF16 -> FP32 (exact widening) -> times 2^a (exact) -> FP16 (exact: checked at load).
                const __half lo = __float2half_rn(__fmul_rn(__uint_as_float(in[q] << 16), scale));
                const __half hi = __float2half_rn(__fmul_rn(__uint_as_float(in[q] & 0xffff0000u), scale));
                outw[q] = uint32_t(__half_as_ushort(lo)) | (uint32_t(__half_as_ushort(hi)) << 16);
            }
            *reinterpret_cast<uint4*>(sb + r * LD + c) = make_uint4(outw[0], outw[1], outw[2], outw[3]);
        }
    };

    const int steps = k / BK;
    load(0);
    store(stages);
    __syncthreads();
    for (int s = 0; s < steps; ++s) {
        if (s + 1 < steps) load((s + 1) * BK);
        const __half* sa = stages + (s & 1) * STAGE;
        const __half* sb = sa + BM * LD;
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af[FM];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bf[2];
            for (int i = 0; i < FM; ++i)
                wmma::load_matrix_sync(af[i], sa + (wm * FM * 16 + i * 16) * LD + kk, LD);
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(bf[j], sb + (wn * 32 + j * 16) * LD + kk, LD);
            const int at = s * BK + kk;                  // the K offset of this 16-value step
            const bool first = at % CHUNK == 0, last = (at + 16) % CHUNK == 0;
            for (int i = 0; i < FM; ++i)
                for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], af[i], bf[j], first ? zero : acc[i][j]);
            if (last)
                for (int i = 0; i < FM; ++i)
                    for (int j = 0; j < 2; ++j)
                        for (int t = 0; t < E; ++t) total[i][j][t] += double(acc[i][j].x[t]);
        }
        // The other stage was last read in step s - 1, before the previous barrier.
        if (s + 1 < steps) store(stages + ((s + 1) & 1) * STAGE);
        __syncthreads();
    }
    const double inverse = 1.0 / double(scale);      // a power of two: exact
    for (int i = 0; i < FM; ++i)
        for (int j = 0; j < 2; ++j) {
            for (int t = 0; t < E; ++t) acc[i][j].x[t] = __double2float_rn(total[i][j][t] * inverse);
            wmma::store_matrix_sync(sc + (wm * FM * 16 + i * 16) * TC_BN + wn * 32 + j * 16, acc[i][j], TC_BN,
                                    wmma::mem_row_major);
        }
    __syncthreads();
    float* out = second ? out1 : out0;
    const int n = second ? n1 : n0;
    for (int i = int(threadIdx.x); i < BM * TC_BN; i += THREADS) {
        const int r = i / TC_BN, c = i % TC_BN;
        if (row0 + r < m) out[int64_t(row0 + r) * n + n_base + c] = sc[i];
    }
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

// out_i [M, N_i] FP32 = x @ w_i.T for FP16 x [M, K] (K % 64 == 0) and one or two BF16 w_i [N_i, K] (N_i % 64 == 0)
// whose values are exactly FP16 after times 2^shift_i (ds41_gate.fp16_shift); see tensor_rows.
void ds41_tensor_rows(const at::Tensor& x, const std::vector<at::Tensor>& weights, const std::vector<int64_t>& shifts,
                      const std::vector<at::Tensor>& outs) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.dim() == 2 && x.is_contiguous() &&
                    reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
                "ds41_tensor_rows: x must be 16-byte aligned contiguous CUDA FP16 [M, K]");
    const int64_t m = x.size(0), k = x.size(1);
    TORCH_CHECK(m >= 1 && m <= (int64_t(1) << 26) && k >= TC_KALIGN && k % TC_KALIGN == 0 && k <= (int64_t(1) << 20),
                "ds41_tensor_rows: shape outside 1 <= M <= 2^26, 64 <= K <= 2^20, K % 64 == 0");
    TORCH_CHECK((weights.size() == 1 || weights.size() == 2) && outs.size() == weights.size() &&
                    shifts.size() == weights.size(),
                "ds41_tensor_rows: one or two weights, shifts and outputs");
    int64_t n[2] = {0, 0};
    float scale[2] = {1.0f, 1.0f};
    for (size_t i = 0; i < weights.size(); ++i) {
        const at::Tensor& w = weights[i];
        TORCH_CHECK(w.device() == x.device() && w.scalar_type() == at::kBFloat16 && w.dim() == 2 && w.is_contiguous() &&
                        w.size(1) == k && w.size(0) >= TC_BN && w.size(0) % TC_BN == 0 &&
                        reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
                    "ds41_tensor_rows: weights must be 16-byte aligned contiguous BF16 [N, K], N % 64 == 0");
        TORCH_CHECK(shifts[i] >= -100 && shifts[i] <= 100, "ds41_tensor_rows: shift out of range");
        n[i] = w.size(0);
        scale[i] = std::ldexp(1.0f, int(shifts[i]));
        TORCH_CHECK(outs[i].device() == x.device() && outs[i].scalar_type() == at::kFloat && outs[i].is_contiguous() &&
                        outs[i].dim() == 2 && outs[i].size(0) == m && outs[i].size(1) == n[i],
                    "ds41_tensor_rows: outputs must be contiguous FP32 [M, N]");
    }
    const int64_t tiles = (n[0] + n[1]) / TC_BN;
    TORCH_CHECK(tiles <= 65535, "ds41_tensor_rows: too many columns");
    const c10::cuda::CUDAGuard guard(x.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const __half* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
    const uint16_t* w0 = reinterpret_cast<const uint16_t*>(weights[0].data_ptr());
    const uint16_t* w1 = weights.size() == 2 ? reinterpret_cast<const uint16_t*>(weights[1].data_ptr()) : w0;
    float* o0 = outs[0].data_ptr<float>();
    float* o1 = outs.size() == 2 ? outs[1].data_ptr<float>() : o0;
    const dim3 grid(unsigned((m + TC_BM - 1) / TC_BM), unsigned(tiles));
    tensor_rows<TC_BM, TC_BK, TC_WARPS_M, TC_CHUNK><<<grid, TC_THREADS, 0, stream>>>(
        xp, int(m), int(k), w0, w1, int(n[0] / TC_BN), scale[0], scale[1], o0, o1, int(n[0]), int(n[1]));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
