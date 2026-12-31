// Weight-streaming tensor-core GEMM for small-row FP16 dense projections on SM70.
//
// out[r, n] = sum_k x[r, k] * w[n, k] for r < rows (<= 32), w row-major [N, K].
// Each CTA streams a BN x (K slice) slab of w exactly once with 128-bit loads
// (two register stages keep the next two BK chunks in flight during MMAs),
// stages the matching x chunk, and accumulates in FP32 WMMA fragments. Small-N
// shapes split K across CTAs; partial tiles go to a caller-owned FP32 workspace
// and the last-arriving CTA of a tile sums them in fixed split order, rounds
// once to the output dtype, and resets its arrival counter (graph-replayable).
// The launch configuration is a pure function of (rows, N, K), so a
// shape's reduction order is fixed; it differs from cuBLAS's order.
//
// Each warp's WMMA accumulator runs through its whole K slice inside the tensor
// core, whose FP32 accumulation aligns and truncates (V100: not round-to-nearest).
#include <cuda_fp16.h>
#include <mma.h>
#include <cstdint>

#include "dense_small_launch.h"

namespace {
using namespace providerone::dense_small;


template <int MT, int WARPS, int BK, bool OUT_F32>
__global__ __launch_bounds__(WARPS * 32)
void small_gemm_kernel(const __half* __restrict__ x, int64_t ldx, const __half* __restrict__ w,
                       void* __restrict__ out, int64_t ldo, float* __restrict__ workspace,
                       unsigned* __restrict__ counters, int rows, int n_total, int k_total,
                       int chunks_per_split, int splits) {
    namespace wmma = nvcuda::wmma;
    constexpr int THREADS = WARPS * 32, BN = WARPS * 16, LD = BK + 8, VPR = BK / 8;
    constexpr int WV = BN * VPR / THREADS;
    constexpr int XV = (MT * VPR + THREADS - 1) / THREADS;
    static_assert(BN * VPR % THREADS == 0 && MT * BN <= SLAB, "weight chunk must split evenly over threads");
    constexpr int STAGE_BYTES = (BN + MT) * LD * 2, RESULT_BYTES = MT * BN * 4;
    // The FP32 result tile reuses the staging bytes after the last chunk's MMAs.
    __shared__ __align__(32) unsigned char smem[STAGE_BYTES > RESULT_BYTES ? STAGE_BYTES : RESULT_BYTES];
    __half* sw = reinterpret_cast<__half*>(smem);
    __half* sx = sw + BN * LD;
    float* sc = reinterpret_cast<float*>(smem);
    __shared__ bool last_arrival;
    const int warp = threadIdx.x / 32;
    const int tile = blockIdx.x, split = blockIdx.y;
    const int n0 = tile * BN;
    const int chunks = (k_total + BK - 1) / BK;
    const int c0 = split * chunks_per_split, c1 = min(chunks, c0 + chunks_per_split);
    uint4 rw[WV], rx[XV], rw2[WV], rx2[XV];
    auto load = [&](int c, uint4 (&rw)[WV], uint4 (&rx)[XV]) {
        const int k0 = c * BK;
#pragma unroll
        for (int i = 0; i < WV; ++i) {
            const int at = threadIdx.x + i * THREADS;
            const int n = n0 + at / VPR, k = k0 + at % VPR * 8;
            rw[i] = n < n_total && k < k_total
                ? __ldg(reinterpret_cast<const uint4*>(w + int64_t(n) * k_total + k)) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int i = 0; i < XV; ++i) {
            const int at = threadIdx.x + i * THREADS;
            const int r = at / VPR, k = k0 + at % VPR * 8;
            rx[i] = at < MT * VPR && r < rows && k < k_total
                ? *reinterpret_cast<const uint4*>(x + int64_t(r) * ldx + k) : make_uint4(0, 0, 0, 0);
        }
    };
    auto stage = [&](const uint4 (&rw)[WV], const uint4 (&rx)[XV]) {
#pragma unroll
        for (int i = 0; i < WV; ++i) {
            const int at = threadIdx.x + i * THREADS;
            *reinterpret_cast<uint4*>(sw + (at / VPR) * LD + at % VPR * 8) = rw[i];
        }
#pragma unroll
        for (int i = 0; i < XV; ++i) {
            const int at = threadIdx.x + i * THREADS;
            if (at < MT * VPR) *reinterpret_cast<uint4*>(sx + (at / VPR) * LD + at % VPR * 8) = rx[i];
        }
    };
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[MT / 16];
#pragma unroll
    for (int m = 0; m < MT / 16; ++m) wmma::fill_fragment(acc[m], 0.0f);
    auto compute = [&]() {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::load_matrix_sync(b, sw + warp * 16 * LD + kk, LD);
#pragma unroll
            for (int m = 0; m < MT / 16; ++m) {
                wmma::load_matrix_sync(a, sx + m * 16 * LD + kk, LD);
                wmma::mma_sync(acc[m], a, b, acc[m]);
            }
        }
    };
    // Two register stages: chunks c+1 and c+2 are in flight while c computes.
    if (c0 < c1) load(c0, rw, rx);
    if (c0 + 1 < c1) load(c0 + 1, rw2, rx2);
    for (int c = c0; c < c1; c += 2) {
        stage(rw, rx);
        __syncthreads();
        if (c + 2 < c1) load(c + 2, rw, rx);
        compute();
        __syncthreads();
        if (c + 1 >= c1) break;
        stage(rw2, rx2);
        __syncthreads();
        if (c + 3 < c1) load(c + 3, rw2, rx2);
        compute();
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < MT / 16; ++m)
        wmma::store_matrix_sync(sc + m * 16 * BN + warp * 16, acc[m], BN, wmma::mem_row_major);
    __syncthreads();
    auto publish = [&](int r, int n, float value) {
        const int64_t dest = int64_t(r) * ldo + n;
        if constexpr (OUT_F32) static_cast<float*>(out)[dest] = value;
        else static_cast<__half*>(out)[dest] = __float2half_rn(value);
    };
    if (splits == 1) {
        for (int at = threadIdx.x; at < rows * BN; at += THREADS) {
            const int n = n0 + at % BN;
            if (n < n_total) publish(at / BN, n, sc[at]);
        }
        return;
    }
    // Split K: publish this slice's FP32 tile, then the last arrival sums all
    // slices in split order. Workspace layout [tile][split][SLAB] (rows x BN within a slab).
    float* mine = workspace + (int64_t(tile) * splits + split) * SLAB;
    for (int at = threadIdx.x; at < rows * BN; at += THREADS) mine[at] = sc[at];
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned arrived = atomicAdd(counters + tile, 1u);
        last_arrival = arrived == unsigned(splits - 1);
        if (last_arrival) counters[tile] = 0u;   // all slices arrived; reset for the next launch
    }
    __syncthreads();
    if (!last_arrival) return;
    __threadfence();
    const float* base = workspace + int64_t(tile) * splits * SLAB;
    for (int at = threadIdx.x; at < rows * BN; at += THREADS) {
        const int n = n0 + at % BN;
        if (n >= n_total) continue;
        float value = __ldcg(base + at);
        for (int s = 1; s < splits; ++s) value += __ldcg(base + int64_t(s) * SLAB + at);
        publish(at / BN, n, value);
    }
}

template <int MT, int WARPS, int BK, bool F32>
void launch_tile(const Plan& p, const __half* x, int64_t ldx, const __half* w, void* out, int64_t ldo,
                 float* workspace, unsigned* counters, int rows, int n_total, int k_total, cudaStream_t stream) {
    small_gemm_kernel<MT, WARPS, BK, F32><<<dim3(p.tiles, p.splits), WARPS * 32, 0, stream>>>(
        x, ldx, w, out, ldo, workspace, counters, rows, n_total, k_total, p.chunks_per_split, p.splits);
}

template <bool F32>
void dispatch(const Plan& p, const __half* x, int64_t ldx, const __half* w, void* out, int64_t ldo, float* workspace,
              unsigned* counters, int rows, int n, int k, cudaStream_t stream) {
    const auto go = [&](auto tile) { tile(p, x, ldx, w, out, ldo, workspace, counters, rows, n, k, stream); };
    if (p.mt == 16 && p.warps == 4) go(launch_tile<16, 4, 64, F32>);
    else if (p.mt == 16) go(launch_tile<16, 2, 128, F32>);
    else if (p.warps == 4) go(launch_tile<32, 4, 64, F32>);
    else go(launch_tile<32, 2, 64, F32>);
}
} // namespace

namespace providerone::dense_small {

void launch(const Plan& p, bool f32, const __half* x, int64_t ldx, const __half* w, void* out, int64_t ldo, float* workspace,
            unsigned* counters, int rows, int n_total, int k_total, cudaStream_t stream) {
    if (f32) dispatch<true>(p, x, ldx, w, out, ldo, workspace, counters, rows, n_total, k_total, stream);
    else dispatch<false>(p, x, ldx, w, out, ldo, workspace, counters, rows, n_total, k_total, stream);
}

}  // namespace providerone::dense_small
