// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1 prompt index scores at the decoder candidate pool's slots only (SM70).
//
// Provenance: the candidate kernel of the friend's 1Cat overlay patch 191 (ds41mu_pfscore.cu, Apache-2.0).
// TensorFold changes: the head combine is attention_ops._pf_combine's at TP8 (8 rank groups of 4 heads, head order,
// not patch 191's 4 groups of 8); int64 positions only; a fixed 1024 slots per CTA; tensor checks in the .cpp.
//
// Slot j of row r is index position p = candidates[r, j / block] * block + j % block, visible when
// p < (positions[r] + 1) / ratio. For a visible slot, over the row's 32 heads (rank g's are 4 g .. 4 g + 3):
//   x_h = fp16(q[r, h] . keys[p])          FP32 tensor-core accumulation, then the FP16 value cuBLAS would store
//   y_h = fp16(relu(x_h) * w[r, h])        (a NaN score counts as 0, as _pf_term's)
//   p_g = fp16(((y_4g + y_4g+1) + y_4g+2) + y_4g+3)    FP32 sums from +0
//   out[r, j] = fp16(((p_0 + p_1) + ...) + p_7)        FP32 sums in rank order
// The operands are FP4 values (E2M1 times a power of two per 32 channels), so a dot whose four group scales span
// up to 9 binades is exact in FP32 and the score equals torch.mm + _pf_combine's bit for bit whatever either sum's
// order; a wider span leaves both within one FP32 accumulation error before the same FP16 rounding.
//
// One CTA: 1 row x 32 heads x up to 1024 slots in tiles of 64 keys, 4 warps (16 heads x 32 keys each), ~27 KB of
// static shared memory. No state across calls; every output depends on its own row and slot only.
#include <cuda_fp16.h>
#include <mma.h>
#include <cstdint>
#include "ds41_pool_scores_launch.h"

namespace {
using namespace nvcuda;
using ds41_pool_scores::kDim;
using ds41_pool_scores::kHeads;

constexpr int kGroups = 8, kPer = kHeads / kGroups;
constexpr int kWarps = 4, kThreads = 32 * kWarps;
constexpr int kTile = 64;                 // keys per step (32 per warp pair)
constexpr int kKeyLd = kDim + 8;          // halves per staged key (the padding avoids bank conflicts)
constexpr int kAccLd = kTile + 4;         // floats per accumulator row
constexpr int kSlots = 1024;              // slots per CTA
static_assert(kSlots % kTile == 0);

__device__ __forceinline__ float fp16r(float x) { return __half2float(__float2half_rn(x)); }

// _pf_combine for one (row, slot): dots[h * stride] is head h's FP32 dot.
__device__ __forceinline__ __half combine(const float* dots, int stride, const float* w) {
    float total = 0.f;
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
        float sum = 0.f;
#pragma unroll
        for (int h = 0; h < kPer; ++h) {
            const float x = fp16r(dots[(kPer * g + h) * stride]);
            const float y = fp16r(__fmul_rn(x > 0.f ? x : 0.f, w[kPer * g + h]));
            sum = __fadd_rn(sum, y);      // h = 0: +0 + y = y, and -0 becomes +0 (_pf_combine's first term)
        }
        const float part = fp16r(sum);
        total = g == 0 ? part : __fadd_rn(total, part);
    }
    return __float2half_rn(total);
}

__global__ __launch_bounds__(kThreads) void pool_scores(
    const __half* __restrict__ q, const __half* __restrict__ weights, const __half* __restrict__ keys, int64_t n_keys,
    const int32_t* __restrict__ candidates, int64_t candidate_stride, int block, const int64_t* __restrict__ positions,
    int ratio, __half* __restrict__ out, int64_t out_stride, int slots) {
    __shared__ __align__(32) __half ks[kTile][kKeyLd];
    __shared__ __align__(32) float dots[kHeads][kAccLd];
    __shared__ float ws[kHeads];
    __shared__ int64_t at[kTile];         // the tile's index positions, -1 for a slot without a visible one
    const int r = int(blockIdx.x), first = int(blockIdx.y) * kSlots, t = int(threadIdx.x), warp = t / 32;
    const int stop = min(first + kSlots, slots);
    const int64_t visible = min((positions[r] + 1) / ratio, n_keys);
    if (t < kHeads) ws[t] = __half2float(weights[int64_t(r) * kHeads + t]);
    // This warp's 16 heads, all 128 channels, in registers for the whole CTA.
    const __half* heads = q + (int64_t(r) * kHeads + (warp % 2) * 16) * kDim;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[kDim / 16];
#pragma unroll
    for (int k = 0; k < kDim / 16; ++k) wmma::load_matrix_sync(a[k], heads + 16 * k, kDim);
    const int32_t* pool = candidates + int64_t(r) * candidate_stride;
    for (int base = first; base < stop; base += kTile) {
        __syncthreads();                  // the previous tile's results are written: at / ks / dots are free
        if (t < kTile) {
            const int j = base + t;
            int64_t p = -1;
            if (j < stop) {
                const int64_t b = pool[j / block];
                if (b >= 0) p = b * block + j % block;
                if (p >= visible) p = -1;
            }
            at[t] = p;
        }
        __syncthreads();
        for (int i = t; i < kTile * kDim / 8; i += kThreads) {
            const int n = i / (kDim / 8), d = i % (kDim / 8) * 8;
            const int64_t p = at[n];
            *reinterpret_cast<uint4*>(&ks[n][d]) =
                p >= 0 ? *reinterpret_cast<const uint4*>(keys + p * kDim + d) : make_uint4(0U, 0U, 0U, 0U);
        }
        __syncthreads();
        const int half = (warp / 2) * (kTile / 2);
#pragma unroll
        for (int n = 0; n < kTile / 2; n += 16) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.f);
#pragma unroll
            for (int k = 0; k < kDim / 16; ++k) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
                wmma::load_matrix_sync(b, &ks[half + n][16 * k], kKeyLd);
                wmma::mma_sync(acc, a[k], b, acc);
            }
            wmma::store_matrix_sync(&dots[(warp % 2) * 16][half + n], acc, kAccLd, wmma::mem_row_major);
        }
        __syncthreads();
        if (t < kTile && at[t] >= 0) out[int64_t(r) * out_stride + base + t] = combine(&dots[0][t], kAccLd, ws);
    }
}

}  // namespace

namespace ds41_pool_scores {

cudaError_t launch(const __half* q, const __half* weights, const __half* keys, int64_t n_keys, const int32_t* candidates,
                   int64_t candidate_stride, int block, const int64_t* positions, int ratio, __half* out,
                   int64_t out_stride, int rows, int slots, cudaStream_t stream) {
    pool_scores<<<dim3(rows, (slots + kSlots - 1) / kSlots), kThreads, 0, stream>>>(
        q, weights, keys, n_keys, candidates, candidate_stride, block, positions, ratio, out, out_stride, slots);
    return cudaGetLastError();
}

}  // namespace ds41_pool_scores
