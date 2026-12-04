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
#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cstdint>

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
