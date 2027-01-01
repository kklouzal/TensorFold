// SPDX-License-Identifier: Apache-2.0
// Prompt rows' expand, collapse and partial mixes of the DeepSeek-V4.1 HC transition on SM70 (ds41_hc_prompt.py): the results of
// mhc_fused's Triton kernels bit for bit, with the mixing matrix read once for kTokens rows.
//
// A block holds the new residual of kTokens rows x 256 columns in registers and streams the 24 matrix rows past it. A warp owns 64
// columns, its lane two neighbors. FP32, each operation rounded (compiled without contraction). The sum over 256 values x is that of
// Triton's tl.sum on 4 warps: x[2 l] + x[2 l + 1] in a lane, then lanes 16, 8, 4, 2 and 1 apart, then (W0 + W2) + (W1 + W3) over the
// warps. fold() makes such a step of two sums in one exchange: with an exchange for each, every lane would end up with every sum.
#include <cuda_fp16.h>

#include <cstdint>

#include "ds41_hc_prompt_launch.h"

namespace ds41_hc_prompt {
namespace {

constexpr int kWarps = kColumns / 64, kThreads = 32 * kWarps;
constexpr int kRowsALine = 32 / kTokens;              // matrix rows whose dots with the block's tokens fill a warp's lanes
constexpr int kDots = kFnRows * kTokens, kSquares = 2 * kTokens;
static_assert(kTokens == 4 || kTokens == 8 || kTokens == 16);

__device__ __forceinline__ float2 times(float a, float2 b) { return make_float2(__fmul_rn(a, b.x), __fmul_rn(a, b.y)); }
__device__ __forceinline__ float2 times(float2 a, float2 b) { return make_float2(__fmul_rn(a.x, b.x), __fmul_rn(a.y, b.y)); }
__device__ __forceinline__ float2 plus(float2 a, float2 b) { return make_float2(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y)); }
__device__ __forceinline__ float pair(float2 v) { return __fadd_rn(v.x, v.y); }

template <class A>
__device__ __forceinline__ float2 combine(const A (&a)[kStreams], const float2 (&b)[kStreams]) {
  return plus(plus(plus(times(a[0], b[0]), times(a[1], b[1])), times(a[2], b[2])), times(a[3], b[3]));
}

// a's bits where the mask has zeros, b's where it has ones: one logic instruction, as the FP32 units are the ones in demand.
__device__ __forceinline__ float choose(float a, float b, uint32_t mask) {
  float v;
  asm("lop3.b32 %0, %1, %2, %3, 0xd8;" : "=f"(v) : "f"(a), "f"(b), "r"(mask));
  return v;
}

// The steps of N sums over lanes `bit` apart, bit / 2 apart, ... in one value a lane. Sum i ends in the lanes that have the first
// of these bits if i is odd, the second if i / 2 is odd, and so on.
template <int N>
__device__ __forceinline__ float fold(const float* v, int bit) {
  if constexpr (N == 1) {
    return v[0];
  } else {
    const uint32_t has = 0u - (threadIdx.x / bit & 1u);
    float half[N / 2];
#pragma unroll
    for (int i = 0; i < N / 2; ++i) {
      const float a = v[2 * i], b = v[2 * i + 1];
      half[i] = __fadd_rn(choose(a, b, has), __shfl_xor_sync(0xffffffffu, choose(b, a, has), bit));
    }
    return fold<N / 2>(half, bit / 2);
  }
}

struct Matrix {     // the lane's columns of a matrix row, loaded one row ahead of their use
  const float2* at;
  float2 ahead[kStreams];

  __device__ __forceinline__ void load(int row) {
#pragma unroll
    for (int s = 0; s < kStreams; ++s) ahead[s] = at[(row * kStreams + s) * (kHidden / 2)];
  }
};

// The dots of matrix rows `row` .. row + N - 1 with the block's tokens, folded into one value a lane.
template <int N>
__device__ __forceinline__ float dots(Matrix& m, const float2 (&x)[kTokens][kStreams], int row) {
  if constexpr (N == 1) {
    float2 w[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) w[s] = m.ahead[s];
    m.load(row + 1 < kFnRows ? row + 1 : row);
    float v[kTokens];
#pragma unroll
    for (int t = 0; t < kTokens; ++t) v[t] = pair(combine(w, x[t]));
    return fold<kTokens>(v, 16);
  } else {
    const float half[2] = {dots<N / 2>(m, x, row), dots<N / 2>(m, x, row + N / 2)};
    return fold<2>(half, kRowsALine / N);
  }
}

template <class Y>
__global__ void __launch_bounds__(kThreads, kBlocksAnSm) parts(Args a) {
  __shared__ float sums[kWarps][kDots / 32 + 1][32];
  const int chunk = blockIdx.y, first = blockIdx.x * kTokens, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int column = chunk * kColumns + threadIdx.x * 2;
  // Tokens past the last row repeat it: the block reads all its rows before it writes one, and no other block has their columns.
  const auto row_of = [&](int t) { return static_cast<long long>(min(first + t, a.rows - 1)); };
  float2 x[kTokens][kStreams], y[kTokens];
#pragma unroll
  for (int t = 0; t < kTokens; ++t) {
#pragma unroll
    for (int s = 0; s < kStreams; ++s)
      x[t][s] = __ldcs(reinterpret_cast<const float2*>(a.residual + (row_of(t) * kStreams + s) * kHidden + column));
    const Y* const from = static_cast<const Y*>(a.y) + row_of(t) * kHidden + column;
    if constexpr (sizeof(Y) == sizeof(float)) {
      const float2 v = __ldcs(reinterpret_cast<const float2*>(from));
      y[t] = make_float2(__half2float(__float2half_rn(v.x)), __half2float(__float2half_rn(v.y)));
    } else {
      const uint32_t word = __ldcs(reinterpret_cast<const uint32_t*>(from));
      const __half2 v = *reinterpret_cast<const __half2*>(&word);
      y[t] = make_float2(__low2float(v), __high2float(v));
    }
  }
  Matrix m;
  if (a.fn) {
    m.at = reinterpret_cast<const float2*>(a.fn + column);
    m.load(0);
  }
  float squares[kSquares];
#pragma unroll
  for (int t = 0; t < kTokens; ++t) {
    const long long row = row_of(t);
    const float4* const comb = reinterpret_cast<const float4*>(a.comb) + row * kStreams;
    const float4 c0 = comb[0], c1 = comb[1], c2 = comb[2], c3 = comb[3];
    const float4 post = reinterpret_cast<const float4*>(a.post)[row], pre = reinterpret_cast<const float4*>(a.pre)[row];
    const float to[kStreams][kStreams] = {
        {c0.x, c1.x, c2.x, c3.x}, {c0.y, c1.y, c2.y, c3.y}, {c0.z, c1.z, c2.z, c3.z}, {c0.w, c1.w, c2.w, c3.w}};
    const float add[kStreams] = {post.x, post.y, post.z, post.w}, collapse[kStreams] = {pre.x, pre.y, pre.z, pre.w};
    float2 n[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) n[s] = plus(combine(to[s], x[t]), times(add[s], y[t]));
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
      x[t][s] = n[s];
      __stcs(reinterpret_cast<float2*>(a.residual + (row * kStreams + s) * kHidden + column), n[s]);
    }
    const float2 one = combine(collapse, n);
    *reinterpret_cast<float2*>(a.collapsed + row * kHidden + column) = one;
    squares[t] = pair(times(one, one));
    squares[kTokens + t] = pair(combine(n, n));
  }
  float square = fold<kSquares>(squares, 16);
#pragma unroll
  for (int bit = 16 / kSquares; bit; bit >>= 1) square = __fadd_rn(square, __shfl_xor_sync(0xffffffffu, square, bit));
  sums[warp][kDots / 32][lane] = square;
  if (a.fn)
#pragma unroll 1
    for (int line = 0; line < kDots / 32; ++line) sums[warp][line][lane] = dots<kRowsALine>(m, x, line * kRowsALine);
  __syncthreads();
#pragma unroll 1
  for (int i = (a.fn ? 0 : kDots) + threadIdx.x; i < kDots + (a.fn ? kSquares : kTokens); i += kThreads) {
    const int line = i / 32, at = __brev(i % 32) >> 27;       // where fold() leaves sum i: its first bit is 16
    const float sum = __fadd_rn(__fadd_rn(sums[0][line][at], sums[2][line][at]), __fadd_rn(sums[1][line][at], sums[3][line][at]));
    const long long row = row_of(i % kTokens) * kChunks + chunk;
    (i < kDots ? a.dots + row * kFnRows + i / kTokens : i < kDots + kTokens ? a.collapsed_squares + row : a.squares + row)[0] = sum;
  }
}

}  // namespace

cudaError_t launch(const Args& a, cudaStream_t stream) {
  const dim3 grid((a.rows + kTokens - 1) / kTokens, kChunks);
  if (a.y_fp32)
    parts<float><<<grid, kThreads, 0, stream>>>(a);
  else
    parts<__half><<<grid, kThreads, 0, stream>>>(a);
  return cudaGetLastError();
}

}  // namespace ds41_hc_prompt
