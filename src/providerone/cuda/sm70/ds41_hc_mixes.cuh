// SPDX-License-Identifier: Apache-2.0
// What DeepSeek-V4.1's HC transitions (ds41_hc.cu, ds41_hc_quarter.cu) share: a token's mixes from its 24 logits, sigmoids and
// Sinkhorn normalizations, and the fixed trees of their sums. Compiled with --fmad=false.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

namespace ds41_hc {
namespace {

// Without .ftz the assembler guards each of these against subnormal numbers with six instructions, a third of solve's loop.
// The reciprocals' operands are at least eps or 1, and an exponential that small vanishes in the sum it is added to.
__device__ __forceinline__ float rcp(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float exp_of(float x) { return ex2(__fmul_rn(x, 1.4426950408889634f)); }

__device__ __forceinline__ float sigmoid(float x) { return rcp(__fadd_rn(1.f, exp_of(-x))); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int step = 16; step; step >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, step));
  return v;
}

__device__ __forceinline__ float leaf_tree(const float* leaf) {
  float s[16];
#pragma unroll
  for (int l = 0; l < 16; ++l) s[l] = __fadd_rn(leaf[l], leaf[l + 16]);
#pragma unroll
  for (int n = 8; n; n >>= 1)
#pragma unroll
    for (int l = 0; l < n; ++l) s[l] = __fadd_rn(s[l], s[l + n]);
  return s[0];
}

__device__ __forceinline__ float at(const float4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

__device__ __forceinline__ float2 madd(float2 sum, float2 x, float k) {
  return make_float2(__fmaf_rn(x.x, k, sum.x), __fmaf_rn(x.y, k, sum.y));
}

__device__ __forceinline__ float2 times(float2 x, float k) { return make_float2(__fmul_rn(x.x, k), __fmul_rn(x.y, k)); }

struct Mixes {      // of a token: [4], [4], [4][4] source, output
  float4 pre, post, comb[4];
};

struct Logits {     // a lane's: row r of a token
  float p, q;
  float4 m;
};

// The mixes of tokens first .. first + 7 (of `tokens`) by one warp: lanes 4 g + r solve row r of token first + g. All lanes take every
// step, so the warp stays together.
template <class Store>
__device__ __forceinline__ void solve(int first, int tokens, float hc_eps, int iters, const Logits& x, Store store) {
  const int lane = threadIdx.x & 31, r = lane & 3, t = first + (lane >> 2);
  const float p = x.p, q = x.q;
  const float4 m = x.m;
  float v[4];
  const float top = fmaxf(fmaxf(m.x, m.y), fmaxf(m.z, m.w));
#pragma unroll
  for (int c = 0; c < 4; ++c) v[c] = exp_of(__fsub_rn(at(m, c), top));
  const auto total = [&] { return __fadd_rn(__fadd_rn(v[0], v[2]), __fadd_rn(v[1], v[3])); };
  const auto columns = [&] {  // three shuffles side by side: two after one another take longer
    float s[4][3];
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
      for (int k = 0; k < 3; ++k) s[c][k] = __shfl_xor_sync(0xffffffffu, v[c], k + 1);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const float column = __fadd_rn(__fadd_rn(v[c], s[c][1]), __fadd_rn(s[c][0], s[c][2]));
      v[c] = __fmul_rn(v[c], rcp(__fadd_rn(column, hc_eps)));
    }
  };
  // The first pass normalizes the exponentials and then adds eps; the later ones add it to the row sum.
  const float first_row = rcp(total());
#pragma unroll
  for (int c = 0; c < 4; ++c) v[c] = __fmaf_rn(v[c], first_row, hc_eps);
  columns();
#pragma unroll 1
  for (int it = 1; it < iters; ++it) {
    const float row = rcp(__fadd_rn(total(), hc_eps));
#pragma unroll
    for (int c = 0; c < 4; ++c) v[c] = __fmul_rn(v[c], row);
    columns();
  }
  if (t < tokens)
    store(t, r, __fadd_rn(sigmoid(p), hc_eps), __fmul_rn(2.f, sigmoid(q)), make_float4(v[0], v[1], v[2], v[3]));
}

}  // namespace
}  // namespace ds41_hc
