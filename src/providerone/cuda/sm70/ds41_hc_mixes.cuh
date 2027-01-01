// SPDX-License-Identifier: Apache-2.0
// What DeepSeek-V4.1's HC transitions (ds41_hc.cu, ds41_hc_quarter*.cu) share: a token's mixes from its 24 logits, sigmoids and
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

// u[k] of lane r, in each four lanes: with lane r ^ k. A 4 x 4 matrix whose lane r holds row r as u[k] = value [r][r ^ k] then has
// column r there, u[k] = value [r ^ k][r]; once more, and its rows are back.
__device__ __forceinline__ void turn(float (&u)[4]) {
#pragma unroll
  for (int k = 1; k < 4; ++k) u[k] = __shfl_xor_sync(0xffffffffu, u[k], k);
}

// (0 + 2) + (1 + 3), by index of the row or column that `u` holds: u's own pairs are these for every r.
__device__ __forceinline__ float total(const float (&u)[4]) { return __fadd_rn(__fadd_rn(u[0], u[2]), __fadd_rn(u[1], u[3])); }

constexpr int kPasses = 13;       // of a round of solve's loop, whose end takes as long as half a pass: 39 of 20 iterations are three

// The mixes of tokens first .. first + 7 (of `tokens`) by one warp: lanes 4 g + r solve row r of token first + g. All lanes take every
// step, so the warp stays together. store(t, r, pre, post, comb): comb[k] goes from source r ^ k to output r.
template <class Store>
__device__ __forceinline__ void solve(int first, int tokens, float hc_eps, int iters, const Logits& x, Store store) {
  const int lane = threadIdx.x & 31, r = lane & 3, t = first + (lane >> 2);
  const float p = x.p, q = x.q;
  const float4 m = x.m;
  const float top = fmaxf(fmaxf(m.x, m.y), fmaxf(m.z, m.w));
  const float two[4] = {r & 1 ? m.y : m.x, r & 1 ? m.x : m.y, r & 1 ? m.w : m.z, r & 1 ? m.z : m.w};
  float u[4] = {r & 2 ? two[2] : two[0], r & 2 ? two[3] : two[1], r & 2 ? two[0] : two[2], r & 2 ? two[1] : two[3]};    // m[r ^ k]
#pragma unroll
  for (int k = 0; k < 4; ++k) u[k] = exp_of(__fsub_rn(u[k], top));
  // The first pass normalizes the exponentials' rows and then adds eps; the later ones, columns and rows by turns, add it to the sum.
  const float first_row = rcp(total(u));
#pragma unroll
  for (int k = 0; k < 4; ++k) u[k] = __fmaf_rn(u[k], first_row, hc_eps);
  const auto pass = [&] {
    turn(u);
    const float by = rcp(__fadd_rn(total(u), hc_eps));
#pragma unroll
    for (int k = 0; k < 4; ++k) u[k] = __fmul_rn(u[k], by);
  };
  int left = 2 * iters - 1;
#pragma unroll 1
  for (; left >= kPasses; left -= kPasses)
#pragma unroll
    for (int i = 0; i < kPasses; ++i) pass();
#pragma unroll 1
  for (; left > 0; --left) pass();
  if (t < tokens) store(t, r, __fadd_rn(sigmoid(p), hc_eps), __fmul_rn(2.f, sigmoid(q)), u);
}

// What solve hands to its `store`, as a token's mixes.
__device__ __forceinline__ void store_mixes(Mixes& to, int r, float pre, float post, const float (&comb)[4]) {
  reinterpret_cast<float*>(&to.pre)[r] = pre;
  reinterpret_cast<float*>(&to.post)[r] = post;
#pragma unroll
  for (int k = 0; k < 4; ++k) reinterpret_cast<float*>(&to.comb[r ^ k])[r] = comb[k];
}

}  // namespace
}  // namespace ds41_hc
