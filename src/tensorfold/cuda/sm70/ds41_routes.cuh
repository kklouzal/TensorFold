// SPDX-License-Identifier: Apache-2.0
// A decode row's routes from its gate logits g, by one CTA (SM70):
//
//   score = sqrt(softplus(g)), key = score + bias; the `picks` largest keys (equal keys: the lowest expert id);
//   weight = score / (sum of the picked scores + 1e-20) * scale; the picked ids through this group's map.
#pragma once
#include <cuda_runtime.h>

#include "ds41_routes.h"

namespace ds41_routes {

__device__ __forceinline__ float exp_of(float x) {
  float y;
  asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(__fmul_rn(x, 1.4426950408889634f)));
  return y;
}

// The order-preserving integer of a key (-0 as +0): NaN keys keep a place in the order, so every token gets `picks`
// distinct experts whatever its logits.
__device__ __forceinline__ int order(float key) {
  const int b = __float_as_int(__fadd_rn(key, 0.f));
  return b < 0 ? b ^ 0x7fffffff : b;
}

constexpr int kTaken = INT32_MIN;

// Token t by the CTA's THREADS threads (all call it); logit(e) is g of expert e. score, keys: [384] of its shared memory.
template <int THREADS, class Logit>
__device__ __forceinline__ void route(const Routes& a, int t, float* score, int* keys, Logit logit) {
  constexpr uint32_t kAll = 0xffffffffu;
  const int tid = threadIdx.x, lane = tid & 31;
#pragma unroll
  for (int e = tid; e < kExperts; e += THREADS) {
    const float bias = a.bias[e], g = logit(e);
    const float s = sqrtf(g > 20.f ? g : log1pf(exp_of(g)));
    score[e] = s;
    keys[e] = order(__fadd_rn(s, bias));
  }
  __syncthreads();
  if (tid >= 32) return;
  int key[kExperts / 32], picked[kMaxPicks];
#pragma unroll
  for (int j = 0; j < kExperts / 32; ++j) key[j] = keys[32 * j + lane];
#pragma unroll
  for (int p = 0; p < kMaxPicks; ++p) {
    if (p >= a.picks) break;
    int best = key[0], at = 0;
#pragma unroll
    for (int j = 1; j < kExperts / 32; ++j)
      if (key[j] > best) best = key[j], at = j;
    int top = best;
#pragma unroll
    for (int step = 16; step; step >>= 1) top = max(top, __shfl_xor_sync(kAll, top, step));
    int id = kExperts;
    for (uint32_t tied = __ballot_sync(kAll, best == top); tied; tied &= tied - 1)
      id = min(id, __shfl_sync(kAll, 32 * at + lane, __ffs(tied) - 1));
    picked[p] = id;
#pragma unroll
    for (int j = 0; j < kExperts / 32; ++j)
      if (32 * j + lane == id) key[j] = kTaken;
  }
  float total = 0.f;
#pragma unroll
  for (int p = 0; p < kMaxPicks; ++p)
    if (p < a.picks) total = __fadd_rn(total, score[picked[p]]);
  if (lane >= a.picks) return;
  int id = 0;
#pragma unroll
  for (int p = 0; p < kMaxPicks; ++p)
    if (p == lane) id = picked[p];
  const int local = a.expert_to_local ? a.expert_to_local[id] : id - a.first;
  const bool mine = a.expert_to_local ? local >= 0 : local >= 0 && local < a.count;
  const int64_t at = int64_t(t) * a.picks + lane;
  a.local[at] = mine ? local : 0;
  a.weights[at] = mine ? __fmul_rn(score[id] / __fadd_rn(total, 1e-20f), a.scale) : 0.f;
  if (!a.counts) return;
  const int64_t phase = *a.sample;
  if (phase != 1 && phase != 2) return;
  if (a.slots) {
    const int request = a.requests ? a.requests[t] : t, slot = request >= 0 ? a.slots[request] : -1;
    if (slot < 0 || slot >= a.scratch_slot) return;
  }
  atomicAdd(reinterpret_cast<unsigned long long*>(a.counts + (phase - 1) * a.count_stride + id), 1ull);
}

// mma.m8n8k4: four 8 x 8 x 4 products per warp, one per group of lanes (lane >> 2 & 3). Lane l gives row own(l) of both
// factors (a token's four columns, an expert's) and gets eight sums, d[e]: token (e & 2) | (l & 16 ? 4 : 0) | (l & 1),
// expert (e & 5) | (l & 2) of the eight.
__device__ __forceinline__ int own(int lane) { return (lane & 3) + ((lane & 16) ? 4 : 0); }
__device__ __forceinline__ void mma(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9}, {%10, %11}, {%0, %1, %2, %3, %4, %5, %6, %7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// The sums of the four groups' products `sum`, two a lane: of token() and of experts expert() and expert() + 1 of the eight.
struct Corner {
  int token, expert;
  float2 sum;
};
__device__ __forceinline__ Corner add_groups(const float (&sum)[8]) {
  constexpr uint32_t kAll = 0xffffffffu;
  const int lane = threadIdx.x & 31;
  // Bit 2 of the lane keeps sums 4 .. 7 or 0 .. 3, bit 3 of those the pair 2 or 0.
  const bool upper = lane & 4, right = lane & 8;
  float half[4], two[2];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    half[i] = __fadd_rn(upper ? sum[i + 4] : sum[i], __shfl_xor_sync(kAll, upper ? sum[i] : sum[i + 4], 4));
#pragma unroll
  for (int i = 0; i < 2; ++i)
    two[i] = __fadd_rn(right ? half[i + 2] : half[i], __shfl_xor_sync(kAll, right ? half[i] : half[i + 2], 8));
  return {(right ? 2 : 0) + ((lane & 16) ? 4 : 0) + (lane & 1), (upper ? 4 : 0) + (lane & 2), make_float2(two[0], two[1])};
}

// Two BF16 weights times 2^shift, which FP16 has exactly, in one word.
__device__ __forceinline__ uint32_t lifted(uint32_t pair, float lift) {
  const __half2 h = __floats2half2_rn(__fmul_rn(__uint_as_float(pair << 16), lift),
                                      __fmul_rn(__uint_as_float(pair & 0xffff0000u), lift));
  return *reinterpret_cast<const uint32_t*>(&h);
}

}  // namespace ds41_routes
