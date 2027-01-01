// SPDX-License-Identifier: Apache-2.0
// What the router's two launches have in common (ds41_route.cu, whose comment describes both halves of the work, and
// ds41_route_quarter.cu): eight tokens' products with eight experts over a part of the columns, the pick of a token's experts from
// its logits, and where its routes are counted.
#pragma once
#include "ds41_meeting.cuh"
#include "ds41_route_launch.h"

namespace ds41_route {
namespace {

constexpr int kLane = 64, kChunk = 32, kTile = 8;  // columns of a lane; of an accumulator; tokens per pass
constexpr int kWarps = kThreads / 32, kWarpExperts = 8;
static_assert(kPartColumns == 4 * kLane && kHidden == kParts * kPartColumns && kParts % 4 == 0, "a warp has a part of the columns");
constexpr uint32_t kAll = 0xffffffffu;

__device__ __forceinline__ uint32_t word(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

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

// An expert's logit (times 2^shift) from its sums over the kParts parts of the columns, in a fixed tree. Four linked GPUs with five parts
// each add theirs up in it, too.
__device__ __forceinline__ float sum_parts(const float (&part)[kParts]) {
  float half[kParts / 2], sum[kParts / 4];
#pragma unroll
  for (int b = 0; b < kParts / 2; ++b) half[b] = __fadd_rn(part[b], part[b + kParts / 2]);
#pragma unroll
  for (int b = 0; b < kParts / 4; ++b) sum[b] = __fadd_rn(half[b], half[b + kParts / 4]);
  float g = sum[0];
#pragma unroll
  for (int b = 1; b < kParts / 4; ++b) g = __fadd_rn(g, sum[b]);
  return g;
}

// Routes the CTA's first `tokens` of kTogether tokens: t, t + step, ..., whose logits logit(q) gives a thread for its expert. A thread
// counts the experts that come before its own: among the 32 of its warp, then, if it is one of their first `picks`, among the 12 warps'
// first ones. The experts with fewer than `picks` before them are the picks, in the order of these counts. tally: where warp q counts
// token q's routes, or null.
template <class Logit>
__device__ __forceinline__ void pick(const Args& a, int t, int step, int tokens, float bias, int64_t* tally, Logit logit) {
  __shared__ float score[kTogether][kExperts];
  constexpr int kFirst = kWarps * kMaxPicks;  // of a token: the warps' first ones, `picks` a warp
  static_assert(kThreads == kExperts && kTogether * kFirst <= kThreads && kTogether == 4, "a thread an expert or a candidate");
  __shared__ int first[kTogether][kFirst], keys[kTogether][kFirst];
  __shared__ int picked[kTogether][kMaxPicks];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
#pragma unroll
  for (int q = 0; q < kTogether; ++q) {
    if (q >= tokens) break;
    const float g = __fmul_rn(logit(q), a.drop);
    const float s = sqrtf(g > 20.f ? g : log1pf(exp_of(g)));
    score[q][tid] = s;
    const int key = order(__fadd_rn(s, bias));
    int least[5], rank = 0;  // what comes before it in the warp: larger keys, and equal ones of lower lanes. No key is INT_MIN.
#pragma unroll
    for (int bit = 0; bit < 5; ++bit) least[bit] = key - (lane >> bit & 1);
#pragma unroll
    for (int k = 1; k < 32; ++k) rank += __shfl_xor_sync(kAll, key, k) > least[k < 2 ? 0 : k < 4 ? 1 : k < 8 ? 2 : k < 16 ? 3 : 4];
    if (rank < a.picks) first[q][warp * a.picks + rank] = tid, keys[q][warp * a.picks + rank] = key;
  }
  __syncthreads();
  const int all = kWarps * a.picks, half = tokens == 1 ? 2 : tokens == 2 ? 1 : 0, share = 1 << half;  // threads a candidate
  const int q = (tid >> half) / kFirst, at = (tid >> half) % kFirst;
  const bool any = q < tokens && at < all;
  int rank = 0;
  if (any) {
    const int key = keys[q][at];
#pragma unroll 6
    for (int k = tid & (share - 1); k < all; k += share) rank += keys[q][k] > key - (k < at ? 1 : 0);
  }
#pragma unroll
  for (int k = 1; k < 4; k *= 2)
    if (k < share) rank += __shfl_xor_sync(kAll, rank, k);
  if (any && rank < a.picks) picked[q][rank] = first[q][at];
  __syncthreads();
  if (warp >= tokens || lane >= a.picks) return;
  float total = 0.f;
#pragma unroll
  for (int p = 0; p < kMaxPicks; ++p)
    if (p < a.picks) total = __fadd_rn(total, score[warp][picked[warp][p]]);
  const int id = picked[warp][lane], local = a.expert_to_local ? a.expert_to_local[id] : id - a.first;
  const bool mine = a.expert_to_local ? local >= 0 : local >= 0 && local < a.count;
  const int64_t to = int64_t(t + warp * step) * a.picks + lane;
  a.local[to] = mine ? local : 0;
  a.weights[to] = mine ? __fmul_rn(score[warp][id] / __fadd_rn(total, 1e-20f), a.scale) : 0.f;
  if (tally) atomicAdd(reinterpret_cast<unsigned long long*>(tally + id), 1ull);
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

struct Row {  // a lane's columns of a token: 8 of every 32 from ``col`` on, so that each load of a warp takes whole sectors
  uint4 v[kLane / 8];
};
__device__ __forceinline__ Row load_row(const Args& a, int token, int col) {
  Row x;
#pragma unroll
  for (int i = 0; i < kLane / 8; ++i)
    x.v[i] = token < a.tokens ? *reinterpret_cast<const uint4*>(a.x + int64_t(token) * kHidden + col + 32 * i)
                              : make_uint4(0, 0, 0, 0);
  return x;
}

// Half of a lane's weights of an expert, BF16, and the FP16 pairs that they are times 2^shift, exactly.
struct HalfGate {
  uint4 v[kLane / 16];
};
__device__ __forceinline__ HalfGate load_gate(const Args& a, int expert, int col, int half) {
  const uint4* const from = reinterpret_cast<const uint4*>(a.gate + int64_t(expert) * kHidden + col) + half * (4 * (kLane / 16));
  HalfGate g;
#pragma unroll
  for (int i = 0; i < kLane / 16; ++i) g.v[i] = __ldcs(from + 4 * i);
  return g;
}
__device__ __forceinline__ void lift_gate(const Args& a, const HalfGate& g, int half, uint32_t (&w)[kLane / 2]) {
#pragma unroll
  for (int i = 0; i < kLane / 4; ++i) {
    const uint32_t pair = word(g.v[i / 4], i % 4);
    const __half2 h = __floats2half2_rn(__fmul_rn(__uint_as_float(pair << 16), a.lift),
                                        __fmul_rn(__uint_as_float(pair & 0xffff0000u), a.lift));
    w[half * (kLane / 4) + i] = *reinterpret_cast<const uint32_t*>(&h);
  }
}

// A lane's sums of the warp's products over its kPartColumns columns: token `row` of the tile, experts `expert` and the next.
struct Sums {
  float2 two;
  int row, expert;
};
__device__ __forceinline__ Sums multiply(const Row& x, const uint32_t (&w)[kLane / 2]) {
  const int lane = threadIdx.x & 31;
  float sum[kTile];
#pragma unroll
  for (int chunk = 0; chunk < kLane / kChunk; ++chunk) {
    float d[8] = {};
#pragma unroll
    for (int i = chunk * (kChunk / 2); i < (chunk + 1) * (kChunk / 2); i += 2)
      mma(d, word(x.v[i / 4], i % 4), word(x.v[i / 4], i % 4 + 1), w[i], w[i + 1]);
#pragma unroll
    for (int e = 0; e < 8; ++e) sum[e] = chunk ? __fadd_rn(sum[e], d[e]) : d[e];
  }
  // Over the four groups of lanes: bit 2 of the lane keeps sums 4 .. 7 or 0 .. 3, bit 3 of those the pair 2 or 0.
  const bool upper = lane & 4, right = lane & 8;
  float half[4], two[2];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    half[i] = __fadd_rn(upper ? sum[i + 4] : sum[i], __shfl_xor_sync(kAll, upper ? sum[i] : sum[i + 4], 4));
#pragma unroll
  for (int i = 0; i < 2; ++i)
    two[i] = __fadd_rn(right ? half[i + 2] : half[i], __shfl_xor_sync(kAll, right ? half[i] : half[i + 2], 8));
  return {make_float2(two[0], two[1]), (right ? 2 : 0) + ((lane & 16) ? 4 : 0) + (lane & 1), (upper ? 4 : 0) + (lane & 2)};
}

// Where a warp counts its token's routes, by a chain of loads: the first two when it is made, the last by find(), and then tally().
struct Counting {
  bool on;
  int64_t phase = 0;
  int slot = 0;

  __device__ __forceinline__ Counting(const Args& a, int token, bool routes) : on(a.counts && routes && token < a.tokens) {
    if (!on) return;
    phase = *a.sample;
    if (a.slots) slot = a.requests ? a.requests[token] : token;
  }
  __device__ __forceinline__ void find(const Args& a) {
    if (on && a.slots) slot = slot >= 0 ? a.slots[slot] : -1;
  }
  __device__ __forceinline__ int64_t* tally(const Args& a) const {
    const bool known = on && (phase == 1 || phase == 2) && (!a.slots || (slot >= 0 && slot < a.scratch_slot));
    return known ? a.counts + (phase - 1) * a.count_stride : nullptr;
  }
};

}  // namespace
}  // namespace ds41_route
