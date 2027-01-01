// SPDX-License-Identifier: Apache-2.0
// The arithmetic of the decode index scores (ds41_index_scores.cu, whose header has the contract): a row's staged queries and
// the scores of 32-key tiles, one warp each step. Shared with ds41_indexer.cu.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "ds41_index_scores_launch.h"

namespace ds41_index_scores {

constexpr int kGroups = 4, kHeadTiles = kHeads / 8;
constexpr uint32_t kMinusInf = 0xfc00u;

// m8n8k4 of FP16 operands into FP32: four independent 8 x 8 x 4 products per warp (PTX ISA 9.7.16.5.1).
__device__ __forceinline__ void mma(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9}, {%10, %11}, {%0, %1, %2, %3, %4, %5, %6, %7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// Eight E2M1 codes (sign, 3-bit magnitude index) to FP16 pairs (0, 4), (1, 5), (2, 6), (3, 7): the magnitude's high
// byte by table (0, .5, 1, 1.5, 2, 3, 4, 6; every low byte is zero), the sign bit by shift. No value is subnormal.
__device__ __forceinline__ void unpack8(uint32_t x, uint32_t (&b)[4]) {
  constexpr uint32_t lo = 0x3E3C3800u, hi = 0x46444240u;
  const uint32_t y = __byte_perm(x, 0u, 0x3120);
  const uint32_t odd = y & 0x70707070u, even = (y << 4) & 0x70707070u;
  b[0] = __byte_perm(lo, hi, even) | ((x << 12) & 0x80008000u);
  b[1] = __byte_perm(lo, hi, odd) | ((x << 8) & 0x80008000u);
  b[2] = __byte_perm(lo, hi, even >> 16) | ((x << 4) & 0x80008000u);
  b[3] = __byte_perm(lo, hi, odd >> 16) | (x & 0x80008000u);
}

__device__ __forceinline__ float low(uint32_t pair) { return __half2float(__ushort_as_half(uint16_t(pair))); }
__device__ __forceinline__ float high(uint32_t pair) { return __half2float(__ushort_as_half(uint16_t(pair >> 16))); }

// FP16(FP16(max(x, 0)) * w) of two keys' values for one head, packed.
__device__ __forceinline__ uint32_t weighted(float x0, float x1, uint32_t w2) {
  const half2 x = __floats2half2_rn(fmaxf(x0, 0.f), fmaxf(x1, 0.f));
  const half2 y = __hmul2(x, *reinterpret_cast<const half2*>(&w2));
  return *reinterpret_cast<const uint32_t*>(&y);
}

__device__ __forceinline__ bool has_subnormal(uint32_t pair) {
  const auto subnormal = [](uint32_t h) { return (h & 0x7c00u) == 0u && (h & 0x3ffu) != 0u; };
  return subnormal(pair & 0xffffu) || subnormal(pair >> 16);
}

struct Queries {
  uint32_t q[kGroups][kHeadTiles][4][8][4];   // [group][head tile][8-value word][head][k pairs of two m8n8k4 steps]
  float lift[kGroups][kHeads];                // set only when some group is staged times 2^14
  uint32_t w[kHeads];                         // the head's FP16 weight twice
};

// Eight values of head h from word * 8 on, l and r four each; returns whether any is subnormal.
__device__ __forceinline__ bool stage_word(Queries& s, int h, int word, uint2 l, uint2 r) {
  const uint4 p = make_uint4(__byte_perm(l.x, r.x, 0x5410), __byte_perm(l.x, r.x, 0x7632),
                             __byte_perm(l.y, r.y, 0x5410), __byte_perm(l.y, r.y, 0x7632));
  *reinterpret_cast<uint4*>(s.q[word / 4][h / 8][word % 4][h % 8]) = p;
  return has_subnormal(p.x) || has_subnormal(p.y) || has_subnormal(p.z) || has_subnormal(p.w);
}

// After every word is staged, by all threads: whether any group holds subnormals (then ``lift`` is set).
template <int Threads>
__device__ __forceinline__ bool lift_groups(Queries& s, int subnormal) {
  if (!__syncthreads_or(subnormal)) return false;
  static_assert(kGroups * kHeads <= Threads, "one thread per query group");
  if (kGroups * kHeads == Threads || threadIdx.x < kGroups * kHeads) {
    const int g = threadIdx.x / kHeads, h = threadIdx.x % kHeads;
    bool scaled = false;
    for (int i = 0; i < 16; ++i) scaled |= has_subnormal(s.q[g][h / 8][i / 4][h % 8][i % 4]);
    s.lift[g][h] = scaled ? 0x1p-14f : 1.f;
    for (int i = 0; scaled && i < 16; ++i) {
      uint32_t& pair = s.q[g][h / 8][i / 4][h % 8][i % 4];
      const half2 lifted = __floats2half2_rn(__fmul_rn(low(pair), 0x1p14f), __fmul_rn(high(pair), 0x1p14f));
      pair = *reinterpret_cast<const uint32_t*>(&lifted);
    }
  }
  __syncthreads();
  return true;
}

// Fragment coordinates of a lane: A row (head in tile), B column (key in tile), C elements e = 0..7: head
// crow + (e & 2), key 8 * (lane / 4 % 4) + (lane & 2) + (e & 4) + (e & 1).
struct Lane {
  int lane, side, odd, arow, bkey, crow;
  int final_key, final_lane;                  // the key this lane holds after the head sum, and the lane whose bkey that is
};
__device__ __forceinline__ Lane fragment() {
  const int lane = threadIdx.x & 31, side = lane >> 4, odd = lane & 1, arow = (lane & 3) + 4 * side;
  return {lane, side, odd, arow, ((lane & 12) << 1) + arow, odd + 4 * side,
          ((lane & 12) << 1) + (lane & 2) + 4 * odd + side, (lane & 14) + side + 16 * odd};
}

// The scores of K 32-key tiles, one warp: word(k, g, i) is word 4 g + i of this lane's key (bkey of tile k; zeros: no key),
// called once each in order of g; exponents[k] is the key's last word (no key: 0x7f7f7f7f); store(k, score) gets key final_key
// of tile k.
template <int K, class Word, class Store>
__device__ __forceinline__ void score_tiles(const Queries& s, bool lifted, const Lane& at, const uint32_t (&exponents)[K],
                                            Word word, Store store) {
  // The exponents of the C elements' keys: element pair (p, i) is key (e & 4 = 4 p) + (e & 1 = i).
  uint32_t scales[K][2][2];
#pragma unroll
  for (int k = 0; k < K; ++k)
#pragma unroll
    for (int e = 0; e < 4; ++e)
      scales[k][e >> 1][e & 1] = __shfl_sync(0xffffffffu, exponents[k], (at.lane & 14) + (e & 1) + ((e >> 1) << 4));

  float acc[K][kHeadTiles][8];
#pragma unroll
  for (int k = 0; k < K; ++k)
#pragma unroll
    for (int ht = 0; ht < kHeadTiles; ++ht)
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[k][ht][e] = 0.f;
  uint32_t next[K][4];
  const auto fetch = [&](int g) {
#pragma unroll
    for (int k = 0; k < K; ++k)
#pragma unroll
      for (int i = 0; i < 4; ++i) next[k][i] = word(k, g, i);
  };
  fetch(0);
#pragma unroll 1
  for (int g = 0; g < kGroups; ++g) {
    uint32_t b[K][4][4];
#pragma unroll
    for (int k = 0; k < K; ++k)
#pragma unroll
      for (int i = 0; i < 4; ++i) unpack8(next[k][i], b[k][i]);
    if (g + 1 < kGroups) fetch(g + 1);      // in flight during this group's products
    float scale[K][2][2];
#pragma unroll
    for (int e = 0; e < 4 * K; ++e) {
      uint32_t& bytes = scales[e >> 2][(e >> 1) & 1][e & 1];
      scale[e >> 2][(e >> 1) & 1][e & 1] = __uint_as_float((bytes << 23) & 0x7f800000u);
      bytes >>= 8;
    }
#pragma unroll
    for (int ht = 0; ht < kHeadTiles; ++ht) {
      float c[K][8];
#pragma unroll
      for (int e = 0; e < 8 * K; ++e) c[e >> 3][e & 7] = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint4 v = *reinterpret_cast<const uint4*>(s.q[g][ht][i][at.arow]);
#pragma unroll
        for (int k = 0; k < K; ++k) mma(c[k], v.x, v.y, b[k][i][0], b[k][i][1]);
#pragma unroll
        for (int k = 0; k < K; ++k) mma(c[k], v.z, v.w, b[k][i][2], b[k][i][3]);
      }
      if (lifted) {
        const float l0 = s.lift[g][8 * ht + at.crow], l1 = s.lift[g][8 * ht + at.crow + 2];
#pragma unroll
        for (int e = 0; e < 8 * K; ++e) c[e >> 3][e & 7] = __fmul_rn(c[e >> 3][e & 7], e & 2 ? l1 : l0);
      }
#pragma unroll
      for (int k = 0; k < K; ++k)
#pragma unroll
        for (int e = 0; e < 8; ++e)
          acc[k][ht][e] = __fmaf_rn(c[k][e], scale[k][e >> 2][e & 1], acc[k][ht][e]);
    }
  }

#pragma unroll
  for (int k = 0; k < K; ++k) {
    // Lanes with lane ^ 1 hold heads 2 i and 2 i + 1: each keeps the two keys p = ``odd`` and gets the partner's.
    uint32_t first[kHeadTiles][2], second[kHeadTiles][2];      // [head tile][i % 2]: heads 2 i, 2 i + 1
#pragma unroll
    for (int ht = 0; ht < kHeadTiles; ++ht) {
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const float* v = acc[k][ht];
        const uint32_t w2 = s.w[8 * ht + at.crow + 2 * c];
        const uint32_t y0 = weighted(v[2 * c], v[2 * c + 1], w2);
        const uint32_t y1 = weighted(v[2 * c + 4], v[2 * c + 5], w2);
        const uint32_t mine = at.odd ? y1 : y0;
        const uint32_t theirs = __shfl_xor_sync(0xffffffffu, at.odd ? y0 : y1, 1);
        first[ht][c] = at.odd ? theirs : mine;
        second[ht][c] = at.odd ? mine : theirs;
      }
    }
    float half_sum[2];
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      // S[c + 2 side] + S[c + 2 side + 4] for both keys, then the lane ^ 16 partner's S for the one this lane keeps
      float pair[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const auto part = [&](uint32_t x) { return i ? high(x) : low(x); };
        float sum[2];
#pragma unroll
        for (int hh = 0; hh < 2; ++hh)
          sum[hh] = __fadd_rn(__fadd_rn(__fadd_rn(part(first[hh][c]), part(second[hh][c])), part(first[hh + 2][c])),
                              part(second[hh + 2][c]));
        pair[i] = __fadd_rn(sum[0], sum[1]);
      }
      half_sum[c] = __fadd_rn(at.side ? pair[1] : pair[0],
                              __shfl_xor_sync(0xffffffffu, at.side ? pair[0] : pair[1], 16));
    }
    store(k, __float2half_rn(__fadd_rn(half_sum[0], half_sum[1])));
  }
}

}  // namespace ds41_index_scores
