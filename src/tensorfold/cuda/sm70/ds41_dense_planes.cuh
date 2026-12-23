// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// The dmv13 planes of ds41_dense.cu in registers, and dense_spread's pass over one CTA's tiles and K-groups: shared with
// ds41_query.cu, which goes on from the products inside its launch. Provenance: ds41_dense.cu.
#pragma once
#include <cuda_fp16.h>
#include <cstdint>
#include "ds41_dense_launch.h"

namespace dmvns {
#include "onecat_dmv13_core.cuh"
}

namespace ds41_dense {
using namespace dmvns;

constexpr int E8 = kE8;
// The registers of a loaded K-group: E8 planes have Q8_0's layout.
template <int FMT>
using Loaded = Ld<FMT == E8 ? Q8 : FMT>;

// dmv13's load<FMT> with the compact Q8_0 scale plane: the 4 step scales of (tile, group, lane) are one
// 8-byte word pair, kept as loaded in L.sc.x (steps 0, 1) and L.sc.y (steps 2, 3) for decode_planes (no
// arithmetic on the loaded words here: the next group's loads stay in flight across the current group's MMAs).
// Codes load as in load<Q8> (DMV_FULLK: the padded steps of the last group are zero planes).
template <int FMT>
__device__ __forceinline__ void load_planes(Loaded<FMT>& L, const Seg& s, int t, int g, int S, int G,
                                            int lane) {
  if constexpr (FMT == Q8 || FMT == E8) {
    const size_t tg = static_cast<size_t>(t) * G + g;
    const uint2 sc = __ldcs(reinterpret_cast<const uint2*>(s.scale) + tg * 32 + lane);
    L.sc = make_uint4(sc.x, sc.y, 0u, 0u);
#pragma unroll
    for (int st = 0; st < 4; ++st)
#pragma unroll
      for (int j = 0; j < 2; ++j) L.c[st][j] = __ldcs(s.codes + ((tg * 4 + st) * 2 + j) * 32 + lane);
  } else {
    load<FMT>(L, s, t, g, S, G, lane);
  }
}

// decode<FMT> for load_planes' registers: Q8_0 is decode<Q8>'s arithmetic with step st's FP16 scale from the
// low (even st) or high (odd st) half of its pair word, broadcast to both halves as lo2 / hi2 do.
// E8 (the DSpark drafter's FP8 weights): a code byte s eeee mmm moves into the FP16 fields, which reads it as 2^-8
// times its E4M3 value (subnormals too); the plane's scale, a power of two, holds the 2^8, so every weight is exact.
template <int FMT>
__device__ __forceinline__ void decode_planes(const Loaded<FMT>& L, int st, uint32_t (&hw)[16],
                                              const half2* lut) {
  if constexpr (FMT == Q8) {
    const uint32_t pair = st < 2 ? L.sc.x : L.sc.y;
    const half2 s2 = (st & 1) ? hi2(pair) : lo2(pair);
    const half2 bias = h2(0x64806480u);  // 1152
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const uint32_t v = word(L.c[st][c >> 2], c & 3) ^ 0x80808080u;
      uint32_t a, b;
      asm("prmt.b32 %0, %1, %2, 0x4140;" : "=r"(a) : "r"(v), "r"(0x64646464u));
      asm("prmt.b32 %0, %1, %2, 0x4342;" : "=r"(b) : "r"(v), "r"(0x64646464u));
      hw[2 * c] = u32(__hmul2(__hsub2(h2(a), bias), s2));
      hw[2 * c + 1] = u32(__hmul2(__hsub2(h2(b), bias), s2));
    }
  } else if constexpr (FMT == E8) {
    const uint32_t pair = st < 2 ? L.sc.x : L.sc.y;
    const half2 s2 = (st & 1) ? hi2(pair) : lo2(pair);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const uint32_t v = word(L.c[st][c >> 2], c & 3);
      uint32_t a, b;  // two codes each, in the high bytes of the halves
      asm("prmt.b32 %0, %1, %2, 0x1404;" : "=r"(a) : "r"(v), "r"(0u));
      asm("prmt.b32 %0, %1, %2, 0x3424;" : "=r"(b) : "r"(v), "r"(0u));
      hw[2 * c] = u32(__hmul2(h2(lop_or(a >> 1, 0x3f803f80u, a & 0x80008000u)), s2));
      hw[2 * c + 1] = u32(__hmul2(h2(lop_or(b >> 1, 0x3f803f80u, b & 0x80008000u)), s2));
    }
  } else {
    decode<FMT>(L, st, hw, lut);
  }
}

constexpr int kSpread = kSpreadTiles, kSpreadChunks = kSpreadMaxChunks;


// The activations of K-groups [g0, g0 + GC) into xs, [row tile][group][16 x 8 columns][8 rows]: zeros past M and K.
// WEIGHTED: FP16(x * weight), weight FP32 [K]; GC * 128 must divide the CTA's 256 threads, so that a thread stages one
// block of eight columns. WRITTEN: this launch wrote x before a meeting (ds41_meeting.cuh).
template <int MT, bool WEIGHTED, bool WRITTEN>
__device__ __forceinline__ void stage_rows(int g0, int GC, const half* __restrict__ x, int ldx, int M, int K, uint4* xs,
                                           const float* __restrict__ weight) {
  constexpr int batch = 4, threads = 32 * kSpread;
  const int vecs = MT * GC * 128;
  float by[8] = {};
  if constexpr (WEIGHTED) {
    const int first = (g0 + threadIdx.x / 128 % GC) * 128 + threadIdx.x % 128 / 8 * 8;
#pragma unroll
    for (int c = 0; c < 8; ++c)
      if (first < K) by[c] = weight[first + c];
  }
  for (int v = threadIdx.x; v < vecs; v += batch * threads) {
    uint4 q[batch];
#pragma unroll
    for (int b = 0; b < batch; ++b) {
      const int at = v + b * threads, g = at / 128 % GC, row = at / (GC * 128) * 8 + at % 8;
      const int col = (g0 + g) * 128 + at % 128 / 8 * 8;
      q[b] = make_uint4(0, 0, 0, 0);
      if (at < vecs && row < M && col < K) {
        const uint4* from = reinterpret_cast<const uint4*>(x + static_cast<long long>(row) * ldx + col);
        q[b] = WRITTEN ? *from : __ldg(from);
      }
    }
    if constexpr (WEIGHTED) {
      const auto scaled = [](uint32_t pair, float a, float b) {
        const float2 value = __half22float2(h2(pair));
        return u32(__floats2half2_rn(__fmul_rn(value.x, a), __fmul_rn(value.y, b)));
      };
#pragma unroll
      for (int b = 0; b < batch; ++b)
        q[b] = make_uint4(scaled(q[b].x, by[0], by[1]), scaled(q[b].y, by[2], by[3]), scaled(q[b].z, by[4], by[5]),
                          scaled(q[b].w, by[6], by[7]));
    }
#pragma unroll
    for (int b = 0; b < batch; ++b)
      if (v + b * threads < vecs) xs[v + b * threads] = q[b];
  }
}

// acc += a tile's loaded K-group x its staged activations xs ([row tile][GC groups][128], the group's part of the first).
template <int FMT, int MT>
__device__ __forceinline__ void spread_group(const Loaded<FMT>& A, const uint4* xs, int GC, float (&acc)[MT][8]) {
  const int lane = threadIdx.x % 32, r = (lane & 3) + ((lane & 16) ? 4 : 0);
#pragma unroll
  for (int st = 0; st < 4; ++st) {
    uint32_t hw[16];
    decode_planes<FMT>(A, st, hw, nullptr);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const uint4* xp = xs + mt * GC * 128 + st * 32 + r;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint4 a = xp[j * 8];
        mma(acc[mt], a.x, a.y, hw[4 * j], hw[4 * j + 1]);
        mma(acc[mt], a.z, a.w, hw[4 * j + 2], hw[4 * j + 3]);
      }
    }
  }
}

// The products of tile t with K-groups [g0, g0 + groups). DEPTH of them are in registers or on their way at a time; `more`
// is called when the first DEPTH have been sent for, before the activations are staged.
template <int FMT, int MT, bool WEIGHTED = false, bool WRITTEN = false, int DEPTH = 2, class More>
__device__ __forceinline__ void spread_body(const Seg& sg, int t, bool on, int g0, int groups, int GC, int S, int G,
                                            const half* __restrict__ x, int ldx, int M, int K, uint4* xs,
                                            float (&acc)[MT][8], const float* __restrict__ weight, const More& more) {
  const int lane = threadIdx.x % 32;
  Loaded<FMT> window[DEPTH];
#pragma unroll
  for (int d = 0; d < DEPTH - 1; ++d)
    if (on && d < groups) load_planes<FMT>(window[d], sg, t, g0 + d, S, G, lane);
  more();
  stage_rows<MT, WEIGHTED, WRITTEN>(g0, GC, x, ldx, M, K, xs, weight);
  __syncthreads();
  if (!on) return;
#pragma unroll 1
  for (int i = 0; i < groups; ++i) {
    if (i + DEPTH - 1 < groups) load_planes<FMT>(window[DEPTH - 1], sg, t, g0 + i + DEPTH - 1, S, G, lane);
    spread_group<FMT, MT>(window[0], xs + i * 128, GC, acc);
#pragma unroll
    for (int d = 0; d < DEPTH - 1; ++d) window[d] = window[d + 1];
  }
}

template <int FMT, int MT, bool WEIGHTED = false, bool WRITTEN = false>
__device__ __forceinline__ void spread_body(const Seg& sg, int t, bool on, int g0, int groups, int GC, int S, int G,
                                            const half* __restrict__ x, int ldx, int M, int K, uint4* xs,
                                            float (&acc)[MT][8], const float* __restrict__ weight = nullptr) {
  spread_body<FMT, MT, WEIGHTED, WRITTEN, 2>(sg, t, on, g0, groups, GC, S, G, x, ldx, M, K, xs, acc, weight, [] {});
}

// Elements v and v + 1 (v even) of a warp's 256 accumulators of row tile mt: two neighbouring outputs of one token.
__device__ __forceinline__ void write_pair(const Seg& sg, int mt, int t, int v, float2 val, int M, bool fp32_out) {
  const int lv = v >> 3, i = v & 7, token = 8 * mt + ((i & 2) | ((lv & 16) ? 4 : 0) | (lv & 1));
  const int row = t * 32 + ((lv >> 2) & 3) * 8 + ((((lv >> 1) & 1) << 1) | ((i >> 2) << 2));
  if (token >= M || row >= sg.n) return;
  const half2 h = __floats2half2_rn(val.x, val.y);
  const long long at = token * sg.out_ld + row;
  if (row + 1 < sg.n) {
    if (fp32_out) *reinterpret_cast<float2*>(reinterpret_cast<float*>(sg.out) + at) = __half22float2(h);
    else *reinterpret_cast<half2*>(sg.out + at) = h;
  } else if (fp32_out) {
    reinterpret_cast<float*>(sg.out)[at] = __low2float(h);
  } else {
    sg.out[at] = __low2half(h);
  }
}

}  // namespace ds41_dense
