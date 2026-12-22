// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// DeepSeek-V4.1 dense projections on dmv13 segment planes (SM70).
//
// Provenance: 1Cat-vLLM 4d57473d (vllm/models/deepseek_v41/dense_tm.py,
// quantization/gguf_dmv13_dense.py pack(), csrc/sm70_turbomind/ops/
// gguf_dmv13_core.cuh = ./onecat_dmv13_core.cuh unchanged) and the friend's
// overlay patch 112 (ds41mu_files/ds41mu_dmv.cu: dense_mv with MT 8-row tiles
// per weight pass, every row bit-identical to its 8-row dmv13 piece).
//
// TensorFold changes, recorded:
//   * pack_planes: the plane layout of gguf_dmv13_dense.pack() built on the GPU
//     straight from the original Q8_0 / Q5_K row bytes, for any 32-column-
//     aligned column window (TP8 RowParallel slices such as the shared-expert
//     down's 288 columns start inside a Q5_K super-block). The Q8_0 scale
//     plane keeps each step's FP16 scale once (dmv13 duplicates it into both
//     halves of a 32-bit word): 4 halves (8 bytes) per lane and K-group
//     instead of 16. load_planes / decode_planes read it; decode_planes<Q8> is
//     decode<Q8> with the step's scale taken from its half of the pair word, so
//     every weight, and every product, is unchanged.
//   * dense_rows: patch 112's kernel with MT in {1, 2, 3, 4} (MT 1 is dmv13's
//     dense_mv order) and a K bound on the activation loads, so K % 128 != 0
//     (K = 288) reads zero activations against zero padded planes instead of
//     requiring DMV_FULLK's K % 128 == 0. Instances (warps, tp): (4, 1) and
//     (8, 1) as dense_tm, plus (4, 2) (two tiles per CTA, the same per-tile
//     summation order) for ds41_dense.Group's measured launch-shape rule.
//   * restore_planes: planes -> FP16 [rows, K] for the prefill GEMMs: Q8_0 with
//     dmv13's own decode (exactly the ggml FP16 decode), Q5_K with the exact
//     FP32 sub-block coefficients of the kept super-block headers (exactly the
//     ggml decode; dmv13's FP16-rounded scale/min moved prefill NLL +0.015).
//   * q5k_rows: vocabulary-shard embedding lookup: Q5_K rows of the ids this
//     rank owns decoded with ggml-quants.c's FP32 product rounded once to FP16;
//     rows of foreign ids are +0.
//
// Torch-free: the tensor checks, device guard and stream are ds41_dense.cpp's (launch API: ds41_dense_launch.h).
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdint>
#include "ds41_dense_launch.h"
#include "ds41_meeting.cuh"

namespace dmvns {
#include "onecat_dmv13_core.cuh"
}

namespace ds41_dense {
using namespace dmvns;

constexpr int T_Q8_0 = 8, T_Q5_K = 13;
constexpr int E8 = kE8;
// The registers of a loaded K-group: E8 planes have Q8_0's layout.
template <int FMT>
using Loaded = Ld<FMT == E8 ? Q8 : FMT>;

__device__ __forceinline__ int rowmap(int lane) {
  return ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
}

__device__ __forceinline__ float f16_bits(const uint8_t* p) {
  const unsigned short b = static_cast<unsigned short>(p[0] | (p[1] << 8));
  return __half2float(__ushort_as_half(b));
}

__device__ __forceinline__ unsigned short to_f16_bits(float v) {
  return __half_as_ushort(__float2half_rn(v));
}

// Q5_K sub-block j's 6-bit scale and min (ggml get_scale_min_k4).
__device__ __forceinline__ void k_scale_min(const uint8_t* q, int j, int& sc, int& mn) {
  if (j < 4) {
    sc = q[j] & 63;
    mn = q[j + 4] & 63;
  } else {
    sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

// One thread per (tile, step, lane): codes of 32 weights of one row, plus the
// step's scale (and Q5_K min/high) words. Padded rows/steps are zero.
__global__ void pack_kernel(const uint8_t* __restrict__ raw, long long row_bytes, int rows,
                            int gtype, int first_step, int S, int G, int tiles,
                            uint32_t* __restrict__ codes, uint32_t* __restrict__ high,
                            uint32_t* __restrict__ scale, uint16_t* __restrict__ scale16) {
  const int Sp = 4 * G;
  const long long total = static_cast<long long>(tiles) * Sp * 32;
  for (long long id = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; id < total;
       id += static_cast<long long>(gridDim.x) * blockDim.x) {
    const int lane = static_cast<int>(id % 32);
    const int sidx = static_cast<int>((id / 32) % Sp);
    const int t = static_cast<int>(id / (32LL * Sp));
    const int row = t * 32 + rowmap(lane);
    const bool live = row < rows && sidx < S;
    uint8_t q[32];
    unsigned short s16 = 0, m16 = 0;
#pragma unroll
    for (int i = 0; i < 32; ++i) q[i] = 0;
    if (live) {
      const int gs = first_step + sidx;
      const uint8_t* r = raw + static_cast<long long>(row) * row_bytes;
      if (gtype == T_Q8_0) {
        const uint8_t* b = r + static_cast<long long>(gs) * 34;
        s16 = static_cast<unsigned short>(b[0] | (b[1] << 8));
#pragma unroll
        for (int i = 0; i < 32; ++i) q[i] = b[2 + i];
      } else {
        const uint8_t* b = r + static_cast<long long>(gs / 8) * 176;
        const int j = gs % 8, pair = j / 2, upper = j % 2;
        const float d = f16_bits(b), dmin = f16_bits(b + 2);
        int sc, mn;
        k_scale_min(b + 4, j, sc, mn);
        s16 = to_f16_bits(d * static_cast<float>(sc));
        m16 = to_f16_bits(-(dmin * static_cast<float>(mn)));
        const uint8_t* qh = b + 16;
        const uint8_t* qs = b + 48 + 32 * pair;
#pragma unroll
        for (int l = 0; l < 32; ++l) {
          const int lo = upper ? (qs[l] >> 4) : (qs[l] & 0xF);
          q[l] = static_cast<uint8_t>(lo | (((qh[l] >> j) & 1) << 4));
        }
      }
    }
    const int g = sidx / 4, st = sidx % 4;
    const long long sw = ((static_cast<long long>(t) * G + g) * 32 + lane) * 4 + st;
    if (gtype == T_Q8_0) {
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const uint32_t w = q[4 * c] | (q[4 * c + 1] << 8) | (q[4 * c + 2] << 16) |
                           (static_cast<uint32_t>(q[4 * c + 3]) << 24);
        codes[(((static_cast<long long>(t) * Sp + sidx) * 2 + c / 4) * 32 + lane) * 4 + c % 4] = w;
      }
      scale16[sw] = s16;  // compact Q8_0 plane: one FP16 scale per step
    } else {
      uint32_t h = 0;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        uint32_t w = 0;
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
          const uint32_t a = q[8 * c + 2 * jj], b2 = q[8 * c + 2 * jj + 1];
          w |= (a & 0xF) << (4 * jj);
          w |= (b2 & 0xF) << (4 * jj + 16);
          h |= ((a >> 4) & 1) << (4 * c + jj);
          h |= ((b2 >> 4) & 1) << (16 + 4 * c + jj);
        }
        codes[((static_cast<long long>(t) * Sp + sidx) * 32 + lane) * 4 + c] = w;
      }
      high[sw] = h;
      scale[sw] = static_cast<uint32_t>(s16) | (static_cast<uint32_t>(m16) << 16);
    }
  }
}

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

// Q5_K step st of a loaded group with exact FP32 coefficients s = d * sc, m = dmin * mn (ggml
// dequantize_row_q5_K: y = s * q - m in FP32, q * s exact, rounded once to FP16); same bit layout and
// k order as decode<Q5K>, which instead multiplies FP16-rounded s and -m.
__device__ __forceinline__ void decode_q5k_exact(const Ld<Q5K>& L, int st, float s, float m,
                                                 uint32_t (&hw)[16]) {
  const uint32_t MAGIC = 0x64006400u;
  const uint32_t hb = word(L.hi[0], st);
  const uint32_t cr[4] = {L.c[st][0].x, L.c[st][0].y, L.c[st][0].z, L.c[st][0].w};
#pragma unroll
  for (int c = 0; c < 4; ++c) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int sft = 4 * c + j - 4;
      const uint32_t sh = sft >= 0 ? (hb >> (sft >= 0 ? sft : 0)) : (hb << (sft < 0 ? -sft : 0));
      const uint32_t h = lop_or(cr[c] >> (4 * j), 0x000f000fu, lop_or(sh, 0x00100010u, MAGIC));
      const float2 q = __half22float2(h2(h));  // 1024 + q, exact
      hw[4 * c + j] = u32(__floats2half2_rn(fmaf(q.x - 1024.0f, s, -m), fmaf(q.y - 1024.0f, s, -m)));
    }
  }
}

// One warp per (tile, group): dmv13's load + decode of 4 steps (lane L holds row rowmap(L)), transposed
// through shared memory so each store instruction writes two contiguous 256-byte row segments. Q5_K
// decodes with the exact coefficients of the original super-block headers (``head``: 16 bytes d, dmin,
// scales per row and super-block of the window, SB per row, the first at step first_step / 8 * 8).
constexpr int RESTORE_WARPS = 4;
template <int FMT>
__global__ void __launch_bounds__(32 * RESTORE_WARPS)
    restore_kernel(Seg sg, const uint8_t* __restrict__ head, int first_step, int SB, int tile0,
                   int tiles, int rows, int K, int S, int G, half* __restrict__ out, long long ld) {
  __shared__ uint4 buf[RESTORE_WARPS][32][17];  // 32 rows x 128 halves, padded against bank conflicts
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const long long items = static_cast<long long>(tiles) * G;
  for (long long it = static_cast<long long>(blockIdx.x) * RESTORE_WARPS + warp; it < items;
       it += static_cast<long long>(gridDim.x) * RESTORE_WARPS) {
    const int g = static_cast<int>(it % G);
    const int t = tile0 + static_cast<int>(it / G);
    Loaded<FMT> A;
    load_planes<FMT>(A, sg, t, g, S, G, lane);
    const int r = rowmap(lane);
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      uint32_t hw[16];
      if constexpr (FMT == Q5K) {
        const int row = t * 32 + r, sidx = g * 4 + st;
        float s = 0.0f, m = 0.0f;
        if (row < rows && sidx < S) {
          const int gs = first_step + sidx;
          const uint8_t* hb =
              head + (static_cast<long long>(row) * SB + gs / 8 - first_step / 8) * 16;
          int sc, mn;
          k_scale_min(hb + 4, gs % 8, sc, mn);
          s = f16_bits(hb) * static_cast<float>(sc);
          m = f16_bits(hb + 2) * static_cast<float>(mn);
        }
        decode_q5k_exact(A, st, s, m, hw);
      } else {
        decode_planes<FMT>(A, st, hw, nullptr);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i)
        buf[warp][r][st * 4 + i] = make_uint4(hw[4 * i], hw[4 * i + 1], hw[4 * i + 2], hw[4 * i + 3]);
    }
    __syncwarp();
#pragma unroll 4
    for (int p = 0; p < 16; ++p) {
      const int rr = 2 * p + (lane >> 4), c = lane & 15;
      const int row = t * 32 + rr, col = g * 128 + c * 8;
      if (row < rows && col < K)
        *reinterpret_cast<uint4*>(out + static_cast<long long>(row - tile0 * 32) * ld + col) =
            buf[warp][rr][c];
    }
    __syncwarp();
  }
}

// ---------------------------------------------------------------- dense_rows (patch 112 + K bound)
// Activation staging per (row tile, K slot) in uint4: two 128-vector buffers, or one when two do not fit the 96 KiB
// of shared memory (8 K slots x 3 or 4 row tiles). The next K-group's activations are prefetched in registers either
// way; one buffer only adds a slot-local barrier before each store, and the MMA order (so every bit) is the same.
template <int KW, int MT>
constexpr int kXsVecs = static_cast<size_t>(MT) * KW * 256 * 16 + TAB_VECS * 16 + 64 <= 96 * 1024 ? 256 : 128;

template <int FMT, int KW, int TN, int MT>
__device__ __forceinline__ void body_rows(const Seg& sg, int t, bool on, int kslot, int pid, int g0,
                                          int g1, int S, int G, const half* __restrict__ x, int ldx,
                                          int M, int K, uint4* xs, half2* lut,
                                          float (&acc)[MT][8]) {
  constexpr int PARTS = 4 / TN;
  constexpr int XV = kXsVecs<KW, MT>;
  const int lane = threadIdx.x % 32;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  Loaded<FMT> A;
  int g = g0 + kslot;
  uint4 X[MT][PARTS];
  auto xload = [&](int gg) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int jj = 0; jj < PARTS; ++jj) {
        const int idx = lane + 32 * (pid + TN * jj), c = idx >> 3, row = (idx & 7) + 8 * mt;
        const int col = gg * 128 + c * 8;
        X[mt][jj] = make_uint4(0, 0, 0, 0);
        if (row < M && col < K)
          X[mt][jj] = __ldg(reinterpret_cast<const uint4*>(x + row * ldx + col));
      }
  };
  auto xstore = [&](int b) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int jj = 0; jj < PARTS; ++jj)
        xs[(mt * KW + kslot) * XV + b * 128 + lane + 32 * (pid + TN * jj)] = X[mt][jj];
  };
  auto xsync = [&]() {
    if constexpr (TN > 1)
      asm volatile("bar.sync %0, %1;" ::"r"(kslot + 1), "r"(TN * 32) : "memory");
    else
      __syncwarp();
  };
  if (g < g1) {
    if (on) load_planes<FMT>(A, sg, t, g, S, G, lane);
    xload(g);
  }
  __syncthreads();
  if (g >= g1) return;
  xstore(0);
  xsync();
  int cur = 0;
  while (true) {
    Loaded<FMT> B;
    const int gn = g + KW;
    const bool more = gn < g1;
    if (more) {
      if (on) load_planes<FMT>(B, sg, t, gn, S, G, lane);
      xload(gn);
    }
    if (on) {
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        uint4 xa[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const uint4* xp = xs + (mt * KW + kslot) * XV + cur * 128 + (st * 4) * 8 + r;
#pragma unroll
          for (int j = 0; j < 4; ++j) xa[mt][j] = xp[j * 8];
        }
        uint32_t hw[16];
        decode_planes<FMT>(A, st, hw, lut);
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma(acc[mt], xa[mt][j].x, xa[mt][j].y, hw[4 * j], hw[4 * j + 1]);
            mma(acc[mt], xa[mt][j].z, xa[mt][j].w, hw[4 * j + 2], hw[4 * j + 3]);
          }
      }
    }
    if (!more) break;
    if constexpr (XV == 256) {
      cur ^= 1;
    } else {
      xsync();     // the slot's reads of the one buffer precede its overwrite
    }
    xstore(cur);
    xsync();
    A = B;
    g = gn;
  }
}

// fp32_out: the FP16 rounding of val stored widened into FP32 rows (sg.out reinterpreted, out_ld in floats): the
// bits of the FP16 output's .float() without that pass. Its element mapping is write_out's (onecat_dmv13_core.cuh)
// with the tile's 8 * mt rows added to the token.
__device__ __forceinline__ void write_tile(const Seg& sg, int mt, int t, int v, float val, int M, bool fp32_out) {
  if (fp32_out) {
    const int lv = v >> 3, i = v & 7;
    const int token = 8 * mt + ((i & 2) | ((lv & 16) ? 4 : 0) | (lv & 1));
    const int row = t * 32 + ((lv >> 2) & 3) * 8 + ((i & 1) | (((lv >> 1) & 1) << 1) | ((i >> 2) << 2));
    if (token < M && row < sg.n)
      reinterpret_cast<float*>(sg.out)[token * sg.out_ld + row] = __half2float(__float2half_rn(val));
    return;
  }
  Seg s = sg;
  s.out = sg.out + static_cast<long long>(8 * mt) * sg.out_ld;
  write_out(s, t, v, val, M - 8 * mt);
}

template <int KW, int TN, int FA, int FB, int MT, int H>
__global__ void __launch_bounds__(32 * KW * TN)
    dense_rows(Segs segs, const half* __restrict__ x, int ldx, int M, int K, int S, int G, int split,
               float* ws, int* cnt, bool fp32_out) {
  constexpr int W = KW * TN;
  extern __shared__ uint4 smem[];
  __shared__ int last;
  // H == 2 (25..48 rows at 3 tiles, 33..64 at 4): CTAs 2 g and 2 g + 1 take rows [0, 8 MT) and [8 MT, M) of tile
  // group g. Adjacent CTAs run together, so the second one's weight reads hit L2: one DRAM weight pass for both row
  // halves. Each row is the value of its own pass (rows are independent of the row count). wg: the CTA's split-K
  // workspace slot. H is a template parameter so the one-pass instances compile exactly as without halves (no extra
  // registers).
  static_assert(H == 1 || (H == 2 && MT >= 3), "dense_rows: two row halves need 3- or 4-tile passes");
  const int wg = blockIdx.x, rh = H == 2 ? wg & 1 : 0, tg = H == 2 ? wg >> 1 : wg, sp = blockIdx.y;
  if constexpr (H == 2) {
    x += static_cast<long long>(rh) * 8 * MT * ldx;
    M -= rh * 8 * MT;
  }
  int si = 0;
#pragma unroll
  for (int i = 1; i < MAXSEG; ++i)
    if (i < segs.nseg && tg >= segs.s[i].tile0) si = i;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int tin = warp % TN, kslot = warp / TN;
  const Seg& own = segs.s[si];
  Seg upper;                                     // H == 2: the segment with out moved down to this CTA's row half
  if constexpr (H == 2) {
    upper = own;
    const long long rows = rh * 8LL * MT * own.out_ld;  // out_ld counts FP32 elements when fp32_out
    upper.out = fp32_out ? reinterpret_cast<half*>(reinterpret_cast<float*>(own.out) + rows) : own.out + rows;
  }
  const Seg& sg = H == 2 ? upper : own;
  const int t = (tg - sg.tile0) * TN + tin;
  const bool on = t * 32 < sg.n;
  const int gps = (G + split - 1) / split;
  const int g0 = min(G, sp * gps), g1 = min(G, g0 + gps);
  uint4* xs = smem;
  half2* lut = reinterpret_cast<half2*>(smem + MT * KW * kXsVecs<KW, MT>);
  float acc[MT][8] = {};
  if (FA == FB || sg.fmt == FA)
    body_rows<FA, KW, TN, MT>(sg, t, on, kslot, tin, g0, g1, S, G, x, ldx, M, K, xs, lut, acc);
  else
    body_rows<FB, KW, TN, MT>(sg, t, on, kslot, tin, g0, g1, S, G, x, ldx, M, K, xs, lut, acc);
  __syncthreads();
  float* red = reinterpret_cast<float*>(smem);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int e = 0; e < 8; ++e) red[(mt * W + warp) * 256 + lane * 8 + e] = acc[mt][e];
  __syncthreads();
  const int tbase = (tg - sg.tile0) * TN;
  for (int v = threadIdx.x; v < MT * TN * 256; v += 32 * W) {
    const int mt = v / (TN * 256), vv = v % (TN * 256), i = vv / 256, e = vv % 256;
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < KW; ++k) s += red[(mt * W + k * TN + i) * 256 + e];
    if (split == 1)
      write_tile(sg, mt, tbase + i, e, s, M, fp32_out);
    else
      __stcg(ws + ((static_cast<size_t>(wg) * split + sp) * MT + mt) * TN * 256 + vv, s);
  }
  if (split == 1) return;
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    last = atomicAdd(cnt + wg, 1) == split - 1;
    if (last) __threadfence();
  }
  __syncthreads();
  if (!last) return;
  for (int v = threadIdx.x; v < MT * TN * 256; v += 32 * W) {
    const int mt = v / (TN * 256), vv = v % (TN * 256);
    float pv[8];
#pragma unroll
    for (int p = 0; p < 8; ++p)
      pv[p] = p < split
                  ? __ldcg(ws + ((static_cast<size_t>(wg) * split + p) * MT + mt) * TN * 256 + vv)
                  : 0.f;
    float s = 0.f;
#pragma unroll
    for (int p = 0; p < 8; ++p) s += pv[p];
    write_tile(sg, mt, tbase + vv / 256, vv % 256, s, M, fp32_out);
  }
  if (threadIdx.x == 0) cnt[wg] = 0;
}

template <int KW, int TN, int FA, int FB, int MT, int H>
cudaError_t rows_launch(const Segs& segs, const half* x, int ldx, int M, int K, int S, int G, int split,
                        float* ws, int* cnt, bool fp32_out, int tiles, cudaStream_t st, Rows& outcome) {
  constexpr int W = KW * TN;
  constexpr size_t xs_bytes = static_cast<size_t>(MT) * KW * kXsVecs<KW, MT> * 16 + TAB_VECS * 16;
  constexpr size_t red_bytes = static_cast<size_t>(MT) * W * 256 * 4;
  constexpr size_t smem = xs_bytes > red_bytes ? xs_bytes : red_bytes;
  static_assert(smem + 64 <= 96 * 1024, "dense_rows shared memory");
  static const cudaError_t attribute = cudaFuncSetAttribute(
      dense_rows<KW, TN, FA, FB, MT, H>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem));
  if (attribute != cudaSuccess) {
    outcome = Rows::kAttribute;
    return attribute;
  }
  outcome = Rows::kLaunched;
  dense_rows<KW, TN, FA, FB, MT, H><<<dim3(tiles * H, split), 32 * W, smem, st>>>(segs, x, ldx, M, K, S, G, split,
                                                                                  ws, cnt, fp32_out);
  return cudaGetLastError();
}

template <int KW, int TN, int FA, int FB, int MT>
cudaError_t rows_instance(const Segs& segs, const half* x, int ldx, int M, int K, int S, int G, int split,
                          float* ws, int* cnt, bool fp32_out, int tiles, int halves, cudaStream_t st,
                          Rows& outcome) {
  if constexpr (MT >= 3)
    if (halves == 2)
      return rows_launch<KW, TN, FA, FB, MT, 2>(segs, x, ldx, M, K, S, G, split, ws, cnt, fp32_out, tiles, st,
                                                outcome);
  return rows_launch<KW, TN, FA, FB, MT, 1>(segs, x, ldx, M, K, S, G, split, ws, cnt, fp32_out, tiles, st, outcome);
}

// ---------------------------------------------------------------- dense_spread
// Up to 64 rows through one weight pass spread over the GPU: a CTA owns kSpread (8) tiles, one per warp, times GC
// K-groups, stages its GC * 128 activation columns of every row in shared memory once, and then streams its weights
// with no barrier. dense_rows' CTA owns one or two tiles over all (or a split) of K instead: every CTA reads all
// activations, and fewer tiles than SMs leave SMs idle. The CTAs leave their partial sums in ws and meet
// (ds41_meeting.cuh); then each adds its share of the outputs over the K chunks, in K order.
// A row's value depends on GC alone, not on the row count. At most one meeting launch may be in flight per GPU: two
// could each hold the SMs the other waits for.
constexpr int kSpread = kSpreadTiles, kSpreadChunks = kSpreadMaxChunks;

template <int FMT, int MT>
__device__ __forceinline__ void spread_body(const Seg& sg, int t, bool on, int g0, int groups, int GC, int S, int G,
                                            const half* __restrict__ x, int ldx, int M, int K, uint4* xs,
                                            float (&acc)[MT][8]) {
  const int lane = threadIdx.x % 32, r = (lane & 3) + ((lane & 16) ? 4 : 0);
  Loaded<FMT> A;
  if (on) load_planes<FMT>(A, sg, t, g0, S, G, lane);
  constexpr int batch = 4, threads = 32 * kSpread;
  const int vecs = MT * GC * 128;  // [row tile][group][16 x 8 columns][8 rows]
  for (int v = threadIdx.x; v < vecs; v += batch * threads) {
    uint4 q[batch];
#pragma unroll
    for (int b = 0; b < batch; ++b) {
      const int at = v + b * threads, g = at / 128 % GC, row = at / (GC * 128) * 8 + at % 8;
      const int col = (g0 + g) * 128 + at % 128 / 8 * 8;
      q[b] = make_uint4(0, 0, 0, 0);
      if (at < vecs && row < M && col < K) q[b] = __ldg(reinterpret_cast<const uint4*>(x + static_cast<long long>(row) * ldx + col));
    }
#pragma unroll
    for (int b = 0; b < batch; ++b)
      if (v + b * threads < vecs) xs[v + b * threads] = q[b];
  }
  __syncthreads();
  if (!on) return;
  for (int i = 0; i < groups; ++i) {
    Loaded<FMT> B;
    if (i + 1 < groups) load_planes<FMT>(B, sg, t, g0 + i + 1, S, G, lane);
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      uint32_t hw[16];
      decode_planes<FMT>(A, st, hw, nullptr);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const uint4* xp = xs + (mt * GC + i) * 128 + st * 32 + r;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint4 a = xp[j * 8];
          mma(acc[mt], a.x, a.y, hw[4 * j], hw[4 * j + 1]);
          mma(acc[mt], a.z, a.w, hw[4 * j + 2], hw[4 * j + 3]);
        }
      }
    }
    A = B;
  }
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

template <int FA, int FB, int MT>
__global__ void __launch_bounds__(32 * kSpread, 1)
    dense_spread(Segs segs, const half* __restrict__ x, int ldx, int M, int K, int S, int G, int GC, float* ws,
                 int* meeting, bool fp32_out) {
  extern __shared__ uint4 smem[];
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, tiles = segs.main_tiles;
  const int tg = blockIdx.x * kSpread + warp, chunk = blockIdx.y, chunks = gridDim.y;
  const auto segment = [&](int tile) {
    int si = 0;
#pragma unroll
    for (int i = 1; i < MAXSEG; ++i)
      if (i < segs.nseg && tile >= segs.s[i].tile0) si = i;
    return si;
  };
  float acc[MT][8] = {};
  {
    const Seg& sg = segs.s[segment(tg)];
    const int t = tg - sg.tile0, g0 = chunk * GC, groups = min(GC, G - g0);
    const bool on = tg < tiles && t * 32 < sg.n;
    if (FA == FB || sg.fmt == FA)
      spread_body<FA, MT>(sg, t, on, g0, groups, GC, S, G, x, ldx, M, K, smem, acc);
    else
      spread_body<FB, MT>(sg, t, on, g0, groups, GC, S, G, x, ldx, M, K, smem, acc);
    if (chunks == 1) {
      if (on)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int e = 0; e < 8; e += 2)
            write_pair(sg, mt, t, lane * 8 + e, make_float2(acc[mt][e], acc[mt][e + 1]), M, fp32_out);
      return;
    }
  }
  const long long block = static_cast<long long>(tiles) * MT * 256;  // a chunk's partials [tile][row tile][lane][8]
  if (tg < tiles) {
    float4* to = reinterpret_cast<float4*>(ws + chunk * block + (static_cast<long long>(tg) * MT * 32 + lane) * 8);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      __stcg(to + mt * 64, make_float4(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3]));
      __stcg(to + mt * 64 + 1, make_float4(acc[mt][4], acc[mt][5], acc[mt][6], acc[mt][7]));
    }
  }
  ds41_meeting::meet(meeting, gridDim.x * gridDim.y);
  const int all = gridDim.x * gridDim.y * 32 * kSpread;
  for (int p = (chunk * gridDim.x + blockIdx.x) * 32 * kSpread + threadIdx.x; p < block / 2; p += all) {
    float2 part[kSpreadChunks];
#pragma unroll
    for (int c = 0; c < kSpreadChunks; ++c)
      if (c < chunks) part[c] = __ldcg(reinterpret_cast<const float2*>(ws + c * block) + p);
    float2 sum = part[0];
#pragma unroll
    for (int c = 1; c < kSpreadChunks; ++c)
      if (c < chunks) sum = make_float2(sum.x + part[c].x, sum.y + part[c].y);
    const int tile = p / (MT * 128);
    const Seg& sg = segs.s[segment(tile)];
    write_pair(sg, p / 128 % MT, tile - sg.tile0, p % 128 * 2, sum, M, fp32_out);
  }
}

template <int FA, int FB, int MT>
cudaError_t spread_instance(const Segs& segs, const half* x, int ldx, int M, int K, int S, int G, int GC, float* ws,
                            int* meeting, bool fp32_out, cudaStream_t st, Rows& outcome) {
  static const cudaError_t attribute = cudaFuncSetAttribute(
      dense_spread<FA, FB, MT>, cudaFuncAttributeMaxDynamicSharedMemorySize, 95 * 1024);
  if (attribute != cudaSuccess) {
    outcome = Rows::kAttribute;
    return attribute;
  }
  outcome = Rows::kLaunched;
  dense_spread<FA, FB, MT><<<dim3((segs.main_tiles + kSpread - 1) / kSpread, (G + GC - 1) / GC), 32 * kSpread,
                             spread_shared_bytes(MT, GC), st>>>(segs, x, ldx, M, K, S, G, GC, ws, meeting, fp32_out);
  return cudaGetLastError();
}

static_assert(T_Q8_0 == kTypeQ8_0 && T_Q5_K == kTypeQ5_K && Q5K == kQ5K && Q8 == kQ8 && MAXSEG == kMaxSegments);

}  // namespace ds41_dense

namespace ds41_dense {

cudaError_t launch_pack(const uint8_t* raw, int64_t row_bytes, int64_t rows, int64_t gtype, int64_t first_step,
                        int64_t S, int64_t G, int64_t tiles, void* codes, void* high, void* scale,
                        cudaStream_t stream) {
  const int64_t fmt = gtype == T_Q8_0 ? Q8 : Q5K;
  const long long total = tiles * G * 4 * 32;
  const int threads = 256;
  const int blocks = static_cast<int>(std::min<long long>((total + threads - 1) / threads, 65535));
  pack_kernel<<<blocks, threads, 0, stream>>>(
      raw, row_bytes, static_cast<int>(rows), static_cast<int>(gtype),
      static_cast<int>(first_step), static_cast<int>(S), static_cast<int>(G),
      static_cast<int>(tiles), reinterpret_cast<uint32_t*>(codes),
      fmt == Q5K ? reinterpret_cast<uint32_t*>(high) : nullptr,
      fmt == Q5K ? reinterpret_cast<uint32_t*>(scale) : nullptr,
      fmt == Q8 ? reinterpret_cast<uint16_t*>(scale) : nullptr);
  return cudaGetLastError();
}

cudaError_t launch_restore(const void* codes, const void* high, const void* scale, int64_t n, int64_t fmt,
                           const uint8_t* head, int64_t first_step, int64_t SB, int64_t tile0, int64_t count,
                           int64_t K, int64_t S, int64_t G, __half* out, int64_t ld, cudaStream_t stream) {
  Seg sg{};
  sg.codes = reinterpret_cast<const uint4*>(codes);
  sg.high = reinterpret_cast<const uint4*>(high);
  sg.scale = reinterpret_cast<const uint4*>(scale);
  sg.n = static_cast<int>(n);
  sg.fmt = static_cast<int>(fmt);
  const int64_t tiles = (count + 31) / 32;
  const int rows = static_cast<int>(32 * tile0 + count);
  const long long items = tiles * G;
  const int threads = 32 * RESTORE_WARPS;
  const int blocks = static_cast<int>(
      std::min<long long>((items + RESTORE_WARPS - 1) / RESTORE_WARPS, 65535));
  if (fmt == E8)
    restore_kernel<E8><<<blocks, threads, 0, stream>>>(sg, head, int(first_step), int(SB), int(tile0),
                                                      int(tiles), rows, int(K), int(S), int(G), out, ld);
  else if (fmt == Q8)
    restore_kernel<Q8><<<blocks, threads, 0, stream>>>(sg, head, int(first_step), int(SB), int(tile0),
                                                      int(tiles), rows, int(K), int(S), int(G), out, ld);
  else
    restore_kernel<Q5K><<<blocks, threads, 0, stream>>>(sg, head, int(first_step), int(SB), int(tile0),
                                                       int(tiles), rows, int(K), int(S), int(G), out, ld);
  return cudaGetLastError();
}

static Segs segments_of(const Segment* segments, int nseg, int main_tiles) {
  Segs segs{};
  segs.nseg = nseg;
  for (int i = 0; i < nseg; ++i) {
    Seg& s = segs.s[i];
    s.codes = reinterpret_cast<const uint4*>(segments[i].codes);
    s.high = reinterpret_cast<const uint4*>(segments[i].high);
    s.scale = reinterpret_cast<const uint4*>(segments[i].scale);
    s.out = static_cast<__half*>(segments[i].out);
    s.out_ld = segments[i].out_ld;
    s.n = segments[i].n;
    s.fmt = segments[i].fmt;
    s.tile0 = segments[i].tile0;
  }
  segs.main_tiles = main_tiles;
  return segs;
}

cudaError_t launch_spread(const Segment* segments, int nseg, int main_tiles, const __half* x, int ldx, int M, int K,
                          int S, int G, int GC, int fa, int fb, int mt, float* ws, int* meeting, bool fp32_out,
                          cudaStream_t stream, Rows& outcome) {
  const Segs segs = segments_of(segments, nseg, main_tiles);
#define ONE(X, Y, T)                    \
  if (fa == X && fb == Y && mt == T)    \
    return spread_instance<X, Y, T>(segs, x, ldx, M, K, S, G, GC, ws, meeting, fp32_out, stream, outcome);
#define FMTS(T)      \
  ONE(Q5K, Q5K, T); \
  ONE(Q8, Q8, T);   \
  ONE(Q5K, Q8, T);  \
  ONE(Q8, Q5K, T);  \
  ONE(E8, E8, T);
  FMTS(1);
  FMTS(2);
  FMTS(3);
  FMTS(4);
  FMTS(6);
  FMTS(8);
#undef FMTS
#undef ONE
  outcome = Rows::kUnsupported;
  return cudaSuccess;
}

cudaError_t launch_rows(const Segment* segments, int nseg, int main_tiles, const __half* x, int ldx, int M, int K,
                        int S, int G, int split, int64_t warps, int64_t tp, int fa, int fb, int64_t mt, float* ws,
                        int* cnt, bool fp32_out, int halves, cudaStream_t stream, Rows& outcome) {
  const Segs segs = segments_of(segments, nseg, main_tiles);
  const int tiles = main_tiles;
#define CFG(A, B, X, Y, T)                                                                        \
  if (warps == A && tp == B && fa == X && fb == Y && mt == T)                                     \
    return rows_instance<A, B, X, Y, T>(segs, x, ldx, M, K, S, G, split, ws, cnt, fp32_out, tiles, halves, stream, \
                                        outcome);
#define FMTS(A, B, T)     \
  CFG(A, B, Q5K, Q5K, T); \
  CFG(A, B, Q8, Q8, T);   \
  CFG(A, B, Q5K, Q8, T);  \
  CFG(A, B, Q8, Q5K, T);  \
  CFG(A, B, E8, E8, T);
  FMTS(4, 1, 1);
  FMTS(8, 1, 1);
  FMTS(4, 1, 2);
  FMTS(8, 1, 2);
  FMTS(4, 1, 3);
  FMTS(8, 1, 3);
  FMTS(8, 1, 4);
  FMTS(4, 1, 4);
  FMTS(4, 2, 1);
  FMTS(4, 2, 2);
  FMTS(4, 2, 3);
  FMTS(4, 2, 4);
#undef FMTS
#undef CFG
  outcome = Rows::kUnsupported;
  return cudaSuccess;
}

}  // namespace ds41_dense

using namespace ds41_dense;

// Vocabulary-shard Q5_K lookup: out[i] = decode(table[ids[i] - first]) if owned, else +0.
__global__ void q5k_rows_kernel(const uint8_t* __restrict__ table, long long row_bytes, int rows,
                                const int64_t* __restrict__ ids, long long first, int cols,
                                half* __restrict__ out) {
  const int token = blockIdx.y;
  const long long local = ids[token] - first;
  const bool own = local >= 0 && local < rows;
  half2* o = reinterpret_cast<half2*>(out + static_cast<long long>(token) * cols);
  // each thread decodes 2 consecutive values of one 256-value super-block
  for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < cols / 2; p += gridDim.x * blockDim.x) {
    if (!own) {
      o[p] = __halves2half2(__ushort_as_half(0), __ushort_as_half(0));
      continue;
    }
    const int k = 2 * p, blk = k / 256, in = k % 256, j = in / 32, l = in % 32;
    const uint8_t* b = table + local * row_bytes + static_cast<long long>(blk) * 176;
    const float d = f16_bits(b), dmin = f16_bits(b + 2);
    int sc, mn;
    k_scale_min(b + 4, j, sc, mn);
    const float d1 = d * static_cast<float>(sc), m1 = dmin * static_cast<float>(mn);
    const uint8_t* qs = b + 48 + 32 * (j / 2);
    const uint8_t* qh = b + 16;
    float v[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int q = ((j & 1) ? (qs[l + e] >> 4) : (qs[l + e] & 0xF)) | (((qh[l + e] >> j) & 1) << 4);
      v[e] = d1 * static_cast<float>(q) - m1;  // ggml dequantize_row_q5_K
    }
    o[p] = __floats2half2_rn(v[0], v[1]);
  }
}

namespace ds41_dense {

cudaError_t launch_q5k_rows(const uint8_t* table, int64_t row_bytes, int64_t rows, const int64_t* ids, int64_t first,
                            int T, int cols, __half* out, cudaStream_t stream) {
  const int threads = 256;
  const dim3 grid((cols / 2 + threads - 1) / threads, T);
  q5k_rows_kernel<<<grid, threads, 0, stream>>>(table, row_bytes, static_cast<int>(rows), ids, first, cols, out);
  return cudaGetLastError();
}

}  // namespace ds41_dense
