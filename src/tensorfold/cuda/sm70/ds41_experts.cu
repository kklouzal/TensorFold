// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1 routed experts of up to 64 decode rows in one launch (SM70, ETP4), TensorFold-owned.
//
//   gate, up = W x (GGUF IQ2_XXS / IQ2_XS / IQ1_M rows by activations in INT8 groups of 32); hidden = swiglu(gate, up)
//   * weight, in such groups; out = D hidden: ds41_decode_moe's prep, gate / up and down (its header has the reference).
//
// What bounds it is the weights' bytes from DRAM (about 8 a clock per SM), so everything else has to fit beside them:
//  * one CTA per SM stages the codebooks once; the CTAs meet when the routes are grouped by expert and x is quantized,
//    and from then on every warp takes tiles of work on its own, of a size that suits five experts as well as sixty;
//  * a warp keeps its activations in registers while it goes down several weight rows, and its partial sums until the
//    end of the tile, where one shuffle a sum adds them up across the lanes;
//  * every lane has its own copy of the codebook entries (16 a table), so 32 lookups take two clocks;
//  * the warp that finishes the last tile of 32 gate / up rows turns them into down's activations, and down's tiles of
//    an expert start when its 18 blocks are in: no launch boundary, and no barrier for all experts, in between.
//
// Sums are FP32 along fixed trees over columns, so a row's result does not depend on the rows beside it. The gate / up
// sums and the activation scales stay FP32 (the reference rounds them to FP16 in between).
#include "ds41_experts_launch.h"

#include <cuda_fp16.h>

namespace ds41_experts {
namespace {

#ifndef DS41_EXPERTS_THREADS
#define DS41_EXPERTS_THREADS kThreads
#endif
constexpr int kLanes = DS41_EXPERTS_THREADS, kWarps = kLanes / 32;  // of a CTA
constexpr int kTileRows = 4, kTilesPerBlock = kBlockRows / kTileRows, kTiles = kRows / kTileRows;  // gate / up
constexpr int kDownTile = 16, kDownItem = 32, kDownItems = kHidden / kDownItem;                      // down rows
#ifndef DS41_EXPERTS_WIDE
#define DS41_EXPERTS_WIDE 2
#endif
constexpr int kWideRoutes = DS41_EXPERTS_WIDE;  // up to so many routes, a step's loads all go out before its arithmetic
constexpr uint32_t kAll = 0xffffffffu;
constexpr int kMagic = 0x4B400000;            // 1.5 * 2^23: an integer added to these bits is that float plus the integer
constexpr float kMagicValue = 12582912.f;

enum : int { kXXS = 16, kXS = 17, kM = 29 };
constexpr int block_bytes(int type) { return type == kXXS ? 66 : type == kXS ? 74 : 56; }
constexpr int down_bytes(int type) { return type == kXXS ? 150 : type == kXS ? 168 : 132; }  // ds41_down_fragments.cuh

// ---- codebooks in shared memory: a 16 KB sign table (the IQ2 types) and 32 KB for each type in use
constexpr int kTableBytes = 32768, kSignBytes = 16384;
template <int G, int D>
struct Shared {
  static constexpr int first = G != kM || D != kM ? kSignBytes : 0;
  static constexpr int bytes = first + (G == D ? 1 : 2) * kTableBytes;
  template <int T>
  static constexpr int table() { return T == G ? first : first + kTableBytes; }
};

template <int T>
__device__ __forceinline__ void stage_table(unsigned char* shared, const uint2* book) {
  uint2* const to = reinterpret_cast<uint2*>(shared);
#pragma unroll
  for (int k = 0; k < 4096 / kLanes; ++k) {
    const int i = k * kLanes + threadIdx.x;
    if constexpr (T == kM) {  // the entry's delta (bit 11) added
      const uint2 e = __ldg(book + (i & 2047));
      const uint32_t delta = i >> 11 ? 0xFEFEFEFFu : 0x01010101u;
      to[i] = make_uint2((e.x + delta) ^ 0x80808080u, (e.y + delta) ^ 0x80808080u);
    } else {
      to[i] = __ldg(book + i / (T == kXXS ? 16 : 8));
    }
  }
}

template <int Offset>
__device__ __forceinline__ uint2 look(const unsigned char* shared, uint32_t at) {
  return *reinterpret_cast<const uint2*>(shared + Offset + at);
}

// A load of what this launch wrote before a fence the reader has seen: an ordinary one, since the memory model excludes
// __ldg's. (DS41_EXPERTS_LDG: a benchmark's variant, to see what that costs.)
template <class V>
__device__ __forceinline__ V fresh(const V* p) {
#ifdef DS41_EXPERTS_LDG
  return __ldg(p);
#else
  return *p;
#endif
}

// ---- 32 weights a lane
struct Weights {
  uint32_t w[8];     // signed bytes
  float s0, s1;      // the scales of the first and the last 16
};
// What a lane loads of them. IQ2: words 0..2 hold the 8 code bytes from byte `shift / 8` on; IQ1_M: word 0 the low
// codes, word 1 the high ones, scale the block's 8 bytes.
struct Raw {
  uint32_t code[3];
  uint2 scale;
};

__device__ __forceinline__ uint32_t negate_where(uint32_t magnitude, uint32_t mask) {
  return (magnitude ^ mask) + (mask & 0x01010101u);
}

__device__ __forceinline__ float half_bits(uint32_t bits) {
  return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}

template <int T, class S>
__device__ __forceinline__ Weights decode(const unsigned char* shared, const Raw& r, int shift, int sub) {
  constexpr int kBook = S::template table<T>();
  Weights v;
  if constexpr (T == kM) {
    const uint32_t low = r.code[0], even = r.code[1] & 0x0F0Fu, odd = r.code[1] >> 4 & 0x0F0Fu;
    const uint32_t a = __byte_perm(low, even, 0x5240), b = __byte_perm(low, odd, 0x5341);  // index = code | high << 8
    const uint2 e0 = look<kBook>(shared, a << 3 & 0x7FF8), e1 = look<kBook>(shared, b << 3 & 0x7FF8);
    const uint2 e2 = look<kBook>(shared, a >> 13 & 0x7FF8), e3 = look<kBook>(shared, b >> 13 & 0x7FF8);
    v.w[0] = e0.x, v.w[1] = e0.y, v.w[2] = e1.x, v.w[3] = e1.y;
    v.w[4] = e2.x, v.w[5] = e2.y, v.w[6] = e3.x, v.w[7] = e3.y;
    const float d = half_bits((r.scale.x >> 12 & 0xF) | (r.scale.x >> 24 & 0xF0) | (r.scale.y >> 4 & 0xF00) |
                              (r.scale.y >> 16 & 0xF000));
    // Group `sub`'s two 3-bit scales: bits 6 * (sub & 1) of halfword sub / 2.
    const uint32_t pair = (sub & 4 ? r.scale.y : r.scale.x) >> ((sub & 2) * 8 + (sub & 1) * 6);
    v.s0 = __fmul_rn(d, float(int(2 * (pair & 7) + 1)));
    v.s1 = __fmul_rn(d, float(int(2 * (pair >> 3 & 7) + 1)));
  } else {
    const uint32_t c0 = __funnelshift_r(r.code[0], r.code[1], shift), c1 = __funnelshift_r(r.code[1], r.code[2], shift);
    const uint32_t copy = (threadIdx.x & 15) * 8, copy8 = (threadIdx.x & 7) * 8;
    uint2 e[4], s[4];
    if constexpr (T == kXXS) {
      e[0] = look<kBook>(shared, (c0 << 7 & 0x7F80) | copy), e[1] = look<kBook>(shared, (c0 >> 1 & 0x7F80) | copy);
      e[2] = look<kBook>(shared, (c0 >> 9 & 0x7F80) | copy), e[3] = look<kBook>(shared, (c0 >> 17 & 0x7F80) | copy);
      s[0] = look<0>(shared, (c1 << 7 & 0x3F80) | copy), s[1] = look<0>(shared, (c1 & 0x3F80) | copy);
      s[2] = look<0>(shared, (c1 >> 7 & 0x3F80) | copy), s[3] = look<0>(shared, (c1 >> 14 & 0x3F80) | copy);
      v.s0 = v.s1 = __fmul_rn(half_bits(r.scale.x), float(int(c1 >> 28) * 2 + 1));
    } else {
      e[0] = look<kBook>(shared, (c0 << 6 & 0x7FC0) | copy8), e[1] = look<kBook>(shared, (c0 >> 10 & 0x7FC0) | copy8);
      e[2] = look<kBook>(shared, (c1 << 6 & 0x7FC0) | copy8), e[3] = look<kBook>(shared, (c1 >> 10 & 0x7FC0) | copy8);
      s[0] = look<0>(shared, (c0 >> 2 & 0x3F80) | copy), s[1] = look<0>(shared, (c0 >> 18 & 0x3F80) | copy);
      s[2] = look<0>(shared, (c1 >> 2 & 0x3F80) | copy), s[3] = look<0>(shared, (c1 >> 18 & 0x3F80) | copy);
      const float d = half_bits(r.scale.x);
      v.s0 = __fmul_rn(d, float(int(r.scale.y & 15) * 2 + 1));
      v.s1 = __fmul_rn(d, float(int(r.scale.y >> 4) * 2 + 1));
    }
#pragma unroll
    for (int o = 0; o < 4; ++o)
      v.w[2 * o] = negate_where(e[o].x, s[o].x), v.w[2 * o + 1] = negate_where(e[o].y, s[o].y);
  }
  return v;
}

struct Active {      // 32 activations of a lane
  uint4 low, high;
  float scale;
};

// sum + the dot of 32 weights with 32 activations. The integer dots are exact (|dot| <= 32 * 43 * 127 < 2^22).
template <int T>
__device__ __forceinline__ float add_dot(float sum, const Weights& v, const Active& x) {
  int a = __dp4a(int(v.w[0]), int(x.low.x), kMagic), b = __dp4a(int(v.w[4]), int(x.high.x), T == kXXS ? 0 : kMagic);
  a = __dp4a(int(v.w[1]), int(x.low.y), a), b = __dp4a(int(v.w[5]), int(x.high.y), b);
  a = __dp4a(int(v.w[2]), int(x.low.z), a), b = __dp4a(int(v.w[6]), int(x.high.z), b);
  a = __dp4a(int(v.w[3]), int(x.low.w), a), b = __dp4a(int(v.w[7]), int(x.high.w), b);
  if constexpr (T == kXXS)
    return __fmaf_rn(__fsub_rn(__int_as_float(a + b), kMagicValue), __fmul_rn(v.s0, x.scale), sum);
  const float first = __fsub_rn(__int_as_float(a), kMagicValue), last = __fsub_rn(__int_as_float(b), kMagicValue);
  return __fmaf_rn(__fmaf_rn(last, v.s1, __fmul_rn(first, v.s0)), x.scale, sum);
}

// ---- gate and up: 4 rows of both, 160 groups, for N routes
// Lanes hold groups 32 step + lane. value[j][2 r + m]: route j, row r, matrix m.
template <int T, class S, int N>
__device__ __forceinline__ void gate_up_sums(const Args& a, const unsigned char* shared, int expert, int row,
                                             const int (&route)[kChunk], float (&out)[kChunk]) {
  constexpr int kBytes = block_bytes(T), kStride = 20 * kBytes, kValues = 2 * kTileRows, kBatch = N > kWideRoutes ? kValues / 2 : kValues;
  const int lane = threadIdx.x & 31, sub = lane & 7, block = lane >> 3;
  const long long at = (static_cast<long long>(expert) * kRows + row) * kStride + block * kBytes;
  const unsigned char* const from[2] = {a.gate + at, a.up + at};
  // The IQ2 codes start 2 bytes into a block: even blocks' are 2 bytes off a word (all blocks are 2 mod 8 bytes long).
  const int shift = T == kM || block & 1 ? 0 : 16;
  const int codes = T == kM ? 4 * sub : 2 + 8 * sub - shift / 8, last = shift ? 8 : 4;
  float sums[N][kValues];
#pragma unroll
  for (int j = 0; j < N; ++j)
#pragma unroll
    for (int k = 0; k < kValues; ++k) sums[j][k] = 0.f;
#pragma unroll 1
  for (int step = 0; step < 5; ++step) {
    Active x[N];
#pragma unroll
    for (int j = 0; j < N; ++j) {
      const int token = route[j] / kPicks, group = 32 * step + lane;
      const uint4* q = a.xq + token * 320 + (group >> 4) * 32 + (group & 15);
      x[j].low = fresh(q), x[j].high = fresh(q + 16);
      x[j].scale = fresh(a.xd + token * 160 + group);
    }
    // Loads go out together, computing starts after them: 8 rows, or twice 4 where the activations need the registers.
#pragma unroll
    for (int part = 0; part < kValues; part += kBatch) {
      Raw raw[kBatch];
#pragma unroll
      for (int i = 0; i < kBatch; ++i) {
        const int k = part + i;
        const unsigned char* const b = from[k & 1] + (k >> 1) * kStride + step * 4 * kBytes;
        const uint32_t* const c = reinterpret_cast<const uint32_t*>(b + codes);
        raw[i].code[0] = __ldg(c);
        if constexpr (T == kM) {
          raw[i].code[1] = __ldg(reinterpret_cast<const unsigned short*>(b + 32 + 2 * sub));
          raw[i].scale = __ldg(reinterpret_cast<const uint2*>(b + 48));
        } else {
          raw[i].code[1] = __ldg(c + 1);
          raw[i].code[2] = __ldg(reinterpret_cast<const uint32_t*>(b + codes + last));
          raw[i].scale.x = __ldg(reinterpret_cast<const unsigned short*>(b));
          if constexpr (T == kXS) raw[i].scale.y = __ldg(b + 66 + sub);
        }
      }
#pragma unroll
      for (int i = 0; i < kBatch; ++i) {
        const Weights v = decode<T, S>(shared, raw[i], shift, sub);
#pragma unroll
        for (int j = 0; j < N; ++j) sums[j][part + i] = add_dot<T>(sums[j][part + i], v, x[j]);
      }
    }
  }
  // Lanes 4 k .. 4 k + 3 end with value k (its bits: lane bits 4, 3, 2).
#pragma unroll
  for (int j = 0; j < N; ++j) {
#pragma unroll
    for (int n = kValues / 2, bit = 16; n; n >>= 1, bit >>= 1) {
      const bool high = lane & bit;
#pragma unroll
      for (int i = 0; i < n; ++i) {
        const float keep = high ? sums[j][i + n] : sums[j][i], send = high ? sums[j][i] : sums[j][i + n];
        sums[j][i] = __fadd_rn(keep, __shfl_xor_sync(kAll, send, bit));
      }
    }
    float s = __fadd_rn(sums[j][0], __shfl_xor_sync(kAll, sums[j][0], 2));
    out[j] = __fadd_rn(s, __shfl_xor_sync(kAll, s, 1));
  }
}

__device__ __forceinline__ float swiglu(float gate, float up, float weight) {
  gate = fminf(gate, 10.f);
  up = fmaxf(fminf(up, 10.f), -10.f);
  return __fmul_rn(__fmul_rn(__fdiv_rn(gate, __fadd_rn(1.f, expf(-gate))), up), weight);
}

// 32 finished gate / up rows of a unit's routes: the hidden values as an INT8 group.
__device__ __forceinline__ void finish_block(const Args& a, const int (&route)[kChunk], int n, int block) {
  const int lane = threadIdx.x & 31;
  for (int j = 0; j < n; ++j) {
    const float* const from = a.projection + (static_cast<long long>(route[j]) * kBlocks + block) * 64 + lane;
    const float value = swiglu(__ldcg(from), __ldcg(from + 32), a.weights[route[j]]);
    float most = fabsf(value);
#pragma unroll
    for (int bit = 16; bit; bit >>= 1) most = fmaxf(most, __shfl_xor_sync(kAll, most, bit));
    const float d = most / 127.f;
    const int at = route[j] * kDownGroups + block;
    reinterpret_cast<signed char*>(a.down_q + 2 * at)[lane] =
        static_cast<signed char>(most == 0.f ? 0 : __float2int_rn(value / d));
    if (lane == 0) a.down_d[route[j] * kScaleStride + block] = __fmul_rn(d, 0.125f);
  }
}

template <int T, class S>
__device__ __forceinline__ void gate_up_tile(const Args& a, const unsigned char* shared, int unit, int tile) {
  const int lane = threadIdx.x & 31, row = tile * kTileRows;
  const int expert = a.units[unit], first = a.units[kMaxRoutes + unit], n = a.units[2 * kMaxRoutes + unit];
  int route[kChunk];
#pragma unroll
  for (int j = 0; j < kChunk; ++j) route[j] = a.order[first + min(j, n - 1)];
  float sums[kChunk];
  if (n == 1) gate_up_sums<T, S, 1>(a, shared, expert, row, route, sums);
  else if (n == 2) gate_up_sums<T, S, 2>(a, shared, expert, row, route, sums);
  else if (n == 3) gate_up_sums<T, S, 3>(a, shared, expert, row, route, sums);
  else gate_up_sums<T, S, 4>(a, shared, expert, row, route, sums);
  const int block = row / kBlockRows, value = lane >> 2;
  if ((lane & 3) == 0)
#pragma unroll
    for (int j = 0; j < kChunk; ++j)
      if (j < n)
        a.projection[(static_cast<long long>(route[j]) * kBlocks + block) * 64 + (value & 1) * 32 + row % kBlockRows +
                     (value >> 1)] = sums[j];
  __threadfence();
  int last = 0;
  if (lane == 0) last = (atomicAdd(a.tiles + unit * kBlocks + block, 1u) & (kTilesPerBlock - 1)) == kTilesPerBlock - 1;
  if (!__shfl_sync(kAll, last, 0)) return;
  __threadfence();
  finish_block(a, route, n, block);
  __threadfence();
  if (lane == 0) atomicAdd(a.done + unit, 1);
}

// ---- down: 16 rows of 18 groups, for N routes
// Steps 0..7: lanes 0..15 have row 2 step, 16..31 row 2 step + 1, a group each; step 8: the last two groups of all rows.
template <int T>
__device__ __forceinline__ Raw load_down(const unsigned char* row, int codes, int group, int block) {
  Raw r;
  const uint32_t* const c = reinterpret_cast<const uint32_t*>(row + codes);
  r.code[0] = __ldg(c);
  if constexpr (T == kM) {
    r.code[1] = __ldg(reinterpret_cast<const unsigned short*>(row + 96 + 2 * group));
    r.scale.x = __ldg(reinterpret_cast<const uint32_t*>(row + 8 * block));
    r.scale.y = __ldg(reinterpret_cast<const uint32_t*>(row + 8 * block + 4));
  } else {
    r.code[1] = __ldg(c + 1);
    if constexpr (T == kXXS) r.code[2] = __ldg(c + 2);
    r.scale.x = __ldg(reinterpret_cast<const unsigned short*>(row + 144 + 2 * block));
    if constexpr (T == kXS) r.scale.y = __ldg(row + 150 + group);
  }
  return r;
}

__device__ __forceinline__ Active load_active(const Args& a, int route, int group) {
  const uint4* const q = a.down_q + 2 * (route * kDownGroups + group);
  return {fresh(q), fresh(q + 1), fresh(a.down_d + route * kScaleStride + group)};
}

template <int T, class S, int N>
__device__ __forceinline__ void down_item(const Args& a, const unsigned char* shared, int expert, int row,
                                          const int (&route)[kChunk]) {
  constexpr int kStride = down_bytes(T), kSteps = kDownTile / 2, kBatch = N > kWideRoutes ? kSteps / 2 : kSteps;
  const int lane = threadIdx.x & 31, side = lane >> 4, group = lane & 15, group2 = 16 + (lane & 1);
  const int step2 = lane >> 1 & 7;  // the step whose row this lane's sum ends with, and whose last groups it computes
  const int source = a.left_groups + group, source2 = a.left_groups + group2;
  // Compact IQ2_XXS rows are 150 bytes: every other one starts 2 bytes off a word.
  const int shift = T == kXXS && side ? 16 : 0, codes = (T == kM ? 24 + 4 * group : 8 * group) - shift / 8;
  const int codes2 = (T == kM ? 24 + 4 * group2 : 8 * group2) - shift / 8;
  const unsigned char* const from =
      a.down + (static_cast<long long>(expert) * kHidden + row + side) * kStride;
  Active x[N];
#pragma unroll
  for (int j = 0; j < N; ++j) x[j] = load_active(a, route[j], group);
#pragma unroll 1
  for (int tile = 0; tile < kDownItem / kDownTile; ++tile) {
    const unsigned char* const rows = from + tile * kDownTile * kStride;
    float sums[N][kSteps];
#pragma unroll
    for (int part = 0; part < kSteps; part += kBatch) {
      Raw raw[kBatch];
#pragma unroll
      for (int i = 0; i < kBatch; ++i)
        raw[i] = load_down<T>(rows + 2 * (part + i) * kStride, codes, group, source >> 3);
#pragma unroll
      for (int i = 0; i < kBatch; ++i) {
        const Weights v = decode<T, S>(shared, raw[i], shift, source & 7);
#pragma unroll
        for (int j = 0; j < N; ++j) sums[j][part + i] = add_dot<T>(0.f, v, x[j]);
      }
    }
    const Raw raw2 = load_down<T>(rows + 2 * step2 * kStride, codes2, group2, source2 >> 3);
    Active y[N];
#pragma unroll
    for (int j = 0; j < N; ++j) y[j] = load_active(a, route[j], group2);
    const Weights v = decode<T, S>(shared, raw2, shift, source2 & 7);
#pragma unroll
    for (int j = 0; j < N; ++j) {
#pragma unroll
      for (int n = kSteps / 2, bit = 8; n; n >>= 1, bit >>= 1) {
        const bool high = lane & bit;
#pragma unroll
        for (int i = 0; i < n; ++i) {
          const float keep = high ? sums[j][i + n] : sums[j][i], send = high ? sums[j][i] : sums[j][i + n];
          sums[j][i] = __fadd_rn(keep, __shfl_xor_sync(kAll, send, bit));
        }
      }
      const float s = add_dot<T>(sums[j][0], v, y[j]), total = __fadd_rn(s, __shfl_xor_sync(kAll, s, 1));
      if ((lane & 1) == 0)
        a.out[static_cast<long long>(route[j]) * kHidden + row + tile * kDownTile + 2 * step2 + side] =
            __float2half_rn(total);
    }
  }
}

template <int T, class S>
__device__ __forceinline__ void down_tiles(const Args& a, const unsigned char* shared, int unit, int item) {
  const int expert = a.units[unit], first = a.units[kMaxRoutes + unit], n = a.units[2 * kMaxRoutes + unit];
  int route[kChunk];
#pragma unroll
  for (int j = 0; j < kChunk; ++j) route[j] = a.order[first + min(j, n - 1)];
  if ((threadIdx.x & 31) == 0)
    while (*static_cast<volatile int*>(a.done + unit) != kBlocks) {
    }
  __threadfence();
  __syncwarp();
  if (n == 1) down_item<T, S, 1>(a, shared, expert, item * kDownItem, route);
  else if (n == 2) down_item<T, S, 2>(a, shared, expert, item * kDownItem, route);
  else if (n == 3) down_item<T, S, 3>(a, shared, expert, item * kDownItem, route);
  else down_item<T, S, 4>(a, shared, expert, item * kDownItem, route);
}

// ---- before the meeting: x as INT8 (512 columns a warp), the plan (CTA 0)
__device__ __forceinline__ void quantize(const Args& a, int task) {
  const int lane = threadIdx.x & 31, row = task / 10, window = task % 10, group = window * 16 + (lane >> 1);
  const uint4* const from = reinterpret_cast<const uint4*>(a.x + static_cast<long long>(row) * kHidden + window * 512 + lane * 16);
  const uint4 v0 = __ldg(from), v1 = __ldg(from + 1);
  const uint32_t pair[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
  float v[16], most = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    v[i] = half_bits(i & 1 ? pair[i / 2] >> 16 : pair[i / 2] & 0xFFFF);
    most = fmaxf(most, fabsf(v[i]));
  }
  most = fmaxf(most, __shfl_xor_sync(kAll, most, 1));
  const float per = most == 0.f ? 0.f : 127.f / most;
  uint32_t bytes[4] = {};
#pragma unroll
  for (int i = 0; i < 16; ++i)
    bytes[i / 4] |= (static_cast<uint32_t>(__float2int_rn(__fmul_rn(v[i], per))) & 0xFF) << (i % 4 * 8);
  a.xq[(row * 10 + window) * 32 + (lane & 1) * 16 + (lane >> 1)] = make_uint4(bytes[0], bytes[1], bytes[2], bytes[3]);
  if ((lane & 1) == 0) a.xd[row * 160 + group] = __fmul_rn(most / 127.f, 0.125f);
}

struct PlanSpace {
  int routes[kMaxExperts], first[kMaxExperts], warp_routes[kWarps], warp_units[kWarps];
};
static_assert(kLanes >= kMaxExperts && kLanes >= kMaxRoutes && sizeof(PlanSpace) <= kTableBytes, "one CTA plans");

// The routes by expert, in units of up to kChunk; experts ascend. (A route's result does not depend on its place.)
__device__ __forceinline__ void plan(const Args& a, PlanSpace* s) {
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  if (t < kMaxExperts) s->routes[t] = 0;
  __syncthreads();
  int expert = -1, slot = 0;
  if (t < a.tokens * kPicks && a.weights[t] != 0.f) {
    expert = a.ids[t];
    if (expert < 0 || expert >= a.experts) asm volatile("trap;");
    slot = atomicAdd(s->routes + expert, 1);
  }
  __syncthreads();
  const int mine = t < kMaxExperts ? s->routes[t] : 0, pieces = (mine + kChunk - 1) / kChunk;
  int routes = mine, units = pieces;
#pragma unroll
  for (int k = 1; k < 32; k <<= 1) {
    const int r = __shfl_up_sync(kAll, routes, k), u = __shfl_up_sync(kAll, units, k);
    if (lane >= k) routes += r, units += u;
  }
  if (lane == 31) s->warp_routes[warp] = routes, s->warp_units[warp] = units;
  __syncthreads();
#pragma unroll
  for (int w = 0; w < kWarps; ++w)
    if (w < warp) routes += s->warp_routes[w], units += s->warp_units[w];
  const int first = routes - mine;
  if (t < kMaxExperts) s->first[t] = first;
  for (int k = 0; k < pieces; ++k) {
    const int u = units - pieces + k;
    a.units[u] = t;
    a.units[kMaxRoutes + u] = first + k * kChunk;
    a.units[2 * kMaxRoutes + u] = min(kChunk, mine - k * kChunk);
    a.done[u] = 0;
  }
  if (t == kLanes - 1) a.count[0] = units, a.count[1] = a.count[2] = 0;
  __syncthreads();
  if (expert >= 0) a.order[s->first[expert] + slot] = t;
}

// All CTAs' stores before it are visible to every CTA after it. A launch adds kTurn in all, so the word needs no reset.
constexpr unsigned long long kTurn = 1024;
__device__ __forceinline__ void meet(uint64_t* word) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    const unsigned long long before = atomicAdd(reinterpret_cast<unsigned long long*>(word),
                                                blockIdx.x == 0 ? kTurn - (gridDim.x - 1) : 1ull);
    const unsigned long long all = (before / kTurn + 1) * kTurn;
    while (*reinterpret_cast<volatile unsigned long long*>(word) < all) {
    }
    __threadfence();
  }
  __syncthreads();
}

template <class S, int G, int D>
__device__ __forceinline__ void stage(const Args& a, unsigned char* shared) {
  if constexpr (S::first != 0) {
    uint2* const to = reinterpret_cast<uint2*>(shared);
    for (int i = threadIdx.x; i < 2048; i += kLanes) to[i] = __ldg(a.signs + (i >> 4));
  }
  stage_table<G>(shared + S::template table<G>(), a.gate_book);
  if constexpr (G != D) stage_table<D>(shared + S::template table<D>(), a.down_book);
}

// The next piece of work: a launch's warps start with one each, the rest goes to whoever is free.
__device__ __forceinline__ int next(int32_t* tickets, int warps) {
  int t = 0;
  if ((threadIdx.x & 31) == 0) t = atomicAdd(tickets, 1);
  return warps + __shfl_sync(kAll, t, 0);
}

template <int G, int D>
__global__ __launch_bounds__(kLanes, 1) void experts(Args a) {
  using S = Shared<G, D>;
  extern __shared__ __align__(16) unsigned char shared[];
  const int warps = gridDim.x * kWarps, me = blockIdx.x * kWarps + (threadIdx.x >> 5);
  if (blockIdx.x == 0) {
    plan(a, reinterpret_cast<PlanSpace*>(shared));
  } else {  // a task a CTA before a second for any
    stage<S, G, D>(a, shared);
#pragma unroll 1
    for (int task = blockIdx.x - 1 + (threadIdx.x >> 5) * (gridDim.x - 1); task < a.tokens * 10;
         task += (gridDim.x - 1) * kWarps)
      quantize(a, task);
  }
  meet(a.word);
  if (blockIdx.x == 0) {
    stage<S, G, D>(a, shared);
    __syncthreads();
  }
  const int units = a.count[0];
#pragma unroll 1
  for (int t = me; t < units * kTiles; t = next(a.count + 1, warps)) gate_up_tile<G, S>(a, shared, t / kTiles, t % kTiles);
#pragma unroll 1
  for (int t = me; t < units * kDownItems; t = next(a.count + 2, warps))
    down_tiles<D, S>(a, shared, t / kDownItems, t % kDownItems);
}

int sms() {
  static const int n = [] {
    int device = 0, value = 80;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&value, cudaDevAttrMultiProcessorCount, device);
    return value;
  }();
  return n;
}

// f(kernel, shared bytes) of the pair's instantiation; an unknown type is an error.
template <int G, class F>
cudaError_t with_down(int down_type, F f) {
  switch (down_type) {
    case kXXS: return f(experts<G, kXXS>, Shared<G, kXXS>::bytes);
    case kXS: return f(experts<G, kXS>, Shared<G, kXS>::bytes);
    case kM: return f(experts<G, kM>, Shared<G, kM>::bytes);
  }
  return cudaErrorInvalidValue;
}
template <class F>
cudaError_t with_kernel(int gate_type, int down_type, F f) {
  switch (gate_type) {
    case kXXS: return with_down<kXXS>(down_type, f);
    case kXS: return with_down<kXS>(down_type, f);
    case kM: return with_down<kM>(down_type, f);
  }
  return cudaErrorInvalidValue;
}

}  // namespace

cudaError_t prepare() {
  for (int g : {kXXS, kXS, kM})
    for (int d : {kXXS, kXS, kM}) {
      const cudaError_t e = with_kernel(g, d, [](auto kernel, int bytes) {
        return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
      });
      if (e != cudaSuccess) return e;
    }
  return cudaSuccess;
}

cudaError_t launch(const Args& a, int gate_type, int down_type, cudaStream_t stream) {
  return with_kernel(gate_type, down_type, [&](auto kernel, int bytes) {
    kernel<<<sms(), kLanes, bytes, stream>>>(a);
    return cudaGetLastError();
  });
}

}  // namespace ds41_experts
