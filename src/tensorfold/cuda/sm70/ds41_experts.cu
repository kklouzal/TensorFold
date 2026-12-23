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
//  * the lookups share the SM's memory pipe with every load: an entry is 4 bytes for 8 weights, a nibble each, of which a byte
//    permute makes the weights; with a copy for each lane (IQ2_XXS and the signs) 32 lookups take one clock;
//  * the warp that finishes the last tile of 32 gate / up rows turns them into down's activations, and down's tiles of
//    an expert start when its 18 blocks are in: no launch boundary, and no barrier for all experts, in between.
//
// Sums are FP32 along fixed trees over columns, so a row's result does not depend on the rows beside it. The gate / up
// sums and the activation scales stay FP32 (the reference rounds them to FP16 in between).
#include "ds41_experts_launch.h"
#include "ds41_expert_planes.cuh"
#include "ds41_meeting.cuh"

#include <cuda_fp16.h>

namespace ds41_experts {
namespace {

constexpr int kWarps = kThreads / 32;  // of a CTA
constexpr int kTileRows = 4, kTilesPerBlock = kBlockRows / kTileRows, kTiles = kRows / kTileRows;  // gate / up
constexpr int kDownTile = 16, kDownItem = 32, kDownItems = kHidden / kDownItem;                      // down rows
constexpr uint32_t kAll = 0xffffffffu;
#ifndef TF_AHEAD
#define TF_AHEAD 1
#endif
constexpr int kAheadRoutes = TF_AHEAD;
constexpr int kMagic = 0x4B400000;            // 1.5 * 2^23: an integer added to these bits is that float plus the integer
constexpr float kMagicValue = 12582912.f;

enum : int { kXXS = 16, kXS = 17, kM = 29 };

// The banks' order (ds41_expert_planes.cuh). Its loads here: 16 bytes a lane l of the step's (gate, up) or tile's (down) planes.
using tensorfold::ds41_planes::DownPlanes;
using tensorfold::ds41_planes::GateUpPlanes;
using tensorfold::ds41_planes::kCodeStride;
static_assert(GateUpPlanes<kM>::kTileRows == kTileRows && DownPlanes<kM>::kTileRows == kDownTile);

__device__ __forceinline__ uint32_t word(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
__device__ __forceinline__ uint32_t word(const uint2& v, int i) { return i == 0 ? v.x : v.y; }

// ---- codebooks in shared memory: 8 weights a word, a nibble each. Bits 0 and 1 are the value and bit 2 the sign (IQ2) or
// the delta's sign (IQ1_M): the number of a byte in two words of the type's values.
constexpr int kSignBytes = 16384;                                         // 128 entries, 32 copies
constexpr int table_bytes(int type) { return type == kM ? 16384 : 32768; }  // 4096; IQ2_XXS 256 and 32 copies, IQ2_XS 512 and 16
template <int G, int D>
struct Shared {
  static constexpr int first = G != kM || D != kM ? kSignBytes : 0;
  static constexpr int bytes = first + table_bytes(G) + (G == D ? 0 : table_bytes(D));
  template <int T>
  static constexpr int table() { return T == G ? first : first + table_bytes(G); }
};

// The low nibbles of 8 bytes, bits 4 k .. 4 k + 3 byte k's.
__device__ __forceinline__ uint32_t nibbles(uint2 bytes) {
  const auto half = [](uint32_t v) {
    v &= 0x0F0F0F0Fu;
    v = (v | v >> 4) & 0x00FF00FFu;
    return (v | v >> 8) & 0xFFFFu;
  };
  return half(bytes.x) | half(bytes.y) << 16;
}

// Entry i of the type's table: its book has the magnitudes 8, 25 and 43 or, of IQ1_M, 128 - 8, 128 and 128 + 8.
template <int T>
__device__ __forceinline__ uint32_t entry_of(const uint2* book, int i) {
  const uint2 e = __ldg(book + (T == kM ? i & 2047 : i));
  if constexpr (T == kM) return nibbles(make_uint2(e.x >> 3 & 0x03030303u, e.y >> 3 & 0x03030303u)) | (i >> 11 ? 0x44444444u : 0u);
  else return nibbles(make_uint2(e.x >> 4, e.y >> 4));
}

// Bytes of low, high (numbers 0 .. 7) by the selector's four low nibbles, whose bit 3 must be 0 (it would fill the byte with
// its sign): __byte_perm masks the selector, an instruction.
__device__ __forceinline__ uint32_t bytes_by_nibble(uint32_t low, uint32_t high, uint32_t selector) {
  uint32_t v;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(v) : "r"(low), "r"(high), "r"(selector));
  return v;
}

// The 8 weights of an entry (IQ2: or'ed with its signs) as bytes. IQ1_M's are its value and the entry's delta, 1 or -1.
template <int T>
__device__ __forceinline__ void weights_of(uint32_t entry, uint32_t& low, uint32_t& high) {
  constexpr auto bytes = [](int a, int b, int c, int d) {
    return uint32_t(a & 255) | uint32_t(b & 255) << 8 | uint32_t(c & 255) << 16 | uint32_t(d & 255) << 24;
  };
  constexpr uint32_t plain = T == kM ? bytes(1, 9, 0, -7) : bytes(8, 25, 43, 0);
  constexpr uint32_t other = T == kM ? bytes(-1, 7, 0, -9) : bytes(-8, -25, -43, 0);
  low = bytes_by_nibble(plain, other, entry), high = bytes_by_nibble(plain, other, entry >> 16);
}

// ENTRIES words with COPIES of each side by side. All loads before the first store: one after the other they take 4 us.
template <int ENTRIES, int COPIES, class F>
__device__ __forceinline__ void stage_words(unsigned char* shared, F entry) {
  constexpr int kStores = ENTRIES * COPIES / 4, kRounds = (kStores + kThreads - 1) / kThreads;  // the last may be a part of one
  uint4 v[kRounds];
#pragma unroll
  for (int k = 0; k < kRounds; ++k) {
    const int i = min(k * kThreads + int(threadIdx.x), kStores - 1);
    if constexpr (COPIES == 1) {
      v[k] = make_uint4(entry(4 * i), entry(4 * i + 1), entry(4 * i + 2), entry(4 * i + 3));
    } else {
      const uint32_t e = entry(i / (COPIES / 4));
      v[k] = make_uint4(e, e, e, e);
    }
  }
#pragma unroll
  for (int k = 0; k < kRounds; ++k)
    if (k * kThreads + int(threadIdx.x) < kStores) reinterpret_cast<uint4*>(shared)[k * kThreads + threadIdx.x] = v[k];
}

template <int T>
__device__ __forceinline__ void stage_table(unsigned char* shared, const uint2* book) {
  constexpr int kEntries = T == kXXS ? 256 : T == kXS ? 512 : 4096;
  stage_words<kEntries, table_bytes(T) / 4 / kEntries>(shared, [=](int i) { return entry_of<T>(book, i); });
}

template <int Offset>
__device__ __forceinline__ uint32_t look(const unsigned char* shared, uint32_t at) {
  return *reinterpret_cast<const uint32_t*>(shared + Offset + at);
}

// A load of what this launch wrote before a meeting or a release that the reader has acquired: an ordinary one, since the
// memory model excludes __ldg's.
template <class V>
__device__ __forceinline__ V fresh(const V* p) {
  return *p;
}

// __ldcs, __stcs: ds41_meeting.cuh.

// ---- 32 weights a lane
struct Weights {
  uint32_t w[8];     // signed bytes
  float d;           // the scale: of all 32 (IQ2_XXS), else of k0 times the first 16 and k1 times the last 16
  int k0, k1;
};
// What they are made of. IQ2: codes c0, c1 (8 bytes); the scale is a half of `pair`; IQ2_XS: the group's scale byte is `fine`'s
// number `at`. IQ1_M: c0 the low codes, a half of c1 the high ones, `block` the block's scales. `upper`: which half.
struct Raw {
  uint32_t c0, c1, pair, fine;
  uint2 block;
  bool upper;
  int at;
};

// The FP16 number in the upper or lower half of a word.
__device__ __forceinline__ float half_of(uint32_t bits, bool upper) {
  __half2 pair;
  memcpy(&pair, &bits, 4);
  return upper ? __high2float(pair) : __low2float(pair);
}
__device__ __forceinline__ float half_bits(uint32_t bits) { return half_of(bits, false); }

// A lane's copy of a table entry, as a byte offset. They come through a shuffle for the assembler not to know their
// bits: it would keep the thread index instead and mask it again in every lookup, an instruction each. And a 1 it does not
// know: (x & constant) | 1 is one instruction with it and two with a second constant.
struct Lane {
  uint32_t of32, of16;  // 32 and 16 copies
  uint32_t one;
};
__device__ __forceinline__ Lane lane_constants(const Args& a) {
  const int lane = threadIdx.x & 31;
  return {__shfl_sync(kAll, (threadIdx.x & 31) * 4, lane), __shfl_sync(kAll, (threadIdx.x & 15) * 4, lane),
          static_cast<uint32_t>(min(a.tokens, 1))};
}

template <int T, class S>
__device__ __forceinline__ Weights decode(const unsigned char* shared, const Lane& own, const Raw& r, int sub) {
  constexpr int kBook = S::template table<T>();
  Weights v;
  if constexpr (T == kM) {
    // The entries' indices, code | high << 8: a byte of `low`, one of the halfword's nibbles and its two zero bytes.
    const uint32_t mask = r.upper ? 0x0F0F0000u : 0x0F0Fu, low = r.c0, even = r.c1 & mask, odd = r.c1 >> 4 & mask;
    const uint32_t* const book = reinterpret_cast<const uint32_t*>(shared + kBook);
    const uint32_t e[4] = {book[__byte_perm(low, even, r.upper ? 0x4460 : 0x7740)], book[__byte_perm(low, odd, r.upper ? 0x4461 : 0x7741)],
                           book[__byte_perm(low, even, r.upper ? 0x4472 : 0x7752)], book[__byte_perm(low, odd, r.upper ? 0x4473 : 0x7753)]};
#pragma unroll
    for (int o = 0; o < 4; ++o) weights_of<T>(e[o], v.w[2 * o], v.w[2 * o + 1]);
    // The block's 8 bytes: its FP16 scale, then the 3-bit scales of its 16 half groups. Group `sub`'s two, bits 16 + 6 sub on,
    // go to bits 1 .. 6: k = 2 scale + 1.
    v.d = half_of(r.block.x, false);
    const uint32_t pair = __funnelshift_r(sub >= 3 ? r.block.y : r.block.x, r.block.y, 15 + 6 * sub);
    v.k0 = (pair & 0xE) | own.one;
    v.k1 = (pair >> 3 & 0xE) | own.one;
  } else {
    const uint32_t c0 = r.c0, c1 = r.c1;
    const float scale = half_of(r.pair, r.upper);
    const uint32_t copy = own.of32, copy16 = own.of16;
    uint32_t e[4], s[4];
    if constexpr (T == kXXS) {
      e[0] = look<kBook>(shared, (c0 << 7 & 0x7F80) | copy), e[1] = look<kBook>(shared, (c0 >> 1 & 0x7F80) | copy);
      e[2] = look<kBook>(shared, (c0 >> 9 & 0x7F80) | copy), e[3] = look<kBook>(shared, (c0 >> 17 & 0x7F80) | copy);
      s[0] = look<0>(shared, (c1 << 7 & 0x3F80) | copy), s[1] = look<0>(shared, (c1 & 0x3F80) | copy);
      s[2] = look<0>(shared, (c1 >> 7 & 0x3F80) | copy), s[3] = look<0>(shared, (c1 >> 14 & 0x3F80) | copy);
      v.d = __fmul_rn(scale, float(int(c1 >> 28) * 2 + 1));
    } else {
      e[0] = look<kBook>(shared, (c0 << 6 & 0x7FC0) | copy16), e[1] = look<kBook>(shared, (c0 >> 10 & 0x7FC0) | copy16);
      e[2] = look<kBook>(shared, (c1 << 6 & 0x7FC0) | copy16), e[3] = look<kBook>(shared, (c1 >> 10 & 0x7FC0) | copy16);
      s[0] = look<0>(shared, (c0 >> 2 & 0x3F80) | copy), s[1] = look<0>(shared, (c0 >> 18 & 0x3F80) | copy);
      s[2] = look<0>(shared, (c1 >> 2 & 0x3F80) | copy), s[3] = look<0>(shared, (c1 >> 18 & 0x3F80) | copy);
      v.d = scale;
      v.k0 = ((r.at ? r.fine >> (8 * r.at - 1) : r.fine << 1) & 0x1E) | own.one;
      v.k1 = (r.fine >> (8 * r.at + 3) & 0x1E) | own.one;
    }
#pragma unroll
    for (int o = 0; o < 4; ++o) weights_of<T>(e[o] | s[o], v.w[2 * o], v.w[2 * o + 1]);
  }
  return v;
}

struct Active {      // 32 activations of a lane
  uint4 low, high;
  float scale;
};

// sum + the dot of 32 weights with 32 activations. The integer part is exact: half a dot is at most 16 * 44 * 127 in size,
// so all 32 stay below 2^22 (kMagic's reach) by themselves and with IQ1_M's factors (at most 15), below 2^23 with
// IQ2_XS's (at most 31).
__device__ __forceinline__ int dot16(const uint32_t* w, const uint4& x, int sum) {
  sum = __dp4a(int(w[0]), int(x.x), sum);
  sum = __dp4a(int(w[1]), int(x.y), sum);
  sum = __dp4a(int(w[2]), int(x.z), sum);
  return __dp4a(int(w[3]), int(x.w), sum);
}

template <int T>
__device__ __forceinline__ float add_dot(float sum, const Weights& v, const Active& x) {
  const int a = dot16(v.w, x.low, T == kXXS ? kMagic : 0), b = dot16(v.w + 4, x.high, T == kXXS ? a : 0);
  float dot;
  if constexpr (T == kXXS) dot = __fsub_rn(__int_as_float(b), kMagicValue);
  else if constexpr (T == kM) dot = __fsub_rn(__int_as_float(a * v.k0 + (b * v.k1 + kMagic)), kMagicValue);
  else dot = float(a * v.k0 + b * v.k1);
  return __fmaf_rn(dot, __fmul_rn(v.d, x.scale), sum);
}

// ---- gate and up: 4 rows of both, 160 groups, for N routes
// Lanes hold groups 32 step + lane. value[j][2 r + m]: route j, row r, matrix m.
template <int T, class S, int N>
__device__ __forceinline__ void gate_up_sums(const Args& a, const unsigned char* shared, int expert, int row,
                                             const int (&route)[kChunk], float (&out)[kChunk]) {
  using P = GateUpPlanes<T>;
  constexpr int kValues = 2 * kTileRows, kLoads = T == kM ? 1 : 2;
  const int lane = threadIdx.x & 31, sub = lane & 7, block = lane >> 3, step0 = row / kTileRows * 5;
  const Lane own = lane_constants(a);
  const unsigned char *codes[2], *second[2], *scales[2];
#pragma unroll
  for (int m = 0; m < 2; ++m) {
    const unsigned char* const b = (m ? a.up : a.gate) + expert * P::at(P::kPlanes, kTiles);
    codes[m] = b + step0 * P::codes + lane * kCodeStride;
    second[m] = b + P::at(P::kSecond, kTiles) + step0 * P::second + lane * (P::second / 32);
    scales[m] = b + P::at(P::kScales, kTiles) + step0 * P::scales + block * (P::scales / 4);
  }
  const uint4* q[N];
  const float* d[N];
#pragma unroll
  for (int j = 0; j < N; ++j) {
    const int token = route[j] / kPicks;
    q[j] = a.xq + token * 320 + (lane >> 4) * 32 + (lane & 15);
    d[j] = a.xd + token * 160 + lane;
  }
  float sums[N][kValues];
#pragma unroll
  for (int j = 0; j < N; ++j)
#pragma unroll
    for (int k = 0; k < kValues; ++k) sums[j][k] = 0.f;
  // A step's loads go out together. With few routes, when the weights bound the launch, there are two steps' registers: one
  // step is on its way while the other is computed. With more routes there is no room for that.
  constexpr bool kAhead = N <= kAheadRoutes;
  struct Step {
    Active x[N];
    uint4 code[2][kLoads], wide[2][2];
    uint2 more[2], scale[2];
  };
  const auto load = [&](Step& s, int step) {
#pragma unroll
    for (int j = 0; j < N; ++j)
      s.x[j].low = fresh(q[j] + 64 * step), s.x[j].high = fresh(q[j] + 64 * step + 16), s.x[j].scale = fresh(d[j] + 32 * step);
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const unsigned char *const c = codes[m] + step * P::codes, *const f = second[m] + step * P::second, *const e = scales[m] + step * P::scales;
#pragma unroll
      for (int i = 0; i < kLoads; ++i) s.code[m][i] = __ldcs(reinterpret_cast<const uint4*>(c + 512 * i));
      if constexpr (T == kM) {
        s.more[m] = __ldcs(reinterpret_cast<const uint2*>(f));
        s.wide[m][0] = __ldcs(reinterpret_cast<const uint4*>(e));
        s.wide[m][1] = __ldcs(reinterpret_cast<const uint4*>(e) + 1);
      } else {
        s.scale[m] = __ldcs(reinterpret_cast<const uint2*>(e));
        if constexpr (T == kXS) s.more[m].x = __ldcs(reinterpret_cast<const uint32_t*>(f));
      }
    }
  };
  const auto compute = [&](const Step& s) {
    const auto& [x, code, wide, more, scale] = s;
#pragma unroll
    for (int i = 0; i < kValues; ++i) {
      const int m = i & 1, r = i >> 1;
      Raw raw;
      raw.upper = r & 1, raw.at = r;
      if constexpr (T == kM) {
        const uint4& both = wide[m][r >> 1];
        raw.c0 = word(code[m][0], r), raw.c1 = word(more[m], r >> 1);
        raw.block = r & 1 ? make_uint2(both.z, both.w) : make_uint2(both.x, both.y);
      } else {
        const uint4& both = code[m][r >> 1];
        raw.c0 = r & 1 ? both.z : both.x, raw.c1 = r & 1 ? both.w : both.y;
        raw.pair = word(scale[m], r >> 1), raw.fine = more[m].x;
      }
      const Weights v = decode<T, S>(shared, own, raw, sub);
#pragma unroll
      for (int j = 0; j < N; ++j) sums[j][i] = add_dot<T>(sums[j][i], v, x[j]);
    }
  };
  Step even;
  load(even, 0);
  if constexpr (kAhead) {
    Step odd;
    load(odd, 1);
#pragma unroll 1
    for (int step = 2;; step += 2) {
      compute(even);
      if (step > 4) break;
      load(even, step);
      compute(odd);
      if (step < 4) load(odd, step + 1);
    }
  } else {
#pragma unroll 1
    for (int step = 1;; ++step) {
      compute(even);
      if (step > 4) break;
      load(even, step);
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
    const float value = swiglu(__ldcs(from), __ldcs(from + 32), a.weights[route[j]]);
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
        __stcs(a.projection + (static_cast<long long>(route[j]) * kBlocks + block) * 64 + (value & 1) * 32 +
                   row % kBlockRows + (value >> 1), sums[j]);
  __syncwarp();  // every lane has stored before lane 0 counts the tile
  int last = 0;
  if (lane == 0)
    last = (ds41_meeting::add_acq_rel(a.tiles + unit * kBlocks + block, 1u) & (kTilesPerBlock - 1)) == kTilesPerBlock - 1;
  __syncwarp();
  if (!__shfl_sync(kAll, last, 0)) return;
  finish_block(a, route, n, block);
  __syncwarp();
  if (lane == 0) ds41_meeting::add_release(a.done + unit, 1u);
}

// ---- down: 16 rows of 18 groups, for N routes
// Steps 0..7: lanes 0..15 have row 2 step, 16..31 row 2 step + 1, a group each; step 8: the last two groups of all rows.
__device__ __forceinline__ Active load_active(const Args& a, int route, int group) {
  const uint4* const q = a.down_q + 2 * (route * kDownGroups + group);
  return {fresh(q), fresh(q + 1), fresh(a.down_d + route * kScaleStride + group)};
}

template <int T, class S, int N>
__device__ __forceinline__ void down_item(const Args& a, const unsigned char* shared, int expert, int row,
                                          const int (&route)[kChunk]) {
  using P = DownPlanes<T>;
  constexpr int kSteps = kDownTile / 2, kLoads = P::codes / 512, kScaleBytes = P::scales / 48;
  const int lane = threadIdx.x & 31, side = lane >> 4, group = lane & 15, group2 = 16 + (lane & 1);
  const Lane own = lane_constants(a);
  const int step2 = lane >> 1 & 7;  // the step whose row this lane's sum ends with, and whose last groups it computes
  const int source = a.left_groups + group, source2 = a.left_groups + group2;
  const unsigned char* const bank = a.down + expert * P::at(P::kPlanes, P::kTiles);
  constexpr bool kAhead = N <= kAheadRoutes;  // both tiles' weights are asked for at once, see gate_up_sums
  Active x[N], y[N];
#pragma unroll
  for (int j = 0; j < N; ++j) {
    x[j] = load_active(a, route[j], group);
    if constexpr (kAhead) y[j] = load_active(a, route[j], group2);
  }
  struct Tile {
    uint4 code[kLoads], wide[4], halves;
    uint2 bytes;
    Raw last;  // of the last groups
  };
  const auto load = [&](Tile& t, int tile) {
    auto& [code, wide, halves, bytes, last] = t;
    const int at = row / kDownTile + tile;
    const unsigned char* const scales = bank + P::at(P::kScales, P::kTiles) + at * P::scales + side * (P::scales / 2);
#pragma unroll
    for (int i = 0; i < kLoads; ++i) code[i] = __ldcs(reinterpret_cast<const uint4*>(bank + at * P::codes + lane * kCodeStride) + 32 * i);
    const uint4* const own_scales = reinterpret_cast<const uint4*>(scales + (source >> 3) * 8 * kScaleBytes);
    const unsigned char* const seconds = bank + P::at(P::kSecond, P::kTiles) + at * P::second + lane * (P::second / 32);
    if constexpr (T == kM) {
      halves = __ldcs(reinterpret_cast<const uint4*>(seconds));
#pragma unroll
      for (int i = 0; i < 4; ++i) wide[i] = __ldcs(own_scales + i);
    } else {
      halves = __ldcs(own_scales);
      if constexpr (T == kXS) bytes = __ldcs(reinterpret_cast<const uint2*>(seconds));
    }
    last.upper = false, last.at = 0;
    const unsigned char* const last_codes = bank + P::at(P::kLast, P::kTiles) + at * P::last + lane * (P::last / 32);
    const unsigned char* const last_second = bank + P::at(P::kLastSecond, P::kTiles) + at * P::last_second + lane * (P::last_second / 32);
    const unsigned char* const last_scale = scales + ((source2 >> 3) * 8 + step2) * kScaleBytes;
    if constexpr (T == kM) {
      last.c0 = __ldcs(reinterpret_cast<const uint32_t*>(last_codes));
      last.c1 = __ldcs(reinterpret_cast<const unsigned short*>(last_second));
      last.block = __ldcs(reinterpret_cast<const uint2*>(last_scale));
    } else {
      const uint2 c = __ldcs(reinterpret_cast<const uint2*>(last_codes));
      last.c0 = c.x, last.c1 = c.y;
      last.pair = __ldcs(reinterpret_cast<const unsigned short*>(last_scale));
      if constexpr (T == kXS) last.fine = __ldcs(last_second);
    }
  };
  const auto compute = [&](const Tile& t, int tile) {
    const auto& [code, wide, halves, bytes, last] = t;
    float sums[N][kSteps];
#pragma unroll
    for (int i = 0; i < kSteps; ++i) {
      Raw raw;
      raw.upper = i & 1, raw.at = i & 3;
      if constexpr (T == kM) {
        const uint4& both = wide[i >> 1];
        raw.c0 = word(code[i >> 2], i & 3), raw.c1 = word(halves, i >> 1);
        raw.block = i & 1 ? make_uint2(both.z, both.w) : make_uint2(both.x, both.y);
      } else {
        const uint4& both = code[i >> 1];
        raw.c0 = i & 1 ? both.z : both.x, raw.c1 = i & 1 ? both.w : both.y;
        raw.pair = word(halves, i >> 1), raw.fine = word(bytes, i >> 2);
      }
      const Weights v = decode<T, S>(shared, own, raw, source & 7);
#pragma unroll
      for (int j = 0; j < N; ++j) sums[j][i] = add_dot<T>(0.f, v, x[j]);
    }
    if constexpr (!kAhead)
#pragma unroll
      for (int j = 0; j < N; ++j) y[j] = load_active(a, route[j], group2);
    const Weights v = decode<T, S>(shared, own, last, source2 & 7);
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
        __stcs(reinterpret_cast<unsigned short*>(a.out) + static_cast<long long>(route[j]) * kHidden + row +
                   tile * kDownTile + 2 * step2 + side, __half_as_ushort(__float2half_rn(total)));
    }
  };
  static_assert(kDownItem == 2 * kDownTile);
  Tile first;
  load(first, 0);
  if constexpr (kAhead) {
    Tile second;
    load(second, 1);
    compute(first, 0);
    compute(second, 1);
  } else {
#pragma unroll 1
    for (int tile = 0;; ++tile) {
      compute(first, tile);
      if (tile) break;
      load(first, 1);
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
    while (ds41_meeting::load_acquire(a.done + unit) != kBlocks) {
    }
  __syncwarp();
  if (n == 1) down_item<T, S, 1>(a, shared, expert, item * kDownItem, route);
  else if (n == 2) down_item<T, S, 2>(a, shared, expert, item * kDownItem, route);
  else if (n == 3) down_item<T, S, 3>(a, shared, expert, item * kDownItem, route);
  else down_item<T, S, 4>(a, shared, expert, item * kDownItem, route);
}

// ---- before the meeting: x as INT8 (512 columns a warp), the plan (CTA 0)
__device__ __forceinline__ void quantize(const Args& a, int task) {
  const int lane = threadIdx.x & 31, row = task / 10, window = task % 10, group = window * 16 + (lane >> 1);
  const uint4* const from =
      reinterpret_cast<const uint4*>(a.x + static_cast<long long>(row) * kHidden + window * 512 + lane * 16);
  const uint4 v0 = __ldcs(from), v1 = __ldcs(from + 1);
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
static_assert(kThreads >= kMaxExperts && kThreads >= kMaxRoutes && sizeof(PlanSpace) <= table_bytes(kM), "one CTA plans");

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
  if (t == kThreads - 1) a.count[0] = units, a.count[1] = a.count[2] = 0;
  __syncthreads();
  if (expert >= 0) a.order[s->first[expert] + slot] = t;
}

constexpr int kLogWarps = 1280, kLogEntries = 64;
__device__ unsigned long long tick_log[kLogWarps * kLogEntries];
// entry: time << 8 | kind; a warp's first entry is its count
struct Log {
  int warp, n;
  __device__ __forceinline__ void add(int kind) {
    if ((threadIdx.x & 31) == 0 && n < kLogEntries) {
      unsigned long long t;
      asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
      tick_log[warp * kLogEntries + n] = t << 8 | kind;
    }
    ++n;
  }
};

template <class S, int G, int D>
__device__ __forceinline__ void stage(const Args& a, unsigned char* shared) {
  if constexpr (S::first != 0)  // bytes of ones where a weight is negative
    stage_words<128, 32>(shared, [&](int i) {
      const uint2 mask = __ldg(a.signs + i);
      return nibbles(make_uint2(mask.x & 0x04040404u, mask.y & 0x04040404u));
    });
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
__global__ __launch_bounds__(kThreads, 1) void experts(Args a) {
  using S = Shared<G, D>;
  extern __shared__ __align__(16) unsigned char shared[];
  const int warps = gridDim.x * kWarps, me = blockIdx.x * kWarps + (threadIdx.x >> 5);
  Log log{me, 0};
  log.add(1);
  if (blockIdx.x == 0) {
    plan(a, reinterpret_cast<PlanSpace*>(shared));
  } else {  // a task a CTA before a second for any
    stage<S, G, D>(a, shared);
#pragma unroll 1
    for (int task = blockIdx.x - 1 + (threadIdx.x >> 5) * (gridDim.x - 1); task < a.tokens * 10;
         task += (gridDim.x - 1) * kWarps)
      quantize(a, task);
  }
  log.add(2);
  ds41_meeting::meet(a.word);
  log.add(3);
  if (blockIdx.x == 0) {
    stage<S, G, D>(a, shared);
    __syncthreads();
  }
  const int units = a.count[0];
#pragma unroll 1
  for (int t = me; t < units * kTiles; t = next(a.count + 1, warps)) gate_up_tile<G, S>(a, shared, t / kTiles, t % kTiles), log.add(4);
  log.add(5);
#pragma unroll 1
  for (int t = me; t < units * kDownItems; t = next(a.count + 2, warps))
  {
    if ((threadIdx.x & 31) == 0)
      while (ds41_meeting::load_acquire(a.done + t / kDownItems) != kBlocks) {
      }
    __syncwarp();
    log.add(6);
    down_tiles<D, S>(a, shared, t / kDownItems, t % kDownItems);
    log.add(7);
  }
  __syncwarp();
  log.add(8);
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

cudaError_t ticks(unsigned long long* to) { return cudaMemcpyFromSymbol(to, tick_log, sizeof(unsigned long long) * kLogWarps * kLogEntries); }
cudaError_t clear() { static unsigned long long zero[kLogWarps * kLogEntries] = {}; return cudaMemcpyToSymbol(tick_log, zero, sizeof(zero)); }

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
    kernel<<<sms(), kThreads, bytes, stream>>>(a);
    return cudaGetLastError();
  });
}

}  // namespace ds41_experts
