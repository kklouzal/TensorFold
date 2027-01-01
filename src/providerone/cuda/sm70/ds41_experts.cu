// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1 routed experts of up to 64 decode rows in one launch (SM70, ETP4), ProviderOne-owned.
//
//   gate, up = W x (GGUF IQ2_XXS / IQ2_XS / IQ1_M rows by activations in INT8 groups of 32); hidden = swiglu(gate, up)
//   * weight, in such groups; out = D hidden: ds41_decode_moe's prep, gate / up and down (its header has the reference).
//
// What bounds it is the weights' bytes from DRAM (about 8 a clock per SM), so everything else has to fit beside them:
//  * one CTA per SM stages the codebooks once; when the routes are grouped by expert and x is quantized, which waits for no
//    CTA that is late, every warp takes tiles of work on its own, of a size that suits five experts as well as sixty;
//  * a warp keeps its activations in registers while it goes down several weight rows, and its partial sums until the
//    end of the tile, where one shuffle a sum adds them up across the lanes;
//  * the lookups share the SM's memory pipe with every load: an entry is 4 bytes for 8 weights, a nibble each, of which a byte
//    permute makes the weights; with a copy for each lane (IQ2_XXS and the signs) 32 lookups take one clock;
//  * the warp that finishes the last tile of 32 gate / up rows turns them into down's activations, and down's tiles of
//    an expert start when its 18 blocks are in: no launch boundary, and no barrier for all experts, in between.
//
// A round waits for the EP group with more work. Some experts are in both groups' banks: the launch gives each of them to one
// group for this batch, so that the busier group has the least work, and tells which routes it computed (kept).
//
// Sums are FP32 along fixed trees over columns, so a route's row does not depend on the routes beside it. The gate / up
// sums and the activation scales stay FP32 (the reference rounds them to FP16 in between).
#include "ds41_experts_launch.h"
#include "ds41_expert_planes.cuh"
#include "ds41_meeting.cuh"

#include <cuda_fp16.h>

#include <climits>

namespace ds41_experts {
namespace {

constexpr int kWarps = kThreads / 32;  // of a CTA
constexpr int kTileRows = 4, kTilesPerBlock = kBlockRows / kTileRows, kTiles = kRows / kTileRows;  // gate / up
constexpr int kDownTile = 16, kDownItem = 32, kDownItems = kHidden / kDownItem;                      // down rows
constexpr uint32_t kAll = 0xffffffffu;
// Up to so many units, those of one route compute gate / up without a loop: 1.8 % shorter launches at 13 units, 0.5 % at 21; from
// about 35 on the longer code costs more than it saves.
constexpr int kFewUnits = 24;
constexpr int kMagic = 0x4B400000;            // 1.5 * 2^23: an integer added to these bits is that float plus the integer
constexpr float kMagicValue = 12582912.f;

enum : int { kXXS = 16, kXS = 17, kM = 29 };

// The banks' order (ds41_expert_planes.cuh). Its loads here: 16 bytes a lane l of the step's (gate, up) or tile's (down) planes.
using providerone::ds41_planes::DownPlanes;
using providerone::ds41_planes::GateUpPlanes;
using providerone::ds41_planes::kCodeStride;
static_assert(GateUpPlanes<kM>::kTileRows == kTileRows && DownPlanes<kM>::kTileRows == kDownTile);

__device__ __forceinline__ uint32_t word(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
__device__ __forceinline__ uint32_t word(const uint2& v, int i) { return i == 0 ? v.x : v.y; }

// ---- codebooks in shared memory: 8 weights a word, a nibble each. Bits 0 and 1 are the value and bit 2 the sign (IQ2) or
// the delta's sign (IQ1_M): the number of a byte in two words of the type's values.
//
// The books lie in 256 pages of 256 bytes, a half page each, so that a page is a byte of the codes and a byte permute makes a
// lookup's whole address. In its half of page p:
//   IQ2_XXS  entry p, a copy a lane.
//   IQ2_XS   entries p and 256 + p, 16 copies of each: 2 lanes share one.
//   IQ1_M    entries p | high << 8 (high: the 3 high index bits and the delta's sign), 2 copies of each side by side.
// The signs of 7 bits (IQ2): 128 entries, a copy a lane, in the pages' other halves if a kernel has one book, else behind.
constexpr int kPage = 256, kHalf = kPage / 2, kPages = 256;
template <int G, int D>
struct Shared {
  static constexpr bool kTwo = G != D, kSigns = G != kM || D != kM;
  template <int T>
  static constexpr int half() {
    return T == kM || (T == kXS && (G == kXXS || D == kXXS)) ? 0 : kHalf;
  }
  static constexpr int signs() { return kTwo ? kPages * kPage : 0; }
  static constexpr int sign_shift() { return kTwo ? 7 : 8; }
  static constexpr int bytes = kPages * kPage + (kTwo ? 128 * kHalf : 0);
  static_assert(!kTwo || half<G>() != half<D>());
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

// Bytes of low, high (numbers 0 .. 7) by the selector's four low nibbles; bit 3 of one: eight times the byte's sign bit.
// (__byte_perm has no such bit and masks a selector it does not know, an instruction.)
__device__ __forceinline__ uint32_t permute(uint32_t low, uint32_t high, uint32_t selector) {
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
  low = permute(plain, other, entry), high = permute(plain, other, entry >> 16);
}

// PAGES half pages, STRIDE bytes apart: words(page, u) are the 16 bytes u of one. All loads before the first store: one after
// the other they take 4 us.
template <int PAGES, int STRIDE, class F>
__device__ __forceinline__ void stage_pages(unsigned char* shared, F words) {
  constexpr int kUnits = kHalf / 16, kStores = PAGES * kUnits, kRounds = (kStores + kThreads - 1) / kThreads;  // the last may be a part of one
  uint4 v[kRounds];
#pragma unroll
  for (int k = 0; k < kRounds; ++k) {
    const int i = min(k * kThreads + int(threadIdx.x), kStores - 1);
    v[k] = words(i / kUnits, i % kUnits);
  }
#pragma unroll
  for (int k = 0; k < kRounds; ++k) {
    const int i = k * kThreads + int(threadIdx.x);
    if (i < kStores) *reinterpret_cast<uint4*>(shared + i / kUnits * STRIDE + i % kUnits * 16) = v[k];
  }
}

template <int T>
__device__ __forceinline__ void stage_book(unsigned char* shared, const uint2* book) {
  stage_pages<kPages, kPage>(shared, [=](int page, int u) {
    const uint32_t e = entry_of<T>(book, T == kM ? page | u << 9 : T == kXS ? page | (u & 4) << 6 : page);
    const uint32_t f = T == kM ? entry_of<T>(book, page | u << 9 | 256) : e;
    return make_uint4(e, e, f, f);
  });
}

__device__ __forceinline__ uint32_t look(const unsigned char* shared, uint32_t at) {
  return *reinterpret_cast<const uint32_t*>(shared + at);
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
  float d;           // the scale: of all 32 (IQ2_XXS), else of -k0 times the first 16 and -k1 times the last 16
  int k0, k1;        // -(2 scale + 1), the complement of 2 scale: an instruction, where 2 scale + 1 takes two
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

// A lane's copies of the entries, as byte offsets: of the signs, and of the book in the byte or, of types with two or four
// lookups a word, in each such byte of a word. They come through a shuffle for the assembler not to know their bits: it
// would keep the thread index instead and mask it again in every lookup, an instruction each.
struct Lane {
  uint32_t signs, book;
};
template <int T, class S>
__device__ __forceinline__ Lane lane_constants() {
  const int lane = threadIdx.x & 31;
  const uint32_t copy = S::template half<T>() | (lane & (T == kM ? 1 : T == kXS ? 15 : 31)) * 4;
  return {__shfl_sync(kAll, uint32_t(lane) * 4, lane), __shfl_sync(kAll, copy * (T == kM ? 0x01010101u : T == kXS ? 0x00010001u : 1u), lane)};
}

template <int T, class S>
__device__ __forceinline__ Weights decode(const unsigned char* shared, const Lane& own, const Raw& r, int sub) {
  // Where the entries are: byte 1 is a code, byte 0 has the lane's copy and the code's other bits, bytes 2 and 3 are 0: a
  // zero byte or, of IQ1_M, the sign (selector bit 3) of one below 128.
  Weights v;
  if constexpr (T == kM) {
    const uint32_t even = (r.c1 << 3 & 0x78787878u) | own.book, odd = (r.c1 >> 1 & 0x78787878u) | own.book;
#pragma unroll
    for (int o = 0; o < 4; ++o) {
      const int from = (r.upper ? 2 : 0) + (o >> 1);
      weights_of<T>(look(shared, permute(r.c0, o & 1 ? odd : even, 0xCC04 + 0x1101 * from + 0x10 * o)), v.w[2 * o], v.w[2 * o + 1]);
    }
    // The block's 8 bytes: its FP16 scale, then the 3-bit scales of its 16 half groups. Group `sub`'s two, bits 16 + 6 sub on,
    // go to bits 1 .. 6.
    v.d = half_of(r.block.x, false);
    const uint32_t pair = __funnelshift_r(sub >= 3 ? r.block.y : r.block.x, r.block.y, 15 + 6 * sub);
    v.k0 = ~(pair & 0xE), v.k1 = ~(pair >> 3 & 0xE);
  } else {
    const uint32_t c0 = r.c0, c1 = r.c1;
    const float scale = half_of(r.pair, r.upper);
    const auto sign = [&](uint32_t c, int bit) {  // the 7 bits from `bit` on
      constexpr int kShift = S::sign_shift();
      return look(shared + S::signs(), ((bit < kShift ? c << (kShift - bit) : c >> (bit - kShift)) & 127u << kShift) | own.signs);
    };
    uint32_t e[4], s[4];
    if constexpr (T == kXXS) {
#pragma unroll
      for (int o = 0; o < 4; ++o) e[o] = look(shared, permute(c0, own.book, 0x5504 + 0x10 * o)), s[o] = sign(c1, 7 * o);
      v.d = __fmul_rn(scale, float(int(c1 >> 28) * 2 + 1));
    } else {
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        const uint32_t c = m ? c1 : c0, low = (c >> 2 & 0x00400040u) | own.book;
        e[2 * m] = look(shared, permute(c, low, 0x5504)), e[2 * m + 1] = look(shared, permute(c, low, 0x5526));
        s[2 * m] = sign(c, 9), s[2 * m + 1] = sign(c, 25);
      }
      v.d = scale;
      v.k0 = ~((r.at ? r.fine >> (8 * r.at - 1) : r.fine << 1) & 0x1E), v.k1 = ~(r.fine >> (8 * r.at + 3) & 0x1E);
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
// IQ2_XS's (at most 31). (A conversion goes to a unit nothing else here uses: cheaper than kMagic twice.)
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
  else if constexpr (T == kM) dot = __fsub_rn(kMagicValue, __int_as_float(a * v.k0 + (b * v.k1 + kMagic)));
  else dot = -float(a * v.k0 + b * v.k1);
  return __fmaf_rn(dot, __fmul_rn(v.d, x.scale), sum);
}

// ---- gate and up: 4 rows of both, 160 groups, for N routes
// Lanes hold groups 32 step + lane. value[j][2 r + m]: route j, row r, matrix m.
// Unroll: the steps' loop, 1 or all 5.
template <int T, class S, int N, int Unroll = 1>
__device__ __forceinline__ void gate_up_sums(const Args& a, const unsigned char* shared, int expert, int row,
                                             const int (&route)[kChunk], float (&out)[kChunk]) {
  using P = GateUpPlanes<T>;
  constexpr int kValues = 2 * kTileRows, kLoads = T == kM ? 1 : 2;
  const int lane = threadIdx.x & 31, sub = lane & 7, block = lane >> 3, step0 = row / kTileRows * 5;
  const Lane own = lane_constants<T, S>();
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
#pragma unroll (Unroll)
  for (int step = 0; step < 5; ++step) {
    Active x[N];
#pragma unroll
    for (int j = 0; j < N; ++j) x[j].low = fresh(q[j]), x[j].high = fresh(q[j] + 16), x[j].scale = fresh(d[j]);
    // The rows' loads go out together and computing starts after them. (Sending each one's successor out while computing
    // was slower: 3-28%.)
    uint4 code[2][kLoads], wide[2][2];
    uint2 more[2], scale[2];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
      for (int i = 0; i < kLoads; ++i) code[m][i] = __ldcs(reinterpret_cast<const uint4*>(codes[m] + 512 * i));
      if constexpr (T == kM) {
        more[m] = __ldcs(reinterpret_cast<const uint2*>(second[m]));
        wide[m][0] = __ldcs(reinterpret_cast<const uint4*>(scales[m]));
        wide[m][1] = __ldcs(reinterpret_cast<const uint4*>(scales[m]) + 1);
      } else {
        scale[m] = __ldcs(reinterpret_cast<const uint2*>(scales[m]));
        if constexpr (T == kXS) more[m].x = __ldcs(reinterpret_cast<const uint32_t*>(second[m]));
      }
    }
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
        raw.pair = word(scale[m], r >> 1);
        if constexpr (T == kXS) raw.fine = more[m].x;
      }
      const Weights v = decode<T, S>(shared, own, raw, sub);
#pragma unroll
      for (int j = 0; j < N; ++j) sums[j][i] = add_dot<T>(sums[j][i], v, x[j]);
    }
#pragma unroll
    for (int m = 0; m < 2; ++m)
      codes[m] += P::codes, second[m] += P::second, scales[m] += P::scales;
#pragma unroll
    for (int j = 0; j < N; ++j) q[j] += 64, d[j] += 32;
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
__device__ __forceinline__ void finish_block(const Args& a, int first, int n, int block) {
  const int lane = threadIdx.x & 31;
  int route[kChunk];
  float gate[kChunk], up[kChunk], weight[kChunk];
#pragma unroll
  for (int j = 0; j < kChunk; ++j) {
    if (j >= n) break;
    route[j] = __ldcs(a.order + first + j);
    const float* const from = a.projection + (static_cast<long long>(route[j]) * kBlocks + block) * 64 + lane;
    gate[j] = __ldcs(from), up[j] = __ldcs(from + 32), weight[j] = a.weights[route[j]];
  }
#pragma unroll
  for (int j = 0; j < kChunk; ++j) {
    if (j >= n) break;
    const float value = swiglu(gate[j], up[j], weight[j]);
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
__device__ __forceinline__ void gate_up_tile(const Args& a, const unsigned char* shared, int unit, int tile, bool few) {
  const int lane = threadIdx.x & 31, row = tile * kTileRows;
  const int expert = a.units[unit], first = a.units[kMaxRoutes + unit], n = a.units[2 * kMaxRoutes + unit];
  int route[kChunk];
#pragma unroll
  for (int j = 0; j < kChunk; ++j) route[j] = a.order[first + min(j, n - 1)];
  float sums[kChunk];
  if (n == 1 && few) gate_up_sums<T, S, 1, 5>(a, shared, expert, row, route, sums);
  else if (n == 1) gate_up_sums<T, S, 1>(a, shared, expert, row, route, sums);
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
  finish_block(a, first, n, block);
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
  const Lane own = lane_constants<T, S>();
  const int step2 = lane >> 1 & 7;  // the step whose row this lane's sum ends with, and whose last groups it computes
  const int source = a.left_groups + group, source2 = a.left_groups + group2;
  const unsigned char* const bank = a.down + expert * P::at(P::kPlanes, P::kTiles);
  Active x[N];
#pragma unroll
  for (int j = 0; j < N; ++j) x[j] = load_active(a, route[j], group);
#pragma unroll 1
  for (int tile = 0; tile < kDownItem / kDownTile; ++tile) {
    const int at = row / kDownTile + tile;
    float sums[N][kSteps];
    uint4 code[kLoads], wide[4], halves;
    uint2 bytes;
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
    Raw last;  // of the last groups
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
        raw.pair = word(halves, i >> 1);
        if constexpr (T == kXS) raw.fine = word(bytes, i >> 2);
      }
      const Weights v = decode<T, S>(shared, own, raw, source & 7);
#pragma unroll
      for (int j = 0; j < N; ++j) sums[j][i] = add_dot<T>(0.f, v, x[j]);
    }
    Active y[N];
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

// ---- before the tiles: x as INT8 (512 columns a warp), the plan (CTA 0)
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
  int load[2], twice[kMaxTwice], best;  // the work of the experts that one group holds; of each one that both do; the choice
};
constexpr int kChoices = 1 << kMaxTwice;
static_assert(kThreads >= kMaxExperts && kThreads >= kMaxRoutes && kThreads >= kChoices && sizeof(PlanSpace) <= kPages * kPage,
              "one CTA plans");
static_assert(kMaxTokens * 10 < ds41_meeting::kTurn, "a launch's tasks and the plan's share");
static_assert(kMaxExperts < 1 << kSlotBits && 5 * kMaxRoutes < INT_MAX / kChoices);  // a group's work is at most 5 a route

// The work of n of an expert's routes, 2 a unit and 3 a route: launches of 3 to 64 rows take 0.8 to 1.8 us a unit and 1.7 to
// 2.7 us a route (V100, 200 W, by the types).
__device__ __forceinline__ int work(int n) { return 2 * ((n + kChunk - 1) / kChunk) + 3 * n; }

// Which group computes each expert that both hold: bit k is number k's. All choices are tried, and the one whose busier
// group has the least work is taken, the first of several: every rank finds the same.
__device__ __forceinline__ int choose(const Args& a, PlanSpace* s, int all, int own, int number) {
  const int t = threadIdx.x, lane = t & 31;
  if (t < kMaxTwice) s->twice[t] = 0;
  if (t < 2) s->load[t] = 0;
  if (t == 0) s->best = INT_MAX;
  __syncthreads();
  int mine = 0, other = 0;
  if (number >= 0) s->twice[number] = work(all);
  else if (own) mine = work(all);
  else other = work(all);
#pragma unroll
  for (int k = 16; k; k >>= 1) mine += __shfl_xor_sync(kAll, mine, k), other += __shfl_xor_sync(kAll, other, k);
  if (lane == 0) atomicAdd(s->load + a.group, mine), atomicAdd(s->load + 1 - a.group, other);
  __syncthreads();
  int first = s->load[0], second = s->load[1];
#pragma unroll
  for (int k = 0; k < kMaxTwice; ++k) (t >> k & 1 ? second : first) += s->twice[k];
  int best = t < kChoices ? max(first, second) * kChoices + t : INT_MAX;
#pragma unroll
  for (int k = 16; k; k >>= 1) best = min(best, __shfl_xor_sync(kAll, best, k));
  if (lane == 0) atomicMin(&s->best, best);
  __syncthreads();
  return s->best & (kChoices - 1);
}

// This group's routes by expert, in units of up to kChunk; experts ascend. (A route's row does not depend on its unit.)
__device__ __forceinline__ void plan(const Args& a, PlanSpace* s) {
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  if (t < kMaxExperts) s->routes[t] = 0;
  const int place = t < kMaxExperts ? a.place[t] : 0;
  __syncthreads();
  int expert = -1, slot = 0;
  if (t < a.tokens * kPicks && a.weights[t] != 0.f) {
    expert = a.ids[t];
    if (expert < 0 || expert >= kMaxExperts) asm volatile("trap;");
    slot = atomicAdd(s->routes + expert, 1);
  }
  __syncthreads();
  const int all = t < kMaxExperts ? s->routes[t] : 0;
  const int own = place & ((1 << kSlotBits) - 1), number = (place >> kSlotBits) - 1;
  if (own > a.experts || number >= kMaxTwice) asm volatile("trap;");
  const int choice = choose(a, s, all, own, number);
  const bool here = own && (number < 0 || (choice >> number & 1) == a.group);
  const int mine = here ? all : 0, pieces = (mine + kChunk - 1) / kChunk;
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
  if (t < kMaxExperts) s->first[t] = here ? first : -1;
  for (int k = 0; k < pieces; ++k) {
    const int u = units - pieces + k;
    a.units[u] = own - 1;
    a.units[kMaxRoutes + u] = first + k * kChunk;
    a.units[2 * kMaxRoutes + u] = min(kChunk, mine - k * kChunk);
    a.done[u] = 0;
  }
  if (t == kThreads - 1) a.count[0] = units, a.count[1] = a.count[2] = 0;
  __syncthreads();
  const int at = expert >= 0 ? s->first[expert] : -1;
  if (at >= 0) a.order[at + slot] = t;
  if (t < a.tokens * kPicks) a.kept[t] = at >= 0 ? a.weights[t] : 0.f;
}

template <class S, int G, int D>
__device__ __forceinline__ void stage(const Args& a, unsigned char* shared) {
  if constexpr (S::kSigns)  // bytes of ones where a weight is negative
    stage_pages<128, 1 << S::sign_shift()>(shared + S::signs(), [&](int i, int) {
      const uint2 mask = __ldg(a.signs + i);
      const uint32_t e = nibbles(make_uint2(mask.x & 0x04040404u, mask.y & 0x04040404u));
      return make_uint4(e, e, e, e);
    });
  stage_book<G>(shared + S::template half<G>(), a.gate_book);
  if constexpr (G != D) stage_book<D>(shared + S::template half<D>(), a.down_book);
}

// The next piece of work: a launch's warps start with one each, the rest goes to whoever is free.
__device__ __forceinline__ int next(int32_t* tickets, int warps) {
  int t = 0;
  if ((threadIdx.x & 31) == 0) t = atomicAdd(tickets, 1);
  return warps + __shfl_sync(kAll, t, 0);
}

// Before the tiles there are tasks: the plan, CTA 0's, and x's quantization, one a warp. The CTAs wait for these, not for each
// other: when this launch begins, the shared expert's first one still holds SMs, and a CTA that gets one late finds the
// tasks done. So the tasks, and a warp's first tile, go by the order in which the other CTAs arrive (me); each warp of a CTA
// counts for itself. A launch adds kTurn to every count: CTA 0 what the others leave, and since that is more than they add
// together, a count tells whether CTA 0 is in. Its quotient by kTurn is the number of launches before this one, and so the
// value of `word`, to which the tasks of a launch add kTurn as well, that ends the wait.
// Progress: a CTA waits only when its own tasks are done. Those that have tasks are the first to arrive, all CTAs fit on the
// GPU together, and what else holds an SM waits for nothing of this launch: so the tasks end. Then a unit's down tiles wait for its
// gate / up tiles, and each of these belongs to a warp that computes it without a wait, or is the first one of a warp to come.
template <int G, int D>
__global__ __launch_bounds__(kThreads, 1) void experts(Args a) {
  using S = Shared<G, D>;
  extern __shared__ __align__(16) unsigned char shared[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int others = gridDim.x - 1, warps = gridDim.x * kWarps, tasks = a.tokens * 10;
  unsigned long long before = 0;
  if (lane == 0)
    before = atomicAdd(reinterpret_cast<unsigned long long*>(a.arrived + warp), blockIdx.x ? 1ull : ds41_meeting::kTurn - others);
  if (blockIdx.x == 0) {
    plan(a, reinterpret_cast<PlanSpace*>(shared));
    __syncthreads();
    if (threadIdx.x == 0) ds41_meeting::add_release(a.word, ds41_meeting::kTurn - tasks);
  }
  stage<S, G, D>(a, shared);
  int me = others * kWarps + warp;
  if (blockIdx.x) {
    const int count = static_cast<int>(before % ds41_meeting::kTurn);
    const int plan_in = static_cast<int>(ds41_meeting::kTurn) - others;  // from here on CTA 0 is among them
    me = __shfl_sync(kAll, count < plan_in ? count : count - plan_in, 0) * kWarps + warp;
    int mine = 0;
#pragma unroll 1
    for (int task = me; task < tasks; task += others * kWarps, ++mine) quantize(a, task);
    __syncwarp();
    if (lane == 0 && mine) ds41_meeting::add_release(a.word, static_cast<unsigned long long>(mine));
  }
  ds41_meeting::await(a.word, (before / ds41_meeting::kTurn + 1) * ds41_meeting::kTurn);
  const int units = a.count[0];
#pragma unroll 1
  for (int t = me; t < units * kTiles; t = next(a.count + 1, warps))
    gate_up_tile<G, S>(a, shared, t / kTiles, t % kTiles, units <= kFewUnits);
  // With more units the last 8 or 16 CTAs leave before the down tiles: the shared expert's last launch gets their SMs
  // sooner. The CTAs that stay take their first tiles by their place in the grid, because the order of arrival would
  // free single warps, not SMs.
  const int stay = gridDim.x - (units > 2 * kFewUnits ? 16 : units > kFewUnits ? 8 : 0);
  if (blockIdx.x >= stay) return;
#pragma unroll 1
  for (int t = blockIdx.x * kWarps + warp; t < units * kDownItems; t = next(a.count + 2, stay * kWarps))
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
    kernel<<<sms(), kThreads, bytes, stream>>>(a);
    return cudaGetLastError();
  });
}

}  // namespace ds41_experts
