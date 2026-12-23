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
// A round waits for the EP group with more work. Some experts are in both groups' banks: the launch gives each of them to one
// group for this batch, so that the busier group has the least work, and tells which routes it computed (kept).
//
// Sums are FP32 along fixed trees over columns, so a row's result does not depend on the rows beside it. The gate / up
// sums and the activation scales stay FP32 (the reference rounds them to FP16 in between).
#include "ds41_experts_launch.h"
#include "ds41_meeting.cuh"

#include <cuda_fp16.h>

#include <climits>

namespace ds41_experts {
namespace {

constexpr int kWarps = kThreads / 32;  // of a CTA
constexpr int kTileRows = 4, kTilesPerBlock = kBlockRows / kTileRows, kTiles = kRows / kTileRows;  // gate / up
constexpr int kDownTile = 16, kDownItem = 32, kDownItems = kHidden / kDownItem;                      // down rows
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
  constexpr int kEntries = kTableBytes / 8, kRounds = (kEntries + kThreads - 1) / kThreads;  // the last may be a part of one
  uint2* const to = reinterpret_cast<uint2*>(shared);
  uint2 e[kRounds];  // all loads before the first store: one after the other they take 4 us
#pragma unroll
  for (int k = 0; k < kRounds; ++k) {
    const int i = min(k * kThreads + int(threadIdx.x), kEntries - 1);
    e[k] = __ldg(book + (T == kM ? i & 2047 : i / (T == kXXS ? 16 : 8)));
    if constexpr (T == kM) {  // the entry's delta (bit 11) added
      const uint32_t delta = i >> 11 ? 0xFEFEFEFFu : 0x01010101u;
      e[k] = make_uint2((e[k].x + delta) ^ 0x80808080u, (e[k].y + delta) ^ 0x80808080u);
    }
  }
#pragma unroll
  for (int k = 0; k < kRounds; ++k)
    if (k * kThreads + int(threadIdx.x) < kEntries) to[k * kThreads + threadIdx.x] = e[k];
}

template <int Offset>
__device__ __forceinline__ uint2 look(const unsigned char* shared, uint32_t at) {
  return *reinterpret_cast<const uint2*>(shared + Offset + at);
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
// What a lane loads of them. IQ2: words 0..2 hold the 8 code bytes from byte `shift / 8` on; IQ1_M: word 0 the low
// codes, word 1 the high ones, scale the block's 8 bytes.
struct Raw {
  uint32_t code[3];
  uint2 scale;
};

// Four magnitudes, none of them 0, negated where the mask's byte is 0xFF. Their negatives are one addition: no byte carries,
// since ~m is at most 0xFE. (An exclusive or and the ones to add would be three instructions, not two.)
__device__ __forceinline__ uint32_t negate_where(uint32_t magnitude, uint32_t mask) {
  return (magnitude & ~mask) | ((0x01010101u + ~magnitude) & mask);
}

// The FP16 number of the lower 16 bits.
__device__ __forceinline__ float half_bits(uint32_t bits) {
  __half2 pair;
  memcpy(&pair, &bits, 4);
  return __low2float(pair);
}

// A lane's copy of a table entry, as a byte offset. They come through a shuffle for the assembler not to know their
// bits: it would keep the thread index instead and mask it again in every lookup, an instruction each. And a 1 it does not
// know: (x & constant) | 1 is one instruction with it and two with a second constant.
struct Lane {
  uint32_t of8, of16;  // 8 and 16 copies of 8 bytes
  uint32_t one;
};
__device__ __forceinline__ Lane lane_constants(const Args& a) {
  const int lane = threadIdx.x & 31;
  return {__shfl_sync(kAll, (threadIdx.x & 7) * 8, lane), __shfl_sync(kAll, (threadIdx.x & 15) * 8, lane),
          static_cast<uint32_t>(min(a.tokens, 1))};
}

template <int T, class S>
__device__ __forceinline__ Weights decode(const unsigned char* shared, const Lane& own, const Raw& r, int shift, int sub) {
  constexpr int kBook = S::template table<T>();
  Weights v;
  if constexpr (T == kM) {
    // The entries' indices, code | high << 8: a byte of `low`, one of the halfword's nibbles and its two zero bytes.
    const uint32_t low = r.code[0], even = r.code[1] & 0x0F0Fu, odd = r.code[1] >> 4 & 0x0F0Fu;
    const uint2* const book = reinterpret_cast<const uint2*>(shared + kBook);
    const uint2 e0 = book[__byte_perm(low, even, 0x7740)], e1 = book[__byte_perm(low, odd, 0x7741)];
    const uint2 e2 = book[__byte_perm(low, even, 0x7752)], e3 = book[__byte_perm(low, odd, 0x7753)];
    v.w[0] = e0.x, v.w[1] = e0.y, v.w[2] = e1.x, v.w[3] = e1.y;
    v.w[4] = e2.x, v.w[5] = e2.y, v.w[6] = e3.x, v.w[7] = e3.y;
    // The block's FP16 scale: the four halfwords' top nibbles, the first one's lowest (bytes 1, 5 and 3, 7 of the eight).
    const uint32_t first = __byte_perm(r.scale.x, r.scale.y, 0x7351), second = __byte_perm(r.scale.x, r.scale.y, 0x5173);
    v.d = half_bits(second ^ ((second ^ first >> 4) & 0x0F0F0F0Fu));
    // Group `sub`'s two 3-bit scales, bits 6 * (sub & 1) of halfword sub / 2, rotated to bits 1 .. 6: k = 2 scale + 1.
    const uint32_t word = sub & 4 ? r.scale.y : r.scale.x;
    const uint32_t pair = __funnelshift_r(word, word, (sub & 2) * 8 + (sub & 1) * 6 + 31);
    v.k0 = (pair & 0xE) | own.one;
    v.k1 = (pair >> 3 & 0xE) | own.one;
  } else {
    const uint32_t c0 = __funnelshift_r(r.code[0], r.code[1], shift), c1 = __funnelshift_r(r.code[1], r.code[2], shift);
    const uint32_t copy = own.of16, copy8 = own.of8;
    uint2 e[4], s[4];
    if constexpr (T == kXXS) {
      e[0] = look<kBook>(shared, (c0 << 7 & 0x7F80) | copy), e[1] = look<kBook>(shared, (c0 >> 1 & 0x7F80) | copy);
      e[2] = look<kBook>(shared, (c0 >> 9 & 0x7F80) | copy), e[3] = look<kBook>(shared, (c0 >> 17 & 0x7F80) | copy);
      s[0] = look<0>(shared, (c1 << 7 & 0x3F80) | copy), s[1] = look<0>(shared, (c1 & 0x3F80) | copy);
      s[2] = look<0>(shared, (c1 >> 7 & 0x3F80) | copy), s[3] = look<0>(shared, (c1 >> 14 & 0x3F80) | copy);
      v.d = __fmul_rn(half_bits(r.scale.x), float(int(c1 >> 28) * 2 + 1));
    } else {
      e[0] = look<kBook>(shared, (c0 << 6 & 0x7FC0) | copy8), e[1] = look<kBook>(shared, (c0 >> 10 & 0x7FC0) | copy8);
      e[2] = look<kBook>(shared, (c1 << 6 & 0x7FC0) | copy8), e[3] = look<kBook>(shared, (c1 >> 10 & 0x7FC0) | copy8);
      s[0] = look<0>(shared, (c0 >> 2 & 0x3F80) | copy), s[1] = look<0>(shared, (c0 >> 18 & 0x3F80) | copy);
      s[2] = look<0>(shared, (c1 >> 2 & 0x3F80) | copy), s[3] = look<0>(shared, (c1 >> 18 & 0x3F80) | copy);
      v.d = half_bits(r.scale.x);
      v.k0 = (r.scale.y << 1 & 0x1E) | own.one;
      v.k1 = (r.scale.y >> 3 & 0x1E) | own.one;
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
  constexpr int kBytes = block_bytes(T), kStride = 20 * kBytes, kValues = 2 * kTileRows;
  const int lane = threadIdx.x & 31, sub = lane & 7, block = lane >> 3;
  const Lane own = lane_constants(a);
  // The IQ2 codes start 2 bytes into a block: even blocks' are 2 bytes off a word (all blocks are 2 mod 8 bytes long).
  const int shift = T == kM || block & 1 ? 0 : 16;
  const int codes = T == kM ? 4 * sub : 2 + 8 * sub - shift / 8, last = shift ? 8 : 4;
  // Where a lane's parts of row 0 are in the current step: everything else is a constant away.
  const long long at = (static_cast<long long>(expert) * kRows + row) * kStride + block * kBytes;
  const unsigned char *code[2], *more[2], *scale[2], *fine[2];
#pragma unroll
  for (int m = 0; m < 2; ++m) {
    const unsigned char* const b = (m ? a.up : a.gate) + at;
    code[m] = b + codes;
    more[m] = T == kM ? b + 32 + 2 * sub : b + codes + last;
    scale[m] = T == kM ? b + 48 : b;
    fine[m] = b + 66 + sub;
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
#pragma unroll 1
  for (int step = 0; step < 5; ++step) {
    Active x[N];
#pragma unroll
    for (int j = 0; j < N; ++j) x[j].low = fresh(q[j]), x[j].high = fresh(q[j] + 16), x[j].scale = fresh(d[j]);
    // The rows' loads go out together and computing starts after them. (Sending each one's successor out while computing
    // was slower: 3-28%.)
    Raw raw[kValues];
#pragma unroll
    for (int i = 0; i < kValues; ++i) {
      const int m = i & 1, down = i / 2 * kStride;
      raw[i].code[0] = __ldcs(reinterpret_cast<const uint32_t*>(code[m] + down));
      if constexpr (T == kM) {
        raw[i].code[1] = __ldcs(reinterpret_cast<const unsigned short*>(more[m] + down));
        raw[i].scale = __ldcs(reinterpret_cast<const uint2*>(scale[m] + down));
      } else {
        raw[i].code[1] = __ldcs(reinterpret_cast<const uint32_t*>(code[m] + down + 4));
        raw[i].code[2] = __ldcs(reinterpret_cast<const uint32_t*>(more[m] + down));
        raw[i].scale.x = __ldcs(reinterpret_cast<const unsigned short*>(scale[m] + down));
        if constexpr (T == kXS) raw[i].scale.y = __ldcs(fine[m] + down);
      }
    }
#pragma unroll
    for (int i = 0; i < kValues; ++i) {
      const Weights v = decode<T, S>(shared, own, raw[i], shift, sub);
#pragma unroll
      for (int j = 0; j < N; ++j) sums[j][i] = add_dot<T>(sums[j][i], v, x[j]);
    }
#pragma unroll
    for (int m = 0; m < 2; ++m)
      code[m] += 4 * kBytes, more[m] += 4 * kBytes, scale[m] += 4 * kBytes, fine[m] += 4 * kBytes;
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
template <int T>
__device__ __forceinline__ Raw load_down(const unsigned char* row, int codes, int group, int block) {
  Raw r;
  const uint32_t* const c = reinterpret_cast<const uint32_t*>(row + codes);
  r.code[0] = __ldcs(c);
  if constexpr (T == kM) {
    r.code[1] = __ldcs(reinterpret_cast<const unsigned short*>(row + 96 + 2 * group));
    r.scale.x = __ldcs(reinterpret_cast<const uint32_t*>(row + 8 * block));
    r.scale.y = __ldcs(reinterpret_cast<const uint32_t*>(row + 8 * block + 4));
  } else {
    r.code[1] = __ldcs(c + 1);
    if constexpr (T == kXXS) r.code[2] = __ldcs(c + 2);
    r.scale.x = __ldcs(reinterpret_cast<const unsigned short*>(row + 144 + 2 * block));
    if constexpr (T == kXS) r.scale.y = __ldcs(row + 150 + group);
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
  constexpr int kStride = down_bytes(T), kSteps = kDownTile / 2;
  const int lane = threadIdx.x & 31, side = lane >> 4, group = lane & 15, group2 = 16 + (lane & 1);
  const Lane own = lane_constants(a);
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
    Raw raw[kSteps];
#pragma unroll
    for (int i = 0; i < kSteps; ++i) raw[i] = load_down<T>(rows + 2 * i * kStride, codes, group, source >> 3);
#pragma unroll
    for (int i = 0; i < kSteps; ++i) {
      const Weights v = decode<T, S>(shared, own, raw[i], shift, source & 7);
#pragma unroll
      for (int j = 0; j < N; ++j) sums[j][i] = add_dot<T>(0.f, v, x[j]);
    }
    const Raw raw2 = load_down<T>(rows + 2 * step2 * kStride, codes2, group2, source2 >> 3);
    Active y[N];
#pragma unroll
    for (int j = 0; j < N; ++j) y[j] = load_active(a, route[j], group2);
    const Weights v = decode<T, S>(shared, own, raw2, shift, source2 & 7);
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
  int load[2], twice[kMaxTwice], best;  // the work of the experts that one group holds; of each one that both do; the choice
};
constexpr int kChoices = 1 << kMaxTwice;
static_assert(kThreads >= kMaxExperts && kThreads >= kMaxRoutes && kThreads >= kChoices && sizeof(PlanSpace) <= kTableBytes,
              "one CTA plans");
static_assert(kMaxExperts < 1 << kSlotBits);

// The work of n of an expert's routes, 2 a unit and 3 a route: launches of 3 to 64 rows take 0.8 to 1.8 us a unit and 1.7 to
// 2.7 us a route (V100, 200 W, by the types).
__device__ __forceinline__ int work(int n) { return 2 * ((n + kChunk - 1) / kChunk) + 3 * n; }

// Which group computes each expert that both hold: bit k is number k's. All choices are tried, and the one whose busier
// group has the least work is taken, the first of several: every rank finds the same.
__device__ __forceinline__ int choose(const Args& a, PlanSpace* s, int all, int place) {
  const int t = threadIdx.x, lane = t & 31, own = place & ((1 << kSlotBits) - 1), number = (place >> kSlotBits) - 1;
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

// This group's routes by expert, in units of up to kChunk; experts ascend. (A route's result does not depend on its place.)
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
  const int choice = choose(a, s, all, place);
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
  if constexpr (S::first != 0) {
    uint2* const to = reinterpret_cast<uint2*>(shared);
    for (int i = threadIdx.x; i < 2048; i += kThreads) to[i] = __ldg(a.signs + (i >> 4));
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
__global__ __launch_bounds__(kThreads, 1) void experts(Args a) {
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
  ds41_meeting::meet(a.word);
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
    kernel<<<sms(), kThreads, bytes, stream>>>(a);
    return cudaGetLastError();
  });
}

}  // namespace ds41_experts
