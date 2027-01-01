// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1 fused sparse attention over window rings and packed compressed rows, SM70.
//
// Provenance: the friend's overlay patch 181 (ds41_pf_attn, SPDX Apache-2.0), snapshot
//   lp-snap-c1es8-numa-admit2-imgtext-share2-fix5-ram4-stepbud-ram3-memfix-ctx1m-ppovl-opt2-pfx-1-eng-pfxfix4,
//   patches/ds41mu_files/ds41mu_attn2.cu (648 lines; his TP4 = 16 query heads per rank).
// ProviderOne changes (TP8, 2026-11-21):
//   - 8 query heads per rank (kHeads 16 -> 8): the m8n8k4 A operand is exactly the 8 heads, so the "high"
//     (heads 8..15) MMAs, accumulators and softmax slots are dropped; fragment layouts, key streaming, the
//     dequantization and the softmax arithmetic are his, unchanged.
//   - 80 registers and ~16 KB shared memory per CTA (ptxas, sm_70): 6 CTAs (24 warps) per SM instead of 3.
//   - pybind11 module (ProviderOne JIT build) instead of TORCH_LIBRARY; the tensor checks and the binding live in
//     ds41_sparse_attention.cpp, this file is torch-free (raw-pointer launchers, ds41_sparse_attention_launch.h).
//   - His split mode (5 CTAs per token for <= 16-token steps) is not ported: inside the lane's decode CUDA graphs
//     patch 87's gather + bmm is faster at every decode bucket (gpuq attn-2: M=1 19 us vs 43 us split).
//
// Contract (patch 87 _attend: gather + bmm Q.K^T FP32 + _sink_softmax + bmm P.K with V = K):
//   out[t, h, :] = FP16( sum_k p[t, h, k] * key[t, k, :] ),  p = FP16(softmax over the 128 window keys and the
//   512 selected compressed keys (unused keys -inf) with the per-head sink in the denominator), scores
//   FP32(q . key) * scale. Window keys come from this forward's FP16 latents (positions >= the request's first
//   position in this step) or the request's slot ring; compressed keys are the packed rows decoded exactly as
//   kv_pack.unpack_c_row (E2M1 x E4M3 products are exact in FP16). The FP16 key values and the FP16
//   probability boundary are the reference's; FP32 summation orders differ (dot, softmax sum, P.K).
//   With RotorQuant ISO64 H64, the pages contain codec 11 rows (4-bit codes of 16 centroids) and the window rows of the
//   same basis with evenly spaced 8-bit codes (ds41_row_ops.cuh, encode_window). Q and the result are in that basis; the
//   FP16 QK and PV key fragments are centroid * scale or code * scale, rounded once.
//   One token per CTA (row-wise, batch invariant), deterministic.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>

#include "ds41_rotor_rope.cuh"
#include "ds41_sparse_attention_launch.h"
#include "rotorquant_q4.cuh"

namespace ds41_sparse_attention {

__device__ __forceinline__ void mma_rc(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9}, {%10, %11}, "
      "{%0, %1, %2, %3, %4, %5, %6, %7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_rr(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9}, {%10, %11}, "
      "{%0, %1, %2, %3, %4, %5, %6, %7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// tl.exp / '/' as Triton emits them for _sink_softmax (FP32).
__device__ __forceinline__ float ex2_approx(float x) {
  float y;
  asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float div_full(float a, float b) {
  float y;
  asm("div.full.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
  return y;
}

// The binding and packed row stride guarantee alignment. These cache bytes
// are read-only during attention. Load four bytes directly so the compiler
// sees the indirect memory access without a C++ typed alias of byte storage.
// Stream: the row's last read in a decode layer, evict-first (ds41_meeting.cuh).
template <bool Stream = false>
__device__ __forceinline__ uint32_t load_scale_word(const uint8_t* bytes) {
  uint32_t result;
  if constexpr (Stream)
    asm volatile("ld.global.cs.b32 %0, [%1];" : "=r"(result) : "l"(__cvta_generic_to_global(bytes)) : "memory");
  else
    asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(result) : "l"(__cvta_generic_to_global(bytes)) : "memory");
  return result;
}

// Codes of 16 coordinates of a page's row, or of 8 of a window's, at an 8-byte-aligned address.
template <bool Stream = false>
__device__ __forceinline__ uint2 rotor_codes(const uint8_t* bytes) {
  uint2 result;
  if constexpr (Stream)
    asm volatile("ld.global.cs.v2.b32 {%0, %1}, [%2];"
                 : "=r"(result.x), "=r"(result.y) : "l"(__cvta_generic_to_global(bytes)) : "memory");
  else
    asm volatile("ld.global.nc.v2.b32 {%0, %1}, [%2];"
                 : "=r"(result.x), "=r"(result.y) : "l"(__cvta_generic_to_global(bytes)) : "memory");
  return result;
}

// The same of a page's row by a plain load: ptxas may move a read-only one (.nc) behind a barrier, where it starts a second
// trip to memory; and split_values reads these codes again, so that they are to stay in the L2 cache (not .cs).
__device__ __forceinline__ uint2 page_codes(const uint8_t* bytes) {
  uint2 result;
  asm volatile("ld.global.v2.b32 {%0, %1}, [%2];"
               : "=r"(result.x), "=r"(result.y) : "l"(__cvta_generic_to_global(bytes)) : "memory");
  return result;
}

// The FP16 scale of a half group.
__device__ __forceinline__ uint32_t load_scale(const uint8_t* bytes) {
  uint32_t result;
  asm volatile("ld.global.nc.u16 %0, [%1];" : "=r"(result) : "l"(__cvta_generic_to_global(bytes)) : "memory");
  return result;
}

// Codes of 16 coordinates of a window row, or of 32 of a page's, at a 16-byte-aligned address.
struct Codes16 {
  uint32_t word[4];
};
__device__ __forceinline__ Codes16 load_codes(const uint8_t* bytes) {
  Codes16 c;
  asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(c.word[0]), "=r"(c.word[1]), "=r"(c.word[2]), "=r"(c.word[3])
               : "l"(__cvta_generic_to_global(bytes)) : "memory");
  return c;
}

struct Token {
  int64_t t, r, position, s0, start, slot;
  bool live;
};

template <bool Rotor>
__device__ __forceinline__ Token token_of(const Args& a, int64_t t) {
  Token k;
  k.t = t;
  k.r = a.token_req[t];
  k.position = a.positions[t];
  k.live = a.valid[t] != 0 && k.r >= 0;
  if constexpr (Rotor) {
    if (!k.live || k.position < 0 || k.position == INT64_MAX || k.r >= a.requests)
      return {k.t, k.r, k.position, 0, 0, a.slots, false};
  }
  const int64_t rr = k.r >= 0 ? k.r : 0;
  k.s0 = a.qsl[rr];
  if constexpr (Rotor) {
    if (k.s0 < 0 || k.s0 > t)
      return {k.t, k.r, k.position, 0, 0, a.slots, false};
  }
  k.start = a.positions[k.s0];
  if constexpr (Rotor) {
    // The current-row offset is nonnegative and no later than this token.
    if (k.start < 0 || k.position < k.start || k.position - k.start > k.t - k.s0)
      return {k.t, k.r, k.position, 0, 0, a.slots, false};
  }
  k.slot = k.live ? a.req_slot[rr] : a.slots;
  if (k.slot < 0 || k.slot > a.slots) k.slot = a.slots;
  return k;
}

// Where a decode row's key lies, the same for every layer that reads the same selected keys: 0 nowhere; of the window, row
// p - 1 of the ring or row -p - 1 of the step's own; of the selected, row p - 1 of the pages', all of their rows counted.
__device__ __forceinline__ int key_place(const Args& a, const Token& k, int key) {
  if (!k.live) return 0;
  if (key < kWindow) {
    const int64_t at = k.position - kWindow + 1 + key;
    if (at < 0) return 0;
    return at >= k.start ? -int(k.s0 + (at - k.start)) - 1 : int(k.slot * kRing + (at & (kRing - 1))) + 1;
  }
  const int index = a.topk[k.t * a.topk_count + key - kWindow];
  if (index < 0 || index >= (k.position + 1) >> a.ratio_log) return 0;
  const int column = index >> a.rows_log;
  if (column >= a.table_columns) return 0;
  const int page = a.table[k.r * a.table_stride + column];
  if (page < 0 || page >= a.pages) return 0;
  return (page << a.rows_log) + (index & ((1 << a.rows_log) - 1)) + 1;
}

// The address of key `key` of row t (0: none) in this layer's window and pages, by the places an earlier layer left
// (a.placed) or found anew: a chain of five loads, one behind the other. `keep`: the thread that leaves its key's place.
__device__ __forceinline__ uint64_t key_row(const Args& a, int64_t t, int key, bool keep) {
  int* const place = a.places + t * kPlaces + key;
  int p;
  if (a.placed) {
    p = *place;
  } else {
    p = key_place(a, token_of<true>(a, t), key);
    if (keep && a.places) *place = p;
  }
  if (!p) return 0;
  const int64_t row = p > 0 ? p - 1 : -(p + 1);
  if (key < kWindow)
    return reinterpret_cast<uint64_t>(static_cast<const uint8_t*>(p > 0 ? a.ring : a.values) + row * kWindowRow);
  return reinterpret_cast<uint64_t>(a.cache + (row >> a.rows_log) * a.page_bytes + a.offset +
                                    (row & ((1 << a.rows_log) - 1)) * kRotorRow);
}

// An unused key reads this step's first window row: its score is -inf and its probability 0 whatever that holds.
__device__ __forceinline__ const uint8_t* readable(const Args& a, uint64_t row) {
  return row ? reinterpret_cast<const uint8_t*>(row) : static_cast<const uint8_t*>(a.values);
}

constexpr float kLog2e = 1.44269502162933349609375f;  // 0x3FB8AA3B, Triton's tl.exp

template <int W>
struct Geo {
  static constexpr int kPLd = W + 8;  // halves per shared probability row
  static constexpr int kTilesPerWarp = W / 32 / kWarps;
  static constexpr int kQBytes = kHeads * kQLd * 2;
  static constexpr int kPBytes = kHeads * kPLd * 2;
  static constexpr int kBuf = kQBytes > kPBytes ? kQBytes : kPBytes;
  static constexpr int kRed = 2 * kWarps * kHeads * 4;
  static constexpr int kShared = kBuf + kRed + W * 8;
};
static_assert(Geo<640>::kShared <= 48 * 1024, "no dynamic shared-memory opt-in needed");
static_assert(Geo<640>::kBuf % 16 == 0 && Geo<128>::kBuf % 16 == 0, "aligned reduction / descriptor areas");

// E4M3 byte -> FP16 bits (exact: 4-bit exponent, 3-bit mantissa fit FP16).
__device__ __forceinline__ uint32_t e4m3_half_bits(uint32_t b) {
  const uint32_t sign = (b & 0x80u) << 8, e = (b >> 3) & 15u, m = b & 7u;
  const uint32_t normal = ((e + 8u) << 10) | (m << 7);
  // The eight m * 2^-9 values have a zero low FP16 byte. Select their high byte.
  const uint32_t subnormal = (__byte_perm(0x1E1C1800u, 0x23222120u, m) & 0xFFu) << 8;
  const uint32_t finite = sign | (e == 0u ? subnormal : normal);
  return e == 15u && m == 7u ? 0x7e00u : finite;
}

// Four E2M1 codes (16 bits, code k in bits 4k..4k+3) -> 2 half2 (codes 0,1 / 2,3),
// times the FP16 scale (exact products), as the gather's FP32 product -> FP16.
__device__ __forceinline__ void dequant4(uint32_t c, uint32_t scale2, uint32_t& lo, uint32_t& hi) {
  const uint32_t mags = __byte_perm(0x3E3C3800u, 0x46444240u, c & 0x7777u);
  uint32_t h01 = __byte_perm(mags, 0u, 0x1404);
  uint32_t h23 = __byte_perm(mags, 0u, 0x3424);
  h01 |= ((c << 12) & 0x8000u) | ((c << 24) & 0x80000000u);
  h23 |= ((c << 4) & 0x8000u) | ((c << 16) & 0x80000000u);
  const __half2 s = *reinterpret_cast<const __half2*>(&scale2);
  const __half2 x = __hmul2(*reinterpret_cast<const __half2*>(&h01), s);
  const __half2 y = __hmul2(*reinterpret_cast<const __half2*>(&h23), s);
  lo = *reinterpret_cast<const uint32_t*>(&x);
  hi = *reinterpret_cast<const uint32_t*>(&y);
}

__device__ __forceinline__ uint32_t splat_scale(uint32_t code) {
  const uint32_t bits = e4m3_half_bits(code);
  return bits | (bits << 16);
}

// A page key's half group has eight magnitudes, FP16(centroid * scale), each rounded once: the centroids are symmetric.
// Magnitudes 2 i and 2 i + 1:
__device__ __forceinline__ uint32_t magnitude_pair(int i, uint32_t scale) {
  const float s = __half2float(__ushort_as_half(uint16_t(scale)));
  const half2 pair = __floats2half2_rn(__fmul_rn(p1_rq4::selected_centroid<kRotorCodec>(8 + 2 * i), s),
                                       __fmul_rn(p1_rq4::selected_centroid<kRotorCodec>(9 + 2 * i), s));
  return uint32_t(__half_as_ushort(__low2half(pair))) | (uint32_t(__half_as_ushort(__high2half(pair))) << 16);
}

// Their low and high bytes apart, where one byte permute reaches all eight.
struct Magnitudes {
  uint32_t low[2], high[2];
};
__device__ __forceinline__ Magnitudes magnitudes(const uint32_t (&pairs)[4]) {
  Magnitudes m;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    m.low[i] = __byte_perm(pairs[2 * i], pairs[2 * i + 1], 0x6420);
    m.high[i] = __byte_perm(pairs[2 * i], pairs[2 * i + 1], 0x7531);
  }
  return m;
}

// __byte_perm without its mask of the selector: bit 3 of a selector's nibble spreads the sign of the byte it picks.
__device__ __forceinline__ uint32_t permute(uint32_t x, uint32_t y, uint32_t select) {
  uint32_t result;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(result) : "r"(x), "r"(y), "r"(select));
  return result;
}

// The eight values of a word of codes, as FP16 pairs: code c is magnitude c - 8, or -(magnitude 7 - c) below 8. Magnitude i
// lies at i ^ place, and order has 7 ^ place in every nibble.
constexpr uint32_t kNibbles = 0x11111111u;
__device__ __forceinline__ void rotor_values(uint32_t codes, const Magnitudes& m, uint32_t order, uint32_t (&v)[4]) {
  const uint32_t at = codes ^ ((codes >> 3 & kNibbles) * 15u) ^ order;  // 15 in every nibble from 8 on, which clears its bit 3
  const uint32_t up = codes << 4;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint32_t select = at >> (16 * i);
    const uint32_t low = permute(m.low[0], m.low[1], select), high = permute(m.high[0], m.high[1], select);
    const uint32_t positive = permute(up, codes, i ? 0xfbeau : 0xd9c8u);  // 255 in the byte of every code from 8 on
    const uint32_t top = high | (~positive & 0x80808080u);
    v[2 * i] = permute(low, top, 0x5140);
    v[2 * i + 1] = permute(low, top, 0x7362);
  }
}

// Four codes of a window row (two's complement bytes) as FP16 pairs of code * 2^E, the first two codes in x: with its sign
// bit turned a byte is code + 128, which the byte before it makes the FP16 value 2^E (1024 + 128 + code). Nothing is rounded.
template <int E>
__device__ __forceinline__ uint2 code_pairs(uint32_t codes) {
  constexpr uint32_t high = uint32_t(25 + E) << 2, bias = (high << 8 | 0x80u) * 0x10001u;
  static_assert(E >= -24 && E <= 5, "a normal FP16 exponent");
  const uint32_t shifted = codes ^ 0x80808080u;
  const uint32_t lo = __byte_perm(shifted, high, 0x4140), hi = __byte_perm(shifted, high, 0x4342);
  const __half2 x = __hsub2(*reinterpret_cast<const __half2*>(&lo), *reinterpret_cast<const __half2*>(&bias));
  const __half2 y = __hsub2(*reinterpret_cast<const __half2*>(&hi), *reinterpret_cast<const __half2*>(&bias));
  return make_uint2(*reinterpret_cast<const uint32_t*>(&x), *reinterpret_cast<const uint32_t*>(&y));
}

// The scale of coordinate `dim` of a window row, twice.
__device__ __forceinline__ uint32_t window_scale(const uint8_t* row, int dim) {
  const uint32_t word = load_scale_word(row + kDim + sizeof(uint32_t) * (dim / kRotorGroup));
  return __byte_perm(word, word, dim % kRotorGroup < kRotorHalf ? 0x1010 : 0x3232);
}

// FP16(code * scale) of four codes that share a scale.
__device__ __forceinline__ uint2 window_values(uint32_t codes, uint32_t scale2) {
  const uint2 c = code_pairs<0>(codes);
  const __half2 s = *reinterpret_cast<const __half2*>(&scale2);
  const __half2 x = __hmul2(*reinterpret_cast<const __half2*>(&c.x), s), y = __hmul2(*reinterpret_cast<const __half2*>(&c.y), s);
  return make_uint2(*reinterpret_cast<const uint32_t*>(&x), *reinterpret_cast<const uint32_t*>(&y));
}

// A row's values as the packed readers form them, by one CTA.
__global__ void decode_current(const uint8_t* packed, uint32_t* decoded) {
  static_assert(4 * kThreads == kDim, "four codes a thread");
  const uint8_t* src = packed + blockIdx.x * kWindowRow;
  const uint2 v = window_values(load_scale_word(src + 4 * threadIdx.x), window_scale(src, 4 * threadIdx.x));
  uint32_t* dst = decoded + blockIdx.x * (kDim / 2) + 2 * threadIdx.x;
  dst[0] = v.x;
  dst[1] = v.y;
}

// A key's row: its address, with bit 0 set if the key is used. An unused key has the address 0, or with RotorQuant rows one
// that holds a row (this step's first window row), which spares the readers a branch.
template <bool Rotor>
__device__ __forceinline__ uint64_t describe(const Args& a, int key, int64_t t, int64_t r,
                                             int64_t position, bool live, int64_t s0,
                                             int64_t start, int64_t slot, const half* decoded) {
  const auto used = [](const void* row) { return reinterpret_cast<uint64_t>(row) | 1ull; };
  if (live && key < kWindow) {
    const int64_t at = position - kWindow + 1 + key;
    if (at >= a.window_from) {
      if (Rotor && decoded) return used(decoded + (s0 + (at - start)) * kDim);
      constexpr int row_bytes = Rotor ? kWindowRow : kDim * sizeof(half);
      return used(at >= start ? static_cast<const uint8_t*>(a.values) + (s0 + (at - start)) * row_bytes
                              : static_cast<const uint8_t*>(a.ring) + (slot * kRing + (at & (kRing - 1))) * row_bytes);
    }
  } else if (live) {
    const int64_t index = a.topk[t * a.topk_count + key - kWindow];
    if (index >= 0 && index < (position + 1) >> a.ratio_log) {
      const int64_t column = index >> a.rows_log;
      const int64_t page = !Rotor || column < a.table_columns ? a.table[r * a.table_stride + column] : -1;
      constexpr int row_bytes = Rotor ? kRotorRow : kLegacyRow;
      if (page >= 0 && (!Rotor || page < a.pages))
        return used(a.cache + page * a.page_bytes + a.offset + (index & ((1 << a.rows_log) - 1)) * row_bytes);
    }
  }
  return Rotor && !(decoded && key < kWindow) ? reinterpret_cast<uint64_t>(a.values) : 0;
}

__device__ __forceinline__ const uint8_t* row_of(uint64_t d) { return reinterpret_cast<const uint8_t*>(d & ~1ull); }

// A key's row: FP16 values, E2M1 codes with E4M3 scales (kv_pack), or RotorQuant's 4-bit (pages) or 8-bit (window) codes.
enum class Row { kHalf, kE2m1, kRotor4, kRotor8 };
template <bool Rotor>
constexpr Row kWindowKeys = Rotor ? Row::kRotor8 : Row::kHalf;
template <bool Rotor>
constexpr Row kPageKeys = Rotor ? Row::kRotor4 : Row::kE2m1;

// The bytes of a RotorQuant row's codes, which its half groups' scales follow.
template <bool WINDOW>
constexpr int kCodesOf = WINDOW ? kDim : kCodeBytes;

// tile_scores of a RotorQuant row. A half group's codes and scale are loaded while the one before it is multiplied.
template <bool WINDOW>
__device__ __forceinline__ void packed_scores(const uint8_t* row, const half* qa, float (&lo)[8]) {
  constexpr int kHalves = kDim / kRotorHalf, kBytes = kCodesOf<WINDOW> / kHalves, kLoads = kBytes / 16;
  Codes16 next[kLoads];
  uint32_t next_scale = load_scale(row + kCodesOf<WINDOW>);
#pragma unroll
  for (int i = 0; i < kLoads; ++i) next[i] = load_codes(row + 16 * i);
#pragma unroll 1
  for (int group = 0; group < kHalves; ++group) {
    Codes16 codes[kLoads];
#pragma unroll
    for (int i = 0; i < kLoads; ++i) codes[i] = next[i];
    const uint32_t scale = next_scale;
    if (group + 1 < kHalves) {
#pragma unroll
      for (int i = 0; i < kLoads; ++i) next[i] = load_codes(row + (group + 1) * kBytes + 16 * i);
      next_scale = load_scale(row + kCodesOf<WINDOW> + 2 * (group + 1));
    }
    const uint2* q = reinterpret_cast<const uint2*>(qa + group * kRotorHalf);
    if constexpr (WINDOW) {
#pragma unroll
      for (int j = 0; j < kRotorHalf / 4; ++j) {
        const uint2 k = window_values(codes[j / 4].word[j % 4], scale * 0x10001u);
        mma_rc(lo, q[j].x, q[j].y, k.x, k.y);
      }
    } else {
      uint32_t pairs[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) pairs[i] = magnitude_pair(i, scale);
      const Magnitudes m = magnitudes(pairs);
#pragma unroll
      for (int j = 0; j < kRotorHalf / 8; ++j) {
        uint32_t k[4];
        rotor_values(codes[j / 4].word[j % 4], m, 7u * kNibbles, k);
        mma_rc(lo, q[2 * j].x, q[2 * j].y, k[0], k[1]);
        mma_rc(lo, q[2 * j + 1].x, q[2 * j + 1].y, k[2], k[3]);
      }
    }
  }
}

// Scores of one 32-key tile (8 heads x 32 keys, C layout) for this lane's key d. Those of an unused key are not read.
template <Row R>
__device__ __forceinline__ void tile_scores(uint64_t d, const half* qa, float (&lo)[8]) {
#pragma unroll
  for (int e = 0; e < 8; ++e) lo[e] = 0.f;
  if constexpr (R == Row::kRotor8 || R == Row::kRotor4) {
    packed_scores<R == Row::kRotor8>(row_of(d), qa, lo);
  } else if constexpr (R == Row::kHalf) {
    const uint4* src = reinterpret_cast<const uint4*>(row_of(d));
    uint4 nxt = d ? __ldg(src) : make_uint4(0, 0, 0, 0);
#pragma unroll 4
    for (int c = 0; c < kDim / 8; ++c) {
      const uint4 v = nxt;
      if (c + 1 < kDim / 8) nxt = d ? __ldg(src + c + 1) : make_uint4(0, 0, 0, 0);
      const uint2 a0 = *reinterpret_cast<const uint2*>(qa + 8 * c);
      const uint2 a1 = *reinterpret_cast<const uint2*>(qa + 8 * c + 4);
      mma_rc(lo, a0.x, a0.y, v.x, v.y);
      mma_rc(lo, a1.x, a1.y, v.z, v.w);
    }
  } else {  // 256 B of E2M1 codes, 32 E4M3 scales
    const uint8_t* row = row_of(d);
    uint2 nxt = d ? __ldg(reinterpret_cast<const uint2*>(row)) : make_uint2(0, 0);
#pragma unroll 1
    for (int four = 0; four < kDim / 16; four += 4) {
      const uint32_t scales = d ? load_scale_word(row + 256 + four) : 0u;
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const int c = four + g;
        const uint2 v = nxt;
        if (c + 1 < kDim / 16) nxt = d ? __ldg(reinterpret_cast<const uint2*>(row) + c + 1) : make_uint2(0, 0);
        const uint32_t s2 = splat_scale((scales >> (8 * g)) & 0xffu);
#pragma unroll
        for (int j = 0; j < 4; ++j) {  // k-step: dims 16c + 4j .. + 3
          const uint32_t word = j < 2 ? v.x : v.y;
          uint32_t k0, k1;
          dequant4((word >> (16 * (j & 1))) & 0xffffu, s2, k0, k1);
          const uint2 a0 = *reinterpret_cast<const uint2*>(qa + 16 * c + 4 * j);
          mma_rc(lo, a0.x, a0.y, k0, k1);
        }
      }
    }
  }
}

// pv_steps of RotorQuant rows. A step's codes and scale are loaded kAhead steps before they are multiplied. An unused key's
// probability is 0: its values need only be finite, which a scale of 0 makes them.
template <bool WINDOW>
__device__ __forceinline__ void packed_values(const uint64_t* desc, const half* pa, int ks0, int ks1, int dbase, int kr,
                                              float (&o)[4][8]) {
  constexpr int kAhead = WINDOW ? 2 : 4;
  static_assert(kWindow / 4 % kAhead == 0 && 512 / 4 % kAhead == 0, "whole groups of steps");
  struct {
    std::conditional_t<WINDOW, Codes16, uint2> codes;
    uint32_t scale;
  } ahead[kAhead];
  const auto load = [&](int i, int ks) {
    const uint64_t d = desc[4 * ks + kr];
    const uint8_t* row = row_of(d);
    if constexpr (WINDOW) ahead[i].codes = load_codes(row + dbase);
    else ahead[i].codes = rotor_codes(row + dbase / 2);
    ahead[i].scale = load_scale(row + kCodesOf<WINDOW> + 2 * (dbase / kRotorHalf)) * (uint32_t(d) & 1u);
  };
  // Four lanes share a page key's half group and round two of its magnitudes each: pair own; pair own ^ i lies i pairs on.
  const int lane = threadIdx.x & 31, own = (lane >> 2 & 1) * 2 + (lane >> 4);
  const uint32_t order = (7u ^ (2u * own)) * kNibbles;
#pragma unroll
  for (int i = 0; i < kAhead; ++i) load(i, ks0 + i);
#pragma unroll 1
  for (int ks = ks0; ks < ks1; ks += kAhead) {
#pragma unroll
    for (int i = 0; i < kAhead; ++i) {
      const auto step = ahead[i];
      if (ks + kAhead < ks1) load(i, ks + kAhead + i);
      const uint2 p = *reinterpret_cast<const uint2*>(pa + 4 * (ks + i));
      if constexpr (WINDOW) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint2 k = window_values(step.codes.word[j], step.scale * 0x10001u);
          mma_rr(o[j], p.x, p.y, k.x, k.y);
        }
      } else {
        const uint32_t pair = magnitude_pair(own, step.scale);
        const uint32_t pairs[4] = {pair, __shfl_xor_sync(0xffffffffu, pair, 16), __shfl_xor_sync(0xffffffffu, pair, 4),
                                   __shfl_xor_sync(0xffffffffu, pair, 20)};
        const Magnitudes m = magnitudes(pairs);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          uint32_t k[4];
          rotor_values(j ? step.codes.y : step.codes.x, m, order, k);
          mma_rr(o[2 * j], p.x, p.y, k[0], k[1]);
          mma_rr(o[2 * j + 1], p.x, p.y, k[2], k[3]);
        }
      }
    }
  }
}

// out[8 x 128-dim warp slice] += P[:, keys 4 ks0 .. 4 ks1) . K.
template <Row R>
__device__ __forceinline__ void pv_steps(const uint64_t* desc, const half* pa, int ks0, int ks1, int dbase, int kr,
                                         float (&o)[4][8]) {
  if constexpr (R == Row::kRotor8 || R == Row::kRotor4) {
    packed_values<R == Row::kRotor8>(desc, pa, ks0, ks1, dbase, kr, o);
  } else {
#pragma unroll 2
    for (int ks = ks0; ks < ks1; ++ks) {
      const uint64_t d = desc[4 * ks + kr];
      uint32_t b[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      if constexpr (R == Row::kHalf) {
        if (d) {
          const uint4* src = reinterpret_cast<const uint4*>(reinterpret_cast<const half*>(row_of(d)) + dbase);
          const uint4 v0 = __ldg(src), v1 = __ldg(src + 1);
          b[0] = v0.x; b[1] = v0.y; b[2] = v0.z; b[3] = v0.w;
          b[4] = v1.x; b[5] = v1.y; b[6] = v1.z; b[7] = v1.w;
        }
      } else if (d) {
        const uint8_t* row = row_of(d);
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(row + dbase / 2));
        const uint32_t s2 = splat_scale(__ldg(row + 256 + dbase / 16));
        dequant4(v.x & 0xffffu, s2, b[0], b[1]);
        dequant4(v.x >> 16, s2, b[2], b[3]);
        dequant4(v.y & 0xffffu, s2, b[4], b[5]);
        dequant4(v.y >> 16, s2, b[6], b[7]);
      }
      const uint2 a0 = *reinterpret_cast<const uint2*>(pa + 4 * ks);
#pragma unroll
      for (int j = 0; j < 4; ++j) mma_rr(o[j], a0.x, a0.y, b[2 * j], b[2 * j + 1]);
    }
  }
}

__device__ __forceinline__ void load_query(const Args& a, int64_t t, half* qs) {
  for (int i = threadIdx.x; i < kHeads * kDim / 8; i += kThreads) {
    const int h = i / (kDim / 8), c = (i % (kDim / 8)) * 8;
    *reinterpret_cast<uint4*>(&qs[h * kQLd + c]) =
        __ldg(reinterpret_cast<const uint4*>(a.query + (t * kHeads + h) * kDim + c));
  }
}

// C element e (0..7) of a lane: head crow + ((e & 2) ? 2 : 0), key cbase + (e & 4) + (e & 1).
__device__ __forceinline__ int slot_of(int e) { return (e >> 1) & 1; }

// C element (head, dim) of P.K accumulator o[j][e] for this lane.
__device__ __forceinline__ int out_head(int lane, int e) { return (lane & 1) + ((lane >> 4) << 2) + (e & 2); }
__device__ __forceinline__ int out_dim(int lane, int warp, int j, int e) {
  // logical column 8 qp + (lane & 2) + (e & 4) + (e & 1) = B lane (qp, h' = (e & 4) >> 2), element
  // (lane & 2) + (e & 1)  ->  dim 128 w + 16 (2 qp + h') + 4 j + (lane & 2) + (e & 1).
  return 128 * warp + 16 * (2 * ((lane >> 2) & 3) + ((e & 4) >> 2)) + 4 * j + (lane & 2);
}

__device__ __forceinline__ void store_out(const Args& a, int64_t t, const float (&o)[4][8]) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  half* out = a.out + t * kHeads * kDim;
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int e = 0; e < 8; e += 2)
      *reinterpret_cast<__half2*>(out + out_head(lane, e) * kDim + out_dim(lane, warp, j, e)) =
          __floats2half2_rn(o[j][e], o[j][e + 1]);
}

template <int W, bool Rotor, bool DecodeCurrent>
__global__ __launch_bounds__(kThreads, 6) void attend_kernel(Args a) {
  using G = Geo<W>;
  extern __shared__ __align__(16) unsigned char smem[];
  half* qs = reinterpret_cast<half*>(smem);   // [8][kQLd]   (phase 1)
  half* ps = reinterpret_cast<half*>(smem);   // [8][kPLd]   (phases 2-3, same bytes)
  float* red = reinterpret_cast<float*>(smem + G::kBuf);  // [2][kWarps][8]
  uint64_t* desc = reinterpret_cast<uint64_t*>(smem + G::kBuf + G::kRed);  // [W]
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const Token k = token_of<Rotor>(a, a.first + blockIdx.x);
  // Keep the original packed path for the first 127 queries of a resumed
  // request. This choice is uniform for the CTA, including every MMA lane.
  const bool decoded_window = DecodeCurrent && k.live && (k.start == 0 || k.position - k.start >= kWindow - 1);
  const half* decoded = decoded_window ? a.decoded : nullptr;
  load_query(a, k.t, qs);
  for (int i = threadIdx.x; i < W; i += kThreads)
    desc[i] = describe<Rotor>(a, i, k.t, k.r, k.position, k.live, k.s0, k.start, k.slot, decoded);
  __syncthreads();

  // ---------------- phase 1: scores, 8 heads x 32 keys per tile, in registers
  const int arow = (lane & 3) + ((lane >> 4) << 2);                      // A row = head
  const int bkey = ((lane & 12) << 1) + (lane & 3) + ((lane >> 4) << 2);  // B column = key in tile
  float sc[G::kTilesPerWarp][8];
  static_assert(kWindow == kWarps * 32, "a warp's first tile is of the window");
#pragma unroll
  for (int i = 0; i < G::kTilesPerWarp; ++i) {
    const uint64_t d = desc[(warp + i * kWarps) * 32 + bkey];
    if (i > 0)
      tile_scores<kPageKeys<Rotor>>(d, qs + arow * kQLd, sc[i]);
    else if (decoded_window)
      tile_scores<Row::kHalf>(d, qs + arow * kQLd, sc[i]);
    else
      tile_scores<kWindowKeys<Rotor>>(d, qs + arow * kQLd, sc[i]);
  }

  // ---------------- phase 2: _sink_softmax
  const int crow = (lane & 1) + ((lane >> 4) << 2);
  const int cbase = ((lane & 12) << 1) + (lane & 2);
  float mx[2] = {-INFINITY, -INFINITY};  // heads crow, crow + 2
#pragma unroll
  for (int i = 0; i < G::kTilesPerWarp; ++i) {
    const int tile = warp + i * kWarps;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int col = tile * 32 + cbase + (e & 4) + (e & 1);
      const float v = desc[col] & 1 ? __fmul_rn(sc[i][e], a.scale) : -INFINITY;
      sc[i][e] = v;
      mx[slot_of(e)] = fmaxf(mx[slot_of(e)], v);
    }
  }
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    mx[j] = fmaxf(mx[j], __shfl_xor_sync(0xffffffffu, mx[j], 2));
    mx[j] = fmaxf(mx[j], __shfl_xor_sync(0xffffffffu, mx[j], 4));
    mx[j] = fmaxf(mx[j], __shfl_xor_sync(0xffffffffu, mx[j], 8));
  }
  const int heads2[2] = {crow, crow + 2};
  if ((lane & 14) == 0) {
#pragma unroll
    for (int j = 0; j < 2; ++j) red[warp * kHeads + heads2[j]] = mx[j];
  }
  __syncthreads();  // also: every warp is done reading qs
  float m[2], sum[2] = {0.f, 0.f};
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    m[j] = a.sink[heads2[j]];
#pragma unroll
    for (int w = 0; w < kWarps; ++w) m[j] = fmaxf(m[j], red[w * kHeads + heads2[j]]);
  }
#pragma unroll
  for (int i = 0; i < G::kTilesPerWarp; ++i) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float x = ex2_approx(__fmul_rn(__fsub_rn(sc[i][e], m[slot_of(e)]), kLog2e));
      sc[i][e] = x;
      sum[slot_of(e)] += x;
    }
  }
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    sum[j] += __shfl_xor_sync(0xffffffffu, sum[j], 2);
    sum[j] += __shfl_xor_sync(0xffffffffu, sum[j], 4);
    sum[j] += __shfl_xor_sync(0xffffffffu, sum[j], 8);
  }
  float* red2 = red + kWarps * kHeads;
  if ((lane & 14) == 0) {
#pragma unroll
    for (int j = 0; j < 2; ++j) red2[warp * kHeads + heads2[j]] = sum[j];
  }
  __syncthreads();
  float den[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) s += red2[w * kHeads + heads2[j]];
    den[j] = __fadd_rn(s, ex2_approx(__fmul_rn(__fsub_rn(a.sink[heads2[j]], m[j]), kLog2e)));
  }
#pragma unroll
  for (int i = 0; i < G::kTilesPerWarp; ++i) {
    const int tile = warp + i * kWarps;
#pragma unroll
    for (int e = 0; e < 8; e += 2) {
      const int col = tile * 32 + cbase + (e & 4);
      const __half2 p = __halves2half2(__float2half_rn(div_full(sc[i][e], den[slot_of(e)])),
                                       __float2half_rn(div_full(sc[i][e + 1], den[slot_of(e)])));
      *reinterpret_cast<__half2*>(&ps[heads2[slot_of(e)] * G::kPLd + col]) = p;
    }
  }
  __syncthreads();

  // ---------------- phase 3: out = P . K (V = K), warp w: dims [128 w, 128 w + 128)
  const int qp = (lane >> 2) & 3, hh = lane >> 4, kr = lane & 3;
  const int dbase = 128 * warp + 16 * (2 * qp + hh);  // this lane's 16 contiguous B dims
  float o[4][8];
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e) o[j][e] = 0.f;
  const half* pa = ps + arow * G::kPLd;
  if (decoded_window)
    pv_steps<Row::kHalf>(desc, pa, 0, kWindow / 4, dbase, kr, o);
  else
    pv_steps<kWindowKeys<Rotor>>(desc, pa, 0, kWindow / 4, dbase, kr, o);
  if constexpr (W > kWindow) pv_steps<kPageKeys<Rotor>>(desc, pa, kWindow / 4, W / 4, dbase, kr, o);
  store_out(a, k.t, o);
}

template <int W, bool Rotor, bool DecodeCurrent>
void launch_w(const Args& a, int tokens, cudaStream_t stream) {
  static bool carved = false;
  if (!carved) {
    // Prefer the 96 KiB shared configuration (6 CTAs x ~16 KB per SM); a hint only.
    (void)cudaFuncSetAttribute(attend_kernel<W, Rotor, DecodeCurrent>, cudaFuncAttributePreferredSharedMemoryCarveout,
                               int(cudaSharedmemCarveoutMaxShared));
    (void)cudaGetLastError();
    carved = true;
  }
  attend_kernel<W, Rotor, DecodeCurrent><<<tokens, kThreads, Geo<W>::kShared, stream>>>(a);
}

template <bool Rotor, bool DecodeCurrent = false>
void launch(const Args& a, int tokens, cudaStream_t stream) {
  if (a.topk) launch_w<kWindow + 512, Rotor, DecodeCurrent>(a, tokens, stream);
  else launch_w<kWindow, Rotor, DecodeCurrent>(a, tokens, stream);
}

// ================ split attention: steps of few rows over RotorQuant H64 rings and pages, decode rows and a prompt's up to
// target.py's SPLIT_MAX_COMPRESSED and SPLIT_MAX_WINDOW (attend's contract, two launches)
//
// attend_kernel gives a token one CTA of four warps, so a step of fewer rows than the GPU has CTAs leaves most of it
// idle and takes a CTA's latency however few the rows. Here a token spreads over W / 32 + 8 CTAs:
//   split_scores  one CTA per 32 keys, a tile, all of the window or all of the pages: warp w takes coordinates
//                 [128 w, 128 w + 128). Writes the scores, the keys' row addresses and, per tile, each head's largest score
//                 m_c, sum_c = sum exp(s - m_c) and each 64-value half group's largest r of a key (kStats floats).
//   split_values  one CTA per 64 output coordinates (a half group, one scale a key): warp w takes the window's keys
//                 [16 w, + 16) and of the selected ones [64 w, + 64). m = max(sink, m_c) and den = sum_c exp(m_c - m)
//                 sum_c + exp(sink - m) come from the tiles. Its reads are three trips to memory, whatever the number of
//                 keys: the keys' addresses and the tiles' statistics, the keys' scale words and scores, their codes. Each
//                 value in flight has a register of its own, so that no read waits for one that it does not need.
// A key's value is u * r: of the pages a centroid times the scale, of the window code / 64 times 64 * scale, so that both
// have r near the half group's RMS and |u| below 2.75. Both kernels keep r out of the tensor-core operand: the FP16
// fragments hold f u, split_scores multiplies each half group's FP32 partial by the key's r / f, and split_values folds
// that into the probability, p * r / f * 2^14 / 2^e with 2^e the largest r of the row's keys in the half group rounded
// down to a power of two, rounded once to FP16; the FP32 output takes 2^e / 2^14 back.
//   Window: f = 1, and code / 64 is exact in FP16 (code_pairs).
//   Pages: f = kSpread, the factor in [1, 2) at which the 16 products with the centroids round to FP16 best (relative error
//   at most 0.19 * 2^-11, root mean square 0.12 * 2^-11; 0.65 and 0.40 at 1), by byte permutes from the eight rounded
//   magnitudes (rotor_values): no lookup in memory and no conversion.
// So a product carries one FP16 rounding, that of the probability (at most 2^-11 of it; of a page's key up to 1.19 * 2^-11
// with the centroid's), where attend_kernel's FP16(p) * FP16(u * r) carries two. As r / f < 2 * 2^e and p <= 1, the operand
// stays below 2^15, and the 2^14 keeps it out of the FP16 subnormals down to p = 2^-28 for a key with r = 2^e, where FP16(p)
// loses it below 2^-14.
// A token's result is a fixed function of its own rows (any batch): sums are fixed trees over warps, tiles and lanes.
constexpr int kTile = 32, kStats = 3 * kHeads, kHalfGroups = kDim / kRotorHalf;
static_assert(kHalfGroups == kHeads, "a stats row is three groups of eight floats");

struct Split {
  float* scores;     // [N][W][8]
  uint64_t* rows;    // [N][W] key row addresses, 0 unused
  float* stats;      // [N][W / 32][kStats]
};
constexpr int kWindowTiles = kWindow / kTile, kUnit = 6;  // a window code's fragment is code * 2^-kUnit
constexpr float kUnitScale = 1 << kUnit;

template <int W>
Split split_views(uint8_t* work, int tokens) {
  float* scores = reinterpret_cast<float*>(work);
  uint64_t* rows = reinterpret_cast<uint64_t*>(scores + int64_t(tokens) * W * kHeads);
  return {scores, rows, reinterpret_cast<float*>(rows + int64_t(tokens) * W)};
}

int64_t split_bytes(bool compressed, int tokens) {
  const int64_t w = compressed ? kWindow + 512 : kWindow;
  return tokens * (w * (kHeads * sizeof(float) + sizeof(uint64_t)) + w / kTile * kStats * sizeof(float));
}

constexpr float kSpread = 1.3338508605957031f;

__device__ __forceinline__ float exp_of(float x) { return ex2_approx(__fmul_rn(x, kLog2e)); }

// The largest, or the sum, of a warp's v[i] for each i. The N reductions run side by side: each is a chain of five shuffles.
template <int N>
__device__ __forceinline__ void warp_max(float (&v)[N]) {
#pragma unroll
  for (int step = 16; step; step >>= 1)
#pragma unroll
    for (int i = 0; i < N; ++i) v[i] = fmaxf(v[i], __shfl_xor_sync(0xffffffffu, v[i], step));
}

template <int N>
__device__ __forceinline__ void warp_sum(float (&v)[N]) {
#pragma unroll
  for (int step = 16; step; step >>= 1)
#pragma unroll
    for (int i = 0; i < N; ++i) v[i] = __fadd_rn(v[i], __shfl_xor_sync(0xffffffffu, v[i], step));
}

// The FP16 fragments of eight coordinates of a page's key, one word of codes. Magnitude i is FP16(kSpread * centroid
// 8 + i), its low byte in m.low and its high byte in m.high.
__device__ __forceinline__ void fragments(uint32_t codes, uint32_t (&k)[4]) {
  constexpr Magnitudes m = {{0x0702247bu, 0x4a8551b4u}, {0x3d3b3831u, 0x4341403eu}};
  rotor_values(codes, m, 7u * kNibbles, k);
}

// Codes of 16 coordinates of a key, and the FP16 fragments of the eight from 8 j.
__device__ __forceinline__ void fragments(const uint2& codes, int j, uint32_t (&k)[4]) {
  fragments(j ? codes.y : codes.x, k);
}
__device__ __forceinline__ void fragments(const Codes16& codes, int j, uint32_t (&k)[4]) {
  const uint2 x = code_pairs<-kUnit>(codes.word[2 * j]), y = code_pairs<-kUnit>(codes.word[2 * j + 1]);
  k[0] = x.x;
  k[1] = x.y;
  k[2] = y.x;
  k[3] = y.y;
}

// split_scores of a tile of the window or of the pages: d the lane's key, qs and used the CTA's scratch.
template <int W, bool WINDOW>
__device__ __forceinline__ void score_tile(const Args& a, const Split& s, int bkey, uint64_t d, half* qs, uint32_t* used) {
  float* part = reinterpret_cast<float*>(qs);  // [4 warps][8 heads][32 keys], over the query once it is read
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, tile = blockIdx.x;
  const int arow = (lane & 3) + ((lane >> 4) << 2);  // A row = head
  const uint8_t* row = readable(a, d);
  std::conditional_t<WINDOW, Codes16, uint2> codes[8];  // of coordinates 128 warp + 16 i .. + 15
  const auto load = [&](int i) {
    if constexpr (WINDOW) codes[i] = load_codes(row + kRotorGroup * warp + 16 * i);
    else codes[i] = page_codes(row + kRotorGroup / 2 * warp + 8 * i);
  };
#pragma unroll
  for (int i = 0; i < 8; ++i)
    if (!WINDOW || (i & 3) != 3) load(i);
  const uint32_t word = load_scale_word(row + (WINDOW ? kDim : kCodeBytes) + sizeof(uint32_t) * warp);
  float* stats = s.stats + (int64_t(blockIdx.y) * (W / kTile) + tile) * kStats;
  if (warp == 0) {
    used[bkey] = d != 0;
    s.rows[int64_t(blockIdx.y) * W + tile * kTile + bkey] = d;
  }
  __syncthreads();  // for the query and `used`; the reads are on their way
  // All 32 words of a window key at once are more than the launch bound's 64 registers hold: each half group's last follow.
  if constexpr (WINDOW) {
    load(3);
    load(7);
  }
  float largest[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) largest[j] = d ? p1_rq4::half_group_scale(__uint_as_float(word), j) : 0.f;
  warp_max(largest);
  if (lane == 0) {
#pragma unroll
    for (int j = 0; j < 2; ++j) stats[2 * kHeads + 2 * warp + j] = WINDOW ? __fmul_rn(largest[j], kUnitScale) : largest[j];
  }

  float acc[2][8];  // one accumulator per half group
#pragma unroll
  for (int j = 0; j < 2; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[j][e] = 0.f;
  const half* qa = qs + arow * kQLd + kRotorGroup * warp;
#pragma unroll
  for (int i = 0; i < kRotorHalf / 8; ++i) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {  // coordinates 64 j + 8 i .. + 7
      uint32_t k[4];
      fragments(codes[4 * j + i / 2], i & 1, k);
      const uint2* q = reinterpret_cast<const uint2*>(qa + kRotorHalf * j + 8 * i);
      mma_rc(acc[j], q[0].x, q[0].y, k[0], k[1]);
      mma_rc(acc[j], q[1].x, q[1].y, k[2], k[3]);
    }
  }
  const int crow = (lane & 1) + ((lane >> 4) << 2);
  const int cbase = ((lane & 12) << 1) + (lane & 2);
  float value[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    if (e & 2) continue;  // the key of e and e + 2
    const int key = cbase + (e & 4) + (e & 1);
    const uint32_t w = __shfl_sync(0xffffffffu, word, (key & 3) | ((key >> 2 & 1) << 4) | ((key >> 3 & 3) << 2));
    const float s0 = p1_rq4::half_group_scale(__uint_as_float(w), 0), s1 = p1_rq4::half_group_scale(__uint_as_float(w), 1);
    value[e] = __fmaf_rn(acc[1][e], s1, __fmul_rn(acc[0][e], s0));
    value[e + 2] = __fmaf_rn(acc[1][e + 2], s1, __fmul_rn(acc[0][e + 2], s0));
  }
  __syncthreads();
#pragma unroll
  for (int e = 0; e < 8; ++e)
    part[(warp * kHeads + crow + (e & 2)) * kTile + cbase + (e & 4) + (e & 1)] = value[e];
  __syncthreads();

  // Warp w: heads 2 w and 2 w + 1, lane = key.
  float score[2], top[2], total[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const float* at = part + (2 * warp + j) * kTile + lane;
    constexpr int step = kHeads * kTile;
    const float sum = __fadd_rn(__fadd_rn(at[0], at[step]), __fadd_rn(at[2 * step], at[3 * step]));
    top[j] = score[j] = used[lane] ? __fmul_rn(sum, __fmul_rn(a.scale, WINDOW ? kUnitScale : 1.f / kSpread)) : -INFINITY;
  }
  warp_max(top);
#pragma unroll
  for (int j = 0; j < 2; ++j) total[j] = top[j] == -INFINITY ? 0.f : exp_of(__fsub_rn(score[j], top[j]));
  warp_sum(total);
  if (lane == 0) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      stats[2 * warp + j] = top[j];
      stats[kHeads + 2 * warp + j] = total[j];
    }
  }
  __stcs(reinterpret_cast<float2*>(s.scores + (int64_t(blockIdx.y) * W + tile * kTile + lane) * kHeads + 2 * warp),
         make_float2(score[0], score[1]));
}

template <int W>
__global__ __launch_bounds__(kThreads, 8) void split_scores(Args a, Split s) {
  __shared__ __align__(16) half qs[kHeads * kQLd];
  __shared__ uint32_t used[kTile];
  static_assert(sizeof(qs) >= kWarps * kHeads * kTile * sizeof(float), "the partial scores overlay the query");
  const int lane = threadIdx.x & 31, tile = blockIdx.x;
  const int64_t t = a.first + blockIdx.y;
  load_query(a, t, qs);
  const int bkey = ((lane & 12) << 1) + (lane & 3) + ((lane >> 4) << 2);  // B column = key in tile
  const uint64_t d = key_row(a, t, tile * kTile + bkey, threadIdx.x < 32);
  if (W == kWindow || tile < kWindowTiles) score_tile<W, true>(a, s, bkey, d, qs, used);
  else if constexpr (W > kWindow) score_tile<W, false>(a, s, bkey, d, qs, used);
}

constexpr int kValueWarps = 8, kValueThreads = 32 * kValueWarps;

// One stage of the inverse H64 basis (p1_rq4::quaternion<LOW, true> without its * 0.5) on a head's 64 values, by the
// warp: lane i + 16 p computes results 2 p and 2 p + 1 of quad i.
template <int LOW>
__device__ __forceinline__ float2 quad_stage(const float* x, int lane) {
  const int i = lane & 15, base = i / LOW * (4 * LOW) + i % LOW;
  const float p = x[base], b = x[base + LOW], c = x[base + 2 * LOW], d = x[base + 3 * LOW], n = -p;
  return lane < 16 ? make_float2(__fadd_rn(__fadd_rn(__fadd_rn(p, b), c), d), __fsub_rn(__fadd_rn(__fadd_rn(n, b), c), d))
                   : make_float2(__fadd_rn(__fadd_rn(__fsub_rn(n, b), c), d), __fadd_rn(__fsub_rn(__fadd_rn(n, b), c), d));
}

template <int LOW>
__device__ __forceinline__ void quad_store(float* x, int lane, float2 v) {
  const int i = lane & 15, base = i / LOW * (4 * LOW) + i % LOW + (lane < 16 ? 0 : 2 * LOW);
  x[base] = v.x;
  x[base + LOW] = v.y;
}

// rotate_rope_qdq (ds41_rotor_rope.cu) of head `warp`'s output values x[64], coordinates [first, first + 64), from
// their FP32 sums instead of FP16 roundings. The last stage leaves lane i + 16 p the RoPE pair 2 i + p.
__device__ __forceinline__ void turn_back(const Turn& turn, float* x, int lane, int first, int64_t row, __half2* out) {
  float2 v = quad_stage<16>(x, lane);
  __syncwarp();
  quad_store<16>(x, lane, v);
  __syncwarp();
  v = quad_stage<4>(x, lane);
  __syncwarp();
  quad_store<4>(x, lane, v);
  __syncwarp();
  v = quad_stage<1>(x, lane);
  const int pair = 2 * (lane & 15) + (lane >> 4);
  float e = __half2float(__float2half_rn(__fmul_rn(v.x, 0.125f))), o = __half2float(__float2half_rn(__fmul_rn(v.y, 0.125f)));
  if (__any_sync(0xffffffffu, !isfinite(e) || !isfinite(o))) {
    atomicOr(turn.status, 1);
    atomicCAS(turn.status + 1, -2, turn.layer);
    asm volatile("trap;");
  }
  if (first % kDim == kDim - kRotorHalf) {
    const float c = turn.rope[row * 64 + pair], sn = turn.rope[row * 64 + 32 + pair];
    const float even = __fadd_rn(__fmul_rn(e, c), __fmul_rn(o, sn)), odd = __fsub_rn(__fmul_rn(o, c), __fmul_rn(e, sn));
    e = __half2float(__float2half_rn(even));
    o = __half2float(__float2half_rn(odd));
  }
  float largest = fmaxf(fabsf(e), fabsf(o));  // of the 32-value QDQ group: lanes with this bit 3
#pragma unroll
  for (int step = 1; step <= 16; step <<= 1)
    if (step != 8) largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, step));
  const float scale = ds41_rotor::qdq_scale(largest), inverse = ds41_rotor::qdq_inverse(scale);
  out[first / 2 + pair] = __halves2half2(ds41_rotor::qdq_value(e, scale, inverse), ds41_rotor::qdq_value(o, scale, inverse));
}

template <int W, bool TURN>
__global__ __launch_bounds__(kValueThreads, 4) void split_values(Args a, Split s, Turn turn) {
  constexpr int J = 2;  // accumulators per lane, 32 output coordinates each
  constexpr int kPLd = W + 8, kNear = kWindow / kValueWarps, kFar = (W - kWindow) / kValueWarps;  // keys a warp: window, pages
  constexpr int kOperands = kHeads * kPLd * sizeof(half) + W * sizeof(uint64_t);
  constexpr int kPartials = kValueThreads * 8 * J * sizeof(float);
  __shared__ __align__(16) unsigned char smem[kOperands > kPartials ? kOperands : kPartials];
  __shared__ float soft[kHeads][2];
  __shared__ float turned[TURN ? kHeads : 1][kRotorHalf];
  half* ps = reinterpret_cast<half*>(smem);                                               // [8][kPLd]
  uint64_t* rows = reinterpret_cast<uint64_t*>(smem + kHeads * kPLd * sizeof(half));      // [W]
  float* red = reinterpret_cast<float*>(smem);                                            // [warp][lane][8 J], after both
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int64_t at = blockIdx.y;
  const int first = blockIdx.x * kRotorHalf, group = first / kRotorHalf;  // output coordinates and their half group

  // A thread makes the probabilities of heads 4 (tid & 1) .. + 3 for kShare keys, tid / 2 + 128 i: of the window if i is 0.
  constexpr int kShare = W / kWindow, kQuad = kHeads / 2;
  static_assert(2 * kWindow == kValueThreads && W % kWindow == 0);
  const int half_heads = kQuad * (tid & 1);
  const uint64_t* row_at = s.rows + at * W + (tid >> 1);
  const float4* score_at = reinterpret_cast<const float4*>(s.scores) + at * (2 * W) + tid;
  const bool ok = lane < W / kTile;
  const float* stats = s.stats + (at * (W / kTile) + (ok ? lane : 0)) * kStats;
  uint64_t row[kShare];
  float4 score[kShare];
#pragma unroll
  for (int i = 0; i < kShare; ++i) row[i] = row_at[kWindow * i];
#pragma unroll
  for (int i = 0; i < kShare; ++i) score[i] = __ldcs(score_at + kValueThreads * i);
  const float mc = ok ? stats[warp] : -INFINITY, sc = ok ? stats[kHeads + warp] : 0.f, sink = a.sink[warp];
  float largest[2] = {mc, ok ? stats[2 * kHeads + group] : 0.f};
  uint32_t word[kShare];
#pragma unroll
  for (int i = 0; i < kShare; ++i) {
    const uint8_t* const from = readable(a, row[i]);
    word[i] = load_scale_word<true>(from + (i ? kCodeBytes : kDim) + sizeof(uint32_t) * (group / 2));
    if (!(tid & 1)) rows[(tid >> 1) + kWindow * i] = reinterpret_cast<uint64_t>(from);
  }

  // Warp h: head h's softmax over the tiles (lane = tile); every warp the largest r.
  {
    warp_max(largest);
    const float m = fmaxf(largest[0], sink);
    float sum[1] = {__fmul_rn(sc, exp_of(__fsub_rn(mc, m)))};
    warp_sum(sum);
    const float den = __fadd_rn(sum[0], exp_of(__fsub_rn(sink, m)));
    if (lane == 0) {
      soft[warp][0] = m;
      soft[warp][1] = div_full(1.f, den);
    }
  }
  __syncthreads();

  const uint32_t exponent = __float_as_uint(largest[1]) & 0x7f800000u;  // 2^e; an all-zero half group: any
  const float down = exponent ? __uint_as_float(0x7f000000u - exponent + (14u << 23)) : 0.f;       // 2^(14 - e)
  const float up = exponent ? __uint_as_float(exponent - (14u << 23)) : 0.f;                       // 2^(e - 14)
  const int arow = (lane & 3) + ((lane >> 4) << 2), kr = lane & 3, qp = (lane >> 2) & 3, hh = lane >> 4;
  // This lane's 4 J coordinates of the warp's keys kr, kr + 4, ...: every warp has an eighth of the window's keys and an
  // eighth of the pages', so that all have the same work and none chooses between the formats.
  static_assert(J == 2, "4 J codes of a window row are two words, of a page's one");
  const int at_key = 4 * J * (2 * qp + hh);
  uint2 near[kNear / 4];
  uint32_t far[W > kWindow ? kFar / 4 : 1];
#pragma unroll
  for (int i = 0; i < kNear / 4; ++i)
    near[i] = rotor_codes<true>(reinterpret_cast<const uint8_t*>(rows[kNear * warp + 4 * i + kr]) + first + at_key);
  const auto load_far = [&](int i) {
    far[i] = load_scale_word<true>(reinterpret_cast<const uint8_t*>(rows[kWindow + kFar * warp + 4 * i + kr]) +
                                   (first + at_key) / 2);
  };
  // All codes beside the scores are more than the launch bound's 64 registers hold: half of the pages' follow when the
  // probabilities are stored, and arrive while the products of the others run.
#pragma unroll
  for (int i = 0; i < kFar / 8; ++i) load_far(i);
  float peak[kQuad], share[kQuad];
#pragma unroll
  for (int h = 0; h < kQuad; ++h) {
    peak[h] = soft[half_heads + h][0];
    share[h] = soft[half_heads + h][1];
  }
#pragma unroll
  for (int i = 0; i < kShare; ++i) {
    // An unused key, and no other, has the score -inf; its word is not a scale of its own.
    const float weight = score[i].x == -INFINITY
                             ? 0.f
                             : __fmul_rn(__fmul_rn(p1_rq4::half_group_scale(__uint_as_float(word[i]), group & 1), down),
                                         i ? 1.f / kSpread : kUnitScale);
    const float of[kQuad] = {score[i].x, score[i].y, score[i].z, score[i].w};
    half p[kQuad];
#pragma unroll
    for (int h = 0; h < kQuad; ++h)
      p[h] = __float2half_rn(__fmul_rn(__fmul_rn(exp_of(__fsub_rn(of[h], peak[h])), share[h]), weight));
#pragma unroll
    for (int h = 0; h < kQuad; ++h) ps[(half_heads + h) * kPLd + (tid >> 1) + kWindow * i] = p[h];
  }
#pragma unroll
  for (int i = kFar / 8; i < kFar / 4; ++i) load_far(i);
  __syncthreads();

  float o[J][8];
#pragma unroll
  for (int j = 0; j < J; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e) o[j][e] = 0.f;
  const half* pa = ps + arow * kPLd + kNear * warp;
#pragma unroll
  for (int i = 0; i < kNear / 4; ++i) {
    const uint2 p = *reinterpret_cast<const uint2*>(pa + 4 * i);
#pragma unroll
    for (int j = 0; j < J; ++j) {
      const uint2 k = code_pairs<-kUnit>(j ? near[i].y : near[i].x);
      mma_rr(o[j], p.x, p.y, k.x, k.y);
    }
  }
  pa = ps + arow * kPLd + kWindow + kFar * warp;
#pragma unroll
  for (int i = 0; i < kFar / 4; ++i) {
    const uint2 p = *reinterpret_cast<const uint2*>(pa + 4 * i);
    uint32_t k[4];
    fragments(far[i], k);
#pragma unroll
    for (int j = 0; j < J; ++j) mma_rr(o[j], p.x, p.y, k[2 * j], k[2 * j + 1]);
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < J; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e) red[(tid * J + j) * 8 + e] = o[j][e];
  __syncthreads();
  if (warp < 4 * J) {  // C elements e and e + 1 of accumulator j: two neighbouring coordinates of one head
    const int j = warp >> 2, e = 2 * (warp & 3);
    float v[2];
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      const float* from = red + (lane * J + j) * 8 + e + b;
      constexpr int step = 32 * 8 * J;
      v[b] = __fadd_rn(__fadd_rn(__fadd_rn(from[0], from[step]), __fadd_rn(from[2 * step], from[3 * step])),
                       __fadd_rn(__fadd_rn(from[4 * step], from[5 * step]), __fadd_rn(from[6 * step], from[7 * step])));
    }
    const int head = (lane & 1) + (hh << 2) + (e & 2);
    const int dim = first + 4 * J * (2 * qp + ((e & 4) >> 2)) + 4 * j + (lane & 2);
    v[0] = __fmul_rn(v[0], up);
    v[1] = __fmul_rn(v[1], up);
    if constexpr (TURN) {
      turned[head][dim - first] = v[0];
      turned[head][dim - first + 1] = v[1];
    } else {
      *reinterpret_cast<__half2*>(a.out + ((a.first + at) * kHeads + head) * kDim + dim) = __floats2half2_rn(v[0], v[1]);
    }
  }
  if constexpr (TURN) {
    static_assert(kValueWarps == kHeads, "warp h turns head h");
    __syncthreads();
    turn_back(turn, turned[warp], lane, first, a.first + at,
              reinterpret_cast<__half2*>(a.out + ((a.first + at) * kHeads + warp) * kDim));
  }
}

template <int W>
void launch_split(const Args& a, uint8_t* work, int tokens, const Turn& turn, cudaStream_t stream) {
  const Split s = split_views<W>(work, tokens);
  split_scores<W><<<dim3(W / kTile, tokens), kThreads, 0, stream>>>(a, s);
  const dim3 blocks(kHalfGroups, tokens);
  if (turn.rope) split_values<W, true><<<blocks, kValueThreads, 0, stream>>>(a, s, turn);
  else split_values<W, false><<<blocks, kValueThreads, 0, stream>>>(a, s, turn);
}

cudaError_t split_launch(const Args& a, uint8_t* work, int tokens, const Turn& turn, cudaStream_t stream) {
  if (a.topk) launch_split<kWindow + 512>(a, work, tokens, turn, stream);
  else launch_split<kWindow>(a, work, tokens, turn, stream);
  return cudaGetLastError();
}

cudaError_t attend_launch(const Args& a, bool rotor, bool decode_current, int tokens, cudaStream_t stream) {
  if (decode_current) launch<true, true>(a, tokens, stream);
  else if (rotor) launch<true>(a, tokens, stream);
  else launch<false>(a, tokens, stream);
  return cudaGetLastError();
}

cudaError_t decode_current_launch(const uint8_t* values, uint32_t* decoded, int tokens, cudaStream_t stream) {
  decode_current<<<tokens, kThreads, 0, stream>>>(values, decoded);
  return cudaGetLastError();
}

}  // namespace ds41_sparse_attention
