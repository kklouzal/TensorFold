// SPDX-License-Identifier: Apache-2.0
// What the DeepSeek-V4.1 sparse attention kernels share: the prompt rows' (ds41_sparse_attention.cu) and the decode rows'
// (ds41_attend_rows.cu). Provenance: ds41_sparse_attention.cu.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "ds41n_sparse_attention_launch.h"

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

// Each packed chunk covers 16 coordinates at an 8-byte-aligned byte address.
__device__ __forceinline__ uint2 rotor_codes(const uint8_t* bytes) {
  uint2 result;
  asm volatile("ld.global.nc.v2.b32 {%0, %1}, [%2];"
               : "=r"(result.x), "=r"(result.y) : "l"(__cvta_generic_to_global(bytes)) : "memory");
  return result;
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
  if (key < kWindow) return reinterpret_cast<uint64_t>(static_cast<const uint8_t*>(p > 0 ? a.ring : a.values) + row * kRotorRow);
  return reinterpret_cast<uint64_t>(a.cache + (row >> a.rows_log) * a.page_bytes + a.offset +
                                    (row & ((1 << a.rows_log) - 1)) * kRotorRow);
}

// Four bytes of key `key`'s row, its last read in this layer. Evict-first unless a later layer reads the row too (a.again):
// one demoted here came from memory again in each layer of its group.
__device__ __forceinline__ uint32_t load_last(const Args& a, int key, const uint8_t* bytes) {
  return a.again && key >= kWindow ? load_scale_word(bytes) : load_scale_word<true>(bytes);
}

// An unused key reads this step's first window row: its score is -inf and its probability 0 whatever that holds.
__device__ __forceinline__ const uint8_t* readable(const Args& a, uint64_t row) {
  return row ? reinterpret_cast<const uint8_t*>(row) : static_cast<const uint8_t*>(a.values);
}

constexpr float kLog2e = 1.44269502162933349609375f;  // 0x3FB8AA3B, Triton's tl.exp

}  // namespace ds41_sparse_attention
