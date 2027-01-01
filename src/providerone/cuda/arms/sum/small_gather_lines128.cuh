// SPDX-License-Identifier: Apache-2.0
// The hierarchical row all-reduce on 128-byte lines, by warps: hier128_kernel (small_gather.cu, whose header has the
// protocol's reuse-ordering, progress and bounded-wait arguments) and sm70/ds41_hc.cu, whose launch goes on from the sums.
//
// hier_allreduce_kernel's three stages and sums (bitwise), with 120
// payload bytes in 128 instead of 8 in 16. A line is what 8 consecutive threads store with one instruction, 16 bytes
// each; the last 8 bytes are its flag, this mailbox's own 64-bit generation. That such a store arrives whole, so that
// a line's flag validates all of it, is NCCL's LL128 protocol, which NCCL (2.21.5 graph/tuning.cc) enables by default
// on Volta only between NVLink neighbours: every hop here is one NVLink (hierarchical()). As in NCCL
// (prims_ll128.h), whole lines are always written, a warp waits until every flag it needs has arrived and then loads
// the lines again.
//
// A row's part is cut into pairs of lines carrying kPairColumns = 60 columns: thread t < 7 of the pair's 8 holds
// columns 4t..4t+3 (line 0) and 32+4t..35+4t (line 1), thread 7 columns 28, 29 (line 0) and 30, 31 (line 1) beside
// the flags, so all rows are read and written as aligned 4-column vectors. A stage-3 FP16 line carries its pair's 60
// sums. A warp handles a unit of 4 pairs: stage-1/2 lines 8u + g and 8u + 4 + g, stage-3 lines 4u + g (FP32 sums:
// stage-1's lines). Columns past the part and pairs past the last row are sent as zeros or not at all, never stored.
//   per parity  stage 1 [member]  slot lines, stage 2  slot lines, stage 3 [member]  slot / 2 lines
// Generations are 64-bit, start at 1 and never wrap, so consumed lines need no clearing: a stale flag is older.
// Reuse ordering: a rank writes a slot of parity g again in its call g + 2 of this mailbox, after its call g + 1
// received a line from the slot's owner, which had then finished call g. (Its own stage-3 slot, which only sum_unit without
// kLand writes, it alone reads, in stream order.) Progress: as hier_allreduce_kernel, by unit.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "small_gather_launch.h"
#include "small_gather_lines.cuh"

namespace providerone::small_gather {

__device__ __forceinline__ ulonglong2 load16(const unsigned char* at) {
  ulonglong2 v;
  asm volatile("ld.volatile.global.v2.u64 {%0,%1}, [%2];" : "=l"(v.x), "=l"(v.y) : "l"(at) : "memory");
  return v;
}

__device__ __forceinline__ void store16(unsigned char* at, unsigned long long x, unsigned long long y) {
  asm volatile("st.volatile.global.v2.u64 [%0], {%1,%2};" :: "l"(at), "l"(x), "l"(y) : "memory");
}

__device__ __forceinline__ void store8(unsigned char* at, unsigned long long x) {
  asm volatile("st.volatile.global.u64 [%0], %1;" :: "l"(at), "l"(x) : "memory");
}

__device__ __forceinline__ unsigned long long bits(float a, float b) {
  return (unsigned long long)__float_as_uint(b) << 32 | __float_as_uint(a);
}

__device__ __forceinline__ float2 floats(unsigned long long v) {
  return make_float2(__uint_as_float(uint32_t(v)), __uint_as_float(uint32_t(v >> 32)));
}

// Marks a line that has been read for the last time for early eviction from L2 (sm70/ds41_meeting.cuh). The caller must use
// the result: the assembler drops a load whose value nobody uses.
__device__ __forceinline__ uint32_t release_line(const unsigned char* at) {
  uint32_t v;
  asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(at) : "memory");
  return v;
}

// The warp's lines at[i] (null: none) of this call, sent by rank first + i / kPer; false once the communicator aborts.
// Warp-synchronous.
template <int kPer, int N>
__device__ __forceinline__ bool take_lines(const unsigned char* const (&at)[N], ulonglong2 (&v)[N], bool flag_thread,
                                           unsigned long long generation, const volatile int* abort, int rank,
                                           int first) {
  unsigned long long since = 0ull;
  for (uint32_t spins = 1;; ++spins) {
    int missing = -1;
    #pragma unroll
    for (int i = 0; i < N; ++i)
      if (at[i] != nullptr) v[i] = load16(at[i]);
    #pragma unroll
    for (int i = 0; i < N; ++i)
      if (at[i] != nullptr && flag_thread && v[i].y != generation) missing = i;
    if (!__any_sync(0xffffffffu, missing >= 0)) break;
    if ((spins & 1023u) == 0u) {
      const bool stop = missing >= 0 && !keep_spinning(abort, since, rank, first + missing / kPer, uint32_t(generation));
      if (__any_sync(0xffffffffu, stop)) return false;
    }
  }
  #pragma unroll
  for (int i = 0; i < N; ++i)
    if (at[i] != nullptr) v[i] = load16(at[i]);
  return true;
}

// The wait for lines whose sender and number the launch knows, a flag a lane: one load a pass for up to 32 lines, where
// take_lines loads every line whole, one after another. `flag` is an address in this rank's mailbox whether `awaited` or not,
// and is loaded all the same: the assembler waits for a load under a condition before it issues the warp's next one. The
// caller then loads the lines. False once the communicator aborts; `source` sends the lane's line. Warp-synchronous.
__device__ __forceinline__ bool wait_flags(const unsigned char* flag, bool awaited, unsigned long long generation,
                                           const volatile int* abort, int rank, int source) {
  unsigned long long since = 0ull;
  for (uint32_t spins = 1;; ++spins) {
    const bool missing = (*reinterpret_cast<const volatile unsigned long long*>(flag) != generation) & awaited;
    if (!__any_sync(0xffffffffu, missing)) return true;
    if ((spins & 1023u) == 0u &&
        __any_sync(0xffffffffu, missing && !keep_spinning(abort, since, rank, source, uint32_t(generation)))) return false;
  }
}

// The stored words of four partial columns, loaded for every half-member before any is used: with 5 blocks at 6 rows, a
// loop that waited for one member's columns before it loaded the next's would last four DRAM latencies.
template <int Terms>
struct Quad {
  uint2 word[Terms ? Terms : 2], addend;
};

template <int Terms>
__device__ __forceinline__ Quad<Terms> load_quad(const Hier128Params& q, long long row, int col, bool on) {
  Quad<Terms> v = {};
  if (!on) return v;
  const long long at = row * q.dims + col;
  if (Terms == 0 && q.addend == nullptr) {
    const uint4 x = __ldcs(reinterpret_cast<const uint4*>(static_cast<const float*>(q.send) + at));
    v.word[0] = make_uint2(x.x, x.y);
    v.word[1] = make_uint2(x.z, x.w);
    return v;
  }
  const __half* const send = static_cast<const __half*>(q.send);
  if (Terms == 0) v.word[0] = __ldcs(reinterpret_cast<const uint2*>(send + at));
#pragma unroll
  for (int k = 0; k < Terms; ++k) v.word[k] = __ldcs(reinterpret_cast<const uint2*>(send + (row * Terms + k) * q.dims + col));
  v.addend = __ldcs(reinterpret_cast<const uint2*>(q.addend + at));
  return v;
}

__device__ __forceinline__ float4 widened(const uint2& v) {
  const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
  const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
  return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ float4 plus(const float4& a, const float4& b) {
  return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

// ``used`` bit k: term k counts (its weight is not zero; another term's stored words mean nothing). FP32, terms in
// order, then the addend.
template <int Terms>
__device__ __forceinline__ float4 quad_value(const Hier128Params& q, const Quad<Terms>& v, unsigned used, bool on) {
  if (Terms == 0 && q.addend == nullptr)
    return make_float4(__uint_as_float(v.word[0].x), __uint_as_float(v.word[0].y), __uint_as_float(v.word[1].x),
                       __uint_as_float(v.word[1].y));
  float4 sum = Terms == 0 ? widened(v.word[0]) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int k = 0; k < Terms; ++k) {
    const float4 next = plus(sum, widened(v.word[k]));
    if (used >> k & 1u) sum = next;
  }
  return on ? plus(sum, widened(v.addend)) : make_float4(0.f, 0.f, 0.f, 0.f);
}

// Where a call's FP16 sums arrive, as stage-3 lines in the rank's mailbox: the line with column `col` of row 0 (row t's is
// t * row_pairs lines on) and the column's byte in it; the line's flag is its last 8 bytes.
struct SumPlace {
  const unsigned char* line;
  int byte;
};

__device__ __forceinline__ SumPlace sum_place(const Hier128Params& q, uint64_t generation, int col) {
  const int half = q.world / 2, member = col / q.part, x = col % q.part, c = x % kPairColumns, high = c >> 5;
  const long long at = (long long)(generation & 1u) * ((half + 1) * q.slot + half * (q.slot / 2)) + (half + 1) * q.slot +
                       member * (q.slot / 2) + x / kPairColumns;
  return {q.box[q.rank] + at * kLineBytes, ((c & 31) >> 2) * 16 + high * 8 + (c & 3) * 2};
}

// The sums of columns col, col + 1 (col even) in row t's line, once a flag has shown that it arrived: a strong load of the
// very word a sender stored, as take_lines' (a weak one, or one of another size, would race with the store). Not evict-first:
// ptxas (12.9) makes a relaxed evict-first load a weak one on sm_70. So these lines, 11 KB a row and the same ones every other
// call, leave L2 as any others do.
__device__ __forceinline__ float2 load_sums(const Hier128Params& q, const SumPlace& at, long long t) {
  unsigned long long v;
  asm volatile("ld.volatile.global.u64 %0, [%1];"
               : "=l"(v) : "l"(at.line + t * q.row_pairs * kLineBytes + (at.byte & ~7)) : "memory");
  const uint32_t word = uint32_t(v >> (at.byte & 4) * 8);
  return __half22float2(*reinterpret_cast<const __half2*>(&word));
}

// A thread's place in unit u: its line pair, and the row and the columns of a half-member's part that it holds of it.
struct UnitPlace {
  int t;                   // of the line's 8 threads
  bool tail, live, in0, in1;
  long long l0, l1, l3;    // the pair's stage-1/2 lines, its stage-3 line
  long long token;
  int c0, c1;
};

__device__ __forceinline__ UnitPlace unit_place(const Hier128Params& q, long long u) {
  const int g = threadIdx.x >> 3 & 3, t = threadIdx.x & 7;
  const bool tail = t == 7;
  const long long pair = u * kUnitPairs + g;
  const bool live = pair < q.pairs;  // the same for all 8 threads of a line
  const int c0 = int(pair % q.row_pairs) * kPairColumns + 4 * t, c1 = c0 + 32;
  return {t, tail, live, live && c0 < q.part, live && !tail && c1 < q.part, 8 * u + g, 8 * u + 4 + g, 4 * u + g,
          pair / q.row_pairs, c0, c1};
}

__device__ __forceinline__ unsigned char* line_at(const Hier128Params& q, const UnitPlace& at, int peer, long long index) {
  return q.box[peer] + index * kLineBytes + at.t * 16;
}

__device__ __forceinline__ void send_pair(const Hier128Params& q, const UnitPlace& at, uint64_t generation, int peer,
                                          long long slot, const float4& a, const float4& b) {
  store16(line_at(q, at, peer, slot + at.l0), bits(a.x, a.y), at.tail ? generation : bits(a.z, a.w));
  store16(line_at(q, at, peer, slot + at.l1), bits(b.x, b.y), at.tail ? generation : bits(b.z, b.w));
}

template <int Terms>
struct Partial {
  Quad<Terms> low, high;
};

// This rank's partial of half-member j's part: loaded, then as the pair's two quads.
template <int Terms>
__device__ __forceinline__ Partial<Terms> load_partial(const Hier128Params& q, const UnitPlace& at, int j, bool on) {
  return {load_quad<Terms>(q, at.token, j * q.part + at.c0, at.in0 && on),
          load_quad<Terms>(q, at.token, j * q.part + at.c1, at.in1 && on)};
}

template <int Terms>
__device__ __forceinline__ unsigned used_terms(const Hier128Params& q, const UnitPlace& at) {
  unsigned used = 0;
#pragma unroll
  for (int k = 0; k < Terms; ++k)
    if (at.live && q.weights[at.token * Terms + k] != 0.f) used |= 1u << k;
  return used;
}

// 0, which the assembler does not know before the partials' last load has brought `last`. What is computed of a loaded value
// and this starts behind that load. Without it the assembler computes as soon as it can: it waits for the generation and the
// weights first, and issues the partials one trip to memory later.
__device__ __forceinline__ uint32_t behind(const Hier128Params& q, uint32_t last) { return q.units < 0 ? last : 0u; }

// used_terms in two steps, for a launch whose loads go out together: each of a line's threads loads one weight, and behind the
// partials the warp puts together which are not zero. Warp-synchronous.
template <int Terms>
__device__ __forceinline__ uint32_t load_weight(const Hier128Params& q, const UnitPlace& at) {
  static_assert(Terms <= 8);
  if (Terms == 0) return 0u;
  return reinterpret_cast<const uint32_t*>(q.weights)[(at.live ? at.token : 0) * Terms + min(at.t, Terms - 1)];
}

template <int Terms>
__device__ __forceinline__ unsigned used_terms(const UnitPlace& at, uint32_t weight) {
  if (Terms == 0) return 0u;
  const unsigned used = __ballot_sync(0xffffffffu, at.live && at.t < Terms && __uint_as_float(weight) != 0.f);
  return used >> (threadIdx.x & 24) & 255u;
}

template <int Terms>
__device__ __forceinline__ void partial_value(const Hier128Params& q, const UnitPlace& at, const Partial<Terms>& v,
                                              unsigned used, float4& a, float4& b) {
  a = quad_value<Terms>(q, v.low, used, at.in0);
  b = quad_value<Terms>(q, v.high, used, at.in1);
  if (at.tail) { b.x = a.z; b.y = a.w; }
}

template <int Terms>
__device__ __forceinline__ uint32_t last_word(const Hier128Params& q, const Partial<Terms>& v) {
  return Terms == 0 && q.addend == nullptr ? v.high.word[1].y : v.high.addend.x;
}

// Unit u's stage-1 lines for half-member j (not this rank's) alone, by a warp beside the unit's (sum_unit's `split`).
template <int Terms, class Generation>
__device__ __forceinline__ void send_partial(const Hier128Params& q, long long u, int j, Generation next) {
  const int half = q.world / 2, member = q.rank % half;
  const UnitPlace at = unit_place(q, u);
  const uint32_t weight = load_weight<Terms>(q, at);
  const Partial<Terms> v = load_partial<Terms>(q, at, j, true);
  const uint32_t none = behind(q, last_word(q, v));
  const uint64_t generation = next(none);
  const unsigned used = used_terms<Terms>(at, weight | none);
  const long long parity = (long long)(generation & 1u) * ((half + 1) * q.slot + half * (q.slot / 2));
  float4 a, b;
  partial_value<Terms>(q, at, v, used, a, b);
  if (at.live) send_pair(q, at, generation, q.rank - member + j, parity + member * q.slot, a, b);
}

// The stage-1 part of sum_unit: the unit's partials, loaded before the generation; this rank's own (a, b) is kept, the others
// (split: none) are sent. kTogether: also the weights, if any, go out with the partials.
template <int Terms, bool kTogether, class Generation>
__device__ __forceinline__ void first_lines(const Hier128Params& q, const UnitPlace& here, Generation next, bool split,
                                            uint64_t& generation, float4& a, float4& b) {
  constexpr int kHalf = kMaxWorld / 2;
  const int half = q.world / 2, member = q.rank % half;
  unsigned used = 0u, weight = 0u;
  if constexpr (kTogether) weight = load_weight<Terms>(q, here);
  else used = used_terms<Terms>(q, here);
  Partial<Terms> parts[kHalf];
#pragma unroll
  for (int j = 0; j < kHalf; ++j) parts[j] = load_partial<Terms>(q, here, j, split ? j == member : j < half);
  if constexpr (kTogether) {
    const uint32_t none = behind(q, last_word(q, parts[kHalf - 1]));
    generation = next(none);
    used = used_terms<Terms>(here, weight | none);
  } else {
    generation = next();
  }
  const long long parity = (long long)(generation & 1u) * ((half + 1) * q.slot + half * (q.slot / 2));
#pragma unroll
  for (int j = 0; j < kHalf; ++j) {
    if (j >= half || (split && j != member)) continue;
    float4 x, y;
    partial_value<Terms>(q, here, parts[j], used, x, y);
    if (j == member) a = x, b = y;
    else if (here.live) send_pair(q, here, generation, q.rank - member + j, parity + member * q.slot, x, y);
  }
}

// Unit u of a call, by one warp: false once the communicator aborts (its rows are then undefined). next() is the call's
// generation; a warp that loads it does so behind the partials, not one memory latency before them. meanwhile() runs once,
// whatever happens: when the warp has sent its stage-1 lines and before it waits for its peers' first; with `split`, when it has
// sent its stage-2 lines and before it waits for the partner's. `released` keeps the loads that mark the
// consumed lines for eviction: the kernel must use it.
// kLand false (FP16 sums): the unit ends when it has sent its stage-3 lines, one to its own mailbox too; the launch's warps
// take the sums from the lines themselves (sum_place), whose flags show each one's arrival. Such a launch has other loads under
// way and one unit a warp to get through, so each hop waits by wait_flags and then loads its lines together.
// Terms: 0, kTerms (weighted rows) or kAnyTerms: whichever the call's `weights` say, in one kernel.
// split: other warps send the unit's stage-1 lines (send_partial). A warp that adds up kTerms rows for every half-member
// needs some 2 us for its instructions alone.
constexpr int kAnyTerms = -1;
template <bool F32, int Terms, bool kLand = true, class Generation, class Meanwhile>
__device__ __forceinline__ bool sum_unit(const Hier128Params& q, long long u, Generation next, uint32_t& released,
                                         Meanwhile meanwhile, bool split = false) {
  static_assert(kLand || !F32, "lines are left to the launch only for FP16 sums");
  constexpr int kHalf = kMaxWorld / 2;
  const int half = q.world / 2, member = q.rank % half, first_rank = q.rank - member;
  const int partner = (q.rank + half) % q.world;
  const UnitPlace here = unit_place(q, u);
  const bool tail = here.tail, live = here.live, in0 = here.in0, in1 = here.in1;
  const long long l0 = here.l0, l1 = here.l1, l3 = here.l3, row = here.token * q.dims;
  const int c0 = here.c0, c1 = here.c1;
  uint64_t generation;
  float4 a = {}, b = {};
  if (Terms == kAnyTerms ? q.weights != nullptr : Terms != 0) first_lines<kTerms, !kLand>(q, here, next, split, generation, a, b);
  else first_lines<0, !kLand>(q, here, next, split, generation, a, b);
  const long long parity = (long long)(generation & 1u) * ((half + 1) * q.slot + half * (q.slot / 2));
  const long long stage2 = parity + half * q.slot, stage3 = stage2 + q.slot;
  auto line = [&](int peer, long long index) { return line_at(q, here, peer, index); };
  if (!split) meanwhile();
  const unsigned char* at[2 * kHalf];
  ulonglong2 v[2 * kHalf];
  auto from_peer = [&](int j) { return live && j < half && j != member; };
  auto release = [&] {  // the call's lines, all at once: the warp waits for them once
    if (!live || !tail) return;
    released |= release_line(line(q.rank, stage2 + l0)) | release_line(line(q.rank, stage2 + l1));
#pragma unroll
    for (int j = 0; j < kHalf; ++j)
      if (from_peer(j)) {
        const long long last = stage3 + j * (q.slot / 2);
        released |= release_line(line(q.rank, parity + j * q.slot + l0)) |
                    release_line(line(q.rank, parity + j * q.slot + l1));
        if (kLand) released |= release_line(line(q.rank, last + (F32 ? l0 : l3)));
        if (F32) released |= release_line(line(q.rank, last + l1));
      }
  };
  // Without kLand: `low` is this thread's part of the pair's first line in a slot of this rank's mailbox, the second line 4 on.
  // The warp waits for lines and loads them; every thread watches the flag of the line at `low`, or of the second.
  constexpr int kSecond = 4 * kLineBytes;
  auto arrived = [&](const unsigned char* low, bool awaited, int source) {
    return wait_flags(low + (here.t & 1) * kSecond + (kLineBytes - 8 - 16 * here.t), awaited, generation, q.abort, q.rank,
                      source);
  };
  bool came = true;
  if constexpr (kLand) {
    #pragma unroll
    for (int j = 0; j < kHalf; ++j) {
      const bool from = from_peer(j);
      at[2 * j] = from ? line(q.rank, parity + j * q.slot + l0) : nullptr;
      at[2 * j + 1] = from ? line(q.rank, parity + j * q.slot + l1) : nullptr;
    }
    if (!take_lines<2>(at, v, tail, generation, q.abort, q.rank, first_rank)) return false;
  } else {  // where no peer sends, this rank's own slot, which nobody writes
    static_assert(2 * kHalf == 8, "a line's threads watch the lines of all half-members");
    const unsigned char* const low = line(q.rank, parity + l0);
    auto of = [&](int j) { return low + (j < half ? j : member) * (q.slot * kLineBytes); };
    const int peer = here.t >> 1;
    came = arrived(of(peer), from_peer(peer), first_rank + peer);
    #pragma unroll
    for (int j = 0; j < kHalf; ++j) {
      v[2 * j] = load16(of(j));
      v[2 * j + 1] = load16(of(j) + kSecond);
    }
  }
  float4 sa = a, sb = b;
  #pragma unroll
  for (int j = 0; j < kHalf; ++j) {  // member order
    if (j >= half) continue;
    float4 x = a, y = b;
    if (j != member) {
      const float2 x0 = floats(v[2 * j].x), x1 = floats(v[2 * j].y);
      const float2 y0 = floats(v[2 * j + 1].x), y1 = floats(v[2 * j + 1].y);
      x = make_float4(x0.x, x0.y, x1.x, x1.y);
      y = make_float4(y0.x, y0.y, y1.x, y1.y);
    }
    if (j == 0) { sa = x; sb = y; }
    else {
      sa = make_float4(sa.x + x.x, sa.y + x.y, sa.z + x.z, sa.w + x.w);
      sb = make_float4(sb.x + y.x, sb.y + y.y, sb.z + y.z, sb.w + y.w);
    }
  }
  // Stage 2; half 0 first
  if (live && came) send_pair(q, here, generation, partner, stage2, sa, sb);
  if (split) meanwhile();
  if (!came) return false;
  ulonglong2 w[2];
  if constexpr (kLand) {
    const unsigned char* const other[2] = {live ? line(q.rank, stage2 + l0) : nullptr,
                                           live ? line(q.rank, stage2 + l1) : nullptr};
    if (!take_lines<2>(other, w, tail, generation, q.abort, q.rank, partner)) return false;
  } else {
    const unsigned char* const low = line(q.rank, stage2 + l0);
    if (!arrived(low, live, partner)) return false;
    w[0] = load16(low);
    w[1] = load16(low + kSecond);
  }
  if (live) {
    const float2 x0 = floats(w[0].x), x1 = floats(w[0].y), y0 = floats(w[1].x), y1 = floats(w[1].y);
    if (q.rank < half) {
      sa = make_float4(sa.x + x0.x, sa.y + x0.y, sa.z + x1.x, sa.w + x1.y);
      sb = make_float4(sb.x + y0.x, sb.y + y0.y, sb.z + y1.x, sb.w + y1.y);
    } else {
      sa = make_float4(x0.x + sa.x, x0.y + sa.y, x1.x + sa.z, x1.y + sa.w);
      sb = make_float4(y0.x + sb.x, y0.y + sb.y, y1.x + sb.z, y1.y + sb.w);
    }
  }
  // Stage 3
  if (F32) {
    float* const out = static_cast<float*>(q.recv) + row;
    auto store = [&](int j, const float4& x, const float4& y) {
      if (in0) __stcs(reinterpret_cast<float4*>(out + j * q.part + c0), tail ? make_float4(x.x, x.y, y.x, y.y) : x);
      if (in1) __stcs(reinterpret_cast<float4*>(out + j * q.part + c1), y);
    };
    if (live)
      for (int j = 0; j < half; ++j)
        if (j != member) send_pair(q, here, generation, first_rank + j, stage3 + member * (q.slot / 2), sa, sb);
    store(member, sa, sb);
    #pragma unroll
    for (int j = 0; j < kHalf; ++j)
      if (from_peer(j)) {
        at[2 * j] = line(q.rank, stage3 + j * (q.slot / 2) + l0);
        at[2 * j + 1] = line(q.rank, stage3 + j * (q.slot / 2) + l1);
      }
    if (!take_lines<2>(at, v, tail, generation, q.abort, q.rank, first_rank)) return false;
    #pragma unroll
    for (int j = 0; j < kHalf; ++j)
      if (from_peer(j)) {
        const float2 x0 = floats(v[2 * j].x), x1 = floats(v[2 * j].y);
        const float2 y0 = floats(v[2 * j + 1].x), y1 = floats(v[2 * j + 1].y);
        store(j, make_float4(x0.x, x0.y, x1.x, x1.y), make_float4(y0.x, y0.y, y1.x, y1.y));
      }
    release();
    return true;
  }
  __half* const out = static_cast<__half*>(q.recv) + row;
  auto halves = [](float x, float y) {
    const __half2 h = __floats2half2_rn(x, y);
    return *reinterpret_cast<const uint32_t*>(&h);
  };
  const unsigned long long x = halves(sa.x, sa.y) | (unsigned long long)(tail ? halves(sb.x, sb.y)
                                                                              : halves(sa.z, sa.w)) << 32;
  const unsigned long long y = tail ? generation
                                    : halves(sb.x, sb.y) | (unsigned long long)halves(sb.z, sb.w) << 32;
  auto store = [&](int j, unsigned long long x, unsigned long long y) {
    if (in0) __stcs(reinterpret_cast<unsigned long long*>(out + j * q.part + c0), x);
    if (in1) __stcs(reinterpret_cast<unsigned long long*>(out + j * q.part + c1), y);
  };
  if (live)
    for (int j = 0; j < half; ++j)
      if (j != member) store16(line(first_rank + j, stage3 + member * (q.slot / 2) + l3), x, y);
  if constexpr (!kLand) {  // that a whole line arrives at once is NCCL's for NVLink: here its flag is released behind the rest
    unsigned char* const mine = line(q.rank, stage3 + member * (q.slot / 2) + l3);
    if (live && !tail) store16(mine, x, y);
    if (live && tail) store8(mine, x);
    __syncwarp();
    __threadfence();
    if (live && tail) store8(mine + 8, generation);
    release();
    return true;
  }
  store(member, x, y);
  const unsigned char* last[kHalf];
  ulonglong2 z[kHalf];
  #pragma unroll
  for (int j = 0; j < kHalf; ++j)
    last[j] = from_peer(j) ? line(q.rank, stage3 + j * (q.slot / 2) + l3) : nullptr;
  if (!take_lines<1>(last, z, tail, generation, q.abort, q.rank, first_rank)) return false;
  #pragma unroll
  for (int j = 0; j < kHalf; ++j)
    if (from_peer(j)) store(j, z[j].x, z[j].y);
  release();
  return true;
}

}  // namespace providerone::small_gather
