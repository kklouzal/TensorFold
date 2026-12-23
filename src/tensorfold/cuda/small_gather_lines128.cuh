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
// received a line from the slot's owner, which had then finished call g. Progress: as hier_allreduce_kernel, by unit.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "small_gather_launch.h"
#include "small_gather_lines.cuh"

// DIAGNOSTIC COPY: thread 0 of every CTA stores the global timer at the phases of its launch.
__device__ long long ds41_ticks[1024][80][12];
__device__ __forceinline__ void ds41_tick(unsigned long long call, int phase) {
  if (threadIdx.x) return;
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  __stcs(&ds41_ticks[call & 1023][blockIdx.x][phase], static_cast<long long>(t));
}

namespace tensorfold::small_gather {

__device__ __forceinline__ ulonglong2 load16(const unsigned char* at) {
  ulonglong2 v;
  asm volatile("ld.volatile.global.v2.u64 {%0,%1}, [%2];" : "=l"(v.x), "=l"(v.y) : "l"(at) : "memory");
  return v;
}

__device__ __forceinline__ void store16(unsigned char* at, unsigned long long x, unsigned long long y) {
  asm volatile("st.volatile.global.v2.u64 [%0], {%1,%2};" :: "l"(at), "l"(x), "l"(y) : "memory");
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

// Unit u of a call, by one warp: false once the communicator aborts (its rows are then undefined). meanwhile() runs when the
// warp has sent its stage-1 lines and before it waits for its peers' first. `released` keeps the loads that mark the
// consumed lines for eviction: the kernel must use it.
template <bool F32, int Terms, class Meanwhile, class Arrived>
__device__ __forceinline__ bool sum_unit(const Hier128Params& q, long long u, uint64_t generation, uint32_t& released,
                                         Meanwhile meanwhile, Arrived arrived) {
  constexpr int kHalf = kMaxWorld / 2;
  const int half = q.world / 2, member = q.rank % half, first_rank = q.rank - member;
  const int partner = (q.rank + half) % q.world;
  const int g = threadIdx.x >> 3 & 3, t = threadIdx.x & 7;
  const bool tail = t == 7;
  const long long parity = (long long)(generation & 1u) * ((half + 1) * q.slot + half * (q.slot / 2));
  const long long stage2 = parity + half * q.slot, stage3 = stage2 + q.slot;
  auto line = [&](int peer, long long index) { return q.box[peer] + index * kLineBytes + t * 16; };
  const long long pair = u * kUnitPairs + g;
  const bool live = pair < q.pairs;  // the same for all 8 threads of a line
  const long long l0 = 8 * u + g, l1 = l0 + 4, l3 = 4 * u + g;
  const long long t0 = pair / q.row_pairs, row = t0 * q.dims;
  const int c0 = int(pair % q.row_pairs) * kPairColumns + 4 * t, c1 = c0 + 32;
  const bool in0 = live && c0 < q.part, in1 = live && !tail && c1 < q.part;
  unsigned used = 0;
#pragma unroll
  for (int k = 0; k < Terms; ++k)
    if (live && q.weights[t0 * Terms + k] != 0.f) used |= 1u << k;
  Quad<Terms> low[kHalf], high[kHalf];
#pragma unroll
  for (int j = 0; j < kHalf; ++j) {
    low[j] = load_quad<Terms>(q, t0, j * q.part + c0, in0 && j < half);
    high[j] = load_quad<Terms>(q, t0, j * q.part + c1, in1 && j < half);
  }
  auto partial = [&](const Quad<Terms>& x, const Quad<Terms>& y, float4& a, float4& b) {
    a = quad_value<Terms>(q, x, used, in0);
    b = quad_value<Terms>(q, y, used, in1);
    if (tail) { b.x = a.z; b.y = a.w; }
  };
  auto send_pair = [&](int peer, long long at, const float4& a, const float4& b) {
    store16(line(peer, at + l0), bits(a.x, a.y), tail ? generation : bits(a.z, a.w));
    store16(line(peer, at + l1), bits(b.x, b.y), tail ? generation : bits(b.z, b.w));
  };
  // Stage 1
  float4 a = {}, b = {};
#pragma unroll
  for (int j = 0; j < kHalf; ++j) {
    if (j >= half) continue;
    float4 x, y;
    partial(low[j], high[j], x, y);
    if (j == member) a = x, b = y;
    else if (live) send_pair(first_rank + j, parity + member * q.slot, x, y);
  }
  ds41_tick(generation, 1);
  meanwhile();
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
                    release_line(line(q.rank, parity + j * q.slot + l1)) | release_line(line(q.rank, last + (F32 ? l0 : l3)));
        if (F32) released |= release_line(line(q.rank, last + l1));
      }
  };
  #pragma unroll
  for (int j = 0; j < kHalf; ++j) {
    const bool from = from_peer(j);
    at[2 * j] = from ? line(q.rank, parity + j * q.slot + l0) : nullptr;
    at[2 * j + 1] = from ? line(q.rank, parity + j * q.slot + l1) : nullptr;
  }
  if (!take_lines<2>(at, v, tail, generation, q.abort, q.rank, first_rank)) return false;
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
  ds41_tick(generation, 2);
  arrived();
  // Stage 2; half 0 first
  if (live) send_pair(partner, stage2, sa, sb);
  const unsigned char* const other[2] = {live ? line(q.rank, stage2 + l0) : nullptr,
                                         live ? line(q.rank, stage2 + l1) : nullptr};
  ulonglong2 w[2];
  if (!take_lines<2>(other, w, tail, generation, q.abort, q.rank, partner)) return false;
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
  ds41_tick(generation, 3);
  // Stage 3
  if (F32) {
    float* const out = static_cast<float*>(q.recv) + row;
    auto store = [&](int j, const float4& x, const float4& y) {
      if (in0) __stcs(reinterpret_cast<float4*>(out + j * q.part + c0), tail ? make_float4(x.x, x.y, y.x, y.y) : x);
      if (in1) __stcs(reinterpret_cast<float4*>(out + j * q.part + c1), y);
    };
    if (live)
      for (int j = 0; j < half; ++j)
        if (j != member) send_pair(first_rank + j, stage3 + member * (q.slot / 2), sa, sb);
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
  ds41_tick(generation, 4);
  return true;
}

}  // namespace tensorfold::small_gather
