// SPDX-License-Identifier: Apache-2.0
// The selection of ds41_index_select.cu (whose header has the method) for a row whose chunks of scores lie on one CTA or on
// several that meet. Shared with ds41_indexer.cu.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "ds41_meeting.cuh"

namespace ds41_index_select {

constexpr int kBins = 256;
constexpr uint32_t kAll = 0xffffffffu;
constexpr uint32_t kInfinity = 0xFC00u;  // ordered(+inf)

template <int Threads>
struct Space {
  static constexpr int kWarps = Threads / 32;
  int own[2][kBins], all[kBins];                 // a CTA's histograms and the row's
  int warps[kWarps][2];
  int digit, left, above, at;                    // pick()'s
  int before[2];
  int lists[kWarps];
};
// Two bins a word, by lane.
struct Copies {
  __align__(16) uint32_t of[kBins / 2][32];
};

__device__ __forceinline__ uint32_t ordered(uint32_t half) { return half >= 0x8000u ? 0xFFFFu - half : half | 0x8000u; }

__device__ __forceinline__ int warp_sum(int x) {
#pragma unroll
  for (int k = 16; k; k >>= 1) x += __shfl_xor_sync(kAll, x, k);
  return x;
}

// Exclusive sums of two counts in thread order.
template <int Threads>
__device__ __forceinline__ void scan(Space<Threads>& s, int& a, int& b) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int x = a, y = b;
#pragma unroll
  for (int k = 1; k < 32; k <<= 1) {
    const int u = __shfl_up_sync(kAll, x, k), v = __shfl_up_sync(kAll, y, k);
    if (lane >= k) x += u, y += v;
  }
  if (lane == 31) s.warps[warp][0] = x, s.warps[warp][1] = y;
  __syncthreads();
  x -= a, y -= b;
#pragma unroll
  for (int w = 0; w < Threads / 32; ++w)
    if (w < warp) x += s.warps[w][0], y += s.warps[w][1];
  __syncthreads();
  a = x, b = y;
}

template <int Threads>
__device__ __forceinline__ void clear(Copies& s) {
#pragma unroll
  for (int i = 0; i < kBins / 2 * 32 / Threads; ++i) s.of[0][i * Threads + threadIdx.x] = 0;
  __syncthreads();
}
__device__ __forceinline__ void count(Copies& s, uint32_t digit) {
  atomicAdd(&s.of[digit >> 1][threadIdx.x & 31], digit & 1 ? 1u << 16 : 1u);
}
// Sums over the lanes: of 2 N values each lane keeps the N that its bit names, down to one. (A recursion, since the compiler
// leaves v on the stack when the loop over N encloses the one over the values.)
template <int N, int Each>
__device__ __forceinline__ void halve(int (&v)[Each], int lane) {
  constexpr int kBit = N * (32 / Each);
  const bool high = lane & kBit;
#pragma unroll
  for (int i = 0; i < N; ++i) v[i] = (high ? v[i + N] : v[i]) + __shfl_xor_sync(kAll, high ? v[i] : v[i + N], kBit);
  if constexpr (N > 1) halve<N / 2>(v, lane);
}
template <int Threads>
__device__ __forceinline__ void reduce(const Copies& s, int* to) {
  __syncthreads();
  constexpr int kEach = kBins / (Threads / 32);  // bins a warp: 16 are summed on lane pairs, 32 on a lane each
  static_assert(kEach == 16 || kEach == 32, "bins of a warp");
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int v[kEach];
#pragma unroll
  for (int i = 0; i < kEach / 2; ++i) {
    const uint32_t pair = s.of[warp * (kEach / 2) + i][lane];
    v[2 * i] = pair & 0xFFFF, v[2 * i + 1] = pair >> 16;
  }
  halve<kEach / 2>(v, lane);
  if constexpr (kEach == 32) {
    to[warp * 32 + lane] = v[0];
  } else {
    const int total = v[0] + __shfl_xor_sync(kAll, v[0], 1);
    if (!(lane & 1)) to[warp * 16 + (lane >> 1)] = total;
  }
  __syncthreads();
}

// digit: the bin with the want-th largest score of `all`; left: how many of that bin are wanted; above, at: how many of
// `own` lie above it and in it.
template <int Threads>
__device__ __forceinline__ void pick(Space<Threads>& s, const int* all, const int* own, int want) {
  const int bin = threadIdx.x, lane = bin & 31, warp = bin >> 5;
  int a = 0, o = 0;
  if (bin < kBins) {
    a = all[bin], o = own[bin];
    const int as = warp_sum(a), os = warp_sum(o);
    if (lane == 0) s.warps[warp][0] = as, s.warps[warp][1] = os;
  }
  __syncthreads();
  if (bin < kBins) {
    int x = a, y = o;
#pragma unroll
    for (int k = 1; k < 32; k <<= 1) {
      const int u = __shfl_down_sync(kAll, x, k), v = __shfl_down_sync(kAll, y, k);
      if (lane + k < 32) x += u, y += v;
    }
#pragma unroll
    for (int w = 1; w < kBins / 32; ++w)
      if (w > warp) x += s.warps[w][0], y += s.warps[w][1];
    if (x >= want && x - a < want) s.digit = bin, s.left = want - (x - a), s.above = y - o, s.at = o;
  }
  __syncthreads();
}

// What the CTAs of a split row share: [2][kBins], zero between launches; [parts][2]; their meetings.
struct Shared {
  int *histograms, *counts;
  uint64_t* word;
  uint64_t* trace = nullptr;
  __device__ __forceinline__ void mark(int i) const { if (trace && threadIdx.x == 0) trace[i] = clock64(); }
};

// Takes the k largest of a row's first n scores (n >= k), which its `parts` CTAs hold in ascending order. A thread has chunks
// first .. stop - 1 of kEach scores: load(chunk) gives them ordered(), take(slot, chunk, i, score) gets each taken one and its
// place among all. Returns the places that this CTA fills, the same in every thread: the first and how many.
struct Taken {
  int first, count;
};
template <int Threads, int kEach, class Load, class Take>
__device__ __forceinline__ Taken select(Space<Threads>& s, Copies& copies, const Shared& row, int k, int n, int part, int parts,
                                       int first, int stop, Load load, Take take) {
  const int t = threadIdx.x;
  // The k-th largest score, 8 bits at a time.
  uint32_t high = 0;
  int want = k, above = 0;
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    clear<Threads>(copies);
#pragma unroll 1
    for (int c = first; c < stop; ++c) {
      const auto v = load(c);
#pragma unroll
      for (int i = 0; i < kEach; ++i)
        if (c * kEach + i < n && (pass == 0 || v.of[i] >> 8 == high)) count(copies, pass ? v.of[i] & 0xFF : v.of[i] >> 8);
    }
    reduce<Threads>(copies, s.own[pass]);
    row.mark(2 * pass);
    if (parts > 1) {
      if (t < kBins && s.own[pass][t]) atomicAdd(row.histograms + pass * kBins + t, s.own[pass][t]);
      ds41_meeting::meet(row.word, parts, part == 0);
      if (t < kBins) {
        s.all[t] = row.histograms[pass * kBins + t];
        if (pass && part == 0) row.histograms[t] = 0;   // every part has read the first pass's
      }
      __syncthreads();
    }
    pick(s, parts > 1 ? s.all : s.own[pass], s.own[pass], want);
    want = s.left, above += s.above;
    row.mark(2 * pass + 1);
    if (pass == 0) high = s.digit;
    __syncthreads();
  }
  const uint32_t least_taken = high << 8 | uint32_t(s.digit);
  int greater = 0, equal = 0;                    // taken for sure, and tied, before this thread's
#pragma unroll 1
  for (int c = first; c < stop; ++c) {
    const auto v = load(c);
#pragma unroll
    for (int i = 0; i < kEach; ++i)
      if (c * kEach + i < n) greater += v.of[i] > least_taken, equal += v.of[i] == least_taken;
  }
  const bool some = greater | equal;
  scan(s, greater, equal);
  row.mark(4);
  if (parts > 1) {
    if (t == 0) row.counts[2 * part] = above, row.counts[2 * part + 1] = s.at;
    ds41_meeting::meet(row.word, parts, part == 0);
    if (part == 0 && t < kBins) row.histograms[kBins + t] = 0;
    if (t < 32) {
      int g = 0, e = 0;
      if (t < part) g = row.counts[2 * t], e = row.counts[2 * t + 1];
      g = warp_sum(g), e = warp_sum(e);
      if (t == 0) s.before[0] = g, s.before[1] = e;
    }
    __syncthreads();
    greater += s.before[0], equal += s.before[1];
  }
  row.mark(5);
  const int ahead = parts > 1 ? s.before[0] : 0, ties = parts > 1 ? s.before[1] : 0;
  const Taken taken = {ahead + min(ties, want), above + min(ties + s.at, want) - min(ties, want)};
  if (!some) return taken;
#pragma unroll 1
  for (int c = first; c < stop; ++c) {
    const auto v = load(c);
#pragma unroll
    for (int i = 0; i < kEach; ++i) {
      const int at = c * kEach + i;
      if (at >= n || v.of[i] < least_taken) continue;
      const bool more = v.of[i] > least_taken;
      if (more || equal < want) take(greater + min(equal, want), c, i, v.of[i]);
      greater += more, equal += !more;
    }
  }
  return taken;
}

}  // namespace ds41_index_select
