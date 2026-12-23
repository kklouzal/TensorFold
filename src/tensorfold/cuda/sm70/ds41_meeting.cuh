// SPDX-License-Identifier: Apache-2.0
// One meeting of every CTA of a launch, inside the kernel.
//
// meet(word), called once by all threads of each CTA of the launch (at most kTurn): returns when every CTA has called it,
// and global stores made before any CTA's call are then visible to all loads, whatever their cache operator (a hint), but
// not to __ldg's, which are for data the launch does not write.
//
// A launch adds kTurn to the word in all, CTA 0 what the others leave: the count of a launch's arrivals is the word modulo
// kTurn and everybody is there when the next multiple is reached. So the word needs no reset, between the launches of a
// graph or between kernels, only to be a multiple of kTurn (zero) before the first. (A pair of counters that the last CTA
// to leave zeroes takes 0.35 us longer.)
//
// Evict-first loads and stores (__ldcs, __stcs) in these kernels and in small_gather.cu keep the machine code of a decode
// layer's kernels, about 400 KB, in the 6 MB L2 through which the layer streams tens of MB. A kernel whose code is gone starts
// 4-10 us later, and it is gone after 3-4 MB of ordinary traffic. So weights are read evict-first, and so is every large
// buffer by its last reader, which demotes lines stored or read normally before; an ordinary read promotes a line again.
// Data that many CTAs read while weights stream by (the projections' inputs) stays ordinary until then.
//
// Progress: all CTAs must be resident together. The bindings check that they fit on the GPU's SMs (require_together,
// ds41_meeting.h). A CTA before the meeting waits for nothing, and other streams' kernels that hold SMs meanwhile finish
// without this launch, so the wait ends. No other launch that meets may be running: each could hold SMs the other needs.
// ds41_hc.cu's CTAs with a cross-GPU sum wait before they meet: a unit of the sum for the peers' units, then every warp for
// the lines of its own GPU's units and the peers'. The peers' launches meet alike and a unit waits for no CTA of its own
// GPU, so these waits end as well unless another stream's kernel on a peer waits for this GPU (a second communicator's: the
// lane has one, on one stream).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

// ---- DIAGNOSTIC (never committed): a ring of clock records. kind 0: a CTA begins; 1: it reaches meeting `site`; 2: it leaves it; 3: a warp ends.
namespace ds41_phase {
struct Record { unsigned long long clock, turn; int cta, warp, kind_site, sm; };
constexpr unsigned kRecords = 1u << 17;
static __device__ Record ring[kRecords];
static __device__ unsigned cursor;
__device__ __forceinline__ void put(unsigned long long clock, unsigned long long turn, int kind, int site) {
  Record& r = ring[atomicAdd(&cursor, 1u) & (kRecords - 1)];
  r.clock = clock;
  r.turn = turn;
  r.cta = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  r.warp = threadIdx.x >> 5;
  r.kind_site = kind * 256 + site;
  int sm;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
  r.sm = sm;
}
__device__ __forceinline__ void begin() { if (threadIdx.x == 0) put(clock64(), gridDim.x * gridDim.y * gridDim.z, 0, 0); }
__device__ __forceinline__ void end() { if ((threadIdx.x & 31) == 0) put(clock64(), 0, 3, 0); }
__host__ inline cudaError_t dump(void* out, unsigned* at) {
  if (cudaError_t e = cudaMemcpyFromSymbol(at, cursor, sizeof(unsigned))) return e;
  return cudaMemcpyFromSymbol(out, ring, sizeof(Record) * kRecords);
}
}  // namespace ds41_phase

namespace ds41_meeting {

constexpr unsigned long long kTurn = 1024;

// The same of `blocks` CTAs of a launch, one of them `first`, with a word of their own.
template <int Site>
__device__ __forceinline__ void marked(uint64_t* word, unsigned blocks, bool first) {
  __syncthreads();  // this CTA's stores precede its arrival
  if (threadIdx.x == 0) {
    const unsigned long long reached = clock64();
    __threadfence();
    const unsigned long long before =
        atomicAdd(reinterpret_cast<unsigned long long*>(word), first ? kTurn - (blocks - 1) : 1ull);
    const unsigned long long all = (before / kTurn + 1) * kTurn;
    while (*reinterpret_cast<volatile unsigned long long*>(word) < all) {
    }
    __threadfence();
    const unsigned long long left = clock64();
    ds41_phase::put(reached, all, 1, Site);
    ds41_phase::put(left, all, 2, Site);
  }
  __syncthreads();
}

template <int Site>
__device__ __forceinline__ void marked(uint64_t* word) {
  marked<Site>(word, gridDim.x * gridDim.y * gridDim.z, blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0);
}

}  // namespace ds41_meeting
#define meet(...) marked<__COUNTER__>(__VA_ARGS__)
