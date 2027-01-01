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
// Evict-first loads and stores (__ldcs, __stcs) in these kernels, in the indexer's and in small_gather.cu keep the machine
// code of a decode layer's kernels, about 400 KB, in the 6 MB L2 through which the layer streams tens of MB. A kernel whose
// code is gone starts 4-10 us later, and it is gone after 3-4 MB of ordinary traffic. So weights and index keys are read
// evict-first, and so is every large buffer by its last reader, which demotes lines stored or read normally before; an
// ordinary read promotes a line again. (A matrix of 1.3 MB read normally in each of 8 of the 43 layers cost 2.6% of a
// one-stream round.)
// Data that many CTAs read while weights stream by (the projections' inputs) stays ordinary until then.
//
// Progress: all CTAs must be resident together. The bindings check that they fit on the GPU's SMs (require_together,
// ds41_meeting.h). A CTA before the meeting waits for nothing, and other streams' kernels that hold SMs meanwhile finish
// without this launch, so the wait ends. No other launch that meets may be running: each could hold SMs the other needs.
// ds41_hc.cu's CTAs with a cross-GPU sum wait before they meet: a unit of the sum for the peers' units, then every warp for
// the lines of its own GPU's units and the peers'. The peers' launches meet alike and a unit waits for no CTA of its own
// GPU, so these waits end as well unless another stream's kernel on a peer waits for this GPU (a second communicator's: the
// lane has one, on one stream). ds41_query.cu's CTAs wait for lines of the linked GPUs between their two meetings: see there.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

namespace ds41_meeting {

constexpr unsigned long long kTurn = 1024;

// Synchronizing accesses of the GPU's memory model (PTX ISA 8.8 and 8.9; sm_70). What a thread did before it releases a
// value, and what other threads did before a barrier that it left first, is seen after a load that acquires this value or a
// later sum of it, and past a barrier behind that load: leaving __syncthreads or __syncwarp is ordered after the other
// threads' calls (CUDA programming guide, 5.4.4.1 and 5.4.4.2: "strongly happens before"; of the two, PTX ISA 8.9.4 lists
// only bar.cta, and 9.7.15.2 gives bar.warp.sync's guarantee), and that order is transitive. __ldg's are outside the model.
// The 32-bit forms take 32-bit counters only: accesses of different sizes to one counter do not synchronize.
// A release waits for this thread's stores and loads under way; an acquiring load waits for nothing but itself, where
// __threadfence() waits for all: 0.17 us a meeting.
__device__ __forceinline__ unsigned long long add_release(uint64_t* at, unsigned long long v) {
  unsigned long long before;
  asm volatile("atom.add.release.gpu.global.u64 %0, [%1], %2;"
               : "=l"(before) : "l"(__cvta_generic_to_global(at)), "l"(v) : "memory");
  return before;
}
template <class Counter>
__device__ __forceinline__ unsigned add_release(Counter* at, unsigned v) {
  static_assert(sizeof(Counter) == 4, "a 32-bit counter");
  unsigned before;
  asm volatile("atom.add.release.gpu.global.u32 %0, [%1], %2;"
               : "=r"(before) : "l"(__cvta_generic_to_global(at)), "r"(v) : "memory");
  return before;
}
__device__ __forceinline__ unsigned long long add_acq_rel(uint64_t* at, unsigned long long v) {
  unsigned long long before;
  asm volatile("atom.add.acq_rel.gpu.global.u64 %0, [%1], %2;"
               : "=l"(before) : "l"(__cvta_generic_to_global(at)), "l"(v) : "memory");
  return before;
}
template <class Counter>
__device__ __forceinline__ unsigned add_acq_rel(Counter* at, unsigned v) {
  static_assert(sizeof(Counter) == 4, "a 32-bit counter");
  unsigned before;
  asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], %2;"
               : "=r"(before) : "l"(__cvta_generic_to_global(at)), "r"(v) : "memory");
  return before;
}
__device__ __forceinline__ void store_release(uint64_t* at, unsigned long long v) {
  asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(__cvta_generic_to_global(at)), "l"(v) : "memory");
}
__device__ __forceinline__ unsigned long long load_acquire(const uint64_t* at) {
  unsigned long long v;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(__cvta_generic_to_global(at)) : "memory");
  return v;
}
__device__ __forceinline__ unsigned load_acquire(const int32_t* at) {
  unsigned v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(__cvta_generic_to_global(at)) : "memory");
  return v;
}

// The halves of a meeting of `blocks` CTAs, one of them `first`, with a word of their own, for a CTA with work in between:
// arrive returns what thread 0 has to pass to await. A CTA that needs nothing of the others may leave out await. Loads that
// warp 0 sent for before it arrives delay the arrival.
__device__ __forceinline__ unsigned long long arrive(uint64_t* word, unsigned blocks, bool first) {
  __syncthreads();  // this CTA's stores precede its arrival
  if (threadIdx.x) return 0;
  return (add_release(word, first ? kTurn - (blocks - 1) : 1ull) / kTurn + 1) * kTurn;
}

__device__ __forceinline__ void await(const uint64_t* word, unsigned long long all) {
  if (threadIdx.x == 0)
    while (load_acquire(word) < all) {
    }
  __syncthreads();
}

// meet(word) of `blocks` CTAs of a launch only, one of them `first`, with a word of their own.
__device__ __forceinline__ void meet(uint64_t* word, unsigned blocks, bool first) { await(word, arrive(word, blocks, first)); }

__device__ __forceinline__ void meet(uint64_t* word) {
  meet(word, gridDim.x * gridDim.y * gridDim.z, blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0);
}

}  // namespace ds41_meeting
