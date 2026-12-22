// SPDX-License-Identifier: Apache-2.0
// One meeting of every CTA of a launch, inside the kernel (ds41_hc.cu, ds41_route.cu, ds41_query.cu, ds41_experts.cu,
// ds41_dense.cu).
//
// meet(word), called once by all threads of each CTA of the launch (at most kTurn): returns when every CTA has called it,
// and global stores made before any CTA's call are then visible to loads that bypass L1 (__ldcg), and to ordinary loads.
//
// A launch adds kTurn to the word in all, CTA 0 what the others leave: the count of a launch's arrivals is the word modulo
// kTurn and everybody is there when the next multiple is reached. So the word needs no reset, between the launches of a
// graph or between kernels, only to be a multiple of kTurn (zero) before the first. (A pair of counters that the last CTA
// to leave zeroes takes 0.35 us longer.)
//
// Progress: all CTAs must be resident together. The bindings check that they fit on the GPU's SMs (require_together,
// ds41_meeting.h). A CTA before the meeting waits for nothing, and other streams' kernels that hold SMs meanwhile finish
// without this launch, so the wait ends. No other launch that meets may be running: each could hold SMs the other needs.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

namespace ds41_meeting {

constexpr unsigned long long kTurn = 1024;

__device__ __forceinline__ void meet(uint64_t* word) {
  __syncthreads();  // this CTA's stores precede its arrival
  if (threadIdx.x == 0) {
    __threadfence();
    const unsigned blocks = gridDim.x * gridDim.y * gridDim.z;
    const bool first = blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0;
    const unsigned long long before =
        atomicAdd(reinterpret_cast<unsigned long long*>(word), first ? kTurn - (blocks - 1) : 1ull);
    const unsigned long long all = (before / kTurn + 1) * kTurn;
    while (*reinterpret_cast<volatile unsigned long long*>(word) < all) {
    }
    __threadfence();
  }
  __syncthreads();
}

}  // namespace ds41_meeting
