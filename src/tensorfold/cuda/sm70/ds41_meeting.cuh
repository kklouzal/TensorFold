// SPDX-License-Identifier: Apache-2.0
// One meeting of every CTA of a launch, inside the kernel (ds41_hc.cu, ds41_route.cu).
//
// meet(gate, blocks), called once by all threads of each of the launch's `blocks` CTAs: returns when every CTA has
// called it, and global stores made before any CTA's call are then visible to loads that bypass L1 (__ldcg).
// gate[0] counts arrivals, gate[1] departures. Both are zero before a launch; the last CTA to leave zeroes them, after
// every CTA has seen the full count, so a graph replays the launch with the same arguments.
//
// Progress: all CTAs must be resident together. The bindings check that `blocks` CTAs fit on the GPU's SMs
// (require_together, ds41_meeting.h). A CTA before the meeting waits for nothing, and other streams' kernels that hold
// SMs meanwhile finish without this launch, so the wait ends.
#pragma once
#include <cuda_runtime.h>

namespace ds41_meeting {

__device__ __forceinline__ void meet(int* gate, int blocks) {
  __syncthreads();  // this CTA's stores precede its arrival
  if (threadIdx.x == 0) {
    __threadfence();
    atomicAdd(gate, 1);
    while (*static_cast<volatile int*>(gate) != blocks) {
    }
    __threadfence();
    if (atomicAdd(gate + 1, 1) == blocks - 1) {
      gate[0] = 0;
      gate[1] = 0;
    }
  }
  __syncthreads();
}

}  // namespace ds41_meeting
