// SPDX-License-Identifier: Apache-2.0
// 16-byte lines between NVLink neighbours and the waits for them (small_gather.cu, sm70/ds41_draft_tokens.cu). A line
// carries two payload words, each beside its own copy of the generation (y, w): the protocol, the bounded waits and
// their failure policy are described in small_gather.cu.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

namespace providerone::small_gather {

__device__ __forceinline__ void store_line(uint4* address, uint4 value) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(address), "r"(value.x),
               "r"(value.y), "r"(value.z), "r"(value.w)
               : "memory");
}

__device__ __forceinline__ uint4 load_line(const uint4* address) {
  uint4 value;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
               : "l"(address)
               : "memory");
  return value;
}

// One hour: the longest a rank may be missing from a startup phase (comm.ready), which legitimately skews
// the ranks' arrival at a collective by minutes (per-rank KV restore took 87-143 s on 8x V100, 2026-12-07).
constexpr unsigned long long kSpinLimitNs = 3600ull * 1000000000ull;

__device__ __forceinline__ unsigned long long global_ns() {
  unsigned long long now;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
  return now;
}

// Out of line and noreturn: the spin loops keep their registers (no state is preserved across the call) and
// only the expired path touches the printf frame.
__device__ __noinline__ __attribute__((noreturn)) void spin_expired(int rank, int source, uint32_t generation) {
  printf("[providerone] small gather: rank %d waited over %llu s for rank %d (generation %u); a peer is gone or "
         "the ranks are out of step\n", rank, kSpinLimitNs / 1000000000ull, source, generation);
  __trap();
}

// Every 1024 spins of one wait: false once the host set the abort flag; the first check starts the wait's
// clock (`since`, 0 before it), and a wait past kSpinLimitNs traps (header).
__device__ __forceinline__ bool keep_spinning(const volatile int* abort, unsigned long long& since, int rank,
                                              int source, uint32_t generation) {
  if (*abort) return false;
  const unsigned long long now = global_ns();
  if (since == 0ull) since = now;
  else if (now - since > kSpinLimitNs) spin_expired(rank, source, generation);
  return true;
}

__device__ __forceinline__ bool wait_line(const uint4* address, uint32_t generation, const volatile int* abort,
                                          uint4& value, int rank, int source) {
  value = load_line(address);
  unsigned long long since = 0ull;
  for (uint32_t spins = 1; value.y != generation || value.w != generation; ++spins) {
    if ((spins & 1023u) == 0u && !keep_spinning(abort, since, rank, source, generation)) return false;
    value = load_line(address);
  }
  return true;
}

// The call's generation: state[0] + 1, skipping 0 and keeping parity alternating (small_gather.cu). `none`: 0, or a 0 that is
// only known later (small_gather_lines128.cuh, behind).
template <class T>
__device__ __forceinline__ T next_generation(const T* state, uint32_t none = 0u) {
  const T next = (*reinterpret_cast<const volatile T*>(state) | none) + 1u;
  return next == 0u ? 2u : next;
}

// Every block's view of it.
template <class T>
__device__ __forceinline__ T call_generation(const T* state) {
  __shared__ T shared_generation;
  if (threadIdx.x == 0) shared_generation = next_generation(state);
  __syncthreads();
  return shared_generation;
}

}  // namespace providerone::small_gather
