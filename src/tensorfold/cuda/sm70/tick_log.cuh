// experiment: in-kernel log, a line of kEntries a warp: clock64 << 8 | kind; the last two entries: globaltimer at the newest and at the first one
#pragma once
#include <cuda_runtime.h>
#ifndef LOG_WARPS
#define LOG_WARPS 2560
#define LOG_ENTRIES 32
#endif
namespace {
constexpr int kLogWarps = LOG_WARPS, kLogEntries = LOG_ENTRIES;
__device__ unsigned long long tick_log[kLogWarps * kLogEntries];
struct Log {
  int warp, n;
  __device__ __forceinline__ void add(int kind) {
    if ((threadIdx.x & 31) == 0 && n < kLogEntries - 2 && warp < kLogWarps) {
      unsigned long long t, g;
      asm volatile("mov.u64 %0, %clock64;" : "=l"(t));
      asm volatile("mov.u64 %0, %globaltimer;" : "=l"(g));
      tick_log[warp * kLogEntries + n] = t << 8 | kind;
      tick_log[warp * kLogEntries + kLogEntries - (n ? 2 : 1)] = g;
    }
    ++n;
  }
};
__device__ __forceinline__ Log log_of() {
  const int warps = (blockDim.x + 31) / 32;
  return Log{int((blockIdx.y * gridDim.x + blockIdx.x) * warps + (threadIdx.x >> 5)), 0};
}
}  // namespace
#define TICKS(ns)                                                                                                       \
  namespace ns {                                                                                                        \
  cudaError_t ticks(unsigned long long* to) { return cudaMemcpyFromSymbol(to, tick_log, sizeof(unsigned long long) * kLogWarps * kLogEntries); } \
  cudaError_t clear() { static unsigned long long zero[kLogWarps * kLogEntries] = {}; return cudaMemcpyToSymbol(tick_log, zero, sizeof(zero)); } \
  }
