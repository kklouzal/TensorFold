// SPDX-License-Identifier: Apache-2.0
// Host half of ds41_meeting.cuh: the residency a kernel whose CTAs meet needs, and its counter pair.
#pragma once
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <algorithm>

namespace ds41_meeting {

constexpr int64_t kThreads = 2048, kRegisters = 65536, kReserved = 1024;  // Volta SM: threads, 32-bit registers

// `blocks` CTAs of `threads` threads, `registers` registers a thread and `shared` bytes fit on the device together.
inline void require_together(int device, int64_t blocks, int64_t threads, int64_t registers, int64_t shared) {
  const cudaDeviceProp* p = at::cuda::getDeviceProperties(device);
  int64_t fit = std::min(kThreads / threads, kRegisters / (threads * ((registers + 7) / 8 * 8)));
  if (shared) fit = std::min(fit, static_cast<int64_t>(p->sharedMemPerMultiprocessor) / (shared + kReserved));
  TORCH_CHECK(p->multiProcessorCount * fit >= blocks, "a meeting of ", blocks, " blocks (", threads, " threads, ",
              registers, " registers, ", shared, " shared bytes each) does not fit on ", p->multiProcessorCount, " SMs");
}

inline int* counters(at::Tensor& gate, c10::Device device) {
  TORCH_CHECK(gate.device() == device && gate.scalar_type() == at::kInt && gate.is_contiguous() && gate.numel() == 2,
              "a meeting's counters are INT32 [2] on the operands' device");
  return gate.data_ptr<int>();
}

}  // namespace ds41_meeting
