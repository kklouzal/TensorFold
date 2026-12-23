// SPDX-License-Identifier: Apache-2.0
// Host half of ds41_meeting.cuh: the residency a kernel whose CTAs meet needs, and its counter.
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
  if (shared) {  // one CTA may take the most a launch admits; more of them also need each one's reserve
    const int64_t together = static_cast<int64_t>(p->sharedMemPerMultiprocessor) / (shared + kReserved);
    fit = std::min(fit, std::max<int64_t>(together, shared <= static_cast<int64_t>(p->sharedMemPerBlockOptin)));
  }
  TORCH_CHECK(blocks <= 1024 && p->multiProcessorCount * fit >= blocks, "a meeting of ", blocks, " blocks (", threads,
              " threads, ", registers, " registers, ", shared, " shared bytes each) does not fit on ",
              p->multiProcessorCount, " SMs");
}

inline uint64_t* counter(at::Tensor& word, c10::Device device) {
  TORCH_CHECK(word.device() == device && word.scalar_type() == at::kLong && word.numel() == 1,
              "a meeting's counter is INT64 [1] on the operands' device");
  return reinterpret_cast<uint64_t*>(word.data_ptr<int64_t>());
}

}  // namespace ds41_meeting
