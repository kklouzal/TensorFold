// SPDX-License-Identifier: Apache-2.0
// Binding of the DeepSeek-V4.1 single-launch decode experts (ds41_experts.cu): device guard, stream.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include "ds41_experts_args.h"
#include "ds41_meeting.h"

namespace {

using namespace ds41_experts;

void experts(const at::Tensor& x, const at::Tensor& ids, const at::Tensor& weights, at::Tensor out, const at::Tensor& gate,
             const at::Tensor& up, const at::Tensor& down, int64_t gate_type, int64_t down_type, int64_t left,
             const at::Tensor& gate_book, const at::Tensor& down_book, const at::Tensor& signs, at::Tensor scratch) {
  const Args a = arguments(x, ids, weights, out, gate, up, down, gate_type, down_type, left, gate_book, down_book, signs, scratch);
  const auto device = x.device();
  const c10::cuda::CUDAGuard guard(device);
  static const cudaError_t prepared = prepare();  // one device a process
  C10_CUDA_CHECK(prepared);
  ds41_meeting::require_together(device.index(), at::cuda::getDeviceProperties(device.index())->multiProcessorCount, kThreads,
                                 kRegisters, kMaxShared);
  C10_CUDA_CHECK(launch(a, static_cast<int>(gate_type), static_cast<int>(down_type), at::cuda::getCurrentCUDAStream()));
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("experts", &experts);
  m.attr("SCRATCH_BYTES") = kScratch.bytes;
}
