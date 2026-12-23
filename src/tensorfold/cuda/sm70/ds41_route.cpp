// SPDX-License-Identifier: Apache-2.0
// Binding of the DeepSeek-V4.1 single-launch router (ds41_route.cu): tensor contracts, device guard, stream.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include "ds41_route_args.h"

namespace {

using namespace ds41_route;

void route(const at::Tensor& x, const at::Tensor& gate, const at::Tensor& bias, at::Tensor parts, at::Tensor local,
           at::Tensor weights, at::Tensor meeting, double scale, int64_t first, int64_t count,
           const std::optional<at::Tensor>& expert_to_local, const std::optional<at::Tensor>& counts,
           const std::optional<at::Tensor>& sample, const std::optional<at::Tensor>& slots,
           const std::optional<at::Tensor>& requests, int64_t scratch_slot, int64_t shift) {
  const Args a = arguments(x, gate, bias, parts, local, weights, meeting, scale, first, count, expert_to_local, counts, sample,
                           slots, requests, scratch_slot, shift);
  const auto device = x.device();
  ds41_meeting::require_together(device.index(), kBlocks, kThreads, kRegisters, 0);
  const c10::cuda::CUDAGuard guard(device);
  C10_CUDA_CHECK(launch(a, at::cuda::getCurrentCUDAStream()));
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("route", &route);
  m.attr("PARTS") = kParts;
}
