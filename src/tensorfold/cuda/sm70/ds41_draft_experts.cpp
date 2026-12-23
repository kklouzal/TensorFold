// SPDX-License-Identifier: Apache-2.0
// Tensor checks and stream for ds41_draft_experts.cu.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include "ds41_draft_experts_launch.h"

namespace {
using namespace ds41_draft_experts;

template <typename T>
T* data(const torch::Tensor& t, const torch::Device& device, at::ScalarType type, at::IntArrayRef shape,
        const char* name) {
  TORCH_CHECK(t.device() == device && t.scalar_type() == type && t.is_contiguous() && t.sizes() == shape &&
                  reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
              "draft experts: ", name, " must be contiguous 16-byte aligned ", type, " ", shape, " on one CUDA device");
  return static_cast<T*>(t.data_ptr());
}

void experts(const torch::Tensor& x, const torch::Tensor& ids, const torch::Tensor& probs, const torch::Tensor& gate_up,
             const torch::Tensor& gate_up_scales, const torch::Tensor& down, const torch::Tensor& down_scales,
             const torch::Tensor& inner, const torch::Tensor& rows, const torch::Tensor& out) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2, "draft experts: x must be CUDA FP16 [M, 5120]");
  const auto device = x.device();
  const c10::cuda::CUDAGuard guard(device);
  const int64_t m = x.size(0);
  TORCH_CHECK(m >= 1 && m <= kMaxTokens, "draft experts: 1..", kMaxTokens, " tokens, not ", m);
  const auto* xp = data<const __half>(x, device, at::kHalf, {m, kHidden}, "x");
  const auto* idp = data<const int>(ids, device, at::kInt, {m, kTop}, "ids");
  const auto* pp = data<const float>(probs, device, at::kFloat, {m, kTop}, "probs");
  const auto* gc = data<const uint8_t>(gate_up, device, at::kByte, {kExperts * kGateUpCodes}, "gate / up codes");
  const auto* gs = data<const uint8_t>(gate_up_scales, device, at::kByte, {kExperts * kGateUpScales}, "gate / up scales");
  const auto* dc = data<const uint8_t>(down, device, at::kByte, {kExperts * kDownCodes}, "down codes");
  const auto* ds = data<const uint8_t>(down_scales, device, at::kByte, {kExperts * kDownScales}, "down scales");
  auto* ip = data<__half>(inner, device, at::kHalf, {m * kTop, kInner}, "inner");
  auto* rp = data<__half>(rows, device, at::kHalf, {m * kTop, kHidden}, "rows");
  auto* op = data<__half>(out, device, at::kHalf, {m, kHidden}, "out");
  const int workers = at::cuda::getDeviceProperties(device.index())->multiProcessorCount;
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(device.index());
  C10_CUDA_CHECK(launch_gate_up(ip, xp, idp, pp, int(m), gc, gs, workers, stream));
  C10_CUDA_CHECK(launch_down(rp, ip, idp, pp, int(m), dc, ds, workers, stream));
  C10_CUDA_CHECK(launch_combine(op, rp, pp, int(m), stream));
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.attr("EXPERTS") = kExperts;
  m.def("experts", &experts);
}
