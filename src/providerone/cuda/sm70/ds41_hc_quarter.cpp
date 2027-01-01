// SPDX-License-Identifier: Apache-2.0
// Binding of the DeepSeek-V4.1 HC transition of a shared residual (ds41_hc_quarter.cu): tensor contracts, device guard, stream.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstring>
#include <optional>
#include <string>
#include "ds41_hc_quarter_launch.h"
#include "ds41_meeting.h"

namespace {

using namespace ds41_hc_quarter;

template <class T>
T* operand(const at::Tensor& t, at::ScalarType type, at::IntArrayRef shape, c10::Device device, const char* name) {
  TORCH_CHECK(t.device() == device && t.scalar_type() == type && t.is_contiguous() && t.sizes() == shape &&
                  reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
              "HC quarter transition: ", name, " must be contiguous 16-byte aligned ", type, " ", shape, " on the residual's device");
  return static_cast<T*>(t.data_ptr());
}

void transition(at::Tensor residual, const std::string& sum, const at::Tensor& norm, const at::Tensor& fn,
                const std::optional<at::Tensor>& scale, const std::optional<at::Tensor>& base, at::Tensor out, at::Tensor parts,
                at::Tensor dots, at::Tensor arrived, at::Tensor gate, double norm_eps, double hc_eps, int64_t iters) {
  namespace lines = providerone::small_gather;
  TORCH_CHECK(residual.is_cuda() && residual.dim() == 3, "HC quarter transition: residual must be CUDA FP32 [M, 4, 1280]");
  const auto device = residual.device();
  const int64_t m = residual.size(0);
  TORCH_CHECK(m >= 1 && m <= kMaxTokens, "HC quarter transition: 1..", kMaxTokens, " tokens, not ", m);
  TORCH_CHECK(iters >= 1 && iters <= 1000, "HC quarter transition: 1..1000 iterations");
  TORCH_CHECK(scale.has_value() == base.has_value(), "HC quarter transition: scale and base come together");
  lines::Hier128Params call{};
  TORCH_CHECK(sum.size() == sizeof(call), "HC quarter transition: not a sum's parameters");
  std::memcpy(&call, sum.data(), sizeof(call));
  TORCH_CHECK(call.world == 2 * kMembers && call.dims == kHidden && call.row_pairs == kPairs && call.pairs == m * kPairs,
              "HC quarter transition: the sum must be of [", m, ", ", kHidden, "] rows over ", 2 * kMembers, " GPUs");
  Args a{};
  a.residual = operand<float>(residual, at::kFloat, {m, kStreams, kPart}, device, "residual");
  a.norm = operand<float>(norm, at::kFloat, {kHidden}, device, "norm");
  a.fn = operand<float>(fn, at::kFloat, {kFnRows, kStreams * kHidden}, device, "fn");
  if (scale) {
    a.scale = operand<float>(*scale, at::kFloat, {3}, device, "scale");
    a.base = operand<float>(*base, at::kFloat, {kFnRows}, device, "base");
  }
  a.out = operand<__half>(out, at::kHalf, {m, kHidden}, device, "out");
  a.parts = reinterpret_cast<uint64_t*>(operand<int64_t>(parts, at::kLong, {kFewTokens, kPairs, kWords}, device, "parts"));
  a.dots = operand<float>(dots, at::kFloat, {kMaxTokens, kPairs, kWords}, device, "dots");
  a.arrived = operand<uint32_t>(arrived, at::kInt, {kGroups}, device, "arrived");
  a.gate = ds41_meeting::counter(gate, device);
  a.tokens = static_cast<int>(m);
  a.iters = static_cast<int>(iters);
  a.norm_eps = static_cast<float>(norm_eps);
  a.hc_eps = static_cast<float>(hc_eps);
  a.logits = lines::hier128_lines(kMembers, call.slot);
  a.logit_rows = static_cast<int>(lines::hier128_row_lines(call.slot, kPairs));
  a.shares = shares_of(a.tokens);
  a.over_shares = inverse(a.shares);
  TORCH_CHECK(a.logit_rows >= m, "HC quarter transition: the mailbox has lines for ", a.logit_rows, " rows");
  ds41_meeting::require_together(device.index(), kBlocks, kThreads, kRegisters, shared_bytes(a.tokens));
  const c10::cuda::CUDAGuard guard(device);
  C10_CUDA_CHECK(launch(a, call, at::cuda::getCurrentCUDAStream()));
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("transition", &transition);
  m.attr("PART") = kPart;
  m.attr("PAIRS") = kPairs;
  m.attr("GROUPS") = kGroups;
  m.attr("WORDS") = kWords;
  m.attr("MAX_TOKENS") = kMaxTokens;
  m.attr("FEW_TOKENS") = kFewTokens;
}
