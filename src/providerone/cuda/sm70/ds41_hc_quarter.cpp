// SPDX-License-Identifier: Apache-2.0
// Binding of the DeepSeek-V4.1 HC transition of a shared residual (ds41_hc_quarter.cu): tensor contracts, device guard, stream.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstring>
#include <optional>
#include <string>
#include <tuple>
#include "ds41_hc_quarter_launch.h"
#include "ds41_meeting.h"

namespace {

using namespace ds41_hc_quarter;

namespace lines = providerone::small_gather;
using Tensor = at::Tensor;

template <class T>
T* operand(const Tensor& t, at::ScalarType type, at::IntArrayRef shape, c10::Device device, const char* name) {
  TORCH_CHECK(t.device() == device && t.scalar_type() == type && t.is_contiguous() && t.sizes() == shape &&
                  reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
              "HC quarter transition: ", name, " must be contiguous 16-byte aligned ", type, " ", shape, " on the residual's device");
  return static_cast<T*>(t.data_ptr());
}

// The mailbox's parameters, which must have lines for `tokens` rows of four linked GPUs' quarters.
lines::Hier128Params mailbox(const std::string& bytes, int64_t tokens) {
  lines::Hier128Params call{};
  TORCH_CHECK(bytes.size() == sizeof(call), "HC quarter transition: not a mailbox's parameters");
  std::memcpy(&call, bytes.data(), sizeof(call));
  TORCH_CHECK(call.world == 2 * kMembers && lines::hier128_row_lines(call.slot, kPairs) >= tokens,
              "HC quarter transition: the mailbox has no lines for ", tokens, " rows of ", 2 * kMembers, " GPUs");
  return call;
}

// engram: the ranks' columns of the rows' keys and value, the keys' weights, the live rows. tap: [M, 1280], one of a token's kTaps
// rows each. probe: a row's weights, its partial sums.
void transition(Tensor residual, const std::string& sum, const Tensor& norm, const std::optional<Tensor>& fn,
                const std::optional<Tensor>& scale, const std::optional<Tensor>& base, Tensor out, Tensor parts, Tensor dots,
                Tensor arrived, Tensor gate, const std::optional<std::tuple<Tensor, Tensor, Tensor>>& engram,
                const std::optional<Tensor>& tap, const std::optional<std::tuple<Tensor, Tensor>>& probe, double norm_eps, double hc_eps,
                int64_t iters) {
  TORCH_CHECK(residual.is_cuda() && residual.dim() == 3, "HC quarter transition: residual must be CUDA FP32 [M, 4, 1280]");
  const auto device = residual.device();
  const int64_t m = residual.size(0);
  TORCH_CHECK(m >= 1 && m <= kMaxTokens, "HC quarter transition: 1..", kMaxTokens, " tokens, not ", m);
  TORCH_CHECK(iters >= 1 && iters <= 1000, "HC quarter transition: 1..1000 iterations");
  TORCH_CHECK(scale.has_value() == base.has_value(), "HC quarter transition: scale and base come together");
  const auto call = mailbox(sum, m);
  TORCH_CHECK(call.dims == kHidden && call.row_pairs == kPairs && call.pairs == m * kPairs,
              "HC quarter transition: the sum must be of [", m, ", ", kHidden, "] rows, as many as the residual has");
  Args a{};
  a.residual = operand<float>(residual, at::kFloat, {m, kStreams, kPart}, device, "residual");
  a.norm = operand<float>(norm, at::kFloat, {kHidden}, device, "norm");
  if (fn) a.fn = operand<float>(*fn, at::kFloat, {kFnRows, kStreams * kHidden}, device, "fn");
  if (scale) {
    a.scale = operand<float>(*scale, at::kFloat, {3}, device, "scale");
    a.base = operand<float>(*base, at::kFloat, {kFnRows}, device, "base");
  }
  a.out = operand<__half>(out, at::kHalf, {m, kHidden}, device, "out");
  TORCH_CHECK((fn || !engram) && !(fn && probe), "HC quarter transition: the last one has no Engram layer behind it, and alone has a probe");
  a.parts = reinterpret_cast<uint64_t*>(operand<int64_t>(parts, at::kLong, {2 * kFewTokens, kPairs, kWords}, device, "parts"));
  a.dots = operand<float>(dots, at::kFloat, {2 * kMaxTokens, kPairs, kWords}, device, "dots");
  a.arrived = operand<uint32_t>(arrived, at::kInt, {kGroups}, device, "arrived");
  a.gate = ds41_meeting::counter(gate, device);
  a.tokens = static_cast<int>(m);
  a.iters = static_cast<int>(iters);
  a.norm_eps = static_cast<float>(norm_eps);
  a.hc_eps = static_cast<float>(hc_eps);
  a.row_lines = lines::hier128_lines(kMembers, call.slot);
  a.line_rows = static_cast<int>(lines::hier128_row_lines(call.slot, kPairs));
  a.shares = shares_of(a.tokens);
  a.over_shares = inverse(a.shares);
  if (engram) {
    const auto& [rows, weight, live] = *engram;
    a.engram = operand<__half>(rows, at::kHalf, {2 * kMembers, m, kEngramPart}, device, "engram rows");
    a.engram_weight = operand<float>(weight, at::kFloat, {kStreams, kHidden}, device, "engram weights");
    TORCH_CHECK(live.device() == device && live.scalar_type() == at::kBool && live.is_contiguous() && live.dim() == 1 && live.size(0) == m,
                "HC quarter transition: live rows are BOOL [", m, "]");
    a.live = static_cast<const bool*>(live.data_ptr());
  }
  if (tap) {
    TORCH_CHECK(tap->device() == device && tap->scalar_type() == at::kHalf && tap->dim() == 2 && tap->size(0) == m &&
                    tap->size(1) == kPart && tap->stride(1) == 1 && (m == 1 || tap->stride(0) == kTaps * kPart) &&
                    reinterpret_cast<uintptr_t>(tap->data_ptr()) % 8 == 0,
                "HC quarter transition: a tap is FP16 [", m, ", ", kPart, "], every ", kTaps, "th row of a tensor");
    a.tap = static_cast<__half*>(tap->data_ptr());
  }
  if (probe) {
    a.probe = operand<float>(std::get<0>(*probe), at::kFloat, {kHidden}, device, "probe weights");
    a.probed = operand<float>(std::get<1>(*probe), at::kFloat, {m, kQuads}, device, "probe sums");
  }
  ds41_meeting::require_together(device.index(), kBlocks, kThreads, kRegisters, shared_bytes(a.tokens));
  const c10::cuda::CUDAGuard guard(device);
  C10_CUDA_CHECK(launch(a, call, at::cuda::getCurrentCUDAStream()));
}

void joined(const Tensor& part, const std::string& box, Tensor out, Tensor gate) {
  TORCH_CHECK(part.is_cuda() && part.dim() == 3 && part.size(0) >= 1 && part.size(0) <= kMaxTokens,
              "HC quarter transition: taps are CUDA FP16 [1..", kMaxTokens, ", ", kTaps, ", ", kPart, "]");
  const auto device = part.device();
  const int64_t m = part.size(0);
  const auto call = mailbox(box, m);
  Joined a{};
  a.part = operand<__half>(part, at::kHalf, {m, kTaps, kPart}, device, "taps");
  a.out = operand<__half>(out, at::kHalf, {m, kTaps * kHidden}, device, "whole taps");
  a.gate = ds41_meeting::counter(gate, device);
  a.tokens = static_cast<int>(m);
  const c10::cuda::CUDAGuard guard(device);
  C10_CUDA_CHECK(launch(a, call, at::cuda::getCurrentCUDAStream()));
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("transition", &transition);
  m.def("joined", &joined);
  m.attr("PART") = kPart;
  m.attr("PAIRS") = kPairs;
  m.attr("GROUPS") = kGroups;
  m.attr("WORDS") = kWords;
  m.attr("QUADS") = kQuads;
  m.attr("TAPS") = kTaps;
  m.attr("MAX_TOKENS") = kMaxTokens;
  m.attr("FEW_TOKENS") = kFewTokens;
}
