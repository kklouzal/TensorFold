// SPDX-License-Identifier: Apache-2.0
// Binding of the DeepSeek-V4.1 single-launch HC transition (ds41_hc.cu): tensor contracts, device guard, stream.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstring>
#include <optional>
#include <string>
#include <vector>
#include "ds41_hc_launch.h"
#include "ds41_meeting.h"

namespace {

using namespace ds41_hc;

const float* read(const at::Tensor& t, at::IntArrayRef shape, c10::Device device, const char* name) {
  TORCH_CHECK(t.device() == device && t.scalar_type() == at::kFloat && t.is_contiguous() && t.sizes() == shape &&
                  reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
              "HC transition: ", name, " must be contiguous 16-byte aligned FP32 ", shape, " on the residual's device");
  return t.data_ptr<float>();
}

float* write(at::Tensor& t, at::IntArrayRef shape, c10::Device device, const char* name) {
  return const_cast<float*>(read(t, shape, device, name));
}

// Q5_K planes of a [rows, 5120] or [5120, 288] projection: codes, high bits, scales (ds41_dense.py's plane_bytes).
Planes planes(const at::Tensor* t, int64_t rows, int64_t columns, c10::Device device) {
  const int64_t lanes = (rows + 31) / 32 * ((columns + 127) / 128) * 32;  // 32 a tile and 128 columns
  const int64_t bytes[3] = {lanes * 64, lanes * 16, lanes * 16};
  for (int i = 0; i < 3; ++i)
    TORCH_CHECK(t[i].device() == device && t[i].scalar_type() == at::kByte && t[i].is_contiguous() && t[i].numel() == bytes[i] &&
                    reinterpret_cast<uintptr_t>(t[i].data_ptr()) % 16 == 0,
                "HC transition: not the Q5_K planes of a [", rows, ", ", columns, "] projection");
  return {t[0].data_ptr(), t[1].data_ptr(), t[2].data_ptr()};
}

void solver(Args& a, int64_t tokens, int64_t iters, double hc_eps) {
  TORCH_CHECK(tokens >= 1 && tokens <= kMaxTokens, "HC transition: 1..", kMaxTokens, " tokens, not ", tokens);
  TORCH_CHECK(iters >= 1 && iters <= 1000, "HC transition: 1..1000 iterations");
  a.tokens = static_cast<int>(tokens);
  a.iters = static_cast<int>(iters);
  a.hc_eps = static_cast<float>(hc_eps);
}

void transition(at::Tensor residual, const std::optional<at::Tensor>& y, const std::optional<at::Tensor>& mix,
                const at::Tensor& norm, const std::optional<at::Tensor>& fn, const std::optional<at::Tensor>& scale,
                const std::optional<at::Tensor>& base, at::Tensor out, std::optional<at::Tensor> next, at::Tensor parts,
                at::Tensor squares, at::Tensor gate, double norm_eps, double hc_eps, int64_t iters,
                const std::optional<std::string>& sum, const std::optional<std::string>& routes,
                const std::optional<std::vector<at::Tensor>>& shared) {
  TORCH_CHECK(residual.is_cuda() && residual.dim() == 3, "HC transition: residual must be CUDA FP32 [M, 4, 5120]");
  const auto device = residual.device();
  const int64_t m = residual.size(0);
  Args a{};
  solver(a, m, iters, hc_eps);
  a.residual = write(residual, {m, kStreams, kHidden}, device, "residual");
  if (y) {
    a.y_fp32 = y->scalar_type() == at::kFloat;
    TORCH_CHECK(y->device() == device && (a.y_fp32 || y->scalar_type() == at::kHalf) && y->is_contiguous() &&
                    y->sizes() == at::IntArrayRef({m, kHidden}) && reinterpret_cast<uintptr_t>(y->data_ptr()) % 16 == 0,
                "HC transition: y must be contiguous 16-byte aligned FP16 or FP32 [M, 5120]");
    a.y = y->data_ptr();
  }
  tensorfold::small_gather::Hier128Params call{};
  if (sum) {
    TORCH_CHECK(!y && sum->size() == sizeof(call), "HC transition: a sum's parameters take y's place");
    std::memcpy(&call, sum->data(), sizeof(call));
    TORCH_CHECK(call.dims == kHidden && call.pairs == m * call.row_pairs && call.units >= 1 && call.units <= kMaxUnits,
                "HC transition: the sum must be of [", m, ", ", kHidden, "] rows, at most ", kMaxUnits, " units");
  }
  TORCH_CHECK(y || sum || mix, "HC transition: a residual without y needs its mix");
  if (mix) a.mix = read(*mix, {m, kFnRows}, device, "mix");
  a.norm = read(norm, {kHidden}, device, "norm");
  a.squares = write(squares, {m, kBlocks}, device, "squares");
  TORCH_CHECK(out.device() == device && out.scalar_type() == at::kHalf && out.is_contiguous() &&
                  out.sizes() == at::IntArrayRef({m, kHidden}),
              "HC transition: out must be contiguous FP16 [M, 5120]");
  a.out = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
  a.gate = ds41_meeting::counter(gate, device);
  TORCH_CHECK(fn.has_value() == scale.has_value() && fn.has_value() == base.has_value() && fn.has_value() == next.has_value(),
              "HC transition: fn, scale, base and next come together");
  if (fn) {
    a.fn = read(*fn, {kFnRows, kStreams * kHidden}, device, "fn");
    a.scale = read(*scale, {3}, device, "scale");
    a.base = read(*base, {kFnRows}, device, "base");
    a.next = write(*next, {m, kFnRows}, device, "next");
    a.parts = write(parts, {m, kBlocks, kLine}, device, "parts");
  }
  a.norm_eps = static_cast<float>(norm_eps);
  ds41_routes::Routes router{};
  if (routes) {
    TORCH_CHECK(fn && routes->size() == sizeof(router), "HC transition: a router's operands come from ds41_route, with fn");
    std::memcpy(&router, routes->data(), sizeof(router));
    TORCH_CHECK(router.tokens == m && router.split == kBlocks && router.device == device.index(),
                "HC transition: the router's operands are for other rows");
  }
  Shared expert{};
  if (shared) {
    TORCH_CHECK(routes && shared->size() == 12 && m <= kSharedTokens, "HC transition: the shared expert comes with a router, for ",
                "at most ", kSharedTokens, " tokens: the codes, high and scale planes of gate, up and down, parts, hidden, result");
    const std::vector<at::Tensor>& t = *shared;
    const auto half = [&](const at::Tensor& to, int64_t width) {
      TORCH_CHECK(to.device() == device && to.scalar_type() == at::kHalf && to.is_contiguous() &&
                      to.sizes() == at::IntArrayRef({m, width}) && reinterpret_cast<uintptr_t>(to.data_ptr()) % 16 == 0,
                  "HC transition: the shared expert's values must be contiguous 16-byte aligned FP16 [M, ", width, "]");
      return static_cast<__half*>(to.data_ptr());
    };
    expert.gate = planes(&t[0], kSharedWidth, kHidden, device);
    expert.up = planes(&t[3], kSharedWidth, kHidden, device);
    expert.down = planes(&t[6], kHidden, kSharedWidth, device);
    expert.parts = const_cast<float*>(read(t[9], {m, kBlocks, 2 * kSharedWidth}, device, "the shared expert's parts"));
    expert.hidden = half(t[10], kSharedWidth);
    expert.result = half(t[11], kHidden);
  }
  const After after = shared ? kRouterShared : routes ? kRouter : kNothing;
  ds41_meeting::require_together(device.index(), kBlocks, kThreads,
                                 shared ? kSharedRegisters : routes ? kRouterRegisters : kRegisters,
                                 shared_bytes(static_cast<int>(m), after));
  const c10::cuda::CUDAGuard guard(device);
  C10_CUDA_CHECK(launch(a, sum ? &call : nullptr, routes ? &router : nullptr, shared ? &expert : nullptr,
                        at::cuda::getCurrentCUDAStream()));
}

void mixes(const at::Tensor& mix, at::Tensor out, double hc_eps, int64_t iters) {
  TORCH_CHECK(mix.is_cuda() && mix.dim() == 2, "HC mixes: mix must be CUDA FP32 [M, 24]");
  Args a{};
  solver(a, mix.size(0), iters, hc_eps);
  a.mix = read(mix, {mix.size(0), kFnRows}, mix.device(), "mix");
  a.next = write(out, {mix.size(0), kFnRows}, mix.device(), "out");
  const c10::cuda::CUDAGuard guard(mix.device());
  C10_CUDA_CHECK(launch_mixes(a, at::cuda::getCurrentCUDAStream()));
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("transition", &transition);
  m.def("mixes", &mixes);
  m.attr("BLOCKS") = kBlocks;
  m.attr("LINE") = kLine;
}
