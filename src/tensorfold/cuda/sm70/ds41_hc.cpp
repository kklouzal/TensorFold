// SPDX-License-Identifier: Apache-2.0
// Binding of the DeepSeek-V4.1 single-launch HC transition (ds41_hc.cu): tensor contracts, device guard, stream.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstring>
#include <optional>
#include <string>
#include <tuple>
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
                const std::optional<std::string>& sum, const std::vector<std::tuple<at::Tensor, int64_t, int64_t>>& ahead) {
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
    TORCH_CHECK(call.dims == kHidden && call.pairs == m * call.row_pairs && call.units >= 1 && call.units <= kMaxUnits &&
                    reinterpret_cast<uintptr_t>(call.recv) % 16 == 0,
                "HC transition: the sum must be of [", m, ", ", kHidden, "] rows, at most ", kMaxUnits, " units");
    a.y = call.recv;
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
  TORCH_CHECK(ahead.size() <= kAhead, "HC transition: at most ", kAhead, " tensors ahead");
  for (const auto& [t, run, stride] : ahead) {
    const int64_t bytes = static_cast<int64_t>(t.nbytes());
    TORCH_CHECK(t.device() == device && t.is_contiguous() && run >= kFetch && run % kFetch == 0 && run <= stride &&
                    bytes >= run && bytes <= (int64_t{1} << 30),
                "HC transition: what is ahead must be contiguous on the residual's device, in runs of whole ", kFetch, " bytes");
    a.ahead[a.aheads++] = {static_cast<const char*>(t.data_ptr()), stride, static_cast<int>((bytes - run) / stride + 1),
                           static_cast<int>(run / kFetch)};
  }
  ds41_meeting::require_together(device.index(), kBlocks, kThreads, kRegisters, shared_bytes(static_cast<int>(m)));
  const c10::cuda::CUDAGuard guard(device);
  C10_CUDA_CHECK(launch(a, sum ? &call : nullptr, at::cuda::getCurrentCUDAStream()));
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
