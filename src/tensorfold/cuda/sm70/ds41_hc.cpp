// SPDX-License-Identifier: Apache-2.0
// Binding of the DeepSeek-V4.1 single-launch HC transition (ds41_hc.cu): tensor contracts, device guard, stream.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <optional>
#include "ds41_hc_launch.h"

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

// Every CTA waits for all of them, so all must fit on the GPU at once.
void require_resident(int device, int64_t shared) {
  const cudaDeviceProp* p = at::cuda::getDeviceProperties(device);
  const int64_t fit = shared ? static_cast<int64_t>(p->sharedMemPerMultiprocessor) / (shared + 1024) : 1;
  TORCH_CHECK(p->multiProcessorCount * fit >= kBlocks, "HC transition: ", kBlocks, " blocks of ", shared,
              " shared bytes do not fit on ", p->multiProcessorCount, " SMs together");
}

void transition(at::Tensor residual, const at::Tensor& y, const at::Tensor& post, const at::Tensor& comb,
                const at::Tensor& pre, const at::Tensor& norm, const std::optional<at::Tensor>& fn,
                const std::optional<at::Tensor>& scale, const std::optional<at::Tensor>& base, at::Tensor out,
                std::vector<at::Tensor> next, at::Tensor parts, at::Tensor squares, at::Tensor gate, double norm_eps,
                double hc_eps, int64_t iters) {
  TORCH_CHECK(residual.is_cuda() && residual.dim() == 3, "HC transition: residual must be CUDA FP32 [M, 4, 5120]");
  const auto device = residual.device();
  const int64_t m = residual.size(0);
  TORCH_CHECK(m >= 1 && m <= kMaxTokens, "HC transition: 1..", kMaxTokens, " tokens, not ", m);
  TORCH_CHECK(iters >= 1 && iters <= 1000, "HC transition: 1..1000 iterations");
  Args a{};
  a.residual = write(residual, {m, kStreams, kHidden}, device, "residual");
  a.y_fp32 = y.scalar_type() == at::kFloat;
  TORCH_CHECK(y.device() == device && (a.y_fp32 || y.scalar_type() == at::kHalf) && y.is_contiguous() &&
                  y.sizes() == at::IntArrayRef({m, kHidden}) && reinterpret_cast<uintptr_t>(y.data_ptr()) % 16 == 0,
              "HC transition: y must be contiguous 16-byte aligned FP16 or FP32 [M, 5120]");
  a.y = y.data_ptr();
  a.post = read(post, {m, 4}, device, "post");
  a.comb = read(comb, {m, 4, 4}, device, "comb");
  a.pre = read(pre, {m, 4}, device, "pre");
  a.norm = read(norm, {kHidden}, device, "norm");
  a.squares = write(squares, {m, kBlocks}, device, "squares");
  TORCH_CHECK(out.device() == device && out.scalar_type() == at::kHalf && out.is_contiguous() &&
                  out.sizes() == at::IntArrayRef({m, kHidden}),
              "HC transition: out must be contiguous FP16 [M, 5120]");
  a.out = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
  TORCH_CHECK(gate.device() == device && gate.scalar_type() == at::kInt && gate.is_contiguous() && gate.numel() == 2,
              "HC transition: gate must be INT32 [2]");
  a.gate = gate.data_ptr<int>();
  const bool mix = fn.has_value();
  TORCH_CHECK(mix == scale.has_value() && mix == base.has_value() && next.size() == (mix ? 3u : 0u),
              "HC transition: fn, scale, base and the three next mixes come together");
  if (mix) {
    a.fn = read(*fn, {kFnRows, kStreams * kHidden}, device, "fn");
    a.scale = read(*scale, {3}, device, "scale");
    a.base = read(*base, {kFnRows}, device, "base");
    a.next_pre = write(next[0], {m, 4}, device, "next pre");
    a.next_post = write(next[1], {m, 4}, device, "next post");
    a.next_comb = write(next[2], {m, 4, 4}, device, "next comb");
    a.parts = write(parts, {m, kBlocks, kLine}, device, "parts");
  }
  a.tokens = static_cast<int>(m);
  a.iters = static_cast<int>(iters);
  a.norm_eps = static_cast<float>(norm_eps);
  a.hc_eps = static_cast<float>(hc_eps);
  require_resident(device.index(), shared_bytes(static_cast<int>(m)));
  const c10::cuda::CUDAGuard guard(device);
  C10_CUDA_CHECK(launch(a, at::cuda::getCurrentCUDAStream()));
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("transition", &transition);
  m.attr("BLOCKS") = kBlocks;
  m.attr("LINE") = kLine;
}
