// SPDX-License-Identifier: Apache-2.0
// Binding of the prompt rows' HC transition parts (ds41_hc_prompt.cu): tensor contracts, device guard, stream.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <optional>

#include "ds41_hc_prompt_launch.h"

namespace {

using namespace ds41_hc_prompt;

float* fp32(const at::Tensor& t, at::IntArrayRef shape, c10::Device device, const char* name) {
  TORCH_CHECK(t.device() == device && t.scalar_type() == at::kFloat && t.is_contiguous() && t.sizes() == shape &&
                  reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
              "HC transition of prompt rows: ", name, " must be contiguous 16-byte aligned FP32 ", shape, " on the residual's device");
  return static_cast<float*>(t.data_ptr());
}

void parts(at::Tensor residual, const at::Tensor& y, const at::Tensor& post, const at::Tensor& comb, const at::Tensor& pre,
           const std::optional<at::Tensor>& fn, at::Tensor collapsed, at::Tensor collapsed_squares,
           std::optional<at::Tensor> dots, std::optional<at::Tensor> squares) {
  TORCH_CHECK(residual.is_cuda() && residual.dim() == 3 && residual.size(0) >= 1 && residual.size(0) <= kMaxRows,
              "HC transition of prompt rows: residual must be CUDA FP32 [1..", kMaxRows, ", 4, 5120]");
  const auto device = residual.device();
  const int64_t rows = residual.size(0);
  Args a{};
  a.rows = static_cast<int>(rows);
  a.residual = fp32(residual, {rows, kStreams, kHidden}, device, "residual");
  a.y_fp32 = y.scalar_type() == at::kFloat;
  TORCH_CHECK(y.device() == device && (a.y_fp32 || y.scalar_type() == at::kHalf) && y.is_contiguous() &&
                  y.sizes() == at::IntArrayRef({rows, kHidden}) && reinterpret_cast<uintptr_t>(y.data_ptr()) % 16 == 0,
              "HC transition of prompt rows: y must be contiguous 16-byte aligned FP16 or FP32 [rows, 5120]");
  a.y = y.data_ptr();
  a.post = fp32(post, {rows, kStreams}, device, "post");
  a.comb = fp32(comb, {rows, kStreams, kStreams}, device, "comb");
  a.pre = fp32(pre, {rows, kStreams}, device, "pre");
  a.collapsed = fp32(collapsed, {rows, kHidden}, device, "collapsed");
  a.collapsed_squares = fp32(collapsed_squares, {rows, kChunks}, device, "collapsed squares");
  TORCH_CHECK(fn.has_value() == dots.has_value() && fn.has_value() == squares.has_value(),
              "HC transition of prompt rows: fn, dots and squares come together");
  if (fn) {
    a.fn = fp32(*fn, {kFnRows, kStreams * kHidden}, device, "fn");
    a.dots = fp32(*dots, {rows, kChunks, kFnRows}, device, "dots");
    a.squares = fp32(*squares, {rows, kChunks}, device, "squares");
  }
  const c10::cuda::CUDAGuard guard(device);
  C10_CUDA_CHECK(launch(a, at::cuda::getCurrentCUDAStream()));
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("parts", &parts); }
