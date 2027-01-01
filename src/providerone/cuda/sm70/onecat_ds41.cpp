// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Tensor bindings of the DeepSeek-V4.1 routed-expert integer-dot operators (onecat_ds41.cu, adapted from
// 1CatAI/1Cat-vLLM gguf_dp4a_sm70.cu): the host checks (upstream's plus the alignment the kernels' word loads
// assume), device guards and streams around onecat_ds41_launch.h's torch-free launchers.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>

#include "onecat_ds41_launch.h"

namespace {
namespace launch = providerone::onecat_ds41;
using launch::kHidden;
using launch::kQ8_1Bytes;
using launch::kRows;
using launch::kTop;

int block_bytes(int64_t type) {
  return type == 16 ? 66 : type == 17 ? 74 : 56;
}

void require_sm70(const torch::Tensor& t) {
  TORCH_CHECK(t.is_cuda(), "DeepSeek-V4.1 SM70 operators require CUDA tensors");
  const auto* props = at::cuda::getDeviceProperties(t.get_device());
  TORCH_CHECK(props->major == 7 && props->minor == 0, "GGUF dp4a requires SM70");
}

bool aligned(const torch::Tensor& t, int64_t bytes) {
  return reinterpret_cast<uintptr_t>(t.data_ptr()) % bytes == 0;
}

void check_ids(const torch::Tensor& ids, const torch::Tensor& like, int64_t m) {
  TORCH_CHECK(ids.device() == like.device() &&
                  (ids.scalar_type() == torch::kInt32 ||
                   ids.scalar_type() == torch::kInt64) &&
                  ids.is_contiguous() && ids.dim() == 2 && ids.size(0) == m &&
                  ids.size(1) == kTop,
              "V4.1 routes require contiguous int32/int64 ids [M,6]");
}

void check_gate_up(const torch::Tensor& out, const torch::Tensor& activation,
                   const torch::Tensor& ids, const torch::Tensor& gate,
                   const torch::Tensor& up, int64_t type) {
  TORCH_CHECK(type == 16 || type == 17 || type == 29,
              "V4.1 gate/up requires IQ2_XXS(16)/IQ2_XS(17)/IQ1_M(29)");
  require_sm70(activation);
  TORCH_CHECK(activation.scalar_type() == torch::kUInt8 &&
                  activation.dim() == 3 && activation.size(0) >= 1 &&
                  activation.size(0) <= 6 && activation.size(1) == kHidden / 32 &&
                  activation.size(2) == kQ8_1Bytes &&
                  activation.is_contiguous() && aligned(activation, 4),
              "V4.1 gate/up requires Q8_1 [M<=6,160,36] activation");
  const int64_t m = activation.size(0);
  check_ids(ids, activation, m);
  const int64_t bytes = kHidden / 256 * block_bytes(type);
  TORCH_CHECK(gate.device() == activation.device() &&
                  up.device() == activation.device() &&
                  gate.scalar_type() == torch::kUInt8 &&
                  up.scalar_type() == torch::kUInt8 && gate.is_contiguous() &&
                  up.is_contiguous() && gate.dim() == 3 &&
                  gate.sizes() == up.sizes() && gate.size(0) > 0 &&
                  gate.size(0) <= 65535 && gate.size(1) == kRows &&
                  (gate.size(2) == bytes || gate.size(2) == (bytes + 7) / 8 * 8) &&
                  aligned(gate, 2) && aligned(up, 2),
              "V4.1 gate/up requires original expert rows [E,576,20*block]");
  TORCH_CHECK(out.device() == activation.device() && out.is_contiguous() &&
                  out.scalar_type() == torch::kFloat16 && out.dim() == 4 &&
                  out.size(0) == m && out.size(1) == kTop && out.size(2) == 2 &&
                  out.size(3) == kRows,
              "V4.1 gate/up requires FP16 output [M,6,2,576]");
}
}  // namespace

void ds41_quantize_q8_1(torch::Tensor out, const torch::Tensor& input) {
  require_sm70(input);
  TORCH_CHECK(input.dim() == 2 && input.is_contiguous() &&
                  input.scalar_type() == torch::kFloat16 && input.size(0) >= 1 &&
                  input.size(0) <= 20 && input.size(1) > 0 &&
                  input.size(1) % 256 == 0 && out.device() == input.device() &&
                  out.scalar_type() == torch::kUInt8 && out.is_contiguous() &&
                  out.dim() == 3 && out.size(0) == input.size(0) &&
                  out.size(1) == input.size(1) / 32 &&
                  out.size(2) == kQ8_1Bytes && aligned(out, 4),
              "Expected FP16 [M<=20,K%256] and Q8_1 [M,K/32,36]");
  const c10::cuda::CUDAGuard guard(input.device());
  C10_CUDA_CHECK(launch::launch_quantize_q8_1(out.data_ptr(), input.data_ptr(), input.size(0), input.size(1),
                                              at::cuda::getCurrentCUDAStream()));
}

void ds41_swiglu_q8(torch::Tensor out, const torch::Tensor& projection,
                    const torch::Tensor& probabilities) {
  require_sm70(projection);
  TORCH_CHECK(projection.is_contiguous() &&
                  projection.scalar_type() == torch::kFloat16 &&
                  projection.dim() == 4 && projection.size(0) > 0 &&
                  projection.size(0) <= 6 && projection.size(1) == 6 &&
                  projection.size(2) == 2 && projection.size(3) == 576 &&
                  out.device() == projection.device() && out.is_contiguous() &&
                  out.scalar_type() == torch::kUInt8 && out.dim() == 4 &&
                  out.size(0) == projection.size(0) && out.size(1) == 6 &&
                  out.size(2) == 18 && out.size(3) == kQ8_1Bytes &&
                  probabilities.device() == projection.device() &&
                  probabilities.is_contiguous() &&
                  probabilities.scalar_type() == torch::kFloat32 &&
                  probabilities.dim() == 2 &&
                  probabilities.size(0) == projection.size(0) &&
                  probabilities.size(1) == 6,
              "V4.1 SwiGLU Q8 requires FP16 M1..6 projections and FP32 routes");
  const c10::cuda::CUDAGuard guard(projection.device());
  C10_CUDA_CHECK(launch::launch_swiglu_q8(out.data_ptr(), projection.data_ptr(), probabilities.data_ptr<float>(),
                                          projection.size(0), at::cuda::getCurrentCUDAStream()));
}

void ds41_shared_swiglu(torch::Tensor out, const torch::Tensor& gate,
                        const torch::Tensor& up) {
  require_sm70(gate);
  TORCH_CHECK(gate.dim() == 2 && gate.stride(1) == 1 &&
                  gate.scalar_type() == torch::kFloat16 &&
                  up.device() == gate.device() &&
                  up.scalar_type() == torch::kFloat16 &&
                  up.sizes() == gate.sizes() && up.strides() == gate.strides() &&
                  out.device() == gate.device() &&
                  out.is_contiguous() && out.scalar_type() == torch::kFloat16 &&
                  out.sizes() == gate.sizes() && gate.size(0) <= 65535,
              "V4.1 shared SwiGLU requires FP16 matrices of one shape and row stride");
  if (!gate.numel()) return;
  const c10::cuda::CUDAGuard guard(gate.device());
  C10_CUDA_CHECK(launch::launch_shared_swiglu(out.data_ptr(), gate.data_ptr(), up.data_ptr(), int(gate.size(0)),
                                              int(gate.size(1)), gate.stride(0), at::cuda::getCurrentCUDAStream()));
}

void ds41_gate_up(torch::Tensor out, const torch::Tensor& activation,
                  const torch::Tensor& ids, const torch::Tensor& gate,
                  const torch::Tensor& up, int64_t type) {
  check_gate_up(out, activation, ids, gate, up, type);
  const c10::cuda::CUDAGuard guard(activation.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(launch::launch_gate_up(int(type), ids.scalar_type() == torch::kInt32, out.data_ptr(),
                                        activation.data_ptr(), ids.data_ptr(), gate.data_ptr<uint8_t>(),
                                        up.data_ptr<uint8_t>(), ids.numel(), gate.size(2), gate.size(0), stream));
}

void ds41_gate_adaptive(torch::Tensor out, const torch::Tensor& activation,
                        const torch::Tensor& ids, const torch::Tensor& gate,
                        const torch::Tensor& up, int64_t type) {
  check_gate_up(out, activation, ids, gate, up, type);
  TORCH_CHECK(type == 29 && activation.size(0) == 6,
              "V4.1 adaptive gate/up is the M6 IQ1_M schedule");
  const c10::cuda::CUDAGuard guard(activation.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  auto compact = torch::empty({6, 6}, ids.options().dtype(torch::kInt32));
  auto mode = torch::empty({1}, ids.options().dtype(torch::kInt32));
  C10_CUDA_CHECK(launch::launch_gate_adaptive(ids.scalar_type() == torch::kInt32, out.data_ptr(),
                                              activation.data_ptr(), ids.data_ptr(), gate.data_ptr<uint8_t>(),
                                              up.data_ptr<uint8_t>(), ids.numel(), gate.size(2), gate.size(0),
                                              compact.data_ptr<int32_t>(), mode.data_ptr<int>(), stream));
}

void ds41_down(torch::Tensor out, const torch::Tensor& input,
               const torch::Tensor& ids, const torch::Tensor& weights,
               int64_t type, int64_t left) {
  TORCH_CHECK(type == 16 || type == 17 || type == 29,
              "V4.1 down requires IQ2_XXS(16)/IQ2_XS(17)/IQ1_M(29)");
  require_sm70(input);
  TORCH_CHECK(input.is_contiguous() && input.scalar_type() == torch::kUInt8 &&
                  input.dim() == 4 && input.size(0) >= 1 && input.size(0) <= 6 &&
                  input.size(1) == kTop && input.size(2) == 18 &&
                  input.size(3) == kQ8_1Bytes && aligned(input, 4),
              "V4.1 down requires Q8_1 input [M<=6,6,18,36]");
  TORCH_CHECK(left >= 0 && left < 256 && left % 64 == 0,
              "V4.1 down left offset must be 0/64/128/192");
  check_ids(ids, input, input.size(0));
  TORCH_CHECK(out.device() == input.device() && out.is_contiguous() &&
                  out.scalar_type() == torch::kFloat16 && out.dim() == 2 &&
                  out.size(0) == input.size(0) && out.size(1) == kHidden,
              "V4.1 down requires FP16 output [M,5120]");
  TORCH_CHECK(weights.device() == input.device() && weights.is_contiguous() &&
                  weights.scalar_type() == torch::kUInt8 && weights.dim() == 3 &&
                  weights.size(0) > 0 && weights.size(0) <= 65535 &&
                  weights.size(1) == kHidden &&
                  weights.size(2) == ((left + 576 + 255) / 256) * block_bytes(type) &&
                  aligned(weights, 2),
              "V4.1 down requires original rows [E,5120,3*block]");
  const c10::cuda::CUDAGuard guard(input.device());
  C10_CUDA_CHECK(launch::launch_down(int(type), ids.scalar_type() == torch::kInt32, out.data_ptr(), input.data_ptr(),
                                     ids.data_ptr(), weights.data_ptr<uint8_t>(), input.size(0), out.size(1),
                                     weights.size(2), weights.size(0), int(left),
                                     at::cuda::getCurrentCUDAStream()));
}

void ds41_dequantize(torch::Tensor out, const torch::Tensor& packed,
                     int64_t type) {
  require_sm70(packed);
  int block, bytes;
  switch (type) {
    case 8: block = 32; bytes = 34; break;
    case 13: block = 256; bytes = 176; break;
    case 16: block = 256; bytes = 66; break;
    case 17: block = 256; bytes = 74; break;
    case 20: block = 32; bytes = 18; break;
    case 29: block = 256; bytes = 56; break;
    default: TORCH_CHECK(false, "dequantize supports GGML types 8/13/16/17/20/29, got ", type);
  }
  TORCH_CHECK(packed.scalar_type() == torch::kUInt8 && packed.dim() == 2 &&
                  packed.is_contiguous() && out.device() == packed.device() &&
                  out.scalar_type() == torch::kFloat16 && out.dim() == 2 &&
                  out.is_contiguous() && aligned(out, 16) &&
                  out.size(0) == packed.size(0) && out.size(1) > 0 &&
                  out.size(1) <= INT32_MAX && out.size(1) % block == 0 &&
                  packed.size(1) == out.size(1) / block * bytes,
              "dequantize requires uint8 [rows, cols/block*bytes] and FP16 [rows, cols]");
  const int64_t rows = packed.size(0), cols = out.size(1);
  if (!rows) return;
  const c10::cuda::CUDAGuard guard(packed.device());
  C10_CUDA_CHECK(launch::launch_dequantize(int(type), packed.data_ptr<uint8_t>(), out.data_ptr(), rows,
                                           packed.size(1), cols, at::cuda::getCurrentCUDAStream()));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("quantize_q8_1", &ds41_quantize_q8_1);
  m.def("swiglu_q8", &ds41_swiglu_q8);
  m.def("shared_swiglu", &ds41_shared_swiglu);
  m.def("gate_up", &ds41_gate_up);
  m.def("gate_adaptive", &ds41_gate_adaptive);
  m.def("down", &ds41_down);
  m.def("dequantize", &ds41_dequantize);
}
