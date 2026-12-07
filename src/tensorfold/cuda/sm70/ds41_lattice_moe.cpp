// SPDX-License-Identifier: Apache-2.0
// pybind entry points of the DeepSeek-V4.1 TurboMind lattice prefill MoE extension (see ds41_lattice_moe.py) and the
// tensor side of its glue kernels (ds41_lattice_moe.cu): argument checks, device guard and current stream.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string>
#include "ds41_lattice_moe_launch.h"

namespace ds41kern {
void lattice_gemm_op(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t,
                     int64_t, int64_t, std::optional<torch::Tensor>, int64_t, int64_t);
std::string variant_name_op(int64_t, int64_t);
void lattice_gemm_rows_op(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t,
                          int64_t, int64_t, torch::Tensor, int64_t, int64_t);
std::string row_variant_name_op(int64_t, int64_t);
void lattice_gemm_down_op(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t,
                          int64_t, int64_t);
std::string down_variant_name_op(int64_t, int64_t);
}  // namespace ds41kern
void gguf_prefill_transcode_sm70(torch::Tensor, torch::Tensor, int64_t, int64_t, torch::Tensor,
                                 std::optional<torch::Tensor>, torch::Tensor, torch::Tensor, int64_t, int64_t,
                                 int64_t, int64_t, int64_t, torch::Tensor);
void gguf_prefill_transcode_down_fragments_sm70(torch::Tensor, torch::Tensor, int64_t, int64_t, torch::Tensor,
                                                std::optional<torch::Tensor>, torch::Tensor, torch::Tensor, int64_t,
                                                int64_t, int64_t, int64_t, int64_t, torch::Tensor);
void gguf_check_rows_sm70(torch::Tensor, int64_t, int64_t, int64_t, torch::Tensor);
void gguf_check_fragments_sm70(torch::Tensor, int64_t, int64_t, torch::Tensor);
namespace {

namespace launch = tensorfold::ds41_lattice_moe;

void same_device(const torch::Tensor& a, const torch::Tensor& b) {
  TORCH_CHECK(a.is_cuda() && a.device() == b.device(), "ds41 lattice MoE: tensors must share one CUDA device");
}

}  // namespace

void ds41_lattice_rows(const torch::Tensor& order, torch::Tensor rows, torch::Tensor inverse, int64_t top) {
  same_device(order, rows);
  same_device(order, inverse);
  TORCH_CHECK(order.scalar_type() == torch::kLong && rows.scalar_type() == torch::kInt &&
                  inverse.scalar_type() == torch::kInt && order.is_contiguous() && rows.numel() == order.numel() &&
                  inverse.numel() == order.numel() && top > 0,
              "ds41 lattice MoE rows: int64 order, int32 rows/inverse of equal length");
  const int64_t routes = order.numel();
  if (!routes) return;
  const c10::cuda::CUDAGuard guard(order.device());
  C10_CUDA_CHECK(launch::rows(order.data_ptr<int64_t>(), rows.data_ptr<int32_t>(), inverse.data_ptr<int32_t>(), routes,
                              int(top), at::cuda::getCurrentCUDAStream()));
}

void ds41_lattice_tile_lists(const torch::Tensor& offsets, torch::Tensor lists, torch::Tensor counts, int64_t experts,
                             int64_t tile) {
  same_device(offsets, lists);
  same_device(offsets, counts);
  const int64_t tiles = (experts + tile - 1) / tile;
  TORCH_CHECK(offsets.scalar_type() == torch::kInt && lists.scalar_type() == torch::kInt &&
                  counts.scalar_type() == torch::kInt && offsets.numel() >= experts + 1 &&
                  lists.numel() == tiles * tile && counts.numel() == tiles && tile > 0,
              "ds41 lattice MoE tile lists: geometry");
  const c10::cuda::CUDAGuard guard(offsets.device());
  C10_CUDA_CHECK(launch::tile_lists(offsets.data_ptr<int32_t>(), lists.data_ptr<int32_t>(), counts.data_ptr<int32_t>(),
                                    tiles, int(experts), int(tile), at::cuda::getCurrentCUDAStream()));
}

void ds41_lattice_swiglu(const torch::Tensor& proj, const torch::Tensor& weights, const torch::Tensor& order,
                         const torch::Tensor& valid, torch::Tensor hidden, double limit) {
  for (const torch::Tensor* t : std::initializer_list<const torch::Tensor*>{&weights, &order, &valid, &hidden})
    same_device(proj, *t);
  const int64_t routes = proj.size(0), width = hidden.size(1);
  TORCH_CHECK(proj.scalar_type() == torch::kFloat && hidden.scalar_type() == torch::kHalf &&
                  weights.scalar_type() == torch::kFloat && order.scalar_type() == torch::kLong &&
                  valid.scalar_type() == torch::kInt && proj.is_contiguous() && hidden.is_contiguous() &&
                  weights.is_contiguous() && order.numel() == routes && weights.numel() == routes &&
                  hidden.size(0) == routes && proj.size(1) == 2 * width,
              "ds41 lattice MoE SwiGLU: FP32 [R, 2W] -> FP16 [R, W], FP32 weights, int64 order");
  if (!routes) return;
  const c10::cuda::CUDAGuard guard(proj.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  half* out = reinterpret_cast<half*>(hidden.data_ptr<at::Half>());
  C10_CUDA_CHECK(launch::swiglu(proj.data_ptr<float>(), weights.data_ptr<float>(), order.data_ptr<int64_t>(),
                                valid.data_ptr<int32_t>(), out, routes, int(width), float(limit), stream));
}

void ds41_lattice_combine(const torch::Tensor& down, const torch::Tensor& inverse, const torch::Tensor& valid,
                          torch::Tensor out, int64_t top) {
  for (const torch::Tensor* t : std::initializer_list<const torch::Tensor*>{&inverse, &valid, &out})
    same_device(down, *t);
  const int64_t tokens = out.size(0), hidden = out.size(1);
  TORCH_CHECK(down.scalar_type() == torch::kHalf && out.scalar_type() == torch::kHalf &&
                  inverse.scalar_type() == torch::kInt && valid.scalar_type() == torch::kInt &&
                  down.is_contiguous() && out.is_contiguous() && down.size(1) == hidden && hidden % 8 == 0 &&
                  inverse.numel() == tokens * top && down.size(0) == tokens * top,
              "ds41 lattice MoE combine: FP16 [T * top, H] -> [T, H]");
  if (!tokens) return;
  const c10::cuda::CUDAGuard guard(down.device());
  C10_CUDA_CHECK(launch::combine(reinterpret_cast<const half*>(down.data_ptr<at::Half>()), inverse.data_ptr<int32_t>(),
                                 valid.data_ptr<int32_t>(), reinterpret_cast<half*>(out.data_ptr<at::Half>()), tokens,
                                 int(hidden), int(top), at::cuda::getCurrentCUDAStream()));
}

void ds41_lattice_combine_fp32_sp(const torch::Tensor& down, const torch::Tensor& inverse,
                                  const torch::Tensor& valid, torch::Tensor out) {
  constexpr int hidden = 5120, top = 6, max_tokens = 8192;
  for (const torch::Tensor* input : std::initializer_list<const torch::Tensor*>{&inverse, &valid, &out})
    same_device(down, *input);
  TORCH_CHECK(out.dim() == 2 && out.size(1) == hidden && out.size(0) >= 1024 && out.size(0) <= max_tokens &&
                  out.scalar_type() == torch::kFloat && out.is_contiguous(),
              "ds41 SP lattice FP32 combine needs contiguous [1024..8192, 5120] output");
  const int64_t tokens = out.size(0), routes = tokens * top;
  TORCH_CHECK(down.dim() == 2 && down.size(0) == routes && down.size(1) == hidden &&
                  down.scalar_type() == torch::kHalf && down.is_contiguous() &&
                  inverse.scalar_type() == torch::kInt && inverse.is_contiguous() && inverse.numel() == routes &&
                  valid.scalar_type() == torch::kInt && valid.is_contiguous() && valid.numel() == 1,
              "ds41 SP lattice FP32 combine needs matching half routes and int32 index and valid buffers");
  const auto destination = reinterpret_cast<uintptr_t>(out.data_ptr());
  TORCH_CHECK(destination % 16 == 0 && reinterpret_cast<uintptr_t>(down.data_ptr()) % 16 == 0,
              "ds41 SP lattice FP32 combine needs aligned route rows and output");
  for (const torch::Tensor* input : std::initializer_list<const torch::Tensor*>{&down, &inverse, &valid}) {
    const auto source = reinterpret_cast<uintptr_t>(input->data_ptr());
    TORCH_CHECK(source < destination ? destination - source >= static_cast<uintptr_t>(input->nbytes())
                                     : source - destination >= static_cast<uintptr_t>(out.nbytes()),
                "ds41 SP lattice FP32 combine needs disjoint inputs and output");
  }
  const c10::cuda::CUDAGuard guard(down.device());
  C10_CUDA_CHECK(launch::combine_fp32(reinterpret_cast<const half*>(down.data_ptr<at::Half>()),
                                      inverse.data_ptr<int32_t>(), valid.data_ptr<int32_t>(), out.data_ptr<float>(),
                                      tokens, hidden, top, at::cuda::getCurrentCUDAStream()));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("lattice_gemm", &ds41kern::lattice_gemm_op);
  m.def("variant_name", &ds41kern::variant_name_op);
  m.def("lattice_gemm_rows", &ds41kern::lattice_gemm_rows_op);
  m.def("row_variant_name", &ds41kern::row_variant_name_op);
  m.def("lattice_gemm_down", &ds41kern::lattice_gemm_down_op);
  m.def("down_variant_name", &ds41kern::down_variant_name_op);
  m.def("transcode", &gguf_prefill_transcode_sm70);
  m.def("transcode_down_fragments", &gguf_prefill_transcode_down_fragments_sm70);
  m.def("check_rows", &gguf_check_rows_sm70);
  m.def("check_fragments", &gguf_check_fragments_sm70);
  m.def("rows", &ds41_lattice_rows);
  m.def("tile_lists", &ds41_lattice_tile_lists);
  m.def("swiglu", &ds41_lattice_swiglu);
  m.def("combine", &ds41_lattice_combine);
  m.def("combine_fp32_sp", &ds41_lattice_combine_fp32_sp);
}
