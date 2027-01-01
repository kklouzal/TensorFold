// SPDX-License-Identifier: Apache-2.0
// ds41kern (agent G, patch 340): the tensor side of the grouped expert GEMMs (ds41kern_op.cu): argument checks, device
// guard and current stream, then the launch of ds41kern_launch.h.
#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <initializer_list>

#include "ds41kern_launch.h"

namespace ds41kern {
namespace {

// `columns` of a product for the rows of `out`; rows, second and scales: gate|up.
void launch(torch::Tensor& out, int64_t columns, const torch::Tensor& x, const torch::Tensor& tiles, const torch::Tensor& table,
            const torch::Tensor* rows, const torch::Tensor* second, const torch::Tensor* scales, int64_t type, Weights from) {
  for (const torch::Tensor* t : std::initializer_list<const torch::Tensor*>{&out, &tiles, &table})
    TORCH_CHECK(t->is_cuda() && t->device() == x.device() && t->is_contiguous(),
                "ds41 grouped GEMM: contiguous tensors on the input's CUDA device");
  TORCH_CHECK(type == 16 || type == 17 || type == 29, "ds41 grouped GEMM: GGUF type ", type, " unsupported (16, 17, 29)");
  TORCH_CHECK(x.dim() == 2 && x.scalar_type() == torch::kHalf && x.stride(1) == 1 && out.dim() == 2 &&
                  out.scalar_type() == torch::kHalf && tiles.scalar_type() == torch::kInt && tiles.dim() == 2 &&
                  tiles.size(0) > 1 && tiles.size(0) <= 1 << 16 && tiles.size(1) == 2 && table.scalar_type() == torch::kLong &&
                  table.dim() == 2 && table.size(1) == 2 && x.stride(0) <= 1 << 20 && columns <= 1 << 14,
              "ds41 grouped GEMM: FP16 rows, int32 tiles [1 + N, 2], int64 table [E, 2]");
  const c10::cuda::CUDAGuard guard(x.device());
  grouped_gemm(int(type), from, int(tiles.size(0) - 1), tiles.data_ptr<int>(), int(columns), int(x.size(1)), x.data_ptr(),
               int(x.stride(0)), rows ? rows->data_ptr<int>() : nullptr, table.data_ptr(),
               second ? second->data_ptr<int64_t>() : nullptr, scales ? scales->data_ptr<float>() : nullptr, out.data_ptr(),
               at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

// For the places p of the tiles: hidden[p, c] = the SwiGLU of row rows[p] of x times row c of the expert's gate and up, times
// scales[p]. The caller (ds41_lattice_moe) guarantees the places, and the banks the table and `second` point to.
void gemm_gate_up(torch::Tensor hidden, const torch::Tensor& x, const torch::Tensor& tiles, const torch::Tensor& table,
                  const torch::Tensor& second, const torch::Tensor& rows, const torch::Tensor& scales, int64_t type) {
  for (const torch::Tensor* t : {&second, &rows, &scales})
    TORCH_CHECK(t->is_cuda() && t->device() == x.device() && t->is_contiguous(),
                "ds41 grouped GEMM: contiguous tensors on the input's CUDA device");
  TORCH_CHECK(second.scalar_type() == torch::kLong && second.numel() == table.size(0) && rows.scalar_type() == torch::kInt &&
                  scales.scalar_type() == torch::kFloat && scales.numel() == rows.numel() && hidden.size(0) == rows.numel() &&
                  x.size(1) == 5120 && hidden.size(1) > 0 && hidden.size(1) % 64 == 0,
              "ds41 grouped GEMM: rows of 5120, their int32 indices and FP32 scales, int64 addresses of up, and hidden rows "
              "of whole tiles of 64 columns");
  launch(hidden, 2 * hidden.size(1), x, tiles, table, &rows, &second, &scales, type, Weights::gate_up);
}

// For the places p of the tiles: out[p, :] = row p of x times the expert's down, from an ETP4 rank's fragments (576 inputs) or
// whole-block GGUF rows (1152 or 2304). The caller (ds41_lattice_moe) guarantees the places and the banks the table points to.
void gemm_down(torch::Tensor out, const torch::Tensor& x, const torch::Tensor& tiles, const torch::Tensor& table, int64_t type) {
  const int64_t k = x.size(1);
  TORCH_CHECK((k == 576 || k == 1152 || k == 2304) && out.size(0) == x.size(0) && out.size(1) == 5120,
              "ds41 grouped GEMM: down takes 576, 1152 or 2304 inputs to 5120");
  launch(out, out.size(1), x, tiles, table, nullptr, nullptr, nullptr, type, k == 576 ? Weights::fragments : Weights::rows);
}

}  // namespace ds41kern
