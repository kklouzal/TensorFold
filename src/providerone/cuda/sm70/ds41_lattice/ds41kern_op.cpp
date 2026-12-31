// SPDX-License-Identifier: Apache-2.0
// ds41kern (agent G, patch 340): the tensor side of the grouped expert GEMMs (ds41kern_op.cu): argument checks, device
// guard and current stream, then the launch of ds41kern_launch.h.
#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <climits>

#include "ds41kern_launch.h"

namespace ds41kern {
namespace {

void check(const torch::Tensor& out, const torch::Tensor& x, const torch::Tensor& offsets, const torch::Tensor& table,
           int64_t m, int64_t type, torch::ScalarType result) {
  for (const torch::Tensor* t : {&out, &offsets, &table})
    TORCH_CHECK(t->is_cuda() && t->device() == x.device() && t->is_contiguous(),
                "ds41 grouped GEMM: contiguous tensors on the input's CUDA device");
  const int64_t experts = offsets.numel() - 1;
  TORCH_CHECK(type == 16 || type == 17 || type == 29, "ds41 grouped GEMM: GGUF type ", type, " unsupported (16, 17, 29)");
  TORCH_CHECK(x.dim() == 2 && x.scalar_type() == torch::kHalf && x.stride(1) == 1 && out.dim() == 2 &&
                  out.scalar_type() == result && out.size(0) == m && out.size(1) > 0 && out.size(1) % 128 == 0 &&
                  offsets.scalar_type() == torch::kInt && table.scalar_type() == torch::kLong && experts > 0 &&
                  table.numel() == 2 * experts && m <= INT_MAX && x.stride(0) <= INT_MAX && experts <= INT_MAX,
              "ds41 grouped GEMM: FP16 rows, whole tiles of 128 columns, int32 offsets [E + 1], int64 table [E, 2]");
}

void launch(torch::Tensor& out, const torch::Tensor& x, const torch::Tensor& offsets, const torch::Tensor& table,
            const torch::Tensor* rows, const torch::Tensor* second, int64_t type, Weights from, int64_t tile) {
  if (out.size(0) == 0) return;
  const int device = int(x.get_device());
  TORCH_CHECK(device < kMaxDevices, "ds41 grouped GEMM: device index");
  const c10::cuda::CUDAGuard guard(x.device());
  const Status status = grouped_gemm(
      device, int(type), from, int(std::min<int64_t>(tile, INT_MAX)), int(out.size(0)), int(out.size(1)), int(x.size(1)),
      int(offsets.numel() - 1), x.data_ptr(), int(x.stride(0)), rows ? rows->data_ptr<int>() : nullptr,
      offsets.data_ptr<int>(), table.data_ptr(), second ? second->data_ptr<int64_t>() : nullptr, out.data_ptr(),
      at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(status != Status::kNotBuilt, "ds41 grouped GEMM: no tile of ", tile, " rows");
  TORCH_CHECK(status == Status::kOk, "ds41 grouped GEMM: TurboMind launch failed");
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

// out[r, 2 c] / [r, 2 c + 1]: row rows[r] of x times row c of its expert's gate / up. The caller
// (ds41_lattice_moe.Tables.gate_up) guarantees the banks the table and `second` point to.
void gemm_gate_up(torch::Tensor out, const torch::Tensor& x, const torch::Tensor& offsets, const torch::Tensor& table,
                  const torch::Tensor& second, const torch::Tensor& rows, int64_t type, int64_t tile) {
  check(out, x, offsets, table, rows.numel(), type, torch::kFloat);
  for (const torch::Tensor* t : {&second, &rows})
    TORCH_CHECK(t->is_cuda() && t->device() == x.device() && t->is_contiguous(),
                "ds41 grouped GEMM: contiguous tensors on the input's CUDA device");
  TORCH_CHECK(second.scalar_type() == torch::kLong && second.numel() == offsets.numel() - 1 &&
                  rows.scalar_type() == torch::kInt && x.size(1) == 5120,
              "ds41 grouped GEMM: rows of 5120, their int32 indices and int64 addresses of up");
  launch(out, x, offsets, table, &rows, &second, type, Weights::gate_up, tile);
}

// out[r, :]: row r of x times its expert's down, from an ETP4 rank's fragments (576 inputs) or whole-block GGUF rows (1152 or
// 2304). The caller (ds41_lattice_moe.Tables.down) guarantees the banks the table points to.
void gemm_down(torch::Tensor out, const torch::Tensor& x, const torch::Tensor& offsets, const torch::Tensor& table,
               int64_t type, int64_t tile) {
  check(out, x, offsets, table, x.size(0), type, torch::kHalf);
  const int64_t k = x.size(1);
  TORCH_CHECK((k == 576 || k == 1152 || k == 2304) && out.size(1) == 5120,
              "ds41 grouped GEMM: down takes 576, 1152 or 2304 inputs to 5120");
  launch(out, x, offsets, table, nullptr, nullptr, type, k == 576 ? Weights::fragments : Weights::rows, tile);
}

}  // namespace ds41kern
