// SPDX-License-Identifier: Apache-2.0
// pybind entry points of the DeepSeek-V4.1 TurboMind lattice prefill MoE extension (see ds41_lattice_moe.py) and the
// tensor side of its glue kernels (ds41_lattice_moe.cu): argument checks, device guard and current stream.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include "ds41_lattice/ds41kern_launch.h"
#include "ds41_lattice_moe_launch.h"

namespace ds41kern {
void gemm_gate_up(torch::Tensor, const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
                  const torch::Tensor&, const torch::Tensor&, int64_t);
void gemm_down(torch::Tensor, const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, int64_t);
}  // namespace ds41kern
namespace {

namespace launch = providerone::ds41_lattice_moe;

void same_device(const torch::Tensor& a, const torch::Tensor& b) {
  TORCH_CHECK(a.is_cuda() && a.device() == b.device(), "ds41 lattice MoE: tensors must share one CUDA device");
}

}  // namespace

void ds41_lattice_group(const torch::Tensor& ids, const torch::Tensor& probabilities, torch::Tensor offsets, torch::Tensor rows,
                        torch::Tensor weights, torch::Tensor inverse) {
  for (const torch::Tensor* t : std::initializer_list<const torch::Tensor*>{&probabilities, &offsets, &rows, &weights, &inverse}) {
    same_device(ids, *t);
    TORCH_CHECK(t->is_contiguous(), "ds41 lattice MoE grouping: contiguous tensors");
  }
  const int64_t routes = ids.numel(), experts = offsets.numel() - 1;
  TORCH_CHECK(ids.dim() == 2 && ids.size(1) == launch::kTop && ids.size(0) >= 1 && ids.size(0) <= launch::kMaxTokens &&
                  ids.scalar_type() == torch::kInt && ids.is_contiguous() && probabilities.sizes() == ids.sizes() &&
                  probabilities.scalar_type() == torch::kFloat && experts >= 1 && experts < 1 << 16 &&
                  offsets.scalar_type() == torch::kInt && rows.scalar_type() == torch::kInt &&
                  inverse.scalar_type() == torch::kInt && weights.scalar_type() == torch::kFloat && rows.numel() == routes &&
                  weights.numel() == routes && inverse.numel() == routes,
              "ds41 lattice MoE grouping: int32 ids and FP32 probabilities [1..16384, 6], int32 offsets [E + 1], and for every "
              "route an int32 row, an FP32 weight and an int32 place");
  const c10::cuda::CUDAGuard guard(ids.device());
  C10_CUDA_CHECK(launch::group(ids.data_ptr<int32_t>(), probabilities.data_ptr<float>(), int(ids.size(0)), int(experts),
                               offsets.data_ptr<int32_t>(), rows.data_ptr<int32_t>(), weights.data_ptr<float>(),
                               inverse.data_ptr<int32_t>(), at::cuda::getCurrentCUDAStream()));
}

// The GEMMs' tiles for a call of `routes` routes (ds41_lattice_moe_launch.h): int32 [1 + N, 2], N at least their number.
torch::Tensor ds41_lattice_tiles(const torch::Tensor& offsets, int64_t routes) {
  const int64_t experts = offsets.numel() - 1;
  TORCH_CHECK(offsets.is_cuda() && offsets.scalar_type() == torch::kInt && offsets.is_contiguous() && experts >= 1 &&
                  experts <= launch::kMaxExperts && routes >= 1 && routes <= int64_t(launch::kMaxTokens) * launch::kTop,
              "ds41 lattice MoE tiles: int32 CUDA offsets [E + 1] of at most ", launch::kMaxExperts, " experts, and the routes of "
              "at most ", launch::kMaxTokens, " tokens");
  const c10::cuda::CUDAGuard guard(offsets.device());
  const int64_t most = routes / ds41kern::kHeights[std::size(ds41kern::kHeights) - 1] + experts;
  torch::Tensor tiles = torch::empty({1 + most, 2}, offsets.options());
  C10_CUDA_CHECK(launch::tiles(offsets.data_ptr<int32_t>(), int(experts), tiles.data_ptr<int32_t>(),
                               at::cuda::getCurrentCUDAStream()));
  return tiles;
}

// out[t] = fp16((routed[t] + out[t]) * scale) (ds41_lattice_moe_launch.h).
void ds41_lattice_combine(const torch::Tensor& down, const torch::Tensor& inverse, const torch::Tensor& valid,
                          torch::Tensor out, double scale, bool exact) {
  for (const torch::Tensor* t : std::initializer_list<const torch::Tensor*>{&inverse, &valid, &out}) {
    same_device(down, *t);
    TORCH_CHECK(t->is_contiguous(), "ds41 lattice MoE sum: contiguous tensors");
  }
  for (const torch::Tensor* t : std::initializer_list<const torch::Tensor*>{&down, &out})
    TORCH_CHECK(t->dim() == 2 && t->scalar_type() == torch::kHalf && reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0,
                "ds41 lattice MoE sum: 16-byte aligned FP16 rows");
  const int64_t tokens = out.size(0), hidden = out.size(1);
  TORCH_CHECK(down.is_contiguous() && inverse.scalar_type() == torch::kInt && valid.scalar_type() == torch::kInt &&
                  tokens >= 1 && tokens <= launch::kMaxTokens && hidden % 8 == 0 && hidden <= 1 << 16 &&
                  inverse.numel() == tokens * launch::kTop && reinterpret_cast<uintptr_t>(inverse.data_ptr()) % 8 == 0 &&
                  down.size(0) == tokens * launch::kTop && down.size(1) == hidden && valid.numel() == 1 && !out.is_alias_of(down),
              "ds41 lattice MoE sum: FP16 [T * 6, H] onto other rows [T, H], int32 places [T * 6] and their number");
  const c10::cuda::CUDAGuard guard(down.device());
  C10_CUDA_CHECK(launch::combine(reinterpret_cast<const half*>(down.data_ptr<at::Half>()), inverse.data_ptr<int32_t>(),
                                 valid.data_ptr<int32_t>(), reinterpret_cast<half*>(out.data_ptr<at::Half>()), int(tokens),
                                 int(hidden), float(scale), exact, at::cuda::getCurrentCUDAStream()));
}

// Sets the int32 error word if input columns [left, left + columns) of the uint8 banks [E, rows, bytes] hold a weight that
// is not finite in FP16. The banks are gate or up (left 0, 5120 columns), an ETP4 rank's down fragments (rows of 5120, left in
// 0 / 64 / 128 / 192, 576 columns) or else whole-block GGUF rows holding those columns.
void ds41_lattice_check(const torch::Tensor& banks, int64_t type, int64_t left, int64_t columns, torch::Tensor error) {
  using launch::Bank;
  same_device(banks, error);
  TORCH_CHECK((type == 16 || type == 17 || type == 29) && banks.dim() == 3 && banks.scalar_type() == torch::kByte &&
                  banks.is_contiguous() && banks.size(1) <= 1 << 20 && banks.size(2) <= 1 << 16 &&
                  error.scalar_type() == torch::kInt && error.numel() == 1 && left >= 0 && columns > 0,
              "ds41 expert bank check: contiguous uint8 [E, rows, bytes] of GGUF type 16, 17 or 29 and an int32 error word");
  const int64_t rows = banks.size(1), bytes = banks.size(2), block = type == 16 ? 66 : type == 17 ? 74 : 56;
  const int64_t fragment = type == 16 ? 150 : type == 17 ? 168 : 132;
  const Bank from = bytes == fragment ? Bank::fragments : rows == 5120 ? Bank::rows : Bank::gate_up;
  const bool holds = from == Bank::fragments ? rows == 5120 && left < 256 && left % 64 == 0 && columns == 576
                     : from == Bank::rows    ? bytes % block == 0 && left % 32 == 0 && columns % 32 == 0 &&
                                                left + columns <= bytes / block * 256
                                          : rows % 4 == 0 && bytes == 20 * block && left == 0 && columns == 5120;
  TORCH_CHECK(holds, "ds41 expert bank check: [", rows, ", ", bytes, "] rows of type ", type, " do not hold columns [", left,
              ", ", left + columns, ")");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(banks.data_ptr()) % 8 == 0 && rows * bytes % 8 == 0,
              "ds41 expert bank check: banks must be 8-byte aligned");
  if (!banks.numel()) return;
  const c10::cuda::CUDAGuard guard(banks.device());
  C10_CUDA_CHECK(launch::check(int(type), from, banks.data_ptr<uint8_t>(), banks.size(0), int(rows), int(bytes), int(left / 32),
                               int(columns / 32), error.data_ptr<int32_t>(), at::cuda::getCurrentCUDAStream()));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gemm_gate_up", &ds41kern::gemm_gate_up);
  m.def("gemm_down", &ds41kern::gemm_down);
  m.def("check", &ds41_lattice_check);
  m.def("group", &ds41_lattice_group);
  m.def("tiles", &ds41_lattice_tiles);
  m.def("combine", &ds41_lattice_combine);
}
