// SPDX-License-Identifier: Apache-2.0
// ds41kern (agent G, patch 340): the tensor side of the lattice grouped-GEMM ops (see ds41kern_op.cu): argument
// checks, device guard and current stream, then the raw-pointer launches of ds41kern_launch.h.
#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <climits>
#include <optional>
#include <string>

#include "ds41kern_launch.h"

namespace {

using ds41kern::Status;

int group_of(int64_t decoder) { return decoder == 16 ? 32 : 16; }

// get_kernel's argument checks (the device index, the variant range of its kind, the decoder), in its order.
void check_kernel(int device, int64_t decoder, int64_t variant, const char* kind, int64_t variants) {
  TORCH_CHECK(device >= 0 && device < ds41kern::kMaxDevices, "ds41kern: device index");
  TORCH_CHECK(variant >= 0 && variant < variants, "ds41kern: ", kind, " ", variant, " out of range [0, ", variants,
              ")");
  TORCH_CHECK(decoder == 16 || decoder == 17 || decoder == 29, "ds41kern: decoder ", decoder,
              " unsupported (16, 17, 29)");
}

void check_status(Status status, const char* kind, int64_t variant, const char* launch_failed) {
  TORCH_CHECK(status != Status::kNotBuilt, "ds41kern: ", kind, " ", variant, " not built");
  TORCH_CHECK(status != Status::kLaunchFailed, launch_failed);
}

void checked_gemm(torch::Tensor out, torch::Tensor input, torch::Tensor offsets,
                  torch::Tensor weight_ptrs, torch::Tensor stats_ptrs, int64_t decoder, int64_t n,
                  int64_t num_experts, int64_t group_size, std::optional<torch::Tensor> a_indices,
                  int64_t variant, int64_t swizzle) {
  TORCH_CHECK(input.is_cuda() && out.device() == input.device() &&
                  offsets.device() == input.device() && weight_ptrs.device() == input.device() &&
                  stats_ptrs.device() == input.device(),
              "ds41kern: tensors must share a CUDA device");
  // TensorFold: variants 0/1 (exact decode gate|up, FP32 C) write FP32; 2..4 (down) FP16.
  const bool float_out = variant == 0 || variant == 1;
  TORCH_CHECK(input.scalar_type() == torch::kFloat16 &&
                  out.scalar_type() == (float_out ? torch::kFloat32 : torch::kFloat16) &&
                  offsets.scalar_type() == torch::kInt32 &&
                  weight_ptrs.scalar_type() == torch::kUInt8 &&
                  stats_ptrs.scalar_type() == torch::kUInt8 && input.dim() == 2 &&
                  out.dim() == 2 && input.stride(1) == 1 && out.stride(1) == 1 &&
                  offsets.is_contiguous() && weight_ptrs.is_contiguous() &&
                  stats_ptrs.is_contiguous(),
              "ds41kern: FP16 rows and prepared pointer tables required");
  TORCH_CHECK(group_size == group_of(decoder), "ds41kern: group ", group_size,
              " wrong for decoder ", decoder);
  const bool indexed = a_indices.has_value();
  TORCH_CHECK(!indexed || (a_indices->is_cuda() && a_indices->scalar_type() == torch::kInt32 &&
                           a_indices->is_contiguous() && a_indices->device() == input.device()),
              "ds41kern: a_indices must be contiguous int32 CUDA");
  const int64_t m = indexed ? a_indices->numel() : input.size(0);
  const int64_t k = input.size(1);
  TORCH_CHECK(num_experts > 0 && num_experts <= INT_MAX && m <= INT_MAX && n > 0 && n <= INT_MAX &&
                  k > 0 && k <= INT_MAX && n % 32 == 0 && k % group_size == 0 &&
                  out.size(0) == m && out.size(1) == n && offsets.numel() == num_experts + 1 &&
                  weight_ptrs.numel() == num_experts * 16 && stats_ptrs.numel() == num_experts * 16,
              "ds41kern: descriptor shape mismatch");
  TORCH_CHECK(swizzle >= 0 && swizzle <= 7, "ds41kern: swizzle");
  if (m == 0) return;
  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int device = input.get_device();
  check_kernel(device, decoder, variant, "variant", ds41kern::kVariants);
  const Status status = ds41kern::lattice_gemm(
      device, decoder, variant, swizzle, (int)m, (int)n, (int)k, (int)num_experts, (int)group_size, float_out,
      input.data_ptr(), (int)input.stride(0), indexed ? a_indices->data_ptr<int>() : nullptr,
      offsets.data_ptr<int>(), weight_ptrs.data_ptr(), stats_ptrs.data_ptr(), out.data_ptr(), (int)out.stride(0),
      stream);
  check_status(status, "variant", variant, "ds41kern: TurboMind launch failed");
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void checked_gemm_rows(torch::Tensor out, torch::Tensor input, torch::Tensor offsets, torch::Tensor rows,
                       torch::Tensor second, int64_t decoder, int64_t n, int64_t num_experts, int64_t group_size,
                       torch::Tensor a_indices, int64_t variant, int64_t swizzle) {
  for (const torch::Tensor* t : {&out, &offsets, &rows, &second, &a_indices})
    TORCH_CHECK(t->is_cuda() && t->device() == input.device(), "ds41kern rows: tensors must share a CUDA device");
  TORCH_CHECK(input.scalar_type() == torch::kFloat16 && out.scalar_type() == torch::kFloat32 &&
                  offsets.scalar_type() == torch::kInt32 && rows.scalar_type() == torch::kUInt8 &&
                  second.scalar_type() == torch::kInt64 && a_indices.scalar_type() == torch::kInt32 &&
                  input.dim() == 2 && out.dim() == 2 && input.stride(1) == 1 && out.is_contiguous() &&
                  offsets.is_contiguous() && rows.is_contiguous() && second.is_contiguous() &&
                  a_indices.is_contiguous(),
              "ds41kern rows: FP16 input, FP32 out, int32 offsets/indices, uint8 row table, int64 second bases");
  TORCH_CHECK(group_size == group_of(decoder), "ds41kern rows: group ", group_size, " wrong for decoder ", decoder);
  const int64_t m = a_indices.numel(), k = input.size(1);
  TORCH_CHECK(num_experts > 0 && num_experts <= INT_MAX && m <= INT_MAX && n > 0 && n % 128 == 0 && n <= INT_MAX &&
                  k > 0 && k % 256 == 0 && k <= INT_MAX && out.size(0) == m && out.size(1) == n &&
                  offsets.numel() == num_experts + 1 && rows.numel() == num_experts * 16 &&
                  second.numel() == num_experts,
              "ds41kern rows: descriptor shape mismatch (whole 128-column tiles and 256-value blocks)");
  TORCH_CHECK(swizzle >= 0 && swizzle <= 7, "ds41kern rows: swizzle");
  if (m == 0) return;
  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int device = input.get_device();
  check_kernel(device, decoder, variant, "row variant", ds41kern::kRowVariants);
  const Status status = ds41kern::lattice_gemm_rows(
      device, decoder, variant, swizzle, (int)m, (int)n, (int)k, (int)num_experts, (int)group_size, input.data_ptr(),
      (int)input.stride(0), a_indices.data_ptr<int>(), offsets.data_ptr<int>(), rows.data_ptr(),
      second.data_ptr<int64_t>(), out.data_ptr(), (int)out.stride(0), stream);
  check_status(status, "row variant", variant, "ds41kern rows: TurboMind launch failed");
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void checked_gemm_down(torch::Tensor out, torch::Tensor input, torch::Tensor offsets, torch::Tensor table,
                       int64_t decoder, int64_t num_experts, int64_t group_size, int64_t variant, int64_t swizzle) {
  for (const torch::Tensor* t : {&out, &offsets, &table})
    TORCH_CHECK(t->is_cuda() && t->device() == input.device(), "ds41kern down: tensors must share a device");
  TORCH_CHECK(input.scalar_type() == torch::kFloat16 && out.scalar_type() == torch::kFloat16 &&
                  offsets.scalar_type() == torch::kInt32 && table.scalar_type() == torch::kUInt8 &&
                  input.dim() == 2 && out.dim() == 2 && input.is_contiguous() && out.is_contiguous() &&
                  offsets.is_contiguous() && table.is_contiguous(),
              "ds41kern down: FP16 rows, int32 offsets, uint8 table");
  TORCH_CHECK(group_size == group_of(decoder), "ds41kern down: group ", group_size, " wrong for ", decoder);
  const int64_t m = input.size(0), k = input.size(1);
  const bool fragments = variant < 5 || variant >= 10;
  TORCH_CHECK(num_experts > 0 && num_experts <= INT_MAX && m <= INT_MAX &&
                  (fragments ? k == 576 : k == 1152 || k == 2304) && out.size(0) == m && out.size(1) == 5120 &&
                  offsets.numel() == num_experts + 1 && table.numel() == num_experts * 16,
              "ds41kern down: (fragments) [m, 576] or (rows) [m, 1152 / 2304] -> [m, 5120] with per-expert tables");
  TORCH_CHECK(swizzle >= 0 && swizzle <= 7, "ds41kern down: swizzle");
  if (m == 0) return;
  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int device = input.get_device();
  check_kernel(device, decoder, variant, "down variant", ds41kern::kDownVariants);
  const Status status = ds41kern::lattice_gemm_down(device, decoder, variant, swizzle, (int)m, (int)k,
                                                    (int)num_experts, (int)group_size, input.data_ptr(),
                                                    offsets.data_ptr<int>(), table.data_ptr(), out.data_ptr(), stream);
  check_status(status, "down variant", variant, "ds41kern down: TurboMind launch failed");
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

using NameOf = Status (*)(int, int64_t, int64_t, std::string*);

std::string name_of(NameOf describe, int64_t decoder, int64_t variant, const char* kind, int64_t variants) {
  const int device = c10::cuda::current_device();
  check_kernel(device, decoder, variant, kind, variants);
  std::string name;
  check_status(describe(device, decoder, variant, &name), kind, variant, "");
  return name;
}

}  // namespace

// TensorFold (vendoring): the TORCH_LIBRARY(ds41kern) registration is replaced by these entry points for the
// ds41_lattice_moe pybind module.
namespace ds41kern {
void lattice_gemm_op(torch::Tensor out, torch::Tensor input, torch::Tensor offsets, torch::Tensor weight_ptrs,
                     torch::Tensor stats_ptrs, int64_t decoder, int64_t n, int64_t num_experts, int64_t group_size,
                     std::optional<torch::Tensor> a_indices, int64_t variant, int64_t swizzle) {
  checked_gemm(out, input, offsets, weight_ptrs, stats_ptrs, decoder, n, num_experts, group_size, a_indices, variant,
               swizzle);
}
std::string variant_name_op(int64_t decoder, int64_t variant) {
  return name_of(&ds41kern::variant_name, decoder, variant, "variant", kVariants);
}
void lattice_gemm_rows_op(torch::Tensor out, torch::Tensor input, torch::Tensor offsets, torch::Tensor rows,
                          torch::Tensor second, int64_t decoder, int64_t n, int64_t num_experts, int64_t group_size,
                          torch::Tensor a_indices, int64_t variant, int64_t swizzle) {
  checked_gemm_rows(out, input, offsets, rows, second, decoder, n, num_experts, group_size, a_indices, variant,
                    swizzle);
}
std::string row_variant_name_op(int64_t decoder, int64_t variant) {
  return name_of(&ds41kern::row_variant_name, decoder, variant, "row variant", kRowVariants);
}
void lattice_gemm_down_op(torch::Tensor out, torch::Tensor input, torch::Tensor offsets, torch::Tensor table,
                          int64_t decoder, int64_t num_experts, int64_t group_size, int64_t variant, int64_t swizzle) {
  checked_gemm_down(out, input, offsets, table, decoder, num_experts, group_size, variant, swizzle);
}
std::string down_variant_name_op(int64_t decoder, int64_t variant) {
  return name_of(&ds41kern::down_variant_name, decoder, variant, "down variant", kDownVariants);
}
}  // namespace ds41kern
