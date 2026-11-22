// SPDX-License-Identifier: Apache-2.0
// ds41kern (agent G, patch 340): torch ops around the TurboMind lattice grouped-GEMM variants.
//
// The exact lattice operation takes expert-ordered routes, with optional input row indices, and canonical
// banks as per-expert (pointer, ld) tables. A fixed template, swizzle and one K split preserve the dot order.
// Gate/up variants write weighted FP16 hidden [m, n / 2] directly from FP32 accumulators. Down writes FP16 [m, n].
//   torch.ops.ds41kern.variant_name(decoder, variant) -> str  (TurboMind kernel name + smem/occupancy)
//   torch.ops.ds41kern.max_swizzle(decoder, variant, m, n, k, num_experts) -> int
//   torch.ops.ds41kern.num_variants() -> int
#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>

#include "turbomind/kernels/gemm/kernel.h"
#include "turbomind/kernels/gemm/types.h"

namespace ds41kern {
using turbomind::gemm::Kernel;
constexpr int kVariants = 5;
template <int Type, int Group>
Kernel* make_variant(int v);
template <> Kernel* make_variant<16, 32>(int v);
template <> Kernel* make_variant<17, 16>(int v);
template <> Kernel* make_variant<29, 16>(int v);
}  // namespace ds41kern

namespace {

using namespace turbomind;
using namespace turbomind::gemm;

constexpr int kMaxDevices = 16;
constexpr int kTypes = 3;  // 16 (IQ2_XXS), 17 (IQ2_XS), 29 (IQ1_M)

int type_slot(int64_t decoder) {
  switch (decoder) {
    case 16: return 0;
    case 17: return 1;
    case 29: return 2;
  }
  TORCH_CHECK(false, "ds41kern: decoder ", decoder, " unsupported (16, 17, 29)");
}

int group_of(int64_t decoder) { return decoder == 16 ? 32 : 16; }

// Same values as awq_sm70_gemm.cu gguf_lattice_type_index / gguf_lattice_stat_type.
int lattice_type_index(int64_t decoder) { return decoder == 16 ? 0 : decoder == 17 ? 1 : 6; }
DataType stat_type(int64_t decoder) { return decoder == 29 ? kUint16 : kUint32; }

std::mutex g_mutex;
std::array<std::array<std::array<std::unique_ptr<Kernel>, ds41kern::kVariants>, kTypes>, kMaxDevices>
    g_kernels;

Kernel* get_kernel(int device, int64_t decoder, int64_t variant) {
  TORCH_CHECK(device >= 0 && device < kMaxDevices, "ds41kern: device index");
  TORCH_CHECK(variant >= 0 && variant < ds41kern::kVariants, "ds41kern: variant ", variant,
              " out of range [0, ", ds41kern::kVariants, ")");
  const int t = type_slot(decoder);
  std::lock_guard<std::mutex> lock(g_mutex);
  auto& slot = g_kernels[device][t][variant];
  if (!slot) {
    // KernelImpl's constructor queries / sets function attributes on the current device.
    Kernel* k = t == 0 ? ds41kern::make_variant<16, 32>(variant)
              : t == 1 ? ds41kern::make_variant<17, 16>(variant)
                       : ds41kern::make_variant<29, 16>(variant);
    TORCH_CHECK(k != nullptr, "ds41kern: variant ", variant, " not built");
    slot.reset(k);
  }
  return slot.get();
}

// gguf_lattice_layouts (awq_sm70_gemm.cu:3022) with GetGgufLatticeConverters' order/pack
// (convert_v3.cu:104): weights Cvt<uint16_t, uint2_t> kRowMajor, pack HMMA_884|OPERAND_B|1;
// stats kColMajor, pack HMMA_884|OPERAND_V|1.
std::array<MatrixLayout, 2> lattice_layouts(int n, int k, int64_t decoder, int group) {
  MatrixLayout w{kUint2, kRowMajor, n, k, k};
  std::swap(w.rows, w.cols);
  w.order = ~w.order;
  w.pack = (Pack)(HMMA_884 | OPERAND_B | 1);
  MatrixLayout s{stat_type(decoder), kColMajor, n, k / group, n};
  std::swap(s.rows, s.cols);
  s.order = ~s.order;
  s.pack = (Pack)(HMMA_884 | OPERAND_V | 1);
  return {w, s};
}

void lattice_gemm(torch::Tensor out, torch::Tensor input, torch::Tensor offsets,
                  torch::Tensor weight_ptrs, torch::Tensor stats_ptrs, int64_t decoder, int64_t n,
                  int64_t num_experts, int64_t group_size, std::optional<torch::Tensor> a_indices,
                  int64_t variant, int64_t swizzle, std::optional<torch::Tensor> route_order,
                  std::optional<torch::Tensor> weights, double limit) {
  TORCH_CHECK(input.is_cuda() && out.device() == input.device() &&
                  offsets.device() == input.device() && weight_ptrs.device() == input.device() &&
                  stats_ptrs.device() == input.device(),
              "ds41kern: tensors must share a CUDA device");
  // Variants 0/1 use the FP32 epilogue's rearrangement, then publish only the exact FP16 hidden.
  const bool gate_up = variant == 0 || variant == 1;
  TORCH_CHECK(input.scalar_type() == torch::kFloat16 &&
                  out.scalar_type() == torch::kFloat16 &&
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
  TORCH_CHECK(gate_up == route_order.has_value() && gate_up == weights.has_value(),
              "ds41kern: route order and weights are required only for the gate/up epilogue");
  TORCH_CHECK(!gate_up || (indexed && route_order->device() == input.device() && weights->device() == input.device() &&
                  route_order->scalar_type() == torch::kLong && weights->scalar_type() == torch::kFloat &&
                  route_order->is_contiguous() && weights->is_contiguous() && route_order->numel() == m &&
                  weights->numel() == m && out.is_contiguous() &&
                  reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0),
              "ds41kern: gate/up requires contiguous FP16 hidden and matching route indices and probabilities");
  TORCH_CHECK(num_experts > 0 && num_experts <= INT_MAX && m <= INT_MAX && n > 0 && n <= INT_MAX &&
                  k > 0 && k <= INT_MAX && n % 32 == 0 && k % group_size == 0 &&
                  out.size(0) == m && out.size(1) == (gate_up ? n / 2 : n) && offsets.numel() == num_experts + 1 &&
                  weight_ptrs.numel() == num_experts * 16 && stats_ptrs.numel() == num_experts * 16,
              "ds41kern: descriptor shape mismatch");
  TORCH_CHECK(swizzle >= 0 && swizzle <= 7, "ds41kern: swizzle");
  if (m == 0) return;
  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  const auto stream = at::cuda::getCurrentCUDAStream();
  Kernel* kernel = get_kernel(input.get_device(), decoder, variant);

  auto layouts = lattice_layouts((int)n, (int)k, decoder, (int)group_size);
  for (auto& layout : layouts) {
    layout.ld = 0;
    layout.num = (int)num_experts;
  }
  MatrixLayout a{kHalf, kRowMajor, (int)m, (int)k, (int)input.stride(0)};
  // The fused path needs the full logical accumulator width for scheduling only. Its separate descriptor
  // carries the physical FP16 hidden destination. Neither the ordinary store nor beta reads C/D there.
  MatrixLayout d{gate_up ? kFloat : kHalf, kRowMajor, (int)m, (int)n, gate_up ? (int)n : (int)out.stride(0)};
  a.num = d.num = (int)num_experts;
  a.offsets = d.offsets = offsets.data_ptr<int>();
  a.idxs = indexed ? a_indices->data_ptr<int>() : nullptr;

  Operation operation{};
  operation.quant_b = {static_cast<QuantType>(8 + lattice_type_index(decoder)), (int)group_size};
  Ds41ExactSwiGLUParam exact_swiglu{};
  if (gate_up) {
    exact_swiglu = {reinterpret_cast<half_t*>(out.data_ptr<at::Half>()), route_order->data_ptr<int64_t>(),
                    weights->data_ptr<float>(), offsets.data_ptr<int>(), (int)out.stride(0), float(limit)};
    operation.epilogue = Epilogue::kDs41ExactSwiGLU;
    operation.reserved = &exact_swiglu;
  } else {
    operation.epilogue = Epilogue::kNone;
  }
  operation.quant_a = {QuantType::kNone, 0};
  operation.batch_dim = 0;

  Workspace workspace{};  // no partials / barriers: GetMaxSplits() == 1, never split-K
  const int max_swizzle = kernel->GetMaxSwizzle({(int)m, (int)n, (int)k, (int)num_experts});
  void* destination = gate_up ? nullptr : out.data_ptr();
  const int result = kernel->Launch(operation, 1.f, input.data_ptr(), a, nullptr, {},
                                    weight_ptrs.data_ptr(), layouts[0], stats_ptrs.data_ptr(),
                                    layouts[1], 0.f, destination, d, destination, d,
                                    std::min<int>((int)swizzle, max_swizzle), 1, workspace, stream);
  TORCH_CHECK(result == 0, "ds41kern: TurboMind launch failed");
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::string variant_name(int64_t decoder, int64_t variant) {
  const int device = c10::cuda::current_device();
  Kernel* kernel = get_kernel(device, decoder, variant);
  const auto t = kernel->cta_tile_size();
  const auto w = kernel->warp_tile_size();
  return "cta " + std::to_string(t.x) + "x" + std::to_string(t.y) + "x" + std::to_string(t.z) +
         " warp " + std::to_string(w.x) + "x" + std::to_string(w.y) + "x" + std::to_string(w.z) +
         " smem " + std::to_string(kernel->smem_size()) + " ctas/sm " +
         std::to_string(kernel->info().max_active_ctas) + " regs " +
         std::to_string(kernel->info().attr.numRegs) + " | " + kernel->name();
}

int64_t max_swizzle(int64_t decoder, int64_t variant, int64_t m, int64_t n, int64_t k,
                    int64_t num_experts) {
  const int device = c10::cuda::current_device();
  return get_kernel(device, decoder, variant)
      ->GetMaxSwizzle({(int)m, (int)n, (int)k, (int)num_experts});
}

int64_t num_variants() { return ds41kern::kVariants; }

}  // namespace

// TensorFold (vendoring): the TORCH_LIBRARY(ds41kern) registration is replaced by these entry points for the
// ds41_lattice_moe pybind module; the functions above are unchanged.
namespace ds41kern {
void lattice_gemm_op(torch::Tensor out, torch::Tensor input, torch::Tensor offsets, torch::Tensor weight_ptrs,
                     torch::Tensor stats_ptrs, int64_t decoder, int64_t n, int64_t num_experts, int64_t group_size,
                     std::optional<torch::Tensor> a_indices, int64_t variant, int64_t swizzle,
                     std::optional<torch::Tensor> route_order, std::optional<torch::Tensor> weights, double limit) {
  lattice_gemm(out, input, offsets, weight_ptrs, stats_ptrs, decoder, n, num_experts, group_size, a_indices, variant,
               swizzle, route_order, weights, limit);
}
std::string variant_name_op(int64_t decoder, int64_t variant) { return variant_name(decoder, variant); }
}  // namespace ds41kern
