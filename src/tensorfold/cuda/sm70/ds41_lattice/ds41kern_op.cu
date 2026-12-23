// SPDX-License-Identifier: Apache-2.0
// ds41kern (agent G, patch 340): launches of the TurboMind lattice grouped-GEMM variants.
//
//   lattice_gemm(out, input, offsets, weight_ptrs, stats_ptrs, decoder, n, num_experts, group_size, a_indices,
//                variant, swizzle)
//     Same contract as torch.ops._C.gguf_grouped_prefill_gemm_sm70_out(family 0, gated False)
//     (csrc/sm70_turbomind/ops/awq_sm70_gemm.cu:3229): out[m, n] FP16, rows = routes in expert
//     order (input rows, or input[a_indices]), canonical lattice banks given as per-expert
//     (pointer, ld) tables. Instead of TurboMind's dispatcher it launches ONE fixed kernel
//     (variant) with a fixed swizzle and splits = 1 (never split-K: keeps the K order).
//   variant_name(decoder, variant) -> str  (TurboMind kernel name + smem/occupancy)
//
// TensorFold (vendoring): the friend's torch ops are split; their tensor checks, device guard and current stream
// are in ds41kern_op.cpp, which calls the raw-pointer launches below (ds41kern_launch.h) after validating the
// device index, decoder and variant range. The TORCH_LIBRARY(ds41kern) registration is replaced by the
// ds41_lattice_moe pybind module; the unbound max_swizzle / num_variants ops are not carried.
#include <algorithm>
#include <array>
#include <memory>
#include <mutex>
#include <string>

#include "ds41kern_launch.h"
#include "turbomind/kernels/gemm/kernel.h"
#include "turbomind/kernels/gemm/types.h"

namespace ds41kern {
using turbomind::gemm::Kernel;
template <int Type, int Group>
Kernel* make_variant(int v);
template <> Kernel* make_variant<16, 32>(int v);
template <> Kernel* make_variant<17, 16>(int v);
template <> Kernel* make_variant<29, 16>(int v);
template <int Type, int Group>
Kernel* make_row_variant(int v);
template <> Kernel* make_row_variant<16, 32>(int v);
template <> Kernel* make_row_variant<17, 16>(int v);
template <> Kernel* make_row_variant<29, 16>(int v);
template <int Type, int Group>
Kernel* make_down_variant(int v);
template <> Kernel* make_down_variant<16, 32>(int v);
template <> Kernel* make_down_variant<17, 16>(int v);
template <> Kernel* make_down_variant<29, 16>(int v);
}  // namespace ds41kern

namespace {

using namespace turbomind;
using namespace turbomind::gemm;
using ds41kern::Status;

constexpr int kTypes = 3;  // 16 (IQ2_XXS), 17 (IQ2_XS), 29 (IQ1_M)

// The caller validated decoder in (16, 17, 29).
int type_slot(int64_t decoder) { return decoder == 16 ? 0 : decoder == 17 ? 1 : 2; }

// Same values as awq_sm70_gemm.cu gguf_lattice_type_index / gguf_lattice_stat_type.
int lattice_type_index(int64_t decoder) { return decoder == 16 ? 0 : decoder == 17 ? 1 : 6; }
DataType stat_type(int64_t decoder) { return decoder == 29 ? kUint16 : kUint32; }

std::mutex g_mutex;
std::array<std::array<std::array<std::unique_ptr<Kernel>, ds41kern::kVariants>, kTypes>, ds41kern::kMaxDevices>
    g_kernels;

// The caller validated device, decoder and variant; nullptr: the variant is not built.
Kernel* get_kernel(int device, int64_t decoder, int64_t variant) {
  const int t = type_slot(decoder);
  std::lock_guard<std::mutex> lock(g_mutex);
  auto& slot = g_kernels[device][t][variant];
  if (!slot) {
    // KernelImpl's constructor queries / sets function attributes on the current device.
    Kernel* k = t == 0 ? ds41kern::make_variant<16, 32>(variant)
              : t == 1 ? ds41kern::make_variant<17, 16>(variant)
                       : ds41kern::make_variant<29, 16>(variant);
    if (k == nullptr) return nullptr;
    slot.reset(k);
  }
  return slot.get();
}

std::array<std::array<std::array<std::unique_ptr<Kernel>, ds41kern::kRowVariants>, kTypes>, ds41kern::kMaxDevices>
    g_row_kernels;

Kernel* get_row_kernel(int device, int64_t decoder, int64_t variant) {
  const int t = type_slot(decoder);
  std::lock_guard<std::mutex> lock(g_mutex);
  auto& slot = g_row_kernels[device][t][variant];
  if (!slot) {
    Kernel* k = t == 0 ? ds41kern::make_row_variant<16, 32>(variant)
              : t == 1 ? ds41kern::make_row_variant<17, 16>(variant)
                       : ds41kern::make_row_variant<29, 16>(variant);
    if (k == nullptr) return nullptr;
    slot.reset(k);
  }
  return slot.get();
}

std::array<std::array<std::array<std::unique_ptr<Kernel>, ds41kern::kDownVariants>, kTypes>, ds41kern::kMaxDevices>
    g_down_kernels;

Kernel* get_down_kernel(int device, int64_t decoder, int64_t variant) {
  const int t = type_slot(decoder);
  std::lock_guard<std::mutex> lock(g_mutex);
  auto& slot = g_down_kernels[device][t][variant];
  if (!slot) {
    Kernel* k = t == 0 ? ds41kern::make_down_variant<16, 32>(variant)
              : t == 1 ? ds41kern::make_down_variant<17, 16>(variant)
                       : ds41kern::make_down_variant<29, 16>(variant);
    if (k == nullptr) return nullptr;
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

Operation lattice_operation(int64_t decoder, int group_size) {
  Operation operation{};
  operation.quant_b = {static_cast<QuantType>(8 + lattice_type_index(decoder)), group_size};
  operation.epilogue = Epilogue::kNone;
  operation.quant_a = {QuantType::kNone, 0};
  operation.batch_dim = 0;
  return operation;
}

}  // namespace

namespace ds41kern {

Status lattice_gemm(int device, int64_t decoder, int64_t variant, int64_t swizzle, int m, int n, int k,
                    int num_experts, int group_size, bool float_out, const void* input, int input_stride,
                    const int* a_indices, const int* offsets, const void* weight_ptrs, const void* stats_ptrs,
                    void* out, int out_stride, cudaStream_t stream) {
  Kernel* kernel = get_kernel(device, decoder, variant);
  if (kernel == nullptr) return Status::kNotBuilt;

  auto layouts = lattice_layouts(n, k, decoder, group_size);
  for (auto& layout : layouts) {
    layout.ld = 0;
    layout.num = num_experts;
  }
  MatrixLayout a{kHalf, kRowMajor, m, k, input_stride};
  MatrixLayout d{float_out ? kFloat : kHalf, kRowMajor, m, n, out_stride};
  a.num = d.num = num_experts;
  a.offsets = d.offsets = const_cast<int*>(offsets);
  a.idxs = const_cast<int*>(a_indices);

  const Operation operation = lattice_operation(decoder, group_size);
  Workspace workspace{};  // no partials / barriers: GetMaxSplits() == 1, never split-K
  const int max_swizzle = kernel->GetMaxSwizzle({m, n, k, num_experts});
  const int result = kernel->Launch(operation, 1.f, input, a, nullptr, {}, weight_ptrs, layouts[0], stats_ptrs,
                                    layouts[1], 0.f, out, d, out, d, std::min<int>((int)swizzle, max_swizzle), 1,
                                    workspace, stream);
  return result == 0 ? Status::kOk : Status::kLaunchFailed;
}

// TensorFold: gate|up GEMM over the experts' GGUF fields (gguf_rows.cuh GateUpIterator): out[m, n] FP32, n = 2 * rows
// interleaved (2r gate row r, 2r + 1 up row r). rows: per-expert (pointer, rows / 4) table [E * 16] of the gate banks;
// second: int64 [E] up banks. The caller (ds41_lattice_moe.Workspace.rows) guarantees 8-byte aligned [rows,
// k / 256 * block] banks of `decoder`'s format in the planes' order (ds41_expert_planes.cuh) that outlive the call.
Status lattice_gemm_rows(int device, int64_t decoder, int64_t variant, int64_t swizzle, int m, int n, int k,
                         int num_experts, int group_size, const void* input, int input_stride, const int* a_indices,
                         const int* offsets, const void* rows, const int64_t* second, void* out, int out_stride,
                         cudaStream_t stream) {
  Kernel* kernel = get_row_kernel(device, decoder, variant);
  if (kernel == nullptr) return Status::kNotBuilt;

  auto layouts = lattice_layouts(n, k, decoder, group_size);
  for (auto& layout : layouts) {
    layout.ld = 0;
    layout.num = num_experts;
  }
  layouts[0].idxs = reinterpret_cast<int*>(const_cast<int64_t*>(second));  // per-expert up bases (kIndexed)
  MatrixLayout a{kHalf, kRowMajor, m, k, input_stride};
  MatrixLayout d{kFloat, kRowMajor, m, n, out_stride};
  a.num = d.num = num_experts;
  a.offsets = d.offsets = const_cast<int*>(offsets);
  a.idxs = const_cast<int*>(a_indices);

  const Operation operation = lattice_operation(decoder, group_size);
  Workspace workspace{};
  const int max_swizzle = kernel->GetMaxSwizzle({m, n, k, num_experts});
  const int result = kernel->Launch(operation, 1.f, input, a, nullptr, {}, rows, layouts[0], nullptr, layouts[1], 0.f,
                                    out, d, out, d, std::min<int>((int)swizzle, max_swizzle), 1, workspace, stream);
  return result == 0 ? Status::kOk : Status::kLaunchFailed;
}

// TensorFold: down GEMM straight from the GGUF fields: out[m, 5120] FP16 of the sorted hidden rows input [m, k].
// Variants 0-2 (k = 576, ETP4): the rank's fragments in the planes' order (gguf_rows.cuh FragmentIterator), table:
// per-expert (bank pointer, left / 32) [E * 16]. 3-5 (k = 1152 / 2304, ETP2 / ETP1): whole-block GGUF rows covering
// columns [left, left + k), left a multiple of 64 (RowsIterator), table: (rows pointer, row bytes | left / 32 << 16). The
// caller (ds41_lattice_moe.Workspace.fragments / down_rows) guarantees 8-byte aligned [5120, row bytes] banks whose total
// size is a multiple of 8 bytes and that cover the window, outliving the call.
Status lattice_gemm_down(int device, int64_t decoder, int64_t variant, int64_t swizzle, int m, int k,
                         int num_experts, int group_size, const void* input, const int* offsets, const void* table,
                         void* out, cudaStream_t stream) {
  Kernel* kernel = get_down_kernel(device, decoder, variant);
  if (kernel == nullptr) return Status::kNotBuilt;
  const int n = 5120;
  auto layouts = lattice_layouts(n, k, decoder, group_size);
  for (auto& layout : layouts) {
    layout.ld = 0;
    layout.num = num_experts;
  }
  MatrixLayout a{kHalf, kRowMajor, m, k, k};
  MatrixLayout d{kHalf, kRowMajor, m, n, n};
  a.num = d.num = num_experts;
  a.offsets = d.offsets = const_cast<int*>(offsets);
  const Operation operation = lattice_operation(decoder, group_size);
  Workspace workspace{};
  const int max_swizzle = kernel->GetMaxSwizzle({m, n, k, num_experts});
  const int result = kernel->Launch(operation, 1.f, input, a, nullptr, {}, table, layouts[0], nullptr, layouts[1], 0.f,
                                    out, d, out, d, std::min<int>((int)swizzle, max_swizzle), 1, workspace, stream);
  return result == 0 ? Status::kOk : Status::kLaunchFailed;
}

Status down_variant_name(int device, int64_t decoder, int64_t variant, std::string* name) {
  Kernel* kernel = get_down_kernel(device, decoder, variant);
  if (kernel == nullptr) return Status::kNotBuilt;
  *name = std::to_string(kernel->smem_size()) + " smem, ctas/sm " + std::to_string(kernel->info().max_active_ctas) +
          " regs " + std::to_string(kernel->info().attr.numRegs) + " | " + kernel->name();
  return Status::kOk;
}

Status row_variant_name(int device, int64_t decoder, int64_t variant, std::string* name) {
  Kernel* kernel = get_row_kernel(device, decoder, variant);
  if (kernel == nullptr) return Status::kNotBuilt;
  *name = std::to_string(kernel->smem_size()) + " smem, ctas/sm " + std::to_string(kernel->info().max_active_ctas) +
          " regs " + std::to_string(kernel->info().attr.numRegs) + " | " + kernel->name();
  return Status::kOk;
}

Status variant_name(int device, int64_t decoder, int64_t variant, std::string* name) {
  Kernel* kernel = get_kernel(device, decoder, variant);
  if (kernel == nullptr) return Status::kNotBuilt;
  const auto t = kernel->cta_tile_size();
  const auto w = kernel->warp_tile_size();
  *name = "cta " + std::to_string(t.x) + "x" + std::to_string(t.y) + "x" + std::to_string(t.z) +
          " warp " + std::to_string(w.x) + "x" + std::to_string(w.y) + "x" + std::to_string(w.z) +
          " smem " + std::to_string(kernel->smem_size()) + " ctas/sm " +
          std::to_string(kernel->info().max_active_ctas) + " regs " +
          std::to_string(kernel->info().attr.numRegs) + " | " + kernel->name();
  return Status::kOk;
}

}  // namespace ds41kern
