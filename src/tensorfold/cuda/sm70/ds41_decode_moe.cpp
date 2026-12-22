// SPDX-License-Identifier: Apache-2.0
// Tensor bindings of the DeepSeek-V4.1 SM70 decode MoE: argument checks, device guards and streams around the
// torch-free launchers of ds41_decode_moe.cu (ds41_decode_moe_launch.h), plus the CPU fragment packer.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>
#include <initializer_list>
#include <limits>
#include <vector>

#include "ds41_decode_moe_launch.h"
#include "ds41_down_fragment_pack.h"

namespace {
using namespace tensorfold::ds41_decode_moe;

void require(bool ok, const char* what) { TORCH_CHECK(ok, "ds41_decode_moe: ", what); }
bool aligned(const torch::Tensor& t, int bytes) {
  return reinterpret_cast<uintptr_t>(t.data_ptr()) % bytes == 0;
}
bool is_type(int64_t type) { return type == 16 || type == 17 || type == 29; }

struct Workspace {
  uint8_t* base;
  int width;
};

Workspace workspace_of(const torch::Tensor& ws, const torch::Tensor& like) {
  const int width = ws.numel() == workspace_bytes(kEtp4Intermediate) ? kEtp4Intermediate
                  : ws.numel() == workspace_bytes(kEtp2Intermediate) ? kEtp2Intermediate : kEtp1Intermediate;
  require(ws.is_cuda() && ws.scalar_type() == torch::kUInt8 && ws.is_contiguous() && ws.dim() == 1 &&
              ws.numel() == workspace_bytes(width) && aligned(ws, 256) && ws.device() == like.device(),
          "workspace must be an aligned uint8 tensor sized for its intermediate width on the operands' device");
  return Workspace{ws.data_ptr<uint8_t>(), width};
}

int rows_of(const torch::Tensor& probabilities) {
  require(probabilities.is_cuda() && probabilities.scalar_type() == torch::kFloat32 &&
              probabilities.is_contiguous() && probabilities.dim() == 2 && probabilities.size(1) == kTopK &&
              probabilities.size(0) >= 1 && probabilities.size(0) <= 64,
          "probabilities must be float32 [1 <= M <= 64, 6]");
  return int(probabilities.size(0));
}

void check_gate_banks(const torch::Tensor& gate, const torch::Tensor& up, int64_t type, int width,
                      const torch::Tensor& like) {
  require(is_type(type), "gate/up type must be IQ2_XXS(16)/IQ2_XS(17)/IQ1_M(29)");
  require(gate.device() == like.device() && gate.scalar_type() == torch::kUInt8 && gate.is_contiguous() &&
              gate.dim() == 3 && gate.size(0) >= 1 && gate.size(0) <= kMaxExperts && gate.size(1) == width &&
              gate.size(2) == 20 * block_bytes_of(type) && gate.sizes() == up.sizes() &&
              up.device() == like.device() && up.scalar_type() == torch::kUInt8 && up.is_contiguous() &&
              aligned(gate, 8) && aligned(up, 8),
          "gate/up must be aligned original uint8 [E <= 1024, intermediate, 20 * block] matching workspace");
}

template <DownStorage Storage, int Type>
constexpr int fragment_row_width() {
  using Fragment = tensorfold::ds41_down_fragments::Layout<Type>;
  static_assert(Storage != DownStorage::raw, "fragment width requires fragment storage");
  if constexpr (Storage == DownStorage::compact)
    return Fragment::compact_row_bytes;
  else
    return Fragment::padded_row_bytes;
}

template <DownStorage Storage = DownStorage::raw>
void check_down_bank(const torch::Tensor& down, int64_t type, int64_t left, int width, const torch::Tensor& like) {
  require(is_type(type), "down type must be IQ2_XXS(16)/IQ2_XS(17)/IQ1_M(29)");
  if constexpr (Storage != DownStorage::raw)
    require(width == kEtp4Intermediate, "down fragments require ETP4");
  const bool valid_left = width == kEtp4Intermediate ? left >= 0 && left % 64 == 0 && left < 256
                        : width == kEtp2Intermediate ? left == 0 || left == 128 : left == 0;
  require(valid_left, "down left offset must be 0 for ETP1, 0/128 for ETP2, or 0/64/128/192 for ETP4");

  int64_t row_width;
  if constexpr (Storage == DownStorage::raw) {
    row_width = ((left + width + 255) / 256) * block_bytes_of(type);
  } else {
    row_width = type == 16 ? fragment_row_width<Storage, 16>()
               : type == 17 ? fragment_row_width<Storage, 17>() : fragment_row_width<Storage, 29>();
  }
  require(down.device() == like.device() && down.scalar_type() == torch::kUInt8 && down.is_contiguous() &&
              down.dim() == 3 && down.size(0) >= 1 && down.size(0) <= kMaxExperts && down.size(1) == 5120 &&
              down.size(2) == row_width && aligned(down, Storage == DownStorage::padded ? 16 : 8),
          Storage == DownStorage::raw
              ? "down must be aligned original uint8 [E, 5120, blocks * block_bytes] matching workspace and left"
              : "down fragment row width or alignment disagrees with the selected storage");
}

int check_prep(const torch::Tensor& x, const torch::Tensor& ids, const torch::Tensor& probabilities,
               int experts, int chunk) {
  const int m = rows_of(probabilities);
  require(x.is_cuda() && x.scalar_type() == torch::kFloat16 && x.is_contiguous() && x.dim() == 2 &&
              x.size(0) == m && x.size(1) == 5120 && aligned(x, 2),
          "x must be FP16 [M, 5120]");
  require(ids.device() == x.device() && ids.scalar_type() == torch::kInt32 && ids.is_contiguous() &&
              ids.sizes() == probabilities.sizes() && probabilities.device() == x.device(),
          "ids must be int32 [M, 6] like probabilities");
  require(experts >= 1 && experts <= kMaxExperts && chunk >= 1 && chunk <= 16, "experts/chunk");
  return m;
}

void prep(const Workspace& w, const torch::Tensor& x, const torch::Tensor& ids, const torch::Tensor& probabilities,
          int m, int experts, int chunk, cudaStream_t stream) {
  launch_prep(w.base, w.width, x.data_ptr(), ids.data_ptr<int32_t>(), probabilities.data_ptr<float>(), m, experts,
              chunk, stream);
}

struct OperandSpan { uintptr_t begin, end; };

// The fused binding can receive contiguous dtype views, even of the workspace or another operand.
// Compare complete address spans rather than only data_ptr equality or storage identity.
OperandSpan fused_operand_span(const torch::Tensor& value) {
  require(value.layout() == at::kStrided && value.is_contiguous() && !value.is_neg() && !value.is_conj() &&
              value.storage_offset() >= 0 && value.numel() > 0,
          "shared combine requires plain nonempty contiguous operands");
  const auto element = value.element_size();
  const uint64_t stored = value.storage().nbytes() / element;
  const uint64_t offset = value.storage_offset(), elements = value.numel();
  require(offset <= stored && elements <= stored - offset, "shared combine operand backing storage is too small");
  const auto begin = reinterpret_cast<uintptr_t>(value.data_ptr());
  require(elements <= (std::numeric_limits<uintptr_t>::max() - begin) / element,
          "shared combine operand address extent overflows");
  return {begin, begin + uintptr_t(elements) * element};
}

bool disjoint(OperandSpan a, OperandSpan b) {
  return a.end <= b.begin || b.end <= a.begin;
}

void check_fused_ownership(const torch::Tensor& ws, const torch::Tensor& out,
                           std::initializer_list<const torch::Tensor*> inputs) {
  const auto scratch = fused_operand_span(ws), written = fused_operand_span(out);
  require(disjoint(scratch, written), "shared combine needs disjoint workspace and output");
  for (const auto* input : inputs) {
    const auto borrowed = fused_operand_span(*input);
    require(disjoint(scratch, borrowed) && disjoint(written, borrowed),
            "shared combine needs disjoint workspace, output and live inputs");
  }
}

void gate_up(const Workspace& w, const torch::Tensor& probabilities, const torch::Tensor& gate,
             const torch::Tensor& up, int type, int variant, cudaStream_t stream) {
  const int routes = rows_of(probabilities) * kTopK;
  launch_gate_up(w.base, w.width, probabilities.data_ptr<float>(), routes, gate.data_ptr<uint8_t>(),
                 up.data_ptr<uint8_t>(), int(gate.size(2)), type, variant, stream);
}

void down(const Workspace& w, DownStorage storage, const torch::Tensor& probabilities, const torch::Tensor& down,
          int type, int left, int variant, cudaStream_t stream) {
  const int routes = rows_of(probabilities) * kTopK;
  launch_down(w.base, w.width, storage, routes, down.data_ptr<uint8_t>(), int(down.size(2)), type, left, variant,
              stream);
}

void combine(const Workspace& w, const torch::Tensor& out, const torch::Tensor& probabilities, cudaStream_t stream) {
  const int m = rows_of(probabilities);
  require(out.device() == probabilities.device() && out.scalar_type() == torch::kFloat16 &&
              out.is_contiguous() && out.dim() == 2 && out.size(0) == m && out.size(1) == 5120,
          "out must be FP16 [M, 5120]");
  launch_combine(w.base, w.width, out.data_ptr(), probabilities.data_ptr<float>(), m, stream);
}

void check_variants(int64_t gate_up_variant_, int64_t down_variant_, int width) {
  require(gate_up_variant_ >= 0 && gate_up_variant_ < kGateUpVariants, "gate/up variant");
  require(down_variant_ >= 0 && down_variant_ < kDownVariants, "down variant");
  if (width != kEtp4Intermediate)
    require(gate_up_variant_ == kWideGateUp && down_variant_ == kWideDown,
            "ETP1 and ETP2 require gate/up and down variant 4");
}

// Without `out`, down's rows stay in the workspace (launch header partial_offset) for the caller to sum.
template <DownStorage Storage, bool WithShared = false>
void experts_impl(const torch::Tensor& ws, const torch::Tensor* out, const torch::Tensor& x,
                  const torch::Tensor& ids, const torch::Tensor& probabilities, const torch::Tensor& gate,
                  const torch::Tensor& up, const torch::Tensor& down_bank, int64_t gate_type, int64_t down_type,
                  int64_t left, int64_t gate_up_variant_, int64_t down_variant_,
                  const torch::Tensor* shared = nullptr, const torch::Tensor* round_routed = nullptr) {
  const Workspace w = workspace_of(ws, x);
  check_gate_banks(gate, up, gate_type, w.width, x);
  check_down_bank<Storage>(down_bank, down_type, left, w.width, x);
  require(gate.size(0) == down_bank.size(0), "gate/up and down expert counts must match");
  check_variants(gate_up_variant_, down_variant_, w.width);
  if constexpr (Storage != DownStorage::raw)
    require(supports_fragment_variant(int(down_type), int(down_variant_)),
            "down fragment requires a scheduled ordinary variant");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int experts = gate.size(0), chunk = chunk_of(int(gate_up_variant_), int(down_variant_));
  const int m = check_prep(x, ids, probabilities, experts, chunk);
  if constexpr (WithShared) {
    static_assert(Storage == DownStorage::compact);
    require(w.width == 576 && out->device() == x.device() && shared->device() == x.device() &&
                round_routed->device() == x.device() && out->scalar_type() == torch::kFloat32 &&
                shared->scalar_type() == torch::kFloat16 && round_routed->scalar_type() == torch::kInt64 &&
                out->is_contiguous() && shared->is_contiguous() && round_routed->is_contiguous() &&
                out->dim() == 2 && out->size(0) == m && out->size(1) == 5120 &&
                shared->sizes() == out->sizes() &&
                round_routed->dim() == 1 && round_routed->size(0) == 1,
            "shared combine requires compact W576, FP32 out and FP16 shared [M, 5120], and int64 round flag [1]");
    check_fused_ownership(ws, *out, {&x, &ids, &probabilities, &gate, &up, &down_bank, shared, round_routed});
  }
  prep(w, x, ids, probabilities, m, experts, chunk, stream);
  gate_up(w, probabilities, gate, up, int(gate_type), int(gate_up_variant_), stream);
  down(w, Storage, probabilities, down_bank, int(down_type), int(left), int(down_variant_), stream);
  if constexpr (WithShared) {
    launch_combine_shared(w.base, w.width, out->data_ptr<float>(), probabilities.data_ptr<float>(), shared->data_ptr(),
                          round_routed->data_ptr<int64_t>(), m, stream);
  } else if (out != nullptr) {
    combine(w, *out, probabilities, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

int64_t ds41_decode_moe_workspace_bytes(int64_t intermediate) {
  require(intermediate == kEtp4Intermediate || intermediate == kEtp2Intermediate || intermediate == kEtp1Intermediate,
          "intermediate width must be 576 (ETP4), 1152 (ETP2), or 2304 (ETP1)");
  return workspace_bytes(int(intermediate));
}

void ds41_decode_moe_init(torch::Tensor ws) {
  const Workspace w = workspace_of(ws, ws);
  const c10::cuda::CUDAGuard guard(ws.device());
  launch_init(w.base, w.width, at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void ds41_decode_moe_experts(torch::Tensor ws, torch::Tensor out, const torch::Tensor& x,
                             const torch::Tensor& ids, const torch::Tensor& probabilities,
                             const torch::Tensor& gate, const torch::Tensor& up, const torch::Tensor& down,
                             int64_t gate_type, int64_t down_type, int64_t left, int64_t gate_up_variant_,
                             int64_t down_variant_) {
  experts_impl<DownStorage::raw>(ws, &out, x, ids, probabilities, gate, up, down,
                                gate_type, down_type, left, gate_up_variant_, down_variant_);
}

void ds41_decode_moe_experts_fragments(torch::Tensor ws, torch::Tensor out, const torch::Tensor& x,
                                       const torch::Tensor& ids, const torch::Tensor& probabilities,
                                       const torch::Tensor& gate, const torch::Tensor& up, const torch::Tensor& down,
                                       int64_t gate_type, int64_t down_type, int64_t left, int64_t gate_up_variant_,
                                       int64_t down_variant_, bool padded) {
  if (padded) {
    experts_impl<DownStorage::padded>(ws, &out, x, ids, probabilities, gate, up, down,
                                     gate_type, down_type, left, gate_up_variant_, down_variant_);
  } else {
    experts_impl<DownStorage::compact>(ws, &out, x, ids, probabilities, gate, up, down,
                                      gate_type, down_type, left, gate_up_variant_, down_variant_);
  }
}

// experts_fragments (compact) without the last sum: the caller reads the routes' rows from the workspace.
void ds41_decode_moe_experts_partials(torch::Tensor ws, const torch::Tensor& x, const torch::Tensor& ids,
                                      const torch::Tensor& probabilities, const torch::Tensor& gate,
                                      const torch::Tensor& up, const torch::Tensor& down, int64_t gate_type,
                                      int64_t down_type, int64_t left, int64_t gate_up_variant_,
                                      int64_t down_variant_) {
  experts_impl<DownStorage::compact>(ws, nullptr, x, ids, probabilities, gate, up, down, gate_type, down_type, left,
                                     gate_up_variant_, down_variant_);
}

// The private workspace wrapper allocates a fresh FP32 out, disjoint from all live inputs and stage scratch.
void ds41_decode_moe_experts_fragments_shared(torch::Tensor ws, torch::Tensor out, const torch::Tensor& x,
                                              const torch::Tensor& ids, const torch::Tensor& probabilities,
                                              const torch::Tensor& gate, const torch::Tensor& up,
                                              const torch::Tensor& down, int64_t gate_type, int64_t down_type,
                                              int64_t left, int64_t gate_up_variant_, int64_t down_variant_,
                                              const torch::Tensor& shared, const torch::Tensor& round_routed) {
  experts_impl<DownStorage::compact, true>(ws, &out, x, ids, probabilities, gate, up, down,
                                         gate_type, down_type, left, gate_up_variant_, down_variant_,
                                         &shared, &round_routed);
}

// Stage ops for the schedule sweep (tests/cuda/bench_ds41_decode_moe.py): same launches, one at a time.
// Caller contract (unchecked: the plan lives on the device): gate_up / down variants' chunks must be >= the
// chunk passed to prep (experts() uses the smaller of the pair's).
void ds41_decode_moe_prep(torch::Tensor ws, const torch::Tensor& x, const torch::Tensor& ids,
                          const torch::Tensor& probabilities, int64_t experts, int64_t chunk) {
  const Workspace w = workspace_of(ws, x);
  const c10::cuda::CUDAGuard guard(x.device());
  const int m = check_prep(x, ids, probabilities, int(experts), int(chunk));
  prep(w, x, ids, probabilities, m, int(experts), int(chunk), at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void ds41_decode_moe_gate_up(torch::Tensor ws, const torch::Tensor& probabilities, const torch::Tensor& gate,
                             const torch::Tensor& up, int64_t type, int64_t variant) {
  const Workspace w = workspace_of(ws, gate);
  check_gate_banks(gate, up, type, w.width, probabilities);
  check_variants(variant, kWideDown, w.width);
  const c10::cuda::CUDAGuard guard(gate.device());
  gate_up(w, probabilities, gate, up, int(type), int(variant), at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void ds41_decode_moe_down(torch::Tensor ws, const torch::Tensor& probabilities, const torch::Tensor& down_bank,
                          int64_t type, int64_t left, int64_t variant) {
  const Workspace w = workspace_of(ws, down_bank);
  check_down_bank(down_bank, type, left, w.width, probabilities);
  check_variants(kWideGateUp, variant, w.width);
  const c10::cuda::CUDAGuard guard(down_bank.device());
  down(w, DownStorage::raw, probabilities, down_bank, int(type), int(left), int(variant),
       at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void ds41_decode_moe_combine(torch::Tensor ws, torch::Tensor out, const torch::Tensor& probabilities) {
  const Workspace w = workspace_of(ws, out);
  const c10::cuda::CUDAGuard guard(out.device());
  combine(w, out, probabilities, at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {
using tensorfold::ds41_down_fragments::Layout;
using tensorfold::ds41_down_fragments::groups_per_fragment;
using tensorfold::ds41_down_fragments::pack_rows;
using tensorfold::ds41_down_fragments::source_blocks;

int compact_down_row_bytes(int64_t kind) {
  switch (kind) {
    case 16: return Layout<16>::compact_row_bytes;
    case 17: return Layout<17>::compact_row_bytes;
    case 29: return Layout<29>::compact_row_bytes;
    default: TORCH_CHECK(false, "compact ETP4 packing requires an IQ2_XXS, IQ2_XS or IQ1_M carrier");
  }
}

template <int Type>
void pack_checked(const torch::Tensor& source, const torch::Tensor& destination, int start_group) {
  constexpr int input_stride = source_blocks * Layout<Type>::original_block_bytes;
  constexpr int output_stride = Layout<Type>::compact_row_bytes;
  const int64_t rows = source.numel() / input_stride;
  TORCH_CHECK(source.numel() % input_stride == 0 && destination.numel() == rows * output_stride,
              "compact ETP4 packing needs complete source rows and matching compact rows");
  if (rows == 0)
    return;

  const auto* input = source.data_ptr<uint8_t>();
  auto* output = destination.data_ptr<uint8_t>();
  const auto a = reinterpret_cast<uintptr_t>(input), b = reinterpret_cast<uintptr_t>(output);
  TORCH_CHECK(a < b ? b - a >= static_cast<uintptr_t>(source.numel())
                    : a - b >= static_cast<uintptr_t>(destination.numel()),
              "compact ETP4 packing needs disjoint source and destination spans");
  pack_rows<Type>(input, output, static_cast<std::size_t>(rows), start_group);
}

void pack_down_fragments(const torch::Tensor& source, const torch::Tensor& destination, int64_t kind,
                         int64_t start_group) {
  TORCH_CHECK(source.device().is_cpu() && destination.device().is_cpu() &&
                  source.scalar_type() == torch::kUInt8 && destination.scalar_type() == torch::kUInt8 &&
                  source.dim() == 1 && destination.dim() == 1 && source.is_contiguous() && destination.is_contiguous(),
              "compact ETP4 packing needs flat contiguous CPU uint8 buffers");
  TORCH_CHECK(start_group >= 0 && start_group <= 3 * groups_per_fragment && start_group % groups_per_fragment == 0,
              "compact ETP4 packing needs a legal rank cut");
  switch (kind) {
    case 16: return pack_checked<16>(source, destination, int(start_group));
    case 17: return pack_checked<17>(source, destination, int(start_group));
    case 29: return pack_checked<29>(source, destination, int(start_group));
    default: TORCH_CHECK(false, "compact ETP4 packing requires an IQ2_XXS, IQ2_XS or IQ1_M carrier");
  }
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("workspace_bytes", &ds41_decode_moe_workspace_bytes, pybind11::arg("intermediate") = 576);
  m.def("init", &ds41_decode_moe_init);
  m.def("variants", &tensorfold::ds41_decode_moe::variants);
  m.def("experts", &ds41_decode_moe_experts);
  m.def("experts_fragments", &ds41_decode_moe_experts_fragments);
  m.def("experts_partials", &ds41_decode_moe_experts_partials);
  m.def("partial_offset", [](int64_t intermediate) {
    ds41_decode_moe_workspace_bytes(intermediate);  // refuses other widths
    return tensorfold::ds41_decode_moe::partial_offset(int(intermediate));
  });
  m.def("tables", [](int64_t intermediate) {
    ds41_decode_moe_workspace_bytes(intermediate);
    return tensorfold::ds41_decode_moe::tables(int(intermediate));
  });
  m.def("experts_fragments_shared", &ds41_decode_moe_experts_fragments_shared);
  m.def("compact_down_row_bytes", &compact_down_row_bytes);
  m.def("pack_down_fragments", &pack_down_fragments, pybind11::call_guard<pybind11::gil_scoped_release>());
  m.def("prep", &ds41_decode_moe_prep);
  m.def("gate_up", &ds41_decode_moe_gate_up);
  m.def("down", &ds41_decode_moe_down);
  m.def("combine", &ds41_decode_moe_combine);
}
