// SPDX-License-Identifier: Apache-2.0
// Tensor checks and stream for ds41_draft_context.cu.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include "ds41_draft_context_launch.h"
#include "ds41_meeting.h"

namespace {
using namespace ds41_draft_context;
using at::Tensor;

template <typename T>
T* data(const Tensor& t, const torch::Device& device, at::ScalarType type, at::IntArrayRef shape, const char* name) {
  TORCH_CHECK(t.device() == device && t.scalar_type() == type && t.is_contiguous() && t.sizes() == shape,
              "context rows: ", name, " must be contiguous ", type, " ", shape, " on one CUDA device");
  return static_cast<T*>(t.data_ptr());
}

bool aligned(const void* p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; }

using Planes = std::tuple<Tensor, Tensor>;   // codes, scale

ds41_dense::Segment segment(const Planes& planes, const torch::Device& device, int64_t n, int64_t k, const char* name) {
  const int64_t lanes = n / 32 * (k / 128) * 32;
  const auto bytes = [&](const Tensor& t, int64_t size) {
    TORCH_CHECK(t.device() == device && t.is_contiguous() && t.nbytes() == static_cast<size_t>(size) && aligned(t.data_ptr()),
                "context rows: an E8 plane of ", name);
    return t.data_ptr();
  };
  ds41_dense::Segment to{};
  to.codes = bytes(std::get<0>(planes), lanes * 4 * 32);
  to.scale = bytes(std::get<1>(planes), lanes * 8);
  to.n = static_cast<int>(n);
  to.fmt = ds41_dense::kE8;
  return to;
}

// parts: the ranks' columns [world, rows, 5120 / world] of the rows' projected taps; kv: the stages' E8 planes [512, 5120].
void context(const Tensor& parts, const Tensor& norm, const std::vector<Planes>& kv, const std::vector<Tensor>& kv_norm,
             const Tensor& frequencies, const Tensor& ring, const Tensor& slots, const Tensor& positions, int64_t scratch_slot,
             const Tensor& scratch_rows, double eps, const Tensor& work, Tensor meeting) {
  TORCH_CHECK(parts.is_cuda() && parts.dim() == 3 && kv.size() == kStages && kv_norm.size() == kStages,
              "context rows: CUDA operands and ", kStages, " stages");
  const auto device = parts.device();
  const c10::cuda::CUDAGuard guard(device);
  const int64_t world = parts.size(0), rows = parts.size(1);
  TORCH_CHECK(rows >= 1 && rows <= kContextRows && kHidden % world == 0 && kHidden / world % 4 == 0,
              "context rows: 1..", kContextRows, " rows of equal column blocks");
  int mt = static_cast<int>((rows + 7) / 8);
  if (mt == 5 || mt == 7) ++mt;
  Context a{};
  a.parts = data<const __half>(parts, device, at::kHalf, {world, rows, kHidden / world}, "gathered columns");
  a.norm = data<const float>(norm, device, at::kFloat, {kHidden}, "the RMS weight");
  TORCH_CHECK(aligned(a.parts) && aligned(a.norm), "context rows: the operands' alignment");
  ds41_dense::Segment planes[kStages];
  for (int s = 0; s < kStages; ++s) {
    a.kv_norm[s] = data<const float>(kv_norm[s], device, at::kFloat, {kDim}, "the kv RMS weight");
    planes[s] = segment(kv[s], device, kDim, kHidden, "wkv");
  }
  a.frequencies = data<const float>(frequencies, device, at::kFloat, {32}, "frequencies");
  TORCH_CHECK(ring.dim() == 4 && ring.size(1) == kStages && ring.size(3) == kDim && (ring.size(2) & (ring.size(2) - 1)) == 0,
              "context rows: the ring is [slots, ", kStages, ", a power of two of rows, ", kDim, "]");
  a.ring = data<__half>(ring, device, at::kHalf, ring.sizes(), "ring");
  a.slot_count = ring.size(0);
  a.ring_rows = ring.size(2);
  a.slots = data<const int64_t>(slots, device, at::kLong, {rows}, "slots");
  a.positions = data<const int64_t>(positions, device, at::kLong, {rows}, "positions");
  a.scratch_slot = scratch_slot;
  a.scratch_rows = data<const int64_t>(scratch_rows, device, at::kLong, {rows}, "scratch rows");
  a.eps = static_cast<float>(eps);
  TORCH_CHECK(work.device() == device && work.scalar_type() == at::kFloat && work.is_contiguous() &&
                  work.numel() >= context_floats(mt) && aligned(work.data_ptr()), "context rows: workspace too small or unaligned");
  a.work = work.data_ptr<float>();
  a.meeting = ds41_meeting::counter(meeting, device);
  a.rows = static_cast<int>(rows);
  a.world = static_cast<int>(world);
  ds41_meeting::require_together(device.index(), kBlocks, kThreads, kRegisters, context_shared_bytes(mt) + 64);
  ds41_dense::Rows outcome = ds41_dense::Rows::kUnsupported;
  const cudaError_t error = launch(a, planes, mt, at::cuda::getCurrentCUDAStream(device.index()), outcome);
  TORCH_CHECK(outcome != ds41_dense::Rows::kUnsupported, "context rows: no instance of ", mt, " row tiles");
  C10_CUDA_CHECK(error);
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("context_floats", &context_floats);
  m.def("context", &context);
}
