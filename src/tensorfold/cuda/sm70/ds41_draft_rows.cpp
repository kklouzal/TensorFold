// SPDX-License-Identifier: Apache-2.0
// Tensor checks and stream for ds41_draft_rows.cu.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include "ds41_draft_rows_launch.h"
#include "ds41_meeting.h"

namespace {
using namespace ds41_draft_rows;
using at::Tensor;

template <typename T>
T* data(const Tensor& t, const torch::Device& device, at::ScalarType type, at::IntArrayRef shape, const char* name) {
  TORCH_CHECK(t.device() == device && t.scalar_type() == type && t.is_contiguous() && t.sizes() == shape,
              "draft rows: ", name, " must be contiguous ", type, " ", shape, " on one CUDA device");
  return static_cast<T*>(t.data_ptr());
}

bool aligned(const void* p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; }

using Planes = std::tuple<Tensor, Tensor>;   // codes, scale

ds41_dense::Segment segment(const Planes& planes, const torch::Device& device, int64_t n, int64_t k, const char* name) {
  const int64_t lanes = n / 32 * (k / 128) * 32;
  const auto bytes = [&](const Tensor& t, int64_t size) {
    TORCH_CHECK(t.device() == device && t.is_contiguous() && t.nbytes() == static_cast<size_t>(size) && aligned(t.data_ptr()),
                "draft rows: an E8 plane of ", name);
    return t.data_ptr();
  };
  ds41_dense::Segment to{};
  to.codes = bytes(std::get<0>(planes), lanes * 4 * 32);
  to.scale = bytes(std::get<1>(planes), lanes * 8);
  to.n = static_cast<int>(n);
  to.fmt = ds41_dense::kE8;
  return to;
}

// planes: qa, kv, qb, oa, ob; ring: one stage's view [slots, rows, 512] of the window ring.
void attention(const Tensor& x, const std::vector<Planes>& planes, const Tensor& low_weight, double low_scale,
               const Tensor& kv_weight, const Tensor& sink, const Tensor& frequencies, const Tensor& ring, const Tensor& slots,
               const Tensor& anchors, const Tensor& window_start, double scale, double eps, const Tensor& work,
               Tensor meeting, const Tensor& out) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && planes.size() == 5, "draft rows: CUDA operands and five projections");
  const auto device = x.device();
  const c10::cuda::CUDAGuard guard(device);
  const int64_t requests = slots.numel(), tokens = requests * kBlock;
  TORCH_CHECK(requests >= 1 && requests <= kMaxRequests, "draft rows: 1..", kMaxRequests, " requests");
  int mt = static_cast<int>((tokens + 7) / 8);
  if (mt == 5 || mt == 7 || mt == 9) ++mt;
  Args a{};
  TORCH_CHECK(x.scalar_type() == at::kHalf && x.size(0) == tokens && x.size(1) == kHidden && x.stride(1) == 1 &&
                  x.stride(0) % 8 == 0 && aligned(x.data_ptr()),
              "draft rows: the input must be 16-byte aligned FP16 [", tokens, ", ", kHidden, "] rows");
  a.rows = static_cast<const __half*>(x.data_ptr());
  a.stride = x.stride(0);
  a.low_weight = data<const float>(low_weight, device, at::kFloat, {kLow}, "the query's RMS weight");
  a.kv_weight = data<const float>(kv_weight, device, at::kFloat, {kDim}, "the kv RMS weight");
  a.sink = data<const float>(sink, device, at::kFloat, {kHeads}, "sink");
  a.frequencies = data<const float>(frequencies, device, at::kFloat, {32}, "frequencies");
  TORCH_CHECK(ring.device() == device && ring.scalar_type() == at::kHalf && ring.dim() == 3 && ring.size(2) == kDim &&
                  ring.stride(2) == 1 && ring.stride(1) == kDim && ring.size(1) >= kWindow &&
                  (ring.size(1) & (ring.size(1) - 1)) == 0 && aligned(ring.data_ptr()) && ring.stride(0) % 8 == 0,
              "draft rows: the window ring is FP16 [slots, a power of two of rows, ", kDim, "] with contiguous rows");
  a.ring = static_cast<const __half*>(ring.data_ptr());
  a.slot_stride = ring.stride(0);
  a.ring_rows = ring.size(1);
  a.slots = data<const int64_t>(slots, device, at::kLong, {requests}, "slots");
  a.anchors = data<const int64_t>(anchors, device, at::kLong, {requests}, "anchors");
  a.window_start = data<const int64_t>(window_start, device, at::kLong, {ring.size(0)}, "window_start");
  a.low_scale = static_cast<float>(low_scale);
  a.scale = static_cast<float>(scale);
  a.eps = static_cast<float>(eps);
  TORCH_CHECK(work.device() == device && work.scalar_type() == at::kFloat && work.is_contiguous() &&
                  work.numel() >= work_floats(mt) && aligned(work.data_ptr()), "draft rows: workspace too small or unaligned");
  a.work = work.data_ptr<float>();
  a.meeting = ds41_meeting::counter(meeting, device);
  a.out = data<float>(out, device, at::kFloat, {tokens, kHidden}, "out");
  a.requests = static_cast<int>(requests);
  ds41_meeting::require_together(device.index(), kBlocks, kThreads, kRegisters, shared_bytes(mt));
  ds41_dense::Rows outcome = ds41_dense::Rows::kUnsupported;
  const cudaError_t error = launch(a, segment(planes[0], device, kLow, kHidden, "wq_a"), segment(planes[1], device, kDim, kHidden, "wkv"),
                                   segment(planes[2], device, kOut, kLow, "wq_b"), segment(planes[3], device, kLatent, kOut, "wo_a"),
                                   segment(planes[4], device, kHidden, kLatent, "wo_b"), mt,
                                   at::cuda::getCurrentCUDAStream(device.index()), outcome);
  TORCH_CHECK(outcome != ds41_dense::Rows::kUnsupported, "draft rows: no instance of ", mt, " row tiles");
  C10_CUDA_CHECK(error);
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
  m.def("work_floats", &work_floats);
  m.def("attention", &attention);
  m.def("context_floats", &context_floats);
  m.def("context", &context);
}
