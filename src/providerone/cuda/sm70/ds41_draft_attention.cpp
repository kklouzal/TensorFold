// SPDX-License-Identifier: Apache-2.0
// Tensor checks and stream for ds41_draft_attention.cu.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include "ds41_draft_attention_launch.h"

namespace {
using namespace ds41_draft_attention;

template <typename T>
T* data(const torch::Tensor& t, const torch::Device& device, at::ScalarType type, at::IntArrayRef shape,
        const char* name) {
  TORCH_CHECK(t.device() == device && t.scalar_type() == type && t.is_contiguous() && t.sizes() == shape &&
                  reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
              "draft attention: ", name, " must be contiguous 16-byte aligned ", type, " ", shape, " on one CUDA device");
  return static_cast<T*>(t.data_ptr());
}

const int64_t* index(const torch::Tensor& t, const torch::Device& device, int64_t size, const char* name) {
  // index operands may be views of larger buffers: 8-byte alignment is enough
  TORCH_CHECK(t.device() == device && t.scalar_type() == at::kLong && t.is_contiguous() && t.dim() == 1 &&
                  t.numel() == size, "draft attention: ", name, " must be contiguous INT64 [", size, "]");
  return static_cast<const int64_t*>(t.data_ptr());
}

// The three stages' kv projections of context rows, finished and stored in ``ring`` [slots, 3, rows, 512].
void store(const std::vector<torch::Tensor>& kv, const std::vector<torch::Tensor>& kv_norm,
           const torch::Tensor& frequencies, const torch::Tensor& ring, const torch::Tensor& slots,
           const torch::Tensor& positions, int64_t scratch_slot, const torch::Tensor& scratch_rows, double eps) {
  TORCH_CHECK(ring.is_cuda() && ring.dim() == 4 && ring.size(1) == kStages && ring.size(3) == kDim &&
                  (ring.size(2) & (ring.size(2) - 1)) == 0 && kv.size() == kStages && kv_norm.size() == kStages,
              "draft attention: the ring is [slots, 3, a power of two of rows, 512]");
  const auto device = ring.device();
  const c10::cuda::CUDAGuard guard(device);
  const int64_t rows = slots.numel();
  TORCH_CHECK(rows >= 1 && rows <= 65535, "draft attention: 1..65535 context rows");
  Store a{};
  for (int s = 0; s < kStages; ++s) {
    a.kv[s] = data<const __half>(kv[s], device, at::kHalf, {rows, kDim}, "context kv");
    a.kv_norm[s] = data<const float>(kv_norm[s], device, at::kFloat, {kDim}, "kv_norm");
  }
  a.frequencies = data<const float>(frequencies, device, at::kFloat, {32}, "frequencies");
  a.ring = data<__half>(ring, device, at::kHalf, ring.sizes(), "ring");
  a.slot_count = ring.size(0);
  a.ring_rows = static_cast<int>(ring.size(2));
  a.slots = index(slots, device, rows, "slots");
  a.positions = index(positions, device, rows, "positions");
  a.scratch_slot = scratch_slot;
  a.scratch_rows = index(scratch_rows, device, rows, "scratch rows");
  a.eps = static_cast<float>(eps);
  C10_CUDA_CHECK(launch_store(a, static_cast<int>(rows), at::cuda::getCurrentCUDAStream(device.index())));
}

// ring: one stage's view [slots, rows, 512] of the window ring.
void attend(const torch::Tensor& queries, const torch::Tensor& kv, const torch::Tensor& kv_norm,
            const torch::Tensor& sink, const torch::Tensor& frequencies, const torch::Tensor& ring,
            const torch::Tensor& slots, const torch::Tensor& anchors, const torch::Tensor& window_start, double scale,
            double eps, const torch::Tensor& out) {
  TORCH_CHECK(queries.is_cuda(), "draft attention: CUDA operands");
  const auto device = queries.device();
  const c10::cuda::CUDAGuard guard(device);
  const int64_t requests = slots.numel();
  TORCH_CHECK(requests >= 1 && requests <= kMaxRequests, "draft attention: 1..", kMaxRequests, " requests");
  TORCH_CHECK(ring.device() == device && ring.scalar_type() == at::kHalf && ring.dim() == 3 && ring.size(2) == kDim &&
                  ring.stride(2) == 1 && ring.stride(1) == kDim && ring.size(1) >= kWindow &&
                  (ring.size(1) & (ring.size(1) - 1)) == 0 && reinterpret_cast<uintptr_t>(ring.data_ptr()) % 16 == 0 &&
                  ring.stride(0) % 8 == 0,
              "draft attention: the window ring is FP16 [slots, a power of two of rows, 512] with contiguous rows");
  const int64_t rows = requests * kBlock;
  Args a{};
  a.queries = data<const __half>(queries, device, at::kHalf, {rows, kHeads * kDim}, "queries");
  a.kv = data<const __half>(kv, device, at::kHalf, {rows, kDim}, "kv");
  a.kv_norm = data<const float>(kv_norm, device, at::kFloat, {kDim}, "kv_norm");
  a.sink = data<const float>(sink, device, at::kFloat, {kHeads}, "sink");
  a.frequencies = data<const float>(frequencies, device, at::kFloat, {32}, "frequencies");
  a.ring = reinterpret_cast<const __half*>(ring.data_ptr());
  a.slot_stride = ring.stride(0);
  a.ring_rows = static_cast<int>(ring.size(1));
  a.slots = index(slots, device, requests, "slots");
  a.anchors = index(anchors, device, requests, "anchors");
  a.window_start = index(window_start, device, ring.size(0), "window_start");
  a.scale = static_cast<float>(scale);
  a.eps = static_cast<float>(eps);
  a.out = data<__half>(out, device, at::kHalf, {rows, kHeads * kDim}, "out");
  C10_CUDA_CHECK(launch_attend(a, static_cast<int>(requests), at::cuda::getCurrentCUDAStream(device.index())));
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("attend", &attend);
  m.def("store", &store);
}
