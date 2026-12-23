// SPDX-License-Identifier: Apache-2.0
// Binding of the DeepSeek-V4.1 single-launch router (ds41_route.cu): tensor contracts, device guard, stream.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <optional>
#include <tuple>
#include "ds41_meeting.h"
#include "ds41_route_launch.h"

namespace {

using namespace ds41_route;

void* storage(const at::Tensor& t, at::ScalarType type, at::IntArrayRef shape, c10::Device device, const char* name) {
  TORCH_CHECK(t.device() == device && t.scalar_type() == type && t.is_contiguous() && t.sizes() == shape &&
                  reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
              "router: ", name, " must be contiguous, 16-byte aligned ", type, " ", shape, " on x's device");
  return t.data_ptr();
}

using Planes = std::tuple<at::Tensor, at::Tensor, at::Tensor>;  // Q5_K codes, high, scale (ds41_dense.Planes)
// The shared expert's gate, up and down, its rows (an output), products and hidden values (scratch), two counters.
using Shared = std::tuple<Planes, Planes, Planes, at::Tensor, at::Tensor, at::Tensor, at::Tensor>;

ds41_dense::Segment segment(const Planes& planes, c10::Device device, int64_t n, int64_t k, const char* name) {
  const auto& [codes, high, scale] = planes;
  const int64_t vectors = n / 32 * ((k + 127) / 128) * 32;  // 16-byte ones of a plane that has one a lane and K-group
  ds41_dense::Segment to{};
  to.codes = storage(codes, at::kByte, {vectors * 4 * 16}, device, name);
  to.high = storage(high, at::kByte, {vectors * 16}, device, name);
  to.scale = storage(scale, at::kByte, {vectors * 16}, device, name);
  to.n = static_cast<int>(n);
  to.fmt = ds41_dense::kQ5K;
  return to;
}

void route(const at::Tensor& x, const at::Tensor& gate, const at::Tensor& bias, at::Tensor parts, at::Tensor local,
           at::Tensor weights, at::Tensor meeting, double scale, int64_t first, int64_t count,
           const std::optional<at::Tensor>& expert_to_local, const std::optional<at::Tensor>& counts,
           const std::optional<at::Tensor>& sample, const std::optional<at::Tensor>& slots,
           const std::optional<at::Tensor>& requests, int64_t scratch_slot, int64_t shift, const std::optional<Shared>& shared) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && local.dim() == 2, "router: x must be CUDA FP16 [M, 5120]");
  const auto device = x.device();
  const int64_t m = x.size(0), picks = local.size(1);
  TORCH_CHECK(m >= 1 && m <= kMaxTokens && picks >= 1 && picks <= kMaxPicks, "router: 1..", kMaxTokens,
              " tokens and 1..", kMaxPicks, " picks, not ", m, " and ", picks);
  TORCH_CHECK(first >= 0 && count >= 1 && first + count <= kExperts, "router: local experts outside [0, 384)");
  Args a{};
  a.x = static_cast<const __half*>(storage(x, at::kHalf, {m, kHidden}, device, "x"));
  a.gate = static_cast<const uint16_t*>(storage(gate, at::kBFloat16, {kExperts, kHidden}, device, "gate"));
  a.bias = static_cast<const float*>(storage(bias, at::kFloat, {kExperts}, device, "bias"));
  a.parts = static_cast<float*>(storage(parts, at::kFloat, {m, kParts, kExperts}, device, "parts"));
  a.local = static_cast<int*>(storage(local, at::kInt, {m, picks}, device, "local"));
  a.weights = static_cast<float*>(storage(weights, at::kFloat, {m, picks}, device, "weights"));
  a.meeting = ds41_meeting::counter(meeting, device);
  if (expert_to_local)
    a.expert_to_local = static_cast<const int*>(storage(*expert_to_local, at::kInt, {kExperts}, device, "expert_to_local"));
  TORCH_CHECK(counts.has_value() == sample.has_value() && (!requests || slots) && (!slots || counts),
              "router: counts and sample come together, slots with them and requests with slots");
  if (counts) {
    TORCH_CHECK(counts->device() == device && counts->scalar_type() == at::kLong && counts->dim() == 2 &&
                    counts->size(0) == 2 && counts->size(1) == kExperts && counts->stride(1) == 1 &&
                    counts->stride(0) >= kExperts,
                "router: counts must be INT64 [2, 384] with adjacent experts");
    TORCH_CHECK(sample->device() == device && sample->scalar_type() == at::kLong && sample->numel() == 1,
                "router: sample must be one INT64");
    a.counts = counts->data_ptr<int64_t>();
    a.count_stride = counts->stride(0);
    a.sample = sample->data_ptr<int64_t>();
  }
  if (slots) {
    TORCH_CHECK(slots->device() == device && slots->scalar_type() == at::kInt && slots->dim() == 1 &&
                    slots->is_contiguous() && (requests || slots->size(0) >= m),
                "router: slots must be contiguous INT32, one per request");
    a.slots = slots->data_ptr<int>();
  }
  if (requests) {
    TORCH_CHECK(requests->device() == device && requests->scalar_type() == at::kInt && requests->is_contiguous() &&
                    requests->sizes() == at::IntArrayRef({m}),
                "router: requests must be INT32 [M]");
    a.requests = requests->data_ptr<int>();
  }
  a.first = static_cast<int>(first);
  a.count = static_cast<int>(count);
  a.scratch_slot = static_cast<int>(scratch_slot);
  a.tokens = static_cast<int>(m);
  a.picks = static_cast<int>(picks);
  a.scale = static_cast<float>(scale);
  TORCH_CHECK(shift >= -100 && shift <= 100, "router: shift outside [-100, 100]");
  a.lift = std::ldexp(1.f, static_cast<int>(shift));
  a.drop = std::ldexp(1.f, -static_cast<int>(shift));
  SharedPart part{};
  if (shared) {
    const auto& [shared_gate, shared_up, shared_down, rows, products, hidden, meetings] = *shared;
    TORCH_CHECK(m <= kSharedTokens, "router: the shared expert of at most ", kSharedTokens, " tokens, not ", m);
    part.gate = segment(shared_gate, device, kInner, kHidden, "the shared gate's planes");
    part.up = segment(shared_up, device, kInner, kHidden, "the shared up's planes");
    part.down = segment(shared_down, device, kHidden, kInner, "the shared down's planes");
    part.down.out = storage(rows, at::kHalf, {m, kHidden}, device, "the shared rows");
    part.down.out_ld = kHidden;
    part.products = static_cast<float*>(storage(products, at::kFloat, {kProductFloats}, device, "the shared products"));
    part.hidden = static_cast<__half*>(storage(hidden, at::kHalf, {m, kInner}, device, "the shared hidden values"));
    part.meetings = static_cast<uint64_t*>(storage(meetings, at::kLong, {2}, device, "the shared part's counters"));
  }
  ds41_meeting::require_together(device.index(), kBlocks, kThreads, kRegisters, kSharedBytes);
  const c10::cuda::CUDAGuard guard(device);
  C10_CUDA_CHECK(launch(a, part, at::cuda::getCurrentCUDAStream()));
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("route", &route);
  m.attr("PARTS") = kParts;
  m.attr("PRODUCTS") = kProductFloats;
}
