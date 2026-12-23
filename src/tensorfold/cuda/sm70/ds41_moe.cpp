// SPDX-License-Identifier: Apache-2.0
// Binding of DeepSeek-V4.1's one-launch mixture of experts (ds41_moe.cu): tensor contracts, scratch layout, stream.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include "ds41_experts_args.h"
#include "ds41_meeting.h"
#include "ds41_moe_launch.h"
#include "ds41_route_args.h"

namespace {
using namespace ds41_moe;
using at::Tensor;
using Optional = std::optional<Tensor>;

using Router = std::tuple<Tensor, Tensor, int64_t, double, int64_t, int64_t, Optional>;  // gate, bias, shift, scale, first and
                                                                                         // number of local experts, their map
using Usage = std::tuple<Optional, Optional, Optional, Optional, int64_t>;  // counts, sample, slots, requests, scratch slot
using Banks = std::tuple<Tensor, Tensor, Tensor, int64_t, int64_t, int64_t>;  // gate, up, down, their types, down's first column
using Books = std::tuple<Tensor, Tensor, Tensor>;                             // of gate and up, of down, signs
using Planes = std::tuple<Tensor, Tensor, Tensor>;                            // Q5_K codes, high bits, scales

struct Scratch {
  int64_t bytes = 0;
  int64_t take(int64_t n) {
    const int64_t at = bytes;
    bytes += (n + 255) / 256 * 256;
    return at;
  }
  const int64_t state = take(3 * 4), arrived = take(kHiddenBlocks * 4), hidden = take(int64_t(kMaxTokens) * kHiddenStride * 2);
  const int64_t products = take(product_floats(kMaxTokens / 8) * 4);
};
const Scratch kScratch;

ds41_dense::Segment segment(const Planes& planes, c10::Device device, int64_t n, int64_t k, const char* name) {
  const int64_t lanes = n / 32 * ((k + 127) / 128) * 32;
  const auto part = [&](const Tensor& t, int64_t bytes) {
    TORCH_CHECK(t.device() == device && t.is_contiguous() && t.nbytes() == static_cast<size_t>(bytes) &&
                    reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                "mixture of experts: the shared expert's ", name, " must be Q5_K planes of [", n, ", ", k, "]");
    return t.data_ptr();
  };
  ds41_dense::Segment to{};
  to.codes = part(std::get<0>(planes), lanes * 4 * 16);
  to.high = part(std::get<1>(planes), lanes * 16);
  to.scale = part(std::get<2>(planes), lanes * 16);
  to.n = static_cast<int>(n);
  to.fmt = ds41_dense::kQ5K;
  return to;
}

void moe(const Tensor& x, const Router& router, const Usage& usage, Tensor parts, Tensor local, Tensor weights, const Banks& banks,
         const Books& books, Tensor rows, const std::vector<Planes>& shared, Tensor shared_rows, Tensor experts_scratch,
         Tensor scratch, Tensor meeting) {
  const auto& [gate, bias, shift, scale, first, count, map] = router;
  const auto& [counts, sample, slots, requests, scratch_slot] = usage;
  const auto& [bank_gate, bank_up, bank_down, gate_type, down_type, left] = banks;
  const auto& [gate_book, down_book, signs] = books;
  Args a{};
  a.route = ds41_route::arguments(x, gate, bias, parts, local, weights, meeting, scale, first, count, map, counts, sample, slots,
                                  requests, scratch_slot, shift);
  a.experts = ds41_experts::arguments(x, local, weights, rows, bank_gate, bank_up, bank_down, gate_type, down_type, left, gate_book,
                                      down_book, signs, experts_scratch);
  const auto device = x.device();
  const c10::cuda::CUDAGuard guard(device);
  const int64_t tokens = x.size(0);
  TORCH_CHECK(shared.size() == 3, "mixture of experts: the shared expert's gate, up and down");
  const ds41_dense::Segment g = segment(shared[0], device, kInner, kHidden, "gate"), u = segment(shared[1], device, kInner, kHidden, "up"),
                            d = segment(shared[2], device, kHidden, kInner, "down");
  TORCH_CHECK(shared_rows.device() == device && shared_rows.scalar_type() == at::kHalf && shared_rows.is_contiguous() &&
                  shared_rows.sizes() == at::IntArrayRef({tokens, kHidden}),
              "mixture of experts: the shared expert's rows must be FP16 [tokens, 5120]");
  a.shared = static_cast<__half*>(shared_rows.data_ptr());
  TORCH_CHECK(scratch.device() == device && scratch.scalar_type() == at::kByte && scratch.is_contiguous() &&
                  scratch.numel() == kScratch.bytes && reinterpret_cast<uintptr_t>(scratch.data_ptr()) % 256 == 0,
              "mixture of experts: scratch must be the workspace's ", kScratch.bytes, " bytes");
  uint8_t* const s = scratch.data_ptr<uint8_t>();
  a.state = reinterpret_cast<int32_t*>(s + kScratch.state);
  a.arrived = reinterpret_cast<int32_t*>(s + kScratch.arrived);
  a.hidden = reinterpret_cast<__half*>(s + kScratch.hidden);
  a.products = reinterpret_cast<float*>(s + kScratch.products);
  int mt = static_cast<int>((tokens + 7) / 8);
  if (mt == 5 || mt == 7) ++mt;
  ds41_meeting::require_together(device.index(), kBlocks, kThreads, kRegisters, kMaxSharedBytes);
  ds41_dense::Rows outcome = ds41_dense::Rows::kUnsupported;
  const cudaError_t error = launch(a, g, u, d, static_cast<int>(gate_type), static_cast<int>(down_type), mt,
                                   at::cuda::getCurrentCUDAStream(device.index()), outcome);
  TORCH_CHECK(outcome != ds41_dense::Rows::kUnsupported, "mixture of experts: no kernel for these types");
  C10_CUDA_CHECK(error);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("moe", &moe);
  m.attr("SCRATCH_BYTES") = kScratch.bytes;
  m.attr("EXPERTS_SCRATCH_BYTES") = ds41_experts::kScratch.bytes;
  m.attr("PARTS") = ds41_route::kParts;
}
