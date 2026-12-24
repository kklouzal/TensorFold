// SPDX-License-Identifier: Apache-2.0
// Tensor checks and stream for ds41_query.cu.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <climits>

#include "ds41_meeting.h"
#include "ds41_query_launch.h"

namespace {
using namespace ds41_query;
using at::Tensor;

template <typename T>
T* data(const Tensor& t, const torch::Device& device, at::ScalarType type, at::IntArrayRef shape, const char* name) {
  TORCH_CHECK(t.device() == device && t.scalar_type() == type && t.is_contiguous() && t.sizes() == shape,
              "query rows: ", name, " must be contiguous ", type, " ", shape, " on one CUDA device");
  return static_cast<T*>(t.data_ptr());
}

using Planes = std::tuple<Tensor, Tensor, Tensor, int64_t>;   // codes, high, scale, format

ds41_dense::Segment segment(const Planes& planes, const torch::Device& device, int64_t n, int64_t k, const char* name) {
  const auto& [codes, high, scale, fmt] = planes;
  TORCH_CHECK(fmt == ds41_dense::kQ5K || fmt == ds41_dense::kQ8, "query rows: ", name, " must be Q5_K or Q8_0");
  const bool q5 = fmt == ds41_dense::kQ5K;
  const int64_t lanes = n / 32 * (k / 128) * 32;
  const auto bytes = [&](const Tensor& t, int64_t size) {
    TORCH_CHECK(t.device() == device && t.is_contiguous() && t.nbytes() == static_cast<size_t>(size) &&
                    reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, "query rows: a plane of ", name);
    return size ? t.data_ptr() : nullptr;
  };
  ds41_dense::Segment to{};
  to.codes = bytes(codes, lanes * 4 * 16 * (q5 ? 1 : 2));
  to.high = bytes(high, q5 ? lanes * 16 : 0);
  to.scale = bytes(scale, lanes * (q5 ? 16 : 8));
  to.n = static_cast<int>(n);
  to.fmt = static_cast<int>(fmt);
  return to;
}

using Index = std::tuple<Tensor, Tensor, Tensor>;             // index query projection, head weights, output

void run(const Tensor& x, const Planes& qa, const Planes& kv, const Planes& wq_b, Tensor low, const Tensor& low_weight,
         double low_scale, const Tensor& kv_weight, double eps, const Tensor& positions, const Tensor& valid, const Tensor& rope, Tensor query, Tensor window, std::optional<Tensor> ring,
         const std::optional<Tensor>& slots, Tensor work, Tensor meeting, Tensor status, int64_t layer,
         const std::optional<Index>& index) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2, "query rows: CUDA operands");
  const auto device = x.device();
  const c10::cuda::CUDAGuard guard(device);
  const int64_t tokens = x.size(0);
  TORCH_CHECK(tokens >= 1 && tokens <= kMaxTokens, "query rows: 1..", kMaxTokens, " tokens");
  int mt = static_cast<int>((tokens + 7) / 8);
  if (mt == 5 || mt == 7) ++mt;
  Args a{};
  TORCH_CHECK(x.device() == device && x.scalar_type() == at::kHalf && x.size(1) == kHidden && x.stride(1) == 1 &&
                  x.stride(0) % 8 == 0 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
              "query rows: the input must be 16-byte aligned FP16 [T, ", kHidden, "] rows");
  a.rows = static_cast<const __half*>(x.data_ptr());
  a.stride = x.stride(0);
  a.low = data<__half>(low, device, at::kHalf, {tokens, kLow}, "the low-rank query");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(a.low) % 16 == 0, "query rows: the low-rank query's alignment");
  a.low_weight = data<const float>(low_weight, device, at::kFloat, {kLow}, "the query's RMS weight");
  a.kv_weight = data<const float>(kv_weight, device, at::kFloat, {kWindow}, "the window's RMS weight");
  a.low_scale = static_cast<float>(low_scale);
  a.eps = static_cast<float>(eps);
  a.positions = data<const int64_t>(positions, device, at::kLong, {tokens}, "positions");
  a.valid = data<const bool>(valid, device, at::kBool, {tokens}, "valid");
  a.rope = data<const float>(rope, device, at::kFloat, {tokens, 64}, "the rows' RoPE values");
  a.query = data<__half>(query, device, at::kHalf, {tokens, kHeads, kDim}, "query");
  a.window = data<uint8_t>(window, device, at::kByte, {tokens, kRowBytes}, "window");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(a.window) % 4 == 0, "query rows: window alignment");
  TORCH_CHECK(ring.has_value() == slots.has_value(), "query rows: ring and slots come together");
  if (ring) {
    TORCH_CHECK(ring->dim() == 3 && ring->size(0) >= 2 && slots->dim() == 1 && slots->size(0) >= tokens,
                "query rows: a ring [slots + 1, ", kRing, ", ", kRowBytes, "] needs a slot per token");
    a.ring = data<uint8_t>(*ring, device, at::kByte, {ring->size(0), kRing, kRowBytes}, "ring");
    a.slot = data<const int>(*slots, device, at::kInt, {slots->size(0)}, "slots");
    a.slots = static_cast<int>(ring->size(0) - 1);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(a.ring) % 4 == 0, "query rows: ring alignment");
  }
  TORCH_CHECK(work.device() == device && work.scalar_type() == at::kFloat && work.is_contiguous() &&
                  work.numel() >= work_floats(mt) && reinterpret_cast<uintptr_t>(work.data_ptr()) % 16 == 0,
              "query rows: workspace too small or unaligned");
  a.work = work.data_ptr<float>();
  a.meeting = ds41_meeting::counter(meeting, device);
  a.status = data<int>(status, device, at::kInt, {2}, "status");
  a.tokens = static_cast<int>(tokens);
  a.layer = static_cast<int>(layer);
  if (index) {
    const auto& [weight, heads, out] = *index;
    a.index_weight = data<const __half>(weight, device, at::kHalf, {kIndex, kLow}, "the index query projection");
    a.head_weight = data<const __half>(heads, device, at::kHalf, {kIndexHeads, kHidden}, "the indexer's head weights");
    a.index = data<__half>(out, device, at::kHalf, {tokens, kIndex + kIndexHeads}, "the index query");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(a.index_weight) % 16 == 0 && reinterpret_cast<uintptr_t>(a.head_weight) % 16 == 0 &&
                    reinterpret_cast<uintptr_t>(a.index) % 4 == 0, "query rows: the index operands' alignment");
  }
  ds41_meeting::require_together(device.index(), kBlocks, kThreads, kRegisters, shared_bytes(mt));
  ds41_dense::Rows outcome = ds41_dense::Rows::kUnsupported;
  const cudaError_t error = launch(a, segment(qa, device, kLow, kHidden, "wq_a"), segment(kv, device, kWindow, kHidden, "wkv"),
                                   segment(wq_b, device, kOut, kLow, "wq_b"), mt,
                                   at::cuda::getCurrentCUDAStream(device.index()), outcome);
  TORCH_CHECK(outcome != ds41_dense::Rows::kUnsupported, "query rows: no instance of ", mt, " row tiles");
  C10_CUDA_CHECK(error);
}

void rope_rows(const Tensor& positions, const Tensor& first, const Tensor& second, Tensor out) {
  TORCH_CHECK(positions.is_cuda() && positions.dim() == 1, "RoPE rows: CUDA positions");
  const auto device = positions.device();
  const c10::cuda::CUDAGuard guard(device);
  const int64_t tokens = positions.size(0);
  TORCH_CHECK(tokens >= 1 && tokens <= kMaxTokens, "RoPE rows: 1..", kMaxTokens, " tokens");
  RopeArgs a{};
  a.positions = data<const int64_t>(positions, device, at::kLong, {tokens}, "positions");
  const Tensor* const tables[] = {&first, &second};
  for (int i = 0; i < 2; ++i) {
    TORCH_CHECK(tables[i]->dim() == 2 && tables[i]->size(0) >= 2, "RoPE rows: a table [length + 1, 64]");
    a.table[i] = data<const float>(*tables[i], device, at::kFloat, {tables[i]->size(0), 64}, "a RoPE table");
    a.length[i] = tables[i]->size(0) - 1;
  }
  a.out = data<float>(out, device, at::kFloat, {2, tokens, 64}, "the rows' RoPE values");
  a.tokens = static_cast<int>(tokens);
  C10_CUDA_CHECK(rope_launch(a, at::cuda::getCurrentCUDAStream(device.index())));
}

void pack_window(const Tensor& values, const Tensor& valid, Tensor out, Tensor status, int64_t layer) {
  TORCH_CHECK(values.is_cuda() && values.dim() == 2 && values.size(0) >= 1 && values.size(0) <= INT_MAX,
              "window rows: CUDA values [rows, ", kWindow, "]");
  const auto device = values.device();
  const c10::cuda::CUDAGuard guard(device);
  const int64_t rows = values.size(0);
  const bool half = values.scalar_type() == at::kHalf;
  PackArgs a{};
  a.values = half ? static_cast<const void*>(data<const __half>(values, device, at::kHalf, {rows, kWindow}, "window values"))
                  : data<const float>(values, device, at::kFloat, {rows, kWindow}, "window values");
  a.valid = data<const bool>(valid, device, at::kBool, {rows}, "valid");
  a.out = data<uint8_t>(out, device, at::kByte, {rows, kRowBytes}, "window rows");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(a.values) % (half ? 4 : 8) == 0 && reinterpret_cast<uintptr_t>(a.out) % 4 == 0,
              "window rows: alignment");
  a.status = data<int>(status, device, at::kInt, {2}, "status");
  a.rows = static_cast<int>(rows);
  a.layer = static_cast<int>(layer);
  C10_CUDA_CHECK(pack_launch(a, half, at::cuda::getCurrentCUDAStream(device.index())));
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.attr("ROW_BYTES") = kRowBytes;
  m.def("work_floats", &work_floats);
  m.def("run", &run);
  m.def("rope_rows", &rope_rows);
  m.def("pack_window", &pack_window);
}
