// SPDX-License-Identifier: Apache-2.0
// Binding of the DeepSeek-V4.1 single-launch decode experts (ds41_experts.cu): tensor contracts, scratch layout, device
// guard, stream.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include "ds41_experts_launch.h"
#include "ds41_meeting.h"

namespace {

using namespace ds41_experts;

// The scratch buffer: each region on a 256-byte line of its own.
struct Scratch {
  int64_t bytes = 0;
  int64_t take(int64_t n) {
    const int64_t at = bytes;
    bytes += (n + 255) / 256 * 256;
    return at;
  }
  const int64_t units = take(3 * kMaxRoutes * 4), order = take(kMaxRoutes * 4), count = take(4 * 4);
  const int64_t done = take(kMaxRoutes * 4), tiles = take(int64_t(kMaxRoutes) * kBlocks * 4), word = take(8);
  const int64_t xq = take(int64_t(kMaxTokens) * kHidden), xd = take(int64_t(kMaxTokens) * (kHidden / 32) * 4);
  const int64_t projection = take(int64_t(kMaxRoutes) * 2 * kRows * 4), down_q = take(int64_t(kMaxRoutes) * kRows);
  const int64_t down_d = take(int64_t(kMaxRoutes) * kScaleStride * 4);
  const int64_t products = take(kProductFloats * 4), hidden = take(int64_t(kMaxTokens) * kInner * 2);
};
const Scratch kScratch;

const void* read(const at::Tensor& t, at::ScalarType type, at::IntArrayRef shape, c10::Device device, const char* name) {
  TORCH_CHECK(t.device() == device && t.scalar_type() == type && t.is_contiguous() && t.sizes() == shape &&
                  reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
              "experts: ", name, " must be contiguous, 16-byte aligned ", type, " ", shape, " on x's device");
  return t.data_ptr();
}

const uint2* table(const at::Tensor& t, int64_t entries, c10::Device device, const char* name) {
  return static_cast<const uint2*>(read(t, at::kInt, {entries, 2}, device, name));
}

int64_t block_bytes(int64_t type) { return type == 16 ? 66 : type == 17 ? 74 : 56; }
int64_t down_bytes(int64_t type) { return type == 16 ? 150 : type == 17 ? 168 : 132; }
int64_t entries(int64_t type) { return type == 16 ? 256 : type == 17 ? 512 : 2048; }

using Planes = std::tuple<at::Tensor, at::Tensor, at::Tensor>;   // Q5_K codes, high, scale
using Common = std::tuple<Planes, Planes, Planes, at::Tensor>;   // the shared expert's gate, up and down, its rows (an output)

ds41_dense::Segment segment(const Planes& planes, c10::Device device, int64_t n, int64_t k, const char* name) {
  const auto& [codes, high, scale] = planes;
  const int64_t vectors = n / 32 * ((k + 127) / 128) * 32;     // 16-byte ones of a plane that has one a lane and K-group
  ds41_dense::Segment to{};
  to.codes = read(codes, at::kByte, {vectors * 4 * 16}, device, name);
  to.high = read(high, at::kByte, {vectors * 16}, device, name);
  to.scale = read(scale, at::kByte, {vectors * 16}, device, name);
  to.n = static_cast<int>(n);
  to.fmt = ds41_dense::kQ5K;
  return to;
}

void experts(const at::Tensor& x, const at::Tensor& ids, const at::Tensor& weights, at::Tensor out, const at::Tensor& gate,
             const at::Tensor& up, const at::Tensor& down, int64_t gate_type, int64_t down_type, int64_t left,
             const at::Tensor& gate_book, const at::Tensor& down_book, const at::Tensor& signs, at::Tensor scratch,
             const std::optional<Common>& common) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && gate.dim() == 3, "experts: x must be CUDA FP16 [M, 5120]");
  for (int64_t type : {gate_type, down_type})
    TORCH_CHECK(type == 16 || type == 17 || type == 29, "experts: IQ2_XXS, IQ2_XS or IQ1_M banks, not type ", type);
  TORCH_CHECK(left == 0 || left == 64 || left == 128 || left == 192, "experts: a rank's down slice starts at 0, 64, 128 or "
              "192 of a block, not ", left);
  const auto device = x.device();
  const int64_t m = x.size(0), count = gate.size(0);
  TORCH_CHECK(m >= 1 && m <= kMaxTokens && count >= 1 && count <= kMaxExperts, "experts: 1..", kMaxTokens, " tokens and 1..",
              kMaxExperts, " local experts, not ", m, " and ", count);
  TORCH_CHECK(scratch.device() == device && scratch.scalar_type() == at::kByte && scratch.is_contiguous() &&
                  scratch.numel() == kScratch.bytes && reinterpret_cast<uintptr_t>(scratch.data_ptr()) % 256 == 0,
              "experts: scratch must be the workspace's ", kScratch.bytes, " bytes");
  uint8_t* const s = scratch.data_ptr<uint8_t>();
  Args a{};
  a.x = static_cast<const __half*>(read(x, at::kHalf, {m, kHidden}, device, "x"));
  a.ids = static_cast<const int32_t*>(read(ids, at::kInt, {m, kPicks}, device, "ids"));
  a.weights = static_cast<const float*>(read(weights, at::kFloat, {m, kPicks}, device, "weights"));
  a.out = static_cast<__half*>(const_cast<void*>(read(out, at::kHalf, {m * kPicks, kHidden}, device, "out")));
  a.gate = static_cast<const uint8_t*>(read(gate, at::kByte, {count, kRows, 20 * block_bytes(gate_type)}, device, "gate"));
  a.up = static_cast<const uint8_t*>(read(up, at::kByte, {count, kRows, 20 * block_bytes(gate_type)}, device, "up"));
  a.down = static_cast<const uint8_t*>(read(down, at::kByte, {count, kHidden, down_bytes(down_type)}, device, "down"));
  a.gate_book = table(gate_book, entries(gate_type), device, "gate_book");
  a.down_book = table(down_book, entries(down_type), device, "down_book");
  a.signs = table(signs, 128, device, "signs");
  a.tokens = static_cast<int>(m);
  a.experts = static_cast<int>(count);
  a.left_groups = static_cast<int>(left / 32);
  a.units = reinterpret_cast<int32_t*>(s + kScratch.units);
  a.order = reinterpret_cast<int32_t*>(s + kScratch.order);
  a.count = reinterpret_cast<int32_t*>(s + kScratch.count);
  a.done = reinterpret_cast<int32_t*>(s + kScratch.done);
  a.tiles = reinterpret_cast<uint32_t*>(s + kScratch.tiles);
  a.word = reinterpret_cast<uint64_t*>(s + kScratch.word);
  a.xq = reinterpret_cast<uint4*>(s + kScratch.xq);
  a.xd = reinterpret_cast<float*>(s + kScratch.xd);
  a.projection = reinterpret_cast<float*>(s + kScratch.projection);
  a.down_q = reinterpret_cast<uint4*>(s + kScratch.down_q);
  a.down_d = reinterpret_cast<float*>(s + kScratch.down_d);
  SharedPart shared{};
  if (common) {
    const auto& [shared_gate, shared_up, shared_down, rows] = *common;
    shared.gate = segment(shared_gate, device, kInner, kHidden, "the shared gate's planes");
    shared.up = segment(shared_up, device, kInner, kHidden, "the shared up's planes");
    shared.down = segment(shared_down, device, kHidden, kInner, "the shared down's planes");
    shared.down.out = const_cast<void*>(read(rows, at::kHalf, {m, kHidden}, device, "the shared rows"));
    shared.down.out_ld = kHidden;
    shared.products = reinterpret_cast<float*>(s + kScratch.products);
    shared.hidden = reinterpret_cast<__half*>(s + kScratch.hidden);
  }
  const c10::cuda::CUDAGuard guard(device);
  static const cudaError_t prepared = prepare();  // one device a process
  C10_CUDA_CHECK(prepared);
  ds41_meeting::require_together(device.index(), at::cuda::getDeviceProperties(device.index())->multiProcessorCount, kThreads,
                                 kRegisters, kMaxShared);
  C10_CUDA_CHECK(launch(a, shared, static_cast<int>(gate_type), static_cast<int>(down_type), at::cuda::getCurrentCUDAStream()));
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("experts", &experts);
  m.attr("SCRATCH_BYTES") = kScratch.bytes;
}
