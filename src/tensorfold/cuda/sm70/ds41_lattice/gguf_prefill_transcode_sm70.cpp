// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// TensorFold: the tensor side of the prefill transcode and bank checks (gguf_prefill_transcode_sm70.cu): argument
// checks, device guard and current stream, then the raw-pointer launches of gguf_prefill_transcode_launch.h.
#include <torch/all.h>
#include <algorithm>
#include <limits>
#include <optional>
#include <string>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include "gguf_prefill_transcode_launch.h"

namespace {
using namespace tensorfold::ds41_lattice;
constexpr int kPack = kTranscodePack;
constexpr int kThreads = kTranscodeThreads;

// GGUF block bytes (256 values), and the packed bytes of an ETP4 rank's down row (576 values from three blocks).
constexpr int block_bytes(int64_t type) { return type == 16 ? 66 : type == 17 ? 74 : 56; }
constexpr int fragment_bytes(int64_t type) { return type == 16 ? 150 : type == 17 ? 168 : 132; }

// Whether [E, rows, row_bytes] banks of `from` hold source columns [left, left + columns) in whole groups.
bool covers(Source from, int64_t type, int64_t rows, int64_t row_bytes, int64_t left, int64_t columns) {
  const int group = transcode_format(int(type)).group;
  if (left < 0 || columns <= 0 || left % group || columns % group) return false;
  switch (from) {
    case Source::rows: return row_bytes % block_bytes(type) == 0 && left + columns <= row_bytes / block_bytes(type) * 256;
    case Source::gate_up: return rows % 4 == 0 && row_bytes == 20 * block_bytes(type) && left == 0 && columns == 5120;
    case Source::down: return rows == 5120 && row_bytes == fragment_bytes(type) && left < 256 && left % 64 == 0 && columns == 576;
  }
  return false;
}

Source source_of(const std::string& name) {
  TORCH_CHECK(name == "rows" || name == "gate_up" || name == "down", "prefill transcode: unknown bank source ", name);
  return name == "rows" ? Source::rows : name == "gate_up" ? Source::gate_up : Source::down;
}

void require_disjoint(const torch::Tensor& a, const torch::Tensor& b) {
  if (!a.numel() || !b.numel()) return;
  const auto x = reinterpret_cast<uintptr_t>(a.data_ptr());
  const auto y = reinterpret_cast<uintptr_t>(b.data_ptr());
  TORCH_CHECK(x < y ? y - x >= a.nbytes() : x - y >= b.nbytes(),
              "prefill transcode: input and output spans must be disjoint");
}

void launch(int type, Source from, torch::Tensor& dst_w, torch::Tensor& dst_s, int64_t w_stride,
            int64_t s_stride, const torch::Tensor& src0,
            const std::optional<torch::Tensor>& src1,
            const torch::Tensor& experts, const torch::Tensor& count,
            int64_t ctas, int64_t n_out, int64_t k, int64_t k_offset,
            int64_t src_stride, torch::Tensor& error) {
  // The device header's Format<type>::kGroup, the packets' and stats words' bytes (and alignment).
  const TranscodeFormat format = transcode_format(type);
  const size_t packet = format.packet_bytes, stat = format.stat_bytes;
  const int64_t groups = k / format.group;
  TORCH_CHECK(k % format.group == 0 && k_offset % format.group == 0 &&
                  groups <= std::numeric_limits<int>::max() / kPack,
              "prefill transcode: invalid packet group width or offset");
  TORCH_CHECK(w_stride >= (k / 8) * n_out * packet &&
                  s_stride >= groups * n_out * stat &&
                  dst_w.numel() / w_stride >= src0.size(0) &&
                  dst_s.numel() / s_stride >= src0.size(0) &&
                  w_stride % packet == 0 && s_stride % stat == 0 &&
                  reinterpret_cast<uintptr_t>(dst_w.data_ptr()) % packet == 0 &&
                  reinterpret_cast<uintptr_t>(dst_s.data_ptr()) % stat == 0,
              "prefill transcode: incompatible destination banks");
  const int packs = static_cast<int>(n_out / kPack);
  const int64_t items = experts.numel() * packs;
  if (items == 0) return;
  const int grid = static_cast<int>(std::min<int64_t>(ctas, items));
  const size_t smem = size_t(kPack) * src_stride;
  TORCH_CHECK(smem <= std::numeric_limits<int>::max(), "prefill transcode: source pack is too large");
  C10_CUDA_CHECK(tensorfold::ds41_lattice::transcode(
      type, from, grid, smem, at::cuda::getCurrentCUDAStream(), dst_w.data_ptr<uint8_t>(),
      dst_s.data_ptr<uint8_t>(), w_stride, s_stride, src0.data_ptr<uint8_t>(),
      src1 ? src1->data_ptr<uint8_t>() : nullptr, src0.stride(0), int(src0.size(0)), int(experts.numel()),
      experts.data_ptr<int32_t>(), count.data_ptr<int32_t>(), packs, int(n_out), int(k), int(k_offset),
      int(src_stride), error.data_ptr<int32_t>()));
}
}  // namespace

// Converts the first `count` (device int32) experts listed in `experts`
// into a stacked canonical bank, with at most `ctas` CTAs. src0/src1: CUDA
// uint8 [num_experts, rows, bytes] carriers of `source` "rows" (whole GGUF
// blocks), "gate_up" (planes; needs src1, and interleaves the two) or "down"
// (planes of ETP4 fragments).
// The worklist (from tile_lists) provides unique local expert IDs. Output
// columns are source columns [k_offset, k_offset + k) (a TP slice inside
// whole source blocks). dst_w/dst_s: uint8 banks, expert e at e * w_stride /
// e * s_stride bytes.
void gguf_prefill_transcode_sm70(torch::Tensor dst_w, torch::Tensor dst_s,
                                 int64_t w_stride, int64_t s_stride, const std::string& source, torch::Tensor src0,
                                 std::optional<torch::Tensor> src1, torch::Tensor experts,
                                 torch::Tensor count, int64_t ctas, int64_t source_type,
                                 int64_t n_out, int64_t k, int64_t k_offset, torch::Tensor error) {
  const Source from = source_of(source);
  const auto device = src0.device();
  const int64_t max_int = std::numeric_limits<int>::max();
  TORCH_CHECK(src0.is_cuda(), "prefill transcode: source must be CUDA");
  const torch::Tensor* const tensors[] = {&src0, &dst_w, &dst_s, &experts, &count, &error};
  for (const auto* tensor : tensors)
    TORCH_CHECK(tensor->device() == device && tensor->is_contiguous(),
                "prefill transcode: tensors must be contiguous on one CUDA device");
  TORCH_CHECK(
      dst_w.scalar_type() == at::kByte && dst_s.scalar_type() == at::kByte &&
          src0.scalar_type() == at::kByte && src0.dim() == 3 &&
          experts.scalar_type() == at::kInt && count.scalar_type() == at::kInt &&
          error.scalar_type() == at::kInt && count.numel() == 1 && error.numel() == 1,
      "prefill transcode: bad dtypes");
  TORCH_CHECK(!src1 || (src1->device() == device && src1->scalar_type() == at::kByte &&
                        src1->is_contiguous() && src1->sizes() == src0.sizes()),
              "prefill transcode: bad second source");
  const int64_t src_stride = src0.size(2);
  const int sources = src1 ? 2 : 1;
  TORCH_CHECK(n_out > 0 && n_out <= max_int && n_out % kPack == 0 && n_out / sources == src0.size(1) &&
                  k > 0 && k <= max_int && k_offset >= 0 && k_offset <= max_int - k &&
                  src_stride > 0 && src_stride <= max_int && ctas > 0 && ctas <= max_int &&
                  src0.size(0) > 0 && src0.size(0) <= max_int &&
                  w_stride > 0 && s_stride > 0 && experts.numel() <= max_int,
              "prefill transcode: bad geometry");
  TORCH_CHECK(source_type == 16 || source_type == 17 || source_type == 29,
              "prefill transcode: no exact encoding for GGUF type ", source_type);
  TORCH_CHECK(src1.has_value() == (from == Source::gate_up) && k % 32 == 0 &&
                  covers(from, source_type, src0.size(1), src_stride, k_offset, k),
              "prefill transcode: GGUF type ", source_type, " ", source, " banks do not hold the requested columns");
  // The persistent grid advances a signed work index by one grid size at a time.
  const int64_t items = experts.numel() * (n_out / kPack);
  TORCH_CHECK(items + std::min(ctas, items) <= max_int, "prefill transcode: worklist is too large");
  TORCH_CHECK(src0.stride(0) % 8 == 0 && reinterpret_cast<uintptr_t>(src0.data_ptr()) % 8 == 0 &&
                  (!src1 || reinterpret_cast<uintptr_t>(src1->data_ptr()) % 8 == 0),
              "prefill transcode: expert bases must be 8-byte aligned");
  for (const auto* write : {&dst_w, &dst_s, &error}) {
    for (const auto* read : {&src0, &experts, &count}) require_disjoint(*write, *read);
    if (src1) require_disjoint(*write, *src1);
  }
  require_disjoint(dst_w, dst_s);
  require_disjoint(dst_w, error);
  require_disjoint(dst_s, error);
  const at::cuda::CUDAGuard guard(dst_w.device());
  // TensorFold: only the exact-sub-scale stats encoding (GroupExact) is built, IQ2_XXS / IQ2_XS / IQ1_M (the
  // friend's FP16-scale encodings and its other GGUF types were removed with his FP16 arithmetic).
  launch(int(source_type), from, dst_w, dst_s, w_stride, s_stride, src0, src1, experts, count, ctas, n_out, k, k_offset,
         src_stride, error);
}

void gguf_check_sm70(torch::Tensor src, const std::string& source, int64_t source_type, int64_t left, int64_t columns,
                     torch::Tensor error) {
  const Source from = source_of(source);
  TORCH_CHECK(source_type == 16 || source_type == 17 || source_type == 29,
              "check banks: no exact encoding for GGUF type ", source_type);
  TORCH_CHECK(src.is_cuda() && error.is_cuda() && src.device() == error.device() && src.is_contiguous() &&
                  src.scalar_type() == at::kByte && src.dim() == 3 && error.scalar_type() == at::kInt &&
                  error.numel() == 1 && src.size(1) <= 1 << 20 && src.size(2) <= 1 << 20 &&
                  covers(from, source_type, src.size(1), src.size(2), left, columns),
              "check banks: contiguous uint8 [E, rows, bytes] ", source, " banks holding columns [", left, ", ",
              left + columns, ") and an int32 error word on one CUDA device");
  TORCH_CHECK(src.stride(0) % 8 == 0 && reinterpret_cast<uintptr_t>(src.data_ptr()) % 8 == 0,
              "check banks: expert bases must be 8-byte aligned");
  const at::cuda::CUDAGuard guard(src.device());
  const int groups = int(columns / transcode_format(int(source_type)).group);
  const int64_t items = src.size(0) * src.size(1) * groups;
  if (!items) return;
  C10_CUDA_CHECK(check(int(source_type), from, int(std::min<int64_t>((items + kThreads - 1) / kThreads, 4096)),
                       at::cuda::getCurrentCUDAStream(), src.data_ptr<uint8_t>(), src.size(0), int(src.size(1)),
                       int(src.size(2)), int(left), groups, error.data_ptr<int32_t>()));
}
