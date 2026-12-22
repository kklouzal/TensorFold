// SPDX-License-Identifier: Apache-2.0
// pybind entry point and tensor checks of the DeepSeek-V4.1 fused sparse attention (contract and provenance:
// ds41_sparse_attention.cu; the kernels and their launchers are torch-free there).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/MemoryOverlap.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>
#include <limits>
#include <optional>

#include "ds41_sparse_attention_launch.h"

namespace ds41_sparse_attention {
namespace {

void require(bool ok, const char* what) { TORCH_CHECK(ok, "ds41_sparse_attention: ", what); }

void attend(torch::Tensor out, torch::Tensor query, torch::Tensor ring, torch::Tensor values,
            torch::Tensor qsl, torch::Tensor req_slot, std::optional<torch::Tensor> cache,
            std::optional<torch::Tensor> table, torch::Tensor positions, torch::Tensor valid,
            torch::Tensor token_req, std::optional<torch::Tensor> topk, torch::Tensor sink,
            double scale, int64_t block_size, int64_t ratio, int64_t offset, int64_t first,
            int64_t last, int64_t compressed_row_bytes, bool decode_window, int64_t split_coordinates,
            std::optional<torch::Tensor> rope_table, std::optional<torch::Tensor> status, int64_t layer) {
  require(query.scalar_type() == torch::kFloat16 && query.is_contiguous() && query.dim() == 3 &&
              query.size(1) == kHeads && query.size(2) == kDim,
          "query must be FP16 [N, 8, 512]");
  require(out.sizes() == query.sizes() && out.scalar_type() == torch::kFloat16 && out.is_contiguous(),
          "out must match query");
  const bool rotor = ring.scalar_type() == torch::kUInt8;
  const int window_width = rotor ? kRotorRow : kDim;
  require((rotor || ring.scalar_type() == torch::kFloat16) && ring.is_contiguous() && ring.dim() == 3 &&
              ring.size(0) > 0 && ring.size(0) <= std::numeric_limits<int>::max() &&
              ring.size(1) == kRing && ring.size(2) == window_width,
          "ring must be FP16 [S + 1, 128, 512] or RotorQuant uint8 [S + 1, 128, 272]");
  require(values.scalar_type() == ring.scalar_type() && values.is_contiguous() && values.dim() == 2 &&
              values.size(0) == query.size(0) && values.size(1) == window_width,
          "values must match the window-ring format");
  require(reinterpret_cast<uintptr_t>(values.data_ptr()) % 16 == 0 &&
              reinterpret_cast<uintptr_t>(ring.data_ptr()) % 16 == 0 &&
              reinterpret_cast<uintptr_t>(query.data_ptr()) % 16 == 0,
          "16-byte aligned query / values / ring");
  if (rotor)
    require(reinterpret_cast<uintptr_t>(out.data_ptr()) % 4 == 0, "4-byte aligned RotorQuant output");
  require(positions.scalar_type() == torch::kInt64 && valid.scalar_type() == torch::kBool &&
              token_req.scalar_type() == torch::kInt32 && qsl.scalar_type() == torch::kInt32 &&
              req_slot.scalar_type() == torch::kInt32 && positions.is_contiguous() && valid.is_contiguous() &&
              token_req.is_contiguous() && qsl.is_contiguous() && req_slot.is_contiguous(),
          "contiguous index tensors (int64 positions, bool valid, int32 token_req/qsl/req_slot)");
  require(positions.numel() >= query.size(0) && valid.numel() >= query.size(0) &&
              token_req.numel() >= query.size(0),
          "per-token index tensors cover the query rows");
  if (rotor)
    require(qsl.numel() >= 1 && req_slot.numel() >= qsl.numel() - 1,
            "request indexing must cover every request");
  require(sink.scalar_type() == torch::kFloat32 && sink.is_contiguous() && sink.numel() == kHeads,
          "sink FP32 [8]");
  require(0 <= first && first <= last && last <= query.size(0) && last <= std::numeric_limits<int>::max(),
          "token range");
  const auto device = query.device();
  for (const torch::Tensor* t : {&out, &ring, &values, &qsl, &req_slot, &positions, &valid, &token_req, &sink})
    require(t->device() == device, "every tensor on the query's device");
  Args a{};
  a.query = reinterpret_cast<const half*>(query.data_ptr());
  a.ring = ring.data_ptr();
  a.values = values.data_ptr();
  a.qsl = qsl.data_ptr<int32_t>();
  a.req_slot = req_slot.data_ptr<int32_t>();
  a.positions = positions.data_ptr<int64_t>();
  a.valid = reinterpret_cast<const uint8_t*>(valid.data_ptr());
  a.token_req = token_req.data_ptr<int32_t>();
  a.sink = sink.data_ptr<float>();
  a.out = reinterpret_cast<half*>(out.data_ptr());
  a.slots = int(ring.size(0) - 1);
  a.first = int(first);
  a.scale = float(scale);
  a.requests = qsl.numel() - 1;
  require(cache.has_value() == topk.has_value() && table.has_value() == topk.has_value(),
          "compressed keys need cache, table and topk together");
  require(compressed_row_bytes == (topk ? (rotor ? kRotorRow : kLegacyRow) : 0),
          "compressed row format must match the window-ring mode");
  if (topk.has_value()) {
    require(block_size > 0 && block_size <= std::numeric_limits<int>::max() && ratio > 0 &&
                ratio <= block_size && block_size % ratio == 0 && offset >= 0 &&
                offset <= std::numeric_limits<int>::max(),
            "page geometry");
    a.block_size = int(block_size);
    a.ratio = int(ratio);
    a.offset = int(offset);
    require(topk->scalar_type() == torch::kInt32 && topk->is_contiguous() && topk->dim() == 2 &&
                topk->size(0) >= query.size(0) && topk->size(1) == 512 && topk->device() == device,
            "topk must be int32 [N, 512]");
    require(cache->scalar_type() == torch::kUInt8 && cache->is_contiguous() && cache->dim() == 2 &&
                cache->device() == device && reinterpret_cast<uintptr_t>(cache->data_ptr()) % 8 == 0 &&
                offset % 8 == 0,
            "cache must be 8-byte aligned uint8 pages [P, page_bytes]");
    require(table->scalar_type() == torch::kInt32 && table->dim() == 2 && table->stride(1) == 1 &&
                table->device() == device,
            "table int32 [R, pages]");
    a.cache = cache->data_ptr<uint8_t>();
    a.page_bytes = cache->size(1);
    require(a.page_bytes % 8 == 0 && offset + (block_size / ratio) * compressed_row_bytes <= a.page_bytes,
            "page geometry");
    if (rotor)
      require(table->size(0) >= a.requests, "page table must cover every request");
    a.pages = cache->size(0);
    a.table = table->data_ptr<int32_t>();
    a.table_stride = table->stride(0);
    a.table_columns = table->size(1);
    a.topk = topk->data_ptr<int32_t>();
    a.topk_count = 512;
  }
  if (decode_window) {
    require(rotor && qsl.numel() == 2 && first == 0 && last == query.size(0) &&
                last >= kCurrentMin && last <= kCurrentMax,
            "decoded current window requires a whole 1024 to 8192 row single-request H64 step");
    for (const torch::Tensor* input : {&query, &ring, &values, &qsl, &req_slot, &positions, &valid, &token_req, &sink})
      at::assert_no_overlap(out, *input);
    at::assert_no_overlap(values, ring);
    if (topk) {
      at::assert_no_overlap(out, *cache);
      at::assert_no_overlap(out, *table);
      at::assert_no_overlap(out, *topk);
    }
  }
  require(split_coordinates == 0 || split_coordinates == 32 || split_coordinates == 64,
          "the split attention takes 32 or 64 output coordinates per CTA (0: one CTA per token)");
  if (split_coordinates) {
    require(rotor && !decode_window, "the split attention reads RotorQuant rows");
    const auto log2_of = [](int64_t v) {
      int n = 0;
      while ((int64_t{1} << n) < v) ++n;
      require((int64_t{1} << n) == v, "the split attention needs power-of-two page rows and ratio");
      return n;
    };
    a.ratio_log = topk ? log2_of(ratio) : 0;
    a.rows_log = topk ? log2_of(block_size / ratio) : 0;
  }
  Turn turn;
  if (rope_table) {
    require(split_coordinates == 64 && status.has_value(), "the output chain runs in the 64-coordinate split kernel");
    require(rope_table->scalar_type() == torch::kFloat32 && rope_table->is_contiguous() && rope_table->dim() == 2 &&
                rope_table->size(0) >= 2 && rope_table->size(1) == 64 && rope_table->device() == device,
            "rope table FP32 [length + 1, 64]");
    require(status->scalar_type() == torch::kInt32 && status->is_contiguous() && status->numel() == 2 &&
                status->device() == device,
            "status int32 [2]");
    turn = {rope_table->data_ptr<float>(), rope_table->size(0) - 1, status->data_ptr<int>(), int(layer)};
  }
  if (last == first) return;
  const c10::cuda::CUDAGuard guard(device);
  const int tokens = int(last - first);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (split_coordinates) {
    // Both launches are enqueued before the current-stream scratch is released.
    auto work = torch::empty({split_bytes(topk.has_value(), tokens)}, values.options().dtype(torch::kUInt8));
    C10_CUDA_CHECK(split_launch(a, work.data_ptr<uint8_t>(), tokens, split_coordinates == 64, turn, stream));
  } else if (decode_window) {
    auto decoded = torch::empty({tokens, kDim}, values.options().dtype(torch::kFloat16));
    C10_CUDA_CHECK(decode_current_launch(values.data_ptr<uint8_t>(), reinterpret_cast<uint32_t*>(decoded.data_ptr()),
                                         tokens, stream));
    a.decoded = reinterpret_cast<const half*>(decoded.data_ptr());
    // Both consumers are enqueued before the current-stream scratch is released.
    C10_CUDA_CHECK(attend_launch(a, rotor, true, tokens, stream));
  } else {
    C10_CUDA_CHECK(attend_launch(a, rotor, false, tokens, stream));
  }
}

}  // namespace
}  // namespace ds41_sparse_attention

void ds41_sparse_attend(torch::Tensor out, torch::Tensor query, torch::Tensor ring, torch::Tensor values,
                        torch::Tensor qsl, torch::Tensor req_slot, std::optional<torch::Tensor> cache,
                        std::optional<torch::Tensor> table, torch::Tensor positions, torch::Tensor valid,
                        torch::Tensor token_req, std::optional<torch::Tensor> topk, torch::Tensor sink,
                        double scale, int64_t block_size, int64_t ratio, int64_t offset, int64_t first,
                        int64_t last, int64_t compressed_row_bytes, bool decode_window, int64_t split_coordinates,
                        std::optional<torch::Tensor> rope_table, std::optional<torch::Tensor> status, int64_t layer) {
  ds41_sparse_attention::attend(out, query, ring, values, qsl, req_slot, cache, table, positions, valid, token_req,
                                topk, sink, scale, block_size, ratio, offset, first, last, compressed_row_bytes,
                                decode_window, split_coordinates, rope_table, status, layer);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("attend", &ds41_sparse_attend); }
