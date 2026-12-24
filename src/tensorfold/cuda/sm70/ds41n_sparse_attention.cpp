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

#include "ds41_meeting.h"
#include "ds41n_sparse_attention_args.h"

namespace ds41_sparse_attention {
namespace {

void attend(torch::Tensor out, torch::Tensor query, torch::Tensor ring, torch::Tensor values,
            torch::Tensor qsl, torch::Tensor req_slot, std::optional<torch::Tensor> cache,
            std::optional<torch::Tensor> table, torch::Tensor positions, torch::Tensor valid,
            torch::Tensor token_req, std::optional<torch::Tensor> topk, torch::Tensor sink,
            double scale, int64_t block_size, int64_t ratio, int64_t offset, int64_t first,
            int64_t last, int64_t compressed_row_bytes, bool decode_window, std::optional<torch::Tensor> signals,
            std::optional<torch::Tensor> rope, std::optional<torch::Tensor> status, int64_t layer,
            std::optional<torch::Tensor> places, bool placed) {
  require(out.sizes() == query.sizes() && out.scalar_type() == torch::kFloat16 && out.is_contiguous() &&
              out.device() == query.device() && reinterpret_cast<uintptr_t>(out.data_ptr()) % 4 == 0,
          "out must match query");
  Args a = operands(query, ring, values, qsl, req_slot, cache, table, positions, valid, token_req, topk, sink, scale,
                    block_size, ratio, offset, first, last, compressed_row_bytes);
  a.out = reinterpret_cast<half*>(out.data_ptr());
  const auto device = query.device();
  const bool rotor = ring.scalar_type() == torch::kUInt8;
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
  if (signals) {
    require(rotor && !decode_window, "the split attention reads RotorQuant rows");
    require(signals->scalar_type() == torch::kInt32 && signals->is_contiguous() && signals->dim() == 2 &&
                signals->size(0) >= query.size(0) && signals->size(1) == kSignals && signals->device() == device,
            "signals must be int32 [N, 16]");
    ds41_meeting::require_together(device.index(), kTogether, kValueThreads, kSplitRegisters, kSplitShared);
    split_geometry(a, places, placed, query);
  }
  Turn turn;
  if (rope) {
    require(signals && status.has_value(), "the output chain runs in the split launch");
    turn = output_chain(*rope, query.size(0), *status, layer, device);
  }
  if (last == first) return;
  const c10::cuda::CUDAGuard guard(device);
  const int tokens = int(last - first);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (signals) {
    // The launch is enqueued before the current-stream scratch is released.
    auto work = torch::empty({split_bytes(topk.has_value(), tokens)}, values.options().dtype(torch::kUInt8));
    C10_CUDA_CHECK(split_launch(a, work.data_ptr<uint8_t>(), reinterpret_cast<uint32_t*>(signals->data_ptr<int32_t>()), tokens, turn,
                                stream));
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
                        int64_t last, int64_t compressed_row_bytes, bool decode_window, std::optional<torch::Tensor> signals,
                        std::optional<torch::Tensor> rope, std::optional<torch::Tensor> status, int64_t layer,
                        std::optional<torch::Tensor> places, bool placed) {
  ds41_sparse_attention::attend(out, query, ring, values, qsl, req_slot, cache, table, positions, valid, token_req,
                                topk, sink, scale, block_size, ratio, offset, first, last, compressed_row_bytes,
                                decode_window, signals, rope, status, layer, places, placed);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("attend", &ds41_sparse_attend); }
