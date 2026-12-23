// SPDX-License-Identifier: Apache-2.0
// Tensor checks and stream for ds41_attend_rows.cu.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "../small_gather_launch.h"
#include "ds41_attend_rows_launch.h"
#include "ds41_meeting.h"
#include "ds41_sparse_attention_args.h"

namespace {
using namespace ds41_attend_rows;
using at::Tensor;
using Planes = std::tuple<Tensor, Tensor, Tensor, int64_t>;  // codes, high, scale, format

ds41_dense::Segment planes(const Planes& from, int64_t tiles, int64_t groups, int64_t n, c10::Device device) {
  const auto& [codes, high, scale, fmt] = from;
  const auto bytes = [&](const Tensor& t, int64_t size, const char* name) {
    TORCH_CHECK(t.device() == device && t.is_contiguous() && t.nbytes() == static_cast<size_t>(size) &&
                    reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, "attention rows: a ", name, " plane");
    return size ? t.data_ptr() : nullptr;
  };
  TORCH_CHECK(fmt == ds41_dense::kQ5K || fmt == ds41_dense::kQ8, "attention rows: Q5_K or Q8_0 planes");
  const bool q5 = fmt == ds41_dense::kQ5K;
  const int64_t lanes = tiles * groups * 32;
  ds41_dense::Segment to{};
  to.codes = bytes(codes, lanes * 4 * 16 * (q5 ? 1 : 2), "code");
  to.high = bytes(high, q5 ? lanes * 16 : 0, "high");
  to.scale = bytes(scale, lanes * (q5 ? 16 : 8), "scale");
  to.n = static_cast<int>(n);
  to.fmt = static_cast<int>(fmt);
  return to;
}

void run(const std::optional<Tensor>& out, const std::optional<std::string>& sum, const Tensor& query, const Tensor& ring, const Tensor& values, const Tensor& qsl,
         const Tensor& req_slot, const std::optional<Tensor>& cache, const std::optional<Tensor>& table,
         const Tensor& positions, const Tensor& valid, const Tensor& token_req, const std::optional<Tensor>& topk,
         const Tensor& sink, double scale, int64_t block_size, int64_t ratio, int64_t offset, int64_t compressed_row_bytes,
         const Tensor& rope, const Tensor& status, int64_t layer, const Planes& wo_a, const Planes& wo_b,
         Tensor meeting) {
  TORCH_CHECK(query.is_cuda() && query.dim() == 3, "attention rows: CUDA operands");
  const auto device = query.device();
  const c10::cuda::CUDAGuard guard(device);
  const int64_t tokens = query.size(0);
  TORCH_CHECK(tokens >= 1 && tokens <= kMaxTokens, "attention rows: 1..", kMaxTokens, " tokens");
  TORCH_CHECK(ring.scalar_type() == at::kByte, "attention rows: RotorQuant rings");
  tensorfold::small_gather::Hier128Params call{};
  if (sum) {
    call = tensorfold::small_gather::ahead_call(*sum, tokens, kHidden);
    TORCH_CHECK(!out && call.state, "attention rows: the sum must be of [", tokens, ", ", kHidden, "] partials sent ahead");
  } else {
    TORCH_CHECK(out && out->device() == device && out->scalar_type() == at::kFloat && out->is_contiguous() && out->dim() == 2 &&
                    out->size(0) == tokens && out->size(1) == kHidden, "attention rows: out is FP32 [T, ", kHidden, "]");
  }
  int mt = static_cast<int>((tokens + 7) / 8);
  if (mt == 5 || mt == 7) ++mt;
  Args a = ds41_sparse_attention::operands(query, ring, values, qsl, req_slot, cache, table, positions, valid, token_req,
                                           topk, sink, scale, block_size, ratio, offset, 0, tokens, compressed_row_bytes);
  ds41_sparse_attention::split_geometry(a);
  const Turn turn = ds41_sparse_attention::output_chain(rope, tokens, status, layer, device);
  const auto first = planes(wo_a, kLatentTiles, kLatentChunks, kLatent, device);
  const auto second = planes(wo_b, kHiddenTiles, kHiddenChunks, kHidden, device);
  ds41_meeting::require_together(device.index(), kBlocks, kThreads, kRegisters, shared_bytes(mt));
  // The launch is enqueued before the current-stream scratch is released.
  const auto work = at::empty({work_bytes(topk ? kKeys : kWindow, tokens, mt)}, values.options().dtype(at::kByte));
  ds41_dense::Rows outcome = ds41_dense::Rows::kUnsupported;
  const cudaError_t error = launch(a, turn, work.data_ptr(), first, second, out ? out->data_ptr<float>() : nullptr, call,
                                   ds41_meeting::counter(meeting, device), static_cast<int>(tokens), mt,
                                   at::cuda::getCurrentCUDAStream(device.index()), outcome);
  TORCH_CHECK(outcome == ds41_dense::Rows::kLaunched, "attention rows: no instance of ", mt, " row tiles");
  C10_CUDA_CHECK(error);
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("run", &run); }
