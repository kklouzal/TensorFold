// SPDX-License-Identifier: Apache-2.0
// Tensor checks and stream for ds41_reject.cu.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include "ds41_reject_launch.h"

namespace {
using namespace ds41_reject;
using at::Tensor;

template <typename T>
T* data(const Tensor& t, const torch::Device& device, at::ScalarType type, at::IntArrayRef shape, const char* name) {
  TORCH_CHECK(t.device() == device && t.scalar_type() == type && t.is_contiguous() && t.sizes() == shape,
              "DSpark rejection: ", name, " must be contiguous ", type, " ", shape, " on one CUDA device");
  return static_cast<T*>(t.data_ptr());
}

using Rows = std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor, Tensor>;  // lanes, first rows, positions, noise, flags, drafts

Args common(const Tensor& logits, const Tensor& scores, const Rows& frame, Tensor found, Tensor arrived, int64_t first_id) {
  TORCH_CHECK(logits.is_cuda() && logits.dim() == 2 && scores.dim() == 2, "DSpark rejection: CUDA logits [rows, width]");
  const auto device = logits.device();
  const auto& [token_req, first, positions, noise, flags, drafts] = frame;
  const int64_t rows = logits.size(0), width = logits.size(1), lanes = flags.numel();
  TORCH_CHECK(drafts.dim() == 2 && drafts.size(1) >= 1 && drafts.size(1) < kMaxBlock && lanes >= 1 && lanes <= kMaxLanes &&
                  rows >= lanes && rows <= lanes * (drafts.size(1) + 1), "DSpark rejection: the frame's rows");
  TORCH_CHECK(scores.size(0) % lanes == 0 && scores.size(0) >= lanes && first_id >= 0 && first_id + width <= 1 << 24,
              "DSpark rejection: the drafter's rows and this rank's tokens");
  Args a{};
  a.logits = data<const float>(logits, device, at::kFloat, {rows, width}, "logits");
  a.scores = data<const float>(scores, device, at::kFloat, {scores.size(0), width}, "the drafter's scores");
  a.token_req = data<const int>(token_req, device, at::kInt, {rows}, "the rows' lanes");
  a.first = data<const int>(first, device, at::kInt, {lanes + 1}, "the lanes' first rows");
  a.positions = data<const int64_t>(positions, device, at::kLong, {rows}, "positions");
  a.noise = data<const int64_t>(noise, device, at::kLong, {2, lanes}, "the lanes' noise");
  a.flags = data<const int64_t>(flags, device, at::kLong, {lanes}, "the lanes' flags");
  a.drafts = data<const int64_t>(drafts, device, at::kLong, {lanes, drafts.size(1)}, "the verified drafts");
  TORCH_CHECK(arrived.dim() == 1 && arrived.size(0) >= rows, "DSpark rejection: a counter a row");
  a.arrived = data<int>(arrived, device, at::kInt, {arrived.size(0)}, "the counters");
  a.found = data<double>(found, device, at::kDouble, {arrived.size(0) * kParts * 2}, "the parts' results");
  a.rows = static_cast<int>(rows);
  a.lanes = static_cast<int>(lanes);
  a.block = static_cast<int>(drafts.size(1) + 1);
  a.width = static_cast<int>(width);
  a.first_id = static_cast<int>(first_id);
  a.head = static_cast<int>(scores.size(0) / lanes);
  return a;
}
cudaStream_t stream_of(const Tensor& t) { return c10::cuda::getCurrentCUDAStream(t.device().index()).stream(); }

void run_terms(const Tensor& logits, const Tensor& scores, const Rows& frame, Tensor found, Tensor arrived, int64_t first_id,
               Tensor out) {
  Args a = common(logits, scores, frame, found, arrived, first_id);
  const c10::cuda::CUDAGuard guard(logits.device());
  a.terms = data<double>(out, logits.device(), at::kDouble, {a.rows, kTerms}, "the terms");
  C10_CUDA_CHECK(terms(a, stream_of(logits)));
}
void run_draw(const Tensor& logits, const Tensor& scores, const Rows& frame, Tensor found, Tensor arrived, int64_t first_id,
              const Tensor& gathered, Tensor packet) {
  Args a = common(logits, scores, frame, found, arrived, first_id);
  const c10::cuda::CUDAGuard guard(logits.device());
  TORCH_CHECK(gathered.dim() == 3 && gathered.size(0) >= 1 && gathered.size(0) <= kMaxWorld, "DSpark rejection: the ranks' terms");
  a.gathered = data<const double>(gathered, logits.device(), at::kDouble, {gathered.size(0), a.rows, kTerms}, "the ranks' terms");
  a.world = static_cast<int>(gathered.size(0));
  a.packet = data<float>(packet, logits.device(), at::kFloat, {(2 * a.lanes * a.block + 1) * kPacketWords}, "the packet");
  C10_CUDA_CHECK(draw(a, stream_of(logits)));
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("terms", &run_terms);
  m.def("draw", &run_draw);
  m.attr("PARTS") = kParts;
}
