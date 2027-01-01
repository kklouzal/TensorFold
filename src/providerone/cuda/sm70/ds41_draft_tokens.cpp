// SPDX-License-Identifier: Apache-2.0
// Tensor checks and stream for ds41_draft_tokens.cu.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cmath>

#include "ds41_draft_tokens_launch.h"
#include "ds41_meeting.h"

namespace {
using namespace ds41_draft_tokens;
using at::Tensor;

template <typename T>
T* data(const Tensor& t, const torch::Device& device, at::ScalarType type, at::IntArrayRef shape, const char* name) {
  TORCH_CHECK(t.device() == device && t.scalar_type() == type && t.is_contiguous() && t.sizes() == shape,
              "draft tokens: ", name, " must be contiguous ", type, " ", shape, " on one CUDA device");
  TORCH_CHECK(sizeof(T) != 2 || reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, "draft tokens: ", name, " alignment");
  return static_cast<T*>(t.data_ptr());
}

// boxes, abort: the communicator's line mailboxes and abort flag (SmallGather::lines_boxes, abort_flag).
void draft(const Tensor& base, const Tensor& weight, const Tensor& embed, const Tensor& anchors,
           const std::optional<Tensor>& seeds, const std::optional<Tensor>& inverse, const std::optional<Tensor>& positions,
           Tensor tokens, const std::optional<Tensor>& residual, const std::optional<Tensor>& pre, const std::optional<Tensor>& sums,
           const std::optional<Tensor>& confidence, std::optional<Tensor> confidences, Tensor scratch, Tensor words,
           const std::vector<int64_t>& boxes, int64_t abort, int64_t first, int64_t rank,
           std::optional<Tensor> scores, std::optional<Tensor> steady, const std::optional<Tensor>& flags,
           double sharpen, const std::optional<Tensor>& slots, const std::optional<Tensor>& copies, double bonus) {
  TORCH_CHECK(base.is_cuda() && tokens.dim() == 2, "draft tokens: CUDA operands and tokens [B, steps]");
  const auto device = base.device();
  const c10::cuda::CUDAGuard guard(device);
  const int64_t requests = tokens.size(0), steps = tokens.size(1), world = static_cast<int64_t>(boxes.size());
  TORCH_CHECK(requests >= 1 && requests <= kMaxRequests && steps >= 1 && steps <= kBlock, "draft tokens: 1..",
              kMaxRequests, " requests and 1..", kBlock, " steps");
  TORCH_CHECK(world >= 4 && world <= kMaxWorld && world % 2 == 0 && rank >= 0 && rank < world && abort,
              "draft tokens: a connected line mailbox of 4, 6 or 8 ranks");
  TORCH_CHECK(base.scalar_type() == at::kFloat && base.dim() == 2 && base.size(0) == requests * kBlock &&
                  base.size(1) == kVocab && base.stride(1) == 1, "draft tokens: base must be FP32 [5 B, ", kVocab, "]");
  TORCH_CHECK(tokens.device() == device && tokens.scalar_type() == at::kLong && (steps == 1 || tokens.stride(1) == 1),
              "draft tokens: tokens must be INT64 [B, steps] with contiguous rows");
  TORCH_CHECK(embed.dim() == 2 && first >= 0 && first + kVocab <= embed.size(0) && embed.size(0) <= 1 << 24,
              "draft tokens: this rank's rows");
  Args a{};
  a.base = base.data_ptr<float>();
  a.base_stride = base.stride(0);
  a.weight = data<const uint16_t>(weight, device, at::kShort, {kVocab, kRank}, "weight");
  a.embed = data<const uint16_t>(embed, device, at::kShort, {embed.size(0), kRank}, "embed");
  a.anchors = data<const int64_t>(anchors, device, at::kLong, {requests}, "anchors");
  TORCH_CHECK(seeds.has_value() == inverse.has_value() && seeds.has_value() == positions.has_value(),
              "draft tokens: seeds, inverse temperatures and positions come together");
  if (seeds) {
    a.seeds = data<const int64_t>(*seeds, device, at::kLong, {requests}, "seeds");
    a.inverse = data<const double>(*inverse, device, at::kDouble, {requests}, "inverse temperatures");
    a.positions = data<const int64_t>(*positions, device, at::kLong, {requests}, "positions");
  }
  a.tokens = tokens.data_ptr<int64_t>();
  a.token_stride = tokens.stride(0);
  TORCH_CHECK(residual.has_value() == pre.has_value() && !(residual && sums) &&
                  (residual || sums) == confidence.has_value() && confidence.has_value() == confidences.has_value(),
              "draft tokens: the confidence operands come together, the residual with its weights or the sums");
  if (residual) {
    a.residual = data<const float>(*residual, device, at::kFloat, {requests * kBlock, kStreams, kHidden}, "residual");
    a.pre = data<const float>(*pre, device, at::kFloat, {requests * kBlock, kStreams}, "pre");
  }
  if (sums) a.sums = data<const float>(*sums, device, at::kFloat, {requests * kBlock, kSums}, "sums");
  if (confidence) {
    a.confidence = data<const float>(*confidence, device, at::kFloat, {1, kHidden + kRank}, "confidence weights");
    a.confidences = data<float>(*confidences, device, at::kFloat, {requests, steps}, "confidences");
  }
  if (scores) a.scores = data<float>(*scores, device, at::kFloat, {requests * kBlock, kVocab}, "scores");
  if (flags) {
    TORCH_CHECK(seeds.has_value(), "draft tokens: flags are of sampled requests");
    a.flags = data<const int64_t>(*flags, device, at::kLong, {requests}, "flags");
  }
  TORCH_CHECK(sharpen > 0. && std::isfinite(sharpen) && std::isfinite(bonus) && slots.has_value() == copies.has_value(),
              "draft tokens: a positive factor, a finite bonus, and slots with copies");
  a.sharpen = static_cast<float>(sharpen);
  if (copies) {
    TORCH_CHECK(flags.has_value() && copies->dim() == 2 && copies->size(1) >= 2, "draft tokens: copies are of flagged requests");
    a.slots = data<const int64_t>(*slots, device, at::kLong, {requests}, "slots");
    a.copies = data<const int64_t>(*copies, device, at::kLong, {copies->size(0), copies->size(1)}, "copies");
    a.copies_stride = copies->size(1);
    a.bonus = static_cast<float>(bonus);
  }
  if (steady) {
    TORCH_CHECK(confidence.has_value(), "draft tokens: steady confidences are confidences");
    a.steady = data<float>(*steady, device, at::kFloat, {requests, steps}, "steady confidences");
  }
  a.best = data<float>(scratch, device, at::kFloat, {kScratchFloats}, "scratch");
  a.words = data<int>(words, device, at::kInt, {kWords}, "words");
  for (int64_t r = 0; r < world; ++r) a.box[r] = reinterpret_cast<uint4*>(boxes[r]);
  TORCH_CHECK(a.box[rank], "draft tokens: this rank's mailbox");
  a.abort = reinterpret_cast<const volatile int*>(abort);
  a.first = first;
  a.requests = static_cast<int>(requests);
  a.steps = static_cast<int>(steps);
  a.rank = static_cast<int>(rank);
  a.world = static_cast<int>(world);
  ds41_meeting::require_together(device.index(), kBlocks, kThreads, kRegisters, kSharedBytes);
  C10_CUDA_CHECK(launch(a, at::cuda::getCurrentCUDAStream(device.index())));
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.attr("MAILBOX_LINES") = kMailboxLines;
  m.attr("SCRATCH") = kScratchFloats;
  m.attr("WORDS") = kWords;
  m.attr("VOCAB") = kVocab;
  m.def("draft", &draft);
}
