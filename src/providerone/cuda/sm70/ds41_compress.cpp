// SPDX-License-Identifier: Apache-2.0
// Tensor checks and stream for ds41_compress.cu.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cmath>
#include <cstring>
#include <string>

#include "ds41_compress_launch.h"
#include "ds41_meeting.h"

namespace {
using namespace ds41_compress;
using at::Tensor;

template <typename T>
T* data(const Tensor& t, const torch::Device& device, at::ScalarType type, at::IntArrayRef shape, const char* name) {
  TORCH_CHECK(t.device() == device && t.scalar_type() == type && t.is_contiguous() && t.sizes() == shape,
              "compressed rows: ", name, " must be contiguous ", type, " ", shape, " on one CUDA device");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % sizeof(T) == 0, "compressed rows: alignment of ", name);
  return static_cast<T*>(t.data_ptr());
}

void aligned(const void* p, const char* name) {
  TORCH_CHECK(reinterpret_cast<uintptr_t>(p) % 16 == 0, "compressed rows: ", name, " must be 16-byte aligned");
}

using Projections = std::tuple<Tensor, int64_t, int64_t>;          // this rank's shares, the values' and the scores' shift
using Norms = std::tuple<Tensor, double, Tensor, Tensor, double>;  // latent weight, eps, key projection, key weight, eps
using Rows = std::tuple<Tensor, Tensor, Tensor, Tensor>;           // positions, valid, token_req, RoPE table
using Pages = std::tuple<Tensor, Tensor, int64_t, int64_t, int64_t>;  // cache, table, page tokens, latent and key offsets
using State = std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor, bool>;  // first tokens, slots, partial, committed, error, commit
using Kept = std::tuple<Tensor, Tensor>;                            // the slots' partials after each count, positions

void run(const Tensor& x, const Projections& projections, const Norms& norms, const Rows& rows, const Pages& pages,
         const std::optional<State>& state, const std::optional<Kept>& kept, const std::optional<Tensor>& projected,
         Tensor work, Tensor meeting, Tensor status, int64_t layer, const std::string& call) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2, "compressed rows: CUDA operands");
  const auto device = x.device();
  const c10::cuda::CUDAGuard guard(device);
  const int64_t tokens = x.size(0);
  TORCH_CHECK(tokens >= 1 && tokens <= kMaxTokens, "compressed rows: 1..", kMaxTokens, " tokens");
  int mt = static_cast<int>((tokens + 7) / 8);
  if (mt == 5 || mt == 7) ++mt;
  Args a{};
  TORCH_CHECK(x.scalar_type() == at::kHalf && x.size(1) == kHidden && x.stride(1) == 1 && x.stride(0) % 8 == 0,
              "compressed rows: the input must be FP16 [T, ", kHidden, "] rows");
  a.rows = static_cast<const __half*>(x.data_ptr());
  aligned(a.rows, "the input");
  a.stride = x.stride(0);

  TORCH_CHECK(call.size() == sizeof(a.call), "compressed rows: the mailbox's parameters");
  std::memcpy(&a.call, call.data(), sizeof(a.call));
  TORCH_CHECK(a.call.slot >= ds41_shares::kLines && a.call.members >= 1 && kShares % a.call.members == 0 && a.call.member >= 0 &&
                  a.call.member < a.call.members, "compressed rows: a mailbox of ", ds41_shares::kLines,
              " lines a parity for 1, 2 or 4 ranks");
  a.share_log = a.call.members == 4 ? 0 : a.call.members == 2 ? 1 : 2;
  a.first_share = a.call.member << a.share_log;

  const auto& [weights, value_shift, score_shift] = projections;
  TORCH_CHECK(weights.dim() == 6, "compressed rows: the projections' shares");
  const int ratio = static_cast<int>(weights.size(1) / kShareTiles);
  a.weights = data<const __half>(weights, device, at::kHalf, {int64_t(1) << a.share_log, int64_t(ratio) * kShareTiles, kMatrixSteps, 4, 32, 8},
                                 "the projections' shares");
  aligned(a.weights, "the projections' shares");
  for (int i = 0; i < 2; ++i) {
    const int shift = static_cast<int>(i ? score_shift : value_shift);
    TORCH_CHECK(shift >= -100 && shift <= 100 && (ratio == 2 || shift == 0), "compressed rows: a projection's shift");
    a.drop[i] = std::ldexp(1.f, -shift);
  }
  const auto& [latent_norm, latent_eps, key_weight, key_norm, key_eps] = norms;
  a.latent_norm = data<const float>(latent_norm, device, at::kFloat, {kLatent}, "the latent's RMS weight");
  a.key_weight = data<const __half>(key_weight, device, at::kHalf, {kKey, kLatent}, "the key projection");
  aligned(a.key_weight, "the key projection");
  a.key_norm = data<const float>(key_norm, device, at::kFloat, {kKey}, "the key's RMS weight");
  a.latent_eps = static_cast<float>(latent_eps);
  a.key_eps = static_cast<float>(key_eps);

  const auto& [positions, valid, token_req, table] = rows;
  a.positions = data<const int64_t>(positions, device, at::kLong, {tokens}, "positions");
  a.valid = data<const bool>(valid, device, at::kBool, {tokens}, "valid");
  TORCH_CHECK(token_req.dim() == 1 && token_req.size(0) >= tokens, "compressed rows: a request per token");
  a.token_req = data<const int>(token_req, device, at::kInt, {token_req.size(0)}, "token_req");
  TORCH_CHECK(table.dim() == 2 && table.size(0) >= 2, "compressed rows: the RoPE table");
  a.table = data<const float>(table, device, at::kFloat, {table.size(0), 64}, "the RoPE table");
  a.length = table.size(0) - 1;

  const auto& [cache, page_table, page_tokens, latent_offset, key_offset] = pages;
  TORCH_CHECK(cache.device() == device && cache.scalar_type() == at::kByte && cache.dim() >= 2 && cache.is_contiguous(),
              "compressed rows: UINT8 pages");
  a.cache = cache.data_ptr<uint8_t>();
  a.page = c10::multiply_integers(cache.sizes().slice(1));
  TORCH_CHECK(page_tokens >= ratio && page_tokens % ratio == 0 && latent_offset >= 0 && key_offset >= 0 &&
                  latent_offset + page_tokens / ratio * kLatentRow <= a.page && key_offset + page_tokens / ratio * kKeyRow <= a.page &&
                  a.page % 2 == 0 && latent_offset % 2 == 0 && reinterpret_cast<uintptr_t>(a.cache) % 2 == 0,
              "compressed rows: the pages' layout");
  a.page_tokens = page_tokens;
  a.latent_offset = latent_offset;
  a.key_offset = key_offset;
  TORCH_CHECK(page_table.device() == device && page_table.scalar_type() == at::kInt && page_table.dim() == 2 &&
                  page_table.stride(1) == 1, "compressed rows: the page table");
  a.pages = page_table.data_ptr<int>();
  a.pages_stride = page_table.stride(0);

  TORCH_CHECK(state.has_value() == (ratio == 2) && (state || !kept) && (state || !projected),
              "compressed rows: only ratio 2 has requests' state");
  if (state) {
    const auto& [first_token, slot, partial, committed, error, commit] = *state;
    TORCH_CHECK(first_token.dim() == 1 && slot.dim() == 1 && committed.dim() == 1 && committed.size(0) >= 2,
                "compressed rows: the requests' state");
    a.first_token = data<const int>(first_token, device, at::kInt, {first_token.size(0)}, "the requests' first tokens");
    a.slot = data<const int>(slot, device, at::kInt, {slot.size(0)}, "the requests' slots");
    const int64_t slots = committed.size(0);
    a.slots = static_cast<int>(slots - 1);
    a.partial = data<float>(partial, device, at::kFloat, {slots, 2, kLatent}, "the slots' partial groups");
    a.committed = data<int64_t>(committed, device, at::kLong, {slots}, "the slots' positions");
    a.error = data<int>(error, device, at::kInt, {1}, "the slots' error word");
    a.commit = commit;
    if (kept) {
      const auto& [open, at] = *kept;
      TORCH_CHECK(!commit && at.dim() == 2 && at.size(1) >= 3, "compressed rows: kept rows of a frame that commits later");
      a.kept_rows = static_cast<int>(at.size(1));
      a.kept = data<float>(open, device, at::kFloat, {slots, at.size(1), 2, kLatent}, "the kept partial groups");
      a.kept_positions = data<int64_t>(at, device, at::kLong, {slots, at.size(1)}, "the kept positions");
    }
    if (projected) a.projected = data<float>(*projected, device, at::kFloat, {2, tokens, kLatent}, "the projected rows");
  }
  TORCH_CHECK(work.device() == device && work.scalar_type() == at::kFloat && work.is_contiguous() &&
                  work.numel() >= work_floats(mt), "compressed rows: workspace too small");
  a.work = work.data_ptr<float>();
  aligned(a.work, "the workspace");
  a.meeting = ds41_meeting::counter(meeting, device);
  a.status = data<int>(status, device, at::kInt, {2}, "status");
  a.tokens = static_cast<int>(tokens);
  a.layer = static_cast<int>(layer);
  ds41_meeting::require_together(device.index(), kBlocks, kThreads, kRegisters, shared_bytes(ratio, mt));
  bool launched = false;
  const cudaError_t error = launch(a, ratio, mt, at::cuda::getCurrentCUDAStream(device.index()), &launched);
  TORCH_CHECK(launched, "compressed rows: no instance of ", mt, " row tiles");
  C10_CUDA_CHECK(error);
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("work_floats", &work_floats);
  m.def("run", &run);
}
