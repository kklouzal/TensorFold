// Bindings and tensor checks for the DeepSeek-V4.1 tensor-core index scores (ds41_index_scores.cu).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>
#include <bit>
#include "ds41_index_scores_launch.h"

using namespace ds41_index_scores;

namespace {

bool aligned(const at::Tensor& x, uintptr_t bytes) { return reinterpret_cast<uintptr_t>(x.data_ptr()) % bytes == 0; }

int log2_exact(int64_t x, const char* what) {
  TORCH_CHECK(x >= 1 && x <= (1 << 20) && std::has_single_bit(uint64_t(x)), "ds41_index_scores: ", what,
              " must be a power of two");
  return std::countr_zero(uint64_t(x));
}

// q FP16 [T, G, per, 128], w FP16 [T, G, per] (G * per == 32 heads), cache uint8 [pages, page bytes], table int32
// [requests, pages per request], positions int64 / valid bool / token_req int32 [>= T], out FP16 [T, slots]. With
// ``cand`` (int32 [T, C], slots == C * cand_block) slot s scores key cand[t][s / cand_block] * cand_block +
// s % cand_block; without it, the key blocks ``rank``, ``rank`` + 8, ... of 64 keys. ``wave``: programs per SM. ``used``
// (int32 [T], without ``cand``): out, the bytes of each row that any rank fills.
void scores(const at::Tensor& q, const at::Tensor& w, const at::Tensor& cache, const at::Tensor& table,
            const at::Tensor& positions, const at::Tensor& valid, const at::Tensor& token_req,
            const std::optional<at::Tensor>& cand, at::Tensor out, int64_t ratio, int64_t block_size, int64_t offset,
            int64_t rank, int64_t cand_block, int64_t wave, const std::optional<at::Tensor>& used) {
  const auto on = [&](const at::Tensor& x, at::ScalarType type) {
    return x.device() == q.device() && x.scalar_type() == type;
  };
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kHalf && q.dim() == 4 && q.size(3) == kDim &&
              q.size(1) * q.size(2) == kHeads && q.stride(3) == 1 && q.stride(2) == kDim && q.stride(0) % 4 == 0 &&
              q.stride(1) % 4 == 0 && aligned(q, 8),
              "ds41_index_scores: q must be CUDA FP16 [T, G, per, 128] of 32 heads with 8-byte aligned rows");
  const int64_t tokens = q.size(0), slots = out.dim() == 2 ? out.size(1) : 0;
  TORCH_CHECK(on(w, at::kHalf) && w.sizes() == q.sizes().slice(0, 3) && w.stride(2) == 1,
              "ds41_index_scores: w must be FP16 [T, G, per] with unit head stride");
  TORCH_CHECK(on(cache, at::kByte) && cache.dim() == 2 && cache.is_contiguous() && cache.size(1) % 4 == 0 &&
              aligned(cache, 4), "ds41_index_scores: cache must be contiguous uint8 [pages, page bytes]");
  TORCH_CHECK(on(table, at::kInt) && table.dim() == 2 && table.stride(1) == 1,
              "ds41_index_scores: table must be int32 [requests, pages]");
  TORCH_CHECK(on(positions, at::kLong) && on(valid, at::kBool) && on(token_req, at::kInt),
              "ds41_index_scores: positions int64, valid bool, token_req int32");
  for (const at::Tensor* x : {&positions, &valid, &token_req})
    TORCH_CHECK(x->dim() == 1 && x->size(0) >= tokens && x->is_contiguous(), "ds41_index_scores: one value per row");
  TORCH_CHECK(on(out, at::kHalf) && out.dim() == 2 && out.size(0) == tokens && out.stride(1) == 1 && slots >= 1 &&
              slots <= (1 << 24), "ds41_index_scores: out must be FP16 [T, slots]");
  const int ratio_shift = log2_exact(ratio, "ratio"), block_shift = log2_exact(block_size, "block size");
  TORCH_CHECK(ratio <= block_size && offset >= 0 && offset % 4 == 0 &&
              offset + (block_size / ratio) * kRowBytes <= cache.size(1),
              "ds41_index_scores: key region outside the page");
  Args a{};
  if (cand) {
    a.cand_shift = log2_exact(cand_block, "candidate block");
    TORCH_CHECK(on(*cand, at::kInt) && cand->dim() == 2 && cand->size(0) == tokens && cand->stride(1) >= 1 &&
                cand->size(1) * cand_block == slots, "ds41_index_scores: cand must be int32 [T, slots / block]");
    a.cand = cand->data_ptr<int32_t>();
    a.cand_stride = cand->stride(0);
    a.cand_step = cand->stride(1);
  } else {
    TORCH_CHECK(slots % kKeys == 0 && rank >= 0 && rank < kWorld, "ds41_index_scores: whole key blocks of one rank");
    a.rank = int(rank);
  }
  TORCH_CHECK(!used || (!cand && on(*used, at::kInt) && used->dim() == 1 && used->size(0) == tokens && used->is_contiguous()),
              "ds41_index_scores: used must be int32 [T] of a shard's rows");
  TORCH_CHECK(wave >= 1 && wave <= 4096, "ds41_index_scores: programs per SM");
  if (!tokens) return;
  a.q = static_cast<const __half*>(q.data_ptr());
  a.w = static_cast<const __half*>(w.data_ptr());
  a.cache = cache.data_ptr<uint8_t>();
  a.table = table.data_ptr<int32_t>();
  a.positions = positions.data_ptr<int64_t>();
  a.valid = reinterpret_cast<const uint8_t*>(valid.data_ptr<bool>());
  a.token_req = token_req.data_ptr<int32_t>();
  a.out = static_cast<__half*>(out.data_ptr());
  if (used) a.used = used->data_ptr<int32_t>();
  a.q_row = q.stride(0);
  a.q_group = q.stride(1);
  a.w_row = w.stride(0);
  a.w_group = w.stride(1);
  a.out_stride = out.stride(0);
  a.table_stride = table.stride(0);
  a.page_bytes = cache.size(1);
  a.per = int(q.size(2));
  a.offset = int(offset);
  a.ratio_shift = ratio_shift;
  a.row_shift = block_shift - ratio_shift;
  a.slots = int(slots);
  const c10::cuda::CUDAGuard guard(q.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int64_t budget = wave * at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const int64_t blocks = (slots + kKeys - 1) / kKeys, whole = (blocks + kWarps - 1) / kWarps;
  for (int64_t first = 0; first < tokens; first += kMaxTokens) {
    Args part = a;
    part.tokens = int(std::min<int64_t>(tokens - first, kMaxTokens));
    part.q += first * a.q_row;
    part.w += first * a.w_row;
    part.positions += first;
    part.valid += first;
    part.token_req += first;
    if (a.cand) part.cand += first * a.cand_stride;
    part.out += first * a.out_stride;
    if (a.used) part.used += first;
    // One program per four blocks of every row's slots while they fit the budget, else the budget is shared.
    const bool fits = part.tokens * whole <= budget;
    part.share = int(fits ? part.tokens * blocks : budget);
    C10_CUDA_CHECK(launch(part, bool(cand), int(fits ? part.tokens * whole : budget + part.tokens), stream));
  }
}

}  // namespace

namespace ds41_index_scores { cudaError_t ticks(unsigned long long*); cudaError_t clear(); }
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("ticks", [] {
    at::Tensor out = at::empty({8192, 32}, at::kLong);
    C10_CUDA_CHECK(ds41_index_scores::ticks(reinterpret_cast<unsigned long long*>(out.data_ptr<int64_t>())));
    C10_CUDA_CHECK(ds41_index_scores::clear());
    return out;
  });
  m.def("scores", &scores);
}
