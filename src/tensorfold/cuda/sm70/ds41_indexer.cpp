// SPDX-License-Identifier: Apache-2.0
// Bindings and tensor checks of the DeepSeek-V4.1 decode indexer in one launch (ds41_indexer.cu).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>
#include <bit>
#include <cstring>
#include <string>
#include "ds41_index_scores_launch.h"
#include "ds41_indexer_launch.h"
#include "ds41_meeting.h"

using namespace ds41_indexer;

namespace {

constexpr int64_t kScratchRows = ds41_index_select::kMaxRows, kScratch = ds41_index_select::kScratch;

int log2_exact(int64_t x, const char* what) {
  TORCH_CHECK(x >= 1 && x <= (1 << 20) && std::has_single_bit(uint64_t(x)), "ds41_indexer: ", what, " must be a power of two");
  return std::countr_zero(uint64_t(x));
}

at::Tensor traces;

struct Plan {
  int parts, row_lines;      // CTAs of a row, 0: the rows do not fit on the device together; a row's score lines
  int64_t lines, shared;     // of a mailbox slot; bytes of a CTA
};

// `slots`: keys that a row can have scores for. Up to `most` CTAs a row, one per `least` groups. wide: with `most_lines` in a slot
// of the mailbox, for whole rows, which publish a pool or not (blocks).
Plan plan(int64_t tokens, int64_t slots, int64_t most, int64_t least, bool wide = false, bool blocks = false, int64_t most_lines = 0) {
  constexpr int64_t kSpan = int64_t(kRanks) * kGroup;
  TORCH_CHECK(tokens >= 1 && slots >= 1 && slots <= (1 << 20) && slots % kSpan == 0 && most >= 1 && most <= kMaxParts &&
              least >= 1 && least <= 64, "ds41_indexer: rows, keys or parts");
  Plan x{};
  if (tokens > kMaxTokens) return x;
  const int groups = int(slots / kSpan);
  const cudaDeviceProp* p = at::cuda::getCurrentDeviceProperties();
  for (int parts = int(most); parts >= 1; --parts) {
    const int64_t shared = shared_bytes(groups, parts, int(least), wide, blocks);
    if (shared > kMostShared) break;
    const int threads = wide ? kWideThreads : kThreads;
    const int64_t fit = std::min<int64_t>({ds41_meeting::kThreads / threads, ds41_meeting::kRegisters / (threads * kRegisters),
                                           int64_t(p->sharedMemPerMultiprocessor) / (shared + ds41_meeting::kReserved)});
    if (tokens * parts > fit * p->multiProcessorCount) continue;
    int row_lines = 0;
    for (int n = 1; n <= groups; ++n) {
      const int used = parts_of(n, parts, int(least)), each = each_of(n, used);
      row_lines = std::max(row_lines, used * (wide ? wide_lines_of(each, blocks) : lines_of(each)));
    }
    const int64_t lines = tokens * (kQueryLines + row_lines);
    if (wide && lines > most_lines) continue;
    return {parts, row_lines, lines, shared};
  }
  return x;
}

std::pair<int64_t, int64_t> admission(int64_t tokens, int64_t slots, int64_t most, int64_t least, bool wide, bool blocks, int64_t most_lines) {
  const Plan x = plan(tokens, slots, most, least, wide, blocks, most_lines);
  return {x.parts, x.lines};
}

// packed FP16 [T, 516]; positions INT64, valid BOOL, token_req INT32 [>= T]; cache UINT8 [pages, page bytes]; table INT32
// [requests, pages]: at least the pages of the rows' positions, which are read here on the device only, so the caller answers
// for it (an eager row's table ends with its request's pages); width: keys of a whole row at most. pool: INT32 [T, blocks], the rows' ascending blocks of 8 keys. out INT32
// [T, k]; blocks: INT32 [T, blocks] out, or none. call: Gather128Params' bytes for plan's lines. scratch: zeros, one
// stream at a time.
void select_rows(const at::Tensor& packed, const at::Tensor& positions, const at::Tensor& valid, const at::Tensor& token_req,
            const at::Tensor& cache, const at::Tensor& table, int64_t ratio, int64_t block_size, int64_t offset, int64_t width,
            const std::optional<at::Tensor>& pool, at::Tensor out, const std::optional<at::Tensor>& blocks, at::Tensor scratch,
            const std::string& call, int64_t most, int64_t least, bool wide) {
  const auto on = [&](const at::Tensor& x, at::ScalarType type) { return x.device() == packed.device() && x.scalar_type() == type; };
  const auto aligned = [](const at::Tensor& x, uintptr_t bytes) { return reinterpret_cast<uintptr_t>(x.data_ptr()) % bytes == 0; };
  TORCH_CHECK(packed.is_cuda() && packed.scalar_type() == at::kHalf && packed.dim() == 2 && packed.size(1) == kPacked &&
              packed.is_contiguous() && aligned(packed, 8), "ds41_indexer: packed is contiguous FP16 [T, ", kPacked, "]");
  const int64_t tokens = packed.size(0);
  if (!tokens) return;
  TORCH_CHECK(on(positions, at::kLong) && on(valid, at::kBool) && on(token_req, at::kInt), "ds41_indexer: positions INT64, valid BOOL, token_req INT32");
  for (const at::Tensor* x : {&positions, &valid, &token_req})
    TORCH_CHECK(x->dim() == 1 && x->size(0) >= tokens && x->is_contiguous(), "ds41_indexer: one value per row");
  TORCH_CHECK(on(cache, at::kByte) && cache.dim() == 2 && cache.is_contiguous() && cache.size(1) % 4 == 0 && aligned(cache, 4) &&
              on(table, at::kInt) && table.dim() == 2 && table.stride(1) == 1, "ds41_indexer: cache UINT8 [pages, bytes], table INT32 [requests, pages]");
  Args a{};
  a.ratio_shift = log2_exact(ratio, "ratio");
  a.row_shift = log2_exact(block_size, "block size") - a.ratio_shift;
  TORCH_CHECK(ratio <= block_size && offset >= 0 && offset % 4 == 0 &&
              offset + (block_size / ratio) * ds41_index_scores::kRowBytes <= cache.size(1), "ds41_indexer: key region outside the page");
  TORCH_CHECK(width >= 1, "ds41_indexer: no keys");
  TORCH_CHECK(on(out, at::kInt) && out.dim() == 2 && out.size(0) == tokens && out.stride(1) == 1 && out.size(1) >= 1 &&
              out.size(1) <= ds41_index_select::kMaxK, "ds41_indexer: out is INT32 [T, k]");
  for (const auto* x : {&pool, &blocks})
    TORCH_CHECK(!*x || (on(**x, at::kInt) && (*x)->dim() == 2 && (*x)->size(0) == tokens && (*x)->stride(1) == 1 && (*x)->size(1) >= 1),
                "ds41_indexer: a pool is INT32 [T, blocks]");
  TORCH_CHECK(!(pool && blocks), "ds41_indexer: a row that reads a pool publishes none");
  // A row of at most k keys is not scored, so its blocks are not ranked: they must fit.
  TORCH_CHECK(!blocks || blocks->size(1) * kChunk >= out.size(1), "ds41_indexer: a published pool holds k keys at least");
  TORCH_CHECK(on(scratch, at::kInt) && scratch.numel() == kScratch && scratch.is_contiguous() && aligned(scratch, 8) && tokens <= kScratchRows,
              "ds41_indexer: scratch");
  const c10::cuda::CUDAGuard guard(packed.device());
  TORCH_CHECK(call.size() == sizeof(a.call), "ds41_indexer: the gather's parameters");
  std::memcpy(&a.call, call.data(), sizeof(a.call));
  TORCH_CHECK(!wide || (!pool && out.size(1) <= kMost), "ds41_indexer: a wide row is a whole one and takes ", kMost, " keys at most");
  const Plan x = plan(tokens, pool ? pool->size(1) * kChunk : width, most, least, wide, blocks.has_value(), a.call.slot);
  TORCH_CHECK(x.parts, "ds41_indexer: ", tokens, " rows do not fit on the device together");
  TORCH_CHECK(a.call.world == kRanks && a.call.rank >= 0 && a.call.rank < kRanks && x.lines <= a.call.slot,
              "ds41_indexer: a mailbox of 8 ranks with ", x.lines, " lines a slot");
  a.packed = static_cast<const __half*>(packed.data_ptr());
  a.cache = cache.data_ptr<uint8_t>(), a.page_bytes = cache.size(1), a.offset = int(offset);
  a.table = table.data_ptr<int32_t>(), a.table_stride = table.stride(0);
  a.positions = positions.data_ptr<int64_t>();
  a.valid = reinterpret_cast<const uint8_t*>(valid.data_ptr<bool>());
  a.token_req = token_req.data_ptr<int32_t>();
  a.width = width;
  if (pool) a.pool = pool->data_ptr<int32_t>(), a.pool_stride = pool->stride(0), a.pool_columns = int(pool->size(1));
  if (blocks) a.blocks = blocks->data_ptr<int32_t>(), a.blocks_stride = blocks->stride(0), a.block_columns = int(blocks->size(1));
  a.out = out.data_ptr<int32_t>(), a.out_stride = out.stride(0), a.k = int(out.size(1));
  a.tokens = int(tokens), a.parts = x.parts, a.least = int(least), a.row_lines = x.row_lines, a.wide = wide;
  int32_t* const at = scratch.data_ptr<int32_t>();
  a.words = reinterpret_cast<uint64_t*>(at);
  a.histograms = at + 4 * kScratchRows;
  a.counts = at + (4 + 1024) * kScratchRows;
  a.trace = traces.defined() ? reinterpret_cast<uint64_t*>(traces.data_ptr<int64_t>()) : nullptr;
  C10_CUDA_CHECK(launch(a, x.shared, at::cuda::getCurrentCUDAStream()));
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("select", &select_rows);
  m.def("admission", &admission);
  m.def("trace", [](std::optional<at::Tensor> t) { traces = t ? *t : at::Tensor(); });
  m.def("prepare", [] { C10_CUDA_CHECK(prepare()); });
}
