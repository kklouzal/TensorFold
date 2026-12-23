// SPDX-License-Identifier: Apache-2.0
// Bindings and tensor checks of the DeepSeek-V4.1 decode indexer's selection (ds41_index_select.cu).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>
#include "ds41_index_select_launch.h"
#include "ds41_meeting.h"

using namespace ds41_index_select;

namespace {

constexpr int64_t kScratch = 2 * kMaxRows * (2 + 2 * 256 + 2 * kMaxParts);  // INT32: words, histograms, counts

bool on(const at::Tensor& x, const at::Tensor& like, at::ScalarType type) {
  return x.device() == like.device() && x.scalar_type() == type;
}

Row row(const at::Tensor& positions, const at::Tensor& valid, const at::Tensor& like, int64_t rows, int64_t ratio,
        int64_t width, bool blocks) {
  TORCH_CHECK(on(positions, like, at::kLong) && on(valid, like, at::kBool) && positions.dim() == 1 && valid.dim() == 1 &&
              positions.size(0) >= rows && valid.size(0) >= rows && positions.is_contiguous() && valid.is_contiguous(),
              "ds41_index_select: INT64 positions and BOOL valid of every row");
  TORCH_CHECK(ratio >= 1 && ratio <= 64 && width >= 1 && width <= (1 << 20) && width % kChunk == 0,
              "ds41_index_select: ratio or width");
  return {positions.data_ptr<int64_t>(), reinterpret_cast<const uint8_t*>(valid.data_ptr<bool>()), int(ratio), width, blocks};
}

void* destination(const at::Tensor& out, const at::Tensor& like, int64_t rows, int& k, int64_t& stride) {
  TORCH_CHECK(out.device() == like.device() && out.dim() == 2 && out.size(0) == rows && out.stride(1) == 1 &&
              out.size(1) >= 1 && out.size(1) <= kMaxK, "ds41_index_select: out is [rows, k], k <= ", kMaxK);
  k = int(out.size(1)), stride = out.stride(0);
  return out.data_ptr();
}

// scores FP16 [rows, width], a rank's share [rows, width / world] of it, or [ranks, rows, width / ranks] (key block b of
// `group` scores in shard b % ranks); with pool (INT32 [rows, columns]) its columns * 8 slots. out: the k largest,
// ascending: INT32 indices (positions, with pool), or of a share INT32 (up to 2^16 scores) / INT64 score << 16 / 32 | index;
// blocks: the same of the maxima of each 8 scores. scratch: zeros (scratch_numel), one stream at a time.
void rank(const at::Tensor& scores, const at::Tensor& positions, const at::Tensor& valid, int64_t ratio, int64_t width,
          int64_t group, int64_t world, int64_t rank, const std::optional<at::Tensor>& pool, at::Tensor out,
          const std::optional<at::Tensor>& blocks, at::Tensor scratch, int64_t least) {
  TORCH_CHECK(scores.is_cuda() && scores.scalar_type() == at::kHalf && (scores.dim() == 2 || scores.dim() == 3) &&
              scores.stride(-1) == 1 && reinterpret_cast<uintptr_t>(scores.data_ptr()) % 16 == 0,
              "ds41_index_select: scores are FP16 rows, 16-byte aligned");
  const int64_t ranks = scores.dim() == 3 ? scores.size(0) : 1, rows = scores.size(-2), columns = scores.size(-1) * ranks;
  TORCH_CHECK(rows <= kMaxRows && scores.stride(-2) % kChunk == 0 && (ranks == 1 || scores.stride(0) % kChunk == 0) &&
              group >= kChunk && group % kChunk == 0 && scores.size(-1) % (ranks > 1 || world > 1 ? group : kChunk) == 0,
              "ds41_index_select: at most ", kMaxRows, " rows of whole key blocks at 16-byte strides");
  TORCH_CHECK(world >= 1 && rank >= 0 && rank < world && (world == 1 || (ranks == 1 && !pool)) &&
              (pool ? !blocks : columns * world == width), "ds41_index_select: one rank's share, whole rows or a pool");
  TORCH_CHECK(on(scratch, scores, at::kInt) && scratch.numel() == kScratch && scratch.is_contiguous() &&
              reinterpret_cast<uintptr_t>(scratch.data_ptr()) % 8 == 0 && least >= 1, "ds41_index_select: scratch");
  if (!rows) return;
  RankArgs a{};
  a.rows = int(rows), a.jobs = blocks ? 2 : 1, a.least = int(std::min<int64_t>(least, 1 << 20));
  for (int j = 0; j < a.jobs; ++j) {
    Rank& to = a.job[j];
    const at::Tensor& o = j ? *blocks : out;
    to.row = row(positions, valid, scores, rows, ratio, width, j == 1);
    to.scores = static_cast<const __half*>(scores.data_ptr());
    to.stride = scores.stride(-2), to.rank_stride = ranks > 1 ? scores.stride(0) : 0;
    to.ranks = int(ranks), to.per = int(group / kChunk), to.world = int(world), to.rank = int(rank);
    to.out = destination(o, scores, rows, to.k, to.out_stride);
    to.pack = world == 1 ? 0 : (j ? columns / kChunk : columns) <= (1 << 16) ? 16 : 32;
    TORCH_CHECK(o.scalar_type() == (to.pack == 32 ? at::kLong : at::kInt), "ds41_index_select: out's type");
    if (pool) {
      TORCH_CHECK(on(*pool, scores, at::kInt) && pool->dim() == 2 && pool->size(0) == rows && pool->stride(1) == 1 &&
                  pool->size(1) * kChunk == columns, "ds41_index_select: pool is INT32 [rows, slots / 8]");
      to.pool = pool->data_ptr<int32_t>(), to.pool_stride = pool->stride(0), to.pool_columns = int(pool->size(1));
    }
  }
  const c10::cuda::CUDAGuard guard(scores.device());
  const int64_t sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const int64_t chunks = columns / kChunk, parts = std::clamp<int64_t>(
      std::min((chunks + least - 1) / least, 2 * sms / (rows * a.jobs)), 1, kMaxParts);
  if (parts > 1)
    ds41_meeting::require_together(scores.device().index(), rows * a.jobs * parts, kThreads, kRegisters, rank_shared_bytes());
  int32_t* at = scratch.data_ptr<int32_t>();
  for (int j = 0; j < a.jobs; ++j) {
    a.job[j].parts = int(parts);
    a.job[j].words = reinterpret_cast<uint64_t*>(at) + j * kMaxRows;
    a.job[j].histograms = at + 4 * kMaxRows + j * kMaxRows * 512;
    a.job[j].counts = at + (4 + 1024) * kMaxRows + j * kMaxRows * kMaxParts * 2;
  }
  C10_CUDA_CHECK(launch(a, at::cuda::getCurrentCUDAStream()));
}

// lists [8, rows, columns]: every rank's rank(world = 8) result, k columns, or fewer that hold its whole share; out INT32
// [rows, k]. blocks / blocks_out: the same of the maxima of each 8 scores.
void merge(const at::Tensor& lists, const at::Tensor& positions, const at::Tensor& valid, int64_t ratio, int64_t width,
           int64_t group, at::Tensor out, const std::optional<at::Tensor>& blocks, const std::optional<at::Tensor>& blocks_out) {
  TORCH_CHECK(lists.is_cuda() && lists.dim() == 3 && blocks.has_value() == blocks_out.has_value(),
              "ds41_index_select: lists are CUDA [8, rows, columns]");
  const int64_t rows = lists.size(1);
  TORCH_CHECK(rows <= kMaxRows, "ds41_index_select: at most ", kMaxRows, " rows");
  if (!rows) return;
  MergeArgs a{};
  a.rows = int(rows), a.jobs = blocks ? 2 : 1;
  for (int j = 0; j < a.jobs; ++j) {
    Merge& to = a.job[j];
    const at::Tensor &from = j ? *blocks : lists, &o = j ? *blocks_out : out;
    const int64_t scores = j ? width / kChunk : width, block = j ? group / kChunk : group;
    to.pack = scores / kLists <= (1 << 16) ? 16 : 32;
    TORCH_CHECK(on(from, lists, to.pack == 32 ? at::kLong : at::kInt) && from.dim() == 3 && from.size(0) == kLists &&
                from.size(1) == rows && from.stride(2) == 1 && from.size(2) % (kThreads / kLists) == 0 && from.size(2) >= 1,
                "ds41_index_select: a rank's candidates");
    TORCH_CHECK(block >= 1 && block <= 64 && group % kChunk == 0 && scores % (block * kLists) == 0 &&
                scores / (block * kLists) <= kMaxGroups, "ds41_index_select: key blocks");
    to.row = row(positions, valid, lists, rows, ratio, width, j == 1);
    to.lists = from.data_ptr(), to.list_stride = from.stride(0), to.stride = from.stride(1);
    to.columns = int(from.size(2)), to.group = int(block);
    TORCH_CHECK(on(o, lists, at::kInt), "ds41_index_select: out is INT32");
    to.out = static_cast<int32_t*>(destination(o, lists, rows, to.k, to.out_stride));
    // rank() pads a list past the rank's own scores; the kernel reads no further than those
    TORCH_CHECK(to.columns <= to.k && to.columns >= std::min<int64_t>(to.k, scores / kLists),
                "ds41_index_select: a rank sends its own top k");
  }
  const c10::cuda::CUDAGuard guard(lists.device());
  C10_CUDA_CHECK(launch(a, at::cuda::getCurrentCUDAStream()));
}

}  // namespace

namespace ds41_index_select { cudaError_t ticks(unsigned long long*); cudaError_t clear(); }
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("ticks", [] {
    at::Tensor out = at::empty({2560, 32}, at::kLong);
    C10_CUDA_CHECK(ds41_index_select::ticks(reinterpret_cast<unsigned long long*>(out.data_ptr<int64_t>())));
    C10_CUDA_CHECK(ds41_index_select::clear());
    return out;
  });
  m.def("rank", &rank);
  m.def("merge", &merge);
  m.def("prepare", [] { C10_CUDA_CHECK(prepare()); });
  m.attr("SCRATCH") = kScratch;
  m.attr("MAX_ROWS") = kMaxRows;
}
