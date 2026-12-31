// SPDX-License-Identifier: Apache-2.0
// Torch-free launch API of ds41_index_select.cu (its header has the contract).
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace ds41_index_select {

constexpr int kThreads = 512, kRegisters = 64;     // a CTA
constexpr int kChunk = 8;                          // consecutive scores in one 16-byte load; also a pool block
constexpr int kMaxParts = 32, kMaxRows = 160;      // CTAs of a row; rows of a launch
constexpr int kMaxK = 2048, kLists = 8;
constexpr int kMaxGroups = 2048;                   // runs of kLists key blocks in a merged row
constexpr int64_t kScratch = 2 * kMaxRows * (2 + 2 * 256 + 2 * kMaxParts);  // INT32: two jobs' words, histograms, counts

// A row of one job: `width` scores, the first n of which are ranked (n from positions and valid, read on the device).
struct Row {
  const int64_t* positions;
  const uint8_t* valid;
  int ratio;
  int64_t width;           // positions a whole row has
  int blocks;              // 1: a row's scores are its pool blocks' maxima (kChunk positions each), the newest +inf
};

// The top k of rows of scores.
struct Rank {
  Row row;
  const __half* scores;    // chunk c is at (c / per / ranks) * per + c % per + (c / per % ranks) * rank_stride / kChunk
  int64_t stride, rank_stride;
  int ranks, per;          // shards side by side, chunks of a key block
  int world, rank;         // world > 1: the row is one rank's share, key block b of the whole on rank b % world
  const int32_t* pool;     // null, or [rows][pool_columns]: slot s is position pool[s / kChunk] * kChunk + s % kChunk
  int64_t pool_stride;
  int pool_columns;
  void* out;               // [rows][k] ascending: int32 indices, or with pack 16 / 32 int32 / int64 score << pack | index
  int64_t out_stride;
  int k, pack;
  int parts;               // CTAs a row may use
  int* histograms;         // [rows][2][256], zero between launches
  int* counts;             // [rows][kMaxParts][2]
  uint64_t* words;         // [rows]: the parts' meetings
};

// The top k of rows whose every rank sent its own top.
struct Merge {
  Row row;
  const void* lists;       // [kLists][rows][columns] packed 16 or 32
  int64_t list_stride, stride;
  int columns, pack, group;  // candidates a rank, their packing, scores of a key block
  int32_t* out;            // [rows][k]
  int64_t out_stride;
  int k;
};

struct RankArgs {
  Rank job[2];
  int rows, jobs, least;   // a row's part has at least `least` chunks, unless it is the only one
};
struct MergeArgs {
  Merge job[2];
  int rows, jobs;
};

int64_t rank_shared_bytes();
int64_t merge_shared_bytes(const MergeArgs& args);
cudaError_t launch(const RankArgs& args, cudaStream_t stream);
cudaError_t launch(const MergeArgs& args, cudaStream_t stream);
// Allows the merge its shared memory; once per process and device, before the first launch.
cudaError_t prepare();

}  // namespace ds41_index_select
