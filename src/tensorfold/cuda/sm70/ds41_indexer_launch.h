// SPDX-License-Identifier: Apache-2.0
// Torch-free launch API of ds41_indexer.cu (its header has the contract); the checks live in ds41_indexer.cpp.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

#include "../small_gather_launch.h"
#include "ds41_index_select_launch.h"

namespace ds41_indexer {

constexpr int kThreads = 256, kRegisters = 128;    // a CTA
constexpr int kRanks = 8, kOwnHeads = 4;           // the ranks, and the indexer heads of each
constexpr int kPacked = kOwnHeads * 129;           // values of a row's operand: the heads' 128-wide queries, then their weights
constexpr int kChunk = 8, kGroup = 64;             // consecutive scores that move together; a group's slots on one rank
constexpr int kLineChunks = 7, kQueryLines = 10;   // chunks in a 128-byte line; lines of a rank's queries of a row
constexpr int kMaxTokens = 64, kMaxParts = 16;     // rows of a launch, CTAs of a row
// Wide rows (Args::wide), whose scores of all ranks do not fit in shared memory: a CTA has an SM of its own.
constexpr int kWideThreads = 512;
constexpr int kMost = 512;                         // keys a row takes at most, and so a rank's candidates
constexpr int kLineEntries = 4 * kLineChunks, kListLines = (kMost + kLineEntries - 1) / kLineEntries;
constexpr int kLineBlocks = 8 * kLineChunks;       // blocks' largest scores in a line

struct Args {
  tensorfold::small_gather::Gather128Params call;  // the mailbox, its generation and its routes; no payload
  const __half* packed;     // [tokens][kPacked]: this rank's queries and head weights
  const uint8_t* cache;     // key row n of request r: page table[r][n / rows], then offset + (n % rows) * 68
  const int32_t* table;
  const int64_t* positions;
  const uint8_t* valid;
  const int32_t* token_req;
  const int32_t* pool;      // null: whole rows; or [tokens][pool_columns] ascending blocks of 8 keys, -1 padded, the newest last
  int32_t* out;             // [tokens][k]: the taken keys, ascending, -1 padded
  int32_t* blocks;          // null, or [tokens][block_columns]: the same of the blocks of 8 keys, by their largest score
  int64_t table_stride, pool_stride, out_stride, blocks_stride;
  int64_t page_bytes, width;            // width: keys of a whole row at most
  int offset, ratio_shift, row_shift;   // log2 of the tokens per key and of the key rows per page
  int pool_columns, block_columns, k;
  int tokens, parts, least;             // CTAs of a row; groups that one gets before a row takes another
  int row_lines;                        // lines a row's scores take in a slot
  int* histograms;          // [tokens][2][256], zero between launches
  int* counts;              // [tokens][ds41_index_select::kMaxParts][2]
  uint64_t* words;          // [tokens]: the parts' meetings
  uint64_t* trace;
  bool wide;                // the ranks exchange their own k largest scores, not all
};

constexpr int lines_of(int groups) { return (groups * (kGroup / kChunk) + kLineChunks - 1) / kLineChunks; }
constexpr int block_lines_of(int groups) { return (groups * (kGroup / kChunk) + kLineBlocks - 1) / kLineBlocks; }
// Lines of a wide row's part: its candidates, then, if the row publishes a pool, its blocks' largest scores.
constexpr int wide_lines_of(int groups, bool blocks) { return kListLines + (blocks ? block_lines_of(groups) : 0); }
constexpr int each_of(int groups, int parts) { return (groups + parts - 1) / parts; }
// The CTAs that share a row's groups (> 0): up to `parts`, one per `least` groups, and only those that get any when the first
// ones take each_of (9 groups for 4: 3, 3, 3), since the parts wait for each other.
constexpr int parts_of(int groups, int parts, int least) {
  const int most = (groups + least - 1) / least;
  return each_of(groups, each_of(groups, most < parts ? most : parts));
}
constexpr bool every_part_has_groups() {
  for (int groups = 1; groups <= 64; ++groups)
    for (int parts = 1; parts <= 16; ++parts)
      for (int least = 1; least <= 16; ++least) {
        const int used = parts_of(groups, parts, least), each = each_of(groups, used);
        if (used < 1 || used > parts || groups <= (used - 1) * each || groups > used * each) return false;
      }
  return true;
}
static_assert(every_part_has_groups(), "a part without groups would never meet the others");

constexpr int kMostShared = 95 * 1024;
// Shared memory of a CTA whose row has up to `groups` groups.
int64_t shared_bytes(int groups, int parts, int least, bool wide, bool blocks);
cudaError_t prepare();      // once per process and device, before the first launch
cudaError_t launch(const Args& args, int64_t shared, cudaStream_t stream);

}  // namespace ds41_indexer
