// SPDX-License-Identifier: Apache-2.0
// Launch API of ds41_attend_rows.cu (torch-free) for its bindings, ds41_attend_rows.cpp.
#pragma once
#include "ds41_dense_launch.h"
#include "ds41_sparse_attention_launch.h"

namespace ds41_attend_rows {

using ds41_sparse_attention::Args;
using ds41_sparse_attention::kDim;
using ds41_sparse_attention::kHeads;
using ds41_sparse_attention::kRotorHalf;
using ds41_sparse_attention::kWindow;
using ds41_sparse_attention::Turn;

constexpr int kMaxTokens = 64, kValues = kHeads * kDim, kLatent = 1024, kHidden = 5120;  // wo_a, wo_b: K, n
constexpr int kKeys = kWindow + 512;       // a token's keys with compressed rows; kWindow without
constexpr int kTile = 32;                  // keys a tile
constexpr int kStats = 3 * kHeads, kHalfGroups = kDim / kRotorHalf;
static_assert(kHalfGroups == kHeads, "a stats row is three groups of eight floats");

constexpr int kThreads = ds41_dense::kSpreadThreads, kBlocks = 160, kRegisters = 128;  // two CTAs an SM of the V100
// The projections in units of a CTA: 8 weight tiles (one a warp) x one group of 128 columns.
constexpr int kLatentTiles = kLatent / 32, kLatentChunks = kValues / 128;
constexpr int kHiddenTiles = kHidden / 32, kHiddenChunks = kLatent / 128;
static_assert(kThreads == 256 && kLatentTiles / ds41_dense::kSpreadTiles * kLatentChunks <= kBlocks &&
              kHiddenTiles / ds41_dense::kSpreadTiles * kHiddenChunks <= kBlocks);

// The launch's scratch, 16-byte aligned, in this order.
struct Work {
  float* scores;     // [tokens][keys][8]
  uint64_t* rows;    // [tokens][keys] key row addresses, 0 unused
  float* stats;      // [tokens][keys / 32][kStats]
  __half* values;    // [tokens][8][512]: the attention output, wo_a's input
  __half* latent;    // [tokens][1024]: wo_b's input
  float* partial;    // [chunks][tiles][mt][256]: products of either projection
};
inline int64_t partial_floats(int64_t mt) {
  constexpr int64_t a = int64_t(kLatentTiles) * kLatentChunks, b = int64_t(kHiddenTiles) * kHiddenChunks;
  return (a > b ? a : b) * mt * 256;
}
inline int64_t work_bytes(int64_t keys, int64_t tokens, int64_t mt) {
  return tokens * (keys * (kHeads * sizeof(float) + sizeof(uint64_t)) + keys / kTile * kStats * sizeof(float) +
                   (kValues + kLatent) * sizeof(__half)) +
         partial_floats(mt) * sizeof(float);
}
// The CTA's area of shared memory for one stage's operands or partial sums.
constexpr int64_t area_bytes(int64_t mt) {
  constexpr int64_t queries = 2 * kHeads * ds41_sparse_attention::kQLd * sizeof(__half);  // the scores', of two tiles
  static_assert(queries >= kThreads * 16 * int64_t(sizeof(float)), "more than the values' partial sums, these more than their operands");
  const int64_t staged = mt * 128 * 16;
  return queries > staged ? queries : staged;
}
constexpr int64_t shared_bytes(int64_t mt) {
  return area_bytes(mt) + 256 * sizeof(uint32_t) + (kHeads * 2 + 2) * sizeof(float) +
         kHeads * kRotorHalf * sizeof(float);
}

// 1 <= tokens <= 8 mt, mt 1, 2, 3, 4, 6 or 8. args.query .. args.sink: the split attention's operands, args.out unused.
// wo_a [1024][4096], wo_b [5120][1024]: Q5_K or Q8_0 planes. out: FP32 [tokens][5120], the FP16-rounded products.
// kUnsupported: no instance.
cudaError_t launch(const Args& args, const Turn& turn, void* work, const ds41_dense::Segment& wo_a,
                   const ds41_dense::Segment& wo_b, float* out, uint64_t* meeting, uint64_t* loads, int tokens, int mt,
                   cudaStream_t stream, ds41_dense::Rows& outcome);

}  // namespace ds41_attend_rows
