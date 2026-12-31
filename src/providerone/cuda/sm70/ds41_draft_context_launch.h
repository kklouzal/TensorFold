// SPDX-License-Identifier: Apache-2.0
// Launch API of ds41_draft_context.cu (torch-free) for its bindings, ds41_draft_context.cpp.
#pragma once
#include "ds41_dense_launch.h"

namespace ds41_draft_context {

constexpr int kHidden = 5120, kDim = 512;
constexpr int kBlocks = 80, kThreads = 256, kRegisters = 256;       // a CTA takes an SM's registers
static_assert(kThreads == ds41_dense::kSpreadThreads);

// The workspace, in floats: the products of the stages' kv projections, then their inputs.
constexpr int kStages = 3, kContextTiles = kStages * kDim / 32, kContextChunks = 10;
constexpr int kContextRows = 64;
constexpr int64_t context_floats(int64_t mt) {
  return int64_t(kContextTiles) * kContextChunks * mt * 256 + int64_t(kContextRows) * kHidden / 2;
}
constexpr int context_shared_bytes(int mt) { return mt * (kHidden / 128 / kContextChunks) * 128 * 16; }

struct Context {
  const __half* parts;          // [world][rows][5120 / world]: the ranks' columns of the rows' projected taps
  const float* norm;            // [5120]: the RMS weight
  const float* kv_norm[kStages];
  const float* frequencies;     // [32]
  __half* ring;                 // [slot_count][3][ring_rows][512]
  int64_t slot_count, ring_rows;
  const int64_t* slots;         // [rows]
  const int64_t* positions;     // [rows]
  int64_t scratch_slot;         // rows of it go to their row of scratch_rows; -1: none
  const int64_t* scratch_rows;  // [rows]
  float eps;
  float* work;                  // context_floats(mt), 16-byte aligned
  uint64_t* meeting;
  int rows, world;
};

// 1 <= rows <= 8 mt, mt 1, 2, 3, 4, 6 or 8; kv: the stages' E8 planes [512][5120].
cudaError_t launch(const Context& args, const ds41_dense::Segment (&kv)[kStages], int mt, cudaStream_t stream,
                   ds41_dense::Rows& outcome);

}  // namespace ds41_draft_context
