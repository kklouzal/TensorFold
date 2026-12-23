// SPDX-License-Identifier: Apache-2.0
// Launch API of ds41_draft_rows.cu (torch-free) for its bindings, ds41_draft_rows.cpp.
#pragma once
#include "ds41_dense_launch.h"

namespace ds41_draft_rows {

constexpr int kHidden = 5120, kLow = 1280, kDim = 512, kHeads = 8, kOut = kHeads * kDim, kLatent = 1024;
constexpr int kBlock = 5, kWindow = 128, kMaxRequests = 16, kMaxTokens = kBlock * kMaxRequests;
constexpr int kKeys = 32, kPieces = kWindow / kKeys + 1;   // a request's keys in pieces of 32: its window's, then its own rows
constexpr int kBlocks = 80, kThreads = 256, kRegisters = 256;       // a CTA takes an SM's registers
static_assert(kThreads == ds41_dense::kSpreadThreads);

// The CTAs that share a request's keys at a head: all of its pieces' where there are SMs enough.
constexpr int shares(int requests) { return requests * kHeads * kPieces <= kBlocks ? kPieces : requests > 5 ? 1 : requests > 3 ? 2 : 3; }
// Shared memory: the activations of four K-groups, or the keys of a piece, the queries and the warps' sums.
constexpr int shared_bytes(int mt) { return mt * 4 * 128 * 16 > 49152 ? mt * 4 * 128 * 16 : 49152; }

// The workspace, in floats. The attention's parts take the place of the products, which are dead by then.
constexpr int64_t kProductTiles = 640;                      // the most tiles x column chunks of a projection
constexpr int64_t product_floats(int64_t mt) { return kProductTiles * mt * 256; }
constexpr int64_t work_floats(int64_t mt) {
  return product_floats(mt) + int64_t(kMaxTokens) * (2 * kDim / 2 + 64 + 1 + kLow / 2 + kOut / 2 + kHeads * kPieces * kKeys);
}
static_assert(product_floats(8) >= int64_t(kMaxTokens) * kHeads * kDim && product_floats(4) >= int64_t(5) * 2 * kBlock * kHeads * kDim &&
              product_floats(2) >= int64_t(3) * 3 * kBlock * kHeads * kDim && product_floats(1) >= int64_t(kPieces) * kBlock * kHeads * kDim);

struct Args {
  const __half* rows;           // [tokens][stride]: the attention's 5120 inputs
  int64_t stride;
  const float* low_weight;      // [1280]: the RMS weight over low_scale (at most 1 in magnitude)
  const float* kv_weight;       // [512]: the RMS weight
  const float* sink;            // [8]
  const float* frequencies;     // [32]
  const __half* ring;           // [slots][slot_stride]: this stage's [ring_rows][512] window rows, position p at p mod ring_rows
  int64_t slot_stride;
  int64_t ring_rows;            // a power of two
  const int64_t* slots;         // [requests]
  const int64_t* anchors;       // [requests]: row j of a request stands at anchor + j
  const int64_t* window_start;  // [slots]: rows of earlier positions are masked
  float low_scale, scale, eps;
  float* work;                  // work_floats(mt), 16-byte aligned
  uint64_t* meeting;            // ds41_meeting.cuh
  float* out;                   // [tokens][5120]: FP16 values
  int requests;
};

// The context rows' workspace: the products of the stages' kv projections, then their inputs.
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

// 1 <= requests <= 16, 5 requests <= 8 mt, mt 1, 2, 3, 4, 6, 8 or 10. E8 planes: qa [1280][5120], kv [512][5120], qb [4096][1280],
// oa [1024][4096], ob [5120][1024]. kUnsupported: no instance; kAttribute: its shared memory was refused.
cudaError_t launch(const Args& args, const ds41_dense::Segment& qa, const ds41_dense::Segment& kv, const ds41_dense::Segment& qb,
                   const ds41_dense::Segment& oa, const ds41_dense::Segment& ob, int mt, cudaStream_t stream,
                   ds41_dense::Rows& outcome);

}  // namespace ds41_draft_rows
