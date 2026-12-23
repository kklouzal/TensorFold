// SPDX-License-Identifier: Apache-2.0
// Launch API of ds41_route.cu (torch-free).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "ds41_dense_launch.h"

namespace ds41_route {

constexpr int kHidden = 5120, kExperts = 384;
constexpr int kColumns = 512, kColumnBlocks = kHidden / kColumns;       // a CTA's columns
constexpr int kRowExperts = 48, kExpertBlocks = kExperts / kRowExperts;  // a CTA's experts
constexpr int kBlocks = kColumnBlocks * kExpertBlocks;                   // 80
constexpr int kMaxTokens = kBlocks, kMaxPicks = 8;                       // a token routed by each CTA
constexpr int kParts = 2 * kColumnBlocks;                                // a token's partial sums per expert
constexpr int kThreads = 384, kRegisters = 168;

struct Args {
  const __half* x;             // [M][5120]
  const uint16_t* gate;        // [384][5120] BF16
  const float* bias;           // [384]
  float* parts;                // [M][20][384] scratch
  int* local;                  // [M][picks]
  float* weights;              // [M][picks]
  uint64_t* meeting;           // the meeting's counter
  const int* expert_to_local;  // [384] or null: ids in [first, first + count) are local id - first
  int64_t* counts;             // [2 phases, stride apart][384] or null
  const int64_t* sample;       // 1 or 2: count this frame's routes in that phase
  const int* slots;            // null: every token counts; else its request's slot
  const int* requests;         // null: slots[t]; else slots[requests[t]], -1 none
  int64_t count_stride;
  int first, count, scratch_slot, tokens, picks;
  float scale;
  float lift, drop;            // 2^shift, with which every gate value is exactly FP16, and 2^-shift
};

// This rank's eighth of the shared expert, in the same launch: hidden = swiglu(x gate^T, x up^T), out = hidden down^T.
constexpr int kInner = 288, kSharedTokens = 64;            // its hidden values; the tokens the launch takes it for
constexpr int kInnerBlocks = kBlocks / 2;                  // the CTAs from this one on make them, those before it the rows
constexpr int kChunkColumns = 256, kChunks = kHidden / kChunkColumns;              // columns of a gate / up CTA
constexpr int kGateTiles = kInner / 32, kUpTile0 = (kGateTiles + 1) / 2 * 2;       // tiles of gate and of up; up's first in products
constexpr int kProductTiles = 2 * kUpTile0, kDownTiles = kHidden / 32;
constexpr int64_t kProductFloats = int64_t(kChunks) * kProductTiles * (kSharedTokens / 8) * 256;
constexpr int kSharedBytes = kSharedTokens * kInner * 2 + 3 * kExperts * 4;        // shared memory of a CTA
struct SharedPart {
  ds41_dense::Segment gate, up;  // Q5_K planes [kInner, kHidden]
  ds41_dense::Segment down;      // Q5_K planes [kHidden, kInner]; its out [tokens][kHidden] (null: no shared expert)
  float* products;               // [kChunks][kProductTiles][kSharedTokens / 8][256] scratch
  __half* hidden;                // [tokens][kInner] scratch
  uint64_t* meetings;            // [2]: two more meetings' counters, of this launch's kind only
};

cudaError_t launch(const Args& a, const SharedPart& shared, cudaStream_t stream);

}  // namespace ds41_route
