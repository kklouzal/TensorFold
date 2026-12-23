// SPDX-License-Identifier: Apache-2.0
// Launch API of ds41_query.cu (torch-free) for its bindings, ds41_query.cpp.
#pragma once
#include "ds41_dense_launch.h"

namespace ds41_query {

constexpr int kLow = 1280, kWindow = 512, kHeads = 8, kDim = 512, kOut = kHeads * kDim, kHalfGroup = 64;
constexpr int kRowBytes = kWindow / 2 + kWindow / 128 * 4;  // a packed window row: codes, then a word of scales a group
constexpr int kRing = 128;                                  // positions a slot's ring keeps
constexpr int kTiles = kOut / 32, kGroups = kLow / 128, kMaxTokens = 64;
constexpr int kStage = 2, kChunks = kGroups / kStage;       // K-groups a CTA, chunks of K
constexpr int kWide = kTiles / ds41_dense::kSpreadTiles, kBlocks = kWide * kChunks;
constexpr int kThreads = 256, kRegisters = 200;             // compiled: at most this many registers a thread
static_assert(kThreads == ds41_dense::kSpreadThreads && kGroups % kStage == 0);

struct Args {
  const __half* low;        // [tokens][low_stride]: the query's unnormalized 1280 values
  const __half* kv;         // [tokens][kv_stride]: the window row's unnormalized 512 values
  int64_t low_stride, kv_stride;
  const float* low_weight;  // [1280]: the RMS weight over low_scale (at most 1 in magnitude)
  const float* kv_weight;   // [512]: the RMS weight
  float low_scale, eps;
  const int64_t* positions; // [tokens]
  const bool* valid;        // [tokens]: a dead token's outputs are those of zeros
  const float* table;       // [length + 1][64]: RoPE cosines, sines and, last, angular rates
  int64_t length;
  __half* query;            // [tokens][8][512]
  uint8_t* window;          // [tokens][kRowBytes]
  uint8_t* ring;            // null, or [slots + 1][kRing][kRowBytes]: valid tokens' window rows also go to their request's
  const int* slot;          // [tokens]; the last slot, the scratch one, is not written
  int slots;
  float* work;              // work_floats(mt)
  uint64_t* meeting;        // ds41_meeting.cuh
  int* status;              // [2]: error bits, first layer (rotorquant_q4.cu)
  int tokens, layer;
};
inline int64_t work_floats(int64_t mt) { return ds41_dense::spread_floats(kTiles, kChunks, mt) + 2 * kMaxTokens; }

// 1 <= tokens <= 8 mt, mt 1, 2, 3, 4, 6 or 8; planes: wq_b's [4096][1280] (its out is unused). kUnsupported: no instance.
cudaError_t launch(const Args& args, const ds41_dense::Segment& planes, int mt, cudaStream_t stream,
                   ds41_dense::Rows& outcome);

}  // namespace ds41_query
