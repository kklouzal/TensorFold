// SPDX-License-Identifier: Apache-2.0
// Torch-free launch API of ds41_moe.cu.
#pragma once

#include "ds41_dense_launch.h"
#include "ds41_experts_launch.h"
#include "ds41_route_launch.h"

namespace ds41_moe {

constexpr int kHidden = 5120, kInner = ds41_experts::kRows, kMaxTokens = ds41_experts::kMaxTokens;
constexpr int kBlocks = ds41_route::kBlocks, kThreads = ds41_experts::kThreads, kRegisters = ds41_experts::kRegisters;
constexpr int kUpTile0 = kInner / 32, kUpGateTiles = 2 * kUpTile0;                // the shared expert's gate and up tiles
constexpr int kGroups = 2, kChunks = kHidden / 128 / kGroups;                      // a CTA's K-groups of them; the CTAs' shares
constexpr int kDownTiles = kHidden / 32, kDownGroups = (kInner + 127) / 128;       // its down tiles; their K-groups
constexpr int kHiddenBlocks = kInner / 64, kHiddenStride = 128 * kDownGroups;
constexpr int kMaxSharedBytes = 96 * 1024;

struct Args {
  ds41_route::Args route;      // x, and the routes: local ids and weights
  ds41_experts::Args experts;  // of the same x and routes
  __half* shared;              // [tokens][kHidden]: the shared expert's rows
  // scratch
  float* products;             // [kChunks][kUpGateTiles][mt][256]
  __half* hidden;              // [kMaxTokens][kHiddenStride], zero past kInner columns
  int32_t* arrived;            // [kHiddenBlocks]: the products in, 0 between launches
  int32_t* state;              // [3]: the CTAs whose routes and INT8 rows are in, the plan is ready, hidden blocks done
};

constexpr int64_t product_floats(int64_t mt) { return int64_t(kChunks) * kUpGateTiles * mt * 256; }

// tokens <= 8 mt, mt 1, 2, 3, 4, 6 or 8. gate_type (of the experts' gate and up) and down_type: ggml 16, 17 or 29. gate, up,
// down: the shared expert's Q5_K planes [kInner, kHidden] twice and [kHidden, kInner]. The launch's blocks wait for each other
// (ds41_meeting.cuh). An unknown type or mt is kUnsupported, nothing launched.
cudaError_t launch(const Args& a, const ds41_dense::Segment& gate, const ds41_dense::Segment& up, const ds41_dense::Segment& down,
                   int gate_type, int down_type, int mt, cudaStream_t stream, ds41_dense::Rows& outcome);

}  // namespace ds41_moe
