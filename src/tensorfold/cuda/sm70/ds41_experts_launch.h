// SPDX-License-Identifier: Apache-2.0
// Torch-free launch API of ds41_experts.cu (its header has the contract).
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

#include "ds41_dense_launch.h"

namespace ds41_experts {

constexpr int kRows = 576, kHidden = 5120, kDownGroups = 18;  // ETP4: an expert's gate / up rows a rank holds
constexpr int kChunk = 4;                                      // routes a unit computes from one decode of its expert
constexpr int kBlockRows = 32, kBlocks = kRows / kBlockRows;   // gate / up rows that finish together
constexpr int kScaleStride = 24;                               // floats a route's down scales take (whole 32-byte sectors)

constexpr int kPicks = 6, kMaxTokens = 64, kMaxRoutes = kMaxTokens * kPicks;
constexpr int kMaxExperts = 384;                               // local experts a launch addresses

// Every pointer is device memory. The scratch is the launch's own: one stream at a time uses it.
struct Args {
  const __half* x;         // [tokens][kHidden]
  const int32_t* ids;      // [tokens][kPicks]: local experts; a route of weight 0 is no route, its id is not read
  const float* weights;    // [tokens][kPicks]
  __half* out;             // [tokens * kPicks][kHidden]: the routes' output rows (those of weight 0 are left as they are)
  const uint8_t *gate, *up, *down;  // GGUF rows [experts][kRows][20 blocks]; compact fragments [experts][kHidden]
  const uint2 *gate_book, *down_book, *signs;  // ds41_decode_moe's tables of the two types
  int tokens, experts;
  int left_groups;         // the down fragment's first group in its block (0, 2, 4, 6)
  // scratch
  int32_t *units, *order;  // [3][kMaxRoutes]: a unit's expert, first index into order, routes; [kMaxRoutes]
  int32_t* count;          // [4]: units, the tickets handed out for gate / up tiles and down items, SharedPart's hidden blocks done
  int32_t* done;           // [kMaxRoutes]: a unit's finished gate / up blocks
  uint32_t* tiles;         // [kMaxRoutes][kBlocks]: finished tiles, 8 a block and launch, never reset; 0 before the first
  uint64_t* word;          // the launches' meeting (ds41_meeting.cuh)
  uint4* xq;               // [kMaxTokens][10][2][16]: INT8 activations, 16 groups' low halves, then their high ones
  float* xd;               // [kMaxTokens][160]: their scales / 8
  float* projection;       // [kMaxRoutes][kBlocks][2][kBlockRows]: gate and up sums
  uint4* down_q;           // [kMaxRoutes][kDownGroups][2]: down's INT8 activations
  float* down_d;           // [kMaxRoutes][kScaleStride]: their scales / 8
};

// This rank's eighth of the shared expert, in the same launch: hidden = swiglu(x gate^T, x up^T), out = hidden down^T.
constexpr int kInner = 288;                                                    // its hidden values
constexpr int kGateTiles = kInner / 32, kUpTile0 = (kGateTiles + 1) / 2 * 2;   // tiles of gate and of up; up's first product tile
constexpr int kProductTiles = 2 * kUpTile0, kChunks = 20;                      // 256 of the 5120 columns a chunk
struct SharedPart {
  ds41_dense::Segment gate, up;  // Q5_K planes [kInner, kHidden]
  ds41_dense::Segment down;      // Q5_K planes [kHidden, kInner]; its out [tokens][kHidden] (null: no shared expert)
  // scratch
  float* products;               // [kChunks][kProductTiles][kMaxTokens / 8][256]
  __half* hidden;                // [kMaxTokens][kInner]
};
constexpr int64_t kProductFloats = int64_t(kChunks) * kProductTiles * (kMaxTokens / 8) * 256;

// gate_type (gate and up) and down_type: ggml 16, 17 or 29. The launch's blocks wait for each other: nothing that waits
// for this launch, and no other launch whose blocks wait, may be running on the GPU.
constexpr int kThreads = 384, kRegisters = 168, kMaxShared = 81920;  // of a block; one block runs on every SM
cudaError_t launch(const Args& args, const SharedPart& shared, int gate_type, int down_type, cudaStream_t stream);
// Allows the kernels' shared memory; once per process and device, before the first launch.
cudaError_t prepare();

}  // namespace ds41_experts
