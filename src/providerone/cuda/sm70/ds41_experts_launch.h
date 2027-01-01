// SPDX-License-Identifier: Apache-2.0
// Torch-free launch API of ds41_experts.cu (its header has the contract).
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace ds41_experts {

constexpr int kRows = 576, kHidden = 5120, kDownGroups = 18;  // ETP4: an expert's gate / up rows a rank holds
constexpr int kChunk = 4;                                      // routes a unit computes from one decode of its expert
constexpr int kBlockRows = 32, kBlocks = kRows / kBlockRows;   // gate / up rows that finish together
constexpr int kScaleStride = 24;                               // floats a route's down scales take (whole 32-byte sectors)

constexpr int kPicks = 6, kMaxTokens = 64, kMaxRoutes = kMaxTokens * kPicks;
constexpr int kMaxExperts = 384;                               // of the model
constexpr int kMaxTwice = 8;                                   // experts that both EP groups hold

// Where an expert is, for one rank (0: only the other group holds it): its slot in the rank's banks + 1 in the low kSlotBits,
// above them 1 + its number (0 .. kMaxTwice - 1) among the experts that both groups hold, in both groups the same.
constexpr int kSlotBits = 10;

// Every pointer is device memory. The scratch is the launch's own: one stream at a time uses it.
struct Args {
  const __half* x;         // [tokens][kHidden]
  const int32_t* ids;      // [tokens][kPicks]: experts of the model; a route of weight 0 is no route, its id is not read
  const float* weights;    // [tokens][kPicks]
  const int32_t* place;    // [kMaxExperts]
  float* kept;             // [tokens][kPicks]: the weights of the routes that this rank's group computes, 0 for the others
  __half* out;             // [tokens * kPicks][kHidden]: these routes' output rows (the others' are left as they are)
  const uint8_t *gate, *up, *down;  // planes (ds41_expert_planes.cuh) of [experts][kRows] and [experts][kHidden] rows
  const uint2 *gate_book, *down_book, *signs;  // ds41_decode_moe's tables of the two types
  int tokens, experts;     // experts: slots of the banks
  int group;               // the rank's EP group, 0 or 1
  int left_groups;         // the down fragment's first group in its block (0, 2, 4, 6)
  // scratch
  int32_t *units, *order;  // [3][kMaxRoutes]: a unit's slot, first index into order, routes; [kMaxRoutes]
  int32_t* count;          // [3]: units, and the tickets handed out for gate / up tiles and down items
  int32_t* done;           // [kMaxRoutes]: a unit's finished gate / up blocks
  uint32_t* tiles;         // [kMaxRoutes][kBlocks]: finished tiles, 8 a block and launch, never reset; 0 before the first
  uint64_t* arrived;       // [kThreads / 32]: arrivals of a CTA's warp; never reset, 0 before the first launch
  uint64_t* word;          // finished tasks of what comes before the tiles; the same
  uint4* xq;               // [kMaxTokens][10][2][16]: INT8 activations, 16 groups' low halves, then their high ones
  float* xd;               // [kMaxTokens][160]: their scales / 8
  float* projection;       // [kMaxRoutes][kBlocks][2][kBlockRows]: gate and up sums
  uint4* down_q;           // [kMaxRoutes][kDownGroups][2]: down's INT8 activations
  float* down_d;           // [kMaxRoutes][kScaleStride]: their scales / 8
};

// gate_type (gate and up) and down_type: ggml 16, 17 or 29. The launch's blocks wait for work of each other: nothing that waits
// for this launch, and no other launch whose blocks wait, may be running on the GPU.
constexpr int kThreads = 384, kRegisters = 168, kMaxShared = 81920;  // of a block; one block runs on every SM
cudaError_t launch(const Args& args, int gate_type, int down_type, cudaStream_t stream);
// Allows the kernels' shared memory; once per process and device, before the first launch.
cudaError_t prepare();

}  // namespace ds41_experts
