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

// Every pointer is device memory; `units`, `order` and `xq`, `xd` as ds41_decode_moe's prep leaves them (chunk kChunk).
struct Args {
  const int32_t* units;  // [3][kMaxRoutes]: expert, first index into order, routes
  const int32_t* order;  // routes by expert
  int32_t* count;        // {units, gate / up tickets, down tickets}; prep sets it, the tickets to 0
  int32_t* done;         // [units]: finished gate / up blocks; prep sets 0
  uint32_t* tiles;       // [units][kBlocks]: finished tiles, never reset (8 a block and call); 0 before the first call
  const uint4* xq;       // INT8 activations and their scales / 8
  const float* xd;
  const float* weights;  // [routes]: the routes' probabilities
  float* projection;     // [routes][kBlocks][2][kBlockRows]: gate and up sums (scratch)
  uint4* down_q;         // [routes][kDownGroups][2]: down's INT8 activations (scratch)
  float* down_d;         // [routes][kScaleStride]: their scales / 8 (scratch)
  __half* partial;       // [routes][kHidden]: the routes' output rows
  const uint8_t *gate, *up, *down;  // GGUF rows [experts][kRows][20 blocks]; compact fragments [experts][kHidden]
  const uint2 *gate_book, *down_book, *signs;  // ds41_decode_moe's tables of the two types
  int left_groups;       // the down fragment's first group in its block (0, 2, 4, 6)
  int max_routes;        // the stride of `units`
};

// gate_type (gate and up) and down_type: ggml 16, 17 or 29. The launch's blocks wait for each other: nothing that waits
// for this launch, and no other launch whose blocks wait, may be running on the GPU.
cudaError_t launch(const Args& args, int gate_type, int down_type, cudaStream_t stream);
// Allows the kernels' shared memory; once per process and device, before the first launch.
cudaError_t prepare();

}  // namespace ds41_experts
