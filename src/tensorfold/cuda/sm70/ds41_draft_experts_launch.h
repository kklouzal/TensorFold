// SPDX-License-Identifier: Apache-2.0
// Launch API of ds41_draft_experts.cu (torch-free) for its bindings, ds41_draft_experts.cpp.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ds41_draft_experts {

constexpr int kTop = 3, kExperts = 64, kMaxTokens = 80, kMaxRoutes = kTop * kMaxTokens;  // one rank's experts
constexpr int kHidden = 5120, kInner = 576;  // gate / up [576, 5120] and down [5120, 576] per expert (ETP4)
constexpr int kRows = 8;                     // routes of one expert per unit (one tensor-core tile)
// Planes per expert: [tile][32-column step][lane] of 16 code bytes, [tile][4 steps][lane] of 4 scale bytes.
constexpr int kGateUpTiles = 2 * kInner / 32, kGateUpSteps = kHidden / 32, kGateUpGroups = kGateUpSteps / 4;
constexpr int kDownTiles = kHidden / 32, kDownSteps = kInner / 32, kDownGroups = (kDownSteps + 3) / 4;
constexpr int64_t kGateUpCodes = int64_t(kGateUpTiles) * kGateUpSteps * 32 * 16;
constexpr int64_t kGateUpScales = int64_t(kGateUpTiles) * kGateUpGroups * 32 * 4;
constexpr int64_t kDownCodes = int64_t(kDownTiles) * kDownSteps * 32 * 16;
constexpr int64_t kDownScales = int64_t(kDownTiles) * kDownGroups * 32 * 4;

constexpr int kBlocks = 80, kThreads = 256, kRegisters = 256, kSharedBytes = 48 * 1024;   // a CTA takes an SM's registers
constexpr int64_t kPartFloats = int64_t(kGateUpTiles) * 4 * 256;       // a unit's products of gate and up: quarters of the inputs
// The most units of a rank's routes.
constexpr int64_t units(int64_t routes) {
  return routes < kExperts + routes / kRows ? routes : kExperts + routes / kRows;
}

struct Args {
  const __half* x;              // [tokens][5120]
  const int* ids;               // [tokens][3]
  const float* probs;           // [tokens][3]
  const uint8_t *gate_up, *gate_up_scales, *down, *down_scales;   // [64 experts] of the planes above
  float* parts;                 // [units(3 tokens)][kPartFloats]
  __half* inner;                // [3 tokens][576]
  __half* rows;                 // [3 tokens][5120]
  __half* out;                  // [tokens][5120]
  uint64_t* meeting;            // ds41_meeting.cuh
  int tokens;
};

cudaError_t launch(const Args& args, cudaStream_t stream);

}  // namespace ds41_draft_experts
