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
// Planes per expert: [tile][32-column step][lane] of 16 code bytes, [tile][group of steps][lane] of a word with the scale
// fields of the group's steps, kScaleBits each from the lowest up.
constexpr int kScaleBits = 5;
constexpr int kGateUpTiles = 2 * kInner / 32, kGateUpSteps = kHidden / 32, kGateUpGroupSteps = 4;
constexpr int kDownTiles = kHidden / 32, kDownSteps = kInner / 32, kDownGroupSteps = 6;
constexpr int kGateUpGroups = kGateUpSteps / kGateUpGroupSteps, kDownGroups = kDownSteps / kDownGroupSteps;
static_assert(kGateUpSteps % kGateUpGroupSteps == 0 && kDownSteps % kDownGroupSteps == 0);
static_assert(kScaleBits * kGateUpGroupSteps <= 32 && kScaleBits * kDownGroupSteps <= 32);
constexpr int64_t kGateUpCodes = int64_t(kGateUpTiles) * kGateUpSteps * 32 * 16;
constexpr int64_t kGateUpScales = int64_t(kGateUpTiles) * kGateUpGroups * 32 * 4;
constexpr int64_t kDownCodes = int64_t(kDownTiles) * kDownSteps * 32 * 16;
constexpr int64_t kDownScales = int64_t(kDownTiles) * kDownGroups * 32 * 4;

cudaError_t launch_gate_up(__half* inner, const __half* x, const int* ids, const float* probs, int tokens,
                           const uint8_t* codes, const uint8_t* scales, int workers, cudaStream_t stream);
cudaError_t launch_down(__half* rows, const __half* inner, const int* ids, const float* probs, int tokens,
                        const uint8_t* codes, const uint8_t* scales, int workers, cudaStream_t stream);
cudaError_t launch_combine(__half* out, const __half* rows, const float* probs, int tokens, cudaStream_t stream);

}  // namespace ds41_draft_experts
