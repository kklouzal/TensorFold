// SPDX-License-Identifier: Apache-2.0
// Launch API of ds41_route.cu (torch-free).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "ds41_routes.h"

namespace ds41_route {

using ds41_routes::kExperts;
using ds41_routes::kMaxPicks;
constexpr int kHidden = 5120;
constexpr int kColumns = 512, kColumnBlocks = kHidden / kColumns;       // a CTA's columns
constexpr int kRowExperts = 48, kExpertBlocks = kExperts / kRowExperts;  // a CTA's experts
constexpr int kBlocks = kColumnBlocks * kExpertBlocks;                   // 80
constexpr int kMaxTokens = kBlocks;                                      // a token routed by each CTA
constexpr int kParts = 2 * kColumnBlocks;                                // a token's partial sums per expert
constexpr int kThreads = 384, kRegisters = 168;

struct Args {
  const __half* x;             // [M][5120]
  uint64_t* meeting;           // the meeting's counter
  ds41_routes::Routes routes;  // parts: [M][20][384]
};

cudaError_t launch(const Args& a, cudaStream_t stream);

}  // namespace ds41_route
