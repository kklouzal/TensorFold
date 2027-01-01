// SPDX-License-Identifier: Apache-2.0
// Launch API of ds41_hc_quarter.cu (torch-free).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "../small_gather_launch.h"

namespace ds41_hc_quarter {

constexpr int kHidden = 5120, kStreams = 4, kFnRows = 24;
constexpr int kMembers = 4, kPart = kHidden / kMembers;                       // linked GPUs, the columns each keeps
constexpr int kPairColumns = providerone::small_gather::kPairColumns;
constexpr int kPairs = (kPart + kPairColumns - 1) / kPairColumns;             // line pairs of a row's part
constexpr int kGroups = 3;                                                    // row t is of group t % kGroups
constexpr int kBlocks = 80, kThreads = 256, kRegisters = 176;                 // kPairs * kGroups CTAs add up, all finish rows
constexpr int kMaxTokens = 64;
constexpr int kLine = 32;                                                     // floats of a CTA's partials per token
static_assert(kPairs * kGroups <= kBlocks);

struct Args {
  float* residual;       // [M][4][1280] this GPU's columns, updated in place
  const float* norm;     // [5120]
  const float* fn;       // [24][4][5120], of which a GPU reads its columns
  const float* scale;    // [3] and
  const float* base;     // [24] of the logits in the mailbox, which the launch before left there; null: a new residual, which
                         // starts as the sum in every stream (its stored values unread, pre = (1, 0, 0, 0))
  __half* out;           // [M][5120] the finished rows
  float* parts;          // [M][22][32] scratch: a CTA's 24 dots and its residual's squares
  uint32_t* arrived;     // [3] the CTAs of each row group, a multiple of ds41_meeting::kTurn between launches
  uint64_t* gate;        // a meeting's counter: here the CTAs that have read the generations
  int tokens, iters;
  float norm_eps, hc_eps;
  long long logits;      // the mailbox's first line of logits
  int logit_rows;        // rows of a half-member's slot of them
};

int64_t shared_bytes(int tokens);
// The launch holds every SM until the peers have made theirs: no kernel on another stream may wait for one of their later launches.
cudaError_t launch(const Args& a, const providerone::small_gather::Hier128Params& sum, cudaStream_t stream);

}  // namespace ds41_hc_quarter
