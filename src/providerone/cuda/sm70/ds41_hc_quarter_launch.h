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
constexpr int kBlocks = 80, kThreads = 256, kRegisters = 224;                 // kPairs * kGroups CTAs add up, all finish rows
constexpr int kMaxTokens = 64;
constexpr int kQuads = kMembers * kPairs / 4;                                 // of four line pairs in a whole row
constexpr int kTaps = 3, kJoinBlocks = 40;
constexpr int kEngramPart = 5 * kHidden / 8;                                  // a rank's columns of an Engram row's keys and value
constexpr int kLine = 32;                                                     // floats of a CTA's partials per token
static_assert(kPairs * kGroups <= kBlocks);

struct Args {
  float* residual;       // [M][4][1280] this GPU's columns, updated in place
  const float* norm;     // [5120]
  const float* fn;       // [24][4][5120], of which a GPU reads its columns; null: the residual's last launch, without logits
  const float* scale;    // [3] and
  const float* base;     // [24] of the logits in the mailbox, which the launch before left there; null: a new residual, which
                         // starts as the sum in every stream (its stored values unread, pre = (1, 0, 0, 0))
  __half* out;           // [M][5120] the finished rows
  float* parts;          // [M][22][32] scratch: a CTA's 24 dots and its residual's squares; with engram [2 M]...: then its gates' sums
  uint32_t* arrived;     // [3] the CTAs of each row group, a multiple of ds41_meeting::kTurn between launches
  uint64_t* gate;        // a meeting's counter: here the CTAs that have read the generations
  int tokens, iters;
  float norm_eps, hc_eps;
  long long row_lines;   // the mailbox's first line of those a row has for its logits and its gates
  int line_rows;         // rows of a half-member's slot of them
  const __half* engram;  // null, or [8][M][3200]: every rank's columns of the rows' four keys and value, 5120 each, whose gates the new
                         // residual passes before its collapse
  const float* engram_weight;      // [4][5120] q k
  const bool* live;      // [M] rows whose gates are not 0
  __half* tap;           // null, or [M][3][1280] from the tap's first row on: FP16(mean of the new residual's streams / 64)
  const float* probe;    // null, or [5120] weights, for
  float* probed;         // [M][22] partial sums of c * probe over a row's columns
};

// The taps that three launches of a residual left, on every GPU of the half.
struct Joined {
  const __half* part;    // [M][3][1280]
  __half* out;           // [M][3][5120]
  uint64_t* gate;
  int tokens;
};

int64_t shared_bytes(int tokens);
// The launch holds every SM until the peers have made theirs: no kernel on another stream may wait for one of their later launches.
cudaError_t launch(const Args& a, const providerone::small_gather::Hier128Params& sum, cudaStream_t stream);
cudaError_t launch(const Joined& a, const providerone::small_gather::Hier128Params& box, cudaStream_t stream);      // `box`: of no sum

}  // namespace ds41_hc_quarter
