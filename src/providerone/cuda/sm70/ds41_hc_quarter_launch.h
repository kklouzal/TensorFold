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
constexpr int kBlocks = 80, kThreads = 256, kRegisters = 200;                 // kPairs * kGroups CTAs add up, all finish rows
constexpr int kMaxTokens = 64, kFewTokens = 12;                               // up to kFewTokens rows have a kernel of their own
constexpr int kWords = 32;                                                    // words or floats of a CTA's partials per token
constexpr int kRowPairs = kMembers * kPairs, kQuads = kRowPairs / 4;          // a finished row's lines, four a warp
static_assert(kPairs * kGroups <= kBlocks);

struct Args {
  float* residual;       // [M][4][1280] this GPU's columns, updated in place
  const float* norm;     // [5120]
  const float* fn;       // [24][4][5120], of which a GPU reads its columns
  const float* scale;    // [3] and
  const float* base;     // [24] of the logits in the mailbox, which the launch before left there; null: a new residual, which
                         // starts as the sum in every stream (its stored values unread, pre = (1, 0, 0, 0))
  __half* out;           // [M][5120] the finished rows
  uint64_t* parts;       // [12][22][32], up to kFewTokens rows: a CTA's 24 dots and its residual's squares, FP32 | the launch's number << 32.
                         // Of all launches with this `gate`, zeros before the first: a word of another launch has another number
  float* dots;           // [64][22][32], more rows: the same values, scratch
  uint32_t* arrived;     // [3], more rows: the CTAs of each row group, a multiple of ds41_meeting::kTurn between launches
  uint64_t* gate;        // a meeting's counter: here the CTAs that have read the generations and it. Its full turns number the launches
  int tokens, iters;
  float norm_eps, hc_eps;
  long long logits;      // the mailbox's first line of logits
  int logit_rows;        // rows of a half-member's slot of them
  int shares;            // CTAs that finish a row, shares_of(tokens)
  uint32_t over_shares;  // inverse(shares)
};

constexpr int shares_of(int tokens) { return kBlocks / tokens < kQuads ? kBlocks / tokens : kQuads; }

// n / d = over(n, inverse(d)) for 0 <= n, d <= kBlocks: the inverse is less than 1 above 2^16 / d, so the product's excess is less
// than n d / 2^16 of a d-th.
constexpr uint32_t inverse(int d) { return (65536u + d - 1) / d; }
constexpr
#ifdef __CUDACC__
__host__ __device__
#endif
int over(int n, uint32_t inverse) { return static_cast<int>(n * inverse >> 16); }

int64_t shared_bytes(int tokens);
namespace many {     // what it and `launch` are of more than kFewTokens rows (ds41_hc_quarter_many.cu)
int64_t shared_bytes(int tokens);
cudaError_t launch(const Args& a, const providerone::small_gather::Hier128Params& sum, cudaStream_t stream);
}  // namespace many
// The launch holds every SM until the peers have made theirs: no kernel on another stream may wait for one of their later launches.
cudaError_t launch(const Args& a, const providerone::small_gather::Hier128Params& sum, cudaStream_t stream);

}  // namespace ds41_hc_quarter
