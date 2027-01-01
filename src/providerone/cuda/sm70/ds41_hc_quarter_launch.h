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
constexpr int kMaxTokens = 64, kFewTokens = 12;                               // up to kFewTokens rows have kernels of their own
constexpr int kWords = 32;                                                    // words or floats of a CTA's partials per token
constexpr int kRowPairs = kMembers * kPairs, kQuads = kRowPairs / 4;          // a finished row's lines, four a warp
constexpr int kTaps = 3, kJoinBlocks = 40;
constexpr int kEngramPart = 5 * kHidden / 8;                                  // a rank's columns of an Engram row's keys and value
static_assert(kPairs * kGroups <= kBlocks);

struct Args {
  float* residual;       // [M][4][1280] this GPU's columns, updated in place
  const float* norm;     // [5120]
  const float* fn;       // [24][4][5120], of which a GPU reads its columns; null: the residual's last launch, without logits
  const float* scale;    // [3] and
  const float* base;     // [24] of the logits in the mailbox, which the launch before left there; null: a new residual, which
                         // starts as the sum in every stream (its stored values unread, pre = (1, 0, 0, 0))
  __half* out;           // [M][5120] the finished rows
  uint64_t* parts;       // [2][12][22][32], up to kFewTokens rows: a CTA's 24 dots and its residual's squares, then its gates' 12 sums:
                         // FP32 | the launch's number << 32. Of all launches with this `gate`, zeros before the first: a word of
                         // another launch has another number
  float* dots;           // [2][64][22][32], more rows: the same values, scratch
  uint32_t* arrived;     // [3], more rows: the CTAs of each row group, a multiple of ds41_meeting::kTurn between launches
  uint64_t* gate;        // a meeting's counter: here the CTAs that have read the generations and it. Its full turns number the launches
  int tokens, iters;
  float norm_eps, hc_eps;
  long long row_lines;   // the mailbox's first line of those a row has for its logits and its gates
  int line_rows;         // rows of a half-member's slot of them
  int shares;            // CTAs that finish a row, shares_of(tokens)
  uint32_t over_shares;  // inverse(shares)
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
// The launch holds every SM until the peers have made theirs: no kernel on another stream may wait for one of their later launches.
cudaError_t launch(const Args& a, const providerone::small_gather::Hier128Params& sum, cudaStream_t stream);
cudaError_t launch(const Joined& a, const providerone::small_gather::Hier128Params& box, cudaStream_t stream);      // `box`: of no sum

}  // namespace ds41_hc_quarter
