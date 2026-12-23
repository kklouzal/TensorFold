// SPDX-License-Identifier: Apache-2.0
// Launch API of ds41_hc.cu (torch-free).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "../small_gather_launch.h"

namespace ds41_hc {

constexpr int kHidden = 5120, kStreams = 4, kFnRows = 24;
constexpr int kColumns = 64, kBlocks = kHidden / kColumns;  // one CTA per 64 columns
constexpr int kMaxTokens = kBlocks;                          // a token's sums are added up by one CTA
constexpr int kThreads = 256, kRegisters = 176;              // a CTA's threads, a thread's registers (compiled: 169)
constexpr int kLine = 32;                                    // floats of a CTA's partials per token

// Memory that the launches after this one read first: `runs` runs of `lines` x kFetch bytes, `stride` bytes apart. The
// transition asks the L2 cache for it while it waits: a hint, never an access.
struct Ahead {
  const char* at;
  int64_t stride;
  int runs, lines;
};
constexpr int kAhead = 8, kFetch = 64;                       // a miss brings in two of a line's four 32-byte sectors

struct Args {
  float* residual;       // [M][4][5120], updated in place
  const void* y;         // [M][5120] FP16, or FP32 rounded to FP16 as it is loaded; null: the residual stays as it is
                         // (of `mix` only the pre-mix counts). With a sum its FP16 rows (Hier128Params::recv)
  const float* mix;      // [M][24] the previous transition's `next`; null: the residual starts as y in every stream
                         // (its stored values unread, pre = (1, 0, 0, 0))
  const float* norm;     // [5120]
  const float* fn;       // [24][4][5120], null: no next
  const float* scale;    // [3]
  const float* base;     // [24]
  __half* out;           // [M][5120]
  float* next;           // [M][24] the next boundary's logits: pre [4], post [4], comb [4][4] (launch_mixes: the solved arrays)
  float* parts;          // [M][80][32] scratch: 24 dots, the residual's squares
  float* squares;        // [M][80] scratch: the collapsed row's squares
  uint64_t* gate;        // the meeting's counter
  int tokens, iters;
  float norm_eps, hc_eps;
  bool y_fp32;
  Ahead ahead[kAhead];
  int aheads;
};

int64_t shared_bytes(int tokens);
// `sum`: null, or a call of the hierarchical all-reduce on 128-byte lines (FP16 sums [M][5120]; at most kMaxUnits units)
// that the launch makes first and whose rows are y. It then holds every SM until the peers have made theirs: no kernel
// on another stream may wait for one of their later launches.
constexpr long long kMaxUnits = kBlocks * (kThreads / 32 - 1);
cudaError_t launch(const Args& a, const tensorfold::small_gather::Hier128Params* sum, cudaStream_t stream);
// The mixes themselves: [M][24] pre, post and comb of `mix` to `next` (tokens, iters and hc_eps set).
cudaError_t launch_mixes(const Args& a, cudaStream_t stream);

}  // namespace ds41_hc
