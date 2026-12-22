// SPDX-License-Identifier: Apache-2.0
// Launch API of ds41_hc.cu (torch-free).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ds41_hc {

constexpr int kHidden = 5120, kStreams = 4, kFnRows = 24;
constexpr int kColumns = 64, kBlocks = kHidden / kColumns;  // one CTA per 64 columns
constexpr int kMaxTokens = kBlocks;                          // a token's mixes are computed by one CTA
constexpr int kThreads = 256, kRegisters = 144;              // a CTA's threads, a thread's registers (compiled: 139)
constexpr int kLine = 32;                                    // floats of a CTA's partials per token

struct Args {
  float* residual;       // [M][4][5120], updated in place
  const void* y;         // [M][5120] FP16, or FP32 rounded to FP16 as it is loaded; null: the residual stays as it is
                         // (post, comb unread)
  const float* post;     // [M][4]
  const float* comb;     // [M][4][4] source, output; null: the residual starts as y in every stream (post, pre unread,
                         // pre = (1, 0, 0, 0))
  const float* pre;      // [M][4]
  const float* norm;     // [5120]
  const float* fn;       // [24][4][5120], null: no mixes
  const float* scale;    // [3]
  const float* base;     // [24]
  __half* out;           // [M][5120]
  float* next_pre;       // [M][4]
  float* next_post;      // [M][4]
  float* next_comb;      // [M][4][4]
  float* parts;          // [M][80][32] scratch: 24 dots, the residual's squares
  float* squares;        // [M][80] scratch: the collapsed row's squares
  int* gate;             // [2] the meeting's counters
  int tokens, iters;
  float norm_eps, hc_eps;
  bool y_fp32;
};

int64_t shared_bytes(int tokens);
cudaError_t launch(const Args& a, cudaStream_t stream);

}  // namespace ds41_hc
