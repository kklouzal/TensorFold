// SPDX-License-Identifier: Apache-2.0
// Launch contract of ds41_hc_prompt.cu: a prompt window's share of the DeepSeek-V4.1 HC transition.
#pragma once

#include <cuda_runtime.h>

namespace ds41_hc_prompt {

constexpr int kHidden = 5120, kStreams = 4, kFnRows = 24;
constexpr int kColumns = 256, kChunks = kHidden / kColumns;   // a block's columns
constexpr int kTokens = 8, kBlocksAnSm = 4;                   // a block's rows; blocks that fit an SM's registers
constexpr int kMaxRows = 65535 * kTokens;                     // the grid's limit

struct Args {
  float* residual;       // [rows, kStreams, kHidden], updated in place
  const void* y;         // [rows, kHidden] FP16, or FP32 that is rounded to FP16 as it is read
  const float* post;     // [rows, kStreams]
  const float* comb;     // [rows, kStreams, kStreams]: source, output
  const float* pre;      // [rows, kStreams]: of the collapse
  const float* fn;       // [kFnRows, kStreams * kHidden]: the mixing matrix, or nullptr: no mixes follow
  float* collapsed;      // [rows, kHidden]
  float* collapsed_squares;  // [rows, kChunks]: sums over a block's columns, as the two below
  float* squares;        // [rows, kChunks] of the four streams (with fn)
  float* dots;           // [rows, kChunks, kFnRows] (with fn)
  int rows;
  bool y_fp32;
};

cudaError_t launch(const Args& a, cudaStream_t stream);

}  // namespace ds41_hc_prompt
