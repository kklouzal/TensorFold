// SPDX-License-Identifier: Apache-2.0
// Launch API of ds41_draft_attention.cu (torch-free) for its bindings, ds41_draft_attention.cpp.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ds41_draft_attention {

constexpr int kDim = 512, kHeads = 8, kBlock = 6, kWindow = 128, kMaxRequests = 16, kStages = 3;

struct Args {
  const __half* queries;        // [requests * kBlock, 8 * 512]
  const __half* kv;             // [requests * kBlock, 512], before its norm
  const float* kv_norm;         // [512]
  const float* sink;            // [8]
  const float* frequencies;     // [32]
  const __half* ring;           // [slots][slot_stride halves]: this stage's [ring_rows, 512] window rows
  int64_t slot_stride;
  int ring_rows;                // a power of two
  const int64_t* slots;         // [requests]
  const int64_t* anchors;       // [requests]: row j of a request stands at anchor + j
  const int64_t* window_start;  // [slots]: rows of earlier positions are masked
  float scale, eps;
  __half* out;                  // [requests * kBlock, 8 * 512]
};

struct Store {
  const __half* kv[kStages];    // [rows, 512] projections before their norm
  const float* kv_norm[kStages];
  const float* frequencies;
  __half* ring;                 // [slot_count, 3, ring_rows, 512]
  int64_t slot_count;
  int ring_rows;
  const int64_t* slots;         // [rows]
  const int64_t* positions;     // [rows]
  int64_t scratch_slot;         // -1: none
  const int64_t* scratch_rows;  // [rows], read for rows of the scratch slot
  float eps;
};

cudaError_t launch_store(const Store& args, int rows, cudaStream_t stream);
cudaError_t launch_attend(const Args& args, int requests, cudaStream_t stream);

}  // namespace ds41_draft_attention
