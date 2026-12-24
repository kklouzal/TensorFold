// SPDX-License-Identifier: Apache-2.0
// Torch-free launch API of the DeepSeek-V4.1 fused sparse attention (ds41_sparse_attention.cu): geometry, the
// kernel argument block and the launchers. Tensor checks, the device guard, the stream and the decoded-window
// scratch live in ds41_sparse_attention.cpp.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <cstdint>

namespace ds41_sparse_attention {

constexpr int kHeads = 8, kDim = 512, kWindow = 128, kRing = 128, kWarps = 4, kThreads = 128;
constexpr int kQLd = kDim + 8;  // halves per shared query row
constexpr int kCodeBytes = kDim / 2, kLegacyRow = kCodeBytes + kDim / 16;
constexpr int kRotorCodec = 11, kRotorGroup = 128, kRotorHalf = kRotorGroup / 2, kRotorTable = 16;
// A RotorQuant row, of the pages and of the window: 4-bit or 8-bit codes, then the FP16 scales.
constexpr int kScaleBytes = sizeof(uint32_t) * (kDim / kRotorGroup);
constexpr int kRotorRow = kCodeBytes + kScaleBytes, kWindowRow = kDim + kScaleBytes;
constexpr int kPlaces = kWindow + 512;  // places a row (Args::places)
constexpr int kCurrentMin = 1024, kCurrentMax = 8192;
static_assert(kRotorRow == 272 && kRotorRow % 16 == 0 && kWindowRow == 528 && kWindowRow % 16 == 0 && kLegacyRow == 288 &&
              kLegacyRow % 16 == 0);

struct Args {
  const half* query;      // [N, 8, 512]
  const void* ring;       // [S + 1, 128, 512] FP16 or [S + 1, 128, 528] uint8
  const void* values;     // [N, 512] FP16 or [N, 528] uint8
  const half* decoded;    // [N, 512] rotated current window, only on long H64 prefill
  const int32_t* qsl;     // [R + 1]
  const int32_t* req_slot;
  const uint8_t* cache;   // pages
  const int32_t* table;   // [R, W]
  const int64_t* positions;
  const uint8_t* valid;   // bool
  const int32_t* token_req;
  const int32_t* topk;    // [N, 512] or null
  const float* sink;      // [8]
  half* out;              // [N, 8, 512]
  int64_t table_stride, page_bytes, pages, table_columns, requests;
  int block_size, ratio, offset, topk_count, slots, first;
  int ratio_log, rows_log;  // split_launch: log2 of ratio and of block_size / ratio
  int* places;              // split_launch: [N, kPlaces] where the rows' keys lie (key_place) or null; read if placed, else left
  bool placed;
  float scale;
  int64_t window_from;      // attend: the first position a window key may have (rows before it are not the request's)
};
// split_values' output chain (turn): the inverse H64 basis, inverse RoPE and FP8 QDQ of ds41_rotor_rope.cu.
struct Turn {
  const float* rope = nullptr;   // [tokens, 64] the cosines and sines of each row's RoPE; null: no chain
  int* status = nullptr;         // [2] error bits and first layer (rotorquant_q4.cu)
  int layer = 0;
};
// Launches the attention over `tokens` rows (W = 640 with topk, else 128; Rotor = RotorQuant rings and pages; decode_current:
// the H64 prefill path reading a.decoded). Returns cudaGetLastError() after the launch.
cudaError_t attend_launch(const Args& a, bool rotor, bool decode_current, int tokens, cudaStream_t stream);
// The split attention (RotorQuant rings and pages, power-of-two ratio and page rows): two launches over `work`, split_bytes of
// 16-byte-aligned device scratch that only they use. turn.rope: the output goes through that chain from its FP32 sums
// in the same launch.
int64_t split_bytes(bool compressed, int tokens);
cudaError_t split_launch(const Args& a, uint8_t* work, int tokens, const Turn& turn, cudaStream_t stream);
// Decodes `tokens` RotorQuant window rows [N, 528] into FP16 [N, 512] (decoded as uint32 pairs).
cudaError_t decode_current_launch(const uint8_t* values, uint32_t* decoded, int tokens, cudaStream_t stream);

}  // namespace ds41_sparse_attention
