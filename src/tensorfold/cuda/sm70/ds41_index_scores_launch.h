// SPDX-License-Identifier: Apache-2.0
// Torch-free launch API of the DeepSeek-V4.1 tensor-core index scores (ds41_index_scores.cu); the tensor checks,
// device guard and stream live in ds41_index_scores.cpp.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <cstdint>

namespace ds41_index_scores {

constexpr int kDim = 128, kHeads = 32, kRowBytes = 68;   // query width, indexer heads, bytes of a packed key row
constexpr int kKeys = 64, kWorld = 8;                    // keys per block, ranks sharing a row's blocks
constexpr int kWarps = 4;                                // per program; each warp scores whole blocks
constexpr int kMaxTokens = 64;                           // rows per launch

struct Args {
  const half* q;            // head h of row t: q + t * q_row + (h / per) * q_group + (h % per) * kDim
  const half* w;            // its weight: w + t * w_row + (h / per) * w_group + h % per
  const uint8_t* cache;     // key row n of request r: page table[r][n / rows], then offset + (n % rows) * kRowBytes
  const int32_t* table;
  const int64_t* positions;
  const uint8_t* valid;
  const int32_t* token_req;
  const int32_t* cand;      // candidate mode: slot s holds key cand[t][(s >> shift) * cand_step] << shift | low bits
  half* out;                // [tokens, slots]
  int32_t* used;            // shard mode, null or [tokens]: the bytes of a row before which rank 0, and so every rank, has all
                            // of its scores
  int64_t q_row, q_group, w_row, w_group;                    // strides in values
  int64_t out_stride, table_stride, cand_stride, cand_step;
  int64_t page_bytes;
  int per, offset;                      // heads per group, byte offset of the key region in a page
  int ratio_shift, row_shift;           // log2 of the tokens per key and of the key rows per page
  int tokens, slots;
  int rank;                             // shard mode: slot s holds key (s / kKeys * kWorld + rank) * kKeys + s % kKeys
  int cand_shift;                       // candidate mode: log2(keys per candidate)
  bool drop;                            // experiment
  int share;                            // programs to divide by the rows' blocks (>= every row's blocks: one per warp)
};

// ``programs`` >= the shares' sum: share + tokens, or one per kWarps blocks of every row's slots. Returns
// cudaGetLastError() after the launch.
cudaError_t launch(const Args& a, bool candidates, int programs, cudaStream_t stream);

}  // namespace ds41_index_scores
