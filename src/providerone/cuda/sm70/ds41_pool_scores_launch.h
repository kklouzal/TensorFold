// Torch-free launch API of the DeepSeek-V4.1 candidate-pool prompt scores (ds41_pool_scores.cu); the tensor checks,
// device guard and stream live in ds41_pool_scores.cpp. Operands must outlive stream completion.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <cstdint>

namespace ds41_pool_scores {

constexpr int kDim = 128, kHeads = 32;   // index key width; all TP8 ranks' index heads of a row (8 groups of 4)
constexpr int kWarps = 8;                // of one program
constexpr int kBlock = 8;                // keys per candidate block

struct Args {
  const half* q;               // [rows, 32, 128]
  const half* w;               // [rows, 32]
  const half* keys;            // [n_keys, 128]
  const int32_t* candidates;   // [rows, candidate_stride]: key blocks, -1 for none
  const int64_t* positions;    // [rows]: a row sees the first (position + 1) / ratio keys
  half* out;                   // [rows, out_stride]
  int64_t n_keys, candidate_stride, out_stride;
  int rows, blocks, ratio;
  int rounds;                  // 64-key tiles per warp of a program
};

// out[r, 8 b + i] = row r's index score of key 8 candidates[r, b] + i; slots without a visible key are not written.
cudaError_t launch(const Args& args, cudaStream_t stream);

}  // namespace ds41_pool_scores
