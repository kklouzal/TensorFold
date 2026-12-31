// Torch-free launch API of the DeepSeek-V4.1 candidate-pool prompt scores (ds41_pool_scores.cu); the tensor checks,
// device guard and stream live in ds41_pool_scores.cpp. Operands must outlive stream completion.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <cstdint>

namespace ds41_pool_scores {

constexpr int kDim = 128, kHeads = 32;   // index key width; all TP8 ranks' index heads of a row (8 groups of 4)

// out[r, j] = the row's index score at candidate slot j; slots without a visible position are not written.
cudaError_t launch(const __half* q, const __half* weights, const __half* keys, int64_t n_keys, const int32_t* candidates,
                   int64_t candidate_stride, int block, const int64_t* positions, int ratio, __half* out,
                   int64_t out_stride, int rows, int slots, cudaStream_t stream);

}  // namespace ds41_pool_scores
