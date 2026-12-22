// Torch-free launch API of the DeepSeek-V4.1 Engram row lookup (ds41_engram.cu); the tensor checks, device guard and
// stream live in ds41_engram.cpp. Operands must outlive stream completion.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <cstdint>

namespace ds41_engram {

constexpr int kHeads = 24;                          // hashed rows of a token in one table
constexpr int kRowBytes = 144, kRowValues = 256;    // IQ4_NL: 8 blocks of an FP16 scale and 32 4-bit codes

struct Args {
  const int64_t* ids;       // [tokens, stride]: each token's kHeads row ids first
  const uint8_t* table;     // [rows, 144], 16-byte aligned: device memory or mapped host memory
  __half* out;              // [tokens, 24 * 256], 16-byte aligned
  int64_t rows, stride;
  int tokens;
};

// out[t, h] = the decoded row ids[t, h], zeros for an id outside [0, rows).
cudaError_t launch(const Args& args, cudaStream_t stream);

}  // namespace ds41_engram
