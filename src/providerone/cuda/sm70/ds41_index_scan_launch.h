// Torch-free launch API of the DeepSeek-V4.1 prompt index scan (ds41_index_scan.cu); the tensor checks, device guard
// and stream live in ds41_index_scan.cpp. Operands must outlive stream completion.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <cstdint>

namespace ds41_index_scan {

constexpr int kDim = 128, kHeads = 32;    // index key width; all TP8 ranks' index heads of a row (8 groups of 4)
constexpr int kRows = 4, kWarps = 8, kKeys = 64;    // one program: rows, warps, and the keys a warp scores at a time
constexpr int kBlock = 8;                 // keys per block of the block maxima

struct Args {
  const half* q;            // [rows, 32, 128]
  const half* w;            // [rows, 32]
  const half* keys;         // [>= width, 128]
  const int32_t* lengths;   // [rows]: visible keys, at most width
  half* out;                // [rows, out_stride]
  int64_t out_stride;
  int rows, width;
  int rounds;               // 64-key tiles per warp of a program
};

// out[r, n] = the score of key n < lengths[r], or with ``blocks`` out[r, b] = the maximum of block b's visible keys;
// nothing past them is written.
cudaError_t launch(const Args& args, bool blocks, cudaStream_t stream);

}  // namespace ds41_index_scan
