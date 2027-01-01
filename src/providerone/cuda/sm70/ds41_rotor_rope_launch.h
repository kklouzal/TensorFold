// Torch-free launch API of the DeepSeek-V4.1 H64 prompt-row chains (ds41_rotor_rope.cu); the tensor checks, device
// guard and stream live in ds41_rotor_rope.cpp.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <cstdint>

namespace ds41_rotor {

enum Load { kScalar = 0, kStaged = 1 };
// Warps per CTA (ds41_rotor_rope.cu); the host bound on blocks keeps the grid's rounding inside int.
constexpr int WARPS = 8;
constexpr int TURN_THREADS = 128;

// x FP16 [T, heads, 512] with element strides x_row / x_head / x_col; returns the launch's cudaGetLastError().
cudaError_t rows_launch(bool output, int load, const __half* x, const float* cs, const bool* valid, __half* out,
                        int* status, int blocks, int heads, int64_t x_row, int64_t x_head, int64_t x_col,
                        int64_t valid_stride, int layer, cudaStream_t stream);

// The RoPE alone of contiguous FP16 [rows, heads, 512], 8-byte aligned, rows * heads > 0. back: turned back and then FP8
// (groups of 32). Else turned, and `fp8`, if not null, gets their FP8. valid [rows]: another row is one of zeros.
cudaError_t turn_launch(bool back, const __half* x, const float* cs, const bool* valid, __half* out, __half* fp8, int rows,
                        int heads, int layer, cudaStream_t stream);

}  // namespace ds41_rotor
