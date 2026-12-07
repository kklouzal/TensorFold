// Torch-free launch API of the SM70 packed Q4 codec kernels (rotorquant_q4.cu). Tensor checks, dtype selection,
// streams and the bindings live in rotorquant_q4_bindings.cpp. Every launcher returns cudaGetLastError() after
// its (possibly empty) launch; `half_*` selects FP16 over FP32 values, unknown codecs launch nothing.
#pragma once
#include <cuda_runtime_api.h>
#include <cstdint>

namespace tf_rq4_launch {

cudaError_t encode(bool half_input, int codec, bool trap_on_error, const void* x, uint8_t* codes, float* scales,
                   const void* position, bool position64, int* status, const int* valid, int rows, int heads,
                   int dim, int64_t source_stride, int64_t capacity, int error, int layer, cudaStream_t stream);
// ring != nullptr also mirrors each live row into ring slot `slots[row]` (scratch = ring slots).
cudaError_t pack_h64(bool half_input, const void* x, const bool* valid, uint8_t* out, int* status,
                     int64_t source_row, int64_t source_col, int64_t valid_stride, int layer, uint8_t* ring,
                     const int64_t* positions, const int* slots, int scratch, int blocks, cudaStream_t stream);
cudaError_t rotate(bool half_input, bool half_output, int codec, bool trap_on_error, const void* x, void* out,
                   int* status, const int* valid, int rows, int heads, int dim, int64_t source_stride, bool inverse,
                   int error, int layer, cudaStream_t stream);
cudaError_t rotate_h64(bool half_values, const void* x, const bool* valid, void* out, int* status, int blocks,
                       int heads, int dim, int64_t source_row, int64_t source_head, int64_t source_col,
                       int64_t valid_stride, bool inverse, int layer, cudaStream_t stream);
cudaError_t decode(bool half_output, int codec, const uint8_t* codes, const float* scales, void* out, int* status,
                   const int* valid, int rows, int heads, int dim, bool inverse, int error, int layer,
                   cudaStream_t stream);
cudaError_t copy(const uint8_t* x, uint8_t* target, const void* position, bool position64, int* status,
                 const int* valid, int rows, int64_t capacity, int64_t source_stride, int64_t row_bytes, int layer,
                 cudaStream_t stream);

}  // namespace tf_rq4_launch
