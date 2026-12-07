// Torch-free launch API of the DeepSeek-V4.1 FP32-coefficient projections (ds41_gate.cu); the tensor checks,
// device guard and stream live in ds41_gate.cpp. Each launcher returns the CUDA launch error state after its
// last launch (stopping after the first failed one); operands must outlive stream completion.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <cstdint>

namespace ds41_gate {

constexpr int kBlock = 1024;                // gate_blocks K block (ds41_gate.cu BLOCK)
constexpr int kRowsBn = 64, kRowsKc = 512;  // rows_parts output columns per CTA / K per split
constexpr int kTensorBn = 64, kTensorKAlign = 64;

// parts [K / 1024, M, N] -> out [M, N] FP32. known = false: (rt, eb) is not an instantiated tile, nothing launched.
cudaError_t launch_projection(bool bf16, int64_t rt, int64_t eb, const __half* x, const void* weight,
                              float* parts, float* out, int m, int n, int k, cudaStream_t stream, bool& known);

// mt 16 / 32 / 64 row tile (ds41_rows_projection's choice by M); out1 null with one weight.
cudaError_t launch_rows(const __half* x, const uint16_t* w0, const uint16_t* w1, float* parts, float* out0,
                        float* out1, int64_t m, int64_t k, int64_t n0, int64_t ntot, int64_t splits, int mt,
                        cudaStream_t stream);

cudaError_t launch_tensor_rows(const __half* x, int64_t m, int64_t k, const uint16_t* w0, const uint16_t* w1,
                               int64_t n0, int64_t n1, float scale0, float scale1, float* out0, float* out1,
                               cudaStream_t stream);

}  // namespace ds41_gate
