// SPDX-License-Identifier: Apache-2.0
// The torch-free launch interface of the DeepSeek-V4.1 lattice prefill MoE glue kernels (ds41_lattice_moe.cu);
// tensor checks, device guard and current stream are in ds41_lattice_moe.cpp. Each returns the launch's
// cudaGetLastError().
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace providerone::ds41_lattice_moe {

cudaError_t rows(const int64_t* order, int32_t* rows, int32_t* inverse, int64_t routes, int top, cudaStream_t stream);
cudaError_t swiglu(const float* proj, const float* weights, const int64_t* order, const int32_t* valid, half* hidden,
                   int64_t routes, int width, float limit, cudaStream_t stream);
cudaError_t combine(const half* down, const int32_t* inverse, const int32_t* valid, half* out, int64_t tokens,
                    int hidden, int top, cudaStream_t stream);
cudaError_t combine_fp32(const half* down, const int32_t* inverse, const int32_t* valid, float* out, int64_t tokens,
                         int hidden, int top, cudaStream_t stream);

// Whose weights a bank holds: gate or up, or an ETP4 rank's down fragments, in the order of ds41_expert_planes.cuh; or
// whole-block GGUF rows (down at ETP2 / ETP1).
enum class Bank { gate_up, fragments, rows };

// Sets *error where the 32-value chunks [0, chunks) of a row of banks [experts, rows, row_bytes] hold a weight that is not
// finite in FP16 (type 16, 17 or 29); chunk 0 starts 32 * before values into the row's first GGUF block.
cudaError_t check(int type, Bank from, const uint8_t* banks, int64_t experts, int rows, int row_bytes, int before, int chunks,
                  int32_t* error, cudaStream_t stream);

}  // namespace providerone::ds41_lattice_moe
