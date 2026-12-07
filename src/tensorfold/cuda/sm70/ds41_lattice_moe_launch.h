// SPDX-License-Identifier: Apache-2.0
// The torch-free launch interface of the DeepSeek-V4.1 lattice prefill MoE glue kernels (ds41_lattice_moe.cu);
// tensor checks, device guard and current stream are in ds41_lattice_moe.cpp. Each returns the launch's
// cudaGetLastError().
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace tensorfold::ds41_lattice_moe {

cudaError_t rows(const int64_t* order, int32_t* rows, int32_t* inverse, int64_t routes, int top, cudaStream_t stream);
cudaError_t tile_lists(const int32_t* offsets, int32_t* lists, int32_t* counts, int64_t tiles, int experts, int tile,
                       cudaStream_t stream);
cudaError_t swiglu(const float* proj, const float* weights, const int64_t* order, const int32_t* valid, half* hidden,
                   int64_t routes, int width, float limit, cudaStream_t stream);
cudaError_t combine(const half* down, const int32_t* inverse, const int32_t* valid, half* out, int64_t tokens,
                    int hidden, int top, cudaStream_t stream);
cudaError_t combine_fp32(const half* down, const int32_t* inverse, const int32_t* valid, float* out, int64_t tokens,
                         int hidden, int top, cudaStream_t stream);

}  // namespace tensorfold::ds41_lattice_moe
