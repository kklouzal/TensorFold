// SPDX-License-Identifier: Apache-2.0
// TensorFold: the torch-free launch interface of the ds41kern lattice GEMM wrappers (ds41kern_op.cu). The tensor
// checks, device guard and current stream live in ds41kern_op.cpp; ds41kern_op.cu owns the per-device TurboMind
// kernel cache and the launches on raw pointers. Callers validate decoder (16, 17, 29), variant range and device
// index before calling.
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>
#include <string>

namespace ds41kern {

constexpr int kMaxDevices = 16;
constexpr int kVariants = 5;      // canonical-bank variants
constexpr int kRowVariants = 13;   // gate|up variants that decode the GGUF fields
constexpr int kDownVariants = 17;  // GGUF down variants (0-2 ETP4 fragments, 3-5 whole-block rows)

enum class Status : int { kOk = 0, kNotBuilt, kLaunchFailed };

// The canonical-bank grouped GEMM: out[m, n] (FP32 for variants 0/1, else FP16) of input rows (or input[a_indices]).
Status lattice_gemm(int device, int64_t decoder, int64_t variant, int64_t swizzle, int m, int n, int k,
                    int num_experts, int group_size, bool float_out, const void* input, int input_stride,
                    const int* a_indices, const int* offsets, const void* weight_ptrs, const void* stats_ptrs,
                    void* out, int out_stride, cudaStream_t stream);

// The gate|up GEMM over the experts' GGUF fields: FP32 out[m, n]; second: int64 [E] up banks.
Status lattice_gemm_rows(int device, int64_t decoder, int64_t variant, int64_t swizzle, int m, int n, int k,
                         int num_experts, int group_size, const void* input, int input_stride, const int* a_indices,
                         const int* offsets, const void* rows, const int64_t* second, void* out, int out_stride,
                         cudaStream_t stream);

// The down GEMM straight from the GGUF fields: FP16 out[m, 5120] of contiguous input [m, k].
Status lattice_gemm_down(int device, int64_t decoder, int64_t variant, int64_t swizzle, int m, int k,
                         int num_experts, int group_size, const void* input, const int* offsets, const void* table,
                         void* out, cudaStream_t stream);

// Kernel descriptions (name, tiles, smem, occupancy, registers) of one built variant.
Status variant_name(int device, int64_t decoder, int64_t variant, std::string* name);
Status row_variant_name(int device, int64_t decoder, int64_t variant, std::string* name);
Status down_variant_name(int device, int64_t decoder, int64_t variant, std::string* name);

}  // namespace ds41kern
