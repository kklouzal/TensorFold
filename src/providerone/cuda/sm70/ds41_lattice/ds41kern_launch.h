// SPDX-License-Identifier: Apache-2.0
// ProviderOne: the torch-free launch interface of the grouped expert GEMMs (ds41kern_op.cu). The tensor checks, device
// guard and current stream live in ds41kern_op.cpp; ds41kern_op.cu owns the per-device TurboMind kernel cache and the
// launch on raw pointers.
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

namespace ds41kern {

constexpr int kMaxDevices = 16;
constexpr int kMaxTile = 48;  // rows; the tiles are 8, 16, 24, 32 and 48 rows high (ds41kern_variants.cuh)

// The weights a GEMM decodes (gguf_rows.cuh): gate and up of an expert as interleaved columns, or down from an ETP4
// rank's fragments, both in the order of ../ds41_expert_planes.cuh, or down from whole-block GGUF rows (ETP2 / ETP1).
enum class Weights : int { gate_up, fragments, rows };

enum class Status : int { kOk = 0, kNotBuilt, kLaunchFailed };

// For every expert e and r in [offsets[e], offsets[e + 1]): the n sums p = x[rows ? rows[r] : r, :] @ weights(e)^T, and out[r, :]
// = p in FP16, or for gate_up their n / 2 SwiGLU values times scales[r] in FP16 (SwiGlu, ds41kern_variants.cuh). type: 16, 17
// or 29; device below kMaxDevices. table: per expert 16 bytes, the bank's address and an int64 that says where in it the
// weights are (gguf_rows.cuh). second (per expert the address of up), rows and scales: gate_up only.
Status grouped_gemm(int device, int type, Weights from, int tile, int m, int n, int k, int experts, const void* x,
                    int x_stride, const int* rows, const int* offsets, const void* table, const int64_t* second,
                    const float* scales, void* out, cudaStream_t stream);

}  // namespace ds41kern
