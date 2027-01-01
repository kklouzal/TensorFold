// SPDX-License-Identifier: Apache-2.0
// ProviderOne: the torch-free launch interface of the grouped expert GEMMs (ds41kern_op.cu). The tensor checks, device
// guard and current stream live in ds41kern_op.cpp.
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

namespace ds41kern {

// The rows of the GEMMs' tiles: as many of the greatest as an expert's places fill, then the lowest that holds the rest.
inline constexpr int kHeights[] = {8, 16, 32, 48};

// The weights a GEMM decodes (gguf_rows.cuh): gate and up of an expert as interleaved columns, or down from an ETP4
// rank's fragments, both in the order of ../ds41_expert_planes.cuh, or down from whole-block GGUF rows (ETP2 / ETP1).
enum class Weights : int { gate_up, fragments, rows };

// For the places p of every tile: the n sums s = x[rows ? rows[p] : p, :] @ weights(expert)^T, and out[p, :] = s in FP16, or
// for gate_up their n / 2 SwiGLU values times scales[p] (ds41kern_tiles.cuh). tiles: pairs of ints, first their number and 0,
// then each tile's first place and its expert * 256 + its rows, which have consecutive places; `slots`, at least their number,
// is what the host knows of it. type: 16, 17 or 29. table: per expert 16 bytes, the bank's address and an int64 that says where
// in it the weights are (gguf_rows.cuh). second (per expert the address of up), rows and scales: gate_up only.
void grouped_gemm(int type, Weights from, int slots, const int* tiles, int n, int k, const void* x, int x_stride, const int* rows,
                  const void* table, const int64_t* second, const float* scales, void* out, cudaStream_t stream);

}  // namespace ds41kern
