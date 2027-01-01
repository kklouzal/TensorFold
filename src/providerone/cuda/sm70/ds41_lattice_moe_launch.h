// SPDX-License-Identifier: Apache-2.0
// The torch-free launch interface of the DeepSeek-V4.1 lattice prefill MoE glue kernels (ds41_lattice_moe.cu);
// tensor checks, device guard and current stream are in ds41_lattice_moe.cpp. Each returns the launch's
// cudaGetLastError().
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace providerone::ds41_lattice_moe {

constexpr int kTop = 6;              // routes of a token
constexpr int kMaxExperts = 512;     // one block lists the tiles, a thread an expert
constexpr int kMaxTokens = 16384;    // a block of the grouping launch marks 3 bits a route in shared memory

// Places for the routes of `tokens` rows, grouped by expert: route r = kTop * token + j belongs to expert ids[r], in
// [0, experts), or to none if probabilities[r] is 0 (its id then counts for nothing). offsets[e], e <= experts: the first place
// of expert e; an expert's routes follow in ascending r, and those of no expert from offsets[experts] on. inverse[r]: the
// place of r. For the places p < offsets[experts]: the token rows[p] and the probability weights[p] of the route there; the
// other entries of both are not written.
cudaError_t group(const int32_t* ids, const float* probabilities, int tokens, int experts, int32_t* offsets, int32_t* rows,
                  float* weights, int32_t* inverse, cudaStream_t stream);
// The GEMMs' tiles for the places of `experts` (at most kMaxExperts) experts, in the form of ds41_lattice/ds41kern_launch.h: pairs
// of ints, their number and 0, then each tile's first place and its expert * 256 + its rows. At most offsets[experts] / 48 (its
// greatest height) + experts tiles.
cudaError_t tiles(const int32_t* offsets, int experts, int32_t* tiles, cudaStream_t stream);

// out[t] = fp16((routed[t] + out[t]) * scale) for the rows t < tokens of `hidden` columns, a multiple of 8: routed[t] is the
// sum of down[inverse[kTop * t + j]] in ascending j without the places from *valid on, in FP32 and, unless `exact`, rounded
// to FP16. Rows are 16-byte aligned, `inverse` is 8-byte aligned.
cudaError_t combine(const half* down, const int32_t* inverse, const int32_t* valid, half* out, int tokens, int hidden,
                    float scale, bool exact, cudaStream_t stream);

// Whose weights a bank holds: gate or up, or an ETP4 rank's down fragments, in the order of ds41_expert_planes.cuh; or
// whole-block GGUF rows (down at ETP2 / ETP1).
enum class Bank { gate_up, fragments, rows };

// Sets *error where the 32-value chunks [0, chunks) of a row of banks [experts, rows, row_bytes] hold a weight that is not
// finite in FP16 (type 16, 17 or 29); chunk 0 starts 32 * before values into the row's first GGUF block.
cudaError_t check(int type, Bank from, const uint8_t* banks, int64_t experts, int rows, int row_bytes, int before, int chunks,
                  int32_t* error, cudaStream_t stream);

}  // namespace providerone::ds41_lattice_moe
