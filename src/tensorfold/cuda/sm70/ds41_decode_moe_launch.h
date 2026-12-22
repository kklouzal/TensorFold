// SPDX-License-Identifier: Apache-2.0
// Torch-free launch API of the DeepSeek-V4.1 SM70 decode MoE (ds41_decode_moe.cu kernels; ds41_decode_moe.cpp
// validates the tensors and binds the ops). Launchers only enqueue on `stream` and leave the CUDA launch error
// to the binding's C10_CUDA_KERNEL_LAUNCH_CHECK, which follows them exactly where the ops always checked (an
// experts call enqueues prep, gate/up, down and combine before its one check).
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>
#include <utility>
#include <vector>

namespace tensorfold::ds41_decode_moe {

constexpr int kTopK = 6;
constexpr int kMaxRoutes = 64 * kTopK;  // 384
constexpr int kMaxExperts = 1024;
constexpr int kEtp4Intermediate = 576, kEtp2Intermediate = 1152, kEtp1Intermediate = 2304;
constexpr int kGateUpVariants = 28, kDownVariants = 36;
constexpr int kWideGateUp = 4, kWideDown = 4;
enum class DownStorage { raw, compact, padded };

inline int block_bytes_of(int type) { return type == 16 ? 66 : type == 17 ? 74 : 56; }

// Workspace bytes of the 576 (ETP4) / 1152 (ETP2) layout; any other width: the 2304 (ETP1) layout.
int64_t workspace_bytes(int intermediate);
// Byte offset in it of the routes' FP16 output rows [M * 6, 5120]: down's output, which combine sums.
int64_t partial_offset(int intermediate);
// {byte offset, entries of 8 bytes} in it of the IQ2_XXS, IQ2_XS and IQ1_M codebooks and the sign table.
std::vector<std::pair<int64_t, int64_t>> tables(int intermediate);
// The plan chunk of a (gate/up, down) variant pair, and whether a fragment down reader is built for a variant.
int chunk_of(int gate_up_variant, int down_variant);
bool supports_fragment_variant(int type, int variant);
// [gate/up: 0, chunk, fused (32-row CTAs)] per variant, then [down: 1, chunk, 0] per variant.
std::vector<std::vector<int64_t>> variants();

// `ws`: the workspace base (256-byte aligned, workspace_bytes(width) bytes); m rows, routes = m * 6.
void launch_init(uint8_t* ws, int width, cudaStream_t stream);
void launch_prep(uint8_t* ws, int width, const void* x, const int32_t* ids, const float* probabilities, int m,
                 int experts, int chunk, cudaStream_t stream);
void launch_gate_up(uint8_t* ws, int width, const float* probabilities, int routes, const uint8_t* gate,
                    const uint8_t* up, int stride, int type, int variant, cudaStream_t stream);
void launch_down(uint8_t* ws, int width, DownStorage storage, int routes, const uint8_t* down, int row_stride,
                 int type, int left, int variant, cudaStream_t stream);
void launch_combine(uint8_t* ws, int width, void* out, const float* probabilities, int m, cudaStream_t stream);
void launch_combine_shared(uint8_t* ws, int width, float* out, const float* probabilities, const void* shared,
                           const int64_t* round_routed, int m, cudaStream_t stream);

}  // namespace tensorfold::ds41_decode_moe
