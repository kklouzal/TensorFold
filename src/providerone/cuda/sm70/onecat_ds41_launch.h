// SPDX-License-Identifier: Apache-2.0
// Torch-free launch API of the DeepSeek-V4.1 routed-expert integer-dot operators (onecat_ds41.cu kernels;
// onecat_ds41.cpp validates the tensors, picks the device and stream and binds the ops). Each launcher enqueues
// its kernels on `stream` and returns cudaGetLastError() (the ops' launch check).
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

namespace providerone::onecat_ds41 {

constexpr int kHidden = 5120, kRows = 576, kTop = 6;
constexpr int kQ8_1Bytes = 36;  // sizeof(Q8_1) (asserted in onecat_ds41.cu)

// FP16 [rows, k] -> Q8_1 [rows, k / 32].
cudaError_t launch_quantize_q8_1(void* out, const void* input, int64_t rows, int64_t k, cudaStream_t stream);
// FP16 [rows, 6, 2, 576] projections x FP32 [rows, 6] probabilities -> Q8_1 [rows, 6, 18].
cudaError_t launch_swiglu_q8(void* out, const void* projection, const float* probabilities, int64_t rows,
                             cudaStream_t stream);
cudaError_t launch_shared_swiglu(void* out, const void* gate, const void* up, int rows, int columns, int64_t stride,
                                 cudaStream_t stream);
// ids: int32 (ids32) or int64 [routes / 6, 6]; gate/up [experts, 576, row_bytes]; out FP16 [M, 6, 2, 576].
cudaError_t launch_gate_up(int type, bool ids32, void* out, const void* activation, const void* ids,
                           const uint8_t* gate, const uint8_t* up, int64_t routes, int64_t row_bytes,
                           int64_t experts, cudaStream_t stream);
// The M6 IQ1_M schedule; compact int32 [6, 6] and mode int32 [1] are its device scratch.
cudaError_t launch_gate_adaptive(bool ids32, void* out, const void* activation, const void* ids, const uint8_t* gate,
                                 const uint8_t* up, int64_t routes, int64_t row_bytes, int64_t experts,
                                 int32_t* compact, int* mode, cudaStream_t stream);
// Q8_1 [rows, 6, 18] input, weights [experts, n, row_bytes] -> FP16 [rows, n].
cudaError_t launch_down(int type, bool ids32, void* out, const void* input, const void* ids, const uint8_t* weights,
                        int64_t rows, int64_t n, int64_t row_bytes, int64_t experts, int left, cudaStream_t stream);
// GGML type 8/13/16/17/20/29 rows [rows, row_bytes] -> FP16 [rows, cols].
cudaError_t launch_dequantize(int type, const uint8_t* packed, void* out, int64_t rows, int64_t row_bytes,
                              int64_t cols, cudaStream_t stream);

}  // namespace providerone::onecat_ds41
