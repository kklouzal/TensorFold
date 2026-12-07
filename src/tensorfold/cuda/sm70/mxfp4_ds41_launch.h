// Host <-> device interface of the DeepSeek-V4.1 MXFP4 routed experts (mxfp4_ds41.cu: kernels and numerics;
// mxfp4_ds41.cpp: tensor checks and dispatch). Torch-free so the kernel translation unit skips the Torch headers.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace tensorfold::mxfp4_ds41 {


constexpr int kWarps = 8;
constexpr int kChunk = 4;           // routes per unit (one expert)
constexpr int kMaxRoutes = 4096;    // plan_kernel shared memory bound
constexpr int kMaxExperts = 1024;
// The default per-block shared-memory limit (no opt-in attribute) covers the dynamic activation rows
// (2 * K * kChunk bytes) plus each kernel's static E2M1 table: K <= 6112.
constexpr int64_t kMaxRowBytes = 48 * 1024 - 16 * sizeof(float);

// Each launcher enqueues one kernel on `stream` and returns cudaGetLastError().
// plan_kernel: one block of 256 threads, (routes + 2 * experts) ints of dynamic shared memory.
cudaError_t launch_plan(int* ws, const int* ids, int64_t routes, int64_t experts, cudaStream_t stream);
// gate_up_kernel: grid (n / kWarps, routes), k * 2 * kChunk bytes of dynamic shared memory.
cudaError_t launch_gate_up(half* inter, const half* x, const int* ws, const uint8_t* gate, const uint8_t* gate_s,
                           const uint8_t* up, const uint8_t* up_s, int64_t n, int64_t k, int64_t top, int64_t routes,
                           cudaStream_t stream);
// down_kernel<partials>: grid (hidden / kWarps, routes); out is FP32 [top, M, H] planes or FP16 [routes, H] rows.
cudaError_t launch_down(bool partials, void* out, const half* inter, const int* ws, const uint8_t* down,
                        const uint8_t* down_s, int64_t hidden, int64_t k, int64_t top, int64_t routes,
                        cudaStream_t stream);
// combine_kernel / finish_partials_kernel: `blocks` x `threads` over `elements` outputs.
cudaError_t launch_combine(int blocks, int threads, half* out, const half* route_rows, const int* ids,
                           const float* probs, int64_t elements, int hidden, int top, cudaStream_t stream);
cudaError_t launch_finish_partials(int blocks, int threads, float* out, const float* planes, const int64_t* ids,
                                   const float* probs, int64_t elements, int64_t hidden, int top, int experts,
                                   cudaStream_t stream);

}  // namespace tensorfold::mxfp4_ds41
