// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1 routed-expert prefill on the friend's TurboMind lattice path (1Cat-vLLM patch 140 + 340), the
// glue kernels. Ported from patch 140's Triton kernels (local_ds41_pf_moe.py: _pf_rows, _pf_tile_lists,
// _pf_swiglu, _pf_combine) with the same expressions and rounding points; TensorFold changes for the EP2 x ETP4
// layout: routes outside this rank's expert half (probability 0) are sorted behind a sentinel expert E, so
// offsets[E] = valid routes; the SwiGLU skips rows >= offsets[E] and the combine skips their positions (they
// contribute exactly +/-0 in the reference). No host synchronization.
// Launches on raw pointers (ds41_lattice_moe_launch.h); tensor checks, guard and stream: ds41_lattice_moe.cpp.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <type_traits>
#include "ds41_lattice_moe_launch.h"

namespace {

// rows[p] = token of sorted route p; inverse[order[p]] = p (patch 140 _pf_rows).
__global__ void rows_kernel(const int64_t* order, int32_t* rows, int32_t* inverse, int64_t routes, int top) {
  const int64_t p = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p >= routes) return;
  const int64_t o = order[p];
  rows[p] = int32_t(o / top);
  inverse[o] = int32_t(p);
}

// Per tile of `tile` experts: the local indices of its experts that have routes, ascending (patch 140
// _pf_tile_lists). One warp-sized sequential scan per tile (<= 384 experts).
__global__ void tile_lists_kernel(const int32_t* offsets, int32_t* lists, int32_t* counts, int experts, int tile) {
  const int t = blockIdx.x;
  if (threadIdx.x != 0) return;
  int used = 0;
  for (int local = 0; local < tile; ++local) {
    const int e = t * tile + local;
    if (e >= experts) break;
    if (offsets[e + 1] > offsets[e]) lists[t * tile + used++] = local;
  }
  counts[t] = used;
}

// hidden[p] = fp16((silu(min(g, L)) * clamp(u, -L, L)) * w[order[p]]) for p < offsets[E]; proj rows are gate|up
// interleaved (column 2c gate, 2c + 1 up). silu(g) = g / (1 + expf(-g)) with IEEE division; no FMA contraction
// (patch 140 _pf_swiglu, enable_fp_fusion=False, libdevice expf).
// TensorFold: proj is FP32 (the exact path: gate/up unrounded into the SwiGLU).
__global__ void swiglu_kernel(const float* proj, const float* weights, const int64_t* order, const int32_t* valid,
                              half* hidden, int width, float limit) {
  const int64_t p = blockIdx.x;
  if (p >= *valid) return;
  const float w = weights[order[p]];
  for (int c = blockIdx.y * blockDim.x + threadIdx.x; c < width; c += gridDim.y * blockDim.x) {
    float g = proj[p * 2 * width + 2 * c];
    float u = proj[p * 2 * width + 2 * c + 1];
    g = g > limit ? limit : g;
    u = u < -limit ? -limit : u;
    u = u > limit ? limit : u;
    const float s = __fdiv_rn(g, __fadd_rn(1.0f, expf(-g)));
    hidden[p * width + c] = __float2half_rn(__fmul_rn(__fmul_rn(s, u), w));
  }
}

// Sum FP32 down[inverse[t * top + j]] in ascending j, skipping positions >= offsets[E].
// Store half for ordinary lattice calls or keep FP32 in the SP collective send.
// (patch 140 _pf_combine). Eight columns per thread.
template <typename Result>
__global__ void combine_kernel(const half* down, const int32_t* inverse, const int32_t* valid, Result* out,
                               int64_t tokens, int hidden, int top) {
  const int chunks = hidden / 8;
  const int32_t limit = *valid;
  if constexpr (std::is_same_v<Result, float>) {
    if (limit < 0 || limit > tokens * top) __trap();
  }
  for (int64_t at = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; at < tokens * chunks;
       at += int64_t(gridDim.x) * blockDim.x) {
    const int64_t t = at / chunks;
    const int c = int(at % chunks) * 8;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int j = 0; j < top; ++j) {
      const int32_t p = inverse[t * top + j];
      if constexpr (std::is_same_v<Result, float>) {
        if (p < 0 || p >= tokens * top) __trap();
      }
      if (p >= limit) continue;
      const uint4 raw = *reinterpret_cast<const uint4*>(down + int64_t(p) * hidden + c);
      const half* v = reinterpret_cast<const half*>(&raw);
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = __fadd_rn(acc[i], __half2float(v[i]));
    }
    if constexpr (std::is_same_v<Result, half>) {
      __align__(16) half h[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) h[i] = __float2half_rn(acc[i]);
      *reinterpret_cast<uint4*>(out + t * hidden + c) = *reinterpret_cast<const uint4*>(h);
    } else {
      auto* vec = reinterpret_cast<float4*>(out + t * hidden + c);
      vec[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
      vec[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
    }
  }
}

}  // namespace

namespace tensorfold::ds41_lattice_moe {

cudaError_t rows(const int64_t* order, int32_t* rows, int32_t* inverse, int64_t routes, int top, cudaStream_t stream) {
  rows_kernel<<<unsigned((routes + 255) / 256), 256, 0, stream>>>(order, rows, inverse, routes, top);
  return cudaGetLastError();
}

cudaError_t tile_lists(const int32_t* offsets, int32_t* lists, int32_t* counts, int64_t tiles, int experts, int tile,
                       cudaStream_t stream) {
  tile_lists_kernel<<<unsigned(tiles), 32, 0, stream>>>(offsets, lists, counts, experts, tile);
  return cudaGetLastError();
}

cudaError_t swiglu(const float* proj, const float* weights, const int64_t* order, const int32_t* valid, half* hidden,
                   int64_t routes, int width, float limit, cudaStream_t stream) {
  const dim3 grid(unsigned(routes), unsigned((width + 255) / 256));
  swiglu_kernel<<<grid, 256, 0, stream>>>(proj, weights, order, valid, hidden, width, limit);
  return cudaGetLastError();
}

template <typename Result>
cudaError_t combine_into(const half* down, const int32_t* inverse, const int32_t* valid, Result* out, int64_t tokens,
                         int hidden, int top, cudaStream_t stream) {
  const int64_t work = tokens * (hidden / 8);
  combine_kernel<Result><<<unsigned(std::min<int64_t>((work + 255) / 256, 65535)), 256, 0, stream>>>(
      down, inverse, valid, out, tokens, hidden, top);
  return cudaGetLastError();
}

cudaError_t combine(const half* down, const int32_t* inverse, const int32_t* valid, half* out, int64_t tokens,
                    int hidden, int top, cudaStream_t stream) {
  return combine_into(down, inverse, valid, out, tokens, hidden, top, stream);
}

cudaError_t combine_fp32(const half* down, const int32_t* inverse, const int32_t* valid, float* out, int64_t tokens,
                         int hidden, int top, cudaStream_t stream) {
  return combine_into(down, inverse, valid, out, tokens, hidden, top, stream);
}

}  // namespace tensorfold::ds41_lattice_moe
