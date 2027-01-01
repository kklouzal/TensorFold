// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// DeepSeek-V4.1 routed-expert integer-dot operators, adapted from
// 1CatAI/1Cat-vLLM 4d57473db67e csrc/sm70_turbomind/ops/gguf_dp4a_sm70.cu
// (quantize_q8, v41_swiglu_q8, v41_shared_swiglu, gate_up, v41_gate_reuse/v41_reuse_plan,
// raw_down_unroute). Changes, none in arithmetic:
//  * only the V4.1 instantiations (IQ2_XXS 16, IQ2_XS 17, IQ1_M 29; FP16
//    unactivated gate/up; Q8_1 tiled down; adaptive reuse for IQ1_M only);
//  * a route whose expert id is outside [0, E) traps instead of reading
//    outside the bank (upstream checked this only in v41_reuse_plan);
//  * down has unit route weights built in: upstream's caller passes ones, and
//    x * 1.f == x (also inside a contracted FMA), so the sums are identical;
//  * host checks also require the alignment the kernels' word loads assume;
//  * v41_shared_swiglu takes rows with a stride: gate and up may lie side by side in one matrix.
// dequantize_kernel is ProviderOne-owned, written from ggml-quants.c's
// reference dequantize_row_* (MIT) with explicit FP32 rounding per operation.
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdint>
#include "onecat_ds41_dp4a.cuh"
#include "onecat_ds41_launch.h"

namespace {
using providerone::onecat_ds41::Q8_1;
using providerone::onecat_ds41::V41IntegerGroup;
template <int Type>
using LatticeDot = providerone::onecat_ds41::V41LatticeDot<Type>;
using providerone::onecat_ds41::quantize_q8_1_warp;

using providerone::onecat_ds41::kHidden;
using providerone::onecat_ds41::kRows;
using providerone::onecat_ds41::kTop;
static_assert(sizeof(Q8_1) == providerone::onecat_ds41::kQ8_1Bytes);

__global__ void quantize_q8(Q8_1* out, const half* input, int k) {
  const int column = blockIdx.x * blockDim.x + threadIdx.x;
  if (column >= k) return;
  const float value = __half2float(input[int64_t(blockIdx.y) * k + column]);
  const int group = blockIdx.y * (k / 32) + column / 32;
  quantize_q8_1_warp(out + group, value);
}

__device__ float v41_swiglu(float gate, float up, float probability) {
  gate = gate > 10.f ? 10.f : gate;
  up = up > 10.f ? 10.f : up;
  up = up < -10.f ? -10.f : up;
  const float activated = __fdiv_rn(gate, __fadd_rn(1.f, expf(-gate)));
  return __fmul_rn(__fmul_rn(activated, up), probability);
}

__global__ void v41_swiglu_q8(Q8_1* out, const half* projection,
                              const float* probabilities) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= 576)
    return;  // Entire inactive warps; the 32-lane Q8 group stays full.
  const int route = blockIdx.y;
  const float gate = __half2float(projection[int64_t(route) * 1152 + col]);
  const float up = __half2float(projection[int64_t(route) * 1152 + 576 + col]);
  // Retain the FP16 down-input boundary before computing Q8_1 bytes.
  const float value =
      __half2float(__float2half_rn(v41_swiglu(gate, up, probabilities[route])));
  quantize_q8_1_warp(out + route * 18 + col / 32, value);
}

// A block a row (or a part of one): gate and up have `stride` values a row, out `columns`.
__global__ void v41_shared_swiglu(half* out, const half* gate, const half* up,
                                  int columns, int64_t stride) {
  const int column = blockIdx.x * blockDim.x + threadIdx.x;
  if (column >= columns) return;
  const int64_t row = blockIdx.y;
  out[row * columns + column] = __float2half_rn(v41_swiglu(
      __half2float(gate[row * stride + column]), __half2float(up[row * stride + column]), 1.f));
}

template <class Index>
__device__ __forceinline__ void require_expert(Index expert, int experts) {
  if (expert < 0 || expert >= experts) __trap();
}

// Upstream gate_up<Type, /*Activated=*/false, Index, /*Lanes=*/16> with the
// optional RouteGuard of the adaptive launch.
template <int Type, class Index, bool RouteGuard = false>
__global__ void gate_up(half* output, const Q8_1* activation, const Index* ids,
                        const uint8_t* gate, const uint8_t* up, int n, int k,
                        int stride, int top_k, int experts,
                        const int* reuse_mode) {
  constexpr int Lanes = 16;
  if constexpr (RouteGuard)
    if (*reuse_mode) return;
  using Dot = LatticeDot<Type>;
  __shared__ uint32_t book[Dot::kBookWords];
  __shared__ uint32_t masks[16];
  extern __shared__ Q8_1 shared_x[];
  const int groups = k / 32, route = blockIdx.y;
  const Q8_1* x = activation + (route / top_k) * groups;
  for (int i = threadIdx.x; i < groups * 9; i += blockDim.x)
    reinterpret_cast<uint32_t*>(shared_x)[i] =
        reinterpret_cast<const uint32_t*>(x)[i];
  Dot::initialize(book, masks);
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  constexpr int Rows = 8;
  const int local_row = warp * (32 / Lanes) + lane / Lanes;
  const int row = blockIdx.x * Rows + local_row;
  if (row >= n) return;
  require_expert(ids[route], experts);
  const int64_t expert_row = ids[route] * n + row;
  const uint8_t* g = gate + expert_row * stride;
  const uint8_t* u = up + expert_row * stride;
  float gs = 0.f, us = 0.f;
  for (int group = lane % Lanes; group < groups; group += Lanes) {
    gs = __fadd_rn(gs, Dot::dot(g, group, shared_x[group], book, masks));
    us = __fadd_rn(us, Dot::dot(u, group, shared_x[group], book, masks));
  }
#pragma unroll
  for (int offset = Lanes / 2; offset; offset >>= 1) {
    gs += __shfl_down_sync(__activemask(), gs, offset, Lanes);
    us += __shfl_down_sync(__activemask(), us, offset, Lanes);
  }
  if (lane % Lanes == 0) {
    output[int64_t(route) * 2 * n + row] = __float2half_rn(gs);
    output[int64_t(route) * 2 * n + n + row] = __float2half_rn(us);
  }
}

// Concurrent and speculative rows route many tokens to the same expert. The
// CTA of the first route of each expert decodes the expert's groups once and
// applies them to every route selecting it; the other CTAs exit. Per-route
// arithmetic and reductions are those of gate_up.
template <int Type, class Index, bool Guarded = false>
__global__ void v41_gate_reuse(half* output, const Q8_1* activation,
                               const Index* ids, const uint8_t* gate,
                               const uint8_t* up, int stride,
                               const int* enabled) {
  if constexpr (Guarded)
    if (!*enabled) return;
  const Index expert = ids[blockIdx.y];
  // Every CTA of a repeated route exits before allocating/initializing its
  // codebook. The first occurrence computes all six tokens selecting it.
  for (int previous = 0; previous < blockIdx.y; ++previous)
    if (ids[previous] == expert) return;
  int members[6] = {};
#pragma unroll
  for (int token = 0; token < 6; ++token)
#pragma unroll
    for (int route = 0; route < 6; ++route)
      members[token] |= int(ids[token * 6 + route] == expert) << route;
  using Dot = LatticeDot<Type>;
  __shared__ uint32_t book[Dot::kBookWords], masks[16];
  Dot::initialize(book, masks);
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int row = blockIdx.x * 8 + warp * 2 + lane / 16;
  const auto* g = gate + (int64_t(expert) * 576 + row) * stride;
  const auto* u = up + (int64_t(expert) * 576 + row) * stride;
  float gs[6] = {}, us[6] = {};
  for (int group = lane % 16; group < 160; group += 16) {
    const V41IntegerGroup<Type> dg(g, group, book, masks);
    const V41IntegerGroup<Type> du(u, group, book, masks);
#pragma unroll
    for (int token = 0; token < 6; ++token)
      if (members[token]) {
        const auto& x = activation[token * 160 + group];
        gs[token] = __fadd_rn(gs[token], dg.apply(x));
        us[token] = __fadd_rn(us[token], du.apply(x));
      }
  }
#pragma unroll
  for (int token = 0; token < 6; ++token) {
#pragma unroll
    for (int offset = 8; offset; offset >>= 1) {
      gs[token] += __shfl_down_sync(0xffffffffU, gs[token], offset, 16);
      us[token] += __shfl_down_sync(0xffffffffU, us[token], offset, 16);
    }
    if (lane % 16 == 0) {
#pragma unroll
      for (int route = 0; route < 6; ++route)
        if (members[token] & (1 << route)) {
          output[(int64_t(token) * 6 + route) * 1152 + row] =
              __float2half_rn(gs[token]);
          output[(int64_t(token) * 6 + route) * 1152 + 576 + row] =
              __float2half_rn(us[token]);
        }
    }
  }
}

template <class Index>
__global__ void v41_reuse_plan(const Index* ids, int32_t* compact, int* enabled,
                               int threshold, int slots) {
  __shared__ int values[36], counts[2];
  const int i = threadIdx.x;
  if (i < 36) {
    const auto value = ids[i];
    if (value < 0 || value >= slots) asm volatile("trap;");
    compact[i] = values[i] = int(value);
  }
  __syncthreads();
  bool first = i < 36;
  if (first)
    for (int j = 0; j < i; ++j)
      if (values[j] == values[i]) first = false;
  const unsigned mask = __ballot_sync(0xffffffffU, first);
  if (i % 32 == 0) counts[i / 32] = __popc(mask);
  __syncthreads();
  if (!i) *enabled = counts[0] + counts[1] <= threshold;
}

// Upstream raw_down_unroute<Type, Index, /*Quantized=*/true, /*Lanes=*/4,
// Tiles> with unit route weights.
template <int Type, class Index, int Tiles>
__global__ void raw_down_unroute(half* output, const void* input,
                                 const Index* ids, const uint8_t* weights,
                                 int n, int row_stride, int left_groups,
                                 int top_k, int experts) {
  constexpr int Lanes = 4;
  extern __shared__ Q8_1 x[];
  __shared__ uint32_t book[LatticeDot<Type>::kBookWords], masks[16];
  __shared__ float partial[4][32 / Lanes];
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int groups = 18, token = blockIdx.y;
  const auto* source = static_cast<const uint32_t*>(input) +
                       int64_t{token} * top_k * groups * 9;
  for (int i = threadIdx.x; i < top_k * groups * 9; i += blockDim.x)
    reinterpret_cast<uint32_t*>(x)[i] = source[i];
  LatticeDot<Type>::initialize(book, masks);
  // Reuse the activation and integer codebook across adjacent output tiles.
  // Each tile retains exactly the original K-group and route additions.
  for (int tile = 0; tile < Tiles; ++tile) {
    const int col = (blockIdx.x * Tiles + tile) * (32 / Lanes) + lane / Lanes;
    float total = 0.f;
    for (int route = warp; route < top_k; route += 4) {
      const int slot = token * top_k + route;
      require_expert(ids[slot], experts);
      const uint8_t* row =
          weights + (int64_t{ids[slot]} * n + col) * row_stride;
      float dot = 0.f;
      // Neighboring lanes fetch neighboring K groups of the same packed
      // row. Shuffles then restore the original ascending FP32 additions;
      // a parallel reduction would change the numerical boundary.
      for (int first = 0; first < groups; first += Lanes) {
        const int group = first + lane % Lanes;
        const float value =
            group < groups ? LatticeDot<Type>::dot(row, group + left_groups,
                                                   x[route * groups + group],
                                                   book, masks)
                           : 0.f;
#pragma unroll
        for (int i = 0; i < Lanes; ++i) {
          const float ordered =
              __shfl_sync(0xffffffff, value, (lane / Lanes) * Lanes + i);
          if (first + i < groups) dot = __fadd_rn(dot, ordered);
        }
      }
      total += __half2float(__float2half_rn(dot));
    }
    if (lane % Lanes == 0) partial[warp][lane / Lanes] = total;
    __syncthreads();
    if (!warp && lane % Lanes == 0) {
      float sum = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) sum += partial[i][lane / Lanes];
      output[int64_t{token} * n + col] = __float2half_rn(sum);
    }
    if constexpr (Tiles > 1) __syncthreads();
  }
}

// ---- GGML dequantization (ggml-quants.c reference order, FP32 then RN16) ----
__device__ __forceinline__ uint32_t byte_u16(const uint8_t* p) {
  return uint32_t(p[0]) | (uint32_t(p[1]) << 8);
}
__device__ __forceinline__ float byte_half(const uint8_t* p) {
  return __half2float(__ushort_as_half(uint16_t(byte_u16(p))));
}
template <int Book>
__device__ __forceinline__ float grid_value(int entry, int j) {
  return float(int(turbomind::gemm::LatticeCodebook<Book>::value(entry * 8 + j)) - 128);
}
__constant__ int8_t kIQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                  1,    13,   25,  38,  53,  69,  89,  113};

// Decodes values [8 * g, 8 * g + 8) of one block starting at b.
template <int Type>
__device__ void decode8(const uint8_t* b, int g, float* y) {
  if constexpr (Type == 8) {  // Q8_0: x * d
    const float d = byte_half(b);
    for (int j = 0; j < 8; ++j) y[j] = __fmul_rn(float(int8_t(b[2 + 8 * g + j])), d);
  } else if constexpr (Type == 20) {  // IQ4_NL: d * kvalues[nibble]
    const float d = byte_half(b);
    for (int j = 0; j < 8; ++j) {
      const int q = g < 2 ? b[2 + 8 * g + j] & 15 : b[2 + 8 * (g - 2) + j] >> 4;
      y[j] = __fmul_rn(d, float(kIQ4NL[q]));
    }
  } else if constexpr (Type == 13) {  // Q5_K: (d * sc) * q - (dmin * m)
    const float d = byte_half(b), dmin = byte_half(b + 2);
    const uint8_t* scales = b + 4;
    const int j64 = g / 8, high = (g % 8) / 4, l0 = (g % 4) * 8;
    const int is = 2 * j64 + high;
    int sc, m;
    if (is < 4) {
      sc = scales[is] & 63;
      m = scales[is + 4] & 63;
    } else {
      sc = (scales[is + 4] & 0xF) | ((scales[is - 4] >> 6) << 4);
      m = (scales[is + 4] >> 4) | ((scales[is] >> 6) << 4);
    }
    const float d1 = __fmul_rn(d, float(sc)), m1 = __fmul_rn(dmin, float(m));
    const uint8_t* ql = b + 48 + 32 * j64;
    const uint8_t* qh = b + 16;
    const int bit = 1 << (2 * j64 + high);
    for (int j = 0; j < 8; ++j) {
      const int l = l0 + j;
      const int q = (high ? ql[l] >> 4 : ql[l] & 15) + (qh[l] & bit ? 16 : 0);
      y[j] = __fsub_rn(__fmul_rn(d1, float(q)), m1);
    }
  } else if constexpr (Type == 16) {  // IQ2_XXS
    const float d = byte_half(b);
    const int ib32 = g / 4, l = g % 4;
    const uint8_t* q = b + 2 + 8 * ib32;
    const uint32_t aux1 = byte_u16(q + 4) | (byte_u16(q + 6) << 16);
    const float db = __fmul_rn(__fmul_rn(d, __fadd_rn(0.5f, float(aux1 >> 28))), 0.25f);
    int signs = (aux1 >> (7 * l)) & 127;
    signs |= (__popc(signs) & 1) << 7;
    for (int j = 0; j < 8; ++j)
      y[j] = __fmul_rn(__fmul_rn(db, grid_value<16>(q[l], j)),
                       signs & (1 << j) ? -1.f : 1.f);
  } else if constexpr (Type == 17) {  // IQ2_XS
    const float d = byte_half(b);
    const int ib32 = g / 4, l = g % 4;
    const int scale = (b[66 + ib32] >> (4 * (l / 2))) & 15;
    const float db = __fmul_rn(__fmul_rn(d, __fadd_rn(0.5f, float(scale))), 0.25f);
    const uint32_t code = byte_u16(b + 2 + 2 * (4 * ib32 + l));
    int signs = code >> 9;
    signs |= (__popc(signs) & 1) << 7;
    for (int j = 0; j < 8; ++j)
      y[j] = __fmul_rn(__fmul_rn(db, grid_value<17>(code & 511, j)),
                       signs & (1 << j) ? -1.f : 1.f);
  } else {  // IQ1_M: dl * (grid + delta)
    static_assert(Type == 29);
    const uint8_t* sc = b + 48;
    const uint32_t s0 = byte_u16(sc), s1 = byte_u16(sc + 2), s2 = byte_u16(sc + 4),
                   s3 = byte_u16(sc + 6);
    const uint16_t bits = uint16_t((s0 >> 12) | ((s1 >> 8) & 0x00f0) |
                                   ((s2 >> 4) & 0x0f00) | (s3 & 0xf000));
    const float d = __half2float(__ushort_as_half(bits));
    const int ib = g / 4, l = g % 4;
    const uint32_t word = byte_u16(sc + 2 * (ib / 2));
    const int shift = 6 * (ib % 2) + (l < 2 ? 0 : 3);
    const float dl = __fmul_rn(d, float(2 * int((word >> shift) & 7) + 1));
    const int qh = b[32 + 2 * ib + l / 2];
    const int index = b[4 * ib + l] | ((l % 2 ? qh << 4 : qh << 8) & 0x700);
    const float delta = qh & (l % 2 ? 0x80 : 0x08) ? -0.125f : 0.125f;
    for (int j = 0; j < 8; ++j)
      y[j] = __fmul_rn(dl, __fadd_rn(grid_value<29>(index, j), delta));
  }
}

template <int Type, int Block, int Bytes>
__global__ void dequantize_kernel(const uint8_t* packed, half* out,
                                  int64_t rows, int64_t row_bytes, int cols) {
  const int64_t per_row = cols / 8;
  for (int64_t at = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       at < rows * per_row; at += int64_t(gridDim.x) * blockDim.x) {
    const int64_t row = at / per_row;
    const int col = int(at % per_row) * 8;
    float y[8];
    decode8<Type>(packed + row * row_bytes + int64_t(col / Block) * Bytes,
                  (col % Block) / 8, y);
    __align__(16) half h[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) h[j] = __float2half_rn(y[j]);
    reinterpret_cast<uint4*>(out + row * cols + col)[0] =
        *reinterpret_cast<const uint4*>(h);
  }
}

template <int Type, class Index, bool Guarded>
void launch_gate_up(void* out, const void* activation, const void* ids, const uint8_t* gate, const uint8_t* up,
                    int64_t routes, int64_t row_bytes, int64_t experts, const int* mode, cudaStream_t stream) {
  gate_up<Type, Index, Guarded>
      <<<dim3((kRows + 7) / 8, routes), 128, (kHidden / 32) * sizeof(Q8_1),
         stream>>>(
          reinterpret_cast<half*>(out),
          reinterpret_cast<const Q8_1*>(activation),
          static_cast<const Index*>(ids), gate,
          up, kRows, kHidden, row_bytes, kTop,
          experts, mode);
}

template <int Type>
void dispatch_gate_up(bool ids32, void* out, const void* activation, const void* ids, const uint8_t* gate,
                      const uint8_t* up, int64_t routes, int64_t row_bytes, int64_t experts, cudaStream_t stream) {
  if (ids32)
    launch_gate_up<Type, int32_t, false>(out, activation, ids, gate, up, routes, row_bytes, experts, nullptr, stream);
  else
    launch_gate_up<Type, int64_t, false>(out, activation, ids, gate, up, routes, row_bytes, experts, nullptr, stream);
}

template <class Index>
void launch_adaptive(void* out, const void* activation, const void* ids, const uint8_t* gate, const uint8_t* up,
                     int64_t routes, int64_t row_bytes, int64_t experts, int32_t* compact, int* mode,
                     cudaStream_t stream) {
  constexpr int Type = 29;
  v41_reuse_plan<Index><<<1, 64, 0, stream>>>(
      static_cast<const Index*>(ids), compact, mode,
      32, experts);
  // Both branches are captured. The device decision executes exactly one;
  // the fallback retains the caller's original index width and dot order.
  launch_gate_up<Type, Index, true>(out, activation, ids, gate, up, routes, row_bytes, experts, mode, stream);
  v41_gate_reuse<Type, int32_t, true><<<dim3(72, 36), 128, 0, stream>>>(
      reinterpret_cast<half*>(out),
      reinterpret_cast<const Q8_1*>(activation),
      compact, gate,
      up, row_bytes, mode);
}

template <int Type, class Index, int Tiles>
void launch_down(void* out, const void* input, const void* ids, const uint8_t* weights, int64_t rows, int64_t n,
                 int64_t row_bytes, int64_t experts, int left, cudaStream_t stream) {
  raw_down_unroute<Type, Index, Tiles>
      <<<dim3(n / 8 / Tiles, rows), 128,
         kTop * 18 * sizeof(Q8_1), stream>>>(
          reinterpret_cast<half*>(out), input,
          static_cast<const Index*>(ids), weights, n,
          row_bytes, left / 32, kTop, experts);
}

template <int Type, class Index>
void dispatch_down(void* out, const void* input, const void* ids, const uint8_t* weights, int64_t rows, int64_t n,
                   int64_t row_bytes, int64_t experts, int left, cudaStream_t stream) {
  // Upstream's default tiles: IQ1_M 2 for M1 and 4 otherwise; IQ2 1.
  if constexpr (Type == 29) {
    if (rows == 1)
      launch_down<Type, Index, 2>(out, input, ids, weights, rows, n, row_bytes, experts, left, stream);
    else
      launch_down<Type, Index, 4>(out, input, ids, weights, rows, n, row_bytes, experts, left, stream);
  } else {
    launch_down<Type, Index, 1>(out, input, ids, weights, rows, n, row_bytes, experts, left, stream);
  }
}
}  // namespace

namespace providerone::onecat_ds41 {

cudaError_t launch_quantize_q8_1(void* out, const void* input, int64_t rows, int64_t k, cudaStream_t stream) {
  const dim3 grid((k + 255) / 256, rows);
  quantize_q8<<<grid, 256, 0, stream>>>(
      reinterpret_cast<Q8_1*>(out),
      reinterpret_cast<const half*>(input), k);
  return cudaGetLastError();
}

cudaError_t launch_swiglu_q8(void* out, const void* projection, const float* probabilities, int64_t rows,
                             cudaStream_t stream) {
  v41_swiglu_q8<<<dim3(3, rows * 6), 256, 0, stream>>>(
      reinterpret_cast<Q8_1*>(out),
      reinterpret_cast<const half*>(projection),
      probabilities);
  return cudaGetLastError();
}

cudaError_t launch_shared_swiglu(void* out, const void* gate, const void* up, int rows, int columns, int64_t stride,
                                 cudaStream_t stream) {
  const int threads = std::min((columns + 31) / 32 * 32, 1024);
  v41_shared_swiglu<<<dim3((columns + threads - 1) / threads, rows), threads, 0, stream>>>(
      reinterpret_cast<half*>(out),
      reinterpret_cast<const half*>(gate),
      reinterpret_cast<const half*>(up), columns, stride);
  return cudaGetLastError();
}

cudaError_t launch_gate_up(int type, bool ids32, void* out, const void* activation, const void* ids,
                           const uint8_t* gate, const uint8_t* up, int64_t routes, int64_t row_bytes,
                           int64_t experts, cudaStream_t stream) {
  if (type == 16)
    dispatch_gate_up<16>(ids32, out, activation, ids, gate, up, routes, row_bytes, experts, stream);
  else if (type == 17)
    dispatch_gate_up<17>(ids32, out, activation, ids, gate, up, routes, row_bytes, experts, stream);
  else
    dispatch_gate_up<29>(ids32, out, activation, ids, gate, up, routes, row_bytes, experts, stream);
  return cudaGetLastError();
}

cudaError_t launch_gate_adaptive(bool ids32, void* out, const void* activation, const void* ids, const uint8_t* gate,
                                 const uint8_t* up, int64_t routes, int64_t row_bytes, int64_t experts,
                                 int32_t* compact, int* mode, cudaStream_t stream) {
  if (ids32)
    launch_adaptive<int32_t>(out, activation, ids, gate, up, routes, row_bytes, experts, compact, mode, stream);
  else
    launch_adaptive<int64_t>(out, activation, ids, gate, up, routes, row_bytes, experts, compact, mode, stream);
  return cudaGetLastError();
}

cudaError_t launch_down(int type, bool ids32, void* out, const void* input, const void* ids, const uint8_t* weights,
                        int64_t rows, int64_t n, int64_t row_bytes, int64_t experts, int left, cudaStream_t stream) {
#define DS41_DOWN(TYPE)                                                                                   \
  if (ids32)                                                                                              \
    dispatch_down<TYPE, int32_t>(out, input, ids, weights, rows, n, row_bytes, experts, left, stream);    \
  else                                                                                                    \
    dispatch_down<TYPE, int64_t>(out, input, ids, weights, rows, n, row_bytes, experts, left, stream)
  if (type == 16) {
    DS41_DOWN(16);
  } else if (type == 17) {
    DS41_DOWN(17);
  } else {
    DS41_DOWN(29);
  }
#undef DS41_DOWN
  return cudaGetLastError();
}

cudaError_t launch_dequantize(int type, const uint8_t* packed, void* out, int64_t rows, int64_t row_bytes,
                              int64_t cols, cudaStream_t stream) {
  const int64_t work = rows * (cols / 8);
  const int blocks = int(std::min<int64_t>((work + 255) / 256, 65535 * 8));
  auto* target = reinterpret_cast<half*>(out);
  switch (type) {
#define DS41_DQ(T, B, S) \
  case T: dequantize_kernel<T, B, S><<<blocks, 256, 0, stream>>>(packed, target, rows, row_bytes, int(cols)); break
    DS41_DQ(8, 32, 34);
    DS41_DQ(13, 256, 176);
    DS41_DQ(16, 256, 66);
    DS41_DQ(17, 256, 74);
    DS41_DQ(20, 32, 18);
    DS41_DQ(29, 256, 56);
#undef DS41_DQ
  }
  return cudaGetLastError();
}

}  // namespace providerone::onecat_ds41
