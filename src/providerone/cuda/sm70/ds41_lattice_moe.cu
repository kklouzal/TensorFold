// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1 routed-expert prefill on the friend's TurboMind lattice path (1Cat-vLLM patch 140 + 340), the
// glue kernels: where each route runs, the SwiGLU and the sum of a token's routes. The last two are ported from patch 140's
// Triton kernels (local_ds41_pf_moe.py: _pf_swiglu, _pf_combine) with the same expressions and rounding points; ProviderOne
// changes for the EP2 x ETP4 layout: the routes outside this rank's expert half (probability 0) have their places behind all
// others, from offsets[E] on; the SwiGLU skips these places and the combine the routes there (they contribute exactly +/-0 in
// the reference). No host synchronization.
// Launches on raw pointers (ds41_lattice_moe_launch.h); tensor checks, guard and stream: ds41_lattice_moe.cpp.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <cstdint>
#include <type_traits>
#include "ds41_expert_planes.cuh"
#include "ds41_lattice_moe_launch.h"

namespace {

using providerone::ds41_lattice_moe::kTop;

// ---- where each route runs ----

// A route's key is its expert, or `experts` if its probability is 0. Places are the routes' order by key and, within a key, by
// index. Each block places the routes of kKeys keys by itself: it reads every route, a word of 32 at a time (one a lane, so
// that a vote gives the places within the word), and a warp takes consecutive words. Nothing is exchanged between blocks.
constexpr int kKeys = 3, kWarps = 16;
constexpr int kAhead = 8;  // words that a warp asks for at once: one by one their latency would bound the scan
constexpr int kHits = 4;   // routes that a lane places at once: each waits for its probability
constexpr unsigned kAll = 0xffffffffu;

__global__ void group_kernel(const int32_t* __restrict__ ids, const float* __restrict__ probabilities, int routes, int words,
                             int experts, int32_t* __restrict__ offsets, int32_t* __restrict__ rows, float* __restrict__ weights,
                             int32_t* __restrict__ inverse) {
  extern __shared__ uint32_t marks[];           // [kKeys][words]: the routes of a word that have the key
  __shared__ int counts[(1 + kKeys) * kWarps];  // routes of a warp: with a key below the block's first, then with each key
  static_assert((1 + kKeys) * kWarps == 64);    // two a lane
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, first = int(blockIdx.x) * kKeys;
  const int each = (words / kAhead + kWarps - 1) / kWarps * kAhead;
  const int begin = min(warp * each, words), end = min(begin + each, words);

  int found[1 + kKeys] = {};  // this lane's share of counts
  for (int at = begin; at < end; at += kAhead) {
    const int from = at * 32 + lane;
    int key[kAhead];
    if ((at + kAhead) * 32 <= routes) {
      int id[kAhead];
      float probability[kAhead];
#pragma unroll
      for (int i = 0; i < kAhead; ++i) id[i] = ids[from + 32 * i], probability[i] = probabilities[from + 32 * i];
#pragma unroll
      for (int i = 0; i < kAhead; ++i) key[i] = probability[i] != 0.0f ? id[i] : experts;
    } else {  // apart: loads under a condition share registers, and so wait for each other
#pragma unroll
      for (int i = 0; i < kAhead; ++i) {
        const int route = from + 32 * i;
        key[i] = route >= routes ? INT_MAX : probabilities[route] != 0.0f ? ids[route] : experts;
      }
    }
#pragma unroll
    for (int i = 0; i < kAhead; ++i) {
      found[0] += key[i] < first;
#pragma unroll
      for (int k = 0; k < kKeys; ++k) {
        const unsigned mark = __ballot_sync(kAll, key[i] == first + k);
        if (lane == 0) marks[k * words + at + i] = mark;
      }
    }
  }
  __syncwarp();
#pragma unroll 1
  for (int word = begin + lane; word < end; word += 32) {
#pragma unroll
    for (int k = 0; k < kKeys; ++k) found[1 + k] += __popc(marks[k * words + word]);
  }
#pragma unroll
  for (int k = 0; k <= kKeys; ++k) {
#pragma unroll
    for (int bit = 16; bit; bit >>= 1) found[k] += __shfl_xor_sync(kAll, found[k], bit);
    if (lane == 0) counts[k * kWarps + warp] = found[k];
  }
  __syncthreads();

  const int low = counts[lane], high = counts[32 + lane];
#pragma unroll 1
  for (int k = 0; k < kKeys; ++k) {
    // before the warp's first route of this key: all with a smaller key, and those of this key in the warps before
    const int before = (1 + k) * kWarps + warp, key = first + k;
    int place = (lane < before ? low : 0) + (32 + lane < before ? high : 0);
#pragma unroll
    for (int bit = 16; bit; bit >>= 1) place += __shfl_xor_sync(kAll, place, bit);
    if (threadIdx.x == 0 && key <= experts) offsets[key] = place;
#pragma unroll 1
    for (int start = begin; start < end; start += 32) {  // a word a lane
      const int word = start + lane;
      unsigned mark = word < end ? marks[k * words + word] : 0;
      int upto = __popc(mark);
      const int own = upto;
#pragma unroll
      for (int by = 1; by < 32; by *= 2) {
        const int less = __shfl_up_sync(kAll, upto, by);
        if (lane >= by) upto += less;
      }
#pragma unroll 1
      for (int p = place + upto - own; mark; p += kHits) {
        int route[kHits];
        float probability[kHits];
#pragma unroll
        for (int i = 0; i < kHits; ++i) {
          route[i] = mark ? word * 32 + __ffs(mark) - 1 : -1;
          mark &= mark - 1;
          if (route[i] >= 0 && key < experts) probability[i] = probabilities[route[i]];
        }
#pragma unroll
        for (int i = 0; i < kHits; ++i) {
          if (route[i] < 0) continue;
          inverse[route[i]] = p + i;
          if (key < experts) rows[p + i] = route[i] / kTop, weights[p + i] = probability[i];
        }
      }
      place += __shfl_sync(kAll, upto, 31);
    }
  }
}

// ---- SwiGLU and sum ----

// hidden[p] = fp16((silu(min(g, L)) * clamp(u, -L, L)) * weights[p]) for p < offsets[E]; proj rows are gate|up
// interleaved (column 2c gate, 2c + 1 up). silu(g) = g / (1 + expf(-g)) with IEEE division; no FMA contraction
// (patch 140 _pf_swiglu, enable_fp_fusion=False, libdevice expf).
// ProviderOne: proj is FP32 (the exact path: gate/up unrounded into the SwiGLU).
__global__ void swiglu_kernel(const float* proj, const float* weights, const int32_t* valid, half* hidden, int width,
                              float limit) {
  const int64_t p = blockIdx.x;
  if (p >= *valid) return;
  const float w = weights[p];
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

// ---- ProviderOne: the check of loaded banks ----

using providerone::ds41_lattice_moe::Bank;

// GGUF IQ1_M's scale bytes of a block (four words: four 3-bit sub-scales and a nibble of the FP16 scale each) in the planes'
// form: the FP16 scale, then the sixteen sub-scales.
__device__ uint2 iq1_scales(const uint8_t* words) {
  uint32_t scale = 0;
  uint64_t fine = 0;
  for (int i = 0; i < 4; ++i) {
    const uint32_t word = words[2 * i] | words[2 * i + 1] << 8;
    scale |= word >> 12 << 4 * i;
    fine |= uint64_t(word & 0xfff) << 12 * i;
  }
  const uint64_t all = scale | fine << 16;
  return {uint32_t(all), uint32_t(all >> 32)};
}

// Whether every weight that chunk `group` (32 values) of block `block` of a row can hold is finite in FP16: its largest grid
// value (IQ2: 43 eighths, IQ1_M: 1.125) under its larger sub-scale l, times 2 l + 1 and the block's FP16 scale.
template <int Type, Bank From>
__device__ bool finite(const uint8_t* bank, int rows, int row_bytes, int row, int chunk, int block, int group) {
  using namespace providerone::ds41_planes;
  const uint8_t *code, *fine, *scale;
  if constexpr (From == Bank::rows) {
    constexpr int bytes = Type == 16 ? 66 : Type == 17 ? 74 : 56;
    const uint8_t* const b = bank + int64_t(row) * row_bytes + block * bytes;
    code = b + 2 + 8 * group, fine = b + 66 + group, scale = Type == 29 ? b + 48 : b;
  } else {
    using Planes = std::conditional_t<From == Bank::gate_up, GateUpPlanes<Type>, DownPlanes<Type>>;
    const Planes planes(bank, rows / Planes::kTileRows);
    code = planes.code(row, chunk), fine = planes.fine(row, chunk), scale = planes.scale(row, block);
  }
  uint32_t d, l;
  if constexpr (Type == 29) {
    const uint2 scales = From == Bank::rows ? iq1_scales(scale) : *reinterpret_cast<const uint2*>(scale);
    const uint32_t two = iq1_fine(scales, group);
    d = scales.x & 0xffff, l = max(two & 7, two >> 3);
  } else {
    d = scale[0] | scale[1] << 8;
    l = Type == 16 ? code[7] >> 4 : max(*fine & 15, *fine >> 4);
  }
  const float most = __half2float(__ushort_as_half(uint16_t(d))) * float(2 * l + 1) * (Type == 29 ? 1.125f : 5.375f);
  return isfinite(__half2float(__float2half_rn(most)));
}

// Sets *error if a weight of the 32-value chunks [0, chunks) of a row is not: chunk 0 starts 32 * before values into the row's
// first block.
template <int Type, Bank From>
__global__ void check_kernel(const uint8_t* banks, int64_t experts, int rows, int row_bytes, int before, int chunks,
                             int32_t* error) {
  const int64_t items = experts * rows * chunks;
  for (int64_t at = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; at < items; at += int64_t(gridDim.x) * blockDim.x) {
    const int chunk = int(at % chunks), source = before + chunk;
    const int64_t row = at / chunks;
    if (!finite<Type, From>(banks + row / rows * rows * row_bytes, rows, row_bytes, int(row % rows), chunk, source / 8, source % 8))
      *error = 1;
  }
}

template <int Type>
void check_type(Bank from, unsigned grid, cudaStream_t stream, const uint8_t* banks, int64_t experts, int rows, int row_bytes,
                int before, int chunks, int32_t* error) {
  const auto kernel = from == Bank::gate_up     ? check_kernel<Type, Bank::gate_up>
                      : from == Bank::fragments ? check_kernel<Type, Bank::fragments>
                                                : check_kernel<Type, Bank::rows>;
  kernel<<<grid, 256, 0, stream>>>(banks, experts, rows, row_bytes, before, chunks, error);
}

}  // namespace

namespace providerone::ds41_lattice_moe {

cudaError_t check(int type, Bank from, const uint8_t* banks, int64_t experts, int rows, int row_bytes, int before, int chunks,
                  int32_t* error, cudaStream_t stream) {
  const auto run = type == 16 ? check_type<16> : type == 17 ? check_type<17> : check_type<29>;
  run(from, unsigned(std::min<int64_t>((experts * rows * chunks + 255) / 256, 4096)), stream, banks, experts, rows, row_bytes,
      before, chunks, error);
  return cudaGetLastError();
}

cudaError_t group(const int32_t* ids, const float* probabilities, int tokens, int experts, int32_t* offsets, int32_t* rows,
                  float* weights, int32_t* inverse, cudaStream_t stream) {
  const int routes = tokens * kTop, words = (routes + 32 * kAhead - 1) / (32 * kAhead) * kAhead;
  group_kernel<<<unsigned(experts / kKeys + 1), 32 * kWarps, kKeys * words * sizeof(uint32_t), stream>>>(
      ids, probabilities, routes, words, experts, offsets, rows, weights, inverse);
  return cudaGetLastError();
}

cudaError_t swiglu(const float* proj, const float* weights, const int32_t* valid, half* hidden, int64_t routes, int width,
                   float limit, cudaStream_t stream) {
  const dim3 grid(unsigned(routes), unsigned((width + 255) / 256));
  swiglu_kernel<<<grid, 256, 0, stream>>>(proj, weights, valid, hidden, width, limit);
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

}  // namespace providerone::ds41_lattice_moe
