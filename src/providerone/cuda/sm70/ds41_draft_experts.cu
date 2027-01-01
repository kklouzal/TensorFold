// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1 DSpark routed experts (SM70): MXFP4 weights (E2M1 codes, one power-of-two scale per 32 inputs) through
// tensor cores, for one rank's 64 experts (ETP4 slices) and up to 80 tokens of 3 routes.
//
// Expert-major: a rank's routes are grouped by expert into units of up to 8 routes (one tensor-core tile), so a
// unit reads its expert's weights once. Every CTA derives the same plan from the route ids (make_plan). A fixed number of
// worker CTAs loops over the units' tiles: one launch grid for every routing (CUDA graphs) without a CTA per
// possible route.
//
// Arithmetic: FP16 activations x exact weights (decode_step), FP32 accumulation in a fixed order per output; FP16
// gate / up, SwiGLU (limit 10) and per-route down rows as the reference (vLLM silu_and_mul_with_clamp), then the
// route-weighted FP32 sum in route order, rounded once to FP16. A route's values do not depend on the other routes or
// their number.
// Route ids are local expert indices. A route of weight 0 (another rank owns it) contributes nothing; ids outside the
// bank trap.
#include "ds41_draft_experts_launch.h"

namespace ds41_draft_experts {
namespace {

constexpr int kWarps = 8, kThreads = 32 * kWarps;
constexpr int kPairTiles = 2;  // gate tiles (and as many up tiles) of one gate / up work item, two warps each
constexpr int kGateUpItems = kInner / 32 / kPairTiles;
// Consecutive down tiles of one warp. The loop over them stays although it is one: without it ptxas reads the weights under a condition again.
constexpr int kDownPasses = 1;
constexpr int kDownItems = kDownTiles / (kWarps * kDownPasses);
static_assert(kGateUpItems * kPairTiles * 32 == kInner && kDownItems * kWarps * kDownPasses == kDownTiles);

// The routes of every expert in ascending order, cut into units of kRows. Shared memory; the same in every CTA.
struct Plan {
  short id[kMaxRoutes], order[kMaxRoutes];
  int count[kExperts];
  short first[kExperts];                    // index into order of an expert's routes
  short unit[kExperts + 1];                 // an expert's first unit
};

__device__ __forceinline__ void make_plan(Plan& p, const int* __restrict__ ids, const float* __restrict__ probs,
                                          int routes) {
  const int t = threadIdx.x;
  if (t < routes) {
    const int e = __ldg(ids + t);
    if (e < 0 || e >= kExperts) __trap();
    p.id[t] = static_cast<short>(__ldg(probs + t) != 0.f ? e : -1);
  }
  if (t < kExperts) p.count[t] = 0;
  __syncthreads();
  if (t < routes && p.id[t] >= 0) atomicAdd(&p.count[p.id[t]], 1);
  __syncthreads();
  if (t == 0) {
    int at = 0, units = 0;
    for (int e = 0; e < kExperts; ++e) {
      p.first[e] = static_cast<short>(at);
      p.unit[e] = static_cast<short>(units);
      at += p.count[e];
      units += (p.count[e] + kRows - 1) / kRows;
    }
    p.unit[kExperts] = static_cast<short>(units);
  }
  __syncthreads();
  if (t < routes) {
    const int e = p.id[t];
    if (e >= 0) {
      int before = 0;
      for (int s = 0; s < t; ++s) before += p.id[s] == e;
      p.order[p.first[e] + before] = static_cast<short>(t);
    }
  }
  __syncthreads();
}
static_assert(kMaxRoutes <= kThreads && kExperts <= kThreads);

struct Unit {
  int expert, first, size;
};

__device__ __forceinline__ Unit unit_of(const Plan& p, int u) {
  int lo = 0, hi = kExperts;  // the last expert whose first unit is <= u and that has units
  while (hi - lo > 1) {
    const int mid = (lo + hi) / 2;
    if (p.unit[mid] <= u) lo = mid;
    else hi = mid;
  }
  const int k = (u - p.unit[lo]) * kRows;
  return {lo, p.first[lo] + k, min(kRows, p.count[lo] - k)};
}

__device__ __forceinline__ void mma(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
// One mma.m8n8k4 holds four 8 x 8 products: lane l multiplies activation row act_row(l) with weight row weight_row(l),
// and its sum e belongs to token (e & 2) | (l & 16 ? 4 : 0) | (l & 1) and weight row out_row(l, e) of the 32.
__device__ __forceinline__ int act_row(int lane) { return (lane & 3) + ((lane & 16) ? 4 : 0); }
__device__ __forceinline__ int out_token(int lane, int e) { return (e & 2) | ((lane & 16) ? 4 : 0) | (lane & 1); }
__device__ __forceinline__ int out_row(int lane, int e) {
  return ((lane >> 2) & 3) * 8 + ((e & 1) | (((lane >> 1) & 1) << 1) | ((e >> 2) << 2));
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t selector) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(selector));
  return r;
}
__device__ __forceinline__ half2 as_half2(uint32_t v) { return *reinterpret_cast<const half2*>(&v); }
__device__ __forceinline__ uint32_t bits(half2 v) { return *reinterpret_cast<const uint32_t*>(&v); }

// The 32 weights of a step (one lane's row) as 16 FP16 pairs in input order, times 2^kShift. A code's magnitude is one of
// {0, .5, 1, 1.5, 2, 3, 4, 6}, whose FP16 patterns have a zero low byte: one PRMT looks four codes up, one more
// their signs. scale: the FP16 exponent field of 2^(kShift + s), so every product is exact and normal.
constexpr float kUnshift = 1.f / 256.f;  // 2^-kShift; the packer adds kShift = 8 (ds41_draft_experts.py)
__device__ __forceinline__ void decode_step(const uint4& codes, uint32_t scale, uint32_t (&w)[16]) {
  const half2 s = as_half2(scale * 0x04000400u);
  const uint32_t c[4] = {codes.x, codes.y, codes.z, codes.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t magnitude = c[i] & 0x77777777u, sign = (c[i] >> 3) & 0x11111111u;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t bytes = prmt(0x3E3C3800u, 0x46444240u, magnitude >> (16 * h)) |
                             prmt(0x00008000u, 0u, sign >> (16 * h));
      w[4 * i + 2 * h] = bits(__hmul2(as_half2(prmt(bytes, 0u, 0x1404u)), s));
      w[4 * i + 2 * h + 1] = bits(__hmul2(as_half2(prmt(bytes, 0u, 0x3424u)), s));
    }
  }
}

// The weights of ``Steps`` consecutive steps of a tile, which a warp asks for together.
template <int Steps>
struct Group {
  uint4 codes[Steps];
  uint32_t scales;  // kScaleBits a step
};
// Every read goes to a register of its own, without a condition: where ptxas has to merge two values of a register it waits
// for the read at once, and the products that should run meanwhile wait too.
template <int Steps>
__device__ __forceinline__ Group<Steps> load_group(const uint4* __restrict__ codes, const uint32_t* __restrict__ scales,
                                                   int group, int lane) {
  Group<Steps> g;
  g.scales = __ldcs(scales + group * 32 + lane);
#pragma unroll
  for (int st = 0; st < Steps; ++st) g.codes[st] = __ldcs(codes + (Steps * group + st) * 32 + lane);
  return g;
}

// acc += the staged activations [step][4 x 8 inputs][8 rows] of ``group`` times its weights.
template <int Steps>
__device__ __forceinline__ void multiply(float (&acc)[8], const Group<Steps>& g, const uint4* staged, int group, int lane) {
#pragma unroll
  for (int st = 0; st < Steps; ++st) {
    uint32_t w[16];
    decode_step(g.codes[st], (g.scales >> (kScaleBits * st)) & ((1u << kScaleBits) - 1), w);
    const uint4* a = staged + (Steps * group + st) * 32 + act_row(lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint4 v = a[j * 8];
      mma(acc, v.x, v.y, w[4 * j], w[4 * j + 1]);
      mma(acc, v.z, v.w, w[4 * j + 2], w[4 * j + 3]);
    }
  }
}

// A unit's rows of ``source`` [.., 32 steps] in multiply()'s order; rows past the unit are zero.
template <bool ByToken>
__device__ __forceinline__ void stage(uint4* staged, const half* __restrict__ source, int columns, const Plan& p,
                                      const Unit& u) {
  constexpr int batch = 4;
  const int total = columns;  // (columns / 8) pieces x 8 rows
  for (int i = threadIdx.x; i < total; i += batch * kThreads) {
    uint4 v[batch];
#pragma unroll
    for (int b = 0; b < batch; ++b) {
      const int at = i + b * kThreads, r = at % 8;
      v[b] = make_uint4(0, 0, 0, 0);
      if (at < total && r < u.size) {
        const int route = p.order[u.first + r];
        v[b] = __ldg(reinterpret_cast<const uint4*>(source + int64_t(ByToken ? route / kTop : route) * columns) + at / 8);
      }
    }
#pragma unroll
    for (int b = 0; b < batch; ++b)
      if (i + b * kThreads < total) staged[i + b * kThreads] = v[b];
  }
}

__device__ __forceinline__ half swiglu(float g, float u) {
  const float gate = fminf(__half2float(__float2half_rn(g)), 10.f);
  const float up = fmaxf(fminf(__half2float(__float2half_rn(u)), 10.f), -10.f);
  const float act = __half2float(__float2half_rn(gate / (1.f + expf(-gate))));
  return __float2half_rn(act * up);
}

// inner [routes, 576] = SwiGLU(gate x, up x) for this rank's routes; other rows are not written.
__global__ void __launch_bounds__(kThreads, 1)
    gate_up_kernel(half* __restrict__ inner, const half* __restrict__ x, const int* __restrict__ ids,
                   const float* __restrict__ probs, int routes,
                   const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales) {
  extern __shared__ uint4 staged[];  // [kHidden]
  __shared__ Plan plan;
  float* sums = reinterpret_cast<float*>(staged);  // [warp][256], after the products
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  make_plan(plan, ids, probs, routes);
  const int items = plan.unit[kExperts] * kGateUpItems;
  for (int item = blockIdx.x; item < items; item += gridDim.x) {
    const Unit u = unit_of(plan, item / kGateUpItems);
    const int pair = item % kGateUpItems;
    // warps 0..3: the gate tiles, 4..7: the up tiles; a tile's two warps take alternate K-groups
    const int tile = u.expert * kGateUpTiles + (warp >> 2) * (kInner / 32) + pair * kPairTiles + ((warp >> 1) & 1);
    const uint4* c = reinterpret_cast<const uint4*>(codes) + int64_t(tile) * kGateUpSteps * 32;
    const uint32_t* s = reinterpret_cast<const uint32_t*>(scales) + int64_t(tile) * kGateUpGroups * 32;
    auto g = load_group<kGateUpGroupSteps>(c, s, warp & 1, lane);
    stage<true>(staged, x, kHidden, plan, u);
    __syncthreads();
    float acc[8] = {};
    for (int at = warp & 1;; at += 2) {
      const bool last = at + 2 >= kGateUpGroups;
      decltype(g) next;  // on its way while the products of g run
      if (!last) next = load_group<kGateUpGroupSteps>(c, s, at + 2, lane);
      multiply(acc, g, staged, at, lane);
      if (last) break;
      g = next;
    }
    __syncthreads();
#pragma unroll
    for (int e = 0; e < 8; ++e) sums[(warp * 32 + lane) * 8 + e] = acc[e];
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int v = threadIdx.x + i * kThreads, t = v / 256, at = v % 256, l = at / 8, e = at % 8;
      const int row = out_token(l, e), n = (pair * kPairTiles + t) * 32 + out_row(l, e);
      const float gate = sums[2 * t * 256 + at] + sums[(2 * t + 1) * 256 + at];
      const float up = sums[(4 + 2 * t) * 256 + at] + sums[(5 + 2 * t) * 256 + at];
      if (row < u.size) inner[int64_t(plan.order[u.first + row]) * kInner + n] = swiglu(gate * kUnshift, up * kUnshift);
    }
    __syncthreads();
  }
}
static_assert(kPairTiles == 2 && kWarps == 8);

// rows [routes, 5120] FP16 = down . inner for this rank's routes; other rows are not written.
__global__ void __launch_bounds__(kThreads, 2)
    down_kernel(half* __restrict__ rows, const half* __restrict__ inner, const int* __restrict__ ids,
                const float* __restrict__ probs, int routes,
                const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales) {
  __shared__ Plan plan;
  __shared__ uint4 staged[kInner];
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  make_plan(plan, ids, probs, routes);
  const int items = plan.unit[kExperts] * kDownItems;
  for (int item = blockIdx.x; item < items; item += gridDim.x) {
    const Unit u = unit_of(plan, item / kDownItems);
    const int first = item % kDownItems * kWarps * kDownPasses + warp;  // this warp's tiles: first, first + kWarps
    const auto load = [&](int at) {
      const int64_t tile = int64_t(u.expert) * kDownTiles + first + at / kDownGroups * kWarps;
      return load_group<kDownGroupSteps>(reinterpret_cast<const uint4*>(codes + tile * (kDownCodes / kDownTiles)),
                                         reinterpret_cast<const uint32_t*>(scales + tile * (kDownScales / kDownTiles)),
                                         at % kDownGroups, lane);
    };
    auto g = load(0);
    stage<false>(staged, inner, kInner, plan, u);
    __syncthreads();
    float acc[8] = {};
    for (int at = 0;; ++at) {
      const bool last = at + 1 == kDownPasses * kDownGroups;
      decltype(g) next;
      if (!last) next = load(at + 1);
      multiply(acc, g, staged, at % kDownGroups, lane);
      if (at % kDownGroups == kDownGroups - 1) {
        const int tile = first + at / kDownGroups * kWarps;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int row = out_token(lane, e);
          if (row < u.size)
            rows[int64_t(plan.order[u.first + row]) * kHidden + tile * 32 + out_row(lane, e)] =
                __float2half_rn(acc[e] * kUnshift);
          acc[e] = 0.f;
        }
      }
      if (last) break;
      g = next;
    }
    __syncthreads();
  }
}

// out [tokens, 5120] FP16: this rank's routes' rows times their weights, in route order.
__global__ void combine_kernel(half* __restrict__ out, const half* __restrict__ rows, const float* __restrict__ probs,
                               int tokens) {
  const int token = blockIdx.y;
  float weight[kTop];
#pragma unroll
  for (int r = 0; r < kTop; ++r) weight[r] = __ldg(probs + token * kTop + r);
  for (int at = (blockIdx.x * blockDim.x + threadIdx.x); at < kHidden / 4; at += gridDim.x * blockDim.x) {
    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int r = 0; r < kTop; ++r) {
      if (weight[r] == 0.f) continue;  // possibly unwritten rows
      const half2* p = reinterpret_cast<const half2*>(rows + int64_t(token * kTop + r) * kHidden + 4 * at);
      const uint2 v = __ldg(reinterpret_cast<const uint2*>(p));
      const float2 a = __half22float2(as_half2(v.x)), b = __half22float2(as_half2(v.y));
      sum.x += a.x * weight[r];
      sum.y += a.y * weight[r];
      sum.z += b.x * weight[r];
      sum.w += b.y * weight[r];
    }
    reinterpret_cast<uint2*>(out + int64_t(token) * kHidden)[at] =
        make_uint2(bits(__floats2half2_rn(sum.x, sum.y)), bits(__floats2half2_rn(sum.z, sum.w)));
  }
}

}  // namespace

cudaError_t launch_gate_up(__half* inner, const __half* x, const int* ids, const float* probs, int tokens,
                           const uint8_t* codes, const uint8_t* scales, int workers, cudaStream_t stream) {
  static const cudaError_t attribute =
      cudaFuncSetAttribute(gate_up_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kHidden * 16);
  if (attribute != cudaSuccess) return attribute;
  gate_up_kernel<<<min(workers, tokens * kTop * kGateUpItems), kThreads, kHidden * 16, stream>>>(
      inner, x, ids, probs, tokens * kTop, codes, scales);
  return cudaGetLastError();
}

cudaError_t launch_down(__half* rows, const __half* inner, const int* ids, const float* probs, int tokens,
                        const uint8_t* codes, const uint8_t* scales, int workers, cudaStream_t stream) {
  down_kernel<<<min(2 * workers, tokens * kTop * kDownItems), kThreads, 0, stream>>>(rows, inner, ids, probs,
                                                                                    tokens * kTop, codes, scales);
  return cudaGetLastError();
}

cudaError_t launch_combine(__half* out, const __half* rows, const float* probs, int tokens, cudaStream_t stream) {
  combine_kernel<<<dim3(5, tokens), 256, 0, stream>>>(out, rows, probs, tokens);
  return cudaGetLastError();
}

}  // namespace ds41_draft_experts
