// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1 DSpark routed experts (SM70): MXFP4 weights (E2M1 codes, one power-of-two scale per 32 inputs) through
// tensor cores, for one rank's 64 experts (ETP4 slices) and up to 80 tokens of 3 routes.
//
// Expert-major: a rank's routes are grouped by expert into units of up to 8 routes (one tensor-core tile), so a
// unit reads its expert's weights once. Every CTA derives the same plan from the route ids (make_plan).
//
// One launch of 80 CTAs, one per SM, that meet (ds41_meeting.cuh) between its steps: the products of gate and up, their
// sums and SwiGLU, the products of down, and the tokens' sums. The weights of a step are cut into cells, about 80 KB each, of
// which every CTA streams an equal run (stream): the loads of the next K-groups, and the next cell's activations, are on
// their way while a warp multiplies.
//
// Arithmetic: FP16 activations x exact weights (decode_step), FP32 accumulation in a fixed order per output (gate and up:
// eighths of the inputs, two by two, then in order); FP16 gate / up, SwiGLU (limit 10) and per-route down rows as the
// reference (vLLM silu_and_mul_with_clamp), then the route-weighted FP32 sum in route order, rounded once to FP16. A route's
// values do not depend on the other routes or their number.
// Route ids are local expert indices. A route of weight 0 (another rank owns it) contributes nothing; ids outside the
// bank trap.
#include "ds41_draft_experts_launch.h"
#include "ds41_meeting.cuh"

namespace ds41_draft_experts {
namespace {

constexpr int kWarps = 8;
constexpr int kRun = 5, kAhead = 2;             // a warp's K-groups in a cell, and those on their way
// gate / up: a cell is a quarter of the inputs of two gate and two up tiles, two warps a tile, which take alternate K-groups
constexpr int kPairs = kInner / 64, kQuarters = kGateUpGroups / (2 * kRun), kPairTiles = 4;
constexpr int kGateUpCells = kPairs * kQuarters, kGateUpRows = kHidden / kQuarters / 8 * kRows;
// down: a cell is eight tiles, a warp each
constexpr int kDownCells = kDownTiles / kWarps, kDownRows = kInner / 8 * kRows;
static_assert(kQuarters * 2 * kRun == kGateUpGroups && kDownGroups == kRun && kDownCells * kWarps == kDownTiles);
static_assert(kPartFloats == int64_t(kPairs) * kPairTiles * kQuarters * 256 && kGateUpRows >= kDownRows);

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

struct Group {  // four steps of one tile
  uint4 codes[4];
  uint32_t scales;
};
__device__ __forceinline__ void load_group(Group& g, const uint4* __restrict__ codes,
                                           const uint32_t* __restrict__ scales, int group, int steps, int lane) {
  g.scales = __ldcs(scales + group * 32 + lane);
#pragma unroll
  for (int st = 0; st < 4; ++st)
    if (4 * group + st < steps) g.codes[st] = __ldcs(codes + (4 * group + st) * 32 + lane);
}

// acc += the staged activations [step][4 x 8 inputs][8 rows] of K-group ``at`` times the weights of the tile's ``group``.
__device__ __forceinline__ void multiply(float (&acc)[8], const Group& g, const uint4* staged, int at, int group, int steps,
                                         int lane) {
#pragma unroll
  for (int st = 0; st < 4; ++st) {
    if (4 * group + st >= steps) break;
    uint32_t w[16];
    decode_step(g.codes[st], (g.scales >> (8 * st)) & 255u, w);
    const uint4* a = staged + (4 * at + st) * 32 + act_row(lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint4 v = a[j * 8];
      mma(acc, v.x, v.y, w[4 * j], w[4 * j + 1]);
      mma(acc, v.z, v.w, w[4 * j + 2], w[4 * j + 3]);
    }
  }
}

struct Place {        // a warp's K-groups in a cell: ``base + local + STRIDE k`` of the tile, k < kRun, whose activations are
  int64_t tile;       // staged at ``local + STRIDE k``
  int base, local;
};

// The cells of the plan's units (CELLS each) that are this CTA's, over tiles of STEPS steps. ``place(cell)``: this warp's;
// ``fetch(cell, i)``: the thread's i-th vector of the cell's activations, ROWS in all; ``finish(cell, acc)``: the
// warp's sums, called by all threads, which have met when it returns to the staged rows.
template <int CELLS, int STEPS, int STRIDE, int ROWS, class PlaceOf, class Fetch, class Finish>
__device__ __forceinline__ void stream(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales, int units,
                                       uint4* staged, PlaceOf place, Fetch fetch, Finish finish) {
  constexpr int loads = (ROWS + kThreads - 1) / kThreads;
  const int lane = threadIdx.x % 32, t = threadIdx.x, cells = units * CELLS;
  const int first = blockIdx.x * cells / kBlocks, end = (blockIdx.x + 1) * cells / kBlocks;
  if (first >= end) return;
  const auto load = [&](Group& g, const Place& p, int k) {
    load_group(g, reinterpret_cast<const uint4*>(codes) + p.tile * STEPS * 32,
               reinterpret_cast<const uint32_t*>(scales) + p.tile * ((STEPS + 3) / 4) * 32, p.base + p.local + STRIDE * k, STEPS, lane);
  };
  const auto put = [&](const uint4(&v)[loads], uint4* to) {
#pragma unroll
    for (int i = 0; i < loads; ++i)
      if (i * kThreads + t < ROWS) to[i * kThreads + t] = v[i];
  };
  Group g[kRun];
  uint4 rows[loads];
  Place at = place(first);
#pragma unroll
  for (int k = 0; k < kAhead; ++k) load(g[k], at, k);
#pragma unroll
  for (int i = 0; i < loads; ++i) rows[i] = fetch(first, i * kThreads + t);
  put(rows, staged);
  __syncthreads();
  for (int cell = first; cell < end; ++cell) {
    const bool more = cell + 1 < end;
    const uint4* const now = staged + (cell - first) % 2 * ROWS;
    Place next = at;
    if (more) {
      next = place(cell + 1);
#pragma unroll
      for (int i = 0; i < loads; ++i) rows[i] = fetch(cell + 1, i * kThreads + t);
    }
    float acc[8] = {};
#pragma unroll
    for (int k = 0; k < kRun; ++k) {
      if (k + kAhead < kRun) load(g[k + kAhead], at, k + kAhead);
      else if (more) load(g[k + kAhead - kRun], next, k + kAhead - kRun);
      multiply(acc, g[k], now, at.local + STRIDE * k, at.base + at.local + STRIDE * k, STEPS, lane);
    }
    finish(cell, acc);
    if (more) put(rows, staged + (cell + 1 - first) % 2 * ROWS);
    __syncthreads();
    at = next;
  }
}

__device__ __forceinline__ half swiglu(float g, float u) {
  const float gate = fminf(__half2float(__float2half_rn(g)), 10.f);
  const float up = fmaxf(fminf(__half2float(__float2half_rn(u)), 10.f), -10.f);
  const float act = __half2float(__float2half_rn(gate / (1.f + expf(-gate))));
  return __float2half_rn(act * up);
}

// out [tokens, 5120] FP16. parts [units][kPartFloats], inner [routes, 576] and rows [routes, 5120] are workspace.
__global__ void __launch_bounds__(kThreads, 1) experts_kernel(Args a) {
  __shared__ uint4 staged[2 * kGateUpRows];
  __shared__ float other[kPairTiles][256];
  __shared__ Plan plan;
  const int t = threadIdx.x, lane = t % 32, warp = t / 32, routes = a.tokens * kTop;
  make_plan(plan, a.ids, a.probs, routes);
  const int units = plan.unit[kExperts];

  const auto quarter_of = [](int cell) { return cell % kQuarters; };
  stream<kGateUpCells, kGateUpSteps, 2, kGateUpRows>(
      a.gate_up, a.gate_up_scales, units, staged,
      [&](int cell) {
        const int pair = cell % kGateUpCells / kQuarters;
        return Place{int64_t(unit_of(plan, cell / kGateUpCells).expert) * kGateUpTiles + (warp >> 2) * (kInner / 32) + pair * 2 +
                         ((warp >> 1) & 1),
                     quarter_of(cell) * 2 * kRun, warp & 1};
      },
      [&](int cell, int i) {
        const Unit u = unit_of(plan, cell / kGateUpCells);
        const int r = i % kRows;
        if (r >= u.size) return make_uint4(0u, 0u, 0u, 0u);
        return __ldg(reinterpret_cast<const uint4*>(a.x + int64_t(plan.order[u.first + r] / kTop) * kHidden) +
                     quarter_of(cell) * (kHidden / kQuarters / 8) + i / kRows);
      },
      [&](int cell, const float(&acc)[8]) {
        if (warp & 1)
#pragma unroll
          for (int e = 0; e < 8; ++e) other[warp >> 1][lane * 8 + e] = acc[e];
        __syncthreads();
        if (warp & 1) return;
        const float* const more = other[warp >> 1] + lane * 8;
        float4* const to = reinterpret_cast<float4*>(a.parts + int64_t(cell / kGateUpCells) * kPartFloats) +
                           ((cell % kGateUpCells / kQuarters * kPairTiles + (warp >> 1)) * kQuarters + quarter_of(cell)) * 64 + lane * 2;
        __stcs(to, make_float4(acc[0] + more[0], acc[1] + more[1], acc[2] + more[2], acc[3] + more[3]));
        __stcs(to + 1, make_float4(acc[4] + more[4], acc[5] + more[5], acc[6] + more[6], acc[7] + more[7]));
      });
  ds41_meeting::meet(a.meeting);

  for (int i = blockIdx.x * kThreads + t; i < units * (kInner / 32) * 256; i += kBlocks * kThreads) {
    const int tile = i / 256 % (kInner / 32), v = i % 256, row = out_token(v / 8, v % 8);
    const Unit u = unit_of(plan, i / 256 / (kInner / 32));
    if (row >= u.size) continue;
    const float* const from = a.parts + int64_t(i / 256 / (kInner / 32)) * kPartFloats + (tile / 2 * kPairTiles + tile % 2) * kQuarters * 256 + v;
    float gate = 0.f, up = 0.f;
#pragma unroll
    for (int q = 0; q < kQuarters; ++q) {
      gate += __ldcs(from + q * 256);
      up += __ldcs(from + (2 * kQuarters + q) * 256);
    }
    a.inner[int64_t(plan.order[u.first + row]) * kInner + tile * 32 + out_row(v / 8, v % 8)] = swiglu(gate * kUnshift, up * kUnshift);
  }
  ds41_meeting::meet(a.meeting);

  stream<kDownCells, kDownSteps, 1, kDownRows>(
      a.down, a.down_scales, units, staged,
      [&](int cell) {
        return Place{int64_t(unit_of(plan, cell / kDownCells).expert) * kDownTiles + cell % kDownCells * kWarps + warp, 0, 0};
      },
      [&](int cell, int i) {
        const Unit u = unit_of(plan, cell / kDownCells);
        const int r = i % kRows;
        if (i >= kDownRows || r >= u.size) return make_uint4(0u, 0u, 0u, 0u);
        return reinterpret_cast<const uint4*>(a.inner + int64_t(plan.order[u.first + r]) * kInner)[i / kRows];
      },
      [&](int cell, const float(&acc)[8]) {
        const Unit u = unit_of(plan, cell / kDownCells);
        const int tile = cell % kDownCells * kWarps + warp;
#pragma unroll
        for (int e = 0; e < 8; e += 2) {
          const int row = out_token(lane, e);
          if (row < u.size)
            *reinterpret_cast<half2*>(a.rows + int64_t(plan.order[u.first + row]) * kHidden + tile * 32 + out_row(lane, e)) =
                __floats2half2_rn(acc[e] * kUnshift, acc[e + 1] * kUnshift);
        }
        __syncthreads();
      });
  ds41_meeting::meet(a.meeting);

  for (int i = blockIdx.x * kThreads + t; i < a.tokens * (kHidden / 4); i += kBlocks * kThreads) {
    const int token = i / (kHidden / 4), at = i % (kHidden / 4);
    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int r = 0; r < kTop; ++r) {
      const float weight = __ldg(a.probs + token * kTop + r);
      if (weight == 0.f) continue;  // possibly unwritten rows
      const uint2 v = __ldcs(reinterpret_cast<const uint2*>(a.rows + int64_t(token * kTop + r) * kHidden) + at);
      const float2 p = __half22float2(as_half2(v.x)), q = __half22float2(as_half2(v.y));
      sum.x += p.x * weight;
      sum.y += p.y * weight;
      sum.z += q.x * weight;
      sum.w += q.y * weight;
    }
    reinterpret_cast<uint2*>(a.out + int64_t(token) * kHidden)[at] =
        make_uint2(bits(__floats2half2_rn(sum.x, sum.y)), bits(__floats2half2_rn(sum.z, sum.w)));
  }
}

}  // namespace

cudaError_t launch(const Args& args, cudaStream_t stream) {
  experts_kernel<<<kBlocks, kThreads, 0, stream>>>(args);
  return cudaGetLastError();
}

}  // namespace ds41_draft_experts
