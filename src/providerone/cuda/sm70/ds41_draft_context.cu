// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1 DSpark context rows (SM70): from the ranks' gathered columns of verified tokens' projected taps to the three
// stages' window rings, in one launch of 80 CTAs, one per SM, that meet (ds41_meeting.cuh) between its steps:
//
//   state = FP16(x * r * w),  r = 1 / rms(x);   row = QDQ(RoPE(v * kv / rms(kv))),  kv = FP16(state KV^T) of each stage
//
// The projections stream their weights with spread_body (ds41_dense_planes.cuh; 6 tiles of 32 outputs x 512 columns a CTA)
// and leave products that the CTAs sum over the columns. FP16 cuts of the kv row and FP8 QDQ as in the oracle
// (dspark_reference.py). Built with --fmad=false (ds41_rotor_rope.cuh's helpers).
#include "ds41_draft_context_launch.h"
#include "ds41_meeting.cuh"
#include "ds41_rotor_rope.cuh"
#include "ds41_row_ops.cuh"

namespace ds41_draft_context {
namespace {
using namespace ds41_rows;
using dmvns::Seg;

constexpr int kSpread = ds41_dense::kSpread, kHalf = 64;

// FP16(v), a warp's share (values 2 lane, + 1 of either half) of 128 values, on the FP8 grid of their largest.
__device__ __forceinline__ void quantize(__half2 (&v)[2]) {
  const float2 x = __half22float2(v[0]), y = __half22float2(v[1]);
  const float scale = ds41_rotor::qdq_scale(warp_reduce<true>(fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(y.x), fabsf(y.y)))));
  const float inverse = ds41_rotor::qdq_inverse(scale);
  v[0] = __halves2half2(ds41_rotor::qdq_value(x.x, scale, inverse), ds41_rotor::qdq_value(x.y, scale, inverse));
  v[1] = __halves2half2(ds41_rotor::qdq_value(y.x, scale, inverse), ds41_rotor::qdq_value(y.y, scale, inverse));
}

// A window row from its FP16 kv projection (the lane's share: 2 values of every 64), by one warp: RMS norm, RoPE by the
// lane's cosine and sine, FP8 QDQ.
__device__ __forceinline__ void window_row(float2 (&v)[kDim / kHalf], float c, float s, const float* weight, float eps, __half* to) {
  const int lane = threadIdx.x & 31;
  float squares = 0.f;
#pragma unroll
  for (int k = 0; k < kDim / kHalf; ++k) squares += v[k].x * v[k].x + v[k].y * v[k].y;
  const float r = rsqrtf(warp_reduce<false>(squares) * (1.f / kDim) + eps);
#pragma unroll
  for (int q = 0; q < kDim / 128; ++q) {
    __half2 out[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int k = 2 * q + i, d = k * kHalf + 2 * lane;
      float2 x = make_float2(v[k].x * r * weight[d], v[k].y * r * weight[d + 1]);
      if (k == kDim / kHalf - 1) x = make_float2(x.x * c - x.y * s, x.x * s + x.y * c);
      out[i] = __floats2half2_rn(x.x, x.y);
    }
    quantize(out);
#pragma unroll
    for (int i = 0; i < 2; ++i) reinterpret_cast<__half2*>(to)[(2 * q + i) * 32 + lane] = out[i];
  }
}

// Row `row` of the gathered columns, RMS-normalized, by a CTA.
__device__ __forceinline__ void normalize(const Context& a, int row, __half* to) {
  constexpr int batch = kHidden / 4 / kThreads;
  const int width = kHidden / a.world;
  float4 v[batch];
  float squares = 0.f;
#pragma unroll
  for (int i = 0; i < batch; ++i) {
    const int at = (i * kThreads + threadIdx.x) * 4;
    const uint2 x = __ldg(reinterpret_cast<const uint2*>(a.parts + (int64_t(at / width) * a.rows + row) * width + at % width));
    const float2 lo = __half22float2(dmvns::h2(x.x)), hi = __half22float2(dmvns::h2(x.y));
    v[i] = make_float4(lo.x, lo.y, hi.x, hi.y);
    squares += lo.x * lo.x + lo.y * lo.y + (hi.x * hi.x + hi.y * hi.y);
  }
  __shared__ float energy[kThreads / 32];
  const int warp = threadIdx.x >> 5;
  squares = warp_reduce<false>(squares);
  if ((threadIdx.x & 31) == 0) energy[warp] = squares;
  __syncthreads();
  float total = 0.f;
#pragma unroll
  for (int k = 0; k < kThreads / 32; ++k) total += energy[k];
  const float r = rsqrtf(total * (1.f / kHidden) + a.eps);
#pragma unroll
  for (int i = 0; i < batch; ++i) {
    const int at = (i * kThreads + threadIdx.x) * 4;
    const float4 w = __ldg(reinterpret_cast<const float4*>(a.norm + at));
    reinterpret_cast<uint2*>(to + at)[0] = make_uint2(dmvns::u32(__floats2half2_rn(v[i].x * r * w.x, v[i].y * r * w.y)),
                                                      dmvns::u32(__floats2half2_rn(v[i].z * r * w.z, v[i].w * r * w.w)));
  }
}

template <int MT>
__global__ void __launch_bounds__(kThreads, 1) context_kernel(Context a, Seg first, Seg second, Seg third) {
  extern __shared__ uint4 staged[];
  float* const products = a.work;
  __half* const states = reinterpret_cast<__half*>(a.work + int64_t(kContextTiles) * kContextChunks * MT * 256);
  const int lane = threadIdx.x & 31, block = blockIdx.x;
  if (block < a.rows) normalize(a, block, states + int64_t(block) * kHidden);
  ds41_meeting::meet(a.meeting);
  static_assert(kDim / 32 % kSpread == 0, "a CTA's tiles are of one stage");
  const int tile = block % (kContextTiles / kSpread) * kSpread;
  const Seg own = select(tile < second.tile0, first, select(tile < third.tile0, second, third));
  constexpr int wide = kContextTiles / kSpread, groups = kHidden / 128 / kContextChunks;
  if (const int chunk = block / wide; chunk < kContextChunks) {
    float acc[MT][8] = {};
    const int unit = tile + (threadIdx.x >> 5);
    ds41_dense::spread_body<ds41_dense::kE8, MT>(own, unit - own.tile0, chunk * groups, groups, kHidden / 32, kHidden / 128,
                                                 staged, acc, [&] {
      ds41_dense::stage_rows<MT, true>(chunk * groups, groups, states, kHidden, a.rows, kHidden, staged);
    });
    put_products<MT>(products, int64_t(kContextTiles) * MT * 256, chunk, unit, acc);
  }
  ds41_meeting::meet(a.meeting);
  for (int u = block * kSpread + (threadIdx.x >> 5); u < a.rows * kStages; u += kBlocks * kSpread) {
    const int row = u / kStages, stage = u % kStages;
    const int64_t slot = a.slots[row], position = a.positions[row];
    const int64_t at = slot == a.scratch_slot ? a.scratch_rows[row] : position & (a.ring_rows - 1);
    if (slot < 0 || slot >= a.slot_count || at < 0 || at >= a.ring_rows) __trap();
    float2 v[kDim / kHalf];
#pragma unroll
    for (int k = 0; k < kDim / kHalf; ++k) {
      v[k] = sum_products<MT, kContextChunks, kContextTiles>(products, row, stage * (kDim / kHalf) + k);
      v[k] = __half22float2(__floats2half2_rn(v[k].x, v[k].y));
    }
    float c, s;
    sincosf(static_cast<float>(position) * a.frequencies[lane], &s, &c);
    window_row(v, c, s, a.kv_norm[stage], a.eps, a.ring + ((slot * kStages + stage) * a.ring_rows + at) * kDim);
  }
}

Seg planes_of(const ds41_dense::Segment& from, void* out, int64_t out_ld, int tile0 = 0) {
  Seg to{};
  to.codes = static_cast<const uint4*>(from.codes);
  to.high = static_cast<const uint4*>(from.high);
  to.scale = static_cast<const uint4*>(from.scale);
  to.out = static_cast<__half*>(out);
  to.out_ld = out_ld;
  to.n = from.n;
  to.fmt = from.fmt;
  to.tile0 = tile0;
  return to;
}

}  // namespace

cudaError_t launch(const Context& a, const ds41_dense::Segment (&kv)[kStages], int mt, cudaStream_t stream,
                   ds41_dense::Rows& outcome) {
  Seg planes[kStages];
  for (int s = 0; s < kStages; ++s) planes[s] = planes_of(kv[s], nullptr, 0, s * kDim / 32);
  outcome = ds41_dense::Rows::kLaunched;
#define ONE(T)                                                                                                             \
  if (mt == T) {                                                                                                           \
    static const cudaError_t attribute =                                                                                   \
        cudaFuncSetAttribute(context_kernel<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, context_shared_bytes(T));     \
    if (attribute != cudaSuccess) {                                                                                        \
      outcome = ds41_dense::Rows::kAttribute;                                                                              \
      return attribute;                                                                                                    \
    }                                                                                                                      \
    context_kernel<T><<<kBlocks, kThreads, context_shared_bytes(T), stream>>>(a, planes[0], planes[1], planes[2]);         \
    return cudaGetLastError();                                                                                             \
  }
  ONE(1);
  ONE(2);
  ONE(3);
  ONE(4);
  ONE(6);
  ONE(8);
#undef ONE
  outcome = ds41_dense::Rows::kUnsupported;
  return cudaSuccess;
}

}  // namespace ds41_draft_context
