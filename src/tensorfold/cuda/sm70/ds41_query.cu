// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1 decode rows (SM70): from the attention's input rows to the operands of its scores, in one launch.
//
//   low, kv     = FP16(x QA^T), FP16(x KV^T)
//   query[t, h] = H64(RoPE((W (w * low_t))_h * r_t)),  r_t = 1 / rms(low_t)
//   window[t]   = RotorQuant(RoPE(v * kv_t / rms(kv_t)))     (codec 11: H64 basis, 4-bit codes, FP16 scale a half group)
//
// The CTAs stream QA and KV as dense_spread does (ds41_dense_planes.cuh: 8 tiles x 512 columns each), leave their products
// in `work`, meet (ds41_meeting.cuh), sum them over the columns, in order, and meet. low_t's RMS is one factor of its
// token, so W multiplies FP16(w * low_t) and the factor follows. W streams likewise (8 tiles x 256 columns a CTA); its
// products and the rows' factors go to `work`, and the CTAs meet. Then warps take the outputs in blocks of 64 values, the
// basis' width: the query blocks sum their products over W's columns, in order; the window rows' half groups follow them.
// RoPE turns the last 64 values of a head and of a window row. No value after low and kv is rounded to FP16 before the result.
//
// An indexer layer's rows also give its operands, whose two FP16 projections ride along as tiles of 32 outputs, a CTA each
// (matrix_tile), and whose 64-value blocks follow the window's:
//   index[t, h] = FP4(RoPE((I (w * low_t))_h * r_t)),  head[t, h] = FP16((P x_t)_h / 64)
// A token's result is a fixed function of its own rows. Values that are not finite, and scales a window row cannot hold,
// are reported in `status` and trap, as in rotorquant_q4.cu.
#include <type_traits>

#include "ds41_meeting.cuh"
#include "ds41_query_launch.h"
#include "ds41_row_ops.cuh"

namespace ds41_query {
namespace {
using namespace ds41_rows;
using ds41_dense::kSpread;

// Where the parts of `work` begin.
template <int MT>
constexpr int64_t kFactors = factor_floats(MT);
template <int MT>
constexpr int64_t kHeadProducts = head_floats(MT);
template <int MT>
constexpr int64_t kIndexProducts = index_floats(MT);

__device__ __forceinline__ void fail(const Args& a, int errors) {
  atomicOr(a.status, errors);
  atomicCAS(a.status + 1, -2, a.layer);
  asm volatile("trap;");
}

// The cosine and sine of the token's RoPE pair i.
__device__ __forceinline__ float2 turned(const Args& a, int token, int i) {
  const float* const row = a.rope + token * 64;
  return make_float2(row[i], row[32 + i]);
}

// Block (token, b): query values [64 b, 64 b + 64) of the token's 8 x 512.
template <int MT>
__device__ __forceinline__ void query_block(const Args& a, int token, int b, float* x) {
  const int lane = threadIdx.x & 31;
  const bool live = a.valid[token];  // all loads first, none behind a condition on another's value
  const float factor = __ldcs(a.work + kFactors<MT> + token);
  const float2 turn = turned(a, token, lane);
  float2 v = times(sum_products<MT, kChunks, kTiles>(a.work + kValueFloats, token, b), factor);
  if (b % 8 == 7) v = rope(turn, v);
  if (!live) v = make_float2(0.f, 0.f);
  v = basis(x, lane, v);
  const __half lo = __float2half_rn(v.x), hi = __float2half_rn(v.y);
  if (__any_sync(kAll, !isfinite(__half2float(lo)) || !isfinite(__half2float(hi)))) fail(a, 1);
  __half* const out = a.query + static_cast<int64_t>(token) * kOut + b * kHalfGroup + first_of<16>(lane);
  out[0] = lo;
  out[16] = hi;
}

// Half group g (64 values) of the token's window row.
template <int MT>
__device__ __forceinline__ void window_block(const Args& a, int token, int g, float* x) {
  const int lane = threadIdx.x & 31, column = g * kHalfGroup + 2 * lane;
  const bool live = a.valid[token];  // as in query_block
  const float factor = __ldcs(a.work + kFactors<MT> + kMaxTokens + token);
  const float2 weight = make_float2(a.kv_weight[column], a.kv_weight[column + 1]), turn = turned(a, token, lane);
  const int64_t position = a.ring ? a.positions[token] : -1;
  const int slot = a.ring ? a.slot[token] : -1;
  float2 v = __half22float2(*reinterpret_cast<const __half2*>(reinterpret_cast<const __half*>(a.work) + token * kWindow + column));
  v = make_float2(__fmul_rn(__fmul_rn(v.x, factor), weight.x), __fmul_rn(__fmul_rn(v.y, factor), weight.y));
  if (g == 7) v = rope(turn, v);
  if (!live) v = make_float2(0.f, 0.f);
  uint8_t code;
  __half half;
  if (const int errors = encode(x, lane, v, code, half)) fail(a, errors);
  const auto put = [&](uint8_t* row) {
    row[column / 2] = code;
    if (lane == 0) reinterpret_cast<uint16_t*>(row + kWindow / 2)[g] = __half_as_ushort(half);
  };
  put(a.window + static_cast<int64_t>(token) * kRowBytes);
  if (live && position >= 0 && slot >= 0 && slot < a.slots)
    put(a.ring + (static_cast<int64_t>(slot) * kRing + position % kRing) * kRowBytes);
}

// Block (token, b): index query values [64 b, 64 b + 64) of the token's 4 x 128, in groups of 32 at one scale; with the
// first, the token's head weights.
template <int MT>
__device__ __forceinline__ void index_block(const Args& a, int token, int b) {
  const int lane = threadIdx.x & 31;
  const bool live = a.valid[token];
  __half2* const out = reinterpret_cast<__half2*>(a.index + static_cast<int64_t>(token) * (kIndex + kIndexHeads));
  const float factor = __ldcs(a.work + kFactors<MT> + token);
  const float2 turn = turned(a, token, lane);
  float2 v = times(sum_products<MT, kChunks, kIndexTiles>(a.work + kIndexProducts<MT>, token, b), factor);
  if (b & 1) v = rope(turn, v);
  if (!live) v = make_float2(0.f, 0.f);
  const float scale = __uint_as_float(fp4_exponent(v) << 23);
  out[b * 32 + lane] = __floats2half2_rn(fp4_value(v.x, scale), fp4_value(v.y, scale));
  if (b == 0 && lane < kIndexHeads / 2) {
    v = sum_products<MT, kRowChunks, 1>(a.work + kHeadProducts<MT>, token, 0);
    out[kIndex / 2 + lane] = live ? __floats2half2_rn(__fmul_rn(v.x, 1.f / 64), __fmul_rn(v.y, 1.f / 64)) : __floats2half2_rn(0.f, 0.f);
  }
}

// The products of one tile of an FP16 matrix (rows [outputs <= 32][ld]) with the CTA's staged K-groups [first, first + GC),
// into products [MT][256]: each warp takes GC / 2 of their steps of 32 columns, and the warps' sums meet in `staged`, which
// holds 8 x MT x 256 floats and whose activations end here.
template <int MT, int GC>
__device__ __forceinline__ void matrix_tile(const __half* rows, int64_t ld, int outputs, int first, uint4* staged,
                                            float* products) {
  constexpr int warps = kThreads / 32, steps = GC * 4 / warps, vectors = MT * 64;
  static_assert(steps * warps == GC * 4, "the warps share the steps");
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int row = tile_output(lane);
  float acc[MT][8] = {};
#pragma unroll
  for (int i = 0; i < steps; ++i) {
    const int step = warp + i * warps;
    uint4 w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      w[j] = row < outputs ? reinterpret_cast<const uint4*>(rows + row * ld + first * 128 + step * 32)[j]
                           : make_uint4(0u, 0u, 0u, 0u);
    add_step<MT, GC>(acc, staged + (step >> 2) * 128 + (step & 3) * 32 + tile_token(lane), w);
  }
  __syncthreads();
  float4* const sums = reinterpret_cast<float4*>(staged);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    float4* const own = sums + warp * vectors + (mt * 32 + lane) * 2;
    own[0] = make_float4(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3]);
    own[1] = make_float4(acc[mt][4], acc[mt][5], acc[mt][6], acc[mt][7]);
  }
  __syncthreads();
  for (int p = threadIdx.x; p < vectors; p += kThreads) {
    float4 sum = sums[p];
#pragma unroll
    for (int w = 1; w < warps; ++w) {
      const float4 other = sums[w * vectors + p];
      sum = make_float4(__fadd_rn(sum.x, other.x), __fadd_rn(sum.y, other.y), __fadd_rn(sum.z, other.z),
                        __fadd_rn(sum.w, other.w));
    }
    __stcs(reinterpret_cast<float4*>(products) + p, sum);
  }
}

// low and kv of every token: qa (tiles below kLowTiles) and kv, products and then sums. `next` sends for the weights of what
// follows, once this CTA's own are on their way: they need no result, and the registers hold both (WIDE: next's are Q8_0's).
// Warp 0 does so behind its CTA's arrival: a release waits for the loads that its warp still has under way.
template <int MT, bool WIDE, class Next>
__device__ __forceinline__ void project_rows(const Args& a, const dmvns::Seg& qa, const dmvns::Seg& kv, uint4* staged,
                                             const Next& next) {
  constexpr long long block = static_cast<long long>(kRowTiles) * MT * 256;
  float* const products = a.work + kValueFloats;
  const int index = blockIdx.y * kWide + blockIdx.x, chunk = index / kRowWide;
  const auto early = [&] { if (threadIdx.x >= 32) next(); };
  if (chunk < kRowChunks) {
    const int tile = index % kRowWide * kSpread + (threadIdx.x >> 5);
    const dmvns::Seg sg = select(tile < kLowTiles, qa, kv);
    float acc[MT][8] = {};
    const auto stream = [&](auto format) {
      constexpr int FMT = decltype(format)::value, depth = FMT != ds41_dense::kQ5K ? 2 : MT <= 4 ? kRowStage + 1 : WIDE ? 3 : 4;
      ds41_dense::spread_body<FMT, MT, false, false, depth>(sg, tile - sg.tile0, true, chunk * kRowStage, kRowStage, kRowStage,
                                                            kHidden / 32, kRowGroups, a.rows, static_cast<int>(a.stride),
                                                            a.tokens, kHidden, staged, acc, nullptr, early);
    };
    if (sg.fmt == ds41_dense::kQ8)
      stream(std::integral_constant<int, ds41_dense::kQ8>{});
    else
      stream(std::integral_constant<int, ds41_dense::kQ5K>{});
    put_products<MT>(products, block, chunk, tile, acc);
  } else {
    early();
  }
  if (chunk >= kRowChunks && a.index) {
    const int part = index - kRowWide * kRowChunks;
    ds41_dense::stage_rows<MT, false, false>(part * kRowStage, kRowStage, a.rows, static_cast<int>(a.stride), a.tokens, kHidden,
                                             staged, nullptr);
    __syncthreads();
    matrix_tile<MT, kRowStage>(a.head_weight, kHidden, kIndexHeads, part * kRowStage, staged,
                               a.work + kHeadProducts<MT> + part * MT * 256);
  }
  const unsigned long long all = ds41_meeting::arrive(a.meeting, kBlocks, index == 0);
  if (threadIdx.x < 32) next();
  ds41_meeting::await(a.meeting, all);
  for (int p = index * kThreads + threadIdx.x; p < block / 2; p += kBlocks * kThreads) {
    float2 part[kRowChunks];
#pragma unroll
    for (int c = 0; c < kRowChunks; ++c) part[c] = __ldcs(reinterpret_cast<const float2*>(products + c * block) + p);
    const float2 sum = total<kRowChunks>(part);
    const int tile = p / (MT * 128);
    const dmvns::Seg sg = select(tile < kLowTiles, qa, kv);
    ds41_dense::write_pair(sg, p / 128 % MT, tile - sg.tile0, p % 128 * 2, sum, a.tokens, false);
  }
  ds41_meeting::meet(a.meeting);
}
static_assert(kLowTiles % kSpread == 0, "a CTA's tiles are of one projection");
static_assert(kStage * 128 * 16 >= kSpread * kHalfGroup * int(sizeof(float)), "the blocks' values fit at one row tile");
static_assert(kRowStage * 128 * 16 >= kSpread * 256 * int(sizeof(float)), "matrix_tile's sums fit at each row tile");

template <int FMT, int MT>
__global__ void __launch_bounds__(kThreads, 1) query_kernel(Args a, dmvns::Seg qa, dmvns::Seg kv, dmvns::Seg planes) {
  extern __shared__ uint4 staged[];  // shared_bytes(MT): the activations of a CTA's K-groups, then its blocks' values
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, chunk = blockIdx.y;
  const int tile = blockIdx.x * kSpread + warp, index = chunk * kWide + blockIdx.x;
  constexpr long long block = static_cast<long long>(kTiles) * MT * 256;
  float* const products = a.work + kValueFloats;
  ds41_dense::Loaded<FMT> held[kStage];
  project_rows<MT, FMT != ds41_dense::kQ5K>(a, qa, kv, staged, [&] {
#pragma unroll
    for (int g = 0; g < kStage; ++g)
      ds41_dense::load_planes<FMT>(held[g], planes, tile, chunk * kStage + g, kLow / 32, kGroups, lane);
  });
  // The factor of a row, by one warp that has everyone wait for it: its loads leave with those of the activations.
  const int unit = index * kSpread + warp;
  const bool scales = unit < 2 * a.tokens, second = unit & 1;
  RowWords<kLow / 256> row;
  if (scales) row.fetch(second ? reinterpret_cast<const __half*>(a.work) + (unit >> 1) * kWindow : a.low + (unit >> 1) * kLow,
                        second ? kWindow : kLow);
  ds41_dense::stage_rows<MT, true, true>(chunk * kStage, kStage, a.low, kLow, a.tokens, kLow, staged, a.low_weight);
  if (scales) {
    const float factor = row.rms_factor(second ? kWindow : kLow, a.eps);
    if (lane == 0)
      __stcs(a.work + kFactors<MT> + second * kMaxTokens + (unit >> 1), second ? factor : __fmul_rn(factor, a.low_scale));
  }
  __syncthreads();
  float acc[MT][8] = {};
#pragma unroll 1
  for (int g = 0; g < kStage; ++g) {
    ds41_dense::spread_group<FMT, MT>(held[0], staged + g * 128, kStage, acc);
    held[0] = held[1];
  }
  put_products<MT>(products, block, chunk, tile, acc);
  if (a.index)
    matrix_tile<MT, kStage>(a.index_weight + blockIdx.x * 32 * kLow, kLow, 32, chunk * kStage, staged,
                            a.work + kIndexProducts<MT> + (chunk * kIndexTiles + blockIdx.x) * MT * 256);
  ds41_meeting::meet(a.meeting);
  float* const x = reinterpret_cast<float*>(staged) + warp * kHalfGroup;
  constexpr int queries = kOut / kHalfGroup, windows = kWindow / kHalfGroup, eights = queries / windows;
  static_assert(kIndex / kHalfGroup == windows && queries % windows == 0);
  for (int u = unit; u < a.tokens * (queries + windows + (a.index ? windows : 0)); u += kBlocks * kSpread) {
    const int row = u / windows - a.tokens * eights;    // of the window blocks, then of the index blocks
    if (row < 0) query_block<MT>(a, u / queries, u % queries, x);
    else if (row < a.tokens) window_block<MT>(a, row, u % windows, x);
    else index_block<MT>(a, row - a.tokens, u % windows);
    __syncwarp();
  }
}

template <int FMT, int MT>
cudaError_t start(const Args& a, const dmvns::Seg& qa, const dmvns::Seg& kv, const dmvns::Seg& planes, cudaStream_t stream,
                  ds41_dense::Rows& outcome) {
  const int bytes = static_cast<int>(shared_bytes(MT));
  static const cudaError_t attribute =
      cudaFuncSetAttribute(query_kernel<FMT, MT>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  if (attribute != cudaSuccess) {
    outcome = ds41_dense::Rows::kAttribute;
    return attribute;
  }
  outcome = ds41_dense::Rows::kLaunched;
  query_kernel<FMT, MT><<<dim3(kWide, kChunks), kThreads, bytes, stream>>>(a, qa, kv, planes);
  return cudaGetLastError();
}

dmvns::Seg planes_of(const ds41_dense::Segment& from) {
  dmvns::Seg to{};
  to.codes = static_cast<const uint4*>(from.codes);
  to.high = static_cast<const uint4*>(from.high);
  to.scale = static_cast<const uint4*>(from.scale);
  to.n = from.n;
  to.fmt = from.fmt;
  return to;
}

// One warp per (table, token): the 64 values that `rope` turns by.
__global__ void __launch_bounds__(kThreads, 1) rope_kernel(RopeArgs a) {
  const int at = blockIdx.x * (kThreads / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
  if (at >= 2 * a.tokens) return;
  const int which = at / a.tokens;
  const float2 pair = rope_pair(a.table[which], a.length[which], a.positions[at % a.tokens], lane);
  a.out[at * 64 + lane] = pair.x;
  a.out[at * 64 + 32 + lane] = pair.y;
}

}  // namespace

cudaError_t rope_launch(const RopeArgs& a, cudaStream_t stream) {
  constexpr int warps = kThreads / 32;
  rope_kernel<<<(2 * a.tokens + warps - 1) / warps, kThreads, 0, stream>>>(a);
  return cudaGetLastError();
}

cudaError_t launch(const Args& a, const ds41_dense::Segment& qa, const ds41_dense::Segment& kv,
                   const ds41_dense::Segment& wq_b, int mt, cudaStream_t stream, ds41_dense::Rows& outcome) {
  dmvns::Seg low = planes_of(qa), values = planes_of(kv);
  low.out = a.low;
  low.out_ld = kLow;
  values.out = reinterpret_cast<__half*>(a.work);
  values.out_ld = kWindow;
  values.tile0 = kLowTiles;
  const dmvns::Seg planes = planes_of(wq_b);
#define ONE(T)                                                                                                         \
  if (mt == T && wq_b.fmt == ds41_dense::kQ5K) return start<ds41_dense::kQ5K, T>(a, low, values, planes, stream, outcome);  \
  if (mt == T && wq_b.fmt == ds41_dense::kQ8) return start<ds41_dense::kQ8, T>(a, low, values, planes, stream, outcome);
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

}  // namespace ds41_query
