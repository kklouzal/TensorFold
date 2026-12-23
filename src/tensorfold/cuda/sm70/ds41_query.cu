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

#include "ds41_dense_planes.cuh"
#include "ds41_meeting.cuh"
#include "ds41_query_launch.h"
#include "rotorquant_q4.cuh"

namespace ds41_query {
namespace {
using ds41_dense::kSpread;

constexpr uint32_t kAll = 0xffffffffu;
// Where the parts of `work` begin.
template <int MT>
constexpr int64_t kFactors = factor_floats(MT);
template <int MT>
constexpr int64_t kHeadProducts = head_floats(MT);
template <int MT>
constexpr int64_t kIndexProducts = index_floats(MT);

template <bool MAXIMUM>
__device__ __forceinline__ float warp_reduce(float v) {
#pragma unroll
  for (int bit = 16; bit; bit >>= 1) {
    const float other = __shfl_xor_sync(kAll, v, bit);
    v = MAXIMUM ? fmaxf(v, other) : __fadd_rn(v, other);
  }
  return v;
}

// 1 / rms of `count` FP16 values that this launch wrote, by one warp.
__device__ __forceinline__ float rms_factor(const __half* row, int count, float eps) {
  float sum = 0.f;
#pragma unroll 4
  for (int i = 0; i < count / 256; ++i) {
    const uint4 v = reinterpret_cast<const uint4*>(row)[i * 32 + (threadIdx.x & 31)];
    const uint32_t word[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 x = __half22float2(*reinterpret_cast<const __half2*>(word + k));
      sum = __fmaf_rn(x.x, x.x, sum);
      sum = __fmaf_rn(x.y, x.y, sum);
    }
  }
  return rsqrtf(__fadd_rn(__fdiv_rn(warp_reduce<false>(sum), float(count)), eps));
}

__device__ __forceinline__ void fail(const Args& a, int errors) {
  atomicOr(a.status, errors);
  atomicCAS(a.status + 1, -2, a.layer);
  asm volatile("trap;");
}

// RoPE of pair i of a rotary block's 32.
__device__ __forceinline__ float2 rope(const Args& a, int64_t position, int i, float2 v) {
  float c, s;
  if (position < a.length) {
    c = a.table[position * 64 + i];
    s = a.table[position * 64 + 32 + i];
  } else {
    const float angle = __fmul_rn(float(position), a.table[a.length * 64 + i]);
    c = cosf(angle);
    s = sinf(angle);
  }
  return make_float2(__fmaf_rn(v.x, c, -__fmul_rn(v.y, s)), __fmaf_rn(v.x, s, __fmul_rn(v.y, c)));
}

// A stage of the H64 basis (tf_rq4::quaternion<LOW, false> without its * 0.5) on x[64] by one warp: lane i + 16 p
// computes values 2 p and 2 p + 1 of quad i.
template <int LOW>
__device__ __forceinline__ float2 stage(const float* x, int lane) {
  const int i = lane & 15, base = i / LOW * (4 * LOW) + i % LOW;
  const float p = x[base], b = x[base + LOW], c = x[base + 2 * LOW], d = x[base + 3 * LOW];
  return lane < 16 ? make_float2(__fsub_rn(__fsub_rn(__fsub_rn(p, b), c), d), __fadd_rn(__fsub_rn(__fadd_rn(p, b), c), d))
                   : make_float2(__fsub_rn(__fadd_rn(__fadd_rn(p, b), c), d), __fadd_rn(__fadd_rn(__fsub_rn(p, b), c), d));
}
template <int LOW>
__device__ __forceinline__ int first_of(int lane) {
  const int i = lane & 15;
  return i / LOW * (4 * LOW) + i % LOW + (lane < 16 ? 0 : 2 * LOW);
}

// The basis on the warp's values v = (x[2 lane], x[2 lane + 1]); lane gets values first_of<16>(lane) and 16 further.
__device__ __forceinline__ float2 basis(float* x, int lane, float2 v) {
  x[2 * lane] = __fmul_rn(v.x, 0.125f);
  x[2 * lane + 1] = __fmul_rn(v.y, 0.125f);
  __syncwarp();
  v = stage<1>(x, lane);
  __syncwarp();
  x[first_of<1>(lane)] = v.x;
  x[first_of<1>(lane) + 1] = v.y;
  __syncwarp();
  v = stage<4>(x, lane);
  __syncwarp();
  x[first_of<4>(lane)] = v.x;
  x[first_of<4>(lane) + 4] = v.y;
  __syncwarp();
  v = stage<16>(x, lane);
  __syncwarp();
  return v;
}

// Outputs 64 b + 2 lane and the next of a token, from a projection's products [CHUNKS][TILES][MT][256] summed in order.
template <int MT, int CHUNKS, int TILES>
__device__ __forceinline__ float2 sum_products(const float* products, int token, int b) {
  const int lane = threadIdx.x & 31, tile = 2 * b + (lane >> 4), c = 2 * (lane & 15), at = token & 7;
  // write_pair's map: the accumulator (thread, element) that holds column c of the tile for row `at` of a row tile
  const int thread = (at & 1) | ((c >> 1) & 1) << 1 | (c >> 3) << 2 | (at & 4) << 2, e = (at & 2) | (c & 4);
  constexpr long long chunk = static_cast<long long>(TILES) * MT * 256;
  const float2* from =
      reinterpret_cast<const float2*>(products + ((static_cast<long long>(tile) * MT + (token >> 3)) * 32 + thread) * 8 + e);
  float2 part[CHUNKS], v;
#pragma unroll
  for (int k = 0; k < CHUNKS; ++k) part[k] = __ldcs(from + k * (chunk / 2));
  v = part[0];
#pragma unroll
  for (int k = 1; k < CHUNKS; ++k) v = make_float2(__fadd_rn(v.x, part[k].x), __fadd_rn(v.y, part[k].y));
  return v;
}

// Block (token, b): query values [64 b, 64 b + 64) of the token's 8 x 512.
template <int MT>
__device__ __forceinline__ void query_block(const Args& a, int token, int b, float* x) {
  const int lane = threadIdx.x & 31;
  float2 v = sum_products<MT, kChunks, kTiles>(a.work + kValueFloats, token, b);
  if (a.valid[token]) {
    const float factor = __ldcs(a.work + kFactors<MT> + token);
    v = make_float2(__fmul_rn(v.x, factor), __fmul_rn(v.y, factor));
    if (b % 8 == 7) v = rope(a, a.positions[token], lane, v);
  } else {
    v = make_float2(0.f, 0.f);
  }
  v = basis(x, lane, v);
  const __half lo = __float2half_rn(v.x), hi = __float2half_rn(v.y);
  if (__any_sync(kAll, !isfinite(__half2float(lo)) || !isfinite(__half2float(hi)))) fail(a, 1);
  __half* const out = a.query + static_cast<int64_t>(token) * kOut + b * kHalfGroup + first_of<16>(lane);
  out[0] = lo;
  out[16] = hi;
}

// Half group g (64 values) of the token's window row: tf_rq4::encode_component<11> and store_encoded_halves by one warp.
template <int MT>
__device__ __forceinline__ void window_block(const Args& a, int token, int g, float* x) {
  const int lane = threadIdx.x & 31, column = g * kHalfGroup + 2 * lane;
  float2 v = make_float2(0.f, 0.f);
  if (a.valid[token]) {
    const float factor = __ldcs(a.work + kFactors<MT> + kMaxTokens + token);
    v = __half22float2(*reinterpret_cast<const __half2*>(reinterpret_cast<const __half*>(a.work) + token * kWindow + column));
    v = make_float2(__fmul_rn(__fmul_rn(v.x, factor), a.kv_weight[column]),
                    __fmul_rn(__fmul_rn(v.y, factor), a.kv_weight[column + 1]));
    if (g == 7) v = rope(a, a.positions[token], lane, v);
  }
  if (__any_sync(kAll, !isfinite(v.x) || !isfinite(v.y))) fail(a, 2);
  const float maximum = warp_reduce<true>(fmaxf(fabsf(v.x), fabsf(v.y))), over = maximum > 0.f ? maximum : 1.f;
  v = make_float2(__fdiv_rn(v.x, over), __fdiv_rn(v.y, over));
  const float energy = warp_reduce<false>(__fadd_rn(__fmul_rn(v.x, v.x), __fmul_rn(v.y, v.y)));
  const float norm = __fsqrt_rn(__fmul_rn(energy, 1.f / kHalfGroup)), unit = norm > 0.f ? norm : 1.f;
  v = basis(x, lane, make_float2(__fdiv_rn(v.x, unit), __fdiv_rn(v.y, unit)));
  const int lo = tf_rq4::index(v.x), hi = tf_rq4::index(v.y);
  const float p = tf_rq4::centroid(lo), q = tf_rq4::centroid(hi);
  const float coded = warp_reduce<false>(__fadd_rn(__fmul_rn(p, p), __fmul_rn(q, q)));
  const __half half = __float2half_rn(__fmul_rn(__fmul_rn(maximum, norm), __fsqrt_rn(__fdiv_rn(float(kHalfGroup), coded))));
  const float scale = __half2float(half), largest = __fmul_rn(tf_rq4::centroid(15), scale);
  if (!isfinite(scale) || (maximum > 0.f && scale == 0.f) || !isfinite(__half2float(__float2half_rn(largest)))) fail(a, 8);
  int* const codes = reinterpret_cast<int*>(x);
  codes[first_of<16>(lane)] = lo;
  codes[first_of<16>(lane) + 16] = hi;
  __syncwarp();
  const uint8_t code = static_cast<uint8_t>(codes[2 * lane] | codes[2 * lane + 1] << 4);
  const auto put = [&](uint8_t* row) {
    row[column / 2] = code;
    if (lane == 0) reinterpret_cast<uint16_t*>(row + kWindow / 2)[g] = __half_as_ushort(half);
  };
  put(a.window + static_cast<int64_t>(token) * kRowBytes);
  if (a.ring && a.valid[token] && a.positions[token] >= 0 && a.slot[token] >= 0 && a.slot[token] < a.slots)
    put(a.ring + (static_cast<int64_t>(a.slot[token]) * kRing + a.positions[token] % kRing) * kRowBytes);
}

// quant_rope's FP4 (E2M1) value of v at a scale that is a power of two, both ties to even.
__device__ __forceinline__ float fp4(float v, float scale) {
  const float a = __fdiv_rn(fabsf(v), scale);
  const float level = a >= 1.75f ? (a > 5.f ? 6.f : a >= 3.5f ? 4.f : a > 2.5f ? 3.f : 2.f)
                                 : (a > 1.25f ? 1.5f : a >= 0.75f ? 1.f : a > 0.25f ? 0.5f : 0.f);
  return copysignf(__fmul_rn(level, scale), v);
}

// Block (token, b): index query values [64 b, 64 b + 64) of the token's 4 x 128, in groups of 32 at one scale; with the
// first, the token's head weights.
template <int MT>
__device__ __forceinline__ void index_block(const Args& a, int token, int b) {
  const int lane = threadIdx.x & 31;
  const bool live = a.valid[token];
  __half2* const out = reinterpret_cast<__half2*>(a.index + static_cast<int64_t>(token) * (kIndex + kIndexHeads));
  float2 v = sum_products<MT, kChunks, kIndexTiles>(a.work + kIndexProducts<MT>, token, b);
  if (live) {
    const float factor = __ldcs(a.work + kFactors<MT> + token);
    v = make_float2(__fmul_rn(v.x, factor), __fmul_rn(v.y, factor));
    if (b & 1) v = rope(a, a.positions[token], lane, v);
  } else {
    v = make_float2(0.f, 0.f);
  }
  float largest = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
  for (int bit = 8; bit; bit >>= 1) largest = fmaxf(largest, __shfl_xor_sync(kAll, largest, bit));
  // quant_rope: the power of two at or above a sixth of the largest magnitude
  const uint32_t sixth = __float_as_uint(__fmul_rn(fmaxf(largest, 6.f * 0x1p-126f), 1.f / 6.f));
  const float scale = __uint_as_float(((sixth >> 23) + ((sixth & 0x7fffffu) != 0)) << 23);
  out[b * 32 + lane] = __floats2half2_rn(fp4(v.x, scale), fp4(v.y, scale));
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
  // the MMA fragments of dmv13's planes: lane's output of the tile and its token of a row tile
  const int row = ((lane >> 2) & 3) * 8 + (lane & 3) + (lane >> 4) * 4, r = (lane & 3) + (lane >> 4) * 4;
  float acc[MT][8] = {};
#pragma unroll
  for (int i = 0; i < steps; ++i) {
    const int step = warp + i * warps;
    uint4 w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      w[j] = row < outputs ? reinterpret_cast<const uint4*>(rows + row * ld + first * 128 + step * 32)[j]
                           : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const uint4* x = staged + (mt * GC + (step >> 2)) * 128 + (step & 3) * 32 + r;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint4 v = x[j * 8];
        dmvns::mma(acc[mt], v.x, v.y, w[j].x, w[j].y);
        dmvns::mma(acc[mt], v.z, v.w, w[j].z, w[j].w);
      }
    }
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

// This warp's accumulators of a projection's products for tile `tile` and chunk `chunk` of its columns, into `block`-float
// blocks a chunk.
template <int MT>
__device__ __forceinline__ void put_products(float* products, long long block, int chunk, int tile, const float (&acc)[MT][8]) {
  float4* const to = reinterpret_cast<float4*>(products + chunk * block +
                                               (static_cast<long long>(tile) * MT * 32 + (threadIdx.x & 31)) * 8);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    __stcs(to + mt * 64, make_float4(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3]));
    __stcs(to + mt * 64 + 1, make_float4(acc[mt][4], acc[mt][5], acc[mt][6], acc[mt][7]));
  }
}

// low and kv of every token: qa (tiles below kLowTiles) and kv, products and then sums.
template <int MT>
__device__ __forceinline__ void project_rows(const Args& a, const dmvns::Seg& qa, const dmvns::Seg& kv, uint4* staged) {
  constexpr long long block = static_cast<long long>(kRowTiles) * MT * 256;
  float* const products = a.work + kValueFloats;
  const int index = blockIdx.y * kWide + blockIdx.x, chunk = index / kRowWide;
  if (chunk < kRowChunks) {
    const int tile = index % kRowWide * kSpread + (threadIdx.x >> 5);
    const dmvns::Seg& sg = tile < kLowTiles ? qa : kv;
    float acc[MT][8] = {};
    const auto stream = [&](auto format) {
      ds41_dense::spread_body<decltype(format)::value, MT>(sg, tile - sg.tile0, true, chunk * kRowStage, kRowStage, kRowStage,
                                                           kHidden / 32, kRowGroups, a.rows, static_cast<int>(a.stride),
                                                           a.tokens, kHidden, staged, acc);
    };
    if (sg.fmt == ds41_dense::kQ8)
      stream(std::integral_constant<int, ds41_dense::kQ8>{});
    else
      stream(std::integral_constant<int, ds41_dense::kQ5K>{});
    put_products<MT>(products, block, chunk, tile, acc);
  } else if (a.index) {
    const int part = index - kRowWide * kRowChunks;
    ds41_dense::stage_rows<MT, false, false>(part * kRowStage, kRowStage, a.rows, static_cast<int>(a.stride), a.tokens, kHidden,
                                             staged, nullptr);
    __syncthreads();
    matrix_tile<MT, kRowStage>(a.head_weight, kHidden, kIndexHeads, part * kRowStage, staged,
                               a.work + kHeadProducts<MT> + part * MT * 256);
  }
  ds41_meeting::meet(a.meeting);
  for (int p = index * kThreads + threadIdx.x; p < block / 2; p += kBlocks * kThreads) {
    float2 part[kRowChunks];
#pragma unroll
    for (int c = 0; c < kRowChunks; ++c) part[c] = __ldcs(reinterpret_cast<const float2*>(products + c * block) + p);
    float2 sum = part[0];
#pragma unroll
    for (int c = 1; c < kRowChunks; ++c) sum = make_float2(__fadd_rn(sum.x, part[c].x), __fadd_rn(sum.y, part[c].y));
    const int tile = p / (MT * 128);
    const dmvns::Seg& sg = tile < kLowTiles ? qa : kv;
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
  project_rows<MT>(a, qa, kv, staged);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, chunk = blockIdx.y;
  const int tile = blockIdx.x * kSpread + warp, index = chunk * kWide + blockIdx.x;
  constexpr long long block = static_cast<long long>(kTiles) * MT * 256;
  float* const products = a.work + kValueFloats;
  float acc[MT][8] = {};
  ds41_dense::spread_body<FMT, MT, true, true>(planes, tile, true, chunk * kStage, kStage, kStage, kLow / 32, kGroups, a.low,
                                               kLow, a.tokens, kLow, staged, acc, a.low_weight);
  put_products<MT>(products, block, chunk, tile, acc);
  if (a.index) {
    __syncthreads();
    matrix_tile<MT, kStage>(a.index_weight + blockIdx.x * 32 * kLow, kLow, 32, chunk * kStage, staged,
                            a.work + kIndexProducts<MT> + (chunk * kIndexTiles + blockIdx.x) * MT * 256);
  }
  const int unit = index * kSpread + warp;
  if (unit < 2 * a.tokens) {
    const int token = unit >> 1;
    const float factor = unit & 1 ? rms_factor(reinterpret_cast<const __half*>(a.work) + token * kWindow, kWindow, a.eps)
                                  : __fmul_rn(rms_factor(a.low + token * kLow, kLow, a.eps), a.low_scale);
    if (lane == 0) __stcs(a.work + kFactors<MT> + (unit & 1) * kMaxTokens + token, factor);
  }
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

}  // namespace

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
