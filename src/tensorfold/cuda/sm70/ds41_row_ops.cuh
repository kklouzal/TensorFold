// SPDX-License-Identifier: Apache-2.0
// What the launches that make the operands of an attention's decode rows (ds41_query.cu, ds41_compress.cu) have in common:
// FP16 matrices on dense_spread's staged activations and products (ds41_dense_planes.cuh), RoPE, the H64 basis with
// RotorQuant's codes, and the index keys' FP4. One warp works on 64 values of a row, its lane on values 2 lane and 2 lane + 1.
#pragma once
#include "ds41_dense_planes.cuh"
#include "rotorquant_q4.cuh"

namespace ds41_rows {

constexpr uint32_t kAll = 0xffffffffu;

template <bool MAXIMUM>
__device__ __forceinline__ float warp_reduce(float v) {
#pragma unroll
  for (int bit = 16; bit; bit >>= 1) {
    const float other = __shfl_xor_sync(kAll, v, bit);
    v = MAXIMUM ? fmaxf(v, other) : __fadd_rn(v, other);
  }
  return v;
}

// ---- products: a warp's accumulators hold 8 tokens (a row tile) x 32 outputs (a tile) in dmv13's layout.

// Lane's output of the tile, whose matrix row it loads, and its token of the row tile.
__device__ __forceinline__ int tile_output(int lane) { return ((lane >> 2) & 3) * 8 + (lane & 3) + (lane >> 4) * 4; }
__device__ __forceinline__ int tile_token(int lane) { return (lane & 3) + (lane >> 4) * 4; }

// acc += eight columns of the lane's token x those of its output's matrix row (FP16 pairs).
__device__ __forceinline__ void add_columns(float (&acc)[8], const uint4& x, const uint4& w) {
  dmvns::mma(acc, x.x, x.y, w.x, w.y);
  dmvns::mma(acc, x.z, x.w, w.z, w.w);
}

// A step of 32 columns for every row tile; x: the lane's token in the step's part of stage_rows' activations of GC K-groups.
template <int MT, int GC>
__device__ __forceinline__ void add_step(float (&acc)[MT][8], const uint4* x, const uint4 (&w)[4]) {
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int j = 0; j < 4; ++j) add_columns(acc[mt], x[mt * GC * 128 + j * 8], w[j]);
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

__device__ __forceinline__ float2 plus(float2 a, float2 b) { return make_float2(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y)); }

// The sum of N parts: by halves while their number is even, then in order. (Overwrites them.)
template <int N>
__device__ __forceinline__ float2 total(float2* part) {
  if constexpr (N % 2 == 0) {
#pragma unroll
    for (int k = 0; k < N / 2; ++k) part[k] = plus(part[k], part[k + N / 2]);
    return total<N / 2>(part);
  } else {
    float2 v = part[0];
#pragma unroll
    for (int k = 1; k < N; ++k) v = plus(v, part[k]);
    return v;
  }
}

// Outputs 64 b + 2 lane and the next of a token, from a projection's products [CHUNKS][TILES][MT][256].
template <int MT, int CHUNKS, int TILES>
__device__ __forceinline__ float2 sum_products(const float* products, int token, int b) {
  const int lane = threadIdx.x & 31, tile = 2 * b + (lane >> 4), c = 2 * (lane & 15), at = token & 7;
  // write_pair's map: the accumulator (thread, element) that holds column c of the tile for row `at` of a row tile
  const int thread = (at & 1) | ((c >> 1) & 1) << 1 | (c >> 3) << 2 | (at & 4) << 2, e = (at & 2) | (c & 4);
  constexpr long long chunk = static_cast<long long>(TILES) * MT * 256;
  const float2* from =
      reinterpret_cast<const float2*>(products + ((static_cast<long long>(tile) * MT + (token >> 3)) * 32 + thread) * 8 + e);
  float2 part[CHUNKS];
#pragma unroll
  for (int k = 0; k < CHUNKS; ++k) part[k] = __ldcs(from + k * (chunk / 2));
  return total<CHUNKS>(part);
}

// ---- projections of a CTA's 8 warps, whose products meet in `products` [CHUNKS][TILES][MT][256]

// A copy field by field: a reference to either would put both on the stack.
__device__ __forceinline__ dmvns::Seg select(bool first, const dmvns::Seg& a, const dmvns::Seg& b) {
  dmvns::Seg to;
  to.codes = first ? a.codes : b.codes;
  to.high = first ? a.high : b.high;
  to.scale = first ? a.scale : b.scale;
  to.out = first ? a.out : b.out;
  to.out_ld = first ? a.out_ld : b.out_ld;
  to.n = first ? a.n : b.n;
  to.fmt = first ? a.fmt : b.fmt;
  to.tile0 = first ? a.tile0 : b.tile0;
  return to;
}

// This CTA's products, its share of TILES tiles x CHUNKS chunks of the K columns, of E8 planes: tiles below second.tile0 are
// `first`'s (one projection: the same twice). staged: MT x K / 128 / CHUNKS x 128 activations.
template <int MT, int TILES, int K, int CHUNKS, bool WEIGHTED, bool WRITTEN>
__device__ __forceinline__ void project(const dmvns::Seg& first, const dmvns::Seg& second, const __half* x, int ldx, int tokens,
                                        uint4* staged, float* products, const float* weight = nullptr) {
  constexpr int wide = TILES / ds41_dense::kSpread, groups = K / 128, stage = groups / CHUNKS;
  static_assert(wide * ds41_dense::kSpread == TILES && stage * CHUNKS == groups, "the CTAs' shares are whole");
  const int chunk = blockIdx.x / wide, tile = blockIdx.x % wide * ds41_dense::kSpread + (threadIdx.x >> 5);
  if (chunk >= CHUNKS) return;
  const dmvns::Seg from = select(tile < second.tile0, first, second);
  float acc[MT][8] = {};
  ds41_dense::spread_body<ds41_dense::kE8, MT, WEIGHTED, WRITTEN>(from, tile - from.tile0, true, chunk * stage, stage, stage, K / 32,
                                                                  groups, x, ldx, tokens, K, staged, acc, weight);
  put_products<MT>(products, static_cast<long long>(TILES) * MT * 256, chunk, tile, acc);
}

// This CTA's share of their sums over the chunks, FP16 values, into the planes' outputs.
template <int MT, int TILES, int CHUNKS>
__device__ __forceinline__ void collect(const dmvns::Seg& first, const dmvns::Seg& second, const float* products, int tokens,
                                        bool fp32_out) {
  constexpr long long block = static_cast<long long>(TILES) * MT * 256;
  for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < block / 2; p += gridDim.x * blockDim.x) {
    float2 part[CHUNKS];
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) part[c] = __ldcs(reinterpret_cast<const float2*>(products + c * block) + p);
    const int tile = p / (MT * 128);
    const dmvns::Seg to = select(tile < second.tile0, first, second);
    ds41_dense::write_pair(to, p / 128 % MT, tile - to.tile0, p % 128 * 2, total<CHUNKS>(part), tokens, fp32_out);
  }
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

// ---- a row's 64 values v = (value 2 lane, value 2 lane + 1)

__device__ __forceinline__ float2 times(float2 v, float a) { return make_float2(__fmul_rn(v.x, a), __fmul_rn(v.y, a)); }

// The cosine and sine of RoPE pair i of 32 at a position; table [length + 1][64]: cosines, sines and, last, angular rates.
__device__ __forceinline__ float2 rope_pair(const float* table, int64_t length, int64_t position, int i) {
  if (position >= 0 && position < length) return make_float2(table[position * 64 + i], table[position * 64 + 32 + i]);
  const float angle = __fmul_rn(float(position), table[length * 64 + i]);
  return make_float2(cosf(angle), sinf(angle));
}
// Pair i of a rotary block turned by its (cosine, sine).
__device__ __forceinline__ float2 rope(float2 pair, float2 v) {
  const float c = pair.x, s = pair.y;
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

// The basis on v, with the warp's scratch x[64]; lane gets values first_of<16>(lane) and 16 further.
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

// tf_rq4::encode_component<11> of v by one warp with scratch x[64]: the lane's byte of a packed row's codes and the half
// group's scale. Returns rotorquant_q4.cu's error bits (the outputs are then undefined): 2 a value is not finite, 8 FP16
// does not hold the scale.
__device__ __forceinline__ int encode(float* x, int lane, float2 v, uint8_t& code, __half& half) {
  constexpr int count = 64;
  if (__any_sync(kAll, !isfinite(v.x) || !isfinite(v.y))) return 2;
  const float maximum = warp_reduce<true>(fmaxf(fabsf(v.x), fabsf(v.y))), over = maximum > 0.f ? maximum : 1.f;
  v = make_float2(__fdiv_rn(v.x, over), __fdiv_rn(v.y, over));
  const float energy = warp_reduce<false>(__fadd_rn(__fmul_rn(v.x, v.x), __fmul_rn(v.y, v.y)));
  const float norm = __fsqrt_rn(__fmul_rn(energy, 1.f / count)), unit = norm > 0.f ? norm : 1.f;
  v = basis(x, lane, make_float2(__fdiv_rn(v.x, unit), __fdiv_rn(v.y, unit)));
  const int lo = tf_rq4::index(v.x), hi = tf_rq4::index(v.y);
  const float p = tf_rq4::centroid(lo), q = tf_rq4::centroid(hi);
  const float coded = warp_reduce<false>(__fadd_rn(__fmul_rn(p, p), __fmul_rn(q, q)));
  half = __float2half_rn(__fmul_rn(__fmul_rn(maximum, norm), __fsqrt_rn(__fdiv_rn(float(count), coded))));
  const float scale = __half2float(half), largest = __fmul_rn(tf_rq4::centroid(15), scale);
  int* const codes = reinterpret_cast<int*>(x);
  codes[first_of<16>(lane)] = lo;
  codes[first_of<16>(lane) + 16] = hi;
  __syncwarp();
  code = static_cast<uint8_t>(codes[2 * lane] | codes[2 * lane + 1] << 4);
  return !isfinite(scale) || (maximum > 0.f && scale == 0.f) || !isfinite(__half2float(__float2half_rn(largest))) ? 8 : 0;
}

// ---- FP4 (E2M1) of the index queries and keys, as quant_rope and kv_pack: groups of 32 values, half a warp, at one scale

// The biased exponent of the group's scale, the power of two at or above a sixth of its largest magnitude.
__device__ __forceinline__ uint32_t fp4_exponent(float2 v) {
  float largest = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
  for (int bit = 8; bit; bit >>= 1) largest = fmaxf(largest, __shfl_xor_sync(kAll, largest, bit));
  const uint32_t sixth = __float_as_uint(__fmul_rn(fmaxf(largest, 6.f * 0x1p-126f), 1.f / 6.f));
  return (sixth >> 23) + ((sixth & 0x7fffffu) != 0);
}

// The index of the level nearest to |v| / scale among 0, 0.5, 1, 1.5, 2, 3, 4 and 6, ties to the even one.
__device__ __forceinline__ int fp4_level(float v, float scale) {
  const float a = __fdiv_rn(fabsf(v), scale);
  return a >= 1.75f ? (a > 5.f ? 7 : a >= 3.5f ? 6 : a > 2.5f ? 5 : 4) : (a > 1.25f ? 3 : a >= 0.75f ? 2 : a > 0.25f ? 1 : 0);
}
__device__ __forceinline__ float fp4_value(float v, float scale) {
  const int level = fp4_level(v, scale);
  return copysignf(__fmul_rn(level <= 4 ? 0.5f * level : level == 7 ? 6.f : float(level - 2), scale), v);
}
__device__ __forceinline__ int fp4_code(float v, float scale) { return (__float_as_uint(v) >> 31) << 3 | fp4_level(v, scale); }

}  // namespace ds41_rows
