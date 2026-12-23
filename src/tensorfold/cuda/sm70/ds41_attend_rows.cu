// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1 decode rows (SM70): from the queries and the keys' packed rows to the hidden rows' partial sums, in one
// launch of CTAs that meet (ds41_meeting.cuh) between its stages:
//
//   scores  a CTA takes 64 keys of a token (warp w: coordinates [128 (w % 4), + 128) of the tile w / 4 of 32 keys).
//           Writes the scores, the keys' row addresses and, per tile, each head's largest score m_c, sum_c = sum exp(s -
//           m_c) and each 64-value half group's largest key scale (kStats floats).
//   values  a CTA takes 64 output coordinates of a token (a half group, one scale a key): warp w takes keys [W w / 8, +
//           W / 8). m = max(sink, m_c) and den = sum_c exp(m_c - m) sum_c + exp(sink - m) come from the tiles. The output
//           goes on through the inverse H64 basis, inverse RoPE and FP8 QDQ of ds41_rotor_rope.cu.
//   wo_a    FP16 [tokens, 1024]: dense_spread's products (a CTA: 8 weight tiles x 128 columns), then their sums over the
//   wo_b    columns' chunks, in order; wo_b's in FP32, each the FP16-rounded sum, for the cross-rank sum.
//
// Attention's contract (ds41_sparse_attention.cu): p = softmax over the 128 window keys and the 512 selected compressed keys
// (unused keys -inf) with the per-head sink in the denominator, scores FP32(q . key) * scale, output sum_k p[k] key[k].
// A key's value is centroid * scale. Both stages keep the scale out of the tensor-core operand: the FP16 fragments hold the
// 16 centroids times kSpread (two codes per lookup, no arithmetic), the scores multiply each half group's FP32 partial by
// the key's scale, and the values fold it into the probability, p * scale * 2^14 / 2^e / kSpread with 2^e the half group's
// largest scale rounded down to a power of two, rounded once to FP16; the FP32 output takes 2^e / 2^14 back. kSpread is the
// factor in [1, 2) at which all 16 products round to FP16 best (relative error at most 0.19 * 2^-11, root mean square 0.12 *
// 2^-11; 0.65 and 0.40 at 1), so a product carries one FP16 rounding, that of the probability, where attend_kernel's FP16(p)
// * FP16(centroid * scale) carries two; the 2^14 keeps small probabilities out of the FP16 subnormals where FP16(p) loses them.
// A token's result is a fixed function of its own rows (any batch): sums are fixed trees over warps, tiles, lanes and chunks.
#include "../small_gather_lines128.cuh"
#include "ds41_attend_rows_launch.h"
#include "ds41_dense_planes.cuh"
#include "ds41_meeting.cuh"
#include "ds41_rotor_rope.cuh"
#include "ds41_sparse_attention.cuh"
#include "rotorquant_q4.cuh"

namespace ds41_attend_rows {
namespace {
using namespace ds41_sparse_attention;
using ds41_attend_rows::kThreads;

constexpr int kWarpsAll = kThreads / 32;
constexpr float kSpread = 1.3338508605957031f;

// Entry c: the FP16 values kSpread * centroid of a code byte's two values (low nibble first).
__device__ __forceinline__ uint32_t centroid_pair(int c) {
  const half2 v = __floats2half2_rn(__fmul_rn(tf_rq4::selected_centroid<kRotorCodec>(c & 15), kSpread),
                                    __fmul_rn(tf_rq4::selected_centroid<kRotorCodec>(c >> 4), kSpread));
  return uint32_t(__half_as_ushort(__low2half(v))) | (uint32_t(__half_as_ushort(__high2half(v))) << 16);
}

__device__ __forceinline__ float exp_of(float x) { return ex2_approx(__fmul_rn(x, kLog2e)); }

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int step = 16; step; step >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, step));
  return v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int step = 16; step; step >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, step));
  return v;
}

// describe<true> with the page geometry's powers of two (the binding checks them).
__device__ __forceinline__ uint64_t split_row(const Args& a, const Token& k, int key) {
  if (!k.live) return 0;
  if (key < kWindow) {
    const int64_t at = k.position - kWindow + 1 + key;
    if (at < 0) return 0;
    const uint8_t* src = at >= k.start
                             ? static_cast<const uint8_t*>(a.values) + (k.s0 + (at - k.start)) * kRotorRow
                             : static_cast<const uint8_t*>(a.ring) + (k.slot * kRing + (at & (kRing - 1))) * kRotorRow;
    return reinterpret_cast<uint64_t>(src);
  }
  const int index = a.topk[k.t * a.topk_count + key - kWindow];
  if (index < 0 || index >= (k.position + 1) >> a.ratio_log) return 0;
  const int column = index >> a.rows_log;
  if (column >= a.table_columns) return 0;
  const int64_t page = a.table[k.r * a.table_stride + column];
  if (page < 0 || page >= a.pages) return 0;
  return reinterpret_cast<uint64_t>(a.cache + page * a.page_bytes + a.offset +
                                    int64_t(index & ((1 << a.rows_log) - 1)) * kRotorRow);
}

// An unused key reads this step's first window row: its score is -inf and its probability 0 whatever that holds.
__device__ __forceinline__ const uint8_t* readable(const Args& a, uint64_t row) {
  return row ? reinterpret_cast<const uint8_t*>(row) : static_cast<const uint8_t*>(a.values);
}

// The CTA's shared memory: a stage's operands or partial sums, and what stages keep.
struct Shared {
  unsigned char* area;           // [max of the stages], 16-byte aligned
  uint32_t* pairs;               // [256] centroid_pair
  float (*soft)[2];              // [8] the token's softmax: m, 1 / den
  float* top;                    // [1] the half group's largest key scale
  float (*turned)[kRotorHalf];   // [8] output values
};

// Tiles [2 pair, 2 pair + 2) of 32 keys of a token.
template <int W>
__device__ __forceinline__ void scores(const Args& a, const Work& s, const Shared& room, int token, int pair) {
  constexpr int kQuarters = 4;  // warps a tile
  half* qs = reinterpret_cast<half*>(room.area);
  float* part = reinterpret_cast<float*>(room.area);      // [2 tiles][4 warps][8 heads][32 keys], over the query once it is read
  uint32_t(*used)[kTile] = reinterpret_cast<uint32_t(*)[kTile]>(room.turned);
  const int lane = threadIdx.x & 31, warp = (threadIdx.x >> 5) & 3, half_of = threadIdx.x >> 7, tile = kPair * pair + half_of;
  const Token k = token_of<true>(a, a.first + token);
  for (int i = threadIdx.x; i < kHeads * kDim / 8; i += kThreads) {
    const int h = i / (kDim / 8), c = i % (kDim / 8) * 8;
    *reinterpret_cast<uint4*>(&qs[h * kQLd + c]) =
        __ldg(reinterpret_cast<const uint4*>(a.query + (k.t * kHeads + h) * kDim + c));
  }
  const int arow = (lane & 3) + ((lane >> 4) << 2);                       // A row = head
  const int bkey = ((lane & 12) << 1) + (lane & 3) + ((lane >> 4) << 2);  // B column = key in tile
  const uint64_t d = split_row(a, k, tile * kTile + bkey);
  const uint8_t* row = readable(a, d);
  uint2 codes[8];  // this warp's 128 coordinates
#pragma unroll
  for (int i = 0; i < 8; ++i) codes[i] = rotor_codes(row + kRotorGroup / 2 * warp + 8 * i);
  const uint32_t word = load_scale_word(row + kCodeBytes + sizeof(uint32_t) * warp);
  float* stats = s.stats + (int64_t(token) * (W / kTile) + tile) * kStats;
  if (warp == 0) {
    used[half_of][bkey] = d != 0;
    s.rows[int64_t(token) * W + tile * kTile + bkey] = d;
  }
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const float top = warp_max(d ? tf_rq4::half_group_scale(__uint_as_float(word), j) : 0.f);
    if (lane == 0) stats[2 * kHeads + 2 * warp + j] = top;
  }
  __syncthreads();

  float acc[2][8];  // one accumulator per half group
#pragma unroll
  for (int j = 0; j < 2; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[j][e] = 0.f;
  const half* qa = qs + arow * kQLd + kRotorGroup * warp;
#pragma unroll
  for (int i = 0; i < kRotorHalf / 4; ++i) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {  // coordinates 64 j + 4 i .. + 3
      const uint2 v = codes[4 * j + i / 4];
      const uint32_t c = (i & 2 ? v.y : v.x) >> (16 * (i & 1));
      const uint2 q = *reinterpret_cast<const uint2*>(qa + kRotorHalf * j + 4 * i);
      mma_rc(acc[j], q.x, q.y, room.pairs[c & 255u], room.pairs[(c >> 8) & 255u]);
    }
  }
  const int crow = (lane & 1) + ((lane >> 4) << 2);
  const int cbase = ((lane & 12) << 1) + (lane & 2);
  float value[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    if (e & 2) continue;  // the key of e and e + 2
    const int key = cbase + (e & 4) + (e & 1);
    const uint32_t w = __shfl_sync(0xffffffffu, word, (key & 3) | ((key >> 2 & 1) << 4) | ((key >> 3 & 3) << 2));
    const float s0 = tf_rq4::half_group_scale(__uint_as_float(w), 0), s1 = tf_rq4::half_group_scale(__uint_as_float(w), 1);
    value[e] = __fmaf_rn(acc[1][e], s1, __fmul_rn(acc[0][e], s0));
    value[e + 2] = __fmaf_rn(acc[1][e + 2], s1, __fmul_rn(acc[0][e + 2], s0));
  }
  __syncthreads();
#pragma unroll
  for (int e = 0; e < 8; ++e)
    part[(((half_of * kQuarters + warp) * kHeads) + crow + (e & 2)) * kTile + cbase + (e & 4) + (e & 1)] = value[e];
  __syncthreads();

  // Warp w of a tile: heads 2 w and 2 w + 1, lane = key.
  float score[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const float* at = part + (half_of * kQuarters * kHeads + 2 * warp + j) * kTile + lane;
    constexpr int step = kHeads * kTile;
    const float sum = __fadd_rn(__fadd_rn(at[0], at[step]), __fadd_rn(at[2 * step], at[3 * step]));
    score[j] = used[half_of][lane] ? __fmul_rn(sum, __fmul_rn(a.scale, 1.f / kSpread)) : -INFINITY;
    const float top = warp_max(score[j]);
    const float total = warp_sum(top == -INFINITY ? 0.f : exp_of(__fsub_rn(score[j], top)));
    if (lane == 0) {
      stats[2 * warp + j] = top;
      stats[kHeads + 2 * warp + j] = total;
    }
  }
  __stcs(reinterpret_cast<float2*>(s.scores + (int64_t(token) * W + tile * kTile + lane) * kHeads + 2 * warp),
         make_float2(score[0], score[1]));
  __syncthreads();
}
static_assert(kPair * 4 * kHeads * kTile * sizeof(float) <= kHeads * kQLd * sizeof(half) &&
              kPair * kTile * sizeof(uint32_t) <= kHeads * kRotorHalf * sizeof(float));

// One stage of the inverse H64 basis (tf_rq4::quaternion<LOW, true> without its * 0.5) on a head's 64 values, by the
// warp: lane i + 16 p computes results 2 p and 2 p + 1 of quad i.
template <int LOW>
__device__ __forceinline__ float2 quad_stage(const float* x, int lane) {
  const int i = lane & 15, base = i / LOW * (4 * LOW) + i % LOW;
  const float p = x[base], b = x[base + LOW], c = x[base + 2 * LOW], d = x[base + 3 * LOW], n = -p;
  return lane < 16 ? make_float2(__fadd_rn(__fadd_rn(__fadd_rn(p, b), c), d), __fsub_rn(__fadd_rn(__fadd_rn(n, b), c), d))
                   : make_float2(__fadd_rn(__fadd_rn(__fsub_rn(n, b), c), d), __fadd_rn(__fsub_rn(__fadd_rn(n, b), c), d));
}

template <int LOW>
__device__ __forceinline__ void quad_store(float* x, int lane, float2 v) {
  const int i = lane & 15, base = i / LOW * (4 * LOW) + i % LOW + (lane < 16 ? 0 : 2 * LOW);
  x[base] = v.x;
  x[base + LOW] = v.y;
}

// rotate_rope_qdq (ds41_rotor_rope.cu) of head `warp`'s output values x[64], coordinates [first, first + 64), from
// their FP32 sums instead of FP16 roundings. The last stage leaves lane i + 16 p the RoPE pair 2 i + p.
__device__ __forceinline__ void turn_back(const Turn& turn, float* x, int lane, int first, int64_t row, __half2* out) {
  float2 v = quad_stage<16>(x, lane);
  __syncwarp();
  quad_store<16>(x, lane, v);
  __syncwarp();
  v = quad_stage<4>(x, lane);
  __syncwarp();
  quad_store<4>(x, lane, v);
  __syncwarp();
  v = quad_stage<1>(x, lane);
  const int pair = 2 * (lane & 15) + (lane >> 4);
  float e = __half2float(__float2half_rn(__fmul_rn(v.x, 0.125f))), o = __half2float(__float2half_rn(__fmul_rn(v.y, 0.125f)));
  if (__any_sync(0xffffffffu, !isfinite(e) || !isfinite(o))) {
    atomicOr(turn.status, 1);
    atomicCAS(turn.status + 1, -2, turn.layer);
    asm volatile("trap;");
  }
  if (first % kDim == kDim - kRotorHalf) {
    const float c = turn.rope[row * 64 + pair], sn = turn.rope[row * 64 + 32 + pair];
    const float even = __fadd_rn(__fmul_rn(e, c), __fmul_rn(o, sn)), odd = __fsub_rn(__fmul_rn(o, c), __fmul_rn(e, sn));
    e = __half2float(__float2half_rn(even));
    o = __half2float(__float2half_rn(odd));
  }
  float largest = fmaxf(fabsf(e), fabsf(o));  // of the 32-value QDQ group: lanes with this bit 3
#pragma unroll
  for (int step = 1; step <= 16; step <<= 1)
    if (step != 8) largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, step));
  const float scale = ds41_rotor::qdq_scale(largest), inverse = ds41_rotor::qdq_inverse(scale);
  out[first / 2 + pair] = __halves2half2(ds41_rotor::qdq_value(e, scale, inverse), ds41_rotor::qdq_value(o, scale, inverse));
}

// Output coordinates [64 group, 64 group + 64) of a token's eight heads.
template <int W>
__device__ __forceinline__ void values(const Args& a, const Work& s, const Turn& turn, const Shared& room, int token, int group) {
  constexpr int J = 2;  // accumulators per lane, 32 output coordinates each
  constexpr int kPLd = W + 8, kKeysWarp = W / kWarpsAll, kSteps = kKeysWarp / 4;
  constexpr int kOperands = kHeads * kPLd * sizeof(half) + W * sizeof(uint64_t);
  static_assert(kOperands <= kThreads * 8 * J * int(sizeof(float)), "the area holds the operands, then the partial sums");
  half* ps = reinterpret_cast<half*>(room.area);                                               // [8][kPLd]
  uint64_t* rows = reinterpret_cast<uint64_t*>(room.area + kHeads * kPLd * sizeof(half));      // [W]
  float* red = reinterpret_cast<float*>(room.area);                                            // [warp][lane][8 J], after both
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int64_t at = token;
  const int first = group * kRotorHalf;

  // Warp h: head h's softmax over the tiles (lane = tile).
  {
    const bool ok = lane < W / kTile;
    const float* stats = s.stats + (at * (W / kTile) + (ok ? lane : 0)) * kStats;
    const float mc = ok ? stats[warp] : -INFINITY, sc = ok ? stats[kHeads + warp] : 0.f, sink = a.sink[warp];
    const float m = fmaxf(warp_max(mc), sink);
    const float den = __fadd_rn(warp_sum(__fmul_rn(sc, exp_of(__fsub_rn(mc, m)))), exp_of(__fsub_rn(sink, m)));
    if (lane == 0) {
      room.soft[warp][0] = m;
      room.soft[warp][1] = div_full(1.f, den);
    }
    if (warp == 0) {
      const float t = warp_max(ok ? stats[2 * kHeads + group] : 0.f);
      if (lane == 0) room.top[0] = t;
    }
  }
#pragma unroll
  for (int key = tid; key < W; key += kThreads) rows[key] = s.rows[at * W + key];
  __syncthreads();

  const uint32_t exponent = __float_as_uint(room.top[0]) & 0x7f800000u;  // 2^e; an all-zero half group: any
  const float down = exponent ? __uint_as_float(0x7f000000u - exponent + (14u << 23)) : 0.f;       // 2^(14 - e)
  const float up = exponent ? __uint_as_float(exponent - (14u << 23)) : 0.f;                       // 2^(e - 14)
#pragma unroll
  for (int key = tid; key < W; key += kThreads) {
    const uint64_t d = rows[key];
    const uint32_t word = load_scale_word<true>(readable(a, d) + kCodeBytes + sizeof(uint32_t) * (group / 2));
    const float weight =
        d ? __fmul_rn(__fmul_rn(tf_rq4::half_group_scale(__uint_as_float(word), group & 1), down), 1.f / kSpread) : 0.f;
    const float4* v = reinterpret_cast<const float4*>(s.scores + (at * W + key) * kHeads);
    const float4 v0 = __ldcs(v), v1 = __ldcs(v + 1);
    const float score[kHeads] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
      const float p = __fmul_rn(exp_of(__fsub_rn(score[h], room.soft[h][0])), room.soft[h][1]);
      ps[h * kPLd + key] = __float2half_rn(__fmul_rn(p, weight));
    }
  }
  __syncthreads();

  const int arow = (lane & 3) + ((lane >> 4) << 2), kr = lane & 3, qp = (lane >> 2) & 3, hh = lane >> 4;
  uint32_t codes[kSteps];  // this lane's 4 J coordinates of the warp's keys kr, kr + 4, ...
#pragma unroll
  for (int i = 0; i < kSteps; ++i) {
    const uint8_t* row = readable(a, rows[kKeysWarp * warp + 4 * i + kr]) + first / 2 + 2 * J * (2 * qp + hh);
    codes[i] = load_scale_word<true>(row);
  }
  float o[J][8];
#pragma unroll
  for (int j = 0; j < J; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e) o[j][e] = 0.f;
  const half* pa = ps + arow * kPLd + kKeysWarp * warp;
#pragma unroll
  for (int i = 0; i < kSteps; ++i) {
    const uint2 p = *reinterpret_cast<const uint2*>(pa + 4 * i);
#pragma unroll
    for (int j = 0; j < J; ++j)
      mma_rr(o[j], p.x, p.y, room.pairs[(codes[i] >> (16 * j)) & 255u], room.pairs[(codes[i] >> (16 * j + 8)) & 255u]);
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < J; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e) red[(tid * J + j) * 8 + e] = o[j][e];
  __syncthreads();
  if (warp < 4 * J) {  // C elements e and e + 1 of accumulator j: two neighbouring coordinates of one head
    const int j = warp >> 2, e = 2 * (warp & 3);
    float v[2];
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      const float* from = red + (lane * J + j) * 8 + e + b;
      constexpr int step = 32 * 8 * J;
      v[b] = __fadd_rn(__fadd_rn(__fadd_rn(from[0], from[step]), __fadd_rn(from[2 * step], from[3 * step])),
                       __fadd_rn(__fadd_rn(from[4 * step], from[5 * step]), __fadd_rn(from[6 * step], from[7 * step])));
    }
    const int head = (lane & 1) + (hh << 2) + (e & 2);
    const int dim = first + 4 * J * (2 * qp + ((e & 4) >> 2)) + 4 * j + (lane & 2);
    v[0] = __fmul_rn(v[0], up);
    v[1] = __fmul_rn(v[1], up);
    room.turned[head][dim - first] = v[0];
    room.turned[head][dim - first + 1] = v[1];
  }
  static_assert(kWarpsAll == kHeads, "warp h turns head h");
  __syncthreads();
  turn_back(turn, room.turned[warp], lane, first, a.first + at,
            reinterpret_cast<__half2*>(s.values + (at * kHeads + warp) * kDim));
  __syncthreads();
}

// One CTA's products of a projection with TILES x CHUNKS (128 columns each): dense_spread's of one K-group.
template <int FMT, int MT, int TILES, int CHUNKS>
__device__ __forceinline__ void products(const dmvns::Seg& planes, const __half* x, int tokens, uint4* staged, float* partial) {
  constexpr int wide = TILES / ds41_dense::kSpread, unit_count = wide * CHUNKS;
  const int unit = blockIdx.x, lane = threadIdx.x & 31, tile = unit % wide * ds41_dense::kSpread + (threadIdx.x >> 5), chunk = unit / wide;
  if (unit >= unit_count) return;
  float acc[MT][8] = {};
  ds41_dense::spread_body<FMT, MT, false, true>(planes, tile, true, chunk, 1, 1, CHUNKS * 4, CHUNKS, x, CHUNKS * 128, tokens,
                                                CHUNKS * 128, staged, acc);
  float4* const to = reinterpret_cast<float4*>(partial + ((static_cast<long long>(chunk) * TILES + tile) * MT * 32 + lane) * 8);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    __stcs(to + mt * 64, make_float4(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3]));
    __stcs(to + mt * 64 + 1, make_float4(acc[mt][4], acc[mt][5], acc[mt][6], acc[mt][7]));
  }
}

// This CTA's share of the products' sums over the chunks, in order, into planes.out.
template <int MT, int TILES, int CHUNKS>
__device__ __forceinline__ void sums(const dmvns::Seg& planes, const float* partial, int tokens, bool fp32_out) {
  constexpr long long block = static_cast<long long>(TILES) * MT * 256;
  for (int p = blockIdx.x * kThreads + threadIdx.x; p < block / 2; p += kBlocks * kThreads) {
    float2 part[CHUNKS];
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) part[c] = __ldcs(reinterpret_cast<const float2*>(partial + c * block) + p);
    float2 sum = part[0];
#pragma unroll
    for (int c = 1; c < CHUNKS; ++c) sum = make_float2(__fadd_rn(sum.x, part[c].x), __fadd_rn(sum.y, part[c].y));
    ds41_dense::write_pair(planes, p / 128 % MT, p / (MT * 128), p % 128 * 2, sum, tokens, fp32_out);
  }
}

// sums of a projection of 32 TILES columns, FP16, as the partials of the cross-rank sum q: sent to the ranks that add them up
// (small_gather_lines128.cuh, send_ahead) instead of stored.
template <int MT, int TILES, int CHUNKS>
__device__ __forceinline__ void send_sums(const float* partial, int tokens, const tensorfold::small_gather::Hier128Params& q,
                                          uint64_t generation) {
  using namespace tensorfold::small_gather;
  constexpr long long block = static_cast<long long>(TILES) * MT * 256;
  const int lines = static_cast<int>(ahead_lines(tokens)), threads = 8 * lines, t = threadIdx.x % 8;
  const auto quad = [&](int tile, int n) {  // columns 4 (n % 8) .. + 3 of row n / 8 of the tile
    const int row = n / 8, col = n % 8 * 4;
    if (row >= tokens) return 0ull;
    float2 sum[2];
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
      const float* const from = partial + (static_cast<long long>(tile) * MT + row / 8) * 256 + ds41_dense::element(row, col + 2 * pair);
      float2 part[CHUNKS];
#pragma unroll
      for (int c = 0; c < CHUNKS; ++c) part[c] = __ldcs(reinterpret_cast<const float2*>(from + c * block));
      sum[pair] = part[0];
#pragma unroll
      for (int c = 1; c < CHUNKS; ++c)
        sum[pair] = make_float2(__fadd_rn(sum[pair].x, part[c].x), __fadd_rn(sum[pair].y, part[c].y));
    }
    const __half2 a = __floats2half2_rn(sum[0].x, sum[0].y), b = __floats2half2_rn(sum[1].x, sum[1].y);
    return static_cast<unsigned long long>(*reinterpret_cast<const uint32_t*>(&b)) << 32 | *reinterpret_cast<const uint32_t*>(&a);
  };
  for (int first = blockIdx.x * kThreads; first < TILES * threads; first += kBlocks * kThreads) {
    const int at = first + threadIdx.x, tile = at / threads, l = at % threads / 8;
    const bool on = at < TILES * threads;       // the same for a line's 8 threads
    const unsigned long long a = on ? quad(tile, l * kLineQuads + 2 * t) : 0ull;
    const unsigned long long b = on && t < 7 ? quad(tile, l * kLineQuads + 2 * t + 1) : 0ull;
    __syncwarp();
    if (on) send_ahead(q, generation, tile, lines, l, t, a, b);
  }
}

// FA, FB: the planes' formats of wo_a and wo_b. sum: Hier128Params of the cross-rank sum that takes wo_b's products (state
// null: they go to wo_b.out).
template <int W, int FA, int FB, int MT>
__global__ void __launch_bounds__(kThreads, 2)
    attend_rows(Args a, Work s, Turn turn, dmvns::Seg wo_a, dmvns::Seg wo_b, uint64_t* meeting, int tokens,
                const tensorfold::small_gather::Hier128Params sum) {
  constexpr int kArea = kThreads * 16 * sizeof(float) > MT * 128 * 16 ? kThreads * 16 * sizeof(float) : MT * 128 * 16;
  __shared__ __align__(16) unsigned char area[kArea];
  __shared__ uint32_t pairs[256];
  __shared__ float soft[kHeads][2], top[1], turned[kHeads][kRotorHalf];
  static_assert(sizeof(area) + sizeof(pairs) + sizeof(soft) + sizeof(top) + sizeof(turned) <= shared_bytes(MT));
  const Shared room{area, pairs, soft, top, turned};
  uint4* const staged = reinterpret_cast<uint4*>(area);
  const int block = blockIdx.x;
  pairs[threadIdx.x] = centroid_pair(threadIdx.x);
  constexpr int kScoreUnits = W / (kPair * kTile);
  for (int u = block; u < tokens * kScoreUnits; u += kBlocks) scores<W>(a, s, room, u / kScoreUnits, u % kScoreUnits);
  ds41_meeting::meet(meeting);
  for (int u = block; u < tokens * kHalfGroups; u += kBlocks) values<W>(a, s, turn, room, u / kHalfGroups, u % kHalfGroups);
  ds41_meeting::meet(meeting);
  products<FA, MT, kLatentTiles, kLatentChunks>(wo_a, s.values, tokens, staged, s.partial);
  ds41_meeting::meet(meeting);
  sums<MT, kLatentTiles, kLatentChunks>(wo_a, s.partial, tokens, false);
  ds41_meeting::meet(meeting);
  products<FB, MT, kHiddenTiles, kHiddenChunks>(wo_b, s.latent, tokens, staged, s.partial);
  ds41_meeting::meet(meeting);
  if (sum.state) send_sums<MT, kHiddenTiles, kHiddenChunks>(s.partial, tokens, sum, tensorfold::small_gather::next_generation(sum.state));
  else sums<MT, kHiddenTiles, kHiddenChunks>(wo_b, s.partial, tokens, true);
}

dmvns::Seg planes_of(const ds41_dense::Segment& from, void* out, int64_t out_ld, int n) {
  dmvns::Seg to{};
  to.codes = static_cast<const uint4*>(from.codes);
  to.high = static_cast<const uint4*>(from.high);
  to.scale = static_cast<const uint4*>(from.scale);
  to.out = static_cast<__half*>(out);
  to.out_ld = out_ld;
  to.n = n;
  to.fmt = from.fmt;
  return to;
}

template <int FA, int FB, int MT>
cudaError_t start(const Args& a, const Work& s, const Turn& turn, const dmvns::Seg& wo_a, const dmvns::Seg& wo_b,
                  uint64_t* meeting, int tokens, const tensorfold::small_gather::Hier128Params& sum, cudaStream_t stream) {
  if (a.topk) attend_rows<kKeys, FA, FB, MT><<<kBlocks, kThreads, 0, stream>>>(a, s, turn, wo_a, wo_b, meeting, tokens, sum);
  else attend_rows<kWindow, FA, FB, MT><<<kBlocks, kThreads, 0, stream>>>(a, s, turn, wo_a, wo_b, meeting, tokens, sum);
  return cudaGetLastError();
}

}  // namespace

cudaError_t launch(const Args& a, const Turn& turn, void* work, const ds41_dense::Segment& wo_a,
                   const ds41_dense::Segment& wo_b, float* out, const tensorfold::small_gather::Hier128Params& sum,
                   uint64_t* meeting, int tokens, int mt, cudaStream_t stream, ds41_dense::Rows& outcome) {
  const int64_t keys = a.topk ? kKeys : kWindow;
  Work s;
  s.scores = static_cast<float*>(work);
  s.rows = reinterpret_cast<uint64_t*>(s.scores + tokens * keys * kHeads);
  s.stats = reinterpret_cast<float*>(s.rows + tokens * keys);
  s.values = reinterpret_cast<__half*>(s.stats + tokens * (keys / kTile) * kStats);
  s.latent = s.values + int64_t(tokens) * kValues;
  s.partial = reinterpret_cast<float*>(s.latent + int64_t(tokens) * kLatent);
  const dmvns::Seg first = planes_of(wo_a, s.latent, kLatent, kLatent), second = planes_of(wo_b, out, kHidden, kHidden);
  outcome = ds41_dense::Rows::kLaunched;
#define ONE(X, Y, T)                                   \
  if (wo_a.fmt == X && wo_b.fmt == Y && mt == T)        \
    return start<X, Y, T>(a, s, turn, first, second, meeting, tokens, sum, stream);
#define FORMATS(T)                               \
  ONE(ds41_dense::kQ5K, ds41_dense::kQ5K, T);    \
  ONE(ds41_dense::kQ8, ds41_dense::kQ8, T);      \
  ONE(ds41_dense::kQ5K, ds41_dense::kQ8, T);     \
  ONE(ds41_dense::kQ8, ds41_dense::kQ5K, T);
  FORMATS(1);
  FORMATS(2);
  FORMATS(3);
  FORMATS(4);
  FORMATS(6);
  FORMATS(8);
#undef FORMATS
#undef ONE
  outcome = ds41_dense::Rows::kUnsupported;
  return cudaSuccess;
}

}  // namespace ds41_attend_rows
