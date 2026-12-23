// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1 DSpark draft attention (SM70): from a stage's attention inputs to the hidden rows' partial sums, for the 5 rows
// of up to 16 requests, in one launch of 80 CTAs, one per SM, that meet (ds41_meeting.cuh) between its steps:
//
//   low, kv = FP16(x QA^T), FP16(x KV^T)
//   query   = FP16(RoPE((QB (w * low))_h * r)),  r = 1 / rms(low);   own = QDQ(RoPE(v * kv / rms(kv)))
//   score   = query . key * scale over the request's 128 window rows and its own 5 (not causal), softmax with the head's sink
//   value   = QDQ(RoPE^-1(sum p key));   out = FP16(OB FP16(OA value)), in FP32 for the cross-rank sum
//
// The projections stream their weights as dense_spread does (ds41_dense_planes.cuh; 8 tiles of 32 outputs x 256 or 512 columns
// a CTA) and leave products that the CTAs sum over the columns. The keys of a request and head go in pieces of 32, the last one
// its own rows, to `shares` CTAs: each writes its pieces' scores, takes the softmax of all of them, and adds up its pieces'
// share of the values, first the piece that it still holds.
//
// context_kernel: the same kv chain for the context rows (verified tokens), from the ranks' gathered columns to the three
// stages' window rings.
//
// FP16 cuts of the kv row, the rotated values, the probabilities and the output as in the oracle (dspark_reference.py). A
// request's rows do not depend on the other requests. Built with --fmad=false (ds41_rotor_rope.cuh's helpers).
#include "ds41_draft_rows_launch.h"
#include "ds41_meeting.cuh"
#include "ds41_rotor_rope.cuh"
#include "ds41_row_ops.cuh"

namespace ds41_draft_rows {
namespace {
using namespace ds41_rows;
using dmvns::Seg;

constexpr int kSpread = ds41_dense::kSpread, kHalf = 64;
constexpr int kLowTiles = kLow / 32, kRowTiles = (kLow + kDim) / 32, kRowChunks = 10;

// Where the parts of `work` begin.
struct Work {
  float* products;      // a projection's; later the shares' values [requests][heads][shares][5][512]
  __half* kv;           // [tokens][512]
  __half* own;          // [tokens][512]
  float* turns;         // [tokens][64]: cosines, sines
  float* factors;       // [tokens]
  __half* low;          // [tokens][1280]; later the latent rows [tokens][1024]
  __half* values;       // [tokens][8][512]: the queries, then the values
  float* scores;        // [tokens][heads][160]
};
template <int MT>
__host__ __device__ __forceinline__ Work parts(float* work) {
  Work w;
  w.products = work;
  w.kv = reinterpret_cast<__half*>(work + product_floats(MT));
  w.own = w.kv + kMaxTokens * kDim;
  w.low = w.own + kMaxTokens * kDim;
  w.values = w.low + kMaxTokens * kLow;
  w.scores = reinterpret_cast<float*>(w.values + kMaxTokens * kOut);
  w.turns = w.scores + kMaxTokens * kHeads * kPieces * kKeys;
  w.factors = w.turns + kMaxTokens * 64;
  return w;
}

__device__ __forceinline__ float2 turned(const float* turns, float2 v, int i, bool back) {
  const float c = turns[i], s = back ? -turns[32 + i] : turns[32 + i];
  return make_float2(v.x * c - v.y * s, v.x * s + v.y * c);
}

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

// A token's own key from its kv row, and its rotation, by one warp.
__device__ __forceinline__ void own_key(const Args& a, const Work& w, int token) {
  const int lane = threadIdx.x & 31;
  const int64_t position = a.anchors[token / kBlock] + token % kBlock;
  float* const turns = w.turns + token * 64;
  float c, s;
  sincosf(static_cast<float>(position) * a.frequencies[lane], &s, &c);
  turns[lane] = c;
  turns[32 + lane] = s;
  float2 v[kDim / kHalf];
#pragma unroll
  for (int k = 0; k < kDim / kHalf; ++k) v[k] = __half22float2(reinterpret_cast<const __half2*>(w.kv + token * kDim)[k * 32 + lane]);
  window_row(v, c, s, a.kv_weight, a.eps, w.own + token * kDim);
}

struct Share {      // of a request's keys at a head: pieces [first, end)
  int request, head, index, first, end;
};
__device__ __forceinline__ Share share_of(int unit, int count) {
  const int pair = unit / count, index = unit % count;
  return {pair / kHeads, pair % kHeads, index, index * kPieces / count, (index + 1) * kPieces / count};
}

// The 32 keys of a piece into keys [32][64]; own rows past the fifth are zero.
__device__ __forceinline__ void stage_keys(const Args& a, const Work& w, int request, int piece, uint4* keys) {
  constexpr int batch = kKeys * kDim / 8 / kThreads;
  const int64_t first = a.anchors[request] - kWindow + piece * kKeys;
  const uint4* const window = reinterpret_cast<const uint4*>(a.ring + a.slots[request] * a.slot_stride);
  const uint4* const own = reinterpret_cast<const uint4*>(w.own + request * kBlock * kDim);
  uint4 v[batch];
#pragma unroll
  for (int i = 0; i < batch; ++i) {
    const int at = i * kThreads + threadIdx.x, k = at / (kDim / 8), column = at % (kDim / 8);
    if (piece < kPieces - 1) v[i] = __ldg(window + ((first + k) & (a.ring_rows - 1)) * (kDim / 8) + column);
    else v[i] = k < kBlock ? own[at] : make_uint4(0u, 0u, 0u, 0u);
  }
#pragma unroll
  for (int i = 0; i < batch; ++i) keys[i * kThreads + threadIdx.x] = v[i];
}

// add_columns' sum e of a lane belongs to token (row) and output (column) of the tile.
__device__ __forceinline__ int sum_token(int lane, int e) { return (e & 2) | ((lane & 16) ? 4 : 0) | (lane & 1); }
__device__ __forceinline__ int sum_output(int lane, int e) { return ((lane >> 2) & 3) * 8 + ((e & 1) | (lane & 2) | (e & 4)); }

// The scores of a piece: query [64 x 8 dims][8 rows], rows past the fifth zero; sums: [8 warps][256].
__device__ __forceinline__ void score(const Args& a, const Work& w, const Share& s, int piece, const uint4* keys, const uint4* query,
                                      float* sums) {
  constexpr int steps = kDim / 8 / kSpread;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  float acc[8] = {};
#pragma unroll
  for (int i = 0; i < steps; ++i) {
    const int at = warp * steps + i;
    add_columns(acc, query[at * 8 + tile_token(lane)], keys[tile_output(lane) * (kDim / 8) + at]);
  }
#pragma unroll
  for (int e = 0; e < 8; ++e) sums[warp * 256 + sum_token(lane, e) * 32 + sum_output(lane, e)] = acc[e];
  __syncthreads();
  if (warp < kBlock) {
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < kSpread; ++k) sum += sums[k * 256 + warp * 32 + lane];
    const bool there = piece == kPieces - 1 ? lane < kBlock
                                            : a.anchors[s.request] - kWindow + piece * kKeys + lane >= a.window_start[a.slots[s.request]];
    w.scores[(((s.request * kBlock + warp) * kHeads + s.head) * kPieces + piece) * kKeys + lane] = there ? sum * a.scale : -INFINITY;
  }
  __syncthreads();
}

// The probabilities of all keys of a request at a head: [5 x 4 pieces of 8 keys][8 rows], rows past the fifth zero.
__device__ __forceinline__ void softmax(const Args& a, const Work& w, const Share& s, uint4* probability) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  float v[kPieces] = {}, total = 1.f;
  if (warp < kBlock) {
    const float sink = a.sink[s.head];
    const float* const from = w.scores + ((s.request * kBlock + warp) * kHeads + s.head) * kPieces * kKeys + lane;
    float top = sink;
#pragma unroll
    for (int p = 0; p < kPieces; ++p) {
      v[p] = from[p * kKeys];
      top = fmaxf(top, v[p]);
    }
    top = warp_reduce<true>(top);
    total = 0.f;
#pragma unroll
    for (int p = 0; p < kPieces; ++p) {
      v[p] = expf(v[p] - top);
      total += v[p];
    }
    total = warp_reduce<false>(total) + expf(sink - top);
  }
#pragma unroll
  for (int p = 0; p < kPieces; ++p)
    reinterpret_cast<__half*>(probability + (p * (kKeys / 8) + lane / 8) * 8 + warp)[lane % 8] = __float2half_rn(v[p] / total);
}

// sums += the piece's keys times their probabilities; a warp holds dims [32 warp, + 32) and those 256 further.
__device__ __forceinline__ void weigh(const uint4* keys, const uint4* probability, int piece, float (&sums)[2][8]) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const __half* const from = reinterpret_cast<const __half*>(keys);
#pragma unroll
  for (int i = 0; i < kKeys / 8; ++i) {
    const uint4 p = probability[(piece * (kKeys / 8) + i) * 8 + tile_token(lane)];
#pragma unroll
    for (int d = 0; d < 2; ++d) {
      const __half* const at = from + i * 8 * kDim + (warp + d * kSpread) * 32 + tile_output(lane);
      const auto pair = [&](int k) { return dmvns::u32(__halves2half2(at[k * kDim], at[(k + 1) * kDim])); };
      add_columns(sums[d], p, make_uint4(pair(0), pair(2), pair(4), pair(6)));
    }
  }
}

// 128 values of a token's output at a head: the shares' sums, turned back.
__device__ __forceinline__ void finish(const Args& a, const Work& w, int count, int token, int head, int quarter) {
  const int lane = threadIdx.x & 31;
  __half2 v[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int at = (2 * quarter + i) * 32 + lane;
    float2 sum = make_float2(0.f, 0.f);
    for (int s = 0; s < count; ++s)
      sum = plus(sum, __ldcs(reinterpret_cast<const float2*>(
                          w.products + (((token / kBlock * kHeads + head) * count + s) * kBlock + token % kBlock) * kDim) + at));
    if (quarter == kDim / 128 - 1 && i) sum = turned(w.turns + token * 64, sum, lane, true);
    v[i] = __floats2half2_rn(sum.x, sum.y);
  }
  quantize(v);
#pragma unroll
  for (int i = 0; i < 2; ++i)
    reinterpret_cast<__half2*>(w.values + (token * kHeads + head) * kDim)[(2 * quarter + i) * 32 + lane] = v[i];
}

template <int MT>
__device__ __forceinline__ void attend(const Args& a, const Work& w, uint4* staged) {
  const int block = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, tokens = a.requests * kBlock;
  uint4 *const keys = staged, *const query = staged + kKeys * kDim / 8, *const probability = query;
  float* const sums = reinterpret_cast<float*>(query + kDim);
  static_assert((kKeys * kDim / 8 + kDim) * 16 + kSpread * 256 * 4 <= shared_bytes(1));
  const int count = shares(a.requests), units = a.requests * kHeads * count;
  int held = -1, last = -1;
  for (int u = block; u < units; u += kBlocks) {
    const Share s = share_of(u, count);
#pragma unroll
    for (int v = threadIdx.x; v < kDim; v += kThreads)
      query[v] = v % 8 < kBlock ? reinterpret_cast<const uint4*>(
                                      w.values + ((s.request * kBlock + v % 8) * kHeads + s.head) * kDim)[v / 8]
                                : make_uint4(0u, 0u, 0u, 0u);
    for (int p = s.first; p < s.end; ++p) {
      stage_keys(a, w, s.request, p, keys);
      __syncthreads();
      score(a, w, s, p, keys, query, sums);
      held = p;
    }
    last = u;
  }
  ds41_meeting::meet(a.meeting);
  for (int u = last; u >= 0; u -= kBlocks) {
    const Share s = share_of(u, count);
    softmax(a, w, s, probability);
    float acc[2][8] = {};
    for (int p = s.end - 1; p >= s.first; --p) {
      if (p != held) stage_keys(a, w, s.request, p, keys);
      held = -1;
      __syncthreads();
      weigh(keys, probability, p, acc);
      __syncthreads();
    }
    float* const to = w.products + static_cast<int64_t>(u) * kBlock * kDim;
#pragma unroll
    for (int d = 0; d < 2; ++d)
#pragma unroll
      for (int e = 0; e < 8; e += 2)
        if (sum_token(lane, e) < kBlock)
          __stcs(reinterpret_cast<float2*>(to + sum_token(lane, e) * kDim + (warp + d * kSpread) * 32 + sum_output(lane, e)),
                 make_float2(acc[d][e], acc[d][e + 1]));
  }
  ds41_meeting::meet(a.meeting);
  for (int u = block * kSpread + warp; u < tokens * kHeads * (kDim / 128); u += kBlocks * kSpread)
    finish(a, w, count, u / (kHeads * (kDim / 128)), u / (kDim / 128) % kHeads, u % (kDim / 128));
}

template <int MT>
__global__ void __launch_bounds__(kThreads, 1) attention_kernel(Args a, Seg qa, Seg kv, Seg qb, Seg oa, Seg ob) {
  extern __shared__ uint4 staged[];
  const Work w = parts<MT>(a.work);
  const int tokens = a.requests * kBlock, unit = blockIdx.x * kSpread + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  const auto meet = [&] { ds41_meeting::meet(a.meeting); };

  project<MT, kRowTiles, kHidden, kRowChunks, false, false>(qa, kv, a.rows, static_cast<int>(a.stride), tokens, staged, w.products);
  meet();
  collect<MT, kRowTiles, kRowChunks>(qa, kv, w.products, tokens, false);
  meet();
  project<MT, kOut / 32, kLow, 5, true, true>(qb, qb, w.low, kLow, tokens, staged, w.products, a.low_weight);
  if (unit < tokens) {
    const float factor = rms_factor(w.low + unit * kLow, kLow, a.eps) * a.low_scale;
    if (lane == 0) w.factors[unit] = factor;
  } else if (unit < 2 * tokens) {
    own_key(a, w, unit - tokens);
  }
  meet();
  for (int u = unit; u < tokens * (kOut / kHalf); u += kBlocks * kSpread) {
    const int token = u / (kOut / kHalf), b = u % (kOut / kHalf);
    float2 v = times(sum_products<MT, 5, kOut / 32>(w.products, token, b), w.factors[token]);
    if (b % (kDim / kHalf) == kDim / kHalf - 1) v = turned(w.turns + token * 64, v, lane, false);
    reinterpret_cast<__half2*>(w.values + token * kOut)[b * 32 + lane] = __floats2half2_rn(v.x, v.y);
  }
  meet();
  attend<MT>(a, w, staged);
  meet();
  project<MT, kLatent / 32, kOut, 16, false, true>(oa, oa, w.values, kOut, tokens, staged, w.products);
  meet();
  collect<MT, kLatent / 32, 16>(oa, oa, w.products, tokens, false);
  meet();
  project<MT, kHidden / 32, kLatent, 4, false, true>(ob, ob, w.low, kLatent, tokens, staged, w.products);
  meet();
  collect<MT, kHidden / 32, 4>(ob, ob, w.products, tokens, true);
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
  project<MT, kContextTiles, kHidden, kContextChunks, false, true>(own, own, states, kHidden, a.rows, staged, products);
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

template <int MT>
cudaError_t start(const Args& a, const ds41_dense::Segment& qa, const ds41_dense::Segment& kv, const ds41_dense::Segment& qb,
                  const ds41_dense::Segment& oa, const ds41_dense::Segment& ob, cudaStream_t stream, ds41_dense::Rows& outcome) {
  constexpr int bytes = shared_bytes(MT);
  static const cudaError_t attribute =
      cudaFuncSetAttribute(attention_kernel<MT>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  if (attribute != cudaSuccess) {
    outcome = ds41_dense::Rows::kAttribute;
    return attribute;
  }
  outcome = ds41_dense::Rows::kLaunched;
  const Work w = parts<MT>(a.work);
  attention_kernel<MT><<<kBlocks, kThreads, bytes, stream>>>(
      a, planes_of(qa, w.low, kLow), planes_of(kv, w.kv, kDim, kLowTiles), planes_of(qb, nullptr, 0), planes_of(oa, w.low, kLatent),
      planes_of(ob, a.out, kHidden));
  return cudaGetLastError();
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

cudaError_t launch(const Args& a, const ds41_dense::Segment& qa, const ds41_dense::Segment& kv, const ds41_dense::Segment& qb,
                   const ds41_dense::Segment& oa, const ds41_dense::Segment& ob, int mt, cudaStream_t stream,
                   ds41_dense::Rows& outcome) {
#define ONE(T) \
  if (mt == T) return start<T>(a, qa, kv, qb, oa, ob, stream, outcome);
  ONE(1);
  ONE(2);
  ONE(3);
  ONE(4);
  ONE(6);
  ONE(8);
  ONE(10);
#undef ONE
  outcome = ds41_dense::Rows::kUnsupported;
  return cudaSuccess;
}

}  // namespace ds41_draft_rows
