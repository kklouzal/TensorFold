// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1 compressor of up to 64 decode rows (SM70): from a KV-owning layer's attention inputs to the compressed latent
// and the index key in the requests' pages, in one launch.
//
//   ratio 1:  z = x V^T
//   ratio 2:  v, s = x V^T, x S^T;  z of an odd position = the mean of its and the position before's v with weights
//             softmax(s), a channel at a time; even positions store nothing
//   latent = z / rms(z) * w;   page row: RotorQuant(RoPE(latent)) (codec 11: H64 basis, 4-bit codes, FP16 scale a half group)
//   key = K latent;            page row: FP4(RoPE(key / rms(key) * k)), both at the position of the group's first token
//
// The 80 CTAs, one per SM, stream the projections as dense_spread does: 8 tiles of 32 outputs x 128 or 256 columns each, whose
// products on the tensor cores (32 columns an accumulator, their sums rounded: the cores' own sums truncate) go to `work`.
// They meet (ds41_meeting.cuh), and CTA t makes token t's rows; the token before a group's second one is summed again by it.
// BF16 times 2^shift (ds41_gate.fp16_shift) is exactly FP16, so every product is exact. A token's rows are a fixed function of
// its and its predecessor's. Values that are not finite, and scales a row cannot hold, are reported in `status` and trap.
// Torch-free: tensor checks, device guard and stream are ds41_compress.cpp's.
#include "ds41_compress_launch.h"
#include "ds41_meeting.cuh"
#include "ds41n_row_ops.cuh"

#ifndef KEY_AHEAD
#define KEY_AHEAD 4
#define KEY_EARLY 1
#define KEY_LOAD(p) (*(p))
#endif
namespace ds41_compress {
namespace {
using namespace ds41_rows;

constexpr int kWarps = kThreads / 32, kWarpValues = kLatent / kWarps;
static_assert(kWarpValues == 64 && kMaxTokens <= kBlocks, "a warp makes 64 of a latent's values, a CTA a token");

__device__ __forceinline__ void fail(int* where, int errors, int* status_layer, int layer) {
  atomicOr(where, errors);
  if (status_layer) atomicCAS(status_layer, -2, layer);
  asm volatile("trap;");
}

// Matrix rows as FP16 pairs, four loads (32 columns) a step.
template <int RATIO>
struct Matrix {
  const uint4* row;
  float lift;
  __device__ __forceinline__ void load(uint4 (&w)[4], int step) const {
#pragma unroll
    for (int j = 0; j < 4; ++j) w[j] = __ldcs(row + step * 4 + j);
  }
  __device__ __forceinline__ uint32_t convert(uint32_t pair) const {
    if constexpr (RATIO == 1) return pair;
    const __half2 h = __floats2half2_rn(__fmul_rn(__uint_as_float(pair << 16), lift),
                                        __fmul_rn(__uint_as_float(pair & 0xffff0000u), lift));
    return *reinterpret_cast<const uint32_t*>(&h);
  }
  __device__ __forceinline__ uint4 convert(const uint4& w) const {
    return make_uint4(convert(w.x), convert(w.y), convert(w.z), convert(w.w));
  }
};

// Token t's rows, by a CTA.
template <int RATIO, int MT>
__device__ __forceinline__ void token_rows(const Args& a, int t) {
  constexpr int tiles = 16 * RATIO, chunks = 40 / RATIO;
  __shared__ uint4 latent[kLatent / 8];
  __shared__ float scratch[kWarps][64], half_key[2][kKey], energy[kWarps];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, d = warp * 64 + 2 * lane;
  const int request = a.token_req[t];
  const int64_t position = a.positions[t];
  // K's part of this warp: 32 of the key's values x half of the latent's, `ahead` steps of 32 columns under way from the
  // start (one load after the other took as long as the rest of the token's work).
  constexpr int key_steps = kLatent / 64, ahead = KEY_AHEAD;
  const int tile = warp & 3, half = warp >> 2;
  const uint4* const key_row = reinterpret_cast<const uint4*>(a.key_weight + (tile * 32 + tile_output(lane)) * kLatent) + half * key_steps * 4;
  uint4 next[ahead][4];
  const auto fetch = [&](int step) {
#pragma unroll
    for (int j = 0; j < 4; ++j) next[step % ahead][j] = KEY_LOAD(key_row + step * 4 + j);
  };
  if (KEY_EARLY)
#pragma unroll
    for (int k = 0; k < ahead; ++k) fetch(k);
  const auto projected = [&](int token, int matrix) {
    return times(sum_products<MT, chunks, tiles>(a.work, token, matrix * kWarps + warp), RATIO == 1 ? 1.f : a.drop[matrix]);
  };
  float2 z = projected(t, 0);
  if constexpr (RATIO == 2) {
    const auto put = [&](float* rows, float2 value) { *reinterpret_cast<float2*>(rows + d) = value; };
    const auto get = [&](const float* rows) { return *reinterpret_cast<const float2*>(rows + d); };
    const float2 score = projected(t, 1), none = make_float2(0.f, 0.f);
    if (a.projected) {
      put(a.projected + static_cast<int64_t>(t) * kLatent, z);
      put(a.projected + static_cast<int64_t>(a.tokens + t) * kLatent, score);
    }
    const int first = request >= 0 ? a.first_token[request] : 0;
    const bool mine = request >= 0 && t >= first && t < a.first_token[request + 1], inner = mine && t > first;
    int slot = mine ? a.slot[request] : a.slots;
    if (slot < 0 || slot > a.slots) slot = a.slots;
    float* const open = a.partial + static_cast<int64_t>(slot) * 2 * kLatent;
    const float2 before = inner ? projected(t - 1, 0) : get(open), weight = inner ? projected(t - 1, 1) : get(open + kLatent);
    const bool done = mine && (position & 1), live = mine && slot < a.slots;
    if (live && !inner && done && threadIdx.x == 0 && a.committed[slot] != position) fail(a.error, 4, nullptr, 0);
    const auto keep = [&](float* rows, int64_t* positions, bool empty, float2 value, float2 of, int64_t next) {
      put(rows, empty ? none : value);
      put(rows + kLatent, empty ? none : of);
      if (threadIdx.x == 0) *positions = next;
    };
    if (live && a.kept && t - first + 1 < a.kept_rows - 1) {
      float* const rows = a.kept + static_cast<int64_t>(slot) * a.kept_rows * 2 * kLatent;
      int64_t* const positions = a.kept_positions + static_cast<int64_t>(slot) * a.kept_rows;
      const int count = t - first + 1;
      if (!inner) keep(rows, positions, position == 0, before, weight, position);
      keep(rows + static_cast<int64_t>(count) * 2 * kLatent, positions + count, done, z, score, position + 1);
    }
    // A thread has read what it overwrites, and no other token has this slot (thread 0 has compared `committed`).
    if (live && a.commit) keep(open, a.committed + slot, done, z, score, position + 1);
    if (!done) return;
    const auto pool = [](float x, float y, float of_x, float of_y) {
      const float top = fmaxf(of_x, of_y), p = expf(__fsub_rn(of_x, top)), q = expf(__fsub_rn(of_y, top)), all = __fadd_rn(p, q);
      return __fadd_rn(__fmul_rn(__fdiv_rn(p, all), x), __fmul_rn(__fdiv_rn(q, all), y));
    };
    z = make_float2(pool(before.x, z.x, weight.x, score.x), pool(before.y, z.y, weight.y, score.y));
  }
  if (!a.valid[t] || request < 0 || position < 0 || (position + 1) % RATIO) return;
  const int page = a.pages[request * a.pages_stride + position / a.page_tokens];
  if (page < 0) return;
  uint8_t* const base = a.cache + page * a.page;
  const int64_t at = position % a.page_tokens / RATIO, start = position - (RATIO - 1);

  const float own = warp_reduce<false>(__fadd_rn(__fmul_rn(z.x, z.x), __fmul_rn(z.y, z.y)));
  if (lane == 0) energy[warp] = own;
  __syncthreads();
  float total = energy[0];
#pragma unroll
  for (int w = 1; w < kWarps; ++w) total = __fadd_rn(total, energy[w]);
  const float factor = rsqrtf(__fadd_rn(__fmul_rn(total, 1.f / kLatent), a.latent_eps));
  z = make_float2(__fmul_rn(__fmul_rn(z.x, factor), a.latent_norm[d]), __fmul_rn(__fmul_rn(z.y, factor), a.latent_norm[d + 1]));
  reinterpret_cast<__half2*>(latent)[d / 2] = __floats2half2_rn(z.x, z.y);
  __syncthreads();

  // K latent; one of the tile's eight tokens is there.
  {
    const bool there = tile_token(lane) == 0;
    float sum[8] = {};
    if (!KEY_EARLY)
#pragma unroll
      for (int k = 0; k < ahead; ++k) fetch(k);
#pragma unroll
    for (int i = 0; i < key_steps; ++i) {
      uint4 w[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) w[j] = next[i % ahead][j];
      if (i + ahead < key_steps) fetch(i + ahead);
      float part[8] = {};
#pragma unroll
      for (int j = 0; j < 4; ++j)
        add_columns(part, there ? latent[(half * key_steps + i) * 4 + j] : make_uint4(0u, 0u, 0u, 0u), w[j]);
#pragma unroll
      for (int e = 0; e < 8; ++e) sum[e] = __fadd_rn(sum[e], part[e]);
    }
    if (!(lane & 17)) {  // the accumulators of token 0 (by_token)
      float* const to = half_key[half] + tile * 32 + ((lane >> 1) & 1) * 2 + (lane >> 2) * 8;
      to[0] = sum[0];
      to[1] = sum[1];
      to[4] = sum[4];
      to[5] = sum[5];
    }
  }

  uint8_t code;
  __half scale;
  const float2 turned = warp == kWarps - 1 ? rope(rope_pair(a.table, a.length, start, lane), z) : z;
  if (const int errors = encode(scratch[warp], lane, turned, code, scale)) fail(a.status, errors, a.status + 1, a.layer);
  uint8_t* const latents = base + a.latent_offset + at * kLatentRow;
  latents[d / 2] = code;
  if (lane == 0) reinterpret_cast<__half*>(latents + kLatent / 2)[warp] = scale;
  __syncthreads();

  if (warp >= kKey / 64) return;
  const auto key_value = [&](int i) { return __fadd_rn(half_key[0][i], half_key[1][i]); };
  float squares = 0.f;
#pragma unroll
  for (int i = 0; i < kKey / 32; ++i) {
    const float value = key_value(lane * (kKey / 32) + i);
    squares = __fmaf_rn(value, value, squares);
  }
  const float unit = rsqrtf(__fadd_rn(__fmul_rn(warp_reduce<false>(squares), 1.f / kKey), a.key_eps));
  float2 key = make_float2(__fmul_rn(__fmul_rn(key_value(d), unit), a.key_norm[d]),
                           __fmul_rn(__fmul_rn(key_value(d + 1), unit), a.key_norm[d + 1]));
  if (warp == kKey / 64 - 1) key = rope(rope_pair(a.table, a.length, start, lane), key);
  const uint32_t exponent = fp4_exponent(key);
  const float power = __uint_as_float(exponent << 23);
  uint8_t* const keys = base + a.key_offset + at * kKeyRow;
  keys[d / 2] = static_cast<uint8_t>(fp4_code(key.x, power) | fp4_code(key.y, power) << 4);
  if ((lane & 15) == 0) keys[kKey / 2 + d / 32] = static_cast<uint8_t>(exponent);
}

template <int RATIO, int MT>
__global__ void __launch_bounds__(kThreads, 1) compress_kernel(Args a) {
  // RATIO matrices of 16 tiles; a CTA's 8 tiles x RATIO K-groups
  constexpr int tiles = 16 * RATIO, wide = tiles / kWarps, steps = 4 * RATIO, ahead = MT > 4 ? 1 : 2;
  static_assert(wide * (kHidden / 128 / RATIO) == kBlocks);
  __shared__ uint4 staged[MT * RATIO * 128];
  const int lane = threadIdx.x & 31, block = blockIdx.x, chunk = block / wide;
  const int tile = block % wide * kWarps + (threadIdx.x >> 5), matrix = tile / 16;
  const Matrix<RATIO> from{reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(matrix ? a.scores : a.values) +
                                                          static_cast<int64_t>(tile % 16 * 32 + tile_output(lane)) * kHidden +
                                                          chunk * RATIO * 128), matrix ? a.lift[1] : a.lift[0]};
  uint4 next[ahead][4];
#pragma unroll
  for (int k = 0; k < ahead; ++k) from.load(next[k], k);
  ds41_dense::stage_rows<MT, false, false>(chunk * RATIO, RATIO, a.rows, static_cast<int>(a.stride), a.tokens, kHidden, staged,
                                           nullptr);
  __syncthreads();
  float sum[MT][8] = {};
#pragma unroll
  for (int step = 0; step < steps; ++step) {
    uint4 w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) w[j] = from.convert(next[step % ahead][j]);
    if (step + ahead < steps) from.load(next[step % ahead], step + ahead);
    float part[MT][8] = {};
    add_step<MT, RATIO>(part, staged + step * 32 + tile_token(lane), w);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int e = 0; e < 8; ++e) sum[mt][e] = __fadd_rn(sum[mt][e], part[mt][e]);
  }
  put_products<MT>(a.work, static_cast<long long>(tiles) * MT * 256, chunk, tile, sum);
  ds41_meeting::meet(a.meeting);
  if (block < a.tokens) token_rows<RATIO, MT>(a, block);
}

}  // namespace

cudaError_t launch(const Args& a, int ratio, int mt, cudaStream_t stream, bool* launched) {
  *launched = true;
#define ONE(T)                                                                               \
  if (mt == T) {                                                                             \
    if (ratio == 1) compress_kernel<1, T><<<kBlocks, kThreads, 0, stream>>>(a);               \
    else compress_kernel<2, T><<<kBlocks, kThreads, 0, stream>>>(a);                          \
    return cudaGetLastError();                                                               \
  }
  if (ratio == 1 || ratio == 2) {
    ONE(1);
    ONE(2);
    ONE(3);
    ONE(4);
    ONE(6);
    ONE(8);
  }
#undef ONE
  *launched = false;
  return cudaSuccess;
}

}  // namespace ds41_compress
