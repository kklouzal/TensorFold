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
// The linked GPUs of a half, which all have the same rows, share the projections (ds41_shares.h): each has a quarter of every
// matrix' tiles of 32 outputs, a GPU by itself all of them. The 80 CTAs, one per SM, stream them as spread_body does, a warp a
// tile x 128 or 256 columns, whose products on the tensor cores (32 columns an accumulator, their sums rounded: the cores' own
// sums truncate) go to `work`; two of a CTA's warps have tiles of this GPU's share, the others only stage the rows. They meet
// (ds41_meeting.cuh), add the products up over the columns, in a fixed order, and store the sums as lines of the mailbox into the
// memory of every GPU of the half, its own too. CTA t then makes token t's rows from its lines; the token before a group's second
// one is read again by it. A sum is of one GPU's products: the values do not depend on the sharing, and a token's rows are a fixed
// function of its and its predecessor's. Values that are not finite, and scales a row cannot hold, are reported in `status` and trap.
// The matrices are FP16 in the order in which the warps read them (ds41_compress.py); BF16 times 2^shift (ds41_gate.fp16_shift)
// is exactly FP16, so every product is exact.
//
// The exchange is ds41_query.cu's, whose header has the argument for whole lines, for their reuse by a later call and for the end
// of every wait: this launch too stores its lines behind its meeting, before which a CTA waits for nothing, and it has in every
// call lines of every peer that it waits for, those of token 0. A line of a parity always has the same writer, and CTA t waits for
// all of token t's.
// Torch-free: tensor checks, device guard and stream are ds41_compress.cpp's.
#include "../small_gather_lines128.cuh"
#include "ds41_compress_launch.h"
#include "ds41_meeting.cuh"
#include "ds41_row_ops.cuh"

namespace ds41_compress {
namespace {
using namespace ds41_rows;
using providerone::small_gather::bits;
using providerone::small_gather::floats;
using providerone::small_gather::keep_spinning;
using providerone::small_gather::store16;
using providerone::small_gather::store8;

constexpr int kWarps = kThreads / 32, kWarpValues = kLatent / kWarps, kEach = kWarps / kShares;      // kEach: a CTA's warps of a share
static_assert(kWarpValues == 64 && kMaxTokens <= kBlocks, "a warp makes 64 of a latent's values, a CTA a token");
static_assert(kShareTiles % kEach == 0 && kEach * kWarpValues == kShareTiles * 32, "two warps make a share's values of a latent");
template <int RATIO>
constexpr int kColumnChunks = 40 / RATIO;      // parts of the columns, of 4 RATIO accumulators of 32 columns

__device__ __forceinline__ void fail(int* where, int errors, int* status_layer, int layer) {
  atomicOr(where, errors);
  if (status_layer) atomicCAS(status_layer, -2, layer);
  asm volatile("trap;");
}

// ---- the sums of one call in its lines

struct Lines {
  unsigned char* box;
  uint64_t generation;

  Lines(const Lines&) = default;
  __device__ __forceinline__ Lines(const Args& a, uint64_t generation_) : box(a.call.box[a.call.member]), generation(generation_) {}
  // Byte of line `line` of a token's share in a mailbox.
  __device__ __forceinline__ int64_t at(int token, int share, int line) const {
    return (2 * ds41_shares::kQueryLines + int64_t(generation & 1u) * ds41_shares::kCompressLines +
            (token * kShares + share) * kShareLines + line) * kLineBytes;
  }
};

// The lane's pair of sums: outputs 64 warp + 2 lane and the next of matrix `matrix`.
struct Pair {
  int share, line, byte;
  __device__ __forceinline__ explicit Pair(int matrix) {
    const int warp = threadIdx.x >> 5, pair = (matrix * kEach + warp % kEach) * 32 + (threadIdx.x & 31);
    share = warp / kEach;
    line = pair / kLinePairs;
    byte = pair % kLinePairs * 8;
  }
};

// Until the lines that the warp's lanes watch have come (null: none), or the communicator aborts.
template <int N>
__device__ __forceinline__ void await_lines(const Args& a, uint64_t generation, const unsigned char* const (&line)[N]) {
  unsigned long long since = 0ull;
  for (uint32_t spins = 1;; ++spins) {
    bool missing = false;
#pragma unroll
    for (int i = 0; i < N; ++i)
      if (line[i]) missing |= *reinterpret_cast<const volatile uint64_t*>(line[i] + kLinePairs * 8) != generation;
    if (!__any_sync(kAll, missing)) return;
    if ((spins & 1023u) == 0u) {
      const int source = a.call.rank - a.call.member + ((threadIdx.x >> 5) / kEach >> a.share_log);
      if (__any_sync(kAll, missing && !keep_spinning(a.call.abort, since, a.call.rank, source, uint32_t(generation)))) return;
    }
  }
}

// The sums of this GPU's shares as lines, a warp a line: first the peers' copies, then its own. The last CTAs begin: with few
// rows the first ones, which make the tokens' rows, have nothing to send.
template <int RATIO, int MT>
__device__ __forceinline__ void send_sums(const Args& a, const Lines& lines) {
  constexpr int pairs = RATIO * kShareTiles * 16, used = (pairs + kLinePairs - 1) / kLinePairs;      // of a token's share
  static_assert(used <= kShareLines);
  const int lane = threadIdx.x & 31, eighth = lane & 7, width = used << a.share_log;
  const int away = a.call.members > 1 ? width * a.tokens : 0;
  for (int u = (kBlocks - 1 - blockIdx.x) * kWarps + (threadIdx.x >> 5); u < away + width * a.tokens; u += kBlocks * kWarps) {
    const bool own = u >= away;
    const int l = own ? u - away : u, token = l / width, share = l % width / used, line = l % used;
    const int pair = min(line * kLinePairs + min(lane, kLinePairs - 1), pairs - 1);
    const float2 sum = sum_pair<MT, kColumnChunks<RATIO>, kShares * RATIO * kShareTiles>(
        a.work, token, share * RATIO * kShareTiles + pair / 16, pair % 16 * 2);
    const unsigned long long word = bits(sum.x, sum.y);
    const unsigned long long x = __shfl_sync(kAll, word, 2 * eighth), next = __shfl_sync(kAll, word, 2 * eighth + 1);
    const bool tail = eighth == 7;
    const int64_t at = lines.at(token, a.first_share + share, line) + eighth * 16;
    if (!own) {
#pragma unroll 1
      for (int peer = 0; peer < a.call.members; ++peer)
        if (peer != a.call.member && lane < 8) store16(a.call.box[peer] + at, x, tail ? lines.generation : next);
    } else {
      if (lane < 8 && !tail) store16(lines.box + at, x, next);
      if (lane == 7) store8(lines.box + at, x);
      __syncwarp();
      if (lane == 7) ds41_meeting::store_release(reinterpret_cast<uint64_t*>(lines.box + at + 8), lines.generation);
    }
  }
}

// Token t's rows, by a CTA. What it reads besides the lines is sent for before it waits for them.
template <int RATIO>
__device__ __forceinline__ void token_rows(const Args& a, const Lines& lines, int t) {
  __shared__ uint4 latent[kLatent / 8];
  __shared__ float scratch[kWarps][64], half_key[2][kKey], energy[kWarps];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, d = warp * 64 + 2 * lane;
  const int request = a.token_req[t];
  const int64_t position = a.positions[t];
  // K's part of this warp: 32 of the key's values x half of the latent's, 32 columns a step. All steps are under way from
  // the start: one load after the other, once the latent was there, took 13 of the launch's 48 us.
  constexpr int key_steps = kLatent / 64;
  const int tile = warp & 3, half = warp >> 2;
  const uint4* const key_row = reinterpret_cast<const uint4*>(a.key_weight + (tile * 32 + tile_output(lane)) * kLatent) + half * key_steps * 4;
  uint4 key_part[key_steps][4];
#pragma unroll
  for (int i = 0; i < key_steps; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) key_part[i][j] = key_row[i * 4 + j];
  const float2 none = make_float2(0.f, 0.f), norm = *reinterpret_cast<const float2*>(a.latent_norm + d);
  const int64_t start = position - (RATIO - 1);
  const float2 turn = warp == kWarps - 1 || warp == kKey / 64 - 1 ? rope_pair(a.table, a.length, start, lane) : none;
  const bool ends = a.valid[t] && request >= 0 && position >= 0 && (position + 1) % RATIO == 0;
  const int page = ends ? a.pages[request * a.pages_stride + position / a.page_tokens] : -1;
  const Pair pairs[2] = {Pair(0), Pair(1)};
  const auto line = [&](int token, int matrix) { return lines.box + lines.at(token, pairs[matrix].share, pairs[matrix].line); };
  const auto projected = [&](int token, int matrix) {      // by a strong load of the word that was stored, once its line has come
    const float2 sum = floats(*reinterpret_cast<const volatile uint64_t*>(line(token, matrix) + pairs[matrix].byte));
    return times(sum, RATIO == 1 ? 1.f : a.drop[matrix]);
  };
  float2 z;
  if constexpr (RATIO == 1) {
    const unsigned char* const watched[] = {line(t, 0)};
    await_lines(a, lines.generation, watched);
    z = projected(t, 0);
  } else {
    const auto put = [&](float* rows, float2 value) { *reinterpret_cast<float2*>(rows + d) = value; };
    const auto get = [&](const float* rows) { return *reinterpret_cast<const float2*>(rows + d); };
    const int first = request >= 0 ? a.first_token[request] : 0;
    const bool mine = request >= 0 && t >= first && t < a.first_token[request + 1], inner = mine && t > first;
    int slot = mine ? a.slot[request] : a.slots;
    if (slot < 0 || slot > a.slots) slot = a.slots;
    float* const open = a.partial + static_cast<int64_t>(slot) * 2 * kLatent;
    float2 before = inner ? none : get(open), weight = inner ? none : get(open + kLatent);
    const unsigned char* const watched[] = {line(t, 0), line(t, 1), inner ? line(t - 1, 0) : nullptr, inner ? line(t - 1, 1) : nullptr};
    await_lines(a, lines.generation, watched);
    z = projected(t, 0);
    const float2 score = projected(t, 1);
    if (inner) before = projected(t - 1, 0), weight = projected(t - 1, 1);
    if (a.projected) {
      put(a.projected + static_cast<int64_t>(t) * kLatent, z);
      put(a.projected + static_cast<int64_t>(a.tokens + t) * kLatent, score);
    }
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
  if (page < 0) return;
  uint8_t* const base = a.cache + page * a.page;
  const int64_t at = position % a.page_tokens / RATIO;

  const float own = warp_reduce<false>(__fadd_rn(__fmul_rn(z.x, z.x), __fmul_rn(z.y, z.y)));
  if (lane == 0) energy[warp] = own;
  __syncthreads();
  float total = energy[0];
#pragma unroll
  for (int w = 1; w < kWarps; ++w) total = __fadd_rn(total, energy[w]);
  const float factor = rsqrtf(__fadd_rn(__fmul_rn(total, 1.f / kLatent), a.latent_eps));
  z = make_float2(__fmul_rn(__fmul_rn(z.x, factor), norm.x), __fmul_rn(__fmul_rn(z.y, factor), norm.y));
  reinterpret_cast<__half2*>(latent)[d / 2] = __floats2half2_rn(z.x, z.y);
  __syncthreads();

  // K latent; one of the tile's eight tokens is there.
  {
    const bool there = tile_token(lane) == 0;
    float sum[8] = {};
#pragma unroll
    for (int i = 0; i < key_steps; ++i) {
      float part[8] = {};
#pragma unroll
      for (int j = 0; j < 4; ++j)
        add_columns(part, there ? latent[(half * key_steps + i) * 4 + j] : make_uint4(0u, 0u, 0u, 0u), key_part[i][j]);
#pragma unroll
      for (int e = 0; e < 8; ++e) sum[e] = __fadd_rn(sum[e], part[e]);
    }
    if (!(lane & 17)) {  // sum_products' map at token 0
      float* const to = half_key[half] + tile * 32 + ((lane >> 1) & 1) * 2 + (lane >> 2) * 8;
      to[0] = sum[0];
      to[1] = sum[1];
      to[4] = sum[4];
      to[5] = sum[5];
    }
  }

  uint8_t code;
  __half scale;
  const float2 turned = warp == kWarps - 1 ? rope(turn, z) : z;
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
  if (warp == kKey / 64 - 1) key = rope(turn, key);
  const uint32_t exponent = fp4_exponent(key);
  const float power = __uint_as_float(exponent << 23);
  uint8_t* const keys = base + a.key_offset + at * kKeyRow;
  keys[d / 2] = static_cast<uint8_t>(fp4_code(key.x, power) | fp4_code(key.y, power) << 4);
  if ((lane & 15) == 0) keys[kKey / 2 + d / 32] = static_cast<uint8_t>(exponent);
}

template <int RATIO, int MT>
__global__ void __launch_bounds__(kThreads, 1) compress_kernel(Args a) {
  // A share: RATIO x kShareTiles tiles, the values' and then the scores'. `wide` CTAs have a warp for each tile of every share.
  constexpr int tiles = RATIO * kShareTiles, wide = tiles / kEach, steps = 4 * RATIO, ahead = MT > 4 ? 4 : steps;
  static_assert(wide * kColumnChunks<RATIO> == kBlocks && kColumnChunks<RATIO> * steps == kMatrixSteps);
  __shared__ uint4 staged[MT * RATIO * 128];
  const uint64_t before = *const_cast<const volatile uint64_t*>(a.call.state);   // early: it may come from DRAM
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, block = blockIdx.x, chunk = block / wide;
  const int share = warp / kEach, tile = share * tiles + block % wide * kEach + warp % kEach;
  const bool mine = share < 1 << a.share_log;
  const uint4* const from = reinterpret_cast<const uint4*>(a.weights) +
                            (static_cast<int64_t>(tile) * kMatrixSteps + chunk * steps) * 128 + lane;
  uint4 next[ahead][4];
  const auto load = [&](int step) {
#pragma unroll
    for (int j = 0; j < 4; ++j) next[step % ahead][j] = __ldcs(from + (step * 4 + j) * 32);
  };
  if (mine)
#pragma unroll
    for (int step = 0; step < ahead; ++step) load(step);
  ds41_dense::stage_rows<MT, false>(chunk * RATIO, RATIO, a.rows, static_cast<int>(a.stride), a.tokens, kHidden, staged);
  __syncthreads();
  if (mine) {
    float sum[MT][8] = {};
#pragma unroll
    for (int step = 0; step < steps; ++step) {
      float part[MT][8] = {};
      add_step<MT, RATIO>(part, staged + step * 32 + tile_token(lane), next[step % ahead]);
      if (step + ahead < steps) load(step + ahead);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int e = 0; e < 8; ++e) sum[mt][e] = __fadd_rn(sum[mt][e], part[mt][e]);
    }
    put_products<MT>(a.work, static_cast<long long>(kShares * tiles) * MT * 256, chunk, tile, sum);
  }
  ds41_meeting::meet(a.meeting);
  const Lines lines(a, before + 1);
  if (block == 0 && threadIdx.x == 0) *a.call.state = lines.generation;      // every CTA has read the one before
  send_sums<RATIO, MT>(a, lines);
  if (block < a.tokens) token_rows<RATIO>(a, lines, block);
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
