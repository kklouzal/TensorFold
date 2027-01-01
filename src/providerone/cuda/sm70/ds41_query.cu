// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1 decode rows (SM70): from the attention's input rows to the operands of its scores, in one launch.
//
//   low, kv     = FP16(x QA^T), FP16(x KV^T)
//   query[t, h] = H64(RoPE((W (w * low_t))_h * r_t)),  r_t = 1 / rms(low_t)
//   window[t]   = RotorQuant(RoPE(v * kv_t / rms(kv_t)))     (H64 basis, 8-bit codes, FP16 scale a half group)
//
// The GPUs of a half (small_gather.cu, "hierarchical"), which all have the same rows, share QA and KV: each streams a quarter
// of the tiles, two tiles x 512 columns a CTA (spread_body, ds41_dense_planes.cuh), leaves their products in `work`, meets
// (ds41_meeting.cuh), sums them over the columns, in order, and stores the sums as lines of a mailbox into the memory of
// every GPU of the half, its own too. A GPU by itself has all the shares. low and kv stay in these lines. A sum is of one
// GPU's products and in the same order whoever computes it: the values do not depend on the sharing.
// low_t's RMS is one factor of its token, so W multiplies FP16(w * low_t) and the factor follows. W streams likewise (8 tiles
// x 256 columns a CTA), its first columns' weights sent for before the CTA waits for its lines of low; its products go to
// `work`, and the CTAs meet again. The outputs are parts of 512 values, a CTA's eight warps a block of 64 each, the basis'
// width: first the queries' heads, whose blocks sum their products over W's columns, in order, then the window rows. RoPE
// turns the last block of either. No value after low and kv is rounded to FP16 before the result.
// What needs the lines only is done while the other CTAs come to that second meeting: the window rows, at most one a CTA, and
// the factors of the rows whose heads the CTA has. A CTA without a head then leaves, but in an indexer layer.
//
// An indexer layer's rows also give its operands, whose two FP16 projections ride along as tiles of 32 outputs, a CTA each
// (matrix_tile), and whose parts follow the window's:
//   index[t, h] = FP4(RoPE((I (w * low_t))_h * r_t)),  head[t, h] = FP16((P x_t)_h / 64)
// A token's result is a fixed function of its own rows. Values that are not finite, and scales a window row cannot hold,
// are reported in `status` and trap, as in rotorquant_q4.cu.
//
// The exchange (Half128Params: the lines, whole-line stores, bounded waits and abort of small_gather_lines128.cuh). A line has
// one writer, the GPU with its share, in every mailbox. A GPU's own lines, which no single store makes visible at once,
// get their flag by a release behind the rest, from warps of their own: a release also waits for the stores to the peers.
// Reuse: calls alternate between two parities of lines. A GPU stores lines of parity g into a peer's mailbox again in its call
// g + 2, after its call g + 1 has ended, which waited for a line from that peer: the peer had started call g + 1 and so, in
// stream order, had done with call g's lines. Generations are 64-bit and start at 1, so what an older call left is older.
// Progress: the CTAs, one an SM, are resident together, and one waits for its own GPU's CTAs or for lines. Lines are stored
// after the first meeting, before which a CTA waits for nothing, and nobody waits between that meeting and his last line.
// So a wait ends when the peer's launch has started: it starts when the peer's earlier launches on the stream are over,
// for which this GPU has done its part before its own launch started, and when other streams' launches there have left its
// SMs, which must not wait for this GPU (they have no exchange: the lane has one communicator, on one stream). If a
// peer never launches, the abort ends the waits; the CTAs still meet, and the outputs are undefined.
#include <type_traits>

#include "../small_gather_lines128.cuh"
#include "ds41_meeting.cuh"
#include "ds41_query_launch.h"
#include "ds41_row_ops.cuh"

namespace ds41_query {
namespace {
using namespace ds41_rows;
using ds41_dense::kSpread;
using providerone::small_gather::keep_spinning;
using providerone::small_gather::load16;
using providerone::small_gather::store16;

// Where the parts of `work` begin.
template <int MT>
constexpr int64_t kHeadProducts = head_floats(MT);
template <int MT>
constexpr int64_t kIndexProducts = index_floats(MT);

__device__ __forceinline__ void fail(int* status, int layer, int errors) {
  atomicOr(status, errors);
  atomicCAS(status + 1, -2, layer);
  asm volatile("trap;");
}

// ---- the rows' low and kv in the lines of one call

struct Lines {
  unsigned char* box;
  uint64_t generation;
  int64_t parity;           // where the lines of the call's parity begin: a communicator's mailbox may have more than kMailLines

  __device__ __forceinline__ Lines(const providerone::small_gather::Half128Params& call, uint64_t generation_)
      : box(call.box[call.member]), generation(generation_), parity(int64_t(generation_ & 1u) * call.slot * kLineBytes) {}
  // The 16 bytes of a token's eight in the shares' order.
  __device__ __forceinline__ const unsigned char* at(int token, int shared) const { return box + parity + eight_at(token, shared); }
};

// Eight columns of a line that has come, by a strong load of the words that were stored. Not evict-first: ptxas (12.9) makes a
// relaxed evict-first load a weak one on sm_70, and the lines, the same ones every other call, push nothing out of L2.
__device__ __forceinline__ uint4 load_eight(const unsigned char* at) {
  const ulonglong2 v = load16(at);
  return make_uint4(uint32_t(v.x), uint32_t(v.x >> 32), uint32_t(v.y), uint32_t(v.y >> 32));
}

// Until the lines of the call have come that the warp's lanes watch, line `line` (of kRowLines) of row `token` each, or the
// communicator aborts. A lane whose row is past the last one watches none.
__device__ __forceinline__ void await_lines(const Args& a, const Lines& lines, int token, int line) {
  const bool live = token < a.tokens;
  const auto* const flag = reinterpret_cast<const volatile uint64_t*>(lines.at(token, line * kLineEights + kLineEights - 1) + 24);
  unsigned long long since = 0ull;
  for (uint32_t spins = 1;; ++spins) {
    const bool missing = live && *flag != lines.generation;
    if (!__any_sync(kAll, missing)) return;
    if ((spins & 1023u) == 0u) {
      const int source = a.call.rank - a.call.member + (line / kShareLines >> a.share_log);
      if (__any_sync(kAll, missing && !keep_spinning(a.call.abort, since, a.call.rank, source, uint32_t(lines.generation))))
        return;
    }
  }
}

// What a block takes of its token, sent for at once: whether it is live (a dead one's values are zeros) and, for the last 64
// values of a head or of a window row, the cosine and sine of the lane's RoPE pair.
struct Token {
  bool live, last;
  float2 turn;

  __device__ __forceinline__ Token(const Args& a, int token, bool last_) : last(last_) {
    const float* const row = a.rope + token * 64 + (threadIdx.x & 31);
    live = a.valid[token];
    turn = last ? make_float2(row[0], row[32]) : make_float2(1.f, 0.f);
  }
  __device__ __forceinline__ float2 turned(float2 v) const {
    if (last) v = rope(turn, v);
    return live ? v : make_float2(0.f, 0.f);
  }
};

// Block (token, b): query values [64 b, 64 b + 64) of the token's 8 x 512.
template <int MT>
__device__ __forceinline__ void query_block(const Args& a, int token, int b, float factor, float* x) {
  const int lane = threadIdx.x & 31;
  const Token own(a, token, b % 8 == 7);
  float2 v = own.turned(times(sum_products<MT, kChunks, kTiles>(a.work, token, b), factor));
  v = basis(x, lane, v);
  const __half lo = __float2half_rn(v.x), hi = __float2half_rn(v.y);
  if (__any_sync(kAll, !isfinite(__half2float(lo)) || !isfinite(__half2float(hi)))) fail(a.status, a.layer, 1);
  __half* const out = a.query + static_cast<int64_t>(token) * kOut + b * kHalfGroup + first_of<16>(lane);
  out[0] = lo;
  out[16] = hi;
}

// The lane's part of half group g of a packed window row.
__device__ __forceinline__ void put_codes(uint8_t* row, int g, int lane, uint16_t codes, __half scale) {
  reinterpret_cast<uint16_t*>(row)[g * kHalfGroup / 2 + lane] = codes;
  if (lane == 0) reinterpret_cast<__half*>(row + kWindow)[g] = scale;
}

// Half group g (64 values) of the token's window row, from its lines alone; the loads behind them are sent for at once.
__device__ __forceinline__ void window_block(const Args& a, const Lines& lines, int token, int g, float* x) {
  const int lane = threadIdx.x & 31, column = g * kHalfGroup + 2 * lane;
  const auto eight_of = [&](int i) { return load_eight(lines.at(token, shared_eight(kLowEights + i))); };
  await_lines(a, lines, token, lane);
  const Token own(a, token, g == 7);
  const float2 weight = make_float2(a.kv_weight[column], a.kv_weight[column + 1]);
  const int64_t position = a.positions[token];
  const int slot = a.ring ? a.slot[token] : -1;
  const uint4 eight = eight_of(column / 8);
  const float factor = rms_factor<kWindow>(a.eps, eight_of);
  const uint32_t pair = dmvns::word(eight, lane & 3);
  const float2 kv = times(__half22float2(*reinterpret_cast<const __half2*>(&pair)), factor);
  const float2 v = own.turned(make_float2(__fmul_rn(kv.x, weight.x), __fmul_rn(kv.y, weight.y)));
  uint16_t codes;
  __half scale;
  if (const int errors = encode_window(x, lane, v, codes, scale)) fail(a.status, a.layer, errors);
  put_codes(a.window + static_cast<int64_t>(token) * kRowBytes, g, lane, codes, scale);
  if (own.live && position >= 0 && slot >= 0 && slot < a.slots)
    put_codes(a.ring + (static_cast<int64_t>(slot) * kRing + position % kRing) * kRowBytes, g, lane, codes, scale);
}

// Block (token, b): index query values [64 b, 64 b + 64) of the token's 4 x 128, in groups of 32 at one scale; with the
// first, the token's head weights.
template <int MT>
__device__ __forceinline__ void index_block(const Args& a, int token, int b, float factor) {
  const int lane = threadIdx.x & 31;
  const Token own(a, token, b & 1);
  __half2* const out = reinterpret_cast<__half2*>(a.index + static_cast<int64_t>(token) * (kIndex + kIndexHeads));
  float2 v = own.turned(times(sum_products<MT, kChunks, kIndexTiles>(a.work + kIndexProducts<MT>, token, b), factor));
  const float scale = __uint_as_float(fp4_exponent(v) << 23);
  out[b * 32 + lane] = __floats2half2_rn(fp4_value(v.x, scale), fp4_value(v.y, scale));
  if (b == 0 && lane < kIndexHeads / 2) {
    v = sum_products<MT, kRowChunks, 1>(a.work + kHeadProducts<MT>, token, 0);
    out[kIndex / 2 + lane] = own.live ? __floats2half2_rn(__fmul_rn(v.x, 1.f / 64), __fmul_rn(v.y, 1.f / 64)) : __floats2half2_rn(0.f, 0.f);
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
      w[j] = row < outputs ? __ldcs(reinterpret_cast<const uint4*>(rows + row * ld + first * 128 + step * 32) + j)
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

// The products of this GPU's shares of low and kv, kShareTiles tiles a share, and an indexer layer's head weights.
template <int MT>
__device__ __forceinline__ void project_rows(const Args& a, const dmvns::Seg& qa, const dmvns::Seg& kv, uint4* staged) {
  constexpr int each = kSpread / kShares;      // a CTA's tiles of a share
  static_assert(kSpread % kShares == 0 && kLowShare % each == 0, "a CTA's tiles are of one projection");
  const int index = blockIdx.y * kWide + blockIdx.x, chunk = index / kRowWide, warp = threadIdx.x >> 5;
  const int share = warp / each, own = index % kRowWide * each + warp % each;
  const auto stage = [&](int first) {
    ds41_dense::stage_rows<MT, false>(first, kRowStage, a.rows, static_cast<int>(a.stride), a.tokens, kHidden, staged);
  };
  if (chunk < kRowChunks) {
    const bool mine = share < 1 << a.share_log, low = own < kLowShare;
    const int whose = a.first_share + share;
    const int tile = low ? whose * kLowShare + own : whose * kValueShare + own - kLowShare;
    const dmvns::Seg sg = select(low, qa, kv);
    float acc[MT][8] = {};
    const auto stream = [&](auto format) {
      ds41_dense::spread_body<decltype(format)::value, MT>(sg, tile, chunk * kRowStage, kRowStage, kHidden / 32, kRowGroups,
                                                           staged, acc, [&] { stage(chunk * kRowStage); }, mine);
    };
    if (sg.fmt == ds41_dense::kQ8)
      stream(std::integral_constant<int, ds41_dense::kQ8>{});
    else
      stream(std::integral_constant<int, ds41_dense::kQ5K>{});
    if (mine) put_products<MT>(a.work, static_cast<long long>(kRowTiles) * MT * 256, chunk, share * kShareTiles + own, acc);
  } else if (a.index) {
    const int part = index - kRowWide * kRowChunks;
    stage(part * kRowStage);
    __syncthreads();
    matrix_tile<MT, kRowStage>(a.head_weight, kHidden, kIndexHeads, part * kRowStage, staged,
                               a.work + kHeadProducts<MT> + part * MT * 256);
  }
}

// The sums of those products as lines, a warp a line: first the peers' copies, then this GPU's own.
template <int MT>
__device__ __forceinline__ void send_rows(const Args& a, const Lines& lines) {
  const int lane = threadIdx.x & 31, eighth = lane & 7;
  const int width = kShareLines << a.share_log, away = a.call.members > 1 ? width * a.tokens : 0;     // lines of a row; to the peers
  for (int u = (blockIdx.y * kWide + blockIdx.x) * kSpread + (threadIdx.x >> 5); u < away + width * a.tokens; u += kBlocks * kSpread) {
    const bool own = u >= away;
    const int l = own ? u - away : u, token = l / kShareLines >> a.share_log, first = (l & (width - 1)) * kLineEights;
    const int eight = first + min(lane >> 2, kLineEights - 1);           // lanes 4 k .. 4 k + 3 add up eight k of the line
    const float2 v = sum_pair<MT, kRowChunks, kRowTiles>(a.work, token, eight >> 2, (eight & 3) * 8 + (lane & 3) * 2);
    const __half2 h = __floats2half2_rn(v.x, v.y);
    uint32_t pair[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) pair[k] = __shfl_sync(kAll, *reinterpret_cast<const uint32_t*>(&h), 4 * eighth + k);
    const bool tail = eighth == kLineEights;
    const unsigned long long x = pair[0] | static_cast<unsigned long long>(pair[1]) << 32;
    const unsigned long long y = tail ? lines.generation : pair[2] | static_cast<unsigned long long>(pair[3]) << 32;
    const int64_t at = lines.parity + eight_at(token, a.first_share * kShareEights + first) + eighth * 16;
    if (!own) {
#pragma unroll 1
      for (int peer = 0; peer < a.call.members; ++peer)
        if (peer != a.call.member && lane < 8) store16(a.call.box[peer] + at, x, y);
    } else {
      if (lane < 8 && !tail) store16(lines.box + at, x, y);
      __syncwarp();
      if (lane == kLineEights) ds41_meeting::store_release(reinterpret_cast<uint64_t*>(lines.box + at + 8), y);
    }
  }
}
constexpr int kPart = kSpread * kHalfGroup;        // values of an output part, a CTA's
static_assert(kPart == kDim && kPart == kWindow && kPart == kIndex && kMaxTokens * (kHeads + 2) <= kBlocks * kSpread);
static_assert(kStage * 128 * 16 >= (kPart + kSpread) * int(sizeof(float)), "a part's values and the factors fit at one row tile");
static_assert(kRowStage * 128 * 16 >= kSpread * 256 * int(sizeof(float)), "matrix_tile's sums fit at each row tile");

template <int FMT, int MT>
__global__ void __launch_bounds__(kThreads, 1) query_kernel(Args a, dmvns::Seg qa, dmvns::Seg kv, dmvns::Seg planes) {
  extern __shared__ uint4 staged[];  // shared_bytes(MT): the activations of a CTA's K-groups, then its parts' values and factors
  const uint64_t before = *const_cast<const volatile uint64_t*>(a.call.state);   // early: it may come from DRAM
  project_rows<MT>(a, qa, kv, staged);
  ds41_meeting::meet(a.meeting);
  const Lines lines(a.call, before + 1);
  send_rows<MT>(a, lines);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, chunk = blockIdx.y;
  const int tile = blockIdx.x * kSpread + warp, index = chunk * kWide + blockIdx.x;
  constexpr long long block = static_cast<long long>(kTiles) * MT * 256;
  float acc[MT][8] = {};
  ds41_dense::spread_body<FMT, MT>(planes, tile, chunk * kStage, kStage, kLow / 32, kGroups, staged, acc, [&] {
    const int row = threadIdx.x >> 3, line = shared_eight(chunk_probe(chunk, threadIdx.x & 7)) / kLineEights;
    for (int first = 0; first < a.tokens; first += kThreads / 8) await_lines(a, lines, first + row, line);
    __syncthreads();
    ds41_dense::stage_eights<MT, true>(chunk * kStage, kStage, a.tokens, kLow, staged, a.low_weight, [&](int row, int column) {
      return load_eight(lines.at(row, shared_eight(column / 8)));
    });
  });
  put_products<MT>(a.work, block, chunk, tile, acc);
  if (a.index)
    matrix_tile<MT, kStage>(a.index_weight + blockIdx.x * 32 * kLow, kLow, 32, chunk * kStage, staged,
                            a.work + kIndexProducts<MT> + (chunk * kIndexTiles + blockIdx.x) * MT * 256);
  const unsigned long long all = ds41_meeting::arrive(a.meeting, kBlocks, index == 0);
  // The output parts: a query head each, a window row each and an index query each. A CTA has every kBlocks-th.
  const int heads = a.tokens * kHeads, windows = heads + a.tokens, parts = windows + (a.index ? a.tokens : 0);
  float* const x = reinterpret_cast<float*>(staged) + warp * kHalfGroup;
  float* const factors = reinterpret_cast<float*>(staged) + kPart;       // of the CTA's parts
  const int row = (index + (kHeads * kMaxTokens / kBlocks + 1) * kBlocks - heads) % kBlocks;      // the window row among its parts
  if (row < a.tokens) window_block(a, lines, row, warp, x);
  if (index >= heads && !a.index) return;
  const int nth = kSpread - 1 - warp, of = index + nth * kBlocks;      // the part whose factor the warp makes, the last for warp 0
  if (of < heads || (of >= windows && of < parts)) {
    const int token = of < heads ? of / kHeads : of - windows;
    await_lines(a, lines, token, lane);
    const float factor = rms_factor<kLow>(a.eps, [&](int i) { return load_eight(lines.at(token, shared_eight(i))); });
    if (lane == 0) factors[nth] = __fmul_rn(factor, a.low_scale);
  }
  ds41_meeting::await(a.meeting, all);
  if (index == 0 && threadIdx.x == 0) *a.call.state = lines.generation;      // every CTA has read the one before
  for (int part = index, i = 0; part < parts; part += kBlocks, ++i) {
    if (part < heads) query_block<MT>(a, part / kHeads, part % kHeads * kSpread + warp, factors[i], x);
    else if (part >= windows) index_block<MT>(a, part - windows, warp, factors[i]);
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

// One CTA per row, one warp per half group.
template <typename PAIR>
__global__ void __launch_bounds__(kThreads) pack_kernel(PackArgs a) {
  static_assert(kThreads / 32 == kWindow / kHalfGroup);
  __shared__ float x[kWindow];
  const int row = blockIdx.x, g = threadIdx.x / 32, lane = threadIdx.x & 31;
  float2 v = make_float2(0.f, 0.f);
  if (a.valid[row]) {
    const PAIR from = static_cast<const PAIR*>(a.values)[static_cast<int64_t>(row) * (kWindow / 2) + threadIdx.x];
    if constexpr (std::is_same_v<PAIR, __half2>) v = __half22float2(from);
    else v = from;
  }
  uint16_t codes;
  __half scale;
  if (const int errors = encode_window(x + g * kHalfGroup, lane, v, codes, scale)) fail(a.status, a.layer, errors);
  put_codes(a.out + static_cast<int64_t>(row) * kRowBytes, g, lane, codes, scale);
}

}  // namespace

cudaError_t pack_launch(const PackArgs& a, bool half, cudaStream_t stream) {
  if (half) pack_kernel<__half2><<<a.rows, kThreads, 0, stream>>>(a);
  else pack_kernel<float2><<<a.rows, kThreads, 0, stream>>>(a);
  return cudaGetLastError();
}

cudaError_t rope_launch(const RopeArgs& a, cudaStream_t stream) {
  constexpr int warps = kThreads / 32;
  rope_kernel<<<(2 * a.tokens + warps - 1) / warps, kThreads, 0, stream>>>(a);
  return cudaGetLastError();
}

cudaError_t launch(const Args& a, const ds41_dense::Segment& qa, const ds41_dense::Segment& kv,
                   const ds41_dense::Segment& wq_b, int mt, cudaStream_t stream, ds41_dense::Rows& outcome) {
  const dmvns::Seg low = planes_of(qa), values = planes_of(kv), planes = planes_of(wq_b);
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
