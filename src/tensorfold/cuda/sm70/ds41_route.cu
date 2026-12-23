// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1 router of up to 80 decode rows in one launch (SM70), TensorFold-owned.
//
//   g = x gate^T, score = sqrt(softplus(g)), key = score + bias; the `picks` largest keys (equal keys: the lowest
//   expert id); weight = score / (sum of the picked scores + 1e-20) * scale; the picked ids through this group's map.
//
// The gate's 3.9 MB from DRAM take most of the time, so everything else hides behind them: one CTA per 48 experts x 512
// columns (80, one per SM); each of its warps keeps 8 experts x 256 columns in registers and multiplies all tokens with
// them on the tensor cores, 8 at a time, with no barrier. The CTAs then meet (ds41_meeting.cuh) and CTA t routes token t
// from the twenty column parts' sums.
//
// The gate is BF16; times 2^shift (ds41_gate.fp16_shift) it is exactly FP16, so every product is exact. The tensor cores'
// FP32 accumulation truncates (ds41_gate.cu), so a fresh accumulator takes 32 columns and those sums add up rounded, in a
// fixed tree: a token's routes do not depend on the tokens beside it. Torch-free: tensor checks, device guard and stream
// are ds41_route.cpp's.
//
// With a SharedPart the launch computes the shared expert beside the routes, while they leave DRAM and most CTAs idle: its Q5_K
// planes (ds41_dense.cu; FP32 sums along fixed trees) come into registers behind the gate. The later half of the CTAs
// multiply a chunk of the columns with nine of gate and up's 18 tiles each, meet, and add the products up to the hidden
// values; the earlier half, which route up to 40 tokens before that, then make the rows, four of down's 160 tiles each.
#include "ds41_meeting.cuh"
#include "ds41_route_launch.h"
#include "ds41_row_ops.cuh"

namespace ds41_route {
namespace {

constexpr int kLane = 64, kChunk = 32, kTile = 8;  // columns of a lane; of an accumulator; tokens per pass
static_assert(kThreads / 32 * 4 * 8 * kLane == kRowExperts * kColumns, "the warps cover the CTA's experts and columns");
static_assert(kParts == 2 * kColumnBlocks && kParts % 4 == 0, "a part per half of a CTA's columns");
constexpr uint32_t kAll = 0xffffffffu;

__device__ __forceinline__ uint32_t word(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

__device__ __forceinline__ float exp_of(float x) {
  float y;
  asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(__fmul_rn(x, 1.4426950408889634f)));
  return y;
}

// The order-preserving integer of a key (-0 as +0): NaN keys keep a place in the order, so every token gets `picks`
// distinct experts whatever its logits.
__device__ __forceinline__ int order(float key) {
  const int b = __float_as_int(__fadd_rn(key, 0.f));
  return b < 0 ? b ^ 0x7fffffff : b;
}

constexpr int kTaken = INT32_MIN;

// Token t's largest keys, by one warp.
__device__ __forceinline__ void pick(const Args& a, int t, int phase, const float* score, const int* keys, const int* place) {
  const int lane = threadIdx.x & 31;
  int key[kExperts / 32], picked[kMaxPicks];
#pragma unroll
  for (int j = 0; j < kExperts / 32; ++j) key[j] = keys[32 * j + lane];
#pragma unroll
  for (int p = 0; p < kMaxPicks; ++p) {
    if (p >= a.picks) break;
    int best = key[0], at = 0;
#pragma unroll
    for (int j = 1; j < kExperts / 32; ++j)
      if (key[j] > best) best = key[j], at = j;
    int top = best;
#pragma unroll
    for (int step = 16; step; step >>= 1) top = max(top, __shfl_xor_sync(kAll, top, step));
    int id = kExperts;
    for (uint32_t tied = __ballot_sync(kAll, best == top); tied; tied &= tied - 1)
      id = min(id, __shfl_sync(kAll, 32 * at + lane, __ffs(tied) - 1));
    picked[p] = id;
#pragma unroll
    for (int j = 0; j < kExperts / 32; ++j)
      if (32 * j + lane == id) key[j] = kTaken;
  }
  float total = 0.f;
#pragma unroll
  for (int p = 0; p < kMaxPicks; ++p)
    if (p < a.picks) total = __fadd_rn(total, score[picked[p]]);
  if (lane >= a.picks) return;
  int id = 0;
#pragma unroll
  for (int p = 0; p < kMaxPicks; ++p)
    if (p == lane) id = picked[p];
  const int local = place[id];
  const bool mine = local >= 0;
  const int64_t at = int64_t(t) * a.picks + lane;
  a.local[at] = mine ? local : 0;
  a.weights[at] = mine ? __fmul_rn(score[id] / __fadd_rn(total, 1e-20f), a.scale) : 0.f;
  if (phase)
    atomicAdd(reinterpret_cast<unsigned long long*>(a.counts + (phase - 1) * a.count_stride + id), 1ull);
}

// The phase, 1 or 2, in which token t's routes count, or 0. These loads follow from each other and need no route.
__device__ __forceinline__ int phase_of(const Args& a, int t) {
  if (!a.counts) return 0;
  const int64_t phase = *a.sample;
  if (a.slots) {
    const int request = a.requests ? a.requests[t] : t, slot = request >= 0 ? a.slots[request] : -1;
    if (slot < 0 || slot >= a.scratch_slot) return 0;
  }
  return phase == 1 || phase == 2 ? static_cast<int>(phase) : 0;
}

__device__ __forceinline__ void route(const Args& a, int t, int phase) {
  __shared__ float score[kExperts];
  __shared__ int keys[kExperts], place[kExperts];  // place: this group's number of the expert, or negative
  const int tid = threadIdx.x;
#pragma unroll
  for (int e = tid; e < kExperts; e += kThreads) {
    const float* from = a.parts + int64_t(t) * kParts * kExperts + e;
    float part[kParts];
#pragma unroll
    for (int b = 0; b < kParts; ++b) part[b] = __ldcs(from + b * kExperts);
    const float bias = a.bias[e];
    const int local = a.expert_to_local ? a.expert_to_local[e] : e - a.first;
#pragma unroll
    for (int b = 0; b < kParts / 2; ++b) part[b] = __fadd_rn(part[b], part[b + kParts / 2]);
#pragma unroll
    for (int b = 0; b < kParts / 4; ++b) part[b] = __fadd_rn(part[b], part[b + kParts / 4]);
    float g = part[0];
#pragma unroll
    for (int b = 1; b < kParts / 4; ++b) g = __fadd_rn(g, part[b]);
    g = __fmul_rn(g, a.drop);
    const float s = sqrtf(g > 20.f ? g : log1pf(exp_of(g)));
    score[e] = s;
    keys[e] = order(__fadd_rn(s, bias));
    place[e] = a.expert_to_local || local < a.count ? local : -1;
  }
  __syncthreads();
  if (tid < 32) pick(a, t, phase, score, keys, place);
  __syncthreads();  // before another token's scores
}

// mma.m8n8k4: four 8 x 8 x 4 products per warp, one per group of lanes (lane >> 2 & 3). Lane l gives row own(l) of both
// factors (a token's four columns, an expert's) and gets eight sums, d[e]: token (e & 2) | (l & 16 ? 4 : 0) | (l & 1),
// expert (e & 5) | (l & 2) of the eight.
__device__ __forceinline__ int own(int lane) { return (lane & 3) + ((lane & 16) ? 4 : 0); }
__device__ __forceinline__ void mma(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9}, {%10, %11}, {%0, %1, %2, %3, %4, %5, %6, %7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

struct Row {  // a lane's columns of a token: 8 of every 32 from ``col`` on, so that each load of a warp takes whole sectors
  uint4 v[kLane / 8];
};
__device__ __forceinline__ Row load_row(const Args& a, int token, int col) {
  Row x;
#pragma unroll
  for (int i = 0; i < kLane / 8; ++i)
    x.v[i] = token < a.tokens ? *reinterpret_cast<const uint4*>(a.x + int64_t(token) * kHidden + col + 32 * i)
                              : make_uint4(0, 0, 0, 0);
  return x;
}

// The sums of token tile `first` with the warp's experts and columns, into `parts`.
__device__ __forceinline__ void multiply(const Args& a, const Row& x, const uint32_t (&w)[kLane / 2], int first, int experts,
                                         int columns) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  float sum[kTile];
#pragma unroll
  for (int chunk = 0; chunk < kLane / kChunk; ++chunk) {
    float d[8] = {};
#pragma unroll
    for (int i = chunk * (kChunk / 2); i < (chunk + 1) * (kChunk / 2); i += 2)
      mma(d, word(x.v[i / 4], i % 4), word(x.v[i / 4], i % 4 + 1), w[i], w[i + 1]);
#pragma unroll
    for (int e = 0; e < 8; ++e) sum[e] = chunk ? __fadd_rn(sum[e], d[e]) : d[e];
  }
  // Over the four groups of lanes: bit 2 of the lane keeps sums 4 .. 7 or 0 .. 3, bit 3 of those the pair 2 or 0.
  const bool upper = lane & 4, right = lane & 8;
  float half[4], two[2];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    half[i] = __fadd_rn(upper ? sum[i + 4] : sum[i], __shfl_xor_sync(kAll, upper ? sum[i] : sum[i + 4], 4));
#pragma unroll
  for (int i = 0; i < 2; ++i)
    two[i] = __fadd_rn(right ? half[i + 2] : half[i], __shfl_xor_sync(kAll, right ? half[i] : half[i + 2], 8));
  const int token = first + (right ? 2 : 0) + ((lane & 16) ? 4 : 0) + (lane & 1);
  const int expert = experts + (upper ? 4 : 0) + (lane & 2);
  if (token < a.tokens)
    __stcs(reinterpret_cast<float2*>(a.parts + (int64_t(token) * kParts + 2 * columns + (warp & 1)) * kExperts + expert),
           make_float2(two[0], two[1]));
}

// ---- the shared expert (SharedPart)
struct SharedKernel {  // its launch's copy
  dmvns::Seg gate, up, down;
  float* products;
  __half* hidden;
  uint64_t* meetings;
};
constexpr int kInnerSteps = kInner / 32, kInnerGroups = (kInnerSteps + 3) / 4;  // down's columns by 32 and dmv13's K-groups of 128
constexpr int kInnerWarps = kGateTiles, kDownWarps = kDownTiles / kInnerBlocks;  // of a CTA of either half
static_assert(2 * kChunks == kBlocks - kInnerBlocks && kInnerWarps < kThreads / 32 && kDownWarps * kInnerBlocks == kDownTiles);
constexpr int kStagedMost = kInner / 8;                                          // of 16 bytes a token: x's chunk or hidden
using Planes = dmvns::Ld<ds41_dense::kQ5K>;
struct Held {  // a warp's tile: 256 of gate's or up's columns or down's 288
  Planes group[kInnerGroups];
};

// COUNT words a token, of up to 8 tokens (SINGLE) or all, on their way from global to shared memory.
template <int COUNT, bool SINGLE>
struct Staging {
  static constexpr int rounds = ((SINGLE ? kTile : kSharedTokens) * COUNT + kThreads - 1) / kThreads;
  uint4 v[rounds];
  __device__ __forceinline__ void fetch(const uint4* from, int stride, int tokens) {
#pragma unroll
    for (int r = 0; r < rounds; ++r) {
      const int i = r * kThreads + threadIdx.x;
      if (i < tokens * COUNT) v[r] = from[static_cast<int64_t>(i / COUNT) * stride + i % COUNT];
    }
  }
  __device__ __forceinline__ void put(uint4* staged, int tokens) const {
#pragma unroll
    for (int r = 0; r < rounds; ++r)
      if (r * kThreads + int(threadIdx.x) < tokens * COUNT) staged[r * kThreads + threadIdx.x] = v[r];
  }
};

// v, as a value of which the compiler knows nothing: it keeps one copy of the code behind a condition on it, where it would
// make one for each outcome (a launch's machine code is slow to come back into the caches: ds41_meeting.cuh).
__device__ __forceinline__ int opaque(int v) {
  int same;
  asm volatile("mov.b32 %0, %1;" : "=r"(same) : "r"(v));
  return same;
}

__device__ __forceinline__ uint4 pick(bool first, const uint4& a, const uint4& b) {
  return make_uint4(first ? a.x : b.x, first ? a.y : b.y, first ? a.z : b.z, first ? a.w : b.w);
}

// This warp's tile, if it has one: number `tile` of gate, up or down, with `chunk` of the first two's columns. Warp 0 has
// none: it arrives at the meetings for its CTA, and a release waits for the loads that its warp still has under way.
struct Task {
  bool inner, some;
  int tile, chunk;
};
__device__ __forceinline__ Task task_of(int block, int warp) {
  const int own = warp - 1;
  if (block < kInnerBlocks) return {false, own >= 0 && own < kDownWarps, block * kDownWarps + own, 0};
  return {true, own >= 0 && own < kInnerWarps, (block & 1) * kInnerWarps + own, (block - kInnerBlocks) >> 1};  // gate's, up's
}

__device__ __forceinline__ void hold(Held& held, const SharedKernel& s, const Task& task) {
  const bool low = task.tile < kGateTiles;
  dmvns::Seg from{};
  from.codes = !task.inner ? s.down.codes : low ? s.gate.codes : s.up.codes;
  from.high = !task.inner ? s.down.high : low ? s.gate.high : s.up.high;
  from.scale = !task.inner ? s.down.scale : low ? s.gate.scale : s.up.scale;
  const int tile = task.inner && !low ? task.tile - kGateTiles : task.tile, groups = task.inner ? kHidden / 128 : kInnerGroups;
#pragma unroll
  for (int g = 0; g < kInnerGroups; ++g)
    if (g < 2 || !task.inner)
      dmvns::load<ds41_dense::kQ5K>(held.group[g], from, tile, 2 * task.chunk + g, 0, groups, threadIdx.x & 31);
}

// The held tile's products with every token's staged words, N row tiles at a time: gate's and up's into s.products, down's,
// which are whole sums, into the rows.
template <int N>
__device__ __forceinline__ void shared_products(const Args& a, const SharedKernel& s, Held& held, const Task& task,
                                                const uint4* staged) {
  const int lane = threadIdx.x & 31, words = task.inner ? kChunkColumns / 8 : kInner / 8;
  const int groups = task.inner ? 2 : kInnerGroups;  // the columns past the words count as zero
  const int place = task.tile < kGateTiles ? task.tile : kUpTile0 + task.tile - kGateTiles;
  float4* const to = reinterpret_cast<float4*>(
      s.products + (static_cast<int64_t>(task.chunk) * kProductTiles + place) * (kSharedTokens / 8) * 256) + 2 * lane;
#pragma unroll 1
  for (int first = 0; 8 * first < a.tokens; first += N) {
    float acc[N][8] = {};
#pragma unroll 1
    for (int g = 0; g < groups; ++g) {
#pragma unroll
      for (int step = 0; step < 4; ++step) {
        const int column = g * 16 + step * 4;  // in words of 8
        const int tokens = column < words ? a.tokens : 0;
        uint32_t w[16];
        dmvns::decode<ds41_dense::kQ5K>(held.group[0], step, w, nullptr);
#pragma unroll
        for (int n = 0; n < N; ++n) {
          const int token = 8 * (first + n) + ds41_rows::tile_token(lane);
#pragma unroll
          for (int j = 0; j < 4; ++j)
            ds41_rows::add_columns(acc[n], token < tokens ? staged[token * words + column + j] : make_uint4(0u, 0u, 0u, 0u),
                                   make_uint4(w[4 * j], w[4 * j + 1], w[4 * j + 2], w[4 * j + 3]));
        }
      }
      const Planes done = held.group[0];  // round in circles of `groups`: every pass starts with the first
      held.group[0] = held.group[1];
      for (int c = 0; c < 4; ++c) held.group[1].c[c][0] = pick(task.inner, done.c[c][0], held.group[2].c[c][0]);
      held.group[1].sc = pick(task.inner, done.sc, held.group[2].sc);
      held.group[1].hi[0] = pick(task.inner, done.hi[0], held.group[2].hi[0]);
      held.group[2] = done;
    }
#pragma unroll
    for (int n = 0; n < N; ++n) {
      if (opaque(task.inner)) {
        __stcs(to + (first + n) * 64, make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]));
        __stcs(to + (first + n) * 64 + 1, make_float4(acc[n][4], acc[n][5], acc[n][6], acc[n][7]));
      } else {
#pragma unroll
        for (int i = 0; i < 8; i += 2)
          ds41_dense::write_pair(s.down, first + n, task.tile, lane * 8 + i, make_float2(acc[n][i], acc[n][i + 1]), a.tokens, false);
      }
    }
  }
}

// 64 hidden values of a token, by each warp of the inner CTAs.
__device__ __forceinline__ void hidden_values(const Args& a, const SharedKernel& s) {
  constexpr int pieces = (kInner + 63) / 64;
  static_assert(kSharedTokens * pieces <= (kBlocks - kInnerBlocks) * (kThreads / 32), "a warp makes 64 hidden values at most");
  const int task = blockIdx.x - kInnerBlocks + (threadIdx.x >> 5) * (kBlocks - kInnerBlocks);
  const int token = task / pieces, b = task % pieces, column = 64 * b + 2 * (threadIdx.x & 31);
  if (token >= a.tokens || column >= kInner) return;
  float2 v[2];  // gate, up
#pragma unroll
  for (int k = 0; k < 2; ++k)
    v[k] = ds41_rows::sum_products<kSharedTokens / 8, kChunks, kProductTiles>(s.products, token, k * (kUpTile0 / 2) + b);
  const auto swiglu = [](float gate, float up) {  // onecat_ds41.cu's
    gate = fminf(gate, 10.f);
    return __fmul_rn(__fdiv_rn(gate, __fadd_rn(1.f, expf(-gate))), fmaxf(fminf(up, 10.f), -10.f));
  };
  *reinterpret_cast<__half2*>(s.hidden + token * kInner + column) = __floats2half2_rn(swiglu(v[0].x, v[1].x), swiglu(v[0].y, v[1].y));
}

// SINGLE: up to 8 tokens.
template <bool SINGLE>
__global__ __launch_bounds__(kThreads, 1) void router(Args a, SharedKernel s) {
  __shared__ uint4 staged[kSharedTokens * kStagedMost];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, block = blockIdx.x;
  const int columns = block / kExpertBlocks, experts = block % kExpertBlocks * kRowExperts + (warp >> 1) * 8;
  const int col = columns * kColumns + (warp & 1) * (kColumns / 2) + (lane >> 2 & 3) * 8;

  const bool both = s.down.out, inner = block >= kInnerBlocks;
  Row x = load_row(a, own(lane), col);
  Staging<kChunkColumns / 8, SINGLE> chunk;
  if (both && inner)
    chunk.fetch(reinterpret_cast<const uint4*>(a.x + ((block - kInnerBlocks) >> 1) * kChunkColumns), kHidden / 8, a.tokens);
  uint32_t w[kLane / 2];  // the BF16 weights times 2^shift, which FP16 has exactly
  // Loaded and converted in halves: all 3.9 MB in flight at once displaced more of the layer's machine code
  // (ds41_meeting.cuh). The assembler sends out two of the eight loads and, when those are in, the other six.
  const uint4* const gate = reinterpret_cast<const uint4*>(a.gate + int64_t(experts + own(lane)) * kHidden + col);
#pragma unroll
  for (int wave = 0; wave < 2; ++wave) {
    uint4 g[kLane / 16];
#pragma unroll
    for (int i = 0; i < kLane / 16; ++i) g[i] = __ldcs(gate + 4 * (wave * (kLane / 16) + i));
    if (wave == 0 && both && inner) chunk.put(staged, a.tokens);  // a store waits for its load: after the gate's have left
#pragma unroll
    for (int i = 0; i < kLane / 4; ++i) {
      const uint32_t pair = word(g[i / 4], i % 4);
      const __half2 h = __floats2half2_rn(__fmul_rn(__uint_as_float(pair << 16), a.lift),
                                          __fmul_rn(__uint_as_float(pair & 0xffff0000u), a.lift));
      w[wave * (kLane / 4) + i] = *reinterpret_cast<const uint32_t*>(&h);
    }
  }

  int first = 0;
  if constexpr (!SINGLE)
#pragma unroll 1
    for (; first + kTile < a.tokens; first += kTile) {
      const Row next = load_row(a, first + kTile + own(lane), col);
      multiply(a, x, w, first, experts, columns);
      x = next;
    }
  const Task task = task_of(block, warp);
  Held held;  // from here on, where the registers of a next tile are free
  if (both && task.some) hold(held, s, task);
  multiply(a, x, w, first, experts, columns);

  const unsigned long long parts = ds41_meeting::arrive(a.meeting, kBlocks, block == 0);
  if (!both || !inner) {
    unsigned long long hidden = 0;
    if (both) hidden = ds41_meeting::arrive(s.meetings + 1, kBlocks, block == 0);
#pragma unroll 1
    for (int t = block; t < a.tokens; t += both ? kInnerBlocks : kBlocks) {
      const int phase = phase_of(a, t);
      if (t == block) ds41_meeting::await(a.meeting, parts);
      route(a, t, phase);
    }
    if (!both) return;
    ds41_meeting::await(s.meetings + 1, hidden);  // for every inner CTA
    Staging<kInner / 8, SINGLE> values;
    values.fetch(reinterpret_cast<const uint4*>(s.hidden), kInner / 8, a.tokens);
    values.put(staged, a.tokens);
    __syncthreads();
  }
  if (opaque(task.some)) shared_products<SINGLE ? 1 : 2>(a, s, held, task, staged);
  if (opaque(!inner)) return;
  ds41_meeting::meet(s.meetings, kBlocks - kInnerBlocks, block == kInnerBlocks);
  hidden_values(a, s);
  ds41_meeting::arrive(s.meetings + 1, kBlocks, false);
}

dmvns::Seg planes_of(const ds41_dense::Segment& from) {
  dmvns::Seg to{};
  to.codes = static_cast<const uint4*>(from.codes);
  to.high = static_cast<const uint4*>(from.high);
  to.scale = static_cast<const uint4*>(from.scale);
  to.out = static_cast<__half*>(from.out);
  to.out_ld = from.out_ld;
  to.n = from.n;
  to.fmt = from.fmt;
  return to;
}

}  // namespace

cudaError_t launch(const Args& a, const SharedPart& shared, cudaStream_t stream) {
  const SharedKernel s{planes_of(shared.gate), planes_of(shared.up), planes_of(shared.down), shared.products, shared.hidden,
                       shared.meetings};
  if (a.tokens <= kTile) router<true><<<kBlocks, kThreads, 0, stream>>>(a, s);
  else router<false><<<kBlocks, kThreads, 0, stream>>>(a, s);
  return cudaGetLastError();
}

}  // namespace ds41_route
