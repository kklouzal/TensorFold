// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1 router of up to 80 decode rows in one launch (SM70), ProviderOne-owned.
//
//   g = x gate^T, score = sqrt(softplus(g)), key = score + bias; the `picks` largest keys (equal keys: the lowest
//   expert id); weight = score / (sum of the picked scores + 1e-20) * scale; the picked ids through this group's map.
//
// The gate's 3.9 MB from DRAM take most of the time, so everything else hides behind them: one CTA per 48 experts x 512
// columns (80, one per SM); each of its warps keeps 8 experts x 256 columns in registers and multiplies all tokens with
// them on the tensor cores, 8 at a time, with no barrier. When all have stored their sums (ds41_meeting.cuh), a few CTAs route
// the tokens from the twenty column parts of each. The others do not wait for that and leave. The next launch of the other
// stream, the shared expert's first, has 72 CTAs of up to 32 rows, one an SM: with 8 SMs held here it starts as a whole.
//
// The gate is BF16; times 2^shift (ds41_gate.fp16_shift) it is exactly FP16, so every product is exact. The tensor cores'
// FP32 accumulation truncates (ds41_gate.cu), so a fresh accumulator takes 32 columns and those sums add up rounded, in a
// fixed tree: a token's routes do not depend on the tokens beside it. Torch-free: tensor checks, device guard and stream
// are ds41_route.cpp's.
#include "ds41_meeting.cuh"
#include "ds41_route_launch.h"

namespace ds41_route {
namespace {

constexpr int kLane = 64, kChunk = 32, kTile = 8;  // columns of a lane; of an accumulator; tokens per pass
constexpr int kWarps = kThreads / 32;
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

// The CTA's tokens (kTogether at most): t, t + step, ... A thread has an expert of each and counts those that come before it:
// among the 32 of its warp, then, if it is one of their first `picks`, among the 12 warps' first ones. The experts with fewer than
// `picks` before them are the picks, in the order of these counts. (The largest of 384, taken out `picks` times by one warp: 2 us.)
// tally: warp q's for token q, where its routes are counted, or null.
__device__ __forceinline__ void route(const Args& a, int t, int step, int64_t* tally) {
  __shared__ float score[kTogether][kExperts];
  constexpr int kFirst = kWarps * kMaxPicks;  // of a token: the warps' first ones, `picks` a warp
  static_assert(kThreads == kExperts && kTogether * kFirst <= kThreads && kTogether == 4, "a thread an expert, and one a candidate");
  __shared__ int first[kTogether][kFirst], keys[kTogether][kFirst];
  __shared__ int picked[kTogether][kMaxPicks];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int tokens = 0;
  float part[kTogether][kParts] = {};
#pragma unroll
  for (int q = 0; q < kTogether; ++q)
    if (t + q * step < a.tokens) {
      const float* const from = a.parts + int64_t(t + q * step) * kParts * kExperts + tid;
#pragma unroll
      for (int b = 0; b < kParts; ++b) part[q][b] = __ldcs(from + b * kExperts);
      tokens = q + 1;
    }
  const float bias = a.bias[tid];
#pragma unroll
  for (int q = 0; q < kTogether; ++q) {
    if (q >= tokens) break;
    float half[kParts / 2], sum[kParts / 4];
#pragma unroll
    for (int b = 0; b < kParts / 2; ++b) half[b] = __fadd_rn(part[q][b], part[q][b + kParts / 2]);
#pragma unroll
    for (int b = 0; b < kParts / 4; ++b) sum[b] = __fadd_rn(half[b], half[b + kParts / 4]);
    float g = sum[0];
#pragma unroll
    for (int b = 1; b < kParts / 4; ++b) g = __fadd_rn(g, sum[b]);
    g = __fmul_rn(g, a.drop);
    const float s = sqrtf(g > 20.f ? g : log1pf(exp_of(g)));
    score[q][tid] = s;
    const int key = order(__fadd_rn(s, bias));
    int least[5], rank = 0;  // what comes before it in the warp: larger keys, and equal ones of lower lanes. No key is INT_MIN.
#pragma unroll
    for (int bit = 0; bit < 5; ++bit) least[bit] = key - (lane >> bit & 1);
#pragma unroll
    for (int k = 1; k < 32; ++k) rank += __shfl_xor_sync(kAll, key, k) > least[k < 2 ? 0 : k < 4 ? 1 : k < 8 ? 2 : k < 16 ? 3 : 4];
    if (rank < a.picks) first[q][warp * a.picks + rank] = tid, keys[q][warp * a.picks + rank] = key;
  }
  __syncthreads();
  const int all = kWarps * a.picks, half = tokens == 1 ? 2 : tokens == 2 ? 1 : 0, share = 1 << half;  // threads a candidate
  const int q = (tid >> half) / kFirst, at = (tid >> half) % kFirst;
  const bool any = q < tokens && at < all;
  int rank = 0;
  if (any) {
    const int key = keys[q][at];
#pragma unroll 6
    for (int k = tid & (share - 1); k < all; k += share) rank += keys[q][k] > key - (k < at ? 1 : 0);
  }
#pragma unroll
  for (int k = 1; k < 4; k *= 2)
    if (k < share) rank += __shfl_xor_sync(kAll, rank, k);
  if (any && rank < a.picks) picked[q][rank] = first[q][at];
  __syncthreads();
  if (warp >= tokens || lane >= a.picks) return;
  float total = 0.f;
#pragma unroll
  for (int p = 0; p < kMaxPicks; ++p)
    if (p < a.picks) total = __fadd_rn(total, score[warp][picked[warp][p]]);
  const int id = picked[warp][lane], local = a.expert_to_local ? a.expert_to_local[id] : id - a.first;
  const bool mine = a.expert_to_local ? local >= 0 : local >= 0 && local < a.count;
  const int64_t to = int64_t(t + warp * step) * a.picks + lane;
  a.local[to] = mine ? local : 0;
  a.weights[to] = mine ? __fmul_rn(score[warp][id] / __fadd_rn(total, 1e-20f), a.scale) : 0.f;
  if (tally) atomicAdd(reinterpret_cast<unsigned long long*>(tally + id), 1ull);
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

__global__ __launch_bounds__(kThreads, 1) void router(Args a) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, block = blockIdx.x;
  const int columns = block / kExpertBlocks, experts = block % kExpertBlocks * kRowExperts + (warp >> 1) * 8;
  const int col = columns * kColumns + (warp & 1) * (kColumns / 2) + (lane >> 2 & 3) * 8;
  // The CTAs that route, and the token of this warp there. What counting its routes takes, a chain of loads, is asked for here.
  const int routers = max(kRouters, (a.tokens + kTogether - 1) / kTogether), token = block + warp * routers;
  const bool counts = a.counts && block < routers && warp < kTogether && token < a.tokens;
  int64_t phase = 0;
  int slot = 0;
  if (counts) {
    phase = *a.sample;
    if (a.slots) slot = a.requests ? a.requests[token] : token;
  }

  Row x = load_row(a, own(lane), col);
  uint32_t w[kLane / 2];  // the BF16 weights times 2^shift, which FP16 has exactly
  // Loaded and converted in halves: all 3.9 MB in flight at once displaced more of the layer's machine code
  // (ds41_meeting.cuh). The assembler sends out two of the eight loads and, when those are in, the other six.
  const uint4* const gate = reinterpret_cast<const uint4*>(a.gate + int64_t(experts + own(lane)) * kHidden + col);
#pragma unroll
  for (int wave = 0; wave < 2; ++wave) {
    uint4 g[kLane / 16];
#pragma unroll
    for (int i = 0; i < kLane / 16; ++i) g[i] = __ldcs(gate + 4 * (wave * (kLane / 16) + i));
#pragma unroll
    for (int i = 0; i < kLane / 4; ++i) {
      const uint32_t pair = word(g[i / 4], i % 4);
      const __half2 h = __floats2half2_rn(__fmul_rn(__uint_as_float(pair << 16), a.lift),
                                          __fmul_rn(__uint_as_float(pair & 0xffff0000u), a.lift));
      w[wave * (kLane / 4) + i] = *reinterpret_cast<const uint32_t*>(&h);
    }
    if (wave == 0 && counts && a.slots) slot = slot >= 0 ? a.slots[slot] : -1;
  }

  for (int first = 0; first < a.tokens; first += kTile) {
    Row next;
    if (first + kTile < a.tokens) next = load_row(a, first + kTile + own(lane), col);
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
    const int row = first + (right ? 2 : 0) + ((lane & 16) ? 4 : 0) + (lane & 1);
    const int expert = experts + (upper ? 4 : 0) + (lane & 2);
    if (row < a.tokens)
      __stcs(reinterpret_cast<float2*>(a.parts + (int64_t(row) * kParts + 2 * columns + (warp & 1)) * kExperts + expert),
             make_float2(two[0], two[1]));
    x = next;
  }
  const bool known = counts && (phase == 1 || phase == 2) && (!a.slots || (slot >= 0 && slot < a.scratch_slot));
  int64_t* const tally = known ? a.counts + (phase - 1) * a.count_stride : nullptr;
  const unsigned long long all = ds41_meeting::arrive(a.meeting, kBlocks, block == 0);
  if (block >= routers || block >= a.tokens) return;  // its SM is the shared expert's, which the routed ones wait for
  ds41_meeting::await(a.meeting, all);
  route(a, block, routers, tally);
}

}  // namespace

cudaError_t launch(const Args& a, cudaStream_t stream) {
  router<<<kBlocks, kThreads, 0, stream>>>(a);
  return cudaGetLastError();
}

}  // namespace ds41_route
