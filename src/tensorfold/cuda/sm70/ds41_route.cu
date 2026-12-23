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
#include "ds41_meeting.cuh"
#include "tick_log.cuh"
#include "ds41_route_launch.h"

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

__device__ __forceinline__ void route(const Args& a, int t, Log& log) {
  __shared__ float score[kExperts];
  __shared__ int keys[kExperts];
  const int tid = threadIdx.x, lane = tid & 31;
#pragma unroll
  for (int e = tid; e < kExperts; e += kThreads) {
    const float* from = a.parts + int64_t(t) * kParts * kExperts + e;
    float part[kParts];
#pragma unroll
    for (int b = 0; b < kParts; ++b) part[b] = __ldcs(from + b * kExperts);
    const float bias = a.bias[e];
#pragma unroll
    for (int n = kParts / 2; n >= kParts / 4; n /= 2)
#pragma unroll
      for (int b = 0; b < n; ++b) part[b] = __fadd_rn(part[b], part[b + n]);
    float g = part[0];
#pragma unroll
    for (int b = 1; b < kParts / 4; ++b) g = __fadd_rn(g, part[b]);
    g = __fmul_rn(g, a.drop);
    const float s = sqrtf(g > 20.f ? g : log1pf(exp_of(g)));
    score[e] = s;
    keys[e] = order(__fadd_rn(s, bias));
  }
  __syncthreads();
  log.add(5);
  if (tid >= 32) return;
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
  __syncwarp(); log.add(6);
  float total = 0.f;
#pragma unroll
  for (int p = 0; p < kMaxPicks; ++p)
    if (p < a.picks) total = __fadd_rn(total, score[picked[p]]);
  if (lane >= a.picks) return;
  int id = 0;
#pragma unroll
  for (int p = 0; p < kMaxPicks; ++p)
    if (p == lane) id = picked[p];
  const int local = a.expert_to_local ? a.expert_to_local[id] : id - a.first;
  const bool mine = a.expert_to_local ? local >= 0 : local >= 0 && local < a.count;
  const int64_t at = int64_t(t) * a.picks + lane;
  a.local[at] = mine ? local : 0;
  a.weights[at] = mine ? __fmul_rn(score[id] / __fadd_rn(total, 1e-20f), a.scale) : 0.f;
  if (!a.counts) return;
  const int64_t phase = *a.sample;
  if (phase != 1 && phase != 2) return;
  if (a.slots) {
    const int request = a.requests ? a.requests[t] : t, slot = request >= 0 ? a.slots[request] : -1;
    if (slot < 0 || slot >= a.scratch_slot) return;
  }
  atomicAdd(reinterpret_cast<unsigned long long*>(a.counts + (phase - 1) * a.count_stride + id), 1ull);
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
  Log log = log_of(); log.add(1);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, block = blockIdx.x;
  const int columns = block / kExpertBlocks, experts = block % kExpertBlocks * kRowExperts + (warp >> 1) * 8;
  const int col = columns * kColumns + (warp & 1) * (kColumns / 2) + (lane >> 2 & 3) * 8;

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
  }

  __syncwarp(); log.add(2);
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
    const int token = first + (right ? 2 : 0) + ((lane & 16) ? 4 : 0) + (lane & 1);
    const int expert = experts + (upper ? 4 : 0) + (lane & 2);
    if (token < a.tokens)
      __stcs(reinterpret_cast<float2*>(a.parts + (int64_t(token) * kParts + 2 * columns + (warp & 1)) * kExperts + expert),
             make_float2(two[0], two[1]));
    x = next;
  }
  __syncwarp(); log.add(3);
  ds41_meeting::meet(a.meeting);
  log.add(4);
  if (block < a.tokens) route(a, block, log);
  __syncwarp(); log.add(9);
}

}  // namespace

cudaError_t launch(const Args& a, cudaStream_t stream) {
  router<<<kBlocks, kThreads, 0, stream>>>(a);
  return cudaGetLastError();
}

}  // namespace ds41_route
TICKS(ds41_route)
