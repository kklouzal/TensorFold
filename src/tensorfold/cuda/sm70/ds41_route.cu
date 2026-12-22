// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1 router of up to 64 decode rows in one launch (SM70), TensorFold-owned.
//
//   g = x gate^T, score = sqrt(softplus(g)), key = score + bias; the `picks` largest keys (equal keys: the lowest
//   expert id); weight = score / (sum of the picked scores + 1e-20) * scale; the picked ids through this group's map.
//
// One CTA per 48 experts x 512 columns (80, one per SM): each warp keeps its six experts' coefficients in registers
// for every token, a lane multiplies 16 columns, and the lanes' sums of 8 tokens scatter over the warp as they add up.
// The CTAs then meet (ds41_meeting.cuh) and CTA t routes token t from the ten column blocks' sums.
//
// Every sum is a fixed tree over columns (fused multiply-adds inside a lane), so a token's routes do not depend on the
// tokens beside it. Torch-free: tensor checks, device guard and stream are ds41_route.cpp's.
#include "ds41_meeting.cuh"
#include "ds41_route_launch.h"

namespace ds41_route {
namespace {

constexpr int kWarps = kThreads / 32, kMine = kRowExperts / kWarps;  // experts a warp multiplies
constexpr int kLane = kColumns / 32, kTile = 8;                       // columns a lane multiplies; tokens per pass
constexpr uint32_t kAll = 0xffffffffu;

__device__ __forceinline__ uint32_t word(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

// Lane sums of 8 tokens to warp sums, token (lane >> 2, its bits reversed) in lanes 4 k .. 4 k + 3: the tree of lane
// offsets 16, 8, 4, 2, 1 for every token.
__device__ __forceinline__ float scatter_sum(float (&v)[kTile], int lane) {
#pragma unroll
  for (int n = kTile / 2, bit = 16; n; n >>= 1, bit >>= 1) {
    const bool high = lane & bit;
#pragma unroll
    for (int i = 0; i < n; ++i) {
      const float keep = high ? v[i + n] : v[i], send = high ? v[i] : v[i + n];
      v[i] = __fadd_rn(keep, __shfl_xor_sync(kAll, send, bit));
    }
  }
  v[0] = __fadd_rn(v[0], __shfl_xor_sync(kAll, v[0], 2));
  return __fadd_rn(v[0], __shfl_xor_sync(kAll, v[0], 1));
}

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

__device__ __forceinline__ void route(const Args& a, int t) {
  __shared__ float score[kExperts];
  __shared__ int keys[kExperts];
  const int tid = threadIdx.x, lane = tid & 31;
#pragma unroll
  for (int e = tid; e < kExperts; e += kThreads) {
    const float* from = a.parts + int64_t(t) * kColumnBlocks * kExperts + e;
    float part[kColumnBlocks];
#pragma unroll
    for (int b = 0; b < kColumnBlocks; ++b) part[b] = __ldcg(from + b * kExperts);
    const float bias = a.bias[e];
    float g = part[0];
#pragma unroll
    for (int b = 1; b < kColumnBlocks; ++b) g = __fadd_rn(g, part[b]);
    const float s = sqrtf(g > 20.f ? g : log1pf(exp_of(g)));
    score[e] = s;
    keys[e] = order(__fadd_rn(s, bias));
  }
  __syncthreads();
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

__global__ __launch_bounds__(kThreads, 1) void router(Args a) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, block = blockIdx.x;
  const int columns = block / kExpertBlocks, expert = block % kExpertBlocks * kRowExperts + warp * kMine;
  const int col = columns * kColumns + lane * kLane;
  uint4 w[kMine][kLane / 8];
#pragma unroll
  for (int e = 0; e < kMine; ++e)
#pragma unroll
    for (int i = 0; i < kLane / 8; ++i)
      w[e][i] = *reinterpret_cast<const uint4*>(a.gate + int64_t(expert + e) * kHidden + col + 8 * i);

  // Warps start at different passes, so one's wait for its tokens overlaps another's arithmetic.
  const int passes = (a.tokens + kTile - 1) / kTile;
  for (int step = 0; step < passes; ++step) {
    const int first = (step + warp) % passes * kTile, count = min(kTile, a.tokens - first);
    float x[kTile][kLane];
#pragma unroll
    for (int k = 0; k < kTile; ++k) {
      if (k >= count) break;
      uint4 v[kLane / 8];
#pragma unroll
      for (int i = 0; i < kLane / 8; ++i)
        v[i] = *reinterpret_cast<const uint4*>(a.x + int64_t(first + k) * kHidden + col + 8 * i);
#pragma unroll
      for (int i = 0; i < kLane; ++i) {
        const uint32_t pair = word(v[i / 8], i % 8 / 2);
        x[k][i] = __half2float(__ushort_as_half(static_cast<unsigned short>(i & 1 ? pair >> 16 : pair)));
      }
    }
    float sums[kMine];
#pragma unroll
    for (int e = 0; e < kMine; ++e) {
      float acc[kTile] = {};
#pragma unroll
      for (int i = 0; i < kLane; ++i) {
        const uint32_t pair = word(w[e][i / 8], i % 8 / 2);
        const float c = __uint_as_float(i & 1 ? pair & 0xffff0000u : pair << 16);
#pragma unroll
        for (int k = 0; k < kTile; ++k)
          if (k < count) acc[k] = __fmaf_rn(x[k][i], c, acc[k]);
      }
      sums[e] = scatter_sum(acc, lane);
    }
    const int k = (lane >> 4 & 1) * 4 + (lane >> 3 & 1) * 2 + (lane >> 2 & 1);
    if ((lane & 3) == 0 && k < count) {
      float2* to = reinterpret_cast<float2*>(a.parts + (int64_t(first + k) * kColumnBlocks + columns) * kExperts + expert);
#pragma unroll
      for (int e = 0; e < kMine; e += 2) to[e / 2] = make_float2(sums[e], sums[e + 1]);
    }
  }
  ds41_meeting::meet(a.meeting, kBlocks);
  if (block < a.tokens) route(a, block);
}

static_assert(kMine == 6 && kLane == 16 && kMaxTokens <= kBlocks, "a warp's experts, a lane's columns, a token's CTA");

}  // namespace

cudaError_t launch(const Args& a, cudaStream_t stream) {
  router<<<kBlocks, kThreads, 0, stream>>>(a);
  return cudaGetLastError();
}

}  // namespace ds41_route
