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
#include "ds41_route_launch.h"
#include "ds41_routes.cuh"

namespace ds41_route {
namespace {

using ds41_routes::mma;
using ds41_routes::own;

constexpr int kLane = 64, kChunk = 32, kTile = 8;  // columns of a lane; of an accumulator; tokens per pass
static_assert(kThreads / 32 * 4 * 8 * kLane == kRowExperts * kColumns, "the warps cover the CTA's experts and columns");
static_assert(kParts == 2 * kColumnBlocks && kParts % 4 == 0, "a part per half of a CTA's columns");
constexpr uint32_t kAll = 0xffffffffu;

__device__ __forceinline__ uint32_t word(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

// Token t from the column parts' sums.
__device__ __forceinline__ void route_token(const Args& a, int t) {
  __shared__ float score[kExperts];
  __shared__ int keys[kExperts];
  ds41_routes::route<kThreads>(a.routes, t, score, keys, [&](int e) {
    const float* from = a.routes.parts + int64_t(t) * kParts * kExperts + e;
    float part[kParts];
#pragma unroll
    for (int b = 0; b < kParts; ++b) part[b] = __ldcs(from + b * kExperts);
    float quarter[kParts / 4];  // written out: with a loop over the halvings the array went to the stack
#pragma unroll
    for (int b = 0; b < kParts / 4; ++b)
      quarter[b] = __fadd_rn(__fadd_rn(part[b], part[b + kParts / 2]), __fadd_rn(part[b + kParts / 4], part[b + 3 * kParts / 4]));
    float g = quarter[0];
#pragma unroll
    for (int b = 1; b < kParts / 4; ++b) g = __fadd_rn(g, quarter[b]);
    return __fmul_rn(g, a.routes.drop);
  });
}

struct Row {  // a lane's columns of a token: 8 of every 32 from ``col`` on, so that each load of a warp takes whole sectors
  uint4 v[kLane / 8];
};
__device__ __forceinline__ Row load_row(const Args& a, int token, int col) {
  Row x;
#pragma unroll
  for (int i = 0; i < kLane / 8; ++i)
    x.v[i] = token < a.routes.tokens ? *reinterpret_cast<const uint4*>(a.x + int64_t(token) * kHidden + col + 32 * i)
                              : make_uint4(0, 0, 0, 0);
  return x;
}

__global__ __launch_bounds__(kThreads, 1) void router(Args a) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, block = blockIdx.x;
  const int columns = block / kExpertBlocks, experts = block % kExpertBlocks * kRowExperts + (warp >> 1) * 8;
  const int col = columns * kColumns + (warp & 1) * (kColumns / 2) + (lane >> 2 & 3) * 8;

  Row x = load_row(a, own(lane), col);
  uint32_t w[kLane / 2];  // the BF16 weights times 2^shift, which FP16 has exactly
  // Loaded and converted in halves: all 3.9 MB in flight at once displaced more of the layer's machine code
  // (ds41_meeting.cuh). The assembler sends out two of the eight loads and, when those are in, the other six.
  const uint4* const gate = reinterpret_cast<const uint4*>(a.routes.gate + int64_t(experts + own(lane)) * kHidden + col);
#pragma unroll
  for (int wave = 0; wave < 2; ++wave) {
    uint4 g[kLane / 16];
#pragma unroll
    for (int i = 0; i < kLane / 16; ++i) g[i] = __ldcs(gate + 4 * (wave * (kLane / 16) + i));
#pragma unroll
    for (int i = 0; i < kLane / 4; ++i) {
      const uint32_t pair = word(g[i / 4], i % 4);
      w[wave * (kLane / 4) + i] = ds41_routes::lifted(pair, a.routes.lift);
    }
  }

  for (int first = 0; first < a.routes.tokens; first += kTile) {
    Row next;
    if (first + kTile < a.routes.tokens) next = load_row(a, first + kTile + own(lane), col);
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
    const ds41_routes::Corner at = ds41_routes::add_groups(sum);
    const int token = first + at.token;
    if (token < a.routes.tokens)
      __stcs(reinterpret_cast<float2*>(a.routes.parts + (int64_t(token) * kParts + 2 * columns + (warp & 1)) * kExperts +
                                       experts + at.expert), at.sum);
    x = next;
  }
  ds41_meeting::meet(a.meeting);
  if (block < a.routes.tokens) route_token(a, block);
}

}  // namespace

cudaError_t launch(const Args& a, cudaStream_t stream) {
  router<<<kBlocks, kThreads, 0, stream>>>(a);
  return cudaGetLastError();
}

}  // namespace ds41_route
