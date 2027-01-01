// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1 router of up to 80 decode rows in one launch (SM70), ProviderOne-owned.
//
//   g = x gate^T, score = sqrt(softplus(g)), key = score + bias; the `picks` largest keys (equal keys: the lowest
//   expert id); weight = score / (sum of the picked scores + 1e-20) * scale; the picked ids through this group's map.
//
// The gate's 3.9 MB from DRAM take most of the time, so everything else hides behind them: one CTA per 48 experts x 512
// columns (80, one per SM); each of its warps keeps 8 experts x 256 columns in registers and multiplies all tokens with
// them on the tensor cores, 8 at a time, with no barrier. When all have stored their sums (ds41_meeting.cuh), a few CTAs route
// the tokens from the twenty column parts of each. The others leave without waiting for that: the other stream's next launch,
// the shared expert's first, has 72 CTAs for up to 32 rows, one an SM, and the routed experts start when those have ended.
//
// The gate is BF16; times 2^shift (ds41_gate.fp16_shift) it is exactly FP16, so every product is exact. The tensor cores'
// FP32 accumulation truncates (ds41_gate.cu), so a fresh accumulator takes 32 columns and those sums add up rounded, in a
// fixed tree: a token's routes do not depend on the tokens beside it. Torch-free: tensor checks, device guard and stream
// are ds41_route.cpp's.
#include "ds41_route_rows.cuh"

namespace ds41_route {
namespace {

static_assert(kWarps / 2 * kWarpExperts == kRowExperts && kColumns == 2 * kPartColumns, "the warps cover the CTA's experts and columns");

// The CTA's tokens (kTogether at most): t, t + step, ... tally: where warp q counts token q's routes, or null.
__device__ __forceinline__ void route(const Args& a, int t, int step, int64_t* tally) {
  const int tid = threadIdx.x;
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
  pick(a, t, step, tokens, bias, tally, [&](int q) { return sum_parts(part[q]); });
}

__global__ __launch_bounds__(kThreads, 1) void router(Args a) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, block = blockIdx.x;
  const int columns = block / kExpertBlocks, experts = block % kExpertBlocks * kRowExperts + (warp >> 1) * kWarpExperts;
  const int col = columns * kColumns + (warp & 1) * kPartColumns + (lane >> 2 & 3) * 8;
  // The CTAs that route, and the token of this warp there. What counting its routes takes, a chain of loads, is asked for here.
  const int routers = routers_of(a.tokens), token = block + warp * routers;
  Counting counting(a, token, block < routers && warp < kTogether);

  Row x = load_row(a, own(lane), col);
  uint32_t w[kLane / 2];  // the BF16 weights times 2^shift, which FP16 has exactly
  // Loaded and converted in halves: all 3.9 MB in flight at once displaced more of the layer's machine code
  // (ds41_meeting.cuh). The assembler sends out two of the eight loads and, when those are in, the other six.
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    lift_gate(a, load_gate(a, experts + own(lane), col, half), half, w);
    if (half == 0) counting.find(a);
  }

  for (int first = 0; first < a.tokens; first += kTile) {
    Row next;
    if (first + kTile < a.tokens) next = load_row(a, first + kTile + own(lane), col);
    const Sums sums = multiply(x, w);
    const int row = first + sums.row;
    if (row < a.tokens)
      __stcs(reinterpret_cast<float2*>(a.parts + (int64_t(row) * kParts + 2 * columns + (warp & 1)) * kExperts + experts + sums.expert),
             sums.two);
    x = next;
  }
  int64_t* const tally = counting.tally(a);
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
