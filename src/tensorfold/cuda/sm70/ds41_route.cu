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
#include "ds41_route_rows.cuh"

namespace ds41_route {
namespace {

__global__ __launch_bounds__(kThreads, 1) void router(Args a) {
  __shared__ RouteSpace space;
  products(a);
  ds41_meeting::meet(a.meeting);
  if (blockIdx.x < a.tokens) route(a, blockIdx.x, &space);
}

}  // namespace

cudaError_t launch(const Args& a, cudaStream_t stream) {
  router<<<kBlocks, kThreads, 0, stream>>>(a);
  return cudaGetLastError();
}

}  // namespace ds41_route
