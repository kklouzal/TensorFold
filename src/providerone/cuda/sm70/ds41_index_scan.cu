// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1 prompt index scan on the SM70 tensor cores, ProviderOne-owned: prompt rows against every visible index
// key, all 32 heads, combined in registers (no head scores in memory), as scores or as maxima of 8-key blocks.
// A score's arithmetic is ds41_index_tile.cuh's.
//
// Block maxima (``blocks``): of the FP32 sums, then one FP16 rounding (monotonic, so the maximum of the scores), in the
// top-k's order (index_topk._orderable): NaN above +inf, +0 above -0.
//
// One program: 4 rows x 8 warps x ``rounds`` tiles of 64 keys, nothing shared but the rows' queries (33 KiB, staged
// once), so its warps never wait for each other. A warp loads a tile's 64 keys x 128 channels into registers (one key
// per lane and 32-key half: the m8n8k4 B columns), then takes the four rows in turn: 256 m8n8k4 per row against query
// words from shared memory, the head combine and the maxima in registers. Rows and tiles past the lengths are skipped.
// Torch-free: the tensor checks are ds41_index_scan.cpp's. No state across calls.
#include "ds41_index_scan_launch.h"
#include "ds41_index_tile.cuh"

namespace ds41_index_scan {
namespace {

using namespace ds41_index_tile;
constexpr int kThreads = kWarps * 32;
static_assert(kDim == ds41_index_tile::kDim && kHeads == ds41_index_tile::kHeads);

// The larger in the top-k's order: NaN (positive, as every operation here returns it), +inf, ..., +0, -0, ..., -inf.
__device__ __forceinline__ float higher(float a, float b) {
  const auto key = [](float x) { const int v = __float_as_int(x); return v ^ ((v >> 31) & 0x7fffffff); };
  return key(a) >= key(b) ? a : b;
}

template <bool Blocks>
__global__ void __launch_bounds__(kThreads, 1) index_scan(Args a) {
  __shared__ __align__(16) Query s[kRows];
  __shared__ int lengths[kRows];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, row0 = blockIdx.x * kRows;
  const int first = blockIdx.y * a.rounds * kWarps * kKeys;
  int top = 0;
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    const int length = row0 + r < a.rows ? a.lengths[row0 + r] : 0;
    top = max(top, length);
    if (threadIdx.x == 0) lengths[r] = length;
  }
  if (first >= top) return;
  stage(s, a.q + int64_t(row0) * kHeads * kDim, a.w + int64_t(row0) * kHeads, min(kRows, a.rows - row0), threadIdx.x, kThreads);
  __syncthreads();

  const Lane at(lane);
  for (int round = 0; round < a.rounds; ++round) {
    const int base = first + (round * kWarps + warp) * kKeys;
    if (base >= top) break;
    uint4 b[kHalves][kWords];
#pragma unroll
    for (int k = 0; k < kHalves; ++k) {
      const int n = base + 32 * k + at.key;
      const uint4* key = reinterpret_cast<const uint4*>(a.keys + int64_t(n) * kDim);
#pragma unroll
      for (int i = 0; i < kWords; ++i) b[k][i] = n < a.width ? key[i] : make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll 1
    for (int r = 0; r < kRows; ++r) {
      const int length = lengths[r];
      if (base >= length) continue;
      float acc[kHalves][kHeadTiles][8];
      dots(acc, s[r], b, at.arow, a.rounds >> 16);
      half* out = a.out + int64_t(row0 + r) * a.out_stride;
      const int n = base + at.scored;     // and n + 32
      float total[kHalves] = {score(acc[0], s[r], at), score(acc[1], s[r], at)};
      if constexpr (Blocks) {
        if (n >= length) total[0] = -INFINITY;
        if (n + 32 >= length) total[1] = -INFINITY;
#pragma unroll
        for (const int partner : {1, 2, 16}) {
#pragma unroll
          for (float& best : total) best = higher(best, __shfl_xor_sync(0xffffffffu, best, partner));
        }
        const int block = n / kBlock;
        if ((lane & 19) == 0) {
          if (block * kBlock < length) out[block] = __float2half_rn(total[0]);
          if (block * kBlock + 32 < length) out[block + 32 / kBlock] = __float2half_rn(total[1]);
        }
      } else {
        if (n < length) out[n] = __float2half_rn(total[0]);
        if (n + 32 < length) out[n + 32] = __float2half_rn(total[1]);
      }
    }
  }
}

}  // namespace

cudaError_t launch(const Args& args, bool blocks, cudaStream_t stream) {
  const int keys = args.rounds * kWarps * kKeys;
  const dim3 grid((args.rows + kRows - 1) / kRows, (args.width + keys - 1) / keys);
  if (blocks)
    index_scan<true><<<grid, kThreads, 0, stream>>>(args);
  else
    index_scan<false><<<grid, kThreads, 0, stream>>>(args);
  return cudaGetLastError();
}

}  // namespace ds41_index_scan
