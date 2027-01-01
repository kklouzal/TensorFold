// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1 prompt index scores at the decoder candidate pool's slots only (SM70).
//
// Provenance: the candidate kernel of the friend's 1Cat overlay patch 191 (ds41mu_pfscore.cu, Apache-2.0). ProviderOne
// keeps its contract for blocks of 8 keys and computes the scores as ds41_index_scan.cu does, with the same tile.
//
// Slot 8 b + i of row r is index position p = 8 candidates[r, b] + i, visible when p < (positions[r] + 1) / ratio. Its
// score is the full scan's, bit for bit under the same conditions (ds41_index_tile.cuh).
//
// One program: 1 row x 8 warps x ``rounds`` tiles of 8 blocks. The row's queries lie in shared memory (8 KiB, staged once);
// a warp loads a tile's 64 keys into registers (one key per lane and half) and needs no other warp. No state across
// calls; every output depends on its own row and slot only.
#include "ds41_index_tile.cuh"
#include "ds41_pool_scores_launch.h"

namespace ds41_pool_scores {
namespace {

using namespace ds41_index_tile;
constexpr int kThreads = kWarps * 32, kTileBlocks = kKeys / kBlock;
static_assert(kDim == ds41_index_tile::kDim && kHeads == ds41_index_tile::kHeads);

__global__ void __launch_bounds__(kThreads, 1) pool_scores(Args a) {
  __shared__ __align__(16) Query s;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, row = blockIdx.x;
  const int64_t visible = min((a.positions[row] + 1) / a.ratio, a.n_keys);
  if (visible <= 0) return;
  stage(&s, a.q + int64_t(row) * kHeads * kDim, a.w + int64_t(row) * kHeads, 1, threadIdx.x, kThreads);
  __syncthreads();

  const Lane at(lane);
  const int32_t* pool = a.candidates + row * a.candidate_stride;
  half* out = a.out + row * a.out_stride;
  for (int round = 0; round < a.rounds; ++round) {
    const int base = ((blockIdx.y * a.rounds + round) * kWarps + warp) * kTileBlocks;
    if (base >= a.blocks) break;
    // A half is four blocks, and a lane's key and the one it scores lie in the same of them.
    int slot[kHalves];
    int64_t block[kHalves];               // its first key, or one past every visible key
    uint4 b[kHalves][kWords];
#pragma unroll
    for (int k = 0; k < kHalves; ++k) {
      slot[k] = base + 4 * k + at.key / kBlock;
      const int32_t owner = slot[k] < a.blocks ? pool[slot[k]] : -1;
      block[k] = owner < 0 ? visible : int64_t(owner) * kBlock;
      const int64_t n = block[k] + at.key % kBlock;
      const uint4* key = reinterpret_cast<const uint4*>(a.keys + (n < visible ? n : 0) * kDim);     // (key 0 is not scored)
#pragma unroll
      for (int i = 0; i < kWords; ++i) b[k][i] = key[i];
    }
    float acc[kHalves][kHeadTiles][8];
    dots(acc, s, b, at.arow, a.rounds >> 16);
    const float total[kHalves] = {score(acc[0], s, at), score(acc[1], s, at)};
    const int i = at.scored % kBlock;
#pragma unroll
    for (int k = 0; k < kHalves; ++k)
      if (block[k] + i < visible) out[slot[k] * kBlock + i] = __float2half_rn(total[k]);
  }
}

}  // namespace

cudaError_t launch(const Args& args, cudaStream_t stream) {
  const int blocks = args.rounds * kWarps * kTileBlocks;
  pool_scores<<<dim3(args.rows, (args.blocks + blocks - 1) / blocks), kThreads, 0, stream>>>(args);
  return cudaGetLastError();
}

}  // namespace ds41_pool_scores
