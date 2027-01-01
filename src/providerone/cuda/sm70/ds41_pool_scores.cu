// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1 prompt index scores at the decoder candidate pool's slots only (SM70).
//
// Provenance: the candidate kernel of the friend's 1Cat overlay patch 191 (ds41mu_pfscore.cu, Apache-2.0). ProviderOne
// keeps its contract for blocks of 8 keys and computes the scores in its own code, as ds41_index_scan.cu does.
//
// Slot 8 b + i of row r is index position p = 8 candidates[r, b] + i, visible when p < (positions[r] + 1) / ratio. Its
// score, with rank group g = heads 4 g .. 4 g + 3:
//   x_h = FP16(q[r, h] . keys[p])                       one FP32 accumulation over the 128 channels
//   y_h = FP16(max(x_h, 0) * w[r, h])                   (a NaN dot counts as 0)
//   p_g = FP16(((y_4g + y_4g+1) + y_4g+2) + y_4g+3)     FP32 sums from +0
//   score = FP16(((p_0 + p_1) + p_2) + ... + p_7)       FP32 sums in rank order
// That is ds41_index_scan.cu's score bit for bit: the operands are FP4 values (E2M1 times one power of two per 32
// channels), so a dot is exact in FP32 in any order while its group scales span at most 9 binades. (A wider span leaves
// both within one FP32 accumulation error before the FP16 rounding.) What is ordered otherwise reaches no bit: max before
// the FP16 rounding (NaN and every x <= 0 give +0 either way), y as one FP16 product (the FP32 product of two FP16 values
// is exact, so both round once), and +0 added once to the last sum instead of first in each group (it only turns a -0
// into +0, and a zero's sign changes no other sum).
//
// One program: 1 row x 8 warps x ``rounds`` tiles of 8 blocks. The row's queries lie in shared memory (8 KiB, staged once);
// a warp loads a tile's 64 keys into registers (one key per lane and half) and needs no other warp. No state across
// calls; every output depends on its own row and slot only.
#include "ds41_pool_scores_launch.h"

namespace ds41_pool_scores {
namespace {

constexpr int kThreads = kWarps * 32;
constexpr int kKeys = 64, kHalves = kKeys / 32, kTileBlocks = kKeys / kBlock;    // the keys a warp scores at a time
constexpr int kHeadTiles = kHeads / 8, kWords = kDim / 8;

// A row's queries in shared memory: an m8n8k4 A row of 8 channels per word.
struct Query {
  uint4 q[kHeadTiles][kWords][8];         // [head tile][8-channel word][head]
  uint32_t w[kHeads];                     // the head's FP16 weight twice
};

// Thread ``thread`` of ``threads``: its part of ``rows`` rows' queries q [rows, 32, 128] and weights w [rows, 32].
__device__ __forceinline__ void stage(Query* s, const half* q, const half* w, int rows, int thread, int threads) {
  for (int i = thread; i < rows * kHeads * kWords; i += threads) {
    const int h = i / kWords % kHeads, word = i % kWords;
    s[i / (kHeads * kWords)].q[h / 8][word][h % 8] = reinterpret_cast<const uint4*>(q)[i];
  }
  if (thread < rows * kHeads) {
    const uint32_t x = __half_as_ushort(w[thread]);
    s[thread / kHeads].w[thread % kHeads] = x | (x << 16);
  }
}

// Fragment coordinates of a lane: A row (head in tile), B column (key in half), C elements e = 0..7: head crow + (e & 2),
// key 8 * (lane / 4 % 4) + (lane & 2) + (e & 4) + (e & 1).
struct Lane {
  int side, odd, arow, crow;
  int key;                                // the key of a half whose 128 channels this lane holds
  int scored;                             // the key whose score ``score`` returns here (lanes ^ 1, ^ 2 and ^ 16 hold the
                                          // other keys of its 8)
  __device__ __forceinline__ explicit Lane(int lane)
      : side(lane >> 4), odd(lane & 1), arow((lane & 3) + 4 * side), crow(odd + 4 * side),
        key(((lane & 12) << 1) + arow), scored(((lane & 12) << 1) + (lane & 2) + 4 * odd + side) {}
};

// m8n8k4 of FP16 operands into FP32: four independent 8 x 8 x 4 products per warp (PTX ISA 9.7.16.5.1).
__device__ __forceinline__ void mma(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9}, {%10, %11}, {%0, %1, %2, %3, %4, %5, %6, %7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// All 32 heads' dots with the tile's keys: b[k] is the channels of key 32 k + Lane::key. Eight products lie between two
// that add to the same sums. ptxas counts all pending products in one barrier, so a wait for any product is a wait for
// the last one issued. A word needs two: before its second products and before the next word's first. Free to place the
// loads of the queries, ptxas puts each into registers that the product just issued still reads, one more wait each.
// ``zero`` (0, unknown to the compiler) ties the next word's loads to the first of the two waits.
__device__ __forceinline__ void dots(float (&acc)[kHalves][kHeadTiles][8], const Query& s, const uint4 (&b)[kHalves][kWords],
                                     int arow, int zero) {
#pragma unroll
  for (int e = 0; e < kHalves * kHeadTiles * 8; ++e) acc[e / (kHeadTiles * 8)][e / 8 % kHeadTiles][e % 8] = 0.f;
  const uint4* q = &s.q[0][0][arow];
  uint4 v[kHeadTiles], next[kHeadTiles];
#pragma unroll
  for (int ht = 0; ht < kHeadTiles; ++ht) v[ht] = q[8 * kWords * ht];
#pragma unroll
  for (int i = 0; i < kWords; ++i) {
#pragma unroll
    for (int j = 0; j < kHeadTiles * kHalves; ++j)
      mma(acc[j & 1][j >> 1], v[j >> 1].x, v[j >> 1].y, b[j & 1][i].x, b[j & 1][i].y);
    if (i + 1 < kWords) {
      q += __float_as_int(acc[kHalves - 1][kHeadTiles - 1][7]) & zero;
#pragma unroll
      for (int ht = 0; ht < kHeadTiles; ++ht) next[ht] = q[8 * (kWords * ht + i + 1)];
    }
#pragma unroll
    for (int j = 0; j < kHeadTiles * kHalves; ++j)
      mma(acc[j & 1][j >> 1], v[j >> 1].z, v[j >> 1].w, b[j & 1][i].z, b[j & 1][i].w);
#pragma unroll
    for (int ht = 0; ht < kHeadTiles; ++ht) v[ht] = next[ht];
  }
}

__device__ __forceinline__ uint32_t bits(half2 x) { return *reinterpret_cast<const uint32_t*>(&x); }
__device__ __forceinline__ float low(uint32_t pair) { return __half2float(__ushort_as_half(uint16_t(pair))); }
__device__ __forceinline__ float high(uint32_t pair) { return __half2float(__ushort_as_half(uint16_t(pair >> 16))); }

// FP16(FP16(max(x, 0)) * w) of two keys' dots with one head, packed.
__device__ __forceinline__ uint32_t weighted(float x0, float x1, uint32_t w2) {
  return bits(__hmul2(__floats2half2_rn(fmaxf(x0, 0.f), fmaxf(x1, 0.f)), *reinterpret_cast<const half2*>(&w2)));
}

// The score of key Lane::scored of the half whose dots ``acc`` holds, before its last rounding to FP16.
__device__ __forceinline__ float score(const float (&acc)[kHeadTiles][8], const Query& s, const Lane& at) {
  // Lanes lane ^ 1 hold heads (0, 2) and (1, 3) of a group: each keeps the two keys p = ``odd`` of its four and gets the
  // partner's.
  uint32_t part[kHeadTiles];              // group 2 ht + side, two keys
#pragma unroll
  for (int ht = 0; ht < kHeadTiles; ++ht) {
    const float* v = acc[ht];
    uint32_t mine[2], theirs[2];
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const uint32_t w2 = s.w[8 * ht + at.crow + 2 * c];
      const uint32_t y0 = weighted(v[2 * c], v[2 * c + 1], w2);
      const uint32_t y1 = weighted(v[2 * c + 4], v[2 * c + 5], w2);
      mine[c] = at.odd ? y1 : y0;
      theirs[c] = __shfl_xor_sync(0xffffffffu, at.odd ? y0 : y1, 1);
    }
    const uint32_t third = at.odd ? theirs[1] : mine[1], fourth = at.odd ? mine[1] : theirs[1];
    const auto sum = [&](auto key) {
      return __fadd_rn(__fadd_rn(__fadd_rn(key(mine[0]), key(theirs[0])), key(third)), key(fourth));
    };
    part[ht] = bits(__floats2half2_rn(sum([](uint32_t x) { return low(x); }), sum([](uint32_t x) { return high(x); })));
  }
  // The lane ^ 16 partner holds the other groups of the same two keys: each keeps one key.
  const uint32_t keep = at.side ? 0x7632u : 0x5410u, give = at.side ? 0x5410u : 0x7632u;
  const uint32_t lows = at.side ? 0x1054u : 0x5410u, highs = at.side ? 0x3276u : 0x7632u;
  const uint32_t a0 = __byte_perm(part[0], part[1], keep), a1 = __byte_perm(part[2], part[3], keep);
  const uint32_t t0 = __shfl_xor_sync(0xffffffffu, __byte_perm(part[0], part[1], give), 16);
  const uint32_t t1 = __shfl_xor_sync(0xffffffffu, __byte_perm(part[2], part[3], give), 16);
  const uint32_t p01 = __byte_perm(a0, t0, lows), p23 = __byte_perm(a0, t0, highs);
  const uint32_t p45 = __byte_perm(a1, t1, lows), p67 = __byte_perm(a1, t1, highs);
  float total = __fadd_rn(low(p01), high(p01));
  total = __fadd_rn(__fadd_rn(total, low(p23)), high(p23));
  total = __fadd_rn(__fadd_rn(total, low(p45)), high(p45));
  return __fadd_rn(__fadd_rn(__fadd_rn(total, low(p67)), high(p67)), 0.f);
}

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
