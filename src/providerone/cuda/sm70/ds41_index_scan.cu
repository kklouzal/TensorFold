// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1 prompt index scan on the SM70 tensor cores, ProviderOne-owned: prompt rows against every visible index
// key, all 32 heads, combined in registers (no head scores in memory), as scores or as maxima of 8-key blocks.
//
// Row r, key n < lengths[r], rank group g = heads 4 g .. 4 g + 3 (attention_ops' former torch.mm + head combine):
//   x_h = FP16(q[r, h] . keys[n])                       one FP32 accumulation over the 128 channels
//   y_h = FP16(max(x_h, 0) * w[r, h])                   (a NaN dot counts as 0)
//   p_g = FP16(((y_4g + y_4g+1) + y_4g+2) + y_4g+3)     FP32 sums from +0
//   out = FP16(((p_0 + p_1) + p_2) + ... + p_7)         FP32 sums in rank order
// Operands are FP4 values (E2M1 times one power of two per 32 channels), so a 32-channel sum has at most 13 bits, and a
// dot is exact in FP32 in any order while its group scales span at most 9 binades; a wider span leaves one FP32
// accumulation error before the FP16 rounding, as it left cuBLAS' product. What is ordered otherwise reaches no bit:
// max before the FP16 rounding (NaN and every x <= 0 give +0 either way), and y as one FP16 product (the FP32 product
// of two FP16 values is exact, so both round once).
//
// Block maxima (``blocks``): of the FP32 sums, then one FP16 rounding (monotonic, so the maximum of the scores), in the
// top-k's order (index_topk._orderable): NaN above +inf, +0 above -0.
//
// One program: 4 rows x 8 warps x ``rounds`` tiles of 64 keys, nothing shared but the rows' queries (32 KiB, staged
// once), so its warps never wait for each other. A warp loads a tile's 64 keys x 128 channels into registers (one key
// per lane and 32-key half: the m8n8k4 B columns), then takes the four rows in turn: 256 m8n8k4 per row against query
// words from shared memory, the head combine and the maxima in registers. Rows and tiles past the lengths are skipped.
// Torch-free: the tensor checks are ds41_index_scan.cpp's. No state across calls.
#include "ds41_index_scan_launch.h"

namespace ds41_index_scan {
namespace {

constexpr int kThreads = kWarps * 32, kHeadTiles = kHeads / 8, kWords = kDim / 8, kHalves = kKeys / 32;

// m8n8k4 of FP16 operands into FP32: four independent 8 x 8 x 4 products per warp (PTX ISA 9.7.16.5.1).
__device__ __forceinline__ void mma(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9}, {%10, %11}, {%0, %1, %2, %3, %4, %5, %6, %7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t bits(half2 x) { return *reinterpret_cast<const uint32_t*>(&x); }
__device__ __forceinline__ float low(uint32_t pair) { return __half2float(__ushort_as_half(uint16_t(pair))); }
__device__ __forceinline__ float high(uint32_t pair) { return __half2float(__ushort_as_half(uint16_t(pair >> 16))); }

// FP16(FP16(max(x, 0)) * w) of two keys' dots with one head, packed.
__device__ __forceinline__ uint32_t weighted(float x0, float x1, uint32_t w2) {
  return bits(__hmul2(__floats2half2_rn(fmaxf(x0, 0.f), fmaxf(x1, 0.f)), *reinterpret_cast<const half2*>(&w2)));
}

// The larger in the top-k's order: NaN (positive, as every operation here returns it), +inf, ..., +0, -0, ..., -inf.
__device__ __forceinline__ float higher(float a, float b) {
  const auto key = [](float x) { const int v = __float_as_int(x); return v ^ ((v >> 31) & 0x7fffffff); };
  return key(a) >= key(b) ? a : b;
}

struct Staged {
  uint4 q[kRows][kHeadTiles][kWords][8];      // [row][head tile][8-channel word][head]
  uint32_t w[kRows][kHeads];                  // the head's FP16 weight twice
  int length[kRows];
};

template <bool Blocks>
__global__ void __launch_bounds__(kThreads, 1) index_scan(Args a) {
  __shared__ __align__(16) Staged s;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, row0 = blockIdx.x * kRows;
  const int first = blockIdx.y * a.rounds * kThreads * (kKeys / 32);
  int top = 0;
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    const int length = row0 + r < a.rows ? a.lengths[row0 + r] : 0;
    top = max(top, length);
    if (threadIdx.x == 0) s.length[r] = length;
  }
  if (first >= top) return;
  for (int i = threadIdx.x; i < kRows * kHeads * kWords; i += kThreads) {
    const int r = i / (kHeads * kWords), h = i / kWords % kHeads, word = i % kWords;
    if (row0 + r < a.rows)
      s.q[r][h / 8][word][h % 8] =
          *reinterpret_cast<const uint4*>(a.q + (int64_t(row0 + r) * kHeads + h) * kDim + word * 8);
  }
  if (threadIdx.x < kRows * kHeads && row0 + int(threadIdx.x) / kHeads < a.rows) {
    const uint32_t w = __half_as_ushort(a.w[int64_t(row0) * kHeads + threadIdx.x]);
    s.w[threadIdx.x / kHeads][threadIdx.x % kHeads] = w | (w << 16);
  }
  __syncthreads();

  // Fragment coordinates of this lane: A row (head in tile), B column (key in half), C elements e = 0..7: head
  // crow + (e & 2), key 8 * (lane / 4 % 4) + (lane & 2) + (e & 4) + (e & 1).
  const int side = lane >> 4, odd = lane & 1;
  const int arow = (lane & 3) + 4 * side, bkey = ((lane & 12) << 1) + arow, crow = odd + 4 * side;
  // The key this lane holds after the head sum (its lanes ^ 1, ^ 2 and ^ 16 hold the rest of the key's block).
  const int final_key = ((lane & 12) << 1) + (lane & 2) + 4 * odd + side;
  const uint32_t keep = side ? 0x7632u : 0x5410u, give = side ? 0x5410u : 0x7632u;
  const uint32_t lows = side ? 0x1054u : 0x5410u, highs = side ? 0x3276u : 0x7632u;

  for (int round = 0; round < a.rounds; ++round) {
    const int base = first + (round * kWarps + warp) * kKeys;
    if (base >= top) break;
    uint4 b[kHalves][kWords];
#pragma unroll
    for (int k = 0; k < kHalves; ++k) {
      const int n = base + 32 * k + bkey;
      const uint4* key = reinterpret_cast<const uint4*>(a.keys + int64_t(n) * kDim);
#pragma unroll
      for (int i = 0; i < kWords; ++i) b[k][i] = n < a.width ? key[i] : make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll 1
    for (int r = 0; r < kRows; ++r) {
      const int length = s.length[r];
      if (base >= length) continue;
      float acc[kHalves][kHeadTiles][8];
#pragma unroll
      for (int k = 0; k < kHalves; ++k)
#pragma unroll
        for (int ht = 0; ht < kHeadTiles; ++ht)
#pragma unroll
          for (int e = 0; e < 8; ++e) acc[k][ht][e] = 0.f;
#pragma unroll
      for (int i = 0; i < kWords; ++i) {
#pragma unroll
        for (int ht = 0; ht < kHeadTiles; ++ht) {
          const uint4 v = s.q[r][ht][i][arow];
          mma(acc[0][ht], v.x, v.y, b[0][i].x, b[0][i].y);
          mma(acc[1][ht], v.x, v.y, b[1][i].x, b[1][i].y);
          mma(acc[0][ht], v.z, v.w, b[0][i].z, b[0][i].w);
          mma(acc[1][ht], v.z, v.w, b[1][i].z, b[1][i].w);
        }
      }
      half* out = a.out + int64_t(row0 + r) * a.out_stride;
#pragma unroll
      for (int k = 0; k < kHalves; ++k) {
        // Lanes lane ^ 1 hold heads (0, 2) and (1, 3) of a group: each keeps the two keys p = ``odd`` of its four and
        // gets the partner's.
        uint32_t part[kHeadTiles];            // group 2 ht + side, two keys
#pragma unroll
        for (int ht = 0; ht < kHeadTiles; ++ht) {
          const float* v = acc[k][ht];
          uint32_t mine[2], theirs[2];
#pragma unroll
          for (int c = 0; c < 2; ++c) {
            const uint32_t w2 = s.w[r][8 * ht + crow + 2 * c];
            const uint32_t y0 = weighted(v[2 * c], v[2 * c + 1], w2);
            const uint32_t y1 = weighted(v[2 * c + 4], v[2 * c + 5], w2);
            mine[c] = odd ? y1 : y0;
            theirs[c] = __shfl_xor_sync(0xffffffffu, odd ? y0 : y1, 1);
          }
          const uint32_t third = odd ? theirs[1] : mine[1], fourth = odd ? mine[1] : theirs[1];
          const auto sum = [&](auto part) {   // + 0: a sum of -0 alone is +0, as from the accumulator's +0
            return __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(part(mine[0]), part(theirs[0])), 0.f), part(third)),
                             part(fourth));
          };
          part[ht] = bits(__floats2half2_rn(sum([](uint32_t x) { return low(x); }),
                                            sum([](uint32_t x) { return high(x); })));
        }
        // The lane ^ 16 partner holds the other groups of the same two keys: each keeps one key.
        const uint32_t a0 = __byte_perm(part[0], part[1], keep), a1 = __byte_perm(part[2], part[3], keep);
        const uint32_t t0 = __shfl_xor_sync(0xffffffffu, __byte_perm(part[0], part[1], give), 16);
        const uint32_t t1 = __shfl_xor_sync(0xffffffffu, __byte_perm(part[2], part[3], give), 16);
        const uint32_t p01 = __byte_perm(a0, t0, lows), p23 = __byte_perm(a0, t0, highs);
        const uint32_t p45 = __byte_perm(a1, t1, lows), p67 = __byte_perm(a1, t1, highs);
        float total = __fadd_rn(low(p01), high(p01));
        total = __fadd_rn(__fadd_rn(total, low(p23)), high(p23));
        total = __fadd_rn(__fadd_rn(total, low(p45)), high(p45));
        total = __fadd_rn(__fadd_rn(total, low(p67)), high(p67));
        const int n = base + 32 * k + final_key;
        if constexpr (Blocks) {
          if (n >= length) total = -INFINITY;
#pragma unroll
          for (const int partner : {1, 2, 16}) {
            const float other = __shfl_xor_sync(0xffffffffu, total, partner);
            total = higher(total, other);
          }
          const int block = n / kBlock;
          if ((lane & 19) == 0 && block * kBlock < length) out[block] = __float2half_rn(total);
        } else if (n < length) {
          out[n] = __float2half_rn(total);
        }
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
