// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1 decode index scores of all 32 indexer heads on the SM70 tensor cores, TensorFold-owned: the bits of
// the Triton kernels they replace (index_shard._shard_scores, mu_reindex._rx_scores with FP16 out and the -inf fill).
//
// Per row t and key n (128 E2M1 codes in four 32-wide groups g, one power-of-two exponent byte e[g] each), head h:
//   piece[g] = q[h, g] . k[n, g]                                    exact
//   acc      = fma(piece[3], 2^(e[3]-127), fma(piece[2], ..., fma(piece[0], ..., 0)))   FP32, groups in order
//   y[h]     = FP16(FP16(max(acc, 0)) * w[h])
//   S[i]     = ((y[2i] + y[2i+1]) + y[16+2i]) + y[17+2i], i < 8     FP32
//   out      = FP16(((S0+S4) + (S2+S6)) + ((S1+S5) + (S3+S7)))
// The sum is the replaced kernels' tl.sum over a [32, 64] tensor at 8 warps (Triton 3.2, read from their PTX); every
// step above keeps their operation, operand values and rounding. What differs is order that cannot reach a bit:
//   * piece: the queries are E2M1 values times one power of two per 32-wide group (rope_qdq fp4, group 32) and the
//     codes are E2M1 values, so every product is a multiple of u = 2^(s-2) and every partial sum is at most 4608 u:
//     13 bits. No step of an FP32 accumulation, in any order and under any rounding, is inexact. (The
//     PTX ISA leaves the order, the rounding and the handling of subnormal inputs of mma.sync unspecified, so the
//     operands are kept normal: a query group holding FP16 subnormals is staged times 2^14 and its pieces are
//     multiplied by 2^-14, both exact.) A query group with infinities or NaN gives the same class (inf with its
//     sign, or NaN) in any order.
//   * the ReLU before the FP16 rounding instead of after it: both give +0 for NaN and for every acc <= 0.
//   * y as one FP16 product: the product of two FP16 values is exact in FP32, so both round once.
//
// One program (CTA) scores blocks of one row. Rows get programs in proportion to their blocks (``assign``: read on the
// device, so a graph replay follows the lengths), and a program without a share exits. It stages the row's 32 queries
// once (8 KiB, permuted to the unpack order below); each of its warps then takes whole blocks of 64 keys: the 32
// lanes hold the two 32-key tiles' columns of the m8n8k4 B fragments (key 8 * (lane / 4 % 4) + lane % 4 +
// 4 * (lane / 16)), unpacked once from the packed rows and multiplied with the four 8-head query tiles; scores stay
// in registers. Lengths, pages and candidates are read on the device; no state survives a call (graph-capturable).
// Torch-free: the tensor checks are ds41_index_scores.cpp's.
#include <cstdint>
#include "ds41_index_scores_launch.h"
#define LOG_WARPS 8192
#define LOG_ENTRIES 32
#include "tick_log.cuh"

namespace ds41_index_scores {
namespace {

constexpr int kThreads = kWarps * 32;
constexpr int kGroups = 4, kHeadTiles = kHeads / 8;
constexpr uint32_t kMinusInf = 0xfc00u;

// m8n8k4 of FP16 operands into FP32: four independent 8 x 8 x 4 products per warp (PTX ISA 9.7.16.5.1).
__device__ __forceinline__ void mma(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9}, {%10, %11}, {%0, %1, %2, %3, %4, %5, %6, %7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// Eight E2M1 codes (sign, 3-bit magnitude index) to FP16 pairs (0, 4), (1, 5), (2, 6), (3, 7): the magnitude's high
// byte by table (0, .5, 1, 1.5, 2, 3, 4, 6; every low byte is zero), the sign bit by shift. No value is subnormal.
__device__ __forceinline__ void unpack8(uint32_t x, uint32_t (&b)[4]) {
  constexpr uint32_t lo = 0x3E3C3800u, hi = 0x46444240u;
  const uint32_t y = __byte_perm(x, 0u, 0x3120);
  const uint32_t odd = y & 0x70707070u, even = (y << 4) & 0x70707070u;
  b[0] = __byte_perm(lo, hi, even) | ((x << 12) & 0x80008000u);
  b[1] = __byte_perm(lo, hi, odd) | ((x << 8) & 0x80008000u);
  b[2] = __byte_perm(lo, hi, even >> 16) | ((x << 4) & 0x80008000u);
  b[3] = __byte_perm(lo, hi, odd >> 16) | (x & 0x80008000u);
}

__device__ __forceinline__ float low(uint32_t pair) { return __half2float(__ushort_as_half(uint16_t(pair))); }
__device__ __forceinline__ float high(uint32_t pair) { return __half2float(__ushort_as_half(uint16_t(pair >> 16))); }

// FP16(FP16(max(x, 0)) * w) of two keys' values for one head, packed.
__device__ __forceinline__ uint32_t weighted(float x0, float x1, uint32_t w2) {
  const half2 x = __floats2half2_rn(fmaxf(x0, 0.f), fmaxf(x1, 0.f));
  const half2 y = __hmul2(x, *reinterpret_cast<const half2*>(&w2));
  return *reinterpret_cast<const uint32_t*>(&y);
}

__device__ __forceinline__ bool has_subnormal(uint32_t pair) {
  const auto subnormal = [](uint32_t h) { return (h & 0x7c00u) == 0u && (h & 0x3ffu) != 0u; };
  return subnormal(pair & 0xffffu) || subnormal(pair >> 16);
}

struct Staged {
  uint32_t q[kGroups][kHeadTiles][4][8][4];   // [group][head tile][8-value word][head][k pairs of two m8n8k4 steps]
  float lift[kGroups][kHeads];                // set only when some group is staged times 2^14
  uint32_t w[kHeads];                         // the head's FP16 weight twice
  int4 share;                                 // this program's: row, index in the row's programs, their count, blocks
};

template <bool Candidates>
__device__ __forceinline__ int row_blocks(const Args& a, int64_t t, int rank) {
  if (Candidates) return (a.slots + kKeys - 1) / kKeys;
  // blocks j with (j * kWorld + rank) * kKeys < the row's length
  const int64_t length = a.valid[t] ? (a.positions[t] + 1) >> a.ratio_shift : 0;
  const int64_t blocks = max(length - int64_t(rank) * kKeys + kWorld * kKeys - 1, int64_t(0)) / (kWorld * kKeys);
  return int(min(blocks, int64_t(a.slots / kKeys)));
}

// Row t gets ceil(blocks[t] / (kWarps * m)) programs, m = ceil(all blocks / (kWarps * a.share)) blocks per warp: at
// most a.share + tokens programs, and no warp of any row has more than m blocks. Row order; warp 0 computes it.
template <bool Candidates>
__device__ __forceinline__ int4 assign(const Args& a, Staged& s) {
  if (threadIdx.x < 32) {
    constexpr int kPer = kMaxTokens / 32;     // rows per lane
    const auto sum = [](int x) {
#pragma unroll
      for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(0xffffffffu, x, d);
      return x;
    };
    const int lane = threadIdx.x, program = blockIdx.x;
    int blocks[kPer], all = 0;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
      blocks[i] = lane + 32 * i < a.tokens ? row_blocks<Candidates>(a, lane + 32 * i, a.rank) : 0;
      if (!Candidates && a.used && program == 0 && lane + 32 * i < a.tokens)
        a.used[lane + 32 * i] = row_blocks<Candidates>(a, lane + 32 * i, 0) * kKeys * int(sizeof(half));
      all += blocks[i];
    }
    const int each = kWarps * max((sum(all) + kWarps * a.share - 1) / (kWarps * a.share), 1);
    int first = 0;                            // programs of the rows before lane 0's
    bool found = false;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
      const int mine = (blocks[i] + each - 1) / each;
      int upto = mine;                        // programs of rows 32 i .. 32 i + lane
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int before = __shfl_up_sync(0xffffffffu, upto, d);
        if (lane >= d) upto += before;
      }
      const int index = program - (first + upto - mine);
      const bool own = index >= 0 && index < mine;
      if (own) s.share = make_int4(lane + 32 * i, index, mine, blocks[i]);
      found |= own;
      first += __shfl_sync(0xffffffffu, upto, 31);
    }
    if (!__any_sync(0xffffffffu, found) && lane == 0) s.share = make_int4(0, 0, 0, 0);
  }
  __syncthreads();
  return s.share;
}

// Stages the row's queries and weights; returns whether any group holds subnormals (then ``lift`` is set).
__device__ __forceinline__ bool stage(const Args& a, int64_t t, Staged& s) {
  int subnormal = 0;
  for (int i = threadIdx.x; i < kHeads * kDim / 8; i += kThreads) {
    const int h = i / (kDim / 8), word = i % (kDim / 8);
    const uint2* v = reinterpret_cast<const uint2*>(
        a.q + t * a.q_row + (h / a.per) * a.q_group + (h % a.per) * kDim + word * 8);
    const uint2 l = v[0], r = v[1];
    const uint4 p = make_uint4(__byte_perm(l.x, r.x, 0x5410), __byte_perm(l.x, r.x, 0x7632),
                               __byte_perm(l.y, r.y, 0x5410), __byte_perm(l.y, r.y, 0x7632));
    *reinterpret_cast<uint4*>(s.q[word / 4][h / 8][word % 4][h % 8]) = p;
    subnormal |= has_subnormal(p.x) || has_subnormal(p.y) || has_subnormal(p.z) || has_subnormal(p.w);
  }
  if (threadIdx.x < kHeads) {
    const int h = threadIdx.x;
    const uint32_t w = __half_as_ushort(a.w[t * a.w_row + (h / a.per) * a.w_group + h % a.per]);
    s.w[h] = w | (w << 16);
  }
  if (!__syncthreads_or(subnormal)) return false;
  static_assert(kGroups * kHeads == kThreads, "one thread per query group");
  const int g = threadIdx.x / kHeads, h = threadIdx.x % kHeads;
  bool scaled = false;
  for (int i = 0; i < 16; ++i) scaled |= has_subnormal(s.q[g][h / 8][i / 4][h % 8][i % 4]);
  s.lift[g][h] = scaled ? 0x1p-14f : 1.f;
  for (int i = 0; scaled && i < 16; ++i) {
    uint32_t& pair = s.q[g][h / 8][i / 4][h % 8][i % 4];
    const half2 lifted = __floats2half2_rn(__fmul_rn(low(pair), 0x1p14f), __fmul_rn(high(pair), 0x1p14f));
    pair = *reinterpret_cast<const uint32_t*>(&lifted);
  }
  __syncthreads();
  return true;
}

template <bool Candidates>
__global__ void __launch_bounds__(kThreads, 3) index_scores(Args a) {
  Log log = log_of(); log.add(1);
  __shared__ __align__(16) Staged s;
  const int4 share = assign<Candidates>(a, s);
  if (share.z == 0) { log.add(8); return; }
  log.add(2);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int64_t t = share.x;
  const int unit = share.y * kWarps + warp, units = share.z * kWarps, blocks = share.w;
  const int64_t r = a.token_req[t], length = (a.positions[t] + 1) >> a.ratio_shift;
  half* out = a.out + t * a.out_stride;
  // Whether the row stores slot: every candidate slot; a shard's slots before the row's length.
  const auto stored = [&](int slot) {
    if (Candidates) return slot < a.slots;
    return (int64_t(slot / kKeys) * kWorld + a.rank) * kKeys + slot % kKeys < length;
  };
  if (r < 0 || (Candidates && (!a.valid[t] || length <= 0))) {
    // No keys to score, but the selection ranks these slots: a valid row without a request, or a dead row's pool.
    for (int j = unit; j < blocks; j += units)
#pragma unroll
      for (int slot = j * kKeys + lane, k = 0; k < 2; ++k, slot += 32)
        if (stored(slot)) out[slot] = __ushort_as_half(kMinusInf);
    return;
  }
  const bool lifted = stage(a, t, s);
  __syncwarp(); log.add(3);

  // Fragment coordinates of this lane: A row (head in tile), B column (key in tile), C elements e = 0..7: head
  // crow + (e & 2), key 8 * (lane / 4 % 4) + (lane & 2) + (e & 4) + (e & 1).
  const int side = lane >> 4, odd = lane & 1;
  const int arow = (lane & 3) + 4 * side, bkey = ((lane & 12) << 1) + arow, crow = odd + 4 * side;
  // The key this lane holds after the head sum, and the lane whose bkey that is.
  const int final_key = ((lane & 12) << 1) + (lane & 2) + 4 * odd + side;
  const int final_lane = (lane & 14) + side + 16 * odd;
  const int32_t* pages = a.table + r * a.table_stride;
  const int32_t* cand = Candidates ? a.cand + t * a.cand_stride : nullptr;

  for (int j = unit; j < blocks; j += units) {
    const uint32_t* row[2];
    uint32_t exponents[2];
    bool inside[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int slot = j * kKeys + k * 32 + bkey;
      int64_t n;
      if constexpr (Candidates) {
        const int64_t block = slot < a.slots ? cand[int64_t(slot >> a.cand_shift) * a.cand_step] : -1;
        n = (block << a.cand_shift) + (slot & ((1 << a.cand_shift) - 1));
        inside[k] = block >= 0 && n < length;
      } else {
        n = (int64_t(j) * kWorld + a.rank) * kKeys + k * 32 + bkey;
        inside[k] = n < length;
      }
      const int64_t page = inside[k] ? pages[n >> a.row_shift] : -1;
      inside[k] = page >= 0;
      row[k] = inside[k] ? reinterpret_cast<const uint32_t*>(
                               a.cache + page * a.page_bytes + a.offset +
                               (int(n) & ((1 << a.row_shift) - 1)) * kRowBytes)
                         : nullptr;
      exponents[k] = row[k] ? row[k][16] : 0x7f7f7f7fu;
    }
    if constexpr (Candidates) {
      if (!__any_sync(0xffffffffu, inside[0] || inside[1])) {
#pragma unroll
        for (int k = 0; k < 2; ++k)
          if (stored(j * kKeys + k * 32 + lane)) out[j * kKeys + k * 32 + lane] = __ushort_as_half(kMinusInf);
        continue;
      }
    }
    // The exponents of the C elements' keys: element pair (p, i) is key (e & 4 = 4 p) + (e & 1 = i).
    uint32_t scales[2][2][2];
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
      for (int e = 0; e < 4; ++e)
        scales[k][e >> 1][e & 1] = __shfl_sync(0xffffffffu, exponents[k], (lane & 14) + (e & 1) + ((e >> 1) << 4));

    float acc[2][kHeadTiles][8];
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
      for (int ht = 0; ht < kHeadTiles; ++ht)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[k][ht][e] = 0.f;
    uint32_t next[2][4];
    const auto fetch = [&](int g) {
#pragma unroll
      for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int i = 0; i < 4; ++i) next[k][i] = row[k] ? row[k][4 * g + i] : 0u;
    };
    fetch(0);
#pragma unroll 1
    for (int g = 0; g < kGroups; ++g) {
      uint32_t b[2][4][4];
#pragma unroll
      for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int i = 0; i < 4; ++i) unpack8(next[k][i], b[k][i]);
      if (g + 1 < kGroups) fetch(g + 1);      // in flight during this group's products
      float scale[2][2][2];
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        uint32_t& word = scales[e >> 2][(e >> 1) & 1][e & 1];
        scale[e >> 2][(e >> 1) & 1][e & 1] = __uint_as_float((word << 23) & 0x7f800000u);
        word >>= 8;
      }
#pragma unroll
      for (int ht = 0; ht < kHeadTiles; ++ht) {
        float c[2][8];
#pragma unroll
        for (int e = 0; e < 16; ++e) c[e >> 3][e & 7] = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint4 v = *reinterpret_cast<const uint4*>(s.q[g][ht][i][arow]);
          mma(c[0], v.x, v.y, b[0][i][0], b[0][i][1]);
          mma(c[1], v.x, v.y, b[1][i][0], b[1][i][1]);
          mma(c[0], v.z, v.w, b[0][i][2], b[0][i][3]);
          mma(c[1], v.z, v.w, b[1][i][2], b[1][i][3]);
        }
        if (lifted) {
          const float l0 = s.lift[g][8 * ht + crow], l1 = s.lift[g][8 * ht + crow + 2];
#pragma unroll
          for (int e = 0; e < 16; ++e) c[e >> 3][e & 7] = __fmul_rn(c[e >> 3][e & 7], e & 2 ? l1 : l0);
        }
#pragma unroll
        for (int k = 0; k < 2; ++k)
#pragma unroll
          for (int e = 0; e < 8; ++e)
            acc[k][ht][e] = __fmaf_rn(c[k][e], scale[k][e >> 2][e & 1], acc[k][ht][e]);
      }
    }

#pragma unroll
    for (int k = 0; k < 2; ++k) {
      // Lanes with lane ^ 1 hold heads 2 i and 2 i + 1: each keeps the two keys p = ``odd`` and gets the partner's.
      uint32_t first[kHeadTiles][2], second[kHeadTiles][2];      // [head tile][i % 2]: heads 2 i, 2 i + 1
#pragma unroll
      for (int ht = 0; ht < kHeadTiles; ++ht) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const float* v = acc[k][ht];
          const uint32_t w2 = s.w[8 * ht + crow + 2 * c];
          const uint32_t y0 = weighted(v[2 * c], v[2 * c + 1], w2);
          const uint32_t y1 = weighted(v[2 * c + 4], v[2 * c + 5], w2);
          const uint32_t mine = odd ? y1 : y0;
          const uint32_t theirs = __shfl_xor_sync(0xffffffffu, odd ? y0 : y1, 1);
          first[ht][c] = odd ? theirs : mine;
          second[ht][c] = odd ? mine : theirs;
        }
      }
      float half_sum[2];
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        // S[c + 2 side] + S[c + 2 side + 4] for both keys, then the lane ^ 16 partner's S for the one this lane keeps
        float pair[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const auto part = [&](uint32_t x) { return i ? high(x) : low(x); };
          float sum[2];
#pragma unroll
          for (int hh = 0; hh < 2; ++hh)
            sum[hh] = __fadd_rn(__fadd_rn(__fadd_rn(part(first[hh][c]), part(second[hh][c])), part(first[hh + 2][c])),
                                part(second[hh + 2][c]));
          pair[i] = __fadd_rn(sum[0], sum[1]);
        }
        half_sum[c] = __fadd_rn(side ? pair[1] : pair[0],
                                __shfl_xor_sync(0xffffffffu, side ? pair[0] : pair[1], 16));
      }
      half total = __float2half_rn(__fadd_rn(half_sum[0], half_sum[1]));
      if (Candidates && !__shfl_sync(0xffffffffu, int(inside[k]), final_lane)) total = __ushort_as_half(kMinusInf);
      const int slot = j * kKeys + k * 32 + final_key;
      if (stored(slot)) out[slot] = total;
    }
    __syncwarp(); log.add(9);
  }
}

}  // namespace

cudaError_t launch(const Args& a, bool candidates, int programs, cudaStream_t stream) {
  if (candidates)
    index_scores<true><<<programs, kThreads, 0, stream>>>(a);
  else
    index_scores<false><<<programs, kThreads, 0, stream>>>(a);
  return cudaGetLastError();
}

}  // namespace ds41_index_scores
TICKS(ds41_index_scores)
