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
#include "ds41_index_scores.cuh"

namespace ds41_index_scores {
namespace {

constexpr int kThreads = kWarps * 32;

struct Staged : Queries {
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
    subnormal |= stage_word(s, h, word, v[0], v[1]);
  }
  if (threadIdx.x < kHeads) {
    const int h = threadIdx.x;
    const uint32_t w = __half_as_ushort(a.w[t * a.w_row + (h / a.per) * a.w_group + h % a.per]);
    s.w[h] = w | (w << 16);
  }
  return lift_groups<kThreads>(s, subnormal);
}

template <bool Candidates>
__global__ void __launch_bounds__(kThreads, 3) index_scores(Args a) {
  __shared__ __align__(16) Staged s;
  const int4 share = assign<Candidates>(a, s);
  if (share.z == 0) return;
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

  const Lane at = fragment();
  const int bkey = at.bkey;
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
      exponents[k] = row[k] ? (a.drop ? __ldcs(row[k] + (16)) : row[k][16]) : 0x7f7f7f7fu;
    }
    if constexpr (Candidates) {
      if (!__any_sync(0xffffffffu, inside[0] || inside[1])) {
#pragma unroll
        for (int k = 0; k < 2; ++k)
          if (stored(j * kKeys + k * 32 + lane)) out[j * kKeys + k * 32 + lane] = __ushort_as_half(kMinusInf);
        continue;
      }
    }
    score_tiles(s, lifted, at, exponents, [&](int k, int g, int i) { return row[k] ? (a.drop ? __ldcs(row[k] + (4 * g + i)) : row[k][4 * g + i]) : 0u; },
                [&](int k, half total) {
      if (Candidates && !__shfl_sync(0xffffffffu, int(inside[k]), at.final_lane)) total = __ushort_as_half(kMinusInf);
      const int slot = j * kKeys + k * 32 + at.final_key;
      if (stored(slot)) out[slot] = total;
    });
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
