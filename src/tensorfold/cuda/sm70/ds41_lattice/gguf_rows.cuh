// SPDX-License-Identifier: Apache-2.0
// TensorFold: TurboMind sm70 lattice operands that read DeepSeek-V4.1 routed-expert weights straight from their
// original GGUF bytes (IQ2_XXS / IQ2_XS / IQ1_M), so prefill needs no per-call transcode into a canonical bank.
//
// A weight iterator writes exactly the shared-memory tiles the canonical bank's iterators would have copied: per
// stage the exact lattice packets at ((n / 32) * CTA_K / 8 + k8) * 32 + n % 32 and the stats words at
// g * CTA_N + n (gguf_prefill_transcode.cuh GroupExact's encodings, the same expressions), so the transform, the MMA
// and the K order are the canonical path's and the products are bitwise equal.
//
// Each thread owns one output column (CTA_N == threads). Gate|up and ETP4 down banks hold the GGUF fields as planes
// (../ds41_expert_planes.cuh): the thread loads the fields of a 256-value block (gate|up) or of six 32-value chunks (down;
// the block scales once) with one load a field, and a warp's loads share whole lines. ETP2/ETP1 down reads whole-block
// GGUF rows as 8-byte aligned words, realigned at the stage that first consumes them. Each stage's CTA_K / 32 chunks are
// decoded from registers. Gate|up: column 2r is row r of the first source (the per-expert table pointer), 2r + 1 row r of
// the second (the per-expert index table, resolved by the kIndexed mode), the interleave of TurboMind's canonical gate|up
// banks; ETP2/ETP1 down starts at the input window's first column (left, a multiple of CTA_K). The stats operand has no
// loads of its own: the weight iterator stores the stats tile through the mainloop's paired Store (mainloop_sm70.h).
//
// Preconditions (checked by the host op and ds41_lattice_moe.Workspace): bank bases 8-byte aligned and bank sizes
// multiples of 8 bytes (an aligned word holding a byte of the bank lies inside it), row bytes < 65536, K a multiple
// of 256 (gate|up), the ETP2/ETP1 window inside the down rows' whole blocks with left a multiple of 64, or the
// 576-value ETP4 window (fragments), whole tiles.
#pragma once

#include <cstdint>

#include "../ds41_expert_planes.cuh"
#include "turbomind/kernels/gemm/arch/config_sm70_s884.h"

namespace ds41kern::rows {

using namespace turbomind;
using namespace turbomind::gemm;

// Bytes [at, at + Bytes) of a row: loaded as 8-byte aligned words, then realigned to 32-bit words of the range.
template <int Bytes>
struct Words {
  static constexpr int kWords = (Bytes + 3) / 4;
  static constexpr int kLoads = (Bytes + 14) / 8;  // aligned 8-byte words covering any misalignment
  static_assert(2 * kLoads >= kWords + 2);
  uint32_t w[2 * kLoads]{};
  int misaligned{};

  __device__ void load(const uint8_t* at)
  {
    misaligned = int(reinterpret_cast<uintptr_t>(at) & 7);
    const auto* words = reinterpret_cast<const unsigned long long*>(at - misaligned);
    PRAGMA_UNROLL
    for (int i = 0; i < kLoads; ++i) {
      if (8 * i < misaligned + Bytes) {
        const unsigned long long v = __ldg(words + i);
        w[2 * i] = uint32_t(v);
        w[2 * i + 1] = uint32_t(v >> 32);
      }
    }
  }

  __device__ void realign()
  {
    const int skip = misaligned >> 2, shift = (misaligned & 3) * 8;
    PRAGMA_UNROLL
    for (int i = 0; i < kWords; ++i) {
      const uint32_t lo = skip ? w[i + 1] : w[i], hi = skip ? w[i + 2] : w[i + 1];
      w[i] = __funnelshift_r(lo, hi, shift);
    }
  }

  template <int O>
  __device__ uint32_t u32() const
  {
    static_assert(O >= 0 && O + 4 <= 4 * kWords + 4);
    if constexpr (O % 4 == 0)
      return w[O / 4];
    else
      return __funnelshift_r(w[O / 4], w[O / 4 + 1], O % 4 * 8);
  }

  template <int O>
  __device__ uint32_t u16() const
  {
    static_assert(O >= 0 && O + 2 <= Bytes);
    if constexpr (O % 4 <= 2)
      return (w[O / 4] >> (O % 4 * 8)) & 0xffffu;
    else
      return u32<O>() & 0xffffu;
  }

  template <int O>
  __device__ uint32_t u8() const
  {
    static_assert(O >= 0 && O < Bytes);
    return (w[O / 4] >> (O % 4 * 8)) & 0xffu;
  }
};

// gguf_prefill_transcode.cuh iq2_packet.
__device__ __forceinline__ uint16_t iq2_packet(uint32_t index, uint32_t signs)
{
  signs |= uint32_t(__popc(signs) & 1) << 7;
  return uint16_t((index & 255) | (signs << 8));
}

// GroupExact<16>::from_fields: four octets' packets and the stats word of one 32-value group from its 8 code
// bytes (indices, then 4 x 7 signs | sub-scale) and the block scale d.
__device__ __forceinline__ void iq2_xxs(uint32_t indices, uint32_t meta, uint32_t d, uint16_t (&packets)[4],
                                        uint32_t (&stats)[1])
{
  PRAGMA_UNROLL
  for (int q = 0; q < 4; ++q) packets[q] = iq2_packet(indices >> (8 * q), (meta >> (7 * q)) & 127);
  stats[0] = d | ((meta >> 28) << 24);
}

// GroupExact<17>::from_fields for the two 16-value groups of one chunk: codes01 / codes23 hold the four 16-bit
// codes, scales the two 4-bit sub-scales (low nibble first).
__device__ __forceinline__ void iq2_xs(uint32_t codes01, uint32_t codes23, uint32_t scales, uint32_t d,
                                       uint16_t (&packets)[4], uint32_t (&stats)[2])
{
  PRAGMA_UNROLL
  for (int h = 0; h < 2; ++h) {
    const uint32_t pair = h ? codes23 : codes01;
    uint32_t high = 0;
    PRAGMA_UNROLL
    for (int q = 0; q < 2; ++q) {
      const uint32_t code = (pair >> (16 * q)) & 0xffffu;
      packets[2 * h + q] = iq2_packet(code, code >> 9);
      high |= ((code >> 8) & 1) << (2 * q);
    }
    stats[h] = d | (high << 16) | (((scales >> (4 * h)) & 15) << 24);
  }
}

// GroupExact<29>::from_fields for the two 16-value groups of one chunk: low = the four low index bytes, nibbles
// = the two (3 high index bits | delta sign) nibble bytes, locals = the groups' two 3-bit local scales (low bits
// first), bits = the block's FP16 scale.
__device__ __forceinline__ void iq1_m(uint32_t low, uint32_t nibbles, uint32_t locals, uint32_t bits,
                                      uint16_t (&packets)[4], uint16_t (&stats)[2])
{
  PRAGMA_UNROLL
  for (int h = 0; h < 2; ++h) {
    const uint32_t local = (locals >> (3 * h)) & 7;
    PRAGMA_UNROLL
    for (int q = 0; q < 2; ++q) {
      const uint32_t high = (nibbles >> (8 * h + 4 * q)) & 15;
      const uint32_t index = (low >> (8 * (2 * h + q))) & 255;
      packets[2 * h + q] = uint16_t(index | ((high & 7) << 8) | (local << 11) | ((high >> 3) << 15));
    }
    stats[h] = uint16_t(bits);
  }
}

template <int Type>
struct ChunkStats {
  static constexpr int kStats = Type == 16 ? 1 : 2;
  using Stat = std::conditional_t<Type == 29, uint16_t, uint32_t>;
};

// ---- whole GGUF rows (down at ETP2/ETP1): one 256-value block per fetch ---------------------------------------

template <int Type>
struct RowFormat;

template <>
struct RowFormat<16>: ChunkStats<16> {  // IQ2_XXS: d, 8 x (4 grid indices, 4 x 7 signs | 4-bit sub-scale)
  static constexpr int kBytes = 66;
  __device__ static uint32_t scale(const Words<kBytes>& b) { return b.u16<0>(); }
  template <int J>
  __device__ static void decode(const Words<kBytes>& b, uint32_t d, uint16_t (&p)[4], Stat (&s)[kStats])
  {
    iq2_xxs(b.u32<2 + 8 * J>(), b.u32<6 + 8 * J>(), d, p, s);
  }
};

template <>
struct RowFormat<17>: ChunkStats<17> {  // IQ2_XS: d, 32 x (9-bit index | 7 signs), 8 bytes of two 4-bit sub-scales
  static constexpr int kBytes = 74;
  __device__ static uint32_t scale(const Words<kBytes>& b) { return b.u16<0>(); }
  template <int J>
  __device__ static void decode(const Words<kBytes>& b, uint32_t d, uint16_t (&p)[4], Stat (&s)[kStats])
  {
    iq2_xs(b.u32<2 + 8 * J>(), b.u32<6 + 8 * J>(), b.u8<66 + J>(), d, p, s);
  }
};

template <>
struct RowFormat<29>: ChunkStats<29> {  // IQ1_M: 32 low indices, 16 nibble bytes, 4 scale words (local scales + FP16 bits)
  static constexpr int kBytes = 56;
  __device__ static uint32_t scale(const Words<kBytes>& b)
  {
    const uint32_t s0 = b.u16<48>(), s1 = b.u16<50>(), s2 = b.u16<52>(), s3 = b.u16<54>();
    return uint16_t((s0 >> 12) | ((s1 >> 8) & 0x00f0) | ((s2 >> 4) & 0x0f00) | (s3 & 0xf000));
  }
  template <int J>
  __device__ static void decode(const Words<kBytes>& b, uint32_t bits, uint16_t (&p)[4], Stat (&s)[kStats])
  {
    iq1_m(b.u32<4 * J>(), b.u16<32 + 2 * J>(), b.u16<48 + 2 * (J / 2)>() >> (6 * (J % 2)), bits, p, s);
  }
};

// Store the stage's packets and stats words of this thread's column c.
template <int CTA_N, int CTA_K, int Chunks, int Stats, class Stat>
__device__ __forceinline__ void store_tiles(char* weights, Stat* stats_tile, const uint16_t (&packets)[Chunks][4],
                                            const Stat (&stats)[Chunks][Stats])
{
  const int c = threadIdx.x;
  auto* tile = reinterpret_cast<uint16_t*>(weights) + c / 32 * (CTA_K * 4) + c % 32;
  PRAGMA_UNROLL
  for (int k = 0; k < Chunks; ++k) {
    PRAGMA_UNROLL
    for (int q = 0; q < 4; ++q) tile[(4 * k + q) * 32] = packets[k][q];
    PRAGMA_UNROLL
    for (int g = 0; g < Stats; ++g) stats_tile[(Stats * k + g) * CTA_N + c] = stats[k][g];
  }
}

// Down at ETP2/ETP1: column n is row n of the per-expert table's rows of whole GGUF blocks, and the rank's input window
// starts left = (stride >> 16) * 32 values into them (a multiple of CTA_K), so the first stage may start inside a block.
// The table's stride low 16 bits are the row bytes.
template <int Type, int CTA_N, int CTA_K, int THREADS>
struct RowsIterator {
  using Format = RowFormat<Type>;
  using Stat = typename Format::Stat;
  static constexpr int kChunks = CTA_K / 32;
  static constexpr int kStagesPerBlock = 256 / CTA_K;
  static constexpr int kStats = Format::kStats;
  static_assert(CTA_N == THREADS && (CTA_K == 32 || CTA_K == 64));

  static constexpr Striding kMode = Striding::kBlocked;
  struct ThreadMap {
    static constexpr int kAccessC = 1;
  };
  using Policy = cache_policy::Default;
  struct Fragments {
    Words<Format::kBytes> block;
    uint32_t scale{};  // the block's FP16 scale bits, at its first stage
  };

  get_pointer_type<uint2_t> smem_data_;
  bool g_mask{true};

  const uint8_t* row_;
  int first_stage_;  // the window's first stage counted from the start of the row
  int fetch_stage_;
  int store_stage_;
  bool active_;

  __device__ RowsIterator(const MatrixData& mat, int2 offset, int2 extent): smem_data_{(char*)nullptr}
  {
    const int n = offset.x + int(threadIdx.x);
    row_ = static_cast<const uint8_t*>(mat.ptr.ptr) + int64_t(n) * (mat.ptr.stride & 0xffff);
    active_ = int(threadIdx.x) < extent.x;
    first_stage_ = (mat.ptr.stride >> 16) * 32 / CTA_K;
    fetch_stage_ = store_stage_ = first_stage_ + offset.y / CTA_K;
  }

  __device__ void ClearSmem() {}

  __device__ void Advance() {}

  // A block's words at its first stage in the window only (the mainloop fetches stage s before storing it and
  // stores stage s - 1 before fetching s, so the previous block is consumed).
  __device__ void Fetch(Fragments& f, bool mask)
  {
    const int stage = fetch_stage_++;
    if ((stage % kStagesPerBlock && stage != first_stage_) || !(mask && active_)) return;
    f.block.load(row_ + stage / kStagesPerBlock * Format::kBytes);
  }

  template <int Local>
  __device__ static void decode(const Fragments& f, uint16_t (&p)[kChunks][4], Stat (&s)[kChunks][kStats])
  {
    Format::template decode<Local * kChunks>(f.block, f.scale, p[0], s[0]);
    if constexpr (kChunks == 2) Format::template decode<Local * kChunks + 1>(f.block, f.scale, p[1], s[1]);
  }

  // Paired Store: the stage's packets into the weight tile and its stats into the stats tile.
  __device__ void Store(Fragments& f, Stat* stats_tile)
  {
    const int stage = store_stage_++;
    const int local = stage % kStagesPerBlock;
    if (local == 0 || stage == first_stage_) {
      f.block.realign();
      f.scale = Format::scale(f.block);
    }
    uint16_t p[kChunks][4]{};
    Stat s[kChunks][kStats]{};
    switch (local) {
      case 0: decode<0>(f, p, s); break;
      case 1: decode<1>(f, p, s); break;
      case 2: decode<2>(f, p, s); break;
      case 3: decode<3>(f, p, s); break;
      case 4: if constexpr (kStagesPerBlock > 4) decode<4>(f, p, s); break;
      case 5: if constexpr (kStagesPerBlock > 5) decode<5>(f, p, s); break;
      case 6: if constexpr (kStagesPerBlock > 6) decode<6>(f, p, s); break;
      default: if constexpr (kStagesPerBlock > 7) decode<7>(f, p, s); break;
    }
    store_tiles<CTA_N, CTA_K>(smem_data_.ptr_, stats_tile, p, s);
  }
};

// ---- banks in the planes' order (gate|up; down at ETP4) ---------------------------------------------------------

using tensorfold::ds41_planes::DownPlanes;
using tensorfold::ds41_planes::GateUpPlanes;
using tensorfold::ds41_planes::iq1_fine;
using tensorfold::ds41_planes::kCodeStride;

// The fields of N chunks: IQ2 codes in w0, w1 (IQ2_XS: the two 4-bit sub-scales in fine); IQ1_M low index bytes in w0,
// nibble bytes in w1.
template <int Type, int N>
struct Chunks: ChunkStats<Type> {
  using typename ChunkStats<Type>::Stat;
  using ChunkStats<Type>::kStats;
  uint32_t w0[N]{}, w1[N]{}, fine[Type == 17 ? N : 1]{};

  // IQ2_XS without a `second`: the caller loads fine.
  __device__ void load(int j, const uint8_t* code, const uint8_t* second)
  {
    if constexpr (Type == 29) {
      w0[j] = __ldg(reinterpret_cast<const uint32_t*>(code));
      w1[j] = __ldg(reinterpret_cast<const uint16_t*>(second));
    }
    else {
      const uint2 v = __ldg(reinterpret_cast<const uint2*>(code));
      w0[j] = v.x, w1[j] = v.y;
      if constexpr (Type == 17)
        if (second) fine[j] = __ldg(second);
    }
  }

  // Chunk J, its block's scale words (planes: IQ2 the FP16 scale; IQ1_M the scale and the sixteen local scales) and
  // `group` (0..7), its 32-value group in that block.
  template <int J>
  __device__ void decode(uint2 scale, int group, uint16_t (&p)[4], Stat (&s)[kStats]) const
  {
    if constexpr (Type == 16) iq2_xxs(w0[J], w1[J], scale.x, p, s);
    if constexpr (Type == 17) iq2_xs(w0[J], w1[J], fine[J], scale.x, p, s);
    if constexpr (Type == 29) iq1_m(w0[J], w1[J], iq1_fine(scale, group), scale.x & 0xffffu, p, s);
  }
};

template <int Type>
__device__ __forceinline__ uint2 load_scale(const uint8_t* at)
{
  if constexpr (Type == 29)
    return __ldg(reinterpret_cast<const uint2*>(at));
  else
    return uint2{__ldg(reinterpret_cast<const uint16_t*>(at)), 0};
}

// Gate|up: column 2r is row r of the per-expert table's bank, 2r + 1 row r of the per-expert index table's (kIndexed:
// resolve() supplies it through MatrixParam::idxs). The table's stride is the bank's tiles (rows / 4).
template <int Type, int CTA_N, int CTA_K, int THREADS>
struct GateUpIterator {
  using Block = Chunks<Type, 8>;
  using Stat = typename Block::Stat;
  static constexpr int kChunks = CTA_K / 32;
  static constexpr int kStagesPerBlock = 256 / CTA_K;
  static constexpr int kStats = Block::kStats;
  static_assert(CTA_N == THREADS && (CTA_K == 32 || CTA_K == 64));

  static constexpr Striding kMode = Striding::kIndexed;
  struct ThreadMap {
    static constexpr int kAccessC = 1;
  };
  using Policy = cache_policy::Default;
  struct Fragments {
    Block block;
    uint2 scale{};
  };

  get_pointer_type<uint2_t> smem_data_;
  bool g_mask{true};

  GateUpPlanes<Type> bank_;
  int row_;
  int fetch_stage_;
  int store_stage_;
  bool active_;

  __device__ GateUpIterator(const MatrixData& mat, int2 offset, int2 extent):
      smem_data_{(char*)nullptr},
      bank_(static_cast<const uint8_t*>((offset.x + int(threadIdx.x)) & 1 ? static_cast<const void*>(mat.idxs)
                                                                          : static_cast<const void*>(mat.ptr.ptr)),
            mat.ptr.stride)
  {
    row_ = (offset.x + int(threadIdx.x)) >> 1;
    active_ = int(threadIdx.x) < extent.x;
    fetch_stage_ = store_stage_ = offset.y / CTA_K;
  }

  __device__ void ClearSmem() {}

  __device__ void Advance() {}

  // A block's fields at its first stage only (the mainloop fetches stage s before storing it and stores stage s - 1
  // before fetching s, so the previous block is consumed).
  __device__ void Fetch(Fragments& f, bool mask)
  {
    const int stage = fetch_stage_++;
    if (stage % kStagesPerBlock || !(mask && active_)) return;
    const int block = stage / kStagesPerBlock;
    const uint8_t* const code = bank_.code(row_, 8 * block);
    const uint8_t* const second = bank_.fine(row_, 8 * block);
    PRAGMA_UNROLL
    for (int j = 0; j < 8; ++j)
      f.block.load(j, code + j * kCodeStride, Type == 17 ? nullptr : second + j * (GateUpPlanes<Type>::second / 32));
    if constexpr (Type == 17) {  // a word a chunk, of its tile's four rows: two loads instead of eight
      const uint4* const words = reinterpret_cast<const uint4*>(second - row_ % GateUpPlanes<Type>::kTileRows);
      const uint4 low = __ldg(words), high = __ldg(words + 1);
      f.block.fine[0] = low.x, f.block.fine[1] = low.y, f.block.fine[2] = low.z, f.block.fine[3] = low.w;
      f.block.fine[4] = high.x, f.block.fine[5] = high.y, f.block.fine[6] = high.z, f.block.fine[7] = high.w;
    }
    f.scale = load_scale<Type>(bank_.scale(row_, block));
  }

  template <int Local>
  __device__ static void decode(const Fragments& f, uint16_t (&p)[kChunks][4], Stat (&s)[kChunks][kStats])
  {
    f.block.template decode<Local * kChunks>(f.scale, Local * kChunks, p[0], s[0]);
    if constexpr (kChunks == 2) f.block.template decode<Local * kChunks + 1>(f.scale, Local * kChunks + 1, p[1], s[1]);
  }

  // Paired Store: the stage's packets into the weight tile and its stats into the stats tile.
  __device__ void Store(Fragments& f, Stat* stats_tile)
  {
    const int local = store_stage_++ % kStagesPerBlock;
    if constexpr (Type == 17)
      if (local == 0) {
        PRAGMA_UNROLL
        for (int j = 0; j < 8; ++j) f.block.fine[j] >>= row_ % GateUpPlanes<Type>::kTileRows * 8;
      }
    uint16_t p[kChunks][4]{};
    Stat s[kChunks][kStats]{};
    switch (local) {
      case 0: decode<0>(f, p, s); break;
      case 1: decode<1>(f, p, s); break;
      case 2: decode<2>(f, p, s); break;
      case 3: decode<3>(f, p, s); break;
      case 4: if constexpr (kStagesPerBlock > 4) decode<4>(f, p, s); break;
      case 5: if constexpr (kStagesPerBlock > 5) decode<5>(f, p, s); break;
      case 6: if constexpr (kStagesPerBlock > 6) decode<6>(f, p, s); break;
      default: if constexpr (kStagesPerBlock > 7) decode<7>(f, p, s); break;
    }
    store_tiles<CTA_N, CTA_K>(smem_data_.ptr_, stats_tile, p, s);
  }
};

constexpr int kRunChunks = 6;  // down chunks per refill (18 = 3 runs; 6 = 6 stages of K32, 3 of K64)

// Down at ETP4: column n is row n of the per-expert table's bank, the 18 chunks (32 values each) of the rank's
// 576-column input window; chunk o is group left / 32 + o of the window's three source blocks. The table's stride is
// left / 32.
template <int Type, int CTA_N, int CTA_K, int THREADS>
struct FragmentIterator {
  using Run = Chunks<Type, kRunChunks>;
  using Planes = DownPlanes<Type>;
  using Stat = typename Run::Stat;
  static constexpr int kChunks = CTA_K / 32;
  static constexpr int kStagesPerRun = kRunChunks / kChunks;
  static constexpr int kStats = Run::kStats;
  static_assert(CTA_N == THREADS && (CTA_K == 32 || CTA_K == 64));

  static constexpr Striding kMode = Striding::kBlocked;
  struct ThreadMap {
    static constexpr int kAccessC = 1;
  };
  using Policy = cache_policy::Default;
  struct Fragments {
    Run run;
    uint2 scales[3]{};
  };

  get_pointer_type<uint2_t> smem_data_;
  bool g_mask{true};

  Planes bank_;
  int row_;
  int left_groups_;
  int fetch_stage_;
  int store_stage_;
  bool active_;

  __device__ FragmentIterator(const MatrixData& mat, int2 offset, int2 extent):
      smem_data_{(char*)nullptr}, bank_(static_cast<const uint8_t*>(mat.ptr.ptr))
  {
    row_ = offset.x + int(threadIdx.x);
    left_groups_ = mat.ptr.stride;
    active_ = int(threadIdx.x) < extent.x;
    fetch_stage_ = store_stage_ = offset.y / CTA_K;
  }

  __device__ void ClearSmem() {}

  __device__ void Advance() {}

  __device__ void Fetch(Fragments& f, bool mask)
  {
    const int stage = fetch_stage_++;
    if (!(mask && active_)) return;
    if (stage == 0) {
      PRAGMA_UNROLL
      for (int b = 0; b < 3; ++b) f.scales[b] = load_scale<Type>(bank_.scale(row_, b));
    }
    if (stage % kStagesPerRun == 0) {
      const int first = stage * kChunks;
      PRAGMA_UNROLL
      for (int j = 0; j < kRunChunks; ++j) f.run.load(j, bank_.code(row_, first + j), bank_.fine(row_, first + j));
    }
  }

  template <int Local>
  __device__ void decode(const Fragments& f, int first, uint16_t (&p)[kChunks][4], Stat (&s)[kChunks][kStats]) const
  {
    const auto chunk = [&]<int J>(int source, uint16_t (&packets)[4], Stat (&stats)[kStats]) {
      const int block = source / 8;
      const uint2 scale = block == 0 ? f.scales[0] : block == 1 ? f.scales[1] : f.scales[2];
      f.run.template decode<J>(scale, source % 8, packets, stats);
    };
    chunk.template operator()<Local * kChunks>(left_groups_ + first, p[0], s[0]);
    if constexpr (kChunks == 2) chunk.template operator()<Local * kChunks + 1>(left_groups_ + first + 1, p[1], s[1]);
  }

  __device__ void Store(Fragments& f, Stat* stats_tile)
  {
    const int stage = store_stage_++;
    const int first = stage * kChunks;
    uint16_t p[kChunks][4]{};
    Stat s[kChunks][kStats]{};
    switch (stage % kStagesPerRun) {
      case 0: decode<0>(f, first, p, s); break;
      case 1: decode<1>(f, first, p, s); break;
      case 2: decode<2>(f, first, p, s); break;
      case 3: if constexpr (kStagesPerRun > 3) decode<3>(f, first, p, s); break;
      case 4: if constexpr (kStagesPerRun > 4) decode<4>(f, first, p, s); break;
      default: if constexpr (kStagesPerRun > 5) decode<5>(f, first, p, s); break;
    }
    store_tiles<CTA_N, CTA_K>(smem_data_.ptr_, stats_tile, p, s);
  }
};

// ---- operands ----------------------------------------------------------------------------------------------------

// The stats operand of the GGUF-byte iterators: shared-memory tile only (written by the weight iterator's Store).
template <class Stat>
struct StatsIterator {
  static constexpr Striding kMode = Striding::kFlat;
  struct ThreadMap {
    static constexpr int kAccessC = 1;
  };
  using Policy = cache_policy::Default;
  using Fragments = int;

  Stat* smem_data_{};
  bool g_mask{true};

  __device__ StatsIterator(const MatrixData&, int2, int2) {}
  __device__ void ClearSmem() {}
  __device__ void Advance() {}
  __device__ void Fetch(Fragments&, bool) {}
  __device__ void Store(Fragments&) {}
};

// The packed shape (CTA_N / 32, CTA_K * 32) of HMMA_884 operand B gives the iterator's CTA_N and CTA_K.
template <int Type, template <int, int, int, int> class WeightIterator>
struct Operand_B_From: sm70_s884::Operand_B_Pack<uint2_t> {
  struct GetGmemIter {
    template <class Operand, class Iterator, class SmemLayout, int M, int K, int WARPS>
    static constexpr auto apply(basic_type<Operand>, basic_type<Iterator>, basic_type<SmemLayout>, pair<M, K>,
                                constant<WARPS>)
    {
      return type_c<WeightIterator<Type, M * 32, K / 32, WARPS * WARP_SIZE>>;
    }
  };
};

template <class Stat>
struct Operand_V_Rows: sm70_s884::Operand_V_Pack<Stat> {
  struct GetGmemIter {
    template <class... Args>
    static constexpr auto apply(Args...)
    {
      return type_c<StatsIterator<Stat>>;
    }
  };
};

// Config_GgufLattice<Type, Group, kColMajor, 0, true, Tc> with the padded activation rows of ds41kern_variants.cuh
// and a weight operand that reads the GGUF fields.
template <int Type, int Group, class OperandB, class Tc>
using ConfigFor = sm70_s884::Sm70_s884<sm70_s884::Operand_A_BatchPadded<half>, Transform_Default, VoidOperand,
                                       OperandB, Transform_HMMA_SM70_Lattice<Type, Group, 1, true>,
                                       Operand_V_Rows<typename ChunkStats<Type>::Stat>, kRowMajor, Tc, kColMajor, 0>;

template <int Type, int Group, class Tc>
using Config = ConfigFor<Type, Group, Operand_B_From<Type, GateUpIterator>, Tc>;

template <int Type, int Group>
using DownRowConfig = ConfigFor<Type, Group, Operand_B_From<Type, RowsIterator>, half>;

template <int Type, int Group>
using FragmentConfig = ConfigFor<Type, Group, Operand_B_From<Type, FragmentIterator>, half>;

}  // namespace ds41kern::rows
