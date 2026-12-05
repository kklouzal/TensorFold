// SPDX-License-Identifier: Apache-2.0
// TensorFold: TurboMind sm70 lattice operands that read DeepSeek-V4.1 routed-expert weights straight from their
// original GGUF bytes (IQ2_XXS / IQ2_XS / IQ1_M), so prefill needs no per-call transcode into a canonical bank.
//
// A weight iterator writes exactly the shared-memory tiles the canonical bank's iterators would have copied: per
// stage the exact lattice packets at ((n / 32) * CTA_K / 8 + k8) * 32 + n % 32 and the stats words at
// g * CTA_N + n (gguf_prefill_transcode.cuh GroupExact's encodings, the same expressions), so the transform, the MMA
// and the K order are the canonical path's and the products are bitwise equal.
//
// Each thread owns one output column (CTA_N == threads). It loads the bytes of the next stages of its row as
// 8-byte aligned words (whole rows: one 256-value block per 256 / CTA_K stages; down fragments: the block scales once
// and the fields of six 32-value chunks per refill), realigns them to 32-bit words at the stage that consumes them,
// and decodes each stage's CTA_K / 32 chunks with compile-time byte offsets. Gate|up: column 2r is row r of the
// first source (the per-expert table pointer), 2r + 1 row r of the second (the per-expert index table, resolved by
// the kIndexed mode), the interleave of TurboMind's canonical gate|up banks; ETP2/ETP1 down reads whole-block rows
// from the input window's first column (left, a multiple of CTA_K). The stats operand has no loads of
// its own: the weight iterator stores the stats tile through the mainloop's paired Store (mainloop_sm70.h).
//
// Preconditions (checked by the host op and ds41_lattice_moe.Workspace): bank bases 8-byte aligned and bank sizes
// multiples of 8 bytes (an aligned word holding a byte of the bank lies inside it), row bytes < 65536, K a multiple
// of 256 (gate|up), the ETP2/ETP1 window inside the down rows' whole blocks with left a multiple of 64, or the
// 576-value ETP4 window (fragments), whole tiles.
#pragma once

#include <cstdint>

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
// = the two (3 high index bits | delta sign) nibble bytes, scale_word = the 16-bit word of the groups' 3-bit local
// scales, sub0 = the first group's index within its block, bits = the block's FP16 scale.
__device__ __forceinline__ void iq1_m(uint32_t low, uint32_t nibbles, uint32_t scale_word, int sub0, uint32_t bits,
                                      uint16_t (&packets)[4], uint16_t (&stats)[2])
{
  PRAGMA_UNROLL
  for (int h = 0; h < 2; ++h) {
    const uint32_t local = (scale_word >> (3 * ((sub0 + h) % 4))) & 7;
    PRAGMA_UNROLL
    for (int q = 0; q < 2; ++q) {
      const uint32_t high = (nibbles >> (8 * h + 4 * q)) & 15;
      const uint32_t index = (low >> (8 * (2 * h + q))) & 255;
      packets[2 * h + q] = uint16_t(index | ((high & 7) << 8) | (local << 11) | ((high >> 3) << 15));
    }
    stats[h] = uint16_t(bits);
  }
}

__device__ __forceinline__ uint32_t iq1_bits(uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3)
{
  return uint16_t((s0 >> 12) | ((s1 >> 8) & 0x00f0) | ((s2 >> 4) & 0x0f00) | (s3 & 0xf000));
}

// ---- whole GGUF rows (gate|up): one 256-value block per fetch -------------------------------------------------

template <int Type>
struct RowFormat;

template <>
struct RowFormat<16> {  // IQ2_XXS: d, 8 x (4 grid indices, 4 x 7 signs | 4-bit sub-scale)
  static constexpr int kBytes = 66, kStats = 1;
  using Stat = uint32_t;
  __device__ static uint32_t scale(const Words<kBytes>& b) { return b.u16<0>(); }
  template <int J>
  __device__ static void decode(const Words<kBytes>& b, uint32_t d, uint16_t (&p)[4], Stat (&s)[kStats])
  {
    iq2_xxs(b.u32<2 + 8 * J>(), b.u32<6 + 8 * J>(), d, p, s);
  }
};

template <>
struct RowFormat<17> {  // IQ2_XS: d, 32 x (9-bit index | 7 signs), 8 bytes of two 4-bit sub-scales
  static constexpr int kBytes = 74, kStats = 2;
  using Stat = uint32_t;
  __device__ static uint32_t scale(const Words<kBytes>& b) { return b.u16<0>(); }
  template <int J>
  __device__ static void decode(const Words<kBytes>& b, uint32_t d, uint16_t (&p)[4], Stat (&s)[kStats])
  {
    iq2_xs(b.u32<2 + 8 * J>(), b.u32<6 + 8 * J>(), b.u8<66 + J>(), d, p, s);
  }
};

template <>
struct RowFormat<29> {  // IQ1_M: 32 low indices, 16 nibble bytes, 4 scale words (local scales + FP16 bits)
  static constexpr int kBytes = 56, kStats = 2;
  using Stat = uint16_t;
  __device__ static uint32_t scale(const Words<kBytes>& b)
  {
    return iq1_bits(b.u16<48>(), b.u16<50>(), b.u16<52>(), b.u16<54>());
  }
  template <int J>
  __device__ static void decode(const Words<kBytes>& b, uint32_t bits, uint16_t (&p)[4], Stat (&s)[kStats])
  {
    iq1_m(b.u32<4 * J>(), b.u16<32 + 2 * J>(), b.u16<48 + 2 * (J / 2)>(), 2 * J % 4, bits, p, s);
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

// Pair (gate|up): column 2r is row r of the per-expert table's rows, 2r + 1 row r of the per-expert index table
// (kIndexed). Otherwise (down at ETP2/ETP1, whole GGUF blocks covering the rank's input window): column n is row n of
// the per-expert table's rows, and the window starts left = (stride >> 16) * 32 values into them (a multiple of
// CTA_K), so the first stage may start inside a block. The table's stride low 16 bits are the row bytes.
template <int Type, int CTA_N, int CTA_K, int THREADS, bool Pair>
struct RowsIterator {
  using Format = RowFormat<Type>;
  using Stat = typename Format::Stat;
  static constexpr int kChunks = CTA_K / 32;
  static constexpr int kStagesPerBlock = 256 / CTA_K;
  static constexpr int kStats = Format::kStats;
  static_assert(CTA_N == THREADS && (CTA_K == 32 || CTA_K == 64));

  // kIndexed: resolve() supplies the second per-expert base (gate|up) through MatrixParam::idxs.
  static constexpr Striding kMode = Pair ? Striding::kIndexed : Striding::kBlocked;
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
    const auto* first = static_cast<const uint8_t*>(mat.ptr.ptr);
    const int64_t row_bytes = mat.ptr.stride & 0xffff;
    if constexpr (Pair) {
      const auto* second = reinterpret_cast<const uint8_t*>(mat.idxs);
      row_ = ((n & 1) ? second : first) + int64_t(n >> 1) * row_bytes;
    }
    else {
      row_ = first + int64_t(n) * row_bytes;
    }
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

// ---- compact ETP4 down fragments (ds41_down_fragments.cuh Layout<Type>) ---------------------------------------
// A row holds the 18 chunks (32 values each) of the rank's 576-column input window: per chunk ordinal o its codes
// (IQ2_XS: and its local sub-scale byte; IQ1_M: low index bytes and nibble bytes) plus the window's three source
// block scales; chunk o's source group is left / 32 + o, its block (left / 32 + o) / 8. Rows are 2-byte (150),
// 8-byte (168) or 4-byte (132) aligned.

constexpr int kRunChunks = 6;  // chunks per refill (18 = 3 runs; 6 = 6 stages of K32, 3 of K64)

template <int Type>
struct FragmentFormat;

template <>
struct FragmentFormat<16> {  // codes 18 x 8 at 0, block scales 3 x 2 at 144
  static constexpr int kStats = 1;
  using Stat = uint32_t;
  using Header = Words<6>;
  struct Run {
    Words<8 * kRunChunks> codes;
  };
  __device__ static void header(Header& h, const uint8_t* row) { h.load(row + 144); }
  __device__ static void run(Run& r, const uint8_t* row, int first) { r.codes.load(row + 8 * first); }
  __device__ static void realign(Run& r) { r.codes.realign(); }
  template <int J>
  __device__ static void decode(const Run& r, const Header& h, int source, uint16_t (&p)[4], Stat (&s)[kStats])
  {
    const int block = source / 8;
    const uint32_t d = block == 0 ? h.u16<0>() : block == 1 ? h.u16<2>() : h.u16<4>();
    iq2_xxs(r.codes.u32<8 * J>(), r.codes.u32<8 * J + 4>(), d, p, s);
  }
};

template <>
struct FragmentFormat<17> {  // codes 18 x 8 at 0, block scales 3 x 2 at 144, local sub-scale bytes 18 x 1 at 150
  static constexpr int kStats = 2;
  using Stat = uint32_t;
  using Header = Words<6>;
  struct Run {
    Words<8 * kRunChunks> codes;
    Words<kRunChunks> scales;
  };
  __device__ static void header(Header& h, const uint8_t* row) { h.load(row + 144); }
  __device__ static void run(Run& r, const uint8_t* row, int first)
  {
    r.codes.load(row + 8 * first);
    r.scales.load(row + 150 + first);
  }
  __device__ static void realign(Run& r)
  {
    r.codes.realign();
    r.scales.realign();
  }
  template <int J>
  __device__ static void decode(const Run& r, const Header& h, int source, uint16_t (&p)[4], Stat (&s)[kStats])
  {
    const int block = source / 8;
    const uint32_t d = block == 0 ? h.u16<0>() : block == 1 ? h.u16<2>() : h.u16<4>();
    iq2_xs(r.codes.u32<8 * J>(), r.codes.u32<8 * J + 4>(), r.scales.u8<J>(), d, p, s);
  }
};

template <>
struct FragmentFormat<29> {  // block scales 3 x 8 at 0, low indices 18 x 4 at 24, nibble bytes 18 x 2 at 96
  static constexpr int kStats = 2;
  using Stat = uint16_t;
  using Header = Words<24>;
  struct Run {
    Words<4 * kRunChunks> low;
    Words<2 * kRunChunks> nibbles;
  };
  __device__ static void header(Header& h, const uint8_t* row) { h.load(row); }
  __device__ static void run(Run& r, const uint8_t* row, int first)
  {
    r.low.load(row + 24 + 4 * first);
    r.nibbles.load(row + 96 + 2 * first);
  }
  __device__ static void realign(Run& r)
  {
    r.low.realign();
    r.nibbles.realign();
  }
  template <int J>
  __device__ static void decode(const Run& r, const Header& h, int source, uint16_t (&p)[4], Stat (&s)[kStats])
  {
    // The block's four scale words: h.w[2 * block], h.w[2 * block + 1] (two per 32-bit word).
    const int block = source / 8;
    const uint32_t a = block == 0 ? h.w[0] : block == 1 ? h.w[2] : h.w[4];
    const uint32_t b = block == 0 ? h.w[1] : block == 1 ? h.w[3] : h.w[5];
    const uint32_t bits = iq1_bits(a & 0xffffu, a >> 16, b & 0xffffu, b >> 16);
    const int sub0 = 2 * (source % 8);  // the chunk's first 16-value group within its block
    const uint32_t scale_word = (sub0 / 4 == 0 ? a : sub0 / 4 == 1 ? a >> 16 : sub0 / 4 == 2 ? b : b >> 16) & 0xffffu;
    iq1_m(r.low.u32<4 * J>(), r.nibbles.u16<2 * J>(), scale_word, sub0, bits, p, s);
  }
};

template <int Type, int CTA_N, int CTA_K, int THREADS>
struct FragmentIterator {
  using Format = FragmentFormat<Type>;
  using Stat = typename Format::Stat;
  static constexpr int kChunks = CTA_K / 32;
  static constexpr int kStagesPerRun = kRunChunks / kChunks;
  static constexpr int kStats = Format::kStats;
  static_assert(CTA_N == THREADS && (CTA_K == 32 || CTA_K == 64));

  static constexpr Striding kMode = Striding::kBlocked;
  struct ThreadMap {
    static constexpr int kAccessC = 1;
  };
  using Policy = cache_policy::Default;
  struct Fragments {
    typename Format::Run run;
    typename Format::Header header;
  };

  get_pointer_type<uint2_t> smem_data_;
  bool g_mask{true};

  const uint8_t* row_;
  int left_groups_;
  int fetch_stage_;
  int store_stage_;
  bool active_;

  // mat.ptr: the expert's fragment rows and (row bytes | left / 32 << 16) (ds41_lattice_moe.Workspace.fragments).
  __device__ FragmentIterator(const MatrixData& mat, int2 offset, int2 extent): smem_data_{(char*)nullptr}
  {
    const int n = offset.x + int(threadIdx.x);
    left_groups_ = mat.ptr.stride >> 16;
    row_ = static_cast<const uint8_t*>(mat.ptr.ptr) + int64_t(n) * (mat.ptr.stride & 0xffff);
    active_ = int(threadIdx.x) < extent.x;
    fetch_stage_ = store_stage_ = offset.y / CTA_K;
  }

  __device__ void ClearSmem() {}

  __device__ void Advance() {}

  __device__ void Fetch(Fragments& f, bool mask)
  {
    const int stage = fetch_stage_++;
    if (!(mask && active_)) return;
    if (stage == 0) Format::header(f.header, row_);
    if (stage % kStagesPerRun == 0) Format::run(f.run, row_, stage * kChunks);
  }

  template <int Local>
  __device__ void decode(const Fragments& f, int first, uint16_t (&p)[kChunks][4], Stat (&s)[kChunks][kStats]) const
  {
    const int source = left_groups_ + first;
    Format::template decode<Local * kChunks>(f.run, f.header, source, p[0], s[0]);
    if constexpr (kChunks == 2) Format::template decode<Local * kChunks + 1>(f.run, f.header, source + 1, p[1], s[1]);
  }

  __device__ void Store(Fragments& f, Stat* stats_tile)
  {
    const int stage = store_stage_++;
    const int local = stage % kStagesPerRun;
    if (stage == 0) f.header.realign();
    if (local == 0) Format::realign(f.run);
    uint16_t p[kChunks][4]{};
    Stat s[kChunks][kStats]{};
    const int first = stage * kChunks;
    switch (local) {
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
template <int Type, bool Pair>
struct Operand_B_Rows: sm70_s884::Operand_B_Pack<uint2_t> {
  struct GetGmemIter {
    template <class Operand, class Iterator, class SmemLayout, int M, int K, int WARPS>
    static constexpr auto apply(basic_type<Operand>, basic_type<Iterator>, basic_type<SmemLayout>, pair<M, K>,
                                constant<WARPS>)
    {
      return type_c<RowsIterator<Type, M * 32, K / 32, WARPS * WARP_SIZE, Pair>>;
    }
  };
};

template <int Type>
struct Operand_B_Fragments: sm70_s884::Operand_B_Pack<uint2_t> {
  struct GetGmemIter {
    template <class Operand, class Iterator, class SmemLayout, int M, int K, int WARPS>
    static constexpr auto apply(basic_type<Operand>, basic_type<Iterator>, basic_type<SmemLayout>, pair<M, K>,
                                constant<WARPS>)
    {
      return type_c<FragmentIterator<Type, M * 32, K / 32, WARPS * WARP_SIZE>>;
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
// and a weight operand that reads the original GGUF bytes.
template <int Type, int Group, class OperandB, class Tc>
using ConfigFor = sm70_s884::Sm70_s884<sm70_s884::Operand_A_BatchPadded<half>, Transform_Default, VoidOperand,
                                       OperandB, Transform_HMMA_SM70_Lattice<Type, Group, 1, true>,
                                       Operand_V_Rows<typename RowFormat<Type>::Stat>, kRowMajor, Tc, kColMajor, 0>;

template <int Type, int Group, class Tc>
using Config = ConfigFor<Type, Group, Operand_B_Rows<Type, true>, Tc>;

template <int Type, int Group>
using DownRowConfig = ConfigFor<Type, Group, Operand_B_Rows<Type, false>, half>;

template <int Type, int Group>
using FragmentConfig = ConfigFor<Type, Group, Operand_B_Fragments<Type>, half>;

}  // namespace ds41kern::rows
