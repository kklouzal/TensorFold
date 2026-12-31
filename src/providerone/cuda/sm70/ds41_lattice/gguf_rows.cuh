// SPDX-License-Identifier: Apache-2.0
// ProviderOne: TurboMind sm70 weight operands that read DeepSeek-V4.1 routed-expert weights straight from their GGUF
// fields (IQ2_XXS / IQ2_XS / IQ1_M) into the registers of the threads that multiply them: no per-call transcode, no
// weight tile in shared memory.
//
// Each thread multiplies one output column (CTA_N == threads; within a warp the lanes are HMMA_884's permutation of its
// 32 columns), so its iterator loads that column's fields itself and keeps a stage's CTA_K / 32 chunks of 32 values
// (Held); Transform_HMMA_SM70_LatticeExact::apply decodes them packet by packet. A warp's 32 addresses are those of 32
// neighbouring columns, so its loads share whole lines.
//
// Gate|up and ETP4 down banks hold the GGUF fields as planes (../ds41_expert_planes.cuh), one load a field; ETP2 / ETP1
// down reads whole-block GGUF rows as 8-byte aligned words, realigned at the stage that first consumes them. Gate|up:
// column 2r is row r of the first source (the per-expert table pointer), 2r + 1 row r of the second (the per-expert
// index table, resolved by the kIndexed mode). ETP2 / ETP1 down starts at the input window's first column (left, a
// multiple of CTA_K).
//
// Preconditions (checked by the host op and ds41_lattice_moe.Tables): bank bases 8-byte aligned, whole tiles, and
//   planes: K a multiple of 256 (gate|up) or the 576-value ETP4 window (down);
//   whole-block rows: bank sizes multiples of 8 bytes (an aligned word holding a byte of the bank lies inside it), row
//   bytes < 65536, the ETP2/ETP1 window inside the rows' blocks with left a multiple of 64.
#pragma once

#include <cstdint>

#include "../ds41_expert_planes.cuh"
#include "turbomind/kernels/gemm/arch/config_sm70_s884.h"

namespace ds41kern::rows {

using namespace turbomind;
using namespace turbomind::gemm;

// The column of its CTA's tile this thread multiplies.
__device__ __forceinline__ int tile_column()
{
  return SmemCopy_MMA_884_B<uint2_t>::unique(threadIdx.x, threadIdx.x / WARP_SIZE).x;
}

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

// ---- whole GGUF rows (down at ETP2/ETP1): one 256-value block per fetch ---------------------------------------

// scale: the block's scale as LatticeFields holds it; field<J>: chunk J of the block into place j.
template <int Type>
struct RowFormat;

template <>
struct RowFormat<16> {  // IQ2_XXS: d, 8 x (4 grid indices, 4 x 7 signs | 4-bit sub-scale)
  static constexpr int kBytes = 66;
  __device__ static uint32_t scale(const Words<kBytes>& b) { return b.u16<0>(); }
  template <int J, class Held>
  __device__ static void field(const Words<kBytes>& b, Held& held, int j)
  {
    held.low[j] = b.u32<2 + 8 * J>(), held.high[j] = b.u32<6 + 8 * J>();
  }
};

template <>
struct RowFormat<17> {  // IQ2_XS: d, 32 x (9-bit index | 7 signs), 8 bytes of two 4-bit sub-scales
  static constexpr int kBytes = 74;
  __device__ static uint32_t scale(const Words<kBytes>& b) { return b.u16<0>(); }
  template <int J, class Held>
  __device__ static void field(const Words<kBytes>& b, Held& held, int j)
  {
    held.low[j] = b.u32<2 + 8 * J>(), held.high[j] = b.u32<6 + 8 * J>(), held.sub[j] = b.u8<66 + J>();
  }
};

template <>
struct RowFormat<29> {  // IQ1_M: 32 low indices, 16 nibble bytes, 4 scale words (local scales + FP16 bits)
  static constexpr int kBytes = 56;
  __device__ static uint32_t scale(const Words<kBytes>& b)
  {
    const uint32_t s0 = b.u16<48>(), s1 = b.u16<50>(), s2 = b.u16<52>(), s3 = b.u16<54>();
    return uint16_t((s0 >> 12) | ((s1 >> 8) & 0x00f0) | ((s2 >> 4) & 0x0f00) | (s3 & 0xf000));
  }
  template <int J, class Held>
  __device__ static void field(const Words<kBytes>& b, Held& held, int j)
  {
    held.low[j] = b.u32<4 * J>(), held.high[j] = b.u16<32 + 2 * J>();
    held.sub[j] = b.u16<48 + 2 * (J / 2)>() >> (6 * (J % 2));
  }
};

// Runs with<Local>() for the stage `local` of the kStages that one fetch covers.
template <int kStages, class With>
__device__ __forceinline__ void with_stage(int local, With&& with)
{
  switch (local) {
    case 0: with.template operator()<0>(); break;
    case 1: if constexpr (kStages > 1) with.template operator()<1>(); break;
    case 2: if constexpr (kStages > 2) with.template operator()<2>(); break;
    case 3: if constexpr (kStages > 3) with.template operator()<3>(); break;
    case 4: if constexpr (kStages > 4) with.template operator()<4>(); break;
    case 5: if constexpr (kStages > 5) with.template operator()<5>(); break;
    case 6: if constexpr (kStages > 6) with.template operator()<6>(); break;
    default: if constexpr (kStages > 7) with.template operator()<7>(); break;
  }
}

// What the iterators share with the mainloop: no shared-memory tile (smem_data_ is only assigned).
struct HeldOperand {
  struct ThreadMap {
    static constexpr int kAccessC = 1;
  };
  using Policy = cache_policy::Default;
  get_pointer_type<uint2_t> smem_data_{(char*)nullptr};
  bool g_mask{true};
  __device__ void ClearSmem() {}
  __device__ void Advance() {}
};

// Down at ETP2/ETP1: column n is row n of the per-expert table's rows of whole GGUF blocks, and the rank's input window
// starts left = (stride >> 16) * 32 values into them (a multiple of CTA_K), so the first stage may start inside a block.
// The table's stride low 16 bits are the row bytes.
template <int Type, int CTA_N, int CTA_K, int THREADS>
struct RowsIterator: HeldOperand {
  using Format = RowFormat<Type>;
  static constexpr int kChunks = CTA_K / 32;
  static constexpr int kStages = 256 / CTA_K;  // of a block
  static_assert(CTA_N == THREADS && (CTA_K == 32 || CTA_K == 64));

  static constexpr Striding kMode = Striding::kBlocked;
  struct Fragments {
    Words<Format::kBytes> block;
    uint32_t scale{};
  };
  using Held = LatticeFields<Type, kChunks>;
  Held held_;

  const uint8_t* row_;
  int first_stage_;  // the window's first stage counted from the start of the row
  int fetch_stage_;
  int store_stage_;
  bool active_;

  __device__ RowsIterator(const MatrixData& mat, int2 offset, int2 extent)
  {
    const int n = tile_column();
    row_ = static_cast<const uint8_t*>(mat.ptr.ptr) + int64_t(offset.x + n) * (mat.ptr.stride & 0xffff);
    active_ = n < extent.x;
    first_stage_ = (mat.ptr.stride >> 16) * 32 / CTA_K;
    fetch_stage_ = store_stage_ = first_stage_ + offset.y / CTA_K;
  }

  // A block's words at its first stage in the window only (the mainloop fetches stage s before storing it and
  // stores stage s - 1 before fetching s, so the previous block is consumed).
  __device__ void Fetch(Fragments& f, bool mask)
  {
    const int stage = fetch_stage_++;
    if ((stage % kStages && stage != first_stage_) || !(mask && active_)) return;
    f.block.load(row_ + stage / kStages * Format::kBytes);
  }

  __device__ void Store(Fragments& f)
  {
    const int stage = store_stage_++;
    if (stage % kStages == 0 || stage == first_stage_) {
      f.block.realign();
      f.scale = Format::scale(f.block);
    }
    held_.scale = f.scale;
    with_stage<kStages>(stage % kStages, [&]<int Local>() {
      Format::template field<Local * kChunks>(f.block, held_, 0);
      if constexpr (kChunks == 2) Format::template field<Local * kChunks + 1>(f.block, held_, 1);
    });
  }
};

// ---- banks in the planes' order (gate|up; down at ETP4) ---------------------------------------------------------

using providerone::ds41_planes::DownPlanes;
using providerone::ds41_planes::GateUpPlanes;
using providerone::ds41_planes::iq1_fine;

// Chunks come kLoaded at a time, with their block's scales: a block's eight of IQ1_M gate|up, else a stage's own.
//
// Gate|up (kIndexed): column 2r is row r of the per-expert table's bank, 2r + 1 row r of the per-expert index table's
// (resolve() supplies it through MatrixParam::idxs); the table's stride is the bank's tiles (rows / 4).
// Down at ETP4 (kBlocked): column n is row n of the per-expert table's bank, the 18 chunks of the rank's 576-column input
// window; the table's stride is the chunks before it in the first source block (even: a stage lies in one block).
template <int Type, class Planes, int CTA_N, int CTA_K, int THREADS>
struct PlanesIterator: HeldOperand {
  static constexpr bool kGateUp = std::is_same_v<Planes, GateUpPlanes<Type>>;
  static constexpr int kChunks = CTA_K / 32;
  static constexpr int kLoaded = kGateUp && Type == 29 ? 8 : kChunks, kStages = kLoaded / kChunks;
  static_assert(CTA_N == THREADS && (CTA_K == 32 || CTA_K == 64));

  static constexpr Striding kMode = kGateUp ? Striding::kIndexed : Striding::kBlocked;
  struct Fragments {  // LatticeFields' low, high and (IQ2_XS) sub; IQ1_M's scales: the block's FP16 scale and sixteen sub-scales
    uint32_t low[kLoaded]{}, high[kLoaded]{}, sub[Type == 17 ? kLoaded : 1]{};
    std::conditional_t<Type == 29, uint2, uint16_t> scale{};
  };
  using Held = LatticeFields<Type, kChunks>;
  Held held_;

  Planes bank_;
  int row_;
  int before_{};  // chunks of the first source block before the window
  int fetch_stage_;
  int store_stage_;
  bool active_;

  __device__ PlanesIterator(const MatrixData& mat, int2 offset, int2 extent): bank_(bank(mat, offset.x + tile_column()))
  {
    const int column = offset.x + tile_column();
    row_ = kGateUp ? column >> 1 : column;
    if constexpr (!kGateUp) before_ = mat.ptr.stride;
    active_ = tile_column() < extent.x;
    fetch_stage_ = store_stage_ = offset.y / CTA_K;
  }

  __device__ static Planes bank(const MatrixData& mat, int column)
  {
    if constexpr (kGateUp)
      return Planes(static_cast<const uint8_t*>(column & 1 ? static_cast<const void*>(mat.idxs)
                                                          : static_cast<const void*>(mat.ptr.ptr)),
                    mat.ptr.stride);
    else
      return Planes(static_cast<const uint8_t*>(mat.ptr.ptr));
  }

  // (The mainloop fetches stage s before storing it and stores stage s - 1 before fetching s: what was loaded is consumed.)
  __device__ void Fetch(Fragments& f, bool mask)
  {
    const int stage = fetch_stage_++, first = stage * kChunks;
    if (stage % kStages || !(mask && active_)) return;
    PRAGMA_UNROLL
    for (int j = 0; j < kLoaded; ++j) {
      const uint8_t* const code = bank_.code(row_, first + j);
      if constexpr (Type == 29) {
        f.low[j] = __ldg(reinterpret_cast<const uint32_t*>(code));
        f.high[j] = __ldg(reinterpret_cast<const uint16_t*>(bank_.fine(row_, first + j)));
      }
      else {
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(code));
        f.low[j] = v.x, f.high[j] = v.y;
        if constexpr (Type == 17) f.sub[j] = __ldg(bank_.fine(row_, first + j));
      }
    }
    f.scale = __ldg(reinterpret_cast<const decltype(f.scale)*>(bank_.scale(row_, (before_ + first) / 8)));
  }

  __device__ void Store(Fragments& f)
  {
    const int stage = store_stage_++, group = (before_ + stage * kChunks) % 8;  // the stage's first chunk's place in the block
    with_stage<kStages>(stage % kStages, [&]<int Local>() {
      PRAGMA_UNROLL
      for (int j = 0; j < kChunks; ++j) {
        constexpr int first = Local * kChunks;
        held_.low[j] = f.low[first + j], held_.high[j] = f.high[first + j];
        if constexpr (Type == 17) held_.sub[j] = f.sub[first + j];
        if constexpr (Type == 29) held_.sub[j] = iq1_fine(f.scale, group + j);
      }
    });
    if constexpr (Type == 29) held_.scale = f.scale.x;
    else held_.scale = f.scale;
  }
};

template <int Type, int CTA_N, int CTA_K, int THREADS>
using GateUpIterator = PlanesIterator<Type, GateUpPlanes<Type>, CTA_N, CTA_K, THREADS>;

template <int Type, int CTA_N, int CTA_K, int THREADS>
using DownIterator = PlanesIterator<Type, DownPlanes<Type>, CTA_N, CTA_K, THREADS>;

// ---- operands ----------------------------------------------------------------------------------------------------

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

// The grouped GEMM of FP16 activations (their shared-memory rows padded by 8 halves: SmemCopy_MMA_884_A's threads then
// meet no bank twice) and GGUF-field weights, output Tc.
template <int Type, template <int, int, int, int> class WeightIterator, class Tc>
using Config = sm70_s884::Sm70_s884<sm70_s884::Operand_A_BatchPadded<half>, Transform_Default, VoidOperand,
                                    Operand_B_From<Type, WeightIterator>, Transform_HMMA_SM70_LatticeExact<Type>,
                                    VoidOperand, kRowMajor, Tc, kColMajor, 0>;

}  // namespace ds41kern::rows
