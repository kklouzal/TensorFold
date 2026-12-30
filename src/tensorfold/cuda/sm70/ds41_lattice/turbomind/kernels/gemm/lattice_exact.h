// SPDX-License-Identifier: Apache-2.0
// TensorFold: the exact-sub-scale decode of the IQ2_XXS / IQ2_XS / IQ1_M lattices for the sm70 mainloop. A weight is
// sign * magnitude * (2 l + 1) (exact in FP16) * scale, rounded once. The weights under one sub-scale l have three
// magnitudes (IQ2: 8, 25 and 43 eighths; IQ1_M: -1, 0 and 1 plus the packet's +-1/8), so their three products are
// rounded once a group and PRMT picks a weight pair's two halves out of them: the codebook in shared memory holds a
// selector byte (byte 2 j + 1, byte 2 j) for each value j. Bitwise the values multiplied one by one.
//
// packet, 8 weights: index | signs << 8 (IQ2), index | l << 11 | negative delta << 15 (IQ1_M). stats, a group: FP16
// scale | l << 24, IQ2_XS with its packets' ninth index bits at 16 and 18 (gguf_prefill_transcode.cuh, GroupExact).
#pragma once
#include "lattice_codebooks.h"
#include "types.h"
#include "../core/array.h"
namespace turbomind::gemm {

template<int Type, int GroupSize>
struct Transform_HMMA_SM70_LatticeExact {
  static_assert((Type == 16 && GroupSize == 32) || ((Type == 17 || Type == 29) && GroupSize == 16));
  using Codebook = LatticeCodebook<Type>;
  static constexpr bool kTernary = Type == 29;
  static constexpr int kSubScales = kTernary ? 32 : 16;  // l, with IQ1_M's delta sign above it
  static constexpr int kCodebookBytes = Codebook::kBytes + 8 * kSubScales;
  static constexpr auto kQuantType = static_cast<QuantType>(8 + (Type == 16 ? 0 : Type == 17 ? 1 : 6));

  // The group's three weights, kept over its packets.
  struct State { uint32_t low, high; };

  // Written before the operands' first barrier, which publishes it.
  template<bool PublishAtOperandBarrier>
  __device__ static void initialize(uint8_t* shared) {
    static_assert(PublishAtOperandBarrier);
    auto* const words = reinterpret_cast<uint32_t*>(shared);
    for (int i = threadIdx.x; i < Codebook::kBytes / 4; i += blockDim.x) {
      const uint32_t v = Codebook::word(i);  // value + 128, a byte each
      const uint32_t j = kTernary ? v - 0x7f7f7f7fU : ((v - 0x88888888U) >> 4) & 0x03030303U;
      words[i] = j * 0x22U + 0x10101010U;
    }
    for (int i = threadIdx.x; i < 2 * kSubScales; i += blockDim.x) {
      const int l = i / 2 % (kTernary ? 8 : 16);
      const float scale = float(2 * l + 1), delta = i / 2 >= 8 + 8 * kTernary ? -0.125f : 0.125f;
      const float first = kTernary ? delta + (i & 1 ? 1.f : -1.f) : i & 1 ? 5.375f : 1.f;
      const float second = i & 1 ? 0.f : kTernary ? delta : 3.125f;
      const half2 pair = __floats2half2_rn(first * scale, second * scale);  // exact
      words[Codebook::kBytes / 4 + i] = reinterpret_cast<const uint32_t&>(pair);
    }
  }

  __device__ static State magnitudes(const uint8_t* shared, uint32_t offset, uint32_t scale) {
    const uint2 base = *reinterpret_cast<const uint2*>(shared + Codebook::kBytes + offset);
    const uint32_t factor = (scale & 65535U) | (scale << 16);
    const half2 low = __hmul2(reinterpret_cast<const half2&>(base.x), reinterpret_cast<const half2&>(factor));
    const half2 high = __hmul2(reinterpret_cast<const half2&>(base.y), reinterpret_cast<const half2&>(factor));
    return {reinterpret_cast<const uint32_t&>(low), reinterpret_cast<const uint32_t&>(high)};
  }

  // The same from a column's GGUF fields in its thread's registers (gguf_rows.cuh, Fields): packet k of a stage.
  struct FieldState { uint32_t low, high, signs; };

  // Bit 7 of each byte of x = the parity of its low seven, IQ2's eighth sign.
  __device__ static uint32_t with_parity(uint32_t x) {
    uint32_t p = x ^ (x >> 1);
    p ^= p >> 2;
    p ^= p >> 4;
    return x | ((p << 7) & 0x80808080U);
  }

  template<class F, int Nf, int K, class H>
  __device__ static void apply_fields(Array<F,Nf> (&frag)[K][1], int k, const H& held, const uint8_t* shared, FieldState& state) {
    const int chunk = k / 4, q = k % 4, half = q % 2;
    uint32_t offset;  // of the packet's selectors: 8 * index
    if constexpr (Type == 16) {
      if (q == 0) {
        const uint32_t w = held.w1[chunk];
        const State m = magnitudes(shared, (w >> 25) & 0x78U, held.scale);
        state = {m.low, m.high, with_parity((w & 0x7fU) | ((w << 1) & 0x7f00U) | ((w << 2) & 0x7f0000U) | ((w << 3) & 0x7f000000U))};
      }
      offset = (q ? held.w0[chunk] >> (8 * q - 3) : held.w0[chunk] << 3) & 0x7f8U;
    }
    else if constexpr (Type == 17) {
      const uint32_t w = q < 2 ? held.w0[chunk] : held.w1[chunk];
      if (half == 0) {
        const State m = magnitudes(shared, (q ? held.sub[chunk] >> 1 : held.sub[chunk] << 3) & 0x78U, held.scale);
        state = {m.low, m.high, with_parity((w >> 9) & 0x007f007fU)};
      }
      offset = (half ? w >> 13 : w << 3) & 0xff8U;
    }
    else {
      const uint32_t nibble = held.w1[chunk] >> (4 * q);  // three high index bits, the delta's sign
      const uint32_t l = q < 2 ? held.sub[chunk] << 3 : held.sub[chunk];
      const State m = magnitudes(shared, (l & 0x38U) | ((nibble << 4) & 0x80U), held.scale);
      state.low = m.low, state.high = m.high;
      offset = ((q ? held.w0[chunk] >> (8 * q - 3) : held.w0[chunk] << 3) & 0x7f8U) | ((nibble << 11) & 0x3800U);
    }
    const uint2 select = *reinterpret_cast<const uint2*>(shared + offset);
    const uint32_t signs = Type == 16 ? (state.signs >> (8 * q)) & 255U : (state.signs >> (16 * half)) & 255U;
    auto* const out = reinterpret_cast<uint32_t*>(&frag[k][0]);
    PRAGMA_UNROLL
    for (int p = 0; p < 4; ++p) {
      const uint32_t word = p < 2 ? select.x : select.y;
      out[p] = __byte_perm(state.low, state.high, p & 1 ? word >> 16 : word);
      if constexpr (!kTernary) out[p] ^= (signs * ((1U << (15 - 2 * p)) + (1U << (30 - 2 * p)))) & 0x80008000U;
    }
  }

  template<class F, int Nf, int Mf, int K, class D, int Nd, int Md, class S, int Ns, int Ms, int Ks>
  __device__ static void apply(Array<F,Nf> (&frag)[K][Mf], int k, Array<D,Nd> (&data)[K][Md],
                               Array<S,Ns> (&stat)[Ks][Ms], int div, const uint8_t* shared, State (&state)[Md]) {
    static_assert(std::is_same_v<D,uint2_t> && std::is_same_v<F,half>);
    static_assert(Nd == 8 && Nf == 8 && Mf == Md && sizeof(S) == (kTernary ? 2 : 4));
    auto& stats = reinterpret_cast<Array<S,1> (&)[Ns*Ms]>(stat[k/div]);
    const int base = k * Nd % GroupSize;
    PRAGMA_UNROLL
    for (int m = 0; m < Md; ++m) {
      const uint32_t packet = reinterpret_cast<const uint16_t&>(data[k][m]);
      const uint32_t meta = stats[m][0];
      if constexpr (kTernary)
        state[m] = magnitudes(shared, (packet >> 8) & 0xf8U, meta);
      else if (base == 0)
        state[m] = magnitudes(shared, (meta >> 21) & 0x78U, meta);
      uint32_t index = kTernary ? packet & 2047U : packet & 255U;
      if constexpr (Type == 17) index |= ((meta >> (16 + 2 * (base / 8))) & 1U) << 8;
      const uint2 select = *reinterpret_cast<const uint2*>(shared + 8 * index);
      const uint32_t signs = packet >> 8;
      auto* const out = reinterpret_cast<uint32_t*>(&frag[k][m]);
      PRAGMA_UNROLL
      for (int p = 0; p < 4; ++p) {
        const uint32_t word = p < 2 ? select.x : select.y;
        out[p] = __byte_perm(state[m].low, state[m].high, p & 1 ? word >> 16 : word);
        // signs has eight bits: its two shifted copies do not meet, and bits 2 p and 2 p + 1 land at 15 and 31.
        if constexpr (!kTernary) out[p] ^= (signs * ((1U << (15 - 2 * p)) + (1U << (30 - 2 * p)))) & 0x80008000U;
      }
    }
  }
};

}  // namespace turbomind::gemm
