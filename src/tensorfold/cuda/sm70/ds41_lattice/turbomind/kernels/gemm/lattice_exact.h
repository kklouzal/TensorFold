// SPDX-License-Identifier: Apache-2.0
// TensorFold: the exact decode of the IQ2_XXS / IQ2_XS / IQ1_M lattices for the sm70 mainloop, from the GGUF fields that a
// weight iterator with `Held` (../../../gguf_rows.cuh) keeps in its threads' registers.
//
// A weight is sign * magnitude * (2 l + 1) * scale with the block's FP16 scale; everything but the scale is exact in FP16,
// so one HMUL2 rounds it once: ggml's FP32 value rounded to FP16. The weights under one sub-scale l have three magnitudes
// (IQ2: 8, 25 and 43 eighths; IQ1_M: -1, 0 and 1 plus the packet's +-1/8). Their three products are rounded once a group,
// and PRMT picks a weight pair's two halves out of them: the codebook in shared memory holds, for each value j of a grid
// row, the selector byte (byte 2 j + 1, byte 2 j). Bitwise the values multiplied one by one.
#pragma once
#include "lattice_codebooks.h"
#include "types.h"
#include "../core/array.h"
namespace turbomind::gemm {

// `Chunks` chunks of 32 values of one column, a chunk's fields as in its GGUF block:
//   low    IQ2_XXS: 4 grid indices of 8 bits; IQ2_XS: two codes (9-bit index | 7 signs); IQ1_M: 4 low index bytes
//   high   IQ2_XXS: 4 x 7 signs | sub-scale << 28; IQ2_XS: two more codes; IQ1_M: 4 x (3 high index bits | delta sign)
//   sub    IQ2_XS: two 4-bit sub-scales; IQ1_M: two 3-bit sub-scales (higher bits are ignored)
//   scale  the block's FP16 scale (higher bits are ignored)
template<int Type, int Chunks>
struct LatticeFields { uint32_t low[Chunks], high[Chunks], sub[Type == 16 ? 1 : Chunks], scale; };

template<int Type>
struct Transform_HMMA_SM70_LatticeExact {
  static_assert(Type == 16 || Type == 17 || Type == 29);
  using Codebook = LatticeCodebook<Type>;
  static constexpr bool kTernary = Type == 29;
  static constexpr int kSubScales = kTernary ? 32 : 16;  // l, with IQ1_M's delta sign above it
  static constexpr int kCodebookBytes = Codebook::kBytes + 8 * kSubScales;  // selectors, then a sub-scale's three magnitudes
  static constexpr auto kQuantType = static_cast<QuantType>(8 + (Type == 16 ? 0 : Type == 17 ? 1 : 6));

  // Of the current group: its three weights, IQ2 also its signs, a byte (eight values) each.
  struct State { uint32_t low, high, signs; };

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

  // The rounded products of sub-scale entry offset / 8.
  __device__ static void scale_magnitudes(State& state, const uint8_t* shared, uint32_t offset, uint32_t scale) {
    const uint2 base = *reinterpret_cast<const uint2*>(shared + Codebook::kBytes + offset);
    const uint32_t factor = (scale & 65535U) | (scale << 16);
    const half2 low = __hmul2(reinterpret_cast<const half2&>(base.x), reinterpret_cast<const half2&>(factor));
    const half2 high = __hmul2(reinterpret_cast<const half2&>(base.y), reinterpret_cast<const half2&>(factor));
    state.low = reinterpret_cast<const uint32_t&>(low), state.high = reinterpret_cast<const uint32_t&>(high);
  }

  // Bit 7 of each byte := the parity of its low seven (their bit 7 clear): IQ2's eighth sign.
  __device__ static uint32_t with_parity(uint32_t x) {
    uint32_t p = x ^ (x >> 1);
    p ^= p >> 2;
    p ^= p >> 4;
    return x | ((p << 7) & 0x80808080U);
  }

  // The 8 weights of packet k of the stage, in ascending k.
  template<class F, int Nf, int K, int Chunks>
  __device__ static void apply(Array<F,Nf> (&frag)[K][1], int k, const LatticeFields<Type,Chunks>& held,
                               const uint8_t* shared, State& state) {
    static_assert(std::is_same_v<F,half> && Nf == 8 && K == 4 * Chunks);
    const int chunk = k / 4, q = k % 4;
    const uint32_t low = held.low[chunk], high = held.high[chunk];
    uint32_t offset, signs;  // of the packet's selectors (8 * grid index); its signs from bit 0
    if constexpr (Type == 16) {
      if (q == 0) {
        scale_magnitudes(state, shared, (high >> 25) & 0x78U, held.scale);
        state.signs = with_parity((high & 0x7fU) | ((high << 1) & 0x7f00U) | ((high << 2) & 0x7f0000U) | ((high << 3) & 0x7f000000U));
      }
      offset = (q ? low >> (8 * q - 3) : low << 3) & 0x7f8U;
      signs = (state.signs >> (8 * q)) & 255U;
    }
    else if constexpr (Type == 17) {
      const uint32_t codes = q < 2 ? low : high;
      if (q % 2 == 0) {
        scale_magnitudes(state, shared, (q ? held.sub[chunk] >> 1 : held.sub[chunk] << 3) & 0x78U, held.scale);
        state.signs = with_parity((codes >> 9) & 0x007f007fU);
      }
      offset = (q % 2 ? codes >> 13 : codes << 3) & 0xff8U;
      signs = (state.signs >> (16 * (q % 2))) & 255U;
    }
    else {
      const uint32_t nibble = high >> (4 * q), l = q < 2 ? held.sub[chunk] << 3 : held.sub[chunk];
      scale_magnitudes(state, shared, (l & 0x38U) | ((nibble << 4) & 0x80U), held.scale);
      offset = ((q ? low >> (8 * q - 3) : low << 3) & 0x7f8U) | ((nibble << 11) & 0x3800U);
    }
    const uint2 select = *reinterpret_cast<const uint2*>(shared + offset);
    auto* const out = reinterpret_cast<uint32_t*>(&frag[k][0]);
    PRAGMA_UNROLL
    for (int p = 0; p < 4; ++p) {
      const uint32_t word = p < 2 ? select.x : select.y;
      out[p] = __byte_perm(state.low, state.high, p & 1 ? word >> 16 : word);
      // Eight sign bits: their two shifted copies do not meet, and bits 2 p and 2 p + 1 land at 15 and 31.
      if constexpr (!kTernary) out[p] ^= (signs * ((1U << (15 - 2 * p)) + (1U << (30 - 2 * p)))) & 0x80008000U;
    }
  }
};

}  // namespace turbomind::gemm
