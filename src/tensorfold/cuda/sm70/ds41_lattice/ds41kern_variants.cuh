// SPDX-License-Identifier: Apache-2.0
// ds41kern (agent G, patch 340): TurboMind sm70 lattice grouped-GEMM tile variants for
// DeepSeek-V4.1 prefill routed experts, built OUTSIDE vllm/ against the fork's own
// TurboMind headers (1cat-vllm 4d57473db6, csrc/sm70_turbomind/lmdeploy).
//
// The friend's variant 0 was his production instantiation (Config_GgufLattice<T, G, kColMajor, 0>
// ::Type<32, 128, 32, 1, 4, 1, Default, Stream, 2, true, 1, G>, the kernel seqncu-1 profiled).
// His others change ONLY the CTA/warp tiling or the shared-memory A layout
// (Operand_A_BatchPadded: +8 halves per activation row, the fork's own fix for the 4-row bank
// repeat of SmemCopy_MMA_884_A at K32). None changes the per-output K order (CTA_K multiples of
// the k4 MMA step, TG_K = 1, splits = 1), so every variant is expected bit-identical to the
// production kernel; the bench verifies that with torch.equal on real weights.
#pragma once

#include "turbomind/kernels/gemm/arch/config_sm70_s884.h"
#include "turbomind/kernels/gemm/kernel_impl.h"
#include "turbomind/kernels/gemm/types.h"
#include "gguf_rows.cuh"

namespace ds41kern {

using namespace turbomind;
using namespace turbomind::gemm;
using namespace turbomind::gemm::sm70_s884;

template <class Config>
struct Padded;

template <class A, class TA, class U, class B, class TB, class V, Order oc, class Tc,
          Order ro, int ga>
struct Padded<Sm70_s884<A, TA, U, B, TB, V, oc, Tc, ro, ga>> {
  using type = Sm70_s884<Operand_A_BatchPadded<half>, TA, U, B, TB, V, oc, Tc, ro, ga>;
};

// The variant counts (kVariants, kRowVariants, kDownVariants) are in ds41kern_launch.h; keep them in sync with the
// cases below. TensorFold: only the exact-sub-scale decode (Transform_HMMA_SM70_LatticeExact) at the tilings the
// patch-340 rule uses is built: 0/1 = the friend's 6/7 with FP32 output (gate|up into the SwiGLU unrounded), 2/3/4 =
// his 3/6/7 with FP16 output (down). His FP16-arithmetic variants 0-8 were removed (2.6x the operator error, <= 7%
// faster MoE; ds41-lattice2).

template <int Type, int Group>
Kernel* make_variant(int v);

// TensorFold: the GEMMs straight from the experts' GGUF fields (gguf_rows.cuh): tiles of 8, 16, 24, 32 and 48 rows x 128
// columns, FP32 output for gate|up, FP16 for down (0-4 from the ETP4 fragments, 5-9 from whole-block rows with an input
// offset, ETP2 / ETP1).
template <int Type, int Group>
Kernel* make_row_variant(int v);
template <int Type, int Group>
Kernel* make_down_variant(int v);

template <class Config, int M, int K>
Kernel* fields_kernel()
{
  using D = cache_policy::Default;
  return new KernelImpl<typename Config::template Type<M, 128, K, 1, 4, 1, D, cache_policy::Stream, 2, true>::Kernel>();
}

#define DS41KERN_DEFINE_VARIANTS(TYPE, GROUP)                                            \
  template <>                                                                            \
  Kernel* make_variant<TYPE, GROUP>(int v) {                                             \
    using D = cache_policy::Default;                                                     \
    using S = cache_policy::Stream;                                                      \
    using EF = typename Padded<Config_GgufLattice<TYPE, GROUP, kColMajor, 0, true, float>>::type; \
    using EH = typename Padded<Config_GgufLattice<TYPE, GROUP, kColMajor, 0, true, half>>::type;  \
    switch (v) {                                                                         \
      case 0: /* padded A, 16x128 */                                                     \
        return new KernelImpl<typename EF::template Type<16, 128, 32, 1, 4, 1, D, S, 2, \
                                                         true, 1, GROUP>::Kernel>();    \
      case 1: /* padded A, CTA_K 64 */                                                   \
        return new KernelImpl<typename EF::template Type<32, 128, 64, 1, 4, 1, D, S, 2, \
                                                         true, 1, GROUP>::Kernel>();    \
      case 2: /* padded A, 32x256 CTA, 1x4 warps */                                      \
        return new KernelImpl<typename EH::template Type<32, 256, 32, 1, 4, 1, D, S, 2, \
                                                         true, 1, GROUP>::Kernel>();    \
      case 3: /* padded A, 16x128 */                                                     \
        return new KernelImpl<typename EH::template Type<16, 128, 32, 1, 4, 1, D, S, 2, \
                                                         true, 1, GROUP>::Kernel>();    \
      case 4: /* padded A, CTA_K 64 */                                                   \
        return new KernelImpl<typename EH::template Type<32, 128, 64, 1, 4, 1, D, S, 2, \
                                                         true, 1, GROUP>::Kernel>();    \
    }                                                                                    \
    return nullptr;                                                                      \
  }

#define DS41KERN_DEFINE_ROW_VARIANTS(TYPE, GROUP)                                        \
  template <>                                                                            \
  Kernel* make_row_variant<TYPE, GROUP>(int v) {                                         \
    using C = rows::Config<TYPE, rows::GateUpIterator, float>;                           \
    switch (v) {                                                                         \
      case 0: return fields_kernel<C, 8, 64>();                                          \
      case 1: return fields_kernel<C, 16, 64>();                                         \
      case 2: return fields_kernel<C, 24, 64>();                                         \
      case 3: return fields_kernel<C, 32, 64>();                                         \
      case 4: return fields_kernel<C, 48, 64>();                                         \
      case 5: return fields_kernel<C, 40, 64>();                                         \
    }                                                                                    \
    return nullptr;                                                                      \
  }

#define DS41KERN_DEFINE_DOWN_VARIANTS(TYPE, GROUP)                                       \
  template <>                                                                            \
  Kernel* make_down_variant<TYPE, GROUP>(int v) {                                        \
    using F = rows::Config<TYPE, rows::DownIterator, half>;                              \
    using R = rows::Config<TYPE, rows::RowsIterator, half>;                              \
    switch (v) {                                                                         \
      case 0: return fields_kernel<F, 8, 64>();                                          \
      case 1: return fields_kernel<F, 16, TYPE == 29 ? 32 : 64>();                       \
      case 2: return fields_kernel<F, 24, 64>();                                         \
      case 3: return fields_kernel<F, 32, 32>();                                         \
      case 4: return fields_kernel<F, 48, 64>();                                         \
      case 5: return fields_kernel<R, 8, 64>();                                          \
      case 6: return fields_kernel<R, 16, TYPE == 29 ? 32 : 64>();                       \
      case 7: return fields_kernel<R, 24, 64>();                                         \
      case 8: return fields_kernel<R, 32, 32>();                                         \
      case 9: return fields_kernel<R, 48, 64>();                                         \
      case 10: return fields_kernel<F, 24, 32>();                                        \
      case 11: return fields_kernel<F, 48, 32>();                                        \
      case 12: return fields_kernel<F, 40, 32>();                                        \
    }                                                                                    \
    return nullptr;                                                                      \
  }

}  // namespace ds41kern
