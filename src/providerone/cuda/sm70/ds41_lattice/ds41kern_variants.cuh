// SPDX-License-Identifier: Apache-2.0
// ds41kern (agent G, patch 340): the TurboMind sm70 grouped-GEMM tilings of DeepSeek-V4.1's prompt experts.
//
// ProviderOne: every kernel decodes the experts' GGUF fields in the threads that multiply them (gguf_rows.cuh); a tile is
// 8, 16, 24, 32 or 48 rows x 128 columns, and each expert's rows end with a partly filled one. The tilings differ in
// nothing an output depends on: one K split, the K steps in ascending order. So all are bitwise equal.
#pragma once

#include "ds41kern_launch.h"
#include "gguf_rows.cuh"
#include "turbomind/kernels/gemm/kernel_impl.h"

namespace ds41kern {

// The last step of a gate|up tile: its FP32 sums (columns 2c gate, 2c + 1 up) become
//   hidden[r, c] = fp16((silu(min(g, L)) * clamp(u, -L, L)) * weights[r]),  silu(g) = g / (1 + expf(-g)),
// each operation rounded to nearest, none contracted (1Cat's patch 140, _pf_swiglu, with its FP32 operands unrounded).
template <class Base>
struct SwiGlu: Base {
  using Tc = half;
  static constexpr float kLimit = 10.0f;

  __device__ static half of(float g, float u, float weight)
  {
    g = g > kLimit ? kLimit : g;
    u = u < -kLimit ? -kLimit : u;
    u = u > kLimit ? kLimit : u;
    const float s = __fdiv_rn(g, __fadd_rn(1.0f, expf(-g)));
    return __float2half_rn(__fmul_rn(__fmul_rn(s, u), weight));
  }

  // param.c: hidden, a row per route, its columns half the product's; param.moe_sorted_weights: a weight per route.
  template <class FragC>
  __device__ void operator()(FragC& products, const int4& tile, const int2& extents, int, int, bool,
                             const turbomind::gemm::EpilogueParam& param, typename Base::SharedStorage& storage)
  {
    using Map = typename Base::Map;
    static_assert(Base::C == 1 && Base::kAccess == 4);
    typename Base::template OutputC<float> pairs[Base::S][1];
    this->Rearrange(products, storage, pairs);
    const int2 at = Map::get_offset(threadIdx.x / WARP_SIZE, threadIdx.x % WARP_SIZE);  // column, row
    const int first = __ldg(param.c.offsets + tile.w) + tile.x * Map::kDimS, column = tile.y * Map::kDimC + at.x;
    PRAGMA_UNROLL
    for (int s = 0; s < Base::S; ++s) {
      const int inside = at.y + s * Map::kDeltaS;
      if (inside >= extents.x) break;
      const int row = first + inside;
      const float weight = __ldg(param.moe_sorted_weights + row);
      const auto& v = pairs[s][0];
      half2* const hidden = static_cast<half2*>(param.c.ptr) + (int64_t(row) * param.c.stride + column / 2) / 2;
      *hidden = {of(v[0], v[1], weight), of(v[2], v[3], weight)};
    }
  }
};

template <class Config, bool kGateUp, int M, int K>
turbomind::gemm::Kernel* kernel_of()
{
  using namespace turbomind;
  using namespace turbomind::gemm;
  using T = typename Config::template Type<M, 128, K, 1, 4, 1, cache_policy::Default, cache_policy::Stream, 2, true>;
  using Epilogue = std::conditional_t<kGateUp, SwiGlu<typename T::Epilogue>, typename T::Epilogue>;
  return new KernelImpl<GemmUniversal<Sm70, typename T::Mainloop, Epilogue, typename T::Scheduler>>();
}

// K16, K32: the K extent of the tiles of 16 and 32 rows (measured; 64 for the others).
template <class Config, bool kGateUp, int K16, int K32>
turbomind::gemm::Kernel* tile_of(int tile)
{
  switch (tile) {
    case 8: return kernel_of<Config, kGateUp, 8, 64>();
    case 16: return kernel_of<Config, kGateUp, 16, K16>();
    case 24: return kernel_of<Config, kGateUp, 24, 64>();
    case 32: return kernel_of<Config, kGateUp, 32, K32>();
    case 48: return kernel_of<Config, kGateUp, 48, 64>();
    default: return nullptr;
  }
}

// nullptr: no such tile. The constructor queries and sets function attributes on the current device.
template <int Type>
turbomind::gemm::Kernel* make_kernel(Weights from, int tile)
{
  constexpr int down16 = Type == 29 ? 32 : 64;
  switch (from) {
    case Weights::gate_up: return tile_of<rows::Config<Type, rows::GateUpIterator, float>, true, 64, 64>(tile);
    case Weights::fragments: return tile_of<rows::Config<Type, rows::DownIterator, half>, false, down16, 32>(tile);
    case Weights::rows: return tile_of<rows::Config<Type, rows::RowsIterator, half>, false, down16, 32>(tile);
  }
  return nullptr;
}

}  // namespace ds41kern
