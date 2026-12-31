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

template <class Config, int M, int K>
turbomind::gemm::Kernel* kernel_of()
{
  using namespace turbomind;
  using namespace turbomind::gemm;
  return new KernelImpl<
      typename Config::template Type<M, 128, K, 1, 4, 1, cache_policy::Default, cache_policy::Stream, 2, true>::Kernel>();
}

// K16, K32: the K extent of the tiles of 16 and 32 rows (measured; 64 for the others).
template <class Config, int K16, int K32>
turbomind::gemm::Kernel* tile_of(int tile)
{
  switch (tile) {
    case 8: return kernel_of<Config, 8, 64>();
    case 16: return kernel_of<Config, 16, K16>();
    case 24: return kernel_of<Config, 24, 64>();
    case 32: return kernel_of<Config, 32, K32>();
    case 48: return kernel_of<Config, 48, 64>();
    default: return nullptr;
  }
}

// nullptr: no such tile. The constructor queries and sets function attributes on the current device.
template <int Type>
turbomind::gemm::Kernel* make_kernel(Weights from, int tile)
{
  constexpr int down16 = Type == 29 ? 32 : 64;
  switch (from) {
    case Weights::gate_up: return tile_of<rows::Config<Type, rows::GateUpIterator, float>, 64, 64>(tile);
    case Weights::fragments: return tile_of<rows::Config<Type, rows::DownIterator, half>, down16, 32>(tile);
    case Weights::rows: return tile_of<rows::Config<Type, rows::RowsIterator, half>, down16, 32>(tile);
  }
  return nullptr;
}

}  // namespace ds41kern
