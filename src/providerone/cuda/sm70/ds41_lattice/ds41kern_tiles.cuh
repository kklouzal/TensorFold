// SPDX-License-Identifier: Apache-2.0
// The kernels of DeepSeek-V4.1's grouped prompt-expert GEMMs: TurboMind's sm70 main loops (as 1Cat's ds41kern, patch 340, has
// them) under ProviderOne's tiles.
//
// A block multiplies the rows of one tile, all of one expert, with 128 columns of its weights, which the threads that multiply
// them decode from the GGUF fields (gguf_rows.cuh). An expert's rows fill tiles of the greatest height; the rest take the
// lowest that holds them. One launch runs them all, so that no tile waits for another height's launch to end; the blocks have
// the registers and the shared memory of the greatest. What a height computes depends on nothing but the rows: one K split, the
// K steps in ascending order. So the heights are bitwise equal.
#pragma once

#include <algorithm>

#include "ds41kern_launch.h"
#include "gguf_rows.cuh"

namespace ds41kern {

extern __shared__ __align__(16) char smem_buf[];  // a block's shared memory, sized by the launch

struct Operands {
  const half* x;                // rows of x_stride values: row rows[p] for place p, or row p
  int x_stride, k;              // inputs of a product
  const int* rows;
  turbomind::gemm::MatrixParam weights;
  const float* scales;          // gate|up: per place
  half* out;                    // rows of `width` values
  int width;
  const int2* tiles;            // ds41kern_launch.h
  int together;                 // 2^together tiles of a column block have neighbouring blocks
};

// silu(min(g, L)) * clamp(u, -L, L) * scale in FP16, silu(g) = g / (1 + expf(-g)): each operation rounded to nearest, none
// contracted (1Cat's patch 140, _pf_swiglu, with its FP32 operands unrounded).
__device__ __forceinline__ half swiglu(float g, float u, float scale)
{
  constexpr float kLimit = 10.0f;
  g = g > kLimit ? kLimit : g;
  u = u < -kLimit ? -kLimit : u;
  u = u > kLimit ? kLimit : u;
  const float s = __fdiv_rn(g, __fadd_rn(1.0f, expf(-g)));
  return __float2half_rn(__fmul_rn(__fmul_rn(s, u), scale));
}

// What a block's threads share. Of the tile's place and rows they read a copy behind the main loop, which needs the registers.
template <class Gemm>
struct Shared {
  union {
    typename Gemm::Mainloop::SharedStorage mainloop;
    typename Gemm::Epilogue::SharedStorage epilogue;
  };
  int2 tile;
};

// One tile: the places [first, first + (expert_rows & 255)) of expert expert_rows >> 8, and 128 columns of the product.
template <bool kGateUp, class Gemm>
__device__ __forceinline__ void run(const Operands& p, const int2& tile, int column_block)
{
  using namespace turbomind::gemm;
  using Mainloop = typename Gemm::Mainloop;
  using Epilogue = typename Gemm::Epilogue;
  using Map = typename Epilogue::Map;
  using B = typename Mainloop::OperandB;
  constexpr int N = Mainloop::CTA_N, K = Mainloop::CTA_K;
  static_assert(Epilogue::C == 1 && Epilogue::kAccess == 4);
  auto& shared = *reinterpret_cast<Shared<Gemm>*>(smem_buf);
  if (threadIdx.x == 0) shared.tile = tile;

  __align__(8) typename Mainloop::FragC products{};
  {
    const int expert = tile.y >> 8;
    const MatrixData x{{const_cast<half*>(p.rows ? p.x : p.x + int64_t(tile.x) * p.x_stride), p.x_stride},
                       p.rows ? p.rows + tile.x : nullptr};
    const int2 origin{0, 0}, extent{tile.y & 255, K};
    typename Mainloop::GmemIterA a{x, origin, extent};
    typename Mainloop::GmemIterB b{resolve<typename B::Dtype, B::GmemIter::kMode>(p.weights, expert), {column_block * N, 0}, {N, K}};
    typename Mainloop::GmemIterU u{MatrixData{}, origin, origin};
    typename Mainloop::GmemIterV v{MatrixData{}, origin, origin};
    Mainloop{}(a, b, u, v, products, p.k / K, shared.mainloop);
  }

  const int first = shared.tile.x, rows = shared.tile.y & 255;
  typename Epilogue::template OutputC<float> sums[Epilogue::S][1];  // of each of its rows, a thread's four columns
  Epilogue{}.Rearrange(products, shared.epilogue, sums);
  const int2 at = Map::get_offset(threadIdx.x / WARP_SIZE, threadIdx.x % WARP_SIZE);  // column, row
  const int column = column_block * N + at.x;
  PRAGMA_UNROLL
  for (int s = 0; s < Epilogue::S; ++s) {
    const int row = at.y + s * Map::kDeltaS;
    if (row >= rows) continue;
    const auto& v = sums[s][0];
    half* const out = p.out + int64_t(first + row) * p.width;
    if constexpr (kGateUp) {  // columns 2c gate, 2c + 1 up
      const float scale = __ldg(p.scales + first + row);
      *reinterpret_cast<half2*>(out + column / 2) = {swiglu(v[0], v[1], scale), swiglu(v[2], v[3], scale)};
    }
    else {
      struct __align__(8) Four { half v[4]; };
      *reinterpret_cast<Four*>(out + column) = {
          {__float2half_rn(v[0]), __float2half_rn(v[1]), __float2half_rn(v[2]), __float2half_rn(v[3])}};
    }
  }
}

// Gemms: from the lowest height to the greatest.
template <bool kGateUp, class... Gemms>
__global__ void tiles_kernel(Operands p)
{
  const int column_block = blockIdx.x >> p.together;
  const int at = blockIdx.y << p.together | (blockIdx.x & ((1 << p.together) - 1));
  if (at >= p.tiles[0].x) return;
  const int2 tile = p.tiles[1 + at];
  const int rows = tile.y & 255;
  static_cast<void>(((rows <= Gemms::Mainloop::CTA_M && (run<kGateUp, Gemms>(p, tile, column_block), true)) || ...));
}

using Launch = void (*)(dim3 grid, const Operands& operands, cudaStream_t stream);

template <bool kGateUp, class... Gemms>
void launch(dim3 grid, const Operands& operands, cudaStream_t stream)
{
  constexpr int threads = 128;
  constexpr size_t shared = std::max({sizeof(Shared<Gemms>)...});
  static_assert(((Gemms::Mainloop::WARPS * WARP_SIZE == threads) && ...) && shared <= 48 << 10);
  tiles_kernel<kGateUp, Gemms...><<<grid, threads, shared, stream>>>(operands);
}

// K16, K32: the K extent of the tiles of 16 and 32 rows (measured; 64 for the others).
template <class Config, bool kGateUp, int K16, int K32>
Launch launch_of()
{
  using turbomind::cache_policy::Default, turbomind::cache_policy::Stream;
  return launch<kGateUp, typename Config::template Type<kHeights[0], 128, 64, 1, 4, 1, Default, Stream, 2, true>,
                typename Config::template Type<kHeights[1], 128, K16, 1, 4, 1, Default, Stream, 2, true>,
                typename Config::template Type<kHeights[2], 128, K32, 1, 4, 1, Default, Stream, 2, true>,
                typename Config::template Type<kHeights[3], 128, 64, 1, 4, 1, Default, Stream, 2, true>>;
}

template <int Type>
Launch launch_for(Weights from)
{
  constexpr int down16 = Type == 29 ? 32 : 64;
  switch (from) {
    case Weights::gate_up: return launch_of<rows::Config<Type, rows::GateUpIterator, half>, true, 64, 64>();
    case Weights::fragments: return launch_of<rows::Config<Type, rows::DownIterator, half>, false, down16, 32>();
    case Weights::rows: return launch_of<rows::Config<Type, rows::RowsIterator, half>, false, down16, 32>();
  }
  return nullptr;
}

}  // namespace ds41kern
