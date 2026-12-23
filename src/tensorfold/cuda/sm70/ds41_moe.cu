// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1's mixture of experts for up to 64 decode rows in one launch (SM70, ETP4), TensorFold-owned: the router
// (ds41_route.cu), this rank's routed experts (ds41_experts.cu) and its share of the shared expert,
//   hidden = swiglu(x gate^T, x up^T), out = hidden down^T, Q5_K planes on the tensor cores (ds41_dense.cu),
// whose headers state the functions. Results: the routes and their weights, a row a route, a row a token.
//
// The router decides what the experts' warps do, and its 6-12 us leave the weights' DRAM idle; so whatever needs no route
// goes there. In order:
//  * every CTA multiplies its part of the gate, then all meet;
//  * CTA t routes token t and the others turn x into INT8; CTA 0 waits for them, plans the experts' work and says so;
//    meanwhile every CTA stages the codebooks and multiplies its part of the shared gate and up;
//  * each warp takes the plan's tiles on its own: gate / up, then down, the shared expert's down among the first.
// A last warp sums up what others left, as in ds41_experts.cu: 64 hidden values of the shared expert when their products (4
// tiles, 2 for the last 32 values, x 20 chunks of the columns) are in.
//
// Waits: for the meeting; CTA 0's for the others' arrival after it; every warp's for the plan, and a down tile's for the hidden
// values. Every CTA arrives before it waits for either, and no product waits for anything, so all of them end once the CTAs
// are resident together.
#include "ds41_experts_rows.cuh"
#include "ds41_meeting.cuh"
#include "ds41_moe_launch.h"
#include "ds41_route_rows.cuh"
#include "ds41_row_ops.cuh"

namespace ds41_moe {
namespace {

using dmvns::Seg;
constexpr int kWarps = kThreads / 32;
constexpr uint32_t kAll = 0xffffffffu;
enum { kArrived, kReady, kHiddenDone };
static_assert(kThreads == ds41_route::kThreads && kMaxTokens < kBlocks, "the router's and the experts' CTAs are the same");
static_assert(sizeof(ds41_route::RouteSpace) <= ds41_experts::kTableBytes, "a CTA routes where its codebooks will be");

__device__ __forceinline__ void wait_for(const int32_t* word, int value) {
  if ((threadIdx.x & 31) == 0)
    while (*static_cast<const volatile int32_t*>(word) != value) {
    }
  __threadfence();
  __syncwarp();
}

// ---- the shared expert's gate and up: 4 or 5 tiles x 256 columns a CTA, a warp a tile
constexpr int kStep = kBlocks / kChunks;
static_assert(kStep * kChunks == kBlocks && 2 * kGateTiles <= kStep * kWarps, "a warp has one tile at most");
constexpr int staged_bytes(int mt) { return mt * kGroups * 128 * 16; }

__device__ __forceinline__ float shared_swiglu(float gate, float up) {
  return ds41_experts::swiglu(__half2float(__float2half_rn(gate)), __half2float(__float2half_rn(up)), 1.f);
}

// Hidden values 64 b .. 64 b + 63 of every token, zero past the last.
template <int MT>
__device__ __forceinline__ void hidden_block(const Args& a, int b) {
  const int column = 64 * b + 2 * (threadIdx.x & 31);
  for (int t = 0; t < a.route.tokens; ++t) {
    float2 value = make_float2(0.f, 0.f);
    if (column < kInner) {
      const float2 gate = ds41_rows::sum_products<MT, kChunks, kProductTiles>(a.products, t, b);
      const float2 up = ds41_rows::sum_products<MT, kChunks, kProductTiles>(a.products, t, kUpTile0 / 2 + b);
      value = make_float2(shared_swiglu(gate.x, up.x), shared_swiglu(gate.y, up.y));
    }
    *reinterpret_cast<__half2*>(a.hidden + t * kHiddenStride + column) = __floats2half2_rn(value.x, value.y);
  }
}

template <int MT>
__device__ __forceinline__ void shared_gate_up(const Args& a, const Seg& gate, const Seg& up, uint4* staged) {
  const int chunk = blockIdx.x % kChunks, warp = threadIdx.x >> 5, number = blockIdx.x / kChunks + warp * kStep;
  const bool on = number < 2 * kGateTiles, low = number < kGateTiles;
  const int tile = low ? number : number - kGateTiles, b = tile / 2;      // of its matrix; the hidden values' block
  float acc[MT][8] = {};
  {
    const Seg from = ds41_rows::select(low, gate, up);
    ds41_dense::spread_body<ds41_dense::kQ5K, MT, false, false, kThreads>(
        from, tile, on, chunk * kGroups, kGroups, kGroups, kHidden / 32, kHidden / 128, a.route.x, kHidden,
        a.route.tokens, kHidden, staged, acc);
  }
  if (!on) return;
  ds41_rows::put_products<MT>(a.products, product_floats(MT) / kChunks, chunk, low ? tile : kUpTile0 + tile, acc);
  __threadfence();
  __syncwarp();  // every lane has stored and fenced before lane 0 counts the products
  const int arrivals = 2 * kChunks * (2 * b + 1 < kGateTiles ? 2 : 1);
  int before = 0;
  if ((threadIdx.x & 31) == 0) before = atomicAdd(a.arrived + b, 1);
  if (__shfl_sync(kAll, before, 0) != arrivals - 1) return;
  __threadfence();
  hidden_block<MT>(a, b);
  __threadfence();
  __syncwarp();
  if ((threadIdx.x & 31) == 0) {
    a.arrived[b] = 0;
    atomicAdd(a.state + kHiddenDone, 1);
  }
}

// ---- its down: 32 output columns of every token by one warp
template <int MT>
__device__ __forceinline__ void shared_down(const Args& a, const Seg& down, int tile) {
  constexpr int kSteps = kInner / 32;
  const int lane = threadIdx.x & 31, row = ds41_rows::tile_token(lane);
  dmvns::Ld<ds41_dense::kQ5K> now;
  dmvns::load<ds41_dense::kQ5K>(now, down, tile, 0, kSteps, kDownGroups, lane);
  wait_for(a.state + kHiddenDone, kHiddenBlocks);
  float acc[MT][8] = {};
#pragma unroll 1
  for (int g = 0; g < kDownGroups; ++g) {
    dmvns::Ld<ds41_dense::kQ5K> next;
    if (g + 1 < kDownGroups) dmvns::load<ds41_dense::kQ5K>(next, down, tile, g + 1, kSteps, kDownGroups, lane);
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      uint32_t w[16];
      dmvns::decode<ds41_dense::kQ5K>(now, step, w, nullptr);
      const uint4* const from = reinterpret_cast<const uint4*>(a.hidden + row * kHiddenStride + g * 128 + step * 32);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        uint4 x[4];  // rows past the tokens hold an earlier launch's values, whose products nobody reads
#pragma unroll
        for (int j = 0; j < 4; ++j) x[j] = from[mt * kHiddenStride + j];
#pragma unroll
        for (int j = 0; j < 4; ++j)
          ds41_rows::add_columns(acc[mt], x[j], make_uint4(w[4 * j], w[4 * j + 1], w[4 * j + 2], w[4 * j + 3]));
      }
    }
    now = next;
  }
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int i = 0; i < 8; i += 2)
      ds41_dense::write_pair(down, mt, tile, lane * 8 + i, make_float2(acc[mt][i], acc[mt][i + 1]), a.route.tokens, false);
}

template <int MT>
constexpr bool fits(int tables) { return tables + staged_bytes(MT) <= kMaxSharedBytes; }

template <int G, int D, int MT>
__global__ __launch_bounds__(kThreads, 1) void moe(Args a, Seg gate, Seg up, Seg down) {
  using S = ds41_experts::Shared<G, D>;
  extern __shared__ __align__(16) unsigned char shared[];
  const int block = blockIdx.x, warp = threadIdx.x >> 5, tokens = a.route.tokens;
  if (block == 0 && threadIdx.x == 0) a.state[kArrived] = a.state[kReady] = a.state[kHiddenDone] = 0;
  ds41_route::products(a.route);
  ds41_meeting::meet(a.route.meeting);
  if (block < tokens) {
    ds41_route::route(a.route, block, reinterpret_cast<ds41_route::RouteSpace*>(shared));
  } else {
    const int others = kBlocks - tokens;
#pragma unroll 1
    for (int task = block - tokens + warp * others; task < tokens * 10; task += others * kWarps)
      ds41_experts::quantize(a.experts, task);
  }
  __syncthreads();
  if (block) {
    if (threadIdx.x == 0) {
      __threadfence();
      atomicAdd(a.state + kArrived, 1);
    }
  } else {
    if (threadIdx.x == 0) {
      while (*static_cast<volatile int32_t*>(a.state + kArrived) != kBlocks - 1) {
      }
      __threadfence();
    }
    __syncthreads();
    ds41_experts::plan(a.experts, reinterpret_cast<ds41_experts::PlanSpace*>(shared));
    __syncthreads();
    if (threadIdx.x == 0) {
      __threadfence();
      *static_cast<volatile int32_t*>(a.state + kReady) = 1;
    }
  }
  if constexpr (fits<MT>(S::bytes)) {  // the router's time hides the codebooks as well
    ds41_experts::stage<S, G, D>(a.experts, shared);
    shared_gate_up<MT>(a, gate, up, reinterpret_cast<uint4*>(shared + S::bytes));
  } else {
    shared_gate_up<MT>(a, gate, up, reinterpret_cast<uint4*>(shared));
    __syncthreads();
    ds41_experts::stage<S, G, D>(a.experts, shared);
    __syncthreads();
  }
  wait_for(a.state + kReady, 1);
  // The first tile of a warp is its number's, the rest go to whoever is free. Few tiles spread over the CTAs; a wave or more
  // goes to them in runs, whose warps share an expert's activations.
  const ds41_experts::Args& e = a.experts;
  const int units = e.count[0], warps = kBlocks * kWarps, apart = warp * kBlocks + block, together = block * kWarps + warp;
#pragma unroll 1
  for (int t = units * ds41_experts::kTiles < warps ? apart : together; t < units * ds41_experts::kTiles;
       t = ds41_experts::next(e.count + 1, warps))
    ds41_experts::gate_up_tile<G, S>(e, shared, t / ds41_experts::kTiles, t % ds41_experts::kTiles);
#pragma unroll 1
  for (int t = apart; t < kDownTiles + units * ds41_experts::kDownItems; t = ds41_experts::next(e.count + 2, warps))
    if (t < kDownTiles)
      shared_down<MT>(a, down, t);
    else
      ds41_experts::down_tiles<D, S>(e, shared, (t - kDownTiles) / ds41_experts::kDownItems,
                                     (t - kDownTiles) % ds41_experts::kDownItems);
}

Seg planes_of(const ds41_dense::Segment& from, __half* out) {
  Seg to{};
  to.codes = static_cast<const uint4*>(from.codes);
  to.high = static_cast<const uint4*>(from.high);
  to.scale = static_cast<const uint4*>(from.scale);
  to.out = out;
  to.out_ld = kHidden;
  to.n = from.n;
  to.fmt = from.fmt;
  return to;
}

template <int G, int D, int MT>
cudaError_t start(const Args& a, const Seg& gate, const Seg& up, const Seg& down, cudaStream_t stream, ds41_dense::Rows& outcome) {
  constexpr int tables = ds41_experts::Shared<G, D>::bytes;
  constexpr int bytes = fits<MT>(tables) ? tables + staged_bytes(MT) : tables > staged_bytes(MT) ? tables : staged_bytes(MT);
  static const cudaError_t attribute = cudaFuncSetAttribute(moe<G, D, MT>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  if (attribute != cudaSuccess) {
    outcome = ds41_dense::Rows::kAttribute;
    return attribute;
  }
  outcome = ds41_dense::Rows::kLaunched;
  moe<G, D, MT><<<kBlocks, kThreads, bytes, stream>>>(a, gate, up, down);
  return cudaGetLastError();
}

template <int G, int D>
cudaError_t with_tiles(const Args& a, const Seg& gate, const Seg& up, const Seg& down, int mt, cudaStream_t stream,
                       ds41_dense::Rows& outcome) {
  switch (mt) {
    case 1: return start<G, D, 1>(a, gate, up, down, stream, outcome);
    case 2: return start<G, D, 2>(a, gate, up, down, stream, outcome);
    case 3: return start<G, D, 3>(a, gate, up, down, stream, outcome);
    case 4: return start<G, D, 4>(a, gate, up, down, stream, outcome);
    case 6: return start<G, D, 6>(a, gate, up, down, stream, outcome);
    case 8: return start<G, D, 8>(a, gate, up, down, stream, outcome);
  }
  return cudaSuccess;
}
template <int G>
cudaError_t with_down(int down_type, const Args& a, const Seg& gate, const Seg& up, const Seg& down, int mt, cudaStream_t stream,
                      ds41_dense::Rows& outcome) {
  switch (down_type) {
    case ds41_experts::kXXS: return with_tiles<G, ds41_experts::kXXS>(a, gate, up, down, mt, stream, outcome);
    case ds41_experts::kXS: return with_tiles<G, ds41_experts::kXS>(a, gate, up, down, mt, stream, outcome);
    case ds41_experts::kM: return with_tiles<G, ds41_experts::kM>(a, gate, up, down, mt, stream, outcome);
  }
  return cudaSuccess;
}

}  // namespace

cudaError_t launch(const Args& a, const ds41_dense::Segment& gate, const ds41_dense::Segment& up, const ds41_dense::Segment& down,
                   int gate_type, int down_type, int mt, cudaStream_t stream, ds41_dense::Rows& outcome) {
  const Seg g = planes_of(gate, nullptr), u = planes_of(up, nullptr), d = planes_of(down, a.shared);
  outcome = ds41_dense::Rows::kUnsupported;
  switch (gate_type) {
    case ds41_experts::kXXS: return with_down<ds41_experts::kXXS>(down_type, a, g, u, d, mt, stream, outcome);
    case ds41_experts::kXS: return with_down<ds41_experts::kXS>(down_type, a, g, u, d, mt, stream, outcome);
    case ds41_experts::kM: return with_down<ds41_experts::kM>(down_type, a, g, u, d, mt, stream, outcome);
  }
  return cudaSuccess;
}

}  // namespace ds41_moe
