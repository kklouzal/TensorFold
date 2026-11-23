// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1 routed-expert prefill on the friend's TurboMind lattice path (1Cat-vLLM patch 140 + 340), the
// glue kernels. Ported from patch 140's Triton kernels (local_ds41_pf_moe.py: _pf_rows, _pf_tile_lists,
// _pf_swiglu, _pf_combine) with the same expressions and rounding points; TensorFold changes for the EP2 x ETP4
// layout: routes outside this rank's expert half (probability 0) are sorted behind a sentinel expert E, so
// offsets[E] = valid routes; the SwiGLU skips rows >= offsets[E] and the combine skips their positions (they
// contribute exactly +/-0 in the reference). No host synchronization.
#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <initializer_list>
#include <limits>

namespace {

// rows[p] = token of sorted route p; inverse[order[p]] = p (patch 140 _pf_rows).
__global__ void rows_kernel(const int64_t* order, int32_t* rows, int32_t* inverse, int64_t routes, int top) {
  const int64_t p = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p >= routes) return;
  const int64_t o = order[p];
  rows[p] = int32_t(o / top);
  inverse[o] = int32_t(p);
}

__device__ __forceinline__ int first_route(const int32_t* ordered, int routes, int expert) {
  int low = 0, high = routes;
  while (low < high) {
    const int mid = low + (high - low) / 2;
    if (ordered[mid] < expert)
      low = mid + 1;
    else
      high = mid;
  }
  return low;
}

constexpr int kTileWarps = 4, kTileThreads = 32 * kTileWarps;

// One CTA owns each tile's offsets and compact ascending list. Presence can
// be tested at the first route, so no CTA needs another CTA's offsets.
__global__ void prepare_tiles_kernel(const int32_t* ordered, int routes, int32_t* offsets, int32_t* lists,
                                      int32_t* counts, int experts, int tile) {
  const int first = int(blockIdx.x) * tile;
  const int span = min(tile, experts - first);
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  __shared__ int warp_counts[kTileWarps];
  int used = 0;
  for (int base = 0; base < span;) {
    const int chunk = min(kTileThreads, span - base);
    bool active = false;
    if (int(threadIdx.x) < chunk) {
      const int expert = first + base + int(threadIdx.x);
      const int position = first_route(ordered, routes, expert);
      offsets[expert] = position;
      active = position < routes && ordered[position] == expert;
    }
    const unsigned mask = __ballot_sync(0xffffffffU, active);
    if (!lane) warp_counts[warp] = __popc(mask);
    __syncthreads();
    int earlier = 0, total = 0;
#pragma unroll
    for (int w = 0; w < kTileWarps; ++w) {
      const int count = warp_counts[w];
      if (w < warp) earlier += count;
      total += count;
    }
    if (active) {
      const int before_lane = __popc(mask & ((1U << lane) - 1));
      lists[first + used + earlier + before_lane] = base + int(threadIdx.x);
    }
    used += total;
    base += chunk;
    if (base < span) __syncthreads();
  }
  if (threadIdx.x == 0) {
    counts[blockIdx.x] = used;
    if (blockIdx.x + 1 == gridDim.x) offsets[experts] = first_route(ordered, routes, experts);
  }
}

// hidden[p] = fp16((silu(min(g, L)) * clamp(u, -L, L)) * w[order[p]]) for p < offsets[E]; proj rows are gate|up
// interleaved (column 2c gate, 2c + 1 up). silu(g) = g / (1 + expf(-g)) with IEEE division; no FMA contraction
// (patch 140 _pf_swiglu, enable_fp_fusion=False, libdevice expf).
// TensorFold: proj is FP32 (the exact path: gate/up unrounded into the SwiGLU).
__global__ void swiglu_kernel(const float* proj, const float* weights, const int64_t* order, const int32_t* valid,
                              half* hidden, int width, float limit) {
  const int64_t p = blockIdx.x;
  if (p >= *valid) return;
  const float w = weights[order[p]];
  for (int c = blockIdx.y * blockDim.x + threadIdx.x; c < width; c += gridDim.y * blockDim.x) {
    float g = proj[p * 2 * width + 2 * c];
    float u = proj[p * 2 * width + 2 * c + 1];
    g = g > limit ? limit : g;
    u = u < -limit ? -limit : u;
    u = u > limit ? limit : u;
    const float s = __fdiv_rn(g, __fadd_rn(1.0f, expf(-g)));
    hidden[p * width + c] = __float2half_rn(__fmul_rn(__fmul_rn(s, u), w));
  }
}

// out[t] = fp16(sum_j fp32(down[inverse[t * top + j]])), j ascending, positions >= offsets[E] skipped
// (patch 140 _pf_combine). Eight columns per thread.
__global__ void combine_kernel(const half* down, const int32_t* inverse, const int32_t* valid, half* out,
                               int64_t tokens, int hidden, int top) {
  const int chunks = hidden / 8;
  const int32_t limit = *valid;
  for (int64_t at = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; at < tokens * chunks;
       at += int64_t(gridDim.x) * blockDim.x) {
    const int64_t t = at / chunks;
    const int c = int(at % chunks) * 8;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int j = 0; j < top; ++j) {
      const int32_t p = inverse[t * top + j];
      if (p >= limit) continue;
      const uint4 raw = *reinterpret_cast<const uint4*>(down + int64_t(p) * hidden + c);
      const half* v = reinterpret_cast<const half*>(&raw);
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = __fadd_rn(acc[i], __half2float(v[i]));
    }
    __align__(16) half h[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = __float2half_rn(acc[i]);
    *reinterpret_cast<uint4*>(out + t * hidden + c) = *reinterpret_cast<const uint4*>(h);
  }
}

void same_device(const torch::Tensor& a, const torch::Tensor& b) {
  TORCH_CHECK(a.is_cuda() && a.device() == b.device(), "ds41 lattice MoE: tensors must share one CUDA device");
}

}  // namespace

void ds41_lattice_rows(const torch::Tensor& order, torch::Tensor rows, torch::Tensor inverse, int64_t top) {
  same_device(order, rows);
  same_device(order, inverse);
  TORCH_CHECK(order.scalar_type() == torch::kLong && rows.scalar_type() == torch::kInt &&
                  inverse.scalar_type() == torch::kInt && order.is_contiguous() && rows.numel() == order.numel() &&
                  inverse.numel() == order.numel() && top > 0,
              "ds41 lattice MoE rows: int64 order, int32 rows/inverse of equal length");
  const int64_t routes = order.numel();
  if (!routes) return;
  const c10::cuda::CUDAGuard guard(order.device());
  rows_kernel<<<unsigned((routes + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      order.data_ptr<int64_t>(), rows.data_ptr<int32_t>(), inverse.data_ptr<int32_t>(), routes, int(top));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void ds41_lattice_prepare_tiles(const torch::Tensor& ordered, torch::Tensor offsets, torch::Tensor lists,
                                torch::Tensor counts, int64_t experts, int64_t tile) {
  constexpr int max_index = std::numeric_limits<int>::max();
  TORCH_CHECK(experts > 0 && experts <= max_index && tile > 0 && tile <= max_index && ordered.numel() <= max_index,
              "ds41 lattice MoE prepare tiles: geometry");
  const int64_t tiles = 1 + (experts - 1) / tile;
  for (const torch::Tensor* tensor : std::initializer_list<const torch::Tensor*>{&ordered, &offsets, &lists, &counts}) {
    same_device(ordered, *tensor);
    TORCH_CHECK(tensor->scalar_type() == torch::kInt && tensor->is_contiguous(),
                "ds41 lattice MoE prepare tiles: contiguous int32 tensors");
  }
  TORCH_CHECK(offsets.numel() == experts + 1 && lists.numel() == tiles * tile && counts.numel() == tiles,
              "ds41 lattice MoE prepare tiles: output sizes");
  const c10::cuda::CUDAGuard guard(ordered.device());
  prepare_tiles_kernel<<<unsigned(tiles), kTileThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      ordered.data_ptr<int32_t>(), int(ordered.numel()), offsets.data_ptr<int32_t>(), lists.data_ptr<int32_t>(),
      counts.data_ptr<int32_t>(), int(experts), int(tile));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void ds41_lattice_swiglu(const torch::Tensor& proj, const torch::Tensor& weights, const torch::Tensor& order,
                         const torch::Tensor& valid, torch::Tensor hidden, double limit) {
  for (const torch::Tensor* t : std::initializer_list<const torch::Tensor*>{&weights, &order, &valid, &hidden})
    same_device(proj, *t);
  const int64_t routes = proj.size(0), width = hidden.size(1);
  TORCH_CHECK(proj.scalar_type() == torch::kFloat && hidden.scalar_type() == torch::kHalf &&
                  weights.scalar_type() == torch::kFloat && order.scalar_type() == torch::kLong &&
                  valid.scalar_type() == torch::kInt && proj.is_contiguous() && hidden.is_contiguous() &&
                  weights.is_contiguous() && order.numel() == routes && weights.numel() == routes &&
                  hidden.size(0) == routes && proj.size(1) == 2 * width,
              "ds41 lattice MoE SwiGLU: FP32 [R, 2W] -> FP16 [R, W], FP32 weights, int64 order");
  if (!routes) return;
  const c10::cuda::CUDAGuard guard(proj.device());
  const dim3 grid(unsigned(routes), unsigned((width + 255) / 256));
  const auto stream = at::cuda::getCurrentCUDAStream();
  half* out = reinterpret_cast<half*>(hidden.data_ptr<at::Half>());
  swiglu_kernel<<<grid, 256, 0, stream>>>(proj.data_ptr<float>(), weights.data_ptr<float>(),
                                          order.data_ptr<int64_t>(), valid.data_ptr<int32_t>(), out, int(width),
                                          float(limit));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void ds41_lattice_combine(const torch::Tensor& down, const torch::Tensor& inverse, const torch::Tensor& valid,
                          torch::Tensor out, int64_t top) {
  for (const torch::Tensor* t : std::initializer_list<const torch::Tensor*>{&inverse, &valid, &out})
    same_device(down, *t);
  const int64_t tokens = out.size(0), hidden = out.size(1);
  TORCH_CHECK(down.scalar_type() == torch::kHalf && out.scalar_type() == torch::kHalf &&
                  inverse.scalar_type() == torch::kInt && valid.scalar_type() == torch::kInt &&
                  down.is_contiguous() && out.is_contiguous() && down.size(1) == hidden && hidden % 8 == 0 &&
                  inverse.numel() == tokens * top && down.size(0) == tokens * top,
              "ds41 lattice MoE combine: FP16 [T * top, H] -> [T, H]");
  if (!tokens) return;
  const c10::cuda::CUDAGuard guard(down.device());
  const int64_t work = tokens * (hidden / 8);
  combine_kernel<<<unsigned(std::min<int64_t>((work + 255) / 256, 65535)), 256, 0,
                   at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const half*>(down.data_ptr<at::Half>()), inverse.data_ptr<int32_t>(),
      valid.data_ptr<int32_t>(), reinterpret_cast<half*>(out.data_ptr<at::Half>()), tokens, int(hidden), int(top));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
