// DeepSeek-V4.1 DSpark routed experts: MXFP4 (E2M1 pairs + one E8M0 scale per 32 inputs) on SM70.
// TensorFold-owned. Weight decode and arithmetic (the reference contract of 1Cat-vLLM's TurboMind MXFP4 grouped
// GEMM, mxfp4_sm70_moe.py @4d57473d: FP16 activations times the exact weights, FP32 accumulation):
//  * every E2M1 code is decoded to its doubled value 2*e2m1 in -12..12 (an exact integer), and a block's
//    weights are those integers times 2^(s - 128) (s = the E8M0 byte), so no weight value is ever rounded;
//  * per block of 32 inputs the products int*x are exact in FP32 and summed in FP32 in ascending input order
//    (one fused multiply-add chain from +0), then scaled by the power of two (exact) and accumulated in FP32;
//    lane l of a warp owns blocks l, l + 32, ... in ascending order and the 32 lane sums meet in a fixed xor
//    butterfly. Every output element is therefore one fixed sequence of FP32 operations of its own route.
// Rounding boundaries follow the reference: FP16 gate/up per route; SwiGLU as vLLM silu_and_mul_with_clamp
// (gate = min(g, 10), up = clamp(u, -10, 10), fp16(silu) * up in FP16); FP16 per-route down output; the
// route-weighted sum in FP32 in route order, rounded once to FP16 (or, split ETP, one unweighted FP32 plane per
// route for the collective and finish_partials).
// Schedule (expert-major): plan_kernel groups this rank's routes by local expert into units of at most kChunk
// routes (experts ascending, routes ascending inside an expert). Each gate/up and down block serves one unit and
// eight output rows: it reads each weight row once for all of the unit's routes and decodes its codes once
// (shared-memory table), so a launch's weight traffic and decode work scale with the active experts, not with
// the routes. The schedule changes no route's arithmetic (above), so results do not depend on the batch, on the
// other routes or on the unit grouping.
// Route ids are this rank's local expert indices; -1 marks a route owned by another rank (contributes nothing,
// reads nothing). An id outside [-1, E) traps the device.
#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/MemoryOverlap.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <limits>

namespace {

constexpr int kWarps = 8;
constexpr int kChunk = 4;           // routes per unit (one expert)
constexpr int kMaxRoutes = 4096;    // plan_kernel shared memory bound
constexpr int kMaxExperts = 1024;
// The default per-block shared-memory limit (no opt-in attribute) covers the dynamic activation rows
// (2 * K * kChunk bytes) plus each kernel's static E2M1 table: K <= 6112.
constexpr int64_t kMaxRowBytes = 48 * 1024 - 16 * sizeof(float);

__device__ __forceinline__ float block_scale(uint8_t s) {
  // 2^(s - 128) for the doubled E2M1 integers; s - 128 in [-128, 127] is exact in FP32 (s = 0: subnormal).
  return ldexpf(1.f, int(s) - 128);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int offset = 16; offset; offset >>= 1) v += __shfl_xor_sync(0xffffffff, v, offset);
  return v;
}

// Doubled E2M1 values as FP32, one table per block in shared memory (16 words in 16 banks: lanes never conflict).
__device__ __forceinline__ void fill_table(float* table) {
  if (threadIdx.x < 16) {
    const int c = threadIdx.x, m = c & 7;
    const int magnitude = m < 2 ? m : (2 | (m & 1)) << ((m >> 1) - 1);  // 0 1 2 3 4 6 8 12
    table[c] = float(c & 8 ? -magnitude : magnitude);
  }
}

// Workspace (int32): [0] units, [1] unowned routes, then expert[R], first[R], size[R], order[R], unowned[R].
struct Plan {
  const int* base;
  int routes;
  __device__ int units() const { return __ldg(base); }
  __device__ int unowned_count() const { return __ldg(base + 1); }
  __device__ int expert(int u) const { return __ldg(base + 2 + u); }
  __device__ int first(int u) const { return __ldg(base + 2 + routes + u); }
  __device__ int size(int u) const { return __ldg(base + 2 + 2 * routes + u); }
  __device__ int order(int i) const { return __ldg(base + 2 + 3 * routes + i); }
  __device__ int unowned(int i) const { return __ldg(base + 2 + 4 * routes + i); }
};

// One block: count routes per expert, emit units in ascending expert order and the routes of each expert in
// ascending route order (deterministic), and list the routes no local expert owns.
__global__ void plan_kernel(int* ws, const int* ids, int routes, int experts) {
  extern __shared__ int shared[];
  int* id = shared;                 // [routes]
  int* count = shared + routes;     // [experts]
  int* first = count + experts;     // [experts]
  for (int t = threadIdx.x; t < routes; t += blockDim.x) {
    const int e = ids[t];
    if (e < -1 || e >= experts) __trap();
    id[t] = e;
  }
  for (int e = threadIdx.x; e < experts; e += blockDim.x) count[e] = 0;
  __syncthreads();
  for (int t = threadIdx.x; t < routes; t += blockDim.x)
    if (id[t] >= 0) atomicAdd(&count[id[t]], 1);
  __syncthreads();
  if (threadIdx.x == 0) {
    int at = 0, units = 0;
    for (int e = 0; e < experts; ++e) {
      const int n = count[e];
      first[e] = at;
      for (int k = 0; k < n; k += kChunk, ++units) {
        ws[2 + units] = e;
        ws[2 + routes + units] = at + k;
        ws[2 + 2 * routes + units] = min(kChunk, n - k);
      }
      at += n;
    }
    ws[0] = units;
    ws[1] = routes - at;
  }
  __syncthreads();
  for (int t = threadIdx.x; t < routes; t += blockDim.x) {
    const int e = id[t];
    int before = 0;
    for (int s = 0; s < t; ++s) before += e >= 0 ? id[s] == e : id[s] < 0;
    if (e >= 0) {
      ws[2 + 3 * routes + first[e] + before] = t;
    } else {
      ws[2 + 4 * routes + before] = t;
    }
  }
}

// Shared activation rows: [kChunk][k / 8] uint4 (8 FP16 each). The four 16-byte pieces of input block b are
// rotated by (b >> 1) & 3 so that the 8 lanes of a 128-bit shared-load phase (blocks b..b+7) hit distinct banks.
__device__ __forceinline__ int piece(int b, int c) { return b * 4 + ((c + (b >> 1)) & 3); }

__device__ __forceinline__ void load_rows(uint4* rows, const half* x, const Plan& plan, int first, int size,
                                          int k, int top, bool by_token) {
  const int pieces = k / 8;
  for (int i = threadIdx.x; i < size * pieces; i += blockDim.x) {
    const int r = i / pieces, c = i % pieces;
    const int route = plan.order(first + r);
    const int64_t row = by_token ? route / top : route;
    rows[r * pieces + piece(c / 4, c % 4)] = __ldg(reinterpret_cast<const uint4*>(x + row * k) + c);
  }
}

// FP32 block sums of eight codes (one 32-bit word) with eight FP16 inputs, chained in ascending input order.
__device__ __forceinline__ float chain8(const float* w, const uint4 xv, float acc) {
  const half2* h = reinterpret_cast<const half2*>(&xv);
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const float2 f = __half22float2(h[q]);
    acc = fmaf(w[2 * q], f.x, acc);
    acc = fmaf(w[2 * q + 1], f.y, acc);
  }
  return acc;
}

__device__ __forceinline__ void decode8(const float* table, uint32_t word, float* w) {
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t byte = (word >> (8 * j)) & 0xFF;
    w[2 * j] = table[byte & 15];
    w[2 * j + 1] = table[byte >> 4];
  }
}

__device__ __forceinline__ uint32_t word_of(const uint4& v, int c) {
  return c == 0 ? v.x : c == 1 ? v.y : c == 2 ? v.z : v.w;
}

__device__ __forceinline__ half swiglu_value(half g, half u) {
  // vLLM act_and_mul_kernel<silu_kernel, HAS_CLAMP>: clamp in FP32 then back to half, silu in FP32 to half,
  // and the half product.
  const half gc = __float2half_rn(fminf(__half2float(g), 10.f));
  const half uc = __float2half_rn(fmaxf(fminf(__half2float(u), 10.f), -10.f));
  const float gf = __half2float(gc);
  const half s = __float2half_rn(gf / (1.f + expf(-gf)));
  return __hmul(s, uc);
}

// inter [routes, N] FP16 = SwiGLU(fp16(gate . x), fp16(up . x)); one warp per output row n of one unit.
__global__ __launch_bounds__(kWarps * 32) void gate_up_kernel(
    half* inter, const half* x, const int* ws, const uint8_t* gate, const uint8_t* gate_s, const uint8_t* up,
    const uint8_t* up_s, int n_rows, int k, int top, int routes) {
  extern __shared__ uint4 rows[];
  __shared__ float table[16];
  const Plan plan{ws, routes};
  const int u = blockIdx.y;
  if (u >= plan.units()) return;
  const int e = plan.expert(u), first = plan.first(u), size = plan.size(u);
  fill_table(table);
  load_rows(rows, x, plan, first, size, k, top, true);
  __syncthreads();
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int n = blockIdx.x * kWarps + warp;
  if (n >= n_rows) return;
  const int blocks = k / 32, pieces = k / 8;
  const int64_t row = int64_t(e) * n_rows + n;
  const uint4* gw = reinterpret_cast<const uint4*>(gate + row * (k / 2));
  const uint4* uw = reinterpret_cast<const uint4*>(up + row * (k / 2));
  const uint8_t* gs = gate_s + row * blocks;
  const uint8_t* us = up_s + row * blocks;
  float ga[kChunk], ua[kChunk];
#pragma unroll
  for (int r = 0; r < kChunk; ++r) ga[r] = ua[r] = 0.f;
  for (int b = lane; b < blocks; b += 32) {
    const uint4 g4 = __ldg(gw + b), u4 = __ldg(uw + b);
    const float g_scale = block_scale(__ldg(gs + b)), u_scale = block_scale(__ldg(us + b));
    float gb[kChunk], ub[kChunk];
#pragma unroll
    for (int r = 0; r < kChunk; ++r) gb[r] = ub[r] = 0.f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      float wg[8], wu[8];
      decode8(table, word_of(g4, c), wg);
      decode8(table, word_of(u4, c), wu);
#pragma unroll
      for (int r = 0; r < kChunk; ++r) {
        if (r < size) {
          const uint4 xv = rows[r * pieces + piece(b, c)];
          gb[r] = chain8(wg, xv, gb[r]);
          ub[r] = chain8(wu, xv, ub[r]);
        }
      }
    }
#pragma unroll
    for (int r = 0; r < kChunk; ++r) {
      ga[r] += gb[r] * g_scale;
      ua[r] += ub[r] * u_scale;
    }
  }
#pragma unroll
  for (int r = 0; r < kChunk; ++r) {
    if (r < size) {
      const float g = warp_sum(ga[r]), v = warp_sum(ua[r]);
      if (!lane) inter[int64_t(plan.order(first + r)) * n_rows + n] = swiglu_value(__float2half_rn(g), __float2half_rn(v));
    }
  }
}

// Down rows of one unit: one warp per output dimension n. Partials: FP32 plane [top, M, H] per route position
// (+0 for unowned routes); otherwise FP16 per-route rows [routes, H] for combine_kernel.
template <bool Partials>
__global__ __launch_bounds__(kWarps * 32) void down_kernel(
    void* out, const half* inter, const int* ws, const uint8_t* down, const uint8_t* down_s, int hidden, int k,
    int top, int routes) {
  extern __shared__ uint4 rows[];
  __shared__ float table[16];
  const Plan plan{ws, routes};
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int n = blockIdx.x * kWarps + warp;
  const int u = blockIdx.y, units = plan.units();
  const int64_t tokens = routes / top;
  if (u >= units) {
    if constexpr (Partials) {
      const int i = u - units;
      if (i < plan.unowned_count() && n < hidden && !lane) {
        const int route = plan.unowned(i);
        static_cast<float*>(out)[(int64_t(route % top) * tokens + route / top) * hidden + n] = 0.f;
      }
    }
    return;
  }
  const int e = plan.expert(u), first = plan.first(u), size = plan.size(u);
  fill_table(table);
  load_rows(rows, inter, plan, first, size, k, top, false);
  __syncthreads();
  if (n >= hidden) return;
  const int blocks = k / 32, pieces = k / 8;
  const int64_t row = int64_t(e) * hidden + n;
  const uint4* w = reinterpret_cast<const uint4*>(down + row * (k / 2));
  const uint8_t* s = down_s + row * blocks;
  float acc[kChunk];
#pragma unroll
  for (int r = 0; r < kChunk; ++r) acc[r] = 0.f;
  for (int b = lane; b < blocks; b += 32) {
    const uint4 w4 = __ldg(w + b);
    const float scale = block_scale(__ldg(s + b));
    float sum[kChunk];
#pragma unroll
    for (int r = 0; r < kChunk; ++r) sum[r] = 0.f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      float wd[8];
      decode8(table, word_of(w4, c), wd);
#pragma unroll
      for (int r = 0; r < kChunk; ++r)
        if (r < size) sum[r] = chain8(wd, rows[r * pieces + piece(b, c)], sum[r]);
    }
#pragma unroll
    for (int r = 0; r < kChunk; ++r) acc[r] += sum[r] * scale;
  }
#pragma unroll
  for (int r = 0; r < kChunk; ++r) {
    if (r < size) {
      const float v = warp_sum(acc[r]);
      if (!lane) {
        const int route = plan.order(first + r);
        if constexpr (Partials) {
          static_cast<float*>(out)[(int64_t(route % top) * tokens + route / top) * hidden + n] = v;
        } else {
          static_cast<half*>(out)[int64_t(route) * hidden + n] = __float2half_rn(v);
        }
      }
    }
  }
}

// out [M, H] FP16: the FP32 route-weighted sum of the FP16 route rows in route order, rounded once.
__global__ void combine_kernel(half* out, const half* route_rows, const int* ids, const float* probs, int64_t elements,
                               int hidden, int top) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= elements) return;
  const int64_t m = i / hidden, n = i % hidden;
  float total = 0.f;
  for (int r = 0; r < top; ++r) {
    const int64_t route = m * top + r;
    if (ids[route] < 0) continue;
    total += __half2float(route_rows[route * hidden + n]) * probs[route];
  }
  out[i] = __float2half_rn(total);
}

__global__ void finish_partials_kernel(float* out, const float* planes, const int64_t* ids, const float* probs,
                                       int64_t elements, int64_t hidden, int top, int experts) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= elements) return;
  const int64_t row = i / hidden;
  float routed = 0.f;
  for (int r = 0; r < top; ++r) {
    const int64_t route = row * top + r;
    const int64_t expert = ids[route];
    if (expert < -1 || expert >= experts) {
      __trap();
      return;
    }
    if (expert == -1) continue;
    const float complete_expert = __half2float(__float2half_rn(planes[int64_t(r) * elements + i]));
    routed = __fadd_rn(routed, __fmul_rn(complete_expert, probs[route]));
  }
  const float complete_routed = __half2float(__float2half_rn(routed));
  const float complete_shared = __half2float(__float2half_rn(planes[int64_t(top) * elements + i]));
  out[i] = __fadd_rn(complete_routed, complete_shared);
}

void check_cuda(const torch::Tensor& t, const char* name, at::ScalarType type) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == type, name,
              " must be a contiguous CUDA tensor of the expected dtype");
}

int64_t workspace_ints(int64_t routes) { return 2 + 5 * routes; }

void check_plan(const torch::Tensor& ws, int64_t routes) {
  check_cuda(ws, "plan workspace", at::kInt);
  TORCH_CHECK(routes >= 1 && routes <= kMaxRoutes && ws.numel() == workspace_ints(routes),
              "plan workspace must hold 2 + 5 * routes int32 for 1..4096 routes");
}

}  // namespace

int64_t mxfp4_workspace_ints(int64_t routes) { return workspace_ints(routes); }

void mxfp4_plan(torch::Tensor ws, const torch::Tensor& ids, int64_t experts) {
  check_cuda(ids, "ids", at::kInt);
  TORCH_CHECK(ids.dim() == 2 && ids.size(1) >= 1 && ids.size(1) <= 8, "ids [M, top<=8]");
  TORCH_CHECK(experts >= 1 && experts <= kMaxExperts, "1..1024 local experts");
  const int64_t routes = ids.numel();
  check_plan(ws, routes);
  TORCH_CHECK(ws.device() == ids.device(), "plan workspace and ids share a device");
  const c10::cuda::CUDAGuard guard(ids.device());
  plan_kernel<<<1, 256, (routes + 2 * experts) * sizeof(int), at::cuda::getCurrentCUDAStream()>>>(
      ws.data_ptr<int>(), ids.data_ptr<int>(), int(routes), int(experts));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void mxfp4_gate_up(torch::Tensor inter, const torch::Tensor& x, const torch::Tensor& ws, int64_t top,
                   const torch::Tensor& gate, const torch::Tensor& gate_s, const torch::Tensor& up,
                   const torch::Tensor& up_s) {
  check_cuda(inter, "inter", at::kHalf);
  check_cuda(x, "x", at::kHalf);
  for (const auto* t : {&gate, &gate_s, &up, &up_s}) check_cuda(*t, "expert bank", at::kByte);
  TORCH_CHECK(gate.dim() == 3 && gate_s.dim() == 3 && gate.sizes() == up.sizes() && gate_s.sizes() == up_s.sizes(),
              "gate/up banks [E, N, K/2] with scales [E, N, K/32]");
  const int64_t experts = gate.size(0), n = gate.size(1), k = gate.size(2) * 2;
  TORCH_CHECK(gate_s.size(0) == experts && gate_s.size(1) == n && gate_s.size(2) * 32 == k && k % 32 == 0,
              "gate scales do not cover the bank");
  TORCH_CHECK(x.dim() == 2 && x.size(1) == k && k * 2 * kChunk <= kMaxRowBytes, "x [M, K] with K <= 6112");
  TORCH_CHECK(top >= 1 && top <= 8, "top 1..8");
  const int64_t routes = x.size(0) * top;
  check_plan(ws, routes);
  TORCH_CHECK(inter.dim() == 2 && inter.size(0) == routes && inter.size(1) == n && n % kWarps == 0,
              "inter [routes, N]");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(gate.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(up.data_ptr()) % 16 == 0
              && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && (k / 2) % 16 == 0, "16-byte aligned rows");
  for (const auto* t : {&x, &ws, &gate, &gate_s, &up, &up_s}) {
    TORCH_CHECK(t->device() == inter.device(), "gate/up operands share a device");
    at::assert_no_overlap(inter, *t);
  }
  const c10::cuda::CUDAGuard guard(inter.device());
  dim3 grid(n / kWarps, routes);
  gate_up_kernel<<<grid, 32 * kWarps, k * 2 * kChunk, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<half*>(inter.data_ptr()), reinterpret_cast<const half*>(x.data_ptr()), ws.data_ptr<int>(),
      gate.data_ptr<uint8_t>(), gate_s.data_ptr<uint8_t>(), up.data_ptr<uint8_t>(), up_s.data_ptr<uint8_t>(),
      int(n), int(k), int(top), int(routes));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void mxfp4_down(torch::Tensor out, const torch::Tensor& inter, const torch::Tensor& ws, int64_t top,
                const torch::Tensor& down, const torch::Tensor& down_s, bool partials) {
  check_cuda(out, "out", partials ? at::kFloat : at::kHalf);
  check_cuda(inter, "inter", at::kHalf);
  check_cuda(down, "down", at::kByte);
  check_cuda(down_s, "down_s", at::kByte);
  TORCH_CHECK(down.dim() == 3 && down_s.dim() == 3, "down bank [E, H, K/2] with scales [E, H, K/32]");
  const int64_t experts = down.size(0), hidden = down.size(1), k = down.size(2) * 2;
  TORCH_CHECK(down_s.size(0) == experts && down_s.size(1) == hidden && down_s.size(2) * 32 == k && k % 32 == 0,
              "down scales do not cover the bank");
  TORCH_CHECK(top >= 1 && top <= 8 && inter.dim() == 2 && inter.size(1) == k && inter.size(0) % top == 0
              && k * 2 * kChunk <= kMaxRowBytes && hidden % kWarps == 0 && hidden <= std::numeric_limits<int>::max(),
              "inter [routes, K] with K <= 6112");
  const int64_t routes = inter.size(0), tokens = routes / top;
  check_plan(ws, routes);
  if (partials) {
    TORCH_CHECK(out.dim() == 3 && out.size(0) == top && out.size(1) == tokens && out.size(2) == hidden,
                "down partials require FP32 [top, M, H]");
  } else {
    TORCH_CHECK(out.dim() == 2 && out.size(0) == routes && out.size(1) == hidden, "down route rows [routes, H]");
  }
  TORCH_CHECK(reinterpret_cast<uintptr_t>(down.data_ptr()) % 16 == 0
              && reinterpret_cast<uintptr_t>(inter.data_ptr()) % 16 == 0 && (k / 2) % 16 == 0, "16-byte aligned rows");
  for (const auto* t : {&inter, &ws, &down, &down_s}) {
    TORCH_CHECK(t->device() == out.device(), "down operands share a device");
    at::assert_no_overlap(out, *t);
  }
  const c10::cuda::CUDAGuard guard(out.device());
  dim3 grid(hidden / kWarps, routes);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (partials) {
    down_kernel<true><<<grid, 32 * kWarps, k * 2 * kChunk, stream>>>(
        out.data_ptr(), reinterpret_cast<const half*>(inter.data_ptr()), ws.data_ptr<int>(), down.data_ptr<uint8_t>(),
        down_s.data_ptr<uint8_t>(), int(hidden), int(k), int(top), int(routes));
  } else {
    down_kernel<false><<<grid, 32 * kWarps, k * 2 * kChunk, stream>>>(
        out.data_ptr(), reinterpret_cast<const half*>(inter.data_ptr()), ws.data_ptr<int>(), down.data_ptr<uint8_t>(),
        down_s.data_ptr<uint8_t>(), int(hidden), int(k), int(top), int(routes));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void mxfp4_combine(torch::Tensor out, const torch::Tensor& route_rows, const torch::Tensor& ids,
                   const torch::Tensor& probs) {
  check_cuda(out, "out", at::kHalf);
  check_cuda(route_rows, "route rows", at::kHalf);
  check_cuda(ids, "ids", at::kInt);
  check_cuda(probs, "probs", at::kFloat);
  TORCH_CHECK(ids.dim() == 2 && ids.size(1) >= 1 && ids.size(1) <= 8 && probs.sizes() == ids.sizes()
              && out.dim() == 2 && out.size(0) == ids.size(0) && out.size(1) > 0
              && out.size(1) <= std::numeric_limits<int>::max()
              && route_rows.dim() == 2 && route_rows.size(0) == ids.numel() && route_rows.size(1) == out.size(1),
              "combine requires [M*top, H] route rows, [M, top] ids/probabilities and [M, H] output");
  for (const auto* t : {&route_rows, &ids, &probs}) {
    TORCH_CHECK(t->device() == out.device(), "combine operands share a device");
    at::assert_no_overlap(out, *t);
  }
  if (!out.numel()) return;
  constexpr int threads = 256;
  const int64_t blocks = 1 + (out.numel() - 1) / threads;
  TORCH_CHECK(blocks <= std::numeric_limits<int>::max(), "combine launch is too large");
  const c10::cuda::CUDAGuard guard(out.device());
  combine_kernel<<<int(blocks), threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<half*>(out.data_ptr()), reinterpret_cast<const half*>(route_rows.data_ptr()),
      ids.data_ptr<int>(), probs.data_ptr<float>(), out.numel(), int(out.size(1)), int(ids.size(1)));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void mxfp4_finish_partials(torch::Tensor out, const torch::Tensor& planes, const torch::Tensor& ids,
                           const torch::Tensor& probs, int experts) {
  check_cuda(out, "out", at::kFloat);
  check_cuda(planes, "complete branch planes", at::kFloat);
  check_cuda(ids, "global ids", at::kLong);
  check_cuda(probs, "route probabilities", at::kFloat);
  TORCH_CHECK(ids.dim() == 2 && ids.size(1) >= 1 && ids.size(1) <= 8 && probs.sizes() == ids.sizes()
              && out.dim() == 2 && out.size(0) == ids.size(0) && out.size(1) > 0 && experts > 0
              && planes.dim() == 3 && planes.size(0) == ids.size(1) + 1
              && planes.size(1) == out.size(0) && planes.size(2) == out.size(1),
              "complete partials require [top+1, M, H] planes and matching ids/probabilities");
  for (const auto* input : {&planes, &ids, &probs}) {
    TORCH_CHECK(input->device() == out.device(), "complete partials require same-device inputs");
    at::assert_no_overlap(out, *input);
  }
  if (!out.numel()) return;
  constexpr int threads = 256;
  const int64_t blocks = 1 + (out.numel() - 1) / threads;
  TORCH_CHECK(blocks <= std::numeric_limits<int>::max(), "complete partials launch is too large");
  const c10::cuda::CUDAGuard guard(out.device());
  finish_partials_kernel<<<int(blocks), threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      out.data_ptr<float>(), planes.data_ptr<float>(), ids.data_ptr<int64_t>(), probs.data_ptr<float>(), out.numel(),
      out.size(1), int(ids.size(1)), experts);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
