// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1 routed experts for few routes per expert (K38b): the exact lattice path's arithmetic without its
// per-call canonical transcode. A CTA owns one expert's pass of up to 32 routes and blocks of 128 output
// columns. It stages the expert's IQ2_XXS / IQ2_XS / IQ1_M rows in shared memory, decodes each
// weight octet in registers with Transform_HMMA_SM70_Lattice<Type, G, 1, true>'s expressions (the TurboMind lattice
// main loop's exact decode: fp16(d * ((2s+1)/8 * signed grid)), IQ1_M fp16(d * ((2s+1) * (grid + delta)))) and runs
// the same mma.sync.m8n8k4.row.col.f32.f16.f16.f32 steps per output element in the same K order (ascending octets,
// k0..3 then k4..7 of each octet, one FP32 accumulator from +0, no split-K) as the lattice GEMM's SM70_MMA_884, so
// every FP32 gate/up and FP16 down value is the lattice's. gate|up feeds ds41_lattice_moe.cu's clamped SwiGLU
// expression in the epilogue (FP16 hidden per sorted route); down writes the FP16 per-route rows the lattice's
// combine sums. Operands: the lattice glue's sorted routes (offsets [E + 1] with the probability-0 sentinel E,
// rows / order), the rank's original banks gate/up [E, 576, 20 * block], down [E, 5120, 3 * block] (contiguous,
// as weights.expert_bank builds them). No host synchronization; ids are the caller's invariant.
#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cstdint>

#include "ds41_lattice/turbomind/kernels/gemm/lattice_codebooks.h"

namespace {

constexpr int kHidden = 5120, kInter = 576, kThreads = 128, kCols = 128, kPass = 32;

template <int Type>
struct Fmt;
template <>
struct Fmt<16> {  // IQ2_XXS
  static constexpr int kBlock = 66, kGroup = 32, kGrid = 2048;
  __device__ static const uint8_t* grid() { return turbomind::gemm::lattice_grid_16; }
};
template <>
struct Fmt<17> {  // IQ2_XS
  static constexpr int kBlock = 74, kGroup = 16, kGrid = 4096;
  __device__ static const uint8_t* grid() { return turbomind::gemm::lattice_grid_17; }
};
template <>
struct Fmt<29> {  // IQ1_M (the IQ1_S/IQ1_M grid)
  static constexpr int kBlock = 56, kGroup = 16, kGrid = 16384;
  __device__ static const uint8_t* grid() { return turbomind::gemm::lattice_grid_19; }
};

__device__ __forceinline__ uint32_t u16(const uint8_t* p) { return *reinterpret_cast<const uint16_t*>(p); }

__device__ __forceinline__ half2 half2_bits(uint32_t bits) {
  return __halves2half2(__ushort_as_half(uint16_t(bits)), __ushort_as_half(uint16_t(bits >> 16)));
}

__device__ __forceinline__ uint32_t half2_word(half2 values) {
  return uint32_t(__half_as_ushort(values.x)) | (uint32_t(__half_as_ushort(values.y)) << 16);
}

// Eight decoded weights (four half2) of one octet: Transform_HMMA_SM70_Lattice<Type, G, 1, true>::apply's body for
// one packet. `signs` (8 bits) for the IQ2 grids, `minus` (IQ1_M delta sign) otherwise.
template <int Type>
__device__ __forceinline__ void octet(const uint8_t* grid, int index, uint32_t signs, half2 factor, half2 scale,
                                      uint32_t (&f)[4]) {
  const uint2 raw = *reinterpret_cast<const uint2*>(grid + index * 8);
  const uint64_t table = uint64_t(raw.x) | (uint64_t(raw.y) << 32);
#pragma unroll
  for (int i = 0; i < 8; i += 2) {
    constexpr uint32_t magic = 0x64006400U, bias = 0x64806480U;
    const uint32_t bytes = static_cast<uint32_t>(table >> (i * 8));
    const uint32_t pair = __byte_perm(bytes, magic, 0x7170);
    half2 values = __hsub2(half2_bits(pair), half2_bits(bias));
    if constexpr (Type == 29) {
      const half delta = __float2half(signs ? -0.125f : 0.125f);
      values = __hadd2(values, __halves2half2(delta, delta));
    } else {
      uint32_t mask = ((signs >> i) & 1) << 15;
      mask |= ((signs >> (i + 1)) & 1) << 31;
      values = half2_bits(half2_word(values) ^ mask);
    }
    values = __hmul2(values, factor);
    values = __hmul2(values, scale);
    f[i / 2] = half2_word(values);
  }
}

__device__ __forceinline__ uint32_t with_parity(uint32_t signs7) { return signs7 | (uint32_t(__popc(signs7) & 1) << 7); }

// One group (kGroup columns starting at source column `col` of a staged row) -> kGroup / 8 octets, as the exact
// transcode (GroupExact) + lattice decode compose: packets, sub-scale and d read from the original block.
template <int Type>
__device__ __forceinline__ void group(const uint8_t* grid, const uint8_t* row, int col,
                                      uint32_t (&f)[Fmt<Type>::kGroup / 8][4]) {
  const uint8_t* b = row + (col / 256) * Fmt<Type>::kBlock;
  const int sub = (col % 256) / Fmt<Type>::kGroup;
  if constexpr (Type == 16) {
    const uint32_t indices = u16(b + 2 + sub * 8) | (u16(b + 4 + sub * 8) << 16);
    const uint32_t meta = u16(b + 6 + sub * 8) | (u16(b + 8 + sub * 8) << 16);
    const half2 factor = __float2half2_rn(float(2 * (meta >> 28) + 1) * 0.125f);
    const half2 scale = __half2half2(__ushort_as_half(uint16_t(u16(b))));
#pragma unroll
    for (int q = 0; q < 4; ++q)
      octet<16>(grid, (indices >> (8 * q)) & 255, with_parity((meta >> (7 * q)) & 127), factor, scale, f[q]);
  } else if constexpr (Type == 17) {
    const int nib = (b[66 + sub / 2] >> (4 * (sub % 2))) & 15;
    const half2 factor = __float2half2_rn(float(2 * nib + 1) * 0.125f);
    const half2 scale = __half2half2(__ushort_as_half(uint16_t(u16(b))));
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const uint32_t code = u16(b + 2 + (2 * sub + q) * 2);
      octet<17>(grid, code & 511, with_parity(code >> 9), factor, scale, f[q]);
    }
  } else {
    const uint32_t d = (u16(b + 48) >> 12) | ((u16(b + 50) >> 8) & 0x00f0) | ((u16(b + 52) >> 4) & 0x0f00) |
                       (u16(b + 54) & 0xf000);
    const half2 scale = __half2half2(__ushort_as_half(uint16_t(d)));
    const int local = (u16(b + 48 + 2 * (sub / 4)) >> (3 * (sub % 4))) & 7;
    const half2 factor = __float2half2_rn(float(2 * local + 1));
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int t = sub * 2 + q;
      const int high = (b[32 + t / 2] >> (4 * (t % 2))) & 15;
      octet<29>(grid, b[t] | ((high & 7) << 8), high >> 3, factor, scale, f[q]);
    }
  }
}

// The grid (biased bytes, TurboMind's lattice codebook) in shared memory, as the lattice main loop keeps it.
template <int Type>
__device__ __forceinline__ void load_grid(uint8_t* grid) {
  const auto* src = reinterpret_cast<const uint4*>(Fmt<Type>::grid());
  for (int i = threadIdx.x; i < Fmt<Type>::kGrid / 16; i += kThreads) reinterpret_cast<uint4*>(grid)[i] = src[i];
}

__device__ __forceinline__ void mma(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// The m8n8k4 quad-pair fragments as SM70_MMA_884 (M 8 x N 32 per warp) uses them: quad pair qp owns columns
// 8 qp .. 8 qp + 7; a thread's A row and B column within it are fr = lane % 4 + 4 (lane >= 16); its C values are rows
// (lane & 1) + 4 (lane >= 16) + 2 mm, columns (lane & 2) + 8 qp + 4 nn + {0, 1} at c[(nn * 2 + mm) * 2 + {0, 1}].
struct Lane {
  int lane, warp, qp, fr;
  __device__ Lane() : lane(threadIdx.x % 32), warp(threadIdx.x / 32), qp((lane >> 2) & 3), fr((lane & 3) + 4 * (lane >> 4)) {}
  __device__ int c_row(int mm) const { return (lane & 1) + 4 * (lane >> 4) + 2 * mm; }
  __device__ int c_col(int nn) const { return (lane & 2) + 8 * qp + 4 * nn; }
};

// Runs one staged K range for T row tiles: acc[t] += A rows (8 t + fr) x B column (staged row `row`). Every A
// pointer is a valid row (rows past the pass's count repeat a valid one; their C rows are discarded: MMA rows are
// independent), so the loads are unconditional and a group's A fragments are fetched before its decode.
template <int Type, int T>
__device__ __forceinline__ void run_tiles(float (&acc)[kPass / 8][8], const uint8_t* grid, const uint8_t* row,
                                          int col0, int cols, const half* const (&a)[kPass / 8], int a_col0) {
  constexpr int G = Fmt<Type>::kGroup, O = G / 8;
  for (int c = 0; c < cols; c += G) {
    uint4 x[O][T];
#pragma unroll
    for (int q = 0; q < O; ++q)
#pragma unroll
      for (int t = 0; t < T; ++t) x[q][t] = __ldg(reinterpret_cast<const uint4*>(a[t] + a_col0 + c + 8 * q));
    uint32_t f[O][4];
    group<Type>(grid, row, col0 + c, f);
#pragma unroll
    for (int q = 0; q < O; ++q) {
#pragma unroll
      for (int t = 0; t < T; ++t) {
        mma(acc[t], x[q][t].x, x[q][t].y, f[q][0], f[q][1]);
        mma(acc[t], x[q][t].z, x[q][t].w, f[q][2], f[q][3]);
      }
    }
  }
}

template <int Type>
__device__ __forceinline__ void run(float (&acc)[kPass / 8][8], const uint8_t* grid, const uint8_t* row, int col0,
                                    int cols, const half* const (&a)[kPass / 8], int a_col0, int tiles) {
  switch (tiles) {
    case 1: run_tiles<Type, 1>(acc, grid, row, col0, cols, a, a_col0); break;
    case 2: run_tiles<Type, 2>(acc, grid, row, col0, cols, a, a_col0); break;
    case 3: run_tiles<Type, 3>(acc, grid, row, col0, cols, a, a_col0); break;
    default: run_tiles<Type, 4>(acc, grid, row, col0, cols, a, a_col0); break;
  }
}

// gate|up: grid (576 * 2 / 128, items). Staged rows 0..63 = gate rows 64 bx .., 64..127 = up rows; interleaved column
// 2c (gate c) / 2c + 1 (up c) as the canonical gate|up bank. Two source blocks (512 columns) per stage.
template <int Type>
__global__ void __launch_bounds__(kThreads) gate_up_kernel(const half* __restrict__ x, const int32_t* __restrict__ rows,
                                                           const int64_t* __restrict__ order,
                                                           const float* __restrict__ weights,
                                                           const int32_t* __restrict__ offsets,
                                                           const int32_t* __restrict__ items,
                                                           const uint8_t* __restrict__ gate,
                                                           const uint8_t* __restrict__ up, half* __restrict__ hidden,
                                                           float limit) {
  constexpr int B = Fmt<Type>::kBlock, SEG = 2 * B, PITCH = SEG % 8 ? SEG : SEG + 4, WORDS = SEG / 4;
  constexpr int RB = kHidden / 256 * B;
  __shared__ __align__(16) uint8_t stage[kCols * PITCH];
  __shared__ __align__(16) uint8_t grid[Fmt<Type>::kGrid];
  const int item = items[blockIdx.y];
  if (item < 0) return;
  const int e = item >> 16, pass = (item & 65535) * kPass;
  const int begin = offsets[e], n = min(kPass, offsets[e + 1] - begin - pass);
  const int tiles = (n + 7) / 8;
  load_grid<Type>(grid);   // ordered before use by the staging barrier
  const Lane L;
  const int bc = 8 * L.qp + L.fr;                            // B column within the warp's 32
  const uint8_t* srow = stage + ((bc & 1) * 64 + 16 * L.warp + bc / 2) * PITCH;
  const int64_t ebase = int64_t(e) * kInter * RB;
  const half* a[kPass / 8];
#pragma unroll
  for (int t = 0; t < kPass / 8; ++t) {
    const int r = 8 * t + L.fr;
    a[t] = x + int64_t(rows[begin + pass + (r < n ? r : 0)]) * kHidden;
  }
  float acc[kPass / 8][8];
#pragma unroll
  for (int t = 0; t < kPass / 8; ++t)
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[t][i] = 0.f;
  for (int chunk = 0; chunk < kHidden / 512; ++chunk) {
    __syncthreads();
    for (int w = threadIdx.x; w < kCols * WORDS; w += kThreads) {
      const int rr = w / WORDS, wi = w % WORDS;
      const uint8_t* src = (rr < 64 ? gate : up) + ebase + int64_t(64 * blockIdx.x + rr % 64) * RB + chunk * SEG;
      reinterpret_cast<uint32_t*>(stage + rr * PITCH)[wi] = __ldg(reinterpret_cast<const uint32_t*>(src) + wi);
    }
    __syncthreads();
    run<Type>(acc, grid, srow, 0, 512, a, chunk * 512, tiles);
  }
#pragma unroll
  for (int t = 0; t < kPass / 8; ++t) {
#pragma unroll
    for (int mm = 0; mm < 2; ++mm) {
      const int r = 8 * t + L.c_row(mm);
      if (t >= tiles || r >= n) continue;
      const int64_t p = begin + pass + r;
      const float w = weights[order[p]];
#pragma unroll
      for (int nn = 0; nn < 2; ++nn) {
        // ds41_lattice_moe.cu swiglu_kernel's expression (gate column 2c, up 2c + 1).
        float g = acc[t][(nn * 2 + mm) * 2], u = acc[t][(nn * 2 + mm) * 2 + 1];
        g = g > limit ? limit : g;
        u = u < -limit ? -limit : u;
        u = u > limit ? limit : u;
        const float s = __fdiv_rn(g, __fadd_rn(1.0f, expf(-g)));
        const int c = 64 * blockIdx.x + 16 * L.warp + L.c_col(nn) / 2;
        hidden[p * kInter + c] = __float2half_rn(__fmul_rn(__fmul_rn(s, u), w));
      }
    }
  }
}

// down: grid (5120 / 128 / kDownTiles, items); per 128-column tile the CTA's 128 source rows (3 blocks each,
// contiguous) are staged once; K window [left, left + 576) of the 768 source columns.
constexpr int kDownTiles = 4;
template <int Type>
__global__ void __launch_bounds__(kThreads) down_kernel(const half* __restrict__ hidden,
                                                        const int32_t* __restrict__ offsets,
                                                        const int32_t* __restrict__ items,
                                                        const uint8_t* __restrict__ down, int left,
                                                        half* __restrict__ out) {
  constexpr int B = Fmt<Type>::kBlock, RB = 3 * B, WORDS = kCols * RB / 4;
  __shared__ __align__(16) uint8_t stage[kCols * RB];
  __shared__ __align__(16) uint8_t grid[Fmt<Type>::kGrid];
  const int item = items[blockIdx.y];
  if (item < 0) return;
  const int e = item >> 16, pass = (item & 65535) * kPass;
  const int begin = offsets[e], n = min(kPass, offsets[e + 1] - begin - pass);
  const int tiles = (n + 7) / 8;
  load_grid<Type>(grid);
  const Lane L;
  const uint8_t* srow = stage + (32 * L.warp + 8 * L.qp + L.fr) * RB;
  for (int tile = blockIdx.x * kDownTiles; tile < (blockIdx.x + 1) * kDownTiles; ++tile) {
    const auto* src = reinterpret_cast<const uint32_t*>(down + (int64_t(e) * kHidden + kCols * tile) * RB);
    __syncthreads();
    for (int w = threadIdx.x; w < WORDS; w += kThreads) reinterpret_cast<uint32_t*>(stage)[w] = __ldg(src + w);
    __syncthreads();
    const half* a[kPass / 8];
#pragma unroll
    for (int t = 0; t < kPass / 8; ++t) {
      const int r = 8 * t + L.fr;
      a[t] = hidden + int64_t(begin + pass + (r < n ? r : 0)) * kInter;
    }
    float acc[kPass / 8][8];
#pragma unroll
    for (int t = 0; t < kPass / 8; ++t)
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[t][i] = 0.f;
    run<Type>(acc, grid, srow, left, kInter, a, 0, tiles);
#pragma unroll
    for (int t = 0; t < kPass / 8; ++t) {
#pragma unroll
      for (int mm = 0; mm < 2; ++mm) {
        const int r = 8 * t + L.c_row(mm);
        if (t >= tiles || r >= n) continue;
        half* o = out + int64_t(begin + pass + r) * kHidden + kCols * tile + 32 * L.warp;
#pragma unroll
        for (int nn = 0; nn < 2; ++nn)
          *reinterpret_cast<half2*>(o + L.c_col(nn)) =
              __floats2half2_rn(acc[t][(nn * 2 + mm) * 2], acc[t][(nn * 2 + mm) * 2 + 1]);
      }
    }
  }
}

// Work items (expert << 16 | pass) for every kPass-route pass of every expert, ascending; -1 fills the rest of
// `items` (caller reserves E + ceil(routes / kPass)). Offsets are the monotone search results for the sorted
// local routes, bounded by their total count. One CTA, serial scan over E.
__global__ void items_kernel(const int32_t* offsets, int experts, int32_t* items, int capacity) {
  __shared__ int start[1025];
  if (threadIdx.x == 0) {
    int total = 0;
    for (int e = 0; e < experts; ++e) {
      start[e] = total;
      total += (offsets[e + 1] - offsets[e] + kPass - 1) / kPass;
    }
    start[experts] = total;
  }
  __syncthreads();
  for (int e = threadIdx.x; e < experts; e += blockDim.x)
    for (int k = start[e]; k < start[e + 1]; ++k) items[k] = (e << 16) | (k - start[e]);
  for (int k = start[experts] + threadIdx.x; k < capacity; k += blockDim.x) items[k] = -1;
}

void check(const torch::Tensor& t, const torch::Tensor& like, at::ScalarType type, const char* what) {
  TORCH_CHECK(t.is_cuda() && t.device() == like.device() && t.scalar_type() == type && t.is_contiguous(),
              "ds41 lattice direct: ", what, " must be a contiguous CUDA tensor of the expected dtype");
}

int block_bytes(int64_t type) {
  switch (type) {
    case 16: return Fmt<16>::kBlock;
    case 17: return Fmt<17>::kBlock;
    case 29: return Fmt<29>::kBlock;
  }
  TORCH_CHECK(false, "ds41 lattice direct: GGUF type ", type, " unsupported (16, 17, 29)");
}

}  // namespace

void ds41_lattice_direct_items(const torch::Tensor& offsets, torch::Tensor items) {
  check(offsets, offsets, torch::kInt, "offsets");
  check(items, offsets, torch::kInt, "items");
  const int64_t experts = offsets.numel() - 1;
  TORCH_CHECK(experts > 0 && experts <= 1024 && items.numel() > 0 && items.numel() <= 65535,
              "ds41 lattice direct items: geometry");
  const c10::cuda::CUDAGuard guard(offsets.device());
  items_kernel<<<1, 256, 0, at::cuda::getCurrentCUDAStream()>>>(offsets.data_ptr<int32_t>(), int(experts),
                                                                 items.data_ptr<int32_t>(), int(items.numel()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// hidden[p] = clamped SwiGLU of the exact lattice gate|up for sorted route p < offsets[E] (others untouched).
void ds41_lattice_direct_gate_up(const torch::Tensor& x, const torch::Tensor& rows, const torch::Tensor& order,
                                 const torch::Tensor& weights, const torch::Tensor& offsets, const torch::Tensor& items,
                                 const torch::Tensor& gate, const torch::Tensor& up, int64_t type, torch::Tensor hidden,
                                 double limit) {
  check(items, x, torch::kInt, "items");
  check(x, x, torch::kHalf, "x");
  check(rows, x, torch::kInt, "rows");
  check(order, x, torch::kLong, "order");
  check(weights, x, torch::kFloat, "weights");
  check(offsets, x, torch::kInt, "offsets");
  check(gate, x, torch::kByte, "gate");
  check(up, x, torch::kByte, "up");
  check(hidden, x, torch::kHalf, "hidden");
  const int bb = block_bytes(type);
  const int64_t experts = gate.size(0);
  TORCH_CHECK(x.dim() == 2 && x.size(1) == kHidden && gate.dim() == 3 && gate.sizes() == up.sizes() &&
                  gate.size(1) == kInter && gate.size(2) == kHidden / 256 * bb && offsets.numel() == experts + 1 &&
                  items.numel() > 0 && items.numel() <= 65535 &&
                  hidden.dim() == 2 && hidden.size(1) == kInter && hidden.size(0) == rows.numel() &&
                  order.numel() == rows.numel() && weights.numel() == rows.numel() &&
                  reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(gate.data_ptr()) % 4 == 0 &&
                  reinterpret_cast<uintptr_t>(up.data_ptr()) % 4 == 0 && experts > 0 && experts <= 1024,
              "ds41 lattice direct gate|up: geometry");
  if (!rows.numel()) return;
  const c10::cuda::CUDAGuard guard(x.device());
  const dim3 grid(2 * kInter / kCols, unsigned(items.numel()));
  const auto stream = at::cuda::getCurrentCUDAStream();
  auto* xp = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
  auto* hp = reinterpret_cast<half*>(hidden.data_ptr<at::Half>());
#define LAUNCH(T)                                                                                                   \
  gate_up_kernel<T><<<grid, kThreads, 0, stream>>>(xp, rows.data_ptr<int32_t>(), order.data_ptr<int64_t>(),        \
                                                   weights.data_ptr<float>(), offsets.data_ptr<int32_t>(),         \
                                                   items.data_ptr<int32_t>(),                                      \
                                                   gate.data_ptr<uint8_t>(), up.data_ptr<uint8_t>(), hp, float(limit))
  if (type == 16) LAUNCH(16);
  else if (type == 17) LAUNCH(17);
  else LAUNCH(29);
#undef LAUNCH
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// out[p] = FP16 exact lattice down row of sorted route p < offsets[E] (others untouched).
void ds41_lattice_direct_down(const torch::Tensor& hidden, const torch::Tensor& offsets, const torch::Tensor& items,
                              const torch::Tensor& down, int64_t type, int64_t left, torch::Tensor out) {
  check(items, hidden, torch::kInt, "items");
  check(hidden, hidden, torch::kHalf, "hidden");
  check(offsets, hidden, torch::kInt, "offsets");
  check(down, hidden, torch::kByte, "down");
  check(out, hidden, torch::kHalf, "out");
  const int bb = block_bytes(type);
  const int64_t experts = down.size(0);
  TORCH_CHECK(hidden.dim() == 2 && hidden.size(1) == kInter && down.dim() == 3 && down.size(1) == kHidden &&
                  down.size(2) == 3 * bb && offsets.numel() == experts + 1 &&
                  items.numel() > 0 && items.numel() <= 65535 &&
                  out.dim() == 2 && out.size(1) == kHidden && out.size(0) == hidden.size(0) &&
                  left >= 0 && left <= 3 * 256 - kInter && left % 64 == 0 &&
                  reinterpret_cast<uintptr_t>(hidden.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(out.data_ptr()) % 4 == 0 &&
                  reinterpret_cast<uintptr_t>(down.data_ptr()) % 4 == 0 && experts > 0 && experts <= 1024,
              "ds41 lattice direct down: geometry");
  if (!hidden.size(0)) return;
  const c10::cuda::CUDAGuard guard(hidden.device());
  const dim3 grid(kHidden / kCols / kDownTiles, unsigned(items.numel()));
  const auto stream = at::cuda::getCurrentCUDAStream();
  auto* hp = reinterpret_cast<const half*>(hidden.data_ptr<at::Half>());
  auto* op = reinterpret_cast<half*>(out.data_ptr<at::Half>());
  if (type == 16) down_kernel<16><<<grid, kThreads, 0, stream>>>(hp, offsets.data_ptr<int32_t>(), items.data_ptr<int32_t>(), down.data_ptr<uint8_t>(), int(left), op);
  else if (type == 17) down_kernel<17><<<grid, kThreads, 0, stream>>>(hp, offsets.data_ptr<int32_t>(), items.data_ptr<int32_t>(), down.data_ptr<uint8_t>(), int(left), op);
  else down_kernel<29><<<grid, kThreads, 0, stream>>>(hp, offsets.data_ptr<int32_t>(), items.data_ptr<int32_t>(), down.data_ptr<uint8_t>(), int(left), op);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
