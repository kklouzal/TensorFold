// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Original GGUF expert rows -> TurboMind canonical grouped-GEMM storage, in
// one pass and without temporaries, for prefill of experts kept in their
// original encoding.
//
// Layout (that of gguf_device_transcode.py's codecs followed by the
// gguf_lattice_sm70_prepare operators):
//   weight packet (n, k8) at ((n / 32) * (K / 8) + k8) * 32 + n % 32
//   stats (g, n) at g * N + n
//
// One CTA converts one pack of 32 output columns of one expert. Its source
// rows, or their part of each plane, are contiguous, so the CTA first copies
// them into shared memory with 8-byte loads (coalesced), then decodes from
// shared memory. Gate and up are interleaved: output column 2r is
// row r of the first source and 2r + 1 row r of the second, the
// order TurboMind's gated-SiLU epilogue expects.
#pragma once
#include <cuda_fp16.h>
#include <cstdint>
#include <type_traits>
#include "../ds41_expert_planes.cuh"

namespace vllm::sm70_gguf::transcode {

constexpr int kPack = 32;
constexpr int kThreads = 256;

template <int Type>
struct Format;

// Values of a group (one stats word), 16-bit packet per 8 values.
template <>
struct Format<16> {  // IQ2_XXS
  static constexpr int kGroup = 32;
  using Stat = uint32_t;
};
template <>
struct Format<17> {  // IQ2_XS
  static constexpr int kGroup = 16;
  using Stat = uint32_t;
};
template <>
struct Format<29> {  // IQ1_M
  static constexpr int kGroup = 16;
  using Stat = uint16_t;
};

__device__ __forceinline__ float f16(uint16_t bits) { return __half2float(__ushort_as_half(bits)); }

// Round to FP16 like torch's .half(); flag finite values that overflow.
__device__ __forceinline__ uint16_t to_f16(float value, int* error) {
  const __half h = __float2half_rn(value);
  if (isfinite(value) && !isfinite(__half2float(h))) atomicOr(error, 1);
  return __half_as_ushort(h);
}

__device__ __forceinline__ uint16_t u16(const uint8_t* p) {
  return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
}

__device__ __forceinline__ uint32_t u32(const uint8_t* p) {
  return uint32_t(u16(p)) | (uint32_t(u16(p + 2)) << 16);
}

__device__ __forceinline__ uint16_t iq2_packet(int index, uint32_t signs) {
  signs |= uint32_t(__popc(signs) & 1) << 7;
  return uint16_t((index & 255) | (signs << 8));
}

// TensorFold exact-sub-scale encoding (Transform_HMMA_SM70_Lattice Exact): the stats keep the block's FP16 d
// verbatim (low 16 bits) and the group's 4-bit sub-scale s at bits 24..27 (IQ1_M: the 3-bit sub-scale in bits
// 11..13 of both packets; its stats are d alone). decode() writes the 16-bit packets of a group's octets and returns
// its stats word; IQ2_XS puts its two codes' high index bits at bits 16 and 18. The error flag is
// raised if the group's largest decodable weight (d * (2s+1)/8 * 43, IQ1_M d * (2s+1) * 1.125) overflows FP16.
// The second decode() reads the 32 values `chunk` of a row of a bank in the planes' order (../ds41_expert_planes.cuh), its
// 32 / kGroup groups; in the GGUF row they are number `source`. load<V>(address) reads a field there, which is aligned.
template <int Type>
struct GroupExact;

template <>
struct GroupExact<16> {
  __device__ static uint32_t from_fields(uint32_t indices, uint32_t meta, uint16_t d,
                                        uint16_t* packets, int* error) {
#pragma unroll
    for (int q = 0; q < 4; ++q)
      packets[q] = iq2_packet((indices >> (8 * q)) & 255, (meta >> (7 * q)) & 127);
    const uint32_t s = meta >> 28;
    const float scale = f16(d) * (0.5f + float(s)) * 0.25f;
    to_f16(scale, error);
    to_f16(scale * 43.f, error);
    return uint32_t(d) | (s << 24);
  }

  __device__ static uint32_t decode(const uint8_t* row, int k0,
                                    uint16_t (&packets)[4], int* error) {
    const uint8_t* b = row + (k0 / 256) * 66;
    const uint8_t* codes = b + 2 + ((k0 % 256) / 32) * 8;
    return from_fields(u32(codes), u32(codes + 4), u16(b), packets, error);
  }

  template <class Load, class Planes>
  __device__ static void decode(const Load& load, const Planes& bank, int row, int chunk, int source, uint16_t (&packets)[4],
                                uint32_t (&stats)[1], int* error) {
    const uint2 codes = load.template at<uint2>(bank.code(row, chunk));
    stats[0] = from_fields(codes.x, codes.y, load.template at<uint16_t>(bank.scale(row, source / 8)), packets, error);
  }
};

template <>
struct GroupExact<17> {
  __device__ static uint32_t from_fields(uint32_t codes, uint16_t d, int s, uint16_t* packets, int* error) {
    uint32_t high = 0;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const uint32_t code = (codes >> (16 * q)) & 0xffff;
      packets[q] = iq2_packet(code & 255, code >> 9);
      high |= ((code >> 8) & 1) << (2 * q);
    }
    const float scale = f16(d) * (0.5f + float(s)) * 0.25f;
    to_f16(scale, error);
    to_f16(scale * 43.f, error);
    return uint32_t(d) | (high << 16) | (uint32_t(s) << 24);
  }

  __device__ static uint32_t decode(const uint8_t* row, int k0,
                                    uint16_t (&packets)[2], int* error) {
    const uint8_t* b = row + (k0 / 256) * 74;
    const int sub = (k0 % 256) / 16;
    const int s = (b[66 + sub / 2] >> (4 * (sub % 2))) & 15;
    return from_fields(u32(b + 2 + 4 * sub), u16(b), s, packets, error);
  }

  template <class Load, class Planes>
  __device__ static void decode(const Load& load, const Planes& bank, int row, int chunk, int source, uint16_t (&packets)[4],
                                uint32_t (&stats)[2], int* error) {
    const uint2 codes = load.template at<uint2>(bank.code(row, chunk));
    const uint32_t fine = load.template at<uint8_t>(bank.fine(row, chunk));
    const uint16_t d = load.template at<uint16_t>(bank.scale(row, source / 8));
    stats[0] = from_fields(codes.x, d, int(fine & 15), packets, error);
    stats[1] = from_fields(codes.y, d, int(fine >> 4), packets + 2, error);
  }
};

template <>
struct GroupExact<29> {
  __device__ static uint16_t from_fields(uint32_t low_codes, uint32_t high_codes, uint16_t bits, int local,
                                        uint16_t* packets, int* error) {
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const uint32_t high = (high_codes >> (4 * q)) & 15;
      packets[q] = uint16_t(((low_codes >> (8 * q)) & 255) | ((high & 7) << 8) | (local << 11) | ((high >> 3) << 15));
    }
    const float scale = f16(bits) * float(2 * local + 1);
    to_f16(scale, error);
    to_f16(scale * 1.125f, error);
    return bits;
  }

  __device__ static uint16_t decode(const uint8_t* row, int k0,
                                    uint16_t (&packets)[2], int* error) {
    const uint8_t* b = row + (k0 / 256) * 56;
    const int sub = (k0 % 256) / 16;
    const uint8_t* scales = b + 48;
    const uint16_t bits = (u16(scales) >> 12) | ((u16(scales + 2) >> 8) & 0x00f0) |
                          ((u16(scales + 4) >> 4) & 0x0f00) | (u16(scales + 6) & 0xf000);
    const int local = (u16(scales + 2 * (sub / 4)) >> (3 * (sub % 4))) & 7;
    return from_fields(u16(b + 2 * sub), b[32 + sub], bits, local, packets, error);
  }

  template <class Load, class Planes>
  __device__ static void decode(const Load& load, const Planes& bank, int row, int chunk, int source, uint16_t (&packets)[4],
                                uint16_t (&stats)[2], int* error) {
    const uint32_t low = load.template at<uint32_t>(bank.code(row, chunk)), high = load.template at<uint16_t>(bank.fine(row, chunk));
    const uint2 scales = load.template at<uint2>(bank.scale(row, source / 8));
    const int locals = int(tensorfold::ds41_planes::iq1_fine(scales, source % 8));
    stats[0] = from_fields(low, high, uint16_t(scales.x), locals & 7, packets, error);
    stats[1] = from_fields(low >> 16, high >> 8, uint16_t(scales.x), locals >> 3, packets + 2, error);
  }
};

// TensorFold: where a bank's weights are. rows: whole-block GGUF rows. gate_up, down: the planes' order
// (../ds41_expert_planes.cuh), of gate and up or of an ETP4 rank's down fragments.
enum class Source { rows, gate_up, down };

template <int Type, Source From>
using PlanesOf = std::conditional_t<From == Source::down, tensorfold::ds41_planes::DownPlanes<Type>,
                                    tensorfold::ds41_planes::GateUpPlanes<Type>>;

// Planes in shared memory: byte i of what is staged is at staged(i). In the planes' order the 32 rows of a pack have a group's
// codes in two memory banks; 8 bytes more every 256 put them in all 32, two rows to a bank.
__host__ __device__ __forceinline__ constexpr int staged(int i) { return i + (i >> 8 << 3); }

// Loads of GroupExact::decode: from the bank itself, and from its staged copy.
struct InPlace {
  template <class V>
  __device__ __forceinline__ V at(const uint8_t* p) const { return *reinterpret_cast<const V*>(p); }
};
struct Staged {
  const uint8_t* smem;
  template <class V>
  __device__ __forceinline__ V at(const uint8_t* p) const { return *reinterpret_cast<const V*>(smem + staged(int(p - smem))); }
};

// Persistent: the CTAs walk (expert, pack) items for the first `*count`
// entries of `experts`; the count stays on the device so a launch can cover
// a residency-dependent subset (e.g. only cold experts, with few CTAs that
// stream pinned host memory over PCIe without taking SMs from the GEMM).
// src0/src1: contiguous expert banks with a shared `expert_stride` in
// bytes. Rows have `src_stride` bytes. gate_up interleaves src0 and src1.
// Output columns cover source columns
// [k_offset, k_offset + k). dst_w/dst_s: stacked canonical banks.
template <int Type, Source From>
__global__ void __launch_bounds__(kThreads, From == Source::down ? 6 : 2)
    transcode_kernel(uint8_t* __restrict__ dst_w, uint8_t* __restrict__ dst_s,
                     int64_t w_stride, int64_t s_stride,
                     const uint8_t* __restrict__ src0,
                     const uint8_t* __restrict__ src1, int64_t expert_stride,
                     int experts_n, int slots,
                     const int32_t* __restrict__ experts,
                     const int32_t* __restrict__ count, int packs, int n_out,
                     int k, int k_offset, int src_stride, int* error) {
  using F = Format<Type>;
  extern __shared__ __align__(16) uint8_t smem[];
  constexpr int sources = From == Source::gate_up ? 2 : 1;
  constexpr int rows = kPack / sources;
  const int active = __ldg(count);
  if (active < 0 || active > slots || active > experts_n) {
    asm volatile("trap;");
    return;
  }
  const int items = active * packs;
  for (int work = blockIdx.x; work < items; work += gridDim.x) {
    const int expert = __ldg(experts + work / packs);
    if (expert < 0 || expert >= experts_n) {
      asm volatile("trap;");
      return;
    }
    const int pack = work % packs;
    __syncthreads();  // the previous item is done with the staged rows
    // Stage the pack's source rows with 8-byte loads: contiguous rows, or their part of each plane (whole tiles, staged
    // as a bank of just those; all loads of a source before its stores).
    for (int s = 0; s < sources; ++s) {
      const uint8_t* bank = (s ? src1 : src0) + int64_t(expert) * expert_stride;
      const int stage = s * rows * src_stride;
      if constexpr (From == Source::rows) {
        const uint8_t* from = bank + int64_t(pack) * rows * src_stride;
        for (int i = threadIdx.x * 8; i < rows * src_stride; i += kThreads * 8)
          *reinterpret_cast<uint64_t*>(smem + stage + i) = *reinterpret_cast<const uint64_t*>(from + i);
      } else {
        using Planes = PlanesOf<Type, From>;
        constexpr int tiles = rows / Planes::kTileRows, round = kThreads * 8;
        static_assert(rows % Planes::kTileRows == 0);
        constexpr auto rounds = [](int plane) { return (tiles * Planes::tile_bytes(plane) + round - 1) / round; };
        uint2 v[Planes::kPlanes][rounds(Planes::kCodes)];  // the codes are the largest plane
        const auto each = [&](auto f) {
#pragma unroll
          for (int p = 0; p < Planes::kPlanes; ++p)
#pragma unroll
            for (int q = 0; q < rounds(p); ++q)
              if (const int i = threadIdx.x * 8 + q * round; i < tiles * Planes::tile_bytes(p)) f(p, i, v[p][q]);
        };
        each([&](int p, int i, uint2& w) {
          w = *reinterpret_cast<const uint2*>(bank + Planes::at(p, packs * tiles) + int64_t(pack) * tiles * Planes::tile_bytes(p) + i);
        });
        each([&](int p, int i, uint2& w) { *reinterpret_cast<uint2*>(smem + staged(stage + int(Planes::at(p, tiles)) + i)) = w; });
      }
    }
    __syncthreads();
    auto* weight = reinterpret_cast<uint16_t*>(dst_w + expert * w_stride);
    auto* stats =
        reinterpret_cast<typename F::Stat*>(dst_s + expert * s_stride);
    // A thread: 32 values of one output column at a time.
    constexpr int parts = 32 / F::kGroup;
    const int lane = threadIdx.x % kPack, r = lane / sources, stage = lane % sources * rows * src_stride;
    for (int chunk = threadIdx.x / kPack; chunk < k / 32; chunk += kThreads / kPack) {
      uint16_t packets[4];
      typename F::Stat stat[parts];
      if constexpr (From == Source::rows) {
#pragma unroll
        for (int h = 0; h < parts; ++h) {
          uint16_t part[4 / parts];
          stat[h] = GroupExact<Type>::decode(smem + stage + r * src_stride, k_offset + chunk * 32 + h * F::kGroup, part, error);
#pragma unroll
          for (int q = 0; q < 4 / parts; ++q) packets[h * 4 / parts + q] = part[q];
        }
      } else {
        GroupExact<Type>::decode(Staged{smem}, PlanesOf<Type, From>(smem + stage, rows / PlanesOf<Type, From>::kTileRows), r, chunk,
                                 k_offset / 32 + chunk, packets, stat, error);
      }
#pragma unroll
      for (int q = 0; q < 4; ++q) weight[(int64_t(pack) * (k / 8) + chunk * 4 + q) * kPack + lane] = packets[q];
#pragma unroll
      for (int h = 0; h < parts; ++h) stats[int64_t(chunk * parts + h) * n_out + pack * kPack + lane] = stat[h];
    }
  }
}

}  // namespace vllm::sm70_gguf::transcode
