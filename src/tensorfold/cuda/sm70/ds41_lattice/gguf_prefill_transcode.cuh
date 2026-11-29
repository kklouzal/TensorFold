// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Original GGUF expert rows -> TurboMind canonical grouped-GEMM storage, in
// one pass and without temporaries, for prefill of experts kept in their
// original encoding (decode keeps using the original bytes).
//
// Produces exactly what gguf_device_transcode.py's codecs followed by the
// gguf_{lattice,lut4,affine}_sm70_prepare operators produce:
//   weight packet (n, k8) at ((n / 32) * (K / 8) + k8) * 32 + n % 32
//   stats (g, n) at g * N + n
// Lattice packets are the codec's 16-bit packet verbatim; LUT4 packets hold
// nibbles c0,c2,c4,c6,c1,c3,c5,c7; U2 packets hold code j at bit 2 * p(j),
// p(j) = j / 2 + (j % 2) * 4.
//
// One CTA converts one pack of 32 output columns of one expert. Its source
// rows are contiguous, so the CTA first copies them into shared memory with
// 8-byte loads (coalesced, also for zero-copy reads of pinned host memory),
// then decodes from shared memory. With `interleave`, output column 2r is
// row r of the first source and 2r + 1 row r of the second (gate, up), the
// order TurboMind's gated-SiLU epilogue expects.
#pragma once
#include <cuda_fp16.h>
#include <cstdint>
#include <type_traits>
#include "../ds41_down_fragments.cuh"

namespace vllm::sm70_gguf::transcode {

constexpr int kPack = 32;
constexpr int kThreads = 256;

template <int Type>
struct Format;

// Lattice formats: 256-value blocks; U2 carrier, 16-bit packet per 8 values.
template <>
struct Format<16> {  // IQ2_XXS
  static constexpr int kBlock = 256, kBlockBytes = 66, kGroup = 32;
  using Stat = uint32_t;
};
template <>
struct Format<17> {  // IQ2_XS
  static constexpr int kBlock = 256, kBlockBytes = 74, kGroup = 16;
  using Stat = uint32_t;
};
template <>
struct Format<29> {  // IQ1_M
  static constexpr int kBlock = 256, kBlockBytes = 56, kGroup = 16;
  using Stat = uint16_t;
};
template <>
struct Format<21> {  // IQ3_S
  static constexpr int kBlock = 256, kBlockBytes = 110, kGroup = 32;
  using Stat = uint64_t;
};
template <>
struct Format<18> {  // IQ3_XXS
  static constexpr int kBlock = 256, kBlockBytes = 98, kGroup = 32;
  using Stat = uint64_t;
};
template <>
struct Format<22> {  // IQ2_S
  static constexpr int kBlock = 256, kBlockBytes = 82, kGroup = 16;
  using Stat = uint32_t;
};
// LUT4: U4 carrier, 32-bit packet per 8 values, FP16 scale per 32 values.
template <>
struct Format<20> {  // IQ4_NL
  static constexpr int kBlock = 32, kBlockBytes = 18, kGroup = 32;
  using Stat = uint16_t;
};
template <>
struct Format<23> {  // IQ4_XS
  static constexpr int kBlock = 256, kBlockBytes = 136, kGroup = 32;
  using Stat = uint16_t;
};
// Q2_0: U2 carrier; stats are FP16 (scale, min = -scale) pairs.
template <>
struct Format<42> {
  static constexpr int kBlock = 64, kBlockBytes = 18, kGroup = 32;
  using Stat = uint32_t;
};

__device__ __forceinline__ float f16(const uint8_t* p) {
  return __half2float(__ushort_as_half(uint16_t(p[0]) | (uint16_t(p[1]) << 8)));
}

// Round to FP16 like torch's .half(); flag finite values that overflow.
__device__ __forceinline__ uint16_t to_f16(float value, int* error) {
  const __half h = __float2half_rn(value);
  if (isfinite(value) && !isfinite(__half2float(h))) atomicOr(error, 1);
  return __half_as_ushort(h);
}

// Decodes one group (kGroup values) of one row: writes the packets of the
// group's octets to `packets` and returns the stats word. `row` is the
// row's source bytes, `k0` the group's first logical column within the
// source row.
template <int Type>
struct Group;

// Packets of one group: uint16 per octet for U2 carriers (lattice, Q2_0),
// uint32 for U4 (LUT4).
template <int Type>
using PacketOf =
    std::conditional_t<Type == 20 || Type == 23, uint32_t, uint16_t>;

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

template <>
struct Group<16> {
  __device__ static uint32_t decode(const uint8_t* row, int k0,
                                    uint16_t (&packets)[4], int* error) {
    const uint8_t* b = row + (k0 / 256) * 66;
    const int sub = (k0 % 256) / 32;
    const uint32_t indices = u32(b + 2 + sub * 8);
    const uint32_t meta = u32(b + 6 + sub * 8);
#pragma unroll
    for (int q = 0; q < 4; ++q)
      packets[q] =
          iq2_packet((indices >> (8 * q)) & 255, (meta >> (7 * q)) & 127);
    const float scale = f16(b) * (0.5f + float(meta >> 28)) * 0.25f;
    return to_f16(scale, error);
  }
};

template <>
struct Group<17> {
  __device__ static uint32_t decode(const uint8_t* row, int k0,
                                    uint16_t (&packets)[2], int* error) {
    const uint8_t* b = row + (k0 / 256) * 74;
    const int sub = (k0 % 256) / 16;
    uint32_t high = 0;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const uint16_t code = u16(b + 2 + (2 * sub + q) * 2);
      packets[q] = iq2_packet(code & 255, code >> 9);
      high |= uint32_t((code >> 8) & 1) << (2 * q);
    }
    const int nib = (b[66 + sub / 2] >> (4 * (sub % 2))) & 15;
    const float scale = f16(b) * (0.5f + float(nib)) * 0.25f;
    return uint32_t(to_f16(scale, error)) | (high << 16);
  }
};

template <>
struct Group<29> {
  __device__ static uint16_t decode(const uint8_t* row, int k0,
                                    uint16_t (&packets)[2], int* error) {
    const uint8_t* b = row + (k0 / 256) * 56;
    const int sub = (k0 % 256) / 16;
    const uint16_t bits = (u16(b + 48) >> 12) | ((u16(b + 50) >> 8) & 0x00f0) |
                          ((u16(b + 52) >> 4) & 0x0f00) |
                          (u16(b + 54) & 0xf000);
    const int local = (u16(b + 48 + 2 * (sub / 4)) >> (3 * (sub % 4))) & 7;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int t = sub * 2 + q;
      const int high = (b[32 + t / 2] >> (4 * (t % 2))) & 15;
      packets[q] = uint16_t(b[t] | ((high & 7) << 8) | ((high >> 3) << 15));
    }
    const float scale =
        __half2float(__ushort_as_half(bits)) * float(2 * local + 1);
    return to_f16(scale, error);
  }
};

template <>
struct Group<21> {
  __device__ static uint64_t decode(const uint8_t* row, int k0,
                                    uint16_t (&packets)[4], int* error) {
    const uint8_t* b = row + (k0 / 256) * 110;
    const int sub = (k0 % 256) / 32;
    const int qh = b[66 + sub];
#pragma unroll
    for (int q = 0; q < 4; ++q)
      packets[q] =
          uint16_t(b[2 + sub * 8 + 2 * q] | (b[2 + sub * 8 + 2 * q + 1] << 8));
    const int nib = (b[106 + sub / 2] >> (4 * (sub % 2))) & 15;
    const uint16_t scale = to_f16(f16(b) * float(1 + 2 * nib), error);
    uint64_t signs = 0;
#pragma unroll
    for (int s = 0; s < 4; ++s)
      signs |= uint64_t(b[74 + sub * 4 + s]) << (8 * s);
    return uint64_t(scale) | (signs << 16) | (uint64_t(qh & 255) << 48);
  }
};

template <>
struct Group<18> {
  __device__ static uint64_t decode(const uint8_t* row, int k0,
                                    uint16_t (&packets)[4], int* error) {
    const uint8_t* b = row + (k0 / 256) * 98;
    const int sub = (k0 % 256) / 32;
#pragma unroll
    for (int q = 0; q < 4; ++q)
      packets[q] =
          uint16_t(b[2 + sub * 8 + 2 * q] | (b[2 + sub * 8 + 2 * q + 1] << 8));
    const uint8_t* m = b + 66 + sub * 4;
    const uint32_t meta = uint32_t(m[0]) | (uint32_t(m[1]) << 8) |
                          (uint32_t(m[2]) << 16) | (uint32_t(m[3]) << 24);
    // Same FP32 operation order as the codec: d * (0.5 + s) * 0.5.
    const float scale_f = f16(b) * (0.5f + float(meta >> 28)) * 0.5f;
    const uint16_t scale = to_f16(scale_f, error);
    uint64_t signs = 0;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      uint32_t index = (meta >> (7 * s)) & 127;
      index |= uint32_t(__popc(index) & 1) << 7;  // ksigns_iq2xs
      signs |= uint64_t(index) << (8 * s);
    }
    return uint64_t(scale) | (signs << 16);
  }
};

template <>
struct Group<22> {
  // Group of 16 values: two octets, each one grid index and one sign byte.
  __device__ static uint32_t decode(const uint8_t* row, int k0,
                                    uint16_t (&packets)[2], int* error) {
    const uint8_t* b = row + (k0 / 256) * 82;
    const int sub = (k0 % 256) / 16;  // 0..15
    uint32_t high = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int t = sub * 2 + i;  // octet within the block, 0..31
      packets[i] = uint16_t(b[2 + t] | (b[34 + t] << 8));
      high |= uint32_t((b[66 + t / 4] >> (2 * (t % 4))) & 3) << (2 * i);
    }
    const int nib = (b[74 + sub / 2] >> (4 * (sub % 2))) & 15;
    const float scale_f = f16(b) * (0.5f + float(nib)) * 0.25f;
    return uint32_t(to_f16(scale_f, error)) | (high << 16);
  }
};

// TensorFold exact-sub-scale encoding (Transform_HMMA_SM70_Lattice Exact): the stats keep the block's FP16 d
// verbatim (low 16 bits) and the group's 4-bit sub-scale s at bits 24..27 (IQ1_M: the 3-bit sub-scale in bits
// 11..13 of both packets; its stats are d alone). Packets and index bits are Group<Type>'s. The error flag is
// raised if the group's largest decodable weight (d * (2s+1)/8 * 43, IQ1_M d * (2s+1) * 1.125) overflows FP16.
template <int Type>
struct GroupExact;

template <>
struct GroupExact<16> {
  __device__ static uint32_t from_fields(const uint8_t* codes, const uint8_t* scale_bits,
                                        uint16_t (&packets)[4], int* error) {
    const uint32_t indices = u32(codes);
    const uint32_t meta = u32(codes + 4);
#pragma unroll
    for (int q = 0; q < 4; ++q)
      packets[q] = iq2_packet((indices >> (8 * q)) & 255, (meta >> (7 * q)) & 127);
    const uint32_t s = meta >> 28;
    const float scale = f16(scale_bits) * (0.5f + float(s)) * 0.25f;
    to_f16(scale, error);
    to_f16(scale * 43.f, error);
    return uint32_t(u16(scale_bits)) | (s << 24);
  }

  __device__ static uint32_t decode(const uint8_t* row, int k0,
                                    uint16_t (&packets)[4], int* error) {
    const uint8_t* b = row + (k0 / 256) * 66;
    return from_fields(b + 2 + ((k0 % 256) / 32) * 8, b, packets, error);
  }

  template <int FragmentGroups>
  __device__ static uint32_t decode_fragment(const uint8_t* row, int column, int left,
                                             uint16_t (&packets)[4], int* error) {
    const auto source = tensorfold::ds41_down_fragments::Layout<16, FragmentGroups>::group(row, column / 32, left / 32);
    return from_fields(source.codes, source.block_scale, packets, error);
  }
};

template <>
struct GroupExact<17> {
  __device__ static uint32_t from_fields(const uint8_t* codes, const uint8_t* scale_bits,
                                        int s, uint16_t (&packets)[2], int* error) {
    uint32_t high = 0;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const uint16_t code = u16(codes + 2 * q);
      packets[q] = iq2_packet(code & 255, code >> 9);
      high |= uint32_t((code >> 8) & 1) << (2 * q);
    }
    const float scale = f16(scale_bits) * (0.5f + float(s)) * 0.25f;
    to_f16(scale, error);
    to_f16(scale * 43.f, error);
    return uint32_t(u16(scale_bits)) | (high << 16) | (uint32_t(s) << 24);
  }

  __device__ static uint32_t decode(const uint8_t* row, int k0,
                                    uint16_t (&packets)[2], int* error) {
    const uint8_t* b = row + (k0 / 256) * 74;
    const int sub = (k0 % 256) / 16;
    const int s = (b[66 + sub / 2] >> (4 * (sub % 2))) & 15;
    return from_fields(b + 2 + 4 * sub, b, s, packets, error);
  }

  template <int FragmentGroups>
  __device__ static uint32_t decode_fragment(const uint8_t* row, int column, int left,
                                             uint16_t (&packets)[2], int* error) {
    const auto source = tensorfold::ds41_down_fragments::Layout<17, FragmentGroups>::group(row, column / 32, left / 32);
    const int half = column / 16 % 2;
    const int s = (*source.local_scale >> (4 * half)) & 15;
    return from_fields(source.codes + 4 * half, source.block_scale, s, packets, error);
  }
};

template <>
struct GroupExact<29> {
  __device__ static uint16_t from_fields(const uint8_t* low_codes, int high_codes,
                                        const uint8_t* scales, int sub, uint16_t (&packets)[2], int* error) {
    const uint16_t bits = (u16(scales) >> 12) | ((u16(scales + 2) >> 8) & 0x00f0) |
                          ((u16(scales + 4) >> 4) & 0x0f00) | (u16(scales + 6) & 0xf000);
    const int local = (u16(scales + 2 * (sub / 4)) >> (3 * (sub % 4))) & 7;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int high = (high_codes >> (4 * q)) & 15;
      packets[q] = uint16_t(low_codes[q] | ((high & 7) << 8) | (local << 11) | ((high >> 3) << 15));
    }
    const float scale = __half2float(__ushort_as_half(bits)) * float(2 * local + 1);
    to_f16(scale, error);
    to_f16(scale * 1.125f, error);
    return bits;
  }

  __device__ static uint16_t decode(const uint8_t* row, int k0,
                                    uint16_t (&packets)[2], int* error) {
    const uint8_t* b = row + (k0 / 256) * 56;
    const int sub = (k0 % 256) / 16;
    return from_fields(b + 2 * sub, b[32 + sub], b + 48, sub, packets, error);
  }

  template <int FragmentGroups>
  __device__ static uint16_t decode_fragment(const uint8_t* row, int column, int left,
                                             uint16_t (&packets)[2], int* error) {
    const auto source = tensorfold::ds41_down_fragments::Layout<29, FragmentGroups>::group(row, column / 32, left / 32);
    const int half = column / 16 % 2;
    return from_fields(source.low_codes + 2 * half, source.high_codes[half], source.scale_block,
                       2 * source.source_subgroup + half, packets, error);
  }
};

// LUT4: 32 codes of one group, low nibbles of bytes 0..15 then high nibbles.
__device__ __forceinline__ void lut4_packets(const uint8_t* q,
                                             uint32_t (&packets)[4]) {
#pragma unroll
  for (int o = 0; o < 4; ++o) {
    uint32_t packet = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int v = o * 8 + j;
      const uint32_t code = v < 16 ? q[v] & 15 : q[v - 16] >> 4;
      packet |= code << (4 * (j / 2 + (j % 2) * 4));
    }
    packets[o] = packet;
  }
}

// FP16 LUT4 scale with the codec's checks: non-finite, overflow, underflow.
__device__ __forceinline__ uint16_t lut4_scale(float value, int* error) {
  const __half h = __float2half_rn(value);
  if (!isfinite(value) || !isfinite(__half2float(h)) ||
      (value != 0.f && __half2float(h) == 0.f))
    atomicOr(error, 1);
  return __half_as_ushort(h);
}

template <>
struct Group<20> {  // IQ4_NL
  __device__ static uint16_t decode(const uint8_t* row, int k0,
                                    uint32_t (&packets)[4], int* error) {
    const uint8_t* b = row + (k0 / 32) * 18;
    lut4_packets(b + 2, packets);
    return lut4_scale(f16(b), error);
  }
};

template <>
struct Group<23> {  // IQ4_XS
  __device__ static uint16_t decode(const uint8_t* row, int k0,
                                    uint32_t (&packets)[4], int* error) {
    const uint8_t* b = row + (k0 / 256) * 136;
    const int sub = (k0 % 256) / 32;
    lut4_packets(b + 8 + sub * 16, packets);
    const int high = (int(b[2]) | (int(b[3]) << 8)) >> (2 * sub) & 3;
    const int low = (b[4 + sub / 2] >> (4 * (sub % 2))) & 15;
    return lut4_scale(f16(b) * float((low | (high << 4)) - 32), error);
  }
};

template <>
struct Group<42> {  // Q2_0: 64-value blocks, value = code * d - d
  __device__ static uint32_t decode(const uint8_t* row, int k0,
                                    uint16_t (&packets)[4], int* error) {
    const uint8_t* b = row + (k0 / 64) * 18;
    const int v0 = k0 % 64;
#pragma unroll
    for (int o = 0; o < 4; ++o) {
      uint32_t packet = 0;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int v = v0 + o * 8 + j;
        const uint32_t code = (b[2 + v / 4] >> (2 * (v % 4))) & 3;
        packet |= code << (2 * (j / 2 + (j % 2) * 4));
      }
      packets[o] = uint16_t(packet);
    }
    const uint16_t scale = uint16_t(b[0]) | (uint16_t(b[1]) << 8);
    (void)error;
    return uint32_t(scale) | (uint32_t(scale ^ 0x8000u) << 16);
  }
};

// Wide compact IQ1_M rows advance by 256 bytes in global memory. Add one
// aligned word in shared memory to spread same-field row reads across banks.
template <int Type, bool Fragment, int FragmentGroups>
struct StagedSourceRows {
  static constexpr int kWideGroups = tensorfold::ds41_down_fragments::wide_groups_per_fragment;
  static constexpr bool kPad = Type == 29 && Fragment && FragmentGroups == kWideGroups;
  static constexpr int kCompactBytes = tensorfold::ds41_down_fragments::Layout<29, kWideGroups>::compact_row_bytes;
  static constexpr int kWordBytes = sizeof(uint64_t);
  static_assert(kCompactBytes % kWordBytes == 0);

  __host__ __device__ static constexpr int row_bytes(int src_stride) {
    if constexpr (kPad)
      return kCompactBytes + kWordBytes;
    return src_stride;
  }

  __device__ static constexpr int word_index(int index) {
    if constexpr (kPad)
      return index + index / (kCompactBytes / kWordBytes);
    return index;
  }
};

// Persistent: the CTAs walk (expert, pack) items for the first `*count`
// entries of `experts`; the count stays on the device so a launch can cover
// a residency-dependent subset (e.g. only cold experts, with few CTAs that
// stream pinned host memory over PCIe without taking SMs from the GEMM).
// src0/src1: contiguous expert banks with a shared `expert_stride` in
// bytes. Rows have `src_stride` bytes. src1 selects gate/up interleaving.
// Output columns cover source columns
// [k_offset, k_offset + k). dst_w/dst_s: stacked canonical banks.
template <int Type, bool Exact = false, bool Fragment = false,
          int FragmentGroups = tensorfold::ds41_down_fragments::groups_per_fragment>
__global__ void __launch_bounds__(kThreads)
    transcode_kernel(uint8_t* __restrict__ dst_w, uint8_t* __restrict__ dst_s,
                     int64_t w_stride, int64_t s_stride,
                     const uint8_t* __restrict__ src0,
                     const uint8_t* __restrict__ src1, int64_t expert_stride,
                     int experts_n, int slots,
                     const int32_t* __restrict__ experts,
                     const int32_t* __restrict__ count, int packs, int n_out,
                     int k, int k_offset, int src_stride, int* error) {
  using F = Format<Type>;
  static_assert(!Fragment || Exact, "down fragments require exact lattice packets");
  using Packet = PacketOf<Type>;
  constexpr int octets = F::kGroup / 8;
  extern __shared__ __align__(16) uint8_t smem[];
  const bool interleave = !Fragment && src1 != nullptr;
  const int sources = interleave ? 2 : 1;
  const int rows = kPack / sources;
  using Stage = StagedSourceRows<Type, Fragment, FragmentGroups>;
  const int stage_stride = Stage::row_bytes(src_stride);
  const int groups = k / F::kGroup;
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
    // Stage the pack's source rows (contiguous) with 8-byte loads.
    for (int s = 0; s < sources; ++s) {
      const auto* base = reinterpret_cast<const uint64_t*>(
          (s ? src1 : src0) + int64_t(expert) * expert_stride +
          int64_t(pack) * rows * src_stride);
      auto* stage = reinterpret_cast<uint64_t*>(smem + s * rows * stage_stride);
      const int words = rows * src_stride / 8;
      for (int i = threadIdx.x; i < words; i += kThreads) stage[Stage::word_index(i)] = base[i];
    }
    __syncthreads();
    auto* weight = reinterpret_cast<Packet*>(dst_w + expert * w_stride);
    auto* stats =
        reinterpret_cast<typename F::Stat*>(dst_s + expert * s_stride);
    for (int item = threadIdx.x; item < groups * kPack; item += kThreads) {
      const int lane = item % kPack, g = item / kPack;
      const int source = interleave ? lane % 2 : 0;
      const int r = interleave ? lane / 2 : lane;
      const uint8_t* row = smem + (source * rows + r) * stage_stride;
      Packet packets[octets];
      typename F::Stat stat;
      if constexpr (Fragment)
        stat = GroupExact<Type>::template decode_fragment<FragmentGroups>(
            row, g * F::kGroup, k_offset, packets, error);
      else if constexpr (Exact)
        stat = GroupExact<Type>::decode(row, k_offset + g * F::kGroup, packets, error);
      else
        stat = Group<Type>::decode(row, k_offset + g * F::kGroup, packets, error);
#pragma unroll
      for (int q = 0; q < octets; ++q)
        weight[(int64_t(pack) * (k / 8) + g * octets + q) * kPack + lane] =
            packets[q];
      stats[int64_t(g) * n_out + pack * kPack + lane] = stat;
    }
  }
}

}  // namespace vllm::sm70_gguf::transcode
