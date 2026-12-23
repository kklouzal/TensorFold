// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// TensorFold: the kernel launches of the prefill transcode and bank checks on raw pointers
// (gguf_prefill_transcode_launch.h); their tensor checks, device guard and stream are in
// gguf_prefill_transcode_sm70.cpp.
#include <cuda_runtime.h>
#include "gguf_prefill_transcode.cuh"
#include "gguf_prefill_transcode_launch.h"

namespace {
using namespace vllm::sm70_gguf::transcode;
namespace launch = tensorfold::ds41_lattice;

static_assert(launch::kTranscodePack == kPack && launch::kTranscodeThreads == kThreads);
template <int Type>
constexpr bool same_format() {
  using F = Format<Type>;
  constexpr launch::TranscodeFormat format = launch::transcode_format(Type);
  return format.group == F::kGroup && format.packet_bytes == sizeof(uint16_t) && format.stat_bytes == sizeof(typename F::Stat) &&
         format.stat_bytes == alignof(typename F::Stat);
}
static_assert(same_format<16>() && same_format<17>() && same_format<29>());

static_assert(int(launch::Source::rows) == int(Source::rows) && int(launch::Source::gate_up) == int(Source::gate_up) &&
              int(launch::Source::down) == int(Source::down));

template <int Type, Source From>
cudaError_t transcode_type(int grid, size_t smem, cudaStream_t stream, uint8_t* dst_w, uint8_t* dst_s,
                           int64_t w_stride, int64_t s_stride, const uint8_t* src0, const uint8_t* src1,
                           int64_t expert_stride, int experts_n, int slots, const int32_t* experts,
                           const int32_t* count, int packs, int n_out, int k, int k_offset, int src_stride,
                           int32_t* error) {
  auto kernel = transcode_kernel<Type, From>;
  if (From != Source::rows) smem = staged(int(smem));
  if (smem > 48 * 1024) {
    const cudaError_t status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem));
    if (status != cudaSuccess) return status;
  }
  kernel<<<grid, kThreads, smem, stream>>>(dst_w, dst_s, w_stride, s_stride, src0, src1, expert_stride, experts_n,
                                           slots, experts, count, packs, n_out, k, k_offset, src_stride, error);
  return cudaGetLastError();
}

// TensorFold: the exact transcode's FP16 overflow check (GroupExact's error flag) over the groups of source columns
// [left, left + groups * kGroup) of expert banks [E, rows, row bytes], without writing canonical banks: the GEMMs of
// gguf_rows.cuh decode the same fields in their main loop, so their weights are validated once (at load) instead of per
// call.
template <int Type, Source From>
__global__ void __launch_bounds__(kThreads)
    check_kernel(const uint8_t* __restrict__ src, int64_t experts, int rows, int row_bytes, int left, int groups,
                 int* error) {
  using F = Format<Type>;
  constexpr int parts = From == Source::rows ? 1 : 32 / F::kGroup;  // groups an item
  const int each = groups / parts;
  const int64_t items = experts * rows * each;
  for (int64_t item = int64_t(blockIdx.x) * kThreads + threadIdx.x; item < items;
       item += int64_t(gridDim.x) * kThreads) {
    const int64_t at = item / each;
    const int g = int(item % each), row = int(at % rows);
    const uint8_t* const bank = src + at / rows * rows * row_bytes;
    uint16_t packets[parts * F::kGroup / 8];
    if constexpr (From == Source::rows) {
      GroupExact<Type>::decode(bank + int64_t(row) * row_bytes, left + g * F::kGroup, packets, error);
    } else {
      typename F::Stat stats[parts];
      GroupExact<Type>::decode(InPlace{}, PlanesOf<Type, From>(bank, rows / PlanesOf<Type, From>::kTileRows), row, g,
                               left / 32 + g, packets, stats, error);
    }
  }
}

template <class Run>
cudaError_t of_type(int type, launch::Source from, Run run) {
  const auto with = [&]<int Type>() {
    switch (from) {
      case launch::Source::rows: return run.template operator()<Type, Source::rows>();
      case launch::Source::gate_up: return run.template operator()<Type, Source::gate_up>();
      default: return run.template operator()<Type, Source::down>();
    }
  };
  return type == 16 ? with.template operator()<16>() : type == 17 ? with.template operator()<17>() : with.template operator()<29>();
}
}  // namespace

namespace tensorfold::ds41_lattice {

cudaError_t transcode(int type, Source from, int grid, size_t smem, cudaStream_t stream, uint8_t* dst_w,
                      uint8_t* dst_s, int64_t w_stride, int64_t s_stride, const uint8_t* src0, const uint8_t* src1,
                      int64_t expert_stride, int experts_n, int slots, const int32_t* experts, const int32_t* count,
                      int packs, int n_out, int k, int k_offset, int src_stride, int32_t* error) {
  return of_type(type, from, [&]<int Type, ::Source From>() {
    return transcode_type<Type, From>(grid, smem, stream, dst_w, dst_s, w_stride, s_stride, src0, src1, expert_stride,
                                      experts_n, slots, experts, count, packs, n_out, k, k_offset, src_stride, error);
  });
}

cudaError_t check(int type, Source from, int grid, cudaStream_t stream, const uint8_t* src, int64_t experts, int rows,
                  int row_bytes, int left, int groups, int32_t* error) {
  return of_type(type, from, [&]<int Type, ::Source From>() {
    check_kernel<Type, From><<<grid, kThreads, 0, stream>>>(src, experts, rows, row_bytes, left, groups, error);
    return cudaGetLastError();
  });
}

}  // namespace tensorfold::ds41_lattice
