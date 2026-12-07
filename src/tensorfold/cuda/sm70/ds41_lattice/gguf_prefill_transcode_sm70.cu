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
  return format.group == F::kGroup && format.packet_bytes == sizeof(PacketOf<Type>) &&
         format.packet_bytes == alignof(PacketOf<Type>) && format.stat_bytes == sizeof(typename F::Stat) &&
         format.stat_bytes == alignof(typename F::Stat);
}
static_assert(same_format<16>() && same_format<17>() && same_format<29>());

template <int Type, bool Fragment>
cudaError_t transcode_type(int grid, size_t smem, cudaStream_t stream, uint8_t* dst_w, uint8_t* dst_s,
                           int64_t w_stride, int64_t s_stride, const uint8_t* src0, const uint8_t* src1,
                           int64_t expert_stride, int experts_n, int slots, const int32_t* experts,
                           const int32_t* count, int packs, int n_out, int k, int k_offset, int src_stride,
                           int32_t* error) {
  auto kernel = transcode_kernel<Type, true, Fragment>;
  if (smem > 48 * 1024) {
    const cudaError_t status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem));
    if (status != cudaSuccess) return status;
  }
  kernel<<<grid, kThreads, smem, stream>>>(dst_w, dst_s, w_stride, s_stride, src0, src1, expert_stride, experts_n,
                                           slots, experts, count, packs, n_out, k, k_offset, src_stride, error);
  return cudaGetLastError();
}

// TensorFold: the exact transcode's FP16 overflow check (GroupExact's error flag) over the groups of columns
// [left, left + columns) of whole-block GGUF expert rows [E, rows, row bytes], without writing banks: the GGUF-row
// GEMMs (gguf_rows.cuh) decode the same fields in their main loop, so their weights are validated once (at load)
// instead of per call.
template <int Type>
__global__ void __launch_bounds__(kThreads)
    check_rows_kernel(const uint8_t* __restrict__ src, int64_t rows, int64_t row_bytes, int left, int groups,
                      int* error) {
  using F = Format<Type>;
  const int64_t items = rows * groups;
  for (int64_t item = int64_t(blockIdx.x) * kThreads + threadIdx.x; item < items;
       item += int64_t(gridDim.x) * kThreads) {
    const int64_t row = item / groups;
    const int g = int(item % groups);
    PacketOf<Type> packets[F::kGroup / 8];
    GroupExact<Type>::decode(src + row * row_bytes, left + g * F::kGroup, packets, error);
  }
}

// The same over compact ETP4 down fragments [E, 5120, row bytes] of a `left` input cut (GroupExact decode_fragment).
template <int Type>
__global__ void __launch_bounds__(kThreads)
    check_fragments_kernel(const uint8_t* __restrict__ src, int64_t rows, int64_t row_bytes, int left, int* error) {
  using F = Format<Type>;
  constexpr int groups = 576 / F::kGroup;
  const int64_t items = rows * groups;
  for (int64_t item = int64_t(blockIdx.x) * kThreads + threadIdx.x; item < items;
       item += int64_t(gridDim.x) * kThreads) {
    const int64_t row = item / groups;
    const int g = int(item % groups);
    PacketOf<Type> packets[F::kGroup / 8];
    GroupExact<Type>::decode_fragment(src + row * row_bytes, g * F::kGroup, left, packets, error);
  }
}
}  // namespace

namespace tensorfold::ds41_lattice {

cudaError_t transcode(int type, bool fragment, int grid, size_t smem, cudaStream_t stream, uint8_t* dst_w,
                      uint8_t* dst_s, int64_t w_stride, int64_t s_stride, const uint8_t* src0, const uint8_t* src1,
                      int64_t expert_stride, int experts_n, int slots, const int32_t* experts, const int32_t* count,
                      int packs, int n_out, int k, int k_offset, int src_stride, int32_t* error) {
#define TRANSCODE(TYPE, FRAGMENT)                                                                                   \
  transcode_type<TYPE, FRAGMENT>(grid, smem, stream, dst_w, dst_s, w_stride, s_stride, src0, src1, expert_stride, \
                                 experts_n, slots, experts, count, packs, n_out, k, k_offset, src_stride, error)
  switch (type) {
    case 16: return fragment ? TRANSCODE(16, true) : TRANSCODE(16, false);
    case 17: return fragment ? TRANSCODE(17, true) : TRANSCODE(17, false);
    default: return fragment ? TRANSCODE(29, true) : TRANSCODE(29, false);
  }
#undef TRANSCODE
}

cudaError_t check_rows(int type, int grid, cudaStream_t stream, const uint8_t* src, int64_t rows, int64_t row_bytes,
                       int left, int groups, int32_t* error) {
  auto kernel = type == 16 ? check_rows_kernel<16> : type == 17 ? check_rows_kernel<17> : check_rows_kernel<29>;
  kernel<<<grid, kThreads, 0, stream>>>(src, rows, row_bytes, left, groups, error);
  return cudaGetLastError();
}

cudaError_t check_fragments(int type, int grid, cudaStream_t stream, const uint8_t* src, int64_t rows,
                            int64_t row_bytes, int left, int32_t* error) {
  auto kernel =
      type == 16 ? check_fragments_kernel<16> : type == 17 ? check_fragments_kernel<17> : check_fragments_kernel<29>;
  kernel<<<grid, kThreads, 0, stream>>>(src, rows, row_bytes, left, error);
  return cudaGetLastError();
}

}  // namespace tensorfold::ds41_lattice
