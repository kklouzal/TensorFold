// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// TensorFold: the torch-free launch interface of the prefill transcode and bank checks
// (gguf_prefill_transcode_sm70.cu). Tensor checks, device guard and stream are in gguf_prefill_transcode_sm70.cpp;
// the constants below are the device header's (gguf_prefill_transcode.cuh, static_asserted in the .cu).
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace tensorfold::ds41_lattice {

constexpr int kTranscodePack = 32;      // output columns per CTA work item (kPack)
constexpr int kTranscodeThreads = 256;  // CTA threads (kThreads)

// The exact encodings' canonical group values, weight packet bytes and stats bytes (each also its alignment).
struct TranscodeFormat {
  int group, packet_bytes, stat_bytes;
};
constexpr TranscodeFormat transcode_format(int type) {
  return type == 16 ? TranscodeFormat{32, 2, 4} : type == 17 ? TranscodeFormat{16, 2, 4} : TranscodeFormat{16, 2, 2};
}

// transcode_kernel<type, Exact, fragment> for type 16, 17 or 29 (validated by the caller), raising the dynamic
// shared memory limit first when smem > 48 KiB.
cudaError_t transcode(int type, bool fragment, int grid, size_t smem, cudaStream_t stream, uint8_t* dst_w,
                      uint8_t* dst_s, int64_t w_stride, int64_t s_stride, const uint8_t* src0, const uint8_t* src1,
                      int64_t expert_stride, int experts_n, int slots, const int32_t* experts, const int32_t* count,
                      int packs, int n_out, int k, int k_offset, int src_stride, int32_t* error);

// The FP16 overflow checks over whole-block GGUF rows / compact ETP4 fragments (type 16, 17 or 29).
cudaError_t check_rows(int type, int grid, cudaStream_t stream, const uint8_t* src, int64_t rows, int64_t row_bytes,
                       int left, int groups, int32_t* error);
cudaError_t check_fragments(int type, int grid, cudaStream_t stream, const uint8_t* src, int64_t rows,
                            int64_t row_bytes, int left, int32_t* error);

}  // namespace tensorfold::ds41_lattice
