// Torch-free launch API of the DeepSeek-V4.1 dmv13-plane dense projections (ds41_dense.cu); the tensor checks,
// device guard and stream live in ds41_dense.cpp. Launchers return the CUDA launch error state after their launch;
// operands must outlive stream completion.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <cstdint>

namespace ds41_dense {

constexpr int kTypeQ8_0 = 8, kTypeQ5_K = 13;  // GGUF types pack_planes admits
constexpr int kQ5K = 1, kQ8 = 4;              // dmv13 plane formats (onecat_dmv13_core.cuh Fmt)
constexpr int kMaxSegments = 4;               // dmv13 MAXSEG

// One dense_rows segment (dmv13 Seg): its planes, FP16 output rows [M, n] of row stride out_ld, first tile.
struct Segment {
  const void* codes;
  const void* high;  // null without a high plane
  const void* scale;
  __half* out;
  long long out_ld;
  int n;
  int fmt;
  int tile0;
};

// Original GGUF rows (gtype kTypeQ8_0 / kTypeQ5_K) -> planes of column steps [first_step, first_step + S).
cudaError_t launch_pack(const uint8_t* raw, int64_t row_bytes, int64_t rows, int64_t gtype, int64_t first_step,
                        int64_t S, int64_t G, int64_t tiles, void* codes, void* high, void* scale,
                        cudaStream_t stream);

// Plane rows [32 tile0, 32 tile0 + count) -> FP16 out [count, K] (row stride ld); head: Q5_K super-block headers.
cudaError_t launch_restore(const void* codes, const void* high, const void* scale, int64_t n, int64_t fmt,
                           const uint8_t* head, int64_t first_step, int64_t SB, int64_t tile0, int64_t count,
                           int64_t K, int64_t S, int64_t G, __half* out, int64_t ld, cudaStream_t stream);

// launch_rows outcome: kUnsupported (no instance of warps/tp/fa/fb/mt, nothing launched) and kAttribute (the
// instance's shared-memory attribute failed with the returned error, nothing launched) are not launch errors.
enum class Rows { kLaunched, kUnsupported, kAttribute };

cudaError_t launch_rows(const Segment* segments, int nseg, int main_tiles, const __half* x, int ldx, int M, int K,
                        int S, int G, int split, int64_t warps, int64_t tp, int fa, int fb, int64_t mt, float* ws,
                        int* cnt, cudaStream_t stream, Rows& outcome);

// Vocabulary-shard Q5_K lookup: out [T, cols] FP16 of the ids' rows table [rows, row_bytes] owned from `first`.
cudaError_t launch_q5k_rows(const uint8_t* table, int64_t row_bytes, int64_t rows, const int64_t* ids, int64_t first,
                            int T, int cols, __half* out, cudaStream_t stream);

}  // namespace ds41_dense
