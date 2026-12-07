// Host <-> device interface of the SM70 small-row dense GEMM (dense_small.cu: kernel and accumulation modes;
// dense_small_bindings.cpp: plans, tensor checks and bindings). Torch-free so the kernel translation unit compiles
// without the Torch headers.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace tensorfold::dense_small {

constexpr int MAX_ROWS = 64;
// FP32 floats per (tile, split) partial slab of the split-K workspace: every plan's MT x BN tile fits (MT <= 32
// with BN <= 64, MT 48 / 64 with BN 32), so the workspace bound does not depend on the row count.
constexpr int SLAB = 32 * 64;
// About two CTAs per SM on the 80-SM V100. A fixed target keeps plans (and so
// reduction order) device-independent and bounds the split workspace: a split
// implies tiles < TARGET, hence tiles * splits < 2 * TARGET.
constexpr int TARGET_CTAS = 160;

// The launch plan of one (rows, N, K) shape (plan_for in dense_small_bindings.cpp).
struct Plan {
    int mt, warps, bk, tiles, splits, chunks_per_split;
    int64_t workspace;                  // floats; zero without a K split
    int counters;                       // ints; zero without a K split
};

// Launches small_gemm_kernel for plan `p` on `stream` (no launch when the plan has no instantiation of the mode:
// mt 48 / 64 without k16). out: FP32 when `f32`, otherwise FP16. The caller checks cudaGetLastError().
void launch(const Plan& p, bool f32, bool k16, const __half* x, int64_t ldx, const __half* w, void* out, int64_t ldo,
            float* workspace, unsigned* counters, int rows, int n_total, int k_total, cudaStream_t stream);

}  // namespace tensorfold::dense_small
