// sm_90+ split-K inside one thread-block cluster, shared by the 4-bit lane matmuls (kernels/qmm.cu, nvfp4/qmmf.cu).
#pragma once

#include <cooperative_groups.h>

namespace qmm_frag {

#if __CUDA_ARCH__ >= 900
// The SK K slices of a tile form a cluster: slice 0 adds the peers' partials to its acc in slice order, as the
// split-K reduce kernels sum slices. A peer's partial passes through its own shared memory ``buf`` (T::MT * T::NT *
// 4 * T::THREADS floats); every slice returns from here only after slice 0 has read them.
template <class T>
__device__ __forceinline__ void cluster_slice_sum(float (&acc)[T::MT][T::NT][4], unsigned char* buf, int slice,
                                                  int SK, int tid) {
    auto cluster = cooperative_groups::this_cluster();
    float* mine = reinterpret_cast<float*>(buf);
    if (slice != 0) {
#pragma unroll
        for (int i = 0; i < T::MT; ++i)
#pragma unroll
            for (int j = 0; j < T::NT; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) mine[((i * T::NT + j) * 4 + e) * T::THREADS + tid] = acc[i][j][e];
    }
    cluster.sync();
    if (slice == 0) {
        for (int peer = 1; peer < SK; ++peer) {
            const float* theirs = cluster.map_shared_rank(mine, peer);
#pragma unroll
            for (int i = 0; i < T::MT; ++i)
#pragma unroll
                for (int j = 0; j < T::NT; ++j)
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        acc[i][j][e] = acc[i][j][e] + theirs[((i * T::NT + j) * 4 + e) * T::THREADS + tid];
        }
    }
    cluster.sync();                                   // peers keep their memory until slice 0 has read it
}
#endif

} // namespace qmm_frag
