// SPDX-License-Identifier: Apache-2.0
// The launch of the grouped expert GEMMs on raw pointers (ds41kern_launch.h; tensors: ds41kern_op.cpp).
#include "ds41kern_tiles.cuh"

namespace ds41kern {

extern template Launch launch_for<16>(Weights);
extern template Launch launch_for<17>(Weights);
extern template Launch launch_for<29>(Weights);

void grouped_gemm(int type, Weights from, int slots, const int* tiles, int n, int k, const void* x, int x_stride, const int* rows,
                  const void* table, const int64_t* second, const float* scales, void* out, cudaStream_t stream)
{
  const Launch launch = type == 16 ? launch_for<16>(from) : type == 17 ? launch_for<17>(from) : launch_for<29>(from);
  const bool gate_up = from == Weights::gate_up;
  // Neighbouring blocks share activations (gate|up: all columns of a tile) or weights (down: eight tiles of a column block).
  const int together = gate_up ? 0 : 3;
  turbomind::gemm::MatrixParam weights{};  // stride 0: the addresses are in `table`
  weights.ptr = const_cast<void*>(table);
  weights.idxs = reinterpret_cast<int*>(const_cast<int64_t*>(second));
  const Operands operands{static_cast<const half*>(x), x_stride, k, rows, weights, scales, static_cast<half*>(out),
                          gate_up ? n / 2 : n, reinterpret_cast<const int2*>(tiles), together};
  launch(dim3(unsigned(n / 128) << together, unsigned(slots + (1 << together) - 1) >> together), operands, stream);
}

}  // namespace ds41kern
