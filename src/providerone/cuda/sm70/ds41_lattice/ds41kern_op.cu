// SPDX-License-Identifier: Apache-2.0
// ds41kern (agent G, patch 340): the launch of the TurboMind grouped GEMMs, one fixed kernel (ds41kern_variants.cuh)
// instead of TurboMind's dispatcher, never split along K.
//
// ProviderOne: the friend's torch ops are split; their tensor checks, device guard and stream are in ds41kern_op.cpp, which
// calls this launch on raw pointers (ds41kern_launch.h). The weights are the experts' GGUF fields.
#include <algorithm>
#include <array>
#include <memory>
#include <mutex>

#include "ds41kern_launch.h"
#include "turbomind/kernels/gemm/kernel.h"
#include "turbomind/kernels/gemm/types.h"

namespace ds41kern {

using namespace turbomind;
using namespace turbomind::gemm;

template <int Type>
Kernel* make_kernel(Weights from, int tile);
extern template Kernel* make_kernel<16>(Weights, int);
extern template Kernel* make_kernel<17>(Weights, int);
extern template Kernel* make_kernel<29>(Weights, int);

namespace {

std::mutex g_mutex;
// [device][type][weights][tile / 8], made at first use on their device (function attributes are per device).
std::unique_ptr<Kernel> g_kernels[kMaxDevices][3][3][kMaxTile / 8 + 1];

Kernel* get_kernel(int device, int type, Weights from, int tile)
{
  std::lock_guard<std::mutex> lock(g_mutex);
  auto& slot = g_kernels[device][type == 16 ? 0 : type == 17 ? 1 : 2][int(from)][tile / 8];
  if (!slot)
    slot.reset(type == 16   ? make_kernel<16>(from, tile)
               : type == 17 ? make_kernel<17>(from, tile)
                            : make_kernel<29>(from, tile));
  return slot.get();
}

}  // namespace

Status grouped_gemm(int device, int type, Weights from, int tile, int m, int n, int k, int experts, const void* x,
                    int x_stride, const int* rows, const int* offsets, const void* table, const int64_t* second,
                    const float* scales, void* out, cudaStream_t stream)
{
  if (tile <= 0 || tile > kMaxTile || tile % 8) return Status::kNotBuilt;
  Kernel* const kernel = get_kernel(device, type, from, tile);
  if (kernel == nullptr) return Status::kNotBuilt;
  int* const groups = const_cast<int*>(offsets);
  MatrixLayout a{kHalf, kRowMajor, m, k, x_stride}, d{kHalf, kRowMajor, m, n, from == Weights::gate_up ? n / 2 : n};
  a.num = d.num = experts;
  a.offsets = d.offsets = groups;
  a.idxs = const_cast<int*>(rows);
  MatrixLayout b{};  // stride 0: the addresses are in `table`
  b.idxs = reinterpret_cast<int*>(const_cast<int64_t*>(second));
  // The order in which the tiles run (2^swizzle tiles of rows together), measured: they share activations or weights in L2.
  const int swizzle = std::min(from == Weights::gate_up ? 0 : 3, kernel->GetMaxSwizzle({m, n, k, experts}));
  Workspace workspace{};
  MoeWeightedReduceParam weighted{nullptr, scales, groups};
  Operation operation{};
  operation.reserved = &weighted;
  const int result = kernel->Launch(operation, 1.f, x, a, nullptr, {}, table, b, nullptr, {}, 0.f, out, d, out, d, swizzle, 1,
                                    workspace, stream);
  return result == 0 ? Status::kOk : Status::kLaunchFailed;
}

}  // namespace ds41kern
