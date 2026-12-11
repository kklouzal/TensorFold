// Arithmetic shared by every SM70 GDN recurrence kernel (gdn.cu chain/replay, gdn_prefill_split.cu,
// gdn_replay_many.cu). Their bitwise agreement depends on these exact expression trees and xor-butterfly
// order, compiled with --fmad=false in every including translation unit.
#pragma once

#include <cuda_fp16.h>
#include <type_traits>
#include "../kernels/gdn_recurrence.cuh"

namespace {

constexpr int DK = 128, DV = 128, TAPS = 4;

__device__ __forceinline__ float bf(float x) { return __half2float(__float2half_rn(x)); }

// The supported per-rank head geometries: Flash Next's 16 key / 48 value heads (each key head serves 3 value heads)
// and Qwen4-35B's 16 / 32 (2 value heads a key head), each the whole layer or its TP2/TP4/TP8 share. The two
// families' value-head counts are disjoint, so the value-head count names the geometry; 0 for any other count.
// Callers validate every operand against the key-head count derived here, so a model whose value-head count
// collides with these but whose key heads differ is refused by its operand geometry, never misread.
constexpr int key_heads(int nv) {
    return nv == 48 || nv == 24 || nv == 12 || nv == 6 ? nv / 3
         : nv == 32 || nv == 16 || nv == 8 || nv == 4 ? nv / 2 : 0;
}

// Calls f(integral_constant NK, integral_constant NV) for a supported value-head count (one template
// instantiation a geometry, so the head repeat NV / NK is a compile-time constant); false otherwise.
template <class F>
bool with_heads(int nv, F&& f) {
    using std::integral_constant;
    switch (nv) {
    case 48: f(integral_constant<int, 16>{}, integral_constant<int, 48>{}); return true;
    case 24: f(integral_constant<int, 8>{}, integral_constant<int, 24>{}); return true;
    case 12: f(integral_constant<int, 4>{}, integral_constant<int, 12>{}); return true;
    case 6: f(integral_constant<int, 2>{}, integral_constant<int, 6>{}); return true;
    case 32: f(integral_constant<int, 16>{}, integral_constant<int, 32>{}); return true;
    case 16: f(integral_constant<int, 8>{}, integral_constant<int, 16>{}); return true;
    case 8: f(integral_constant<int, 4>{}, integral_constant<int, 8>{}); return true;
    case 4: f(integral_constant<int, 2>{}, integral_constant<int, 4>{}); return true;
    default: return false;
    }
}


}  // namespace
