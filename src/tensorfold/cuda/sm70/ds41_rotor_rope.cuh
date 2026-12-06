// Device helpers of ds41_rotor_rope.cu: the Iso64 H64 basis on a 64-value register block and the attention
// output's FP8 E4M3 QDQ, as exact restatements of the Triton chains in kernels/rotor_rope.py. Built with
// --fmad=false and nvcc's default -ftz=false: every FP32 + - * below is one round-to-nearest operation without
// flushing (add/sub/mul.rn.f32), as the Triton kernels emit under enable_fp_fusion=False.
#pragma once
#include <cuda_fp16.h>
#include <cstdint>

namespace ds41_rotor {

// tf_rq4::quaternion<LOW, INVERSE> on the 64-value block held in registers: within each 4*LOW block, component k of
// offset l is value k*LOW + l; every result is op(op(op(a, b), c), d) * 0.5 in rotorquant_q4.cuh's order.
template<int LOW, bool INVERSE, bool HALVE>
__device__ __forceinline__ void quaternion(float (&x)[64]) {
    #pragma unroll
    for (int base = 0; base < 64; base += 4 * LOW) {
        #pragma unroll
        for (int l = 0; l < LOW; ++l) {
            const float a = x[base + l], b = x[base + LOW + l], c = x[base + 2 * LOW + l], d = x[base + 3 * LOW + l];
            float r0, r1, r2, r3;
            if constexpr (INVERSE) {
                const float na = -a;
                r0 = __fadd_rn(__fadd_rn(__fadd_rn(a, b), c), d);
                r1 = __fsub_rn(__fadd_rn(__fadd_rn(na, b), c), d);
                r2 = __fadd_rn(__fadd_rn(__fsub_rn(na, b), c), d);
                r3 = __fadd_rn(__fsub_rn(__fadd_rn(na, b), c), d);
            } else {
                r0 = __fsub_rn(__fsub_rn(__fsub_rn(a, b), c), d);
                r1 = __fadd_rn(__fsub_rn(__fadd_rn(a, b), c), d);
                r2 = __fsub_rn(__fadd_rn(__fadd_rn(a, b), c), d);
                r3 = __fadd_rn(__fadd_rn(__fsub_rn(a, b), c), d);
            }
            x[base + l] = HALVE ? __fmul_rn(r0, 0.5f) : r0;
            x[base + LOW + l] = HALVE ? __fmul_rn(r1, 0.5f) : r1;
            x[base + 2 * LOW + l] = HALVE ? __fmul_rn(r2, 0.5f) : r2;
            x[base + 3 * LOW + l] = HALVE ? __fmul_rn(r3, 0.5f) : r3;
        }
    }
}

// tf_rq4::rotate_component<11, INVERSE>: the H64 stages never cross a 64-value block.
// PRESCALED: the three per-stage halvings as one exact * 0.125 of the inputs. Equal bit for bit for FP16-valued
// inputs (and +-0): every stage's RN(op(...)) commutes with a power-of-two scale while no result is subnormal, and
// all values are multiples of 2^-27 (FP16's 2^-24 grid over at most 8), so no nonzero result falls below 2^-27 and
// zeros keep their signs. Nonfinite inputs only occur in groups that trap before their store.
template<bool INVERSE, bool PRESCALED>
__device__ __forceinline__ void h64_basis(float (&x)[64]) {
    if constexpr (PRESCALED) {
        #pragma unroll
        for (int i = 0; i < 64; ++i) x[i] = __fmul_rn(x[i], 0.125f);
    }
    constexpr bool HALVE = !PRESCALED;
    if constexpr (INVERSE) {
        quaternion<16, true, HALVE>(x);
        quaternion<4, true, HALVE>(x);
        quaternion<1, true, HALVE>(x);
    } else {
        quaternion<1, false, HALVE>(x);
        quaternion<4, false, HALVE>(x);
        quaternion<16, false, HALVE>(x);
    }
}

// fp8_e4m3fn_bits_to_fp32_bitcast(fp32_to_fp8_e4m3fn_bits(x)) (kernels/fp8_software.py) for every FP32 x: the
// magnitude min(|x|, 448) (NaN -> 448, as min.f32) rounded to nearest even on the E4M3 grid (subnormal steps of 2^-9
// below 2^-6, three fraction bits above; 448 is on the grid, so no result exceeds it), with x's sign bit. The Triton
// encoder finds the binade through libdevice log2f; this form is checked equal over all 2^32 inputs
// (tests/cuda/deepseek_v41/test_ds41_rotor_rope_rows.py).
__device__ __forceinline__ float e4m3_round(float x) {
    const unsigned sign = __float_as_uint(x) & 0x80000000u;
    const float value = fminf(fabsf(x), 448.0f);
    const unsigned bits = __float_as_uint(value);
    const float normal = __uint_as_float((bits + 0x7FFFFu + ((bits >> 20) & 1u)) & 0xFFF00000u);
    const float subnormal = __fmul_rn(rintf(__fmul_rn(value, 512.0f)), 0x1p-9f);
    return __uint_as_float(__float_as_uint(value < 0x1p-6f ? subnormal : normal) | sign);
}

// _rope_qdq's FP8 group scale (FP4 False) from the group's largest magnitude: _ceil_power_two(max(amax, 1e-4) *
// (1 / 448)) with the Triton constants' FP32 bits. amax is +inf or at most 65504 (FP16 values), so the scale is
// 2^E with -22 <= E <= 8, or +inf.
__device__ __forceinline__ float qdq_scale(float amax) {
    const float scaled = __fmul_rn(fmaxf(amax, __uint_as_float(0x38D1B717u)), __uint_as_float(0x3B124925u));
    const unsigned bits = __float_as_uint(scaled);
    return __uint_as_float((bits + ((bits & 0x7FFFFFu) ? 0x800000u : 0u)) & 0xFF800000u);
}

// 1 / scale for qdq_scale's results: 2^-E exactly, and +0 for +inf. For an FP16 value v (|v| >= 2^-24 or 0, or
// +-inf) v * inverse equals Triton's div_rn(v, scale) (div.rn.ftz.f32) bit for bit: the quotient by 2^E is exact and
// normal (2^-32 <= |q| <= 2^37), zeros keep their sign, finite / inf = +-0 = v * +0 and inf / inf = inf * 0 = the
// canonical NaN.
__device__ __forceinline__ float qdq_inverse(float scale) {
    const unsigned bits = __float_as_uint(scale);
    return bits == 0x7F800000u ? 0.0f : __uint_as_float(0x7F000000u - bits);
}

// One QDQ value: (decode(encode(div_rn(v, scale))) * scale).to(float16).
__device__ __forceinline__ __half qdq_value(float v, float scale, float inverse) {
    return __float2half_rn(__fmul_rn(e4m3_round(__fmul_rn(v, inverse)), scale));
}

}  // namespace ds41_rotor
