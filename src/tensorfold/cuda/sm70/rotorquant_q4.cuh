// Staged IEEE FP32 RotorQuant basis; shared by the codec and SM70 attention.
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "rotorquant_q4_tables.cuh"

namespace tf_rq4 {

__device__ __forceinline__ float centroid(int code) {
    return __uint_as_float(centroid_bits[code]);
}

__device__ __forceinline__ int index(float value) {
    int code = 0;
    #pragma unroll
    for (int i = 0; i < 15; ++i) code += value > __uint_as_float(threshold_bits[i]);
    return code;  // Exact thresholds, including +/-zero, choose the lower bin.
}

// Eight-bit RotorQuant kernel codecs (signed-iso128 basis, 128 index bytes and one FP32 scale per group):
// 12 = descriptor codec 4 at eight bits (original RMS, `rotorquant8`); 8 = norm8 (`rotorquant8-norm`).
__host__ __device__ constexpr bool eight_bit(int codec) { return codec == 8 || codec == 12; }

__device__ __forceinline__ float centroid8(int code) {
    return __uint_as_float(centroid8_bits[code]);
}

__device__ __forceinline__ int index8(float value) {
    // Binary lifting: before level L, code is a multiple of 2 * (128 >> L); exact boundaries choose the lower bin.
    int code = 0;
    #pragma unroll
    for (int level = 0; level < 8; ++level)
        code += (value > __uint_as_float(lifting8_bits[(1 << level) - 1 + (code >> (8 - level))])) ? 128 >> level : 0;
    return code;
}

template<int CODEC>
__device__ __forceinline__ float selected_centroid(int code) {
    if constexpr (CODEC == 9 || CODEC == 10) return __uint_as_float(compact_centroid_bits[code]);
    else if constexpr (eight_bit(CODEC)) return centroid8(code);
    else return centroid(code);
}

template<int CODEC>
__device__ __forceinline__ float metadata_scale(float word) {
    if constexpr (CODEC == 9 || CODEC == 10) return __half2float(__ushort_as_half(__float_as_uint(word) & 0xffffu));
    return word;
}

template<int CODEC>
__device__ __forceinline__ bool valid_metadata(float word) {
    const float scale = metadata_scale<CODEC>(word);
    if constexpr (CODEC == 9 || CODEC == 10) {
        if (__float_as_uint(word) >> 16) return false;
    }
    return isfinite(scale) && scale >= 0.0f;
}

// One quaternion stage over the 4 * LOW consecutive values of col's block. Blocks of at most 32 values lie within
// one warp (col % 32 is the lane: col == threadIdx.x, every lane present) and exchange by shuffle, with no barrier and
// no shared-memory use; wider blocks go through shared memory between two barriers. Same operands either way.
template<int LOW, bool INVERSE>
__device__ __forceinline__ float quaternion(float value, int col, float* shared) {
    constexpr bool in_warp = 4 * LOW <= 32;
    const int low = col % LOW, base = col / (4 * LOW) * (4 * LOW);
    const int component = col / LOW % 4;
    float a, b, c, d;
    if constexpr (in_warp) {
        a = __shfl_sync(0xffffffffu, value, base + low);  // source lane = argument mod 32
        b = __shfl_sync(0xffffffffu, value, base + LOW + low);
        c = __shfl_sync(0xffffffffu, value, base + 2 * LOW + low);
        d = __shfl_sync(0xffffffffu, value, base + 3 * LOW + low);
    } else {
        shared[col] = value;
        __syncthreads();
        a = shared[base + low]; b = shared[base + LOW + low];
        c = shared[base + 2 * LOW + low]; d = shared[base + 3 * LOW + low];
    }
    float result;
    if constexpr (INVERSE) {
        if (component == 0) result = __fadd_rn(__fadd_rn(__fadd_rn(a, b), c), d);
        else if (component == 1) result = __fsub_rn(__fadd_rn(__fadd_rn(-a, b), c), d);
        else if (component == 2) result = __fadd_rn(__fadd_rn(__fsub_rn(-a, b), c), d);
        else result = __fadd_rn(__fsub_rn(__fadd_rn(-a, b), c), d);
    } else {
        if (component == 0) result = __fsub_rn(__fsub_rn(__fsub_rn(a, b), c), d);
        else if (component == 1) result = __fadd_rn(__fsub_rn(__fadd_rn(a, b), c), d);
        else if (component == 2) result = __fsub_rn(__fadd_rn(__fadd_rn(a, b), c), d);
        else result = __fadd_rn(__fadd_rn(__fsub_rn(a, b), c), d);
    }
    if constexpr (!in_warp) __syncthreads();  // No producer may overwrite a value another component still reads.
    return __fmul_rn(result, 0.5f);
}

template<bool INVERSE>
__device__ __forceinline__ float wide(float value, int col, float* shared) {
    shared[col] = value;
    __syncthreads();
    const int base = col / 128 * 128, low = col % 64;
    const float a = shared[base + low], b = shared[base + 64 + low];
    const float c = __uint_as_float(wide_cos_bits), s = __uint_as_float(wide_sin_bits);
    float result;
    if constexpr (INVERSE) {
        result = col % 128 < 64 ? __fadd_rn(__fmul_rn(c, a), __fmul_rn(s, b))
                               : __fadd_rn(__fmul_rn(-s, a), __fmul_rn(c, b));
    } else {
        result = col % 128 < 64 ? __fsub_rn(__fmul_rn(c, a), __fmul_rn(s, b))
                               : __fadd_rn(__fmul_rn(s, a), __fmul_rn(c, b));
    }
    __syncthreads();
    return result;
}

template<int CODEC, bool INVERSE>
__device__ __forceinline__ float rotate_component(float value, int col, float* shared) {
    static_assert((CODEC >= 1 && CODEC <= 5) || CODEC == 9 || CODEC == 10 || CODEC == 11 || eight_bit(CODEC));
    if constexpr (eight_bit(CODEC)) return rotate_component<4, INVERSE>(value, col, shared);  // same signed basis
    if constexpr (CODEC == 11) return rotate_component<3, INVERSE>(value, col, shared);       // Iso64 basis
    // All CTA threads participate, col==threadIdx.x, blockDim.x is a multiple
    // of128 and shared has blockDim.x floats. There are no per-value barriers.
    // Stages within a warp use shuffles and leave `shared` and the barriers to the others: a caller may not rely on
    // a rotation to synchronize its own shared data.
    if constexpr (CODEC == 1 || CODEC == 9) {
        shared[col] = value;
        __syncthreads();
        const int pair = col / 2 % (CODEC == 9 ? 64 : 4), base = col / 2 * 2;
        const float a = shared[base], b = shared[base + 1];
        const float c = __uint_as_float(CODEC == 9 ? compact_cos_bits[pair] : planar_cos_bits[pair]);
        const float s = __uint_as_float(CODEC == 9 ? compact_sin_bits[pair] : planar_sin_bits[pair]);
        if constexpr (INVERSE) {
            value = col % 2 == 0 ? __fadd_rn(__fmul_rn(c, a), __fmul_rn(s, b))
                                 : __fadd_rn(__fmul_rn(-s, a), __fmul_rn(c, b));
        } else {
            value = col % 2 == 0 ? __fsub_rn(__fmul_rn(c, a), __fmul_rn(s, b))
                                 : __fadd_rn(__fmul_rn(s, a), __fmul_rn(c, b));
        }
        __syncthreads();
        return value;
    }
    if constexpr (CODEC == 10) {
        shared[col] = value;
        __syncthreads();
        const int group = (col / 4) % 32, base = col / 4 * 4;
        const float a = shared[base], b = shared[base + 1];
        const float c = shared[base + 2], d = shared[base + 3];
        const float w = __uint_as_float(compact_qw_bits[group]);
        float x = __uint_as_float(compact_qx_bits[group]);
        float y = __uint_as_float(compact_qy_bits[group]);
        float z = __uint_as_float(compact_qz_bits[group]);
        if constexpr (INVERSE) { x = -x; y = -y; z = -z; }
        float result;
        if (col % 4 == 0)
            result = __fsub_rn(__fsub_rn(__fsub_rn(__fmul_rn(w, a), __fmul_rn(x, b)), __fmul_rn(y, c)), __fmul_rn(z, d));
        else if (col % 4 == 1)
            result = __fsub_rn(__fadd_rn(__fadd_rn(__fmul_rn(w, b), __fmul_rn(x, a)), __fmul_rn(y, d)), __fmul_rn(z, c));
        else if (col % 4 == 2)
            result = __fadd_rn(__fadd_rn(__fsub_rn(__fmul_rn(w, c), __fmul_rn(x, d)), __fmul_rn(y, a)), __fmul_rn(z, b));
        else
            result = __fadd_rn(__fsub_rn(__fadd_rn(__fmul_rn(w, d), __fmul_rn(x, c)), __fmul_rn(y, b)), __fmul_rn(z, a));
        __syncthreads();
        return result;
    }
    if constexpr ((CODEC == 4 || CODEC == 5) && !INVERSE)
        if ((sign_pair_mask >> ((col / 2) % 64)) & 1) value = -value;
    if constexpr (CODEC == 4 && INVERSE) value = wide<true>(value, col, shared);
    if constexpr (INVERSE) {
        if constexpr (CODEC > 2) {
            value = quaternion<16, true>(value, col, shared);
            value = quaternion<4, true>(value, col, shared);
        }
        value = quaternion<1, true>(value, col, shared);
    } else {
        value = quaternion<1, false>(value, col, shared);
        if constexpr (CODEC > 2) {
            value = quaternion<4, false>(value, col, shared);
            value = quaternion<16, false>(value, col, shared);
        }
    }
    if constexpr (CODEC == 4 && !INVERSE) value = wide<false>(value, col, shared);
    if constexpr ((CODEC == 4 || CODEC == 5) && INVERSE)
        if ((sign_pair_mask >> ((col / 2) % 64)) & 1) value = -value;
    return value;
}

__device__ __forceinline__ float inverse_component(float value, int col, float* shared) {
    return rotate_component<4, true>(value, col, shared);
}

// Tree reduction over each GROUP (128 or 64) consecutive threads' values, every CTA thread calling: in tree order,
// value[j] op= value[j + d] for j < d, d = GROUP/2 .. 1, then every thread of the group gets value[0]. The levels at
// d >= 32 pair whole warps through shared memory (read once by the group's first warp); the levels below 32 run in
// that warp with __shfl_down_sync, which reads the same partner value[j + d]: the same operations on the same operands
// as the barrier-per-level tree, with three barriers instead of log2(GROUP) + 2. Entry and exit barriers as before
// (the caller's writes before and reuse of `shared` after stay ordered).
template<int GROUP, bool MAXIMUM>
__device__ __forceinline__ float reduce_tree(float value, int col, float* shared) {
    static_assert(GROUP == 128 || GROUP == 64, "128- or 64-value groups");
    shared[col] = value;
    __syncthreads();
    const int lane = col % GROUP, base = col / GROUP * GROUP;
    if (lane < 32) {
        const auto op = [](float x, float y) { return MAXIMUM ? fmaxf(x, y) : __fadd_rn(x, y); };
        float v;
        if constexpr (GROUP == 128)
            v = op(op(shared[base + lane], shared[base + lane + 64]), op(shared[base + lane + 32], shared[base + lane + 96]));
        else
            v = op(shared[base + lane], shared[base + lane + 32]);
        #pragma unroll
        for (int distance = 16; distance; distance /= 2) v = op(v, __shfl_down_sync(0xffffffffu, v, distance));
        if (lane == 0) shared[base] = v;  // after the warp's last shuffle, so after every read above
    }
    __syncthreads();
    const float result = shared[base];
    __syncthreads();
    return result;
}

template<bool MAXIMUM>
__device__ __forceinline__ float reduce_group(float value, int col, float* shared) {
    return reduce_tree<128, MAXIMUM>(value, col, shared);
}

// Same tree within each 64-value half group (codec 11 normalizes and corrects every half on its own).
template<bool MAXIMUM>
__device__ __forceinline__ float reduce_half_group(float value, int col, float* shared) {
    return reduce_tree<64, MAXIMUM>(value, col, shared);
}

// Codec 11 metadata: the FP16 corrected scales of values 0..63 (low half) and 64..127 (high half) of a group.
__device__ __forceinline__ float half_group_scale(float word, int half) {
    return __half2float(__ushort_as_half((unsigned short)(__float_as_uint(word) >> (16 * half))));
}

__device__ __forceinline__ bool valid_half_group_scale(float scale) {
    return isfinite(scale) && scale >= 0.0f;
}

struct Encoded {
    int code;
    float scale;
    int errors;
};

// Error votes span the whole CTA (one 128-value group per CTA in the codec
// kernels). GroupAny limits each vote to its own 128-value group, so a CTA that
// encodes several groups of one head keeps the per-group codec semantics.
struct CtaAny {
    __device__ __forceinline__ bool operator()(bool value, int) const { return __syncthreads_or(value); }
};

struct GroupAny {
    int* flags;  // shared, one word per 128-value group of the CTA
    __device__ __forceinline__ bool operator()(bool value, int col) const {
        if (!(col & 127)) flags[col >> 7] = 0;
        __syncthreads();
        if (value) atomicOr(flags + (col >> 7), 1);
        __syncthreads();
        const bool result = flags[col >> 7] != 0;
        __syncthreads();
        return result;
    }
};

template<int CODEC, class Any = CtaAny>
__device__ __forceinline__ Encoded encode_component(float value, int col, float* shared, int source_error,
                                                   Any any = Any{}) {
    // The encoder serves the FP16-working policy. A finite wire scale alone
    // does not prove that its selected centroid is representable as Half.
    const bool bad_source = any(!isfinite(value), col);
    if (bad_source) value = 0.0f;
    if constexpr (CODEC == 9 || CODEC == 10) {
        const float energy = reduce_group<false>(__fmul_rn(value, value), col, shared);
        const float norm = __fsqrt_rn(energy);
        const float unit = norm > 1e-10f ? __fmul_rn(value, __fdiv_rn(1.0f, norm)) : 0.0f;
        const float rotated = rotate_component<CODEC, false>(unit, col, shared);
        int code = 0;
        float distance = fabsf(__fsub_rn(rotated, selected_centroid<CODEC>(0)));
        #pragma unroll
        for (int i = 1; i < 16; ++i) {
            const float candidate = fabsf(__fsub_rn(rotated, selected_centroid<CODEC>(i)));
            if (candidate < distance) { distance = candidate; code = i; }
        }
        const float selected = selected_centroid<CODEC>(code);
        const float reconstruction = __fsqrt_rn(reduce_group<false>(__fmul_rn(selected, selected), col, shared));
        const float corrected = reconstruction > 1e-10f ? __fdiv_rn(norm, reconstruction) : norm;
        const __half half_scale = __float2half_rn(corrected);
        const float scale = __half2float(half_scale);
        const bool bad = any(!isfinite(norm) || !isfinite(scale)
            || (norm > 1e-10f && scale == 0.0f)
            || !isfinite(__half2float(__float2half_rn(__fmul_rn(selected, scale)))), col);
        const int errors = (bad_source ? source_error : 0) | (bad ? 8 : 0);
        return {errors ? 7 : code, errors ? 0.0f : __uint_as_float(__half_as_ushort(half_scale)), errors};
    }
    if constexpr (CODEC == 11) {
        const float maximum = reduce_half_group<true>(fabsf(value), col, shared);
        const float scaled = __fdiv_rn(value, maximum > 0.0f ? maximum : 1.0f);
        const float energy = reduce_half_group<false>(__fmul_rn(scaled, scaled), col, shared);
        const float norm = __fsqrt_rn(__fmul_rn(energy, 0.015625f));
        const float unit = __fdiv_rn(scaled, norm > 0.0f ? norm : 1.0f);
        const float rotated = rotate_component<CODEC, false>(unit, col, shared);
        int code = index(rotated);
        const float center = centroid(code);
        const float coded_energy = reduce_half_group<false>(__fmul_rn(center, center), col, shared);
        const float corrected = __fmul_rn(__fmul_rn(maximum, norm), __fsqrt_rn(__fdiv_rn(64.0f, coded_energy)));
        const float scale = __half2float(__float2half_rn(corrected));
        const float reconstruction = __fmul_rn(center, scale);
        const bool bad_scale = (!isfinite(scale) || scale < 0.0f || (maximum > 0.0f && scale == 0.0f)
                                || !isfinite(reconstruction)
                                || !isfinite(__half2float(__float2half_rn(reconstruction))));
        const bool bad_working = any(bad_scale, col);
        const int errors = (bad_source ? source_error : 0) | (bad_working ? 8 : 0);
        return {errors ? 7 : code, errors ? 0.0f : scale, errors};
    }
    const float maximum = reduce_group<true>(fabsf(value), col, shared);
    const float scaled = __fdiv_rn(value, maximum > 0.0f ? maximum : 1.0f);
    const float energy = reduce_group<false>(__fmul_rn(scaled, scaled), col, shared);
    const float norm = __fsqrt_rn(__fmul_rn(energy, 0.0078125f));
    const float unit = __fdiv_rn(scaled, norm > 0.0f ? norm : 1.0f);
    float scale = __fmul_rn(maximum, norm);
    const float rotated = rotate_component<CODEC, false>(unit, col, shared);
    int code;
    if constexpr (eight_bit(CODEC)) code = index8(rotated);
    else code = index(rotated);
    if constexpr (CODEC == 3 || CODEC == 5 || CODEC == 8) {
        const float center = selected_centroid<CODEC>(code);
        const float coded_energy = reduce_group<false>(__fmul_rn(center, center), col, shared);
        scale = __fmul_rn(scale, __fsqrt_rn(__fdiv_rn(128.0f, coded_energy)));
    }
    const float reconstruction = __fmul_rn(selected_centroid<CODEC>(code), scale);
    const bool bad_scale = (!isfinite(scale) || scale < 0.0f || (maximum > 0.0f && scale == 0.0f)
                            || (CODEC == 8 && scale > 137438953472.0f)  // norm8 metadata bound 128 * 2^30
                            || !isfinite(reconstruction)
                            || !isfinite(__half2float(__float2half_rn(reconstruction))));
    const bool bad_working = any(bad_scale, col);
    const int errors = (bad_source ? source_error : 0) | (bad_working ? 8 : 0);
    if (errors) { code = eight_bit(CODEC) ? 127 : 7; scale = 0.0f; }
    return {code, scale, errors};
}

__device__ __forceinline__ void store_encoded(Encoded item, int col, float* shared,
                                             uint8_t* codes, float* scales,
                                             int64_t scalar_base, int dim, bool write) {
    shared[col] = float(item.code);
    __syncthreads();
    if (write && col < dim) {
        if (col % 2 == 0)
            codes[(scalar_base + col) / 2] = uint8_t(int(shared[col]) | (int(shared[col + 1]) << 4));
        if (col % 128 == 0) scales[(scalar_base + col) / 128] = item.scale;
    }
    __syncthreads();
}

// Codec 11: nibbles as store_encoded, then one word per 128 values holding both halves' FP16 scales.
template<bool Mirror = false>
__device__ __forceinline__ void store_encoded_halves(Encoded item, int col, float* shared, uint8_t* codes,
                                                     float* scales, int64_t scalar_base, int dim, bool write,
                                                     uint8_t* mirror_codes = nullptr, uint32_t* mirror_scales = nullptr) {
    shared[col] = float(item.code);
    __syncthreads();
    if (write && col < dim && col % 2 == 0) {
        const int64_t index = (scalar_base + col) / 2;
        const uint8_t byte = uint8_t(int(shared[col]) | (int(shared[col + 1]) << 4));
        codes[index] = byte;
        if constexpr (Mirror) {
            if (mirror_codes) mirror_codes[index] = byte;
        }
    }
    __syncthreads();
    shared[col] = item.scale;
    __syncthreads();
    if (write && col < dim && col % 128 == 0) {
        const uint32_t word = uint32_t(__half_as_ushort(__float2half_rn(shared[col])))
                            | uint32_t(__half_as_ushort(__float2half_rn(shared[col + 64]))) << 16;
        const int64_t index = (scalar_base + col) / 128;
        reinterpret_cast<uint32_t*>(scales)[index] = word;
        if constexpr (Mirror) {
            if (mirror_scales) mirror_scales[index] = word;
        }
    }
    __syncthreads();
}

// Eight-bit groups: one unsigned index byte per value, one FP32 scale per 128 values.
__device__ __forceinline__ void store_encoded8(Encoded item, int col, uint8_t* codes, float* scales,
                                              int64_t scalar_base, int dim, bool write) {
    if (write && col < dim) {
        codes[scalar_base + col] = uint8_t(item.code);
        if (col % 128 == 0) scales[(scalar_base + col) / 128] = item.scale;
    }
}

}  // namespace tf_rq4
