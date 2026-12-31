#pragma once

#include "common.cuh"
#include <math.h>

namespace gpuvm {

// ============================================================================
// IEEE-754 Single (RV64F) & Double (RV64D) Floating Point Helpers
// Full RISC-V NaN-boxing, canonical NaNs, dynamic rounding modes, FCVT clamping
// ============================================================================

static constexpr uint32_t QNAN_F32 = 0x7FC00000u;
static constexpr uint64_t QNAN_F64 = 0x7FF8000000000000ULL;

static constexpr uint32_t FFLAG_NX = 1u << 0;
static constexpr uint32_t FFLAG_UF = 1u << 1;
static constexpr uint32_t FFLAG_OF = 1u << 2;
static constexpr uint32_t FFLAG_DZ = 1u << 3;
static constexpr uint32_t FFLAG_NV = 1u << 4;

#ifdef __CUDACC__

__device__ __forceinline__ uint64_t fp_box_f32(uint32_t bits) {
    return 0xFFFFFFFF00000000ULL | (uint64_t)bits;
}

__device__ __forceinline__ uint32_t fp_unbox_f32_bits(uint64_t v) {
    if ((v >> 32) != 0xFFFFFFFFULL) return QNAN_F32;
    return (uint32_t)v;
}

__device__ __forceinline__ float fp_unbox_f32(uint64_t v) {
    return __uint_as_float(fp_unbox_f32_bits(v));
}

__device__ __forceinline__ uint64_t fp_canon_f32(float f) {
    uint32_t b = __float_as_uint(f);
    if ((b & 0x7F800000u) == 0x7F800000u && (b & 0x007FFFFFu) != 0) b = QNAN_F32;
    return fp_box_f32(b);
}

__device__ __forceinline__ double fp_as_f64(uint64_t v) {
    return __longlong_as_double((long long)v);
}

__device__ __forceinline__ uint64_t fp_canon_f64(double d) {
    uint64_t b = (uint64_t)__double_as_longlong(d);
    if ((b & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL && (b & 0x000FFFFFFFFFFFFFULL) != 0)
        b = QNAN_F64;
    return b;
}

__device__ __forceinline__ bool fp_is_nan_f32(uint32_t b) {
    return ((b & 0x7F800000u) == 0x7F800000u) && ((b & 0x007FFFFFu) != 0);
}
__device__ __forceinline__ bool fp_is_snan_f32(uint32_t b) {
    return fp_is_nan_f32(b) && ((b & 0x00400000u) == 0);
}
__device__ __forceinline__ bool fp_is_nan_f64(uint64_t b) {
    return ((b & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL) && ((b & 0x000FFFFFFFFFFFFFULL) != 0);
}
__device__ __forceinline__ bool fp_is_snan_f64(uint64_t b) {
    return fp_is_nan_f64(b) && ((b & 0x0008000000000000ULL) == 0);
}

__device__ __forceinline__ void fp_mark_dirty(CpuState* cpu) {
    cpu->sstatus = (cpu->sstatus & ~MSTATUS_FS_MASK) | (3ULL << MSTATUS_FS_SHIFT) | MSTATUS_SD;
    cpu->mstatus = (cpu->mstatus & ~MSTATUS_FS_MASK) | (3ULL << MSTATUS_FS_SHIFT) | MSTATUS_SD;
}

__device__ __forceinline__ uint32_t fp_resolve_rm(const CpuState* cpu, uint32_t inst_rm) {
    return (inst_rm == 7u) ? ((cpu->fcsr >> 5) & 7u) : inst_rm;
}

// Single-precision arithmetic with dynamic rounding mode
__device__ __forceinline__ float fp_add_s(float a, float b, uint32_t rm) {
    switch (rm) {
        case 1: return __fadd_rz(a, b);
        case 2: return __fadd_rd(a, b);
        case 3: return __fadd_ru(a, b);
        default: return __fadd_rn(a, b);
    }
}
__device__ __forceinline__ float fp_sub_s(float a, float b, uint32_t rm) {
    switch (rm) {
        case 1: return __fsub_rz(a, b);
        case 2: return __fsub_rd(a, b);
        case 3: return __fsub_ru(a, b);
        default: return __fsub_rn(a, b);
    }
}
__device__ __forceinline__ float fp_mul_s(float a, float b, uint32_t rm) {
    switch (rm) {
        case 1: return __fmul_rz(a, b);
        case 2: return __fmul_rd(a, b);
        case 3: return __fmul_ru(a, b);
        default: return __fmul_rn(a, b);
    }
}
__device__ __forceinline__ float fp_div_s(float a, float b, uint32_t rm) {
    switch (rm) {
        case 1: return __fdiv_rz(a, b);
        case 2: return __fdiv_rd(a, b);
        case 3: return __fdiv_ru(a, b);
        default: return __fdiv_rn(a, b);
    }
}
__device__ __forceinline__ float fp_sqrt_s(float a, uint32_t rm) {
    switch (rm) {
        case 1: return __fsqrt_rz(a);
        case 2: return __fsqrt_rd(a);
        case 3: return __fsqrt_ru(a);
        default: return __fsqrt_rn(a);
    }
}
__device__ __forceinline__ float fp_fma_s(float a, float b, float c, uint32_t rm) {
    switch (rm) {
        case 1: return __fmaf_rz(a, b, c);
        case 2: return __fmaf_rd(a, b, c);
        case 3: return __fmaf_ru(a, b, c);
        default: return __fmaf_rn(a, b, c);
    }
}

// Double-precision arithmetic with dynamic rounding mode
__device__ __forceinline__ double fp_add_d(double a, double b, uint32_t rm) {
    switch (rm) {
        case 1: return __dadd_rz(a, b);
        case 2: return __dadd_rd(a, b);
        case 3: return __dadd_ru(a, b);
        default: return __dadd_rn(a, b);
    }
}
__device__ __forceinline__ double fp_sub_d(double a, double b, uint32_t rm) {
    switch (rm) {
        case 1: return __dsub_rz(a, b);
        case 2: return __dsub_rd(a, b);
        case 3: return __dsub_ru(a, b);
        default: return __dsub_rn(a, b);
    }
}
__device__ __forceinline__ double fp_mul_d(double a, double b, uint32_t rm) {
    switch (rm) {
        case 1: return __dmul_rz(a, b);
        case 2: return __dmul_rd(a, b);
        case 3: return __dmul_ru(a, b);
        default: return __dmul_rn(a, b);
    }
}
__device__ __forceinline__ double fp_div_d(double a, double b, uint32_t rm) {
    switch (rm) {
        case 1: return __ddiv_rz(a, b);
        case 2: return __ddiv_rd(a, b);
        case 3: return __ddiv_ru(a, b);
        default: return __ddiv_rn(a, b);
    }
}
__device__ __forceinline__ double fp_sqrt_d(double a, uint32_t rm) {
    switch (rm) {
        case 1: return __dsqrt_rz(a);
        case 2: return __dsqrt_rd(a);
        case 3: return __dsqrt_ru(a);
        default: return __dsqrt_rn(a);
    }
}
__device__ __forceinline__ double fp_fma_d(double a, double b, double c, uint32_t rm) {
    switch (rm) {
        case 1: return __fma_rz(a, b, c);
        case 2: return __fma_rd(a, b, c);
        case 3: return __fma_ru(a, b, c);
        default: return __fma_rn(a, b, c);
    }
}

// IEEE-754-2008 RISC-V FMIN / FMAX
__device__ __forceinline__ uint64_t fp_minmax_s(CpuState* cpu, uint64_t va, uint64_t vb, bool is_max) {
    uint32_t ba = fp_unbox_f32_bits(va);
    uint32_t bb = fp_unbox_f32_bits(vb);
    bool na = fp_is_nan_f32(ba), nb = fp_is_nan_f32(bb);
    if (fp_is_snan_f32(ba) || fp_is_snan_f32(bb)) cpu->fcsr |= FFLAG_NV;
    if (na && nb) return fp_box_f32(QNAN_F32);
    if (na) return fp_box_f32(bb);
    if (nb) return fp_box_f32(ba);
    if (((ba | bb) & 0x7FFFFFFFu) == 0) {
        // Both zeros: -0.0 < +0.0
        uint32_t r = is_max ? (ba & bb) : (ba | bb);
        return fp_box_f32(r);
    }
    float fa = __uint_as_float(ba), fb = __uint_as_float(bb);
    return fp_box_f32((is_max ? (fa > fb) : (fa < fb)) ? ba : bb);
}

__device__ __forceinline__ uint64_t fp_minmax_d(CpuState* cpu, uint64_t ba, uint64_t bb, bool is_max) {
    bool na = fp_is_nan_f64(ba), nb = fp_is_nan_f64(bb);
    if (fp_is_snan_f64(ba) || fp_is_snan_f64(bb)) cpu->fcsr |= FFLAG_NV;
    if (na && nb) return QNAN_F64;
    if (na) return bb;
    if (nb) return ba;
    if (((ba | bb) & 0x7FFFFFFFFFFFFFFFULL) == 0) {
        return is_max ? (ba & bb) : (ba | bb);
    }
    double da = fp_as_f64(ba), db = fp_as_f64(bb);
    return (is_max ? (da > db) : (da < db)) ? ba : bb;
}

// FCLASS.S & FCLASS.D
__device__ __forceinline__ uint64_t fp_class_s(uint64_t v) {
    uint32_t b = fp_unbox_f32_bits(v);
    uint32_t sign = b >> 31;
    uint32_t exp  = (b >> 23) & 0xFFu;
    uint32_t frac = b & 0x7FFFFFu;
    if (exp == 0xFFu) {
        if (frac == 0) return sign ? (1ULL << 0) : (1ULL << 7);
        return (frac & 0x400000u) ? (1ULL << 9) : (1ULL << 8);
    }
    if (exp == 0) {
        if (frac == 0) return sign ? (1ULL << 3) : (1ULL << 4);
        return sign ? (1ULL << 2) : (1ULL << 5);
    }
    return sign ? (1ULL << 1) : (1ULL << 6);
}

__device__ __forceinline__ uint64_t fp_class_d(uint64_t b) {
    uint64_t sign = b >> 63;
    uint64_t exp  = (b >> 52) & 0x7FFULL;
    uint64_t frac = b & 0x000FFFFFFFFFFFFFULL;
    if (exp == 0x7FFULL) {
        if (frac == 0) return sign ? (1ULL << 0) : (1ULL << 7);
        return (frac & 0x0008000000000000ULL) ? (1ULL << 9) : (1ULL << 8);
    }
    if (exp == 0) {
        if (frac == 0) return sign ? (1ULL << 3) : (1ULL << 4);
        return sign ? (1ULL << 2) : (1ULL << 5);
    }
    return sign ? (1ULL << 1) : (1ULL << 6);
}

// Round double according to RISC-V rm before integer conversion
__device__ __forceinline__ double fp_round_int_d(double x, uint32_t rm) {
    switch (rm) {
        case 1: return trunc(x);
        case 2: return floor(x);
        case 3: return ceil(x);
        case 4: return round(x);
        default: return rint(x);
    }
}

__device__ __forceinline__ uint64_t fp_cvt_to_i32(CpuState* cpu, double x, bool is_nan, uint32_t rm) {
    if (is_nan) { cpu->fcsr |= FFLAG_NV; return (uint64_t)(int64_t)INT32_MAX; }
    double r = fp_round_int_d(x, rm);
    if (r >= 2147483648.0) { cpu->fcsr |= FFLAG_NV; return (uint64_t)(int64_t)INT32_MAX; }
    if (r < -2147483648.0) { cpu->fcsr |= FFLAG_NV; return (uint64_t)(int64_t)INT32_MIN; }
    if (r != x) cpu->fcsr |= FFLAG_NX;
    return (uint64_t)(int64_t)(int32_t)r;
}

__device__ __forceinline__ uint64_t fp_cvt_to_u32(CpuState* cpu, double x, bool is_nan, uint32_t rm) {
    if (is_nan) { cpu->fcsr |= FFLAG_NV; return (uint64_t)(int64_t)(int32_t)0xFFFFFFFFu; }
    double r = fp_round_int_d(x, rm);
    if (r >= 4294967296.0) { cpu->fcsr |= FFLAG_NV; return (uint64_t)(int64_t)(int32_t)0xFFFFFFFFu; }
    if (r < 0.0) { cpu->fcsr |= FFLAG_NV; return 0ULL; }
    if (r != x) cpu->fcsr |= FFLAG_NX;
    return (uint64_t)(int64_t)(int32_t)(uint32_t)r;
}

__device__ __forceinline__ uint64_t fp_cvt_to_i64(CpuState* cpu, double x, bool is_nan, uint32_t rm) {
    if (is_nan) { cpu->fcsr |= FFLAG_NV; return (uint64_t)INT64_MAX; }
    double r = fp_round_int_d(x, rm);
    if (r >= 9223372036854775808.0) { cpu->fcsr |= FFLAG_NV; return (uint64_t)INT64_MAX; }
    if (r < -9223372036854775808.0) { cpu->fcsr |= FFLAG_NV; return (uint64_t)INT64_MIN; }
    if (r != x) cpu->fcsr |= FFLAG_NX;
    return (uint64_t)(int64_t)r;
}

__device__ __forceinline__ uint64_t fp_cvt_to_u64(CpuState* cpu, double x, bool is_nan, uint32_t rm) {
    if (is_nan) { cpu->fcsr |= FFLAG_NV; return UINT64_MAX; }
    double r = fp_round_int_d(x, rm);
    if (r >= 18446744073709551616.0) { cpu->fcsr |= FFLAG_NV; return UINT64_MAX; }
    if (r < 0.0) { cpu->fcsr |= FFLAG_NV; return 0ULL; }
    if (r != x) cpu->fcsr |= FFLAG_NX;
    return (uint64_t)r;
}

// Convert integer to FP32/FP64 with rounding mode
__device__ __forceinline__ uint64_t fp_cvt_i32_s(int32_t v, uint32_t rm) {
    float r;
    switch (rm) {
        case 1: r = __int2float_rz(v); break;
        case 2: r = __int2float_rd(v); break;
        case 3: r = __int2float_ru(v); break;
        default: r = __int2float_rn(v); break;
    }
    return fp_box_f32(__float_as_uint(r));
}
__device__ __forceinline__ uint64_t fp_cvt_u32_s(uint32_t v, uint32_t rm) {
    float r;
    switch (rm) {
        case 1: r = __uint2float_rz(v); break;
        case 2: r = __uint2float_rd(v); break;
        case 3: r = __uint2float_ru(v); break;
        default: r = __uint2float_rn(v); break;
    }
    return fp_box_f32(__float_as_uint(r));
}
__device__ __forceinline__ uint64_t fp_cvt_i64_s(int64_t v, uint32_t rm) {
    float r;
    switch (rm) {
        case 1: r = __ll2float_rz(v); break;
        case 2: r = __ll2float_rd(v); break;
        case 3: r = __ll2float_ru(v); break;
        default: r = __ll2float_rn(v); break;
    }
    return fp_box_f32(__float_as_uint(r));
}
__device__ __forceinline__ uint64_t fp_cvt_u64_s(uint64_t v, uint32_t rm) {
    float r;
    switch (rm) {
        case 1: r = __ull2float_rz(v); break;
        case 2: r = __ull2float_rd(v); break;
        case 3: r = __ull2float_ru(v); break;
        default: r = __ull2float_rn(v); break;
    }
    return fp_box_f32(__float_as_uint(r));
}
__device__ __forceinline__ uint64_t fp_cvt_i64_d(int64_t v, uint32_t rm) {
    double r;
    switch (rm) {
        case 1: r = __ll2double_rz(v); break;
        case 2: r = __ll2double_rd(v); break;
        case 3: r = __ll2double_ru(v); break;
        default: r = __ll2double_rn(v); break;
    }
    return (uint64_t)__double_as_longlong(r);
}
__device__ __forceinline__ uint64_t fp_cvt_u64_d(uint64_t v, uint32_t rm) {
    double r;
    switch (rm) {
        case 1: r = __ull2double_rz(v); break;
        case 2: r = __ull2double_rd(v); break;
        case 3: r = __ull2double_ru(v); break;
        default: r = __ull2double_rn(v); break;
    }
    return (uint64_t)__double_as_longlong(r);
}

#endif // __CUDA_ARCH__

} // namespace gpuvm
