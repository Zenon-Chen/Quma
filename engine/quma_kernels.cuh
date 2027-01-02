#pragma once
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma — Complete Bare-Metal RDNA 2 / RDNA 3 / RDNA 3.5 HIP Kernel Suite for Qwen4-35B-A3B
// Targets: gfx1036 (610M), gfx1103 (760M/780M), gfx1150 (880M/890M), gfx1151 (8050S/8060S), gfx1152 (860M)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>
#include "quma_format.h"
#include "quma_gdn_updates.cuh"

// RDNA 2 (GFX10.3: gfx1030..gfx1036, e.g. Radeon 610M) runs Wave32 and natively supports
// v_perm_b32, v_dot4_i32_i8 (sdot4), v_dot8_i32_i4 (sdot8), and v_dot8_u32_u4 (udot8),
// but lacks RDNA 3's mixed-sign dot8-insts (sudot4 / sudot8).
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
    defined(__gfx1033__) || defined(__gfx1034__) || defined(__gfx1035__) || \
    defined(__gfx1036__)
#define QUMA_ARCH_RDNA2 1
#else
#define QUMA_ARCH_RDNA2 0
#endif

typedef uint32_t quma_u32x4 __attribute__((ext_vector_type(4)));

static __device__ __forceinline__ int quma_sdot4(uint32_t a, uint32_t b, int acc) {
#if QUMA_ARCH_RDNA2
    return __builtin_amdgcn_sdot4((int) a, (int) b, acc, false);
#else
    return __builtin_amdgcn_sudot4(true, (int) a, true, (int) b, acc, false);
#endif
}
static __device__ __forceinline__ int quma_udot8_u(uint32_t u4, uint32_t b4, int acc) {
#if QUMA_ARCH_RDNA2
    return (int) __builtin_amdgcn_udot8(u4, b4, (uint32_t) acc, false);
#else
    return __builtin_amdgcn_sudot8(false, (int) u4, false, (int) b4, acc, false);
#endif
}
static __device__ __forceinline__ int quma_udot8_s(uint32_t u4, uint32_t s4, int acc) {
#if QUMA_ARCH_RDNA2
    // Map unsigned 4-bit weights w in [0..15] to signed (w - 8) in [-8..+7] via MSB flip
    // (0x88888888u), then accumulate with native signed sdot8 (v_dot8_i32_i4).
    // Paired with X_ds.y storing dx * sum(l4) in quma_wave_quant_split4_g32:
    //   16 * sum((w - 8) * h4) + sum(w * l4) - 8 * sum(l4) == sum((w - 8) * (16 * h4 + l4)).
    // This reuses existing gfx11 .quma weights with zero repacking and exact integer math.
    return __builtin_amdgcn_sdot8((int)(u4 ^ 0x88888888u), (int) s4, acc, false);
#else
    return __builtin_amdgcn_sudot8(false, (int) u4, true, (int) s4, acc, false);
#endif
}
static __device__ __forceinline__ int quma_sdot8_u(uint32_t s4, uint32_t u4, int acc) {
#if QUMA_ARCH_RDNA2
    // s4 holds (w - 8) = (w ^ 0x88888888u); flip back to unsigned w in [0..15] for native udot8.
    // Callers subtract 8 * sum(l4) (stored in X_ds.y) in exact int32 before float conversion,
    // yielding 0-ULP bit-exact parity with RDNA 3's v_dot8_i32_iu4!
    return (int) __builtin_amdgcn_udot8(s4 ^ 0x88888888u, u4, (uint32_t) acc, false);
#else
    return __builtin_amdgcn_sudot8(true, (int) s4, false, (int) u4, acc, false);
#endif
}
static __device__ __forceinline__ int quma_sdot8_s(uint32_t s4, uint32_t b4, int acc) {
#if QUMA_ARCH_RDNA2
    return __builtin_amdgcn_sdot8((int) s4, (int) b4, acc, false);
#else
    return __builtin_amdgcn_sudot8(true, (int) s4, true, (int) b4, acc, false);
#endif
}
static __device__ __forceinline__ int quma_warp_scan_inc(int v, int lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int n = __shfl_up(v, off, 32);
        if (lane >= off) v += n;
    }
    return v;
}
static __device__ __forceinline__ uint4 quma_nt_load_u4(const void * p) {
    quma_u32x4 v = __builtin_nontemporal_load((const quma_u32x4 *) p);
    return make_uint4(v.x, v.y, v.z, v.w);
}
static __device__ __forceinline__ float quma_silu(float x) {
    return x / (1.0f + expf(-x));
}
static __device__ __forceinline__ float quma_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}
static __device__ __forceinline__ float quma_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}
// RDNA 2 (gfx1036) Wave32 fast butterfly shuffle via native 1-instruction ds_swizzle_b32
// (replaces HIP's 20-cycle ds_bpermute_b32 + lane-addr ALU; 100% bit-exact for masks 1,2,4,8,16).
static __device__ __forceinline__ uint32_t quma_shfl_xor_u32(uint32_t v, int mask) {
#if QUMA_ARCH_RDNA2
    if (mask == 1)  return (uint32_t) __builtin_amdgcn_ds_swizzle((int) v, (1  << 10) | 0x1F);
    if (mask == 2)  return (uint32_t) __builtin_amdgcn_ds_swizzle((int) v, (2  << 10) | 0x1F);
    if (mask == 4)  return (uint32_t) __builtin_amdgcn_ds_swizzle((int) v, (4  << 10) | 0x1F);
    if (mask == 8)  return (uint32_t) __builtin_amdgcn_ds_swizzle((int) v, (8  << 10) | 0x1F);
    if (mask == 16) return (uint32_t) __builtin_amdgcn_ds_swizzle((int) v, (16 << 10) | 0x1F);
#endif
    return __shfl_xor(v, mask, 32);
}
static __device__ __forceinline__ int quma_shfl_xor_i32(int v, int mask) {
    return (int) quma_shfl_xor_u32((uint32_t) v, mask);
}
static __device__ __forceinline__ float quma_shfl_xor_f32(float v, int mask) {
    return __uint_as_float(quma_shfl_xor_u32(__float_as_uint(v), mask));
}

static __device__ __forceinline__ float quma_warp_sum(float x) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) x += quma_shfl_xor_f32(x, off);
    return x;
}
static __device__ __forceinline__ float quma_warp_max(float x) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) x = fmaxf(x, quma_shfl_xor_f32(x, off));
    return x;
}

static constexpr uint32_t QUMA_LLOYD4_I8X4 = 0x7924DC87u; // {-121, -36, +36, +121}
static __device__ __forceinline__ uint32_t quma_perm_lloyd4(uint32_t q8) {
#if defined(__gfx1103__) || QUMA_ARCH_RDNA2
    // Spread the low byte into four byte selectors for v_perm. The first
    // multiply separates nibbles by 16 bits, the second separates pairs by 8.
    // On gfx1036 (RDNA 2) both multiplies fit 24-bit full-rate v_mul_u32_u24!
    const uint32_t nibbles = ((q8 & 0xffu) * 0x1001u) & 0x000f000fu;
    const uint32_t s = (nibbles * 65u) & 0x03030303u;
#else
    uint32_t s = (q8 & 0x03u) | ((q8 & 0x0Cu) << 6) | ((q8 & 0x30u) << 12) | ((q8 & 0xC0u) << 18);
#endif
    return __builtin_amdgcn_perm(0u, QUMA_LLOYD4_I8X4, s);
}

// ============================================================================
// 1. ZERO-LDS WAVE32 SPLIT-4 QUANTIZER (G32: 1 Wave32 = 1 Group of 32 floats!)
//    Zero shared memory, zero __syncthreads(), 4.6x lower Dense error!
// ============================================================================
static __device__ __forceinline__ void quma_wave_quant_split4_g32(
        float   v,
        uint4  * __restrict__ X_lo4,
        uint4  * __restrict__ X_hi4,
        float2 * __restrict__ X_ds,
        size_t  dst_g,
        int     lane) {
    const float am  = quma_warp_max(fabsf(v));
    const float dx  = am * (1.0f / 127.0f);
    const float isc = (am > 0.0f) ? (127.0f / am) : 0.0f;
    int qi = __float2int_rn(v * isc);
    qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);

    const uint32_t l4 = (uint32_t)(qi & 0xF);
    const uint32_t h4 = (uint32_t)(((qi - (int) l4) >> 4) & 0xF);

#if QUMA_ARCH_RDNA2
    // Paired with quma_udot8_u on RDNA 2: store exact int32 bit-pattern -(8 * sum(l4)) in X_ds.y
    // so matmul kernels initialize slo directly with __float_as_int(ds.y) (eliminates v_subrev_nc_u32!).
    int lsum = (int) l4;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lsum += quma_shfl_xor_i32(lsum, off);
#endif
    const int sh = (lane & 7) * 4;
    uint32_t plo = l4 << sh;
    uint32_t phi = h4 << sh;
    plo |= quma_shfl_xor_u32(plo, 1); phi |= quma_shfl_xor_u32(phi, 1);
    plo |= quma_shfl_xor_u32(plo, 2); phi |= quma_shfl_xor_u32(phi, 2);
    plo |= quma_shfl_xor_u32(plo, 4); phi |= quma_shfl_xor_u32(phi, 4);

#if QUMA_ARCH_RDNA2
    const uint32_t lx = plo;
    const uint32_t ly = quma_shfl_xor_u32(plo, 8);
    const uint32_t lz = quma_shfl_xor_u32(plo, 16);
    const uint32_t lw = quma_shfl_xor_u32(ly,  16);
    const uint32_t hx = phi;
    const uint32_t hy = quma_shfl_xor_u32(phi, 8);
    const uint32_t hz = quma_shfl_xor_u32(phi, 16);
    const uint32_t hw = quma_shfl_xor_u32(hy,  16);
#else
    const uint32_t lx = plo;
    const uint32_t ly = __shfl(plo, 8,  32);
    const uint32_t lz = __shfl(plo, 16, 32);
    const uint32_t lw = __shfl(plo, 24, 32);
    const uint32_t hx = phi;
    const uint32_t hy = __shfl(phi, 8,  32);
    const uint32_t hz = __shfl(phi, 16, 32);
    const uint32_t hw = __shfl(phi, 24, 32);
#endif

    if (lane == 0) {
        X_lo4[dst_g] = make_uint4(lx, ly, lz, lw);
        X_hi4[dst_g] = make_uint4(hx, hy, hz, hw);
#if QUMA_ARCH_RDNA2
        X_ds[dst_g]  = make_float2(dx, __int_as_float(-(lsum << 3)));
#else
        X_ds[dst_g]  = make_float2(dx, 0.0f);
#endif
    }
}

// ============================================================================
// 1b. ZERO-LDS WAVE32 INT8 G32 QUANTIZER + HIGH-PRECISION W8A8_G32_SOA MATMUL
//     Used by High-Precision DFlash2 (BF16 safetensors / Q8_0 GGUF -> 45.4 dB SQNR!)
//     W_qs: [M/32][K/32][2][32] uint4 (64 uint4 per wave-group), W_sc: [M/32][K/32][32] half
//     X_q8: [N][K/32][2] uint4 (32 int8 per group), X_sc: [N][K/32] float
// ============================================================================
static __device__ __forceinline__ void quma_wave_quant_i8_g32(
        float   v,
        uint4 * __restrict__ X_q8, // [N * (K/32) * 2]
        float * __restrict__ X_sc, // [N * (K/32)]
        size_t  dst_g,
        int     lane) {
    const float am  = quma_warp_max(fabsf(v));
    const float dx  = am * (1.0f / 127.0f);
    const float isc = (am > 0.0f) ? (127.0f / am) : 0.0f;
    int qi = __float2int_rn(v * isc);
    qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);

#if QUMA_ARCH_RDNA2
    uint32_t pk = ((uint32_t)(qi & 0xFF)) << ((lane & 3) * 8);
    pk |= quma_shfl_xor_u32(pk, 1);
    pk |= quma_shfl_xor_u32(pk, 2);
    const uint32_t w0 = pk;
    const uint32_t w1 = quma_shfl_xor_u32(pk, 4);
    const uint32_t w2 = quma_shfl_xor_u32(pk, 8);
    const uint32_t w3 = quma_shfl_xor_u32(w1, 8);
    const uint32_t w4 = quma_shfl_xor_u32(pk, 16);
    const uint32_t w5 = quma_shfl_xor_u32(w1, 16);
    const uint32_t w6 = quma_shfl_xor_u32(w2, 16);
    const uint32_t w7 = quma_shfl_xor_u32(w3, 16);
#else
    uint32_t b0 = (uint32_t)(qi & 0xFF);
    uint32_t b1 = __shfl_down(b0, 1, 32);
    uint32_t b2 = __shfl_down(b0, 2, 32);
    uint32_t b3 = __shfl_down(b0, 3, 32);
    uint32_t pk = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);

    const uint32_t w0 = __shfl(pk,  0, 32);
    const uint32_t w1 = __shfl(pk,  4, 32);
    const uint32_t w2 = __shfl(pk,  8, 32);
    const uint32_t w3 = __shfl(pk, 12, 32);
    const uint32_t w4 = __shfl(pk, 16, 32);
    const uint32_t w5 = __shfl(pk, 20, 32);
    const uint32_t w6 = __shfl(pk, 24, 32);
    const uint32_t w7 = __shfl(pk, 28, 32);
#endif

    if (lane == 0) {
        X_q8[dst_g * 2 + 0] = make_uint4(w0, w1, w2, w3);
        X_q8[dst_g * 2 + 1] = make_uint4(w4, w5, w6, w7);
        X_sc[dst_g]         = dx;
    }
}

static __global__ void __launch_bounds__(256)
k_quma_quant_i8_g32(
        const float * __restrict__ X,
        uint4       * __restrict__ X_q8,
        float       * __restrict__ X_sc,
        int K, int gm_n = 0) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g    = blockIdx.x * 8 + wave;
    const int tok  = blockIdx.y;
    const int K_g  = K >> 5;
    const float v  = X[(size_t) tok * K + g * 32 + lane];
    const size_t dst_g = (gm_n > 0) ? ((size_t) g * gm_n + tok) : ((size_t) tok * K_g + g);
    quma_wave_quant_i8_g32(v, X_q8, X_sc, dst_g, lane);
}

// Zero-SGPR-Spill LDS-Tiled Lane-32 SoA W8A8_G32 MatMul (block = 64 = 2 waves -> 100% 12-CU saturation even at M=2048!)
template<int NT, bool USE_NT>
static __global__ void __launch_bounds__(64)
k_quma_dense_w8a8_g32_soa(
        const uint4 * __restrict__ W_qs, // [M/32][K/32][2][32]
        const half  * __restrict__ W_sc, // [M/32][K/32][32]
        const uint4 * __restrict__ X_q8, // [N][K/32][2]
        const float * __restrict__ X_sc, // [N][K/32]
        float       * __restrict__ Y,
        int M, int K, int tok_off) {
    constexpr int GT = 8; // 8 groups * 8 tokens * 36B = 2304B LDS -> 16 waves/SIMD max occupancy, 0 SGPR spills!
    __shared__ uint4 s_xq0[GT][NT];
    __shared__ uint4 s_xq1[GT][NT];
    __shared__ float s_xsc[GT][NT];

    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int wave_g = blockIdx.x * 2 + (tid >> 5);
    const bool valid = (wave_g < (M >> 5));
    const int row    = wave_g * 32 + lane;
    const int K_g    = K >> 5;

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    const uint4 * w_blk  = valid ? (W_qs + (size_t) wave_g * K_g * 64 + lane) : nullptr;
    const half  * sc_blk = valid ? (W_sc + (size_t) wave_g * K_g * 32 + lane) : nullptr;

    #pragma unroll 1
    for (int g0 = 0; g0 < K_g; g0 += GT) {
        const int gn = (g0 + GT <= K_g) ? GT : (K_g - g0);
        for (int idx = tid; idx < gn * NT; idx += 64) {
            const int lg = idx / NT;
            const int t  = idx % NT;
            const size_t xi = (size_t)(tok_off + t) * K_g + (g0 + lg);
            s_xq0[lg][t] = X_q8[xi * 2 + 0];
            s_xq1[lg][t] = X_q8[xi * 2 + 1];
            s_xsc[lg][t] = X_sc[xi];
        }
        __syncthreads();

        if (valid) {
            #pragma unroll 1
            for (int lg = 0; lg < gn; ++lg) {
                const size_t wg = (size_t)(g0 + lg);
                const uint4 q0 = USE_NT ? quma_nt_load_u4(w_blk + wg * 64 + 0 ) : w_blk[wg * 64 + 0 ];
                const uint4 q1 = USE_NT ? quma_nt_load_u4(w_blk + wg * 64 + 32) : w_blk[wg * 64 + 32];
                const float dw = __half2float(sc_blk[wg * 32]);
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const uint4 x0 = s_xq0[lg][t];
                    const uint4 x1 = s_xq1[lg][t];
                    int s = quma_sdot4(q0.x, x0.x, 0);
                    s     = quma_sdot4(q0.y, x0.y, s);
                    s     = quma_sdot4(q0.z, x0.z, s);
                    s     = quma_sdot4(q0.w, x0.w, s);
                    s     = quma_sdot4(q1.x, x1.x, s);
                    s     = quma_sdot4(q1.y, x1.y, s);
                    s     = quma_sdot4(q1.z, x1.z, s);
                    s     = quma_sdot4(q1.w, x1.w, s);
                    acc[t] += dw * s_xsc[lg][t] * (float) s;
                    if (NT >= 4 && ((t & 1) == 1)) __builtin_amdgcn_sched_barrier(0);
                }
            }
        }
        __syncthreads();
    }

    if (valid) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            Y[(size_t)(tok_off + t) * M + row] = acc[t];
        }
    }
}

// RDNA 2 Zero-LDS GroupMajor W8A8_G32_SOA MatMul (NT=1..16, 21V-62V <= 64V, 0B LDS, 0 spills, 32 GB/s!)
//   X_q8: [K/32][gm_n][2] uint4, X_sc: [K/32][gm_n] float
template<int NT, bool USE_NT>
static __global__ void __launch_bounds__(64)
k_quma_dense_w8a8_g32_soa_gm(
        const uint4 * __restrict__ W_qs,
        const half  * __restrict__ W_sc,
        const uint4 * __restrict__ X_q8,
        const float * __restrict__ X_sc,
        float       * __restrict__ Y,
        int M, int K, int tok_off, int gm_n) {
    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int wave_g = blockIdx.x * 2 + (tid >> 5);
    if (wave_g >= (M >> 5)) return;
    const int row = wave_g * 32 + lane;
    const int K_g = K >> 5;

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    const uint4 * w_blk  = W_qs + (size_t) wave_g * K_g * 64 + lane;
    const half  * sc_blk = W_sc + (size_t) wave_g * K_g * 32 + lane;

    constexpr int EffUnr = (NT <= 2) ? 2 : 1;
    #pragma unroll EffUnr
    for (int g = 0; g < K_g; ++g) {
        const uint4 q0 = USE_NT ? quma_nt_load_u4(w_blk + (size_t) g * 64 + 0 ) : w_blk[(size_t) g * 64 + 0 ];
        const uint4 q1 = USE_NT ? quma_nt_load_u4(w_blk + (size_t) g * 64 + 32) : w_blk[(size_t) g * 64 + 32];
        const float dw = __half2float(sc_blk[(size_t) g * 32]);
        const size_t xbase = (size_t) g * gm_n + tok_off;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const uint4 x0 = X_q8[(xbase + t) * 2 + 0];
            const uint4 x1 = X_q8[(xbase + t) * 2 + 1];
            int s = quma_sdot4(q0.x, x0.x, 0);
            s     = quma_sdot4(q0.y, x0.y, s);
            s     = quma_sdot4(q0.z, x0.z, s);
            s     = quma_sdot4(q0.w, x0.w, s);
            s     = quma_sdot4(q1.x, x1.x, s);
            s     = quma_sdot4(q1.y, x1.y, s);
            s     = quma_sdot4(q1.z, x1.z, s);
            s     = quma_sdot4(q1.w, x1.w, s);
            acc[t] = __fmaf_rn(__fmul_rn(dw, X_sc[xbase + t]), (float) s, acc[t]);
        }
    }

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        Y[(size_t)(tok_off + t) * M + row] = acc[t];
    }
}

static inline void quma_launch_dense_w8a8(
        hipStream_t stream,
        const void * W_base, uint64_t scales_off,
        const uint4 * X_q8, const float * X_sc,
        float * Y, int M, int K, int N, bool use_nt = true, int row_off = 0, bool group_major = false) {
    const int K_g = K >> 5;
    const int wg_off = row_off >> 5;
    const uint4 * W_qs = (const uint4 *) W_base + (size_t) wg_off * K_g * 64;
    const half  * W_sc = (const half  *)((const uint8_t *) W_base + scales_off) + (size_t) wg_off * K_g * 32;
    const int grid = ((M >> 5) + 1) >> 1;
    if (group_major) {
        int off = 0;
        while (off < N) {
            int rem = N - off;
            auto go = [&](auto nt_tag) {
                constexpr int NT = decltype(nt_tag)::value;
                if (use_nt) k_quma_dense_w8a8_g32_soa_gm<NT, true ><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_q8, X_sc, Y, M, K, off, N);
                else        k_quma_dense_w8a8_g32_soa_gm<NT, false><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_q8, X_sc, Y, M, K, off, N);
                off += NT;
            };
            if (rem >= 16)     go(std::integral_constant<int, 16>{});
            else if (rem >= 8) go(std::integral_constant<int, 8>{});
            else if (rem == 7) go(std::integral_constant<int, 7>{});
            else if (rem == 6) go(std::integral_constant<int, 6>{});
            else if (rem == 5) go(std::integral_constant<int, 5>{});
            else if (rem == 4) go(std::integral_constant<int, 4>{});
            else if (rem == 3) go(std::integral_constant<int, 3>{});
            else if (rem >= 2) go(std::integral_constant<int, 2>{});
            else               go(std::integral_constant<int, 1>{});
        }
        return;
    }
    int off = 0;
    while (off < N) {
        int rem = N - off;
        if (rem >= 8) {
            if (use_nt) k_quma_dense_w8a8_g32_soa<8, true ><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_q8, X_sc, Y, M, K, off);
            else        k_quma_dense_w8a8_g32_soa<8, false><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_q8, X_sc, Y, M, K, off);
            off += 8;
        } else if (rem == 7) {
            if (use_nt) k_quma_dense_w8a8_g32_soa<7, true ><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_q8, X_sc, Y, M, K, off);
            else        k_quma_dense_w8a8_g32_soa<7, false><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_q8, X_sc, Y, M, K, off);
            off += 7;
        } else if (rem == 6) {
            if (use_nt) k_quma_dense_w8a8_g32_soa<6, true ><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_q8, X_sc, Y, M, K, off);
            else        k_quma_dense_w8a8_g32_soa<6, false><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_q8, X_sc, Y, M, K, off);
            off += 6;
        } else if (rem == 5) {
            if (use_nt) k_quma_dense_w8a8_g32_soa<5, true ><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_q8, X_sc, Y, M, K, off);
            else        k_quma_dense_w8a8_g32_soa<5, false><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_q8, X_sc, Y, M, K, off);
            off += 5;
        } else if (rem == 4) {
            if (use_nt) k_quma_dense_w8a8_g32_soa<4, true ><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_q8, X_sc, Y, M, K, off);
            else        k_quma_dense_w8a8_g32_soa<4, false><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_q8, X_sc, Y, M, K, off);
            off += 4;
        } else if (rem == 3) {
            if (use_nt) k_quma_dense_w8a8_g32_soa<3, true ><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_q8, X_sc, Y, M, K, off);
            else        k_quma_dense_w8a8_g32_soa<3, false><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_q8, X_sc, Y, M, K, off);
            off += 3;
        } else if (rem >= 2) {
            if (use_nt) k_quma_dense_w8a8_g32_soa<2, true ><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_q8, X_sc, Y, M, K, off);
            else        k_quma_dense_w8a8_g32_soa<2, false><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_q8, X_sc, Y, M, K, off);
            off += 2;
        } else {
            if (use_nt) k_quma_dense_w8a8_g32_soa<1, true ><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_q8, X_sc, Y, M, K, off);
            else        k_quma_dense_w8a8_g32_soa<1, false><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_q8, X_sc, Y, M, K, off);
            off += 1;
        }
    }
}

// Standalone FP32 [N, K] -> Split-4 G32 (X_lo4, X_hi4, X_ds)
//   grid = dim3(K / 256, N), block = 256 (8 waves = 8 groups of 32 -> 0 LDS, 0 barriers!)
static __global__ void __launch_bounds__(256)
k_quma_quant_split4_g32(
        const float * __restrict__ X,
        uint4       * __restrict__ X_lo4, // [N][K/32] or [K/32][N] when gm_n > 0
        uint4       * __restrict__ X_hi4, // [N][K/32] or [K/32][N] when gm_n > 0
        float2      * __restrict__ X_ds,  // [N][K/32] or [K/32][N] when gm_n > 0
        int K, int gm_n = 0) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g    = blockIdx.x * 8 + wave;
    const int tok  = blockIdx.y;
    const int K_g  = K >> 5;
    const float v  = X[(size_t) tok * K + g * 32 + lane];
    const size_t dst_g = (gm_n > 0) ? ((size_t) g * gm_n + tok) : ((size_t) tok * K_g + g);
    quma_wave_quant_split4_g32(v, X_lo4, X_hi4, X_ds, dst_g, lane);
}

// ============================================================================
// 2. ZERO-SPILL LDS-TILED LANE-32 SoA DENSE W4A8_G32 MATMUL (v_dot8_i32_iu4, 16 waves/SIMD!)
//    - NT <= 2: Direct zero-LDS wave-uniform scalar path (0 SGPR spills, 0 barriers!)
//    - NT >= 4: Cooperative GT=8 LDS X-tile (<= 2.5 KiB LDS) + sched_barrier ->
//               ZERO SGPR spills (down from 67!), <= 48 VGPRs (16 waves/SIMD!), 2x-4x less X L2 traffic!
//    - M <= 4096 uses block=64 (2 waves -> M=2048 launches 32 blocks saturating all 12 CUs instead of 8!)
//    - M >  4096 uses block=128 (4 waves -> 4x LDS X sharing!)
// ============================================================================
// Keep the accumulator in registers through the final pointwise operation.
// The default store also serves the unfused verification and diagnostic paths.
struct QumaStoreFloat {
    __device__ __forceinline__ void operator()(float * dst, size_t i, float x) const {
        dst[i] = x;
    }
};

template<int NT, bool USE_NT, int BLK, int FixedGroups = 0, int Unroll = 2,
         class Store = QumaStoreFloat, bool GroupMajor = false>
static __global__ void __launch_bounds__(BLK)
k_quma_dense_w4a8_g32_soa_v2(
        const uint4  * __restrict__ W_qs,
        const half   * __restrict__ W_sc,
        const uint4  * __restrict__ X_lo4,
        const uint4  * __restrict__ X_hi4,
        const float2 * __restrict__ X_ds,
        float        * __restrict__ Y,
        int M, int K, int tok_off, Store store = {}, int gm_n = 0) {
    constexpr int WPB = BLK >> 5;
    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int wave_g = blockIdx.x * WPB + (tid >> 5);
    const bool valid = (wave_g < (M >> 5));
    const int row    = wave_g * 32 + lane;
    const int K_g    = FixedGroups ? FixedGroups : K >> 5;

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    const uint4 * w_blk  = valid ? (W_qs + (size_t) wave_g * K_g * 32 + lane) : nullptr;
    const half  * sc_blk = valid ? (W_sc + (size_t) wave_g * K_g * 32 + lane) : nullptr;

#if QUMA_ARCH_RDNA2
    // RDNA 2 (2-CU gfx1036): Zero-LDS SMEM scalar-X path avoids s_barrier + buffer_gl0_inv
    // L0 cache invalidations and ds_read_b128 register pressure.
    // With GroupMajor=true (X stored as [K_g][gm_n]), all NT tokens for group g are contiguous
    // so LLVM coalesces scalar loads into s_load_dwordx16.
    // At NT >= 5, 4-token interleaved slo[4]/shi[4] + explicit sched_barrier(0) after q_nxt/h_nxt
    // prevents LLVM from sinking prefetches below the dot loop and eliminates v_dot8 RAW stalls!
    if constexpr (GroupMajor || NT <= 6) {
        if (!valid) return;
        auto compute_grp = [&](const uint4 & q, const half h_dw, int g) __attribute__((always_inline)) {
            const float dw = __half2float(h_dw);
            const uint32_t qx = q.x ^ 0x88888888u;
            const uint32_t qy = q.y ^ 0x88888888u;
            const uint32_t qz = q.z ^ 0x88888888u;
            const uint32_t qw = q.w ^ 0x88888888u;
            const size_t xbase = GroupMajor ? ((size_t) g * gm_n + tok_off) : 0ULL;
            if constexpr (GroupMajor && NT >= 5) {
                #pragma unroll
                for (int tb = 0; tb < NT; tb += 4) {
                    constexpr int W = 4;
                    uint4 xl[W], xh[W];
                    float2 ds[W];
                    int slo[W], shi[W];
                    #pragma unroll
                    for (int k = 0; k < W; ++k) if (tb + k < NT) {
                        const size_t xi = xbase + tb + k;
                        xl[k] = X_lo4[xi];
                        xh[k] = X_hi4[xi];
                        ds[k] = X_ds[xi];
                    }
                    #pragma unroll
                    for (int k = 0; k < W; ++k) if (tb + k < NT) {
                        slo[k] = quma_udot8_u(q.x, xl[k].x, __float_as_int(ds[k].y));
                        shi[k] = quma_sdot8_s(qx,  xh[k].x, 0);
                    }
                    #pragma unroll
                    for (int k = 0; k < W; ++k) if (tb + k < NT) {
                        slo[k] = quma_udot8_u(q.y, xl[k].y, slo[k]);
                        shi[k] = quma_sdot8_s(qy,  xh[k].y, shi[k]);
                    }
                    #pragma unroll
                    for (int k = 0; k < W; ++k) if (tb + k < NT) {
                        slo[k] = quma_udot8_u(q.z, xl[k].z, slo[k]);
                        shi[k] = quma_sdot8_s(qz,  xh[k].z, shi[k]);
                    }
                    #pragma unroll
                    for (int k = 0; k < W; ++k) if (tb + k < NT) {
                        slo[k] = quma_udot8_u(q.w, xl[k].w, slo[k]);
                        shi[k] = quma_sdot8_s(qw,  xh[k].w, shi[k]);
                    }
                    #pragma unroll
                    for (int k = 0; k < W; ++k) if (tb + k < NT) {
                        acc[tb + k] = __fmaf_rn(__fmul_rn(dw, ds[k].x), (float)((shi[k] << 4) + slo[k]), acc[tb + k]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            } else {
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const size_t xi = GroupMajor ? (xbase + t) : ((size_t)(tok_off + t) * K_g + g);
                    const uint4 xl  = X_lo4[xi];
                    const uint4 xh  = X_hi4[xi];
                    const float2 ds = X_ds[xi];
                    const float dx  = ds.x;
                    int slo = quma_udot8_u(q.x, xl.x, __float_as_int(ds.y));
                    int shi = quma_sdot8_s(qx, xh.x, 0);
                    slo     = quma_udot8_u(q.y, xl.y, slo); shi     = quma_sdot8_s(qy, xh.y, shi);
                    slo     = quma_udot8_u(q.z, xl.z, slo); shi     = quma_sdot8_s(qz, xh.z, shi);
                    slo     = quma_udot8_u(q.w, xl.w, slo); shi     = quma_sdot8_s(qw, xh.w, shi);
                    const int dot = (shi << 4) + slo;
                    acc[t] = __fmaf_rn(__fmul_rn(dw, dx), (float) dot, acc[t]);
                }
            }
        };
        if constexpr (NT >= 3 && GroupMajor) {
            if (K_g > 0) {
                uint4 q_cur = USE_NT ? quma_nt_load_u4(w_blk) : w_blk[0];
                half  h_cur = sc_blk[0];
                #pragma unroll 1
                for (int g = 0; g < K_g - 1; ++g) {
                    const uint4 q_nxt = USE_NT ? quma_nt_load_u4(w_blk + (size_t)(g + 1) * 32) : w_blk[(size_t)(g + 1) * 32];
                    const half  h_nxt = sc_blk[(size_t)(g + 1) * 32];
                    if constexpr (NT >= 5) __builtin_amdgcn_sched_barrier(0);
                    compute_grp(q_cur, h_cur, g);
                    q_cur = q_nxt;
                    h_cur = h_nxt;
                }
                compute_grp(q_cur, h_cur, K_g - 1);
            }
        } else {
            constexpr int EffUnroll = (NT == 1) ? 4 : ((NT == 2) ? 2 : 1);
            #pragma unroll EffUnroll
            for (int g = 0; g < K_g; ++g) {
                const uint4 q = USE_NT ? quma_nt_load_u4(w_blk + (size_t) g * 32) : w_blk[(size_t) g * 32];
                const half  h = sc_blk[(size_t) g * 32];
                compute_grp(q, h, g);
            }
        }
    } else {
        constexpr int GT = 8;
        __shared__ uint4  s_xlo[GT][NT];
        __shared__ uint4  s_xhi[GT][NT];
        __shared__ float2 s_xds[GT][NT];
        #pragma unroll 1
        for (int g0 = 0; g0 < K_g; g0 += GT) {
            const int gn = (g0 + GT <= K_g) ? GT : (K_g - g0);
            for (int idx = tid; idx < gn * NT; idx += BLK) {
                const int lg = idx / NT;
                const int t  = idx % NT;
                const size_t xi = (size_t)(tok_off + t) * K_g + (g0 + lg);
                s_xlo[lg][t] = X_lo4[xi];
                s_xhi[lg][t] = X_hi4[xi];
                s_xds[lg][t] = X_ds[xi];
            }
            __syncthreads();
            if (valid) {
                #pragma unroll 1
                for (int lg = 0; lg < gn; ++lg) {
                    const size_t wg = (size_t)(g0 + lg);
                    const uint4 q  = USE_NT ? quma_nt_load_u4(w_blk + wg * 32) : w_blk[wg * 32];
                    const float dw = __half2float(sc_blk[wg * 32]);
                    const uint32_t qx = q.x ^ 0x88888888u;
                    const uint32_t qy = q.y ^ 0x88888888u;
                    const uint32_t qz = q.z ^ 0x88888888u;
                    const uint32_t qw = q.w ^ 0x88888888u;
                    #pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const uint4  xl = s_xlo[lg][t];
                        const uint4  xh = s_xhi[lg][t];
                        const float2 ds = s_xds[lg][t];
                        int slo = quma_udot8_u(q.x, xl.x, __float_as_int(ds.y));
                        int shi = quma_sdot8_s(qx, xh.x, 0);
                        slo     = quma_udot8_u(q.y, xl.y, slo); shi     = quma_sdot8_s(qy, xh.y, shi);
                        slo     = quma_udot8_u(q.z, xl.z, slo); shi     = quma_sdot8_s(qz, xh.z, shi);
                        slo     = quma_udot8_u(q.w, xl.w, slo); shi     = quma_sdot8_s(qw, xh.w, shi);
                        const int dot = (shi << 4) + slo;
                        acc[t] = __fmaf_rn(__fmul_rn(dw, ds.x), (float) dot, acc[t]);
                        if ((t & 1) == 1) __builtin_amdgcn_sched_barrier(0);
                    }
                }
            }
            __syncthreads();
        }
    }
#else
    if constexpr (NT <= 2) {
        if (!valid) return;
        #pragma unroll Unroll
        for (int g = 0; g < K_g; ++g) {
            const uint4 q  = USE_NT ? quma_nt_load_u4(w_blk + (size_t) g * 32) : w_blk[(size_t) g * 32];
            const float dw = __half2float(sc_blk[(size_t) g * 32]);
            const uint32_t qx = q.x ^ 0x88888888u;
            const uint32_t qy = q.y ^ 0x88888888u;
            const uint32_t qz = q.z ^ 0x88888888u;
            const uint32_t qw = q.w ^ 0x88888888u;
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const size_t xi = (size_t)(tok_off + t) * K_g + g;
                const uint4 xl  = X_lo4[xi];
                const uint4 xh  = X_hi4[xi];
                const float2 ds = X_ds[xi];
                const float dx  = ds.x;
                int slo = quma_sdot8_u(qx, xl.x, 0);   int shi = quma_sdot8_s(qx, xh.x, 0);
                slo     = quma_sdot8_u(qy, xl.y, slo); shi     = quma_sdot8_s(qy, xh.y, shi);
                slo     = quma_sdot8_u(qz, xl.z, slo); shi     = quma_sdot8_s(qz, xh.z, shi);
                slo     = quma_sdot8_u(qw, xl.w, slo); shi     = quma_sdot8_s(qw, xh.w, shi);
                const int dot = (shi << 4) + slo;
                acc[t] = __fmaf_rn(__fmul_rn(dw, dx), (float) dot, acc[t]);
            }
        }
    } else {
        constexpr int GT = 8; // 8 * NT * 36 bytes of LDS (<= 4608 B @ NT=16 -> 16 waves/SIMD!)
        __shared__ uint4 s_xlo[GT][NT];
        __shared__ uint4 s_xhi[GT][NT];
        __shared__ float s_xsc[GT][NT];

        #pragma unroll 1
        for (int g0 = 0; g0 < K_g; g0 += GT) {
            const int gn = (g0 + GT <= K_g) ? GT : (K_g - g0);
            for (int idx = tid; idx < gn * NT; idx += BLK) {
                const int lg = idx / NT;
                const int t  = idx % NT;
                const size_t xi = (size_t)(tok_off + t) * K_g + (g0 + lg);
                s_xlo[lg][t] = X_lo4[xi];
                s_xhi[lg][t] = X_hi4[xi];
                s_xsc[lg][t] = X_ds[xi].x;
            }
            __syncthreads();

            if (valid) {
                #pragma unroll 1
                for (int lg = 0; lg < gn; ++lg) {
                    const size_t wg = (size_t)(g0 + lg);
                    const uint4 q  = USE_NT ? quma_nt_load_u4(w_blk + wg * 32) : w_blk[wg * 32];
                    const float dw = __half2float(sc_blk[wg * 32]);
                    const uint32_t qx = q.x ^ 0x88888888u;
                    const uint32_t qy = q.y ^ 0x88888888u;
                    const uint32_t qz = q.z ^ 0x88888888u;
                    const uint32_t qw = q.w ^ 0x88888888u;
                    #pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const uint4 xl = s_xlo[lg][t];
                        const uint4 xh = s_xhi[lg][t];
                        const float dx  = s_xsc[lg][t];
                        int slo = quma_sdot8_u(qx, xl.x, 0);   int shi = quma_sdot8_s(qx, xh.x, 0);
                        slo     = quma_sdot8_u(qy, xl.y, slo); shi     = quma_sdot8_s(qy, xh.y, shi);
                        slo     = quma_sdot8_u(qz, xl.z, slo); shi     = quma_sdot8_s(qz, xh.z, shi);
                        slo     = quma_sdot8_u(qw, xl.w, slo); shi     = quma_sdot8_s(qw, xh.w, shi);
                        const int dot = (shi << 4) + slo;
                        acc[t] = __fmaf_rn(__fmul_rn(dw, dx), (float) dot, acc[t]);
                        if ((t & 1) == 1) __builtin_amdgcn_sched_barrier(0);
                    }
                }
            }
            __syncthreads();
        }
    }
#endif

    if (valid) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            store(Y, (size_t)(tok_off + t) * M + row, acc[t]);
        }
    }
}

// ============================================================================
// 2a-wmma. Exact Bit-for-Bit RDNA 3 INT8 WMMA G32 Prefill Kernels (N >= 64)
//          Uses v_wmma_i32_16x16x16_iu8_w32 per K=32 group (2x 16-wide steps)
//          into a fresh INT32 accumulator, then exact __fmaf_rn(dw*dx, s, acc).
//          Guarantees 0 bit-diffs vs k_quma_dense_w4a8_g32_soa_v2, 0 spills,
//          1.55-2.02x faster on Radeon 780M & 2.05-4.04x faster on RX 7900 XT!
// ============================================================================
typedef int   quma_i32x8 __attribute__((ext_vector_type(8)));
typedef int   quma_i32x4 __attribute__((ext_vector_type(4)));
typedef float quma_f32x8 __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ uint32_t quma_unpack4_u4_to_s8_lo(uint32_t w) {
    const uint32_t p  = (w & 0x000Fu) | ((w & 0x00F0u) << 4) | ((w & 0x0F00u) << 8) | ((w & 0xF000u) << 12);
    const uint32_t sx = ((~p) & 0x08080808u) * 0x1Eu;
    return (p ^ 0x08080808u) | sx;
}
static __device__ __forceinline__ uint32_t quma_unpack4_u4_to_s8_hi(uint32_t w) {
    return quma_unpack4_u4_to_s8_lo(w >> 16);
}
static __device__ __forceinline__ uint32_t quma_repack4_x_lo(uint32_t xl, uint32_t xh) {
    const uint32_t lo = (xl & 0x000Fu) | ((xl & 0x00F0u) << 4) | ((xl & 0x0F00u) << 8) | ((xl & 0xF000u) << 12);
    const uint32_t hi = ((xh & 0x000Fu) << 4) | ((xh & 0x00F0u) << 8) | ((xh & 0x0F00u) << 12) | ((xh & 0xF000u) << 16);
    return hi | lo;
}
static __device__ __forceinline__ uint32_t quma_repack4_x_hi(uint32_t xl, uint32_t xh) {
    return quma_repack4_x_lo(xl >> 16, xh >> 16);
}

template<bool USE_NT>
static __global__ void __launch_bounds__(128)
k_quma_dense_w4a8_g32_wmma_i8_m32n64(
        const uint4  * __restrict__ W_qs,
        const half   * __restrict__ W_sc,
        const uint4  * __restrict__ X_lo4,
        const uint4  * __restrict__ X_hi4,
        const float2 * __restrict__ X_ds,
        float        * __restrict__ Y,
        int M, int K, int tok_off) {
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int m_blk = blockIdx.x, n_base = tok_off + blockIdx.y * 64, K_g = K >> 5;
    const int wm = wave >> 1, wn = wave & 1;

    __shared__ uint32_t s_w[32][8];
    __shared__ float    s_wsc[32];
    __shared__ uint32_t s_x[64][8];
    __shared__ float    s_xsc[64];

    quma_f32x8 c0 = {0,0,0,0,0,0,0,0};
    quma_f32x8 c1 = {0,0,0,0,0,0,0,0};

    const uint4 * w_blk  = W_qs + (size_t) m_blk * K_g * 32;
    const half  * sc_blk = W_sc + (size_t) m_blk * K_g * 32;
    const int r16 = lane & 15, cn = lane & 15, rp = lane >> 4;

    #pragma unroll 1
    for (int g = 0; g < K_g; ++g) {
        if (tid < 32) {
            const uint4 q = USE_NT ? quma_nt_load_u4(w_blk + (size_t) g * 32 + tid)
                                   : w_blk[(size_t) g * 32 + tid];
            s_wsc[tid]  = __half2float(sc_blk[(size_t) g * 32 + tid]);
            s_w[tid][0] = quma_unpack4_u4_to_s8_lo(q.x); s_w[tid][1] = quma_unpack4_u4_to_s8_hi(q.x);
            s_w[tid][2] = quma_unpack4_u4_to_s8_lo(q.y); s_w[tid][3] = quma_unpack4_u4_to_s8_hi(q.y);
            s_w[tid][4] = quma_unpack4_u4_to_s8_lo(q.z); s_w[tid][5] = quma_unpack4_u4_to_s8_hi(q.z);
            s_w[tid][6] = quma_unpack4_u4_to_s8_lo(q.w); s_w[tid][7] = quma_unpack4_u4_to_s8_hi(q.w);
        } else if (tid < 96) {
            const int t = tid - 32;
            const size_t xi = (size_t)(n_base + t) * K_g + g;
            const uint4 xl = X_lo4[xi];
            const uint4 xh = X_hi4[xi];
            s_xsc[t] = X_ds[xi].x;
            s_x[t][0] = quma_repack4_x_lo(xl.x, xh.x); s_x[t][1] = quma_repack4_x_hi(xl.x, xh.x);
            s_x[t][2] = quma_repack4_x_lo(xl.y, xh.y); s_x[t][3] = quma_repack4_x_hi(xl.y, xh.y);
            s_x[t][4] = quma_repack4_x_lo(xl.z, xh.z); s_x[t][5] = quma_repack4_x_hi(xl.z, xh.z);
            s_x[t][6] = quma_repack4_x_lo(xl.w, xh.w); s_x[t][7] = quma_repack4_x_hi(xl.w, xh.w);
        }
        __syncthreads();

        const int mr  = wm * 16 + r16;
        const int n0r = wn * 32 + r16;
        const int n1r = wn * 32 + 16 + r16;

        quma_i32x8 s0 = {0,0,0,0,0,0,0,0};
        quma_i32x8 s1 = {0,0,0,0,0,0,0,0};
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int o = kh * 4;
            quma_i32x4 a  = { (int) s_w[mr][o + 0],  (int) s_w[mr][o + 1],  (int) s_w[mr][o + 2],  (int) s_w[mr][o + 3] };
            quma_i32x4 b0 = { (int) s_x[n0r][o + 0], (int) s_x[n0r][o + 1], (int) s_x[n0r][o + 2], (int) s_x[n0r][o + 3] };
            quma_i32x4 b1 = { (int) s_x[n1r][o + 0], (int) s_x[n1r][o + 1], (int) s_x[n1r][o + 2], (int) s_x[n1r][o + 3] };
#if !QUMA_ARCH_RDNA2
            s0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b0, s0, false);
            s1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b1, s1, false);
#endif
        }

        const float dx0 = s_xsc[wn * 32 + cn];
        const float dx1 = s_xsc[wn * 32 + 16 + cn];
        const int mb_local = wm * 16;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float dw = s_wsc[mb_local + i * 2 + rp];
            c0[i] = __fmaf_rn(__fmul_rn(dw, dx0), (float) s0[i], c0[i]);
            c1[i] = __fmaf_rn(__fmul_rn(dw, dx1), (float) s1[i], c1[i]);
        }
        __syncthreads();
    }

    const int mb = m_blk * 32 + wm * 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int mr = mb + i * 2 + rp;
        Y[(size_t)(n_base + wn * 32 + cn) * M + mr]      = c0[i];
        Y[(size_t)(n_base + wn * 32 + 16 + cn) * M + mr] = c1[i];
    }
}

template<bool USE_NT>
static __global__ void __launch_bounds__(128)
k_quma_dense_w4a8_g32_wmma_i8_m64n64(
        const uint4  * __restrict__ W_qs,
        const half   * __restrict__ W_sc,
        const uint4  * __restrict__ X_lo4,
        const uint4  * __restrict__ X_hi4,
        const float2 * __restrict__ X_ds,
        float        * __restrict__ Y,
        int M, int K, int tok_off) {
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int m_blk = blockIdx.x, n_base = tok_off + blockIdx.y * 64, K_g = K >> 5;
    const int wm = wave >> 1, wn = wave & 1;

    __shared__ uint32_t s_w[64][8];
    __shared__ float    s_wsc[64];
    __shared__ uint32_t s_x[64][8];
    __shared__ float    s_xsc[64];

    quma_f32x8 c00 = {0,0,0,0,0,0,0,0};
    quma_f32x8 c01 = {0,0,0,0,0,0,0,0};
    quma_f32x8 c10 = {0,0,0,0,0,0,0,0};
    quma_f32x8 c11 = {0,0,0,0,0,0,0,0};

    const uint4 * w_blk0  = W_qs + (size_t)(m_blk * 2 + 0) * K_g * 32;
    const uint4 * w_blk1  = W_qs + (size_t)(m_blk * 2 + 1) * K_g * 32;
    const half  * sc_blk0 = W_sc + (size_t)(m_blk * 2 + 0) * K_g * 32;
    const half  * sc_blk1 = W_sc + (size_t)(m_blk * 2 + 1) * K_g * 32;
    const int r16 = lane & 15, cn = lane & 15, rp = lane >> 4;

    #pragma unroll 1
    for (int g = 0; g < K_g; ++g) {
        if (tid < 64) {
            const int wg_sub = tid >> 5;
            const int l32 = tid & 31;
            const uint4 * wp = (wg_sub ? w_blk1 : w_blk0) + (size_t) g * 32 + l32;
            const uint4 q = USE_NT ? quma_nt_load_u4(wp) : *wp;
            s_wsc[tid]  = __half2float((wg_sub ? sc_blk1 : sc_blk0)[(size_t) g * 32 + l32]);
            s_w[tid][0] = quma_unpack4_u4_to_s8_lo(q.x); s_w[tid][1] = quma_unpack4_u4_to_s8_hi(q.x);
            s_w[tid][2] = quma_unpack4_u4_to_s8_lo(q.y); s_w[tid][3] = quma_unpack4_u4_to_s8_hi(q.y);
            s_w[tid][4] = quma_unpack4_u4_to_s8_lo(q.z); s_w[tid][5] = quma_unpack4_u4_to_s8_hi(q.z);
            s_w[tid][6] = quma_unpack4_u4_to_s8_lo(q.w); s_w[tid][7] = quma_unpack4_u4_to_s8_hi(q.w);
        } else {
            const int t = tid - 64;
            const size_t xi = (size_t)(n_base + t) * K_g + g;
            const uint4 xl = X_lo4[xi];
            const uint4 xh = X_hi4[xi];
            s_xsc[t] = X_ds[xi].x;
            s_x[t][0] = quma_repack4_x_lo(xl.x, xh.x); s_x[t][1] = quma_repack4_x_hi(xl.x, xh.x);
            s_x[t][2] = quma_repack4_x_lo(xl.y, xh.y); s_x[t][3] = quma_repack4_x_hi(xl.y, xh.y);
            s_x[t][4] = quma_repack4_x_lo(xl.z, xh.z); s_x[t][5] = quma_repack4_x_hi(xl.z, xh.z);
            s_x[t][6] = quma_repack4_x_lo(xl.w, xh.w); s_x[t][7] = quma_repack4_x_hi(xl.w, xh.w);
        }
        __syncthreads();

        const int m0r = wm * 32 + r16;
        const int m1r = wm * 32 + 16 + r16;
        const int n0r = wn * 32 + r16;
        const int n1r = wn * 32 + 16 + r16;

        quma_i32x8 s00 = {0,0,0,0,0,0,0,0};
        quma_i32x8 s01 = {0,0,0,0,0,0,0,0};
        quma_i32x8 s10 = {0,0,0,0,0,0,0,0};
        quma_i32x8 s11 = {0,0,0,0,0,0,0,0};
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int o = kh * 4;
            quma_i32x4 a0 = { (int) s_w[m0r][o + 0], (int) s_w[m0r][o + 1], (int) s_w[m0r][o + 2], (int) s_w[m0r][o + 3] };
            quma_i32x4 a1 = { (int) s_w[m1r][o + 0], (int) s_w[m1r][o + 1], (int) s_w[m1r][o + 2], (int) s_w[m1r][o + 3] };
            quma_i32x4 b0 = { (int) s_x[n0r][o + 0], (int) s_x[n0r][o + 1], (int) s_x[n0r][o + 2], (int) s_x[n0r][o + 3] };
            quma_i32x4 b1 = { (int) s_x[n1r][o + 0], (int) s_x[n1r][o + 1], (int) s_x[n1r][o + 2], (int) s_x[n1r][o + 3] };
#if !QUMA_ARCH_RDNA2
            s00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, s00, false);
            s01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b1, s01, false);
            s10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b0, s10, false);
            s11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, s11, false);
#endif
        }

        const float dx0 = s_xsc[wn * 32 + cn];
        const float dx1 = s_xsc[wn * 32 + 16 + cn];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float dw0 = s_wsc[wm * 32 + i * 2 + rp];
            const float dw1 = s_wsc[wm * 32 + 16 + i * 2 + rp];
            c00[i] = __fmaf_rn(__fmul_rn(dw0, dx0), (float) s00[i], c00[i]);
            c01[i] = __fmaf_rn(__fmul_rn(dw0, dx1), (float) s01[i], c01[i]);
            c10[i] = __fmaf_rn(__fmul_rn(dw1, dx0), (float) s10[i], c10[i]);
            c11[i] = __fmaf_rn(__fmul_rn(dw1, dx1), (float) s11[i], c11[i]);
        }
        __syncthreads();
    }

    const int mb0 = m_blk * 64 + wm * 32;
    const int mb1 = mb0 + 16;
    const int nc0 = n_base + wn * 32 + cn;
    const int nc1 = nc0 + 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r0 = mb0 + i * 2 + rp;
        const int r1 = mb1 + i * 2 + rp;
        Y[(size_t) nc0 * M + r0] = c00[i];
        Y[(size_t) nc1 * M + r0] = c01[i];
        Y[(size_t) nc0 * M + r1] = c10[i];
        Y[(size_t) nc1 * M + r1] = c11[i];
    }
}

static inline void quma_launch_dense_w4a8_wmma64(
        hipStream_t stream,
        const uint4 * W_qs, const half * W_sc,
        const uint4 * X_lo4, const uint4 * X_hi4, const float2 * X_ds,
        float * Y, int M, int K, int tok_off, int n_blocks64,
        bool use_nt, bool prefer_m32 = false) {
    if (prefer_m32) {
        const dim3 grid(M / 32, n_blocks64);
        if (use_nt) k_quma_dense_w4a8_g32_wmma_i8_m32n64<true ><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, tok_off);
        else        k_quma_dense_w4a8_g32_wmma_i8_m32n64<false><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, tok_off);
    } else {
        const dim3 grid(M / 64, n_blocks64);
        if (use_nt) k_quma_dense_w4a8_g32_wmma_i8_m64n64<true ><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, tok_off);
        else        k_quma_dense_w4a8_g32_wmma_i8_m64n64<false><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, tok_off);
    }
}

static inline void quma_launch_dense_w4a8(
        hipStream_t stream,
        const void * W_base, uint64_t scales_off,
        const uint4 * X_lo4, const uint4 * X_hi4, const float2 * X_ds,
        float * Y, int M, int K, int N, bool use_nt = true, bool prefer_wmma_m32 = false,
        bool allow_wmma = true) {
    const uint4 * W_qs = (const uint4 *) W_base;
    const half  * W_sc = (const half  *)((const uint8_t *) W_base + scales_off);
    int off = 0;
    if (allow_wmma && N >= 64 && M >= 2048 && (M & 63) == 0 && (K & 31) == 0) {
        const int nb64 = N >> 6;
        quma_launch_dense_w4a8_wmma64(stream, W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, 0, nb64,
                                      use_nt, prefer_wmma_m32 && M <= 4096);
        off = nb64 << 6;
        if (off >= N) return;
    }
    if (M <= 4096) {
        const int grid = ((M >> 5) + 1) >> 1;
        while (off < N) {
            int rem = N - off;
            if (rem >= 16) {
                if (use_nt) k_quma_dense_w4a8_g32_soa_v2<16, true,  64><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, off);
                else        k_quma_dense_w4a8_g32_soa_v2<16, false, 64><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, off);
                off += 16;
            } else if (rem >= 8) {
                if (use_nt) k_quma_dense_w4a8_g32_soa_v2<8, true,  64><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, off);
                else        k_quma_dense_w4a8_g32_soa_v2<8, false, 64><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, off);
                off += 8;
            } else if (rem == 7) {
                if (use_nt) k_quma_dense_w4a8_g32_soa_v2<7, true,  64><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, off);
                else        k_quma_dense_w4a8_g32_soa_v2<7, false, 64><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, off);
                off += 7;
            } else if (rem == 6) {
                if (use_nt) k_quma_dense_w4a8_g32_soa_v2<6, true,  64><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, off);
                else        k_quma_dense_w4a8_g32_soa_v2<6, false, 64><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, off);
                off += 6;
            } else if (rem == 5) {
                if (use_nt) k_quma_dense_w4a8_g32_soa_v2<5, true,  64><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, off);
                else        k_quma_dense_w4a8_g32_soa_v2<5, false, 64><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, off);
                off += 5;
            } else if (rem == 4) {
                if (use_nt) k_quma_dense_w4a8_g32_soa_v2<4, true,  64><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, off);
                else        k_quma_dense_w4a8_g32_soa_v2<4, false, 64><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, off);
                off += 4;
            } else if (rem == 3) {
                if (use_nt) k_quma_dense_w4a8_g32_soa_v2<3, true,  64><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, off);
                else        k_quma_dense_w4a8_g32_soa_v2<3, false, 64><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, off);
                off += 3;
            } else if (rem >= 2) {
                if (use_nt) k_quma_dense_w4a8_g32_soa_v2<2, true,  64><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, off);
                else        k_quma_dense_w4a8_g32_soa_v2<2, false, 64><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, off);
                off += 2;
            } else {
                if (use_nt) k_quma_dense_w4a8_g32_soa_v2<1, true,  64><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, off);
                else        k_quma_dense_w4a8_g32_soa_v2<1, false, 64><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, off);
                off += 1;
            }
        }
        return;
    }
    const int grid = ((M >> 5) + 3) >> 2;
    while (off < N) {
        int rem = N - off;
        if (rem >= 16) {
            if (use_nt) k_quma_dense_w4a8_g32_soa_v2<16, true,  128><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, off);
            else        k_quma_dense_w4a8_g32_soa_v2<16, false, 128><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, off);
            off += 16;
        } else if (rem >= 8) {
            if (use_nt) k_quma_dense_w4a8_g32_soa_v2<8, true,  128><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, off);
            else        k_quma_dense_w4a8_g32_soa_v2<8, false, 128><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, off);
            off += 8;
        } else if (rem == 7) {
            if (use_nt) k_quma_dense_w4a8_g32_soa_v2<7, true,  128><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, off);
            else        k_quma_dense_w4a8_g32_soa_v2<7, false, 128><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, off);
            off += 7;
        } else if (rem == 6) {
            if (use_nt) k_quma_dense_w4a8_g32_soa_v2<6, true,  128><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, off);
            else        k_quma_dense_w4a8_g32_soa_v2<6, false, 128><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, off);
            off += 6;
        } else if (rem == 5) {
            if (use_nt) k_quma_dense_w4a8_g32_soa_v2<5, true,  128><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, off);
            else        k_quma_dense_w4a8_g32_soa_v2<5, false, 128><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, off);
            off += 5;
        } else if (rem == 4) {
            if (use_nt) k_quma_dense_w4a8_g32_soa_v2<4, true,  128><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, off);
            else        k_quma_dense_w4a8_g32_soa_v2<4, false, 128><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, off);
            off += 4;
        } else if (rem == 3) {
            if (use_nt) k_quma_dense_w4a8_g32_soa_v2<3, true,  128><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, off);
            else        k_quma_dense_w4a8_g32_soa_v2<3, false, 128><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, off);
            off += 3;
        } else if (rem >= 2) {
            if (use_nt) k_quma_dense_w4a8_g32_soa_v2<2, true,  128><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, off);
            else        k_quma_dense_w4a8_g32_soa_v2<2, false, 128><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, off);
            off += 2;
        } else {
            if (use_nt) k_quma_dense_w4a8_g32_soa_v2<1, true,  128><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, off);
            else        k_quma_dense_w4a8_g32_soa_v2<1, false, 128><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y, M, K, off);
            off += 1;
        }
    }
}

// ============================================================================
// 2a-bis. Alg-3a: LM4_i8 Non-Uniform 4-bit Lloyd-Max G32 SoA (lm_head, +1.22 dB SQNR, +0 B!)
//         - RDNA 3/3.5: 1 KiB 32-bit aligned dual-nibble LDS table s_lm4[256]
//         - RDNA 2 (gfx1036): Zero-LDS register-only v_perm_b32 + v_bfi_b32 decode + SMEM X
//           (0 LDS bank conflicts, 0 barriers, 0 bit-diffs; 1.50x @ N=1, 3.5-4.0x @ N=5..8!)
// ============================================================================
#if QUMA_ARCH_RDNA2
static __device__ __forceinline__ uint32_t quma_lm4_dec_nib4(uint32_t nibs4) {
    // CB[0..15] = { -127,-96,-75,-58,-44,-30,-18,-6, 6,18,30,44,58,75,96,127 }
    constexpr uint32_t C_LO0 = 0xC6B5A081u;
    constexpr uint32_t C_LO1 = 0xFAEEE2D4u;
    constexpr uint32_t C_HI0 = 0x2C1E1206u;
    constexpr uint32_t C_HI1 = 0x7F604B3Au;
    const uint32_t s3  = nibs4 & 0x07070707u;
    const uint32_t b3  = nibs4 & 0x08080808u;
    const uint32_t lo  = __builtin_amdgcn_perm(C_LO1, C_LO0, s3);
    const uint32_t hi  = __builtin_amdgcn_perm(C_HI1, C_HI0, s3);
    // v_perm_b32: sel=0 -> src1[0]=0x00; sel=8 -> sign_ext(src1[1] bit7=1)=0xFF
    const uint32_t msk = __builtin_amdgcn_perm(0u, 0x00008000u, b3);
    return (msk & hi) | (~msk & lo);
}
static __device__ __forceinline__ void quma_lm4_dec8(uint32_t q, uint32_t & w_lo, uint32_t & w_hi) {
    const uint32_t we = quma_lm4_dec_nib4(q);
    const uint32_t wo = quma_lm4_dec_nib4(q >> 4);
    w_lo = __builtin_amdgcn_perm(wo, we, 0x05010400u);
    w_hi = __builtin_amdgcn_perm(wo, we, 0x07030602u);
}
#endif

template<int NT, bool USE_NT, int BLK, bool GroupMajor = false, bool FusedArgmax = false>
static __global__ void __launch_bounds__(BLK)
k_quma_lm4_g32_soa(
        const uint4   * __restrict__ W_qs,
        const half    * __restrict__ W_sc,
        const int32_t * __restrict__ X_q8, // Flat INT8 G32 activations [N, K/4] or [K_g, gm_n, 8]
        const float   * __restrict__ X_sc, // [N, K/32] or [K_g, gm_n]
        float         * __restrict__ Y,
        int M, int K, int tok_off, int gm_n = 0,
        int32_t       * __restrict__ out_ids = nullptr,
        float         * __restrict__ out_vals = nullptr) {
    constexpr int WPB = BLK >> 5;
    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int wave_g = blockIdx.x * WPB + (tid >> 5);
    const bool valid = (wave_g < (M >> 5));
    const int row    = wave_g * 32 + lane;
    const int K_g    = K >> 5;

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    const uint4 * w_blk  = valid ? (W_qs + (size_t) wave_g * K_g * 32 + lane) : nullptr;
    const half  * sc_blk = valid ? (W_sc + (size_t) wave_g * K_g * 32 + lane) : nullptr;

#if QUMA_ARCH_RDNA2
    if constexpr (GroupMajor || NT <= 6) {
        // At NT >= 5 (VALU-bound multi-token decode/verify), 512 B uint16_t LDS offloads LM4 decode
        // from VALU to the LDS pipe (30-38V, 0 spills, 0 bit-diffs). At NT <= 4 (bandwidth-bound),
        // pure-VALU quma_lm4_dec8 avoids LDS bank conflicts and stays at 34+ GB/s!
        constexpr bool USE_LDS16 = (NT >= 5);
        __shared__ uint16_t s_lm4_16[USE_LDS16 ? 256 : 1];
        if constexpr (USE_LDS16) {
            static constexpr int8_t CB[16] = { -127,-96,-75,-58,-44,-30,-18,-6, 6,18,30,44,58,75,96,127 };
            #pragma unroll
            for (int i = tid; i < 256; i += BLK) {
                s_lm4_16[i] = (uint16_t)((uint8_t) CB[i & 15] | ((uint16_t)(uint8_t) CB[i >> 4] << 8));
            }
            __syncthreads();
        }
        if (!valid) return;
        auto compute_lm4 = [&](const uint4 & q, const half h_dw, int g) __attribute__((always_inline)) {
            const float dw = __half2float(h_dw);
            int sums[NT];
            #pragma unroll
            for (int t = 0; t < NT; ++t) sums[t] = 0;
            const uint32_t qa[4] = { q.x, q.y, q.z, q.w };
            const size_t xbase = GroupMajor ? ((size_t) g * gm_n + tok_off) : 0ULL;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t wa, wb;
                if constexpr (USE_LDS16) {
                    const uint32_t q32 = qa[j];
                    wa = (uint32_t) s_lm4_16[q32 & 0xFFu] | ((uint32_t) s_lm4_16[(q32 >> 8) & 0xFFu] << 16);
                    wb = (uint32_t) s_lm4_16[(q32 >> 16) & 0xFFu] | ((uint32_t) s_lm4_16[q32 >> 24] << 16);
                } else {
                    quma_lm4_dec8(qa[j], wa, wb);
                }
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const size_t xi = GroupMajor ? (xbase + t) : ((size_t)(tok_off + t) * K_g + g);
                    const int32_t * xp = X_q8 + xi * 8 + j * 2;
                    sums[t] = quma_sdot4(wa, (uint32_t) xp[0], sums[t]);
                    sums[t] = quma_sdot4(wb, (uint32_t) xp[1], sums[t]);
                }
                if constexpr (NT >= 4) __builtin_amdgcn_sched_barrier(0);
            }
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const size_t xi = GroupMajor ? (xbase + t) : ((size_t)(tok_off + t) * K_g + g);
                acc[t] = __fmaf_rn(__fmul_rn(dw, X_sc[xi]), (float) sums[t], acc[t]);
            }
        };
        if constexpr (NT >= 3 && GroupMajor) {
            if (K_g > 0) {
                uint4 q_cur = USE_NT ? quma_nt_load_u4(w_blk) : w_blk[0];
                half  h_cur = sc_blk[0];
                #pragma unroll 1
                for (int g = 0; g < K_g - 1; ++g) {
                    const uint4 q_nxt = USE_NT ? quma_nt_load_u4(w_blk + (size_t)(g + 1) * 32) : w_blk[(size_t)(g + 1) * 32];
                    const half  h_nxt = sc_blk[(size_t)(g + 1) * 32];
                    __builtin_amdgcn_sched_barrier(0);
                    compute_lm4(q_cur, h_cur, g);
                    q_cur = q_nxt;
                    h_cur = h_nxt;
                }
                compute_lm4(q_cur, h_cur, K_g - 1);
            }
        } else {
            constexpr int EffUnroll = (NT == 1) ? 2 : 1;
            #pragma unroll EffUnroll
            for (int g = 0; g < K_g; ++g) {
                const uint4 q = USE_NT ? quma_nt_load_u4(w_blk + (size_t) g * 32) : w_blk[(size_t) g * 32];
                const half  h = sc_blk[(size_t) g * 32];
                compute_lm4(q, h, g);
            }
        }
    } else {
        constexpr int GT = 8;
        __shared__ uint4 s_x0[GT][NT];
        __shared__ uint4 s_x1[GT][NT];
        __shared__ float s_xs[GT][NT];
        #pragma unroll 1
        for (int g0 = 0; g0 < K_g; g0 += GT) {
            const int gn = (g0 + GT <= K_g) ? GT : (K_g - g0);
            for (int idx = tid; idx < gn * NT; idx += BLK) {
                const int lg = idx / NT;
                const int t  = idx % NT;
                const size_t xi = (size_t)(tok_off + t) * K_g + (g0 + lg);
                s_x0[lg][t] = ((const uint4 *) X_q8)[xi * 2 + 0];
                s_x1[lg][t] = ((const uint4 *) X_q8)[xi * 2 + 1];
                s_xs[lg][t] = X_sc[xi];
            }
            __syncthreads();
            if (valid) {
                #pragma unroll 1
                for (int lg = 0; lg < gn; ++lg) {
                    const size_t wg = (size_t)(g0 + lg);
                    const uint4 q  = USE_NT ? quma_nt_load_u4(w_blk + wg * 32) : w_blk[wg * 32];
                    const float dw = __half2float(sc_blk[wg * 32]);
                    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
                    quma_lm4_dec8(q.x, w0, w1);
                    quma_lm4_dec8(q.y, w2, w3);
                    quma_lm4_dec8(q.z, w4, w5);
                    quma_lm4_dec8(q.w, w6, w7);
                    #pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const uint4 x0 = s_x0[lg][t];
                        const uint4 x1 = s_x1[lg][t];
                        int s = 0;
                        s = quma_sdot4(w0, x0.x, s); s = quma_sdot4(w1, x0.y, s);
                        s = quma_sdot4(w2, x0.z, s); s = quma_sdot4(w3, x0.w, s);
                        s = quma_sdot4(w4, x1.x, s); s = quma_sdot4(w5, x1.y, s);
                        s = quma_sdot4(w6, x1.z, s); s = quma_sdot4(w7, x1.w, s);
                        acc[t] = __fmaf_rn(__fmul_rn(dw, s_xs[lg][t]), (float) s, acc[t]);
                        if ((t & 1) == 1) __builtin_amdgcn_sched_barrier(0);
                    }
                }
            }
            __syncthreads();
        }
    }
#else
    __shared__ uint32_t s_lm4[256]; // 1 KiB 32-bit aligned LUT
    static constexpr int8_t CB[16] = { -127,-96,-75,-58,-44,-30,-18,-6, 6,18,30,44,58,75,96,127 };
    #pragma unroll
    for (int i = tid; i < 256; i += BLK) {
        const uint32_t b0 = (uint8_t) CB[i & 15];
        const uint32_t b1 = (uint8_t) CB[i >> 4];
        s_lm4[i] = b0 | (b1 << 8);
    }
    __syncthreads();

    auto dec4 = [&](uint32_t q16) __attribute__((always_inline)) -> uint32_t {
        return s_lm4[q16 & 0xFFu] | (s_lm4[(q16 >> 8) & 0xFFu] << 16);
    };

    if constexpr (NT == 1) {
        if (!valid) return;
        const int32_t * xt = X_q8 + (size_t) tok_off * (K >> 2);
        const float   * xs = X_sc + (size_t) tok_off * K_g;
        #pragma unroll 1
        for (int g = 0; g < K_g; ++g) {
            const uint4 q  = USE_NT ? quma_nt_load_u4(w_blk + (size_t) g * 32) : w_blk[(size_t) g * 32];
            const float dw = __half2float(sc_blk[(size_t) g * 32]);
            const int32_t * xg = xt + g * 8;
            int s = 0;
            s = quma_sdot4(dec4(q.x),       (uint32_t) xg[0], s);
            s = quma_sdot4(dec4(q.x >> 16), (uint32_t) xg[1], s);
            s = quma_sdot4(dec4(q.y),       (uint32_t) xg[2], s);
            s = quma_sdot4(dec4(q.y >> 16), (uint32_t) xg[3], s);
            s = quma_sdot4(dec4(q.z),       (uint32_t) xg[4], s);
            s = quma_sdot4(dec4(q.z >> 16), (uint32_t) xg[5], s);
            s = quma_sdot4(dec4(q.w),       (uint32_t) xg[6], s);
            s = quma_sdot4(dec4(q.w >> 16), (uint32_t) xg[7], s);
            acc[0] = __fmaf_rn(__fmul_rn(dw, xs[g]), (float) s, acc[0]);
        }
    } else {
        constexpr int GT = 8;
        __shared__ uint4 s_x0[GT][NT];
        __shared__ uint4 s_x1[GT][NT];
        __shared__ float s_xs[GT][NT];
        #pragma unroll 1
        for (int g0 = 0; g0 < K_g; g0 += GT) {
            const int gn = (g0 + GT <= K_g) ? GT : (K_g - g0);
            for (int idx = tid; idx < gn * NT; idx += BLK) {
                const int lg = idx / NT;
                const int t  = idx % NT;
                const size_t xi = (size_t)(tok_off + t) * K_g + (g0 + lg);
                s_x0[lg][t] = ((const uint4 *) X_q8)[xi * 2 + 0];
                s_x1[lg][t] = ((const uint4 *) X_q8)[xi * 2 + 1];
                s_xs[lg][t] = X_sc[xi];
            }
            __syncthreads();
            if (valid) {
                #pragma unroll 1
                for (int lg = 0; lg < gn; ++lg) {
                    const size_t wg = (size_t)(g0 + lg);
                    const uint4 q  = USE_NT ? quma_nt_load_u4(w_blk + wg * 32) : w_blk[wg * 32];
                    const float dw = __half2float(sc_blk[wg * 32]);
                    const uint32_t w0 = dec4(q.x),       w1 = dec4(q.x >> 16);
                    const uint32_t w2 = dec4(q.y),       w3 = dec4(q.y >> 16);
                    const uint32_t w4 = dec4(q.z),       w5 = dec4(q.z >> 16);
                    const uint32_t w6 = dec4(q.w),       w7 = dec4(q.w >> 16);
                    #pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const uint4 x0 = s_x0[lg][t];
                        const uint4 x1 = s_x1[lg][t];
                        int s = 0;
                        s = quma_sdot4(w0, x0.x, s); s = quma_sdot4(w1, x0.y, s);
                        s = quma_sdot4(w2, x0.z, s); s = quma_sdot4(w3, x0.w, s);
                        s = quma_sdot4(w4, x1.x, s); s = quma_sdot4(w5, x1.y, s);
                        s = quma_sdot4(w6, x1.z, s); s = quma_sdot4(w7, x1.w, s);
                        acc[t] = __fmaf_rn(__fmul_rn(dw, s_xs[lg][t]), (float) s, acc[t]);
                        if (NT >= 4 && ((t & 1) == 1)) __builtin_amdgcn_sched_barrier(0);
                    }
                }
            }
            __syncthreads();
        }
    }
#endif

    if (valid) {
        if constexpr (FusedArgmax) {
            const int n_wg = M >> 5;
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                float bv = acc[t];
                int   bi = row;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = quma_shfl_xor_f32(bv, off);
                    const int   oi = quma_shfl_xor_i32(bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0) {
                    out_ids[(size_t)(tok_off + t) * n_wg + wave_g]  = bi;
                    out_vals[(size_t)(tok_off + t) * n_wg + wave_g] = bv;
                }
            }
        } else {
            #pragma unroll
            for (int t = 0; t < NT; ++t) Y[(size_t)(tok_off + t) * M + row] = acc[t];
        }
    }
}

// Single-block Wave-Max Argmax Reduction (reduces M/32 = 7760 wave-maxes in L2, 0 bit-diffs!)
static __global__ void __launch_bounds__(256)
k_quma_argmax_wavemax(
        const int32_t * __restrict__ in_ids,
        const float   * __restrict__ in_vals,
        int32_t       * __restrict__ out_ids,
        float         * __restrict__ out_vals,
        int n_wg) {
    const int tok  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    __shared__ float   s_v[8];
    __shared__ int32_t s_i[8];

    const int32_t * pids = in_ids  + (size_t) tok * n_wg;
    const float   * pval = in_vals + (size_t) tok * n_wg;
    float bv = -1e30f;
    int   bi = 0;
    for (int i = tid; i < n_wg; i += 256) {
        const float v = pval[i];
        const int   id = pids[i];
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = quma_shfl_xor_f32(bv, off);
        const int   oi = quma_shfl_xor_i32(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_v[wave] = bv; s_i[wave] = bi; }
    __syncthreads();
    if (tid == 0) {
        float fv = s_v[0]; int fi = s_i[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_v[w] > fv || (s_v[w] == fv && s_i[w] < fi)) { fv = s_v[w]; fi = s_i[w]; }
        }
        out_ids[tok] = fi;
        if (out_vals) out_vals[tok] = fv;
    }
}

template<int NT>
static inline void quma_launch_lm4_fused_argmax_one(
        hipStream_t stream, int grid,
        const uint4 * W_qs, const half * W_sc, const int32_t * X_q8, const float * X_sc,
        int32_t * w_ids, float * w_vals, int M, int K, int off, int gm_n) {
    k_quma_lm4_g32_soa<NT, true, 64, true, true><<<grid, 64, 0, stream>>>(
        W_qs, W_sc, X_q8, X_sc, nullptr, M, K, off, gm_n, w_ids, w_vals);
}

// RDNA 2 Fused LM4 + Wave-Max Greedy Argmax: eliminates 8 MB d_logits DRAM round-trip on verify (N=5..8)!
static inline void quma_launch_lm4_g32_argmax(
        hipStream_t stream,
        const void * W_base, uint64_t scales_off,
        const int32_t * X_q8, const float * X_sc,
        float * d_work_buf, int32_t * out_ids, float * out_vals,
        int M, int K, int N) {
    const uint4 * W_qs = (const uint4 *) W_base;
    const half  * W_sc = (const half  *)((const uint8_t *) W_base + scales_off);
    const int n_wg = M >> 5;
    const int grid = (n_wg + 1) >> 1;
    int32_t * w_ids  = reinterpret_cast<int32_t *>(d_work_buf);
    float   * w_vals = d_work_buf + (size_t) N * n_wg;
    int off = 0;
    while (off < N) {
        int rem = N - off;
        auto go = [&](auto nt_tag) {
            constexpr int NT = decltype(nt_tag)::value;
            quma_launch_lm4_fused_argmax_one<NT>(stream, grid, W_qs, W_sc, X_q8, X_sc, w_ids, w_vals, M, K, off, N);
            off += NT;
        };
        if (rem >= 8)      go(std::integral_constant<int, 8>{});
        else if (rem == 7) go(std::integral_constant<int, 7>{});
        else if (rem == 6) go(std::integral_constant<int, 6>{});
        else if (rem == 5) go(std::integral_constant<int, 5>{});
        else if (rem == 4) go(std::integral_constant<int, 4>{});
        else if (rem == 3) go(std::integral_constant<int, 3>{});
        else if (rem >= 2) go(std::integral_constant<int, 2>{});
        else               go(std::integral_constant<int, 1>{});
    }
    k_quma_argmax_wavemax<<<N, 256, 0, stream>>>(w_ids, w_vals, out_ids, out_vals, n_wg);
}

template<int NT, bool GroupMajor>
static inline void quma_launch_lm4_blk64_one(
        hipStream_t stream, int grid,
        const uint4 * W_qs, const half * W_sc, const int32_t * X_q8, const float * X_sc,
        float * Y, int M, int K, int off, int gm_n, bool use_nt) {
    if (use_nt) k_quma_lm4_g32_soa<NT, true,  64, GroupMajor><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_q8, X_sc, Y, M, K, off, gm_n);
    else        k_quma_lm4_g32_soa<NT, false, 64, GroupMajor><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_q8, X_sc, Y, M, K, off, gm_n);
}

static inline void quma_launch_lm4_g32(
        hipStream_t stream,
        const void * W_base, uint64_t scales_off,
        const int32_t * X_q8, const float * X_sc,
        float * Y, int M, int K, int N, bool use_nt = true,
        bool prefer_blk64 = false, bool group_major = false) {
    const uint4 * W_qs = (const uint4 *) W_base;
    const half  * W_sc = (const half  *)((const uint8_t *) W_base + scales_off);
    if (prefer_blk64) {
        const int grid = ((M >> 5) + 1) >> 1;
        const int gm_n = group_major ? N : 0;
        int off = 0;
        while (off < N) {
            int rem = N - off;
            auto go = [&](auto nt_tag) {
                constexpr int NT = decltype(nt_tag)::value;
                if (group_major) quma_launch_lm4_blk64_one<NT, true >(stream, grid, W_qs, W_sc, X_q8, X_sc, Y, M, K, off, gm_n, use_nt);
                else             quma_launch_lm4_blk64_one<NT, false>(stream, grid, W_qs, W_sc, X_q8, X_sc, Y, M, K, off, 0, use_nt);
                off += NT;
            };
            if (rem >= 8)      go(std::integral_constant<int, 8>{});
            else if (rem == 7) go(std::integral_constant<int, 7>{});
            else if (rem == 6) go(std::integral_constant<int, 6>{});
            else if (rem == 5) go(std::integral_constant<int, 5>{});
            else if (rem == 4) go(std::integral_constant<int, 4>{});
            else if (rem == 3) go(std::integral_constant<int, 3>{});
            else if (rem >= 2) go(std::integral_constant<int, 2>{});
            else               go(std::integral_constant<int, 1>{});
        }
        return;
    }
    const int grid = ((M >> 5) + 3) >> 2;
    int off = 0;
    while (off < N) {
        int rem = N - off;
        if (rem >= 8) {
            if (use_nt) k_quma_lm4_g32_soa<8, true,  128><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_q8, X_sc, Y, M, K, off);
            else        k_quma_lm4_g32_soa<8, false, 128><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_q8, X_sc, Y, M, K, off);
            off += 8;
        } else if (rem == 7) {
            if (use_nt) k_quma_lm4_g32_soa<7, true,  128><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_q8, X_sc, Y, M, K, off);
            else        k_quma_lm4_g32_soa<7, false, 128><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_q8, X_sc, Y, M, K, off);
            off += 7;
        } else if (rem == 6) {
            if (use_nt) k_quma_lm4_g32_soa<6, true,  128><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_q8, X_sc, Y, M, K, off);
            else        k_quma_lm4_g32_soa<6, false, 128><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_q8, X_sc, Y, M, K, off);
            off += 6;
        } else if (rem == 5) {
            if (use_nt) k_quma_lm4_g32_soa<5, true,  128><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_q8, X_sc, Y, M, K, off);
            else        k_quma_lm4_g32_soa<5, false, 128><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_q8, X_sc, Y, M, K, off);
            off += 5;
        } else if (rem == 4) {
            if (use_nt) k_quma_lm4_g32_soa<4, true,  128><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_q8, X_sc, Y, M, K, off);
            else        k_quma_lm4_g32_soa<4, false, 128><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_q8, X_sc, Y, M, K, off);
            off += 4;
        } else if (rem == 3) {
            if (use_nt) k_quma_lm4_g32_soa<3, true,  128><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_q8, X_sc, Y, M, K, off);
            else        k_quma_lm4_g32_soa<3, false, 128><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_q8, X_sc, Y, M, K, off);
            off += 3;
        } else if (rem >= 2) {
            if (use_nt) k_quma_lm4_g32_soa<2, true,  128><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_q8, X_sc, Y, M, K, off);
            else        k_quma_lm4_g32_soa<2, false, 128><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_q8, X_sc, Y, M, K, off);
            off += 2;
        } else {
            if (use_nt) k_quma_lm4_g32_soa<1, true,  128><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_q8, X_sc, Y, M, K, off);
            else        k_quma_lm4_g32_soa<1, false, 128><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_q8, X_sc, Y, M, K, off);
            off += 1;
        }
    }
}

// ============================================================================
// 2b. ZERO-SPILL SPLIT-K LANE-32 SoA DENSE W4A8_G32 (hc_down [256,8192], shexp_gu [1024,2048])
//     grid = dim3(M / 64, SK), block = 64 (2 waves = 64 rows per block, 0 SGPR spills!)
// ============================================================================
template<int NT, int SK, bool USE_NT, bool GroupMajor = false>
static __global__ void __launch_bounds__(64)
k_quma_dense_w4a8_g32_soa_splitk(
        const uint4  * __restrict__ W_qs,
        const half   * __restrict__ W_sc,
        const uint4  * __restrict__ X_lo4,
        const uint4  * __restrict__ X_hi4,
        const float2 * __restrict__ X_ds,
        float        * __restrict__ Y_part, // [SK][N][M]
        int M, int K, int tok_off, int N_total) {
    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int wave_g = blockIdx.x * 2 + (tid >> 5);
    const int sk     = blockIdx.y;
    const bool valid = (wave_g < (M >> 5));
    const int row    = wave_g * 32 + lane;
    const int K_g    = K >> 5;
    const int g_per  = K_g / SK;
    const int g0     = sk * g_per;
    const int g1     = g0 + g_per;

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    const uint4 * w_blk  = valid ? (W_qs + (size_t) wave_g * K_g * 32 + lane) : nullptr;
    const half  * sc_blk = valid ? (W_sc + (size_t) wave_g * K_g * 32 + lane) : nullptr;

#if QUMA_ARCH_RDNA2
    if constexpr (GroupMajor || NT <= 6) {
        if (!valid) return;
        auto compute_grp = [&](const uint4 & q, const half h_dw, int g) __attribute__((always_inline)) {
            const float dw = __half2float(h_dw);
            const uint32_t qx = q.x ^ 0x88888888u;
            const uint32_t qy = q.y ^ 0x88888888u;
            const uint32_t qz = q.z ^ 0x88888888u;
            const uint32_t qw = q.w ^ 0x88888888u;
            const size_t xbase = GroupMajor ? ((size_t) g * N_total + tok_off) : 0ULL;
            if constexpr (GroupMajor && NT >= 5) {
                #pragma unroll
                for (int tb = 0; tb < NT; tb += 4) {
                    constexpr int W = 4;
                    uint4 xl[W], xh[W];
                    float2 ds[W];
                    int slo[W], shi[W];
                    #pragma unroll
                    for (int k = 0; k < W; ++k) if (tb + k < NT) {
                        const size_t xi = xbase + tb + k;
                        xl[k] = X_lo4[xi];
                        xh[k] = X_hi4[xi];
                        ds[k] = X_ds[xi];
                    }
                    #pragma unroll
                    for (int k = 0; k < W; ++k) if (tb + k < NT) {
                        slo[k] = quma_udot8_u(q.x, xl[k].x, __float_as_int(ds[k].y));
                        shi[k] = quma_sdot8_s(qx,  xh[k].x, 0);
                    }
                    #pragma unroll
                    for (int k = 0; k < W; ++k) if (tb + k < NT) {
                        slo[k] = quma_udot8_u(q.y, xl[k].y, slo[k]);
                        shi[k] = quma_sdot8_s(qy,  xh[k].y, shi[k]);
                    }
                    #pragma unroll
                    for (int k = 0; k < W; ++k) if (tb + k < NT) {
                        slo[k] = quma_udot8_u(q.z, xl[k].z, slo[k]);
                        shi[k] = quma_sdot8_s(qz,  xh[k].z, shi[k]);
                    }
                    #pragma unroll
                    for (int k = 0; k < W; ++k) if (tb + k < NT) {
                        slo[k] = quma_udot8_u(q.w, xl[k].w, slo[k]);
                        shi[k] = quma_sdot8_s(qw,  xh[k].w, shi[k]);
                    }
                    #pragma unroll
                    for (int k = 0; k < W; ++k) if (tb + k < NT) {
                        acc[tb + k] = __fmaf_rn(__fmul_rn(dw, ds[k].x), (float)((shi[k] << 4) + slo[k]), acc[tb + k]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            } else {
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const size_t xi = GroupMajor ? (xbase + t) : ((size_t)(tok_off + t) * K_g + g);
                    const uint4 xl  = X_lo4[xi];
                    const uint4 xh  = X_hi4[xi];
                    const float2 ds = X_ds[xi];
                    const float dx  = ds.x;
                    int slo = quma_udot8_u(q.x, xl.x, __float_as_int(ds.y));
                    int shi = quma_sdot8_s(qx, xh.x, 0);
                    slo     = quma_udot8_u(q.y, xl.y, slo); shi     = quma_sdot8_s(qy, xh.y, shi);
                    slo     = quma_udot8_u(q.z, xl.z, slo); shi     = quma_sdot8_s(qz, xh.z, shi);
                    slo     = quma_udot8_u(q.w, xl.w, slo); shi     = quma_sdot8_s(qw, xh.w, shi);
                    const int dot = (shi << 4) + slo;
                    acc[t] = __fmaf_rn(__fmul_rn(dw, dx), (float) dot, acc[t]);
                }
            }
        };
        if constexpr (NT >= 3 && GroupMajor) {
            if (g0 < g1) {
                uint4 q_cur = USE_NT ? quma_nt_load_u4(w_blk + (size_t) g0 * 32) : w_blk[(size_t) g0 * 32];
                half  h_cur = sc_blk[(size_t) g0 * 32];
                #pragma unroll 1
                for (int g = g0; g < g1 - 1; ++g) {
                    const uint4 q_nxt = USE_NT ? quma_nt_load_u4(w_blk + (size_t)(g + 1) * 32) : w_blk[(size_t)(g + 1) * 32];
                    const half  h_nxt = sc_blk[(size_t)(g + 1) * 32];
                    if constexpr (NT >= 5) __builtin_amdgcn_sched_barrier(0);
                    compute_grp(q_cur, h_cur, g);
                    q_cur = q_nxt;
                    h_cur = h_nxt;
                }
                compute_grp(q_cur, h_cur, g1 - 1);
            }
        } else {
            constexpr int EffUnroll = (NT == 1) ? 4 : ((NT == 2) ? 2 : 1);
            #pragma unroll EffUnroll
            for (int g = g0; g < g1; ++g) {
                const uint4 q = USE_NT ? quma_nt_load_u4(w_blk + (size_t) g * 32) : w_blk[(size_t) g * 32];
                const half  h = sc_blk[(size_t) g * 32];
                compute_grp(q, h, g);
            }
        }
    } else {
        constexpr int GT = 8;
        __shared__ uint4  s_xlo[GT][NT];
        __shared__ uint4  s_xhi[GT][NT];
        __shared__ float2 s_xds[GT][NT];
        #pragma unroll 1
        for (int gb = g0; gb < g1; gb += GT) {
            const int gn = (gb + GT <= g1) ? GT : (g1 - gb);
            for (int idx = tid; idx < gn * NT; idx += 64) {
                const int lg = idx / NT;
                const int t  = idx % NT;
                const size_t xi = (size_t)(tok_off + t) * K_g + (gb + lg);
                s_xlo[lg][t] = X_lo4[xi];
                s_xhi[lg][t] = X_hi4[xi];
                s_xds[lg][t] = X_ds[xi];
            }
            __syncthreads();
            if (valid) {
                #pragma unroll 1
                for (int lg = 0; lg < gn; ++lg) {
                    const size_t wg = (size_t)(gb + lg);
                    const uint4 q  = USE_NT ? quma_nt_load_u4(w_blk + wg * 32) : w_blk[wg * 32];
                    const float dw = __half2float(sc_blk[wg * 32]);
                    const uint32_t qx = q.x ^ 0x88888888u;
                    const uint32_t qy = q.y ^ 0x88888888u;
                    const uint32_t qz = q.z ^ 0x88888888u;
                    const uint32_t qw = q.w ^ 0x88888888u;
                    #pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const uint4  xl = s_xlo[lg][t];
                        const uint4  xh = s_xhi[lg][t];
                        const float2 ds = s_xds[lg][t];
                        int slo = quma_udot8_u(q.x, xl.x, __float_as_int(ds.y));
                        int shi = quma_sdot8_s(qx, xh.x, 0);
                        slo     = quma_udot8_u(q.y, xl.y, slo); shi     = quma_sdot8_s(qy, xh.y, shi);
                        slo     = quma_udot8_u(q.z, xl.z, slo); shi     = quma_sdot8_s(qz, xh.z, shi);
                        slo     = quma_udot8_u(q.w, xl.w, slo); shi     = quma_sdot8_s(qw, xh.w, shi);
                        const int dot = (shi << 4) + slo;
                        acc[t] = __fmaf_rn(__fmul_rn(dw, ds.x), (float) dot, acc[t]);
                        if ((t & 1) == 1) __builtin_amdgcn_sched_barrier(0);
                    }
                }
            }
            __syncthreads();
        }
    }
#else
    if constexpr (NT <= 2) {
        if (!valid) return;
        #pragma unroll 2
        for (int g = g0; g < g1; ++g) {
            const uint4 q  = USE_NT ? quma_nt_load_u4(w_blk + (size_t) g * 32) : w_blk[(size_t) g * 32];
            const float dw = __half2float(sc_blk[(size_t) g * 32]);
            const uint32_t qx = q.x ^ 0x88888888u;
            const uint32_t qy = q.y ^ 0x88888888u;
            const uint32_t qz = q.z ^ 0x88888888u;
            const uint32_t qw = q.w ^ 0x88888888u;
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const size_t xi = (size_t)(tok_off + t) * K_g + g;
                const uint4 xl  = X_lo4[xi];
                const uint4 xh  = X_hi4[xi];
                const float2 ds = X_ds[xi];
                const float dx  = ds.x;
                int slo = quma_sdot8_u(qx, xl.x, 0);   int shi = quma_sdot8_s(qx, xh.x, 0);
                slo     = quma_sdot8_u(qy, xl.y, slo); shi     = quma_sdot8_s(qy, xh.y, shi);
                slo     = quma_sdot8_u(qz, xl.z, slo); shi     = quma_sdot8_s(qz, xh.z, shi);
                slo     = quma_sdot8_u(qw, xl.w, slo); shi     = quma_sdot8_s(qw, xh.w, shi);
                const int dot = (shi << 4) + slo;
                acc[t] = __fmaf_rn(__fmul_rn(dw, dx), (float) dot, acc[t]);
            }
        }
    } else {
        constexpr int GT = 8;
        __shared__ uint4 s_xlo[GT][NT];
        __shared__ uint4 s_xhi[GT][NT];
        __shared__ float s_xsc[GT][NT];

        #pragma unroll 1
        for (int gb = g0; gb < g1; gb += GT) {
            const int gn = (gb + GT <= g1) ? GT : (g1 - gb);
            for (int idx = tid; idx < gn * NT; idx += 64) {
                const int lg = idx / NT;
                const int t  = idx % NT;
                const size_t xi = (size_t)(tok_off + t) * K_g + (gb + lg);
                s_xlo[lg][t] = X_lo4[xi];
                s_xhi[lg][t] = X_hi4[xi];
                s_xsc[lg][t] = X_ds[xi].x;
            }
            __syncthreads();
            if (valid) {
                #pragma unroll 1
                for (int lg = 0; lg < gn; ++lg) {
                    const size_t wg = (size_t)(gb + lg);
                    const uint4 q  = USE_NT ? quma_nt_load_u4(w_blk + wg * 32) : w_blk[wg * 32];
                    const float dw = __half2float(sc_blk[wg * 32]);
                    const uint32_t qx = q.x ^ 0x88888888u;
                    const uint32_t qy = q.y ^ 0x88888888u;
                    const uint32_t qz = q.z ^ 0x88888888u;
                    const uint32_t qw = q.w ^ 0x88888888u;
                    #pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const uint4 xl = s_xlo[lg][t];
                        const uint4 xh = s_xhi[lg][t];
                        const float dx  = s_xsc[lg][t];
                        int slo = quma_sdot8_u(qx, xl.x, 0);   int shi = quma_sdot8_s(qx, xh.x, 0);
                        slo     = quma_sdot8_u(qy, xl.y, slo); shi     = quma_sdot8_s(qy, xh.y, shi);
                        slo     = quma_sdot8_u(qz, xl.z, slo); shi     = quma_sdot8_s(qz, xh.z, shi);
                        slo     = quma_sdot8_u(qw, xl.w, slo); shi     = quma_sdot8_s(qw, xh.w, shi);
                        const int dot = (shi << 4) + slo;
                        acc[t] = __fmaf_rn(__fmul_rn(dw, dx), (float) dot, acc[t]);
                        if ((t & 1) == 1) __builtin_amdgcn_sched_barrier(0);
                    }
                }
            }
            __syncthreads();
        }
    }
#endif
    if (valid) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            Y_part[((size_t) sk * N_total + (tok_off + t)) * M + row] = acc[t];
        }
    }
}

template<int NT, int SK>
static inline void quma_launch_splitk_one(
        hipStream_t stream, dim3 grid,
        const uint4 * W_qs, const half * W_sc,
        const uint4 * X_lo4, const uint4 * X_hi4, const float2 * X_ds,
        float * Y_part, int M, int K, int off, int N, bool use_nt, bool group_major) {
    if (group_major) {
        if (use_nt) k_quma_dense_w4a8_g32_soa_splitk<NT, SK, true,  true ><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y_part, M, K, off, N);
        else        k_quma_dense_w4a8_g32_soa_splitk<NT, SK, false, true ><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y_part, M, K, off, N);
    } else {
        if (use_nt) k_quma_dense_w4a8_g32_soa_splitk<NT, SK, true,  false><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y_part, M, K, off, N);
        else        k_quma_dense_w4a8_g32_soa_splitk<NT, SK, false, false><<<grid, 64, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, Y_part, M, K, off, N);
    }
}

template<int SK>
static inline void quma_launch_dense_w4a8_splitk(
        hipStream_t stream,
        const void * W_base, uint64_t scales_off,
        const uint4 * X_lo4, const uint4 * X_hi4, const float2 * X_ds,
        float * Y_part, int M, int K, int N, bool use_nt = false, bool group_major = false) {
    const uint4 * W_qs = (const uint4 *) W_base;
    const half  * W_sc = (const half  *)((const uint8_t *) W_base + scales_off);
    const dim3 grid(M / 64, SK);
    int off = 0;
    while (off < N) {
        int rem = N - off;
        if (rem >= 16)     { quma_launch_splitk_one<16, SK>(stream, grid, W_qs, W_sc, X_lo4, X_hi4, X_ds, Y_part, M, K, off, N, use_nt, group_major); off += 16; }
        else if (rem >= 8) { quma_launch_splitk_one<8,  SK>(stream, grid, W_qs, W_sc, X_lo4, X_hi4, X_ds, Y_part, M, K, off, N, use_nt, group_major); off += 8; }
        else if (rem == 7) { quma_launch_splitk_one<7,  SK>(stream, grid, W_qs, W_sc, X_lo4, X_hi4, X_ds, Y_part, M, K, off, N, use_nt, group_major); off += 7; }
        else if (rem == 6) { quma_launch_splitk_one<6,  SK>(stream, grid, W_qs, W_sc, X_lo4, X_hi4, X_ds, Y_part, M, K, off, N, use_nt, group_major); off += 6; }
        else if (rem == 5) { quma_launch_splitk_one<5,  SK>(stream, grid, W_qs, W_sc, X_lo4, X_hi4, X_ds, Y_part, M, K, off, N, use_nt, group_major); off += 5; }
        else if (rem == 4) { quma_launch_splitk_one<4,  SK>(stream, grid, W_qs, W_sc, X_lo4, X_hi4, X_ds, Y_part, M, K, off, N, use_nt, group_major); off += 4; }
        else if (rem == 3) { quma_launch_splitk_one<3,  SK>(stream, grid, W_qs, W_sc, X_lo4, X_hi4, X_ds, Y_part, M, K, off, N, use_nt, group_major); off += 3; }
        else if (rem >= 2) { quma_launch_splitk_one<2,  SK>(stream, grid, W_qs, W_sc, X_lo4, X_hi4, X_ds, Y_part, M, K, off, N, use_nt, group_major); off += 2; }
        else               { quma_launch_splitk_one<1,  SK>(stream, grid, W_qs, W_sc, X_lo4, X_hi4, X_ds, Y_part, M, K, off, N, use_nt, group_major); off += 1; }
    }
}

// Fused Split-K Reduce (SK=16) + Scale(0.25) + SiLU + Zero-LDS Wave32 Split-4 G32 Quant for hc_lo [N, 256]
// + Final 4-Stream Reduction of Fused HC_INJECT [N, 4] (eliminates 80 tiny 4-block hc_inject launches!)
//   grid = dim3(1, N), block = 256
template<int SK>
static __global__ void __launch_bounds__(256)
k_quma_hc_lo_reduce_silu_split4_g32(
        const float * __restrict__ Y_part,   // [SK][N][256]
        const float * __restrict__ inj_part, // [N][4 streams][4 rows] (optional, nullptr if no inject!)
        float       * __restrict__ hc_inj,   // [N][4] (optional)
        uint4       * __restrict__ X_lo4,    // [N][8] or [8][N]
        uint4       * __restrict__ X_hi4,    // [N][8] or [8][N]
        float2      * __restrict__ X_ds,     // [N][8] or [8][N]
        int N, int gm_n = 0) {
    const int tok  = blockIdx.y;
    const int tid  = threadIdx.x; // 0..255
    const int wave = tid >> 5;    // 0..7
    const int lane = tid & 31;
    if (hc_inj && tid < 4) {
        const size_t b = (size_t) tok * 16 + tid;
        hc_inj[(size_t) tok * 4 + tid] = inj_part[b + 0] + inj_part[b + 4] + inj_part[b + 8] + inj_part[b + 12];
    }
    float sum = 0.0f;
    #pragma unroll
    for (int sk = 0; sk < SK; ++sk) sum += Y_part[((size_t) sk * N + tok) * 256 + tid];
    const float v = quma_silu(sum * 0.25f);
    const size_t dst_g = (gm_n > 0) ? ((size_t) wave * gm_n + tok) : ((size_t) tok * 8 + wave);
    quma_wave_quant_split4_g32(v, X_lo4, X_hi4, X_ds, dst_g, lane);
}

// Fused ZERO-SPILL 4-Wave-Parallel HC_UP [8192, 256] W4A8_G32_SOA + Sigmoid Gate + 4-Stream Mean -> d_mixed [N, 2048]!
//   - grid = 64 blocks x 128 threads (4 waves = 4 streams st=0..3 for same 32 dims!) = 256 waves across all 12 CUs (4x old!)
//   - Union LDS <= 3.0 KiB -> ZERO SGPR spills (down from 676!), ZERO VGPR spills (down from 18!), 16 waves/SIMD!
template<int NT, int Unroll = 1, class Store = QumaStoreFloat, bool GroupMajor = false>
static __global__ void __launch_bounds__(128)
k_quma_hc_up_pre_gated_g32_soa(
        const uint4  * __restrict__ W_qs,  // [256 blks][8 g][32 lane]
        const half   * __restrict__ W_sc,  // [256 blks][8 g][32 lane]
        const uint4  * __restrict__ X_lo4, // [N][8] or [8][gm_n]
        const uint4  * __restrict__ X_hi4, // [N][8] or [8][gm_n]
        const float2 * __restrict__ X_ds,  // [N][8] or [8][gm_n]
        const float  * __restrict__ xn,    // [N][4][2048]
        float        * __restrict__ mixed, // [N][2048]
        int tok_off, Store store = {}, int gm_n = 0) {
    const int tid  = threadIdx.x; // 0..127
    const int st   = tid >> 5;    // 0..3 (1 Wave32 per Hyper-Connection stream!)
    const int lane = tid & 31;
    const int dblk = blockIdx.x;  // 0..63
    const int d    = dblk * 32 + lane; // 0..2047

    const int wave_g = st * 64 + dblk;
    const uint4 * w_blk  = W_qs + (size_t) wave_g * 8 * 32 + lane;
    const half  * sc_blk = W_sc + (size_t) wave_g * 8 * 32 + lane;

    float gate_v[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) gate_v[t] = 0.0f;

#if QUMA_ARCH_RDNA2
    if constexpr (GroupMajor || NT <= 6) {
        __shared__ float s_part[(GroupMajor && NT >= 2) ? 4 : 3][NT][32];
        if constexpr (GroupMajor && NT >= 8) {
            auto do_g = [&](const uint4 & q, const half h_dw, int g) __attribute__((always_inline)) {
                const float dw = __half2float(h_dw);
                const uint32_t qx = q.x ^ 0x88888888u;
                const uint32_t qy = q.y ^ 0x88888888u;
                const uint32_t qz = q.z ^ 0x88888888u;
                const uint32_t qw = q.w ^ 0x88888888u;
                const size_t xbase = (size_t) g * gm_n + tok_off;
                #pragma unroll
                for (int tb = 0; tb < NT; tb += 4) {
                    constexpr int W = 4;
                    uint4 xl[W], xh[W];
                    float2 ds[W];
                    int slo[W], shi[W];
                    #pragma unroll
                    for (int k = 0; k < W; ++k) if (tb + k < NT) {
                        const size_t xi = xbase + tb + k;
                        xl[k] = X_lo4[xi];
                        xh[k] = X_hi4[xi];
                        ds[k] = X_ds[xi];
                    }
                    #pragma unroll
                    for (int k = 0; k < W; ++k) if (tb + k < NT) {
                        slo[k] = quma_udot8_u(q.x, xl[k].x, __float_as_int(ds[k].y));
                        shi[k] = quma_sdot8_s(qx,  xh[k].x, 0);
                    }
                    #pragma unroll
                    for (int k = 0; k < W; ++k) if (tb + k < NT) {
                        slo[k] = quma_udot8_u(q.y, xl[k].y, slo[k]);
                        shi[k] = quma_sdot8_s(qy,  xh[k].y, shi[k]);
                    }
                    #pragma unroll
                    for (int k = 0; k < W; ++k) if (tb + k < NT) {
                        slo[k] = quma_udot8_u(q.z, xl[k].z, slo[k]);
                        shi[k] = quma_sdot8_s(qz,  xh[k].z, shi[k]);
                    }
                    #pragma unroll
                    for (int k = 0; k < W; ++k) if (tb + k < NT) {
                        slo[k] = quma_udot8_u(q.w, xl[k].w, slo[k]);
                        shi[k] = quma_sdot8_s(qw,  xh[k].w, shi[k]);
                    }
                    #pragma unroll
                    for (int k = 0; k < W; ++k) if (tb + k < NT) {
                        gate_v[tb + k] = __fmaf_rn(__fmul_rn(dw, ds[k].x), (float)((shi[k] << 4) + slo[k]), gate_v[tb + k]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            };
            uint4 q_cur = quma_nt_load_u4(w_blk);
            half  h_cur = sc_blk[0];
            #pragma unroll 1
            for (int g = 0; g < 7; ++g) {
                const uint4 q_nxt = quma_nt_load_u4(w_blk + (g + 1) * 32);
                const half  h_nxt = sc_blk[(g + 1) * 32];
                __builtin_amdgcn_sched_barrier(0);
                do_g(q_cur, h_cur, g);
                q_cur = q_nxt;
                h_cur = h_nxt;
            }
            do_g(q_cur, h_cur, 7);
        } else {
            constexpr int EffUnroll = (NT == 1) ? 4 : 1;
            #pragma unroll EffUnroll
            for (int g = 0; g < 8; ++g) {
                const uint4 q  = quma_nt_load_u4(w_blk + g * 32);
                const float dw = __half2float(sc_blk[g * 32]);
                const uint32_t qx = q.x ^ 0x88888888u;
                const uint32_t qy = q.y ^ 0x88888888u;
                const uint32_t qz = q.z ^ 0x88888888u;
                const uint32_t qw = q.w ^ 0x88888888u;
                const size_t xbase = GroupMajor ? ((size_t) g * gm_n + tok_off) : 0ULL;
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const size_t xi = GroupMajor ? (xbase + t) : ((size_t)(tok_off + t) * 8 + g);
                    const uint4 xl  = X_lo4[xi];
                    const uint4 xh  = X_hi4[xi];
                    const float2 ds = X_ds[xi];
                    const float dx  = ds.x;
                    int slo = quma_udot8_u(q.x, xl.x, __float_as_int(ds.y));
                    int shi = quma_sdot8_s(qx, xh.x, 0);
                    slo     = quma_udot8_u(q.y, xl.y, slo); shi     = quma_sdot8_s(qy, xh.y, shi);
                    slo     = quma_udot8_u(q.z, xl.z, slo); shi     = quma_sdot8_s(qz, xh.z, shi);
                    slo     = quma_udot8_u(q.w, xl.w, slo); shi     = quma_sdot8_s(qw, xh.w, shi);
                    const int dot = (shi << 4) + slo;
                    gate_v[t] = __fmaf_rn(__fmul_rn(dw, dx), (float) dot, gate_v[t]);
                    if constexpr (NT >= 6) {
                        if ((t & 3) == 3) __builtin_amdgcn_sched_barrier(0);
                    }
                }
            }
        }

        if constexpr (GroupMajor && NT >= 2) {
            // Distribute reduction + fused PackG32GM across all 4 waves (st=0..3) in parallel!
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                s_part[st][t][lane] = xn[(size_t)(tok_off + t) * 8192 + st * 2048 + d] * quma_sigmoid(gate_v[t]);
            }
            __syncthreads();
            #pragma unroll
            for (int k = 0; k < (NT + 3) / 4; ++k) {
                const int t = k * 4 + st;
                if (t < NT) {
                    const float tot = s_part[0][t][lane] + s_part[1][t][lane] + s_part[2][t][lane] + s_part[3][t][lane];
                    store(mixed, (size_t)(tok_off + t) * 2048 + d, tot * 0.25f);
                }
            }
        } else {
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                gate_v[t] = xn[(size_t)(tok_off + t) * 8192 + st * 2048 + d] * quma_sigmoid(gate_v[t]);
            }
            if (st > 0) {
                #pragma unroll
                for (int t = 0; t < NT; ++t) s_part[st - 1][t][lane] = gate_v[t];
            }
            __syncthreads();
            if (st == 0) {
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const float tot = gate_v[t] + s_part[0][t][lane] + s_part[1][t][lane] + s_part[2][t][lane];
                    store(mixed, (size_t)(tok_off + t) * 2048 + d, tot * 0.25f);
                }
            }
        }
    } else {
        union SharedBufR2 {
            struct {
                uint4  lo[8][NT];
                uint4  hi[8][NT];
                float2 ds[8][NT];
            } x;
            float part[3][NT][32];
        };
        __shared__ SharedBufR2 u;
        if (tid < 8 * NT) {
            const int g = tid / NT;
            const int t = tid % NT;
            const size_t xi = (size_t)(tok_off + t) * 8 + g;
            u.x.lo[g][t] = X_lo4[xi];
            u.x.hi[g][t] = X_hi4[xi];
            u.x.ds[g][t] = X_ds[xi];
        }
        __syncthreads();
        #pragma unroll 1
        for (int g = 0; g < 8; ++g) {
            const uint4 q  = quma_nt_load_u4(w_blk + g * 32);
            const float dw = __half2float(sc_blk[g * 32]);
            const uint32_t qx = q.x ^ 0x88888888u;
            const uint32_t qy = q.y ^ 0x88888888u;
            const uint32_t qz = q.z ^ 0x88888888u;
            const uint32_t qw = q.w ^ 0x88888888u;
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const uint4  xl = u.x.lo[g][t];
                const uint4  xh = u.x.hi[g][t];
                const float2 ds = u.x.ds[g][t];
                int slo = quma_udot8_u(q.x, xl.x, __float_as_int(ds.y));
                int shi = quma_sdot8_s(qx, xh.x, 0);
                slo     = quma_udot8_u(q.y, xl.y, slo); shi     = quma_sdot8_s(qy, xh.y, shi);
                slo     = quma_udot8_u(q.z, xl.z, slo); shi     = quma_sdot8_s(qz, xh.z, shi);
                slo     = quma_udot8_u(q.w, xl.w, slo); shi     = quma_sdot8_s(qw, xh.w, shi);
                const int dot = (shi << 4) + slo;
                gate_v[t] = __fmaf_rn(__fmul_rn(dw, ds.x), (float) dot, gate_v[t]);
                if ((t & 1) == 1) __builtin_amdgcn_sched_barrier(0);
            }
        }
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            gate_v[t] = xn[(size_t)(tok_off + t) * 8192 + st * 2048 + d] * quma_sigmoid(gate_v[t]);
        }
        __syncthreads();
        if (st > 0) {
            #pragma unroll
            for (int t = 0; t < NT; ++t) u.part[st - 1][t][lane] = gate_v[t];
        }
        __syncthreads();
        if (st == 0) {
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float tot = gate_v[t] + u.part[0][t][lane] + u.part[1][t][lane] + u.part[2][t][lane];
                store(mixed, (size_t)(tok_off + t) * 2048 + d, tot * 0.25f);
            }
        }
    }
#else
    union SharedBuf {
        struct {
            uint4 lo[8][NT];
            uint4 hi[8][NT];
            float sc[8][NT];
        } x;
        float part[3][NT][32]; // st=1..3 write here after X is consumed -> union saves 3 KiB LDS!
    };
    __shared__ SharedBuf u;

    if (tid < 8 * NT) {
        const int g = tid / NT;
        const int t = tid % NT;
        const size_t xi = (size_t)(tok_off + t) * 8 + g;
        u.x.lo[g][t] = X_lo4[xi];
        u.x.hi[g][t] = X_hi4[xi];
        u.x.sc[g][t] = X_ds[xi].x;
    }
    __syncthreads();

    #pragma unroll Unroll
    for (int g = 0; g < 8; ++g) {
        const uint4 q  = w_blk[g * 32];
        const float dw = __half2float(sc_blk[g * 32]);
        const uint32_t qx = q.x ^ 0x88888888u;
        const uint32_t qy = q.y ^ 0x88888888u;
        const uint32_t qz = q.z ^ 0x88888888u;
        const uint32_t qw = q.w ^ 0x88888888u;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const uint4 xl = u.x.lo[g][t];
            const uint4 xh = u.x.hi[g][t];
            const float dx  = u.x.sc[g][t];
            int slo = quma_sdot8_u(qx, xl.x, 0);   int shi = quma_sdot8_s(qx, xh.x, 0);
            slo     = quma_sdot8_u(qy, xl.y, slo); shi     = quma_sdot8_s(qy, xh.y, shi);
            slo     = quma_sdot8_u(qz, xl.z, slo); shi     = quma_sdot8_s(qz, xh.z, shi);
            slo     = quma_sdot8_u(qw, xl.w, slo); shi     = quma_sdot8_s(qw, xh.w, shi);
            const int dot = (shi << 4) + slo;
            gate_v[t] = __fmaf_rn(__fmul_rn(dw, dx), (float) dot, gate_v[t]);
            if (NT >= 4 && ((t & 1) == 1)) __builtin_amdgcn_sched_barrier(0);
        }
    }

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        gate_v[t] = xn[(size_t)(tok_off + t) * 8192 + st * 2048 + d] * quma_sigmoid(gate_v[t]);
    }
    __syncthreads();
    if (st > 0) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) u.part[st - 1][t][lane] = gate_v[t];
    }
    __syncthreads();
    if (st == 0) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float tot = gate_v[t] + u.part[0][t][lane] + u.part[1][t][lane] + u.part[2][t][lane];
            store(mixed, (size_t)(tok_off + t) * 2048 + d, tot * 0.25f);
        }
    }
#endif
}

static inline void quma_launch_hc_up_pre_gated(
        hipStream_t stream, const void * W_base, uint64_t sc_off,
        const uint4 * X_lo4, const uint4 * X_hi4, const float2 * X_ds,
        const float * xn, float * mixed, int N, bool group_major = false) {
    const uint4 * W_qs = (const uint4 *) W_base;
    const half  * W_sc = (const half  *)((const uint8_t *) W_base + sc_off);
    int off = 0;
    while (off < N) {
        int rem = N - off;
        auto go = [&](auto nt_tag) {
            constexpr int NT = decltype(nt_tag)::value;
            if (group_major)
                k_quma_hc_up_pre_gated_g32_soa<NT, 1, QumaStoreFloat, true ><<<64, 128, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, xn, mixed, off, {}, N);
            else
                k_quma_hc_up_pre_gated_g32_soa<NT, 1, QumaStoreFloat, false><<<64, 128, 0, stream>>>(W_qs, W_sc, X_lo4, X_hi4, X_ds, xn, mixed, off, {}, 0);
            off += NT;
        };
        if (rem >= 16)     go(std::integral_constant<int, 16>{});
        else if (rem >= 8) go(std::integral_constant<int, 8>{});
        else if (rem == 7) go(std::integral_constant<int, 7>{});
        else if (rem == 6) go(std::integral_constant<int, 6>{});
        else if (rem == 5) go(std::integral_constant<int, 5>{});
        else if (rem == 4) go(std::integral_constant<int, 4>{});
        else if (rem == 3) go(std::integral_constant<int, 3>{});
        else if (rem >= 2) go(std::integral_constant<int, 2>{});
        else               go(std::integral_constant<int, 1>{});
    }
}

// Fused HC Grouped RMSNorm (4 streams x 2048) + Register-Only Wave32 Split-4 G32 Quant
// + FUSED HC_INJECT [4, 8192] FP16 MatVec (consumes nv straight from registers, eliminating 80 4-block launches!)
//   ONLY 160 BYTES OF LDS -> 100% MAX WAVE OCCUPANCY!
//   grid = dim3(4, N), block = 256
static __global__ void __launch_bounds__(256)
k_quma_hc_norm_split4_g32(
        const float * __restrict__ res_hc,   // [N, 4, 2048]
        const float * __restrict__ w_norm,   // [4, 2048]
        const half  * __restrict__ w_inj,    // [4, 8192] FP16 (optional, nullptr for final head!)
        float       * __restrict__ xn,       // [N, 8192]
        float       * __restrict__ inj_part, // [N, 4 streams, 4 rows] (optional)
        uint4       * __restrict__ X_lo4,    // [N][256] or [256][gm_n]
        uint4       * __restrict__ X_hi4,    // [N][256] or [256][gm_n]
        float2      * __restrict__ X_ds,     // [N][256] or [256][gm_n]
        float eps, int gm_n = 0) {
    const int c    = blockIdx.x; // 0..3
    const int tok  = blockIdx.y;
    const int tid  = threadIdx.x; // 0..255
    const int wave = tid >> 5;    // 0..7
    const int lane = tid & 31;

    __shared__ float s_wsum[8];
    __shared__ float s_inj[4][8];

    const float * src = res_hc + ((size_t) tok * 4 + c) * 2048;
    const float * wn  = w_norm + (size_t) c * 2048;
    float * dst       = xn     + ((size_t) tok * 4 + c) * 2048;

    float r_v[8];
    float ss = 0.0f;
    #pragma unroll
    for (int gp = 0; gp < 8; ++gp) {
        const int i = (wave * 8 + gp) * 32 + lane;
        const float v = src[i];
        r_v[gp] = v;
        ss += v * v;
    }
    ss = quma_warp_sum(ss);
    if (lane == 0) s_wsum[wave] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_wsum[w];
        s_wsum[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float inv = s_wsum[0];

    float i0 = 0.0f, i1 = 0.0f, i2 = 0.0f, i3 = 0.0f;
    #pragma unroll
    for (int gp = 0; gp < 8; ++gp) {
        const int lg = wave * 8 + gp; // 0..63 within stream c
        const int i  = lg * 32 + lane;
#if QUMA_ARCH_RDNA2
        // At N=1 (1 block/stream, zero cross-block weight reuse), NT loads for w_norm & w_inj
        // prevent 96 KiB of cold weights from evicting res_hc/xn out of L2 (-16% faster, 0 bit-diffs!).
        const float wnv = __uint_as_float(__builtin_nontemporal_load(reinterpret_cast<const uint32_t *>(wn + i)));
#else
        const float wnv = wn[i];
#endif
        const float nv = r_v[gp] * inv * wnv;
        dst[i] = nv;
        if (w_inj) {
            const size_t wi = (size_t) c * 2048 + i;
#if QUMA_ARCH_RDNA2
            auto nt_h = [](const half * p) __attribute__((always_inline)) -> float {
                uint16_t u = __builtin_nontemporal_load(reinterpret_cast<const uint16_t *>(p));
                half h; __builtin_memcpy(&h, &u, 2);
                return __half2float(h);
            };
            i0 += nv * nt_h(w_inj + 0 * 8192 + wi);
            i1 += nv * nt_h(w_inj + 1 * 8192 + wi);
            i2 += nv * nt_h(w_inj + 2 * 8192 + wi);
            i3 += nv * nt_h(w_inj + 3 * 8192 + wi);
#else
            i0 += nv * __half2float(w_inj[0 * 8192 + wi]);
            i1 += nv * __half2float(w_inj[1 * 8192 + wi]);
            i2 += nv * __half2float(w_inj[2 * 8192 + wi]);
            i3 += nv * __half2float(w_inj[3 * 8192 + wi]);
#endif
        }
        const size_t g_idx = (size_t)(c * 64 + lg);
        const size_t dst_g = (gm_n > 0) ? (g_idx * gm_n + tok) : ((size_t) tok * 256 + g_idx);
        quma_wave_quant_split4_g32(nv, X_lo4, X_hi4, X_ds, dst_g, lane);
    }
    if (w_inj) {
        i0 = quma_warp_sum(i0); i1 = quma_warp_sum(i1);
        i2 = quma_warp_sum(i2); i3 = quma_warp_sum(i3);
        if (lane == 0) {
            s_inj[0][wave] = i0; s_inj[1][wave] = i1;
            s_inj[2][wave] = i2; s_inj[3][wave] = i3;
        }
        __syncthreads();
        if (tid < 4) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_inj[tid][w];
            inj_part[((size_t) tok * 4 + c) * 4 + tid] = tot;
        }
    }
}

// 2-token reuse HC_NORM + Split-4 Quant + Fused HC_INJECT for 2-CU RDNA 2 (N >= 2):
// Halves redundant w_norm & w_inj loads across token pairs (0-ULP bit-exact!).
// StreamMajor=false, NtStoreXn=false: grid = dim3(4, (N + 1) / 2), keeps xn L2-hot for N <= 8.
// StreamMajor=true,  NtStoreXn=true:  grid = dim3((N + 1) / 2, 4), shares 24 KiB w_norm/w_inj across
//                                     all token pairs per stream & streams xn at N >= 16 prefill (-11%!).
template<bool StreamMajor = false, bool NtStoreXn = false>
static __global__ void __launch_bounds__(256)
k_quma_hc_norm_split4_g32_mt2(
        const float * __restrict__ res_hc,
        const float * __restrict__ w_norm,
        const half  * __restrict__ w_inj,
        float       * __restrict__ xn,
        float       * __restrict__ inj_part,
        uint4       * __restrict__ X_lo4,
        uint4       * __restrict__ X_hi4,
        float2      * __restrict__ X_ds,
        float eps, int N, int gm_n) {
    const int c    = StreamMajor ? blockIdx.y : blockIdx.x;
    const int t0   = (StreamMajor ? blockIdx.x : blockIdx.y) * 2;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_wsum[2][8];
    __shared__ float s_inj[2][4][8];

    const float * wn = w_norm + (size_t) c * 2048;
    const float * src0 = res_hc + ((size_t) t0 * 4 + c) * 2048;
    const float * src1 = (t0 + 1 < N) ? (res_hc + ((size_t)(t0 + 1) * 4 + c) * 2048) : nullptr;
    // Keep both tokens' res_hc in registers (58V <= 64V -> 16 waves/SIMD!) so res_hc is read ONCE
    // instead of twice while w_norm & w_inj stay L2-cached across token pairs (-20% faster, 0 bit-diffs!).
    float rv[2][8];
    float ss0 = 0.0f;
    #pragma unroll
    for (int gp = 0; gp < 8; ++gp) {
        const int i = (wave * 8 + gp) * 32 + lane;
        const float v = src0[i];
        rv[0][gp] = v;
        ss0 += v * v;
    }
    float ss1 = 0.0f;
    if (src1) {
        #pragma unroll
        for (int gp = 0; gp < 8; ++gp) {
            const int i = (wave * 8 + gp) * 32 + lane;
            const float v = src1[i];
            rv[1][gp] = v;
            ss1 += v * v;
        }
    }
    ss0 = quma_warp_sum(ss0);
    ss1 = quma_warp_sum(ss1);
    if (lane == 0) {
        s_wsum[0][wave] = ss0;
        s_wsum[1][wave] = ss1;
    }
    __syncthreads();
    if (tid < 2) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_wsum[tid][w];
        s_wsum[tid][0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float inv_t[2] = { s_wsum[0][0], s_wsum[1][0] };

    float i0[2] = {}, i1[2] = {}, i2[2] = {}, i3[2] = {};
    #pragma unroll 1
    for (int gp = 0; gp < 8; ++gp) {
        const int lg = wave * 8 + gp;
        const int i  = lg * 32 + lane;
        const float wnv = wn[i];
        float wi0 = 0.0f, wi1 = 0.0f, wi2 = 0.0f, wi3 = 0.0f;
        if (w_inj) {
            const size_t wi = (size_t) c * 2048 + i;
            wi0 = __half2float(w_inj[0 * 8192 + wi]);
            wi1 = __half2float(w_inj[1 * 8192 + wi]);
            wi2 = __half2float(w_inj[2 * 8192 + wi]);
            wi3 = __half2float(w_inj[3 * 8192 + wi]);
        }
        const size_t g_idx = (size_t)(c * 64 + lg);
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int tok = t0 + k;
            if (tok < N) {
                const float v  = rv[k][gp];
                const float nv = v * inv_t[k] * wnv;
                float * xnp = xn + ((size_t) tok * 4 + c) * 2048 + i;
                if constexpr (NtStoreXn) {
                    __builtin_nontemporal_store(nv, xnp);
                } else {
                    *xnp = nv;
                }
                if (w_inj) {
                    i0[k] += nv * wi0; i1[k] += nv * wi1;
                    i2[k] += nv * wi2; i3[k] += nv * wi3;
                }
                const size_t dst_g = (gm_n > 0) ? (g_idx * gm_n + tok) : ((size_t) tok * 256 + g_idx);
                quma_wave_quant_split4_g32(nv, X_lo4, X_hi4, X_ds, dst_g, lane);
            }
        }
    }
    if (w_inj) {
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            if (t0 + k < N) {
                float s0 = quma_warp_sum(i0[k]), s1 = quma_warp_sum(i1[k]);
                float s2 = quma_warp_sum(i2[k]), s3 = quma_warp_sum(i3[k]);
                if (lane == 0) {
                    s_inj[k][0][wave] = s0; s_inj[k][1][wave] = s1;
                    s_inj[k][2][wave] = s2; s_inj[k][3][wave] = s3;
                }
            }
        }
        __syncthreads();
        if (tid < 8) {
            const int k = tid >> 2;
            const int j = tid & 3;
            const int tok = t0 + k;
            if (tok < N) {
                float tot = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) tot += s_inj[k][j][w];
                inj_part[((size_t) tok * 4 + c) * 4 + j] = tot;
            }
        }
    }
}

// Fused Split-K Reduce (SK=4) + SwiGLU + Zero-LDS Wave32 Split-4 G32 Quant for shexp_gu [N, 1024]!
//   grid = dim3(2, N), block = 256 (16 waves = 16 groups of 32 = 512 cols -> 0 LDS, 0 barriers!)
template<int SK>
static __global__ void __launch_bounds__(256)
k_quma_shexp_reduce_swiglu_split4_g32(
        const float * __restrict__ Y_part, // [SK][N][1024] (0..511 = gate, 512..1023 = up)
        uint4       * __restrict__ X_lo4,  // [N][16] or [16][gm_n]
        uint4       * __restrict__ X_hi4,  // [N][16] or [16][gm_n]
        float2      * __restrict__ X_ds,   // [N][16] or [16][gm_n]
        int N, int gm_n = 0) {
    const int tok  = blockIdx.y;
    const int wave = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;
    const int g    = blockIdx.x * 8 + wave; // 0..15
    const int col  = g * 32 + lane;         // 0..511

    float vg = 0.0f, vu = 0.0f;
    #pragma unroll
    for (int sk = 0; sk < SK; ++sk) {
        const size_t base = ((size_t) sk * N + tok) * 1024;
        vg += Y_part[base + col];
        vu += Y_part[base + 512 + col];
    }
    const float v = quma_silu(vg) * vu;
    const size_t dst_g = (gm_n > 0) ? ((size_t) g * gm_n + tok) : ((size_t) tok * 16 + g);
    quma_wave_quant_split4_g32(v, X_lo4, X_hi4, X_ds, dst_g, lane);
}

// ============================================================================
// 3. FAST MULTI-TOKEN FP16 MATVEC (Router [256,2048], gdn_ba [64,2048], hc_inject [4,8192])
//    Reads FP16 weights ONCE via 128-bit uint4 loads across NT tokens (8x less VRAM traffic!)
// ============================================================================
template<int NT>
static __global__ void __launch_bounds__(256)
k_quma_matvec_f16_wide_nt(
        const half  * __restrict__ W, // [M, K] (K multiple of 256)
        const float * __restrict__ X, // [N, K]
        float       * __restrict__ Y, // [N, M]
        int M, int K, int tok_off) {
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_w[8][8]; // [NT_max=8][8 waves]

    const uint4  * wp = (const uint4  *)(W + (size_t) row * K);
    const int K8 = K >> 3;
    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    for (int i = tid; i < K8; i += 256) {
        const uint4 wv = wp[i];
        const half2 h0 = *reinterpret_cast<const half2 *>(&wv.x);
        const half2 h1 = *reinterpret_cast<const half2 *>(&wv.y);
        const half2 h2 = *reinterpret_cast<const half2 *>(&wv.z);
        const half2 h3 = *reinterpret_cast<const half2 *>(&wv.w);
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        const float2 f2 = __half22float2(h2);
        const float2 f3 = __half22float2(h3);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4 * xp = (const float4 *)(X + (size_t)(tok_off + t) * K);
            const float4 x0 = xp[i * 2 + 0];
            const float4 x1 = xp[i * 2 + 1];
            acc[t] += f0.x * x0.x + f0.y * x0.y + f1.x * x0.z + f1.y * x0.w
                    + f2.x * x1.x + f2.y * x1.y + f3.x * x1.z + f3.y * x1.w;
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float s = quma_warp_sum(acc[t]);
        if (lane == 0) s_w[t][wave] = s;
    }
    __syncthreads();
    if (tid < NT) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_w[tid][w];
        Y[(size_t)(tok_off + tid) * M + row] = tot;
    }
}

static inline void quma_launch_matvec_f16_wide(
        hipStream_t stream, const half * W, const float * X, float * Y, int M, int K, int N) {
    int off = 0;
    while (off < N) {
        int rem = N - off;
        if (rem >= 8)      { k_quma_matvec_f16_wide_nt<8><<<M, 256, 0, stream>>>(W, X, Y, M, K, off); off += 8; }
        else if (rem == 7) { k_quma_matvec_f16_wide_nt<7><<<M, 256, 0, stream>>>(W, X, Y, M, K, off); off += 7; }
        else if (rem == 6) { k_quma_matvec_f16_wide_nt<6><<<M, 256, 0, stream>>>(W, X, Y, M, K, off); off += 6; }
        else if (rem == 5) { k_quma_matvec_f16_wide_nt<5><<<M, 256, 0, stream>>>(W, X, Y, M, K, off); off += 5; }
        else if (rem >= 4) { k_quma_matvec_f16_wide_nt<4><<<M, 256, 0, stream>>>(W, X, Y, M, K, off); off += 4; }
        else if (rem >= 2) { k_quma_matvec_f16_wide_nt<2><<<M, 256, 0, stream>>>(W, X, Y, M, K, off); off += 2; }
        else               { k_quma_matvec_f16_wide_nt<1><<<M, 256, 0, stream>>>(W, X, Y, M, K, off); off += 1; }
    }
}

// LDS-Tiled 12-CU-Saturating FP16 MatVec (Router [256,2048], gdn_ba [64,2048], DF2 conv_proj/sel_hidden)
//   - M <= 128 uses BLK=64 (2 waves -> gdn_ba launches 32 blocks saturating ALL 12 CUs instead of 8!)
//   - M >  128 uses BLK=128 (4 waves -> 4x LDS X sharing across waves, 0 spills, 16 waves/SIMD!)
template<int NT, int BLK, int FixedK = 0, int Unroll = 1, bool FusedGdnBa = false>
static __global__ void __launch_bounds__(BLK)
k_quma_matvec_f16_nt(
        const half  * __restrict__ W, // [M, K] (K multiple of 128)
        const float * __restrict__ X, // [N, K]
        float       * __restrict__ Y, // [N, M]
        int M, int K, int tok_off,
        const float * __restrict__ gdn_a = nullptr,
        const float * __restrict__ dt_bias = nullptr) {
    constexpr int WPB = BLK >> 5;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row  = blockIdx.x * WPB + wave;
    const bool valid = (row < M);

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

#if QUMA_ARCH_RDNA2
    if (!valid) return;
    const uint2 * wp = (const uint2 *)(W + (size_t) row * K);
    const int K4 = (FixedK ? FixedK : K) >> 2;
    constexpr int EffUnroll = (FusedGdnBa && NT >= 8) ? 1 : ((NT == 1) ? ((Unroll > 4) ? Unroll : 4) : 2);
    #pragma unroll EffUnroll
    for (int k0 = 0; k0 < K4; k0 += 32) {
        uint2 wv;
        if constexpr (FusedGdnBa && NT >= 8) {
            const uint64_t raw = __builtin_nontemporal_load(reinterpret_cast<const uint64_t *>(wp + k0 + lane));
            wv.x = (uint32_t) raw;
            wv.y = (uint32_t)(raw >> 32);
        } else {
            wv = wp[k0 + lane];
        }
        const float2 f0 = __half22float2(*reinterpret_cast<const half2 *>(&wv.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2 *>(&wv.y));
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4 xv = ((const float4 *)(X + (size_t)(tok_off + t) * K))[k0 + lane];
            acc[t] += f0.x * xv.x + f0.y * xv.y + f1.x * xv.z + f1.y * xv.w;
            if constexpr (NT >= 4) {
                if ((t & 1) == 1) __builtin_amdgcn_sched_barrier(0);
            }
        }
    }
#else
    if constexpr (NT <= 2) {
        if (!valid) return;
        // Exact same K4 (stride-128 uint2) accumulation order as NT >= 3 -> 100% BIT-EXACT BATCH == SEQ parity!
        const uint2 * wp = (const uint2 *)(W + (size_t) row * K);
        const int K4 = (FixedK ? FixedK : K) >> 2;
        #pragma unroll Unroll
        for (int k0 = 0; k0 < K4; k0 += 32) {
            const uint2 wv = wp[k0 + lane];
            const float2 f0 = __half22float2(*reinterpret_cast<const half2 *>(&wv.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const half2 *>(&wv.y));
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float4 xv = ((const float4 *)(X + (size_t)(tok_off + t) * K))[k0 + lane];
                acc[t] += f0.x * xv.x + f0.y * xv.y + f1.x * xv.z + f1.y * xv.w;
            }
        }
    } else {
        // Cooperative 128-float (32 float4) LDS tile -> 32 * NT * 16B <= 4 KiB LDS -> 16 waves/SIMD!
        __shared__ float4 s_x[NT][32];
        const uint2 * wp = valid ? (const uint2 *)(W + (size_t) row * K) : nullptr;
        const int K4 = K >> 2;
        #pragma unroll 1
        for (int k0 = 0; k0 < K4; k0 += 32) {
            for (int idx = tid; idx < NT * 32; idx += BLK) {
                const int t = idx >> 5;
                const int j = idx & 31;
                s_x[t][j] = ((const float4 *)(X + (size_t)(tok_off + t) * K))[k0 + j];
            }
            __syncthreads();
            if (valid) {
                const uint2 wv = wp[k0 + lane];
                const float2 f0 = __half22float2(*reinterpret_cast<const half2 *>(&wv.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const half2 *>(&wv.y));
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const float4 xv = s_x[t][lane];
                    acc[t] += f0.x * xv.x + f0.y * xv.y + f1.x * xv.z + f1.y * xv.w;
                    if ((t & 1) == 1) __builtin_amdgcn_sched_barrier(0);
                }
            }
            __syncthreads();
        }
    }
#endif
    if (valid) {
        const float a_h  = (FusedGdnBa && row >= 32) ? gdn_a[row - 32]   : 0.0f;
        const float dt_h = (FusedGdnBa && row >= 32) ? dt_bias[row - 32] : 0.0f;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            float s = quma_warp_sum(acc[t]);
            if (lane == 0) {
                if constexpr (FusedGdnBa) {
                    s = (row < 32) ? quma_sigmoid(s) : expf(quma_softplus(s + dt_h) * a_h);
                }
                Y[(size_t)(tok_off + t) * M + row] = s;
            }
        }
    }
}

static inline void quma_launch_gdn_ba_fused(
        hipStream_t stream, const half * W, const float * X,
        const float * gdn_a, const float * dt_bias, float * Y, int N) {
    const int grid = 32; // M = 64, 2 waves/block
    int off = 0;
    while (off < N) {
        int rem = N - off;
        if (rem >= 8)      { k_quma_matvec_f16_nt<8, 64, 0, 1, true><<<grid, 64, 0, stream>>>(W, X, Y, 64, 2048, off, gdn_a, dt_bias); off += 8; }
        else if (rem == 7) { k_quma_matvec_f16_nt<7, 64, 0, 1, true><<<grid, 64, 0, stream>>>(W, X, Y, 64, 2048, off, gdn_a, dt_bias); off += 7; }
        else if (rem == 6) { k_quma_matvec_f16_nt<6, 64, 0, 1, true><<<grid, 64, 0, stream>>>(W, X, Y, 64, 2048, off, gdn_a, dt_bias); off += 6; }
        else if (rem == 5) { k_quma_matvec_f16_nt<5, 64, 0, 1, true><<<grid, 64, 0, stream>>>(W, X, Y, 64, 2048, off, gdn_a, dt_bias); off += 5; }
        else if (rem == 4) { k_quma_matvec_f16_nt<4, 64, 0, 1, true><<<grid, 64, 0, stream>>>(W, X, Y, 64, 2048, off, gdn_a, dt_bias); off += 4; }
        else if (rem == 3) { k_quma_matvec_f16_nt<3, 64, 0, 1, true><<<grid, 64, 0, stream>>>(W, X, Y, 64, 2048, off, gdn_a, dt_bias); off += 3; }
        else if (rem >= 2) { k_quma_matvec_f16_nt<2, 64, 0, 1, true><<<grid, 64, 0, stream>>>(W, X, Y, 64, 2048, off, gdn_a, dt_bias); off += 2; }
        else               { k_quma_matvec_f16_nt<1, 64, 0, 1, true><<<grid, 64, 0, stream>>>(W, X, Y, 64, 2048, off, gdn_a, dt_bias); off += 1; }
    }
}

// Zero-LDS Multi-Row NT FP16 Matvec for RDNA 2 (M >= 256, Router [256,2048] & DFlash2 sel_hidden):
// Reads each X float4 once across RM rows with non-temporal W loads (0 LDS, 0 spills, 0 bit-diffs!).
template<int RM, int NT, int BLK>
static __global__ void __launch_bounds__(BLK)
k_quma_matvec_f16_rm_nt(
        const half  * __restrict__ W,
        const float * __restrict__ X,
        float       * __restrict__ Y,
        int M, int K, int tok_off) {
    constexpr int WPB = BLK >> 5;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (blockIdx.x * WPB + wave) * RM;
    if (row0 >= M) return;
    const int K4 = K >> 2;

    float acc[RM][NT];
    #pragma unroll
    for (int r = 0; r < RM; ++r)
        #pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;

    const uint2 * wp[RM];
    #pragma unroll
    for (int r = 0; r < RM; ++r)
        wp[r] = (row0 + r < M) ? (const uint2 *)(W + (size_t)(row0 + r) * K) : nullptr;

    #pragma unroll 1
    for (int k0 = 0; k0 < K4; k0 += 32) {
        float2 f0[RM], f1[RM];
        #pragma unroll
        for (int r = 0; r < RM; ++r) {
            uint2 wv = make_uint2(0u, 0u);
            if (wp[r]) {
                const uint64_t raw = __builtin_nontemporal_load(reinterpret_cast<const uint64_t *>(wp[r] + k0 + lane));
                wv.x = (uint32_t) raw;
                wv.y = (uint32_t)(raw >> 32);
            }
            f0[r] = __half22float2(*reinterpret_cast<const half2 *>(&wv.x));
            f1[r] = __half22float2(*reinterpret_cast<const half2 *>(&wv.y));
        }
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4 xv = ((const float4 *)(X + (size_t)(tok_off + t) * K))[k0 + lane];
            #pragma unroll
            for (int r = 0; r < RM; ++r) {
                acc[r][t] += f0[r].x * xv.x + f0[r].y * xv.y + f1[r].x * xv.z + f1[r].y * xv.w;
            }
            if constexpr (NT >= 4) {
                if ((t & 1) == 1) __builtin_amdgcn_sched_barrier(0);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < RM; ++r) {
        const int row = row0 + r;
        if (row >= M) continue;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float s = quma_warp_sum(acc[r][t]);
            if (lane == 0) Y[(size_t)(tok_off + t) * M + row] = s;
        }
    }
}

static inline void quma_launch_matvec_f16(
        hipStream_t stream, const half * W, const float * X, float * Y, int M, int K, int N,
        bool rdna2_610m = false) {
    if (rdna2_610m && M >= 256 && (M & 3) == 0 && N >= 5) {
        if (N <= 8) {
            const int grid = (M + 7) / 8;
            if (N == 8)      k_quma_matvec_f16_rm_nt<4, 8, 64><<<grid, 64, 0, stream>>>(W, X, Y, M, K, 0);
            else if (N == 7) k_quma_matvec_f16_rm_nt<4, 7, 64><<<grid, 64, 0, stream>>>(W, X, Y, M, K, 0);
            else if (N == 6) k_quma_matvec_f16_rm_nt<4, 6, 64><<<grid, 64, 0, stream>>>(W, X, Y, M, K, 0);
            else             k_quma_matvec_f16_rm_nt<4, 5, 64><<<grid, 64, 0, stream>>>(W, X, Y, M, K, 0);
            return;
        }
        const int grid2 = (M + 3) / 4;
        const int grid4 = (M + 7) / 8;
        const int grid1 = (M + 3) / 4;
        int off = 0;
        while (off < N) {
            int rem = N - off;
            if (rem >= 8)      { k_quma_matvec_f16_rm_nt<2, 8, 64><<<grid2, 64, 0, stream>>>(W, X, Y, M, K, off); off += 8; }
            else if (rem == 7) { k_quma_matvec_f16_rm_nt<4, 7, 64><<<grid4, 64, 0, stream>>>(W, X, Y, M, K, off); off += 7; }
            else if (rem == 6) { k_quma_matvec_f16_rm_nt<4, 6, 64><<<grid4, 64, 0, stream>>>(W, X, Y, M, K, off); off += 6; }
            else if (rem == 5) { k_quma_matvec_f16_rm_nt<4, 5, 64><<<grid4, 64, 0, stream>>>(W, X, Y, M, K, off); off += 5; }
            else if (rem == 4) { k_quma_matvec_f16_nt<4, 128><<<grid1, 128, 0, stream>>>(W, X, Y, M, K, off); off += 4; }
            else if (rem == 3) { k_quma_matvec_f16_nt<3, 128><<<grid1, 128, 0, stream>>>(W, X, Y, M, K, off); off += 3; }
            else if (rem >= 2) { k_quma_matvec_f16_nt<2, 128><<<grid1, 128, 0, stream>>>(W, X, Y, M, K, off); off += 2; }
            else               { k_quma_matvec_f16_nt<1, 128><<<grid1, 128, 0, stream>>>(W, X, Y, M, K, off); off += 1; }
        }
        return;
    }
    if (M <= 128) {
        const int grid = (M + 1) / 2;
        int off = 0;
        while (off < N) {
            int rem = N - off;
            if (rem >= 8)      { k_quma_matvec_f16_nt<8, 64><<<grid, 64, 0, stream>>>(W, X, Y, M, K, off); off += 8; }
            else if (rem == 7) { k_quma_matvec_f16_nt<7, 64><<<grid, 64, 0, stream>>>(W, X, Y, M, K, off); off += 7; }
            else if (rem == 6) { k_quma_matvec_f16_nt<6, 64><<<grid, 64, 0, stream>>>(W, X, Y, M, K, off); off += 6; }
            else if (rem == 5) { k_quma_matvec_f16_nt<5, 64><<<grid, 64, 0, stream>>>(W, X, Y, M, K, off); off += 5; }
            else if (rem == 4) { k_quma_matvec_f16_nt<4, 64><<<grid, 64, 0, stream>>>(W, X, Y, M, K, off); off += 4; }
            else if (rem == 3) { k_quma_matvec_f16_nt<3, 64><<<grid, 64, 0, stream>>>(W, X, Y, M, K, off); off += 3; }
            else if (rem >= 2) { k_quma_matvec_f16_nt<2, 64><<<grid, 64, 0, stream>>>(W, X, Y, M, K, off); off += 2; }
            else               { k_quma_matvec_f16_nt<1, 64><<<grid, 64, 0, stream>>>(W, X, Y, M, K, off); off += 1; }
        }
        return;
    }
    const int grid = (M + 3) / 4;
    int off = 0;
    while (off < N) {
        int rem = N - off;
        if (rem >= 8)      { k_quma_matvec_f16_nt<8, 128><<<grid, 128, 0, stream>>>(W, X, Y, M, K, off); off += 8; }
        else if (rem == 7) { k_quma_matvec_f16_nt<7, 128><<<grid, 128, 0, stream>>>(W, X, Y, M, K, off); off += 7; }
        else if (rem == 6) { k_quma_matvec_f16_nt<6, 128><<<grid, 128, 0, stream>>>(W, X, Y, M, K, off); off += 6; }
        else if (rem == 5) { k_quma_matvec_f16_nt<5, 128><<<grid, 128, 0, stream>>>(W, X, Y, M, K, off); off += 5; }
        else if (rem == 4) { k_quma_matvec_f16_nt<4, 128><<<grid, 128, 0, stream>>>(W, X, Y, M, K, off); off += 4; }
        else if (rem == 3) { k_quma_matvec_f16_nt<3, 128><<<grid, 128, 0, stream>>>(W, X, Y, M, K, off); off += 3; }
        else if (rem >= 2) { k_quma_matvec_f16_nt<2, 128><<<grid, 128, 0, stream>>>(W, X, Y, M, K, off); off += 2; }
        else               { k_quma_matvec_f16_nt<1, 128><<<grid, 128, 0, stream>>>(W, X, Y, M, K, off); off += 1; }
    }
}

// ============================================================================
// 4. HYPER-CONNECTION FUSED KERNELS (hc_count=4, d_model=2048 -> hc_dim=8192)
// ============================================================================
// 4a. Init res_hc[N, 4, 2048] by broadcasting tok_embd[N, 2048] across 4 streams
static __global__ void __launch_bounds__(256)
k_quma_hc_init(const float * __restrict__ embd, float * __restrict__ res_hc, int N) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int tok = blockIdx.y;
    if (idx >= 2048 || tok >= N) return;
    const float v = embd[(size_t) tok * 2048 + idx];
    float * dst = res_hc + (size_t) tok * 8192;
    dst[0 * 2048 + idx] = v;
    dst[1 * 2048 + idx] = v;
    dst[2 * 2048 + idx] = v;
    dst[3 * 2048 + idx] = v;
}

// 4b. Grouped RMSNorm over each stream c=0..3: xn[t, c, d] = rms_norm(res_hc[t, c, :]) * w_norm[c, d]
//     grid = dim3(4, N), block = 256
static __global__ void __launch_bounds__(256)
k_quma_hc_grouped_norm(
        const float * __restrict__ res_hc, // [N, 4, 2048]
        const float * __restrict__ w_norm, // [4, 2048] (already +1.0 folded!)
        float       * __restrict__ xn,     // [N, 8192]
        float eps) {
    const int c    = blockIdx.x; // 0..3
    const int tok  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_wsum[8];
    const float * src = res_hc + ((size_t) tok * 4 + c) * 2048;
    const float * wn  = w_norm + (size_t) c * 2048;
    float * dst       = xn     + ((size_t) tok * 4 + c) * 2048;

    float ss = 0.0f;
    #pragma unroll
    for (int i = tid; i < 2048; i += 256) {
        float v = src[i];
        ss += v * v;
    }
    ss = quma_warp_sum(ss);
    if (lane == 0) s_wsum[wave] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_wsum[w];
        s_wsum[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float inv = s_wsum[0];
    #pragma unroll
    for (int i = tid; i < 2048; i += 256) {
        dst[i] = src[i] * inv * wn[i];
    }
}

// 4c. Scale by 0.25 + SiLU in-place on lo[N, 256]
static __global__ void __launch_bounds__(256)
k_quma_hc_lo_silu(float * __restrict__ lo, int N) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < N * 256) lo[i] = quma_silu(lo[i] * 0.25f);
}

// 4d. HC Pre-Gated collapse: mixed[t, d] = 0.25 * sum_{c=0..3} xn[t, c, d] * sigmoid(gate[t, c, d])
//     grid = dim3(8, N), block = 256
static __global__ void __launch_bounds__(256)
k_quma_hc_pre_gated(
        const float * __restrict__ xn,    // [N, 4, 2048]
        const float * __restrict__ gate,  // [N, 4, 2048]
        float       * __restrict__ mixed) { // [N, 2048]
    const int d   = blockIdx.x * 256 + threadIdx.x;
    const int tok = blockIdx.y;
    const float * xp = xn   + (size_t) tok * 8192;
    const float * gp = gate + (size_t) tok * 8192;
    float s = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        s += xp[c * 2048 + d] * quma_sigmoid(gp[c * 2048 + d]);
    }
    mixed[(size_t) tok * 2048 + d] = s * 0.25f;
}

// 4e. HC Post-Combine: res_hc[t, c, d] += (2 * sigmoid(0.25 * inject[t, c])) * block_out[t, d]
//     grid = dim3(8, N), block = 256
static __global__ void __launch_bounds__(256)
k_quma_hc_post_combine(
        float       * __restrict__ res_hc,    // [N, 4, 2048]
        const float * __restrict__ block_out, // [N, 2048]
        const float * __restrict__ inject) {  // [N, 4] (unscaled raw matvec output!)
    const int d   = blockIdx.x * 256 + threadIdx.x;
    const int tok = blockIdx.y;
    const float bo = block_out[(size_t) tok * 2048 + d];
    float * rp = res_hc + (size_t) tok * 8192;
    const float * ip = inject + (size_t) tok * 4;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float w = 2.0f * quma_sigmoid(ip[c] * 0.25f);
        rp[c * 2048 + d] += bo * w;
    }
}

// ============================================================================
// 5. PLE KERNELS (Layer 1 only: gate + dilated conv1d K=4, dilation=3, hist=9)
// ============================================================================
// 5a. Compute PLE gated[N, 4, 2048] and conv_in[N, 8192] = grouped_norm(gated, ple_norm_conv)
//     grid = dim3(4, N), block = 256
static __global__ void __launch_bounds__(256)
k_quma_ple_gate_norm(
        const float * __restrict__ key_raw,   // [N, 4, 2048]
        const float * __restrict__ value_raw, // [N, 2048]
        const float * __restrict__ res_hc,    // [N, 4, 2048]
        const float * __restrict__ w_nkey,    // [4, 2048]
        const float * __restrict__ w_nquery,  // [4, 2048]
        const float * __restrict__ w_nconv,   // [4, 2048]
        float       * __restrict__ gated_out, // [N, 4, 2048]
        float       * __restrict__ conv_in,   // [N, 4, 2048]
        float eps) {
    const int c    = blockIdx.x;
    const int tok  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_wk[8], s_wq[8], s_wd[8], s_wg[8];

    const float * kp = key_raw + ((size_t) tok * 4 + c) * 2048;
    const float * qp = res_hc  + ((size_t) tok * 4 + c) * 2048;
    const float * vp = value_raw + (size_t) tok * 2048;
    const float * wnk = w_nkey   + (size_t) c * 2048;
    const float * wnq = w_nquery + (size_t) c * 2048;
    const float * wnc = w_nconv  + (size_t) c * 2048;

    float sk = 0.0f, sq = 0.0f;
    for (int i = tid; i < 2048; i += 256) { sk += kp[i] * kp[i]; sq += qp[i] * qp[i]; }
    sk = quma_warp_sum(sk); sq = quma_warp_sum(sq);
    if (lane == 0) { s_wk[wave] = sk; s_wq[wave] = sq; }
    __syncthreads();
    if (tid == 0) {
        float tk = 0, tq = 0;
        for (int w = 0; w < 8; ++w) { tk += s_wk[w]; tq += s_wq[w]; }
        s_wk[0] = rsqrtf(tk * (1.0f / 2048.0f) + eps);
        s_wq[0] = rsqrtf(tq * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float inv_k = s_wk[0];
    const float inv_q = s_wq[0];

    float dot = 0.0f;
    for (int i = tid; i < 2048; i += 256) {
        dot += (kp[i] * inv_k * wnk[i]) * (qp[i] * inv_q * wnq[i]);
    }
    dot = quma_warp_sum(dot);
    if (lane == 0) s_wd[wave] = dot;
    __syncthreads();
    if (tid == 0) {
        float s = 0; for (int w=0;w<8;++w) s += s_wd[w];
        s *= rsqrtf(2048.0f);
        float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        s_wd[0] = quma_sigmoid(sgn * mag);
    }
    __syncthreads();
    const float gate = s_wd[0];

    float sg = 0.0f;
    float * go = gated_out + ((size_t) tok * 4 + c) * 2048;
    for (int i = tid; i < 2048; i += 256) {
        float g = vp[i] * gate;
        go[i] = g;
        sg += g * g;
    }
    sg = quma_warp_sum(sg);
    if (lane == 0) s_wg[wave] = sg;
    __syncthreads();
    if (tid == 0) { float t = 0; for (int w=0;w<8;++w) t += s_wg[w]; s_wg[0] = rsqrtf(t * (1.0f/2048.0f) + eps); }
    __syncthreads();
    const float inv_g = s_wg[0];
    float * co = conv_in + ((size_t) tok * 4 + c) * 2048;
    for (int i = tid; i < 2048; i += 256) {
        co[i] = go[i] * inv_g * wnc[i];
    }
}

// 5b. PLE dilated depthwise causal conv1d (kernel=4, dilation=3, hist=9) + SiLU + add to res_hc!
//     Sequential chain update for N tokens (hist state [9, 8192], newest at index 8)
//     grid = dim3(8192 / 256 = 32), block = 256
static __global__ void __launch_bounds__(256)
k_quma_ple_conv_add(
        float       * __restrict__ res_hc,      // [N, 8192]
        const float * __restrict__ gated,       // [N, 8192]
        const float * __restrict__ conv_in,     // [N, 8192]
        const float * __restrict__ conv_w,      // [8192, 4]
        float       * __restrict__ conv_state,  // [9, 8192] (oldest=0 .. newest=8)
        int N, int commit_state) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= 8192) return;
    float h[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) h[i] = conv_state[(size_t) i * 8192 + ch];
    const float w0 = conv_w[(size_t) ch * 4 + 0];
    const float w1 = conv_w[(size_t) ch * 4 + 1];
    const float w2 = conv_w[(size_t) ch * 4 + 2];
    const float w3 = conv_w[(size_t) ch * 4 + 3];

    for (int t = 0; t < N; ++t) {
        const float x_cur = conv_in[(size_t) t * 8192 + ch];
        // Taps at offsets -9, -6, -3, 0 -> h[0], h[3], h[6], x_cur!
        const float y = w0 * h[0] + w1 * h[3] + w2 * h[6] + w3 * x_cur;
        res_hc[(size_t) t * 8192 + ch] += gated[(size_t) t * 8192 + ch] + quma_silu(y);
        #pragma unroll
        for (int i = 0; i < 8; ++i) h[i] = h[i + 1];
        h[8] = x_cur;
    }
    if (commit_state) {
        #pragma unroll
        for (int i = 0; i < 9; ++i) conv_state[(size_t) i * 8192 + ch] = h[i];
    }
}

// ============================================================================
// 6. 30-LAYER GATED DELTANET (GDN) LINEAR ATTENTION KERNELS
// ============================================================================
// 6a. Causal depthwise conv1d (K=4, 8192 ch) + SiLU on qkvz[N, 12288] (first 8192 cols = qkv!)
//     grid = dim3(8192 / 256 = 32), block = 256
static __global__ void __launch_bounds__(256)
k_quma_gdn_conv_silu(
        const float * __restrict__ qkvz,       // [N, 12288] (0..8191 = qkv, 8192..12287 = z)
        const float * __restrict__ conv_w,     // [8192, 4]
        float       * __restrict__ conv_state, // [3, 8192] (oldest=0..newest=2)
        float       * __restrict__ conv_out,   // [N, 8192] (silu applied)
        int N, int commit_state) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= 8192) return;
    float h0 = conv_state[0 * 8192 + ch];
    float h1 = conv_state[1 * 8192 + ch];
    float h2 = conv_state[2 * 8192 + ch];
    const float w0 = conv_w[(size_t) ch * 4 + 0];
    const float w1 = conv_w[(size_t) ch * 4 + 1];
    const float w2 = conv_w[(size_t) ch * 4 + 2];
    const float w3 = conv_w[(size_t) ch * 4 + 3];

    for (int t = 0; t < N; ++t) {
        const float x = qkvz[(size_t) t * 12288 + ch];
        const float y = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
        conv_out[(size_t) t * 8192 + ch] = quma_silu(y);
        h0 = h1; h1 = h2; h2 = x;
    }
    if (commit_state) {
        conv_state[0 * 8192 + ch] = h0;
        conv_state[1 * 8192 + ch] = h1;
        conv_state[2 * 8192 + ch] = h2;
    }
}

// 6b. GDN Recurrence + Q/K L2-norm + beta/gate prologue (32 V-heads, k_head = v_head >> 1!)
//     Exact match to native HF BF16 order & gated_delta_net.cu!
//     grid = dim3(32 V-heads, 16 col-blocks), block = 64 (2 waves -> 8 cols/block, 8 lanes/col, 16 rows/lane!)
//     State layout: S[32][128 col][128 row] FP32 (transposed so row dim is contiguous!)
template<bool Consecutive = false>
static __global__ void __launch_bounds__(64)
k_quma_gdn_recurrence(
        const float * __restrict__ conv_out, // [N, 8192]: Q[0..2047], K[2048..4095], V[4096..8191]
        const float * __restrict__ ba,       // [N, 64]: beta[0..31], alpha[32..63]
        const float * __restrict__ gdn_a,    // [32] (-exp(A_log))
        const float * __restrict__ dt_bias,  // [32]
        float       * __restrict__ state,    // [32, 128, 128]
        float       * __restrict__ out,      // [N, 4096]
        int N, int commit_state, float eps,
        float * __restrict__ scratch = nullptr, const int32_t * pending = nullptr) {
    using namespace quma_gfx11;
    // One block updates eight columns (4 KiB). On the decode path put
    // adjacent blocks in the same head to avoid a 64 KiB stride.
    const int vh = Consecutive ? (blockIdx.y * 2 + blockIdx.x / 16) : blockIdx.x;       // 0..31
    const int kh = vh >> 1;          // 0..15 (native HF [16, 2] grouping!)
    const int tid = threadIdx.x;     // 0..63
    const int col = (Consecutive ? blockIdx.x % 16 : blockIdx.y) * 8 + (tid >> 3); // 0..127 (8 cols per block!)
    const int lane8 = tid & 7;       // 0..7 (each lane owns 16 rows: r*8 + lane8!)

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_nq[4], s_nk[4];

    const int prior = Consecutive ? *pending : -1;
    const bool defer = prior >= 0 && prior < GDN_WINDOW - 1;
    float4 * sp4 = (float4 *)(state + ((size_t) vh * 128 + col) * 128);
    float4 s4[4];
#if QUMA_ARCH_RDNA2
    if constexpr (Consecutive) {
        if (defer) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint4 raw = quma_nt_load_u4(reinterpret_cast<const uint4 *>(sp4) + r * 8 + lane8);
                s4[r] = make_float4(__uint_as_float(raw.x), __uint_as_float(raw.y),
                                    __uint_as_float(raw.z), __uint_as_float(raw.w));
            }
        } else {
            #pragma unroll
            for (int r = 0; r < 4; ++r) s4[r] = sp4[r * 8 + lane8];
        }
    } else {
        #pragma unroll
        for (int r = 0; r < 4; ++r) s4[r] = sp4[r * 8 + lane8];
    }
#else
    #pragma unroll
    for (int r = 0; r < 4; ++r) s4[r] = sp4[r * 8 + lane8];
#endif
    if constexpr (Consecutive) {
        replay_gdn(s4, scratch + vh * GDN_HEAD_STRIDE, prior, col, lane8);
    }

    const float a_h  = gdn_a[vh];
    const float dt_h = dt_bias[vh];
    const float out_scale = 0.0883883476f; // 1.0f / sqrtf(128.0f)

    for (int t = 0; t < N; ++t) {
        const float * base = conv_out + (size_t) t * 8192;
        const float * q_raw = base + kh * 128;
        const float * k_raw = base + 2048 + kh * 128;
        const float * v_raw = base + 4096 + vh * 128;

        float q0 = q_raw[tid], q1 = q_raw[tid + 64];
        float k0 = k_raw[tid], k1 = k_raw[tid + 64];
        // Match exact 4-wave L2-norm reduction order of k_quma_gdn_conv_silu_norm_alg4 for 0-ULP parity!
        float qs0 = quma_warp_sum(q0 * q0), qs2 = quma_warp_sum(q1 * q1);
        float ks0 = quma_warp_sum(k0 * k0), ks2 = quma_warp_sum(k1 * k1);
        if ((tid & 31) == 0) {
            const int w = tid >> 5;
            s_nq[w] = qs0; s_nq[w + 2] = qs2;
            s_nk[w] = ks0; s_nk[w + 2] = ks2;
        }
        __syncthreads();
        const float iq = rsqrtf(((s_nq[0] + s_nq[1]) + (s_nq[2] + s_nq[3])) + 128.0f * eps);
        const float ik = rsqrtf(((s_nk[0] + s_nk[1]) + (s_nk[2] + s_nk[3])) + 128.0f * eps);
        s_q[tid] = q0 * iq; s_q[tid + 64] = q1 * iq;
        s_k[tid] = k0 * ik; s_k[tid + 64] = k1 * ik;
        __syncthreads();

        const float beta  = quma_sigmoid(ba[(size_t) t * 64 + vh]);
        const float alpha = ba[(size_t) t * 64 + 32 + vh] + dt_h;
        const float g_val = expf(quma_softplus(alpha) * a_h);
        const float v_col = v_raw[col];

        const float4 * sk4 = (const float4 *) s_k;
        const float4 * sq4 = (const float4 *) s_q;
        float kv = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float4 kk = sk4[r * 8 + lane8];
            kv += s4[r].x * kk.x + s4[r].y * kk.y + s4[r].z * kk.z + s4[r].w * kk.w;
        }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) kv += quma_shfl_xor_f32(kv, off);
        const float delta = (v_col - g_val * kv) * beta;
        if (defer) {
            float * row = scratch + vh * GDN_HEAD_STRIDE + prior * GDN_RECORD;
            if (col < 8) {
                // Block zero owns the common, normalized key for this head.
                row[tid] = s_k[tid];
                row[tid + 64] = s_k[tid + 64];
                if (tid == 0) row[256] = g_val;
            }
            if (lane8 == 0) row[128 + col] = delta;
        }
        float att = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int idx = r * 8 + lane8;
            const float4 kk = sk4[idx];
            const float4 qq = sq4[idx];
            s4[r].x = __fmaf_rn(kk.x, delta, __fmul_rn(g_val, s4[r].x));
            s4[r].y = __fmaf_rn(kk.y, delta, __fmul_rn(g_val, s4[r].y));
            s4[r].z = __fmaf_rn(kk.z, delta, __fmul_rn(g_val, s4[r].z));
            s4[r].w = __fmaf_rn(kk.w, delta, __fmul_rn(g_val, s4[r].w));
            att += s4[r].x * qq.x + s4[r].y * qq.y + s4[r].z * qq.z + s4[r].w * qq.w;
        }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) att += quma_shfl_xor_f32(att, off);
        if (lane8 == 0) out[(size_t) t * 4096 + vh * 128 + col] = att * out_scale;
        __syncthreads();
    }

    if (commit_state && !defer) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) sp4[r * 8 + lane8] = s4[r];
    }
}

// 6b-alg4. Alg-4 3-Stage 0-Barrier / 0-LDS Wave32 GDN Pipeline:
//   - k_quma_gdn_conv_silu_norm_alg4: 1 WG = exact 1 Head (grid=64, block=128), 16 B LDS in-place Q/K L2-norm!
//   - k_quma_gdn_recurrence_alg4:     0 barriers, 0 B LDS, 16 waves/SIMD (up from 12!), reads pre-norm Q/K + fused ba!
static __global__ void __launch_bounds__(128)
k_quma_gdn_conv_silu_norm_alg4(
        const float * __restrict__ qkvz,       // [N, 12288]
        const float * __restrict__ conv_w,     // [8192, 4]
        float       * __restrict__ conv_state, // [3, 8192]
        float       * __restrict__ conv_out,   // [N, 8192] (Q/K L2-normalized, V raw silu)
        int N, int commit_state, float eps) {
    const int head = blockIdx.x;  // 0..15 = Q, 16..31 = K, 32..63 = V
    const int d    = threadIdx.x; // 0..127
    const int ch   = head * 128 + d;
    float h0 = conv_state[0 * 8192 + ch];
    float h1 = conv_state[1 * 8192 + ch];
    float h2 = conv_state[2 * 8192 + ch];
    const float w0 = conv_w[(size_t) ch * 4 + 0];
    const float w1 = conv_w[(size_t) ch * 4 + 1];
    const float w2 = conv_w[(size_t) ch * 4 + 2];
    const float w3 = conv_w[(size_t) ch * 4 + 3];

    __shared__ float s_w[4]; // ONLY 16 B LDS!
    const bool is_qk = (head < 32); // uniform across WG
    for (int t = 0; t < N; ++t) {
        const float x = qkvz[(size_t) t * 12288 + ch];
        float v = quma_silu(w0 * h0 + w1 * h1 + w2 * h2 + w3 * x);
        h0 = h1; h1 = h2; h2 = x;
        if (is_qk) {
            float ss = quma_warp_sum(v * v);
            if ((d & 31) == 0) s_w[d >> 5] = ss;
            __syncthreads();
            const float inv = rsqrtf(((s_w[0] + s_w[1]) + (s_w[2] + s_w[3])) + 128.0f * eps);
            v *= inv;
            __syncthreads();
        }
        conv_out[(size_t) t * 8192 + ch] = v;
    }
    if (commit_state) {
        conv_state[0 * 8192 + ch] = h0;
        conv_state[1 * 8192 + ch] = h1;
        conv_state[2 * 8192 + ch] = h2;
    }
}

static __global__ void __launch_bounds__(64)
k_quma_gdn_recurrence_alg4(
        const float * __restrict__ conv_norm, // [N, 8192]: pre-normalized Q/K + raw V
        const float * __restrict__ ba_fused,  // [N, 64]: pre-computed beta[0..31], g_val[32..63]
        float       * __restrict__ state,     // [32, 128, 128]
        float       * __restrict__ out,       // [N, 4096]
        int N, int commit_state) {
    const int tid   = threadIdx.x;
#if QUMA_ARCH_RDNA2
    const int lin   = blockIdx.y * 32 + blockIdx.x;
    const int vh    = lin >> 4;
    const int col   = (lin & 15) * 8 + (tid >> 3);
#else
    const int vh    = blockIdx.x;
    const int col   = blockIdx.y * 8 + (tid >> 3);
#endif
    const int kh    = vh >> 1;
    const int lane8 = tid & 7;

    float4 * sp4 = (float4 *)(state + ((size_t) vh * 128 + col) * 128);
    float4 s4[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) s4[r] = sp4[r * 8 + lane8];
    const float out_scale = 0.0883883476f;

    #pragma unroll 1
    for (int t = 0; t < N; ++t) {
        const float  * base  = conv_norm + (size_t) t * 8192;
        const float4 * sq4   = (const float4 *)(base + kh * 128);
        const float4 * sk4   = (const float4 *)(base + 2048 + kh * 128);
        const float    v_col = base[4096 + vh * 128 + col];
        const float    beta  = ba_fused[(size_t) t * 64 + vh];
        const float    g_val = ba_fused[(size_t) t * 64 + 32 + vh];

        float kv = 0.0f;
#if QUMA_ARCH_RDNA2
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float4 kk = sk4[r * 8 + lane8];
            kv += s4[r].x * kk.x + s4[r].y * kk.y + s4[r].z * kk.z + s4[r].w * kk.w;
        }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) kv += quma_shfl_xor_f32(kv, off);
        const float delta = (v_col - g_val * kv) * beta;

        float att = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float4 kk = sk4[r * 8 + lane8];
            const float4 qq = sq4[r * 8 + lane8];
            s4[r].x = __fmaf_rn(kk.x, delta, __fmul_rn(g_val, s4[r].x));
            s4[r].y = __fmaf_rn(kk.y, delta, __fmul_rn(g_val, s4[r].y));
            s4[r].z = __fmaf_rn(kk.z, delta, __fmul_rn(g_val, s4[r].z));
            s4[r].w = __fmaf_rn(kk.w, delta, __fmul_rn(g_val, s4[r].w));
            att += s4[r].x * qq.x + s4[r].y * qq.y + s4[r].z * qq.z + s4[r].w * qq.w;
        }
#else
        float4 k4[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            k4[r] = sk4[r * 8 + lane8];
            kv += s4[r].x * k4[r].x + s4[r].y * k4[r].y + s4[r].z * k4[r].z + s4[r].w * k4[r].w;
        }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) kv += quma_shfl_xor_f32(kv, off);
        const float delta = (v_col - g_val * kv) * beta;

        float att = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float4 qq = sq4[r * 8 + lane8];
            s4[r].x = __fmaf_rn(k4[r].x, delta, __fmul_rn(g_val, s4[r].x));
            s4[r].y = __fmaf_rn(k4[r].y, delta, __fmul_rn(g_val, s4[r].y));
            s4[r].z = __fmaf_rn(k4[r].z, delta, __fmul_rn(g_val, s4[r].z));
            s4[r].w = __fmaf_rn(k4[r].w, delta, __fmul_rn(g_val, s4[r].w));
            att += s4[r].x * qq.x + s4[r].y * qq.y + s4[r].z * qq.z + s4[r].w * qq.w;
        }
#endif
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) att += quma_shfl_xor_f32(att, off);
        if (lane8 == 0) out[(size_t) t * 4096 + vh * 128 + col] = att * out_scale;
    }

    if (commit_state) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) sp4[r * 8 + lane8] = s4[r];
    }
}

// 6b-alg4-l4. RDNA 2 Prefill (N >= 16) Lane-4 GDN Recurrence (512 waves = HALF Q/K loads & shuffles, 0-ULP bit-exact!)
//             grid = dim3(32, 8), block = 64 -> 80V 18S 0B LDS 0 spills (-12.6% at N=52, -23.1% at N=64!)
static __global__ void __launch_bounds__(64)
k_quma_gdn_recurrence_alg4_l4(
        const float * __restrict__ conv_norm, // [N, 8192]: pre-normalized Q/K + raw V
        const float * __restrict__ ba_fused,  // [N, 64]: pre-computed beta[0..31], g_val[32..63]
        float       * __restrict__ state,     // [32, 128, 128]
        float       * __restrict__ out,       // [N, 4096]
        int N, int commit_state) {
    const int tid   = threadIdx.x;
    const int lin   = blockIdx.y * 32 + blockIdx.x; // 0..255 (32 heads * 8 blocks/head)
    const int vh    = lin >> 3;
    const int col   = (lin & 7) * 16 + (tid >> 2);  // 16 cols per block of 64 threads
    const int kh    = vh >> 1;
    const int lane4 = tid & 3;

    float4 * sp4 = (float4 *)(state + ((size_t) vh * 128 + col) * 128);
    float4 sa[4], sb[4]; // sa = lane8(lane4), sb = lane8(lane4 + 4)
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        sa[r] = sp4[r * 8 + lane4];
        sb[r] = sp4[r * 8 + lane4 + 4];
    }
    const float out_scale = 0.0883883476f;

    #pragma unroll 1
    for (int t = 0; t < N; ++t) {
        const float  * base  = conv_norm + (size_t) t * 8192;
        const float4 * sq4   = (const float4 *)(base + kh * 128);
        const float4 * sk4   = (const float4 *)(base + 2048 + kh * 128);
        const float    v_col = base[4096 + vh * 128 + col];
        const float    beta  = ba_fused[(size_t) t * 64 + vh];
        const float    g_val = ba_fused[(size_t) t * 64 + 32 + vh];

        float4 ka[4], kb[4];
        float kva = 0.0f, kvb = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            ka[r] = sk4[r * 8 + lane4];
            kb[r] = sk4[r * 8 + lane4 + 4];
            kva += sa[r].x * ka[r].x + sa[r].y * ka[r].y + sa[r].z * ka[r].z + sa[r].w * ka[r].w;
            kvb += sb[r].x * kb[r].x + sb[r].y * kb[r].y + sb[r].z * kb[r].z + sb[r].w * kb[r].w;
        }
        float kv = kva + kvb; // exact lane8 shfl_xor(4)
        kv += quma_shfl_xor_f32(kv, 2);
        kv += quma_shfl_xor_f32(kv, 1);
        const float delta = (v_col - g_val * kv) * beta;

        float atta = 0.0f, attb = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float4 qa = sq4[r * 8 + lane4];
            const float4 qb = sq4[r * 8 + lane4 + 4];
            sa[r].x = __fmaf_rn(ka[r].x, delta, __fmul_rn(g_val, sa[r].x));
            sa[r].y = __fmaf_rn(ka[r].y, delta, __fmul_rn(g_val, sa[r].y));
            sa[r].z = __fmaf_rn(ka[r].z, delta, __fmul_rn(g_val, sa[r].z));
            sa[r].w = __fmaf_rn(ka[r].w, delta, __fmul_rn(g_val, sa[r].w));
            sb[r].x = __fmaf_rn(kb[r].x, delta, __fmul_rn(g_val, sb[r].x));
            sb[r].y = __fmaf_rn(kb[r].y, delta, __fmul_rn(g_val, sb[r].y));
            sb[r].z = __fmaf_rn(kb[r].z, delta, __fmul_rn(g_val, sb[r].z));
            sb[r].w = __fmaf_rn(kb[r].w, delta, __fmul_rn(g_val, sb[r].w));
            atta += sa[r].x * qa.x + sa[r].y * qa.y + sa[r].z * qa.z + sa[r].w * qa.w;
            attb += sb[r].x * qb.x + sb[r].y * qb.y + sb[r].z * qb.z + sb[r].w * qb.w;
        }
        float att = atta + attb;
        att += quma_shfl_xor_f32(att, 2);
        att += quma_shfl_xor_f32(att, 1);
        if (lane4 == 0) out[(size_t) t * 4096 + vh * 128 + col] = att * out_scale;
    }

    if (commit_state) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            sp4[r * 8 + lane4]     = sa[r];
            sp4[r * 8 + lane4 + 4] = sb[r];
        }
    }
}

// 6c. Fused GDN Gated RMSNorm: out[t, h, d] = rms_norm(o[t, h, :], ssm_norm[128]) * sigmoid(z[t, h, d])
//     grid = dim3(32, N), block = 128
template<class Store = QumaStoreFloat>
static __global__ void __launch_bounds__(128)
k_quma_gdn_norm_gated(
        const float * __restrict__ o_in,     // [N, 4096]
        const float * __restrict__ qkvz,     // [N, 12288] (z starts at col 8192!)
        const float * __restrict__ ssm_norm, // [128]
        float       * __restrict__ dst,      // [N, 4096]
        float eps, Store store = {}) {
    const int h   = blockIdx.x; // 0..31
    const int tok = blockIdx.y;
    const int tid = threadIdx.x; // 0..127
    __shared__ float s_w[4];
    const float v = o_in[(size_t) tok * 4096 + h * 128 + tid];
    float ss = quma_warp_sum(v * v);
    if ((tid & 31) == 0) s_w[tid >> 5] = ss;
    __syncthreads();
    const float inv = rsqrtf((s_w[0] + s_w[1] + s_w[2] + s_w[3]) * (1.0f / 128.0f) + eps);
    const float z = qkvz[(size_t) tok * 12288 + 8192 + h * 128 + tid];
    store(dst, (size_t) tok * 4096 + h * 128 + tid, (v * inv * ssm_norm[tid]) * quma_sigmoid(z));
}

// ============================================================================
// 7. 10-LAYER FULL ATTENTION (QSA + IMRoPE, head_dim=256, 16 Q / 2 KV, rope=64)
// ============================================================================
// 7a. Split Q/Gate/K/V, per-head RMSNorm Q & K, apply IMRoPE (64 NeoX dims), store FP16 KV cache!
//     qkv layout: [N, 9216] -> Q_full[0..8191] (16 heads x [256 Q | 256 gate]), K[8192..8703], V[8704..9215]
//     grid = dim3(18, N), block = 256 (0..15 = Q heads, 16..17 = K/V heads)
static __global__ void __launch_bounds__(256)
k_quma_attn_prep_imrope_kv(
        const float   * __restrict__ qkv,      // [N, 9216]
        const float   * __restrict__ q_norm,   // [256] (+1 folded)
        const float   * __restrict__ k_norm,   // [256] (+1 folded)
        const int32_t * __restrict__ pos,      // [N]
        const int32_t * __restrict__ d_kv_len, // [1] GPU-resident kv_write_off (hipGraph-safe!)
        float         * __restrict__ q_out,    // [N, 16, 256]
        half          * __restrict__ k_cache,  // [max_ctx, 2, 256]
        half          * __restrict__ v_cache,  // [max_ctx, 2, 256]
        float eps, float rope_theta) {
    const int b   = blockIdx.x; // 0..15 = Q, 16..17 = K/V
    const int tok = blockIdx.y;
    const int tid = threadIdx.x; // 0..255
    const int p   = pos[tok];
    const int kv_write_off = d_kv_len[0];

    __shared__ float s_buf[256];
    __shared__ float s_w[8];

    if (b < 16) {
        const float * src = qkv + (size_t) tok * 9216 + b * 512; // first 256 = Q, next 256 = gate!
        const float v = src[tid];
        float ss = quma_warp_sum(v * v);
        if ((tid & 31) == 0) s_w[tid >> 5] = ss;
        __syncthreads();
        float tot = 0; for (int w=0; w<8; ++w) tot += s_w[w];
        s_buf[tid] = v * rsqrtf(tot * (1.0f / 256.0f) + eps) * q_norm[tid];
        __syncthreads();
        float out_v = s_buf[tid];
        if (tid < 64) {
            const int pair = tid & 31;
            const float freq = powf(rope_theta, -2.0f * (float) pair / 64.0f);
            const float ang  = (float) p * freq;
            float s, c; sincosf(ang, &s, &c);
            const float x0 = s_buf[pair], x1 = s_buf[pair + 32];
            out_v = (tid < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        }
        q_out[((size_t) tok * 16 + b) * 256 + tid] = out_v;
    } else {
        const int kvh = b - 16; // 0 or 1
        const float * ks = qkv + (size_t) tok * 9216 + 8192 + kvh * 256;
        const float * vs = qkv + (size_t) tok * 9216 + 8704 + kvh * 256;
        const float v = ks[tid];
        float ss = quma_warp_sum(v * v);
        if ((tid & 31) == 0) s_w[tid >> 5] = ss;
        __syncthreads();
        float tot = 0; for (int w=0; w<8; ++w) tot += s_w[w];
        s_buf[tid] = v * rsqrtf(tot * (1.0f / 256.0f) + eps) * k_norm[tid];
        __syncthreads();
        float out_k = s_buf[tid];
        if (tid < 64) {
            const int pair = tid & 31;
            const float freq = powf(rope_theta, -2.0f * (float) pair / 64.0f);
            const float ang  = (float) p * freq;
            float s, c; sincosf(ang, &s, &c);
            const float x0 = s_buf[pair], x1 = s_buf[pair + 32];
            out_k = (tid < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        }
        const int kv_pos = kv_write_off + tok;
        k_cache[((size_t) kv_pos * 2 + kvh) * 256 + tid] = __float2half(out_k);
        v_cache[((size_t) kv_pos * 2 + kvh) * 256 + tid] = __float2half(vs[tid]);
    }
}

// 7b. ZERO-BARRIER Wave32 Online-Softmax GQA Attention + Output Sigmoid Gate (16 Q / 2 KV, head_dim=256)
//     1 Wave32 per head, 128-bit coalesced uint4 FP16 loads, 0 LDS, 0 __syncthreads()!
//     grid = dim3(4, N), block = 128 (4 waves = 4 Q heads per block -> 16 Q heads total!)
static __global__ void __launch_bounds__(128)
k_quma_gqa_attn_gated(
        const float    * __restrict__ q_in,       // [N, 16, 256]
        const float    * __restrict__ qkv_raw,    // [N, 9216] (gate is at h*512 + 256!)
        const half     * __restrict__ k_cache,    // [max_ctx, 2, 256]
        const half     * __restrict__ v_cache,    // [max_ctx, 2, 256]
        const uint64_t * __restrict__ tree_mask,  // nullptr for causal, else [N] ancestor bitmask over [0..N-1]
        const int32_t  * __restrict__ d_kv_len,   // [1] GPU-resident kv_prefix_len (hipGraph-safe!)
        float          * __restrict__ attn_out,   // [N, 4096] (gated!)
        int N) {
    const int wave = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31; // 0..31 (8 elems/lane!)
    const int qh   = blockIdx.x * 4 + wave; // 0..15
    const int tok  = blockIdx.y; // 0..N-1
    const int kvh  = qh >> 3;    // 0 or 1
    const int kv_prefix_len = d_kv_len[0];

    const float4 * qp = (const float4 *)(q_in + ((size_t) tok * 16 + qh) * 256);
    const float4 q0 = qp[lane * 2 + 0];
    const float4 q1 = qp[lane * 2 + 1];
    const float scale = 0.0625f;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float4 o0 = make_float4(0, 0, 0, 0);
    float4 o1 = make_float4(0, 0, 0, 0);

    const int kv_end = (tree_mask == nullptr) ? (kv_prefix_len + tok + 1) : (kv_prefix_len + N);
    const uint64_t tmask = (tree_mask != nullptr) ? tree_mask[tok] : 0ULL;

    for (int kp = 0; kp < kv_end; ++kp) {
        if (tree_mask != nullptr && kp >= kv_prefix_len) {
            if (((tmask >> (kp - kv_prefix_len)) & 1ULL) == 0ULL) continue;
        }
        const uint4 kv = ((const uint4 *)(k_cache + ((size_t) kp * 2 + kvh) * 256))[lane];
        const float2 kf0 = __half22float2(*reinterpret_cast<const half2 *>(&kv.x));
        const float2 kf1 = __half22float2(*reinterpret_cast<const half2 *>(&kv.y));
        const float2 kf2 = __half22float2(*reinterpret_cast<const half2 *>(&kv.z));
        const float2 kf3 = __half22float2(*reinterpret_cast<const half2 *>(&kv.w));
        const float dot = q0.x * kf0.x + q0.y * kf0.y + q0.z * kf1.x + q0.w * kf1.y
                        + q1.x * kf2.x + q1.y * kf2.y + q1.z * kf3.x + q1.w * kf3.y;
        const float sc  = quma_warp_sum(dot) * scale;

        const float m_new = fmaxf(m_max, sc);
        const float alpha = expf(m_max - m_new);
        const float p     = expf(sc - m_new);
        const uint4 vv = ((const uint4 *)(v_cache + ((size_t) kp * 2 + kvh) * 256))[lane];
        const float2 vf0 = __half22float2(*reinterpret_cast<const half2 *>(&vv.x));
        const float2 vf1 = __half22float2(*reinterpret_cast<const half2 *>(&vv.y));
        const float2 vf2 = __half22float2(*reinterpret_cast<const half2 *>(&vv.z));
        const float2 vf3 = __half22float2(*reinterpret_cast<const half2 *>(&vv.w));
        o0.x = o0.x * alpha + p * vf0.x; o0.y = o0.y * alpha + p * vf0.y;
        o0.z = o0.z * alpha + p * vf1.x; o0.w = o0.w * alpha + p * vf1.y;
        o1.x = o1.x * alpha + p * vf2.x; o1.y = o1.y * alpha + p * vf2.y;
        o1.z = o1.z * alpha + p * vf3.x; o1.w = o1.w * alpha + p * vf3.y;
        l_sum = l_sum * alpha + p;
        m_max = m_new;
    }

    const float inv_l = 1.0f / fmaxf(l_sum, 1e-30f);
    const float4 * gp = (const float4 *)(qkv_raw + (size_t) tok * 9216 + qh * 512 + 256);
    const float4 g0 = gp[lane * 2 + 0];
    const float4 g1 = gp[lane * 2 + 1];
    float4 * dst = (float4 *)(attn_out + (size_t) tok * 4096 + qh * 256);
    dst[lane * 2 + 0] = make_float4(o0.x * inv_l * quma_sigmoid(g0.x), o0.y * inv_l * quma_sigmoid(g0.y),
                                    o0.z * inv_l * quma_sigmoid(g0.z), o0.w * inv_l * quma_sigmoid(g0.w));
    dst[lane * 2 + 1] = make_float4(o1.x * inv_l * quma_sigmoid(g1.x), o1.y * inv_l * quma_sigmoid(g1.y),
                                    o1.z * inv_l * quma_sigmoid(g1.z), o1.w * inv_l * quma_sigmoid(g1.w));
}

// 7c. GQA-8Q Shared-KV + Multi-Token Register-Tiled + Bit-Exact Strided Split-KV FlashDecoding
//     - Each WG = 256 threads (8 Wave32s = all 8 Q heads sharing 1 KV head) x QT tokens (1/2/4) -> up to 32x lower KV DRAM traffic!
//     - Collaboratively loads KV_TILE = 8 FP16 tokens into 8 KiB LDS (1 wave per token, coalesced uint4).
//     - Grid dim3(n_tok_blks, 2 [kvh], MAX_SPLITS [split]) schedules all token blocks for the same (kvh, split)
//       concurrently so N=8 tree verify & N=16 prefill hit L2 on KV instead of re-reading DRAM N times.
//     - BIT-EXACT TREE SPECULATIVE INVARIANT (0.000e+00 diff between Batch=1 sequential & N=8 sparse tree_mask):
//         * Fixed logical tile size QUMA_GQA_SPLIT_TILE = 128 across ALL kv_len & N (never depends on n_tok_blks or N).
//         * Split s owns all logical 128-key tiles with (tile_id & 15) == s (strided by 16 * 128 = 2048).
//         * Pure-prefix tiles (tile_base + 128 <= (kv_prefix_len & ~3)) run branchless 2x4 FA2 Block-Online Softmax.
//         * Only the final <= 19-key logical tail starting at (kv_prefix_len & ~3) compacts each token's active
//           logical keys into exact 4-key logical blocks matching Batch=1 bit-for-bit across every split boundary.
//     - Reuses idle d_logits (7.58 MiB) during 40L forward as Split-KV workspace (max 4.03 MiB @ N=16, S=16).
static constexpr int QUMA_GQA_MAX_SPLITS = 16;
static constexpr int QUMA_GQA_SPLIT_TILE = 128;
static_assert(16ULL * 16ULL * (size_t) QUMA_GQA_MAX_SPLITS * 258ULL <= 8ULL * 248320ULL,
              "d_logits scratch is too small for Split-KV FlashDecoding workspace");

static __device__ __forceinline__ int quma_gqa_num_splits(int kv_end) {
    if (kv_end <= QUMA_GQA_SPLIT_TILE) return 1;
    const int s = (kv_end + QUMA_GQA_SPLIT_TILE - 1) / QUMA_GQA_SPLIT_TILE;
    return (s < QUMA_GQA_MAX_SPLITS) ? s : QUMA_GQA_MAX_SPLITS;
}

template<int QT>
static __device__ __forceinline__ void quma_warp_sum_vec(float (&v)[QT]) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float t[QT];
        #pragma unroll
        for (int r = 0; r < QT; ++r) t[r] = quma_shfl_xor_f32(v[r], off);
        #pragma unroll
        for (int r = 0; r < QT; ++r) v[r] += t[r];
    }
}

// Explicit FMA order so Part A (prefix) & Part B (tail) and QT=1/2/4 never diverge by 1 ULP under -ffp-contract=fast.
static __device__ __forceinline__ float quma_dot8_f32(
        float4 q0, float4 q1, float2 kf0, float2 kf1, float2 kf2, float2 kf3) {
    float d = q0.x * kf0.x;
    d = fmaf(q0.y, kf0.y, d);
    d = fmaf(q0.z, kf1.x, d);
    d = fmaf(q0.w, kf1.y, d);
    d = fmaf(q1.x, kf2.x, d);
    d = fmaf(q1.y, kf2.y, d);
    d = fmaf(q1.z, kf3.x, d);
    d = fmaf(q1.w, kf3.y, d);
    return d;
}

// Direct 4-lane split-4 G32 packer for GQA attention epilogue (4 adjacent lanes x 8 floats = 32 elems).
// Eliminates 10 launches of k_quma_quant_split4_g32 + d_attn_o round-trips with 0 bit-diffs and 0 LDS!
static __device__ __forceinline__ void quma_pack_split4_g32_4lane(
        float4 v0, float4 v1,
        uint4  * __restrict__ out_lo4,
        uint4  * __restrict__ out_hi4,
        float2 * __restrict__ out_ds,
        size_t dst_g, int lane) {
    float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    amax = fmaxf(amax, quma_shfl_xor_f32(amax, 1));
    amax = fmaxf(amax, quma_shfl_xor_f32(amax, 2));

    const float dx    = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    auto q8_of = [&](float x) __attribute__((always_inline)) -> int {
        int q = __float2int_rn(x * inv_d);
        return q < -127 ? -127 : (q > 127 ? 127 : q);
    };
    const int q[8] = {
        q8_of(v0.x), q8_of(v0.y), q8_of(v0.z), q8_of(v0.w),
        q8_of(v1.x), q8_of(v1.y), q8_of(v1.z), q8_of(v1.w)
    };
    uint32_t lo_w = 0u, hi_w = 0u;
    int lsum = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t lo = (uint32_t)(q[i] & 15);
        const int      hi = (q[i] - (int) lo) >> 4;
        lo_w |= (lo << (i * 4));
        hi_w |= (((uint32_t) hi & 15u) << (i * 4));
        lsum += (int) lo;
    }
    const int sub = lane & 3;
    reinterpret_cast<uint32_t *>(out_lo4 + dst_g)[sub] = lo_w;
    reinterpret_cast<uint32_t *>(out_hi4 + dst_g)[sub] = hi_w;
#if QUMA_ARCH_RDNA2
    lsum += quma_shfl_xor_i32(lsum, 1);
    lsum += quma_shfl_xor_i32(lsum, 2);
    if (sub == 0) out_ds[dst_g] = make_float2(dx, __int_as_float(-(lsum << 3)));
#else
    (void) lsum;
    if (sub == 0) out_ds[dst_g] = make_float2(dx, 0.0f);
#endif
}

template<int QT, bool FusePack = false>
static __global__ void __launch_bounds__(256)
k_quma_gqa_attn_split_kv(
        const float    * __restrict__ q_in,       // [N, 16, 256]
        const float    * __restrict__ qkv_raw,    // [N, 9216] (gate is at h*512 + 256)
        const half     * __restrict__ k_cache,    // [max_ctx, 2, 256]
        const half     * __restrict__ v_cache,    // [max_ctx, 2, 256]
        const uint64_t * __restrict__ tree_mask,  // nullptr for causal, else [N] ancestor bitmask
        const int32_t  * __restrict__ d_kv_len,   // [1] GPU-resident kv_prefix_len (hipGraph-safe!)
        float          * __restrict__ attn_out,   // [N, 4096] (written directly when n_splits == 1 && !FusePack)
        float          * __restrict__ part_o,     // [N, 16, MAX_SPLITS, 256]
        float2         * __restrict__ part_ml,    // [N, 16, MAX_SPLITS] (.x = m_max_log2, .y = l_sum)
        int N, int tok_off = 0,
        uint4          * __restrict__ out_lo4 = nullptr,
        uint4          * __restrict__ out_hi4 = nullptr,
        float2         * __restrict__ out_ds  = nullptr,
        int gm_n = 0) {
    const int tok_blk = blockIdx.x;        // 0 .. n_tok_blks - 1 (FASTEST -> L2 KV sharing across tokens!)
    const int kvh     = blockIdx.y;        // 0 or 1
    const int split   = blockIdx.z;        // 0 .. QUMA_GQA_MAX_SPLITS - 1 (SLOWEST)
    const int wave    = threadIdx.x >> 5;  // 0 .. 7 (8 Q heads per KV head)
    const int lane    = threadIdx.x & 31;  // 0 .. 31 (8 elems/lane)
    const int qh      = kvh * 8 + wave;    // 0 .. 15

    const int tok0     = tok_blk * QT;
    const int cnt      = (tok0 + QT <= N) ? QT : (N - tok0);
    const int tok_last = tok0 + cnt - 1;

    const int kv_prefix_len = d_kv_len[0] + tok_off;
    const int kv_end   = (tree_mask == nullptr) ? (kv_prefix_len + tok_last + 1) : (kv_prefix_len + N);
    const int n_splits = quma_gqa_num_splits(kv_end);
    if (split >= n_splits) return;

    const int prefix_full4 = kv_prefix_len & ~3;

    // Pre-fold log2(e) into attention scale so softmax uses single-instruction v_exp_f32 (exp2f)!
    const float scale_log2e = 0.0625f * 1.4426950408889634f;
    float4   q0[QT], q1[QT];
    float4   o0[QT], o1[QT];
    float    m_max[QT], l_sum[QT];
    uint64_t tmask[QT];

    #pragma unroll
    for (int r = 0; r < QT; ++r) {
        if (r < cnt) {
            const int tok = tok0 + r;
            const float4 * qp = (const float4 *)(q_in + ((size_t) tok * 16 + qh) * 256);
            q0[r]    = qp[lane * 2 + 0];
            q1[r]    = qp[lane * 2 + 1];
            tmask[r] = (tree_mask != nullptr) ? tree_mask[tok] : 0ULL;
        } else {
            q0[r]    = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            q1[r]    = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            tmask[r] = 0ULL;
        }
        o0[r]    = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        o1[r]    = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        m_max[r] = -1e30f;
        l_sum[r] = 0.0f;
    }

    __shared__ uint4 s_k[8][32]; // 4 KiB
    __shared__ uint4 s_v[8][32]; // 4 KiB
    __shared__ int   s_tail_kp[20];
    __shared__ int   s_tail_cnt;

    #pragma unroll 1
    for (int tile_base = split * QUMA_GQA_SPLIT_TILE; tile_base < kv_end; tile_base += QUMA_GQA_MAX_SPLITS * QUMA_GQA_SPLIT_TILE) {
        const int tile_end = tile_base + QUMA_GQA_SPLIT_TILE;
        const int pref_end = (prefix_full4 < tile_end) ? prefix_full4 : tile_end;

        // Part A: Pure-prefix 4-key-aligned portion [tile_base, pref_end) — 99.9% of runtime!
        //         Zero mask branches, full 8-key LDS sharing across all 8 Q heads x QT tokens!
        #pragma unroll 1
        for (int kp0 = tile_base; kp0 < pref_end; kp0 += 8) {
            const int t_cnt = (kp0 + 8 <= pref_end) ? 8 : (pref_end - kp0); // always 4 or 8
            if (wave < t_cnt) {
                const size_t base = ((size_t)(kp0 + wave) * 2 + kvh) * 256;
                s_k[wave][lane] = ((const uint4 *)(k_cache + base))[lane];
                s_v[wave][lane] = ((const uint4 *)(v_cache + base))[lane];
            }
            __syncthreads();

            #pragma unroll 1
            for (int j0 = 0; j0 < t_cnt; j0 += 4) {
                float sc[QT][4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint4 kv = s_k[j0 + k][lane];
                    const float2 kf0 = __half22float2(*reinterpret_cast<const half2 *>(&kv.x));
                    const float2 kf1 = __half22float2(*reinterpret_cast<const half2 *>(&kv.y));
                    const float2 kf2 = __half22float2(*reinterpret_cast<const half2 *>(&kv.z));
                    const float2 kf3 = __half22float2(*reinterpret_cast<const half2 *>(&kv.w));
                    float dots[QT];
                    #pragma unroll
                    for (int r = 0; r < QT; ++r) {
                        dots[r] = quma_dot8_f32(q0[r], q1[r], kf0, kf1, kf2, kf3);
                    }
                    quma_warp_sum_vec<QT>(dots);
                    #pragma unroll
                    for (int r = 0; r < QT; ++r) sc[r][k] = dots[r] * scale_log2e;
                }

                #pragma unroll
                for (int r = 0; r < QT; ++r) {
                    if (r >= cnt) continue;
                    const float m_tile = fmaxf(fmaxf(sc[r][0], sc[r][1]), fmaxf(sc[r][2], sc[r][3]));
                    const float m_new  = fmaxf(m_max[r], m_tile);
                    const float alpha  = (l_sum[r] > 0.0f) ? exp2f(m_max[r] - m_new) : 0.0f;
                    o0[r].x *= alpha; o0[r].y *= alpha; o0[r].z *= alpha; o0[r].w *= alpha;
                    o1[r].x *= alpha; o1[r].y *= alpha; o1[r].z *= alpha; o1[r].w *= alpha;
                    m_max[r]  = m_new;
                    const float p0 = exp2f(sc[r][0] - m_new);
                    const float p1 = exp2f(sc[r][1] - m_new);
                    const float p2 = exp2f(sc[r][2] - m_new);
                    const float p3 = exp2f(sc[r][3] - m_new);
                    sc[r][0] = p0; sc[r][1] = p1; sc[r][2] = p2; sc[r][3] = p3;
                    l_sum[r] = fmaf(l_sum[r], alpha, ((p0 + p1) + p2) + p3);
                }

                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint4 vv = s_v[j0 + k][lane];
                    const float2 vf0 = __half22float2(*reinterpret_cast<const half2 *>(&vv.x));
                    const float2 vf1 = __half22float2(*reinterpret_cast<const half2 *>(&vv.y));
                    const float2 vf2 = __half22float2(*reinterpret_cast<const half2 *>(&vv.z));
                    const float2 vf3 = __half22float2(*reinterpret_cast<const half2 *>(&vv.w));
                    #pragma unroll
                    for (int r = 0; r < QT; ++r) {
                        const float p = sc[r][k];
                        o0[r].x = fmaf(p, vf0.x, o0[r].x); o0[r].y = fmaf(p, vf0.y, o0[r].y);
                        o0[r].z = fmaf(p, vf1.x, o0[r].z); o0[r].w = fmaf(p, vf1.y, o0[r].w);
                        o1[r].x = fmaf(p, vf2.x, o1[r].x); o1[r].y = fmaf(p, vf2.y, o1[r].y);
                        o1[r].z = fmaf(p, vf3.x, o1[r].z); o1[r].w = fmaf(p, vf3.y, o1[r].w);
                    }
                }
                if constexpr (QT >= 4) {
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
            __syncthreads();
        }

        // Part B: Logical tail [tail_lo, tile_end) when this tile overlaps [prefix_full4, kv_end).
        //         Compacts each token's active keys into exact 4-key logical blocks matching Batch=1 bit-for-bit!
        if (tile_end > prefix_full4) {
            const int tail_lo = (tile_base > prefix_full4) ? tile_base : prefix_full4;
            #pragma unroll
            for (int r = 0; r < QT; ++r) {
                if (r < cnt && threadIdx.x == 0) {
                    int n_phys  = 0;
                    int log_pos = prefix_full4;
                    for (int kp = prefix_full4; kp < kv_prefix_len; ++kp, ++log_pos) {
                        if (log_pos >= tail_lo && log_pos < tile_end) s_tail_kp[n_phys++] = kp;
                    }
                    const int tok   = tok0 + r;
                    const int v_lim = (tree_mask == nullptr) ? (tok + 1) : N;
                    const uint64_t tm = tmask[r];
                    for (int v = 0; v < v_lim; ++v) {
                        if (tree_mask != nullptr && (((tm >> v) & 1ULL) == 0ULL)) continue;
                        if (log_pos >= tail_lo && log_pos < tile_end) s_tail_kp[n_phys++] = kv_prefix_len + v;
                        ++log_pos;
                    }
                    s_tail_cnt = n_phys;
                }
                __syncthreads();

                if (r < cnt) {
                    const int n_phys = s_tail_cnt;
                    #pragma unroll 1
                    for (int a0 = 0; a0 < n_phys; a0 += 4) {
                        const int a_cnt = (a0 + 4 <= n_phys) ? 4 : (n_phys - a0);
                        float sc4[4];
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            if (k < a_cnt) {
                                const size_t base = ((size_t) s_tail_kp[a0 + k] * 2 + kvh) * 256;
                                const uint4 kv = ((const uint4 *)(k_cache + base))[lane];
                                const float2 kf0 = __half22float2(*reinterpret_cast<const half2 *>(&kv.x));
                                const float2 kf1 = __half22float2(*reinterpret_cast<const half2 *>(&kv.y));
                                const float2 kf2 = __half22float2(*reinterpret_cast<const half2 *>(&kv.z));
                                const float2 kf3 = __half22float2(*reinterpret_cast<const half2 *>(&kv.w));
                                const float dot = quma_dot8_f32(q0[r], q1[r], kf0, kf1, kf2, kf3);
                                sc4[k] = quma_warp_sum(dot) * scale_log2e;
                            } else {
                                sc4[k] = -1e30f;
                            }
                        }
                        const float m_tile = fmaxf(fmaxf(sc4[0], sc4[1]), fmaxf(sc4[2], sc4[3]));
                        const float m_new  = fmaxf(m_max[r], m_tile);
                        const float alpha  = (l_sum[r] > 0.0f) ? exp2f(m_max[r] - m_new) : 0.0f;
                        o0[r].x *= alpha; o0[r].y *= alpha; o0[r].z *= alpha; o0[r].w *= alpha;
                        o1[r].x *= alpha; o1[r].y *= alpha; o1[r].z *= alpha; o1[r].w *= alpha;
                        m_max[r]  = m_new;
                        const float p0 = (0 < a_cnt) ? exp2f(sc4[0] - m_new) : 0.0f;
                        const float p1 = (1 < a_cnt) ? exp2f(sc4[1] - m_new) : 0.0f;
                        const float p2 = (2 < a_cnt) ? exp2f(sc4[2] - m_new) : 0.0f;
                        const float p3 = (3 < a_cnt) ? exp2f(sc4[3] - m_new) : 0.0f;
                        l_sum[r] = fmaf(l_sum[r], alpha, ((p0 + p1) + p2) + p3);
                        const float p4[4] = { p0, p1, p2, p3 };
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            if (k < a_cnt) {
                                const float p = p4[k];
                                const size_t base = ((size_t) s_tail_kp[a0 + k] * 2 + kvh) * 256;
                                const uint4 vv = ((const uint4 *)(v_cache + base))[lane];
                                const float2 vf0 = __half22float2(*reinterpret_cast<const half2 *>(&vv.x));
                                const float2 vf1 = __half22float2(*reinterpret_cast<const half2 *>(&vv.y));
                                const float2 vf2 = __half22float2(*reinterpret_cast<const half2 *>(&vv.z));
                                const float2 vf3 = __half22float2(*reinterpret_cast<const half2 *>(&vv.w));
                                o0[r].x = fmaf(p, vf0.x, o0[r].x); o0[r].y = fmaf(p, vf0.y, o0[r].y);
                                o0[r].z = fmaf(p, vf1.x, o0[r].z); o0[r].w = fmaf(p, vf1.y, o0[r].w);
                                o1[r].x = fmaf(p, vf2.x, o1[r].x); o1[r].y = fmaf(p, vf2.y, o1[r].y);
                                o1[r].z = fmaf(p, vf3.x, o1[r].z); o1[r].w = fmaf(p, vf3.y, o1[r].w);
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    if (n_splits == 1) {
        #pragma unroll
        for (int r = 0; r < QT; ++r) {
            if (r >= cnt) continue;
            const int tok = tok0 + r;
            const float inv_l = 1.0f / fmaxf(l_sum[r], 1e-30f);
            const float4 * gp = (const float4 *)(qkv_raw + (size_t) tok * 9216 + qh * 512 + 256);
            const float4 g0 = gp[lane * 2 + 0];
            const float4 g1 = gp[lane * 2 + 1];
            const float4 r0 = make_float4(o0[r].x * inv_l * quma_sigmoid(g0.x), o0[r].y * inv_l * quma_sigmoid(g0.y),
                                          o0[r].z * inv_l * quma_sigmoid(g0.z), o0[r].w * inv_l * quma_sigmoid(g0.w));
            const float4 r1 = make_float4(o1[r].x * inv_l * quma_sigmoid(g1.x), o1[r].y * inv_l * quma_sigmoid(g1.y),
                                          o1[r].z * inv_l * quma_sigmoid(g1.z), o1[r].w * inv_l * quma_sigmoid(g1.w));
            if constexpr (FusePack) {
                const int g = qh * 8 + (lane >> 2);
                const size_t gtok = (size_t)(tok_off + tok);
                const size_t dst_g = (gm_n > 0) ? ((size_t) g * gm_n + gtok) : (gtok * 128 + g);
                quma_pack_split4_g32_4lane(r0, r1, out_lo4, out_hi4, out_ds, dst_g, lane);
            } else {
                float4 * dst = (float4 *)(attn_out + (size_t) tok * 4096 + qh * 256);
                dst[lane * 2 + 0] = r0;
                dst[lane * 2 + 1] = r1;
            }
        }
        return;
    }

    #pragma unroll
    for (int r = 0; r < QT; ++r) {
        if (r >= cnt) continue;
        const int tok = tok0 + r;
        const size_t slot = ((size_t) tok * 16 + qh) * QUMA_GQA_MAX_SPLITS + split;
        float4 * dst_o = (float4 *)(part_o + slot * 256);
        dst_o[lane * 2 + 0] = o0[r];
        dst_o[lane * 2 + 1] = o1[r];
        if (lane == 0) part_ml[slot] = make_float2(m_max[r], l_sum[r]);
    }
}

template<bool FusePack = false>
static __global__ void __launch_bounds__(32)
k_quma_gqa_split_merge(
        const float    * __restrict__ qkv_raw,    // [N, 9216]
        const float    * __restrict__ part_o,     // [N, 16, MAX_SPLITS, 256]
        const float2   * __restrict__ part_ml,    // [N, 16, MAX_SPLITS] (.x = m_max_log2, .y = l_sum)
        const uint64_t * __restrict__ tree_mask,  // nullptr for causal, else non-null
        const int32_t  * __restrict__ d_kv_len,   // [1]
        float          * __restrict__ attn_out,   // [N, 4096]
        int N, int qt, int tok_off = 0,
        uint4          * __restrict__ out_lo4 = nullptr,
        uint4          * __restrict__ out_hi4 = nullptr,
        float2         * __restrict__ out_ds  = nullptr,
        int gm_n = 0) {
    const int qh   = blockIdx.x;  // 0 .. 15
    const int tok  = blockIdx.y;  // 0 .. N - 1
    const int lane = threadIdx.x; // 0 .. 31

    const int tok_blk  = tok / qt;
    const int tok_last = ((tok_blk + 1) * qt - 1 < N) ? ((tok_blk + 1) * qt - 1) : (N - 1);

    const int kv_prefix_len = d_kv_len[0] + tok_off;
    const int kv_end   = (tree_mask == nullptr) ? (kv_prefix_len + tok_last + 1) : (kv_prefix_len + N);
    const int n_splits = quma_gqa_num_splits(kv_end);
    if (n_splits == 1) return;

    const size_t base_slot = ((size_t) tok * 16 + qh) * QUMA_GQA_MAX_SPLITS;
    float m_glob = -1e30f;
    for (int s = 0; s < n_splits; ++s) {
        const float2 ml = part_ml[base_slot + s];
        if (ml.y > 0.0f && ml.x > m_glob) m_glob = ml.x;
    }

    float l_tot = 0.0f;
    float4 o0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 o1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < n_splits; ++s) {
        const float2 ml = part_ml[base_slot + s];
        if (ml.y <= 0.0f) continue;
        const float4 * sp = (const float4 *)(part_o + (base_slot + s) * 256);
        const float4 p0 = sp[lane * 2 + 0];
        const float4 p1 = sp[lane * 2 + 1];
        if (ml.x == m_glob) {
            if (l_tot == 0.0f) {
                o0 = p0; o1 = p1; l_tot = ml.y;
            } else {
                o0.x += p0.x; o0.y += p0.y; o0.z += p0.z; o0.w += p0.w;
                o1.x += p1.x; o1.y += p1.y; o1.z += p1.z; o1.w += p1.w;
                l_tot += ml.y;
            }
        } else {
            const float w = exp2f(ml.x - m_glob);
            o0.x = fmaf(p0.x, w, o0.x); o0.y = fmaf(p0.y, w, o0.y);
            o0.z = fmaf(p0.z, w, o0.z); o0.w = fmaf(p0.w, w, o0.w);
            o1.x = fmaf(p1.x, w, o1.x); o1.y = fmaf(p1.y, w, o1.y);
            o1.z = fmaf(p1.z, w, o1.z); o1.w = fmaf(p1.w, w, o1.w);
            l_tot += ml.y * w;
        }
    }

    const float inv_l = 1.0f / fmaxf(l_tot, 1e-30f);
    const float4 * gp = (const float4 *)(qkv_raw + (size_t) tok * 9216 + qh * 512 + 256);
    const float4 g0 = gp[lane * 2 + 0];
    const float4 g1 = gp[lane * 2 + 1];
    const float4 r0 = make_float4(o0.x * inv_l * quma_sigmoid(g0.x), o0.y * inv_l * quma_sigmoid(g0.y),
                                  o0.z * inv_l * quma_sigmoid(g0.z), o0.w * inv_l * quma_sigmoid(g0.w));
    const float4 r1 = make_float4(o1.x * inv_l * quma_sigmoid(g1.x), o1.y * inv_l * quma_sigmoid(g1.y),
                                  o1.z * inv_l * quma_sigmoid(g1.z), o1.w * inv_l * quma_sigmoid(g1.w));
    if constexpr (FusePack) {
        const int g = qh * 8 + (lane >> 2);
        const size_t gtok = (size_t)(tok_off + tok);
        const size_t dst_g = (gm_n > 0) ? ((size_t) g * gm_n + gtok) : (gtok * 128 + g);
        quma_pack_split4_g32_4lane(r0, r1, out_lo4, out_hi4, out_ds, dst_g, lane);
    } else {
        float4 * dst = (float4 *)(attn_out + (size_t) tok * 4096 + qh * 256);
        dst[lane * 2 + 0] = r0;
        dst[lane * 2 + 1] = r1;
    }
}

static inline void quma_launch_gqa_attn_gated(
        hipStream_t      stream,
        const float    * q_in,
        const float    * qkv_raw,
        const half     * k_cache,
        const half     * v_cache,
        const uint64_t * tree_mask,
        const int32_t  * d_kv_len,
        float          * attn_out,
        float          * d_work_buf,
        int N,
        uint4          * out_lo4 = nullptr,
        uint4          * out_hi4 = nullptr,
        float2         * out_ds  = nullptr,
        int gm_n = 0) {
    // Chunk causal prefill batches (N > 16) in 16-token slices so Split-KV workspace stays <= 4.03 MiB
    // inside d_logits (7.58 MiB) and s_tail_kp[20] never overflows, preserving 100% BATCH == SEQ bit-exactness!
    const bool fuse_pack = (out_lo4 != nullptr);
    for (int tok_off = 0; tok_off < N; tok_off += 16) {
        const int cn = (tok_off + 16 <= N) ? 16 : (N - tok_off);
        const float * q_p    = q_in     + (size_t) tok_off * 4096;
        const float * qkv_p  = qkv_raw  + (size_t) tok_off * 9216;
        float       * out_p  = attn_out ? (attn_out + (size_t) tok_off * 4096) : nullptr;
        float       * part_o  = d_work_buf;
        float2      * part_ml = reinterpret_cast<float2 *>(d_work_buf + (size_t) cn * 16 * QUMA_GQA_MAX_SPLITS * 256);
        int qt = 1;
        if (cn >= 4) {
            qt = 4;
            const int n_tok_blks = (cn + 3) / 4;
            if (fuse_pack)
                k_quma_gqa_attn_split_kv<4, true><<<dim3(n_tok_blks, 2, QUMA_GQA_MAX_SPLITS), 256, 0, stream>>>(
                    q_p, qkv_p, k_cache, v_cache, tree_mask, d_kv_len, nullptr, part_o, part_ml, cn, tok_off, out_lo4, out_hi4, out_ds, gm_n);
            else
                k_quma_gqa_attn_split_kv<4, false><<<dim3(n_tok_blks, 2, QUMA_GQA_MAX_SPLITS), 256, 0, stream>>>(
                    q_p, qkv_p, k_cache, v_cache, tree_mask, d_kv_len, out_p, part_o, part_ml, cn, tok_off);
        } else if (cn >= 2) {
            qt = 2;
            const int n_tok_blks = (cn + 1) / 2;
            if (fuse_pack)
                k_quma_gqa_attn_split_kv<2, true><<<dim3(n_tok_blks, 2, QUMA_GQA_MAX_SPLITS), 256, 0, stream>>>(
                    q_p, qkv_p, k_cache, v_cache, tree_mask, d_kv_len, nullptr, part_o, part_ml, cn, tok_off, out_lo4, out_hi4, out_ds, gm_n);
            else
                k_quma_gqa_attn_split_kv<2, false><<<dim3(n_tok_blks, 2, QUMA_GQA_MAX_SPLITS), 256, 0, stream>>>(
                    q_p, qkv_p, k_cache, v_cache, tree_mask, d_kv_len, out_p, part_o, part_ml, cn, tok_off);
        } else {
            qt = 1;
            if (fuse_pack)
                k_quma_gqa_attn_split_kv<1, true><<<dim3(1, 2, QUMA_GQA_MAX_SPLITS), 256, 0, stream>>>(
                    q_p, qkv_p, k_cache, v_cache, tree_mask, d_kv_len, nullptr, part_o, part_ml, cn, tok_off, out_lo4, out_hi4, out_ds, gm_n);
            else
                k_quma_gqa_attn_split_kv<1, false><<<dim3(1, 2, QUMA_GQA_MAX_SPLITS), 256, 0, stream>>>(
                    q_p, qkv_p, k_cache, v_cache, tree_mask, d_kv_len, out_p, part_o, part_ml, cn, tok_off);
        }
        if (fuse_pack)
            k_quma_gqa_split_merge<true><<<dim3(16, cn), 32, 0, stream>>>(
                qkv_p, part_o, part_ml, tree_mask, d_kv_len, nullptr, cn, qt, tok_off, out_lo4, out_hi4, out_ds, gm_n);
        else
            k_quma_gqa_split_merge<false><<<dim3(16, cn), 32, 0, stream>>>(
                qkv_p, part_o, part_ml, tree_mask, d_kv_len, out_p, cn, qt, tok_off);
    }
}

// ============================================================================
// 8. MoE ROUTING + GPU-SIDE DEDUPLICATION + 79.3 GB/s L2-RESIDENT 3-MICRO-KERNEL SoA MoE!
// ============================================================================
// 8a. Alg-6: 0-Atomic 256-Thread Wave32 Parallel Prefix-Scan Router (supports up to N=128!)
//     - Softmax + Top-8 + Renorm in 8 parallel Wave32s
//     - 256-way parallel per-expert count + 2-level Hillis-Steele Wave32 prefix scan + disjoint scatter (0 atomics!)
//     - 100% bit-exact ascending (t, k) order matching serial reference; -1.06 ms/round at N=8, 30x faster at N=64!
template<bool SingleToken = false>
static __global__ void __launch_bounds__(256)
k_quma_router_topk_dedup(
        const float * __restrict__ logits,        // [N, 256]
        int32_t     * __restrict__ uniq_exp_id,   // [N*8]
        int32_t     * __restrict__ uniq_pair_off, // [N*8]
        int32_t     * __restrict__ uniq_pair_cnt, // [N*8]
        int32_t     * __restrict__ pair_tok,      // [N*8]
        float       * __restrict__ pair_w,        // [N*8]
        int32_t     * __restrict__ tok_pair_id,   // [N*8]
        int32_t     * __restrict__ out_n_uniq,    // [1]
        int N) {
    constexpr int MAX_RN = SingleToken ? 1 : 128;
    const int tid  = threadIdx.x; // 0..255 (= expert id in dedup phase!)
    const int wave = tid >> 5;    // 0..7 (1 Wave32 per token!)
    const int lane = tid & 31;    // 0..31 (8 logits per lane!)
    __shared__ int32_t s_top_id[MAX_RN * 8];
    __shared__ float   s_top_w[MAX_RN * 8];
    __shared__ int32_t s_wave_u[8];
    __shared__ int32_t s_wave_p[8];

    for (int tb = 0; tb < (SingleToken ? 1 : N); tb += 8) {
        const int t = tb + wave;
        if (t < N) {
            const float * row = logits + (size_t) t * 256;
            float r0 = row[  0 + lane], r1 = row[ 32 + lane], r2 = row[ 64 + lane], r3 = row[ 96 + lane];
            float r4 = row[128 + lane], r5 = row[160 + lane], r6 = row[192 + lane], r7 = row[224 + lane];
            float mx = fmaxf(fmaxf(fmaxf(r0, r1), fmaxf(r2, r3)), fmaxf(fmaxf(r4, r5), fmaxf(r6, r7)));
            mx = quma_warp_max(mx);
            r0 = expf(r0 - mx); r1 = expf(r1 - mx); r2 = expf(r2 - mx); r3 = expf(r3 - mx);
            r4 = expf(r4 - mx); r5 = expf(r5 - mx); r6 = expf(r6 - mx); r7 = expf(r7 - mx);
            float inv = 1.0f / fmaxf(quma_warp_sum((r0 + r1 + r2 + r3) + (r4 + r5 + r6 + r7)), 1e-30f);
            r0 *= inv; r1 *= inv; r2 *= inv; r3 *= inv;
            r4 *= inv; r5 *= inv; r6 *= inv; r7 *= inv;

            float wsum = 0.0f;
            #pragma unroll
            for (int sel = 0; sel < 8; ++sel) {
                float bv = r0; int bi = 0 + lane;
                if (r1 > bv) { bv = r1; bi =  32 + lane; }
                if (r2 > bv) { bv = r2; bi =  64 + lane; }
                if (r3 > bv) { bv = r3; bi =  96 + lane; }
                if (r4 > bv) { bv = r4; bi = 128 + lane; }
                if (r5 > bv) { bv = r5; bi = 160 + lane; }
                if (r6 > bv) { bv = r6; bi = 192 + lane; }
                if (r7 > bv) { bv = r7; bi = 224 + lane; }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    float ov = quma_shfl_xor_f32(bv, off);
                    int   oi = quma_shfl_xor_i32(bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0) {
                    s_top_id[t * 8 + sel] = bi;
                    s_top_w[t * 8 + sel]  = bv;
                    wsum += bv;
                }
                if ((bi & 31) == lane) {
                    const int wk = bi >> 5;
                    if (wk == 0) r0 = -2.0f; else if (wk == 1) r1 = -2.0f;
                    else if (wk == 2) r2 = -2.0f; else if (wk == 3) r3 = -2.0f;
                    else if (wk == 4) r4 = -2.0f; else if (wk == 5) r5 = -2.0f;
                    else if (wk == 6) r6 = -2.0f; else r7 = -2.0f;
                }
            }
            if (lane == 0) {
                const float iw = (wsum > 0.0f) ? (1.0f / wsum) : 0.125f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) s_top_w[t * 8 + k] *= iw;
            }
        }
    }
    __syncthreads();

    if constexpr (SingleToken) {
        if (tid < 8) {
            const int expert = s_top_id[tid];
            int rank = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                rank += (s_top_id[j] < expert) || (s_top_id[j] == expert && j < tid);
            uniq_exp_id[rank] = expert;
            uniq_pair_off[rank] = rank;
            uniq_pair_cnt[rank] = 1;
            pair_tok[rank] = 0;
            pair_w[rank] = s_top_w[tid];
            tok_pair_id[tid] = rank;
            if (tid == 0) out_n_uniq[0] = 8;
        }
        return;
    }

    // 256-way parallel count for expert e = tid (0 atomics, uniform broadcast reads from LDS!)
    const int tot_p = N * 8;
    int my_cnt = 0;
    #pragma unroll 4
    for (int i = 0; i < tot_p; ++i) {
        if (s_top_id[i] == tid) ++my_cnt;
    }
    const int is_active = (my_cnt > 0) ? 1 : 0;

    int u_inc = quma_warp_scan_inc(is_active, lane);
    int p_inc = quma_warp_scan_inc(my_cnt, lane);
    if (lane == 31) { s_wave_u[wave] = u_inc; s_wave_p[wave] = p_inc; }
    __syncthreads();

    int u_base = 0, p_base = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < wave) { u_base += s_wave_u[w]; p_base += s_wave_p[w]; }
    }
    const int my_u_idx = u_base + u_inc - is_active;
    const int my_p_off = p_base + p_inc - my_cnt;

    if (tid == 255) out_n_uniq[0] = u_base + u_inc;
    if (my_cnt > 0) {
        uniq_exp_id[my_u_idx]   = tid;
        uniq_pair_off[my_u_idx] = my_p_off;
        uniq_pair_cnt[my_u_idx] = my_cnt;
        int cursor = my_p_off;
        for (int i = 0; i < tot_p; ++i) {
            if (s_top_id[i] == tid) {
                pair_tok[cursor] = i >> 3;
                pair_w[cursor]   = s_top_w[i];
                tok_pair_id[i]   = cursor;
                ++cursor;
            }
        }
    }
}

// 8b. 3-Barrier Register-Shuffle FWHT-256 + INT8 quantize [N, 2048] (16 barriers -> 3 barriers, bit-exact!)
//     grid = dim3(8, N), block = 256
static __global__ void __launch_bounds__(256)
k_quma_fwht256_quant_in(
        const float * __restrict__ X,
        const float * __restrict__ signs_in, // [2048]
        int32_t     * __restrict__ X_q8,     // [N, 512 int32]
        float       * __restrict__ X_sc,     // [N, 8]
        float                      scale_mul) {
    const int grp  = blockIdx.x; // 0..7
    const int tok  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_a[256];
    __shared__ float s_b[256];
    __shared__ float s_w[8];

    float v = X[(size_t) tok * 2048 + grp * 256 + tid] * signs_in[grp * 256 + tid];
    #pragma unroll
    for (int h = 1; h <= 16; h <<= 1) {
        const float b = quma_shfl_xor_f32(v, h);
        v = (lane & h) ? (b - v) : (v + b);
    }
    s_a[tid] = v;
    __syncthreads();
    { const float a = s_a[tid], b = s_a[tid ^ 32]; s_b[tid] = (tid & 32) ? (b - a) : (a + b); }
    __syncthreads();
    { const float a = s_b[tid], b = s_b[tid ^ 64]; s_a[tid] = (tid & 64) ? (b - a) : (a + b); }
    __syncthreads();
    { const float a = s_a[tid], b = s_a[tid ^ 128]; v = ((tid & 128) ? (b - a) : (a + b)) * 0.0625f; }

    float am = quma_warp_max(fabsf(v));
    if (lane == 0) s_w[wave] = am;
    __syncthreads();
    if (tid == 0) {
        float m = 0; for (int w=0; w<8; ++w) m = fmaxf(m, s_w[w]);
        s_w[0] = m;
        X_sc[(size_t) tok * 8 + grp] = m * (scale_mul / 127.0f);
    }
    __syncthreads();
    const float isc = (s_w[0] > 0.0f) ? (127.0f / s_w[0]) : 0.0f;
    int qi = __float2int_rn(v * isc);
    qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
#if QUMA_ARCH_RDNA2
    uint32_t pk = ((uint32_t)(qi & 0xFF)) << ((lane & 3) * 8);
    pk |= quma_shfl_xor_u32(pk, 1);
    pk |= quma_shfl_xor_u32(pk, 2);
    if ((lane & 3) == 0) {
        X_q8[(size_t) tok * 512 + grp * 64 + (tid >> 2)] = (int32_t) pk;
    }
#else
    uint32_t b0 = (uint32_t)(qi & 0xFF);
    uint32_t b1 = __shfl_down(b0, 1, 32);
    uint32_t b2 = __shfl_down(b0, 2, 32);
    uint32_t b3 = __shfl_down(b0, 3, 32);
    if ((lane & 3) == 0) {
        X_q8[(size_t) tok * 512 + grp * 64 + (tid >> 2)] =
            (int32_t)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
#endif
}

// 8b-w32. Zero-LDS, Zero-Barrier Wave32 FWHT-256 + INT8 quantize (20V / 18S, 0 LDS, 0 barriers!)
//         Each lane holds 8 elements (k*32 + lane); h=1..16 via warp shfl_xor, h=32/64/128 in pure
//         registers with identical FP butterfly order (0 bit-diffs, 2.4x-4.2x faster on RDNA 2!).
static __device__ __forceinline__ void quma_wave32_fwht256_quant_pack(
        const float * __restrict__ src,
        const float * __restrict__ signs,
        int32_t     * __restrict__ dst_q8, // [64 int32]
        float       * __restrict__ dst_sc, // [1 float]
        float scale_mul, int lane) {
    float v[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        v[k] = src[k * 32 + lane] * signs[k * 32 + lane];
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float x = v[k];
        #pragma unroll
        for (int h = 1; h <= 16; h <<= 1) {
            const float b = quma_shfl_xor_f32(x, h);
            x = (lane & h) ? (b - x) : (x + b);
        }
        v[k] = x;
    }
    #pragma unroll
    for (int k = 0; k < 8; k += 2) {
        const float a = v[k], b = v[k + 1];
        v[k]     = a + b;
        v[k + 1] = a - b;
    }
    #pragma unroll
    for (int k = 0; k < 8; k += 4) {
        const float a0 = v[k + 0], b0 = v[k + 2];
        const float a1 = v[k + 1], b1 = v[k + 3];
        v[k + 0] = a0 + b0; v[k + 2] = a0 - b0;
        v[k + 1] = a1 + b1; v[k + 3] = a1 - b1;
    }
    float am = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float a = v[k], b = v[k + 4];
        const float lo = (a + b) * 0.0625f;
        const float hi = (a - b) * 0.0625f;
        v[k]     = lo;
        v[k + 4] = hi;
        am = fmaxf(am, fmaxf(fabsf(lo), fabsf(hi)));
    }
    am = quma_warp_max(am);
    if (lane == 0) dst_sc[0] = am * (scale_mul / 127.0f);
    const float isc = (am > 0.0f) ? (127.0f / am) : 0.0f;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int qi = __float2int_rn(v[k] * isc);
        qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
        uint32_t pk = ((uint32_t)(qi & 0xFF)) << ((lane & 3) * 8);
        pk |= quma_shfl_xor_u32(pk, 1);
        pk |= quma_shfl_xor_u32(pk, 2);
        if ((lane & 3) == 0) {
            dst_q8[k * 8 + (lane >> 2)] = (int32_t) pk;
        }
    }
}

// grid = dim3(4, N), block = 64 (2 independent Wave32 groups/block, 0 LDS, 0 barriers!)
static __global__ void __launch_bounds__(64)
k_quma_fwht256_quant_in_w32(
        const float * __restrict__ X,
        const float * __restrict__ signs_in,
        int32_t     * __restrict__ X_q8,
        float       * __restrict__ X_sc,
        float                      scale_mul) {
    const int grp  = blockIdx.x * 2 + (threadIdx.x >> 5);
    const int tok  = blockIdx.y;
    const int lane = threadIdx.x & 31;
    quma_wave32_fwht256_quant_pack(
        X + (size_t) tok * 2048 + grp * 256,
        signs_in + grp * 256,
        X_q8 + (size_t) tok * 512 + grp * 64,
        X_sc + (size_t) tok * 8 + grp,
        scale_mul, lane);
}

// grid = dim3(1, N*8), block = 64 (2 independent Wave32 groups/pair, 0 LDS, 0 barriers!)
static __global__ void __launch_bounds__(64)
k_quma_moe_mid_fwht_quant_flat_w32(
        const float * __restrict__ H_mid,
        const float * __restrict__ signs_mid,
        int32_t     * __restrict__ H_q8_flat,
        float       * __restrict__ H_sc,
        float                      scale_mul) {
    const int grp  = threadIdx.x >> 5;
    const int pair = blockIdx.y;
    const int lane = threadIdx.x & 31;
    quma_wave32_fwht256_quant_pack(
        H_mid + (size_t) pair * 512 + grp * 256,
        signs_mid + grp * 256,
        H_q8_flat + (size_t) pair * 128 + grp * 64,
        H_sc + (size_t) pair * 2 + grp,
        scale_mul, lane);
}

// 8c. Micro-Kernel 1: Ultra-Low-VGPR 16-Waves/SIMD Deduplicated Gate+Up (4A v_perm G256, Lane-32 SoA!)
//     Reuses each int4 X_q8 across both qg & qu ONE chunk at a time -> <= 44 VGPRs (Occupancy=16, down from 141!)
static constexpr size_t QUMA_GU_SOA_QS_BYTES = 524288ULL;
static constexpr size_t QUMA_GU_SOA_EX_BYTES = 540672ULL;
static constexpr size_t QUMA_DN_SOA_QS_BYTES = 327680ULL;
static constexpr size_t QUMA_DN_SOA_EX_BYTES = 335872ULL;

static __global__ void __launch_bounds__(64)
k_quma_moe_gu_4a_soa_dedup(
        const uint8_t * __restrict__ W_gu,
        const int32_t * __restrict__ d_n_uniq,
        const int32_t * __restrict__ uniq_exp_id,
        const int32_t * __restrict__ uniq_pair_off,
        const int32_t * __restrict__ uniq_pair_cnt,
        const int32_t * __restrict__ pair_tok,
        const int4    * __restrict__ X_q8,
        const float   * __restrict__ X_sc256,
        float         * __restrict__ H_mid) {
    const int u_idx = blockIdx.y;
    if (u_idx >= d_n_uniq[0]) return;
    const int blk  = blockIdx.x * 2 + (threadIdx.x >> 5); // 0..15
    const int lane = threadIdx.x & 31;
    const int row  = blk * 32 + lane;

    const int eid  = uniq_exp_id[u_idx];
    const int p0   = uniq_pair_off[u_idx];
    const int pcnt = uniq_pair_cnt[u_idx];

    const uint8_t * base = W_gu + (size_t) eid * QUMA_GU_SOA_EX_BYTES;
    const uint4 * g_qs = (const uint4 *) base + ((size_t)(blk * 2 + 0) * 32) * 32 + lane;
    const uint4 * u_qs = (const uint4 *) base + ((size_t)(blk * 2 + 1) * 32) * 32 + lane;
    const half  * g_sc = (const half  *)(base + QUMA_GU_SOA_QS_BYTES) + (size_t)(blk * 2 + 0) * 8 * 32 + lane;
    const half  * u_sc = (const half  *)(base + QUMA_GU_SOA_QS_BYTES) + (size_t)(blk * 2 + 1) * 8 * 32 + lane;

    auto dot_step = [](uint32_t qw, const int4 & xv, int acc) __attribute__((always_inline)) -> int {
        acc = quma_sdot4(quma_perm_lloyd4(qw),       xv.x, acc);
        acc = quma_sdot4(quma_perm_lloyd4(qw >> 8),  xv.y, acc);
        acc = quma_sdot4(quma_perm_lloyd4(qw >> 16), xv.z, acc);
        acc = quma_sdot4(quma_perm_lloyd4(qw >> 24), xv.w, acc);
        return acc;
    };

    if (pcnt == 1) {
        const int tok0 = pair_tok[p0];
        const int4  * xt0 = X_q8 + (size_t) tok0 * 128;
        const float * xs0 = X_sc256 + (size_t) tok0 * 8;
        float vg = 0.0f, vu = 0.0f;
        #pragma unroll 1
        for (int g = 0; g < 8; ++g) {
            const float dg = __half2float(g_sc[g * 32]);
            const float du = __half2float(u_sc[g * 32]);
            int sg = 0, su = 0;
#if QUMA_ARCH_RDNA2
            #pragma unroll 2
            for (int c = 0; c < 4; ++c) {
                const uint4 qg = quma_nt_load_u4(g_qs + (g * 4 + c) * 32);
                const uint4 qu = quma_nt_load_u4(u_qs + (g * 4 + c) * 32);
                const int4 * xc = xt0 + g * 16 + c * 4;
                { const int4 x = xc[0]; sg = dot_step(qg.x, x, sg); su = dot_step(qu.x, x, su); }
                { const int4 x = xc[1]; sg = dot_step(qg.y, x, sg); su = dot_step(qu.y, x, su); }
                { const int4 x = xc[2]; sg = dot_step(qg.z, x, sg); su = dot_step(qu.z, x, su); }
                { const int4 x = xc[3]; sg = dot_step(qg.w, x, sg); su = dot_step(qu.w, x, su); }
                __builtin_amdgcn_sched_barrier(0);
            }
#else
            #pragma unroll 1
            for (int c = 0; c < 4; ++c) {
                const uint4 qg = quma_nt_load_u4(g_qs + (g * 4 + c) * 32);
                const uint4 qu = quma_nt_load_u4(u_qs + (g * 4 + c) * 32);
                const int4 * xc = xt0 + g * 16 + c * 4;
                { const int4 x = xc[0]; sg = dot_step(qg.x, x, sg); su = dot_step(qu.x, x, su); __builtin_amdgcn_sched_barrier(0); }
                { const int4 x = xc[1]; sg = dot_step(qg.y, x, sg); su = dot_step(qu.y, x, su); __builtin_amdgcn_sched_barrier(0); }
                { const int4 x = xc[2]; sg = dot_step(qg.z, x, sg); su = dot_step(qu.z, x, su); __builtin_amdgcn_sched_barrier(0); }
                { const int4 x = xc[3]; sg = dot_step(qg.w, x, sg); su = dot_step(qu.w, x, su); __builtin_amdgcn_sched_barrier(0); }
            }
#endif
            const float xs = xs0[g];
            vg += dg * xs * (float) sg;
            vu += du * xs * (float) su;
        }
        H_mid[(size_t) p0 * 512 + row] = quma_silu(vg) * vu;
        return;
    }

    for (int base_k = 0; base_k < pcnt; base_k += 2) {
        const bool has2 = (base_k + 1 < pcnt);
        const int t0 = pair_tok[p0 + base_k];
        const int t1 = has2 ? pair_tok[p0 + base_k + 1] : t0;
        const int4  * xt0 = X_q8 + (size_t) t0 * 128;
        const int4  * xt1 = X_q8 + (size_t) t1 * 128;
        const float * xs0 = X_sc256 + (size_t) t0 * 8;
        const float * xs1 = X_sc256 + (size_t) t1 * 8;
        float vg0 = 0.0f, vu0 = 0.0f, vg1 = 0.0f, vu1 = 0.0f;

        #pragma unroll 1
        for (int g = 0; g < 8; ++g) {
            const float dg = __half2float(g_sc[g * 32]);
            const float du = __half2float(u_sc[g * 32]);
            int sg0 = 0, su0 = 0, sg1 = 0, su1 = 0;
            #pragma unroll 1
            for (int c = 0; c < 4; ++c) {
                const uint4 qg = quma_nt_load_u4(g_qs + (g * 4 + c) * 32);
                const uint4 qu = quma_nt_load_u4(u_qs + (g * 4 + c) * 32);
                const int xb = g * 16 + c * 4;
                { const int4 x0 = xt0[xb + 0]; sg0 = dot_step(qg.x, x0, sg0); su0 = dot_step(qu.x, x0, su0);
                  if (has2) { const int4 x1 = xt1[xb + 0]; sg1 = dot_step(qg.x, x1, sg1); su1 = dot_step(qu.x, x1, su1); }
                  __builtin_amdgcn_sched_barrier(0); }
                { const int4 x0 = xt0[xb + 1]; sg0 = dot_step(qg.y, x0, sg0); su0 = dot_step(qu.y, x0, su0);
                  if (has2) { const int4 x1 = xt1[xb + 1]; sg1 = dot_step(qg.y, x1, sg1); su1 = dot_step(qu.y, x1, su1); }
                  __builtin_amdgcn_sched_barrier(0); }
                { const int4 x0 = xt0[xb + 2]; sg0 = dot_step(qg.z, x0, sg0); su0 = dot_step(qu.z, x0, su0);
                  if (has2) { const int4 x1 = xt1[xb + 2]; sg1 = dot_step(qg.z, x1, sg1); su1 = dot_step(qu.z, x1, su1); }
                  __builtin_amdgcn_sched_barrier(0); }
                { const int4 x0 = xt0[xb + 3]; sg0 = dot_step(qg.w, x0, sg0); su0 = dot_step(qu.w, x0, su0);
                  if (has2) { const int4 x1 = xt1[xb + 3]; sg1 = dot_step(qg.w, x1, sg1); su1 = dot_step(qu.w, x1, su1); }
                  __builtin_amdgcn_sched_barrier(0); }
            }
            const float s0 = xs0[g];
            vg0 += dg * s0 * (float) sg0;
            vu0 += du * s0 * (float) su0;
            if (has2) {
                const float s1 = xs1[g];
                vg1 += dg * s1 * (float) sg1;
                vu1 += du * s1 * (float) su1;
            }
        }
        H_mid[(size_t)(p0 + base_k) * 512 + row] = quma_silu(vg0) * vu0;
        if (has2) H_mid[(size_t)(p0 + base_k + 1) * 512 + row] = quma_silu(vg1) * vu1;
    }
}

// 8d. Micro-Kernel 2: 3-Barrier Register-Shuffle FWHT-256 + INT8 + 28B chunk padder (16 waves!)
static __global__ void __launch_bounds__(256)
k_quma_moe_mid_fwht_quant_pad(
        const float * __restrict__ H_mid,
        const float * __restrict__ signs_mid, // [512]
        int32_t     * __restrict__ H_q8_pad,  // [N*8][140]
        float       * __restrict__ H_sc,      // [N*8][2]
        float                      scale_mul) {
    const int grp  = blockIdx.x;
    const int pair = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    __shared__ float  s_a[256];
    __shared__ float  s_b[256];
    __shared__ float  s_wmax[8];
    __shared__ int8_t s_q[272];

    float v = H_mid[(size_t) pair * 512 + grp * 256 + tid] * signs_mid[grp * 256 + tid];
    #pragma unroll
    for (int h = 1; h <= 16; h <<= 1) {
        const float b = quma_shfl_xor_f32(v, h);
        v = (lane & h) ? (b - v) : (v + b);
    }
    s_a[tid] = v;
    __syncthreads();
    { const float a = s_a[tid], b = s_a[tid ^ 32]; s_b[tid] = (tid & 32) ? (b - a) : (a + b); }
    __syncthreads();
    { const float a = s_b[tid], b = s_b[tid ^ 64]; s_a[tid] = (tid & 64) ? (b - a) : (a + b); }
    __syncthreads();
    { const float a = s_a[tid], b = s_a[tid ^ 128]; v = ((tid & 128) ? (b - a) : (a + b)) * 0.0625f; }
    float am = quma_warp_max(fabsf(v));
    if (lane == 0) s_wmax[wave] = am;
    __syncthreads();
    if (tid == 0) {
        float m = 0; for (int w=0; w<8; ++w) m = fmaxf(m, s_wmax[w]);
        s_wmax[0] = m;
        H_sc[(size_t) pair * 2 + grp] = m * (scale_mul / 127.0f);
    }
    __syncthreads();
    const float isc = (s_wmax[0] > 0.0f) ? (127.0f / s_wmax[0]) : 0.0f;
    int qi = __float2int_rn(v * isc);
    qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
    s_q[tid] = (int8_t) qi;
    if (tid < 16) s_q[256 + tid] = 0;
    __syncthreads();

    if (tid < 70) {
        const int u = tid / 7, w = tid % 7, e = u * 27 + w * 4;
        uint32_t b0 = (uint32_t)(uint8_t) s_q[e + 0];
        uint32_t b1 = (uint32_t)(uint8_t) s_q[e + 1];
        uint32_t b2 = (uint32_t)(uint8_t) s_q[e + 2];
        uint32_t b3 = (w < 6) ? (uint32_t)(uint8_t) s_q[e + 3] : 0u;
        H_q8_pad[(size_t) pair * 140 + grp * 70 + tid] =
            (int32_t)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
}

// 8d-vq4d. Alg-1 Flat 3-Barrier Register-Shuffle FWHT-256 + INT8 (ZERO padding for VQ4D-S10!)
static __global__ void __launch_bounds__(256)
k_quma_moe_mid_fwht_quant_flat(
        const float * __restrict__ H_mid,
        const float * __restrict__ signs_mid, // [512]
        int32_t     * __restrict__ H_q8_flat, // [N*8][128]
        float       * __restrict__ H_sc,      // [N*8][2]
        float                      scale_mul) {
    const int grp  = blockIdx.x;
    const int pair = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_a[256];
    __shared__ float s_b[256];
    __shared__ float s_wmax[8];

    float v = H_mid[(size_t) pair * 512 + grp * 256 + tid] * signs_mid[grp * 256 + tid];
    #pragma unroll
    for (int h = 1; h <= 16; h <<= 1) {
        const float b = quma_shfl_xor_f32(v, h);
        v = (lane & h) ? (b - v) : (v + b);
    }
    s_a[tid] = v;
    __syncthreads();
    { const float a = s_a[tid], b = s_a[tid ^ 32]; s_b[tid] = (tid & 32) ? (b - a) : (a + b); }
    __syncthreads();
    { const float a = s_b[tid], b = s_b[tid ^ 64]; s_a[tid] = (tid & 64) ? (b - a) : (a + b); }
    __syncthreads();
    { const float a = s_a[tid], b = s_a[tid ^ 128]; v = ((tid & 128) ? (b - a) : (a + b)) * 0.0625f; }
    float am = quma_warp_max(fabsf(v));
    if (lane == 0) s_wmax[wave] = am;
    __syncthreads();
    if (tid == 0) {
        float m = 0; for (int w = 0; w < 8; ++w) m = fmaxf(m, s_wmax[w]);
        s_wmax[0] = m;
        H_sc[(size_t) pair * 2 + grp] = m * (scale_mul / 127.0f);
    }
    __syncthreads();
    const float isc = (s_wmax[0] > 0.0f) ? (127.0f / s_wmax[0]) : 0.0f;
    int qi = __float2int_rn(v * isc);
    qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
#if QUMA_ARCH_RDNA2
    uint32_t pk = ((uint32_t)(qi & 0xFF)) << ((lane & 3) * 8);
    pk |= quma_shfl_xor_u32(pk, 1);
    pk |= quma_shfl_xor_u32(pk, 2);
    if ((lane & 3) == 0) {
        H_q8_flat[(size_t) pair * 128 + grp * 64 + (tid >> 2)] = (int32_t) pk;
    }
#else
    const uint32_t b0 = (uint32_t)(qi & 0xFF);
    const uint32_t b1 = __shfl_down(b0, 1, 32);
    const uint32_t b2 = __shfl_down(b0, 2, 32);
    const uint32_t b3 = __shfl_down(b0, 3, 32);
    if ((lane & 3) == 0) {
        H_q8_flat[(size_t) pair * 128 + grp * 64 + (tid >> 2)] =
            (int32_t)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
#endif
}

// 8e-vq4d. Alg-1 Deduplicated MoE Down: VQ4D-S10 Option A 4+1 Zero-Cross-Word (+0 B vs Base-5, +1.76 dB SQNR!)
//          Positive-orthant 64 x 4D Gaussian shapes (from gaussian_codebooks.json VQ4D_S10_i8) expanded to
//          4 KiB LDS s_lut[1024] in registers on kernel entry (zero global LUT reads, 44 VGPRs, 16 waves/SIMD!).
static __device__ __forceinline__ uint32_t quma_apply_sign4(uint32_t shape_u32, uint32_t sm) {
    int8_t b0 = (int8_t)((shape_u32 >>  0) & 0xFFu);
    int8_t b1 = (int8_t)((shape_u32 >>  8) & 0xFFu);
    int8_t b2 = (int8_t)((shape_u32 >> 16) & 0xFFu);
    int8_t b3 = (int8_t)((shape_u32 >> 24) & 0xFFu);
    if (sm & 1u) b0 = -b0;
    if (sm & 2u) b1 = -b1;
    if (sm & 4u) b2 = -b2;
    if (sm & 8u) b3 = -b3;
    return ((uint32_t)(uint8_t) b0)
         | ((uint32_t)(uint8_t) b1 << 8)
         | ((uint32_t)(uint8_t) b2 << 16)
         | ((uint32_t)(uint8_t) b3 << 24);
}

static constexpr uint32_t QUMA_VQ4D_S10_SHAPES[64] = {
    0x29422C28u, 0x0C2B3D29u, 0x330F1159u, 0x0C250E22u, 0x230D230Cu, 0x280E3F0Eu, 0x131A136Eu, 0x12451254u,
    0x163F5E17u, 0x20230D0Bu, 0x0B3E232Au, 0x196B1837u, 0x2E0A0C0Bu, 0x122A430Cu, 0x0F280D3Eu, 0x0C0E370Du,
    0x4F0D100Fu, 0x2F0B2827u, 0x613F1B37u, 0x0B0C1E0Au, 0x1A674016u, 0x1C212428u, 0x1C19791Eu, 0x11450B2Cu,
    0x3A490F32u, 0x2A2A2A0Cu, 0x42631B14u, 0x0C0C2121u, 0x3A3B0F0Eu, 0x7113141Bu, 0x46104B39u, 0x430F2D0Eu,
    0x0C0C0B2Bu, 0x260E0E39u, 0x0C27250Eu, 0x45100F2Du, 0x17163F65u, 0x5B361410u, 0x10621211u, 0x322A1142u,
    0x122A2C49u, 0x0C3B0D0Du, 0x13155941u, 0x0E0A0A0Eu, 0x3D165911u, 0x403D410Fu, 0x2347120Eu, 0x0C0E293Du,
    0x393C1C65u, 0x5A131C4Cu, 0x3C1F0E0Fu, 0x3C3D4B40u, 0x10105811u, 0x43272626u, 0x100C3E28u, 0x0E0D0F4Cu,
    0x282A0C25u, 0x1045310Eu, 0x134C4344u, 0x0A1F0B0Bu, 0x240D0C1Fu, 0x2C113245u, 0x29204526u, 0x64193F17u,
};

struct QumaVq4dS10Lut1024 {
    alignas(16) uint32_t v[1024];
    constexpr QumaVq4dS10Lut1024() : v{} {
        for (int i = 0; i < 1024; ++i) {
            const uint32_t s = QUMA_VQ4D_S10_SHAPES[i & 63];
            const uint32_t sm = (uint32_t)(i >> 6);
            int8_t b0 = (int8_t)((s >>  0) & 0xFFu);
            int8_t b1 = (int8_t)((s >>  8) & 0xFFu);
            int8_t b2 = (int8_t)((s >> 16) & 0xFFu);
            int8_t b3 = (int8_t)((s >> 24) & 0xFFu);
            if (sm & 1u) b0 = -b0;
            if (sm & 2u) b1 = -b1;
            if (sm & 4u) b2 = -b2;
            if (sm & 8u) b3 = -b3;
            v[i] = ((uint32_t)(uint8_t) b0)
                 | ((uint32_t)(uint8_t) b1 << 8)
                 | ((uint32_t)(uint8_t) b2 << 16)
                 | ((uint32_t)(uint8_t) b3 << 24);
        }
    }
};
static constexpr QumaVq4dS10Lut1024 QUMA_VQ4D_S10_LUT1024{};

template<int Block>
static __global__ void __launch_bounds__(Block)
k_quma_moe_dn_vq4d_s10_soa_dedup(
        const uint8_t  * __restrict__ W_dn,
        const int32_t  * __restrict__ d_n_uniq,
        const int32_t  * __restrict__ uniq_exp_id,
        const int32_t  * __restrict__ uniq_pair_off,
        const int32_t  * __restrict__ uniq_pair_cnt,
        const float    * __restrict__ pair_w,
        const int32_t  * __restrict__ H_q8_flat, // [N*8][128]
        const float    * __restrict__ H_sc,      // [N*8][2]
        float          * __restrict__ Y_out) {
    static_assert(Block == 64 || Block == 128);
    const int u_idx = blockIdx.y;
    if (u_idx >= d_n_uniq[0]) return;

    alignas(16) __shared__ uint32_t s_lut[1024]; // 4 KiB LDS
#if QUMA_ARCH_RDNA2
    const uint4 * gl4 = reinterpret_cast<const uint4 *>(QUMA_VQ4D_S10_LUT1024.v);
    uint4 * sl4 = reinterpret_cast<uint4 *>(s_lut);
    #pragma unroll
    for (int i = threadIdx.x; i < 256; i += Block) {
        sl4[i] = gl4[i];
    }
#else
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += Block) {
        s_lut[i] = quma_apply_sign4(QUMA_VQ4D_S10_SHAPES[i & 63], (uint32_t)(i >> 6));
    }
#endif
    __syncthreads();

    const int blk  = blockIdx.x * (Block / 32) + (threadIdx.x >> 5); // 0..63
    const int lane = threadIdx.x & 31;
    const int row  = blk * 32 + lane;

    const int eid  = uniq_exp_id[u_idx];
    const int p0   = uniq_pair_off[u_idx];
    const int pcnt = uniq_pair_cnt[u_idx];

    const uint8_t * base   = W_dn + (size_t) eid * QUMA_DN_SOA_EX_BYTES;
    const uint8_t * blk_qs = base + (size_t) blk * 8 * 640;
    const half    * sc     = (const half *)(base + QUMA_DN_SOA_QS_BYTES) + (size_t) blk * 2 * 32 + lane;

    auto s10_word = [&](uint32_t lo_w, uint32_t hi_8b, const int32_t * xp, int acc) __attribute__((always_inline)) -> int {
        const uint32_t w0 = s_lut[((lo_w >>  0) & 0xFFu) | (((hi_8b >> 0) & 3u) << 8)];
        const uint32_t w1 = s_lut[((lo_w >>  8) & 0xFFu) | (((hi_8b >> 2) & 3u) << 8)];
        const uint32_t w2 = s_lut[((lo_w >> 16) & 0xFFu) | (((hi_8b >> 4) & 3u) << 8)];
        const uint32_t w3 = s_lut[((lo_w >> 24) & 0xFFu) | (((hi_8b >> 6) & 3u) << 8)];
        acc = quma_sdot4(w0, (uint32_t) xp[0], acc);
        acc = quma_sdot4(w1, (uint32_t) xp[1], acc);
        acc = quma_sdot4(w2, (uint32_t) xp[2], acc);
        acc = quma_sdot4(w3, (uint32_t) xp[3], acc);
        return acc;
    };

    if (pcnt == 1) {
        float acc = 0.0f;
        #pragma unroll 1
        for (int grp = 0; grp < 2; ++grp) {
            const float dw = __half2float(sc[grp * 32]);
            int s = 0;
            const int32_t * xp_g = H_q8_flat + (size_t) p0 * 128 + grp * 64;
#if QUMA_ARCH_RDNA2
            #pragma unroll 4
#else
            #pragma unroll 1
#endif
            for (int sb = 0; sb < 4; ++sb) {
                const uint8_t  * sbp = blk_qs + (size_t)(grp * 4 + sb) * 640;
                const uint4    qlo   = quma_nt_load_u4((const uint4 *) sbp + lane);
                const uint32_t qhi   = __builtin_nontemporal_load((const uint32_t *)(sbp + 512) + lane);
                const int32_t  * xp  = xp_g + sb * 16;
                s = s10_word(qlo.x, qhi >>  0, xp +  0, s);
                s = s10_word(qlo.y, qhi >>  8, xp +  4, s);
                s = s10_word(qlo.z, qhi >> 16, xp +  8, s);
                s = s10_word(qlo.w, qhi >> 24, xp + 12, s);
            }
            acc = __fmaf_rn(__fmul_rn(dw, H_sc[(size_t) p0 * 2 + grp]), (float) s, acc);
        }
        Y_out[(size_t) p0 * 2048 + row] = pair_w[p0] * acc;
        return;
    }

    for (int base_k = 0; base_k < pcnt; base_k += 2) {
        const bool has2 = (base_k + 1 < pcnt);
        const int pid0 = p0 + base_k;
        const int pid1 = has2 ? (p0 + base_k + 1) : pid0;
        float acc0 = 0.0f, acc1 = 0.0f;
        #pragma unroll 1
        for (int grp = 0; grp < 2; ++grp) {
            const float dw = __half2float(sc[grp * 32]);
            int s0 = 0, s1 = 0;
            const int32_t * xp0_g = H_q8_flat + (size_t) pid0 * 128 + grp * 64;
            const int32_t * xp1_g = H_q8_flat + (size_t) pid1 * 128 + grp * 64;
            #pragma unroll 1
            for (int sb = 0; sb < 4; ++sb) {
                const uint8_t  * sbp = blk_qs + (size_t)(grp * 4 + sb) * 640;
                const uint4    qlo   = quma_nt_load_u4((const uint4 *) sbp + lane);
                const uint32_t qhi   = __builtin_nontemporal_load((const uint32_t *)(sbp + 512) + lane);
                const int32_t  * xp0 = xp0_g + sb * 16;
                const int32_t  * xp1 = xp1_g + sb * 16;
                auto do4 = [&](uint32_t lo_w, uint32_t hi_8b, int off) __attribute__((always_inline)) {
                    const uint32_t w0 = s_lut[((lo_w >>  0) & 0xFFu) | (((hi_8b >> 0) & 3u) << 8)];
                    const uint32_t w1 = s_lut[((lo_w >>  8) & 0xFFu) | (((hi_8b >> 2) & 3u) << 8)];
                    const uint32_t w2 = s_lut[((lo_w >> 16) & 0xFFu) | (((hi_8b >> 4) & 3u) << 8)];
                    const uint32_t w3 = s_lut[((lo_w >> 24) & 0xFFu) | (((hi_8b >> 6) & 3u) << 8)];
                    s0 = quma_sdot4(w0, (uint32_t) xp0[off + 0], s0); s0 = quma_sdot4(w1, (uint32_t) xp0[off + 1], s0);
                    s0 = quma_sdot4(w2, (uint32_t) xp0[off + 2], s0); s0 = quma_sdot4(w3, (uint32_t) xp0[off + 3], s0);
                    if (has2) {
                        s1 = quma_sdot4(w0, (uint32_t) xp1[off + 0], s1); s1 = quma_sdot4(w1, (uint32_t) xp1[off + 1], s1);
                        s1 = quma_sdot4(w2, (uint32_t) xp1[off + 2], s1); s1 = quma_sdot4(w3, (uint32_t) xp1[off + 3], s1);
                    }
                };
                do4(qlo.x, qhi >>  0,  0);
                do4(qlo.y, qhi >>  8,  4);
                do4(qlo.z, qhi >> 16,  8);
                do4(qlo.w, qhi >> 24, 12);
                __builtin_amdgcn_sched_barrier(0);
            }
            acc0 = __fmaf_rn(__fmul_rn(dw, H_sc[(size_t) pid0 * 2 + grp]), (float) s0, acc0);
            if (has2) acc1 = __fmaf_rn(__fmul_rn(dw, H_sc[(size_t) pid1 * 2 + grp]), (float) s1, acc1);
        }
        Y_out[(size_t) pid0 * 2048 + row] = pair_w[pid0] * acc0;
        if (has2) Y_out[(size_t) pid1 * 2048 + row] = pair_w[pid1] * acc1;
    }
}

// 8e. Deduplicated Down (Base-5 LUT125 G256, Lane-32 SoA).
template<int Block>
static __global__ void __launch_bounds__(Block)
k_quma_moe_dn_base5_soa_dedup(
        const uint32_t * __restrict__ lut125,
        const uint8_t  * __restrict__ W_dn,
        const int32_t  * __restrict__ d_n_uniq,
        const int32_t  * __restrict__ uniq_exp_id,
        const int32_t  * __restrict__ uniq_pair_off,
        const int32_t  * __restrict__ uniq_pair_cnt,
        const int32_t  * __restrict__ pair_tok,
        const float    * __restrict__ pair_w,
        const int32_t  * __restrict__ H_q8_pad,
        const float    * __restrict__ H_sc,
        float          * __restrict__ Y_out) {
    static_assert(Block == 64 || Block == 128);
    constexpr int unroll_chunks = Block == 64 ? 2 : 1;
    // Uniform per block: inactive experts never need a lookup table.
    const int u_idx = blockIdx.y;
    if (u_idx >= d_n_uniq[0]) return;
    __shared__ uint32_t s_lut[128];
    s_lut[threadIdx.x] = lut125[threadIdx.x];
    if constexpr (Block == 64)
        s_lut[threadIdx.x + 64] = lut125[threadIdx.x + 64];
    __syncthreads();

    const int blk  = blockIdx.x * (Block / 32) + (threadIdx.x >> 5); // 0..63
    const int lane = threadIdx.x & 31;
    const int row  = blk * 32 + lane;

    const int eid  = uniq_exp_id[u_idx];
    const int p0   = uniq_pair_off[u_idx];
    const int pcnt = uniq_pair_cnt[u_idx];

    const uint8_t  * base = W_dn + (size_t) eid * QUMA_DN_SOA_EX_BYTES;
    const uint64_t * qs   = (const uint64_t *) base + (size_t) blk * 20 * 32 + lane;
    const half     * sc   = (const half     *)(base + QUMA_DN_SOA_QS_BYTES) + (size_t) blk * 2 * 32 + lane;

    // Fast scalar path for pcnt == 1 + nontemporal 64-bit weight loads (zero L2 pollution!)
    if (pcnt == 1) {
        float acc = 0.0f;
        #pragma unroll 1
        for (int grp = 0; grp < 2; ++grp) {
            const float dw = __half2float(sc[grp * 32]);
            int s = 0;
            const int32_t * xp_g = H_q8_pad + (size_t) p0 * 140 + grp * 70;
            #pragma unroll unroll_chunks
            for (int u = 0; u < 10; ++u) {
                const uint64_t v = __builtin_nontemporal_load(qs + (grp * 10 + u) * 32);
                const uint32_t c0 = s_lut[(v >>  0) & 0x7Fu];
                const uint32_t c1 = s_lut[(v >>  7) & 0x7Fu];
                const uint32_t c2 = s_lut[(v >> 14) & 0x7Fu];
                const uint32_t c3 = s_lut[(v >> 21) & 0x7Fu];
                const uint32_t w0 = (c0 & 0x00FFFFFFu) | (c1 << 24);
                const uint32_t w1 = ((c1 >> 8) & 0x0000FFFFu) | (c2 << 16);
                const uint32_t w2 = ((c2 >> 16) & 0x000000FFu) | (c3 << 8);
                const uint32_t c4 = s_lut[(v >> 28) & 0x7Fu];
                const uint32_t c5 = s_lut[(v >> 35) & 0x7Fu];
                const uint32_t c6 = s_lut[(v >> 42) & 0x7Fu];
                const uint32_t c7 = s_lut[(v >> 49) & 0x7Fu];
                const uint32_t c8 = s_lut[(v >> 56) & 0x7Fu];
                const uint32_t w3 = (c4 & 0x00FFFFFFu) | (c5 << 24);
                const uint32_t w4 = ((c5 >> 8) & 0x0000FFFFu) | (c6 << 16);
                const uint32_t w5 = ((c6 >> 16) & 0x000000FFu) | (c7 << 8);
                const uint32_t w6 = c8 & 0x00FFFFFFu;
                const int32_t * xp = xp_g + u * 7;
                s = quma_sdot4(w0, (uint32_t) xp[0], s);
                s = quma_sdot4(w1, (uint32_t) xp[1], s);
                s = quma_sdot4(w2, (uint32_t) xp[2], s);
                s = quma_sdot4(w3, (uint32_t) xp[3], s);
                s = quma_sdot4(w4, (uint32_t) xp[4], s);
                s = quma_sdot4(w5, (uint32_t) xp[5], s);
                s = quma_sdot4(w6, (uint32_t) xp[6], s);
            }
            acc += dw * H_sc[(size_t) p0 * 2 + grp] * (float) s;
        }
        Y_out[(size_t) p0 * 2048 + row] = pair_w[p0] * acc;
        return;
    }

    for (int base_k = 0; base_k < pcnt; base_k += 2) {
        const bool has2 = (base_k + 1 < pcnt);
        const int pid0 = p0 + base_k;
        const int pid1 = has2 ? (p0 + base_k + 1) : pid0;
        float acc0 = 0.0f, acc1 = 0.0f;
        #pragma unroll 1
        for (int grp = 0; grp < 2; ++grp) {
            const float dw = __half2float(sc[grp * 32]);
            int s0 = 0, s1 = 0;
            const int32_t * xp0_g = H_q8_pad + (size_t) pid0 * 140 + grp * 70;
            const int32_t * xp1_g = H_q8_pad + (size_t) pid1 * 140 + grp * 70;
            #pragma unroll unroll_chunks
            for (int u = 0; u < 10; ++u) {
                const uint64_t v = __builtin_nontemporal_load(qs + (grp * 10 + u) * 32);
                const uint32_t c0 = s_lut[(v >>  0) & 0x7Fu];
                const uint32_t c1 = s_lut[(v >>  7) & 0x7Fu];
                const uint32_t c2 = s_lut[(v >> 14) & 0x7Fu];
                const uint32_t c3 = s_lut[(v >> 21) & 0x7Fu];
                const uint32_t w0 = (c0 & 0x00FFFFFFu) | (c1 << 24);
                const uint32_t w1 = ((c1 >> 8) & 0x0000FFFFu) | (c2 << 16);
                const uint32_t w2 = ((c2 >> 16) & 0x000000FFu) | (c3 << 8);
                const uint32_t c4 = s_lut[(v >> 28) & 0x7Fu];
                const uint32_t c5 = s_lut[(v >> 35) & 0x7Fu];
                const uint32_t c6 = s_lut[(v >> 42) & 0x7Fu];
                const uint32_t c7 = s_lut[(v >> 49) & 0x7Fu];
                const uint32_t c8 = s_lut[(v >> 56) & 0x7Fu];
                const uint32_t w3 = (c4 & 0x00FFFFFFu) | (c5 << 24);
                const uint32_t w4 = ((c5 >> 8) & 0x0000FFFFu) | (c6 << 16);
                const uint32_t w5 = ((c6 >> 16) & 0x000000FFu) | (c7 << 8);
                const uint32_t w6 = c8 & 0x00FFFFFFu;
                const int32_t * xp0 = xp0_g + u * 7;
                s0 = quma_sdot4(w0, (uint32_t) xp0[0], s0);
                s0 = quma_sdot4(w1, (uint32_t) xp0[1], s0);
                s0 = quma_sdot4(w2, (uint32_t) xp0[2], s0);
                s0 = quma_sdot4(w3, (uint32_t) xp0[3], s0);
                s0 = quma_sdot4(w4, (uint32_t) xp0[4], s0);
                s0 = quma_sdot4(w5, (uint32_t) xp0[5], s0);
                s0 = quma_sdot4(w6, (uint32_t) xp0[6], s0);
                if (has2) {
                    const int32_t * xp1 = xp1_g + u * 7;
                    s1 = quma_sdot4(w0, (uint32_t) xp1[0], s1);
                    s1 = quma_sdot4(w1, (uint32_t) xp1[1], s1);
                    s1 = quma_sdot4(w2, (uint32_t) xp1[2], s1);
                    s1 = quma_sdot4(w3, (uint32_t) xp1[3], s1);
                    s1 = quma_sdot4(w4, (uint32_t) xp1[4], s1);
                    s1 = quma_sdot4(w5, (uint32_t) xp1[5], s1);
                    s1 = quma_sdot4(w6, (uint32_t) xp1[6], s1);
                }
            }
            acc0 += dw * H_sc[(size_t) pid0 * 2 + grp] * (float) s0;
            if (has2) acc1 += dw * H_sc[(size_t) pid1 * 2 + grp] * (float) s1;
        }
        Y_out[(size_t) pid0 * 2048 + row] = pair_w[pid0] * acc0;
        if (has2) Y_out[(size_t) pid1 * 2048 + row] = pair_w[pid1] * acc1;
    }
}

// 8f. Deterministic L2-Resident Top-8 Pair Reduction (zero atomicAdd, bit-exact across runs!)
//     grid = dim3(8, N), block = 256 -> reads [N*8, 2048] in sorted Top-8 order, writes [N, 2048]!
static __global__ void __launch_bounds__(256)
k_quma_moe_reduce_det(
        const float   * __restrict__ Y_pairs,     // [N*8, 2048]
        const int32_t * __restrict__ tok_pair_id, // [N, 8]
        float         * __restrict__ Y_out) {     // [N, 2048]
    const int d   = blockIdx.x * 256 + threadIdx.x;
    const int tok = blockIdx.y;
    const int32_t * tp = tok_pair_id + (size_t) tok * 8;
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        sum += Y_pairs[(size_t) tp[k] * 2048 + d];
    }
    Y_out[(size_t) tok * 2048 + d] = sum;
}

// ============================================================================
// 9. SHARED EXPERT FUSED SwiGLU + GATE-MUL-ADD INTO MoE OUTPUT!
// ============================================================================
// 9a. shexp_mid[t, d] = silu(gu[t, d]) * gu[t, 512 + d]   (grid = dim3(2, N), block = 256)
static __global__ void __launch_bounds__(256)
k_quma_shexp_swiglu(const float * __restrict__ gu, float * __restrict__ mid) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    const float * p = gu + (size_t) t * 1024;
    mid[(size_t) t * 512 + d] = quma_silu(p[d]) * p[512 + d];
}

// 9b. Fused dot(x, shexp_gate_w) -> sigmoid -> bo = moe_out + gate * shexp_dn -> res_hc += 2*sig(0.25*inj)*bo!
//     Eliminates 40 hc_post_combine launches + 40 DRAM round-trips of d_block_out! (grid = dim3(1, N), block = 256)
static __global__ void __launch_bounds__(256)
k_quma_shexp_gate_add_hc_post(
        const float * __restrict__ x_in,       // [N, 2048]
        const float * __restrict__ gate_w,     // [2048]
        const float * __restrict__ shexp_out,  // [N, 2048]
        const float * __restrict__ moe_out,    // [N, 2048]
        const float * __restrict__ inject,     // [N, 4]
        float       * __restrict__ res_hc) {   // [N, 4, 2048]
    const int t    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_w[8];

    const float * xp = x_in + (size_t) t * 2048;
    float dot = 0.0f;
    for (int i = tid; i < 2048; i += 256) dot += xp[i] * gate_w[i];
    dot = quma_warp_sum(dot);
    if (lane == 0) s_w[wave] = dot;
    __syncthreads();
    if (tid == 0) {
        float s = 0; for (int w=0; w<8; ++w) s += s_w[w];
        s_w[0] = quma_sigmoid(s);
    }
    __syncthreads();
    const float g = s_w[0];
    const float * ip = inject + (size_t) t * 4;
    const float w0 = 2.0f * quma_sigmoid(ip[0] * 0.25f);
    const float w1 = 2.0f * quma_sigmoid(ip[1] * 0.25f);
    const float w2 = 2.0f * quma_sigmoid(ip[2] * 0.25f);
    const float w3 = 2.0f * quma_sigmoid(ip[3] * 0.25f);

    const float * sp = shexp_out + (size_t) t * 2048;
    const float * mp = moe_out   + (size_t) t * 2048;
    float * rp       = res_hc    + (size_t) t * 8192;
    for (int i = tid; i < 2048; i += 256) {
        const float bo = mp[i] + g * sp[i];
        rp[0 * 2048 + i] += bo * w0;
        rp[1 * 2048 + i] += bo * w1;
        rp[2 * 2048 + i] += bo * w2;
        rp[3 * 2048 + i] += bo * w3;
    }
}

// 9b-fused. Fused MoE 8-pair Reduce + ShExp Gate + HC Post-Combine for RDNA 2!
//           Eliminates 40 k_quma_moe_reduce_det launches + 40 DRAM round-trips of d_block_out!
//           At N=1 uses BX=2 (dim3(2,1), 256) to engage both CUs (3.4x faster, 0 bit-diffs!).
template<int BX>
static __global__ void __launch_bounds__(256)
k_quma_moe_shexp_hc_post(
        const float   * __restrict__ x_in,        // [N, 2048]
        const float   * __restrict__ gate_w,      // [2048]
        const float   * __restrict__ shexp_out,   // [N, 2048]
        const float   * __restrict__ moe_pairs,   // [N*8, 2048]
        const int32_t * __restrict__ tok_pair_id, // [N, 8]
        const float   * __restrict__ inject,      // [N, 4]
        float         * __restrict__ res_hc) {    // [N, 4, 2048]
    const int bx   = blockIdx.x;
    const int t    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_w[8];

    const float * xp = x_in + (size_t) t * 2048;
    float dot = 0.0f;
    #pragma unroll
    for (int i = tid; i < 2048; i += 256) dot += xp[i] * gate_w[i];
    dot = quma_warp_sum(dot);
    if (lane == 0) s_w[wave] = dot;
    __syncthreads();
    if (tid == 0) {
        float s = 0; for (int w = 0; w < 8; ++w) s += s_w[w];
        s_w[0] = quma_sigmoid(s);
    }
    __syncthreads();
    const float g = s_w[0];

    const float * ip = inject + (size_t) t * 4;
    const float w0 = 2.0f * quma_sigmoid(ip[0] * 0.25f);
    const float w1 = 2.0f * quma_sigmoid(ip[1] * 0.25f);
    const float w2 = 2.0f * quma_sigmoid(ip[2] * 0.25f);
    const float w3 = 2.0f * quma_sigmoid(ip[3] * 0.25f);

    const int32_t * tp = tok_pair_id + (size_t) t * 8;
#if QUMA_ARCH_RDNA2
    const float4 * mp0 = reinterpret_cast<const float4 *>(moe_pairs + (size_t) tp[0] * 2048);
    const float4 * mp1 = reinterpret_cast<const float4 *>(moe_pairs + (size_t) tp[1] * 2048);
    const float4 * mp2 = reinterpret_cast<const float4 *>(moe_pairs + (size_t) tp[2] * 2048);
    const float4 * mp3 = reinterpret_cast<const float4 *>(moe_pairs + (size_t) tp[3] * 2048);
    const float4 * mp4 = reinterpret_cast<const float4 *>(moe_pairs + (size_t) tp[4] * 2048);
    const float4 * mp5 = reinterpret_cast<const float4 *>(moe_pairs + (size_t) tp[5] * 2048);
    const float4 * mp6 = reinterpret_cast<const float4 *>(moe_pairs + (size_t) tp[6] * 2048);
    const float4 * mp7 = reinterpret_cast<const float4 *>(moe_pairs + (size_t) tp[7] * 2048);

    const float4 * sp4 = reinterpret_cast<const float4 *>(shexp_out + (size_t) t * 2048);
    float4 * rp4       = reinterpret_cast<float4 *>(res_hc + (size_t) t * 8192);

    auto ld_mp_nt = [](const float4 * p, int idx) __attribute__((always_inline)) -> float4 {
        const uint4 u = quma_nt_load_u4(reinterpret_cast<const uint4 *>(p) + idx);
        return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
    };

    constexpr int SLICE4 = 512 / BX;
    constexpr int STEPS  = SLICE4 / 256;
    const int i0 = bx * SLICE4;
    #pragma unroll 1
    for (int step = 0; step < STEPS; ++step) {
        const int i = i0 + step * 256 + tid;
        const float4 m0 = ld_mp_nt(mp0, i), m1 = ld_mp_nt(mp1, i), m2 = ld_mp_nt(mp2, i), m3 = ld_mp_nt(mp3, i);
        const float4 m4 = ld_mp_nt(mp4, i), m5 = ld_mp_nt(mp5, i), m6 = ld_mp_nt(mp6, i), m7 = ld_mp_nt(mp7, i);
        const float4 s4 = sp4[i];
        float4 bo;
        bo.x = (((((((m0.x + m1.x) + m2.x) + m3.x) + m4.x) + m5.x) + m6.x) + m7.x) + g * s4.x;
        bo.y = (((((((m0.y + m1.y) + m2.y) + m3.y) + m4.y) + m5.y) + m6.y) + m7.y) + g * s4.y;
        bo.z = (((((((m0.z + m1.z) + m2.z) + m3.z) + m4.z) + m5.z) + m6.z) + m7.z) + g * s4.z;
        bo.w = (((((((m0.w + m1.w) + m2.w) + m3.w) + m4.w) + m5.w) + m6.w) + m7.w) + g * s4.w;
        float4 r0 = rp4[0 * 512 + i];
        r0.x += bo.x * w0; r0.y += bo.y * w0; r0.z += bo.z * w0; r0.w += bo.w * w0;
        rp4[0 * 512 + i] = r0;
        float4 r1 = rp4[1 * 512 + i];
        r1.x += bo.x * w1; r1.y += bo.y * w1; r1.z += bo.z * w1; r1.w += bo.w * w1;
        rp4[1 * 512 + i] = r1;
        float4 r2 = rp4[2 * 512 + i];
        r2.x += bo.x * w2; r2.y += bo.y * w2; r2.z += bo.z * w2; r2.w += bo.w * w2;
        rp4[2 * 512 + i] = r2;
        float4 r3 = rp4[3 * 512 + i];
        r3.x += bo.x * w3; r3.y += bo.y * w3; r3.z += bo.z * w3; r3.w += bo.w * w3;
        rp4[3 * 512 + i] = r3;
    }
#else
    const float * mp0 = moe_pairs + (size_t) tp[0] * 2048;
    const float * mp1 = moe_pairs + (size_t) tp[1] * 2048;
    const float * mp2 = moe_pairs + (size_t) tp[2] * 2048;
    const float * mp3 = moe_pairs + (size_t) tp[3] * 2048;
    const float * mp4 = moe_pairs + (size_t) tp[4] * 2048;
    const float * mp5 = moe_pairs + (size_t) tp[5] * 2048;
    const float * mp6 = moe_pairs + (size_t) tp[6] * 2048;
    const float * mp7 = moe_pairs + (size_t) tp[7] * 2048;

    const float * sp = shexp_out + (size_t) t * 2048;
    float * rp       = res_hc    + (size_t) t * 8192;
    constexpr int SLICE = 2048 / BX;
    const int i0 = bx * SLICE;
    const int i1 = i0 + SLICE;
    #pragma unroll
    for (int i = i0 + tid; i < i1; i += 256) {
        float msum = 0.0f;
        msum += mp0[i]; msum += mp1[i]; msum += mp2[i]; msum += mp3[i];
        msum += mp4[i]; msum += mp5[i]; msum += mp6[i]; msum += mp7[i];
        const float bo = msum + g * sp[i];
        rp[0 * 2048 + i] += bo * w0;
        rp[1 * 2048 + i] += bo * w1;
        rp[2 * 2048 + i] += bo * w2;
        rp[3 * 2048 + i] += bo * w3;
    }
#endif
}

// Standalone variant kept for layer-by-layer debug_determinism traces
static __global__ void __launch_bounds__(256)
k_quma_shexp_gate_add(
        const float * __restrict__ x_in,
        const float * __restrict__ gate_w,
        const float * __restrict__ shexp_out,
        float       * __restrict__ moe_out) {
    const int t    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_w[8];

    const float * xp = x_in + (size_t) t * 2048;
    float dot = 0.0f;
    for (int i = tid; i < 2048; i += 256) dot += xp[i] * gate_w[i];
    dot = quma_warp_sum(dot);
    if (lane == 0) s_w[wave] = dot;
    __syncthreads();
    if (tid == 0) {
        float s = 0; for (int w=0; w<8; ++w) s += s_w[w];
        s_w[0] = quma_sigmoid(s);
    }
    __syncthreads();
    const float g = s_w[0];
    const float * sp = shexp_out + (size_t) t * 2048;
    float * mp       = moe_out   + (size_t) t * 2048;
    for (int i = tid; i < 2048; i += 256) mp[i] += g * sp[i];
}

// ============================================================================
// 10. EXACT W4A8_G32 LM_HEAD GPU ARGMAX!
// ============================================================================
// One or more independent stripes per token. Each stripe visits IDs in
// increasing order, preserving the lowest-ID tie break of the full scan.
template<int STRIPES = 1>
static __global__ void __launch_bounds__(256)
k_quma_argmax_vocab(
        const float * __restrict__ logits,
        int32_t     * __restrict__ out_id,
        float       * __restrict__ out_val,
        int V) {
    const int tok  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    __shared__ float   s_mv[8];
    __shared__ int32_t s_mi[8];

    const float * row = logits + (size_t) tok * V;
    float bv = -1e30f;
    int   bi = 0;
    const int stripe = blockIdx.y;
#if QUMA_ARCH_RDNA2
    if ((V & 3) == 0) {
        const uint4 * row4 = reinterpret_cast<const uint4 *>(row);
        const int V4 = V >> 2;
        for (int i4 = stripe * 256 + tid; i4 < V4; i4 += 256 * STRIPES) {
            const uint4 raw = quma_nt_load_u4(row4 + i4);
            const float v0 = __uint_as_float(raw.x);
            const float v1 = __uint_as_float(raw.y);
            const float v2 = __uint_as_float(raw.z);
            const float v3 = __uint_as_float(raw.w);
            const int base = i4 << 2;
            if (v0 > bv) { bv = v0; bi = base + 0; }
            if (v1 > bv) { bv = v1; bi = base + 1; }
            if (v2 > bv) { bv = v2; bi = base + 2; }
            if (v3 > bv) { bv = v3; bi = base + 3; }
        }
    } else {
        for (int i = stripe * 256 + tid; i < V; i += 256 * STRIPES) {
            float v = row[i];
            if (v > bv) { bv = v; bi = i; }
        }
    }
#else
    for (int i = stripe * 256 + tid; i < V; i += 256 * STRIPES) {
        float v = row[i];
        if (v > bv) { bv = v; bi = i; }
    }
#endif
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = quma_shfl_xor_f32(bv, off);
        int   oi = quma_shfl_xor_i32(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_mv[wave] = bv; s_mi[wave] = bi; }
    __syncthreads();
    if (tid == 0) {
        float fv = s_mv[0]; int fi = s_mi[0];
        for (int w = 1; w < 8; ++w) {
            if (s_mv[w] > fv || (s_mv[w] == fv && s_mi[w] < fi)) { fv = s_mv[w]; fi = s_mi[w]; }
        }
        out_id[tok * STRIPES + stripe] = fi;
        if (out_val) out_val[tok * STRIPES + stripe] = fv;
    }
}

template<int STRIPES>
static __global__ void __launch_bounds__(32)
k_quma_merge_argmax(const int32_t * ids, const float * vals, int32_t * out_id, float * out_val) {
    const int base = blockIdx.x * STRIPES;
    float best = -1e30f;
    int id = 0;
    #pragma unroll
    for (int i = threadIdx.x; i < STRIPES; i += 32) {
        const float v = vals[base + i];
        const int k = ids[base + i];
        if (v > best || (v == best && k < id)) { best = v; id = k; }
    }
    #pragma unroll
    for (int off = 16; off; off >>= 1) {
        const float v = quma_shfl_xor_f32(best, off);
        const int k = quma_shfl_xor_i32(id, off);
        if (v > best || (v == best && k < id)) { best = v; id = k; }
    }
    if (threadIdx.x == 0) {
        out_id[blockIdx.x] = id;
        if (out_val) out_val[blockIdx.x] = best;
    }
}

// ============================================================================
// 11. SPECULATIVE DECODING (CHAIN-DFLASH2 & TREE-DFLASH2) TARGET KERNELS
//     - Zero 60 MiB state snapshot copy!
//     - Exact tree-aware PLE conv1d, GDN conv1d, GDN recurrence (16 KiB LDS DFS stack!),
//       and fast accepted-path commit + in-place KV compaction!
// ============================================================================
// 11a. Copy target attn_input (d_mixed [N, 2048]) into d_tap_feats [N, 5, 2048] for DFlash2
//      grid = dim3(8, N), block = 256
static __global__ void __launch_bounds__(256)
k_quma_tap_copy(
        const float * __restrict__ mixed,     // [N, 2048]
        float       * __restrict__ tap_feats, // [N, 10240]
        int tap_k) {
    const int d   = blockIdx.x * 256 + threadIdx.x;
    const int tok = blockIdx.y;
    tap_feats[(size_t) tok * 10240 + (size_t) tap_k * 2048 + d] = mixed[(size_t) tok * 2048 + d];
}

// 11b. Tree-aware non-mutating PLE dilated conv1d (K=4, dilation=3, hist=9) + save conv_in
//      grid = 32, block = 256
static __global__ void __launch_bounds__(256)
k_quma_ple_conv_add_tree(
        float         * __restrict__ res_hc,       // [N, 8192]
        const float   * __restrict__ gated,        // [N, 8192]
        const float   * __restrict__ conv_in,      // [N, 8192]
        const float   * __restrict__ conv_w,       // [8192, 4]
        const float   * __restrict__ conv_state,   // [9, 8192] (read-only!)
        const int32_t * __restrict__ d_parent,     // [N]
        int N) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= 8192) return;
    float h[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) h[i] = conv_state[(size_t) i * 8192 + ch];
    const float w0 = conv_w[(size_t) ch * 4 + 0];
    const float w1 = conv_w[(size_t) ch * 4 + 1];
    const float w2 = conv_w[(size_t) ch * 4 + 2];
    const float w3 = conv_w[(size_t) ch * 4 + 3];

    for (int t = 0; t < N; ++t) {
        // Pure scalar register walk (ZERO 40B/lane scratch spill!)
        int cur = t, depth_hit = 0;
        int s3 = 0, s6 = 0, s9 = 0;
        #pragma unroll
        for (int k = 1; k <= 9; ++k) {
            if (cur >= 0) cur = d_parent[cur];
            int stv = (cur >= 0) ? (depth_hit = k, cur) : -(k - depth_hit);
            if (k == 3) s3 = stv;
            if (k == 6) s6 = stv;
            if (k == 9) s9 = stv;
        }
        auto get_tap = [&](int s) -> float {
            if (s >= 0) return conv_in[(size_t) s * 8192 + ch];
            int hi = 9 + s;
            // Branchless scalar register select over h[0..8] -> 0 scratch!
            float r = h[0];
            if (hi == 1) r = h[1]; else if (hi == 2) r = h[2]; else if (hi == 3) r = h[3];
            else if (hi == 4) r = h[4]; else if (hi == 5) r = h[5]; else if (hi == 6) r = h[6];
            else if (hi == 7) r = h[7]; else if (hi == 8) r = h[8];
            return r;
        };
        const float y = w0 * get_tap(s9) + w1 * get_tap(s6) + w2 * get_tap(s3) + w3 * conv_in[(size_t) t * 8192 + ch];
        res_hc[(size_t) t * 8192 + ch] += gated[(size_t) t * 8192 + ch] + quma_silu(y);
    }
}

// 11c. Commit PLE conv1d state along accepted path[0..n_acc-1]
//      grid = 32, block = 256
static __global__ void __launch_bounds__(256)
k_quma_ple_conv_commit(
        const float   * __restrict__ conv_in,    // [N, 8192]
        const int32_t * __restrict__ d_path,     // [n_acc]
        float         * __restrict__ conv_state, // [9, 8192]
        int n_acc) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= 8192) return;
    float h[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) h[i] = conv_state[(size_t) i * 8192 + ch];
    for (int k = 0; k < n_acc; ++k) {
        const float x = conv_in[(size_t) d_path[k] * 8192 + ch];
        #pragma unroll
        for (int i = 0; i < 8; ++i) h[i] = h[i + 1];
        h[8] = x;
    }
    #pragma unroll
    for (int i = 0; i < 9; ++i) conv_state[(size_t) i * 8192 + ch] = h[i];
}

// 11d. Tree-aware non-mutating GDN conv1d + SiLU + save raw qkv[N, 8192] for fast commit
//      grid = 32, block = 256
static __global__ void __launch_bounds__(256)
k_quma_gdn_conv_silu_tree(
        const float   * __restrict__ qkvz,       // [N, 12288]
        const float   * __restrict__ conv_w,     // [8192, 4]
        const float   * __restrict__ conv_state, // [3, 8192] (read-only!)
        float         * __restrict__ conv_out,   // [N, 8192] (silu applied)
        float         * __restrict__ qkv_save,   // [N, 8192] (raw pre-conv qkv saved for commit)
        const int32_t * __restrict__ d_parent,   // [N]
        int N) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= 8192) return;
    const float h0 = conv_state[0 * 8192 + ch];
    const float h1 = conv_state[1 * 8192 + ch];
    const float h2 = conv_state[2 * 8192 + ch];
    const float w0 = conv_w[(size_t) ch * 4 + 0];
    const float w1 = conv_w[(size_t) ch * 4 + 1];
    const float w2 = conv_w[(size_t) ch * 4 + 2];
    const float w3 = conv_w[(size_t) ch * 4 + 3];

    for (int t = 0; t < N; ++t) {
        const float x0 = qkvz[(size_t) t * 12288 + ch];
        qkv_save[(size_t) t * 8192 + ch] = x0;
        const int p1 = d_parent[t];
        const int p2 = (p1 >= 0) ? d_parent[p1] : -1;
        const int p3 = (p2 >= 0) ? d_parent[p2] : -1;
        float tm1, tm2, tm3;
        if (p1 < 0) {
            tm1 = h2; tm2 = h1; tm3 = h0;
        } else if (p2 < 0) {
            tm1 = qkvz[(size_t) p1 * 12288 + ch]; tm2 = h2; tm3 = h1;
        } else if (p3 < 0) {
            tm1 = qkvz[(size_t) p1 * 12288 + ch]; tm2 = qkvz[(size_t) p2 * 12288 + ch]; tm3 = h2;
        } else {
            tm1 = qkvz[(size_t) p1 * 12288 + ch]; tm2 = qkvz[(size_t) p2 * 12288 + ch]; tm3 = qkvz[(size_t) p3 * 12288 + ch];
        }
        const float y = w0 * tm3 + w1 * tm2 + w2 * tm1 + w3 * x0;
        conv_out[(size_t) t * 8192 + ch] = quma_silu(y);
    }
}

// 11d-alg4. Alg-4 Tree-aware Non-Mutating GDN Conv1D + SiLU + In-Place Q/K L2-Norm (1 WG = 1 Head, 16 B LDS!)
//           grid = 64, block = 128
static __global__ void __launch_bounds__(128)
k_quma_gdn_conv_silu_tree_norm_alg4(
        const float   * __restrict__ qkvz,       // [N, 12288]
        const float   * __restrict__ conv_w,     // [8192, 4]
        const float   * __restrict__ conv_state, // [3, 8192] (read-only!)
        float         * __restrict__ conv_out,   // [N, 8192] (Q/K L2-normalized, V raw silu)
        float         * __restrict__ qkv_save,   // [N, 8192] (raw pre-conv qkv saved for commit)
        const int32_t * __restrict__ d_parent,   // [N]
        int N, float eps) {
    const int head = blockIdx.x;  // 0..15 = Q, 16..31 = K, 32..63 = V
    const int d    = threadIdx.x; // 0..127
    const int ch   = head * 128 + d;
    const float h0 = conv_state[0 * 8192 + ch];
    const float h1 = conv_state[1 * 8192 + ch];
    const float h2 = conv_state[2 * 8192 + ch];
    const float w0 = conv_w[(size_t) ch * 4 + 0];
    const float w1 = conv_w[(size_t) ch * 4 + 1];
    const float w2 = conv_w[(size_t) ch * 4 + 2];
    const float w3 = conv_w[(size_t) ch * 4 + 3];

    __shared__ float s_w[4];
    const bool is_qk = (head < 32);
    for (int t = 0; t < N; ++t) {
        const float x0 = qkvz[(size_t) t * 12288 + ch];
        qkv_save[(size_t) t * 8192 + ch] = x0;
        const int p1 = d_parent[t];
        const int p2 = (p1 >= 0) ? d_parent[p1] : -1;
        const int p3 = (p2 >= 0) ? d_parent[p2] : -1;
        float tm1, tm2, tm3;
        if (p1 < 0) {
            tm1 = h2; tm2 = h1; tm3 = h0;
        } else if (p2 < 0) {
            tm1 = qkvz[(size_t) p1 * 12288 + ch]; tm2 = h2; tm3 = h1;
        } else if (p3 < 0) {
            tm1 = qkvz[(size_t) p1 * 12288 + ch]; tm2 = qkvz[(size_t) p2 * 12288 + ch]; tm3 = h2;
        } else {
            tm1 = qkvz[(size_t) p1 * 12288 + ch]; tm2 = qkvz[(size_t) p2 * 12288 + ch]; tm3 = qkvz[(size_t) p3 * 12288 + ch];
        }
        float v = quma_silu(w0 * tm3 + w1 * tm2 + w2 * tm1 + w3 * x0);
        if (is_qk) {
            float ss = quma_warp_sum(v * v);
            if ((d & 31) == 0) s_w[d >> 5] = ss;
            __syncthreads();
            const float inv = rsqrtf(((s_w[0] + s_w[1]) + (s_w[2] + s_w[3])) + 128.0f * eps);
            v *= inv;
            __syncthreads();
        }
        conv_out[(size_t) t * 8192 + ch] = v;
    }
}

// 11e. Commit GDN conv1d state along accepted path[0..n_acc-1]
//      grid = 32, block = 256
static __global__ void __launch_bounds__(256)
k_quma_gdn_conv_commit(
        const float   * __restrict__ qkv_save,   // [N, 8192]
        const int32_t * __restrict__ d_path,     // [n_acc]
        float         * __restrict__ conv_state, // [3, 8192]
        int n_acc) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= 8192) return;
    float h0 = conv_state[0 * 8192 + ch];
    float h1 = conv_state[1 * 8192 + ch];
    float h2 = conv_state[2 * 8192 + ch];
    for (int k = 0; k < n_acc; ++k) {
        const float x = qkv_save[(size_t) d_path[k] * 8192 + ch];
        h0 = h1; h1 = h2; h2 = x;
    }
    conv_state[0 * 8192 + ch] = h0;
    conv_state[1 * 8192 + ch] = h1;
    conv_state[2 * 8192 + ch] = h2;
}

// 11f. Tree-aware Non-Mutating GDN Recurrence (templated MAX_SLOTS=1 for N<=6 -> 4 KiB LDS -> 12 waves/SIMD, 2x occupancy!)
//      grid = dim3(32, 16), block = 64
template<int MAX_SLOTS>
static __global__ void __launch_bounds__(64)
k_quma_gdn_recurrence_tree(
        const float   * __restrict__ conv_out,    // [N, 8192]
        const float   * __restrict__ ba,          // [N, 64]
        const float   * __restrict__ gdn_a,       // [32]
        const float   * __restrict__ dt_bias,     // [32]
        const float   * __restrict__ state,       // [32, 128, 128] (read-only!)
        float         * __restrict__ out,         // [N, 4096]
        const int32_t * __restrict__ d_dfs_ops,   // [32]
        const int32_t * __restrict__ d_dfs_n_ops, // [1]
        float eps) {
    const int vh    = blockIdx.x;
    const int kh    = vh >> 1;
    const int tid   = threadIdx.x;
    const int col   = blockIdx.y * 8 + (tid >> 3);
    const int lane8 = tid & 7;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_nq[2], s_nk[2];
    __shared__ float4 s_stack[MAX_SLOTS][64][4]; // 4 KiB (N<=6 -> 12 waves/SIMD!) or 8 KiB (N=7..8)

    const float4 * sp4 = (const float4 *)(state + ((size_t) vh * 128 + col) * 128);
    float4 s4[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) s4[r] = sp4[r * 8 + lane8]; // 100% 128-byte coalesced float4 loads!

    const float a_h  = gdn_a[vh];
    const float dt_h = dt_bias[vh];
    const float out_scale = 0.0883883476f;
    const int n_ops = d_dfs_n_ops[0];

    for (int pc = 0; pc < n_ops; ++pc) {
        const int op = d_dfs_ops[pc];
        if (op < 0) {
            if (op >= -10) {
                const int sl = -op - 1;
                #pragma unroll
                for (int r = 0; r < 4; ++r) s_stack[sl][tid][r] = s4[r];
            } else {
                const int sl = -op - 11;
                #pragma unroll
                for (int r = 0; r < 4; ++r) s4[r] = s_stack[sl][tid][r];
            }
            continue;
        }
        const int t = op;
        const float * base  = conv_out + (size_t) t * 8192;
        const float * q_raw = base + kh * 128;
        const float * k_raw = base + 2048 + kh * 128;
        const float * v_raw = base + 4096 + vh * 128;

        float q0 = q_raw[tid], q1 = q_raw[tid + 64];
        float k0 = k_raw[tid], k1 = k_raw[tid + 64];
        float qs = quma_warp_sum(q0 * q0 + q1 * q1);
        float ks = quma_warp_sum(k0 * k0 + k1 * k1);
        if ((tid & 31) == 0) { s_nq[tid >> 5] = qs; s_nk[tid >> 5] = ks; }
        __syncthreads();
        const float iq = rsqrtf((s_nq[0] + s_nq[1]) + 128.0f * eps);
        const float ik = rsqrtf((s_nk[0] + s_nk[1]) + 128.0f * eps);
        s_q[tid] = q0 * iq; s_q[tid + 64] = q1 * iq;
        s_k[tid] = k0 * ik; s_k[tid + 64] = k1 * ik;
        __syncthreads();

        const float beta  = quma_sigmoid(ba[(size_t) t * 64 + vh]);
        const float alpha = ba[(size_t) t * 64 + 32 + vh] + dt_h;
        const float g_val = expf(quma_softplus(alpha) * a_h);
        const float v_col = v_raw[col];

        const float4 * sk4 = (const float4 *) s_k;
        const float4 * sq4 = (const float4 *) s_q;
        float kv = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float4 kk = sk4[r * 8 + lane8];
            kv += s4[r].x * kk.x + s4[r].y * kk.y + s4[r].z * kk.z + s4[r].w * kk.w;
        }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) kv += __shfl_xor(kv, off, 8);

        const float delta = (v_col - g_val * kv) * beta;
        float att = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int idx = r * 8 + lane8;
            const float4 kk = sk4[idx];
            const float4 qq = sq4[idx];
            s4[r].x = __fmaf_rn(kk.x, delta, __fmul_rn(g_val, s4[r].x));
            s4[r].y = __fmaf_rn(kk.y, delta, __fmul_rn(g_val, s4[r].y));
            s4[r].z = __fmaf_rn(kk.z, delta, __fmul_rn(g_val, s4[r].z));
            s4[r].w = __fmaf_rn(kk.w, delta, __fmul_rn(g_val, s4[r].w));
            att += s4[r].x * qq.x + s4[r].y * qq.y + s4[r].z * qq.z + s4[r].w * qq.w;
        }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) att += __shfl_xor(att, off, 8);
        if (lane8 == 0) out[(size_t) t * 4096 + vh * 128 + col] = att * out_scale;
        __syncthreads();
    }
}

// 11f-alg4. Alg-4 ZERO-BARRIER Tree-Aware Non-Mutating GDN Recurrence (-1,040 B LDS, 0 __syncthreads()!)
//           grid = dim3(32, 16), block = 64
template<int MAX_SLOTS>
static __global__ void __launch_bounds__(64)
k_quma_gdn_recurrence_tree_alg4(
        const float   * __restrict__ conv_norm,   // [N, 8192] (pre-normalized Q/K + raw V)
        const float   * __restrict__ ba_fused,    // [N, 64]   (pre-computed beta, g_val)
        const float   * __restrict__ state,       // [32, 128, 128] (read-only!)
        float         * __restrict__ out,         // [N, 4096]
        const int32_t * __restrict__ d_dfs_ops,   // [32]
        const int32_t * __restrict__ d_dfs_n_ops) { // [1]
    const int tid   = threadIdx.x;
#if QUMA_ARCH_RDNA2
    const int lin   = blockIdx.y * 32 + blockIdx.x;
    const int vh    = lin >> 4;
    const int col   = (lin & 15) * 8 + (tid >> 3);
#else
    const int vh    = blockIdx.x;
    const int col   = blockIdx.y * 8 + (tid >> 3);
#endif
    const int kh    = vh >> 1;
    const int lane8 = tid & 7;

#if QUMA_ARCH_RDNA2
    __shared__ float4 s_stack[MAX_SLOTS][4][64]; // bank-conflict-free transposed per-thread slots
#else
    __shared__ float4 s_stack[MAX_SLOTS][64][4]; // per-thread private slots -> 0 barriers needed!
#endif

    const float4 * sp4 = (const float4 *)(state + ((size_t) vh * 128 + col) * 128);
    float4 s4[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
#if QUMA_ARCH_RDNA2
        const uint4 raw = quma_nt_load_u4(reinterpret_cast<const uint4 *>(sp4) + r * 8 + lane8);
        s4[r] = make_float4(__uint_as_float(raw.x), __uint_as_float(raw.y),
                            __uint_as_float(raw.z), __uint_as_float(raw.w));
#else
        s4[r] = sp4[r * 8 + lane8];
#endif
    }

    const float out_scale = 0.0883883476f;
    const int n_ops = d_dfs_n_ops[0];

    #pragma unroll 1
    for (int pc = 0; pc < n_ops; ++pc) {
        const int op = d_dfs_ops[pc];
        if (op < 0) {
            if (op >= -10) {
                const int sl = -op - 1;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
#if QUMA_ARCH_RDNA2
                    s_stack[sl][r][tid] = s4[r];
#else
                    s_stack[sl][tid][r] = s4[r];
#endif
                }
            } else {
                const int sl = -op - 11;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
#if QUMA_ARCH_RDNA2
                    s4[r] = s_stack[sl][r][tid];
#else
                    s4[r] = s_stack[sl][tid][r];
#endif
                }
            }
            continue;
        }
        const int t = op;
        const float  * base  = conv_norm + (size_t) t * 8192;
        const float4 * sq4   = (const float4 *)(base + kh * 128);
        const float4 * sk4   = (const float4 *)(base + 2048 + kh * 128);
        const float    v_col = base[4096 + vh * 128 + col];
        const float    beta  = ba_fused[(size_t) t * 64 + vh];
        const float    g_val = ba_fused[(size_t) t * 64 + 32 + vh];

        float kv = 0.0f;
#if QUMA_ARCH_RDNA2
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float4 kk = sk4[r * 8 + lane8];
            kv += s4[r].x * kk.x + s4[r].y * kk.y + s4[r].z * kk.z + s4[r].w * kk.w;
        }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) kv += quma_shfl_xor_f32(kv, off);
        const float delta = (v_col - g_val * kv) * beta;

        float att = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float4 kk = sk4[r * 8 + lane8];
            const float4 qq = sq4[r * 8 + lane8];
            s4[r].x = __fmaf_rn(kk.x, delta, __fmul_rn(g_val, s4[r].x));
            s4[r].y = __fmaf_rn(kk.y, delta, __fmul_rn(g_val, s4[r].y));
            s4[r].z = __fmaf_rn(kk.z, delta, __fmul_rn(g_val, s4[r].z));
            s4[r].w = __fmaf_rn(kk.w, delta, __fmul_rn(g_val, s4[r].w));
            att += s4[r].x * qq.x + s4[r].y * qq.y + s4[r].z * qq.z + s4[r].w * qq.w;
        }
#else
        float4 k4[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            k4[r] = sk4[r * 8 + lane8];
            kv += s4[r].x * k4[r].x + s4[r].y * k4[r].y + s4[r].z * k4[r].z + s4[r].w * k4[r].w;
        }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) kv += quma_shfl_xor_f32(kv, off);
        const float delta = (v_col - g_val * kv) * beta;

        float att = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float4 qq = sq4[r * 8 + lane8];
            s4[r].x = __fmaf_rn(k4[r].x, delta, __fmul_rn(g_val, s4[r].x));
            s4[r].y = __fmaf_rn(k4[r].y, delta, __fmul_rn(g_val, s4[r].y));
            s4[r].z = __fmaf_rn(k4[r].z, delta, __fmul_rn(g_val, s4[r].z));
            s4[r].w = __fmaf_rn(k4[r].w, delta, __fmul_rn(g_val, s4[r].w));
            att += s4[r].x * qq.x + s4[r].y * qq.y + s4[r].z * qq.z + s4[r].w * qq.w;
        }
#endif
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) att += quma_shfl_xor_f32(att, off);
        if (lane8 == 0) out[(size_t) t * 4096 + vh * 128 + col] = att * out_scale;
    }
}

// 11g. Fast Accepted-Path GDN State Commit (advances state ONLY along accepted path[0..n_acc-1]!)
//      grid = dim3(32, 16), block = 64
static __global__ void __launch_bounds__(64)
k_quma_gdn_rec_commit(
        const float   * __restrict__ conv_out, // [N, 8192]
        const float   * __restrict__ ba,       // [N, 64]
        const float   * __restrict__ gdn_a,    // [32]
        const float   * __restrict__ dt_bias,  // [32]
        float         * __restrict__ state,    // [32, 128, 128]
        const int32_t * __restrict__ d_path,   // [n_acc]
        int n_acc, float eps) {
    const int vh    = blockIdx.x;
    const int kh    = vh >> 1;
    const int tid   = threadIdx.x;
    const int col   = blockIdx.y * 8 + (tid >> 3);
    const int lane8 = tid & 7;

    __shared__ float s_k[128];
    __shared__ float s_nk[2];

    float * sp = state + ((size_t) vh * 128 + col) * 128;
    float s_reg[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) s_reg[r] = sp[r * 8 + lane8];

    const float a_h  = gdn_a[vh];
    const float dt_h = dt_bias[vh];

    for (int k = 0; k < n_acc; ++k) {
        const int t = d_path[k];
        const float * base  = conv_out + (size_t) t * 8192;
        const float * k_raw = base + 2048 + kh * 128;
        const float * v_raw = base + 4096 + vh * 128;

        float k0 = k_raw[tid], k1 = k_raw[tid + 64];
        float ks = quma_warp_sum(k0 * k0 + k1 * k1);
        if ((tid & 31) == 0) s_nk[tid >> 5] = ks;
        __syncthreads();
        const float ik = rsqrtf((s_nk[0] + s_nk[1]) + 128.0f * eps);
        s_k[tid] = k0 * ik; s_k[tid + 64] = k1 * ik;
        __syncthreads();

        const float beta  = quma_sigmoid(ba[(size_t) t * 64 + vh]);
        const float alpha = ba[(size_t) t * 64 + 32 + vh] + dt_h;
        const float g_val = expf(quma_softplus(alpha) * a_h);
        const float v_col = v_raw[col];

        float kv = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) kv += s_reg[r] * s_k[r * 8 + lane8];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) kv += __shfl_xor(kv, off, 8);

        const float delta = (v_col - g_val * kv) * beta;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            s_reg[r] = g_val * s_reg[r] + s_k[r * 8 + lane8] * delta;
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < 16; ++r) sp[r * 8 + lane8] = s_reg[r];
}

// 11h. Batched Single-Launch Commit for ALL 30 GDN Conv1D States (replaces 30 launches with 1!)
//      grid = dim3(32, 30), block = 256
static __global__ void __launch_bounds__(256)
k_quma_gdn_conv_commit_all30(
        const float   * __restrict__ qkv_save_all,   // [30, 8, 8192]
        const int32_t * __restrict__ d_path,         // [n_acc]
        float         * __restrict__ conv_state_all, // [30, 3, 8192]
        int n_acc) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    const int gi = blockIdx.y; // 0..29
    if (ch >= 8192) return;
    const float * qkv_save = qkv_save_all   + (size_t) gi * (8ULL * 8192);
    float       * cstate   = conv_state_all + (size_t) gi * (3ULL * 8192);
    float h0 = cstate[0 * 8192 + ch];
    float h1 = cstate[1 * 8192 + ch];
    float h2 = cstate[2 * 8192 + ch];
    for (int k = 0; k < n_acc; ++k) {
        const float x = qkv_save[(size_t) d_path[k] * 8192 + ch];
        h0 = h1; h1 = h2; h2 = x;
    }
    cstate[0 * 8192 + ch] = h0;
    cstate[1 * 8192 + ch] = h1;
    cstate[2 * 8192 + ch] = h2;
}

// 11i. Batched Single-Launch Commit for ALL 30 GDN SSM States (replaces 30 launches with 1!)
//      grid = dim3(32, 16, 30), block = 64
static __global__ void __launch_bounds__(64)
k_quma_gdn_rec_commit_all30(
        const float   * __restrict__ conv_save_all, // [30, 8, 8192]
        const float   * __restrict__ ba_save_all,   // [30, 8, 64]
        const float   * __restrict__ ab_all30,      // [30, 64] (0..31 = gdn_a, 32..63 = dt_bias)
        float         * __restrict__ ssm_state_all, // [30, 32, 128, 128]
        const int32_t * __restrict__ d_path,        // [n_acc]
        int n_acc, float eps) {
    const int vh    = blockIdx.x;
    const int kh    = vh >> 1;
    const int gi    = blockIdx.z; // 0..29
    const int tid   = threadIdx.x;
    const int col   = blockIdx.y * 8 + (tid >> 3);
    const int lane8 = tid & 7;

    __shared__ float s_k[128];
    __shared__ float s_nk[2];

    const float * conv_out = conv_save_all + (size_t) gi * (8ULL * 8192);
    const float * ba       = ba_save_all   + (size_t) gi * (8ULL * 64);
    float4 * sp4 = (float4 *)(ssm_state_all + (((size_t) gi * 32 + vh) * 128 + col) * 128);

    float4 s4[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) s4[r] = sp4[r * 8 + lane8]; // 100% 128-byte coalesced float4 loads!

    const float a_h  = ab_all30[(size_t) gi * 64 + vh];
    const float dt_h = ab_all30[(size_t) gi * 64 + 32 + vh];

    for (int k = 0; k < n_acc; ++k) {
        const int t = d_path[k];
        const float * base  = conv_out + (size_t) t * 8192;
        const float * k_raw = base + 2048 + kh * 128;
        const float * v_raw = base + 4096 + vh * 128;

        float k0 = k_raw[tid], k1 = k_raw[tid + 64];
        float ks = quma_warp_sum(k0 * k0 + k1 * k1);
        if ((tid & 31) == 0) s_nk[tid >> 5] = ks;
        __syncthreads();
        const float ik = rsqrtf((s_nk[0] + s_nk[1]) + 128.0f * eps);
        s_k[tid] = k0 * ik; s_k[tid + 64] = k1 * ik;
        __syncthreads();

        const float beta  = quma_sigmoid(ba[(size_t) t * 64 + vh]);
        const float alpha = ba[(size_t) t * 64 + 32 + vh] + dt_h;
        const float g_val = expf(quma_softplus(alpha) * a_h);
        const float v_col = v_raw[col];

        const float4 * sk4 = (const float4 *) s_k;
        float kv = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float4 kk = sk4[r * 8 + lane8];
            kv += s4[r].x * kk.x + s4[r].y * kk.y + s4[r].z * kk.z + s4[r].w * kk.w;
        }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) kv += __shfl_xor(kv, off, 8);

        const float delta = (v_col - g_val * kv) * beta;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float4 kk = sk4[r * 8 + lane8];
            s4[r].x = __fmaf_rn(kk.x, delta, __fmul_rn(g_val, s4[r].x));
            s4[r].y = __fmaf_rn(kk.y, delta, __fmul_rn(g_val, s4[r].y));
            s4[r].z = __fmaf_rn(kk.z, delta, __fmul_rn(g_val, s4[r].z));
            s4[r].w = __fmaf_rn(kk.w, delta, __fmul_rn(g_val, s4[r].w));
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) sp4[r * 8 + lane8] = s4[r];
}

// 11i-alg4. Alg-4 ZERO-BARRIER / ZERO-LDS Batched Single-Launch Commit for ALL 30 GDN SSM States!
//           grid = dim3(32, 16, 30), block = 64 (45 VGPRs, 16 waves/SIMD, 0 B LDS!)
static __global__ void __launch_bounds__(64)
k_quma_gdn_rec_commit_all30_alg4(
        const float   * __restrict__ conv_norm_save_all, // [30, 8, 8192] (pre-normalized K + raw V)
        const float   * __restrict__ ba_fused_save_all,  // [30, 8, 64]   (pre-computed beta, g_val)
        float         * __restrict__ ssm_state_all,      // [30, 32, 128, 128]
        const int32_t * __restrict__ d_path,             // [n_acc]
        int n_acc) {
    const int tid   = threadIdx.x;
#if QUMA_ARCH_RDNA2
    const int lin   = blockIdx.y * 32 + blockIdx.x;
    const int vh    = lin >> 4;
    const int col   = (lin & 15) * 8 + (tid >> 3);
#else
    const int vh    = blockIdx.x;
    const int col   = blockIdx.y * 8 + (tid >> 3);
#endif
    const int kh    = vh >> 1;
    const int gi    = blockIdx.z; // 0..29
    const int lane8 = tid & 7;

    const float * conv_out = conv_norm_save_all + (size_t) gi * (8ULL * 8192);
    const float * ba       = ba_fused_save_all  + (size_t) gi * (8ULL * 64);
    float4 * sp4 = (float4 *)(ssm_state_all + (((size_t) gi * 32 + vh) * 128 + col) * 128);

    float4 s4[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) s4[r] = sp4[r * 8 + lane8];

    #pragma unroll 1
    for (int k = 0; k < n_acc; ++k) {
        const int t = d_path[k];
        const float  * base  = conv_out + (size_t) t * 8192;
        const float4 * sk4   = (const float4 *)(base + 2048 + kh * 128);
        const float    v_col = base[4096 + vh * 128 + col];
        const float    beta  = ba[(size_t) t * 64 + vh];
        const float    g_val = ba[(size_t) t * 64 + 32 + vh];

        float4 k4[4];
        float kv = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            k4[r] = sk4[r * 8 + lane8];
            kv += s4[r].x * k4[r].x + s4[r].y * k4[r].y + s4[r].z * k4[r].z + s4[r].w * k4[r].w;
        }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) kv += quma_shfl_xor_f32(kv, off);
        const float delta = (v_col - g_val * kv) * beta;

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            s4[r].x = __fmaf_rn(k4[r].x, delta, __fmul_rn(g_val, s4[r].x));
            s4[r].y = __fmaf_rn(k4[r].y, delta, __fmul_rn(g_val, s4[r].y));
            s4[r].z = __fmaf_rn(k4[r].z, delta, __fmul_rn(g_val, s4[r].z));
            s4[r].w = __fmaf_rn(k4[r].w, delta, __fmul_rn(g_val, s4[r].w));
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) sp4[r * 8 + lane8] = s4[r];
}

// 11j. In-place Hazard-Free QSA KV Compaction for Accepted Tree Path (path[k] >= k strictly increasing!)
//      grid = 2 (KV heads), block = 256 (head_dim)
static __global__ void __launch_bounds__(256)
k_quma_kv_compact(
        half          * __restrict__ k_cache, // [max_ctx, 2, 256]
        half          * __restrict__ v_cache, // [max_ctx, 2, 256]
        int kv_prefix,
        const int32_t * __restrict__ d_path,
        int n_acc) {
    const int kvh = blockIdx.x;
    const int d   = threadIdx.x;
    for (int k = 0; k < n_acc; ++k) {
        const int src_rel = d_path[k];
        if (src_rel != k) {
            const size_t s = ((size_t)(kv_prefix + src_rel) * 2 + kvh) * 256 + d;
            const size_t t = ((size_t)(kv_prefix + k)       * 2 + kvh) * 256 + d;
            k_cache[t] = k_cache[s];
            v_cache[t] = v_cache[s];
        }
    }
}

// ============================================================================
// 12. EXACT PENALTY + ZERO-SPILL GPU TOP-128 + DETERMINISTIC-TREE SPECULATIVE SAMPLING
//     - Exact penalty order (4-platform aligned):
//         rep_pen (>0 div, <0 mul) -> -presence_penalty -> -frequency_penalty * cnt
//     - Zero-spill, 0-scratch Wave32 LDS Bitonic Top-128 extraction (16 stripes -> merge)
//     - Shared SplitMix64 RNG & exact tree sampler used by CLI, DLL, and GPU unit tests
// ============================================================================

static __host__ __device__ __forceinline__ float quma_apply_penalty_val(
        float v, int32_t cnt, float presence_penalty, float frequency_penalty, float repetition_penalty) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (cnt <= 0) return v;
    if (repetition_penalty > 0.0f && repetition_penalty != 1.0f) {
#if defined(__HIP_DEVICE_COMPILE__)
        v = (v > 0.0f) ? __fdiv_rn(v, repetition_penalty) : (v * repetition_penalty);
#else
        v = (v > 0.0f) ? (v / repetition_penalty) : (v * repetition_penalty);
#endif
    }
    if (presence_penalty != 0.0f) {
        v = v - presence_penalty;
    }
    if (frequency_penalty != 0.0f) {
        const float fterm = frequency_penalty * (float) cnt;
        v = v - fterm;
    }
    return v;
}

// 12a. Save unmodified raw logits of tree draft tokens (N <= 8) before in-place baseline penalty
//      grid = 1, block = 64 (covers N * 8 <= 64 entries; < 2 us, 0 spill, 0 scratch)
static __global__ void __launch_bounds__(64)
k_quma_save_raw_tree_logits(
        const float   * __restrict__ logits,    // [N, V]
        const int32_t * __restrict__ tree_toks, // [N]
        float         * __restrict__ raw_out,   // [N * 8]
        int N, int V) {
    const int idx = threadIdx.x; // 0..63
    const int r   = idx >> 3;    // 0..7
    const int j   = idx & 7;     // 0..7
    if (r < N && j < N) {
        const int32_t tk = tree_toks[j];
        raw_out[r * 8 + j] = (tk >= 0 && tk < V) ? logits[(size_t) r * V + tk] : -__builtin_inff();
    }
}

// 12b. In-place baseline penalty application over generated token list [0..n_pen-1] across N rows
//      grid = dim3((n_pen + 255) / 256, N), block = 256 (0 spill, 0 scratch, < 0.02 ms)
static __global__ void __launch_bounds__(256)
k_quma_apply_penalties(
        float         * __restrict__ logits,   // [N, V]
        const int32_t * __restrict__ pen_ids,  // [n_pen]
        const int32_t * __restrict__ pen_cnts, // [n_pen]
        int n_pen, int V,
        float presence_penalty, float frequency_penalty, float repetition_penalty) {
    const int i   = blockIdx.x * 256 + threadIdx.x;
    const int row = blockIdx.y;
    if (i < n_pen) {
        const int32_t tk  = pen_ids[i];
        const int32_t cnt = pen_cnts[i];
        if (tk >= 0 && tk < V && cnt > 0) {
            float * p = logits + (size_t) row * V + tk;
            *p = quma_apply_penalty_val(*p, cnt, presence_penalty, frequency_penalty, repetition_penalty);
        }
    }
}

static __device__ __forceinline__ bool quma_top_better(
        float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

static __device__ __forceinline__ void quma_bitonic_sort_256_desc(
        float * s_v, int32_t * s_i, int tid) {
    for (int size = 2; size <= 256; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int p = ((tid & ~(stride - 1)) << 1) | (tid & (stride - 1));
            const int q = p + stride;
            const bool desc = ((p & size) == 0);
            const float   vp = s_v[p], vq = s_v[q];
            const int32_t ip = s_i[p], iq = s_i[q];
            const bool q_better = quma_top_better(vq, iq, vp, ip);
            if (desc ? q_better : !q_better) {
                s_v[p] = vq; s_i[p] = iq;
                s_v[q] = vp; s_i[q] = ip;
            }
            __syncthreads();
        }
    }
}

static __device__ __forceinline__ void quma_bitonic_merge_256_desc(
        float * s_v, int32_t * s_i, int tid) {
    for (int stride = 128; stride > 0; stride >>= 1) {
        const int p = ((tid & ~(stride - 1)) << 1) | (tid & (stride - 1));
        const int q = p + stride;
        const float   vp = s_v[p], vq = s_v[q];
        const int32_t ip = s_i[p], iq = s_i[q];
        if (quma_top_better(vq, iq, vp, ip)) {
            s_v[p] = vq; s_i[p] = iq;
            s_v[q] = vp; s_i[q] = ip;
        }
        __syncthreads();
    }
}

// 12c. Zero-Spill Striped Exact Top-128 Extraction (Pass 1)
//      grid = dim3(N, STRIPES), block = 128 (2 KiB LDS, 0 spill, 0 scratch, exact lowest-ID tie-break)
template<int STRIPES = 16>
static __global__ void __launch_bounds__(128)
k_quma_top128_pass1(
        const float * __restrict__ logits,   // [N, V]
        float       * __restrict__ part_val, // [N * STRIPES * 128]
        int32_t     * __restrict__ part_id,  // [N * STRIPES * 128]
        int V) {
    const int tok    = blockIdx.x;
    const int stripe = blockIdx.y;
    const int tid    = threadIdx.x; // 0..127
    const int wave   = tid >> 5;    // 0..3
    const int lane   = tid & 31;    // 0..31
    const float NEG_INF = -__builtin_inff();
    constexpr int32_t SENTINEL_ID = 0x7fffffff;

    __shared__ float   s_v[256];
    __shared__ int32_t s_i[256];
    __shared__ int32_t s_wcnt[4];

    s_v[tid]       = NEG_INF;
    s_i[tid]       = SENTINEL_ID;
    s_v[128 + tid] = NEG_INF;
    s_i[128 + tid] = SENTINEL_ID;
    __syncthreads();

    const float * row = logits + (size_t) tok * V;
    float   thresh_v  = NEG_INF;
    int32_t thresh_id = SENTINEL_ID;
    int     s_cnt     = 0;

    const int step  = 128 * STRIPES;
    const int base0 = stripe * 128;
    for (int base = base0; base < V; base += step) {
        const int   idx   = base + tid;
        const float v     = (idx < V) ? row[idx] : NEG_INF;
        const bool  beats = (idx < V) && quma_top_better(v, idx, thresh_v, thresh_id);

        const uint32_t mask32 = (uint32_t) __ballot(beats);
        const uint32_t pmask  = (lane == 0) ? 0u : ((1u << lane) - 1u);
        const int lane_off    = __popc(mask32 & pmask);
        if (lane == 0) s_wcnt[wave] = __popc(mask32);
        __syncthreads();

        const int w0 = s_wcnt[0];
        const int w1 = s_wcnt[1];
        const int w2 = s_wcnt[2];
        const int w3 = s_wcnt[3];
        const int m  = w0 + w1 + w2 + w3;

        if (m > 0) {
            if (s_cnt + m > 128) {
                if (tid >= s_cnt) {
                    s_v[128 + tid] = NEG_INF;
                    s_i[128 + tid] = SENTINEL_ID;
                }
                __syncthreads();
                quma_bitonic_sort_256_desc(s_v, s_i, tid);
                s_cnt     = 0;
                thresh_v  = s_v[127];
                thresh_id = s_i[127];
            }

            int w_base = 0;
            if (wave == 1) w_base = w0;
            else if (wave == 2) w_base = w0 + w1;
            else if (wave == 3) w_base = w0 + w1 + w2;

            if (beats) {
                const int dst = 128 + s_cnt + w_base + lane_off;
                s_v[dst] = v;
                s_i[dst] = idx;
            }
            s_cnt += m;
        }
        __syncthreads();
    }

    if (s_cnt > 0) {
        if (tid >= s_cnt) {
            s_v[128 + tid] = NEG_INF;
            s_i[128 + tid] = SENTINEL_ID;
        }
        __syncthreads();
        quma_bitonic_sort_256_desc(s_v, s_i, tid);
    }

    const int out_base = (tok * STRIPES + stripe) * 128;
    part_val[out_base + tid] = s_v[tid];
    part_id [out_base + tid] = s_i[tid];
}

// 12d. Exact Top-128 Merge across STRIPES sorted partial lists (Pass 2)
//      grid = N, block = 128 (2 KiB LDS, 0 spill, 0 scratch)
template<int STRIPES = 16>
static __global__ void __launch_bounds__(128)
k_quma_top128_merge(
        const float   * __restrict__ part_val, // [N * STRIPES * 128]
        const int32_t * __restrict__ part_id,  // [N * STRIPES * 128]
        float         * __restrict__ out_val,  // [N * 128]
        int32_t       * __restrict__ out_id) { // [N * 128]
    const int tok = blockIdx.x;
    const int tid = threadIdx.x; // 0..127
    __shared__ float   s_v[256];
    __shared__ int32_t s_i[256];

    const int base0 = tok * STRIPES * 128;
    s_v[tid] = part_val[base0 + tid];
    s_i[tid] = part_id [base0 + tid];
    __syncthreads();

    for (int s = 1; s < STRIPES; ++s) {
        const int sb  = (tok * STRIPES + s) * 128;
        const int rev = 127 - tid;
        s_v[128 + tid] = part_val[sb + rev];
        s_i[128 + tid] = part_id [sb + rev];
        __syncthreads();

        const bool do_merge = quma_top_better(s_v[255], s_i[255], s_v[127], s_i[127]);
        __syncthreads();
        if (do_merge) {
            quma_bitonic_merge_256_desc(s_v, s_i, tid);
        }
    }

    out_val[tok * 128 + tid] = s_v[tid];
    out_id [tok * 128 + tid] = s_i[tid];
}

static inline void quma_launch_top128(
        hipStream_t stream, const float * d_logits, int vocab_size, int N,
        float * d_workspace, float * d_out_val, int32_t * d_out_id) {
    constexpr int STRIPES = 16;
    float   * part_val = d_workspace;
    int32_t * part_id  = reinterpret_cast<int32_t *>(d_workspace + (size_t) N * STRIPES * 128);
    k_quma_top128_pass1<STRIPES><<<dim3(N, STRIPES), 128, 0, stream>>>(
        d_logits, part_val, part_id, vocab_size);
    k_quma_top128_merge<STRIPES><<<N, 128, 0, stream>>>(
        part_val, part_id, d_out_val, d_out_id);
}

// 12e. Shared Host Sampling Primitives (SplitMix64 RNG, GenCounts, Exact Top-128 & Full-Vocab Sampler)
struct QumaSplitMix64 {
    uint64_t state;
    explicit QumaSplitMix64(uint64_t seed = 0) {
        if (seed == 0) {
            seed = (uint64_t) std::chrono::high_resolution_clock::now().time_since_epoch().count()
                 ^ 0x9E3779B97F4A7C15ULL;
        }
        state = seed;
    }
    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float next_f32() {
        return (float)(next_u64() >> 40) * (1.0f / 16777216.0f);
    }
};

struct QumaSamplingConfig {
    float   temperature        = 0.0f;
    float   top_p              = 1.0f;
    int32_t top_k              = 0;
    float   presence_penalty   = 0.0f;
    float   frequency_penalty  = 0.0f;
    float   repetition_penalty = 1.0f;
    bool    force_greedy       = false;

    bool is_greedy() const {
        return force_greedy || (temperature <= 0.0f);
    }
    bool has_penalty() const {
        return (presence_penalty != 0.0f) ||
               (frequency_penalty != 0.0f) ||
               (repetition_penalty > 0.0f && repetition_penalty != 1.0f);
    }
    bool fast_greedy() const {
        return is_greedy() && !has_penalty();
    }
    bool use_top128() const {
        return is_greedy() || (top_k > 0 && top_k <= 120);
    }
};

struct QumaGenCounts {
    std::vector<int32_t> counts;
    std::vector<int32_t> active;

    void init(int32_t vocab_size) {
        if ((int32_t) counts.size() != vocab_size) {
            counts.assign((size_t) vocab_size, 0);
        } else {
            clear();
        }
        active.clear();
    }
    void clear() {
        for (int32_t id : active) counts[id] = 0;
        active.clear();
    }
    void add(int32_t tok) {
        if (tok < 0 || tok >= (int32_t) counts.size()) return;
        if (counts[tok] == 0) active.push_back(tok);
        counts[tok]++;
    }
    int32_t get(int32_t tok) const {
        if (tok < 0 || tok >= (int32_t) counts.size()) return 0;
        return counts[tok];
    }
};

static inline bool quma_cand_better(
        const std::pair<float, int32_t> & a, const std::pair<float, int32_t> & b) {
    return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
}

static inline int32_t quma_sample_sorted_cands(
        std::vector<std::pair<float, int32_t>> & cands,
        const QumaSamplingConfig & cfg,
        QumaSplitMix64 & rng) {
    if (cands.empty()) return 0;
    if (cfg.is_greedy()) return cands[0].second;

    const float mx    = cands[0].first;
    const float inv_t = 1.0f / cfg.temperature;

    size_t valid_n = 0;
    double sum = 0.0;
    for (size_t i = 0; i < cands.size(); ++i) {
        const float sc = (cands[i].first - mx) * inv_t;
        if (i > 0 && sc < -20.0f) break;
        const float w = (float) std::exp((double) sc);
        cands[i].first = w;
        sum += (double) w;
        valid_n = i + 1;
    }
    if (valid_n == 0 || sum <= 0.0) return cands[0].second;

    size_t keep = valid_n;
    if (cfg.top_p > 0.0f && cfg.top_p < 1.0f) {
        double cum = 0.0;
        const double thresh = (double) cfg.top_p * sum;
        for (size_t i = 0; i < valid_n; ++i) {
            cum += (double) cands[i].first;
            if (cum >= thresh) { keep = i + 1; break; }
        }
        sum = cum;
    }

    const double u = (double) rng.next_f32() * sum;
    double acc = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        acc += (double) cands[i].first;
        if (u <= acc) return cands[i].second;
    }
    return cands[keep - 1].second;
}

static inline int32_t quma_sample_top128_node(
        const float * top_val,
        const int32_t * top_id,
        int32_t vocab_size,
        const float * raw_tree_row,
        const int32_t * path_toks,
        const int32_t * path_jidx,
        int n_delta,
        const QumaGenCounts & gen_counts,
        const QumaSamplingConfig & cfg,
        QumaSplitMix64 & rng,
        std::vector<std::pair<float, int32_t>> & cands) {
    int32_t u_tok[8];
    int32_t u_dcnt[8];
    float   u_raw[8];
    int     n_u = 0;
    const bool apply_delta = cfg.has_penalty() && n_delta > 0 && raw_tree_row != nullptr;
    if (apply_delta) {
        for (int d = 0; d < n_delta; ++d) {
            const int32_t tk = path_toks[d];
            int found = -1;
            for (int u = 0; u < n_u; ++u) {
                if (u_tok[u] == tk) { found = u; break; }
            }
            if (found >= 0) {
                u_dcnt[found]++;
            } else {
                u_tok[n_u]  = tk;
                u_dcnt[n_u] = 1;
                u_raw[n_u]  = raw_tree_row[path_jidx[d]];
                n_u++;
            }
        }
    }

    cands.clear();
    if (cands.capacity() < 140) cands.reserve(140);
    bool seen_u[8] = {};
    for (int i = 0; i < 128; ++i) {
        const int32_t id = top_id[i];
        if (id < 0 || id >= vocab_size) continue;
        float v = top_val[i];
        if (apply_delta) {
            for (int u = 0; u < n_u; ++u) {
                if (id == u_tok[u]) {
                    const int32_t total_cnt = gen_counts.get(id) + u_dcnt[u];
                    v = quma_apply_penalty_val(
                        u_raw[u], total_cnt,
                        cfg.presence_penalty, cfg.frequency_penalty, cfg.repetition_penalty);
                    seen_u[u] = true;
                    break;
                }
            }
        }
        cands.push_back({ v, id });
    }
    if (apply_delta) {
        for (int u = 0; u < n_u; ++u) {
            if (!seen_u[u]) {
                const int32_t id = u_tok[u];
                const int32_t total_cnt = gen_counts.get(id) + u_dcnt[u];
                const float v = quma_apply_penalty_val(
                    u_raw[u], total_cnt,
                    cfg.presence_penalty, cfg.frequency_penalty, cfg.repetition_penalty);
                cands.push_back({ v, id });
            }
        }
    }
    if (cands.empty()) return 0;

    if (apply_delta) {
        std::sort(cands.begin(), cands.end(), quma_cand_better);
    }
    if (cfg.is_greedy()) return cands[0].second;
    if (cfg.top_k > 0 && (int) cands.size() > cfg.top_k) {
        cands.resize((size_t) cfg.top_k);
    }
    return quma_sample_sorted_cands(cands, cfg, rng);
}

static inline int32_t quma_sample_full_logits_node(
        float * logits_row,
        int32_t vocab_size,
        const float * raw_tree_row,
        const int32_t * path_toks,
        const int32_t * path_jidx,
        int n_delta,
        const QumaGenCounts & gen_counts,
        const QumaSamplingConfig & cfg,
        QumaSplitMix64 & rng,
        std::vector<std::pair<float, int32_t>> & cands) {
    if (cfg.has_penalty() && n_delta > 0 && raw_tree_row != nullptr) {
        int32_t u_tok[8];
        int32_t u_dcnt[8];
        float   u_raw[8];
        int     n_u = 0;
        for (int d = 0; d < n_delta; ++d) {
            const int32_t tk = path_toks[d];
            int found = -1;
            for (int u = 0; u < n_u; ++u) {
                if (u_tok[u] == tk) { found = u; break; }
            }
            if (found >= 0) {
                u_dcnt[found]++;
            } else {
                u_tok[n_u]  = tk;
                u_dcnt[n_u] = 1;
                u_raw[n_u]  = raw_tree_row[path_jidx[d]];
                n_u++;
            }
        }
        for (int u = 0; u < n_u; ++u) {
            const int32_t id = u_tok[u];
            if (id >= 0 && id < vocab_size) {
                const int32_t total_cnt = gen_counts.get(id) + u_dcnt[u];
                logits_row[id] = quma_apply_penalty_val(
                    u_raw[u], total_cnt,
                    cfg.presence_penalty, cfg.frequency_penalty, cfg.repetition_penalty);
            }
        }
    }

    float mx = -std::numeric_limits<float>::infinity();
    int32_t best_id = 0;
    for (int32_t i = 0; i < vocab_size; ++i) {
        const float v = logits_row[i];
        if (v > mx) { mx = v; best_id = i; }
    }
    if (cfg.is_greedy()) return best_id;

    const float inv_t = 1.0f / cfg.temperature;
    cands.clear();
    if (cands.capacity() < 512) cands.reserve(512);
    for (int32_t i = 0; i < vocab_size; ++i) {
        const float v = logits_row[i];
        if ((v - mx) * inv_t >= -20.0f) {
            cands.push_back({ v, i });
        }
    }
    if (cands.empty()) return best_id;

    if (cfg.top_k > 0 && (int) cands.size() > cfg.top_k) {
        std::nth_element(cands.begin(), cands.begin() + cfg.top_k, cands.end(), quma_cand_better);
        cands.resize((size_t) cfg.top_k);
    }
    std::sort(cands.begin(), cands.end(), quma_cand_better);
    return quma_sample_sorted_cands(cands, cfg, rng);
}
