// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-5800H — Bare-Metal gfx90c (GCN5 Wave64) GEMV, Split-K & MoE Kernel Suite (Phase 6 Medium Low-Bit MoE + DFlash2 + x8 SMEM)
// Ownership: ALL 64 GEMV / Split-K / MoE kernels declared in include/quma_kernel_abi.h:
//   - k_quma_dense_w4_g32_nt{1..8}               (8 symbols:  W4A16_G32_SOA Dense & lm_head, s_load_x8, 0 LDS)
//   - k_quma_dense_w4_sk{4,16}_nt{1..8}          (16 symbols: Narrow-M Split-K W4A16_G32_SOA, s_load_x8, 0 LDS)
//   - k_quma_dense_w8_g32_nt{1..8}               (8 symbols:  W8A16_G32_SOA DFlash2 Dense, v_perm_b32 + s_load_x8, 0 LDS)
//   - k_quma_matvec_f16_sk{1,4,8}_nt{1..8}       (24 symbols: Row-major F16 MatVec & Split-K, 1 row/Wave64, 0 LDS)
//   - k_quma_moe_{gu,dn}_{w4g64,4abm,4a_exact,base5}_dedup (8 symbols: Deduplicated 256-expert MoE, ALL 4 formats s_load_x8 + prefetch!)
//
// Locked Hardware & ABI Rules (AMD Cezanne Vega 8 gfx90c, GCN5, 8 CU, Wave64, 47.54 GB/s DDR4-3200):
//   1. 1-SGPR Constant-Bus Safe: hoisted VGPR constants -> true v_and_or_b32, v_perm_b32 & v_pk_fma_f16 (0 split ops).
//   2. 0-LDS Pipelined Coalesced SMEM Activations: AS(4) 256-bit s_load_dwordx8 across NT=1..8
//      -> eliminates the N=3->4 K$ latency jump (+2.14 ms on M=2048, K=4096) with 0 SGPR spills!
//   3. Explicit SLC L2-Bypass + Double-Buffered Prefetch Weight Loads: AS(1) __builtin_nontemporal_load
//      -> global_load_dwordx4/x2/ushort glc slc prefetched 1 group/sub-group ahead to hide DRAM latency.
//   4. Group-Normalized FP16 Inner + FP32 Outer Accumulator (zero FP16 overflow on 89x RMS outliers).
//   5. 100% Bit-Exact Deterministic (zero atomicAdd, identical K-stride across NT=1..8).
//   6. Locked Contracts (#37, #75, #94):
//        - dense_w4_sk{4,16}: BX = (NT >= 4 ? 128 : 64).
//        - dense_w8_g32: QumaDenseW4Args (56 B), grid = ((M+63)/64, 1, 1), block = (64, 1, 1),
//          w_qs [M/64][K/32][2][64] uvec4 sequential uint8(q+128), w_sc [M/64][K/32][64] f16.
//        - matvec_f16_sk{1,4,8}: grid = (M, SK, 1), block = (64, 1, 1) (1 row/Wave64).
//        - static 512B-aligned __shared__ (dyn_lds=0), zero implicit hidden kernargs on all 64 kernels.
//   7. Strict Zero-Spill Gate: 0 SGPR spills, 0 VGPR spills, 0 Scratch bytes, hot VGPR <= 40 (>= 6w/SIMD).

#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>
#include "quma_kernel_abi.h"

namespace {

// ============================================================================
// Vector Types & AMDGPU Address-Space Pointers
// ============================================================================
typedef _Float16 half2_t    __attribute__((ext_vector_type(2)));
typedef uint32_t u32x2_t    __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4_t    __attribute__((ext_vector_type(4)));
typedef uint32_t u32x8_t    __attribute__((ext_vector_type(8)));
typedef uint32_t u32x2_a4_t __attribute__((ext_vector_type(2), aligned(4)));
typedef uint32_t u32x8_a4_t __attribute__((ext_vector_type(8), aligned(4)));
typedef float    f32x4_t    __attribute__((ext_vector_type(4)));

#define Q_GLOBAL(T)    T __attribute__((address_space(1))) *
#define Q_CGLOBAL(T)   const T __attribute__((address_space(1))) *
#define Q_CONST(T)     const T __attribute__((address_space(4))) *

// ============================================================================
// GCN5 Hardware Intrinsics: SLC Streaming Loads, Pipelined SMEM, 1-SGPR Helpers
// ============================================================================
static __device__ __forceinline__ u32x4_t load_u4_slc(Q_CGLOBAL(u32x4_t) p) {
    return __builtin_nontemporal_load(p);
}

static __device__ __forceinline__ u32x2_t load_u2_slc(Q_CGLOBAL(u32x2_t) p) {
    return __builtin_nontemporal_load(p);
}

static __device__ __forceinline__ uint64_t load_u64_slc(Q_CGLOBAL(uint64_t) p) {
    return __builtin_nontemporal_load(p);
}

// Keep prefetched FP16 scale as raw _Float16 so v_cvt_f32_f16 does NOT force an early vmcnt wait!
static __device__ __forceinline__ _Float16 load_h16_slc(Q_CGLOBAL(_Float16) p) {
    return __builtin_nontemporal_load(p);
}

// Non-volatile address-pinned AS(4) SMEM loaders:
//   - Pinning the pointer register prevents LLVM IR LoadStoreVectorizer from merging across u steps
//     (which would otherwise keep >102 SGPRs live simultaneously and spill SGPRs).
//   - Keeping the load NON-volatile allows LLVM to issue 4 tokens' s_load_dwordx8 in parallel BEFORE
//     weight unpack and emit ONE compiler-verified s_waitcnt lgkmcnt(...) before FMAs!
static __device__ __forceinline__ u32x8_t smem_u8_batch(Q_CONST(u32x8_t) p) {
    asm volatile("" : "+s"(p));
    return *p;
}

static __device__ __forceinline__ u32x4_t smem_u4_batch(Q_CONST(u32x4_t) p) {
    asm volatile("" : "+s"(p));
    return *p;
}

static __device__ __forceinline__ u32x2_a4_t smem_u2_a4_batch(Q_CONST(uint32_t) p) {
    asm volatile("" : "+s"(p));
    return *((Q_CONST(u32x2_a4_t))p);
}

static __device__ __forceinline__ half2_t u32_to_h2(uint32_t u) {
    union { uint32_t i; half2_t h; } c;
    c.i = u;
    return c.h;
}

static __device__ __forceinline__ float hsum_h2(half2_t v) {
    return (float)v.x + (float)v.y;
}

static __device__ __forceinline__ float q_silu(float x) {
    return x / (1.0f + expf(-x));
}

// Explicit 1-SGPR-safe VOP3 v_and_or_b32 & v_perm_b32:
//   GCN5 VOP3 permits at most 1 SGPR operand; 2 VGPRs + 1 SGPR -> ZERO instruction splitting!
static __device__ __forceinline__ uint32_t gcn5_and_or_b32(uint32_t a, uint32_t s_mask, uint32_t v_or) {
    uint32_t d;
    asm("v_and_or_b32 %0, %1, %2, %3" : "=v"(d) : "v"(a), "s"(s_mask), "v"(v_or));
    return d;
}

static __device__ __forceinline__ uint32_t gcn5_perm_b32(uint32_t v_hi, uint32_t v_lo, uint32_t s_sel) {
    uint32_t d;
    asm("v_perm_b32 %0, %1, %2, %3" : "=v"(d) : "v"(v_hi), "v"(v_lo), "s"(s_sel));
    return d;
}

static __device__ __forceinline__ uint32_t gcn5_perm_b32_svv(uint32_t s_hi, uint32_t v_lo, uint32_t v_sel) {
    uint32_t d;
    asm("v_perm_b32 %0, %1, %2, %3" : "=v"(d) : "s"(s_hi), "v"(v_lo), "v"(v_sel));
    return d;
}

// W4A16_G32 / W4A16_G64 magic-bias 8-weight unpack from 1 uint32 (interleaved nibble pairs):
//   low 16b  = [3:0]=w0, [7:4]=w2, [11:8]=w4, [15:12]=w6
//   high 16b = [19:16]=w1, [23:20]=w3, [27:24]=w5, [31:28]=w7
//   Unpacks exact FP16 signed integers (w - 8) in [-8, +7] using 4 v_and_or_b32 + 2 v_pk_add_f16 + 2 v_pk_fma_f16!
static __device__ __forceinline__ void unpack_w4_8(
        uint32_t pk,
        uint32_t s_m0,         // 0x000F000F (SGPR)
        uint32_t s_m1,         // 0x00F000F0 (SGPR)
        uint32_t v_magic,      // 0x64006400 (hoisted VGPR)
        half2_t  s_neg1032,    // (-1032.0h, -1032.0h) (SGPR)
        half2_t  s_scale16,    // (0.0625h, 0.0625h) (SGPR)
        half2_t  v_neg72,      // (-72.0h, -72.0h) (hoisted VGPR)
        half2_t &w01, half2_t &w23, half2_t &w45, half2_t &w67) {
    uint32_t pk_hi = pk >> 8;
    w01 = u32_to_h2(gcn5_and_or_b32(pk,    s_m0, v_magic)) + s_neg1032;
    w23 = u32_to_h2(gcn5_and_or_b32(pk,    s_m1, v_magic)) * s_scale16 + v_neg72;
    w45 = u32_to_h2(gcn5_and_or_b32(pk_hi, s_m0, v_magic)) + s_neg1032;
    w67 = u32_to_h2(gcn5_and_or_b32(pk_hi, s_m1, v_magic)) * s_scale16 + v_neg72;
}

// Coalesced 256-bit s_load_dwordx8 16-weight inner step shared by W4A16 Dense & Split-K:
//   - Issues NT parallel s_load_dwordx8 (32B = 16 FP16 activations) BEFORE unpack_w4_8(pk0)!
//   - Cuts K$ requests 2x & lgkmcnt(0) waits 2x across NT=4..8 (eliminating the M=2048 K=4096 nt4 cliff!)
//   - Optional SPLIT_HALF (4 + rem) keeps SGPR <= 79 when Split-K adds extra live loop scalars.
template <int NT, bool SPLIT_HALF = false>
static __device__ __forceinline__ void w4_step_pair_u8(
        uint32_t pk0, uint32_t pk1,
        Q_CONST(u32x8_t) xg_u8,
        uint32_t k_u8,
        uint32_t s_m0, uint32_t s_m1, uint32_t v_magic,
        half2_t s_neg1032, half2_t s_scale16, half2_t v_neg72,
        half2_t (&acc_h)[NT]) {
    if constexpr (!SPLIT_HALF || NT <= 6) {
        u32x8_t xv[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            if constexpr (NT <= 3) {
                xv[t] = *(xg_u8 + (uint64_t)t * k_u8);
            } else {
                xv[t] = smem_u8_batch(xg_u8 + (uint64_t)t * k_u8);
            }
        }
        half2_t w01, w23, w45, w67;
        unpack_w4_8(pk0, s_m0, s_m1, v_magic, s_neg1032, s_scale16, v_neg72, w01, w23, w45, w67);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            acc_h[t] = acc_h[t] + w01 * u32_to_h2(xv[t][0]);
            acc_h[t] = acc_h[t] + w23 * u32_to_h2(xv[t][1]);
            acc_h[t] = acc_h[t] + w45 * u32_to_h2(xv[t][2]);
            acc_h[t] = acc_h[t] + w67 * u32_to_h2(xv[t][3]);
        }
        unpack_w4_8(pk1, s_m0, s_m1, v_magic, s_neg1032, s_scale16, v_neg72, w01, w23, w45, w67);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            acc_h[t] = acc_h[t] + w01 * u32_to_h2(xv[t][4]);
            acc_h[t] = acc_h[t] + w23 * u32_to_h2(xv[t][5]);
            acc_h[t] = acc_h[t] + w45 * u32_to_h2(xv[t][6]);
            acc_h[t] = acc_h[t] + w67 * u32_to_h2(xv[t][7]);
        }
        if constexpr (NT >= 4) __builtin_amdgcn_sched_barrier(0);
    } else {
        // 4 + (NT - 4) s_load_dwordx8 chunks with reused unpack regs for tight-SGPR Split-K NT=7..8
        u32x8_t xv0[4];
        #pragma unroll
        for (int t = 0; t < 4; ++t) xv0[t] = smem_u8_batch(xg_u8 + (uint64_t)t * k_u8);
        half2_t w01, w23, w45, w67;
        unpack_w4_8(pk0, s_m0, s_m1, v_magic, s_neg1032, s_scale16, v_neg72, w01, w23, w45, w67);
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            acc_h[t] = acc_h[t] + w01 * u32_to_h2(xv0[t][0]);
            acc_h[t] = acc_h[t] + w23 * u32_to_h2(xv0[t][1]);
            acc_h[t] = acc_h[t] + w45 * u32_to_h2(xv0[t][2]);
            acc_h[t] = acc_h[t] + w67 * u32_to_h2(xv0[t][3]);
        }
        unpack_w4_8(pk1, s_m0, s_m1, v_magic, s_neg1032, s_scale16, v_neg72, w01, w23, w45, w67);
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            acc_h[t] = acc_h[t] + w01 * u32_to_h2(xv0[t][4]);
            acc_h[t] = acc_h[t] + w23 * u32_to_h2(xv0[t][5]);
            acc_h[t] = acc_h[t] + w45 * u32_to_h2(xv0[t][6]);
            acc_h[t] = acc_h[t] + w67 * u32_to_h2(xv0[t][7]);
        }
        // Order chunk 1's pointer asm-volatile AFTER chunk 0's FMAs so both chunks reuse the same SGPRs,
        // and block CSE of pk0/pk1 unpacks across chunks so only 4 unpack VGPRs stay live (<= 38 VGPR, 0 spills)!
        asm volatile("" : "+v"(acc_h[0]), "+v"(acc_h[1]), "+v"(acc_h[2]), "+v"(acc_h[3]), "+v"(pk0), "+v"(pk1));
        __builtin_amdgcn_sched_barrier(0);
        u32x8_t xv1[NT - 4];
        #pragma unroll
        for (int t = 4; t < NT; ++t) xv1[t - 4] = smem_u8_batch(xg_u8 + (uint64_t)t * k_u8);
        unpack_w4_8(pk0, s_m0, s_m1, v_magic, s_neg1032, s_scale16, v_neg72, w01, w23, w45, w67);
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int t = 4; t < NT; ++t) {
            acc_h[t] = acc_h[t] + w01 * u32_to_h2(xv1[t - 4][0]);
            acc_h[t] = acc_h[t] + w23 * u32_to_h2(xv1[t - 4][1]);
            acc_h[t] = acc_h[t] + w45 * u32_to_h2(xv1[t - 4][2]);
            acc_h[t] = acc_h[t] + w67 * u32_to_h2(xv1[t - 4][3]);
        }
        unpack_w4_8(pk1, s_m0, s_m1, v_magic, s_neg1032, s_scale16, v_neg72, w01, w23, w45, w67);
        #pragma unroll
        for (int t = 4; t < NT; ++t) {
            acc_h[t] = acc_h[t] + w01 * u32_to_h2(xv1[t - 4][4]);
            acc_h[t] = acc_h[t] + w23 * u32_to_h2(xv1[t - 4][5]);
            acc_h[t] = acc_h[t] + w45 * u32_to_h2(xv1[t - 4][6]);
            acc_h[t] = acc_h[t] + w67 * u32_to_h2(xv1[t - 4][7]);
        }
        __builtin_amdgcn_sched_barrier(0);
    }
}

// ============================================================================
// 1. W4A16_G32_SOA Dense & lm_head (NT = 1..8, 0 LDS, 0 Spills, BX = 64)
//    Double-buffered g+1 SLC weight prefetch + coalesced s_load_dwordx8 SMEM!
// ============================================================================
template <int NT>
static __device__ __forceinline__ void dense_w4_g32_impl(QumaDenseW4Args a) {
    const uint32_t row   = blockIdx.x * 64u + threadIdx.x;
    if (row >= a.M) return;

    const uint32_t m_blk = row >> 6;
    const uint32_t lane  = row & 63u;
    const uint32_t n_grp = a.K >> 5;
    const uint32_t k_u8  = a.K >> 4;

    Q_CGLOBAL(u32x4_t)  w_qs = (Q_CGLOBAL(u32x4_t))a.w_qs_va  + ((uint64_t)m_blk * n_grp) * 64u + lane;
    Q_CGLOBAL(_Float16) w_sc = (Q_CGLOBAL(_Float16))a.w_sc_va + ((uint64_t)m_blk * n_grp) * 64u + lane;
    Q_CONST(u32x8_t)    x_u8 = (Q_CONST(u32x8_t))a.x_f16_va   + (uint64_t)a.tok_off * k_u8;
    Q_CONST(float)      x_sc = (Q_CONST(float))a.x_sc_va      + (uint64_t)a.tok_off * n_grp;

    // Hoist 2 VGPR constants outside K-loop -> 100% 1-SGPR safe, ZERO instruction splitting!
    uint32_t v_magic = 0x64006400u;
    asm volatile("" : "+v"(v_magic));
    half2_t v_neg72 = { (_Float16)-72.0f, (_Float16)-72.0f };
    asm volatile("" : "+v"(v_neg72));

    uint32_t s_m0 = 0x000F000Fu;
    uint32_t s_m1 = 0x00F000F0u;
    asm volatile("" : "+s"(s_m0), "+s"(s_m1));
    const half2_t s_neg1032 = { (_Float16)-1032.0f, (_Float16)-1032.0f };
    const half2_t s_scale16 = { (_Float16)0.0625f,  (_Float16)0.0625f  };

    float acc_f32[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc_f32[t] = 0.0f;

    if (n_grp > 0u) {
        u32x4_t  q_next  = load_u4_slc(w_qs);
        _Float16 dh_next = load_h16_slc(w_sc);

        #pragma nounroll
        for (uint32_t g = 0; g < n_grp; ++g) {
            const u32x4_t  q  = q_next;
            const _Float16 dh = dh_next;
            if (g + 1u < n_grp) {
                q_next  = load_u4_slc(w_qs + (uint64_t)(g + 1u) * 64u);
                dh_next = load_h16_slc(w_sc + (uint64_t)(g + 1u) * 64u);
            }

            half2_t acc_h[NT];
            #pragma unroll
            for (int t = 0; t < NT; ++t) acc_h[t] = { (_Float16)0.0f, (_Float16)0.0f };

            Q_CONST(u32x8_t) xg_base = x_u8 + (uint64_t)g * 2u;
            w4_step_pair_u8<NT, false>(q.x, q.y, xg_base + 0u, k_u8, s_m0, s_m1, v_magic, s_neg1032, s_scale16, v_neg72, acc_h);
            w4_step_pair_u8<NT, false>(q.z, q.w, xg_base + 1u, k_u8, s_m0, s_m1, v_magic, s_neg1032, s_scale16, v_neg72, acc_h);

            const float dw = (float)dh;
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float xs = x_sc[(uint64_t)t * n_grp + g];
                acc_f32[t] = __builtin_fmaf(hsum_h2(acc_h[t]), dw * xs, acc_f32[t]);
            }
        }
    }

    Q_GLOBAL(float) y = (Q_GLOBAL(float))a.y_f32_va;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        y[(uint64_t)(a.tok_off + t) * a.M + row] = acc_f32[t];
    }
}

// ============================================================================
// 2. Narrow-M Split-K W4A16_G32_SOA (SK = 4 / 16, NT = 1..8, Locked #37 BX)
//    BX = 64 for NT <= 3; BX = 128 for NT >= 4; writes deterministic [SK, N, M]
//    Double-buffered g+1 SLC weight prefetch + coalesced s_load_dwordx8 SMEM!
// ============================================================================
template <int SK, int NT, uint32_t BX>
static __device__ __forceinline__ void dense_w4_splitk_impl(QumaDenseSplitKArgs a) {
    const uint32_t row   = blockIdx.x * BX + threadIdx.x;
    if (row >= a.M) return;

    const uint32_t s     = blockIdx.y;
    const uint32_t m_blk = row >> 6;
    const uint32_t lane  = row & 63u;
    const uint32_t n_grp = a.K >> 5;
    const uint32_t k_u8  = a.K >> 4;

    const uint32_t g_per   = n_grp / (uint32_t)SK;
    const uint32_t g_start = s * g_per;
    const uint32_t g_end   = (s + 1u == (uint32_t)SK) ? n_grp : (g_start + g_per);

    Q_CGLOBAL(u32x4_t)  w_qs = (Q_CGLOBAL(u32x4_t))a.w_qs_va  + ((uint64_t)m_blk * n_grp) * 64u + lane;
    Q_CGLOBAL(_Float16) w_sc = (Q_CGLOBAL(_Float16))a.w_sc_va + ((uint64_t)m_blk * n_grp) * 64u + lane;
    Q_CONST(u32x8_t)    x_u8 = (Q_CONST(u32x8_t))a.x_f16_va;
    Q_CONST(float)      x_sc = (Q_CONST(float))a.x_sc_va;

    uint32_t v_magic = 0x64006400u;
    asm volatile("" : "+v"(v_magic));
    half2_t v_neg72 = { (_Float16)-72.0f, (_Float16)-72.0f };
    asm volatile("" : "+v"(v_neg72));

    uint32_t s_m0 = 0x000F000Fu;
    uint32_t s_m1 = 0x00F000F0u;
    asm volatile("" : "+s"(s_m0), "+s"(s_m1));
    const half2_t s_neg1032 = { (_Float16)-1032.0f, (_Float16)-1032.0f };
    const half2_t s_scale16 = { (_Float16)0.0625f,  (_Float16)0.0625f  };

    float acc_f32[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc_f32[t] = 0.0f;

    if (g_start < g_end) {
        u32x4_t  q_next  = load_u4_slc(w_qs + (uint64_t)g_start * 64u);
        _Float16 dh_next = load_h16_slc(w_sc + (uint64_t)g_start * 64u);

        #pragma nounroll
        for (uint32_t g = g_start; g < g_end; ++g) {
            const u32x4_t  q  = q_next;
            const _Float16 dh = dh_next;
            if (g + 1u < g_end) {
                q_next  = load_u4_slc(w_qs + (uint64_t)(g + 1u) * 64u);
                dh_next = load_h16_slc(w_sc + (uint64_t)(g + 1u) * 64u);
            }

            half2_t acc_h[NT];
            #pragma unroll
            for (int t = 0; t < NT; ++t) acc_h[t] = { (_Float16)0.0f, (_Float16)0.0f };

            Q_CONST(u32x8_t) xg_base = x_u8 + (uint64_t)g * 2u;
            w4_step_pair_u8<NT, (NT >= 7)>(q.x, q.y, xg_base + 0u, k_u8, s_m0, s_m1, v_magic, s_neg1032, s_scale16, v_neg72, acc_h);
            w4_step_pair_u8<NT, (NT >= 7)>(q.z, q.w, xg_base + 1u, k_u8, s_m0, s_m1, v_magic, s_neg1032, s_scale16, v_neg72, acc_h);

            const float dw = (float)dh;
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float xs = x_sc[(uint64_t)t * n_grp + g];
                acc_f32[t] = __builtin_fmaf(hsum_h2(acc_h[t]), dw * xs, acc_f32[t]);
            }
        }
    }

    Q_GLOBAL(float) part = (Q_GLOBAL(float))a.part_va;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        part[((uint64_t)s * (uint32_t)NT + (uint32_t)t) * a.M + row] = acc_f32[t];
    }
}

// ============================================================================
// 2B. W8A16_G32_SOA High-Precision Dense (DFlash2 Drafter, NT = 1..8, BX = 64)
//     Locked #94 Contract:
//       - Arg struct: QumaDenseW4Args (56 B, zero new ABI struct!), grid = ((M+63)/64, 1, 1)
//       - w_qs: [M/64][K/32][2][64] uvec4, sequential uint8(clamp(round(w/sc), -128, 127) + 128)
//       - w_sc: [M/64][K/32][64] _Float16; activations from k_quma_quant_f16_g32
//     ISA: 1.00 VALU/wt unpack via v_perm_b32(0x64006400, pk, 0x05010500/0x05030502) + (-1152.0hf)
//          (bit-exact for ALL 256 values -128..+127, zero v_cvt!), 1:1 s_load_dwordx8 (16 FP16s),
//          double-buffered sub-group & g+1 SLC prefetch -> 0 spills, 7-10w/SIMD!
// ============================================================================
template <int NT>
static __device__ __forceinline__ void w8_step_u4_x8(
        u32x4_t q,
        Q_CONST(u32x8_t) xg_u8,
        uint32_t k_u8,
        uint32_t v_magic,
        uint32_t s_sel01,
        uint32_t s_sel23,
        half2_t  s_neg1152,
        half2_t (&acc_h)[NT]) {
    auto fma_chunk = [&](int t0, int t1, const u32x8_t *xv) {
        auto do_word = [&](uint32_t pk, int idx) {
            const half2_t w01 = u32_to_h2(gcn5_perm_b32(v_magic, pk, s_sel01)) + s_neg1152;
            const half2_t w23 = u32_to_h2(gcn5_perm_b32(v_magic, pk, s_sel23)) + s_neg1152;
            #pragma unroll
            for (int t = t0; t < t1; ++t) {
                acc_h[t] = acc_h[t] + w01 * u32_to_h2(xv[t - t0][idx + 0]);
                acc_h[t] = acc_h[t] + w23 * u32_to_h2(xv[t - t0][idx + 1]);
            }
        };
        do_word(q.x, 0);
        do_word(q.y, 2);
        do_word(q.z, 4);
        do_word(q.w, 6);
    };

    if constexpr (NT <= 6) {
        u32x8_t xv[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            if constexpr (NT <= 3) {
                xv[t] = *(xg_u8 + (uint64_t)t * k_u8);
            } else {
                xv[t] = smem_u8_batch(xg_u8 + (uint64_t)t * k_u8);
            }
        }
        fma_chunk(0, NT, xv);
        if constexpr (NT >= 4) __builtin_amdgcn_sched_barrier(0);
    } else {
        // 4 + (NT - 4) s_load_dwordx8 chunks -> LLVM CSEs v_perm_b32 unpack, 7w/SIMD, 0 spills!
        u32x8_t xv0[4];
        #pragma unroll
        for (int t = 0; t < 4; ++t) xv0[t] = smem_u8_batch(xg_u8 + (uint64_t)t * k_u8);
        fma_chunk(0, 4, xv0);
        __builtin_amdgcn_sched_barrier(0);
        u32x8_t xv1[NT - 4];
        #pragma unroll
        for (int t = 4; t < NT; ++t) xv1[t - 4] = smem_u8_batch(xg_u8 + (uint64_t)t * k_u8);
        __builtin_amdgcn_sched_barrier(0);
        fma_chunk(4, NT, xv1);
        __builtin_amdgcn_sched_barrier(0);
    }
}

template <int NT>
static __device__ __forceinline__ void dense_w8_g32_impl(QumaDenseW4Args a) {
    const uint32_t row   = blockIdx.x * 64u + threadIdx.x;
    if (row >= a.M) return;

    const uint32_t m_blk = row >> 6;
    const uint32_t lane  = row & 63u;
    const uint32_t n_grp = a.K >> 5;
    const uint32_t k_u8  = a.K >> 4;

    Q_CGLOBAL(u32x4_t)  w_qs = (Q_CGLOBAL(u32x4_t))a.w_qs_va  + ((uint64_t)m_blk * n_grp * 2u) * 64u + lane;
    Q_CGLOBAL(_Float16) w_sc = (Q_CGLOBAL(_Float16))a.w_sc_va + ((uint64_t)m_blk * n_grp) * 64u + lane;
    Q_CONST(u32x8_t)    x_u8 = (Q_CONST(u32x8_t))a.x_f16_va   + (uint64_t)a.tok_off * k_u8;
    Q_CONST(float)      x_sc = (Q_CONST(float))a.x_sc_va      + (uint64_t)a.tok_off * n_grp;

    // 1 hoisted VGPR (0x64006400) + 2 SGPR perm selectors -> 100% 1-SGPR safe v_perm_b32!
    uint32_t v_magic = 0x64006400u;
    asm volatile("" : "+v"(v_magic));
    uint32_t s_sel01 = 0x05010500u;
    uint32_t s_sel23 = 0x05030502u;
    asm volatile("" : "+s"(s_sel01), "+s"(s_sel23));
    const half2_t s_neg1152 = { (_Float16)-1152.0f, (_Float16)-1152.0f };

    float acc_f32[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc_f32[t] = 0.0f;

    if (n_grp > 0u) {
        u32x4_t  q_next  = load_u4_slc(w_qs);
        _Float16 dh_next = load_h16_slc(w_sc);
        const uint32_t n_sub_tot = n_grp * 2u;

        #pragma nounroll
        for (uint32_t g = 0; g < n_grp; ++g) {
            const _Float16 dh = dh_next;
            if (g + 1u < n_grp) {
                dh_next = load_h16_slc(w_sc + (uint64_t)(g + 1u) * 64u);
            }

            half2_t acc_h[NT];
            #pragma unroll
            for (int t = 0; t < NT; ++t) acc_h[t] = { (_Float16)0.0f, (_Float16)0.0f };

            #pragma nounroll
            for (uint32_t sub = 0; sub < 2u; ++sub) {
                const u32x4_t q = q_next;
                const uint32_t next_idx = g * 2u + sub + 1u;
                if (next_idx < n_sub_tot) {
                    q_next = load_u4_slc(w_qs + (uint64_t)next_idx * 64u);
                }
                w8_step_u4_x8<NT>(q, x_u8 + (uint64_t)g * 2u + sub, k_u8,
                                  v_magic, s_sel01, s_sel23, s_neg1152, acc_h);
            }

            const float dw = (float)dh;
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float xs = x_sc[(uint64_t)t * n_grp + g];
                acc_f32[t] = __builtin_fmaf(hsum_h2(acc_h[t]), dw * xs, acc_f32[t]);
            }
        }
    }

    Q_GLOBAL(float) y = (Q_GLOBAL(float))a.y_f32_va;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        y[(uint64_t)(a.tok_off + t) * a.M + row] = acc_f32[t];
    }
}

// ============================================================================
// 3. Row-Major F16 Wide MatVec & Split-K (SK = 1, 4, 8; NT = 1..8; 0 LDS!)
//    Locked #75 Geometry: grid = (M, SK, 1), block = (64, 1, 1) [1 row / Wave64!]
//      - gdn_ba [64, 2048] (SK=1): 64 Wave64s across all 8 CUs (8x more parallelism, 0 Split-K!)
//      - router [256, 2048] (SK=1): 256 Wave64s (8w/SIMD full saturation, 0 Split-K traffic!)
//      - All 64 lanes cooperate along K with 1024B coalesced global_load_dwordx4 glc slc (512 elems/iter)
//        + 512B coalesced global_load_dwordx2 glc slc (256 elems/iter for SK=8 / K%512==256).
//      - Pipelined batched f32x4 activation loads (zero per-token vmcnt(0) stalls!) +
//        ONE deterministic 6-step Wave64 butterfly (xor 32,16,8,4,2,1) at end of K!
// ============================================================================
static __device__ __forceinline__ float wave64_sum(float x) {
    x += __shfl_xor(x, 32, 64);
    x += __shfl_xor(x, 16, 64);
    x += __shfl_xor(x, 8, 64);
    x += __shfl_xor(x, 4, 64);
    x += __shfl_xor(x, 2, 64);
    x += __shfl_xor(x, 1, 64);
    return x;
}

template <int NT>
static __device__ __forceinline__ void f16_dot4_batched(
        uint32_t w_lo, uint32_t w_hi,
        Q_CGLOBAL(f32x4_t) x_sbase,   // Uniform 64-bit SGPR base: x_f4 + (k >> 2)
        uint32_t lane_f4,             // Divergent 32-bit VGPR index (1 VGPR shared across all NT tokens!)
        uint32_t k_f4,
        float (&acc)[NT]) {
    const half2_t h0 = u32_to_h2(w_lo);
    const half2_t h1 = u32_to_h2(w_hi);
    const float w0 = (float)h0.x, w1 = (float)h0.y;
    const float w2 = (float)h1.x, w3 = (float)h1.y;

    // Issue 2 tokens' float4 activation loads in parallel using SGPR base + 1 shared 32-bit VGPR offset:
    //   -> global_load_dwordx4 v[...], v_off, s[base] -> saves 2*NT VGPRs & eliminates per-token vmcnt(0)!
    #pragma unroll
    for (int base = 0; base < NT; base += 2) {
        constexpr int MAX_C = 2;
        const int rem = (base + MAX_C <= NT) ? MAX_C : (NT - base);
        f32x4_t xv[MAX_C];
        #pragma unroll
        for (int c = 0; c < MAX_C; ++c) {
            if (c < rem) {
                Q_CGLOBAL(f32x4_t) xt = x_sbase + (uint64_t)(base + c) * k_f4;
                asm volatile("" : "+s"(xt));
                xv[c] = xt[lane_f4];
            }
        }
        if constexpr (NT >= 4) __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int c = 0; c < MAX_C; ++c) {
            if (c < rem) {
                float a_t = acc[base + c];
                a_t = __builtin_fmaf(w0, xv[c].x, a_t);
                a_t = __builtin_fmaf(w1, xv[c].y, a_t);
                a_t = __builtin_fmaf(w2, xv[c].z, a_t);
                a_t = __builtin_fmaf(w3, xv[c].w, a_t);
                acc[base + c] = a_t;
            }
        }
        if constexpr (NT >= 4) __builtin_amdgcn_sched_barrier(0);
    }
}

template <int SK, int NT>
static __device__ __forceinline__ void matvec_f16_impl(QumaMatvecF16Args a) {
    const uint32_t r = blockIdx.x;
    if (r >= a.M) return;

    const uint32_t lane    = threadIdx.x;
    const uint32_t s       = (SK > 1) ? blockIdx.y : 0u;
    const uint32_t k_per   = a.K / (uint32_t)SK;
    const uint32_t k_start = s * k_per;
    const uint32_t k_end   = (s + 1u == (uint32_t)SK) ? a.K : (k_start + k_per);
    const uint32_t k_u4    = a.K >> 3;
    const uint32_t k_u2    = a.K >> 2;
    const uint32_t k_f4    = a.K >> 2;

    // Keep row bases UNIFORM in SGPRs so all global_loads share 1 32-bit VGPR lane offset!
    Q_CGLOBAL(u32x4_t) wr_u4 = (Q_CGLOBAL(u32x4_t))a.w_f16_va + (uint64_t)r * k_u4;
    Q_CGLOBAL(u32x2_t) wr_u2 = (Q_CGLOBAL(u32x2_t))a.w_f16_va + (uint64_t)r * k_u2;
    Q_CGLOBAL(f32x4_t) x_f4  = (Q_CGLOBAL(f32x4_t))a.x_f32_va;
    Q_GLOBAL(float)    y     = (Q_GLOBAL(float))a.y_f32_va;

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    uint32_t k = k_start;

    if constexpr (SK == 8) {
        // 512B coalesced weight burst (64 lanes x 4 FP16 = 256 elems/iter; e.g. K=2048, SK=8 -> k_per=256)
        #pragma nounroll
        for (; k + 256u <= k_end; k += 256u) {
            Q_CGLOBAL(u32x2_t) wk = wr_u2 + (k >> 2);
            asm volatile("" : "+s"(wk));
            const u32x2_t wq = load_u2_slc(wk + lane);
            Q_CGLOBAL(f32x4_t) xs = x_f4 + (k >> 2);
            f16_dot4_batched<NT>(wq.x, wq.y, xs, lane, k_f4, acc);
        }
    } else {
        // 1024B coalesced weight burst (64 lanes x 8 FP16 = 512 elems/iter; K=2048/6144/8192/10240, SK=1/4)
        // Double-buffered weight prefetch across ALL NT=1..8 (incl. Native F16 DFlash2 B=6..8!)
        const uint32_t lane2 = lane * 2u;
        if (k + 512u <= k_end) {
            Q_CGLOBAL(u32x4_t) wk0 = wr_u4 + (k >> 3);
            asm volatile("" : "+s"(wk0));
            u32x4_t wq_next = load_u4_slc(wk0 + lane);
            #pragma nounroll
            for (; k + 512u <= k_end; k += 512u) {
                const u32x4_t wq = wq_next;
                if (k + 1024u <= k_end) {
                    Q_CGLOBAL(u32x4_t) wkn = wr_u4 + ((k + 512u) >> 3);
                    asm volatile("" : "+s"(wkn));
                    wq_next = load_u4_slc(wkn + lane);
                }
                Q_CGLOBAL(f32x4_t) xs = x_f4 + (k >> 2);
                f16_dot4_batched<NT>(wq.x, wq.y, xs, lane2,      k_f4, acc);
                if constexpr (NT >= 4) __builtin_amdgcn_sched_barrier(0);
                f16_dot4_batched<NT>(wq.z, wq.w, xs, lane2 + 1u, k_f4, acc);
            }
        }
        // Safe 256-elem tail for any K % 512 == 256 shape (zero overhead on K % 512 == 0!)
        if (k + 256u <= k_end) {
            Q_CGLOBAL(u32x2_t) wk = wr_u2 + (k >> 2);
            asm volatile("" : "+s"(wk));
            const u32x2_t wq = load_u2_slc(wk + lane);
            Q_CGLOBAL(f32x4_t) xs = x_f4 + (k >> 2);
            f16_dot4_batched<NT>(wq.x, wq.y, xs, lane, k_f4, acc);
        }
    }

    // ONE deterministic 64-lane reduction at end of K -> zero LDS, zero barriers, bit-exact BATCH==SEQ!
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float sum = wave64_sum(acc[t]);
        if (lane == 0u) {
            y[((uint64_t)s * (uint32_t)NT + (uint32_t)t) * a.M + r] = sum;
        }
    }
}

// ============================================================================
// 4. Deduplicated MoE Epilogue Helpers (Zero-Race GU SwiGLU & Weighted DN)
// ============================================================================
// GU Geometry: Grid = (8, N*8, 1), Block = (128, 1, 1) [2 Wave64s/WG]
//   - Wave 0 (tid 0..63):   m_blk = blockIdx.x       (gate rows bx*64 + lane)
//   - Wave 1 (tid 64..127): m_blk = blockIdx.x + 8   (up   rows 512 + bx*64 + lane)
//   - Exchanges Wave 1's `up` results via 512B-aligned s_up[SLOTS][64] -> Wave 0 computes silu(g)*u!
template <int NT, int SLOTS, bool ALIASES_LUT>
static __device__ __forceinline__ void moe_gu_store(
        float (&acc)[NT],
        float (&s_up)[SLOTS][64],
        Q_GLOBAL(float) y_out,
        uint32_t wave,
        uint32_t lane,
        uint32_t out_row,
        uint32_t poff,
        uint32_t valid_cnt) {
    if constexpr (ALIASES_LUT) {
        // Ensure Wave 0 finished reading aliased s_lut before Wave 1 writes s_up!
        __syncthreads();
    }
    if constexpr (NT <= SLOTS) {
        if (wave == 1u) {
            #pragma unroll
            for (int p = 0; p < NT; ++p) s_up[p][lane] = acc[p];
        }
        __syncthreads();
        if (wave == 0u) {
            #pragma unroll
            for (int p = 0; p < NT; ++p) {
                if ((uint32_t)p < valid_cnt) {
                    const float u_v = s_up[p][lane];
                    const float res = q_silu(acc[p]) * u_v;
                    y_out[(uint64_t)(poff + (uint32_t)p) * 512u + out_row] = res;
                    if constexpr (NT >= 4) __builtin_amdgcn_sched_barrier(0);
                }
            }
        }
    } else {
        // Chunked handoff using SLOTS-wide 512B/1024B static LDS (only executes once after entire K=2048!)
        #pragma unroll
        for (int base = 0; base < NT; base += SLOTS) {
            if (base > 0) __syncthreads();
            if (wave == 1u) {
                #pragma unroll
                for (int k = 0; k < SLOTS; ++k) s_up[k][lane] = acc[base + k];
            }
            __syncthreads();
            if (wave == 0u) {
                #pragma unroll
                for (int k = 0; k < SLOTS; ++k) {
                    const uint32_t p = (uint32_t)(base + k);
                    if (p < valid_cnt) {
                        const float u_v = s_up[k][lane];
                        const float res = q_silu(acc[base + k]) * u_v;
                        y_out[(uint64_t)(poff + p) * 512u + out_row] = res;
                        if constexpr (NT >= 4) __builtin_amdgcn_sched_barrier(0);
                    }
                }
            }
        }
    }
}

// DN Geometry: Grid = (M/128, N*8, 1), Block = (128, 1, 1)
//   - Multiplies each pair output by pair_w[poff + p] and writes y_out[(poff + p) * M + row] (0 atomicAdd!)
template <int NT>
static __device__ __forceinline__ void moe_dn_store(
        float (&acc)[NT],
        Q_CONST(float) pair_w,
        Q_GLOBAL(float) y_out,
        uint32_t M,
        uint32_t row,
        uint32_t poff,
        uint32_t valid_cnt) {
    #pragma unroll
    for (int p = 0; p < NT; ++p) {
        if ((uint32_t)p < valid_cnt) {
            const uint32_t pid = poff + (uint32_t)p;
            y_out[(uint64_t)pid * M + row] = acc[p] * pair_w[pid];
        }
    }
}

// Load NT safe token/pair row indices (clamped to first valid index -> 0 OOB loads!).
// For IS_DN, row_id[p] = (p < valid_cnt) ? (poff + p) : poff;
// For GU at NT == 8, packing 8 uint8 token IDs into 2 uint32 SGPRs saves 6 SGPRs (0 SGPR spills!).
template <int NT, bool IS_DN>
struct MoeRowIds {
    uint32_t id[NT];
    __device__ __forceinline__ void load(Q_CONST(int32_t) pair_tok, uint32_t poff, uint32_t valid_cnt) {
        if constexpr (IS_DN) {
            #pragma unroll
            for (int p = 0; p < NT; ++p) {
                id[p] = ((uint32_t)p < valid_cnt) ? (poff + (uint32_t)p) : poff;
            }
        } else {
            const uint32_t t0 = (uint32_t)pair_tok[poff];
            id[0] = t0;
            #pragma unroll
            for (int p = 1; p < NT; ++p) {
                id[p] = ((uint32_t)p < valid_cnt) ? (uint32_t)pair_tok[poff + (uint32_t)p] : t0;
            }
        }
    }
    __device__ __forceinline__ uint32_t get(int p) const { return id[p]; }
};

template <>
struct MoeRowIds<8, true> {
    uint32_t base_poff, vcnt; // Only 2 SGPRs instead of 8 -> prevents LICM 16-SGPR pointer hoisting!
    __device__ __forceinline__ void load(Q_CONST(int32_t) pair_tok, uint32_t poff, uint32_t valid_cnt) {
        (void)pair_tok;
        base_poff = poff;
        vcnt      = valid_cnt;
    }
    __device__ __forceinline__ uint32_t get(int p) const {
        return ((uint32_t)p < vcnt) ? (base_poff + (uint32_t)p) : base_poff;
    }
};

template <>
struct MoeRowIds<8, false> {
    uint32_t pk0, pk1; // 8 token IDs packed as uint8 (supports N up to 255!) -> only 2 SGPRs!
    __device__ __forceinline__ void load(Q_CONST(int32_t) pair_tok, uint32_t poff, uint32_t valid_cnt) {
        const uint32_t t0 = (uint32_t)pair_tok[poff] & 0xFFu;
        uint32_t a = t0, b = 0u;
        #pragma unroll
        for (uint32_t p = 1u; p < 4u; ++p) {
            const uint32_t tp = (p < valid_cnt) ? ((uint32_t)pair_tok[poff + p] & 0xFFu) : t0;
            a |= (tp << (p * 8u));
        }
        #pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            const uint32_t tp = ((p + 4u) < valid_cnt) ? ((uint32_t)pair_tok[poff + p + 4u] & 0xFFu) : t0;
            b |= (tp << (p * 8u));
        }
        pk0 = (uint32_t)__builtin_amdgcn_readfirstlane((int)a);
        pk1 = (uint32_t)__builtin_amdgcn_readfirstlane((int)b);
        asm volatile("" : "+s"(pk0), "+s"(pk1));
    }
    __device__ __forceinline__ uint32_t get(int p) const {
        return (p < 4) ? ((pk0 >> (uint32_t)(p * 8)) & 0xFFu)
                       : ((pk1 >> (uint32_t)((p - 4) * 8)) & 0xFFu);
    }
};

// Shared coalesced 256-bit s_load_dwordx8 MoE SMEM-FMA helper (NT = 1, 2, 4, 8):
//   - Used by BOTH 4A-BitMask-FP16 and 4A-Exact (1 uint32 weight word = 16 weights = 1 u32x8_t = 32B!)
//   - NT <= 2: plain non-volatile AS(4) -> s_load_dwordx8.
//   - NT == 4: 4 parallel s_load_dwordx8 BEFORE unpack_lo (hides 100% K$ + LDS latency, 2x fewer waits!).
//   - NT == 8: 2-token s_load_dwordx8 batches (16 SGPRs/batch) with acc_h ordering -> 0 SGPR spills!
template <int NT, bool IS_DN, typename UnpackLoFn, typename UnpackHiFn>
static __device__ __forceinline__ void moe_step_pair_u8(
        uint32_t pk,
        Q_CONST(u32x8_t) x_u8_off,
        const MoeRowIds<NT, IS_DN> &row_ids,
        uint32_t x_stride_u8,
        UnpackLoFn &&unpack_lo,
        UnpackHiFn &&unpack_hi,
        half2_t (&acc_h)[NT]) {
    if constexpr (NT <= 4) {
        u32x8_t xv[NT];
        #pragma unroll
        for (int p = 0; p < NT; ++p) {
            Q_CONST(u32x8_t) xp = x_u8_off + (uint32_t)(row_ids.get(p) * x_stride_u8);
            if constexpr (NT <= 2) {
                xv[p] = *xp;
            } else {
                xv[p] = smem_u8_batch(xp);
            }
        }
        half2_t w0, w1, w2, w3;
        unpack_lo(pk, w0, w1, w2, w3);
        #pragma unroll
        for (int p = 0; p < NT; ++p) {
            acc_h[p] = acc_h[p] + w0 * u32_to_h2(xv[p][0]);
            acc_h[p] = acc_h[p] + w1 * u32_to_h2(xv[p][1]);
            acc_h[p] = acc_h[p] + w2 * u32_to_h2(xv[p][2]);
            acc_h[p] = acc_h[p] + w3 * u32_to_h2(xv[p][3]);
        }
        unpack_hi(pk, w0, w1, w2, w3);
        #pragma unroll
        for (int p = 0; p < NT; ++p) {
            acc_h[p] = acc_h[p] + w0 * u32_to_h2(xv[p][4]);
            acc_h[p] = acc_h[p] + w1 * u32_to_h2(xv[p][5]);
            acc_h[p] = acc_h[p] + w2 * u32_to_h2(xv[p][6]);
            acc_h[p] = acc_h[p] + w3 * u32_to_h2(xv[p][7]);
        }
        if constexpr (NT >= 4) __builtin_amdgcn_sched_barrier(0);
    } else {
        // NT == 8 (pcnt 5..8): unpack ONCE per half (4x fewer unpack VALU ops!),
        // then apply across 2x4-token coalesced s_load_dwordx4 batches (16 SGPRs peak, 0 spills)!
        Q_CONST(u32x4_t) x_u4_lo = (Q_CONST(u32x4_t))x_u8_off;
        const uint32_t x_stride_u4 = x_stride_u8 << 1;

        auto run_half_8 = [&](Q_CONST(u32x4_t) x_base, half2_t w0, half2_t w1, half2_t w2, half2_t w3) {
            asm volatile("" : "+v"(w0), "+v"(w1), "+v"(w2), "+v"(w3));
            #pragma unroll
            for (int base = 0; base < NT; base += 4) {
                uint32_t st_b = x_stride_u4;
                asm volatile("" : "+s"(st_b));
                u32x4_t xvc[4];
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    xvc[c] = smem_u4_batch(x_base + (uint32_t)(row_ids.get(base + c) * st_b));
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    acc_h[base + c] = acc_h[base + c] + w0 * u32_to_h2(xvc[c][0]);
                    acc_h[base + c] = acc_h[base + c] + w1 * u32_to_h2(xvc[c][1]);
                    acc_h[base + c] = acc_h[base + c] + w2 * u32_to_h2(xvc[c][2]);
                    acc_h[base + c] = acc_h[base + c] + w3 * u32_to_h2(xvc[c][3]);
                }
                asm volatile("" : "+v"(acc_h[base]), "+v"(acc_h[base + 1]),
                                  "+v"(acc_h[base + 2]), "+v"(acc_h[base + 3]));
                __builtin_amdgcn_sched_barrier(0);
            }
        };

        half2_t w0, w1, w2, w3;
        unpack_lo(pk, w0, w1, w2, w3);
        run_half_8(x_u4_lo,      w0, w1, w2, w3);
        unpack_hi(pk, w0, w1, w2, w3);
        run_half_8(x_u4_lo + 1u, w0, w1, w2, w3);
    }
}

// ============================================================================
// 4A. W4A16_G64_SOA Deduplicated MoE (Zero-FWHT APEX-I-Mini On-Host Winner!)
//     qs: [E][M/64][K/64][2][64] uvec4, sc: [E][M/64][K/64][64] f16
//     Phase 5: Coalesced 256-bit s_load_dwordx8 across ALL NT=1,2,4,8 (cuts K$ loads &
//              lgkmcnt(0) waits 2x for DFlash2 N=2..8 verify!) + sub-group/g+1 SLC prefetch!
// ============================================================================
template <int NT, bool IS_DN>
static __device__ __forceinline__ void moe_w4g64_pair_u8(
        uint32_t pk0, uint32_t pk1,
        Q_CONST(u32x8_t) x_u8_off,
        const MoeRowIds<NT, IS_DN> &row_ids,
        uint32_t x_stride_u8,
        uint32_t s_m0, uint32_t s_m1, uint32_t v_magic,
        half2_t s_neg1032, half2_t s_scale16, half2_t v_neg72,
        half2_t (&acc_h)[NT]) {
    auto do_unpack = [&](uint32_t pk, half2_t &w01, half2_t &w23, half2_t &w45, half2_t &w67) {
        if constexpr (NT <= 4) {
            unpack_w4_8(pk, s_m0, s_m1, v_magic, s_neg1032, s_scale16, v_neg72, w01, w23, w45, w67);
        } else {
            w01 = u32_to_h2(gcn5_and_or_b32(pk,       s_m0, v_magic)) + s_neg1032;
            w23 = u32_to_h2(gcn5_and_or_b32(pk >> 4,  s_m0, v_magic)) + s_neg1032;
            w45 = u32_to_h2(gcn5_and_or_b32(pk >> 8,  s_m0, v_magic)) + s_neg1032;
            w67 = u32_to_h2(gcn5_and_or_b32(pk >> 12, s_m0, v_magic)) + s_neg1032;
        }
    };

    if constexpr (NT <= 4) {
        u32x8_t xv[NT];
        #pragma unroll
        for (int p = 0; p < NT; ++p) {
            Q_CONST(u32x8_t) xp = x_u8_off + (uint32_t)(row_ids.get(p) * x_stride_u8);
            if constexpr (NT <= 2) {
                xv[p] = *xp;
            } else {
                xv[p] = smem_u8_batch(xp);
            }
        }
        half2_t w01, w23, w45, w67;
        do_unpack(pk0, w01, w23, w45, w67);
        #pragma unroll
        for (int p = 0; p < NT; ++p) {
            acc_h[p] = acc_h[p] + w01 * u32_to_h2(xv[p][0]);
            acc_h[p] = acc_h[p] + w23 * u32_to_h2(xv[p][1]);
            acc_h[p] = acc_h[p] + w45 * u32_to_h2(xv[p][2]);
            acc_h[p] = acc_h[p] + w67 * u32_to_h2(xv[p][3]);
        }
        do_unpack(pk1, w01, w23, w45, w67);
        #pragma unroll
        for (int p = 0; p < NT; ++p) {
            acc_h[p] = acc_h[p] + w01 * u32_to_h2(xv[p][4]);
            acc_h[p] = acc_h[p] + w23 * u32_to_h2(xv[p][5]);
            acc_h[p] = acc_h[p] + w45 * u32_to_h2(xv[p][6]);
            acc_h[p] = acc_h[p] + w67 * u32_to_h2(xv[p][7]);
        }
        if constexpr (NT >= 4) __builtin_amdgcn_sched_barrier(0);
    } else {
        // NT == 8 (pcnt = 5..8, DFlash2 N = 5..8 verify): 2-token s_load_dwordx8 batches (16 SGPRs/batch)
        // Cuts K$ loads & lgkmcnt(0) waits 2x while keeping SGPR <= 96 & 0 spills!
        #pragma unroll
        for (int base = 0; base < NT; base += 2) {
            uint32_t st_b = x_stride_u8;
            asm volatile("" : "+s"(st_b));
            u32x8_t xvc[2];
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                xvc[c] = smem_u8_batch(x_u8_off + (uint32_t)(row_ids.get(base + c) * st_b));
            }
            half2_t w01, w23, w45, w67;
            do_unpack(pk0, w01, w23, w45, w67);
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                acc_h[base + c] = acc_h[base + c] + w01 * u32_to_h2(xvc[c][0]);
                acc_h[base + c] = acc_h[base + c] + w23 * u32_to_h2(xvc[c][1]);
                acc_h[base + c] = acc_h[base + c] + w45 * u32_to_h2(xvc[c][2]);
                acc_h[base + c] = acc_h[base + c] + w67 * u32_to_h2(xvc[c][3]);
            }
            do_unpack(pk1, w01, w23, w45, w67);
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                acc_h[base + c] = acc_h[base + c] + w01 * u32_to_h2(xvc[c][4]);
                acc_h[base + c] = acc_h[base + c] + w23 * u32_to_h2(xvc[c][5]);
                acc_h[base + c] = acc_h[base + c] + w45 * u32_to_h2(xvc[c][6]);
                acc_h[base + c] = acc_h[base + c] + w67 * u32_to_h2(xvc[c][7]);
            }
            asm volatile("" : "+v"(acc_h[base]), "+v"(acc_h[base + 1]));
            __builtin_amdgcn_sched_barrier(0);
        }
    }
}

template <int NT, bool IS_DN>
static __device__ __forceinline__ void moe_w4g64_core(
        Q_CGLOBAL(u32x4_t)  w_qs,
        Q_CGLOBAL(_Float16) w_sc,
        Q_CONST(u32x8_t)    x_u8,
        Q_CONST(float)      x_sc,
        Q_CONST(int32_t)    pair_tok,
        uint32_t n_grp,
        uint32_t poff,
        uint32_t valid_cnt,
        float (&acc_f32)[NT]) {
    MoeRowIds<NT, IS_DN> row_ids;
    row_ids.load(pair_tok, poff, valid_cnt);

    uint32_t v_magic = 0x64006400u;
    asm volatile("" : "+v"(v_magic));
    const uint32_t s_m0 = 0x000F000Fu;
    const half2_t s_neg1032 = { (_Float16)-1032.0f, (_Float16)-1032.0f };

    // For NT <= 4, keep 2nd VGPR hoist (v_neg72 + s_m1) for shiftless unpack;
    // For NT == 8, reuse s_m0 + v_magic + s_neg1032 with >>4/>>12 (saves 1 VGPR + 2 SGPRs -> 0 spills!)
    half2_t v_neg72 = { (_Float16)-72.0f, (_Float16)-72.0f };
    const uint32_t s_m1 = 0x00F000F0u;
    const half2_t s_scale16 = { (_Float16)0.0625f, (_Float16)0.0625f };
    if constexpr (NT <= 4) {
        asm volatile("" : "+v"(v_neg72));
    }

    #pragma unroll
    for (int p = 0; p < NT; ++p) acc_f32[p] = 0.0f;

    const uint32_t x_stride_u8 = n_grp << 2; // n_grp * (64 FP16 / 16 FP16 per u32x8_t)

    auto run_sub = [&](const u32x4_t &q, uint32_t x_sub_off_u8, half2_t (&acc_h)[NT]) {
        Q_CONST(u32x8_t) x_sub_ptr = x_u8 + x_sub_off_u8;
        if constexpr (NT >= 8) asm volatile("" : "+s"(x_sub_ptr));
        moe_w4g64_pair_u8<NT, IS_DN>(q.x, q.y, x_sub_ptr + 0u, row_ids, x_stride_u8,
                                     s_m0, s_m1, v_magic, s_neg1032, s_scale16, v_neg72, acc_h);
        moe_w4g64_pair_u8<NT, IS_DN>(q.z, q.w, x_sub_ptr + 1u, row_ids, x_stride_u8,
                                     s_m0, s_m1, v_magic, s_neg1032, s_scale16, v_neg72, acc_h);
    };

    if constexpr (NT <= 4) {
        // Double-buffered sub-group & g+1 prefetch using ONLY 2 u32x4_t (q + q_next -> 0 VGPR spills!)
        if (n_grp > 0u) {
            u32x4_t  q_next  = load_u4_slc(w_qs);
            _Float16 dh_next = load_h16_slc(w_sc);
            const uint32_t n_sub_tot = n_grp * 2u;

            #pragma nounroll
            for (uint32_t g = 0; g < n_grp; ++g) {
                const _Float16 dh = dh_next;
                if (g + 1u < n_grp) {
                    dh_next = load_h16_slc(w_sc + (uint64_t)(g + 1u) * 64u);
                }

                half2_t acc_h[NT];
                #pragma unroll
                for (int p = 0; p < NT; ++p) acc_h[p] = { (_Float16)0.0f, (_Float16)0.0f };

                #pragma nounroll
                for (uint32_t sub = 0; sub < 2u; ++sub) {
                    const u32x4_t q = q_next;
                    const uint32_t next_idx = g * 2u + sub + 1u;
                    if (next_idx < n_sub_tot) {
                        q_next = load_u4_slc(w_qs + (uint64_t)next_idx * 64u);
                    }
                    run_sub(q, g * 4u + sub * 2u, acc_h);
                }

                const float dw = (float)dh;
                #pragma unroll
                for (int p = 0; p < NT; ++p) {
                    const float xs = x_sc[(uint32_t)(row_ids.get(p) * n_grp) + g];
                    acc_f32[p] = __builtin_fmaf(hsum_h2(acc_h[p]), dw * xs, acc_f32[p]);
                }
            }
        }
    } else {
        // NT == 8 (pcnt 5..8): pin x_sc_g & x_sub_ptr so LLVM never LICM-hoists 16 64-bit pointers!
        #pragma nounroll
        for (uint32_t g = 0; g < n_grp; ++g) {
            const _Float16 dh = load_h16_slc(w_sc + (uint64_t)g * 64u);
            Q_CONST(float) x_sc_g = x_sc + g;
            asm volatile("" : "+s"(x_sc_g));

            half2_t acc_h[NT];
            #pragma unroll
            for (int p = 0; p < NT; ++p) acc_h[p] = { (_Float16)0.0f, (_Float16)0.0f };

            #pragma nounroll
            for (uint32_t sub = 0; sub < 2u; ++sub) {
                const u32x4_t q = load_u4_slc(w_qs + ((uint64_t)g * 2u + sub) * 64u);
                run_sub(q, g * 4u + sub * 2u, acc_h);
            }

            const float dw = (float)dh;
            uint32_t ng_i = n_grp;
            asm volatile("" : "+s"(ng_i));
            #pragma unroll
            for (int p = 0; p < NT; ++p) {
                const float xs = x_sc_g[(uint32_t)(row_ids.get(p) * ng_i)];
                acc_f32[p] = __builtin_fmaf(hsum_h2(acc_h[p]), dw * xs, acc_f32[p]);
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    }
}

// ============================================================================
// 4B. 4A-BitMask-FP16 Deduplicated MoE (0.9375 VALU/wt, 0 LDS in K-loop!)
//     qs: [E][M/64][K/256][4][64] uvec4, sc: [E][M/64][K/256][64] f16
//     1-op unpack: v_and_or_b32(w << sh, 0x88008800, 0x34003400) -> {-1, -0.25, +0.25, +1}
//     Phase 6: Coalesced 256-bit s_load_dwordx8 (1:1 per uint32 weight word = 16 wts!)
//              + double-buffered c+1/g+1 SLC weight & scale prefetch (0 spills, >=6w/SIMD)!
// ============================================================================
template <int NT, bool IS_DN>
static __device__ __forceinline__ void moe_4abm_core(
        Q_CGLOBAL(u32x4_t)  w_qs,
        Q_CGLOBAL(_Float16) w_sc,
        Q_CONST(u32x8_t)    x_u8,
        Q_CONST(float)      x_sc,
        Q_CONST(int32_t)    pair_tok,
        uint32_t n_grp,
        uint32_t poff,
        uint32_t valid_cnt,
        float (&acc_f32)[NT]) {
    MoeRowIds<NT, IS_DN> row_ids;
    row_ids.load(pair_tok, poff, valid_cnt);

    // Hoist 1 VGPR constant (0x34003400) -> v_and_or_b32 uses 1 SGPR (0x88008800), ZERO splitting!
    uint32_t v_3400 = 0x34003400u;
    asm volatile("" : "+v"(v_3400));
    uint32_t s_8800 = 0x88008800u;
    asm volatile("" : "+s"(s_8800));

    #pragma unroll
    for (int p = 0; p < NT; ++p) acc_f32[p] = 0.0f;

    const uint32_t x_stride_u8 = n_grp << 4; // n_grp * (256 FP16 / 16 FP16 per u32x8_t)

    auto run_chunk = [&](const u32x4_t &q, uint32_t x_c_off_u8, half2_t (&acc_h)[NT]) {
        Q_CONST(u32x8_t) x_c_ptr = x_u8 + x_c_off_u8;
        if constexpr (NT >= 8) asm volatile("" : "+s"(x_c_ptr));

        auto step_word = [&](uint32_t pk, uint32_t w_idx) {
            moe_step_pair_u8<NT, IS_DN>(
                pk, x_c_ptr + w_idx, row_ids, x_stride_u8,
                [&](uint32_t pw, half2_t &w0, half2_t &w1, half2_t &w2, half2_t &w3) {
                    w0 = u32_to_h2(gcn5_and_or_b32(pw,      s_8800, v_3400));
                    w1 = u32_to_h2(gcn5_and_or_b32(pw << 1, s_8800, v_3400));
                    w2 = u32_to_h2(gcn5_and_or_b32(pw << 2, s_8800, v_3400));
                    w3 = u32_to_h2(gcn5_and_or_b32(pw << 3, s_8800, v_3400));
                },
                [&](uint32_t pw, half2_t &w4, half2_t &w5, half2_t &w6, half2_t &w7) {
                    const uint32_t pk_hi = pw << 8;
                    w4 = u32_to_h2(gcn5_and_or_b32(pk_hi,      s_8800, v_3400));
                    w5 = u32_to_h2(gcn5_and_or_b32(pk_hi << 1, s_8800, v_3400));
                    w6 = u32_to_h2(gcn5_and_or_b32(pk_hi << 2, s_8800, v_3400));
                    w7 = u32_to_h2(gcn5_and_or_b32(pk_hi << 3, s_8800, v_3400));
                },
                acc_h);
        };

        step_word(q.x, 0u);
        step_word(q.y, 1u);
        step_word(q.z, 2u);
        step_word(q.w, 3u);
    };

    if constexpr (NT <= 4) {
        if (n_grp > 0u) {
            u32x4_t  q_next  = load_u4_slc(w_qs);
            _Float16 dh_next = load_h16_slc(w_sc);
            const uint32_t n_c_tot = n_grp * 4u;

            #pragma nounroll
            for (uint32_t g = 0; g < n_grp; ++g) {
                const _Float16 dh = dh_next;
                if (g + 1u < n_grp) {
                    dh_next = load_h16_slc(w_sc + (uint64_t)(g + 1u) * 64u);
                }

                half2_t acc_h[NT];
                #pragma unroll
                for (int p = 0; p < NT; ++p) acc_h[p] = { (_Float16)0.0f, (_Float16)0.0f };

                #pragma nounroll
                for (uint32_t c = 0; c < 4u; ++c) {
                    const u32x4_t q = q_next;
                    const uint32_t next_idx = g * 4u + c + 1u;
                    if (next_idx < n_c_tot) {
                        q_next = load_u4_slc(w_qs + (uint64_t)next_idx * 64u);
                    }
                    run_chunk(q, g * 16u + c * 4u, acc_h);
                }

                const float dw = (float)dh;
                #pragma unroll
                for (int p = 0; p < NT; ++p) {
                    const float xs = x_sc[(uint32_t)(row_ids.get(p) * n_grp) + g];
                    acc_f32[p] = __builtin_fmaf(hsum_h2(acc_h[p]), dw * xs, acc_f32[p]);
                }
            }
        }
    } else {
        #pragma nounroll
        for (uint32_t g = 0; g < n_grp; ++g) {
            const _Float16 dh = load_h16_slc(w_sc + (uint64_t)g * 64u);
            Q_CONST(float) x_sc_g = x_sc + g;
            asm volatile("" : "+s"(x_sc_g));

            half2_t acc_h[NT];
            #pragma unroll
            for (int p = 0; p < NT; ++p) acc_h[p] = { (_Float16)0.0f, (_Float16)0.0f };

            #pragma nounroll
            for (uint32_t c = 0; c < 4u; ++c) {
                const u32x4_t q = load_u4_slc(w_qs + ((uint64_t)g * 4u + c) * 64u);
                run_chunk(q, g * 16u + c * 4u, acc_h);
            }

            const float dw = (float)dh;
            uint32_t ng_i = n_grp;
            asm volatile("" : "+s"(ng_i));
            #pragma unroll
            for (int p = 0; p < NT; ++p) {
                const float xs = x_sc_g[(uint32_t)(row_ids.get(p) * ng_i)];
                acc_f32[p] = __builtin_fmaf(hsum_h2(acc_h[p]), dw * xs, acc_f32[p]);
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    }
}

// ============================================================================
// 4C. 4A-Exact Deduplicated MoE (TRUE 0-LDS GCN5 v_perm_b32 Register LUT, 0.0 ULP!)
//     Levels: {-1.0 (0xBC00), -36/121 (0xB4C3), +36/121 (0x34C3), +1.0 (0x3C00)}
//     Phase 7: Eliminates 2 KiB LDS LUT256 & 112 bank-conflicting ds_read_b64 completely!
//              Packs 4 high bytes (0x3C34B4BC) + 4 low bytes (0x00C3C300) into 2 VGPRs;
//              pk (even wts at [1:0]/[5:4]) & pk>>2 (odd wts at [1:0]/[5:4]) -> 1.5625 VALU/wt,
//              0.0 ULP bit-exact on existing M2/M3/M4 .quma files (ZERO reconversion!),
//              0 B LDS on DN / 512 B epilogue-only on GU, coalesced s_load_x8 + g+1 SLC prefetch!
// ============================================================================
template <int NT, bool IS_DN>
static __device__ __forceinline__ void moe_4a_exact_core(
        Q_CGLOBAL(u32x4_t)  w_qs,
        Q_CGLOBAL(_Float16) w_sc,
        Q_CONST(u32x8_t)    x_u8,
        Q_CONST(float)      x_sc,
        Q_CONST(int32_t)    pair_tok,
        uint32_t n_grp,
        uint32_t poff,
        uint32_t valid_cnt,
        float (&acc_f32)[NT]) {
    MoeRowIds<NT, IS_DN> row_ids;
    row_ids.load(pair_tok, poff, valid_cnt);

    // Hoist VGPR + SGPR constants outside K-loop -> 100% 1-SGPR safe, ZERO instruction splitting!
    // Putting s_hi in an SGPR (v_perm_b32 d, s_hi, v_lo, v_sel -> 1 SGPR + 2 VGPR!) saves 1 full VGPR across NT=1..8!
    uint32_t s_hi   = 0x3C34B4BCu; // high bytes of {0xBC00, 0xB4C3, 0x34C3, 0x3C00}
    uint32_t v_lo   = 0x00C3C300u; // low  bytes of {0xBC00, 0xB4C3, 0x34C3, 0x3C00}
    uint32_t v_0400 = 0x04000400u;
    asm volatile("" : "+s"(s_hi), "+v"(v_lo), "+v"(v_0400));

    uint32_t s_0303 = 0x03030303u;
    uint32_t s_p0   = 0x04040000u, s_p1 = 0x05050101u;
    uint32_t s_p2   = 0x06060202u, s_p3 = 0x07070303u;
    asm volatile("" : "+s"(s_0303));
    if constexpr (NT <= 4) asm volatile("" : "+s"(s_p0), "+s"(s_p1), "+s"(s_p2), "+s"(s_p3));

    #pragma unroll
    for (int p = 0; p < NT; ++p) acc_f32[p] = 0.0f;

    const uint32_t x_stride_u8 = n_grp << 4;

    auto run_chunk = [&](const u32x4_t &q, uint32_t x_c_off_u8, half2_t (&acc_h)[NT]) {
        Q_CONST(u32x8_t) x_c_ptr = x_u8 + x_c_off_u8;
        if constexpr (NT >= 8) asm volatile("" : "+s"(x_c_ptr));

        if constexpr (NT <= 4) {
            auto step_word = [&](uint32_t pk, uint32_t w_idx) {
                moe_step_pair_u8<NT, IS_DN>(
                    pk, x_c_ptr + w_idx, row_ids, x_stride_u8,
                    [&](uint32_t pw, half2_t &w0, half2_t &w1, half2_t &w2, half2_t &w3) {
                        const uint32_t pw2 = pw >> 2;
                        const uint32_t p01 = gcn5_perm_b32(pw2, pw, s_p0);
                        w0 = u32_to_h2(gcn5_perm_b32_svv(s_hi, v_lo, gcn5_and_or_b32(p01,      s_0303, v_0400)));
                        w1 = u32_to_h2(gcn5_perm_b32_svv(s_hi, v_lo, gcn5_and_or_b32(p01 >> 4, s_0303, v_0400)));
                        const uint32_t p23 = gcn5_perm_b32(pw2, pw, s_p1);
                        w2 = u32_to_h2(gcn5_perm_b32_svv(s_hi, v_lo, gcn5_and_or_b32(p23,      s_0303, v_0400)));
                        w3 = u32_to_h2(gcn5_perm_b32_svv(s_hi, v_lo, gcn5_and_or_b32(p23 >> 4, s_0303, v_0400)));
                    },
                    [&](uint32_t pw, half2_t &w4, half2_t &w5, half2_t &w6, half2_t &w7) {
                        const uint32_t pw2 = pw >> 2;
                        const uint32_t p45 = gcn5_perm_b32(pw2, pw, s_p2);
                        w4 = u32_to_h2(gcn5_perm_b32_svv(s_hi, v_lo, gcn5_and_or_b32(p45,      s_0303, v_0400)));
                        w5 = u32_to_h2(gcn5_perm_b32_svv(s_hi, v_lo, gcn5_and_or_b32(p45 >> 4, s_0303, v_0400)));
                        const uint32_t p67 = gcn5_perm_b32(pw2, pw, s_p3);
                        w6 = u32_to_h2(gcn5_perm_b32_svv(s_hi, v_lo, gcn5_and_or_b32(p67,      s_0303, v_0400)));
                        w7 = u32_to_h2(gcn5_perm_b32_svv(s_hi, v_lo, gcn5_and_or_b32(p67 >> 4, s_0303, v_0400)));
                    },
                    acc_h);
            };
            step_word(q.x, 0u);
            step_word(q.y, 1u);
            step_word(q.z, 2u);
            step_word(q.w, 3u);
        } else {
            // NT == 8 (pcnt 5..8): unpack 2 half2s (4 wts = 2 VGPRs) ONCE and reuse across 2x4-token
            // s_load_dwordx2 batches (only 8 SGPRs + 2 weight VGPRs live -> 0 spills, 4x less unpack!)
            Q_CONST(uint32_t) x_c_u32 = (Q_CONST(uint32_t))x_c_ptr;
            const uint32_t x_stride_u32 = x_stride_u8 << 3;

            auto run_pair_8 = [&](uint32_t pw, uint32_t s_psel, uint32_t u32_off) {
                const uint32_t p   = gcn5_perm_b32(pw >> 2, pw, s_psel);
                half2_t wA = u32_to_h2(gcn5_perm_b32_svv(s_hi, v_lo, gcn5_and_or_b32(p,      s_0303, v_0400)));
                half2_t wB = u32_to_h2(gcn5_perm_b32_svv(s_hi, v_lo, gcn5_and_or_b32(p >> 4, s_0303, v_0400)));
                Q_CONST(uint32_t) xb = x_c_u32 + u32_off;
                asm volatile("" : "+s"(xb), "+v"(wA), "+v"(wB));
                #pragma unroll
                for (int base = 0; base < NT; base += 4) {
                    uint32_t st_b = x_stride_u32;
                    asm volatile("" : "+s"(st_b));
                    u32x2_a4_t xvc[4];
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        xvc[c] = smem_u2_a4_batch(xb + (uint32_t)(row_ids.get(base + c) * st_b));
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        acc_h[base + c] = acc_h[base + c] + wA * u32_to_h2(xvc[c][0]);
                        acc_h[base + c] = acc_h[base + c] + wB * u32_to_h2(xvc[c][1]);
                    }
                    asm volatile("" : "+v"(acc_h[base]), "+v"(acc_h[base + 1]),
                                      "+v"(acc_h[base + 2]), "+v"(acc_h[base + 3]));
                    __builtin_amdgcn_sched_barrier(0);
                }
            };

            auto step_word_8 = [&](uint32_t pk, uint32_t w_idx) {
                const uint32_t base_off = w_idx << 3;
                run_pair_8(pk, s_p0, base_off + 0u);
                run_pair_8(pk, s_p1, base_off + 2u);
                run_pair_8(pk, s_p2, base_off + 4u);
                run_pair_8(pk, s_p3, base_off + 6u);
            };
            step_word_8(q.x, 0u);
            step_word_8(q.y, 1u);
            step_word_8(q.z, 2u);
            step_word_8(q.w, 3u);
        }
    };

    if constexpr (NT <= 4) {
        if (n_grp > 0u) {
            u32x4_t  q_next  = load_u4_slc(w_qs);
            _Float16 dh_next = load_h16_slc(w_sc);
            const uint32_t n_c_tot = n_grp * 4u;

            #pragma nounroll
            for (uint32_t g = 0; g < n_grp; ++g) {
                const _Float16 dh = dh_next;
                if (g + 1u < n_grp) {
                    dh_next = load_h16_slc(w_sc + (uint64_t)(g + 1u) * 64u);
                }

                half2_t acc_h[NT];
                #pragma unroll
                for (int p = 0; p < NT; ++p) acc_h[p] = { (_Float16)0.0f, (_Float16)0.0f };

                #pragma nounroll
                for (uint32_t c = 0; c < 4u; ++c) {
                    const u32x4_t q = q_next;
                    const uint32_t next_idx = g * 4u + c + 1u;
                    if (next_idx < n_c_tot) {
                        q_next = load_u4_slc(w_qs + (uint64_t)next_idx * 64u);
                    }
                    run_chunk(q, g * 16u + c * 4u, acc_h);
                }

                const float dw = (float)dh;
                #pragma unroll
                for (int p = 0; p < NT; ++p) {
                    const float xs = x_sc[(uint32_t)(row_ids.get(p) * n_grp) + g];
                    acc_f32[p] = __builtin_fmaf(hsum_h2(acc_h[p]), dw * xs, acc_f32[p]);
                }
            }
        }
    } else {
        #pragma nounroll
        for (uint32_t g = 0; g < n_grp; ++g) {
            const _Float16 dh = load_h16_slc(w_sc + (uint64_t)g * 64u);
            Q_CONST(float) x_sc_g = x_sc + g;
            asm volatile("" : "+s"(x_sc_g));

            half2_t acc_h[NT];
            #pragma unroll
            for (int p = 0; p < NT; ++p) acc_h[p] = { (_Float16)0.0f, (_Float16)0.0f };

            #pragma nounroll
            for (uint32_t c = 0; c < 4u; ++c) {
                const u32x4_t q = load_u4_slc(w_qs + ((uint64_t)g * 4u + c) * 64u);
                run_chunk(q, g * 16u + c * 4u, acc_h);
            }

            const float dw = (float)dh;
            uint32_t ng_i = n_grp;
            asm volatile("" : "+s"(ng_i));
            #pragma unroll
            for (int p = 0; p < NT; ++p) {
                const float xs = x_sc_g[(uint32_t)(row_ids.get(p) * ng_i)];
                acc_f32[p] = __builtin_fmaf(hsum_h2(acc_h[p]), dw * xs, acc_f32[p]);
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    }
}

// ============================================================================
// 4D. Base-5 LUT125 Deduplicated MoE (1 KiB Static LDS, 11.06 dB, 0 Spills!)
//     qs: [E][M/64][K/256][10][64] uint64_t (9 triplets = 27 wts in 63 bits)
//     sc: [E][M/64][K/256][64] f16
//     Levels: {-1.0 (0xBC00), -52/121 (0xB6E0), 0.0 (0x0000), +52/121 (0x36E0), +1.0 (0x3C00)}
//     Phase 6: 3-tp macro-steps using coalesced 256-bit s_load_dwordx8 (u32x8_a4_t) + s_load_dword
//              (9 half2s = 18 weights per macro-step -> 4.5x fewer SMEM ops, 3x fewer lgkmcnt waits!)
//              + exact u32x2_a4_t tail at r==4, tp==6 (kh=126..127, 0 OOB!)
//              + double-buffered (v0_next, v1_next, dh_next) global_load_dwordx2 glc slc prefetch!
// ============================================================================
static __device__ __forceinline__ void init_lut125_base5(u32x2_t *s_lut, uint32_t tid) {
    constexpr uint16_t B5[5] = { 0xBC00u, 0xB6E0u, 0x0000u, 0x36E0u, 0x3C00u };
    const uint32_t c  = (tid < 125u) ? tid : 62u; // code 62 = (2,2,2) -> (0,0,0)
    const uint32_t i0 = c % 5u;
    const uint32_t i1 = (c / 5u) % 5u;
    const uint32_t i2 = c / 25u;
    const uint32_t lo = (uint32_t)B5[i0] | ((uint32_t)B5[i1] << 16);
    const uint32_t hi = (uint32_t)B5[i2]; // high half = 0.0h
    s_lut[tid] = { lo, hi };
    __syncthreads();
}

static __device__ __forceinline__ void b5_lut_weights(
        const u32x2_t *s_lut, uint32_t cA, uint32_t cB,
        half2_t &w01, half2_t &w23, half2_t &w45) {
    const u32x2_t la = s_lut[cA]; // (w0, w1), (w2, 0)
    const u32x2_t lb = s_lut[cB]; // (w3, w4), (w5, 0)
    w01 = u32_to_h2(la.x);
    w23 = u32_to_h2(__builtin_amdgcn_perm(lb.x, la.y, 0x05040100u));
    w45 = u32_to_h2(__builtin_amdgcn_perm(lb.y, lb.x, 0x05040302u));
}

template <int NT, bool IS_DN>
static __device__ __forceinline__ void moe_base5_run_r(
        const u32x2_t *s_lut,
        uint64_t v0, uint64_t v1,
        uint32_t r,
        Q_CONST(uint32_t) x_h2_g,
        const MoeRowIds<NT, IS_DN> &row_ids,
        uint32_t k_h2,
        half2_t (&acc_h)[NT]) {
    uint32_t kh = r * 27u;
    const uint32_t n_macro = (r < 4u) ? 3u : 2u; // r<4: 9 tps = 3x3; r==4: 7 tps = 2x3 + 1 tail!

    #pragma nounroll
    for (uint32_t m = 0; m < n_macro; ++m) {
        // Direct value extraction by macro-step m=0,1,2 -> ZERO reference alloca, ZERO scratch!
        //   m=0 (tp 0..2): 42 bits from v0[0..41] -> v0 >>= 42
        //   m=1 (tp 3..5): 21 bits from v0[0..20] + 21 bits from v1[0..20] -> v1 >>= 21
        //   m=2 (tp 6..8): 42 bits from v1[0..41] -> v1 >>= 42
        uint32_t cA0, cB0, cA1, cB1, cA2, cB2;
        if (m == 0u) {
            cA0 = (uint32_t)( v0        & 0x7Fu);
            cB0 = (uint32_t)((v0 >>  7) & 0x7Fu);
            cA1 = (uint32_t)((v0 >> 14) & 0x7Fu);
            cB1 = (uint32_t)((v0 >> 21) & 0x7Fu);
            cA2 = (uint32_t)((v0 >> 28) & 0x7Fu);
            cB2 = (uint32_t)((v0 >> 35) & 0x7Fu);
            v0 >>= 42;
        } else if (m == 1u) {
            cA0 = (uint32_t)( v0        & 0x7Fu);
            cB0 = (uint32_t)((v0 >>  7) & 0x7Fu);
            cA1 = (uint32_t)((v0 >> 14) & 0x7Fu);
            cB1 = (uint32_t)( v1        & 0x7Fu);
            cA2 = (uint32_t)((v1 >>  7) & 0x7Fu);
            cB2 = (uint32_t)((v1 >> 14) & 0x7Fu);
            v1 >>= 21;
        } else {
            cA0 = (uint32_t)( v1        & 0x7Fu);
            cB0 = (uint32_t)((v1 >>  7) & 0x7Fu);
            cA1 = (uint32_t)((v1 >> 14) & 0x7Fu);
            cB1 = (uint32_t)((v1 >> 21) & 0x7Fu);
            cA2 = (uint32_t)((v1 >> 28) & 0x7Fu);
            cB2 = (uint32_t)((v1 >> 35) & 0x7Fu);
            v1 >>= 42;
        }

        Q_CONST(uint32_t) x_kh = x_h2_g + kh;
        if constexpr (NT >= 4) asm volatile("" : "+s"(x_kh));

        if constexpr (NT <= 4) {
            // Issue ALL NT tokens' s_load_dwordx8 (offset 0) + s_load_dword (offset 0x20) on ONE pinned xp!
            // Both return on ONE shared s_waitcnt lgkmcnt(0) overlapped with ds_read_b64 (kh+8 <= 125 < 128, 0 OOB!).
            u32x8_a4_t x8[NT];
            uint32_t   xL[NT];
            #pragma unroll
            for (int p = 0; p < NT; ++p) {
                Q_CONST(uint32_t) xp = x_kh + (uint32_t)(row_ids.get(p) * k_h2);
                if constexpr (NT >= 4) asm volatile("" : "+s"(xp));
                x8[p] = *((Q_CONST(u32x8_a4_t))xp);
                xL[p] = xp[8];
            }
            half2_t w01, w23, w45;
            b5_lut_weights(s_lut, cA0, cB0, w01, w23, w45);
            #pragma unroll
            for (int p = 0; p < NT; ++p) {
                acc_h[p] = acc_h[p] + w01 * u32_to_h2(x8[p][0]);
                acc_h[p] = acc_h[p] + w23 * u32_to_h2(x8[p][1]);
                acc_h[p] = acc_h[p] + w45 * u32_to_h2(x8[p][2]);
            }
            b5_lut_weights(s_lut, cA1, cB1, w01, w23, w45);
            #pragma unroll
            for (int p = 0; p < NT; ++p) {
                acc_h[p] = acc_h[p] + w01 * u32_to_h2(x8[p][3]);
                acc_h[p] = acc_h[p] + w23 * u32_to_h2(x8[p][4]);
                acc_h[p] = acc_h[p] + w45 * u32_to_h2(x8[p][5]);
            }
            b5_lut_weights(s_lut, cA2, cB2, w01, w23, w45);
            #pragma unroll
            for (int p = 0; p < NT; ++p) {
                acc_h[p] = acc_h[p] + w01 * u32_to_h2(x8[p][6]);
                acc_h[p] = acc_h[p] + w23 * u32_to_h2(x8[p][7]);
                acc_h[p] = acc_h[p] + w45 * u32_to_h2(xL[p]);
            }
            if constexpr (NT >= 4) __builtin_amdgcn_sched_barrier(0);
        } else {
            // NT == 8 (pcnt 5..8): lookup each triplet ONCE (4x fewer ds_read_b64 & v_perm_b32!),
            // overlapping p=0..3 SMEM loads with ds_read_b64, then reusing w01/w23/w45 on p=4..7 (12 SGPRs, 0 spills)!
            auto run_trip_8 = [&](uint32_t cA, uint32_t cB, uint32_t kh_off) {
                Q_CONST(uint32_t) x_t = x_kh + kh_off;
                uint32_t st_b0 = k_h2;
                asm volatile("" : "+s"(x_t), "+s"(st_b0));
                u32x2_a4_t x2_0[4];
                uint32_t   xL_0[4];
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    Q_CONST(uint32_t) xp = x_t + (uint32_t)(row_ids.get(c) * st_b0);
                    asm volatile("" : "+s"(xp));
                    x2_0[c] = *((Q_CONST(u32x2_a4_t))xp);
                    xL_0[c] = xp[2];
                }
                half2_t w01, w23, w45;
                b5_lut_weights(s_lut, cA, cB, w01, w23, w45);
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    acc_h[c] = acc_h[c] + w01 * u32_to_h2(x2_0[c][0]);
                    acc_h[c] = acc_h[c] + w23 * u32_to_h2(x2_0[c][1]);
                    acc_h[c] = acc_h[c] + w45 * u32_to_h2(xL_0[c]);
                }
                asm volatile("" : "+v"(acc_h[0]), "+v"(acc_h[1]), "+v"(acc_h[2]), "+v"(acc_h[3]),
                                  "+v"(w01), "+v"(w23), "+v"(w45));
                __builtin_amdgcn_sched_barrier(0);
                uint32_t st_b1 = k_h2;
                asm volatile("" : "+s"(st_b1));
                u32x2_a4_t x2_1[4];
                uint32_t   xL_1[4];
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    Q_CONST(uint32_t) xp = x_t + (uint32_t)(row_ids.get(4 + c) * st_b1);
                    asm volatile("" : "+s"(xp));
                    x2_1[c] = *((Q_CONST(u32x2_a4_t))xp);
                    xL_1[c] = xp[2];
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    acc_h[4 + c] = acc_h[4 + c] + w01 * u32_to_h2(x2_1[c][0]);
                    acc_h[4 + c] = acc_h[4 + c] + w23 * u32_to_h2(x2_1[c][1]);
                    acc_h[4 + c] = acc_h[4 + c] + w45 * u32_to_h2(xL_1[c]);
                }
                asm volatile("" : "+v"(acc_h[4]), "+v"(acc_h[5]), "+v"(acc_h[6]), "+v"(acc_h[7]));
                __builtin_amdgcn_sched_barrier(0);
            };
            run_trip_8(cA0, cB0, 0u);
            run_trip_8(cA1, cB1, 3u);
            run_trip_8(cA2, cB2, 6u);
        }
        kh += 9u;
    }

    // Exact tail for r == 4, tp == 6 (kh = 126..127): v1 already shifted >>= 21 by m==1 -> bits [0..13]!
    if (r == 4u) {
        const uint32_t cA = (uint32_t)( v1       & 0x7Fu);
        const uint32_t cB = (uint32_t)((v1 >> 7) & 0x7Fu);
        const u32x2_t la  = s_lut[cA];
        const u32x2_t lb  = s_lut[cB];
        const half2_t w01 = u32_to_h2(la.x);
        const half2_t w23 = u32_to_h2(__builtin_amdgcn_perm(lb.x, la.y, 0x05040100u));
        Q_CONST(uint32_t) x_kh = x_h2_g + 126u;
        if constexpr (NT >= 4) asm volatile("" : "+s"(x_kh));
        uint32_t st_t = k_h2;
        if constexpr (NT >= 8) asm volatile("" : "+s"(st_t));
        #pragma unroll
        for (int p = 0; p < NT; ++p) {
            Q_CONST(uint32_t) xp = x_kh + (uint32_t)(row_ids.get(p) * st_t);
            const u32x2_a4_t x2 = (NT <= 2) ? *((Q_CONST(u32x2_a4_t))xp) : smem_u2_a4_batch(xp);
            acc_h[p] = acc_h[p] + w01 * u32_to_h2(x2[0]);
            acc_h[p] = acc_h[p] + w23 * u32_to_h2(x2[1]);
            if constexpr (NT >= 8) asm volatile("" : "+v"(acc_h[p]));
        }
    }
}

template <int NT, bool IS_DN>
static __device__ __forceinline__ void moe_base5_core(
        const u32x2_t *s_lut,
        Q_CGLOBAL(uint64_t) w_qs,
        Q_CGLOBAL(_Float16) w_sc,
        Q_CONST(uint32_t)   x_h2,
        Q_CONST(float)      x_sc,
        Q_CONST(int32_t)    pair_tok,
        uint32_t n_grp,
        uint32_t k_h2,
        uint32_t poff,
        uint32_t valid_cnt,
        float (&acc_f32)[NT]) {
    MoeRowIds<NT, IS_DN> row_ids;
    row_ids.load(pair_tok, poff, valid_cnt);

    #pragma unroll
    for (int p = 0; p < NT; ++p) acc_f32[p] = 0.0f;

    if constexpr (NT <= 4) {
        // Double-buffered (v0_next, v1_next, dh_next) global_load_dwordx2/ushort glc slc prefetch!
        if (n_grp > 0u) {
            uint64_t v0_next = load_u64_slc(w_qs + 0u);
            uint64_t v1_next = load_u64_slc(w_qs + 64u);
            _Float16 dh_next = load_h16_slc(w_sc);
            const uint32_t n_r_tot = n_grp * 5u;

            #pragma nounroll
            for (uint32_t g = 0; g < n_grp; ++g) {
                const _Float16 dh = dh_next;
                if (g + 1u < n_grp) {
                    dh_next = load_h16_slc(w_sc + (uint64_t)(g + 1u) * 64u);
                }
                Q_CONST(uint32_t) x_h2_g = x_h2 + (uint64_t)g * 128u;
                Q_CONST(float)    x_sc_g = x_sc + g;
                if constexpr (NT >= 4) asm volatile("" : "+s"(x_h2_g), "+s"(x_sc_g));

                half2_t acc_h[NT];
                #pragma unroll
                for (int p = 0; p < NT; ++p) acc_h[p] = { (_Float16)0.0f, (_Float16)0.0f };

                #pragma nounroll
                for (uint32_t r = 0; r < 5u; ++r) {
                    const uint64_t v0 = v0_next;
                    const uint64_t v1 = v1_next;
                    const uint32_t next_r = g * 5u + r + 1u;
                    if (next_r < n_r_tot) {
                        v0_next = load_u64_slc(w_qs + ((uint64_t)next_r * 2u + 0u) * 64u);
                        v1_next = load_u64_slc(w_qs + ((uint64_t)next_r * 2u + 1u) * 64u);
                    }
                    moe_base5_run_r<NT, IS_DN>(s_lut, v0, v1, r, x_h2_g, row_ids, k_h2, acc_h);
                }

                const float dw = (float)dh;
                uint32_t ng_i = n_grp;
                if constexpr (NT >= 4) asm volatile("" : "+s"(ng_i));
                #pragma unroll
                for (int p = 0; p < NT; ++p) {
                    const float xs = x_sc_g[(uint32_t)(row_ids.get(p) * ng_i)];
                    acc_f32[p] = __builtin_fmaf(hsum_h2(acc_h[p]), dw * xs, acc_f32[p]);
                }
            }
        }
    } else {
        #pragma nounroll
        for (uint32_t g = 0; g < n_grp; ++g) {
            const _Float16 dh = load_h16_slc(w_sc + (uint64_t)g * 64u);
            Q_CONST(uint32_t) x_h2_g = x_h2 + (uint64_t)g * 128u;
            Q_CONST(float)    x_sc_g = x_sc + g;
            asm volatile("" : "+s"(x_h2_g), "+s"(x_sc_g));

            half2_t acc_h[NT];
            #pragma unroll
            for (int p = 0; p < NT; ++p) acc_h[p] = { (_Float16)0.0f, (_Float16)0.0f };

            #pragma nounroll
            for (uint32_t r = 0; r < 5u; ++r) {
                const uint64_t v0 = load_u64_slc(w_qs + ((uint64_t)g * 10u + r * 2u + 0u) * 64u);
                const uint64_t v1 = load_u64_slc(w_qs + ((uint64_t)g * 10u + r * 2u + 1u) * 64u);
                moe_base5_run_r<NT, IS_DN>(s_lut, v0, v1, r, x_h2_g, row_ids, k_h2, acc_h);
            }

            const float dw = (float)dh;
            uint32_t ng_i = n_grp;
            asm volatile("" : "+s"(ng_i));
            #pragma unroll
            for (int p = 0; p < NT; ++p) {
                const float xs = x_sc_g[(uint32_t)(row_ids.get(p) * ng_i)];
                acc_f32[p] = __builtin_fmaf(hsum_h2(acc_h[p]), dw * xs, acc_f32[p]);
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    }
}

// ============================================================================
// Unified MoE Dispatch Wrapper (pcnt == 1, 2, <=4, <=8 zero-scratch fast paths)
// ============================================================================
enum MoeFmtKind { MOE_W4G64 = 0, MOE_4ABM = 1, MOE_4A_EXACT = 2, MOE_BASE5 = 3 };

template <MoeFmtKind FMT, bool IS_DN, int NT>
static __device__ __forceinline__ void moe_exec_nt(
        QumaMoeMatmulArgs a,
        const u32x2_t *s_lut,
        uint64_t w_exp_va,
        uint32_t m_blk,
        uint32_t lane,
        uint32_t poff,
        uint32_t valid_cnt,
        float (&acc)[NT]) {
    Q_CONST(int32_t) pair_tok = (Q_CONST(int32_t))a.pair_tok_va;
    Q_CONST(float)   x_sc     = (Q_CONST(float))a.x_sc_va;

    if constexpr (FMT == MOE_W4G64) {
        const uint32_t n_grp = a.K >> 6;
        Q_CGLOBAL(u32x4_t)  w_qs = (Q_CGLOBAL(u32x4_t))w_exp_va + ((uint64_t)m_blk * n_grp * 2u) * 64u + lane;
        Q_CGLOBAL(_Float16) w_sc = (Q_CGLOBAL(_Float16))(w_exp_va + a.qs_bytes) + ((uint64_t)m_blk * n_grp) * 64u + lane;
        Q_CONST(u32x8_t)    x_u8 = (Q_CONST(u32x8_t))a.x_f16_va;
        moe_w4g64_core<NT, IS_DN>(w_qs, w_sc, x_u8, x_sc, pair_tok, n_grp, poff, valid_cnt, acc);
    } else if constexpr (FMT == MOE_4ABM) {
        const uint32_t n_grp = a.K >> 8;
        Q_CGLOBAL(u32x4_t)  w_qs = (Q_CGLOBAL(u32x4_t))w_exp_va + ((uint64_t)m_blk * n_grp * 4u) * 64u + lane;
        Q_CGLOBAL(_Float16) w_sc = (Q_CGLOBAL(_Float16))(w_exp_va + a.qs_bytes) + ((uint64_t)m_blk * n_grp) * 64u + lane;
        Q_CONST(u32x8_t)    x_u8 = (Q_CONST(u32x8_t))a.x_f16_va;
        moe_4abm_core<NT, IS_DN>(w_qs, w_sc, x_u8, x_sc, pair_tok, n_grp, poff, valid_cnt, acc);
    } else if constexpr (FMT == MOE_4A_EXACT) {
        const uint32_t n_grp = a.K >> 8;
        Q_CGLOBAL(u32x4_t)  w_qs = (Q_CGLOBAL(u32x4_t))w_exp_va + ((uint64_t)m_blk * n_grp * 4u) * 64u + lane;
        Q_CGLOBAL(_Float16) w_sc = (Q_CGLOBAL(_Float16))(w_exp_va + a.qs_bytes) + ((uint64_t)m_blk * n_grp) * 64u + lane;
        Q_CONST(u32x8_t)    x_u8 = (Q_CONST(u32x8_t))a.x_f16_va;
        moe_4a_exact_core<NT, IS_DN>(w_qs, w_sc, x_u8, x_sc, pair_tok, n_grp, poff, valid_cnt, acc);
    } else {
        const uint32_t n_grp = a.K >> 8;
        const uint32_t k_h2  = a.K >> 1;
        Q_CGLOBAL(uint64_t) w_qs = (Q_CGLOBAL(uint64_t))w_exp_va + ((uint64_t)m_blk * n_grp * 10u) * 64u + lane;
        Q_CGLOBAL(_Float16) w_sc = (Q_CGLOBAL(_Float16))(w_exp_va + a.qs_bytes) + ((uint64_t)m_blk * n_grp) * 64u + lane;
        Q_CONST(uint32_t)   x_h2 = (Q_CONST(uint32_t))a.x_f16_va;
        moe_base5_core<NT, IS_DN>(s_lut, w_qs, w_sc, x_h2, x_sc, pair_tok, n_grp, k_h2, poff, valid_cnt, acc);
    }
}

template <MoeFmtKind FMT, int GU_SLOTS, bool ALIASES_LUT>
static __device__ __forceinline__ void moe_gu_dispatch(
        QumaMoeMatmulArgs a,
        const u32x2_t *s_lut,
        float (&s_up)[GU_SLOTS][64]) {
    const uint32_t u      = blockIdx.y;
    const uint32_t n_uniq = (uint32_t)(*((Q_CONST(int32_t))a.n_uniq_va));
    if (u >= n_uniq) return;

    const uint32_t tid = threadIdx.x;
    if constexpr (FMT == MOE_BASE5)    init_lut125_base5(const_cast<u32x2_t*>(s_lut), tid);

    const uint32_t exp_id  = (uint32_t)((Q_CONST(int32_t))a.uniq_exp_va)[u];
    const uint32_t poff    = (uint32_t)((Q_CONST(int32_t))a.uniq_off_va)[u];
    const uint32_t pcnt    = (uint32_t)((Q_CONST(int32_t))a.uniq_cnt_va)[u];

    const uint32_t wave    = tid >> 6;          // 0 = gate, 1 = up
    const uint32_t lane    = tid & 63u;
    const uint32_t m_blk   = blockIdx.x + (wave ? 8u : 0u);
    const uint32_t out_row = blockIdx.x * 64u + lane;
    const uint64_t w_exp   = a.w_base_va + (uint64_t)exp_id * a.stride_bytes;
    Q_GLOBAL(float) y_out  = (Q_GLOBAL(float))a.y_out_va;

    if (pcnt == 1u) {
        float acc[1];
        moe_exec_nt<FMT, false, 1>(a, s_lut, w_exp, m_blk, lane, poff, 1u, acc);
        moe_gu_store<1, GU_SLOTS, ALIASES_LUT>(acc, s_up, y_out, wave, lane, out_row, poff, 1u);
    } else if (pcnt == 2u) {
        float acc[2];
        moe_exec_nt<FMT, false, 2>(a, s_lut, w_exp, m_blk, lane, poff, 2u, acc);
        moe_gu_store<2, GU_SLOTS, ALIASES_LUT>(acc, s_up, y_out, wave, lane, out_row, poff, 2u);
    } else if (pcnt <= 4u) {
        float acc[4];
        moe_exec_nt<FMT, false, 4>(a, s_lut, w_exp, m_blk, lane, poff, pcnt, acc);
        moe_gu_store<4, GU_SLOTS, ALIASES_LUT>(acc, s_up, y_out, wave, lane, out_row, poff, pcnt);
    } else {
        // pcnt in 5..8 (single pass over expert weights — MAX_VERIFY_N == 8 -> pcnt <= 8 always!)
        float acc[8];
        moe_exec_nt<FMT, false, 8>(a, s_lut, w_exp, m_blk, lane, poff, pcnt, acc);
        moe_gu_store<8, GU_SLOTS, ALIASES_LUT>(acc, s_up, y_out, wave, lane, out_row, poff, pcnt);
    }
}

template <MoeFmtKind FMT>
static __device__ __forceinline__ void moe_dn_dispatch(QumaMoeMatmulArgs a, const u32x2_t *s_lut) {
    const uint32_t u      = blockIdx.y;
    const uint32_t n_uniq = (uint32_t)(*((Q_CONST(int32_t))a.n_uniq_va));
    if (u >= n_uniq) return;

    const uint32_t tid = threadIdx.x;
    if constexpr (FMT == MOE_BASE5)    init_lut125_base5(const_cast<u32x2_t*>(s_lut), tid);

    const uint32_t row = blockIdx.x * 128u + tid;
    if (row >= a.M) return;

    const uint32_t exp_id = (uint32_t)((Q_CONST(int32_t))a.uniq_exp_va)[u];
    const uint32_t poff   = (uint32_t)((Q_CONST(int32_t))a.uniq_off_va)[u];
    const uint32_t pcnt   = (uint32_t)((Q_CONST(int32_t))a.uniq_cnt_va)[u];

    const uint32_t m_blk  = row >> 6;
    const uint32_t lane   = row & 63u;
    const uint64_t w_exp  = a.w_base_va + (uint64_t)exp_id * a.stride_bytes;
    Q_CONST(float)  pw    = (Q_CONST(float))a.pair_w_va;
    Q_GLOBAL(float) y_out = (Q_GLOBAL(float))a.y_out_va;

    if (pcnt == 1u) {
        float acc[1];
        moe_exec_nt<FMT, true, 1>(a, s_lut, w_exp, m_blk, lane, poff, 1u, acc);
        moe_dn_store<1>(acc, pw, y_out, a.M, row, poff, 1u);
    } else if (pcnt == 2u) {
        float acc[2];
        moe_exec_nt<FMT, true, 2>(a, s_lut, w_exp, m_blk, lane, poff, 2u, acc);
        moe_dn_store<2>(acc, pw, y_out, a.M, row, poff, 2u);
    } else if (pcnt <= 4u) {
        float acc[4];
        moe_exec_nt<FMT, true, 4>(a, s_lut, w_exp, m_blk, lane, poff, pcnt, acc);
        moe_dn_store<4>(acc, pw, y_out, a.M, row, poff, pcnt);
    } else {
        float acc[8];
        moe_exec_nt<FMT, true, 8>(a, s_lut, w_exp, m_blk, lane, poff, pcnt, acc);
        moe_dn_store<8>(acc, pw, y_out, a.M, row, poff, pcnt);
    }
}

} // anonymous namespace

// ============================================================================
// EXPORTED C KERNEL SYMBOLS (ALL 64 SYMBOLS OWNED BY quma_gemv_moe.hip)
// ============================================================================

// --- 1. Dense & lm_head W4A16_G32_SOA (8 symbols: nt1..nt8, BX = 64) ---
#define QUMA_DEF_DENSE_W4(NT, MINW) \
extern "C" __global__ __launch_bounds__(64, MINW) \
void k_quma_dense_w4_g32_nt##NT(QumaDenseW4Args a) { dense_w4_g32_impl<NT>(a); }

QUMA_DEF_DENSE_W4(1, 8)
QUMA_DEF_DENSE_W4(2, 8)
QUMA_DEF_DENSE_W4(3, 8)
QUMA_DEF_DENSE_W4(4, 8)
QUMA_DEF_DENSE_W4(5, 6)
QUMA_DEF_DENSE_W4(6, 6)
QUMA_DEF_DENSE_W4(7, 6)
QUMA_DEF_DENSE_W4(8, 6)
#undef QUMA_DEF_DENSE_W4

// --- 2. Narrow-M Split-K W4A16_G32_SOA (16 symbols: sk4/sk16 x nt1..nt8, Locked #37 BX) ---
#define QUMA_DEF_DENSE_SK(SK, NT, BX, MINW) \
extern "C" __global__ __launch_bounds__(BX, MINW) \
void k_quma_dense_w4_sk##SK##_nt##NT(QumaDenseSplitKArgs a) { dense_w4_splitk_impl<SK, NT, BX>(a); }

QUMA_DEF_DENSE_SK(4,  1, 64,  8)
QUMA_DEF_DENSE_SK(4,  2, 64,  8)
QUMA_DEF_DENSE_SK(4,  3, 64,  8)
QUMA_DEF_DENSE_SK(4,  4, 128, 8)
QUMA_DEF_DENSE_SK(4,  5, 128, 6)
QUMA_DEF_DENSE_SK(4,  6, 128, 6)
QUMA_DEF_DENSE_SK(4,  7, 128, 6)
QUMA_DEF_DENSE_SK(4,  8, 128, 6)

QUMA_DEF_DENSE_SK(16, 1, 64,  8)
QUMA_DEF_DENSE_SK(16, 2, 64,  8)
QUMA_DEF_DENSE_SK(16, 3, 64,  8)
QUMA_DEF_DENSE_SK(16, 4, 128, 8)
QUMA_DEF_DENSE_SK(16, 5, 128, 6)
QUMA_DEF_DENSE_SK(16, 6, 128, 6)
QUMA_DEF_DENSE_SK(16, 7, 128, 6)
QUMA_DEF_DENSE_SK(16, 8, 128, 6)
#undef QUMA_DEF_DENSE_SK

// --- 2B. High-Precision W8A16_G32_SOA Dense for DFlash2 (8 symbols: nt1..nt8, Locked #94 BX = 64) ---
#define QUMA_DEF_DENSE_W8(NT, MINW) \
extern "C" __global__ __launch_bounds__(64, MINW) \
void k_quma_dense_w8_g32_nt##NT(QumaDenseW4Args a) { dense_w8_g32_impl<NT>(a); }

QUMA_DEF_DENSE_W8(1, 8)
QUMA_DEF_DENSE_W8(2, 8)
QUMA_DEF_DENSE_W8(3, 8)
QUMA_DEF_DENSE_W8(4, 8)
QUMA_DEF_DENSE_W8(5, 6)
QUMA_DEF_DENSE_W8(6, 6)
QUMA_DEF_DENSE_W8(7, 6)
QUMA_DEF_DENSE_W8(8, 6)
#undef QUMA_DEF_DENSE_W8

// --- 3. Row-Major F16 Wide MatVec & Split-K (24 symbols: sk1/sk4/sk8 x nt1..nt8, Locked #75 BX = 64!) ---
#define QUMA_DEF_MATVEC_F16(SK, NT, MINW) \
extern "C" __global__ __launch_bounds__(64, MINW) \
void k_quma_matvec_f16_sk##SK##_nt##NT(QumaMatvecF16Args a) { matvec_f16_impl<SK, NT>(a); }

QUMA_DEF_MATVEC_F16(1, 1, 8)
QUMA_DEF_MATVEC_F16(1, 2, 8)
QUMA_DEF_MATVEC_F16(1, 3, 8)
QUMA_DEF_MATVEC_F16(1, 4, 8)
QUMA_DEF_MATVEC_F16(1, 5, 6)
QUMA_DEF_MATVEC_F16(1, 6, 6)
QUMA_DEF_MATVEC_F16(1, 7, 6)
QUMA_DEF_MATVEC_F16(1, 8, 6)

QUMA_DEF_MATVEC_F16(4, 1, 8)
QUMA_DEF_MATVEC_F16(4, 2, 8)
QUMA_DEF_MATVEC_F16(4, 3, 8)
QUMA_DEF_MATVEC_F16(4, 4, 8)
QUMA_DEF_MATVEC_F16(4, 5, 6)
QUMA_DEF_MATVEC_F16(4, 6, 6)
QUMA_DEF_MATVEC_F16(4, 7, 6)
QUMA_DEF_MATVEC_F16(4, 8, 6)

QUMA_DEF_MATVEC_F16(8, 1, 8)
QUMA_DEF_MATVEC_F16(8, 2, 8)
QUMA_DEF_MATVEC_F16(8, 3, 8)
QUMA_DEF_MATVEC_F16(8, 4, 8)
QUMA_DEF_MATVEC_F16(8, 5, 6)
QUMA_DEF_MATVEC_F16(8, 6, 6)
QUMA_DEF_MATVEC_F16(8, 7, 6)
QUMA_DEF_MATVEC_F16(8, 8, 6)
#undef QUMA_DEF_MATVEC_F16

// --- 4. Deduplicated 256-Expert MoE Kernels (8 symbols: GU & DN x 4 formats, BX = 128) ---

// 4a. W4A16_G64_SOA (0 LDS in K-loop; 512B epilogue-only SwiGLU exchange on GU, 0B on DN)
extern "C" __global__ __launch_bounds__(128, 6)
void k_quma_moe_gu_w4g64_dedup(QumaMoeMatmulArgs a) {
    __shared__ float s_up[2][64]; // 512 B (1 GCN5 LDS quantum, epilogue-only!)
    moe_gu_dispatch<MOE_W4G64, 2, false>(a, nullptr, s_up);
}

extern "C" __global__ __launch_bounds__(128, 6)
void k_quma_moe_dn_w4g64_dedup(QumaMoeMatmulArgs a) {
    moe_dn_dispatch<MOE_W4G64>(a, nullptr);
}

// 4b. 4A-BitMask-FP16 (1-op v_and_or_b32, 0 LDS in K-loop; 512B epilogue-only SwiGLU on GU, 0B on DN)
extern "C" __global__ __launch_bounds__(128, 6)
void k_quma_moe_gu_4abm_dedup(QumaMoeMatmulArgs a) {
    __shared__ float s_up[2][64]; // 512 B (1 GCN5 LDS quantum, epilogue-only!)
    moe_gu_dispatch<MOE_4ABM, 2, false>(a, nullptr, s_up);
}

extern "C" __global__ __launch_bounds__(128, 6)
void k_quma_moe_dn_4abm_dedup(QumaMoeMatmulArgs a) {
    moe_dn_dispatch<MOE_4ABM>(a, nullptr);
}

// 4c. 4A-Exact (TRUE 0-LDS v_perm_b32 Register LUT in K-loop! 512B epilogue-only on GU, 0B on DN!)
extern "C" __global__ __launch_bounds__(128, 6)
void k_quma_moe_gu_4a_exact_dedup(QumaMoeMatmulArgs a) {
    __shared__ float s_up[2][64]; // 512 B (1 GCN5 LDS quantum, epilogue-only!)
    moe_gu_dispatch<MOE_4A_EXACT, 2, false>(a, nullptr, s_up);
}

extern "C" __global__ __launch_bounds__(128, 6)
void k_quma_moe_dn_4a_exact_dedup(QumaMoeMatmulArgs a) {
    moe_dn_dispatch<MOE_4A_EXACT>(a, nullptr);
}

// 4d. Base-5 LUT125 (1024B static LDS LUT125, aliased cleanly with s_up[2][64] after barrier on GU)
extern "C" __global__ __launch_bounds__(128, 6)
void k_quma_moe_gu_base5_dedup(QumaMoeMatmulArgs a) {
    __shared__ union {
        u32x2_t lut[128];
        float   up[2][64];
    } smem; // Exact 1024 B (2 x 512 B)
    moe_gu_dispatch<MOE_BASE5, 2, true>(a, smem.lut, smem.up);
}

extern "C" __global__ __launch_bounds__(128, 6)
void k_quma_moe_dn_base5_dedup(QumaMoeMatmulArgs a) {
    __shared__ u32x2_t s_lut[128]; // Exact 1024 B
    moe_dn_dispatch<MOE_BASE5>(a, s_lut);
}
