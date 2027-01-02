// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-5800H — Bare-Metal gfx90c (GCN5 Wave64) Core Architectural Kernel Suite for Qwen4-35B-A3B
// Ownership: ALL 46 non-GEMV/non-MoE kernels declared in include/quma_kernel_abi.h
//            (Phase 9B: Alg-4 0-Barrier GDN + Alg-5 N<=64 Batch Prefill + Alg-6 2048 Ring KV).
// Compile:
//   clang++ -x hip -O3 -std=c++17 --cuda-device-only --offload-arch=gfx90c -I include \
//     -Xarch_device -Rpass-analysis=kernel-resource-usage -c kernels/quma_core_ops.hip -o build/quma_core_ops.o
// Target Rules (AMD Cezanne Vega 8 gfx90c):
//   - Native Wave64 (warpSize == 64, 256 threads = 4 waves, 128 threads = 2 waves, 64 threads = 1 wave)
//   - 0 SGPR spills, 0 VGPR spills, 0 Scratch bytes across ALL 46 kernels
//   - 1-SGPR constant-bus hoisting on v_and_or_b32 / v_pk_fma_f16 (hc_up_pre_nt1..8 & prefill)
//   - 512B-aligned LDS, 0 atomicAdd (100% bit-exact deterministic)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>
#include "quma_kernel_abi.h"

namespace {

typedef uint32_t quma_u32x4 __attribute__((ext_vector_type(4)));
typedef _Float16 quma_f16x2 __attribute__((ext_vector_type(2)));

#define QUMA_CGLOBAL(T) const T __attribute__((address_space(1))) *
#define QUMA_CONST(T)   const T __attribute__((address_space(4))) *

static __device__ __forceinline__ quma_u32x4 q_load_u4_slc(QUMA_CGLOBAL(quma_u32x4) p) {
    return __builtin_nontemporal_load(p);
}

static __device__ __forceinline__ _Float16 q_load_h16_slc(QUMA_CGLOBAL(_Float16) p) {
    return __builtin_nontemporal_load(p);
}

static __device__ __forceinline__ float q_load_f32_slc(QUMA_CGLOBAL(float) p) {
    return __builtin_nontemporal_load(p);
}

static __device__ __forceinline__ quma_u32x4 q_smem_u4_batch(QUMA_CONST(quma_u32x4) p) {
    asm("" : "+s"(p));
    return *p;
}

static __device__ __forceinline__ float q_smem_f32_batch(QUMA_CONST(float) p) {
    asm("" : "+s"(p));
    return *p;
}

static __device__ __forceinline__ quma_f16x2 q_u32_to_f16x2(uint32_t u) {
    union { uint32_t i; quma_f16x2 h; } c;
    c.i = u;
    return c.h;
}

static __device__ __forceinline__ float q_silu(float x) {
    return x / (1.0f + expf(-x));
}

static __device__ __forceinline__ float q_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Deterministic 4-tap Conv1D dot product: prevents LLVM FP_CONTRACT from swapping
// fma(w1, t1, w0*t0) vs fma(w0, t0, w1*t1) between sequential and tree-verify branches!
static __device__ __forceinline__ float q_conv4_dot(
        float w0, float t0, float w1, float t1, float w2, float t2, float w3, float t3) {
    float y = w0 * t0;
    asm volatile("" : "+v"(y));
    y = __builtin_fmaf(w1, t1, y);
    y = __builtin_fmaf(w2, t2, y);
    y = __builtin_fmaf(w3, t3, y);
    return y;
}

// Fast hardware GCN5 v_exp_f32(x * log2(e)) for softmax inputs x <= 0:
//   1 hardware SFU instruction instead of 17-op __ocml_exp_f32 (<= 1 ULP, 0.0f for x < -87.3, exact 1.0f at x=0).
static __device__ __forceinline__ float q_expf_fast(float x) {
    float r;
    const float y = x * 1.4426950408889634f;
    asm("v_exp_f32 %0, %1" : "=v"(r) : "v"(y));
    return r;
}

// Native GCN5 Wave64 reductions (64 lanes)
static __device__ __forceinline__ float wave64_sum(float x) {
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        x += __shfl_xor(x, off, 64);
    }
    return x;
}

// Pipelined 4-way Wave64 sum: issues 4 ds_bpermute_b32 back-to-back per butterfly stage (4x fewer lgkmcnt stalls!)
static __device__ __forceinline__ void wave64_sum4(float & a0, float & a1, float & a2, float & a3) {
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        const float b0 = __shfl_xor(a0, off, 64);
        const float b1 = __shfl_xor(a1, off, 64);
        const float b2 = __shfl_xor(a2, off, 64);
        const float b3 = __shfl_xor(a3, off, 64);
        a0 += b0;
        a1 += b1;
        a2 += b2;
        a3 += b3;
    }
}

static __device__ __forceinline__ float wave64_max(float x) {
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        x = fmaxf(x, __shfl_xor(x, off, 64));
    }
    return x;
}

// Independent 32-lane half-wave reduction inside Wave64 (for G=32 group-norm FP16!)
static __device__ __forceinline__ float sub32_max(float x) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        x = fmaxf(x, __shfl_xor(x, off, 32));
    }
    return x;
}

// Independent 8-lane sub-group reduction inside Wave64 (for GDN 8 lanes/col)
static __device__ __forceinline__ float sub8_sum(float x) {
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        x += __shfl_xor(x, off, 8);
    }
    return x;
}

// Zero-LDS G=32 group-normalized FP16 quantizer (writes |v/amax| <= 1.0 to x_f16, amax to x_sc)
static __device__ __forceinline__ void quant_g32_sub32(
        float v,
        __half * __restrict__ x_f16_grp,
        float  * __restrict__ x_sc_dst,
        int lane32) {
    const float am  = sub32_max(fabsf(v));
    const float inv = (am > 0.0f) ? (1.0f / am) : 0.0f;
    x_f16_grp[lane32] = __float2half(v * inv);
    if (lane32 == 0) *x_sc_dst = am;
}

// Zero-LDS G=64 group-normalized FP16 quantizer (1 full Wave64 = 1 group of 64)
static __device__ __forceinline__ void quant_g64_wave64(
        float v,
        __half * __restrict__ x_f16_grp,
        float  * __restrict__ x_sc_dst,
        int lane64) {
    const float am  = wave64_max(fabsf(v));
    const float inv = (am > 0.0f) ? (1.0f / am) : 0.0f;
    x_f16_grp[lane64] = __float2half(v * inv);
    if (lane64 == 0) *x_sc_dst = am;
}

// GCN5 1-SGPR-safe magic-bias 8-weight unpack from 1 uint32 (interleaved nibble pairs):
//   1 shift (pk >> 8) + 4 v_and_or_b32 + 2 v_pk_add_f16 + 2 v_pk_fma_f16 (only 2 hoisted VGPRs!)
static __device__ __forceinline__ uint32_t q_and_or_b32(uint32_t a, uint32_t s_mask, uint32_t v_or) {
    uint32_t d;
    asm("v_and_or_b32 %0, %1, %2, %3" : "=v"(d) : "v"(a), "s"(s_mask), "v"(v_or));
    return d;
}

static __device__ __forceinline__ void q_unpack_w4_8(
        uint32_t pk,
        uint32_t s_m0,         // 0x000F000F (SGPR)
        uint32_t s_m1,         // 0x00F000F0 (SGPR)
        uint32_t v_magic,      // 0x64006400 (hoisted VGPR)
        quma_f16x2 s_neg1032,  // (-1032.0h, -1032.0h) (SGPR)
        quma_f16x2 s_scale16,  // (0.0625h, 0.0625h) (SGPR)
        quma_f16x2 v_neg72,    // (-72.0h, -72.0h) (hoisted VGPR)
        quma_f16x2 &w0, quma_f16x2 &w1, quma_f16x2 &w2, quma_f16x2 &w3) {
    const uint32_t pk_hi = pk >> 8;
    w0 = q_u32_to_f16x2(q_and_or_b32(pk,    s_m0, v_magic)) + s_neg1032;
    w1 = q_u32_to_f16x2(q_and_or_b32(pk,    s_m1, v_magic)) * s_scale16 + v_neg72;
    w2 = q_u32_to_f16x2(q_and_or_b32(pk_hi, s_m0, v_magic)) + s_neg1032;
    w3 = q_u32_to_f16x2(q_and_or_b32(pk_hi, s_m1, v_magic)) * s_scale16 + v_neg72;
}

static __device__ __forceinline__ float hsum_f16x2(quma_f16x2 v) {
    return (float) v[0] + (float) v[1];
}

// Templated zero-spill Wave64 fused HC_UP [8192, 256] W4A16_G32 + sigmoid + 4-stream mean
//   Phase 4 Upgrade: SLC L2-bypass double-buffered weight prefetch + AS(4) batched SMEM activations
//                    + 1-shift unpack_w4_8 -> protects L2 for res_hc/xn/mixed, 0 spills!
//   Grid: (32, 1, 1), Block: (256, 1, 1) [4 Wave64s = 4 streams st=0..3, 64 cols/WG -> 2048 cols]
template<int NT>
static __device__ __forceinline__ void hc_up_pre_impl(QumaHcUpPreGatedArgs args) {
    __shared__ float s_part[3][NT][64]; // <= 6144 B (NT=8), 512B-aligned

    const int tid  = threadIdx.x; // 0..255
    const int st   = tid >> 6;    // 0..3 (1 Wave64 per HC stream!)
    const int lane = tid & 63;    // 0..63
    const int dblk = blockIdx.x;  // 0..31
    const int d    = dblk * 64 + lane; // 0..2047

    const int wave_g = st * 32 + dblk; // 0..127 (M=8192 / 64)
    QUMA_CGLOBAL(quma_u32x4) w_blk  = reinterpret_cast<QUMA_CGLOBAL(quma_u32x4)>(args.w_qs_va) + (size_t) wave_g * 8 * 64 + lane;
    QUMA_CGLOBAL(_Float16)   sc_blk = reinterpret_cast<QUMA_CGLOBAL(_Float16)>(args.w_sc_va)   + (size_t) wave_g * 8 * 64 + lane;
    QUMA_CONST(quma_u32x4)   x_f16  = reinterpret_cast<QUMA_CONST(quma_u32x4)>(args.x_f16_va);
    QUMA_CONST(float)        x_sc   = reinterpret_cast<QUMA_CONST(float)>(args.x_sc_va);
    const float * __restrict__ xn    = reinterpret_cast<const float *>(args.xn_va);
    float       * __restrict__ mixed = reinterpret_cast<float       *>(args.mixed_va);

    // Hoist constants OUTSIDE K-loop (2 SGPR masks + 2 VGPR constants -> 0 split VOP3 ops!)
    const uint32_t s_m0 = 0x000F000Fu;
    const uint32_t s_m1 = 0x00F000F0u;
    uint32_t v_magic;
    asm("v_mov_b32 %0, 0x64006400" : "=v"(v_magic));
    const quma_f16x2 s_neg1032 = { (_Float16)(-1032.0f), (_Float16)(-1032.0f) };
    const quma_f16x2 s_scale16 = { (_Float16)(0.0625f),  (_Float16)(0.0625f)  };
    uint32_t v_n72_bits;
    asm("v_mov_b32 %0, 0xD480D480" : "=v"(v_n72_bits));
    const quma_f16x2 v_neg72 = q_u32_to_f16x2(v_n72_bits);

    float gate_v[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) gate_v[t] = 0.0f;

    // Double-buffered SLC prefetch (keeps sc_cur as raw _Float16 to avoid premature vmcnt wait!)
    quma_u32x4 q_cur = q_load_u4_slc(w_blk);
    _Float16   s_cur = q_load_h16_slc(sc_blk);

    #pragma unroll 1
    for (int g = 0; g < 8; ++g) {
        quma_u32x4 q_nxt = q_cur;
        _Float16   s_nxt = s_cur;
        if (g + 1 < 8) {
            q_nxt = q_load_u4_slc(w_blk  + (g + 1) * 64);
            s_nxt = q_load_h16_slc(sc_blk + (g + 1) * 64);
        }

        quma_f16x2 acc[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = { (_Float16) 0.0f, (_Float16) 0.0f };

        const uint32_t qw[4] = { q_cur[0], q_cur[1], q_cur[2], q_cur[3] };
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            // Issue 4-token batched AS(4) SMEM loads BEFORE weight unpack -> hides K$ latency!
            const int xidx = g * 4 + c;
            if constexpr (NT <= 4) {
                quma_u32x4 xv[NT];
                #pragma unroll
                for (int t = 0; t < NT; ++t) xv[t] = q_smem_u4_batch(x_f16 + t * 32 + xidx);
                quma_f16x2 w0, w1, w2, w3;
                q_unpack_w4_8(qw[c], s_m0, s_m1, v_magic, s_neg1032, s_scale16, v_neg72, w0, w1, w2, w3);
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    acc[t] += w0 * q_u32_to_f16x2(xv[t][0]);
                    acc[t] += w1 * q_u32_to_f16x2(xv[t][1]);
                    acc[t] += w2 * q_u32_to_f16x2(xv[t][2]);
                    acc[t] += w3 * q_u32_to_f16x2(xv[t][3]);
                }
            } else {
                quma_u32x4 xv0[4];
                #pragma unroll
                for (int t = 0; t < 4; ++t) xv0[t] = q_smem_u4_batch(x_f16 + t * 32 + xidx);
                quma_f16x2 w0, w1, w2, w3;
                q_unpack_w4_8(qw[c], s_m0, s_m1, v_magic, s_neg1032, s_scale16, v_neg72, w0, w1, w2, w3);
                quma_u32x4 xv1[NT - 4];
                #pragma unroll
                for (int t = 4; t < NT; ++t) xv1[t - 4] = q_smem_u4_batch(x_f16 + t * 32 + xidx);
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    acc[t] += w0 * q_u32_to_f16x2(xv0[t][0]);
                    acc[t] += w1 * q_u32_to_f16x2(xv0[t][1]);
                    acc[t] += w2 * q_u32_to_f16x2(xv0[t][2]);
                    acc[t] += w3 * q_u32_to_f16x2(xv0[t][3]);
                }
                #pragma unroll
                for (int t = 4; t < NT; ++t) {
                    acc[t] += w0 * q_u32_to_f16x2(xv1[t - 4][0]);
                    acc[t] += w1 * q_u32_to_f16x2(xv1[t - 4][1]);
                    acc[t] += w2 * q_u32_to_f16x2(xv1[t - 4][2]);
                    acc[t] += w3 * q_u32_to_f16x2(xv1[t - 4][3]);
                }
            }
        }

        const float dw = (float) s_cur;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            gate_v[t] += dw * q_smem_f32_batch(x_sc + t * 8 + g) * hsum_f16x2(acc[t]);
        }
        q_cur = q_nxt;
        s_cur = s_nxt;
    }

    float prod[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        prod[t] = xn[(size_t) t * 8192 + st * 2048 + d] * q_sigmoid(gate_v[t]);
    }
    if (st > 0) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) s_part[st - 1][t][lane] = prod[t];
    }
    __syncthreads();
    if (st == 0) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float tot = prod[t] + s_part[0][t][lane] + s_part[1][t][lane] + s_part[2][t][lane];
            mixed[(size_t) t * 2048 + d] = tot * 0.25f;
        }
    }
}

// Templated Heavy-Light DFS Tree GDN Recurrence (Alg-4 Stage 3: 0-Barrier, 4 KiB / 8 KiB LDS!)
//   Consumes pre-L2-normalized Q/K from conv_out_va and pre-activated (beta, g_val) from ba_va!
//   Grid: (32 V-heads, 16 col-blocks, 1), Block: (64, 1, 1) [1 single Wave64!]
//   MAX_SLOTS=1 -> exact 4096 B LDS (10w/SIMD); MAX_SLOTS=2 -> exact 8192 B LDS (8w/SIMD)!
template<int MAX_SLOTS>
static __device__ __forceinline__ void gdn_rec_tree_impl(QumaGdnRecArgs args) {
    const int vh    = blockIdx.x;
    const int kh    = vh >> 1;
    const int tid   = threadIdx.x; // 0..63 (1 Wave64 -> 0 barriers needed for per-lane s_stack!)
    const int col   = blockIdx.y * 8 + (tid >> 3);
    const int lane8 = tid & 7;

    __shared__ float4 s_stack[MAX_SLOTS][64][4]; // 4096 B (s1) or 8192 B (s2), exact 512B multiple!

    QUMA_CGLOBAL(float)   conv_out = reinterpret_cast<QUMA_CGLOBAL(float)>(args.conv_out_va);
    QUMA_CONST(float)     ba       = reinterpret_cast<QUMA_CONST(float)>(args.ba_va);
    QUMA_CGLOBAL(float4)  sp4      = reinterpret_cast<QUMA_CGLOBAL(float4)>(args.ssm_state_va)
                                   + (((size_t) vh * 128 + col) * 32);
    float * __restrict__  out      = reinterpret_cast<float *>(args.out_va);
    QUMA_CONST(int32_t)   dfs_ops  = reinterpret_cast<QUMA_CONST(int32_t)>(args.dfs_ops_va);
    QUMA_CONST(int32_t)   dfs_nops = reinterpret_cast<QUMA_CONST(int32_t)>(args.dfs_n_ops_va);

    float4 s4[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) s4[r] = sp4[r * 8 + lane8];

    const float out_scale = 0.0883883476f; // 1 / sqrt(128)
    const int   n_ops     = dfs_nops[0];

    for (int pc = 0; pc < n_ops; ++pc) {
        const int op = dfs_ops[pc];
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
        QUMA_CGLOBAL(float)  base  = conv_out + (size_t) t * 8192;
        QUMA_CGLOBAL(float4) sq4   = reinterpret_cast<QUMA_CGLOBAL(float4)>(base + kh * 128);
        QUMA_CGLOBAL(float4) sk4   = reinterpret_cast<QUMA_CGLOBAL(float4)>(base + 2048 + kh * 128);
        const float          v_col = (base + 4096 + vh * 128)[col];

        const float beta  = ba[(size_t) t * 64 + vh];
        const float g_val = ba[(size_t) t * 64 + 32 + vh];

        float kv = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float4 kk = sk4[r * 8 + lane8];
            kv += s4[r].x * kk.x + s4[r].y * kk.y + s4[r].z * kk.z + s4[r].w * kk.w;
            asm volatile("" : "+v"(kv));
            __builtin_amdgcn_sched_barrier(0);
        }
        kv = sub8_sum(kv);

        const float delta = (v_col - g_val * kv) * beta;
        float att = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int idx = r * 8 + lane8;
            const float4 kk = sk4[idx];
            s4[r].x = g_val * s4[r].x + kk.x * delta;
            s4[r].y = g_val * s4[r].y + kk.y * delta;
            s4[r].z = g_val * s4[r].z + kk.z * delta;
            s4[r].w = g_val * s4[r].w + kk.w * delta;
            asm volatile("" : "+v"(s4[r].x), "+v"(s4[r].y), "+v"(s4[r].z), "+v"(s4[r].w));
            __builtin_amdgcn_sched_barrier(0);
            const float4 qq = sq4[idx];
            att += s4[r].x * qq.x + s4[r].y * qq.y + s4[r].z * qq.z + s4[r].w * qq.w;
            asm volatile("" : "+v"(att));
            __builtin_amdgcn_sched_barrier(0);
        }
        att = sub8_sum(att);
        if (lane8 == 0) out[(size_t) t * 4096 + vh * 128 + col] = att * out_scale;
    }
}

} // namespace

// ============================================================================
// 1. ZERO-LDS WAVE64 GROUP-NORMALIZED FP16 ACTIVATION QUANTIZERS (G=32 & G=64)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256)
k_quma_quant_f16_g32(QumaQuantF16Args args) {
    const int half_w = threadIdx.x >> 5; // 0..7 (8 G=32 groups per 256-thread WG!)
    const int lane32 = threadIdx.x & 31;
    const int g      = blockIdx.x * 8 + half_w;
    const int tok    = blockIdx.y;
    const int K_g    = (int)(args.K >> 5);
    const float * __restrict__ x_in  = reinterpret_cast<const float *>(args.x_f32_va);
    __half      * __restrict__ x_f16 = reinterpret_cast<__half      *>(args.x_f16_va);
    float       * __restrict__ x_sc  = reinterpret_cast<float       *>(args.x_sc_va);
    const size_t base = (size_t) tok * args.K + (size_t) g * 32;
    quant_g32_sub32(x_in[base + lane32], x_f16 + base, x_sc + (size_t) tok * K_g + g, lane32);
}

extern "C" __global__ void __launch_bounds__(256)
k_quma_quant_f16_g64(QumaQuantF16Args args) {
    const int wave64 = threadIdx.x >> 6; // 0..3 (4 G=64 groups per 256-thread WG!)
    const int lane64 = threadIdx.x & 63;
    const int g      = blockIdx.x * 4 + wave64;
    const int tok    = blockIdx.y;
    const int K_g    = (int)(args.K >> 6);
    const float * __restrict__ x_in  = reinterpret_cast<const float *>(args.x_f32_va);
    __half      * __restrict__ x_f16 = reinterpret_cast<__half      *>(args.x_f16_va);
    float       * __restrict__ x_sc  = reinterpret_cast<float       *>(args.x_sc_va);
    const size_t base = (size_t) tok * args.K + (size_t) g * 64;
    quant_g64_wave64(x_in[base + lane64], x_f16 + base, x_sc + (size_t) tok * K_g + g, lane64);
}

// ============================================================================
// 2. HYPER-CONNECTIONS (4 STREAMS, 81 MIXERS/STEP)
// ============================================================================
// Vectorized float4 HC init: Grid (8, N, 1), Block (64, 1, 1) -> 8 WGs x 1 Wave64 across all 8 CUs!
extern "C" __global__ void __launch_bounds__(64)
k_quma_hc_init(QumaHcInitArgs args) {
    const int d4  = blockIdx.x * 64 + threadIdx.x; // 0..511 (512 float4 = 2048 floats)
    const int tok = blockIdx.y;
    if (d4 >= 512 || tok >= (int) args.N) return;
    const float4 * __restrict__ embd = reinterpret_cast<const float4 *>(args.embd_va) + (size_t) tok * 512;
    float4       * __restrict__ res  = reinterpret_cast<float4       *>(args.res_hc_va) + (size_t) tok * 2048;
    const float4 v = embd[d4];
    res[0 * 512 + d4] = v;
    res[1 * 512 + d4] = v;
    res[2 * 512 + d4] = v;
    res[3 * 512 + d4] = v;
}

// Phase 4 Upgrade: Block (512, 1, 1) [8 Wave64s = 2w/SIMD on 4 active CUs, r_v[4] halves VGPRs 42->~24!]
//                  + SLC nontemporal loads on w_norm & w_inj (protects L2 for xn & x_f16!)
extern "C" __global__ void __launch_bounds__(512)
k_quma_hc_norm_quant(QumaHcNormQuantArgs args) {
    const int c      = blockIdx.x; // 0..3
    const int tok    = blockIdx.y;
    const int tid    = threadIdx.x; // 0..511
    const int wave64 = tid >> 6;    // 0..7 (8 Wave64s!)
    const int half_w = tid >> 5;    // 0..15 (16 G=32 sub-groups!)
    const int lane32 = tid & 31;
    const int lane64 = tid & 63;

    __shared__ float s_wsum[8];
    __shared__ float s_inj[4][8];

    const float * __restrict__ src    = reinterpret_cast<const float *>(args.res_hc_va) + ((size_t) tok * 4 + c) * 2048;
    QUMA_CGLOBAL(float)        wn     = reinterpret_cast<QUMA_CGLOBAL(float)>(args.w_norm_va) + (size_t) c * 2048;
    QUMA_CGLOBAL(_Float16)     w_inj  = reinterpret_cast<QUMA_CGLOBAL(_Float16)>(args.w_inj_va);
    float       * __restrict__ dst    = reinterpret_cast<float       *>(args.xn_va)     + ((size_t) tok * 4 + c) * 2048;
    float       * __restrict__ ipart  = reinterpret_cast<float       *>(args.inj_part_va);
    __half      * __restrict__ xf16   = reinterpret_cast<__half      *>(args.x_f16_va)  + ((size_t) tok * 4 + c) * 2048;
    float       * __restrict__ xsc    = reinterpret_cast<float       *>(args.x_sc_va)   + (size_t) tok * 256 + c * 64;

    float r_v[4];
    float ss = 0.0f;
    #pragma unroll
    for (int gp = 0; gp < 4; ++gp) {
        const int i = (half_w * 4 + gp) * 32 + lane32;
        const float v = src[i];
        r_v[gp] = v;
        ss += v * v;
    }
    ss = wave64_sum(ss);
    if (lane64 == 0) s_wsum[wave64] = ss;
    __syncthreads();
    if (tid == 0) {
        const float tot = (s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3]) +
                          (s_wsum[4] + s_wsum[5] + s_wsum[6] + s_wsum[7]);
        s_wsum[0] = rsqrtf(tot * (1.0f / 2048.0f) + args.rms_eps);
    }
    __syncthreads();
    const float inv = s_wsum[0];

    float i0 = 0.0f, i1 = 0.0f, i2 = 0.0f, i3 = 0.0f;
    #pragma unroll 1
    for (int gp = 0; gp < 4; ++gp) {
        const int lg = half_w * 4 + gp; // 0..63
        const int i  = lg * 32 + lane32;
        const float nv = r_v[gp] * inv * q_load_f32_slc(wn + i);
        dst[i] = nv;
        if (args.w_inj_va) {
            const size_t wi = (size_t) c * 2048 + i;
            i0 += nv * (float) q_load_h16_slc(w_inj + 0 * 8192 + wi);
            i1 += nv * (float) q_load_h16_slc(w_inj + 1 * 8192 + wi);
            i2 += nv * (float) q_load_h16_slc(w_inj + 2 * 8192 + wi);
            i3 += nv * (float) q_load_h16_slc(w_inj + 3 * 8192 + wi);
        }
        quant_g32_sub32(nv, xf16 + lg * 32, xsc + lg, lane32);
    }
    if (args.w_inj_va) {
        i0 = wave64_sum(i0); i1 = wave64_sum(i1);
        i2 = wave64_sum(i2); i3 = wave64_sum(i3);
        if (lane64 == 0) {
            s_inj[0][wave64] = i0; s_inj[1][wave64] = i1;
            s_inj[2][wave64] = i2; s_inj[3][wave64] = i3;
        }
        __syncthreads();
        if (tid < 4) {
            ipart[((size_t) tok * 4 + c) * 4 + tid] =
                (s_inj[tid][0] + s_inj[tid][1] + s_inj[tid][2] + s_inj[tid][3]) +
                (s_inj[tid][4] + s_inj[tid][5] + s_inj[tid][6] + s_inj[tid][7]);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256)
k_quma_hc_lo_reduce_sk16(QumaHcLoReduceArgs args) {
    const int tok    = blockIdx.y;
    const int tid    = threadIdx.x; // 0..255
    const int half_w = tid >> 5;    // 0..7
    const int lane32 = tid & 31;

    const float * __restrict__ ypart = reinterpret_cast<const float *>(args.splitk_va);
    const float * __restrict__ ipart = reinterpret_cast<const float *>(args.inj_part_va);
    float       * __restrict__ iout  = reinterpret_cast<float       *>(args.inj_out_va);
    __half      * __restrict__ xf16  = reinterpret_cast<__half      *>(args.x_f16_va);
    float       * __restrict__ xsc   = reinterpret_cast<float       *>(args.x_sc_va);

    if (iout && tid < 4) {
        const size_t b = (size_t) tok * 16 + tid;
        iout[(size_t) tok * 4 + tid] = ipart[b + 0] + ipart[b + 4] + ipart[b + 8] + ipart[b + 12];
    }
    const size_t stride = (size_t) args.N * 256u;
    const float * yp = ypart + (size_t) tok * 256u + tid;
    float sum = 0.0f;
    if (args.sk == 16u) {
        #pragma unroll 4
        for (uint32_t sk = 0; sk < 16u; ++sk) sum += yp[(size_t) sk * stride];
    } else {
        for (uint32_t sk = 0; sk < args.sk; ++sk) sum += yp[(size_t) sk * stride];
    }
    const float v = q_silu(sum * 0.25f);
    quant_g32_sub32(v, xf16 + (size_t) tok * 256 + half_w * 32, xsc + (size_t) tok * 8 + half_w, lane32);
}

#define QUMA_DEF_HC_UP_PRE(NT) \
extern "C" __global__ void __launch_bounds__(256) \
k_quma_hc_up_pre_nt##NT(QumaHcUpPreGatedArgs args) { hc_up_pre_impl<NT>(args); }

QUMA_DEF_HC_UP_PRE(1)
QUMA_DEF_HC_UP_PRE(2)
QUMA_DEF_HC_UP_PRE(3)
QUMA_DEF_HC_UP_PRE(4)
QUMA_DEF_HC_UP_PRE(5)
QUMA_DEF_HC_UP_PRE(6)
QUMA_DEF_HC_UP_PRE(7)
QUMA_DEF_HC_UP_PRE(8)
#undef QUMA_DEF_HC_UP_PRE

// Alg-5 Batch Prefill HC_UP [8192, 256] W4A16_G32 + sigmoid gate + 4-stream mean (N <= 64, L2-reused weights!)
//   Grid: ((N + 7) / 8, 32, 1), Block: (256, 1, 1) [blockIdx.x = t_blk, blockIdx.y = dblk 0..31]
//   NO SLC on weights -> all (N+7)/8 token tiles for same dblk reuse 4.25 KiB weights in L2!
extern "C" __global__ void __launch_bounds__(256)
k_quma_hc_up_pre_prefill(QumaHcUpPreGatedArgs args) {
    __shared__ float s_part[3][8][64]; // 6144 B (12 x 512 B)

    const int t0   = (int) blockIdx.x * 8;
    const int N    = (int) args.N;
    if (t0 >= N) return;
    const int rem  = (N - t0 < 8) ? (N - t0) : 8;

    const int tid  = threadIdx.x; // 0..255
    const int st   = tid >> 6;    // 0..3 (1 Wave64 per HC stream)
    const int lane = tid & 63;    // 0..63
    const int dblk = (int) blockIdx.y; // 0..31
    const int d    = dblk * 64 + lane; // 0..2047

    const int wave_g = st * 32 + dblk; // 0..127
    QUMA_CGLOBAL(quma_u32x4) w_blk  = reinterpret_cast<QUMA_CGLOBAL(quma_u32x4)>(args.w_qs_va) + (size_t) wave_g * 8 * 64 + lane;
    QUMA_CGLOBAL(_Float16)   sc_blk = reinterpret_cast<QUMA_CGLOBAL(_Float16)>(args.w_sc_va)   + (size_t) wave_g * 8 * 64 + lane;
    QUMA_CONST(quma_u32x4)   x_f16  = reinterpret_cast<QUMA_CONST(quma_u32x4)>(args.x_f16_va) + (size_t) t0 * 32;
    QUMA_CONST(float)        x_sc   = reinterpret_cast<QUMA_CONST(float)>(args.x_sc_va)      + (size_t) t0 * 8;
    const float * __restrict__ xn    = reinterpret_cast<const float *>(args.xn_va);
    float       * __restrict__ mixed = reinterpret_cast<float       *>(args.mixed_va);

    const uint32_t s_m0 = 0x000F000Fu;
    const uint32_t s_m1 = 0x00F000F0u;
    uint32_t v_magic;
    asm("v_mov_b32 %0, 0x64006400" : "=v"(v_magic));
    const quma_f16x2 s_neg1032 = { (_Float16)(-1032.0f), (_Float16)(-1032.0f) };
    const quma_f16x2 s_scale16 = { (_Float16)(0.0625f),  (_Float16)(0.0625f)  };
    uint32_t v_n72_bits;
    asm("v_mov_b32 %0, 0xD480D480" : "=v"(v_n72_bits));
    const quma_f16x2 v_neg72 = q_u32_to_f16x2(v_n72_bits);

    float gate_v[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) gate_v[t] = 0.0f;

    // Double-buffered L2-cached weight loads (NO SLC!)
    quma_u32x4 q_cur = w_blk[0];
    _Float16   s_cur = sc_blk[0];

    #pragma unroll 1
    for (int g = 0; g < 8; ++g) {
        quma_u32x4 q_nxt = q_cur;
        _Float16   s_nxt = s_cur;
        if (g + 1 < 8) {
            q_nxt = w_blk[(g + 1) * 64];
            s_nxt = sc_blk[(g + 1) * 64];
        }

        quma_f16x2 acc[8];
        #pragma unroll
        for (int t = 0; t < 8; ++t) acc[t] = { (_Float16) 0.0f, (_Float16) 0.0f };

        const uint32_t qw[4] = { q_cur[0], q_cur[1], q_cur[2], q_cur[3] };
        #pragma nounroll
        for (int c = 0; c < 4; ++c) {
            QUMA_CONST(quma_u32x4) xc = x_f16 + (g * 4 + c);
            asm volatile("" : "+s"(xc));
            quma_u32x4 xv0[4];
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int tc = (t < rem) ? t : 0;
                xv0[t] = q_smem_u4_batch(xc + tc * 32);
            }
            quma_f16x2 w0, w1, w2, w3;
            q_unpack_w4_8(qw[c], s_m0, s_m1, v_magic, s_neg1032, s_scale16, v_neg72, w0, w1, w2, w3);
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                acc[t] += w0 * q_u32_to_f16x2(xv0[t][0]);
                acc[t] += w1 * q_u32_to_f16x2(xv0[t][1]);
                acc[t] += w2 * q_u32_to_f16x2(xv0[t][2]);
                acc[t] += w3 * q_u32_to_f16x2(xv0[t][3]);
            }
            asm volatile("" : "+v"(acc[0]), "+v"(acc[1]), "+v"(acc[2]), "+v"(acc[3]),
                              "+v"(w0), "+v"(w1), "+v"(w2), "+v"(w3));
            __builtin_amdgcn_sched_barrier(0);
            quma_u32x4 xv1[4];
            #pragma unroll
            for (int t = 4; t < 8; ++t) {
                const int tc = (t < rem) ? t : 0;
                xv1[t - 4] = q_smem_u4_batch(xc + tc * 32);
            }
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int t = 4; t < 8; ++t) {
                acc[t] += w0 * q_u32_to_f16x2(xv1[t - 4][0]);
                acc[t] += w1 * q_u32_to_f16x2(xv1[t - 4][1]);
                acc[t] += w2 * q_u32_to_f16x2(xv1[t - 4][2]);
                acc[t] += w3 * q_u32_to_f16x2(xv1[t - 4][3]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }

        const float dw = (float) s_cur;
        QUMA_CONST(float) xsc_g = x_sc + g;
        asm volatile("" : "+s"(xsc_g));
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int tc = (t < rem) ? t : 0;
            gate_v[t] += dw * q_smem_f32_batch(xsc_g + tc * 8) * hsum_f16x2(acc[t]);
        }
        q_cur = q_nxt;
        s_cur = s_nxt;
    }

    float prod[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int tk = (t < rem) ? (t0 + t) : t0;
        prod[t] = xn[(size_t) tk * 8192 + st * 2048 + d] * q_sigmoid(gate_v[t]);
    }
    if (st > 0) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) s_part[st - 1][t][lane] = prod[t];
    }
    __syncthreads();
    if (st == 0) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < rem) {
                const float tot = prod[t] + s_part[0][t][lane] + s_part[1][t][lane] + s_part[2][t][lane];
                mixed[(size_t)(t0 + t) * 2048 + d] = tot * 0.25f;
            }
        }
    }
}

// Vectorized float4 HC post: Grid (8, N, 1), Block (64, 1, 1) -> 8 WGs x 1 Wave64 across all 8 CUs!
//   4x fewer memory ops (global_load/store_dwordx4) + 4x fewer expf calls!
extern "C" __global__ void __launch_bounds__(64)
k_quma_hc_post(QumaHcPostArgs args) {
    const int d4  = blockIdx.x * 64 + threadIdx.x; // 0..511
    const int tok = blockIdx.y;
    if (d4 >= 512 || tok >= (int) args.N) return;
    float4       * __restrict__ rp = reinterpret_cast<float4       *>(args.res_hc_va)    + (size_t) tok * 2048;
    const float4 * __restrict__ bo = reinterpret_cast<const float4 *>(args.block_out_va) + (size_t) tok * 512;
    const float  * __restrict__ ip = reinterpret_cast<const float  *>(args.inj_va)       + (size_t) tok * 4;
    const float4 b = bo[d4];
    const float w0 = 2.0f * q_sigmoid(ip[0] * 0.25f);
    const float w1 = 2.0f * q_sigmoid(ip[1] * 0.25f);
    const float w2 = 2.0f * q_sigmoid(ip[2] * 0.25f);
    const float w3 = 2.0f * q_sigmoid(ip[3] * 0.25f);
    float4 r0 = rp[0 * 512 + d4];
    float4 r1 = rp[1 * 512 + d4];
    float4 r2 = rp[2 * 512 + d4];
    float4 r3 = rp[3 * 512 + d4];
    r0.x += b.x * w0; r0.y += b.y * w0; r0.z += b.z * w0; r0.w += b.w * w0;
    r1.x += b.x * w1; r1.y += b.y * w1; r1.z += b.z * w1; r1.w += b.w * w1;
    r2.x += b.x * w2; r2.y += b.y * w2; r2.z += b.z * w2; r2.w += b.w * w2;
    r3.x += b.x * w3; r3.y += b.y * w3; r3.z += b.z * w3; r3.w += b.w * w3;
    rp[0 * 512 + d4] = r0;
    rp[1 * 512 + d4] = r1;
    rp[2 * 512 + d4] = r2;
    rp[3 * 512 + d4] = r3;
}

// ============================================================================
// 3. LAYER-1 PLE / ENGRAM GATE-NORM & DILATED CONV1D (SEQ / TREE / COMMIT)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256)
k_quma_ple_gate_norm(QumaPleGateNormArgs args) {
    const int c      = blockIdx.x;
    const int tok    = blockIdx.y;
    const int tid    = threadIdx.x;
    const int wave64 = tid >> 6; // 0..3
    const int lane64 = tid & 63;

    __shared__ float s_wk[4], s_wq[4], s_wd[4], s_wg[4];

    const float * __restrict__ kp  = reinterpret_cast<const float *>(args.ple_key_va)   + ((size_t) tok * 4 + c) * 2048;
    const float * __restrict__ qp  = reinterpret_cast<const float *>(args.res_hc_va)    + ((size_t) tok * 4 + c) * 2048;
    const float * __restrict__ vp  = reinterpret_cast<const float *>(args.ple_val_va)   + (size_t) tok * 2048;
    const float * __restrict__ wnk = reinterpret_cast<const float *>(args.norm_key_va)  + (size_t) c * 2048;
    const float * __restrict__ wnq = reinterpret_cast<const float *>(args.norm_qry_va)  + (size_t) c * 2048;
    const float * __restrict__ wnc = reinterpret_cast<const float *>(args.norm_conv_va) + (size_t) c * 2048;
    float       * __restrict__ go  = reinterpret_cast<float       *>(args.gated_va)     + ((size_t) tok * 4 + c) * 2048;
    float       * __restrict__ co  = reinterpret_cast<float       *>(args.conv_in_va)   + ((size_t) tok * 4 + c) * 2048;

    float sk = 0.0f, sq = 0.0f;
    for (int i = tid; i < 2048; i += 256) { sk += kp[i] * kp[i]; sq += qp[i] * qp[i]; }
    sk = wave64_sum(sk); sq = wave64_sum(sq);
    if (lane64 == 0) { s_wk[wave64] = sk; s_wq[wave64] = sq; }
    __syncthreads();
    if (tid == 0) {
        s_wk[0] = rsqrtf((s_wk[0] + s_wk[1] + s_wk[2] + s_wk[3]) * (1.0f / 2048.0f) + args.rms_eps);
        s_wq[0] = rsqrtf((s_wq[0] + s_wq[1] + s_wq[2] + s_wq[3]) * (1.0f / 2048.0f) + args.rms_eps);
    }
    __syncthreads();
    const float inv_k = s_wk[0], inv_q = s_wq[0];

    float dot = 0.0f;
    for (int i = tid; i < 2048; i += 256) {
        dot += (kp[i] * inv_k * wnk[i]) * (qp[i] * inv_q * wnq[i]);
    }
    dot = wave64_sum(dot);
    if (lane64 == 0) s_wd[wave64] = dot;
    __syncthreads();
    if (tid == 0) {
        float s = (s_wd[0] + s_wd[1] + s_wd[2] + s_wd[3]) * rsqrtf(2048.0f);
        const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        s_wd[0] = q_sigmoid(sgn * mag);
    }
    __syncthreads();
    const float gate = s_wd[0];

    float sg = 0.0f;
    for (int i = tid; i < 2048; i += 256) {
        const float g = vp[i] * gate;
        go[i] = g;
        sg += g * g;
    }
    sg = wave64_sum(sg);
    if (lane64 == 0) s_wg[wave64] = sg;
    __syncthreads();
    if (tid == 0) {
        s_wg[0] = rsqrtf((s_wg[0] + s_wg[1] + s_wg[2] + s_wg[3]) * (1.0f / 2048.0f) + args.rms_eps);
    }
    __syncthreads();
    const float inv_g = s_wg[0];
    for (int i = tid; i < 2048; i += 256) {
        co[i] = go[i] * inv_g * wnc[i];
    }
}

extern "C" __global__ void __launch_bounds__(256)
k_quma_ple_conv(QumaPleConvArgs args) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= 8192) return;

    float         * __restrict__ res_hc     = reinterpret_cast<float         *>(args.res_hc_va);
    const float   * __restrict__ gated      = reinterpret_cast<const float   *>(args.gated_va);
    const float   * __restrict__ conv_in    = reinterpret_cast<const float   *>(args.conv_in_va);
    const float   * __restrict__ conv_w     = reinterpret_cast<const float   *>(args.conv_w_va);
    float         * __restrict__ conv_state = reinterpret_cast<float         *>(args.conv_state_va);
    const int32_t * __restrict__ idx_arr    = reinterpret_cast<const int32_t *>(args.parent_or_path);

    float h0 = conv_state[0 * 8192 + ch], h1 = conv_state[1 * 8192 + ch], h2 = conv_state[2 * 8192 + ch];
    float h3 = conv_state[3 * 8192 + ch], h4 = conv_state[4 * 8192 + ch], h5 = conv_state[5 * 8192 + ch];
    float h6 = conv_state[6 * 8192 + ch], h7 = conv_state[7 * 8192 + ch], h8 = conv_state[8 * 8192 + ch];

    if (args.mode == 2u) {
        // Commit accepted path[0..N-1] into dilated conv1d history [9, 8192]
        for (uint32_t k = 0; k < args.N; ++k) {
            const float x = conv_in[(size_t) idx_arr[k] * 8192 + ch];
            h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = h5; h5 = h6; h6 = h7; h7 = h8; h8 = x;
        }
        conv_state[0 * 8192 + ch] = h0; conv_state[1 * 8192 + ch] = h1; conv_state[2 * 8192 + ch] = h2;
        conv_state[3 * 8192 + ch] = h3; conv_state[4 * 8192 + ch] = h4; conv_state[5 * 8192 + ch] = h5;
        conv_state[6 * 8192 + ch] = h6; conv_state[7 * 8192 + ch] = h7; conv_state[8 * 8192 + ch] = h8;
        return;
    }

    const float w0 = conv_w[(size_t) ch * 4 + 0];
    const float w1 = conv_w[(size_t) ch * 4 + 1];
    const float w2 = conv_w[(size_t) ch * 4 + 2];
    const float w3 = conv_w[(size_t) ch * 4 + 3];

    if (args.mode == 0u) {
        // Sequential + commit
        for (uint32_t t = 0; t < args.N; ++t) {
            const float x_cur = conv_in[(size_t) t * 8192 + ch];
            const float y = q_conv4_dot(w0, h0, w1, h3, w2, h6, w3, x_cur);
            res_hc[(size_t) t * 8192 + ch] += gated[(size_t) t * 8192 + ch] + q_silu(y);
            h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = h5; h5 = h6; h6 = h7; h7 = h8; h8 = x_cur;
        }
        conv_state[0 * 8192 + ch] = h0; conv_state[1 * 8192 + ch] = h1; conv_state[2 * 8192 + ch] = h2;
        conv_state[3 * 8192 + ch] = h3; conv_state[4 * 8192 + ch] = h4; conv_state[5 * 8192 + ch] = h5;
        conv_state[6 * 8192 + ch] = h6; conv_state[7 * 8192 + ch] = h7; conv_state[8 * 8192 + ch] = h8;
        return;
    }

    // mode == 1: Tree read-only (zero scratch spills via scalar register select!)
    auto get_tap = [&](int s) -> float {
        if (s >= 0) return conv_in[(size_t) s * 8192 + ch];
        const int hi = 9 + s;
        float r = h0;
        if (hi == 1) r = h1; else if (hi == 2) r = h2; else if (hi == 3) r = h3;
        else if (hi == 4) r = h4; else if (hi == 5) r = h5; else if (hi == 6) r = h6;
        else if (hi == 7) r = h7; else if (hi == 8) r = h8;
        return r;
    };
    for (int t = 0; t < (int) args.N; ++t) {
        int cur = t, depth_hit = 0, s3 = 0, s6 = 0, s9 = 0;
        #pragma unroll
        for (int k = 1; k <= 9; ++k) {
            if (cur >= 0) cur = idx_arr[cur];
            const int stv = (cur >= 0) ? (depth_hit = k, cur) : -(k - depth_hit);
            if (k == 3) s3 = stv;
            if (k == 6) s6 = stv;
            if (k == 9) s9 = stv;
        }
        const float y = q_conv4_dot(w0, get_tap(s9), w1, get_tap(s6), w2, get_tap(s3), w3, conv_in[(size_t) t * 8192 + ch]);
        res_hc[(size_t) t * 8192 + ch] += gated[(size_t) t * 8192 + ch] + q_silu(y);
    }
}

// ============================================================================
// 4. 30-LAYER GATED DELTANET (GDN) LINEAR ATTENTION & BATCHED COMMITS (Alg-4!)
// ============================================================================
// Alg-4 Stage 2: 1-WG-per-Head Conv1D + SiLU + In-Place Q/K L2-Norm!
//   Grid: (64, 1, 1), Block: (128, 1, 1) [blockIdx.x = head 0..63, threadIdx.x = dim 0..127]
//   - head < 32 (Q 0..15, K 16..31): double-buffered 16 B LDS + 1 barrier/tok in-place L2-Norm!
//   - head >= 32 (V 32..63): 0-Barrier direct SiLU write!
//   - Supports BOTH sequential (N = 1..64) AND tree verify (N <= 8) with 0.0 ULP bit-exact parity!
extern "C" __global__ void __launch_bounds__(128)
k_quma_gdn_conv_silu(QumaGdnConvArgs args) {
    const int head   = (int) blockIdx.x;  // 0..63 (0..15=Q, 16..31=K, 32..63=V)
    const int tid    = (int) threadIdx.x; // 0..127 (2 Wave64s)
    const int ch     = head * 128 + tid;  // 0..8191
    const int wave64 = tid >> 6;          // 0 or 1
    const int lane64 = tid & 63;

    // Double-buffered across (t & 1) -> strictly 1 barrier per token for head < 32, ZERO race!
    __shared__ float s_w[2][2];

    const float   * __restrict__ qkvz       = reinterpret_cast<const float   *>(args.qkvz_va);
    const float   * __restrict__ conv_w     = reinterpret_cast<const float   *>(args.conv_w_va);
    float         * __restrict__ conv_state = reinterpret_cast<float         *>(args.conv_state_va);
    float         * __restrict__ conv_out   = reinterpret_cast<float         *>(args.conv_out_va);
    float         * __restrict__ qkv_save   = reinterpret_cast<float         *>(args.qkv_save_va);
    const int32_t * __restrict__ parent     = reinterpret_cast<const int32_t *>(args.parent_va);

    float h0 = conv_state[0 * 8192 + ch];
    float h1 = conv_state[1 * 8192 + ch];
    float h2 = conv_state[2 * 8192 + ch];
    const float w0 = conv_w[(size_t) ch * 4 + 0];
    const float w1 = conv_w[(size_t) ch * 4 + 1];
    const float w2 = conv_w[(size_t) ch * 4 + 2];
    const float w3 = conv_w[(size_t) ch * 4 + 3];
    const float eps128 = 128.0f * args.rms_eps;

    if (parent) {
        for (int t = 0; t < (int) args.N; ++t) {
            const float x0 = qkvz[(size_t) t * 12288 + ch];
            if (qkv_save) qkv_save[(size_t) t * 8192 + ch] = x0;
            const int p1 = parent[t];
            const int p2 = (p1 >= 0) ? parent[p1] : -1;
            const int p3 = (p2 >= 0) ? parent[p2] : -1;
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
            float v = q_silu(q_conv4_dot(w0, tm3, w1, tm2, w2, tm1, w3, x0));
            if (head < 32) {
                const int slot = t & 1;
                const float ss = wave64_sum(v * v);
                if (lane64 == 0) s_w[slot][wave64] = ss;
                __syncthreads();
                v *= rsqrtf((s_w[slot][0] + s_w[slot][1]) + eps128);
            }
            conv_out[(size_t) t * 8192 + ch] = v;
        }
        return;
    }

    for (uint32_t t = 0; t < args.N; ++t) {
        const float x = qkvz[(size_t) t * 12288 + ch];
        float v = q_silu(q_conv4_dot(w0, h0, w1, h1, w2, h2, w3, x));
        h0 = h1; h1 = h2; h2 = x;
        if (head < 32) {
            const int slot = (int)(t & 1u);
            const float ss = wave64_sum(v * v);
            if (lane64 == 0) s_w[slot][wave64] = ss;
            __syncthreads();
            v *= rsqrtf((s_w[slot][0] + s_w[slot][1]) + eps128);
        }
        conv_out[(size_t) t * 8192 + ch] = v;
    }
    if (args.commit_state) {
        conv_state[0 * 8192 + ch] = h0;
        conv_state[1 * 8192 + ch] = h1;
        conv_state[2 * 8192 + ch] = h2;
    }
}

// Alg-4 Stage 3: 0-Barrier / 0-LDS Sequential GDN Recurrence (N = 1..64, >= 8w/SIMD!)
//   Consumes pre-L2-normalized Q/K from conv_out_va and pre-activated (beta, g_val) from ba_va!
//   Keeps s4[0..3] in registers across ALL N tokens -> 8x less SSM state traffic at N=64!
extern "C" __global__ void __launch_bounds__(64)
k_quma_gdn_rec_seq(QumaGdnRecArgs args) {
    const int vh    = blockIdx.x;
    const int kh    = vh >> 1;
    const int tid   = threadIdx.x; // 0..63 (1 single Wave64, 0 B LDS, 0 barriers!)
    const int col   = blockIdx.y * 8 + (tid >> 3);
    const int lane8 = tid & 7;

    QUMA_CGLOBAL(float)   conv_out = reinterpret_cast<QUMA_CGLOBAL(float)>(args.conv_out_va);
    QUMA_CONST(float)     ba       = reinterpret_cast<QUMA_CONST(float)>(args.ba_va);
    float4 __attribute__((address_space(1))) * sp_vh =
        reinterpret_cast<float4 __attribute__((address_space(1))) *>(args.ssm_state_va)
        + (size_t) vh * (128u * 32u);
    float __attribute__((address_space(1))) * out_vh =
        reinterpret_cast<float __attribute__((address_space(1))) *>(args.out_va)
        + (size_t) vh * 128u;
    const uint32_t sp_off0 = (uint32_t) col * 32u + (uint32_t) lane8;

    float4 s4[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) s4[r] = sp_vh[sp_off0 + (uint32_t)(r * 8)];

    const float out_scale = 0.0883883476f;

    for (uint32_t t = 0; t < args.N; ++t) {
        QUMA_CGLOBAL(float)  base  = conv_out + (size_t) t * 8192;
        QUMA_CGLOBAL(float4) sq4   = reinterpret_cast<QUMA_CGLOBAL(float4)>(base + kh * 128);
        QUMA_CGLOBAL(float4) sk4   = reinterpret_cast<QUMA_CGLOBAL(float4)>(base + 2048 + kh * 128);
        const float          v_col = (base + 4096 + vh * 128)[col];

        const float beta  = ba[(size_t) t * 64 + vh];
        const float g_val = ba[(size_t) t * 64 + 32 + vh];

        float kv = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float4 kk = sk4[r * 8 + lane8];
            kv += s4[r].x * kk.x + s4[r].y * kk.y + s4[r].z * kk.z + s4[r].w * kk.w;
            asm volatile("" : "+v"(kv));
            __builtin_amdgcn_sched_barrier(0);
        }
        kv = sub8_sum(kv);

        const float delta = (v_col - g_val * kv) * beta;
        float att = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int idx = r * 8 + lane8;
            const float4 kk = sk4[idx];
            s4[r].x = g_val * s4[r].x + kk.x * delta;
            s4[r].y = g_val * s4[r].y + kk.y * delta;
            s4[r].z = g_val * s4[r].z + kk.z * delta;
            s4[r].w = g_val * s4[r].w + kk.w * delta;
            asm volatile("" : "+v"(s4[r].x), "+v"(s4[r].y), "+v"(s4[r].z), "+v"(s4[r].w));
            __builtin_amdgcn_sched_barrier(0);
            const float4 qq = sq4[idx];
            att += s4[r].x * qq.x + s4[r].y * qq.y + s4[r].z * qq.z + s4[r].w * qq.w;
            asm volatile("" : "+v"(att));
            __builtin_amdgcn_sched_barrier(0);
        }
        att = sub8_sum(att);
        if (lane8 == 0) out_vh[(size_t) t * 4096u + (uint32_t) col] = att * out_scale;
    }

    if (args.commit_state) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) sp_vh[sp_off0 + (uint32_t)(r * 8)] = s4[r];
    }
}

extern "C" __global__ void __launch_bounds__(64)
k_quma_gdn_rec_tree_s1(QumaGdnRecArgs args) {
    gdn_rec_tree_impl<1>(args);
}

extern "C" __global__ void __launch_bounds__(64)
k_quma_gdn_rec_tree_s2(QumaGdnRecArgs args) {
    gdn_rec_tree_impl<2>(args);
}

extern "C" __global__ void __launch_bounds__(128)
k_quma_gdn_norm_gated(QumaGdnNormGatedArgs args) {
    const int h      = blockIdx.x; // 0..31
    const int tok    = blockIdx.y;
    const int tid    = threadIdx.x; // 0..127 (2 Wave64s!)
    const int wave64 = tid >> 6;
    const int lane64 = tid & 63;

    __shared__ float s_w[2];

    const float * __restrict__ o_in     = reinterpret_cast<const float *>(args.o_in_va);
    const float * __restrict__ qkvz     = reinterpret_cast<const float *>(args.qkvz_va);
    const float * __restrict__ ssm_norm = reinterpret_cast<const float *>(args.ssm_norm_va);
    float       * __restrict__ dst      = reinterpret_cast<float       *>(args.dst_va);

    const float v = o_in[(size_t) tok * 4096 + h * 128 + tid];
    const float ss = wave64_sum(v * v);
    if (lane64 == 0) s_w[wave64] = ss;
    __syncthreads();
    const float inv = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 128.0f) + args.rms_eps);
    const float z   = qkvz[(size_t) tok * 12288 + 8192 + h * 128 + tid];
    dst[(size_t) tok * 4096 + h * 128 + tid] = (v * inv * ssm_norm[tid]) * q_sigmoid(z);
}

extern "C" __global__ void __launch_bounds__(256)
k_quma_gdn_conv_commit_all30(QumaGdnCommitAll30Args args) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    const int gi = blockIdx.y; // 0..29
    if (ch >= 8192) return;
    const float   * __restrict__ qkv_save = reinterpret_cast<const float   *>(args.save_all_va)  + (size_t) gi * (8ULL * 8192);
    float         * __restrict__ cstate   = reinterpret_cast<float         *>(args.state_all_va) + (size_t) gi * (3ULL * 8192);
    const int32_t * __restrict__ path     = reinterpret_cast<const int32_t *>(args.path_va);

    float h0 = cstate[0 * 8192 + ch];
    float h1 = cstate[1 * 8192 + ch];
    float h2 = cstate[2 * 8192 + ch];
    for (uint32_t k = 0; k < args.n_acc; ++k) {
        const float x = qkv_save[(size_t) path[k] * 8192 + ch];
        h0 = h1; h1 = h2; h2 = x;
    }
    cstate[0 * 8192 + ch] = h0;
    cstate[1 * 8192 + ch] = h1;
    cstate[2 * 8192 + ch] = h2;
}

// Alg-4 Stage 3: 0-Barrier / 0-LDS 30-Layer Batched GDN SSM Commit (>= 8w/SIMD!)
//   Consumes pre-L2-normalized K from save_all_va and pre-activated (beta, g_val) from ba_all_va!
extern "C" __global__ void __launch_bounds__(64)
k_quma_gdn_rec_commit_all30(QumaGdnCommitAll30Args args) {
    const int vh    = blockIdx.x;
    const int kh    = vh >> 1;
    const int gi    = blockIdx.z; // 0..29
    const int tid   = threadIdx.x; // 0..63 (1 Wave64, 0 B LDS, 0 barriers!)
    const int col   = blockIdx.y * 8 + (tid >> 3);
    const int lane8 = tid & 7;

    QUMA_CGLOBAL(float)   conv_out = reinterpret_cast<QUMA_CGLOBAL(float)>(args.save_all_va) + (size_t) gi * (8ULL * 8192);
    QUMA_CONST(float)     ba       = reinterpret_cast<QUMA_CONST(float)>(args.ba_all_va)   + (size_t) gi * (8ULL * 64);
    float4 __attribute__((address_space(1))) * sp_vh =
        reinterpret_cast<float4 __attribute__((address_space(1))) *>(args.state_all_va)
        + ((size_t) gi * 32u + (uint32_t) vh) * (128u * 32u);
    QUMA_CONST(int32_t)   path     = reinterpret_cast<QUMA_CONST(int32_t)>(args.path_va);
    const uint32_t sp_off0 = (uint32_t) col * 32u + (uint32_t) lane8;

    float4 s4[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) s4[r] = sp_vh[sp_off0 + (uint32_t)(r * 8)];

    for (uint32_t k = 0; k < args.n_acc; ++k) {
        const int t = path[k];
        QUMA_CGLOBAL(float)  base  = conv_out + (size_t) t * 8192;
        QUMA_CGLOBAL(float4) sk4   = reinterpret_cast<QUMA_CGLOBAL(float4)>(base + 2048 + kh * 128);
        const float          v_col = (base + 4096 + vh * 128)[col];

        const float beta  = ba[(size_t) t * 64 + vh];
        const float g_val = ba[(size_t) t * 64 + 32 + vh];

        float kv = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float4 kk = sk4[r * 8 + lane8];
            kv += s4[r].x * kk.x + s4[r].y * kk.y + s4[r].z * kk.z + s4[r].w * kk.w;
            asm volatile("" : "+v"(kv));
            __builtin_amdgcn_sched_barrier(0);
        }
        kv = sub8_sum(kv);

        const float delta = (v_col - g_val * kv) * beta;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float4 kk = sk4[r * 8 + lane8];
            s4[r].x = g_val * s4[r].x + kk.x * delta;
            s4[r].y = g_val * s4[r].y + kk.y * delta;
            s4[r].z = g_val * s4[r].z + kk.z * delta;
            s4[r].w = g_val * s4[r].w + kk.w * delta;
            asm volatile("" : "+v"(s4[r].x), "+v"(s4[r].y), "+v"(s4[r].z), "+v"(s4[r].w));
            __builtin_amdgcn_sched_barrier(0);
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) sp_vh[sp_off0 + (uint32_t)(r * 8)] = s4[r];
}

// ============================================================================
// 5. 10-LAYER QSA FULL ATTENTION (IMRoPE 64, ZERO-LDS WAVE64 GQA, KV COMPACT)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256)
k_quma_qsa_prep_rope_kv(QumaQsaPrepArgs args) {
    const int b      = blockIdx.x; // 0..15=Q, 16..17=KV (or 0..1=KV when kv_only==1)
    const int tok    = blockIdx.y;
    const int tid    = threadIdx.x; // 0..255 (4 Wave64s!)
    const int wave64 = tid >> 6;
    const int lane64 = tid & 63;

    const float   * __restrict__ qkv      = reinterpret_cast<const float   *>(args.qkv_va);
    const float   * __restrict__ q_norm   = reinterpret_cast<const float   *>(args.q_norm_va);
    const float   * __restrict__ k_norm   = reinterpret_cast<const float   *>(args.k_norm_va);
    const int32_t * __restrict__ pos      = reinterpret_cast<const int32_t *>(args.pos_va);
    const int32_t * __restrict__ d_kv_len = reinterpret_cast<const int32_t *>(args.kv_len_va);
    float         * __restrict__ q_out    = reinterpret_cast<float         *>(args.q_out_va);
    __half        * __restrict__ k_cache  = reinterpret_cast<__half        *>(args.k_cache_va);
    __half        * __restrict__ v_cache  = reinterpret_cast<__half        *>(args.v_cache_va);

    const int p            = pos[tok];
    const int kv_write_off = d_kv_len[0];

    __shared__ float s_buf[256];
    __shared__ float s_w[4];

    if (!args.kv_only && b < 16) {
        const float * src = qkv + (size_t) tok * 9216 + b * 512;
        const float v = src[tid];
        const float ss = wave64_sum(v * v);
        if (lane64 == 0) s_w[wave64] = ss;
        __syncthreads();
        const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
        s_buf[tid] = v * rsqrtf(tot * (1.0f / 256.0f) + args.rms_eps) * q_norm[tid];
        __syncthreads();
        float out_v = s_buf[tid];
        if (tid < 64) {
            const int pair   = tid & 31;
            const float freq = powf(args.rope_theta, -2.0f * (float) pair / 64.0f);
            float s, c;
            sincosf((float) p * freq, &s, &c);
            const float x0 = s_buf[pair], x1 = s_buf[pair + 32];
            out_v = (tid < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        }
        q_out[((size_t) tok * 16 + b) * 256 + tid] = out_v;
    } else {
        const int kvh = args.kv_only ? b : (b - 16);
        const float * ks = qkv + (size_t) tok * 9216 + 8192 + kvh * 256;
        const float * vs = qkv + (size_t) tok * 9216 + 8704 + kvh * 256;
        const float v = ks[tid];
        const float ss = wave64_sum(v * v);
        if (lane64 == 0) s_w[wave64] = ss;
        __syncthreads();
        const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
        s_buf[tid] = v * rsqrtf(tot * (1.0f / 256.0f) + args.rms_eps) * k_norm[tid];
        __syncthreads();
        float out_k = s_buf[tid];
        if (tid < 64) {
            const int pair   = tid & 31;
            const float freq = powf(args.rope_theta, -2.0f * (float) pair / 64.0f);
            float s, c;
            sincosf((float) p * freq, &s, &c);
            const float x0 = s_buf[pair], x1 = s_buf[pair + 32];
            out_k = (tid < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        }
        const int kv_pos = kv_write_off + tok;
        k_cache[((size_t) kv_pos * 2 + kvh) * 256 + tid] = __float2half(out_k);
        v_cache[((size_t) kv_pos * 2 + kvh) * 256 + tid] = __float2half(vs[tid]);
    }
}

// Deterministic 0-ULP shared dot + 1-token online softmax step for QSA GQA:
//   Guarantees Loop 1 (cooperative 4-wave LDS tile) and Loop 2 (tail / tree mask) execute the
//   EXACT same IEEE-754 op sequence -> bit-exact 0.0e+00 BATCH==SEQ & --verify-spec parity!
static __device__ __forceinline__ float qsa_dot4(const float4 & q0, uint2 kv) {
    const float2 kf0 = __half22float2(*reinterpret_cast<const __half2 *>(&kv.x));
    const float2 kf1 = __half22float2(*reinterpret_cast<const __half2 *>(&kv.y));
    float d = q0.x * kf0.x;
    asm volatile("" : "+v"(d));
    d = __builtin_fmaf(q0.y, kf0.y, d);
    d = __builtin_fmaf(q0.z, kf1.x, d);
    d = __builtin_fmaf(q0.w, kf1.y, d);
    return d;
}

static __device__ __forceinline__ void qsa_online_step(
        float dot, float scale, uint2 vv,
        float & m_max, float & l_sum, float4 & o0) {
    float sc = dot * scale;
    asm volatile("" : "+v"(sc));
    const float m_new = fmaxf(m_max, sc);
    float dm = m_max - m_new;
    float ds = sc - m_new;
    asm volatile("" : "+v"(dm), "+v"(ds));
    const float alpha = q_expf_fast(dm);
    const float p     = q_expf_fast(ds);

    const float2 vf0 = __half22float2(*reinterpret_cast<const __half2 *>(&vv.x));
    const float2 vf1 = __half22float2(*reinterpret_cast<const __half2 *>(&vv.y));
    float ox = o0.x * alpha;
    float oy = o0.y * alpha;
    float oz = o0.z * alpha;
    float ow = o0.w * alpha;
    float ls = l_sum * alpha;
    asm volatile("" : "+v"(ox), "+v"(oy), "+v"(oz), "+v"(ow), "+v"(ls));
    o0.x  = __builtin_fmaf(p, vf0.x, ox);
    o0.y  = __builtin_fmaf(p, vf0.y, oy);
    o0.z  = __builtin_fmaf(p, vf1.x, oz);
    o0.w  = __builtin_fmaf(p, vf1.y, ow);
    l_sum = ls + p;
    m_max = m_new;
}

// Cooperative 4-Wave KV-Tiled Native Wave64 Online-Softmax GQA + Sigmoid Output Gate
//   4 elems/lane (1 float4 Q/O/G, 1 uint2 = 4 FP16s K/V) -> 4 Wave64s/WG share 1 kvh (4x fewer KV loads!)
//   4096 B LDS (512B aligned) + batched wave64_sum4 + 1-cycle hardware v_exp_f32 + 0-ULP Loop 1 == Loop 2!
extern "C" __global__ void __launch_bounds__(256)
k_quma_qsa_gqa_gated(QumaQsaGqaArgs args) {
    const int wave64 = threadIdx.x >> 6; // 0..3
    const int lane64 = threadIdx.x & 63; // 0..63 (4 elems/lane -> 256 head_dim!)
    const int qh     = blockIdx.x * 4 + wave64; // 0..15
    const int tok    = blockIdx.y;
    const int kvh    = qh >> 3; // 0 or 1 (UNIFORM across all 4 waves in WG!)

    __shared__ uint2 s_k[4][64]; // 2048 B
    __shared__ uint2 s_v[4][64]; // 2048 B (total 4096 B, 512B aligned)

    const float    * __restrict__ q_in      = reinterpret_cast<const float    *>(args.q_in_va);
    const float    * __restrict__ qkv_raw   = reinterpret_cast<const float    *>(args.qkv_raw_va);
    QUMA_CGLOBAL(uint2)           k_u2      = reinterpret_cast<QUMA_CGLOBAL(uint2)>(args.k_cache_va);
    QUMA_CGLOBAL(uint2)           v_u2      = reinterpret_cast<QUMA_CGLOBAL(uint2)>(args.v_cache_va);
    const uint64_t * __restrict__ tree_mask = reinterpret_cast<const uint64_t *>(args.tree_mask_va);
    const int32_t  * __restrict__ d_kv_len  = reinterpret_cast<const int32_t  *>(args.kv_len_va);
    float          * __restrict__ attn_out  = reinterpret_cast<float          *>(args.attn_out_va);

    const int kv_prefix = d_kv_len[0];
    const float4 q0 = reinterpret_cast<const float4 *>(q_in + ((size_t) tok * 16 + qh) * 256)[lane64];
    const float scale = 0.0625f; // 1 / sqrt(256)

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float4 o0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const int kv_end = (tree_mask == nullptr) ? (kv_prefix + tok + 1) : (kv_prefix + (int) args.N);
    const uint64_t tmask = (tree_mask != nullptr) ? tree_mask[tok] : 0ULL;

    // 1. Cooperative 4-wave tiled scan over unmasked historical prefix [0 .. kv_prefix & ~3)
    const int kv_tile_end = kv_prefix & ~3;
    int kp = 0;
    for (; kp < kv_tile_end; kp += 4) {
        const size_t slot = ((size_t)(kp + wave64) * 2 + kvh) * 64 + lane64;
        s_k[wave64][lane64] = k_u2[slot];
        s_v[wave64][lane64] = v_u2[slot];
        __syncthreads();

        float d0 = qsa_dot4(q0, s_k[0][lane64]);
        float d1 = qsa_dot4(q0, s_k[1][lane64]);
        float d2 = qsa_dot4(q0, s_k[2][lane64]);
        float d3 = qsa_dot4(q0, s_k[3][lane64]);
        wave64_sum4(d0, d1, d2, d3);

        qsa_online_step(d0, scale, s_v[0][lane64], m_max, l_sum, o0);
        qsa_online_step(d1, scale, s_v[1][lane64], m_max, l_sum, o0);
        qsa_online_step(d2, scale, s_v[2][lane64], m_max, l_sum, o0);
        qsa_online_step(d3, scale, s_v[3][lane64], m_max, l_sum, o0);
        __syncthreads();
    }

    // 2. Prefix tail (0..3) + active batch/tree tokens [kv_prefix .. kv_end)
    for (; kp < kv_end; ++kp) {
        if (tree_mask != nullptr && kp >= kv_prefix) {
            if (((tmask >> (kp - kv_prefix)) & 1ULL) == 0ULL) continue;
        }
        const size_t slot = ((size_t) kp * 2 + kvh) * 64 + lane64;
        const float dot = wave64_sum(qsa_dot4(q0, k_u2[slot]));
        qsa_online_step(dot, scale, v_u2[slot], m_max, l_sum, o0);
    }

    const float inv_l = 1.0f / fmaxf(l_sum, 1e-30f);
    const float4 g0 = reinterpret_cast<const float4 *>(qkv_raw + (size_t) tok * 9216 + qh * 512 + 256)[lane64];
    float4 * dst = reinterpret_cast<float4 *>(attn_out + (size_t) tok * 4096 + qh * 256);
    dst[lane64] = make_float4(
        o0.x * inv_l * q_sigmoid(g0.x),
        o0.y * inv_l * q_sigmoid(g0.y),
        o0.z * inv_l * q_sigmoid(g0.z),
        o0.w * inv_l * q_sigmoid(g0.w));
}

// Alg-5 Wave64 4-Wave Shared-KV Causal FlashAttention-2 Prefill + Fused Sigmoid Gate (N <= 64, 0-ULP vs N=1!)
//   Grid: ((N + 1) / 2, 4, 1), Block: (256, 1, 1) [t0 = blockIdx.x * 2, qh = blockIdx.y * 4 + wave64, kvh = blockIdx.y >> 1]
//   8 KiB LDS (BKV = 8 KV tokens shared across 2 query tokens x 4 Q heads = 8x KV bandwidth reduction!)
//   Causal early exit + exact qsa_dot4 / wave64_sum4 / qsa_online_step -> 0.0 ULP bit-exact with N=1!
extern "C" __global__ void __launch_bounds__(256)
k_quma_qsa_fa2_prefill(QumaQsaGqaArgs args) {
    const int wave64 = threadIdx.x >> 6; // 0..3
    const int lane64 = threadIdx.x & 63; // 0..63 (4 elems/lane -> 256 head_dim!)
    const int t0     = (int) blockIdx.x * 2;
    const int N      = (int) args.N;
    if (t0 >= N) return;
    const int has_t1 = (t0 + 1 < N) ? 1 : 0;
    const int qh     = (int) blockIdx.y * 4 + wave64; // 0..15
    const int kvh    = (int) blockIdx.y >> 1;         // 0 or 1 (UNIFORM across all 4 waves!)

    __shared__ uint2 s_k[8][64]; // 4096 B
    __shared__ uint2 s_v[8][64]; // 4096 B (total 8192 B = 8.0 KiB, exact 16 x 512B -> 8w/SIMD!)

    const float   * __restrict__ q_in     = reinterpret_cast<const float   *>(args.q_in_va);
    const float   * __restrict__ qkv_raw  = reinterpret_cast<const float   *>(args.qkv_raw_va);
    QUMA_CGLOBAL(uint2)          k_u2     = reinterpret_cast<QUMA_CGLOBAL(uint2)>(args.k_cache_va);
    QUMA_CGLOBAL(uint2)          v_u2     = reinterpret_cast<QUMA_CGLOBAL(uint2)>(args.v_cache_va);
    const int32_t * __restrict__ d_kv_len = reinterpret_cast<const int32_t *>(args.kv_len_va);
    float         * __restrict__ attn_out = reinterpret_cast<float         *>(args.attn_out_va);

    const int kv_prefix = d_kv_len[0];
    const int end0      = kv_prefix + t0 + 1;
    const int end1      = has_t1 ? (kv_prefix + t0 + 2) : end0;
    const float scale   = 0.0625f; // 1 / sqrt(256)

    const float4 qA = reinterpret_cast<const float4 *>(q_in + ((size_t) t0 * 16 + qh) * 256)[lane64];
    const float4 qB = has_t1
                    ? reinterpret_cast<const float4 *>(q_in + ((size_t)(t0 + 1) * 16 + qh) * 256)[lane64]
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    float  mA = -1e30f, lA = 0.0f;
    float4 oA = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float  mB = -1e30f, lB = 0.0f;
    float4 oB = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    // 1. Cooperative 4-wave BKV=8 tiled scan over unmasked causal prefix [0 .. end0 & ~7)
    int kp = 0;
    for (; kp + 8 <= end0; kp += 8) {
        const size_t slot_a = ((size_t)(kp + wave64)     * 2 + kvh) * 64 + lane64;
        const size_t slot_b = ((size_t)(kp + wave64 + 4) * 2 + kvh) * 64 + lane64;
        s_k[wave64][lane64]     = k_u2[slot_a];
        s_v[wave64][lane64]     = v_u2[slot_a];
        s_k[wave64 + 4][lane64] = k_u2[slot_b];
        s_v[wave64 + 4][lane64] = v_u2[slot_b];
        __syncthreads();

        // Query token t0: sub-tiles [0..3] and [4..7]
        {
            float d0 = qsa_dot4(qA, s_k[0][lane64]);
            float d1 = qsa_dot4(qA, s_k[1][lane64]);
            float d2 = qsa_dot4(qA, s_k[2][lane64]);
            float d3 = qsa_dot4(qA, s_k[3][lane64]);
            wave64_sum4(d0, d1, d2, d3);
            qsa_online_step(d0, scale, s_v[0][lane64], mA, lA, oA);
            qsa_online_step(d1, scale, s_v[1][lane64], mA, lA, oA);
            qsa_online_step(d2, scale, s_v[2][lane64], mA, lA, oA);
            qsa_online_step(d3, scale, s_v[3][lane64], mA, lA, oA);
            __builtin_amdgcn_sched_barrier(0);

            float d4 = qsa_dot4(qA, s_k[4][lane64]);
            float d5 = qsa_dot4(qA, s_k[5][lane64]);
            float d6 = qsa_dot4(qA, s_k[6][lane64]);
            float d7 = qsa_dot4(qA, s_k[7][lane64]);
            wave64_sum4(d4, d5, d6, d7);
            qsa_online_step(d4, scale, s_v[4][lane64], mA, lA, oA);
            qsa_online_step(d5, scale, s_v[5][lane64], mA, lA, oA);
            qsa_online_step(d6, scale, s_v[6][lane64], mA, lA, oA);
            qsa_online_step(d7, scale, s_v[7][lane64], mA, lA, oA);
            __builtin_amdgcn_sched_barrier(0);
        }
        // Query token t0 + 1: reuses exact same 8 KiB LDS s_k / s_v tile!
        if (has_t1) {
            float d0 = qsa_dot4(qB, s_k[0][lane64]);
            float d1 = qsa_dot4(qB, s_k[1][lane64]);
            float d2 = qsa_dot4(qB, s_k[2][lane64]);
            float d3 = qsa_dot4(qB, s_k[3][lane64]);
            wave64_sum4(d0, d1, d2, d3);
            qsa_online_step(d0, scale, s_v[0][lane64], mB, lB, oB);
            qsa_online_step(d1, scale, s_v[1][lane64], mB, lB, oB);
            qsa_online_step(d2, scale, s_v[2][lane64], mB, lB, oB);
            qsa_online_step(d3, scale, s_v[3][lane64], mB, lB, oB);
            __builtin_amdgcn_sched_barrier(0);

            float d4 = qsa_dot4(qB, s_k[4][lane64]);
            float d5 = qsa_dot4(qB, s_k[5][lane64]);
            float d6 = qsa_dot4(qB, s_k[6][lane64]);
            float d7 = qsa_dot4(qB, s_k[7][lane64]);
            wave64_sum4(d4, d5, d6, d7);
            qsa_online_step(d4, scale, s_v[4][lane64], mB, lB, oB);
            qsa_online_step(d5, scale, s_v[5][lane64], mB, lB, oB);
            qsa_online_step(d6, scale, s_v[6][lane64], mB, lB, oB);
            qsa_online_step(d7, scale, s_v[7][lane64], mB, lB, oB);
            __builtin_amdgcn_sched_barrier(0);
        }
        __syncthreads();
    }

    // 2. Causal tail [kp .. end1) (1..8 KV tokens)
    for (; kp < end1; ++kp) {
        const size_t slot = ((size_t) kp * 2 + kvh) * 64 + lane64;
        const uint2 kv = k_u2[slot];
        const uint2 vv = v_u2[slot];
        if (kp < end0) {
            const float dotA = wave64_sum(qsa_dot4(qA, kv));
            qsa_online_step(dotA, scale, vv, mA, lA, oA);
        }
        if (has_t1) {
            const float dotB = wave64_sum(qsa_dot4(qB, kv));
            qsa_online_step(dotB, scale, vv, mB, lB, oB);
        }
    }

    // 3. Fused Output Sigmoid Gate epilogue for t0 and (optional) t0 + 1
    {
        const float inv_lA = 1.0f / fmaxf(lA, 1e-30f);
        const float4 gA = reinterpret_cast<const float4 *>(qkv_raw + (size_t) t0 * 9216 + qh * 512 + 256)[lane64];
        float4 * dstA = reinterpret_cast<float4 *>(attn_out + (size_t) t0 * 4096 + qh * 256);
        dstA[lane64] = make_float4(
            oA.x * inv_lA * q_sigmoid(gA.x),
            oA.y * inv_lA * q_sigmoid(gA.y),
            oA.z * inv_lA * q_sigmoid(gA.z),
            oA.w * inv_lA * q_sigmoid(gA.w));
    }
    if (has_t1) {
        const float inv_lB = 1.0f / fmaxf(lB, 1e-30f);
        const float4 gB = reinterpret_cast<const float4 *>(qkv_raw + (size_t)(t0 + 1) * 9216 + qh * 512 + 256)[lane64];
        float4 * dstB = reinterpret_cast<float4 *>(attn_out + (size_t)(t0 + 1) * 4096 + qh * 256);
        dstB[lane64] = make_float4(
            oB.x * inv_lB * q_sigmoid(gB.x),
            oB.y * inv_lB * q_sigmoid(gB.y),
            oB.z * inv_lB * q_sigmoid(gB.z),
            oB.w * inv_lB * q_sigmoid(gB.w));
    }
}

extern "C" __global__ void __launch_bounds__(256)
k_quma_qsa_kv_compact(QumaKvCompactArgs args) {
    const int kvh = blockIdx.x;
    const int d   = threadIdx.x;
    __half        * __restrict__ k_cache = reinterpret_cast<__half        *>(args.k_cache_va);
    __half        * __restrict__ v_cache = reinterpret_cast<__half        *>(args.v_cache_va);
    const int32_t * __restrict__ path    = reinterpret_cast<const int32_t *>(args.path_va);
    for (uint32_t k = 0; k < args.n_acc; ++k) {
        const uint32_t src_rel = (uint32_t) path[k];
        if (src_rel != k) {
            const size_t s = ((size_t)(args.kv_len + src_rel) * 2 + kvh) * 256 + d;
            const size_t t = ((size_t)(args.kv_len + k)       * 2 + kvh) * 256 + d;
            k_cache[t] = k_cache[s];
            v_cache[t] = v_cache[s];
        }
    }
}

// ============================================================================
// 6. MoE ROUTER (FUSED SPLIT-K + PARALLEL TOP-8 DEDUP), FWHT-256 & DET REDUCE
// ============================================================================
static __device__ __forceinline__ int wave64_excl_prefix_sum(int v, int lane64) {
    int x = v;
    #pragma unroll
    for (int off = 1; off < 64; off <<= 1) {
        const int y = __shfl_up(x, off, 64);
        if (lane64 >= off) x += y;
    }
    return x - v;
}

extern "C" __global__ void __launch_bounds__(256)
k_quma_router_topk_dedup(QumaRouterTopKArgs args) {
    const int tid    = threadIdx.x; // 0..255
    const int wave64 = tid >> 6;    // 0..3 (4 Wave64s = 4 tokens/pass!)
    const int lane64 = tid & 63;    // 0..63 (4 experts/lane -> 256 experts!)

    __shared__ int32_t s_top_id[8 * 8];
    __shared__ float   s_top_w[8 * 8];
    __shared__ int32_t s_off[256];
    __shared__ int32_t s_wu[4];
    __shared__ int32_t s_wp[4];

    const float * __restrict__ logits        = reinterpret_cast<const float *>(args.logits_va);
    int32_t     * __restrict__ uniq_exp_id   = reinterpret_cast<int32_t     *>(args.uniq_exp_va);
    int32_t     * __restrict__ uniq_pair_off = reinterpret_cast<int32_t     *>(args.uniq_off_va);
    int32_t     * __restrict__ uniq_pair_cnt = reinterpret_cast<int32_t     *>(args.uniq_cnt_va);
    int32_t     * __restrict__ pair_tok      = reinterpret_cast<int32_t     *>(args.pair_tok_va);
    float       * __restrict__ pair_w        = reinterpret_cast<float       *>(args.pair_w_va);
    int32_t     * __restrict__ tok_pair_id   = reinterpret_cast<int32_t     *>(args.tok_pid_va);
    int32_t     * __restrict__ out_n_uniq    = reinterpret_cast<int32_t     *>(args.n_uniq_va);

    const int N  = (int) args.N;
    const int SK = (args.sk > 0u) ? (int) args.sk : 1;

    for (int tb = 0; tb < N; tb += 4) {
        const int t = tb + wave64;
        if (t < N) {
            float r0, r1, r2, r3;
            if (SK == 1) {
                const float * row = logits + (size_t) t * 256;
                r0 = row[  0 + lane64];
                r1 = row[ 64 + lane64];
                r2 = row[128 + lane64];
                r3 = row[192 + lane64];
            } else {
                r0 = 0.0f; r1 = 0.0f; r2 = 0.0f; r3 = 0.0f;
                for (int sk = 0; sk < SK; ++sk) {
                    const float * row = logits + ((size_t) sk * N + t) * 256;
                    r0 += row[  0 + lane64];
                    r1 += row[ 64 + lane64];
                    r2 += row[128 + lane64];
                    r3 += row[192 + lane64];
                }
            }
            const float mx = wave64_max(fmaxf(fmaxf(r0, r1), fmaxf(r2, r3)));
            r0 = expf(r0 - mx); r1 = expf(r1 - mx);
            r2 = expf(r2 - mx); r3 = expf(r3 - mx);
            const float inv = 1.0f / fmaxf(wave64_sum((r0 + r1) + (r2 + r3)), 1e-30f);
            r0 *= inv; r1 *= inv; r2 *= inv; r3 *= inv;

            float wsum = 0.0f;
            #pragma unroll
            for (int sel = 0; sel < 8; ++sel) {
                float bv = r0; int bi = 0 + lane64;
                if (r1 > bv) { bv = r1; bi =  64 + lane64; }
                if (r2 > bv) { bv = r2; bi = 128 + lane64; }
                if (r3 > bv) { bv = r3; bi = 192 + lane64; }
                #pragma unroll
                for (int off = 32; off > 0; off >>= 1) {
                    const float ov = __shfl_xor(bv, off, 64);
                    const int   oi = __shfl_xor(bi, off, 64);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane64 == 0) {
                    s_top_id[t * 8 + sel] = bi;
                    s_top_w[t * 8 + sel]  = bv;
                    wsum += bv;
                }
                if ((bi & 63) == lane64) {
                    const int wk = bi >> 6;
                    if (wk == 0) r0 = -2.0f;
                    else if (wk == 1) r1 = -2.0f;
                    else if (wk == 2) r2 = -2.0f;
                    else r3 = -2.0f;
                }
            }
            if (lane64 == 0) {
                const float iw = (wsum > 0.0f) ? (1.0f / wsum) : 0.125f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) s_top_w[t * 8 + k] *= iw;
            }
        }
    }
    __syncthreads();

    // Fast path for N == 1: all 8 Top-K experts are strictly distinct -> 0 scan, 1-cycle parallel emit!
    if (N == 1) {
        if (tid < 8) {
            uniq_exp_id[tid]   = s_top_id[tid];
            uniq_pair_off[tid] = tid;
            uniq_pair_cnt[tid] = 1;
            pair_tok[tid]      = 0;
            pair_w[tid]        = s_top_w[tid];
            tok_pair_id[tid]   = tid;
        }
        if (tid == 0) out_n_uniq[0] = 8;
        return;
    }

    // Parallel 256-thread deterministic Zipf expert dedup (0 atomicAdd, 0 256-iter serial scan!)
    const int tot_p = N * 8;
    int c = 0;
    for (int i = 0; i < tot_p; ++i) {
        if (s_top_id[i] == tid) ++c;
    }
    const int has_e = (c > 0) ? 1 : 0;
    const int u_in_w = wave64_excl_prefix_sum(has_e, lane64);
    const int p_in_w = wave64_excl_prefix_sum(c,     lane64);
    if (lane64 == 63) {
        s_wu[wave64] = u_in_w + has_e;
        s_wp[wave64] = p_in_w + c;
    }
    __syncthreads();

    int u_base = 0, p_base = 0;
    for (int w = 0; w < wave64; ++w) {
        u_base += s_wu[w];
        p_base += s_wp[w];
    }
    const int u_idx = u_base + u_in_w;
    const int p_off = p_base + p_in_w;
    if (c > 0) {
        uniq_exp_id[u_idx]   = tid;
        uniq_pair_off[u_idx] = p_off;
        uniq_pair_cnt[u_idx] = c;
        s_off[tid]           = p_off;
    }
    if (tid == 0) {
        out_n_uniq[0] = s_wu[0] + s_wu[1] + s_wu[2] + s_wu[3];
    }
    __syncthreads();

    // Parallel deterministic scatter of all N*8 pairs in original token-major rank order
    if (tid < tot_p) {
        const int e = s_top_id[tid];
        int rank = 0;
        for (int j = 0; j < tid; ++j) {
            if (s_top_id[j] == e) ++rank;
        }
        const int pid = s_off[e] + rank;
        pair_tok[pid]    = tid >> 3;
        pair_w[pid]      = s_top_w[tid];
        tok_pair_id[tid] = pid;
    }
}

// Alg-5 Batch Prefill Router TopK-8 + Deterministic Zipf Expert Dedup (N <= 64, tot_p <= 512, 0 atomicAdd!)
//   Grid: (1, 1, 1), Block: (256, 1, 1) [4 Wave64s, 4128 B LDS -> 10w/SIMD]
//   Each thread tid (0..255 = expert ID) scatters its OWN disjoint [p_off .. p_off+c) slice in strict rank order!
extern "C" __global__ void __launch_bounds__(256)
k_quma_router_topk_dedup_prefill(QumaRouterTopKArgs args) {
    const int tid    = threadIdx.x; // 0..255 (1 thread per expert!)
    const int wave64 = tid >> 6;    // 0..3
    const int lane64 = tid & 63;    // 0..63

    __shared__ int32_t s_top_id[64 * 8]; // 2048 B
    __shared__ float   s_top_w[64 * 8];  // 2048 B
    __shared__ int32_t s_wu[4];          // 16 B
    __shared__ int32_t s_wp[4];          // 16 B (total 4128 B)

    const float * __restrict__ logits        = reinterpret_cast<const float *>(args.logits_va);
    int32_t     * __restrict__ uniq_exp_id   = reinterpret_cast<int32_t     *>(args.uniq_exp_va);
    int32_t     * __restrict__ uniq_pair_off = reinterpret_cast<int32_t     *>(args.uniq_off_va);
    int32_t     * __restrict__ uniq_pair_cnt = reinterpret_cast<int32_t     *>(args.uniq_cnt_va);
    int32_t     * __restrict__ pair_tok      = reinterpret_cast<int32_t     *>(args.pair_tok_va);
    float       * __restrict__ pair_w        = reinterpret_cast<float       *>(args.pair_w_va);
    int32_t     * __restrict__ tok_pair_id   = reinterpret_cast<int32_t     *>(args.tok_pid_va);
    int32_t     * __restrict__ out_n_uniq    = reinterpret_cast<int32_t     *>(args.n_uniq_va);

    const int N  = (args.N <= 64u) ? (int) args.N : 64;
    const int SK = (args.sk > 0u) ? (int) args.sk : 1;

    for (int tb = 0; tb < N; tb += 4) {
        const int t = tb + wave64;
        if (t < N) {
            float r0, r1, r2, r3;
            if (SK == 1) {
                const float * row = logits + (size_t) t * 256;
                r0 = row[  0 + lane64];
                r1 = row[ 64 + lane64];
                r2 = row[128 + lane64];
                r3 = row[192 + lane64];
            } else {
                r0 = 0.0f; r1 = 0.0f; r2 = 0.0f; r3 = 0.0f;
                for (int sk = 0; sk < SK; ++sk) {
                    const float * row = logits + ((size_t) sk * N + t) * 256;
                    r0 += row[  0 + lane64];
                    r1 += row[ 64 + lane64];
                    r2 += row[128 + lane64];
                    r3 += row[192 + lane64];
                }
            }
            const float mx = wave64_max(fmaxf(fmaxf(r0, r1), fmaxf(r2, r3)));
            r0 = expf(r0 - mx); r1 = expf(r1 - mx);
            r2 = expf(r2 - mx); r3 = expf(r3 - mx);
            const float inv = 1.0f / fmaxf(wave64_sum((r0 + r1) + (r2 + r3)), 1e-30f);
            r0 *= inv; r1 *= inv; r2 *= inv; r3 *= inv;

            float wsum = 0.0f;
            #pragma unroll
            for (int sel = 0; sel < 8; ++sel) {
                float bv = r0; int bi = 0 + lane64;
                if (r1 > bv) { bv = r1; bi =  64 + lane64; }
                if (r2 > bv) { bv = r2; bi = 128 + lane64; }
                if (r3 > bv) { bv = r3; bi = 192 + lane64; }
                #pragma unroll
                for (int off = 32; off > 0; off >>= 1) {
                    const float ov = __shfl_xor(bv, off, 64);
                    const int   oi = __shfl_xor(bi, off, 64);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane64 == 0) {
                    s_top_id[t * 8 + sel] = bi;
                    s_top_w[t * 8 + sel]  = bv;
                    wsum += bv;
                }
                if ((bi & 63) == lane64) {
                    const int wk = bi >> 6;
                    if (wk == 0) r0 = -2.0f;
                    else if (wk == 1) r1 = -2.0f;
                    else if (wk == 2) r2 = -2.0f;
                    else r3 = -2.0f;
                }
            }
            if (lane64 == 0) {
                const float iw = (wsum > 0.0f) ? (1.0f / wsum) : 0.125f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) s_top_w[t * 8 + k] *= iw;
            }
        }
    }
    __syncthreads();

    const int tot_p = N * 8;
    int c = 0;
    for (int i = 0; i < tot_p; ++i) {
        if (s_top_id[i] == tid) ++c;
    }
    const int has_e  = (c > 0) ? 1 : 0;
    const int u_in_w = wave64_excl_prefix_sum(has_e, lane64);
    const int p_in_w = wave64_excl_prefix_sum(c,     lane64);
    if (lane64 == 63) {
        s_wu[wave64] = u_in_w + has_e;
        s_wp[wave64] = p_in_w + c;
    }
    __syncthreads();

    int u_base = 0, p_base = 0;
    for (int w = 0; w < wave64; ++w) {
        u_base += s_wu[w];
        p_base += s_wp[w];
    }
    const int u_idx = u_base + u_in_w;
    const int p_off = p_base + p_in_w;
    if (tid == 0) {
        out_n_uniq[0] = s_wu[0] + s_wu[1] + s_wu[2] + s_wu[3];
    }
    if (c > 0) {
        uniq_exp_id[u_idx]   = tid;
        uniq_pair_off[u_idx] = p_off;
        uniq_pair_cnt[u_idx] = c;
        int pid = p_off;
        for (int i = 0; i < tot_p; ++i) {
            if (s_top_id[i] == tid) {
                pair_tok[pid]  = i >> 3;
                pair_w[pid]    = s_top_w[i];
                tok_pair_id[i] = pid;
                ++pid;
            }
        }
    }
}

// 2-Barrier Native Wave64 FWHT-256 + Group-256 Normalized FP16 Quantizer (h=1..32 in registers!)
extern "C" __global__ void __launch_bounds__(256)
k_quma_fwht256_quant_f16(QumaFwhtQuantArgs args) {
    const int grp    = blockIdx.x;
    const int row    = blockIdx.y;
    const int tid    = threadIdx.x;
    const int wave64 = tid >> 6; // 0..3
    const int lane64 = tid & 63;

    __shared__ float s_a[256];
    __shared__ float s_w[4];

    const float * __restrict__ x_in  = reinterpret_cast<const float *>(args.x_in_va);
    const float * __restrict__ signs = reinterpret_cast<const float *>(args.signs_va);
    __half      * __restrict__ x_f16 = reinterpret_cast<__half      *>(args.x_f16_va);
    float       * __restrict__ x_sc  = reinterpret_cast<float       *>(args.x_sc_va);

    float v = x_in[(size_t) row * args.K + grp * 256 + tid] * signs[grp * 256 + tid];

    // Stages h = 1, 2, 4, 8, 16, 32 all execute inside Wave64 registers (0 LDS, 0 barriers!)
    #pragma unroll
    for (int h = 1; h <= 32; h <<= 1) {
        const float b = __shfl_xor(v, h, 64);
        v = (lane64 & h) ? (b - v) : (v + b);
    }
    s_a[tid] = v;
    __syncthreads();
    {
        // Fused h=64 & h=128 4-point Hadamard in registers (1 barrier total, 0 s_b LDS!)
        const float a0 = s_a[lane64];
        const float a1 = s_a[lane64 + 64];
        const float a2 = s_a[lane64 + 128];
        const float a3 = s_a[lane64 + 192];
        const float u0 = (wave64 & 1) ? (a0 - a1) : (a0 + a1);
        const float u1 = (wave64 & 1) ? (a2 - a3) : (a2 + a3);
        v = ((wave64 & 2) ? (u0 - u1) : (u0 + u1)) * 0.0625f; // 1 / sqrt(256)
    }

    const float am = wave64_max(fabsf(v));
    if (lane64 == 0) s_w[wave64] = am;
    __syncthreads();
    const float m = fmaxf(fmaxf(s_w[0], s_w[1]), fmaxf(s_w[2], s_w[3]));
    if (tid == 0) {
        x_sc[(size_t) row * (args.K >> 8) + grp] = m * args.vp_scale;
    }
    const float inv = (m > 0.0f) ? (1.0f / m) : 0.0f;
    x_f16[(size_t) row * args.K + grp * 256 + tid] = __float2half(v * inv);
}

// Vectorized float4 deterministic Top-8 reduction: Grid (8, N, 1), Block (64, 1, 1) -> 4x fewer memory ops!
extern "C" __global__ void __launch_bounds__(64)
k_quma_moe_reduce_det(QumaMoeReduceDetArgs args) {
    const int d4  = blockIdx.x * 64 + threadIdx.x; // 0..511 (512 float4 = 2048 floats)
    const int tok = blockIdx.y;
    if (d4 >= 512 || tok >= (int) args.N) return;
    const float4  * __restrict__ y_pairs = reinterpret_cast<const float4  *>(args.y_pairs_va);
    const int32_t * __restrict__ tp      = reinterpret_cast<const int32_t *>(args.tok_pid_va) + (size_t) tok * 8;
    float4        * __restrict__ y_out   = reinterpret_cast<float4        *>(args.y_out_va)   + (size_t) tok * 512;
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float4 p = y_pairs[(size_t) tp[k] * 512 + d4];
        sum.x += p.x; sum.y += p.y; sum.z += p.z; sum.w += p.w;
    }
    y_out[d4] = sum;
}

// ============================================================================
// 7. SHARED EXPERT REDUCE+SwiGLU+QUANT, FUSED GATE+HC_POST, ARGMAX & MTP
// ============================================================================
extern "C" __global__ void __launch_bounds__(256)
k_quma_shexp_reduce_sk4(QumaShexpReduceArgs args) {
    const int tok    = blockIdx.y;
    const int half_w = threadIdx.x >> 5; // 0..7
    const int lane32 = threadIdx.x & 31;
    const int g      = blockIdx.x * 8 + half_w; // 0..15
    const int col    = g * 32 + lane32;         // 0..511

    const float * __restrict__ ypart = reinterpret_cast<const float *>(args.splitk_va);
    __half      * __restrict__ xf16  = reinterpret_cast<__half      *>(args.x_f16_va);
    float       * __restrict__ xsc   = reinterpret_cast<float       *>(args.x_sc_va);

    float vg = 0.0f, vu = 0.0f;
    for (uint32_t sk = 0; sk < args.sk; ++sk) {
        const size_t base = ((size_t) sk * args.N + tok) * 1024;
        vg += ypart[base + col];
        vu += ypart[base + 512 + col];
    }
    const float v = q_silu(vg) * vu;
    quant_g32_sub32(v, xf16 + (size_t) tok * 512 + g * 32, xsc + (size_t) tok * 16 + g, lane32);
}

// Vectorized float4 Shared Expert Gate + MoE Add + HC Post (2 float4 iters instead of 8 scalar iters!)
extern "C" __global__ void __launch_bounds__(256)
k_quma_shexp_gate_hc_post(QumaShexpGateHcPostArgs args) {
    const int t      = blockIdx.y;
    const int tid    = threadIdx.x;
    const int wave64 = tid >> 6; // 0..3
    const int lane64 = tid & 63;

    __shared__ float s_w[4];

    const float4 * __restrict__ xp = reinterpret_cast<const float4 *>(args.x_in_va)      + (size_t) t * 512;
    const float4 * __restrict__ gw = reinterpret_cast<const float4 *>(args.gate_w_va);
    const float4 * __restrict__ sp = reinterpret_cast<const float4 *>(args.shexp_out_va) + (size_t) t * 512;
    const float4 * __restrict__ mp = reinterpret_cast<const float4 *>(args.moe_out_va)   + (size_t) t * 512;
    const float  * __restrict__ ip = reinterpret_cast<const float  *>(args.inj_va)       + (size_t) t * 4;
    float4       * __restrict__ rp = reinterpret_cast<float4       *>(args.res_hc_va)    + (size_t) t * 2048;

    float dot = 0.0f;
    #pragma unroll
    for (int i = tid; i < 512; i += 256) {
        const float4 x = xp[i];
        const float4 w = gw[i];
        dot += (x.x * w.x + x.y * w.y) + (x.z * w.z + x.w * w.w);
    }
    dot = wave64_sum(dot);
    if (lane64 == 0) s_w[wave64] = dot;
    __syncthreads();
    if (tid == 0) s_w[0] = q_sigmoid(s_w[0] + s_w[1] + s_w[2] + s_w[3]);
    __syncthreads();

    const float g  = s_w[0];
    const float w0 = 2.0f * q_sigmoid(ip[0] * 0.25f);
    const float w1 = 2.0f * q_sigmoid(ip[1] * 0.25f);
    const float w2 = 2.0f * q_sigmoid(ip[2] * 0.25f);
    const float w3 = 2.0f * q_sigmoid(ip[3] * 0.25f);

    #pragma unroll
    for (int i = tid; i < 512; i += 256) {
        const float4 s4 = sp[i];
        const float4 m4 = mp[i];
        const float4 bo = make_float4(m4.x + g * s4.x, m4.y + g * s4.y, m4.z + g * s4.z, m4.w + g * s4.w);
        float4 r0 = rp[0 * 512 + i];
        float4 r1 = rp[1 * 512 + i];
        float4 r2 = rp[2 * 512 + i];
        float4 r3 = rp[3 * 512 + i];
        r0.x += bo.x * w0; r0.y += bo.y * w0; r0.z += bo.z * w0; r0.w += bo.w * w0;
        r1.x += bo.x * w1; r1.y += bo.y * w1; r1.z += bo.z * w1; r1.w += bo.w * w1;
        r2.x += bo.x * w2; r2.y += bo.y * w2; r2.z += bo.z * w2; r2.w += bo.w * w2;
        r3.x += bo.x * w3; r3.y += bo.y * w3; r3.z += bo.z * w3; r3.w += bo.w * w3;
        rp[0 * 512 + i] = r0;
        rp[1 * 512 + i] = r1;
        rp[2 * 512 + i] = r2;
        rp[3 * 512 + i] = r3;
    }
}

extern "C" __global__ void __launch_bounds__(256)
k_quma_argmax_vocab(QumaArgmaxArgs args) {
    const int tok    = blockIdx.x;
    const int tid    = threadIdx.x;
    const int wave64 = tid >> 6; // 0..3
    const int lane64 = tid & 63;

    __shared__ float   s_mv[4];
    __shared__ int32_t s_mi[4];

    const float * __restrict__ row     = reinterpret_cast<const float *>(args.logits_va) + (size_t) tok * args.V;
    int32_t     * __restrict__ out_id  = reinterpret_cast<int32_t     *>(args.out_id_va);
    float       * __restrict__ out_val = reinterpret_cast<float       *>(args.out_val_va);

    float bv = -INFINITY;
    int   bi = 0;
    for (int i = tid; i < (int) args.V; i += 256) {
        const float v = row[i];
        if (v > bv) { bv = v; bi = i; }
    }
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        const float ov = __shfl_xor(bv, off, 64);
        const int   oi = __shfl_xor(bi, off, 64);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane64 == 0) { s_mv[wave64] = bv; s_mi[wave64] = bi; }
    __syncthreads();
    if (tid == 0) {
        float fv = s_mv[0]; int fi = s_mi[0];
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            if (s_mv[w] > fv || (s_mv[w] == fv && s_mi[w] < fi)) { fv = s_mv[w]; fi = s_mi[w]; }
        }
        out_id[tok] = fi;
        if (out_val) out_val[tok] = fv;
    }
}

// Native blk.40 Fast-MTP Prologue (exact parity with llama.cpp qwen4exp.cpp::graph_mtp):
//   e_norm = rms_norm(embd[2048], enorm[2048])
//   h_norm = rms_norm(h_flat[8192], hnorm[8192])  [1 RMS over full 8192 hc_dim!]
//   concat [e_norm ; h_norm[s]] -> [4*N, 4096] -> G=32 group-normalized FP16 for eh_proj [2048, 4096]!
//   Grid: (4 streams, N, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256)
k_quma_mtp_prologue(QumaMtpPrologueArgs args) {
    const int s      = blockIdx.x; // 0..3 stream
    const int tok    = blockIdx.y;
    const int tid    = threadIdx.x;
    const int wave64 = tid >> 6;   // 0..3
    const int half_w = tid >> 5;   // 0..7
    const int lane32 = tid & 31;
    const int lane64 = tid & 63;

    __shared__ float s_we[4];
    __shared__ float s_wh[4];

    const float * __restrict__ embd  = reinterpret_cast<const float *>(args.embd_va)   + (size_t) tok * 2048;
    const float * __restrict__ hflat = reinterpret_cast<const float *>(args.h_flat_va) + (size_t) tok * 8192;
    const float * __restrict__ enorm = reinterpret_cast<const float *>(args.enorm_va);
    const float * __restrict__ hnorm = reinterpret_cast<const float *>(args.hnorm_va);

    const size_t row = (size_t) tok * 4 + s;
    __half * __restrict__ dst_f16 = reinterpret_cast<__half *>(args.eh_f16_va) + row * 4096;
    float  * __restrict__ dst_sc  = reinterpret_cast<float  *>(args.eh_sc_va)  + row * 128;

    // 1. RMS over embd[2048] + full-8192 RMS over hflat[8192]
    float se = 0.0f;
    for (int i = tid; i < 2048; i += 256) {
        const float v = embd[i];
        se += v * v;
    }
    float sh = 0.0f;
    for (int i = tid; i < 8192; i += 256) {
        const float v = hflat[i];
        sh += v * v;
    }
    se = wave64_sum(se);
    sh = wave64_sum(sh);
    if (lane64 == 0) { s_we[wave64] = se; s_wh[wave64] = sh; }
    __syncthreads();
    if (tid == 0) {
        s_we[0] = rsqrtf((s_we[0] + s_we[1] + s_we[2] + s_we[3]) * (1.0f / 2048.0f) + args.rms_eps);
        s_wh[0] = rsqrtf((s_wh[0] + s_wh[1] + s_wh[2] + s_wh[3]) * (1.0f / 8192.0f) + args.rms_eps);
    }
    __syncthreads();
    const float inv_e = s_we[0];
    const float inv_h = s_wh[0];

    // 2. Normalize & quantize e_norm -> cols 0..2047 (groups 0..63) and h_norm[s] -> cols 2048..4095 (groups 64..127)
    const float * hs  = hflat + (size_t) s * 2048;
    const float * hwn = hnorm + (size_t) s * 2048;
    #pragma unroll
    for (int gp = 0; gp < 8; ++gp) {
        const int lg = half_w * 8 + gp; // 0..63
        const int i  = lg * 32 + lane32;
        const float ev = embd[i] * inv_e * enorm[i];
        const float hv = hs[i]   * inv_h * hwn[i];
        quant_g32_sub32(ev, dst_f16 + lg * 32,          dst_sc + lg,      lane32);
        quant_g32_sub32(hv, dst_f16 + 2048 + lg * 32,   dst_sc + 64 + lg, lane32);
    }
}

// ============================================================================
// 8. NATIVE DFLASH2 PARALLEL BLOCK DRAFTER KERNELS (WAVE64, 0 SPILLS, 0 ATOMICS)
// ============================================================================
// 8.1 Copy target pre-attn d_mixed [N, 2048] -> d_tap_feats [N, n_taps*2048] (float4, 8 WGs x 1 Wave64)
extern "C" __global__ void __launch_bounds__(64)
k_quma_df2_tap_copy(QumaDf2TapCopyArgs args) {
    const int d4  = blockIdx.x * 64 + threadIdx.x; // 0..511 (2048 floats)
    const int tok = blockIdx.y;
    if (d4 >= 512 || tok >= (int) args.N) return;
    const float4 * __restrict__ src = reinterpret_cast<const float4 *>(args.mixed_va) + (size_t) tok * 512;
    float4       * __restrict__ dst = reinterpret_cast<float4       *>(args.tap_feats_va)
                                    + ((size_t) tok * args.n_taps + args.tap_k) * 512;
    dst[d4] = src[d4];
}

// 8.2 Gather accepted tree rows path[0..n_acc-1] from tap_src [N, 10240] -> tap_dst [n_acc, 10240]
extern "C" __global__ void __launch_bounds__(64)
k_quma_df2_gather_tap_rows(QumaDf2GatherTapArgs args) {
    const int c4 = blockIdx.x * 64 + threadIdx.x; // 0..2559 (10240 floats = 40 * 64 float4)
    const int k  = blockIdx.y;
    if (c4 >= 2560 || k >= (int) args.n_acc) return;
    const int32_t * __restrict__ path = reinterpret_cast<const int32_t *>(args.path_va);
    const int src_tok = path[k];
    const float4 * __restrict__ src = reinterpret_cast<const float4 *>(args.tap_src_va) + (size_t) src_tok * 2560;
    float4       * __restrict__ dst = reinterpret_cast<float4       *>(args.tap_dst_va) + (size_t) k * 2560;
    dst[c4] = src[c4];
}

// 8.3 Direct RMSNorm(X[N,2048], W[2048]) + optional FP32 Y + optional G=32 FP16 quant (4 Wave64s = 8 half-waves)
extern "C" __global__ void __launch_bounds__(256)
k_quma_df2_rmsnorm_quant_g32(QumaDf2RmsNormQuantArgs args) {
    const int tok    = blockIdx.x;
    const int tid    = threadIdx.x; // 0..255
    const int wave64 = tid >> 6;    // 0..3
    const int half_w = tid >> 5;    // 0..7
    const int lane32 = tid & 31;
    const int lane64 = tid & 63;

    __shared__ float s_w[4];

    const float * __restrict__ xp   = reinterpret_cast<const float *>(args.x_va) + (size_t) tok * 2048;
    const float * __restrict__ wn   = reinterpret_cast<const float *>(args.w_va);
    float       * __restrict__ yp   = args.y_va     ? (reinterpret_cast<float  *>(args.y_va)     + (size_t) tok * 2048) : nullptr;
    __half      * __restrict__ xf16 = args.x_f16_va ? (reinterpret_cast<__half *>(args.x_f16_va) + (size_t) tok * 2048) : nullptr;
    float       * __restrict__ xsc  = args.x_sc_va  ? (reinterpret_cast<float  *>(args.x_sc_va)  + (size_t) tok * 64)   : nullptr;

    float r_v[8];
    float ss = 0.0f;
    #pragma unroll
    for (int gp = 0; gp < 8; ++gp) {
        const int i = (half_w * 8 + gp) * 32 + lane32;
        const float v = xp[i];
        r_v[gp] = v;
        ss += v * v;
    }
    ss = wave64_sum(ss);
    if (lane64 == 0) s_w[wave64] = ss;
    __syncthreads();
    if (tid == 0) {
        s_w[0] = rsqrtf((s_w[0] + s_w[1] + s_w[2] + s_w[3]) * (1.0f / 2048.0f) + args.rms_eps);
    }
    __syncthreads();
    const float inv = s_w[0];

    #pragma unroll 1
    for (int gp = 0; gp < 8; ++gp) {
        const int g = half_w * 8 + gp; // 0..63
        const int i = g * 32 + lane32;
        const float nv = r_v[gp] * inv * wn[i];
        if (yp) yp[i] = nv;
        if (xf16 && xsc) quant_g32_sub32(nv, xf16 + g * 32, xsc + g, lane32);
    }
}

// 8.4 Fused DFlash2 2-tap dynamic input conv (side=0, group=16) + optional FP32 out & optional G=32 FP16 quant
extern "C" __global__ void __launch_bounds__(256)
k_quma_df2_conv_in_quant_g32(QumaDf2ConvInQuantArgs args) {
    const int half_w = threadIdx.x >> 5; // 0..7
    const int lane32 = threadIdx.x & 31;
    const int g      = blockIdx.x * 8 + half_w; // 0..63
    const int d      = g * 32 + lane32;         // 0..2047
    const int tok    = blockIdx.y;
    const int cgrp   = d >> 4;                  // 0..127

    const float * __restrict__ hidden = reinterpret_cast<const float *>(args.hidden_va);
    const float * __restrict__ dyn    = reinterpret_cast<const float *>(args.dyn_va);
    const float * __restrict__ base   = reinterpret_cast<const float *>(args.base_va);

    const float w0 = dyn[(size_t) tok * 512 + 0 * 128 + cgrp] + base[0 * 2048 + d];
    const float w1 = dyn[(size_t) tok * 512 + 1 * 128 + cgrp] + base[1 * 2048 + d];
    const float v0 = hidden[(size_t) tok * 2048 + d];
    const float v1 = (tok > 0) ? hidden[(size_t)(tok - 1) * 2048 + d] : 0.0f;
    const float y  = w0 * v0 + w1 * v1;
    if (args.y_f32_va) {
        reinterpret_cast<float *>(args.y_f32_va)[(size_t) tok * 2048 + d] = y;
    }
    if (args.x_f16_va && args.x_sc_va) {
        __half * __restrict__ xf16 = reinterpret_cast<__half *>(args.x_f16_va);
        float  * __restrict__ xsc  = reinterpret_cast<float  *>(args.x_sc_va);
        quant_g32_sub32(y, xf16 + (size_t) tok * 2048 + g * 32, xsc + (size_t) tok * 64 + g, lane32);
    }
}

// 8.5 Fused DFlash2 2-tap dynamic output conv (side=1, group=16) + residual add (float4 vectorized!)
extern "C" __global__ void __launch_bounds__(64)
k_quma_df2_conv_out_res_add(QumaDf2ConvOutAddArgs args) {
    const int d4   = blockIdx.x * 64 + threadIdx.x; // 0..511 (2048 floats)
    const int tok  = blockIdx.y;
    if (d4 >= 512 || tok >= (int) args.B) return;
    const int cgrp = d4 >> 2; // 4 consecutive floats share 1 conv_group of 16!

    const float4 * __restrict__ hidden = reinterpret_cast<const float4 *>(args.hidden_va);
    const float  * __restrict__ dyn    = reinterpret_cast<const float  *>(args.dyn_va);
    const float4 * __restrict__ base   = reinterpret_cast<const float4 *>(args.base_va);
    const float4 * __restrict__ resid  = reinterpret_cast<const float4 *>(args.resid_va);
    float4       * __restrict__ out    = reinterpret_cast<float4       *>(args.out_va);

    const float d0 = dyn[(size_t) tok * 512 + 256 + 0 * 128 + cgrp];
    const float d1 = dyn[(size_t) tok * 512 + 256 + 1 * 128 + cgrp];
    const float4 b0 = base[1024 + 0 * 512 + d4]; // side=1 starts at float 4096 = float4 1024
    const float4 b1 = base[1024 + 1 * 512 + d4];
    const float4 v0 = hidden[(size_t) tok * 512 + d4];
    const float4 v1 = (tok > 0) ? hidden[(size_t)(tok - 1) * 512 + d4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 r  = resid[(size_t) tok * 512 + d4];
    out[(size_t) tok * 512 + d4] = make_float4(
        r.x + (d0 + b0.x) * v0.x + (d1 + b1.x) * v1.x,
        r.y + (d0 + b0.y) * v0.y + (d1 + b1.y) * v1.y,
        r.z + (d0 + b0.z) * v0.z + (d1 + b1.z) * v1.z,
        r.w + (d0 + b0.w) * v0.w + (d1 + b1.w) * v1.w);
}

// 8.6 Fused DFlash2 QK-Norm + 128-dim half-rotated RoPE + FP16 KV append (2 Wave64s = 128 threads!)
extern "C" __global__ void __launch_bounds__(128)
k_quma_df2_qk_norm_rope_kv(QumaDf2QkRopeKvArgs args) {
    const int b      = blockIdx.x; // 0..15=Q, 16..17=KV (or 0..1=KV in inject mode)
    const int tok    = blockIdx.y;
    const int tid    = threadIdx.x; // 0..127
    const int wave64 = tid >> 6;    // 0 or 1
    const int lane64 = tid & 63;

    const float   * __restrict__ qkv      = reinterpret_cast<const float   *>(args.qkv_va);
    const float   * __restrict__ w_qn     = reinterpret_cast<const float   *>(args.w_qn_va);
    const float   * __restrict__ w_kn     = reinterpret_cast<const float   *>(args.w_kn_va);
    const int32_t * __restrict__ d_kv_ctx = reinterpret_cast<const int32_t *>(args.kv_ctx_va);
    float         * __restrict__ q_out    = reinterpret_cast<float         *>(args.q_out_va);
    __half        * __restrict__ k_cache  = reinterpret_cast<__half        *>(args.k_cache_va);
    __half        * __restrict__ v_cache  = reinterpret_cast<__half        *>(args.v_cache_va);

    const int p = ((args.kv_imm >= 0) ? args.kv_imm : d_kv_ctx[0]) + tok;

    __shared__ float s_w[2];
    __shared__ float s_x[128];

    const bool is_q = (!args.is_inject) && (b < 16);
    const int  h    = args.is_inject ? b : (is_q ? b : (b - 16));
    const float * row = qkv + (size_t) tok * args.stride;
    const float * src = is_q ? (row + h * 128) : (row + args.k_off + h * 128);
    const float * wn  = is_q ? w_qn : w_kn;

    const float v = src[tid];
    const float ss = wave64_sum(v * v);
    if (lane64 == 0) s_w[wave64] = ss;
    __syncthreads();
    const float inv = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 128.0f) + args.rms_eps);
    s_x[tid] = v * inv * wn[tid];
    __syncthreads();

    const int pair = tid & 63;
    const float freq = 1.0f / powf(args.rope_theta, (float)(pair * 2) * (1.0f / 128.0f));
    float sn, cs;
    sincosf((float) p * freq, &sn, &cs);
    const float xa = s_x[pair];
    const float xb = s_x[pair + 64];
    const float val = (tid < 64) ? (xa * cs - xb * sn) : (xa * sn + xb * cs);

    if (is_q) {
        q_out[((size_t) tok * 16 + h) * 128 + tid] = val;
    } else if (!args.is_inject && args.draft_k_va != 0ULL) {
        // Alg-6: transient draft KV buffer (indexed by tok = 0..B-1 -> ZERO ring pollution!)
        __half * __restrict__ dk = reinterpret_cast<__half *>(args.draft_k_va);
        __half * __restrict__ dv = reinterpret_cast<__half *>(args.draft_v_va);
        const size_t dslot = ((size_t) tok * 2 + h) * 128 + tid;
        dk[dslot] = __float2half(val);
        dv[dslot] = __float2half(row[args.v_off + h * 128 + tid]);
    } else {
        // Alg-6: main circular ring (p & ring_mask when ring_mask != 0, else linear p)
        const uint32_t rp = (args.ring_mask != 0u) ? ((uint32_t) p & args.ring_mask) : (uint32_t) p;
        const size_t slot = ((size_t) rp * 2 + h) * 128 + tid;
        k_cache[slot] = __float2half(val);
        v_cache[slot] = __float2half(row[args.v_off + h * 128 + tid]);
    }
}

// 8.7 Cooperative 4-Wave KV-Tiled Wave64 Online-Softmax GQA Attention (16 Q / 2 KV, head_dim=128)
//   Grid: (4, B, 1), Block: (256, 1, 1) [4 Wave64s/WG share 1 kvh -> 4x fewer KV loads!]
//   Alg-6: reads [kp_start .. kv_ctx) from circular ring k_cache/v_cache[kp & ring_mask] and
//          [kv_ctx .. kp_end) from transient draft_k/v[kp - kv_ctx] when draft_k_va != 0!
//   2048 B LDS (512B aligned, 10w/SIMD) + batched wave64_sum4 + 1-cycle hardware v_exp_f32!
extern "C" __global__ void __launch_bounds__(256)
k_quma_df2_gqa_attn(QumaDf2GqaArgs args) {
    const int wave64 = threadIdx.x >> 6; // 0..3
    const int lane64 = threadIdx.x & 63; // 0..63 (2 elems/lane -> 128 head_dim!)
    const int qh     = blockIdx.x * 4 + wave64; // 0..15
    const int tok    = blockIdx.y;
    const int kvh    = qh >> 3; // 0 or 1 (UNIFORM across all 4 waves in WG!)

    __shared__ uint32_t s_k[4][64]; // 1024 B
    __shared__ uint32_t s_v[4][64]; // 1024 B (total 2048 B, 512B aligned)

    const float   * __restrict__ q_in     = reinterpret_cast<const float   *>(args.q_in_va);
    QUMA_CGLOBAL(uint32_t)       k_u32    = reinterpret_cast<QUMA_CGLOBAL(uint32_t)>(args.k_cache_va);
    QUMA_CGLOBAL(uint32_t)       v_u32    = reinterpret_cast<QUMA_CGLOBAL(uint32_t)>(args.v_cache_va);
    QUMA_CGLOBAL(uint32_t)       dk_u32   = reinterpret_cast<QUMA_CGLOBAL(uint32_t)>(args.draft_k_va);
    QUMA_CGLOBAL(uint32_t)       dv_u32   = reinterpret_cast<QUMA_CGLOBAL(uint32_t)>(args.draft_v_va);
    const int32_t * __restrict__ d_kv_ctx = reinterpret_cast<const int32_t *>(args.kv_ctx_va);
    float         * __restrict__ out      = reinterpret_cast<float         *>(args.out_va);

    const int kv_ctx = d_kv_ctx[0];
    const float2 qv  = reinterpret_cast<const float2 *>(q_in + ((size_t) tok * 16 + qh) * 128)[lane64];
    const float scale = 0.0883883476f; // 1 / sqrt(128)

    const int q_pos    = kv_ctx + tok;
    int kp_start       = (args.swa > 0u && q_pos >= (int) args.swa) ? (q_pos - (int) args.swa + 1) : 0;
    const uint32_t rmask = args.ring_mask;
    if (rmask != 0u) {
        const int ring_min = kv_ctx - (int)(rmask + 1u);
        if (kp_start < ring_min) kp_start = ring_min;
    }
    const int kp_end   = args.causal ? (kv_ctx + tok + 1) : (kv_ctx + (int) args.B);
    const bool has_draft = (args.draft_k_va != 0ULL);

    float  m_max = -1e30f;
    float  l_sum = 0.0f;
    float2 o_acc = make_float2(0.0f, 0.0f);

    // 1. Cooperative 4-wave tiled scan over [kp_start .. kp_end) in steps of 4 KV tokens
    int kp = kp_start;
    for (; kp + 4 <= kp_end; kp += 4) {
        const int kpos = kp + wave64;
        if (!has_draft || kpos < kv_ctx) {
            const uint32_t rp = (rmask != 0u) ? ((uint32_t) kpos & rmask) : (uint32_t) kpos;
            const size_t slot = ((size_t) rp * 2 + kvh) * 64 + lane64;
            s_k[wave64][lane64] = k_u32[slot];
            s_v[wave64][lane64] = v_u32[slot];
        } else {
            const size_t slot = ((size_t)(kpos - kv_ctx) * 2 + kvh) * 64 + lane64;
            s_k[wave64][lane64] = dk_u32[slot];
            s_v[wave64][lane64] = dv_u32[slot];
        }
        __syncthreads();

        float d[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t ku = s_k[j][lane64];
            const float2 kf = __half22float2(*reinterpret_cast<const __half2 *>(&ku));
            d[j] = qv.x * kf.x + qv.y * kf.y;
        }
        wave64_sum4(d[0], d[1], d[2], d[3]);
        d[0] *= scale; d[1] *= scale; d[2] *= scale; d[3] *= scale;

        const float m_tile = fmaxf(fmaxf(d[0], d[1]), fmaxf(d[2], d[3]));
        const float m_new  = fmaxf(m_max, m_tile);
        const float alpha  = q_expf_fast(m_max - m_new);
        const float p0     = q_expf_fast(d[0] - m_new);
        const float p1     = q_expf_fast(d[1] - m_new);
        const float p2     = q_expf_fast(d[2] - m_new);
        const float p3     = q_expf_fast(d[3] - m_new);

        o_acc.x *= alpha;
        o_acc.y *= alpha;
        const float ps[4] = { p0, p1, p2, p3 };
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t vu = s_v[j][lane64];
            const float2 vf = __half22float2(*reinterpret_cast<const __half2 *>(&vu));
            const float pj = ps[j];
            o_acc.x = __builtin_fmaf(pj, vf.x, o_acc.x);
            o_acc.y = __builtin_fmaf(pj, vf.y, o_acc.y);
        }
        l_sum = l_sum * alpha + ((p0 + p1) + (p2 + p3));
        m_max = m_new;
        __syncthreads();
    }

    // 2. Remaining 0..3 tail KV tokens
    for (; kp < kp_end; ++kp) {
        uint32_t ku, vu;
        if (!has_draft || kp < kv_ctx) {
            const uint32_t rp = (rmask != 0u) ? ((uint32_t) kp & rmask) : (uint32_t) kp;
            const size_t slot = ((size_t) rp * 2 + kvh) * 64 + lane64;
            ku = k_u32[slot];
            vu = v_u32[slot];
        } else {
            const size_t slot = ((size_t)(kp - kv_ctx) * 2 + kvh) * 64 + lane64;
            ku = dk_u32[slot];
            vu = dv_u32[slot];
        }
        const float2  kf = __half22float2(*reinterpret_cast<const __half2 *>(&ku));
        const float dot  = qv.x * kf.x + qv.y * kf.y;
        const float sc   = wave64_sum(dot) * scale;

        const float m_new = fmaxf(m_max, sc);
        const float alpha = q_expf_fast(m_max - m_new);
        const float p     = q_expf_fast(sc - m_new);

        const float2  vf = __half22float2(*reinterpret_cast<const __half2 *>(&vu));
        o_acc.x = o_acc.x * alpha + p * vf.x;
        o_acc.y = o_acc.y * alpha + p * vf.y;
        l_sum   = l_sum * alpha + p;
        m_max   = m_new;
    }

    const float inv_l = 1.0f / fmaxf(l_sum, 1e-30f);
    reinterpret_cast<float2 *>(out + (size_t) tok * 2048 + qh * 128)[lane64] =
        make_float2(o_acc.x * inv_l, o_acc.y * inv_l);
}

// 8.8 Fused DFlash2 SwiGLU over fused [B, 12288] gate+up -> optional FP32 out & optional G=32 FP16 quant [B, 6144]
extern "C" __global__ void __launch_bounds__(256)
k_quma_df2_swiglu_quant_g32(QumaDf2SwiGluQuantArgs args) {
    const int half_w = threadIdx.x >> 5; // 0..7
    const int lane32 = threadIdx.x & 31;
    const int g      = blockIdx.x * 8 + half_w; // 0..191
    const int col    = g * 32 + lane32;         // 0..6143
    const int tok    = blockIdx.y;

    const float * __restrict__ row = reinterpret_cast<const float *>(args.gate_up_va) + (size_t) tok * 12288;
    const float v = q_silu(row[col]) * row[6144 + col];
    if (args.y_f32_va) {
        reinterpret_cast<float *>(args.y_f32_va)[(size_t) tok * 6144 + col] = v;
    }
    if (args.x_f16_va && args.x_sc_va) {
        __half * __restrict__ xf16 = reinterpret_cast<__half *>(args.x_f16_va);
        float  * __restrict__ xsc  = reinterpret_cast<float  *>(args.x_sc_va);
        quant_g32_sub32(v, xf16 + (size_t) tok * 6144 + g * 32, xsc + (size_t) tok * 192 + g, lane32);
    }
}

// 8.9 Zero-Spill 2-Stage Parallel Wave64 Top-16 over draft logits [A, V]
//   Stage 1: Grid (16, A, 1), Block (256, 1, 1) [4 Wave64s, pure scalar register top-4 -> 0 scratch!]
extern "C" __global__ void __launch_bounds__(256)
k_quma_df2_topk16_stage1(QumaDf2TopK16S1Args args) {
    const int chunk  = blockIdx.x; // 0..15
    const int tok    = blockIdx.y; // 0..A-1
    const int tid    = threadIdx.x;
    const int wave64 = tid >> 6;   // 0..3
    const int lane64 = tid & 63;

    __shared__ float   s_mv[4];
    __shared__ int32_t s_mi[4];
    __shared__ int32_t s_best_i;

    const int V     = (int) args.V;
    const int c_len = (V + 15) / 16;
    const int i0    = chunk * c_len;
    const int i1    = (i0 + c_len < V) ? (i0 + c_len) : V;

    float v0 = -INFINITY, v1 = -INFINITY, v2 = -INFINITY, v3 = -INFINITY;
    int   k0 = -1,        k1 = -1,        k2 = -1,        k3 = -1;

    const float * __restrict__ row = reinterpret_cast<const float *>(args.logits_va) + (size_t) tok * V;
    for (int i = i0 + tid; i < i1; i += 256) {
        const float v = row[i];
        if (v > v3) {
            if (v > v0) {
                v3 = v2; k3 = k2; v2 = v1; k2 = k1; v1 = v0; k1 = k0; v0 = v; k0 = i;
            } else if (v > v1) {
                v3 = v2; k3 = k2; v2 = v1; k2 = k1; v1 = v; k1 = i;
            } else if (v > v2) {
                v3 = v2; k3 = k2; v2 = v; k2 = i;
            } else {
                v3 = v; k3 = i;
            }
        }
    }

    int32_t * __restrict__ part_ids  = reinterpret_cast<int32_t *>(args.part_ids_va);
    float   * __restrict__ part_vals = reinterpret_cast<float   *>(args.part_vals_va);
    const size_t out_off = ((size_t) tok * 16 + chunk) * 16;

    for (int k = 0; k < 16; ++k) {
        float bv = v0;
        int   bi = (k0 >= 0) ? k0 : 0x7FFFFFFF;
        #pragma unroll
        for (int off = 32; off > 0; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 64);
            const int   oi = __shfl_xor(bi, off, 64);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane64 == 0) { s_mv[wave64] = bv; s_mi[wave64] = bi; }
        __syncthreads();
        if (tid == 0) {
            float fv = s_mv[0]; int fi = s_mi[0];
            #pragma unroll
            for (int w = 1; w < 4; ++w) {
                if (s_mv[w] > fv || (s_mv[w] == fv && s_mi[w] < fi)) { fv = s_mv[w]; fi = s_mi[w]; }
            }
            s_best_i = fi;
            part_ids[out_off + k]  = (fi >= 0 && fi < V) ? fi : 0;
            part_vals[out_off + k] = fv;
        }
        __syncthreads();
        if (k0 == s_best_i) {
            v0 = v1; k0 = k1;
            v1 = v2; k1 = k2;
            v2 = v3; k2 = k3;
            v3 = -INFINITY; k3 = -1;
        }
    }
}

// 8.10 Stage 2 Merge: Grid (A, 1, 1), Block (256, 1, 1) -> exact Top-16 per draft position
extern "C" __global__ void __launch_bounds__(256)
k_quma_df2_topk16_merge(QumaDf2TopK16MergeArgs args) {
    const int tok    = blockIdx.x;
    const int tid    = threadIdx.x;
    const int wave64 = tid >> 6;   // 0..3
    const int lane64 = tid & 63;

    __shared__ float   s_mv[4];
    __shared__ int32_t s_mi[4];
    __shared__ int32_t s_best_id;

    const int32_t * __restrict__ part_ids  = reinterpret_cast<const int32_t *>(args.part_ids_va);
    const float   * __restrict__ part_vals = reinterpret_cast<const float   *>(args.part_vals_va);
    int32_t       * __restrict__ out_ids   = reinterpret_cast<int32_t       *>(args.out_ids_va);
    float         * __restrict__ out_vals  = reinterpret_cast<float         *>(args.out_vals_va);

    float   v  = part_vals[(size_t) tok * 256 + tid];
    int32_t id = part_ids[(size_t) tok * 256 + tid];

    for (int k = 0; k < 16; ++k) {
        float bv = v;
        int   bi = id;
        #pragma unroll
        for (int off = 32; off > 0; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 64);
            const int   oi = __shfl_xor(bi, off, 64);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane64 == 0) { s_mv[wave64] = bv; s_mi[wave64] = bi; }
        __syncthreads();
        if (tid == 0) {
            float fv = s_mv[0]; int fi = s_mi[0];
            #pragma unroll
            for (int w = 1; w < 4; ++w) {
                if (s_mv[w] > fv || (s_mv[w] == fv && s_mi[w] < fi)) { fv = s_mv[w]; fi = s_mi[w]; }
            }
            s_best_id = fi;
            out_ids[(size_t) tok * 16 + k]  = fi;
            out_vals[(size_t) tok * 16 + k] = fv;
        }
        __syncthreads();
        if (id == s_best_id) v = -INFINITY;
    }
}
