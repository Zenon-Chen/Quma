#pragma once
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma C API Library — DLL-Safe DFlash2 Speculative Drafter (BF16 Safetensors / Q8_0 / Q4_0)
//
// Preserves 100% bit-exact GPU kernels and tree-builder math from Quma's quma_dflash2.cuh,
// hardened for persistent DLL hosting:
//   - Zero std::exit() / abort() / uncaught C++ exceptions (.at() eliminated)
//   - Zero stdout/stderr writes (uses structured QumaStatus + error buffer + optional log cb)
//   - UTF-8 -> UTF-16 CreateFileW for full Windows Unicode path support
//   - Bounds-checked GGUF & safetensors parsers + token-ID bounds checks
//   - Checked HIP calls + hipStreamCaptureModeThreadLocal + stream sync before graph destroy/teardown
//   - KV capacity allocated with +16 headroom (max_ctx >= target_max_ctx + 16)
#include "quma_host.h"
#include "quma_kernels.cuh"
#include "quma_capi.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdarg>
#include <cmath>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <chrono>
#include <thread>

// ============================================================================
// 引擎和 DFlash2 共用的日志接口。
// ============================================================================
struct QumaLogger {
    quma_log_callback cb = nullptr;
    void            * user_data = nullptr;
    int32_t           max_level = QUMA_LOG_WARN;
    bool              fallback_stderr = false;

    void logf(int32_t level, const char * fmt, ...) const {
        if (level <= QUMA_LOG_NONE || level > max_level) return;
        if (!cb && !fallback_stderr) return;
        char buf[1024];
        va_list ap;
        va_start(ap, fmt);
        std::vsnprintf(buf, sizeof(buf), fmt, ap);
        va_end(ap);
        buf[sizeof(buf) - 1] = '\0';
        if (cb) {
            cb(level, buf, user_data);
        } else if (fallback_stderr) {
            std::fprintf(stderr, "%s\n", buf);
        }
    }
};

static inline QumaStatus quma_hip_err(hipError_t e, const char * where, std::string & err_out) {
    if (e == hipSuccess) return QUMA_OK;
    char buf[384];
    std::snprintf(buf, sizeof(buf), "HIP error at %s: %s (%d)",
                  where ? where : "?", hipGetErrorString(e), (int) e);
    err_out = buf;
    return (e == hipErrorMemoryAllocation) ? QUMA_ERR_OUT_OF_MEMORY : QUMA_ERR_HIP_RUNTIME;
}

// ============================================================================
// 1. DFlash2 GPU Kernels (100% identical to Quma's quma_dflash2.cuh)
// ============================================================================
static __global__ void __launch_bounds__(256)
k_df2_rmsnorm_quant_g32(
        const float * __restrict__ X,
        const float * __restrict__ W,
        float       * __restrict__ Y,
        uint4       * __restrict__ X_lo4,
        uint4       * __restrict__ X_hi4,
        float2      * __restrict__ X_ds,
        float eps) {
    const int tok  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_w[8];

    const float * xp = X + (size_t) tok * 2048;
    float r_v[8];
    float ss = 0.0f;
    #pragma unroll
    for (int gp = 0; gp < 8; ++gp) {
        const int i = (wave * 8 + gp) * 32 + lane;
        const float v = xp[i];
        r_v[gp] = v;
        ss += v * v;
    }
    ss = quma_warp_sum(ss);
    if (lane == 0) s_w[wave] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_w[w];
        s_w[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float inv = s_w[0];
    float * yp = Y ? (Y + (size_t) tok * 2048) : nullptr;
    #pragma unroll
    for (int gp = 0; gp < 8; ++gp) {
        const int g = wave * 8 + gp;
        const int i = g * 32 + lane;
        const float nv = r_v[gp] * inv * W[i];
        if (yp) yp[i] = nv;
        quma_wave_quant_split4_g32(nv, X_lo4, X_hi4, X_ds, (size_t) tok * 64 + g, lane);
    }
}

static __global__ void __launch_bounds__(256)
k_df2_rmsnorm_quant_i8_g32(
        const float * __restrict__ X,
        const float * __restrict__ W,
        float       * __restrict__ Y,
        uint4       * __restrict__ X_q8,
        float       * __restrict__ X_sc,
        float eps, int gm_n = 0) {
    const int tok  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_w[8];

    const float * xp = X + (size_t) tok * 2048;
    float r_v[8];
    float ss = 0.0f;
    #pragma unroll
    for (int gp = 0; gp < 8; ++gp) {
        const int i = (wave * 8 + gp) * 32 + lane;
        const float v = xp[i];
        r_v[gp] = v;
        ss += v * v;
    }
    ss = quma_warp_sum(ss);
    if (lane == 0) s_w[wave] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_w[w];
        s_w[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float inv = s_w[0];
    float * yp = Y ? (Y + (size_t) tok * 2048) : nullptr;
    #pragma unroll
    for (int gp = 0; gp < 8; ++gp) {
        const int g = wave * 8 + gp;
        const int i = g * 32 + lane;
        const float nv = r_v[gp] * inv * W[i];
        if (yp) yp[i] = nv;
        if (X_q8) {
            const size_t dst_g = (gm_n > 0) ? ((size_t) g * gm_n + tok) : ((size_t) tok * 64 + g);
            quma_wave_quant_i8_g32(nv, X_q8, X_sc, dst_g, lane);
        }
    }
}

static __global__ void __launch_bounds__(256)
k_df2_conv_in_quant_g32(
        const float * __restrict__ hidden,
        const float * __restrict__ dyn,
        const float * __restrict__ base,
        uint4       * __restrict__ X_lo4,
        uint4       * __restrict__ X_hi4,
        float2      * __restrict__ X_ds) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g    = blockIdx.x * 8 + wave;
    const int d    = g * 32 + lane;
    const int tok  = blockIdx.y;
    const int cgrp = d >> 4;

    const float w0 = dyn[(size_t) tok * 512 + 0 * 256 + 0 * 128 + cgrp] + base[0 * 4096 + 0 * 2048 + d];
    const float w1 = dyn[(size_t) tok * 512 + 0 * 256 + 1 * 128 + cgrp] + base[0 * 4096 + 1 * 2048 + d];
    const float v0 = hidden[(size_t) tok * 2048 + d];
    const float v1 = (tok > 0) ? hidden[(size_t)(tok - 1) * 2048 + d] : 0.0f;
    const float y  = w0 * v0 + w1 * v1;
    quma_wave_quant_split4_g32(y, X_lo4, X_hi4, X_ds, (size_t) tok * 64 + g, lane);
}

static __global__ void __launch_bounds__(256)
k_df2_conv_in_quant_i8_g32(
        const float * __restrict__ hidden,
        const float * __restrict__ dyn,
        const float * __restrict__ base,
        uint4       * __restrict__ X_q8,
        float       * __restrict__ X_sc,
        int gm_n = 0) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g    = blockIdx.x * 8 + wave;
    const int d    = g * 32 + lane;
    const int tok  = blockIdx.y;
    const int cgrp = d >> 4;

    const float w0 = dyn[(size_t) tok * 512 + 0 * 256 + 0 * 128 + cgrp] + base[0 * 4096 + 0 * 2048 + d];
    const float w1 = dyn[(size_t) tok * 512 + 0 * 256 + 1 * 128 + cgrp] + base[0 * 4096 + 1 * 2048 + d];
    const float v0 = hidden[(size_t) tok * 2048 + d];
    const float v1 = (tok > 0) ? hidden[(size_t)(tok - 1) * 2048 + d] : 0.0f;
    const float y  = w0 * v0 + w1 * v1;
    const size_t dst_g = (gm_n > 0) ? ((size_t) g * gm_n + tok) : ((size_t) tok * 64 + g);
    quma_wave_quant_i8_g32(y, X_q8, X_sc, dst_g, lane);
}

static __global__ void __launch_bounds__(256)
k_df2_conv_out_res_add(
        const float * __restrict__ hidden,
        const float * __restrict__ dyn,
        const float * __restrict__ base,
        const float * __restrict__ resid,
        float       * __restrict__ out) {
    const int d    = blockIdx.x * 256 + threadIdx.x;
    const int tok  = blockIdx.y;
    const int cgrp = d >> 4;
    const float w0 = dyn[(size_t) tok * 512 + 1 * 256 + 0 * 128 + cgrp] + base[1 * 4096 + 0 * 2048 + d];
    const float w1 = dyn[(size_t) tok * 512 + 1 * 256 + 1 * 128 + cgrp] + base[1 * 4096 + 1 * 2048 + d];
    const float v0 = hidden[(size_t) tok * 2048 + d];
    const float v1 = (tok > 0) ? hidden[(size_t)(tok - 1) * 2048 + d] : 0.0f;
    out[(size_t) tok * 2048 + d] = resid[(size_t) tok * 2048 + d] + (w0 * v0 + w1 * v1);
}

static __global__ void __launch_bounds__(128)
k_df2_qk_norm_rope_kv_fused(
        const float   * __restrict__ qkv,
        int                          stride,
        int                          k_off,
        int                          v_off,
        const float   * __restrict__ w_qn,
        const float   * __restrict__ w_kn,
        const int32_t * __restrict__ d_kv_ctx,
        int                          kv_imm,
        float         * __restrict__ q_out,
        half          * __restrict__ k_cache,
        half          * __restrict__ v_cache,
        float eps, float rope_theta, int is_inject, int kv_ring_mask = 0) {
    const int b   = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;
    const int p   = ((kv_imm >= 0) ? kv_imm : d_kv_ctx[0]) + tok;

    __shared__ float s_w[4];
    __shared__ float s_x[128];

    const bool is_q = (!is_inject) && (b < 16);
    const int  h    = is_inject ? b : (is_q ? b : (b - 16));
    const float * row = qkv + (size_t) tok * stride;
    const float * src = is_q ? (row + h * 128) : (row + k_off + h * 128);
    const float * wn  = is_q ? w_qn : w_kn;

    const float v = src[tid];
    float ss = quma_warp_sum(v * v);
    if ((tid & 31) == 0) s_w[tid >> 5] = ss;
    __syncthreads();
    const float inv = rsqrtf((s_w[0] + s_w[1] + s_w[2] + s_w[3]) * (1.0f / 128.0f) + eps);
    s_x[tid] = v * inv * wn[tid];
    __syncthreads();

    const int pair = tid & 63;
    const float freq = 1.0f / powf(rope_theta, (float)(pair * 2) * (1.0f / 128.0f));
    const float ang  = (float) p * freq;
    float sn, cs;
    sincosf(ang, &sn, &cs);
    const float xa = s_x[pair];
    const float xb = s_x[pair + 64];
    const float val = (tid < 64) ? (xa * cs - xb * sn) : (xa * sn + xb * cs);

    if (is_q) {
        q_out[((size_t) tok * 16 + h) * 128 + tid] = val;
    } else {
        const int p_slot = (kv_ring_mask > 0) ? (p & kv_ring_mask) : p;
        const size_t slot = ((size_t) p_slot * 2 + h) * 128 + tid;
        k_cache[slot] = __float2half(val);
        v_cache[slot] = __float2half(row[v_off + h * 128 + tid]);
    }
}

static __global__ void __launch_bounds__(128)
k_df2_gqa_attn(
        const float   * __restrict__ q_in,
        const half    * __restrict__ k_cache,
        const half    * __restrict__ v_cache,
        const int32_t * __restrict__ d_kv_ctx,
        float         * __restrict__ out,
        int B, int swa, int causal, int kv_ring_mask = 0) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int qh   = blockIdx.x * 4 + wave;
    const int tok  = blockIdx.y;
    const int kvh  = qh >> 3;
    const int kv_ctx = d_kv_ctx[0];

    const float4 qv = ((const float4 *)(q_in + ((size_t) tok * 16 + qh) * 128))[lane];
    const float scale = 0.0883883476f;

    const int q_pos    = kv_ctx + tok;
    const int kp_start = (swa > 0 && q_pos >= swa) ? (q_pos - swa + 1) : 0;
    const int kp_end   = causal ? (kv_ctx + tok + 1) : (kv_ctx + B);

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float4 o_acc = make_float4(0, 0, 0, 0);

    for (int kp = kp_start; kp < kp_end; ++kp) {
        const int k_slot = (kv_ring_mask > 0) ? (kp & kv_ring_mask) : kp;
        const uint2 kv = ((const uint2 *)(k_cache + ((size_t) k_slot * 2 + kvh) * 128))[lane];
        const float2 kf0 = __half22float2(*reinterpret_cast<const half2 *>(&kv.x));
        const float2 kf1 = __half22float2(*reinterpret_cast<const half2 *>(&kv.y));
        const float dot = qv.x * kf0.x + qv.y * kf0.y + qv.z * kf1.x + qv.w * kf1.y;
        const float sc  = quma_warp_sum(dot) * scale;

        const float m_new = fmaxf(m_max, sc);
        const float alpha = expf(m_max - m_new);
        const float p     = expf(sc - m_new);
        const uint2 vv = ((const uint2 *)(v_cache + ((size_t) k_slot * 2 + kvh) * 128))[lane];
        const float2 vf0 = __half22float2(*reinterpret_cast<const half2 *>(&vv.x));
        const float2 vf1 = __half22float2(*reinterpret_cast<const half2 *>(&vv.y));
        o_acc.x = o_acc.x * alpha + p * vf0.x;
        o_acc.y = o_acc.y * alpha + p * vf0.y;
        o_acc.z = o_acc.z * alpha + p * vf1.x;
        o_acc.w = o_acc.w * alpha + p * vf1.y;
        l_sum = l_sum * alpha + p;
        m_max = m_new;
    }
    const float inv_l = 1.0f / fmaxf(l_sum, 1e-30f);
    ((float4 *)(out + (size_t) tok * 2048 + qh * 128))[lane] =
        make_float4(o_acc.x * inv_l, o_acc.y * inv_l, o_acc.z * inv_l, o_acc.w * inv_l);
}

// RDNA 2 Shared-KV 8-Q-Head LDS FlashDecoding (grid = dim3(2, ceil(B/QT)), block = 256)
template<int QT>
static __global__ void __launch_bounds__(256)
k_df2_gqa_attn_shared_kv(
        const float   * __restrict__ q_in,
        const half    * __restrict__ k_cache,
        const half    * __restrict__ v_cache,
        const int32_t * __restrict__ d_kv_ctx,
        float         * __restrict__ out,
        int B, int swa, int causal, int kv_ring_mask = 0) {
    const int kvh     = blockIdx.x;
    const int tok_blk = blockIdx.y;
    const int wave    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int qh      = kvh * 8 + wave;
    const int kv_ctx  = d_kv_ctx[0];

    const int tok0 = tok_blk * QT;
    const int cnt  = (tok0 + QT <= B) ? QT : (B - tok0);

    float4 qv[QT];
    float4 o_acc[QT];
    float  m_max[QT], l_sum[QT];
    #pragma unroll
    for (int r = 0; r < QT; ++r) {
        if (r < cnt) qv[r] = ((const float4 *)(q_in + ((size_t)(tok0 + r) * 16 + qh) * 128))[lane];
        else         qv[r] = make_float4(0, 0, 0, 0);
        o_acc[r] = make_float4(0, 0, 0, 0);
        m_max[r] = -1e30f;
        l_sum[r] = 0.0f;
    }

    const float scale_log2e = 0.0883883476f * 1.4426950408889634f;
    const int kp_start = (swa > 0 && (kv_ctx + tok0) >= swa) ? (kv_ctx + tok0 - swa + 1) : 0;
    const int kp_end   = causal ? (kv_ctx + tok0 + cnt) : (kv_ctx + B);

    __shared__ uint2 s_k[8][32];
    __shared__ uint2 s_v[8][32];

    #pragma unroll 1
    for (int kp0 = kp_start; kp0 < kp_end; kp0 += 8) {
        const int t_cnt = (kp0 + 8 <= kp_end) ? 8 : (kp_end - kp0);
        if (wave < t_cnt) {
            const int kps = (kv_ring_mask > 0) ? ((kp0 + wave) & kv_ring_mask) : (kp0 + wave);
            const size_t base = ((size_t) kps * 2 + kvh) * 128;
            s_k[wave][lane] = ((const uint2 *)(k_cache + base))[lane];
            s_v[wave][lane] = ((const uint2 *)(v_cache + base))[lane];
        }
        __syncthreads();

        const bool all_valid = (!causal || (kp0 + t_cnt <= kv_ctx + tok0 + 1)) && (swa <= 0 || kp0 >= (kv_ctx + tok0 + cnt - swa));
        #pragma unroll 1
        for (int j = 0; j < t_cnt; ++j) {
            const uint2 kv = s_k[j][lane];
            const float2 kf0 = __half22float2(*reinterpret_cast<const half2 *>(&kv.x));
            const float2 kf1 = __half22float2(*reinterpret_cast<const half2 *>(&kv.y));
            const uint2 vv = s_v[j][lane];
            const float2 vf0 = __half22float2(*reinterpret_cast<const half2 *>(&vv.x));
            const float2 vf1 = __half22float2(*reinterpret_cast<const half2 *>(&vv.y));
            const int kp = kp0 + j;
            #pragma unroll
            for (int r = 0; r < QT; ++r) {
                if (r >= cnt) continue;
                if (!all_valid) {
                    const int q_pos = kv_ctx + tok0 + r;
                    if (causal && kp > q_pos) continue;
                    if (swa > 0 && q_pos >= swa && kp < q_pos - swa + 1) continue;
                }
                const float dot = qv[r].x * kf0.x + qv[r].y * kf0.y + qv[r].z * kf1.x + qv[r].w * kf1.y;
                const float sc  = quma_warp_sum(dot) * scale_log2e;
                const float m_new = fmaxf(m_max[r], sc);
                const float alpha = (l_sum[r] > 0.0f) ? exp2f(m_max[r] - m_new) : 0.0f;
                const float p     = exp2f(sc - m_new);
                o_acc[r].x = fmaf(o_acc[r].x, alpha, p * vf0.x);
                o_acc[r].y = fmaf(o_acc[r].y, alpha, p * vf0.y);
                o_acc[r].z = fmaf(o_acc[r].z, alpha, p * vf1.x);
                o_acc[r].w = fmaf(o_acc[r].w, alpha, p * vf1.y);
                l_sum[r] = fmaf(l_sum[r], alpha, p);
                m_max[r] = m_new;
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < QT; ++r) {
        if (r >= cnt) continue;
        const float inv_l = 1.0f / fmaxf(l_sum[r], 1e-30f);
        ((float4 *)(out + (size_t)(tok0 + r) * 2048 + qh * 128))[lane] =
            make_float4(o_acc[r].x * inv_l, o_acc[r].y * inv_l, o_acc[r].z * inv_l, o_acc[r].w * inv_l);
    }
}

// RDNA 2 Fused Shared-KV GQA + INT8 G32 Quant (interior fast-path + fdot2 + reuses 4 KiB LDS union -> eliminates d_attn_o round-trip!)
template<int QT, bool UseFdot2>
static __global__ void __launch_bounds__(256)
k_df2_gqa_attn_shared_kv_quant(
        const float   * __restrict__ q_in,
        const half    * __restrict__ k_cache,
        const half    * __restrict__ v_cache,
        const int32_t * __restrict__ d_kv_ctx,
        uint4         * __restrict__ X_q8,
        float         * __restrict__ X_sc,
        int B, int swa, int causal, int kv_ring_mask, int gm_n) {
#if QUMA_ARCH_RDNA2
    constexpr bool DoFdot2 = UseFdot2;
#else
    constexpr bool DoFdot2 = false;
#endif
    const int kvh     = blockIdx.x;
    const int tok_blk = blockIdx.y;
    const int wave    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int qh      = kvh * 8 + wave;
    const int kv_ctx  = d_kv_ctx[0];

    const int tok0 = tok_blk * QT;
    const int cnt  = (tok0 + QT <= B) ? QT : (B - tok0);

    float4 qv[QT];
    uint2  qh2[QT];
    float4 o_acc[QT];
    float  m_max[QT], l_sum[QT];
    #pragma unroll
    for (int r = 0; r < QT; ++r) {
        if (r < cnt) {
            qv[r] = ((const float4 *)(q_in + ((size_t)(tok0 + r) * 16 + qh) * 128))[lane];
            if constexpr (DoFdot2) {
                const half2 a = __floats2half2_rn(qv[r].x, qv[r].y);
                const half2 b = __floats2half2_rn(qv[r].z, qv[r].w);
                qh2[r] = make_uint2(*reinterpret_cast<const uint32_t *>(&a), *reinterpret_cast<const uint32_t *>(&b));
            }
        } else {
            qv[r]  = make_float4(0, 0, 0, 0);
            qh2[r] = make_uint2(0, 0);
        }
        o_acc[r] = make_float4(0, 0, 0, 0);
        m_max[r] = -1e30f;
        l_sum[r] = 0.0f;
    }

    const float scale_log2e = 0.0883883476f * 1.4426950408889634f;
    const int kp_start = (swa > 0 && (kv_ctx + tok0) >= swa) ? (kv_ctx + tok0 - swa + 1) : 0;
    const int kp_end   = causal ? (kv_ctx + tok0 + cnt) : (kv_ctx + B);
    const int fast_lo  = (swa > 0 && (kv_ctx + tok0 + cnt - 1) >= swa) ? (kv_ctx + tok0 + cnt - swa) : 0;
    const int fast_hi  = causal ? (kv_ctx + tok0 + 1) : kp_end;

    union SharedLds {
        struct { uint2 k[8][32]; uint2 v[8][32]; } kv;
        float out_f[8][128]; // exact same 4 KiB LDS footprint!
    };
    __shared__ SharedLds sh;

    auto step_kv = [&](int j, bool check_mask, int kp, bool first_tile) __attribute__((always_inline)) {
        const uint2 kv = sh.kv.k[j][lane];
        const uint2 vv = sh.kv.v[j][lane];
        float2 kf0, kf1;
        if constexpr (!DoFdot2) {
            kf0 = __half22float2(*reinterpret_cast<const half2 *>(&kv.x));
            kf1 = __half22float2(*reinterpret_cast<const half2 *>(&kv.y));
        }
        const float2 vf0 = __half22float2(*reinterpret_cast<const half2 *>(&vv.x));
        const float2 vf1 = __half22float2(*reinterpret_cast<const half2 *>(&vv.y));
        #pragma unroll
        for (int r = 0; r < QT; ++r) {
            if (r >= cnt) continue;
            if (check_mask) {
                const int q_pos = kv_ctx + tok0 + r;
                if (causal && kp > q_pos) continue;
                if (swa > 0 && q_pos >= swa && kp < q_pos - swa + 1) continue;
            }
            float dot;
            if constexpr (DoFdot2) {
                using f16x2 = _Float16 __attribute__((ext_vector_type(2)));
                f16x2 qa, qb, ka, kb;
                __builtin_memcpy(&qa, &qh2[r].x, 4);
                __builtin_memcpy(&qb, &qh2[r].y, 4);
                __builtin_memcpy(&ka, &kv.x, 4);
                __builtin_memcpy(&kb, &kv.y, 4);
                dot = __builtin_amdgcn_fdot2(qa, ka, 0.0f, false);
                dot = __builtin_amdgcn_fdot2(qb, kb, dot,  false);
            } else {
                dot = qv[r].x * kf0.x + qv[r].y * kf0.y + qv[r].z * kf1.x + qv[r].w * kf1.y;
            }
            const float sc    = quma_warp_sum(dot) * scale_log2e;
            const float m_new = fmaxf(m_max[r], sc);
            const float alpha = (!first_tile || l_sum[r] > 0.0f) ? exp2f(m_max[r] - m_new) : 0.0f;
            const float p     = exp2f(sc - m_new);
            o_acc[r].x = fmaf(o_acc[r].x, alpha, p * vf0.x);
            o_acc[r].y = fmaf(o_acc[r].y, alpha, p * vf0.y);
            o_acc[r].z = fmaf(o_acc[r].z, alpha, p * vf1.x);
            o_acc[r].w = fmaf(o_acc[r].w, alpha, p * vf1.y);
            l_sum[r]   = fmaf(l_sum[r], alpha, p);
            m_max[r]   = m_new;
        }
    };

    #pragma unroll 1
    for (int kp0 = kp_start; kp0 < kp_end; kp0 += 8) {
        const int t_cnt = (kp0 + 8 <= kp_end) ? 8 : (kp_end - kp0);
        if (wave < t_cnt) {
            const int kps = (kv_ring_mask > 0) ? ((kp0 + wave) & kv_ring_mask) : (kp0 + wave);
            const size_t base = ((size_t) kps * 2 + kvh) * 128;
            sh.kv.k[wave][lane] = ((const uint2 *)(k_cache + base))[lane];
            sh.kv.v[wave][lane] = ((const uint2 *)(v_cache + base))[lane];
        }
        __syncthreads();
        const bool fast_full = (t_cnt == 8) && (kp0 >= fast_lo) && (kp0 + 8 <= fast_hi) && (kp0 > kp_start);
        if (fast_full) {
            #pragma unroll 2
            for (int j = 0; j < 8; ++j) step_kv(j, false, kp0 + j, false);
        } else {
            #pragma unroll 1
            for (int j = 0; j < t_cnt; ++j) step_kv(j, true, kp0 + j, true);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < QT; ++r) {
        if (r >= cnt) break; // uniform across block
        const float inv_l = 1.0f / fmaxf(l_sum[r], 1e-30f);
        float4 * dst4 = reinterpret_cast<float4 *>(sh.out_f[wave]);
        dst4[lane] = make_float4(o_acc[r].x * inv_l, o_acc[r].y * inv_l, o_acc[r].z * inv_l, o_acc[r].w * inv_l);
        __syncthreads();
        const int tok    = tok0 + r;
        const int g_base = qh * 4;
        #pragma unroll
        for (int gp = 0; gp < 4; ++gp) {
            const float v = sh.out_f[wave][gp * 32 + lane];
            const int g   = g_base + gp;
            const size_t dst_g = (gm_n > 0) ? ((size_t) g * gm_n + tok) : ((size_t) tok * 64 + g);
            quma_wave_quant_i8_g32(v, X_q8, X_sc, dst_g, lane);
        }
    }
}

static __global__ void __launch_bounds__(256)
k_df2_swiglu_fused_quant_g32(
        const float * __restrict__ gate_up,
        uint4       * __restrict__ X_lo4,
        uint4       * __restrict__ X_hi4,
        float2      * __restrict__ X_ds) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g    = blockIdx.x * 8 + wave;
    const int col  = g * 32 + lane;
    const int tok  = blockIdx.y;
    const float * row = gate_up + (size_t) tok * 12288;
    const float v  = quma_silu(row[col]) * row[6144 + col];
    quma_wave_quant_split4_g32(v, X_lo4, X_hi4, X_ds, (size_t) tok * 192 + g, lane);
}

static __global__ void __launch_bounds__(256)
k_df2_swiglu_fused_quant_i8_g32(
        const float * __restrict__ gate_up,
        uint4       * __restrict__ X_q8,
        float       * __restrict__ X_sc,
        int gm_n = 0) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g    = blockIdx.x * 8 + wave;
    const int col  = g * 32 + lane;
    const int tok  = blockIdx.y;
    const float * row = gate_up + (size_t) tok * 12288;
    const float v  = quma_silu(row[col]) * row[6144 + col];
    const size_t dst_g = (gm_n > 0) ? ((size_t) g * gm_n + tok) : ((size_t) tok * 192 + g);
    quma_wave_quant_i8_g32(v, X_q8, X_sc, dst_g, lane);
}

static __global__ void __launch_bounds__(256)
k_df2_topk16_stage1(
        const float * __restrict__ logits,
        int32_t     * __restrict__ part_ids,
        float       * __restrict__ part_vals,
        int V) {
    const int chunk = blockIdx.x;
    const int tok   = blockIdx.y;
    const int tid   = threadIdx.x;
    const int wave  = tid >> 5;
    const int lane  = tid & 31;
    __shared__ float   s_mv[8];
    __shared__ int32_t s_mi[8];
    __shared__ int32_t s_best_i;

    const int c_len = (V + 15) / 16;
    const int i0    = chunk * c_len;
    const int i1    = (i0 + c_len < V) ? (i0 + c_len) : V;

    float v0 = -1e30f, v1 = -1e30f, v2 = -1e30f, v3 = -1e30f;
    int   k0 = -1,     k1 = -1,     k2 = -1,     k3 = -1;
    const float * row = logits + (size_t) tok * V;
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

    const size_t out_off = ((size_t) tok * 16 + chunk) * 16;
    for (int k = 0; k < 16; ++k) {
        float bv = v0;
        int   bi = (k0 >= 0) ? k0 : 0x7FFFFFFF;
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
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_mv[w] > fv || (s_mv[w] == fv && s_mi[w] < fi)) { fv = s_mv[w]; fi = s_mi[w]; }
            }
            s_best_i = fi;
            part_ids[out_off + k]  = fi;
            part_vals[out_off + k] = fv;
        }
        __syncthreads();
        if (k0 == s_best_i) {
            v0 = v1; k0 = k1;
            v1 = v2; k1 = k2;
            v2 = v3; k2 = k3;
            v3 = -1e30f; k3 = -1;
        }
    }
}

static __global__ void __launch_bounds__(256)
k_df2_topk16_merge(
        const int32_t * __restrict__ part_ids,
        const float   * __restrict__ part_vals,
        int32_t       * __restrict__ out_ids,
        float         * __restrict__ out_vals) {
    const int tok  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    __shared__ float   s_mv[8];
    __shared__ int32_t s_mi[8];
    __shared__ int32_t s_best_id;

    float   v  = part_vals[(size_t) tok * 256 + tid];
    int32_t id = part_ids[(size_t) tok * 256 + tid];

    for (int k = 0; k < 16; ++k) {
        float bv = v; int bi = id;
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
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_mv[w] > fv || (s_mv[w] == fv && s_mi[w] < fi)) { fv = s_mv[w]; fi = s_mi[w]; }
            }
            s_best_id = fi;
            out_ids[(size_t) tok * 16 + k]  = fi;
            out_vals[(size_t) tok * 16 + k] = fv;
        }
        __syncthreads();
        if (id == s_best_id) v = -1e30f;
    }
}

static __global__ void __launch_bounds__(256)
k_df2_gather_tap_rows(
        const float   * __restrict__ tap_src,
        const int32_t * __restrict__ path,
        float         * __restrict__ tap_dst) {
    const int col = blockIdx.x * 256 + threadIdx.x;
    const int k   = blockIdx.y;
    const int src = path[k];
    tap_dst[(size_t) k * 10240 + col] = tap_src[(size_t) src * 10240 + col];
}

// ============================================================================
// 2. Tree / Chain Draft Output Descriptor
// ============================================================================
struct QumaDraftTree {
    int N = 1;
    int32_t  tokens[16] = {};
    int32_t  parent[16] = {};
    int32_t  depth[16]  = {};
    uint64_t mask[16]   = {};
    int32_t  dfs_n_ops = 0;
    int32_t  dfs_ops[32] = {};
    int32_t  max_stack_used = 0;

    void build_derived() {
        depth[0] = 0;
        mask[0]  = 1ULL;
        for (int u = 1; u < N; ++u) {
            int p = parent[u];
            depth[u] = depth[p] + 1;
            mask[u]  = mask[p] | (1ULL << u);
        }
        int children[16][16];
        int n_ch[16] = {};
        int sub_sz[16] = {};
        for (int u = 0; u < N; ++u) sub_sz[u] = 1;
        for (int u = N - 1; u >= 1; --u) {
            children[parent[u]][n_ch[parent[u]]++] = u;
            sub_sz[parent[u]] += sub_sz[u];
        }
        for (int u = 0; u < N; ++u) {
            std::sort(children[u], children[u] + n_ch[u], [&](int a, int b) { return sub_sz[a] < sub_sz[b]; });
        }
        dfs_n_ops = 0;
        max_stack_used = 0;
        int next_slot = 0;
        auto dfs = [&](auto & self, int u) -> void {
            dfs_ops[dfs_n_ops++] = u;
            int nc = n_ch[u];
            if (nc == 0) return;
            if (nc == 1) {
                self(self, children[u][0]);
                return;
            }
            int slot = next_slot++;
            if (next_slot > max_stack_used) max_stack_used = next_slot;
            dfs_ops[dfs_n_ops++] = -(slot + 1);
            for (int c = 0; c < nc - 1; ++c) {
                if (c > 0) dfs_ops[dfs_n_ops++] = -(slot + 11);
                self(self, children[u][c]);
            }
            dfs_ops[dfs_n_ops++] = -(slot + 11);
            --next_slot;
            self(self, children[u][nc - 1]);
        };
        dfs(dfs, 0);
    }
};

// ============================================================================
// 3. DLL-Safe QumaDFlash2Lib Runtime Class
// ============================================================================
struct QumaDFlash2Lib {
    enum SelFmt { SEL_Q4_0 = 0, SEL_Q8_0 = 1, SEL_BF16 = 2 };
    struct WMat { const void * ptr = nullptr; uint64_t sc_off = 0; };
    struct Layer {
        const float * attn_norm = nullptr;
        const float * attn_conv_base = nullptr;
        WMat          attn_conv_proj{};
        const half  * attn_conv_proj_f16 = nullptr;
        WMat          attn_qkv{};
        WMat          attn_o{};
        const float * attn_q_norm = nullptr;
        const float * attn_k_norm = nullptr;
        const float * ffn_norm = nullptr;
        const float * ffn_conv_base = nullptr;
        WMat          ffn_conv_proj{};
        const half  * ffn_conv_proj_f16 = nullptr;
        WMat          ffn_gu{};
        WMat          ffn_down{};
    };

    bool is_w8 = false;
    bool use_f16_small = false;
    bool use_w8_conv_proj = false;
    SelFmt sel_fmt = SEL_Q4_0;

    int n_layer = 5;
    int dim     = 2048;
    int ffn_dim = 6144;
    int n_head  = 16;
    int n_kv    = 2;
    int head_dim = 128;
    int swa     = 2048;
    int block_size = 8;
    int top_k   = 16;
    int rank    = 256;
    int causal  = 1;
    int32_t mask_token_id = 248077;
    int32_t target_layers[5] = { 20, 24, 28, 32, 36 };
    float rms_eps    = 1e-6f;
    float rope_theta = 1e7f;
    int max_ctx      = 2064;
    int kv_ring_cap  = 2064;
    int kv_ring_mask = 0; // 0 = linear [0..kv_ring_cap-1]; >0 = power-of-two ring mask (p & kv_ring_mask)
    int kv_ctx       = 0;
    int vocab_size   = 248320;

    bool  adapt_enabled = true;
    bool  use_graph     = true;
    bool  prefer_blk64  = false;
    float ema_acc = 4.2f;
    float adapt_acc = 8.2f;
    float adapt_try = 10.0f;
    int   adapt_last_depth = 0;

    QumaReadMapping draft_mapping;
    const uint8_t * mmap_base = nullptr;
    size_t          file_size = 0;
    const uint8_t * sel_prev_ptr = nullptr;
    const uint8_t * sel_next_ptr = nullptr;
    size_t          sel_prev_bytes = 0;
    size_t          sel_next_bytes = 0;

    void * d_weight_slabs[3] = {};
    void * d_kv      = nullptr;
    void * d_scratch = nullptr;

    const float * enc_output_norm = nullptr;
    WMat          fc{};
    const float * output_norm = nullptr;
    WMat          sel_hidden{};
    const half  * sel_hidden_f16 = nullptr;
    Layer         layers[5];

    half * d_kv_k[5] = {};
    half * d_kv_v[5] = {};

    float   * d_tap_gather = nullptr;
    float   * d_inj_h      = nullptr;
    float   * d_cur        = nullptr;
    float   * d_norm       = nullptr;
    float   * d_dyn        = nullptr;
    float   * d_qkv        = nullptr;
    float   * d_q_rope     = nullptr;
    float   * d_attn_o     = nullptr;
    float   * d_proj_o     = nullptr;
    float   * d_ffn_gu     = nullptr;
    float   * d_gate       = nullptr;
    uint4   * d_xlo4       = nullptr;
    uint4   * d_xhi4       = nullptr;
    float2  * d_xds        = nullptr;
    int32_t * d_kv_ctx     = nullptr;
    int32_t * d_inj_kv_ctx = nullptr;
    int32_t * d_path       = nullptr;
    int32_t * d_part_ids   = nullptr;
    float   * d_part_vals  = nullptr;
    int32_t * d_top_ids    = nullptr;
    float   * d_top_vals   = nullptr;

    float   * h_embd_pin    = nullptr;
    int32_t * h_kv_pin      = nullptr;
    int32_t * h_inj_kv_ring = nullptr;
    uint32_t  inj_kv_idx    = 0;
    int32_t * h_path_pin    = nullptr;
    int32_t * h_ids_pin     = nullptr;
    float   * h_vals_pin    = nullptr;
    float   * h_gate_pin    = nullptr;

    static constexpr int N_VOCAB_TIERS = 4; // 0: min(V,98304), 1: min(V,163840), 2: V, 3: custom
    hipGraphExec_t draft_graphs[N_VOCAB_TIERS][8] = {};
    hipGraphExec_t inject_graphs[3][17] = {};
    const float  * cached_inject_tap_ptr = nullptr;
    int            tier_vocab[N_VOCAB_TIERS] = {};
    const void   * cached_lm_ptr    = nullptr;
    uint64_t       cached_lm_sc     = 0;
    float        * cached_logits    = nullptr;
    bool           cached_lm_is_lm4 = false;

    inline int vocab_tier_of(int draft_vocab) const {
        const int t0 = std::min(vocab_size, 98304);
        const int t1 = std::min(vocab_size, 163840);
        if (draft_vocab == t0) return 0;
        if (draft_vocab == t1) return 1;
        if (draft_vocab == vocab_size) return 2;
        return 3;
    }

    void invalidate_all_draft_graphs() {
        for (int t = 0; t < N_VOCAB_TIERS; ++t) {
            for (int a = 0; a < 8; ++a) {
                if (draft_graphs[t][a]) {
                    (void) hipGraphExecDestroy(draft_graphs[t][a]);
                    draft_graphs[t][a] = nullptr;
                }
            }
            tier_vocab[t] = 0;
        }
    }

    void invalidate_inject_graphs(bool all_modes) {
        const int n_modes = all_modes ? 3 : 2;
        for (int m = 0; m < n_modes; ++m) {
            for (int n = 0; n < 17; ++n) {
                if (inject_graphs[m][n]) {
                    (void) hipGraphExecDestroy(inject_graphs[m][n]);
                    inject_graphs[m][n] = nullptr;
                }
            }
        }
    }

    QumaDraftMode draft_mode() const {
        if (!d_weight_slabs[0]) return QUMA_DRAFT_NONE;
        if (sel_fmt == SEL_BF16) return QUMA_DRAFT_BF16;
        return is_w8 ? QUMA_DRAFT_Q8_0 : QUMA_DRAFT_Q4_0;
    }

    static inline float fp16_to_f32_u16(uint16_t h) {
        uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
        uint32_t e = (h >> 10) & 0x1Fu;
        uint32_t m = h & 0x3FFu;
        uint32_t out;
        if (e == 0) {
            if (m == 0) out = s;
            else { e = 1; while ((m & 0x400u) == 0) { m <<= 1; e--; } m &= 0x3FFu; out = s | ((e + 112) << 23) | (m << 13); }
        } else if (e == 31) out = s | 0x7F800000u | (m << 13);
        else out = s | ((e + 112) << 23) | (m << 13);
        float f; std::memcpy(&f, &out, 4); return f;
    }

    static inline uint16_t f32_to_fp16_u16(float f) {
        uint32_t x; std::memcpy(&x, &f, 4);
        uint32_t sign = (x >> 16) & 0x8000u;
        int exp = (int)((x >> 23) & 0xFFu) - 127 + 15;
        uint32_t mant = x & 0x7FFFFFu;
        if (exp <= 0) {
            if (exp < -10) return (uint16_t) sign;
            mant = (mant | 0x800000u) >> (1 - exp);
            return (uint16_t)(sign | ((mant + 0x1000u) >> 13));
        } else if (exp >= 31) {
            return (uint16_t)(sign | 0x7C00u);
        }
        uint32_t r = mant + 0xFFFU + ((mant >> 13) & 1u);
        if (r & 0x800000u) { r = 0; ++exp; if (exp >= 31) return (uint16_t)(sign | 0x7C00u); }
        return (uint16_t)(sign | ((uint32_t) exp << 10) | (r >> 13));
    }

    static inline float bf16_to_f32_u16(uint16_t b) {
        uint32_t u = ((uint32_t) b) << 16;
        float f; std::memcpy(&f, &u, 4); return f;
    }

    static void pack_q4_0_rows_to_g32_soa(
            const uint8_t * src, int M_src, int K,
            uint8_t * dst_base, int M_tot, int row_dst_off, uint64_t & out_sc_off) {
        const int K_g = K >> 5;
        const size_t qs_b = (size_t) M_tot * K / 2;
        out_sc_off = qs_b;
        uint4    * dst_qs = (uint4 *) dst_base;
        uint16_t * dst_sc = (uint16_t *)(dst_base + qs_b);
        for (int r = 0; r < M_src; ++r) {
            const int rd   = row_dst_off + r;
            const int blk  = rd >> 5;
            const int lane = rd & 31;
            const uint8_t * row_src = src + (size_t) r * K_g * 18;
            for (int g = 0; g < K_g; ++g) {
                const uint8_t * bp = row_src + (size_t) g * 18;
                const size_t idx = ((size_t) blk * K_g + g) * 32 + lane;
                dst_sc[idx] = (uint16_t) bp[0] | ((uint16_t) bp[1] << 8);
                const uint8_t * qs = bp + 2;
                uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
                for (int b = 0; b < 8; ++b) {
                    w0 |= ((uint32_t)(qs[b]      & 0x0Fu)) << (b * 4);
                    w1 |= ((uint32_t)(qs[b + 8]  & 0x0Fu)) << (b * 4);
                    w2 |= ((uint32_t)(qs[b]      >> 4   )) << (b * 4);
                    w3 |= ((uint32_t)(qs[b + 8]  >> 4   )) << (b * 4);
                }
                dst_qs[idx] = make_uint4(w0, w1, w2, w3);
            }
        }
    }

    static void pack_q8_0_rows_to_w8a8_soa(
            const uint8_t * src, int M_src, int K,
            uint8_t * dst_base, int M_tot, int row_dst_off, uint64_t & out_sc_off) {
        const int K_g = K >> 5;
        const size_t qs_b = (size_t) M_tot * K;
        out_sc_off = qs_b;
        uint4    * dst_qs = (uint4 *) dst_base;
        uint16_t * dst_sc = (uint16_t *)(dst_base + qs_b);
        for (int r = 0; r < M_src; ++r) {
            const int rd   = row_dst_off + r;
            const int blk  = rd >> 5;
            const int lane = rd & 31;
            const uint8_t * row_src = src + (size_t) r * K_g * 34;
            for (int g = 0; g < K_g; ++g) {
                const uint8_t * bp = row_src + (size_t) g * 34;
                dst_sc[((size_t) blk * K_g + g) * 32 + lane] = (uint16_t) bp[0] | ((uint16_t) bp[1] << 8);
                uint32_t w[8];
                std::memcpy(w, bp + 2, 32);
                const size_t qidx = ((size_t) blk * K_g + g) * 64 + lane;
                dst_qs[qidx + 0 ] = make_uint4(w[0], w[1], w[2], w[3]);
                dst_qs[qidx + 32] = make_uint4(w[4], w[5], w[6], w[7]);
            }
        }
    }

    static void pack_bf16_rows_to_w8a8_soa(
            const uint16_t * src, int M_src, int K,
            uint8_t * dst_base, int M_tot, int row_dst_off, uint64_t & out_sc_off) {
        const int K_g = K >> 5;
        const size_t qs_b = (size_t) M_tot * K;
        out_sc_off = qs_b;
        uint4    * dst_qs = (uint4 *) dst_base;
        uint16_t * dst_sc = (uint16_t *)(dst_base + qs_b);
        auto worker = [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                const int rd   = row_dst_off + r;
                const int blk  = rd >> 5;
                const int lane = rd & 31;
                const uint16_t * row_src = src + (size_t) r * K;
                for (int g = 0; g < K_g; ++g) {
                    float fv[32];
                    float amax = 0.0f;
                    for (int j = 0; j < 32; ++j) {
                        float v = bf16_to_f32_u16(row_src[g * 32 + j]);
                        fv[j] = v;
                        float av = std::fabs(v);
                        if (av > amax) amax = av;
                    }
                    const uint16_t dh = f32_to_fp16_u16(amax / 127.0f);
                    const float d_eff = fp16_to_f32_u16(dh);
                    const float isc   = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
                    dst_sc[((size_t) blk * K_g + g) * 32 + lane] = dh;
                    uint8_t q8[32];
                    for (int j = 0; j < 32; ++j) {
                        int qi = (int) std::nearbyintf(fv[j] * isc);
                        if (qi < -127) qi = -127;
                        if (qi >  127) qi =  127;
                        q8[j] = (uint8_t)(int8_t) qi;
                    }
                    uint32_t w[8];
                    std::memcpy(w, q8, 32);
                    const size_t qidx = ((size_t) blk * K_g + g) * 64 + lane;
                    dst_qs[qidx + 0 ] = make_uint4(w[0], w[1], w[2], w[3]);
                    dst_qs[qidx + 32] = make_uint4(w[4], w[5], w[6], w[7]);
                }
            }
        };
        const int n_thr = (M_src >= 1024) ? 8 : 1;
        if (n_thr == 1) { worker(0, M_src); return; }
        std::thread th[8];
        const int chunk = (M_src + n_thr - 1) / n_thr;
        for (int t = 0; t < n_thr; ++t) {
            int r0 = t * chunk, r1 = std::min(M_src, r0 + chunk);
            if (r0 < r1) th[t] = std::thread(worker, r0, r1);
        }
        for (int t = 0; t < n_thr; ++t) if (th[t].joinable()) th[t].join();
    }

    static void convert_bf16_to_f32(const uint16_t * src, size_t n, float * dst) {
        for (size_t i = 0; i < n; ++i) dst[i] = bf16_to_f32_u16(src[i]);
    }
    static void convert_bf16_to_fp16(const uint16_t * src, size_t n, uint16_t * dst) {
        for (size_t i = 0; i < n; ++i) dst[i] = f32_to_fp16_u16(bf16_to_f32_u16(src[i]));
    }
    static void dequant_q8_0_to_fp16(const uint8_t * src, int M, int K, uint16_t * dst) {
        const int K_g = K >> 5;
        for (int r = 0; r < M; ++r) {
            for (int g = 0; g < K_g; ++g) {
                const uint8_t * bp = src + ((size_t) r * K_g + g) * 34;
                const float d = fp16_to_f32_u16((uint16_t) bp[0] | ((uint16_t) bp[1] << 8));
                const int8_t * qs = (const int8_t *)(bp + 2);
                for (int j = 0; j < 32; ++j) dst[(size_t) r * K + g * 32 + j] = f32_to_fp16_u16(d * (float) qs[j]);
            }
        }
    }

    inline size_t selector_row_bytes() const {
        if (sel_fmt == SEL_BF16) return 512ULL;
        if (sel_fmt == SEL_Q8_0) return 272ULL;
        return 144ULL;
    }

    inline void prefetch_selector_row_256(const uint8_t * base, size_t max_bytes, int32_t tok_id) const {
        const size_t rb = selector_row_bytes();
        if (!base || tok_id < 0 || ((size_t) tok_id + 1ULL) * rb > max_bytes) return;
        const uint8_t * p = base + (size_t) tok_id * rb;
        for (size_t off = 0; off < rb; off += 64) quma_prefetch_t0(p + off);
    }

    inline void dequant_selector_row_256(const uint8_t * base, size_t max_bytes, int32_t tok_id, float * out_256) const {
        const size_t rb = selector_row_bytes();
        if (!base || tok_id < 0 || ((size_t) tok_id + 1ULL) * rb > max_bytes) {
            std::memset(out_256, 0, 256 * sizeof(float));
            return;
        }
#if !defined(__HIP_DEVICE_COMPILE__) && (defined(__x86_64__) || defined(_M_X64)) && (defined(__clang__) || defined(__GNUC__))
        if (quma_cpu_has_avx2_fma_f16c()) {
            if (sel_fmt == SEL_BF16) {
                quma_dequant_sel_bf16_256_avx2(reinterpret_cast<const uint16_t *>(base + (size_t) tok_id * 512ULL), out_256);
            } else if (sel_fmt == SEL_Q8_0) {
                quma_dequant_sel_q8_256_avx2(base + (size_t) tok_id * 272ULL, out_256);
            } else {
                quma_dequant_sel_q4_256_avx2(base + (size_t) tok_id * 144ULL, out_256);
            }
            return;
        }
#endif
        if (sel_fmt == SEL_BF16) {
            const uint16_t * row = (const uint16_t *)(base + (size_t) tok_id * 512ULL);
            for (int i = 0; i < 256; ++i) out_256[i] = bf16_to_f32_u16(row[i]);
        } else if (sel_fmt == SEL_Q8_0) {
            const uint8_t * row_ptr = base + (size_t) tok_id * 272ULL;
            for (int b = 0; b < 8; ++b) {
                const uint8_t * bp = row_ptr + b * 34;
                const float d = fp16_to_f32_u16((uint16_t) bp[0] | ((uint16_t) bp[1] << 8));
                const int8_t * qs = (const int8_t *)(bp + 2);
                float * dst = out_256 + b * 32;
                for (int j = 0; j < 32; ++j) dst[j] = d * (float) qs[j];
            }
        } else {
            const uint8_t * row_ptr = base + (size_t) tok_id * 144ULL;
            for (int b = 0; b < 8; ++b) {
                const uint8_t * bp = row_ptr + b * 18;
                const float d = fp16_to_f32_u16((uint16_t) bp[0] | ((uint16_t) bp[1] << 8));
                const uint8_t * qs = bp + 2;
                float * dst = out_256 + b * 32;
                for (int j = 0; j < 16; ++j) {
                    dst[j]      = d * (float)((int)(qs[j] & 0x0F) - 8);
                    dst[j + 16] = d * (float)((int)(qs[j] >> 4)   - 8);
                }
            }
        }
    }

    QumaStatus init(const char * path, int target_max_ctx, int target_vocab_size,
                    const QumaLogger & logger, std::string & err_out, bool use_blk64 = false) {
        // Allocate +16 headroom so draft block (B_run <= 8) never overflows KV at target_max_ctx!
        max_ctx = std::max(2048, target_max_ctx) + 16;
        vocab_size = target_vocab_size;
        prefer_blk64 = use_blk64;
        auto t0 = std::chrono::steady_clock::now();

        QumaFilePath draft_path;
        if (!draft_path.assign(path)) {
            err_out = "DFlash2: invalid UTF-8 draft_path";
            return QUMA_ERR_INVALID_ARG;
        }
        FILE * fp = draft_path.open_stream();
        if (!fp) {
            err_out = std::string("DFlash2: cannot open draft file: ") + path;
            return QUMA_ERR_IO;
        }
        const int64_t size = quma_file_seek(fp, 0, SEEK_END) == 0 ? quma_file_tell(fp) : -1;
        if (size < 16) {
            std::fclose(fp);
            err_out = "DFlash2: draft file is empty or unreadable";
            return QUMA_ERR_INVALID_FORMAT;
        }
        file_size = (size_t) size;
        mmap_base = draft_mapping.map(fp, 0, file_size);
        std::fclose(fp);
        if (!mmap_base) {
            err_out = "DFlash2: failed to map draft file";
            return QUMA_ERR_IO;
        }

        const bool is_gguf = (std::memcmp(mmap_base, "GGUF", 4) == 0);
        std::vector<uint8_t> h_arena;
        std::unordered_map<std::string, std::pair<size_t, uint64_t>> gpu_offs;

        if (!is_gguf) {
            uint64_t hlen = 0;
            std::memcpy(&hlen, mmap_base, 8);
            if (hlen == 0 || hlen > (64ULL * 1024 * 1024) || 8ULL + hlen >= file_size) {
                err_out = "DFlash2: invalid safetensors header length";
                return QUMA_ERR_INVALID_FORMAT;
            }
            std::string jstr((const char *)(mmap_base + 8), (size_t) hlen);
            const size_t st_data = 8 + (size_t) hlen;

            QumaStatus st_err = QUMA_OK;
            auto find_tensor_bf16 = [&](const std::string & tname, size_t & off0, size_t & off1) -> bool {
                const std::string key = "\"" + tname + "\"";
                size_t search_pos = 0;
                while ((search_pos = jstr.find(key, search_pos)) != std::string::npos) {
                    size_t cur_p = search_pos + key.size();
                    while (cur_p < jstr.size() && (jstr[cur_p] == ' ' || jstr[cur_p] == '\t' || jstr[cur_p] == '\r' || jstr[cur_p] == '\n')) ++cur_p;
                    if (cur_p >= jstr.size() || jstr[cur_p] != ':') { search_pos += key.size(); continue; }
                    ++cur_p;
                    while (cur_p < jstr.size() && (jstr[cur_p] == ' ' || jstr[cur_p] == '\t' || jstr[cur_p] == '\r' || jstr[cur_p] == '\n')) ++cur_p;
                    if (cur_p >= jstr.size() || jstr[cur_p] != '{') { search_pos += key.size(); continue; }
                    const size_t obj_end = jstr.find('}', cur_p);
                    if (obj_end == std::string::npos) break;

                    const size_t dob = jstr.find("\"data_offsets\"", cur_p);
                    const size_t dtp = jstr.find("\"dtype\"", cur_p);
                    if (dob == std::string::npos || dob > obj_end || dtp == std::string::npos || dtp > obj_end) {
                        search_pos = obj_end + 1;
                        continue;
                    }
                    // Verify dtype value inside this tensor object is strictly "BF16"
                    size_t dc = jstr.find(':', dtp + 7);
                    size_t dq1 = (dc != std::string::npos && dc < obj_end) ? jstr.find('"', dc + 1) : std::string::npos;
                    size_t dq2 = (dq1 != std::string::npos && dq1 < obj_end) ? jstr.find('"', dq1 + 1) : std::string::npos;
                    if (dq1 == std::string::npos || dq2 == std::string::npos || dq2 > obj_end) {
                        st_err = QUMA_ERR_INVALID_FORMAT;
                        err_out = "DFlash2: malformed safetensors dtype for tensor: " + tname;
                        return false;
                    }
                    const std::string dt_val = jstr.substr(dq1 + 1, dq2 - dq1 - 1);
                    if (dt_val != "BF16") {
                        st_err = QUMA_ERR_UNSUPPORTED;
                        err_out = "DFlash2: unsupported safetensors dtype '" + dt_val + "' for " + tname + " (expected BF16)";
                        return false;
                    }

                    const size_t lb = jstr.find('[', dob);
                    const size_t cm = (lb != std::string::npos && lb < obj_end) ? jstr.find(',', lb) : std::string::npos;
                    const size_t rb = (cm != std::string::npos && cm < obj_end) ? jstr.find(']', cm) : std::string::npos;
                    if (lb == std::string::npos || cm == std::string::npos || rb == std::string::npos || rb > obj_end) {
                        st_err = QUMA_ERR_INVALID_FORMAT;
                        err_out = "DFlash2: malformed safetensors data_offsets for tensor: " + tname;
                        return false;
                    }
                    off0 = (size_t) std::strtoull(jstr.c_str() + lb + 1, nullptr, 10);
                    off1 = (size_t) std::strtoull(jstr.c_str() + cm + 1, nullptr, 10);
                    if (off0 > off1 || st_data + off1 > file_size) {
                        st_err = QUMA_ERR_INVALID_FORMAT;
                        err_out = "DFlash2: out-of-bounds safetensors data_offsets for tensor: " + tname;
                        return false;
                    }
                    return true;
                }
                st_err = QUMA_ERR_INVALID_FORMAT;
                err_out = "DFlash2: missing safetensors tensor: " + tname;
                return false;
            };
            auto st_bf16 = [&](const std::string & tname, size_t min_elems, size_t * out_bytes = nullptr) -> const uint16_t * {
                size_t o0 = 0, o1 = 0;
                if (!find_tensor_bf16(tname, o0, o1)) return nullptr;
                if ((o1 - o0) < min_elems * 2ULL) {
                    st_err = QUMA_ERR_INVALID_FORMAT;
                    err_out = "DFlash2: truncated safetensors tensor: " + tname;
                    return nullptr;
                }
                if (out_bytes) *out_bytes = o1 - o0;
                return (const uint16_t *)(mmap_base + st_data + o0);
            };

            is_w8 = true;
            use_f16_small = true;
            use_w8_conv_proj = prefer_blk64;
            sel_fmt = SEL_BF16;

            const uint16_t * p_sel_prev = st_bf16("candidate_selector.predecessor_codebook", (size_t) vocab_size * 256ULL, &sel_prev_bytes);
            if (!p_sel_prev) return st_err != QUMA_OK ? st_err : QUMA_ERR_INVALID_FORMAT;
            const uint16_t * p_sel_next = st_bf16("candidate_selector.successor_codebook", (size_t) vocab_size * 256ULL, &sel_next_bytes);
            if (!p_sel_next) return st_err != QUMA_OK ? st_err : QUMA_ERR_INVALID_FORMAT;
            sel_prev_ptr = (const uint8_t *) p_sel_prev;
            sel_next_ptr = (const uint8_t *) p_sel_next;

            auto align256 = [](size_t x) { return (x + 255ULL) & ~255ULL; };
            auto w8_bytes = [&](int M, int K) { return align256((size_t) M * (K / 32) * 34ULL); };
            size_t total_b = 0;
            total_b += align256(2048 * 4);
            total_b += w8_bytes(2048, 10240);
            total_b += align256(2048 * 4);
            total_b += align256(256 * 2048 * 2);
            for (int L = 0; L < 5; ++L) {
                total_b += align256(2048 * 4) * 2;
                total_b += align256(2 * 2 * 2048 * 4) * 2;
                total_b += align256(128 * 4) * 2;
                total_b += (use_w8_conv_proj ? w8_bytes(512, 2048) : align256(512 * 2048 * 2)) * 2;
                total_b += w8_bytes(2560, 2048);
                total_b += w8_bytes(2048, 2048);
                total_b += w8_bytes(12288, 2048);
                total_b += w8_bytes(2048, 6144);
            }
            h_arena.assign(total_b, 0);
            size_t cur = 0;
            auto push_f32 = [&](const std::string & tag, const std::string & st_nm, size_t n) -> bool {
                const uint16_t * src = st_bf16(st_nm, n);
                if (!src) return false;
                convert_bf16_to_f32(src, n, (float *)(h_arena.data() + cur));
                gpu_offs[tag] = { cur, 0 };
                cur += align256(n * 4);
                return true;
            };
            auto push_f16 = [&](const std::string & tag, const std::string & st_nm, size_t n) -> bool {
                const uint16_t * src = st_bf16(st_nm, n);
                if (!src) return false;
                convert_bf16_to_fp16(src, n, (uint16_t *)(h_arena.data() + cur));
                gpu_offs[tag] = { cur, 0 };
                cur += align256(n * 2);
                return true;
            };
            auto push_w8 = [&](const std::string & tag, const std::string & st_nm, int M, int K) -> bool {
                const uint16_t * src = st_bf16(st_nm, (size_t) M * K);
                if (!src) return false;
                uint64_t sc = 0;
                pack_bf16_rows_to_w8a8_soa(src, M, K, h_arena.data() + cur, M, 0, sc);
                gpu_offs[tag] = { cur, sc };
                cur += w8_bytes(M, K);
                return true;
            };

            auto st_fail = [&]() -> QumaStatus { return st_err != QUMA_OK ? st_err : QUMA_ERR_INVALID_FORMAT; };
            if (!push_f32("enc.output_norm", "hidden_norm.weight", 2048)) return st_fail();
            if (!push_w8 ("fc",              "fc.weight", 2048, 10240)) return st_fail();
            if (!push_f32("output_norm",     "norm.weight", 2048)) return st_fail();
            if (!push_f16("sel_hidden",      "candidate_selector.hidden_projection.weight", 256ULL * 2048)) return st_fail();

            for (int L = 0; L < 5; ++L) {
                std::string sp = "layers." + std::to_string(L) + ".";
                std::string dp = "L" + std::to_string(L) + ".";
                if (!push_f32(dp + "attn_norm",      sp + "input_layernorm.weight", 2048)) return st_fail();
                if (!push_f32(dp + "attn_conv_base", sp + "attention_conv.base_kernel", 2 * 2 * 2048)) return st_fail();
                if (use_w8_conv_proj) { if (!push_w8 (dp + "attn_conv_proj", sp + "attention_conv.kernel_projection.weight", 512, 2048)) return st_fail(); }
                else                  { if (!push_f16(dp + "attn_conv_proj", sp + "attention_conv.kernel_projection.weight", 512ULL * 2048)) return st_fail(); }
                if (!push_f32(dp + "attn_q_norm",    sp + "self_attn.q_norm.weight", 128)) return st_fail();
                if (!push_f32(dp + "attn_k_norm",    sp + "self_attn.k_norm.weight", 128)) return st_fail();

                const uint16_t * pq = st_bf16(sp + "self_attn.q_proj.weight", 2048ULL * 2048);
                const uint16_t * pk = st_bf16(sp + "self_attn.k_proj.weight", 256ULL  * 2048);
                const uint16_t * pv = st_bf16(sp + "self_attn.v_proj.weight", 256ULL  * 2048);
                if (!pq || !pk || !pv) return st_fail();
                uint64_t sc_qkv = 0;
                pack_bf16_rows_to_w8a8_soa(pq, 2048, 2048, h_arena.data() + cur, 2560, 0,    sc_qkv);
                pack_bf16_rows_to_w8a8_soa(pk, 256,  2048, h_arena.data() + cur, 2560, 2048, sc_qkv);
                pack_bf16_rows_to_w8a8_soa(pv, 256,  2048, h_arena.data() + cur, 2560, 2304, sc_qkv);
                gpu_offs[dp + "attn_qkv"] = { cur, sc_qkv };
                cur += w8_bytes(2560, 2048);

                if (!push_w8 (dp + "attn_o",         sp + "self_attn.o_proj.weight", 2048, 2048)) return st_fail();
                if (!push_f32(dp + "ffn_norm",       sp + "post_attention_layernorm.weight", 2048)) return st_fail();
                if (!push_f32(dp + "ffn_conv_base",  sp + "mlp_conv.base_kernel", 2 * 2 * 2048)) return st_fail();
                if (use_w8_conv_proj) { if (!push_w8 (dp + "ffn_conv_proj",  sp + "mlp_conv.kernel_projection.weight", 512, 2048)) return st_fail(); }
                else                  { if (!push_f16(dp + "ffn_conv_proj",  sp + "mlp_conv.kernel_projection.weight", 512ULL * 2048)) return st_fail(); }

                const uint16_t * pg = st_bf16(sp + "mlp.gate_proj.weight", 6144ULL * 2048);
                const uint16_t * pu = st_bf16(sp + "mlp.up_proj.weight",   6144ULL * 2048);
                if (!pg || !pu) return st_fail();
                uint64_t sc_gu = 0;
                pack_bf16_rows_to_w8a8_soa(pg, 6144, 2048, h_arena.data() + cur, 12288, 0,    sc_gu);
                pack_bf16_rows_to_w8a8_soa(pu, 6144, 2048, h_arena.data() + cur, 12288, 6144, sc_gu);
                gpu_offs[dp + "ffn_gu"] = { cur, sc_gu };
                cur += w8_bytes(12288, 2048);

                if (!push_w8 (dp + "ffn_down",       sp + "mlp.down_proj.weight", 2048, 6144)) return st_fail();
            }
        } else {
            size_t pos = 4;
            auto rd = [&](void * dst, size_t n) -> bool {
                if (pos > file_size || n > file_size - pos) return false;
                std::memcpy(dst, mmap_base + pos, n);
                pos += n;
                return true;
            };
            uint32_t ver = 0; uint64_t nt = 0, nkv = 0;
            if (!rd(&ver, 4) || !rd(&nt, 8) || !rd(&nkv, 8) || nt > 100000 || nkv > 100000) {
                err_out = "DFlash2: invalid GGUF header";
                return QUMA_ERR_INVALID_FORMAT;
            }
            auto rd_str = [&](std::string & out_s) -> bool {
                uint64_t l = 0;
                if (!rd(&l, 8) || l > (16ULL * 1024 * 1024) || l > file_size - pos) return false;
                out_s.assign((const char *)(mmap_base + pos), (size_t) l);
                pos += (size_t) l;
                return true;
            };
            auto skip_val = [&](auto & self, uint32_t vt, int depth) -> bool {
                static const int sz[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
                if (depth > 8) return false;
                if (vt == 8) {
                    uint64_t l = 0;
                    if (!rd(&l, 8) || l > file_size - pos) return false;
                    pos += (size_t) l;
                    return true;
                }
                if (vt == 9) {
                    uint32_t et = 0; uint64_t n = 0;
                    if (!rd(&et, 4) || !rd(&n, 8)) return false;
                    if (et < 13 && sz[et] > 0) {
                        const uint64_t rem = (uint64_t)(file_size - pos);
                        if (n > rem / (uint64_t) sz[et]) return false;
                        pos += (size_t)(n * (uint64_t) sz[et]);
                        return true;
                    }
                    if (n > (uint64_t)(file_size - pos)) return false;
                    for (uint64_t i = 0; i < n; ++i) if (!self(self, et, depth + 1)) return false;
                    return true;
                }
                if (vt < 13) {
                    if ((size_t) sz[vt] > file_size - pos) return false;
                    pos += (size_t) sz[vt];
                    return true;
                }
                return false;
            };
            bool     saw_target_layers = false;
            uint64_t n_target_layers   = 0;
            for (uint64_t i = 0; i < nkv; ++i) {
                std::string k;
                uint32_t vt = 0;
                if (!rd_str(k) || !rd(&vt, 4)) {
                    err_out = "DFlash2: truncated GGUF KV section";
                    return QUMA_ERR_INVALID_FORMAT;
                }
                if (k == "dflash.attention.causal" && vt == 7) {
                    uint8_t b = 1; if (!rd(&b, 1)) return QUMA_ERR_INVALID_FORMAT;
                    causal = b ? 1 : 0;
                } else if (k == "dflash.attention.sliding_window" && vt == 4) {
                    uint32_t v = 2048; if (!rd(&v, 4)) return QUMA_ERR_INVALID_FORMAT;
                    swa = (int) v;
                } else if (k == "dflash.rope.freq_base" && vt == 6) {
                    if (!rd(&rope_theta, 4)) return QUMA_ERR_INVALID_FORMAT;
                } else if (k == "dflash.attention.layer_norm_rms_epsilon" && vt == 6) {
                    if (!rd(&rms_eps, 4)) return QUMA_ERR_INVALID_FORMAT;
                } else if (k == "tokenizer.ggml.mask_token_id" && vt == 4) {
                    uint32_t v = 248077; if (!rd(&v, 4)) return QUMA_ERR_INVALID_FORMAT;
                    mask_token_id = (int32_t) v;
                } else if (k == "dflash.target_layers" && vt == 9) {
                    uint32_t et = 0; uint64_t n = 0;
                    if (!rd(&et, 4) || !rd(&n, 8)) return QUMA_ERR_INVALID_FORMAT;
                    if ((et != 4 && et != 5) || n > (uint64_t)(file_size - pos) / 4ULL) {
                        err_out = "DFlash2: invalid dflash.target_layers element type or count";
                        return QUMA_ERR_INVALID_FORMAT;
                    }
                    saw_target_layers = true;
                    n_target_layers   = n;
                    for (uint64_t j = 0; j < n; ++j) {
                        int32_t lid = 0; if (!rd(&lid, 4)) return QUMA_ERR_INVALID_FORMAT;
                        if (j < 5) target_layers[j] = lid;
                    }
                } else {
                    if (!skip_val(skip_val, vt, 0)) {
                        err_out = "DFlash2: invalid GGUF KV value";
                        return QUMA_ERR_INVALID_FORMAT;
                    }
                }
            }
            if (saw_target_layers) {
                static constexpr int32_t EXPECTED_TAPS[5] = { 20, 24, 28, 32, 36 };
                bool taps_ok = (n_target_layers == 5);
                for (int j = 0; taps_ok && j < 5; ++j) {
                    if (target_layers[j] != EXPECTED_TAPS[j]) taps_ok = false;
                }
                if (!taps_ok) {
                    err_out = "DFlash2: unsupported dflash.target_layers (engine taps fixed layers {20,24,28,32,36})";
                    return QUMA_ERR_UNSUPPORTED;
                }
            }
            struct TInfo { uint64_t d0, d1, d2; uint32_t tt; uint64_t off; };
            std::unordered_map<std::string, TInfo> tmap;
            for (uint64_t i = 0; i < nt; ++i) {
                std::string nm;
                uint32_t nd = 0;
                if (!rd_str(nm) || !rd(&nd, 4) || nd > 4) {
                    err_out = "DFlash2: invalid GGUF tensor descriptor";
                    return QUMA_ERR_INVALID_FORMAT;
                }
                uint64_t dims[4] = {1,1,1,1};
                for (uint32_t d = 0; d < nd; ++d) {
                    if (!rd(&dims[d], 8)) return QUMA_ERR_INVALID_FORMAT;
                }
                uint32_t tt = 0; uint64_t off = 0;
                if (!rd(&tt, 4) || !rd(&off, 8)) return QUMA_ERR_INVALID_FORMAT;
                tmap[nm] = { dims[0], dims[1], dims[2], tt, off };
            }
            const size_t data_start = (pos + 31ULL) & ~31ULL;
            if (data_start > file_size) {
                err_out = "DFlash2: GGUF data section out of bounds";
                return QUMA_ERR_INVALID_FORMAT;
            }
            auto find_t = [&](const std::string & nm, const TInfo *& out_ti) -> bool {
                auto it = tmap.find(nm);
                if (it == tmap.end()) {
                    err_out = "DFlash2: missing GGUF tensor: " + nm;
                    return false;
                }
                out_ti = &it->second;
                return true;
            };
            auto tsrc_checked = [&](const std::string & nm, size_t need_bytes, size_t * out_avail = nullptr) -> const uint8_t * {
                const TInfo * ti = nullptr;
                if (!find_t(nm, ti)) return nullptr;
                if (ti->off > file_size - data_start || need_bytes > (file_size - data_start - ti->off)) {
                    err_out = "DFlash2: truncated GGUF tensor: " + nm;
                    return nullptr;
                }
                if (out_avail) *out_avail = file_size - data_start - ti->off;
                return mmap_base + data_start + ti->off;
            };

            const TInfo * ti_fc = nullptr;
            if (!find_t("fc.weight", ti_fc)) return QUMA_ERR_INVALID_FORMAT;
            const uint32_t main_tt = ti_fc->tt;
            if (main_tt != 2 && main_tt != 8) {
                err_out = "DFlash2: unsupported GGUF weight type (expected Q4_0=2 or Q8_0=8)";
                return QUMA_ERR_UNSUPPORTED;
            }
            is_w8 = (main_tt == 8);
            use_f16_small = is_w8;
            use_w8_conv_proj = is_w8 && prefer_blk64;

            const TInfo * ti_sp = nullptr;
            const TInfo * ti_sn = nullptr;
            if (!find_t("selector_predecessor.weight", ti_sp)) return QUMA_ERR_INVALID_FORMAT;
            if (!find_t("selector_successor.weight", ti_sn)) return QUMA_ERR_INVALID_FORMAT;
            if ((ti_sp->tt != 2 && ti_sp->tt != 8) || ti_sn->tt != ti_sp->tt) {
                err_out = "DFlash2: unsupported or mismatched selector GGUF weight type (expected Q4_0=2 or Q8_0=8)";
                return QUMA_ERR_UNSUPPORTED;
            }
            sel_fmt = (ti_sp->tt == 8) ? SEL_Q8_0 : SEL_Q4_0;
            const size_t sel_need = (size_t) vocab_size * selector_row_bytes();
            sel_prev_ptr = tsrc_checked("selector_predecessor.weight", sel_need, &sel_prev_bytes);
            if (!sel_prev_ptr) return QUMA_ERR_INVALID_FORMAT;
            sel_next_ptr = tsrc_checked("selector_successor.weight", sel_need, &sel_next_bytes);
            if (!sel_next_ptr) return QUMA_ERR_INVALID_FORMAT;

            auto align256 = [](size_t x) { return (x + 255ULL) & ~255ULL; };
            auto raw_q_bytes = [&](int M, int K) { return (size_t) M * (K / 32) * (is_w8 ? 34ULL : 18ULL); };
            auto w_bytes = [&](int M, int K) { return align256(raw_q_bytes(M, K)); };
            const bool conv_f16 = use_f16_small && !use_w8_conv_proj;

            size_t total_b = 0;
            total_b += align256(2048 * 4) * 2;
            total_b += w_bytes(2048, 10240);
            total_b += use_f16_small ? align256(256 * 2048 * 2) : w_bytes(256, 2048);
            for (int L = 0; L < 5; ++L) {
                total_b += align256(2048 * 4) * 2 + align256(2 * 2 * 2048 * 4) * 2 + align256(128 * 4) * 2;
                total_b += (conv_f16 ? align256(512 * 2048 * 2) : w_bytes(512, 2048)) * 2;
                total_b += w_bytes(2560, 2048) + w_bytes(2048, 2048) + w_bytes(12288, 2048) + w_bytes(2048, 6144);
            }
            h_arena.assign(total_b, 0);
            size_t cur = 0;
            auto copy_f32 = [&](const std::string & tag, const std::string & gnm, size_t n) -> bool {
                const uint8_t * s = tsrc_checked(gnm, n * 4);
                if (!s) return false;
                std::memcpy(h_arena.data() + cur, s, n * 4);
                gpu_offs[tag] = { cur, 0 };
                cur += align256(n * 4);
                return true;
            };
            auto pack_mat = [&](const std::string & tag, const std::string & gnm, int M, int K, bool small_f16) -> bool {
                const uint8_t * s = tsrc_checked(gnm, raw_q_bytes(M, K));
                if (!s) return false;
                if (small_f16) {
                    dequant_q8_0_to_fp16(s, M, K, (uint16_t *)(h_arena.data() + cur));
                    gpu_offs[tag] = { cur, 0 };
                    cur += align256((size_t) M * K * 2);
                } else {
                    uint64_t sc = 0;
                    if (is_w8) pack_q8_0_rows_to_w8a8_soa(s, M, K, h_arena.data() + cur, M, 0, sc);
                    else       pack_q4_0_rows_to_g32_soa (s, M, K, h_arena.data() + cur, M, 0, sc);
                    gpu_offs[tag] = { cur, sc };
                    cur += w_bytes(M, K);
                }
                return true;
            };

            if (!copy_f32("enc.output_norm", "enc.output_norm.weight", 2048)) return QUMA_ERR_INVALID_FORMAT;
            if (!pack_mat("fc",              "fc.weight", 2048, 10240, false)) return QUMA_ERR_INVALID_FORMAT;
            if (!copy_f32("output_norm",     "output_norm.weight", 2048)) return QUMA_ERR_INVALID_FORMAT;
            if (!pack_mat("sel_hidden",      "selector_hidden.weight", 256, 2048, use_f16_small)) return QUMA_ERR_INVALID_FORMAT;

            for (int L = 0; L < 5; ++L) {
                std::string gp = "blk." + std::to_string(L) + ".";
                std::string dp = "L" + std::to_string(L) + ".";
                if (!copy_f32(dp + "attn_norm",      gp + "attn_norm.weight", 2048)) return QUMA_ERR_INVALID_FORMAT;
                if (!copy_f32(dp + "attn_conv_base", gp + "attn_conv_base", 2 * 2 * 2048)) return QUMA_ERR_INVALID_FORMAT;
                if (!pack_mat(dp + "attn_conv_proj", gp + "attn_conv_proj.weight", 512, 2048, conv_f16)) return QUMA_ERR_INVALID_FORMAT;
                if (!copy_f32(dp + "attn_q_norm",    gp + "attn_q_norm.weight", 128)) return QUMA_ERR_INVALID_FORMAT;
                if (!copy_f32(dp + "attn_k_norm",    gp + "attn_k_norm.weight", 128)) return QUMA_ERR_INVALID_FORMAT;

                const uint8_t * sq = tsrc_checked(gp + "attn_q.weight", raw_q_bytes(2048, 2048));
                const uint8_t * sk = tsrc_checked(gp + "attn_k.weight", raw_q_bytes(256,  2048));
                const uint8_t * sv = tsrc_checked(gp + "attn_v.weight", raw_q_bytes(256,  2048));
                if (!sq || !sk || !sv) return QUMA_ERR_INVALID_FORMAT;
                uint64_t sc_qkv = 0;
                if (is_w8) {
                    pack_q8_0_rows_to_w8a8_soa(sq, 2048, 2048, h_arena.data() + cur, 2560, 0,    sc_qkv);
                    pack_q8_0_rows_to_w8a8_soa(sk, 256,  2048, h_arena.data() + cur, 2560, 2048, sc_qkv);
                    pack_q8_0_rows_to_w8a8_soa(sv, 256,  2048, h_arena.data() + cur, 2560, 2304, sc_qkv);
                } else {
                    pack_q4_0_rows_to_g32_soa (sq, 2048, 2048, h_arena.data() + cur, 2560, 0,    sc_qkv);
                    pack_q4_0_rows_to_g32_soa (sk, 256,  2048, h_arena.data() + cur, 2560, 2048, sc_qkv);
                    pack_q4_0_rows_to_g32_soa (sv, 256,  2048, h_arena.data() + cur, 2560, 2304, sc_qkv);
                }
                gpu_offs[dp + "attn_qkv"] = { cur, sc_qkv };
                cur += w_bytes(2560, 2048);

                if (!pack_mat(dp + "attn_o",         gp + "attn_output.weight", 2048, 2048, false)) return QUMA_ERR_INVALID_FORMAT;
                if (!copy_f32(dp + "ffn_norm",       gp + "ffn_norm.weight", 2048)) return QUMA_ERR_INVALID_FORMAT;
                if (!copy_f32(dp + "ffn_conv_base",  gp + "ffn_conv_base", 2 * 2 * 2048)) return QUMA_ERR_INVALID_FORMAT;
                if (!pack_mat(dp + "ffn_conv_proj",  gp + "ffn_conv_proj.weight", 512, 2048, conv_f16)) return QUMA_ERR_INVALID_FORMAT;

                const uint8_t * sg = tsrc_checked(gp + "ffn_gate.weight", raw_q_bytes(6144, 2048));
                const uint8_t * su = tsrc_checked(gp + "ffn_up.weight",   raw_q_bytes(6144, 2048));
                if (!sg || !su) return QUMA_ERR_INVALID_FORMAT;
                uint64_t sc_gu = 0;
                if (is_w8) {
                    pack_q8_0_rows_to_w8a8_soa(sg, 6144, 2048, h_arena.data() + cur, 12288, 0,    sc_gu);
                    pack_q8_0_rows_to_w8a8_soa(su, 6144, 2048, h_arena.data() + cur, 12288, 6144, sc_gu);
                } else {
                    pack_q4_0_rows_to_g32_soa (sg, 6144, 2048, h_arena.data() + cur, 12288, 0,    sc_gu);
                    pack_q4_0_rows_to_g32_soa (su, 6144, 2048, h_arena.data() + cur, 12288, 6144, sc_gu);
                }
                gpu_offs[dp + "ffn_gu"] = { cur, sc_gu };
                cur += w_bytes(12288, 2048);

                if (!pack_mat(dp + "ffn_down",       gp + "ffn_down.weight", 2048, 6144, false)) return QUMA_ERR_INVALID_FORMAT;
            }
        }

        const size_t total_gpu_b = h_arena.size();
        auto it_cut1 = gpu_offs.find("L2.attn_norm");
        auto it_cut2 = gpu_offs.find("L4.attn_norm");
        if (it_cut1 == gpu_offs.end() || it_cut2 == gpu_offs.end()) {
            err_out = "DFlash2: internal weight slab boundary missing";
            return QUMA_ERR_INTERNAL;
        }
        const size_t cut1 = it_cut1->second.first;
        const size_t cut2 = it_cut2->second.first;
        const size_t slab_starts[3] = { 0, cut1, cut2 };
        const size_t slab_sizes[3]  = { cut1, cut2 - cut1, total_gpu_b - cut2 };
        for (int s = 0; s < 3; ++s) {
            hipError_t e = hipMalloc(&d_weight_slabs[s], slab_sizes[s]);
            if (e != hipSuccess) return quma_hip_err(e, "df2 hipMalloc weight slab", err_out);
            e = hipMemcpy(d_weight_slabs[s], h_arena.data() + slab_starts[s], slab_sizes[s], hipMemcpyHostToDevice);
            if (e != hipSuccess) return quma_hip_err(e, "df2 hipMemcpy weight slab", err_out);
        }
        std::vector<uint8_t>().swap(h_arena);

        auto slab_ptr = [&](size_t off) -> const uint8_t * {
            if (off < cut1) return (const uint8_t *) d_weight_slabs[0] + off;
            if (off < cut2) return (const uint8_t *) d_weight_slabs[1] + (off - cut1);
            return (const uint8_t *) d_weight_slabs[2] + (off - cut2);
        };
        auto find_off = [&](const std::string & nm, std::pair<size_t, uint64_t> & pr) -> bool {
            auto it = gpu_offs.find(nm);
            if (it == gpu_offs.end()) { err_out = "DFlash2: internal missing offset: " + nm; return false; }
            pr = it->second;
            return true;
        };
        std::pair<size_t, uint64_t> pr{};
        auto bind_f32 = [&](const std::string & nm, const float *& out) -> bool {
            if (!find_off(nm, pr)) return false;
            out = (const float *) slab_ptr(pr.first); return true;
        };
        auto bind_f16 = [&](const std::string & nm, const half *& out) -> bool {
            if (!find_off(nm, pr)) return false;
            out = (const half *) slab_ptr(pr.first); return true;
        };
        auto bind_wm = [&](const std::string & nm, WMat & out) -> bool {
            if (!find_off(nm, pr)) return false;
            out = { slab_ptr(pr.first), pr.second }; return true;
        };

        if (!bind_f32("enc.output_norm", enc_output_norm) ||
            !bind_wm ("fc",              fc) ||
            !bind_f32("output_norm",     output_norm)) return QUMA_ERR_INTERNAL;
        if (use_f16_small) { if (!bind_f16("sel_hidden", sel_hidden_f16)) return QUMA_ERR_INTERNAL; }
        else               { if (!bind_wm ("sel_hidden", sel_hidden))     return QUMA_ERR_INTERNAL; }

        const bool bind_conv_f16 = use_f16_small && !use_w8_conv_proj;
        for (int L = 0; L < 5; ++L) {
            std::string dp = "L" + std::to_string(L) + ".";
            auto & lw = layers[L];
            if (!bind_f32(dp + "attn_norm",      lw.attn_norm) ||
                !bind_f32(dp + "attn_conv_base", lw.attn_conv_base) ||
                !bind_wm (dp + "attn_qkv",       lw.attn_qkv) ||
                !bind_wm (dp + "attn_o",         lw.attn_o) ||
                !bind_f32(dp + "attn_q_norm",    lw.attn_q_norm) ||
                !bind_f32(dp + "attn_k_norm",    lw.attn_k_norm) ||
                !bind_f32(dp + "ffn_norm",       lw.ffn_norm) ||
                !bind_f32(dp + "ffn_conv_base",  lw.ffn_conv_base) ||
                !bind_wm (dp + "ffn_gu",         lw.ffn_gu) ||
                !bind_wm (dp + "ffn_down",       lw.ffn_down)) return QUMA_ERR_INTERNAL;
            if (bind_conv_f16) {
                if (!bind_f16(dp + "attn_conv_proj", lw.attn_conv_proj_f16) ||
                    !bind_f16(dp + "ffn_conv_proj",  lw.ffn_conv_proj_f16)) return QUMA_ERR_INTERNAL;
            } else {
                if (!bind_wm(dp + "attn_conv_proj", lw.attn_conv_proj) ||
                    !bind_wm(dp + "ffn_conv_proj",  lw.ffn_conv_proj)) return QUMA_ERR_INTERNAL;
            }
        }

        // Physical KV capacity (SWA ring buffer when swa > 0 and target_max_ctx > swa):
        //   - target_max_ctx <= swa (e.g. 2048): allocate target_max_ctx + 16 (10.08 MiB @ 2K -> 0 regression on 8G UMA)
        //   - target_max_ctx >  swa (e.g. 32K..256K): fixed power-of-two ring >= swa + 16 (4096 = 20.00 MiB for swa=2048)
        if (swa > 0 && target_max_ctx > swa) {
            int p2 = 1;
            const int min_ring = swa + 16;
            while (p2 < min_ring) p2 <<= 1;
            kv_ring_cap  = p2;
            kv_ring_mask = p2 - 1;
        } else {
            kv_ring_cap  = std::max(2048, target_max_ctx) + 16;
            kv_ring_mask = 0;
        }

        const size_t kv_one = (size_t) kv_ring_cap * 2 * 128 * 2;
        const size_t kv_tot = 5ULL * 2 * kv_one + 4096;
        hipError_t e = hipMalloc(&d_kv, kv_tot);
        if (e != hipSuccess) {
            if (e == hipErrorMemoryAllocation) {
                size_t fb = 0, tb = 0; (void) hipMemGetInfo(&fb, &tb);
                char msg[384];
                std::snprintf(msg, sizeof(msg),
                    "DFlash2: out of GPU memory allocating draft KV (ctx_len=%d, ring_cap=%d, df2_kv=%.1f MiB, "
                    "VRAM Free=%.2f / %.2f GiB); lower --ctx or run with --no-draft",
                    target_max_ctx, kv_ring_cap, kv_tot / 1048576.0, fb / 1073741824.0, tb / 1073741824.0);
                err_out = msg;
                return QUMA_ERR_OUT_OF_MEMORY;
            }
            return quma_hip_err(e, "df2 hipMalloc d_kv", err_out);
        }
        e = hipMemset(d_kv, 0, kv_tot);
        if (e != hipSuccess) return quma_hip_err(e, "df2 hipMemset d_kv", err_out);
        uint8_t * kvp = (uint8_t *) d_kv;
        for (int L = 0; L < 5; ++L) { d_kv_k[L] = (half *) kvp; kvp += kv_one; d_kv_v[L] = (half *) kvp; kvp += kv_one; }

        const size_t sc_tot = 3ULL * 1024 * 1024;
        e = hipMalloc(&d_scratch, sc_tot);
        if (e != hipSuccess) return quma_hip_err(e, "df2 hipMalloc d_scratch", err_out);
        uint8_t * sp = (uint8_t *) d_scratch;
        auto alloc_s = [&](size_t nb) -> void * {
            void * r = sp;
            sp += (nb + 255ULL) & ~255ULL;
            return ((size_t)(sp - (uint8_t *) d_scratch) <= sc_tot) ? r : nullptr;
        };
        d_tap_gather = (float *)   alloc_s(16ULL * 10240 * 4);
        d_inj_h      = (float *)   alloc_s(16ULL * 2048 * 4);
        d_cur        = (float *)   alloc_s(8ULL  * 2048 * 4);
        d_norm       = (float *)   alloc_s(16ULL * 2048 * 4);
        d_dyn        = (float *)   alloc_s(8ULL  * 512  * 4);
        d_qkv        = (float *)   alloc_s(16ULL * 2560 * 4);
        d_q_rope     = (float *)   alloc_s(8ULL  * 2048 * 4);
        d_attn_o     = (float *)   alloc_s(8ULL  * 2048 * 4);
        d_proj_o     = (float *)   alloc_s(8ULL  * 2048 * 4);
        d_ffn_gu     = (float *)   alloc_s(8ULL  * 12288 * 4);
        d_gate       = (float *)   alloc_s(7ULL  * 256  * 4);
        d_xlo4       = (uint4 *)   alloc_s(16ULL * 640  * 16);
        d_xhi4       = (uint4 *)   alloc_s(16ULL * 320  * 16);
        d_xds        = (float2 *)  alloc_s(16ULL * 320  * 8);
        d_kv_ctx     = (int32_t *) alloc_s(16);
        d_inj_kv_ctx = (int32_t *) alloc_s(16);
        d_path       = (int32_t *) alloc_s(64);
        d_part_ids   = (int32_t *) alloc_s(7ULL * 256 * 4);
        d_part_vals  = (float   *) alloc_s(7ULL * 256 * 4);
        d_top_ids    = (int32_t *) alloc_s(7ULL * 16 * 4);
        d_top_vals   = (float   *) alloc_s(7ULL * 16 * 4);
        if (!d_top_vals) {
            err_out = "DFlash2: scratch arena overflow";
            return QUMA_ERR_INTERNAL;
        }

        if ((e = hipHostMalloc(&h_embd_pin,    8ULL * 2048 * 4, hipHostMallocDefault)) != hipSuccess) return quma_hip_err(e, "df2 pin embd", err_out);
        if ((e = hipHostMalloc(&h_kv_pin,      16,              hipHostMallocDefault)) != hipSuccess) return quma_hip_err(e, "df2 pin kv", err_out);
        if ((e = hipHostMalloc(&h_inj_kv_ring, 16 * 4,          hipHostMallocDefault)) != hipSuccess) return quma_hip_err(e, "df2 pin inj kv", err_out);
        if ((e = hipHostMalloc(&h_path_pin,    64,              hipHostMallocDefault)) != hipSuccess) return quma_hip_err(e, "df2 pin path", err_out);
        if ((e = hipHostMalloc(&h_ids_pin,  7ULL * 16 * 4,   hipHostMallocDefault)) != hipSuccess) return quma_hip_err(e, "df2 pin ids", err_out);
        if ((e = hipHostMalloc(&h_vals_pin, 7ULL * 16 * 4,   hipHostMallocDefault)) != hipSuccess) return quma_hip_err(e, "df2 pin vals", err_out);
        if ((e = hipHostMalloc(&h_gate_pin, 7ULL * 256 * 4,  hipHostMallocDefault)) != hipSuccess) return quma_hip_err(e, "df2 pin gate", err_out);

        double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        size_t free_b = 0, tot_b = 0; (void) hipMemGetInfo(&free_b, &tot_b);
        const char * mode_str = (sel_fmt == SEL_BF16)
                              ? (use_w8_conv_proj ? "BF16->W8A8+W8CONV+BF16_SEL" : "BF16->W8A8+FP16+BF16_SEL")
                              : (is_w8 ? (use_w8_conv_proj ? "Q8_0->W8A8+W8CONV+Q8_SEL" : "Q8_0->W8A8+FP16+Q8_SEL")
                                       : "Q4_0->W4A8+Q4_SEL");
        logger.logf(QUMA_LOG_INFO, "[DFlash2] Loaded %s (%s) in %.1f ms | GPU=%.1f MiB (KV=%.1f MiB, %s=%d) | VRAM Free=%.2f GiB",
                    path, mode_str, load_ms, (total_gpu_b + kv_tot + sc_tot) / 1048576.0,
                    kv_tot / 1048576.0, kv_ring_mask ? "ring" : "linear", kv_ring_cap, free_b / 1073741824.0);
        return QUMA_OK;
    }

    void reset() {
        kv_ctx = 0;
        ema_acc = 4.2f;
        adapt_acc = 8.2f;
        adapt_try = 10.0f;
        adapt_last_depth = 0;
    }

    void record_acceptance(int n_accepted_draft) {
        ema_acc = ema_acc * 0.80f + (float)(n_accepted_draft + 1) * 0.20f;
        if (adapt_last_depth <= 0) return;
        const float decay = 0.88f;
        const int acc_d = std::min(n_accepted_draft, adapt_last_depth);
        const int try_d = acc_d + (acc_d < adapt_last_depth ? 1 : 0);
        adapt_acc = adapt_acc * decay + (float) acc_d;
        adapt_try = adapt_try * decay + (float) std::max(1, try_d);
        adapt_last_depth = 0;
    }

    // During target-only decoding no speculative gather can be in flight
    // on another stream. Reuse the 16-row gather buffer until the next
    // projection, keeping the pending count local to the generation call.
    QumaStatus append_target_features(hipStream_t stream, const float * features,
                                      int & pending, std::string & err_out) {
        constexpr size_t width = 5 * 2048;
        hipError_t e = hipMemcpyAsync(d_tap_gather + pending * width, features,
                                      width * sizeof(float), hipMemcpyDeviceToDevice, stream);
        if (e != hipSuccess) return quma_hip_err(e, "df2 stage target features", err_out);
        if (++pending == 16) return flush_target_features(stream, pending, err_out);
        return QUMA_OK;
    }

    QumaStatus flush_target_features(hipStream_t stream, int & pending, std::string & err_out) {
        if (!pending) return QUMA_OK;
        QumaStatus status = inject_features(stream, d_tap_gather, nullptr, pending, err_out);
        if (status == QUMA_OK) pending = 0;
        return status;
    }

    void enqueue_inject_body(hipStream_t stream, const float * d_tap_feats, bool do_gather, int n_acc,
                             const int32_t * d_pos_ptr, int kv_imm) {
        const float * feat_src = d_tap_feats;
        if (do_gather) {
            k_df2_gather_tap_rows<<<dim3(40, n_acc), 256, 0, stream>>>(d_tap_feats, d_path, d_tap_gather);
            feat_src = d_tap_gather;
        }
        float * d_xsc = (float *) d_xds;

        if (is_w8) {
            const bool gm = prefer_blk64 && (n_acc != 3);
            const int gm_n = gm ? n_acc : 0;
            k_quma_quant_i8_g32<<<dim3(10240 / 256, n_acc), 256, 0, stream>>>(feat_src, d_xlo4, d_xsc, 10240, gm_n);
            quma_launch_dense_w8a8(stream, fc.ptr, fc.sc_off, d_xlo4, d_xsc, d_inj_h, 2048, 10240, n_acc, true, 0, gm);
            k_df2_rmsnorm_quant_i8_g32<<<n_acc, 256, 0, stream>>>(d_inj_h, enc_output_norm, nullptr, d_xlo4, d_xsc, rms_eps, gm_n);
            for (int L = 0; L < 5; ++L) {
                const auto & lw = layers[L];
                quma_launch_dense_w8a8(stream, lw.attn_qkv.ptr, lw.attn_qkv.sc_off, d_xlo4, d_xsc, d_qkv, 512, 2048, n_acc, false, 2048, gm);
                k_df2_qk_norm_rope_kv_fused<<<dim3(2, n_acc), 128, 0, stream>>>(
                    d_qkv, 512, 0, 256, nullptr, lw.attn_k_norm, d_pos_ptr, kv_imm, nullptr,
                    d_kv_k[L], d_kv_v[L], rms_eps, rope_theta, 1, kv_ring_mask);
            }
        } else {
            const int K_g = 2048 >> 5;
            const size_t kv_qs_off = (size_t)(2048 >> 5) * K_g * 32 * sizeof(uint4);
            const size_t kv_sc_off = (size_t)(2048 >> 5) * K_g * 32 * sizeof(uint16_t);
            k_quma_quant_split4_g32<<<dim3(10240 / 256, n_acc), 256, 0, stream>>>(feat_src, d_xlo4, d_xhi4, d_xds, 10240);
            quma_launch_dense_w4a8(stream, fc.ptr, fc.sc_off, d_xlo4, d_xhi4, d_xds, d_inj_h, 2048, 10240, n_acc, true);
            k_df2_rmsnorm_quant_g32<<<n_acc, 256, 0, stream>>>(d_inj_h, enc_output_norm, nullptr, d_xlo4, d_xhi4, d_xds, rms_eps);
            for (int L = 0; L < 5; ++L) {
                const auto & lw = layers[L];
                const uint8_t * kv_qs = (const uint8_t *) lw.attn_qkv.ptr + kv_qs_off;
                const uint64_t  kv_sc = (lw.attn_qkv.sc_off - kv_qs_off) + kv_sc_off;
                quma_launch_dense_w4a8(stream, kv_qs, kv_sc, d_xlo4, d_xhi4, d_xds, d_qkv, 512, 2048, n_acc, false);
                k_df2_qk_norm_rope_kv_fused<<<dim3(2, n_acc), 128, 0, stream>>>(
                    d_qkv, 512, 0, 256, nullptr, lw.attn_k_norm, d_pos_ptr, kv_imm, nullptr,
                    d_kv_k[L], d_kv_v[L], rms_eps, rope_theta, 1, kv_ring_mask);
            }
        }
    }

    QumaStatus inject_features(hipStream_t stream, const float * d_tap_feats,
                               const int32_t * h_path, int n_acc, std::string & err_out) {
        if (n_acc <= 0) return QUMA_OK;
        if (kv_ring_mask == 0 && kv_ctx + n_acc > kv_ring_cap) {
            err_out = "DFlash2: inject_features exceeds draft KV capacity";
            return QUMA_ERR_CONTEXT_OVERFLOW;
        }
        if (!h_path && n_acc > 16) {
            for (int off = 0; off < n_acc; off += 16) {
                const int chunk = std::min(16, n_acc - off);
                QumaStatus st = inject_features(stream, d_tap_feats + (size_t) off * 10240, nullptr, chunk, err_out);
                if (st != QUMA_OK) return st;
            }
            return QUMA_OK;
        }
        if (n_acc > 16) {
            err_out = "DFlash2: gathered inject_features n_acc > 16";
            return QUMA_ERR_CONTEXT_OVERFLOW;
        }
        if (h_path) {
            std::memcpy(h_path_pin, h_path, (size_t) n_acc * 4);
            hipError_t e = hipMemcpyAsync(d_path, h_path_pin, (size_t) n_acc * 4, hipMemcpyHostToDevice, stream);
            if (e != hipSuccess) return quma_hip_err(e, "df2 inject path H2D", err_out);
        }

        int mode = -1;
        if (!h_path && d_tap_feats == d_tap_gather) {
            mode = 2;
        } else if (h_path) {
            if (cached_inject_tap_ptr != d_tap_feats) {
                invalidate_inject_graphs(false);
                cached_inject_tap_ptr = d_tap_feats;
            }
            mode = 1;
        } else {
            if (!cached_inject_tap_ptr) cached_inject_tap_ptr = d_tap_feats;
            if (d_tap_feats == cached_inject_tap_ptr) mode = 0;
        }

        if (use_graph && mode >= 0) {
            const uint32_t slot = (inj_kv_idx++) & 15u;
            h_inj_kv_ring[slot] = kv_ctx;
            hipError_t e = hipMemcpyAsync(d_inj_kv_ctx, &h_inj_kv_ring[slot], 4, hipMemcpyHostToDevice, stream);
            if (e != hipSuccess) return quma_hip_err(e, "df2 inject kv H2D", err_out);
            bool can_graph = (inject_graphs[mode][n_acc] != nullptr);
            if (!can_graph) {
                size_t fb = 0, tb = 0;
                if (prefer_blk64 || (hipMemGetInfo(&fb, &tb) == hipSuccess && fb >= 128ULL * 1024 * 1024)) {
                    hipGraph_t g = nullptr;
                    if (hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal) == hipSuccess) {
                        enqueue_inject_body(stream, d_tap_feats, mode == 1, n_acc, d_inj_kv_ctx, -1);
                        if (hipStreamEndCapture(stream, &g) == hipSuccess && g) {
                            (void) hipGraphInstantiate(&inject_graphs[mode][n_acc], g, nullptr, nullptr, 0);
                            (void) hipGraphDestroy(g);
                            can_graph = (inject_graphs[mode][n_acc] != nullptr);
                        }
                    }
                }
            }
            if (can_graph) {
                e = hipGraphLaunch(inject_graphs[mode][n_acc], stream);
                if (e != hipSuccess) return quma_hip_err(e, "df2 inject graph launch", err_out);
            } else {
                enqueue_inject_body(stream, d_tap_feats, mode == 1, n_acc, d_inj_kv_ctx, -1);
            }
        } else {
            enqueue_inject_body(stream, d_tap_feats, h_path != nullptr, n_acc, d_kv_ctx, kv_ctx);
        }
        kv_ctx += n_acc;
        return QUMA_OK;
    }

    void enqueue_draft_block_body(
            hipStream_t stream,
            const void * lm_head_ptr, uint64_t lm_head_sc_off,
            float * d_shared_logits, int draft_vocab, int n_active,
            bool lm_head_is_lm4 = false) {
        const int A = n_active;
        const int B_run = causal ? (A + 1) : block_size;
        float * d_xsc = (float *) d_xds;

        if (is_w8) {
            const bool gm = prefer_blk64 && (B_run != 3);
            const int gm_n = gm ? B_run : 0;
            for (int L = 0; L < 5; ++L) {
                const auto & lw = layers[L];
                if (use_w8_conv_proj) {
                    k_df2_rmsnorm_quant_i8_g32<<<B_run, 256, 0, stream>>>(d_cur, lw.attn_norm, d_norm, d_xlo4, d_xsc, rms_eps, gm_n);
                    quma_launch_dense_w8a8(stream, lw.attn_conv_proj.ptr, lw.attn_conv_proj.sc_off, d_xlo4, d_xsc, d_dyn, 512, 2048, B_run, true, 0, gm);
                } else {
                    k_df2_rmsnorm_quant_i8_g32<<<B_run, 256, 0, stream>>>(d_cur, lw.attn_norm, d_norm, nullptr, nullptr, rms_eps);
                    quma_launch_matvec_f16(stream, lw.attn_conv_proj_f16, d_norm, d_dyn, 512, 2048, B_run);
                }
                k_df2_conv_in_quant_i8_g32<<<dim3(8, B_run), 256, 0, stream>>>(d_norm, d_dyn, lw.attn_conv_base, d_xlo4, d_xsc, gm_n);

                quma_launch_dense_w8a8(stream, lw.attn_qkv.ptr, lw.attn_qkv.sc_off, d_xlo4, d_xsc, d_qkv, 2560, 2048, B_run, true, 0, gm);
                k_df2_qk_norm_rope_kv_fused<<<dim3(18, B_run), 128, 0, stream>>>(
                    d_qkv, 2560, 2048, 2304, lw.attn_q_norm, lw.attn_k_norm, d_kv_ctx, -1, d_q_rope,
                    d_kv_k[L], d_kv_v[L], rms_eps, rope_theta, 0, kv_ring_mask);
                if (prefer_blk64 && B_run >= 2) {
                    k_df2_gqa_attn_shared_kv_quant<2, true><<<dim3(2, (B_run + 1) / 2), 256, 0, stream>>>(
                        d_q_rope, d_kv_k[L], d_kv_v[L], d_kv_ctx, d_xlo4, d_xsc, B_run, swa, causal, kv_ring_mask, gm_n);
                } else {
                    k_df2_gqa_attn<<<dim3(4, B_run), 128, 0, stream>>>(
                        d_q_rope, d_kv_k[L], d_kv_v[L], d_kv_ctx, d_attn_o, B_run, swa, causal, kv_ring_mask);
                    k_quma_quant_i8_g32<<<dim3(8, B_run), 256, 0, stream>>>(d_attn_o, d_xlo4, d_xsc, 2048, gm_n);
                }
                quma_launch_dense_w8a8(stream, lw.attn_o.ptr, lw.attn_o.sc_off, d_xlo4, d_xsc, d_proj_o, 2048, 2048, B_run, true, 0, gm);
                k_df2_conv_out_res_add<<<dim3(8, B_run), 256, 0, stream>>>(d_proj_o, d_dyn, lw.attn_conv_base, d_cur, d_cur);

                if (use_w8_conv_proj) {
                    k_df2_rmsnorm_quant_i8_g32<<<B_run, 256, 0, stream>>>(d_cur, lw.ffn_norm, d_norm, d_xlo4, d_xsc, rms_eps, gm_n);
                    quma_launch_dense_w8a8(stream, lw.ffn_conv_proj.ptr, lw.ffn_conv_proj.sc_off, d_xlo4, d_xsc, d_dyn, 512, 2048, B_run, true, 0, gm);
                } else {
                    k_df2_rmsnorm_quant_i8_g32<<<B_run, 256, 0, stream>>>(d_cur, lw.ffn_norm, d_norm, nullptr, nullptr, rms_eps);
                    quma_launch_matvec_f16(stream, lw.ffn_conv_proj_f16, d_norm, d_dyn, 512, 2048, B_run);
                }
                k_df2_conv_in_quant_i8_g32<<<dim3(8, B_run), 256, 0, stream>>>(d_norm, d_dyn, lw.ffn_conv_base, d_xlo4, d_xsc, gm_n);

                quma_launch_dense_w8a8(stream, lw.ffn_gu.ptr, lw.ffn_gu.sc_off, d_xlo4, d_xsc, d_ffn_gu, 12288, 2048, B_run, true, 0, gm);
                k_df2_swiglu_fused_quant_i8_g32<<<dim3(24, B_run), 256, 0, stream>>>(d_ffn_gu, d_xlo4, d_xsc, gm_n);
                quma_launch_dense_w8a8(stream, lw.ffn_down.ptr, lw.ffn_down.sc_off, d_xlo4, d_xsc, d_proj_o, 2048, 6144, B_run, true, 0, gm);
                k_df2_conv_out_res_add<<<dim3(8, B_run), 256, 0, stream>>>(d_proj_o, d_dyn, lw.ffn_conv_base, d_cur, d_cur);
            }
            if (lm_head_is_lm4) {
                const bool gm = prefer_blk64 && A > 1;
                k_df2_rmsnorm_quant_i8_g32<<<A, 256, 0, stream>>>(d_cur + 2048, output_norm, d_norm, d_xlo4, d_xsc, rms_eps, gm ? A : 0);
                quma_launch_lm4_g32(stream, lm_head_ptr, lm_head_sc_off, (const int32_t *) d_xlo4, d_xsc, d_shared_logits, draft_vocab, 2048, A, true, prefer_blk64, gm);
            } else {
                k_df2_rmsnorm_quant_g32<<<A, 256, 0, stream>>>(d_cur + 2048, output_norm, d_norm, d_xlo4, d_xhi4, d_xds, rms_eps);
                quma_launch_dense_w4a8(stream, lm_head_ptr, lm_head_sc_off, d_xlo4, d_xhi4, d_xds, d_shared_logits, draft_vocab, 2048, A, true);
            }
            k_df2_topk16_stage1<<<dim3(16, A), 256, 0, stream>>>(d_shared_logits, d_part_ids, d_part_vals, draft_vocab);
            k_df2_topk16_merge<<<A, 256, 0, stream>>>(d_part_ids, d_part_vals, d_top_ids, d_top_vals);
            quma_launch_matvec_f16(stream, sel_hidden_f16, d_norm, d_gate, 256, 2048, A, prefer_blk64);
        } else {
            for (int L = 0; L < 5; ++L) {
                const auto & lw = layers[L];
                k_df2_rmsnorm_quant_g32<<<B_run, 256, 0, stream>>>(d_cur, lw.attn_norm, d_norm, d_xlo4, d_xhi4, d_xds, rms_eps);
                quma_launch_dense_w4a8(stream, lw.attn_conv_proj.ptr, lw.attn_conv_proj.sc_off, d_xlo4, d_xhi4, d_xds, d_dyn, 512, 2048, B_run, false);
                k_df2_conv_in_quant_g32<<<dim3(8, B_run), 256, 0, stream>>>(d_norm, d_dyn, lw.attn_conv_base, d_xlo4, d_xhi4, d_xds);

                quma_launch_dense_w4a8(stream, lw.attn_qkv.ptr, lw.attn_qkv.sc_off, d_xlo4, d_xhi4, d_xds, d_qkv, 2560, 2048, B_run, true);
                k_df2_qk_norm_rope_kv_fused<<<dim3(18, B_run), 128, 0, stream>>>(
                    d_qkv, 2560, 2048, 2304, lw.attn_q_norm, lw.attn_k_norm, d_kv_ctx, -1, d_q_rope,
                    d_kv_k[L], d_kv_v[L], rms_eps, rope_theta, 0, kv_ring_mask);
                if (prefer_blk64 && B_run >= 2) {
                    k_df2_gqa_attn_shared_kv<2><<<dim3(2, (B_run + 1) / 2), 256, 0, stream>>>(
                        d_q_rope, d_kv_k[L], d_kv_v[L], d_kv_ctx, d_attn_o, B_run, swa, causal, kv_ring_mask);
                } else {
                    k_df2_gqa_attn<<<dim3(4, B_run), 128, 0, stream>>>(
                        d_q_rope, d_kv_k[L], d_kv_v[L], d_kv_ctx, d_attn_o, B_run, swa, causal, kv_ring_mask);
                }
                k_quma_quant_split4_g32<<<dim3(8, B_run), 256, 0, stream>>>(d_attn_o, d_xlo4, d_xhi4, d_xds, 2048);
                quma_launch_dense_w4a8(stream, lw.attn_o.ptr, lw.attn_o.sc_off, d_xlo4, d_xhi4, d_xds, d_proj_o, 2048, 2048, B_run, true);
                k_df2_conv_out_res_add<<<dim3(8, B_run), 256, 0, stream>>>(d_proj_o, d_dyn, lw.attn_conv_base, d_cur, d_cur);

                k_df2_rmsnorm_quant_g32<<<B_run, 256, 0, stream>>>(d_cur, lw.ffn_norm, d_norm, d_xlo4, d_xhi4, d_xds, rms_eps);
                quma_launch_dense_w4a8(stream, lw.ffn_conv_proj.ptr, lw.ffn_conv_proj.sc_off, d_xlo4, d_xhi4, d_xds, d_dyn, 512, 2048, B_run, false);
                k_df2_conv_in_quant_g32<<<dim3(8, B_run), 256, 0, stream>>>(d_norm, d_dyn, lw.ffn_conv_base, d_xlo4, d_xhi4, d_xds);

                quma_launch_dense_w4a8(stream, lw.ffn_gu.ptr, lw.ffn_gu.sc_off, d_xlo4, d_xhi4, d_xds, d_ffn_gu, 12288, 2048, B_run, true);
                k_df2_swiglu_fused_quant_g32<<<dim3(24, B_run), 256, 0, stream>>>(d_ffn_gu, d_xlo4, d_xhi4, d_xds);
                quma_launch_dense_w4a8(stream, lw.ffn_down.ptr, lw.ffn_down.sc_off, d_xlo4, d_xhi4, d_xds, d_proj_o, 2048, 6144, B_run, true);
                k_df2_conv_out_res_add<<<dim3(8, B_run), 256, 0, stream>>>(d_proj_o, d_dyn, lw.ffn_conv_base, d_cur, d_cur);
            }
            if (lm_head_is_lm4) {
                const bool gm = prefer_blk64 && A > 1;
                k_df2_rmsnorm_quant_g32<<<A, 256, 0, stream>>>(d_cur + 2048, output_norm, d_norm, d_xlo4, d_xhi4, d_xds, rms_eps);
                quma_launch_dense_w4a8(stream, sel_hidden.ptr, sel_hidden.sc_off, d_xlo4, d_xhi4, d_xds, d_gate, 256, 2048, A, false);
                k_quma_quant_i8_g32<<<dim3(8, A), 256, 0, stream>>>(d_norm, d_xlo4, d_xsc, 2048, gm ? A : 0);
                quma_launch_lm4_g32(stream, lm_head_ptr, lm_head_sc_off, (const int32_t *) d_xlo4, d_xsc, d_shared_logits, draft_vocab, 2048, A, true, prefer_blk64, gm);
                k_df2_topk16_stage1<<<dim3(16, A), 256, 0, stream>>>(d_shared_logits, d_part_ids, d_part_vals, draft_vocab);
                k_df2_topk16_merge<<<A, 256, 0, stream>>>(d_part_ids, d_part_vals, d_top_ids, d_top_vals);
            } else {
                k_df2_rmsnorm_quant_g32<<<A, 256, 0, stream>>>(d_cur + 2048, output_norm, nullptr, d_xlo4, d_xhi4, d_xds, rms_eps);
                quma_launch_dense_w4a8(stream, lm_head_ptr, lm_head_sc_off, d_xlo4, d_xhi4, d_xds, d_shared_logits, draft_vocab, 2048, A, true);
                k_df2_topk16_stage1<<<dim3(16, A), 256, 0, stream>>>(d_shared_logits, d_part_ids, d_part_vals, draft_vocab);
                k_df2_topk16_merge<<<A, 256, 0, stream>>>(d_part_ids, d_part_vals, d_top_ids, d_top_vals);
                quma_launch_dense_w4a8(stream, sel_hidden.ptr, sel_hidden.sc_off, d_xlo4, d_xhi4, d_xds, d_gate, 256, 2048, A, false);
            }
        }
    }

    QumaStatus prewarm_graph(
            hipStream_t stream,
            const void * lm_head_ptr, uint64_t lm_head_sc_off,
            float * d_shared_logits, int draft_vocab, int A,
            std::string & err_out,
            bool lm_head_is_lm4 = false) {
        if (!use_graph) return QUMA_OK;
        if (A < 1) A = 1;
        if (A > 7) A = 7;
        const int B_run = causal ? (A + 1) : block_size;
        if (B_run > kv_ring_cap) return QUMA_OK;

        std::memset(h_embd_pin, 0, (size_t) B_run * 2048 * sizeof(float));
        *h_kv_pin = 0;
        hipError_t e = hipMemcpyAsync(d_cur, h_embd_pin, (size_t) B_run * 2048 * sizeof(float), hipMemcpyHostToDevice, stream);
        if (e != hipSuccess) return quma_hip_err(e, "df2 prewarm d_cur H2D", err_out);
        e = hipMemcpyAsync(d_kv_ctx, h_kv_pin, 4, hipMemcpyHostToDevice, stream);
        if (e != hipSuccess) return quma_hip_err(e, "df2 prewarm d_kv_ctx H2D", err_out);

        if (cached_lm_ptr != lm_head_ptr || cached_lm_sc != lm_head_sc_off ||
            cached_logits != d_shared_logits || cached_lm_is_lm4 != lm_head_is_lm4) {
            e = hipStreamSynchronize(stream);
            if (e != hipSuccess) return quma_hip_err(e, "df2 prewarm sync", err_out);
            invalidate_all_draft_graphs();
            cached_lm_ptr = lm_head_ptr; cached_lm_sc = lm_head_sc_off;
            cached_logits = d_shared_logits; cached_lm_is_lm4 = lm_head_is_lm4;
        }
        const int tier = vocab_tier_of(draft_vocab);
        if (tier == 3 && tier_vocab[3] != 0 && tier_vocab[3] != draft_vocab) {
            e = hipStreamSynchronize(stream);
            if (e != hipSuccess) return quma_hip_err(e, "df2 prewarm tier3 sync", err_out);
            for (int a = 0; a < 8; ++a) {
                if (draft_graphs[3][a]) { (void) hipGraphExecDestroy(draft_graphs[3][a]); draft_graphs[3][a] = nullptr; }
            }
            tier_vocab[3] = 0;
        }
        tier_vocab[tier] = draft_vocab;
        if (!draft_graphs[tier][A]) {
            hipGraph_t g = nullptr;
            e = hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal);
            if (e != hipSuccess) return quma_hip_err(e, "df2 prewarm begin capture", err_out);
            enqueue_draft_block_body(stream, lm_head_ptr, lm_head_sc_off, d_shared_logits, draft_vocab, A, lm_head_is_lm4);
            e = hipStreamEndCapture(stream, &g);
            if (e != hipSuccess) return quma_hip_err(e, "df2 prewarm end capture", err_out);
            e = hipGraphInstantiate(&draft_graphs[tier][A], g, nullptr, nullptr, 0);
            (void) hipGraphDestroy(g);
            if (e != hipSuccess) return quma_hip_err(e, "df2 prewarm instantiate", err_out);
        }
        e = hipGraphLaunch(draft_graphs[tier][A], stream);
        if (e != hipSuccess) return quma_hip_err(e, "df2 prewarm launch", err_out);
        e = hipPeekAtLastError();
        if (e != hipSuccess) return quma_hip_err(e, "df2 prewarm kernel check", err_out);
        e = hipStreamSynchronize(stream);
        if (e != hipSuccess) return quma_hip_err(e, "df2 prewarm final sync", err_out);
        return QUMA_OK;
    }

    template<typename ReadEmbdFn, typename OverlapCpuFn>
    QumaStatus draft_tree(
            hipStream_t stream,
            int32_t anchor_tok,
            int target_n_nodes,
            bool use_tree,
            float tree_temp,
            ReadEmbdFn && read_embd_fn,
            OverlapCpuFn && overlap_cpu_fn,
            const void * lm_head_ptr, uint64_t lm_head_sc_off,
            float * d_shared_logits, int draft_vocab,
            QumaDraftTree & out_tree,
            std::string & err_out,
            bool lm_head_is_lm4 = false) {
        if (target_n_nodes < 2) target_n_nodes = 2;
        if (target_n_nodes > 8) target_n_nodes = 8;

        int eff_n_nodes = target_n_nodes;
        int A = std::min(block_size - 1, eff_n_nodes - 1);
        const float p_hat = adapt_acc / std::max(1.0f, adapt_try);
        if (adapt_enabled && target_n_nodes >= 5) {
            if (!use_tree) {
                int best_d = A;
                float best_sc = -1.0f;
                for (int d = 3; d <= std::min(7, target_n_nodes - 1); ++d) {
                    float e = 1.0f, pk = 1.0f;
                    for (int k = 1; k <= d; ++k) { pk *= p_hat; e += pk; }
                    float sc = e / (1.0f + 0.14f * (float) d);
                    if (sc > best_sc) { best_sc = sc; best_d = d; }
                }
                A = best_d;
                eff_n_nodes = A + 1;
            } else {
                const float n5_thresh = prefer_blk64 ? 1.80f : 2.65f;
                if (ema_acc < n5_thresh) {
                    A = std::min(3, A);
                    eff_n_nodes = std::min(5, target_n_nodes);
                } else if (ema_acc < 3.70f) {
                    A = std::min(5, A);
                    eff_n_nodes = std::min(6, target_n_nodes);
                }
            }
        }
        const int B_run = causal ? (A + 1) : block_size;
        if (kv_ring_mask == 0 && kv_ctx + B_run > kv_ring_cap) {
            err_out = "DFlash2: draft block exceeds draft KV capacity";
            return QUMA_ERR_CONTEXT_OVERFLOW;
        }

        read_embd_fn(anchor_tok, h_embd_pin);
        read_embd_fn(mask_token_id, h_embd_pin + 2048);
        for (int i = 2; i < B_run; ++i) std::memcpy(h_embd_pin + (size_t) i * 2048, h_embd_pin + 2048, 2048 * 4);
        *h_kv_pin = kv_ctx;

        hipError_t e = hipMemcpyAsync(d_cur, h_embd_pin, (size_t) B_run * 2048 * 4, hipMemcpyHostToDevice, stream);
        if (e != hipSuccess) return quma_hip_err(e, "df2 d_cur H2D", err_out);
        e = hipMemcpyAsync(d_kv_ctx, h_kv_pin, 4, hipMemcpyHostToDevice, stream);
        if (e != hipSuccess) return quma_hip_err(e, "df2 d_kv_ctx H2D", err_out);

        if (use_graph) {
            if (cached_lm_ptr != lm_head_ptr || cached_lm_sc != lm_head_sc_off ||
                cached_logits != d_shared_logits || cached_lm_is_lm4 != lm_head_is_lm4) {
                e = hipStreamSynchronize(stream);
                if (e != hipSuccess) return quma_hip_err(e, "df2 sync before graph rebuild", err_out);
                invalidate_all_draft_graphs();
                cached_lm_ptr = lm_head_ptr; cached_lm_sc = lm_head_sc_off;
                cached_logits = d_shared_logits; cached_lm_is_lm4 = lm_head_is_lm4;
            }
            const int tier = vocab_tier_of(draft_vocab);
            if (tier == 3 && tier_vocab[3] != 0 && tier_vocab[3] != draft_vocab) {
                e = hipStreamSynchronize(stream);
                if (e != hipSuccess) return quma_hip_err(e, "df2 sync before tier3 rebuild", err_out);
                for (int a = 0; a < 8; ++a) {
                    if (draft_graphs[3][a]) { (void) hipGraphExecDestroy(draft_graphs[3][a]); draft_graphs[3][a] = nullptr; }
                }
                tier_vocab[3] = 0;
            }
            tier_vocab[tier] = draft_vocab;
            if (!draft_graphs[tier][A]) {
                hipGraph_t g = nullptr;
                e = hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal);
                if (e != hipSuccess) return quma_hip_err(e, "df2 begin capture", err_out);
                enqueue_draft_block_body(stream, lm_head_ptr, lm_head_sc_off, d_shared_logits, draft_vocab, A, lm_head_is_lm4);
                e = hipStreamEndCapture(stream, &g);
                if (e != hipSuccess) return quma_hip_err(e, "df2 end capture", err_out);
                e = hipGraphInstantiate(&draft_graphs[tier][A], g, nullptr, nullptr, 0);
                (void) hipGraphDestroy(g);
                if (e != hipSuccess) return quma_hip_err(e, "df2 instantiate graph", err_out);
            }
            e = hipGraphLaunch(draft_graphs[tier][A], stream);
            if (e != hipSuccess) return quma_hip_err(e, "df2 graph launch", err_out);
        } else {
            enqueue_draft_block_body(stream, lm_head_ptr, lm_head_sc_off, d_shared_logits, draft_vocab, A, lm_head_is_lm4);
        }
        if ((e = hipPeekAtLastError()) != hipSuccess)
            return quma_hip_err(e, "df2 draft kernel launch", err_out);

        if ((e = hipMemcpyAsync(h_ids_pin,  d_top_ids,  (size_t) A * 16 * 4,  hipMemcpyDeviceToHost, stream)) != hipSuccess)
            return quma_hip_err(e, "df2 ids D2H", err_out);
        if ((e = hipMemcpyAsync(h_vals_pin, d_top_vals, (size_t) A * 16 * 4,  hipMemcpyDeviceToHost, stream)) != hipSuccess)
            return quma_hip_err(e, "df2 vals D2H", err_out);
        if ((e = hipMemcpyAsync(h_gate_pin, d_gate,     (size_t) A * 256 * 4, hipMemcpyDeviceToHost, stream)) != hipSuccess)
            return quma_hip_err(e, "df2 gate D2H", err_out);

        overlap_cpu_fn();
        if ((e = hipStreamSynchronize(stream)) != hipSuccess)
            return quma_hip_err(e, "df2 draft sync", err_out);

        const int max_depth = A;
        {
            const size_t rb = selector_row_bytes();
            QumaVMemRange vmem[256];
            size_t nv = 0;
            auto add_sel = [&](const uint8_t * base, size_t max_bytes, int32_t tok_id) {
                if (base && tok_id >= 0 && ((size_t) tok_id + 1ULL) * rb <= max_bytes && nv < 256) {
                    vmem[nv].addr = const_cast<uint8_t *>(base + (size_t) tok_id * rb);
                    vmem[nv].len  = rb;
                    ++nv;
                }
            };
            add_sel(sel_prev_ptr, sel_prev_bytes, anchor_tok);
            for (int k = 0; k < max_depth * 16; ++k) add_sel(sel_next_ptr, sel_next_bytes, h_ids_pin[k]);
            for (int k = 0; k < (max_depth - 1) * 16; ++k) add_sel(sel_prev_ptr, sel_prev_bytes, h_ids_pin[k]);
            quma_prefetch_vmem(vmem, nv);
        }
        float scores[7][16][16];
        float succ_buf[16][256];
        float prev_buf[256];
        float cond_buf[256];
        const bool use_avx2 = quma_cpu_has_avx2_fma_f16c();

        prefetch_selector_row_256(sel_prev_ptr, sel_prev_bytes, anchor_tok);
        for (int j = 0; j < 16; ++j) prefetch_selector_row_256(sel_next_ptr, sel_next_bytes, h_ids_pin[j]);

        for (int p = 0; p < max_depth; ++p) {
            const int32_t * cids = h_ids_pin  + p * 16;
            const float   * uval = h_vals_pin + p * 16;
            const float   * gvec = h_gate_pin + p * 256;
            for (int j = 0; j < 16; ++j) {
                if (j + 2 < 16) prefetch_selector_row_256(sel_next_ptr, sel_next_bytes, cids[j + 2]);
                dequant_selector_row_256(sel_next_ptr, sel_next_bytes, cids[j], succ_buf[j]);
            }
            const int n_pred = (p == 0) ? 1 : 16;
            for (int i = 0; i < n_pred; ++i) {
                if (i + 2 < n_pred) prefetch_selector_row_256(sel_prev_ptr, sel_prev_bytes, h_ids_pin[(p - 1) * 16 + i + 2]);
                if (p + 1 < max_depth) {
                    if (p == 0) {
                        for (int k = 0; k < 16; ++k) {
                            prefetch_selector_row_256(sel_next_ptr, sel_next_bytes, h_ids_pin[16 + k]);
                            prefetch_selector_row_256(sel_prev_ptr, sel_prev_bytes, cids[k]);
                        }
                    } else {
                        prefetch_selector_row_256(sel_next_ptr, sel_next_bytes, h_ids_pin[(p + 1) * 16 + i]);
                        prefetch_selector_row_256(sel_prev_ptr, sel_prev_bytes, cids[i]);
                    }
                }
                const int32_t pid = (p == 0) ? anchor_tok : h_ids_pin[(p - 1) * 16 + i];
                dequant_selector_row_256(sel_prev_ptr, sel_prev_bytes, pid, prev_buf);
#if !defined(__HIP_DEVICE_COMPILE__) && (defined(__x86_64__) || defined(_M_X64)) && (defined(__clang__) || defined(__GNUC__))
                if (use_avx2) {
                    quma_mul256_avx2(prev_buf, gvec, cond_buf);
                    quma_selector_dots_16x256_avx2(cond_buf, succ_buf, uval, scores[p][i]);
                    continue;
                }
#endif
                for (int r = 0; r < 256; ++r) cond_buf[r] = prev_buf[r] * gvec[r];
                for (int j = 0; j < 16; ++j) {
                    float dot = 0.0f;
                    const float * sv = succ_buf[j];
                    for (int r = 0; r < 256; ++r) dot += sv[r] * cond_buf[r];
                    scores[p][i][j] = dot + uval[j];
                }
            }
        }

        out_tree.N = 1;
        out_tree.tokens[0] = anchor_tok;
        out_tree.parent[0] = -1;

        if (!use_tree) {
            int prev_idx = 0;
            for (int p = 0; p < max_depth; ++p) {
                const float * row = scores[p][p == 0 ? 0 : prev_idx];
                int best_j = 0;
                for (int j = 1; j < 16; ++j) if (row[j] > row[best_j]) best_j = j;
                prev_idx = best_j;
                int u = out_tree.N++;
                out_tree.tokens[u] = h_ids_pin[p * 16 + best_j];
                out_tree.parent[u] = u - 1;
            }
            adapt_last_depth = max_depth;
        } else {
            const float inv_t = 1.0f / (tree_temp > 0.05f ? tree_temp : 2.0f);
            const float depth_pen = (ema_acc < 2.8f) ? (prefer_blk64 ? 0.15f : 0.28f) : 0.10f;
            float logp[7][16][16];
            for (int p = 0; p < max_depth; ++p) {
                const int n_pred = (p == 0) ? 1 : 16;
                for (int i = 0; i < n_pred; ++i) {
                    const float * row = scores[p][i];
                    float mx = row[0];
                    for (int j = 1; j < 16; ++j) if (row[j] > mx) mx = row[j];
                    float sm = 0.0f;
                    for (int j = 0; j < 16; ++j) sm += expf((row[j] - mx) * inv_t);
                    const float lse = mx * inv_t + logf(sm);
                    for (int j = 0; j < 16; ++j) logp[p][i][j] = (row[j] * inv_t - lse) - (p > 0 ? depth_pen : 0.0f);
                }
            }
            struct Cand { int par_u; int p_depth; int cand_j; float joint_lp; };
            float node_lp[16] = {};
            int   node_cj[16] = {};
            int   node_dp[16] = {};
            bool  used[16][16] = {};
            node_lp[0] = 0.0f; node_cj[0] = 0; node_dp[0] = 0;

            while (out_tree.N < eff_n_nodes) {
                Cand best = { -1, 0, 0, -1e30f };
                for (int u = 0; u < out_tree.N; ++u) {
                    const int p = node_dp[u];
                    if (p >= max_depth) continue;
                    const int pi = (p == 0) ? 0 : node_cj[u];
                    for (int j = 0; j < 16; ++j) {
                        if (used[u][j]) continue;
                        float jlp = node_lp[u] + logp[p][pi][j];
                        if (jlp > best.joint_lp) best = { u, p, j, jlp };
                    }
                }
                if (best.par_u < 0) break;
                used[best.par_u][best.cand_j] = true;
                int nu = out_tree.N++;
                out_tree.tokens[nu] = h_ids_pin[best.p_depth * 16 + best.cand_j];
                out_tree.parent[nu] = best.par_u;
                node_lp[nu] = best.joint_lp;
                node_cj[nu] = best.cand_j;
                node_dp[nu] = best.p_depth + 1;
            }
            int mx_d = 1;
            for (int u = 1; u < out_tree.N; ++u) if (node_dp[u] > mx_d) mx_d = node_dp[u];
            adapt_last_depth = mx_d;
        }
        out_tree.build_derived();
        return QUMA_OK;
    }

    void release(hipStream_t stream) {
        if (stream) (void) hipStreamSynchronize(stream);
        invalidate_all_draft_graphs();
        invalidate_inject_graphs(true);
        cached_inject_tap_ptr = nullptr;
        cached_lm_ptr = nullptr;
        cached_lm_sc  = 0;
        cached_logits = nullptr;
        if (h_embd_pin)    { (void) hipHostFree(h_embd_pin);    h_embd_pin = nullptr; }
        if (h_kv_pin)      { (void) hipHostFree(h_kv_pin);      h_kv_pin = nullptr; }
        if (h_inj_kv_ring) { (void) hipHostFree(h_inj_kv_ring); h_inj_kv_ring = nullptr; }
        if (h_path_pin)    { (void) hipHostFree(h_path_pin);    h_path_pin = nullptr; }
        if (h_ids_pin)  { (void) hipHostFree(h_ids_pin);  h_ids_pin = nullptr; }
        if (h_vals_pin) { (void) hipHostFree(h_vals_pin); h_vals_pin = nullptr; }
        if (h_gate_pin) { (void) hipHostFree(h_gate_pin); h_gate_pin = nullptr; }
        for (int s = 0; s < 3; ++s) {
            if (d_weight_slabs[s]) { (void) hipFree(d_weight_slabs[s]); d_weight_slabs[s] = nullptr; }
        }
        if (d_kv)       { (void) hipFree(d_kv);      d_kv = nullptr; }
        if (d_scratch)  { (void) hipFree(d_scratch); d_scratch = nullptr; }
        draft_mapping.reset();
        mmap_base = nullptr;
        sel_prev_ptr = nullptr;
        sel_next_ptr = nullptr;
    }

    ~QumaDFlash2Lib() { release(nullptr); }
};
