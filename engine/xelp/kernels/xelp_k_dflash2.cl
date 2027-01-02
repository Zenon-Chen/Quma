// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-XeLP -- DFlash2 Speculative Drafter (5L Dynamic-Conv Block Attn) OpenCL C 3.0 Kernels
// Target: Intel UHD Graphics 770 (Gen12.2 Xe-LP, Fixed 128-GRF ONLY, 32 B/GRF, 0 B spill!)
//
// Key Gen12.2 Xe-LP Upgrades over Xe2:
//   - Unified zero-qsum quantizer (`X_q8 + float X_sc`) serves W8A8, W4A8 (0xF0F0F0F0u), and LM4_i8!
//     (Eliminates all duplicate float2 X_ds / qsum kernels!)
//   - ALL former SIMD32 kernels (`qk_norm_rope_kv`, `gqa_attn`, `topk16_stage1`, `topk16_merge`)
//     converted to SIMD16 -> guaranteed 0 B spill under 32B-GRF!
//   - Preserves clobber-free ephemeral `draft_k/v [8,2,128]` scratch + circular SWA-2048 ring KV!

#ifndef XELP_CL_COMMON_H
#define XELP_CL_COMMON_H
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
typedef struct __attribute__((aligned(64))) XeLpStepMeta {
    ulong tree_mask[16]; int pos[16]; int tree_parent[16]; int dfs_ops[32]; int accept_path[16];
    int kv_len; int df2_kv_ctx; int n_tokens; int dfs_n_ops; int accept_len; int draft_vocab; int need_kv_compact;
    int df2_draft_kv_ctx; int gdn_defer_cnt; int gdn_defer_flush; int _pad[6];
} XeLpStepMeta;
typedef char _xelp_assert_meta_size[(sizeof(XeLpStepMeta) == 512) ? 1 : -1];
static inline __attribute__((unused)) float xelp_silu(float x) { return x / (1.0f + exp(-x)); }
static inline __attribute__((unused)) float xelp_sg16_sum(float x) {
    x += intel_sub_group_shuffle_xor(x, 8u); x += intel_sub_group_shuffle_xor(x, 4u);
    x += intel_sub_group_shuffle_xor(x, 2u); x += intel_sub_group_shuffle_xor(x, 1u); return x;
}
static inline __attribute__((unused)) float xelp_sg16_max(float x) {
    x = fmax(x, intel_sub_group_shuffle_xor(x, 8u)); x = fmax(x, intel_sub_group_shuffle_xor(x, 4u));
    x = fmax(x, intel_sub_group_shuffle_xor(x, 2u)); x = fmax(x, intel_sub_group_shuffle_xor(x, 1u)); return x;
}
static inline __attribute__((unused)) void xelp_sg16_quant_g32(
        float v0, float v1, __global ushort * restrict X_q8, __global float * restrict X_sc, ulong dst_g, int lane) {
    const float am  = xelp_sg16_max(fmax(fabs(v0), fabs(v1)));
    const float dx  = am * (1.0f / 127.0f);
    const float isc = (am > 0.0f) ? (127.0f / am) : 0.0f;
    int q0 = convert_int_rte(v0 * isc), q1 = convert_int_rte(v1 * isc);
    q0 = (q0 < -127) ? -127 : ((q0 > 127) ? 127 : q0);
    q1 = (q1 < -127) ? -127 : ((q1 > 127) ? 127 : q1);
    X_q8[dst_g * 16UL + (ulong)lane] = (ushort)((uchar)(char)q0) | ((ushort)((uchar)(char)q1) << 8);
    if (lane == 0) X_sc[dst_g] = dx;
}
#endif // XELP_CL_COMMON_H

// ============================================================================
// 1. DFlash2 RMSNorm (2048) + Optional FP32 Y + Unified Zero-qsum X_q8 + X_sc
//    Groups: (N, 1, 1), Local: (256, 1, 1) [16 x SIMD16; 64 B SLM]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xelp_df2_rmsnorm_quant_g32(
        const __global float * restrict X,
        const __global float * restrict W,
        __global float       * restrict Y,
        __global ushort      * restrict X_q8,
        __global float       * restrict X_sc,
        float eps) {
    const int tok  = (int)get_group_id(0);
    const int tid  = (int)get_local_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();

    __local float s_w[16];

    const __global float * xp = X + (ulong)tok * 2048UL;
    const int g0 = sg * 4 + 0, g1 = sg * 4 + 1, g2 = sg * 4 + 2, g3 = sg * 4 + 3;
    const int p0 = g0 * 32 + lane * 2, p1 = g1 * 32 + lane * 2;
    const int p2 = g2 * 32 + lane * 2, p3 = g3 * 32 + lane * 2;

    const float v0a = xp[p0], v0b = xp[p0 + 1], v1a = xp[p1], v1b = xp[p1 + 1];
    const float v2a = xp[p2], v2b = xp[p2 + 1], v3a = xp[p3], v3b = xp[p3 + 1];

    float ss = (v0a*v0a + v0b*v0b) + (v1a*v1a + v1b*v1b) + (v2a*v2a + v2b*v2b) + (v3a*v3a + v3b*v3b);
    ss = xelp_sg16_sum(ss);
    if (lane == 0) s_w[sg] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 16; ++w) tot += s_w[w];
        s_w[0] = rsqrt(tot * (1.0f / 2048.0f) + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = s_w[0];

    const float n0a = v0a * inv * W[p0], n0b = v0b * inv * W[p0 + 1];
    const float n1a = v1a * inv * W[p1], n1b = v1b * inv * W[p1 + 1];
    const float n2a = v2a * inv * W[p2], n2b = v2b * inv * W[p2 + 1];
    const float n3a = v3a * inv * W[p3], n3b = v3b * inv * W[p3 + 1];

    if (Y != 0) {
        __global float * yp = Y + (ulong)tok * 2048UL;
        yp[p0] = n0a; yp[p0 + 1] = n0b; yp[p1] = n1a; yp[p1 + 1] = n1b;
        yp[p2] = n2a; yp[p2 + 1] = n2b; yp[p3] = n3a; yp[p3 + 1] = n3b;
    }
    if (X_q8 != 0) {
        const ulong gb = (ulong)tok * 64UL;
        xelp_sg16_quant_g32(n0a, n0b, X_q8, X_sc, gb + (ulong)g0, lane);
        xelp_sg16_quant_g32(n1a, n1b, X_q8, X_sc, gb + (ulong)g1, lane);
        xelp_sg16_quant_g32(n2a, n2b, X_q8, X_sc, gb + (ulong)g2, lane);
        xelp_sg16_quant_g32(n3a, n3b, X_q8, X_sc, gb + (ulong)g3, lane);
    }
}

// ============================================================================
// 2. Dynamic Conv In (K=2, group=16) + Unified Zero-qsum X_q8 + X_sc
//    Groups: (4, B_run, 1), Local: (256, 1, 1) [16 x SIMD16, 0 SLM]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xelp_df2_conv_in_quant_g32(
        const __global float * restrict hidden,
        const __global float * restrict dyn,
        const __global float * restrict base,
        __global ushort      * restrict X_q8,
        __global float       * restrict X_sc) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int g    = (int)get_group_id(0) * 16 + sg;
    const int d0   = g * 32 + lane * 2;
    const int d1   = d0 + 1;
    const int tok  = (int)get_group_id(1);
    const int cgrp = d0 >> 4;

    const float dyn0 = dyn[(ulong)tok * 512UL + 0UL * 256UL + 0UL * 128UL + (ulong)cgrp];
    const float dyn1 = dyn[(ulong)tok * 512UL + 0UL * 256UL + 1UL * 128UL + (ulong)cgrp];

    const float w0_a = dyn0 + base[0UL * 4096UL + 0UL * 2048UL + (ulong)d0];
    const float w1_a = dyn1 + base[0UL * 4096UL + 1UL * 2048UL + (ulong)d0];
    const float w0_b = dyn0 + base[0UL * 4096UL + 0UL * 2048UL + (ulong)d1];
    const float w1_b = dyn1 + base[0UL * 4096UL + 1UL * 2048UL + (ulong)d1];

    const float v0_a = hidden[(ulong)tok * 2048UL + (ulong)d0];
    const float v0_b = hidden[(ulong)tok * 2048UL + (ulong)d1];
    const float v1_a = (tok > 0) ? hidden[(ulong)(tok - 1) * 2048UL + (ulong)d0] : 0.0f;
    const float v1_b = (tok > 0) ? hidden[(ulong)(tok - 1) * 2048UL + (ulong)d1] : 0.0f;

    xelp_sg16_quant_g32(fma(w1_a, v1_a, w0_a * v0_a), fma(w1_b, v1_b, w0_b * v0_b),
                        X_q8, X_sc, (ulong)tok * 64UL + (ulong)g, lane);
}

// ============================================================================
// 3. Dynamic Conv Out (K=2, group=16) + Residual Add
//    Groups: (8, B_run, 1), Local: (256, 1, 1) [16 x SIMD16]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xelp_df2_conv_out_res_add(
        const __global float * restrict hidden,
        const __global float * restrict dyn,
        const __global float * restrict base,
        const __global float * resid,
        __global float       * out) {
    const int d    = (int)get_group_id(0) * 256 + (int)get_local_id(0);
    const int tok  = (int)get_group_id(1);
    const int cgrp = d >> 4;

    const float w0 = dyn[(ulong)tok * 512UL + 1UL * 256UL + 0UL * 128UL + (ulong)cgrp]
                   + base[1UL * 4096UL + 0UL * 2048UL + (ulong)d];
    const float w1 = dyn[(ulong)tok * 512UL + 1UL * 256UL + 1UL * 128UL + (ulong)cgrp]
                   + base[1UL * 4096UL + 1UL * 2048UL + (ulong)d];
    const float v0 = hidden[(ulong)tok * 2048UL + (ulong)d];
    const float v1 = (tok > 0) ? hidden[(ulong)(tok - 1) * 2048UL + (ulong)d] : 0.0f;
    out[(ulong)tok * 2048UL + (ulong)d] = resid[(ulong)tok * 2048UL + (ulong)d] + fma(w1, v1, w0 * v0);
}

// ============================================================================
// 4. Dual-Mode Q/K RMSNorm + 128d NeoX RoPE + Circular SWA-2048 Ring KV (SIMD16!)
//    Local: (128, 1, 1) [8 x SIMD16 -> 0 B spill!]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void xelp_df2_qk_norm_rope_kv_fused(
        const __global float        * restrict qkv,
        int stride, int k_off, int v_off,
        const __global float        * restrict w_qn,
        const __global float        * restrict w_kn,
        const __global XeLpStepMeta * restrict meta,
        int kv_imm,
        __global float              * restrict q_out,
        __global half               * restrict k_cache,
        __global half               * restrict v_cache,
        __global half               * restrict draft_k,
        __global half               * restrict draft_v,
        float eps,
        float rope_theta,
        int is_inject) {
    const int b   = (int)get_group_id(0);
    const int tok = (int)get_group_id(1);
    const int tid = (int)get_local_id(0);

    if (is_inject != 0 && kv_imm < 0 && tok >= meta->accept_len) return;
    const int base_ctx = (kv_imm >= 0) ? kv_imm : ((is_inject != 0) ? meta->df2_kv_ctx : meta->df2_draft_kv_ctx);
    const int p = base_ctx + tok;

    __local float s_w[8];
    __local float s_x[128];

    const int is_q = (is_inject == 0) && (b < 16);
    const int h    = (is_inject != 0) ? b : (is_q ? b : (b - 16));
    const __global float * row = qkv + (ulong)tok * (ulong)stride;
    const __global float * src = is_q ? (row + (ulong)h * 128UL) : (row + (ulong)k_off + (ulong)h * 128UL);
    const __global float * wn  = is_q ? w_qn : w_kn;

    const float v  = src[tid];
    const float ss = xelp_sg16_sum(v * v);
    if ((tid & 15) == 0) s_w[tid >> 4] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);

    const float tot = ((s_w[0] + s_w[1]) + (s_w[2] + s_w[3])) + ((s_w[4] + s_w[5]) + (s_w[6] + s_w[7]));
    const float inv = rsqrt(tot * (1.0f / 128.0f) + eps);
    s_x[tid] = v * inv * wn[tid];
    barrier(CLK_LOCAL_MEM_FENCE);

    const int   pair = tid & 63;
    const float freq = 1.0f / pow(rope_theta, (float)(pair * 2) * (1.0f / 128.0f));
    const float ang  = (float)p * freq;
    float cs;
    const float sn  = sincos(ang, &cs);
    const float xa  = s_x[pair];
    const float xb  = s_x[pair + 64];
    const float val = (tid < 64) ? fma(-xb, sn, xa * cs) : fma(xb, cs, xa * sn);

    if (is_q) {
        q_out[(((ulong)tok * 16UL + (ulong)h) * 128UL) + (ulong)tid] = val;
    } else if (is_inject == 0 && draft_k != 0 && draft_v != 0) {
        const ulong dslot = ((ulong)tok * 2UL + (ulong)h) * 128UL + (ulong)tid;
        draft_k[dslot] = convert_half(val);
        draft_v[dslot] = convert_half(row[v_off + h * 128 + tid]);
    } else {
        const int   ring_p = p & 2047;
        const ulong slot   = ((ulong)ring_p * 2UL + (ulong)h) * 128UL + (ulong)tid;
        k_cache[slot] = convert_half(val);
        v_cache[slot] = convert_half(row[v_off + h * 128 + tid]);
    }
}

// ============================================================================
// 5. 16x-KV-Reuse 8 KiB SLM-Tiled SIMD16 Online-Softmax DFlash2 GQA Attention!
//    16 Q / 2 KV, head_dim=128 (8 elems/lane -> 0 B spill, 0 B priv!)
//    Groups: (2 [kvh=0,1], (B + 1) / 2, 1), Local: (256, 1, 1) [16 x SIMD16 = 8 Q heads x 2 tokens!]
//    16-tok SLM tile (s_k[16][16] + s_v[16][16] uint4 = 8 KiB) -> 16x KV reuse + 16x fewer exp()!
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xelp_df2_gqa_attn(
        const __global float        * restrict q_in,
        const __global half         * restrict k_cache,
        const __global half         * restrict v_cache,
        const __global half         * restrict draft_k,
        const __global half         * restrict draft_v,
        const __global XeLpStepMeta * restrict meta,
        __global float              * restrict out,
        int B,
        int swa,
        int causal) {
    __local uint4 s_k[16][16]; // 4 KiB SLM (16 KV tokens x 128 FP16)
    __local uint4 s_v[16][16]; // 4 KiB SLM -> 8 KiB total -> 8 WGs/DSS = 100% EU occupancy!

    const int kvh    = (int)get_group_id(0);           // 0 or 1
    const int b_base = (int)get_group_id(1) * 2;       // 2 draft tokens per WG
    const int tid    = (int)get_local_id(0);           // 0..255
    const int sg     = (int)get_sub_group_id();        // 0..15
    const int lane   = (int)get_sub_group_local_id();  // 0..15 (8 elems/lane = 2 x float4)
    const int q_loc  = sg >> 3;                        // 0 or 1
    const int qh     = kvh * 8 + (sg & 7);             // 0..15 (all 8 Q heads of kvh!)
    const int tok    = b_base + q_loc;
    const bool valid_t = (tok < B);

    const int kv_ctx  = meta->df2_draft_kv_ctx;
    const int eff_swa = (swa > 0 && swa <= 2048) ? swa : 2048;

    float4 q0 = (float4)(0.0f), q1 = (float4)(0.0f);
    if (valid_t) {
        const __global float4 * qp = (const __global float4 *)(q_in + (((ulong)tok * 16UL + (ulong)qh) * 128UL));
        q0 = qp[lane * 2 + 0];
        q1 = qp[lane * 2 + 1];
    }
    const float scale = 0.0883883476f;

    const int q_pos    = kv_ctx + tok;
    const int kp_start = (q_pos >= eff_swa) ? (q_pos - eff_swa + 1) : 0;
    const int kp_end   = (causal != 0) ? (kv_ctx + tok + 1) : (kv_ctx + B);

    // Union of history range for the 2 tokens in this WG
    const int wg_pos0  = kv_ctx + b_base;
    const int wg_start = (wg_pos0 >= eff_swa) ? (wg_pos0 - eff_swa + 1) : 0;
    const int wg_hist_end = kv_ctx;

    const __global uint4 * k_u4 = (const __global uint4 *)k_cache;
    const __global uint4 * v_u4 = (const __global uint4 *)v_cache;

    float  m_max = -1e30f;
    float  l_sum = 0.0f;
    float4 o0 = (float4)(0.0f), o1 = (float4)(0.0f);

    // 256 threads cooperatively load 16 x 16 = 256 uint4 (EXACTLY 1 uint4/thread -> 100% coalesced!)
    const int ld_j = tid >> 4; // 0..15
    const int ld_c = tid & 15; // 0..15

    __attribute__((opencl_unroll_hint(1)))
    for (int kb = wg_start; kb < wg_hist_end; kb += 16) {
        const int kp_ld = kb + ld_j;
        if (kp_ld < wg_hist_end) {
            const ulong slot = ((ulong)(kp_ld & 2047) * 2UL + (ulong)kvh) * 16UL + (ulong)ld_c;
            s_k[ld_j][ld_c] = k_u4[slot];
            s_v[ld_j][ld_c] = v_u4[slot];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (valid_t) {
            const int j_end = ((kb + 16) <= wg_hist_end) ? 16 : (wg_hist_end - kb);
            const int j_beg = (kp_start > kb) ? (kp_start - kb) : 0;
            if (j_beg < j_end) {
                float my_sc = -1e30f;
                __attribute__((opencl_unroll_hint(1)))
                for (int j = j_beg; j < j_end; ++j) {
                    const uint4  kv  = s_k[j][lane];
                    const float2 kf0 = convert_float2(as_half2(kv.x));
                    const float2 kf1 = convert_float2(as_half2(kv.y));
                    const float2 kf2 = convert_float2(as_half2(kv.z));
                    const float2 kf3 = convert_float2(as_half2(kv.w));
                    float dot = q0.x * kf0.x;
                    dot = fma(q0.y, kf0.y, dot); dot = fma(q0.z, kf1.x, dot); dot = fma(q0.w, kf1.y, dot);
                    dot = fma(q1.x, kf2.x, dot); dot = fma(q1.y, kf2.y, dot); dot = fma(q1.z, kf3.x, dot); dot = fma(q1.w, kf3.y, dot);
                    const float sc = xelp_sg16_sum(dot) * scale;
                    if (lane == j) my_sc = sc;
                }
                const float m_tile = xelp_sg16_max(my_sc);
                const float m_new  = fmax(m_max, m_tile);
                const float alpha  = (l_sum > 0.0f) ? exp(m_max - m_new) : 0.0f;
                o0 *= alpha; o1 *= alpha;
                const float my_p = (lane >= j_beg && lane < j_end) ? exp(my_sc - m_new) : 0.0f;
                l_sum = fma(l_sum, alpha, xelp_sg16_sum(my_p));
                m_max = m_new;
                __attribute__((opencl_unroll_hint(1)))
                for (int j = j_beg; j < j_end; ++j) {
                    const float  p   = intel_sub_group_shuffle(my_p, (uint)j);
                    const uint4  vv  = s_v[j][lane];
                    const float2 vf0 = convert_float2(as_half2(vv.x));
                    const float2 vf1 = convert_float2(as_half2(vv.y));
                    const float2 vf2 = convert_float2(as_half2(vv.z));
                    const float2 vf3 = convert_float2(as_half2(vv.w));
                    o0.x = fma(p, vf0.x, o0.x); o0.y = fma(p, vf0.y, o0.y);
                    o0.z = fma(p, vf1.x, o0.z); o0.w = fma(p, vf1.y, o0.w);
                    o1.x = fma(p, vf2.x, o1.x); o1.y = fma(p, vf2.y, o1.y);
                    o1.z = fma(p, vf3.x, o1.z); o1.w = fma(p, vf3.y, o1.w);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (valid_t) {
        const int d_start = (kp_start > kv_ctx) ? kp_start : kv_ctx;
        const int use_scratch = (draft_k != 0 && draft_v != 0);
        const __global uint4 * dk_u4 = (const __global uint4 *)draft_k;
        const __global uint4 * dv_u4 = (const __global uint4 *)draft_v;

        __attribute__((opencl_unroll_hint(1)))
        for (int kp = d_start; kp < kp_end; ++kp) {
            const ulong dslot = use_scratch
                ? (((ulong)(kp - kv_ctx) * 2UL + (ulong)kvh) * 16UL + (ulong)lane)
                : (((ulong)(kp & 2047)   * 2UL + (ulong)kvh) * 16UL + (ulong)lane);
            const uint4  kv  = use_scratch ? dk_u4[dslot] : k_u4[dslot];
            const float2 kf0 = convert_float2(as_half2(kv.x));
            const float2 kf1 = convert_float2(as_half2(kv.y));
            const float2 kf2 = convert_float2(as_half2(kv.z));
            const float2 kf3 = convert_float2(as_half2(kv.w));
            float dot = q0.x * kf0.x;
            dot = fma(q0.y, kf0.y, dot); dot = fma(q0.z, kf1.x, dot); dot = fma(q0.w, kf1.y, dot);
            dot = fma(q1.x, kf2.x, dot); dot = fma(q1.y, kf2.y, dot); dot = fma(q1.z, kf3.x, dot); dot = fma(q1.w, kf3.y, dot);
            const float sc = xelp_sg16_sum(dot) * scale;

            const float m_new = fmax(m_max, sc);
            const float alpha = (l_sum > 0.0f) ? exp(m_max - m_new) : 0.0f;
            const float p     = exp(sc - m_new);
            const uint4  vv   = use_scratch ? dv_u4[dslot] : v_u4[dslot];
            const float2 vf0 = convert_float2(as_half2(vv.x));
            const float2 vf1 = convert_float2(as_half2(vv.y));
            const float2 vf2 = convert_float2(as_half2(vv.z));
            const float2 vf3 = convert_float2(as_half2(vv.w));
            o0.x = fma(p, vf0.x, o0.x * alpha); o0.y = fma(p, vf0.y, o0.y * alpha);
            o0.z = fma(p, vf1.x, o0.z * alpha); o0.w = fma(p, vf1.y, o0.w * alpha);
            o1.x = fma(p, vf2.x, o1.x * alpha); o1.y = fma(p, vf2.y, o1.y * alpha);
            o1.z = fma(p, vf3.x, o1.z * alpha); o1.w = fma(p, vf3.y, o1.w * alpha);
            l_sum = fma(l_sum, alpha, p);
            m_max = m_new;
        }

        const float inv_l = 1.0f / fmax(l_sum, 1e-30f);
        __global float4 * dst = (__global float4 *)(out + (ulong)tok * 2048UL + (ulong)qh * 128UL);
        dst[lane * 2 + 0] = o0 * inv_l;
        dst[lane * 2 + 1] = o1 * inv_l;
    }
}

// ============================================================================
// 6. Fused SwiGLU over Fused gate_up [B, 12288] -> Unified Zero-qsum X_q8 + X_sc
//    Groups: (12, B_run, 1), Local: (256, 1, 1) [16 x SIMD16]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xelp_df2_swiglu_fused_quant_g32(
        const __global float * restrict gate_up,
        __global ushort      * restrict X_q8,
        __global float       * restrict X_sc) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int g    = (int)get_group_id(0) * 16 + sg;
    const int col0 = g * 32 + lane * 2;
    const int col1 = col0 + 1;
    const int tok  = (int)get_group_id(1);

    const __global float * row = gate_up + (ulong)tok * 12288UL;
    xelp_sg16_quant_g32(xelp_silu(row[col0]) * row[6144 + col0],
                        xelp_silu(row[col1]) * row[6144 + col1],
                        X_q8, X_sc, (ulong)tok * 192UL + (ulong)g, lane);
}

// ============================================================================
// 7. Zero-Scratch 2-Stage Parallel GPU Top-16 Stage 1 (SIMD16 -> 0 B spill!)
//    Groups: (16, A, 1), Local: (256, 1, 1) [16 x SIMD16]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xelp_df2_topk16_stage1(
        const __global float        * restrict logits,
        __global int                * restrict part_ids,
        __global float              * restrict part_vals,
        const __global XeLpStepMeta * restrict meta,
        int V_imm) {
    const int chunk = (int)get_group_id(0);
    const int tok   = (int)get_group_id(1);
    const int tid   = (int)get_local_id(0);
    const int sg    = (int)get_sub_group_id();       // 0..15
    const int lane  = (int)get_sub_group_local_id(); // 0..15

    __local float s_mv[16];
    __local int   s_mi[16];
    __local int   s_best_i;

    const int V     = (V_imm > 0) ? V_imm : meta->draft_vocab;
    const int c_len = (V + 15) / 16;
    const int i0    = chunk * c_len;
    const int i1    = (i0 + c_len < V) ? (i0 + c_len) : V;

    float v0 = -1e30f, v1 = -1e30f, v2 = -1e30f, v3 = -1e30f;
    int   k0 = -1,     k1 = -1,     k2 = -1,     k3 = -1;

    const __global float * row = logits + (ulong)tok * (ulong)V;
    __attribute__((opencl_unroll_hint(1)))
    for (int i = i0 + tid; i < i1; i += 256) {
        const float v = row[i];
        if (v > v3) {
            if (v > v0)      { v3=v2; k3=k2; v2=v1; k2=k1; v1=v0; k1=k0; v0=v; k0=i; }
            else if (v > v1) { v3=v2; k3=k2; v2=v1; k2=k1; v1=v; k1=i; }
            else if (v > v2) { v3=v2; k3=k2; v2=v; k2=i; }
            else             { v3=v; k3=i; }
        }
    }

    const ulong out_off = ((ulong)tok * 16UL + (ulong)chunk) * 16UL;
    __attribute__((opencl_unroll_hint(1)))
    for (int k = 0; k < 16; ++k) {
        float bv = v0;
        int   bi = (k0 >= 0) ? k0 : 0x7FFFFFFF;
        #pragma unroll
        for (uint off = 8u; off > 0u; off >>= 1) {
            const float ov = intel_sub_group_shuffle_xor(bv, off);
            const int   oi = intel_sub_group_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_mv[sg] = bv; s_mi[sg] = bi; }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tid == 0) {
            float fv = s_mv[0]; int fi = s_mi[0];
            for (int w = 1; w < 16; ++w) {
                if (s_mv[w] > fv || (s_mv[w] == fv && s_mi[w] < fi)) { fv = s_mv[w]; fi = s_mi[w]; }
            }
            s_best_i = fi;
            part_ids[out_off + (ulong)k]  = fi;
            part_vals[out_off + (ulong)k] = fv;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (k0 == s_best_i) {
            v0=v1; k0=k1; v1=v2; k1=k2; v2=v3; k2=k3; v3=-1e30f; k3=-1;
        }
    }
}

// ============================================================================
// 8. Deterministic GPU Top-16 Stage 2 Merge (SIMD16 -> 0 B spill!)
//    Groups: (A, 1, 1), Local: (256, 1, 1) [16 x SIMD16]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xelp_df2_topk16_merge(
        const __global int   * restrict part_ids,
        const __global float * restrict part_vals,
        __global int         * restrict out_ids,
        __global float       * restrict out_vals) {
    const int tok  = (int)get_group_id(0);
    const int tid  = (int)get_local_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();

    __local float s_mv[16];
    __local int   s_mi[16];
    __local int   s_best_id;

    float v  = part_vals[(ulong)tok * 256UL + (ulong)tid];
    int   id = part_ids[(ulong)tok * 256UL + (ulong)tid];

    __attribute__((opencl_unroll_hint(1)))
    for (int k = 0; k < 16; ++k) {
        float bv = v; int bi = id;
        #pragma unroll
        for (uint off = 8u; off > 0u; off >>= 1) {
            const float ov = intel_sub_group_shuffle_xor(bv, off);
            const int   oi = intel_sub_group_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_mv[sg] = bv; s_mi[sg] = bi; }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tid == 0) {
            float fv = s_mv[0]; int fi = s_mi[0];
            for (int w = 1; w < 16; ++w) {
                if (s_mv[w] > fv || (s_mv[w] == fv && s_mi[w] < fi)) { fv = s_mv[w]; fi = s_mi[w]; }
            }
            s_best_id = fi;
            out_ids[(ulong)tok * 16UL + (ulong)k]  = fi;
            out_vals[(ulong)tok * 16UL + (ulong)k] = fv;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (id == s_best_id) v = -1e30f;
    }
}

// ============================================================================
// 9. Gather Accepted Target Tap Feature Rows [n_acc, 10240]
//    Groups: (40, max_acc, 1), Local: (256, 1, 1) [16 x SIMD16]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xelp_df2_gather_tap_rows(
        const __global float        * restrict tap_src,
        __global float              * restrict tap_dst,
        const __global XeLpStepMeta * restrict meta) {
    const int k = (int)get_group_id(1);
    if (k >= meta->accept_len) return;

    const int col = (int)get_group_id(0) * 256 + (int)get_local_id(0);
    const int src = meta->accept_path[k];
    tap_dst[(ulong)k * 10240UL + (ulong)col] = tap_src[(ulong)src * 10240UL + (ulong)col];
}
