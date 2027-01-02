// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-XeLP -- Gated DeltaNet (30L Linear Attention) OpenCL C 3.0 Kernels for Intel Gen12.2 Xe-LP (UHD 770)
// Build flags: -cl-std=CL3.0 -cl-mad-enable -cl-fp32-correctly-rounded-divide-sqrt
// Targets: Fixed 128-GRF ONLY (32 B/GRF), 0 B spill, 0 B private memory, 100% deterministic.
//
// Key Gen12.2 Xe-LP Upgrades over Xe2:
//   - Recurrence / Tree-S1 / Tree-S2 / Commit30 upgraded to SIMD8 (1 SG = 1 exact 128-row col,
//     ~55 GRFs vs ~110 GRFs on 32B-GRF -> 0 B spill, 0 barriers, 0 SLM, 7 thr/EU!)
//   - gdn_norm_gated converted from SIMD32 -> SIMD16 (0 B spill!)
//   - Unified zero-qsum quantizer writes plain `float X_sc` (works for W4A8 0xF0F0F0F0u, LM4, W8A8!)

#ifndef XELP_CL_COMMON_H
#define XELP_CL_COMMON_H

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

typedef struct __attribute__((aligned(64))) XeLpStepMeta {
    ulong tree_mask[16];     //   0..127
    int   pos[16];           // 128..191
    int   tree_parent[16];   // 192..255
    int   dfs_ops[32];       // 256..383
    int   accept_path[16];   // 384..447
    int   kv_len;            // 448..451
    int   df2_kv_ctx;        // 452..455
    int   n_tokens;          // 456..459
    int   dfs_n_ops;         // 460..463
    int   accept_len;        // 464..467
    int   draft_vocab;       // 468..471
    int   need_kv_compact;   // 472..475
    int   df2_draft_kv_ctx;  // 476..479
    int   gdn_defer_cnt;     // 480..483
    int   gdn_defer_flush;   // 484..487
    int   _pad[6];           // 488..511
} XeLpStepMeta;

typedef char _xelp_assert_meta_size[(sizeof(XeLpStepMeta) == 512) ? 1 : -1];

static inline __attribute__((unused)) float xelp_silu(float x) {
    return x / (1.0f + exp(-x));
}

static inline __attribute__((unused)) float xelp_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline __attribute__((unused)) float xelp_softplus(float x) {
    return (x > 20.0f) ? x : log1p(exp(x));
}

static inline __attribute__((unused)) int xelp_dp4a(uint a, uint b, int acc) {
    return acc + dot_4x8packed_ss_int(a, b);
}

static inline __attribute__((unused)) float xelp_sg8_sum(float x) {
    x += intel_sub_group_shuffle_xor(x, 4u);
    x += intel_sub_group_shuffle_xor(x, 2u);
    x += intel_sub_group_shuffle_xor(x, 1u);
    return x;
}

static inline __attribute__((unused)) float xelp_sg16_sum(float x) {
    x += intel_sub_group_shuffle_xor(x, 8u);
    x += intel_sub_group_shuffle_xor(x, 4u);
    x += intel_sub_group_shuffle_xor(x, 2u);
    x += intel_sub_group_shuffle_xor(x, 1u);
    return x;
}

static inline __attribute__((unused)) float xelp_sg16_max(float x) {
    x = fmax(x, intel_sub_group_shuffle_xor(x, 8u));
    x = fmax(x, intel_sub_group_shuffle_xor(x, 4u));
    x = fmax(x, intel_sub_group_shuffle_xor(x, 2u));
    x = fmax(x, intel_sub_group_shuffle_xor(x, 1u));
    return x;
}

// Unified Zero-qsum SIMD16 Sequential INT8 G32 Activation Quantizer:
//   Each lane l in [0..15] owns 2 consecutive elements [g*32 + 2*l, g*32 + 2*l + 1],
//   writes sequential int8 bytes into X_q8[dst_g * 16 + l] (as ushort -> uint4 reads in DP4A!),
//   and lane 0 writes plain float scale dx (either decode [N][G] or prefill transposed [G][N]!).
static inline __attribute__((unused)) void xelp_sg16_quant_g32(
        float v0,
        float v1,
        __global ushort * restrict X_q8,
        __global float  * restrict X_sc,
        ulong dst_g,
        int lane) {
    const float am  = xelp_sg16_max(fmax(fabs(v0), fabs(v1)));
    const float dx  = am * (1.0f / 127.0f);
    const float isc = (am > 0.0f) ? (127.0f / am) : 0.0f;

    int q0 = convert_int_rte(v0 * isc);
    int q1 = convert_int_rte(v1 * isc);
    q0 = (q0 < -127) ? -127 : ((q0 > 127) ? 127 : q0);
    q1 = (q1 < -127) ? -127 : ((q1 > 127) ? 127 : q1);

    const ushort pk = (ushort)((uchar)(char)q0) | ((ushort)((uchar)(char)q1) << 8);
    X_q8[dst_g * 16UL + (ulong)lane] = pk;
    if (lane == 0) {
        X_sc[dst_g] = dx;
    }
}

static inline __attribute__((unused)) void xelp_sg16_quant_g32_opt(
        float v0,
        float v1,
        __global ushort * restrict X_q8,
        __global float  * restrict X_sc,
        int tok,
        int g_in_tok,
        int K_g,
        int sc_t_stride,
        int lane) {
    const float am  = xelp_sg16_max(fmax(fabs(v0), fabs(v1)));
    const float dx  = am * (1.0f / 127.0f);
    const float isc = (am > 0.0f) ? (127.0f / am) : 0.0f;

    int q0 = convert_int_rte(v0 * isc);
    int q1 = convert_int_rte(v1 * isc);
    q0 = (q0 < -127) ? -127 : ((q0 > 127) ? 127 : q0);
    q1 = (q1 < -127) ? -127 : ((q1 > 127) ? 127 : q1);

    const ulong dst_g = (ulong)tok * (ulong)K_g + (ulong)g_in_tok;
    const ushort pk = (ushort)((uchar)(char)q0) | ((ushort)((uchar)(char)q1) << 8);
    X_q8[dst_g * 16UL + (ulong)lane] = pk;
    if (lane == 0) {
        if (sc_t_stride > 0) {
            X_sc[(ulong)g_in_tok * (ulong)sc_t_stride + (ulong)tok] = dx;
        } else {
            X_sc[dst_g] = dx;
        }
    }
}

#endif // XELP_CL_COMMON_H

// ============================================================================
// 0. Fused Split-K GDN BA Reduce + Beta/Decay Activation
//    Groups: (1, N, 1), Local: (64, 1, 1) [4 x SIMD16, 0 SLM]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_gdn_ba_splitk_reduce(
        const __global float * restrict ba_part,  // [SK, N, 64]
        const __global float * restrict gdn_a,    // [32] (-exp(A_log))
        const __global float * restrict dt_bias,  // [32]
        __global float       * restrict ba_out,   // [N, 64] (beta[0..31], g_val[32..63])
        int N,
        int SK) {
    const int lane = (int)get_local_id(0);
    const int tok  = (int)get_group_id(1);
    if (tok >= N) return;

    float s = 0.0f;
    for (int sk = 0; sk < SK; ++sk) {
        s += ba_part[((ulong)sk * (ulong)N + (ulong)tok) * 64UL + (ulong)lane];
    }
    float out_v;
    if (lane < 32) {
        out_v = xelp_sigmoid(s);
    } else {
        const int vh = lane - 32;
        out_v = exp(xelp_softplus(s + dt_bias[vh]) * gdn_a[vh]);
    }
    ba_out[(ulong)tok * 64UL + (ulong)lane] = out_v;
}

// ============================================================================
// 1. Sequential Causal Depthwise Conv1D (K=4, 8192 ch) + SiLU + Fused Q/K L2-Norm
//    Groups: (64, 1, 1), Local: (128, 1, 1) [8 x SIMD16, 32 B SLM]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void xelp_gdn_conv_silu(
        const __global float * restrict qkvz,       // [N, 12288]
        const __global float * restrict conv_w,     // [8192, 4]
        __global float       * restrict conv_state, // [3, 8192]
        __global float       * restrict conv_out,   // [N, 8192]
        int N,
        int commit_state,
        float eps) {
    const int head = (int)get_group_id(0);
    const int tid  = (int)get_local_id(0);
    const int ch   = head * 128 + tid;

    __local float s_n[8];

    float h0 = conv_state[0UL * 8192UL + (ulong)ch];
    float h1 = conv_state[1UL * 8192UL + (ulong)ch];
    float h2 = conv_state[2UL * 8192UL + (ulong)ch];
    const float w0 = conv_w[(ulong)ch * 4UL + 0UL];
    const float w1 = conv_w[(ulong)ch * 4UL + 1UL];
    const float w2 = conv_w[(ulong)ch * 4UL + 2UL];
    const float w3 = conv_w[(ulong)ch * 4UL + 3UL];

    __attribute__((opencl_unroll_hint(1)))
    for (int t = 0; t < N; ++t) {
        const float x = qkvz[(ulong)t * 12288UL + (ulong)ch];
        const float y = fma(w3, x, fma(w2, h2, fma(w1, h1, w0 * h0)));
        float sv = xelp_silu(y);
        if (head < 32) {
            const float sq = xelp_sg16_sum(sv * sv);
            if ((tid & 15) == 0) s_n[tid >> 4] = sq;
            barrier(CLK_LOCAL_MEM_FENCE);
            const float ss = ((s_n[0] + s_n[1]) + (s_n[2] + s_n[3])) +
                             ((s_n[4] + s_n[5]) + (s_n[6] + s_n[7]));
            sv *= rsqrt(ss + 128.0f * eps);
            if (t + 1 < N) barrier(CLK_LOCAL_MEM_FENCE);
        }
        conv_out[(ulong)t * 8192UL + (ulong)ch] = sv;
        h0 = h1; h1 = h2; h2 = x;
    }

    if (commit_state != 0) {
        conv_state[0UL * 8192UL + (ulong)ch] = h0;
        conv_state[1UL * 8192UL + (ulong)ch] = h1;
        conv_state[2UL * 8192UL + (ulong)ch] = h2;
    }
}

// ============================================================================
// 2. Zero-Barrier, Zero-SLM Sequential GDN Recurrence (SIMD8 Gen12.2 Upgrade!)
//    Groups: (32, 16, 1), Local: (64, 1, 1) [8 x SIMD8 = 8 cols/WG, 1 SG = 1 exact col]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_gdn_recurrence(
        const __global float * restrict conv_out, // [N, 8192]
        const __global float * restrict ba,       // [N, 64]
        __global float       * restrict state,    // [32, 128, 128]
        __global float       * restrict out,      // [N, 4096]
        int N,
        int commit_state) {
    const int vh    = (int)get_group_id(0);
    const int kh    = vh >> 1;
    const int col   = (int)get_group_id(1) * 8 + (int)get_sub_group_id();
    const int lane8 = (int)get_sub_group_local_id(); // 0..7

    float4 s0, s1, s2, s3;
    {
        const __global float4 * sp4_ld = (const __global float4 *)(
            state + (((ulong)vh * 128UL + (ulong)col) * 128UL));
        s0 = sp4_ld[0 * 8 + lane8];
        s1 = sp4_ld[1 * 8 + lane8];
        s2 = sp4_ld[2 * 8 + lane8];
        s3 = sp4_ld[3 * 8 + lane8];
    }

    const float out_scale = 0.0883883476f;

    __attribute__((opencl_unroll_hint(1)))
    for (int t = 0; t < N; ++t) {
        const __global float  * base  = conv_out + (ulong)t * 8192UL;
        const __global float4 * q4    = (const __global float4 *)(base + (ulong)kh * 128UL);
        const __global float4 * k4    = (const __global float4 *)(base + 2048UL + (ulong)kh * 128UL);
        const __global float  * v_raw = base + 4096UL + (ulong)vh * 128UL;

        const float beta  = ba[(ulong)t * 64UL + (ulong)vh];
        const float g_val = ba[(ulong)t * 64UL + 32UL + (ulong)vh];
        const float v_col = v_raw[col];

        const float4 kk0 = k4[0 * 8 + lane8];
        const float4 kk1 = k4[1 * 8 + lane8];
        const float4 kk2 = k4[2 * 8 + lane8];
        const float4 kk3 = k4[3 * 8 + lane8];

        float kv = 0.0f;
        kv = fma(s0.x, kk0.x, kv); kv = fma(s0.y, kk0.y, kv); kv = fma(s0.z, kk0.z, kv); kv = fma(s0.w, kk0.w, kv);
        kv = fma(s1.x, kk1.x, kv); kv = fma(s1.y, kk1.y, kv); kv = fma(s1.z, kk1.z, kv); kv = fma(s1.w, kk1.w, kv);
        kv = fma(s2.x, kk2.x, kv); kv = fma(s2.y, kk2.y, kv); kv = fma(s2.z, kk2.z, kv); kv = fma(s2.w, kk2.w, kv);
        kv = fma(s3.x, kk3.x, kv); kv = fma(s3.y, kk3.y, kv); kv = fma(s3.z, kk3.z, kv); kv = fma(s3.w, kk3.w, kv);
        kv = xelp_sg8_sum(kv);

        const float delta = fma(-g_val, kv, v_col) * beta;

        float att = 0.0f;
        {
            const float4 qq = q4[0 * 8 + lane8];
            s0 = fma(kk0, (float4)(delta), g_val * s0);
            att = fma(s0.x, qq.x, att); att = fma(s0.y, qq.y, att); att = fma(s0.z, qq.z, att); att = fma(s0.w, qq.w, att);
        }
        {
            const float4 qq = q4[1 * 8 + lane8];
            s1 = fma(kk1, (float4)(delta), g_val * s1);
            att = fma(s1.x, qq.x, att); att = fma(s1.y, qq.y, att); att = fma(s1.z, qq.z, att); att = fma(s1.w, qq.w, att);
        }
        {
            const float4 qq = q4[2 * 8 + lane8];
            s2 = fma(kk2, (float4)(delta), g_val * s2);
            att = fma(s2.x, qq.x, att); att = fma(s2.y, qq.y, att); att = fma(s2.z, qq.z, att); att = fma(s2.w, qq.w, att);
        }
        {
            const float4 qq = q4[3 * 8 + lane8];
            s3 = fma(kk3, (float4)(delta), g_val * s3);
            att = fma(s3.x, qq.x, att); att = fma(s3.y, qq.y, att); att = fma(s3.z, qq.z, att); att = fma(s3.w, qq.w, att);
        }
        att = xelp_sg8_sum(att);

        if (lane8 == 0) {
            out[(ulong)t * 4096UL + (ulong)vh * 128UL + (ulong)col] = att * out_scale;
        }
    }

    if (commit_state != 0) {
        __global float4 * sp4_st = (__global float4 *)(
            state + (((ulong)vh * 128UL + (ulong)col) * 128UL));
        sp4_st[0 * 8 + lane8] = s0;
        sp4_st[1 * 8 + lane8] = s1;
        sp4_st[2 * 8 + lane8] = s2;
        sp4_st[3 * 8 + lane8] = s3;
    }
}

// ============================================================================
// 3. Fused GDN Gated RMSNorm (1.0-centered, NO +1 fold!) - SIMD16 0-spill!
//    Groups: (32, N, 1), Local: (128, 1, 1) [8 x SIMD16]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void xelp_gdn_norm_gated(
        const __global float * restrict o_in,     // [N, 4096]
        const __global float * restrict qkvz,     // [N, 12288]
        const __global float * restrict ssm_norm, // [128] (1.0-centered)
        __global float       * restrict dst,      // [N, 4096]
        float eps) {
    const int h   = (int)get_group_id(0);
    const int tok = (int)get_group_id(1);
    const int tid = (int)get_local_id(0);

    __local float s_w[8];
    const ulong idx = (ulong)tok * 4096UL + (ulong)h * 128UL + (ulong)tid;
    const float v   = o_in[idx];
    const float ss  = xelp_sg16_sum(v * v);
    if ((tid & 15) == 0) s_w[tid >> 4] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);

    const float tot = ((s_w[0] + s_w[1]) + (s_w[2] + s_w[3])) +
                      ((s_w[4] + s_w[5]) + (s_w[6] + s_w[7]));
    const float inv = rsqrt(tot * (1.0f / 128.0f) + eps);
    const float z   = qkvz[(ulong)tok * 12288UL + 8192UL + (ulong)h * 128UL + (ulong)tid];
    dst[idx] = (v * inv * ssm_norm[tid]) * xelp_sigmoid(z);
}

// ============================================================================
// 3B. Fused GDN Gated RMSNorm + Zero-qsum G32 Quant
//     Groups: (32, N, 1), Local: (64, 1, 1) [4 x SIMD16 = 4 G32 groups/head, 16 B SLM]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_gdn_norm_gated_quant_g32(
        const __global float * restrict o_in,     // [N, 4096]
        const __global float * restrict qkvz,     // [N, 12288]
        const __global float * restrict ssm_norm, // [128]
        __global ushort      * restrict X_q8,     // [N, 128, 16]
        __global float       * restrict X_sc,     // [N, 128] or [128, N]
        float eps,
        int sc_t_stride) {
    const int h    = (int)get_group_id(0);
    const int tok  = (int)get_group_id(1);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();

    __local float s_w[4];
    const int c0 = sg * 32 + lane * 2;
    const int c1 = c0 + 1;
    const ulong ob = (ulong)tok * 4096UL + (ulong)h * 128UL;
    const float v0 = o_in[ob + (ulong)c0];
    const float v1 = o_in[ob + (ulong)c1];
    const float ss = xelp_sg16_sum(v0 * v0 + v1 * v1);
    if (lane == 0) s_w[sg] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);

    const float inv  = rsqrt(((s_w[0] + s_w[1]) + (s_w[2] + s_w[3])) * (1.0f / 128.0f) + eps);
    const ulong zb   = (ulong)tok * 12288UL + 8192UL + (ulong)h * 128UL;
    const float out0 = (v0 * inv * ssm_norm[c0]) * xelp_sigmoid(qkvz[zb + (ulong)c0]);
    const float out1 = (v1 * inv * ssm_norm[c1]) * xelp_sigmoid(qkvz[zb + (ulong)c1]);
    xelp_sg16_quant_g32_opt(out0, out1, X_q8, X_sc, tok, h * 4 + sg, 128, sc_t_stride, lane);
}

// ============================================================================
// 4. Tree-Aware Non-Mutating GDN Conv1D + SiLU + Fused Q/K L2-Norm + Save Raw QKV
//    Groups: (64, 1, 1), Local: (128, 1, 1) [8 x SIMD16, 32 B SLM]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void xelp_gdn_conv_silu_tree(
        const __global float        * restrict qkvz,
        const __global float        * restrict conv_w,
        const __global float        * restrict conv_state,
        __global float              * restrict conv_out,
        __global float              * restrict qkv_save,
        const __global XeLpStepMeta * restrict meta,
        int N,
        float eps) {
    const int head = (int)get_group_id(0);
    const int tid  = (int)get_local_id(0);
    const int ch   = head * 128 + tid;

    __local float s_n[8];

    const float h0 = conv_state[0UL * 8192UL + (ulong)ch];
    const float h1 = conv_state[1UL * 8192UL + (ulong)ch];
    const float h2 = conv_state[2UL * 8192UL + (ulong)ch];
    const float w0 = conv_w[(ulong)ch * 4UL + 0UL];
    const float w1 = conv_w[(ulong)ch * 4UL + 1UL];
    const float w2 = conv_w[(ulong)ch * 4UL + 2UL];
    const float w3 = conv_w[(ulong)ch * 4UL + 3UL];

    __attribute__((opencl_unroll_hint(1)))
    for (int t = 0; t < N; ++t) {
        const float x0 = qkvz[(ulong)t * 12288UL + (ulong)ch];
        qkv_save[(ulong)t * 8192UL + (ulong)ch] = x0;

        const int p1 = meta->tree_parent[t];
        const int p2 = (p1 >= 0) ? meta->tree_parent[p1] : -1;
        const int p3 = (p2 >= 0) ? meta->tree_parent[p2] : -1;

        float tm1, tm2, tm3;
        if (p1 < 0)      { tm1 = h2; tm2 = h1; tm3 = h0; }
        else if (p2 < 0) { tm1 = qkvz[(ulong)p1 * 12288UL + (ulong)ch]; tm2 = h2; tm3 = h1; }
        else if (p3 < 0) { tm1 = qkvz[(ulong)p1 * 12288UL + (ulong)ch]; tm2 = qkvz[(ulong)p2 * 12288UL + (ulong)ch]; tm3 = h2; }
        else             { tm1 = qkvz[(ulong)p1 * 12288UL + (ulong)ch]; tm2 = qkvz[(ulong)p2 * 12288UL + (ulong)ch]; tm3 = qkvz[(ulong)p3 * 12288UL + (ulong)ch]; }

        const float y = fma(w3, x0, fma(w2, tm1, fma(w1, tm2, w0 * tm3)));
        float sv = xelp_silu(y);
        if (head < 32) {
            const float sq = xelp_sg16_sum(sv * sv);
            if ((tid & 15) == 0) s_n[tid >> 4] = sq;
            barrier(CLK_LOCAL_MEM_FENCE);
            const float ss = ((s_n[0] + s_n[1]) + (s_n[2] + s_n[3])) +
                             ((s_n[4] + s_n[5]) + (s_n[6] + s_n[7]));
            sv *= rsqrt(ss + 128.0f * eps);
            if (t + 1 < N) barrier(CLK_LOCAL_MEM_FENCE);
        }
        conv_out[(ulong)t * 8192UL + (ulong)ch] = sv;
    }
}

// ============================================================================
// 5a / 5b. Zero-Barrier Tree-Aware Heavy-Light DFS GDN Recurrence (SIMD8!)
//          s1: MAX_SLOTS=1 (4 KiB SLM), s2: MAX_SLOTS=2 (8 KiB SLM)
//          Groups: (32, 16, 1), Local: (64, 1, 1) [8 x SIMD8]
// ============================================================================
#define XELP_DEFINE_GDN_RECURRENCE_TREE(KNAME, MAX_SLOTS)                                     \
__attribute__((intel_reqd_sub_group_size(8)))                                                 \
__attribute__((reqd_work_group_size(64, 1, 1)))                                               \
__kernel void KNAME(                                                                          \
        const __global float        * restrict conv_out,                                      \
        const __global float        * restrict ba,                                            \
        const __global float        * restrict state,                                         \
        __global float              * restrict out,                                           \
        const __global XeLpStepMeta * restrict meta) {                                        \
    const int vh    = (int)get_group_id(0);                                                   \
    const int kh    = vh >> 1;                                                                \
    const int tid   = (int)get_local_id(0);                                                   \
    const int col   = (int)get_group_id(1) * 8 + (int)get_sub_group_id();                     \
    const int lane8 = (int)get_sub_group_local_id();                                          \
                                                                                              \
    __local float4 s_stack[MAX_SLOTS][64][4];                                                 \
                                                                                              \
    const __global float4 * sp4 = (const __global float4 *)(                                  \
        state + (((ulong)vh * 128UL + (ulong)col) * 128UL));                                  \
    float4 s0 = sp4[0 * 8 + lane8];                                                           \
    float4 s1 = sp4[1 * 8 + lane8];                                                           \
    float4 s2 = sp4[2 * 8 + lane8];                                                           \
    float4 s3 = sp4[3 * 8 + lane8];                                                           \
                                                                                              \
    const float out_scale = 0.0883883476f;                                                    \
    const int n_ops = meta->dfs_n_ops;                                                        \
                                                                                              \
    __attribute__((opencl_unroll_hint(1)))                                                    \
    for (int pc = 0; pc < n_ops; ++pc) {                                                      \
        const int op = meta->dfs_ops[pc];                                                     \
        if (op < 0) {                                                                         \
            if (op >= -10) {                                                                  \
                const int sl = (MAX_SLOTS == 1) ? 0 : (-op - 1);                              \
                s_stack[sl][tid][0] = s0; s_stack[sl][tid][1] = s1;                           \
                s_stack[sl][tid][2] = s2; s_stack[sl][tid][3] = s3;                           \
            } else {                                                                          \
                const int sl = (MAX_SLOTS == 1) ? 0 : (-op - 11);                             \
                s0 = s_stack[sl][tid][0]; s1 = s_stack[sl][tid][1];                           \
                s2 = s_stack[sl][tid][2]; s3 = s_stack[sl][tid][3];                           \
            }                                                                                 \
            continue;                                                                         \
        }                                                                                     \
        const int t = op;                                                                     \
        const __global float  * base  = conv_out + (ulong)t * 8192UL;                         \
        const __global float4 * q4    = (const __global float4 *)(base + (ulong)kh * 128UL);  \
        const __global float4 * k4    = (const __global float4 *)(base + 2048UL + (ulong)kh * 128UL); \
        const __global float  * v_raw = base + 4096UL + (ulong)vh * 128UL;                    \
                                                                                              \
        const float beta  = ba[(ulong)t * 64UL + (ulong)vh];                                  \
        const float g_val = ba[(ulong)t * 64UL + 32UL + (ulong)vh];                           \
        const float v_col = v_raw[col];                                                       \
                                                                                              \
        const float4 kk0 = k4[0 * 8 + lane8];                                                 \
        const float4 kk1 = k4[1 * 8 + lane8];                                                 \
        const float4 kk2 = k4[2 * 8 + lane8];                                                 \
        const float4 kk3 = k4[3 * 8 + lane8];                                                 \
                                                                                              \
        float kv = 0.0f;                                                                      \
        kv = fma(s0.x, kk0.x, kv); kv = fma(s0.y, kk0.y, kv); kv = fma(s0.z, kk0.z, kv); kv = fma(s0.w, kk0.w, kv); \
        kv = fma(s1.x, kk1.x, kv); kv = fma(s1.y, kk1.y, kv); kv = fma(s1.z, kk1.z, kv); kv = fma(s1.w, kk1.w, kv); \
        kv = fma(s2.x, kk2.x, kv); kv = fma(s2.y, kk2.y, kv); kv = fma(s2.z, kk2.z, kv); kv = fma(s2.w, kk2.w, kv); \
        kv = fma(s3.x, kk3.x, kv); kv = fma(s3.y, kk3.y, kv); kv = fma(s3.z, kk3.z, kv); kv = fma(s3.w, kk3.w, kv); \
        kv = xelp_sg8_sum(kv);                                                                \
                                                                                              \
        const float delta = fma(-g_val, kv, v_col) * beta;                                    \
                                                                                              \
        float att = 0.0f;                                                                     \
        { const float4 qq = q4[0*8+lane8]; s0 = fma(kk0,(float4)(delta),g_val*s0); att=fma(s0.x,qq.x,att); att=fma(s0.y,qq.y,att); att=fma(s0.z,qq.z,att); att=fma(s0.w,qq.w,att); } \
        { const float4 qq = q4[1*8+lane8]; s1 = fma(kk1,(float4)(delta),g_val*s1); att=fma(s1.x,qq.x,att); att=fma(s1.y,qq.y,att); att=fma(s1.z,qq.z,att); att=fma(s1.w,qq.w,att); } \
        { const float4 qq = q4[2*8+lane8]; s2 = fma(kk2,(float4)(delta),g_val*s2); att=fma(s2.x,qq.x,att); att=fma(s2.y,qq.y,att); att=fma(s2.z,qq.z,att); att=fma(s2.w,qq.w,att); } \
        { const float4 qq = q4[3*8+lane8]; s3 = fma(kk3,(float4)(delta),g_val*s3); att=fma(s3.x,qq.x,att); att=fma(s3.y,qq.y,att); att=fma(s3.z,qq.z,att); att=fma(s3.w,qq.w,att); } \
        att = xelp_sg8_sum(att);                                                              \
                                                                                              \
        if (lane8 == 0) {                                                                     \
            out[(ulong)t * 4096UL + (ulong)vh * 128UL + (ulong)col] = att * out_scale;        \
        }                                                                                     \
    }                                                                                         \
}

XELP_DEFINE_GDN_RECURRENCE_TREE(xelp_gdn_recurrence_tree_s1, 1)
XELP_DEFINE_GDN_RECURRENCE_TREE(xelp_gdn_recurrence_tree_s2, 2)
#undef XELP_DEFINE_GDN_RECURRENCE_TREE

// ============================================================================
// 6. Batched Single-Launch Commit for ALL 30 GDN Conv1D States
//    Groups: (32, 30, 1), Local: (256, 1, 1) [16 x SIMD16]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xelp_gdn_conv_commit_all30(
        const __global float        * restrict qkv_save_all,
        __global float              * restrict conv_state_all,
        const __global XeLpStepMeta * restrict meta) {
    const int ch = (int)get_group_id(0) * 256 + (int)get_local_id(0);
    const int gi = (int)get_group_id(1);
    if (ch >= 8192) return;

    const __global float * qkv_save = qkv_save_all   + (ulong)gi * (8UL * 8192UL);
    __global float       * cstate   = conv_state_all + (ulong)gi * (3UL * 8192UL);

    float h0 = cstate[0UL * 8192UL + (ulong)ch];
    float h1 = cstate[1UL * 8192UL + (ulong)ch];
    float h2 = cstate[2UL * 8192UL + (ulong)ch];

    const int n_acc = meta->accept_len;
    __attribute__((opencl_unroll_hint(1)))
    for (int k = 0; k < n_acc; ++k) {
        const float x = qkv_save[(ulong)meta->accept_path[k] * 8192UL + (ulong)ch];
        h0 = h1; h1 = h2; h2 = x;
    }

    cstate[0UL * 8192UL + (ulong)ch] = h0;
    cstate[1UL * 8192UL + (ulong)ch] = h1;
    cstate[2UL * 8192UL + (ulong)ch] = h2;
}

// ============================================================================
// 7. Zero-Barrier, Zero-SLM Batched Single-Launch Commit for ALL 30 GDN SSM States (SIMD8!)
//    Groups: (32, 16, 30), Local: (64, 1, 1) [8 x SIMD8]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_gdn_rec_commit_all30(
        const __global float        * restrict conv_save_all,
        const __global float        * restrict ba_save_all,
        __global float              * restrict ssm_state_all,
        const __global XeLpStepMeta * restrict meta) {
    const int vh    = (int)get_group_id(0);
    const int kh    = vh >> 1;
    const int gi    = (int)get_group_id(2);
    const int col   = (int)get_group_id(1) * 8 + (int)get_sub_group_id();
    const int lane8 = (int)get_sub_group_local_id();

    const __global float * conv_out = conv_save_all + (ulong)gi * (8UL * 8192UL);
    const __global float * ba       = ba_save_all   + (ulong)gi * (8UL * 64UL);
    float4 s0, s1, s2, s3;
    {
        const __global float4 * sp4_ld = (const __global float4 *)(
            ssm_state_all + ((((ulong)gi * 32UL + (ulong)vh) * 128UL + (ulong)col) * 128UL));
        s0 = sp4_ld[0 * 8 + lane8];
        s1 = sp4_ld[1 * 8 + lane8];
        s2 = sp4_ld[2 * 8 + lane8];
        s3 = sp4_ld[3 * 8 + lane8];
    }

    const int n_acc = meta->accept_len;
    __attribute__((opencl_unroll_hint(1)))
    for (int k = 0; k < n_acc; ++k) {
        const int t = meta->accept_path[k];
        const __global float  * base  = conv_out + (ulong)t * 8192UL;
        const __global float4 * k4    = (const __global float4 *)(base + 2048UL + (ulong)kh * 128UL);
        const __global float  * v_raw = base + 4096UL + (ulong)vh * 128UL;

        const float beta  = ba[(ulong)t * 64UL + (ulong)vh];
        const float g_val = ba[(ulong)t * 64UL + 32UL + (ulong)vh];
        const float v_col = v_raw[col];

        const float4 kk0 = k4[0 * 8 + lane8];
        const float4 kk1 = k4[1 * 8 + lane8];
        const float4 kk2 = k4[2 * 8 + lane8];
        const float4 kk3 = k4[3 * 8 + lane8];

        float kv = 0.0f;
        kv = fma(s0.x, kk0.x, kv); kv = fma(s0.y, kk0.y, kv); kv = fma(s0.z, kk0.z, kv); kv = fma(s0.w, kk0.w, kv);
        kv = fma(s1.x, kk1.x, kv); kv = fma(s1.y, kk1.y, kv); kv = fma(s1.z, kk1.z, kv); kv = fma(s1.w, kk1.w, kv);
        kv = fma(s2.x, kk2.x, kv); kv = fma(s2.y, kk2.y, kv); kv = fma(s2.z, kk2.z, kv); kv = fma(s2.w, kk2.w, kv);
        kv = fma(s3.x, kk3.x, kv); kv = fma(s3.y, kk3.y, kv); kv = fma(s3.z, kk3.z, kv); kv = fma(s3.w, kk3.w, kv);
        kv = xelp_sg8_sum(kv);

        const float delta = fma(-g_val, kv, v_col) * beta;
        s0 = fma(kk0, (float4)(delta), g_val * s0);
        s1 = fma(kk1, (float4)(delta), g_val * s1);
        s2 = fma(kk2, (float4)(delta), g_val * s2);
        s3 = fma(kk3, (float4)(delta), g_val * s3);
    }

    __global float4 * sp4_st = (__global float4 *)(
        ssm_state_all + ((((ulong)gi * 32UL + (ulong)vh) * 128UL + (ulong)col) * 128UL));
    sp4_st[0 * 8 + lane8] = s0;
    sp4_st[1 * 8 + lane8] = s1;
    sp4_st[2 * 8 + lane8] = s2;
    sp4_st[3 * 8 + lane8] = s3;
}

// ============================================================================
// 8. PR #5: 4-Step Deferred GDN Rank-1 State Writeback (60 MiB -> 15 MiB/step!)
//    Reuses idle d_gdn_ba_save[gi][0..3] & d_gdn_conv_save[gi][0..3] (+0 B VRAM!)
//    100% BIT-EXACT (0.000e+00) with eager N=1 xelp_gdn_recurrence!
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_gdn_ba_splitk_reduce_defer(
        const __global float        * restrict ba_part,  // [SK, 1, 64]
        const __global float        * restrict gdn_a,    // [32]
        const __global float        * restrict dt_bias,  // [32]
        __global float              * restrict ba_save,  // [8, 64]
        const __global XeLpStepMeta * restrict meta,
        int SK) {
    const int lane = (int)get_local_id(0);
    const int slot = meta->gdn_defer_cnt;
    float s = 0.0f;
    for (int sk = 0; sk < SK; ++sk) {
        s += ba_part[(ulong)sk * 64UL + (ulong)lane];
    }
    float out_v;
    if (lane < 32) {
        out_v = xelp_sigmoid(s);
    } else {
        const int vh = lane - 32;
        out_v = exp(xelp_softplus(s + dt_bias[vh]) * gdn_a[vh]);
    }
    ba_save[(ulong)slot * 64UL + (ulong)lane] = out_v;
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void xelp_gdn_conv_silu_defer(
        const __global float        * restrict qkvz,       // [1, 12288]
        const __global float        * restrict conv_w,     // [8192, 4]
        __global float              * restrict conv_state, // [3, 8192]
        __global float              * restrict conv_save,  // [8, 8192]
        const __global XeLpStepMeta * restrict meta,
        float eps) {
    const int head = (int)get_group_id(0);
    const int tid  = (int)get_local_id(0);
    const int ch   = head * 128 + tid;
    const int slot = meta->gdn_defer_cnt;

    __local float s_n[8];

    const float h0 = conv_state[0UL * 8192UL + (ulong)ch];
    const float h1 = conv_state[1UL * 8192UL + (ulong)ch];
    const float h2 = conv_state[2UL * 8192UL + (ulong)ch];
    const float w0 = conv_w[(ulong)ch * 4UL + 0UL];
    const float w1 = conv_w[(ulong)ch * 4UL + 1UL];
    const float w2 = conv_w[(ulong)ch * 4UL + 2UL];
    const float w3 = conv_w[(ulong)ch * 4UL + 3UL];

    const float x = qkvz[(ulong)ch];
    const float y = fma(w3, x, fma(w2, h2, fma(w1, h1, w0 * h0)));
    float sv = xelp_silu(y);
    if (head < 32) {
        const float sq = xelp_sg16_sum(sv * sv);
        if ((tid & 15) == 0) s_n[tid >> 4] = sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float ss = ((s_n[0] + s_n[1]) + (s_n[2] + s_n[3])) +
                         ((s_n[4] + s_n[5]) + (s_n[6] + s_n[7]));
        sv *= rsqrt(ss + 128.0f * eps);
    }
    conv_save[(ulong)slot * 8192UL + (ulong)ch] = sv;
    conv_state[0UL * 8192UL + (ulong)ch] = h1;
    conv_state[1UL * 8192UL + (ulong)ch] = h2;
    conv_state[2UL * 8192UL + (ulong)ch] = x;
}

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_gdn_recurrence_deferred(
        const __global float        * restrict conv_save, // [8, 8192]
        const __global float        * restrict ba_save,   // [8, 64]
        __global float              * restrict state,     // [32, 128, 128]
        __global float              * restrict out,       // [1, 4096]
        const __global XeLpStepMeta * restrict meta) {
    const int vh    = (int)get_group_id(0);
    const int kh    = vh >> 1;
    const int col   = (int)get_group_id(1) * 8 + (int)get_sub_group_id();
    const int lane8 = (int)get_sub_group_local_id();

    float4 s0, s1, s2, s3;
    {
        const __global float4 * sp4_ld = (const __global float4 *)(
            state + (((ulong)vh * 128UL + (ulong)col) * 128UL));
        s0 = sp4_ld[0 * 8 + lane8];
        s1 = sp4_ld[1 * 8 + lane8];
        s2 = sp4_ld[2 * 8 + lane8];
        s3 = sp4_ld[3 * 8 + lane8];
    }

    const int   cnt       = meta->gdn_defer_cnt;
    const int   do_flush  = meta->gdn_defer_flush;
    const float out_scale = 0.0883883476f;

    __attribute__((opencl_unroll_hint(1)))
    for (int t = 0; t <= cnt; ++t) {
        const __global float  * base  = conv_save + (ulong)t * 8192UL;
        const __global float4 * k4    = (const __global float4 *)(base + 2048UL + (ulong)kh * 128UL);
        const __global float  * v_raw = base + 4096UL + (ulong)vh * 128UL;

        const float beta  = ba_save[(ulong)t * 64UL + (ulong)vh];
        const float g_val = ba_save[(ulong)t * 64UL + 32UL + (ulong)vh];
        const float v_col = v_raw[col];

        const float4 kk0 = k4[0 * 8 + lane8];
        const float4 kk1 = k4[1 * 8 + lane8];
        const float4 kk2 = k4[2 * 8 + lane8];
        const float4 kk3 = k4[3 * 8 + lane8];

        float kv = 0.0f;
        kv = fma(s0.x, kk0.x, kv); kv = fma(s0.y, kk0.y, kv); kv = fma(s0.z, kk0.z, kv); kv = fma(s0.w, kk0.w, kv);
        kv = fma(s1.x, kk1.x, kv); kv = fma(s1.y, kk1.y, kv); kv = fma(s1.z, kk1.z, kv); kv = fma(s1.w, kk1.w, kv);
        kv = fma(s2.x, kk2.x, kv); kv = fma(s2.y, kk2.y, kv); kv = fma(s2.z, kk2.z, kv); kv = fma(s2.w, kk2.w, kv);
        kv = fma(s3.x, kk3.x, kv); kv = fma(s3.y, kk3.y, kv); kv = fma(s3.z, kk3.z, kv); kv = fma(s3.w, kk3.w, kv);
        kv = xelp_sg8_sum(kv);

        const float delta = fma(-g_val, kv, v_col) * beta;
        s0 = fma(kk0, (float4)(delta), g_val * s0);
        s1 = fma(kk1, (float4)(delta), g_val * s1);
        s2 = fma(kk2, (float4)(delta), g_val * s2);
        s3 = fma(kk3, (float4)(delta), g_val * s3);

        if (t == cnt) {
            const __global float4 * q4 = (const __global float4 *)(base + (ulong)kh * 128UL);
            float att = 0.0f;
            { const float4 qq = q4[0*8+lane8]; att=fma(s0.x,qq.x,att); att=fma(s0.y,qq.y,att); att=fma(s0.z,qq.z,att); att=fma(s0.w,qq.w,att); }
            { const float4 qq = q4[1*8+lane8]; att=fma(s1.x,qq.x,att); att=fma(s1.y,qq.y,att); att=fma(s1.z,qq.z,att); att=fma(s1.w,qq.w,att); }
            { const float4 qq = q4[2*8+lane8]; att=fma(s2.x,qq.x,att); att=fma(s2.y,qq.y,att); att=fma(s2.z,qq.z,att); att=fma(s2.w,qq.w,att); }
            { const float4 qq = q4[3*8+lane8]; att=fma(s3.x,qq.x,att); att=fma(s3.y,qq.y,att); att=fma(s3.z,qq.z,att); att=fma(s3.w,qq.w,att); }
            att = xelp_sg8_sum(att);
            if (lane8 == 0) {
                out[(ulong)vh * 128UL + (ulong)col] = att * out_scale;
            }
        }
    }

    if (do_flush != 0) {
        __global float4 * sp4_st = (__global float4 *)(
            state + (((ulong)vh * 128UL + (ulong)col) * 128UL));
        sp4_st[0 * 8 + lane8] = s0;
        sp4_st[1 * 8 + lane8] = s1;
        sp4_st[2 * 8 + lane8] = s2;
        sp4_st[3 * 8 + lane8] = s3;
    }
}
