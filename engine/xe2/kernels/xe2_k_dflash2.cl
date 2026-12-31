// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-Xe2 -- DFlash2 Speculative Drafter (5L Dynamic-Conv Block Attn) OpenCL C 3.0 Kernels
// Build flags: -cl-std=CL3.0 -cl-mad-enable (STRICTLY NO -cl-fast-relaxed-math!)
// Targets: mod_128grf (8 HW threads/XVE), 0 B spill, 0 B private memory, 100% deterministic.
//
// Kernels (12 entry points, 1-to-1 coverage of Quma quma_dflash2.cuh):
//   1.  xe2_df2_rmsnorm_quant_g32       : RMSNorm 2048 + optional Y + unified X_q8 + X_ds (float2)
//   2.  xe2_df2_rmsnorm_quant_i8_g32    : RMSNorm 2048 + optional Y + unified X_q8 + X_sc (float)
//   3.  xe2_df2_conv_in_quant_g32       : Dynamic conv K=2 (group=16) in + unified X_q8 + X_ds
//   4.  xe2_df2_conv_in_quant_i8_g32    : Dynamic conv K=2 (group=16) in + unified X_q8 + X_sc
//   5.  xe2_df2_conv_out_res_add        : Dynamic conv K=2 out + residual add
//   6.  xe2_df2_qk_norm_rope_kv_fused   : Dual-mode QKV(2560)/Inject-KV(512) norm + 128d RoPE + SWA-2048 ring KV!
//   7.  xe2_df2_gqa_attn                : 0-SLM / 0-barrier SIMD32 (uint2 256B/SG) SWA-2048 circular ring GQA!
//   8.  xe2_df2_swiglu_fused_quant_g32  : SwiGLU [B,12288] -> unified X_q8 + X_ds
//   9.  xe2_df2_swiglu_fused_quant_i8_g32: SwiGLU [B,12288] -> unified X_q8 + X_sc
//   10. xe2_df2_topk16_stage1           : 0-scratch 4-scalar-reg heap GPU Top-16 Stage 1
//   11. xe2_df2_topk16_merge            : Deterministic Top-16 Stage 2 merge
//   12. xe2_df2_gather_tap_rows         : Accepted-path tap feature gather [n_acc, 10240]
//
// CRITICAL RING-BUFFER SAFETY (#184/#185/#189):
//   - Committed history KV cache has fixed SWA=2048 slots (10.00 MiB total across 5 layers!)
//     addressed via `slot = p & 2047` with causal window guard `kp_start = max(0, q_pos - 2047)`.
//   - Ephemeral draft tokens (is_inject == 0) write to optional scratch `draft_k/draft_v [8,2,128]`
//     (4 KiB/layer) when non-NULL so drafting at kv_ctx >= 2041 NEVER clobbers live committed
//     history slots [0..6] needed by tok=0..6 or the next round when n_acc < 8!
//     (Falls back to in-place `p & 2047` if draft_k/draft_v == NULL.)

#ifndef XE2_CL_COMMON_H
#define XE2_CL_COMMON_H

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

typedef struct __attribute__((aligned(64))) Xe2StepMeta {
    ulong tree_mask[16];     //   0..127: ancestor bitmasks for tree QSA GQA
    int   pos[16];           // 128..191: token positions for IMRoPE
    int   tree_parent[16];   // 192..255: tree parent indices (-1 for root)
    int   dfs_ops[32];       // 256..383: Heavy-Light DFS bytecode (>=0 tok, -1..-10 PUSH, -11..-20 POP)
    int   accept_path[16];   // 384..447: accepted path node indices [0..accept_len-1]
    int   kv_len;            // 448..451: Target QSA KV prefix length
    int   df2_kv_ctx;        // 452..455: DFlash2 monotonic logical KV prefix (ring slot = p & 2047)
    int   n_tokens;          // 456..459: active batch size N (1..16)
    int   dfs_n_ops;         // 460..463: valid entries in dfs_ops[]
    int   accept_len;        // 464..467: accepted path length n_acc (1..8) for immutable cl_commit
    int   draft_vocab;       // 468..471: active draft vocab (98304 / 163840 / 248320)
    int   need_kv_compact;   // 472..475: 1 if non-contiguous tree branch, 0 if chain (early-out)
    int   _pad[9];           // 476..511: explicit zero pad -> exact 512 B
} Xe2StepMeta;

typedef char _xe2_assert_meta_size[(sizeof(Xe2StepMeta) == 512) ? 1 : -1];

static inline __attribute__((unused)) float xe2_silu(float x) {
    return x / (1.0f + exp(-x));
}

static inline __attribute__((unused)) float xe2_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline __attribute__((unused)) float xe2_softplus(float x) {
    return (x > 20.0f) ? x : log1p(exp(x));
}

static inline __attribute__((unused)) float xe2_sg16_sum(float x) {
    x += intel_sub_group_shuffle_xor(x, 8u);
    x += intel_sub_group_shuffle_xor(x, 4u);
    x += intel_sub_group_shuffle_xor(x, 2u);
    x += intel_sub_group_shuffle_xor(x, 1u);
    return x;
}

static inline __attribute__((unused)) float xe2_sg16_max(float x) {
    x = fmax(x, intel_sub_group_shuffle_xor(x, 8u));
    x = fmax(x, intel_sub_group_shuffle_xor(x, 4u));
    x = fmax(x, intel_sub_group_shuffle_xor(x, 2u));
    x = fmax(x, intel_sub_group_shuffle_xor(x, 1u));
    return x;
}

static inline __attribute__((unused)) int xe2_sg16_sum_i(int x) {
    x += intel_sub_group_shuffle_xor(x, 8u);
    x += intel_sub_group_shuffle_xor(x, 4u);
    x += intel_sub_group_shuffle_xor(x, 2u);
    x += intel_sub_group_shuffle_xor(x, 1u);
    return x;
}

static inline __attribute__((unused)) float xe2_sg32_sum(float x) {
    x += intel_sub_group_shuffle_xor(x, 16u);
    x += intel_sub_group_shuffle_xor(x, 8u);
    x += intel_sub_group_shuffle_xor(x, 4u);
    x += intel_sub_group_shuffle_xor(x, 2u);
    x += intel_sub_group_shuffle_xor(x, 1u);
    return x;
}

static inline __attribute__((unused)) float xe2_lane8_sum(float x) {
    x += intel_sub_group_shuffle_xor(x, 4u);
    x += intel_sub_group_shuffle_xor(x, 2u);
    x += intel_sub_group_shuffle_xor(x, 1u);
    return x;
}

static inline __attribute__((unused)) void xe2_sg16_quant_g32(
        float v0,
        float v1,
        __global ushort * restrict X_q8,
        __global float2 * restrict X_ds,
        ulong dst_g,
        int lane) {
    const float am  = xe2_sg16_max(fmax(fabs(v0), fabs(v1)));
    const float dx  = am * (1.0f / 127.0f);
    const float isc = (am > 0.0f) ? (127.0f / am) : 0.0f;

    int q0 = convert_int_rte(v0 * isc);
    int q1 = convert_int_rte(v1 * isc);
    q0 = (q0 < -127) ? -127 : ((q0 > 127) ? 127 : q0);
    q1 = (q1 < -127) ? -127 : ((q1 > 127) ? 127 : q1);

    const int qsum = xe2_sg16_sum_i(q0 + q1);
    const ushort pk = (ushort)((uchar)(char)q0) | ((ushort)((uchar)(char)q1) << 8);
    X_q8[dst_g * 16UL + (ulong)lane] = pk;
    if (lane == 0) {
        X_ds[dst_g] = (float2)(dx, dx * (float)qsum);
    }
}

static inline __attribute__((unused)) void xe2_sg16_quant_i8_g32(
        float v0,
        float v1,
        __global ushort * restrict X_q8,
        __global float  * restrict X_sc,
        ulong dst_g,
        int lane) {
    const float am  = xe2_sg16_max(fmax(fabs(v0), fabs(v1)));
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

#endif // XE2_CL_COMMON_H

// ============================================================================
// 1. DFlash2 RMSNorm (2048) + Optional FP32 Y + Unified Sequential X_q8 + X_ds (W4A8 / lm_head)
//    Groups: (N, 1, 1), Local: (256, 1, 1) [16 x SIMD16; 64 B SLM, 0 private arrays]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xe2_df2_rmsnorm_quant_g32(
        const __global float * restrict X,    // [N, 2048]
        const __global float * restrict W,    // [2048]
        __global float       * restrict Y,    // [N, 2048] optional (NULL ok)
        __global ushort      * restrict X_q8, // [N, 64, 16] optional (NULL ok)
        __global float2      * restrict X_ds, // [N, 64] (non-NULL when X_q8 != NULL)
        float eps) {
    const int tok  = (int)get_group_id(0);
    const int tid  = (int)get_local_id(0);
    const int sg   = (int)get_sub_group_id();       // 0..15
    const int lane = (int)get_sub_group_local_id(); // 0..15

    __local float s_w[16];

    const __global float * xp = X + (ulong)tok * 2048UL;
    const int g0 = sg * 4 + 0, g1 = sg * 4 + 1, g2 = sg * 4 + 2, g3 = sg * 4 + 3;
    const int p0 = g0 * 32 + lane * 2;
    const int p1 = g1 * 32 + lane * 2;
    const int p2 = g2 * 32 + lane * 2;
    const int p3 = g3 * 32 + lane * 2;

    const float v0a = xp[p0], v0b = xp[p0 + 1];
    const float v1a = xp[p1], v1b = xp[p1 + 1];
    const float v2a = xp[p2], v2b = xp[p2 + 1];
    const float v3a = xp[p3], v3b = xp[p3 + 1];

    float ss = (v0a * v0a + v0b * v0b) + (v1a * v1a + v1b * v1b)
             + (v2a * v2a + v2b * v2b) + (v3a * v3a + v3b * v3b);
    ss = xe2_sg16_sum(ss);
    if (lane == 0) s_w[sg] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 16; ++w) tot += s_w[w];
        s_w[0] = rsqrt(tot * (1.0f / 2048.0f) + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = s_w[0];

    const float n0a = v0a * inv * W[p0],     n0b = v0b * inv * W[p0 + 1];
    const float n1a = v1a * inv * W[p1],     n1b = v1b * inv * W[p1 + 1];
    const float n2a = v2a * inv * W[p2],     n2b = v2b * inv * W[p2 + 1];
    const float n3a = v3a * inv * W[p3],     n3b = v3b * inv * W[p3 + 1];

    if (Y != 0) {
        __global float * yp = Y + (ulong)tok * 2048UL;
        yp[p0] = n0a; yp[p0 + 1] = n0b;
        yp[p1] = n1a; yp[p1 + 1] = n1b;
        yp[p2] = n2a; yp[p2 + 1] = n2b;
        yp[p3] = n3a; yp[p3 + 1] = n3b;
    }
    if (X_q8 != 0) {
        const ulong gb = (ulong)tok * 64UL;
        xe2_sg16_quant_g32(n0a, n0b, X_q8, X_ds, gb + (ulong)g0, lane);
        xe2_sg16_quant_g32(n1a, n1b, X_q8, X_ds, gb + (ulong)g1, lane);
        xe2_sg16_quant_g32(n2a, n2b, X_q8, X_ds, gb + (ulong)g2, lane);
        xe2_sg16_quant_g32(n3a, n3b, X_q8, X_ds, gb + (ulong)g3, lane);
    }
}

// ============================================================================
// 2. DFlash2 RMSNorm (2048) + Optional FP32 Y + Unified Sequential X_q8 + X_sc (W8A8)
//    Groups: (N, 1, 1), Local: (256, 1, 1) [16 x SIMD16; 64 B SLM, 0 private arrays]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xe2_df2_rmsnorm_quant_i8_g32(
        const __global float * restrict X,    // [N, 2048]
        const __global float * restrict W,    // [2048]
        __global float       * restrict Y,    // [N, 2048] optional (NULL ok)
        __global ushort      * restrict X_q8, // [N, 64, 16] optional (NULL ok)
        __global float       * restrict X_sc, // [N, 64] (non-NULL when X_q8 != NULL)
        float eps) {
    const int tok  = (int)get_group_id(0);
    const int tid  = (int)get_local_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();

    __local float s_w[16];

    const __global float * xp = X + (ulong)tok * 2048UL;
    const int g0 = sg * 4 + 0, g1 = sg * 4 + 1, g2 = sg * 4 + 2, g3 = sg * 4 + 3;
    const int p0 = g0 * 32 + lane * 2;
    const int p1 = g1 * 32 + lane * 2;
    const int p2 = g2 * 32 + lane * 2;
    const int p3 = g3 * 32 + lane * 2;

    const float v0a = xp[p0], v0b = xp[p0 + 1];
    const float v1a = xp[p1], v1b = xp[p1 + 1];
    const float v2a = xp[p2], v2b = xp[p2 + 1];
    const float v3a = xp[p3], v3b = xp[p3 + 1];

    float ss = (v0a * v0a + v0b * v0b) + (v1a * v1a + v1b * v1b)
             + (v2a * v2a + v2b * v2b) + (v3a * v3a + v3b * v3b);
    ss = xe2_sg16_sum(ss);
    if (lane == 0) s_w[sg] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 16; ++w) tot += s_w[w];
        s_w[0] = rsqrt(tot * (1.0f / 2048.0f) + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = s_w[0];

    const float n0a = v0a * inv * W[p0],     n0b = v0b * inv * W[p0 + 1];
    const float n1a = v1a * inv * W[p1],     n1b = v1b * inv * W[p1 + 1];
    const float n2a = v2a * inv * W[p2],     n2b = v2b * inv * W[p2 + 1];
    const float n3a = v3a * inv * W[p3],     n3b = v3b * inv * W[p3 + 1];

    if (Y != 0) {
        __global float * yp = Y + (ulong)tok * 2048UL;
        yp[p0] = n0a; yp[p0 + 1] = n0b;
        yp[p1] = n1a; yp[p1 + 1] = n1b;
        yp[p2] = n2a; yp[p2 + 1] = n2b;
        yp[p3] = n3a; yp[p3 + 1] = n3b;
    }
    if (X_q8 != 0) {
        const ulong gb = (ulong)tok * 64UL;
        xe2_sg16_quant_i8_g32(n0a, n0b, X_q8, X_sc, gb + (ulong)g0, lane);
        xe2_sg16_quant_i8_g32(n1a, n1b, X_q8, X_sc, gb + (ulong)g1, lane);
        xe2_sg16_quant_i8_g32(n2a, n2b, X_q8, X_sc, gb + (ulong)g2, lane);
        xe2_sg16_quant_i8_g32(n3a, n3b, X_q8, X_sc, gb + (ulong)g3, lane);
    }
}

// ============================================================================
// 3. Dynamic Conv In (K=2, group=16) + Unified X_q8 + X_ds (Q4_0 / W4A8 mode)
//    Groups: (4, B_run, 1), Local: (256, 1, 1) [16 x SIMD16 = 512 dims/WG -> 0 SLM]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xe2_df2_conv_in_quant_g32(
        const __global float * restrict hidden, // [B_run, 2048]
        const __global float * restrict dyn,    // [B_run, 512]
        const __global float * restrict base,   // [2, 2, 2048]
        __global ushort      * restrict X_q8,   // [B_run, 64, 16]
        __global float2      * restrict X_ds) { // [B_run, 64]
    const int sg   = (int)get_sub_group_id();       // 0..15
    const int lane = (int)get_sub_group_local_id(); // 0..15
    const int g    = (int)get_group_id(0) * 16 + sg; // 0..63
    const int d0   = g * 32 + lane * 2;
    const int d1   = d0 + 1;
    const int tok  = (int)get_group_id(1);
    const int cgrp = d0 >> 4; // identical for d0 and d1 (2*lane, 2*lane+1)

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

    const float y0 = w0_a * v0_a + w1_a * v1_a;
    const float y1 = w0_b * v0_b + w1_b * v1_b;
    xe2_sg16_quant_g32(y0, y1, X_q8, X_ds, (ulong)tok * 64UL + (ulong)g, lane);
}

// ============================================================================
// 4. Dynamic Conv In (K=2, group=16) + Unified X_q8 + X_sc (Q8_0 / BF16 -> W8A8 mode)
//    Groups: (4, B_run, 1), Local: (256, 1, 1) [16 x SIMD16 -> 0 SLM]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xe2_df2_conv_in_quant_i8_g32(
        const __global float * restrict hidden, // [B_run, 2048]
        const __global float * restrict dyn,    // [B_run, 512]
        const __global float * restrict base,   // [2, 2, 2048]
        __global ushort      * restrict X_q8,   // [B_run, 64, 16]
        __global float       * restrict X_sc) { // [B_run, 64]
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

    const float y0 = w0_a * v0_a + w1_a * v1_a;
    const float y1 = w0_b * v0_b + w1_b * v1_b;
    xe2_sg16_quant_i8_g32(y0, y1, X_q8, X_sc, (ulong)tok * 64UL + (ulong)g, lane);
}

// ============================================================================
// 5. Dynamic Conv Out (K=2, group=16) + Residual Add
//    Groups: (8, B_run, 1), Local: (256, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xe2_df2_conv_out_res_add(
        const __global float * restrict hidden, // [B_run, 2048]
        const __global float * restrict dyn,    // [B_run, 512]
        const __global float * restrict base,   // [2, 2, 2048]
        const __global float * resid,  // [B_run, 2048] (intentionally non-restrict: may alias out!)
        __global float       * out) {  // [B_run, 2048] (may alias resid!)
    const int d    = (int)get_group_id(0) * 256 + (int)get_local_id(0);
    const int tok  = (int)get_group_id(1);
    const int cgrp = d >> 4;

    const float w0 = dyn[(ulong)tok * 512UL + 1UL * 256UL + 0UL * 128UL + (ulong)cgrp]
                   + base[1UL * 4096UL + 0UL * 2048UL + (ulong)d];
    const float w1 = dyn[(ulong)tok * 512UL + 1UL * 256UL + 1UL * 128UL + (ulong)cgrp]
                   + base[1UL * 4096UL + 1UL * 2048UL + (ulong)d];
    const float v0 = hidden[(ulong)tok * 2048UL + (ulong)d];
    const float v1 = (tok > 0) ? hidden[(ulong)(tok - 1) * 2048UL + (ulong)d] : 0.0f;
    out[(ulong)tok * 2048UL + (ulong)d] = resid[(ulong)tok * 2048UL + (ulong)d] + (w0 * v0 + w1 * v1);
}

// ============================================================================
// 6. Dual-Mode Q/K RMSNorm + 128d NeoX RoPE + Circular SWA-2048 Ring KV Store!
//    - Draft mode  (is_inject==0): Groups (18, B_run, 1), stride=2560, k_off=2048, v_off=2304.
//      Writes ephemeral draft K/V to draft_k/draft_v [8,2,128] (when non-NULL -> ZERO history
//      clobber at ctx >= 2041!), else writes circular slot = p & 2047.
//    - Inject mode (is_inject!=0): Groups (2, n_acc_or_max, 1), stride=512, k_off=0, v_off=256.
//      When kv_imm < 0 (immutable cl_commit), checks `if (tok >= meta->accept_len) return;`.
//      Writes committed K/V to circular ring slot = p & 2047 in [2048, 2, 128] (10 MiB fixed!).
//    Local: (128, 1, 1) [4 x SIMD32]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(32)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void xe2_df2_qk_norm_rope_kv_fused(
        const __global float       * restrict qkv,     // [N, stride]
        int stride,                                    // 2560 in draft, 512 in inject
        int k_off,                                     // 2048 in draft, 0 in inject
        int v_off,                                     // 2304 in draft, 256 in inject
        const __global float       * restrict w_qn,    // [128] (NULL ok in inject)
        const __global float       * restrict w_kn,    // [128]
        const __global Xe2StepMeta * restrict meta,
        int kv_imm,                                    // >=0 explicit prefill pos, <0 reads meta->df2_kv_ctx
        __global float             * restrict q_out,   // [B, 16, 128] (NULL in inject)
        __global half              * restrict k_cache, // [2048, 2, 128] circular SWA ring
        __global half              * restrict v_cache, // [2048, 2, 128] circular SWA ring
        __global half              * restrict draft_k, // [8, 2, 128] ephemeral scratch (NULL -> ring fallback)
        __global half              * restrict draft_v, // [8, 2, 128] ephemeral scratch (NULL -> ring fallback)
        float eps,
        float rope_theta,
        int is_inject) {
    const int b   = (int)get_group_id(0);
    const int tok = (int)get_group_id(1);
    const int tid = (int)get_local_id(0); // 0..127

    // In immutable cl_commit inject mode, skip unused slots beyond accept_len
    if (is_inject != 0 && kv_imm < 0 && tok >= meta->accept_len) return;

    const int p = ((kv_imm >= 0) ? kv_imm : meta->df2_kv_ctx) + tok;

    __local float s_w[4];
    __local float s_x[128];

    const int is_q = (is_inject == 0) && (b < 16);
    const int h    = (is_inject != 0) ? b : (is_q ? b : (b - 16));
    const __global float * row = qkv + (ulong)tok * (ulong)stride;
    const __global float * src = is_q ? (row + (ulong)h * 128UL) : (row + (ulong)k_off + (ulong)h * 128UL);
    const __global float * wn  = is_q ? w_qn : w_kn;

    const float v  = src[tid];
    const float ss = xe2_sg32_sum(v * v);
    if ((tid & 31) == 0) s_w[tid >> 5] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);

    const float inv = rsqrt((s_w[0] + s_w[1] + s_w[2] + s_w[3]) * (1.0f / 128.0f) + eps);
    s_x[tid] = v * inv * wn[tid];
    barrier(CLK_LOCAL_MEM_FENCE);

    const int   pair = tid & 63;
    const float freq = 1.0f / pow(rope_theta, (float)(pair * 2) * (1.0f / 128.0f));
    const float ang  = (float)p * freq; // monotonic logical position for RoPE!
    float cs;
    const float sn  = sincos(ang, &cs);
    const float xa  = s_x[pair];
    const float xb  = s_x[pair + 64];
    const float val = (tid < 64) ? (xa * cs - xb * sn) : (xa * sn + xb * cs);

    if (is_q) {
        q_out[(((ulong)tok * 16UL + (ulong)h) * 128UL) + (ulong)tid] = val;
    } else if (is_inject == 0 && draft_k != 0 && draft_v != 0) {
        // Ephemeral draft K/V in scratch -> zero history clobber at ctx >= 2041!
        const ulong dslot = ((ulong)tok * 2UL + (ulong)h) * 128UL + (ulong)tid;
        draft_k[dslot] = convert_half(val);
        draft_v[dslot] = convert_half(row[v_off + h * 128 + tid]);
    } else {
        // Mandatory circular SWA-2048 ring buffer indexing: slot = p & 2047!
        const int   ring_p = p & 2047;
        const ulong slot   = ((ulong)ring_p * 2UL + (ulong)h) * 128UL + (ulong)tid;
        k_cache[slot] = convert_half(val);
        v_cache[slot] = convert_half(row[v_off + h * 128 + tid]);
    }
}

// ============================================================================
// 7. Zero-SLM / Zero-Barrier SIMD32 Online-Softmax DFlash2 GQA Attention
//    16 Q / 2 KV, head_dim=128 (4 elems/lane -> uint2 = 256 B = 1 exact Xe2 L2 line!)
//    Mandatory circular SWA-2048 ring indexing (`kp & 2047`) + causal window guard
//    `kp_start = max(0, q_pos - 2047)` (#184/#185/#189) + ephemeral draft_k/v support.
//    Groups: (4, B, 1), Local: (128, 1, 1) [4 x SIMD32]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(32)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void xe2_df2_gqa_attn(
        const __global float       * restrict q_in,    // [B, 16, 128]
        const __global half        * restrict k_cache, // [2048, 2, 128] circular SWA ring
        const __global half        * restrict v_cache, // [2048, 2, 128] circular SWA ring
        const __global half        * restrict draft_k, // [8, 2, 128] optional ephemeral draft K
        const __global half        * restrict draft_v, // [8, 2, 128] optional ephemeral draft V
        const __global Xe2StepMeta * restrict meta,
        __global float             * restrict out,     // [B, 2048]
        int B,
        int swa,                                       // 2048
        int causal) {
    const int sg   = (int)get_sub_group_id();       // 0..3
    const int lane = (int)get_sub_group_local_id(); // 0..31 (4 elems/lane)
    const int qh   = (int)get_group_id(0) * 4 + sg; // 0..15
    const int tok  = (int)get_group_id(1);          // 0..B-1
    const int kvh  = qh >> 3;                       // 0 or 1

    const int kv_ctx = meta->df2_kv_ctx;
    const float4 qv = ((const __global float4 *)(q_in + (((ulong)tok * 16UL + (ulong)qh) * 128UL)))[lane];
    const float scale = 0.0883883476f; // 1 / sqrt(128)

    const int q_pos    = kv_ctx + tok;
    const int eff_swa  = (swa > 0 && swa <= 2048) ? swa : 2048;
    const int kp_start = (q_pos >= eff_swa) ? (q_pos - eff_swa + 1) : 0; // max(0, q_pos - 2047)
    const int kp_end   = (causal != 0) ? (kv_ctx + tok + 1) : (kv_ctx + B);

    const __global uint2 * k_u2 = (const __global uint2 *)k_cache;
    const __global uint2 * v_u2 = (const __global uint2 *)v_cache;

    float  m_max = -1e30f;
    float  l_sum = 0.0f;
    float4 o_acc = (float4)(0.0f);

    // Loop 1: Committed historical prefix [kp_start .. min(kp_end, kv_ctx)) via circular ring `kp & 2047`
    const int hist_end = (kp_end < kv_ctx) ? kp_end : kv_ctx;
    __attribute__((opencl_unroll_hint(1)))
    for (int kp = kp_start; kp < hist_end; ++kp) {
        const ulong slot = ((ulong)(kp & 2047) * 2UL + (ulong)kvh) * 32UL + (ulong)lane;
        const uint2  kv  = k_u2[slot];
        const float2 kf0 = convert_float2(as_half2(kv.x));
        const float2 kf1 = convert_float2(as_half2(kv.y));
        float dot = qv.x * kf0.x;
        dot = fma(qv.y, kf0.y, dot);
        dot = fma(qv.z, kf1.x, dot);
        dot = fma(qv.w, kf1.y, dot);
        const float sc = xe2_sg32_sum(dot) * scale;

        const float m_new = fmax(m_max, sc);
        const float alpha = exp(m_max - m_new);
        const float p     = exp(sc - m_new);
        const uint2  vv   = v_u2[slot];
        const float2 vf0  = convert_float2(as_half2(vv.x));
        const float2 vf1  = convert_float2(as_half2(vv.y));
        o_acc.x = fma(p, vf0.x, o_acc.x * alpha);
        o_acc.y = fma(p, vf0.y, o_acc.y * alpha);
        o_acc.z = fma(p, vf1.x, o_acc.z * alpha);
        o_acc.w = fma(p, vf1.y, o_acc.w * alpha);
        l_sum   = fma(l_sum, alpha, p);
        m_max   = m_new;
    }

    // Loop 2: Active draft block tokens [max(kp_start, kv_ctx) .. kp_end)
    const int d_start = (kp_start > kv_ctx) ? kp_start : kv_ctx;
    const int use_scratch = (draft_k != 0 && draft_v != 0);
    const __global uint2 * dk_u2 = (const __global uint2 *)draft_k;
    const __global uint2 * dv_u2 = (const __global uint2 *)draft_v;

    __attribute__((opencl_unroll_hint(1)))
    for (int kp = d_start; kp < kp_end; ++kp) {
        const ulong dslot = use_scratch
            ? (((ulong)(kp - kv_ctx) * 2UL + (ulong)kvh) * 32UL + (ulong)lane)
            : (((ulong)(kp & 2047)   * 2UL + (ulong)kvh) * 32UL + (ulong)lane);
        const uint2  kv  = use_scratch ? dk_u2[dslot] : k_u2[dslot];
        const float2 kf0 = convert_float2(as_half2(kv.x));
        const float2 kf1 = convert_float2(as_half2(kv.y));
        float dot = qv.x * kf0.x;
        dot = fma(qv.y, kf0.y, dot);
        dot = fma(qv.z, kf1.x, dot);
        dot = fma(qv.w, kf1.y, dot);
        const float sc = xe2_sg32_sum(dot) * scale;

        const float m_new = fmax(m_max, sc);
        const float alpha = exp(m_max - m_new);
        const float p     = exp(sc - m_new);
        const uint2  vv   = use_scratch ? dv_u2[dslot] : v_u2[dslot];
        const float2 vf0  = convert_float2(as_half2(vv.x));
        const float2 vf1  = convert_float2(as_half2(vv.y));
        o_acc.x = fma(p, vf0.x, o_acc.x * alpha);
        o_acc.y = fma(p, vf0.y, o_acc.y * alpha);
        o_acc.z = fma(p, vf1.x, o_acc.z * alpha);
        o_acc.w = fma(p, vf1.y, o_acc.w * alpha);
        l_sum   = fma(l_sum, alpha, p);
        m_max   = m_new;
    }

    const float inv_l = 1.0f / fmax(l_sum, 1e-30f);
    ((__global float4 *)(out + (ulong)tok * 2048UL + (ulong)qh * 128UL))[lane] =
        (float4)(o_acc.x * inv_l, o_acc.y * inv_l, o_acc.z * inv_l, o_acc.w * inv_l);
}

// ============================================================================
// 8. Fused SwiGLU over Fused gate_up [B, 12288] -> Unified X_q8 + X_ds (Q4_0 / W4A8)
//    Groups: (12, B_run, 1), Local: (256, 1, 1) [16 x SIMD16 = 512 cols/WG -> 6144 cols]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xe2_df2_swiglu_fused_quant_g32(
        const __global float * restrict gate_up, // [B_run, 12288] (0..6143=gate, 6144..12287=up)
        __global ushort      * restrict X_q8,    // [B_run, 192, 16]
        __global float2      * restrict X_ds) {  // [B_run, 192]
    const int sg   = (int)get_sub_group_id();        // 0..15
    const int lane = (int)get_sub_group_local_id();  // 0..15
    const int g    = (int)get_group_id(0) * 16 + sg; // 0..191
    const int col0 = g * 32 + lane * 2;
    const int col1 = col0 + 1;
    const int tok  = (int)get_group_id(1);

    const __global float * row = gate_up + (ulong)tok * 12288UL;
    const float v0 = xe2_silu(row[col0]) * row[6144 + col0];
    const float v1 = xe2_silu(row[col1]) * row[6144 + col1];
    xe2_sg16_quant_g32(v0, v1, X_q8, X_ds, (ulong)tok * 192UL + (ulong)g, lane);
}

// ============================================================================
// 9. Fused SwiGLU over Fused gate_up [B, 12288] -> Unified X_q8 + X_sc (Q8_0 / BF16 -> W8A8)
//    Groups: (12, B_run, 1), Local: (256, 1, 1) [16 x SIMD16]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xe2_df2_swiglu_fused_quant_i8_g32(
        const __global float * restrict gate_up, // [B_run, 12288]
        __global ushort      * restrict X_q8,    // [B_run, 192, 16]
        __global float       * restrict X_sc) {  // [B_run, 192]
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int g    = (int)get_group_id(0) * 16 + sg;
    const int col0 = g * 32 + lane * 2;
    const int col1 = col0 + 1;
    const int tok  = (int)get_group_id(1);

    const __global float * row = gate_up + (ulong)tok * 12288UL;
    const float v0 = xe2_silu(row[col0]) * row[6144 + col0];
    const float v1 = xe2_silu(row[col1]) * row[6144 + col1];
    xe2_sg16_quant_i8_g32(v0, v1, X_q8, X_sc, (ulong)tok * 192UL + (ulong)g, lane);
}

// ============================================================================
// 10. Zero-Scratch 2-Stage Parallel GPU Top-16 Stage 1 (4 pure scalar reg pairs!)
//     Groups: (16, A, 1), Local: (256, 1, 1) [8 x SIMD32]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(32)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xe2_df2_topk16_stage1(
        const __global float       * restrict logits,    // [A, V]
        __global int               * restrict part_ids,  // [A, 16, 16]
        __global float             * restrict part_vals, // [A, 16, 16]
        const __global Xe2StepMeta * restrict meta,
        int V_imm) { // >0 explicit vocab size, <=0 reads meta->draft_vocab
    const int chunk = (int)get_group_id(0);          // 0..15
    const int tok   = (int)get_group_id(1);          // 0..A-1
    const int tid   = (int)get_local_id(0);          // 0..255
    const int sg    = (int)get_sub_group_id();       // 0..7
    const int lane  = (int)get_sub_group_local_id(); // 0..31

    __local float s_mv[8];
    __local int   s_mi[8];
    __local int   s_best_i;

    const int V     = (V_imm > 0) ? V_imm : meta->draft_vocab;
    const int c_len = (V + 15) / 16;
    const int i0    = chunk * c_len;
    const int i1    = (i0 + c_len < V) ? (i0 + c_len) : V;

    // Pure scalar 4-element sorted register heap -> 0 B private scratch!
    float v0 = -1e30f, v1 = -1e30f, v2 = -1e30f, v3 = -1e30f;
    int   k0 = -1,     k1 = -1,     k2 = -1,     k3 = -1;

    const __global float * row = logits + (ulong)tok * (ulong)V;
    __attribute__((opencl_unroll_hint(1)))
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

    const ulong out_off = ((ulong)tok * 16UL + (ulong)chunk) * 16UL;
    __attribute__((opencl_unroll_hint(1)))
    for (int k = 0; k < 16; ++k) {
        float bv = v0;
        int   bi = (k0 >= 0) ? k0 : 0x7FFFFFFF;
        #pragma unroll
        for (uint off = 16u; off > 0u; off >>= 1) {
            const float ov = intel_sub_group_shuffle_xor(bv, off);
            const int   oi = intel_sub_group_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_mv[sg] = bv; s_mi[sg] = bi; }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tid == 0) {
            float fv = s_mv[0];
            int   fi = s_mi[0];
            for (int w = 1; w < 8; ++w) {
                if (s_mv[w] > fv || (s_mv[w] == fv && s_mi[w] < fi)) {
                    fv = s_mv[w];
                    fi = s_mi[w];
                }
            }
            s_best_i = fi;
            part_ids[out_off + (ulong)k]  = fi;
            part_vals[out_off + (ulong)k] = fv;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (k0 == s_best_i) {
            v0 = v1; k0 = k1;
            v1 = v2; k1 = k2;
            v2 = v3; k2 = k3;
            v3 = -1e30f; k3 = -1;
        }
    }
}

// ============================================================================
// 11. Deterministic GPU Top-16 Stage 2 Merge (256 -> 16 per depth slot)
//     Groups: (A, 1, 1), Local: (256, 1, 1) [8 x SIMD32]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(32)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xe2_df2_topk16_merge(
        const __global int   * restrict part_ids,  // [A, 256]
        const __global float * restrict part_vals, // [A, 256]
        __global int         * restrict out_ids,   // [A, 16]
        __global float       * restrict out_vals) { // [A, 16]
    const int tok  = (int)get_group_id(0);
    const int tid  = (int)get_local_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();

    __local float s_mv[8];
    __local int   s_mi[8];
    __local int   s_best_id;

    float v  = part_vals[(ulong)tok * 256UL + (ulong)tid];
    int   id = part_ids[(ulong)tok * 256UL + (ulong)tid];

    __attribute__((opencl_unroll_hint(1)))
    for (int k = 0; k < 16; ++k) {
        float bv = v;
        int   bi = id;
        #pragma unroll
        for (uint off = 16u; off > 0u; off >>= 1) {
            const float ov = intel_sub_group_shuffle_xor(bv, off);
            const int   oi = intel_sub_group_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_mv[sg] = bv; s_mi[sg] = bi; }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tid == 0) {
            float fv = s_mv[0];
            int   fi = s_mi[0];
            for (int w = 1; w < 8; ++w) {
                if (s_mv[w] > fv || (s_mv[w] == fv && s_mi[w] < fi)) {
                    fv = s_mv[w];
                    fi = s_mi[w];
                }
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
// 12. Gather Accepted Target Tap Feature Rows [n_acc, 10240] (immutable cl_commit safe!)
//     Groups: (40, max_acc, 1), Local: (256, 1, 1) -> 40 * 256 = 10240 cols
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xe2_df2_gather_tap_rows(
        const __global float       * restrict tap_src, // [N, 10240]
        __global float             * restrict tap_dst, // [n_acc, 10240]
        const __global Xe2StepMeta * restrict meta) {
    const int k = (int)get_group_id(1);
    if (k >= meta->accept_len) return;

    const int col = (int)get_group_id(0) * 256 + (int)get_local_id(0);
    const int src = meta->accept_path[k];
    tap_dst[(ulong)k * 10240UL + (ulong)col] = tap_src[(ulong)src * 10240UL + (ulong)col];
}
