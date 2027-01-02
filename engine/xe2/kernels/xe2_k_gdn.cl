// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-Xe2 -- Gated DeltaNet (30L Linear Attention) OpenCL C 3.0 Kernels for Intel Xe2-LPG (Arc 140V)
// Build flags: -cl-std=CL3.0 -cl-mad-enable (STRICTLY NO -cl-fast-relaxed-math!)
// Targets: mod_128grf (8 HW threads/XVE), 0 B spill, 0 B private memory, 100% deterministic.
//
// Kernels (8 logical, 9 entry points):
//   0. xe2_gdn_ba_splitk_reduce   : Fused Split-K gdn_ba reduce + beta=sigmoid + g_val=exp(softplus*a)
//   1. xe2_gdn_conv_silu          : Sequential conv1d (K=4, 64x128) + SiLU + fused Q/K L2-norm
//   2. xe2_gdn_recurrence         : Zero-barrier, 0-SLM sequential 32-V-head GDN recurrence
//   3. xe2_gdn_norm_gated         : 1.0-centered RMSNorm (NO +1 fold!) * sigmoid(z)
//   4. xe2_gdn_conv_silu_tree     : Non-mutating tree conv1d + SiLU + fused Q/K L2-norm + raw qkv save
//   5a. xe2_gdn_recurrence_tree_s1: Zero-barrier Heavy-Light DFS tree GDN (N<=6, 4 KiB SLM)
//   5b. xe2_gdn_recurrence_tree_s2: Zero-barrier Heavy-Light DFS tree GDN (N=7..8, 8 KiB SLM, 6 WGs/core)
//   6. xe2_gdn_conv_commit_all30  : Batched single-launch commit for all 30 GDN conv1d states
//   7. xe2_gdn_rec_commit_all30   : Zero-barrier, 0-SLM batched commit for all 30 GDN SSM states

#ifndef XE2_CL_COMMON_H
#define XE2_CL_COMMON_H

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// Shared 512-byte (2 x 256B Xe2 L2 cacheline) pinned USM Host step metadata.
// Must match C++ Xe2StepMeta in src/quma_xe2_types.h byte-for-byte.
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

// Deterministic XOR-butterfly subgroup reductions (exact binary tree order -> bit-exact parity)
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

// Aligned 8-lane segment reduction inside SIMD16 or SIMD32 (lanes 0..7, 8..15, 16..23, 24..31)
static inline __attribute__((unused)) float xe2_lane8_sum(float x) {
    x += intel_sub_group_shuffle_xor(x, 4u);
    x += intel_sub_group_shuffle_xor(x, 2u);
    x += intel_sub_group_shuffle_xor(x, 1u);
    return x;
}

// Zero-SLM, zero-shuffle SIMD16 unified sequential INT8 G32 activation quantizer (#185):
//   Each lane l in [0..15] owns 2 consecutive elements [g*32 + 2*l, g*32 + 2*l + 1],
//   writes sequential int8 bytes into X_q8[dst_g * 16 + l] (as ushort),
//   and lane 0 writes X_ds[dst_g] = (dx, dx * qsum) (Dense W4A8 uses .x,.y; DF2 W8A8 uses .x).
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

    const ushort pk = (ushort)((uchar)(char)q0) | ((ushort)((uchar)(char)q1) << 8);
    X_q8[dst_g * 16UL + (ulong)lane] = pk;
    if (lane == 0) {
        X_ds[dst_g] = (float2)(dx, 0.0f);
    }
}

static inline __attribute__((unused)) void xe2_sg16_quant_g32_opt(
        float v0,
        float v1,
        __global ushort * restrict X_q8,
        __global float2 * restrict X_ds,
        int tok,
        int g_in_tok,
        int K_g,
        int sc_t_stride,
        int lane) {
    const float am  = xe2_sg16_max(fmax(fabs(v0), fabs(v1)));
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
            ((__global float *)X_ds)[(ulong)g_in_tok * (ulong)sc_t_stride + (ulong)tok] = dx;
        } else {
            X_ds[dst_g] = (float2)(dx, 0.0f);
        }
    }
}

// Pure INT8 scale-only variant (skips qsum reduction for DFlash2 W8A8_G32)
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
// 0. Fused Split-K GDN BA Reduce + Beta/Decay Activation (P4-3)
//    Groups: (1, N, 1), Local: (64, 1, 1) -> 0 SLM, eliminates 512x redundant exp/sigmoid!
//    Writes ready-to-use ba_out[tok, 0..31] = beta, ba_out[tok, 32..63] = g_val.
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_gdn_ba_splitk_reduce(
        const __global float * restrict ba_part,  // [SK, N, 64]
        const __global float * restrict gdn_a,    // [32] (-exp(A_log))
        const __global float * restrict dt_bias,  // [32]
        __global float       * restrict ba_out,   // [N, 64] (beta[0..31], g_val[32..63])
        int N,
        int SK) {
    const int lane = (int)get_local_id(0); // 0..63
    const int tok  = (int)get_group_id(1); // 0..N-1
    if (tok >= N) return;

    float s = 0.0f;
    for (int sk = 0; sk < SK; ++sk) {
        s += ba_part[((ulong)sk * (ulong)N + (ulong)tok) * 64UL + (ulong)lane];
    }
    float out_v;
    if (lane < 32) {
        out_v = xe2_sigmoid(s);
    } else {
        const int vh = lane - 32;
        out_v = exp(xe2_softplus(s + dt_bias[vh]) * gdn_a[vh]);
    }
    ba_out[(ulong)tok * 64UL + (ulong)lane] = out_v;
}

// ============================================================================
// 1. Sequential Causal Depthwise Conv1D (K=4, 8192 ch) + SiLU + Fused Q/K L2-Norm
//    Groups: (64, 1, 1), Local: (128, 1, 1) [1 WG = 1 exact 128-ch head; 32 B SLM]
//    Heads 0..15 (Q) & 16..31 (K): WG-uniform fused L2-norm before storing conv_out.
//    Heads 32..63 (V): 0 barriers, pure SiLU store.
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void xe2_gdn_conv_silu(
        const __global float * restrict qkvz,       // [N, 12288] (0..8191 = qkv, 8192..12287 = z)
        const __global float * restrict conv_w,     // [8192, 4]
        __global float       * restrict conv_state, // [3, 8192] (oldest=0..newest=2)
        __global float       * restrict conv_out,   // [N, 8192] (SiLU + Q/K L2-norm applied)
        int N,
        int commit_state,
        float eps) {
    const int head = (int)get_group_id(0); // 0..15=Q, 16..31=K, 32..63=V
    const int tid  = (int)get_local_id(0); // 0..127
    const int ch   = head * 128 + tid;     // 0..8191

    __local float s_n[8]; // 32 B SLM (WG-uniform head < 32 only)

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
        const float y = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
        float sv = xe2_silu(y);
        if (head < 32) {
            const float sq = xe2_sg16_sum(sv * sv);
            if ((tid & 15) == 0) s_n[tid >> 4] = sq;
            barrier(CLK_LOCAL_MEM_FENCE);
            const float ss = ((s_n[0] + s_n[1]) + (s_n[2] + s_n[3])) +
                             ((s_n[4] + s_n[5]) + (s_n[6] + s_n[7]));
            sv *= rsqrt(ss + 128.0f * eps);
            if (t + 1 < N) barrier(CLK_LOCAL_MEM_FENCE);
        }
        conv_out[(ulong)t * 8192UL + (ulong)ch] = sv;
        h0 = h1;
        h1 = h2;
        h2 = x;
    }

    if (commit_state != 0) {
        conv_state[0UL * 8192UL + (ulong)ch] = h0;
        conv_state[1UL * 8192UL + (ulong)ch] = h1;
        conv_state[2UL * 8192UL + (ulong)ch] = h2;
    }
}

// ============================================================================
// 2. Zero-Barrier, Zero-SLM Sequential GDN Recurrence (P4-3)
//    Groups: (32, 16, 1), Local: (64, 1, 1) [4 x SIMD16, 8 cols/WG, 8 lanes/col, 16 rows/lane]
//    Reads pre-L2-normalized Q/K via L1-cached float4 & pre-activated beta/g_val!
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_gdn_recurrence(
        const __global float * restrict conv_out, // [N, 8192]: normQ[0..2047], normK[2048..4095], V[4096..8191]
        const __global float * restrict ba,       // [N, 64]: beta[0..31], g_val[32..63]
        __global float       * restrict state,    // [32, 128, 128]
        __global float       * restrict out,      // [N, 4096]
        int N,
        int commit_state) {
    const int vh    = (int)get_group_id(0);        // 0..31
    const int kh    = vh >> 1;                     // 0..15
    const int tid   = (int)get_local_id(0);        // 0..63
    const int col   = (int)get_group_id(1) * 8 + (tid >> 3); // 0..127
    const int lane8 = tid & 7;                     // 0..7 (owns rows r*32 + lane8*4 + 0..3)

    float4 s0, s1, s2, s3;
    {
        const __global float4 * sp4_ld = (const __global float4 *)(
            state + (((ulong)vh * 128UL + (ulong)col) * 128UL));
        s0 = sp4_ld[0 * 8 + lane8];
        s1 = sp4_ld[1 * 8 + lane8];
        s2 = sp4_ld[2 * 8 + lane8];
        s3 = sp4_ld[3 * 8 + lane8];
    }

    const float out_scale = 0.0883883476f; // 1.0f / sqrt(128.0f)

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
        kv += s0.x * kk0.x + s0.y * kk0.y + s0.z * kk0.z + s0.w * kk0.w;
        kv += s1.x * kk1.x + s1.y * kk1.y + s1.z * kk1.z + s1.w * kk1.w;
        kv += s2.x * kk2.x + s2.y * kk2.y + s2.z * kk2.z + s2.w * kk2.w;
        kv += s3.x * kk3.x + s3.y * kk3.y + s3.z * kk3.z + s3.w * kk3.w;
        kv = xe2_lane8_sum(kv);

        const float delta = (v_col - g_val * kv) * beta;

        float att = 0.0f;
        {
            const float4 qq = q4[0 * 8 + lane8];
            s0 = g_val * s0 + kk0 * delta;
            att += s0.x * qq.x + s0.y * qq.y + s0.z * qq.z + s0.w * qq.w;
        }
        {
            const float4 qq = q4[1 * 8 + lane8];
            s1 = g_val * s1 + kk1 * delta;
            att += s1.x * qq.x + s1.y * qq.y + s1.z * qq.z + s1.w * qq.w;
        }
        {
            const float4 qq = q4[2 * 8 + lane8];
            s2 = g_val * s2 + kk2 * delta;
            att += s2.x * qq.x + s2.y * qq.y + s2.z * qq.z + s2.w * qq.w;
        }
        {
            const float4 qq = q4[3 * 8 + lane8];
            s3 = g_val * s3 + kk3 * delta;
            att += s3.x * qq.x + s3.y * qq.y + s3.z * qq.z + s3.w * qq.w;
        }
        att = xe2_lane8_sum(att);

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
// 3. Fused GDN Gated RMSNorm (ssm_norm is 1.0-centered: DO NOT +1 fold!)
//    Groups: (32, N, 1), Local: (128, 1, 1) [4 x SIMD32]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(32)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void xe2_gdn_norm_gated(
        const __global float * restrict o_in,     // [N, 4096]
        const __global float * restrict qkvz,     // [N, 12288] (z starts at col 8192)
        const __global float * restrict ssm_norm, // [128] (1.0-centered)
        __global float       * restrict dst,      // [N, 4096]
        float eps) {
    const int h   = (int)get_group_id(0); // 0..31
    const int tok = (int)get_group_id(1); // 0..N-1
    const int tid = (int)get_local_id(0); // 0..127

    __local float s_w[4];
    const ulong idx = (ulong)tok * 4096UL + (ulong)h * 128UL + (ulong)tid;
    const float v   = o_in[idx];
    const float ss  = xe2_sg32_sum(v * v);
    if ((tid & 31) == 0) s_w[tid >> 5] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);

    const float inv = rsqrt((s_w[0] + s_w[1] + s_w[2] + s_w[3]) * (1.0f / 128.0f) + eps);
    const float z   = qkvz[(ulong)tok * 12288UL + 8192UL + (ulong)h * 128UL + (ulong)tid];
    dst[idx] = (v * inv * ssm_norm[tid]) * xe2_sigmoid(z);
}

// ============================================================================
// 3B. Fused GDN Gated RMSNorm (1.0-centered, NO +1 fold!) + Unified G32 Quant (P4-4)
//     Groups: (32, N, 1), Local: (64, 1, 1) [4 x SIMD16 = 4 exact G32 groups/head, 16 B SLM]
//     Eliminates 30 quant_x_i8_g32 launches + d_attn_o [N, 4096] FP32 roundtrip!
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_gdn_norm_gated_quant_g32(
        const __global float * restrict o_in,     // [N, 4096]
        const __global float * restrict qkvz,     // [N, 12288] (z starts at col 8192)
        const __global float * restrict ssm_norm, // [128] (1.0-centered, NO +1 fold!)
        __global ushort      * restrict X_q8,     // [N, 128, 16]
        __global float2      * restrict X_ds,     // [N, 128] float2 or [128, N] float
        float eps,
        int sc_t_stride) {
    const int h    = (int)get_group_id(0);          // 0..31
    const int tok  = (int)get_group_id(1);          // 0..N-1
    const int sg   = (int)get_sub_group_id();       // 0..3 (4 G32 groups/head)
    const int lane = (int)get_sub_group_local_id(); // 0..15

    __local float s_w[4];
    const int c0 = sg * 32 + lane * 2;
    const int c1 = c0 + 1;
    const ulong ob = (ulong)tok * 4096UL + (ulong)h * 128UL;
    const float v0 = o_in[ob + (ulong)c0];
    const float v1 = o_in[ob + (ulong)c1];
    const float ss = xe2_sg16_sum(v0 * v0 + v1 * v1);
    if (lane == 0) s_w[sg] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);

    const float inv  = rsqrt(((s_w[0] + s_w[1]) + (s_w[2] + s_w[3])) * (1.0f / 128.0f) + eps);
    const ulong zb   = (ulong)tok * 12288UL + 8192UL + (ulong)h * 128UL;
    const float out0 = (v0 * inv * ssm_norm[c0]) * xe2_sigmoid(qkvz[zb + (ulong)c0]);
    const float out1 = (v1 * inv * ssm_norm[c1]) * xe2_sigmoid(qkvz[zb + (ulong)c1]);
    xe2_sg16_quant_g32_opt(out0, out1, X_q8, X_ds, tok, h * 4 + sg, 128, sc_t_stride, lane);
}

// ============================================================================
// 4. Tree-Aware Non-Mutating GDN Conv1D + SiLU + Fused Q/K L2-Norm + Save Raw QKV
//    Groups: (64, 1, 1), Local: (128, 1, 1) [1 WG = 1 exact 128-ch head; 32 B SLM]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void xe2_gdn_conv_silu_tree(
        const __global float       * restrict qkvz,       // [N, 12288]
        const __global float       * restrict conv_w,     // [8192, 4]
        const __global float       * restrict conv_state, // [3, 8192] (read-only!)
        __global float             * restrict conv_out,   // [N, 8192] (SiLU + Q/K L2-norm applied)
        __global float             * restrict qkv_save,   // [N, 8192] (raw pre-conv qkv saved)
        const __global Xe2StepMeta * restrict meta,
        int N,
        float eps) {
    const int head = (int)get_group_id(0); // 0..15=Q, 16..31=K, 32..63=V
    const int tid  = (int)get_local_id(0); // 0..127
    const int ch   = head * 128 + tid;     // 0..8191

    __local float s_n[8]; // 32 B SLM (WG-uniform head < 32 only)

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
        if (p1 < 0) {
            tm1 = h2;
            tm2 = h1;
            tm3 = h0;
        } else if (p2 < 0) {
            tm1 = qkvz[(ulong)p1 * 12288UL + (ulong)ch];
            tm2 = h2;
            tm3 = h1;
        } else if (p3 < 0) {
            tm1 = qkvz[(ulong)p1 * 12288UL + (ulong)ch];
            tm2 = qkvz[(ulong)p2 * 12288UL + (ulong)ch];
            tm3 = h2;
        } else {
            tm1 = qkvz[(ulong)p1 * 12288UL + (ulong)ch];
            tm2 = qkvz[(ulong)p2 * 12288UL + (ulong)ch];
            tm3 = qkvz[(ulong)p3 * 12288UL + (ulong)ch];
        }
        const float y = w0 * tm3 + w1 * tm2 + w2 * tm1 + w3 * x0;
        float sv = xe2_silu(y);
        if (head < 32) {
            const float sq = xe2_sg16_sum(sv * sv);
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
// 5a / 5b. Zero-Barrier Tree-Aware Heavy-Light DFS GDN Recurrence (P4-3)
//          s1: MAX_SLOTS=1 (N<=6 -> 4096 B SLM -> 12 WGs/core!)
//          s2: MAX_SLOTS=2 (N=7..8 -> 8192 B SLM -> 6 WGs/core vs 5 before!)
//          Groups: (32, 16, 1), Local: (64, 1, 1) [0 barriers, exact bit-parity w/ seq!]
// ============================================================================
#define XE2_DEFINE_GDN_RECURRENCE_TREE(KNAME, MAX_SLOTS)                                      \
__attribute__((intel_reqd_sub_group_size(16)))                                                \
__attribute__((reqd_work_group_size(64, 1, 1)))                                               \
__kernel void KNAME(                                                                          \
        const __global float       * restrict conv_out,                                       \
        const __global float       * restrict ba,                                             \
        const __global float       * restrict state,                                          \
        __global float             * restrict out,                                            \
        const __global Xe2StepMeta * restrict meta) {                                         \
    const int vh    = (int)get_group_id(0);                                                   \
    const int kh    = vh >> 1;                                                                \
    const int tid   = (int)get_local_id(0);                                                   \
    const int col   = (int)get_group_id(1) * 8 + (tid >> 3);                                  \
    const int lane8 = tid & 7;                                                                \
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
                s_stack[sl][tid][0] = s0;                                                     \
                s_stack[sl][tid][1] = s1;                                                     \
                s_stack[sl][tid][2] = s2;                                                     \
                s_stack[sl][tid][3] = s3;                                                     \
            } else {                                                                          \
                const int sl = (MAX_SLOTS == 1) ? 0 : (-op - 11);                             \
                s0 = s_stack[sl][tid][0];                                                     \
                s1 = s_stack[sl][tid][1];                                                     \
                s2 = s_stack[sl][tid][2];                                                     \
                s3 = s_stack[sl][tid][3];                                                     \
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
        kv += s0.x * kk0.x + s0.y * kk0.y + s0.z * kk0.z + s0.w * kk0.w;                      \
        kv += s1.x * kk1.x + s1.y * kk1.y + s1.z * kk1.z + s1.w * kk1.w;                      \
        kv += s2.x * kk2.x + s2.y * kk2.y + s2.z * kk2.z + s2.w * kk2.w;                      \
        kv += s3.x * kk3.x + s3.y * kk3.y + s3.z * kk3.z + s3.w * kk3.w;                      \
        kv = xe2_lane8_sum(kv);                                                               \
                                                                                              \
        const float delta = (v_col - g_val * kv) * beta;                                      \
                                                                                              \
        float att = 0.0f;                                                                     \
        {                                                                                     \
            const float4 qq = q4[0 * 8 + lane8];                                              \
            s0 = g_val * s0 + kk0 * delta;                                                    \
            att += s0.x * qq.x + s0.y * qq.y + s0.z * qq.z + s0.w * qq.w;                     \
        }                                                                                     \
        {                                                                                     \
            const float4 qq = q4[1 * 8 + lane8];                                              \
            s1 = g_val * s1 + kk1 * delta;                                                    \
            att += s1.x * qq.x + s1.y * qq.y + s1.z * qq.z + s1.w * qq.w;                     \
        }                                                                                     \
        {                                                                                     \
            const float4 qq = q4[2 * 8 + lane8];                                              \
            s2 = g_val * s2 + kk2 * delta;                                                    \
            att += s2.x * qq.x + s2.y * qq.y + s2.z * qq.z + s2.w * qq.w;                     \
        }                                                                                     \
        {                                                                                     \
            const float4 qq = q4[3 * 8 + lane8];                                              \
            s3 = g_val * s3 + kk3 * delta;                                                    \
            att += s3.x * qq.x + s3.y * qq.y + s3.z * qq.z + s3.w * qq.w;                     \
        }                                                                                     \
        att = xe2_lane8_sum(att);                                                             \
                                                                                              \
        if (lane8 == 0) {                                                                     \
            out[(ulong)t * 4096UL + (ulong)vh * 128UL + (ulong)col] = att * out_scale;        \
        }                                                                                     \
    }                                                                                         \
}

XE2_DEFINE_GDN_RECURRENCE_TREE(xe2_gdn_recurrence_tree_s1, 1)
XE2_DEFINE_GDN_RECURRENCE_TREE(xe2_gdn_recurrence_tree_s2, 2)
#undef XE2_DEFINE_GDN_RECURRENCE_TREE

// ============================================================================
// 6. Batched Single-Launch Commit for ALL 30 GDN Conv1D States
//    Groups: (32, 30, 1), Local: (256, 1, 1) -- reads meta->accept_len dynamically!
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xe2_gdn_conv_commit_all30(
        const __global float       * restrict qkv_save_all,   // [30, 8, 8192]
        __global float             * restrict conv_state_all, // [30, 3, 8192]
        const __global Xe2StepMeta * restrict meta) {
    const int ch = (int)get_group_id(0) * 256 + (int)get_local_id(0);
    const int gi = (int)get_group_id(1); // 0..29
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
        h0 = h1;
        h1 = h2;
        h2 = x;
    }

    cstate[0UL * 8192UL + (ulong)ch] = h0;
    cstate[1UL * 8192UL + (ulong)ch] = h1;
    cstate[2UL * 8192UL + (ulong)ch] = h2;
}

// ============================================================================
// 7. Zero-Barrier, Zero-SLM Batched Single-Launch Commit for ALL 30 GDN SSM States (P4-3)
//    Groups: (32, 16, 30), Local: (64, 1, 1) [0 SLM, 0 barriers, exact bit-parity w/ seq & tree!]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_gdn_rec_commit_all30(
        const __global float       * restrict conv_save_all, // [30, 8, 8192] (pre-L2-normed K!)
        const __global float       * restrict ba_save_all,   // [30, 8, 64] (pre-activated beta/g_val!)
        __global float             * restrict ssm_state_all, // [30, 32, 128, 128]
        const __global Xe2StepMeta * restrict meta) {
    const int vh    = (int)get_group_id(0);
    const int kh    = vh >> 1;
    const int gi    = (int)get_group_id(2); // 0..29
    const int tid   = (int)get_local_id(0);
    const int col   = (int)get_group_id(1) * 8 + (tid >> 3);
    const int lane8 = tid & 7;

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
        kv += s0.x * kk0.x + s0.y * kk0.y + s0.z * kk0.z + s0.w * kk0.w;
        kv += s1.x * kk1.x + s1.y * kk1.y + s1.z * kk1.z + s1.w * kk1.w;
        kv += s2.x * kk2.x + s2.y * kk2.y + s2.z * kk2.z + s2.w * kk2.w;
        kv += s3.x * kk3.x + s3.y * kk3.y + s3.z * kk3.z + s3.w * kk3.w;
        kv = xe2_lane8_sum(kv);

        const float delta = (v_col - g_val * kv) * beta;
        s0 = g_val * s0 + kk0 * delta;
        s1 = g_val * s1 + kk1 * delta;
        s2 = g_val * s2 + kk2 * delta;
        s3 = g_val * s3 + kk3 * delta;
    }

    __global float4 * sp4_st = (__global float4 *)(
        ssm_state_all + ((((ulong)gi * 32UL + (ulong)vh) * 128UL + (ulong)col) * 128UL));
    sp4_st[0 * 8 + lane8] = s0;
    sp4_st[1 * 8 + lane8] = s1;
    sp4_st[2 * 8 + lane8] = s2;
    sp4_st[3 * 8 + lane8] = s3;
}
