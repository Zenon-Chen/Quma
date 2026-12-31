// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-Xe2 -- Hyper-Connections, PLE (L=1), SharedExp, Quant, Argmax & Tap OpenCL C 3.0 Kernels
// Build flags: -cl-std=CL3.0 -cl-mad-enable (STRICTLY NO -cl-fast-relaxed-math!)
// Targets: mod_128grf (8 HW threads/XVE), 0 B spill, 0 B private memory, 100% deterministic.
//
// Kernels (14 logical, 16 entry points):
//   1.  xe2_quant_x_i8_g32             : Standalone unified sequential X_q8 + X_ds G32 quantizer (0 SLM, 0 shuffles)
//   2.  xe2_hc_init                    : Broadcast tok_embd [N,2048] -> res_hc [N,4,2048]
//   3.  xe2_hc_norm_quant_g32          : Fused 4-stream grouped RMSNorm + hc_inject partial dot + unified G32 quant
//   4.  xe2_hc_lo_reduce_silu_quant_g32: Fused Split-K reduce + hc_inject finalize + 0.25*SiLU + unified G32 quant
//   5a. xe2_hc_up_pre_gated_nt1        : Fused hc_up [8192,256] W4A8+DPAS (M=1) + sigmoid + 4-stream mean
//   5b. xe2_hc_up_pre_gated_nt4        : Fused hc_up [8192,256] W4A8+DPAS (M=4 zero-padded, NT=1..4)
//   5c. xe2_hc_up_pre_gated_nt8        : Fused hc_up [8192,256] W4A8+DPAS (M=8 zero-padded, NT=5..8)
//   6.  xe2_hc_post_combine            : res_hc += 2*sigmoid(0.25*inj) * block_out
//   7.  xe2_ple_gate_norm              : L1 PLE key/query RMSNorm + sqrt-signed gate + conv RMSNorm
//   8.  xe2_ple_conv_add               : L1 PLE sequential dilated conv1d (K=4, dilation=3, hist=9, scalar regs)
//   9.  xe2_ple_conv_add_tree          : L1 PLE non-mutating tree dilated conv1d (scalar walk, 0 scratch)
//   10. xe2_ple_conv_commit            : L1 PLE conv1d state commit along meta->accept_path
//   11. xe2_shexp_reduce_swiglu_quant_g32: Fused SharedExp Split-K reduce + SwiGLU + unified G32 quant (0 SLM)
//   12. xe2_shexp_gate_add_hc_post     : Fused dot(x,gate_w) -> sigmoid -> moe + g*shexp -> HC post-combine
//   13. xe2_argmax_vocab               : Deterministic tie-broken GPU argmax over [N, V]
//   14. xe2_tap_copy                   : Copy target attn_input [N,2048] -> d_tap_feats [N,5,2048]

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

// Shuffle-reorder helper for G32 quantization when lane l holds (elem[l], elem[16 + l]).
// Maps to sequential (elem[2*l], elem[2*l + 1]) -> 100% bit-exact with xe2_quant_x_i8_g32!
static inline __attribute__((unused)) void xe2_sg16_quant_g32_lohi(
        float lo,
        float hi,
        __global ushort * restrict X_q8,
        __global float2 * restrict X_ds,
        ulong dst_g,
        int lane) {
    const uint src0 = (uint)((lane & 7) * 2);
    const uint src1 = src0 + 1u;
    const float lo0 = intel_sub_group_shuffle(lo, src0);
    const float lo1 = intel_sub_group_shuffle(lo, src1);
    const float hi0 = intel_sub_group_shuffle(hi, src0);
    const float hi1 = intel_sub_group_shuffle(hi, src1);
    const float v0  = (lane < 8) ? lo0 : hi0;
    const float v1  = (lane < 8) ? lo1 : hi1;
    xe2_sg16_quant_g32(v0, v1, X_q8, X_ds, dst_g, lane);
}

// ============================================================================
// 1. Standalone Unified Sequential X_q8 + X_ds Activation Quantizer (G=32, 0 SLM!)
//    Groups: ((K/32 + 15) / 16, N, 1), Local: (256, 1, 1) [16 x SIMD16 = 512 floats/WG]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xe2_quant_x_i8_g32(
        const __global float * restrict X,    // [N, K]
        __global ushort      * restrict X_q8, // [N, K/32, 16] sequential int8 bytes [k=0..31]
        __global float2      * restrict X_ds, // [N, K/32] float2 or [K/32, N] float when sc_t_stride > 0
        int K,
        int sc_t_stride) {
    const int sg   = (int)get_sub_group_id();       // 0..15
    const int lane = (int)get_sub_group_local_id(); // 0..15
    const int g    = (int)get_group_id(0) * 16 + sg;
    const int K_g  = K >> 5;
    if (g >= K_g) return;

    const int   tok  = (int)get_group_id(1);
    const ulong base = (ulong)tok * (ulong)K + (ulong)g * 32UL + (ulong)(lane * 2);
    const float v0   = X[base + 0UL];
    const float v1   = X[base + 1UL];
    xe2_sg16_quant_g32_opt(v0, v1, X_q8, X_ds, tok, g, K_g, sc_t_stride, lane);
}

// ============================================================================
// 2. Hyper-Connection Init: broadcast embd[N, 2048] -> res_hc[N, 4, 2048]
//    Groups: (8, N, 1), Local: (256, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xe2_hc_init(
        const __global float * restrict embd,   // [N, 2048]
        __global float       * restrict res_hc, // [N, 4, 2048]
        int N) {
    const int idx = (int)get_group_id(0) * 256 + (int)get_local_id(0);
    const int tok = (int)get_group_id(1);
    if (idx >= 2048 || tok >= N) return;

    const float v = embd[(ulong)tok * 2048UL + (ulong)idx];
    __global float * dst = res_hc + (ulong)tok * 8192UL;
    dst[0UL * 2048UL + (ulong)idx] = v;
    dst[1UL * 2048UL + (ulong)idx] = v;
    dst[2UL * 2048UL + (ulong)idx] = v;
    dst[3UL * 2048UL + (ulong)idx] = v;
}

// ============================================================================
// 3. Fused HC Grouped RMSNorm (4 x 2048) + Fused HC_INJECT [4, 8192] FP16 Dot
//    + Unified Sequential X_q8/X_ds G32 Quantizer (320 B SLM, 0 private mem!)
//    Groups: (4, N, 1), Local: (256, 1, 1) [16 x SIMD16; 4 groups of 32 per SG]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xe2_hc_norm_quant_g32(
        const __global float * restrict res_hc,   // [N, 4, 2048]
        const __global float * restrict w_norm,   // [4, 2048] (+1 folded)
        const __global half  * restrict w_inj,    // [4, 8192] FP16 (NULL for final head!)
        __global float       * restrict xn,       // [N, 8192]
        __global float       * restrict inj_part, // [N, 4 streams, 4 rows] (NULL for final head!)
        __global ushort      * restrict X_q8,     // [N, 256, 16]
        __global float2      * restrict X_ds,     // [N, 256] float2 or [256, N] float
        float eps,
        int sc_t_stride) {
    const int c    = (int)get_group_id(0);          // 0..3
    const int tok  = (int)get_group_id(1);          // 0..N-1
    const int tid  = (int)get_local_id(0);          // 0..255
    const int sg   = (int)get_sub_group_id();       // 0..15
    const int lane = (int)get_sub_group_local_id(); // 0..15

    __local float s_wsum[16];
    __local float s_inj[4][16];

    const __global float * src = res_hc + ((ulong)tok * 4UL + (ulong)c) * 2048UL;
    const __global float * wn  = w_norm + (ulong)c * 2048UL;
    __global float       * dst = xn     + ((ulong)tok * 4UL + (ulong)c) * 2048UL;

    // 4 consecutive groups of 32 per SIMD16 -> 8 explicit scalar registers (0 private array!)
    const int lg0 = sg * 4 + 0;
    const int lg1 = sg * 4 + 1;
    const int lg2 = sg * 4 + 2;
    const int lg3 = sg * 4 + 3;

    const int p0 = lg0 * 32 + lane * 2;
    const int p1 = lg1 * 32 + lane * 2;
    const int p2 = lg2 * 32 + lane * 2;
    const int p3 = lg3 * 32 + lane * 2;

    const float v0a = src[p0], v0b = src[p0 + 1];
    const float v1a = src[p1], v1b = src[p1 + 1];
    const float v2a = src[p2], v2b = src[p2 + 1];
    const float v3a = src[p3], v3b = src[p3 + 1];

    float ss = (v0a * v0a + v0b * v0b) + (v1a * v1a + v1b * v1b)
             + (v2a * v2a + v2b * v2b) + (v3a * v3a + v3b * v3b);
    ss = xe2_sg16_sum(ss);
    if (lane == 0) s_wsum[sg] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 16; ++w) tot += s_wsum[w];
        s_wsum[0] = rsqrt(tot * (1.0f / 2048.0f) + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = s_wsum[0];

    const float n0a = v0a * inv * wn[p0],     n0b = v0b * inv * wn[p0 + 1];
    const float n1a = v1a * inv * wn[p1],     n1b = v1b * inv * wn[p1 + 1];
    const float n2a = v2a * inv * wn[p2],     n2b = v2b * inv * wn[p2 + 1];
    const float n3a = v3a * inv * wn[p3],     n3b = v3b * inv * wn[p3 + 1];

    dst[p0] = n0a; dst[p0 + 1] = n0b;
    dst[p1] = n1a; dst[p1 + 1] = n1b;
    dst[p2] = n2a; dst[p2 + 1] = n2b;
    dst[p3] = n3a; dst[p3 + 1] = n3b;

    const int g_off = c * 64;
    xe2_sg16_quant_g32_opt(n0a, n0b, X_q8, X_ds, tok, g_off + lg0, 256, sc_t_stride, lane);
    xe2_sg16_quant_g32_opt(n1a, n1b, X_q8, X_ds, tok, g_off + lg1, 256, sc_t_stride, lane);
    xe2_sg16_quant_g32_opt(n2a, n2b, X_q8, X_ds, tok, g_off + lg2, 256, sc_t_stride, lane);
    xe2_sg16_quant_g32_opt(n3a, n3b, X_q8, X_ds, tok, g_off + lg3, 256, sc_t_stride, lane);

    if (w_inj != 0) {
        const ulong cb = (ulong)c * 2048UL;
        const ulong wi0 = cb + (ulong)p0;
        const ulong wi1 = cb + (ulong)p1;
        const ulong wi2 = cb + (ulong)p2;
        const ulong wi3 = cb + (ulong)p3;

        float i0 = 0.0f, i1 = 0.0f, i2 = 0.0f, i3 = 0.0f;
        #define XE2_INJ_ACC(ROW, ACC)                                                        \
            ACC += n0a * convert_float(w_inj[(ROW) * 8192UL + wi0])                          \
                 + n0b * convert_float(w_inj[(ROW) * 8192UL + wi0 + 1UL])                    \
                 + n1a * convert_float(w_inj[(ROW) * 8192UL + wi1])                          \
                 + n1b * convert_float(w_inj[(ROW) * 8192UL + wi1 + 1UL])                    \
                 + n2a * convert_float(w_inj[(ROW) * 8192UL + wi2])                          \
                 + n2b * convert_float(w_inj[(ROW) * 8192UL + wi2 + 1UL])                    \
                 + n3a * convert_float(w_inj[(ROW) * 8192UL + wi3])                          \
                 + n3b * convert_float(w_inj[(ROW) * 8192UL + wi3 + 1UL]);
        XE2_INJ_ACC(0UL, i0)
        XE2_INJ_ACC(1UL, i1)
        XE2_INJ_ACC(2UL, i2)
        XE2_INJ_ACC(3UL, i3)
        #undef XE2_INJ_ACC

        i0 = xe2_sg16_sum(i0);
        i1 = xe2_sg16_sum(i1);
        i2 = xe2_sg16_sum(i2);
        i3 = xe2_sg16_sum(i3);
        if (lane == 0) {
            s_inj[0][sg] = i0;
            s_inj[1][sg] = i1;
            s_inj[2][sg] = i2;
            s_inj[3][sg] = i3;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tid < 4) {
            float tot = 0.0f;
            for (int w = 0; w < 16; ++w) tot += s_inj[tid][w];
            inj_part[((ulong)tok * 4UL + (ulong)c) * 4UL + (ulong)tid] = tot;
        }
    }
}

// ============================================================================
// 4. Fused Split-K Reduce for hc_down [SK, N, 256] + 0.25*SiLU + Unified G32 Quant
//    + Final 4-Stream Reduction of Fused HC_INJECT [N, 4] (0 SLM, 0 barriers!)
//    Groups: (1, N, 1), Local: (128, 1, 1) [8 x SIMD16 = 8 groups of 32 = 256 cols]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void xe2_hc_lo_reduce_silu_quant_g32(
        const __global float * restrict Y_part,   // [SK][N][256]
        const __global float * restrict inj_part, // [N][4 streams][4 rows] (NULL for final head)
        __global float       * restrict hc_inj,   // [N][4] (NULL for final head)
        __global ushort      * restrict X_q8,     // [N][8][16]
        __global float2      * restrict X_ds,     // [N][8] float2 or [8][N] float
        int N,
        int SK,
        int sc_t_stride) {
    const int tok  = (int)get_group_id(1);
    const int tid  = (int)get_local_id(0);          // 0..127
    const int sg   = (int)get_sub_group_id();       // 0..7
    const int lane = (int)get_sub_group_local_id(); // 0..15

    if (hc_inj != 0 && tid < 4) {
        const ulong b = (ulong)tok * 16UL + (ulong)tid;
        hc_inj[(ulong)tok * 4UL + (ulong)tid] =
            inj_part[b + 0UL] + inj_part[b + 4UL] + inj_part[b + 8UL] + inj_part[b + 12UL];
    }

    const int col0 = sg * 32 + lane * 2;
    const int col1 = col0 + 1;
    float sum0 = 0.0f, sum1 = 0.0f;
    __attribute__((opencl_unroll_hint(1)))
    for (int sk = 0; sk < SK; ++sk) {
        const ulong base = ((ulong)sk * (ulong)N + (ulong)tok) * 256UL;
        sum0 += Y_part[base + (ulong)col0];
        sum1 += Y_part[base + (ulong)col1];
    }
    const float v0 = xe2_silu(sum0 * 0.25f);
    const float v1 = xe2_silu(sum1 * 0.25f);
    xe2_sg16_quant_g32_opt(v0, v1, X_q8, X_ds, tok, sg, 8, sc_t_stride, lane);
}

// ============================================================================
// 5a / 5b / 5c. Fused 4-Stream-Parallel HC_UP [8192, 256] Native i8_i4 XMX DPAS
//               + Sigmoid Gate + 4-Stream Mean -> mixed [N, 2048]
//    Groups: (128, 1, 1), Local: (64, 1, 1) [4 x SIMD16 = 4 streams st=0..3 -> 512 SGs!]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_hc_up_pre_gated_nt1(
        const __global uint   * restrict W_qs,  // [512][8][4][16] linear i4 SoA
        const __global half   * restrict W_sc,  // [512][8][16] half
        const __global ushort * restrict X_q8,  // [N][8][16]
        const __global float2 * restrict X_ds,  // [N][8]
        const __global float  * restrict xn,    // [N][4][2048]
        __global float        * restrict mixed, // [N][2048]
        int tok_off) {
    __local float s_part[3][16]; // 192 B SLM

    const int st      = (int)get_sub_group_id();       // 0..3
    const int lane    = (int)get_sub_group_local_id(); // 0..15
    const int dblk    = (int)get_group_id(0);          // 0..127
    const int d       = dblk * 16 + lane;              // 0..2047
    const int row_blk = st * 128 + dblk;               // 0..511

    float gate_v = 0.0f;
    __attribute__((opencl_unroll_hint(1)))
    for (int g = 0; g < 8; ++g) {
        const ulong wb = (ulong)row_blk * 8UL + (ulong)g;
        const int4  b  = as_int4(intel_sub_group_block_read4(W_qs + wb * 64UL));
        const float dw = convert_float(W_sc[wb * 16UL + (ulong)lane]);
        const ulong xi = (ulong)tok_off * 8UL + (ulong)g;
        const short a  = as_short(X_q8[xi * 16UL + (ulong)lane]);
        const int s    = intel_sub_group_i8_i4_matrix_mad_k32(a, b, 0);
        gate_v = fma(dw * X_ds[xi].x, (float)s, gate_v);
    }

    const float prod = xn[(ulong)tok_off * 8192UL + (ulong)st * 2048UL + (ulong)d] * xe2_sigmoid(gate_v);
    if (st > 0) s_part[st - 1][lane] = prod;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (st == 0) {
        const float tot = prod + s_part[0][lane] + s_part[1][lane] + s_part[2][lane];
        mixed[(ulong)tok_off * 2048UL + (ulong)d] = tot * 0.25f;
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_hc_up_pre_gated_nt4(
        const __global uint   * restrict W_qs,
        const __global half   * restrict W_sc,
        const __global ushort * restrict X_q8,
        const __global float2 * restrict X_ds,
        const __global float  * restrict xn,
        __global float        * restrict mixed,
        int tok_off,
        int nt) { // active count in 1..4
    __local float s_part[3][4][16]; // 768 B SLM

    const int st      = (int)get_sub_group_id();
    const int lane    = (int)get_sub_group_local_id();
    const int dblk    = (int)get_group_id(0);
    const int d       = dblk * 16 + lane;
    const int row_blk = st * 128 + dblk;

    float4 gate_v = (float4)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (int g = 0; g < 8; ++g) {
        const ulong wb = (ulong)row_blk * 8UL + (ulong)g;
        const int4  b  = as_int4(intel_sub_group_block_read4(W_qs + wb * 64UL));
        const float dw = convert_float(W_sc[wb * 16UL + (ulong)lane]);

        const ulong xi0 = (ulong)(tok_off + 0) * 8UL + (ulong)g;
        const ulong xi1 = (ulong)(tok_off + 1) * 8UL + (ulong)g;
        const ulong xi2 = (ulong)(tok_off + 2) * 8UL + (ulong)g;
        const ulong xi3 = (ulong)(tok_off + 3) * 8UL + (ulong)g;

        const short4 a = (short4)(
            (0 < nt) ? as_short(X_q8[xi0 * 16UL + (ulong)lane]) : (short)0,
            (1 < nt) ? as_short(X_q8[xi1 * 16UL + (ulong)lane]) : (short)0,
            (2 < nt) ? as_short(X_q8[xi2 * 16UL + (ulong)lane]) : (short)0,
            (3 < nt) ? as_short(X_q8[xi3 * 16UL + (ulong)lane]) : (short)0);

        const int4 s = intel_sub_group_i8_i4_matrix_mad_k32(a, b, (int4)(0));
        if (0 < nt) gate_v.s0 = fma(dw * X_ds[xi0].x, (float)s.s0, gate_v.s0);
        if (1 < nt) gate_v.s1 = fma(dw * X_ds[xi1].x, (float)s.s1, gate_v.s1);
        if (2 < nt) gate_v.s2 = fma(dw * X_ds[xi2].x, (float)s.s2, gate_v.s2);
        if (3 < nt) gate_v.s3 = fma(dw * X_ds[xi3].x, (float)s.s3, gate_v.s3);
    }

    float p0 = (0 < nt) ? (xn[(ulong)(tok_off + 0) * 8192UL + (ulong)st * 2048UL + (ulong)d] * xe2_sigmoid(gate_v.s0)) : 0.0f;
    float p1 = (1 < nt) ? (xn[(ulong)(tok_off + 1) * 8192UL + (ulong)st * 2048UL + (ulong)d] * xe2_sigmoid(gate_v.s1)) : 0.0f;
    float p2 = (2 < nt) ? (xn[(ulong)(tok_off + 2) * 8192UL + (ulong)st * 2048UL + (ulong)d] * xe2_sigmoid(gate_v.s2)) : 0.0f;
    float p3 = (3 < nt) ? (xn[(ulong)(tok_off + 3) * 8192UL + (ulong)st * 2048UL + (ulong)d] * xe2_sigmoid(gate_v.s3)) : 0.0f;

    if (st > 0) {
        s_part[st - 1][0][lane] = p0;
        s_part[st - 1][1][lane] = p1;
        s_part[st - 1][2][lane] = p2;
        s_part[st - 1][3][lane] = p3;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (st == 0) {
        if (0 < nt) mixed[(ulong)(tok_off + 0) * 2048UL + (ulong)d] = (p0 + s_part[0][0][lane] + s_part[1][0][lane] + s_part[2][0][lane]) * 0.25f;
        if (1 < nt) mixed[(ulong)(tok_off + 1) * 2048UL + (ulong)d] = (p1 + s_part[0][1][lane] + s_part[1][1][lane] + s_part[2][1][lane]) * 0.25f;
        if (2 < nt) mixed[(ulong)(tok_off + 2) * 2048UL + (ulong)d] = (p2 + s_part[0][2][lane] + s_part[1][2][lane] + s_part[2][2][lane]) * 0.25f;
        if (3 < nt) mixed[(ulong)(tok_off + 3) * 2048UL + (ulong)d] = (p3 + s_part[0][3][lane] + s_part[1][3][lane] + s_part[2][3][lane]) * 0.25f;
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_hc_up_pre_gated_nt8(
        const __global uint   * restrict W_qs,
        const __global half   * restrict W_sc,
        const __global ushort * restrict X_q8,
        const __global float2 * restrict X_ds,
        const __global float  * restrict xn,
        __global float        * restrict mixed,
        int tok_off,
        int nt) { // active count in 5..8
    __local float s_part[3][8][16]; // 1536 B SLM

    const int st      = (int)get_sub_group_id();
    const int lane    = (int)get_sub_group_local_id();
    const int dblk    = (int)get_group_id(0);
    const int d       = dblk * 16 + lane;
    const int row_blk = st * 128 + dblk;

    float8 gate_v = (float8)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (int g = 0; g < 8; ++g) {
        const ulong wb = (ulong)row_blk * 8UL + (ulong)g;
        const int4  b  = as_int4(intel_sub_group_block_read4(W_qs + wb * 64UL));
        const float dw = convert_float(W_sc[wb * 16UL + (ulong)lane]);

        const ulong xi0 = (ulong)(tok_off + 0) * 8UL + (ulong)g;
        const ulong xi1 = (ulong)(tok_off + 1) * 8UL + (ulong)g;
        const ulong xi2 = (ulong)(tok_off + 2) * 8UL + (ulong)g;
        const ulong xi3 = (ulong)(tok_off + 3) * 8UL + (ulong)g;
        const ulong xi4 = (ulong)(tok_off + 4) * 8UL + (ulong)g;
        const ulong xi5 = (ulong)(tok_off + 5) * 8UL + (ulong)g;
        const ulong xi6 = (ulong)(tok_off + 6) * 8UL + (ulong)g;
        const ulong xi7 = (ulong)(tok_off + 7) * 8UL + (ulong)g;

        const short8 a = (short8)(
            (0 < nt) ? as_short(X_q8[xi0 * 16UL + (ulong)lane]) : (short)0,
            (1 < nt) ? as_short(X_q8[xi1 * 16UL + (ulong)lane]) : (short)0,
            (2 < nt) ? as_short(X_q8[xi2 * 16UL + (ulong)lane]) : (short)0,
            (3 < nt) ? as_short(X_q8[xi3 * 16UL + (ulong)lane]) : (short)0,
            (4 < nt) ? as_short(X_q8[xi4 * 16UL + (ulong)lane]) : (short)0,
            (5 < nt) ? as_short(X_q8[xi5 * 16UL + (ulong)lane]) : (short)0,
            (6 < nt) ? as_short(X_q8[xi6 * 16UL + (ulong)lane]) : (short)0,
            (7 < nt) ? as_short(X_q8[xi7 * 16UL + (ulong)lane]) : (short)0);

        const int8 s = intel_sub_group_i8_i4_matrix_mad_k32(a, b, (int8)(0));
        if (0 < nt) gate_v.s0 = fma(dw * X_ds[xi0].x, (float)s.s0, gate_v.s0);
        if (1 < nt) gate_v.s1 = fma(dw * X_ds[xi1].x, (float)s.s1, gate_v.s1);
        if (2 < nt) gate_v.s2 = fma(dw * X_ds[xi2].x, (float)s.s2, gate_v.s2);
        if (3 < nt) gate_v.s3 = fma(dw * X_ds[xi3].x, (float)s.s3, gate_v.s3);
        if (4 < nt) gate_v.s4 = fma(dw * X_ds[xi4].x, (float)s.s4, gate_v.s4);
        if (5 < nt) gate_v.s5 = fma(dw * X_ds[xi5].x, (float)s.s5, gate_v.s5);
        if (6 < nt) gate_v.s6 = fma(dw * X_ds[xi6].x, (float)s.s6, gate_v.s6);
        if (7 < nt) gate_v.s7 = fma(dw * X_ds[xi7].x, (float)s.s7, gate_v.s7);
    }

    float p0 = (0 < nt) ? (xn[(ulong)(tok_off + 0) * 8192UL + (ulong)st * 2048UL + (ulong)d] * xe2_sigmoid(gate_v.s0)) : 0.0f;
    float p1 = (1 < nt) ? (xn[(ulong)(tok_off + 1) * 8192UL + (ulong)st * 2048UL + (ulong)d] * xe2_sigmoid(gate_v.s1)) : 0.0f;
    float p2 = (2 < nt) ? (xn[(ulong)(tok_off + 2) * 8192UL + (ulong)st * 2048UL + (ulong)d] * xe2_sigmoid(gate_v.s2)) : 0.0f;
    float p3 = (3 < nt) ? (xn[(ulong)(tok_off + 3) * 8192UL + (ulong)st * 2048UL + (ulong)d] * xe2_sigmoid(gate_v.s3)) : 0.0f;
    float p4 = (4 < nt) ? (xn[(ulong)(tok_off + 4) * 8192UL + (ulong)st * 2048UL + (ulong)d] * xe2_sigmoid(gate_v.s4)) : 0.0f;
    float p5 = (5 < nt) ? (xn[(ulong)(tok_off + 5) * 8192UL + (ulong)st * 2048UL + (ulong)d] * xe2_sigmoid(gate_v.s5)) : 0.0f;
    float p6 = (6 < nt) ? (xn[(ulong)(tok_off + 6) * 8192UL + (ulong)st * 2048UL + (ulong)d] * xe2_sigmoid(gate_v.s6)) : 0.0f;
    float p7 = (7 < nt) ? (xn[(ulong)(tok_off + 7) * 8192UL + (ulong)st * 2048UL + (ulong)d] * xe2_sigmoid(gate_v.s7)) : 0.0f;

    if (st > 0) {
        s_part[st - 1][0][lane] = p0; s_part[st - 1][1][lane] = p1;
        s_part[st - 1][2][lane] = p2; s_part[st - 1][3][lane] = p3;
        s_part[st - 1][4][lane] = p4; s_part[st - 1][5][lane] = p5;
        s_part[st - 1][6][lane] = p6; s_part[st - 1][7][lane] = p7;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (st == 0) {
        if (0 < nt) mixed[(ulong)(tok_off + 0) * 2048UL + (ulong)d] = (p0 + s_part[0][0][lane] + s_part[1][0][lane] + s_part[2][0][lane]) * 0.25f;
        if (1 < nt) mixed[(ulong)(tok_off + 1) * 2048UL + (ulong)d] = (p1 + s_part[0][1][lane] + s_part[1][1][lane] + s_part[2][1][lane]) * 0.25f;
        if (2 < nt) mixed[(ulong)(tok_off + 2) * 2048UL + (ulong)d] = (p2 + s_part[0][2][lane] + s_part[1][2][lane] + s_part[2][2][lane]) * 0.25f;
        if (3 < nt) mixed[(ulong)(tok_off + 3) * 2048UL + (ulong)d] = (p3 + s_part[0][3][lane] + s_part[1][3][lane] + s_part[2][3][lane]) * 0.25f;
        if (4 < nt) mixed[(ulong)(tok_off + 4) * 2048UL + (ulong)d] = (p4 + s_part[0][4][lane] + s_part[1][4][lane] + s_part[2][4][lane]) * 0.25f;
        if (5 < nt) mixed[(ulong)(tok_off + 5) * 2048UL + (ulong)d] = (p5 + s_part[0][5][lane] + s_part[1][5][lane] + s_part[2][5][lane]) * 0.25f;
        if (6 < nt) mixed[(ulong)(tok_off + 6) * 2048UL + (ulong)d] = (p6 + s_part[0][6][lane] + s_part[1][6][lane] + s_part[2][6][lane]) * 0.25f;
        if (7 < nt) mixed[(ulong)(tok_off + 7) * 2048UL + (ulong)d] = (p7 + s_part[0][7][lane] + s_part[1][7][lane] + s_part[2][7][lane]) * 0.25f;
    }
}

// Branch-free compile-time NT == 8 HC_UP [8192, 256] Native i8_i4 + Sigmoid Gate + 4-Stream Mean
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_hc_up_pre_gated_exact8(
        const __global uint   * restrict W_qs,
        const __global half   * restrict W_sc,
        const __global ushort * restrict X_q8,
        const __global float2 * restrict X_ds,
        const __global float  * restrict xn,
        __global float        * restrict mixed,
        int tok_off) {
    __local float s_part[3][8][16]; // 1536 B SLM

    const int st      = (int)get_sub_group_id();
    const int lane    = (int)get_sub_group_local_id();
    const int dblk    = (int)get_group_id(0);
    const int d       = dblk * 16 + lane;
    const int row_blk = st * 128 + dblk;

    float8 gate_v = (float8)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (int g = 0; g < 8; ++g) {
        const ulong wb = (ulong)row_blk * 8UL + (ulong)g;
        const int4  b  = as_int4(intel_sub_group_block_read4(W_qs + wb * 64UL));
        const float dw = convert_float(W_sc[wb * 16UL + (ulong)lane]);

        const ulong xi0 = (ulong)(tok_off + 0) * 8UL + (ulong)g;
        const ulong xi1 = (ulong)(tok_off + 1) * 8UL + (ulong)g;
        const ulong xi2 = (ulong)(tok_off + 2) * 8UL + (ulong)g;
        const ulong xi3 = (ulong)(tok_off + 3) * 8UL + (ulong)g;
        const ulong xi4 = (ulong)(tok_off + 4) * 8UL + (ulong)g;
        const ulong xi5 = (ulong)(tok_off + 5) * 8UL + (ulong)g;
        const ulong xi6 = (ulong)(tok_off + 6) * 8UL + (ulong)g;
        const ulong xi7 = (ulong)(tok_off + 7) * 8UL + (ulong)g;

        const short8 a = (short8)(
            as_short(X_q8[xi0 * 16UL + (ulong)lane]),
            as_short(X_q8[xi1 * 16UL + (ulong)lane]),
            as_short(X_q8[xi2 * 16UL + (ulong)lane]),
            as_short(X_q8[xi3 * 16UL + (ulong)lane]),
            as_short(X_q8[xi4 * 16UL + (ulong)lane]),
            as_short(X_q8[xi5 * 16UL + (ulong)lane]),
            as_short(X_q8[xi6 * 16UL + (ulong)lane]),
            as_short(X_q8[xi7 * 16UL + (ulong)lane]));

        const int8 s = intel_sub_group_i8_i4_matrix_mad_k32(a, b, (int8)(0));
        gate_v.s0 = fma(dw * X_ds[xi0].x, (float)s.s0, gate_v.s0);
        gate_v.s1 = fma(dw * X_ds[xi1].x, (float)s.s1, gate_v.s1);
        gate_v.s2 = fma(dw * X_ds[xi2].x, (float)s.s2, gate_v.s2);
        gate_v.s3 = fma(dw * X_ds[xi3].x, (float)s.s3, gate_v.s3);
        gate_v.s4 = fma(dw * X_ds[xi4].x, (float)s.s4, gate_v.s4);
        gate_v.s5 = fma(dw * X_ds[xi5].x, (float)s.s5, gate_v.s5);
        gate_v.s6 = fma(dw * X_ds[xi6].x, (float)s.s6, gate_v.s6);
        gate_v.s7 = fma(dw * X_ds[xi7].x, (float)s.s7, gate_v.s7);
    }

    const float p0 = xn[(ulong)(tok_off + 0) * 8192UL + (ulong)st * 2048UL + (ulong)d] * xe2_sigmoid(gate_v.s0);
    const float p1 = xn[(ulong)(tok_off + 1) * 8192UL + (ulong)st * 2048UL + (ulong)d] * xe2_sigmoid(gate_v.s1);
    const float p2 = xn[(ulong)(tok_off + 2) * 8192UL + (ulong)st * 2048UL + (ulong)d] * xe2_sigmoid(gate_v.s2);
    const float p3 = xn[(ulong)(tok_off + 3) * 8192UL + (ulong)st * 2048UL + (ulong)d] * xe2_sigmoid(gate_v.s3);
    const float p4 = xn[(ulong)(tok_off + 4) * 8192UL + (ulong)st * 2048UL + (ulong)d] * xe2_sigmoid(gate_v.s4);
    const float p5 = xn[(ulong)(tok_off + 5) * 8192UL + (ulong)st * 2048UL + (ulong)d] * xe2_sigmoid(gate_v.s5);
    const float p6 = xn[(ulong)(tok_off + 6) * 8192UL + (ulong)st * 2048UL + (ulong)d] * xe2_sigmoid(gate_v.s6);
    const float p7 = xn[(ulong)(tok_off + 7) * 8192UL + (ulong)st * 2048UL + (ulong)d] * xe2_sigmoid(gate_v.s7);

    if (st > 0) {
        s_part[st - 1][0][lane] = p0; s_part[st - 1][1][lane] = p1;
        s_part[st - 1][2][lane] = p2; s_part[st - 1][3][lane] = p3;
        s_part[st - 1][4][lane] = p4; s_part[st - 1][5][lane] = p5;
        s_part[st - 1][6][lane] = p6; s_part[st - 1][7][lane] = p7;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (st == 0) {
        mixed[(ulong)(tok_off + 0) * 2048UL + (ulong)d] = (p0 + s_part[0][0][lane] + s_part[1][0][lane] + s_part[2][0][lane]) * 0.25f;
        mixed[(ulong)(tok_off + 1) * 2048UL + (ulong)d] = (p1 + s_part[0][1][lane] + s_part[1][1][lane] + s_part[2][1][lane]) * 0.25f;
        mixed[(ulong)(tok_off + 2) * 2048UL + (ulong)d] = (p2 + s_part[0][2][lane] + s_part[1][2][lane] + s_part[2][2][lane]) * 0.25f;
        mixed[(ulong)(tok_off + 3) * 2048UL + (ulong)d] = (p3 + s_part[0][3][lane] + s_part[1][3][lane] + s_part[2][3][lane]) * 0.25f;
        mixed[(ulong)(tok_off + 4) * 2048UL + (ulong)d] = (p4 + s_part[0][4][lane] + s_part[1][4][lane] + s_part[2][4][lane]) * 0.25f;
        mixed[(ulong)(tok_off + 5) * 2048UL + (ulong)d] = (p5 + s_part[0][5][lane] + s_part[1][5][lane] + s_part[2][5][lane]) * 0.25f;
        mixed[(ulong)(tok_off + 6) * 2048UL + (ulong)d] = (p6 + s_part[0][6][lane] + s_part[1][6][lane] + s_part[2][6][lane]) * 0.25f;
        mixed[(ulong)(tok_off + 7) * 2048UL + (ulong)d] = (p7 + s_part[0][7][lane] + s_part[1][7][lane] + s_part[2][7][lane]) * 0.25f;
    }
}

// ============================================================================
// 5c2. PF-2: Exact-32 Fused 4-Stream HC_UP [8192, 256] Native i8_i4 + Sigmoid Gate + Mean
//      Reads W_qs ONCE across 32 tokens via 4x M=8 i8_i4 DPAS + 2D-Block-IO + float8 X_sc_T!
//      4x fewer DRAM reads & launches than nt8! Fits mod_128grf (~72 GRFs, 1536 B SLM, 0 spill).
//      Groups: (128, N_chunk / 32, 1), Local: (64, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_hc_up_pre_gated_prefill32(
        const __global uint   * restrict W_qs,   // [512][8][4][16] linear i4 SoA
        const __global half   * restrict W_sc,   // [512][8][16] half
        const __global ushort * restrict X_q8,   // [N_chunk][8][16] ushort (pitch = 256 B)
        const __global float  * restrict X_sc_T, // [8][N_chunk] transposed float scales
        const __global float  * restrict xn,     // [N_chunk][4][2048]
        __global float        * restrict mixed,  // [N_chunk][2048]
        int N_chunk) {
    __local float s_part[3][8][16]; // 1536 B SLM

    const int st      = (int)get_sub_group_id();       // 0..3
    const int lane    = (int)get_sub_group_local_id(); // 0..15
    const int dblk    = (int)get_group_id(0);          // 0..127
    const int n_base  = (int)get_group_id(1) * 32;
    const int d       = dblk * 16 + lane;
    const int row_blk = st * 128 + dblk;

    float8 g0 = (float8)(0.0f), g1 = (float8)(0.0f), g2 = (float8)(0.0f), g3 = (float8)(0.0f);

    #define XE2_HC_ACC8(GV, A_IN, B_IN, DW, SC8) \
        { \
            const int8 _s = intel_sub_group_i8_i4_matrix_mad_k32((A_IN), (B_IN), (int8)(0)); \
            GV.s0 = fma((DW) * (SC8).s0, (float)_s.s0, GV.s0); \
            GV.s1 = fma((DW) * (SC8).s1, (float)_s.s1, GV.s1); \
            GV.s2 = fma((DW) * (SC8).s2, (float)_s.s2, GV.s2); \
            GV.s3 = fma((DW) * (SC8).s3, (float)_s.s3, GV.s3); \
            GV.s4 = fma((DW) * (SC8).s4, (float)_s.s4, GV.s4); \
            GV.s5 = fma((DW) * (SC8).s5, (float)_s.s5, GV.s5); \
            GV.s6 = fma((DW) * (SC8).s6, (float)_s.s6, GV.s6); \
            GV.s7 = fma((DW) * (SC8).s7, (float)_s.s7, GV.s7); \
        }

    __attribute__((opencl_unroll_hint(1)))
    for (int g = 0; g < 8; ++g) {
        ushort8 ua0, ua1, ua2, ua3;
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)X_q8, 256, N_chunk, 256, (int2)(g * 16, n_base +  0), (__private ushort *)&ua0);
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)X_q8, 256, N_chunk, 256, (int2)(g * 16, n_base +  8), (__private ushort *)&ua1);
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)X_q8, 256, N_chunk, 256, (int2)(g * 16, n_base + 16), (__private ushort *)&ua2);
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)X_q8, 256, N_chunk, 256, (int2)(g * 16, n_base + 24), (__private ushort *)&ua3);

        const ulong wb = (ulong)row_blk * 8UL + (ulong)g;
        const int4  b  = as_int4(intel_sub_group_block_read4(W_qs + wb * 64UL));
        const float dw = convert_float(W_sc[wb * 16UL + (ulong)lane]);
        const __global float8 * sp8 = (const __global float8 *)(X_sc_T + (ulong)g * (ulong)N_chunk + (ulong)n_base);

        { const float8 sc = sp8[0]; XE2_HC_ACC8(g0, as_short8(ua0), b, dw, sc); }
        { const float8 sc = sp8[1]; XE2_HC_ACC8(g1, as_short8(ua1), b, dw, sc); }
        { const float8 sc = sp8[2]; XE2_HC_ACC8(g2, as_short8(ua2), b, dw, sc); }
        { const float8 sc = sp8[3]; XE2_HC_ACC8(g3, as_short8(ua3), b, dw, sc); }
    }
    #undef XE2_HC_ACC8

    #define XE2_HC_REDUCE8(GV, ROFF) \
        { \
            const int tb = n_base + (ROFF); \
            const ulong xo = (ulong)st * 2048UL + (ulong)d; \
            const float p0 = xn[(ulong)(tb + 0) * 8192UL + xo] * xe2_sigmoid((GV).s0); \
            const float p1 = xn[(ulong)(tb + 1) * 8192UL + xo] * xe2_sigmoid((GV).s1); \
            const float p2 = xn[(ulong)(tb + 2) * 8192UL + xo] * xe2_sigmoid((GV).s2); \
            const float p3 = xn[(ulong)(tb + 3) * 8192UL + xo] * xe2_sigmoid((GV).s3); \
            const float p4 = xn[(ulong)(tb + 4) * 8192UL + xo] * xe2_sigmoid((GV).s4); \
            const float p5 = xn[(ulong)(tb + 5) * 8192UL + xo] * xe2_sigmoid((GV).s5); \
            const float p6 = xn[(ulong)(tb + 6) * 8192UL + xo] * xe2_sigmoid((GV).s6); \
            const float p7 = xn[(ulong)(tb + 7) * 8192UL + xo] * xe2_sigmoid((GV).s7); \
            if (st > 0) { \
                s_part[st - 1][0][lane] = p0; s_part[st - 1][1][lane] = p1; \
                s_part[st - 1][2][lane] = p2; s_part[st - 1][3][lane] = p3; \
                s_part[st - 1][4][lane] = p4; s_part[st - 1][5][lane] = p5; \
                s_part[st - 1][6][lane] = p6; s_part[st - 1][7][lane] = p7; \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            if (st == 0) { \
                mixed[(ulong)(tb + 0) * 2048UL + (ulong)d] = (p0 + s_part[0][0][lane] + s_part[1][0][lane] + s_part[2][0][lane]) * 0.25f; \
                mixed[(ulong)(tb + 1) * 2048UL + (ulong)d] = (p1 + s_part[0][1][lane] + s_part[1][1][lane] + s_part[2][1][lane]) * 0.25f; \
                mixed[(ulong)(tb + 2) * 2048UL + (ulong)d] = (p2 + s_part[0][2][lane] + s_part[1][2][lane] + s_part[2][2][lane]) * 0.25f; \
                mixed[(ulong)(tb + 3) * 2048UL + (ulong)d] = (p3 + s_part[0][3][lane] + s_part[1][3][lane] + s_part[2][3][lane]) * 0.25f; \
                mixed[(ulong)(tb + 4) * 2048UL + (ulong)d] = (p4 + s_part[0][4][lane] + s_part[1][4][lane] + s_part[2][4][lane]) * 0.25f; \
                mixed[(ulong)(tb + 5) * 2048UL + (ulong)d] = (p5 + s_part[0][5][lane] + s_part[1][5][lane] + s_part[2][5][lane]) * 0.25f; \
                mixed[(ulong)(tb + 6) * 2048UL + (ulong)d] = (p6 + s_part[0][6][lane] + s_part[1][6][lane] + s_part[2][6][lane]) * 0.25f; \
                mixed[(ulong)(tb + 7) * 2048UL + (ulong)d] = (p7 + s_part[0][7][lane] + s_part[1][7][lane] + s_part[2][7][lane]) * 0.25f; \
            } \
        }

    XE2_HC_REDUCE8(g0,  0);
    barrier(CLK_LOCAL_MEM_FENCE);
    XE2_HC_REDUCE8(g1,  8);
    barrier(CLK_LOCAL_MEM_FENCE);
    XE2_HC_REDUCE8(g2, 16);
    barrier(CLK_LOCAL_MEM_FENCE);
    XE2_HC_REDUCE8(g3, 24);
    #undef XE2_HC_REDUCE8
}

// ============================================================================
// 5d / 5e. Fused HC_UP [8192, 256] + Sigmoid Gate + 4-Stream Mean + G32 Quant (P4-4)
//          Eliminates 81 xe2_quant_x_i8_g32(d_mixed) launches + FP32 reload roundtrips!
//          Groups: (64, 1, 1), Local: (64, 1, 1) [1 WG = 1 exact G32 group = 2 dblk halves]
//          Caller MUST pass disjoint input (X_q8, X_ds) and output (out_q8, out_ds)!
//          opencl_unroll_hint(1) over 2 halves preserves exact 0-spill GRF count in mod_128grf.
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_hc_up_pre_gated_q_nt4(
        const __global uint   * restrict W_qs,
        const __global half   * restrict W_sc,
        const __global ushort * restrict X_q8,
        const __global float2 * restrict X_ds,
        const __global float  * restrict xn,
        __global float        * restrict mixed,
        __global ushort       * restrict out_q8,
        __global float2       * restrict out_ds,
        int tok_off,
        int nt) {
    __local float s_part[3][4][16]; // 768 B SLM
    __local float s_lo[4][16];      // 256 B SLM -> 1024 B total

    const int st    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int g_out = (int)get_group_id(0); // 0..63 (G32 group index)

    __attribute__((opencl_unroll_hint(1)))
    for (int half_idx = 0; half_idx < 2; ++half_idx) {
        const int dblk    = g_out * 2 + half_idx;
        const int d       = dblk * 16 + lane;
        const int row_blk = st * 128 + dblk;

        float4 gate_v = (float4)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int g = 0; g < 8; ++g) {
            const ulong wb = (ulong)row_blk * 8UL + (ulong)g;
            const int4  b  = as_int4(intel_sub_group_block_read4(W_qs + wb * 64UL));
            const float dw = convert_float(W_sc[wb * 16UL + (ulong)lane]);

            const ulong xi0 = (ulong)(tok_off + 0) * 8UL + (ulong)g;
            const ulong xi1 = (ulong)(tok_off + 1) * 8UL + (ulong)g;
            const ulong xi2 = (ulong)(tok_off + 2) * 8UL + (ulong)g;
            const ulong xi3 = (ulong)(tok_off + 3) * 8UL + (ulong)g;

            const short4 a = (short4)(
                (0 < nt) ? as_short(X_q8[xi0 * 16UL + (ulong)lane]) : (short)0,
                (1 < nt) ? as_short(X_q8[xi1 * 16UL + (ulong)lane]) : (short)0,
                (2 < nt) ? as_short(X_q8[xi2 * 16UL + (ulong)lane]) : (short)0,
                (3 < nt) ? as_short(X_q8[xi3 * 16UL + (ulong)lane]) : (short)0);

            const int4 s = intel_sub_group_i8_i4_matrix_mad_k32(a, b, (int4)(0));
            if (0 < nt) gate_v.s0 = fma(dw * X_ds[xi0].x, (float)s.s0, gate_v.s0);
            if (1 < nt) gate_v.s1 = fma(dw * X_ds[xi1].x, (float)s.s1, gate_v.s1);
            if (2 < nt) gate_v.s2 = fma(dw * X_ds[xi2].x, (float)s.s2, gate_v.s2);
            if (3 < nt) gate_v.s3 = fma(dw * X_ds[xi3].x, (float)s.s3, gate_v.s3);
        }

        const float p0 = (0 < nt) ? (xn[(ulong)(tok_off + 0) * 8192UL + (ulong)st * 2048UL + (ulong)d] * xe2_sigmoid(gate_v.s0)) : 0.0f;
        const float p1 = (1 < nt) ? (xn[(ulong)(tok_off + 1) * 8192UL + (ulong)st * 2048UL + (ulong)d] * xe2_sigmoid(gate_v.s1)) : 0.0f;
        const float p2 = (2 < nt) ? (xn[(ulong)(tok_off + 2) * 8192UL + (ulong)st * 2048UL + (ulong)d] * xe2_sigmoid(gate_v.s2)) : 0.0f;
        const float p3 = (3 < nt) ? (xn[(ulong)(tok_off + 3) * 8192UL + (ulong)st * 2048UL + (ulong)d] * xe2_sigmoid(gate_v.s3)) : 0.0f;

        if (st > 0) {
            s_part[st - 1][0][lane] = p0;
            s_part[st - 1][1][lane] = p1;
            s_part[st - 1][2][lane] = p2;
            s_part[st - 1][3][lane] = p3;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (st == 0) {
            const float m0 = (p0 + s_part[0][0][lane] + s_part[1][0][lane] + s_part[2][0][lane]) * 0.25f;
            const float m1 = (p1 + s_part[0][1][lane] + s_part[1][1][lane] + s_part[2][1][lane]) * 0.25f;
            const float m2 = (p2 + s_part[0][2][lane] + s_part[1][2][lane] + s_part[2][2][lane]) * 0.25f;
            const float m3 = (p3 + s_part[0][3][lane] + s_part[1][3][lane] + s_part[2][3][lane]) * 0.25f;
            if (0 < nt) mixed[(ulong)(tok_off + 0) * 2048UL + (ulong)d] = m0;
            if (1 < nt) mixed[(ulong)(tok_off + 1) * 2048UL + (ulong)d] = m1;
            if (2 < nt) mixed[(ulong)(tok_off + 2) * 2048UL + (ulong)d] = m2;
            if (3 < nt) mixed[(ulong)(tok_off + 3) * 2048UL + (ulong)d] = m3;
            if (half_idx == 0) {
                s_lo[0][lane] = m0; s_lo[1][lane] = m1;
                s_lo[2][lane] = m2; s_lo[3][lane] = m3;
            } else {
                if (0 < nt) xe2_sg16_quant_g32_lohi(s_lo[0][lane], m0, out_q8, out_ds, (ulong)(tok_off + 0) * 64UL + (ulong)g_out, lane);
                if (1 < nt) xe2_sg16_quant_g32_lohi(s_lo[1][lane], m1, out_q8, out_ds, (ulong)(tok_off + 1) * 64UL + (ulong)g_out, lane);
                if (2 < nt) xe2_sg16_quant_g32_lohi(s_lo[2][lane], m2, out_q8, out_ds, (ulong)(tok_off + 2) * 64UL + (ulong)g_out, lane);
                if (3 < nt) xe2_sg16_quant_g32_lohi(s_lo[3][lane], m3, out_q8, out_ds, (ulong)(tok_off + 3) * 64UL + (ulong)g_out, lane);
            }
        }
        if (half_idx == 0) barrier(CLK_LOCAL_MEM_FENCE);
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_hc_up_pre_gated_q_nt8(
        const __global uint   * restrict W_qs,
        const __global half   * restrict W_sc,
        const __global ushort * restrict X_q8,
        const __global float2 * restrict X_ds,
        const __global float  * restrict xn,
        __global float        * restrict mixed,
        __global ushort       * restrict out_q8,
        __global float2       * restrict out_ds,
        int tok_off,
        int nt) {
    __local float s_part[3][8][16]; // 1536 B SLM
    __local float s_lo[8][16];      //  512 B SLM -> 2048 B total

    const int st    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int g_out = (int)get_group_id(0); // 0..63 (G32 group index)

    __attribute__((opencl_unroll_hint(1)))
    for (int half_idx = 0; half_idx < 2; ++half_idx) {
        const int dblk    = g_out * 2 + half_idx;
        const int d       = dblk * 16 + lane;
        const int row_blk = st * 128 + dblk;

        float8 gate_v = (float8)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int g = 0; g < 8; ++g) {
            const ulong wb = (ulong)row_blk * 8UL + (ulong)g;
            const int4  b  = as_int4(intel_sub_group_block_read4(W_qs + wb * 64UL));
            const float dw = convert_float(W_sc[wb * 16UL + (ulong)lane]);

            const ulong xi0 = (ulong)(tok_off + 0) * 8UL + (ulong)g;
            const ulong xi1 = (ulong)(tok_off + 1) * 8UL + (ulong)g;
            const ulong xi2 = (ulong)(tok_off + 2) * 8UL + (ulong)g;
            const ulong xi3 = (ulong)(tok_off + 3) * 8UL + (ulong)g;
            const ulong xi4 = (ulong)(tok_off + 4) * 8UL + (ulong)g;
            const ulong xi5 = (ulong)(tok_off + 5) * 8UL + (ulong)g;
            const ulong xi6 = (ulong)(tok_off + 6) * 8UL + (ulong)g;
            const ulong xi7 = (ulong)(tok_off + 7) * 8UL + (ulong)g;

            const short8 a = (short8)(
                (0 < nt) ? as_short(X_q8[xi0 * 16UL + (ulong)lane]) : (short)0,
                (1 < nt) ? as_short(X_q8[xi1 * 16UL + (ulong)lane]) : (short)0,
                (2 < nt) ? as_short(X_q8[xi2 * 16UL + (ulong)lane]) : (short)0,
                (3 < nt) ? as_short(X_q8[xi3 * 16UL + (ulong)lane]) : (short)0,
                (4 < nt) ? as_short(X_q8[xi4 * 16UL + (ulong)lane]) : (short)0,
                (5 < nt) ? as_short(X_q8[xi5 * 16UL + (ulong)lane]) : (short)0,
                (6 < nt) ? as_short(X_q8[xi6 * 16UL + (ulong)lane]) : (short)0,
                (7 < nt) ? as_short(X_q8[xi7 * 16UL + (ulong)lane]) : (short)0);

            const int8 s = intel_sub_group_i8_i4_matrix_mad_k32(a, b, (int8)(0));
            if (0 < nt) gate_v.s0 = fma(dw * X_ds[xi0].x, (float)s.s0, gate_v.s0);
            if (1 < nt) gate_v.s1 = fma(dw * X_ds[xi1].x, (float)s.s1, gate_v.s1);
            if (2 < nt) gate_v.s2 = fma(dw * X_ds[xi2].x, (float)s.s2, gate_v.s2);
            if (3 < nt) gate_v.s3 = fma(dw * X_ds[xi3].x, (float)s.s3, gate_v.s3);
            if (4 < nt) gate_v.s4 = fma(dw * X_ds[xi4].x, (float)s.s4, gate_v.s4);
            if (5 < nt) gate_v.s5 = fma(dw * X_ds[xi5].x, (float)s.s5, gate_v.s5);
            if (6 < nt) gate_v.s6 = fma(dw * X_ds[xi6].x, (float)s.s6, gate_v.s6);
            if (7 < nt) gate_v.s7 = fma(dw * X_ds[xi7].x, (float)s.s7, gate_v.s7);
        }

        const float p0 = (0 < nt) ? (xn[(ulong)(tok_off + 0) * 8192UL + (ulong)st * 2048UL + (ulong)d] * xe2_sigmoid(gate_v.s0)) : 0.0f;
        const float p1 = (1 < nt) ? (xn[(ulong)(tok_off + 1) * 8192UL + (ulong)st * 2048UL + (ulong)d] * xe2_sigmoid(gate_v.s1)) : 0.0f;
        const float p2 = (2 < nt) ? (xn[(ulong)(tok_off + 2) * 8192UL + (ulong)st * 2048UL + (ulong)d] * xe2_sigmoid(gate_v.s2)) : 0.0f;
        const float p3 = (3 < nt) ? (xn[(ulong)(tok_off + 3) * 8192UL + (ulong)st * 2048UL + (ulong)d] * xe2_sigmoid(gate_v.s3)) : 0.0f;
        const float p4 = (4 < nt) ? (xn[(ulong)(tok_off + 4) * 8192UL + (ulong)st * 2048UL + (ulong)d] * xe2_sigmoid(gate_v.s4)) : 0.0f;
        const float p5 = (5 < nt) ? (xn[(ulong)(tok_off + 5) * 8192UL + (ulong)st * 2048UL + (ulong)d] * xe2_sigmoid(gate_v.s5)) : 0.0f;
        const float p6 = (6 < nt) ? (xn[(ulong)(tok_off + 6) * 8192UL + (ulong)st * 2048UL + (ulong)d] * xe2_sigmoid(gate_v.s6)) : 0.0f;
        const float p7 = (7 < nt) ? (xn[(ulong)(tok_off + 7) * 8192UL + (ulong)st * 2048UL + (ulong)d] * xe2_sigmoid(gate_v.s7)) : 0.0f;

        if (st > 0) {
            s_part[st - 1][0][lane] = p0; s_part[st - 1][1][lane] = p1;
            s_part[st - 1][2][lane] = p2; s_part[st - 1][3][lane] = p3;
            s_part[st - 1][4][lane] = p4; s_part[st - 1][5][lane] = p5;
            s_part[st - 1][6][lane] = p6; s_part[st - 1][7][lane] = p7;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (st == 0) {
            const float m0 = (p0 + s_part[0][0][lane] + s_part[1][0][lane] + s_part[2][0][lane]) * 0.25f;
            const float m1 = (p1 + s_part[0][1][lane] + s_part[1][1][lane] + s_part[2][1][lane]) * 0.25f;
            const float m2 = (p2 + s_part[0][2][lane] + s_part[1][2][lane] + s_part[2][2][lane]) * 0.25f;
            const float m3 = (p3 + s_part[0][3][lane] + s_part[1][3][lane] + s_part[2][3][lane]) * 0.25f;
            const float m4 = (p4 + s_part[0][4][lane] + s_part[1][4][lane] + s_part[2][4][lane]) * 0.25f;
            const float m5 = (p5 + s_part[0][5][lane] + s_part[1][5][lane] + s_part[2][5][lane]) * 0.25f;
            const float m6 = (p6 + s_part[0][6][lane] + s_part[1][6][lane] + s_part[2][6][lane]) * 0.25f;
            const float m7 = (p7 + s_part[0][7][lane] + s_part[1][7][lane] + s_part[2][7][lane]) * 0.25f;
            if (0 < nt) mixed[(ulong)(tok_off + 0) * 2048UL + (ulong)d] = m0;
            if (1 < nt) mixed[(ulong)(tok_off + 1) * 2048UL + (ulong)d] = m1;
            if (2 < nt) mixed[(ulong)(tok_off + 2) * 2048UL + (ulong)d] = m2;
            if (3 < nt) mixed[(ulong)(tok_off + 3) * 2048UL + (ulong)d] = m3;
            if (4 < nt) mixed[(ulong)(tok_off + 4) * 2048UL + (ulong)d] = m4;
            if (5 < nt) mixed[(ulong)(tok_off + 5) * 2048UL + (ulong)d] = m5;
            if (6 < nt) mixed[(ulong)(tok_off + 6) * 2048UL + (ulong)d] = m6;
            if (7 < nt) mixed[(ulong)(tok_off + 7) * 2048UL + (ulong)d] = m7;
            if (half_idx == 0) {
                s_lo[0][lane] = m0; s_lo[1][lane] = m1; s_lo[2][lane] = m2; s_lo[3][lane] = m3;
                s_lo[4][lane] = m4; s_lo[5][lane] = m5; s_lo[6][lane] = m6; s_lo[7][lane] = m7;
            } else {
                if (0 < nt) xe2_sg16_quant_g32_lohi(s_lo[0][lane], m0, out_q8, out_ds, (ulong)(tok_off + 0) * 64UL + (ulong)g_out, lane);
                if (1 < nt) xe2_sg16_quant_g32_lohi(s_lo[1][lane], m1, out_q8, out_ds, (ulong)(tok_off + 1) * 64UL + (ulong)g_out, lane);
                if (2 < nt) xe2_sg16_quant_g32_lohi(s_lo[2][lane], m2, out_q8, out_ds, (ulong)(tok_off + 2) * 64UL + (ulong)g_out, lane);
                if (3 < nt) xe2_sg16_quant_g32_lohi(s_lo[3][lane], m3, out_q8, out_ds, (ulong)(tok_off + 3) * 64UL + (ulong)g_out, lane);
                if (4 < nt) xe2_sg16_quant_g32_lohi(s_lo[4][lane], m4, out_q8, out_ds, (ulong)(tok_off + 4) * 64UL + (ulong)g_out, lane);
                if (5 < nt) xe2_sg16_quant_g32_lohi(s_lo[5][lane], m5, out_q8, out_ds, (ulong)(tok_off + 5) * 64UL + (ulong)g_out, lane);
                if (6 < nt) xe2_sg16_quant_g32_lohi(s_lo[6][lane], m6, out_q8, out_ds, (ulong)(tok_off + 6) * 64UL + (ulong)g_out, lane);
                if (7 < nt) xe2_sg16_quant_g32_lohi(s_lo[7][lane], m7, out_q8, out_ds, (ulong)(tok_off + 7) * 64UL + (ulong)g_out, lane);
            }
        }
        if (half_idx == 0) barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// ============================================================================
// 6. HC Post-Combine: res_hc[t, c, d] += (2 * sigmoid(0.25 * inject[t, c])) * block_out[t, d]
//    Groups: (8, N, 1), Local: (256, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xe2_hc_post_combine(
        __global float       * restrict res_hc,    // [N, 4, 2048]
        const __global float * restrict block_out, // [N, 2048]
        const __global float * restrict inject) {  // [N, 4]
    const int d   = (int)get_group_id(0) * 256 + (int)get_local_id(0);
    const int tok = (int)get_group_id(1);
    const float bo = block_out[(ulong)tok * 2048UL + (ulong)d];
    __global float       * rp = res_hc + (ulong)tok * 8192UL;
    const __global float * ip = inject + (ulong)tok * 4UL;
    rp[0UL * 2048UL + (ulong)d] += bo * (2.0f * xe2_sigmoid(ip[0] * 0.25f));
    rp[1UL * 2048UL + (ulong)d] += bo * (2.0f * xe2_sigmoid(ip[1] * 0.25f));
    rp[2UL * 2048UL + (ulong)d] += bo * (2.0f * xe2_sigmoid(ip[2] * 0.25f));
    rp[3UL * 2048UL + (ulong)d] += bo * (2.0f * xe2_sigmoid(ip[3] * 0.25f));
}

// ============================================================================
// 6B. Fused Split-K Reduce (M=2048) + HC Post-Combine (P4-4)
//     Eliminates 40 dense_sk_reduce launches + d_block_out roundtrip on gdn_out & attn_o!
//     Groups: (8, N, 1), Local: (256, 1, 1) [0 SLM]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xe2_dense_sk_reduce_hc_post(
        const __global float * restrict Y_part, // [SK][N][2048]
        __global float       * restrict res_hc, // [N][4][2048]
        const __global float * restrict inject, // [N][4]
        int N,
        int SK) {
    const int d   = (int)get_group_id(0) * 256 + (int)get_local_id(0);
    const int tok = (int)get_group_id(1);
    float bo = 0.0f;
    for (int sk = 0; sk < SK; ++sk) {
        bo += Y_part[((ulong)sk * (ulong)N + (ulong)tok) * 2048UL + (ulong)d];
    }
    __global float       * rp = res_hc + (ulong)tok * 8192UL;
    const __global float * ip = inject + (ulong)tok * 4UL;
    rp[0UL * 2048UL + (ulong)d] += bo * (2.0f * xe2_sigmoid(ip[0] * 0.25f));
    rp[1UL * 2048UL + (ulong)d] += bo * (2.0f * xe2_sigmoid(ip[1] * 0.25f));
    rp[2UL * 2048UL + (ulong)d] += bo * (2.0f * xe2_sigmoid(ip[2] * 0.25f));
    rp[3UL * 2048UL + (ulong)d] += bo * (2.0f * xe2_sigmoid(ip[3] * 0.25f));
}

// ============================================================================
// 7. PLE (Layer 1 ONLY!) Gate + Grouped RMSNorm
//    Groups: (4, N, 1), Local: (256, 1, 1) [8 x SIMD32]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(32)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xe2_ple_gate_norm(
        const __global float * restrict key_raw,   // [N, 4, 2048]
        const __global float * restrict value_raw, // [N, 2048]
        const __global float * restrict res_hc,    // [N, 4, 2048]
        const __global float * restrict w_nkey,    // [4, 2048] (+1 folded)
        const __global float * restrict w_nquery,  // [4, 2048] (+1 folded)
        const __global float * restrict w_nconv,   // [4, 2048] (+1 folded)
        __global float       * restrict gated_out, // [N, 4, 2048]
        __global float       * restrict conv_in,   // [N, 4, 2048]
        float eps) {
    const int c    = (int)get_group_id(0);          // 0..3
    const int tok  = (int)get_group_id(1);          // 0..N-1
    const int tid  = (int)get_local_id(0);          // 0..255
    const int sg   = (int)get_sub_group_id();       // 0..7
    const int lane = (int)get_sub_group_local_id(); // 0..31

    __local float s_wk[8], s_wq[8], s_wd[8], s_wg[8];

    const __global float * kp  = key_raw   + ((ulong)tok * 4UL + (ulong)c) * 2048UL;
    const __global float * qp  = res_hc    + ((ulong)tok * 4UL + (ulong)c) * 2048UL;
    const __global float * vp  = value_raw + (ulong)tok * 2048UL;
    const __global float * wnk = w_nkey    + (ulong)c * 2048UL;
    const __global float * wnq = w_nquery  + (ulong)c * 2048UL;
    const __global float * wnc = w_nconv   + (ulong)c * 2048UL;

    float sk = 0.0f, sq = 0.0f;
    for (int i = tid; i < 2048; i += 256) {
        const float kv = kp[i];
        const float qv = qp[i];
        sk += kv * kv;
        sq += qv * qv;
    }
    sk = xe2_sg32_sum(sk);
    sq = xe2_sg32_sum(sq);
    if (lane == 0) { s_wk[sg] = sk; s_wq[sg] = sq; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0) {
        float tk = 0.0f, tq = 0.0f;
        for (int w = 0; w < 8; ++w) { tk += s_wk[w]; tq += s_wq[w]; }
        s_wk[0] = rsqrt(tk * (1.0f / 2048.0f) + eps);
        s_wq[0] = rsqrt(tq * (1.0f / 2048.0f) + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_k = s_wk[0];
    const float inv_q = s_wq[0];

    float dot = 0.0f;
    for (int i = tid; i < 2048; i += 256) {
        dot += (kp[i] * inv_k * wnk[i]) * (qp[i] * inv_q * wnq[i]);
    }
    dot = xe2_sg32_sum(dot);
    if (lane == 0) s_wd[sg] = dot;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < 8; ++w) s += s_wd[w];
        s *= rsqrt(2048.0f);
        const float mag = sqrt(fmax(fabs(s), 1e-6f));
        const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        s_wd[0] = xe2_sigmoid(sgn * mag);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float gate = s_wd[0];

    float sg_sum = 0.0f;
    __global float * go = gated_out + ((ulong)tok * 4UL + (ulong)c) * 2048UL;
    for (int i = tid; i < 2048; i += 256) {
        const float g = vp[i] * gate;
        go[i] = g;
        sg_sum += g * g;
    }
    sg_sum = xe2_sg32_sum(sg_sum);
    if (lane == 0) s_wg[sg] = sg_sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0) {
        float t = 0.0f;
        for (int w = 0; w < 8; ++w) t += s_wg[w];
        s_wg[0] = rsqrt(t * (1.0f / 2048.0f) + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_g = s_wg[0];

    __global float * co = conv_in + ((ulong)tok * 4UL + (ulong)c) * 2048UL;
    for (int i = tid; i < 2048; i += 256) {
        co[i] = go[i] * inv_g * wnc[i];
    }
}

// ============================================================================
// 8. PLE Dilated Depthwise Causal Conv1D (L=1, K=4, dilation=3, hist=9) + SiLU + Add
//    Explicit scalar h0..h8 -> 0 B private memory, 0 B spill!
//    Groups: (32, 1, 1), Local: (256, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xe2_ple_conv_add(
        __global float       * restrict res_hc,     // [N, 8192]
        const __global float * restrict gated,      // [N, 8192]
        const __global float * restrict conv_in,    // [N, 8192]
        const __global float * restrict conv_w,     // [8192, 4]
        __global float       * restrict conv_state, // [9, 8192] (oldest=0..newest=8)
        int N,
        int commit_state) {
    const int ch = (int)get_global_id(0);
    if (ch >= 8192) return;

    float h0 = conv_state[0UL * 8192UL + (ulong)ch];
    float h1 = conv_state[1UL * 8192UL + (ulong)ch];
    float h2 = conv_state[2UL * 8192UL + (ulong)ch];
    float h3 = conv_state[3UL * 8192UL + (ulong)ch];
    float h4 = conv_state[4UL * 8192UL + (ulong)ch];
    float h5 = conv_state[5UL * 8192UL + (ulong)ch];
    float h6 = conv_state[6UL * 8192UL + (ulong)ch];
    float h7 = conv_state[7UL * 8192UL + (ulong)ch];
    float h8 = conv_state[8UL * 8192UL + (ulong)ch];

    const float w0 = conv_w[(ulong)ch * 4UL + 0UL];
    const float w1 = conv_w[(ulong)ch * 4UL + 1UL];
    const float w2 = conv_w[(ulong)ch * 4UL + 2UL];
    const float w3 = conv_w[(ulong)ch * 4UL + 3UL];

    __attribute__((opencl_unroll_hint(1)))
    for (int t = 0; t < N; ++t) {
        const float x_cur = conv_in[(ulong)t * 8192UL + (ulong)ch];
        // Taps at offsets -9, -6, -3, 0 -> h0, h3, h6, x_cur
        const float y = w0 * h0 + w1 * h3 + w2 * h6 + w3 * x_cur;
        res_hc[(ulong)t * 8192UL + (ulong)ch] += gated[(ulong)t * 8192UL + (ulong)ch] + xe2_silu(y);
        h0 = h1; h1 = h2; h2 = h3; h3 = h4;
        h4 = h5; h5 = h6; h6 = h7; h7 = h8;
        h8 = x_cur;
    }

    if (commit_state != 0) {
        conv_state[0UL * 8192UL + (ulong)ch] = h0;
        conv_state[1UL * 8192UL + (ulong)ch] = h1;
        conv_state[2UL * 8192UL + (ulong)ch] = h2;
        conv_state[3UL * 8192UL + (ulong)ch] = h3;
        conv_state[4UL * 8192UL + (ulong)ch] = h4;
        conv_state[5UL * 8192UL + (ulong)ch] = h5;
        conv_state[6UL * 8192UL + (ulong)ch] = h6;
        conv_state[7UL * 8192UL + (ulong)ch] = h7;
        conv_state[8UL * 8192UL + (ulong)ch] = h8;
    }
}

static inline float xe2_ple_select_tap(
        int s,
        int ch,
        const __global float * restrict conv_in,
        float h0, float h1, float h2, float h3, float h4, float h5, float h6, float h7, float h8) {
    if (s >= 0) return conv_in[(ulong)s * 8192UL + (ulong)ch];
    const int hi = 9 + s;
    float r = h0;
    if (hi == 1) r = h1;
    else if (hi == 2) r = h2;
    else if (hi == 3) r = h3;
    else if (hi == 4) r = h4;
    else if (hi == 5) r = h5;
    else if (hi == 6) r = h6;
    else if (hi == 7) r = h7;
    else if (hi == 8) r = h8;
    return r;
}

// ============================================================================
// 9. Tree-Aware Non-Mutating PLE Dilated Conv1D (L=1, K=4, dilation=3, hist=9)
//    Pure scalar register walk (s3, s6, s9) + scalar h0..h8 -> 0 B private scratch!
//    Groups: (32, 1, 1), Local: (256, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xe2_ple_conv_add_tree(
        __global float             * restrict res_hc,     // [N, 8192]
        const __global float       * restrict gated,      // [N, 8192]
        const __global float       * restrict conv_in,    // [N, 8192]
        const __global float       * restrict conv_w,     // [8192, 4]
        const __global float       * restrict conv_state, // [9, 8192] (read-only!)
        const __global Xe2StepMeta * restrict meta,
        int N) {
    const int ch = (int)get_global_id(0);
    if (ch >= 8192) return;

    const float h0 = conv_state[0UL * 8192UL + (ulong)ch];
    const float h1 = conv_state[1UL * 8192UL + (ulong)ch];
    const float h2 = conv_state[2UL * 8192UL + (ulong)ch];
    const float h3 = conv_state[3UL * 8192UL + (ulong)ch];
    const float h4 = conv_state[4UL * 8192UL + (ulong)ch];
    const float h5 = conv_state[5UL * 8192UL + (ulong)ch];
    const float h6 = conv_state[6UL * 8192UL + (ulong)ch];
    const float h7 = conv_state[7UL * 8192UL + (ulong)ch];
    const float h8 = conv_state[8UL * 8192UL + (ulong)ch];

    const float w0 = conv_w[(ulong)ch * 4UL + 0UL];
    const float w1 = conv_w[(ulong)ch * 4UL + 1UL];
    const float w2 = conv_w[(ulong)ch * 4UL + 2UL];
    const float w3 = conv_w[(ulong)ch * 4UL + 3UL];

    __attribute__((opencl_unroll_hint(1)))
    for (int t = 0; t < N; ++t) {
        int cur = t;
        int depth_hit = 0;
        int s3 = 0, s6 = 0, s9 = 0;
        #pragma unroll
        for (int k = 1; k <= 9; ++k) {
            if (cur >= 0) cur = meta->tree_parent[cur];
            int stv;
            if (cur >= 0) {
                depth_hit = k;
                stv = cur;
            } else {
                stv = -(k - depth_hit);
            }
            if (k == 3) s3 = stv;
            if (k == 6) s6 = stv;
            if (k == 9) s9 = stv;
        }
        const float t9 = xe2_ple_select_tap(s9, ch, conv_in, h0, h1, h2, h3, h4, h5, h6, h7, h8);
        const float t6 = xe2_ple_select_tap(s6, ch, conv_in, h0, h1, h2, h3, h4, h5, h6, h7, h8);
        const float t3 = xe2_ple_select_tap(s3, ch, conv_in, h0, h1, h2, h3, h4, h5, h6, h7, h8);
        const float t0 = conv_in[(ulong)t * 8192UL + (ulong)ch];
        const float y  = w0 * t9 + w1 * t6 + w2 * t3 + w3 * t0;
        res_hc[(ulong)t * 8192UL + (ulong)ch] += gated[(ulong)t * 8192UL + (ulong)ch] + xe2_silu(y);
    }
}

// ============================================================================
// 10. Commit PLE Conv1D State Along meta->accept_path[0..accept_len-1]
//     Groups: (32, 1, 1), Local: (256, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xe2_ple_conv_commit(
        const __global float       * restrict conv_in,    // [N, 8192]
        __global float             * restrict conv_state, // [9, 8192]
        const __global Xe2StepMeta * restrict meta) {
    const int ch = (int)get_global_id(0);
    if (ch >= 8192) return;

    float h0 = conv_state[0UL * 8192UL + (ulong)ch];
    float h1 = conv_state[1UL * 8192UL + (ulong)ch];
    float h2 = conv_state[2UL * 8192UL + (ulong)ch];
    float h3 = conv_state[3UL * 8192UL + (ulong)ch];
    float h4 = conv_state[4UL * 8192UL + (ulong)ch];
    float h5 = conv_state[5UL * 8192UL + (ulong)ch];
    float h6 = conv_state[6UL * 8192UL + (ulong)ch];
    float h7 = conv_state[7UL * 8192UL + (ulong)ch];
    float h8 = conv_state[8UL * 8192UL + (ulong)ch];

    const int n_acc = meta->accept_len;
    __attribute__((opencl_unroll_hint(1)))
    for (int k = 0; k < n_acc; ++k) {
        const float x = conv_in[(ulong)meta->accept_path[k] * 8192UL + (ulong)ch];
        h0 = h1; h1 = h2; h2 = h3; h3 = h4;
        h4 = h5; h5 = h6; h6 = h7; h7 = h8;
        h8 = x;
    }

    conv_state[0UL * 8192UL + (ulong)ch] = h0;
    conv_state[1UL * 8192UL + (ulong)ch] = h1;
    conv_state[2UL * 8192UL + (ulong)ch] = h2;
    conv_state[3UL * 8192UL + (ulong)ch] = h3;
    conv_state[4UL * 8192UL + (ulong)ch] = h4;
    conv_state[5UL * 8192UL + (ulong)ch] = h5;
    conv_state[6UL * 8192UL + (ulong)ch] = h6;
    conv_state[7UL * 8192UL + (ulong)ch] = h7;
    conv_state[8UL * 8192UL + (ulong)ch] = h8;
}

// ============================================================================
// 11. Fused Shared Expert Split-K Reduce + SwiGLU + Unified G32 Quant (0 SLM!)
//     Groups: (1, N, 1), Local: (256, 1, 1) [16 x SIMD16 = 16 groups of 32 = 512 cols]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xe2_shexp_reduce_swiglu_quant_g32(
        const __global float * restrict Y_part, // [SK][N][1024] (0..511=gate, 512..1023=up)
        __global ushort      * restrict X_q8,   // [N][16][16]
        __global float2      * restrict X_ds,   // [N][16] float2 or [16][N] float
        int N,
        int SK,
        int sc_t_stride) {
    const int tok  = (int)get_group_id(1);
    const int sg   = (int)get_sub_group_id();       // 0..15
    const int lane = (int)get_sub_group_local_id(); // 0..15
    const int col0 = sg * 32 + lane * 2;
    const int col1 = col0 + 1;

    float vg0 = 0.0f, vu0 = 0.0f;
    float vg1 = 0.0f, vu1 = 0.0f;
    __attribute__((opencl_unroll_hint(1)))
    for (int sk = 0; sk < SK; ++sk) {
        const ulong base = ((ulong)sk * (ulong)N + (ulong)tok) * 1024UL;
        vg0 += Y_part[base + (ulong)col0];
        vu0 += Y_part[base + 512UL + (ulong)col0];
        vg1 += Y_part[base + (ulong)col1];
        vu1 += Y_part[base + 512UL + (ulong)col1];
    }
    const float v0 = xe2_silu(vg0) * vu0;
    const float v1 = xe2_silu(vg1) * vu1;
    xe2_sg16_quant_g32_opt(v0, v1, X_q8, X_ds, tok, sg, 16, sc_t_stride, lane);
}

// ============================================================================
// 12. Fused SharedExp Gate + MoE Add + HC Post-Combine (eliminates 40 launches!)
//     Groups: (1, N, 1), Local: (256, 1, 1) [8 x SIMD32]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(32)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xe2_shexp_gate_add_hc_post(
        const __global float * restrict x_in,      // [N, 2048]
        const __global float * restrict gate_w,    // [2048]
        const __global float * restrict shexp_out, // [N, 2048]
        const __global float * restrict moe_out,   // [N, 2048]
        const __global float * restrict inject,    // [N, 4]
        __global float       * restrict res_hc) {  // [N, 4, 2048]
    const int t    = (int)get_group_id(1);
    const int tid  = (int)get_local_id(0);          // 0..255
    const int sg   = (int)get_sub_group_id();       // 0..7
    const int lane = (int)get_sub_group_local_id(); // 0..31

    __local float s_w[8];

    const __global float * xp = x_in + (ulong)t * 2048UL;
    float dot = 0.0f;
    for (int i = tid; i < 2048; i += 256) dot += xp[i] * gate_w[i];
    dot = xe2_sg32_sum(dot);
    if (lane == 0) s_w[sg] = dot;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < 8; ++w) s += s_w[w];
        s_w[0] = xe2_sigmoid(s);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float g = s_w[0];

    const __global float * ip = inject    + (ulong)t * 4UL;
    const float w0 = 2.0f * xe2_sigmoid(ip[0] * 0.25f);
    const float w1 = 2.0f * xe2_sigmoid(ip[1] * 0.25f);
    const float w2 = 2.0f * xe2_sigmoid(ip[2] * 0.25f);
    const float w3 = 2.0f * xe2_sigmoid(ip[3] * 0.25f);

    const __global float * sp = shexp_out + (ulong)t * 2048UL;
    const __global float * mp = moe_out   + (ulong)t * 2048UL;
    __global float       * rp = res_hc    + (ulong)t * 8192UL;
    for (int i = tid; i < 2048; i += 256) {
        const float bo = mp[i] + g * sp[i];
        rp[0UL * 2048UL + (ulong)i] += bo * w0;
        rp[1UL * 2048UL + (ulong)i] += bo * w1;
        rp[2UL * 2048UL + (ulong)i] += bo * w2;
        rp[3UL * 2048UL + (ulong)i] += bo * w3;
    }
}

// ============================================================================
// 12B. 8x-Parallel Fused MoE Det Reduce + SharedExp Split-K Reduce + Gate + HC Post (R2-2)
//      Groups: (8, N, 1), Local: (256, 1, 1) [8 x SIMD32, 64 B SLM]
//      8 WGs/tok -> 8/8 Xe2 cores active at N=1 AND 64 WGs (8/core) at N=8 for full
//      L2/DRAM latency hiding across moe_pairs + shexp_part + 4-stream res_hc RMW!
//      Supports BOTH SK_sh=2,4 (d_splitk_buf) AND SK_sh=1 (direct d_shexp_o).
// ============================================================================
__attribute__((intel_reqd_sub_group_size(32)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xe2_shexp_moe_gate_hc_post(
        const __global float * restrict x_in,        // [N, 2048]
        const __global float * restrict gate_w,      // [2048]
        const __global float * restrict shexp_part,  // [SK_sh, N, 2048]
        const __global float * restrict moe_pairs,   // [N*8, 2048]
        const __global int   * restrict tok_pair_id, // [N, 8]
        const __global float * restrict inject,      // [N, 4]
        __global float       * restrict res_hc,      // [N, 4, 2048]
        int N,
        int SK_sh) {
    const int blk  = (int)get_group_id(0);          // 0..7
    const int t    = (int)get_group_id(1);          // 0..N-1
    const int tid  = (int)get_local_id(0);          // 0..255
    const int sg   = (int)get_sub_group_id();       // 0..7
    const int lane = (int)get_sub_group_local_id(); // 0..31

    __local float s_w[8];
    __local int   s_tp[8];

    if (tid < 8) {
        s_tp[tid] = tok_pair_id[(ulong)t * 8UL + (ulong)tid];
    }

    const __global float * xp = x_in + (ulong)t * 2048UL;
    float dot = 0.0f;
    for (int j = tid; j < 2048; j += 256) dot += xp[j] * gate_w[j];
    dot = xe2_sg32_sum(dot);
    if (lane == 0) s_w[sg] = dot;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < 8; ++w) s += s_w[w];
        s_w[0] = xe2_sigmoid(s);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float g = s_w[0];

    const __global float * ip = inject + (ulong)t * 4UL;
    const float w0 = 2.0f * xe2_sigmoid(ip[0] * 0.25f);
    const float w1 = 2.0f * xe2_sigmoid(ip[1] * 0.25f);
    const float w2 = 2.0f * xe2_sigmoid(ip[2] * 0.25f);
    const float w3 = 2.0f * xe2_sigmoid(ip[3] * 0.25f);

    const int i = blk * 256 + tid;
    float moe_v = 0.0f;
    moe_v += moe_pairs[(ulong)s_tp[0] * 2048UL + (ulong)i];
    moe_v += moe_pairs[(ulong)s_tp[1] * 2048UL + (ulong)i];
    moe_v += moe_pairs[(ulong)s_tp[2] * 2048UL + (ulong)i];
    moe_v += moe_pairs[(ulong)s_tp[3] * 2048UL + (ulong)i];
    moe_v += moe_pairs[(ulong)s_tp[4] * 2048UL + (ulong)i];
    moe_v += moe_pairs[(ulong)s_tp[5] * 2048UL + (ulong)i];
    moe_v += moe_pairs[(ulong)s_tp[6] * 2048UL + (ulong)i];
    moe_v += moe_pairs[(ulong)s_tp[7] * 2048UL + (ulong)i];

    float sh_v = 0.0f;
    for (int sk = 0; sk < SK_sh; ++sk) {
        sh_v += shexp_part[((ulong)sk * (ulong)N + (ulong)t) * 2048UL + (ulong)i];
    }

    const float bo = moe_v + g * sh_v;
    __global float * rp = res_hc + (ulong)t * 8192UL;
    rp[0UL * 2048UL + (ulong)i] += bo * w0;
    rp[1UL * 2048UL + (ulong)i] += bo * w1;
    rp[2UL * 2048UL + (ulong)i] += bo * w2;
    rp[3UL * 2048UL + (ulong)i] += bo * w3;
}

// ============================================================================
// 13. Deterministic Tie-Broken GPU Argmax over [N, V] Logits
//     Groups: (N, 1, 1), Local: (256, 1, 1) [8 x SIMD32]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(32)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xe2_argmax_vocab(
        const __global float * restrict logits,  // [N, V]
        __global int         * restrict out_id,  // [N]
        __global float       * restrict out_val, // [N] (optional, may be NULL)
        int V) {
    const int tok  = (int)get_group_id(0);
    const int tid  = (int)get_local_id(0);
    const int sg   = (int)get_sub_group_id();       // 0..7
    const int lane = (int)get_sub_group_local_id(); // 0..31

    __local float s_mv[8];
    __local int   s_mi[8];

    const __global float * row = logits + (ulong)tok * (ulong)V;
    float bv = -1e30f;
    int   bi = 0x7FFFFFFF;
    for (int i = tid; i < V; i += 256) {
        const float v = row[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }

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
        out_id[tok] = fi;
        if (out_val != 0) out_val[tok] = fv;
    }
}

// ============================================================================
// 14. Copy Target Attn Input (d_mixed [N, 2048]) into DFlash2 Tap Buffer [N, 5, 2048]
//     Groups: (8, N, 1), Local: (256, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xe2_tap_copy(
        const __global float * restrict mixed,     // [N, 2048]
        __global float       * restrict tap_feats, // [N, 10240]
        int tap_k) { // 0..4 for target layers {20, 24, 28, 32, 36}
    const int d   = (int)get_group_id(0) * 256 + (int)get_local_id(0);
    const int tok = (int)get_group_id(1);
    tap_feats[(ulong)tok * 10240UL + (ulong)tap_k * 2048UL + (ulong)d] =
        mixed[(ulong)tok * 2048UL + (ulong)d];
}
