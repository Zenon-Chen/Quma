// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-Xe2 -- Production Dense W4A8_G32, Split-K, DFlash2 W8A8_G32, Small F16 VNNI,
//            and Prefill N=64 2D-Block-IO OpenCL C 3.0 Kernels
// Build flags:
//   mod_128grf: -cl-std=CL3.0 -cl-mad-enable -cl-fp32-correctly-rounded-divide-sqrt
//   mod_256grf: -cl-std=CL3.0 -cl-intel-256-GRF-per-thread -cl-mad-enable -cl-fp32-correctly-rounded-divide-sqrt
//   (STRICTLY NO -cl-fast-relaxed-math! Preserves bit-exact BATCH == SEQ = 0.000000.)
//
// Verified Live on Intel Arc 140V (Xe2-LPG, driver 32.0.101.9261, Phase 0 #182 + Phase 1 #191):
//   - W4A8_G32 Dense: Load-time 16-lane SoA transpose + [0,4,1,5,2,6,3,7] nibble de-interleave
//     -> [M/16][K/32][4][16] uint32 (block_read4 = exact 256B L2 line) + [M/16][K/32][16] half.
//     Unified sequential X_q8 [N][K/32][16] ushort + X_ds [N][K/32] float2 (0 shuffles, 0 SLM).
//     NT=1 DP4A (mod_128grf) | NT=2..7 zero-padded DPAS M={4,8} (mod_128grf) | NT=8,16 DPAS (mod_256grf).
//   - Split-K W4A8_G32: Deterministic [SK][N][M] partial buffer (zero atomicAdd):
//     hc_down [256,8192] SK=16 (5.0x), shexp_gu [1024,2048] SK=8 (1.65x), M=2048 SK=4..8 (+13..23%).
//   - DFlash2 W8A8_G32: [M/16][K/32][8][16] uint32 (block_read8) + [M/16][K/32][16] half,
//     Pure INT8 XMX DPAS (98.2-100.1 GB/s, 0 err). sc_stride=1 for float* X_sc, 2 for float2* X_ds.
//   - Small F16 VNNI: [M/16][K/16][8][16] uint32 (block_read8), unified K=32 accumulation stride.
//   - Prefill N=64: intel_sub_group_2d_block_read_16b_8r16x1c + block_read8 (mod_256grf, +46..52%).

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

static inline __attribute__((unused)) int8 xe2_unpack_w4_b(uint4 wp) {
    return (int8)(
        as_int(wp.s0 & 0x0F0F0F0Fu), as_int((wp.s0 >> 4) & 0x0F0F0F0Fu),
        as_int(wp.s1 & 0x0F0F0F0Fu), as_int((wp.s1 >> 4) & 0x0F0F0F0Fu),
        as_int(wp.s2 & 0x0F0F0F0Fu), as_int((wp.s2 >> 4) & 0x0F0F0F0Fu),
        as_int(wp.s3 & 0x0F0F0F0Fu), as_int((wp.s3 >> 4) & 0x0F0F0F0Fu));
}

// ============================================================================
// 1. DENSE W4A8_G32: Native Hardware Signed 4-Bit XMX DPAS (intel_sub_group_i8_i4_matrix_mad_k32!)
//    Load-time linear 16-lane SoA + ^0x88888888u XOR -> signed [-8..+7] int4 B (4 GRFs, 0 unpack ALU!)
//    Groups: ((M + 63) / 64, 1, 1), Local: (64, 1, 1) [4 x SIMD16 = 64 rows/WG]
//    Uniform bit-exact formula across ALL NT=1..16 & Split-K & Prefill:
//      acc[t] = fma(dw * ds.x, (float)idot, acc[t]) -> BATCH vs SEQ = 0.000000!
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_dense_w4a8_dp4a_nt1(
        const __global uint   * restrict W_qs, // [M/16][K/32][4][16] u32 linear i4 SoA
        const __global half   * restrict W_sc, // [M/16][K/32][16] half
        const __global ushort * restrict X_q8, // [N][K/32][16] ushort (sequential int8)
        const __global float2 * restrict X_ds, // [N][K/32] (.x = dx)
        __global float        * restrict Y,    // [N][M]
        int M,
        int K,
        int tok_off) {
    const int tile = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int row  = tile * 16 + lane;
    if (row >= M) return;

    const uint G   = (uint)(K >> 5);
    const ulong Kh = (ulong)G * 16UL;
    const __global uint   * wq = W_qs + (ulong)tile * (ulong)G * 64UL;
    const __global half   * ws = W_sc + (ulong)tile * (ulong)G * 16UL;
    const __global ushort * xq = X_q8 + (ulong)tok_off * Kh;
    const __global float2 * xd = X_ds + (ulong)tok_off * (ulong)G;

    float acc = 0.0f;
    for (uint g = 0u; g < G; ++g) {
        const int4  b  = as_int4(intel_sub_group_block_read4(wq + (ulong)g * 64UL));
        const float dw = convert_float(ws[(ulong)g * 16UL + (ulong)lane]);
        const short a  = as_short(xq[(ulong)g * 16UL + (ulong)lane]);
        const int idot = intel_sub_group_i8_i4_matrix_mad_k32(a, b, 0);
        acc = fma(dw * xd[g].x, (float)idot, acc);
    }
    Y[(ulong)tok_off * (ulong)M + (ulong)row] = acc;
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_dense_w4a8_dpas_nt1(
        const __global uint   * restrict W_qs,
        const __global half   * restrict W_sc,
        const __global ushort * restrict X_q8,
        const __global float2 * restrict X_ds,
        __global float        * restrict Y,
        int M,
        int K,
        int tok_off) {
    const int tile = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int row  = tile * 16 + lane;
    if (row >= M) return;

    const uint G  = (uint)(K >> 5);
    const ulong Kh = (ulong)G * 16UL;
    const __global uint   * wq = W_qs + (ulong)tile * (ulong)G * 64UL;
    const __global half   * ws = W_sc + (ulong)tile * (ulong)G * 16UL;
    const __global ushort * xq = X_q8 + (ulong)tok_off * Kh;
    const __global float2 * xd = X_ds + (ulong)tok_off * (ulong)G;

    float acc = 0.0f;
    for (uint g = 0u; g < G; ++g) {
        const int4  b  = as_int4(intel_sub_group_block_read4(wq + (ulong)g * 64UL));
        const float dw = convert_float(ws[(ulong)g * 16UL + (ulong)lane]);
        const short a  = as_short(xq[(ulong)g * 16UL + (ulong)lane]);
        const int idot = intel_sub_group_i8_i4_matrix_mad_k32(a, b, 0);
        acc = fma(dw * xd[g].x, (float)idot, acc);
    }
    Y[(ulong)tok_off * (ulong)M + (ulong)row] = acc;
}

#define XE2_DEF_W4A8_DPAS_M4(KNAME, NT) \
__attribute__((intel_reqd_sub_group_size(16))) \
__attribute__((reqd_work_group_size(64, 1, 1))) \
__kernel void KNAME( \
        const __global uint   * restrict W_qs, \
        const __global half   * restrict W_sc, \
        const __global ushort * restrict X_q8, \
        const __global float2 * restrict X_ds, \
        __global float        * restrict Y, \
        int M, \
        int K, \
        int tok_off) { \
    const int tile = (int)get_group_id(0) * 4 + (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int row  = tile * 16 + lane; \
    if (row >= M) return; \
    const uint G   = (uint)(K >> 5); \
    const ulong Kh = (ulong)G * 16UL; \
    const __global uint   * wq = W_qs + (ulong)tile * (ulong)G * 64UL; \
    const __global half   * ws = W_sc + (ulong)tile * (ulong)G * 16UL; \
    const __global ushort * xq = X_q8 + (ulong)tok_off * Kh; \
    const __global float2 * xd = X_ds + (ulong)tok_off * (ulong)G; \
    float4 acc = (float4)(0.0f); \
    for (uint g = 0u; g < G; ++g) { \
        const int4  b  = as_int4(intel_sub_group_block_read4(wq + (ulong)g * 64UL)); \
        const float dw = convert_float(ws[(ulong)g * 16UL + (ulong)lane]); \
        const ulong kb = (ulong)g * 16UL + (ulong)lane; \
        const short4 a = (short4)( \
            as_short(xq[0UL * Kh + kb]), \
            as_short(xq[1UL * Kh + kb]), \
            (NT > 2) ? as_short(xq[2UL * Kh + kb]) : (short)0, \
            (NT > 3) ? as_short(xq[3UL * Kh + kb]) : (short)0); \
        const int4 idot = intel_sub_group_i8_i4_matrix_mad_k32(a, b, (int4)(0)); \
        acc.s0 = fma(dw * xd[0UL * (ulong)G + g].x, (float)idot.s0, acc.s0); \
        acc.s1 = fma(dw * xd[1UL * (ulong)G + g].x, (float)idot.s1, acc.s1); \
        if (NT > 2) acc.s2 = fma(dw * xd[2UL * (ulong)G + g].x, (float)idot.s2, acc.s2); \
        if (NT > 3) acc.s3 = fma(dw * xd[3UL * (ulong)G + g].x, (float)idot.s3, acc.s3); \
    } \
    const ulong yb = (ulong)tok_off * (ulong)M + (ulong)row; \
    Y[yb + 0UL * (ulong)M] = acc.s0; \
    Y[yb + 1UL * (ulong)M] = acc.s1; \
    if (NT > 2) Y[yb + 2UL * (ulong)M] = acc.s2; \
    if (NT > 3) Y[yb + 3UL * (ulong)M] = acc.s3; \
}

XE2_DEF_W4A8_DPAS_M4(xe2_dense_w4a8_dpas_nt2, 2)
XE2_DEF_W4A8_DPAS_M4(xe2_dense_w4a8_dpas_nt3, 3)
XE2_DEF_W4A8_DPAS_M4(xe2_dense_w4a8_dpas_nt4, 4)

#define XE2_DEF_W4A8_DPAS_M8(KNAME, NT) \
__attribute__((intel_reqd_sub_group_size(16))) \
__attribute__((reqd_work_group_size(64, 1, 1))) \
__kernel void KNAME( \
        const __global uint   * restrict W_qs, \
        const __global half   * restrict W_sc, \
        const __global ushort * restrict X_q8, \
        const __global float2 * restrict X_ds, \
        __global float        * restrict Y, \
        int M, \
        int K, \
        int tok_off) { \
    const int tile = (int)get_group_id(0) * 4 + (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int row  = tile * 16 + lane; \
    if (row >= M) return; \
    const uint G   = (uint)(K >> 5); \
    const ulong Kh = (ulong)G * 16UL; \
    const __global uint   * wq = W_qs + (ulong)tile * (ulong)G * 64UL; \
    const __global half   * ws = W_sc + (ulong)tile * (ulong)G * 16UL; \
    const __global ushort * xq = X_q8 + (ulong)tok_off * Kh; \
    const __global float2 * xd = X_ds + (ulong)tok_off * (ulong)G; \
    float8 acc = (float8)(0.0f); \
    for (uint g = 0u; g < G; ++g) { \
        const int4  b  = as_int4(intel_sub_group_block_read4(wq + (ulong)g * 64UL)); \
        const float dw = convert_float(ws[(ulong)g * 16UL + (ulong)lane]); \
        const ulong kb = (ulong)g * 16UL + (ulong)lane; \
        const short8 a = (short8)( \
            as_short(xq[0UL * Kh + kb]), as_short(xq[1UL * Kh + kb]), \
            as_short(xq[2UL * Kh + kb]), as_short(xq[3UL * Kh + kb]), \
            as_short(xq[4UL * Kh + kb]), \
            (NT > 5) ? as_short(xq[5UL * Kh + kb]) : (short)0, \
            (NT > 6) ? as_short(xq[6UL * Kh + kb]) : (short)0, \
            (NT > 7) ? as_short(xq[7UL * Kh + kb]) : (short)0); \
        const int8 idot = intel_sub_group_i8_i4_matrix_mad_k32(a, b, (int8)(0)); \
        acc.s0 = fma(dw * xd[0UL * (ulong)G + g].x, (float)idot.s0, acc.s0); \
        acc.s1 = fma(dw * xd[1UL * (ulong)G + g].x, (float)idot.s1, acc.s1); \
        acc.s2 = fma(dw * xd[2UL * (ulong)G + g].x, (float)idot.s2, acc.s2); \
        acc.s3 = fma(dw * xd[3UL * (ulong)G + g].x, (float)idot.s3, acc.s3); \
        acc.s4 = fma(dw * xd[4UL * (ulong)G + g].x, (float)idot.s4, acc.s4); \
        if (NT > 5) acc.s5 = fma(dw * xd[5UL * (ulong)G + g].x, (float)idot.s5, acc.s5); \
        if (NT > 6) acc.s6 = fma(dw * xd[6UL * (ulong)G + g].x, (float)idot.s6, acc.s6); \
        if (NT > 7) acc.s7 = fma(dw * xd[7UL * (ulong)G + g].x, (float)idot.s7, acc.s7); \
    } \
    const ulong yb = (ulong)tok_off * (ulong)M + (ulong)row; \
    Y[yb + 0UL * (ulong)M] = acc.s0; Y[yb + 1UL * (ulong)M] = acc.s1; \
    Y[yb + 2UL * (ulong)M] = acc.s2; Y[yb + 3UL * (ulong)M] = acc.s3; \
    Y[yb + 4UL * (ulong)M] = acc.s4; \
    if (NT > 5) Y[yb + 5UL * (ulong)M] = acc.s5; \
    if (NT > 6) Y[yb + 6UL * (ulong)M] = acc.s6; \
    if (NT > 7) Y[yb + 7UL * (ulong)M] = acc.s7; \
}

XE2_DEF_W4A8_DPAS_M8(xe2_dense_w4a8_dpas_nt5, 5)
XE2_DEF_W4A8_DPAS_M8(xe2_dense_w4a8_dpas_nt6, 6)
XE2_DEF_W4A8_DPAS_M8(xe2_dense_w4a8_dpas_nt7, 7)
XE2_DEF_W4A8_DPAS_M8(xe2_dense_w4a8_dpas_nt8, 8)

// Prefill / Large-batch NT=16 (fits mod_128grf 0 B spill with native i8_i4 4-GRF B!)
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_dense_w4a8_dpas_nt16(
        const __global uint   * restrict W_qs,
        const __global half   * restrict W_sc,
        const __global ushort * restrict X_q8,
        const __global float2 * restrict X_ds,
        __global float        * restrict Y,
        int M,
        int K,
        int tok_off) {
    const int tile = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int row  = tile * 16 + lane;
    if (row >= M) return;

    const uint G   = (uint)(K >> 5);
    const ulong Kh = (ulong)G * 16UL;
    const __global uint   * wq = W_qs + (ulong)tile * (ulong)G * 64UL;
    const __global half   * ws = W_sc + (ulong)tile * (ulong)G * 16UL;
    const __global ushort * xq = X_q8 + (ulong)tok_off * Kh;
    const __global float2 * xd = X_ds + (ulong)tok_off * (ulong)G;

    float8 acc0 = (float8)(0.0f);
    float8 acc1 = (float8)(0.0f);
    for (uint g = 0u; g < G; ++g) {
        const int4  b  = as_int4(intel_sub_group_block_read4(wq + (ulong)g * 64UL));
        const float dw = convert_float(ws[(ulong)g * 16UL + (ulong)lane]);
        const ulong kb = (ulong)g * 16UL + (ulong)lane;
        const short8 a0 = (short8)(
            as_short(xq[0UL*Kh+kb]), as_short(xq[1UL*Kh+kb]), as_short(xq[2UL*Kh+kb]), as_short(xq[3UL*Kh+kb]),
            as_short(xq[4UL*Kh+kb]), as_short(xq[5UL*Kh+kb]), as_short(xq[6UL*Kh+kb]), as_short(xq[7UL*Kh+kb]));
        const short8 a1 = (short8)(
            as_short(xq[ 8UL*Kh+kb]), as_short(xq[ 9UL*Kh+kb]), as_short(xq[10UL*Kh+kb]), as_short(xq[11UL*Kh+kb]),
            as_short(xq[12UL*Kh+kb]), as_short(xq[13UL*Kh+kb]), as_short(xq[14UL*Kh+kb]), as_short(xq[15UL*Kh+kb]));
        const int8 id0 = intel_sub_group_i8_i4_matrix_mad_k32(a0, b, (int8)(0));
        const int8 id1 = intel_sub_group_i8_i4_matrix_mad_k32(a1, b, (int8)(0));
        acc0.s0 = fma(dw * xd[ 0UL*(ulong)G+g].x, (float)id0.s0, acc0.s0);
        acc0.s1 = fma(dw * xd[ 1UL*(ulong)G+g].x, (float)id0.s1, acc0.s1);
        acc0.s2 = fma(dw * xd[ 2UL*(ulong)G+g].x, (float)id0.s2, acc0.s2);
        acc0.s3 = fma(dw * xd[ 3UL*(ulong)G+g].x, (float)id0.s3, acc0.s3);
        acc0.s4 = fma(dw * xd[ 4UL*(ulong)G+g].x, (float)id0.s4, acc0.s4);
        acc0.s5 = fma(dw * xd[ 5UL*(ulong)G+g].x, (float)id0.s5, acc0.s5);
        acc0.s6 = fma(dw * xd[ 6UL*(ulong)G+g].x, (float)id0.s6, acc0.s6);
        acc0.s7 = fma(dw * xd[ 7UL*(ulong)G+g].x, (float)id0.s7, acc0.s7);
        acc1.s0 = fma(dw * xd[ 8UL*(ulong)G+g].x, (float)id1.s0, acc1.s0);
        acc1.s1 = fma(dw * xd[ 9UL*(ulong)G+g].x, (float)id1.s1, acc1.s1);
        acc1.s2 = fma(dw * xd[10UL*(ulong)G+g].x, (float)id1.s2, acc1.s2);
        acc1.s3 = fma(dw * xd[11UL*(ulong)G+g].x, (float)id1.s3, acc1.s3);
        acc1.s4 = fma(dw * xd[12UL*(ulong)G+g].x, (float)id1.s4, acc1.s4);
        acc1.s5 = fma(dw * xd[13UL*(ulong)G+g].x, (float)id1.s5, acc1.s5);
        acc1.s6 = fma(dw * xd[14UL*(ulong)G+g].x, (float)id1.s6, acc1.s6);
        acc1.s7 = fma(dw * xd[15UL*(ulong)G+g].x, (float)id1.s7, acc1.s7);
    }
    const ulong yb = (ulong)tok_off * (ulong)M + (ulong)row;
    Y[yb+ 0UL*(ulong)M]=acc0.s0; Y[yb+ 1UL*(ulong)M]=acc0.s1; Y[yb+ 2UL*(ulong)M]=acc0.s2; Y[yb+ 3UL*(ulong)M]=acc0.s3;
    Y[yb+ 4UL*(ulong)M]=acc0.s4; Y[yb+ 5UL*(ulong)M]=acc0.s5; Y[yb+ 6UL*(ulong)M]=acc0.s6; Y[yb+ 7UL*(ulong)M]=acc0.s7;
    Y[yb+ 8UL*(ulong)M]=acc1.s0; Y[yb+ 9UL*(ulong)M]=acc1.s1; Y[yb+10UL*(ulong)M]=acc1.s2; Y[yb+11UL*(ulong)M]=acc1.s3;
    Y[yb+12UL*(ulong)M]=acc1.s4; Y[yb+13UL*(ulong)M]=acc1.s5; Y[yb+14UL*(ulong)M]=acc1.s6; Y[yb+15UL*(ulong)M]=acc1.s7;
}

// ============================================================================
// 2. DETERMINISTIC SPLIT-K W4A8_G32 (Native i8_i4 DPAS, 0 unpack ALU, 0 -8*ds.y!)
//    Stage 1 writes Y_part [SK][N_tot][M].
//    Groups: ((M + 63) / 64, SK, 1), Local: (64, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_dense_w4a8_splitk_dp4a_nt1(
        const __global uint   * restrict W_qs,
        const __global half   * restrict W_sc,
        const __global ushort * restrict X_q8,
        const __global float2 * restrict X_ds,
        __global float        * restrict Y_part, // [SK][N_tot][M]
        int M,
        int K,
        int N_tot,
        int tok_off,
        int SK) {
    const int tile = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int sk   = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    const int row  = tile * 16 + lane;
    if (row >= M) return;

    const uint G   = (uint)(K >> 5);
    const uint g0  = ((uint)sk * G) / (uint)SK;
    const uint g1  = (((uint)sk + 1u) * G) / (uint)SK;
    const ulong Kh = (ulong)G * 16UL;
    const __global uint   * wq = W_qs + (ulong)tile * (ulong)G * 64UL;
    const __global half   * ws = W_sc + (ulong)tile * (ulong)G * 16UL;
    const __global ushort * xq = X_q8 + (ulong)tok_off * Kh;
    const __global float2 * xd = X_ds + (ulong)tok_off * (ulong)G;

    float acc = 0.0f;
    for (uint g = g0; g < g1; ++g) {
        const int4  b  = as_int4(intel_sub_group_block_read4(wq + (ulong)g * 64UL));
        const float dw = convert_float(ws[(ulong)g * 16UL + (ulong)lane]);
        const short a  = as_short(xq[(ulong)g * 16UL + (ulong)lane]);
        const int idot = intel_sub_group_i8_i4_matrix_mad_k32(a, b, 0);
        acc = fma(dw * xd[g].x, (float)idot, acc);
    }
    Y_part[((ulong)sk * (ulong)N_tot + (ulong)tok_off) * (ulong)M + (ulong)row] = acc;
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_dense_w4a8_splitk_dpas_nt4(
        const __global uint   * restrict W_qs,
        const __global half   * restrict W_sc,
        const __global ushort * restrict X_q8,
        const __global float2 * restrict X_ds,
        __global float        * restrict Y_part, // [SK][N_tot][M]
        int M,
        int K,
        int N_tot,
        int tok_off,
        int nt, // 1..4 active tokens (zero-padded M=4 DPAS)
        int SK) {
    const int tile = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int sk   = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    const int row  = tile * 16 + lane;
    if (row >= M) return;

    const uint G   = (uint)(K >> 5);
    const uint g0  = ((uint)sk * G) / (uint)SK;
    const uint g1  = (((uint)sk + 1u) * G) / (uint)SK;
    const ulong Kh = (ulong)G * 16UL;
    const __global uint   * wq = W_qs + (ulong)tile * (ulong)G * 64UL;
    const __global half   * ws = W_sc + (ulong)tile * (ulong)G * 16UL;
    const __global ushort * xq = X_q8 + (ulong)tok_off * Kh;
    const __global float2 * xd = X_ds + (ulong)tok_off * (ulong)G;

    float4 acc = (float4)(0.0f);
    for (uint g = g0; g < g1; ++g) {
        const int4  b  = as_int4(intel_sub_group_block_read4(wq + (ulong)g * 64UL));
        const float dw = convert_float(ws[(ulong)g * 16UL + (ulong)lane]);
        const ulong kb = (ulong)g * 16UL + (ulong)lane;
        const short4 a = (short4)(
            (0 < nt) ? as_short(xq[0UL * Kh + kb]) : (short)0,
            (1 < nt) ? as_short(xq[1UL * Kh + kb]) : (short)0,
            (2 < nt) ? as_short(xq[2UL * Kh + kb]) : (short)0,
            (3 < nt) ? as_short(xq[3UL * Kh + kb]) : (short)0);
        const int4 idot = intel_sub_group_i8_i4_matrix_mad_k32(a, b, (int4)(0));
        if (0 < nt) acc.s0 = fma(dw * xd[0UL*(ulong)G+g].x, (float)idot.s0, acc.s0);
        if (1 < nt) acc.s1 = fma(dw * xd[1UL*(ulong)G+g].x, (float)idot.s1, acc.s1);
        if (2 < nt) acc.s2 = fma(dw * xd[2UL*(ulong)G+g].x, (float)idot.s2, acc.s2);
        if (3 < nt) acc.s3 = fma(dw * xd[3UL*(ulong)G+g].x, (float)idot.s3, acc.s3);
    }
    const ulong base = ((ulong)sk * (ulong)N_tot + (ulong)tok_off) * (ulong)M + (ulong)row;
    if (0 < nt) Y_part[base + 0UL * (ulong)M] = acc.s0;
    if (1 < nt) Y_part[base + 1UL * (ulong)M] = acc.s1;
    if (2 < nt) Y_part[base + 2UL * (ulong)M] = acc.s2;
    if (3 < nt) Y_part[base + 3UL * (ulong)M] = acc.s3;
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_dense_w4a8_splitk_dpas_nt8(
        const __global uint   * restrict W_qs,
        const __global half   * restrict W_sc,
        const __global ushort * restrict X_q8,
        const __global float2 * restrict X_ds,
        __global float        * restrict Y_part, // [SK][N_tot][M]
        int M,
        int K,
        int N_tot,
        int tok_off,
        int nt, // 1..8 active tokens
        int SK) {
    const int tile = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int sk   = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    const int row  = tile * 16 + lane;
    if (row >= M) return;

    const uint G   = (uint)(K >> 5);
    const uint g0  = ((uint)sk * G) / (uint)SK;
    const uint g1  = (((uint)sk + 1u) * G) / (uint)SK;
    const ulong Kh = (ulong)G * 16UL;
    const __global uint   * wq = W_qs + (ulong)tile * (ulong)G * 64UL;
    const __global half   * ws = W_sc + (ulong)tile * (ulong)G * 16UL;
    const __global ushort * xq = X_q8 + (ulong)tok_off * Kh;
    const __global float2 * xd = X_ds + (ulong)tok_off * (ulong)G;

    float8 acc = (float8)(0.0f);
    for (uint g = g0; g < g1; ++g) {
        const int4  b  = as_int4(intel_sub_group_block_read4(wq + (ulong)g * 64UL));
        const float dw = convert_float(ws[(ulong)g * 16UL + (ulong)lane]);
        const ulong kb = (ulong)g * 16UL + (ulong)lane;
        const short8 a = (short8)(
            (0 < nt) ? as_short(xq[0UL*Kh+kb]) : (short)0, (1 < nt) ? as_short(xq[1UL*Kh+kb]) : (short)0,
            (2 < nt) ? as_short(xq[2UL*Kh+kb]) : (short)0, (3 < nt) ? as_short(xq[3UL*Kh+kb]) : (short)0,
            (4 < nt) ? as_short(xq[4UL*Kh+kb]) : (short)0, (5 < nt) ? as_short(xq[5UL*Kh+kb]) : (short)0,
            (6 < nt) ? as_short(xq[6UL*Kh+kb]) : (short)0, (7 < nt) ? as_short(xq[7UL*Kh+kb]) : (short)0);
        const int8 idot = intel_sub_group_i8_i4_matrix_mad_k32(a, b, (int8)(0));
        if (0 < nt) acc.s0 = fma(dw * xd[0UL*(ulong)G+g].x, (float)idot.s0, acc.s0);
        if (1 < nt) acc.s1 = fma(dw * xd[1UL*(ulong)G+g].x, (float)idot.s1, acc.s1);
        if (2 < nt) acc.s2 = fma(dw * xd[2UL*(ulong)G+g].x, (float)idot.s2, acc.s2);
        if (3 < nt) acc.s3 = fma(dw * xd[3UL*(ulong)G+g].x, (float)idot.s3, acc.s3);
        if (4 < nt) acc.s4 = fma(dw * xd[4UL*(ulong)G+g].x, (float)idot.s4, acc.s4);
        if (5 < nt) acc.s5 = fma(dw * xd[5UL*(ulong)G+g].x, (float)idot.s5, acc.s5);
        if (6 < nt) acc.s6 = fma(dw * xd[6UL*(ulong)G+g].x, (float)idot.s6, acc.s6);
        if (7 < nt) acc.s7 = fma(dw * xd[7UL*(ulong)G+g].x, (float)idot.s7, acc.s7);
    }
    const ulong base = ((ulong)sk * (ulong)N_tot + (ulong)tok_off) * (ulong)M + (ulong)row;
    if (0 < nt) Y_part[base + 0UL*(ulong)M]=acc.s0; if (1 < nt) Y_part[base + 1UL*(ulong)M]=acc.s1;
    if (2 < nt) Y_part[base + 2UL*(ulong)M]=acc.s2; if (3 < nt) Y_part[base + 3UL*(ulong)M]=acc.s3;
    if (4 < nt) Y_part[base + 4UL*(ulong)M]=acc.s4; if (5 < nt) Y_part[base + 5UL*(ulong)M]=acc.s5;
    if (6 < nt) Y_part[base + 6UL*(ulong)M]=acc.s6; if (7 < nt) Y_part[base + 7UL*(ulong)M]=acc.s7;
}

// Branch-free compile-time NT == 8 Split-K Native i8_i4 XMX DPAS (R2-2 + PF-2)
// Groups: ((M + 63) / 64, SK, 1), Local: (64, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_dense_w4a8_splitk_dpas_exact8(
        const __global uint   * restrict W_qs,
        const __global half   * restrict W_sc,
        const __global ushort * restrict X_q8,
        const __global float2 * restrict X_ds,
        __global float        * restrict Y_part, // [SK][N_tot][M]
        int M,
        int K,
        int N_tot,
        int tok_off,
        int SK) {
    const int tile = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int sk   = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    const int row  = tile * 16 + lane;
    if (row >= M) return;

    const uint G   = (uint)(K >> 5);
    const uint g0  = ((uint)sk * G) / (uint)SK;
    const uint g1  = (((uint)sk + 1u) * G) / (uint)SK;
    const ulong Kh = (ulong)G * 16UL;
    const __global uint   * wq = W_qs + (ulong)tile * (ulong)G * 64UL;
    const __global half   * ws = W_sc + (ulong)tile * (ulong)G * 16UL;
    const __global ushort * xq = X_q8 + (ulong)tok_off * Kh;
    const __global float2 * xd = X_ds + (ulong)tok_off * (ulong)G;

    float8 acc = (float8)(0.0f);
    for (uint g = g0; g < g1; ++g) {
        const int4  b  = as_int4(intel_sub_group_block_read4(wq + (ulong)g * 64UL));
        const float dw = convert_float(ws[(ulong)g * 16UL + (ulong)lane]);
        const ulong kb = (ulong)g * 16UL + (ulong)lane;
        const short8 a = (short8)(
            as_short(xq[0UL*Kh+kb]), as_short(xq[1UL*Kh+kb]),
            as_short(xq[2UL*Kh+kb]), as_short(xq[3UL*Kh+kb]),
            as_short(xq[4UL*Kh+kb]), as_short(xq[5UL*Kh+kb]),
            as_short(xq[6UL*Kh+kb]), as_short(xq[7UL*Kh+kb]));
        const int8 idot = intel_sub_group_i8_i4_matrix_mad_k32(a, b, (int8)(0));
        acc.s0 = fma(dw * xd[0UL*(ulong)G+g].x, (float)idot.s0, acc.s0);
        acc.s1 = fma(dw * xd[1UL*(ulong)G+g].x, (float)idot.s1, acc.s1);
        acc.s2 = fma(dw * xd[2UL*(ulong)G+g].x, (float)idot.s2, acc.s2);
        acc.s3 = fma(dw * xd[3UL*(ulong)G+g].x, (float)idot.s3, acc.s3);
        acc.s4 = fma(dw * xd[4UL*(ulong)G+g].x, (float)idot.s4, acc.s4);
        acc.s5 = fma(dw * xd[5UL*(ulong)G+g].x, (float)idot.s5, acc.s5);
        acc.s6 = fma(dw * xd[6UL*(ulong)G+g].x, (float)idot.s6, acc.s6);
        acc.s7 = fma(dw * xd[7UL*(ulong)G+g].x, (float)idot.s7, acc.s7);
    }
    const ulong base = ((ulong)sk * (ulong)N_tot + (ulong)tok_off) * (ulong)M + (ulong)row;
    Y_part[base + 0UL*(ulong)M]=acc.s0; Y_part[base + 1UL*(ulong)M]=acc.s1;
    Y_part[base + 2UL*(ulong)M]=acc.s2; Y_part[base + 3UL*(ulong)M]=acc.s3;
    Y_part[base + 4UL*(ulong)M]=acc.s4; Y_part[base + 5UL*(ulong)M]=acc.s5;
    Y_part[base + 6UL*(ulong)M]=acc.s6; Y_part[base + 7UL*(ulong)M]=acc.s7;
}

// Deterministic Stage-2 Split-K reduction: [SK][N][M] -> [N][M] (zero atomicAdd!)
// Groups: ((M + 63) / 64, N, 1), Local: (64, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_dense_splitk_reduce(
        const __global float * restrict Y_part, // [SK][N][M]
        __global float       * restrict Y_out,  // [N][M]
        int M,
        int N,
        int SK) {
    const int row = (int)get_global_id(0);
    const int tok = (int)get_group_id(1);
    if (row >= M || tok >= N) return;
    float s = 0.0f;
    for (int sk = 0; sk < SK; ++sk) {
        s += Y_part[((ulong)sk * (ulong)N + (ulong)tok) * (ulong)M + (ulong)row];
    }
    Y_out[(ulong)tok * (ulong)M + (ulong)row] = s;
}

// ============================================================================
// 3. DFLASH2 PURE INT8 W8A8_G32 XMX DPAS (block_read8, 98.2-100.1 GB/s, 0 err)
//    W_qs: [M/16][K/32][8][16] uint32 SoA | W_sc: [M/16][K/32][16] half
//    X_q8: [N][K/32][16] ushort (unified sequential) | X_sc: float* (sc_stride=1) or float2* (sc_stride=2)
//    Groups: ((M + 63) / 64, 1, 1), Local: (64, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_dense_w8a8_dpas_nt1(
        const __global uint   * restrict W_qs,
        const __global half   * restrict W_sc,
        const __global ushort * restrict X_q8,
        const __global float  * restrict X_sc,
        __global float        * restrict Y,
        int M,
        int K,
        int tok_off,
        int sc_stride) {
    const int tile = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int row  = tile * 16 + lane;
    if (row >= M) return;

    const uint G   = (uint)(K >> 5);
    const ulong Kh = (ulong)G * 16UL;
    const __global uint   * wq = W_qs + (ulong)tile * (ulong)G * 128UL;
    const __global half   * ws = W_sc + (ulong)tile * (ulong)G * 16UL;
    const __global ushort * xq = X_q8 + (ulong)tok_off * Kh;
    const __global float  * xs = X_sc + (ulong)tok_off * (ulong)G * (ulong)sc_stride;

    float acc = 0.0f;
    for (uint g = 0u; g < G; ++g) {
        const int8  b  = as_int8(intel_sub_group_block_read8(wq + (ulong)g * 128UL));
        const float dw = convert_float(ws[(ulong)g * 16UL + (ulong)lane]);
        const short a  = as_short(xq[(ulong)g * 16UL + (ulong)lane]);
        const int idot = intel_sub_group_i8_i8_matrix_mad_k32(a, b, 0);
        acc += dw * xs[(ulong)g * (ulong)sc_stride] * (float)idot;
    }
    Y[(ulong)tok_off * (ulong)M + (ulong)row] = acc;
}

#define XE2_DEF_W8A8_DPAS_M4(KNAME, NT) \
__attribute__((intel_reqd_sub_group_size(16))) \
__attribute__((reqd_work_group_size(64, 1, 1))) \
__kernel void KNAME( \
        const __global uint   * restrict W_qs, \
        const __global half   * restrict W_sc, \
        const __global ushort * restrict X_q8, \
        const __global float  * restrict X_sc, \
        __global float        * restrict Y, \
        int M, \
        int K, \
        int tok_off, \
        int sc_stride) { \
    const int tile = (int)get_group_id(0) * 4 + (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int row  = tile * 16 + lane; \
    if (row >= M) return; \
    const uint G    = (uint)(K >> 5); \
    const ulong Kh  = (ulong)G * 16UL; \
    const ulong gSt = (ulong)G * (ulong)sc_stride; \
    const __global uint   * wq = W_qs + (ulong)tile * (ulong)G * 128UL; \
    const __global half   * ws = W_sc + (ulong)tile * (ulong)G * 16UL; \
    const __global ushort * xq = X_q8 + (ulong)tok_off * Kh; \
    const __global float  * xs = X_sc + (ulong)tok_off * gSt; \
    float4 acc = (float4)(0.0f); \
    for (uint g = 0u; g < G; ++g) { \
        const int8  b  = as_int8(intel_sub_group_block_read8(wq + (ulong)g * 128UL)); \
        const float dw = convert_float(ws[(ulong)g * 16UL + (ulong)lane]); \
        const ulong kb = (ulong)g * 16UL + (ulong)lane; \
        const short4 a = (short4)( \
            as_short(xq[0UL * Kh + kb]), as_short(xq[1UL * Kh + kb]), \
            (NT > 2) ? as_short(xq[2UL * Kh + kb]) : (short)0, \
            (NT > 3) ? as_short(xq[3UL * Kh + kb]) : (short)0); \
        const int4 idot = intel_sub_group_i8_i8_matrix_mad_k32(a, b, (int4)(0)); \
        const ulong gs = (ulong)g * (ulong)sc_stride; \
        acc.s0 += dw * xs[0UL * gSt + gs] * (float)idot.s0; \
        acc.s1 += dw * xs[1UL * gSt + gs] * (float)idot.s1; \
        if (NT > 2) acc.s2 += dw * xs[2UL * gSt + gs] * (float)idot.s2; \
        if (NT > 3) acc.s3 += dw * xs[3UL * gSt + gs] * (float)idot.s3; \
    } \
    const ulong yb = (ulong)tok_off * (ulong)M + (ulong)row; \
    Y[yb + 0UL * (ulong)M] = acc.s0; Y[yb + 1UL * (ulong)M] = acc.s1; \
    if (NT > 2) Y[yb + 2UL * (ulong)M] = acc.s2; \
    if (NT > 3) Y[yb + 3UL * (ulong)M] = acc.s3; \
}

XE2_DEF_W8A8_DPAS_M4(xe2_dense_w8a8_dpas_nt2, 2)
XE2_DEF_W8A8_DPAS_M4(xe2_dense_w8a8_dpas_nt3, 3)
XE2_DEF_W8A8_DPAS_M4(xe2_dense_w8a8_dpas_nt4, 4)

#define XE2_DEF_W8A8_DPAS_M8(KNAME, NT) \
__attribute__((intel_reqd_sub_group_size(16))) \
__attribute__((reqd_work_group_size(64, 1, 1))) \
__kernel void KNAME( \
        const __global uint   * restrict W_qs, \
        const __global half   * restrict W_sc, \
        const __global ushort * restrict X_q8, \
        const __global float  * restrict X_sc, \
        __global float        * restrict Y, \
        int M, \
        int K, \
        int tok_off, \
        int sc_stride) { \
    const int tile = (int)get_group_id(0) * 4 + (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int row  = tile * 16 + lane; \
    if (row >= M) return; \
    const uint G    = (uint)(K >> 5); \
    const ulong Kh  = (ulong)G * 16UL; \
    const ulong gSt = (ulong)G * (ulong)sc_stride; \
    const __global uint   * wq = W_qs + (ulong)tile * (ulong)G * 128UL; \
    const __global half   * ws = W_sc + (ulong)tile * (ulong)G * 16UL; \
    const __global ushort * xq = X_q8 + (ulong)tok_off * Kh; \
    const __global float  * xs = X_sc + (ulong)tok_off * gSt; \
    float8 acc = (float8)(0.0f); \
    for (uint g = 0u; g < G; ++g) { \
        const int8  b  = as_int8(intel_sub_group_block_read8(wq + (ulong)g * 128UL)); \
        const float dw = convert_float(ws[(ulong)g * 16UL + (ulong)lane]); \
        const ulong kb = (ulong)g * 16UL + (ulong)lane; \
        const short8 a = (short8)( \
            as_short(xq[0UL*Kh+kb]), as_short(xq[1UL*Kh+kb]), \
            as_short(xq[2UL*Kh+kb]), as_short(xq[3UL*Kh+kb]), \
            as_short(xq[4UL*Kh+kb]), \
            (NT > 5) ? as_short(xq[5UL*Kh+kb]) : (short)0, \
            (NT > 6) ? as_short(xq[6UL*Kh+kb]) : (short)0, \
            (NT > 7) ? as_short(xq[7UL*Kh+kb]) : (short)0); \
        const int8 idot = intel_sub_group_i8_i8_matrix_mad_k32(a, b, (int8)(0)); \
        const ulong gs = (ulong)g * (ulong)sc_stride; \
        acc.s0 += dw * xs[0UL * gSt + gs] * (float)idot.s0; \
        acc.s1 += dw * xs[1UL * gSt + gs] * (float)idot.s1; \
        acc.s2 += dw * xs[2UL * gSt + gs] * (float)idot.s2; \
        acc.s3 += dw * xs[3UL * gSt + gs] * (float)idot.s3; \
        acc.s4 += dw * xs[4UL * gSt + gs] * (float)idot.s4; \
        if (NT > 5) acc.s5 += dw * xs[5UL * gSt + gs] * (float)idot.s5; \
        if (NT > 6) acc.s6 += dw * xs[6UL * gSt + gs] * (float)idot.s6; \
        if (NT > 7) acc.s7 += dw * xs[7UL * gSt + gs] * (float)idot.s7; \
    } \
    const ulong yb = (ulong)tok_off * (ulong)M + (ulong)row; \
    Y[yb+0UL*(ulong)M]=acc.s0; Y[yb+1UL*(ulong)M]=acc.s1; Y[yb+2UL*(ulong)M]=acc.s2; Y[yb+3UL*(ulong)M]=acc.s3; \
    Y[yb+4UL*(ulong)M]=acc.s4; \
    if (NT > 5) Y[yb+5UL*(ulong)M]=acc.s5; \
    if (NT > 6) Y[yb+6UL*(ulong)M]=acc.s6; \
    if (NT > 7) Y[yb+7UL*(ulong)M]=acc.s7; \
}

XE2_DEF_W8A8_DPAS_M8(xe2_dense_w8a8_dpas_nt5, 5)
XE2_DEF_W8A8_DPAS_M8(xe2_dense_w8a8_dpas_nt6, 6)
XE2_DEF_W8A8_DPAS_M8(xe2_dense_w8a8_dpas_nt7, 7)
XE2_DEF_W8A8_DPAS_M8(xe2_dense_w8a8_dpas_nt8, 8)

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_dense_w8a8_dpas_nt16(
        const __global uint   * restrict W_qs,
        const __global half   * restrict W_sc,
        const __global ushort * restrict X_q8,
        const __global float  * restrict X_sc,
        __global float        * restrict Y,
        int M,
        int K,
        int tok_off,
        int sc_stride) {
    const int tile = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int row  = tile * 16 + lane;
    if (row >= M) return;

    const uint G    = (uint)(K >> 5);
    const ulong Kh  = (ulong)G * 16UL;
    const ulong gSt = (ulong)G * (ulong)sc_stride;
    const __global uint   * wq = W_qs + (ulong)tile * (ulong)G * 128UL;
    const __global half   * ws = W_sc + (ulong)tile * (ulong)G * 16UL;
    const __global ushort * xq = X_q8 + (ulong)tok_off * Kh;
    const __global float  * xs = X_sc + (ulong)tok_off * gSt;

    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);
    for (uint g = 0u; g < G; ++g) {
        const int8  b  = as_int8(intel_sub_group_block_read8(wq + (ulong)g * 128UL));
        const float dw = convert_float(ws[(ulong)g * 16UL + (ulong)lane]);
        const ulong kb = (ulong)g * 16UL + (ulong)lane;
        const short8 a0 = (short8)(
            as_short(xq[0UL*Kh+kb]), as_short(xq[1UL*Kh+kb]), as_short(xq[2UL*Kh+kb]), as_short(xq[3UL*Kh+kb]),
            as_short(xq[4UL*Kh+kb]), as_short(xq[5UL*Kh+kb]), as_short(xq[6UL*Kh+kb]), as_short(xq[7UL*Kh+kb]));
        const short8 a1 = (short8)(
            as_short(xq[ 8UL*Kh+kb]), as_short(xq[ 9UL*Kh+kb]), as_short(xq[10UL*Kh+kb]), as_short(xq[11UL*Kh+kb]),
            as_short(xq[12UL*Kh+kb]), as_short(xq[13UL*Kh+kb]), as_short(xq[14UL*Kh+kb]), as_short(xq[15UL*Kh+kb]));
        const int8 id0 = intel_sub_group_i8_i8_matrix_mad_k32(a0, b, (int8)(0));
        const int8 id1 = intel_sub_group_i8_i8_matrix_mad_k32(a1, b, (int8)(0));
        const ulong gs = (ulong)g * (ulong)sc_stride;
        acc0.s0 += dw*xs[ 0UL*gSt+gs]*(float)id0.s0; acc0.s1 += dw*xs[ 1UL*gSt+gs]*(float)id0.s1;
        acc0.s2 += dw*xs[ 2UL*gSt+gs]*(float)id0.s2; acc0.s3 += dw*xs[ 3UL*gSt+gs]*(float)id0.s3;
        acc0.s4 += dw*xs[ 4UL*gSt+gs]*(float)id0.s4; acc0.s5 += dw*xs[ 5UL*gSt+gs]*(float)id0.s5;
        acc0.s6 += dw*xs[ 6UL*gSt+gs]*(float)id0.s6; acc0.s7 += dw*xs[ 7UL*gSt+gs]*(float)id0.s7;
        acc1.s0 += dw*xs[ 8UL*gSt+gs]*(float)id1.s0; acc1.s1 += dw*xs[ 9UL*gSt+gs]*(float)id1.s1;
        acc1.s2 += dw*xs[10UL*gSt+gs]*(float)id1.s2; acc1.s3 += dw*xs[11UL*gSt+gs]*(float)id1.s3;
        acc1.s4 += dw*xs[12UL*gSt+gs]*(float)id1.s4; acc1.s5 += dw*xs[13UL*gSt+gs]*(float)id1.s5;
        acc1.s6 += dw*xs[14UL*gSt+gs]*(float)id1.s6; acc1.s7 += dw*xs[15UL*gSt+gs]*(float)id1.s7;
    }
    const ulong yb = (ulong)tok_off * (ulong)M + (ulong)row;
    Y[yb+ 0UL*(ulong)M]=acc0.s0; Y[yb+ 1UL*(ulong)M]=acc0.s1; Y[yb+ 2UL*(ulong)M]=acc0.s2; Y[yb+ 3UL*(ulong)M]=acc0.s3;
    Y[yb+ 4UL*(ulong)M]=acc0.s4; Y[yb+ 5UL*(ulong)M]=acc0.s5; Y[yb+ 6UL*(ulong)M]=acc0.s6; Y[yb+ 7UL*(ulong)M]=acc0.s7;
    Y[yb+ 8UL*(ulong)M]=acc1.s0; Y[yb+ 9UL*(ulong)M]=acc1.s1; Y[yb+10UL*(ulong)M]=acc1.s2; Y[yb+11UL*(ulong)M]=acc1.s3;
    Y[yb+12UL*(ulong)M]=acc1.s4; Y[yb+13UL*(ulong)M]=acc1.s5; Y[yb+14UL*(ulong)M]=acc1.s6; Y[yb+15UL*(ulong)M]=acc1.s7;
}

// ============================================================================
// 4. SMALL F16 VNNI-16 XMX DPAS (router [256,2048], gdn_ba [64,2048], DF2 conv_proj/sel_hidden)
//    W_vnni: [M/16][K/16][8][16] uint32 (block_read8) | X: [N, K] FP32 -> convert_half_rte
//    Unified K=16 DPAS accumulation order across ALL NT=1..8 -> bit-exact BATCH == SEQ!
//    Groups: ((M + 63) / 64, 1, 1), Local: (64, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_matvec_f16_dpas_nt1(
        const __global uint  * restrict W_vnni, // [M/16][K/16][8][16] u32
        const __global float * restrict X,      // [N][K] F32
        __global float       * restrict Y,      // [N][M] F32
        int M,
        int K,
        int tok_off) {
    const int tile = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int row  = tile * 16 + lane;
    if (row >= M) return;

    const uint kt_tot = (uint)(K >> 4);
    const __global uint  * wp = W_vnni + (ulong)tile * (ulong)kt_tot * 128UL;
    const __global float * xp = X + (ulong)tok_off * (ulong)K;

    float acc = 0.0f;
    for (uint kt = 0u; kt < kt_tot; ++kt) {
        const int8  b = as_int8(intel_sub_group_block_read8(wp + (ulong)kt * 128UL));
        const short a = as_short(convert_half_rte(xp[(ulong)kt * 16UL + (ulong)lane]));
        acc = intel_sub_group_f16_f16_matrix_mad_k16(a, b, acc);
    }
    Y[(ulong)tok_off * (ulong)M + (ulong)row] = acc;
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_matvec_f16_dpas_nt4(
        const __global uint  * restrict W_vnni,
        const __global float * restrict X,
        __global float       * restrict Y,
        int M,
        int K,
        int tok_off,
        int nt) { // 1..4 active tokens (zero-padded M=4 DPAS)
    const int tile = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int row  = tile * 16 + lane;
    if (row >= M) return;

    const uint kt_tot = (uint)(K >> 4);
    const __global uint  * wp = W_vnni + (ulong)tile * (ulong)kt_tot * 128UL;
    const __global float * xp = X + (ulong)tok_off * (ulong)K;

    float4 acc = (float4)(0.0f);
    for (uint kt = 0u; kt < kt_tot; ++kt) {
        const int8 b = as_int8(intel_sub_group_block_read8(wp + (ulong)kt * 128UL));
        const ulong kb = (ulong)kt * 16UL + (ulong)lane;
        const short4 a = (short4)(
            (0 < nt) ? as_short(convert_half_rte(xp[0UL * (ulong)K + kb])) : (short)0,
            (1 < nt) ? as_short(convert_half_rte(xp[1UL * (ulong)K + kb])) : (short)0,
            (2 < nt) ? as_short(convert_half_rte(xp[2UL * (ulong)K + kb])) : (short)0,
            (3 < nt) ? as_short(convert_half_rte(xp[3UL * (ulong)K + kb])) : (short)0);
        acc = intel_sub_group_f16_f16_matrix_mad_k16(a, b, acc);
    }
    const ulong yb = (ulong)tok_off * (ulong)M + (ulong)row;
    if (0 < nt) Y[yb + 0UL * (ulong)M] = acc.s0;
    if (1 < nt) Y[yb + 1UL * (ulong)M] = acc.s1;
    if (2 < nt) Y[yb + 2UL * (ulong)M] = acc.s2;
    if (3 < nt) Y[yb + 3UL * (ulong)M] = acc.s3;
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_matvec_f16_dpas_nt8(
        const __global uint  * restrict W_vnni,
        const __global float * restrict X,
        __global float       * restrict Y,
        int M,
        int K,
        int tok_off,
        int nt) { // 1..8 active tokens (zero-padded M=8 DPAS)
    const int tile = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int row  = tile * 16 + lane;
    if (row >= M) return;

    const uint kt_tot = (uint)(K >> 4);
    const __global uint  * wp = W_vnni + (ulong)tile * (ulong)kt_tot * 128UL;
    const __global float * xp = X + (ulong)tok_off * (ulong)K;

    float8 acc = (float8)(0.0f);
    for (uint kt = 0u; kt < kt_tot; ++kt) {
        const int8 b = as_int8(intel_sub_group_block_read8(wp + (ulong)kt * 128UL));
        const ulong kb = (ulong)kt * 16UL + (ulong)lane;
        const short8 a = (short8)(
            (0 < nt) ? as_short(convert_half_rte(xp[0UL*(ulong)K+kb])) : (short)0,
            (1 < nt) ? as_short(convert_half_rte(xp[1UL*(ulong)K+kb])) : (short)0,
            (2 < nt) ? as_short(convert_half_rte(xp[2UL*(ulong)K+kb])) : (short)0,
            (3 < nt) ? as_short(convert_half_rte(xp[3UL*(ulong)K+kb])) : (short)0,
            (4 < nt) ? as_short(convert_half_rte(xp[4UL*(ulong)K+kb])) : (short)0,
            (5 < nt) ? as_short(convert_half_rte(xp[5UL*(ulong)K+kb])) : (short)0,
            (6 < nt) ? as_short(convert_half_rte(xp[6UL*(ulong)K+kb])) : (short)0,
            (7 < nt) ? as_short(convert_half_rte(xp[7UL*(ulong)K+kb])) : (short)0);
        acc = intel_sub_group_f16_f16_matrix_mad_k16(a, b, acc);
    }
    const ulong yb = (ulong)tok_off * (ulong)M + (ulong)row;
    if (0 < nt) Y[yb+0UL*(ulong)M]=acc.s0; if (1 < nt) Y[yb+1UL*(ulong)M]=acc.s1;
    if (2 < nt) Y[yb+2UL*(ulong)M]=acc.s2; if (3 < nt) Y[yb+3UL*(ulong)M]=acc.s3;
    if (4 < nt) Y[yb+4UL*(ulong)M]=acc.s4; if (5 < nt) Y[yb+5UL*(ulong)M]=acc.s5;
    if (6 < nt) Y[yb+6UL*(ulong)M]=acc.s6; if (7 < nt) Y[yb+7UL*(ulong)M]=acc.s7;
}

// ============================================================================
// 4B. SPLIT-K SMALL F16 VNNI-16 XMX DPAS (gdn_ba [64,2048] SK=16, router [256,2048] SK=8,
//     DF2 conv_proj [512,2048] SK=4, DF2 sel_hidden [256,2048] SK=8)
//     Writes deterministic partial buffer Y_part[SK][N_tot][M] (zero atomicAdd).
//     Fixed SK per matrix across N=1..16 -> 100% bit-exact BATCH == SEQ!
//     Groups: ((M + 63) / 64, SK, 1), Local: (64, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_matvec_f16_splitk_dpas_nt1(
        const __global uint  * restrict W_vnni, // [M/16][K/16][8][16] u32
        const __global float * restrict X,      // [N_tot][K] F32
        __global float       * restrict Y_part, // [SK][N_tot][M] F32
        int M,
        int K,
        int N_tot,
        int tok_off,
        int SK) {
    const int tile = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int sk   = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    const int row  = tile * 16 + lane;
    if (row >= M) return;

    const uint kt_tot   = (uint)(K >> 4);
    const uint kt_chunk = (kt_tot + (uint)SK - 1u) / (uint)SK;
    const uint kt0      = (uint)sk * kt_chunk;
    const uint kt1      = min(kt0 + kt_chunk, kt_tot);
    const __global uint  * wp = W_vnni + (ulong)tile * (ulong)kt_tot * 128UL;
    const __global float * xp = X + (ulong)tok_off * (ulong)K;

    float acc = 0.0f;
    for (uint kt = kt0; kt < kt1; ++kt) {
        const int8  b = as_int8(intel_sub_group_block_read8(wp + (ulong)kt * 128UL));
        const short a = as_short(convert_half_rte(xp[(ulong)kt * 16UL + (ulong)lane]));
        acc = intel_sub_group_f16_f16_matrix_mad_k16(a, b, acc);
    }
    Y_part[((ulong)sk * (ulong)N_tot + (ulong)tok_off) * (ulong)M + (ulong)row] = acc;
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_matvec_f16_splitk_dpas_nt4(
        const __global uint  * restrict W_vnni,
        const __global float * restrict X,
        __global float       * restrict Y_part,
        int M,
        int K,
        int N_tot,
        int tok_off,
        int nt,
        int SK) {
    const int tile = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int sk   = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    const int row  = tile * 16 + lane;
    if (row >= M) return;

    const uint kt_tot   = (uint)(K >> 4);
    const uint kt_chunk = (kt_tot + (uint)SK - 1u) / (uint)SK;
    const uint kt0      = (uint)sk * kt_chunk;
    const uint kt1      = min(kt0 + kt_chunk, kt_tot);
    const __global uint  * wp = W_vnni + (ulong)tile * (ulong)kt_tot * 128UL;
    const __global float * xp = X + (ulong)tok_off * (ulong)K;

    float4 acc = (float4)(0.0f);
    for (uint kt = kt0; kt < kt1; ++kt) {
        const int8 b = as_int8(intel_sub_group_block_read8(wp + (ulong)kt * 128UL));
        const ulong kb = (ulong)kt * 16UL + (ulong)lane;
        const short4 a = (short4)(
            (0 < nt) ? as_short(convert_half_rte(xp[0UL * (ulong)K + kb])) : (short)0,
            (1 < nt) ? as_short(convert_half_rte(xp[1UL * (ulong)K + kb])) : (short)0,
            (2 < nt) ? as_short(convert_half_rte(xp[2UL * (ulong)K + kb])) : (short)0,
            (3 < nt) ? as_short(convert_half_rte(xp[3UL * (ulong)K + kb])) : (short)0);
        acc = intel_sub_group_f16_f16_matrix_mad_k16(a, b, acc);
    }
    const ulong yb = ((ulong)sk * (ulong)N_tot + (ulong)tok_off) * (ulong)M + (ulong)row;
    if (0 < nt) Y_part[yb + 0UL * (ulong)M] = acc.s0;
    if (1 < nt) Y_part[yb + 1UL * (ulong)M] = acc.s1;
    if (2 < nt) Y_part[yb + 2UL * (ulong)M] = acc.s2;
    if (3 < nt) Y_part[yb + 3UL * (ulong)M] = acc.s3;
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_matvec_f16_splitk_dpas_nt8(
        const __global uint  * restrict W_vnni,
        const __global float * restrict X,
        __global float       * restrict Y_part,
        int M,
        int K,
        int N_tot,
        int tok_off,
        int nt,
        int SK) {
    const int tile = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int sk   = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    const int row  = tile * 16 + lane;
    if (row >= M) return;

    const uint kt_tot   = (uint)(K >> 4);
    const uint kt_chunk = (kt_tot + (uint)SK - 1u) / (uint)SK;
    const uint kt0      = (uint)sk * kt_chunk;
    const uint kt1      = min(kt0 + kt_chunk, kt_tot);
    const __global uint  * wp = W_vnni + (ulong)tile * (ulong)kt_tot * 128UL;
    const __global float * xp = X + (ulong)tok_off * (ulong)K;

    float8 acc = (float8)(0.0f);
    for (uint kt = kt0; kt < kt1; ++kt) {
        const int8 b = as_int8(intel_sub_group_block_read8(wp + (ulong)kt * 128UL));
        const ulong kb = (ulong)kt * 16UL + (ulong)lane;
        const short8 a = (short8)(
            (0 < nt) ? as_short(convert_half_rte(xp[0UL*(ulong)K+kb])) : (short)0,
            (1 < nt) ? as_short(convert_half_rte(xp[1UL*(ulong)K+kb])) : (short)0,
            (2 < nt) ? as_short(convert_half_rte(xp[2UL*(ulong)K+kb])) : (short)0,
            (3 < nt) ? as_short(convert_half_rte(xp[3UL*(ulong)K+kb])) : (short)0,
            (4 < nt) ? as_short(convert_half_rte(xp[4UL*(ulong)K+kb])) : (short)0,
            (5 < nt) ? as_short(convert_half_rte(xp[5UL*(ulong)K+kb])) : (short)0,
            (6 < nt) ? as_short(convert_half_rte(xp[6UL*(ulong)K+kb])) : (short)0,
            (7 < nt) ? as_short(convert_half_rte(xp[7UL*(ulong)K+kb])) : (short)0);
        acc = intel_sub_group_f16_f16_matrix_mad_k16(a, b, acc);
    }
    const ulong yb = ((ulong)sk * (ulong)N_tot + (ulong)tok_off) * (ulong)M + (ulong)row;
    if (0 < nt) Y_part[yb+0UL*(ulong)M]=acc.s0; if (1 < nt) Y_part[yb+1UL*(ulong)M]=acc.s1;
    if (2 < nt) Y_part[yb+2UL*(ulong)M]=acc.s2; if (3 < nt) Y_part[yb+3UL*(ulong)M]=acc.s3;
    if (4 < nt) Y_part[yb+4UL*(ulong)M]=acc.s4; if (5 < nt) Y_part[yb+5UL*(ulong)M]=acc.s5;
    if (6 < nt) Y_part[yb+6UL*(ulong)M]=acc.s6; if (7 < nt) Y_part[yb+7UL*(ulong)M]=acc.s7;
}

// ============================================================================
// 5. PREFILL N=64 FP16 2D-BLOCK-IO XMX DPAS (mod_256grf: +46..52% over block_read8!)
//    A_f16: [N_chunk, K] half (as ushort) | W_vnni: [M/16][K/16][8][16] u32
//    Each SIMD16 subgroup computes 32 rows (N) x 32 cols (M_out) via 4x2 DPAS tiles.
//    Groups: ((M + 127) / 128, (N_chunk + 31) / 32, 1), Local: (64, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xe2_prefill_f32_to_f16(
        const __global float * restrict src,
        __global ushort      * restrict dst,
        int n_elems) {
    const int i = (int)get_global_id(0);
    if (i < n_elems) {
        dst[i] = as_ushort(convert_half_rte(src[i]));
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_prefill_f16_2dblk_n64(
        const __global ushort * restrict A_f16,  // [N_chunk, K]
        const __global uint   * restrict W_vnni, // [M/16][K/16][8][16] u32
        __global float        * restrict Y,      // [N_chunk, M]
        int M,
        int K,
        int N_chunk) {
    const int tile_pair = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int n_base    = (int)get_group_id(1) * 32;
    const int tile0     = tile_pair * 2;
    const int tile1     = tile0 + 1;
    const int lane      = (int)get_sub_group_local_id();
    const int col0      = tile0 * 16 + lane;
    const int col1      = tile1 * 16 + lane;
    if (col0 >= M) return;

    const bool has_t1 = (tile1 * 16 < M);
    const uint kt_tot = (uint)(K >> 4);
    const __global uint * w0 = W_vnni + (ulong)tile0 * (ulong)kt_tot * 128UL;
    const __global uint * w1 = has_t1 ? (W_vnni + (ulong)tile1 * (ulong)kt_tot * 128UL) : w0;

    const int a_w     = K * 2;
    const int a_h     = N_chunk;
    const int a_pitch = K * 2;

    float8 c00=(float8)(0.0f), c10=(float8)(0.0f), c20=(float8)(0.0f), c30=(float8)(0.0f);
    float8 c01=(float8)(0.0f), c11=(float8)(0.0f), c21=(float8)(0.0f), c31=(float8)(0.0f);

    for (uint kt = 0u; kt < kt_tot; ++kt) {
        const int8 b0 = as_int8(intel_sub_group_block_read8(w0 + (ulong)kt * 128UL));
        const int8 b1 = as_int8(intel_sub_group_block_read8(w1 + (ulong)kt * 128UL));
        ushort8 ua0, ua1, ua2, ua3;
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)A_f16, a_w, a_h, a_pitch, (int2)((int)(kt * 16u), n_base +  0), (__private ushort *)&ua0);
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)A_f16, a_w, a_h, a_pitch, (int2)((int)(kt * 16u), n_base +  8), (__private ushort *)&ua1);
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)A_f16, a_w, a_h, a_pitch, (int2)((int)(kt * 16u), n_base + 16), (__private ushort *)&ua2);
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)A_f16, a_w, a_h, a_pitch, (int2)((int)(kt * 16u), n_base + 24), (__private ushort *)&ua3);
        c00 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(ua0), b0, c00);
        c10 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(ua1), b0, c10);
        c20 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(ua2), b0, c20);
        c30 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(ua3), b0, c30);
        c01 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(ua0), b1, c01);
        c11 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(ua1), b1, c11);
        c21 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(ua2), b1, c21);
        c31 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(ua3), b1, c31);
    }

    #define XE2_ST8_SAFE(C, R, COL) \
        if (n_base+(R)+0 < N_chunk) Y[(ulong)(n_base+(R)+0)*(ulong)M+(ulong)(COL)] = C.s0; \
        if (n_base+(R)+1 < N_chunk) Y[(ulong)(n_base+(R)+1)*(ulong)M+(ulong)(COL)] = C.s1; \
        if (n_base+(R)+2 < N_chunk) Y[(ulong)(n_base+(R)+2)*(ulong)M+(ulong)(COL)] = C.s2; \
        if (n_base+(R)+3 < N_chunk) Y[(ulong)(n_base+(R)+3)*(ulong)M+(ulong)(COL)] = C.s3; \
        if (n_base+(R)+4 < N_chunk) Y[(ulong)(n_base+(R)+4)*(ulong)M+(ulong)(COL)] = C.s4; \
        if (n_base+(R)+5 < N_chunk) Y[(ulong)(n_base+(R)+5)*(ulong)M+(ulong)(COL)] = C.s5; \
        if (n_base+(R)+6 < N_chunk) Y[(ulong)(n_base+(R)+6)*(ulong)M+(ulong)(COL)] = C.s6; \
        if (n_base+(R)+7 < N_chunk) Y[(ulong)(n_base+(R)+7)*(ulong)M+(ulong)(COL)] = C.s7;

    XE2_ST8_SAFE(c00,  0, col0); XE2_ST8_SAFE(c10,  8, col0);
    XE2_ST8_SAFE(c20, 16, col0); XE2_ST8_SAFE(c30, 24, col0);
    if (col1 < M) {
        XE2_ST8_SAFE(c01,  0, col1); XE2_ST8_SAFE(c11,  8, col1);
        XE2_ST8_SAFE(c21, 16, col1); XE2_ST8_SAFE(c31, 24, col1);
    }
    #undef XE2_ST8_SAFE
}

// ============================================================================
// 5b. PREFILL N=64 W4A8_G32 2D-BLOCK-IO XMX DPAS (mod_256grf: zero dequant!)
//     Reads unified sequential X_q8 [N_chunk, K/32, 16] ushort directly via
//     intel_sub_group_2d_block_read_16b_8r16x1c (row width = K bytes = K/2 ushorts,
//     each 8r16x1c fetch loads 8 tokens x 32 int8 = exact 1 G32 group in 1 send!).
//     Each SIMD16 subgroup computes 32 tokens x 32 rows (4x2 M=8 DPAS tiles),
//     reusing each block_read4 weight tile across 32 tokens & each X_q8 tile across 2 W tiles!
//     Groups: ((M + 127) / 128, (N_chunk + 31) / 32, 1), Local: (64, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_prefill_w4a8_2dblk_n64(
        const __global uint   * restrict W_qs,   // [M/16][K/32][4][16] u32 SoA
        const __global half   * restrict W_sc,   // [M/16][K/32][16] half
        const __global ushort * restrict X_q8,   // [N_chunk][K/32][16] ushort (row pitch = K B)
        const __global float2 * restrict X_ds,   // [N_chunk][K/32] float2
        __global float        * restrict Y,      // [N_chunk][M]
        int M,
        int K,
        int N_chunk) {
    const int tile_pair = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int n_base    = (int)get_group_id(1) * 32;
    const int tile0     = tile_pair * 2;
    const int tile1     = tile0 + 1;
    const int lane      = (int)get_sub_group_local_id();
    const int col0      = tile0 * 16 + lane;
    const int col1      = tile1 * 16 + lane;
    if (col0 >= M) return;

    const bool has_t1 = (tile1 * 16 < M);
    const uint G      = (uint)(K >> 5);
    const __global uint * wq0 = W_qs + (ulong)tile0 * (ulong)G * 64UL;
    const __global half * ws0 = W_sc + (ulong)tile0 * (ulong)G * 16UL;
    const __global uint * wq1 = has_t1 ? (W_qs + (ulong)tile1 * (ulong)G * 64UL) : wq0;
    const __global half * ws1 = has_t1 ? (W_sc + (ulong)tile1 * (ulong)G * 16UL) : ws0;

    const int a_w     = K; // (K/2) ushorts * 2 B = K bytes
    const int a_h     = N_chunk;
    const int a_pitch = K;

    float8 c00=(float8)(0.0f), c10=(float8)(0.0f), c20=(float8)(0.0f), c30=(float8)(0.0f);
    float8 c01=(float8)(0.0f), c11=(float8)(0.0f), c21=(float8)(0.0f), c31=(float8)(0.0f);

    #define XE2_ACC8_W4_1(C, A_IN, B_IN, DW, RBASE) \
        { \
            const int8 _id = intel_sub_group_i8_i4_matrix_mad_k32((A_IN), (B_IN), (int8)(0)); \
            const int _r0 = n_base + (RBASE); \
            if (_r0 + 0 < N_chunk) C.s0 = fma((DW) * X_ds[(ulong)(_r0+0)*(ulong)G+g].x, (float)_id.s0, C.s0); \
            if (_r0 + 1 < N_chunk) C.s1 = fma((DW) * X_ds[(ulong)(_r0+1)*(ulong)G+g].x, (float)_id.s1, C.s1); \
            if (_r0 + 2 < N_chunk) C.s2 = fma((DW) * X_ds[(ulong)(_r0+2)*(ulong)G+g].x, (float)_id.s2, C.s2); \
            if (_r0 + 3 < N_chunk) C.s3 = fma((DW) * X_ds[(ulong)(_r0+3)*(ulong)G+g].x, (float)_id.s3, C.s3); \
            if (_r0 + 4 < N_chunk) C.s4 = fma((DW) * X_ds[(ulong)(_r0+4)*(ulong)G+g].x, (float)_id.s4, C.s4); \
            if (_r0 + 5 < N_chunk) C.s5 = fma((DW) * X_ds[(ulong)(_r0+5)*(ulong)G+g].x, (float)_id.s5, C.s5); \
            if (_r0 + 6 < N_chunk) C.s6 = fma((DW) * X_ds[(ulong)(_r0+6)*(ulong)G+g].x, (float)_id.s6, C.s6); \
            if (_r0 + 7 < N_chunk) C.s7 = fma((DW) * X_ds[(ulong)(_r0+7)*(ulong)G+g].x, (float)_id.s7, C.s7); \
        }

    for (uint g = 0u; g < G; ++g) {
        ushort8 ua0, ua1, ua2, ua3;
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)X_q8, a_w, a_h, a_pitch, (int2)((int)(g * 16u), n_base +  0), (__private ushort *)&ua0);
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)X_q8, a_w, a_h, a_pitch, (int2)((int)(g * 16u), n_base +  8), (__private ushort *)&ua1);
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)X_q8, a_w, a_h, a_pitch, (int2)((int)(g * 16u), n_base + 16), (__private ushort *)&ua2);
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)X_q8, a_w, a_h, a_pitch, (int2)((int)(g * 16u), n_base + 24), (__private ushort *)&ua3);

        {
            const int4  b0  = as_int4(intel_sub_group_block_read4(wq0 + (ulong)g * 64UL));
            const float dw0 = convert_float(ws0[(ulong)g * 16UL + (ulong)lane]);
            XE2_ACC8_W4_1(c00, as_short8(ua0), b0, dw0,  0);
            XE2_ACC8_W4_1(c10, as_short8(ua1), b0, dw0,  8);
            XE2_ACC8_W4_1(c20, as_short8(ua2), b0, dw0, 16);
            XE2_ACC8_W4_1(c30, as_short8(ua3), b0, dw0, 24);
        }
        {
            const int4  b1  = as_int4(intel_sub_group_block_read4(wq1 + (ulong)g * 64UL));
            const float dw1 = convert_float(ws1[(ulong)g * 16UL + (ulong)lane]);
            XE2_ACC8_W4_1(c01, as_short8(ua0), b1, dw1,  0);
            XE2_ACC8_W4_1(c11, as_short8(ua1), b1, dw1,  8);
            XE2_ACC8_W4_1(c21, as_short8(ua2), b1, dw1, 16);
            XE2_ACC8_W4_1(c31, as_short8(ua3), b1, dw1, 24);
        }
    }
    #undef XE2_ACC8_W4_1

    #define XE2_ST8_W4(C, R, COL) \
        if (n_base+(R)+0 < N_chunk) Y[(ulong)(n_base+(R)+0)*(ulong)M+(ulong)(COL)] = C.s0; \
        if (n_base+(R)+1 < N_chunk) Y[(ulong)(n_base+(R)+1)*(ulong)M+(ulong)(COL)] = C.s1; \
        if (n_base+(R)+2 < N_chunk) Y[(ulong)(n_base+(R)+2)*(ulong)M+(ulong)(COL)] = C.s2; \
        if (n_base+(R)+3 < N_chunk) Y[(ulong)(n_base+(R)+3)*(ulong)M+(ulong)(COL)] = C.s3; \
        if (n_base+(R)+4 < N_chunk) Y[(ulong)(n_base+(R)+4)*(ulong)M+(ulong)(COL)] = C.s4; \
        if (n_base+(R)+5 < N_chunk) Y[(ulong)(n_base+(R)+5)*(ulong)M+(ulong)(COL)] = C.s5; \
        if (n_base+(R)+6 < N_chunk) Y[(ulong)(n_base+(R)+6)*(ulong)M+(ulong)(COL)] = C.s6; \
        if (n_base+(R)+7 < N_chunk) Y[(ulong)(n_base+(R)+7)*(ulong)M+(ulong)(COL)] = C.s7;

    XE2_ST8_W4(c00,  0, col0); XE2_ST8_W4(c10,  8, col0);
    XE2_ST8_W4(c20, 16, col0); XE2_ST8_W4(c30, 24, col0);
    if (col1 < M) {
        XE2_ST8_W4(c01,  0, col1); XE2_ST8_W4(c11,  8, col1);
        XE2_ST8_W4(c21, 16, col1); XE2_ST8_W4(c31, 24, col1);
    }
    #undef XE2_ST8_W4
}

// ============================================================================
// 5c. PREFILL N=64 W8A8_G32 2D-BLOCK-IO XMX DPAS (DFlash2 prefill, mod_256grf!)
//     Groups: ((M + 127) / 128, (N_chunk + 31) / 32, 1), Local: (64, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_prefill_w8a8_2dblk_n64(
        const __global uint   * restrict W_qs,   // [M/16][K/32][8][16] u32 SoA
        const __global half   * restrict W_sc,   // [M/16][K/32][16] half
        const __global ushort * restrict X_q8,   // [N_chunk][K/32][16] ushort (row pitch = K B)
        const __global float  * restrict X_sc,   // float* (sc_stride=1) or float2* (sc_stride=2)
        __global float        * restrict Y,      // [N_chunk][M]
        int M,
        int K,
        int N_chunk,
        int sc_stride) {
    const int tile_pair = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int n_base    = (int)get_group_id(1) * 32;
    const int tile0     = tile_pair * 2;
    const int tile1     = tile0 + 1;
    const int lane      = (int)get_sub_group_local_id();
    const int col0      = tile0 * 16 + lane;
    const int col1      = tile1 * 16 + lane;
    if (col0 >= M) return;

    const bool has_t1 = (tile1 * 16 < M);
    const uint G      = (uint)(K >> 5);
    const ulong gSt   = (ulong)G * (ulong)sc_stride;
    const __global uint * wq0 = W_qs + (ulong)tile0 * (ulong)G * 128UL;
    const __global half * ws0 = W_sc + (ulong)tile0 * (ulong)G * 16UL;
    const __global uint * wq1 = has_t1 ? (W_qs + (ulong)tile1 * (ulong)G * 128UL) : wq0;
    const __global half * ws1 = has_t1 ? (W_sc + (ulong)tile1 * (ulong)G * 16UL) : ws0;

    const int a_w     = K;
    const int a_h     = N_chunk;
    const int a_pitch = K;

    float8 c00=(float8)(0.0f), c10=(float8)(0.0f), c20=(float8)(0.0f), c30=(float8)(0.0f);
    float8 c01=(float8)(0.0f), c11=(float8)(0.0f), c21=(float8)(0.0f), c31=(float8)(0.0f);

    #define XE2_ACC8_W8(C0, C1, ID0, ID1, DW0, DW1, RBASE) \
        { \
            const int _r0 = n_base + (RBASE); \
            const ulong _gs = (ulong)g * (ulong)sc_stride; \
            if (_r0 + 0 < N_chunk) { const float dx = X_sc[(ulong)(_r0+0)*gSt+_gs]; C0.s0 += (DW0)*dx*(float)(ID0).s0; C1.s0 += (DW1)*dx*(float)(ID1).s0; } \
            if (_r0 + 1 < N_chunk) { const float dx = X_sc[(ulong)(_r0+1)*gSt+_gs]; C0.s1 += (DW0)*dx*(float)(ID0).s1; C1.s1 += (DW1)*dx*(float)(ID1).s1; } \
            if (_r0 + 2 < N_chunk) { const float dx = X_sc[(ulong)(_r0+2)*gSt+_gs]; C0.s2 += (DW0)*dx*(float)(ID0).s2; C1.s2 += (DW1)*dx*(float)(ID1).s2; } \
            if (_r0 + 3 < N_chunk) { const float dx = X_sc[(ulong)(_r0+3)*gSt+_gs]; C0.s3 += (DW0)*dx*(float)(ID0).s3; C1.s3 += (DW1)*dx*(float)(ID1).s3; } \
            if (_r0 + 4 < N_chunk) { const float dx = X_sc[(ulong)(_r0+4)*gSt+_gs]; C0.s4 += (DW0)*dx*(float)(ID0).s4; C1.s4 += (DW1)*dx*(float)(ID1).s4; } \
            if (_r0 + 5 < N_chunk) { const float dx = X_sc[(ulong)(_r0+5)*gSt+_gs]; C0.s5 += (DW0)*dx*(float)(ID0).s5; C1.s5 += (DW1)*dx*(float)(ID1).s5; } \
            if (_r0 + 6 < N_chunk) { const float dx = X_sc[(ulong)(_r0+6)*gSt+_gs]; C0.s6 += (DW0)*dx*(float)(ID0).s6; C1.s6 += (DW1)*dx*(float)(ID1).s6; } \
            if (_r0 + 7 < N_chunk) { const float dx = X_sc[(ulong)(_r0+7)*gSt+_gs]; C0.s7 += (DW0)*dx*(float)(ID0).s7; C1.s7 += (DW1)*dx*(float)(ID1).s7; } \
        }

    for (uint g = 0u; g < G; ++g) {
        const int8  b0  = as_int8(intel_sub_group_block_read8(wq0 + (ulong)g * 128UL));
        const int8  b1  = as_int8(intel_sub_group_block_read8(wq1 + (ulong)g * 128UL));
        const float dw0 = convert_float(ws0[(ulong)g * 16UL + (ulong)lane]);
        const float dw1 = convert_float(ws1[(ulong)g * 16UL + (ulong)lane]);
        ushort8 ua0, ua1, ua2, ua3;
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)X_q8, a_w, a_h, a_pitch, (int2)((int)(g * 16u), n_base +  0), (__private ushort *)&ua0);
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)X_q8, a_w, a_h, a_pitch, (int2)((int)(g * 16u), n_base +  8), (__private ushort *)&ua1);
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)X_q8, a_w, a_h, a_pitch, (int2)((int)(g * 16u), n_base + 16), (__private ushort *)&ua2);
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)X_q8, a_w, a_h, a_pitch, (int2)((int)(g * 16u), n_base + 24), (__private ushort *)&ua3);

        const int8 i00 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(ua0), b0, (int8)(0));
        const int8 i01 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(ua0), b1, (int8)(0));
        XE2_ACC8_W8(c00, c01, i00, i01, dw0, dw1, 0);

        const int8 i10 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(ua1), b0, (int8)(0));
        const int8 i11 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(ua1), b1, (int8)(0));
        XE2_ACC8_W8(c10, c11, i10, i11, dw0, dw1, 8);

        const int8 i20 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(ua2), b0, (int8)(0));
        const int8 i21 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(ua2), b1, (int8)(0));
        XE2_ACC8_W8(c20, c21, i20, i21, dw0, dw1, 16);

        const int8 i30 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(ua3), b0, (int8)(0));
        const int8 i31 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(ua3), b1, (int8)(0));
        XE2_ACC8_W8(c30, c31, i30, i31, dw0, dw1, 24);
    }
    #undef XE2_ACC8_W8

    #define XE2_ST8_W8(C, R, COL) \
        if (n_base+(R)+0 < N_chunk) Y[(ulong)(n_base+(R)+0)*(ulong)M+(ulong)(COL)] = C.s0; \
        if (n_base+(R)+1 < N_chunk) Y[(ulong)(n_base+(R)+1)*(ulong)M+(ulong)(COL)] = C.s1; \
        if (n_base+(R)+2 < N_chunk) Y[(ulong)(n_base+(R)+2)*(ulong)M+(ulong)(COL)] = C.s2; \
        if (n_base+(R)+3 < N_chunk) Y[(ulong)(n_base+(R)+3)*(ulong)M+(ulong)(COL)] = C.s3; \
        if (n_base+(R)+4 < N_chunk) Y[(ulong)(n_base+(R)+4)*(ulong)M+(ulong)(COL)] = C.s4; \
        if (n_base+(R)+5 < N_chunk) Y[(ulong)(n_base+(R)+5)*(ulong)M+(ulong)(COL)] = C.s5; \
        if (n_base+(R)+6 < N_chunk) Y[(ulong)(n_base+(R)+6)*(ulong)M+(ulong)(COL)] = C.s6; \
        if (n_base+(R)+7 < N_chunk) Y[(ulong)(n_base+(R)+7)*(ulong)M+(ulong)(COL)] = C.s7;

    XE2_ST8_W8(c00,  0, col0); XE2_ST8_W8(c10,  8, col0);
    XE2_ST8_W8(c20, 16, col0); XE2_ST8_W8(c30, 24, col0);
    if (col1 < M) {
        XE2_ST8_W8(c01,  0, col1); XE2_ST8_W8(c11,  8, col1);
        XE2_ST8_W8(c21, 16, col1); XE2_ST8_W8(c31, 24, col1);
    }
    #undef XE2_ST8_W8
}

// ============================================================================
// 5d. PF-2: Zero-Branch Exact-32 Native i8_i4 Prefill (1-Tile M/64, mod_128grf!)
//     Uses transposed X_sc_T [G][N_chunk] float8 L1 loads + 2D-Block-IO + native i8_i4 DPAS.
//     64 WGs on M=2048, N=64 (128 WGs at N=128) -> 100% occupancy in mod_128grf (~72 GRFs, 0 spill)!
//     Requires: N_chunk % 32 == 0, M % 16 == 0, K % 64 == 0.
//     Groups: ((M + 63) / 64, N_chunk / 32, 1), Local: (64, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_prefill_w4a8_i4_m64_exact(
        const __global uint   * restrict W_qs,   // [M/16][K/32][4][16] u32 linear i4 SoA
        const __global half   * restrict W_sc,   // [M/16][K/32][16] half
        const __global ushort * restrict X_q8,   // [N_chunk][K/32][16] ushort (pitch = K B)
        const __global float  * restrict X_sc_T, // [K/32][N_chunk] transposed float scales
        __global float        * restrict Y,      // [N_chunk][M]
        int M,
        int K,
        int N_chunk) {
    const int tile   = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int n_base = (int)get_group_id(1) * 32;
    const int lane   = (int)get_sub_group_local_id();
    const int col    = tile * 16 + lane;
    if (col >= M) return;

    const uint G = (uint)(K >> 5);
    const __global uint * wq = W_qs + (ulong)tile * (ulong)G * 64UL;
    const __global half * ws = W_sc + (ulong)tile * (ulong)G * 16UL;

    const int a_w     = K;
    const int a_h     = N_chunk;
    const int a_pitch = K;

    float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f), c2 = (float8)(0.0f), c3 = (float8)(0.0f);

    #define XE2_ACC8_I4_EX(C, A_IN, B_IN, DW, SC8) \
        { \
            const int8 _id = intel_sub_group_i8_i4_matrix_mad_k32((A_IN), (B_IN), (int8)(0)); \
            C.s0 = fma((DW) * (SC8).s0, (float)_id.s0, C.s0); \
            C.s1 = fma((DW) * (SC8).s1, (float)_id.s1, C.s1); \
            C.s2 = fma((DW) * (SC8).s2, (float)_id.s2, C.s2); \
            C.s3 = fma((DW) * (SC8).s3, (float)_id.s3, C.s3); \
            C.s4 = fma((DW) * (SC8).s4, (float)_id.s4, C.s4); \
            C.s5 = fma((DW) * (SC8).s5, (float)_id.s5, C.s5); \
            C.s6 = fma((DW) * (SC8).s6, (float)_id.s6, C.s6); \
            C.s7 = fma((DW) * (SC8).s7, (float)_id.s7, C.s7); \
        }

    for (uint g = 0u; g < G; ++g) {
        ushort8 ua0, ua1, ua2, ua3;
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)X_q8, a_w, a_h, a_pitch, (int2)((int)(g * 16u), n_base +  0), (__private ushort *)&ua0);
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)X_q8, a_w, a_h, a_pitch, (int2)((int)(g * 16u), n_base +  8), (__private ushort *)&ua1);
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)X_q8, a_w, a_h, a_pitch, (int2)((int)(g * 16u), n_base + 16), (__private ushort *)&ua2);
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)X_q8, a_w, a_h, a_pitch, (int2)((int)(g * 16u), n_base + 24), (__private ushort *)&ua3);

        const int4  b  = as_int4(intel_sub_group_block_read4(wq + (ulong)g * 64UL));
        const float dw = convert_float(ws[(ulong)g * 16UL + (ulong)lane]);
        const __global float8 * sp8 = (const __global float8 *)(X_sc_T + (ulong)g * (ulong)N_chunk + (ulong)n_base);

        { const float8 sc = sp8[0]; XE2_ACC8_I4_EX(c0, as_short8(ua0), b, dw, sc); }
        { const float8 sc = sp8[1]; XE2_ACC8_I4_EX(c1, as_short8(ua1), b, dw, sc); }
        { const float8 sc = sp8[2]; XE2_ACC8_I4_EX(c2, as_short8(ua2), b, dw, sc); }
        { const float8 sc = sp8[3]; XE2_ACC8_I4_EX(c3, as_short8(ua3), b, dw, sc); }
    }

    #define XE2_ST8_EX(C, R, COL) \
        Y[(ulong)(n_base+(R)+0)*(ulong)M+(ulong)(COL)] = C.s0; \
        Y[(ulong)(n_base+(R)+1)*(ulong)M+(ulong)(COL)] = C.s1; \
        Y[(ulong)(n_base+(R)+2)*(ulong)M+(ulong)(COL)] = C.s2; \
        Y[(ulong)(n_base+(R)+3)*(ulong)M+(ulong)(COL)] = C.s3; \
        Y[(ulong)(n_base+(R)+4)*(ulong)M+(ulong)(COL)] = C.s4; \
        Y[(ulong)(n_base+(R)+5)*(ulong)M+(ulong)(COL)] = C.s5; \
        Y[(ulong)(n_base+(R)+6)*(ulong)M+(ulong)(COL)] = C.s6; \
        Y[(ulong)(n_base+(R)+7)*(ulong)M+(ulong)(COL)] = C.s7;

    XE2_ST8_EX(c0,  0, col); XE2_ST8_EX(c1,  8, col);
    XE2_ST8_EX(c2, 16, col); XE2_ST8_EX(c3, 24, col);
    #undef XE2_ST8_EX
    #undef XE2_ACC8_I4_EX
}

// ============================================================================
// 5e. PF-2: Zero-Branch Exact-32 Native i8_i4 Split-K Prefill (for narrow hc_down [256,8192]!)
//     Writes Y_part [SK][N_chunk][M] matching xe2_hc_lo_reduce_silu_quant_g32!
//     Groups: ((M + 63) / 64, N_chunk / 32, SK), Local: (64, 1, 1) [mod_128grf, 0 spill]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_prefill_w4a8_i4_sk_m64_exact(
        const __global uint   * restrict W_qs,
        const __global half   * restrict W_sc,
        const __global ushort * restrict X_q8,
        const __global float  * restrict X_sc_T,
        __global float        * restrict Y_part, // [SK][N_chunk][M]
        int M,
        int K,
        int N_chunk,
        int SK) {
    const int tile   = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int n_base = (int)get_group_id(1) * 32;
    const int sk     = (int)get_group_id(2);
    const int lane   = (int)get_sub_group_local_id();
    const int col    = tile * 16 + lane;
    if (col >= M) return;

    const uint G  = (uint)(K >> 5);
    const uint g0 = ((uint)sk * G) / (uint)SK;
    const uint g1 = (((uint)sk + 1u) * G) / (uint)SK;
    const __global uint * wq = W_qs + (ulong)tile * (ulong)G * 64UL;
    const __global half * ws = W_sc + (ulong)tile * (ulong)G * 16UL;

    const int a_w     = K;
    const int a_h     = N_chunk;
    const int a_pitch = K;

    float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f), c2 = (float8)(0.0f), c3 = (float8)(0.0f);

    #define XE2_ACC8_I4_SK(C, A_IN, B_IN, DW, SC8) \
        { \
            const int8 _id = intel_sub_group_i8_i4_matrix_mad_k32((A_IN), (B_IN), (int8)(0)); \
            C.s0 = fma((DW) * (SC8).s0, (float)_id.s0, C.s0); \
            C.s1 = fma((DW) * (SC8).s1, (float)_id.s1, C.s1); \
            C.s2 = fma((DW) * (SC8).s2, (float)_id.s2, C.s2); \
            C.s3 = fma((DW) * (SC8).s3, (float)_id.s3, C.s3); \
            C.s4 = fma((DW) * (SC8).s4, (float)_id.s4, C.s4); \
            C.s5 = fma((DW) * (SC8).s5, (float)_id.s5, C.s5); \
            C.s6 = fma((DW) * (SC8).s6, (float)_id.s6, C.s6); \
            C.s7 = fma((DW) * (SC8).s7, (float)_id.s7, C.s7); \
        }

    for (uint g = g0; g < g1; ++g) {
        ushort8 ua0, ua1, ua2, ua3;
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)X_q8, a_w, a_h, a_pitch, (int2)((int)(g * 16u), n_base +  0), (__private ushort *)&ua0);
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)X_q8, a_w, a_h, a_pitch, (int2)((int)(g * 16u), n_base +  8), (__private ushort *)&ua1);
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)X_q8, a_w, a_h, a_pitch, (int2)((int)(g * 16u), n_base + 16), (__private ushort *)&ua2);
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)X_q8, a_w, a_h, a_pitch, (int2)((int)(g * 16u), n_base + 24), (__private ushort *)&ua3);

        const int4  b  = as_int4(intel_sub_group_block_read4(wq + (ulong)g * 64UL));
        const float dw = convert_float(ws[(ulong)g * 16UL + (ulong)lane]);
        const __global float8 * sp8 = (const __global float8 *)(X_sc_T + (ulong)g * (ulong)N_chunk + (ulong)n_base);

        { const float8 sc = sp8[0]; XE2_ACC8_I4_SK(c0, as_short8(ua0), b, dw, sc); }
        { const float8 sc = sp8[1]; XE2_ACC8_I4_SK(c1, as_short8(ua1), b, dw, sc); }
        { const float8 sc = sp8[2]; XE2_ACC8_I4_SK(c2, as_short8(ua2), b, dw, sc); }
        { const float8 sc = sp8[3]; XE2_ACC8_I4_SK(c3, as_short8(ua3), b, dw, sc); }
    }

    __global float * Ysk = Y_part + (ulong)sk * (ulong)N_chunk * (ulong)M;
    #define XE2_ST8_SK(C, R, COL) \
        Ysk[(ulong)(n_base+(R)+0)*(ulong)M+(ulong)(COL)] = C.s0; \
        Ysk[(ulong)(n_base+(R)+1)*(ulong)M+(ulong)(COL)] = C.s1; \
        Ysk[(ulong)(n_base+(R)+2)*(ulong)M+(ulong)(COL)] = C.s2; \
        Ysk[(ulong)(n_base+(R)+3)*(ulong)M+(ulong)(COL)] = C.s3; \
        Ysk[(ulong)(n_base+(R)+4)*(ulong)M+(ulong)(COL)] = C.s4; \
        Ysk[(ulong)(n_base+(R)+5)*(ulong)M+(ulong)(COL)] = C.s5; \
        Ysk[(ulong)(n_base+(R)+6)*(ulong)M+(ulong)(COL)] = C.s6; \
        Ysk[(ulong)(n_base+(R)+7)*(ulong)M+(ulong)(COL)] = C.s7;

    XE2_ST8_SK(c0,  0, col); XE2_ST8_SK(c1,  8, col);
    XE2_ST8_SK(c2, 16, col); XE2_ST8_SK(c3, 24, col);
    #undef XE2_ST8_SK
    #undef XE2_ACC8_I4_SK
}

// ============================================================================
// 5f. PF-2: Zero-Branch Exact-32 Native i8_i4 Wide-M Prefill (2-Tile M/128, mod_256grf!)
//     Matches #270 Bench 1's 9.18 TOPS winner (gdn_qkvz 12288, attn_qkv 9216, ple_key 8192).
//     Groups: ((M + 127) / 128, N_chunk / 32, 1), Local: (64, 1, 1)
// ============================================================================
#ifdef XE2_MOD_256GRF
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_prefill_w4a8_i4_m128_exact(
        const __global uint   * restrict W_qs,
        const __global half   * restrict W_sc,
        const __global ushort * restrict X_q8,
        const __global float  * restrict X_sc_T,
        __global float        * restrict Y,
        int M,
        int K,
        int N_chunk) {
    const int tile_pair = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int n_base    = (int)get_group_id(1) * 32;
    const int tile0     = tile_pair * 2;
    const int tile1     = tile0 + 1;
    const int lane      = (int)get_sub_group_local_id();
    const int col0      = tile0 * 16 + lane;
    const int col1      = tile1 * 16 + lane;
    if (col0 >= M) return;

    const bool has_t1 = (tile1 * 16 < M);
    const uint G      = (uint)(K >> 5);
    const __global uint * wq0 = W_qs + (ulong)tile0 * (ulong)G * 64UL;
    const __global half * ws0 = W_sc + (ulong)tile0 * (ulong)G * 16UL;
    const __global uint * wq1 = has_t1 ? (W_qs + (ulong)tile1 * (ulong)G * 64UL) : wq0;
    const __global half * ws1 = has_t1 ? (W_sc + (ulong)tile1 * (ulong)G * 16UL) : ws0;

    const int a_w     = K;
    const int a_h     = N_chunk;
    const int a_pitch = K;

    float8 c00=(float8)(0.0f), c10=(float8)(0.0f), c20=(float8)(0.0f), c30=(float8)(0.0f);
    float8 c01=(float8)(0.0f), c11=(float8)(0.0f), c21=(float8)(0.0f), c31=(float8)(0.0f);

    #define XE2_ACC8_I4_M128(C, A_IN, B_IN, DW, SC8) \
        { \
            const int8 _id = intel_sub_group_i8_i4_matrix_mad_k32((A_IN), (B_IN), (int8)(0)); \
            C.s0 = fma((DW) * (SC8).s0, (float)_id.s0, C.s0); \
            C.s1 = fma((DW) * (SC8).s1, (float)_id.s1, C.s1); \
            C.s2 = fma((DW) * (SC8).s2, (float)_id.s2, C.s2); \
            C.s3 = fma((DW) * (SC8).s3, (float)_id.s3, C.s3); \
            C.s4 = fma((DW) * (SC8).s4, (float)_id.s4, C.s4); \
            C.s5 = fma((DW) * (SC8).s5, (float)_id.s5, C.s5); \
            C.s6 = fma((DW) * (SC8).s6, (float)_id.s6, C.s6); \
            C.s7 = fma((DW) * (SC8).s7, (float)_id.s7, C.s7); \
        }

    for (uint g = 0u; g < G; ++g) {
        ushort8 ua0, ua1, ua2, ua3;
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)X_q8, a_w, a_h, a_pitch, (int2)((int)(g * 16u), n_base +  0), (__private ushort *)&ua0);
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)X_q8, a_w, a_h, a_pitch, (int2)((int)(g * 16u), n_base +  8), (__private ushort *)&ua1);
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)X_q8, a_w, a_h, a_pitch, (int2)((int)(g * 16u), n_base + 16), (__private ushort *)&ua2);
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)X_q8, a_w, a_h, a_pitch, (int2)((int)(g * 16u), n_base + 24), (__private ushort *)&ua3);

        const __global float8 * sp8 = (const __global float8 *)(X_sc_T + (ulong)g * (ulong)N_chunk + (ulong)n_base);
        const float8 s0 = sp8[0], s1 = sp8[1], s2 = sp8[2], s3 = sp8[3];

        {
            const int4  b0  = as_int4(intel_sub_group_block_read4(wq0 + (ulong)g * 64UL));
            const float dw0 = convert_float(ws0[(ulong)g * 16UL + (ulong)lane]);
            XE2_ACC8_I4_M128(c00, as_short8(ua0), b0, dw0, s0);
            XE2_ACC8_I4_M128(c10, as_short8(ua1), b0, dw0, s1);
            XE2_ACC8_I4_M128(c20, as_short8(ua2), b0, dw0, s2);
            XE2_ACC8_I4_M128(c30, as_short8(ua3), b0, dw0, s3);
        }
        {
            const int4  b1  = as_int4(intel_sub_group_block_read4(wq1 + (ulong)g * 64UL));
            const float dw1 = convert_float(ws1[(ulong)g * 16UL + (ulong)lane]);
            XE2_ACC8_I4_M128(c01, as_short8(ua0), b1, dw1, s0);
            XE2_ACC8_I4_M128(c11, as_short8(ua1), b1, dw1, s1);
            XE2_ACC8_I4_M128(c21, as_short8(ua2), b1, dw1, s2);
            XE2_ACC8_I4_M128(c31, as_short8(ua3), b1, dw1, s3);
        }
    }

    #define XE2_ST8_M128(C, R, COL) \
        Y[(ulong)(n_base+(R)+0)*(ulong)M+(ulong)(COL)] = C.s0; \
        Y[(ulong)(n_base+(R)+1)*(ulong)M+(ulong)(COL)] = C.s1; \
        Y[(ulong)(n_base+(R)+2)*(ulong)M+(ulong)(COL)] = C.s2; \
        Y[(ulong)(n_base+(R)+3)*(ulong)M+(ulong)(COL)] = C.s3; \
        Y[(ulong)(n_base+(R)+4)*(ulong)M+(ulong)(COL)] = C.s4; \
        Y[(ulong)(n_base+(R)+5)*(ulong)M+(ulong)(COL)] = C.s5; \
        Y[(ulong)(n_base+(R)+6)*(ulong)M+(ulong)(COL)] = C.s6; \
        Y[(ulong)(n_base+(R)+7)*(ulong)M+(ulong)(COL)] = C.s7;

    XE2_ST8_M128(c00,  0, col0); XE2_ST8_M128(c10,  8, col0);
    XE2_ST8_M128(c20, 16, col0); XE2_ST8_M128(c30, 24, col0);
    if (col1 < M) {
        XE2_ST8_M128(c01,  0, col1); XE2_ST8_M128(c11,  8, col1);
        XE2_ST8_M128(c21, 16, col1); XE2_ST8_M128(c31, 24, col1);
    }
    #undef XE2_ST8_M128
    #undef XE2_ACC8_I4_M128
}
#endif // XE2_MOD_256GRF

// ============================================================================
// 5g. PF-2: Zero-Branch Exact-32 FP16 VNNI Split-K Prefill (for router [256,2048] & gdn_ba [64,2048])
//     Eliminates 16x nt8 weight reloads at N=128; writes Y_part [SK][N_chunk][M].
//     Groups: ((M + 63) / 64, N_chunk / 32, SK), Local: (64, 1, 1) [mod_128grf, 0 spill]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_prefill_f16_2dblk_sk_m64_exact(
        const __global ushort * restrict A_f16,  // [N_chunk, K] half (as ushort)
        const __global uint   * restrict W_vnni, // [M/16][K/16][8][16] u32
        __global float        * restrict Y_part, // [SK][N_chunk][M]
        int M,
        int K,
        int N_chunk,
        int SK) {
    const int tile   = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int n_base = (int)get_group_id(1) * 32;
    const int sk     = (int)get_group_id(2);
    const int lane   = (int)get_sub_group_local_id();
    const int col    = tile * 16 + lane;
    if (col >= M) return;

    const uint kt_tot = (uint)(K >> 4);
    const uint kt0    = ((uint)sk * kt_tot) / (uint)SK;
    const uint kt1    = (((uint)sk + 1u) * kt_tot) / (uint)SK;
    const __global uint * w0 = W_vnni + (ulong)tile * (ulong)kt_tot * 128UL;

    const int a_w     = K * 2;
    const int a_h     = N_chunk;
    const int a_pitch = K * 2;

    float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f), c2 = (float8)(0.0f), c3 = (float8)(0.0f);

    for (uint kt = kt0; kt < kt1; ++kt) {
        const int8 b = as_int8(intel_sub_group_block_read8(w0 + (ulong)kt * 128UL));
        ushort8 ua0, ua1, ua2, ua3;
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)A_f16, a_w, a_h, a_pitch, (int2)((int)(kt * 16u), n_base +  0), (__private ushort *)&ua0);
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)A_f16, a_w, a_h, a_pitch, (int2)((int)(kt * 16u), n_base +  8), (__private ushort *)&ua1);
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)A_f16, a_w, a_h, a_pitch, (int2)((int)(kt * 16u), n_base + 16), (__private ushort *)&ua2);
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)A_f16, a_w, a_h, a_pitch, (int2)((int)(kt * 16u), n_base + 24), (__private ushort *)&ua3);
        c0 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(ua0), b, c0);
        c1 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(ua1), b, c1);
        c2 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(ua2), b, c2);
        c3 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(ua3), b, c3);
    }

    __global float * Ysk = Y_part + (ulong)sk * (ulong)N_chunk * (ulong)M;
    #define XE2_ST8_F16SK(C, R, COL) \
        Ysk[(ulong)(n_base+(R)+0)*(ulong)M+(ulong)(COL)] = C.s0; \
        Ysk[(ulong)(n_base+(R)+1)*(ulong)M+(ulong)(COL)] = C.s1; \
        Ysk[(ulong)(n_base+(R)+2)*(ulong)M+(ulong)(COL)] = C.s2; \
        Ysk[(ulong)(n_base+(R)+3)*(ulong)M+(ulong)(COL)] = C.s3; \
        Ysk[(ulong)(n_base+(R)+4)*(ulong)M+(ulong)(COL)] = C.s4; \
        Ysk[(ulong)(n_base+(R)+5)*(ulong)M+(ulong)(COL)] = C.s5; \
        Ysk[(ulong)(n_base+(R)+6)*(ulong)M+(ulong)(COL)] = C.s6; \
        Ysk[(ulong)(n_base+(R)+7)*(ulong)M+(ulong)(COL)] = C.s7;

    XE2_ST8_F16SK(c0,  0, col); XE2_ST8_F16SK(c1,  8, col);
    XE2_ST8_F16SK(c2, 16, col); XE2_ST8_F16SK(c3, 24, col);
    #undef XE2_ST8_F16SK
}

// ============================================================================
// 6. P2-2: LM4_i8 Non-Uniform 4-Bit G32 XMX DPAS (lm_head dtype=23, N=1..8, mod_128grf!)
//    Codebook: LM4_i8 [-127,-96,-75,-58,-44,-30,-18,-6,6,18,30,44,58,75,96,127] (16 B const)
//    Self-initializes 2 KiB 32-bit dual SLM s_lo[256] / s_hi[256] (zero shifts, 0 16-bit bank
//    conflicts, +0 B GPU VRAM!).
//    - nt1: single-tile lws=64 (101.3 GB/s, DPAS=YES, 0 B spill)
//    - nt4 / nt8: 2x16 = 32 rows/SG M-tiled v3_m32_slm32, lws=128 (256 rows/WG -> 970 WGs!),
//      back-to-back block_read4(wq0)+block_read4(wq1) overlapping DRAM fetch with SLM unpack
//      + XMX DPAS, zero inner-loop branches -> 99.4 GB/s @ N=8 (2.879 ms vs 4.488 ms, 1.56x!)
//    Uniform i8_i8 DPAS + fma(dw * dx, (float)idot, acc) -> 0.000e+00 BATCH == SEQ!
// ============================================================================
#ifndef XE2_MOD_256GRF
__constant char XE2_LM4_I8[16] = {
    -127, -96, -75, -58, -44, -30, -18, -6,
       6,  18,  30,  44,  58,  75,  96, 127
};

static inline __attribute__((unused)) int8 xe2_unpack_lm4_b32(
        uint4 w,
        const __local uint * s_lo,
        const __local uint * s_hi) {
    return (int8)(
        as_int(s_lo[ w.x        & 0xFFu] | s_hi[(w.x >>  8) & 0xFFu]),
        as_int(s_lo[(w.x >> 16) & 0xFFu] | s_hi[(w.x >> 24) & 0xFFu]),
        as_int(s_lo[ w.y        & 0xFFu] | s_hi[(w.y >>  8) & 0xFFu]),
        as_int(s_lo[(w.y >> 16) & 0xFFu] | s_hi[(w.y >> 24) & 0xFFu]),
        as_int(s_lo[ w.z        & 0xFFu] | s_hi[(w.z >>  8) & 0xFFu]),
        as_int(s_lo[(w.z >> 16) & 0xFFu] | s_hi[(w.z >> 24) & 0xFFu]),
        as_int(s_lo[ w.w        & 0xFFu] | s_hi[(w.w >>  8) & 0xFFu]),
        as_int(s_lo[(w.w >> 16) & 0xFFu] | s_hi[(w.w >> 24) & 0xFFu]));
}

// Groups: ((M + 63) / 64, 1, 1), Local: (64, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_dense_lm4_dpas_nt1(
        const __global uint   * restrict W_qs,
        const __global half   * restrict W_sc,
        const __global ushort * restrict X_q8,
        const __global float2 * restrict X_ds,
        __global float        * restrict Y,
        int M,
        int K,
        int tok_off) {
    __local uint s_lo[256]; // 1024 B SLM
    __local uint s_hi[256]; // 1024 B SLM -> 2048 B total
    {
        const uint lid = (uint)get_local_id(0);
        for (uint i = lid; i < 256u; i += 64u) {
            const uint v = (uint)(uchar)XE2_LM4_I8[i & 15u] | ((uint)(uchar)XE2_LM4_I8[i >> 4] << 8);
            s_lo[i] = v;
            s_hi[i] = v << 16;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int tile = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int row  = tile * 16 + lane;
    if (row >= M) return;

    const uint G   = (uint)(K >> 5);
    const ulong Kh = (ulong)G * 16UL;
    const __global uint   * wq = W_qs + (ulong)tile * (ulong)G * 64UL;
    const __global half   * ws = W_sc + (ulong)tile * (ulong)G * 16UL;
    const __global ushort * xq = X_q8 + (ulong)tok_off * Kh;
    const __global float2 * xd = X_ds + (ulong)tok_off * (ulong)G;

    float acc = 0.0f;
    for (uint g = 0u; g < G; ++g) {
        const uint4 w  = intel_sub_group_block_read4(wq + (ulong)g * 64UL);
        const int8  b  = xe2_unpack_lm4_b32(w, s_lo, s_hi);
        const float dw = convert_float(ws[(ulong)g * 16UL + (ulong)lane]);
        const short a  = as_short(xq[(ulong)g * 16UL + (ulong)lane]);
        const int idot = intel_sub_group_i8_i8_matrix_mad_k32(a, b, 0);
        acc = fma(dw * xd[g].x, (float)idot, acc);
    }
    Y[(ulong)tok_off * (ulong)M + (ulong)row] = acc;
}

// Groups: ((M + 255) / 256, 1, 1), Local: (128, 1, 1) [8 SGs x 32 rows/SG = 256 rows/WG]
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void xe2_dense_lm4_dpas_nt4(
        const __global uint   * restrict W_qs,
        const __global half   * restrict W_sc,
        const __global ushort * restrict X_q8,
        const __global float2 * restrict X_ds,
        __global float        * restrict Y,
        int M,
        int K,
        int tok_off,
        int nt) { // 1..4 active tokens
    __local uint s_lo[256]; // 1024 B SLM
    __local uint s_hi[256]; // 1024 B SLM -> 2048 B total
    {
        const uint lid = (uint)get_local_id(0);
        for (uint i = lid; i < 256u; i += 128u) {
            const uint v = (uint)(uchar)XE2_LM4_I8[i & 15u] | ((uint)(uchar)XE2_LM4_I8[i >> 4] << 8);
            s_lo[i] = v;
            s_hi[i] = v << 16;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int tile0 = ((int)get_group_id(0) * 8 + (int)get_sub_group_id()) * 2;
    const int tile1 = tile0 + 1;
    const int lane  = (int)get_sub_group_local_id();
    const int row0  = tile0 * 16 + lane;
    if (row0 >= M) return;
    const bool has1 = (tile1 * 16 < M);
    const int  row1 = tile1 * 16 + lane;

    const uint G   = (uint)(K >> 5);
    const ulong Kh = (ulong)G * 16UL;
    const __global uint   * wq0 = W_qs + (ulong)tile0 * (ulong)G * 64UL;
    const __global half   * ws0 = W_sc + (ulong)tile0 * (ulong)G * 16UL;
    const __global uint   * wq1 = has1 ? (W_qs + (ulong)tile1 * (ulong)G * 64UL) : wq0;
    const __global half   * ws1 = has1 ? (W_sc + (ulong)tile1 * (ulong)G * 16UL) : ws0;
    const __global ushort * xq  = X_q8 + (ulong)tok_off * Kh;
    const __global float2 * xd  = X_ds + (ulong)tok_off * (ulong)G;

    const ulong o1 = (1 < nt) ? 1UL * Kh : 0UL;
    const ulong o2 = (2 < nt) ? 2UL * Kh : 0UL;
    const ulong o3 = (3 < nt) ? 3UL * Kh : 0UL;
    const ulong s1 = (1 < nt) ? 1UL * (ulong)G : 0UL;
    const ulong s2 = (2 < nt) ? 2UL * (ulong)G : 0UL;
    const ulong s3 = (3 < nt) ? 3UL * (ulong)G : 0UL;

    float4 acc0 = (float4)(0.0f);
    float4 acc1 = (float4)(0.0f);
    for (uint g = 0u; g < G; ++g) {
        const uint4 w0  = intel_sub_group_block_read4(wq0 + (ulong)g * 64UL);
        const uint4 w1  = intel_sub_group_block_read4(wq1 + (ulong)g * 64UL);
        const float dw0 = convert_float(ws0[(ulong)g * 16UL + (ulong)lane]);
        const float dw1 = convert_float(ws1[(ulong)g * 16UL + (ulong)lane]);

        const ulong kb  = (ulong)g * 16UL + (ulong)lane;
        const short4 a  = (short4)(
            as_short(xq[     kb]), as_short(xq[o1 + kb]),
            as_short(xq[o2 + kb]), as_short(xq[o3 + kb]));
        const float dx0 = xd[     (ulong)g].x;
        const float dx1 = xd[s1 + (ulong)g].x;
        const float dx2 = xd[s2 + (ulong)g].x;
        const float dx3 = xd[s3 + (ulong)g].x;

        {
            const int8 b0   = xe2_unpack_lm4_b32(w0, s_lo, s_hi);
            const int4 id0  = intel_sub_group_i8_i8_matrix_mad_k32(a, b0, (int4)(0));
            acc0.s0 = fma(dw0 * dx0, (float)id0.s0, acc0.s0);
            acc0.s1 = fma(dw0 * dx1, (float)id0.s1, acc0.s1);
            acc0.s2 = fma(dw0 * dx2, (float)id0.s2, acc0.s2);
            acc0.s3 = fma(dw0 * dx3, (float)id0.s3, acc0.s3);
        }
        {
            const int8 b1   = xe2_unpack_lm4_b32(w1, s_lo, s_hi);
            const int4 id1  = intel_sub_group_i8_i8_matrix_mad_k32(a, b1, (int4)(0));
            acc1.s0 = fma(dw1 * dx0, (float)id1.s0, acc1.s0);
            acc1.s1 = fma(dw1 * dx1, (float)id1.s1, acc1.s1);
            acc1.s2 = fma(dw1 * dx2, (float)id1.s2, acc1.s2);
            acc1.s3 = fma(dw1 * dx3, (float)id1.s3, acc1.s3);
        }
    }
    const ulong yb0 = (ulong)tok_off * (ulong)M + (ulong)row0;
    if (0 < nt) Y[yb0 + 0UL * (ulong)M] = acc0.s0;
    if (1 < nt) Y[yb0 + 1UL * (ulong)M] = acc0.s1;
    if (2 < nt) Y[yb0 + 2UL * (ulong)M] = acc0.s2;
    if (3 < nt) Y[yb0 + 3UL * (ulong)M] = acc0.s3;
    if (row1 < M) {
        const ulong yb1 = (ulong)tok_off * (ulong)M + (ulong)row1;
        if (0 < nt) Y[yb1 + 0UL * (ulong)M] = acc1.s0;
        if (1 < nt) Y[yb1 + 1UL * (ulong)M] = acc1.s1;
        if (2 < nt) Y[yb1 + 2UL * (ulong)M] = acc1.s2;
        if (3 < nt) Y[yb1 + 3UL * (ulong)M] = acc1.s3;
    }
}

// Groups: ((M + 255) / 256, 1, 1), Local: (128, 1, 1) [8 SGs x 32 rows/SG = 256 rows/WG]
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void xe2_dense_lm4_dpas_nt8(
        const __global uint   * restrict W_qs,
        const __global half   * restrict W_sc,
        const __global ushort * restrict X_q8,
        const __global float2 * restrict X_ds,
        __global float        * restrict Y,
        int M,
        int K,
        int tok_off,
        int nt) { // 1..8 active tokens
    __local uint s_lo[256]; // 1024 B SLM
    __local uint s_hi[256]; // 1024 B SLM -> 2048 B total
    {
        const uint lid = (uint)get_local_id(0);
        for (uint i = lid; i < 256u; i += 128u) {
            const uint v = (uint)(uchar)XE2_LM4_I8[i & 15u] | ((uint)(uchar)XE2_LM4_I8[i >> 4] << 8);
            s_lo[i] = v;
            s_hi[i] = v << 16;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int tile0 = ((int)get_group_id(0) * 8 + (int)get_sub_group_id()) * 2;
    const int tile1 = tile0 + 1;
    const int lane  = (int)get_sub_group_local_id();
    const int row0  = tile0 * 16 + lane;
    if (row0 >= M) return;
    const bool has1 = (tile1 * 16 < M);
    const int  row1 = tile1 * 16 + lane;

    const uint G   = (uint)(K >> 5);
    const ulong Kh = (ulong)G * 16UL;
    const __global uint   * wq0 = W_qs + (ulong)tile0 * (ulong)G * 64UL;
    const __global half   * ws0 = W_sc + (ulong)tile0 * (ulong)G * 16UL;
    const __global uint   * wq1 = has1 ? (W_qs + (ulong)tile1 * (ulong)G * 64UL) : wq0;
    const __global half   * ws1 = has1 ? (W_sc + (ulong)tile1 * (ulong)G * 16UL) : ws0;
    const __global ushort * xq  = X_q8 + (ulong)tok_off * Kh;
    const __global float2 * xd  = X_ds + (ulong)tok_off * (ulong)G;

    const ulong o1 = (1 < nt) ? 1UL * Kh : 0UL;
    const ulong o2 = (2 < nt) ? 2UL * Kh : 0UL;
    const ulong o3 = (3 < nt) ? 3UL * Kh : 0UL;
    const ulong o4 = (4 < nt) ? 4UL * Kh : 0UL;
    const ulong o5 = (5 < nt) ? 5UL * Kh : 0UL;
    const ulong o6 = (6 < nt) ? 6UL * Kh : 0UL;
    const ulong o7 = (7 < nt) ? 7UL * Kh : 0UL;
    const ulong s1 = (1 < nt) ? 1UL * (ulong)G : 0UL;
    const ulong s2 = (2 < nt) ? 2UL * (ulong)G : 0UL;
    const ulong s3 = (3 < nt) ? 3UL * (ulong)G : 0UL;
    const ulong s4 = (4 < nt) ? 4UL * (ulong)G : 0UL;
    const ulong s5 = (5 < nt) ? 5UL * (ulong)G : 0UL;
    const ulong s6 = (6 < nt) ? 6UL * (ulong)G : 0UL;
    const ulong s7 = (7 < nt) ? 7UL * (ulong)G : 0UL;

    float8 acc0 = (float8)(0.0f);
    float8 acc1 = (float8)(0.0f);
    for (uint g = 0u; g < G; ++g) {
        const uint4 w0  = intel_sub_group_block_read4(wq0 + (ulong)g * 64UL);
        const uint4 w1  = intel_sub_group_block_read4(wq1 + (ulong)g * 64UL);
        const float dw0 = convert_float(ws0[(ulong)g * 16UL + (ulong)lane]);
        const float dw1 = convert_float(ws1[(ulong)g * 16UL + (ulong)lane]);

        const ulong kb  = (ulong)g * 16UL + (ulong)lane;
        const short8 a  = (short8)(
            as_short(xq[     kb]), as_short(xq[o1 + kb]),
            as_short(xq[o2 + kb]), as_short(xq[o3 + kb]),
            as_short(xq[o4 + kb]), as_short(xq[o5 + kb]),
            as_short(xq[o6 + kb]), as_short(xq[o7 + kb]));
        const float dx0 = xd[     (ulong)g].x;
        const float dx1 = xd[s1 + (ulong)g].x;
        const float dx2 = xd[s2 + (ulong)g].x;
        const float dx3 = xd[s3 + (ulong)g].x;
        const float dx4 = xd[s4 + (ulong)g].x;
        const float dx5 = xd[s5 + (ulong)g].x;
        const float dx6 = xd[s6 + (ulong)g].x;
        const float dx7 = xd[s7 + (ulong)g].x;

        {
            const int8 b0  = xe2_unpack_lm4_b32(w0, s_lo, s_hi);
            const int8 id0 = intel_sub_group_i8_i8_matrix_mad_k32(a, b0, (int8)(0));
            acc0.s0 = fma(dw0 * dx0, (float)id0.s0, acc0.s0);
            acc0.s1 = fma(dw0 * dx1, (float)id0.s1, acc0.s1);
            acc0.s2 = fma(dw0 * dx2, (float)id0.s2, acc0.s2);
            acc0.s3 = fma(dw0 * dx3, (float)id0.s3, acc0.s3);
            acc0.s4 = fma(dw0 * dx4, (float)id0.s4, acc0.s4);
            acc0.s5 = fma(dw0 * dx5, (float)id0.s5, acc0.s5);
            acc0.s6 = fma(dw0 * dx6, (float)id0.s6, acc0.s6);
            acc0.s7 = fma(dw0 * dx7, (float)id0.s7, acc0.s7);
        }
        {
            const int8 b1  = xe2_unpack_lm4_b32(w1, s_lo, s_hi);
            const int8 id1 = intel_sub_group_i8_i8_matrix_mad_k32(a, b1, (int8)(0));
            acc1.s0 = fma(dw1 * dx0, (float)id1.s0, acc1.s0);
            acc1.s1 = fma(dw1 * dx1, (float)id1.s1, acc1.s1);
            acc1.s2 = fma(dw1 * dx2, (float)id1.s2, acc1.s2);
            acc1.s3 = fma(dw1 * dx3, (float)id1.s3, acc1.s3);
            acc1.s4 = fma(dw1 * dx4, (float)id1.s4, acc1.s4);
            acc1.s5 = fma(dw1 * dx5, (float)id1.s5, acc1.s5);
            acc1.s6 = fma(dw1 * dx6, (float)id1.s6, acc1.s6);
            acc1.s7 = fma(dw1 * dx7, (float)id1.s7, acc1.s7);
        }
    }
    const ulong yb0 = (ulong)tok_off * (ulong)M + (ulong)row0;
    if (0 < nt) Y[yb0 + 0UL * (ulong)M] = acc0.s0;
    if (1 < nt) Y[yb0 + 1UL * (ulong)M] = acc0.s1;
    if (2 < nt) Y[yb0 + 2UL * (ulong)M] = acc0.s2;
    if (3 < nt) Y[yb0 + 3UL * (ulong)M] = acc0.s3;
    if (4 < nt) Y[yb0 + 4UL * (ulong)M] = acc0.s4;
    if (5 < nt) Y[yb0 + 5UL * (ulong)M] = acc0.s5;
    if (6 < nt) Y[yb0 + 6UL * (ulong)M] = acc0.s6;
    if (7 < nt) Y[yb0 + 7UL * (ulong)M] = acc0.s7;
    if (row1 < M) {
        const ulong yb1 = (ulong)tok_off * (ulong)M + (ulong)row1;
        if (0 < nt) Y[yb1 + 0UL * (ulong)M] = acc1.s0;
        if (1 < nt) Y[yb1 + 1UL * (ulong)M] = acc1.s1;
        if (2 < nt) Y[yb1 + 2UL * (ulong)M] = acc1.s2;
        if (3 < nt) Y[yb1 + 3UL * (ulong)M] = acc1.s3;
        if (4 < nt) Y[yb1 + 4UL * (ulong)M] = acc1.s4;
        if (5 < nt) Y[yb1 + 5UL * (ulong)M] = acc1.s5;
        if (6 < nt) Y[yb1 + 6UL * (ulong)M] = acc1.s6;
        if (7 < nt) Y[yb1 + 7UL * (ulong)M] = acc1.s7;
    }
}
#endif // !XE2_MOD_256GRF
