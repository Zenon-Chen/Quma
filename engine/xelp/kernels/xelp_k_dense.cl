// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-XeLP -- Production Dense, LM4_i8, DFlash2 W8A8, and Small F16 OpenCL C 3.0 Kernels
// Target: Intel UHD Graphics 770 (Gen12.2 Xe-LP, Fixed 128-GRF ONLY, NO XMX, Native Non-Sat DP4A!)
// Build flags: -cl-std=CL3.0 -cl-mad-enable -cl-fp32-correctly-rounded-divide-sqrt
//
// Phase 1 Silicon Winners Baked In:
//   - Non-sat DP4A (`acc + dot_4x8packed_ss_int(a, b)`): overflow-free & +14.1% peak TOPS!
//   - Signed-shifted W4A8 (`0xF0F0F0F0u`, 8-lane SoA, ZERO qsum):
//       * NT=1 SIMD8:       41.99 GB/s (100% raw DRAM streaming!)
//       * NT=2..8 2xM-tile: 34.18..41+ GB/s (972 GOPS, +65.8% over 1xM!)
//       * Prefill BM64xBN32: 1.00 TOPS (1.15 KiB SLM, 0 B spill, X_sc_T coalesced!)
//   - LM4_i8 (2 KiB u32 bank-free dual SLM LUT): SIMD16 16-lane SoA!
//   - W8A8_G32 (DFlash2): SIMD8 8-lane SoA (42.88 GB/s NT=1, 34.75 GB/s NT=8!)
//   - Small F16 (router, gdn_ba, DF2 conv_proj/sel_hidden): SIMD16 16-lane SoA (34.97 GB/s, +35.7%!)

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

static inline __attribute__((unused)) float xelp_silu(float x) { return x / (1.0f + exp(-x)); }
static inline __attribute__((unused)) float xelp_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
static inline __attribute__((unused)) float xelp_softplus(float x) { return (x > 20.0f) ? x : log1p(exp(x)); }
static inline __attribute__((unused)) int   xelp_dp4a(uint a, uint b, int acc) { return acc + dot_4x8packed_ss_int(a, b); }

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
static inline __attribute__((unused)) void xelp_sg16_quant_g32_opt(
        float v0, float v1, __global ushort * restrict X_q8, __global float * restrict X_sc,
        int tok, int g_in_tok, int K_g, int sc_t_stride, int lane) {
    const float am  = xelp_sg16_max(fmax(fabs(v0), fabs(v1)));
    const float dx  = am * (1.0f / 127.0f);
    const float isc = (am > 0.0f) ? (127.0f / am) : 0.0f;
    int q0 = convert_int_rte(v0 * isc), q1 = convert_int_rte(v1 * isc);
    q0 = (q0 < -127) ? -127 : ((q0 > 127) ? 127 : q0);
    q1 = (q1 < -127) ? -127 : ((q1 > 127) ? 127 : q1);
    const ulong dst_g = (ulong)tok * (ulong)K_g + (ulong)g_in_tok;
    X_q8[dst_g * 16UL + (ulong)lane] = (ushort)((uchar)(char)q0) | ((ushort)((uchar)(char)q1) << 8);
    if (lane == 0) {
        if (sc_t_stride > 0) X_sc[(ulong)g_in_tok * (ulong)sc_t_stride + (ulong)tok] = dx;
        else                 X_sc[dst_g] = dx;
    }
}
#endif // XELP_CL_COMMON_H

__constant char XELP_LM4_I8_TAB[16] = {
    -127, -96, -75, -58, -44, -30, -18, -6,
       6,  18,  30,  44,  58,  75,  96, 127
};

// ============================================================================
// 1A. Dense W4A8_G32 Signed-Shifted (0xF0F0F0F0u, 8-lane SoA, ZERO qsum!)
//     Weight layout: W_qs [M/8][K/32][4][8] u32, W_sc [M/8][K/32][8] half
// ============================================================================

// NT == 1: SIMD8, lws=64 (8 tiles = 64 rows/WG) -> 41.99 GB/s!
__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_dense_w4a8_nt1(
        const __global uint  * restrict W_qs,
        const __global half  * restrict W_sc,
        const __global uint4 * restrict X_q8,
        const __global float * restrict X_sc,
        __global float       * restrict Y,
        int M,
        int K,
        int tok_off) {
    const int tile = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
    if (tile * 8 >= M) return;
    const int lane = (int)get_sub_group_local_id();
    const int row  = tile * 8 + lane;

    const uint  G  = (uint)(K >> 5);
    const ulong xb = (ulong)tok_off * (ulong)G * 2UL;
    const ulong sb = (ulong)tok_off * (ulong)G;
    const __global uint * wq = W_qs + (ulong)tile * (ulong)G * 32UL;
    const __global half * ws = W_sc + (ulong)tile * (ulong)G * 8UL + (ulong)lane;

    float acc = 0.0f;
    __attribute__((opencl_unroll_hint(1)))
    for (uint g = 0u; g < G; ++g) {
        const uint4 w  = intel_sub_group_block_read4(wq + (ulong)g * 32UL);
        const float dw = convert_float(ws[(ulong)g * 8UL]) * 0.0625f;
        const uint4 x0 = X_q8[xb + (ulong)g * 2UL + 0UL];
        const uint4 x1 = X_q8[xb + (ulong)g * 2UL + 1UL];

        int id = 0;
        id = xelp_dp4a( w.x       & 0xF0F0F0F0u, x0.x, id);
        id = xelp_dp4a((w.x << 4) & 0xF0F0F0F0u, x0.y, id);
        id = xelp_dp4a( w.y       & 0xF0F0F0F0u, x0.z, id);
        id = xelp_dp4a((w.y << 4) & 0xF0F0F0F0u, x0.w, id);
        id = xelp_dp4a( w.z       & 0xF0F0F0F0u, x1.x, id);
        id = xelp_dp4a((w.z << 4) & 0xF0F0F0F0u, x1.y, id);
        id = xelp_dp4a( w.w       & 0xF0F0F0F0u, x1.z, id);
        id = xelp_dp4a((w.w << 4) & 0xF0F0F0F0u, x1.w, id);
        acc = fma(dw * X_sc[sb + (ulong)g], (float)id, acc);
    }
    if (row < M) Y[(ulong)tok_off * (ulong)M + (ulong)row] = acc;
}

// NT = 2..4: 2x M-Tiled SIMD8 (16 rows/SG, 128 rows/WG -> Groups = (M+127)/128)
__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_dense_w4a8_m16_nt4(
        const __global uint  * restrict W_qs,
        const __global half  * restrict W_sc,
        const __global uint4 * restrict X_q8,
        const __global float * restrict X_sc,
        __global float       * restrict Y,
        int M,
        int K,
        int tok_off,
        int nt) {
    const int tile0 = ((int)get_group_id(0) * 8 + (int)get_sub_group_id()) * 2;
    if (tile0 * 8 >= M) return;
    const int tile1 = tile0 + 1;
    const int lane  = (int)get_sub_group_local_id();
    const int row0  = tile0 * 8 + lane;
    const bool has1 = (tile1 * 8 < M);
    const int row1  = tile1 * 8 + lane;

    const uint  G  = (uint)(K >> 5);
    const ulong K4 = (ulong)G * 2UL;
    const __global uint * wq0 = W_qs + (ulong)tile0 * (ulong)G * 32UL;
    const __global half * ws0 = W_sc + (ulong)tile0 * (ulong)G * 8UL + (ulong)lane;
    const __global uint * wq1 = has1 ? (W_qs + (ulong)tile1 * (ulong)G * 32UL) : wq0;
    const __global half * ws1 = has1 ? (W_sc + (ulong)tile1 * (ulong)G * 8UL + (ulong)lane) : ws0;

    const int t0 = tok_off;
    const int t1 = (nt > 1) ? (tok_off + 1) : tok_off;
    const int t2 = (nt > 2) ? (tok_off + 2) : tok_off;
    const int t3 = (nt > 3) ? (tok_off + 3) : tok_off;

    float4 acc0 = (float4)(0.0f), acc1 = (float4)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (uint g = 0u; g < G; ++g) {
        const uint4 wa  = intel_sub_group_block_read4(wq0 + (ulong)g * 32UL);
        const uint4 wb  = intel_sub_group_block_read4(wq1 + (ulong)g * 32UL);
        const float dw0 = convert_float(ws0[(ulong)g * 8UL]) * 0.0625f;
        const float dw1 = convert_float(ws1[(ulong)g * 8UL]) * 0.0625f;
        int4 id0 = (int4)(0), id1 = (int4)(0);

        #define XELP_M16_4(WX_A, WY_A, WX_B, WY_B, XOFF) { \
            const uint a0 = (WX_A) & 0xF0F0F0F0u, a1 = ((WX_A) << 4) & 0xF0F0F0F0u; \
            const uint a2 = (WY_A) & 0xF0F0F0F0u, a3 = ((WY_A) << 4) & 0xF0F0F0F0u; \
            const uint b0 = (WX_B) & 0xF0F0F0F0u, b1 = ((WX_B) << 4) & 0xF0F0F0F0u; \
            const uint b2 = (WY_B) & 0xF0F0F0F0u, b3 = ((WY_B) << 4) & 0xF0F0F0F0u; \
            { const uint4 xv = X_q8[(ulong)t0*K4+(XOFF)]; id0.s0=xelp_dp4a(a0,xv.x,id0.s0); id0.s0=xelp_dp4a(a1,xv.y,id0.s0); id0.s0=xelp_dp4a(a2,xv.z,id0.s0); id0.s0=xelp_dp4a(a3,xv.w,id0.s0); id1.s0=xelp_dp4a(b0,xv.x,id1.s0); id1.s0=xelp_dp4a(b1,xv.y,id1.s0); id1.s0=xelp_dp4a(b2,xv.z,id1.s0); id1.s0=xelp_dp4a(b3,xv.w,id1.s0); } \
            { const uint4 xv = X_q8[(ulong)t1*K4+(XOFF)]; id0.s1=xelp_dp4a(a0,xv.x,id0.s1); id0.s1=xelp_dp4a(a1,xv.y,id0.s1); id0.s1=xelp_dp4a(a2,xv.z,id0.s1); id0.s1=xelp_dp4a(a3,xv.w,id0.s1); id1.s1=xelp_dp4a(b0,xv.x,id1.s1); id1.s1=xelp_dp4a(b1,xv.y,id1.s1); id1.s1=xelp_dp4a(b2,xv.z,id1.s1); id1.s1=xelp_dp4a(b3,xv.w,id1.s1); } \
            { const uint4 xv = X_q8[(ulong)t2*K4+(XOFF)]; id0.s2=xelp_dp4a(a0,xv.x,id0.s2); id0.s2=xelp_dp4a(a1,xv.y,id0.s2); id0.s2=xelp_dp4a(a2,xv.z,id0.s2); id0.s2=xelp_dp4a(a3,xv.w,id0.s2); id1.s2=xelp_dp4a(b0,xv.x,id1.s2); id1.s2=xelp_dp4a(b1,xv.y,id1.s2); id1.s2=xelp_dp4a(b2,xv.z,id1.s2); id1.s2=xelp_dp4a(b3,xv.w,id1.s2); } \
            { const uint4 xv = X_q8[(ulong)t3*K4+(XOFF)]; id0.s3=xelp_dp4a(a0,xv.x,id0.s3); id0.s3=xelp_dp4a(a1,xv.y,id0.s3); id0.s3=xelp_dp4a(a2,xv.z,id0.s3); id0.s3=xelp_dp4a(a3,xv.w,id0.s3); id1.s3=xelp_dp4a(b0,xv.x,id1.s3); id1.s3=xelp_dp4a(b1,xv.y,id1.s3); id1.s3=xelp_dp4a(b2,xv.z,id1.s3); id1.s3=xelp_dp4a(b3,xv.w,id1.s3); } }
        XELP_M16_4(wa.x, wa.y, wb.x, wb.y, (ulong)g * 2UL + 0UL)
        XELP_M16_4(wa.z, wa.w, wb.z, wb.w, (ulong)g * 2UL + 1UL)
        #undef XELP_M16_4

        { const float xs = X_sc[(ulong)t0*G+g]; acc0.s0=fma(dw0*xs,(float)id0.s0,acc0.s0); acc1.s0=fma(dw1*xs,(float)id1.s0,acc1.s0); }
        { const float xs = X_sc[(ulong)t1*G+g]; acc0.s1=fma(dw0*xs,(float)id0.s1,acc0.s1); acc1.s1=fma(dw1*xs,(float)id1.s1,acc1.s1); }
        { const float xs = X_sc[(ulong)t2*G+g]; acc0.s2=fma(dw0*xs,(float)id0.s2,acc0.s2); acc1.s2=fma(dw1*xs,(float)id1.s2,acc1.s2); }
        { const float xs = X_sc[(ulong)t3*G+g]; acc0.s3=fma(dw0*xs,(float)id0.s3,acc0.s3); acc1.s3=fma(dw1*xs,(float)id1.s3,acc1.s3); }
    }
    if (row0 < M) {
        Y[(ulong)(tok_off+0)*(ulong)M+row0]=acc0.s0;
        if (nt>1) Y[(ulong)(tok_off+1)*(ulong)M+row0]=acc0.s1;
        if (nt>2) Y[(ulong)(tok_off+2)*(ulong)M+row0]=acc0.s2;
        if (nt>3) Y[(ulong)(tok_off+3)*(ulong)M+row0]=acc0.s3;
    }
    if (has1 && row1 < M) {
        Y[(ulong)(tok_off+0)*(ulong)M+row1]=acc1.s0;
        if (nt>1) Y[(ulong)(tok_off+1)*(ulong)M+row1]=acc1.s1;
        if (nt>2) Y[(ulong)(tok_off+2)*(ulong)M+row1]=acc1.s2;
        if (nt>3) Y[(ulong)(tok_off+3)*(ulong)M+row1]=acc1.s3;
    }
}

// NT = 5..8: 2x M-Tiled SIMD8 (Phase 1 Breakthrough: 34.18 GB/s / 972 GOPS, +65.8%!)
__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_dense_w4a8_m16_nt8(
        const __global uint  * restrict W_qs,
        const __global half  * restrict W_sc,
        const __global uint4 * restrict X_q8,
        const __global float * restrict X_sc,
        __global float       * restrict Y,
        int M,
        int K,
        int tok_off,
        int nt) {
    const int tile0 = ((int)get_group_id(0) * 8 + (int)get_sub_group_id()) * 2;
    if (tile0 * 8 >= M) return;
    const int tile1 = tile0 + 1;
    const int lane  = (int)get_sub_group_local_id();
    const int row0  = tile0 * 8 + lane;
    const bool has1 = (tile1 * 8 < M);
    const int row1  = tile1 * 8 + lane;

    const uint  G  = (uint)(K >> 5);
    const ulong K4 = (ulong)G * 2UL;
    const __global uint * wq0 = W_qs + (ulong)tile0 * (ulong)G * 32UL;
    const __global half * ws0 = W_sc + (ulong)tile0 * (ulong)G * 8UL + (ulong)lane;
    const __global uint * wq1 = has1 ? (W_qs + (ulong)tile1 * (ulong)G * 32UL) : wq0;
    const __global half * ws1 = has1 ? (W_sc + (ulong)tile1 * (ulong)G * 8UL + (ulong)lane) : ws0;

    const int t0 = tok_off;
    const int t1 = (nt > 1) ? (tok_off + 1) : tok_off;
    const int t2 = (nt > 2) ? (tok_off + 2) : tok_off;
    const int t3 = (nt > 3) ? (tok_off + 3) : tok_off;
    const int t4 = (nt > 4) ? (tok_off + 4) : tok_off;
    const int t5 = (nt > 5) ? (tok_off + 5) : tok_off;
    const int t6 = (nt > 6) ? (tok_off + 6) : tok_off;
    const int t7 = (nt > 7) ? (tok_off + 7) : tok_off;

    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (uint g = 0u; g < G; ++g) {
        const uint4 wa  = intel_sub_group_block_read4(wq0 + (ulong)g * 32UL);
        const uint4 wb  = intel_sub_group_block_read4(wq1 + (ulong)g * 32UL);
        const float dw0 = convert_float(ws0[(ulong)g * 8UL]) * 0.0625f;
        const float dw1 = convert_float(ws1[(ulong)g * 8UL]) * 0.0625f;
        int8 id0 = (int8)(0), id1 = (int8)(0);

        {
            const uint a0 = wa.x & 0xF0F0F0F0u, a1 = (wa.x << 4) & 0xF0F0F0F0u;
            const uint a2 = wa.y & 0xF0F0F0F0u, a3 = (wa.y << 4) & 0xF0F0F0F0u;
            const uint b0 = wb.x & 0xF0F0F0F0u, b1 = (wb.x << 4) & 0xF0F0F0F0u;
            const uint b2 = wb.y & 0xF0F0F0F0u, b3 = (wb.y << 4) & 0xF0F0F0F0u;
            const ulong xo = (ulong)g * 2UL;
            #define _XSA(TT, C) { const uint4 xv=X_q8[(ulong)(TT)*K4+xo]; \
                id0.C=xelp_dp4a(a0,xv.x,id0.C); id0.C=xelp_dp4a(a1,xv.y,id0.C); id0.C=xelp_dp4a(a2,xv.z,id0.C); id0.C=xelp_dp4a(a3,xv.w,id0.C); \
                id1.C=xelp_dp4a(b0,xv.x,id1.C); id1.C=xelp_dp4a(b1,xv.y,id1.C); id1.C=xelp_dp4a(b2,xv.z,id1.C); id1.C=xelp_dp4a(b3,xv.w,id1.C); }
            _XSA(t0,s0) _XSA(t1,s1) _XSA(t2,s2) _XSA(t3,s3)
            _XSA(t4,s4) _XSA(t5,s5) _XSA(t6,s6) _XSA(t7,s7)
            #undef _XSA
        }
        {
            const uint a0 = wa.z & 0xF0F0F0F0u, a1 = (wa.z << 4) & 0xF0F0F0F0u;
            const uint a2 = wa.w & 0xF0F0F0F0u, a3 = (wa.w << 4) & 0xF0F0F0F0u;
            const uint b0 = wb.z & 0xF0F0F0F0u, b1 = (wb.z << 4) & 0xF0F0F0F0u;
            const uint b2 = wb.w & 0xF0F0F0F0u, b3 = (wb.w << 4) & 0xF0F0F0F0u;
            const ulong xo = (ulong)g * 2UL + 1UL;
            #define _XSB(TT, C) { const uint4 xv=X_q8[(ulong)(TT)*K4+xo]; \
                id0.C=xelp_dp4a(a0,xv.x,id0.C); id0.C=xelp_dp4a(a1,xv.y,id0.C); id0.C=xelp_dp4a(a2,xv.z,id0.C); id0.C=xelp_dp4a(a3,xv.w,id0.C); \
                id1.C=xelp_dp4a(b0,xv.x,id1.C); id1.C=xelp_dp4a(b1,xv.y,id1.C); id1.C=xelp_dp4a(b2,xv.z,id1.C); id1.C=xelp_dp4a(b3,xv.w,id1.C); }
            _XSB(t0,s0) _XSB(t1,s1) _XSB(t2,s2) _XSB(t3,s3)
            _XSB(t4,s4) _XSB(t5,s5) _XSB(t6,s6) _XSB(t7,s7)
            #undef _XSB
        }

        { const float xs = X_sc[(ulong)t0*G+g]; acc0.s0=fma(dw0*xs,(float)id0.s0,acc0.s0); acc1.s0=fma(dw1*xs,(float)id1.s0,acc1.s0); }
        { const float xs = X_sc[(ulong)t1*G+g]; acc0.s1=fma(dw0*xs,(float)id0.s1,acc0.s1); acc1.s1=fma(dw1*xs,(float)id1.s1,acc1.s1); }
        { const float xs = X_sc[(ulong)t2*G+g]; acc0.s2=fma(dw0*xs,(float)id0.s2,acc0.s2); acc1.s2=fma(dw1*xs,(float)id1.s2,acc1.s2); }
        { const float xs = X_sc[(ulong)t3*G+g]; acc0.s3=fma(dw0*xs,(float)id0.s3,acc0.s3); acc1.s3=fma(dw1*xs,(float)id1.s3,acc1.s3); }
        { const float xs = X_sc[(ulong)t4*G+g]; acc0.s4=fma(dw0*xs,(float)id0.s4,acc0.s4); acc1.s4=fma(dw1*xs,(float)id1.s4,acc1.s4); }
        { const float xs = X_sc[(ulong)t5*G+g]; acc0.s5=fma(dw0*xs,(float)id0.s5,acc0.s5); acc1.s5=fma(dw1*xs,(float)id1.s5,acc1.s5); }
        { const float xs = X_sc[(ulong)t6*G+g]; acc0.s6=fma(dw0*xs,(float)id0.s6,acc0.s6); acc1.s6=fma(dw1*xs,(float)id1.s6,acc1.s6); }
        { const float xs = X_sc[(ulong)t7*G+g]; acc0.s7=fma(dw0*xs,(float)id0.s7,acc0.s7); acc1.s7=fma(dw1*xs,(float)id1.s7,acc1.s7); }
    }
    if (row0 < M) {
        Y[(ulong)(tok_off+0)*(ulong)M+row0]=acc0.s0;
        if (nt>1) Y[(ulong)(tok_off+1)*(ulong)M+row0]=acc0.s1;
        if (nt>2) Y[(ulong)(tok_off+2)*(ulong)M+row0]=acc0.s2;
        if (nt>3) Y[(ulong)(tok_off+3)*(ulong)M+row0]=acc0.s3;
        if (nt>4) Y[(ulong)(tok_off+4)*(ulong)M+row0]=acc0.s4;
        if (nt>5) Y[(ulong)(tok_off+5)*(ulong)M+row0]=acc0.s5;
        if (nt>6) Y[(ulong)(tok_off+6)*(ulong)M+row0]=acc0.s6;
        if (nt>7) Y[(ulong)(tok_off+7)*(ulong)M+row0]=acc0.s7;
    }
    if (has1 && row1 < M) {
        Y[(ulong)(tok_off+0)*(ulong)M+row1]=acc1.s0;
        if (nt>1) Y[(ulong)(tok_off+1)*(ulong)M+row1]=acc1.s1;
        if (nt>2) Y[(ulong)(tok_off+2)*(ulong)M+row1]=acc1.s2;
        if (nt>3) Y[(ulong)(tok_off+3)*(ulong)M+row1]=acc1.s3;
        if (nt>4) Y[(ulong)(tok_off+4)*(ulong)M+row1]=acc1.s4;
        if (nt>5) Y[(ulong)(tok_off+5)*(ulong)M+row1]=acc1.s5;
        if (nt>6) Y[(ulong)(tok_off+6)*(ulong)M+row1]=acc1.s6;
        if (nt>7) Y[(ulong)(tok_off+7)*(ulong)M+row1]=acc1.s7;
    }
}

// ============================================================================
// 1B. Split-K Dense W4A8_G32 (Narrow M=256/512/1024/2048 -> Exact BATCH==SEQ!)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_dense_w4a8_sk_nt1(
        const __global uint  * restrict W_qs,
        const __global half  * restrict W_sc,
        const __global uint4 * restrict X_q8,
        const __global float * restrict X_sc,
        __global float       * restrict Y_part, // [SK][N_tot][M]
        int M,
        int K,
        int N_tot,
        int tok_off,
        int SK) {
    const int tile = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
    if (tile * 8 >= M) return;
    const int lane = (int)get_sub_group_local_id();
    const int row  = tile * 8 + lane;
    const int sk   = (int)get_group_id(1);

    const uint  G     = (uint)(K >> 5);
    const uint  chunk = (G + (uint)SK - 1u) / (uint)SK;
    const uint  g0    = (uint)sk * chunk;
    const uint  g1    = min(G, g0 + chunk);
    const ulong xb    = (ulong)tok_off * (ulong)G * 2UL;
    const ulong sb    = (ulong)tok_off * (ulong)G;
    const __global uint * wq = W_qs + (ulong)tile * (ulong)G * 32UL;
    const __global half * ws = W_sc + (ulong)tile * (ulong)G * 8UL + (ulong)lane;

    float acc = 0.0f;
    __attribute__((opencl_unroll_hint(1)))
    for (uint g = g0; g < g1; ++g) {
        const uint4 w  = intel_sub_group_block_read4(wq + (ulong)g * 32UL);
        const float dw = convert_float(ws[(ulong)g * 8UL]) * 0.0625f;
        const uint4 x0 = X_q8[xb + (ulong)g * 2UL + 0UL];
        const uint4 x1 = X_q8[xb + (ulong)g * 2UL + 1UL];
        int id = 0;
        id = xelp_dp4a( w.x       & 0xF0F0F0F0u, x0.x, id);
        id = xelp_dp4a((w.x << 4) & 0xF0F0F0F0u, x0.y, id);
        id = xelp_dp4a( w.y       & 0xF0F0F0F0u, x0.z, id);
        id = xelp_dp4a((w.y << 4) & 0xF0F0F0F0u, x0.w, id);
        id = xelp_dp4a( w.z       & 0xF0F0F0F0u, x1.x, id);
        id = xelp_dp4a((w.z << 4) & 0xF0F0F0F0u, x1.y, id);
        id = xelp_dp4a( w.w       & 0xF0F0F0F0u, x1.z, id);
        id = xelp_dp4a((w.w << 4) & 0xF0F0F0F0u, x1.w, id);
        acc = fma(dw * X_sc[sb + (ulong)g], (float)id, acc);
    }
    if (row < M) Y_part[((ulong)sk * (ulong)N_tot + (ulong)tok_off) * (ulong)M + (ulong)row] = acc;
}

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_dense_w4a8_sk_m16_nt4(
        const __global uint  * restrict W_qs,
        const __global half  * restrict W_sc,
        const __global uint4 * restrict X_q8,
        const __global float * restrict X_sc,
        __global float       * restrict Y_part,
        int M,
        int K,
        int N_tot,
        int tok_off,
        int nt,
        int SK) {
    const int tile0 = ((int)get_group_id(0) * 8 + (int)get_sub_group_id()) * 2;
    if (tile0 * 8 >= M) return;
    const int tile1 = tile0 + 1;
    const int lane  = (int)get_sub_group_local_id();
    const int row0  = tile0 * 8 + lane;
    const bool has1 = (tile1 * 8 < M);
    const int row1  = tile1 * 8 + lane;
    const int sk    = (int)get_group_id(1);

    const uint  G     = (uint)(K >> 5);
    const uint  chunk = (G + (uint)SK - 1u) / (uint)SK;
    const uint  g0    = (uint)sk * chunk;
    const uint  g1    = min(G, g0 + chunk);
    const ulong K4    = (ulong)G * 2UL;
    const __global uint * wq0 = W_qs + (ulong)tile0 * (ulong)G * 32UL;
    const __global half * ws0 = W_sc + (ulong)tile0 * (ulong)G * 8UL + (ulong)lane;
    const __global uint * wq1 = has1 ? (W_qs + (ulong)tile1 * (ulong)G * 32UL) : wq0;
    const __global half * ws1 = has1 ? (W_sc + (ulong)tile1 * (ulong)G * 8UL + (ulong)lane) : ws0;

    const int t0 = tok_off;
    const int t1 = (nt > 1) ? (tok_off + 1) : tok_off;
    const int t2 = (nt > 2) ? (tok_off + 2) : tok_off;
    const int t3 = (nt > 3) ? (tok_off + 3) : tok_off;

    float4 acc0 = (float4)(0.0f), acc1 = (float4)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (uint g = g0; g < g1; ++g) {
        const uint4 wa  = intel_sub_group_block_read4(wq0 + (ulong)g * 32UL);
        const uint4 wb  = intel_sub_group_block_read4(wq1 + (ulong)g * 32UL);
        const float dw0 = convert_float(ws0[(ulong)g * 8UL]) * 0.0625f;
        const float dw1 = convert_float(ws1[(ulong)g * 8UL]) * 0.0625f;
        int4 id0 = (int4)(0), id1 = (int4)(0);
        {
            const uint a0 = wa.x & 0xF0F0F0F0u, a1 = (wa.x << 4) & 0xF0F0F0F0u;
            const uint a2 = wa.y & 0xF0F0F0F0u, a3 = (wa.y << 4) & 0xF0F0F0F0u;
            const uint b0 = wb.x & 0xF0F0F0F0u, b1 = (wb.x << 4) & 0xF0F0F0F0u;
            const uint b2 = wb.y & 0xF0F0F0F0u, b3 = (wb.y << 4) & 0xF0F0F0F0u;
            const ulong xo = (ulong)g * 2UL;
            #define _XSK4A(TT, C) { const uint4 xv=X_q8[(ulong)(TT)*K4+xo]; \
                id0.C=xelp_dp4a(a0,xv.x,id0.C); id0.C=xelp_dp4a(a1,xv.y,id0.C); id0.C=xelp_dp4a(a2,xv.z,id0.C); id0.C=xelp_dp4a(a3,xv.w,id0.C); \
                id1.C=xelp_dp4a(b0,xv.x,id1.C); id1.C=xelp_dp4a(b1,xv.y,id1.C); id1.C=xelp_dp4a(b2,xv.z,id1.C); id1.C=xelp_dp4a(b3,xv.w,id1.C); }
            _XSK4A(t0,s0) _XSK4A(t1,s1) _XSK4A(t2,s2) _XSK4A(t3,s3)
            #undef _XSK4A
        }
        {
            const uint a0 = wa.z & 0xF0F0F0F0u, a1 = (wa.z << 4) & 0xF0F0F0F0u;
            const uint a2 = wa.w & 0xF0F0F0F0u, a3 = (wa.w << 4) & 0xF0F0F0F0u;
            const uint b0 = wb.z & 0xF0F0F0F0u, b1 = (wb.z << 4) & 0xF0F0F0F0u;
            const uint b2 = wb.w & 0xF0F0F0F0u, b3 = (wb.w << 4) & 0xF0F0F0F0u;
            const ulong xo = (ulong)g * 2UL + 1UL;
            #define _XSK4B(TT, C) { const uint4 xv=X_q8[(ulong)(TT)*K4+xo]; \
                id0.C=xelp_dp4a(a0,xv.x,id0.C); id0.C=xelp_dp4a(a1,xv.y,id0.C); id0.C=xelp_dp4a(a2,xv.z,id0.C); id0.C=xelp_dp4a(a3,xv.w,id0.C); \
                id1.C=xelp_dp4a(b0,xv.x,id1.C); id1.C=xelp_dp4a(b1,xv.y,id1.C); id1.C=xelp_dp4a(b2,xv.z,id1.C); id1.C=xelp_dp4a(b3,xv.w,id1.C); }
            _XSK4B(t0,s0) _XSK4B(t1,s1) _XSK4B(t2,s2) _XSK4B(t3,s3)
            #undef _XSK4B
        }
        { const float xs = X_sc[(ulong)t0*G+g]; acc0.s0=fma(dw0*xs,(float)id0.s0,acc0.s0); acc1.s0=fma(dw1*xs,(float)id1.s0,acc1.s0); }
        { const float xs = X_sc[(ulong)t1*G+g]; acc0.s1=fma(dw0*xs,(float)id0.s1,acc0.s1); acc1.s1=fma(dw1*xs,(float)id1.s1,acc1.s1); }
        { const float xs = X_sc[(ulong)t2*G+g]; acc0.s2=fma(dw0*xs,(float)id0.s2,acc0.s2); acc1.s2=fma(dw1*xs,(float)id1.s2,acc1.s2); }
        { const float xs = X_sc[(ulong)t3*G+g]; acc0.s3=fma(dw0*xs,(float)id0.s3,acc0.s3); acc1.s3=fma(dw1*xs,(float)id1.s3,acc1.s3); }
    }
    const ulong yb = (ulong)sk * (ulong)N_tot * (ulong)M;
    if (row0 < M) {
        Y_part[yb+(ulong)(tok_off+0)*(ulong)M+row0]=acc0.s0;
        if (nt>1) Y_part[yb+(ulong)(tok_off+1)*(ulong)M+row0]=acc0.s1;
        if (nt>2) Y_part[yb+(ulong)(tok_off+2)*(ulong)M+row0]=acc0.s2;
        if (nt>3) Y_part[yb+(ulong)(tok_off+3)*(ulong)M+row0]=acc0.s3;
    }
    if (has1 && row1 < M) {
        Y_part[yb+(ulong)(tok_off+0)*(ulong)M+row1]=acc1.s0;
        if (nt>1) Y_part[yb+(ulong)(tok_off+1)*(ulong)M+row1]=acc1.s1;
        if (nt>2) Y_part[yb+(ulong)(tok_off+2)*(ulong)M+row1]=acc1.s2;
        if (nt>3) Y_part[yb+(ulong)(tok_off+3)*(ulong)M+row1]=acc1.s3;
    }
}

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_dense_w4a8_sk_m16_nt8(
        const __global uint  * restrict W_qs,
        const __global half  * restrict W_sc,
        const __global uint4 * restrict X_q8,
        const __global float * restrict X_sc,
        __global float       * restrict Y_part,
        int M,
        int K,
        int N_tot,
        int tok_off,
        int nt,
        int SK) {
    const int tile0 = ((int)get_group_id(0) * 8 + (int)get_sub_group_id()) * 2;
    if (tile0 * 8 >= M) return;
    const int tile1 = tile0 + 1;
    const int lane  = (int)get_sub_group_local_id();
    const int row0  = tile0 * 8 + lane;
    const bool has1 = (tile1 * 8 < M);
    const int row1  = tile1 * 8 + lane;
    const int sk    = (int)get_group_id(1);

    const uint  G     = (uint)(K >> 5);
    const uint  chunk = (G + (uint)SK - 1u) / (uint)SK;
    const uint  g0    = (uint)sk * chunk;
    const uint  g1    = min(G, g0 + chunk);
    const ulong K4    = (ulong)G * 2UL;
    const __global uint * wq0 = W_qs + (ulong)tile0 * (ulong)G * 32UL;
    const __global half * ws0 = W_sc + (ulong)tile0 * (ulong)G * 8UL + (ulong)lane;
    const __global uint * wq1 = has1 ? (W_qs + (ulong)tile1 * (ulong)G * 32UL) : wq0;
    const __global half * ws1 = has1 ? (W_sc + (ulong)tile1 * (ulong)G * 8UL + (ulong)lane) : ws0;

    const int t0 = tok_off;
    const int t1 = (nt > 1) ? (tok_off + 1) : tok_off;
    const int t2 = (nt > 2) ? (tok_off + 2) : tok_off;
    const int t3 = (nt > 3) ? (tok_off + 3) : tok_off;
    const int t4 = (nt > 4) ? (tok_off + 4) : tok_off;
    const int t5 = (nt > 5) ? (tok_off + 5) : tok_off;
    const int t6 = (nt > 6) ? (tok_off + 6) : tok_off;
    const int t7 = (nt > 7) ? (tok_off + 7) : tok_off;

    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (uint g = g0; g < g1; ++g) {
        const uint4 wa  = intel_sub_group_block_read4(wq0 + (ulong)g * 32UL);
        const uint4 wb  = intel_sub_group_block_read4(wq1 + (ulong)g * 32UL);
        const float dw0 = convert_float(ws0[(ulong)g * 8UL]) * 0.0625f;
        const float dw1 = convert_float(ws1[(ulong)g * 8UL]) * 0.0625f;
        int8 id0 = (int8)(0), id1 = (int8)(0);
        {
            const uint a0 = wa.x & 0xF0F0F0F0u, a1 = (wa.x << 4) & 0xF0F0F0F0u;
            const uint a2 = wa.y & 0xF0F0F0F0u, a3 = (wa.y << 4) & 0xF0F0F0F0u;
            const uint b0 = wb.x & 0xF0F0F0F0u, b1 = (wb.x << 4) & 0xF0F0F0F0u;
            const uint b2 = wb.y & 0xF0F0F0F0u, b3 = (wb.y << 4) & 0xF0F0F0F0u;
            const ulong xo = (ulong)g * 2UL;
            #define _XSK8A(TT, C) { const uint4 xv=X_q8[(ulong)(TT)*K4+xo]; \
                id0.C=xelp_dp4a(a0,xv.x,id0.C); id0.C=xelp_dp4a(a1,xv.y,id0.C); id0.C=xelp_dp4a(a2,xv.z,id0.C); id0.C=xelp_dp4a(a3,xv.w,id0.C); \
                id1.C=xelp_dp4a(b0,xv.x,id1.C); id1.C=xelp_dp4a(b1,xv.y,id1.C); id1.C=xelp_dp4a(b2,xv.z,id1.C); id1.C=xelp_dp4a(b3,xv.w,id1.C); }
            _XSK8A(t0,s0) _XSK8A(t1,s1) _XSK8A(t2,s2) _XSK8A(t3,s3)
            _XSK8A(t4,s4) _XSK8A(t5,s5) _XSK8A(t6,s6) _XSK8A(t7,s7)
            #undef _XSK8A
        }
        {
            const uint a0 = wa.z & 0xF0F0F0F0u, a1 = (wa.z << 4) & 0xF0F0F0F0u;
            const uint a2 = wa.w & 0xF0F0F0F0u, a3 = (wa.w << 4) & 0xF0F0F0F0u;
            const uint b0 = wb.z & 0xF0F0F0F0u, b1 = (wb.z << 4) & 0xF0F0F0F0u;
            const uint b2 = wb.w & 0xF0F0F0F0u, b3 = (wb.w << 4) & 0xF0F0F0F0u;
            const ulong xo = (ulong)g * 2UL + 1UL;
            #define _XSK8B(TT, C) { const uint4 xv=X_q8[(ulong)(TT)*K4+xo]; \
                id0.C=xelp_dp4a(a0,xv.x,id0.C); id0.C=xelp_dp4a(a1,xv.y,id0.C); id0.C=xelp_dp4a(a2,xv.z,id0.C); id0.C=xelp_dp4a(a3,xv.w,id0.C); \
                id1.C=xelp_dp4a(b0,xv.x,id1.C); id1.C=xelp_dp4a(b1,xv.y,id1.C); id1.C=xelp_dp4a(b2,xv.z,id1.C); id1.C=xelp_dp4a(b3,xv.w,id1.C); }
            _XSK8B(t0,s0) _XSK8B(t1,s1) _XSK8B(t2,s2) _XSK8B(t3,s3)
            _XSK8B(t4,s4) _XSK8B(t5,s5) _XSK8B(t6,s6) _XSK8B(t7,s7)
            #undef _XSK8B
        }
        { const float xs = X_sc[(ulong)t0*G+g]; acc0.s0=fma(dw0*xs,(float)id0.s0,acc0.s0); acc1.s0=fma(dw1*xs,(float)id1.s0,acc1.s0); }
        { const float xs = X_sc[(ulong)t1*G+g]; acc0.s1=fma(dw0*xs,(float)id0.s1,acc0.s1); acc1.s1=fma(dw1*xs,(float)id1.s1,acc1.s1); }
        { const float xs = X_sc[(ulong)t2*G+g]; acc0.s2=fma(dw0*xs,(float)id0.s2,acc0.s2); acc1.s2=fma(dw1*xs,(float)id1.s2,acc1.s2); }
        { const float xs = X_sc[(ulong)t3*G+g]; acc0.s3=fma(dw0*xs,(float)id0.s3,acc0.s3); acc1.s3=fma(dw1*xs,(float)id1.s3,acc1.s3); }
        { const float xs = X_sc[(ulong)t4*G+g]; acc0.s4=fma(dw0*xs,(float)id0.s4,acc0.s4); acc1.s4=fma(dw1*xs,(float)id1.s4,acc1.s4); }
        { const float xs = X_sc[(ulong)t5*G+g]; acc0.s5=fma(dw0*xs,(float)id0.s5,acc0.s5); acc1.s5=fma(dw1*xs,(float)id1.s5,acc1.s5); }
        { const float xs = X_sc[(ulong)t6*G+g]; acc0.s6=fma(dw0*xs,(float)id0.s6,acc0.s6); acc1.s6=fma(dw1*xs,(float)id1.s6,acc1.s6); }
        { const float xs = X_sc[(ulong)t7*G+g]; acc0.s7=fma(dw0*xs,(float)id0.s7,acc0.s7); acc1.s7=fma(dw1*xs,(float)id1.s7,acc1.s7); }
    }
    const ulong yb = (ulong)sk * (ulong)N_tot * (ulong)M;
    if (row0 < M) {
        Y_part[yb+(ulong)(tok_off+0)*(ulong)M+row0]=acc0.s0;
        if (nt>1) Y_part[yb+(ulong)(tok_off+1)*(ulong)M+row0]=acc0.s1;
        if (nt>2) Y_part[yb+(ulong)(tok_off+2)*(ulong)M+row0]=acc0.s2;
        if (nt>3) Y_part[yb+(ulong)(tok_off+3)*(ulong)M+row0]=acc0.s3;
        if (nt>4) Y_part[yb+(ulong)(tok_off+4)*(ulong)M+row0]=acc0.s4;
        if (nt>5) Y_part[yb+(ulong)(tok_off+5)*(ulong)M+row0]=acc0.s5;
        if (nt>6) Y_part[yb+(ulong)(tok_off+6)*(ulong)M+row0]=acc0.s6;
        if (nt>7) Y_part[yb+(ulong)(tok_off+7)*(ulong)M+row0]=acc0.s7;
    }
    if (has1 && row1 < M) {
        Y_part[yb+(ulong)(tok_off+0)*(ulong)M+row1]=acc1.s0;
        if (nt>1) Y_part[yb+(ulong)(tok_off+1)*(ulong)M+row1]=acc1.s1;
        if (nt>2) Y_part[yb+(ulong)(tok_off+2)*(ulong)M+row1]=acc1.s2;
        if (nt>3) Y_part[yb+(ulong)(tok_off+3)*(ulong)M+row1]=acc1.s3;
        if (nt>4) Y_part[yb+(ulong)(tok_off+4)*(ulong)M+row1]=acc1.s4;
        if (nt>5) Y_part[yb+(ulong)(tok_off+5)*(ulong)M+row1]=acc1.s5;
        if (nt>6) Y_part[yb+(ulong)(tok_off+6)*(ulong)M+row1]=acc1.s6;
        if (nt>7) Y_part[yb+(ulong)(tok_off+7)*(ulong)M+row1]=acc1.s7;
    }
}

// Deterministic Split-K Reduce: Y_part[SK][N][M] -> Y[N][M]
// Groups: ((M+63)/64, N, 1), Local: (64, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_dense_sk_reduce(
        const __global float * restrict Y_part,
        __global float       * restrict Y,
        int M,
        int N,
        int SK) {
    const int row = (int)get_group_id(0) * 64 + (int)get_local_id(0);
    const int tok = (int)get_group_id(1);
    if (row >= M || tok >= N) return;
    float s = 0.0f;
    for (int sk = 0; sk < SK; ++sk) {
        s += Y_part[((ulong)sk * (ulong)N + (ulong)tok) * (ulong)M + (ulong)row];
    }
    Y[(ulong)tok * (ulong)M + (ulong)row] = s;
}

// ============================================================================
// 1C. Prefill Tiled DP4A GEMM (W4A8_G32, BM=64 x BN=32, 1.15 KiB SLM, 1.00 TOPS!)
//     Groups: ((M+63)/64, (N+31)/32, 1), Local: (128, 1, 1) [16 x SIMD8]
//     X_sc_T is transposed [K/32][N] float!
// ============================================================================
__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void xelp_prefill_w4a8_m64n32(
        const __global uint  * restrict W_qs,
        const __global half  * restrict W_sc,
        const __global uint  * restrict X_q8,
        const __global float * restrict X_sc_T,
        __global float       * restrict Y,
        int M,
        int K,
        int N) {
    __local uint  s_x[32][8];
    __local float s_sc[32];

    const int tid    = (int)get_local_id(0);
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int sg_m   = sg & 3;
    const int sg_n   = sg >> 2;

    const int m_base = (int)get_group_id(0) * 64;
    const int n_base = (int)get_group_id(1) * 32;
    const int tile0  = (m_base >> 3) + sg_m * 2;
    const int tile1  = tile0 + 1;
    const int row0   = tile0 * 8 + lane;
    const int row1   = tile1 * 8 + lane;
    const bool has0  = (tile0 * 8 < M);
    const bool has1  = (tile1 * 8 < M);
    const int nt0    = sg_n * 8;

    const uint  G  = (uint)(K >> 5);
    const ulong K4 = (ulong)G * 8UL;
    const __global uint * wq0 = has0 ? (W_qs + (ulong)tile0 * (ulong)G * 32UL) : W_qs;
    const __global half * ws0 = has0 ? (W_sc + (ulong)tile0 * (ulong)G * 8UL + (ulong)lane) : W_sc;
    const __global uint * wq1 = has1 ? (W_qs + (ulong)tile1 * (ulong)G * 32UL) : wq0;
    const __global half * ws1 = has1 ? (W_sc + (ulong)tile1 * (ulong)G * 8UL + (ulong)lane) : ws0;

    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);
    const int ld_t  = tid >> 2;
    const int ld_k2 = tid & 3;

    __attribute__((opencl_unroll_hint(1)))
    for (uint g = 0u; g < G; ++g) {
        const int gtok = n_base + ld_t;
        if (gtok < N) {
            const ulong xb = (ulong)gtok * K4 + (ulong)g * 8UL + (ulong)(ld_k2 * 2);
            s_x[ld_t][ld_k2 * 2 + 0] = X_q8[xb + 0UL];
            s_x[ld_t][ld_k2 * 2 + 1] = X_q8[xb + 1UL];
        } else {
            s_x[ld_t][ld_k2 * 2 + 0] = 0u;
            s_x[ld_t][ld_k2 * 2 + 1] = 0u;
        }
        if (tid < 32) {
            const int st = n_base + tid;
            s_sc[tid] = (st < N) ? X_sc_T[(ulong)g * (ulong)N + (ulong)st] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const uint4 wa  = intel_sub_group_block_read4(wq0 + (ulong)g * 32UL);
        const uint4 wb  = intel_sub_group_block_read4(wq1 + (ulong)g * 32UL);
        const float dw0 = convert_float(ws0[(ulong)g * 8UL]) * 0.0625f;
        const float dw1 = convert_float(ws1[(ulong)g * 8UL]) * 0.0625f;

        int8 id0 = (int8)(0), id1 = (int8)(0);
        #define XELP_PFP(WA_W, WB_W, K0, K1) { \
            const uint a0 = (WA_W) & 0xF0F0F0F0u, a1 = ((WA_W) << 4) & 0xF0F0F0F0u; \
            const uint b0 = (WB_W) & 0xF0F0F0F0u, b1 = ((WB_W) << 4) & 0xF0F0F0F0u; \
            { const uint x0=s_x[nt0+0][K0],x1=s_x[nt0+0][K1]; id0.s0=xelp_dp4a(a0,x0,id0.s0); id0.s0=xelp_dp4a(a1,x1,id0.s0); id1.s0=xelp_dp4a(b0,x0,id1.s0); id1.s0=xelp_dp4a(b1,x1,id1.s0); } \
            { const uint x0=s_x[nt0+1][K0],x1=s_x[nt0+1][K1]; id0.s1=xelp_dp4a(a0,x0,id0.s1); id0.s1=xelp_dp4a(a1,x1,id0.s1); id1.s1=xelp_dp4a(b0,x0,id1.s1); id1.s1=xelp_dp4a(b1,x1,id1.s1); } \
            { const uint x0=s_x[nt0+2][K0],x1=s_x[nt0+2][K1]; id0.s2=xelp_dp4a(a0,x0,id0.s2); id0.s2=xelp_dp4a(a1,x1,id0.s2); id1.s2=xelp_dp4a(b0,x0,id1.s2); id1.s2=xelp_dp4a(b1,x1,id1.s2); } \
            { const uint x0=s_x[nt0+3][K0],x1=s_x[nt0+3][K1]; id0.s3=xelp_dp4a(a0,x0,id0.s3); id0.s3=xelp_dp4a(a1,x1,id0.s3); id1.s3=xelp_dp4a(b0,x0,id1.s3); id1.s3=xelp_dp4a(b1,x1,id1.s3); } \
            { const uint x0=s_x[nt0+4][K0],x1=s_x[nt0+4][K1]; id0.s4=xelp_dp4a(a0,x0,id0.s4); id0.s4=xelp_dp4a(a1,x1,id0.s4); id1.s4=xelp_dp4a(b0,x0,id1.s4); id1.s4=xelp_dp4a(b1,x1,id1.s4); } \
            { const uint x0=s_x[nt0+5][K0],x1=s_x[nt0+5][K1]; id0.s5=xelp_dp4a(a0,x0,id0.s5); id0.s5=xelp_dp4a(a1,x1,id0.s5); id1.s5=xelp_dp4a(b0,x0,id1.s5); id1.s5=xelp_dp4a(b1,x1,id1.s5); } \
            { const uint x0=s_x[nt0+6][K0],x1=s_x[nt0+6][K1]; id0.s6=xelp_dp4a(a0,x0,id0.s6); id0.s6=xelp_dp4a(a1,x1,id0.s6); id1.s6=xelp_dp4a(b0,x0,id1.s6); id1.s6=xelp_dp4a(b1,x1,id1.s6); } \
            { const uint x0=s_x[nt0+7][K0],x1=s_x[nt0+7][K1]; id0.s7=xelp_dp4a(a0,x0,id0.s7); id0.s7=xelp_dp4a(a1,x1,id0.s7); id1.s7=xelp_dp4a(b0,x0,id1.s7); id1.s7=xelp_dp4a(b1,x1,id1.s7); } }
        XELP_PFP(wa.x, wb.x, 0, 1) XELP_PFP(wa.y, wb.y, 2, 3)
        XELP_PFP(wa.z, wb.z, 4, 5) XELP_PFP(wa.w, wb.w, 6, 7)
        #undef XELP_PFP

        acc0.s0=fma(dw0*s_sc[nt0+0],(float)id0.s0,acc0.s0); acc1.s0=fma(dw1*s_sc[nt0+0],(float)id1.s0,acc1.s0);
        acc0.s1=fma(dw0*s_sc[nt0+1],(float)id0.s1,acc0.s1); acc1.s1=fma(dw1*s_sc[nt0+1],(float)id1.s1,acc1.s1);
        acc0.s2=fma(dw0*s_sc[nt0+2],(float)id0.s2,acc0.s2); acc1.s2=fma(dw1*s_sc[nt0+2],(float)id1.s2,acc1.s2);
        acc0.s3=fma(dw0*s_sc[nt0+3],(float)id0.s3,acc0.s3); acc1.s3=fma(dw1*s_sc[nt0+3],(float)id1.s3,acc1.s3);
        acc0.s4=fma(dw0*s_sc[nt0+4],(float)id0.s4,acc0.s4); acc1.s4=fma(dw1*s_sc[nt0+4],(float)id1.s4,acc1.s4);
        acc0.s5=fma(dw0*s_sc[nt0+5],(float)id0.s5,acc0.s5); acc1.s5=fma(dw1*s_sc[nt0+5],(float)id1.s5,acc1.s5);
        acc0.s6=fma(dw0*s_sc[nt0+6],(float)id0.s6,acc0.s6); acc1.s6=fma(dw1*s_sc[nt0+6],(float)id1.s6,acc1.s6);
        acc0.s7=fma(dw0*s_sc[nt0+7],(float)id0.s7,acc0.s7); acc1.s7=fma(dw1*s_sc[nt0+7],(float)id1.s7,acc1.s7);
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    #define XELP_PFS(K, C) if (n_base + nt0 + (K) < N) { \
        if (row0 < M) Y[(ulong)(n_base + nt0 + (K)) * (ulong)M + (ulong)row0] = acc0.C; \
        if (row1 < M) Y[(ulong)(n_base + nt0 + (K)) * (ulong)M + (ulong)row1] = acc1.C; }
    XELP_PFS(0,s0) XELP_PFS(1,s1) XELP_PFS(2,s2) XELP_PFS(3,s3)
    XELP_PFS(4,s4) XELP_PFS(5,s5) XELP_PFS(6,s6) XELP_PFS(7,s7)
    #undef XELP_PFS
}

// Split-K Prefill Tiled DP4A GEMM (for hc_down [256, 8192] & shexp_gu [1024, 2048])
// Groups: ((M+63)/64, (N+31)/32, SK), Local: (128, 1, 1)
__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void xelp_prefill_w4a8_sk_m64n32(
        const __global uint  * restrict W_qs,
        const __global half  * restrict W_sc,
        const __global uint  * restrict X_q8,
        const __global float * restrict X_sc_T,
        __global float       * restrict Y_part,
        int M,
        int K,
        int N,
        int SK) {
    __local uint  s_x[32][8];
    __local float s_sc[32];

    const int tid    = (int)get_local_id(0);
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int sg_m   = sg & 3;
    const int sg_n   = sg >> 2;
    const int sk     = (int)get_group_id(2);

    const int m_base = (int)get_group_id(0) * 64;
    const int n_base = (int)get_group_id(1) * 32;
    const int tile0  = (m_base >> 3) + sg_m * 2;
    const int tile1  = tile0 + 1;
    const int row0   = tile0 * 8 + lane;
    const int row1   = tile1 * 8 + lane;
    const bool has0  = (tile0 * 8 < M);
    const bool has1  = (tile1 * 8 < M);
    const int nt0    = sg_n * 8;

    const uint  G     = (uint)(K >> 5);
    const uint  chunk = (G + (uint)SK - 1u) / (uint)SK;
    const uint  g0    = (uint)sk * chunk;
    const uint  g1    = min(G, g0 + chunk);
    const ulong K4    = (ulong)G * 8UL;
    const __global uint * wq0 = has0 ? (W_qs + (ulong)tile0 * (ulong)G * 32UL) : W_qs;
    const __global half * ws0 = has0 ? (W_sc + (ulong)tile0 * (ulong)G * 8UL + (ulong)lane) : W_sc;
    const __global uint * wq1 = has1 ? (W_qs + (ulong)tile1 * (ulong)G * 32UL) : wq0;
    const __global half * ws1 = has1 ? (W_sc + (ulong)tile1 * (ulong)G * 8UL + (ulong)lane) : ws0;

    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);
    const int ld_t  = tid >> 2;
    const int ld_k2 = tid & 3;

    __attribute__((opencl_unroll_hint(1)))
    for (uint g = g0; g < g1; ++g) {
        const int gtok = n_base + ld_t;
        if (gtok < N) {
            const ulong xb = (ulong)gtok * K4 + (ulong)g * 8UL + (ulong)(ld_k2 * 2);
            s_x[ld_t][ld_k2 * 2 + 0] = X_q8[xb + 0UL];
            s_x[ld_t][ld_k2 * 2 + 1] = X_q8[xb + 1UL];
        } else {
            s_x[ld_t][ld_k2 * 2 + 0] = 0u;
            s_x[ld_t][ld_k2 * 2 + 1] = 0u;
        }
        if (tid < 32) {
            const int st = n_base + tid;
            s_sc[tid] = (st < N) ? X_sc_T[(ulong)g * (ulong)N + (ulong)st] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const uint4 wa  = intel_sub_group_block_read4(wq0 + (ulong)g * 32UL);
        const uint4 wb  = intel_sub_group_block_read4(wq1 + (ulong)g * 32UL);
        const float dw0 = convert_float(ws0[(ulong)g * 8UL]) * 0.0625f;
        const float dw1 = convert_float(ws1[(ulong)g * 8UL]) * 0.0625f;

        int8 id0 = (int8)(0), id1 = (int8)(0);
        #define XELP_PFSKP(WA_W, WB_W, K0, K1) { \
            const uint a0 = (WA_W) & 0xF0F0F0F0u, a1 = ((WA_W) << 4) & 0xF0F0F0F0u; \
            const uint b0 = (WB_W) & 0xF0F0F0F0u, b1 = ((WB_W) << 4) & 0xF0F0F0F0u; \
            { const uint x0=s_x[nt0+0][K0],x1=s_x[nt0+0][K1]; id0.s0=xelp_dp4a(a0,x0,id0.s0); id0.s0=xelp_dp4a(a1,x1,id0.s0); id1.s0=xelp_dp4a(b0,x0,id1.s0); id1.s0=xelp_dp4a(b1,x1,id1.s0); } \
            { const uint x0=s_x[nt0+1][K0],x1=s_x[nt0+1][K1]; id0.s1=xelp_dp4a(a0,x0,id0.s1); id0.s1=xelp_dp4a(a1,x1,id0.s1); id1.s1=xelp_dp4a(b0,x0,id1.s1); id1.s1=xelp_dp4a(b1,x1,id1.s1); } \
            { const uint x0=s_x[nt0+2][K0],x1=s_x[nt0+2][K1]; id0.s2=xelp_dp4a(a0,x0,id0.s2); id0.s2=xelp_dp4a(a1,x1,id0.s2); id1.s2=xelp_dp4a(b0,x0,id1.s2); id1.s2=xelp_dp4a(b1,x1,id1.s2); } \
            { const uint x0=s_x[nt0+3][K0],x1=s_x[nt0+3][K1]; id0.s3=xelp_dp4a(a0,x0,id0.s3); id0.s3=xelp_dp4a(a1,x1,id0.s3); id1.s3=xelp_dp4a(b0,x0,id1.s3); id1.s3=xelp_dp4a(b1,x1,id1.s3); } \
            { const uint x0=s_x[nt0+4][K0],x1=s_x[nt0+4][K1]; id0.s4=xelp_dp4a(a0,x0,id0.s4); id0.s4=xelp_dp4a(a1,x1,id0.s4); id1.s4=xelp_dp4a(b0,x0,id1.s4); id1.s4=xelp_dp4a(b1,x1,id1.s4); } \
            { const uint x0=s_x[nt0+5][K0],x1=s_x[nt0+5][K1]; id0.s5=xelp_dp4a(a0,x0,id0.s5); id0.s5=xelp_dp4a(a1,x1,id0.s5); id1.s5=xelp_dp4a(b0,x0,id1.s5); id1.s5=xelp_dp4a(b1,x1,id1.s5); } \
            { const uint x0=s_x[nt0+6][K0],x1=s_x[nt0+6][K1]; id0.s6=xelp_dp4a(a0,x0,id0.s6); id0.s6=xelp_dp4a(a1,x1,id0.s6); id1.s6=xelp_dp4a(b0,x0,id1.s6); id1.s6=xelp_dp4a(b1,x1,id1.s6); } \
            { const uint x0=s_x[nt0+7][K0],x1=s_x[nt0+7][K1]; id0.s7=xelp_dp4a(a0,x0,id0.s7); id0.s7=xelp_dp4a(a1,x1,id0.s7); id1.s7=xelp_dp4a(b0,x0,id1.s7); id1.s7=xelp_dp4a(b1,x1,id1.s7); } }
        XELP_PFSKP(wa.x, wb.x, 0, 1) XELP_PFSKP(wa.y, wb.y, 2, 3)
        XELP_PFSKP(wa.z, wb.z, 4, 5) XELP_PFSKP(wa.w, wb.w, 6, 7)
        #undef XELP_PFSKP

        acc0.s0=fma(dw0*s_sc[nt0+0],(float)id0.s0,acc0.s0); acc1.s0=fma(dw1*s_sc[nt0+0],(float)id1.s0,acc1.s0);
        acc0.s1=fma(dw0*s_sc[nt0+1],(float)id0.s1,acc0.s1); acc1.s1=fma(dw1*s_sc[nt0+1],(float)id1.s1,acc1.s1);
        acc0.s2=fma(dw0*s_sc[nt0+2],(float)id0.s2,acc0.s2); acc1.s2=fma(dw1*s_sc[nt0+2],(float)id1.s2,acc1.s2);
        acc0.s3=fma(dw0*s_sc[nt0+3],(float)id0.s3,acc0.s3); acc1.s3=fma(dw1*s_sc[nt0+3],(float)id1.s3,acc1.s3);
        acc0.s4=fma(dw0*s_sc[nt0+4],(float)id0.s4,acc0.s4); acc1.s4=fma(dw1*s_sc[nt0+4],(float)id1.s4,acc1.s4);
        acc0.s5=fma(dw0*s_sc[nt0+5],(float)id0.s5,acc0.s5); acc1.s5=fma(dw1*s_sc[nt0+5],(float)id1.s5,acc1.s5);
        acc0.s6=fma(dw0*s_sc[nt0+6],(float)id0.s6,acc0.s6); acc1.s6=fma(dw1*s_sc[nt0+6],(float)id1.s6,acc1.s6);
        acc0.s7=fma(dw0*s_sc[nt0+7],(float)id0.s7,acc0.s7); acc1.s7=fma(dw1*s_sc[nt0+7],(float)id1.s7,acc1.s7);
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const ulong yb = (ulong)sk * (ulong)N * (ulong)M;
    #define XELP_PFSKS(K, C) if (n_base + nt0 + (K) < N) { \
        if (row0 < M) Y_part[yb + (ulong)(n_base + nt0 + (K)) * (ulong)M + (ulong)row0] = acc0.C; \
        if (row1 < M) Y_part[yb + (ulong)(n_base + nt0 + (K)) * (ulong)M + (ulong)row1] = acc1.C; }
    XELP_PFSKS(0,s0) XELP_PFSKS(1,s1) XELP_PFSKS(2,s2) XELP_PFSKS(3,s3)
    XELP_PFSKS(4,s4) XELP_PFSKS(5,s5) XELP_PFSKS(6,s6) XELP_PFSKS(7,s7)
    #undef XELP_PFSKS
}

// ============================================================================
// 2. LM4_i8 Non-Uniform 4-Bit (2 KiB u32 bank-free dual SLM LUT) - SIMD16 16-lane SoA!
//    Weight layout: W_qs [M/16][K/32][4][16] u32 (raw 0..15 nibbles), W_sc [M/16][K/32][16] half
//    Groups: ((M+127)/128, 1, 1), Local: (128, 1, 1) [8 x SIMD16 = 128 rows/WG]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void xelp_dense_lm4_s16_nt1(
        const __global uint  * restrict W_qs,
        const __global half  * restrict W_sc,
        const __global uint4 * restrict X_q8,
        const __global float * restrict X_sc,
        __global float       * restrict Y,
        int M,
        int K,
        int tok_off) {
    __local uint s_lo[256];
    __local uint s_hi[256];
    {
        const uint lid = (uint)get_local_id(0);
        for (uint i = lid; i < 256u; i += 128u) {
            const uint v = (uint)(uchar)XELP_LM4_I8_TAB[i & 15u] | ((uint)(uchar)XELP_LM4_I8_TAB[i >> 4] << 8);
            s_lo[i] = v;
            s_hi[i] = v << 16;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int tile = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
    if (tile * 16 >= M) return;
    const int lane = (int)get_sub_group_local_id();
    const int row  = tile * 16 + lane;

    const uint  G  = (uint)(K >> 5);
    const ulong xb = (ulong)tok_off * (ulong)G * 2UL;
    const ulong sb = (ulong)tok_off * (ulong)G;
    const __global uint * wq = W_qs + (ulong)tile * (ulong)G * 64UL;
    const __global half * ws = W_sc + (ulong)tile * (ulong)G * 16UL + (ulong)lane;

    float acc = 0.0f;
    __attribute__((opencl_unroll_hint(1)))
    for (uint g = 0u; g < G; ++g) {
        const uint4 w  = intel_sub_group_block_read4(wq + (ulong)g * 64UL);
        const float dw = convert_float(ws[(ulong)g * 16UL]);
        const uint4 x0 = X_q8[xb + (ulong)g * 2UL + 0UL];
        const uint4 x1 = X_q8[xb + (ulong)g * 2UL + 1UL];

        int id = 0;
        id = xelp_dp4a(s_lo[ w.x        & 0xFFu] | s_hi[(w.x >>  8) & 0xFFu], x0.x, id);
        id = xelp_dp4a(s_lo[(w.x >> 16) & 0xFFu] | s_hi[(w.x >> 24) & 0xFFu], x0.y, id);
        id = xelp_dp4a(s_lo[ w.y        & 0xFFu] | s_hi[(w.y >>  8) & 0xFFu], x0.z, id);
        id = xelp_dp4a(s_lo[(w.y >> 16) & 0xFFu] | s_hi[(w.y >> 24) & 0xFFu], x0.w, id);
        id = xelp_dp4a(s_lo[ w.z        & 0xFFu] | s_hi[(w.z >>  8) & 0xFFu], x1.x, id);
        id = xelp_dp4a(s_lo[(w.z >> 16) & 0xFFu] | s_hi[(w.z >> 24) & 0xFFu], x1.y, id);
        id = xelp_dp4a(s_lo[ w.w        & 0xFFu] | s_hi[(w.w >>  8) & 0xFFu], x1.z, id);
        id = xelp_dp4a(s_lo[(w.w >> 16) & 0xFFu] | s_hi[(w.w >> 24) & 0xFFu], x1.w, id);
        acc = fma(dw * X_sc[sb + (ulong)g], (float)id, acc);
    }
    if (row < M) Y[(ulong)tok_off * (ulong)M + (ulong)row] = acc;
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void xelp_dense_lm4_s16_nt4(
        const __global uint  * restrict W_qs,
        const __global half  * restrict W_sc,
        const __global uint4 * restrict X_q8,
        const __global float * restrict X_sc,
        __global float       * restrict Y,
        int M,
        int K,
        int tok_off,
        int nt) {
    __local uint s_lo[256];
    __local uint s_hi[256];
    {
        const uint lid = (uint)get_local_id(0);
        for (uint i = lid; i < 256u; i += 128u) {
            const uint v = (uint)(uchar)XELP_LM4_I8_TAB[i & 15u] | ((uint)(uchar)XELP_LM4_I8_TAB[i >> 4] << 8);
            s_lo[i] = v;
            s_hi[i] = v << 16;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int tile = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
    if (tile * 16 >= M) return;
    const int lane = (int)get_sub_group_local_id();
    const int row  = tile * 16 + lane;

    const uint  G  = (uint)(K >> 5);
    const ulong K4 = (ulong)G * 2UL;
    const __global uint * wq = W_qs + (ulong)tile * (ulong)G * 64UL;
    const __global half * ws = W_sc + (ulong)tile * (ulong)G * 16UL + (ulong)lane;

    const int t0 = tok_off;
    const int t1 = (nt > 1) ? (tok_off + 1) : tok_off;
    const int t2 = (nt > 2) ? (tok_off + 2) : tok_off;
    const int t3 = (nt > 3) ? (tok_off + 3) : tok_off;

    float4 acc = (float4)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (uint g = 0u; g < G; ++g) {
        const uint4 w  = intel_sub_group_block_read4(wq + (ulong)g * 64UL);
        const float dw = convert_float(ws[(ulong)g * 16UL]);
        int4 id = (int4)(0);
        {
            const ulong xo = (ulong)g * 2UL;
            const uint4 x0 = X_q8[(ulong)t0 * K4 + xo];
            const uint4 x1 = X_q8[(ulong)t1 * K4 + xo];
            const uint4 x2 = X_q8[(ulong)t2 * K4 + xo];
            const uint4 x3 = X_q8[(ulong)t3 * K4 + xo];
            #define _LM4W(BW, XF) { const uint b = (BW); \
                id.s0=xelp_dp4a(b,x0.XF,id.s0); id.s1=xelp_dp4a(b,x1.XF,id.s1); \
                id.s2=xelp_dp4a(b,x2.XF,id.s2); id.s3=xelp_dp4a(b,x3.XF,id.s3); }
            _LM4W(s_lo[ w.x        & 0xFFu] | s_hi[(w.x >>  8) & 0xFFu], x)
            _LM4W(s_lo[(w.x >> 16) & 0xFFu] | s_hi[(w.x >> 24) & 0xFFu], y)
            _LM4W(s_lo[ w.y        & 0xFFu] | s_hi[(w.y >>  8) & 0xFFu], z)
            _LM4W(s_lo[(w.y >> 16) & 0xFFu] | s_hi[(w.y >> 24) & 0xFFu], w)
            #undef _LM4W
        }
        {
            const ulong xo = (ulong)g * 2UL + 1UL;
            const uint4 x0 = X_q8[(ulong)t0 * K4 + xo];
            const uint4 x1 = X_q8[(ulong)t1 * K4 + xo];
            const uint4 x2 = X_q8[(ulong)t2 * K4 + xo];
            const uint4 x3 = X_q8[(ulong)t3 * K4 + xo];
            #define _LM4W2(BW, XF) { const uint b = (BW); \
                id.s0=xelp_dp4a(b,x0.XF,id.s0); id.s1=xelp_dp4a(b,x1.XF,id.s1); \
                id.s2=xelp_dp4a(b,x2.XF,id.s2); id.s3=xelp_dp4a(b,x3.XF,id.s3); }
            _LM4W2(s_lo[ w.z        & 0xFFu] | s_hi[(w.z >>  8) & 0xFFu], x)
            _LM4W2(s_lo[(w.z >> 16) & 0xFFu] | s_hi[(w.z >> 24) & 0xFFu], y)
            _LM4W2(s_lo[ w.w        & 0xFFu] | s_hi[(w.w >>  8) & 0xFFu], z)
            _LM4W2(s_lo[(w.w >> 16) & 0xFFu] | s_hi[(w.w >> 24) & 0xFFu], w)
            #undef _LM4W2
        }
        acc.s0 = fma(dw * X_sc[(ulong)t0*G+g], (float)id.s0, acc.s0);
        acc.s1 = fma(dw * X_sc[(ulong)t1*G+g], (float)id.s1, acc.s1);
        acc.s2 = fma(dw * X_sc[(ulong)t2*G+g], (float)id.s2, acc.s2);
        acc.s3 = fma(dw * X_sc[(ulong)t3*G+g], (float)id.s3, acc.s3);
    }
    if (row < M) {
        Y[(ulong)(tok_off+0)*(ulong)M+row]=acc.s0;
        if (nt>1) Y[(ulong)(tok_off+1)*(ulong)M+row]=acc.s1;
        if (nt>2) Y[(ulong)(tok_off+2)*(ulong)M+row]=acc.s2;
        if (nt>3) Y[(ulong)(tok_off+3)*(ulong)M+row]=acc.s3;
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void xelp_dense_lm4_s16_nt8(
        const __global uint  * restrict W_qs,
        const __global half  * restrict W_sc,
        const __global uint4 * restrict X_q8,
        const __global float * restrict X_sc,
        __global float       * restrict Y,
        int M,
        int K,
        int tok_off,
        int nt) {
    __local uint s_lo[256];
    __local uint s_hi[256];
    {
        const uint lid = (uint)get_local_id(0);
        for (uint i = lid; i < 256u; i += 128u) {
            const uint v = (uint)(uchar)XELP_LM4_I8_TAB[i & 15u] | ((uint)(uchar)XELP_LM4_I8_TAB[i >> 4] << 8);
            s_lo[i] = v;
            s_hi[i] = v << 16;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int tile = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
    if (tile * 16 >= M) return;
    const int lane = (int)get_sub_group_local_id();
    const int row  = tile * 16 + lane;

    const uint  G  = (uint)(K >> 5);
    const ulong K4 = (ulong)G * 2UL;
    const __global uint * wq = W_qs + (ulong)tile * (ulong)G * 64UL;
    const __global half * ws = W_sc + (ulong)tile * (ulong)G * 16UL + (ulong)lane;

    const int t0 = tok_off;
    const int t1 = (nt > 1) ? (tok_off + 1) : tok_off;
    const int t2 = (nt > 2) ? (tok_off + 2) : tok_off;
    const int t3 = (nt > 3) ? (tok_off + 3) : tok_off;
    const int t4 = (nt > 4) ? (tok_off + 4) : tok_off;
    const int t5 = (nt > 5) ? (tok_off + 5) : tok_off;
    const int t6 = (nt > 6) ? (tok_off + 6) : tok_off;
    const int t7 = (nt > 7) ? (tok_off + 7) : tok_off;

    float8 acc = (float8)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (uint g = 0u; g < G; ++g) {
        const uint4 w  = intel_sub_group_block_read4(wq + (ulong)g * 64UL);
        const float dw = convert_float(ws[(ulong)g * 16UL]);
        int8 id = (int8)(0);
        {
            const ulong xo = (ulong)g * 2UL;
            const uint4 x0 = X_q8[(ulong)t0 * K4 + xo];
            const uint4 x1 = X_q8[(ulong)t1 * K4 + xo];
            const uint4 x2 = X_q8[(ulong)t2 * K4 + xo];
            const uint4 x3 = X_q8[(ulong)t3 * K4 + xo];
            const uint4 x4 = X_q8[(ulong)t4 * K4 + xo];
            const uint4 x5 = X_q8[(ulong)t5 * K4 + xo];
            const uint4 x6 = X_q8[(ulong)t6 * K4 + xo];
            const uint4 x7 = X_q8[(ulong)t7 * K4 + xo];
            #define _LM8W(BW, XF) { const uint b = (BW); \
                id.s0=xelp_dp4a(b,x0.XF,id.s0); id.s1=xelp_dp4a(b,x1.XF,id.s1); \
                id.s2=xelp_dp4a(b,x2.XF,id.s2); id.s3=xelp_dp4a(b,x3.XF,id.s3); \
                id.s4=xelp_dp4a(b,x4.XF,id.s4); id.s5=xelp_dp4a(b,x5.XF,id.s5); \
                id.s6=xelp_dp4a(b,x6.XF,id.s6); id.s7=xelp_dp4a(b,x7.XF,id.s7); }
            _LM8W(s_lo[ w.x        & 0xFFu] | s_hi[(w.x >>  8) & 0xFFu], x)
            _LM8W(s_lo[(w.x >> 16) & 0xFFu] | s_hi[(w.x >> 24) & 0xFFu], y)
            _LM8W(s_lo[ w.y        & 0xFFu] | s_hi[(w.y >>  8) & 0xFFu], z)
            _LM8W(s_lo[(w.y >> 16) & 0xFFu] | s_hi[(w.y >> 24) & 0xFFu], w)
            #undef _LM8W
        }
        {
            const ulong xo = (ulong)g * 2UL + 1UL;
            const uint4 x0 = X_q8[(ulong)t0 * K4 + xo];
            const uint4 x1 = X_q8[(ulong)t1 * K4 + xo];
            const uint4 x2 = X_q8[(ulong)t2 * K4 + xo];
            const uint4 x3 = X_q8[(ulong)t3 * K4 + xo];
            const uint4 x4 = X_q8[(ulong)t4 * K4 + xo];
            const uint4 x5 = X_q8[(ulong)t5 * K4 + xo];
            const uint4 x6 = X_q8[(ulong)t6 * K4 + xo];
            const uint4 x7 = X_q8[(ulong)t7 * K4 + xo];
            #define _LM8W2(BW, XF) { const uint b = (BW); \
                id.s0=xelp_dp4a(b,x0.XF,id.s0); id.s1=xelp_dp4a(b,x1.XF,id.s1); \
                id.s2=xelp_dp4a(b,x2.XF,id.s2); id.s3=xelp_dp4a(b,x3.XF,id.s3); \
                id.s4=xelp_dp4a(b,x4.XF,id.s4); id.s5=xelp_dp4a(b,x5.XF,id.s5); \
                id.s6=xelp_dp4a(b,x6.XF,id.s6); id.s7=xelp_dp4a(b,x7.XF,id.s7); }
            _LM8W2(s_lo[ w.z        & 0xFFu] | s_hi[(w.z >>  8) & 0xFFu], x)
            _LM8W2(s_lo[(w.z >> 16) & 0xFFu] | s_hi[(w.z >> 24) & 0xFFu], y)
            _LM8W2(s_lo[ w.w        & 0xFFu] | s_hi[(w.w >>  8) & 0xFFu], z)
            _LM8W2(s_lo[(w.w >> 16) & 0xFFu] | s_hi[(w.w >> 24) & 0xFFu], w)
            #undef _LM8W2
        }
        acc.s0=fma(dw*X_sc[(ulong)t0*G+g],(float)id.s0,acc.s0); acc.s1=fma(dw*X_sc[(ulong)t1*G+g],(float)id.s1,acc.s1);
        acc.s2=fma(dw*X_sc[(ulong)t2*G+g],(float)id.s2,acc.s2); acc.s3=fma(dw*X_sc[(ulong)t3*G+g],(float)id.s3,acc.s3);
        acc.s4=fma(dw*X_sc[(ulong)t4*G+g],(float)id.s4,acc.s4); acc.s5=fma(dw*X_sc[(ulong)t5*G+g],(float)id.s5,acc.s5);
        acc.s6=fma(dw*X_sc[(ulong)t6*G+g],(float)id.s6,acc.s6); acc.s7=fma(dw*X_sc[(ulong)t7*G+g],(float)id.s7,acc.s7);
    }
    if (row < M) {
        Y[(ulong)(tok_off+0)*(ulong)M+row]=acc.s0;
        if (nt>1) Y[(ulong)(tok_off+1)*(ulong)M+row]=acc.s1;
        if (nt>2) Y[(ulong)(tok_off+2)*(ulong)M+row]=acc.s2;
        if (nt>3) Y[(ulong)(tok_off+3)*(ulong)M+row]=acc.s3;
        if (nt>4) Y[(ulong)(tok_off+4)*(ulong)M+row]=acc.s4;
        if (nt>5) Y[(ulong)(tok_off+5)*(ulong)M+row]=acc.s5;
        if (nt>6) Y[(ulong)(tok_off+6)*(ulong)M+row]=acc.s6;
        if (nt>7) Y[(ulong)(tok_off+7)*(ulong)M+row]=acc.s7;
    }
}

// ============================================================================
// 3. W8A8_G32 Pure INT8 DP4A (DFlash2 5L: 41.16 GB/s NT=1, 40.45 GB/s [95.7%] 2xM NT=8!)
//    Weight layout: W_qs [M/8][K/32][8][8] u32, W_sc [M/8][K/32][8] half
//    NT1 Groups: ((M+63)/64, 1, 1) | 2xM NT4/NT8 Groups: ((M+127)/128, 1, 1) | Local: (64, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_dense_w8a8_nt1(
        const __global uint  * restrict W_qs,
        const __global half  * restrict W_sc,
        const __global uint4 * restrict X_q8,
        const __global float * restrict X_sc,
        __global float       * restrict Y,
        int M,
        int K,
        int tok_off,
        int sc_stride) {
    const int tile = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
    if (tile * 8 >= M) return;
    const int lane = (int)get_sub_group_local_id();
    const int row  = tile * 8 + lane;

    const uint  G  = (uint)(K >> 5);
    const ulong xb = (ulong)tok_off * (ulong)G * 2UL;
    const ulong sb = (ulong)tok_off * (ulong)sc_stride;
    const __global uint * wq = W_qs + (ulong)tile * (ulong)G * 64UL;
    const __global half * ws = W_sc + (ulong)tile * (ulong)G * 8UL + (ulong)lane;

    float acc = 0.0f;
    __attribute__((opencl_unroll_hint(1)))
    for (uint g = 0u; g < G; ++g) {
        const uint8 w  = intel_sub_group_block_read8(wq + (ulong)g * 64UL);
        const float dw = convert_float(ws[(ulong)g * 8UL]);
        const uint4 x0 = X_q8[xb + (ulong)g * 2UL + 0UL];
        const uint4 x1 = X_q8[xb + (ulong)g * 2UL + 1UL];
        int id = 0;
        id = xelp_dp4a(w.s0, x0.x, id); id = xelp_dp4a(w.s1, x0.y, id);
        id = xelp_dp4a(w.s2, x0.z, id); id = xelp_dp4a(w.s3, x0.w, id);
        id = xelp_dp4a(w.s4, x1.x, id); id = xelp_dp4a(w.s5, x1.y, id);
        id = xelp_dp4a(w.s6, x1.z, id); id = xelp_dp4a(w.s7, x1.w, id);
        acc = fma(dw * X_sc[sb + (ulong)g], (float)id, acc);
    }
    if (row < M) Y[(ulong)tok_off * (ulong)M + (ulong)row] = acc;
}

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_dense_w8a8_nt4(
        const __global uint  * restrict W_qs,
        const __global half  * restrict W_sc,
        const __global uint4 * restrict X_q8,
        const __global float * restrict X_sc,
        __global float       * restrict Y,
        int M,
        int K,
        int tok_off,
        int nt,
        int sc_stride) {
    const int tile0 = ((int)get_group_id(0) * 8 + (int)get_sub_group_id()) * 2;
    if (tile0 * 8 >= M) return;
    const int tile1 = tile0 + 1;
    const int lane  = (int)get_sub_group_local_id();
    const int row0  = tile0 * 8 + lane;
    const bool has1 = (tile1 * 8 < M);
    const int row1  = tile1 * 8 + lane;

    const uint  G  = (uint)(K >> 5);
    const ulong K4 = (ulong)G * 2UL;
    const __global uint * wq0 = W_qs + (ulong)tile0 * (ulong)G * 64UL;
    const __global half * ws0 = W_sc + (ulong)tile0 * (ulong)G * 8UL + (ulong)lane;
    const __global uint * wq1 = has1 ? (W_qs + (ulong)tile1 * (ulong)G * 64UL) : wq0;
    const __global half * ws1 = has1 ? (W_sc + (ulong)tile1 * (ulong)G * 8UL + (ulong)lane) : ws0;

    const int t0 = tok_off;
    const int t1 = (nt > 1) ? (tok_off + 1) : tok_off;
    const int t2 = (nt > 2) ? (tok_off + 2) : tok_off;
    const int t3 = (nt > 3) ? (tok_off + 3) : tok_off;

    float4 acc0 = (float4)(0.0f), acc1 = (float4)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (uint g = 0u; g < G; ++g) {
        const uint8 wa  = intel_sub_group_block_read8(wq0 + (ulong)g * 64UL);
        const uint8 wb  = intel_sub_group_block_read8(wq1 + (ulong)g * 64UL);
        const float dw0 = convert_float(ws0[(ulong)g * 8UL]);
        const float dw1 = convert_float(ws1[(ulong)g * 8UL]);
        int4 id0 = (int4)(0), id1 = (int4)(0);
        #define _W84M(A0,A1,A2,A3, B0,B1,B2,B3, XF) { \
            { const uint4 xv=X_q8[(ulong)t0*K4+(XF)]; id0.s0=xelp_dp4a(A0,xv.x,id0.s0); id0.s0=xelp_dp4a(A1,xv.y,id0.s0); id0.s0=xelp_dp4a(A2,xv.z,id0.s0); id0.s0=xelp_dp4a(A3,xv.w,id0.s0); id1.s0=xelp_dp4a(B0,xv.x,id1.s0); id1.s0=xelp_dp4a(B1,xv.y,id1.s0); id1.s0=xelp_dp4a(B2,xv.z,id1.s0); id1.s0=xelp_dp4a(B3,xv.w,id1.s0); } \
            { const uint4 xv=X_q8[(ulong)t1*K4+(XF)]; id0.s1=xelp_dp4a(A0,xv.x,id0.s1); id0.s1=xelp_dp4a(A1,xv.y,id0.s1); id0.s1=xelp_dp4a(A2,xv.z,id0.s1); id0.s1=xelp_dp4a(A3,xv.w,id0.s1); id1.s1=xelp_dp4a(B0,xv.x,id1.s1); id1.s1=xelp_dp4a(B1,xv.y,id1.s1); id1.s1=xelp_dp4a(B2,xv.z,id1.s1); id1.s1=xelp_dp4a(B3,xv.w,id1.s1); } \
            { const uint4 xv=X_q8[(ulong)t2*K4+(XF)]; id0.s2=xelp_dp4a(A0,xv.x,id0.s2); id0.s2=xelp_dp4a(A1,xv.y,id0.s2); id0.s2=xelp_dp4a(A2,xv.z,id0.s2); id0.s2=xelp_dp4a(A3,xv.w,id0.s2); id1.s2=xelp_dp4a(B0,xv.x,id1.s2); id1.s2=xelp_dp4a(B1,xv.y,id1.s2); id1.s2=xelp_dp4a(B2,xv.z,id1.s2); id1.s2=xelp_dp4a(B3,xv.w,id1.s2); } \
            { const uint4 xv=X_q8[(ulong)t3*K4+(XF)]; id0.s3=xelp_dp4a(A0,xv.x,id0.s3); id0.s3=xelp_dp4a(A1,xv.y,id0.s3); id0.s3=xelp_dp4a(A2,xv.z,id0.s3); id0.s3=xelp_dp4a(A3,xv.w,id0.s3); id1.s3=xelp_dp4a(B0,xv.x,id1.s3); id1.s3=xelp_dp4a(B1,xv.y,id1.s3); id1.s3=xelp_dp4a(B2,xv.z,id1.s3); id1.s3=xelp_dp4a(B3,xv.w,id1.s3); } }
        _W84M(wa.s0,wa.s1,wa.s2,wa.s3, wb.s0,wb.s1,wb.s2,wb.s3, (ulong)g*2UL+0UL)
        _W84M(wa.s4,wa.s5,wa.s6,wa.s7, wb.s4,wb.s5,wb.s6,wb.s7, (ulong)g*2UL+1UL)
        #undef _W84M
        { float xs=X_sc[(ulong)t0*(ulong)sc_stride+g]; acc0.s0=fma(dw0*xs,(float)id0.s0,acc0.s0); acc1.s0=fma(dw1*xs,(float)id1.s0,acc1.s0); }
        { float xs=X_sc[(ulong)t1*(ulong)sc_stride+g]; acc0.s1=fma(dw0*xs,(float)id0.s1,acc0.s1); acc1.s1=fma(dw1*xs,(float)id1.s1,acc1.s1); }
        { float xs=X_sc[(ulong)t2*(ulong)sc_stride+g]; acc0.s2=fma(dw0*xs,(float)id0.s2,acc0.s2); acc1.s2=fma(dw1*xs,(float)id1.s2,acc1.s2); }
        { float xs=X_sc[(ulong)t3*(ulong)sc_stride+g]; acc0.s3=fma(dw0*xs,(float)id0.s3,acc0.s3); acc1.s3=fma(dw1*xs,(float)id1.s3,acc1.s3); }
    }
    if (row0 < M) {
        Y[(ulong)(tok_off+0)*(ulong)M+row0]=acc0.s0;
        if (nt>1) Y[(ulong)(tok_off+1)*(ulong)M+row0]=acc0.s1;
        if (nt>2) Y[(ulong)(tok_off+2)*(ulong)M+row0]=acc0.s2;
        if (nt>3) Y[(ulong)(tok_off+3)*(ulong)M+row0]=acc0.s3;
    }
    if (has1 && row1 < M) {
        Y[(ulong)(tok_off+0)*(ulong)M+row1]=acc1.s0;
        if (nt>1) Y[(ulong)(tok_off+1)*(ulong)M+row1]=acc1.s1;
        if (nt>2) Y[(ulong)(tok_off+2)*(ulong)M+row1]=acc1.s2;
        if (nt>3) Y[(ulong)(tok_off+3)*(ulong)M+row1]=acc1.s3;
    }
}

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_dense_w8a8_nt8(
        const __global uint  * restrict W_qs,
        const __global half  * restrict W_sc,
        const __global uint4 * restrict X_q8,
        const __global float * restrict X_sc,
        __global float       * restrict Y,
        int M,
        int K,
        int tok_off,
        int nt,
        int sc_stride) {
    const int tile0 = ((int)get_group_id(0) * 8 + (int)get_sub_group_id()) * 2;
    if (tile0 * 8 >= M) return;
    const int tile1 = tile0 + 1;
    const int lane  = (int)get_sub_group_local_id();
    const int row0  = tile0 * 8 + lane;
    const bool has1 = (tile1 * 8 < M);
    const int row1  = tile1 * 8 + lane;

    const uint  G  = (uint)(K >> 5);
    const ulong K4 = (ulong)G * 2UL;
    const __global uint * wq0 = W_qs + (ulong)tile0 * (ulong)G * 64UL;
    const __global half * ws0 = W_sc + (ulong)tile0 * (ulong)G * 8UL + (ulong)lane;
    const __global uint * wq1 = has1 ? (W_qs + (ulong)tile1 * (ulong)G * 64UL) : wq0;
    const __global half * ws1 = has1 ? (W_sc + (ulong)tile1 * (ulong)G * 8UL + (ulong)lane) : ws0;

    const int t0 = tok_off;
    const int t1 = (nt > 1) ? (tok_off + 1) : tok_off;
    const int t2 = (nt > 2) ? (tok_off + 2) : tok_off;
    const int t3 = (nt > 3) ? (tok_off + 3) : tok_off;
    const int t4 = (nt > 4) ? (tok_off + 4) : tok_off;
    const int t5 = (nt > 5) ? (tok_off + 5) : tok_off;
    const int t6 = (nt > 6) ? (tok_off + 6) : tok_off;
    const int t7 = (nt > 7) ? (tok_off + 7) : tok_off;

    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (uint g = 0u; g < G; ++g) {
        const uint8 wa  = intel_sub_group_block_read8(wq0 + (ulong)g * 64UL);
        const uint8 wb  = intel_sub_group_block_read8(wq1 + (ulong)g * 64UL);
        const float dw0 = convert_float(ws0[(ulong)g * 8UL]);
        const float dw1 = convert_float(ws1[(ulong)g * 8UL]);
        int8 id0 = (int8)(0), id1 = (int8)(0);
        #define _W88M(A0,A1,A2,A3, B0,B1,B2,B3, XF) { \
            { const uint4 xv=X_q8[(ulong)t0*K4+(XF)]; id0.s0=xelp_dp4a(A0,xv.x,id0.s0); id0.s0=xelp_dp4a(A1,xv.y,id0.s0); id0.s0=xelp_dp4a(A2,xv.z,id0.s0); id0.s0=xelp_dp4a(A3,xv.w,id0.s0); id1.s0=xelp_dp4a(B0,xv.x,id1.s0); id1.s0=xelp_dp4a(B1,xv.y,id1.s0); id1.s0=xelp_dp4a(B2,xv.z,id1.s0); id1.s0=xelp_dp4a(B3,xv.w,id1.s0); } \
            { const uint4 xv=X_q8[(ulong)t1*K4+(XF)]; id0.s1=xelp_dp4a(A0,xv.x,id0.s1); id0.s1=xelp_dp4a(A1,xv.y,id0.s1); id0.s1=xelp_dp4a(A2,xv.z,id0.s1); id0.s1=xelp_dp4a(A3,xv.w,id0.s1); id1.s1=xelp_dp4a(B0,xv.x,id1.s1); id1.s1=xelp_dp4a(B1,xv.y,id1.s1); id1.s1=xelp_dp4a(B2,xv.z,id1.s1); id1.s1=xelp_dp4a(B3,xv.w,id1.s1); } \
            { const uint4 xv=X_q8[(ulong)t2*K4+(XF)]; id0.s2=xelp_dp4a(A0,xv.x,id0.s2); id0.s2=xelp_dp4a(A1,xv.y,id0.s2); id0.s2=xelp_dp4a(A2,xv.z,id0.s2); id0.s2=xelp_dp4a(A3,xv.w,id0.s2); id1.s2=xelp_dp4a(B0,xv.x,id1.s2); id1.s2=xelp_dp4a(B1,xv.y,id1.s2); id1.s2=xelp_dp4a(B2,xv.z,id1.s2); id1.s2=xelp_dp4a(B3,xv.w,id1.s2); } \
            { const uint4 xv=X_q8[(ulong)t3*K4+(XF)]; id0.s3=xelp_dp4a(A0,xv.x,id0.s3); id0.s3=xelp_dp4a(A1,xv.y,id0.s3); id0.s3=xelp_dp4a(A2,xv.z,id0.s3); id0.s3=xelp_dp4a(A3,xv.w,id0.s3); id1.s3=xelp_dp4a(B0,xv.x,id1.s3); id1.s3=xelp_dp4a(B1,xv.y,id1.s3); id1.s3=xelp_dp4a(B2,xv.z,id1.s3); id1.s3=xelp_dp4a(B3,xv.w,id1.s3); } \
            { const uint4 xv=X_q8[(ulong)t4*K4+(XF)]; id0.s4=xelp_dp4a(A0,xv.x,id0.s4); id0.s4=xelp_dp4a(A1,xv.y,id0.s4); id0.s4=xelp_dp4a(A2,xv.z,id0.s4); id0.s4=xelp_dp4a(A3,xv.w,id0.s4); id1.s4=xelp_dp4a(B0,xv.x,id1.s4); id1.s4=xelp_dp4a(B1,xv.y,id1.s4); id1.s4=xelp_dp4a(B2,xv.z,id1.s4); id1.s4=xelp_dp4a(B3,xv.w,id1.s4); } \
            { const uint4 xv=X_q8[(ulong)t5*K4+(XF)]; id0.s5=xelp_dp4a(A0,xv.x,id0.s5); id0.s5=xelp_dp4a(A1,xv.y,id0.s5); id0.s5=xelp_dp4a(A2,xv.z,id0.s5); id0.s5=xelp_dp4a(A3,xv.w,id0.s5); id1.s5=xelp_dp4a(B0,xv.x,id1.s5); id1.s5=xelp_dp4a(B1,xv.y,id1.s5); id1.s5=xelp_dp4a(B2,xv.z,id1.s5); id1.s5=xelp_dp4a(B3,xv.w,id1.s5); } \
            { const uint4 xv=X_q8[(ulong)t6*K4+(XF)]; id0.s6=xelp_dp4a(A0,xv.x,id0.s6); id0.s6=xelp_dp4a(A1,xv.y,id0.s6); id0.s6=xelp_dp4a(A2,xv.z,id0.s6); id0.s6=xelp_dp4a(A3,xv.w,id0.s6); id1.s6=xelp_dp4a(B0,xv.x,id1.s6); id1.s6=xelp_dp4a(B1,xv.y,id1.s6); id1.s6=xelp_dp4a(B2,xv.z,id1.s6); id1.s6=xelp_dp4a(B3,xv.w,id1.s6); } \
            { const uint4 xv=X_q8[(ulong)t7*K4+(XF)]; id0.s7=xelp_dp4a(A0,xv.x,id0.s7); id0.s7=xelp_dp4a(A1,xv.y,id0.s7); id0.s7=xelp_dp4a(A2,xv.z,id0.s7); id0.s7=xelp_dp4a(A3,xv.w,id0.s7); id1.s7=xelp_dp4a(B0,xv.x,id1.s7); id1.s7=xelp_dp4a(B1,xv.y,id1.s7); id1.s7=xelp_dp4a(B2,xv.z,id1.s7); id1.s7=xelp_dp4a(B3,xv.w,id1.s7); } }
        _W88M(wa.s0,wa.s1,wa.s2,wa.s3, wb.s0,wb.s1,wb.s2,wb.s3, (ulong)g*2UL+0UL)
        _W88M(wa.s4,wa.s5,wa.s6,wa.s7, wb.s4,wb.s5,wb.s6,wb.s7, (ulong)g*2UL+1UL)
        #undef _W88M
        { float xs=X_sc[(ulong)t0*(ulong)sc_stride+g]; acc0.s0=fma(dw0*xs,(float)id0.s0,acc0.s0); acc1.s0=fma(dw1*xs,(float)id1.s0,acc1.s0); }
        { float xs=X_sc[(ulong)t1*(ulong)sc_stride+g]; acc0.s1=fma(dw0*xs,(float)id0.s1,acc0.s1); acc1.s1=fma(dw1*xs,(float)id1.s1,acc1.s1); }
        { float xs=X_sc[(ulong)t2*(ulong)sc_stride+g]; acc0.s2=fma(dw0*xs,(float)id0.s2,acc0.s2); acc1.s2=fma(dw1*xs,(float)id1.s2,acc1.s2); }
        { float xs=X_sc[(ulong)t3*(ulong)sc_stride+g]; acc0.s3=fma(dw0*xs,(float)id0.s3,acc0.s3); acc1.s3=fma(dw1*xs,(float)id1.s3,acc1.s3); }
        { float xs=X_sc[(ulong)t4*(ulong)sc_stride+g]; acc0.s4=fma(dw0*xs,(float)id0.s4,acc0.s4); acc1.s4=fma(dw1*xs,(float)id1.s4,acc1.s4); }
        { float xs=X_sc[(ulong)t5*(ulong)sc_stride+g]; acc0.s5=fma(dw0*xs,(float)id0.s5,acc0.s5); acc1.s5=fma(dw1*xs,(float)id1.s5,acc1.s5); }
        { float xs=X_sc[(ulong)t6*(ulong)sc_stride+g]; acc0.s6=fma(dw0*xs,(float)id0.s6,acc0.s6); acc1.s6=fma(dw1*xs,(float)id1.s6,acc1.s6); }
        { float xs=X_sc[(ulong)t7*(ulong)sc_stride+g]; acc0.s7=fma(dw0*xs,(float)id0.s7,acc0.s7); acc1.s7=fma(dw1*xs,(float)id1.s7,acc1.s7); }
    }
    if (row0 < M) {
        Y[(ulong)(tok_off+0)*(ulong)M+row0]=acc0.s0;
        if (nt>1) Y[(ulong)(tok_off+1)*(ulong)M+row0]=acc0.s1;
        if (nt>2) Y[(ulong)(tok_off+2)*(ulong)M+row0]=acc0.s2;
        if (nt>3) Y[(ulong)(tok_off+3)*(ulong)M+row0]=acc0.s3;
        if (nt>4) Y[(ulong)(tok_off+4)*(ulong)M+row0]=acc0.s4;
        if (nt>5) Y[(ulong)(tok_off+5)*(ulong)M+row0]=acc0.s5;
        if (nt>6) Y[(ulong)(tok_off+6)*(ulong)M+row0]=acc0.s6;
        if (nt>7) Y[(ulong)(tok_off+7)*(ulong)M+row0]=acc0.s7;
    }
    if (has1 && row1 < M) {
        Y[(ulong)(tok_off+0)*(ulong)M+row1]=acc1.s0;
        if (nt>1) Y[(ulong)(tok_off+1)*(ulong)M+row1]=acc1.s1;
        if (nt>2) Y[(ulong)(tok_off+2)*(ulong)M+row1]=acc1.s2;
        if (nt>3) Y[(ulong)(tok_off+3)*(ulong)M+row1]=acc1.s3;
        if (nt>4) Y[(ulong)(tok_off+4)*(ulong)M+row1]=acc1.s4;
        if (nt>5) Y[(ulong)(tok_off+5)*(ulong)M+row1]=acc1.s5;
        if (nt>6) Y[(ulong)(tok_off+6)*(ulong)M+row1]=acc1.s6;
        if (nt>7) Y[(ulong)(tok_off+7)*(ulong)M+row1]=acc1.s7;
    }
}

// Prefill Tiled W8A8_G32 GEMM (BM=64 x BN=32, 1.15 KiB SLM, eliminates 8x reread of dw.fc!)
// Groups: ((M+63)/64, (N+31)/32, 1), Local: (128, 1, 1) [16 x SIMD8]
__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void xelp_prefill_w8a8_m64n32(
        const __global uint  * restrict W_qs,
        const __global half  * restrict W_sc,
        const __global uint  * restrict X_q8,
        const __global float * restrict X_sc,
        __global float       * restrict Y,
        int M,
        int K,
        int N,
        int sc_stride) {
    __local uint  s_x[32][8];
    __local float s_sc[32];

    const int tid    = (int)get_local_id(0);
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int sg_m   = sg & 3;
    const int sg_n   = sg >> 2;

    const int m_base = (int)get_group_id(0) * 64;
    const int n_base = (int)get_group_id(1) * 32;
    const int tile0  = (m_base >> 3) + sg_m * 2;
    const int tile1  = tile0 + 1;
    const int row0   = tile0 * 8 + lane;
    const int row1   = tile1 * 8 + lane;
    const bool has0  = (tile0 * 8 < M);
    const bool has1  = (tile1 * 8 < M);
    const int nt0    = sg_n * 8;

    const uint  G  = (uint)(K >> 5);
    const ulong K4 = (ulong)G * 8UL;
    const __global uint * wq0 = has0 ? (W_qs + (ulong)tile0 * (ulong)G * 64UL) : W_qs;
    const __global half * ws0 = has0 ? (W_sc + (ulong)tile0 * (ulong)G * 8UL + (ulong)lane) : W_sc;
    const __global uint * wq1 = has1 ? (W_qs + (ulong)tile1 * (ulong)G * 64UL) : wq0;
    const __global half * ws1 = has1 ? (W_sc + (ulong)tile1 * (ulong)G * 8UL + (ulong)lane) : ws0;

    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);
    const int ld_t  = tid >> 2;
    const int ld_k2 = tid & 3;

    __attribute__((opencl_unroll_hint(1)))
    for (uint g = 0u; g < G; ++g) {
        const int gtok = n_base + ld_t;
        if (gtok < N) {
            const ulong xb = (ulong)gtok * K4 + (ulong)g * 8UL + (ulong)(ld_k2 * 2);
            s_x[ld_t][ld_k2 * 2 + 0] = X_q8[xb + 0UL];
            s_x[ld_t][ld_k2 * 2 + 1] = X_q8[xb + 1UL];
        } else {
            s_x[ld_t][ld_k2 * 2 + 0] = 0u;
            s_x[ld_t][ld_k2 * 2 + 1] = 0u;
        }
        if (tid < 32) {
            const int st = n_base + tid;
            s_sc[tid] = (st < N) ? X_sc[(ulong)st * (ulong)sc_stride + (ulong)g] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const float dw0 = convert_float(ws0[(ulong)g * 8UL]);
        const float dw1 = convert_float(ws1[(ulong)g * 8UL]);
        int8 id0 = (int8)(0), id1 = (int8)(0);
        #define _PFW8(WA4, WB4, KB) { \
            { const uint x0=s_x[nt0+0][(KB)+0],x1=s_x[nt0+0][(KB)+1],x2=s_x[nt0+0][(KB)+2],x3=s_x[nt0+0][(KB)+3]; id0.s0=xelp_dp4a((WA4).x,x0,id0.s0); id0.s0=xelp_dp4a((WA4).y,x1,id0.s0); id0.s0=xelp_dp4a((WA4).z,x2,id0.s0); id0.s0=xelp_dp4a((WA4).w,x3,id0.s0); id1.s0=xelp_dp4a((WB4).x,x0,id1.s0); id1.s0=xelp_dp4a((WB4).y,x1,id1.s0); id1.s0=xelp_dp4a((WB4).z,x2,id1.s0); id1.s0=xelp_dp4a((WB4).w,x3,id1.s0); } \
            { const uint x0=s_x[nt0+1][(KB)+0],x1=s_x[nt0+1][(KB)+1],x2=s_x[nt0+1][(KB)+2],x3=s_x[nt0+1][(KB)+3]; id0.s1=xelp_dp4a((WA4).x,x0,id0.s1); id0.s1=xelp_dp4a((WA4).y,x1,id0.s1); id0.s1=xelp_dp4a((WA4).z,x2,id0.s1); id0.s1=xelp_dp4a((WA4).w,x3,id0.s1); id1.s1=xelp_dp4a((WB4).x,x0,id1.s1); id1.s1=xelp_dp4a((WB4).y,x1,id1.s1); id1.s1=xelp_dp4a((WB4).z,x2,id1.s1); id1.s1=xelp_dp4a((WB4).w,x3,id1.s1); } \
            { const uint x0=s_x[nt0+2][(KB)+0],x1=s_x[nt0+2][(KB)+1],x2=s_x[nt0+2][(KB)+2],x3=s_x[nt0+2][(KB)+3]; id0.s2=xelp_dp4a((WA4).x,x0,id0.s2); id0.s2=xelp_dp4a((WA4).y,x1,id0.s2); id0.s2=xelp_dp4a((WA4).z,x2,id0.s2); id0.s2=xelp_dp4a((WA4).w,x3,id0.s2); id1.s2=xelp_dp4a((WB4).x,x0,id1.s2); id1.s2=xelp_dp4a((WB4).y,x1,id1.s2); id1.s2=xelp_dp4a((WB4).z,x2,id1.s2); id1.s2=xelp_dp4a((WB4).w,x3,id1.s2); } \
            { const uint x0=s_x[nt0+3][(KB)+0],x1=s_x[nt0+3][(KB)+1],x2=s_x[nt0+3][(KB)+2],x3=s_x[nt0+3][(KB)+3]; id0.s3=xelp_dp4a((WA4).x,x0,id0.s3); id0.s3=xelp_dp4a((WA4).y,x1,id0.s3); id0.s3=xelp_dp4a((WA4).z,x2,id0.s3); id0.s3=xelp_dp4a((WA4).w,x3,id0.s3); id1.s3=xelp_dp4a((WB4).x,x0,id1.s3); id1.s3=xelp_dp4a((WB4).y,x1,id1.s3); id1.s3=xelp_dp4a((WB4).z,x2,id1.s3); id1.s3=xelp_dp4a((WB4).w,x3,id1.s3); } \
            { const uint x0=s_x[nt0+4][(KB)+0],x1=s_x[nt0+4][(KB)+1],x2=s_x[nt0+4][(KB)+2],x3=s_x[nt0+4][(KB)+3]; id0.s4=xelp_dp4a((WA4).x,x0,id0.s4); id0.s4=xelp_dp4a((WA4).y,x1,id0.s4); id0.s4=xelp_dp4a((WA4).z,x2,id0.s4); id0.s4=xelp_dp4a((WA4).w,x3,id0.s4); id1.s4=xelp_dp4a((WB4).x,x0,id1.s4); id1.s4=xelp_dp4a((WB4).y,x1,id1.s4); id1.s4=xelp_dp4a((WB4).z,x2,id1.s4); id1.s4=xelp_dp4a((WB4).w,x3,id1.s4); } \
            { const uint x0=s_x[nt0+5][(KB)+0],x1=s_x[nt0+5][(KB)+1],x2=s_x[nt0+5][(KB)+2],x3=s_x[nt0+5][(KB)+3]; id0.s5=xelp_dp4a((WA4).x,x0,id0.s5); id0.s5=xelp_dp4a((WA4).y,x1,id0.s5); id0.s5=xelp_dp4a((WA4).z,x2,id0.s5); id0.s5=xelp_dp4a((WA4).w,x3,id0.s5); id1.s5=xelp_dp4a((WB4).x,x0,id1.s5); id1.s5=xelp_dp4a((WB4).y,x1,id1.s5); id1.s5=xelp_dp4a((WB4).z,x2,id1.s5); id1.s5=xelp_dp4a((WB4).w,x3,id1.s5); } \
            { const uint x0=s_x[nt0+6][(KB)+0],x1=s_x[nt0+6][(KB)+1],x2=s_x[nt0+6][(KB)+2],x3=s_x[nt0+6][(KB)+3]; id0.s6=xelp_dp4a((WA4).x,x0,id0.s6); id0.s6=xelp_dp4a((WA4).y,x1,id0.s6); id0.s6=xelp_dp4a((WA4).z,x2,id0.s6); id0.s6=xelp_dp4a((WA4).w,x3,id0.s6); id1.s6=xelp_dp4a((WB4).x,x0,id1.s6); id1.s6=xelp_dp4a((WB4).y,x1,id1.s6); id1.s6=xelp_dp4a((WB4).z,x2,id1.s6); id1.s6=xelp_dp4a((WB4).w,x3,id1.s6); } \
            { const uint x0=s_x[nt0+7][(KB)+0],x1=s_x[nt0+7][(KB)+1],x2=s_x[nt0+7][(KB)+2],x3=s_x[nt0+7][(KB)+3]; id0.s7=xelp_dp4a((WA4).x,x0,id0.s7); id0.s7=xelp_dp4a((WA4).y,x1,id0.s7); id0.s7=xelp_dp4a((WA4).z,x2,id0.s7); id0.s7=xelp_dp4a((WA4).w,x3,id0.s7); id1.s7=xelp_dp4a((WB4).x,x0,id1.s7); id1.s7=xelp_dp4a((WB4).y,x1,id1.s7); id1.s7=xelp_dp4a((WB4).z,x2,id1.s7); id1.s7=xelp_dp4a((WB4).w,x3,id1.s7); } }
        { const uint4 wa0 = intel_sub_group_block_read4(wq0 + (ulong)g * 64UL);
          const uint4 wb0 = intel_sub_group_block_read4(wq1 + (ulong)g * 64UL);
          _PFW8(wa0, wb0, 0) }
        { const uint4 wa1 = intel_sub_group_block_read4(wq0 + (ulong)g * 64UL + 32UL);
          const uint4 wb1 = intel_sub_group_block_read4(wq1 + (ulong)g * 64UL + 32UL);
          _PFW8(wa1, wb1, 4) }
        #undef _PFW8

        acc0.s0=fma(dw0*s_sc[nt0+0],(float)id0.s0,acc0.s0); acc1.s0=fma(dw1*s_sc[nt0+0],(float)id1.s0,acc1.s0);
        acc0.s1=fma(dw0*s_sc[nt0+1],(float)id0.s1,acc0.s1); acc1.s1=fma(dw1*s_sc[nt0+1],(float)id1.s1,acc1.s1);
        acc0.s2=fma(dw0*s_sc[nt0+2],(float)id0.s2,acc0.s2); acc1.s2=fma(dw1*s_sc[nt0+2],(float)id1.s2,acc1.s2);
        acc0.s3=fma(dw0*s_sc[nt0+3],(float)id0.s3,acc0.s3); acc1.s3=fma(dw1*s_sc[nt0+3],(float)id1.s3,acc1.s3);
        acc0.s4=fma(dw0*s_sc[nt0+4],(float)id0.s4,acc0.s4); acc1.s4=fma(dw1*s_sc[nt0+4],(float)id1.s4,acc1.s4);
        acc0.s5=fma(dw0*s_sc[nt0+5],(float)id0.s5,acc0.s5); acc1.s5=fma(dw1*s_sc[nt0+5],(float)id1.s5,acc1.s5);
        acc0.s6=fma(dw0*s_sc[nt0+6],(float)id0.s6,acc0.s6); acc1.s6=fma(dw1*s_sc[nt0+6],(float)id1.s6,acc1.s6);
        acc0.s7=fma(dw0*s_sc[nt0+7],(float)id0.s7,acc0.s7); acc1.s7=fma(dw1*s_sc[nt0+7],(float)id1.s7,acc1.s7);
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    #define _PFW8S(K, C) if (n_base + nt0 + (K) < N) { \
        if (row0 < M) Y[(ulong)(n_base + nt0 + (K)) * (ulong)M + (ulong)row0] = acc0.C; \
        if (row1 < M) Y[(ulong)(n_base + nt0 + (K)) * (ulong)M + (ulong)row1] = acc1.C; }
    _PFW8S(0,s0) _PFW8S(1,s1) _PFW8S(2,s2) _PFW8S(3,s3)
    _PFW8S(4,s4) _PFW8S(5,s5) _PFW8S(6,s6) _PFW8S(7,s7)
    #undef _PFW8S
}

// ============================================================================
// 3B. UHD 770 Zero-SLM Symmetric 16-Level W4_SYM_G32 (dtype=33: |0x08080808u!)
//     Exact symmetric {-15,-13,...,-1,+1,...,+13,+15} -> +0.39 dB on lm_head (21.04 dB!)
//     & +38% faster than LM4_i8 SLM LUT (39.99 GB/s NT=1, 34.69 GB/s NT=8!)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_dense_w4sym_nt1(
        const __global uint  * restrict W_qs,
        const __global half  * restrict W_sc,
        const __global uint4 * restrict X_q8,
        const __global float * restrict X_sc,
        __global float       * restrict Y,
        int M, int K, int tok_off) {
    const int tile = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
    if (tile * 8 >= M) return;
    const int lane = (int)get_sub_group_local_id();
    const int row  = tile * 8 + lane;
    const uint G = (uint)(K >> 5);
    const ulong xb = (ulong)tok_off * (ulong)G * 2UL, sb = (ulong)tok_off * (ulong)G;
    const __global uint * wq = W_qs + (ulong)tile * (ulong)G * 32UL;
    const __global half * ws = W_sc + (ulong)tile * (ulong)G * 8UL + (ulong)lane;
    float acc = 0.0f;
    __attribute__((opencl_unroll_hint(1)))
    for (uint g = 0u; g < G; ++g) {
        const uint4 w  = intel_sub_group_block_read4(wq + (ulong)g * 32UL);
        const float dw = convert_float(ws[(ulong)g * 8UL]) * 0.125f;
        const uint4 x0 = X_q8[xb + (ulong)g * 2UL + 0UL];
        const uint4 x1 = X_q8[xb + (ulong)g * 2UL + 1UL];
        int id = 0;
        id = xelp_dp4a(( w.x       & 0xF0F0F0F0u) | 0x08080808u, x0.x, id);
        id = xelp_dp4a(((w.x << 4) & 0xF0F0F0F0u) | 0x08080808u, x0.y, id);
        id = xelp_dp4a(( w.y       & 0xF0F0F0F0u) | 0x08080808u, x0.z, id);
        id = xelp_dp4a(((w.y << 4) & 0xF0F0F0F0u) | 0x08080808u, x0.w, id);
        id = xelp_dp4a(( w.z       & 0xF0F0F0F0u) | 0x08080808u, x1.x, id);
        id = xelp_dp4a(((w.z << 4) & 0xF0F0F0F0u) | 0x08080808u, x1.y, id);
        id = xelp_dp4a(( w.w       & 0xF0F0F0F0u) | 0x08080808u, x1.z, id);
        id = xelp_dp4a(((w.w << 4) & 0xF0F0F0F0u) | 0x08080808u, x1.w, id);
        acc = fma(dw * X_sc[sb + (ulong)g], (float)id, acc);
    }
    if (row < M) Y[(ulong)tok_off * (ulong)M + (ulong)row] = acc;
}

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_dense_w4sym_m16_nt4(
        const __global uint  * restrict W_qs,
        const __global half  * restrict W_sc,
        const __global uint4 * restrict X_q8,
        const __global float * restrict X_sc,
        __global float       * restrict Y,
        int M, int K, int tok_off, int nt) {
    const int tile0 = ((int)get_group_id(0) * 8 + (int)get_sub_group_id()) * 2;
    if (tile0 * 8 >= M) return;
    const int tile1 = tile0 + 1, lane = (int)get_sub_group_local_id();
    const int row0 = tile0 * 8 + lane, row1 = tile1 * 8 + lane;
    const bool has1 = (tile1 * 8 < M);
    const uint G = (uint)(K >> 5); const ulong K4 = (ulong)G * 2UL;
    const __global uint * wq0 = W_qs + (ulong)tile0 * (ulong)G * 32UL;
    const __global half * ws0 = W_sc + (ulong)tile0 * (ulong)G * 8UL + (ulong)lane;
    const __global uint * wq1 = has1 ? (W_qs + (ulong)tile1 * (ulong)G * 32UL) : wq0;
    const __global half * ws1 = has1 ? (W_sc + (ulong)tile1 * (ulong)G * 8UL + (ulong)lane) : ws0;
    const int t0=tok_off, t1=(nt>1)?(tok_off+1):tok_off, t2=(nt>2)?(tok_off+2):tok_off, t3=(nt>3)?(tok_off+3):tok_off;
    float4 acc0=(float4)(0.0f), acc1=(float4)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (uint g = 0u; g < G; ++g) {
        const uint4 wa = intel_sub_group_block_read4(wq0 + (ulong)g * 32UL);
        const uint4 wb = intel_sub_group_block_read4(wq1 + (ulong)g * 32UL);
        const float dw0 = convert_float(ws0[(ulong)g * 8UL]) * 0.125f;
        const float dw1 = convert_float(ws1[(ulong)g * 8UL]) * 0.125f;
        int4 id0=(int4)(0), id1=(int4)(0);
        #define _WS4(WXA,WYA,WXB,WYB,XF) { \
            const uint a0=((WXA)&0xF0F0F0F0u)|0x08080808u, a1=(((WXA)<<4)&0xF0F0F0F0u)|0x08080808u, a2=((WYA)&0xF0F0F0F0u)|0x08080808u, a3=(((WYA)<<4)&0xF0F0F0F0u)|0x08080808u; \
            const uint b0=((WXB)&0xF0F0F0F0u)|0x08080808u, b1=(((WXB)<<4)&0xF0F0F0F0u)|0x08080808u, b2=((WYB)&0xF0F0F0F0u)|0x08080808u, b3=(((WYB)<<4)&0xF0F0F0F0u)|0x08080808u; \
            { const uint4 xv=X_q8[(ulong)t0*K4+(XF)]; id0.s0=xelp_dp4a(a0,xv.x,id0.s0); id0.s0=xelp_dp4a(a1,xv.y,id0.s0); id0.s0=xelp_dp4a(a2,xv.z,id0.s0); id0.s0=xelp_dp4a(a3,xv.w,id0.s0); id1.s0=xelp_dp4a(b0,xv.x,id1.s0); id1.s0=xelp_dp4a(b1,xv.y,id1.s0); id1.s0=xelp_dp4a(b2,xv.z,id1.s0); id1.s0=xelp_dp4a(b3,xv.w,id1.s0); } \
            { const uint4 xv=X_q8[(ulong)t1*K4+(XF)]; id0.s1=xelp_dp4a(a0,xv.x,id0.s1); id0.s1=xelp_dp4a(a1,xv.y,id0.s1); id0.s1=xelp_dp4a(a2,xv.z,id0.s1); id0.s1=xelp_dp4a(a3,xv.w,id0.s1); id1.s1=xelp_dp4a(b0,xv.x,id1.s1); id1.s1=xelp_dp4a(b1,xv.y,id1.s1); id1.s1=xelp_dp4a(b2,xv.z,id1.s1); id1.s1=xelp_dp4a(b3,xv.w,id1.s1); } \
            { const uint4 xv=X_q8[(ulong)t2*K4+(XF)]; id0.s2=xelp_dp4a(a0,xv.x,id0.s2); id0.s2=xelp_dp4a(a1,xv.y,id0.s2); id0.s2=xelp_dp4a(a2,xv.z,id0.s2); id0.s2=xelp_dp4a(a3,xv.w,id0.s2); id1.s2=xelp_dp4a(b0,xv.x,id1.s2); id1.s2=xelp_dp4a(b1,xv.y,id1.s2); id1.s2=xelp_dp4a(b2,xv.z,id1.s2); id1.s2=xelp_dp4a(b3,xv.w,id1.s2); } \
            { const uint4 xv=X_q8[(ulong)t3*K4+(XF)]; id0.s3=xelp_dp4a(a0,xv.x,id0.s3); id0.s3=xelp_dp4a(a1,xv.y,id0.s3); id0.s3=xelp_dp4a(a2,xv.z,id0.s3); id0.s3=xelp_dp4a(a3,xv.w,id0.s3); id1.s3=xelp_dp4a(b0,xv.x,id1.s3); id1.s3=xelp_dp4a(b1,xv.y,id1.s3); id1.s3=xelp_dp4a(b2,xv.z,id1.s3); id1.s3=xelp_dp4a(b3,xv.w,id1.s3); } }
        _WS4(wa.x,wa.y,wb.x,wb.y,(ulong)g*2UL+0UL) _WS4(wa.z,wa.w,wb.z,wb.w,(ulong)g*2UL+1UL)
        #undef _WS4
        { float xs=X_sc[(ulong)t0*G+g]; acc0.s0=fma(dw0*xs,(float)id0.s0,acc0.s0); acc1.s0=fma(dw1*xs,(float)id1.s0,acc1.s0); }
        { float xs=X_sc[(ulong)t1*G+g]; acc0.s1=fma(dw0*xs,(float)id0.s1,acc0.s1); acc1.s1=fma(dw1*xs,(float)id1.s1,acc1.s1); }
        { float xs=X_sc[(ulong)t2*G+g]; acc0.s2=fma(dw0*xs,(float)id0.s2,acc0.s2); acc1.s2=fma(dw1*xs,(float)id1.s2,acc1.s2); }
        { float xs=X_sc[(ulong)t3*G+g]; acc0.s3=fma(dw0*xs,(float)id0.s3,acc0.s3); acc1.s3=fma(dw1*xs,(float)id1.s3,acc1.s3); }
    }
    if (row0 < M) { Y[(ulong)(tok_off+0)*(ulong)M+row0]=acc0.s0; if (nt>1) Y[(ulong)(tok_off+1)*(ulong)M+row0]=acc0.s1; if (nt>2) Y[(ulong)(tok_off+2)*(ulong)M+row0]=acc0.s2; if (nt>3) Y[(ulong)(tok_off+3)*(ulong)M+row0]=acc0.s3; }
    if (has1 && row1 < M) { Y[(ulong)(tok_off+0)*(ulong)M+row1]=acc1.s0; if (nt>1) Y[(ulong)(tok_off+1)*(ulong)M+row1]=acc1.s1; if (nt>2) Y[(ulong)(tok_off+2)*(ulong)M+row1]=acc1.s2; if (nt>3) Y[(ulong)(tok_off+3)*(ulong)M+row1]=acc1.s3; }
}

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_dense_w4sym_m16_nt8(
        const __global uint  * restrict W_qs,
        const __global half  * restrict W_sc,
        const __global uint4 * restrict X_q8,
        const __global float * restrict X_sc,
        __global float       * restrict Y,
        int M, int K, int tok_off, int nt) {
    const int tile0 = ((int)get_group_id(0) * 8 + (int)get_sub_group_id()) * 2;
    if (tile0 * 8 >= M) return;
    const int tile1 = tile0 + 1, lane = (int)get_sub_group_local_id();
    const int row0 = tile0 * 8 + lane, row1 = tile1 * 8 + lane;
    const bool has1 = (tile1 * 8 < M);
    const uint G = (uint)(K >> 5); const ulong K4 = (ulong)G * 2UL;
    const __global uint * wq0 = W_qs + (ulong)tile0 * (ulong)G * 32UL;
    const __global half * ws0 = W_sc + (ulong)tile0 * (ulong)G * 8UL + (ulong)lane;
    const __global uint * wq1 = has1 ? (W_qs + (ulong)tile1 * (ulong)G * 32UL) : wq0;
    const __global half * ws1 = has1 ? (W_sc + (ulong)tile1 * (ulong)G * 8UL + (ulong)lane) : ws0;
    const int t0=tok_off, t1=(nt>1)?(tok_off+1):tok_off, t2=(nt>2)?(tok_off+2):tok_off, t3=(nt>3)?(tok_off+3):tok_off;
    const int t4=(nt>4)?(tok_off+4):tok_off, t5=(nt>5)?(tok_off+5):tok_off, t6=(nt>6)?(tok_off+6):tok_off, t7=(nt>7)?(tok_off+7):tok_off;
    float8 acc0=(float8)(0.0f), acc1=(float8)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (uint g = 0u; g < G; ++g) {
        const uint4 wa = intel_sub_group_block_read4(wq0 + (ulong)g * 32UL);
        const uint4 wb = intel_sub_group_block_read4(wq1 + (ulong)g * 32UL);
        const float dw0 = convert_float(ws0[(ulong)g * 8UL]) * 0.125f;
        const float dw1 = convert_float(ws1[(ulong)g * 8UL]) * 0.125f;
        int8 id0=(int8)(0), id1=(int8)(0);
        #define _WS8(WXA,WYA,WXB,WYB,XF) { \
            const uint a0=((WXA)&0xF0F0F0F0u)|0x08080808u, a1=(((WXA)<<4)&0xF0F0F0F0u)|0x08080808u, a2=((WYA)&0xF0F0F0F0u)|0x08080808u, a3=(((WYA)<<4)&0xF0F0F0F0u)|0x08080808u; \
            const uint b0=((WXB)&0xF0F0F0F0u)|0x08080808u, b1=(((WXB)<<4)&0xF0F0F0F0u)|0x08080808u, b2=((WYB)&0xF0F0F0F0u)|0x08080808u, b3=(((WYB)<<4)&0xF0F0F0F0u)|0x08080808u; \
            { const uint4 xv=X_q8[(ulong)t0*K4+(XF)]; id0.s0=xelp_dp4a(a0,xv.x,id0.s0); id0.s0=xelp_dp4a(a1,xv.y,id0.s0); id0.s0=xelp_dp4a(a2,xv.z,id0.s0); id0.s0=xelp_dp4a(a3,xv.w,id0.s0); id1.s0=xelp_dp4a(b0,xv.x,id1.s0); id1.s0=xelp_dp4a(b1,xv.y,id1.s0); id1.s0=xelp_dp4a(b2,xv.z,id1.s0); id1.s0=xelp_dp4a(b3,xv.w,id1.s0); } \
            { const uint4 xv=X_q8[(ulong)t1*K4+(XF)]; id0.s1=xelp_dp4a(a0,xv.x,id0.s1); id0.s1=xelp_dp4a(a1,xv.y,id0.s1); id0.s1=xelp_dp4a(a2,xv.z,id0.s1); id0.s1=xelp_dp4a(a3,xv.w,id0.s1); id1.s1=xelp_dp4a(b0,xv.x,id1.s1); id1.s1=xelp_dp4a(b1,xv.y,id1.s1); id1.s1=xelp_dp4a(b2,xv.z,id1.s1); id1.s1=xelp_dp4a(b3,xv.w,id1.s1); } \
            { const uint4 xv=X_q8[(ulong)t2*K4+(XF)]; id0.s2=xelp_dp4a(a0,xv.x,id0.s2); id0.s2=xelp_dp4a(a1,xv.y,id0.s2); id0.s2=xelp_dp4a(a2,xv.z,id0.s2); id0.s2=xelp_dp4a(a3,xv.w,id0.s2); id1.s2=xelp_dp4a(b0,xv.x,id1.s2); id1.s2=xelp_dp4a(b1,xv.y,id1.s2); id1.s2=xelp_dp4a(b2,xv.z,id1.s2); id1.s2=xelp_dp4a(b3,xv.w,id1.s2); } \
            { const uint4 xv=X_q8[(ulong)t3*K4+(XF)]; id0.s3=xelp_dp4a(a0,xv.x,id0.s3); id0.s3=xelp_dp4a(a1,xv.y,id0.s3); id0.s3=xelp_dp4a(a2,xv.z,id0.s3); id0.s3=xelp_dp4a(a3,xv.w,id0.s3); id1.s3=xelp_dp4a(b0,xv.x,id1.s3); id1.s3=xelp_dp4a(b1,xv.y,id1.s3); id1.s3=xelp_dp4a(b2,xv.z,id1.s3); id1.s3=xelp_dp4a(b3,xv.w,id1.s3); } \
            { const uint4 xv=X_q8[(ulong)t4*K4+(XF)]; id0.s4=xelp_dp4a(a0,xv.x,id0.s4); id0.s4=xelp_dp4a(a1,xv.y,id0.s4); id0.s4=xelp_dp4a(a2,xv.z,id0.s4); id0.s4=xelp_dp4a(a3,xv.w,id0.s4); id1.s4=xelp_dp4a(b0,xv.x,id1.s4); id1.s4=xelp_dp4a(b1,xv.y,id1.s4); id1.s4=xelp_dp4a(b2,xv.z,id1.s4); id1.s4=xelp_dp4a(b3,xv.w,id1.s4); } \
            { const uint4 xv=X_q8[(ulong)t5*K4+(XF)]; id0.s5=xelp_dp4a(a0,xv.x,id0.s5); id0.s5=xelp_dp4a(a1,xv.y,id0.s5); id0.s5=xelp_dp4a(a2,xv.z,id0.s5); id0.s5=xelp_dp4a(a3,xv.w,id0.s5); id1.s5=xelp_dp4a(b0,xv.x,id1.s5); id1.s5=xelp_dp4a(b1,xv.y,id1.s5); id1.s5=xelp_dp4a(b2,xv.z,id1.s5); id1.s5=xelp_dp4a(b3,xv.w,id1.s5); } \
            { const uint4 xv=X_q8[(ulong)t6*K4+(XF)]; id0.s6=xelp_dp4a(a0,xv.x,id0.s6); id0.s6=xelp_dp4a(a1,xv.y,id0.s6); id0.s6=xelp_dp4a(a2,xv.z,id0.s6); id0.s6=xelp_dp4a(a3,xv.w,id0.s6); id1.s6=xelp_dp4a(b0,xv.x,id1.s6); id1.s6=xelp_dp4a(b1,xv.y,id1.s6); id1.s6=xelp_dp4a(b2,xv.z,id1.s6); id1.s6=xelp_dp4a(b3,xv.w,id1.s6); } \
            { const uint4 xv=X_q8[(ulong)t7*K4+(XF)]; id0.s7=xelp_dp4a(a0,xv.x,id0.s7); id0.s7=xelp_dp4a(a1,xv.y,id0.s7); id0.s7=xelp_dp4a(a2,xv.z,id0.s7); id0.s7=xelp_dp4a(a3,xv.w,id0.s7); id1.s7=xelp_dp4a(b0,xv.x,id1.s7); id1.s7=xelp_dp4a(b1,xv.y,id1.s7); id1.s7=xelp_dp4a(b2,xv.z,id1.s7); id1.s7=xelp_dp4a(b3,xv.w,id1.s7); } }
        _WS8(wa.x,wa.y,wb.x,wb.y,(ulong)g*2UL+0UL) _WS8(wa.z,wa.w,wb.z,wb.w,(ulong)g*2UL+1UL)
        #undef _WS8
        { float xs=X_sc[(ulong)t0*G+g]; acc0.s0=fma(dw0*xs,(float)id0.s0,acc0.s0); acc1.s0=fma(dw1*xs,(float)id1.s0,acc1.s0); }
        { float xs=X_sc[(ulong)t1*G+g]; acc0.s1=fma(dw0*xs,(float)id0.s1,acc0.s1); acc1.s1=fma(dw1*xs,(float)id1.s1,acc1.s1); }
        { float xs=X_sc[(ulong)t2*G+g]; acc0.s2=fma(dw0*xs,(float)id0.s2,acc0.s2); acc1.s2=fma(dw1*xs,(float)id1.s2,acc1.s2); }
        { float xs=X_sc[(ulong)t3*G+g]; acc0.s3=fma(dw0*xs,(float)id0.s3,acc0.s3); acc1.s3=fma(dw1*xs,(float)id1.s3,acc1.s3); }
        { float xs=X_sc[(ulong)t4*G+g]; acc0.s4=fma(dw0*xs,(float)id0.s4,acc0.s4); acc1.s4=fma(dw1*xs,(float)id1.s4,acc1.s4); }
        { float xs=X_sc[(ulong)t5*G+g]; acc0.s5=fma(dw0*xs,(float)id0.s5,acc0.s5); acc1.s5=fma(dw1*xs,(float)id1.s5,acc1.s5); }
        { float xs=X_sc[(ulong)t6*G+g]; acc0.s6=fma(dw0*xs,(float)id0.s6,acc0.s6); acc1.s6=fma(dw1*xs,(float)id1.s6,acc1.s6); }
        { float xs=X_sc[(ulong)t7*G+g]; acc0.s7=fma(dw0*xs,(float)id0.s7,acc0.s7); acc1.s7=fma(dw1*xs,(float)id1.s7,acc1.s7); }
    }
    if (row0 < M) { Y[(ulong)(tok_off+0)*(ulong)M+row0]=acc0.s0; if(nt>1)Y[(ulong)(tok_off+1)*(ulong)M+row0]=acc0.s1; if(nt>2)Y[(ulong)(tok_off+2)*(ulong)M+row0]=acc0.s2; if(nt>3)Y[(ulong)(tok_off+3)*(ulong)M+row0]=acc0.s3; if(nt>4)Y[(ulong)(tok_off+4)*(ulong)M+row0]=acc0.s4; if(nt>5)Y[(ulong)(tok_off+5)*(ulong)M+row0]=acc0.s5; if(nt>6)Y[(ulong)(tok_off+6)*(ulong)M+row0]=acc0.s6; if(nt>7)Y[(ulong)(tok_off+7)*(ulong)M+row0]=acc0.s7; }
    if (has1 && row1 < M) { Y[(ulong)(tok_off+0)*(ulong)M+row1]=acc1.s0; if(nt>1)Y[(ulong)(tok_off+1)*(ulong)M+row1]=acc1.s1; if(nt>2)Y[(ulong)(tok_off+2)*(ulong)M+row1]=acc1.s2; if(nt>3)Y[(ulong)(tok_off+3)*(ulong)M+row1]=acc1.s3; if(nt>4)Y[(ulong)(tok_off+4)*(ulong)M+row1]=acc1.s4; if(nt>5)Y[(ulong)(tok_off+5)*(ulong)M+row1]=acc1.s5; if(nt>6)Y[(ulong)(tok_off+6)*(ulong)M+row1]=acc1.s6; if(nt>7)Y[(ulong)(tok_off+7)*(ulong)M+row1]=acc1.s7; }
}

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_dense_w4sym_sk_nt1(
        const __global uint  * restrict W_qs,
        const __global half  * restrict W_sc,
        const __global uint4 * restrict X_q8,
        const __global float * restrict X_sc,
        __global float       * restrict Y_part,
        int M, int K, int N_tot, int tok_off, int SK) {
    const int tile = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
    if (tile * 8 >= M) return;
    const int lane = (int)get_sub_group_local_id(), row = tile * 8 + lane, sk = (int)get_group_id(1);
    const uint G = (uint)(K >> 5), chunk = (G + (uint)SK - 1u) / (uint)SK;
    const uint g0 = (uint)sk * chunk, g1 = min(G, g0 + chunk);
    const ulong xb = (ulong)tok_off * (ulong)G * 2UL, sb = (ulong)tok_off * (ulong)G;
    const __global uint * wq = W_qs + (ulong)tile * (ulong)G * 32UL;
    const __global half * ws = W_sc + (ulong)tile * (ulong)G * 8UL + (ulong)lane;
    float acc = 0.0f;
    __attribute__((opencl_unroll_hint(1)))
    for (uint g = g0; g < g1; ++g) {
        const uint4 w = intel_sub_group_block_read4(wq + (ulong)g * 32UL);
        const float dw = convert_float(ws[(ulong)g * 8UL]) * 0.125f;
        const uint4 x0 = X_q8[xb + (ulong)g * 2UL + 0UL], x1 = X_q8[xb + (ulong)g * 2UL + 1UL];
        int id = 0;
        id = xelp_dp4a(( w.x       & 0xF0F0F0F0u) | 0x08080808u, x0.x, id);
        id = xelp_dp4a(((w.x << 4) & 0xF0F0F0F0u) | 0x08080808u, x0.y, id);
        id = xelp_dp4a(( w.y       & 0xF0F0F0F0u) | 0x08080808u, x0.z, id);
        id = xelp_dp4a(((w.y << 4) & 0xF0F0F0F0u) | 0x08080808u, x0.w, id);
        id = xelp_dp4a(( w.z       & 0xF0F0F0F0u) | 0x08080808u, x1.x, id);
        id = xelp_dp4a(((w.z << 4) & 0xF0F0F0F0u) | 0x08080808u, x1.y, id);
        id = xelp_dp4a(( w.w       & 0xF0F0F0F0u) | 0x08080808u, x1.z, id);
        id = xelp_dp4a(((w.w << 4) & 0xF0F0F0F0u) | 0x08080808u, x1.w, id);
        acc = fma(dw * X_sc[sb + (ulong)g], (float)id, acc);
    }
    if (row < M) Y_part[((ulong)sk * (ulong)N_tot + (ulong)tok_off) * (ulong)M + (ulong)row] = acc;
}

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_dense_w4sym_sk_m16_nt4(
        const __global uint  * restrict W_qs,
        const __global half  * restrict W_sc,
        const __global uint4 * restrict X_q8,
        const __global float * restrict X_sc,
        __global float       * restrict Y_part,
        int M, int K, int N_tot, int tok_off, int nt, int SK) {
    const int tile0 = ((int)get_group_id(0) * 8 + (int)get_sub_group_id()) * 2;
    if (tile0 * 8 >= M) return;
    const int tile1 = tile0 + 1, lane = (int)get_sub_group_local_id(), sk = (int)get_group_id(1);
    const int row0 = tile0 * 8 + lane, row1 = tile1 * 8 + lane;
    const bool has1 = (tile1 * 8 < M);
    const uint G = (uint)(K >> 5), chunk = (G + (uint)SK - 1u) / (uint)SK;
    const uint g0 = (uint)sk * chunk, g1 = min(G, g0 + chunk);
    const ulong K4 = (ulong)G * 2UL;
    const __global uint * wq0 = W_qs + (ulong)tile0 * (ulong)G * 32UL;
    const __global half * ws0 = W_sc + (ulong)tile0 * (ulong)G * 8UL + (ulong)lane;
    const __global uint * wq1 = has1 ? (W_qs + (ulong)tile1 * (ulong)G * 32UL) : wq0;
    const __global half * ws1 = has1 ? (W_sc + (ulong)tile1 * (ulong)G * 8UL + (ulong)lane) : ws0;
    const int t0=tok_off, t1=(nt>1)?(tok_off+1):tok_off, t2=(nt>2)?(tok_off+2):tok_off, t3=(nt>3)?(tok_off+3):tok_off;
    float4 acc0=(float4)(0.0f), acc1=(float4)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (uint g = g0; g < g1; ++g) {
        const uint4 wa = intel_sub_group_block_read4(wq0 + (ulong)g * 32UL);
        const uint4 wb = intel_sub_group_block_read4(wq1 + (ulong)g * 32UL);
        const float dw0 = convert_float(ws0[(ulong)g * 8UL]) * 0.125f;
        const float dw1 = convert_float(ws1[(ulong)g * 8UL]) * 0.125f;
        int4 id0=(int4)(0), id1=(int4)(0);
        #define _WSK4(WXA,WYA,WXB,WYB,XF) { \
            const uint a0=((WXA)&0xF0F0F0F0u)|0x08080808u, a1=(((WXA)<<4)&0xF0F0F0F0u)|0x08080808u, a2=((WYA)&0xF0F0F0F0u)|0x08080808u, a3=(((WYA)<<4)&0xF0F0F0F0u)|0x08080808u; \
            const uint b0=((WXB)&0xF0F0F0F0u)|0x08080808u, b1=(((WXB)<<4)&0xF0F0F0F0u)|0x08080808u, b2=((WYB)&0xF0F0F0F0u)|0x08080808u, b3=(((WYB)<<4)&0xF0F0F0F0u)|0x08080808u; \
            { const uint4 xv=X_q8[(ulong)t0*K4+(XF)]; id0.s0=xelp_dp4a(a0,xv.x,id0.s0); id0.s0=xelp_dp4a(a1,xv.y,id0.s0); id0.s0=xelp_dp4a(a2,xv.z,id0.s0); id0.s0=xelp_dp4a(a3,xv.w,id0.s0); id1.s0=xelp_dp4a(b0,xv.x,id1.s0); id1.s0=xelp_dp4a(b1,xv.y,id1.s0); id1.s0=xelp_dp4a(b2,xv.z,id1.s0); id1.s0=xelp_dp4a(b3,xv.w,id1.s0); } \
            { const uint4 xv=X_q8[(ulong)t1*K4+(XF)]; id0.s1=xelp_dp4a(a0,xv.x,id0.s1); id0.s1=xelp_dp4a(a1,xv.y,id0.s1); id0.s1=xelp_dp4a(a2,xv.z,id0.s1); id0.s1=xelp_dp4a(a3,xv.w,id0.s1); id1.s1=xelp_dp4a(b0,xv.x,id1.s1); id1.s1=xelp_dp4a(b1,xv.y,id1.s1); id1.s1=xelp_dp4a(b2,xv.z,id1.s1); id1.s1=xelp_dp4a(b3,xv.w,id1.s1); } \
            { const uint4 xv=X_q8[(ulong)t2*K4+(XF)]; id0.s2=xelp_dp4a(a0,xv.x,id0.s2); id0.s2=xelp_dp4a(a1,xv.y,id0.s2); id0.s2=xelp_dp4a(a2,xv.z,id0.s2); id0.s2=xelp_dp4a(a3,xv.w,id0.s2); id1.s2=xelp_dp4a(b0,xv.x,id1.s2); id1.s2=xelp_dp4a(b1,xv.y,id1.s2); id1.s2=xelp_dp4a(b2,xv.z,id1.s2); id1.s2=xelp_dp4a(b3,xv.w,id1.s2); } \
            { const uint4 xv=X_q8[(ulong)t3*K4+(XF)]; id0.s3=xelp_dp4a(a0,xv.x,id0.s3); id0.s3=xelp_dp4a(a1,xv.y,id0.s3); id0.s3=xelp_dp4a(a2,xv.z,id0.s3); id0.s3=xelp_dp4a(a3,xv.w,id0.s3); id1.s3=xelp_dp4a(b0,xv.x,id1.s3); id1.s3=xelp_dp4a(b1,xv.y,id1.s3); id1.s3=xelp_dp4a(b2,xv.z,id1.s3); id1.s3=xelp_dp4a(b3,xv.w,id1.s3); } }
        _WSK4(wa.x,wa.y,wb.x,wb.y,(ulong)g*2UL+0UL) _WSK4(wa.z,wa.w,wb.z,wb.w,(ulong)g*2UL+1UL)
        #undef _WSK4
        { float xs=X_sc[(ulong)t0*G+g]; acc0.s0=fma(dw0*xs,(float)id0.s0,acc0.s0); acc1.s0=fma(dw1*xs,(float)id1.s0,acc1.s0); }
        { float xs=X_sc[(ulong)t1*G+g]; acc0.s1=fma(dw0*xs,(float)id0.s1,acc0.s1); acc1.s1=fma(dw1*xs,(float)id1.s1,acc1.s1); }
        { float xs=X_sc[(ulong)t2*G+g]; acc0.s2=fma(dw0*xs,(float)id0.s2,acc0.s2); acc1.s2=fma(dw1*xs,(float)id1.s2,acc1.s2); }
        { float xs=X_sc[(ulong)t3*G+g]; acc0.s3=fma(dw0*xs,(float)id0.s3,acc0.s3); acc1.s3=fma(dw1*xs,(float)id1.s3,acc1.s3); }
    }
    const ulong yb = (ulong)sk * (ulong)N_tot * (ulong)M;
    if (row0 < M) { Y_part[yb+(ulong)(tok_off+0)*(ulong)M+row0]=acc0.s0; if(nt>1)Y_part[yb+(ulong)(tok_off+1)*(ulong)M+row0]=acc0.s1; if(nt>2)Y_part[yb+(ulong)(tok_off+2)*(ulong)M+row0]=acc0.s2; if(nt>3)Y_part[yb+(ulong)(tok_off+3)*(ulong)M+row0]=acc0.s3; }
    if (has1 && row1 < M) { Y_part[yb+(ulong)(tok_off+0)*(ulong)M+row1]=acc1.s0; if(nt>1)Y_part[yb+(ulong)(tok_off+1)*(ulong)M+row1]=acc1.s1; if(nt>2)Y_part[yb+(ulong)(tok_off+2)*(ulong)M+row1]=acc1.s2; if(nt>3)Y_part[yb+(ulong)(tok_off+3)*(ulong)M+row1]=acc1.s3; }
}

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_dense_w4sym_sk_m16_nt8(
        const __global uint  * restrict W_qs,
        const __global half  * restrict W_sc,
        const __global uint4 * restrict X_q8,
        const __global float * restrict X_sc,
        __global float       * restrict Y_part,
        int M, int K, int N_tot, int tok_off, int nt, int SK) {
    const int tile0 = ((int)get_group_id(0) * 8 + (int)get_sub_group_id()) * 2;
    if (tile0 * 8 >= M) return;
    const int tile1 = tile0 + 1, lane = (int)get_sub_group_local_id(), sk = (int)get_group_id(1);
    const int row0 = tile0 * 8 + lane, row1 = tile1 * 8 + lane;
    const bool has1 = (tile1 * 8 < M);
    const uint G = (uint)(K >> 5), chunk = (G + (uint)SK - 1u) / (uint)SK;
    const uint g0 = (uint)sk * chunk, g1 = min(G, g0 + chunk);
    const ulong K4 = (ulong)G * 2UL;
    const __global uint * wq0 = W_qs + (ulong)tile0 * (ulong)G * 32UL;
    const __global half * ws0 = W_sc + (ulong)tile0 * (ulong)G * 8UL + (ulong)lane;
    const __global uint * wq1 = has1 ? (W_qs + (ulong)tile1 * (ulong)G * 32UL) : wq0;
    const __global half * ws1 = has1 ? (W_sc + (ulong)tile1 * (ulong)G * 8UL + (ulong)lane) : ws0;
    const int t0=tok_off, t1=(nt>1)?(tok_off+1):tok_off, t2=(nt>2)?(tok_off+2):tok_off, t3=(nt>3)?(tok_off+3):tok_off;
    const int t4=(nt>4)?(tok_off+4):tok_off, t5=(nt>5)?(tok_off+5):tok_off, t6=(nt>6)?(tok_off+6):tok_off, t7=(nt>7)?(tok_off+7):tok_off;
    float8 acc0=(float8)(0.0f), acc1=(float8)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (uint g = g0; g < g1; ++g) {
        const uint4 wa = intel_sub_group_block_read4(wq0 + (ulong)g * 32UL);
        const uint4 wb = intel_sub_group_block_read4(wq1 + (ulong)g * 32UL);
        const float dw0 = convert_float(ws0[(ulong)g * 8UL]) * 0.125f;
        const float dw1 = convert_float(ws1[(ulong)g * 8UL]) * 0.125f;
        int8 id0=(int8)(0), id1=(int8)(0);
        #define _WSK8(WXA,WYA,WXB,WYB,XF) { \
            const uint a0=((WXA)&0xF0F0F0F0u)|0x08080808u, a1=(((WXA)<<4)&0xF0F0F0F0u)|0x08080808u, a2=((WYA)&0xF0F0F0F0u)|0x08080808u, a3=(((WYA)<<4)&0xF0F0F0F0u)|0x08080808u; \
            const uint b0=((WXB)&0xF0F0F0F0u)|0x08080808u, b1=(((WXB)<<4)&0xF0F0F0F0u)|0x08080808u, b2=((WYB)&0xF0F0F0F0u)|0x08080808u, b3=(((WYB)<<4)&0xF0F0F0F0u)|0x08080808u; \
            { const uint4 xv=X_q8[(ulong)t0*K4+(XF)]; id0.s0=xelp_dp4a(a0,xv.x,id0.s0); id0.s0=xelp_dp4a(a1,xv.y,id0.s0); id0.s0=xelp_dp4a(a2,xv.z,id0.s0); id0.s0=xelp_dp4a(a3,xv.w,id0.s0); id1.s0=xelp_dp4a(b0,xv.x,id1.s0); id1.s0=xelp_dp4a(b1,xv.y,id1.s0); id1.s0=xelp_dp4a(b2,xv.z,id1.s0); id1.s0=xelp_dp4a(b3,xv.w,id1.s0); } \
            { const uint4 xv=X_q8[(ulong)t1*K4+(XF)]; id0.s1=xelp_dp4a(a0,xv.x,id0.s1); id0.s1=xelp_dp4a(a1,xv.y,id0.s1); id0.s1=xelp_dp4a(a2,xv.z,id0.s1); id0.s1=xelp_dp4a(a3,xv.w,id0.s1); id1.s1=xelp_dp4a(b0,xv.x,id1.s1); id1.s1=xelp_dp4a(b1,xv.y,id1.s1); id1.s1=xelp_dp4a(b2,xv.z,id1.s1); id1.s1=xelp_dp4a(b3,xv.w,id1.s1); } \
            { const uint4 xv=X_q8[(ulong)t2*K4+(XF)]; id0.s2=xelp_dp4a(a0,xv.x,id0.s2); id0.s2=xelp_dp4a(a1,xv.y,id0.s2); id0.s2=xelp_dp4a(a2,xv.z,id0.s2); id0.s2=xelp_dp4a(a3,xv.w,id0.s2); id1.s2=xelp_dp4a(b0,xv.x,id1.s2); id1.s2=xelp_dp4a(b1,xv.y,id1.s2); id1.s2=xelp_dp4a(b2,xv.z,id1.s2); id1.s2=xelp_dp4a(b3,xv.w,id1.s2); } \
            { const uint4 xv=X_q8[(ulong)t3*K4+(XF)]; id0.s3=xelp_dp4a(a0,xv.x,id0.s3); id0.s3=xelp_dp4a(a1,xv.y,id0.s3); id0.s3=xelp_dp4a(a2,xv.z,id0.s3); id0.s3=xelp_dp4a(a3,xv.w,id0.s3); id1.s3=xelp_dp4a(b0,xv.x,id1.s3); id1.s3=xelp_dp4a(b1,xv.y,id1.s3); id1.s3=xelp_dp4a(b2,xv.z,id1.s3); id1.s3=xelp_dp4a(b3,xv.w,id1.s3); } \
            { const uint4 xv=X_q8[(ulong)t4*K4+(XF)]; id0.s4=xelp_dp4a(a0,xv.x,id0.s4); id0.s4=xelp_dp4a(a1,xv.y,id0.s4); id0.s4=xelp_dp4a(a2,xv.z,id0.s4); id0.s4=xelp_dp4a(a3,xv.w,id0.s4); id1.s4=xelp_dp4a(b0,xv.x,id1.s4); id1.s4=xelp_dp4a(b1,xv.y,id1.s4); id1.s4=xelp_dp4a(b2,xv.z,id1.s4); id1.s4=xelp_dp4a(b3,xv.w,id1.s4); } \
            { const uint4 xv=X_q8[(ulong)t5*K4+(XF)]; id0.s5=xelp_dp4a(a0,xv.x,id0.s5); id0.s5=xelp_dp4a(a1,xv.y,id0.s5); id0.s5=xelp_dp4a(a2,xv.z,id0.s5); id0.s5=xelp_dp4a(a3,xv.w,id0.s5); id1.s5=xelp_dp4a(b0,xv.x,id1.s5); id1.s5=xelp_dp4a(b1,xv.y,id1.s5); id1.s5=xelp_dp4a(b2,xv.z,id1.s5); id1.s5=xelp_dp4a(b3,xv.w,id1.s5); } \
            { const uint4 xv=X_q8[(ulong)t6*K4+(XF)]; id0.s6=xelp_dp4a(a0,xv.x,id0.s6); id0.s6=xelp_dp4a(a1,xv.y,id0.s6); id0.s6=xelp_dp4a(a2,xv.z,id0.s6); id0.s6=xelp_dp4a(a3,xv.w,id0.s6); id1.s6=xelp_dp4a(b0,xv.x,id1.s6); id1.s6=xelp_dp4a(b1,xv.y,id1.s6); id1.s6=xelp_dp4a(b2,xv.z,id1.s6); id1.s6=xelp_dp4a(b3,xv.w,id1.s6); } \
            { const uint4 xv=X_q8[(ulong)t7*K4+(XF)]; id0.s7=xelp_dp4a(a0,xv.x,id0.s7); id0.s7=xelp_dp4a(a1,xv.y,id0.s7); id0.s7=xelp_dp4a(a2,xv.z,id0.s7); id0.s7=xelp_dp4a(a3,xv.w,id0.s7); id1.s7=xelp_dp4a(b0,xv.x,id1.s7); id1.s7=xelp_dp4a(b1,xv.y,id1.s7); id1.s7=xelp_dp4a(b2,xv.z,id1.s7); id1.s7=xelp_dp4a(b3,xv.w,id1.s7); } }
        _WSK8(wa.x,wa.y,wb.x,wb.y,(ulong)g*2UL+0UL) _WSK8(wa.z,wa.w,wb.z,wb.w,(ulong)g*2UL+1UL)
        #undef _WSK8
        { float xs=X_sc[(ulong)t0*G+g]; acc0.s0=fma(dw0*xs,(float)id0.s0,acc0.s0); acc1.s0=fma(dw1*xs,(float)id1.s0,acc1.s0); }
        { float xs=X_sc[(ulong)t1*G+g]; acc0.s1=fma(dw0*xs,(float)id0.s1,acc0.s1); acc1.s1=fma(dw1*xs,(float)id1.s1,acc1.s1); }
        { float xs=X_sc[(ulong)t2*G+g]; acc0.s2=fma(dw0*xs,(float)id0.s2,acc0.s2); acc1.s2=fma(dw1*xs,(float)id1.s2,acc1.s2); }
        { float xs=X_sc[(ulong)t3*G+g]; acc0.s3=fma(dw0*xs,(float)id0.s3,acc0.s3); acc1.s3=fma(dw1*xs,(float)id1.s3,acc1.s3); }
        { float xs=X_sc[(ulong)t4*G+g]; acc0.s4=fma(dw0*xs,(float)id0.s4,acc0.s4); acc1.s4=fma(dw1*xs,(float)id1.s4,acc1.s4); }
        { float xs=X_sc[(ulong)t5*G+g]; acc0.s5=fma(dw0*xs,(float)id0.s5,acc0.s5); acc1.s5=fma(dw1*xs,(float)id1.s5,acc1.s5); }
        { float xs=X_sc[(ulong)t6*G+g]; acc0.s6=fma(dw0*xs,(float)id0.s6,acc0.s6); acc1.s6=fma(dw1*xs,(float)id1.s6,acc1.s6); }
        { float xs=X_sc[(ulong)t7*G+g]; acc0.s7=fma(dw0*xs,(float)id0.s7,acc0.s7); acc1.s7=fma(dw1*xs,(float)id1.s7,acc1.s7); }
    }
    const ulong yb = (ulong)sk * (ulong)N_tot * (ulong)M;
    if (row0 < M) { Y_part[yb+(ulong)(tok_off+0)*(ulong)M+row0]=acc0.s0; if(nt>1)Y_part[yb+(ulong)(tok_off+1)*(ulong)M+row0]=acc0.s1; if(nt>2)Y_part[yb+(ulong)(tok_off+2)*(ulong)M+row0]=acc0.s2; if(nt>3)Y_part[yb+(ulong)(tok_off+3)*(ulong)M+row0]=acc0.s3; if(nt>4)Y_part[yb+(ulong)(tok_off+4)*(ulong)M+row0]=acc0.s4; if(nt>5)Y_part[yb+(ulong)(tok_off+5)*(ulong)M+row0]=acc0.s5; if(nt>6)Y_part[yb+(ulong)(tok_off+6)*(ulong)M+row0]=acc0.s6; if(nt>7)Y_part[yb+(ulong)(tok_off+7)*(ulong)M+row0]=acc0.s7; }
    if (has1 && row1 < M) { Y_part[yb+(ulong)(tok_off+0)*(ulong)M+row1]=acc1.s0; if(nt>1)Y_part[yb+(ulong)(tok_off+1)*(ulong)M+row1]=acc1.s1; if(nt>2)Y_part[yb+(ulong)(tok_off+2)*(ulong)M+row1]=acc1.s2; if(nt>3)Y_part[yb+(ulong)(tok_off+3)*(ulong)M+row1]=acc1.s3; if(nt>4)Y_part[yb+(ulong)(tok_off+4)*(ulong)M+row1]=acc1.s4; if(nt>5)Y_part[yb+(ulong)(tok_off+5)*(ulong)M+row1]=acc1.s5; if(nt>6)Y_part[yb+(ulong)(tok_off+6)*(ulong)M+row1]=acc1.s6; if(nt>7)Y_part[yb+(ulong)(tok_off+7)*(ulong)M+row1]=acc1.s7; }
}

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void xelp_prefill_w4sym_m64n32(
        const __global uint  * restrict W_qs,
        const __global half  * restrict W_sc,
        const __global uint  * restrict X_q8,
        const __global float * restrict X_sc_T,
        __global float       * restrict Y,
        int M, int K, int N) {
    __local uint  s_x[32][8];
    __local float s_sc[32];
    const int tid=(int)get_local_id(0), sg=(int)get_sub_group_id(), lane=(int)get_sub_group_local_id();
    const int sg_m=sg&3, sg_n=sg>>2, m_base=(int)get_group_id(0)*64, n_base=(int)get_group_id(1)*32;
    const int tile0=(m_base>>3)+sg_m*2, tile1=tile0+1, row0=tile0*8+lane, row1=tile1*8+lane;
    const bool has0=(tile0*8<M), has1=(tile1*8<M); const int nt0=sg_n*8;
    const uint G=(uint)(K>>5); const ulong K4=(ulong)G*8UL;
    const __global uint * wq0 = has0 ? (W_qs+(ulong)tile0*(ulong)G*32UL) : W_qs;
    const __global half * ws0 = has0 ? (W_sc+(ulong)tile0*(ulong)G*8UL+(ulong)lane) : W_sc;
    const __global uint * wq1 = has1 ? (W_qs+(ulong)tile1*(ulong)G*32UL) : wq0;
    const __global half * ws1 = has1 ? (W_sc+(ulong)tile1*(ulong)G*8UL+(ulong)lane) : ws0;
    float8 acc0=(float8)(0.0f), acc1=(float8)(0.0f);
    const int ld_t=tid>>2, ld_k2=tid&3;
    __attribute__((opencl_unroll_hint(1)))
    for (uint g = 0u; g < G; ++g) {
        const int gtok = n_base + ld_t;
        if (gtok < N) { const ulong xb=(ulong)gtok*K4+(ulong)g*8UL+(ulong)(ld_k2*2); s_x[ld_t][ld_k2*2]=X_q8[xb]; s_x[ld_t][ld_k2*2+1]=X_q8[xb+1UL]; }
        else { s_x[ld_t][ld_k2*2]=0u; s_x[ld_t][ld_k2*2+1]=0u; }
        if (tid < 32) { const int st=n_base+tid; s_sc[tid]=(st<N)?X_sc_T[(ulong)g*(ulong)N+(ulong)st]:0.0f; }
        barrier(CLK_LOCAL_MEM_FENCE);
        const uint4 wa=intel_sub_group_block_read4(wq0+(ulong)g*32UL), wb=intel_sub_group_block_read4(wq1+(ulong)g*32UL);
        const float dw0=convert_float(ws0[(ulong)g*8UL])*0.125f, dw1=convert_float(ws1[(ulong)g*8UL])*0.125f;
        int8 id0=(int8)(0), id1=(int8)(0);
        #define _PFWS(WA_W,WB_W,K0,K1) { \
            const uint a0=((WA_W)&0xF0F0F0F0u)|0x08080808u, a1=(((WA_W)<<4)&0xF0F0F0F0u)|0x08080808u; \
            const uint b0=((WB_W)&0xF0F0F0F0u)|0x08080808u, b1=(((WB_W)<<4)&0xF0F0F0F0u)|0x08080808u; \
            { const uint x0=s_x[nt0+0][K0],x1=s_x[nt0+0][K1]; id0.s0=xelp_dp4a(a0,x0,id0.s0); id0.s0=xelp_dp4a(a1,x1,id0.s0); id1.s0=xelp_dp4a(b0,x0,id1.s0); id1.s0=xelp_dp4a(b1,x1,id1.s0); } \
            { const uint x0=s_x[nt0+1][K0],x1=s_x[nt0+1][K1]; id0.s1=xelp_dp4a(a0,x0,id0.s1); id0.s1=xelp_dp4a(a1,x1,id0.s1); id1.s1=xelp_dp4a(b0,x0,id1.s1); id1.s1=xelp_dp4a(b1,x1,id1.s1); } \
            { const uint x0=s_x[nt0+2][K0],x1=s_x[nt0+2][K1]; id0.s2=xelp_dp4a(a0,x0,id0.s2); id0.s2=xelp_dp4a(a1,x1,id0.s2); id1.s2=xelp_dp4a(b0,x0,id1.s2); id1.s2=xelp_dp4a(b1,x1,id1.s2); } \
            { const uint x0=s_x[nt0+3][K0],x1=s_x[nt0+3][K1]; id0.s3=xelp_dp4a(a0,x0,id0.s3); id0.s3=xelp_dp4a(a1,x1,id0.s3); id1.s3=xelp_dp4a(b0,x0,id1.s3); id1.s3=xelp_dp4a(b1,x1,id1.s3); } \
            { const uint x0=s_x[nt0+4][K0],x1=s_x[nt0+4][K1]; id0.s4=xelp_dp4a(a0,x0,id0.s4); id0.s4=xelp_dp4a(a1,x1,id0.s4); id1.s4=xelp_dp4a(b0,x0,id1.s4); id1.s4=xelp_dp4a(b1,x1,id1.s4); } \
            { const uint x0=s_x[nt0+5][K0],x1=s_x[nt0+5][K1]; id0.s5=xelp_dp4a(a0,x0,id0.s5); id0.s5=xelp_dp4a(a1,x1,id0.s5); id1.s5=xelp_dp4a(b0,x0,id1.s5); id1.s5=xelp_dp4a(b1,x1,id1.s5); } \
            { const uint x0=s_x[nt0+6][K0],x1=s_x[nt0+6][K1]; id0.s6=xelp_dp4a(a0,x0,id0.s6); id0.s6=xelp_dp4a(a1,x1,id0.s6); id1.s6=xelp_dp4a(b0,x0,id1.s6); id1.s6=xelp_dp4a(b1,x1,id1.s6); } \
            { const uint x0=s_x[nt0+7][K0],x1=s_x[nt0+7][K1]; id0.s7=xelp_dp4a(a0,x0,id0.s7); id0.s7=xelp_dp4a(a1,x1,id0.s7); id1.s7=xelp_dp4a(b0,x0,id1.s7); id1.s7=xelp_dp4a(b1,x1,id1.s7); } }
        _PFWS(wa.x,wb.x,0,1) _PFWS(wa.y,wb.y,2,3) _PFWS(wa.z,wb.z,4,5) _PFWS(wa.w,wb.w,6,7)
        #undef _PFWS
        acc0.s0=fma(dw0*s_sc[nt0+0],(float)id0.s0,acc0.s0); acc1.s0=fma(dw1*s_sc[nt0+0],(float)id1.s0,acc1.s0);
        acc0.s1=fma(dw0*s_sc[nt0+1],(float)id0.s1,acc0.s1); acc1.s1=fma(dw1*s_sc[nt0+1],(float)id1.s1,acc1.s1);
        acc0.s2=fma(dw0*s_sc[nt0+2],(float)id0.s2,acc0.s2); acc1.s2=fma(dw1*s_sc[nt0+2],(float)id1.s2,acc1.s2);
        acc0.s3=fma(dw0*s_sc[nt0+3],(float)id0.s3,acc0.s3); acc1.s3=fma(dw1*s_sc[nt0+3],(float)id1.s3,acc1.s3);
        acc0.s4=fma(dw0*s_sc[nt0+4],(float)id0.s4,acc0.s4); acc1.s4=fma(dw1*s_sc[nt0+4],(float)id1.s4,acc1.s4);
        acc0.s5=fma(dw0*s_sc[nt0+5],(float)id0.s5,acc0.s5); acc1.s5=fma(dw1*s_sc[nt0+5],(float)id1.s5,acc1.s5);
        acc0.s6=fma(dw0*s_sc[nt0+6],(float)id0.s6,acc0.s6); acc1.s6=fma(dw1*s_sc[nt0+6],(float)id1.s6,acc1.s6);
        acc0.s7=fma(dw0*s_sc[nt0+7],(float)id0.s7,acc0.s7); acc1.s7=fma(dw1*s_sc[nt0+7],(float)id1.s7,acc1.s7);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    #define _PFWSS(K,C) if (n_base+nt0+(K)<N) { if (row0<M) Y[(ulong)(n_base+nt0+(K))*(ulong)M+row0]=acc0.C; if (row1<M) Y[(ulong)(n_base+nt0+(K))*(ulong)M+row1]=acc1.C; }
    _PFWSS(0,s0) _PFWSS(1,s1) _PFWSS(2,s2) _PFWSS(3,s3) _PFWSS(4,s4) _PFWSS(5,s5) _PFWSS(6,s6) _PFWSS(7,s7)
    #undef _PFWSS
}

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void xelp_prefill_w4sym_sk_m64n32(
        const __global uint  * restrict W_qs,
        const __global half  * restrict W_sc,
        const __global uint  * restrict X_q8,
        const __global float * restrict X_sc_T,
        __global float       * restrict Y_part,
        int M, int K, int N, int SK) {
    __local uint  s_x[32][8];
    __local float s_sc[32];
    const int tid=(int)get_local_id(0), sg=(int)get_sub_group_id(), lane=(int)get_sub_group_local_id(), sk=(int)get_group_id(2);
    const int sg_m=sg&3, sg_n=sg>>2, m_base=(int)get_group_id(0)*64, n_base=(int)get_group_id(1)*32;
    const int tile0=(m_base>>3)+sg_m*2, tile1=tile0+1, row0=tile0*8+lane, row1=tile1*8+lane;
    const bool has0=(tile0*8<M), has1=(tile1*8<M); const int nt0=sg_n*8;
    const uint G=(uint)(K>>5), chunk=(G+(uint)SK-1u)/(uint)SK, g0=(uint)sk*chunk, g1=min(G,g0+chunk);
    const ulong K4=(ulong)G*8UL;
    const __global uint * wq0 = has0 ? (W_qs+(ulong)tile0*(ulong)G*32UL) : W_qs;
    const __global half * ws0 = has0 ? (W_sc+(ulong)tile0*(ulong)G*8UL+(ulong)lane) : W_sc;
    const __global uint * wq1 = has1 ? (W_qs+(ulong)tile1*(ulong)G*32UL) : wq0;
    const __global half * ws1 = has1 ? (W_sc+(ulong)tile1*(ulong)G*8UL+(ulong)lane) : ws0;
    float8 acc0=(float8)(0.0f), acc1=(float8)(0.0f);
    const int ld_t=tid>>2, ld_k2=tid&3;
    __attribute__((opencl_unroll_hint(1)))
    for (uint g = g0; g < g1; ++g) {
        const int gtok = n_base + ld_t;
        if (gtok < N) { const ulong xb=(ulong)gtok*K4+(ulong)g*8UL+(ulong)(ld_k2*2); s_x[ld_t][ld_k2*2]=X_q8[xb]; s_x[ld_t][ld_k2*2+1]=X_q8[xb+1UL]; }
        else { s_x[ld_t][ld_k2*2]=0u; s_x[ld_t][ld_k2*2+1]=0u; }
        if (tid < 32) { const int st=n_base+tid; s_sc[tid]=(st<N)?X_sc_T[(ulong)g*(ulong)N+(ulong)st]:0.0f; }
        barrier(CLK_LOCAL_MEM_FENCE);
        const uint4 wa=intel_sub_group_block_read4(wq0+(ulong)g*32UL), wb=intel_sub_group_block_read4(wq1+(ulong)g*32UL);
        const float dw0=convert_float(ws0[(ulong)g*8UL])*0.125f, dw1=convert_float(ws1[(ulong)g*8UL])*0.125f;
        int8 id0=(int8)(0), id1=(int8)(0);
        #define _PFWSK(WA_W,WB_W,K0,K1) { \
            const uint a0=((WA_W)&0xF0F0F0F0u)|0x08080808u, a1=(((WA_W)<<4)&0xF0F0F0F0u)|0x08080808u; \
            const uint b0=((WB_W)&0xF0F0F0F0u)|0x08080808u, b1=(((WB_W)<<4)&0xF0F0F0F0u)|0x08080808u; \
            { const uint x0=s_x[nt0+0][K0],x1=s_x[nt0+0][K1]; id0.s0=xelp_dp4a(a0,x0,id0.s0); id0.s0=xelp_dp4a(a1,x1,id0.s0); id1.s0=xelp_dp4a(b0,x0,id1.s0); id1.s0=xelp_dp4a(b1,x1,id1.s0); } \
            { const uint x0=s_x[nt0+1][K0],x1=s_x[nt0+1][K1]; id0.s1=xelp_dp4a(a0,x0,id0.s1); id0.s1=xelp_dp4a(a1,x1,id0.s1); id1.s1=xelp_dp4a(b0,x0,id1.s1); id1.s1=xelp_dp4a(b1,x1,id1.s1); } \
            { const uint x0=s_x[nt0+2][K0],x1=s_x[nt0+2][K1]; id0.s2=xelp_dp4a(a0,x0,id0.s2); id0.s2=xelp_dp4a(a1,x1,id0.s2); id1.s2=xelp_dp4a(b0,x0,id1.s2); id1.s2=xelp_dp4a(b1,x1,id1.s2); } \
            { const uint x0=s_x[nt0+3][K0],x1=s_x[nt0+3][K1]; id0.s3=xelp_dp4a(a0,x0,id0.s3); id0.s3=xelp_dp4a(a1,x1,id0.s3); id1.s3=xelp_dp4a(b0,x0,id1.s3); id1.s3=xelp_dp4a(b1,x1,id1.s3); } \
            { const uint x0=s_x[nt0+4][K0],x1=s_x[nt0+4][K1]; id0.s4=xelp_dp4a(a0,x0,id0.s4); id0.s4=xelp_dp4a(a1,x1,id0.s4); id1.s4=xelp_dp4a(b0,x0,id1.s4); id1.s4=xelp_dp4a(b1,x1,id1.s4); } \
            { const uint x0=s_x[nt0+5][K0],x1=s_x[nt0+5][K1]; id0.s5=xelp_dp4a(a0,x0,id0.s5); id0.s5=xelp_dp4a(a1,x1,id0.s5); id1.s5=xelp_dp4a(b0,x0,id1.s5); id1.s5=xelp_dp4a(b1,x1,id1.s5); } \
            { const uint x0=s_x[nt0+6][K0],x1=s_x[nt0+6][K1]; id0.s6=xelp_dp4a(a0,x0,id0.s6); id0.s6=xelp_dp4a(a1,x1,id0.s6); id1.s6=xelp_dp4a(b0,x0,id1.s6); id1.s6=xelp_dp4a(b1,x1,id1.s6); } \
            { const uint x0=s_x[nt0+7][K0],x1=s_x[nt0+7][K1]; id0.s7=xelp_dp4a(a0,x0,id0.s7); id0.s7=xelp_dp4a(a1,x1,id0.s7); id1.s7=xelp_dp4a(b0,x0,id1.s7); id1.s7=xelp_dp4a(b1,x1,id1.s7); } }
        _PFWSK(wa.x,wb.x,0,1) _PFWSK(wa.y,wb.y,2,3) _PFWSK(wa.z,wb.z,4,5) _PFWSK(wa.w,wb.w,6,7)
        #undef _PFWSK
        acc0.s0=fma(dw0*s_sc[nt0+0],(float)id0.s0,acc0.s0); acc1.s0=fma(dw1*s_sc[nt0+0],(float)id1.s0,acc1.s0);
        acc0.s1=fma(dw0*s_sc[nt0+1],(float)id0.s1,acc0.s1); acc1.s1=fma(dw1*s_sc[nt0+1],(float)id1.s1,acc1.s1);
        acc0.s2=fma(dw0*s_sc[nt0+2],(float)id0.s2,acc0.s2); acc1.s2=fma(dw1*s_sc[nt0+2],(float)id1.s2,acc1.s2);
        acc0.s3=fma(dw0*s_sc[nt0+3],(float)id0.s3,acc0.s3); acc1.s3=fma(dw1*s_sc[nt0+3],(float)id1.s3,acc1.s3);
        acc0.s4=fma(dw0*s_sc[nt0+4],(float)id0.s4,acc0.s4); acc1.s4=fma(dw1*s_sc[nt0+4],(float)id1.s4,acc1.s4);
        acc0.s5=fma(dw0*s_sc[nt0+5],(float)id0.s5,acc0.s5); acc1.s5=fma(dw1*s_sc[nt0+5],(float)id1.s5,acc1.s5);
        acc0.s6=fma(dw0*s_sc[nt0+6],(float)id0.s6,acc0.s6); acc1.s6=fma(dw1*s_sc[nt0+6],(float)id1.s6,acc1.s6);
        acc0.s7=fma(dw0*s_sc[nt0+7],(float)id0.s7,acc0.s7); acc1.s7=fma(dw1*s_sc[nt0+7],(float)id1.s7,acc1.s7);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const ulong yb = (ulong)sk * (ulong)N * (ulong)M;
    #define _PFWSKS(K,C) if (n_base+nt0+(K)<N) { if (row0<M) Y_part[yb+(ulong)(n_base+nt0+(K))*(ulong)M+row0]=acc0.C; if (row1<M) Y_part[yb+(ulong)(n_base+nt0+(K))*(ulong)M+row1]=acc1.C; }
    _PFWSKS(0,s0) _PFWSKS(1,s1) _PFWSKS(2,s2) _PFWSKS(3,s3) _PFWSKS(4,s4) _PFWSKS(5,s5) _PFWSKS(6,s6) _PFWSKS(7,s7)
    #undef _PFWSKS
}

// ============================================================================
// 4. Small F16 MatVec & Split-K (router, gdn_ba, DF2 conv_proj/sel_hidden)
//    Phase 1 Winner (+35.7%): SIMD16 16-lane SoA [M/16][K/8][4][16] u32!
//    Groups: ((M+63)/64, 1 or SK, 1), Local: (64, 1, 1) [4 x SIMD16]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_matvec_f16_s16_nt1(
        const __global uint   * restrict W_f16,
        const __global float4 * restrict X,
        __global float        * restrict Y,
        int M,
        int K,
        int tok_off) {
    const int tile = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    if (tile * 16 >= M) return;
    const int lane = (int)get_sub_group_local_id();
    const int row  = tile * 16 + lane;

    const int   K8 = K >> 3;
    const ulong xb = (ulong)tok_off * (ulong)(K >> 2);
    const __global uint * wq = W_f16 + (ulong)tile * (ulong)K8 * 64UL;

    float acc = 0.0f;
    __attribute__((opencl_unroll_hint(1)))
    for (int g = 0; g < K8; ++g) {
        const uint4  w  = intel_sub_group_block_read4(wq + (ulong)g * 64UL);
        const float4 xa = X[xb + (ulong)g * 2UL + 0UL];
        const float4 xb_v = X[xb + (ulong)g * 2UL + 1UL];
        const float2 w0 = convert_float2(as_half2(w.x));
        const float2 w1 = convert_float2(as_half2(w.y));
        const float2 w2 = convert_float2(as_half2(w.z));
        const float2 w3 = convert_float2(as_half2(w.w));
        acc = fma(w0.x, xa.x, acc); acc = fma(w0.y, xa.y, acc);
        acc = fma(w1.x, xa.z, acc); acc = fma(w1.y, xa.w, acc);
        acc = fma(w2.x, xb_v.x, acc); acc = fma(w2.y, xb_v.y, acc);
        acc = fma(w3.x, xb_v.z, acc); acc = fma(w3.y, xb_v.w, acc);
    }
    if (row < M) Y[(ulong)tok_off * (ulong)M + (ulong)row] = acc;
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_matvec_f16_s16_nt4(
        const __global uint   * restrict W_f16,
        const __global float4 * restrict X,
        __global float        * restrict Y,
        int M,
        int K,
        int tok_off,
        int nt) {
    const int tile = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    if (tile * 16 >= M) return;
    const int lane = (int)get_sub_group_local_id();
    const int row  = tile * 16 + lane;

    const int   K8 = K >> 3;
    const ulong K4 = (ulong)(K >> 2);
    const __global uint * wq = W_f16 + (ulong)tile * (ulong)K8 * 64UL;

    const int t0 = tok_off;
    const int t1 = (nt > 1) ? (tok_off + 1) : tok_off;
    const int t2 = (nt > 2) ? (tok_off + 2) : tok_off;
    const int t3 = (nt > 3) ? (tok_off + 3) : tok_off;

    float4 acc = (float4)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (int g = 0; g < K8; ++g) {
        const uint4 w = intel_sub_group_block_read4(wq + (ulong)g * 64UL);
        const ulong xo = (ulong)g * 2UL;
        {
            const float2 w0 = convert_float2(as_half2(w.x)), w1 = convert_float2(as_half2(w.y));
            #define _F4A(TT, C) { const float4 xa=X[(ulong)(TT)*K4+xo]; float d=acc.C; d=fma(w0.x,xa.x,d); d=fma(w0.y,xa.y,d); d=fma(w1.x,xa.z,d); d=fma(w1.y,xa.w,d); acc.C=d; }
            _F4A(t0,s0) _F4A(t1,s1) _F4A(t2,s2) _F4A(t3,s3)
            #undef _F4A
        }
        {
            const float2 w2 = convert_float2(as_half2(w.z)), w3 = convert_float2(as_half2(w.w));
            #define _F4B(TT, C) { const float4 xb=X[(ulong)(TT)*K4+xo+1UL]; float d=acc.C; d=fma(w2.x,xb.x,d); d=fma(w2.y,xb.y,d); d=fma(w3.x,xb.z,d); d=fma(w3.y,xb.w,d); acc.C=d; }
            _F4B(t0,s0) _F4B(t1,s1) _F4B(t2,s2) _F4B(t3,s3)
            #undef _F4B
        }
    }
    if (row < M) {
        Y[(ulong)(tok_off+0)*(ulong)M+row]=acc.s0;
        if (nt>1) Y[(ulong)(tok_off+1)*(ulong)M+row]=acc.s1;
        if (nt>2) Y[(ulong)(tok_off+2)*(ulong)M+row]=acc.s2;
        if (nt>3) Y[(ulong)(tok_off+3)*(ulong)M+row]=acc.s3;
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_matvec_f16_s16_nt8(
        const __global uint   * restrict W_f16,
        const __global float4 * restrict X,
        __global float        * restrict Y,
        int M,
        int K,
        int tok_off,
        int nt) {
    const int tile = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    if (tile * 16 >= M) return;
    const int lane = (int)get_sub_group_local_id();
    const int row  = tile * 16 + lane;

    const int   K8 = K >> 3;
    const ulong K4 = (ulong)(K >> 2);
    const __global uint * wq = W_f16 + (ulong)tile * (ulong)K8 * 64UL;

    const int t0 = tok_off;
    const int t1 = (nt > 1) ? (tok_off + 1) : tok_off;
    const int t2 = (nt > 2) ? (tok_off + 2) : tok_off;
    const int t3 = (nt > 3) ? (tok_off + 3) : tok_off;
    const int t4 = (nt > 4) ? (tok_off + 4) : tok_off;
    const int t5 = (nt > 5) ? (tok_off + 5) : tok_off;
    const int t6 = (nt > 6) ? (tok_off + 6) : tok_off;
    const int t7 = (nt > 7) ? (tok_off + 7) : tok_off;

    float8 acc = (float8)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (int g = 0; g < K8; ++g) {
        const uint4 w = intel_sub_group_block_read4(wq + (ulong)g * 64UL);
        const ulong xo = (ulong)g * 2UL;
        {
            const float2 w0 = convert_float2(as_half2(w.x)), w1 = convert_float2(as_half2(w.y));
            #define _F8A(TT, C) { const float4 xa=X[(ulong)(TT)*K4+xo]; float d=acc.C; d=fma(w0.x,xa.x,d); d=fma(w0.y,xa.y,d); d=fma(w1.x,xa.z,d); d=fma(w1.y,xa.w,d); acc.C=d; }
            _F8A(t0,s0) _F8A(t1,s1) _F8A(t2,s2) _F8A(t3,s3) _F8A(t4,s4) _F8A(t5,s5) _F8A(t6,s6) _F8A(t7,s7)
            #undef _F8A
        }
        {
            const float2 w2 = convert_float2(as_half2(w.z)), w3 = convert_float2(as_half2(w.w));
            #define _F8B(TT, C) { const float4 xb=X[(ulong)(TT)*K4+xo+1UL]; float d=acc.C; d=fma(w2.x,xb.x,d); d=fma(w2.y,xb.y,d); d=fma(w3.x,xb.z,d); d=fma(w3.y,xb.w,d); acc.C=d; }
            _F8B(t0,s0) _F8B(t1,s1) _F8B(t2,s2) _F8B(t3,s3) _F8B(t4,s4) _F8B(t5,s5) _F8B(t6,s6) _F8B(t7,s7)
            #undef _F8B
        }
    }
    if (row < M) {
        Y[(ulong)(tok_off+0)*(ulong)M+row]=acc.s0;
        if (nt>1) Y[(ulong)(tok_off+1)*(ulong)M+row]=acc.s1;
        if (nt>2) Y[(ulong)(tok_off+2)*(ulong)M+row]=acc.s2;
        if (nt>3) Y[(ulong)(tok_off+3)*(ulong)M+row]=acc.s3;
        if (nt>4) Y[(ulong)(tok_off+4)*(ulong)M+row]=acc.s4;
        if (nt>5) Y[(ulong)(tok_off+5)*(ulong)M+row]=acc.s5;
        if (nt>6) Y[(ulong)(tok_off+6)*(ulong)M+row]=acc.s6;
        if (nt>7) Y[(ulong)(tok_off+7)*(ulong)M+row]=acc.s7;
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_matvec_f16_s16_sk_nt1(
        const __global uint   * restrict W_f16,
        const __global float4 * restrict X,
        __global float        * restrict Y_part,
        int M,
        int K,
        int N_tot,
        int tok_off,
        int SK) {
    const int tile = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    if (tile * 16 >= M) return;
    const int lane = (int)get_sub_group_local_id();
    const int row  = tile * 16 + lane;
    const int sk   = (int)get_group_id(1);

    const int   K8    = K >> 3;
    const int   chunk = (K8 + SK - 1) / SK;
    const int   g0    = sk * chunk;
    const int   g1    = min(K8, g0 + chunk);
    const ulong xb    = (ulong)tok_off * (ulong)(K >> 2);
    const __global uint * wq = W_f16 + (ulong)tile * (ulong)K8 * 64UL;

    float acc = 0.0f;
    __attribute__((opencl_unroll_hint(1)))
    for (int g = g0; g < g1; ++g) {
        const uint4  w    = intel_sub_group_block_read4(wq + (ulong)g * 64UL);
        const float4 xa   = X[xb + (ulong)g * 2UL + 0UL];
        const float4 xb_v = X[xb + (ulong)g * 2UL + 1UL];
        const float2 w0 = convert_float2(as_half2(w.x)), w1 = convert_float2(as_half2(w.y));
        const float2 w2 = convert_float2(as_half2(w.z)), w3 = convert_float2(as_half2(w.w));
        acc = fma(w0.x, xa.x, acc); acc = fma(w0.y, xa.y, acc);
        acc = fma(w1.x, xa.z, acc); acc = fma(w1.y, xa.w, acc);
        acc = fma(w2.x, xb_v.x, acc); acc = fma(w2.y, xb_v.y, acc);
        acc = fma(w3.x, xb_v.z, acc); acc = fma(w3.y, xb_v.w, acc);
    }
    if (row < M) Y_part[((ulong)sk * (ulong)N_tot + (ulong)tok_off) * (ulong)M + (ulong)row] = acc;
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_matvec_f16_s16_sk_nt4(
        const __global uint   * restrict W_f16,
        const __global float4 * restrict X,
        __global float        * restrict Y_part,
        int M,
        int K,
        int N_tot,
        int tok_off,
        int nt,
        int SK) {
    const int tile = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    if (tile * 16 >= M) return;
    const int lane = (int)get_sub_group_local_id();
    const int row  = tile * 16 + lane;
    const int sk   = (int)get_group_id(1);

    const int   K8    = K >> 3;
    const int   chunk = (K8 + SK - 1) / SK;
    const int   g0    = sk * chunk;
    const int   g1    = min(K8, g0 + chunk);
    const ulong K4    = (ulong)(K >> 2);
    const __global uint * wq = W_f16 + (ulong)tile * (ulong)K8 * 64UL;

    const int t0 = tok_off;
    const int t1 = (nt > 1) ? (tok_off + 1) : tok_off;
    const int t2 = (nt > 2) ? (tok_off + 2) : tok_off;
    const int t3 = (nt > 3) ? (tok_off + 3) : tok_off;

    float4 acc = (float4)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (int g = g0; g < g1; ++g) {
        const uint4 w = intel_sub_group_block_read4(wq + (ulong)g * 64UL);
        const ulong xo = (ulong)g * 2UL;
        {
            const float2 w0 = convert_float2(as_half2(w.x)), w1 = convert_float2(as_half2(w.y));
            #define _FSK4A(TT, C) { const float4 xa=X[(ulong)(TT)*K4+xo]; float d=acc.C; d=fma(w0.x,xa.x,d); d=fma(w0.y,xa.y,d); d=fma(w1.x,xa.z,d); d=fma(w1.y,xa.w,d); acc.C=d; }
            _FSK4A(t0,s0) _FSK4A(t1,s1) _FSK4A(t2,s2) _FSK4A(t3,s3)
            #undef _FSK4A
        }
        {
            const float2 w2 = convert_float2(as_half2(w.z)), w3 = convert_float2(as_half2(w.w));
            #define _FSK4B(TT, C) { const float4 xb=X[(ulong)(TT)*K4+xo+1UL]; float d=acc.C; d=fma(w2.x,xb.x,d); d=fma(w2.y,xb.y,d); d=fma(w3.x,xb.z,d); d=fma(w3.y,xb.w,d); acc.C=d; }
            _FSK4B(t0,s0) _FSK4B(t1,s1) _FSK4B(t2,s2) _FSK4B(t3,s3)
            #undef _FSK4B
        }
    }
    const ulong yb = (ulong)sk * (ulong)N_tot * (ulong)M;
    if (row < M) {
        Y_part[yb+(ulong)(tok_off+0)*(ulong)M+row]=acc.s0;
        if (nt>1) Y_part[yb+(ulong)(tok_off+1)*(ulong)M+row]=acc.s1;
        if (nt>2) Y_part[yb+(ulong)(tok_off+2)*(ulong)M+row]=acc.s2;
        if (nt>3) Y_part[yb+(ulong)(tok_off+3)*(ulong)M+row]=acc.s3;
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_matvec_f16_s16_sk_nt8(
        const __global uint   * restrict W_f16,
        const __global float4 * restrict X,
        __global float        * restrict Y_part,
        int M,
        int K,
        int N_tot,
        int tok_off,
        int nt,
        int SK) {
    const int tile = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    if (tile * 16 >= M) return;
    const int lane = (int)get_sub_group_local_id();
    const int row  = tile * 16 + lane;
    const int sk   = (int)get_group_id(1);

    const int   K8    = K >> 3;
    const int   chunk = (K8 + SK - 1) / SK;
    const int   g0    = sk * chunk;
    const int   g1    = min(K8, g0 + chunk);
    const ulong K4    = (ulong)(K >> 2);
    const __global uint * wq = W_f16 + (ulong)tile * (ulong)K8 * 64UL;

    const int t0 = tok_off;
    const int t1 = (nt > 1) ? (tok_off + 1) : tok_off;
    const int t2 = (nt > 2) ? (tok_off + 2) : tok_off;
    const int t3 = (nt > 3) ? (tok_off + 3) : tok_off;
    const int t4 = (nt > 4) ? (tok_off + 4) : tok_off;
    const int t5 = (nt > 5) ? (tok_off + 5) : tok_off;
    const int t6 = (nt > 6) ? (tok_off + 6) : tok_off;
    const int t7 = (nt > 7) ? (tok_off + 7) : tok_off;

    float8 acc = (float8)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (int g = g0; g < g1; ++g) {
        const uint4 w = intel_sub_group_block_read4(wq + (ulong)g * 64UL);
        const ulong xo = (ulong)g * 2UL;
        {
            const float2 w0 = convert_float2(as_half2(w.x)), w1 = convert_float2(as_half2(w.y));
            #define _FSK8A(TT, C) { const float4 xa=X[(ulong)(TT)*K4+xo]; float d=acc.C; d=fma(w0.x,xa.x,d); d=fma(w0.y,xa.y,d); d=fma(w1.x,xa.z,d); d=fma(w1.y,xa.w,d); acc.C=d; }
            _FSK8A(t0,s0) _FSK8A(t1,s1) _FSK8A(t2,s2) _FSK8A(t3,s3) _FSK8A(t4,s4) _FSK8A(t5,s5) _FSK8A(t6,s6) _FSK8A(t7,s7)
            #undef _FSK8A
        }
        {
            const float2 w2 = convert_float2(as_half2(w.z)), w3 = convert_float2(as_half2(w.w));
            #define _FSK8B(TT, C) { const float4 xb=X[(ulong)(TT)*K4+xo+1UL]; float d=acc.C; d=fma(w2.x,xb.x,d); d=fma(w2.y,xb.y,d); d=fma(w3.x,xb.z,d); d=fma(w3.y,xb.w,d); acc.C=d; }
            _FSK8B(t0,s0) _FSK8B(t1,s1) _FSK8B(t2,s2) _FSK8B(t3,s3) _FSK8B(t4,s4) _FSK8B(t5,s5) _FSK8B(t6,s6) _FSK8B(t7,s7)
            #undef _FSK8B
        }
    }
    const ulong yb = (ulong)sk * (ulong)N_tot * (ulong)M;
    if (row < M) {
        Y_part[yb+(ulong)(tok_off+0)*(ulong)M+row]=acc.s0;
        if (nt>1) Y_part[yb+(ulong)(tok_off+1)*(ulong)M+row]=acc.s1;
        if (nt>2) Y_part[yb+(ulong)(tok_off+2)*(ulong)M+row]=acc.s2;
        if (nt>3) Y_part[yb+(ulong)(tok_off+3)*(ulong)M+row]=acc.s3;
        if (nt>4) Y_part[yb+(ulong)(tok_off+4)*(ulong)M+row]=acc.s4;
        if (nt>5) Y_part[yb+(ulong)(tok_off+5)*(ulong)M+row]=acc.s5;
        if (nt>6) Y_part[yb+(ulong)(tok_off+6)*(ulong)M+row]=acc.s6;
        if (nt>7) Y_part[yb+(ulong)(tok_off+7)*(ulong)M+row]=acc.s7;
    }
}
