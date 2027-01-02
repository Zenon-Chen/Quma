// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-XeLP -- Hyper-Connections, PLE (L=1), SharedExp, Quant, Argmax & Tap OpenCL C 3.0 Kernels
// Target: Intel UHD Graphics 770 (Gen12.2 Xe-LP, Fixed 128-GRF ONLY, 0 B spill, NO XMX!)
//
// Key Gen12.2 Xe-LP Upgrades over Xe2:
//   - Zero-qsum plain `float X_sc` across ALL quantizers (matches 0xF0F0F0F0u W4A8, LM4, W8A8!)
//   - `hc_up_pre_gated_*` rewritten to 8-lane SoA SIMD8 non-sat DP4A (2x M-tiled per stream -> 64 thr/WG!)
//   - ALL former SIMD32 kernels (`ple_gate_norm`, `shexp_gate_add_hc_post`, `shexp_moe_gate_hc_post`,
//     `argmax_vocab`) converted to SIMD16 -> guaranteed 0 B spill under 32B-GRF!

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
static inline __attribute__((unused)) float xelp_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
static inline __attribute__((unused)) int xelp_dp4a(uint a, uint b, int acc) { return acc + dot_4x8packed_ss_int(a, b); }
static inline __attribute__((unused)) float xelp_sg16_sum(float x) {
    x += intel_sub_group_shuffle_xor(x, 8u); x += intel_sub_group_shuffle_xor(x, 4u);
    x += intel_sub_group_shuffle_xor(x, 2u); x += intel_sub_group_shuffle_xor(x, 1u); return x;
}
static inline __attribute__((unused)) float xelp_sg16_max(float x) {
    x = fmax(x, intel_sub_group_shuffle_xor(x, 8u)); x = fmax(x, intel_sub_group_shuffle_xor(x, 4u));
    x = fmax(x, intel_sub_group_shuffle_xor(x, 2u)); x = fmax(x, intel_sub_group_shuffle_xor(x, 1u)); return x;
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

// ============================================================================
// 1. Standalone Unified Zero-qsum Sequential X_q8 + X_sc Quantizer (G=32, 0 SLM!)
//    Groups: ((K/32 + 15) / 16, N, 1), Local: (256, 1, 1) [16 x SIMD16]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xelp_quant_x_i8_g32(
        const __global float * restrict X,
        __global ushort      * restrict X_q8,
        __global float       * restrict X_sc,
        int K,
        int sc_t_stride) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int g    = (int)get_group_id(0) * 16 + sg;
    const int K_g  = K >> 5;
    if (g >= K_g) return;
    const int   tok  = (int)get_group_id(1);
    const ulong base = (ulong)tok * (ulong)K + (ulong)g * 32UL + (ulong)(lane * 2);
    xelp_sg16_quant_g32_opt(X[base], X[base + 1UL], X_q8, X_sc, tok, g, K_g, sc_t_stride, lane);
}

// ============================================================================
// 2. Hyper-Connection Init: broadcast embd[N, 2048] -> res_hc[N, 4, 2048]
//    Groups: (8, N, 1), Local: (256, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xelp_hc_init(
        const __global float * restrict embd,
        __global float       * restrict res_hc,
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
// 3. Fused HC Grouped RMSNorm (4 x 2048) + HC_INJECT [4, 8192] FP16 Dot + Zero-qsum G32 Quant
//    Groups: (4, N, 1), Local: (256, 1, 1) [16 x SIMD16; 320 B SLM]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xelp_hc_norm_quant_g32(
        const __global float * restrict res_hc,
        const __global float * restrict w_norm,
        const __global half  * restrict w_inj,
        __global float       * restrict xn,
        __global float       * restrict inj_part,
        __global ushort      * restrict X_q8,
        __global float       * restrict X_sc,
        float eps,
        int sc_t_stride) {
    const int c    = (int)get_group_id(0);
    const int tok  = (int)get_group_id(1);
    const int tid  = (int)get_local_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();

    __local float s_wsum[16];
    __local float s_inj[4][16];

    const __global float * src = res_hc + ((ulong)tok * 4UL + (ulong)c) * 2048UL;
    const __global float * wn  = w_norm + (ulong)c * 2048UL;
    __global float       * dst = xn     + ((ulong)tok * 4UL + (ulong)c) * 2048UL;

    const int lg0 = sg * 4 + 0, lg1 = sg * 4 + 1, lg2 = sg * 4 + 2, lg3 = sg * 4 + 3;
    const int p0 = lg0 * 32 + lane * 2, p1 = lg1 * 32 + lane * 2;
    const int p2 = lg2 * 32 + lane * 2, p3 = lg3 * 32 + lane * 2;

    const float v0a = src[p0], v0b = src[p0 + 1], v1a = src[p1], v1b = src[p1 + 1];
    const float v2a = src[p2], v2b = src[p2 + 1], v3a = src[p3], v3b = src[p3 + 1];

    float ss = (v0a*v0a + v0b*v0b) + (v1a*v1a + v1b*v1b) + (v2a*v2a + v2b*v2b) + (v3a*v3a + v3b*v3b);
    ss = xelp_sg16_sum(ss);
    if (lane == 0) s_wsum[sg] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 16; ++w) tot += s_wsum[w];
        s_wsum[0] = rsqrt(tot * (1.0f / 2048.0f) + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = s_wsum[0];

    const float n0a = v0a * inv * wn[p0], n0b = v0b * inv * wn[p0 + 1];
    const float n1a = v1a * inv * wn[p1], n1b = v1b * inv * wn[p1 + 1];
    const float n2a = v2a * inv * wn[p2], n2b = v2b * inv * wn[p2 + 1];
    const float n3a = v3a * inv * wn[p3], n3b = v3b * inv * wn[p3 + 1];

    dst[p0] = n0a; dst[p0 + 1] = n0b; dst[p1] = n1a; dst[p1 + 1] = n1b;
    dst[p2] = n2a; dst[p2 + 1] = n2b; dst[p3] = n3a; dst[p3 + 1] = n3b;

    const int g_off = c * 64;
    xelp_sg16_quant_g32_opt(n0a, n0b, X_q8, X_sc, tok, g_off + lg0, 256, sc_t_stride, lane);
    xelp_sg16_quant_g32_opt(n1a, n1b, X_q8, X_sc, tok, g_off + lg1, 256, sc_t_stride, lane);
    xelp_sg16_quant_g32_opt(n2a, n2b, X_q8, X_sc, tok, g_off + lg2, 256, sc_t_stride, lane);
    xelp_sg16_quant_g32_opt(n3a, n3b, X_q8, X_sc, tok, g_off + lg3, 256, sc_t_stride, lane);

    if (w_inj != 0) {
        const ulong cb  = (ulong)c * 2048UL;
        const ulong wi0 = cb + (ulong)p0, wi1 = cb + (ulong)p1;
        const ulong wi2 = cb + (ulong)p2, wi3 = cb + (ulong)p3;
        float i0 = 0.0f, i1 = 0.0f, i2 = 0.0f, i3 = 0.0f;
        #define _INJA(ROW, ACC) \
            ACC += n0a*convert_float(w_inj[(ROW)*8192UL+wi0]) + n0b*convert_float(w_inj[(ROW)*8192UL+wi0+1UL]) \
                 + n1a*convert_float(w_inj[(ROW)*8192UL+wi1]) + n1b*convert_float(w_inj[(ROW)*8192UL+wi1+1UL]) \
                 + n2a*convert_float(w_inj[(ROW)*8192UL+wi2]) + n2b*convert_float(w_inj[(ROW)*8192UL+wi2+1UL]) \
                 + n3a*convert_float(w_inj[(ROW)*8192UL+wi3]) + n3b*convert_float(w_inj[(ROW)*8192UL+wi3+1UL]);
        _INJA(0UL, i0) _INJA(1UL, i1) _INJA(2UL, i2) _INJA(3UL, i3)
        #undef _INJA
        i0 = xelp_sg16_sum(i0); i1 = xelp_sg16_sum(i1); i2 = xelp_sg16_sum(i2); i3 = xelp_sg16_sum(i3);
        if (lane == 0) { s_inj[0][sg]=i0; s_inj[1][sg]=i1; s_inj[2][sg]=i2; s_inj[3][sg]=i3; }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tid < 4) {
            float tot = 0.0f;
            for (int w = 0; w < 16; ++w) tot += s_inj[tid][w];
            inj_part[((ulong)tok * 4UL + (ulong)c) * 4UL + (ulong)tid] = tot;
        }
    }
}

// ============================================================================
// 4. Fused Split-K Reduce for hc_down [SK, N, 256] + 0.25*SiLU + Zero-qsum G32 Quant
//    Groups: (1, N, 1), Local: (128, 1, 1) [8 x SIMD16, 0 SLM]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void xelp_hc_lo_reduce_silu_quant_g32(
        const __global float * restrict Y_part,
        const __global float * restrict inj_part,
        __global float       * restrict hc_inj,
        __global ushort      * restrict X_q8,
        __global float       * restrict X_sc,
        int N,
        int SK,
        int sc_t_stride) {
    const int tok  = (int)get_group_id(1);
    const int tid  = (int)get_local_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();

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
    xelp_sg16_quant_g32_opt(xelp_silu(sum0 * 0.25f), xelp_silu(sum1 * 0.25f),
                            X_q8, X_sc, tok, sg, 8, sc_t_stride, lane);
}

// ============================================================================
// 5A / 5B / 5C. Fused 4-Stream-Parallel HC_UP [8192, 256] Signed-Shifted DP4A
//               + Sigmoid Gate + 4-Stream Mean -> mixed [N, 2048]
//    8-lane SoA W_qs [1024][8][4][8] u32, W_sc [1024][8][8] half
//    Groups: (128, 1, 1), Local: (64, 1, 1) [8 x SIMD8 = 4 streams x 2 d-tiles (16 cols/WG)!]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_hc_up_pre_gated_nt1(
        const __global uint  * restrict W_qs,
        const __global half  * restrict W_sc,
        const __global uint4 * restrict X_q8,
        const __global float * restrict X_sc,
        const __global float * restrict xn,
        __global float       * restrict mixed,
        int tok_off) {
    __local float s_part[3][16]; // 192 B SLM

    const int sg      = (int)get_sub_group_id();        // 0..7
    const int lane    = (int)get_sub_group_local_id();  // 0..7
    const int st      = sg >> 1;                        // 0..3 (4 streams)
    const int dt      = sg & 1;                         // 0..1 (2 x 8-col tiles = 16 cols/WG)
    const int d_loc   = dt * 8 + lane;                  // 0..15
    const int d       = (int)get_group_id(0) * 16 + d_loc; // 0..2047
    const int tile    = st * 256 + (int)get_group_id(0) * 2 + dt; // 0..1023

    const __global uint * wq = W_qs + (ulong)tile * 8UL * 32UL;
    const __global half * ws = W_sc + (ulong)tile * 8UL * 8UL + (ulong)lane;
    const ulong xb = (ulong)tok_off * 16UL;
    const ulong sb = (ulong)tok_off * 8UL;

    float gate_v = 0.0f;
    __attribute__((opencl_unroll_hint(1)))
    for (uint g = 0u; g < 8u; ++g) {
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
        gate_v = fma(dw * X_sc[sb + (ulong)g], (float)id, gate_v);
    }

    const float prod = xn[(ulong)tok_off * 8192UL + (ulong)st * 2048UL + (ulong)d] * xelp_sigmoid(gate_v);
    if (st > 0) s_part[st - 1][d_loc] = prod;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (st == 0) {
        mixed[(ulong)tok_off * 2048UL + (ulong)d] =
            (prod + s_part[0][d_loc] + s_part[1][d_loc] + s_part[2][d_loc]) * 0.25f;
    }
}

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_hc_up_pre_gated_nt4(
        const __global uint  * restrict W_qs,
        const __global half  * restrict W_sc,
        const __global uint4 * restrict X_q8,
        const __global float * restrict X_sc,
        const __global float * restrict xn,
        __global float       * restrict mixed,
        int tok_off,
        int nt) {
    __local float s_part[3][4][16]; // 768 B SLM

    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int st    = sg >> 1;
    const int dt    = sg & 1;
    const int d_loc = dt * 8 + lane;
    const int d     = (int)get_group_id(0) * 16 + d_loc;
    const int tile  = st * 256 + (int)get_group_id(0) * 2 + dt;

    const __global uint * wq = W_qs + (ulong)tile * 8UL * 32UL;
    const __global half * ws = W_sc + (ulong)tile * 8UL * 8UL + (ulong)lane;

    const int t0 = tok_off;
    const int t1 = (nt > 1) ? (tok_off + 1) : tok_off;
    const int t2 = (nt > 2) ? (tok_off + 2) : tok_off;
    const int t3 = (nt > 3) ? (tok_off + 3) : tok_off;

    float4 gate_v = (float4)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (uint g = 0u; g < 8u; ++g) {
        const uint4 w  = intel_sub_group_block_read4(wq + (ulong)g * 32UL);
        const float dw = convert_float(ws[(ulong)g * 8UL]) * 0.0625f;
        int4 id = (int4)(0);
        {
            const uint b0 =  w.x       & 0xF0F0F0F0u, b1 = (w.x << 4) & 0xF0F0F0F0u;
            const uint b2 =  w.y       & 0xF0F0F0F0u, b3 = (w.y << 4) & 0xF0F0F0F0u;
            const ulong xo = (ulong)g * 2UL;
            #define _HC4A(TT, C) { const uint4 xv=X_q8[(ulong)(TT)*16UL+xo]; id.C=xelp_dp4a(b0,xv.x,id.C); id.C=xelp_dp4a(b1,xv.y,id.C); id.C=xelp_dp4a(b2,xv.z,id.C); id.C=xelp_dp4a(b3,xv.w,id.C); }
            _HC4A(t0,s0)
            if (nt > 1) { _HC4A(t1,s1) }
            if (nt > 2) { _HC4A(t2,s2) }
            if (nt > 3) { _HC4A(t3,s3) }
            #undef _HC4A
        }
        {
            const uint b0 =  w.z       & 0xF0F0F0F0u, b1 = (w.z << 4) & 0xF0F0F0F0u;
            const uint b2 =  w.w       & 0xF0F0F0F0u, b3 = (w.w << 4) & 0xF0F0F0F0u;
            const ulong xo = (ulong)g * 2UL + 1UL;
            #define _HC4B(TT, C) { const uint4 xv=X_q8[(ulong)(TT)*16UL+xo]; id.C=xelp_dp4a(b0,xv.x,id.C); id.C=xelp_dp4a(b1,xv.y,id.C); id.C=xelp_dp4a(b2,xv.z,id.C); id.C=xelp_dp4a(b3,xv.w,id.C); }
            _HC4B(t0,s0)
            if (nt > 1) { _HC4B(t1,s1) }
            if (nt > 2) { _HC4B(t2,s2) }
            if (nt > 3) { _HC4B(t3,s3) }
            #undef _HC4B
        }
        gate_v.s0 = fma(dw * X_sc[(ulong)t0*8UL+g], (float)id.s0, gate_v.s0);
        if (nt > 1) gate_v.s1 = fma(dw * X_sc[(ulong)t1*8UL+g], (float)id.s1, gate_v.s1);
        if (nt > 2) gate_v.s2 = fma(dw * X_sc[(ulong)t2*8UL+g], (float)id.s2, gate_v.s2);
        if (nt > 3) gate_v.s3 = fma(dw * X_sc[(ulong)t3*8UL+g], (float)id.s3, gate_v.s3);
    }

    const ulong xo = (ulong)st * 2048UL + (ulong)d;
    const float p0 = (0 < nt) ? (xn[(ulong)(tok_off+0)*8192UL+xo] * xelp_sigmoid(gate_v.s0)) : 0.0f;
    const float p1 = (1 < nt) ? (xn[(ulong)(tok_off+1)*8192UL+xo] * xelp_sigmoid(gate_v.s1)) : 0.0f;
    const float p2 = (2 < nt) ? (xn[(ulong)(tok_off+2)*8192UL+xo] * xelp_sigmoid(gate_v.s2)) : 0.0f;
    const float p3 = (3 < nt) ? (xn[(ulong)(tok_off+3)*8192UL+xo] * xelp_sigmoid(gate_v.s3)) : 0.0f;

    if (st > 0) {
        s_part[st-1][0][d_loc]=p0;
        if (nt > 1) s_part[st-1][1][d_loc]=p1;
        if (nt > 2) s_part[st-1][2][d_loc]=p2;
        if (nt > 3) s_part[st-1][3][d_loc]=p3;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (st == 0) {
        if (0<nt) mixed[(ulong)(tok_off+0)*2048UL+d]=(p0+s_part[0][0][d_loc]+s_part[1][0][d_loc]+s_part[2][0][d_loc])*0.25f;
        if (1<nt) mixed[(ulong)(tok_off+1)*2048UL+d]=(p1+s_part[0][1][d_loc]+s_part[1][1][d_loc]+s_part[2][1][d_loc])*0.25f;
        if (2<nt) mixed[(ulong)(tok_off+2)*2048UL+d]=(p2+s_part[0][2][d_loc]+s_part[1][2][d_loc]+s_part[2][2][d_loc])*0.25f;
        if (3<nt) mixed[(ulong)(tok_off+3)*2048UL+d]=(p3+s_part[0][3][d_loc]+s_part[1][3][d_loc]+s_part[2][3][d_loc])*0.25f;
    }
}

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_hc_up_pre_gated_nt8(
        const __global uint  * restrict W_qs,
        const __global half  * restrict W_sc,
        const __global uint4 * restrict X_q8,
        const __global float * restrict X_sc,
        const __global float * restrict xn,
        __global float       * restrict mixed,
        int tok_off,
        int nt) {
    __local float s_part[3][8][16]; // 1536 B SLM

    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int st    = sg >> 1;
    const int dt    = sg & 1;
    const int d_loc = dt * 8 + lane;
    const int d     = (int)get_group_id(0) * 16 + d_loc;
    const int tile  = st * 256 + (int)get_group_id(0) * 2 + dt;

    const __global uint * wq = W_qs + (ulong)tile * 8UL * 32UL;
    const __global half * ws = W_sc + (ulong)tile * 8UL * 8UL + (ulong)lane;

    const int t0 = tok_off;
    const int t1 = (nt > 1) ? (tok_off + 1) : tok_off;
    const int t2 = (nt > 2) ? (tok_off + 2) : tok_off;
    const int t3 = (nt > 3) ? (tok_off + 3) : tok_off;
    const int t4 = (nt > 4) ? (tok_off + 4) : tok_off;
    const int t5 = (nt > 5) ? (tok_off + 5) : tok_off;
    const int t6 = (nt > 6) ? (tok_off + 6) : tok_off;
    const int t7 = (nt > 7) ? (tok_off + 7) : tok_off;

    float8 gate_v = (float8)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (uint g = 0u; g < 8u; ++g) {
        const uint4 w  = intel_sub_group_block_read4(wq + (ulong)g * 32UL);
        const float dw = convert_float(ws[(ulong)g * 8UL]) * 0.0625f;
        int8 id = (int8)(0);
        {
            const uint b0 =  w.x       & 0xF0F0F0F0u, b1 = (w.x << 4) & 0xF0F0F0F0u;
            const uint b2 =  w.y       & 0xF0F0F0F0u, b3 = (w.y << 4) & 0xF0F0F0F0u;
            const ulong xo = (ulong)g * 2UL;
            #define _HC8A(TT, C) { const uint4 xv=X_q8[(ulong)(TT)*16UL+xo]; id.C=xelp_dp4a(b0,xv.x,id.C); id.C=xelp_dp4a(b1,xv.y,id.C); id.C=xelp_dp4a(b2,xv.z,id.C); id.C=xelp_dp4a(b3,xv.w,id.C); }
            _HC8A(t0,s0) _HC8A(t1,s1) _HC8A(t2,s2) _HC8A(t3,s3)
            _HC8A(t4,s4) _HC8A(t5,s5) _HC8A(t6,s6) _HC8A(t7,s7)
            #undef _HC8A
        }
        {
            const uint b0 =  w.z       & 0xF0F0F0F0u, b1 = (w.z << 4) & 0xF0F0F0F0u;
            const uint b2 =  w.w       & 0xF0F0F0F0u, b3 = (w.w << 4) & 0xF0F0F0F0u;
            const ulong xo = (ulong)g * 2UL + 1UL;
            #define _HC8B(TT, C) { const uint4 xv=X_q8[(ulong)(TT)*16UL+xo]; id.C=xelp_dp4a(b0,xv.x,id.C); id.C=xelp_dp4a(b1,xv.y,id.C); id.C=xelp_dp4a(b2,xv.z,id.C); id.C=xelp_dp4a(b3,xv.w,id.C); }
            _HC8B(t0,s0) _HC8B(t1,s1) _HC8B(t2,s2) _HC8B(t3,s3)
            _HC8B(t4,s4) _HC8B(t5,s5) _HC8B(t6,s6) _HC8B(t7,s7)
            #undef _HC8B
        }
        gate_v.s0=fma(dw*X_sc[(ulong)t0*8UL+g],(float)id.s0,gate_v.s0); gate_v.s1=fma(dw*X_sc[(ulong)t1*8UL+g],(float)id.s1,gate_v.s1);
        gate_v.s2=fma(dw*X_sc[(ulong)t2*8UL+g],(float)id.s2,gate_v.s2); gate_v.s3=fma(dw*X_sc[(ulong)t3*8UL+g],(float)id.s3,gate_v.s3);
        gate_v.s4=fma(dw*X_sc[(ulong)t4*8UL+g],(float)id.s4,gate_v.s4); gate_v.s5=fma(dw*X_sc[(ulong)t5*8UL+g],(float)id.s5,gate_v.s5);
        gate_v.s6=fma(dw*X_sc[(ulong)t6*8UL+g],(float)id.s6,gate_v.s6); gate_v.s7=fma(dw*X_sc[(ulong)t7*8UL+g],(float)id.s7,gate_v.s7);
    }

    const ulong xo = (ulong)st * 2048UL + (ulong)d;
    const float p0=(0<nt)?(xn[(ulong)(tok_off+0)*8192UL+xo]*xelp_sigmoid(gate_v.s0)):0.0f;
    const float p1=(1<nt)?(xn[(ulong)(tok_off+1)*8192UL+xo]*xelp_sigmoid(gate_v.s1)):0.0f;
    const float p2=(2<nt)?(xn[(ulong)(tok_off+2)*8192UL+xo]*xelp_sigmoid(gate_v.s2)):0.0f;
    const float p3=(3<nt)?(xn[(ulong)(tok_off+3)*8192UL+xo]*xelp_sigmoid(gate_v.s3)):0.0f;
    const float p4=(4<nt)?(xn[(ulong)(tok_off+4)*8192UL+xo]*xelp_sigmoid(gate_v.s4)):0.0f;
    const float p5=(5<nt)?(xn[(ulong)(tok_off+5)*8192UL+xo]*xelp_sigmoid(gate_v.s5)):0.0f;
    const float p6=(6<nt)?(xn[(ulong)(tok_off+6)*8192UL+xo]*xelp_sigmoid(gate_v.s6)):0.0f;
    const float p7=(7<nt)?(xn[(ulong)(tok_off+7)*8192UL+xo]*xelp_sigmoid(gate_v.s7)):0.0f;

    if (st > 0) {
        s_part[st-1][0][d_loc]=p0; s_part[st-1][1][d_loc]=p1; s_part[st-1][2][d_loc]=p2; s_part[st-1][3][d_loc]=p3;
        s_part[st-1][4][d_loc]=p4; s_part[st-1][5][d_loc]=p5; s_part[st-1][6][d_loc]=p6; s_part[st-1][7][d_loc]=p7;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (st == 0) {
        if (0<nt) mixed[(ulong)(tok_off+0)*2048UL+d]=(p0+s_part[0][0][d_loc]+s_part[1][0][d_loc]+s_part[2][0][d_loc])*0.25f;
        if (1<nt) mixed[(ulong)(tok_off+1)*2048UL+d]=(p1+s_part[0][1][d_loc]+s_part[1][1][d_loc]+s_part[2][1][d_loc])*0.25f;
        if (2<nt) mixed[(ulong)(tok_off+2)*2048UL+d]=(p2+s_part[0][2][d_loc]+s_part[1][2][d_loc]+s_part[2][2][d_loc])*0.25f;
        if (3<nt) mixed[(ulong)(tok_off+3)*2048UL+d]=(p3+s_part[0][3][d_loc]+s_part[1][3][d_loc]+s_part[2][3][d_loc])*0.25f;
        if (4<nt) mixed[(ulong)(tok_off+4)*2048UL+d]=(p4+s_part[0][4][d_loc]+s_part[1][4][d_loc]+s_part[2][4][d_loc])*0.25f;
        if (5<nt) mixed[(ulong)(tok_off+5)*2048UL+d]=(p5+s_part[0][5][d_loc]+s_part[1][5][d_loc]+s_part[2][5][d_loc])*0.25f;
        if (6<nt) mixed[(ulong)(tok_off+6)*2048UL+d]=(p6+s_part[0][6][d_loc]+s_part[1][6][d_loc]+s_part[2][6][d_loc])*0.25f;
        if (7<nt) mixed[(ulong)(tok_off+7)*2048UL+d]=(p7+s_part[0][7][d_loc]+s_part[1][7][d_loc]+s_part[2][7][d_loc])*0.25f;
    }
}

// Prefill HC_UP [8192, 256] reading transposed X_sc_T [8][N_chunk] in 8-token slices!
// Groups: (128, (N_chunk+7)/8, 1), Local: (64, 1, 1) [8 x SIMD8]
__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_hc_up_pre_gated_pf8(
        const __global uint  * restrict W_qs,
        const __global half  * restrict W_sc,
        const __global uint4 * restrict X_q8,
        const __global float * restrict X_sc_T,
        const __global float * restrict xn,
        __global float       * restrict mixed,
        int N_chunk) {
    __local float s_part[3][8][16];

    const int sg      = (int)get_sub_group_id();
    const int lane    = (int)get_sub_group_local_id();
    const int st      = sg >> 1;
    const int dt      = sg & 1;
    const int d_loc   = dt * 8 + lane;
    const int d       = (int)get_group_id(0) * 16 + d_loc;
    const int tok_off = (int)get_group_id(1) * 8;
    const int nt      = min(8, N_chunk - tok_off);
    if (nt <= 0) return;

    const int tile = st * 256 + (int)get_group_id(0) * 2 + dt;
    const __global uint * wq = W_qs + (ulong)tile * 8UL * 32UL;
    const __global half * ws = W_sc + (ulong)tile * 8UL * 8UL + (ulong)lane;

    const int t0 = tok_off;
    const int t1 = (nt > 1) ? (tok_off + 1) : tok_off;
    const int t2 = (nt > 2) ? (tok_off + 2) : tok_off;
    const int t3 = (nt > 3) ? (tok_off + 3) : tok_off;
    const int t4 = (nt > 4) ? (tok_off + 4) : tok_off;
    const int t5 = (nt > 5) ? (tok_off + 5) : tok_off;
    const int t6 = (nt > 6) ? (tok_off + 6) : tok_off;
    const int t7 = (nt > 7) ? (tok_off + 7) : tok_off;

    float8 gate_v = (float8)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (uint g = 0u; g < 8u; ++g) {
        const uint4 w  = intel_sub_group_block_read4(wq + (ulong)g * 32UL);
        const float dw = convert_float(ws[(ulong)g * 8UL]) * 0.0625f;
        int8 id = (int8)(0);
        {
            const uint b0 =  w.x       & 0xF0F0F0F0u, b1 = (w.x << 4) & 0xF0F0F0F0u;
            const uint b2 =  w.y       & 0xF0F0F0F0u, b3 = (w.y << 4) & 0xF0F0F0F0u;
            const ulong xo = (ulong)g * 2UL;
            #define _HCPF8A(TT, C) { const uint4 xv=X_q8[(ulong)(TT)*16UL+xo]; id.C=xelp_dp4a(b0,xv.x,id.C); id.C=xelp_dp4a(b1,xv.y,id.C); id.C=xelp_dp4a(b2,xv.z,id.C); id.C=xelp_dp4a(b3,xv.w,id.C); }
            _HCPF8A(t0,s0) _HCPF8A(t1,s1) _HCPF8A(t2,s2) _HCPF8A(t3,s3)
            _HCPF8A(t4,s4) _HCPF8A(t5,s5) _HCPF8A(t6,s6) _HCPF8A(t7,s7)
            #undef _HCPF8A
        }
        {
            const uint b0 =  w.z       & 0xF0F0F0F0u, b1 = (w.z << 4) & 0xF0F0F0F0u;
            const uint b2 =  w.w       & 0xF0F0F0F0u, b3 = (w.w << 4) & 0xF0F0F0F0u;
            const ulong xo = (ulong)g * 2UL + 1UL;
            #define _HCPF8B(TT, C) { const uint4 xv=X_q8[(ulong)(TT)*16UL+xo]; id.C=xelp_dp4a(b0,xv.x,id.C); id.C=xelp_dp4a(b1,xv.y,id.C); id.C=xelp_dp4a(b2,xv.z,id.C); id.C=xelp_dp4a(b3,xv.w,id.C); }
            _HCPF8B(t0,s0) _HCPF8B(t1,s1) _HCPF8B(t2,s2) _HCPF8B(t3,s3)
            _HCPF8B(t4,s4) _HCPF8B(t5,s5) _HCPF8B(t6,s6) _HCPF8B(t7,s7)
            #undef _HCPF8B
        }
        const ulong sb = (ulong)g * (ulong)N_chunk;
        gate_v.s0=fma(dw*X_sc_T[sb+(ulong)t0],(float)id.s0,gate_v.s0); gate_v.s1=fma(dw*X_sc_T[sb+(ulong)t1],(float)id.s1,gate_v.s1);
        gate_v.s2=fma(dw*X_sc_T[sb+(ulong)t2],(float)id.s2,gate_v.s2); gate_v.s3=fma(dw*X_sc_T[sb+(ulong)t3],(float)id.s3,gate_v.s3);
        gate_v.s4=fma(dw*X_sc_T[sb+(ulong)t4],(float)id.s4,gate_v.s4); gate_v.s5=fma(dw*X_sc_T[sb+(ulong)t5],(float)id.s5,gate_v.s5);
        gate_v.s6=fma(dw*X_sc_T[sb+(ulong)t6],(float)id.s6,gate_v.s6); gate_v.s7=fma(dw*X_sc_T[sb+(ulong)t7],(float)id.s7,gate_v.s7);
    }

    const ulong xo = (ulong)st * 2048UL + (ulong)d;
    const float p0=(0<nt)?(xn[(ulong)(tok_off+0)*8192UL+xo]*xelp_sigmoid(gate_v.s0)):0.0f;
    const float p1=(1<nt)?(xn[(ulong)(tok_off+1)*8192UL+xo]*xelp_sigmoid(gate_v.s1)):0.0f;
    const float p2=(2<nt)?(xn[(ulong)(tok_off+2)*8192UL+xo]*xelp_sigmoid(gate_v.s2)):0.0f;
    const float p3=(3<nt)?(xn[(ulong)(tok_off+3)*8192UL+xo]*xelp_sigmoid(gate_v.s3)):0.0f;
    const float p4=(4<nt)?(xn[(ulong)(tok_off+4)*8192UL+xo]*xelp_sigmoid(gate_v.s4)):0.0f;
    const float p5=(5<nt)?(xn[(ulong)(tok_off+5)*8192UL+xo]*xelp_sigmoid(gate_v.s5)):0.0f;
    const float p6=(6<nt)?(xn[(ulong)(tok_off+6)*8192UL+xo]*xelp_sigmoid(gate_v.s6)):0.0f;
    const float p7=(7<nt)?(xn[(ulong)(tok_off+7)*8192UL+xo]*xelp_sigmoid(gate_v.s7)):0.0f;

    if (st > 0) {
        s_part[st-1][0][d_loc]=p0; s_part[st-1][1][d_loc]=p1; s_part[st-1][2][d_loc]=p2; s_part[st-1][3][d_loc]=p3;
        s_part[st-1][4][d_loc]=p4; s_part[st-1][5][d_loc]=p5; s_part[st-1][6][d_loc]=p6; s_part[st-1][7][d_loc]=p7;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (st == 0) {
        if (0<nt) mixed[(ulong)(tok_off+0)*2048UL+d]=(p0+s_part[0][0][d_loc]+s_part[1][0][d_loc]+s_part[2][0][d_loc])*0.25f;
        if (1<nt) mixed[(ulong)(tok_off+1)*2048UL+d]=(p1+s_part[0][1][d_loc]+s_part[1][1][d_loc]+s_part[2][1][d_loc])*0.25f;
        if (2<nt) mixed[(ulong)(tok_off+2)*2048UL+d]=(p2+s_part[0][2][d_loc]+s_part[1][2][d_loc]+s_part[2][2][d_loc])*0.25f;
        if (3<nt) mixed[(ulong)(tok_off+3)*2048UL+d]=(p3+s_part[0][3][d_loc]+s_part[1][3][d_loc]+s_part[2][3][d_loc])*0.25f;
        if (4<nt) mixed[(ulong)(tok_off+4)*2048UL+d]=(p4+s_part[0][4][d_loc]+s_part[1][4][d_loc]+s_part[2][4][d_loc])*0.25f;
        if (5<nt) mixed[(ulong)(tok_off+5)*2048UL+d]=(p5+s_part[0][5][d_loc]+s_part[1][5][d_loc]+s_part[2][5][d_loc])*0.25f;
        if (6<nt) mixed[(ulong)(tok_off+6)*2048UL+d]=(p6+s_part[0][6][d_loc]+s_part[1][6][d_loc]+s_part[2][6][d_loc])*0.25f;
        if (7<nt) mixed[(ulong)(tok_off+7)*2048UL+d]=(p7+s_part[0][7][d_loc]+s_part[1][7][d_loc]+s_part[2][7][d_loc])*0.25f;
    }
}

// ============================================================================
// 6. HC Post-Combine & Fused Split-K Reduce + HC Post-Combine
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xelp_hc_post_combine(
        __global float       * restrict res_hc,
        const __global float * restrict block_out,
        const __global float * restrict inject) {
    const int d   = (int)get_group_id(0) * 256 + (int)get_local_id(0);
    const int tok = (int)get_group_id(1);
    const float bo = block_out[(ulong)tok * 2048UL + (ulong)d];
    __global float       * rp = res_hc + (ulong)tok * 8192UL;
    const __global float * ip = inject + (ulong)tok * 4UL;
    rp[0UL * 2048UL + (ulong)d] = fma(bo, 2.0f * xelp_sigmoid(ip[0] * 0.25f), rp[0UL * 2048UL + (ulong)d]);
    rp[1UL * 2048UL + (ulong)d] = fma(bo, 2.0f * xelp_sigmoid(ip[1] * 0.25f), rp[1UL * 2048UL + (ulong)d]);
    rp[2UL * 2048UL + (ulong)d] = fma(bo, 2.0f * xelp_sigmoid(ip[2] * 0.25f), rp[2UL * 2048UL + (ulong)d]);
    rp[3UL * 2048UL + (ulong)d] = fma(bo, 2.0f * xelp_sigmoid(ip[3] * 0.25f), rp[3UL * 2048UL + (ulong)d]);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xelp_dense_sk_reduce_hc_post(
        const __global float * restrict Y_part,
        __global float       * restrict res_hc,
        const __global float * restrict inject,
        int N,
        int SK) {
    const int d   = (int)get_group_id(0) * 256 + (int)get_local_id(0);
    const int tok = (int)get_group_id(1);
    float bo = 0.0f;
    for (int sk = 0; sk < SK; ++sk) bo += Y_part[((ulong)sk * (ulong)N + (ulong)tok) * 2048UL + (ulong)d];
    __global float       * rp = res_hc + (ulong)tok * 8192UL;
    const __global float * ip = inject + (ulong)tok * 4UL;
    rp[0UL * 2048UL + (ulong)d] = fma(bo, 2.0f * xelp_sigmoid(ip[0] * 0.25f), rp[0UL * 2048UL + (ulong)d]);
    rp[1UL * 2048UL + (ulong)d] = fma(bo, 2.0f * xelp_sigmoid(ip[1] * 0.25f), rp[1UL * 2048UL + (ulong)d]);
    rp[2UL * 2048UL + (ulong)d] = fma(bo, 2.0f * xelp_sigmoid(ip[2] * 0.25f), rp[2UL * 2048UL + (ulong)d]);
    rp[3UL * 2048UL + (ulong)d] = fma(bo, 2.0f * xelp_sigmoid(ip[3] * 0.25f), rp[3UL * 2048UL + (ulong)d]);
}

// ============================================================================
// 7-10. PLE (Layer 1 ONLY!) Gate/Norm + Dilated Conv1D (dilation=3, hist=9) - SIMD16!
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xelp_ple_gate_norm(
        const __global float * restrict key_raw,
        const __global float * restrict value_raw,
        const __global float * restrict res_hc,
        const __global float * restrict w_nkey,
        const __global float * restrict w_nquery,
        const __global float * restrict w_nconv,
        __global float       * restrict gated_out,
        __global float       * restrict conv_in,
        float eps) {
    const int c    = (int)get_group_id(0);
    const int tok  = (int)get_group_id(1);
    const int tid  = (int)get_local_id(0);
    const int sg   = (int)get_sub_group_id();       // 0..15
    const int lane = (int)get_sub_group_local_id(); // 0..15

    __local float s_wk[16], s_wq[16], s_wd[16], s_wg[16];

    const __global float * kp  = key_raw   + ((ulong)tok * 4UL + (ulong)c) * 2048UL;
    const __global float * qp  = res_hc    + ((ulong)tok * 4UL + (ulong)c) * 2048UL;
    const __global float * vp  = value_raw + (ulong)tok * 2048UL;
    const __global float * wnk = w_nkey    + (ulong)c * 2048UL;
    const __global float * wnq = w_nquery  + (ulong)c * 2048UL;
    const __global float * wnc = w_nconv   + (ulong)c * 2048UL;

    float sk = 0.0f, sq = 0.0f;
    for (int i = tid; i < 2048; i += 256) { const float kv = kp[i], qv = qp[i]; sk += kv*kv; sq += qv*qv; }
    sk = xelp_sg16_sum(sk); sq = xelp_sg16_sum(sq);
    if (lane == 0) { s_wk[sg] = sk; s_wq[sg] = sq; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0) {
        float tk = 0.0f, tq = 0.0f;
        for (int w = 0; w < 16; ++w) { tk += s_wk[w]; tq += s_wq[w]; }
        s_wk[0] = rsqrt(tk * (1.0f / 2048.0f) + eps);
        s_wq[0] = rsqrt(tq * (1.0f / 2048.0f) + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_k = s_wk[0], inv_q = s_wq[0];

    float dot = 0.0f;
    for (int i = tid; i < 2048; i += 256) dot += (kp[i] * inv_k * wnk[i]) * (qp[i] * inv_q * wnq[i]);
    dot = xelp_sg16_sum(dot);
    if (lane == 0) s_wd[sg] = dot;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < 16; ++w) s += s_wd[w];
        s *= rsqrt(2048.0f);
        const float mag = sqrt(fmax(fabs(s), 1e-6f));
        const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        s_wd[0] = xelp_sigmoid(sgn * mag);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float gate = s_wd[0];

    float sg_sum = 0.0f;
    __global float * go = gated_out + ((ulong)tok * 4UL + (ulong)c) * 2048UL;
    for (int i = tid; i < 2048; i += 256) { const float g = vp[i] * gate; go[i] = g; sg_sum += g * g; }
    sg_sum = xelp_sg16_sum(sg_sum);
    if (lane == 0) s_wg[sg] = sg_sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0) {
        float t = 0.0f;
        for (int w = 0; w < 16; ++w) t += s_wg[w];
        s_wg[0] = rsqrt(t * (1.0f / 2048.0f) + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_g = s_wg[0];

    __global float * co = conv_in + ((ulong)tok * 4UL + (ulong)c) * 2048UL;
    for (int i = tid; i < 2048; i += 256) co[i] = go[i] * inv_g * wnc[i];
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xelp_ple_conv_add(
        __global float       * restrict res_hc,
        const __global float * restrict gated,
        const __global float * restrict conv_in,
        const __global float * restrict conv_w,
        __global float       * restrict conv_state,
        int N,
        int commit_state) {
    const int ch = (int)get_global_id(0);
    if (ch >= 8192) return;
    float h0=conv_state[0UL*8192UL+ch], h1=conv_state[1UL*8192UL+ch], h2=conv_state[2UL*8192UL+ch];
    float h3=conv_state[3UL*8192UL+ch], h4=conv_state[4UL*8192UL+ch], h5=conv_state[5UL*8192UL+ch];
    float h6=conv_state[6UL*8192UL+ch], h7=conv_state[7UL*8192UL+ch], h8=conv_state[8UL*8192UL+ch];
    const float w0=conv_w[(ulong)ch*4UL+0UL], w1=conv_w[(ulong)ch*4UL+1UL];
    const float w2=conv_w[(ulong)ch*4UL+2UL], w3=conv_w[(ulong)ch*4UL+3UL];
    __attribute__((opencl_unroll_hint(1)))
    for (int t = 0; t < N; ++t) {
        const float x_cur = conv_in[(ulong)t * 8192UL + (ulong)ch];
        const float y = fma(w3, x_cur, fma(w2, h6, fma(w1, h3, w0 * h0)));
        res_hc[(ulong)t * 8192UL + (ulong)ch] += gated[(ulong)t * 8192UL + (ulong)ch] + xelp_silu(y);
        h0=h1; h1=h2; h2=h3; h3=h4; h4=h5; h5=h6; h6=h7; h7=h8; h8=x_cur;
    }
    if (commit_state != 0) {
        conv_state[0UL*8192UL+ch]=h0; conv_state[1UL*8192UL+ch]=h1; conv_state[2UL*8192UL+ch]=h2;
        conv_state[3UL*8192UL+ch]=h3; conv_state[4UL*8192UL+ch]=h4; conv_state[5UL*8192UL+ch]=h5;
        conv_state[6UL*8192UL+ch]=h6; conv_state[7UL*8192UL+ch]=h7; conv_state[8UL*8192UL+ch]=h8;
    }
}

static inline float xelp_ple_select_tap(
        int s, int ch, const __global float * restrict conv_in,
        float h0, float h1, float h2, float h3, float h4, float h5, float h6, float h7, float h8) {
    if (s >= 0) return conv_in[(ulong)s * 8192UL + (ulong)ch];
    const int hi = 9 + s;
    float r = h0;
    if (hi==1) r=h1; else if (hi==2) r=h2; else if (hi==3) r=h3; else if (hi==4) r=h4;
    else if (hi==5) r=h5; else if (hi==6) r=h6; else if (hi==7) r=h7; else if (hi==8) r=h8;
    return r;
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xelp_ple_conv_add_tree(
        __global float              * restrict res_hc,
        const __global float        * restrict gated,
        const __global float        * restrict conv_in,
        const __global float        * restrict conv_w,
        const __global float        * restrict conv_state,
        const __global XeLpStepMeta * restrict meta,
        int N) {
    const int ch = (int)get_global_id(0);
    if (ch >= 8192) return;
    const float h0=conv_state[0UL*8192UL+ch], h1=conv_state[1UL*8192UL+ch], h2=conv_state[2UL*8192UL+ch];
    const float h3=conv_state[3UL*8192UL+ch], h4=conv_state[4UL*8192UL+ch], h5=conv_state[5UL*8192UL+ch];
    const float h6=conv_state[6UL*8192UL+ch], h7=conv_state[7UL*8192UL+ch], h8=conv_state[8UL*8192UL+ch];
    const float w0=conv_w[(ulong)ch*4UL+0UL], w1=conv_w[(ulong)ch*4UL+1UL];
    const float w2=conv_w[(ulong)ch*4UL+2UL], w3=conv_w[(ulong)ch*4UL+3UL];
    __attribute__((opencl_unroll_hint(1)))
    for (int t = 0; t < N; ++t) {
        int cur = t, depth_hit = 0, s3 = 0, s6 = 0, s9 = 0;
        #pragma unroll
        for (int k = 1; k <= 9; ++k) {
            if (cur >= 0) cur = meta->tree_parent[cur];
            const int stv = (cur >= 0) ? (depth_hit = k, cur) : -(k - depth_hit);
            if (k == 3) s3 = stv;
            if (k == 6) s6 = stv;
            if (k == 9) s9 = stv;
        }
        const float t9 = xelp_ple_select_tap(s9, ch, conv_in, h0,h1,h2,h3,h4,h5,h6,h7,h8);
        const float t6 = xelp_ple_select_tap(s6, ch, conv_in, h0,h1,h2,h3,h4,h5,h6,h7,h8);
        const float t3 = xelp_ple_select_tap(s3, ch, conv_in, h0,h1,h2,h3,h4,h5,h6,h7,h8);
        const float t0 = conv_in[(ulong)t * 8192UL + (ulong)ch];
        const float y  = fma(w3, t0, fma(w2, t3, fma(w1, t6, w0 * t9)));
        res_hc[(ulong)t * 8192UL + (ulong)ch] += gated[(ulong)t * 8192UL + (ulong)ch] + xelp_silu(y);
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xelp_ple_conv_commit(
        const __global float        * restrict conv_in,
        __global float              * restrict conv_state,
        const __global XeLpStepMeta * restrict meta) {
    const int ch = (int)get_global_id(0);
    if (ch >= 8192) return;
    float h0=conv_state[0UL*8192UL+ch], h1=conv_state[1UL*8192UL+ch], h2=conv_state[2UL*8192UL+ch];
    float h3=conv_state[3UL*8192UL+ch], h4=conv_state[4UL*8192UL+ch], h5=conv_state[5UL*8192UL+ch];
    float h6=conv_state[6UL*8192UL+ch], h7=conv_state[7UL*8192UL+ch], h8=conv_state[8UL*8192UL+ch];
    const int n_acc = meta->accept_len;
    __attribute__((opencl_unroll_hint(1)))
    for (int k = 0; k < n_acc; ++k) {
        const float x = conv_in[(ulong)meta->accept_path[k] * 8192UL + (ulong)ch];
        h0=h1; h1=h2; h2=h3; h3=h4; h4=h5; h5=h6; h6=h7; h7=h8; h8=x;
    }
    conv_state[0UL*8192UL+ch]=h0; conv_state[1UL*8192UL+ch]=h1; conv_state[2UL*8192UL+ch]=h2;
    conv_state[3UL*8192UL+ch]=h3; conv_state[4UL*8192UL+ch]=h4; conv_state[5UL*8192UL+ch]=h5;
    conv_state[6UL*8192UL+ch]=h6; conv_state[7UL*8192UL+ch]=h7; conv_state[8UL*8192UL+ch]=h8;
}

// ============================================================================
// 11-12. SharedExp SwiGLU + Fused MoE/SharedExp Gate + HC Post-Combine (SIMD16!)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xelp_shexp_reduce_swiglu_quant_g32(
        const __global float * restrict Y_part,
        __global ushort      * restrict X_q8,
        __global float       * restrict X_sc,
        int N,
        int SK,
        int sc_t_stride) {
    const int tok  = (int)get_group_id(1);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int col0 = sg * 32 + lane * 2;
    const int col1 = col0 + 1;
    float vg0 = 0.0f, vu0 = 0.0f, vg1 = 0.0f, vu1 = 0.0f;
    __attribute__((opencl_unroll_hint(1)))
    for (int sk = 0; sk < SK; ++sk) {
        const ulong base = ((ulong)sk * (ulong)N + (ulong)tok) * 1024UL;
        vg0 += Y_part[base + (ulong)col0]; vu0 += Y_part[base + 512UL + (ulong)col0];
        vg1 += Y_part[base + (ulong)col1]; vu1 += Y_part[base + 512UL + (ulong)col1];
    }
    xelp_sg16_quant_g32_opt(xelp_silu(vg0)*vu0, xelp_silu(vg1)*vu1, X_q8, X_sc, tok, sg, 16, sc_t_stride, lane);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xelp_shexp_moe_gate_hc_post(
        const __global float * restrict x_in,
        const __global float * restrict gate_w,
        const __global float * restrict shexp_part,
        const __global float * restrict moe_pairs,
        const __global int   * restrict tok_pair_id,
        const __global float * restrict inject,
        __global float       * restrict res_hc,
        int N,
        int SK_sh) {
    const int blk  = (int)get_group_id(0);
    const int t    = (int)get_group_id(1);
    const int tid  = (int)get_local_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();

    __local float s_w[16];
    __local int   s_tp[8];

    if (tid < 8) s_tp[tid] = tok_pair_id[(ulong)t * 8UL + (ulong)tid];

    const __global float * xp = x_in + (ulong)t * 2048UL;
    float dot = 0.0f;
    for (int j = tid; j < 2048; j += 256) dot += xp[j] * gate_w[j];
    dot = xelp_sg16_sum(dot);
    if (lane == 0) s_w[sg] = dot;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < 16; ++w) s += s_w[w];
        s_w[0] = xelp_sigmoid(s);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float g = s_w[0];

    const __global float * ip = inject + (ulong)t * 4UL;
    const float w0 = 2.0f * xelp_sigmoid(ip[0] * 0.25f);
    const float w1 = 2.0f * xelp_sigmoid(ip[1] * 0.25f);
    const float w2 = 2.0f * xelp_sigmoid(ip[2] * 0.25f);
    const float w3 = 2.0f * xelp_sigmoid(ip[3] * 0.25f);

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
    for (int sk = 0; sk < SK_sh; ++sk) sh_v += shexp_part[((ulong)sk * (ulong)N + (ulong)t) * 2048UL + (ulong)i];

    const float bo = fma(g, sh_v, moe_v);
    __global float * rp = res_hc + (ulong)t * 8192UL;
    rp[0UL * 2048UL + (ulong)i] = fma(bo, w0, rp[0UL * 2048UL + (ulong)i]);
    rp[1UL * 2048UL + (ulong)i] = fma(bo, w1, rp[1UL * 2048UL + (ulong)i]);
    rp[2UL * 2048UL + (ulong)i] = fma(bo, w2, rp[2UL * 2048UL + (ulong)i]);
    rp[3UL * 2048UL + (ulong)i] = fma(bo, w3, rp[3UL * 2048UL + (ulong)i]);
}

// ============================================================================
// 13-14. Deterministic Argmax Vocab (SIMD16!) & Tap Copy
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xelp_argmax_vocab(
        const __global float * restrict logits,
        __global int         * restrict out_id,
        __global float       * restrict out_val,
        int V) {
    const int tok  = (int)get_group_id(0);
    const int tid  = (int)get_local_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();

    __local float s_mv[16];
    __local int   s_mi[16];

    const __global float * row = logits + (ulong)tok * (ulong)V;
    float bv = -1e30f;
    int   bi = 0x7FFFFFFF;
    for (int i = tid; i < V; i += 256) {
        const float v = row[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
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
        out_id[tok] = fi;
        if (out_val != 0) out_val[tok] = fv;
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xelp_tap_copy(
        const __global float * restrict mixed,
        __global float       * restrict tap_feats,
        int tap_k) {
    const int d   = (int)get_group_id(0) * 256 + (int)get_local_id(0);
    const int tok = (int)get_group_id(1);
    tap_feats[(ulong)tok * 10240UL + (ulong)tap_k * 2048UL + (ulong)d] =
        mixed[(ulong)tok * 2048UL + (ulong)d];
}
