// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-XeLP -- Production MoE OpenCL C 3.0 Kernels for Intel UHD Graphics 770 (Gen12.2 Xe-LP)
// Target: Fixed 128-GRF ONLY (32 B/GRF), 0 B spill, 0 B private, NO XMX, Non-Sat DP4A!
//
// Phase 1 Locked Binary Contract (100% Binary-Compatible with Quma-Xe2 P2 .qz4 v2!):
//   - MoE GU VQ4D-S8  (dtype=24): 16-lane SoA (540,672 B/exp, 1 KiB u32 SLM LUT -> 40.34 GB/s!)
//   - MoE GU VQ4D-S10 (dtype=25): 16-lane SoA 4+1 (671,744 B/exp, 4 KiB u32 SLM LUT -> 41.05 GB/s!)
//   - MoE DN VQ4D-S10 (dtype=25): 16-lane SoA 4+1 (335,872 B/exp, flat H_q8 [N*8, 128] 0-pad!)
//   - Router TopK-8 Dedup & FWHT-256 upgraded to SIMD16 -> guaranteed 0 B spill under 32B-GRF!

#ifndef XELP_CL_COMMON_H
#define XELP_CL_COMMON_H
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
static inline __attribute__((unused)) float xelp_silu(float x) { return x / (1.0f + exp(-x)); }
static inline __attribute__((unused)) int xelp_dp4a(uint a, uint b, int acc) { return acc + dot_4x8packed_ss_int(a, b); }
static inline __attribute__((unused)) float xelp_sg16_sum(float x) {
    x += intel_sub_group_shuffle_xor(x, 8u); x += intel_sub_group_shuffle_xor(x, 4u);
    x += intel_sub_group_shuffle_xor(x, 2u); x += intel_sub_group_shuffle_xor(x, 1u); return x;
}
static inline __attribute__((unused)) float xelp_sg16_max(float x) {
    x = fmax(x, intel_sub_group_shuffle_xor(x, 8u)); x = fmax(x, intel_sub_group_shuffle_xor(x, 4u));
    x = fmax(x, intel_sub_group_shuffle_xor(x, 2u)); x = fmax(x, intel_sub_group_shuffle_xor(x, 1u)); return x;
}
#endif // XELP_CL_COMMON_H

static inline __attribute__((unused)) int xelp_sg16_scan_inc(int x, int lane) {
    int v = x;
    #pragma unroll
    for (uint off = 1u; off <= 8u; off <<= 1) {
        const int up = intel_sub_group_shuffle_up(v, v, off);
        if (lane >= (int)off) v += up;
    }
    return v;
}

__constant uchar XELP_VQ4D_S8_SH[16][4] = {
    { 62,  18,  24,  25}, { 24,  24,  24,  63}, { 80,  29,  80,  30}, { 30,  30,  30, 120},
    { 30, 118,  29,  29}, { 30,  80,  81,  31}, { 30,  82,  32,  82}, { 31,  31, 121,  31},
    {117,  30,  29,  29}, { 23,  23,  64,  24}, { 97,  95,  43,  42}, { 19,  19,  19,  19},
    { 32,  31,  81,  81}, { 61,  61,  25,  25}, { 81,  30,  30,  82}, { 18,  62,  24,  25}
};

__constant uchar XELP_VQ4D_S10_SH[64][4] = {
    { 40,  44,  66,  41}, { 41,  61,  43,  12}, { 89,  17,  15,  51}, { 34,  14,  37,  12},
    { 12,  35,  13,  35}, { 14,  63,  14,  40}, {110,  19,  26,  19}, { 84,  18,  69,  18},
    { 23,  94,  63,  22}, { 11,  13,  35,  32}, { 42,  35,  62,  11}, { 55,  24, 107,  25},
    { 11,  12,  10,  46}, { 12,  67,  42,  18}, { 62,  13,  40,  15}, { 13,  55,  14,  12},
    { 15,  16,  13,  79}, { 39,  40,  11,  47}, { 55,  27,  63,  97}, { 10,  30,  12,  11},
    { 22,  64, 103,  26}, { 40,  36,  33,  28}, { 30, 121,  25,  28}, { 44,  11,  69,  17},
    { 50,  15,  73,  58}, { 12,  42,  42,  42}, { 20,  27,  99,  66}, { 33,  33,  12,  12},
    { 14,  15,  59,  58}, { 27,  20,  19, 113}, { 57,  75,  16,  70}, { 14,  45,  15,  67},
    { 43,  11,  12,  12}, { 57,  14,  14,  38}, { 14,  37,  39,  12}, { 45,  15,  16,  69},
    {101,  63,  22,  23}, { 16,  20,  54,  91}, { 17,  18,  98,  16}, { 66,  17,  42,  50},
    { 73,  44,  42,  18}, { 13,  13,  59,  12}, { 65,  89,  21,  19}, { 14,  10,  10,  14},
    { 17,  89,  22,  61}, { 15,  65,  61,  64}, { 14,  18,  71,  35}, { 61,  41,  14,  12},
    {101,  28,  60,  57}, { 76,  28,  19,  90}, { 15,  14,  31,  60}, { 64,  75,  61,  60},
    { 17,  88,  16,  16}, { 38,  38,  39,  67}, { 40,  62,  12,  16}, { 76,  15,  13,  14},
    { 37,  12,  42,  40}, { 14,  49,  69,  16}, { 68,  67,  76,  19}, { 11,  11,  31,  10},
    { 31,  12,  13,  36}, { 69,  50,  17,  44}, { 38,  69,  32,  41}, { 23,  63,  25, 100}
};

static inline __attribute__((unused)) uint xelp_vq4d_pack_signed4(uchar m0, uchar m1, uchar m2, uchar m3, uint sm) {
    const uint c0 = (sm & 1u) ? (uint)(uchar)(-(char)m0) : (uint)m0;
    const uint c1 = (sm & 2u) ? (uint)(uchar)(-(char)m1) : (uint)m1;
    const uint c2 = (sm & 4u) ? (uint)(uchar)(-(char)m2) : (uint)m2;
    const uint c3 = (sm & 8u) ? (uint)(uchar)(-(char)m3) : (uint)m3;
    return c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
}

// ============================================================================
// 1. Zero-Atomic Barrier-Free-TopK Router + Split-K Reduce + Dedup (SIMD16 -> 0 B spill!)
//    Groups: (1, 1, 1), Local: (256, 1, 1) [16 x SIMD16 = 16 tokens in parallel, 1 SG/token!]
//    Zero barriers inside softmax & top-8 (only 2 barriers total vs 43 on N=8 -> ~5x faster!)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xelp_router_topk_dedup_sk(
        const __global float * restrict logits_part,   // [SK, N, 256]
        __global int         * restrict uniq_exp_id,   // [N*8]
        __global int         * restrict uniq_pair_off, // [N*8]
        __global int         * restrict uniq_pair_cnt, // [N*8]
        __global int         * restrict pair_tok,      // [N*8]
        __global float       * restrict pair_w,        // [N*8]
        __global int         * restrict tok_pair_id,   // [N*8]
        __global int         * restrict out_n_uniq,    // [1]
        int N,
        int SK) {
    const int tid  = (int)get_local_id(0);           // 0..255
    const int sg   = (int)get_sub_group_id();        // 0..15 (16 tokens in parallel per pass!)
    const int lane = (int)get_sub_group_local_id();  // 0..15 (owns 16 experts: lane + 16*k)

    __local int   s_top_id[128 * 8]; // 4096 B (supports N<=128)
    __local float s_top_w[128 * 8];  // 4096 B
    __local int   s_sg_u[16];        //   64 B
    __local int   s_sg_p[16];        //   64 B -> Total 8,320 B (<= 16 KiB!)

    const ulong sk_stride = (ulong)N * 256UL;

    __attribute__((opencl_unroll_hint(1)))
    for (int tb = 0; tb < N; tb += 16) {
        const int t = tb + sg;
        if (t < N) {
            float r0=0.0f, r1=0.0f, r2=0.0f,  r3=0.0f,  r4=0.0f,  r5=0.0f,  r6=0.0f,  r7=0.0f;
            float r8=0.0f, r9=0.0f, r10=0.0f, r11=0.0f, r12=0.0f, r13=0.0f, r14=0.0f, r15=0.0f;
            const __global float * base = logits_part + (ulong)t * 256UL;
            __attribute__((opencl_unroll_hint(1)))
            for (int sk = 0; sk < SK; ++sk) {
                const __global float * bp = base + (ulong)sk * sk_stride + (ulong)lane;
                r0  += bp[  0]; r1  += bp[ 16]; r2  += bp[ 32]; r3  += bp[ 48];
                r4  += bp[ 64]; r5  += bp[ 80]; r6  += bp[ 96]; r7  += bp[112];
                r8  += bp[128]; r9  += bp[144]; r10 += bp[160]; r11 += bp[176];
                r12 += bp[192]; r13 += bp[208]; r14 += bp[224]; r15 += bp[240];
            }
            // Sanitize NaN/non-finite logits and track per-lane picked bitmask (strict bijection even if all logits are NaN/-inf!)
            if (isnan(r0))  r0  = -INFINITY; if (isnan(r1))  r1  = -INFINITY;
            if (isnan(r2))  r2  = -INFINITY; if (isnan(r3))  r3  = -INFINITY;
            if (isnan(r4))  r4  = -INFINITY; if (isnan(r5))  r5  = -INFINITY;
            if (isnan(r6))  r6  = -INFINITY; if (isnan(r7))  r7  = -INFINITY;
            if (isnan(r8))  r8  = -INFINITY; if (isnan(r9))  r9  = -INFINITY;
            if (isnan(r10)) r10 = -INFINITY; if (isnan(r11)) r11 = -INFINITY;
            if (isnan(r12)) r12 = -INFINITY; if (isnan(r13)) r13 = -INFINITY;
            if (isnan(r14)) r14 = -INFINITY; if (isnan(r15)) r15 = -INFINITY;

            // Select Top-8 directly on raw logits (exp() is strictly monotonic & norm_topk_prob cancels 1/Z -> 32x fewer exp()!)
            uint  picked_mask = 0u;
            float top0 = 0.0f;
            float wsum = 0.0f;
            __attribute__((opencl_unroll_hint(1)))
            for (int sel = 0; sel < 8; ++sel) {
                float bv = -INFINITY; int bi = 256;
                #define _RCMP(RV, K, OFF) if ((picked_mask & (1u << (K))) == 0u) { \
                    const int _id = lane + (OFF); \
                    if (bi == 256 || (RV) > bv || ((RV) == bv && _id < bi)) { bv = (RV); bi = _id; } \
                }
                _RCMP(r0,   0,   0) _RCMP(r1,   1,  16) _RCMP(r2,   2,  32) _RCMP(r3,   3,  48)
                _RCMP(r4,   4,  64) _RCMP(r5,   5,  80) _RCMP(r6,   6,  96) _RCMP(r7,   7, 112)
                _RCMP(r8,   8, 128) _RCMP(r9,   9, 144) _RCMP(r10, 10, 160) _RCMP(r11, 11, 176)
                _RCMP(r12, 12, 192) _RCMP(r13, 13, 208) _RCMP(r14, 14, 224) _RCMP(r15, 15, 240)
                #undef _RCMP
                #pragma unroll
                for (uint off = 8u; off > 0u; off >>= 1) {
                    const float ov = intel_sub_group_shuffle_xor(bv, off);
                    const int   oi = intel_sub_group_shuffle_xor(bi, off);
                    if (oi < 256 && (bi == 256 || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
                }
                if (lane == 0) {
                    if (sel == 0) top0 = bv;
                    const float diff = bv - top0;
                    const float ev = isfinite(diff) ? exp(diff) : ((sel == 0 || bv == top0) ? 1.0f : 0.0f);
                    s_top_id[t * 8 + sel] = bi;
                    s_top_w[t * 8 + sel]  = ev;
                    wsum += ev;
                }
                if ((bi & 15) == lane) picked_mask |= (1u << (bi >> 4));
            }
            if (lane == 0) {
                const float iw = (wsum > 0.0f && isfinite(wsum)) ? (1.0f / wsum) : 0.125f;
                for (int k = 0; k < 8; ++k) s_top_w[t * 8 + k] *= iw;
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 256-thread zero-atomic Hillis-Steele expert deduplication (tid owns expert e = tid)
    const int tot_p = N * 8;
    int c = 0;
    for (int i = 0; i < tot_p; ++i) c += (s_top_id[i] == tid) ? 1 : 0;

    const int is_u  = (c > 0) ? 1 : 0;
    const int inc_u = xelp_sg16_scan_inc(is_u, lane);
    const int inc_p = xelp_sg16_scan_inc(c,    lane);
    if (lane == 15) { s_sg_u[sg] = inc_u; s_sg_p[sg] = inc_p; }
    barrier(CLK_LOCAL_MEM_FENCE);

    int base_u = 0, base_p = 0;
    for (int w = 0; w < sg; ++w) { base_u += s_sg_u[w]; base_p += s_sg_p[w]; }
    if (tid == 255) out_n_uniq[0] = base_u + inc_u;
    if (c > 0) {
        const int u_pos = base_u + (inc_u - is_u);
        const int p_off = base_p + (inc_p - c);
        uniq_exp_id[u_pos]   = tid;
        uniq_pair_off[u_pos] = p_off;
        uniq_pair_cnt[u_pos] = c;
        int cur = p_off;
        for (int i = 0; i < tot_p; ++i) {
            if (s_top_id[i] == tid) {
                pair_tok[cur]  = i >> 3;
                pair_w[cur]    = s_top_w[i];
                tok_pair_id[i] = cur;
                cur++;
            }
        }
    }
}

// ============================================================================
// 2. SIMD16 FWHT-256 + INT8 Quantize [N, 2048] (Input) & [N*8, 512] (Flat Mid)
//    4 shuffle stages (h=1,2,4,8) + 4 SLM stages (h=16,32,64,128) -> 0 B spill!
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xelp_fwht256_quant_in(
        const __global float * restrict X,
        const __global float * restrict signs_in,
        __global int         * restrict X_q8,
        __global float       * restrict X_sc,
        float scale_mul) {
    const int grp  = (int)get_group_id(0);           // 0..7
    const int tok  = (int)get_group_id(1);
    const int tid  = (int)get_local_id(0);           // 0..255
    const int sg   = (int)get_sub_group_id();        // 0..15
    const int lane = (int)get_sub_group_local_id();  // 0..15

    __local float s_a[256];
    __local float s_b[256];
    __local float s_w[16];

    float v = X[(ulong)tok * 2048UL + (ulong)(grp * 256 + tid)] * signs_in[grp * 256 + tid];
    #pragma unroll
    for (uint h = 1u; h <= 8u; h <<= 1) {
        const float b = intel_sub_group_shuffle_xor(v, h);
        v = ((uint)lane & h) ? (b - v) : (v + b);
    }
    s_a[tid] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    { const float a = s_a[tid], b = s_a[tid ^ 16];  s_b[tid] = (tid & 16)  ? (b - a) : (a + b); }
    barrier(CLK_LOCAL_MEM_FENCE);
    { const float a = s_b[tid], b = s_b[tid ^ 32];  s_a[tid] = (tid & 32)  ? (b - a) : (a + b); }
    barrier(CLK_LOCAL_MEM_FENCE);
    { const float a = s_a[tid], b = s_a[tid ^ 64];  s_b[tid] = (tid & 64)  ? (b - a) : (a + b); }
    barrier(CLK_LOCAL_MEM_FENCE);
    { const float a = s_b[tid], b = s_b[tid ^ 128]; v = ((tid & 128) ? (b - a) : (a + b)) * 0.0625f; }

    const float am = xelp_sg16_max(fabs(v));
    if (lane == 0) s_w[sg] = am;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0) {
        float m = 0.0f;
        for (int w = 0; w < 16; ++w) m = fmax(m, s_w[w]);
        s_w[0] = m;
        X_sc[(ulong)tok * 8UL + (ulong)grp] = m * (scale_mul / 127.0f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float isc = (s_w[0] > 0.0f) ? (127.0f / s_w[0]) : 0.0f;
    int qi = convert_int_rte(v * isc);
    qi = (qi < -127) ? -127 : ((qi > 127) ? 127 : qi);
    const uint b0 = (uint)(qi & 0xFF);
    const uint b1 = intel_sub_group_shuffle_down(b0, b0, 1u);
    const uint b2 = intel_sub_group_shuffle_down(b0, b0, 2u);
    const uint b3 = intel_sub_group_shuffle_down(b0, b0, 3u);
    if ((lane & 3) == 0) {
        X_q8[(ulong)tok * 512UL + (ulong)(grp * 64 + (tid >> 2))] =
            (int)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xelp_moe_mid_fwht_quant_flat(
        const __global float * restrict H_mid,     // [N*8, 512]
        const __global float * restrict signs_mid, // [512]
        __global int         * restrict H_q8_flat, // [N*8, 128] int32 (0 padding!)
        __global float       * restrict H_sc,      // [N*8, 2]
        float scale_mul) {
    const int grp  = (int)get_group_id(0);           // 0..1
    const int pair = (int)get_group_id(1);
    const int tid  = (int)get_local_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();

    __local float s_a[256];
    __local float s_b[256];
    __local float s_w[16];

    float v = H_mid[(ulong)pair * 512UL + (ulong)(grp * 256 + tid)] * signs_mid[grp * 256 + tid];
    #pragma unroll
    for (uint h = 1u; h <= 8u; h <<= 1) {
        const float b = intel_sub_group_shuffle_xor(v, h);
        v = ((uint)lane & h) ? (b - v) : (v + b);
    }
    s_a[tid] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    { const float a = s_a[tid], b = s_a[tid ^ 16];  s_b[tid] = (tid & 16)  ? (b - a) : (a + b); }
    barrier(CLK_LOCAL_MEM_FENCE);
    { const float a = s_b[tid], b = s_b[tid ^ 32];  s_a[tid] = (tid & 32)  ? (b - a) : (a + b); }
    barrier(CLK_LOCAL_MEM_FENCE);
    { const float a = s_a[tid], b = s_a[tid ^ 64];  s_b[tid] = (tid & 64)  ? (b - a) : (a + b); }
    barrier(CLK_LOCAL_MEM_FENCE);
    { const float a = s_b[tid], b = s_b[tid ^ 128]; v = ((tid & 128) ? (b - a) : (a + b)) * 0.0625f; }

    const float am = xelp_sg16_max(fabs(v));
    if (lane == 0) s_w[sg] = am;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0) {
        float m = 0.0f;
        for (int w = 0; w < 16; ++w) m = fmax(m, s_w[w]);
        s_w[0] = m;
        H_sc[(ulong)pair * 2UL + (ulong)grp] = m * (scale_mul / 127.0f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float isc = (s_w[0] > 0.0f) ? (127.0f / s_w[0]) : 0.0f;
    int qi = convert_int_rte(v * isc);
    qi = (qi < -127) ? -127 : ((qi > 127) ? 127 : qi);
    const uint b0 = (uint)(qi & 0xFF);
    const uint b1 = intel_sub_group_shuffle_down(b0, b0, 1u);
    const uint b2 = intel_sub_group_shuffle_down(b0, b0, 2u);
    const uint b3 = intel_sub_group_shuffle_down(b0, b0, 3u);
    if ((lane & 3) == 0) {
        H_q8_flat[(ulong)pair * 128UL + (ulong)(grp * 64 + (tid >> 2))] =
            (int)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
}

// ============================================================================
// 3. MoE GU VQ4D-S8 (dtype=24, 16-lane SoA, 1 KiB u32 SLM LUT, Non-Sat DP4A!)
//    Phase 1 Winner: 40.34 GB/s (96.2% raw streaming!) on pcnt=1; uint4 bk+=4 on pcnt>=2!
//    Groups: (8, max_u, 1), Local: (64, 1, 1) [4 x SIMD16 = 64 rows/WG]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_moe_gu_vq4d_s8_dedup(
        const __global uchar * restrict W_gu,          // [256 * 540,672 B] 16-lane SoA
        const __global int   * restrict d_n_uniq,
        const __global int   * restrict uniq_exp_id,
        const __global int   * restrict uniq_pair_off,
        const __global int   * restrict uniq_pair_cnt,
        const __global int   * restrict pair_tok,
        const __global uint4 * restrict X_q8,          // [N, 128] uint4
        const __global float * restrict X_sc256,       // [N, 8]
        __global float       * restrict H_mid,         // [N*8, 512]
        float vp_scale) {
    const int u_idx = (int)get_group_id(1);
    if (u_idx >= d_n_uniq[0]) return;

    __local uint s_lut[256]; // 1 KiB SLM
    {
        const uint lid = (uint)get_local_id(0);
        for (uint i = lid; i < 256u; i += 64u) {
            const uint sh = i & 15u, sm = i >> 4;
            s_lut[i] = xelp_vq4d_pack_signed4(
                XELP_VQ4D_S8_SH[sh][0], XELP_VQ4D_S8_SH[sh][1],
                XELP_VQ4D_S8_SH[sh][2], XELP_VQ4D_S8_SH[sh][3], sm);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int sg    = (int)get_sub_group_id();
    const int sgl   = (int)get_sub_group_local_id();
    const int blk16 = (int)get_group_id(0) * 4 + sg;
    const int row   = blk16 * 16 + sgl;

    const int eid  = uniq_exp_id[u_idx];
    const int p0   = uniq_pair_off[u_idx];
    const int pcnt = uniq_pair_cnt[u_idx];

    const __global uchar * base = W_gu + (ulong)eid * 540672UL;
    const __global uint  * g_qs = (const __global uint *)base + ((ulong)(blk16 * 2 + 0) * 32UL) * 64UL;
    const __global uint  * u_qs = (const __global uint *)base + ((ulong)(blk16 * 2 + 1) * 32UL) * 64UL;
    const __global half  * g_sc = (const __global half *)(base + 524288UL) + (ulong)(blk16 * 2 + 0) * 128UL + (ulong)sgl;
    const __global half  * u_sc = (const __global half *)(base + 524288UL) + (ulong)(blk16 * 2 + 1) * 128UL + (ulong)sgl;

    if (pcnt == 1) {
        const int tok0 = pair_tok[p0];
        const __global uint4 * xt0 = X_q8 + (ulong)tok0 * 128UL;
        const __global float * xs0 = X_sc256 + (ulong)tok0 * 8UL;
        float vg = 0.0f, vu = 0.0f;
        __attribute__((opencl_unroll_hint(1)))
        for (int g = 0; g < 8; ++g) {
            const float dg = convert_float(g_sc[g * 16]);
            const float du = convert_float(u_sc[g * 16]);
            int sgi = 0, sui = 0;
            __attribute__((opencl_unroll_hint(1)))
            for (int c = 0; c < 4; ++c) {
                const uint4 qg = intel_sub_group_block_read4(g_qs + (ulong)(g * 4 + c) * 64UL);
                const uint4 qu = intel_sub_group_block_read4(u_qs + (ulong)(g * 4 + c) * 64UL);
                const __global uint4 * xc = xt0 + g * 16 + c * 4;
                #define _S8P1(QG, QU, XV) \
                    sgi = xelp_dp4a(s_lut[ (QG)        & 0xFFu], (XV).x, sgi); \
                    sgi = xelp_dp4a(s_lut[((QG) >>  8) & 0xFFu], (XV).y, sgi); \
                    sgi = xelp_dp4a(s_lut[((QG) >> 16) & 0xFFu], (XV).z, sgi); \
                    sgi = xelp_dp4a(s_lut[((QG) >> 24) & 0xFFu], (XV).w, sgi); \
                    sui = xelp_dp4a(s_lut[ (QU)        & 0xFFu], (XV).x, sui); \
                    sui = xelp_dp4a(s_lut[((QU) >>  8) & 0xFFu], (XV).y, sui); \
                    sui = xelp_dp4a(s_lut[((QU) >> 16) & 0xFFu], (XV).z, sui); \
                    sui = xelp_dp4a(s_lut[((QU) >> 24) & 0xFFu], (XV).w, sui);
                { const uint4 x = xc[0]; _S8P1(qg.x, qu.x, x); }
                { const uint4 x = xc[1]; _S8P1(qg.y, qu.y, x); }
                { const uint4 x = xc[2]; _S8P1(qg.z, qu.z, x); }
                { const uint4 x = xc[3]; _S8P1(qg.w, qu.w, x); }
                #undef _S8P1
            }
            const float xs = xs0[g] * vp_scale;
            vg = fma(dg * xs, (float)sgi, vg);
            vu = fma(du * xs, (float)sui, vu);
        }
        H_mid[(ulong)p0 * 512UL + (ulong)row] = xelp_silu(vg) * vu;
        return;
    }

    // pcnt == 2..4: single pass, split g/u (shared int4 s_acc), w-outer 4-way ILP (0 B spill!)
    if (pcnt <= 4) {
        const int t0 = pair_tok[p0 + 0];
        const int t1 = pair_tok[p0 + 1];
        const int t2 = (pcnt > 2) ? pair_tok[p0 + 2] : t0;
        const int t3 = (pcnt > 3) ? pair_tok[p0 + 3] : t0;

        float4 vg = (float4)(0.0f), vu = (float4)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int g = 0; g < 8; ++g) {
            const float dg = convert_float(g_sc[g * 16]);
            const float du = convert_float(u_sc[g * 16]);
            const float xs0 = X_sc256[(ulong)t0 * 8UL + (ulong)g] * vp_scale;
            const float xs1 = X_sc256[(ulong)t1 * 8UL + (ulong)g] * vp_scale;
            const float xs2 = X_sc256[(ulong)t2 * 8UL + (ulong)g] * vp_scale;
            const float xs3 = X_sc256[(ulong)t3 * 8UL + (ulong)g] * vp_scale;

            #define _S8_4_WORD(QW, COFF, ACC) { \
                const uint4 x0 = X_q8[(ulong)t0*128UL+cb+(COFF)]; \
                const uint4 x1 = X_q8[(ulong)t1*128UL+cb+(COFF)]; \
                const uint4 x2 = X_q8[(ulong)t2*128UL+cb+(COFF)]; \
                const uint4 x3 = X_q8[(ulong)t3*128UL+cb+(COFF)]; \
                { const uint w = s_lut[ (QW)        & 0xFFu]; ACC.s0=xelp_dp4a(w,x0.x,ACC.s0); ACC.s1=xelp_dp4a(w,x1.x,ACC.s1); ACC.s2=xelp_dp4a(w,x2.x,ACC.s2); ACC.s3=xelp_dp4a(w,x3.x,ACC.s3); } \
                { const uint w = s_lut[((QW) >>  8) & 0xFFu]; ACC.s0=xelp_dp4a(w,x0.y,ACC.s0); ACC.s1=xelp_dp4a(w,x1.y,ACC.s1); ACC.s2=xelp_dp4a(w,x2.y,ACC.s2); ACC.s3=xelp_dp4a(w,x3.y,ACC.s3); } \
                { const uint w = s_lut[((QW) >> 16) & 0xFFu]; ACC.s0=xelp_dp4a(w,x0.z,ACC.s0); ACC.s1=xelp_dp4a(w,x1.z,ACC.s1); ACC.s2=xelp_dp4a(w,x2.z,ACC.s2); ACC.s3=xelp_dp4a(w,x3.z,ACC.s3); } \
                { const uint w = s_lut[((QW) >> 24) & 0xFFu]; ACC.s0=xelp_dp4a(w,x0.w,ACC.s0); ACC.s1=xelp_dp4a(w,x1.w,ACC.s1); ACC.s2=xelp_dp4a(w,x2.w,ACC.s2); ACC.s3=xelp_dp4a(w,x3.w,ACC.s3); } }
            {
                int4 s_acc = (int4)(0);
                __attribute__((opencl_unroll_hint(1)))
                for (int c = 0; c < 4; ++c) {
                    const ulong cb = (ulong)(g * 16 + c * 4);
                    const uint4 qg = intel_sub_group_block_read4(g_qs + (ulong)(g * 4 + c) * 64UL);
                    _S8_4_WORD(qg.x, 0UL, s_acc) _S8_4_WORD(qg.y, 1UL, s_acc)
                    _S8_4_WORD(qg.z, 2UL, s_acc) _S8_4_WORD(qg.w, 3UL, s_acc)
                }
                vg.s0=fma(dg*xs0,(float)s_acc.s0,vg.s0); vg.s1=fma(dg*xs1,(float)s_acc.s1,vg.s1);
                vg.s2=fma(dg*xs2,(float)s_acc.s2,vg.s2); vg.s3=fma(dg*xs3,(float)s_acc.s3,vg.s3);
            }
            {
                int4 s_acc = (int4)(0);
                __attribute__((opencl_unroll_hint(1)))
                for (int c = 0; c < 4; ++c) {
                    const ulong cb = (ulong)(g * 16 + c * 4);
                    const uint4 qu = intel_sub_group_block_read4(u_qs + (ulong)(g * 4 + c) * 64UL);
                    _S8_4_WORD(qu.x, 0UL, s_acc) _S8_4_WORD(qu.y, 1UL, s_acc)
                    _S8_4_WORD(qu.z, 2UL, s_acc) _S8_4_WORD(qu.w, 3UL, s_acc)
                }
                vu.s0=fma(du*xs0,(float)s_acc.s0,vu.s0); vu.s1=fma(du*xs1,(float)s_acc.s1,vu.s1);
                vu.s2=fma(du*xs2,(float)s_acc.s2,vu.s2); vu.s3=fma(du*xs3,(float)s_acc.s3,vu.s3);
            }
            #undef _S8_4_WORD
        }
        H_mid[(ulong)(p0+0)*512UL+(ulong)row] = xelp_silu(vg.s0) * vu.s0;
        H_mid[(ulong)(p0+1)*512UL+(ulong)row] = xelp_silu(vg.s1) * vu.s1;
        if (pcnt>2) H_mid[(ulong)(p0+2)*512UL+(ulong)row] = xelp_silu(vg.s2) * vu.s2;
        if (pcnt>3) H_mid[(ulong)(p0+3)*512UL+(ulong)row] = xelp_silu(vg.s3) * vu.s3;
        return;
    }

    // pcnt >= 5: bk += 8 zero-weight-reread for N=8 verify & 2x fewer reads in N=64 prefill!
    for (int bk = 0; bk < pcnt; bk += 8) {
        const int rem = pcnt - bk;
        const int t0 = pair_tok[p0 + bk + 0];
        const int t1 = (rem > 1) ? pair_tok[p0 + bk + 1] : t0;
        const int t2 = (rem > 2) ? pair_tok[p0 + bk + 2] : t0;
        const int t3 = (rem > 3) ? pair_tok[p0 + bk + 3] : t0;
        const int t4 = (rem > 4) ? pair_tok[p0 + bk + 4] : t0;
        const int t5 = (rem > 5) ? pair_tok[p0 + bk + 5] : t0;
        const int t6 = (rem > 6) ? pair_tok[p0 + bk + 6] : t0;
        const int t7 = (rem > 7) ? pair_tok[p0 + bk + 7] : t0;

        float8 vg = (float8)(0.0f), vu = (float8)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int g = 0; g < 8; ++g) {
            const float dg = convert_float(g_sc[g * 16]);
            const float du = convert_float(u_sc[g * 16]);
            const float xs0 = X_sc256[(ulong)t0*8UL+(ulong)g]*vp_scale, xs1 = X_sc256[(ulong)t1*8UL+(ulong)g]*vp_scale;
            const float xs2 = X_sc256[(ulong)t2*8UL+(ulong)g]*vp_scale, xs3 = X_sc256[(ulong)t3*8UL+(ulong)g]*vp_scale;
            const float xs4 = X_sc256[(ulong)t4*8UL+(ulong)g]*vp_scale, xs5 = X_sc256[(ulong)t5*8UL+(ulong)g]*vp_scale;
            const float xs6 = X_sc256[(ulong)t6*8UL+(ulong)g]*vp_scale, xs7 = X_sc256[(ulong)t7*8UL+(ulong)g]*vp_scale;

            #define _S8_8_WORD(QW, COFF, ACC) { \
                const uint4 x0=X_q8[(ulong)t0*128UL+cb+(COFF)], x1=X_q8[(ulong)t1*128UL+cb+(COFF)]; \
                const uint4 x2=X_q8[(ulong)t2*128UL+cb+(COFF)], x3=X_q8[(ulong)t3*128UL+cb+(COFF)]; \
                const uint4 x4=X_q8[(ulong)t4*128UL+cb+(COFF)], x5=X_q8[(ulong)t5*128UL+cb+(COFF)]; \
                const uint4 x6=X_q8[(ulong)t6*128UL+cb+(COFF)], x7=X_q8[(ulong)t7*128UL+cb+(COFF)]; \
                { const uint w = s_lut[ (QW)        & 0xFFu]; \
                  ACC.s0=xelp_dp4a(w,x0.x,ACC.s0); ACC.s1=xelp_dp4a(w,x1.x,ACC.s1); ACC.s2=xelp_dp4a(w,x2.x,ACC.s2); ACC.s3=xelp_dp4a(w,x3.x,ACC.s3); \
                  ACC.s4=xelp_dp4a(w,x4.x,ACC.s4); ACC.s5=xelp_dp4a(w,x5.x,ACC.s5); ACC.s6=xelp_dp4a(w,x6.x,ACC.s6); ACC.s7=xelp_dp4a(w,x7.x,ACC.s7); } \
                { const uint w = s_lut[((QW) >>  8) & 0xFFu]; \
                  ACC.s0=xelp_dp4a(w,x0.y,ACC.s0); ACC.s1=xelp_dp4a(w,x1.y,ACC.s1); ACC.s2=xelp_dp4a(w,x2.y,ACC.s2); ACC.s3=xelp_dp4a(w,x3.y,ACC.s3); \
                  ACC.s4=xelp_dp4a(w,x4.y,ACC.s4); ACC.s5=xelp_dp4a(w,x5.y,ACC.s5); ACC.s6=xelp_dp4a(w,x6.y,ACC.s6); ACC.s7=xelp_dp4a(w,x7.y,ACC.s7); } \
                { const uint w = s_lut[((QW) >> 16) & 0xFFu]; \
                  ACC.s0=xelp_dp4a(w,x0.z,ACC.s0); ACC.s1=xelp_dp4a(w,x1.z,ACC.s1); ACC.s2=xelp_dp4a(w,x2.z,ACC.s2); ACC.s3=xelp_dp4a(w,x3.z,ACC.s3); \
                  ACC.s4=xelp_dp4a(w,x4.z,ACC.s4); ACC.s5=xelp_dp4a(w,x5.z,ACC.s5); ACC.s6=xelp_dp4a(w,x6.z,ACC.s6); ACC.s7=xelp_dp4a(w,x7.z,ACC.s7); } \
                { const uint w = s_lut[((QW) >> 24) & 0xFFu]; \
                  ACC.s0=xelp_dp4a(w,x0.w,ACC.s0); ACC.s1=xelp_dp4a(w,x1.w,ACC.s1); ACC.s2=xelp_dp4a(w,x2.w,ACC.s2); ACC.s3=xelp_dp4a(w,x3.w,ACC.s3); \
                  ACC.s4=xelp_dp4a(w,x4.w,ACC.s4); ACC.s5=xelp_dp4a(w,x5.w,ACC.s5); ACC.s6=xelp_dp4a(w,x6.w,ACC.s6); ACC.s7=xelp_dp4a(w,x7.w,ACC.s7); } }
            {
                int8 s_acc = (int8)(0);
                __attribute__((opencl_unroll_hint(1)))
                for (int c = 0; c < 4; ++c) {
                    const ulong cb = (ulong)(g * 16 + c * 4);
                    const uint4 qg = intel_sub_group_block_read4(g_qs + (ulong)(g * 4 + c) * 64UL);
                    _S8_8_WORD(qg.x, 0UL, s_acc) _S8_8_WORD(qg.y, 1UL, s_acc)
                    _S8_8_WORD(qg.z, 2UL, s_acc) _S8_8_WORD(qg.w, 3UL, s_acc)
                }
                vg.s0=fma(dg*xs0,(float)s_acc.s0,vg.s0); vg.s1=fma(dg*xs1,(float)s_acc.s1,vg.s1);
                vg.s2=fma(dg*xs2,(float)s_acc.s2,vg.s2); vg.s3=fma(dg*xs3,(float)s_acc.s3,vg.s3);
                vg.s4=fma(dg*xs4,(float)s_acc.s4,vg.s4); vg.s5=fma(dg*xs5,(float)s_acc.s5,vg.s5);
                vg.s6=fma(dg*xs6,(float)s_acc.s6,vg.s6); vg.s7=fma(dg*xs7,(float)s_acc.s7,vg.s7);
            }
            {
                int8 s_acc = (int8)(0);
                __attribute__((opencl_unroll_hint(1)))
                for (int c = 0; c < 4; ++c) {
                    const ulong cb = (ulong)(g * 16 + c * 4);
                    const uint4 qu = intel_sub_group_block_read4(u_qs + (ulong)(g * 4 + c) * 64UL);
                    _S8_8_WORD(qu.x, 0UL, s_acc) _S8_8_WORD(qu.y, 1UL, s_acc)
                    _S8_8_WORD(qu.z, 2UL, s_acc) _S8_8_WORD(qu.w, 3UL, s_acc)
                }
                vu.s0=fma(du*xs0,(float)s_acc.s0,vu.s0); vu.s1=fma(du*xs1,(float)s_acc.s1,vu.s1);
                vu.s2=fma(du*xs2,(float)s_acc.s2,vu.s2); vu.s3=fma(du*xs3,(float)s_acc.s3,vu.s3);
                vu.s4=fma(du*xs4,(float)s_acc.s4,vu.s4); vu.s5=fma(du*xs5,(float)s_acc.s5,vu.s5);
                vu.s6=fma(du*xs6,(float)s_acc.s6,vu.s6); vu.s7=fma(du*xs7,(float)s_acc.s7,vu.s7);
            }
            #undef _S8_8_WORD
        }
        H_mid[(ulong)(p0+bk+0)*512UL+(ulong)row] = xelp_silu(vg.s0) * vu.s0;
        if (rem>1) H_mid[(ulong)(p0+bk+1)*512UL+(ulong)row] = xelp_silu(vg.s1) * vu.s1;
        if (rem>2) H_mid[(ulong)(p0+bk+2)*512UL+(ulong)row] = xelp_silu(vg.s2) * vu.s2;
        if (rem>3) H_mid[(ulong)(p0+bk+3)*512UL+(ulong)row] = xelp_silu(vg.s3) * vu.s3;
        if (rem>4) H_mid[(ulong)(p0+bk+4)*512UL+(ulong)row] = xelp_silu(vg.s4) * vu.s4;
        if (rem>5) H_mid[(ulong)(p0+bk+5)*512UL+(ulong)row] = xelp_silu(vg.s5) * vu.s5;
        if (rem>6) H_mid[(ulong)(p0+bk+6)*512UL+(ulong)row] = xelp_silu(vg.s6) * vu.s6;
        if (rem>7) H_mid[(ulong)(p0+bk+7)*512UL+(ulong)row] = xelp_silu(vg.s7) * vu.s7;
    }
}

// ============================================================================
// 4. MoE GU VQ4D-S10 (dtype=25, 16-lane SoA 4+1, 4 KiB u32 SLM LUT, Non-Sat DP4A!)
//    Phase 1 Winner: 41.05 GB/s (97.9% raw streaming!) on pcnt=1!
//    Groups: (8, max_u, 1), Local: (64, 1, 1) [4 x SIMD16 = 64 rows/WG]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_moe_gu_vq4d_s10_dedup(
        const __global uchar * restrict W_gu,          // [256 * 671,744 B] 16-lane SoA (4+1)
        const __global int   * restrict d_n_uniq,
        const __global int   * restrict uniq_exp_id,
        const __global int   * restrict uniq_pair_off,
        const __global int   * restrict uniq_pair_cnt,
        const __global int   * restrict pair_tok,
        const __global uint4 * restrict X_q8,
        const __global float * restrict X_sc256,
        __global float       * restrict H_mid,
        float vp_scale) {
    const int u_idx = (int)get_group_id(1);
    if (u_idx >= d_n_uniq[0]) return;

    __local uint s_lut[1024]; // 4 KiB SLM
    {
        const uint lid = (uint)get_local_id(0);
        for (uint i = lid; i < 1024u; i += 64u) {
            const uint sh = i & 63u, sm = i >> 6;
            s_lut[i] = xelp_vq4d_pack_signed4(
                XELP_VQ4D_S10_SH[sh][0], XELP_VQ4D_S10_SH[sh][1],
                XELP_VQ4D_S10_SH[sh][2], XELP_VQ4D_S10_SH[sh][3], sm);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int sg    = (int)get_sub_group_id();
    const int sgl   = (int)get_sub_group_local_id();
    const int blk16 = (int)get_group_id(0) * 4 + sg;
    const int row   = blk16 * 16 + sgl;

    const int eid  = uniq_exp_id[u_idx];
    const int p0   = uniq_pair_off[u_idx];
    const int pcnt = uniq_pair_cnt[u_idx];

    const __global uchar * base = W_gu + (ulong)eid * 671744UL;
    const __global uint  * g_qs = (const __global uint *)base + ((ulong)(blk16 * 2 + 0) * 32UL) * 80UL;
    const __global uint  * u_qs = (const __global uint *)base + ((ulong)(blk16 * 2 + 1) * 32UL) * 80UL;
    const __global half  * g_sc = (const __global half *)(base + 655360UL) + (ulong)(blk16 * 2 + 0) * 128UL + (ulong)sgl;
    const __global half  * u_sc = (const __global half *)(base + 655360UL) + (ulong)(blk16 * 2 + 1) * 128UL + (ulong)sgl;

    if (pcnt == 1) {
        const int tok0 = pair_tok[p0];
        const __global uint4 * xt0 = X_q8 + (ulong)tok0 * 128UL;
        const __global float * xs0 = X_sc256 + (ulong)tok0 * 8UL;
        float vg = 0.0f, vu = 0.0f;
        __attribute__((opencl_unroll_hint(1)))
        for (int g = 0; g < 8; ++g) {
            const float dg = convert_float(g_sc[g * 16]);
            const float du = convert_float(u_sc[g * 16]);
            int sgi = 0, sui = 0;
            __attribute__((opencl_unroll_hint(1)))
            for (int c = 0; c < 4; ++c) {
                const __global uint4 * xp = xt0 + g * 16 + c * 4;
                #define _S10P1(QL, QH, QHS, IDX, ACC) { const uint4 x = xp[IDX]; \
                    ACC = xelp_dp4a(s_lut[( (QL)        & 0xFFu) | ((((QH) >> ((QHS)+0)) & 3u) << 8)], x.x, ACC); \
                    ACC = xelp_dp4a(s_lut[(((QL) >>  8) & 0xFFu) | ((((QH) >> ((QHS)+2)) & 3u) << 8)], x.y, ACC); \
                    ACC = xelp_dp4a(s_lut[(((QL) >> 16) & 0xFFu) | ((((QH) >> ((QHS)+4)) & 3u) << 8)], x.z, ACC); \
                    ACC = xelp_dp4a(s_lut[(((QL) >> 24) & 0xFFu) | ((((QH) >> ((QHS)+6)) & 3u) << 8)], x.w, ACC); }
                {
                    const __global uint * gp = g_qs + (ulong)(g * 4 + c) * 80UL;
                    const uint4 qlo = intel_sub_group_block_read4(gp);
                    const uint  qhi = intel_sub_group_block_read(gp + 64UL);
                    _S10P1(qlo.x, qhi,  0, 0, sgi) _S10P1(qlo.y, qhi,  8, 1, sgi)
                    _S10P1(qlo.z, qhi, 16, 2, sgi) _S10P1(qlo.w, qhi, 24, 3, sgi)
                }
                {
                    const __global uint * up = u_qs + (ulong)(g * 4 + c) * 80UL;
                    const uint4 qlo = intel_sub_group_block_read4(up);
                    const uint  qhi = intel_sub_group_block_read(up + 64UL);
                    _S10P1(qlo.x, qhi,  0, 0, sui) _S10P1(qlo.y, qhi,  8, 1, sui)
                    _S10P1(qlo.z, qhi, 16, 2, sui) _S10P1(qlo.w, qhi, 24, 3, sui)
                }
                #undef _S10P1
            }
            const float xs = xs0[g] * vp_scale;
            vg = fma(dg * xs, (float)sgi, vg);
            vu = fma(du * xs, (float)sui, vu);
        }
        H_mid[(ulong)p0 * 512UL + (ulong)row] = xelp_silu(vg) * vu;
        return;
    }

    if (pcnt <= 4) {
        const int t0 = pair_tok[p0 + 0];
        const int t1 = pair_tok[p0 + 1];
        const int t2 = (pcnt > 2) ? pair_tok[p0 + 2] : t0;
        const int t3 = (pcnt > 3) ? pair_tok[p0 + 3] : t0;

        float4 vg = (float4)(0.0f), vu = (float4)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int g = 0; g < 8; ++g) {
            const float dg = convert_float(g_sc[g * 16]);
            const float du = convert_float(u_sc[g * 16]);
            const float xs0 = X_sc256[(ulong)t0*8UL+(ulong)g]*vp_scale, xs1 = X_sc256[(ulong)t1*8UL+(ulong)g]*vp_scale;
            const float xs2 = X_sc256[(ulong)t2*8UL+(ulong)g]*vp_scale, xs3 = X_sc256[(ulong)t3*8UL+(ulong)g]*vp_scale;

            #define _S10_4_WORD(QL, QH, QHS, COFF, ACC) { \
                const uint4 x0 = X_q8[(ulong)t0*128UL+cb+(COFF)], x1 = X_q8[(ulong)t1*128UL+cb+(COFF)]; \
                const uint4 x2 = X_q8[(ulong)t2*128UL+cb+(COFF)], x3 = X_q8[(ulong)t3*128UL+cb+(COFF)]; \
                { const uint w = s_lut[( (QL)        & 0xFFu) | ((((QH) >> ((QHS)+0)) & 3u) << 8)]; ACC.s0=xelp_dp4a(w,x0.x,ACC.s0); ACC.s1=xelp_dp4a(w,x1.x,ACC.s1); ACC.s2=xelp_dp4a(w,x2.x,ACC.s2); ACC.s3=xelp_dp4a(w,x3.x,ACC.s3); } \
                { const uint w = s_lut[(((QL) >>  8) & 0xFFu) | ((((QH) >> ((QHS)+2)) & 3u) << 8)]; ACC.s0=xelp_dp4a(w,x0.y,ACC.s0); ACC.s1=xelp_dp4a(w,x1.y,ACC.s1); ACC.s2=xelp_dp4a(w,x2.y,ACC.s2); ACC.s3=xelp_dp4a(w,x3.y,ACC.s3); } \
                { const uint w = s_lut[(((QL) >> 16) & 0xFFu) | ((((QH) >> ((QHS)+4)) & 3u) << 8)]; ACC.s0=xelp_dp4a(w,x0.z,ACC.s0); ACC.s1=xelp_dp4a(w,x1.z,ACC.s1); ACC.s2=xelp_dp4a(w,x2.z,ACC.s2); ACC.s3=xelp_dp4a(w,x3.z,ACC.s3); } \
                { const uint w = s_lut[(((QL) >> 24) & 0xFFu) | ((((QH) >> ((QHS)+6)) & 3u) << 8)]; ACC.s0=xelp_dp4a(w,x0.w,ACC.s0); ACC.s1=xelp_dp4a(w,x1.w,ACC.s1); ACC.s2=xelp_dp4a(w,x2.w,ACC.s2); ACC.s3=xelp_dp4a(w,x3.w,ACC.s3); } }
            {
                int4 s_acc = (int4)(0);
                __attribute__((opencl_unroll_hint(1)))
                for (int c = 0; c < 4; ++c) {
                    const ulong cb = (ulong)(g * 16 + c * 4);
                    const __global uint * gp = g_qs + (ulong)(g * 4 + c) * 80UL;
                    const uint4 qlo = intel_sub_group_block_read4(gp);
                    const uint  qhi = intel_sub_group_block_read(gp + 64UL);
                    _S10_4_WORD(qlo.x, qhi,  0, 0UL, s_acc) _S10_4_WORD(qlo.y, qhi,  8, 1UL, s_acc)
                    _S10_4_WORD(qlo.z, qhi, 16, 2UL, s_acc) _S10_4_WORD(qlo.w, qhi, 24, 3UL, s_acc)
                }
                vg.s0=fma(dg*xs0,(float)s_acc.s0,vg.s0); vg.s1=fma(dg*xs1,(float)s_acc.s1,vg.s1);
                vg.s2=fma(dg*xs2,(float)s_acc.s2,vg.s2); vg.s3=fma(dg*xs3,(float)s_acc.s3,vg.s3);
            }
            {
                int4 s_acc = (int4)(0);
                __attribute__((opencl_unroll_hint(1)))
                for (int c = 0; c < 4; ++c) {
                    const ulong cb = (ulong)(g * 16 + c * 4);
                    const __global uint * up = u_qs + (ulong)(g * 4 + c) * 80UL;
                    const uint4 qlo = intel_sub_group_block_read4(up);
                    const uint  qhi = intel_sub_group_block_read(up + 64UL);
                    _S10_4_WORD(qlo.x, qhi,  0, 0UL, s_acc) _S10_4_WORD(qlo.y, qhi,  8, 1UL, s_acc)
                    _S10_4_WORD(qlo.z, qhi, 16, 2UL, s_acc) _S10_4_WORD(qlo.w, qhi, 24, 3UL, s_acc)
                }
                vu.s0=fma(du*xs0,(float)s_acc.s0,vu.s0); vu.s1=fma(du*xs1,(float)s_acc.s1,vu.s1);
                vu.s2=fma(du*xs2,(float)s_acc.s2,vu.s2); vu.s3=fma(du*xs3,(float)s_acc.s3,vu.s3);
            }
            #undef _S10_4_WORD
        }
        H_mid[(ulong)(p0+0)*512UL+(ulong)row] = xelp_silu(vg.s0) * vu.s0;
        H_mid[(ulong)(p0+1)*512UL+(ulong)row] = xelp_silu(vg.s1) * vu.s1;
        if (pcnt>2) H_mid[(ulong)(p0+2)*512UL+(ulong)row] = xelp_silu(vg.s2) * vu.s2;
        if (pcnt>3) H_mid[(ulong)(p0+3)*512UL+(ulong)row] = xelp_silu(vg.s3) * vu.s3;
        return;
    }

    for (int bk = 0; bk < pcnt; bk += 8) {
        const int rem = pcnt - bk;
        const int t0 = pair_tok[p0 + bk + 0];
        const int t1 = (rem > 1) ? pair_tok[p0 + bk + 1] : t0;
        const int t2 = (rem > 2) ? pair_tok[p0 + bk + 2] : t0;
        const int t3 = (rem > 3) ? pair_tok[p0 + bk + 3] : t0;
        const int t4 = (rem > 4) ? pair_tok[p0 + bk + 4] : t0;
        const int t5 = (rem > 5) ? pair_tok[p0 + bk + 5] : t0;
        const int t6 = (rem > 6) ? pair_tok[p0 + bk + 6] : t0;
        const int t7 = (rem > 7) ? pair_tok[p0 + bk + 7] : t0;

        float8 vg = (float8)(0.0f), vu = (float8)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int g = 0; g < 8; ++g) {
            const float dg = convert_float(g_sc[g * 16]);
            const float du = convert_float(u_sc[g * 16]);
            const float xs0 = X_sc256[(ulong)t0*8UL+(ulong)g]*vp_scale, xs1 = X_sc256[(ulong)t1*8UL+(ulong)g]*vp_scale;
            const float xs2 = X_sc256[(ulong)t2*8UL+(ulong)g]*vp_scale, xs3 = X_sc256[(ulong)t3*8UL+(ulong)g]*vp_scale;
            const float xs4 = X_sc256[(ulong)t4*8UL+(ulong)g]*vp_scale, xs5 = X_sc256[(ulong)t5*8UL+(ulong)g]*vp_scale;
            const float xs6 = X_sc256[(ulong)t6*8UL+(ulong)g]*vp_scale, xs7 = X_sc256[(ulong)t7*8UL+(ulong)g]*vp_scale;

            #define _S10_8_WORD(QL, QH, QHS, COFF, ACC) { \
                const uint4 x0=X_q8[(ulong)t0*128UL+cb+(COFF)], x1=X_q8[(ulong)t1*128UL+cb+(COFF)]; \
                const uint4 x2=X_q8[(ulong)t2*128UL+cb+(COFF)], x3=X_q8[(ulong)t3*128UL+cb+(COFF)]; \
                const uint4 x4=X_q8[(ulong)t4*128UL+cb+(COFF)], x5=X_q8[(ulong)t5*128UL+cb+(COFF)]; \
                const uint4 x6=X_q8[(ulong)t6*128UL+cb+(COFF)], x7=X_q8[(ulong)t7*128UL+cb+(COFF)]; \
                { const uint w = s_lut[( (QL)        & 0xFFu) | ((((QH) >> ((QHS)+0)) & 3u) << 8)]; \
                  ACC.s0=xelp_dp4a(w,x0.x,ACC.s0); ACC.s1=xelp_dp4a(w,x1.x,ACC.s1); ACC.s2=xelp_dp4a(w,x2.x,ACC.s2); ACC.s3=xelp_dp4a(w,x3.x,ACC.s3); \
                  ACC.s4=xelp_dp4a(w,x4.x,ACC.s4); ACC.s5=xelp_dp4a(w,x5.x,ACC.s5); ACC.s6=xelp_dp4a(w,x6.x,ACC.s6); ACC.s7=xelp_dp4a(w,x7.x,ACC.s7); } \
                { const uint w = s_lut[(((QL) >>  8) & 0xFFu) | ((((QH) >> ((QHS)+2)) & 3u) << 8)]; \
                  ACC.s0=xelp_dp4a(w,x0.y,ACC.s0); ACC.s1=xelp_dp4a(w,x1.y,ACC.s1); ACC.s2=xelp_dp4a(w,x2.y,ACC.s2); ACC.s3=xelp_dp4a(w,x3.y,ACC.s3); \
                  ACC.s4=xelp_dp4a(w,x4.y,ACC.s4); ACC.s5=xelp_dp4a(w,x5.y,ACC.s5); ACC.s6=xelp_dp4a(w,x6.y,ACC.s6); ACC.s7=xelp_dp4a(w,x7.y,ACC.s7); } \
                { const uint w = s_lut[(((QL) >> 16) & 0xFFu) | ((((QH) >> ((QHS)+4)) & 3u) << 8)]; \
                  ACC.s0=xelp_dp4a(w,x0.z,ACC.s0); ACC.s1=xelp_dp4a(w,x1.z,ACC.s1); ACC.s2=xelp_dp4a(w,x2.z,ACC.s2); ACC.s3=xelp_dp4a(w,x3.z,ACC.s3); \
                  ACC.s4=xelp_dp4a(w,x4.z,ACC.s4); ACC.s5=xelp_dp4a(w,x5.z,ACC.s5); ACC.s6=xelp_dp4a(w,x6.z,ACC.s6); ACC.s7=xelp_dp4a(w,x7.z,ACC.s7); } \
                { const uint w = s_lut[(((QL) >> 24) & 0xFFu) | ((((QH) >> ((QHS)+6)) & 3u) << 8)]; \
                  ACC.s0=xelp_dp4a(w,x0.w,ACC.s0); ACC.s1=xelp_dp4a(w,x1.w,ACC.s1); ACC.s2=xelp_dp4a(w,x2.w,ACC.s2); ACC.s3=xelp_dp4a(w,x3.w,ACC.s3); \
                  ACC.s4=xelp_dp4a(w,x4.w,ACC.s4); ACC.s5=xelp_dp4a(w,x5.w,ACC.s5); ACC.s6=xelp_dp4a(w,x6.w,ACC.s6); ACC.s7=xelp_dp4a(w,x7.w,ACC.s7); } }
            {
                int8 s_acc = (int8)(0);
                __attribute__((opencl_unroll_hint(1)))
                for (int c = 0; c < 4; ++c) {
                    const ulong cb = (ulong)(g * 16 + c * 4);
                    const __global uint * gp = g_qs + (ulong)(g * 4 + c) * 80UL;
                    const uint4 qlo = intel_sub_group_block_read4(gp);
                    const uint  qhi = intel_sub_group_block_read(gp + 64UL);
                    _S10_8_WORD(qlo.x, qhi,  0, 0UL, s_acc) _S10_8_WORD(qlo.y, qhi,  8, 1UL, s_acc)
                    _S10_8_WORD(qlo.z, qhi, 16, 2UL, s_acc) _S10_8_WORD(qlo.w, qhi, 24, 3UL, s_acc)
                }
                vg.s0=fma(dg*xs0,(float)s_acc.s0,vg.s0); vg.s1=fma(dg*xs1,(float)s_acc.s1,vg.s1);
                vg.s2=fma(dg*xs2,(float)s_acc.s2,vg.s2); vg.s3=fma(dg*xs3,(float)s_acc.s3,vg.s3);
                vg.s4=fma(dg*xs4,(float)s_acc.s4,vg.s4); vg.s5=fma(dg*xs5,(float)s_acc.s5,vg.s5);
                vg.s6=fma(dg*xs6,(float)s_acc.s6,vg.s6); vg.s7=fma(dg*xs7,(float)s_acc.s7,vg.s7);
            }
            {
                int8 s_acc = (int8)(0);
                __attribute__((opencl_unroll_hint(1)))
                for (int c = 0; c < 4; ++c) {
                    const ulong cb = (ulong)(g * 16 + c * 4);
                    const __global uint * up = u_qs + (ulong)(g * 4 + c) * 80UL;
                    const uint4 qlo = intel_sub_group_block_read4(up);
                    const uint  qhi = intel_sub_group_block_read(up + 64UL);
                    _S10_8_WORD(qlo.x, qhi,  0, 0UL, s_acc) _S10_8_WORD(qlo.y, qhi,  8, 1UL, s_acc)
                    _S10_8_WORD(qlo.z, qhi, 16, 2UL, s_acc) _S10_8_WORD(qlo.w, qhi, 24, 3UL, s_acc)
                }
                vu.s0=fma(du*xs0,(float)s_acc.s0,vu.s0); vu.s1=fma(du*xs1,(float)s_acc.s1,vu.s1);
                vu.s2=fma(du*xs2,(float)s_acc.s2,vu.s2); vu.s3=fma(du*xs3,(float)s_acc.s3,vu.s3);
                vu.s4=fma(du*xs4,(float)s_acc.s4,vu.s4); vu.s5=fma(du*xs5,(float)s_acc.s5,vu.s5);
                vu.s6=fma(du*xs6,(float)s_acc.s6,vu.s6); vu.s7=fma(du*xs7,(float)s_acc.s7,vu.s7);
            }
            #undef _S10_8_WORD
        }
        H_mid[(ulong)(p0+bk+0)*512UL+(ulong)row] = xelp_silu(vg.s0) * vu.s0;
        if (rem>1) H_mid[(ulong)(p0+bk+1)*512UL+(ulong)row] = xelp_silu(vg.s1) * vu.s1;
        if (rem>2) H_mid[(ulong)(p0+bk+2)*512UL+(ulong)row] = xelp_silu(vg.s2) * vu.s2;
        if (rem>3) H_mid[(ulong)(p0+bk+3)*512UL+(ulong)row] = xelp_silu(vg.s3) * vu.s3;
        if (rem>4) H_mid[(ulong)(p0+bk+4)*512UL+(ulong)row] = xelp_silu(vg.s4) * vu.s4;
        if (rem>5) H_mid[(ulong)(p0+bk+5)*512UL+(ulong)row] = xelp_silu(vg.s5) * vu.s5;
        if (rem>6) H_mid[(ulong)(p0+bk+6)*512UL+(ulong)row] = xelp_silu(vg.s6) * vu.s6;
        if (rem>7) H_mid[(ulong)(p0+bk+7)*512UL+(ulong)row] = xelp_silu(vg.s7) * vu.s7;
    }
}

// ============================================================================
// 5. MoE DN VQ4D-S10 (dtype=25, 16-lane SoA 4+1, 4 KiB u32 SLM LUT, Non-Sat DP4A!)
//    Reads flat H_q8_flat [N*8, 128] int32 directly (0 padding!)
//    Groups: (16, max_u, 1), Local: (128, 1, 1) [8 x SIMD16 = 128 rows/WG]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void xelp_moe_dn_vq4d_s10_dedup(
        const __global uchar * restrict W_dn,          // [256 * 335,872 B] 16-lane SoA (4+1)
        const __global int   * restrict d_n_uniq,
        const __global int   * restrict uniq_exp_id,
        const __global int   * restrict uniq_pair_off,
        const __global int   * restrict uniq_pair_cnt,
        const __global float * restrict pair_w,
        const __global int   * restrict H_q8_flat,     // [N*8, 128] int32
        const __global float * restrict H_sc,          // [N*8, 2]
        __global float       * restrict Y_pairs,       // [N*8, 2048]
        float vp_scale) {
    const int u_idx = (int)get_group_id(1);
    if (u_idx >= d_n_uniq[0]) return;

    __local uint s_lut[1024]; // 4 KiB SLM
    {
        const uint lid = (uint)get_local_id(0);
        for (uint i = lid; i < 1024u; i += 128u) {
            const uint sh = i & 63u, sm = i >> 6;
            s_lut[i] = xelp_vq4d_pack_signed4(
                XELP_VQ4D_S10_SH[sh][0], XELP_VQ4D_S10_SH[sh][1],
                XELP_VQ4D_S10_SH[sh][2], XELP_VQ4D_S10_SH[sh][3], sm);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int sg    = (int)get_sub_group_id();
    const int sgl   = (int)get_sub_group_local_id();
    const int blk16 = (int)get_group_id(0) * 8 + sg;
    const int row   = blk16 * 16 + sgl;

    const int eid  = uniq_exp_id[u_idx];
    const int p0   = uniq_pair_off[u_idx];
    const int pcnt = uniq_pair_cnt[u_idx];

    const __global uchar * base = W_dn + (ulong)eid * 335872UL;
    const __global uint  * qs   = (const __global uint *)base + (ulong)blk16 * 8UL * 80UL;
    const __global half  * sc   = (const __global half *)(base + 327680UL) + (ulong)blk16 * 32UL + (ulong)sgl;
    const __global uint4 * H4   = (const __global uint4 *)H_q8_flat;

    if (pcnt == 1) {
        const __global uint4 * hp = H4 + (ulong)p0 * 32UL;
        float acc = 0.0f;
        __attribute__((opencl_unroll_hint(1)))
        for (int grp = 0; grp < 2; ++grp) {
            const float dw = convert_float(sc[grp * 16]);
            int s = 0;
            __attribute__((opencl_unroll_hint(1)))
            for (int c = 0; c < 4; ++c) {
                const __global uint * qp = qs + (ulong)(grp * 4 + c) * 80UL;
                const uint4 qlo = intel_sub_group_block_read4(qp);
                const uint  qhi = intel_sub_group_block_read(qp + 64UL);
                const __global uint4 * xp = hp + grp * 16 + c * 4;
                #define _DNP1(QL, QHS, IDX) { const uint4 x = xp[IDX]; \
                    s = xelp_dp4a(s_lut[( (QL)        & 0xFFu) | (((qhi >> ((QHS)+0)) & 3u) << 8)], x.x, s); \
                    s = xelp_dp4a(s_lut[(((QL) >>  8) & 0xFFu) | (((qhi >> ((QHS)+2)) & 3u) << 8)], x.y, s); \
                    s = xelp_dp4a(s_lut[(((QL) >> 16) & 0xFFu) | (((qhi >> ((QHS)+4)) & 3u) << 8)], x.z, s); \
                    s = xelp_dp4a(s_lut[(((QL) >> 24) & 0xFFu) | (((qhi >> ((QHS)+6)) & 3u) << 8)], x.w, s); }
                _DNP1(qlo.x,  0, 0) _DNP1(qlo.y,  8, 1) _DNP1(qlo.z, 16, 2) _DNP1(qlo.w, 24, 3)
                #undef _DNP1
            }
            acc = fma(dw * (H_sc[(ulong)p0 * 2UL + (ulong)grp] * vp_scale), (float)s, acc);
        }
        Y_pairs[(ulong)p0 * 2048UL + (ulong)row] = pair_w[p0] * acc;
        return;
    }

    if (pcnt <= 4) {
        const int pid0 = p0 + 0;
        const int pid1 = p0 + 1;
        const int pid2 = (pcnt > 2) ? (p0 + 2) : pid0;
        const int pid3 = (pcnt > 3) ? (p0 + 3) : pid0;

        float4 acc = (float4)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int grp = 0; grp < 2; ++grp) {
            const float dw = convert_float(sc[grp * 16]);
            int4 s = (int4)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int c = 0; c < 4; ++c) {
                const __global uint * qp = qs + (ulong)(grp * 4 + c) * 80UL;
                const uint4 qlo = intel_sub_group_block_read4(qp);
                const uint  qhi = intel_sub_group_block_read(qp + 64UL);
                const ulong cb  = (ulong)(grp * 16 + c * 4);
                #define _DNP4W(QL, QHS, COFF) { \
                    const uint4 x0=H4[(ulong)pid0*32UL+cb+(COFF)], x1=H4[(ulong)pid1*32UL+cb+(COFF)]; \
                    const uint4 x2=H4[(ulong)pid2*32UL+cb+(COFF)], x3=H4[(ulong)pid3*32UL+cb+(COFF)]; \
                    { const uint w=s_lut[( (QL)        & 0xFFu) | (((qhi >> ((QHS)+0)) & 3u) << 8)]; s.s0=xelp_dp4a(w,x0.x,s.s0); s.s1=xelp_dp4a(w,x1.x,s.s1); s.s2=xelp_dp4a(w,x2.x,s.s2); s.s3=xelp_dp4a(w,x3.x,s.s3); } \
                    { const uint w=s_lut[(((QL) >>  8) & 0xFFu) | (((qhi >> ((QHS)+2)) & 3u) << 8)]; s.s0=xelp_dp4a(w,x0.y,s.s0); s.s1=xelp_dp4a(w,x1.y,s.s1); s.s2=xelp_dp4a(w,x2.y,s.s2); s.s3=xelp_dp4a(w,x3.y,s.s3); } \
                    { const uint w=s_lut[(((QL) >> 16) & 0xFFu) | (((qhi >> ((QHS)+4)) & 3u) << 8)]; s.s0=xelp_dp4a(w,x0.z,s.s0); s.s1=xelp_dp4a(w,x1.z,s.s1); s.s2=xelp_dp4a(w,x2.z,s.s2); s.s3=xelp_dp4a(w,x3.z,s.s3); } \
                    { const uint w=s_lut[(((QL) >> 24) & 0xFFu) | (((qhi >> ((QHS)+6)) & 3u) << 8)]; s.s0=xelp_dp4a(w,x0.w,s.s0); s.s1=xelp_dp4a(w,x1.w,s.s1); s.s2=xelp_dp4a(w,x2.w,s.s2); s.s3=xelp_dp4a(w,x3.w,s.s3); } }
                _DNP4W(qlo.x,  0, 0UL) _DNP4W(qlo.y,  8, 1UL)
                _DNP4W(qlo.z, 16, 2UL) _DNP4W(qlo.w, 24, 3UL)
                #undef _DNP4W
            }
            acc.s0 = fma(dw * (H_sc[(ulong)pid0*2UL+(ulong)grp]*vp_scale), (float)s.s0, acc.s0);
            acc.s1 = fma(dw * (H_sc[(ulong)pid1*2UL+(ulong)grp]*vp_scale), (float)s.s1, acc.s1);
            acc.s2 = fma(dw * (H_sc[(ulong)pid2*2UL+(ulong)grp]*vp_scale), (float)s.s2, acc.s2);
            acc.s3 = fma(dw * (H_sc[(ulong)pid3*2UL+(ulong)grp]*vp_scale), (float)s.s3, acc.s3);
        }
        Y_pairs[(ulong)pid0*2048UL+(ulong)row] = pair_w[pid0] * acc.s0;
        Y_pairs[(ulong)pid1*2048UL+(ulong)row] = pair_w[pid1] * acc.s1;
        if (pcnt>2) Y_pairs[(ulong)pid2*2048UL+(ulong)row] = pair_w[pid2] * acc.s2;
        if (pcnt>3) Y_pairs[(ulong)pid3*2048UL+(ulong)row] = pair_w[pid3] * acc.s3;
        return;
    }

    for (int bk = 0; bk < pcnt; bk += 8) {
        const int rem  = pcnt - bk;
        const int pid0 = p0 + bk + 0;
        const int pid1 = (rem > 1) ? (p0 + bk + 1) : pid0;
        const int pid2 = (rem > 2) ? (p0 + bk + 2) : pid0;
        const int pid3 = (rem > 3) ? (p0 + bk + 3) : pid0;
        const int pid4 = (rem > 4) ? (p0 + bk + 4) : pid0;
        const int pid5 = (rem > 5) ? (p0 + bk + 5) : pid0;
        const int pid6 = (rem > 6) ? (p0 + bk + 6) : pid0;
        const int pid7 = (rem > 7) ? (p0 + bk + 7) : pid0;

        float8 acc = (float8)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int grp = 0; grp < 2; ++grp) {
            const float dw = convert_float(sc[grp * 16]);
            int8 s = (int8)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int c = 0; c < 4; ++c) {
                const __global uint * qp = qs + (ulong)(grp * 4 + c) * 80UL;
                const uint4 qlo = intel_sub_group_block_read4(qp);
                const uint  qhi = intel_sub_group_block_read(qp + 64UL);
                const ulong cb  = (ulong)(grp * 16 + c * 4);
                #define _DNP8W(QL, QHS, COFF) { \
                    const uint4 x0=H4[(ulong)pid0*32UL+cb+(COFF)], x1=H4[(ulong)pid1*32UL+cb+(COFF)]; \
                    const uint4 x2=H4[(ulong)pid2*32UL+cb+(COFF)], x3=H4[(ulong)pid3*32UL+cb+(COFF)]; \
                    const uint4 x4=H4[(ulong)pid4*32UL+cb+(COFF)], x5=H4[(ulong)pid5*32UL+cb+(COFF)]; \
                    const uint4 x6=H4[(ulong)pid6*32UL+cb+(COFF)], x7=H4[(ulong)pid7*32UL+cb+(COFF)]; \
                    { const uint w=s_lut[( (QL)        & 0xFFu) | (((qhi >> ((QHS)+0)) & 3u) << 8)]; \
                      s.s0=xelp_dp4a(w,x0.x,s.s0); s.s1=xelp_dp4a(w,x1.x,s.s1); s.s2=xelp_dp4a(w,x2.x,s.s2); s.s3=xelp_dp4a(w,x3.x,s.s3); \
                      s.s4=xelp_dp4a(w,x4.x,s.s4); s.s5=xelp_dp4a(w,x5.x,s.s5); s.s6=xelp_dp4a(w,x6.x,s.s6); s.s7=xelp_dp4a(w,x7.x,s.s7); } \
                    { const uint w=s_lut[(((QL) >>  8) & 0xFFu) | (((qhi >> ((QHS)+2)) & 3u) << 8)]; \
                      s.s0=xelp_dp4a(w,x0.y,s.s0); s.s1=xelp_dp4a(w,x1.y,s.s1); s.s2=xelp_dp4a(w,x2.y,s.s2); s.s3=xelp_dp4a(w,x3.y,s.s3); \
                      s.s4=xelp_dp4a(w,x4.y,s.s4); s.s5=xelp_dp4a(w,x5.y,s.s5); s.s6=xelp_dp4a(w,x6.y,s.s6); s.s7=xelp_dp4a(w,x7.y,s.s7); } \
                    { const uint w=s_lut[(((QL) >> 16) & 0xFFu) | (((qhi >> ((QHS)+4)) & 3u) << 8)]; \
                      s.s0=xelp_dp4a(w,x0.z,s.s0); s.s1=xelp_dp4a(w,x1.z,s.s1); s.s2=xelp_dp4a(w,x2.z,s.s2); s.s3=xelp_dp4a(w,x3.z,s.s3); \
                      s.s4=xelp_dp4a(w,x4.z,s.s4); s.s5=xelp_dp4a(w,x5.z,s.s5); s.s6=xelp_dp4a(w,x6.z,s.s6); s.s7=xelp_dp4a(w,x7.z,s.s7); } \
                    { const uint w=s_lut[(((QL) >> 24) & 0xFFu) | (((qhi >> ((QHS)+6)) & 3u) << 8)]; \
                      s.s0=xelp_dp4a(w,x0.w,s.s0); s.s1=xelp_dp4a(w,x1.w,s.s1); s.s2=xelp_dp4a(w,x2.w,s.s2); s.s3=xelp_dp4a(w,x3.w,s.s3); \
                      s.s4=xelp_dp4a(w,x4.w,s.s4); s.s5=xelp_dp4a(w,x5.w,s.s5); s.s6=xelp_dp4a(w,x6.w,s.s6); s.s7=xelp_dp4a(w,x7.w,s.s7); } }
                _DNP8W(qlo.x,  0, 0UL) _DNP8W(qlo.y,  8, 1UL)
                _DNP8W(qlo.z, 16, 2UL) _DNP8W(qlo.w, 24, 3UL)
                #undef _DNP8W
            }
            acc.s0=fma(dw*(H_sc[(ulong)pid0*2UL+(ulong)grp]*vp_scale),(float)s.s0,acc.s0);
            acc.s1=fma(dw*(H_sc[(ulong)pid1*2UL+(ulong)grp]*vp_scale),(float)s.s1,acc.s1);
            acc.s2=fma(dw*(H_sc[(ulong)pid2*2UL+(ulong)grp]*vp_scale),(float)s.s2,acc.s2);
            acc.s3=fma(dw*(H_sc[(ulong)pid3*2UL+(ulong)grp]*vp_scale),(float)s.s3,acc.s3);
            acc.s4=fma(dw*(H_sc[(ulong)pid4*2UL+(ulong)grp]*vp_scale),(float)s.s4,acc.s4);
            acc.s5=fma(dw*(H_sc[(ulong)pid5*2UL+(ulong)grp]*vp_scale),(float)s.s5,acc.s5);
            acc.s6=fma(dw*(H_sc[(ulong)pid6*2UL+(ulong)grp]*vp_scale),(float)s.s6,acc.s6);
            acc.s7=fma(dw*(H_sc[(ulong)pid7*2UL+(ulong)grp]*vp_scale),(float)s.s7,acc.s7);
        }
        Y_pairs[(ulong)pid0*2048UL+(ulong)row] = pair_w[pid0] * acc.s0;
        if (rem>1) Y_pairs[(ulong)pid1*2048UL+(ulong)row] = pair_w[pid1] * acc.s1;
        if (rem>2) Y_pairs[(ulong)pid2*2048UL+(ulong)row] = pair_w[pid2] * acc.s2;
        if (rem>3) Y_pairs[(ulong)pid3*2048UL+(ulong)row] = pair_w[pid3] * acc.s3;
        if (rem>4) Y_pairs[(ulong)pid4*2048UL+(ulong)row] = pair_w[pid4] * acc.s4;
        if (rem>5) Y_pairs[(ulong)pid5*2048UL+(ulong)row] = pair_w[pid5] * acc.s5;
        if (rem>6) Y_pairs[(ulong)pid6*2048UL+(ulong)row] = pair_w[pid6] * acc.s6;
        if (rem>7) Y_pairs[(ulong)pid7*2048UL+(ulong)row] = pair_w[pid7] * acc.s7;
    }
}

// ============================================================================
// 6. Deterministic MoE Top-8 Pair Reduction (zero atomicAdd -> 0.000e+00 parity!)
//    Groups: (8, N, 1), Local: (256, 1, 1) [16 x SIMD16]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xelp_moe_reduce_det(
        const __global float * restrict Y_pairs,     // [N*8, 2048]
        const __global int   * restrict tok_pair_id, // [N, 8]
        __global float       * restrict out) {       // [N, 2048]
    const int d   = (int)get_group_id(0) * 256 + (int)get_local_id(0);
    const int tok = (int)get_group_id(1);
    const __global int * tp = tok_pair_id + (ulong)tok * 8UL;
    float s = 0.0f;
    s += Y_pairs[(ulong)tp[0] * 2048UL + (ulong)d];
    s += Y_pairs[(ulong)tp[1] * 2048UL + (ulong)d];
    s += Y_pairs[(ulong)tp[2] * 2048UL + (ulong)d];
    s += Y_pairs[(ulong)tp[3] * 2048UL + (ulong)d];
    s += Y_pairs[(ulong)tp[4] * 2048UL + (ulong)d];
    s += Y_pairs[(ulong)tp[5] * 2048UL + (ulong)d];
    s += Y_pairs[(ulong)tp[6] * 2048UL + (ulong)d];
    s += Y_pairs[(ulong)tp[7] * 2048UL + (ulong)d];
    out[(ulong)tok * 2048UL + (ulong)d] = s;
}

// ============================================================================
// 7. UHD 770 NATIVE ZERO-SLM PURE-BITWISE SIMD8 MoE KERNELS (.quma v3!)
//    Silicon-Proven on 1.60 GiB Cold Pool (42.27 GB/s Ceiling, ZERO SLM, ZERO Barriers!):
//      - dtype=30 (2B_SHIFT_G256) : 38.74 GB/s (91.7%), 150.3 GWts/s NT=1, 93.3 GWts/s NT=8
//      - dtype=31 (INT3_2P1_G256) : 40.86 GB/s (96.7%), 106.8 GWts/s NT=1, 14.21 dB REAL BF16
//      - dtype=32 (W4_SYM_G256)   : 40.71 GB/s (96.3%) NT=1 & 39.10 GB/s (92.5%) NT=8, 19.66 dB!
//    All 6 kernels include dedicated pcnt==1, pcnt==2, pcnt<=4, and pcnt>=5 (bk+=8) fast paths!
//    GU Groups: (8, max_u, 1),  Local: (64, 1, 1) [8 x SIMD8 = 64 rows/WG -> 512 rows total]
//    DN Groups: (32, max_u, 1), Local: (64, 1, 1) [8 x SIMD8 = 64 rows/WG -> 2048 rows total]
// ============================================================================

#define XELP_MOE_STEP_1(A0,A1,A2,A3, XV, ACC) \
    ACC=xelp_dp4a(A0,(XV).x,ACC); ACC=xelp_dp4a(A1,(XV).y,ACC); ACC=xelp_dp4a(A2,(XV).z,ACC); ACC=xelp_dp4a(A3,(XV).w,ACC);

#define XELP_MOE_STEP_2(A0,A1,A2,A3, BASE, STR, T0, T1, XF, ACC) { \
    { const uint4 xv=(BASE)[(ulong)(T0)*(STR)+(XF)]; ACC.s0=xelp_dp4a(A0,xv.x,ACC.s0); ACC.s0=xelp_dp4a(A1,xv.y,ACC.s0); ACC.s0=xelp_dp4a(A2,xv.z,ACC.s0); ACC.s0=xelp_dp4a(A3,xv.w,ACC.s0); } \
    { const uint4 xv=(BASE)[(ulong)(T1)*(STR)+(XF)]; ACC.s1=xelp_dp4a(A0,xv.x,ACC.s1); ACC.s1=xelp_dp4a(A1,xv.y,ACC.s1); ACC.s1=xelp_dp4a(A2,xv.z,ACC.s1); ACC.s1=xelp_dp4a(A3,xv.w,ACC.s1); } }

#define XELP_MOE_STEP_4(A0,A1,A2,A3, BASE, STR, T0,T1,T2,T3, XF, ACC) { \
    { const uint4 xv=(BASE)[(ulong)(T0)*(STR)+(XF)]; ACC.s0=xelp_dp4a(A0,xv.x,ACC.s0); ACC.s0=xelp_dp4a(A1,xv.y,ACC.s0); ACC.s0=xelp_dp4a(A2,xv.z,ACC.s0); ACC.s0=xelp_dp4a(A3,xv.w,ACC.s0); } \
    { const uint4 xv=(BASE)[(ulong)(T1)*(STR)+(XF)]; ACC.s1=xelp_dp4a(A0,xv.x,ACC.s1); ACC.s1=xelp_dp4a(A1,xv.y,ACC.s1); ACC.s1=xelp_dp4a(A2,xv.z,ACC.s1); ACC.s1=xelp_dp4a(A3,xv.w,ACC.s1); } \
    { const uint4 xv=(BASE)[(ulong)(T2)*(STR)+(XF)]; ACC.s2=xelp_dp4a(A0,xv.x,ACC.s2); ACC.s2=xelp_dp4a(A1,xv.y,ACC.s2); ACC.s2=xelp_dp4a(A2,xv.z,ACC.s2); ACC.s2=xelp_dp4a(A3,xv.w,ACC.s2); } \
    { const uint4 xv=(BASE)[(ulong)(T3)*(STR)+(XF)]; ACC.s3=xelp_dp4a(A0,xv.x,ACC.s3); ACC.s3=xelp_dp4a(A1,xv.y,ACC.s3); ACC.s3=xelp_dp4a(A2,xv.z,ACC.s3); ACC.s3=xelp_dp4a(A3,xv.w,ACC.s3); } }

#define XELP_MOE_STEP_8(A0,A1,A2,A3, BASE, STR, T0,T1,T2,T3,T4,T5,T6,T7, XF, ACC) { \
    { const uint4 xv=(BASE)[(ulong)(T0)*(STR)+(XF)]; ACC.s0=xelp_dp4a(A0,xv.x,ACC.s0); ACC.s0=xelp_dp4a(A1,xv.y,ACC.s0); ACC.s0=xelp_dp4a(A2,xv.z,ACC.s0); ACC.s0=xelp_dp4a(A3,xv.w,ACC.s0); } \
    { const uint4 xv=(BASE)[(ulong)(T1)*(STR)+(XF)]; ACC.s1=xelp_dp4a(A0,xv.x,ACC.s1); ACC.s1=xelp_dp4a(A1,xv.y,ACC.s1); ACC.s1=xelp_dp4a(A2,xv.z,ACC.s1); ACC.s1=xelp_dp4a(A3,xv.w,ACC.s1); } \
    { const uint4 xv=(BASE)[(ulong)(T2)*(STR)+(XF)]; ACC.s2=xelp_dp4a(A0,xv.x,ACC.s2); ACC.s2=xelp_dp4a(A1,xv.y,ACC.s2); ACC.s2=xelp_dp4a(A2,xv.z,ACC.s2); ACC.s2=xelp_dp4a(A3,xv.w,ACC.s2); } \
    { const uint4 xv=(BASE)[(ulong)(T3)*(STR)+(XF)]; ACC.s3=xelp_dp4a(A0,xv.x,ACC.s3); ACC.s3=xelp_dp4a(A1,xv.y,ACC.s3); ACC.s3=xelp_dp4a(A2,xv.z,ACC.s3); ACC.s3=xelp_dp4a(A3,xv.w,ACC.s3); } \
    { const uint4 xv=(BASE)[(ulong)(T4)*(STR)+(XF)]; ACC.s4=xelp_dp4a(A0,xv.x,ACC.s4); ACC.s4=xelp_dp4a(A1,xv.y,ACC.s4); ACC.s4=xelp_dp4a(A2,xv.z,ACC.s4); ACC.s4=xelp_dp4a(A3,xv.w,ACC.s4); } \
    { const uint4 xv=(BASE)[(ulong)(T5)*(STR)+(XF)]; ACC.s5=xelp_dp4a(A0,xv.x,ACC.s5); ACC.s5=xelp_dp4a(A1,xv.y,ACC.s5); ACC.s5=xelp_dp4a(A2,xv.z,ACC.s5); ACC.s5=xelp_dp4a(A3,xv.w,ACC.s5); } \
    { const uint4 xv=(BASE)[(ulong)(T6)*(STR)+(XF)]; ACC.s6=xelp_dp4a(A0,xv.x,ACC.s6); ACC.s6=xelp_dp4a(A1,xv.y,ACC.s6); ACC.s6=xelp_dp4a(A2,xv.z,ACC.s6); ACC.s6=xelp_dp4a(A3,xv.w,ACC.s6); } \
    { const uint4 xv=(BASE)[(ulong)(T7)*(STR)+(XF)]; ACC.s7=xelp_dp4a(A0,xv.x,ACC.s7); ACC.s7=xelp_dp4a(A1,xv.y,ACC.s7); ACC.s7=xelp_dp4a(A2,xv.z,ACC.s7); ACC.s7=xelp_dp4a(A3,xv.w,ACC.s7); } }

// --- 7A. 2B_SHIFT_G256 (dtype=30): GU (540,672 B/exp) & DN (270,336 B/exp) ---
#define _U2B_UNPACK_AND_DO(W4, BODY_FN) { \
    { const uint a0=((W4).x&0xC0C0C0C0u)|0x20202020u, a1=(((W4).x<<2)&0xC0C0C0C0u)|0x20202020u, a2=(((W4).x<<4)&0xC0C0C0C0u)|0x20202020u, a3=(((W4).x<<6)&0xC0C0C0C0u)|0x20202020u; BODY_FN(a0,a1,a2,a3, 0UL) } \
    { const uint a0=((W4).y&0xC0C0C0C0u)|0x20202020u, a1=(((W4).y<<2)&0xC0C0C0C0u)|0x20202020u, a2=(((W4).y<<4)&0xC0C0C0C0u)|0x20202020u, a3=(((W4).y<<6)&0xC0C0C0C0u)|0x20202020u; BODY_FN(a0,a1,a2,a3, 1UL) } \
    { const uint a0=((W4).z&0xC0C0C0C0u)|0x20202020u, a1=(((W4).z<<2)&0xC0C0C0C0u)|0x20202020u, a2=(((W4).z<<4)&0xC0C0C0C0u)|0x20202020u, a3=(((W4).z<<6)&0xC0C0C0C0u)|0x20202020u; BODY_FN(a0,a1,a2,a3, 2UL) } \
    { const uint a0=((W4).w&0xC0C0C0C0u)|0x20202020u, a1=(((W4).w<<2)&0xC0C0C0C0u)|0x20202020u, a2=(((W4).w<<4)&0xC0C0C0C0u)|0x20202020u, a3=(((W4).w<<6)&0xC0C0C0C0u)|0x20202020u; BODY_FN(a0,a1,a2,a3, 3UL) } }

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_moe_gu_2b_shift_dedup(
        const __global uchar * restrict W_gu,
        const __global int   * restrict d_n_uniq,
        const __global int   * restrict uniq_exp_id,
        const __global int   * restrict uniq_pair_off,
        const __global int   * restrict uniq_pair_cnt,
        const __global int   * restrict pair_tok,
        const __global uint4 * restrict X_q8,
        const __global float * restrict X_sc256,
        __global float       * restrict H_mid,
        float vp_scale) {
    const int u_idx = (int)get_group_id(1);
    if (u_idx >= d_n_uniq[0]) return;
    const int blk8 = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int row  = blk8 * 8 + lane;
    const int eid  = uniq_exp_id[u_idx], p0 = uniq_pair_off[u_idx], pcnt = uniq_pair_cnt[u_idx];

    const __global uchar * base = W_gu + (ulong)eid * 540672UL;
    const __global uint  * g_qs = (const __global uint *)base + (ulong)(blk8 * 2 + 0) * 1024UL;
    const __global uint  * u_qs = (const __global uint *)base + (ulong)(blk8 * 2 + 1) * 1024UL;
    const __global half  * g_sc = (const __global half *)(base + 524288UL) + (ulong)(blk8 * 2 + 0) * 64UL + (ulong)lane;
    const __global half  * u_sc = (const __global half *)(base + 524288UL) + (ulong)(blk8 * 2 + 1) * 64UL + (ulong)lane;
    const float smul = vp_scale * 0.03125f;

    if (pcnt == 1) {
        const int tok0 = pair_tok[p0];
        const __global uint4 * xt0 = X_q8 + (ulong)tok0 * 128UL;
        const __global float * xs0 = X_sc256 + (ulong)tok0 * 8UL;
        float vg = 0.0f, vu = 0.0f;
        __attribute__((opencl_unroll_hint(1)))
        for (int g = 0; g < 8; ++g) {
            const float dg = convert_float(g_sc[g * 8]), du = convert_float(u_sc[g * 8]);
            int sgi = 0, sui = 0;
            __attribute__((opencl_unroll_hint(1)))
            for (int c = 0; c < 4; ++c) {
                const uint4 qg = intel_sub_group_block_read4(g_qs + (ulong)(g * 4 + c) * 32UL);
                const uint4 qu = intel_sub_group_block_read4(u_qs + (ulong)(g * 4 + c) * 32UL);
                const __global uint4 * xc = xt0 + g * 16 + c * 4;
                #define _B1G(a0,a1,a2,a3,I) { const uint4 xv=xc[I]; XELP_MOE_STEP_1(a0,a1,a2,a3,xv,sgi) }
                #define _B1U(a0,a1,a2,a3,I) { const uint4 xv=xc[I]; XELP_MOE_STEP_1(a0,a1,a2,a3,xv,sui) }
                _U2B_UNPACK_AND_DO(qg, _B1G)
                _U2B_UNPACK_AND_DO(qu, _B1U)
                #undef _B1G
                #undef _B1U
            }
            const float xs = xs0[g] * smul;
            vg = fma(dg * xs, (float)sgi, vg);
            vu = fma(du * xs, (float)sui, vu);
        }
        H_mid[(ulong)p0 * 512UL + (ulong)row] = xelp_silu(vg) * vu;
        return;
    }
    if (pcnt == 2) {
        const int t0 = pair_tok[p0 + 0], t1 = pair_tok[p0 + 1];
        float2 vg = (float2)(0.0f), vu = (float2)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int g = 0; g < 8; ++g) {
            const float dg = convert_float(g_sc[g * 8]), du = convert_float(u_sc[g * 8]);
            int2 sgi = (int2)(0), sui = (int2)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int c = 0; c < 4; ++c) {
                const ulong cb = (ulong)(g * 16 + c * 4);
                const uint4 qg = intel_sub_group_block_read4(g_qs + (ulong)(g * 4 + c) * 32UL);
                const uint4 qu = intel_sub_group_block_read4(u_qs + (ulong)(g * 4 + c) * 32UL);
                #define _B2G(a0,a1,a2,a3,I) XELP_MOE_STEP_2(a0,a1,a2,a3, X_q8, 128UL, t0, t1, cb+(I), sgi)
                #define _B2U(a0,a1,a2,a3,I) XELP_MOE_STEP_2(a0,a1,a2,a3, X_q8, 128UL, t0, t1, cb+(I), sui)
                _U2B_UNPACK_AND_DO(qg, _B2G)
                _U2B_UNPACK_AND_DO(qu, _B2U)
                #undef _B2G
                #undef _B2U
            }
            const float xs0 = X_sc256[(ulong)t0*8UL+(ulong)g]*smul, xs1 = X_sc256[(ulong)t1*8UL+(ulong)g]*smul;
            vg.s0=fma(dg*xs0,(float)sgi.s0,vg.s0); vg.s1=fma(dg*xs1,(float)sgi.s1,vg.s1);
            vu.s0=fma(du*xs0,(float)sui.s0,vu.s0); vu.s1=fma(du*xs1,(float)sui.s1,vu.s1);
        }
        H_mid[(ulong)(p0+0)*512UL+(ulong)row] = xelp_silu(vg.s0) * vu.s0;
        H_mid[(ulong)(p0+1)*512UL+(ulong)row] = xelp_silu(vg.s1) * vu.s1;
        return;
    }
    if (pcnt <= 4) {
        const int t0 = pair_tok[p0+0], t1 = pair_tok[p0+1], t2 = pair_tok[p0+2], t3 = (pcnt>3)?pair_tok[p0+3]:t0;
        float4 vg = (float4)(0.0f), vu = (float4)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int g = 0; g < 8; ++g) {
            const float dg = convert_float(g_sc[g*8]), du = convert_float(u_sc[g*8]);
            const float xs0=X_sc256[(ulong)t0*8UL+g]*smul, xs1=X_sc256[(ulong)t1*8UL+g]*smul, xs2=X_sc256[(ulong)t2*8UL+g]*smul, xs3=X_sc256[(ulong)t3*8UL+g]*smul;
            { int4 acc=(int4)(0); __attribute__((opencl_unroll_hint(1))) for (int c=0;c<4;++c) {
                const ulong cb=(ulong)(g*16+c*4); const uint4 q=intel_sub_group_block_read4(g_qs+(ulong)(g*4+c)*32UL);
                #define _B4(a0,a1,a2,a3,I) XELP_MOE_STEP_4(a0,a1,a2,a3, X_q8, 128UL, t0,t1,t2,t3, cb+(I), acc)
                _U2B_UNPACK_AND_DO(q, _B4)
                #undef _B4
              } vg.s0=fma(dg*xs0,(float)acc.s0,vg.s0); vg.s1=fma(dg*xs1,(float)acc.s1,vg.s1); vg.s2=fma(dg*xs2,(float)acc.s2,vg.s2); vg.s3=fma(dg*xs3,(float)acc.s3,vg.s3); }
            { int4 acc=(int4)(0); __attribute__((opencl_unroll_hint(1))) for (int c=0;c<4;++c) {
                const ulong cb=(ulong)(g*16+c*4); const uint4 q=intel_sub_group_block_read4(u_qs+(ulong)(g*4+c)*32UL);
                #define _B4(a0,a1,a2,a3,I) XELP_MOE_STEP_4(a0,a1,a2,a3, X_q8, 128UL, t0,t1,t2,t3, cb+(I), acc)
                _U2B_UNPACK_AND_DO(q, _B4)
                #undef _B4
              } vu.s0=fma(du*xs0,(float)acc.s0,vu.s0); vu.s1=fma(du*xs1,(float)acc.s1,vu.s1); vu.s2=fma(du*xs2,(float)acc.s2,vu.s2); vu.s3=fma(du*xs3,(float)acc.s3,vu.s3); }
        }
        H_mid[(ulong)(p0+0)*512UL+row]=xelp_silu(vg.s0)*vu.s0; H_mid[(ulong)(p0+1)*512UL+row]=xelp_silu(vg.s1)*vu.s1;
        H_mid[(ulong)(p0+2)*512UL+row]=xelp_silu(vg.s2)*vu.s2; if (pcnt>3) H_mid[(ulong)(p0+3)*512UL+row]=xelp_silu(vg.s3)*vu.s3;
        return;
    }
    for (int bk = 0; bk < pcnt; bk += 8) {
        const int rem = pcnt - bk;
        const int t0=pair_tok[p0+bk+0], t1=(rem>1)?pair_tok[p0+bk+1]:t0, t2=(rem>2)?pair_tok[p0+bk+2]:t0, t3=(rem>3)?pair_tok[p0+bk+3]:t0;
        const int t4=(rem>4)?pair_tok[p0+bk+4]:t0, t5=(rem>5)?pair_tok[p0+bk+5]:t0, t6=(rem>6)?pair_tok[p0+bk+6]:t0, t7=(rem>7)?pair_tok[p0+bk+7]:t0;
        float8 vg = (float8)(0.0f), vu = (float8)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int g = 0; g < 8; ++g) {
            const float dg=convert_float(g_sc[g*8]), du=convert_float(u_sc[g*8]);
            const float xs0=X_sc256[(ulong)t0*8UL+g]*smul, xs1=X_sc256[(ulong)t1*8UL+g]*smul, xs2=X_sc256[(ulong)t2*8UL+g]*smul, xs3=X_sc256[(ulong)t3*8UL+g]*smul;
            const float xs4=X_sc256[(ulong)t4*8UL+g]*smul, xs5=X_sc256[(ulong)t5*8UL+g]*smul, xs6=X_sc256[(ulong)t6*8UL+g]*smul, xs7=X_sc256[(ulong)t7*8UL+g]*smul;
            { int8 acc=(int8)(0); __attribute__((opencl_unroll_hint(1))) for (int c=0;c<4;++c) {
                const ulong cb=(ulong)(g*16+c*4); const uint4 q=intel_sub_group_block_read4(g_qs+(ulong)(g*4+c)*32UL);
                #define _B8(a0,a1,a2,a3,I) XELP_MOE_STEP_8(a0,a1,a2,a3, X_q8, 128UL, t0,t1,t2,t3,t4,t5,t6,t7, cb+(I), acc)
                _U2B_UNPACK_AND_DO(q, _B8)
                #undef _B8
              } vg.s0=fma(dg*xs0,(float)acc.s0,vg.s0); vg.s1=fma(dg*xs1,(float)acc.s1,vg.s1); vg.s2=fma(dg*xs2,(float)acc.s2,vg.s2); vg.s3=fma(dg*xs3,(float)acc.s3,vg.s3);
                vg.s4=fma(dg*xs4,(float)acc.s4,vg.s4); vg.s5=fma(dg*xs5,(float)acc.s5,vg.s5); vg.s6=fma(dg*xs6,(float)acc.s6,vg.s6); vg.s7=fma(dg*xs7,(float)acc.s7,vg.s7); }
            { int8 acc=(int8)(0); __attribute__((opencl_unroll_hint(1))) for (int c=0;c<4;++c) {
                const ulong cb=(ulong)(g*16+c*4); const uint4 q=intel_sub_group_block_read4(u_qs+(ulong)(g*4+c)*32UL);
                #define _B8(a0,a1,a2,a3,I) XELP_MOE_STEP_8(a0,a1,a2,a3, X_q8, 128UL, t0,t1,t2,t3,t4,t5,t6,t7, cb+(I), acc)
                _U2B_UNPACK_AND_DO(q, _B8)
                #undef _B8
              } vu.s0=fma(du*xs0,(float)acc.s0,vu.s0); vu.s1=fma(du*xs1,(float)acc.s1,vu.s1); vu.s2=fma(du*xs2,(float)acc.s2,vu.s2); vu.s3=fma(du*xs3,(float)acc.s3,vu.s3);
                vu.s4=fma(du*xs4,(float)acc.s4,vu.s4); vu.s5=fma(du*xs5,(float)acc.s5,vu.s5); vu.s6=fma(du*xs6,(float)acc.s6,vu.s6); vu.s7=fma(du*xs7,(float)acc.s7,vu.s7); }
        }
        H_mid[(ulong)(p0+bk+0)*512UL+row]=xelp_silu(vg.s0)*vu.s0;
        if (rem>1) H_mid[(ulong)(p0+bk+1)*512UL+row]=xelp_silu(vg.s1)*vu.s1;
        if (rem>2) H_mid[(ulong)(p0+bk+2)*512UL+row]=xelp_silu(vg.s2)*vu.s2;
        if (rem>3) H_mid[(ulong)(p0+bk+3)*512UL+row]=xelp_silu(vg.s3)*vu.s3;
        if (rem>4) H_mid[(ulong)(p0+bk+4)*512UL+row]=xelp_silu(vg.s4)*vu.s4;
        if (rem>5) H_mid[(ulong)(p0+bk+5)*512UL+row]=xelp_silu(vg.s5)*vu.s5;
        if (rem>6) H_mid[(ulong)(p0+bk+6)*512UL+row]=xelp_silu(vg.s6)*vu.s6;
        if (rem>7) H_mid[(ulong)(p0+bk+7)*512UL+row]=xelp_silu(vg.s7)*vu.s7;
    }
}

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_moe_dn_2b_shift_dedup(
        const __global uchar * restrict W_dn,
        const __global int   * restrict d_n_uniq,
        const __global int   * restrict uniq_exp_id,
        const __global int   * restrict uniq_pair_off,
        const __global int   * restrict uniq_pair_cnt,
        const __global float * restrict pair_w,
        const __global int   * restrict H_q8_flat,
        const __global float * restrict H_sc,
        __global float       * restrict Y_pairs,
        float vp_scale) {
    const int u_idx = (int)get_group_id(1);
    if (u_idx >= d_n_uniq[0]) return;
    const int blk8 = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int row  = blk8 * 8 + lane;
    const int eid  = uniq_exp_id[u_idx], p0 = uniq_pair_off[u_idx], pcnt = uniq_pair_cnt[u_idx];

    const __global uchar * base = W_dn + (ulong)eid * 270336UL;
    const __global uint  * qs   = (const __global uint *)base + (ulong)blk8 * 256UL;
    const __global half  * sc   = (const __global half *)(base + 262144UL) + (ulong)blk8 * 16UL + (ulong)lane;
    const __global uint4 * H4   = (const __global uint4 *)H_q8_flat;
    const float smul = vp_scale * 0.03125f;

    if (pcnt == 1) {
        const __global uint4 * hp = H4 + (ulong)p0 * 32UL;
        float acc = 0.0f;
        __attribute__((opencl_unroll_hint(1)))
        for (int grp = 0; grp < 2; ++grp) {
            const float dw = convert_float(sc[grp * 8]);
            int s = 0;
            __attribute__((opencl_unroll_hint(1)))
            for (int c = 0; c < 4; ++c) {
                const uint4 q = intel_sub_group_block_read4(qs + (ulong)(grp * 4 + c) * 32UL);
                const __global uint4 * xp = hp + grp * 16 + c * 4;
                #define _D1(a0,a1,a2,a3,I) { const uint4 xv=xp[I]; XELP_MOE_STEP_1(a0,a1,a2,a3,xv,s) }
                _U2B_UNPACK_AND_DO(q, _D1)
                #undef _D1
            }
            acc = fma(dw * (H_sc[(ulong)p0*2UL+grp]*smul), (float)s, acc);
        }
        Y_pairs[(ulong)p0*2048UL+row] = pair_w[p0] * acc;
        return;
    }
    if (pcnt == 2) {
        const int pid0 = p0, pid1 = p0 + 1;
        float2 acc = (float2)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int grp = 0; grp < 2; ++grp) {
            const float dw = convert_float(sc[grp * 8]);
            int2 s = (int2)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int c = 0; c < 4; ++c) {
                const ulong cb = (ulong)(grp * 16 + c * 4);
                const uint4 q  = intel_sub_group_block_read4(qs + (ulong)(grp * 4 + c) * 32UL);
                #define _D2(a0,a1,a2,a3,I) XELP_MOE_STEP_2(a0,a1,a2,a3, H4, 32UL, pid0, pid1, cb+(I), s)
                _U2B_UNPACK_AND_DO(q, _D2)
                #undef _D2
            }
            acc.s0=fma(dw*(H_sc[(ulong)pid0*2UL+grp]*smul),(float)s.s0,acc.s0);
            acc.s1=fma(dw*(H_sc[(ulong)pid1*2UL+grp]*smul),(float)s.s1,acc.s1);
        }
        Y_pairs[(ulong)pid0*2048UL+row]=pair_w[pid0]*acc.s0; Y_pairs[(ulong)pid1*2048UL+row]=pair_w[pid1]*acc.s1;
        return;
    }
    if (pcnt <= 4) {
        const int pid0=p0, pid1=p0+1, pid2=p0+2, pid3=(pcnt>3)?(p0+3):p0;
        float4 acc = (float4)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int grp = 0; grp < 2; ++grp) {
            const float dw = convert_float(sc[grp*8]);
            int4 s = (int4)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int c = 0; c < 4; ++c) {
                const ulong cb=(ulong)(grp*16+c*4);
                const uint4 q = intel_sub_group_block_read4(qs + (ulong)(grp*4+c)*32UL);
                #define _D4(a0,a1,a2,a3,I) XELP_MOE_STEP_4(a0,a1,a2,a3, H4, 32UL, pid0,pid1,pid2,pid3, cb+(I), s)
                _U2B_UNPACK_AND_DO(q, _D4)
                #undef _D4
            }
            acc.s0=fma(dw*(H_sc[(ulong)pid0*2UL+grp]*smul),(float)s.s0,acc.s0); acc.s1=fma(dw*(H_sc[(ulong)pid1*2UL+grp]*smul),(float)s.s1,acc.s1);
            acc.s2=fma(dw*(H_sc[(ulong)pid2*2UL+grp]*smul),(float)s.s2,acc.s2); acc.s3=fma(dw*(H_sc[(ulong)pid3*2UL+grp]*smul),(float)s.s3,acc.s3);
        }
        Y_pairs[(ulong)pid0*2048UL+row]=pair_w[pid0]*acc.s0; Y_pairs[(ulong)pid1*2048UL+row]=pair_w[pid1]*acc.s1;
        Y_pairs[(ulong)pid2*2048UL+row]=pair_w[pid2]*acc.s2; if (pcnt>3) Y_pairs[(ulong)pid3*2048UL+row]=pair_w[pid3]*acc.s3;
        return;
    }
    for (int bk = 0; bk < pcnt; bk += 8) {
        const int rem=pcnt-bk;
        const int pid0=p0+bk+0, pid1=(rem>1)?(p0+bk+1):pid0, pid2=(rem>2)?(p0+bk+2):pid0, pid3=(rem>3)?(p0+bk+3):pid0;
        const int pid4=(rem>4)?(p0+bk+4):pid0, pid5=(rem>5)?(p0+bk+5):pid0, pid6=(rem>6)?(p0+bk+6):pid0, pid7=(rem>7)?(p0+bk+7):pid0;
        float8 acc=(float8)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int grp=0; grp<2; ++grp) {
            const float dw=convert_float(sc[grp*8]);
            int8 s=(int8)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int c=0; c<4; ++c) {
                const ulong cb=(ulong)(grp*16+c*4);
                const uint4 q=intel_sub_group_block_read4(qs+(ulong)(grp*4+c)*32UL);
                #define _D8(a0,a1,a2,a3,I) XELP_MOE_STEP_8(a0,a1,a2,a3, H4, 32UL, pid0,pid1,pid2,pid3,pid4,pid5,pid6,pid7, cb+(I), s)
                _U2B_UNPACK_AND_DO(q, _D8)
                #undef _D8
            }
            acc.s0=fma(dw*(H_sc[(ulong)pid0*2UL+grp]*smul),(float)s.s0,acc.s0); acc.s1=fma(dw*(H_sc[(ulong)pid1*2UL+grp]*smul),(float)s.s1,acc.s1);
            acc.s2=fma(dw*(H_sc[(ulong)pid2*2UL+grp]*smul),(float)s.s2,acc.s2); acc.s3=fma(dw*(H_sc[(ulong)pid3*2UL+grp]*smul),(float)s.s3,acc.s3);
            acc.s4=fma(dw*(H_sc[(ulong)pid4*2UL+grp]*smul),(float)s.s4,acc.s4); acc.s5=fma(dw*(H_sc[(ulong)pid5*2UL+grp]*smul),(float)s.s5,acc.s5);
            acc.s6=fma(dw*(H_sc[(ulong)pid6*2UL+grp]*smul),(float)s.s6,acc.s6); acc.s7=fma(dw*(H_sc[(ulong)pid7*2UL+grp]*smul),(float)s.s7,acc.s7);
        }
        Y_pairs[(ulong)pid0*2048UL+row]=pair_w[pid0]*acc.s0;
        if (rem>1) Y_pairs[(ulong)pid1*2048UL+row]=pair_w[pid1]*acc.s1;
        if (rem>2) Y_pairs[(ulong)pid2*2048UL+row]=pair_w[pid2]*acc.s2;
        if (rem>3) Y_pairs[(ulong)pid3*2048UL+row]=pair_w[pid3]*acc.s3;
        if (rem>4) Y_pairs[(ulong)pid4*2048UL+row]=pair_w[pid4]*acc.s4;
        if (rem>5) Y_pairs[(ulong)pid5*2048UL+row]=pair_w[pid5]*acc.s5;
        if (rem>6) Y_pairs[(ulong)pid6*2048UL+row]=pair_w[pid6]*acc.s6;
        if (rem>7) Y_pairs[(ulong)pid7*2048UL+row]=pair_w[pid7]*acc.s7;
    }
}
#undef _U2B_UNPACK_AND_DO

// --- 7B. INT3_2P1_G256 (dtype=31): GU (802,816 B/exp) & DN (401,408 B/exp) ---
#define _UI3_UNPACK_AND_DO(WH, WL, BODY_FN) { \
    { const uint a0=((WH).x&0xC0C0C0C0u)|(((WL).x<<5)&0x20202020u)|0x10101010u, a1=(((WH).x<<2)&0xC0C0C0C0u)|(((WL).x<<4)&0x20202020u)|0x10101010u, \
                 a2=(((WH).x<<4)&0xC0C0C0C0u)|(((WL).x<<3)&0x20202020u)|0x10101010u, a3=(((WH).x<<6)&0xC0C0C0C0u)|(((WL).x<<2)&0x20202020u)|0x10101010u; BODY_FN(a0,a1,a2,a3, 0UL) } \
    { const uint a0=((WH).y&0xC0C0C0C0u)|(((WL).x<<1)&0x20202020u)|0x10101010u, a1=(((WH).y<<2)&0xC0C0C0C0u)|( (WL).x    &0x20202020u)|0x10101010u, \
                 a2=(((WH).y<<4)&0xC0C0C0C0u)|(((WL).x>>1)&0x20202020u)|0x10101010u, a3=(((WH).y<<6)&0xC0C0C0C0u)|(((WL).x>>2)&0x20202020u)|0x10101010u; BODY_FN(a0,a1,a2,a3, 1UL) } \
    { const uint a0=((WH).z&0xC0C0C0C0u)|(((WL).y<<5)&0x20202020u)|0x10101010u, a1=(((WH).z<<2)&0xC0C0C0C0u)|(((WL).y<<4)&0x20202020u)|0x10101010u, \
                 a2=(((WH).z<<4)&0xC0C0C0C0u)|(((WL).y<<3)&0x20202020u)|0x10101010u, a3=(((WH).z<<6)&0xC0C0C0C0u)|(((WL).y<<2)&0x20202020u)|0x10101010u; BODY_FN(a0,a1,a2,a3, 2UL) } \
    { const uint a0=((WH).w&0xC0C0C0C0u)|(((WL).y<<1)&0x20202020u)|0x10101010u, a1=(((WH).w<<2)&0xC0C0C0C0u)|( (WL).y    &0x20202020u)|0x10101010u, \
                 a2=(((WH).w<<4)&0xC0C0C0C0u)|(((WL).y>>1)&0x20202020u)|0x10101010u, a3=(((WH).w<<6)&0xC0C0C0C0u)|(((WL).y>>2)&0x20202020u)|0x10101010u; BODY_FN(a0,a1,a2,a3, 3UL) } }

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_moe_gu_int3_2p1_dedup(
        const __global uchar * restrict W_gu,
        const __global int   * restrict d_n_uniq,
        const __global int   * restrict uniq_exp_id,
        const __global int   * restrict uniq_pair_off,
        const __global int   * restrict uniq_pair_cnt,
        const __global int   * restrict pair_tok,
        const __global uint4 * restrict X_q8,
        const __global float * restrict X_sc256,
        __global float       * restrict H_mid,
        float vp_scale) {
    const int u_idx = (int)get_group_id(1);
    if (u_idx >= d_n_uniq[0]) return;
    const int blk8 = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int row  = blk8 * 8 + lane;
    const int eid  = uniq_exp_id[u_idx], p0 = uniq_pair_off[u_idx], pcnt = uniq_pair_cnt[u_idx];

    const __global uchar * base = W_gu + (ulong)eid * 802816UL;
    const __global uint  * g_qs = (const __global uint *)base + (ulong)(blk8 * 2 + 0) * 1536UL;
    const __global uint  * u_qs = (const __global uint *)base + (ulong)(blk8 * 2 + 1) * 1536UL;
    const __global half  * g_sc = (const __global half *)(base + 786432UL) + (ulong)(blk8 * 2 + 0) * 64UL + (ulong)lane;
    const __global half  * u_sc = (const __global half *)(base + 786432UL) + (ulong)(blk8 * 2 + 1) * 64UL + (ulong)lane;
    const float smul = vp_scale * 0.0625f;

    if (pcnt == 1) {
        const int tok0 = pair_tok[p0];
        const __global uint4 * xt0 = X_q8 + (ulong)tok0 * 128UL;
        const __global float * xs0 = X_sc256 + (ulong)tok0 * 8UL;
        float vg = 0.0f, vu = 0.0f;
        __attribute__((opencl_unroll_hint(1)))
        for (int g = 0; g < 8; ++g) {
            const float dg = convert_float(g_sc[g*8]), du = convert_float(u_sc[g*8]);
            int sgi = 0, sui = 0;
            __attribute__((opencl_unroll_hint(1)))
            for (int c = 0; c < 4; ++c) {
                const __global uint * gp = g_qs + (ulong)(g * 4 + c) * 48UL;
                const __global uint * up = u_qs + (ulong)(g * 4 + c) * 48UL;
                const __global uint4 * xc = xt0 + g * 16 + c * 4;
                { const uint4 wh=intel_sub_group_block_read4(gp); const uint2 wl=intel_sub_group_block_read2(gp+32UL);
                  #define _I1G(a0,a1,a2,a3,I) { const uint4 xv=xc[I]; XELP_MOE_STEP_1(a0,a1,a2,a3,xv,sgi) }
                  _UI3_UNPACK_AND_DO(wh, wl, _I1G)
                  #undef _I1G
                }
                { const uint4 wh=intel_sub_group_block_read4(up); const uint2 wl=intel_sub_group_block_read2(up+32UL);
                  #define _I1U(a0,a1,a2,a3,I) { const uint4 xv=xc[I]; XELP_MOE_STEP_1(a0,a1,a2,a3,xv,sui) }
                  _UI3_UNPACK_AND_DO(wh, wl, _I1U)
                  #undef _I1U
                }
            }
            const float xs = xs0[g] * smul;
            vg = fma(dg * xs, (float)sgi, vg); vu = fma(du * xs, (float)sui, vu);
        }
        H_mid[(ulong)p0*512UL+row] = xelp_silu(vg) * vu;
        return;
    }
    if (pcnt == 2) {
        const int t0 = pair_tok[p0+0], t1 = pair_tok[p0+1];
        float2 vg = (float2)(0.0f), vu = (float2)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int g = 0; g < 8; ++g) {
            const float dg = convert_float(g_sc[g*8]), du = convert_float(u_sc[g*8]);
            int2 sgi = (int2)(0), sui = (int2)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int c = 0; c < 4; ++c) {
                const ulong cb = (ulong)(g * 16 + c * 4);
                const __global uint * gp = g_qs + (ulong)(g*4+c)*48UL;
                const __global uint * up = u_qs + (ulong)(g*4+c)*48UL;
                { const uint4 wh=intel_sub_group_block_read4(gp); const uint2 wl=intel_sub_group_block_read2(gp+32UL);
                  #define _I2G(a0,a1,a2,a3,I) XELP_MOE_STEP_2(a0,a1,a2,a3, X_q8, 128UL, t0,t1, cb+(I), sgi)
                  _UI3_UNPACK_AND_DO(wh, wl, _I2G)
                  #undef _I2G
                }
                { const uint4 wh=intel_sub_group_block_read4(up); const uint2 wl=intel_sub_group_block_read2(up+32UL);
                  #define _I2U(a0,a1,a2,a3,I) XELP_MOE_STEP_2(a0,a1,a2,a3, X_q8, 128UL, t0,t1, cb+(I), sui)
                  _UI3_UNPACK_AND_DO(wh, wl, _I2U)
                  #undef _I2U
                }
            }
            const float xs0=X_sc256[(ulong)t0*8UL+g]*smul, xs1=X_sc256[(ulong)t1*8UL+g]*smul;
            vg.s0=fma(dg*xs0,(float)sgi.s0,vg.s0); vg.s1=fma(dg*xs1,(float)sgi.s1,vg.s1);
            vu.s0=fma(du*xs0,(float)sui.s0,vu.s0); vu.s1=fma(du*xs1,(float)sui.s1,vu.s1);
        }
        H_mid[(ulong)(p0+0)*512UL+row]=xelp_silu(vg.s0)*vu.s0; H_mid[(ulong)(p0+1)*512UL+row]=xelp_silu(vg.s1)*vu.s1;
        return;
    }
    if (pcnt <= 4) {
        const int t0=pair_tok[p0+0], t1=pair_tok[p0+1], t2=pair_tok[p0+2], t3=(pcnt>3)?pair_tok[p0+3]:t0;
        float4 vg=(float4)(0.0f), vu=(float4)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int g=0; g<8; ++g) {
            const float dg=convert_float(g_sc[g*8]), du=convert_float(u_sc[g*8]);
            const float xs0=X_sc256[(ulong)t0*8UL+g]*smul, xs1=X_sc256[(ulong)t1*8UL+g]*smul, xs2=X_sc256[(ulong)t2*8UL+g]*smul, xs3=X_sc256[(ulong)t3*8UL+g]*smul;
            { int4 acc=(int4)(0); __attribute__((opencl_unroll_hint(1))) for (int c=0;c<4;++c) {
                const ulong cb=(ulong)(g*16+c*4); const __global uint * p=g_qs+(ulong)(g*4+c)*48UL;
                const uint4 wh=intel_sub_group_block_read4(p); const uint2 wl=intel_sub_group_block_read2(p+32UL);
                #define _I4(a0,a1,a2,a3,I) XELP_MOE_STEP_4(a0,a1,a2,a3, X_q8, 128UL, t0,t1,t2,t3, cb+(I), acc)
                _UI3_UNPACK_AND_DO(wh, wl, _I4)
                #undef _I4
              } vg.s0=fma(dg*xs0,(float)acc.s0,vg.s0); vg.s1=fma(dg*xs1,(float)acc.s1,vg.s1); vg.s2=fma(dg*xs2,(float)acc.s2,vg.s2); vg.s3=fma(dg*xs3,(float)acc.s3,vg.s3); }
            { int4 acc=(int4)(0); __attribute__((opencl_unroll_hint(1))) for (int c=0;c<4;++c) {
                const ulong cb=(ulong)(g*16+c*4); const __global uint * p=u_qs+(ulong)(g*4+c)*48UL;
                const uint4 wh=intel_sub_group_block_read4(p); const uint2 wl=intel_sub_group_block_read2(p+32UL);
                #define _I4(a0,a1,a2,a3,I) XELP_MOE_STEP_4(a0,a1,a2,a3, X_q8, 128UL, t0,t1,t2,t3, cb+(I), acc)
                _UI3_UNPACK_AND_DO(wh, wl, _I4)
                #undef _I4
              } vu.s0=fma(du*xs0,(float)acc.s0,vu.s0); vu.s1=fma(du*xs1,(float)acc.s1,vu.s1); vu.s2=fma(du*xs2,(float)acc.s2,vu.s2); vu.s3=fma(du*xs3,(float)acc.s3,vu.s3); }
        }
        H_mid[(ulong)(p0+0)*512UL+row]=xelp_silu(vg.s0)*vu.s0; H_mid[(ulong)(p0+1)*512UL+row]=xelp_silu(vg.s1)*vu.s1;
        H_mid[(ulong)(p0+2)*512UL+row]=xelp_silu(vg.s2)*vu.s2; if (pcnt>3) H_mid[(ulong)(p0+3)*512UL+row]=xelp_silu(vg.s3)*vu.s3;
        return;
    }
    for (int bk=0; bk<pcnt; bk+=8) {
        const int rem=pcnt-bk;
        const int t0=pair_tok[p0+bk+0], t1=(rem>1)?pair_tok[p0+bk+1]:t0, t2=(rem>2)?pair_tok[p0+bk+2]:t0, t3=(rem>3)?pair_tok[p0+bk+3]:t0;
        const int t4=(rem>4)?pair_tok[p0+bk+4]:t0, t5=(rem>5)?pair_tok[p0+bk+5]:t0, t6=(rem>6)?pair_tok[p0+bk+6]:t0, t7=(rem>7)?pair_tok[p0+bk+7]:t0;
        float8 vg=(float8)(0.0f), vu=(float8)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int g=0; g<8; ++g) {
            const float dg=convert_float(g_sc[g*8]), du=convert_float(u_sc[g*8]);
            const float xs0=X_sc256[(ulong)t0*8UL+g]*smul, xs1=X_sc256[(ulong)t1*8UL+g]*smul, xs2=X_sc256[(ulong)t2*8UL+g]*smul, xs3=X_sc256[(ulong)t3*8UL+g]*smul;
            const float xs4=X_sc256[(ulong)t4*8UL+g]*smul, xs5=X_sc256[(ulong)t5*8UL+g]*smul, xs6=X_sc256[(ulong)t6*8UL+g]*smul, xs7=X_sc256[(ulong)t7*8UL+g]*smul;
            { int8 acc=(int8)(0); __attribute__((opencl_unroll_hint(1))) for (int c=0;c<4;++c) {
                const ulong cb=(ulong)(g*16+c*4); const __global uint * p=g_qs+(ulong)(g*4+c)*48UL;
                const uint4 wh=intel_sub_group_block_read4(p); const uint2 wl=intel_sub_group_block_read2(p+32UL);
                #define _I8(a0,a1,a2,a3,I) XELP_MOE_STEP_8(a0,a1,a2,a3, X_q8, 128UL, t0,t1,t2,t3,t4,t5,t6,t7, cb+(I), acc)
                _UI3_UNPACK_AND_DO(wh, wl, _I8)
                #undef _I8
              } vg.s0=fma(dg*xs0,(float)acc.s0,vg.s0); vg.s1=fma(dg*xs1,(float)acc.s1,vg.s1); vg.s2=fma(dg*xs2,(float)acc.s2,vg.s2); vg.s3=fma(dg*xs3,(float)acc.s3,vg.s3);
                vg.s4=fma(dg*xs4,(float)acc.s4,vg.s4); vg.s5=fma(dg*xs5,(float)acc.s5,vg.s5); vg.s6=fma(dg*xs6,(float)acc.s6,vg.s6); vg.s7=fma(dg*xs7,(float)acc.s7,vg.s7); }
            { int8 acc=(int8)(0); __attribute__((opencl_unroll_hint(1))) for (int c=0;c<4;++c) {
                const ulong cb=(ulong)(g*16+c*4); const __global uint * p=u_qs+(ulong)(g*4+c)*48UL;
                const uint4 wh=intel_sub_group_block_read4(p); const uint2 wl=intel_sub_group_block_read2(p+32UL);
                #define _I8(a0,a1,a2,a3,I) XELP_MOE_STEP_8(a0,a1,a2,a3, X_q8, 128UL, t0,t1,t2,t3,t4,t5,t6,t7, cb+(I), acc)
                _UI3_UNPACK_AND_DO(wh, wl, _I8)
                #undef _I8
              } vu.s0=fma(du*xs0,(float)acc.s0,vu.s0); vu.s1=fma(du*xs1,(float)acc.s1,vu.s1); vu.s2=fma(du*xs2,(float)acc.s2,vu.s2); vu.s3=fma(du*xs3,(float)acc.s3,vu.s3);
                vu.s4=fma(du*xs4,(float)acc.s4,vu.s4); vu.s5=fma(du*xs5,(float)acc.s5,vu.s5); vu.s6=fma(du*xs6,(float)acc.s6,vu.s6); vu.s7=fma(du*xs7,(float)acc.s7,vu.s7); }
        }
        H_mid[(ulong)(p0+bk+0)*512UL+row]=xelp_silu(vg.s0)*vu.s0;
        if (rem>1) H_mid[(ulong)(p0+bk+1)*512UL+row]=xelp_silu(vg.s1)*vu.s1;
        if (rem>2) H_mid[(ulong)(p0+bk+2)*512UL+row]=xelp_silu(vg.s2)*vu.s2;
        if (rem>3) H_mid[(ulong)(p0+bk+3)*512UL+row]=xelp_silu(vg.s3)*vu.s3;
        if (rem>4) H_mid[(ulong)(p0+bk+4)*512UL+row]=xelp_silu(vg.s4)*vu.s4;
        if (rem>5) H_mid[(ulong)(p0+bk+5)*512UL+row]=xelp_silu(vg.s5)*vu.s5;
        if (rem>6) H_mid[(ulong)(p0+bk+6)*512UL+row]=xelp_silu(vg.s6)*vu.s6;
        if (rem>7) H_mid[(ulong)(p0+bk+7)*512UL+row]=xelp_silu(vg.s7)*vu.s7;
    }
}

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_moe_dn_int3_2p1_dedup(
        const __global uchar * restrict W_dn,
        const __global int   * restrict d_n_uniq,
        const __global int   * restrict uniq_exp_id,
        const __global int   * restrict uniq_pair_off,
        const __global int   * restrict uniq_pair_cnt,
        const __global float * restrict pair_w,
        const __global int   * restrict H_q8_flat,
        const __global float * restrict H_sc,
        __global float       * restrict Y_pairs,
        float vp_scale) {
    const int u_idx = (int)get_group_id(1);
    if (u_idx >= d_n_uniq[0]) return;
    const int blk8 = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int row  = blk8 * 8 + lane;
    const int eid  = uniq_exp_id[u_idx], p0 = uniq_pair_off[u_idx], pcnt = uniq_pair_cnt[u_idx];

    const __global uchar * base = W_dn + (ulong)eid * 401408UL;
    const __global uint  * qs   = (const __global uint *)base + (ulong)blk8 * 384UL;
    const __global half  * sc   = (const __global half *)(base + 393216UL) + (ulong)blk8 * 16UL + (ulong)lane;
    const __global uint4 * H4   = (const __global uint4 *)H_q8_flat;
    const float smul = vp_scale * 0.0625f;

    if (pcnt == 1) {
        const __global uint4 * hp = H4 + (ulong)p0 * 32UL;
        float acc = 0.0f;
        __attribute__((opencl_unroll_hint(1)))
        for (int grp=0; grp<2; ++grp) {
            const float dw = convert_float(sc[grp*8]);
            int s = 0;
            __attribute__((opencl_unroll_hint(1)))
            for (int c=0; c<4; ++c) {
                const __global uint * p = qs + (ulong)(grp*4+c)*48UL;
                const uint4 wh=intel_sub_group_block_read4(p); const uint2 wl=intel_sub_group_block_read2(p+32UL);
                const __global uint4 * xp = hp + grp*16 + c*4;
                #define _ID1(a0,a1,a2,a3,I) { const uint4 xv=xp[I]; XELP_MOE_STEP_1(a0,a1,a2,a3,xv,s) }
                _UI3_UNPACK_AND_DO(wh, wl, _ID1)
                #undef _ID1
            }
            acc = fma(dw*(H_sc[(ulong)p0*2UL+grp]*smul), (float)s, acc);
        }
        Y_pairs[(ulong)p0*2048UL+row] = pair_w[p0] * acc;
        return;
    }
    if (pcnt == 2) {
        const int pid0=p0, pid1=p0+1;
        float2 acc=(float2)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int grp=0; grp<2; ++grp) {
            const float dw=convert_float(sc[grp*8]);
            int2 s=(int2)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int c=0; c<4; ++c) {
                const ulong cb=(ulong)(grp*16+c*4); const __global uint * p=qs+(ulong)(grp*4+c)*48UL;
                const uint4 wh=intel_sub_group_block_read4(p); const uint2 wl=intel_sub_group_block_read2(p+32UL);
                #define _ID2(a0,a1,a2,a3,I) XELP_MOE_STEP_2(a0,a1,a2,a3, H4, 32UL, pid0,pid1, cb+(I), s)
                _UI3_UNPACK_AND_DO(wh, wl, _ID2)
                #undef _ID2
            }
            acc.s0=fma(dw*(H_sc[(ulong)pid0*2UL+grp]*smul),(float)s.s0,acc.s0);
            acc.s1=fma(dw*(H_sc[(ulong)pid1*2UL+grp]*smul),(float)s.s1,acc.s1);
        }
        Y_pairs[(ulong)pid0*2048UL+row]=pair_w[pid0]*acc.s0; Y_pairs[(ulong)pid1*2048UL+row]=pair_w[pid1]*acc.s1;
        return;
    }
    if (pcnt <= 4) {
        const int pid0=p0, pid1=p0+1, pid2=p0+2, pid3=(pcnt>3)?(p0+3):p0;
        float4 acc=(float4)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int grp=0; grp<2; ++grp) {
            const float dw=convert_float(sc[grp*8]);
            int4 s=(int4)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int c=0; c<4; ++c) {
                const ulong cb=(ulong)(grp*16+c*4); const __global uint * p=qs+(ulong)(grp*4+c)*48UL;
                const uint4 wh=intel_sub_group_block_read4(p); const uint2 wl=intel_sub_group_block_read2(p+32UL);
                #define _ID4(a0,a1,a2,a3,I) XELP_MOE_STEP_4(a0,a1,a2,a3, H4, 32UL, pid0,pid1,pid2,pid3, cb+(I), s)
                _UI3_UNPACK_AND_DO(wh, wl, _ID4)
                #undef _ID4
            }
            acc.s0=fma(dw*(H_sc[(ulong)pid0*2UL+grp]*smul),(float)s.s0,acc.s0); acc.s1=fma(dw*(H_sc[(ulong)pid1*2UL+grp]*smul),(float)s.s1,acc.s1);
            acc.s2=fma(dw*(H_sc[(ulong)pid2*2UL+grp]*smul),(float)s.s2,acc.s2); acc.s3=fma(dw*(H_sc[(ulong)pid3*2UL+grp]*smul),(float)s.s3,acc.s3);
        }
        Y_pairs[(ulong)pid0*2048UL+row]=pair_w[pid0]*acc.s0; Y_pairs[(ulong)pid1*2048UL+row]=pair_w[pid1]*acc.s1;
        Y_pairs[(ulong)pid2*2048UL+row]=pair_w[pid2]*acc.s2; if (pcnt>3) Y_pairs[(ulong)pid3*2048UL+row]=pair_w[pid3]*acc.s3;
        return;
    }
    for (int bk=0; bk<pcnt; bk+=8) {
        const int rem=pcnt-bk;
        const int pid0=p0+bk+0, pid1=(rem>1)?(p0+bk+1):pid0, pid2=(rem>2)?(p0+bk+2):pid0, pid3=(rem>3)?(p0+bk+3):pid0;
        const int pid4=(rem>4)?(p0+bk+4):pid0, pid5=(rem>5)?(p0+bk+5):pid0, pid6=(rem>6)?(p0+bk+6):pid0, pid7=(rem>7)?(p0+bk+7):pid0;
        float8 acc=(float8)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int grp=0; grp<2; ++grp) {
            const float dw=convert_float(sc[grp*8]);
            int8 s=(int8)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int c=0; c<4; ++c) {
                const ulong cb=(ulong)(grp*16+c*4); const __global uint * p=qs+(ulong)(grp*4+c)*48UL;
                const uint4 wh=intel_sub_group_block_read4(p); const uint2 wl=intel_sub_group_block_read2(p+32UL);
                #define _ID8(a0,a1,a2,a3,I) XELP_MOE_STEP_8(a0,a1,a2,a3, H4, 32UL, pid0,pid1,pid2,pid3,pid4,pid5,pid6,pid7, cb+(I), s)
                _UI3_UNPACK_AND_DO(wh, wl, _ID8)
                #undef _ID8
            }
            acc.s0=fma(dw*(H_sc[(ulong)pid0*2UL+grp]*smul),(float)s.s0,acc.s0); acc.s1=fma(dw*(H_sc[(ulong)pid1*2UL+grp]*smul),(float)s.s1,acc.s1);
            acc.s2=fma(dw*(H_sc[(ulong)pid2*2UL+grp]*smul),(float)s.s2,acc.s2); acc.s3=fma(dw*(H_sc[(ulong)pid3*2UL+grp]*smul),(float)s.s3,acc.s3);
            acc.s4=fma(dw*(H_sc[(ulong)pid4*2UL+grp]*smul),(float)s.s4,acc.s4); acc.s5=fma(dw*(H_sc[(ulong)pid5*2UL+grp]*smul),(float)s.s5,acc.s5);
            acc.s6=fma(dw*(H_sc[(ulong)pid6*2UL+grp]*smul),(float)s.s6,acc.s6); acc.s7=fma(dw*(H_sc[(ulong)pid7*2UL+grp]*smul),(float)s.s7,acc.s7);
        }
        Y_pairs[(ulong)pid0*2048UL+row]=pair_w[pid0]*acc.s0;
        if (rem>1) Y_pairs[(ulong)pid1*2048UL+row]=pair_w[pid1]*acc.s1;
        if (rem>2) Y_pairs[(ulong)pid2*2048UL+row]=pair_w[pid2]*acc.s2;
        if (rem>3) Y_pairs[(ulong)pid3*2048UL+row]=pair_w[pid3]*acc.s3;
        if (rem>4) Y_pairs[(ulong)pid4*2048UL+row]=pair_w[pid4]*acc.s4;
        if (rem>5) Y_pairs[(ulong)pid5*2048UL+row]=pair_w[pid5]*acc.s5;
        if (rem>6) Y_pairs[(ulong)pid6*2048UL+row]=pair_w[pid6]*acc.s6;
        if (rem>7) Y_pairs[(ulong)pid7*2048UL+row]=pair_w[pid7]*acc.s7;
    }
}
#undef _UI3_UNPACK_AND_DO

// --- 7C. W4_SYM_G256 (dtype=32): GU (1,064,960 B/exp) & DN (532,480 B/exp) ---
//     19.66 dB near-lossless Q4, 96.3% BW NT=1 & 92.5% BW NT=8!
#define _UW4_UNPACK_AND_DO(W4, BODY_FN) { \
    { const uint a0=((W4).x&0xF0F0F0F0u)|0x08080808u, a1=(((W4).x<<4)&0xF0F0F0F0u)|0x08080808u, \
                 a2=((W4).y&0xF0F0F0F0u)|0x08080808u, a3=(((W4).y<<4)&0xF0F0F0F0u)|0x08080808u; BODY_FN(a0,a1,a2,a3, 0UL) } \
    { const uint a0=((W4).z&0xF0F0F0F0u)|0x08080808u, a1=(((W4).z<<4)&0xF0F0F0F0u)|0x08080808u, \
                 a2=((W4).w&0xF0F0F0F0u)|0x08080808u, a3=(((W4).w<<4)&0xF0F0F0F0u)|0x08080808u; BODY_FN(a0,a1,a2,a3, 1UL) } }

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_moe_gu_w4sym256_dedup(
        const __global uchar * restrict W_gu,
        const __global int   * restrict d_n_uniq,
        const __global int   * restrict uniq_exp_id,
        const __global int   * restrict uniq_pair_off,
        const __global int   * restrict uniq_pair_cnt,
        const __global int   * restrict pair_tok,
        const __global uint4 * restrict X_q8,
        const __global float * restrict X_sc256,
        __global float       * restrict H_mid,
        float vp_scale) {
    const int u_idx = (int)get_group_id(1);
    if (u_idx >= d_n_uniq[0]) return;
    const int blk8 = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int row  = blk8 * 8 + lane;
    const int eid  = uniq_exp_id[u_idx], p0 = uniq_pair_off[u_idx], pcnt = uniq_pair_cnt[u_idx];

    const __global uchar * base = W_gu + (ulong)eid * 1064960UL;
    const __global uint  * g_qs = (const __global uint *)base + (ulong)(blk8 * 2 + 0) * 2048UL;
    const __global uint  * u_qs = (const __global uint *)base + (ulong)(blk8 * 2 + 1) * 2048UL;
    const __global half  * g_sc = (const __global half *)(base + 1048576UL) + (ulong)(blk8 * 2 + 0) * 64UL + (ulong)lane;
    const __global half  * u_sc = (const __global half *)(base + 1048576UL) + (ulong)(blk8 * 2 + 1) * 64UL + (ulong)lane;
    const float smul = vp_scale * 0.125f;

    if (pcnt == 1) {
        const int tok0 = pair_tok[p0];
        const __global uint4 * xt0 = X_q8 + (ulong)tok0 * 128UL;
        const __global float * xs0 = X_sc256 + (ulong)tok0 * 8UL;
        float vg = 0.0f, vu = 0.0f;
        __attribute__((opencl_unroll_hint(1)))
        for (int g = 0; g < 8; ++g) {
            const float dg=convert_float(g_sc[g*8]), du=convert_float(u_sc[g*8]);
            int sgi=0, sui=0;
            __attribute__((opencl_unroll_hint(1)))
            for (int c = 0; c < 8; ++c) {
                const uint4 qg = intel_sub_group_block_read4(g_qs + (ulong)(g*8+c)*32UL);
                const uint4 qu = intel_sub_group_block_read4(u_qs + (ulong)(g*8+c)*32UL);
                const __global uint4 * xc = xt0 + g*16 + c*2;
                #define _W1G(a0,a1,a2,a3,I) { const uint4 xv=xc[I]; XELP_MOE_STEP_1(a0,a1,a2,a3,xv,sgi) }
                #define _W1U(a0,a1,a2,a3,I) { const uint4 xv=xc[I]; XELP_MOE_STEP_1(a0,a1,a2,a3,xv,sui) }
                _UW4_UNPACK_AND_DO(qg, _W1G)
                _UW4_UNPACK_AND_DO(qu, _W1U)
                #undef _W1G
                #undef _W1U
            }
            const float xs = xs0[g] * smul;
            vg = fma(dg*xs,(float)sgi,vg); vu = fma(du*xs,(float)sui,vu);
        }
        H_mid[(ulong)p0*512UL+row] = xelp_silu(vg) * vu;
        return;
    }
    if (pcnt == 2) {
        const int t0=pair_tok[p0+0], t1=pair_tok[p0+1];
        float2 vg=(float2)(0.0f), vu=(float2)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int g=0; g<8; ++g) {
            const float dg=convert_float(g_sc[g*8]), du=convert_float(u_sc[g*8]);
            int2 sgi=(int2)(0), sui=(int2)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int c=0; c<8; ++c) {
                const ulong cb=(ulong)(g*16+c*2);
                const uint4 qg=intel_sub_group_block_read4(g_qs+(ulong)(g*8+c)*32UL);
                const uint4 qu=intel_sub_group_block_read4(u_qs+(ulong)(g*8+c)*32UL);
                #define _W2G(a0,a1,a2,a3,I) XELP_MOE_STEP_2(a0,a1,a2,a3, X_q8, 128UL, t0,t1, cb+(I), sgi)
                #define _W2U(a0,a1,a2,a3,I) XELP_MOE_STEP_2(a0,a1,a2,a3, X_q8, 128UL, t0,t1, cb+(I), sui)
                _UW4_UNPACK_AND_DO(qg, _W2G)
                _UW4_UNPACK_AND_DO(qu, _W2U)
                #undef _W2G
                #undef _W2U
            }
            const float xs0=X_sc256[(ulong)t0*8UL+g]*smul, xs1=X_sc256[(ulong)t1*8UL+g]*smul;
            vg.s0=fma(dg*xs0,(float)sgi.s0,vg.s0); vg.s1=fma(dg*xs1,(float)sgi.s1,vg.s1);
            vu.s0=fma(du*xs0,(float)sui.s0,vu.s0); vu.s1=fma(du*xs1,(float)sui.s1,vu.s1);
        }
        H_mid[(ulong)(p0+0)*512UL+row]=xelp_silu(vg.s0)*vu.s0; H_mid[(ulong)(p0+1)*512UL+row]=xelp_silu(vg.s1)*vu.s1;
        return;
    }
    if (pcnt <= 4) {
        const int t0=pair_tok[p0+0], t1=pair_tok[p0+1], t2=pair_tok[p0+2], t3=(pcnt>3)?pair_tok[p0+3]:t0;
        float4 vg=(float4)(0.0f), vu=(float4)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int g=0; g<8; ++g) {
            const float dg=convert_float(g_sc[g*8]), du=convert_float(u_sc[g*8]);
            const float xs0=X_sc256[(ulong)t0*8UL+g]*smul, xs1=X_sc256[(ulong)t1*8UL+g]*smul, xs2=X_sc256[(ulong)t2*8UL+g]*smul, xs3=X_sc256[(ulong)t3*8UL+g]*smul;
            int4 acc_g=(int4)(0), acc_u=(int4)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int c=0; c<8; ++c) {
                const ulong cb=(ulong)(g*16+c*2);
                const uint4 qg=intel_sub_group_block_read4(g_qs+(ulong)(g*8+c)*32UL);
                const uint4 qu=intel_sub_group_block_read4(u_qs+(ulong)(g*8+c)*32UL);
                #define _W4GU(GA,GB,UA,UB,I) { \
                    const uint g0=((GA)&0xF0F0F0F0u)|0x08080808u, g1=(((GA)<<4)&0xF0F0F0F0u)|0x08080808u, g2=((GB)&0xF0F0F0F0u)|0x08080808u, g3=(((GB)<<4)&0xF0F0F0F0u)|0x08080808u; \
                    const uint u0=((UA)&0xF0F0F0F0u)|0x08080808u, u1=(((UA)<<4)&0xF0F0F0F0u)|0x08080808u, u2=((UB)&0xF0F0F0F0u)|0x08080808u, u3=(((UB)<<4)&0xF0F0F0F0u)|0x08080808u; \
                    { const uint4 xv=X_q8[(ulong)t0*128UL+cb+(I)]; acc_g.s0=xelp_dp4a(g0,xv.x,acc_g.s0); acc_g.s0=xelp_dp4a(g1,xv.y,acc_g.s0); acc_g.s0=xelp_dp4a(g2,xv.z,acc_g.s0); acc_g.s0=xelp_dp4a(g3,xv.w,acc_g.s0); acc_u.s0=xelp_dp4a(u0,xv.x,acc_u.s0); acc_u.s0=xelp_dp4a(u1,xv.y,acc_u.s0); acc_u.s0=xelp_dp4a(u2,xv.z,acc_u.s0); acc_u.s0=xelp_dp4a(u3,xv.w,acc_u.s0); } \
                    { const uint4 xv=X_q8[(ulong)t1*128UL+cb+(I)]; acc_g.s1=xelp_dp4a(g0,xv.x,acc_g.s1); acc_g.s1=xelp_dp4a(g1,xv.y,acc_g.s1); acc_g.s1=xelp_dp4a(g2,xv.z,acc_g.s1); acc_g.s1=xelp_dp4a(g3,xv.w,acc_g.s1); acc_u.s1=xelp_dp4a(u0,xv.x,acc_u.s1); acc_u.s1=xelp_dp4a(u1,xv.y,acc_u.s1); acc_u.s1=xelp_dp4a(u2,xv.z,acc_u.s1); acc_u.s1=xelp_dp4a(u3,xv.w,acc_u.s1); } \
                    { const uint4 xv=X_q8[(ulong)t2*128UL+cb+(I)]; acc_g.s2=xelp_dp4a(g0,xv.x,acc_g.s2); acc_g.s2=xelp_dp4a(g1,xv.y,acc_g.s2); acc_g.s2=xelp_dp4a(g2,xv.z,acc_g.s2); acc_g.s2=xelp_dp4a(g3,xv.w,acc_g.s2); acc_u.s2=xelp_dp4a(u0,xv.x,acc_u.s2); acc_u.s2=xelp_dp4a(u1,xv.y,acc_u.s2); acc_u.s2=xelp_dp4a(u2,xv.z,acc_u.s2); acc_u.s2=xelp_dp4a(u3,xv.w,acc_u.s2); } \
                    { const uint4 xv=X_q8[(ulong)t3*128UL+cb+(I)]; acc_g.s3=xelp_dp4a(g0,xv.x,acc_g.s3); acc_g.s3=xelp_dp4a(g1,xv.y,acc_g.s3); acc_g.s3=xelp_dp4a(g2,xv.z,acc_g.s3); acc_g.s3=xelp_dp4a(g3,xv.w,acc_g.s3); acc_u.s3=xelp_dp4a(u0,xv.x,acc_u.s3); acc_u.s3=xelp_dp4a(u1,xv.y,acc_u.s3); acc_u.s3=xelp_dp4a(u2,xv.z,acc_u.s3); acc_u.s3=xelp_dp4a(u3,xv.w,acc_u.s3); } }
                _W4GU(qg.x, qg.y, qu.x, qu.y, 0UL)
                _W4GU(qg.z, qg.w, qu.z, qu.w, 1UL)
                #undef _W4GU
            }
            vg.s0=fma(dg*xs0,(float)acc_g.s0,vg.s0); vg.s1=fma(dg*xs1,(float)acc_g.s1,vg.s1); vg.s2=fma(dg*xs2,(float)acc_g.s2,vg.s2); vg.s3=fma(dg*xs3,(float)acc_g.s3,vg.s3);
            vu.s0=fma(du*xs0,(float)acc_u.s0,vu.s0); vu.s1=fma(du*xs1,(float)acc_u.s1,vu.s1); vu.s2=fma(du*xs2,(float)acc_u.s2,vu.s2); vu.s3=fma(du*xs3,(float)acc_u.s3,vu.s3);
        }
        H_mid[(ulong)(p0+0)*512UL+row]=xelp_silu(vg.s0)*vu.s0; H_mid[(ulong)(p0+1)*512UL+row]=xelp_silu(vg.s1)*vu.s1;
        H_mid[(ulong)(p0+2)*512UL+row]=xelp_silu(vg.s2)*vu.s2; if (pcnt>3) H_mid[(ulong)(p0+3)*512UL+row]=xelp_silu(vg.s3)*vu.s3;
        return;
    }
    for (int bk=0; bk<pcnt; bk+=8) {
        const int rem=pcnt-bk;
        const int t0=pair_tok[p0+bk+0], t1=(rem>1)?pair_tok[p0+bk+1]:t0, t2=(rem>2)?pair_tok[p0+bk+2]:t0, t3=(rem>3)?pair_tok[p0+bk+3]:t0;
        const int t4=(rem>4)?pair_tok[p0+bk+4]:t0, t5=(rem>5)?pair_tok[p0+bk+5]:t0, t6=(rem>6)?pair_tok[p0+bk+6]:t0, t7=(rem>7)?pair_tok[p0+bk+7]:t0;
        float8 vg=(float8)(0.0f), vu=(float8)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int g=0; g<8; ++g) {
            const float dg=convert_float(g_sc[g*8]), du=convert_float(u_sc[g*8]);
            const float xs0=X_sc256[(ulong)t0*8UL+g]*smul, xs1=X_sc256[(ulong)t1*8UL+g]*smul, xs2=X_sc256[(ulong)t2*8UL+g]*smul, xs3=X_sc256[(ulong)t3*8UL+g]*smul;
            const float xs4=X_sc256[(ulong)t4*8UL+g]*smul, xs5=X_sc256[(ulong)t5*8UL+g]*smul, xs6=X_sc256[(ulong)t6*8UL+g]*smul, xs7=X_sc256[(ulong)t7*8UL+g]*smul;
            { int8 acc=(int8)(0); __attribute__((opencl_unroll_hint(1))) for (int c=0;c<8;++c) {
                const ulong cb=(ulong)(g*16+c*2); const uint4 q=intel_sub_group_block_read4(g_qs+(ulong)(g*8+c)*32UL);
                #define _W8(a0,a1,a2,a3,I) XELP_MOE_STEP_8(a0,a1,a2,a3, X_q8, 128UL, t0,t1,t2,t3,t4,t5,t6,t7, cb+(I), acc)
                _UW4_UNPACK_AND_DO(q, _W8)
                #undef _W8
              } vg.s0=fma(dg*xs0,(float)acc.s0,vg.s0); vg.s1=fma(dg*xs1,(float)acc.s1,vg.s1); vg.s2=fma(dg*xs2,(float)acc.s2,vg.s2); vg.s3=fma(dg*xs3,(float)acc.s3,vg.s3);
                vg.s4=fma(dg*xs4,(float)acc.s4,vg.s4); vg.s5=fma(dg*xs5,(float)acc.s5,vg.s5); vg.s6=fma(dg*xs6,(float)acc.s6,vg.s6); vg.s7=fma(dg*xs7,(float)acc.s7,vg.s7); }
            { int8 acc=(int8)(0); __attribute__((opencl_unroll_hint(1))) for (int c=0;c<8;++c) {
                const ulong cb=(ulong)(g*16+c*2); const uint4 q=intel_sub_group_block_read4(u_qs+(ulong)(g*8+c)*32UL);
                #define _W8(a0,a1,a2,a3,I) XELP_MOE_STEP_8(a0,a1,a2,a3, X_q8, 128UL, t0,t1,t2,t3,t4,t5,t6,t7, cb+(I), acc)
                _UW4_UNPACK_AND_DO(q, _W8)
                #undef _W8
              } vu.s0=fma(du*xs0,(float)acc.s0,vu.s0); vu.s1=fma(du*xs1,(float)acc.s1,vu.s1); vu.s2=fma(du*xs2,(float)acc.s2,vu.s2); vu.s3=fma(du*xs3,(float)acc.s3,vu.s3);
                vu.s4=fma(du*xs4,(float)acc.s4,vu.s4); vu.s5=fma(du*xs5,(float)acc.s5,vu.s5); vu.s6=fma(du*xs6,(float)acc.s6,vu.s6); vu.s7=fma(du*xs7,(float)acc.s7,vu.s7); }
        }
        H_mid[(ulong)(p0+bk+0)*512UL+row]=xelp_silu(vg.s0)*vu.s0;
        if (rem>1) H_mid[(ulong)(p0+bk+1)*512UL+row]=xelp_silu(vg.s1)*vu.s1;
        if (rem>2) H_mid[(ulong)(p0+bk+2)*512UL+row]=xelp_silu(vg.s2)*vu.s2;
        if (rem>3) H_mid[(ulong)(p0+bk+3)*512UL+row]=xelp_silu(vg.s3)*vu.s3;
        if (rem>4) H_mid[(ulong)(p0+bk+4)*512UL+row]=xelp_silu(vg.s4)*vu.s4;
        if (rem>5) H_mid[(ulong)(p0+bk+5)*512UL+row]=xelp_silu(vg.s5)*vu.s5;
        if (rem>6) H_mid[(ulong)(p0+bk+6)*512UL+row]=xelp_silu(vg.s6)*vu.s6;
        if (rem>7) H_mid[(ulong)(p0+bk+7)*512UL+row]=xelp_silu(vg.s7)*vu.s7;
    }
}

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_moe_dn_w4sym256_dedup(
        const __global uchar * restrict W_dn,
        const __global int   * restrict d_n_uniq,
        const __global int   * restrict uniq_exp_id,
        const __global int   * restrict uniq_pair_off,
        const __global int   * restrict uniq_pair_cnt,
        const __global float * restrict pair_w,
        const __global int   * restrict H_q8_flat,
        const __global float * restrict H_sc,
        __global float       * restrict Y_pairs,
        float vp_scale) {
    const int u_idx = (int)get_group_id(1);
    if (u_idx >= d_n_uniq[0]) return;
    const int blk8 = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int row  = blk8 * 8 + lane;
    const int eid  = uniq_exp_id[u_idx], p0 = uniq_pair_off[u_idx], pcnt = uniq_pair_cnt[u_idx];

    const __global uchar * base = W_dn + (ulong)eid * 532480UL;
    const __global uint  * qs   = (const __global uint *)base + (ulong)blk8 * 512UL;
    const __global half  * sc   = (const __global half *)(base + 524288UL) + (ulong)blk8 * 16UL + (ulong)lane;
    const __global uint4 * H4   = (const __global uint4 *)H_q8_flat;
    const float smul = vp_scale * 0.125f;

    if (pcnt == 1) {
        const __global uint4 * hp = H4 + (ulong)p0 * 32UL;
        float acc = 0.0f;
        __attribute__((opencl_unroll_hint(1)))
        for (int grp=0; grp<2; ++grp) {
            const float dw = convert_float(sc[grp*8]);
            int s = 0;
            __attribute__((opencl_unroll_hint(1)))
            for (int c=0; c<8; ++c) {
                const uint4 q = intel_sub_group_block_read4(qs + (ulong)(grp*8+c)*32UL);
                const __global uint4 * xp = hp + grp*16 + c*2;
                #define _WD1(a0,a1,a2,a3,I) { const uint4 xv=xp[I]; XELP_MOE_STEP_1(a0,a1,a2,a3,xv,s) }
                _UW4_UNPACK_AND_DO(q, _WD1)
                #undef _WD1
            }
            acc = fma(dw*(H_sc[(ulong)p0*2UL+grp]*smul), (float)s, acc);
        }
        Y_pairs[(ulong)p0*2048UL+row] = pair_w[p0] * acc;
        return;
    }
    if (pcnt == 2) {
        const int pid0=p0, pid1=p0+1;
        float2 acc=(float2)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int grp=0; grp<2; ++grp) {
            const float dw=convert_float(sc[grp*8]);
            int2 s=(int2)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int c=0; c<8; ++c) {
                const ulong cb=(ulong)(grp*16+c*2);
                const uint4 q=intel_sub_group_block_read4(qs+(ulong)(grp*8+c)*32UL);
                #define _WD2(a0,a1,a2,a3,I) XELP_MOE_STEP_2(a0,a1,a2,a3, H4, 32UL, pid0,pid1, cb+(I), s)
                _UW4_UNPACK_AND_DO(q, _WD2)
                #undef _WD2
            }
            acc.s0=fma(dw*(H_sc[(ulong)pid0*2UL+grp]*smul),(float)s.s0,acc.s0);
            acc.s1=fma(dw*(H_sc[(ulong)pid1*2UL+grp]*smul),(float)s.s1,acc.s1);
        }
        Y_pairs[(ulong)pid0*2048UL+row]=pair_w[pid0]*acc.s0; Y_pairs[(ulong)pid1*2048UL+row]=pair_w[pid1]*acc.s1;
        return;
    }
    if (pcnt <= 4) {
        const int pid0=p0, pid1=p0+1, pid2=p0+2, pid3=(pcnt>3)?(p0+3):p0;
        float4 acc=(float4)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int grp=0; grp<2; ++grp) {
            const float dw=convert_float(sc[grp*8]);
            int4 s=(int4)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int c=0; c<8; ++c) {
                const ulong cb=(ulong)(grp*16+c*2);
                const uint4 q=intel_sub_group_block_read4(qs+(ulong)(grp*8+c)*32UL);
                #define _WD4(a0,a1,a2,a3,I) XELP_MOE_STEP_4(a0,a1,a2,a3, H4, 32UL, pid0,pid1,pid2,pid3, cb+(I), s)
                _UW4_UNPACK_AND_DO(q, _WD4)
                #undef _WD4
            }
            acc.s0=fma(dw*(H_sc[(ulong)pid0*2UL+grp]*smul),(float)s.s0,acc.s0); acc.s1=fma(dw*(H_sc[(ulong)pid1*2UL+grp]*smul),(float)s.s1,acc.s1);
            acc.s2=fma(dw*(H_sc[(ulong)pid2*2UL+grp]*smul),(float)s.s2,acc.s2); acc.s3=fma(dw*(H_sc[(ulong)pid3*2UL+grp]*smul),(float)s.s3,acc.s3);
        }
        Y_pairs[(ulong)pid0*2048UL+row]=pair_w[pid0]*acc.s0; Y_pairs[(ulong)pid1*2048UL+row]=pair_w[pid1]*acc.s1;
        Y_pairs[(ulong)pid2*2048UL+row]=pair_w[pid2]*acc.s2; if (pcnt>3) Y_pairs[(ulong)pid3*2048UL+row]=pair_w[pid3]*acc.s3;
        return;
    }
    for (int bk=0; bk<pcnt; bk+=8) {
        const int rem=pcnt-bk;
        const int pid0=p0+bk+0, pid1=(rem>1)?(p0+bk+1):pid0, pid2=(rem>2)?(p0+bk+2):pid0, pid3=(rem>3)?(p0+bk+3):pid0;
        const int pid4=(rem>4)?(p0+bk+4):pid0, pid5=(rem>5)?(p0+bk+5):pid0, pid6=(rem>6)?(p0+bk+6):pid0, pid7=(rem>7)?(p0+bk+7):pid0;
        float8 acc=(float8)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int grp=0; grp<2; ++grp) {
            const float dw=convert_float(sc[grp*8]);
            int8 s=(int8)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int c=0; c<8; ++c) {
                const ulong cb=(ulong)(grp*16+c*2);
                const uint4 q=intel_sub_group_block_read4(qs+(ulong)(grp*8+c)*32UL);
                #define _WD8(a0,a1,a2,a3,I) XELP_MOE_STEP_8(a0,a1,a2,a3, H4, 32UL, pid0,pid1,pid2,pid3,pid4,pid5,pid6,pid7, cb+(I), s)
                _UW4_UNPACK_AND_DO(q, _WD8)
                #undef _WD8
            }
            acc.s0=fma(dw*(H_sc[(ulong)pid0*2UL+grp]*smul),(float)s.s0,acc.s0); acc.s1=fma(dw*(H_sc[(ulong)pid1*2UL+grp]*smul),(float)s.s1,acc.s1);
            acc.s2=fma(dw*(H_sc[(ulong)pid2*2UL+grp]*smul),(float)s.s2,acc.s2); acc.s3=fma(dw*(H_sc[(ulong)pid3*2UL+grp]*smul),(float)s.s3,acc.s3);
            acc.s4=fma(dw*(H_sc[(ulong)pid4*2UL+grp]*smul),(float)s.s4,acc.s4); acc.s5=fma(dw*(H_sc[(ulong)pid5*2UL+grp]*smul),(float)s.s5,acc.s5);
            acc.s6=fma(dw*(H_sc[(ulong)pid6*2UL+grp]*smul),(float)s.s6,acc.s6); acc.s7=fma(dw*(H_sc[(ulong)pid7*2UL+grp]*smul),(float)s.s7,acc.s7);
        }
        Y_pairs[(ulong)pid0*2048UL+row]=pair_w[pid0]*acc.s0;
        if (rem>1) Y_pairs[(ulong)pid1*2048UL+row]=pair_w[pid1]*acc.s1;
        if (rem>2) Y_pairs[(ulong)pid2*2048UL+row]=pair_w[pid2]*acc.s2;
        if (rem>3) Y_pairs[(ulong)pid3*2048UL+row]=pair_w[pid3]*acc.s3;
        if (rem>4) Y_pairs[(ulong)pid4*2048UL+row]=pair_w[pid4]*acc.s4;
        if (rem>5) Y_pairs[(ulong)pid5*2048UL+row]=pair_w[pid5]*acc.s5;
        if (rem>6) Y_pairs[(ulong)pid6*2048UL+row]=pair_w[pid6]*acc.s6;
        if (rem>7) Y_pairs[(ulong)pid7*2048UL+row]=pair_w[pid7]*acc.s7;
    }
}

// --- 7D. Batch-2 Experimental W4_SYM_G256 Optimized Kernels (Fused Gate+Up X_q8 Reuse & 2xM DN!) ---
//     GU_OPT: Fuses gate+up activation reads across pcnt==1, 2, <=4, AND >=5 (bk+=8, 0 B spill!)
//     Groups: (8, max_u, 1), Local: (64, 1, 1) [8 x SIMD8 = 64 rows/WG]
__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_moe_gu_w4sym256_dedup_opt(
        const __global uchar * restrict W_gu,
        const __global int   * restrict d_n_uniq,
        const __global int   * restrict uniq_exp_id,
        const __global int   * restrict uniq_pair_off,
        const __global int   * restrict uniq_pair_cnt,
        const __global int   * restrict pair_tok,
        const __global uint4 * restrict X_q8,
        const __global float * restrict X_sc256,
        __global float       * restrict H_mid,
        float vp_scale) {
    const int u_idx = (int)get_group_id(1);
    if (u_idx >= d_n_uniq[0]) return;
    const int blk8 = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int row  = blk8 * 8 + lane;
    const int eid  = uniq_exp_id[u_idx], p0 = uniq_pair_off[u_idx], pcnt = uniq_pair_cnt[u_idx];

    const __global uchar * base = W_gu + (ulong)eid * 1064960UL;
    const __global uint  * g_qs = (const __global uint *)base + (ulong)(blk8 * 2 + 0) * 2048UL;
    const __global uint  * u_qs = (const __global uint *)base + (ulong)(blk8 * 2 + 1) * 2048UL;
    const __global half  * g_sc = (const __global half *)(base + 1048576UL) + (ulong)(blk8 * 2 + 0) * 64UL + (ulong)lane;
    const __global half  * u_sc = (const __global half *)(base + 1048576UL) + (ulong)(blk8 * 2 + 1) * 64UL + (ulong)lane;
    const float smul = vp_scale * 0.125f;

    if (pcnt == 1) {
        const int tok0 = pair_tok[p0];
        const __global uint4 * xt0 = X_q8 + (ulong)tok0 * 128UL;
        const __global float * xs0 = X_sc256 + (ulong)tok0 * 8UL;
        float vg = 0.0f, vu = 0.0f;
        __attribute__((opencl_unroll_hint(1)))
        for (int g = 0; g < 8; ++g) {
            const float dg=convert_float(g_sc[g*8]), du=convert_float(u_sc[g*8]);
            int sgi=0, sui=0;
            __attribute__((opencl_unroll_hint(1)))
            for (int c = 0; c < 8; ++c) {
                const uint4 qg = intel_sub_group_block_read4(g_qs + (ulong)(g*8+c)*32UL);
                const uint4 qu = intel_sub_group_block_read4(u_qs + (ulong)(g*8+c)*32UL);
                const __global uint4 * xc = xt0 + g*16 + c*2;
                {
                    const uint4 xv = xc[0];
                    const uint g0=(qg.x&0xF0F0F0F0u)|0x08080808u, g1=((qg.x<<4)&0xF0F0F0F0u)|0x08080808u, g2=(qg.y&0xF0F0F0F0u)|0x08080808u, g3=((qg.y<<4)&0xF0F0F0F0u)|0x08080808u;
                    const uint u0=(qu.x&0xF0F0F0F0u)|0x08080808u, u1=((qu.x<<4)&0xF0F0F0F0u)|0x08080808u, u2=(qu.y&0xF0F0F0F0u)|0x08080808u, u3=((qu.y<<4)&0xF0F0F0F0u)|0x08080808u;
                    XELP_MOE_STEP_1(g0,g1,g2,g3,xv,sgi) XELP_MOE_STEP_1(u0,u1,u2,u3,xv,sui)
                }
                {
                    const uint4 xv = xc[1];
                    const uint g0=(qg.z&0xF0F0F0F0u)|0x08080808u, g1=((qg.z<<4)&0xF0F0F0F0u)|0x08080808u, g2=(qg.w&0xF0F0F0F0u)|0x08080808u, g3=((qg.w<<4)&0xF0F0F0F0u)|0x08080808u;
                    const uint u0=(qu.z&0xF0F0F0F0u)|0x08080808u, u1=((qu.z<<4)&0xF0F0F0F0u)|0x08080808u, u2=(qu.w&0xF0F0F0F0u)|0x08080808u, u3=((qu.w<<4)&0xF0F0F0F0u)|0x08080808u;
                    XELP_MOE_STEP_1(g0,g1,g2,g3,xv,sgi) XELP_MOE_STEP_1(u0,u1,u2,u3,xv,sui)
                }
            }
            const float xs = xs0[g] * smul;
            vg = fma(dg*xs,(float)sgi,vg); vu = fma(du*xs,(float)sui,vu);
        }
        H_mid[(ulong)p0*512UL+row] = xelp_silu(vg) * vu;
        return;
    }
    if (pcnt == 2) {
        const int t0=pair_tok[p0+0], t1=pair_tok[p0+1];
        float2 vg=(float2)(0.0f), vu=(float2)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int g=0; g<8; ++g) {
            const float dg=convert_float(g_sc[g*8]), du=convert_float(u_sc[g*8]);
            int2 sgi=(int2)(0), sui=(int2)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int c=0; c<8; ++c) {
                const ulong cb=(ulong)(g*16+c*2);
                const uint4 qg=intel_sub_group_block_read4(g_qs+(ulong)(g*8+c)*32UL);
                const uint4 qu=intel_sub_group_block_read4(u_qs+(ulong)(g*8+c)*32UL);
                #define _W2GU_OPT(GA,GB,UA,UB,I) { \
                    const uint g0=((GA)&0xF0F0F0F0u)|0x08080808u, g1=(((GA)<<4)&0xF0F0F0F0u)|0x08080808u, g2=((GB)&0xF0F0F0F0u)|0x08080808u, g3=(((GB)<<4)&0xF0F0F0F0u)|0x08080808u; \
                    const uint u0=((UA)&0xF0F0F0F0u)|0x08080808u, u1=(((UA)<<4)&0xF0F0F0F0u)|0x08080808u, u2=((UB)&0xF0F0F0F0u)|0x08080808u, u3=(((UB)<<4)&0xF0F0F0F0u)|0x08080808u; \
                    { const uint4 xv=X_q8[(ulong)t0*128UL+cb+(I)]; XELP_MOE_STEP_1(g0,g1,g2,g3,xv,sgi.s0) XELP_MOE_STEP_1(u0,u1,u2,u3,xv,sui.s0) } \
                    { const uint4 xv=X_q8[(ulong)t1*128UL+cb+(I)]; XELP_MOE_STEP_1(g0,g1,g2,g3,xv,sgi.s1) XELP_MOE_STEP_1(u0,u1,u2,u3,xv,sui.s1) } }
                _W2GU_OPT(qg.x, qg.y, qu.x, qu.y, 0UL)
                _W2GU_OPT(qg.z, qg.w, qu.z, qu.w, 1UL)
                #undef _W2GU_OPT
            }
            const float xs0=X_sc256[(ulong)t0*8UL+g]*smul, xs1=X_sc256[(ulong)t1*8UL+g]*smul;
            vg.s0=fma(dg*xs0,(float)sgi.s0,vg.s0); vg.s1=fma(dg*xs1,(float)sgi.s1,vg.s1);
            vu.s0=fma(du*xs0,(float)sui.s0,vu.s0); vu.s1=fma(du*xs1,(float)sui.s1,vu.s1);
        }
        H_mid[(ulong)(p0+0)*512UL+row]=xelp_silu(vg.s0)*vu.s0; H_mid[(ulong)(p0+1)*512UL+row]=xelp_silu(vg.s1)*vu.s1;
        return;
    }
    if (pcnt <= 4) {
        const int t0=pair_tok[p0+0], t1=pair_tok[p0+1], t2=pair_tok[p0+2], t3=(pcnt>3)?pair_tok[p0+3]:t0;
        float4 vg=(float4)(0.0f), vu=(float4)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int g=0; g<8; ++g) {
            const float dg=convert_float(g_sc[g*8]), du=convert_float(u_sc[g*8]);
            int4 acc_g=(int4)(0), acc_u=(int4)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int c=0; c<8; ++c) {
                const ulong cb=(ulong)(g*16+c*2);
                const uint4 qg=intel_sub_group_block_read4(g_qs+(ulong)(g*8+c)*32UL);
                const uint4 qu=intel_sub_group_block_read4(u_qs+(ulong)(g*8+c)*32UL);
                #define _W4GU_OPT(GA,GB,UA,UB,I) { \
                    const uint g0=((GA)&0xF0F0F0F0u)|0x08080808u, g1=(((GA)<<4)&0xF0F0F0F0u)|0x08080808u, g2=((GB)&0xF0F0F0F0u)|0x08080808u, g3=(((GB)<<4)&0xF0F0F0F0u)|0x08080808u; \
                    const uint u0=((UA)&0xF0F0F0F0u)|0x08080808u, u1=(((UA)<<4)&0xF0F0F0F0u)|0x08080808u, u2=((UB)&0xF0F0F0F0u)|0x08080808u, u3=(((UB)<<4)&0xF0F0F0F0u)|0x08080808u; \
                    { const uint4 xv=X_q8[(ulong)t0*128UL+cb+(I)]; XELP_MOE_STEP_1(g0,g1,g2,g3,xv,acc_g.s0) XELP_MOE_STEP_1(u0,u1,u2,u3,xv,acc_u.s0) } \
                    { const uint4 xv=X_q8[(ulong)t1*128UL+cb+(I)]; XELP_MOE_STEP_1(g0,g1,g2,g3,xv,acc_g.s1) XELP_MOE_STEP_1(u0,u1,u2,u3,xv,acc_u.s1) } \
                    { const uint4 xv=X_q8[(ulong)t2*128UL+cb+(I)]; XELP_MOE_STEP_1(g0,g1,g2,g3,xv,acc_g.s2) XELP_MOE_STEP_1(u0,u1,u2,u3,xv,acc_u.s2) } \
                    { const uint4 xv=X_q8[(ulong)t3*128UL+cb+(I)]; XELP_MOE_STEP_1(g0,g1,g2,g3,xv,acc_g.s3) XELP_MOE_STEP_1(u0,u1,u2,u3,xv,acc_u.s3) } }
                _W4GU_OPT(qg.x, qg.y, qu.x, qu.y, 0UL)
                _W4GU_OPT(qg.z, qg.w, qu.z, qu.w, 1UL)
                #undef _W4GU_OPT
            }
            const float xs0=X_sc256[(ulong)t0*8UL+g]*smul, xs1=X_sc256[(ulong)t1*8UL+g]*smul, xs2=X_sc256[(ulong)t2*8UL+g]*smul, xs3=X_sc256[(ulong)t3*8UL+g]*smul;
            vg.s0=fma(dg*xs0,(float)acc_g.s0,vg.s0); vg.s1=fma(dg*xs1,(float)acc_g.s1,vg.s1); vg.s2=fma(dg*xs2,(float)acc_g.s2,vg.s2); vg.s3=fma(dg*xs3,(float)acc_g.s3,vg.s3);
            vu.s0=fma(du*xs0,(float)acc_u.s0,vu.s0); vu.s1=fma(du*xs1,(float)acc_u.s1,vu.s1); vu.s2=fma(du*xs2,(float)acc_u.s2,vu.s2); vu.s3=fma(du*xs3,(float)acc_u.s3,vu.s3);
        }
        H_mid[(ulong)(p0+0)*512UL+row]=xelp_silu(vg.s0)*vu.s0; H_mid[(ulong)(p0+1)*512UL+row]=xelp_silu(vg.s1)*vu.s1;
        H_mid[(ulong)(p0+2)*512UL+row]=xelp_silu(vg.s2)*vu.s2; if (pcnt>3) H_mid[(ulong)(p0+3)*512UL+row]=xelp_silu(vg.s3)*vu.s3;
        return;
    }
    for (int bk=0; bk<pcnt; bk+=8) {
        const int rem=pcnt-bk;
        const int t0=pair_tok[p0+bk+0], t1=(rem>1)?pair_tok[p0+bk+1]:t0, t2=(rem>2)?pair_tok[p0+bk+2]:t0, t3=(rem>3)?pair_tok[p0+bk+3]:t0;
        const int t4=(rem>4)?pair_tok[p0+bk+4]:t0, t5=(rem>5)?pair_tok[p0+bk+5]:t0, t6=(rem>6)?pair_tok[p0+bk+6]:t0, t7=(rem>7)?pair_tok[p0+bk+7]:t0;
        float8 vg=(float8)(0.0f), vu=(float8)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int g=0; g<8; ++g) {
            int8 acc_g=(int8)(0), acc_u=(int8)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int c=0; c<8; ++c) {
                const ulong cb=(ulong)(g*16+c*2);
                const uint4 qg=intel_sub_group_block_read4(g_qs+(ulong)(g*8+c)*32UL);
                const uint4 qu=intel_sub_group_block_read4(u_qs+(ulong)(g*8+c)*32UL);
                #define _W8GU_OPT(GA,GB,UA,UB,I) { \
                    const uint g0=((GA)&0xF0F0F0F0u)|0x08080808u, g1=(((GA)<<4)&0xF0F0F0F0u)|0x08080808u, g2=((GB)&0xF0F0F0F0u)|0x08080808u, g3=(((GB)<<4)&0xF0F0F0F0u)|0x08080808u; \
                    const uint u0=((UA)&0xF0F0F0F0u)|0x08080808u, u1=(((UA)<<4)&0xF0F0F0F0u)|0x08080808u, u2=((UB)&0xF0F0F0F0u)|0x08080808u, u3=(((UB)<<4)&0xF0F0F0F0u)|0x08080808u; \
                    { const uint4 xv=X_q8[(ulong)t0*128UL+cb+(I)]; XELP_MOE_STEP_1(g0,g1,g2,g3,xv,acc_g.s0) XELP_MOE_STEP_1(u0,u1,u2,u3,xv,acc_u.s0) } \
                    { const uint4 xv=X_q8[(ulong)t1*128UL+cb+(I)]; XELP_MOE_STEP_1(g0,g1,g2,g3,xv,acc_g.s1) XELP_MOE_STEP_1(u0,u1,u2,u3,xv,acc_u.s1) } \
                    { const uint4 xv=X_q8[(ulong)t2*128UL+cb+(I)]; XELP_MOE_STEP_1(g0,g1,g2,g3,xv,acc_g.s2) XELP_MOE_STEP_1(u0,u1,u2,u3,xv,acc_u.s2) } \
                    { const uint4 xv=X_q8[(ulong)t3*128UL+cb+(I)]; XELP_MOE_STEP_1(g0,g1,g2,g3,xv,acc_g.s3) XELP_MOE_STEP_1(u0,u1,u2,u3,xv,acc_u.s3) } \
                    { const uint4 xv=X_q8[(ulong)t4*128UL+cb+(I)]; XELP_MOE_STEP_1(g0,g1,g2,g3,xv,acc_g.s4) XELP_MOE_STEP_1(u0,u1,u2,u3,xv,acc_u.s4) } \
                    { const uint4 xv=X_q8[(ulong)t5*128UL+cb+(I)]; XELP_MOE_STEP_1(g0,g1,g2,g3,xv,acc_g.s5) XELP_MOE_STEP_1(u0,u1,u2,u3,xv,acc_u.s5) } \
                    { const uint4 xv=X_q8[(ulong)t6*128UL+cb+(I)]; XELP_MOE_STEP_1(g0,g1,g2,g3,xv,acc_g.s6) XELP_MOE_STEP_1(u0,u1,u2,u3,xv,acc_u.s6) } \
                    { const uint4 xv=X_q8[(ulong)t7*128UL+cb+(I)]; XELP_MOE_STEP_1(g0,g1,g2,g3,xv,acc_g.s7) XELP_MOE_STEP_1(u0,u1,u2,u3,xv,acc_u.s7) } }
                _W8GU_OPT(qg.x, qg.y, qu.x, qu.y, 0UL)
                _W8GU_OPT(qg.z, qg.w, qu.z, qu.w, 1UL)
                #undef _W8GU_OPT
            }
            const float dg=convert_float(g_sc[g*8]), du=convert_float(u_sc[g*8]);
            { const float xs=X_sc256[(ulong)t0*8UL+g]*smul; vg.s0=fma(dg*xs,(float)acc_g.s0,vg.s0); vu.s0=fma(du*xs,(float)acc_u.s0,vu.s0); }
            { const float xs=X_sc256[(ulong)t1*8UL+g]*smul; vg.s1=fma(dg*xs,(float)acc_g.s1,vg.s1); vu.s1=fma(du*xs,(float)acc_u.s1,vu.s1); }
            { const float xs=X_sc256[(ulong)t2*8UL+g]*smul; vg.s2=fma(dg*xs,(float)acc_g.s2,vg.s2); vu.s2=fma(du*xs,(float)acc_u.s2,vu.s2); }
            { const float xs=X_sc256[(ulong)t3*8UL+g]*smul; vg.s3=fma(dg*xs,(float)acc_g.s3,vg.s3); vu.s3=fma(du*xs,(float)acc_u.s3,vu.s3); }
            { const float xs=X_sc256[(ulong)t4*8UL+g]*smul; vg.s4=fma(dg*xs,(float)acc_g.s4,vg.s4); vu.s4=fma(du*xs,(float)acc_u.s4,vu.s4); }
            { const float xs=X_sc256[(ulong)t5*8UL+g]*smul; vg.s5=fma(dg*xs,(float)acc_g.s5,vg.s5); vu.s5=fma(du*xs,(float)acc_u.s5,vu.s5); }
            { const float xs=X_sc256[(ulong)t6*8UL+g]*smul; vg.s6=fma(dg*xs,(float)acc_g.s6,vg.s6); vu.s6=fma(du*xs,(float)acc_u.s6,vu.s6); }
            { const float xs=X_sc256[(ulong)t7*8UL+g]*smul; vg.s7=fma(dg*xs,(float)acc_g.s7,vg.s7); vu.s7=fma(du*xs,(float)acc_u.s7,vu.s7); }
        }
        H_mid[(ulong)(p0+bk+0)*512UL+row]=xelp_silu(vg.s0)*vu.s0;
        if (rem>1) H_mid[(ulong)(p0+bk+1)*512UL+row]=xelp_silu(vg.s1)*vu.s1;
        if (rem>2) H_mid[(ulong)(p0+bk+2)*512UL+row]=xelp_silu(vg.s2)*vu.s2;
        if (rem>3) H_mid[(ulong)(p0+bk+3)*512UL+row]=xelp_silu(vg.s3)*vu.s3;
        if (rem>4) H_mid[(ulong)(p0+bk+4)*512UL+row]=xelp_silu(vg.s4)*vu.s4;
        if (rem>5) H_mid[(ulong)(p0+bk+5)*512UL+row]=xelp_silu(vg.s5)*vu.s5;
        if (rem>6) H_mid[(ulong)(p0+bk+6)*512UL+row]=xelp_silu(vg.s6)*vu.s6;
        if (rem>7) H_mid[(ulong)(p0+bk+7)*512UL+row]=xelp_silu(vg.s7)*vu.s7;
    }
}

//     DN_M16: 2x M-tiled SIMD8 (128 rows/WG, halves H4 activation loads & doubles DP4A ILP!)
//     Groups: (16, max_u, 1), Local: (64, 1, 1) [8 x SIMD8 x 2 tiles = 128 rows/WG]
__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_moe_dn_w4sym256_dedup_m16(
        const __global uchar * restrict W_dn,
        const __global int   * restrict d_n_uniq,
        const __global int   * restrict uniq_exp_id,
        const __global int   * restrict uniq_pair_off,
        const __global int   * restrict uniq_pair_cnt,
        const __global float * restrict pair_w,
        const __global int   * restrict H_q8_flat,
        const __global float * restrict H_sc,
        __global float       * restrict Y_pairs,
        float vp_scale) {
    const int u_idx = (int)get_group_id(1);
    if (u_idx >= d_n_uniq[0]) return;
    const int blk0 = ((int)get_group_id(0) * 8 + (int)get_sub_group_id()) * 2;
    const int blk1 = blk0 + 1;
    const int lane = (int)get_sub_group_local_id();
    const int row0 = blk0 * 8 + lane;
    const int row1 = blk1 * 8 + lane;
    const int eid  = uniq_exp_id[u_idx], p0 = uniq_pair_off[u_idx], pcnt = uniq_pair_cnt[u_idx];

    const __global uchar * base = W_dn + (ulong)eid * 532480UL;
    const __global uint  * qs0  = (const __global uint *)base + (ulong)blk0 * 512UL;
    const __global uint  * qs1  = (const __global uint *)base + (ulong)blk1 * 512UL;
    const __global half  * sc0  = (const __global half *)(base + 524288UL) + (ulong)blk0 * 16UL + (ulong)lane;
    const __global half  * sc1  = (const __global half *)(base + 524288UL) + (ulong)blk1 * 16UL + (ulong)lane;
    const __global uint4 * H4   = (const __global uint4 *)H_q8_flat;
    const float smul = vp_scale * 0.125f;

    if (pcnt == 1) {
        const __global uint4 * hp = H4 + (ulong)p0 * 32UL;
        float acc0 = 0.0f, acc1 = 0.0f;
        __attribute__((opencl_unroll_hint(1)))
        for (int grp=0; grp<2; ++grp) {
            int s0 = 0, s1 = 0;
            __attribute__((opencl_unroll_hint(1)))
            for (int c=0; c<8; ++c) {
                const uint4 q0 = intel_sub_group_block_read4(qs0 + (ulong)(grp*8+c)*32UL);
                const uint4 q1 = intel_sub_group_block_read4(qs1 + (ulong)(grp*8+c)*32UL);
                const __global uint4 * xp = hp + grp*16 + c*2;
                {
                    const uint4 xv = xp[0];
                    const uint a0=(q0.x&0xF0F0F0F0u)|0x08080808u, a1=((q0.x<<4)&0xF0F0F0F0u)|0x08080808u, a2=(q0.y&0xF0F0F0F0u)|0x08080808u, a3=((q0.y<<4)&0xF0F0F0F0u)|0x08080808u;
                    const uint b0=(q1.x&0xF0F0F0F0u)|0x08080808u, b1=((q1.x<<4)&0xF0F0F0F0u)|0x08080808u, b2=(q1.y&0xF0F0F0F0u)|0x08080808u, b3=((q1.y<<4)&0xF0F0F0F0u)|0x08080808u;
                    XELP_MOE_STEP_1(a0,a1,a2,a3,xv,s0) XELP_MOE_STEP_1(b0,b1,b2,b3,xv,s1)
                }
                {
                    const uint4 xv = xp[1];
                    const uint a0=(q0.z&0xF0F0F0F0u)|0x08080808u, a1=((q0.z<<4)&0xF0F0F0F0u)|0x08080808u, a2=(q0.w&0xF0F0F0F0u)|0x08080808u, a3=((q0.w<<4)&0xF0F0F0F0u)|0x08080808u;
                    const uint b0=(q1.z&0xF0F0F0F0u)|0x08080808u, b1=((q1.z<<4)&0xF0F0F0F0u)|0x08080808u, b2=(q1.w&0xF0F0F0F0u)|0x08080808u, b3=((q1.w<<4)&0xF0F0F0F0u)|0x08080808u;
                    XELP_MOE_STEP_1(a0,a1,a2,a3,xv,s0) XELP_MOE_STEP_1(b0,b1,b2,b3,xv,s1)
                }
            }
            const float hs = H_sc[(ulong)p0*2UL+grp]*smul;
            acc0 = fma(convert_float(sc0[grp*8])*hs, (float)s0, acc0);
            acc1 = fma(convert_float(sc1[grp*8])*hs, (float)s1, acc1);
        }
        const float pw = pair_w[p0];
        Y_pairs[(ulong)p0*2048UL+row0] = pw * acc0;
        Y_pairs[(ulong)p0*2048UL+row1] = pw * acc1;
        return;
    }
    if (pcnt == 2) {
        const int pid0=p0, pid1=p0+1;
        float2 acc0=(float2)(0.0f), acc1=(float2)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int grp=0; grp<2; ++grp) {
            int2 s0=(int2)(0), s1=(int2)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int c=0; c<8; ++c) {
                const ulong cb=(ulong)(grp*16+c*2);
                const uint4 q0=intel_sub_group_block_read4(qs0+(ulong)(grp*8+c)*32UL);
                const uint4 q1=intel_sub_group_block_read4(qs1+(ulong)(grp*8+c)*32UL);
                #define _WD2M(AA,AB,BA,BB,I) { \
                    const uint a0=((AA)&0xF0F0F0F0u)|0x08080808u, a1=(((AA)<<4)&0xF0F0F0F0u)|0x08080808u, a2=((AB)&0xF0F0F0F0u)|0x08080808u, a3=(((AB)<<4)&0xF0F0F0F0u)|0x08080808u; \
                    const uint b0=((BA)&0xF0F0F0F0u)|0x08080808u, b1=(((BA)<<4)&0xF0F0F0F0u)|0x08080808u, b2=((BB)&0xF0F0F0F0u)|0x08080808u, b3=(((BB)<<4)&0xF0F0F0F0u)|0x08080808u; \
                    { const uint4 xv=H4[(ulong)pid0*32UL+cb+(I)]; XELP_MOE_STEP_1(a0,a1,a2,a3,xv,s0.s0) XELP_MOE_STEP_1(b0,b1,b2,b3,xv,s1.s0) } \
                    { const uint4 xv=H4[(ulong)pid1*32UL+cb+(I)]; XELP_MOE_STEP_1(a0,a1,a2,a3,xv,s0.s1) XELP_MOE_STEP_1(b0,b1,b2,b3,xv,s1.s1) } }
                _WD2M(q0.x, q0.y, q1.x, q1.y, 0UL)
                _WD2M(q0.z, q0.w, q1.z, q1.w, 1UL)
                #undef _WD2M
            }
            const float dw0=convert_float(sc0[grp*8]), dw1=convert_float(sc1[grp*8]);
            { const float hs=H_sc[(ulong)pid0*2UL+grp]*smul; acc0.s0=fma(dw0*hs,(float)s0.s0,acc0.s0); acc1.s0=fma(dw1*hs,(float)s1.s0,acc1.s0); }
            { const float hs=H_sc[(ulong)pid1*2UL+grp]*smul; acc0.s1=fma(dw0*hs,(float)s0.s1,acc0.s1); acc1.s1=fma(dw1*hs,(float)s1.s1,acc1.s1); }
        }
        const float pw0=pair_w[pid0], pw1=pair_w[pid1];
        Y_pairs[(ulong)pid0*2048UL+row0]=pw0*acc0.s0; Y_pairs[(ulong)pid0*2048UL+row1]=pw0*acc1.s0;
        Y_pairs[(ulong)pid1*2048UL+row0]=pw1*acc0.s1; Y_pairs[(ulong)pid1*2048UL+row1]=pw1*acc1.s1;
        return;
    }
    if (pcnt <= 4) {
        const int pid0=p0, pid1=p0+1, pid2=p0+2, pid3=(pcnt>3)?(p0+3):p0;
        float4 acc0=(float4)(0.0f), acc1=(float4)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int grp=0; grp<2; ++grp) {
            int4 s0=(int4)(0), s1=(int4)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int c=0; c<8; ++c) {
                const ulong cb=(ulong)(grp*16+c*2);
                const uint4 q0=intel_sub_group_block_read4(qs0+(ulong)(grp*8+c)*32UL);
                const uint4 q1=intel_sub_group_block_read4(qs1+(ulong)(grp*8+c)*32UL);
                #define _WD4M(AA,AB,BA,BB,I) { \
                    const uint a0=((AA)&0xF0F0F0F0u)|0x08080808u, a1=(((AA)<<4)&0xF0F0F0F0u)|0x08080808u, a2=((AB)&0xF0F0F0F0u)|0x08080808u, a3=(((AB)<<4)&0xF0F0F0F0u)|0x08080808u; \
                    const uint b0=((BA)&0xF0F0F0F0u)|0x08080808u, b1=(((BA)<<4)&0xF0F0F0F0u)|0x08080808u, b2=((BB)&0xF0F0F0F0u)|0x08080808u, b3=(((BB)<<4)&0xF0F0F0F0u)|0x08080808u; \
                    { const uint4 xv=H4[(ulong)pid0*32UL+cb+(I)]; XELP_MOE_STEP_1(a0,a1,a2,a3,xv,s0.s0) XELP_MOE_STEP_1(b0,b1,b2,b3,xv,s1.s0) } \
                    { const uint4 xv=H4[(ulong)pid1*32UL+cb+(I)]; XELP_MOE_STEP_1(a0,a1,a2,a3,xv,s0.s1) XELP_MOE_STEP_1(b0,b1,b2,b3,xv,s1.s1) } \
                    { const uint4 xv=H4[(ulong)pid2*32UL+cb+(I)]; XELP_MOE_STEP_1(a0,a1,a2,a3,xv,s0.s2) XELP_MOE_STEP_1(b0,b1,b2,b3,xv,s1.s2) } \
                    { const uint4 xv=H4[(ulong)pid3*32UL+cb+(I)]; XELP_MOE_STEP_1(a0,a1,a2,a3,xv,s0.s3) XELP_MOE_STEP_1(b0,b1,b2,b3,xv,s1.s3) } }
                _WD4M(q0.x, q0.y, q1.x, q1.y, 0UL)
                _WD4M(q0.z, q0.w, q1.z, q1.w, 1UL)
                #undef _WD4M
            }
            const float dw0=convert_float(sc0[grp*8]), dw1=convert_float(sc1[grp*8]);
            { const float hs=H_sc[(ulong)pid0*2UL+grp]*smul; acc0.s0=fma(dw0*hs,(float)s0.s0,acc0.s0); acc1.s0=fma(dw1*hs,(float)s1.s0,acc1.s0); }
            { const float hs=H_sc[(ulong)pid1*2UL+grp]*smul; acc0.s1=fma(dw0*hs,(float)s0.s1,acc0.s1); acc1.s1=fma(dw1*hs,(float)s1.s1,acc1.s1); }
            { const float hs=H_sc[(ulong)pid2*2UL+grp]*smul; acc0.s2=fma(dw0*hs,(float)s0.s2,acc0.s2); acc1.s2=fma(dw1*hs,(float)s1.s2,acc1.s2); }
            { const float hs=H_sc[(ulong)pid3*2UL+grp]*smul; acc0.s3=fma(dw0*hs,(float)s0.s3,acc0.s3); acc1.s3=fma(dw1*hs,(float)s1.s3,acc1.s3); }
        }
        Y_pairs[(ulong)pid0*2048UL+row0]=pair_w[pid0]*acc0.s0; Y_pairs[(ulong)pid0*2048UL+row1]=pair_w[pid0]*acc1.s0;
        Y_pairs[(ulong)pid1*2048UL+row0]=pair_w[pid1]*acc0.s1; Y_pairs[(ulong)pid1*2048UL+row1]=pair_w[pid1]*acc1.s1;
        Y_pairs[(ulong)pid2*2048UL+row0]=pair_w[pid2]*acc0.s2; Y_pairs[(ulong)pid2*2048UL+row1]=pair_w[pid2]*acc1.s2;
        if (pcnt>3) { Y_pairs[(ulong)pid3*2048UL+row0]=pair_w[pid3]*acc0.s3; Y_pairs[(ulong)pid3*2048UL+row1]=pair_w[pid3]*acc1.s3; }
        return;
    }
    for (int bk=0; bk<pcnt; bk+=8) {
        const int rem=pcnt-bk;
        const int pid0=p0+bk+0, pid1=(rem>1)?(p0+bk+1):pid0, pid2=(rem>2)?(p0+bk+2):pid0, pid3=(rem>3)?(p0+bk+3):pid0;
        const int pid4=(rem>4)?(p0+bk+4):pid0, pid5=(rem>5)?(p0+bk+5):pid0, pid6=(rem>6)?(p0+bk+6):pid0, pid7=(rem>7)?(p0+bk+7):pid0;
        float8 acc0=(float8)(0.0f), acc1=(float8)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int grp=0; grp<2; ++grp) {
            int8 s0=(int8)(0), s1=(int8)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int c=0; c<8; ++c) {
                const ulong cb=(ulong)(grp*16+c*2);
                const uint4 q0=intel_sub_group_block_read4(qs0+(ulong)(grp*8+c)*32UL);
                const uint4 q1=intel_sub_group_block_read4(qs1+(ulong)(grp*8+c)*32UL);
                #define _WD8M(AA,AB,BA,BB,I) { \
                    const uint a0=((AA)&0xF0F0F0F0u)|0x08080808u, a1=(((AA)<<4)&0xF0F0F0F0u)|0x08080808u, a2=((AB)&0xF0F0F0F0u)|0x08080808u, a3=(((AB)<<4)&0xF0F0F0F0u)|0x08080808u; \
                    const uint b0=((BA)&0xF0F0F0F0u)|0x08080808u, b1=(((BA)<<4)&0xF0F0F0F0u)|0x08080808u, b2=((BB)&0xF0F0F0F0u)|0x08080808u, b3=(((BB)<<4)&0xF0F0F0F0u)|0x08080808u; \
                    { const uint4 xv=H4[(ulong)pid0*32UL+cb+(I)]; XELP_MOE_STEP_1(a0,a1,a2,a3,xv,s0.s0) XELP_MOE_STEP_1(b0,b1,b2,b3,xv,s1.s0) } \
                    { const uint4 xv=H4[(ulong)pid1*32UL+cb+(I)]; XELP_MOE_STEP_1(a0,a1,a2,a3,xv,s0.s1) XELP_MOE_STEP_1(b0,b1,b2,b3,xv,s1.s1) } \
                    { const uint4 xv=H4[(ulong)pid2*32UL+cb+(I)]; XELP_MOE_STEP_1(a0,a1,a2,a3,xv,s0.s2) XELP_MOE_STEP_1(b0,b1,b2,b3,xv,s1.s2) } \
                    { const uint4 xv=H4[(ulong)pid3*32UL+cb+(I)]; XELP_MOE_STEP_1(a0,a1,a2,a3,xv,s0.s3) XELP_MOE_STEP_1(b0,b1,b2,b3,xv,s1.s3) } \
                    { const uint4 xv=H4[(ulong)pid4*32UL+cb+(I)]; XELP_MOE_STEP_1(a0,a1,a2,a3,xv,s0.s4) XELP_MOE_STEP_1(b0,b1,b2,b3,xv,s1.s4) } \
                    { const uint4 xv=H4[(ulong)pid5*32UL+cb+(I)]; XELP_MOE_STEP_1(a0,a1,a2,a3,xv,s0.s5) XELP_MOE_STEP_1(b0,b1,b2,b3,xv,s1.s5) } \
                    { const uint4 xv=H4[(ulong)pid6*32UL+cb+(I)]; XELP_MOE_STEP_1(a0,a1,a2,a3,xv,s0.s6) XELP_MOE_STEP_1(b0,b1,b2,b3,xv,s1.s6) } \
                    { const uint4 xv=H4[(ulong)pid7*32UL+cb+(I)]; XELP_MOE_STEP_1(a0,a1,a2,a3,xv,s0.s7) XELP_MOE_STEP_1(b0,b1,b2,b3,xv,s1.s7) } }
                _WD8M(q0.x, q0.y, q1.x, q1.y, 0UL)
                _WD8M(q0.z, q0.w, q1.z, q1.w, 1UL)
                #undef _WD8M
            }
            const float dw0=convert_float(sc0[grp*8]), dw1=convert_float(sc1[grp*8]);
            { const float hs=H_sc[(ulong)pid0*2UL+grp]*smul; acc0.s0=fma(dw0*hs,(float)s0.s0,acc0.s0); acc1.s0=fma(dw1*hs,(float)s1.s0,acc1.s0); }
            { const float hs=H_sc[(ulong)pid1*2UL+grp]*smul; acc0.s1=fma(dw0*hs,(float)s0.s1,acc0.s1); acc1.s1=fma(dw1*hs,(float)s1.s1,acc1.s1); }
            { const float hs=H_sc[(ulong)pid2*2UL+grp]*smul; acc0.s2=fma(dw0*hs,(float)s0.s2,acc0.s2); acc1.s2=fma(dw1*hs,(float)s1.s2,acc1.s2); }
            { const float hs=H_sc[(ulong)pid3*2UL+grp]*smul; acc0.s3=fma(dw0*hs,(float)s0.s3,acc0.s3); acc1.s3=fma(dw1*hs,(float)s1.s3,acc1.s3); }
            { const float hs=H_sc[(ulong)pid4*2UL+grp]*smul; acc0.s4=fma(dw0*hs,(float)s0.s4,acc0.s4); acc1.s4=fma(dw1*hs,(float)s1.s4,acc1.s4); }
            { const float hs=H_sc[(ulong)pid5*2UL+grp]*smul; acc0.s5=fma(dw0*hs,(float)s0.s5,acc0.s5); acc1.s5=fma(dw1*hs,(float)s1.s5,acc1.s5); }
            { const float hs=H_sc[(ulong)pid6*2UL+grp]*smul; acc0.s6=fma(dw0*hs,(float)s0.s6,acc0.s6); acc1.s6=fma(dw1*hs,(float)s1.s6,acc1.s6); }
            { const float hs=H_sc[(ulong)pid7*2UL+grp]*smul; acc0.s7=fma(dw0*hs,(float)s0.s7,acc0.s7); acc1.s7=fma(dw1*hs,(float)s1.s7,acc1.s7); }
        }
        Y_pairs[(ulong)pid0*2048UL+row0]=pair_w[pid0]*acc0.s0; Y_pairs[(ulong)pid0*2048UL+row1]=pair_w[pid0]*acc1.s0;
        if (rem>1) { Y_pairs[(ulong)pid1*2048UL+row0]=pair_w[pid1]*acc0.s1; Y_pairs[(ulong)pid1*2048UL+row1]=pair_w[pid1]*acc1.s1; }
        if (rem>2) { Y_pairs[(ulong)pid2*2048UL+row0]=pair_w[pid2]*acc0.s2; Y_pairs[(ulong)pid2*2048UL+row1]=pair_w[pid2]*acc1.s2; }
        if (rem>3) { Y_pairs[(ulong)pid3*2048UL+row0]=pair_w[pid3]*acc0.s3; Y_pairs[(ulong)pid3*2048UL+row1]=pair_w[pid3]*acc1.s3; }
        if (rem>4) { Y_pairs[(ulong)pid4*2048UL+row0]=pair_w[pid4]*acc0.s4; Y_pairs[(ulong)pid4*2048UL+row1]=pair_w[pid4]*acc1.s4; }
        if (rem>5) { Y_pairs[(ulong)pid5*2048UL+row0]=pair_w[pid5]*acc0.s5; Y_pairs[(ulong)pid5*2048UL+row1]=pair_w[pid5]*acc1.s5; }
        if (rem>6) { Y_pairs[(ulong)pid6*2048UL+row0]=pair_w[pid6]*acc0.s6; Y_pairs[(ulong)pid6*2048UL+row1]=pair_w[pid6]*acc1.s6; }
        if (rem>7) { Y_pairs[(ulong)pid7*2048UL+row0]=pair_w[pid7]*acc0.s7; Y_pairs[(ulong)pid7*2048UL+row1]=pair_w[pid7]*acc1.s7; }
    }
}
#undef _UW4_UNPACK_AND_DO
#undef XELP_MOE_STEP_1
#undef XELP_MOE_STEP_2
#undef XELP_MOE_STEP_4
#undef XELP_MOE_STEP_8
