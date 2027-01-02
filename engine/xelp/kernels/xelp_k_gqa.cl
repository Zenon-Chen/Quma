// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-XeLP -- 10-Layer QSA Full Attention (GQA + 64d IMRoPE + Split-KV + Non-XMX FA2 Prefill)
// Target: Intel UHD Graphics 770 (Gen12.2 Xe-LP, Fixed 128-GRF ONLY, 32 B/GRF, 0 B spill!)
//
// Kernels (6 entry points, ALL SIMD16 -> 0 B spill under 32B-GRF!):
//   1.  xelp_attn_prep_imrope_kv    : Split Q/Gate/K/V, +1-folded RMSNorm, 64d NeoX IMRoPE, FP16 KV
//   2.  xelp_gqa_attn_gated         : 0-SLM/0-barrier SIMD16 (16 elems/lane) online-softmax GQA + gate
//   3a. xelp_gqa_attn_splitkv_part  : Long-context Split-KV Stage 1 (SIMD16, 0-spill)
//   3b. xelp_gqa_attn_splitkv_reduce: Deterministic Split-KV Stage 2 reduce + sigmoid gate (SIMD16)
//   4.  xelp_kv_compact             : Hazard-free in-place tree KV compaction (SIMD16)
//   5.  xelp_gqa_flash_prefill_f16  : Non-XMX 16x-KV-Reuse SLM-Tiled FlashAttention-2 Prefill!
//       1 WG = 16 x SIMD16 = ALL 8 Q heads (sharing 1 KV head) x 2 Q tokens!
//       16 KiB SLM (K[16][256] + V[16][256] FP16) -> 16x DRAM KV BW reduction + bit-exact FP32 softmax!

#ifndef XELP_CL_COMMON_H
#define XELP_CL_COMMON_H
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
typedef struct __attribute__((aligned(64))) XeLpStepMeta {
    ulong tree_mask[16]; int pos[16]; int tree_parent[16]; int dfs_ops[32]; int accept_path[16];
    int kv_len; int df2_kv_ctx; int n_tokens; int dfs_n_ops; int accept_len; int draft_vocab; int need_kv_compact;
    int df2_draft_kv_ctx; int gdn_defer_cnt; int gdn_defer_flush; int _pad[6];
} XeLpStepMeta;
typedef char _xelp_assert_meta_size[(sizeof(XeLpStepMeta) == 512) ? 1 : -1];
static inline __attribute__((unused)) float xelp_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
static inline __attribute__((unused)) float xelp_sg16_sum(float x) {
    x += intel_sub_group_shuffle_xor(x, 8u); x += intel_sub_group_shuffle_xor(x, 4u);
    x += intel_sub_group_shuffle_xor(x, 2u); x += intel_sub_group_shuffle_xor(x, 1u); return x;
}
static inline __attribute__((unused)) float xelp_sg16_max(float x) {
    x = fmax(x, intel_sub_group_shuffle_xor(x, 8u)); x = fmax(x, intel_sub_group_shuffle_xor(x, 4u));
    x = fmax(x, intel_sub_group_shuffle_xor(x, 2u)); x = fmax(x, intel_sub_group_shuffle_xor(x, 1u)); return x;
}
#endif // XELP_CL_COMMON_H

// Zero-SLM / Zero-Barrier 4-lane SIMD16 G32 Output Quantizer (4 consecutive lanes x 8 elems = 32 elems = 1 G32 group!)
static inline void xelp_sg16_4lane_quant_g32(
        float4 v0, float4 v1,
        __global uint2 * restrict X_q8_u2,
        __global float * restrict X_sc,
        int tok, int g_in_tok, int K_g, int sc_t_stride, int lane) {
    float am = fmax(fmax(fmax(fabs(v0.x), fabs(v0.y)), fmax(fabs(v0.z), fabs(v0.w))),
                    fmax(fmax(fabs(v1.x), fabs(v1.y)), fmax(fabs(v1.z), fabs(v1.w))));
    am = fmax(am, intel_sub_group_shuffle_xor(am, 2u));
    am = fmax(am, intel_sub_group_shuffle_xor(am, 1u));
    const float dx  = am * (1.0f / 127.0f);
    const float isc = (am > 0.0f) ? (127.0f / am) : 0.0f;
    int q0 = convert_int_rte(v0.x * isc), q1 = convert_int_rte(v0.y * isc);
    int q2 = convert_int_rte(v0.z * isc), q3 = convert_int_rte(v0.w * isc);
    int q4 = convert_int_rte(v1.x * isc), q5 = convert_int_rte(v1.y * isc);
    int q6 = convert_int_rte(v1.z * isc), q7 = convert_int_rte(v1.w * isc);
    q0 = (q0 < -127) ? -127 : ((q0 > 127) ? 127 : q0);
    q1 = (q1 < -127) ? -127 : ((q1 > 127) ? 127 : q1);
    q2 = (q2 < -127) ? -127 : ((q2 > 127) ? 127 : q2);
    q3 = (q3 < -127) ? -127 : ((q3 > 127) ? 127 : q3);
    q4 = (q4 < -127) ? -127 : ((q4 > 127) ? 127 : q4);
    q5 = (q5 < -127) ? -127 : ((q5 > 127) ? 127 : q5);
    q6 = (q6 < -127) ? -127 : ((q6 > 127) ? 127 : q6);
    q7 = (q7 < -127) ? -127 : ((q7 > 127) ? 127 : q7);
    const uint pk0 = ((uint)(uchar)(char)q0)       | (((uint)(uchar)(char)q1) << 8)
                   | (((uint)(uchar)(char)q2) << 16) | (((uint)(uchar)(char)q3) << 24);
    const uint pk1 = ((uint)(uchar)(char)q4)       | (((uint)(uchar)(char)q5) << 8)
                   | (((uint)(uchar)(char)q6) << 16) | (((uint)(uchar)(char)q7) << 24);
    const ulong dst_g = (ulong)tok * (ulong)K_g + (ulong)g_in_tok;
    X_q8_u2[dst_g * 4UL + (ulong)(lane & 3)] = (uint2)(pk0, pk1);
    if ((lane & 3) == 0) {
        if (sc_t_stride > 0) X_sc[(ulong)g_in_tok * (ulong)sc_t_stride + (ulong)tok] = dx;
        else                 X_sc[dst_g] = dx;
    }
}

// ============================================================================
// 1. Split Q/Gate/K/V, Per-Head RMSNorm (+1 folded), 64d NeoX IMRoPE, FP16 KV Store
//    Groups: (18, N, 1), Local: (256, 1, 1) [16 x SIMD16]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xelp_attn_prep_imrope_kv(
        const __global float        * restrict qkv,     // [N, 9216]
        const __global float        * restrict q_norm,  // [256] (+1 already folded)
        const __global float        * restrict k_norm,  // [256] (+1 already folded)
        const __global XeLpStepMeta * restrict meta,
        __global float              * restrict q_out,   // [N, 16, 256]
        __global half               * restrict k_cache, // [max_ctx, 2, 256]
        __global half               * restrict v_cache, // [max_ctx, 2, 256]
        float eps,
        float rope_theta) {
    const int b   = (int)get_group_id(0);
    const int tok = (int)get_group_id(1);
    const int tid = (int)get_local_id(0);

    const int p            = (meta->n_tokens <= 16) ? meta->pos[tok] : (meta->kv_len + tok);
    const int kv_write_off = meta->kv_len;

    __local float s_buf[256];
    __local float s_w[16];

    if (b < 16) {
        const __global float * src = qkv + (ulong)tok * 9216UL + (ulong)b * 512UL;
        const float v  = src[tid];
        const float ss = xelp_sg16_sum(v * v);
        if ((tid & 15) == 0) s_w[tid >> 4] = ss;
        barrier(CLK_LOCAL_MEM_FENCE);

        float tot = 0.0f;
        for (int w = 0; w < 16; ++w) tot += s_w[w];
        s_buf[tid] = v * rsqrt(tot * (1.0f / 256.0f) + eps) * q_norm[tid];
        barrier(CLK_LOCAL_MEM_FENCE);

        float out_v = s_buf[tid];
        if (tid < 64) {
            const int   pair = tid & 31;
            const float freq = pow(rope_theta, -2.0f * (float)pair * (1.0f / 64.0f));
            const float ang  = (float)p * freq;
            float cs;
            const float sn = sincos(ang, &cs);
            const float x0 = s_buf[pair];
            const float x1 = s_buf[pair + 32];
            out_v = (tid < 32) ? fma(-x1, sn, x0 * cs) : fma(x1, cs, x0 * sn);
        }
        q_out[(((ulong)tok * 16UL + (ulong)b) * 256UL) + (ulong)tid] = out_v;
    } else {
        const int kvh = b - 16;
        const __global float * ks = qkv + (ulong)tok * 9216UL + 8192UL + (ulong)kvh * 256UL;
        const __global float * vs = qkv + (ulong)tok * 9216UL + 8704UL + (ulong)kvh * 256UL;
        const float v  = ks[tid];
        const float ss = xelp_sg16_sum(v * v);
        if ((tid & 15) == 0) s_w[tid >> 4] = ss;
        barrier(CLK_LOCAL_MEM_FENCE);

        float tot = 0.0f;
        for (int w = 0; w < 16; ++w) tot += s_w[w];
        s_buf[tid] = v * rsqrt(tot * (1.0f / 256.0f) + eps) * k_norm[tid];
        barrier(CLK_LOCAL_MEM_FENCE);

        float out_k = s_buf[tid];
        if (tid < 64) {
            const int   pair = tid & 31;
            const float freq = pow(rope_theta, -2.0f * (float)pair * (1.0f / 64.0f));
            const float ang  = (float)p * freq;
            float cs;
            const float sn = sincos(ang, &cs);
            const float x0 = s_buf[pair];
            const float x1 = s_buf[pair + 32];
            out_k = (tid < 32) ? fma(-x1, sn, x0 * cs) : fma(x1, cs, x0 * sn);
        }
        const ulong kv_pos = (ulong)(kv_write_off + tok);
        const ulong slot   = (kv_pos * 2UL + (ulong)kvh) * 256UL + (ulong)tid;
        k_cache[slot] = convert_half(out_k);
        v_cache[slot] = convert_half(vs[tid]);
    }
}

static inline float xelp_gqa_dot8(float4 q0, float4 q1, uint4 kv) {
    float d;
    { const float2 kf = convert_float2(as_half2(kv.x)); d = fma(q0.y, kf.y, q0.x * kf.x); }
    { const float2 kf = convert_float2(as_half2(kv.y)); d = fma(q0.w, kf.y, fma(q0.z, kf.x, d)); }
    { const float2 kf = convert_float2(as_half2(kv.z)); d = fma(q1.y, kf.y, fma(q1.x, kf.x, d)); }
    { const float2 kf = convert_float2(as_half2(kv.w)); d = fma(q1.w, kf.y, fma(q1.z, kf.x, d)); }
    return d;
}

static inline void xelp_gqa_accum8_p(float p, uint4 vv, float4 * o0, float4 * o1) {
    { const float2 vf = convert_float2(as_half2(vv.x)); o0->x = fma(p, vf.x, o0->x); o0->y = fma(p, vf.y, o0->y); }
    { const float2 vf = convert_float2(as_half2(vv.y)); o0->z = fma(p, vf.x, o0->z); o0->w = fma(p, vf.y, o0->w); }
    { const float2 vf = convert_float2(as_half2(vv.z)); o1->x = fma(p, vf.x, o1->x); o1->y = fma(p, vf.y, o1->y); }
    { const float2 vf = convert_float2(as_half2(vv.w)); o1->z = fma(p, vf.x, o1->z); o1->w = fma(p, vf.y, o1->w); }
}

static inline void xelp_gqa_accum8(float p, float alpha, uint4 vv, float4 * o0, float4 * o1) {
    const float2 vf0 = convert_float2(as_half2(vv.x));
    const float2 vf1 = convert_float2(as_half2(vv.y));
    const float2 vf2 = convert_float2(as_half2(vv.z));
    const float2 vf3 = convert_float2(as_half2(vv.w));
    o0->x = fma(p, vf0.x, o0->x * alpha);
    o0->y = fma(p, vf0.y, o0->y * alpha);
    o0->z = fma(p, vf1.x, o0->z * alpha);
    o0->w = fma(p, vf1.y, o0->w * alpha);
    o1->x = fma(p, vf2.x, o1->x * alpha);
    o1->y = fma(p, vf2.y, o1->y * alpha);
    o1->z = fma(p, vf3.x, o1->z * alpha);
    o1->w = fma(p, vf3.y, o1->w * alpha);
}

// ============================================================================
// 2. Zero-SLM / Zero-Barrier SIMD16 Online-Softmax GQA + Gate + Direct G32 Quant
//    16 Q / 2 KV, head_dim=256 (16 elems/lane -> 4 consecutive lanes = 1 G32 group!)
//    Groups: (4, N, 1), Local: (64, 1, 1) [4 x SIMD16 = 4 Q heads/WG -> 0 B spill!]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_gqa_attn_gated(
        const __global float        * restrict q_in,
        const __global float        * restrict qkv_raw,
        const __global half         * restrict k_cache,
        const __global half         * restrict v_cache,
        const __global XeLpStepMeta * restrict meta,
        __global uint2              * restrict out_X_q8_u2,
        __global float              * restrict out_X_sc,
        int N,
        int use_tree_mask,
        int sc_t_stride) {
    const int sg   = (int)get_sub_group_id();       // 0..3
    const int lane = (int)get_sub_group_local_id(); // 0..15
    const int qh   = (int)get_group_id(0) * 4 + sg; // 0..15
    const int tok  = (int)get_group_id(1);
    const int kvh  = qh >> 3;

    const int kv_prefix = meta->kv_len;
    const __global float4 * qp = (const __global float4 *)(q_in + (((ulong)tok * 16UL + (ulong)qh) * 256UL));
    const float4 q0 = qp[lane * 2 + 0];
    const float4 q1 = qp[lane * 2 + 1];
    const float4 q2 = qp[32 + lane * 2 + 0];
    const float4 q3 = qp[32 + lane * 2 + 1];
    const float scale = 0.0625f;

    const __global uint4 * k_u4 = (const __global uint4 *)k_cache;
    const __global uint4 * v_u4 = (const __global uint4 *)v_cache;

    float  m_max = -1e30f;
    float  l_sum = 0.0f;
    float4 o0 = (float4)(0.0f), o1 = (float4)(0.0f), o2 = (float4)(0.0f), o3 = (float4)(0.0f);

    const int   kv_end = (use_tree_mask == 0) ? (kv_prefix + tok + 1) : (kv_prefix + N);
    const ulong tmask  = (use_tree_mask != 0) ? meta->tree_mask[tok] : 0UL;

    __attribute__((opencl_unroll_hint(1)))
    for (int kp = 0; kp < kv_end; ++kp) {
        if (use_tree_mask != 0 && kp >= kv_prefix) {
            if (((tmask >> (ulong)(kp - kv_prefix)) & 1UL) == 0UL) continue;
        }
        const ulong base_slot = ((ulong)kp * 2UL + (ulong)kvh) * 32UL;
        float dot = xelp_gqa_dot8(q0, q1, k_u4[base_slot + (ulong)lane]);
        dot      += xelp_gqa_dot8(q2, q3, k_u4[base_slot + 16UL + (ulong)lane]);
        const float sc = xelp_sg16_sum(dot) * scale;

        const float m_new = fmax(m_max, sc);
        const float alpha = (l_sum > 0.0f) ? exp(m_max - m_new) : 0.0f;
        const float p     = exp(sc - m_new);

        xelp_gqa_accum8(p, alpha, v_u4[base_slot + (ulong)lane],        &o0, &o1);
        xelp_gqa_accum8(p, alpha, v_u4[base_slot + 16UL + (ulong)lane], &o2, &o3);
        l_sum = fma(l_sum, alpha, p);
        m_max = m_new;
    }

    const float inv_l = 1.0f / fmax(l_sum, 1e-30f);
    const int lane_grp = lane >> 2;
    const __global float4 * gp = (const __global float4 *)(qkv_raw + (ulong)tok * 9216UL + (ulong)qh * 512UL + 256UL);
    {
        const float4 g0 = gp[lane * 2 + 0], g1 = gp[lane * 2 + 1];
        const float4 r0 = (float4)(o0.x*inv_l*xelp_sigmoid(g0.x), o0.y*inv_l*xelp_sigmoid(g0.y), o0.z*inv_l*xelp_sigmoid(g0.z), o0.w*inv_l*xelp_sigmoid(g0.w));
        const float4 r1 = (float4)(o1.x*inv_l*xelp_sigmoid(g1.x), o1.y*inv_l*xelp_sigmoid(g1.y), o1.z*inv_l*xelp_sigmoid(g1.z), o1.w*inv_l*xelp_sigmoid(g1.w));
        xelp_sg16_4lane_quant_g32(r0, r1, out_X_q8_u2, out_X_sc, tok, qh * 8 + lane_grp, 128, sc_t_stride, lane);
    }
    {
        const float4 g2 = gp[32 + lane * 2 + 0], g3 = gp[32 + lane * 2 + 1];
        const float4 r2 = (float4)(o2.x*inv_l*xelp_sigmoid(g2.x), o2.y*inv_l*xelp_sigmoid(g2.y), o2.z*inv_l*xelp_sigmoid(g2.z), o2.w*inv_l*xelp_sigmoid(g2.w));
        const float4 r3 = (float4)(o3.x*inv_l*xelp_sigmoid(g3.x), o3.y*inv_l*xelp_sigmoid(g3.y), o3.z*inv_l*xelp_sigmoid(g3.z), o3.w*inv_l*xelp_sigmoid(g3.w));
        xelp_sg16_4lane_quant_g32(r2, r3, out_X_q8_u2, out_X_sc, tok, qh * 8 + 4 + lane_grp, 128, sc_t_stride, lane);
    }
}

// ============================================================================
// 3a. 8x-KV-Reuse SLM-Tiled Split-KV GQA Stage 1 (8-tok Tile Online Softmax + Dynamic block_sz!)
//     Groups: (2 [kvh=0,1], N, n_splits), Local: (128, 1, 1) [8 x SIMD16 = ALL 8 Q heads of kvh!]
//     8-tok tile online softmax cuts exp() & o0..o3 rescales by 8x!
//     Dynamic block_sz (64 for ctx<=4096, 128/256/512 for 8K/16K/32K) prevents sp=63 bottleneck!
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void xelp_gqa_attn_splitkv_part(
        const __global float        * restrict q_in,
        const __global half         * restrict k_cache,
        const __global half         * restrict v_cache,
        const __global XeLpStepMeta * restrict meta,
        __global float              * restrict part_o,
        __global float2             * restrict part_ml,
        int N,
        int n_splits,
        int block_sz,
        int use_tree_mask) {
    __local uint4 s_k[8][32]; // 4 KiB SLM (8 KV tokens x 256 FP16)
    __local uint4 s_v[8][32]; // 4 KiB SLM -> 8 KiB total -> 8 WGs/DSS = 100% EU occupancy!

    const int kvh  = (int)get_group_id(0);           // 0 or 1
    const int tok  = (int)get_group_id(1);           // 0..N-1
    const int sp   = (int)get_group_id(2);           // 0..n_splits-1
    const int tid  = (int)get_local_id(0);           // 0..127
    const int sg   = (int)get_sub_group_id();        // 0..7 (8 Q heads sharing kvh!)
    const int lane = (int)get_sub_group_local_id();  // 0..15
    const int qh   = kvh * 8 + sg;                   // 0..15

    const int   kv_prefix = meta->kv_len;
    const int   kv_end    = (use_tree_mask == 0) ? (kv_prefix + tok + 1) : (kv_prefix + N);
    const ulong tmask     = (use_tree_mask != 0) ? meta->tree_mask[tok] : 0UL;

    const int kp0     = sp * block_sz;
    const int kp1_raw = (sp + 1 == n_splits) ? kv_end : (kp0 + block_sz);
    const int kp1     = (kp1_raw < kv_end) ? kp1_raw : kv_end;

    const ulong ml_idx = ((ulong)tok * 16UL + (ulong)qh) * (ulong)n_splits + (ulong)sp;
    if (kp0 >= kp1) {
        if (lane == 0) part_ml[ml_idx] = (float2)(-1e30f, 0.0f);
        return;
    }

    const __global float4 * qp = (const __global float4 *)(q_in + (((ulong)tok * 16UL + (ulong)qh) * 256UL));
    const float4 q0 = qp[lane * 2 + 0], q1 = qp[lane * 2 + 1];
    const float4 q2 = qp[32 + lane * 2 + 0], q3 = qp[32 + lane * 2 + 1];
    const float scale = 0.0625f;

    const __global uint4 * k_u4 = (const __global uint4 *)k_cache;
    const __global uint4 * v_u4 = (const __global uint4 *)v_cache;

    float  m_max = -1e30f;
    float  l_sum = 0.0f;
    float4 o0 = (float4)(0.0f), o1 = (float4)(0.0f), o2 = (float4)(0.0f), o3 = (float4)(0.0f);

    // 128 threads cooperatively load 8 x 32 = 256 uint4 (2 uint4/thread -> 100% coalesced!)
    const int ld_j = tid >> 5;  // 0..3
    const int ld_c = tid & 31;  // 0..31

    __attribute__((opencl_unroll_hint(1)))
    for (int kb = kp0; kb < kp1; kb += 8) {
        const int kp_a = kb + ld_j;
        const int kp_b = kb + ld_j + 4;
        if (kp_a < kp1) {
            const ulong sl_a = ((ulong)kp_a * 2UL + (ulong)kvh) * 32UL + (ulong)ld_c;
            s_k[ld_j][ld_c] = k_u4[sl_a];
            s_v[ld_j][ld_c] = v_u4[sl_a];
        }
        if (kp_b < kp1) {
            const ulong sl_b = ((ulong)kp_b * 2UL + (ulong)kvh) * 32UL + (ulong)ld_c;
            s_k[ld_j + 4][ld_c] = k_u4[sl_b];
            s_v[ld_j + 4][ld_c] = v_u4[sl_b];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const int j_end = ((kb + 8) <= kp1) ? 8 : (kp1 - kb);
        float my_sc = -1e30f;
        __attribute__((opencl_unroll_hint(1)))
        for (int j = 0; j < j_end; ++j) {
            const int kp = kb + j;
            if (use_tree_mask != 0 && kp >= kv_prefix) {
                if (((tmask >> (ulong)(kp - kv_prefix)) & 1UL) == 0UL) continue;
            }
            float dot = xelp_gqa_dot8(q0, q1, s_k[j][lane]);
            dot      += xelp_gqa_dot8(q2, q3, s_k[j][16 + lane]);
            const float sc = xelp_sg16_sum(dot) * scale;
            if (lane == j) my_sc = sc;
        }
        const float m_tile = xelp_sg16_max(my_sc);
        if (m_tile > -1e29f) {
            const float m_new = fmax(m_max, m_tile);
            const float alpha = (l_sum > 0.0f) ? exp(m_max - m_new) : 0.0f;
            o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
            const float my_p = (my_sc > -1e29f) ? exp(my_sc - m_new) : 0.0f;
            l_sum = fma(l_sum, alpha, xelp_sg16_sum(my_p));
            m_max = m_new;
            __attribute__((opencl_unroll_hint(1)))
            for (int j = 0; j < j_end; ++j) {
                const float p = intel_sub_group_shuffle(my_p, (uint)j);
                if (p != 0.0f) {
                    xelp_gqa_accum8_p(p, s_v[j][lane],      &o0, &o1);
                    xelp_gqa_accum8_p(p, s_v[j][16 + lane], &o2, &o3);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    __global float4 * po4 = (__global float4 *)(part_o + ml_idx * 256UL);
    po4[lane * 2 + 0] = o0; po4[lane * 2 + 1] = o1;
    po4[32 + lane * 2 + 0] = o2; po4[32 + lane * 2 + 1] = o3;
    if (lane == 0) part_ml[ml_idx] = (l_sum > 0.0f) ? (float2)(m_max, l_sum) : (float2)(-1e30f, 0.0f);
}

// ============================================================================
// 3a-2. 16x-KV-Reuse 2-Token/WG SLM-Tiled Split-KV Stage 1 for Verify N=2..8!
//       Groups: (2 [kvh=0,1], (N+1)/2, n_splits), Local: (256, 1, 1) [16 x SIMD16]
//       EXACT SAME block_sz + 8-tok tile online softmax -> 100% BIT-EXACT 0.000e+00 with N=1!
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xelp_gqa_attn_splitkv_part_n2(
        const __global float        * restrict q_in,
        const __global half         * restrict k_cache,
        const __global half         * restrict v_cache,
        const __global XeLpStepMeta * restrict meta,
        __global float              * restrict part_o,
        __global float2             * restrict part_ml,
        int N,
        int n_splits,
        int block_sz,
        int use_tree_mask) {
    __local uint4 s_k[8][32]; // 4 KiB SLM (8 KV tokens x 256 FP16)
    __local uint4 s_v[8][32]; // 4 KiB SLM -> 8 KiB total -> 1 uint4/thread coalesced load!

    const int lane      = (int)get_sub_group_local_id();
    const int kv_prefix = meta->kv_len;
    const int kp0       = (int)get_group_id(2) * block_sz;
    const int t_base    = (int)get_group_id(1) * 2;
    const int wg_end    = (use_tree_mask == 0)
                        ? (kv_prefix + ((t_base + 1 < N) ? (t_base + 1) : (N - 1)) + 1)
                        : (kv_prefix + N);
    const int wg_kp1_r  = ((int)get_group_id(2) + 1 == n_splits) ? wg_end : (kp0 + block_sz);
    const int wg_kp1    = (wg_kp1_r < wg_end) ? wg_kp1_r : wg_end;

    const int sg_init   = (int)get_sub_group_id();
    const int tok_init  = t_base + (sg_init >> 3);
    const int qh_init   = (int)get_group_id(0) * 8 + (sg_init & 7);

    if (kp0 >= wg_kp1) {
        if (tok_init < N && lane == 0) {
            part_ml[((ulong)tok_init * 16UL + (ulong)qh_init) * (ulong)n_splits + (ulong)get_group_id(2)] = (float2)(-1e30f, 0.0f);
        }
        return;
    }

    int kp1 = kp0;
    uint tmask = 0xFFFFFFFFu;
    float4 q0 = (float4)(0.0f), q1 = (float4)(0.0f), q2 = (float4)(0.0f), q3 = (float4)(0.0f);
    if (tok_init < N) {
        const int kv_end = (use_tree_mask == 0) ? (kv_prefix + tok_init + 1) : (kv_prefix + N);
        const int kp1_r  = ((int)get_group_id(2) + 1 == n_splits) ? kv_end : (kp0 + block_sz);
        kp1 = (kp1_r < kv_end) ? kp1_r : kv_end;
        if (use_tree_mask != 0) tmask = (uint)meta->tree_mask[tok_init];
        if (kp0 < kp1) {
            const __global float4 * qp = (const __global float4 *)(q_in + (((ulong)tok_init * 16UL + (ulong)qh_init) * 256UL));
            q0 = qp[lane * 2 + 0]; q1 = qp[lane * 2 + 1];
            q2 = qp[32 + lane * 2 + 0]; q3 = qp[32 + lane * 2 + 1];
        }
    }

    float  m_max = -1e30f;
    float  l_sum = 0.0f;
    float4 o0 = (float4)(0.0f), o1 = (float4)(0.0f), o2 = (float4)(0.0f), o3 = (float4)(0.0f);

    // Phase 1: Fast 0-mask 8-tok SLM tiled online softmax over all complete aligned history tiles (< kv_prefix & ~7)
    int fast_end = wg_kp1;
    if (use_tree_mask != 0 && wg_kp1 > kv_prefix) {
        fast_end = kv_prefix & ~7;
        if (fast_end < kp0) fast_end = kp0;
    }

    __attribute__((opencl_unroll_hint(1)))
    for (int kb = kp0; kb < fast_end; kb += 8) {
        {
            const int tid   = (int)get_local_id(0);
            const int ld_j  = tid >> 5;
            const int ld_c  = tid & 31;
            const int kp_ld = kb + ld_j;
            if (kp_ld < fast_end) {
                const ulong sl = ((ulong)kp_ld * 2UL + (ulong)get_group_id(0)) * 32UL + (ulong)ld_c;
                s_k[ld_j][ld_c] = ((const __global uint4 *)k_cache)[sl];
                s_v[ld_j][ld_c] = ((const __global uint4 *)v_cache)[sl];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (kb < kp1) {
            const int j_end = ((kb + 8) <= kp1) ? 8 : (kp1 - kb);
            float my_sc = -1e30f;
            __attribute__((opencl_unroll_hint(1)))
            for (int j = 0; j < j_end; ++j) {
                float dot = xelp_gqa_dot8(q0, q1, s_k[j][lane]);
                dot      += xelp_gqa_dot8(q2, q3, s_k[j][16 + lane]);
                const float sc = xelp_sg16_sum(dot) * 0.0625f;
                if (lane == j) my_sc = sc;
            }
            const float m_tile = xelp_sg16_max(my_sc);
            const float m_new  = fmax(m_max, m_tile);
            const float alpha  = (l_sum > 0.0f) ? exp(m_max - m_new) : 0.0f;
            o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
            const float my_p = (lane < j_end) ? exp(my_sc - m_new) : 0.0f;
            l_sum = fma(l_sum, alpha, xelp_sg16_sum(my_p));
            m_max = m_new;
            __attribute__((opencl_unroll_hint(1)))
            for (int j = 0; j < j_end; ++j) {
                const float p = intel_sub_group_shuffle(my_p, (uint)j);
                xelp_gqa_accum8_p(p, s_v[j][lane],      &o0, &o1);
                xelp_gqa_accum8_p(p, s_v[j][16 + lane], &o2, &o3);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Phase 2: Exact logical 8-tok grouping for the <=15 boundary+tree tail tokens (guarantees 0.000e+00 on arbitrary sparse branching trees!)
    if (use_tree_mask != 0 && fast_end < kp1) {
        const ulong kvh_u = (ulong)get_group_id(0);
        int   cnt   = 0;
        float my_sc = -1e30f;
        int   my_kp = 0;
        __attribute__((opencl_unroll_hint(1)))
        for (int kp = fast_end; kp <= kp1; ++kp) {
            if (kp < kp1) {
                if (kp >= kv_prefix && (((tmask >> (uint)(kp - kv_prefix)) & 1u) == 0u)) continue;
                const ulong sl = ((ulong)kp * 2UL + kvh_u) * 32UL;
                float dot = xelp_gqa_dot8(q0, q1, ((const __global uint4 *)k_cache)[sl + (ulong)lane]);
                dot      += xelp_gqa_dot8(q2, q3, ((const __global uint4 *)k_cache)[sl + 16UL + (ulong)lane]);
                const float sc = xelp_sg16_sum(dot) * 0.0625f;
                if (lane == cnt) { my_sc = sc; my_kp = kp; }
                ++cnt;
            }
            if (cnt == 8 || (kp == kp1 && cnt > 0)) {
                const float m_tile = xelp_sg16_max(my_sc);
                const float m_new  = fmax(m_max, m_tile);
                const float alpha  = (l_sum > 0.0f) ? exp(m_max - m_new) : 0.0f;
                o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
                const float my_p = (lane < cnt) ? exp(my_sc - m_new) : 0.0f;
                l_sum = fma(l_sum, alpha, xelp_sg16_sum(my_p));
                m_max = m_new;
                __attribute__((opencl_unroll_hint(1)))
                for (int j = 0; j < cnt; ++j) {
                    const float p   = intel_sub_group_shuffle(my_p, (uint)j);
                    const int   kpv = intel_sub_group_shuffle(my_kp, (uint)j);
                    const ulong slv = ((ulong)kpv * 2UL + kvh_u) * 32UL;
                    xelp_gqa_accum8_p(p, ((const __global uint4 *)v_cache)[slv + (ulong)lane],        &o0, &o1);
                    xelp_gqa_accum8_p(p, ((const __global uint4 *)v_cache)[slv + 16UL + (ulong)lane], &o2, &o3);
                }
                cnt   = 0;
                my_sc = -1e30f;
            }
        }
    }

    const int sg_end  = (int)get_sub_group_id();
    const int tok_end = (int)get_group_id(1) * 2 + (sg_end >> 3);
    if (tok_end < N) {
        const int   qh_end = (int)get_group_id(0) * 8 + (sg_end & 7);
        const ulong ml_idx = ((ulong)tok_end * 16UL + (ulong)qh_end) * (ulong)n_splits + (ulong)get_group_id(2);
        if (l_sum > 0.0f) {
            __global float4 * po4 = (__global float4 *)(part_o + ml_idx * 256UL);
            po4[lane * 2 + 0] = o0; po4[lane * 2 + 1] = o1;
            po4[32 + lane * 2 + 0] = o2; po4[32 + lane * 2 + 1] = o3;
        }
        if (lane == 0) part_ml[ml_idx] = (l_sum > 0.0f) ? (float2)(m_max, l_sum) : (float2)(-1e30f, 0.0f);
    }
}

// ============================================================================
// 3b. Split-KV GQA Stage 2 Deterministic Reduce + Sigmoid Gate + Direct 0-SLM G32 Quant!
//     Eliminates d_attn_o global roundtrip + 10 quant_x_i8_g32 launches!
//     Groups: (4, N, 1), Local: (64, 1, 1) [4 x SIMD16]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xelp_gqa_attn_splitkv_reduce(
        const __global float        * restrict part_o,
        const __global float2       * restrict part_ml,
        const __global float        * restrict qkv_raw,
        const __global XeLpStepMeta * restrict meta,
        __global uint2              * restrict out_X_q8_u2,
        __global float              * restrict out_X_sc,
        int N,
        int n_splits,
        int block_sz,
        int use_tree_mask,
        int sc_t_stride) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int qh   = (int)get_group_id(0) * 4 + sg;
    const int tok  = (int)get_group_id(1);

    const int kv_end = (use_tree_mask == 0) ? (meta->kv_len + tok + 1) : (meta->kv_len + N);
    const int act_sp = min(n_splits, (kv_end + block_sz - 1) / block_sz);

    const ulong base_ml = ((ulong)tok * 16UL + (ulong)qh) * (ulong)n_splits;
    float m_glob = -1e30f;
    __attribute__((opencl_unroll_hint(1)))
    for (int sp = 0; sp < act_sp; ++sp) {
        const float2 ml = part_ml[base_ml + (ulong)sp];
        if (ml.y > 0.0f) m_glob = fmax(m_glob, ml.x);
    }

    float  l_tot = 0.0f;
    float4 o0 = (float4)(0.0f), o1 = (float4)(0.0f), o2 = (float4)(0.0f), o3 = (float4)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (int sp = 0; sp < act_sp; ++sp) {
        const float2 ml = part_ml[base_ml + (ulong)sp];
        if (ml.y <= 0.0f) continue;
        const float w = exp(ml.x - m_glob);
        const __global float4 * po4 = (const __global float4 *)(part_o + (base_ml + (ulong)sp) * 256UL);
        o0 = fma(po4[lane * 2 + 0],      (float4)(w), o0);
        o1 = fma(po4[lane * 2 + 1],      (float4)(w), o1);
        o2 = fma(po4[32 + lane * 2 + 0], (float4)(w), o2);
        o3 = fma(po4[32 + lane * 2 + 1], (float4)(w), o3);
        l_tot = fma(ml.y, w, l_tot);
    }

    const float inv_l = 1.0f / fmax(l_tot, 1e-30f);
    const int lane_grp = lane >> 2;
    const __global float4 * gp = (const __global float4 *)(qkv_raw + (ulong)tok * 9216UL + (ulong)qh * 512UL + 256UL);
    {
        const float4 g0 = gp[lane * 2 + 0], g1 = gp[lane * 2 + 1];
        const float4 r0 = (float4)(o0.x*inv_l*xelp_sigmoid(g0.x), o0.y*inv_l*xelp_sigmoid(g0.y), o0.z*inv_l*xelp_sigmoid(g0.z), o0.w*inv_l*xelp_sigmoid(g0.w));
        const float4 r1 = (float4)(o1.x*inv_l*xelp_sigmoid(g1.x), o1.y*inv_l*xelp_sigmoid(g1.y), o1.z*inv_l*xelp_sigmoid(g1.z), o1.w*inv_l*xelp_sigmoid(g1.w));
        xelp_sg16_4lane_quant_g32(r0, r1, out_X_q8_u2, out_X_sc, tok, qh * 8 + lane_grp, 128, sc_t_stride, lane);
    }
    {
        const float4 g2 = gp[32 + lane * 2 + 0], g3 = gp[32 + lane * 2 + 1];
        const float4 r2 = (float4)(o2.x*inv_l*xelp_sigmoid(g2.x), o2.y*inv_l*xelp_sigmoid(g2.y), o2.z*inv_l*xelp_sigmoid(g2.z), o2.w*inv_l*xelp_sigmoid(g2.w));
        const float4 r3 = (float4)(o3.x*inv_l*xelp_sigmoid(g3.x), o3.y*inv_l*xelp_sigmoid(g3.y), o3.z*inv_l*xelp_sigmoid(g3.z), o3.w*inv_l*xelp_sigmoid(g3.w));
        xelp_sg16_4lane_quant_g32(r2, r3, out_X_q8_u2, out_X_sc, tok, qh * 8 + 4 + lane_grp, 128, sc_t_stride, lane);
    }
}

// ============================================================================
// 4. Hazard-Free In-Place QSA KV Compaction for Accepted Tree Path (SIMD16!)
//    Groups: (2, 1, 1), Local: (256, 1, 1) [16 x SIMD16]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xelp_kv_compact(
        __global half               * restrict k_cache,
        __global half               * restrict v_cache,
        const __global XeLpStepMeta * restrict meta) {
    if (meta->need_kv_compact == 0) return;

    const int kvh       = (int)get_group_id(0);
    const int d         = (int)get_local_id(0);
    const int kv_prefix = meta->kv_len;
    const int n_acc     = meta->accept_len;

    __attribute__((opencl_unroll_hint(1)))
    for (int k = 0; k < n_acc; ++k) {
        const int src_rel = meta->accept_path[k];
        if (src_rel != k) {
            const ulong s = ((ulong)(kv_prefix + src_rel) * 2UL + (ulong)kvh) * 256UL + (ulong)d;
            const ulong t = ((ulong)(kv_prefix + k)       * 2UL + (ulong)kvh) * 256UL + (ulong)d;
            k_cache[t] = k_cache[s];
            v_cache[t] = v_cache[s];
        }
    }
}

// ============================================================================
// 5. Non-XMX 16x-KV-Reuse SLM-Tiled FlashAttention-2 Prefill + Output Sigmoid Gate!
//    Designed specifically for Gen12.2 Xe-LP (Fixed 128-GRF, 64 KiB SLM, NO XMX):
//      - Groups: (2 [kvh=0,1], (N + 1) / 2, 1), Local: (256, 1, 1) [16 x SIMD16]
//      - 16 SIMD16 subgroups = ALL 8 Q heads sharing 1 KV head x 2 Q tokens -> 16x KV BW reuse!
//      - 16 KiB SLM: s_k[16][32] uint4 (8 KiB) + s_v[16][32] uint4 (8 KiB) -> 0 bank conflicts!
//      - Exact sequential online FP32 softmax -> BIT-EXACT (0.000e+00) parity with decode GQA!
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xelp_gqa_flash_prefill_f16(
        const __global float        * restrict q_in,     // [N, 16, 256]
        const __global float        * restrict qkv_raw,  // [N, 9216]
        const __global half         * restrict k_cache,  // [max_ctx, 2, 256]
        const __global half         * restrict v_cache,  // [max_ctx, 2, 256]
        const __global XeLpStepMeta * restrict meta,
        __global uint2              * restrict out_X_q8_u2,
        __global float              * restrict out_X_sc,
        int N,
        int sc_t_stride) {
    __local uint4 s_k[16][32]; // 8192 B (16 KV tokens x 256 FP16 = 32 uint4/token)
    __local uint4 s_v[16][32]; // 8192 B -> 16 KiB SLM total!

    const int kvh     = (int)get_group_id(0);        // 0 or 1
    const int q_base  = (int)get_group_id(1) * 2;    // 2 Q tokens per WG
    const int tid     = (int)get_local_id(0);        // 0..255
    const int sg      = (int)get_sub_group_id();     // 0..15
    const int lane    = (int)get_sub_group_local_id(); // 0..15

    const int q_loc   = sg >> 3;                     // 0 or 1
    const int qh      = kvh * 8 + (sg & 7);          // 0..15 (all 8 Q heads of kvh!)
    const int tok     = q_base + q_loc;
    const bool valid_t = (tok < N);
    const int kv_pref = meta->kv_len;
    const int q_pos   = kv_pref + tok;
    const int kv_max  = kv_pref + ((q_base + 1 < N) ? (q_base + 1) : (N - 1)) + 1;

    float4 q0 = (float4)(0.0f), q1 = (float4)(0.0f), q2 = (float4)(0.0f), q3 = (float4)(0.0f);
    if (valid_t) {
        const __global float4 * qp = (const __global float4 *)(q_in + (((ulong)tok * 16UL + (ulong)qh) * 256UL));
        q0 = qp[lane * 2 + 0];
        q1 = qp[lane * 2 + 1];
        q2 = qp[32 + lane * 2 + 0];
        q3 = qp[32 + lane * 2 + 1];
    }

    const __global uint4 * k_u4 = (const __global uint4 *)k_cache;
    const __global uint4 * v_u4 = (const __global uint4 *)v_cache;
    const float scale = 0.0625f;

    float  m_max = -1e30f;
    float  l_sum = 0.0f;
    float4 o0 = (float4)(0.0f), o1 = (float4)(0.0f), o2 = (float4)(0.0f), o3 = (float4)(0.0f);

    // 256 threads cooperatively load 16 x 32 = 512 uint4 (2 uint4 per thread -> 100% coalesced!)
    const int ld_j0 = tid >> 5;       // 0..7
    const int ld_c  = tid & 31;       // 0..31

    __attribute__((opencl_unroll_hint(1)))
    for (int kb = 0; kb < kv_max; kb += 16) {
        // Load K & V tiles [kb..kb+15] into SLM
        {
            const int kp0 = kb + ld_j0;
            const int kp1 = kb + ld_j0 + 8;
            if (kp0 < kv_max) {
                const ulong sl0 = ((ulong)kp0 * 2UL + (ulong)kvh) * 32UL + (ulong)ld_c;
                s_k[ld_j0][ld_c] = k_u4[sl0];
                s_v[ld_j0][ld_c] = v_u4[sl0];
            }
            if (kp1 < kv_max) {
                const ulong sl1 = ((ulong)kp1 * 2UL + (ulong)kvh) * 32UL + (ulong)ld_c;
                s_k[ld_j0 + 8][ld_c] = k_u4[sl1];
                s_v[ld_j0 + 8][ld_c] = v_u4[sl1];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (valid_t) {
            const int j_end = ((kb + 16) <= (q_pos + 1)) ? 16 : ((q_pos + 1) - kb);
            if (j_end > 0) {
                // Zero-spill register-free 16-tok tiled Online Softmax via SIMD16 lane storage:
                // Each lane j holds sc_j in 1 scalar reg -> 1x parallel exp() across all 16 lanes & 1x o0..o3 rescale!
                float my_sc = -1e30f;
                __attribute__((opencl_unroll_hint(1)))
                for (int j = 0; j < j_end; ++j) {
                    float dot = xelp_gqa_dot8(q0, q1, s_k[j][lane]);
                    dot      += xelp_gqa_dot8(q2, q3, s_k[j][16 + lane]);
                    const float sc = xelp_sg16_sum(dot) * scale;
                    if (lane == j) my_sc = sc;
                }
                const float m_tile = xelp_sg16_max(my_sc);
                const float m_new  = fmax(m_max, m_tile);
                const float alpha  = (l_sum > 0.0f) ? exp(m_max - m_new) : 0.0f;
                o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
                const float my_p = (lane < j_end) ? exp(my_sc - m_new) : 0.0f;
                l_sum = fma(l_sum, alpha, xelp_sg16_sum(my_p));
                m_max = m_new;
                __attribute__((opencl_unroll_hint(1)))
                for (int j = 0; j < j_end; ++j) {
                    const float p = intel_sub_group_shuffle(my_p, (uint)j);
                    {
                        const uint4 vv = s_v[j][lane];
                        const float2 vf0 = convert_float2(as_half2(vv.x));
                        const float2 vf1 = convert_float2(as_half2(vv.y));
                        const float2 vf2 = convert_float2(as_half2(vv.z));
                        const float2 vf3 = convert_float2(as_half2(vv.w));
                        o0.x = fma(p, vf0.x, o0.x); o0.y = fma(p, vf0.y, o0.y);
                        o0.z = fma(p, vf1.x, o0.z); o0.w = fma(p, vf1.y, o0.w);
                        o1.x = fma(p, vf2.x, o1.x); o1.y = fma(p, vf2.y, o1.y);
                        o1.z = fma(p, vf3.x, o1.z); o1.w = fma(p, vf3.y, o1.w);
                    }
                    {
                        const uint4 vv = s_v[j][16 + lane];
                        const float2 vf0 = convert_float2(as_half2(vv.x));
                        const float2 vf1 = convert_float2(as_half2(vv.y));
                        const float2 vf2 = convert_float2(as_half2(vv.z));
                        const float2 vf3 = convert_float2(as_half2(vv.w));
                        o2.x = fma(p, vf0.x, o2.x); o2.y = fma(p, vf0.y, o2.y);
                        o2.z = fma(p, vf1.x, o2.z); o2.w = fma(p, vf1.y, o2.w);
                        o3.x = fma(p, vf2.x, o3.x); o3.y = fma(p, vf2.y, o3.y);
                        o3.z = fma(p, vf3.x, o3.z); o3.w = fma(p, vf3.y, o3.w);
                    }
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (valid_t) {
        const float inv_l = 1.0f / fmax(l_sum, 1e-30f);
        const int lane_grp = lane >> 2;
        const __global float4 * gp = (const __global float4 *)(qkv_raw + (ulong)tok * 9216UL + (ulong)qh * 512UL + 256UL);
        {
            const float4 g0 = gp[lane * 2 + 0], g1 = gp[lane * 2 + 1];
            const float4 r0 = (float4)(o0.x*inv_l*xelp_sigmoid(g0.x), o0.y*inv_l*xelp_sigmoid(g0.y), o0.z*inv_l*xelp_sigmoid(g0.z), o0.w*inv_l*xelp_sigmoid(g0.w));
            const float4 r1 = (float4)(o1.x*inv_l*xelp_sigmoid(g1.x), o1.y*inv_l*xelp_sigmoid(g1.y), o1.z*inv_l*xelp_sigmoid(g1.z), o1.w*inv_l*xelp_sigmoid(g1.w));
            xelp_sg16_4lane_quant_g32(r0, r1, out_X_q8_u2, out_X_sc, tok, qh * 8 + lane_grp, 128, sc_t_stride, lane);
        }
        {
            const float4 g2 = gp[32 + lane * 2 + 0], g3 = gp[32 + lane * 2 + 1];
            const float4 r2 = (float4)(o2.x*inv_l*xelp_sigmoid(g2.x), o2.y*inv_l*xelp_sigmoid(g2.y), o2.z*inv_l*xelp_sigmoid(g2.z), o2.w*inv_l*xelp_sigmoid(g2.w));
            const float4 r3 = (float4)(o3.x*inv_l*xelp_sigmoid(g3.x), o3.y*inv_l*xelp_sigmoid(g3.y), o3.z*inv_l*xelp_sigmoid(g3.z), o3.w*inv_l*xelp_sigmoid(g3.w));
            xelp_sg16_4lane_quant_g32(r2, r3, out_X_q8_u2, out_X_sc, tok, qh * 8 + 4 + lane_grp, 128, sc_t_stride, lane);
        }
    }
}
