// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-Xe2 -- 10-Layer QSA Full Attention (GQA + 64d IMRoPE + Split-KV) OpenCL C 3.0 Kernels
// Build flags: -cl-std=CL3.0 -cl-mad-enable (STRICTLY NO -cl-fast-relaxed-math!)
// Targets: mod_128grf (8 HW threads/XVE), 0 B spill, 0 B private memory, 100% deterministic.
//
// Kernels (4 logical, 5 entry points):
//   1.  xe2_attn_prep_imrope_kv    : Split Q/Gate/K/V, +1-folded Q/K RMSNorm, 64d NeoX IMRoPE, FP16 KV write
//   2.  xe2_gqa_attn_gated         : 0-SLM / 0-barrier SIMD32 (1 SG/Q-head, uint4 512B/SG) GQA + sigmoid gate
//   3a. xe2_gqa_attn_splitkv_part  : Long-context Split-KV Stage 1 (ctx >= 2K -> saturates all 64 XVEs at N=1!)
//   3b. xe2_gqa_attn_splitkv_reduce: Deterministic Split-KV Stage 2 reduce + sigmoid gate (zero atomicAdd)
//   4.  xe2_kv_compact             : Hazard-free in-place tree KV compaction (early-out when chain)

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

#ifndef XE2_MOD_256GRF
// ============================================================================
// 1. Split Q/Gate/K/V, Per-Head RMSNorm (+1 folded), 64d NeoX IMRoPE, FP16 KV Store
//    qkv layout: [N, 9216] -> Q_full[0..8191] (16 heads x [256 Q | 256 gate]), K[8192..8703], V[8704..9215]
//    Groups: (18, N, 1) [0..15 = Q, 16..17 = K/V], Local: (256, 1, 1) [8 x SIMD32]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(32)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xe2_attn_prep_imrope_kv(
        const __global float       * restrict qkv,     // [N, 9216]
        const __global float       * restrict q_norm,  // [256] (+1 already folded)
        const __global float       * restrict k_norm,  // [256] (+1 already folded)
        const __global Xe2StepMeta * restrict meta,
        __global float             * restrict q_out,   // [N, 16, 256]
        __global half              * restrict k_cache, // [max_ctx, 2, 256]
        __global half              * restrict v_cache, // [max_ctx, 2, 256]
        float eps,
        float rope_theta) {
    const int b   = (int)get_group_id(0); // 0..15 = Q, 16..17 = K/V
    const int tok = (int)get_group_id(1); // 0..N-1
    const int tid = (int)get_local_id(0); // 0..255

    const int p            = (meta->n_tokens <= 16) ? meta->pos[tok] : (meta->kv_len + tok);
    const int kv_write_off = meta->kv_len;

    __local float s_buf[256];
    __local float s_w[8];

    if (b < 16) {
        const __global float * src = qkv + (ulong)tok * 9216UL + (ulong)b * 512UL;
        const float v  = src[tid];
        const float ss = xe2_sg32_sum(v * v);
        if ((tid & 31) == 0) s_w[tid >> 5] = ss;
        barrier(CLK_LOCAL_MEM_FENCE);

        float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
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
            out_v = (tid < 32) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
        }
        q_out[(((ulong)tok * 16UL + (ulong)b) * 256UL) + (ulong)tid] = out_v;
    } else {
        const int kvh = b - 16; // 0 or 1
        const __global float * ks = qkv + (ulong)tok * 9216UL + 8192UL + (ulong)kvh * 256UL;
        const __global float * vs = qkv + (ulong)tok * 9216UL + 8704UL + (ulong)kvh * 256UL;
        const float v  = ks[tid];
        const float ss = xe2_sg32_sum(v * v);
        if ((tid & 31) == 0) s_w[tid >> 5] = ss;
        barrier(CLK_LOCAL_MEM_FENCE);

        float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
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
            out_k = (tid < 32) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
        }
        const ulong kv_pos = (ulong)(kv_write_off + tok);
        const ulong slot   = (kv_pos * 2UL + (ulong)kvh) * 256UL + (ulong)tid;
        k_cache[slot] = convert_half(out_k);
        v_cache[slot] = convert_half(vs[tid]);
    }
}

// Deterministic 8-element FP16-K dot helper shared by single-pass and Split-KV GQA
static inline float xe2_gqa_dot8(float4 q0, float4 q1, uint4 kv) {
    const float2 kf0 = convert_float2(as_half2(kv.x));
    const float2 kf1 = convert_float2(as_half2(kv.y));
    const float2 kf2 = convert_float2(as_half2(kv.z));
    const float2 kf3 = convert_float2(as_half2(kv.w));
    float d = q0.x * kf0.x;
    d = fma(q0.y, kf0.y, d);
    d = fma(q0.z, kf1.x, d);
    d = fma(q0.w, kf1.y, d);
    d = fma(q1.x, kf2.x, d);
    d = fma(q1.y, kf2.y, d);
    d = fma(q1.z, kf3.x, d);
    d = fma(q1.w, kf3.y, d);
    return d;
}

// ============================================================================
// 2. Zero-SLM / Zero-Barrier SIMD32 Online-Softmax GQA + Output Sigmoid Gate
//    16 Q / 2 KV, head_dim=256 (8 elems/lane -> uint4 = 512 B = 2 exact Xe2 L2 lines!)
//    Groups: (4, N, 1), Local: (128, 1, 1) [4 x SIMD32 = 4 Q heads/WG -> 16 Q heads]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(32)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void xe2_gqa_attn_gated(
        const __global float       * restrict q_in,      // [N, 16, 256]
        const __global float       * restrict qkv_raw,   // [N, 9216] (gate at h*512 + 256)
        const __global half        * restrict k_cache,   // [max_ctx, 2, 256]
        const __global half        * restrict v_cache,   // [max_ctx, 2, 256]
        const __global Xe2StepMeta * restrict meta,
        __global float             * restrict attn_out,  // [N, 4096]
        int N,
        int use_tree_mask) {
    const int sg   = (int)get_sub_group_id();       // 0..3
    const int lane = (int)get_sub_group_local_id(); // 0..31 (8 elems/lane)
    const int qh   = (int)get_group_id(0) * 4 + sg; // 0..15
    const int tok  = (int)get_group_id(1);          // 0..N-1
    const int kvh  = qh >> 3;                       // 0 or 1

    const int kv_prefix = meta->kv_len;
    const __global float4 * qp = (const __global float4 *)(q_in + (((ulong)tok * 16UL + (ulong)qh) * 256UL));
    const float4 q0 = qp[lane * 2 + 0];
    const float4 q1 = qp[lane * 2 + 1];
    const float scale = 0.0625f; // 1 / sqrt(256)

    const __global uint4 * k_u4 = (const __global uint4 *)k_cache;
    const __global uint4 * v_u4 = (const __global uint4 *)v_cache;

    float  m_max = -1e30f;
    float  l_sum = 0.0f;
    float4 o0    = (float4)(0.0f);
    float4 o1    = (float4)(0.0f);

    const int   kv_end = (use_tree_mask == 0) ? (kv_prefix + tok + 1) : (kv_prefix + N);
    const ulong tmask  = (use_tree_mask != 0) ? meta->tree_mask[tok] : 0UL;

    __attribute__((opencl_unroll_hint(1)))
    for (int kp = 0; kp < kv_end; ++kp) {
        if (use_tree_mask != 0 && kp >= kv_prefix) {
            if (((tmask >> (ulong)(kp - kv_prefix)) & 1UL) == 0UL) continue;
        }
        const ulong slot = ((ulong)kp * 2UL + (ulong)kvh) * 32UL + (ulong)lane;
        const float dot  = xe2_gqa_dot8(q0, q1, k_u4[slot]);
        const float sc   = xe2_sg32_sum(dot) * scale;

        const float m_new = fmax(m_max, sc);
        const float alpha = exp(m_max - m_new);
        const float p     = exp(sc - m_new);

        const uint4  vv  = v_u4[slot];
        const float2 vf0 = convert_float2(as_half2(vv.x));
        const float2 vf1 = convert_float2(as_half2(vv.y));
        const float2 vf2 = convert_float2(as_half2(vv.z));
        const float2 vf3 = convert_float2(as_half2(vv.w));

        o0.x = fma(p, vf0.x, o0.x * alpha);
        o0.y = fma(p, vf0.y, o0.y * alpha);
        o0.z = fma(p, vf1.x, o0.z * alpha);
        o0.w = fma(p, vf1.y, o0.w * alpha);
        o1.x = fma(p, vf2.x, o1.x * alpha);
        o1.y = fma(p, vf2.y, o1.y * alpha);
        o1.z = fma(p, vf3.x, o1.z * alpha);
        o1.w = fma(p, vf3.y, o1.w * alpha);
        l_sum = fma(l_sum, alpha, p);
        m_max = m_new;
    }

    const float inv_l = 1.0f / fmax(l_sum, 1e-30f);
    const __global float4 * gp = (const __global float4 *)(qkv_raw + (ulong)tok * 9216UL + (ulong)qh * 512UL + 256UL);
    const float4 g0 = gp[lane * 2 + 0];
    const float4 g1 = gp[lane * 2 + 1];
    __global float4 * dst = (__global float4 *)(attn_out + (ulong)tok * 4096UL + (ulong)qh * 256UL);
    dst[lane * 2 + 0] = (float4)(
        o0.x * inv_l * xe2_sigmoid(g0.x),
        o0.y * inv_l * xe2_sigmoid(g0.y),
        o0.z * inv_l * xe2_sigmoid(g0.z),
        o0.w * inv_l * xe2_sigmoid(g0.w));
    dst[lane * 2 + 1] = (float4)(
        o1.x * inv_l * xe2_sigmoid(g1.x),
        o1.y * inv_l * xe2_sigmoid(g1.y),
        o1.z * inv_l * xe2_sigmoid(g1.z),
        o1.w * inv_l * xe2_sigmoid(g1.w));
}

// ============================================================================
// 3a. Split-KV GQA Stage 1 (Long Context ctx >= 2K, 0-SLM / 0-barrier SIMD32)
//     Groups: (4, N, n_splits), Local: (128, 1, 1) -> 16 * N * n_splits SGs (saturates all 64 XVEs!)
//     Writes deterministic per-partition unnormalized o_s [N, 16, n_splits, 256] and (m_s, l_s) [N, 16, n_splits]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(32)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void xe2_gqa_attn_splitkv_part(
        const __global float       * restrict q_in,      // [N, 16, 256]
        const __global half        * restrict k_cache,   // [max_ctx, 2, 256]
        const __global half        * restrict v_cache,   // [max_ctx, 2, 256]
        const __global Xe2StepMeta * restrict meta,
        __global float             * restrict part_o,    // [N, 16, n_splits, 256]
        __global float2            * restrict part_ml,   // [N, 16, n_splits] (x=m_s, y=l_s)
        int N,
        int n_splits,
        int use_tree_mask) {
    const int sg   = (int)get_sub_group_id();       // 0..3
    const int lane = (int)get_sub_group_local_id(); // 0..31
    const int qh   = (int)get_group_id(0) * 4 + sg; // 0..15
    const int tok  = (int)get_group_id(1);          // 0..N-1
    const int sp   = (int)get_group_id(2);          // 0..n_splits-1
    const int kvh  = qh >> 3;

    const int   kv_prefix = meta->kv_len;
    const int   kv_end    = (use_tree_mask == 0) ? (kv_prefix + tok + 1) : (kv_prefix + N);
    const ulong tmask     = (use_tree_mask != 0) ? meta->tree_mask[tok] : 0UL;

    const int chunk = (kv_end + n_splits - 1) / n_splits;
    const int kp0   = sp * chunk;
    const int kp1   = (kp0 + chunk < kv_end) ? (kp0 + chunk) : kv_end;

    const ulong ml_idx = ((ulong)tok * 16UL + (ulong)qh) * (ulong)n_splits + (ulong)sp;
    __global float4 * po4 = (__global float4 *)(part_o + ml_idx * 256UL);

    if (kp0 >= kp1) {
        po4[lane * 2 + 0] = (float4)(0.0f);
        po4[lane * 2 + 1] = (float4)(0.0f);
        if (lane == 0) part_ml[ml_idx] = (float2)(-1e30f, 0.0f);
        return;
    }

    const __global float4 * qp = (const __global float4 *)(q_in + (((ulong)tok * 16UL + (ulong)qh) * 256UL));
    const float4 q0 = qp[lane * 2 + 0];
    const float4 q1 = qp[lane * 2 + 1];
    const float scale = 0.0625f;

    const __global uint4 * k_u4 = (const __global uint4 *)k_cache;
    const __global uint4 * v_u4 = (const __global uint4 *)v_cache;

    float  m_max = -1e30f;
    float  l_sum = 0.0f;
    float4 o0    = (float4)(0.0f);
    float4 o1    = (float4)(0.0f);

    __attribute__((opencl_unroll_hint(1)))
    for (int kp = kp0; kp < kp1; ++kp) {
        if (use_tree_mask != 0 && kp >= kv_prefix) {
            if (((tmask >> (ulong)(kp - kv_prefix)) & 1UL) == 0UL) continue;
        }
        const ulong slot = ((ulong)kp * 2UL + (ulong)kvh) * 32UL + (ulong)lane;
        const float dot  = xe2_gqa_dot8(q0, q1, k_u4[slot]);
        const float sc   = xe2_sg32_sum(dot) * scale;

        const float m_new = fmax(m_max, sc);
        const float alpha = (l_sum > 0.0f) ? exp(m_max - m_new) : 0.0f;
        const float p     = exp(sc - m_new);

        const uint4  vv  = v_u4[slot];
        const float2 vf0 = convert_float2(as_half2(vv.x));
        const float2 vf1 = convert_float2(as_half2(vv.y));
        const float2 vf2 = convert_float2(as_half2(vv.z));
        const float2 vf3 = convert_float2(as_half2(vv.w));

        o0.x = fma(p, vf0.x, o0.x * alpha);
        o0.y = fma(p, vf0.y, o0.y * alpha);
        o0.z = fma(p, vf1.x, o0.z * alpha);
        o0.w = fma(p, vf1.y, o0.w * alpha);
        o1.x = fma(p, vf2.x, o1.x * alpha);
        o1.y = fma(p, vf2.y, o1.y * alpha);
        o1.z = fma(p, vf3.x, o1.z * alpha);
        o1.w = fma(p, vf3.y, o1.w * alpha);
        l_sum = fma(l_sum, alpha, p);
        m_max = m_new;
    }

    po4[lane * 2 + 0] = o0;
    po4[lane * 2 + 1] = o1;
    if (lane == 0) {
        part_ml[ml_idx] = (l_sum > 0.0f) ? (float2)(m_max, l_sum) : (float2)(-1e30f, 0.0f);
    }
}

// ============================================================================
// 3b. Split-KV GQA Stage 2 Deterministic Reduce + Output Sigmoid Gate (0 SLM / 0 barriers!)
//     Groups: (4, N, 1), Local: (128, 1, 1) [4 x SIMD32]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(32)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void xe2_gqa_attn_splitkv_reduce(
        const __global float  * restrict part_o,   // [N, 16, n_splits, 256]
        const __global float2 * restrict part_ml,  // [N, 16, n_splits]
        const __global float  * restrict qkv_raw,  // [N, 9216]
        __global float        * restrict attn_out, // [N, 4096]
        int n_splits) {
    const int sg   = (int)get_sub_group_id();       // 0..3
    const int lane = (int)get_sub_group_local_id(); // 0..31
    const int qh   = (int)get_group_id(0) * 4 + sg; // 0..15
    const int tok  = (int)get_group_id(1);          // 0..N-1

    const ulong base_ml = ((ulong)tok * 16UL + (ulong)qh) * (ulong)n_splits;

    // Pass 1: find deterministic global max over non-empty partitions
    float m_glob = -1e30f;
    __attribute__((opencl_unroll_hint(1)))
    for (int sp = 0; sp < n_splits; ++sp) {
        const float2 ml = part_ml[base_ml + (ulong)sp];
        if (ml.y > 0.0f) m_glob = fmax(m_glob, ml.x);
    }

    // Pass 2: deterministic fixed-order accumulation across sp = 0..n_splits-1
    float  l_tot = 0.0f;
    float4 o0    = (float4)(0.0f);
    float4 o1    = (float4)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (int sp = 0; sp < n_splits; ++sp) {
        const float2 ml = part_ml[base_ml + (ulong)sp];
        if (ml.y <= 0.0f) continue;
        const float w = exp(ml.x - m_glob);
        const __global float4 * po4 = (const __global float4 *)(part_o + (base_ml + (ulong)sp) * 256UL);
        o0 = fma(po4[lane * 2 + 0], (float4)(w), o0);
        o1 = fma(po4[lane * 2 + 1], (float4)(w), o1);
        l_tot = fma(ml.y, w, l_tot);
    }

    const float inv_l = 1.0f / fmax(l_tot, 1e-30f);
    const __global float4 * gp = (const __global float4 *)(qkv_raw + (ulong)tok * 9216UL + (ulong)qh * 512UL + 256UL);
    const float4 g0 = gp[lane * 2 + 0];
    const float4 g1 = gp[lane * 2 + 1];
    __global float4 * dst = (__global float4 *)(attn_out + (ulong)tok * 4096UL + (ulong)qh * 256UL);
    dst[lane * 2 + 0] = (float4)(
        o0.x * inv_l * xe2_sigmoid(g0.x),
        o0.y * inv_l * xe2_sigmoid(g0.y),
        o0.z * inv_l * xe2_sigmoid(g0.z),
        o0.w * inv_l * xe2_sigmoid(g0.w));
    dst[lane * 2 + 1] = (float4)(
        o1.x * inv_l * xe2_sigmoid(g1.x),
        o1.y * inv_l * xe2_sigmoid(g1.y),
        o1.z * inv_l * xe2_sigmoid(g1.z),
        o1.w * inv_l * xe2_sigmoid(g1.w));
}

// ============================================================================
// 4. Hazard-Free In-Place QSA KV Compaction for Accepted Tree Path
//    Groups: (2, 1, 1) [2 KV heads], Local: (256, 1, 1) [head_dim=256]
//    path[k] >= k is strictly increasing -> zero overwrite hazard!
//    Early-outs immediately when meta->need_kv_compact == 0 (chain accept in cl_commit).
// ============================================================================
__attribute__((intel_reqd_sub_group_size(32)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xe2_kv_compact(
        __global half              * restrict k_cache, // [max_ctx, 2, 256]
        __global half              * restrict v_cache, // [max_ctx, 2, 256]
        const __global Xe2StepMeta * restrict meta) {
    if (meta->need_kv_compact == 0) return;

    const int kvh       = (int)get_group_id(0); // 0 or 1
    const int d         = (int)get_local_id(0); // 0..255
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
#endif // !XE2_MOD_256GRF

// ============================================================================
// 5. PF-3: Xe2 XMX FP16 DPAS FlashAttention-2 Prefill + Output Sigmoid Gate
//    STRICTLY mod_256grf (~140 GRFs, 0 B spill, 0 B private, 11.2 KiB SLM -> 4 WGs/core!).
//    16 Q / 2 KV (8:1 GQA), head_dim=256, KV_BLK=16, Q_TOK_BLK=8.
//    Workgroup: 4 x SIMD16 = 2 Q heads (sharing 1 KV head) x 2 D-halves (128 dims/SG).
//    Each SG holds Q_half[8,128] FP16 (32 GRFs) & O_half[8,128] FP32 (64 GRFs) in registers.
//    Only d_half==0 runs online softmax -> shares s_alpha/s_p/s_l with d_half==1 via SLM!
//    Groups: (8, (N + 7) / 8, 1), Local: (64, 1, 1)
// ============================================================================
#ifdef XE2_MOD_256GRF
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_gqa_flash_prefill_dpas(
        const __global float       * restrict q_in,     // [N, 16, 256]
        const __global float       * restrict qkv_raw,  // [N, 9216] (gate at h*512 + 256)
        const __global half        * restrict k_cache,  // [max_ctx, 2, 256]
        const __global half        * restrict v_cache,  // [max_ctx, 2, 256]
        const __global Xe2StepMeta * restrict meta,
        __global float             * restrict attn_out, // [N, 4096]
        int N) {
    __local uint  s_kv[128 * 17];    // 8704 B SLM (K: [128 dp][17], V: [8 u][256 d])
    __local float s_s[2][2][8][16];  // 2048 B SLM
    __local float s_m[2][8];         //   64 B SLM (shared across d_half=0,1 per Q head)
    __local float s_l[2][8];         //   64 B SLM
    __local float s_alpha[2][8];     //   64 B SLM
    __local short s_p[2][8][16];     //  512 B SLM -> 11456 B total (<= 12 KiB -> 4 WGs/Xe2-core!)

    const int pair_id = (int)get_group_id(0);        // 0..7 (2 Q heads sharing 1 KV head)
    const int q_base  = (int)get_group_id(1) * 8;    // token block start
    const int tid     = (int)get_local_id(0);        // 0..63
    const int sg      = (int)get_sub_group_id();     // 0..3
    const int lane    = (int)get_sub_group_local_id(); // 0..15

    const int h_loc   = sg >> 1;                     // 0 or 1
    const int d_half  = sg & 1;                      // 0 (d=0..127) or 1 (d=128..255)
    const int qh      = pair_id * 2 + h_loc;         // 0..15
    const int kvh     = pair_id >> 2;                // 0 or 1
    const int d_off0  = d_half * 128;                // 0 or 128
    const int kv_pref = meta->kv_len;

    if (d_half == 0 && lane < 8) {
        s_m[h_loc][lane] = -1e30f;
        s_l[h_loc][lane] = 0.0f;
    }

    // Load Q_half[8, 128] FP16 into explicit register tiles q0..q7 (32 GRFs, 0 B private!)
    #define XE2_LD_Q_TILE(QT, KT) \
        short8 QT; \
        { \
            const ulong d_idx = (ulong)(d_off0 + (KT) * 16 + lane); \
            const ulong qh_o  = (ulong)qh * 256UL + d_idx; \
            QT = (short8)( \
                (q_base + 0 < N) ? as_short(convert_half_rte(q_in[(ulong)(q_base + 0) * 4096UL + qh_o])) : (short)0, \
                (q_base + 1 < N) ? as_short(convert_half_rte(q_in[(ulong)(q_base + 1) * 4096UL + qh_o])) : (short)0, \
                (q_base + 2 < N) ? as_short(convert_half_rte(q_in[(ulong)(q_base + 2) * 4096UL + qh_o])) : (short)0, \
                (q_base + 3 < N) ? as_short(convert_half_rte(q_in[(ulong)(q_base + 3) * 4096UL + qh_o])) : (short)0, \
                (q_base + 4 < N) ? as_short(convert_half_rte(q_in[(ulong)(q_base + 4) * 4096UL + qh_o])) : (short)0, \
                (q_base + 5 < N) ? as_short(convert_half_rte(q_in[(ulong)(q_base + 5) * 4096UL + qh_o])) : (short)0, \
                (q_base + 6 < N) ? as_short(convert_half_rte(q_in[(ulong)(q_base + 6) * 4096UL + qh_o])) : (short)0, \
                (q_base + 7 < N) ? as_short(convert_half_rte(q_in[(ulong)(q_base + 7) * 4096UL + qh_o])) : (short)0); \
        }

    XE2_LD_Q_TILE(q0, 0)
    XE2_LD_Q_TILE(q1, 1)
    XE2_LD_Q_TILE(q2, 2)
    XE2_LD_Q_TILE(q3, 3)
    XE2_LD_Q_TILE(q4, 4)
    XE2_LD_Q_TILE(q5, 5)
    XE2_LD_Q_TILE(q6, 6)
    XE2_LD_Q_TILE(q7, 7)
    #undef XE2_LD_Q_TILE

    // Explicit O_half[8, 128] FP32 accumulators (64 GRFs, 0 B private!)
    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);

    const int q_max_tok = (q_base + 7 < N) ? (q_base + 7) : (N - 1);
    const int kv_limit  = kv_pref + q_max_tok + 1;

    const __global uint    * k_u  = (const __global uint    *)k_cache;
    const __global ushort4 * v_u4 = (const __global ushort4 *)v_cache;

    const int j_grp   = tid >> 4; // 0..3
    const int dp_lane = tid & 15; // 0..15

    __attribute__((opencl_unroll_hint(1)))
    for (int kb = 0; kb < kv_limit; kb += 16) {
        if (kb > 0) barrier(CLK_LOCAL_MEM_FENCE);

        // 1. Coalesced, bank-conflict-free load of K[kb..kb+15, kvh, 0..255] -> s_kv[dp * 17 + j]
        __attribute__((opencl_unroll_hint(1)))
        for (int jr = 0; jr < 4; ++jr) {
            const int j  = jr * 4 + j_grp;
            const int kp = kb + j;
            if (kp < kv_limit) {
                const __global uint * krow = k_u + ((ulong)kp * 2UL + (ulong)kvh) * 128UL;
                __attribute__((opencl_unroll_hint(1)))
                for (int dc = 0; dc < 8; ++dc) {
                    const int dp = dc * 16 + dp_lane;
                    s_kv[dp * 17 + j] = krow[dp];
                }
            } else {
                __attribute__((opencl_unroll_hint(1)))
                for (int dc = 0; dc < 8; ++dc) {
                    const int dp = dc * 16 + dp_lane;
                    s_kv[dp * 17 + j] = 0u;
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 2. XMX FP16 DPAS: S_half[8, 16] = Q_half[8, 128] * K_half^T[128, 16]
        //    opencl_unroll_hint(1) keeps only 1 int8 b (8 GRFs) live at a time!
        float8 s = (float8)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int kt = 0; kt < 8; ++kt) {
            const int dpb = d_half * 64 + kt * 8;
            const int8 b = (int8)(
                as_int(s_kv[(dpb + 0) * 17 + lane]), as_int(s_kv[(dpb + 1) * 17 + lane]),
                as_int(s_kv[(dpb + 2) * 17 + lane]), as_int(s_kv[(dpb + 3) * 17 + lane]),
                as_int(s_kv[(dpb + 4) * 17 + lane]), as_int(s_kv[(dpb + 5) * 17 + lane]),
                as_int(s_kv[(dpb + 6) * 17 + lane]), as_int(s_kv[(dpb + 7) * 17 + lane]));
            short8 qt;
            if      (kt == 0) qt = q0; else if (kt == 1) qt = q1;
            else if (kt == 2) qt = q2; else if (kt == 3) qt = q3;
            else if (kt == 4) qt = q4; else if (kt == 5) qt = q5;
            else if (kt == 6) qt = q6; else              qt = q7;
            s = intel_sub_group_f16_f16_matrix_mad_k16(qt, b, s);
        }

        s_s[h_loc][d_half][0][lane] = s.s0;
        s_s[h_loc][d_half][1][lane] = s.s1;
        s_s[h_loc][d_half][2][lane] = s.s2;
        s_s[h_loc][d_half][3][lane] = s.s3;
        s_s[h_loc][d_half][4][lane] = s.s4;
        s_s[h_loc][d_half][5][lane] = s.s5;
        s_s[h_loc][d_half][6][lane] = s.s6;
        s_s[h_loc][d_half][7][lane] = s.s7;
        barrier(CLK_LOCAL_MEM_FENCE);

        // 3. Reuse s_kv for VNNI-packed V[kb..kb+15, kvh, 0..255] -> s_kv[u * 256 + d]
        const int d_v0 = tid * 4;
        __attribute__((opencl_unroll_hint(1)))
        for (int u = 0; u < 8; ++u) {
            const int kp_e = kb + 2 * u;
            const int kp_o = kp_e + 1;
            const ushort4 ve = (kp_e < kv_limit)
                ? v_u4[((ulong)kp_e * 2UL + (ulong)kvh) * 64UL + (ulong)tid] : (ushort4)(0);
            const ushort4 vo = (kp_o < kv_limit)
                ? v_u4[((ulong)kp_o * 2UL + (ulong)kvh) * 64UL + (ulong)tid] : (ushort4)(0);
            const int sb = u * 256 + d_v0;
            s_kv[sb + 0] = (uint)ve.x | ((uint)vo.x << 16);
            s_kv[sb + 1] = (uint)ve.y | ((uint)vo.y << 16);
            s_kv[sb + 2] = (uint)ve.z | ((uint)vo.z << 16);
            s_kv[sb + 3] = (uint)ve.w | ((uint)vo.w << 16);
        }

        // 4. Online Softmax on d_half==0 only (subgroup-uniform), sharing s_alpha & s_p with d_half==1!
        if (d_half == 0) {
            const int kp_cur = kb + lane;
            __attribute__((opencl_unroll_hint(1)))
            for (int r = 0; r < 8; ++r) {
                const int q_pos_r = kv_pref + q_base + r;
                const bool valid_k = (q_base + r < N) && (kp_cur <= q_pos_r);
                const float sc_full = (s_s[h_loc][0][r][lane] + s_s[h_loc][1][r][lane]) * 0.0625f;
                const float sc_m = valid_k ? sc_full : -1e30f;
                const float rmax = xe2_sg16_max(sc_m);
                float pv = 0.0f;
                float alpha = 1.0f;
                if (rmax > -1e29f) {
                    const float m_cur = s_m[h_loc][r];
                    const float l_cur = s_l[h_loc][r];
                    const float m_new = fmax(m_cur, rmax);
                    alpha = (l_cur > 0.0f) ? exp(m_cur - m_new) : 0.0f;
                    pv = valid_k ? exp(sc_m - m_new) : 0.0f;
                    const float l_new = fma(l_cur, alpha, xe2_sg16_sum(pv));
                    if (lane == 0) {
                        s_m[h_loc][r] = m_new;
                        s_l[h_loc][r] = l_new;
                    }
                }
                if (lane == 0) s_alpha[h_loc][r] = alpha;
                s_p[h_loc][r][lane] = as_short(convert_half_rte(pv));
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 5. Rescale O_half & XMX FP16 DPAS: O_half[8, 128] += P_f16[8, 16] * V_half[16, 128]
        {
            const float8 av = (float8)(
                s_alpha[h_loc][0], s_alpha[h_loc][1], s_alpha[h_loc][2], s_alpha[h_loc][3],
                s_alpha[h_loc][4], s_alpha[h_loc][5], s_alpha[h_loc][6], s_alpha[h_loc][7]);
            o0 *= av; o1 *= av; o2 *= av; o3 *= av;
            o4 *= av; o5 *= av; o6 *= av; o7 *= av;
        }
        const short8 p16 = (short8)(
            s_p[h_loc][0][lane], s_p[h_loc][1][lane], s_p[h_loc][2][lane], s_p[h_loc][3][lane],
            s_p[h_loc][4][lane], s_p[h_loc][5][lane], s_p[h_loc][6][lane], s_p[h_loc][7][lane]);

        __attribute__((opencl_unroll_hint(1)))
        for (int dt = 0; dt < 8; ++dt) {
            const int dcol = d_off0 + dt * 16 + lane;
            const int8 bv = (int8)(
                as_int(s_kv[0 * 256 + dcol]), as_int(s_kv[1 * 256 + dcol]),
                as_int(s_kv[2 * 256 + dcol]), as_int(s_kv[3 * 256 + dcol]),
                as_int(s_kv[4 * 256 + dcol]), as_int(s_kv[5 * 256 + dcol]),
                as_int(s_kv[6 * 256 + dcol]), as_int(s_kv[7 * 256 + dcol]));
            if      (dt == 0) o0 = intel_sub_group_f16_f16_matrix_mad_k16(p16, bv, o0);
            else if (dt == 1) o1 = intel_sub_group_f16_f16_matrix_mad_k16(p16, bv, o1);
            else if (dt == 2) o2 = intel_sub_group_f16_f16_matrix_mad_k16(p16, bv, o2);
            else if (dt == 3) o3 = intel_sub_group_f16_f16_matrix_mad_k16(p16, bv, o3);
            else if (dt == 4) o4 = intel_sub_group_f16_f16_matrix_mad_k16(p16, bv, o4);
            else if (dt == 5) o5 = intel_sub_group_f16_f16_matrix_mad_k16(p16, bv, o5);
            else if (dt == 6) o6 = intel_sub_group_f16_f16_matrix_mad_k16(p16, bv, o6);
            else              o7 = intel_sub_group_f16_f16_matrix_mad_k16(p16, bv, o7);
        }
    }

    // 6. Final Normalize + Output Sigmoid Gate -> attn_out[N, 16, 256]
    #define XE2_ST_O_ROW(R, SR_COMP) \
        if (q_base + (R) < N) { \
            const float inv_l = 1.0f / fmax(s_l[h_loc][(R)], 1e-30f); \
            const ulong gb = (ulong)(q_base + (R)) * 9216UL + (ulong)qh * 512UL + 256UL + (ulong)d_off0; \
            const ulong ob = (ulong)(q_base + (R)) * 4096UL + (ulong)qh * 256UL + (ulong)d_off0; \
            attn_out[ob +  0UL + (ulong)lane] = o0.SR_COMP * inv_l * xe2_sigmoid(qkv_raw[gb +  0UL + (ulong)lane]); \
            attn_out[ob + 16UL + (ulong)lane] = o1.SR_COMP * inv_l * xe2_sigmoid(qkv_raw[gb + 16UL + (ulong)lane]); \
            attn_out[ob + 32UL + (ulong)lane] = o2.SR_COMP * inv_l * xe2_sigmoid(qkv_raw[gb + 32UL + (ulong)lane]); \
            attn_out[ob + 48UL + (ulong)lane] = o3.SR_COMP * inv_l * xe2_sigmoid(qkv_raw[gb + 48UL + (ulong)lane]); \
            attn_out[ob + 64UL + (ulong)lane] = o4.SR_COMP * inv_l * xe2_sigmoid(qkv_raw[gb + 64UL + (ulong)lane]); \
            attn_out[ob + 80UL + (ulong)lane] = o5.SR_COMP * inv_l * xe2_sigmoid(qkv_raw[gb + 80UL + (ulong)lane]); \
            attn_out[ob + 96UL + (ulong)lane] = o6.SR_COMP * inv_l * xe2_sigmoid(qkv_raw[gb + 96UL + (ulong)lane]); \
            attn_out[ob +112UL + (ulong)lane] = o7.SR_COMP * inv_l * xe2_sigmoid(qkv_raw[gb +112UL + (ulong)lane]); \
        }

    XE2_ST_O_ROW(0, s0)
    XE2_ST_O_ROW(1, s1)
    XE2_ST_O_ROW(2, s2)
    XE2_ST_O_ROW(3, s3)
    XE2_ST_O_ROW(4, s4)
    XE2_ST_O_ROW(5, s5)
    XE2_ST_O_ROW(6, s6)
    XE2_ST_O_ROW(7, s7)
    #undef XE2_ST_O_ROW
}
#endif // XE2_MOD_256GRF
