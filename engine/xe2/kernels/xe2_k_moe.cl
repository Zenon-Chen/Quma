// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-Xe2 -- Production 3-Micro-Kernel L2-Resident MoE OpenCL C 3.0 Kernels
//   (Router TopK-8 Dedup, 3-Barrier SIMD32 FWHT-256, 4A Gate+Up, Base-5 LUT125 Down, Det Reduce)
// Build flags:
//   mod_128grf: -cl-std=CL3.0 -cl-mad-enable -cl-fp32-correctly-rounded-divide-sqrt
//   mod_256grf: -cl-std=CL3.0 -cl-intel-256-GRF-per-thread -cl-mad-enable -cl-fp32-correctly-rounded-divide-sqrt
//   (STRICTLY NO -cl-fast-relaxed-math! Keep ALL Base-5 kernels STRICTLY in mod_128grf!)
//
// Verified Live on Intel Arc 140V (Xe2-LPG, driver 32.0.101.9261, Phase 1 #191):
//   - Raw .qz4 MoE slabs untouched (8.36 GiB, zero load-time transpose):
//       GU 4A:     [E][16][2][8][4][32] uint4 + [E][16][2][8][32] half (540,672 B/exp)
//       DN Base-5: [E][64][2][10][32] uint64  + [E][64][2][32] half    (335,872 B/exp)
//       DN 4A opt: [E][64][2][4][32]  uint4   + [E][64][2][32] half    (270,336 B/exp)
//   - 4A-SWAR0 exact across 256/256 combos (0 B SLM, fast for p=1 / cl_verify[1]);
//     4A-SLM256 self-initializes s_lut[256] (1 KiB SLM) via SWAR0 (zero global LUT read!),
//     and dispatches p=1 DP4A, p=2..4 M=4 DPAS, p>=5 M=8 DPAS (+34.3% over SWAR0 DP4A @ p=8!).
//   - Base-5 LUT125 (512 B SLM, STRICTLY mod_128grf -- NEVER mod_256grf!) reads standard
//     H_q8_pad [N*8, 140] int32 directly for BOTH p<=2 DP4A AND p>=3 XMX DPAS (lane<14 guard!).
//   - FWHT-256 SIMD32 3-barrier: 0.092-0.101 ms / 40L, max_i8_diff=0, max_sc_err=1.86e-09.
//   - Deterministic Top-8 reduction: zero atomicAdd -> bit-exact max_diff = 0.000000.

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

static inline __attribute__((unused)) float xe2_sg32_max(float x) {
    x = fmax(x, intel_sub_group_shuffle_xor(x, 16u));
    x = fmax(x, intel_sub_group_shuffle_xor(x, 8u));
    x = fmax(x, intel_sub_group_shuffle_xor(x, 4u));
    x = fmax(x, intel_sub_group_shuffle_xor(x, 2u));
    x = fmax(x, intel_sub_group_shuffle_xor(x, 1u));
    return x;
}

static inline __attribute__((unused)) int xe2_sg32_scan_inc(int x, int lane) {
    int v = x;
    #pragma unroll
    for (uint off = 1u; off <= 16u; off <<= 1) {
        const int up = intel_sub_group_shuffle_up(v, v, off);
        if (lane >= (int)off) v += up;
    }
    return v;
}

// Carry/borrow-free bit-exact 4A Lloyd-Max unpack: {-121, -36, +36, +121} (0x87, 0xDC, 0x24, 0x79)
static inline __attribute__((unused)) uint xe2_unpack_4a_swar(uint q8) {
    const uint q4 = (q8 & 0x03u) | ((q8 & 0x0Cu) << 6) | ((q8 & 0x30u) << 12) | ((q8 & 0xC0u) << 18);
    return ((q4 * 85u) - (((q4 >> 1) & 0x01010101u) * 13u) + 0x07070707u) ^ 0x80808080u;
}

// ============================================================================
// 1. 1-Barrier Parallel-Token SIMD32 Softmax -> Top-8 -> Renorm -> Expert Dedup
//    Groups: (1, 1, 1), Local: (256, 1, 1) [8 x SIMD32 = 8 tokens in parallel!]
//    Matches Quma k_quma_router_topk_dedup bit-for-bit (deterministic tie-break).
// ============================================================================
__attribute__((intel_reqd_sub_group_size(32)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xe2_router_topk_dedup(
        const __global float * restrict logits,        // [N, 256]
        __global int         * restrict uniq_exp_id,   // [N*8]
        __global int         * restrict uniq_pair_off, // [N*8]
        __global int         * restrict uniq_pair_cnt, // [N*8]
        __global int         * restrict pair_tok,      // [N*8]
        __global float       * restrict pair_w,        // [N*8]
        __global int         * restrict tok_pair_id,   // [N*8]
        __global int         * restrict out_n_uniq,    // [1]
        int N) {
    const int tid  = (int)get_local_id(0);           // 0..255
    const int wave = (int)get_sub_group_id();        // 0..7 (1 SIMD32 per token)
    const int lane = (int)get_sub_group_local_id();  // 0..31 (8 logits/lane)

    __local int   s_top_id[128 * 8]; // 4096 B (supports decode N=1..8 AND prefill N<=128!)
    __local float s_top_w[128 * 8];  // 4096 B
    __local int   s_cnt[256];        // 1024 B
    __local int   s_off[256];        // 1024 B -> Total 10240 B SLM

    s_cnt[tid] = 0;

    for (int tb = 0; tb < N; tb += 8) {
        const int t = tb + wave;
        if (t < N) {
            const __global float * row = logits + (ulong)t * 256UL;
            float r0 = row[  0 + lane], r1 = row[ 32 + lane], r2 = row[ 64 + lane], r3 = row[ 96 + lane];
            float r4 = row[128 + lane], r5 = row[160 + lane], r6 = row[192 + lane], r7 = row[224 + lane];
            float mx = fmax(fmax(fmax(r0, r1), fmax(r2, r3)), fmax(fmax(r4, r5), fmax(r6, r7)));
            mx = xe2_sg32_max(mx);

            r0 = exp(r0 - mx); r1 = exp(r1 - mx); r2 = exp(r2 - mx); r3 = exp(r3 - mx);
            r4 = exp(r4 - mx); r5 = exp(r5 - mx); r6 = exp(r6 - mx); r7 = exp(r7 - mx);
            const float inv = 1.0f / fmax(xe2_sg32_sum((r0 + r1 + r2 + r3) + (r4 + r5 + r6 + r7)), 1e-30f);
            r0 *= inv; r1 *= inv; r2 *= inv; r3 *= inv;
            r4 *= inv; r5 *= inv; r6 *= inv; r7 *= inv;

            float wsum = 0.0f;
            #pragma unroll
            for (int sel = 0; sel < 8; ++sel) {
                float bv = r0; int bi = 0 + lane;
                if (r1 > bv) { bv = r1; bi =  32 + lane; }
                if (r2 > bv) { bv = r2; bi =  64 + lane; }
                if (r3 > bv) { bv = r3; bi =  96 + lane; }
                if (r4 > bv) { bv = r4; bi = 128 + lane; }
                if (r5 > bv) { bv = r5; bi = 160 + lane; }
                if (r6 > bv) { bv = r6; bi = 192 + lane; }
                if (r7 > bv) { bv = r7; bi = 224 + lane; }
                #pragma unroll
                for (uint off = 16u; off > 0u; off >>= 1) {
                    const float ov = intel_sub_group_shuffle_xor(bv, off);
                    const int   oi = intel_sub_group_shuffle_xor(bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0) {
                    s_top_id[t * 8 + sel] = bi;
                    s_top_w[t * 8 + sel]  = bv;
                    wsum += bv;
                }
                if ((bi & 31) == lane) {
                    const int wk = bi >> 5;
                    if      (wk == 0) r0 = -2.0f; else if (wk == 1) r1 = -2.0f;
                    else if (wk == 2) r2 = -2.0f; else if (wk == 3) r3 = -2.0f;
                    else if (wk == 4) r4 = -2.0f; else if (wk == 5) r5 = -2.0f;
                    else if (wk == 6) r6 = -2.0f; else              r7 = -2.0f;
                }
            }
            if (lane == 0) {
                const float iw = (wsum > 0.0f) ? (1.0f / wsum) : 0.125f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) s_top_w[t * 8 + k] *= iw;
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid == 0) {
        const int tot_p = N * 8;
        for (int i = 0; i < tot_p; ++i) s_cnt[s_top_id[i]]++;
        int n_u = 0, p_off = 0;
        for (int e = 0; e < 256; ++e) {
            const int c = s_cnt[e];
            if (c > 0) {
                uniq_exp_id[n_u]   = e;
                uniq_pair_off[n_u] = p_off;
                uniq_pair_cnt[n_u] = c;
                s_off[e]           = p_off;
                p_off += c;
                n_u++;
            }
        }
        for (int t = 0; t < N; ++t) {
            for (int k = 0; k < 8; ++k) {
                const int e   = s_top_id[t * 8 + k];
                const int pid = s_off[e]++;
                pair_tok[pid] = t;
                pair_w[pid]   = s_top_w[t * 8 + k];
                tok_pair_id[t * 8 + k] = pid;
            }
        }
        out_n_uniq[0] = n_u;
    }
}

// ============================================================================
// 1B. Fused Split-K Router Reduce + Parallel-Token Top-8 + 256-Thread Parallel Dedup
//     Groups: (1, 1, 1), Local: (256, 1, 1) [8 x SIMD32, 4160 B SLM, 0 atomics]
//     Reads Split-K partial logits [SK, N, 256] directly (eliminates reduce launch),
//     replaces tid==0 serial histogram/scatter with 256-thread broadcast SLM scan +
//     SIMD32 prefix sum. Produces 100% bit-identical outputs to xe2_router_topk_dedup!
// ============================================================================
__attribute__((intel_reqd_sub_group_size(32)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xe2_router_topk_dedup_sk(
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
    const int wave = (int)get_sub_group_id();        // 0..7 (1 SIMD32 per token)
    const int lane = (int)get_sub_group_local_id();  // 0..31 (8 logits/lane)

    __local int   s_top_id[128 * 8]; // 4096 B (supports decode N=1..8 AND prefill N<=128!)
    __local float s_top_w[128 * 8];  // 4096 B
    __local int   s_wave_u[8];       //   32 B
    __local int   s_wave_p[8];       //   32 B -> Total 8256 B SLM

    const ulong sk_stride = (ulong)N * 256UL;

    for (int tb = 0; tb < N; tb += 8) {
        const int t = tb + wave;
        if (t < N) {
            const __global float * base = logits_part + (ulong)t * 256UL + (ulong)lane;
            float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
            float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
            for (int sk = 0; sk < SK; ++sk) {
                const __global float * rp = base + (ulong)sk * sk_stride;
                r0 += rp[  0]; r1 += rp[ 32]; r2 += rp[ 64]; r3 += rp[ 96];
                r4 += rp[128]; r5 += rp[160]; r6 += rp[192]; r7 += rp[224];
            }
            float mx = fmax(fmax(fmax(r0, r1), fmax(r2, r3)), fmax(fmax(r4, r5), fmax(r6, r7)));
            mx = xe2_sg32_max(mx);

            r0 = exp(r0 - mx); r1 = exp(r1 - mx); r2 = exp(r2 - mx); r3 = exp(r3 - mx);
            r4 = exp(r4 - mx); r5 = exp(r5 - mx); r6 = exp(r6 - mx); r7 = exp(r7 - mx);
            const float inv = 1.0f / fmax(xe2_sg32_sum((r0 + r1 + r2 + r3) + (r4 + r5 + r6 + r7)), 1e-30f);
            r0 *= inv; r1 *= inv; r2 *= inv; r3 *= inv;
            r4 *= inv; r5 *= inv; r6 *= inv; r7 *= inv;

            float wsum = 0.0f;
            #pragma unroll
            for (int sel = 0; sel < 8; ++sel) {
                float bv = r0; int bi = 0 + lane;
                if (r1 > bv) { bv = r1; bi =  32 + lane; }
                if (r2 > bv) { bv = r2; bi =  64 + lane; }
                if (r3 > bv) { bv = r3; bi =  96 + lane; }
                if (r4 > bv) { bv = r4; bi = 128 + lane; }
                if (r5 > bv) { bv = r5; bi = 160 + lane; }
                if (r6 > bv) { bv = r6; bi = 192 + lane; }
                if (r7 > bv) { bv = r7; bi = 224 + lane; }
                #pragma unroll
                for (uint off = 16u; off > 0u; off >>= 1) {
                    const float ov = intel_sub_group_shuffle_xor(bv, off);
                    const int   oi = intel_sub_group_shuffle_xor(bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0) {
                    s_top_id[t * 8 + sel] = bi;
                    s_top_w[t * 8 + sel]  = bv;
                    wsum += bv;
                }
                if ((bi & 31) == lane) {
                    const int wk = bi >> 5;
                    if      (wk == 0) r0 = -2.0f; else if (wk == 1) r1 = -2.0f;
                    else if (wk == 2) r2 = -2.0f; else if (wk == 3) r3 = -2.0f;
                    else if (wk == 4) r4 = -2.0f; else if (wk == 5) r5 = -2.0f;
                    else if (wk == 6) r6 = -2.0f; else              r7 = -2.0f;
                }
            }
            if (lane == 0) {
                const float iw = (wsum > 0.0f) ? (1.0f / wsum) : 0.125f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) s_top_w[t * 8 + k] *= iw;
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 256-thread parallel expert dedup: thread tid owns expert e = tid (0..255)
    const int tot_p = N * 8;
    int c = 0;
    for (int i = 0; i < tot_p; ++i) {
        c += (s_top_id[i] == tid) ? 1 : 0;
    }
    const int is_u  = (c > 0) ? 1 : 0;
    const int inc_u = xe2_sg32_scan_inc(is_u, lane);
    const int inc_p = xe2_sg32_scan_inc(c,    lane);
    if (lane == 31) {
        s_wave_u[wave] = inc_u;
        s_wave_p[wave] = inc_p;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int base_u = 0, base_p = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < wave) {
            base_u += s_wave_u[w];
            base_p += s_wave_p[w];
        }
    }
    if (tid == 255) {
        out_n_uniq[0] = base_u + inc_u;
    }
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
// 2. 3-Barrier SIMD32 Register-Shuffle FWHT-256 + INT8 Quantize [N, 2048]
//    Groups: (8, N, 1), Local: (256, 1, 1) [2080 B SLM, 0.092-0.101 ms / 40L!]
//    scale_mul = XE2_MOE_GU_SCALE (1.063f) variance-preserving factor.
// ============================================================================
__attribute__((intel_reqd_sub_group_size(32)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xe2_fwht256_quant_in(
        const __global float * restrict X,        // [N, 2048]
        const __global float * restrict signs_in, // [2048]
        __global int         * restrict X_q8,     // [N, 512] int32
        __global float       * restrict X_sc,     // [N, 8]
        float scale_mul) {
    const int grp  = (int)get_group_id(0);           // 0..7
    const int tok  = (int)get_group_id(1);
    const int tid  = (int)get_local_id(0);           // 0..255
    const int wave = (int)get_sub_group_id();        // 0..7
    const int lane = (int)get_sub_group_local_id();  // 0..31

    __local float s_a[256];
    __local float s_b[256];
    __local float s_w[8];

    float v = X[(ulong)tok * 2048UL + (ulong)(grp * 256 + tid)] * signs_in[grp * 256 + tid];
    #pragma unroll
    for (uint h = 1u; h <= 16u; h <<= 1) {
        const float b = intel_sub_group_shuffle_xor(v, h);
        v = ((uint)lane & h) ? (b - v) : (v + b);
    }
    s_a[tid] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    { const float a = s_a[tid], b = s_a[tid ^ 32]; s_b[tid] = (tid & 32) ? (b - a) : (a + b); }
    barrier(CLK_LOCAL_MEM_FENCE);
    { const float a = s_b[tid], b = s_b[tid ^ 64]; s_a[tid] = (tid & 64) ? (b - a) : (a + b); }
    barrier(CLK_LOCAL_MEM_FENCE);
    { const float a = s_a[tid], b = s_a[tid ^ 128]; v = ((tid & 128) ? (b - a) : (a + b)) * 0.0625f; }

    const float am = xe2_sg32_max(fabs(v));
    if (lane == 0) s_w[wave] = am;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0) {
        float m = 0.0f;
        for (int w = 0; w < 8; ++w) m = fmax(m, s_w[w]);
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

// ============================================================================
// 3a. MoE GU 4A Fast Path for N=1 (cl_verify[1]: pcnt == 1 always, 4A-SWAR0, 0 B SLM!)
//     Raw .qz4 W_gu [E][16][2][8][4][32] uint4 + [E][16][2][8][32] half untouched.
//     Groups: (8, 8, 1), Local: (64, 1, 1) [4 x SIMD16 = 2 x 32-row blocks = 64 rows/WG]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_moe_gu_4a_swar_n1(
        const __global uchar * restrict W_gu,          // [256 * 540,672 B]
        const __global int   * restrict d_n_uniq,      // [1]
        const __global int   * restrict uniq_exp_id,   // [N*8]
        const __global int   * restrict uniq_pair_off, // [N*8]
        const __global int   * restrict pair_tok,      // [N*8]
        const __global uint4 * restrict X_q8,          // [N, 128] uint4
        const __global float * restrict X_sc256,       // [N, 8]
        __global float       * restrict H_mid,         // [N*8, 512]
        float vp_scale) {                              // optional extra runtime VP scale (1.0f if baked in FWHT)
    const int u_idx = (int)get_group_id(1);
    if (u_idx >= d_n_uniq[0]) return;

    const int sg     = (int)get_sub_group_id();       // 0..3
    const int sgl    = (int)get_sub_group_local_id(); // 0..15
    const int blk    = (int)get_group_id(0) * 2 + (sg >> 1); // 0..15
    const int lane32 = ((sg & 1) << 4) | sgl;         // 0..31
    const int row    = blk * 32 + lane32;

    const int eid  = uniq_exp_id[u_idx];
    const int p0   = uniq_pair_off[u_idx];
    const int tok0 = pair_tok[p0];

    const __global uchar * base = W_gu + (ulong)eid * 540672UL;
    const __global uint4 * g_qs = (const __global uint4 *)base + ((ulong)(blk * 2 + 0) * 32UL) * 32UL + (ulong)lane32;
    const __global uint4 * u_qs = (const __global uint4 *)base + ((ulong)(blk * 2 + 1) * 32UL) * 32UL + (ulong)lane32;
    const __global half  * g_sc = (const __global half  *)(base + 524288UL) + (ulong)(blk * 2 + 0) * 256UL + (ulong)lane32;
    const __global half  * u_sc = (const __global half  *)(base + 524288UL) + (ulong)(blk * 2 + 1) * 256UL + (ulong)lane32;

    const __global uint4 * xt0 = X_q8 + (ulong)tok0 * 128UL;
    const __global float * xs0 = X_sc256 + (ulong)tok0 * 8UL;

    float vg = 0.0f, vu = 0.0f;
    __attribute__((opencl_unroll_hint(1)))
    for (int g = 0; g < 8; ++g) {
        const float dg = convert_float(g_sc[g * 32]);
        const float du = convert_float(u_sc[g * 32]);
        int sgi = 0, sui = 0;
        __attribute__((opencl_unroll_hint(1)))
        for (int c = 0; c < 4; ++c) {
            const uint4 qg = g_qs[(g * 4 + c) * 32];
            const uint4 qu = u_qs[(g * 4 + c) * 32];
            const __global uint4 * xc = xt0 + g * 16 + c * 4;
            #define XE2_GU_SWAR_STEP(QG, QU, XV) \
                sgi = dot_acc_sat_4x8packed_ss_int(xe2_unpack_4a_swar((QG)),       (XV).x, sgi); \
                sgi = dot_acc_sat_4x8packed_ss_int(xe2_unpack_4a_swar((QG) >> 8),  (XV).y, sgi); \
                sgi = dot_acc_sat_4x8packed_ss_int(xe2_unpack_4a_swar((QG) >> 16), (XV).z, sgi); \
                sgi = dot_acc_sat_4x8packed_ss_int(xe2_unpack_4a_swar((QG) >> 24), (XV).w, sgi); \
                sui = dot_acc_sat_4x8packed_ss_int(xe2_unpack_4a_swar((QU)),       (XV).x, sui); \
                sui = dot_acc_sat_4x8packed_ss_int(xe2_unpack_4a_swar((QU) >> 8),  (XV).y, sui); \
                sui = dot_acc_sat_4x8packed_ss_int(xe2_unpack_4a_swar((QU) >> 16), (XV).z, sui); \
                sui = dot_acc_sat_4x8packed_ss_int(xe2_unpack_4a_swar((QU) >> 24), (XV).w, sui);
            { const uint4 x = xc[0]; XE2_GU_SWAR_STEP(qg.x, qu.x, x); }
            { const uint4 x = xc[1]; XE2_GU_SWAR_STEP(qg.y, qu.y, x); }
            { const uint4 x = xc[2]; XE2_GU_SWAR_STEP(qg.z, qu.z, x); }
            { const uint4 x = xc[3]; XE2_GU_SWAR_STEP(qg.w, qu.w, x); }
            #undef XE2_GU_SWAR_STEP
        }
        const float xs = xs0[g] * vp_scale;
        vg += dg * xs * (float)sgi;
        vu += du * xs * (float)sui;
    }
    H_mid[(ulong)p0 * 512UL + (ulong)row] = xe2_silu(vg) * vu;
}

// ============================================================================
// 3b. MoE GU 4A-SLM256 Deduplicated Adaptive DP4A/XMX-DPAS (p=1..16, 1024 B SLM!)
//     Self-initializes s_lut[256] via SWAR0 (zero global LUT buffer needed!).
//     Dispatches pcnt==1 DP4A, pcnt==2..4 zero-padded M=4 DPAS, pcnt>=5 zero-padded M=8 DPAS!
//     Groups: (8, N*8, 1), Local: (64, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_moe_gu_4a_slm_dedup(
        const __global uchar * restrict W_gu,
        const __global int   * restrict d_n_uniq,
        const __global int   * restrict uniq_exp_id,
        const __global int   * restrict uniq_pair_off,
        const __global int   * restrict uniq_pair_cnt,
        const __global int   * restrict pair_tok,
        const __global uint4 * restrict X_q8,    // [N, 128] uint4 (also read as short[N, 1024] for DPAS!)
        const __global float * restrict X_sc256, // [N, 8]
        __global float       * restrict H_mid,   // [N*8, 512]
        float vp_scale) {                        // 1.0f if VP scale already baked into FWHT X_sc256
    // P4-1: workgroup-uniform early exit BEFORE SLM init & barrier (skips ~40-45% dead WGs at N=2..8!)
    const int u_idx = (int)get_group_id(1);
    if (u_idx >= d_n_uniq[0]) return;

    __local uint s_lut[256]; // 1024 B SLM
    {
        const uint lid = (uint)get_local_id(0);
        for (uint i = lid; i < 256u; i += 64u) s_lut[i] = xe2_unpack_4a_swar(i);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int sg     = (int)get_sub_group_id();
    const int sgl    = (int)get_sub_group_local_id();
    const int blk    = (int)get_group_id(0) * 2 + (sg >> 1);
    const int lane32 = ((sg & 1) << 4) | sgl;
    const int row    = blk * 32 + lane32;

    const int eid  = uniq_exp_id[u_idx];
    const int p0   = uniq_pair_off[u_idx];
    const int pcnt = uniq_pair_cnt[u_idx];

    const __global uchar * base = W_gu + (ulong)eid * 540672UL;
    const __global uint4 * g_qs = (const __global uint4 *)base + ((ulong)(blk * 2 + 0) * 32UL) * 32UL + (ulong)lane32;
    const __global uint4 * u_qs = (const __global uint4 *)base + ((ulong)(blk * 2 + 1) * 32UL) * 32UL + (ulong)lane32;
    const __global half  * g_sc = (const __global half  *)(base + 524288UL) + (ulong)(blk * 2 + 0) * 256UL + (ulong)lane32;
    const __global half  * u_sc = (const __global half  *)(base + 524288UL) + (ulong)(blk * 2 + 1) * 256UL + (ulong)lane32;

    // Fast path: pcnt == 1 (dominant in N=1..8 decode/verify!) -> Vector DP4A
    if (pcnt == 1) {
        const int tok0 = pair_tok[p0];
        const __global uint4 * xt0 = X_q8 + (ulong)tok0 * 128UL;
        const __global float * xs0 = X_sc256 + (ulong)tok0 * 8UL;
        float vg = 0.0f, vu = 0.0f;
        __attribute__((opencl_unroll_hint(1)))
        for (int g = 0; g < 8; ++g) {
            const float dg = convert_float(g_sc[g * 32]);
            const float du = convert_float(u_sc[g * 32]);
            int sgi = 0, sui = 0;
            __attribute__((opencl_unroll_hint(1)))
            for (int c = 0; c < 4; ++c) {
                const uint4 qg = g_qs[(g * 4 + c) * 32];
                const uint4 qu = u_qs[(g * 4 + c) * 32];
                const __global uint4 * xc = xt0 + g * 16 + c * 4;
                #define XE2_GU_SLM_STEP(QG, QU, XV) \
                    sgi = dot_acc_sat_4x8packed_ss_int(s_lut[(QG) & 0xFFu],         (XV).x, sgi); \
                    sgi = dot_acc_sat_4x8packed_ss_int(s_lut[((QG) >> 8) & 0xFFu],  (XV).y, sgi); \
                    sgi = dot_acc_sat_4x8packed_ss_int(s_lut[((QG) >> 16) & 0xFFu], (XV).z, sgi); \
                    sgi = dot_acc_sat_4x8packed_ss_int(s_lut[((QG) >> 24) & 0xFFu], (XV).w, sgi); \
                    sui = dot_acc_sat_4x8packed_ss_int(s_lut[(QU) & 0xFFu],         (XV).x, sui); \
                    sui = dot_acc_sat_4x8packed_ss_int(s_lut[((QU) >> 8) & 0xFFu],  (XV).y, sui); \
                    sui = dot_acc_sat_4x8packed_ss_int(s_lut[((QU) >> 16) & 0xFFu], (XV).z, sui); \
                    sui = dot_acc_sat_4x8packed_ss_int(s_lut[((QU) >> 24) & 0xFFu], (XV).w, sui);
                { const uint4 x = xc[0]; XE2_GU_SLM_STEP(qg.x, qu.x, x); }
                { const uint4 x = xc[1]; XE2_GU_SLM_STEP(qg.y, qu.y, x); }
                { const uint4 x = xc[2]; XE2_GU_SLM_STEP(qg.z, qu.z, x); }
                { const uint4 x = xc[3]; XE2_GU_SLM_STEP(qg.w, qu.w, x); }
                #undef XE2_GU_SLM_STEP
            }
            const float xs = xs0[g] * vp_scale;
            vg += dg * xs * (float)sgi;
            vu += du * xs * (float)sui;
        }
        H_mid[(ulong)p0 * 512UL + (ulong)row] = xe2_silu(vg) * vu;
        return;
    }

    const __global short * X_q8s = (const __global short *)X_q8;

    // pcnt >= 2: XMX DPAS M=4 (for pcnt <= 4) or chunked M=4 loop (0 B spill in mod_128grf!)
    for (int bk = 0; bk < pcnt; bk += 4) {
        const int rem = pcnt - bk;
        const int t0 = pair_tok[p0 + bk + 0];
        const int t1 = (rem > 1) ? pair_tok[p0 + bk + 1] : t0;
        const int t2 = (rem > 2) ? pair_tok[p0 + bk + 2] : t0;
        const int t3 = (rem > 3) ? pair_tok[p0 + bk + 3] : t0;

        float4 vg = (float4)(0.0f), vu = (float4)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int g = 0; g < 8; ++g) {
            const float dg = convert_float(g_sc[g * 32]);
            const float du = convert_float(u_sc[g * 32]);
            int4 sgi = (int4)(0), sui = (int4)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int c = 0; c < 4; ++c) {
                const uint4 qg = g_qs[(g * 4 + c) * 32];
                const uint4 qu = u_qs[(g * 4 + c) * 32];
                const uint kb0 = (uint)(g * 8 + c * 2) * 16u + (uint)sgl;
                const uint kb1 = kb0 + 16u;
                const short4 a0 = (short4)(
                    X_q8s[(ulong)t0 * 1024UL + kb0],
                    (rem > 1) ? X_q8s[(ulong)t1 * 1024UL + kb0] : (short)0,
                    (rem > 2) ? X_q8s[(ulong)t2 * 1024UL + kb0] : (short)0,
                    (rem > 3) ? X_q8s[(ulong)t3 * 1024UL + kb0] : (short)0);
                const short4 a1 = (short4)(
                    X_q8s[(ulong)t0 * 1024UL + kb1],
                    (rem > 1) ? X_q8s[(ulong)t1 * 1024UL + kb1] : (short)0,
                    (rem > 2) ? X_q8s[(ulong)t2 * 1024UL + kb1] : (short)0,
                    (rem > 3) ? X_q8s[(ulong)t3 * 1024UL + kb1] : (short)0);
                const int8 bg0 = (int8)(
                    as_int(s_lut[qg.x & 0xFFu]), as_int(s_lut[(qg.x >> 8) & 0xFFu]),
                    as_int(s_lut[(qg.x >> 16) & 0xFFu]), as_int(s_lut[(qg.x >> 24) & 0xFFu]),
                    as_int(s_lut[qg.y & 0xFFu]), as_int(s_lut[(qg.y >> 8) & 0xFFu]),
                    as_int(s_lut[(qg.y >> 16) & 0xFFu]), as_int(s_lut[(qg.y >> 24) & 0xFFu]));
                sgi = intel_sub_group_i8_i8_matrix_mad_k32(a0, bg0, sgi);
                const int8 bg1 = (int8)(
                    as_int(s_lut[qg.z & 0xFFu]), as_int(s_lut[(qg.z >> 8) & 0xFFu]),
                    as_int(s_lut[(qg.z >> 16) & 0xFFu]), as_int(s_lut[(qg.z >> 24) & 0xFFu]),
                    as_int(s_lut[qg.w & 0xFFu]), as_int(s_lut[(qg.w >> 8) & 0xFFu]),
                    as_int(s_lut[(qg.w >> 16) & 0xFFu]), as_int(s_lut[(qg.w >> 24) & 0xFFu]));
                sgi = intel_sub_group_i8_i8_matrix_mad_k32(a1, bg1, sgi);
                const int8 bu0 = (int8)(
                    as_int(s_lut[qu.x & 0xFFu]), as_int(s_lut[(qu.x >> 8) & 0xFFu]),
                    as_int(s_lut[(qu.x >> 16) & 0xFFu]), as_int(s_lut[(qu.x >> 24) & 0xFFu]),
                    as_int(s_lut[qu.y & 0xFFu]), as_int(s_lut[(qu.y >> 8) & 0xFFu]),
                    as_int(s_lut[(qu.y >> 16) & 0xFFu]), as_int(s_lut[(qu.y >> 24) & 0xFFu]));
                sui = intel_sub_group_i8_i8_matrix_mad_k32(a0, bu0, sui);
                const int8 bu1 = (int8)(
                    as_int(s_lut[qu.z & 0xFFu]), as_int(s_lut[(qu.z >> 8) & 0xFFu]),
                    as_int(s_lut[(qu.z >> 16) & 0xFFu]), as_int(s_lut[(qu.z >> 24) & 0xFFu]),
                    as_int(s_lut[qu.w & 0xFFu]), as_int(s_lut[(qu.w >> 8) & 0xFFu]),
                    as_int(s_lut[(qu.w >> 16) & 0xFFu]), as_int(s_lut[(qu.w >> 24) & 0xFFu]));
                sui = intel_sub_group_i8_i8_matrix_mad_k32(a1, bu1, sui);
            }
            { const float xs = X_sc256[(ulong)t0 * 8UL + (ulong)g] * vp_scale; vg.s0 += dg * xs * (float)sgi.s0; vu.s0 += du * xs * (float)sui.s0; }
            if (rem > 1) { const float xs = X_sc256[(ulong)t1 * 8UL + (ulong)g] * vp_scale; vg.s1 += dg * xs * (float)sgi.s1; vu.s1 += du * xs * (float)sui.s1; }
            if (rem > 2) { const float xs = X_sc256[(ulong)t2 * 8UL + (ulong)g] * vp_scale; vg.s2 += dg * xs * (float)sgi.s2; vu.s2 += du * xs * (float)sui.s2; }
            if (rem > 3) { const float xs = X_sc256[(ulong)t3 * 8UL + (ulong)g] * vp_scale; vg.s3 += dg * xs * (float)sgi.s3; vu.s3 += du * xs * (float)sui.s3; }
        }
        H_mid[(ulong)(p0 + bk + 0) * 512UL + (ulong)row] = xe2_silu(vg.s0) * vu.s0;
        if (rem > 1) H_mid[(ulong)(p0 + bk + 1) * 512UL + (ulong)row] = xe2_silu(vg.s1) * vu.s1;
        if (rem > 2) H_mid[(ulong)(p0 + bk + 2) * 512UL + (ulong)row] = xe2_silu(vg.s2) * vu.s2;
        if (rem > 3) H_mid[(ulong)(p0 + bk + 3) * 512UL + (ulong)row] = xe2_silu(vg.s3) * vu.s3;
    }
}

// ============================================================================
// 3c. MoE GU 4A-SLM256 High-Batch M=8 XMX DPAS (for N=8 verify / Prefill, 80.5 GB/s / 5.00 TOPS!)
//     Compile in mod_256grf (or mod_128grf -- both 0 B spill!). Handles pcnt=1..16 with M=8 DPAS.
//     Groups: (8, N*8, 1), Local: (64, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_moe_gu_4a_slm_dpas8(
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
    // P4-1: workgroup-uniform early exit BEFORE SLM init & barrier
    const int u_idx = (int)get_group_id(1);
    if (u_idx >= d_n_uniq[0]) return;

    __local uint s_lut[256];
    {
        const uint lid = (uint)get_local_id(0);
        for (uint i = lid; i < 256u; i += 64u) s_lut[i] = xe2_unpack_4a_swar(i);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int sg     = (int)get_sub_group_id();
    const int sgl    = (int)get_sub_group_local_id();
    const int blk    = (int)get_group_id(0) * 2 + (sg >> 1);
    const int lane32 = ((sg & 1) << 4) | sgl;
    const int row    = blk * 32 + lane32;

    const int eid  = uniq_exp_id[u_idx];
    const int p0   = uniq_pair_off[u_idx];
    const int pcnt = uniq_pair_cnt[u_idx];

    const __global uchar * base = W_gu + (ulong)eid * 540672UL;
    const __global uint4 * g_qs = (const __global uint4 *)base + ((ulong)(blk * 2 + 0) * 32UL) * 32UL + (ulong)lane32;
    const __global uint4 * u_qs = (const __global uint4 *)base + ((ulong)(blk * 2 + 1) * 32UL) * 32UL + (ulong)lane32;
    const __global half  * g_sc = (const __global half  *)(base + 524288UL) + (ulong)(blk * 2 + 0) * 256UL + (ulong)lane32;
    const __global half  * u_sc = (const __global half  *)(base + 524288UL) + (ulong)(blk * 2 + 1) * 256UL + (ulong)lane32;
    const __global short * X_q8s = (const __global short *)X_q8;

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
            const float dg = convert_float(g_sc[g * 32]);
            const float du = convert_float(u_sc[g * 32]);
            int8 sgi = (int8)(0), sui = (int8)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int c = 0; c < 4; ++c) {
                const uint4 qg = g_qs[(g * 4 + c) * 32];
                const uint4 qu = u_qs[(g * 4 + c) * 32];
                const uint kb0 = (uint)(g * 8 + c * 2) * 16u + (uint)sgl;
                const uint kb1 = kb0 + 16u;
                const short8 a0 = (short8)(
                    X_q8s[(ulong)t0*1024UL+kb0],
                    (rem>1)?X_q8s[(ulong)t1*1024UL+kb0]:(short)0, (rem>2)?X_q8s[(ulong)t2*1024UL+kb0]:(short)0,
                    (rem>3)?X_q8s[(ulong)t3*1024UL+kb0]:(short)0, (rem>4)?X_q8s[(ulong)t4*1024UL+kb0]:(short)0,
                    (rem>5)?X_q8s[(ulong)t5*1024UL+kb0]:(short)0, (rem>6)?X_q8s[(ulong)t6*1024UL+kb0]:(short)0,
                    (rem>7)?X_q8s[(ulong)t7*1024UL+kb0]:(short)0);
                const short8 a1 = (short8)(
                    X_q8s[(ulong)t0*1024UL+kb1],
                    (rem>1)?X_q8s[(ulong)t1*1024UL+kb1]:(short)0, (rem>2)?X_q8s[(ulong)t2*1024UL+kb1]:(short)0,
                    (rem>3)?X_q8s[(ulong)t3*1024UL+kb1]:(short)0, (rem>4)?X_q8s[(ulong)t4*1024UL+kb1]:(short)0,
                    (rem>5)?X_q8s[(ulong)t5*1024UL+kb1]:(short)0, (rem>6)?X_q8s[(ulong)t6*1024UL+kb1]:(short)0,
                    (rem>7)?X_q8s[(ulong)t7*1024UL+kb1]:(short)0);
                const int8 bg0 = (int8)(
                    as_int(s_lut[qg.x & 0xFFu]), as_int(s_lut[(qg.x >> 8) & 0xFFu]),
                    as_int(s_lut[(qg.x >> 16) & 0xFFu]), as_int(s_lut[(qg.x >> 24) & 0xFFu]),
                    as_int(s_lut[qg.y & 0xFFu]), as_int(s_lut[(qg.y >> 8) & 0xFFu]),
                    as_int(s_lut[(qg.y >> 16) & 0xFFu]), as_int(s_lut[(qg.y >> 24) & 0xFFu]));
                sgi = intel_sub_group_i8_i8_matrix_mad_k32(a0, bg0, sgi);
                const int8 bg1 = (int8)(
                    as_int(s_lut[qg.z & 0xFFu]), as_int(s_lut[(qg.z >> 8) & 0xFFu]),
                    as_int(s_lut[(qg.z >> 16) & 0xFFu]), as_int(s_lut[(qg.z >> 24) & 0xFFu]),
                    as_int(s_lut[qg.w & 0xFFu]), as_int(s_lut[(qg.w >> 8) & 0xFFu]),
                    as_int(s_lut[(qg.w >> 16) & 0xFFu]), as_int(s_lut[(qg.w >> 24) & 0xFFu]));
                sgi = intel_sub_group_i8_i8_matrix_mad_k32(a1, bg1, sgi);
                const int8 bu0 = (int8)(
                    as_int(s_lut[qu.x & 0xFFu]), as_int(s_lut[(qu.x >> 8) & 0xFFu]),
                    as_int(s_lut[(qu.x >> 16) & 0xFFu]), as_int(s_lut[(qu.x >> 24) & 0xFFu]),
                    as_int(s_lut[qu.y & 0xFFu]), as_int(s_lut[(qu.y >> 8) & 0xFFu]),
                    as_int(s_lut[(qu.y >> 16) & 0xFFu]), as_int(s_lut[(qu.y >> 24) & 0xFFu]));
                sui = intel_sub_group_i8_i8_matrix_mad_k32(a0, bu0, sui);
                const int8 bu1 = (int8)(
                    as_int(s_lut[qu.z & 0xFFu]), as_int(s_lut[(qu.z >> 8) & 0xFFu]),
                    as_int(s_lut[(qu.z >> 16) & 0xFFu]), as_int(s_lut[(qu.z >> 24) & 0xFFu]),
                    as_int(s_lut[qu.w & 0xFFu]), as_int(s_lut[(qu.w >> 8) & 0xFFu]),
                    as_int(s_lut[(qu.w >> 16) & 0xFFu]), as_int(s_lut[(qu.w >> 24) & 0xFFu]));
                sui = intel_sub_group_i8_i8_matrix_mad_k32(a1, bu1, sui);
            }
            { const float xs=X_sc256[(ulong)t0*8UL+(ulong)g]*vp_scale; vg.s0+=dg*xs*(float)sgi.s0; vu.s0+=du*xs*(float)sui.s0; }
            if (rem>1){ const float xs=X_sc256[(ulong)t1*8UL+(ulong)g]*vp_scale; vg.s1+=dg*xs*(float)sgi.s1; vu.s1+=du*xs*(float)sui.s1; }
            if (rem>2){ const float xs=X_sc256[(ulong)t2*8UL+(ulong)g]*vp_scale; vg.s2+=dg*xs*(float)sgi.s2; vu.s2+=du*xs*(float)sui.s2; }
            if (rem>3){ const float xs=X_sc256[(ulong)t3*8UL+(ulong)g]*vp_scale; vg.s3+=dg*xs*(float)sgi.s3; vu.s3+=du*xs*(float)sui.s3; }
            if (rem>4){ const float xs=X_sc256[(ulong)t4*8UL+(ulong)g]*vp_scale; vg.s4+=dg*xs*(float)sgi.s4; vu.s4+=du*xs*(float)sui.s4; }
            if (rem>5){ const float xs=X_sc256[(ulong)t5*8UL+(ulong)g]*vp_scale; vg.s5+=dg*xs*(float)sgi.s5; vu.s5+=du*xs*(float)sui.s5; }
            if (rem>6){ const float xs=X_sc256[(ulong)t6*8UL+(ulong)g]*vp_scale; vg.s6+=dg*xs*(float)sgi.s6; vu.s6+=du*xs*(float)sui.s6; }
            if (rem>7){ const float xs=X_sc256[(ulong)t7*8UL+(ulong)g]*vp_scale; vg.s7+=dg*xs*(float)sgi.s7; vu.s7+=du*xs*(float)sui.s7; }
        }
        H_mid[(ulong)(p0+bk+0)*512UL+(ulong)row] = xe2_silu(vg.s0) * vu.s0;
        if (rem>1) H_mid[(ulong)(p0+bk+1)*512UL+(ulong)row] = xe2_silu(vg.s1) * vu.s1;
        if (rem>2) H_mid[(ulong)(p0+bk+2)*512UL+(ulong)row] = xe2_silu(vg.s2) * vu.s2;
        if (rem>3) H_mid[(ulong)(p0+bk+3)*512UL+(ulong)row] = xe2_silu(vg.s3) * vu.s3;
        if (rem>4) H_mid[(ulong)(p0+bk+4)*512UL+(ulong)row] = xe2_silu(vg.s4) * vu.s4;
        if (rem>5) H_mid[(ulong)(p0+bk+5)*512UL+(ulong)row] = xe2_silu(vg.s5) * vu.s5;
        if (rem>6) H_mid[(ulong)(p0+bk+6)*512UL+(ulong)row] = xe2_silu(vg.s6) * vu.s6;
        if (rem>7) H_mid[(ulong)(p0+bk+7)*512UL+(ulong)row] = xe2_silu(vg.s7) * vu.s7;
    }
}

#ifdef XE2_MOD_256GRF
// ============================================================================
// 3d. MoE GU 4A-SLM256 Adaptive 3-Tier Single-Pass (mod_256grf ONLY, P4-5!)
//     pcnt == 1    -> Vector DP4A (1 pass)
//     pcnt == 2..4 -> M=4 XMX DPAS (1 pass)
//     pcnt >= 5    -> M=8 XMX DPAS (single 540 KiB read for hot experts p=5..8!)
//     Strictly guarded by #ifdef XE2_MOD_256GRF -> 0 B spill in BOTH modules,
//     100% bit-exact (0.000e+00) with swar_n1 and slm_dedup!
//     Groups: (8, N*8, 1), Local: (64, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_moe_gu_4a_slm_dedup_m8(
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
    // P4-1: workgroup-uniform early exit BEFORE SLM init & barrier
    const int u_idx = (int)get_group_id(1);
    if (u_idx >= d_n_uniq[0]) return;

    __local uint s_lut[256]; // 1024 B SLM
    {
        const uint lid = (uint)get_local_id(0);
        for (uint i = lid; i < 256u; i += 64u) s_lut[i] = xe2_unpack_4a_swar(i);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int sg     = (int)get_sub_group_id();
    const int sgl    = (int)get_sub_group_local_id();
    const int blk    = (int)get_group_id(0) * 2 + (sg >> 1);
    const int lane32 = ((sg & 1) << 4) | sgl;
    const int row    = blk * 32 + lane32;

    const int eid  = uniq_exp_id[u_idx];
    const int p0   = uniq_pair_off[u_idx];
    const int pcnt = uniq_pair_cnt[u_idx];

    const __global uchar * base = W_gu + (ulong)eid * 540672UL;
    const __global uint4 * g_qs = (const __global uint4 *)base + ((ulong)(blk * 2 + 0) * 32UL) * 32UL + (ulong)lane32;
    const __global uint4 * u_qs = (const __global uint4 *)base + ((ulong)(blk * 2 + 1) * 32UL) * 32UL + (ulong)lane32;
    const __global half  * g_sc = (const __global half  *)(base + 524288UL) + (ulong)(blk * 2 + 0) * 256UL + (ulong)lane32;
    const __global half  * u_sc = (const __global half  *)(base + 524288UL) + (ulong)(blk * 2 + 1) * 256UL + (ulong)lane32;

    // Tier 1: pcnt == 1 -> Vector DP4A (1 pass)
    if (pcnt == 1) {
        const int tok0 = pair_tok[p0];
        const __global uint4 * xt0 = X_q8 + (ulong)tok0 * 128UL;
        const __global float * xs0 = X_sc256 + (ulong)tok0 * 8UL;
        float vg = 0.0f, vu = 0.0f;
        __attribute__((opencl_unroll_hint(1)))
        for (int g = 0; g < 8; ++g) {
            const float dg = convert_float(g_sc[g * 32]);
            const float du = convert_float(u_sc[g * 32]);
            int sgi = 0, sui = 0;
            __attribute__((opencl_unroll_hint(1)))
            for (int c = 0; c < 4; ++c) {
                const uint4 qg = g_qs[(g * 4 + c) * 32];
                const uint4 qu = u_qs[(g * 4 + c) * 32];
                const __global uint4 * xc = xt0 + g * 16 + c * 4;
                #define XE2_GU_M8_P1(QG, QU, XV) \
                    sgi = dot_acc_sat_4x8packed_ss_int(s_lut[(QG) & 0xFFu],         (XV).x, sgi); \
                    sgi = dot_acc_sat_4x8packed_ss_int(s_lut[((QG) >> 8) & 0xFFu],  (XV).y, sgi); \
                    sgi = dot_acc_sat_4x8packed_ss_int(s_lut[((QG) >> 16) & 0xFFu], (XV).z, sgi); \
                    sgi = dot_acc_sat_4x8packed_ss_int(s_lut[((QG) >> 24) & 0xFFu], (XV).w, sgi); \
                    sui = dot_acc_sat_4x8packed_ss_int(s_lut[(QU) & 0xFFu],         (XV).x, sui); \
                    sui = dot_acc_sat_4x8packed_ss_int(s_lut[((QU) >> 8) & 0xFFu],  (XV).y, sui); \
                    sui = dot_acc_sat_4x8packed_ss_int(s_lut[((QU) >> 16) & 0xFFu], (XV).z, sui); \
                    sui = dot_acc_sat_4x8packed_ss_int(s_lut[((QU) >> 24) & 0xFFu], (XV).w, sui);
                { const uint4 x = xc[0]; XE2_GU_M8_P1(qg.x, qu.x, x); }
                { const uint4 x = xc[1]; XE2_GU_M8_P1(qg.y, qu.y, x); }
                { const uint4 x = xc[2]; XE2_GU_M8_P1(qg.z, qu.z, x); }
                { const uint4 x = xc[3]; XE2_GU_M8_P1(qg.w, qu.w, x); }
                #undef XE2_GU_M8_P1
            }
            const float xs = xs0[g] * vp_scale;
            vg += dg * xs * (float)sgi;
            vu += du * xs * (float)sui;
        }
        H_mid[(ulong)p0 * 512UL + (ulong)row] = xe2_silu(vg) * vu;
        return;
    }

    const __global short * X_q8s = (const __global short *)X_q8;

    // Tier 2: pcnt == 2..4 -> single-pass M=4 XMX DPAS
    if (pcnt <= 4) {
        const int t0 = pair_tok[p0 + 0];
        const int t1 = pair_tok[p0 + 1];
        const int t2 = (pcnt > 2) ? pair_tok[p0 + 2] : t0;
        const int t3 = (pcnt > 3) ? pair_tok[p0 + 3] : t0;

        float4 vg = (float4)(0.0f), vu = (float4)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int g = 0; g < 8; ++g) {
            const float dg = convert_float(g_sc[g * 32]);
            const float du = convert_float(u_sc[g * 32]);
            int4 sgi = (int4)(0), sui = (int4)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int c = 0; c < 4; ++c) {
                const uint4 qg = g_qs[(g * 4 + c) * 32];
                const uint4 qu = u_qs[(g * 4 + c) * 32];
                const uint kb0 = (uint)(g * 8 + c * 2) * 16u + (uint)sgl;
                const uint kb1 = kb0 + 16u;
                const short4 a0 = (short4)(
                    X_q8s[(ulong)t0 * 1024UL + kb0],
                    X_q8s[(ulong)t1 * 1024UL + kb0],
                    (pcnt > 2) ? X_q8s[(ulong)t2 * 1024UL + kb0] : (short)0,
                    (pcnt > 3) ? X_q8s[(ulong)t3 * 1024UL + kb0] : (short)0);
                const short4 a1 = (short4)(
                    X_q8s[(ulong)t0 * 1024UL + kb1],
                    X_q8s[(ulong)t1 * 1024UL + kb1],
                    (pcnt > 2) ? X_q8s[(ulong)t2 * 1024UL + kb1] : (short)0,
                    (pcnt > 3) ? X_q8s[(ulong)t3 * 1024UL + kb1] : (short)0);
                const int8 bg0 = (int8)(
                    as_int(s_lut[qg.x & 0xFFu]), as_int(s_lut[(qg.x >> 8) & 0xFFu]),
                    as_int(s_lut[(qg.x >> 16) & 0xFFu]), as_int(s_lut[(qg.x >> 24) & 0xFFu]),
                    as_int(s_lut[qg.y & 0xFFu]), as_int(s_lut[(qg.y >> 8) & 0xFFu]),
                    as_int(s_lut[(qg.y >> 16) & 0xFFu]), as_int(s_lut[(qg.y >> 24) & 0xFFu]));
                sgi = intel_sub_group_i8_i8_matrix_mad_k32(a0, bg0, sgi);
                const int8 bg1 = (int8)(
                    as_int(s_lut[qg.z & 0xFFu]), as_int(s_lut[(qg.z >> 8) & 0xFFu]),
                    as_int(s_lut[(qg.z >> 16) & 0xFFu]), as_int(s_lut[(qg.z >> 24) & 0xFFu]),
                    as_int(s_lut[qg.w & 0xFFu]), as_int(s_lut[(qg.w >> 8) & 0xFFu]),
                    as_int(s_lut[(qg.w >> 16) & 0xFFu]), as_int(s_lut[(qg.w >> 24) & 0xFFu]));
                sgi = intel_sub_group_i8_i8_matrix_mad_k32(a1, bg1, sgi);
                const int8 bu0 = (int8)(
                    as_int(s_lut[qu.x & 0xFFu]), as_int(s_lut[(qu.x >> 8) & 0xFFu]),
                    as_int(s_lut[(qu.x >> 16) & 0xFFu]), as_int(s_lut[(qu.x >> 24) & 0xFFu]),
                    as_int(s_lut[qu.y & 0xFFu]), as_int(s_lut[(qu.y >> 8) & 0xFFu]),
                    as_int(s_lut[(qu.y >> 16) & 0xFFu]), as_int(s_lut[(qu.y >> 24) & 0xFFu]));
                sui = intel_sub_group_i8_i8_matrix_mad_k32(a0, bu0, sui);
                const int8 bu1 = (int8)(
                    as_int(s_lut[qu.z & 0xFFu]), as_int(s_lut[(qu.z >> 8) & 0xFFu]),
                    as_int(s_lut[(qu.z >> 16) & 0xFFu]), as_int(s_lut[(qu.z >> 24) & 0xFFu]),
                    as_int(s_lut[qu.w & 0xFFu]), as_int(s_lut[(qu.w >> 8) & 0xFFu]),
                    as_int(s_lut[(qu.w >> 16) & 0xFFu]), as_int(s_lut[(qu.w >> 24) & 0xFFu]));
                sui = intel_sub_group_i8_i8_matrix_mad_k32(a1, bu1, sui);
            }
            { const float xs = X_sc256[(ulong)t0 * 8UL + (ulong)g] * vp_scale; vg.s0 += dg * xs * (float)sgi.s0; vu.s0 += du * xs * (float)sui.s0; }
            { const float xs = X_sc256[(ulong)t1 * 8UL + (ulong)g] * vp_scale; vg.s1 += dg * xs * (float)sgi.s1; vu.s1 += du * xs * (float)sui.s1; }
            if (pcnt > 2) { const float xs = X_sc256[(ulong)t2 * 8UL + (ulong)g] * vp_scale; vg.s2 += dg * xs * (float)sgi.s2; vu.s2 += du * xs * (float)sui.s2; }
            if (pcnt > 3) { const float xs = X_sc256[(ulong)t3 * 8UL + (ulong)g] * vp_scale; vg.s3 += dg * xs * (float)sgi.s3; vu.s3 += du * xs * (float)sui.s3; }
        }
        H_mid[(ulong)(p0 + 0) * 512UL + (ulong)row] = xe2_silu(vg.s0) * vu.s0;
        H_mid[(ulong)(p0 + 1) * 512UL + (ulong)row] = xe2_silu(vg.s1) * vu.s1;
        if (pcnt > 2) H_mid[(ulong)(p0 + 2) * 512UL + (ulong)row] = xe2_silu(vg.s2) * vu.s2;
        if (pcnt > 3) H_mid[(ulong)(p0 + 3) * 512UL + (ulong)row] = xe2_silu(vg.s3) * vu.s3;
        return;
    }

    // Tier 3: pcnt >= 5 -> single-pass M=8 XMX DPAS (eliminates 2nd 540 KiB read on hot experts @ N=8!)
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
            const float dg = convert_float(g_sc[g * 32]);
            const float du = convert_float(u_sc[g * 32]);
            int8 sgi = (int8)(0), sui = (int8)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int c = 0; c < 4; ++c) {
                const uint4 qg = g_qs[(g * 4 + c) * 32];
                const uint4 qu = u_qs[(g * 4 + c) * 32];
                const uint kb0 = (uint)(g * 8 + c * 2) * 16u + (uint)sgl;
                const uint kb1 = kb0 + 16u;
                const short8 a0 = (short8)(
                    X_q8s[(ulong)t0*1024UL+kb0],
                    (rem>1)?X_q8s[(ulong)t1*1024UL+kb0]:(short)0, (rem>2)?X_q8s[(ulong)t2*1024UL+kb0]:(short)0,
                    (rem>3)?X_q8s[(ulong)t3*1024UL+kb0]:(short)0, (rem>4)?X_q8s[(ulong)t4*1024UL+kb0]:(short)0,
                    (rem>5)?X_q8s[(ulong)t5*1024UL+kb0]:(short)0, (rem>6)?X_q8s[(ulong)t6*1024UL+kb0]:(short)0,
                    (rem>7)?X_q8s[(ulong)t7*1024UL+kb0]:(short)0);
                const short8 a1 = (short8)(
                    X_q8s[(ulong)t0*1024UL+kb1],
                    (rem>1)?X_q8s[(ulong)t1*1024UL+kb1]:(short)0, (rem>2)?X_q8s[(ulong)t2*1024UL+kb1]:(short)0,
                    (rem>3)?X_q8s[(ulong)t3*1024UL+kb1]:(short)0, (rem>4)?X_q8s[(ulong)t4*1024UL+kb1]:(short)0,
                    (rem>5)?X_q8s[(ulong)t5*1024UL+kb1]:(short)0, (rem>6)?X_q8s[(ulong)t6*1024UL+kb1]:(short)0,
                    (rem>7)?X_q8s[(ulong)t7*1024UL+kb1]:(short)0);
                const int8 bg0 = (int8)(
                    as_int(s_lut[qg.x & 0xFFu]), as_int(s_lut[(qg.x >> 8) & 0xFFu]),
                    as_int(s_lut[(qg.x >> 16) & 0xFFu]), as_int(s_lut[(qg.x >> 24) & 0xFFu]),
                    as_int(s_lut[qg.y & 0xFFu]), as_int(s_lut[(qg.y >> 8) & 0xFFu]),
                    as_int(s_lut[(qg.y >> 16) & 0xFFu]), as_int(s_lut[(qg.y >> 24) & 0xFFu]));
                sgi = intel_sub_group_i8_i8_matrix_mad_k32(a0, bg0, sgi);
                const int8 bg1 = (int8)(
                    as_int(s_lut[qg.z & 0xFFu]), as_int(s_lut[(qg.z >> 8) & 0xFFu]),
                    as_int(s_lut[(qg.z >> 16) & 0xFFu]), as_int(s_lut[(qg.z >> 24) & 0xFFu]),
                    as_int(s_lut[qg.w & 0xFFu]), as_int(s_lut[(qg.w >> 8) & 0xFFu]),
                    as_int(s_lut[(qg.w >> 16) & 0xFFu]), as_int(s_lut[(qg.w >> 24) & 0xFFu]));
                sgi = intel_sub_group_i8_i8_matrix_mad_k32(a1, bg1, sgi);
                const int8 bu0 = (int8)(
                    as_int(s_lut[qu.x & 0xFFu]), as_int(s_lut[(qu.x >> 8) & 0xFFu]),
                    as_int(s_lut[(qu.x >> 16) & 0xFFu]), as_int(s_lut[(qu.x >> 24) & 0xFFu]),
                    as_int(s_lut[qu.y & 0xFFu]), as_int(s_lut[(qu.y >> 8) & 0xFFu]),
                    as_int(s_lut[(qu.y >> 16) & 0xFFu]), as_int(s_lut[(qu.y >> 24) & 0xFFu]));
                sui = intel_sub_group_i8_i8_matrix_mad_k32(a0, bu0, sui);
                const int8 bu1 = (int8)(
                    as_int(s_lut[qu.z & 0xFFu]), as_int(s_lut[(qu.z >> 8) & 0xFFu]),
                    as_int(s_lut[(qu.z >> 16) & 0xFFu]), as_int(s_lut[(qu.z >> 24) & 0xFFu]),
                    as_int(s_lut[qu.w & 0xFFu]), as_int(s_lut[(qu.w >> 8) & 0xFFu]),
                    as_int(s_lut[(qu.w >> 16) & 0xFFu]), as_int(s_lut[(qu.w >> 24) & 0xFFu]));
                sui = intel_sub_group_i8_i8_matrix_mad_k32(a1, bu1, sui);
            }
            { const float xs=X_sc256[(ulong)t0*8UL+(ulong)g]*vp_scale; vg.s0+=dg*xs*(float)sgi.s0; vu.s0+=du*xs*(float)sui.s0; }
            if (rem>1){ const float xs=X_sc256[(ulong)t1*8UL+(ulong)g]*vp_scale; vg.s1+=dg*xs*(float)sgi.s1; vu.s1+=du*xs*(float)sui.s1; }
            if (rem>2){ const float xs=X_sc256[(ulong)t2*8UL+(ulong)g]*vp_scale; vg.s2+=dg*xs*(float)sgi.s2; vu.s2+=du*xs*(float)sui.s2; }
            if (rem>3){ const float xs=X_sc256[(ulong)t3*8UL+(ulong)g]*vp_scale; vg.s3+=dg*xs*(float)sgi.s3; vu.s3+=du*xs*(float)sui.s3; }
            if (rem>4){ const float xs=X_sc256[(ulong)t4*8UL+(ulong)g]*vp_scale; vg.s4+=dg*xs*(float)sgi.s4; vu.s4+=du*xs*(float)sui.s4; }
            if (rem>5){ const float xs=X_sc256[(ulong)t5*8UL+(ulong)g]*vp_scale; vg.s5+=dg*xs*(float)sgi.s5; vu.s5+=du*xs*(float)sui.s5; }
            if (rem>6){ const float xs=X_sc256[(ulong)t6*8UL+(ulong)g]*vp_scale; vg.s6+=dg*xs*(float)sgi.s6; vu.s6+=du*xs*(float)sui.s6; }
            if (rem>7){ const float xs=X_sc256[(ulong)t7*8UL+(ulong)g]*vp_scale; vg.s7+=dg*xs*(float)sgi.s7; vu.s7+=du*xs*(float)sui.s7; }
        }
        H_mid[(ulong)(p0+bk+0)*512UL+(ulong)row] = xe2_silu(vg.s0) * vu.s0;
        if (rem>1) H_mid[(ulong)(p0+bk+1)*512UL+(ulong)row] = xe2_silu(vg.s1) * vu.s1;
        if (rem>2) H_mid[(ulong)(p0+bk+2)*512UL+(ulong)row] = xe2_silu(vg.s2) * vu.s2;
        if (rem>3) H_mid[(ulong)(p0+bk+3)*512UL+(ulong)row] = xe2_silu(vg.s3) * vu.s3;
        if (rem>4) H_mid[(ulong)(p0+bk+4)*512UL+(ulong)row] = xe2_silu(vg.s4) * vu.s4;
        if (rem>5) H_mid[(ulong)(p0+bk+5)*512UL+(ulong)row] = xe2_silu(vg.s5) * vu.s5;
        if (rem>6) H_mid[(ulong)(p0+bk+6)*512UL+(ulong)row] = xe2_silu(vg.s6) * vu.s6;
        if (rem>7) H_mid[(ulong)(p0+bk+7)*512UL+(ulong)row] = xe2_silu(vg.s7) * vu.s7;
    }
}

// ============================================================================
// 3e. PF-4: MoE GU 4A-SLM256 4-Tier Prefill Kernel (mod_256grf ONLY!)
//     pcnt == 1    -> Vector DP4A (1 pass)
//     pcnt == 2..4 -> M=4 XMX DPAS (1 pass)
//     pcnt == 5..8 -> M=8 XMX DPAS (1 pass)
//     pcnt >= 9    -> bk += 16 Dual-M=8 XMX DPAS (reuses unpacked 4A weights + SLM
//                     lookups across 16 pairs/pass -> 2x fewer 540 KiB reads on hot experts!)
//     Groups: (8, min(N*8, 256), 1), Local: (64, 1, 1) [1 KiB SLM, ~128 GRFs, 0 B spill]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_moe_gu_4a_slm_prefill_m16(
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

    __local uint s_lut[256]; // 1024 B SLM
    {
        const uint lid = (uint)get_local_id(0);
        for (uint i = lid; i < 256u; i += 64u) s_lut[i] = xe2_unpack_4a_swar(i);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int sg     = (int)get_sub_group_id();
    const int sgl    = (int)get_sub_group_local_id();
    const int blk    = (int)get_group_id(0) * 2 + (sg >> 1);
    const int lane32 = ((sg & 1) << 4) | sgl;
    const int row    = blk * 32 + lane32;

    const int eid  = uniq_exp_id[u_idx];
    const int p0   = uniq_pair_off[u_idx];
    const int pcnt = uniq_pair_cnt[u_idx];

    const __global uchar * base = W_gu + (ulong)eid * 540672UL;
    const __global uint4 * g_qs = (const __global uint4 *)base + ((ulong)(blk * 2 + 0) * 32UL) * 32UL + (ulong)lane32;
    const __global uint4 * u_qs = (const __global uint4 *)base + ((ulong)(blk * 2 + 1) * 32UL) * 32UL + (ulong)lane32;
    const __global half  * g_sc = (const __global half  *)(base + 524288UL) + (ulong)(blk * 2 + 0) * 256UL + (ulong)lane32;
    const __global half  * u_sc = (const __global half  *)(base + 524288UL) + (ulong)(blk * 2 + 1) * 256UL + (ulong)lane32;

    // Tier 1: pcnt == 1 -> Vector DP4A
    if (pcnt == 1) {
        const int tok0 = pair_tok[p0];
        const __global uint4 * xt0 = X_q8 + (ulong)tok0 * 128UL;
        const __global float * xs0 = X_sc256 + (ulong)tok0 * 8UL;
        float vg = 0.0f, vu = 0.0f;
        __attribute__((opencl_unroll_hint(1)))
        for (int g = 0; g < 8; ++g) {
            const float dg = convert_float(g_sc[g * 32]);
            const float du = convert_float(u_sc[g * 32]);
            int sgi = 0, sui = 0;
            __attribute__((opencl_unroll_hint(1)))
            for (int c = 0; c < 4; ++c) {
                const uint4 qg = g_qs[(g * 4 + c) * 32];
                const uint4 qu = u_qs[(g * 4 + c) * 32];
                const __global uint4 * xc = xt0 + g * 16 + c * 4;
                #define XE2_GU_PF_P1(QG, QU, XV) \
                    sgi = dot_acc_sat_4x8packed_ss_int(s_lut[(QG) & 0xFFu],         (XV).x, sgi); \
                    sgi = dot_acc_sat_4x8packed_ss_int(s_lut[((QG) >> 8) & 0xFFu],  (XV).y, sgi); \
                    sgi = dot_acc_sat_4x8packed_ss_int(s_lut[((QG) >> 16) & 0xFFu], (XV).z, sgi); \
                    sgi = dot_acc_sat_4x8packed_ss_int(s_lut[((QG) >> 24) & 0xFFu], (XV).w, sgi); \
                    sui = dot_acc_sat_4x8packed_ss_int(s_lut[(QU) & 0xFFu],         (XV).x, sui); \
                    sui = dot_acc_sat_4x8packed_ss_int(s_lut[((QU) >> 8) & 0xFFu],  (XV).y, sui); \
                    sui = dot_acc_sat_4x8packed_ss_int(s_lut[((QU) >> 16) & 0xFFu], (XV).z, sui); \
                    sui = dot_acc_sat_4x8packed_ss_int(s_lut[((QU) >> 24) & 0xFFu], (XV).w, sui);
                { const uint4 x = xc[0]; XE2_GU_PF_P1(qg.x, qu.x, x); }
                { const uint4 x = xc[1]; XE2_GU_PF_P1(qg.y, qu.y, x); }
                { const uint4 x = xc[2]; XE2_GU_PF_P1(qg.z, qu.z, x); }
                { const uint4 x = xc[3]; XE2_GU_PF_P1(qg.w, qu.w, x); }
                #undef XE2_GU_PF_P1
            }
            const float xs = xs0[g] * vp_scale;
            vg += dg * xs * (float)sgi;
            vu += du * xs * (float)sui;
        }
        H_mid[(ulong)p0 * 512UL + (ulong)row] = xe2_silu(vg) * vu;
        return;
    }

    const __global short * X_q8s = (const __global short *)X_q8;

    // Tier 2: pcnt == 2..4 -> single-pass M=4 XMX DPAS
    if (pcnt <= 4) {
        const int t0 = pair_tok[p0 + 0];
        const int t1 = pair_tok[p0 + 1];
        const int t2 = (pcnt > 2) ? pair_tok[p0 + 2] : t0;
        const int t3 = (pcnt > 3) ? pair_tok[p0 + 3] : t0;
        float4 vg = (float4)(0.0f), vu = (float4)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int g = 0; g < 8; ++g) {
            const float dg = convert_float(g_sc[g * 32]);
            const float du = convert_float(u_sc[g * 32]);
            int4 sgi = (int4)(0), sui = (int4)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int c = 0; c < 4; ++c) {
                const uint4 qg = g_qs[(g * 4 + c) * 32];
                const uint4 qu = u_qs[(g * 4 + c) * 32];
                const uint kb0 = (uint)(g * 8 + c * 2) * 16u + (uint)sgl;
                const uint kb1 = kb0 + 16u;
                const short4 a0 = (short4)(
                    X_q8s[(ulong)t0 * 1024UL + kb0], X_q8s[(ulong)t1 * 1024UL + kb0],
                    (pcnt > 2) ? X_q8s[(ulong)t2 * 1024UL + kb0] : (short)0,
                    (pcnt > 3) ? X_q8s[(ulong)t3 * 1024UL + kb0] : (short)0);
                const short4 a1 = (short4)(
                    X_q8s[(ulong)t0 * 1024UL + kb1], X_q8s[(ulong)t1 * 1024UL + kb1],
                    (pcnt > 2) ? X_q8s[(ulong)t2 * 1024UL + kb1] : (short)0,
                    (pcnt > 3) ? X_q8s[(ulong)t3 * 1024UL + kb1] : (short)0);
                const int8 bg0 = (int8)(
                    as_int(s_lut[qg.x & 0xFFu]), as_int(s_lut[(qg.x >> 8) & 0xFFu]),
                    as_int(s_lut[(qg.x >> 16) & 0xFFu]), as_int(s_lut[(qg.x >> 24) & 0xFFu]),
                    as_int(s_lut[qg.y & 0xFFu]), as_int(s_lut[(qg.y >> 8) & 0xFFu]),
                    as_int(s_lut[(qg.y >> 16) & 0xFFu]), as_int(s_lut[(qg.y >> 24) & 0xFFu]));
                sgi = intel_sub_group_i8_i8_matrix_mad_k32(a0, bg0, sgi);
                const int8 bg1 = (int8)(
                    as_int(s_lut[qg.z & 0xFFu]), as_int(s_lut[(qg.z >> 8) & 0xFFu]),
                    as_int(s_lut[(qg.z >> 16) & 0xFFu]), as_int(s_lut[(qg.z >> 24) & 0xFFu]),
                    as_int(s_lut[qg.w & 0xFFu]), as_int(s_lut[(qg.w >> 8) & 0xFFu]),
                    as_int(s_lut[(qg.w >> 16) & 0xFFu]), as_int(s_lut[(qg.w >> 24) & 0xFFu]));
                sgi = intel_sub_group_i8_i8_matrix_mad_k32(a1, bg1, sgi);
                const int8 bu0 = (int8)(
                    as_int(s_lut[qu.x & 0xFFu]), as_int(s_lut[(qu.x >> 8) & 0xFFu]),
                    as_int(s_lut[(qu.x >> 16) & 0xFFu]), as_int(s_lut[(qu.x >> 24) & 0xFFu]),
                    as_int(s_lut[qu.y & 0xFFu]), as_int(s_lut[(qu.y >> 8) & 0xFFu]),
                    as_int(s_lut[(qu.y >> 16) & 0xFFu]), as_int(s_lut[(qu.y >> 24) & 0xFFu]));
                sui = intel_sub_group_i8_i8_matrix_mad_k32(a0, bu0, sui);
                const int8 bu1 = (int8)(
                    as_int(s_lut[qu.z & 0xFFu]), as_int(s_lut[(qu.z >> 8) & 0xFFu]),
                    as_int(s_lut[(qu.z >> 16) & 0xFFu]), as_int(s_lut[(qu.z >> 24) & 0xFFu]),
                    as_int(s_lut[qu.w & 0xFFu]), as_int(s_lut[(qu.w >> 8) & 0xFFu]),
                    as_int(s_lut[(qu.w >> 16) & 0xFFu]), as_int(s_lut[(qu.w >> 24) & 0xFFu]));
                sui = intel_sub_group_i8_i8_matrix_mad_k32(a1, bu1, sui);
            }
            { const float xs = X_sc256[(ulong)t0 * 8UL + (ulong)g] * vp_scale; vg.s0 += dg * xs * (float)sgi.s0; vu.s0 += du * xs * (float)sui.s0; }
            { const float xs = X_sc256[(ulong)t1 * 8UL + (ulong)g] * vp_scale; vg.s1 += dg * xs * (float)sgi.s1; vu.s1 += du * xs * (float)sui.s1; }
            if (pcnt > 2) { const float xs = X_sc256[(ulong)t2 * 8UL + (ulong)g] * vp_scale; vg.s2 += dg * xs * (float)sgi.s2; vu.s2 += du * xs * (float)sui.s2; }
            if (pcnt > 3) { const float xs = X_sc256[(ulong)t3 * 8UL + (ulong)g] * vp_scale; vg.s3 += dg * xs * (float)sgi.s3; vu.s3 += du * xs * (float)sui.s3; }
        }
        H_mid[(ulong)(p0 + 0) * 512UL + (ulong)row] = xe2_silu(vg.s0) * vu.s0;
        H_mid[(ulong)(p0 + 1) * 512UL + (ulong)row] = xe2_silu(vg.s1) * vu.s1;
        if (pcnt > 2) H_mid[(ulong)(p0 + 2) * 512UL + (ulong)row] = xe2_silu(vg.s2) * vu.s2;
        if (pcnt > 3) H_mid[(ulong)(p0 + 3) * 512UL + (ulong)row] = xe2_silu(vg.s3) * vu.s3;
        return;
    }

    // Tier 3: pcnt == 5..8 -> single-pass M=8 XMX DPAS
    if (pcnt <= 8) {
        const int t0 = pair_tok[p0 + 0], t1 = pair_tok[p0 + 1], t2 = pair_tok[p0 + 2], t3 = pair_tok[p0 + 3];
        const int t4 = pair_tok[p0 + 4];
        const int t5 = (pcnt > 5) ? pair_tok[p0 + 5] : t0;
        const int t6 = (pcnt > 6) ? pair_tok[p0 + 6] : t0;
        const int t7 = (pcnt > 7) ? pair_tok[p0 + 7] : t0;
        float8 vg = (float8)(0.0f), vu = (float8)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int g = 0; g < 8; ++g) {
            const float dg = convert_float(g_sc[g * 32]);
            const float du = convert_float(u_sc[g * 32]);
            int8 sgi = (int8)(0), sui = (int8)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int c = 0; c < 4; ++c) {
                const uint4 qg = g_qs[(g * 4 + c) * 32];
                const uint4 qu = u_qs[(g * 4 + c) * 32];
                const uint kb0 = (uint)(g * 8 + c * 2) * 16u + (uint)sgl;
                const uint kb1 = kb0 + 16u;
                const short8 a0 = (short8)(
                    X_q8s[(ulong)t0*1024UL+kb0], X_q8s[(ulong)t1*1024UL+kb0],
                    X_q8s[(ulong)t2*1024UL+kb0], X_q8s[(ulong)t3*1024UL+kb0],
                    X_q8s[(ulong)t4*1024UL+kb0],
                    (pcnt>5)?X_q8s[(ulong)t5*1024UL+kb0]:(short)0,
                    (pcnt>6)?X_q8s[(ulong)t6*1024UL+kb0]:(short)0,
                    (pcnt>7)?X_q8s[(ulong)t7*1024UL+kb0]:(short)0);
                const short8 a1 = (short8)(
                    X_q8s[(ulong)t0*1024UL+kb1], X_q8s[(ulong)t1*1024UL+kb1],
                    X_q8s[(ulong)t2*1024UL+kb1], X_q8s[(ulong)t3*1024UL+kb1],
                    X_q8s[(ulong)t4*1024UL+kb1],
                    (pcnt>5)?X_q8s[(ulong)t5*1024UL+kb1]:(short)0,
                    (pcnt>6)?X_q8s[(ulong)t6*1024UL+kb1]:(short)0,
                    (pcnt>7)?X_q8s[(ulong)t7*1024UL+kb1]:(short)0);
                const int8 bg0 = (int8)(
                    as_int(s_lut[qg.x & 0xFFu]), as_int(s_lut[(qg.x >> 8) & 0xFFu]),
                    as_int(s_lut[(qg.x >> 16) & 0xFFu]), as_int(s_lut[(qg.x >> 24) & 0xFFu]),
                    as_int(s_lut[qg.y & 0xFFu]), as_int(s_lut[(qg.y >> 8) & 0xFFu]),
                    as_int(s_lut[(qg.y >> 16) & 0xFFu]), as_int(s_lut[(qg.y >> 24) & 0xFFu]));
                sgi = intel_sub_group_i8_i8_matrix_mad_k32(a0, bg0, sgi);
                const int8 bg1 = (int8)(
                    as_int(s_lut[qg.z & 0xFFu]), as_int(s_lut[(qg.z >> 8) & 0xFFu]),
                    as_int(s_lut[(qg.z >> 16) & 0xFFu]), as_int(s_lut[(qg.z >> 24) & 0xFFu]),
                    as_int(s_lut[qg.w & 0xFFu]), as_int(s_lut[(qg.w >> 8) & 0xFFu]),
                    as_int(s_lut[(qg.w >> 16) & 0xFFu]), as_int(s_lut[(qg.w >> 24) & 0xFFu]));
                sgi = intel_sub_group_i8_i8_matrix_mad_k32(a1, bg1, sgi);
                const int8 bu0 = (int8)(
                    as_int(s_lut[qu.x & 0xFFu]), as_int(s_lut[(qu.x >> 8) & 0xFFu]),
                    as_int(s_lut[(qu.x >> 16) & 0xFFu]), as_int(s_lut[(qu.x >> 24) & 0xFFu]),
                    as_int(s_lut[qu.y & 0xFFu]), as_int(s_lut[(qu.y >> 8) & 0xFFu]),
                    as_int(s_lut[(qu.y >> 16) & 0xFFu]), as_int(s_lut[(qu.y >> 24) & 0xFFu]));
                sui = intel_sub_group_i8_i8_matrix_mad_k32(a0, bu0, sui);
                const int8 bu1 = (int8)(
                    as_int(s_lut[qu.z & 0xFFu]), as_int(s_lut[(qu.z >> 8) & 0xFFu]),
                    as_int(s_lut[(qu.z >> 16) & 0xFFu]), as_int(s_lut[(qu.z >> 24) & 0xFFu]),
                    as_int(s_lut[qu.w & 0xFFu]), as_int(s_lut[(qu.w >> 8) & 0xFFu]),
                    as_int(s_lut[(qu.w >> 16) & 0xFFu]), as_int(s_lut[(qu.w >> 24) & 0xFFu]));
                sui = intel_sub_group_i8_i8_matrix_mad_k32(a1, bu1, sui);
            }
            { const float xs=X_sc256[(ulong)t0*8UL+(ulong)g]*vp_scale; vg.s0+=dg*xs*(float)sgi.s0; vu.s0+=du*xs*(float)sui.s0; }
            { const float xs=X_sc256[(ulong)t1*8UL+(ulong)g]*vp_scale; vg.s1+=dg*xs*(float)sgi.s1; vu.s1+=du*xs*(float)sui.s1; }
            { const float xs=X_sc256[(ulong)t2*8UL+(ulong)g]*vp_scale; vg.s2+=dg*xs*(float)sgi.s2; vu.s2+=du*xs*(float)sui.s2; }
            { const float xs=X_sc256[(ulong)t3*8UL+(ulong)g]*vp_scale; vg.s3+=dg*xs*(float)sgi.s3; vu.s3+=du*xs*(float)sui.s3; }
            { const float xs=X_sc256[(ulong)t4*8UL+(ulong)g]*vp_scale; vg.s4+=dg*xs*(float)sgi.s4; vu.s4+=du*xs*(float)sui.s4; }
            if (pcnt>5){ const float xs=X_sc256[(ulong)t5*8UL+(ulong)g]*vp_scale; vg.s5+=dg*xs*(float)sgi.s5; vu.s5+=du*xs*(float)sui.s5; }
            if (pcnt>6){ const float xs=X_sc256[(ulong)t6*8UL+(ulong)g]*vp_scale; vg.s6+=dg*xs*(float)sgi.s6; vu.s6+=du*xs*(float)sui.s6; }
            if (pcnt>7){ const float xs=X_sc256[(ulong)t7*8UL+(ulong)g]*vp_scale; vg.s7+=dg*xs*(float)sgi.s7; vu.s7+=du*xs*(float)sui.s7; }
        }
        H_mid[(ulong)(p0+0)*512UL+(ulong)row] = xe2_silu(vg.s0) * vu.s0;
        H_mid[(ulong)(p0+1)*512UL+(ulong)row] = xe2_silu(vg.s1) * vu.s1;
        H_mid[(ulong)(p0+2)*512UL+(ulong)row] = xe2_silu(vg.s2) * vu.s2;
        H_mid[(ulong)(p0+3)*512UL+(ulong)row] = xe2_silu(vg.s3) * vu.s3;
        H_mid[(ulong)(p0+4)*512UL+(ulong)row] = xe2_silu(vg.s4) * vu.s4;
        if (pcnt>5) H_mid[(ulong)(p0+5)*512UL+(ulong)row] = xe2_silu(vg.s5) * vu.s5;
        if (pcnt>6) H_mid[(ulong)(p0+6)*512UL+(ulong)row] = xe2_silu(vg.s6) * vu.s6;
        if (pcnt>7) H_mid[(ulong)(p0+7)*512UL+(ulong)row] = xe2_silu(vg.s7) * vu.s7;
        return;
    }

    // Tier 4: pcnt >= 9 -> bk += 16 Dual-M=8 XMX DPAS (2x weight & SLM lookup reuse on hot experts!)
    for (int bk = 0; bk < pcnt; bk += 16) {
        const int rem = pcnt - bk;
        const int t0  = pair_tok[p0 + bk +  0];
        const int t1  = (rem >  1) ? pair_tok[p0 + bk +  1] : t0;
        const int t2  = (rem >  2) ? pair_tok[p0 + bk +  2] : t0;
        const int t3  = (rem >  3) ? pair_tok[p0 + bk +  3] : t0;
        const int t4  = (rem >  4) ? pair_tok[p0 + bk +  4] : t0;
        const int t5  = (rem >  5) ? pair_tok[p0 + bk +  5] : t0;
        const int t6  = (rem >  6) ? pair_tok[p0 + bk +  6] : t0;
        const int t7  = (rem >  7) ? pair_tok[p0 + bk +  7] : t0;
        const int t8  = (rem >  8) ? pair_tok[p0 + bk +  8] : t0;
        const int t9  = (rem >  9) ? pair_tok[p0 + bk +  9] : t0;
        const int t10 = (rem > 10) ? pair_tok[p0 + bk + 10] : t0;
        const int t11 = (rem > 11) ? pair_tok[p0 + bk + 11] : t0;
        const int t12 = (rem > 12) ? pair_tok[p0 + bk + 12] : t0;
        const int t13 = (rem > 13) ? pair_tok[p0 + bk + 13] : t0;
        const int t14 = (rem > 14) ? pair_tok[p0 + bk + 14] : t0;
        const int t15 = (rem > 15) ? pair_tok[p0 + bk + 15] : t0;

        float8 vg0 = (float8)(0.0f), vu0 = (float8)(0.0f);
        float8 vg1 = (float8)(0.0f), vu1 = (float8)(0.0f);

        __attribute__((opencl_unroll_hint(1)))
        for (int g = 0; g < 8; ++g) {
            const float dg = convert_float(g_sc[g * 32]);
            const float du = convert_float(u_sc[g * 32]);
            int8 sgi0 = (int8)(0), sui0 = (int8)(0);
            int8 sgi1 = (int8)(0), sui1 = (int8)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int c = 0; c < 4; ++c) {
                const uint4 qg = g_qs[(g * 4 + c) * 32];
                const uint4 qu = u_qs[(g * 4 + c) * 32];
                const uint kb0 = (uint)(g * 8 + c * 2) * 16u + (uint)sgl;
                const uint kb1 = kb0 + 16u;

                // First half (k = 0..31 of chunk c): load a_lo & a_hi once, apply to both bg0 and bu0
                {
                    const short8 a_lo = (short8)(
                        X_q8s[(ulong)t0*1024UL+kb0],
                        (rem>1)?X_q8s[(ulong)t1*1024UL+kb0]:(short)0,
                        (rem>2)?X_q8s[(ulong)t2*1024UL+kb0]:(short)0,
                        (rem>3)?X_q8s[(ulong)t3*1024UL+kb0]:(short)0,
                        (rem>4)?X_q8s[(ulong)t4*1024UL+kb0]:(short)0,
                        (rem>5)?X_q8s[(ulong)t5*1024UL+kb0]:(short)0,
                        (rem>6)?X_q8s[(ulong)t6*1024UL+kb0]:(short)0,
                        (rem>7)?X_q8s[(ulong)t7*1024UL+kb0]:(short)0);
                    const short8 a_hi = (short8)(
                        (rem> 8)?X_q8s[(ulong)t8 *1024UL+kb0]:(short)0,
                        (rem> 9)?X_q8s[(ulong)t9 *1024UL+kb0]:(short)0,
                        (rem>10)?X_q8s[(ulong)t10*1024UL+kb0]:(short)0,
                        (rem>11)?X_q8s[(ulong)t11*1024UL+kb0]:(short)0,
                        (rem>12)?X_q8s[(ulong)t12*1024UL+kb0]:(short)0,
                        (rem>13)?X_q8s[(ulong)t13*1024UL+kb0]:(short)0,
                        (rem>14)?X_q8s[(ulong)t14*1024UL+kb0]:(short)0,
                        (rem>15)?X_q8s[(ulong)t15*1024UL+kb0]:(short)0);
                    const int8 bg0 = (int8)(
                        as_int(s_lut[qg.x & 0xFFu]), as_int(s_lut[(qg.x >> 8) & 0xFFu]),
                        as_int(s_lut[(qg.x >> 16) & 0xFFu]), as_int(s_lut[(qg.x >> 24) & 0xFFu]),
                        as_int(s_lut[qg.y & 0xFFu]), as_int(s_lut[(qg.y >> 8) & 0xFFu]),
                        as_int(s_lut[(qg.y >> 16) & 0xFFu]), as_int(s_lut[(qg.y >> 24) & 0xFFu]));
                    sgi0 = intel_sub_group_i8_i8_matrix_mad_k32(a_lo, bg0, sgi0);
                    sgi1 = intel_sub_group_i8_i8_matrix_mad_k32(a_hi, bg0, sgi1);
                    const int8 bu0 = (int8)(
                        as_int(s_lut[qu.x & 0xFFu]), as_int(s_lut[(qu.x >> 8) & 0xFFu]),
                        as_int(s_lut[(qu.x >> 16) & 0xFFu]), as_int(s_lut[(qu.x >> 24) & 0xFFu]),
                        as_int(s_lut[qu.y & 0xFFu]), as_int(s_lut[(qu.y >> 8) & 0xFFu]),
                        as_int(s_lut[(qu.y >> 16) & 0xFFu]), as_int(s_lut[(qu.y >> 24) & 0xFFu]));
                    sui0 = intel_sub_group_i8_i8_matrix_mad_k32(a_lo, bu0, sui0);
                    sui1 = intel_sub_group_i8_i8_matrix_mad_k32(a_hi, bu0, sui1);
                }
                // Second half (k = 32..63 of chunk c)
                {
                    const short8 a_lo = (short8)(
                        X_q8s[(ulong)t0*1024UL+kb1],
                        (rem>1)?X_q8s[(ulong)t1*1024UL+kb1]:(short)0,
                        (rem>2)?X_q8s[(ulong)t2*1024UL+kb1]:(short)0,
                        (rem>3)?X_q8s[(ulong)t3*1024UL+kb1]:(short)0,
                        (rem>4)?X_q8s[(ulong)t4*1024UL+kb1]:(short)0,
                        (rem>5)?X_q8s[(ulong)t5*1024UL+kb1]:(short)0,
                        (rem>6)?X_q8s[(ulong)t6*1024UL+kb1]:(short)0,
                        (rem>7)?X_q8s[(ulong)t7*1024UL+kb1]:(short)0);
                    const short8 a_hi = (short8)(
                        (rem> 8)?X_q8s[(ulong)t8 *1024UL+kb1]:(short)0,
                        (rem> 9)?X_q8s[(ulong)t9 *1024UL+kb1]:(short)0,
                        (rem>10)?X_q8s[(ulong)t10*1024UL+kb1]:(short)0,
                        (rem>11)?X_q8s[(ulong)t11*1024UL+kb1]:(short)0,
                        (rem>12)?X_q8s[(ulong)t12*1024UL+kb1]:(short)0,
                        (rem>13)?X_q8s[(ulong)t13*1024UL+kb1]:(short)0,
                        (rem>14)?X_q8s[(ulong)t14*1024UL+kb1]:(short)0,
                        (rem>15)?X_q8s[(ulong)t15*1024UL+kb1]:(short)0);
                    const int8 bg1 = (int8)(
                        as_int(s_lut[qg.z & 0xFFu]), as_int(s_lut[(qg.z >> 8) & 0xFFu]),
                        as_int(s_lut[(qg.z >> 16) & 0xFFu]), as_int(s_lut[(qg.z >> 24) & 0xFFu]),
                        as_int(s_lut[qg.w & 0xFFu]), as_int(s_lut[(qg.w >> 8) & 0xFFu]),
                        as_int(s_lut[(qg.w >> 16) & 0xFFu]), as_int(s_lut[(qg.w >> 24) & 0xFFu]));
                    sgi0 = intel_sub_group_i8_i8_matrix_mad_k32(a_lo, bg1, sgi0);
                    sgi1 = intel_sub_group_i8_i8_matrix_mad_k32(a_hi, bg1, sgi1);
                    const int8 bu1 = (int8)(
                        as_int(s_lut[qu.z & 0xFFu]), as_int(s_lut[(qu.z >> 8) & 0xFFu]),
                        as_int(s_lut[(qu.z >> 16) & 0xFFu]), as_int(s_lut[(qu.z >> 24) & 0xFFu]),
                        as_int(s_lut[qu.w & 0xFFu]), as_int(s_lut[(qu.w >> 8) & 0xFFu]),
                        as_int(s_lut[(qu.w >> 16) & 0xFFu]), as_int(s_lut[(qu.w >> 24) & 0xFFu]));
                    sui0 = intel_sub_group_i8_i8_matrix_mad_k32(a_lo, bu1, sui0);
                    sui1 = intel_sub_group_i8_i8_matrix_mad_k32(a_hi, bu1, sui1);
                }
            }
            { const float xs=X_sc256[(ulong)t0*8UL+(ulong)g]*vp_scale; vg0.s0+=dg*xs*(float)sgi0.s0; vu0.s0+=du*xs*(float)sui0.s0; }
            if (rem> 1){ const float xs=X_sc256[(ulong)t1 *8UL+(ulong)g]*vp_scale; vg0.s1+=dg*xs*(float)sgi0.s1; vu0.s1+=du*xs*(float)sui0.s1; }
            if (rem> 2){ const float xs=X_sc256[(ulong)t2 *8UL+(ulong)g]*vp_scale; vg0.s2+=dg*xs*(float)sgi0.s2; vu0.s2+=du*xs*(float)sui0.s2; }
            if (rem> 3){ const float xs=X_sc256[(ulong)t3 *8UL+(ulong)g]*vp_scale; vg0.s3+=dg*xs*(float)sgi0.s3; vu0.s3+=du*xs*(float)sui0.s3; }
            if (rem> 4){ const float xs=X_sc256[(ulong)t4 *8UL+(ulong)g]*vp_scale; vg0.s4+=dg*xs*(float)sgi0.s4; vu0.s4+=du*xs*(float)sui0.s4; }
            if (rem> 5){ const float xs=X_sc256[(ulong)t5 *8UL+(ulong)g]*vp_scale; vg0.s5+=dg*xs*(float)sgi0.s5; vu0.s5+=du*xs*(float)sui0.s5; }
            if (rem> 6){ const float xs=X_sc256[(ulong)t6 *8UL+(ulong)g]*vp_scale; vg0.s6+=dg*xs*(float)sgi0.s6; vu0.s6+=du*xs*(float)sui0.s6; }
            if (rem> 7){ const float xs=X_sc256[(ulong)t7 *8UL+(ulong)g]*vp_scale; vg0.s7+=dg*xs*(float)sgi0.s7; vu0.s7+=du*xs*(float)sui0.s7; }
            if (rem> 8){ const float xs=X_sc256[(ulong)t8 *8UL+(ulong)g]*vp_scale; vg1.s0+=dg*xs*(float)sgi1.s0; vu1.s0+=du*xs*(float)sui1.s0; }
            if (rem> 9){ const float xs=X_sc256[(ulong)t9 *8UL+(ulong)g]*vp_scale; vg1.s1+=dg*xs*(float)sgi1.s1; vu1.s1+=du*xs*(float)sui1.s1; }
            if (rem>10){ const float xs=X_sc256[(ulong)t10*8UL+(ulong)g]*vp_scale; vg1.s2+=dg*xs*(float)sgi1.s2; vu1.s2+=du*xs*(float)sui1.s2; }
            if (rem>11){ const float xs=X_sc256[(ulong)t11*8UL+(ulong)g]*vp_scale; vg1.s3+=dg*xs*(float)sgi1.s3; vu1.s3+=du*xs*(float)sui1.s3; }
            if (rem>12){ const float xs=X_sc256[(ulong)t12*8UL+(ulong)g]*vp_scale; vg1.s4+=dg*xs*(float)sgi1.s4; vu1.s4+=du*xs*(float)sui1.s4; }
            if (rem>13){ const float xs=X_sc256[(ulong)t13*8UL+(ulong)g]*vp_scale; vg1.s5+=dg*xs*(float)sgi1.s5; vu1.s5+=du*xs*(float)sui1.s5; }
            if (rem>14){ const float xs=X_sc256[(ulong)t14*8UL+(ulong)g]*vp_scale; vg1.s6+=dg*xs*(float)sgi1.s6; vu1.s6+=du*xs*(float)sui1.s6; }
            if (rem>15){ const float xs=X_sc256[(ulong)t15*8UL+(ulong)g]*vp_scale; vg1.s7+=dg*xs*(float)sgi1.s7; vu1.s7+=du*xs*(float)sui1.s7; }
        }
        H_mid[(ulong)(p0+bk+ 0)*512UL+(ulong)row] = xe2_silu(vg0.s0) * vu0.s0;
        if (rem> 1) H_mid[(ulong)(p0+bk+ 1)*512UL+(ulong)row] = xe2_silu(vg0.s1) * vu0.s1;
        if (rem> 2) H_mid[(ulong)(p0+bk+ 2)*512UL+(ulong)row] = xe2_silu(vg0.s2) * vu0.s2;
        if (rem> 3) H_mid[(ulong)(p0+bk+ 3)*512UL+(ulong)row] = xe2_silu(vg0.s3) * vu0.s3;
        if (rem> 4) H_mid[(ulong)(p0+bk+ 4)*512UL+(ulong)row] = xe2_silu(vg0.s4) * vu0.s4;
        if (rem> 5) H_mid[(ulong)(p0+bk+ 5)*512UL+(ulong)row] = xe2_silu(vg0.s5) * vu0.s5;
        if (rem> 6) H_mid[(ulong)(p0+bk+ 6)*512UL+(ulong)row] = xe2_silu(vg0.s6) * vu0.s6;
        if (rem> 7) H_mid[(ulong)(p0+bk+ 7)*512UL+(ulong)row] = xe2_silu(vg0.s7) * vu0.s7;
        if (rem> 8) H_mid[(ulong)(p0+bk+ 8)*512UL+(ulong)row] = xe2_silu(vg1.s0) * vu1.s0;
        if (rem> 9) H_mid[(ulong)(p0+bk+ 9)*512UL+(ulong)row] = xe2_silu(vg1.s1) * vu1.s1;
        if (rem>10) H_mid[(ulong)(p0+bk+10)*512UL+(ulong)row] = xe2_silu(vg1.s2) * vu1.s2;
        if (rem>11) H_mid[(ulong)(p0+bk+11)*512UL+(ulong)row] = xe2_silu(vg1.s3) * vu1.s3;
        if (rem>12) H_mid[(ulong)(p0+bk+12)*512UL+(ulong)row] = xe2_silu(vg1.s4) * vu1.s4;
        if (rem>13) H_mid[(ulong)(p0+bk+13)*512UL+(ulong)row] = xe2_silu(vg1.s5) * vu1.s5;
        if (rem>14) H_mid[(ulong)(p0+bk+14)*512UL+(ulong)row] = xe2_silu(vg1.s6) * vu1.s6;
        if (rem>15) H_mid[(ulong)(p0+bk+15)*512UL+(ulong)row] = xe2_silu(vg1.s7) * vu1.s7;
    }
}
#endif // XE2_MOD_256GRF

// ============================================================================
// 4. Micro-Kernel 2: 3-Barrier SIMD32 FWHT-256 + INT8 + 28B Chunk Padder [N*8, 512]
//    Writes H_q8_pad [N*8, 140] int32 (matching quma_xe2_types.h sc.d_hq8p) & H_sc [N*8, 2].
//    scale_mul = XE2_MOE_DN_SCALE (1.042f) variance-preserving factor.
//    Groups: (2, N*8, 1), Local: (256, 1, 1) [2352 B SLM, 0 B spill]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(32)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xe2_moe_mid_fwht_quant_pad(
        const __global float * restrict H_mid,     // [N*8, 512]
        const __global float * restrict signs_mid, // [512]
        __global int         * restrict H_q8_pad,  // [N*8, 140]
        __global float       * restrict H_sc,      // [N*8, 2]
        float scale_mul) {
    const int grp  = (int)get_group_id(0);           // 0..1
    const int pair = (int)get_group_id(1);
    const int tid  = (int)get_local_id(0);           // 0..255
    const int wave = (int)get_sub_group_id();        // 0..7
    const int lane = (int)get_sub_group_local_id();  // 0..31

    __local float s_a[256];
    __local float s_b[256];
    __local float s_wmax[8];
    __local char  s_q[272];

    float v = H_mid[(ulong)pair * 512UL + (ulong)(grp * 256 + tid)] * signs_mid[grp * 256 + tid];
    #pragma unroll
    for (uint h = 1u; h <= 16u; h <<= 1) {
        const float b = intel_sub_group_shuffle_xor(v, h);
        v = ((uint)lane & h) ? (b - v) : (v + b);
    }
    s_a[tid] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    { const float a = s_a[tid], b = s_a[tid ^ 32]; s_b[tid] = (tid & 32) ? (b - a) : (a + b); }
    barrier(CLK_LOCAL_MEM_FENCE);
    { const float a = s_b[tid], b = s_b[tid ^ 64]; s_a[tid] = (tid & 64) ? (b - a) : (a + b); }
    barrier(CLK_LOCAL_MEM_FENCE);
    { const float a = s_a[tid], b = s_a[tid ^ 128]; v = ((tid & 128) ? (b - a) : (a + b)) * 0.0625f; }

    const float am = xe2_sg32_max(fabs(v));
    if (lane == 0) s_wmax[wave] = am;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0) {
        float m = 0.0f;
        for (int w = 0; w < 8; ++w) m = fmax(m, s_wmax[w]);
        s_wmax[0] = m;
        H_sc[(ulong)pair * 2UL + (ulong)grp] = m * (scale_mul / 127.0f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float isc = (s_wmax[0] > 0.0f) ? (127.0f / s_wmax[0]) : 0.0f;
    int qi = convert_int_rte(v * isc);
    qi = (qi < -127) ? -127 : ((qi > 127) ? 127 : qi);
    s_q[tid] = (char)qi;
    if (tid < 16) s_q[256 + tid] = (char)0;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid < 70) {
        const int u = tid / 7;
        const int w = tid % 7;
        const int e = u * 27 + w * 4;
        const uint b0 = (uint)(uchar)s_q[e + 0];
        const uint b1 = (uint)(uchar)s_q[e + 1];
        const uint b2 = (uint)(uchar)s_q[e + 2];
        const uint b3 = (w < 6) ? (uint)(uchar)s_q[e + 3] : 0u;
        H_q8_pad[(ulong)pair * 140UL + (ulong)(grp * 70 + tid)] =
            (int)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
}

// ============================================================================
// 5a. Micro-Kernel 3 (STRICTLY mod_128grf -- NEVER mod_256grf!):
//     Base-5 LUT125 Down (512 B SLM, Raw .qz4 [E][64][2][10][32] uint64 untouched!)
//     Fast path for pcnt <= 2 (DP4A) + XMX DPAS (p >= 3, M=4/8 reading H_q8_pad[140]
//     directly with lane < 14 guard -> ZERO extra scratch bytes!).
//     Guarded by #ifndef XE2_MOD_256GRF so compiling xe2_k_moe.cl into mod_256grf
//     (with #define XE2_MOD_256GRF prepended) obeys xe2_runtime.h's Base-5 policy guard!
//     Groups: (16, N*8, 1), Local: (128, 1, 1) [8 x SIMD16 = 4 x 32-row blocks = 128 rows/WG]
// ============================================================================
#ifndef XE2_MOD_256GRF
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void xe2_moe_dn_base5_soa_dedup(
        const __global uint  * restrict lut125,        // [128]
        const __global uchar * restrict W_dn,          // [256 * 335,872 B]
        const __global int   * restrict d_n_uniq,      // [1]
        const __global int   * restrict uniq_exp_id,   // [N*8]
        const __global int   * restrict uniq_pair_off, // [N*8]
        const __global int   * restrict uniq_pair_cnt, // [N*8]
        const __global float * restrict pair_w,        // [N*8]
        const __global int   * restrict H_q8_pad,      // [N*8, 140] int32
        const __global float * restrict H_sc,          // [N*8, 2]
        __global float       * restrict Y_pairs,       // [N*8, 2048]
        float vp_scale) {                              // 1.0f if VP scale baked in H_sc
    // P4-1: workgroup-uniform early exit BEFORE global lut125 load, SLM write & barrier!
    const int u_idx = (int)get_group_id(1);
    if (u_idx >= d_n_uniq[0]) return;

    __local uint s_lut[128]; // 512 B SLM
    s_lut[get_local_id(0)] = lut125[get_local_id(0)];
    barrier(CLK_LOCAL_MEM_FENCE);

    const int sg     = (int)get_sub_group_id();       // 0..7
    const int sgl    = (int)get_sub_group_local_id(); // 0..15
    const int blk    = (int)get_group_id(0) * 4 + (sg >> 1); // 0..63
    const int lane32 = ((sg & 1) << 4) | sgl;         // 0..31
    const int row    = blk * 32 + lane32;

    const int eid  = uniq_exp_id[u_idx];
    const int p0   = uniq_pair_off[u_idx];
    const int pcnt = uniq_pair_cnt[u_idx];

    const __global uchar * base = W_dn + (ulong)eid * 335872UL;
    const __global ulong * qs   = (const __global ulong *)base + (ulong)blk * 640UL + (ulong)lane32;
    const __global half  * sc   = (const __global half  *)(base + 327680UL) + (ulong)blk * 64UL + (ulong)lane32;

    // pcnt == 1 fast path -> Vector DP4A (82.4 GB/s uncontested, 0 B spill!)
    if (pcnt == 1) {
        float acc = 0.0f;
        __attribute__((opencl_unroll_hint(1)))
        for (int grp = 0; grp < 2; ++grp) {
            const float dw = convert_float(sc[grp * 32]);
            int s = 0;
            const __global uint * xp_g = (const __global uint *)(H_q8_pad + (ulong)p0 * 140UL + (ulong)(grp * 70));
            __attribute__((opencl_unroll_hint(1)))
            for (int u = 0; u < 10; ++u) {
                const ulong v  = qs[(grp * 10 + u) * 32];
                const uint c0 = s_lut[(uint)(v >>  0) & 0x7Fu];
                const uint c1 = s_lut[(uint)(v >>  7) & 0x7Fu];
                const uint c2 = s_lut[(uint)(v >> 14) & 0x7Fu];
                const uint c3 = s_lut[(uint)(v >> 21) & 0x7Fu];
                const uint c4 = s_lut[(uint)(v >> 28) & 0x7Fu];
                const uint c5 = s_lut[(uint)(v >> 35) & 0x7Fu];
                const uint c6 = s_lut[(uint)(v >> 42) & 0x7Fu];
                const uint c7 = s_lut[(uint)(v >> 49) & 0x7Fu];
                const uint c8 = s_lut[(uint)(v >> 56) & 0x7Fu];
                const uint w0 = (c0 & 0x00FFFFFFu) | (c1 << 24);
                const uint w1 = ((c1 >> 8) & 0x0000FFFFu) | (c2 << 16);
                const uint w2 = ((c2 >> 16) & 0x000000FFu) | (c3 << 8);
                const uint w3 = (c4 & 0x00FFFFFFu) | (c5 << 24);
                const uint w4 = ((c5 >> 8) & 0x0000FFFFu) | (c6 << 16);
                const uint w5 = ((c6 >> 16) & 0x000000FFu) | (c7 << 8);
                const uint w6 = c8 & 0x00FFFFFFu;
                const __global uint * xp = xp_g + u * 7;
                s = dot_acc_sat_4x8packed_ss_int(w0, xp[0], s);
                s = dot_acc_sat_4x8packed_ss_int(w1, xp[1], s);
                s = dot_acc_sat_4x8packed_ss_int(w2, xp[2], s);
                s = dot_acc_sat_4x8packed_ss_int(w3, xp[3], s);
                s = dot_acc_sat_4x8packed_ss_int(w4, xp[4], s);
                s = dot_acc_sat_4x8packed_ss_int(w5, xp[5], s);
                s = dot_acc_sat_4x8packed_ss_int(w6, xp[6], s);
            }
            acc += dw * (H_sc[(ulong)p0 * 2UL + (ulong)grp] * vp_scale) * (float)s;
        }
        Y_pairs[(ulong)p0 * 2048UL + (ulong)row] = pair_w[p0] * acc;
        return;
    }

    // pcnt == 2 fast path -> Vector DP4A (80.7 GB/s beats DPAS at p=2 per #191!)
    if (pcnt == 2) {
        const int pid0 = p0, pid1 = p0 + 1;
        float acc0 = 0.0f, acc1 = 0.0f;
        __attribute__((opencl_unroll_hint(1)))
        for (int grp = 0; grp < 2; ++grp) {
            const float dw = convert_float(sc[grp * 32]);
            int s0 = 0, s1 = 0;
            const __global uint * xp0_g = (const __global uint *)(H_q8_pad + (ulong)pid0 * 140UL + (ulong)(grp * 70));
            const __global uint * xp1_g = (const __global uint *)(H_q8_pad + (ulong)pid1 * 140UL + (ulong)(grp * 70));
            __attribute__((opencl_unroll_hint(1)))
            for (int u = 0; u < 10; ++u) {
                const ulong v  = qs[(grp * 10 + u) * 32];
                const uint c0 = s_lut[(uint)(v >>  0) & 0x7Fu];
                const uint c1 = s_lut[(uint)(v >>  7) & 0x7Fu];
                const uint c2 = s_lut[(uint)(v >> 14) & 0x7Fu];
                const uint c3 = s_lut[(uint)(v >> 21) & 0x7Fu];
                const uint c4 = s_lut[(uint)(v >> 28) & 0x7Fu];
                const uint c5 = s_lut[(uint)(v >> 35) & 0x7Fu];
                const uint c6 = s_lut[(uint)(v >> 42) & 0x7Fu];
                const uint c7 = s_lut[(uint)(v >> 49) & 0x7Fu];
                const uint c8 = s_lut[(uint)(v >> 56) & 0x7Fu];
                const uint w0 = (c0 & 0x00FFFFFFu) | (c1 << 24);
                const uint w1 = ((c1 >> 8) & 0x0000FFFFu) | (c2 << 16);
                const uint w2 = ((c2 >> 16) & 0x000000FFu) | (c3 << 8);
                const uint w3 = (c4 & 0x00FFFFFFu) | (c5 << 24);
                const uint w4 = ((c5 >> 8) & 0x0000FFFFu) | (c6 << 16);
                const uint w5 = ((c6 >> 16) & 0x000000FFu) | (c7 << 8);
                const uint w6 = c8 & 0x00FFFFFFu;
                const __global uint * xp0 = xp0_g + u * 7;
                const __global uint * xp1 = xp1_g + u * 7;
                s0 = dot_acc_sat_4x8packed_ss_int(w0, xp0[0], s0); s1 = dot_acc_sat_4x8packed_ss_int(w0, xp1[0], s1);
                s0 = dot_acc_sat_4x8packed_ss_int(w1, xp0[1], s0); s1 = dot_acc_sat_4x8packed_ss_int(w1, xp1[1], s1);
                s0 = dot_acc_sat_4x8packed_ss_int(w2, xp0[2], s0); s1 = dot_acc_sat_4x8packed_ss_int(w2, xp1[2], s1);
                s0 = dot_acc_sat_4x8packed_ss_int(w3, xp0[3], s0); s1 = dot_acc_sat_4x8packed_ss_int(w3, xp1[3], s1);
                s0 = dot_acc_sat_4x8packed_ss_int(w4, xp0[4], s0); s1 = dot_acc_sat_4x8packed_ss_int(w4, xp1[4], s1);
                s0 = dot_acc_sat_4x8packed_ss_int(w5, xp0[5], s0); s1 = dot_acc_sat_4x8packed_ss_int(w5, xp1[5], s1);
                s0 = dot_acc_sat_4x8packed_ss_int(w6, xp0[6], s0); s1 = dot_acc_sat_4x8packed_ss_int(w6, xp1[6], s1);
            }
            acc0 += dw * (H_sc[(ulong)pid0 * 2UL + (ulong)grp] * vp_scale) * (float)s0;
            acc1 += dw * (H_sc[(ulong)pid1 * 2UL + (ulong)grp] * vp_scale) * (float)s1;
        }
        Y_pairs[(ulong)pid0 * 2048UL + (ulong)row] = pair_w[pid0] * acc0;
        Y_pairs[(ulong)pid1 * 2048UL + (ulong)row] = pair_w[pid1] * acc1;
        return;
    }

    // pcnt >= 3 -> XMX DPAS (M=4 zero-padded loop in mod_128grf, reads H_q8_pad[140] directly via sgl < 14!)
    const __global short * H_s = (const __global short *)H_q8_pad; // [N*8, 280] shorts (140 per grp, 14 per chunk u!)
    for (int bk = 0; bk < pcnt; bk += 4) {
        const int rem = pcnt - bk;
        const int pid0 = p0 + bk + 0;
        const int pid1 = (rem > 1) ? (p0 + bk + 1) : pid0;
        const int pid2 = (rem > 2) ? (p0 + bk + 2) : pid0;
        const int pid3 = (rem > 3) ? (p0 + bk + 3) : pid0;

        float4 acc = (float4)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int grp = 0; grp < 2; ++grp) {
            const float dw = convert_float(sc[grp * 32]);
            int4 s = (int4)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int u = 0; u < 10; ++u) {
                const ulong v = qs[(grp * 10 + u) * 32];
                const uint c0 = s_lut[(uint)(v >>  0) & 0x7Fu];
                const uint c1 = s_lut[(uint)(v >>  7) & 0x7Fu];
                const uint c2 = s_lut[(uint)(v >> 14) & 0x7Fu];
                const uint c3 = s_lut[(uint)(v >> 21) & 0x7Fu];
                const uint c4 = s_lut[(uint)(v >> 28) & 0x7Fu];
                const uint c5 = s_lut[(uint)(v >> 35) & 0x7Fu];
                const uint c6 = s_lut[(uint)(v >> 42) & 0x7Fu];
                const uint c7 = s_lut[(uint)(v >> 49) & 0x7Fu];
                const uint c8 = s_lut[(uint)(v >> 56) & 0x7Fu];
                const int8 b = (int8)(
                    as_int((c0 & 0x00FFFFFFu) | (c1 << 24)),
                    as_int(((c1 >> 8) & 0x0000FFFFu) | (c2 << 16)),
                    as_int(((c2 >> 16) & 0x000000FFu) | (c3 << 8)),
                    as_int((c4 & 0x00FFFFFFu) | (c5 << 24)),
                    as_int(((c5 >> 8) & 0x0000FFFFu) | (c6 << 16)),
                    as_int(((c6 >> 16) & 0x000000FFu) | (c7 << 8)),
                    as_int(c8 & 0x00FFFFFFu),
                    0);
                const ulong ko = (ulong)(grp * 140 + u * 14 + sgl);
                const bool valid_s = (sgl < 14);
                const short4 a = (short4)(
                    valid_s               ? H_s[(ulong)pid0 * 280UL + ko] : (short)0,
                    (valid_s && rem > 1)  ? H_s[(ulong)pid1 * 280UL + ko] : (short)0,
                    (valid_s && rem > 2)  ? H_s[(ulong)pid2 * 280UL + ko] : (short)0,
                    (valid_s && rem > 3)  ? H_s[(ulong)pid3 * 280UL + ko] : (short)0);
                s = intel_sub_group_i8_i8_matrix_mad_k32(a, b, s);
            }
            acc.s0 += dw * (H_sc[(ulong)pid0 * 2UL + (ulong)grp] * vp_scale) * (float)s.s0;
            if (rem > 1) acc.s1 += dw * (H_sc[(ulong)pid1 * 2UL + (ulong)grp] * vp_scale) * (float)s.s1;
            if (rem > 2) acc.s2 += dw * (H_sc[(ulong)pid2 * 2UL + (ulong)grp] * vp_scale) * (float)s.s2;
            if (rem > 3) acc.s3 += dw * (H_sc[(ulong)pid3 * 2UL + (ulong)grp] * vp_scale) * (float)s.s3;
        }
        Y_pairs[(ulong)pid0 * 2048UL + (ulong)row] = pair_w[pid0] * acc.s0;
        if (rem > 1) Y_pairs[(ulong)pid1 * 2048UL + (ulong)row] = pair_w[pid1] * acc.s1;
        if (rem > 2) Y_pairs[(ulong)pid2 * 2048UL + (ulong)row] = pair_w[pid2] * acc.s2;
        if (rem > 3) Y_pairs[(ulong)pid3 * 2048UL + (ulong)row] = pair_w[pid3] * acc.s3;
    }
}

// ============================================================================
// 5b. Dedicated Base-5 M=8 XMX DPAS (STRICTLY mod_128grf, +11.2% vs DP4A @ p=8!)
//     Use for Prefill / high-overlap batches (p=1..16 via M=8 zero-padded DPAS).
//     Groups: (16, N*8, 1), Local: (128, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void xe2_moe_dn_base5_dpas8(
        const __global uint  * restrict lut125,
        const __global uchar * restrict W_dn,
        const __global int   * restrict d_n_uniq,
        const __global int   * restrict uniq_exp_id,
        const __global int   * restrict uniq_pair_off,
        const __global int   * restrict uniq_pair_cnt,
        const __global float * restrict pair_w,
        const __global int   * restrict H_q8_pad,
        const __global float * restrict H_sc,
        __global float       * restrict Y_pairs,
        float vp_scale) {
    // P4-1: workgroup-uniform early exit BEFORE global lut125 load, SLM write & barrier
    const int u_idx = (int)get_group_id(1);
    if (u_idx >= d_n_uniq[0]) return;

    __local uint s_lut[128];
    s_lut[get_local_id(0)] = lut125[get_local_id(0)];
    barrier(CLK_LOCAL_MEM_FENCE);

    const int sg     = (int)get_sub_group_id();
    const int sgl    = (int)get_sub_group_local_id();
    const int blk    = (int)get_group_id(0) * 4 + (sg >> 1);
    const int lane32 = ((sg & 1) << 4) | sgl;
    const int row    = blk * 32 + lane32;

    const int eid  = uniq_exp_id[u_idx];
    const int p0   = uniq_pair_off[u_idx];
    const int pcnt = uniq_pair_cnt[u_idx];

    const __global uchar * base = W_dn + (ulong)eid * 335872UL;
    const __global ulong * qs   = (const __global ulong *)base + (ulong)blk * 640UL + (ulong)lane32;
    const __global half  * sc   = (const __global half  *)(base + 327680UL) + (ulong)blk * 64UL + (ulong)lane32;
    const __global short * H_s  = (const __global short *)H_q8_pad;
    const bool valid_s          = (sgl < 14);

    for (int bk = 0; bk < pcnt; bk += 8) {
        const int rem = pcnt - bk;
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
            const float dw = convert_float(sc[grp * 32]);
            int8 s = (int8)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int u = 0; u < 10; ++u) {
                const ulong v = qs[(grp * 10 + u) * 32];
                const uint c0 = s_lut[(uint)(v >>  0) & 0x7Fu];
                const uint c1 = s_lut[(uint)(v >>  7) & 0x7Fu];
                const uint c2 = s_lut[(uint)(v >> 14) & 0x7Fu];
                const uint c3 = s_lut[(uint)(v >> 21) & 0x7Fu];
                const uint c4 = s_lut[(uint)(v >> 28) & 0x7Fu];
                const uint c5 = s_lut[(uint)(v >> 35) & 0x7Fu];
                const uint c6 = s_lut[(uint)(v >> 42) & 0x7Fu];
                const uint c7 = s_lut[(uint)(v >> 49) & 0x7Fu];
                const uint c8 = s_lut[(uint)(v >> 56) & 0x7Fu];
                const int8 b = (int8)(
                    as_int((c0 & 0x00FFFFFFu) | (c1 << 24)),
                    as_int(((c1 >> 8) & 0x0000FFFFu) | (c2 << 16)),
                    as_int(((c2 >> 16) & 0x000000FFu) | (c3 << 8)),
                    as_int((c4 & 0x00FFFFFFu) | (c5 << 24)),
                    as_int(((c5 >> 8) & 0x0000FFFFu) | (c6 << 16)),
                    as_int(((c6 >> 16) & 0x000000FFu) | (c7 << 8)),
                    as_int(c8 & 0x00FFFFFFu),
                    0);
                const ulong ko = (ulong)(grp * 140 + u * 14 + sgl);
                const short8 a = (short8)(
                    valid_s              ? H_s[(ulong)pid0*280UL+ko] : (short)0,
                    (valid_s && rem > 1) ? H_s[(ulong)pid1*280UL+ko] : (short)0,
                    (valid_s && rem > 2) ? H_s[(ulong)pid2*280UL+ko] : (short)0,
                    (valid_s && rem > 3) ? H_s[(ulong)pid3*280UL+ko] : (short)0,
                    (valid_s && rem > 4) ? H_s[(ulong)pid4*280UL+ko] : (short)0,
                    (valid_s && rem > 5) ? H_s[(ulong)pid5*280UL+ko] : (short)0,
                    (valid_s && rem > 6) ? H_s[(ulong)pid6*280UL+ko] : (short)0,
                    (valid_s && rem > 7) ? H_s[(ulong)pid7*280UL+ko] : (short)0);
                s = intel_sub_group_i8_i8_matrix_mad_k32(a, b, s);
            }
            acc.s0 += dw*(H_sc[(ulong)pid0*2UL+(ulong)grp]*vp_scale)*(float)s.s0;
            if (rem>1) acc.s1 += dw*(H_sc[(ulong)pid1*2UL+(ulong)grp]*vp_scale)*(float)s.s1;
            if (rem>2) acc.s2 += dw*(H_sc[(ulong)pid2*2UL+(ulong)grp]*vp_scale)*(float)s.s2;
            if (rem>3) acc.s3 += dw*(H_sc[(ulong)pid3*2UL+(ulong)grp]*vp_scale)*(float)s.s3;
            if (rem>4) acc.s4 += dw*(H_sc[(ulong)pid4*2UL+(ulong)grp]*vp_scale)*(float)s.s4;
            if (rem>5) acc.s5 += dw*(H_sc[(ulong)pid5*2UL+(ulong)grp]*vp_scale)*(float)s.s5;
            if (rem>6) acc.s6 += dw*(H_sc[(ulong)pid6*2UL+(ulong)grp]*vp_scale)*(float)s.s6;
            if (rem>7) acc.s7 += dw*(H_sc[(ulong)pid7*2UL+(ulong)grp]*vp_scale)*(float)s.s7;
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
// 5c. Base-5 LUT125 Adaptive 4-Tier Single-Pass (STRICTLY mod_128grf, R2-3!)
//     pcnt == 1    -> Vector DP4A (1 pass)
//     pcnt == 2    -> Vector DP4A (1 pass)
//     pcnt == 3..4 -> M=4 XMX DPAS (1 pass)
//     pcnt >= 5    -> M=8 XMX DPAS (single 335 KiB read on hot experts @ N=5..8!)
//     Guarded by #ifndef XE2_MOD_256GRF -> strictly mod_128grf, 0 Base-5 in 256grf,
//     100% bit-exact (0.000e+00) with base5_soa_dedup and base5_dpas8!
//     Groups: (16, N*8, 1), Local: (128, 1, 1) [512 B SLM]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void xe2_moe_dn_base5_soa_dedup_m8(
        const __global uint  * restrict lut125,
        const __global uchar * restrict W_dn,
        const __global int   * restrict d_n_uniq,
        const __global int   * restrict uniq_exp_id,
        const __global int   * restrict uniq_pair_off,
        const __global int   * restrict uniq_pair_cnt,
        const __global float * restrict pair_w,
        const __global int   * restrict H_q8_pad,
        const __global float * restrict H_sc,
        __global float       * restrict Y_pairs,
        float vp_scale) {
    // P4-1: workgroup-uniform early exit BEFORE global lut125 load, SLM write & barrier!
    const int u_idx = (int)get_group_id(1);
    if (u_idx >= d_n_uniq[0]) return;

    __local uint s_lut[128]; // 512 B SLM
    s_lut[get_local_id(0)] = lut125[get_local_id(0)];
    barrier(CLK_LOCAL_MEM_FENCE);

    const int sg     = (int)get_sub_group_id();
    const int sgl    = (int)get_sub_group_local_id();
    const int blk    = (int)get_group_id(0) * 4 + (sg >> 1);
    const int lane32 = ((sg & 1) << 4) | sgl;
    const int row    = blk * 32 + lane32;

    const int eid  = uniq_exp_id[u_idx];
    const int p0   = uniq_pair_off[u_idx];
    const int pcnt = uniq_pair_cnt[u_idx];

    const __global uchar * base = W_dn + (ulong)eid * 335872UL;
    const __global ulong * qs   = (const __global ulong *)base + (ulong)blk * 640UL + (ulong)lane32;
    const __global half  * sc   = (const __global half  *)(base + 327680UL) + (ulong)blk * 64UL + (ulong)lane32;

    // Tier 1: pcnt == 1 -> Vector DP4A (1 pass)
    if (pcnt == 1) {
        float acc = 0.0f;
        __attribute__((opencl_unroll_hint(1)))
        for (int grp = 0; grp < 2; ++grp) {
            const float dw = convert_float(sc[grp * 32]);
            int s = 0;
            const __global uint * xp_g = (const __global uint *)(H_q8_pad + (ulong)p0 * 140UL + (ulong)(grp * 70));
            __attribute__((opencl_unroll_hint(1)))
            for (int u = 0; u < 10; ++u) {
                const ulong v = qs[(grp * 10 + u) * 32];
                const uint c0 = s_lut[(uint)(v >>  0) & 0x7Fu];
                const uint c1 = s_lut[(uint)(v >>  7) & 0x7Fu];
                const uint c2 = s_lut[(uint)(v >> 14) & 0x7Fu];
                const uint c3 = s_lut[(uint)(v >> 21) & 0x7Fu];
                const uint c4 = s_lut[(uint)(v >> 28) & 0x7Fu];
                const uint c5 = s_lut[(uint)(v >> 35) & 0x7Fu];
                const uint c6 = s_lut[(uint)(v >> 42) & 0x7Fu];
                const uint c7 = s_lut[(uint)(v >> 49) & 0x7Fu];
                const uint c8 = s_lut[(uint)(v >> 56) & 0x7Fu];
                const uint w0 = (c0 & 0x00FFFFFFu) | (c1 << 24);
                const uint w1 = ((c1 >> 8) & 0x0000FFFFu) | (c2 << 16);
                const uint w2 = ((c2 >> 16) & 0x000000FFu) | (c3 << 8);
                const uint w3 = (c4 & 0x00FFFFFFu) | (c5 << 24);
                const uint w4 = ((c5 >> 8) & 0x0000FFFFu) | (c6 << 16);
                const uint w5 = ((c6 >> 16) & 0x000000FFu) | (c7 << 8);
                const uint w6 = c8 & 0x00FFFFFFu;
                const __global uint * xp = xp_g + u * 7;
                s = dot_acc_sat_4x8packed_ss_int(w0, xp[0], s);
                s = dot_acc_sat_4x8packed_ss_int(w1, xp[1], s);
                s = dot_acc_sat_4x8packed_ss_int(w2, xp[2], s);
                s = dot_acc_sat_4x8packed_ss_int(w3, xp[3], s);
                s = dot_acc_sat_4x8packed_ss_int(w4, xp[4], s);
                s = dot_acc_sat_4x8packed_ss_int(w5, xp[5], s);
                s = dot_acc_sat_4x8packed_ss_int(w6, xp[6], s);
            }
            acc += dw * (H_sc[(ulong)p0 * 2UL + (ulong)grp] * vp_scale) * (float)s;
        }
        Y_pairs[(ulong)p0 * 2048UL + (ulong)row] = pair_w[p0] * acc;
        return;
    }

    // Tier 2: pcnt == 2 -> Vector DP4A (1 pass)
    if (pcnt == 2) {
        const int pid0 = p0, pid1 = p0 + 1;
        float acc0 = 0.0f, acc1 = 0.0f;
        __attribute__((opencl_unroll_hint(1)))
        for (int grp = 0; grp < 2; ++grp) {
            const float dw = convert_float(sc[grp * 32]);
            int s0 = 0, s1 = 0;
            const __global uint * xp0_g = (const __global uint *)(H_q8_pad + (ulong)pid0 * 140UL + (ulong)(grp * 70));
            const __global uint * xp1_g = (const __global uint *)(H_q8_pad + (ulong)pid1 * 140UL + (ulong)(grp * 70));
            __attribute__((opencl_unroll_hint(1)))
            for (int u = 0; u < 10; ++u) {
                const ulong v = qs[(grp * 10 + u) * 32];
                const uint c0 = s_lut[(uint)(v >>  0) & 0x7Fu];
                const uint c1 = s_lut[(uint)(v >>  7) & 0x7Fu];
                const uint c2 = s_lut[(uint)(v >> 14) & 0x7Fu];
                const uint c3 = s_lut[(uint)(v >> 21) & 0x7Fu];
                const uint c4 = s_lut[(uint)(v >> 28) & 0x7Fu];
                const uint c5 = s_lut[(uint)(v >> 35) & 0x7Fu];
                const uint c6 = s_lut[(uint)(v >> 42) & 0x7Fu];
                const uint c7 = s_lut[(uint)(v >> 49) & 0x7Fu];
                const uint c8 = s_lut[(uint)(v >> 56) & 0x7Fu];
                const uint w0 = (c0 & 0x00FFFFFFu) | (c1 << 24);
                const uint w1 = ((c1 >> 8) & 0x0000FFFFu) | (c2 << 16);
                const uint w2 = ((c2 >> 16) & 0x000000FFu) | (c3 << 8);
                const uint w3 = (c4 & 0x00FFFFFFu) | (c5 << 24);
                const uint w4 = ((c5 >> 8) & 0x0000FFFFu) | (c6 << 16);
                const uint w5 = ((c6 >> 16) & 0x000000FFu) | (c7 << 8);
                const uint w6 = c8 & 0x00FFFFFFu;
                const __global uint * xp0 = xp0_g + u * 7;
                const __global uint * xp1 = xp1_g + u * 7;
                s0 = dot_acc_sat_4x8packed_ss_int(w0, xp0[0], s0); s1 = dot_acc_sat_4x8packed_ss_int(w0, xp1[0], s1);
                s0 = dot_acc_sat_4x8packed_ss_int(w1, xp0[1], s0); s1 = dot_acc_sat_4x8packed_ss_int(w1, xp1[1], s1);
                s0 = dot_acc_sat_4x8packed_ss_int(w2, xp0[2], s0); s1 = dot_acc_sat_4x8packed_ss_int(w2, xp1[2], s1);
                s0 = dot_acc_sat_4x8packed_ss_int(w3, xp0[3], s0); s1 = dot_acc_sat_4x8packed_ss_int(w3, xp1[3], s1);
                s0 = dot_acc_sat_4x8packed_ss_int(w4, xp0[4], s0); s1 = dot_acc_sat_4x8packed_ss_int(w4, xp1[4], s1);
                s0 = dot_acc_sat_4x8packed_ss_int(w5, xp0[5], s0); s1 = dot_acc_sat_4x8packed_ss_int(w5, xp1[5], s1);
                s0 = dot_acc_sat_4x8packed_ss_int(w6, xp0[6], s0); s1 = dot_acc_sat_4x8packed_ss_int(w6, xp1[6], s1);
            }
            acc0 += dw * (H_sc[(ulong)pid0 * 2UL + (ulong)grp] * vp_scale) * (float)s0;
            acc1 += dw * (H_sc[(ulong)pid1 * 2UL + (ulong)grp] * vp_scale) * (float)s1;
        }
        Y_pairs[(ulong)pid0 * 2048UL + (ulong)row] = pair_w[pid0] * acc0;
        Y_pairs[(ulong)pid1 * 2048UL + (ulong)row] = pair_w[pid1] * acc1;
        return;
    }

    const __global short * H_s = (const __global short *)H_q8_pad;
    const bool valid_s         = (sgl < 14);

    // Tier 3: pcnt == 3..4 -> single-pass M=4 XMX DPAS
    if (pcnt <= 4) {
        const int pid0 = p0 + 0;
        const int pid1 = p0 + 1;
        const int pid2 = p0 + 2;
        const int pid3 = (pcnt > 3) ? (p0 + 3) : pid0;

        float4 acc = (float4)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int grp = 0; grp < 2; ++grp) {
            const float dw = convert_float(sc[grp * 32]);
            int4 s = (int4)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int u = 0; u < 10; ++u) {
                const ulong v = qs[(grp * 10 + u) * 32];
                const uint c0 = s_lut[(uint)(v >>  0) & 0x7Fu];
                const uint c1 = s_lut[(uint)(v >>  7) & 0x7Fu];
                const uint c2 = s_lut[(uint)(v >> 14) & 0x7Fu];
                const uint c3 = s_lut[(uint)(v >> 21) & 0x7Fu];
                const uint c4 = s_lut[(uint)(v >> 28) & 0x7Fu];
                const uint c5 = s_lut[(uint)(v >> 35) & 0x7Fu];
                const uint c6 = s_lut[(uint)(v >> 42) & 0x7Fu];
                const uint c7 = s_lut[(uint)(v >> 49) & 0x7Fu];
                const uint c8 = s_lut[(uint)(v >> 56) & 0x7Fu];
                const int8 b = (int8)(
                    as_int((c0 & 0x00FFFFFFu) | (c1 << 24)),
                    as_int(((c1 >> 8) & 0x0000FFFFu) | (c2 << 16)),
                    as_int(((c2 >> 16) & 0x000000FFu) | (c3 << 8)),
                    as_int((c4 & 0x00FFFFFFu) | (c5 << 24)),
                    as_int(((c5 >> 8) & 0x0000FFFFu) | (c6 << 16)),
                    as_int(((c6 >> 16) & 0x000000FFu) | (c7 << 8)),
                    as_int(c8 & 0x00FFFFFFu),
                    0);
                const ulong ko = (ulong)(grp * 140 + u * 14 + sgl);
                const short4 a = (short4)(
                    valid_s               ? H_s[(ulong)pid0 * 280UL + ko] : (short)0,
                    valid_s               ? H_s[(ulong)pid1 * 280UL + ko] : (short)0,
                    valid_s               ? H_s[(ulong)pid2 * 280UL + ko] : (short)0,
                    (valid_s && pcnt > 3) ? H_s[(ulong)pid3 * 280UL + ko] : (short)0);
                s = intel_sub_group_i8_i8_matrix_mad_k32(a, b, s);
            }
            acc.s0 += dw * (H_sc[(ulong)pid0 * 2UL + (ulong)grp] * vp_scale) * (float)s.s0;
            acc.s1 += dw * (H_sc[(ulong)pid1 * 2UL + (ulong)grp] * vp_scale) * (float)s.s1;
            acc.s2 += dw * (H_sc[(ulong)pid2 * 2UL + (ulong)grp] * vp_scale) * (float)s.s2;
            if (pcnt > 3) acc.s3 += dw * (H_sc[(ulong)pid3 * 2UL + (ulong)grp] * vp_scale) * (float)s.s3;
        }
        Y_pairs[(ulong)pid0 * 2048UL + (ulong)row] = pair_w[pid0] * acc.s0;
        Y_pairs[(ulong)pid1 * 2048UL + (ulong)row] = pair_w[pid1] * acc.s1;
        Y_pairs[(ulong)pid2 * 2048UL + (ulong)row] = pair_w[pid2] * acc.s2;
        if (pcnt > 3) Y_pairs[(ulong)pid3 * 2048UL + (ulong)row] = pair_w[pid3] * acc.s3;
        return;
    }

    // Tier 4: pcnt >= 5 -> single-pass M=8 XMX DPAS (eliminates 2nd 335 KiB read on hot experts @ N=8!)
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
            const float dw = convert_float(sc[grp * 32]);
            int8 s = (int8)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int u = 0; u < 10; ++u) {
                const ulong v = qs[(grp * 10 + u) * 32];
                const uint c0 = s_lut[(uint)(v >>  0) & 0x7Fu];
                const uint c1 = s_lut[(uint)(v >>  7) & 0x7Fu];
                const uint c2 = s_lut[(uint)(v >> 14) & 0x7Fu];
                const uint c3 = s_lut[(uint)(v >> 21) & 0x7Fu];
                const uint c4 = s_lut[(uint)(v >> 28) & 0x7Fu];
                const uint c5 = s_lut[(uint)(v >> 35) & 0x7Fu];
                const uint c6 = s_lut[(uint)(v >> 42) & 0x7Fu];
                const uint c7 = s_lut[(uint)(v >> 49) & 0x7Fu];
                const uint c8 = s_lut[(uint)(v >> 56) & 0x7Fu];
                const int8 b = (int8)(
                    as_int((c0 & 0x00FFFFFFu) | (c1 << 24)),
                    as_int(((c1 >> 8) & 0x0000FFFFu) | (c2 << 16)),
                    as_int(((c2 >> 16) & 0x000000FFu) | (c3 << 8)),
                    as_int((c4 & 0x00FFFFFFu) | (c5 << 24)),
                    as_int(((c5 >> 8) & 0x0000FFFFu) | (c6 << 16)),
                    as_int(((c6 >> 16) & 0x000000FFu) | (c7 << 8)),
                    as_int(c8 & 0x00FFFFFFu),
                    0);
                const ulong ko = (ulong)(grp * 140 + u * 14 + sgl);
                const short8 a = (short8)(
                    valid_s              ? H_s[(ulong)pid0*280UL+ko] : (short)0,
                    (valid_s && rem > 1) ? H_s[(ulong)pid1*280UL+ko] : (short)0,
                    (valid_s && rem > 2) ? H_s[(ulong)pid2*280UL+ko] : (short)0,
                    (valid_s && rem > 3) ? H_s[(ulong)pid3*280UL+ko] : (short)0,
                    (valid_s && rem > 4) ? H_s[(ulong)pid4*280UL+ko] : (short)0,
                    (valid_s && rem > 5) ? H_s[(ulong)pid5*280UL+ko] : (short)0,
                    (valid_s && rem > 6) ? H_s[(ulong)pid6*280UL+ko] : (short)0,
                    (valid_s && rem > 7) ? H_s[(ulong)pid7*280UL+ko] : (short)0);
                s = intel_sub_group_i8_i8_matrix_mad_k32(a, b, s);
            }
            acc.s0 += dw*(H_sc[(ulong)pid0*2UL+(ulong)grp]*vp_scale)*(float)s.s0;
            if (rem>1) acc.s1 += dw*(H_sc[(ulong)pid1*2UL+(ulong)grp]*vp_scale)*(float)s.s1;
            if (rem>2) acc.s2 += dw*(H_sc[(ulong)pid2*2UL+(ulong)grp]*vp_scale)*(float)s.s2;
            if (rem>3) acc.s3 += dw*(H_sc[(ulong)pid3*2UL+(ulong)grp]*vp_scale)*(float)s.s3;
            if (rem>4) acc.s4 += dw*(H_sc[(ulong)pid4*2UL+(ulong)grp]*vp_scale)*(float)s.s4;
            if (rem>5) acc.s5 += dw*(H_sc[(ulong)pid5*2UL+(ulong)grp]*vp_scale)*(float)s.s5;
            if (rem>6) acc.s6 += dw*(H_sc[(ulong)pid6*2UL+(ulong)grp]*vp_scale)*(float)s.s6;
            if (rem>7) acc.s7 += dw*(H_sc[(ulong)pid7*2UL+(ulong)grp]*vp_scale)*(float)s.s7;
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
#endif // !XE2_MOD_256GRF

// ============================================================================
// 6. Deterministic L2-Resident Top-8 Pair Reduction (zero atomicAdd, bit-exact!)
//    Groups: (8, N, 1), Local: (256, 1, 1) -> reads [N*8, 2048] in sorted Top-8 order!
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xe2_moe_reduce_det(
        const __global float * restrict Y_pairs,     // [N*8, 2048]
        const __global int   * restrict tok_pair_id, // [N, 8]
        __global float       * restrict Y_out) {     // [N, 2048]
    const int d   = (int)get_group_id(0) * 256 + (int)get_local_id(0);
    const int tok = (int)get_group_id(1);
    const __global int * tp = tok_pair_id + (ulong)tok * 8UL;
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        sum += Y_pairs[(ulong)tp[k] * 2048UL + (ulong)d];
    }
    Y_out[(ulong)tok * 2048UL + (ulong)d] = sum;
}

// ============================================================================
// 7. P2-1: Sign-Factored 4D Vector Quantization (VQ4D-S8 dtype=24 & VQ4D-S10 dtype=25)
//    + Compact Flat Mid-FWHT (0 padding, reuses d_hq8p in-place -> +0 B GPU VRAM!)
//    Compile-time __constant tables copied verbatim from tools/gaussian_codebooks.json.
//    On-disk 16-lane Xe2 SoA (ZERO load-time transpose):
//      VQ4D-S8  GU: [32 blk16][2 gu][8 grp][4 sub64][4 u32][16 lane] + f16 (540,672 B/exp)
//      VQ4D-S10 GU: [32 blk16][2 gu][8 grp][4 sub64][5 u32][16 lane] + f16 (671,744 B/exp)
//      VQ4D-S10 DN: [128 blk16][2 grp][4 sub64][5 u32][16 lane]      + f16 (335,872 B/exp)
//    VQ4D-S10 Option A (4+1 zero-cross-word):
//      u32[0..3] (block_read4) = 16 low-8b bytes | u32[4] (block_read) = 16 x 2b high crumbs
// ============================================================================
__constant uchar XE2_VQ4D_S8_SH[16][4] = {
    { 62,  18,  24,  25}, { 24,  24,  24,  63}, { 80,  29,  80,  30}, { 30,  30,  30, 120},
    { 30, 118,  29,  29}, { 30,  80,  81,  31}, { 30,  82,  32,  82}, { 31,  31, 121,  31},
    {117,  30,  29,  29}, { 23,  23,  64,  24}, { 97,  95,  43,  42}, { 19,  19,  19,  19},
    { 32,  31,  81,  81}, { 61,  61,  25,  25}, { 81,  30,  30,  82}, { 18,  62,  24,  25}
};

__constant uchar XE2_VQ4D_S10_SH[64][4] = {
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

static inline __attribute__((unused)) uint xe2_vq4d_pack_signed4(uchar m0, uchar m1, uchar m2, uchar m3, uint sm) {
    const uint c0 = (sm & 1u) ? (uint)(uchar)(-(char)m0) : (uint)m0;
    const uint c1 = (sm & 2u) ? (uint)(uchar)(-(char)m1) : (uint)m1;
    const uint c2 = (sm & 4u) ? (uint)(uchar)(-(char)m2) : (uint)m2;
    const uint c3 = (sm & 8u) ? (uint)(uchar)(-(char)m3) : (uint)m3;
    return c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
}

static inline __attribute__((unused)) int8 xe2_vq4d_s8_lo_b(uint4 q, const __local uint * s_lut) {
    return (int8)(
        as_int(s_lut[ q.x        & 0xFFu]), as_int(s_lut[(q.x >>  8) & 0xFFu]),
        as_int(s_lut[(q.x >> 16) & 0xFFu]), as_int(s_lut[(q.x >> 24) & 0xFFu]),
        as_int(s_lut[ q.y        & 0xFFu]), as_int(s_lut[(q.y >>  8) & 0xFFu]),
        as_int(s_lut[(q.y >> 16) & 0xFFu]), as_int(s_lut[(q.y >> 24) & 0xFFu]));
}

static inline __attribute__((unused)) int8 xe2_vq4d_s8_hi_b(uint4 q, const __local uint * s_lut) {
    return (int8)(
        as_int(s_lut[ q.z        & 0xFFu]), as_int(s_lut[(q.z >>  8) & 0xFFu]),
        as_int(s_lut[(q.z >> 16) & 0xFFu]), as_int(s_lut[(q.z >> 24) & 0xFFu]),
        as_int(s_lut[ q.w        & 0xFFu]), as_int(s_lut[(q.w >>  8) & 0xFFu]),
        as_int(s_lut[(q.w >> 16) & 0xFFu]), as_int(s_lut[(q.w >> 24) & 0xFFu]));
}

static inline __attribute__((unused)) int8 xe2_vq4d_s10_lo_b(uint4 qlo, uint qhi, const __local uint * s_lut) {
    return (int8)(
        as_int(s_lut[( qlo.x        & 0xFFu) | (( qhi        & 3u) << 8)]),
        as_int(s_lut[((qlo.x >>  8) & 0xFFu) | (((qhi >>  2) & 3u) << 8)]),
        as_int(s_lut[((qlo.x >> 16) & 0xFFu) | (((qhi >>  4) & 3u) << 8)]),
        as_int(s_lut[((qlo.x >> 24) & 0xFFu) | (((qhi >>  6) & 3u) << 8)]),
        as_int(s_lut[( qlo.y        & 0xFFu) | (((qhi >>  8) & 3u) << 8)]),
        as_int(s_lut[((qlo.y >>  8) & 0xFFu) | (((qhi >> 10) & 3u) << 8)]),
        as_int(s_lut[((qlo.y >> 16) & 0xFFu) | (((qhi >> 12) & 3u) << 8)]),
        as_int(s_lut[((qlo.y >> 24) & 0xFFu) | (((qhi >> 14) & 3u) << 8)]));
}

static inline __attribute__((unused)) int8 xe2_vq4d_s10_hi_b(uint4 qlo, uint qhi, const __local uint * s_lut) {
    return (int8)(
        as_int(s_lut[( qlo.z        & 0xFFu) | (((qhi >> 16) & 3u) << 8)]),
        as_int(s_lut[((qlo.z >>  8) & 0xFFu) | (((qhi >> 18) & 3u) << 8)]),
        as_int(s_lut[((qlo.z >> 16) & 0xFFu) | (((qhi >> 20) & 3u) << 8)]),
        as_int(s_lut[((qlo.z >> 24) & 0xFFu) | (((qhi >> 22) & 3u) << 8)]),
        as_int(s_lut[( qlo.w        & 0xFFu) | (((qhi >> 24) & 3u) << 8)]),
        as_int(s_lut[((qlo.w >>  8) & 0xFFu) | (((qhi >> 26) & 3u) << 8)]),
        as_int(s_lut[((qlo.w >> 16) & 0xFFu) | (((qhi >> 28) & 3u) << 8)]),
        as_int(s_lut[((qlo.w >> 24) & 0xFFu) | (((qhi >> 30) & 3u) << 8)]));
}

// ============================================================================
// 7a. Flat Mid-FWHT-256 + INT8 Quant [N*8, 512] -> [N*8, 128] int32 (0 padding, 3 barriers!)
//     Reuses existing sc.d_hq8p buffer in-place (+0 B VRAM) for VQ4D-S10 Down!
//     Groups: (2, N*8, 1), Local: (256, 1, 1) [2080 B SLM, mod_128grf]
// ============================================================================
#ifndef XE2_MOD_256GRF
__attribute__((intel_reqd_sub_group_size(32)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void xe2_moe_mid_fwht_quant_flat(
        const __global float * restrict H_mid,     // [N*8, 512]
        const __global float * restrict signs_mid, // [512]
        __global int         * restrict H_q8_flat, // [N*8, 128] int32
        __global float       * restrict H_sc,      // [N*8, 2]
        float scale_mul) {
    const int grp  = (int)get_group_id(0);           // 0..1
    const int pair = (int)get_group_id(1);
    const int tid  = (int)get_local_id(0);           // 0..255
    const int wave = (int)get_sub_group_id();        // 0..7
    const int lane = (int)get_sub_group_local_id();  // 0..31

    __local float s_a[256];
    __local float s_b[256];
    __local float s_w[8];

    float v = H_mid[(ulong)pair * 512UL + (ulong)(grp * 256 + tid)] * signs_mid[grp * 256 + tid];
    #pragma unroll
    for (uint h = 1u; h <= 16u; h <<= 1) {
        const float b = intel_sub_group_shuffle_xor(v, h);
        v = ((uint)lane & h) ? (b - v) : (v + b);
    }
    s_a[tid] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    { const float a = s_a[tid], b = s_a[tid ^ 32]; s_b[tid] = (tid & 32) ? (b - a) : (a + b); }
    barrier(CLK_LOCAL_MEM_FENCE);
    { const float a = s_b[tid], b = s_b[tid ^ 64]; s_a[tid] = (tid & 64) ? (b - a) : (a + b); }
    barrier(CLK_LOCAL_MEM_FENCE);
    { const float a = s_a[tid], b = s_a[tid ^ 128]; v = ((tid & 128) ? (b - a) : (a + b)) * 0.0625f; }

    const float am = xe2_sg32_max(fabs(v));
    if (lane == 0) s_w[wave] = am;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0) {
        float m = 0.0f;
        for (int w = 0; w < 8; ++w) m = fmax(m, s_w[w]);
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
// 7b. MoE GU VQ4D-S8 (dtype=24, N=1..4, mod_128grf, 1 KiB SLM, block_read4!)
//     Groups: (8, max_u, 1), Local: (64, 1, 1) [4 x SIMD16 = 4 blk16 = 64 rows/WG]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_moe_gu_vq4d_s8_dedup(
        const __global uchar * restrict W_gu,          // [256 * 540,672 B] 16-lane SoA
        const __global int   * restrict d_n_uniq,      // [1]
        const __global int   * restrict uniq_exp_id,   // [N*8]
        const __global int   * restrict uniq_pair_off, // [N*8]
        const __global int   * restrict uniq_pair_cnt, // [N*8]
        const __global int   * restrict pair_tok,      // [N*8]
        const __global uint4 * restrict X_q8,          // [N, 128] uint4
        const __global float * restrict X_sc256,       // [N, 8]
        __global float       * restrict H_mid,         // [N*8, 512]
        float vp_scale) {
    const int u_idx = (int)get_group_id(1);
    if (u_idx >= d_n_uniq[0]) return;

    __local uint s_lut[256]; // 1024 B SLM
    {
        const uint lid = (uint)get_local_id(0);
        for (uint i = lid; i < 256u; i += 64u) {
            const uint sh = i & 15u;
            const uint sm = i >> 4;
            s_lut[i] = xe2_vq4d_pack_signed4(
                XE2_VQ4D_S8_SH[sh][0], XE2_VQ4D_S8_SH[sh][1],
                XE2_VQ4D_S8_SH[sh][2], XE2_VQ4D_S8_SH[sh][3], sm);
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
                #define XE2_S8_DP4A(QG, QU, XV) \
                    sgi = dot_acc_sat_4x8packed_ss_int(s_lut[(QG) & 0xFFu],         (XV).x, sgi); \
                    sgi = dot_acc_sat_4x8packed_ss_int(s_lut[((QG) >> 8) & 0xFFu],  (XV).y, sgi); \
                    sgi = dot_acc_sat_4x8packed_ss_int(s_lut[((QG) >> 16) & 0xFFu], (XV).z, sgi); \
                    sgi = dot_acc_sat_4x8packed_ss_int(s_lut[((QG) >> 24) & 0xFFu], (XV).w, sgi); \
                    sui = dot_acc_sat_4x8packed_ss_int(s_lut[(QU) & 0xFFu],         (XV).x, sui); \
                    sui = dot_acc_sat_4x8packed_ss_int(s_lut[((QU) >> 8) & 0xFFu],  (XV).y, sui); \
                    sui = dot_acc_sat_4x8packed_ss_int(s_lut[((QU) >> 16) & 0xFFu], (XV).z, sui); \
                    sui = dot_acc_sat_4x8packed_ss_int(s_lut[((QU) >> 24) & 0xFFu], (XV).w, sui);
                { const uint4 x = xc[0]; XE2_S8_DP4A(qg.x, qu.x, x); }
                { const uint4 x = xc[1]; XE2_S8_DP4A(qg.y, qu.y, x); }
                { const uint4 x = xc[2]; XE2_S8_DP4A(qg.z, qu.z, x); }
                { const uint4 x = xc[3]; XE2_S8_DP4A(qg.w, qu.w, x); }
                #undef XE2_S8_DP4A
            }
            const float xs = xs0[g] * vp_scale;
            vg = fma(dg * xs, (float)sgi, vg);
            vu = fma(du * xs, (float)sui, vu);
        }
        H_mid[(ulong)p0 * 512UL + (ulong)row] = xe2_silu(vg) * vu;
        return;
    }

    const __global short * X_q8s = (const __global short *)X_q8;
    for (int bk = 0; bk < pcnt; bk += 4) {
        const int rem = pcnt - bk;
        const int t0  = pair_tok[p0 + bk + 0];
        const int t1  = (rem > 1) ? pair_tok[p0 + bk + 1] : t0;
        const int t2  = (rem > 2) ? pair_tok[p0 + bk + 2] : t0;
        const int t3  = (rem > 3) ? pair_tok[p0 + bk + 3] : t0;
        float4 vg = (float4)(0.0f), vu = (float4)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int g = 0; g < 8; ++g) {
            const float dg = convert_float(g_sc[g * 16]);
            const float du = convert_float(u_sc[g * 16]);
            int4 sgi = (int4)(0), sui = (int4)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int c = 0; c < 4; ++c) {
                const uint4 qg = intel_sub_group_block_read4(g_qs + (ulong)(g * 4 + c) * 64UL);
                const uint4 qu = intel_sub_group_block_read4(u_qs + (ulong)(g * 4 + c) * 64UL);
                const uint kb0 = (uint)(g * 8 + c * 2) * 16u + (uint)sgl;
                const uint kb1 = kb0 + 16u;
                const short4 a0 = (short4)(
                    X_q8s[(ulong)t0 * 1024UL + kb0],
                    (rem > 1) ? X_q8s[(ulong)t1 * 1024UL + kb0] : (short)0,
                    (rem > 2) ? X_q8s[(ulong)t2 * 1024UL + kb0] : (short)0,
                    (rem > 3) ? X_q8s[(ulong)t3 * 1024UL + kb0] : (short)0);
                const short4 a1 = (short4)(
                    X_q8s[(ulong)t0 * 1024UL + kb1],
                    (rem > 1) ? X_q8s[(ulong)t1 * 1024UL + kb1] : (short)0,
                    (rem > 2) ? X_q8s[(ulong)t2 * 1024UL + kb1] : (short)0,
                    (rem > 3) ? X_q8s[(ulong)t3 * 1024UL + kb1] : (short)0);
                sgi = intel_sub_group_i8_i8_matrix_mad_k32(a0, xe2_vq4d_s8_lo_b(qg, s_lut), sgi);
                sgi = intel_sub_group_i8_i8_matrix_mad_k32(a1, xe2_vq4d_s8_hi_b(qg, s_lut), sgi);
                sui = intel_sub_group_i8_i8_matrix_mad_k32(a0, xe2_vq4d_s8_lo_b(qu, s_lut), sui);
                sui = intel_sub_group_i8_i8_matrix_mad_k32(a1, xe2_vq4d_s8_hi_b(qu, s_lut), sui);
            }
            { const float xs = X_sc256[(ulong)t0 * 8UL + (ulong)g] * vp_scale; vg.s0 = fma(dg * xs, (float)sgi.s0, vg.s0); vu.s0 = fma(du * xs, (float)sui.s0, vu.s0); }
            if (rem > 1) { const float xs = X_sc256[(ulong)t1 * 8UL + (ulong)g] * vp_scale; vg.s1 = fma(dg * xs, (float)sgi.s1, vg.s1); vu.s1 = fma(du * xs, (float)sui.s1, vu.s1); }
            if (rem > 2) { const float xs = X_sc256[(ulong)t2 * 8UL + (ulong)g] * vp_scale; vg.s2 = fma(dg * xs, (float)sgi.s2, vg.s2); vu.s2 = fma(du * xs, (float)sui.s2, vu.s2); }
            if (rem > 3) { const float xs = X_sc256[(ulong)t3 * 8UL + (ulong)g] * vp_scale; vg.s3 = fma(dg * xs, (float)sgi.s3, vg.s3); vu.s3 = fma(du * xs, (float)sui.s3, vu.s3); }
        }
        H_mid[(ulong)(p0 + bk + 0) * 512UL + (ulong)row] = xe2_silu(vg.s0) * vu.s0;
        if (rem > 1) H_mid[(ulong)(p0 + bk + 1) * 512UL + (ulong)row] = xe2_silu(vg.s1) * vu.s1;
        if (rem > 2) H_mid[(ulong)(p0 + bk + 2) * 512UL + (ulong)row] = xe2_silu(vg.s2) * vu.s2;
        if (rem > 3) H_mid[(ulong)(p0 + bk + 3) * 512UL + (ulong)row] = xe2_silu(vg.s3) * vu.s3;
    }
}
#endif // !XE2_MOD_256GRF

#ifdef XE2_MOD_256GRF
// ============================================================================
// 7c. MoE GU VQ4D-S8 3-Tier Single-Pass M=8 (mod_256grf, Verify N=5..8!)
//     Groups: (8, max_u, 1), Local: (64, 1, 1) [1 KiB SLM]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_moe_gu_vq4d_s8_dedup_m8(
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

    __local uint s_lut[256];
    {
        const uint lid = (uint)get_local_id(0);
        for (uint i = lid; i < 256u; i += 64u) {
            const uint sh = i & 15u;
            const uint sm = i >> 4;
            s_lut[i] = xe2_vq4d_pack_signed4(
                XE2_VQ4D_S8_SH[sh][0], XE2_VQ4D_S8_SH[sh][1],
                XE2_VQ4D_S8_SH[sh][2], XE2_VQ4D_S8_SH[sh][3], sm);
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
                #define XE2_S8M8_P1(QG, QU, XV) \
                    sgi = dot_acc_sat_4x8packed_ss_int(s_lut[(QG) & 0xFFu],         (XV).x, sgi); \
                    sgi = dot_acc_sat_4x8packed_ss_int(s_lut[((QG) >> 8) & 0xFFu],  (XV).y, sgi); \
                    sgi = dot_acc_sat_4x8packed_ss_int(s_lut[((QG) >> 16) & 0xFFu], (XV).z, sgi); \
                    sgi = dot_acc_sat_4x8packed_ss_int(s_lut[((QG) >> 24) & 0xFFu], (XV).w, sgi); \
                    sui = dot_acc_sat_4x8packed_ss_int(s_lut[(QU) & 0xFFu],         (XV).x, sui); \
                    sui = dot_acc_sat_4x8packed_ss_int(s_lut[((QU) >> 8) & 0xFFu],  (XV).y, sui); \
                    sui = dot_acc_sat_4x8packed_ss_int(s_lut[((QU) >> 16) & 0xFFu], (XV).z, sui); \
                    sui = dot_acc_sat_4x8packed_ss_int(s_lut[((QU) >> 24) & 0xFFu], (XV).w, sui);
                { const uint4 x = xc[0]; XE2_S8M8_P1(qg.x, qu.x, x); }
                { const uint4 x = xc[1]; XE2_S8M8_P1(qg.y, qu.y, x); }
                { const uint4 x = xc[2]; XE2_S8M8_P1(qg.z, qu.z, x); }
                { const uint4 x = xc[3]; XE2_S8M8_P1(qg.w, qu.w, x); }
                #undef XE2_S8M8_P1
            }
            const float xs = xs0[g] * vp_scale;
            vg = fma(dg * xs, (float)sgi, vg);
            vu = fma(du * xs, (float)sui, vu);
        }
        H_mid[(ulong)p0 * 512UL + (ulong)row] = xe2_silu(vg) * vu;
        return;
    }

    const __global short * X_q8s = (const __global short *)X_q8;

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
            int4 sgi = (int4)(0), sui = (int4)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int c = 0; c < 4; ++c) {
                const uint4 qg = intel_sub_group_block_read4(g_qs + (ulong)(g * 4 + c) * 64UL);
                const uint4 qu = intel_sub_group_block_read4(u_qs + (ulong)(g * 4 + c) * 64UL);
                const uint kb0 = (uint)(g * 8 + c * 2) * 16u + (uint)sgl;
                const uint kb1 = kb0 + 16u;
                const short4 a0 = (short4)(
                    X_q8s[(ulong)t0 * 1024UL + kb0], X_q8s[(ulong)t1 * 1024UL + kb0],
                    (pcnt > 2) ? X_q8s[(ulong)t2 * 1024UL + kb0] : (short)0,
                    (pcnt > 3) ? X_q8s[(ulong)t3 * 1024UL + kb0] : (short)0);
                const short4 a1 = (short4)(
                    X_q8s[(ulong)t0 * 1024UL + kb1], X_q8s[(ulong)t1 * 1024UL + kb1],
                    (pcnt > 2) ? X_q8s[(ulong)t2 * 1024UL + kb1] : (short)0,
                    (pcnt > 3) ? X_q8s[(ulong)t3 * 1024UL + kb1] : (short)0);
                sgi = intel_sub_group_i8_i8_matrix_mad_k32(a0, xe2_vq4d_s8_lo_b(qg, s_lut), sgi);
                sgi = intel_sub_group_i8_i8_matrix_mad_k32(a1, xe2_vq4d_s8_hi_b(qg, s_lut), sgi);
                sui = intel_sub_group_i8_i8_matrix_mad_k32(a0, xe2_vq4d_s8_lo_b(qu, s_lut), sui);
                sui = intel_sub_group_i8_i8_matrix_mad_k32(a1, xe2_vq4d_s8_hi_b(qu, s_lut), sui);
            }
            { const float xs = X_sc256[(ulong)t0 * 8UL + (ulong)g] * vp_scale; vg.s0 = fma(dg * xs, (float)sgi.s0, vg.s0); vu.s0 = fma(du * xs, (float)sui.s0, vu.s0); }
            { const float xs = X_sc256[(ulong)t1 * 8UL + (ulong)g] * vp_scale; vg.s1 = fma(dg * xs, (float)sgi.s1, vg.s1); vu.s1 = fma(du * xs, (float)sui.s1, vu.s1); }
            if (pcnt > 2) { const float xs = X_sc256[(ulong)t2 * 8UL + (ulong)g] * vp_scale; vg.s2 = fma(dg * xs, (float)sgi.s2, vg.s2); vu.s2 = fma(du * xs, (float)sui.s2, vu.s2); }
            if (pcnt > 3) { const float xs = X_sc256[(ulong)t3 * 8UL + (ulong)g] * vp_scale; vg.s3 = fma(dg * xs, (float)sgi.s3, vg.s3); vu.s3 = fma(du * xs, (float)sui.s3, vu.s3); }
        }
        H_mid[(ulong)(p0 + 0) * 512UL + (ulong)row] = xe2_silu(vg.s0) * vu.s0;
        H_mid[(ulong)(p0 + 1) * 512UL + (ulong)row] = xe2_silu(vg.s1) * vu.s1;
        if (pcnt > 2) H_mid[(ulong)(p0 + 2) * 512UL + (ulong)row] = xe2_silu(vg.s2) * vu.s2;
        if (pcnt > 3) H_mid[(ulong)(p0 + 3) * 512UL + (ulong)row] = xe2_silu(vg.s3) * vu.s3;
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
            int8 sgi = (int8)(0), sui = (int8)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int c = 0; c < 4; ++c) {
                const uint4 qg = intel_sub_group_block_read4(g_qs + (ulong)(g * 4 + c) * 64UL);
                const uint4 qu = intel_sub_group_block_read4(u_qs + (ulong)(g * 4 + c) * 64UL);
                const uint kb0 = (uint)(g * 8 + c * 2) * 16u + (uint)sgl;
                const uint kb1 = kb0 + 16u;
                const short8 a0 = (short8)(
                    X_q8s[(ulong)t0*1024UL+kb0],
                    (rem>1)?X_q8s[(ulong)t1*1024UL+kb0]:(short)0, (rem>2)?X_q8s[(ulong)t2*1024UL+kb0]:(short)0,
                    (rem>3)?X_q8s[(ulong)t3*1024UL+kb0]:(short)0, (rem>4)?X_q8s[(ulong)t4*1024UL+kb0]:(short)0,
                    (rem>5)?X_q8s[(ulong)t5*1024UL+kb0]:(short)0, (rem>6)?X_q8s[(ulong)t6*1024UL+kb0]:(short)0,
                    (rem>7)?X_q8s[(ulong)t7*1024UL+kb0]:(short)0);
                const short8 a1 = (short8)(
                    X_q8s[(ulong)t0*1024UL+kb1],
                    (rem>1)?X_q8s[(ulong)t1*1024UL+kb1]:(short)0, (rem>2)?X_q8s[(ulong)t2*1024UL+kb1]:(short)0,
                    (rem>3)?X_q8s[(ulong)t3*1024UL+kb1]:(short)0, (rem>4)?X_q8s[(ulong)t4*1024UL+kb1]:(short)0,
                    (rem>5)?X_q8s[(ulong)t5*1024UL+kb1]:(short)0, (rem>6)?X_q8s[(ulong)t6*1024UL+kb1]:(short)0,
                    (rem>7)?X_q8s[(ulong)t7*1024UL+kb1]:(short)0);
                sgi = intel_sub_group_i8_i8_matrix_mad_k32(a0, xe2_vq4d_s8_lo_b(qg, s_lut), sgi);
                sgi = intel_sub_group_i8_i8_matrix_mad_k32(a1, xe2_vq4d_s8_hi_b(qg, s_lut), sgi);
                sui = intel_sub_group_i8_i8_matrix_mad_k32(a0, xe2_vq4d_s8_lo_b(qu, s_lut), sui);
                sui = intel_sub_group_i8_i8_matrix_mad_k32(a1, xe2_vq4d_s8_hi_b(qu, s_lut), sui);
            }
            { const float xs=X_sc256[(ulong)t0*8UL+(ulong)g]*vp_scale; vg.s0=fma(dg*xs,(float)sgi.s0,vg.s0); vu.s0=fma(du*xs,(float)sui.s0,vu.s0); }
            if (rem>1){ const float xs=X_sc256[(ulong)t1*8UL+(ulong)g]*vp_scale; vg.s1=fma(dg*xs,(float)sgi.s1,vg.s1); vu.s1=fma(du*xs,(float)sui.s1,vu.s1); }
            if (rem>2){ const float xs=X_sc256[(ulong)t2*8UL+(ulong)g]*vp_scale; vg.s2=fma(dg*xs,(float)sgi.s2,vg.s2); vu.s2=fma(du*xs,(float)sui.s2,vu.s2); }
            if (rem>3){ const float xs=X_sc256[(ulong)t3*8UL+(ulong)g]*vp_scale; vg.s3=fma(dg*xs,(float)sgi.s3,vg.s3); vu.s3=fma(du*xs,(float)sui.s3,vu.s3); }
            if (rem>4){ const float xs=X_sc256[(ulong)t4*8UL+(ulong)g]*vp_scale; vg.s4=fma(dg*xs,(float)sgi.s4,vg.s4); vu.s4=fma(du*xs,(float)sui.s4,vu.s4); }
            if (rem>5){ const float xs=X_sc256[(ulong)t5*8UL+(ulong)g]*vp_scale; vg.s5=fma(dg*xs,(float)sgi.s5,vg.s5); vu.s5=fma(du*xs,(float)sui.s5,vu.s5); }
            if (rem>6){ const float xs=X_sc256[(ulong)t6*8UL+(ulong)g]*vp_scale; vg.s6=fma(dg*xs,(float)sgi.s6,vg.s6); vu.s6=fma(du*xs,(float)sui.s6,vu.s6); }
            if (rem>7){ const float xs=X_sc256[(ulong)t7*8UL+(ulong)g]*vp_scale; vg.s7=fma(dg*xs,(float)sgi.s7,vg.s7); vu.s7=fma(du*xs,(float)sui.s7,vu.s7); }
        }
        H_mid[(ulong)(p0+bk+0)*512UL+(ulong)row] = xe2_silu(vg.s0) * vu.s0;
        if (rem>1) H_mid[(ulong)(p0+bk+1)*512UL+(ulong)row] = xe2_silu(vg.s1) * vu.s1;
        if (rem>2) H_mid[(ulong)(p0+bk+2)*512UL+(ulong)row] = xe2_silu(vg.s2) * vu.s2;
        if (rem>3) H_mid[(ulong)(p0+bk+3)*512UL+(ulong)row] = xe2_silu(vg.s3) * vu.s3;
        if (rem>4) H_mid[(ulong)(p0+bk+4)*512UL+(ulong)row] = xe2_silu(vg.s4) * vu.s4;
        if (rem>5) H_mid[(ulong)(p0+bk+5)*512UL+(ulong)row] = xe2_silu(vg.s5) * vu.s5;
        if (rem>6) H_mid[(ulong)(p0+bk+6)*512UL+(ulong)row] = xe2_silu(vg.s6) * vu.s6;
        if (rem>7) H_mid[(ulong)(p0+bk+7)*512UL+(ulong)row] = xe2_silu(vg.s7) * vu.s7;
    }
}

// ============================================================================
// 7d. MoE GU VQ4D-S8 4-Tier Prefill M=16 (mod_256grf, N>=9!)
//     Reuses block_read4 & s_lut[256] across 16 pairs/pass when pcnt >= 9!
//     Groups: (8, max_u, 1), Local: (64, 1, 1) [1 KiB SLM]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_moe_gu_vq4d_s8_prefill_m16(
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

    __local uint s_lut[256];
    {
        const uint lid = (uint)get_local_id(0);
        for (uint i = lid; i < 256u; i += 64u) {
            const uint sh = i & 15u;
            const uint sm = i >> 4;
            s_lut[i] = xe2_vq4d_pack_signed4(
                XE2_VQ4D_S8_SH[sh][0], XE2_VQ4D_S8_SH[sh][1],
                XE2_VQ4D_S8_SH[sh][2], XE2_VQ4D_S8_SH[sh][3], sm);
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
                #define XE2_S8PF_P1(QG, QU, XV) \
                    sgi = dot_acc_sat_4x8packed_ss_int(s_lut[(QG) & 0xFFu],         (XV).x, sgi); \
                    sgi = dot_acc_sat_4x8packed_ss_int(s_lut[((QG) >> 8) & 0xFFu],  (XV).y, sgi); \
                    sgi = dot_acc_sat_4x8packed_ss_int(s_lut[((QG) >> 16) & 0xFFu], (XV).z, sgi); \
                    sgi = dot_acc_sat_4x8packed_ss_int(s_lut[((QG) >> 24) & 0xFFu], (XV).w, sgi); \
                    sui = dot_acc_sat_4x8packed_ss_int(s_lut[(QU) & 0xFFu],         (XV).x, sui); \
                    sui = dot_acc_sat_4x8packed_ss_int(s_lut[((QU) >> 8) & 0xFFu],  (XV).y, sui); \
                    sui = dot_acc_sat_4x8packed_ss_int(s_lut[((QU) >> 16) & 0xFFu], (XV).z, sui); \
                    sui = dot_acc_sat_4x8packed_ss_int(s_lut[((QU) >> 24) & 0xFFu], (XV).w, sui);
                { const uint4 x = xc[0]; XE2_S8PF_P1(qg.x, qu.x, x); }
                { const uint4 x = xc[1]; XE2_S8PF_P1(qg.y, qu.y, x); }
                { const uint4 x = xc[2]; XE2_S8PF_P1(qg.z, qu.z, x); }
                { const uint4 x = xc[3]; XE2_S8PF_P1(qg.w, qu.w, x); }
                #undef XE2_S8PF_P1
            }
            const float xs = xs0[g] * vp_scale;
            vg = fma(dg * xs, (float)sgi, vg);
            vu = fma(du * xs, (float)sui, vu);
        }
        H_mid[(ulong)p0 * 512UL + (ulong)row] = xe2_silu(vg) * vu;
        return;
    }

    const __global short * X_q8s = (const __global short *)X_q8;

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
            int4 sgi = (int4)(0), sui = (int4)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int c = 0; c < 4; ++c) {
                const uint4 qg = intel_sub_group_block_read4(g_qs + (ulong)(g * 4 + c) * 64UL);
                const uint4 qu = intel_sub_group_block_read4(u_qs + (ulong)(g * 4 + c) * 64UL);
                const uint kb0 = (uint)(g * 8 + c * 2) * 16u + (uint)sgl;
                const uint kb1 = kb0 + 16u;
                const short4 a0 = (short4)(
                    X_q8s[(ulong)t0 * 1024UL + kb0], X_q8s[(ulong)t1 * 1024UL + kb0],
                    (pcnt > 2) ? X_q8s[(ulong)t2 * 1024UL + kb0] : (short)0,
                    (pcnt > 3) ? X_q8s[(ulong)t3 * 1024UL + kb0] : (short)0);
                const short4 a1 = (short4)(
                    X_q8s[(ulong)t0 * 1024UL + kb1], X_q8s[(ulong)t1 * 1024UL + kb1],
                    (pcnt > 2) ? X_q8s[(ulong)t2 * 1024UL + kb1] : (short)0,
                    (pcnt > 3) ? X_q8s[(ulong)t3 * 1024UL + kb1] : (short)0);
                sgi = intel_sub_group_i8_i8_matrix_mad_k32(a0, xe2_vq4d_s8_lo_b(qg, s_lut), sgi);
                sgi = intel_sub_group_i8_i8_matrix_mad_k32(a1, xe2_vq4d_s8_hi_b(qg, s_lut), sgi);
                sui = intel_sub_group_i8_i8_matrix_mad_k32(a0, xe2_vq4d_s8_lo_b(qu, s_lut), sui);
                sui = intel_sub_group_i8_i8_matrix_mad_k32(a1, xe2_vq4d_s8_hi_b(qu, s_lut), sui);
            }
            { const float xs = X_sc256[(ulong)t0 * 8UL + (ulong)g] * vp_scale; vg.s0 = fma(dg * xs, (float)sgi.s0, vg.s0); vu.s0 = fma(du * xs, (float)sui.s0, vu.s0); }
            { const float xs = X_sc256[(ulong)t1 * 8UL + (ulong)g] * vp_scale; vg.s1 = fma(dg * xs, (float)sgi.s1, vg.s1); vu.s1 = fma(du * xs, (float)sui.s1, vu.s1); }
            if (pcnt > 2) { const float xs = X_sc256[(ulong)t2 * 8UL + (ulong)g] * vp_scale; vg.s2 = fma(dg * xs, (float)sgi.s2, vg.s2); vu.s2 = fma(du * xs, (float)sui.s2, vu.s2); }
            if (pcnt > 3) { const float xs = X_sc256[(ulong)t3 * 8UL + (ulong)g] * vp_scale; vg.s3 = fma(dg * xs, (float)sgi.s3, vg.s3); vu.s3 = fma(du * xs, (float)sui.s3, vu.s3); }
        }
        H_mid[(ulong)(p0 + 0) * 512UL + (ulong)row] = xe2_silu(vg.s0) * vu.s0;
        H_mid[(ulong)(p0 + 1) * 512UL + (ulong)row] = xe2_silu(vg.s1) * vu.s1;
        if (pcnt > 2) H_mid[(ulong)(p0 + 2) * 512UL + (ulong)row] = xe2_silu(vg.s2) * vu.s2;
        if (pcnt > 3) H_mid[(ulong)(p0 + 3) * 512UL + (ulong)row] = xe2_silu(vg.s3) * vu.s3;
        return;
    }

    if (pcnt <= 8) {
        const int t0 = pair_tok[p0 + 0];
        const int t1 = pair_tok[p0 + 1];
        const int t2 = pair_tok[p0 + 2];
        const int t3 = pair_tok[p0 + 3];
        const int t4 = pair_tok[p0 + 4];
        const int t5 = (pcnt > 5) ? pair_tok[p0 + 5] : t0;
        const int t6 = (pcnt > 6) ? pair_tok[p0 + 6] : t0;
        const int t7 = (pcnt > 7) ? pair_tok[p0 + 7] : t0;
        float8 vg = (float8)(0.0f), vu = (float8)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int g = 0; g < 8; ++g) {
            const float dg = convert_float(g_sc[g * 16]);
            const float du = convert_float(u_sc[g * 16]);
            int8 sgi = (int8)(0), sui = (int8)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int c = 0; c < 4; ++c) {
                const uint4 qg = intel_sub_group_block_read4(g_qs + (ulong)(g * 4 + c) * 64UL);
                const uint4 qu = intel_sub_group_block_read4(u_qs + (ulong)(g * 4 + c) * 64UL);
                const uint kb0 = (uint)(g * 8 + c * 2) * 16u + (uint)sgl;
                const uint kb1 = kb0 + 16u;
                const short8 a0 = (short8)(
                    X_q8s[(ulong)t0*1024UL+kb0], X_q8s[(ulong)t1*1024UL+kb0],
                    X_q8s[(ulong)t2*1024UL+kb0], X_q8s[(ulong)t3*1024UL+kb0],
                    X_q8s[(ulong)t4*1024UL+kb0],
                    (pcnt>5)?X_q8s[(ulong)t5*1024UL+kb0]:(short)0,
                    (pcnt>6)?X_q8s[(ulong)t6*1024UL+kb0]:(short)0,
                    (pcnt>7)?X_q8s[(ulong)t7*1024UL+kb0]:(short)0);
                const short8 a1 = (short8)(
                    X_q8s[(ulong)t0*1024UL+kb1], X_q8s[(ulong)t1*1024UL+kb1],
                    X_q8s[(ulong)t2*1024UL+kb1], X_q8s[(ulong)t3*1024UL+kb1],
                    X_q8s[(ulong)t4*1024UL+kb1],
                    (pcnt>5)?X_q8s[(ulong)t5*1024UL+kb1]:(short)0,
                    (pcnt>6)?X_q8s[(ulong)t6*1024UL+kb1]:(short)0,
                    (pcnt>7)?X_q8s[(ulong)t7*1024UL+kb1]:(short)0);
                sgi = intel_sub_group_i8_i8_matrix_mad_k32(a0, xe2_vq4d_s8_lo_b(qg, s_lut), sgi);
                sgi = intel_sub_group_i8_i8_matrix_mad_k32(a1, xe2_vq4d_s8_hi_b(qg, s_lut), sgi);
                sui = intel_sub_group_i8_i8_matrix_mad_k32(a0, xe2_vq4d_s8_lo_b(qu, s_lut), sui);
                sui = intel_sub_group_i8_i8_matrix_mad_k32(a1, xe2_vq4d_s8_hi_b(qu, s_lut), sui);
            }
            { const float xs=X_sc256[(ulong)t0*8UL+(ulong)g]*vp_scale; vg.s0=fma(dg*xs,(float)sgi.s0,vg.s0); vu.s0=fma(du*xs,(float)sui.s0,vu.s0); }
            { const float xs=X_sc256[(ulong)t1*8UL+(ulong)g]*vp_scale; vg.s1=fma(dg*xs,(float)sgi.s1,vg.s1); vu.s1=fma(du*xs,(float)sui.s1,vu.s1); }
            { const float xs=X_sc256[(ulong)t2*8UL+(ulong)g]*vp_scale; vg.s2=fma(dg*xs,(float)sgi.s2,vg.s2); vu.s2=fma(du*xs,(float)sui.s2,vu.s2); }
            { const float xs=X_sc256[(ulong)t3*8UL+(ulong)g]*vp_scale; vg.s3=fma(dg*xs,(float)sgi.s3,vg.s3); vu.s3=fma(du*xs,(float)sui.s3,vu.s3); }
            { const float xs=X_sc256[(ulong)t4*8UL+(ulong)g]*vp_scale; vg.s4=fma(dg*xs,(float)sgi.s4,vg.s4); vu.s4=fma(du*xs,(float)sui.s4,vu.s4); }
            if (pcnt>5){ const float xs=X_sc256[(ulong)t5*8UL+(ulong)g]*vp_scale; vg.s5=fma(dg*xs,(float)sgi.s5,vg.s5); vu.s5=fma(du*xs,(float)sui.s5,vu.s5); }
            if (pcnt>6){ const float xs=X_sc256[(ulong)t6*8UL+(ulong)g]*vp_scale; vg.s6=fma(dg*xs,(float)sgi.s6,vg.s6); vu.s6=fma(du*xs,(float)sui.s6,vu.s6); }
            if (pcnt>7){ const float xs=X_sc256[(ulong)t7*8UL+(ulong)g]*vp_scale; vg.s7=fma(dg*xs,(float)sgi.s7,vg.s7); vu.s7=fma(du*xs,(float)sui.s7,vu.s7); }
        }
        H_mid[(ulong)(p0+0)*512UL+(ulong)row] = xe2_silu(vg.s0) * vu.s0;
        H_mid[(ulong)(p0+1)*512UL+(ulong)row] = xe2_silu(vg.s1) * vu.s1;
        H_mid[(ulong)(p0+2)*512UL+(ulong)row] = xe2_silu(vg.s2) * vu.s2;
        H_mid[(ulong)(p0+3)*512UL+(ulong)row] = xe2_silu(vg.s3) * vu.s3;
        H_mid[(ulong)(p0+4)*512UL+(ulong)row] = xe2_silu(vg.s4) * vu.s4;
        if (pcnt>5) H_mid[(ulong)(p0+5)*512UL+(ulong)row] = xe2_silu(vg.s5) * vu.s5;
        if (pcnt>6) H_mid[(ulong)(p0+6)*512UL+(ulong)row] = xe2_silu(vg.s6) * vu.s6;
        if (pcnt>7) H_mid[(ulong)(p0+7)*512UL+(ulong)row] = xe2_silu(vg.s7) * vu.s7;
        return;
    }

    // Tier 4: pcnt >= 9 -> bk += 16 dual-M=8 reusing block_read4 & s_lut[256] across 16 pairs!
    for (int bk = 0; bk < pcnt; bk += 16) {
        const int rem = pcnt - bk;
        const int t0  = pair_tok[p0 + bk + 0];
        const int t1  = (rem >  1) ? pair_tok[p0 + bk +  1] : t0;
        const int t2  = (rem >  2) ? pair_tok[p0 + bk +  2] : t0;
        const int t3  = (rem >  3) ? pair_tok[p0 + bk +  3] : t0;
        const int t4  = (rem >  4) ? pair_tok[p0 + bk +  4] : t0;
        const int t5  = (rem >  5) ? pair_tok[p0 + bk +  5] : t0;
        const int t6  = (rem >  6) ? pair_tok[p0 + bk +  6] : t0;
        const int t7  = (rem >  7) ? pair_tok[p0 + bk +  7] : t0;
        const int t8  = (rem >  8) ? pair_tok[p0 + bk +  8] : t0;
        const int t9  = (rem >  9) ? pair_tok[p0 + bk +  9] : t0;
        const int t10 = (rem > 10) ? pair_tok[p0 + bk + 10] : t0;
        const int t11 = (rem > 11) ? pair_tok[p0 + bk + 11] : t0;
        const int t12 = (rem > 12) ? pair_tok[p0 + bk + 12] : t0;
        const int t13 = (rem > 13) ? pair_tok[p0 + bk + 13] : t0;
        const int t14 = (rem > 14) ? pair_tok[p0 + bk + 14] : t0;
        const int t15 = (rem > 15) ? pair_tok[p0 + bk + 15] : t0;

        float8 vg0 = (float8)(0.0f), vu0 = (float8)(0.0f);
        float8 vg1 = (float8)(0.0f), vu1 = (float8)(0.0f);

        __attribute__((opencl_unroll_hint(1)))
        for (int g = 0; g < 8; ++g) {
            const float dg = convert_float(g_sc[g * 16]);
            const float du = convert_float(u_sc[g * 16]);
            int8 sgi0 = (int8)(0), sui0 = (int8)(0);
            int8 sgi1 = (int8)(0), sui1 = (int8)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int c = 0; c < 4; ++c) {
                const uint4 qg = intel_sub_group_block_read4(g_qs + (ulong)(g * 4 + c) * 64UL);
                const uint4 qu = intel_sub_group_block_read4(u_qs + (ulong)(g * 4 + c) * 64UL);
                const uint kb0 = (uint)(g * 8 + c * 2) * 16u + (uint)sgl;
                const uint kb1 = kb0 + 16u;
                {
                    const short8 a_lo = (short8)(
                        X_q8s[(ulong)t0*1024UL+kb0], (rem>1)?X_q8s[(ulong)t1*1024UL+kb0]:(short)0,
                        (rem>2)?X_q8s[(ulong)t2*1024UL+kb0]:(short)0, (rem>3)?X_q8s[(ulong)t3*1024UL+kb0]:(short)0,
                        (rem>4)?X_q8s[(ulong)t4*1024UL+kb0]:(short)0, (rem>5)?X_q8s[(ulong)t5*1024UL+kb0]:(short)0,
                        (rem>6)?X_q8s[(ulong)t6*1024UL+kb0]:(short)0, (rem>7)?X_q8s[(ulong)t7*1024UL+kb0]:(short)0);
                    const short8 a_hi = (short8)(
                        (rem> 8)?X_q8s[(ulong)t8 *1024UL+kb0]:(short)0, (rem> 9)?X_q8s[(ulong)t9 *1024UL+kb0]:(short)0,
                        (rem>10)?X_q8s[(ulong)t10*1024UL+kb0]:(short)0, (rem>11)?X_q8s[(ulong)t11*1024UL+kb0]:(short)0,
                        (rem>12)?X_q8s[(ulong)t12*1024UL+kb0]:(short)0, (rem>13)?X_q8s[(ulong)t13*1024UL+kb0]:(short)0,
                        (rem>14)?X_q8s[(ulong)t14*1024UL+kb0]:(short)0, (rem>15)?X_q8s[(ulong)t15*1024UL+kb0]:(short)0);
                    const int8 bg = xe2_vq4d_s8_lo_b(qg, s_lut);
                    sgi0 = intel_sub_group_i8_i8_matrix_mad_k32(a_lo, bg, sgi0);
                    sgi1 = intel_sub_group_i8_i8_matrix_mad_k32(a_hi, bg, sgi1);
                    const int8 bu = xe2_vq4d_s8_lo_b(qu, s_lut);
                    sui0 = intel_sub_group_i8_i8_matrix_mad_k32(a_lo, bu, sui0);
                    sui1 = intel_sub_group_i8_i8_matrix_mad_k32(a_hi, bu, sui1);
                }
                {
                    const short8 a_lo = (short8)(
                        X_q8s[(ulong)t0*1024UL+kb1], (rem>1)?X_q8s[(ulong)t1*1024UL+kb1]:(short)0,
                        (rem>2)?X_q8s[(ulong)t2*1024UL+kb1]:(short)0, (rem>3)?X_q8s[(ulong)t3*1024UL+kb1]:(short)0,
                        (rem>4)?X_q8s[(ulong)t4*1024UL+kb1]:(short)0, (rem>5)?X_q8s[(ulong)t5*1024UL+kb1]:(short)0,
                        (rem>6)?X_q8s[(ulong)t6*1024UL+kb1]:(short)0, (rem>7)?X_q8s[(ulong)t7*1024UL+kb1]:(short)0);
                    const short8 a_hi = (short8)(
                        (rem> 8)?X_q8s[(ulong)t8 *1024UL+kb1]:(short)0, (rem> 9)?X_q8s[(ulong)t9 *1024UL+kb1]:(short)0,
                        (rem>10)?X_q8s[(ulong)t10*1024UL+kb1]:(short)0, (rem>11)?X_q8s[(ulong)t11*1024UL+kb1]:(short)0,
                        (rem>12)?X_q8s[(ulong)t12*1024UL+kb1]:(short)0, (rem>13)?X_q8s[(ulong)t13*1024UL+kb1]:(short)0,
                        (rem>14)?X_q8s[(ulong)t14*1024UL+kb1]:(short)0, (rem>15)?X_q8s[(ulong)t15*1024UL+kb1]:(short)0);
                    const int8 bg = xe2_vq4d_s8_hi_b(qg, s_lut);
                    sgi0 = intel_sub_group_i8_i8_matrix_mad_k32(a_lo, bg, sgi0);
                    sgi1 = intel_sub_group_i8_i8_matrix_mad_k32(a_hi, bg, sgi1);
                    const int8 bu = xe2_vq4d_s8_hi_b(qu, s_lut);
                    sui0 = intel_sub_group_i8_i8_matrix_mad_k32(a_lo, bu, sui0);
                    sui1 = intel_sub_group_i8_i8_matrix_mad_k32(a_hi, bu, sui1);
                }
            }
            { const float xs=X_sc256[(ulong)t0*8UL+(ulong)g]*vp_scale; vg0.s0=fma(dg*xs,(float)sgi0.s0,vg0.s0); vu0.s0=fma(du*xs,(float)sui0.s0,vu0.s0); }
            if (rem> 1){ const float xs=X_sc256[(ulong)t1 *8UL+(ulong)g]*vp_scale; vg0.s1=fma(dg*xs,(float)sgi0.s1,vg0.s1); vu0.s1=fma(du*xs,(float)sui0.s1,vu0.s1); }
            if (rem> 2){ const float xs=X_sc256[(ulong)t2 *8UL+(ulong)g]*vp_scale; vg0.s2=fma(dg*xs,(float)sgi0.s2,vg0.s2); vu0.s2=fma(du*xs,(float)sui0.s2,vu0.s2); }
            if (rem> 3){ const float xs=X_sc256[(ulong)t3 *8UL+(ulong)g]*vp_scale; vg0.s3=fma(dg*xs,(float)sgi0.s3,vg0.s3); vu0.s3=fma(du*xs,(float)sui0.s3,vu0.s3); }
            if (rem> 4){ const float xs=X_sc256[(ulong)t4 *8UL+(ulong)g]*vp_scale; vg0.s4=fma(dg*xs,(float)sgi0.s4,vg0.s4); vu0.s4=fma(du*xs,(float)sui0.s4,vu0.s4); }
            if (rem> 5){ const float xs=X_sc256[(ulong)t5 *8UL+(ulong)g]*vp_scale; vg0.s5=fma(dg*xs,(float)sgi0.s5,vg0.s5); vu0.s5=fma(du*xs,(float)sui0.s5,vu0.s5); }
            if (rem> 6){ const float xs=X_sc256[(ulong)t6 *8UL+(ulong)g]*vp_scale; vg0.s6=fma(dg*xs,(float)sgi0.s6,vg0.s6); vu0.s6=fma(du*xs,(float)sui0.s6,vu0.s6); }
            if (rem> 7){ const float xs=X_sc256[(ulong)t7 *8UL+(ulong)g]*vp_scale; vg0.s7=fma(dg*xs,(float)sgi0.s7,vg0.s7); vu0.s7=fma(du*xs,(float)sui0.s7,vu0.s7); }
            if (rem> 8){ const float xs=X_sc256[(ulong)t8 *8UL+(ulong)g]*vp_scale; vg1.s0=fma(dg*xs,(float)sgi1.s0,vg1.s0); vu1.s0=fma(du*xs,(float)sui1.s0,vu1.s0); }
            if (rem> 9){ const float xs=X_sc256[(ulong)t9 *8UL+(ulong)g]*vp_scale; vg1.s1=fma(dg*xs,(float)sgi1.s1,vg1.s1); vu1.s1=fma(du*xs,(float)sui1.s1,vu1.s1); }
            if (rem>10){ const float xs=X_sc256[(ulong)t10*8UL+(ulong)g]*vp_scale; vg1.s2=fma(dg*xs,(float)sgi1.s2,vg1.s2); vu1.s2=fma(du*xs,(float)sui1.s2,vu1.s2); }
            if (rem>11){ const float xs=X_sc256[(ulong)t11*8UL+(ulong)g]*vp_scale; vg1.s3=fma(dg*xs,(float)sgi1.s3,vg1.s3); vu1.s3=fma(du*xs,(float)sui1.s3,vu1.s3); }
            if (rem>12){ const float xs=X_sc256[(ulong)t12*8UL+(ulong)g]*vp_scale; vg1.s4=fma(dg*xs,(float)sgi1.s4,vg1.s4); vu1.s4=fma(du*xs,(float)sui1.s4,vu1.s4); }
            if (rem>13){ const float xs=X_sc256[(ulong)t13*8UL+(ulong)g]*vp_scale; vg1.s5=fma(dg*xs,(float)sgi1.s5,vg1.s5); vu1.s5=fma(du*xs,(float)sui1.s5,vu1.s5); }
            if (rem>14){ const float xs=X_sc256[(ulong)t14*8UL+(ulong)g]*vp_scale; vg1.s6=fma(dg*xs,(float)sgi1.s6,vg1.s6); vu1.s6=fma(du*xs,(float)sui1.s6,vu1.s6); }
            if (rem>15){ const float xs=X_sc256[(ulong)t15*8UL+(ulong)g]*vp_scale; vg1.s7=fma(dg*xs,(float)sgi1.s7,vg1.s7); vu1.s7=fma(du*xs,(float)sui1.s7,vu1.s7); }
        }
        H_mid[(ulong)(p0+bk+ 0)*512UL+(ulong)row] = xe2_silu(vg0.s0) * vu0.s0;
        if (rem> 1) H_mid[(ulong)(p0+bk+ 1)*512UL+(ulong)row] = xe2_silu(vg0.s1) * vu0.s1;
        if (rem> 2) H_mid[(ulong)(p0+bk+ 2)*512UL+(ulong)row] = xe2_silu(vg0.s2) * vu0.s2;
        if (rem> 3) H_mid[(ulong)(p0+bk+ 3)*512UL+(ulong)row] = xe2_silu(vg0.s3) * vu0.s3;
        if (rem> 4) H_mid[(ulong)(p0+bk+ 4)*512UL+(ulong)row] = xe2_silu(vg0.s4) * vu0.s4;
        if (rem> 5) H_mid[(ulong)(p0+bk+ 5)*512UL+(ulong)row] = xe2_silu(vg0.s5) * vu0.s5;
        if (rem> 6) H_mid[(ulong)(p0+bk+ 6)*512UL+(ulong)row] = xe2_silu(vg0.s6) * vu0.s6;
        if (rem> 7) H_mid[(ulong)(p0+bk+ 7)*512UL+(ulong)row] = xe2_silu(vg0.s7) * vu0.s7;
        if (rem> 8) H_mid[(ulong)(p0+bk+ 8)*512UL+(ulong)row] = xe2_silu(vg1.s0) * vu1.s0;
        if (rem> 9) H_mid[(ulong)(p0+bk+ 9)*512UL+(ulong)row] = xe2_silu(vg1.s1) * vu1.s1;
        if (rem>10) H_mid[(ulong)(p0+bk+10)*512UL+(ulong)row] = xe2_silu(vg1.s2) * vu1.s2;
        if (rem>11) H_mid[(ulong)(p0+bk+11)*512UL+(ulong)row] = xe2_silu(vg1.s3) * vu1.s3;
        if (rem>12) H_mid[(ulong)(p0+bk+12)*512UL+(ulong)row] = xe2_silu(vg1.s4) * vu1.s4;
        if (rem>13) H_mid[(ulong)(p0+bk+13)*512UL+(ulong)row] = xe2_silu(vg1.s5) * vu1.s5;
        if (rem>14) H_mid[(ulong)(p0+bk+14)*512UL+(ulong)row] = xe2_silu(vg1.s6) * vu1.s6;
        if (rem>15) H_mid[(ulong)(p0+bk+15)*512UL+(ulong)row] = xe2_silu(vg1.s7) * vu1.s7;
    }
}
#endif // XE2_MOD_256GRF

// ============================================================================
// 7e. MoE GU VQ4D-S10 (dtype=25, L26..39, STRICTLY mod_128grf for N=1..8!)
//     4 KiB s_lut[1024] SLM, sequential gate/up scopes -> ~68 GRFs, 8 thr/XVE!
//     Groups: (8, max_u, 1), Local: (64, 1, 1)
// ============================================================================
#ifndef XE2_MOD_256GRF
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_moe_gu_vq4d_s10_dedup_m8(
        const __global uchar * restrict W_gu,          // [256 * 671,744 B] 16-lane SoA (4+1)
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

    __local uint s_lut[1024]; // 4096 B SLM
    {
        const uint lid = (uint)get_local_id(0);
        for (uint i = lid; i < 1024u; i += 64u) {
            const uint sh = i & 63u;
            const uint sm = i >> 6;
            s_lut[i] = xe2_vq4d_pack_signed4(
                XE2_VQ4D_S10_SH[sh][0], XE2_VQ4D_S10_SH[sh][1],
                XE2_VQ4D_S10_SH[sh][2], XE2_VQ4D_S10_SH[sh][3], sm);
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
                const __global uint4 * xc = xt0 + g * 16 + c * 4;
                #define XE2_S10_DP4A_1(QLO, QHI, ACC) \
                    { \
                        const uint4 x0 = xc[0]; \
                        ACC = dot_acc_sat_4x8packed_ss_int(s_lut[( (QLO).x        & 0xFFu) | (( (QHI)        & 3u) << 8)], x0.x, ACC); \
                        ACC = dot_acc_sat_4x8packed_ss_int(s_lut[(((QLO).x >>  8) & 0xFFu) | ((((QHI) >>  2) & 3u) << 8)], x0.y, ACC); \
                        ACC = dot_acc_sat_4x8packed_ss_int(s_lut[(((QLO).x >> 16) & 0xFFu) | ((((QHI) >>  4) & 3u) << 8)], x0.z, ACC); \
                        ACC = dot_acc_sat_4x8packed_ss_int(s_lut[(((QLO).x >> 24) & 0xFFu) | ((((QHI) >>  6) & 3u) << 8)], x0.w, ACC); \
                        const uint4 x1 = xc[1]; \
                        ACC = dot_acc_sat_4x8packed_ss_int(s_lut[( (QLO).y        & 0xFFu) | ((((QHI) >>  8) & 3u) << 8)], x1.x, ACC); \
                        ACC = dot_acc_sat_4x8packed_ss_int(s_lut[(((QLO).y >>  8) & 0xFFu) | ((((QHI) >> 10) & 3u) << 8)], x1.y, ACC); \
                        ACC = dot_acc_sat_4x8packed_ss_int(s_lut[(((QLO).y >> 16) & 0xFFu) | ((((QHI) >> 12) & 3u) << 8)], x1.z, ACC); \
                        ACC = dot_acc_sat_4x8packed_ss_int(s_lut[(((QLO).y >> 24) & 0xFFu) | ((((QHI) >> 14) & 3u) << 8)], x1.w, ACC); \
                        const uint4 x2 = xc[2]; \
                        ACC = dot_acc_sat_4x8packed_ss_int(s_lut[( (QLO).z        & 0xFFu) | ((((QHI) >> 16) & 3u) << 8)], x2.x, ACC); \
                        ACC = dot_acc_sat_4x8packed_ss_int(s_lut[(((QLO).z >>  8) & 0xFFu) | ((((QHI) >> 18) & 3u) << 8)], x2.y, ACC); \
                        ACC = dot_acc_sat_4x8packed_ss_int(s_lut[(((QLO).z >> 16) & 0xFFu) | ((((QHI) >> 20) & 3u) << 8)], x2.z, ACC); \
                        ACC = dot_acc_sat_4x8packed_ss_int(s_lut[(((QLO).z >> 24) & 0xFFu) | ((((QHI) >> 22) & 3u) << 8)], x2.w, ACC); \
                        const uint4 x3 = xc[3]; \
                        ACC = dot_acc_sat_4x8packed_ss_int(s_lut[( (QLO).w        & 0xFFu) | ((((QHI) >> 24) & 3u) << 8)], x3.x, ACC); \
                        ACC = dot_acc_sat_4x8packed_ss_int(s_lut[(((QLO).w >>  8) & 0xFFu) | ((((QHI) >> 26) & 3u) << 8)], x3.y, ACC); \
                        ACC = dot_acc_sat_4x8packed_ss_int(s_lut[(((QLO).w >> 16) & 0xFFu) | ((((QHI) >> 28) & 3u) << 8)], x3.z, ACC); \
                        ACC = dot_acc_sat_4x8packed_ss_int(s_lut[(((QLO).w >> 24) & 0xFFu) | ((((QHI) >> 30) & 3u) << 8)], x3.w, ACC); \
                    }
                {
                    const __global uint * gp = g_qs + (ulong)(g * 4 + c) * 80UL;
                    const uint4 qlo = intel_sub_group_block_read4(gp);
                    const uint  qhi = intel_sub_group_block_read(gp + 64UL);
                    XE2_S10_DP4A_1(qlo, qhi, sgi);
                }
                {
                    const __global uint * up = u_qs + (ulong)(g * 4 + c) * 80UL;
                    const uint4 qlo = intel_sub_group_block_read4(up);
                    const uint  qhi = intel_sub_group_block_read(up + 64UL);
                    XE2_S10_DP4A_1(qlo, qhi, sui);
                }
                #undef XE2_S10_DP4A_1
            }
            const float xs = xs0[g] * vp_scale;
            vg = fma(dg * xs, (float)sgi, vg);
            vu = fma(du * xs, (float)sui, vu);
        }
        H_mid[(ulong)p0 * 512UL + (ulong)row] = xe2_silu(vg) * vu;
        return;
    }

    const __global short * X_q8s = (const __global short *)X_q8;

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
            int4 sgi = (int4)(0), sui = (int4)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int c = 0; c < 4; ++c) {
                const uint kb0 = (uint)(g * 8 + c * 2) * 16u + (uint)sgl;
                const uint kb1 = kb0 + 16u;
                const short4 a0 = (short4)(
                    X_q8s[(ulong)t0 * 1024UL + kb0], X_q8s[(ulong)t1 * 1024UL + kb0],
                    (pcnt > 2) ? X_q8s[(ulong)t2 * 1024UL + kb0] : (short)0,
                    (pcnt > 3) ? X_q8s[(ulong)t3 * 1024UL + kb0] : (short)0);
                const short4 a1 = (short4)(
                    X_q8s[(ulong)t0 * 1024UL + kb1], X_q8s[(ulong)t1 * 1024UL + kb1],
                    (pcnt > 2) ? X_q8s[(ulong)t2 * 1024UL + kb1] : (short)0,
                    (pcnt > 3) ? X_q8s[(ulong)t3 * 1024UL + kb1] : (short)0);
                {
                    const __global uint * gp = g_qs + (ulong)(g * 4 + c) * 80UL;
                    const uint4 qlo = intel_sub_group_block_read4(gp);
                    const uint  qhi = intel_sub_group_block_read(gp + 64UL);
                    sgi = intel_sub_group_i8_i8_matrix_mad_k32(a0, xe2_vq4d_s10_lo_b(qlo, qhi, s_lut), sgi);
                    sgi = intel_sub_group_i8_i8_matrix_mad_k32(a1, xe2_vq4d_s10_hi_b(qlo, qhi, s_lut), sgi);
                }
                {
                    const __global uint * up = u_qs + (ulong)(g * 4 + c) * 80UL;
                    const uint4 qlo = intel_sub_group_block_read4(up);
                    const uint  qhi = intel_sub_group_block_read(up + 64UL);
                    sui = intel_sub_group_i8_i8_matrix_mad_k32(a0, xe2_vq4d_s10_lo_b(qlo, qhi, s_lut), sui);
                    sui = intel_sub_group_i8_i8_matrix_mad_k32(a1, xe2_vq4d_s10_hi_b(qlo, qhi, s_lut), sui);
                }
            }
            { const float xs = X_sc256[(ulong)t0 * 8UL + (ulong)g] * vp_scale; vg.s0 = fma(dg * xs, (float)sgi.s0, vg.s0); vu.s0 = fma(du * xs, (float)sui.s0, vu.s0); }
            { const float xs = X_sc256[(ulong)t1 * 8UL + (ulong)g] * vp_scale; vg.s1 = fma(dg * xs, (float)sgi.s1, vg.s1); vu.s1 = fma(du * xs, (float)sui.s1, vu.s1); }
            if (pcnt > 2) { const float xs = X_sc256[(ulong)t2 * 8UL + (ulong)g] * vp_scale; vg.s2 = fma(dg * xs, (float)sgi.s2, vg.s2); vu.s2 = fma(du * xs, (float)sui.s2, vu.s2); }
            if (pcnt > 3) { const float xs = X_sc256[(ulong)t3 * 8UL + (ulong)g] * vp_scale; vg.s3 = fma(dg * xs, (float)sgi.s3, vg.s3); vu.s3 = fma(du * xs, (float)sui.s3, vu.s3); }
        }
        H_mid[(ulong)(p0 + 0) * 512UL + (ulong)row] = xe2_silu(vg.s0) * vu.s0;
        H_mid[(ulong)(p0 + 1) * 512UL + (ulong)row] = xe2_silu(vg.s1) * vu.s1;
        if (pcnt > 2) H_mid[(ulong)(p0 + 2) * 512UL + (ulong)row] = xe2_silu(vg.s2) * vu.s2;
        if (pcnt > 3) H_mid[(ulong)(p0 + 3) * 512UL + (ulong)row] = xe2_silu(vg.s3) * vu.s3;
        return;
    }

    // Tier 3: pcnt >= 5 -> M=8 XMX DPAS in mod_128grf (serialized a0/a1 & gate/up scopes -> ~68 GRFs!)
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
            int8 sgi = (int8)(0), sui = (int8)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int c = 0; c < 4; ++c) {
                const uint kb0 = (uint)(g * 8 + c * 2) * 16u + (uint)sgl;
                const uint kb1 = kb0 + 16u;
                {
                    const __global uint * gp = g_qs + (ulong)(g * 4 + c) * 80UL;
                    const uint4 qlo = intel_sub_group_block_read4(gp);
                    const uint  qhi = intel_sub_group_block_read(gp + 64UL);
                    {
                        const short8 a0 = (short8)(
                            X_q8s[(ulong)t0*1024UL+kb0], (rem>1)?X_q8s[(ulong)t1*1024UL+kb0]:(short)0,
                            (rem>2)?X_q8s[(ulong)t2*1024UL+kb0]:(short)0, (rem>3)?X_q8s[(ulong)t3*1024UL+kb0]:(short)0,
                            (rem>4)?X_q8s[(ulong)t4*1024UL+kb0]:(short)0, (rem>5)?X_q8s[(ulong)t5*1024UL+kb0]:(short)0,
                            (rem>6)?X_q8s[(ulong)t6*1024UL+kb0]:(short)0, (rem>7)?X_q8s[(ulong)t7*1024UL+kb0]:(short)0);
                        sgi = intel_sub_group_i8_i8_matrix_mad_k32(a0, xe2_vq4d_s10_lo_b(qlo, qhi, s_lut), sgi);
                    }
                    {
                        const short8 a1 = (short8)(
                            X_q8s[(ulong)t0*1024UL+kb1], (rem>1)?X_q8s[(ulong)t1*1024UL+kb1]:(short)0,
                            (rem>2)?X_q8s[(ulong)t2*1024UL+kb1]:(short)0, (rem>3)?X_q8s[(ulong)t3*1024UL+kb1]:(short)0,
                            (rem>4)?X_q8s[(ulong)t4*1024UL+kb1]:(short)0, (rem>5)?X_q8s[(ulong)t5*1024UL+kb1]:(short)0,
                            (rem>6)?X_q8s[(ulong)t6*1024UL+kb1]:(short)0, (rem>7)?X_q8s[(ulong)t7*1024UL+kb1]:(short)0);
                        sgi = intel_sub_group_i8_i8_matrix_mad_k32(a1, xe2_vq4d_s10_hi_b(qlo, qhi, s_lut), sgi);
                    }
                }
                {
                    const __global uint * up = u_qs + (ulong)(g * 4 + c) * 80UL;
                    const uint4 qlo = intel_sub_group_block_read4(up);
                    const uint  qhi = intel_sub_group_block_read(up + 64UL);
                    {
                        const short8 a0 = (short8)(
                            X_q8s[(ulong)t0*1024UL+kb0], (rem>1)?X_q8s[(ulong)t1*1024UL+kb0]:(short)0,
                            (rem>2)?X_q8s[(ulong)t2*1024UL+kb0]:(short)0, (rem>3)?X_q8s[(ulong)t3*1024UL+kb0]:(short)0,
                            (rem>4)?X_q8s[(ulong)t4*1024UL+kb0]:(short)0, (rem>5)?X_q8s[(ulong)t5*1024UL+kb0]:(short)0,
                            (rem>6)?X_q8s[(ulong)t6*1024UL+kb0]:(short)0, (rem>7)?X_q8s[(ulong)t7*1024UL+kb0]:(short)0);
                        sui = intel_sub_group_i8_i8_matrix_mad_k32(a0, xe2_vq4d_s10_lo_b(qlo, qhi, s_lut), sui);
                    }
                    {
                        const short8 a1 = (short8)(
                            X_q8s[(ulong)t0*1024UL+kb1], (rem>1)?X_q8s[(ulong)t1*1024UL+kb1]:(short)0,
                            (rem>2)?X_q8s[(ulong)t2*1024UL+kb1]:(short)0, (rem>3)?X_q8s[(ulong)t3*1024UL+kb1]:(short)0,
                            (rem>4)?X_q8s[(ulong)t4*1024UL+kb1]:(short)0, (rem>5)?X_q8s[(ulong)t5*1024UL+kb1]:(short)0,
                            (rem>6)?X_q8s[(ulong)t6*1024UL+kb1]:(short)0, (rem>7)?X_q8s[(ulong)t7*1024UL+kb1]:(short)0);
                        sui = intel_sub_group_i8_i8_matrix_mad_k32(a1, xe2_vq4d_s10_hi_b(qlo, qhi, s_lut), sui);
                    }
                }
            }
            { const float xs=X_sc256[(ulong)t0*8UL+(ulong)g]*vp_scale; vg.s0=fma(dg*xs,(float)sgi.s0,vg.s0); vu.s0=fma(du*xs,(float)sui.s0,vu.s0); }
            if (rem>1){ const float xs=X_sc256[(ulong)t1*8UL+(ulong)g]*vp_scale; vg.s1=fma(dg*xs,(float)sgi.s1,vg.s1); vu.s1=fma(du*xs,(float)sui.s1,vu.s1); }
            if (rem>2){ const float xs=X_sc256[(ulong)t2*8UL+(ulong)g]*vp_scale; vg.s2=fma(dg*xs,(float)sgi.s2,vg.s2); vu.s2=fma(du*xs,(float)sui.s2,vu.s2); }
            if (rem>3){ const float xs=X_sc256[(ulong)t3*8UL+(ulong)g]*vp_scale; vg.s3=fma(dg*xs,(float)sgi.s3,vg.s3); vu.s3=fma(du*xs,(float)sui.s3,vu.s3); }
            if (rem>4){ const float xs=X_sc256[(ulong)t4*8UL+(ulong)g]*vp_scale; vg.s4=fma(dg*xs,(float)sgi.s4,vg.s4); vu.s4=fma(du*xs,(float)sui.s4,vu.s4); }
            if (rem>5){ const float xs=X_sc256[(ulong)t5*8UL+(ulong)g]*vp_scale; vg.s5=fma(dg*xs,(float)sgi.s5,vg.s5); vu.s5=fma(du*xs,(float)sui.s5,vu.s5); }
            if (rem>6){ const float xs=X_sc256[(ulong)t6*8UL+(ulong)g]*vp_scale; vg.s6=fma(dg*xs,(float)sgi.s6,vg.s6); vu.s6=fma(du*xs,(float)sui.s6,vu.s6); }
            if (rem>7){ const float xs=X_sc256[(ulong)t7*8UL+(ulong)g]*vp_scale; vg.s7=fma(dg*xs,(float)sgi.s7,vg.s7); vu.s7=fma(du*xs,(float)sui.s7,vu.s7); }
        }
        H_mid[(ulong)(p0+bk+0)*512UL+(ulong)row] = xe2_silu(vg.s0) * vu.s0;
        if (rem>1) H_mid[(ulong)(p0+bk+1)*512UL+(ulong)row] = xe2_silu(vg.s1) * vu.s1;
        if (rem>2) H_mid[(ulong)(p0+bk+2)*512UL+(ulong)row] = xe2_silu(vg.s2) * vu.s2;
        if (rem>3) H_mid[(ulong)(p0+bk+3)*512UL+(ulong)row] = xe2_silu(vg.s3) * vu.s3;
        if (rem>4) H_mid[(ulong)(p0+bk+4)*512UL+(ulong)row] = xe2_silu(vg.s4) * vu.s4;
        if (rem>5) H_mid[(ulong)(p0+bk+5)*512UL+(ulong)row] = xe2_silu(vg.s5) * vu.s5;
        if (rem>6) H_mid[(ulong)(p0+bk+6)*512UL+(ulong)row] = xe2_silu(vg.s6) * vu.s6;
        if (rem>7) H_mid[(ulong)(p0+bk+7)*512UL+(ulong)row] = xe2_silu(vg.s7) * vu.s7;
    }
}
#endif // !XE2_MOD_256GRF

#ifdef XE2_MOD_256GRF
// ============================================================================
// 7f. MoE GU VQ4D-S10 4-Tier Prefill M=16 (mod_256grf, L26..39, N>=9!)
//     Reuses block_read4 + block_read & s_lut[1024] across 16 pairs/pass!
//     Groups: (8, max_u, 1), Local: (64, 1, 1) [4 KiB SLM]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void xe2_moe_gu_vq4d_s10_prefill_m16(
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

    __local uint s_lut[1024];
    {
        const uint lid = (uint)get_local_id(0);
        for (uint i = lid; i < 1024u; i += 64u) {
            const uint sh = i & 63u;
            const uint sm = i >> 6;
            s_lut[i] = xe2_vq4d_pack_signed4(
                XE2_VQ4D_S10_SH[sh][0], XE2_VQ4D_S10_SH[sh][1],
                XE2_VQ4D_S10_SH[sh][2], XE2_VQ4D_S10_SH[sh][3], sm);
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

    const __global short * X_q8s = (const __global short *)X_q8;

    if (pcnt <= 8) {
        const int t0 = pair_tok[p0 + 0];
        const int t1 = (pcnt > 1) ? pair_tok[p0 + 1] : t0;
        const int t2 = (pcnt > 2) ? pair_tok[p0 + 2] : t0;
        const int t3 = (pcnt > 3) ? pair_tok[p0 + 3] : t0;
        const int t4 = (pcnt > 4) ? pair_tok[p0 + 4] : t0;
        const int t5 = (pcnt > 5) ? pair_tok[p0 + 5] : t0;
        const int t6 = (pcnt > 6) ? pair_tok[p0 + 6] : t0;
        const int t7 = (pcnt > 7) ? pair_tok[p0 + 7] : t0;
        float8 vg = (float8)(0.0f), vu = (float8)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int g = 0; g < 8; ++g) {
            const float dg = convert_float(g_sc[g * 16]);
            const float du = convert_float(u_sc[g * 16]);
            int8 sgi = (int8)(0), sui = (int8)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int c = 0; c < 4; ++c) {
                const uint kb0 = (uint)(g * 8 + c * 2) * 16u + (uint)sgl;
                const uint kb1 = kb0 + 16u;
                const short8 a0 = (short8)(
                    X_q8s[(ulong)t0*1024UL+kb0],
                    (pcnt>1)?X_q8s[(ulong)t1*1024UL+kb0]:(short)0, (pcnt>2)?X_q8s[(ulong)t2*1024UL+kb0]:(short)0,
                    (pcnt>3)?X_q8s[(ulong)t3*1024UL+kb0]:(short)0, (pcnt>4)?X_q8s[(ulong)t4*1024UL+kb0]:(short)0,
                    (pcnt>5)?X_q8s[(ulong)t5*1024UL+kb0]:(short)0, (pcnt>6)?X_q8s[(ulong)t6*1024UL+kb0]:(short)0,
                    (pcnt>7)?X_q8s[(ulong)t7*1024UL+kb0]:(short)0);
                const short8 a1 = (short8)(
                    X_q8s[(ulong)t0*1024UL+kb1],
                    (pcnt>1)?X_q8s[(ulong)t1*1024UL+kb1]:(short)0, (pcnt>2)?X_q8s[(ulong)t2*1024UL+kb1]:(short)0,
                    (pcnt>3)?X_q8s[(ulong)t3*1024UL+kb1]:(short)0, (pcnt>4)?X_q8s[(ulong)t4*1024UL+kb1]:(short)0,
                    (pcnt>5)?X_q8s[(ulong)t5*1024UL+kb1]:(short)0, (pcnt>6)?X_q8s[(ulong)t6*1024UL+kb1]:(short)0,
                    (pcnt>7)?X_q8s[(ulong)t7*1024UL+kb1]:(short)0);
                {
                    const __global uint * gp = g_qs + (ulong)(g * 4 + c) * 80UL;
                    const uint4 qlo = intel_sub_group_block_read4(gp);
                    const uint  qhi = intel_sub_group_block_read(gp + 64UL);
                    sgi = intel_sub_group_i8_i8_matrix_mad_k32(a0, xe2_vq4d_s10_lo_b(qlo, qhi, s_lut), sgi);
                    sgi = intel_sub_group_i8_i8_matrix_mad_k32(a1, xe2_vq4d_s10_hi_b(qlo, qhi, s_lut), sgi);
                }
                {
                    const __global uint * up = u_qs + (ulong)(g * 4 + c) * 80UL;
                    const uint4 qlo = intel_sub_group_block_read4(up);
                    const uint  qhi = intel_sub_group_block_read(up + 64UL);
                    sui = intel_sub_group_i8_i8_matrix_mad_k32(a0, xe2_vq4d_s10_lo_b(qlo, qhi, s_lut), sui);
                    sui = intel_sub_group_i8_i8_matrix_mad_k32(a1, xe2_vq4d_s10_hi_b(qlo, qhi, s_lut), sui);
                }
            }
            { const float xs=X_sc256[(ulong)t0*8UL+(ulong)g]*vp_scale; vg.s0=fma(dg*xs,(float)sgi.s0,vg.s0); vu.s0=fma(du*xs,(float)sui.s0,vu.s0); }
            if (pcnt>1){ const float xs=X_sc256[(ulong)t1*8UL+(ulong)g]*vp_scale; vg.s1=fma(dg*xs,(float)sgi.s1,vg.s1); vu.s1=fma(du*xs,(float)sui.s1,vu.s1); }
            if (pcnt>2){ const float xs=X_sc256[(ulong)t2*8UL+(ulong)g]*vp_scale; vg.s2=fma(dg*xs,(float)sgi.s2,vg.s2); vu.s2=fma(du*xs,(float)sui.s2,vu.s2); }
            if (pcnt>3){ const float xs=X_sc256[(ulong)t3*8UL+(ulong)g]*vp_scale; vg.s3=fma(dg*xs,(float)sgi.s3,vg.s3); vu.s3=fma(du*xs,(float)sui.s3,vu.s3); }
            if (pcnt>4){ const float xs=X_sc256[(ulong)t4*8UL+(ulong)g]*vp_scale; vg.s4=fma(dg*xs,(float)sgi.s4,vg.s4); vu.s4=fma(du*xs,(float)sui.s4,vu.s4); }
            if (pcnt>5){ const float xs=X_sc256[(ulong)t5*8UL+(ulong)g]*vp_scale; vg.s5=fma(dg*xs,(float)sgi.s5,vg.s5); vu.s5=fma(du*xs,(float)sui.s5,vu.s5); }
            if (pcnt>6){ const float xs=X_sc256[(ulong)t6*8UL+(ulong)g]*vp_scale; vg.s6=fma(dg*xs,(float)sgi.s6,vg.s6); vu.s6=fma(du*xs,(float)sui.s6,vu.s6); }
            if (pcnt>7){ const float xs=X_sc256[(ulong)t7*8UL+(ulong)g]*vp_scale; vg.s7=fma(dg*xs,(float)sgi.s7,vg.s7); vu.s7=fma(du*xs,(float)sui.s7,vu.s7); }
        }
        H_mid[(ulong)(p0+0)*512UL+(ulong)row] = xe2_silu(vg.s0) * vu.s0;
        if (pcnt>1) H_mid[(ulong)(p0+1)*512UL+(ulong)row] = xe2_silu(vg.s1) * vu.s1;
        if (pcnt>2) H_mid[(ulong)(p0+2)*512UL+(ulong)row] = xe2_silu(vg.s2) * vu.s2;
        if (pcnt>3) H_mid[(ulong)(p0+3)*512UL+(ulong)row] = xe2_silu(vg.s3) * vu.s3;
        if (pcnt>4) H_mid[(ulong)(p0+4)*512UL+(ulong)row] = xe2_silu(vg.s4) * vu.s4;
        if (pcnt>5) H_mid[(ulong)(p0+5)*512UL+(ulong)row] = xe2_silu(vg.s5) * vu.s5;
        if (pcnt>6) H_mid[(ulong)(p0+6)*512UL+(ulong)row] = xe2_silu(vg.s6) * vu.s6;
        if (pcnt>7) H_mid[(ulong)(p0+7)*512UL+(ulong)row] = xe2_silu(vg.s7) * vu.s7;
        return;
    }

    for (int bk = 0; bk < pcnt; bk += 16) {
        const int rem = pcnt - bk;
        const int t0  = pair_tok[p0 + bk + 0];
        const int t1  = (rem >  1) ? pair_tok[p0 + bk +  1] : t0;
        const int t2  = (rem >  2) ? pair_tok[p0 + bk +  2] : t0;
        const int t3  = (rem >  3) ? pair_tok[p0 + bk +  3] : t0;
        const int t4  = (rem >  4) ? pair_tok[p0 + bk +  4] : t0;
        const int t5  = (rem >  5) ? pair_tok[p0 + bk +  5] : t0;
        const int t6  = (rem >  6) ? pair_tok[p0 + bk +  6] : t0;
        const int t7  = (rem >  7) ? pair_tok[p0 + bk +  7] : t0;
        const int t8  = (rem >  8) ? pair_tok[p0 + bk +  8] : t0;
        const int t9  = (rem >  9) ? pair_tok[p0 + bk +  9] : t0;
        const int t10 = (rem > 10) ? pair_tok[p0 + bk + 10] : t0;
        const int t11 = (rem > 11) ? pair_tok[p0 + bk + 11] : t0;
        const int t12 = (rem > 12) ? pair_tok[p0 + bk + 12] : t0;
        const int t13 = (rem > 13) ? pair_tok[p0 + bk + 13] : t0;
        const int t14 = (rem > 14) ? pair_tok[p0 + bk + 14] : t0;
        const int t15 = (rem > 15) ? pair_tok[p0 + bk + 15] : t0;

        float8 vg0 = (float8)(0.0f), vu0 = (float8)(0.0f);
        float8 vg1 = (float8)(0.0f), vu1 = (float8)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int g = 0; g < 8; ++g) {
            const float dg = convert_float(g_sc[g * 16]);
            const float du = convert_float(u_sc[g * 16]);
            int8 sgi0 = (int8)(0), sui0 = (int8)(0);
            int8 sgi1 = (int8)(0), sui1 = (int8)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int c = 0; c < 4; ++c) {
                const uint kb0 = (uint)(g * 8 + c * 2) * 16u + (uint)sgl;
                const uint kb1 = kb0 + 16u;
                const __global uint * gp = g_qs + (ulong)(g * 4 + c) * 80UL;
                const __global uint * up = u_qs + (ulong)(g * 4 + c) * 80UL;
                const uint4 glo = intel_sub_group_block_read4(gp);
                const uint  ghi = intel_sub_group_block_read(gp + 64UL);
                const uint4 ulo = intel_sub_group_block_read4(up);
                const uint  uhi = intel_sub_group_block_read(up + 64UL);
                {
                    const short8 a_lo = (short8)(
                        X_q8s[(ulong)t0*1024UL+kb0], (rem>1)?X_q8s[(ulong)t1*1024UL+kb0]:(short)0,
                        (rem>2)?X_q8s[(ulong)t2*1024UL+kb0]:(short)0, (rem>3)?X_q8s[(ulong)t3*1024UL+kb0]:(short)0,
                        (rem>4)?X_q8s[(ulong)t4*1024UL+kb0]:(short)0, (rem>5)?X_q8s[(ulong)t5*1024UL+kb0]:(short)0,
                        (rem>6)?X_q8s[(ulong)t6*1024UL+kb0]:(short)0, (rem>7)?X_q8s[(ulong)t7*1024UL+kb0]:(short)0);
                    const short8 a_hi = (short8)(
                        (rem> 8)?X_q8s[(ulong)t8 *1024UL+kb0]:(short)0, (rem> 9)?X_q8s[(ulong)t9 *1024UL+kb0]:(short)0,
                        (rem>10)?X_q8s[(ulong)t10*1024UL+kb0]:(short)0, (rem>11)?X_q8s[(ulong)t11*1024UL+kb0]:(short)0,
                        (rem>12)?X_q8s[(ulong)t12*1024UL+kb0]:(short)0, (rem>13)?X_q8s[(ulong)t13*1024UL+kb0]:(short)0,
                        (rem>14)?X_q8s[(ulong)t14*1024UL+kb0]:(short)0, (rem>15)?X_q8s[(ulong)t15*1024UL+kb0]:(short)0);
                    const int8 bg = xe2_vq4d_s10_lo_b(glo, ghi, s_lut);
                    sgi0 = intel_sub_group_i8_i8_matrix_mad_k32(a_lo, bg, sgi0);
                    sgi1 = intel_sub_group_i8_i8_matrix_mad_k32(a_hi, bg, sgi1);
                    const int8 bu = xe2_vq4d_s10_lo_b(ulo, uhi, s_lut);
                    sui0 = intel_sub_group_i8_i8_matrix_mad_k32(a_lo, bu, sui0);
                    sui1 = intel_sub_group_i8_i8_matrix_mad_k32(a_hi, bu, sui1);
                }
                {
                    const short8 a_lo = (short8)(
                        X_q8s[(ulong)t0*1024UL+kb1], (rem>1)?X_q8s[(ulong)t1*1024UL+kb1]:(short)0,
                        (rem>2)?X_q8s[(ulong)t2*1024UL+kb1]:(short)0, (rem>3)?X_q8s[(ulong)t3*1024UL+kb1]:(short)0,
                        (rem>4)?X_q8s[(ulong)t4*1024UL+kb1]:(short)0, (rem>5)?X_q8s[(ulong)t5*1024UL+kb1]:(short)0,
                        (rem>6)?X_q8s[(ulong)t6*1024UL+kb1]:(short)0, (rem>7)?X_q8s[(ulong)t7*1024UL+kb1]:(short)0);
                    const short8 a_hi = (short8)(
                        (rem> 8)?X_q8s[(ulong)t8 *1024UL+kb1]:(short)0, (rem> 9)?X_q8s[(ulong)t9 *1024UL+kb1]:(short)0,
                        (rem>10)?X_q8s[(ulong)t10*1024UL+kb1]:(short)0, (rem>11)?X_q8s[(ulong)t11*1024UL+kb1]:(short)0,
                        (rem>12)?X_q8s[(ulong)t12*1024UL+kb1]:(short)0, (rem>13)?X_q8s[(ulong)t13*1024UL+kb1]:(short)0,
                        (rem>14)?X_q8s[(ulong)t14*1024UL+kb1]:(short)0, (rem>15)?X_q8s[(ulong)t15*1024UL+kb1]:(short)0);
                    const int8 bg = xe2_vq4d_s10_hi_b(glo, ghi, s_lut);
                    sgi0 = intel_sub_group_i8_i8_matrix_mad_k32(a_lo, bg, sgi0);
                    sgi1 = intel_sub_group_i8_i8_matrix_mad_k32(a_hi, bg, sgi1);
                    const int8 bu = xe2_vq4d_s10_hi_b(ulo, uhi, s_lut);
                    sui0 = intel_sub_group_i8_i8_matrix_mad_k32(a_lo, bu, sui0);
                    sui1 = intel_sub_group_i8_i8_matrix_mad_k32(a_hi, bu, sui1);
                }
            }
            { const float xs=X_sc256[(ulong)t0*8UL+(ulong)g]*vp_scale; vg0.s0=fma(dg*xs,(float)sgi0.s0,vg0.s0); vu0.s0=fma(du*xs,(float)sui0.s0,vu0.s0); }
            if (rem> 1){ const float xs=X_sc256[(ulong)t1 *8UL+(ulong)g]*vp_scale; vg0.s1=fma(dg*xs,(float)sgi0.s1,vg0.s1); vu0.s1=fma(du*xs,(float)sui0.s1,vu0.s1); }
            if (rem> 2){ const float xs=X_sc256[(ulong)t2 *8UL+(ulong)g]*vp_scale; vg0.s2=fma(dg*xs,(float)sgi0.s2,vg0.s2); vu0.s2=fma(du*xs,(float)sui0.s2,vu0.s2); }
            if (rem> 3){ const float xs=X_sc256[(ulong)t3 *8UL+(ulong)g]*vp_scale; vg0.s3=fma(dg*xs,(float)sgi0.s3,vg0.s3); vu0.s3=fma(du*xs,(float)sui0.s3,vu0.s3); }
            if (rem> 4){ const float xs=X_sc256[(ulong)t4 *8UL+(ulong)g]*vp_scale; vg0.s4=fma(dg*xs,(float)sgi0.s4,vg0.s4); vu0.s4=fma(du*xs,(float)sui0.s4,vu0.s4); }
            if (rem> 5){ const float xs=X_sc256[(ulong)t5 *8UL+(ulong)g]*vp_scale; vg0.s5=fma(dg*xs,(float)sgi0.s5,vg0.s5); vu0.s5=fma(du*xs,(float)sui0.s5,vu0.s5); }
            if (rem> 6){ const float xs=X_sc256[(ulong)t6 *8UL+(ulong)g]*vp_scale; vg0.s6=fma(dg*xs,(float)sgi0.s6,vg0.s6); vu0.s6=fma(du*xs,(float)sui0.s6,vu0.s6); }
            if (rem> 7){ const float xs=X_sc256[(ulong)t7 *8UL+(ulong)g]*vp_scale; vg0.s7=fma(dg*xs,(float)sgi0.s7,vg0.s7); vu0.s7=fma(du*xs,(float)sui0.s7,vu0.s7); }
            if (rem> 8){ const float xs=X_sc256[(ulong)t8 *8UL+(ulong)g]*vp_scale; vg1.s0=fma(dg*xs,(float)sgi1.s0,vg1.s0); vu1.s0=fma(du*xs,(float)sui1.s0,vu1.s0); }
            if (rem> 9){ const float xs=X_sc256[(ulong)t9 *8UL+(ulong)g]*vp_scale; vg1.s1=fma(dg*xs,(float)sgi1.s1,vg1.s1); vu1.s1=fma(du*xs,(float)sui1.s1,vu1.s1); }
            if (rem>10){ const float xs=X_sc256[(ulong)t10*8UL+(ulong)g]*vp_scale; vg1.s2=fma(dg*xs,(float)sgi1.s2,vg1.s2); vu1.s2=fma(du*xs,(float)sui1.s2,vu1.s2); }
            if (rem>11){ const float xs=X_sc256[(ulong)t11*8UL+(ulong)g]*vp_scale; vg1.s3=fma(dg*xs,(float)sgi1.s3,vg1.s3); vu1.s3=fma(du*xs,(float)sui1.s3,vu1.s3); }
            if (rem>12){ const float xs=X_sc256[(ulong)t12*8UL+(ulong)g]*vp_scale; vg1.s4=fma(dg*xs,(float)sgi1.s4,vg1.s4); vu1.s4=fma(du*xs,(float)sui1.s4,vu1.s4); }
            if (rem>13){ const float xs=X_sc256[(ulong)t13*8UL+(ulong)g]*vp_scale; vg1.s5=fma(dg*xs,(float)sgi1.s5,vg1.s5); vu1.s5=fma(du*xs,(float)sui1.s5,vu1.s5); }
            if (rem>14){ const float xs=X_sc256[(ulong)t14*8UL+(ulong)g]*vp_scale; vg1.s6=fma(dg*xs,(float)sgi1.s6,vg1.s6); vu1.s6=fma(du*xs,(float)sui1.s6,vu1.s6); }
            if (rem>15){ const float xs=X_sc256[(ulong)t15*8UL+(ulong)g]*vp_scale; vg1.s7=fma(dg*xs,(float)sgi1.s7,vg1.s7); vu1.s7=fma(du*xs,(float)sui1.s7,vu1.s7); }
        }
        H_mid[(ulong)(p0+bk+ 0)*512UL+(ulong)row] = xe2_silu(vg0.s0) * vu0.s0;
        if (rem> 1) H_mid[(ulong)(p0+bk+ 1)*512UL+(ulong)row] = xe2_silu(vg0.s1) * vu0.s1;
        if (rem> 2) H_mid[(ulong)(p0+bk+ 2)*512UL+(ulong)row] = xe2_silu(vg0.s2) * vu0.s2;
        if (rem> 3) H_mid[(ulong)(p0+bk+ 3)*512UL+(ulong)row] = xe2_silu(vg0.s3) * vu0.s3;
        if (rem> 4) H_mid[(ulong)(p0+bk+ 4)*512UL+(ulong)row] = xe2_silu(vg0.s4) * vu0.s4;
        if (rem> 5) H_mid[(ulong)(p0+bk+ 5)*512UL+(ulong)row] = xe2_silu(vg0.s5) * vu0.s5;
        if (rem> 6) H_mid[(ulong)(p0+bk+ 6)*512UL+(ulong)row] = xe2_silu(vg0.s6) * vu0.s6;
        if (rem> 7) H_mid[(ulong)(p0+bk+ 7)*512UL+(ulong)row] = xe2_silu(vg0.s7) * vu0.s7;
        if (rem> 8) H_mid[(ulong)(p0+bk+ 8)*512UL+(ulong)row] = xe2_silu(vg1.s0) * vu1.s0;
        if (rem> 9) H_mid[(ulong)(p0+bk+ 9)*512UL+(ulong)row] = xe2_silu(vg1.s1) * vu1.s1;
        if (rem>10) H_mid[(ulong)(p0+bk+10)*512UL+(ulong)row] = xe2_silu(vg1.s2) * vu1.s2;
        if (rem>11) H_mid[(ulong)(p0+bk+11)*512UL+(ulong)row] = xe2_silu(vg1.s3) * vu1.s3;
        if (rem>12) H_mid[(ulong)(p0+bk+12)*512UL+(ulong)row] = xe2_silu(vg1.s4) * vu1.s4;
        if (rem>13) H_mid[(ulong)(p0+bk+13)*512UL+(ulong)row] = xe2_silu(vg1.s5) * vu1.s5;
        if (rem>14) H_mid[(ulong)(p0+bk+14)*512UL+(ulong)row] = xe2_silu(vg1.s6) * vu1.s6;
        if (rem>15) H_mid[(ulong)(p0+bk+15)*512UL+(ulong)row] = xe2_silu(vg1.s7) * vu1.s7;
    }
}
#endif // XE2_MOD_256GRF

// ============================================================================
// 7g. MoE DN VQ4D-S10 4-Tier Adaptive (STRICTLY mod_128grf, #270 +38.5% winner!)
//     Reads flat H_q8_flat [N*8, 128] int32 directly (no 28B padding, no lane<14!).
//     pcnt==1 DP4A, pcnt==2 DP4A, pcnt==3..4 M=4 DPAS, pcnt>=5 M=8 DPAS!
//     Groups: (16, max_u, 1), Local: (128, 1, 1) [4 KiB s_lut[1024] SLM]
// ============================================================================
#ifndef XE2_MOD_256GRF
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void xe2_moe_dn_vq4d_s10_dedup_m8(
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

    __local uint s_lut[1024]; // 4096 B SLM
    {
        const uint lid = (uint)get_local_id(0);
        for (uint i = lid; i < 1024u; i += 128u) {
            const uint sh = i & 63u;
            const uint sm = i >> 6;
            s_lut[i] = xe2_vq4d_pack_signed4(
                XE2_VQ4D_S10_SH[sh][0], XE2_VQ4D_S10_SH[sh][1],
                XE2_VQ4D_S10_SH[sh][2], XE2_VQ4D_S10_SH[sh][3], sm);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int sg    = (int)get_sub_group_id();       // 0..7
    const int sgl   = (int)get_sub_group_local_id(); // 0..15
    const int blk16 = (int)get_group_id(0) * 8 + sg; // 0..127
    const int row   = blk16 * 16 + sgl;              // 0..2047

    const int eid  = uniq_exp_id[u_idx];
    const int p0   = uniq_pair_off[u_idx];
    const int pcnt = uniq_pair_cnt[u_idx];

    const __global uchar * base = W_dn + (ulong)eid * 335872UL;
    const __global uint  * qs   = (const __global uint *)base + (ulong)blk16 * 8UL * 80UL;
    const __global half  * sc   = (const __global half *)(base + 327680UL) + (ulong)blk16 * 32UL + (ulong)sgl;

    if (pcnt == 1) {
        const __global uint4 * H4 = (const __global uint4 *)H_q8_flat + (ulong)p0 * 32UL;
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
                const __global uint4 * xp = H4 + grp * 16 + c * 4;
                {
                    const uint4 x0 = xp[0];
                    s = dot_acc_sat_4x8packed_ss_int(s_lut[( qlo.x        & 0xFFu) | (( qhi        & 3u) << 8)], x0.x, s);
                    s = dot_acc_sat_4x8packed_ss_int(s_lut[((qlo.x >>  8) & 0xFFu) | (((qhi >>  2) & 3u) << 8)], x0.y, s);
                    s = dot_acc_sat_4x8packed_ss_int(s_lut[((qlo.x >> 16) & 0xFFu) | (((qhi >>  4) & 3u) << 8)], x0.z, s);
                    s = dot_acc_sat_4x8packed_ss_int(s_lut[((qlo.x >> 24) & 0xFFu) | (((qhi >>  6) & 3u) << 8)], x0.w, s);
                }
                {
                    const uint4 x1 = xp[1];
                    s = dot_acc_sat_4x8packed_ss_int(s_lut[( qlo.y        & 0xFFu) | (((qhi >>  8) & 3u) << 8)], x1.x, s);
                    s = dot_acc_sat_4x8packed_ss_int(s_lut[((qlo.y >>  8) & 0xFFu) | (((qhi >> 10) & 3u) << 8)], x1.y, s);
                    s = dot_acc_sat_4x8packed_ss_int(s_lut[((qlo.y >> 16) & 0xFFu) | (((qhi >> 12) & 3u) << 8)], x1.z, s);
                    s = dot_acc_sat_4x8packed_ss_int(s_lut[((qlo.y >> 24) & 0xFFu) | (((qhi >> 14) & 3u) << 8)], x1.w, s);
                }
                {
                    const uint4 x2 = xp[2];
                    s = dot_acc_sat_4x8packed_ss_int(s_lut[( qlo.z        & 0xFFu) | (((qhi >> 16) & 3u) << 8)], x2.x, s);
                    s = dot_acc_sat_4x8packed_ss_int(s_lut[((qlo.z >>  8) & 0xFFu) | (((qhi >> 18) & 3u) << 8)], x2.y, s);
                    s = dot_acc_sat_4x8packed_ss_int(s_lut[((qlo.z >> 16) & 0xFFu) | (((qhi >> 20) & 3u) << 8)], x2.z, s);
                    s = dot_acc_sat_4x8packed_ss_int(s_lut[((qlo.z >> 24) & 0xFFu) | (((qhi >> 22) & 3u) << 8)], x2.w, s);
                }
                {
                    const uint4 x3 = xp[3];
                    s = dot_acc_sat_4x8packed_ss_int(s_lut[( qlo.w        & 0xFFu) | (((qhi >> 24) & 3u) << 8)], x3.x, s);
                    s = dot_acc_sat_4x8packed_ss_int(s_lut[((qlo.w >>  8) & 0xFFu) | (((qhi >> 26) & 3u) << 8)], x3.y, s);
                    s = dot_acc_sat_4x8packed_ss_int(s_lut[((qlo.w >> 16) & 0xFFu) | (((qhi >> 28) & 3u) << 8)], x3.z, s);
                    s = dot_acc_sat_4x8packed_ss_int(s_lut[((qlo.w >> 24) & 0xFFu) | (((qhi >> 30) & 3u) << 8)], x3.w, s);
                }
            }
            acc = fma(dw * (H_sc[(ulong)p0 * 2UL + (ulong)grp] * vp_scale), (float)s, acc);
        }
        Y_pairs[(ulong)p0 * 2048UL + (ulong)row] = pair_w[p0] * acc;
        return;
    }

    if (pcnt == 2) {
        const int pid0 = p0, pid1 = p0 + 1;
        const __global uint4 * H4_0 = (const __global uint4 *)H_q8_flat + (ulong)pid0 * 32UL;
        const __global uint4 * H4_1 = (const __global uint4 *)H_q8_flat + (ulong)pid1 * 32UL;
        float acc0 = 0.0f, acc1 = 0.0f;
        __attribute__((opencl_unroll_hint(1)))
        for (int grp = 0; grp < 2; ++grp) {
            const float dw = convert_float(sc[grp * 16]);
            int s0 = 0, s1 = 0;
            __attribute__((opencl_unroll_hint(1)))
            for (int c = 0; c < 4; ++c) {
                const __global uint * qp = qs + (ulong)(grp * 4 + c) * 80UL;
                const uint4 qlo = intel_sub_group_block_read4(qp);
                const uint  qhi = intel_sub_group_block_read(qp + 64UL);
                const __global uint4 * xp0 = H4_0 + grp * 16 + c * 4;
                const __global uint4 * xp1 = H4_1 + grp * 16 + c * 4;
                #define XE2_S10_DP4A_2(QL, QH_SH, IDX) \
                    { \
                        const uint w0 = s_lut[( (QL)        & 0xFFu) | (((qhi >> ((QH_SH) + 0)) & 3u) << 8)]; \
                        const uint w1 = s_lut[(((QL) >>  8) & 0xFFu) | (((qhi >> ((QH_SH) + 2)) & 3u) << 8)]; \
                        const uint w2 = s_lut[(((QL) >> 16) & 0xFFu) | (((qhi >> ((QH_SH) + 4)) & 3u) << 8)]; \
                        const uint w3 = s_lut[(((QL) >> 24) & 0xFFu) | (((qhi >> ((QH_SH) + 6)) & 3u) << 8)]; \
                        const uint4 a = xp0[IDX]; \
                        s0 = dot_acc_sat_4x8packed_ss_int(w0, a.x, s0); s0 = dot_acc_sat_4x8packed_ss_int(w1, a.y, s0); \
                        s0 = dot_acc_sat_4x8packed_ss_int(w2, a.z, s0); s0 = dot_acc_sat_4x8packed_ss_int(w3, a.w, s0); \
                        const uint4 b = xp1[IDX]; \
                        s1 = dot_acc_sat_4x8packed_ss_int(w0, b.x, s1); s1 = dot_acc_sat_4x8packed_ss_int(w1, b.y, s1); \
                        s1 = dot_acc_sat_4x8packed_ss_int(w2, b.z, s1); s1 = dot_acc_sat_4x8packed_ss_int(w3, b.w, s1); \
                    }
                XE2_S10_DP4A_2(qlo.x,  0, 0)
                XE2_S10_DP4A_2(qlo.y,  8, 1)
                XE2_S10_DP4A_2(qlo.z, 16, 2)
                XE2_S10_DP4A_2(qlo.w, 24, 3)
                #undef XE2_S10_DP4A_2
            }
            acc0 = fma(dw * (H_sc[(ulong)pid0 * 2UL + (ulong)grp] * vp_scale), (float)s0, acc0);
            acc1 = fma(dw * (H_sc[(ulong)pid1 * 2UL + (ulong)grp] * vp_scale), (float)s1, acc1);
        }
        Y_pairs[(ulong)pid0 * 2048UL + (ulong)row] = pair_w[pid0] * acc0;
        Y_pairs[(ulong)pid1 * 2048UL + (ulong)row] = pair_w[pid1] * acc1;
        return;
    }

    const __global short * H_s = (const __global short *)H_q8_flat; // [N*8, 256] shorts

    if (pcnt <= 4) {
        const int pid0 = p0 + 0;
        const int pid1 = p0 + 1;
        const int pid2 = p0 + 2;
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
                const uint kb0  = (uint)(grp * 8 + c * 2) * 16u + (uint)sgl;
                const uint kb1  = kb0 + 16u;
                const short4 a0 = (short4)(
                    H_s[(ulong)pid0 * 256UL + kb0], H_s[(ulong)pid1 * 256UL + kb0],
                    H_s[(ulong)pid2 * 256UL + kb0], (pcnt > 3) ? H_s[(ulong)pid3 * 256UL + kb0] : (short)0);
                s = intel_sub_group_i8_i8_matrix_mad_k32(a0, xe2_vq4d_s10_lo_b(qlo, qhi, s_lut), s);
                const short4 a1 = (short4)(
                    H_s[(ulong)pid0 * 256UL + kb1], H_s[(ulong)pid1 * 256UL + kb1],
                    H_s[(ulong)pid2 * 256UL + kb1], (pcnt > 3) ? H_s[(ulong)pid3 * 256UL + kb1] : (short)0);
                s = intel_sub_group_i8_i8_matrix_mad_k32(a1, xe2_vq4d_s10_hi_b(qlo, qhi, s_lut), s);
            }
            acc.s0 = fma(dw * (H_sc[(ulong)pid0 * 2UL + (ulong)grp] * vp_scale), (float)s.s0, acc.s0);
            acc.s1 = fma(dw * (H_sc[(ulong)pid1 * 2UL + (ulong)grp] * vp_scale), (float)s.s1, acc.s1);
            acc.s2 = fma(dw * (H_sc[(ulong)pid2 * 2UL + (ulong)grp] * vp_scale), (float)s.s2, acc.s2);
            if (pcnt > 3) acc.s3 = fma(dw * (H_sc[(ulong)pid3 * 2UL + (ulong)grp] * vp_scale), (float)s.s3, acc.s3);
        }
        Y_pairs[(ulong)pid0 * 2048UL + (ulong)row] = pair_w[pid0] * acc.s0;
        Y_pairs[(ulong)pid1 * 2048UL + (ulong)row] = pair_w[pid1] * acc.s1;
        Y_pairs[(ulong)pid2 * 2048UL + (ulong)row] = pair_w[pid2] * acc.s2;
        if (pcnt > 3) Y_pairs[(ulong)pid3 * 2048UL + (ulong)row] = pair_w[pid3] * acc.s3;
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
                const uint kb0  = (uint)(grp * 8 + c * 2) * 16u + (uint)sgl;
                const uint kb1  = kb0 + 16u;
                {
                    const short8 a0 = (short8)(
                        H_s[(ulong)pid0*256UL+kb0],
                        (rem>1)?H_s[(ulong)pid1*256UL+kb0]:(short)0, (rem>2)?H_s[(ulong)pid2*256UL+kb0]:(short)0,
                        (rem>3)?H_s[(ulong)pid3*256UL+kb0]:(short)0, (rem>4)?H_s[(ulong)pid4*256UL+kb0]:(short)0,
                        (rem>5)?H_s[(ulong)pid5*256UL+kb0]:(short)0, (rem>6)?H_s[(ulong)pid6*256UL+kb0]:(short)0,
                        (rem>7)?H_s[(ulong)pid7*256UL+kb0]:(short)0);
                    s = intel_sub_group_i8_i8_matrix_mad_k32(a0, xe2_vq4d_s10_lo_b(qlo, qhi, s_lut), s);
                }
                {
                    const short8 a1 = (short8)(
                        H_s[(ulong)pid0*256UL+kb1],
                        (rem>1)?H_s[(ulong)pid1*256UL+kb1]:(short)0, (rem>2)?H_s[(ulong)pid2*256UL+kb1]:(short)0,
                        (rem>3)?H_s[(ulong)pid3*256UL+kb1]:(short)0, (rem>4)?H_s[(ulong)pid4*256UL+kb1]:(short)0,
                        (rem>5)?H_s[(ulong)pid5*256UL+kb1]:(short)0, (rem>6)?H_s[(ulong)pid6*256UL+kb1]:(short)0,
                        (rem>7)?H_s[(ulong)pid7*256UL+kb1]:(short)0);
                    s = intel_sub_group_i8_i8_matrix_mad_k32(a1, xe2_vq4d_s10_hi_b(qlo, qhi, s_lut), s);
                }
            }
            acc.s0 = fma(dw * (H_sc[(ulong)pid0*2UL+(ulong)grp]*vp_scale), (float)s.s0, acc.s0);
            if (rem>1) acc.s1 = fma(dw * (H_sc[(ulong)pid1*2UL+(ulong)grp]*vp_scale), (float)s.s1, acc.s1);
            if (rem>2) acc.s2 = fma(dw * (H_sc[(ulong)pid2*2UL+(ulong)grp]*vp_scale), (float)s.s2, acc.s2);
            if (rem>3) acc.s3 = fma(dw * (H_sc[(ulong)pid3*2UL+(ulong)grp]*vp_scale), (float)s.s3, acc.s3);
            if (rem>4) acc.s4 = fma(dw * (H_sc[(ulong)pid4*2UL+(ulong)grp]*vp_scale), (float)s.s4, acc.s4);
            if (rem>5) acc.s5 = fma(dw * (H_sc[(ulong)pid5*2UL+(ulong)grp]*vp_scale), (float)s.s5, acc.s5);
            if (rem>6) acc.s6 = fma(dw * (H_sc[(ulong)pid6*2UL+(ulong)grp]*vp_scale), (float)s.s6, acc.s6);
            if (rem>7) acc.s7 = fma(dw * (H_sc[(ulong)pid7*2UL+(ulong)grp]*vp_scale), (float)s.s7, acc.s7);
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
// 7h. MoE DN VQ4D-S10 Prefill M=16 (STRICTLY mod_128grf, #270 +19.6% vs Base-5!)
//     pcnt<=8 -> single-pass M=8; pcnt>=9 -> bk+=16 dual-M=8 reusing weights & s_lut!
//     Serialized a_lo/a_hi scopes -> ~72 GRFs, 0 B spill in mod_128grf!
//     Groups: (16, max_u, 1), Local: (128, 1, 1) [4 KiB SLM]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void xe2_moe_dn_vq4d_s10_prefill_m16(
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

    __local uint s_lut[1024];
    {
        const uint lid = (uint)get_local_id(0);
        for (uint i = lid; i < 1024u; i += 128u) {
            const uint sh = i & 63u;
            const uint sm = i >> 6;
            s_lut[i] = xe2_vq4d_pack_signed4(
                XE2_VQ4D_S10_SH[sh][0], XE2_VQ4D_S10_SH[sh][1],
                XE2_VQ4D_S10_SH[sh][2], XE2_VQ4D_S10_SH[sh][3], sm);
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
    const __global short * H_s  = (const __global short *)H_q8_flat;

    if (pcnt <= 8) {
        const int pid0 = p0 + 0;
        const int pid1 = (pcnt > 1) ? (p0 + 1) : pid0;
        const int pid2 = (pcnt > 2) ? (p0 + 2) : pid0;
        const int pid3 = (pcnt > 3) ? (p0 + 3) : pid0;
        const int pid4 = (pcnt > 4) ? (p0 + 4) : pid0;
        const int pid5 = (pcnt > 5) ? (p0 + 5) : pid0;
        const int pid6 = (pcnt > 6) ? (p0 + 6) : pid0;
        const int pid7 = (pcnt > 7) ? (p0 + 7) : pid0;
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
                const uint kb0  = (uint)(grp * 8 + c * 2) * 16u + (uint)sgl;
                const uint kb1  = kb0 + 16u;
                {
                    const short8 a0 = (short8)(
                        H_s[(ulong)pid0*256UL+kb0],
                        (pcnt>1)?H_s[(ulong)pid1*256UL+kb0]:(short)0, (pcnt>2)?H_s[(ulong)pid2*256UL+kb0]:(short)0,
                        (pcnt>3)?H_s[(ulong)pid3*256UL+kb0]:(short)0, (pcnt>4)?H_s[(ulong)pid4*256UL+kb0]:(short)0,
                        (pcnt>5)?H_s[(ulong)pid5*256UL+kb0]:(short)0, (pcnt>6)?H_s[(ulong)pid6*256UL+kb0]:(short)0,
                        (pcnt>7)?H_s[(ulong)pid7*256UL+kb0]:(short)0);
                    s = intel_sub_group_i8_i8_matrix_mad_k32(a0, xe2_vq4d_s10_lo_b(qlo, qhi, s_lut), s);
                }
                {
                    const short8 a1 = (short8)(
                        H_s[(ulong)pid0*256UL+kb1],
                        (pcnt>1)?H_s[(ulong)pid1*256UL+kb1]:(short)0, (pcnt>2)?H_s[(ulong)pid2*256UL+kb1]:(short)0,
                        (pcnt>3)?H_s[(ulong)pid3*256UL+kb1]:(short)0, (pcnt>4)?H_s[(ulong)pid4*256UL+kb1]:(short)0,
                        (pcnt>5)?H_s[(ulong)pid5*256UL+kb1]:(short)0, (pcnt>6)?H_s[(ulong)pid6*256UL+kb1]:(short)0,
                        (pcnt>7)?H_s[(ulong)pid7*256UL+kb1]:(short)0);
                    s = intel_sub_group_i8_i8_matrix_mad_k32(a1, xe2_vq4d_s10_hi_b(qlo, qhi, s_lut), s);
                }
            }
            acc.s0 = fma(dw * (H_sc[(ulong)pid0*2UL+(ulong)grp]*vp_scale), (float)s.s0, acc.s0);
            if (pcnt>1) acc.s1 = fma(dw * (H_sc[(ulong)pid1*2UL+(ulong)grp]*vp_scale), (float)s.s1, acc.s1);
            if (pcnt>2) acc.s2 = fma(dw * (H_sc[(ulong)pid2*2UL+(ulong)grp]*vp_scale), (float)s.s2, acc.s2);
            if (pcnt>3) acc.s3 = fma(dw * (H_sc[(ulong)pid3*2UL+(ulong)grp]*vp_scale), (float)s.s3, acc.s3);
            if (pcnt>4) acc.s4 = fma(dw * (H_sc[(ulong)pid4*2UL+(ulong)grp]*vp_scale), (float)s.s4, acc.s4);
            if (pcnt>5) acc.s5 = fma(dw * (H_sc[(ulong)pid5*2UL+(ulong)grp]*vp_scale), (float)s.s5, acc.s5);
            if (pcnt>6) acc.s6 = fma(dw * (H_sc[(ulong)pid6*2UL+(ulong)grp]*vp_scale), (float)s.s6, acc.s6);
            if (pcnt>7) acc.s7 = fma(dw * (H_sc[(ulong)pid7*2UL+(ulong)grp]*vp_scale), (float)s.s7, acc.s7);
        }
        Y_pairs[(ulong)pid0*2048UL+(ulong)row] = pair_w[pid0] * acc.s0;
        if (pcnt>1) Y_pairs[(ulong)pid1*2048UL+(ulong)row] = pair_w[pid1] * acc.s1;
        if (pcnt>2) Y_pairs[(ulong)pid2*2048UL+(ulong)row] = pair_w[pid2] * acc.s2;
        if (pcnt>3) Y_pairs[(ulong)pid3*2048UL+(ulong)row] = pair_w[pid3] * acc.s3;
        if (pcnt>4) Y_pairs[(ulong)pid4*2048UL+(ulong)row] = pair_w[pid4] * acc.s4;
        if (pcnt>5) Y_pairs[(ulong)pid5*2048UL+(ulong)row] = pair_w[pid5] * acc.s5;
        if (pcnt>6) Y_pairs[(ulong)pid6*2048UL+(ulong)row] = pair_w[pid6] * acc.s6;
        if (pcnt>7) Y_pairs[(ulong)pid7*2048UL+(ulong)row] = pair_w[pid7] * acc.s7;
        return;
    }

    for (int bk = 0; bk < pcnt; bk += 16) {
        const int rem  = pcnt - bk;
        const int pb   = p0 + bk;
        float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int grp = 0; grp < 2; ++grp) {
            const float dw = convert_float(sc[grp * 16]);
            int8 s0 = (int8)(0), s1 = (int8)(0);
            __attribute__((opencl_unroll_hint(1)))
            for (int c = 0; c < 4; ++c) {
                const __global uint * qp = qs + (ulong)(grp * 4 + c) * 80UL;
                const uint4 qlo = intel_sub_group_block_read4(qp);
                const uint  qhi = intel_sub_group_block_read(qp + 64UL);
                const uint kb0  = (uint)(grp * 8 + c * 2) * 16u + (uint)sgl;
                const uint kb1  = kb0 + 16u;
                {
                    const int8 b0 = xe2_vq4d_s10_lo_b(qlo, qhi, s_lut);
                    {
                        const short8 a = (short8)(
                            H_s[(ulong)(pb+0)*256UL+kb0], (rem>1)?H_s[(ulong)(pb+1)*256UL+kb0]:(short)0,
                            (rem>2)?H_s[(ulong)(pb+2)*256UL+kb0]:(short)0, (rem>3)?H_s[(ulong)(pb+3)*256UL+kb0]:(short)0,
                            (rem>4)?H_s[(ulong)(pb+4)*256UL+kb0]:(short)0, (rem>5)?H_s[(ulong)(pb+5)*256UL+kb0]:(short)0,
                            (rem>6)?H_s[(ulong)(pb+6)*256UL+kb0]:(short)0, (rem>7)?H_s[(ulong)(pb+7)*256UL+kb0]:(short)0);
                        s0 = intel_sub_group_i8_i8_matrix_mad_k32(a, b0, s0);
                    }
                    {
                        const short8 a = (short8)(
                            (rem> 8)?H_s[(ulong)(pb+ 8)*256UL+kb0]:(short)0, (rem> 9)?H_s[(ulong)(pb+ 9)*256UL+kb0]:(short)0,
                            (rem>10)?H_s[(ulong)(pb+10)*256UL+kb0]:(short)0, (rem>11)?H_s[(ulong)(pb+11)*256UL+kb0]:(short)0,
                            (rem>12)?H_s[(ulong)(pb+12)*256UL+kb0]:(short)0, (rem>13)?H_s[(ulong)(pb+13)*256UL+kb0]:(short)0,
                            (rem>14)?H_s[(ulong)(pb+14)*256UL+kb0]:(short)0, (rem>15)?H_s[(ulong)(pb+15)*256UL+kb0]:(short)0);
                        s1 = intel_sub_group_i8_i8_matrix_mad_k32(a, b0, s1);
                    }
                }
                {
                    const int8 b1 = xe2_vq4d_s10_hi_b(qlo, qhi, s_lut);
                    {
                        const short8 a = (short8)(
                            H_s[(ulong)(pb+0)*256UL+kb1], (rem>1)?H_s[(ulong)(pb+1)*256UL+kb1]:(short)0,
                            (rem>2)?H_s[(ulong)(pb+2)*256UL+kb1]:(short)0, (rem>3)?H_s[(ulong)(pb+3)*256UL+kb1]:(short)0,
                            (rem>4)?H_s[(ulong)(pb+4)*256UL+kb1]:(short)0, (rem>5)?H_s[(ulong)(pb+5)*256UL+kb1]:(short)0,
                            (rem>6)?H_s[(ulong)(pb+6)*256UL+kb1]:(short)0, (rem>7)?H_s[(ulong)(pb+7)*256UL+kb1]:(short)0);
                        s0 = intel_sub_group_i8_i8_matrix_mad_k32(a, b1, s0);
                    }
                    {
                        const short8 a = (short8)(
                            (rem> 8)?H_s[(ulong)(pb+ 8)*256UL+kb1]:(short)0, (rem> 9)?H_s[(ulong)(pb+ 9)*256UL+kb1]:(short)0,
                            (rem>10)?H_s[(ulong)(pb+10)*256UL+kb1]:(short)0, (rem>11)?H_s[(ulong)(pb+11)*256UL+kb1]:(short)0,
                            (rem>12)?H_s[(ulong)(pb+12)*256UL+kb1]:(short)0, (rem>13)?H_s[(ulong)(pb+13)*256UL+kb1]:(short)0,
                            (rem>14)?H_s[(ulong)(pb+14)*256UL+kb1]:(short)0, (rem>15)?H_s[(ulong)(pb+15)*256UL+kb1]:(short)0);
                        s1 = intel_sub_group_i8_i8_matrix_mad_k32(a, b1, s1);
                    }
                }
            }
            acc0.s0 = fma(dw * (H_sc[(ulong)(pb+ 0)*2UL+(ulong)grp]*vp_scale), (float)s0.s0, acc0.s0);
            if (rem> 1) acc0.s1 = fma(dw * (H_sc[(ulong)(pb+ 1)*2UL+(ulong)grp]*vp_scale), (float)s0.s1, acc0.s1);
            if (rem> 2) acc0.s2 = fma(dw * (H_sc[(ulong)(pb+ 2)*2UL+(ulong)grp]*vp_scale), (float)s0.s2, acc0.s2);
            if (rem> 3) acc0.s3 = fma(dw * (H_sc[(ulong)(pb+ 3)*2UL+(ulong)grp]*vp_scale), (float)s0.s3, acc0.s3);
            if (rem> 4) acc0.s4 = fma(dw * (H_sc[(ulong)(pb+ 4)*2UL+(ulong)grp]*vp_scale), (float)s0.s4, acc0.s4);
            if (rem> 5) acc0.s5 = fma(dw * (H_sc[(ulong)(pb+ 5)*2UL+(ulong)grp]*vp_scale), (float)s0.s5, acc0.s5);
            if (rem> 6) acc0.s6 = fma(dw * (H_sc[(ulong)(pb+ 6)*2UL+(ulong)grp]*vp_scale), (float)s0.s6, acc0.s6);
            if (rem> 7) acc0.s7 = fma(dw * (H_sc[(ulong)(pb+ 7)*2UL+(ulong)grp]*vp_scale), (float)s0.s7, acc0.s7);
            if (rem> 8) acc1.s0 = fma(dw * (H_sc[(ulong)(pb+ 8)*2UL+(ulong)grp]*vp_scale), (float)s1.s0, acc1.s0);
            if (rem> 9) acc1.s1 = fma(dw * (H_sc[(ulong)(pb+ 9)*2UL+(ulong)grp]*vp_scale), (float)s1.s1, acc1.s1);
            if (rem>10) acc1.s2 = fma(dw * (H_sc[(ulong)(pb+10)*2UL+(ulong)grp]*vp_scale), (float)s1.s2, acc1.s2);
            if (rem>11) acc1.s3 = fma(dw * (H_sc[(ulong)(pb+11)*2UL+(ulong)grp]*vp_scale), (float)s1.s3, acc1.s3);
            if (rem>12) acc1.s4 = fma(dw * (H_sc[(ulong)(pb+12)*2UL+(ulong)grp]*vp_scale), (float)s1.s4, acc1.s4);
            if (rem>13) acc1.s5 = fma(dw * (H_sc[(ulong)(pb+13)*2UL+(ulong)grp]*vp_scale), (float)s1.s5, acc1.s5);
            if (rem>14) acc1.s6 = fma(dw * (H_sc[(ulong)(pb+14)*2UL+(ulong)grp]*vp_scale), (float)s1.s6, acc1.s6);
            if (rem>15) acc1.s7 = fma(dw * (H_sc[(ulong)(pb+15)*2UL+(ulong)grp]*vp_scale), (float)s1.s7, acc1.s7);
        }
        Y_pairs[(ulong)(pb+ 0)*2048UL+(ulong)row] = pair_w[pb+ 0] * acc0.s0;
        if (rem> 1) Y_pairs[(ulong)(pb+ 1)*2048UL+(ulong)row] = pair_w[pb+ 1] * acc0.s1;
        if (rem> 2) Y_pairs[(ulong)(pb+ 2)*2048UL+(ulong)row] = pair_w[pb+ 2] * acc0.s2;
        if (rem> 3) Y_pairs[(ulong)(pb+ 3)*2048UL+(ulong)row] = pair_w[pb+ 3] * acc0.s3;
        if (rem> 4) Y_pairs[(ulong)(pb+ 4)*2048UL+(ulong)row] = pair_w[pb+ 4] * acc0.s4;
        if (rem> 5) Y_pairs[(ulong)(pb+ 5)*2048UL+(ulong)row] = pair_w[pb+ 5] * acc0.s5;
        if (rem> 6) Y_pairs[(ulong)(pb+ 6)*2048UL+(ulong)row] = pair_w[pb+ 6] * acc0.s6;
        if (rem> 7) Y_pairs[(ulong)(pb+ 7)*2048UL+(ulong)row] = pair_w[pb+ 7] * acc0.s7;
        if (rem> 8) Y_pairs[(ulong)(pb+ 8)*2048UL+(ulong)row] = pair_w[pb+ 8] * acc1.s0;
        if (rem> 9) Y_pairs[(ulong)(pb+ 9)*2048UL+(ulong)row] = pair_w[pb+ 9] * acc1.s1;
        if (rem>10) Y_pairs[(ulong)(pb+10)*2048UL+(ulong)row] = pair_w[pb+10] * acc1.s2;
        if (rem>11) Y_pairs[(ulong)(pb+11)*2048UL+(ulong)row] = pair_w[pb+11] * acc1.s3;
        if (rem>12) Y_pairs[(ulong)(pb+12)*2048UL+(ulong)row] = pair_w[pb+12] * acc1.s4;
        if (rem>13) Y_pairs[(ulong)(pb+13)*2048UL+(ulong)row] = pair_w[pb+13] * acc1.s5;
        if (rem>14) Y_pairs[(ulong)(pb+14)*2048UL+(ulong)row] = pair_w[pb+14] * acc1.s6;
        if (rem>15) Y_pairs[(ulong)(pb+15)*2048UL+(ulong)row] = pair_w[pb+15] * acc1.s7;
    }
}
#endif // !XE2_MOD_256GRF
