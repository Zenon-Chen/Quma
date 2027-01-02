#pragma once
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#include "quma_kernels.cuh"
#include <type_traits>

namespace quma_gfx11 {

// The router stores each expert's pairs contiguously. Load and unpack its
// weights once for up to four pairs. A compile-time width for each tail
// avoids reading an unused token or writing outside the expert's slice.
template<class Run>
static __device__ __forceinline__ void for_expert_tiles(int first, int count, Run run) {
    while (count >= 4) {
        run(std::integral_constant<int, 4>{}, first);
        first += 4;
        count -= 4;
    }
    if (count == 3) run(std::integral_constant<int, 3>{}, first);
    if (count == 2) run(std::integral_constant<int, 2>{}, first);
    if (count == 1) run(std::integral_constant<int, 1>{}, first);
}

// Single-pass experts (pcnt <= 4) stream via non-temporal loads so they never
// pollute L2/Infinity Cache; hot experts (pcnt > 4, common in N=8 verify and
// N=64 prefill) switch to cached loads so subsequent 4-token tiles reuse L1/L2/L3.
static __device__ __forceinline__ uint4 moe_load_u4(const uint4 * ptr, bool use_nt) {
#if QUMA_ARCH_RDNA2
    (void) use_nt;
    // 2-CU RDNA 2 has <= 512 KiB L2 (smaller than 1 MoE expert = 540-663 KiB), so
    // unconditional non-temporal loads eliminate inner-loop branch diamonds and enable s_clause!
    return quma_nt_load_u4(ptr);
#else
    return use_nt ? quma_nt_load_u4(ptr) : *ptr;
#endif
}
static __device__ __forceinline__ uint64_t moe_load_u64(const uint64_t * ptr, bool use_nt) {
#if QUMA_ARCH_RDNA2
    (void) use_nt;
    return __builtin_nontemporal_load(ptr);
#else
    return use_nt ? __builtin_nontemporal_load(ptr) : *ptr;
#endif
}
static __device__ __forceinline__ uint32_t moe_load_u32(const uint32_t * ptr, bool use_nt) {
#if QUMA_ARCH_RDNA2
    (void) use_nt;
    return __builtin_nontemporal_load(ptr);
#else
    return use_nt ? __builtin_nontemporal_load(ptr) : *ptr;
#endif
}

static __global__ void __launch_bounds__(64)
k_moe_gu_reuse(
        const uint8_t * __restrict__ W_gu,
        const int32_t * __restrict__ d_n_uniq,
        const int32_t * __restrict__ uniq_exp_id,
        const int32_t * __restrict__ uniq_pair_off,
        const int32_t * __restrict__ uniq_pair_cnt,
        const int32_t * __restrict__ pair_tok,
        const int4    * __restrict__ X_q8,
        const float   * __restrict__ X_sc256,
        float         * __restrict__ H_mid) {
    const int u_idx = blockIdx.y;
    if (u_idx >= d_n_uniq[0]) return;
    const int blk  = blockIdx.x * 2 + (threadIdx.x >> 5); // 0..15
    const int lane = threadIdx.x & 31;
    const int row  = blk * 32 + lane;

    const int eid  = uniq_exp_id[u_idx];
    const int p0   = uniq_pair_off[u_idx];
    const int pcnt = uniq_pair_cnt[u_idx];
    const bool use_nt = (pcnt <= 4);

    const uint8_t * base = W_gu + (size_t) eid * QUMA_GU_SOA_EX_BYTES;
    const uint4 * g_qs = (const uint4 *) base + ((size_t)(blk * 2 + 0) * 32) * 32 + lane;
    const uint4 * u_qs = (const uint4 *) base + ((size_t)(blk * 2 + 1) * 32) * 32 + lane;
    const half  * g_sc = (const half  *)(base + QUMA_GU_SOA_QS_BYTES) + (size_t)(blk * 2 + 0) * 8 * 32 + lane;
    const half  * u_sc = (const half  *)(base + QUMA_GU_SOA_QS_BYTES) + (size_t)(blk * 2 + 1) * 8 * 32 + lane;

    for_expert_tiles(p0, pcnt, [&](auto width, int pair) __attribute__((always_inline)) {
        constexpr int T = decltype(width)::value;
        int tok[T];
        float vg[T] = {}, vu[T] = {};
        #pragma unroll
        for (int t = 0; t < T; ++t) tok[t] = pair_tok[pair + t];
        #pragma unroll 1
        for (int g = 0; g < 8; ++g) {
            const float dg = __half2float(g_sc[g * 32]);
            const float du = __half2float(u_sc[g * 32]);
            int sg[T] = {}, su[T] = {};
            #pragma unroll 1
            for (int c = 0; c < 4; ++c) {
                const uint4 qg = moe_load_u4(g_qs + (g * 4 + c) * 32, use_nt);
                const uint4 qu = moe_load_u4(u_qs + (g * 4 + c) * 32, use_nt);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t a = j == 0 ? qg.x : j == 1 ? qg.y : j == 2 ? qg.z : qg.w;
                    const uint32_t b = j == 0 ? qu.x : j == 1 ? qu.y : j == 2 ? qu.z : qu.w;
                    int4 x[T];
                    #pragma unroll
                    for (int t = 0; t < T; ++t)
                        x[t] = X_q8[tok[t] * 128 + g * 16 + c * 4 + j];
                    #pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t gate = quma_perm_lloyd4(a >> (8 * l));
                        const uint32_t up = quma_perm_lloyd4(b >> (8 * l));
                        #pragma unroll
                        for (int t = 0; t < T; ++t) {
                            const int v = l == 0 ? x[t].x : l == 1 ? x[t].y : l == 2 ? x[t].z : x[t].w;
                            sg[t] = quma_sdot4(gate, v, sg[t]);
                            su[t] = quma_sdot4(up, v, su[t]);
                        }
                    }
                    if constexpr (T > 1) __builtin_amdgcn_sched_barrier(0);
                }
                if constexpr (T == 1) __builtin_amdgcn_sched_barrier(0);
            }
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                const float s = X_sc256[tok[t] * 8 + g];
                vg[t] += dg * s * (float) sg[t];
                vu[t] += du * s * (float) su[t];
            }
        }
        #pragma unroll
        for (int t = 0; t < T; ++t)
            H_mid[(size_t)(pair + t) * 512 + row] = quma_silu(vg[t]) * vu[t];
    });
}

static __global__ void __launch_bounds__(64)
k_moe_down_reuse(
        const uint32_t * __restrict__ lut125,
        const uint8_t  * __restrict__ W_dn,
        const int32_t  * __restrict__ d_n_uniq,
        const int32_t  * __restrict__ uniq_exp_id,
        const int32_t  * __restrict__ uniq_pair_off,
        const int32_t  * __restrict__ uniq_pair_cnt,
        const int32_t  * __restrict__ pair_tok,
        const float    * __restrict__ pair_w,
        const int32_t  * __restrict__ H_q8_pad,
        const float    * __restrict__ H_sc,
        float          * __restrict__ Y_out) {

    // Uniform per block: inactive experts never need a lookup table.
    const int u_idx = blockIdx.y;
    if (u_idx >= d_n_uniq[0]) return;
    __shared__ uint32_t s_lut[128];
    for (int j = threadIdx.x; j < 128; j += 64) s_lut[j] = lut125[j];
    __syncthreads();

    const int blk  = blockIdx.x * 2 + (threadIdx.x >> 5); // 0..63
    const int lane = threadIdx.x & 31;
    const int row  = blk * 32 + lane;

    const int eid  = uniq_exp_id[u_idx];
    const int p0   = uniq_pair_off[u_idx];
    const int pcnt = uniq_pair_cnt[u_idx];
    const bool use_nt = (pcnt <= 4);

    const uint8_t  * base = W_dn + (size_t) eid * QUMA_DN_SOA_EX_BYTES;
    const uint64_t * qs   = (const uint64_t *) base + (size_t) blk * 20 * 32 + lane;
    const half     * sc   = (const half     *)(base + QUMA_DN_SOA_QS_BYTES) + (size_t) blk * 2 * 32 + lane;

    for_expert_tiles(p0, pcnt, [&](auto width, int p) __attribute__((always_inline)) {
        constexpr int T = decltype(width)::value;
        float acc[T] = {};
        // A 64-bit word contains nine Base-5 triplets. Decode once for all T inputs.
        const int32_t * x = H_q8_pad + (size_t) p * 140;
        #pragma unroll 1
        for (int grp = 0; grp < 2; ++grp) {
            const float dw = __half2float(sc[grp * 32]);
            int sums[T] = {};
            #pragma unroll 5
            for (int u = 0; u < 10; ++u) {
                const uint64_t v = moe_load_u64(qs + (grp * 10 + u) * 32, use_nt);
                unsigned c[9];
                #pragma unroll
                for (int j = 0; j < 9; ++j) c[j] = s_lut[(v >> (7 * j)) & 127u];
                unsigned w[7];
                #pragma unroll
                for (int b = 0; b < 2; ++b) {
                    const unsigned * a = c + 4 * b;
                    w[3 * b]     = (a[0] & 0x00ffffffu) | (a[1] << 24);
                    w[3 * b + 1] = ((a[1] >> 8) & 0x0000ffffu) | (a[2] << 16);
                    w[3 * b + 2] = ((a[2] >> 16) & 0xffu) | (a[3] << 8);
                }
                w[6] = c[8] & 0x00ffffffu;
                #pragma unroll
                for (int t = 0; t < T; ++t) {
                    const int32_t * a = x + t * 140 + grp * 70 + u * 7;
                    #pragma unroll
                    for (int j = 0; j < 7; ++j)
                        sums[t] = quma_sdot4(w[j], a[j], sums[t]);
                }
            }
            #pragma unroll
            for (int t = 0; t < T; ++t)
                acc[t] += dw * H_sc[(size_t)(p + t) * 2 + grp] * (float) sums[t];
        }
        #pragma unroll
        for (int t = 0; t < T; ++t)
            Y_out[(size_t)(p + t) * 2048 + row] = pair_w[p + t] * acc[t];
    });
}

template<int MaxT, class Run>
static __device__ __forceinline__ void for_expert_tiles_r2(int first, int count, Run run) {
    if constexpr (MaxT >= 12) {
        while (count >= 12) {
            run(std::integral_constant<int, 12>{}, first);
            first += 12;
            count -= 12;
        }
    }
    if constexpr (MaxT >= 8) {
        while (count >= 8) {
            run(std::integral_constant<int, 8>{}, first);
            first += 8;
            count -= 8;
        }
        if (count == 7) { run(std::integral_constant<int, 7>{}, first); return; }
        if (count == 6) { run(std::integral_constant<int, 6>{}, first); return; }
        if (count == 5) { run(std::integral_constant<int, 5>{}, first); return; }
    }
    while (count >= 4) {
        run(std::integral_constant<int, 4>{}, first);
        first += 4;
        count -= 4;
    }
    if (count == 3) run(std::integral_constant<int, 3>{}, first);
    if (count == 2) run(std::integral_constant<int, 2>{}, first);
    if (count == 1) run(std::integral_constant<int, 1>{}, first);
}

// Multi-token reuse + hot-expert cached loads for v2 VQ4D-S10(4+1) MoE Down (0 bit-diffs vs dedup!)
// On RDNA 2 (gfx1036), unrolled wj=0..3 + uint4 scalar activation loads + MaxT=8 (N<=8) / MaxT=12 (N>8)
// eliminates 2nd-pass DRAM expert re-reads (-19% on N=8 tree, -36% on N=64 prefill, 0 spills!).
template<int MaxT = 4>
static __global__ void __launch_bounds__(64)
k_moe_down_vq4d_s10_reuse(
        const uint8_t  * __restrict__ W_dn,
        const int32_t  * __restrict__ d_n_uniq,
        const int32_t  * __restrict__ uniq_exp_id,
        const int32_t  * __restrict__ uniq_pair_off,
        const int32_t  * __restrict__ uniq_pair_cnt,
        const float    * __restrict__ pair_w,
        const int32_t  * __restrict__ H_q8_flat, // [N*8][128]
        const float    * __restrict__ H_sc,      // [N*8][2]
        float          * __restrict__ Y_out) {
    const int u_idx = blockIdx.y;
    if (u_idx >= d_n_uniq[0]) return;

    alignas(16) __shared__ uint32_t s_lut[1024]; // 4 KiB LDS
#if QUMA_ARCH_RDNA2
    const uint4 * gl4 = reinterpret_cast<const uint4 *>(QUMA_VQ4D_S10_LUT1024.v);
    uint4 * sl4 = reinterpret_cast<uint4 *>(s_lut);
    #pragma unroll
    for (int i = threadIdx.x; i < 256; i += 64) {
        sl4[i] = gl4[i];
    }
#else
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 64) {
        s_lut[i] = quma_apply_sign4(QUMA_VQ4D_S10_SHAPES[i & 63], (uint32_t)(i >> 6));
    }
#endif
    __syncthreads();

    const int blk  = blockIdx.x * 2 + (threadIdx.x >> 5); // 0..63
    const int lane = threadIdx.x & 31;
    const int row  = blk * 32 + lane;

    const int eid  = uniq_exp_id[u_idx];
    const int p0   = uniq_pair_off[u_idx];
    const int pcnt = uniq_pair_cnt[u_idx];
    const bool use_nt = (pcnt <= 4);

    const uint8_t * base   = W_dn + (size_t) eid * QUMA_DN_SOA_EX_BYTES;
    const uint8_t * blk_qs = base + (size_t) blk * 8 * 640;
    const half    * sc     = (const half *)(base + QUMA_DN_SOA_QS_BYTES) + (size_t) blk * 2 * 32 + lane;

#if QUMA_ARCH_RDNA2
    for_expert_tiles_r2<MaxT>(p0, pcnt, [&](auto width, int p) __attribute__((always_inline)) {
        constexpr int T = decltype(width)::value;
        float acc[T] = {};
        const uint4 * xp_base4 = reinterpret_cast<const uint4 *>(H_q8_flat + (size_t) p * 128);
        const float * hsc_base = H_sc + (size_t) p * 2;
        #pragma unroll 1
        for (int grp = 0; grp < 2; ++grp) {
            const float dw = __half2float(sc[grp * 32]);
            int sums[T] = {};
            const uint4 * xp_grp4 = xp_base4 + grp * 16;
            auto do_word = [&](uint32_t lo_w, uint32_t hi_8b, const uint4 * xp_w) __attribute__((always_inline)) {
                const uint32_t w0 = s_lut[((lo_w >>  0) & 0xFFu) | (((hi_8b >> 0) & 3u) << 8)];
                const uint32_t w1 = s_lut[((lo_w >>  8) & 0xFFu) | (((hi_8b >> 2) & 3u) << 8)];
                const uint32_t w2 = s_lut[((lo_w >> 16) & 0xFFu) | (((hi_8b >> 4) & 3u) << 8)];
                const uint32_t w3 = s_lut[((lo_w >> 24) & 0xFFu) | (((hi_8b >> 6) & 3u) << 8)];
                #pragma unroll
                for (int t = 0; t < T; ++t) {
                    const uint4 xv = xp_w[t * 32];
                    sums[t] = quma_sdot4(w0, xv.x, sums[t]);
                    sums[t] = quma_sdot4(w1, xv.y, sums[t]);
                    sums[t] = quma_sdot4(w2, xv.z, sums[t]);
                    sums[t] = quma_sdot4(w3, xv.w, sums[t]);
                }
            };
            auto do_sb = [&](const uint4 & qlo, const uint32_t qhi, const uint4 * xp_sb) __attribute__((always_inline)) {
                if constexpr (T <= 4) {
                    do_word(qlo.x, qhi >>  0, xp_sb + 0);
                    do_word(qlo.y, qhi >>  8, xp_sb + 1);
                    do_word(qlo.z, qhi >> 16, xp_sb + 2);
                    do_word(qlo.w, qhi >> 24, xp_sb + 3);
                } else {
                    // Keep wj=0..3 as a rolled loop for T >= 5 so LLVM does not hoist all 4*T
                    // uint4 scalar loads simultaneously: drops 76V/107S (49-66 SGPR spills) to
                    // 57V/89S (0 spills, 16 waves/SIMD) and cuts N=64 latency by another -13.4%!
                    const uint32_t lo_a[4] = { qlo.x, qlo.y, qlo.z, qlo.w };
                    #pragma unroll 1
                    for (int wj = 0; wj < 4; ++wj) {
                        do_word(lo_a[wj], qhi >> (wj * 8), xp_sb + wj);
                    }
                }
            };
            const uint8_t * sbp0 = blk_qs + (size_t)(grp * 4) * 640;
            uint4    qlo_cur = moe_load_u4((const uint4 *) sbp0 + lane, use_nt);
            uint32_t qhi_cur = moe_load_u32((const uint32_t *)(sbp0 + 512) + lane, use_nt);
            #pragma unroll 1
            for (int sb = 0; sb < 3; ++sb) {
                const uint8_t * sbpn = blk_qs + (size_t)(grp * 4 + sb + 1) * 640;
                const uint4    qlo_nxt = moe_load_u4((const uint4 *) sbpn + lane, use_nt);
                const uint32_t qhi_nxt = moe_load_u32((const uint32_t *)(sbpn + 512) + lane, use_nt);
                __builtin_amdgcn_sched_barrier(0);
                do_sb(qlo_cur, qhi_cur, xp_grp4 + sb * 4);
                qlo_cur = qlo_nxt;
                qhi_cur = qhi_nxt;
            }
            do_sb(qlo_cur, qhi_cur, xp_grp4 + 12);
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                acc[t] = __fmaf_rn(__fmul_rn(dw, hsc_base[t * 2 + grp]), (float) sums[t], acc[t]);
            }
        }
        float * y_base = Y_out + (size_t) p * 2048 + row;
        const float * pw_base = pair_w + p;
        #pragma unroll
        for (int t = 0; t < T; ++t)
            y_base[(size_t) t * 2048] = pw_base[t] * acc[t];
    });
#else
    for_expert_tiles(p0, pcnt, [&](auto width, int p) __attribute__((always_inline)) {
        constexpr int T = decltype(width)::value;
        float acc[T] = {};
        const int32_t * xp_base  = H_q8_flat + (size_t) p * 128;
        const float   * hsc_base = H_sc      + (size_t) p * 2;
        #pragma unroll 1
        for (int grp = 0; grp < 2; ++grp) {
            const float dw = __half2float(sc[grp * 32]);
            int sums[T] = {};
            const int32_t * xp_grp = xp_base + grp * 64;
            #pragma unroll 1
            for (int sb = 0; sb < 4; ++sb) {
                const uint8_t  * sbp = blk_qs + (size_t)(grp * 4 + sb) * 640;
                const uint4    qlo   = moe_load_u4((const uint4 *) sbp + lane, use_nt);
                const uint32_t qhi   = moe_load_u32((const uint32_t *)(sbp + 512) + lane, use_nt);
                const int32_t * xp_sb = xp_grp + sb * 16;
                const uint32_t lo_arr[4] = { qlo.x, qlo.y, qlo.z, qlo.w };
                #pragma unroll 1
                for (int wj = 0; wj < 4; ++wj) {
                    const uint32_t lo_w  = lo_arr[wj];
                    const uint32_t hi_8b = qhi >> (wj * 8);
                    const uint32_t w0 = s_lut[((lo_w >>  0) & 0xFFu) | (((hi_8b >> 0) & 3u) << 8)];
                    const uint32_t w1 = s_lut[((lo_w >>  8) & 0xFFu) | (((hi_8b >> 2) & 3u) << 8)];
                    const uint32_t w2 = s_lut[((lo_w >> 16) & 0xFFu) | (((hi_8b >> 4) & 3u) << 8)];
                    const uint32_t w3 = s_lut[((lo_w >> 24) & 0xFFu) | (((hi_8b >> 6) & 3u) << 8)];
                    const int32_t * xp_w = xp_sb + wj * 4;
                    #pragma unroll
                    for (int t = 0; t < T; ++t) {
                        const int32_t * xp = xp_w + t * 128;
                        sums[t] = quma_sdot4(w0, (uint32_t) xp[0], sums[t]);
                        sums[t] = quma_sdot4(w1, (uint32_t) xp[1], sums[t]);
                        sums[t] = quma_sdot4(w2, (uint32_t) xp[2], sums[t]);
                        sums[t] = quma_sdot4(w3, (uint32_t) xp[3], sums[t]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                acc[t] = __fmaf_rn(__fmul_rn(dw, hsc_base[t * 2 + grp]), (float) sums[t], acc[t]);
            }
        }
        float * y_base = Y_out + (size_t) p * 2048 + row;
        const float * pw_base = pair_w + p;
        #pragma unroll
        for (int t = 0; t < T; ++t)
            y_base[(size_t) t * 2048] = pw_base[t] * acc[t];
    });
#endif
}

} // namespace quma_gfx11
