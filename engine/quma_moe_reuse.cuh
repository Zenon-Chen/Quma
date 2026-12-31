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
                const uint4 qg = quma_nt_load_u4(g_qs + (g * 4 + c) * 32);
                const uint4 qu = quma_nt_load_u4(u_qs + (g * 4 + c) * 32);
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
                    __builtin_amdgcn_sched_barrier(0);
                }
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
            H_mid[(pair + t) * 512 + row] = quma_silu(vg[t]) * vu[t];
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

    const int blk  = blockIdx.x * (2) + (threadIdx.x >> 5); // 0..63
    const int lane = threadIdx.x & 31;
    const int row  = blk * 32 + lane;

    const int eid  = uniq_exp_id[u_idx];
    const int p0   = uniq_pair_off[u_idx];
    const int pcnt = uniq_pair_cnt[u_idx];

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
                const uint64_t v = __builtin_nontemporal_load(qs + (grp * 10 + u) * 32);
                unsigned c[9];
                #pragma unroll
                for (int j = 0; j < 9; ++j) c[j] = s_lut[(v >> (7 * j)) & 127u];
                unsigned w[7];
                #pragma unroll
                for (int b = 0; b < 2; ++b) {
                    const unsigned * a = c + 4 * b;
                    w[3 * b]   = (a[0] & 0x00ffffffu) | (a[1] << 24);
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
                acc[t] += dw * H_sc[(size_t) (p + t) * 2 + grp] * (float) sums[t];
        }
        #pragma unroll
        for (int t = 0; t < T; ++t)
            Y_out[(size_t) (p + t) * 2048 + row] = pair_w[p + t] * acc[t];
    });
}

} // namespace quma_gfx11
