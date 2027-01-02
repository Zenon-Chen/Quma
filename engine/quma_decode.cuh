#pragma once
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#include "quma_kernels.cuh"

namespace quma_gfx11 {

// These stores are valid only for one sequential token. In particular
// the convolution mutates committed history, so a tree must never use it.
struct GdnConv {
    const float * weights;
    float * history;
    float * conv;

    __device__ __forceinline__ void operator()(float * qkvz, size_t i, float x) const {
        if (i >= 8192) {
            qkvz[i] = x; // Z is consumed later by gated RMSNorm.
            return;
        }
        const float h0 = history[i], h1 = history[8192 + i], h2 = history[16384 + i];
        const float4 w = reinterpret_cast<const float4 *>(weights)[i];
        conv[i] = quma_silu(w.x * h0 + w.y * h1 + w.z * h2 + w.w * x);
        history[i] = h1;
        history[8192 + i] = h2;
        history[16384 + i] = x;
    }
};

struct Residual {
    float * streams;
    const float * inject;

    __device__ __forceinline__ void operator()(float *, size_t i, float x) const {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float w = 2.0f * quma_sigmoid(inject[c] * 0.25f);
            streams[c * 2048 + i] += x * w;
        }
    }
};

// Multi-token HC post-combine residual store for M = 2048 output projections (gdn_out, attn_o).
// Matches k_quma_hc_post_combine bit-for-bit and eliminates 40 launches + DRAM round-trips at N >= 2.
struct ResidualNT {
    float * streams;
    const float * inject;

    __device__ __forceinline__ void operator()(float *, size_t i, float x) const {
        const size_t tok = i >> 11;
        const size_t d   = i & 2047u;
        float * rp       = streams + (tok << 13);
        const float * ip = inject  + (tok << 2);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float w = 2.0f * quma_sigmoid(ip[c] * 0.25f);
            rp[c * 2048 + d] += x * w;
        }
    }
};

// Both producers map one complete group of 32 consecutive values to one
// wave. Only the HC result is also needed in float by the gates and router.
template<bool KeepFloat>
struct PackG32 {
    uint4 * lo;
    uint4 * hi;
    float2 * scales;

    __device__ __forceinline__ void operator()(float * dst, size_t i, float x) const {
        if constexpr (KeepFloat) dst[i] = x;
        quma_wave_quant_split4_g32(x, lo, hi, scales, i / 32, i % 32);
    }
};

// Multi-token GroupMajor [Groups][gm_n] split-4 G32 packer fused into hc_up (Groups=64)
// and gdn_norm_gated (Groups=128) on RDNA 2. Power-of-2 Groups avoids 64-bit division.
template<bool KeepFloat, int Groups>
struct PackG32GM {
    static_assert((Groups & (Groups - 1)) == 0, "Groups must be a power of 2");
    uint4  * lo;
    uint4  * hi;
    float2 * scales;
    int      gm_n;

    __device__ __forceinline__ void operator()(float * dst, size_t i, float x) const {
        if constexpr (KeepFloat) dst[i] = x;
        const size_t flat_g = i >> 5;
        const size_t tok    = flat_g / Groups;
        const size_t g      = flat_g % Groups;
        const size_t dst_g  = g * (size_t) gm_n + tok;
        quma_wave_quant_split4_g32(x, lo, hi, scales, dst_g, (int)(i & 31));
    }
};

} // namespace quma_gfx11
