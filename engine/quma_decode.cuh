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

} // namespace quma_gfx11
