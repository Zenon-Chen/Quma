#pragma once
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#include <hip/hip_runtime.h>
#include <cstdint>

namespace quma_gfx11 {

// Each GDN head updates S <- decay * S + key * delta^T. Keep these
// FP32 operands for up to three steps and replay in the original order.
// A segment of sequential decode owns the otherwise idle tree QKV scratch.
constexpr int GDN_WINDOW = 4;
constexpr int GDN_RECORD = 260; // 128 keys + 128 deltas + decay, float4 aligned
constexpr int GDN_HEAD_STRIDE = (GDN_WINDOW - 1) * GDN_RECORD;
constexpr int GDN_LAYER_STRIDE = 8 * 8192; // existing verify scratch per layer
static_assert(32 * GDN_HEAD_STRIDE <= GDN_LAYER_STRIDE);

static __device__ __forceinline__ void replay_gdn(
    float4 (&s)[4], const float * records, int pending, int col, int lane8) {
    // The target rounds decay * state before the key/delta FMA. If
    // contraction is left implicit LLVM may fuse the opposite multiply
    // in the standalone tail kernel, changing the state by one ULP.
    for (int i = 0; i < pending; ++i) {
        const float * row = records + i * GDN_RECORD;
        const float decay = row[256];
        const float delta = row[128 + col];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float4 key = reinterpret_cast<const float4 *>(row)[r * 8 + lane8];
            s[r].x = __fmaf_rn(key.x, delta, __fmul_rn(decay, s[r].x));
            s[r].y = __fmaf_rn(key.y, delta, __fmul_rn(decay, s[r].y));
            s[r].z = __fmaf_rn(key.z, delta, __fmul_rn(decay, s[r].z));
            s[r].w = __fmaf_rn(key.w, delta, __fmul_rn(decay, s[r].w));
        }
    }
}

// Flush all 30 layers together, including a short tail on cancellation or EOS.
static __global__ void __launch_bounds__(64)
k_flush_gdn(float * __restrict__ state, const float * __restrict__ records, int pending) {
    const int h = blockIdx.x / 16;
    const int col = (blockIdx.x % 16) * 8 + threadIdx.x / 8;
    const int lane = threadIdx.x % 8;
    float4 * base = reinterpret_cast<float4 *>(state)
        + ((blockIdx.y * 32 + h) * 128 + col) * 32 + lane;
    float4 s[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) s[r] = base[r * 8];
    replay_gdn(s, records + blockIdx.y * GDN_LAYER_STRIDE + h * GDN_HEAD_STRIDE, pending, col, lane);
    #pragma unroll
    for (int r = 0; r < 4; ++r) base[r * 8] = s[r];
}

// Owned by one B=1 decode loop. No deferred state survives the call.
// -1 is the ordinary immediate-commit mode used for prefill and warmup.
struct GdnUpdates {
    int pending = 0;
    int next() {
        const int previous = pending;
        pending = (pending + 1) % GDN_WINDOW;
        return previous;
    }

    template<class Core>
    hipError_t finish(Core & e) {
        if (!pending) return hipSuccess;
        if constexpr (sizeof(e.d_gdn_ssm) / sizeof(e.d_gdn_ssm[0]) >= 30) {
            constexpr size_t layer_elems = 32ULL * 128ULL * 128ULL;
            for (int l = 1; l < 30; ++l) {
                if (e.d_gdn_ssm[l] != e.d_gdn_ssm[0] + (size_t) l * layer_elems)
                    return hipErrorInvalidValue;
            }
        }
        k_flush_gdn<<<dim3(32 * 16, 30), 64, 0, e.stream>>>(
            e.d_gdn_ssm[0], e.d_gdn_qkv_save_all, pending);
        pending = 0;
        hipError_t launch_err = hipPeekAtLastError();
        if (launch_err != hipSuccess) return launch_err;
        return hipStreamSynchronize(e.stream);
    }
};

} // namespace quma_gfx11
