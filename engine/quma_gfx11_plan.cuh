#pragma once
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#include "quma_kernels.cuh"
#include "quma_moe_reuse.cuh"
#include <cstring>

// Resolve once per engine, before graph capture. CLI and DLL must use the
// same launch shapes for a given device. No process-global device state.
struct QumaGfx11Plan {
    bool strix_point = false;
    bool phoenix = false;

    static QumaGfx11Plan for_device(const char * arch) {
        // HIP may append target features, e.g. ":xnack-".
        auto matches = [arch](const char * name) {
            return std::strncmp(arch, name, 7) == 0 && (arch[7] == 0 || arch[7] == ':');
        };
        return {matches("gfx1150"), matches("gfx1103")};
    }

    bool fuse_decode(int n, bool tree_verify) const {
        return strix_point && n == 1 && !tree_verify;
    }

    bool cache_forward(int n, bool logits) const {
        // Non-overlapping keys in graph_exec[17]. Partial prefills and
        // the final chunk with an LM head must never replay slot 16.
        return logits ? n >= 1 && n <= 8 : (strix_point || phoenix) && n == 16;
    }

private:
    static const half * weight_scales(const void * weights, uint64_t offset) {
        return reinterpret_cast<const half *>(static_cast<const uint8_t *>(weights) + offset);
    }

    // The generic dispatcher splits N > 8 into two launches. Use one exact
    // width for a prompt tile, including the tail, without reading padding.
    // The compiler generates the eight launch sites from a single definition.
    template<int Width>
    static void project_tile(hipStream_t stream, const uint4 * weights, const half * ws,
                             const uint4 * lo, const uint4 * hi, const float2 * scales,
                             float * out, int m, int k, int n) {
        if constexpr (Width > 9) {
            if (n < Width)
                return project_tile<Width - 1>(stream, weights, ws, lo, hi, scales, out, m, k, n);
        }
        k_quma_dense_w4a8_g32_soa_v2<Width, true, 64><<<(m + 63) / 64, 64, 0, stream>>>(
            weights, ws, lo, hi, scales, out, m, k, 0);
    }

public:
    void project(hipStream_t stream, const void * weights, uint64_t scales_off,
                 const uint4 * lo, const uint4 * hi, const float2 * scales,
                 float * out, int m, int k, int n) const {
        if (strix_point && n == 1 && m == 2048 && k == 4096) {
            // GDN and GQA output projections share this Qwen4 shape.
            k_quma_dense_w4a8_g32_soa_v2<1, true, 64, 4096 / 32, 8><<<32, 64, 0, stream>>>(
                static_cast<const uint4 *>(weights), weight_scales(weights, scales_off),
                lo, hi, scales, out, m, k, 0);
            return;
        }
        // Full prompt tiles on Phoenix: stream each weight once for all 16
        // tokens. Use four waves for wide inputs and two for the output.
        if (phoenix && n == 16) {
            const auto * w = static_cast<const uint4 *>(weights);
            const auto * ws = weight_scales(weights, scales_off);
            if (m > 4096)
                k_quma_dense_w4a8_g32_soa_v2<16, true, 128><<<(m + 127) / 128, 128, 0, stream>>>(
                    w, ws, lo, hi, scales, out, m, k, 0);
            else
                k_quma_dense_w4a8_g32_soa_v2<16, true, 64><<<(m + 63) / 64, 64, 0, stream>>>(
                    w, ws, lo, hi, scales, out, m, k, 0);
            return;
        }
        if (strix_point && n > 8 && n <= 16) {
            project_tile<16>(stream, static_cast<const uint4 *>(weights), weight_scales(weights, scales_off),
                             lo, hi, scales, out, m, k, n);
            return;
        }
        quma_launch_dense_w4a8(stream, weights, scales_off, lo, hi, scales, out, m, k, n, true);
    }

    void hc_up(hipStream_t stream, const void * weights, uint64_t scales_off,
               const uint4 * lo, const uint4 * hi, const float2 * scales,
               const float * xn, float * mixed, int n) const {
        if (strix_point && n == 1) {
            k_quma_hc_up_pre_gated_g32_soa<1, 8><<<64, 128, 0, stream>>>(
                static_cast<const uint4 *>(weights), weight_scales(weights, scales_off),
                lo, hi, scales, xn, mixed, 0);
            return;
        }
        quma_launch_hc_up_pre_gated(stream, weights, scales_off, lo, hi, scales, xn, mixed, n);
    }

    // Only the target's 2048-wide FP16 router and GDN gates use this path.
    void gate(hipStream_t stream, const half * weights, const float * x, float * y,
              int rows, int n) const {
        if (strix_point && n == 1) {
            k_quma_matvec_f16_nt<1, 32, 2048, 4><<<rows, 32, 0, stream>>>(
                weights, x, y, rows, 2048, 0);
            return;
        }
        quma_launch_matvec_f16(stream, weights, x, y, rows, 2048, n);
    }

    template<typename... Args>
    void route(hipStream_t stream, int n, Args... args) const {
        if (strix_point && n == 1)
            k_quma_router_topk_dedup<true><<<1, 32, 0, stream>>>(args..., 1);
        else
            k_quma_router_topk_dedup<false><<<1, 256, 0, stream>>>(args..., n);
    }

    template<typename... Args>
    void moe_up(hipStream_t stream, int n, Args... args) const {
        if (phoenix && n >= 3)
            quma_gfx11::k_moe_gu_reuse<<<dim3(8, n * 8), 64, 0, stream>>>(args...);
        else
            k_quma_moe_gu_4a_soa_dedup<<<dim3(8, n * 8), 64, 0, stream>>>(args...);
    }

    // Two Wave32s per workgroup on gfx1103 and gfx1150; four on other targets.
    template<typename... Args>
    void moe_down(hipStream_t stream, int n, Args... args) const {
        if (phoenix && n >= 3) {
            quma_gfx11::k_moe_down_reuse<<<dim3(2048 / 64, n * 8), 64, 0, stream>>>(args...);
        } else if (strix_point || phoenix) {
            k_quma_moe_dn_base5_soa_dedup<64><<<dim3(2048 / 64, n * 8), 64, 0, stream>>>(args...);
        } else {
            k_quma_moe_dn_base5_soa_dedup<128><<<dim3(2048 / 128, n * 8), 128, 0, stream>>>(args...);
        }
    }

    void argmax(hipStream_t stream, const float * logits, int vocab, int n,
                int32_t * ids, float * vals, float * split_k) const {
        if (!strix_point && !phoenix) {
            k_quma_argmax_vocab<1><<<n, 256, 0, stream>>>(logits, ids, vals, vocab);
            return;
        }
        // LM head runs after the final Split-K reduction on the same stream.
        // Reuse at most 4 KiB of its workspace for 8 x 64 (id, score) pairs.
        constexpr int stripes = 64;
        auto * part_ids = reinterpret_cast<int32_t *>(split_k);
        auto * part_vals = split_k + n * stripes;
        k_quma_argmax_vocab<stripes><<<dim3(n, stripes), 256, 0, stream>>>(
            logits, part_ids, part_vals, vocab);
        k_quma_merge_argmax<stripes><<<n, 32, 0, stream>>>(part_ids, part_vals, ids, vals);
    }
};
