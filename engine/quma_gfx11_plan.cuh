#pragma once
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#include "quma_kernels.cuh"
#include "quma_moe_reuse.cuh"
#include "quma_decode.cuh"
#include <cstring>

// Resolve once per engine, before graph capture. CLI and DLL must use the
// same launch shapes for a given device. No process-global device state.
struct QumaGfx11Plan {
    bool strix_point = false; // gfx1150 (16 CU Strix Point / 890M)
    bool phoenix     = false; // gfx1103 (12 CU Phoenix / 780M)
    bool high_cu     = false; // >= 16 CU RDNA 3 / 3.5 (gfx1150, gfx1151 Strix Halo, gfx1100/1101/1102, or wgp >= 12)
    bool krackan     = false; // gfx1152 (Krackan Point / 860M)
    bool rdna2_610m  = false; // gfx1036 (2 CU RDNA 2 Radeon 610M — Wave32, no WMMA)

    static QumaGfx11Plan for_device(const char * arch, int wgp_count = 0) {
        // HIP may append target features, e.g. ":xnack-".
        auto matches = [arch](const char * name) {
            return std::strncmp(arch, name, 7) == 0 && (arch[7] == 0 || arch[7] == ':');
        };
        const bool is_strix   = matches("gfx1150");
        const bool is_phoenix = matches("gfx1103");
        const bool is_halo    = matches("gfx1151");
        const bool is_krackan = matches("gfx1152");
        const bool is_rdna2   = matches("gfx1036");
        const bool is_dgpu    = matches("gfx1100") || matches("gfx1101") || matches("gfx1102");
        const bool is_high_cu = !is_rdna2 && (is_strix || is_halo || is_dgpu || (wgp_count >= 12));
        return {is_strix, is_phoenix, is_high_cu, is_krackan, is_rdna2};
    }

    bool tuned_gfx11() const {
        return high_cu || phoenix || krackan || rdna2_610m;
    }

    bool use_wmma() const {
        return !rdna2_610m;
    }

    bool fuse_decode(int n, bool tree_verify) const {
        return (high_cu || rdna2_610m) && n == 1 && !tree_verify;
    }

    bool cache_forward(int n, bool logits) const {
        // Non-overlapping keys: decode/verify graphs use slots 1..8 (logits=true),
        // partial prefill graphs use slot 16 or dedicated prefill64 slot (logits=false).
        return logits ? (n >= 1 && n <= 8) : (tuned_gfx11() && (n == 16 || n == 64));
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

    template<int Width, bool GroupMajor, class Store = QumaStoreFloat>
    static void project_tile_blk64(hipStream_t stream, const uint4 * weights, const half * ws,
                                   const uint4 * lo, const uint4 * hi, const float2 * scales,
                                   float * out, int m, int k, int rem, int tok_off = 0,
                                   Store store = {}, int gm_n = 0) {
        if constexpr (Width > 1) {
            if (rem < Width)
                return project_tile_blk64<Width - 1, GroupMajor, Store>(
                    stream, weights, ws, lo, hi, scales, out, m, k, rem, tok_off, store, gm_n);
        }
        k_quma_dense_w4a8_g32_soa_v2<Width, true, 64, 0, 2, Store, GroupMajor><<<(m + 63) / 64, 64, 0, stream>>>(
            weights, ws, lo, hi, scales, out, m, k, tok_off, store, GroupMajor ? gm_n : 0);
    }

    template<int Width>
    static void hc_up_tile_pack_gm(hipStream_t stream, const uint4 * weights, const half * ws,
                                   const uint4 * lo, const uint4 * hi, const float2 * scales,
                                   const float * xn, float * mixed,
                                   quma_gfx11::PackG32GM<true, 64> store,
                                   int rem, int tok_off, int gm_n) {
        if constexpr (Width > 1) {
            if (rem < Width)
                return hc_up_tile_pack_gm<Width - 1>(
                    stream, weights, ws, lo, hi, scales, xn, mixed, store, rem, tok_off, gm_n);
        }
        k_quma_hc_up_pre_gated_g32_soa<Width, 1, quma_gfx11::PackG32GM<true, 64>, true><<<64, 128, 0, stream>>>(
            weights, ws, lo, hi, scales, xn, mixed, tok_off, store, gm_n);
    }

public:
    void project(hipStream_t stream, const void * weights, uint64_t scales_off,
                 const uint4 * lo, const uint4 * hi, const float2 * scales,
                 float * out, int m, int k, int n, bool group_major = false) const {
        if (high_cu && n == 1 && m == 2048 && k == 4096) {
            // GDN and GQA output projections share this Qwen4 shape.
            k_quma_dense_w4a8_g32_soa_v2<1, true, 64, 4096 / 32, 8><<<32, 64, 0, stream>>>(
                static_cast<const uint4 *>(weights), weight_scales(weights, scales_off),
                lo, hi, scales, out, m, k, 0);
            return;
        }
        // Radeon 610M (2 CU / 1 WGP): BLK=64 (2 waves/block) saturates all 64 wave slots
        // with Zero-LDS SMEM across all shapes and exact N=1..16 I4+SWP widths (no 128-thread cliff).
        if (rdna2_610m) {
            const auto * w = static_cast<const uint4 *>(weights);
            const auto * ws = weight_scales(weights, scales_off);
            if (n == 1 && m == 2048 && k == 4096) {
                k_quma_dense_w4a8_g32_soa_v2<1, true, 64, 4096 / 32, 4><<<32, 64, 0, stream>>>(
                    w, ws, lo, hi, scales, out, m, k, 0);
                return;
            }
            if (group_major && n > 1) {
                int off = 0;
                while (off < n) {
                    const int rem = n - off;
                    const int chunk = (rem >= 16) ? 16 : rem;
                    project_tile_blk64<16, true>(stream, w, ws, lo, hi, scales, out, m, k, chunk, off, {}, n);
                    off += chunk;
                }
                return;
            }
            if (n >= 1 && n <= 16) {
                project_tile_blk64<16, false>(stream, w, ws, lo, hi, scales, out, m, k, n, 0, {}, 0);
                return;
            }
            const int grid = (m + 63) / 64;
            int off = 0;
            while (off < n) {
                const int rem = n - off;
                if (rem >= 16) {
                    k_quma_dense_w4a8_g32_soa_v2<16, true, 64><<<grid, 64, 0, stream>>>(
                        w, ws, lo, hi, scales, out, m, k, off);
                    off += 16;
                } else {
                    k_quma_dense_w4a8_g32_soa_v2<1, true, 64><<<grid, 64, 0, stream>>>(
                        w, ws, lo, hi, scales, out, m, k, off);
                    off += 1;
                }
            }
            return;
        }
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
        if (high_cu && n > 8 && n <= 16) {
            project_tile<16>(stream, static_cast<const uint4 *>(weights), weight_scales(weights, scales_off),
                             lo, hi, scales, out, m, k, n);
            return;
        }
        // On N >= 64 prefill chunks: exact RDNA 3 INT8 WMMA when available,
        // or 4 x NT=16 vector tiles on RDNA 2 (rdna2_610m).
        quma_launch_dense_w4a8(stream, weights, scales_off, lo, hi, scales, out, m, k, n,
                               true, high_cu, use_wmma());
    }

    // RDNA 2 multi-token fused W4A8 output projection [2048, K] + HC post-combine residual.
    void project_residual(hipStream_t stream, const void * weights, uint64_t scales_off,
                          const uint4 * lo, const uint4 * hi, const float2 * scales,
                          float * res_hc, const float * hc_inj, int m, int k, int n) const {
        const auto * w = static_cast<const uint4 *>(weights);
        const auto * ws = weight_scales(weights, scales_off);
        const quma_gfx11::ResidualNT store{res_hc, hc_inj};
        int off = 0;
        while (off < n) {
            const int rem = n - off;
            const int chunk = (rem >= 16) ? 16 : rem;
            project_tile_blk64<16, true, quma_gfx11::ResidualNT>(
                stream, w, ws, lo, hi, scales, nullptr, m, k, chunk, off, store, n);
            off += chunk;
        }
    }

    // RDNA 2 multi-token fused HC_UP + GroupMajor split-4 G32 pack (eliminates 80 quant launches!).
    void hc_up_pack(hipStream_t stream, const void * weights, uint64_t scales_off,
                    const uint4 * lo, const uint4 * hi, const float2 * scales,
                    const float * xn, float * mixed,
                    uint4 * out_lo, uint4 * out_hi, float2 * out_scales, int n) const {
        const auto * w = static_cast<const uint4 *>(weights);
        const auto * ws = weight_scales(weights, scales_off);
        const quma_gfx11::PackG32GM<true, 64> store{out_lo, out_hi, out_scales, n};
        int off = 0;
        while (off < n) {
            const int rem = n - off;
            const int chunk = (rem >= 16) ? 16 : rem;
            hc_up_tile_pack_gm<16>(stream, w, ws, lo, hi, scales, xn, mixed, store, chunk, off, n);
            off += chunk;
        }
    }

    void hc_up(hipStream_t stream, const void * weights, uint64_t scales_off,
               const uint4 * lo, const uint4 * hi, const float2 * scales,
               const float * xn, float * mixed, int n, bool group_major = false) const {
        if (high_cu && n == 1) {
            k_quma_hc_up_pre_gated_g32_soa<1, 8><<<64, 128, 0, stream>>>(
                static_cast<const uint4 *>(weights), weight_scales(weights, scales_off),
                lo, hi, scales, xn, mixed, 0);
            return;
        }
        if (rdna2_610m && n == 1) {
            k_quma_hc_up_pre_gated_g32_soa<1, 4><<<64, 128, 0, stream>>>(
                static_cast<const uint4 *>(weights), weight_scales(weights, scales_off),
                lo, hi, scales, xn, mixed, 0);
            return;
        }
        quma_launch_hc_up_pre_gated(stream, weights, scales_off, lo, hi, scales, xn, mixed, n, group_major);
    }

    // Only the target's 2048-wide FP16 router and GDN gates use this path.
    void gate(hipStream_t stream, const half * weights, const float * x, float * y,
              int rows, int n) const {
        if ((high_cu || rdna2_610m) && n == 1) {
            k_quma_matvec_f16_nt<1, 32, 2048, 4><<<rows, 32, 0, stream>>>(
                weights, x, y, rows, 2048, 0);
            return;
        }
        quma_launch_matvec_f16(stream, weights, x, y, rows, 2048, n, rdna2_610m);
    }

    void gate_ba(hipStream_t stream, const half * weights, const float * x,
                 const float * gdn_a, const float * dt_bias, float * y, int n) const {
        if ((high_cu || rdna2_610m) && n == 1) {
            k_quma_matvec_f16_nt<1, 32, 2048, 4, true><<<64, 32, 0, stream>>>(
                weights, x, y, 64, 2048, 0, gdn_a, dt_bias);
            return;
        }
        quma_launch_gdn_ba_fused(stream, weights, x, gdn_a, dt_bias, y, n);
    }

    template<typename... Args>
    void route(hipStream_t stream, int n, Args... args) const {
        if ((high_cu || rdna2_610m) && n == 1)
            k_quma_router_topk_dedup<true><<<1, 32, 0, stream>>>(args..., 1);
        else
            k_quma_router_topk_dedup<false><<<1, 256, 0, stream>>>(args..., n);
    }

    // Cap unique-expert grid at 256 so N=64 prefill never launches idle blocks past n_experts.
    // Reuse unpacked weights across up to 4 tokens on all tuned GFX11/RDNA2 targets when n >= 3.
    template<typename... Args>
    void moe_up(hipStream_t stream, int n, Args... args) const {
        const int max_grid_u = (n * 8 < 256) ? (n * 8) : 256;
        if (tuned_gfx11() && n >= 3)
            quma_gfx11::k_moe_gu_reuse<<<dim3(8, max_grid_u), 64, 0, stream>>>(args...);
        else
            k_quma_moe_gu_4a_soa_dedup<<<dim3(8, max_grid_u), 64, 0, stream>>>(args...);
    }

    template<typename... Args>
    void moe_down(hipStream_t stream, int n, Args... args) const {
        const int max_grid_u = (n * 8 < 256) ? (n * 8) : 256;
        if (tuned_gfx11() && n >= 3) {
            quma_gfx11::k_moe_down_reuse<<<dim3(2048 / 64, max_grid_u), 64, 0, stream>>>(args...);
        } else if (tuned_gfx11()) {
            k_quma_moe_dn_base5_soa_dedup<64><<<dim3(2048 / 64, max_grid_u), 64, 0, stream>>>(args...);
        } else {
            k_quma_moe_dn_base5_soa_dedup<128><<<dim3(2048 / 128, max_grid_u), 128, 0, stream>>>(args...);
        }
    }

    template<typename... Args>
    void moe_down_vq4d_s10(hipStream_t stream, int n, Args... args) const {
        const int max_grid_u = (n * 8 < 256) ? (n * 8) : 256;
        if (rdna2_610m && n >= 9) {
            quma_gfx11::k_moe_down_vq4d_s10_reuse<12><<<dim3(2048 / 64, max_grid_u), 64, 0, stream>>>(args...);
        } else if (rdna2_610m && n >= 3) {
            quma_gfx11::k_moe_down_vq4d_s10_reuse<8><<<dim3(2048 / 64, max_grid_u), 64, 0, stream>>>(args...);
        } else if (tuned_gfx11() && n >= 3) {
            quma_gfx11::k_moe_down_vq4d_s10_reuse<4><<<dim3(2048 / 64, max_grid_u), 64, 0, stream>>>(args...);
        } else if (tuned_gfx11()) {
            k_quma_moe_dn_vq4d_s10_soa_dedup<64><<<dim3(2048 / 64, max_grid_u), 64, 0, stream>>>(args...);
        } else {
            k_quma_moe_dn_vq4d_s10_soa_dedup<128><<<dim3(2048 / 128, max_grid_u), 128, 0, stream>>>(args...);
        }
    }

    void argmax(hipStream_t stream, const float * logits, int vocab, int n,
                int32_t * ids, float * vals, float * split_k) const {
        if (!tuned_gfx11()) {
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
