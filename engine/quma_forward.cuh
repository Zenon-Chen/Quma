#pragma once
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// The CLI and C ABI use one graph definition and own their resources separately.
#include "quma_gfx11_plan.cuh"
#include "quma_decode.cuh"

namespace quma_gfx11 {
template<class Matrix>
inline const half * scales(const Matrix & w) {
    return reinterpret_cast<const half *>(static_cast<const uint8_t *>(w.ptr) + w.sc_off);
}

template<class Core, class Matrix>
inline void run_hc_mix(Core & e, const float * w_norm, Matrix w_down, Matrix w_up,
                       const half * w_inj, int N, bool fused = false, bool skip_pack = false) {
    const bool gm = e.plan.rdna2_610m && N > 1;
    const int gm_n = gm ? N : 0;
    const bool fuse_mt_pack = !fused && e.plan.rdna2_610m && N >= 2 && !skip_pack;
    if (e.plan.rdna2_610m && N >= 16) {
        k_quma_hc_norm_split4_g32_mt2<true, true><<<dim3((N + 1) / 2, 4), 256, 0, e.stream>>>(
            e.d_res_hc, w_norm, w_inj, e.d_xn, e.d_hc_inj_part, e.d_xlo4, e.d_xhi4, e.d_xds, e.hdr.rms_eps, N, gm_n);
    } else if (e.plan.rdna2_610m && N >= 6) {
        k_quma_hc_norm_split4_g32_mt2<true, false><<<dim3((N + 1) / 2, 4), 256, 0, e.stream>>>(
            e.d_res_hc, w_norm, w_inj, e.d_xn, e.d_hc_inj_part, e.d_xlo4, e.d_xhi4, e.d_xds, e.hdr.rms_eps, N, gm_n);
    } else if (e.plan.rdna2_610m && N >= 2) {
        k_quma_hc_norm_split4_g32_mt2<false, false><<<dim3(4, (N + 1) / 2), 256, 0, e.stream>>>(
            e.d_res_hc, w_norm, w_inj, e.d_xn, e.d_hc_inj_part, e.d_xlo4, e.d_xhi4, e.d_xds, e.hdr.rms_eps, N, gm_n);
    } else {
        k_quma_hc_norm_split4_g32<<<dim3(4, N), 256, 0, e.stream>>>(
            e.d_res_hc, w_norm, w_inj, e.d_xn, e.d_hc_inj_part, e.d_xlo4, e.d_xhi4, e.d_xds, e.hdr.rms_eps, gm_n);
    }
    // The 8*N input groups must stay live until every HC_UP block has read them.
    // Stage them past the 64*N output groups (72*N <= 256*max_n), never in place.
    const int off = fused ? 64 : (fuse_mt_pack ? (64 * N) : 0);
    quma_launch_dense_w4a8_splitk<16>(e.stream, w_down.ptr, w_down.sc_off, e.d_xlo4, e.d_xhi4, e.d_xds, e.d_splitk_buf, 256, 8192, N, e.plan.rdna2_610m, gm);
    k_quma_hc_lo_reduce_silu_split4_g32<16><<<dim3(1, N), 256, 0, e.stream>>>(
        e.d_splitk_buf, e.d_hc_inj_part, w_inj ? e.d_hc_inj : nullptr, e.d_xlo4 + off, e.d_xhi4 + off, e.d_xds + off, N, gm_n);
    if (fused) {
        if (e.plan.rdna2_610m) {
            k_quma_hc_up_pre_gated_g32_soa<1, 4><<<64, 128, 0, e.stream>>>(
                static_cast<const uint4 *>(w_up.ptr), scales(w_up), e.d_xlo4 + off, e.d_xhi4 + off,
                e.d_xds + off, e.d_xn, e.d_mixed, 0, PackG32<true>{e.d_xlo4, e.d_xhi4, e.d_xds});
        } else {
            k_quma_hc_up_pre_gated_g32_soa<1, 8><<<64, 128, 0, e.stream>>>(
                static_cast<const uint4 *>(w_up.ptr), scales(w_up), e.d_xlo4 + off, e.d_xhi4 + off,
                e.d_xds + off, e.d_xn, e.d_mixed, 0, PackG32<true>{e.d_xlo4, e.d_xhi4, e.d_xds});
        }
    } else if (fuse_mt_pack) {
        e.plan.hc_up_pack(e.stream, w_up.ptr, w_up.sc_off, e.d_xlo4 + off, e.d_xhi4 + off, e.d_xds + off,
                          e.d_xn, e.d_mixed, e.d_xlo4, e.d_xhi4, e.d_xds, N);
    } else {
        e.plan.hc_up(e.stream, w_up.ptr, w_up.sc_off, e.d_xlo4, e.d_xhi4, e.d_xds, e.d_xn, e.d_mixed, N, gm);
    }
}

template<class Core, class Layer>
inline void run_gdn(Core & e, const Layer & lw, int N, int gi, bool tree_verify, bool fused, int tree_max_stack = -1) {
    const bool gm = e.plan.rdna2_610m && N > 1;
    if (fused) {
        if (e.plan.rdna2_610m) {
            k_quma_dense_w4a8_g32_soa_v2<1, true, 64, 64, 4><<<192, 64, 0, e.stream>>>(
                static_cast<const uint4 *>(lw.gdn_qkvz.ptr), scales(lw.gdn_qkvz),
                e.d_xlo4, e.d_xhi4, e.d_xds, e.d_qkvz, 12288, 2048, 0,
                GdnConv{lw.gdn_conv1d, e.d_gdn_conv[gi], e.d_conv_out});
        } else {
            k_quma_dense_w4a8_g32_soa_v2<1, true, 128, 64, 2><<<96, 128, 0, e.stream>>>(
                static_cast<const uint4 *>(lw.gdn_qkvz.ptr), scales(lw.gdn_qkvz),
                e.d_xlo4, e.d_xhi4, e.d_xds, e.d_qkvz, 12288, 2048, 0,
                GdnConv{lw.gdn_conv1d, e.d_gdn_conv[gi], e.d_conv_out});
        }
    } else {
        e.plan.project(e.stream, lw.gdn_qkvz.ptr, lw.gdn_qkvz.sc_off,
                     e.d_xlo4, e.d_xhi4, e.d_xds, e.d_qkvz, 12288, 2048, N, gm);
    }
    if (tree_verify) {
        e.plan.gate_ba(e.stream, lw.gdn_ba, e.d_mixed, lw.gdn_a, lw.gdn_dt_bias, e.d_gdn_ba_save[gi], N);
        k_quma_gdn_conv_silu_tree_norm_alg4<<<64, 128, 0, e.stream>>>(
            e.d_qkvz, lw.gdn_conv1d, e.d_gdn_conv[gi], e.d_gdn_conv_save[gi], e.d_gdn_qkv_save[gi],
            e.d_parent, N, e.hdr.rms_eps);
        const bool two_slot = (tree_max_stack < 0) ? (N > 6) : (tree_max_stack >= 2);
        if (!two_slot) {
            k_quma_gdn_recurrence_tree_alg4<1><<<dim3(32, 16), 64, 0, e.stream>>>(
                e.d_gdn_conv_save[gi], e.d_gdn_ba_save[gi], e.d_gdn_ssm[gi], e.d_attn_tmp,
                e.d_dfs_ops, e.d_dfs_n_ops);
        } else {
            k_quma_gdn_recurrence_tree_alg4<2><<<dim3(32, 16), 64, 0, e.stream>>>(
                e.d_gdn_conv_save[gi], e.d_gdn_ba_save[gi], e.d_gdn_ssm[gi], e.d_attn_tmp,
                e.d_dfs_ops, e.d_dfs_n_ops);
        }
    } else if (fused) {
        e.plan.gate(e.stream, lw.gdn_ba, e.d_mixed, e.d_ba, 64, N);
        k_quma_gdn_recurrence<true><<<dim3(32, 16), 64, 0, e.stream>>>(
            e.d_conv_out, e.d_ba, lw.gdn_a, lw.gdn_dt_bias, e.d_gdn_ssm[gi], e.d_attn_tmp, 1, 1, e.hdr.rms_eps,
            e.d_gdn_qkv_save[gi], e.d_kv_len + 1);
    } else {
        e.plan.gate_ba(e.stream, lw.gdn_ba, e.d_mixed, lw.gdn_a, lw.gdn_dt_bias, e.d_ba, N);
        k_quma_gdn_conv_silu_norm_alg4<<<64, 128, 0, e.stream>>>(
            e.d_qkvz, lw.gdn_conv1d, e.d_gdn_conv[gi], e.d_conv_out, N, 1, e.hdr.rms_eps);
        if (e.plan.rdna2_610m && N >= 16) {
            k_quma_gdn_recurrence_alg4_l4<<<dim3(32, 8), 64, 0, e.stream>>>(
                e.d_conv_out, e.d_ba, e.d_gdn_ssm[gi], e.d_attn_tmp, N, 1);
        } else {
            k_quma_gdn_recurrence_alg4<<<dim3(32, 16), 64, 0, e.stream>>>(
                e.d_conv_out, e.d_ba, e.d_gdn_ssm[gi], e.d_attn_tmp, N, 1);
        }
    }
    if (fused) {
        k_quma_gdn_norm_gated<<<32, 128, 0, e.stream>>>(
            e.d_attn_tmp, e.d_qkvz, lw.gdn_norm, nullptr, e.hdr.rms_eps, PackG32<false>{e.d_xlo4, e.d_xhi4, e.d_xds});
    } else if (e.plan.rdna2_610m && N >= 2) {
        k_quma_gdn_norm_gated<<<dim3(32, N), 128, 0, e.stream>>>(
            e.d_attn_tmp, e.d_qkvz, lw.gdn_norm, nullptr, e.hdr.rms_eps, PackG32GM<false, 128>{e.d_xlo4, e.d_xhi4, e.d_xds, N});
    } else {
        k_quma_gdn_norm_gated<<<dim3(32, N), 128, 0, e.stream>>>(
            e.d_attn_tmp, e.d_qkvz, lw.gdn_norm, e.d_attn_o, e.hdr.rms_eps);
    }
}

template<class Core, class Layer>
inline void run_ffn(Core & e, const Layer & lw, int N, bool fused) {
    run_hc_mix(e, lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up, lw.hc_ffn_inject, N, fused);
    const bool gm = e.plan.rdna2_610m && N > 1;
    const int gm_n = gm ? N : 0;
    const bool fuse_mt = !fused && e.plan.rdna2_610m && N >= 2;

    if (e.plan.rdna2_610m) {
        // Double L2-hot schedule on 2-CU RDNA 2:
        // 1) Run SharedExp immediately after hc_up_pack while d_xlo4/d_xhi4/d_xds are L2-hot.
        // 2) Run MoE immediately before fused k_quma_moe_shexp_hc_post while d_moe_pairs (8x larger
        //    than d_shexp_o) is L2-hot, eliminating both d_block_out round-trips and L2 evictions!
        if (!fused && !fuse_mt) k_quma_quant_split4_g32<<<dim3(8, N), 256, 0, e.stream>>>(e.d_mixed, e.d_xlo4, e.d_xhi4, e.d_xds, 2048, gm_n);
        quma_launch_dense_w4a8_splitk<4>(e.stream, lw.shexp_gu.ptr, lw.shexp_gu.sc_off, e.d_xlo4, e.d_xhi4, e.d_xds, e.d_splitk_buf, 1024, 2048, N, true, gm);
        k_quma_shexp_reduce_swiglu_split4_g32<4><<<dim3(2, N), 256, 0, e.stream>>>(e.d_splitk_buf, e.d_xlo4, e.d_xhi4, e.d_xds, N, gm_n);
        e.plan.project(e.stream, lw.shexp_dn.ptr, lw.shexp_dn.sc_off, e.d_xlo4, e.d_xhi4, e.d_xds, e.d_shexp_o, 2048, 512, N, gm);

        e.plan.gate(e.stream, lw.router, e.d_mixed, e.d_router_l, 256, N);
        e.plan.route(e.stream, N, e.d_router_l, e.d_ue, e.d_uo, e.d_uc, e.d_pt, e.d_pw, e.d_tpid, e.d_n_uniq);
        if (N >= 2) {
            k_quma_fwht256_quant_in_w32<<<dim3(4, N), 64, 0, e.stream>>>(e.d_mixed, e.d_signs_in, e.d_xq8, e.d_xsc, e.moe_gu_scale);
        } else {
            k_quma_fwht256_quant_in<<<dim3(8, N), 256, 0, e.stream>>>(e.d_mixed, e.d_signs_in, e.d_xq8, e.d_xsc, e.moe_gu_scale);
        }
        e.plan.moe_up(e.stream, N,
            lw.moe_gu, e.d_n_uniq, e.d_ue, e.d_uo, e.d_uc, e.d_pt, (const int4 *) e.d_xq8, e.d_xsc, e.d_hmid);
        if (e.moe_dn_is_vq4d_s10) {
            k_quma_moe_mid_fwht_quant_flat_w32<<<dim3(1, N * 8), 64, 0, e.stream>>>(e.d_hmid, e.d_signs_mid, e.d_hq8p, e.d_hsc, e.moe_dn_scale);
            e.plan.moe_down_vq4d_s10(e.stream, N, lw.moe_dn, e.d_n_uniq, e.d_ue, e.d_uo, e.d_uc, e.d_pw,
                          e.d_hq8p, e.d_hsc, e.d_moe_pairs);
        } else {
            k_quma_moe_mid_fwht_quant_pad<<<dim3(2, N * 8), 256, 0, e.stream>>>(e.d_hmid, e.d_signs_mid, e.d_hq8p, e.d_hsc, e.moe_dn_scale);
            e.plan.moe_down(e.stream, N, e.d_lut125, lw.moe_dn, e.d_n_uniq, e.d_ue, e.d_uo, e.d_uc, e.d_pt, e.d_pw,
                          e.d_hq8p, e.d_hsc, e.d_moe_pairs);
        }
        if (N == 1) {
            k_quma_moe_shexp_hc_post<2><<<dim3(2, 1), 256, 0, e.stream>>>(
                e.d_mixed, lw.shexp_gate, e.d_shexp_o, e.d_moe_pairs, e.d_tpid, e.d_hc_inj, e.d_res_hc);
        } else {
            k_quma_moe_shexp_hc_post<1><<<dim3(1, N), 256, 0, e.stream>>>(
                e.d_mixed, lw.shexp_gate, e.d_shexp_o, e.d_moe_pairs, e.d_tpid, e.d_hc_inj, e.d_res_hc);
        }
        return;
    }

    e.plan.gate(e.stream, lw.router, e.d_mixed, e.d_router_l, 256, N);
    e.plan.route(e.stream, N, e.d_router_l, e.d_ue, e.d_uo, e.d_uc, e.d_pt, e.d_pw, e.d_tpid, e.d_n_uniq);
    k_quma_fwht256_quant_in<<<dim3(8, N), 256, 0, e.stream>>>(e.d_mixed, e.d_signs_in, e.d_xq8, e.d_xsc, e.moe_gu_scale);
    e.plan.moe_up(e.stream, N,
        lw.moe_gu, e.d_n_uniq, e.d_ue, e.d_uo, e.d_uc, e.d_pt, (const int4 *) e.d_xq8, e.d_xsc, e.d_hmid);
    if (e.moe_dn_is_vq4d_s10) {
        k_quma_moe_mid_fwht_quant_flat<<<dim3(2, N * 8), 256, 0, e.stream>>>(e.d_hmid, e.d_signs_mid, e.d_hq8p, e.d_hsc, e.moe_dn_scale);
        e.plan.moe_down_vq4d_s10(e.stream, N, lw.moe_dn, e.d_n_uniq, e.d_ue, e.d_uo, e.d_uc, e.d_pw,
                      e.d_hq8p, e.d_hsc, e.d_moe_pairs);
    } else {
        k_quma_moe_mid_fwht_quant_pad<<<dim3(2, N * 8), 256, 0, e.stream>>>(e.d_hmid, e.d_signs_mid, e.d_hq8p, e.d_hsc, e.moe_dn_scale);
        e.plan.moe_down(e.stream, N, e.d_lut125, lw.moe_dn, e.d_n_uniq, e.d_ue, e.d_uo, e.d_uc, e.d_pt, e.d_pw,
                      e.d_hq8p, e.d_hsc, e.d_moe_pairs);
    }
    k_quma_moe_reduce_det<<<dim3(8, N), 256, 0, e.stream>>>(e.d_moe_pairs, e.d_tpid, e.d_block_out);

    if (!fused) k_quma_quant_split4_g32<<<dim3(8, N), 256, 0, e.stream>>>(e.d_mixed, e.d_xlo4, e.d_xhi4, e.d_xds, 2048, 0);
    quma_launch_dense_w4a8_splitk<4>(e.stream, lw.shexp_gu.ptr, lw.shexp_gu.sc_off, e.d_xlo4, e.d_xhi4, e.d_xds, e.d_splitk_buf, 1024, 2048, N, false, false);
    k_quma_shexp_reduce_swiglu_split4_g32<4><<<dim3(2, N), 256, 0, e.stream>>>(e.d_splitk_buf, e.d_xlo4, e.d_xhi4, e.d_xds, N, 0);
    quma_launch_dense_w4a8(e.stream, lw.shexp_dn.ptr, lw.shexp_dn.sc_off, e.d_xlo4, e.d_xhi4, e.d_xds, e.d_shexp_o, 2048, 512, N, false, false, e.plan.use_wmma());
    k_quma_shexp_gate_add_hc_post<<<dim3(1, N), 256, 0, e.stream>>>(
        e.d_mixed, lw.shexp_gate, e.d_shexp_o, e.d_block_out, e.d_hc_inj, e.d_res_hc);
}

template<class Core, class Layer>
inline void inject_ple(Core & e, const Layer & lw, int N, bool tree_verify) {
    const bool gm = e.plan.rdna2_610m && N > 1;
    const int gm_n = gm ? N : 0;
    k_quma_quant_split4_g32<<<dim3(8, N), 256, 0, e.stream>>>(e.d_ple_emb, e.d_xlo4, e.d_xhi4, e.d_xds, 2048, gm_n);
    if (e.plan.rdna2_610m) {
        e.plan.project(e.stream, lw.ple_key.ptr, lw.ple_key.sc_off, e.d_xlo4, e.d_xhi4, e.d_xds, e.d_ple_key, 8192, 2048, N, gm);
        e.plan.project(e.stream, lw.ple_value.ptr, lw.ple_value.sc_off, e.d_xlo4, e.d_xhi4, e.d_xds, e.d_ple_val, 2048, 2048, N, gm);
    } else {
        quma_launch_dense_w4a8(e.stream, lw.ple_key.ptr, lw.ple_key.sc_off, e.d_xlo4, e.d_xhi4, e.d_xds, e.d_ple_key, 8192, 2048, N, false, false, e.plan.use_wmma());
        quma_launch_dense_w4a8(e.stream, lw.ple_value.ptr, lw.ple_value.sc_off, e.d_xlo4, e.d_xhi4, e.d_xds, e.d_ple_val, 2048, 2048, N, false, false, e.plan.use_wmma());
    }
    k_quma_ple_gate_norm<<<dim3(4, N), 256, 0, e.stream>>>(
        e.d_ple_key, e.d_ple_val, e.d_res_hc, lw.ple_norm_key, lw.ple_norm_query, lw.ple_norm_conv,
        e.d_ple_gated, e.d_ple_cin, e.hdr.rms_eps);
    if (tree_verify) {
        k_quma_ple_conv_add_tree<<<32, 256, 0, e.stream>>>(
            e.d_res_hc, e.d_ple_gated, e.d_ple_cin, lw.ple_conv1d, e.d_ple_conv, e.d_parent, N);
    } else {
        k_quma_ple_conv_add<<<32, 256, 0, e.stream>>>(
            e.d_res_hc, e.d_ple_gated, e.d_ple_cin, lw.ple_conv1d, e.d_ple_conv, N, 1);
    }
}

template<class Core>
inline void enqueue_40L_layers(Core & e, int N, bool tree_verify = false, int tree_max_stack = -1) {
    const bool fused = e.plan.fuse_decode(N, tree_verify);
    const bool gm = e.plan.rdna2_610m && N > 1;
    const int gm_n = gm ? N : 0;
    const bool fuse_mt = !fused && e.plan.rdna2_610m && N >= 2;
    k_quma_hc_init<<<dim3(8, N), 256, 0, e.stream>>>(e.d_embd, e.d_res_hc, N);

    for (int L = 0; L < 40; ++L) {
        const auto & lw = e.layers[L];
        if (lw.has_ple) inject_ple(e, lw, N, tree_verify);

        run_hc_mix(e, lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up, lw.hc_attn_inject, N, fused);
        if (e.tap_enabled && L >= 20 && L <= 36 && ((L - 20) & 3) == 0) {
            k_quma_tap_copy<<<dim3(8, N), 256, 0, e.stream>>>(e.d_mixed, e.d_tap_feats, (L - 20) >> 2);
        }
        if (!fused && !fuse_mt) k_quma_quant_split4_g32<<<dim3(8, N), 256, 0, e.stream>>>(e.d_mixed, e.d_xlo4, e.d_xhi4, e.d_xds, 2048, gm_n);

        if (!lw.is_full_attn) {
            run_gdn(e, lw, N, e.gdn_idx[L], tree_verify, fused, tree_max_stack);
        } else {
            const int ai = e.attn_idx[L];
            e.plan.project(e.stream, lw.attn_qkv.ptr, lw.attn_qkv.sc_off, e.d_xlo4, e.d_xhi4, e.d_xds, e.d_qkvz, 9216, 2048, N, gm);
            k_quma_attn_prep_imrope_kv<<<dim3(18, N), 256, 0, e.stream>>>(
                e.d_qkvz, lw.attn_q_norm, lw.attn_k_norm, e.d_pos, e.d_kv_len, e.d_attn_tmp, e.d_kv_k[ai], e.d_kv_v[ai],
                e.hdr.rms_eps, e.hdr.rope_theta);
            if (e.plan.rdna2_610m) {
                quma_launch_gqa_attn_gated(
                    e.stream, e.d_attn_tmp, e.d_qkvz, e.d_kv_k[ai], e.d_kv_v[ai],
                    tree_verify ? e.d_tmask : nullptr, e.d_kv_len, nullptr, e.d_logits, N,
                    e.d_xlo4, e.d_xhi4, e.d_xds, gm_n);
            } else {
                quma_launch_gqa_attn_gated(
                    e.stream, e.d_attn_tmp, e.d_qkvz, e.d_kv_k[ai], e.d_kv_v[ai],
                    tree_verify ? e.d_tmask : nullptr, e.d_kv_len, e.d_attn_o, e.d_logits, N);
            }
        }

        if ((!fused && !fuse_mt) || (lw.is_full_attn && !e.plan.rdna2_610m)) {
            k_quma_quant_split4_g32<<<dim3(16, N), 256, 0, e.stream>>>(e.d_attn_o, e.d_xlo4, e.d_xhi4, e.d_xds, 4096, gm_n);
        }
        const auto & out = lw.is_full_attn ? lw.attn_o : lw.gdn_out;
        if (fused) {
            if (e.plan.rdna2_610m) {
                k_quma_dense_w4a8_g32_soa_v2<1, true, 64, 128, 4><<<32, 64, 0, e.stream>>>(
                    static_cast<const uint4 *>(out.ptr), scales(out), e.d_xlo4, e.d_xhi4, e.d_xds,
                    nullptr, 2048, 4096, 0, Residual{e.d_res_hc, e.d_hc_inj});
            } else {
                k_quma_dense_w4a8_g32_soa_v2<1, true, 64, 128, 8><<<32, 64, 0, e.stream>>>(
                    static_cast<const uint4 *>(out.ptr), scales(out), e.d_xlo4, e.d_xhi4, e.d_xds,
                    nullptr, 2048, 4096, 0, Residual{e.d_res_hc, e.d_hc_inj});
            }
        } else if (fuse_mt) {
            e.plan.project_residual(e.stream, out.ptr, out.sc_off, e.d_xlo4, e.d_xhi4, e.d_xds,
                                    e.d_res_hc, e.d_hc_inj, 2048, 4096, N);
        } else {
            e.plan.project(e.stream, out.ptr, out.sc_off, e.d_xlo4, e.d_xhi4, e.d_xds, e.d_block_out, 2048, 4096, N, gm);
            k_quma_hc_post_combine<<<dim3(8, N), 256, 0, e.stream>>>(e.d_res_hc, e.d_block_out, e.d_hc_inj);
        }

        run_ffn(e, lw, N, fused);
    }
}

template<class Core>
inline void enqueue_head_logits(Core & e, int N, bool tree_verify = false,
                                bool need_full_logits = true, bool need_top1 = true) {
    const bool fused = e.plan.fuse_decode(N, tree_verify);
    const bool gm = e.plan.rdna2_610m && N > 1;
    const int gm_n = gm ? N : 0;
    const bool fuse_mt = !fused && e.plan.rdna2_610m && N >= 2;
    if (N <= 8) {
        const bool skip_head_pack = e.lm_head_is_lm4;
        run_hc_mix(e, e.head_hc_norm, e.head_hc_down, e.head_hc_up, nullptr, N, fused, skip_head_pack);
        if (e.lm_head_is_lm4) {
            k_quma_quant_i8_g32<<<dim3(8, N), 256, 0, e.stream>>>(e.d_mixed, e.d_xlo4, (float *) e.d_xds, 2048, gm_n);
            if (!need_full_logits && tree_verify && e.plan.rdna2_610m && N >= 5) {
                quma_launch_lm4_g32_argmax(e.stream, e.lm_head.ptr, e.lm_head.sc_off,
                                           (const int32_t *) e.d_xlo4, (const float *) e.d_xds,
                                           e.d_logits, e.d_top1, e.d_top1_v, (int) e.hdr.vocab_size, 2048, N);
                return;
            }
            quma_launch_lm4_g32(e.stream, e.lm_head.ptr, e.lm_head.sc_off, (const int32_t *) e.d_xlo4, (const float *) e.d_xds, e.d_logits, (int) e.hdr.vocab_size, 2048, N, true, e.plan.rdna2_610m, gm);
        } else {
            if (!fused && !fuse_mt) k_quma_quant_split4_g32<<<dim3(8, N), 256, 0, e.stream>>>(e.d_mixed, e.d_xlo4, e.d_xhi4, e.d_xds, 2048, gm_n);
            e.plan.project(e.stream, e.lm_head.ptr, e.lm_head.sc_off, e.d_xlo4, e.d_xhi4, e.d_xds, e.d_logits, (int) e.hdr.vocab_size, 2048, N, gm);
        }
        if (need_top1) {
            e.plan.argmax(e.stream, e.d_logits, e.hdr.vocab_size, N, e.d_top1, e.d_top1_v, e.d_splitk_buf);
        }
    } else {
        // For N > 8 (prefill tail), only token N - 1 needs logits; run final head_hc_mix on 1 token on RDNA 2!
        const float * last_mixed = e.d_mixed + (size_t)(N - 1) * 2048;
        if (e.plan.rdna2_610m) {
            const float * last_res = e.d_res_hc + (size_t)(N - 1) * 8192;
            k_quma_hc_norm_split4_g32<<<dim3(4, 1), 256, 0, e.stream>>>(
                last_res, e.head_hc_norm, nullptr, e.d_xn, e.d_hc_inj_part, e.d_xlo4, e.d_xhi4, e.d_xds, e.hdr.rms_eps, 0);
            quma_launch_dense_w4a8_splitk<16>(e.stream, e.head_hc_down.ptr, e.head_hc_down.sc_off,
                e.d_xlo4, e.d_xhi4, e.d_xds, e.d_splitk_buf, 256, 8192, 1, true, false);
            k_quma_hc_lo_reduce_silu_split4_g32<16><<<dim3(1, 1), 256, 0, e.stream>>>(
                e.d_splitk_buf, e.d_hc_inj_part, nullptr, e.d_xlo4, e.d_xhi4, e.d_xds, 1, 0);
            e.plan.hc_up(e.stream, e.head_hc_up.ptr, e.head_hc_up.sc_off,
                e.d_xlo4, e.d_xhi4, e.d_xds, e.d_xn, e.d_mixed, 1, false);
            last_mixed = e.d_mixed;
        } else {
            run_hc_mix(e, e.head_hc_norm, e.head_hc_down, e.head_hc_up, nullptr, N, fused, true);
        }
        if (e.lm_head_is_lm4) {
            k_quma_quant_i8_g32<<<dim3(8, 1), 256, 0, e.stream>>>(last_mixed, e.d_xlo4, (float *) e.d_xds, 2048);
            quma_launch_lm4_g32(e.stream, e.lm_head.ptr, e.lm_head.sc_off, (const int32_t *) e.d_xlo4, (const float *) e.d_xds, e.d_logits, (int) e.hdr.vocab_size, 2048, 1, true, e.plan.rdna2_610m);
        } else {
            k_quma_quant_split4_g32<<<dim3(8, 1), 256, 0, e.stream>>>(last_mixed, e.d_xlo4, e.d_xhi4, e.d_xds, 2048);
            quma_launch_dense_w4a8(e.stream, e.lm_head.ptr, e.lm_head.sc_off, e.d_xlo4, e.d_xhi4, e.d_xds, e.d_logits, (int) e.hdr.vocab_size, 2048, 1, true);
        }
        if (need_top1) {
            e.plan.argmax(e.stream, e.d_logits, e.hdr.vocab_size, 1, e.d_top1 + N - 1, e.d_top1_v + N - 1, e.d_splitk_buf);
        }
    }
}

template<class Core>
inline void enqueue_40L_body(Core & e, int N, bool compute_logits, bool tree_verify = false,
                             int tree_max_stack = -1, bool need_full_logits = true, bool need_top1 = true) {
    enqueue_40L_layers(e, N, tree_verify, tree_max_stack);
    if (compute_logits) enqueue_head_logits(e, N, tree_verify, need_full_logits, need_top1);
}

} // namespace quma_gfx11
