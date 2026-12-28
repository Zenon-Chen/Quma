// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-5800H — Backend-Agnostic Qwen4-35B-A3B + Fast-MTP (blk.40) Inference Engine
#include "quma_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

namespace quma {

namespace {

static void make_rademacher(float * out, int K, uint32_t seed) {
    uint32_t s = seed;
    for (int i = 0; i < K; ++i) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        out[i] = (s & 1u) ? -1.0f : 1.0f;
    }
}

static inline uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

static inline double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

static inline uint64_t xorshift64star(uint64_t & x) {
    if (x == 0) x = 0x9E3779B97F4A7C15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    return x * 2685821657736338717ULL;
}

} // namespace

QumaEngine::~QumaEngine() {
    shutdown();
}

void QumaEngine::destroy_dflash_graphs() {
    if (!backend_) return;
    for (int a = 1; a <= 7; ++a) {
        if (dflash_graphs_[a].valid()) {
            backend_->graph_destroy(dflash_graphs_[a]);
            dflash_graphs_[a] = {};
        }
    }
}

void QumaEngine::destroy_graphs() {
    if (!backend_) return;
    for (int n = 1; n <= MAX_VERIFY_N; ++n) {
        if (seq_graphs_[n].valid()) {
            backend_->graph_destroy(seq_graphs_[n]);
            seq_graphs_[n] = {};
        }
        if (chain_graphs_[n].valid()) {
            backend_->graph_destroy(chain_graphs_[n]);
            chain_graphs_[n] = {};
        }
        if (tree_graphs_[n].valid()) {
            backend_->graph_destroy(tree_graphs_[n]);
            tree_graphs_[n] = {};
        }
    }
    if (mtp_step_graph_.valid()) {
        backend_->graph_destroy(mtp_step_graph_);
        mtp_step_graph_ = {};
    }
    destroy_dflash_graphs();
}

void QumaEngine::clear_draft_vocab_map() {
    if (backend_) {
        if (mtp_step_graph_.valid()) {
            backend_->graph_destroy(mtp_step_graph_);
            mtp_step_graph_ = {};
        }
        destroy_dflash_graphs();
        if (draft_lm_buf_.gpu_va) {
            backend_->free_buf(draft_lm_buf_);
        }
    }
    draft_lm_buf_   = {};
    draft_lm_qs_va_ = 0;
    draft_lm_sc_va_ = 0;
    draft_id_map_.clear();
}

bool QumaEngine::set_draft_vocab_map(const std::vector<int32_t> & ids, double * out_slice_ms) {
    if (!initialized_ || !backend_) return false;
    const auto t0 = std::chrono::steady_clock::now();
    clear_draft_vocab_map();

    if (ids.empty()) {
        if (out_slice_ms) *out_slice_ms = elapsed_ms(t0);
        return true;
    }
    const uint32_t V_full = model_.hdr.vocab_size;
    if ((ids.size() % 64u) != 0u || ids.size() >= (size_t) V_full) {
        std::fprintf(stderr, "[QumaEngine] Invalid bilingual draft vocab size %zu (must be %%64 and < %u)\n",
                     ids.size(), V_full);
        return false;
    }
    for (int32_t id : ids) {
        if (id < 0 || (uint32_t) id >= V_full) {
            std::fprintf(stderr, "[QumaEngine] Draft vocab ID %d out of range [0, %u)\n", id, V_full);
            return false;
        }
    }

    const uint32_t K = model_.hdr.d_model ? model_.hdr.d_model : 2048u;
    if ((K % 32u) != 0u || !model_.lm_head.qs_va || !model_.lm_head.sc_va) return false;
    const uint32_t K_g          = K / 32u;
    const uint64_t qs_blk_bytes = (uint64_t) K_g * 64ULL * 16ULL; // [K/32, 64 lanes, uint4] = 65536 B @ K=2048
    const uint64_t sc_blk_bytes = (uint64_t) K_g * 64ULL * 2ULL;  // [K/32, 64 lanes, fp16]  =  8192 B @ K=2048
    const uint64_t n_dst_blks   = ids.size() / 64ULL;
    const uint64_t dst_qs_bytes = n_dst_blks * qs_blk_bytes;
    const uint64_t dst_sc_bytes = n_dst_blks * sc_blk_bytes;

    std::vector<uint8_t> h_dst((size_t)(dst_qs_bytes + dst_sc_bytes), 0);
    std::vector<uint8_t> h_src_qs((size_t) qs_blk_bytes);
    std::vector<uint8_t> h_src_sc((size_t) sc_blk_bytes);

    int64_t cached_blk = -1;
    for (size_t dst_r = 0; dst_r < ids.size(); ++dst_r) {
        const uint32_t orig_r = (uint32_t) ids[dst_r];
        const int64_t  s_blk  = (int64_t)(orig_r >> 6);
        const uint32_t s_lane = orig_r & 63u;
        if (s_blk != cached_blk) {
            if (!backend_->copy_d2h(h_src_qs.data(), model_.lm_head.qs_va + (uint64_t) s_blk * qs_blk_bytes, (size_t) qs_blk_bytes) ||
                !backend_->copy_d2h(h_src_sc.data(), model_.lm_head.sc_va + (uint64_t) s_blk * sc_blk_bytes, (size_t) sc_blk_bytes)) {
                return false;
            }
            cached_blk = s_blk;
        }
        const uint64_t d_blk  = dst_r >> 6;
        const uint32_t d_lane = (uint32_t)(dst_r & 63u);
        uint8_t * dst_qs_blk  = h_dst.data() + d_blk * qs_blk_bytes;
        uint8_t * dst_sc_blk  = h_dst.data() + dst_qs_bytes + d_blk * sc_blk_bytes;
        for (uint32_t g = 0; g < K_g; ++g) {
            const size_t s_qoff = ((size_t) g * 64u + s_lane) * 16u;
            const size_t d_qoff = ((size_t) g * 64u + d_lane) * 16u;
            std::memcpy(dst_qs_blk + d_qoff, h_src_qs.data() + s_qoff, 16u);
            const size_t s_soff = ((size_t) g * 64u + s_lane) * 2u;
            const size_t d_soff = ((size_t) g * 64u + d_lane) * 2u;
            std::memcpy(dst_sc_blk + d_soff, h_src_sc.data() + s_soff, 2u);
        }
    }

    draft_lm_buf_ = backend_->alloc_vram(h_dst.size(), false);
    if (!draft_lm_buf_.gpu_va) {
        std::fprintf(stderr, "[QumaEngine] Failed to allocate %.1f MiB UMA buffer for bilingual draft lm_head\n",
                     h_dst.size() / 1048576.0);
        return false;
    }
    if (!backend_->copy_h2d(draft_lm_buf_.gpu_va, h_dst.data(), h_dst.size())) {
        clear_draft_vocab_map();
        return false;
    }
    draft_lm_qs_va_ = draft_lm_buf_.gpu_va;
    draft_lm_sc_va_ = draft_lm_buf_.gpu_va + dst_qs_bytes;
    draft_id_map_   = ids;
    if (out_slice_ms) *out_slice_ms = elapsed_ms(t0);
    return true;
}

void QumaEngine::unload_dflash() {
    destroy_dflash_graphs();
    // Invalidate target graphs so k_quma_df2_tap_copy is removed cleanly if target continues without DFlash2
    if (backend_) {
        for (int n = 1; n <= MAX_VERIFY_N; ++n) {
            if (seq_graphs_[n].valid())   { backend_->graph_destroy(seq_graphs_[n]);   seq_graphs_[n]   = {}; }
            if (chain_graphs_[n].valid()) { backend_->graph_destroy(chain_graphs_[n]); chain_graphs_[n] = {}; }
            if (tree_graphs_[n].valid())  { backend_->graph_destroy(tree_graphs_[n]);  tree_graphs_[n]  = {}; }
        }
        if (df2_scratch_buf_.gpu_va) backend_->free_buf(df2_scratch_buf_);
        if (df2_kv_buf_.gpu_va)      backend_->free_buf(df2_kv_buf_);
    }
    df2_.unload();
    df2_kv_buf_      = {};
    df2_scratch_buf_ = {};
    for (int i = 0; i < 5; ++i) { d_df2_kv_k_[i] = 0; d_df2_kv_v_[i] = 0; }
    d_tap_feats_ = d_df2_tap_gather_ = d_df2_inj_h_ = d_df2_cur_ = d_df2_norm_ = 0;
    d_df2_dyn_ = d_df2_qkv_ = d_df2_q_rope_ = d_df2_attn_o_ = d_df2_proj_o_ = 0;
    d_df2_ffn_gu_ = d_df2_ffn_mid_ = d_df2_gate_ = d_df2_xf16_ = d_df2_xsc_ = d_df2_kv_ctx_ = 0;
    d_df2_path_ = d_df2_part_ids_ = d_df2_part_vals_ = d_df2_top_ids_ = d_df2_top_vals_ = 0;
    for (int L = 0; L < N_LAYERS; ++L) df2_tap_slot_[L] = -1;
    df2_kv_ctx_       = 0;
    df2_ema_acc_      = 4.2f;
    df2_adapt_acc_    = 8.2f;
    df2_adapt_try_    = 10.0f;
    df2_adapt_last_d_ = 0;
}

bool QumaEngine::load_dflash(const char * qdf_path) {
    if (!initialized_ || !backend_ || !qdf_path || !qdf_path[0]) return false;
    unload_dflash();

    if (!df2_.load(*backend_, qdf_path)) {
        std::fprintf(stderr, "[QumaEngine] Failed to load DFlash2 .qdf from %s\n", qdf_path);
        return false;
    }

    // Verify required DFlash2 kernels exist in loaded code object
    bool k_ok = k_.df2_tap_copy.id && k_.df2_gather_tap.id && k_.df2_rmsnorm_quant.id &&
                k_.df2_conv_in_quant.id && k_.df2_conv_out_add.id && k_.df2_qk_rope_kv.id &&
                k_.df2_gqa_attn.id && k_.df2_swiglu_quant.id && k_.df2_topk16_s1.id && k_.df2_topk16_merge.id;
    if (df2_.uses_w8()) {
        for (int n = 1; n <= MAX_VERIFY_N; ++n) k_ok &= (k_.dense_w8_g32[n].id != 0);
    }
    if (!k_ok) {
        std::fprintf(stderr, "[QumaEngine] Missing required DFlash2 / W8A16_G32 kernel symbols in HSACO\n");
        unload_dflash();
        return false;
    }

    // Map target_layers[0..4] (attn_input indices, e.g. {20,24,28,32,36}) -> tap slot 0..4
    for (int L = 0; L < N_LAYERS; ++L) df2_tap_slot_[L] = -1;
    for (uint32_t k = 0; k < df2_.hdr.n_target_layers && k < 5u; ++k) {
        const int lid = df2_.hdr.target_layers[k];
        if (lid >= 0 && lid < N_LAYERS) df2_tap_slot_[lid] = (int) k;
    }

    // Allocate DFlash2 KV cache [5, 2, max_ctx, 2, 128] F16 (~20 MiB @ 4K ctx)
    const uint64_t kv_one = align_up((uint64_t) cfg_.max_ctx * 2ULL * 128ULL * sizeof(uint16_t), QUMA_ALIGN);
    const uint64_t kv_tot = 5ULL * 2ULL * kv_one + 4096ULL;
    df2_kv_buf_ = backend_->alloc_vram((size_t) kv_tot, false);
    if (!df2_kv_buf_.gpu_va) df2_kv_buf_ = backend_->alloc_gtt((size_t) kv_tot, true);
    if (!df2_kv_buf_.gpu_va) {
        unload_dflash();
        return false;
    }
    uint64_t kvp = df2_kv_buf_.gpu_va;
    for (int L = 0; L < 5; ++L) {
        d_df2_kv_k_[L] = kvp; kvp += kv_one;
        d_df2_kv_v_[L] = kvp; kvp += kv_one;
    }

    // Allocate DFlash2 dedicated scratch arena (~2.5 MiB)
    auto layout_df2_scratch = [&](uint64_t base_va) -> uint64_t {
        uint64_t cur = base_va;
        auto sub = [&](uint64_t & dst, uint64_t bytes) {
            if (base_va != 0) dst = cur;
            cur += align_up(bytes, QUMA_ALIGN);
        };
        sub(d_tap_feats_,      MAX_VERIFY_N * 10240ULL * 4);
        sub(d_df2_tap_gather_, MAX_VERIFY_N * 10240ULL * 4);
        sub(d_df2_inj_h_,      MAX_VERIFY_N * 2048ULL  * 4);
        sub(d_df2_cur_,        MAX_VERIFY_N * 2048ULL  * 4);
        sub(d_df2_norm_,       MAX_VERIFY_N * 2048ULL  * 4);
        sub(d_df2_dyn_,        MAX_VERIFY_N * 512ULL   * 4);
        sub(d_df2_qkv_,        MAX_VERIFY_N * 2560ULL  * 4);
        sub(d_df2_q_rope_,     MAX_VERIFY_N * 2048ULL  * 4);
        sub(d_df2_attn_o_,     MAX_VERIFY_N * 2048ULL  * 4);
        sub(d_df2_proj_o_,     MAX_VERIFY_N * 2048ULL  * 4);
        sub(d_df2_ffn_gu_,     MAX_VERIFY_N * 12288ULL * 4);
        sub(d_df2_ffn_mid_,    MAX_VERIFY_N * 6144ULL  * 4);
        sub(d_df2_gate_,       7ULL * 256ULL * 4);
        sub(d_df2_xf16_,       MAX_VERIFY_N * 10240ULL * 2);
        sub(d_df2_xsc_,        MAX_VERIFY_N * 320ULL   * 4);
        sub(d_df2_kv_ctx_,     16ULL);
        sub(d_df2_path_,       64ULL);
        sub(d_df2_part_ids_,   7ULL * 256ULL * 4);
        sub(d_df2_part_vals_,  7ULL * 256ULL * 4);
        sub(d_df2_top_ids_,    7ULL * 16ULL  * 4);
        sub(d_df2_top_vals_,   7ULL * 16ULL  * 4);
        return cur - base_va;
    };
    const uint64_t sc_tot = layout_df2_scratch(0) + 4096ULL;
    df2_scratch_buf_ = backend_->alloc_vram((size_t) sc_tot, false);
    if (!df2_scratch_buf_.gpu_va) df2_scratch_buf_ = backend_->alloc_gtt((size_t) sc_tot, true);
    if (!df2_scratch_buf_.gpu_va) {
        unload_dflash();
        return false;
    }
    (void) layout_df2_scratch(df2_scratch_buf_.gpu_va);

    if (!backend_->memset_async(df2_kv_buf_.gpu_va, 0, df2_kv_buf_.size) || !backend_->sync()) {
        unload_dflash();
        return false;
    }

    // Invalidate any pre-existing target graphs so they rebuild WITH k_quma_df2_tap_copy baked in!
    for (int n = 1; n <= MAX_VERIFY_N; ++n) {
        if (seq_graphs_[n].valid())   { backend_->graph_destroy(seq_graphs_[n]);   seq_graphs_[n]   = {}; }
        if (chain_graphs_[n].valid()) { backend_->graph_destroy(chain_graphs_[n]); chain_graphs_[n] = {}; }
        if (tree_graphs_[n].valid())  { backend_->graph_destroy(tree_graphs_[n]);  tree_graphs_[n]  = {}; }
    }
    df2_kv_ctx_       = 0;
    df2_ema_acc_      = 4.2f;
    df2_adapt_acc_    = 8.2f;
    df2_adapt_try_    = 10.0f;
    df2_adapt_last_d_ = 0;
    return true;
}

void QumaEngine::shutdown() {
    unload_dflash();
    clear_draft_vocab_map();
    destroy_graphs();
    ple_.close();
    model_.unload();
    if (backend_) {
        if (scratch_buf_.gpu_va) backend_->free_buf(scratch_buf_);
        if (state_buf_.gpu_va)   backend_->free_buf(state_buf_);
        backend_ = nullptr;
    }
    initialized_ = false;
    kv_len_ = 0;
    mtp_kv_len_ = 0;
    last_tok_[0] = -1;
    last_tok_[1] = -1;
}

bool QumaEngine::resolve_kernels() {
    k_ = {};
    char sym[128];

    auto req = [&](KernelHandle & dst, const char * name) -> bool {
        dst = backend_->get_kernel(name);
        if (!dst.id) {
            std::fprintf(stderr, "[QumaEngine] Missing required kernel symbol: %s\n", name);
            return false;
        }
        return true;
    };

    bool ok = true;
    ok &= req(k_.quant_f16_g32, QUMA_K_QUANT_F16_G32);
    ok &= req(k_.quant_f16_g64, QUMA_K_QUANT_F16_G64);

    for (int n = 1; n <= MAX_VERIFY_N; ++n) {
        std::snprintf(sym, sizeof(sym), QUMA_K_DENSE_W4_G32_FMT, n);
        ok &= req(k_.dense_w4_g32[n], sym);
        std::snprintf(sym, sizeof(sym), QUMA_K_DENSE_W8_G32_FMT, n);
        k_.dense_w8_g32[n] = backend_->get_kernel(sym);
        std::snprintf(sym, sizeof(sym), QUMA_K_DENSE_W4_SPLITK_FMT, 4, n);
        ok &= req(k_.dense_w4_sk4[n], sym);
        std::snprintf(sym, sizeof(sym), QUMA_K_DENSE_W4_SPLITK_FMT, 16, n);
        ok &= req(k_.dense_w4_sk16[n], sym);
        std::snprintf(sym, sizeof(sym), QUMA_K_MATVEC_F16_SPLITK_FMT, 1, n);
        ok &= req(k_.matvec_f16_sk1[n], sym);
        std::snprintf(sym, sizeof(sym), QUMA_K_MATVEC_F16_SPLITK_FMT, 4, n);
        k_.matvec_f16_sk4[n] = backend_->get_kernel(sym);
        std::snprintf(sym, sizeof(sym), QUMA_K_MATVEC_F16_SPLITK_FMT, 8, n);
        k_.matvec_f16_sk8[n] = backend_->get_kernel(sym);
        std::snprintf(sym, sizeof(sym), QUMA_K_HC_UP_PRE_GATED_FMT, n);
        ok &= req(k_.hc_up_pre[n], sym);
    }

    ok &= req(k_.hc_init,          QUMA_K_HC_INIT);
    ok &= req(k_.hc_norm_quant,    QUMA_K_HC_NORM_QUANT);
    ok &= req(k_.hc_lo_reduce,     QUMA_K_HC_LO_REDUCE);
    ok &= req(k_.hc_post,          QUMA_K_HC_POST);
    ok &= req(k_.ple_gate_norm,    QUMA_K_PLE_GATE_NORM);
    ok &= req(k_.ple_conv,         QUMA_K_PLE_CONV);
    ok &= req(k_.gdn_conv,         QUMA_K_GDN_CONV);
    ok &= req(k_.gdn_rec_seq,      QUMA_K_GDN_REC_SEQ);
    ok &= req(k_.gdn_rec_tree1,    QUMA_K_GDN_REC_TREE1);
    ok &= req(k_.gdn_rec_tree2,    QUMA_K_GDN_REC_TREE2);
    ok &= req(k_.gdn_norm_gated,   QUMA_K_GDN_NORM_GATED);
    ok &= req(k_.gdn_conv_commit30,QUMA_K_GDN_CONV_COMMIT30);
    ok &= req(k_.gdn_rec_commit30, QUMA_K_GDN_REC_COMMIT30);
    ok &= req(k_.qsa_prep_rope_kv, QUMA_K_QSA_PREP_ROPE_KV);
    ok &= req(k_.qsa_gqa_gated,    QUMA_K_QSA_GQA_GATED);
    ok &= req(k_.qsa_kv_compact,   QUMA_K_QSA_KV_COMPACT);
    ok &= req(k_.router_topk_dedup,QUMA_K_ROUTER_TOPK_DEDUP);
    ok &= req(k_.moe_reduce_det,   QUMA_K_MOE_REDUCE_DET);
    ok &= req(k_.shexp_reduce_sk4, QUMA_K_SHEXP_REDUCE_SK4);
    ok &= req(k_.shexp_gate_hc_post, QUMA_K_SHEXP_GATE_HC_POST);
    ok &= req(k_.argmax_vocab,     QUMA_K_ARGMAX_VOCAB);

    // Optional/mode-dependent MoE + FWHT kernels
    k_.fwht256_quant   = backend_->get_kernel(QUMA_K_FWHT256_QUANT);
    k_.moe_gu_w4g64    = backend_->get_kernel(QUMA_K_MOE_GU_W4G64);
    k_.moe_dn_w4g64    = backend_->get_kernel(QUMA_K_MOE_DN_W4G64);
    k_.moe_gu_4abm     = backend_->get_kernel(QUMA_K_MOE_GU_4ABM);
    k_.moe_dn_4abm     = backend_->get_kernel(QUMA_K_MOE_DN_4ABM);
    k_.moe_gu_4a_exact = backend_->get_kernel(QUMA_K_MOE_GU_4A_EXACT);
    k_.moe_dn_4a_exact = backend_->get_kernel(QUMA_K_MOE_DN_4A_EXACT);
    k_.moe_gu_base5    = backend_->get_kernel(QUMA_K_MOE_GU_BASE5);
    k_.moe_dn_base5    = backend_->get_kernel(QUMA_K_MOE_DN_BASE5);

    auto check_moe_dtype = [&](uint32_t dt, bool is_dn) -> bool {
        switch (dt) {
            case QUMA_W4A16_G64_SOA:      return (is_dn ? k_.moe_dn_w4g64.id    : k_.moe_gu_w4g64.id) != 0;
            case QUMA_BASE5_F16_G256_SOA: return k_.fwht256_quant.id != 0 && (is_dn ? k_.moe_dn_base5.id    : k_.moe_gu_base5.id) != 0;
            case QUMA_4A_BITMASK_F16_SOA: return k_.fwht256_quant.id != 0 && (is_dn ? k_.moe_dn_4abm.id     : k_.moe_gu_4abm.id) != 0;
            case QUMA_4A_EXACT_F16_SOA:   return k_.fwht256_quant.id != 0 && (is_dn ? k_.moe_dn_4a_exact.id : k_.moe_gu_4a_exact.id) != 0;
            default:                      return false;
        }
    };

    switch (model_.hdr.moe_mode) {
        case QUMA_MOE_ALL_W4G64:
            ok &= (k_.moe_gu_w4g64.id != 0 && k_.moe_dn_w4g64.id != 0);
            break;
        case QUMA_MOE_ALL_BASE5:
            ok &= (k_.fwht256_quant.id != 0 && k_.moe_gu_base5.id != 0 && k_.moe_dn_base5.id != 0);
            break;
        case QUMA_MOE_MIXED_4ABM_BASE5:
            ok &= (k_.fwht256_quant.id != 0 && k_.moe_gu_4abm.id != 0 && k_.moe_dn_base5.id != 0);
            break;
        case QUMA_MOE_ALL_4ABM:
            ok &= (k_.fwht256_quant.id != 0 && k_.moe_gu_4abm.id != 0 && k_.moe_dn_4abm.id != 0);
            break;
        case QUMA_MOE_ALL_4A_EXACT:
            ok &= (k_.fwht256_quant.id != 0 && k_.moe_gu_4a_exact.id != 0 && k_.moe_dn_4a_exact.id != 0);
            break;
        case QUMA_MOE_PER_LAYER_MIX:
            for (int L = 0; L < N_LAYERS; ++L) {
                if (model_.layers[L].moe_gu.base_va) ok &= check_moe_dtype(model_.layers[L].moe_gu.dtype, false);
                if (model_.layers[L].moe_dn.base_va) ok &= check_moe_dtype(model_.layers[L].moe_dn.dtype, true);
            }
            if (model_.mtp.present) {
                ok &= check_moe_dtype(model_.mtp.layer.moe_gu.dtype, false);
                ok &= check_moe_dtype(model_.mtp.layer.moe_dn.dtype, true);
            }
            break;
        default:
            ok = false;
            break;
    }

    if (model_.mtp.present) {
        ok &= req(k_.mtp_prologue, QUMA_K_MTP_PROLOGUE);
    }

    // Optional DFlash2 core ops (verified required in load_dflash())
    k_.df2_tap_copy      = backend_->get_kernel(QUMA_K_DF2_TAP_COPY);
    k_.df2_gather_tap    = backend_->get_kernel(QUMA_K_DF2_GATHER_TAP_ROWS);
    k_.df2_rmsnorm_quant = backend_->get_kernel(QUMA_K_DF2_RMSNORM_QUANT_G32);
    k_.df2_conv_in_quant = backend_->get_kernel(QUMA_K_DF2_CONV_IN_QUANT_G32);
    k_.df2_conv_out_add  = backend_->get_kernel(QUMA_K_DF2_CONV_OUT_RES_ADD);
    k_.df2_qk_rope_kv    = backend_->get_kernel(QUMA_K_DF2_QK_NORM_ROPE_KV);
    k_.df2_gqa_attn      = backend_->get_kernel(QUMA_K_DF2_GQA_ATTN);
    k_.df2_swiglu_quant  = backend_->get_kernel(QUMA_K_DF2_SWIGLU_QUANT_G32);
    k_.df2_topk16_s1     = backend_->get_kernel(QUMA_K_DF2_TOPK16_STAGE1);
    k_.df2_topk16_merge  = backend_->get_kernel(QUMA_K_DF2_TOPK16_MERGE);
    return ok;
}

bool QumaEngine::allocate_arenas() {
    // 1. Static State Arena (strictly < 0.5 GiB even at 16K ctx!)
    const uint64_t ssm_one   = 32ULL * 128 * 128 * sizeof(float); // 2 MiB
    const uint64_t conv_one  = 3ULL * 8192 * sizeof(float);       // 96 KiB
    const uint64_t pconv_sz  = 9ULL * 8192 * sizeof(float);       // 288 KiB
    const uint64_t kv_one    = (uint64_t) cfg_.max_ctx * 2ULL * 256ULL * sizeof(uint16_t);
    const uint64_t mtp_kv_sz = model_.mtp.present ? (2ULL * align_up(kv_one, QUMA_ALIGN)) : 0ULL;

    const uint64_t state_total =
        N_GDN_LAYERS * align_up(ssm_one, QUMA_ALIGN) +
        N_GDN_LAYERS * align_up(conv_one, QUMA_ALIGN) +
        align_up(pconv_sz, QUMA_ALIGN) +
        N_QSA_LAYERS * 2ULL * align_up(kv_one, QUMA_ALIGN) +
        mtp_kv_sz + 4096ULL;

    state_buf_ = backend_->alloc_vram((size_t) state_total, false);
    if (!state_buf_.gpu_va) {
        std::fprintf(stderr, "[QumaEngine] Failed to allocate state arena (%.1f MiB)\n",
                     state_total / 1048576.0);
        return false;
    }

    uint64_t st_cur = state_buf_.gpu_va;
    auto st_sub = [&](uint64_t nbytes) -> uint64_t {
        uint64_t va = st_cur;
        st_cur += align_up(nbytes, QUMA_ALIGN);
        return va;
    };
    for (int i = 0; i < N_GDN_LAYERS; ++i) d_gdn_ssm_[i]  = st_sub(ssm_one);
    for (int i = 0; i < N_GDN_LAYERS; ++i) d_gdn_conv_[i] = st_sub(conv_one);
    d_ple_conv_ = st_sub(pconv_sz);
    for (int i = 0; i < N_QSA_LAYERS; ++i) {
        d_kv_k_[i] = st_sub(kv_one);
        d_kv_v_[i] = st_sub(kv_one);
    }
    if (model_.mtp.present) {
        d_mtp_kv_k_ = st_sub(kv_one);
        d_mtp_kv_v_ = st_sub(kv_one);
    }

    // 2. Static Scratch Arena (2-pass exact sizing, ~26.5 MiB for MAX_VERIFY_N=8)
    const uint64_t vocab_sz = (model_.hdr.vocab_size > 0) ? (uint64_t) model_.hdr.vocab_size : 248320ULL;
    const uint64_t max_n    = MAX_VERIFY_N;

    auto layout_scratch = [&](uint64_t base_va) -> uint64_t {
        uint64_t cur = base_va;
        auto sub = [&](uint64_t & dst, uint64_t bytes) {
            if (base_va != 0) dst = cur;
            cur += align_up(bytes, QUMA_ALIGN);
        };
        sub(d_signs_in_,          2048ULL * 4);
        sub(d_signs_mid_,         512ULL * 4);
        sub(d_embd_,              max_n * 2048ULL * 4);
        sub(d_ple_emb_,           max_n * 2048ULL * 4);
        sub(d_ple_key_,           max_n * 8192ULL * 4);
        sub(d_ple_val_,           max_n * 2048ULL * 4);
        sub(d_ple_gated_,         max_n * 8192ULL * 4);
        sub(d_ple_cin_,           max_n * 8192ULL * 4);
        sub(d_res_hc_,            max_n * 8192ULL * 4);
        sub(d_xn_,                max_n * 8192ULL * 4);
        sub(d_hc_inj_part_,       max_n * 16ULL * 4);
        sub(d_hc_inj_,            max_n * 4ULL * 4);
        sub(d_mixed_,             max_n * 2048ULL * 4);
        sub(d_splitk_buf_,        16ULL * max_n * 1024ULL * 4);
        sub(d_x_f16_,             max_n * 8192ULL * 2); // Also holds [4*2, 4096] MTP eh_proj (64 KiB) & [64, 512] MoE DN (64 KiB)
        sub(d_x_sc_,              max_n * 256ULL * 4);  // Also holds [64, 16] MoE DN (4 KiB)
        sub(d_qkvz_,              max_n * 12288ULL * 4);
        sub(d_ba_,                max_n * 64ULL * 4);
        sub(d_conv_out_,          max_n * 8192ULL * 4);
        sub(d_attn_tmp_,          max_n * 4096ULL * 4);
        sub(d_attn_o_,            max_n * 4096ULL * 4);
        sub(d_block_out_,         max_n * 2048ULL * 4);
        sub(d_router_l_,          8ULL * max_n * 256ULL * 4);
        sub(d_shexp_o_,           max_n * 2048ULL * 4);
        sub(d_hmid_,              max_n * 8ULL * 512ULL * 4);
        sub(d_moe_pairs_,         max_n * 8ULL * 2048ULL * 4);
        sub(d_n_uniq_,            16ULL);
        sub(d_ue_,                max_n * 8ULL * 4);
        sub(d_uo_,                max_n * 8ULL * 4);
        sub(d_uc_,                max_n * 8ULL * 4);
        sub(d_pt_,                max_n * 8ULL * 4);
        sub(d_tpid_,              max_n * 8ULL * 4);
        sub(d_pw_,                max_n * 8ULL * 4);
        sub(d_pos_,               max_n * 4);
        sub(d_kv_len_,            16ULL);
        sub(d_tmask_,             max_n * 8);
        sub(d_parent_,            max_n * 4);
        sub(d_dfs_ops_,           32ULL * 4);
        sub(d_dfs_n_ops_,         16ULL);
        sub(d_path_,              max_n * 4);
        sub(d_gdn_qkv_save_all_,  (uint64_t) N_GDN_LAYERS * max_n * 8192ULL * 4);
        sub(d_gdn_conv_save_all_, (uint64_t) N_GDN_LAYERS * max_n * 8192ULL * 4);
        sub(d_gdn_ba_save_all_,   (uint64_t) N_GDN_LAYERS * max_n * 64ULL * 4);
        sub(d_gdn_ab_all30_,      (uint64_t) N_GDN_LAYERS * 64ULL * 4);
        sub(d_mtp_embd_,          2ULL * 2048ULL * 4);
        sub(d_mtp_h_in_,          2ULL * 8192ULL * 4);
        sub(d_mtp_res_hc_,        2ULL * 8192ULL * 4);
        sub(d_mtp_h_anchor_,      1ULL * 8192ULL * 4);
        sub(d_mtp_pos_,           2ULL * 4);
        sub(d_mtp_kv_len_,        16ULL);
        sub(d_logits_,            max_n * vocab_sz * 4);
        sub(d_top1_,              max_n * 4);
        sub(d_top1_v_,            max_n * 4);
        return cur - base_va;
    };

    const uint64_t scratch_total = layout_scratch(0) + 4096ULL;
    scratch_buf_ = backend_->alloc_vram((size_t) scratch_total, false);
    if (!scratch_buf_.gpu_va) {
        std::fprintf(stderr, "[QumaEngine] Failed to allocate scratch arena (%.1f MiB)\n",
                     scratch_total / 1048576.0);
        return false;
    }
    (void) layout_scratch(scratch_buf_.gpu_va);

    for (int gi = 0; gi < N_GDN_LAYERS; ++gi) {
        d_gdn_qkv_save_[gi]  = d_gdn_qkv_save_all_  + (uint64_t) gi * (max_n * 8192ULL * 4);
        d_gdn_conv_save_[gi] = d_gdn_conv_save_all_ + (uint64_t) gi * (max_n * 8192ULL * 4);
        d_gdn_ba_save_[gi]   = d_gdn_ba_save_all_   + (uint64_t) gi * (max_n * 64ULL * 4);
    }

    // Upload deterministic Rademacher FWHT-256 sign vectors
    std::vector<float> s_in(2048), s_mid(512);
    make_rademacher(s_in.data(),  2048, model_.hdr.fwht_seed_in  ? model_.hdr.fwht_seed_in  : 2026u);
    make_rademacher(s_mid.data(), 512,  model_.hdr.fwht_seed_mid ? model_.hdr.fwht_seed_mid : 2027u);
    if (!backend_->copy_h2d(d_signs_in_,  s_in.data(),  2048 * sizeof(float)) ||
        !backend_->copy_h2d(d_signs_mid_, s_mid.data(), 512  * sizeof(float))) {
        return false;
    }

    // Pack all 30 GDN layers' (gdn_a[32], dt_bias[32]) contiguously for 1-launch batched commit
    for (int L = 0; L < N_LAYERS; ++L) {
        if (!model_.layers[L].is_full_attn && model_.layers[L].gdn_a && model_.layers[L].gdn_dt_bias) {
            const int gi = gdn_idx_[L];
            const uint64_t dst = d_gdn_ab_all30_ + (uint64_t) gi * 64ULL * sizeof(float);
            if (!backend_->copy_d2d(dst,                        model_.layers[L].gdn_a,       32 * sizeof(float)) ||
                !backend_->copy_d2d(dst + 32ULL * sizeof(float), model_.layers[L].gdn_dt_bias, 32 * sizeof(float))) {
                return false;
            }
        }
    }

    return reset_state();
}

bool QumaEngine::init(QumaBackend & backend,
                      const char * quma_path,
                      const char * ple_gguf_path,
                      const QumaEngineConfig & cfg) {
    shutdown();
    backend_ = &backend;
    cfg_     = cfg;
    cfg_.max_ctx       = std::clamp(cfg_.max_ctx, 64, 32768);
    cfg_.mtp_max_depth = std::clamp(cfg_.mtp_max_depth, 0, MAX_MTP_DEPTH);
    cfg_.dflash_len    = std::clamp(cfg_.dflash_len, 0, 7);
    if (cfg_.router_splitk != 1 && cfg_.router_splitk != 4 && cfg_.router_splitk != 8) {
        cfg_.router_splitk = 1;
    }
    for (int L = 0; L < N_LAYERS; ++L) df2_tap_slot_[L] = -1;

    if (!model_.load(backend, quma_path, cfg_.require_all_trunk)) {
        std::fprintf(stderr, "[QumaEngine] QumaModel::load failed for %s\n", quma_path ? quma_path : "(null)");
        shutdown();
        return false;
    }
    if (!model_.mtp.present) {
        cfg_.mtp_max_depth = 0;
    }
    if (cfg_.draft_vocab > 0) {
        uint32_t dv = (uint32_t) cfg_.draft_vocab;
        dv = (dv + 63u) & ~63u;
        if (dv > model_.hdr.vocab_size) dv = model_.hdr.vocab_size;
        cfg_.draft_vocab = (int) dv;
    }

    int g_cnt = 0, a_cnt = 0;
    for (int L = 0; L < N_LAYERS; ++L) {
        if (!model_.layers[L].is_full_attn) {
            gdn_idx_[L]  = g_cnt++;
            attn_idx_[L] = -1;
        } else {
            attn_idx_[L] = a_cnt++;
            gdn_idx_[L]  = -1;
        }
    }

    if (ple_gguf_path && ple_gguf_path[0]) {
        if (!ple_.open(ple_gguf_path)) {
            std::fprintf(stderr, "[QumaEngine] WARN: Failed to open PLE file %s (PLE will be zeroed)\n",
                         ple_gguf_path);
        }
    }

    if (!resolve_kernels()) {
        shutdown();
        return false;
    }
    if (!allocate_arenas()) {
        shutdown();
        return false;
    }

    h_embd_.resize((size_t) MAX_VERIFY_N * 2048);
    h_ple_.resize((size_t) MAX_VERIFY_N * 2048);
    h_pos_.resize(MAX_VERIFY_N);
    h_tmask_.resize(MAX_VERIFY_N);
    h_par_.resize(MAX_VERIFY_N);
    h_top1_.resize(MAX_VERIFY_N);

    initialized_ = true;
    return true;
}

bool QumaEngine::reset_state() {
    if (!backend_ || !state_buf_.gpu_va) return false;
    if (!backend_->memset_async(state_buf_.gpu_va, 0, (size_t) state_buf_.size)) return false;
    if (df2_.loaded() && df2_kv_buf_.gpu_va) {
        if (!backend_->memset_async(df2_kv_buf_.gpu_va, 0, (size_t) df2_kv_buf_.size)) return false;
    }
    if (!backend_->sync()) return false;
    kv_len_           = 0;
    mtp_kv_len_       = 0;
    df2_kv_ctx_       = 0;
    df2_ema_acc_      = 4.2f;
    df2_adapt_acc_    = 8.2f;
    df2_adapt_try_    = 10.0f;
    df2_adapt_last_d_ = 0;
    last_tok_[0]      = -1;
    last_tok_[1]      = -1;
    return true;
}

// ============================================================================
// Core 40-Layer + HC-4 + PLE + GDN + QSA + MoE + Head Graph Emission
// ============================================================================
bool QumaEngine::enqueue_hc_mix(GraphHandle g,
                                uint64_t res_hc_va,
                                uint64_t w_norm_va,
                                const QumaW4Ref & w_down,
                                const QumaW4Ref & w_up,
                                uint64_t w_inj_va,
                                int N) {
    // 1. Fused HC grouped RMSNorm + fused hc_inject partial dot + G32 FP16 quant (bx=512: 8 Wave64s/WG!)
    QumaHcNormQuantArgs a1{};
    a1.res_hc_va   = res_hc_va;
    a1.w_norm_va   = w_norm_va;
    a1.w_inj_va    = w_inj_va;
    a1.xn_va       = d_xn_;
    a1.inj_part_va = d_hc_inj_part_;
    a1.x_f16_va    = d_x_f16_;
    a1.x_sc_va     = d_x_sc_;
    a1.rms_eps     = model_.hdr.rms_eps;
    a1.N           = (uint32_t) N;
    if (!emit(g, k_.hc_norm_quant, 4u, (uint32_t) N, 1u, 512u, 1u, 1u, a1)) return false;

    // 2. hc_down [256, 8192] W4A16_G32 Split-K=16 (EXP-3 locked #37: bx = N>=4 ? 128 : 64, gx = M/bx)
    const uint32_t sk_bx = (N >= 4) ? 128u : 64u;
    QumaDenseSplitKArgs a2{};
    a2.w_qs_va  = w_down.qs_va;
    a2.w_sc_va  = w_down.sc_va;
    a2.x_f16_va = d_x_f16_;
    a2.x_sc_va  = d_x_sc_;
    a2.part_va  = d_splitk_buf_;
    a2.M        = 256u;
    a2.K        = 8192u;
    a2.sk       = 16u;
    a2.N        = (uint32_t) N;
    if (!emit(g, k_.dense_w4_sk16[N], 256u / sk_bx, 16u, 1u, sk_bx, 1u, 1u, a2)) return false;

    // 3. Deterministic Stage-2 Split-K reduce + 0.25*scale + SiLU + G32 quant + hc_inject finalize
    QumaHcLoReduceArgs a3{};
    a3.splitk_va   = d_splitk_buf_;
    a3.inj_part_va = d_hc_inj_part_;
    a3.inj_out_va  = w_inj_va ? d_hc_inj_ : 0ULL;
    a3.x_f16_va    = d_x_f16_;
    a3.x_sc_va     = d_x_sc_;
    a3.sk          = 16u;
    a3.N           = (uint32_t) N;
    if (!emit(g, k_.hc_lo_reduce, 1u, (uint32_t) N, 1u, 256u, 1u, 1u, a3)) return false;

    // 4. Fused hc_up [8192, 256] W4A16_G32 + sigmoid gate + stream mean -> d_mixed_ [N, 2048]
    QumaHcUpPreGatedArgs a4{};
    a4.w_qs_va  = w_up.qs_va;
    a4.w_sc_va  = w_up.sc_va;
    a4.x_f16_va = d_x_f16_;
    a4.x_sc_va  = d_x_sc_;
    a4.xn_va    = d_xn_;
    a4.mixed_va = d_mixed_;
    a4.N        = (uint32_t) N;
    return emit(g, k_.hc_up_pre[N], 32u, 1u, 1u, 256u, 1u, 1u, a4);
}

bool QumaEngine::enqueue_moe_and_shexp(GraphHandle g, const QumaLayerRefs & lw, int N) {
    // 1. Router [256, 2048] FP16 MatVec (Phase 4 #73/#75: 1 row/Wave64 -> grid=(256, SK, 1), block=(64, 1, 1)!)
    const uint32_t sk_bx = (N >= 4) ? 128u : 64u;
    uint32_t r_sk = 1u;
    KernelHandle kh_router = k_.matvec_f16_sk1[N];
    if (cfg_.router_splitk == 8 && k_.matvec_f16_sk8[N].id) {
        r_sk = 8u; kh_router = k_.matvec_f16_sk8[N];
    } else if (cfg_.router_splitk == 4 && k_.matvec_f16_sk4[N].id) {
        r_sk = 4u; kh_router = k_.matvec_f16_sk4[N];
    }
    QumaMatvecF16Args rmm{};
    rmm.w_f16_va = lw.router;
    rmm.x_f32_va = d_mixed_;
    rmm.y_f32_va = d_router_l_;
    rmm.M        = 256u;
    rmm.K        = 2048u;
    rmm.N        = (uint32_t) N;
    rmm.sk       = r_sk;
    if (!emit(g, kh_router, 256u, r_sk, 1u, 64u, 1u, 1u, rmm)) return false;

    // 2. Fused Router Split-K reduce + TopK-8 + Zipf Expert Deduplication
    QumaRouterTopKArgs rtk{};
    rtk.logits_va   = d_router_l_;
    rtk.uniq_exp_va = d_ue_;
    rtk.uniq_off_va = d_uo_;
    rtk.uniq_cnt_va = d_uc_;
    rtk.pair_tok_va = d_pt_;
    rtk.pair_w_va   = d_pw_;
    rtk.tok_pid_va  = d_tpid_;
    rtk.n_uniq_va   = d_n_uniq_;
    rtk.N           = (uint32_t) N;
    rtk.sk          = r_sk;
    if (!emit(g, k_.router_topk_dedup, 1u, 1u, 1u, 256u, 1u, 1u, rtk)) return false;

    auto moe_vp_for = [&](uint32_t dt, float hdr_vp) -> float {
        if (model_.hdr.moe_mode != QUMA_MOE_PER_LAYER_MIX) return hdr_vp;
        if (dt == QUMA_BASE5_F16_G256_SOA) return 1.042f;
        if (dt == QUMA_4A_EXACT_F16_SOA)   return 1.063f;
        if (dt == QUMA_4A_BITMASK_F16_SOA) return 1.065f;
        return 1.0f;
    };

    // 3. MoE Gate+Up input prep (W4G64 direct G64 quant OR FWHT-256 + G256 quant)
    const bool gu_fwht = (lw.moe_gu.dtype != QUMA_W4A16_G64_SOA);
    if (!gu_fwht) {
        QumaQuantF16Args qg{ d_mixed_, d_x_f16_, d_x_sc_, 2048u, 64u, (uint32_t) N, 0u };
        if (!emit(g, k_.quant_f16_g64, 2048u / 256u, (uint32_t) N, 1u, 256u, 1u, 1u, qg)) return false;
    } else {
        const float gu_vp = moe_vp_for(lw.moe_gu.dtype, model_.hdr.moe_gu_vp_scale);
        QumaFwhtQuantArgs fq{ d_mixed_, d_signs_in_, d_x_f16_, d_x_sc_, gu_vp, 2048u, (uint32_t) N, 0u };
        if (!emit(g, k_.fwht256_quant, 2048u / 256u, (uint32_t) N, 1u, 256u, 1u, 1u, fq)) return false;
    }

    // 4. Deduplicated MoE Gate+Up + Fused SwiGLU -> d_hmid_ [N*8, 512]
    KernelHandle kh_gu = k_.moe_gu_w4g64;
    if (lw.moe_gu.dtype == QUMA_4A_BITMASK_F16_SOA)      kh_gu = k_.moe_gu_4abm;
    else if (lw.moe_gu.dtype == QUMA_4A_EXACT_F16_SOA)   kh_gu = k_.moe_gu_4a_exact;
    else if (lw.moe_gu.dtype == QUMA_BASE5_F16_G256_SOA) kh_gu = k_.moe_gu_base5;

    QumaMoeMatmulArgs mgu{};
    mgu.w_base_va    = lw.moe_gu.base_va;
    mgu.n_uniq_va    = d_n_uniq_;
    mgu.uniq_exp_va  = d_ue_;
    mgu.uniq_off_va  = d_uo_;
    mgu.uniq_cnt_va  = d_uc_;
    mgu.pair_tok_va  = d_pt_;
    mgu.pair_w_va    = 0ULL;
    mgu.x_f16_va     = d_x_f16_;
    mgu.x_sc_va      = d_x_sc_;
    mgu.y_out_va     = d_hmid_;
    mgu.qs_bytes     = lw.moe_gu.qs_bytes;
    mgu.stride_bytes = lw.moe_gu.stride_bytes;
    mgu.M            = 1024u;
    mgu.K            = 2048u;
    if (!emit(g, kh_gu, 1024u / 128u, (uint32_t)(N * 8), 1u, 128u, 1u, 1u, mgu)) return false;

    // 5. MoE Down input prep (W4G64 direct G64 quant OR FWHT-256 + G256 quant on N*8 rows)
    const bool dn_fwht = (lw.moe_dn.dtype != QUMA_W4A16_G64_SOA);
    if (!dn_fwht) {
        QumaQuantF16Args qd{ d_hmid_, d_x_f16_, d_x_sc_, 512u, 64u, (uint32_t)(N * 8), 0u };
        if (!emit(g, k_.quant_f16_g64, 512u / 256u, (uint32_t)(N * 8), 1u, 256u, 1u, 1u, qd)) return false;
    } else {
        const float dn_vp = moe_vp_for(lw.moe_dn.dtype, model_.hdr.moe_dn_vp_scale);
        QumaFwhtQuantArgs fd{ d_hmid_, d_signs_mid_, d_x_f16_, d_x_sc_, dn_vp, 512u, (uint32_t)(N * 8), 0u };
        if (!emit(g, k_.fwht256_quant, 512u / 256u, (uint32_t)(N * 8), 1u, 256u, 1u, 1u, fd)) return false;
    }

    // 6. Deduplicated MoE Down -> L2-resident d_moe_pairs_ [N*8, 2048] + Deterministic Top-8 Reduction (0 atomicAdd!)
    KernelHandle kh_dn = k_.moe_dn_w4g64;
    if (lw.moe_dn.dtype == QUMA_4A_BITMASK_F16_SOA)      kh_dn = k_.moe_dn_4abm;
    else if (lw.moe_dn.dtype == QUMA_4A_EXACT_F16_SOA)   kh_dn = k_.moe_dn_4a_exact;
    else if (lw.moe_dn.dtype == QUMA_BASE5_F16_G256_SOA) kh_dn = k_.moe_dn_base5;

    QumaMoeMatmulArgs mdn{};
    mdn.w_base_va    = lw.moe_dn.base_va;
    mdn.n_uniq_va    = d_n_uniq_;
    mdn.uniq_exp_va  = d_ue_;
    mdn.uniq_off_va  = d_uo_;
    mdn.uniq_cnt_va  = d_uc_;
    mdn.pair_tok_va  = d_pt_;
    mdn.pair_w_va    = d_pw_;
    mdn.x_f16_va     = d_x_f16_;
    mdn.x_sc_va      = d_x_sc_;
    mdn.y_out_va     = d_moe_pairs_;
    mdn.qs_bytes     = lw.moe_dn.qs_bytes;
    mdn.stride_bytes = lw.moe_dn.stride_bytes;
    mdn.M            = 2048u;
    mdn.K            = 512u;
    if (!emit(g, kh_dn, 2048u / 128u, (uint32_t)(N * 8), 1u, 128u, 1u, 1u, mdn)) return false;

    QumaMoeReduceDetArgs mred{ d_moe_pairs_, d_tpid_, d_block_out_, (uint32_t) N, 0u };
    if (!emit(g, k_.moe_reduce_det, 8u, (uint32_t) N, 1u, 64u, 1u, 1u, mred)) return false;

    // 7. Shared Expert W4A16_G32 (Split-K=4 GU -> SwiGLU+Quant -> DN -> Fused Gate + MoE Add + HC Post)
    QumaQuantF16Args qsh{ d_mixed_, d_x_f16_, d_x_sc_, 2048u, 32u, (uint32_t) N, 0u };
    if (!emit(g, k_.quant_f16_g32, 2048u / 256u, (uint32_t) N, 1u, 256u, 1u, 1u, qsh)) return false;

    QumaDenseSplitKArgs shgu{ lw.shexp_gu.qs_va, lw.shexp_gu.sc_va, d_x_f16_, d_x_sc_, d_splitk_buf_, 1024u, 2048u, 4u, (uint32_t) N };
    if (!emit(g, k_.dense_w4_sk4[N], 1024u / sk_bx, 4u, 1u, sk_bx, 1u, 1u, shgu)) return false;

    QumaShexpReduceArgs shrd{ d_splitk_buf_, d_x_f16_, d_x_sc_, 4u, (uint32_t) N };
    if (!emit(g, k_.shexp_reduce_sk4, 2u, (uint32_t) N, 1u, 256u, 1u, 1u, shrd)) return false;

    QumaDenseW4Args shdn{ lw.shexp_dn.qs_va, lw.shexp_dn.sc_va, d_x_f16_, d_x_sc_, d_shexp_o_, 2048u, 512u, 0u, 0u };
    if (!emit(g, k_.dense_w4_g32[N], 2048u / 64u, 1u, 1u, 64u, 1u, 1u, shdn)) return false;

    QumaShexpGateHcPostArgs shpost{ d_mixed_, lw.shexp_gate, d_shexp_o_, d_block_out_, d_hc_inj_, d_res_hc_, (uint32_t) N, 0u };
    return emit(g, k_.shexp_gate_hc_post, 1u, (uint32_t) N, 1u, 256u, 1u, 1u, shpost);
}

bool QumaEngine::enqueue_40L_body(GraphHandle g,
                                  int N,
                                  bool compute_logits,
                                  bool last_token_only_logits,
                                  bool tree_verify,
                                  bool is_chain) {
    QumaHcInitArgs init_a{ d_embd_, d_res_hc_, (uint32_t) N, 0u };
    if (!emit(g, k_.hc_init, 8u, (uint32_t) N, 1u, 64u, 1u, 1u, init_a)) return false;

    for (int L = 0; L < N_LAYERS; ++L) {
        const auto & lw = model_.layers[L];

        // Layer-1 PLE / Engram projection + dilated Conv1D residual add
        if (lw.has_ple) {
            QumaQuantF16Args qp{ d_ple_emb_, d_x_f16_, d_x_sc_, 2048u, 32u, (uint32_t) N, 0u };
            if (!emit(g, k_.quant_f16_g32, 8u, (uint32_t) N, 1u, 256u, 1u, 1u, qp)) return false;

            QumaDenseW4Args pk{ lw.ple_key.qs_va, lw.ple_key.sc_va, d_x_f16_, d_x_sc_, d_ple_key_, 8192u, 2048u, 0u, 0u };
            if (!emit(g, k_.dense_w4_g32[N], 8192u / 64u, 1u, 1u, 64u, 1u, 1u, pk)) return false;

            QumaDenseW4Args pv{ lw.ple_value.qs_va, lw.ple_value.sc_va, d_x_f16_, d_x_sc_, d_ple_val_, 2048u, 2048u, 0u, 0u };
            if (!emit(g, k_.dense_w4_g32[N], 2048u / 64u, 1u, 1u, 64u, 1u, 1u, pv)) return false;

            QumaPleGateNormArgs pg{ d_ple_key_, d_ple_val_, d_res_hc_, lw.ple_norm_key, lw.ple_norm_query,
                                    lw.ple_norm_conv, d_ple_gated_, d_ple_cin_, model_.hdr.rms_eps, (uint32_t) N };
            if (!emit(g, k_.ple_gate_norm, 4u, (uint32_t) N, 1u, 256u, 1u, 1u, pg)) return false;

            QumaPleConvArgs pc{ d_res_hc_, d_ple_gated_, d_ple_cin_, lw.ple_conv1d, d_ple_conv_,
                                tree_verify ? d_parent_ : 0ULL, (uint32_t) N, tree_verify ? 1u : 0u };
            if (!emit(g, k_.ple_conv, 32u, 1u, 1u, 256u, 1u, 1u, pc)) return false;
        }

        // Pre-attention HC-4 mixer
        if (!enqueue_hc_mix(g, d_res_hc_, lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up, lw.hc_attn_inject, N)) {
            return false;
        }
        // DFlash2 target feature tap capture (pre-attn mixed rows at layers {20, 24, 28, 32, 36})
        if (df2_.loaded() && df2_tap_slot_[L] >= 0) {
            QumaDf2TapCopyArgs tc{ d_mixed_, d_tap_feats_, (uint32_t) df2_tap_slot_[L],
                                   (uint32_t) N, df2_.hdr.n_target_layers, 0u };
            if (!emit(g, k_.df2_tap_copy, 8u, (uint32_t) N, 1u, 64u, 1u, 1u, tc)) return false;
        }
        QumaQuantF16Args qa{ d_mixed_, d_x_f16_, d_x_sc_, 2048u, 32u, (uint32_t) N, 0u };
        if (!emit(g, k_.quant_f16_g32, 8u, (uint32_t) N, 1u, 256u, 1u, 1u, qa)) return false;

        if (!lw.is_full_attn) {
            // 30-Layer Gated DeltaNet (Canonical HF [16,2] order: kh = vh >> 1)
            const int gi = gdn_idx_[L];
            QumaDenseW4Args qkvz{ lw.gdn_qkvz.qs_va, lw.gdn_qkvz.sc_va, d_x_f16_, d_x_sc_, d_qkvz_, 12288u, 2048u, 0u, 1u };
            if (!emit(g, k_.dense_w4_g32[N], 12288u / 64u, 1u, 1u, 64u, 1u, 1u, qkvz)) return false;

            const uint64_t ba_dst   = tree_verify ? d_gdn_ba_save_[gi]   : d_ba_;
            const uint64_t conv_dst = tree_verify ? d_gdn_conv_save_[gi] : d_conv_out_;
            QumaMatvecF16Args ba{ lw.gdn_ba, d_mixed_, ba_dst, 64u, 2048u, (uint32_t) N, 1u };
            if (!emit(g, k_.matvec_f16_sk1[N], 64u, 1u, 1u, 64u, 1u, 1u, ba)) return false;

            QumaGdnConvArgs gc{ d_qkvz_, lw.gdn_conv1d, d_gdn_conv_[gi], conv_dst,
                                tree_verify ? d_gdn_qkv_save_[gi] : 0ULL,
                                tree_verify ? d_parent_ : 0ULL,
                                (uint32_t) N, tree_verify ? 0u : 1u };
            if (!emit(g, k_.gdn_conv, 32u, 1u, 1u, 256u, 1u, 1u, gc)) return false;

            // Locked #37: Fast-MTP chains (tree_verify && is_chain) route to gdn_rec_seq(commit=0) -> 10w/SIMD!
            const bool use_tree_stack = (tree_verify && !is_chain);
            QumaGdnRecArgs gr{};
            gr.conv_out_va  = conv_dst;
            gr.ba_va        = ba_dst;
            gr.gdn_a_va     = lw.gdn_a;
            gr.dt_bias_va   = lw.gdn_dt_bias;
            gr.ssm_state_va = d_gdn_ssm_[gi];
            gr.out_va       = d_attn_tmp_;
            gr.dfs_ops_va   = use_tree_stack ? d_dfs_ops_   : 0ULL;
            gr.dfs_n_ops_va = use_tree_stack ? d_dfs_n_ops_ : 0ULL;
            gr.rms_eps      = model_.hdr.rms_eps;
            gr.N            = (uint32_t) N;
            gr.commit_state = tree_verify ? 0u : 1u;
            gr.max_slots    = use_tree_stack ? ((N <= 6) ? 1u : 2u) : 0u;
            KernelHandle kh_rec = use_tree_stack ? ((N <= 6) ? k_.gdn_rec_tree1 : k_.gdn_rec_tree2) : k_.gdn_rec_seq;
            if (!emit(g, kh_rec, 32u, 16u, 1u, 64u, 1u, 1u, gr)) return false;

            QumaGdnNormGatedArgs gn{ d_attn_tmp_, d_qkvz_, lw.gdn_norm, d_attn_o_, model_.hdr.rms_eps, (uint32_t) N };
            if (!emit(g, k_.gdn_norm_gated, 32u, (uint32_t) N, 1u, 128u, 1u, 1u, gn)) return false;

            QumaQuantF16Args qo{ d_attn_o_, d_x_f16_, d_x_sc_, 4096u, 32u, (uint32_t) N, 0u };
            if (!emit(g, k_.quant_f16_g32, 16u, (uint32_t) N, 1u, 256u, 1u, 1u, qo)) return false;

            QumaDenseW4Args go{ lw.gdn_out.qs_va, lw.gdn_out.sc_va, d_x_f16_, d_x_sc_, d_block_out_, 2048u, 4096u, 0u, 1u };
            if (!emit(g, k_.dense_w4_g32[N], 2048u / 64u, 1u, 1u, 64u, 1u, 1u, go)) return false;
        } else {
            // 10-Layer QSA Full Attention (IMRoPE 64 dims, 16Q / 2KV, head_dim=256)
            const int ai = attn_idx_[L];
            QumaDenseW4Args qkv{ lw.attn_qkv.qs_va, lw.attn_qkv.sc_va, d_x_f16_, d_x_sc_, d_qkvz_, 9216u, 2048u, 0u, 1u };
            if (!emit(g, k_.dense_w4_g32[N], 9216u / 64u, 1u, 1u, 64u, 1u, 1u, qkv)) return false;

            QumaQsaPrepArgs qp{};
            qp.qkv_va     = d_qkvz_;
            qp.q_norm_va  = lw.attn_q_norm;
            qp.k_norm_va  = lw.attn_k_norm;
            qp.pos_va     = d_pos_;
            qp.kv_len_va  = d_kv_len_;
            qp.q_out_va   = d_attn_tmp_;
            qp.k_cache_va = d_kv_k_[ai];
            qp.v_cache_va = d_kv_v_[ai];
            qp.rms_eps    = model_.hdr.rms_eps;
            qp.rope_theta = model_.hdr.rope_theta;
            qp.N          = (uint32_t) N;
            qp.kv_only    = 0u;
            if (!emit(g, k_.qsa_prep_rope_kv, 18u, (uint32_t) N, 1u, 256u, 1u, 1u, qp)) return false;

            QumaQsaGqaArgs gqa{};
            gqa.q_in_va      = d_attn_tmp_;
            gqa.qkv_raw_va   = d_qkvz_;
            gqa.k_cache_va   = d_kv_k_[ai];
            gqa.v_cache_va   = d_kv_v_[ai];
            gqa.tree_mask_va = tree_verify ? d_tmask_ : 0ULL;
            gqa.kv_len_va    = d_kv_len_;
            gqa.attn_out_va  = d_attn_o_;
            gqa.N            = (uint32_t) N;
            if (!emit(g, k_.qsa_gqa_gated, 4u, (uint32_t) N, 1u, 256u, 1u, 1u, gqa)) return false;

            QumaQuantF16Args qo{ d_attn_o_, d_x_f16_, d_x_sc_, 4096u, 32u, (uint32_t) N, 0u };
            if (!emit(g, k_.quant_f16_g32, 16u, (uint32_t) N, 1u, 256u, 1u, 1u, qo)) return false;

            QumaDenseW4Args ao{ lw.attn_o.qs_va, lw.attn_o.sc_va, d_x_f16_, d_x_sc_, d_block_out_, 2048u, 4096u, 0u, 1u };
            if (!emit(g, k_.dense_w4_g32[N], 2048u / 64u, 1u, 1u, 64u, 1u, 1u, ao)) return false;
        }

        // Post-attention HC-4 residual scatter (vectorized float4: 8 WGs x 1 Wave64)
        QumaHcPostArgs hp{ d_res_hc_, d_block_out_, d_hc_inj_, (uint32_t) N, 0u };
        if (!emit(g, k_.hc_post, 8u, (uint32_t) N, 1u, 64u, 1u, 1u, hp)) return false;

        // Pre-FFN HC-4 mixer + MoE + Shared Expert + Fused Post-FFN HC-4 scatter
        if (!enqueue_hc_mix(g, d_res_hc_, lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up, lw.hc_ffn_inject, N)) {
            return false;
        }
        if (!enqueue_moe_and_shexp(g, lw, N)) return false;
    }

    // Note: d_res_hc_ [N, 8192] now holds h_nextn for Fast-MTP (preserved untouched by head_hc_mix!)
    if (compute_logits) {
        const int      n_out   = last_token_only_logits ? 1 : N;
        const uint64_t res_off = last_token_only_logits ? ((uint64_t)(N - 1) * 8192ULL * sizeof(float)) : 0ULL;
        const uint64_t t1_off  = last_token_only_logits ? ((uint64_t)(N - 1) * sizeof(int32_t)) : 0ULL;

        if (!enqueue_hc_mix(g, d_res_hc_ + res_off, model_.head_hc_norm,
                            model_.head_hc_down, model_.head_hc_up, 0ULL, n_out)) {
            return false;
        }
        QumaQuantF16Args ql{ d_mixed_, d_x_f16_, d_x_sc_, 2048u, 32u, (uint32_t) n_out, 0u };
        if (!emit(g, k_.quant_f16_g32, 8u, (uint32_t) n_out, 1u, 256u, 1u, 1u, ql)) return false;

        const uint32_t V = model_.hdr.vocab_size;
        QumaDenseW4Args lm{ model_.lm_head.qs_va, model_.lm_head.sc_va, d_x_f16_, d_x_sc_, d_logits_, V, 2048u, 0u, 1u };
        if (!emit(g, k_.dense_w4_g32[n_out], V / 64u, 1u, 1u, 64u, 1u, 1u, lm)) return false;

        QumaArgmaxArgs am{ d_logits_, d_top1_ + t1_off, d_top1_v_ + t1_off, V, (uint32_t) n_out };
        if (!emit(g, k_.argmax_vocab, (uint32_t) n_out, 1u, 1u, 256u, 1u, 1u, am)) return false;
    }
    return true;
}

// ============================================================================
// Native blk.40 Fast-MTP Block (Full Draft N=1 OR KV-Only Catch-Up N=1..2)
// ============================================================================
bool QumaEngine::enqueue_mtp_body(GraphHandle g, int N, bool kv_only, uint32_t vocab_eval) {
    if (!model_.mtp.present || N < 1 || N > 2) return false;
    const auto & mtp = model_.mtp;

    // 1. MTP prologue: e_norm + full-8192 h_norm + concat [4*N, 4096] -> G32 FP16
    QumaMtpPrologueArgs pro{};
    pro.embd_va   = d_mtp_embd_;
    pro.h_flat_va = d_mtp_h_in_;
    pro.enorm_va  = mtp.enorm;
    pro.hnorm_va  = mtp.hnorm;
    pro.eh_f16_va = d_x_f16_;
    pro.eh_sc_va  = d_x_sc_;
    pro.rms_eps   = model_.hdr.rms_eps;
    pro.N         = (uint32_t) N;
    if (!emit(g, k_.mtp_prologue, 4u, (uint32_t) N, 1u, 256u, 1u, 1u, pro)) return false;

    // 2. eh_proj [2048, 4096] over 4*N streams (N=1 -> nt4, N=2 -> nt8!) -> d_mtp_res_hc_ [N, 8192]
    QumaDenseW4Args ehp{ mtp.eh_proj.qs_va, mtp.eh_proj.sc_va, d_x_f16_, d_x_sc_, d_mtp_res_hc_, 2048u, 4096u, 0u, 0u };
    if (!emit(g, k_.dense_w4_g32[4 * N], 2048u / 64u, 1u, 1u, 64u, 1u, 1u, ehp)) return false;

    // 3. Pre-attn HC-4 mixer + QKV + QK-Norm/RoPE/KV-append
    const auto & lw = mtp.layer;
    if (!enqueue_hc_mix(g, d_mtp_res_hc_, lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up, lw.hc_attn_inject, N)) {
        return false;
    }
    QumaQuantF16Args qa{ d_mixed_, d_x_f16_, d_x_sc_, 2048u, 32u, (uint32_t) N, 0u };
    if (!emit(g, k_.quant_f16_g32, 8u, (uint32_t) N, 1u, 256u, 1u, 1u, qa)) return false;

    QumaDenseW4Args qkv{ lw.attn_qkv.qs_va, lw.attn_qkv.sc_va, d_x_f16_, d_x_sc_, d_qkvz_, 9216u, 2048u, 0u, 1u };
    if (!emit(g, k_.dense_w4_g32[N], 9216u / 64u, 1u, 1u, 64u, 1u, 1u, qkv)) return false;

    QumaQsaPrepArgs qp{};
    qp.qkv_va     = d_qkvz_;
    qp.q_norm_va  = lw.attn_q_norm;
    qp.k_norm_va  = lw.attn_k_norm;
    qp.pos_va     = d_mtp_pos_;
    qp.kv_len_va  = d_mtp_kv_len_;
    qp.q_out_va   = d_attn_tmp_;
    qp.k_cache_va = d_mtp_kv_k_;
    qp.v_cache_va = d_mtp_kv_v_;
    qp.rms_eps    = model_.hdr.rms_eps;
    qp.rope_theta = model_.hdr.rope_theta;
    qp.N          = (uint32_t) N;
    qp.kv_only    = kv_only ? 1u : 0u;
    if (!emit(g, k_.qsa_prep_rope_kv, kv_only ? 2u : 18u, (uint32_t) N, 1u, 256u, 1u, 1u, qp)) return false;

    // Exact parity with llama.cpp qwen4exp.cpp::graph_mtp: stop immediately after K/V writes!
    if (kv_only) return true;

    // 4. Full blk.40 attention + HC post + FFN (MoE + ShExp) + head HC + shared lm_head + argmax
    QumaQsaGqaArgs gqa{ d_attn_tmp_, d_qkvz_, d_mtp_kv_k_, d_mtp_kv_v_, 0ULL, d_mtp_kv_len_, d_attn_o_, (uint32_t) N, 0u };
    if (!emit(g, k_.qsa_gqa_gated, 4u, (uint32_t) N, 1u, 256u, 1u, 1u, gqa)) return false;

    QumaQuantF16Args qo{ d_attn_o_, d_x_f16_, d_x_sc_, 4096u, 32u, (uint32_t) N, 0u };
    if (!emit(g, k_.quant_f16_g32, 16u, (uint32_t) N, 1u, 256u, 1u, 1u, qo)) return false;

    QumaDenseW4Args ao{ lw.attn_o.qs_va, lw.attn_o.sc_va, d_x_f16_, d_x_sc_, d_block_out_, 2048u, 4096u, 0u, 1u };
    if (!emit(g, k_.dense_w4_g32[N], 2048u / 64u, 1u, 1u, 64u, 1u, 1u, ao)) return false;

    QumaHcPostArgs hp{ d_mtp_res_hc_, d_block_out_, d_hc_inj_, (uint32_t) N, 0u };
    if (!emit(g, k_.hc_post, 8u, (uint32_t) N, 1u, 64u, 1u, 1u, hp)) return false;

    if (!enqueue_hc_mix(g, d_mtp_res_hc_, lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up, lw.hc_ffn_inject, N)) {
        return false;
    }
    // MoE + SharedExp writes post-FFN residual into d_mtp_res_hc_ (save/swap d_res_hc_ pointer cleanly!)
    std::swap(d_res_hc_, d_mtp_res_hc_);
    const bool ffn_ok = enqueue_moe_and_shexp(g, lw, N);
    std::swap(d_res_hc_, d_mtp_res_hc_);
    if (!ffn_ok) return false;

    // d_mtp_res_hc_ now holds next-step h_mtp! Head HC mixer reads it without overwriting it.
    if (!enqueue_hc_mix(g, d_mtp_res_hc_, mtp.hc_head_norm, mtp.hc_head_down, mtp.hc_head_up, 0ULL, N)) {
        return false;
    }
    QumaQuantF16Args ql{ d_mixed_, d_x_f16_, d_x_sc_, 2048u, 32u, (uint32_t) N, 0u };
    if (!emit(g, k_.quant_f16_g32, 8u, (uint32_t) N, 1u, 256u, 1u, 1u, ql)) return false;

    const bool use_bilingual = (!draft_id_map_.empty() && draft_lm_buf_.gpu_va != 0ULL);
    const uint64_t lm_qs = use_bilingual ? draft_lm_qs_va_ : model_.lm_head.qs_va;
    const uint64_t lm_sc = use_bilingual ? draft_lm_sc_va_ : model_.lm_head.sc_va;
    const uint32_t V     = use_bilingual ? (uint32_t) draft_id_map_.size()
                         : ((vocab_eval > 0 && vocab_eval <= model_.hdr.vocab_size)
                                ? vocab_eval : model_.hdr.vocab_size);
    QumaDenseW4Args lm{ lm_qs, lm_sc, d_x_f16_, d_x_sc_, d_logits_, V, 2048u, 0u, 1u };
    if (!emit(g, k_.dense_w4_g32[N], V / 64u, 1u, 1u, 64u, 1u, 1u, lm)) return false;

    QumaArgmaxArgs am{ d_logits_, d_top1_, d_top1_v_, V, (uint32_t) N };
    return emit(g, k_.argmax_vocab, (uint32_t) N, 1u, 1u, 256u, 1u, 1u, am);
}

// ============================================================================
// Native DFlash2 Parallel Block Speculative Drafter (5L Dynamic-Conv + Selector)
// ============================================================================
bool QumaEngine::enqueue_dflash_dense(GraphHandle g, const QumaDflashMatRef & w,
                                      uint64_t x_f32_va, uint64_t x_f16_va, uint64_t x_sc_va, uint64_t y_va,
                                      uint32_t M, uint32_t K, int NT, uint32_t flags) {
    if (NT < 1 || NT > MAX_VERIFY_N) return false;
    if (w.dtype == QUMA_F16) {
        QumaMatvecF16Args mm{ w.qs_va, x_f32_va, y_va, M, K, (uint32_t) NT, 1u };
        return emit(g, k_.matvec_f16_sk1[NT], M, 1u, 1u, 64u, 1u, 1u, mm);
    }
    KernelHandle kh = (w.dtype == QUMA_W8A16_G32_SOA) ? k_.dense_w8_g32[NT] : k_.dense_w4_g32[NT];
    QumaDenseW4Args a{ w.qs_va, w.sc_va, x_f16_va, x_sc_va, y_va, M, K, 0u, flags };
    return emit(g, kh, (M + 63u) / 64u, 1u, 1u, 64u, 1u, 1u, a);
}

bool QumaEngine::dflash_inject_features(uint64_t tap_feats_va,
                                        const int32_t * path,
                                        int n_acc,
                                        double * out_inject_ms) {
    if (!initialized_ || !df2_.loaded() || n_acc <= 0) return true;
    if (n_acc > MAX_VERIFY_N || df2_kv_ctx_ + n_acc > cfg_.max_ctx) return false;

    const auto ti0 = std::chrono::steady_clock::now();
    const GraphHandle direct{};
    uint64_t feat_src = tap_feats_va;

    bool contiguous = true;
    if (path) {
        for (int k = 0; k < n_acc; ++k) {
            if (path[k] != k) { contiguous = false; break; }
        }
    }
    if (path && !contiguous) {
        if (!backend_->copy_h2d_async(d_df2_path_, path, (size_t) n_acc * sizeof(int32_t))) return false;
        QumaDf2GatherTapArgs ga{ tap_feats_va, d_df2_path_, d_df2_tap_gather_, (uint32_t) n_acc, 0u };
        if (!emit(direct, k_.df2_gather_tap, 40u, (uint32_t) n_acc, 1u, 64u, 1u, 1u, ga)) return false;
        feat_src = d_df2_tap_gather_;
    }

    // 1. Project [n_acc, 10240] -> fc [2048, 10240] -> enc.output_norm (skipping quant for Native F16!)
    if (df2_.fc.dtype != QUMA_F16) {
        QumaQuantF16Args qf{ feat_src, d_df2_xf16_, d_df2_xsc_, 10240u, 32u, (uint32_t) n_acc, 0u };
        if (!emit(direct, k_.quant_f16_g32, 10240u / 256u, (uint32_t) n_acc, 1u, 256u, 1u, 1u, qf)) return false;
    }
    if (!enqueue_dflash_dense(direct, df2_.fc, feat_src, d_df2_xf16_, d_df2_xsc_, d_df2_inj_h_, 2048u, 10240u, n_acc, 1u)) {
        return false;
    }
    bool need_kv_f32 = false, need_kv_q = false;
    for (int L = 0; L < 5; ++L) {
        if (df2_.layers[L].attn_kv_slice.dtype == QUMA_F16) need_kv_f32 = true;
        else need_kv_q = true;
    }
    QumaDf2RmsNormQuantArgs rn{ d_df2_inj_h_, df2_.enc_output_norm,
                                need_kv_f32 ? d_df2_norm_ : 0ULL,
                                need_kv_q   ? d_df2_xf16_ : 0ULL,
                                need_kv_q   ? d_df2_xsc_  : 0ULL,
                                df2_.hdr.rms_eps, (uint32_t) n_acc };
    if (!emit(direct, k_.df2_rmsnorm_quant, (uint32_t) n_acc, 1u, 1u, 256u, 1u, 1u, rn)) return false;

    // 2. Project K+V into all 5 DFlash2 layers using zero-copy [512, 2048] attn_kv_slice
    const int32_t base_pos = df2_kv_ctx_;
    for (int L = 0; L < 5; ++L) {
        const auto & lw = df2_.layers[L];
        if (!enqueue_dflash_dense(direct, lw.attn_kv_slice, d_df2_norm_, d_df2_xf16_, d_df2_xsc_,
                                  d_df2_qkv_, 512u, 2048u, n_acc, 0u)) {
            return false;
        }
        QumaDf2QkRopeKvArgs qk{};
        qk.qkv_va     = d_df2_qkv_;
        qk.w_qn_va    = 0ULL;
        qk.w_kn_va    = lw.attn_k_norm;
        qk.kv_ctx_va  = d_df2_kv_ctx_;
        qk.q_out_va   = 0ULL;
        qk.k_cache_va = d_df2_kv_k_[L];
        qk.v_cache_va = d_df2_kv_v_[L];
        qk.stride     = 512u;
        qk.k_off      = 0u;
        qk.v_off      = 256u;
        qk.kv_imm     = base_pos;
        qk.rms_eps    = df2_.hdr.rms_eps;
        qk.rope_theta = df2_.hdr.rope_theta;
        qk.is_inject  = 1u;
        qk.N          = (uint32_t) n_acc;
        if (!emit(direct, k_.df2_qk_rope_kv, 2u, (uint32_t) n_acc, 1u, 128u, 1u, 1u, qk)) return false;
    }

    if (!backend_->sync()) return false;
    df2_kv_ctx_ += n_acc;
    if (out_inject_ms) *out_inject_ms += elapsed_ms(ti0);
    return true;
}

bool QumaEngine::enqueue_dflash_block(GraphHandle g, int A) {
    if (!df2_.loaded() || A < 1 || A > 7) return false;
    const int B_run = df2_.hdr.causal ? (A + 1) : (int) df2_.hdr.block_size;
    if (B_run < 2 || B_run > MAX_VERIFY_N) return false;

    for (int L = 0; L < 5; ++L) {
        const auto & lw = df2_.layers[L];

        // Attention block: RMSNorm -> FP16 conv_proj -> conv_in[+quant] -> fused QKV -> QK-Norm/RoPE/KV -> GQA -> attn_o -> conv_out+res
        QumaDf2RmsNormQuantArgs an{ d_df2_cur_, lw.attn_norm, d_df2_norm_, 0ULL, 0ULL, df2_.hdr.rms_eps, (uint32_t) B_run };
        if (!emit(g, k_.df2_rmsnorm_quant, (uint32_t) B_run, 1u, 1u, 256u, 1u, 1u, an)) return false;

        QumaMatvecF16Args acp{ lw.attn_conv_proj, d_df2_norm_, d_df2_dyn_, 512u, 2048u, (uint32_t) B_run, 1u };
        if (!emit(g, k_.matvec_f16_sk1[B_run], 512u, 1u, 1u, 64u, 1u, 1u, acp)) return false;

        const bool qkv_f16 = (lw.attn_qkv.dtype == QUMA_F16);
        QumaDf2ConvInQuantArgs aci{ d_df2_norm_, d_df2_dyn_, lw.attn_conv_base,
                                    qkv_f16 ? d_df2_proj_o_ : 0ULL,
                                    qkv_f16 ? 0ULL : d_df2_xf16_,
                                    qkv_f16 ? 0ULL : d_df2_xsc_,
                                    (uint32_t) B_run, 0u };
        if (!emit(g, k_.df2_conv_in_quant, 8u, (uint32_t) B_run, 1u, 256u, 1u, 1u, aci)) return false;

        if (!enqueue_dflash_dense(g, lw.attn_qkv, d_df2_proj_o_, d_df2_xf16_, d_df2_xsc_, d_df2_qkv_, 2560u, 2048u, B_run, 1u)) return false;

        QumaDf2QkRopeKvArgs qk{};
        qk.qkv_va     = d_df2_qkv_;
        qk.w_qn_va    = lw.attn_q_norm;
        qk.w_kn_va    = lw.attn_k_norm;
        qk.kv_ctx_va  = d_df2_kv_ctx_;
        qk.q_out_va   = d_df2_q_rope_;
        qk.k_cache_va = d_df2_kv_k_[L];
        qk.v_cache_va = d_df2_kv_v_[L];
        qk.stride     = 2560u;
        qk.k_off      = 2048u;
        qk.v_off      = 2304u;
        qk.kv_imm     = -1;
        qk.rms_eps    = df2_.hdr.rms_eps;
        qk.rope_theta = df2_.hdr.rope_theta;
        qk.is_inject  = 0u;
        qk.N          = (uint32_t) B_run;
        if (!emit(g, k_.df2_qk_rope_kv, 18u, (uint32_t) B_run, 1u, 128u, 1u, 1u, qk)) return false;

        QumaDf2GqaArgs gqa{ d_df2_q_rope_, d_df2_kv_k_[L], d_df2_kv_v_[L], d_df2_kv_ctx_, d_df2_attn_o_,
                            (uint32_t) B_run, df2_.hdr.sliding_window, df2_.hdr.causal, 0u };
        if (!emit(g, k_.df2_gqa_attn, 4u, (uint32_t) B_run, 1u, 256u, 1u, 1u, gqa)) return false;

        const bool o_f16 = (lw.attn_o.dtype == QUMA_F16);
        if (!o_f16) {
            QumaQuantF16Args qao{ d_df2_attn_o_, d_df2_xf16_, d_df2_xsc_, 2048u, 32u, (uint32_t) B_run, 0u };
            if (!emit(g, k_.quant_f16_g32, 8u, (uint32_t) B_run, 1u, 256u, 1u, 1u, qao)) return false;
        }

        if (!enqueue_dflash_dense(g, lw.attn_o, d_df2_attn_o_, d_df2_xf16_, d_df2_xsc_, d_df2_proj_o_, 2048u, 2048u, B_run, 1u)) return false;

        QumaDf2ConvOutAddArgs aco{ d_df2_proj_o_, d_df2_dyn_, lw.attn_conv_base, d_df2_cur_, d_df2_cur_, (uint32_t) B_run, 0u };
        if (!emit(g, k_.df2_conv_out_add, 8u, (uint32_t) B_run, 1u, 64u, 1u, 1u, aco)) return false;

        // FFN block: RMSNorm -> FP16 conv_proj -> conv_in[+quant] -> fused ffn_gu -> SwiGLU[+quant] -> ffn_down -> conv_out+res
        QumaDf2RmsNormQuantArgs fn{ d_df2_cur_, lw.ffn_norm, d_df2_norm_, 0ULL, 0ULL, df2_.hdr.rms_eps, (uint32_t) B_run };
        if (!emit(g, k_.df2_rmsnorm_quant, (uint32_t) B_run, 1u, 1u, 256u, 1u, 1u, fn)) return false;

        QumaMatvecF16Args fcp{ lw.ffn_conv_proj, d_df2_norm_, d_df2_dyn_, 512u, 2048u, (uint32_t) B_run, 1u };
        if (!emit(g, k_.matvec_f16_sk1[B_run], 512u, 1u, 1u, 64u, 1u, 1u, fcp)) return false;

        const bool gu_f16 = (lw.ffn_gu.dtype == QUMA_F16);
        QumaDf2ConvInQuantArgs fci{ d_df2_norm_, d_df2_dyn_, lw.ffn_conv_base,
                                    gu_f16 ? d_df2_proj_o_ : 0ULL,
                                    gu_f16 ? 0ULL : d_df2_xf16_,
                                    gu_f16 ? 0ULL : d_df2_xsc_,
                                    (uint32_t) B_run, 0u };
        if (!emit(g, k_.df2_conv_in_quant, 8u, (uint32_t) B_run, 1u, 256u, 1u, 1u, fci)) return false;

        if (!enqueue_dflash_dense(g, lw.ffn_gu, d_df2_proj_o_, d_df2_xf16_, d_df2_xsc_, d_df2_ffn_gu_, 12288u, 2048u, B_run, 1u)) return false;

        const bool dn_f16 = (lw.ffn_down.dtype == QUMA_F16);
        QumaDf2SwiGluQuantArgs sw{ d_df2_ffn_gu_,
                                   dn_f16 ? d_df2_ffn_mid_ : 0ULL,
                                   dn_f16 ? 0ULL : d_df2_xf16_,
                                   dn_f16 ? 0ULL : d_df2_xsc_,
                                   (uint32_t) B_run, 0u };
        if (!emit(g, k_.df2_swiglu_quant, 24u, (uint32_t) B_run, 1u, 256u, 1u, 1u, sw)) return false;

        if (!enqueue_dflash_dense(g, lw.ffn_down, d_df2_ffn_mid_, d_df2_xf16_, d_df2_xsc_, d_df2_proj_o_, 2048u, 6144u, B_run, 1u)) return false;

        QumaDf2ConvOutAddArgs fco{ d_df2_proj_o_, d_df2_dyn_, lw.ffn_conv_base, d_df2_cur_, d_df2_cur_, (uint32_t) B_run, 0u };
        if (!emit(g, k_.df2_conv_out_add, 8u, (uint32_t) B_run, 1u, 64u, 1u, 1u, fco)) return false;
    }

    // Output norm on mask positions [1..A] -> writes BOTH FP32 d_df2_norm_ (for FP16 sel_hidden!)
    // AND G32 FP16 d_df2_xf16_/xsc_ (for shared Target W4A16_G32 lm_head, full 248K OR bilingual 48K!)
    const uint64_t cur_masks_va = d_df2_cur_ + 2048ULL * sizeof(float);
    QumaDf2RmsNormQuantArgs on{ cur_masks_va, df2_.output_norm, d_df2_norm_, d_df2_xf16_, d_df2_xsc_,
                                df2_.hdr.rms_eps, (uint32_t) A };
    if (!emit(g, k_.df2_rmsnorm_quant, (uint32_t) A, 1u, 1u, 256u, 1u, 1u, on)) return false;

    const bool use_bilingual = (!draft_id_map_.empty() && draft_lm_buf_.gpu_va != 0ULL);
    const uint64_t lm_qs = use_bilingual ? draft_lm_qs_va_ : model_.lm_head.qs_va;
    const uint64_t lm_sc = use_bilingual ? draft_lm_sc_va_ : model_.lm_head.sc_va;
    const uint32_t V     = use_bilingual ? (uint32_t) draft_id_map_.size()
                         : ((cfg_.draft_vocab > 0 && (uint32_t) cfg_.draft_vocab <= model_.hdr.vocab_size)
                                ? (uint32_t) cfg_.draft_vocab : model_.hdr.vocab_size);
    QumaDenseW4Args lm{ lm_qs, lm_sc, d_df2_xf16_, d_df2_xsc_, d_logits_, V, 2048u, 0u, 1u };
    if (!emit(g, k_.dense_w4_g32[A], V / 64u, 1u, 1u, 64u, 1u, 1u, lm)) return false;

    QumaDf2TopK16S1Args tk1{ d_logits_, d_df2_part_ids_, d_df2_part_vals_, V, (uint32_t) A };
    if (!emit(g, k_.df2_topk16_s1, 16u, (uint32_t) A, 1u, 256u, 1u, 1u, tk1)) return false;

    QumaDf2TopK16MergeArgs tkm{ d_df2_part_ids_, d_df2_part_vals_, d_df2_top_ids_, d_df2_top_vals_ };
    if (!emit(g, k_.df2_topk16_merge, (uint32_t) A, 1u, 1u, 256u, 1u, 1u, tkm)) return false;

    QumaMatvecF16Args sh{ df2_.sel_hidden, d_df2_norm_, d_df2_gate_, 256u, 2048u, (uint32_t) A, 1u };
    return emit(g, k_.matvec_f16_sk1[A], 256u, 1u, 1u, 64u, 1u, 1u, sh);
}

bool QumaEngine::dflash_draft_block(int32_t anchor_tok,
                                    int draft_len,
                                    QumaDraftTree & out_tree,
                                    double * out_draft_ms) {
    int32_t tok0 = anchor_tok;
    if (!initialized_ || !df2_.loaded() || draft_len <= 0 ||
        df2_kv_ctx_ + (int) df2_.hdr.block_size >= cfg_.max_ctx) {
        out_tree = QumaDraftTree::make_chain(&tok0, 1);
        return true;
    }

    const auto td0 = std::chrono::steady_clock::now();
    const int max_block_d = std::min(7, (int) df2_.hdr.block_size - 1);
    int A = std::clamp(draft_len, 1, max_block_d);
    int eff_n_nodes = A + 1;

    if (cfg_.dflash_adaptive && draft_len >= 3) {
        const float p_hat = df2_adapt_acc_ / std::max(1.0f, df2_adapt_try_);
        if (!cfg_.dflash_tree) {
            int best_d = A;
            float best_sc = -1.0f;
            for (int d = 1; d <= A; ++d) {
                float e = 1.0f, pk = 1.0f;
                for (int k = 1; k <= d; ++k) { pk *= p_hat; e += pk; }
                const float sc = e / (1.0f + 0.08f * (float) d);
                if (sc > best_sc) { best_sc = sc; best_d = d; }
            }
            A = best_d;
            eff_n_nodes = A + 1;
        } else {
            if (df2_ema_acc_ < 2.65f) {
                A = std::min(3, A);
                eff_n_nodes = std::min(5, draft_len + 1);
            } else if (df2_ema_acc_ < 3.70f) {
                A = std::min(5, A);
                eff_n_nodes = std::min(6, draft_len + 1);
            }
        }
    }

    const int B_run = df2_.hdr.causal ? (A + 1) : (int) df2_.hdr.block_size;

    // Overlap anchor_tok PLE NVMe prefetch (<2W) behind GPU DFlash2 draft block!
    ple_.prefetch_async(model_.hdr, anchor_tok, last_tok_[0], last_tok_[1]);

    // Upload [anchor_tok, MASK, MASK, ...] embeddings + current df2_kv_ctx_ cursor
    float h_df2_emb[MAX_VERIFY_N * 2048];
    model_.read_tok_embd(anchor_tok, h_df2_emb);
    model_.read_tok_embd(df2_.hdr.mask_token_id, h_df2_emb + 2048);
    for (int i = 2; i < B_run; ++i) {
        std::memcpy(h_df2_emb + (size_t) i * 2048, h_df2_emb + 2048, 2048 * sizeof(float));
    }
    const int32_t cur_df2_kv = df2_kv_ctx_;
    if (!backend_->copy_h2d_async(d_df2_cur_,    h_df2_emb,   (size_t) B_run * 2048 * sizeof(float)) ||
        !backend_->copy_h2d_async(d_df2_kv_ctx_, &cur_df2_kv, sizeof(int32_t))) {
        return false;
    }

    if (cfg_.use_graph) {
        if (!dflash_graphs_[A].valid()) {
            GraphHandle g = backend_->graph_begin();
            if (!g.valid()) return false;
            if (!enqueue_dflash_block(g, A) || !backend_->graph_end(g)) {
                backend_->graph_destroy(g);
                return false;
            }
            dflash_graphs_[A] = g;
        }
        if (!backend_->graph_submit_sync(dflash_graphs_[A])) return false;
    } else {
        if (!enqueue_dflash_block(GraphHandle{}, A) || !backend_->sync()) return false;
    }

    int32_t h_ids[7 * 16]   = {};
    float   h_vals[7 * 16]  = {};
    float   h_gate[7 * 256] = {};
    if (!backend_->copy_d2h(h_ids,  d_df2_top_ids_,  (size_t) A * 16  * sizeof(int32_t)) ||
        !backend_->copy_d2h(h_vals, d_df2_top_vals_, (size_t) A * 16  * sizeof(float)) ||
        !backend_->copy_d2h(h_gate, d_df2_gate_,     (size_t) A * 256 * sizeof(float))) {
        return false;
    }

    // Remap local bilingual draft lm_head row indices -> original 248K vocab IDs BEFORE selector lookup!
    // Also sanitize any out-of-range sentinel ID (DF-3 defense-in-depth on NaN/extreme logits).
    const int32_t V_full_i32 = (int32_t) model_.hdr.vocab_size;
    if (!draft_id_map_.empty()) {
        const size_t n_map = draft_id_map_.size();
        for (int i = 0; i < A * 16; ++i) {
            const int32_t r = h_ids[i];
            h_ids[i] = (r >= 0 && (size_t) r < n_map) ? draft_id_map_[(size_t) r] : draft_id_map_[0];
        }
    } else {
        for (int i = 0; i < A * 16; ++i) {
            if (h_ids[i] < 0 || h_ids[i] >= V_full_i32) h_ids[i] = 0;
        }
    }
    const float lscale = (df2_.hdr.logit_scale != 0.0f && df2_.hdr.logit_scale != 1.0f)
                       ? df2_.hdr.logit_scale : 1.0f;
    if (lscale != 1.0f) {
        for (int i = 0; i < A * 16; ++i) h_vals[i] *= lscale;
    }

    // Zero-VRAM CPU Pairwise Selector Lattice Scoring (exact FP16 codebooks, ~0.04 ms!)
    float scores[7][16][16];
    float succ_buf[16][256];
    float prev_buf[256];
    float cond_buf[256];
    for (int p = 0; p < A; ++p) {
        const int32_t * cids = h_ids  + p * 16;
        const float   * uval = h_vals + p * 16;
        const float   * gvec = h_gate + p * 256;
        for (int j = 0; j < 16; ++j) {
            df2_.read_sel_next(cids[j], succ_buf[j]);
        }
        const int n_pred = (p == 0) ? 1 : 16;
        for (int i = 0; i < n_pred; ++i) {
            const int32_t pid = (p == 0) ? anchor_tok : h_ids[(p - 1) * 16 + i];
            df2_.read_sel_prev(pid, prev_buf);
            for (int r = 0; r < 256; ++r) cond_buf[r] = prev_buf[r] * gvec[r];
            for (int j = 0; j < 16; ++j) {
                float dot = 0.0f;
                const float * sv = succ_buf[j];
                for (int r = 0; r < 256; ++r) dot += sv[r] * cond_buf[r];
                scores[p][i][j] = dot + uval[j];
            }
        }
    }

    out_tree = {};
    out_tree.N = 1;
    out_tree.tokens[0] = anchor_tok;
    out_tree.parent[0] = -1;

    if (!cfg_.dflash_tree) {
        int prev_idx = 0;
        for (int p = 0; p < A; ++p) {
            const float * row = scores[p][p == 0 ? 0 : prev_idx];
            int best_j = 0;
            for (int j = 1; j < 16; ++j) {
                if (row[j] > row[best_j]) best_j = j;
            }
            prev_idx = best_j;
            const int u = out_tree.N++;
            out_tree.tokens[u] = h_ids[p * 16 + best_j];
            out_tree.parent[u] = u - 1;
        }
        df2_adapt_last_d_ = A;
    } else {
        const float inv_t = 1.0f / (cfg_.dflash_tree_temp > 0.05f ? cfg_.dflash_tree_temp : 2.0f);
        const float depth_pen = (cfg_.dflash_depth_pen >= 0.0f)
                              ? cfg_.dflash_depth_pen
                              : ((df2_ema_acc_ < 2.8f) ? 0.28f : 0.10f);
        float logp[7][16][16];
        for (int p = 0; p < A; ++p) {
            const int n_pred = (p == 0) ? 1 : 16;
            for (int i = 0; i < n_pred; ++i) {
                const float * row = scores[p][i];
                float mx = row[0];
                for (int j = 1; j < 16; ++j) if (row[j] > mx) mx = row[j];
                float sm = 0.0f;
                for (int j = 0; j < 16; ++j) sm += std::exp((row[j] - mx) * inv_t);
                const float lse = mx * inv_t + std::log(sm);
                for (int j = 0; j < 16; ++j) {
                    logp[p][i][j] = (row[j] * inv_t - lse) - (p > 0 ? depth_pen : 0.0f);
                }
            }
        }
        float node_lp[16] = {};
        int   node_cj[16] = {};
        int   node_dp[16] = {};
        bool  used[16][16] = {};
        while (out_tree.N < eff_n_nodes) {
            int best_u = -1, best_p = 0, best_j = 0;
            float best_lp = -1e30f;
            for (int u = 0; u < out_tree.N; ++u) {
                const int p = node_dp[u];
                if (p >= A) continue;
                const int pi = (p == 0) ? 0 : node_cj[u];
                for (int j = 0; j < 16; ++j) {
                    if (used[u][j]) continue;
                    const float jlp = node_lp[u] + logp[p][pi][j];
                    if (jlp > best_lp) { best_lp = jlp; best_u = u; best_p = p; best_j = j; }
                }
            }
            if (best_u < 0) break;
            used[best_u][best_j] = true;
            const int nu = out_tree.N++;
            out_tree.tokens[nu] = h_ids[best_p * 16 + best_j];
            out_tree.parent[nu] = best_u;
            node_lp[nu] = best_lp;
            node_cj[nu] = best_j;
            node_dp[nu] = best_p + 1;
        }
        int mx_d = 1;
        for (int u = 1; u < out_tree.N; ++u) if (node_dp[u] > mx_d) mx_d = node_dp[u];
        df2_adapt_last_d_ = mx_d;
    }

    out_tree.build_derived();
    if (out_draft_ms) *out_draft_ms += elapsed_ms(td0);
    return true;
}

// ============================================================================
// Graph Builder (NT = 1..8 incl. NT = 3)
// ============================================================================
bool QumaEngine::build_step_graph(int NT, bool tree_verify, bool is_chain) {
    if (!initialized_ || NT < 1 || NT > MAX_VERIFY_N) return false;
    GraphHandle & slot = !tree_verify ? seq_graphs_[NT]
                                      : (is_chain ? chain_graphs_[NT] : tree_graphs_[NT]);
    if (slot.valid()) {
        backend_->graph_destroy(slot);
        slot = {};
    }
    GraphHandle g = backend_->graph_begin();
    if (!g.valid()) return false;
    if (!enqueue_40L_body(g, NT, true, false, tree_verify, is_chain) || !backend_->graph_end(g)) {
        backend_->graph_destroy(g);
        return false;
    }
    slot = g;
    return true;
}

// ============================================================================
// Forward Step, Prefill, Speculative Tree Verify & 2-Launch Commit
// ============================================================================
bool QumaEngine::forward_step(const int32_t * tokens,
                              int N,
                              bool compute_logits,
                              int32_t * out_top1,
                              float * out_logits_last,
                              double * out_io_ms,
                              bool allow_graph) {
    if (!initialized_ || N < 1 || N > MAX_VERIFY_N || kv_len_ + N > cfg_.max_ctx) return false;

    const auto tio0 = std::chrono::steady_clock::now();
    for (int t = 0; t < N; ++t) {
        h_pos_[t] = kv_len_ + t;
        model_.read_tok_embd(tokens[t], h_embd_.data() + (size_t) t * 2048);
    }
    ple_.read_batch_ple(model_.hdr, tokens, N, last_tok_[0], last_tok_[1], h_ple_.data(), nullptr);
    for (int t = 0; t < N; ++t) {
        last_tok_[0] = last_tok_[1];
        last_tok_[1] = tokens[t];
    }
    if (out_io_ms) *out_io_ms += elapsed_ms(tio0);

    const int32_t cur_kv = kv_len_;
    if (!backend_->copy_h2d_async(d_embd_,    h_embd_.data(), (size_t) N * 2048 * sizeof(float)) ||
        !backend_->copy_h2d_async(d_ple_emb_, h_ple_.data(),  (size_t) N * 2048 * sizeof(float)) ||
        !backend_->copy_h2d_async(d_pos_,     h_pos_.data(),  (size_t) N * sizeof(int32_t)) ||
        !backend_->copy_h2d_async(d_kv_len_,  &cur_kv,        sizeof(int32_t))) {
        return false;
    }

    const bool last_only = (!allow_graph && compute_logits && N > 1);
    if (cfg_.use_graph && allow_graph && compute_logits) {
        if (!seq_graphs_[N].valid() && !build_step_graph(N, false)) return false;
        if (!backend_->graph_submit_sync(seq_graphs_[N])) return false;
    } else {
        if (!enqueue_40L_body(GraphHandle{}, N, compute_logits, last_only, false)) return false;
        if (!backend_->sync()) return false;
    }

    kv_len_ += N;

    if (compute_logits) {
        if (out_top1) {
            if (!backend_->copy_d2h(out_top1, d_top1_, (size_t) N * sizeof(int32_t))) return false;
        }
        if (out_logits_last) {
            const uint64_t loff = last_only ? 0ULL : ((uint64_t)(N - 1) * model_.hdr.vocab_size * sizeof(float));
            if (!backend_->copy_d2h(out_logits_last, d_logits_ + loff,
                                    (size_t) model_.hdr.vocab_size * sizeof(float))) {
                return false;
            }
        }
    }
    return true;
}

bool QumaEngine::mtp_kv_only_catchup(const int32_t * tokens,
                                     uint64_t h_base_va,
                                     const int32_t * h_indices,
                                     int n_tokens,
                                     int start_pos) {
    if (!initialized_ || !model_.mtp.present || n_tokens <= 0) return true;
    if (start_pos + n_tokens > cfg_.max_ctx) return false;

    float h_emb[2 * 2048];
    int32_t pos2[2];
    int done = 0;
    while (done < n_tokens) {
        const int chunk = std::min(2, n_tokens - done);
        for (int i = 0; i < chunk; ++i) {
            model_.read_tok_embd(tokens[done + i], h_emb + (size_t) i * 2048);
            pos2[i] = start_pos + done + i;
            const int hi = h_indices ? h_indices[done + i] : (done + i);
            const uint64_t src_h = h_base_va + (uint64_t) hi * 8192ULL * sizeof(float);
            const uint64_t dst_h = d_mtp_h_in_ + (uint64_t) i * 8192ULL * sizeof(float);
            if (!backend_->copy_d2d(dst_h, src_h, 8192ULL * sizeof(float))) return false;
        }
        const int32_t cur_mtp_kv = start_pos + done;
        if (!backend_->copy_h2d(d_mtp_embd_,   h_emb,       (size_t) chunk * 2048 * sizeof(float)) ||
            !backend_->copy_h2d(d_mtp_pos_,    pos2,        (size_t) chunk * sizeof(int32_t)) ||
            !backend_->copy_h2d(d_mtp_kv_len_, &cur_mtp_kv, sizeof(int32_t))) {
            return false;
        }
        // Direct immediate dispatch (no graph leak on catch-up chunks)
        if (!enqueue_mtp_body(GraphHandle{}, chunk, true, 0u)) return false;
        if (!backend_->sync()) return false;
        done += chunk;
    }
    mtp_kv_len_ = start_pos + n_tokens;
    return true;
}

bool QumaEngine::prefill(const std::vector<int32_t> & prompt,
                         int32_t & out_first_tok,
                         std::vector<float> * out_last_logits,
                         double * out_io_ms,
                         bool mirror_draft) {
    if (!initialized_ || prompt.empty() || (int) prompt.size() >= cfg_.max_ctx) return false;
    if (!reset_state()) return false;

    const bool mirror_dflash = mirror_draft && (df2_.loaded() && cfg_.dflash_len > 0);
    const bool mirror_mtp    = mirror_draft && (!mirror_dflash && model_.mtp.present && cfg_.mtp_max_depth > 0);
    if (out_last_logits) out_last_logits->resize(model_.hdr.vocab_size);

    // Direct immediate-dispatch prefill in chunks <= 8 (ZERO graph capture -> ZERO graph leak!)
    size_t off = 0;
    while (off < prompt.size()) {
        const int n = (int) std::min<size_t>(MAX_VERIFY_N, prompt.size() - off);
        const bool is_last = (off + (size_t) n == prompt.size());
        int32_t top1[MAX_VERIFY_N] = {};
        if (!forward_step(prompt.data() + off, n, is_last,
                          is_last ? top1 : nullptr,
                          (is_last && out_last_logits) ? out_last_logits->data() : nullptr,
                          out_io_ms,
                          /*allow_graph=*/false)) {
            return false;
        }
        if (is_last) out_first_tok = top1[n - 1];

        // Inject prompt target layer taps into DFlash2 KV cache (maintains df2_kv_ctx_ == kv_len_!)
        if (mirror_dflash) {
            if (!dflash_inject_features(d_tap_feats_, nullptr, n)) return false;
        }

        // Mirror prompt into blk.40 MTP KV cache: MTP pos p pairs (prompt[p+1], h_p)
        if (mirror_mtp) {
            // Pair previous chunk's last h (stored in d_mtp_h_anchor_) with prompt[off]
            if (off > 0) {
                const int32_t h0 = 0;
                if (!mtp_kv_only_catchup(&prompt[off], d_mtp_h_anchor_, &h0, 1, (int) off - 1)) {
                    return false;
                }
            }
            // Pair within-chunk (prompt[off + i + 1], d_res_hc_[i]) for i = 0 .. n - 2
            if (n > 1) {
                int32_t h_idx[MAX_VERIFY_N];
                for (int i = 0; i < n - 1; ++i) h_idx[i] = i;
                if (!mtp_kv_only_catchup(&prompt[off + 1], d_res_hc_, h_idx, n - 1, (int) off)) {
                    return false;
                }
            }
            // Save chunk's final h (d_res_hc_[n - 1]) into d_mtp_h_anchor_ for next chunk / Draft Step 0
            const uint64_t last_h = d_res_hc_ + (uint64_t)(n - 1) * 8192ULL * sizeof(float);
            if (!backend_->copy_d2d(d_mtp_h_anchor_, last_h, 8192ULL * sizeof(float))) return false;
        }
        off += (size_t) n;
    }
    return true;
}

bool QumaEngine::verify_tree(const QumaDraftTree & tree,
                             int32_t * out_top1,
                             double * out_io_ms,
                             double * out_gpu_ms) {
    const int N = tree.N;
    if (!initialized_ || N < 1 || N > MAX_VERIFY_N || kv_len_ + N > cfg_.max_ctx) return false;

    const auto tio0 = std::chrono::steady_clock::now();
    for (int t = 0; t < N; ++t) {
        h_pos_[t]   = kv_len_ + tree.depth[t];
        h_par_[t]   = tree.parent[t];
        h_tmask_[t] = tree.mask[t];
        model_.read_tok_embd(tree.tokens[t], h_embd_.data() + (size_t) t * 2048);
    }
    ple_.read_batch_ple(model_.hdr, tree.tokens, N, last_tok_[0], last_tok_[1], h_ple_.data(), tree.parent);
    if (out_io_ms) *out_io_ms += elapsed_ms(tio0);

    const auto tg0 = std::chrono::steady_clock::now();
    const int32_t cur_kv = kv_len_;
    if (!backend_->copy_h2d_async(d_embd_,      h_embd_.data(),  (size_t) N * 2048 * sizeof(float)) ||
        !backend_->copy_h2d_async(d_ple_emb_,   h_ple_.data(),   (size_t) N * 2048 * sizeof(float)) ||
        !backend_->copy_h2d_async(d_pos_,       h_pos_.data(),   (size_t) N * sizeof(int32_t)) ||
        !backend_->copy_h2d_async(d_parent_,    h_par_.data(),   (size_t) N * sizeof(int32_t)) ||
        !backend_->copy_h2d_async(d_tmask_,     h_tmask_.data(), (size_t) N * sizeof(uint64_t)) ||
        !backend_->copy_h2d_async(d_dfs_ops_,   tree.dfs_ops,    (size_t) tree.dfs_n_ops * sizeof(int32_t)) ||
        !backend_->copy_h2d_async(d_dfs_n_ops_, &tree.dfs_n_ops, sizeof(int32_t)) ||
        !backend_->copy_h2d_async(d_kv_len_,    &cur_kv,         sizeof(int32_t))) {
        return false;
    }

    const bool is_chain = (tree.max_stack_used == 0);
    if (cfg_.use_graph) {
        GraphHandle & slot = is_chain ? chain_graphs_[N] : tree_graphs_[N];
        if (!slot.valid() && !build_step_graph(N, true, is_chain)) return false;
        if (!backend_->graph_submit_sync(slot)) return false;
    } else {
        if (!enqueue_40L_body(GraphHandle{}, N, true, false, true, is_chain)) return false;
        if (!backend_->sync()) return false;
    }

    if (!backend_->copy_d2h(out_top1, d_top1_, (size_t) N * sizeof(int32_t))) return false;
    if (out_gpu_ms) *out_gpu_ms += elapsed_ms(tg0);
    return true;
}

bool QumaEngine::commit_verify_path(const QumaDraftTree & tree,
                                    const int32_t * path,
                                    int n_acc,
                                    double * out_commit_ms) {
    if (!initialized_ || n_acc < 1 || n_acc > tree.N) return false;
    const auto tc0 = std::chrono::steady_clock::now();

    if (!backend_->copy_h2d_async(d_path_, path, (size_t) n_acc * sizeof(int32_t))) return false;

    // 1. PLE dilated Conv1D state commit (1 launch)
    const auto & ple_lw = model_.layers[model_.hdr.ple_layer];
    QumaPleConvArgs pc{ 0ULL, 0ULL, d_ple_cin_, ple_lw.ple_conv1d, d_ple_conv_, d_path_, (uint32_t) n_acc, 2u };
    if (!emit(GraphHandle{}, k_.ple_conv, 32u, 1u, 1u, 256u, 1u, 1u, pc)) return false;

    // 2. ALL 30 GDN Conv1D + SSM state commits in JUST 2 batched launches!
    QumaGdnCommitAll30Args gc30{};
    gc30.save_all_va  = d_gdn_qkv_save_all_;
    gc30.ba_all_va    = 0ULL;
    gc30.ab_all30_va  = 0ULL;
    gc30.state_all_va = d_gdn_conv_[0];
    gc30.path_va      = d_path_;
    gc30.rms_eps      = model_.hdr.rms_eps;
    gc30.n_acc        = (uint32_t) n_acc;
    if (!emit(GraphHandle{}, k_.gdn_conv_commit30, 32u, N_GDN_LAYERS, 1u, 256u, 1u, 1u, gc30)) return false;

    QumaGdnCommitAll30Args gr30{};
    gr30.save_all_va  = d_gdn_conv_save_all_;
    gr30.ba_all_va    = d_gdn_ba_save_all_;
    gr30.ab_all30_va  = d_gdn_ab_all30_;
    gr30.state_all_va = d_gdn_ssm_[0];
    gr30.path_va      = d_path_;
    gr30.rms_eps      = model_.hdr.rms_eps;
    gr30.n_acc        = (uint32_t) n_acc;
    if (!emit(GraphHandle{}, k_.gdn_rec_commit30, 32u, 16u, N_GDN_LAYERS, 64u, 1u, 1u, gr30)) return false;

    // 3. 10L QSA KV compaction (ONLY needed when accepted tree branch is non-contiguous: path[k] != k!)
    bool need_compact = false;
    for (int k = 0; k < n_acc; ++k) {
        if (path[k] != k) { need_compact = true; break; }
    }
    if (need_compact) {
        for (int ai = 0; ai < N_QSA_LAYERS; ++ai) {
            QumaKvCompactArgs kc{ d_kv_k_[ai], d_kv_v_[ai], d_path_, (uint32_t) kv_len_, (uint32_t) n_acc };
            if (!emit(GraphHandle{}, k_.qsa_kv_compact, 2u, 1u, 1u, 256u, 1u, 1u, kc)) return false;
        }
    }

    if (!backend_->sync()) return false;

    for (int k = 0; k < n_acc; ++k) {
        last_tok_[0] = last_tok_[1];
        last_tok_[1] = tree.tokens[path[k]];
    }
    kv_len_ += n_acc;
    if (out_commit_ms) *out_commit_ms += elapsed_ms(tc0);
    return true;
}

bool QumaEngine::mtp_draft_chain(int32_t anchor_tok,
                                 int draft_depth,
                                 QumaDraftTree & out_chain,
                                 double * out_draft_ms) {
    draft_depth = std::clamp(draft_depth, 0, MAX_MTP_DEPTH);
    int32_t chain_toks[MAX_VERIFY_N] = {};
    chain_toks[0] = anchor_tok;

    if (!initialized_ || !model_.mtp.present || draft_depth == 0 ||
        mtp_kv_len_ + draft_depth >= cfg_.max_ctx) {
        out_chain = QumaDraftTree::make_chain(chain_toks, 1);
        return true;
    }

    const auto td0 = std::chrono::steady_clock::now();

    // Overlap anchor_tok PLE NVMe/SSD read asynchronously (<2W) behind GPU MTP drafting!
    ple_.prefetch_async(model_.hdr, anchor_tok, last_tok_[0], last_tok_[1]);

    const uint32_t v_eval = (cfg_.draft_vocab > 0) ? (uint32_t) cfg_.draft_vocab : model_.hdr.vocab_size;

    if (cfg_.use_graph && !mtp_step_graph_.valid()) {
        GraphHandle g = backend_->graph_begin();
        if (!g.valid()) return false;
        if (!enqueue_mtp_body(g, 1, false, v_eval) || !backend_->graph_end(g)) {
            backend_->graph_destroy(g);
            return false;
        }
        mtp_step_graph_ = g;
    }

    float emb1[2048];
    int32_t cur_tok = anchor_tok;
    for (int d = 0; d < draft_depth; ++d) {
        model_.read_tok_embd(cur_tok, emb1);
        const int32_t mpos = mtp_kv_len_ + d;
        const uint64_t src_h = (d == 0) ? d_mtp_h_anchor_ : d_mtp_res_hc_;
        if (!backend_->copy_d2d(d_mtp_h_in_, src_h, 8192ULL * sizeof(float)) ||
            !backend_->copy_h2d(d_mtp_embd_,   emb1,  2048 * sizeof(float)) ||
            !backend_->copy_h2d(d_mtp_pos_,    &mpos, sizeof(int32_t)) ||
            !backend_->copy_h2d(d_mtp_kv_len_, &mpos, sizeof(int32_t))) {
            return false;
        }
        if (cfg_.use_graph) {
            if (!backend_->graph_submit_sync(mtp_step_graph_)) return false;
        } else {
            if (!enqueue_mtp_body(GraphHandle{}, 1, false, v_eval) || !backend_->sync()) return false;
        }
        int32_t next_draft = 0;
        if (!backend_->copy_d2h(&next_draft, d_top1_, sizeof(int32_t))) return false;
        if (!draft_id_map_.empty()) {
            if (next_draft >= 0 && (size_t) next_draft < draft_id_map_.size()) {
                next_draft = draft_id_map_[(size_t) next_draft];
            } else {
                next_draft = draft_id_map_[0];
            }
        }
        chain_toks[1 + d] = next_draft;
        cur_tok = next_draft;
    }

    out_chain = QumaDraftTree::make_chain(chain_toks, 1 + draft_depth);
    if (out_draft_ms) *out_draft_ms += elapsed_ms(td0);
    return true;
}

int QumaEngine::adaptive_depth_for(double ema_acc, int max_d) const {
    if (max_d <= 0) return 0;
    if (!cfg_.adaptive_mtp) return max_d;
    // Fast draft lm_head (<= 65K bilingual/prefix: ~2.1-3.0 ms/step vs ~7.82 ms full 248K!)
    // unlocks deeper speculative chains (cur_d = 2..3) at much lower break-even acceptance rates!
    const bool fast_draft = (active_draft_vocab() <= 65536u);
    if (fast_draft) {
        if (ema_acc < 0.16) return 0;
        if (ema_acc < 0.36) return std::min(max_d, 1);
        if (ema_acc < 0.54) return std::min(max_d, 2);
        if (ema_acc < 0.66) return std::min(max_d, 3);
        return max_d;
    }
    if (ema_acc < 0.25) return 0; // Low-acceptance prose bypass -> pure Batch=1 (never slower!)
    if (ema_acc < 0.45) return std::min(max_d, 1);
    if (ema_acc < 0.62) return std::min(max_d, 2);
    if (ema_acc < 0.72) return std::min(max_d, 3);
    return max_d;
}

int32_t QumaEngine::sample_logits_host(const float * logits, uint32_t V, float temp, uint64_t & rng_state) const {
    if (V == 0) return 0;
    if (temp <= 0.0f) {
        int32_t best = 0;
        float best_v = -std::numeric_limits<float>::infinity();
        for (uint32_t i = 0; i < V; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best = (int32_t) i; }
        }
        return best;
    }
    // Top-40 temperature sampling
    constexpr int TOP_K = 40;
    std::vector<std::pair<float, int32_t>> top;
    top.reserve(TOP_K + 1);
    float max_l = -std::numeric_limits<float>::infinity();
    for (uint32_t i = 0; i < V; ++i) {
        const float v = logits[i];
        if (v > max_l) max_l = v;
        if ((int) top.size() < TOP_K) {
            top.emplace_back(v, (int32_t) i);
            if ((int) top.size() == TOP_K) {
                std::make_heap(top.begin(), top.end(),
                               [](const auto & a, const auto & b) { return a.first > b.first; });
            }
        } else if (v > top.front().first) {
            std::pop_heap(top.begin(), top.end(),
                          [](const auto & a, const auto & b) { return a.first > b.first; });
            top.back() = { v, (int32_t) i };
            std::push_heap(top.begin(), top.end(),
                           [](const auto & a, const auto & b) { return a.first > b.first; });
        }
    }
    double sum = 0.0;
    std::vector<double> probs(top.size());
    for (size_t i = 0; i < top.size(); ++i) {
        probs[i] = std::exp((double)(top[i].first - max_l) / (double) temp);
        sum += probs[i];
    }
    const double u = (double)(xorshift64star(rng_state) >> 11) * (1.0 / 9007199254740992.0) * sum;
    double acc = 0.0;
    for (size_t i = 0; i < top.size(); ++i) {
        acc += probs[i];
        if (acc >= u) return top[i].second;
    }
    return top.back().second;
}

// ============================================================================
// End-to-End Generation (Pure Batch=1 OR Adaptive Fast-MTP Speculative)
// ============================================================================
bool QumaEngine::generate(const std::vector<int32_t> & prompt,
                          int max_new_tokens,
                          float temperature,
                          uint64_t rng_seed,
                          std::vector<int32_t> & out_tokens,
                          QumaGenStats * out_stats) {
    out_tokens.clear();
    QumaGenStats st{};
    st.prompt_tokens = (int) prompt.size();
    if (!initialized_ || prompt.empty() || max_new_tokens <= 0) return false;

    const bool use_dflash = (df2_.loaded() && cfg_.dflash_len > 0 && temperature <= 0.0f);
    const bool use_spec   = (!use_dflash && model_.mtp.present && cfg_.mtp_max_depth > 0 && temperature <= 0.0f);
    std::vector<float> host_logits;
    if (temperature > 0.0f) host_logits.resize(model_.hdr.vocab_size);

    const auto t_pp0 = std::chrono::steady_clock::now();
    int32_t anchor_tok = 0;
    if (!prefill(prompt, anchor_tok, temperature > 0.0f ? &host_logits : nullptr,
                 &st.ple_io_ms, /*mirror_draft=*/(use_dflash || use_spec))) {
        return false;
    }
    if (temperature > 0.0f) {
        anchor_tok = sample_logits_host(host_logits.data(), model_.hdr.vocab_size, temperature, rng_seed);
    }
    st.prefill_ms = elapsed_ms(t_pp0);
    out_tokens.push_back(anchor_tok);

    const auto is_eog = [&](int32_t tok) {
        return tok == (int32_t) model_.hdr.eos_id || tok == (int32_t) model_.hdr.ple_eos_id;
    };

    const auto t_dec0 = std::chrono::steady_clock::now();
    if (use_dflash) {
        // Native DFlash2 Parallel Block (Chain K=1..7 OR Tree N=2..8) Speculative Decoding
        // Guaranteed 100% lossless bit-exact parity vs pure Batch=1 (target always verifies full 248K!)
        while ((int) out_tokens.size() < max_new_tokens && kv_len_ + 1 < cfg_.max_ctx) {
            if (is_eog(anchor_tok)) break;

            const int rem = max_new_tokens - (int) out_tokens.size();
            const int max_k = std::min(cfg_.dflash_len, std::min(rem - 1, cfg_.max_ctx - kv_len_ - 1));
            if (max_k <= 0 || df2_kv_ctx_ + (int) df2_.hdr.block_size >= cfg_.max_ctx) {
                int32_t next_tok = 0;
                if (!forward_step(&anchor_tok, 1, true, &next_tok, nullptr, &st.ple_io_ms, true)) return false;
                if (df2_kv_ctx_ + 1 < cfg_.max_ctx) {
                    if (!dflash_inject_features(d_tap_feats_, nullptr, 1, &st.dflash_inject_ms)) return false;
                }
                out_tokens.push_back(next_tok);
                anchor_tok = next_tok;
                continue;
            }

            // A. Draft parallel block of K = 1..7 tokens via 5-layer DFlash2 + CPU selector lattice
            QumaDraftTree tree{};
            if (!dflash_draft_block(anchor_tok, max_k, tree, &st.mtp_draft_ms)) return false;

            // B. Verify ALL N = tree.N (2..8) nodes in ONE 40L non-mutating static graph!
            int32_t top1[MAX_VERIFY_N] = {};
            if (!verify_tree(tree, top1, &st.ple_io_ms, &st.verify_ms)) return false;

            // C. Exact greedy accept walk
            int32_t path[MAX_VERIFY_N] = {};
            int n_acc = 0;
            int cur = 0;
            int32_t bonus_tok = top1[0];
            for (;;) {
                path[n_acc++] = cur;
                const int32_t pred = top1[cur];
                int match = -1;
                for (int v = cur + 1; v < tree.N; ++v) {
                    if (tree.parent[v] == cur && tree.tokens[v] == pred) { match = v; break; }
                }
                if (match < 0) { bonus_tok = pred; break; }
                cur = match;
            }

            const int emit_limit = max_new_tokens - (int) out_tokens.size();
            bool stopped_eog = false;
            int valid_acc = 1;
            for (int k = 1; k < n_acc; ++k) {
                if ((int) out_tokens.size() >= max_new_tokens) break;
                const int32_t dt = tree.tokens[path[k]];
                out_tokens.push_back(dt);
                ++valid_acc;
                if (is_eog(dt)) { stopped_eog = true; break; }
            }
            if (!stopped_eog && (int) out_tokens.size() < max_new_tokens && emit_limit > (valid_acc - 1)) {
                out_tokens.push_back(bonus_tok);
            }

            // D. Commit accepted path in Target (2-launch 30L GDN commit + PLE + optional QSA compact)
            if (!commit_verify_path(tree, path, valid_acc, &st.commit_ms)) return false;

            // E. Inject ONLY accepted target tap features into DFlash2 KV (df2_kv_ctx_ == kv_len_!)
            if (!dflash_inject_features(d_tap_feats_, path, valid_acc, &st.dflash_inject_ms)) return false;

            const int n_draft_acc = valid_acc - 1;
            ++st.spec_rounds;
            st.spec_drafted  += (tree.N - 1);
            st.spec_accepted += n_draft_acc;

            // Update DFlash2 adaptive trackers
            df2_ema_acc_ = df2_ema_acc_ * 0.80f + (float) valid_acc * 0.20f;
            if (df2_adapt_last_d_ > 0) {
                const int acc_d = std::min(n_draft_acc, df2_adapt_last_d_);
                const int try_d = acc_d + (acc_d < df2_adapt_last_d_ ? 1 : 0);
                df2_adapt_acc_ = df2_adapt_acc_ * 0.88f + (float) acc_d;
                df2_adapt_try_ = df2_adapt_try_ * 0.88f + (float) std::max(1, try_d);
                df2_adapt_last_d_ = 0;
            }
            anchor_tok = bonus_tok;
            if (stopped_eog) break;
        }
        st.final_ema_acc = (double) df2_ema_acc_;
    } else if (!use_spec) {
        // Pure Batch=1 sequential decode
        while ((int) out_tokens.size() < max_new_tokens && kv_len_ + 1 < cfg_.max_ctx) {
            const int32_t cur = out_tokens.back();
            if (is_eog(cur)) break;
            int32_t next_tok = 0;
            if (!forward_step(&cur, 1, true, &next_tok,
                              temperature > 0.0f ? host_logits.data() : nullptr,
                              &st.ple_io_ms, true)) {
                return false;
            }
            if (temperature > 0.0f) {
                next_tok = sample_logits_host(host_logits.data(), model_.hdr.vocab_size, temperature, rng_seed);
            }
            out_tokens.push_back(next_tok);
        }
    } else {
        // Adaptive Fast-MTP (blk.40) Speculative Chain Verify + 2-Launch Commit + KV-Only Catch-Up
        double ema_acc = 0.60;
        int b1_cooldown = 0;
        while ((int) out_tokens.size() < max_new_tokens && kv_len_ + 1 < cfg_.max_ctx) {
            if (is_eog(anchor_tok)) break;

            int rem = max_new_tokens - (int) out_tokens.size();
            int cur_d = 0;
            bool adaptive_bypass = false;
            if (b1_cooldown > 0) {
                cur_d = 0;
                adaptive_bypass = true;
                --b1_cooldown;
            } else {
                cur_d = adaptive_depth_for(ema_acc, cfg_.mtp_max_depth);
                if (cur_d == 0 && cfg_.adaptive_mtp) {
                    adaptive_bypass = true;
                    b1_cooldown = 3; // Run 4 Batch=1 tokens before probing cur_d=1 again
                }
            }
            cur_d = std::min(cur_d, std::min(rem - 1, cfg_.max_ctx - kv_len_ - 1));
            cur_d = std::max(0, cur_d);

            if (cur_d == 0) {
                // Fast Batch=1 bypass (keeps MTP KV synchronized with 1 KV-only token!)
                if (adaptive_bypass) ++st.spec_b1_bypasses;
                int32_t next_tok = 0;
                if (!forward_step(&anchor_tok, 1, true, &next_tok, nullptr, &st.ple_io_ms, true)) {
                    return false;
                }
                // Ground MTP KV at mtp_kv_len_ with (anchor_tok, d_mtp_h_anchor_) and advance anchor h!
                const int32_t h0 = 0;
                if (!mtp_kv_only_catchup(&anchor_tok, d_mtp_h_anchor_, &h0, 1, mtp_kv_len_)) return false;
                if (!backend_->copy_d2d(d_mtp_h_anchor_, d_res_hc_, 8192ULL * sizeof(float))) return false;
                out_tokens.push_back(next_tok);
                anchor_tok = next_tok;
                if (b1_cooldown == 0) {
                    const double probe_floor = (active_draft_vocab() <= 65536u) ? 0.20 : 0.30;
                    ema_acc = std::max(ema_acc, probe_floor); // Allow single probe next round
                }
                continue;
            }

            // A. Draft `cur_d` tokens via blk.40 (overlaps anchor PLE prefetch <2W!)
            QumaDraftTree chain{};
            if (!mtp_draft_chain(anchor_tok, cur_d, chain, &st.mtp_draft_ms)) return false;

            // B. Verify ALL NT = 1 + cur_d nodes in ONE 40L non-mutating tree graph!
            int32_t top1[MAX_VERIFY_N] = {};
            if (!verify_tree(chain, top1, &st.ple_io_ms, &st.verify_ms)) return false;

            // C. Exact greedy accept walk
            int32_t path[MAX_VERIFY_N] = {};
            int n_acc = 0;
            int cur = 0;
            int32_t bonus_tok = top1[0];
            for (;;) {
                path[n_acc++] = cur;
                const int32_t pred = top1[cur];
                int match = -1;
                for (int v = cur + 1; v < chain.N; ++v) {
                    if (chain.parent[v] == cur && chain.tokens[v] == pred) { match = v; break; }
                }
                if (match < 0) { bonus_tok = pred; break; }
                cur = match;
            }

            // Clamp n_acc if we hit EOG or max_new_tokens mid-chain
            int emit_limit = max_new_tokens - (int) out_tokens.size();
            bool stopped_eog = false;
            int valid_acc = 1; // Anchor was already emitted on previous round
            for (int k = 1; k < n_acc; ++k) {
                if ((int) out_tokens.size() >= max_new_tokens) break;
                const int32_t dt = chain.tokens[path[k]];
                out_tokens.push_back(dt);
                ++valid_acc;
                if (is_eog(dt)) { stopped_eog = true; break; }
            }
            if (!stopped_eog && (int) out_tokens.size() < max_new_tokens && emit_limit > (valid_acc - 1)) {
                out_tokens.push_back(bonus_tok);
            }

            // D. Commit ONLY accepted nodes (`valid_acc`) in 2 batched 30L GDN launches!
            if (!commit_verify_path(chain, path, valid_acc, &st.commit_ms)) return false;

            // E. Re-ground blk.40 MTP KV cache:
            //    Position `mtp_kv_len_` already holds exact (anchor_tok, h_prev) from Draft Step 0!
            //    Rewind tentative draft KV to `mtp_kv_len_ + 1` and run KV-only catch-up for `valid_acc - 1`
            //    accepted drafts paired with true target hidden states d_res_hc_[path[0..valid_acc-2]]!
            const int base_mtp_pos = mtp_kv_len_ + 1;
            if (valid_acc > 1) {
                int32_t catch_toks[MAX_VERIFY_N];
                int32_t catch_hidx[MAX_VERIFY_N];
                for (int j = 0; j < valid_acc - 1; ++j) {
                    catch_toks[j] = chain.tokens[path[j + 1]];
                    catch_hidx[j] = path[j];
                }
                if (!mtp_kv_only_catchup(catch_toks, d_res_hc_, catch_hidx, valid_acc - 1, base_mtp_pos)) {
                    return false;
                }
            } else {
                mtp_kv_len_ = base_mtp_pos;
            }
            // Copy final committed target hidden state d_res_hc_[path[valid_acc - 1]] -> d_mtp_h_anchor_!
            const uint64_t next_h_va = d_res_hc_ + (uint64_t) path[valid_acc - 1] * 8192ULL * sizeof(float);
            if (!backend_->copy_d2d(d_mtp_h_anchor_, next_h_va, 8192ULL * sizeof(float))) return false;

            const int n_draft_acc = valid_acc - 1;
            ++st.spec_rounds;
            st.spec_drafted  += cur_d;
            st.spec_accepted += n_draft_acc;
            const double round_rate = (cur_d > 0) ? ((double) n_draft_acc / (double) cur_d) : 0.0;
            ema_acc = 0.8 * ema_acc + 0.2 * round_rate;
            anchor_tok = bonus_tok;
            if (stopped_eog) break;
        }
        st.final_ema_acc = ema_acc;
    }
    st.decode_ms  = elapsed_ms(t_dec0);
    st.gen_tokens = (int) out_tokens.size();
    if (out_stats) *out_stats = st;
    return true;
}

// ============================================================================
// Component-Level & Fine-Grained Sub-Op X-Ray Profiler (Per-Op GPU Breakdown)
// ============================================================================
bool QumaEngine::profile_xray(int N, QumaXrayStats & s, bool detail) {
    if (!initialized_ || N < 1 || N > MAX_VERIFY_N || kv_len_ + N > cfg_.max_ctx) return false;
    s = {};
    s.N = N;
    s.has_detail = detail;
    const int32_t cur_kv = kv_len_;
    for (int t = 0; t < N; ++t) {
        h_pos_[t]   = cur_kv + t;
        h_par_[t]   = t - 1;
        h_tmask_[t] = (t == 0) ? 1ULL : (h_tmask_[t - 1] | (1ULL << t));
    }
    if (!backend_->copy_h2d(d_pos_,    h_pos_.data(),   (size_t) N * sizeof(int32_t)) ||
        !backend_->copy_h2d(d_parent_, h_par_.data(),   (size_t) N * sizeof(int32_t)) ||
        !backend_->copy_h2d(d_tmask_,  h_tmask_.data(), (size_t) N * sizeof(uint64_t)) ||
        !backend_->copy_h2d(d_kv_len_, &cur_kv,         sizeof(int32_t))) {
        return false;
    }

    // Measure single-sync end-to-end 40L non-mutating chain graph wall time as ground-truth reference
    {
        if (cfg_.use_graph) {
            if (!chain_graphs_[N].valid() && !build_step_graph(N, true, true)) return false;
            if (!backend_->sync()) return false;
            const auto tg0 = std::chrono::steady_clock::now();
            if (!backend_->graph_submit_sync(chain_graphs_[N])) return false;
            s.graph_e2e_ms = elapsed_ms(tg0);
        } else {
            if (!backend_->sync()) return false;
            const auto tg0 = std::chrono::steady_clock::now();
            if (!enqueue_40L_body(GraphHandle{}, N, true, false, true, true) || !backend_->sync()) return false;
            s.graph_e2e_ms = elapsed_ms(tg0);
        }
    }

    auto measure = [&](auto fn, double & acc_ms) -> bool {
        if (!backend_->sync()) return false;
        const auto t0 = std::chrono::steady_clock::now();
        if (!fn()) return false;
        if (!backend_->sync()) return false;
        acc_ms += elapsed_ms(t0);
        return true;
    };

    const GraphHandle direct{};
    const uint32_t sk_bx = (N >= 4) ? 128u : 64u;

    auto profile_hc_mix_detail = [&](uint64_t res_hc_va, uint64_t w_norm_va,
                                     const QumaW4Ref & w_down, const QumaW4Ref & w_up,
                                     uint64_t w_inj_va,
                                     double & t_norm, double & t_down, double & t_red, double & t_up) -> bool {
        QumaHcNormQuantArgs a1{ res_hc_va, w_norm_va, w_inj_va, d_xn_, d_hc_inj_part_, d_x_f16_, d_x_sc_,
                                model_.hdr.rms_eps, (uint32_t) N };
        QumaDenseSplitKArgs a2{ w_down.qs_va, w_down.sc_va, d_x_f16_, d_x_sc_, d_splitk_buf_, 256u, 8192u, 16u, (uint32_t) N };
        QumaHcLoReduceArgs  a3{ d_splitk_buf_, d_hc_inj_part_, w_inj_va ? d_hc_inj_ : 0ULL, d_x_f16_, d_x_sc_, 16u, (uint32_t) N };
        QumaHcUpPreGatedArgs a4{ w_up.qs_va, w_up.sc_va, d_x_f16_, d_x_sc_, d_xn_, d_mixed_, (uint32_t) N, 0u };
        if (!measure([&] { return emit(direct, k_.hc_norm_quant, 4u, (uint32_t) N, 1u, 512u, 1u, 1u, a1); }, t_norm)) return false;
        if (!measure([&] { return emit(direct, k_.dense_w4_sk16[N], 256u / sk_bx, 16u, 1u, sk_bx, 1u, 1u, a2); }, t_down)) return false;
        if (!measure([&] { return emit(direct, k_.hc_lo_reduce, 1u, (uint32_t) N, 1u, 256u, 1u, 1u, a3); }, t_red)) return false;
        if (!measure([&] { return emit(direct, k_.hc_up_pre[N], 32u, 1u, 1u, 256u, 1u, 1u, a4); }, t_up)) return false;
        return true;
    };

    QumaHcInitArgs init_a{ d_embd_, d_res_hc_, (uint32_t) N, 0u };
    if (!measure([&] { return emit(direct, k_.hc_init, 8u, (uint32_t) N, 1u, 64u, 1u, 1u, init_a); },
                 detail ? s.hc_init_ms : s.hc_ms)) return false;

    for (int L = 0; L < N_LAYERS; ++L) {
        const auto & lw = model_.layers[L];
        if (lw.has_ple) {
            if (!measure([&] {
                QumaQuantF16Args qp{ d_ple_emb_, d_x_f16_, d_x_sc_, 2048u, 32u, (uint32_t) N, 0u };
                QumaDenseW4Args  pk{ lw.ple_key.qs_va, lw.ple_key.sc_va, d_x_f16_, d_x_sc_, d_ple_key_, 8192u, 2048u, 0u, 0u };
                QumaDenseW4Args  pv{ lw.ple_value.qs_va, lw.ple_value.sc_va, d_x_f16_, d_x_sc_, d_ple_val_, 2048u, 2048u, 0u, 0u };
                QumaPleGateNormArgs pg{ d_ple_key_, d_ple_val_, d_res_hc_, lw.ple_norm_key, lw.ple_norm_query,
                                        lw.ple_norm_conv, d_ple_gated_, d_ple_cin_, model_.hdr.rms_eps, (uint32_t) N };
                QumaPleConvArgs pc{ d_res_hc_, d_ple_gated_, d_ple_cin_, lw.ple_conv1d, d_ple_conv_, d_parent_, (uint32_t) N, 1u };
                return emit(direct, k_.quant_f16_g32, 8u, (uint32_t) N, 1u, 256u, 1u, 1u, qp) &&
                       emit(direct, k_.dense_w4_g32[N], 128u, 1u, 1u, 64u, 1u, 1u, pk) &&
                       emit(direct, k_.dense_w4_g32[N], 32u, 1u, 1u, 64u, 1u, 1u, pv) &&
                       emit(direct, k_.ple_gate_norm, 4u, (uint32_t) N, 1u, 256u, 1u, 1u, pg) &&
                       emit(direct, k_.ple_conv, 32u, 1u, 1u, 256u, 1u, 1u, pc);
            }, s.ple_ms)) return false;
        }

        if (detail) {
            if (!profile_hc_mix_detail(d_res_hc_, lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up, lw.hc_attn_inject,
                                       s.hc_norm_ms, s.hc_down_ms, s.hc_lo_red_ms, s.hc_up_ms)) return false;
        } else {
            if (!measure([&] {
                return enqueue_hc_mix(direct, d_res_hc_, lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up, lw.hc_attn_inject, N);
            }, s.hc_ms)) return false;
        }

        if (!lw.is_full_attn) {
            const int gi = gdn_idx_[L];
            QumaQuantF16Args qa{ d_mixed_, d_x_f16_, d_x_sc_, 2048u, 32u, (uint32_t) N, 0u };
            QumaDenseW4Args  qkvz{ lw.gdn_qkvz.qs_va, lw.gdn_qkvz.sc_va, d_x_f16_, d_x_sc_, d_qkvz_, 12288u, 2048u, 0u, 1u };
            QumaMatvecF16Args ba{ lw.gdn_ba, d_mixed_, d_ba_, 64u, 2048u, (uint32_t) N, 1u };
            QumaGdnConvArgs gc{ d_qkvz_, lw.gdn_conv1d, d_gdn_conv_[gi], d_conv_out_, 0ULL, 0ULL, (uint32_t) N, 0u };
            QumaGdnRecArgs  gr{ d_conv_out_, d_ba_, lw.gdn_a, lw.gdn_dt_bias, d_gdn_ssm_[gi], d_attn_tmp_,
                                0ULL, 0ULL, model_.hdr.rms_eps, (uint32_t) N, 0u, 0u };
            QumaGdnNormGatedArgs gn{ d_attn_tmp_, d_qkvz_, lw.gdn_norm, d_attn_o_, model_.hdr.rms_eps, (uint32_t) N };
            QumaQuantF16Args qo{ d_attn_o_, d_x_f16_, d_x_sc_, 4096u, 32u, (uint32_t) N, 0u };
            QumaDenseW4Args  go{ lw.gdn_out.qs_va, lw.gdn_out.sc_va, d_x_f16_, d_x_sc_, d_block_out_, 2048u, 4096u, 0u, 1u };
            if (detail) {
                if (!measure([&] { return emit(direct, k_.quant_f16_g32, 8u, (uint32_t) N, 1u, 256u, 1u, 1u, qa); }, s.gdn_quant_in_ms)) return false;
                if (!measure([&] { return emit(direct, k_.dense_w4_g32[N], 192u, 1u, 1u, 64u, 1u, 1u, qkvz); }, s.gdn_qkvz_ms)) return false;
                if (!measure([&] { return emit(direct, k_.matvec_f16_sk1[N], 64u, 1u, 1u, 64u, 1u, 1u, ba); }, s.gdn_ba_ms)) return false;
                if (!measure([&] { return emit(direct, k_.gdn_conv, 32u, 1u, 1u, 256u, 1u, 1u, gc); }, s.gdn_conv_ms)) return false;
                if (!measure([&] { return emit(direct, k_.gdn_rec_seq, 32u, 16u, 1u, 64u, 1u, 1u, gr); }, s.gdn_rec_only_ms)) return false;
                if (!measure([&] { return emit(direct, k_.gdn_norm_gated, 32u, (uint32_t) N, 1u, 128u, 1u, 1u, gn); }, s.gdn_norm_ms)) return false;
                if (!measure([&] { return emit(direct, k_.quant_f16_g32, 16u, (uint32_t) N, 1u, 256u, 1u, 1u, qo); }, s.gdn_quant_o_ms)) return false;
                if (!measure([&] { return emit(direct, k_.dense_w4_g32[N], 32u, 1u, 1u, 64u, 1u, 1u, go); }, s.gdn_out_ms)) return false;
            } else {
                if (!measure([&] {
                    return emit(direct, k_.quant_f16_g32, 8u, (uint32_t) N, 1u, 256u, 1u, 1u, qa) &&
                           emit(direct, k_.dense_w4_g32[N], 192u, 1u, 1u, 64u, 1u, 1u, qkvz) &&
                           emit(direct, k_.matvec_f16_sk1[N], 64u, 1u, 1u, 64u, 1u, 1u, ba);
                }, s.gdn_mm_ms)) return false;
                if (!measure([&] {
                    return emit(direct, k_.gdn_conv, 32u, 1u, 1u, 256u, 1u, 1u, gc) &&
                           emit(direct, k_.gdn_rec_seq, 32u, 16u, 1u, 64u, 1u, 1u, gr) &&
                           emit(direct, k_.gdn_norm_gated, 32u, (uint32_t) N, 1u, 128u, 1u, 1u, gn);
                }, s.gdn_rec_ms)) return false;
                if (!measure([&] {
                    return emit(direct, k_.quant_f16_g32, 16u, (uint32_t) N, 1u, 256u, 1u, 1u, qo) &&
                           emit(direct, k_.dense_w4_g32[N], 32u, 1u, 1u, 64u, 1u, 1u, go);
                }, s.gdn_mm_ms)) return false;
            }
        } else {
            const int ai = attn_idx_[L];
            QumaQuantF16Args qa{ d_mixed_, d_x_f16_, d_x_sc_, 2048u, 32u, (uint32_t) N, 0u };
            QumaDenseW4Args  qkv{ lw.attn_qkv.qs_va, lw.attn_qkv.sc_va, d_x_f16_, d_x_sc_, d_qkvz_, 9216u, 2048u, 0u, 1u };
            QumaQsaPrepArgs  qp{ d_qkvz_, lw.attn_q_norm, lw.attn_k_norm, d_pos_, d_kv_len_, d_attn_tmp_,
                                 d_kv_k_[ai], d_kv_v_[ai], model_.hdr.rms_eps, model_.hdr.rope_theta, (uint32_t) N, 0u };
            QumaQsaGqaArgs   gqa{ d_attn_tmp_, d_qkvz_, d_kv_k_[ai], d_kv_v_[ai], 0ULL, d_kv_len_, d_attn_o_, (uint32_t) N, 0u };
            QumaQuantF16Args qo{ d_attn_o_, d_x_f16_, d_x_sc_, 4096u, 32u, (uint32_t) N, 0u };
            QumaDenseW4Args  ao{ lw.attn_o.qs_va, lw.attn_o.sc_va, d_x_f16_, d_x_sc_, d_block_out_, 2048u, 4096u, 0u, 1u };
            if (detail) {
                if (!measure([&] { return emit(direct, k_.quant_f16_g32, 8u, (uint32_t) N, 1u, 256u, 1u, 1u, qa); }, s.qsa_quant_in_ms)) return false;
                if (!measure([&] { return emit(direct, k_.dense_w4_g32[N], 144u, 1u, 1u, 64u, 1u, 1u, qkv); }, s.qsa_qkv_ms)) return false;
                if (!measure([&] { return emit(direct, k_.qsa_prep_rope_kv, 18u, (uint32_t) N, 1u, 256u, 1u, 1u, qp); }, s.qsa_prep_ms)) return false;
                if (!measure([&] { return emit(direct, k_.qsa_gqa_gated, 4u, (uint32_t) N, 1u, 256u, 1u, 1u, gqa); }, s.qsa_gqa_ms)) return false;
                if (!measure([&] { return emit(direct, k_.quant_f16_g32, 16u, (uint32_t) N, 1u, 256u, 1u, 1u, qo); }, s.qsa_quant_o_ms)) return false;
                if (!measure([&] { return emit(direct, k_.dense_w4_g32[N], 32u, 1u, 1u, 64u, 1u, 1u, ao); }, s.qsa_out_ms)) return false;
            } else {
                if (!measure([&] {
                    return emit(direct, k_.quant_f16_g32, 8u, (uint32_t) N, 1u, 256u, 1u, 1u, qa) &&
                           emit(direct, k_.dense_w4_g32[N], 144u, 1u, 1u, 64u, 1u, 1u, qkv);
                }, s.qsa_mm_ms)) return false;
                if (!measure([&] {
                    return emit(direct, k_.qsa_prep_rope_kv, 18u, (uint32_t) N, 1u, 256u, 1u, 1u, qp) &&
                           emit(direct, k_.qsa_gqa_gated, 4u, (uint32_t) N, 1u, 256u, 1u, 1u, gqa);
                }, s.qsa_att_ms)) return false;
                if (!measure([&] {
                    return emit(direct, k_.quant_f16_g32, 16u, (uint32_t) N, 1u, 256u, 1u, 1u, qo) &&
                           emit(direct, k_.dense_w4_g32[N], 32u, 1u, 1u, 64u, 1u, 1u, ao);
                }, s.qsa_mm_ms)) return false;
            }
        }

        if (detail) {
            QumaHcPostArgs hp{ d_res_hc_, d_block_out_, d_hc_inj_, (uint32_t) N, 0u };
            if (!measure([&] { return emit(direct, k_.hc_post, 8u, (uint32_t) N, 1u, 64u, 1u, 1u, hp); }, s.hc_post_ms)) return false;
            if (!profile_hc_mix_detail(d_res_hc_, lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up, lw.hc_ffn_inject,
                                       s.hc_norm_ms, s.hc_down_ms, s.hc_lo_red_ms, s.hc_up_ms)) return false;
        } else {
            if (!measure([&] {
                QumaHcPostArgs hp{ d_res_hc_, d_block_out_, d_hc_inj_, (uint32_t) N, 0u };
                return emit(direct, k_.hc_post, 8u, (uint32_t) N, 1u, 64u, 1u, 1u, hp) &&
                       enqueue_hc_mix(direct, d_res_hc_, lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up, lw.hc_ffn_inject, N);
            }, s.hc_ms)) return false;
        }

        // Router + MoE + ShExp
        uint32_t r_sk = 1u;
        KernelHandle kh_router = k_.matvec_f16_sk1[N];
        if (cfg_.router_splitk == 8 && k_.matvec_f16_sk8[N].id) { r_sk = 8u; kh_router = k_.matvec_f16_sk8[N]; }
        else if (cfg_.router_splitk == 4 && k_.matvec_f16_sk4[N].id) { r_sk = 4u; kh_router = k_.matvec_f16_sk4[N]; }

        QumaMatvecF16Args  rmm{ lw.router, d_mixed_, d_router_l_, 256u, 2048u, (uint32_t) N, r_sk };
        QumaRouterTopKArgs rtk{ d_router_l_, d_ue_, d_uo_, d_uc_, d_pt_, d_pw_, d_tpid_, d_n_uniq_, (uint32_t) N, r_sk };
        if (detail) {
            if (!measure([&] { return emit(direct, kh_router, 256u, r_sk, 1u, 64u, 1u, 1u, rmm); }, s.router_f16_ms)) return false;
            if (!measure([&] { return emit(direct, k_.router_topk_dedup, 1u, 1u, 1u, 256u, 1u, 1u, rtk); }, s.router_topk_ms)) return false;
            if (!measure([&] {
                if (lw.moe_gu.dtype == QUMA_W4A16_G64_SOA) {
                    QumaQuantF16Args qg{ d_mixed_, d_x_f16_, d_x_sc_, 2048u, 64u, (uint32_t) N, 0u };
                    return emit(direct, k_.quant_f16_g64, 8u, (uint32_t) N, 1u, 256u, 1u, 1u, qg);
                }
                const float gu_vp = (model_.hdr.moe_mode == QUMA_MOE_PER_LAYER_MIX)
                    ? ((lw.moe_gu.dtype == QUMA_BASE5_F16_G256_SOA) ? 1.042f : (lw.moe_gu.dtype == QUMA_4A_EXACT_F16_SOA ? 1.063f : 1.065f))
                    : model_.hdr.moe_gu_vp_scale;
                QumaFwhtQuantArgs fq{ d_mixed_, d_signs_in_, d_x_f16_, d_x_sc_, gu_vp, 2048u, (uint32_t) N, 0u };
                return emit(direct, k_.fwht256_quant, 8u, (uint32_t) N, 1u, 256u, 1u, 1u, fq);
            }, s.moe_quant_gu_ms)) return false;
        } else {
            if (!measure([&] {
                bool ok = emit(direct, kh_router, 256u, r_sk, 1u, 64u, 1u, 1u, rmm) &&
                          emit(direct, k_.router_topk_dedup, 1u, 1u, 1u, 256u, 1u, 1u, rtk);
                if (!ok) return false;
                if (lw.moe_gu.dtype == QUMA_W4A16_G64_SOA) {
                    QumaQuantF16Args qg{ d_mixed_, d_x_f16_, d_x_sc_, 2048u, 64u, (uint32_t) N, 0u };
                    return emit(direct, k_.quant_f16_g64, 8u, (uint32_t) N, 1u, 256u, 1u, 1u, qg);
                }
                const float gu_vp = (model_.hdr.moe_mode == QUMA_MOE_PER_LAYER_MIX)
                    ? ((lw.moe_gu.dtype == QUMA_BASE5_F16_G256_SOA) ? 1.042f : (lw.moe_gu.dtype == QUMA_4A_EXACT_F16_SOA ? 1.063f : 1.065f))
                    : model_.hdr.moe_gu_vp_scale;
                QumaFwhtQuantArgs fq{ d_mixed_, d_signs_in_, d_x_f16_, d_x_sc_, gu_vp, 2048u, (uint32_t) N, 0u };
                return emit(direct, k_.fwht256_quant, 8u, (uint32_t) N, 1u, 256u, 1u, 1u, fq);
            }, s.router_ms)) return false;
        }

        if (!measure([&] {
            KernelHandle kh_gu = k_.moe_gu_w4g64;
            if (lw.moe_gu.dtype == QUMA_4A_BITMASK_F16_SOA)      kh_gu = k_.moe_gu_4abm;
            else if (lw.moe_gu.dtype == QUMA_4A_EXACT_F16_SOA)   kh_gu = k_.moe_gu_4a_exact;
            else if (lw.moe_gu.dtype == QUMA_BASE5_F16_G256_SOA) kh_gu = k_.moe_gu_base5;
            QumaMoeMatmulArgs mgu{ lw.moe_gu.base_va, d_n_uniq_, d_ue_, d_uo_, d_uc_, d_pt_, 0ULL,
                                   d_x_f16_, d_x_sc_, d_hmid_, lw.moe_gu.qs_bytes, lw.moe_gu.stride_bytes, 1024u, 2048u };
            return emit(direct, kh_gu, 8u, (uint32_t)(N * 8), 1u, 128u, 1u, 1u, mgu);
        }, s.moe_gu_ms)) return false;

        if (!measure([&] {
            if (lw.moe_dn.dtype == QUMA_W4A16_G64_SOA) {
                QumaQuantF16Args qd{ d_hmid_, d_x_f16_, d_x_sc_, 512u, 64u, (uint32_t)(N * 8), 0u };
                return emit(direct, k_.quant_f16_g64, 2u, (uint32_t)(N * 8), 1u, 256u, 1u, 1u, qd);
            }
            const float dn_vp = (model_.hdr.moe_mode == QUMA_MOE_PER_LAYER_MIX)
                ? ((lw.moe_dn.dtype == QUMA_BASE5_F16_G256_SOA) ? 1.042f : (lw.moe_dn.dtype == QUMA_4A_EXACT_F16_SOA ? 1.063f : 1.065f))
                : model_.hdr.moe_dn_vp_scale;
            QumaFwhtQuantArgs fd{ d_hmid_, d_signs_mid_, d_x_f16_, d_x_sc_, dn_vp, 512u, (uint32_t)(N * 8), 0u };
            return emit(direct, k_.fwht256_quant, 2u, (uint32_t)(N * 8), 1u, 256u, 1u, 1u, fd);
        }, detail ? s.moe_quant_dn_ms : s.moe_mid_ms)) return false;

        KernelHandle kh_dn = k_.moe_dn_w4g64;
        if (lw.moe_dn.dtype == QUMA_4A_BITMASK_F16_SOA)      kh_dn = k_.moe_dn_4abm;
        else if (lw.moe_dn.dtype == QUMA_4A_EXACT_F16_SOA)   kh_dn = k_.moe_dn_4a_exact;
        else if (lw.moe_dn.dtype == QUMA_BASE5_F16_G256_SOA) kh_dn = k_.moe_dn_base5;
        QumaMoeMatmulArgs mdn{ lw.moe_dn.base_va, d_n_uniq_, d_ue_, d_uo_, d_uc_, d_pt_, d_pw_,
                               d_x_f16_, d_x_sc_, d_moe_pairs_, lw.moe_dn.qs_bytes, lw.moe_dn.stride_bytes, 2048u, 512u };
        QumaMoeReduceDetArgs mred{ d_moe_pairs_, d_tpid_, d_block_out_, (uint32_t) N, 0u };
        if (detail) {
            if (!measure([&] { return emit(direct, kh_dn, 16u, (uint32_t)(N * 8), 1u, 128u, 1u, 1u, mdn); }, s.moe_dn_only_ms)) return false;
            if (!measure([&] { return emit(direct, k_.moe_reduce_det, 8u, (uint32_t) N, 1u, 64u, 1u, 1u, mred); }, s.moe_reduce_ms)) return false;
        } else {
            if (!measure([&] {
                return emit(direct, kh_dn, 16u, (uint32_t)(N * 8), 1u, 128u, 1u, 1u, mdn) &&
                       emit(direct, k_.moe_reduce_det, 8u, (uint32_t) N, 1u, 64u, 1u, 1u, mred);
            }, s.moe_dn_ms)) return false;
        }

        QumaQuantF16Args qsh{ d_mixed_, d_x_f16_, d_x_sc_, 2048u, 32u, (uint32_t) N, 0u };
        QumaDenseSplitKArgs shgu{ lw.shexp_gu.qs_va, lw.shexp_gu.sc_va, d_x_f16_, d_x_sc_, d_splitk_buf_, 1024u, 2048u, 4u, (uint32_t) N };
        QumaShexpReduceArgs shrd{ d_splitk_buf_, d_x_f16_, d_x_sc_, 4u, (uint32_t) N };
        QumaDenseW4Args shdn{ lw.shexp_dn.qs_va, lw.shexp_dn.sc_va, d_x_f16_, d_x_sc_, d_shexp_o_, 2048u, 512u, 0u, 0u };
        QumaShexpGateHcPostArgs shpost{ d_mixed_, lw.shexp_gate, d_shexp_o_, d_block_out_, d_hc_inj_, d_res_hc_, (uint32_t) N, 0u };
        if (detail) {
            if (!measure([&] { return emit(direct, k_.quant_f16_g32, 8u, (uint32_t) N, 1u, 256u, 1u, 1u, qsh); }, s.shexp_quant_ms)) return false;
            if (!measure([&] { return emit(direct, k_.dense_w4_sk4[N], 1024u / sk_bx, 4u, 1u, sk_bx, 1u, 1u, shgu); }, s.shexp_gu_ms)) return false;
            if (!measure([&] { return emit(direct, k_.shexp_reduce_sk4, 2u, (uint32_t) N, 1u, 256u, 1u, 1u, shrd); }, s.shexp_red_ms)) return false;
            if (!measure([&] { return emit(direct, k_.dense_w4_g32[N], 32u, 1u, 1u, 64u, 1u, 1u, shdn); }, s.shexp_dn_ms)) return false;
            if (!measure([&] { return emit(direct, k_.shexp_gate_hc_post, 1u, (uint32_t) N, 1u, 256u, 1u, 1u, shpost); }, s.shexp_gate_ms)) return false;
        } else {
            if (!measure([&] {
                return emit(direct, k_.quant_f16_g32, 8u, (uint32_t) N, 1u, 256u, 1u, 1u, qsh) &&
                       emit(direct, k_.dense_w4_sk4[N], 1024u / sk_bx, 4u, 1u, sk_bx, 1u, 1u, shgu) &&
                       emit(direct, k_.shexp_reduce_sk4, 2u, (uint32_t) N, 1u, 256u, 1u, 1u, shrd) &&
                       emit(direct, k_.dense_w4_g32[N], 32u, 1u, 1u, 64u, 1u, 1u, shdn) &&
                       emit(direct, k_.shexp_gate_hc_post, 1u, (uint32_t) N, 1u, 256u, 1u, 1u, shpost);
            }, s.shexp_ms)) return false;
        }
    }

    const uint32_t V = model_.hdr.vocab_size;
    QumaQuantF16Args ql{ d_mixed_, d_x_f16_, d_x_sc_, 2048u, 32u, (uint32_t) N, 0u };
    QumaDenseW4Args  lm{ model_.lm_head.qs_va, model_.lm_head.sc_va, d_x_f16_, d_x_sc_, d_logits_, V, 2048u, 0u, 1u };
    QumaArgmaxArgs   am{ d_logits_, d_top1_, d_top1_v_, V, (uint32_t) N };
    if (detail) {
        double h_n = 0.0, h_d = 0.0, h_r = 0.0, h_u = 0.0;
        if (!profile_hc_mix_detail(d_res_hc_, model_.head_hc_norm, model_.head_hc_down, model_.head_hc_up, 0ULL,
                                   h_n, h_d, h_r, h_u)) return false;
        s.head_hc_ms = h_n + h_d + h_r + h_u;
        if (!measure([&] { return emit(direct, k_.quant_f16_g32, 8u, (uint32_t) N, 1u, 256u, 1u, 1u, ql); }, s.head_quant_ms)) return false;
        if (!measure([&] { return emit(direct, k_.dense_w4_g32[N], V / 64u, 1u, 1u, 64u, 1u, 1u, lm); }, s.lm_head_ms)) return false;
        if (!measure([&] { return emit(direct, k_.argmax_vocab, (uint32_t) N, 1u, 1u, 256u, 1u, 1u, am); }, s.argmax_ms)) return false;

        // Roll fine-grained timings up into the exact 12 coarse buckets for apples-to-apples comparison
        s.hc_ms      = s.hc_init_ms + s.hc_norm_ms + s.hc_down_ms + s.hc_lo_red_ms + s.hc_up_ms + s.hc_post_ms;
        s.gdn_mm_ms  = s.gdn_quant_in_ms + s.gdn_qkvz_ms + s.gdn_ba_ms + s.gdn_quant_o_ms + s.gdn_out_ms;
        s.gdn_rec_ms = s.gdn_conv_ms + s.gdn_rec_only_ms + s.gdn_norm_ms;
        s.qsa_mm_ms  = s.qsa_quant_in_ms + s.qsa_qkv_ms + s.qsa_quant_o_ms + s.qsa_out_ms;
        s.qsa_att_ms = s.qsa_prep_ms + s.qsa_gqa_ms;
        s.router_ms  = s.router_f16_ms + s.router_topk_ms + s.moe_quant_gu_ms;
        s.moe_mid_ms = s.moe_quant_dn_ms;
        s.moe_dn_ms  = s.moe_dn_only_ms + s.moe_reduce_ms;
        s.shexp_ms   = s.shexp_quant_ms + s.shexp_gu_ms + s.shexp_red_ms + s.shexp_dn_ms + s.shexp_gate_ms;
        s.head_ms    = s.head_hc_ms + s.head_quant_ms + s.lm_head_ms + s.argmax_ms;
        s.quant_g32_ms = s.gdn_quant_in_ms + s.gdn_quant_o_ms + s.qsa_quant_in_ms + s.qsa_quant_o_ms +
                         s.shexp_quant_ms + s.head_quant_ms;
        s.quant_g64_ms = s.moe_quant_gu_ms + s.moe_quant_dn_ms;
    } else {
        if (!measure([&] {
            return enqueue_hc_mix(direct, d_res_hc_, model_.head_hc_norm, model_.head_hc_down, model_.head_hc_up, 0ULL, N) &&
                   emit(direct, k_.quant_f16_g32, 8u, (uint32_t) N, 1u, 256u, 1u, 1u, ql) &&
                   emit(direct, k_.dense_w4_g32[N], V / 64u, 1u, 1u, 64u, 1u, 1u, lm) &&
                   emit(direct, k_.argmax_vocab, (uint32_t) N, 1u, 1u, 256u, 1u, 1u, am);
        }, s.head_ms)) return false;
    }

    s.total_ms = s.ple_ms + s.hc_ms + s.gdn_mm_ms + s.gdn_rec_ms + s.qsa_mm_ms + s.qsa_att_ms +
                 s.router_ms + s.moe_gu_ms + s.moe_mid_ms + s.moe_dn_ms + s.shexp_ms + s.head_ms;
    return true;
}

// ============================================================================
// Verification Gates: 2x Greedy Determinism + BATCH vs SEQ + MTP vs Batch=1
// ============================================================================
bool QumaEngine::verify_determinism(const std::vector<int32_t> & prompt,
                                    int n_gen,
                                    int & out_first_diff,
                                    float & out_batch_seq_max_diff) {
    out_first_diff = -1;
    out_batch_seq_max_diff = 0.0f;
    if (!initialized_ || prompt.empty()) return false;

    const int saved_mtp = cfg_.mtp_max_depth;
    const int saved_df2 = cfg_.dflash_len;
    cfg_.mtp_max_depth = 0;
    cfg_.dflash_len    = 0;

    // 1. Two independent greedy runs from clean reset_state() -> must match token-for-token!
    std::vector<int32_t> r1, r2;
    if (!generate(prompt, n_gen, 0.0f, 42, r1) || !generate(prompt, n_gen, 0.0f, 42, r2)) {
        cfg_.mtp_max_depth = saved_mtp;
        cfg_.dflash_len    = saved_df2;
        return false;
    }
    const size_t min_len = std::min(r1.size(), r2.size());
    for (size_t i = 0; i < min_len; ++i) {
        if (r1[i] != r2[i]) { out_first_diff = (int) i; break; }
    }
    if (out_first_diff == -1 && r1.size() != r2.size()) out_first_diff = (int) min_len;

    // 2. BATCH (chunk<=8) prefill vs SEQ (N=1 token-by-token) prefill final-token logits parity
    std::vector<float> log_batch(model_.hdr.vocab_size), log_seq(model_.hdr.vocab_size);
    int32_t t_batch = 0, t_seq = 0;
    if (!prefill(prompt, t_batch, &log_batch)) { cfg_.mtp_max_depth = saved_mtp; cfg_.dflash_len = saved_df2; return false; }
    if (!reset_state()) { cfg_.mtp_max_depth = saved_mtp; cfg_.dflash_len = saved_df2; return false; }
    for (size_t i = 0; i < prompt.size(); ++i) {
        const bool last = (i + 1 == prompt.size());
        if (!forward_step(&prompt[i], 1, last, last ? &t_seq : nullptr,
                          last ? log_seq.data() : nullptr, nullptr, false)) {
            cfg_.mtp_max_depth = saved_mtp;
            cfg_.dflash_len    = saved_df2;
            return false;
        }
    }
    float mx = 0.0f;
    for (size_t i = 0; i < log_batch.size(); ++i) {
        const float d = std::fabs(log_batch[i] - log_seq[i]);
        if (d > mx) mx = d;
    }
    out_batch_seq_max_diff = mx;
    cfg_.mtp_max_depth = saved_mtp;
    cfg_.dflash_len    = saved_df2;
    return (out_first_diff == -1) && (t_batch == t_seq) && (out_batch_seq_max_diff <= 1e-4f);
}

bool QumaEngine::verify_speculative_parity(const std::vector<int32_t> & prompt,
                                           int n_gen,
                                           int mtp_depth,
                                           int & out_first_diff,
                                           QumaGenStats * out_b1_stats,
                                           QumaGenStats * out_spec_stats) {
    out_first_diff = -1;
    const bool test_dflash = (df2_.loaded() && cfg_.dflash_len > 0);
    if (!initialized_ || prompt.empty() || (!test_dflash && !model_.mtp.present)) return false;

    const int saved_mtp = cfg_.mtp_max_depth;
    const int saved_df2 = cfg_.dflash_len;
    std::vector<int32_t> ref_b1, got_spec;

    cfg_.mtp_max_depth = 0;
    cfg_.dflash_len    = 0;
    if (!generate(prompt, n_gen, 0.0f, 0, ref_b1, out_b1_stats)) {
        cfg_.mtp_max_depth = saved_mtp;
        cfg_.dflash_len    = saved_df2;
        return false;
    }

    if (test_dflash) {
        cfg_.mtp_max_depth = 0;
        cfg_.dflash_len    = std::clamp(saved_df2, 1, 7);
    } else {
        cfg_.dflash_len    = 0;
        cfg_.mtp_max_depth = std::clamp(mtp_depth, 1, MAX_MTP_DEPTH);
    }
    if (!generate(prompt, n_gen, 0.0f, 0, got_spec, out_spec_stats)) {
        cfg_.mtp_max_depth = saved_mtp;
        cfg_.dflash_len    = saved_df2;
        return false;
    }
    cfg_.mtp_max_depth = saved_mtp;
    cfg_.dflash_len    = saved_df2;

    const size_t n = std::min(ref_b1.size(), got_spec.size());
    for (size_t i = 0; i < n; ++i) {
        if (ref_b1[i] != got_spec[i]) { out_first_diff = (int) i; break; }
    }
    if (out_first_diff == -1 && ref_b1.size() != got_spec.size()) out_first_diff = (int) n;
    return (out_first_diff == -1);
}

// ============================================================================
// Exact Teacher-Forced Perplexity & Full-Vocab Logit Dumper (.qlog)
// ============================================================================
static inline uint16_t f32_to_f16_ieee(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp  = (x >> 23) & 0xFFu;
    const uint32_t man  = x & 0x7FFFFFu;
    if (exp == 255u) return (uint16_t)(sign | 0x7C00u | (man ? 0x0200u : 0u));
    const int32_t ne = (int32_t) exp - 127 + 15;
    if (ne >= 31) return (uint16_t)(sign | 0x7C00u);
    if (ne <= 0) {
        if (ne < -10) return (uint16_t) sign;
        const uint32_t m = (man | 0x800000u) >> (1 - ne);
        return (uint16_t)(sign | ((m + 0x1000u) >> 13));
    }
    return (uint16_t)(sign | (((uint32_t) ne << 10) + ((man + 0x1000u) >> 13)));
}

bool QumaEngine::eval_ppl(const std::vector<int32_t> & tokens,
                          QumaPplStats & out_stats,
                          const char * dump_logits_path,
                          bool dump_fp16) {
    out_stats = {};
    if (!initialized_ || tokens.size() < 2 || (int) tokens.size() >= cfg_.max_ctx) return false;
    if (!reset_state()) return false;

    const uint32_t V        = model_.hdr.vocab_size;
    const uint32_t n_scored = (uint32_t)(tokens.size() - 1);
    out_stats.n_tokens      = (int) tokens.size();
    out_stats.n_scored      = (int) n_scored;

    struct QlogHdr {
        char     magic[8];
        uint32_t n_scored;
        uint32_t vocab_size;
        uint32_t dtype;     // 1 = FP16, 0 = FP32
        uint32_t reserved0;
        double   mean_nll;
    };
    static_assert(sizeof(QlogHdr) == 32, "QlogHdr must be 32 bytes");

    FILE * dfp = nullptr;
    if (dump_logits_path && dump_logits_path[0]) {
        dfp = std::fopen(dump_logits_path, "wb");
        if (!dfp) {
            std::fprintf(stderr, "[QumaEngine] Failed to open --dump-logits file: %s\n", dump_logits_path);
            return false;
        }
        QlogHdr hdr{};
        std::memcpy(hdr.magic, "QMLG0001", 8);
        hdr.n_scored   = n_scored;
        hdr.vocab_size = V;
        hdr.dtype      = dump_fp16 ? 1u : 0u;
        if (std::fwrite(&hdr, sizeof(hdr), 1, dfp) != 1 ||
            std::fwrite(tokens.data() + 1, sizeof(int32_t), n_scored, dfp) != n_scored) {
            std::fclose(dfp);
            return false;
        }
    }

    std::vector<float>    chunk_logits((size_t) MAX_VERIFY_N * V);
    std::vector<uint16_t> row_f16(dump_fp16 && dfp ? V : 0);

    const auto t0 = std::chrono::steady_clock::now();
    uint32_t off = 0;
    while (off < n_scored) {
        const int n = (int) std::min<uint32_t>(MAX_VERIFY_N, n_scored - off);

        const auto tio0 = std::chrono::steady_clock::now();
        for (int t = 0; t < n; ++t) {
            h_pos_[t] = kv_len_ + t;
            model_.read_tok_embd(tokens[off + (uint32_t) t], h_embd_.data() + (size_t) t * 2048);
        }
        ple_.read_batch_ple(model_.hdr, tokens.data() + off, n, last_tok_[0], last_tok_[1], h_ple_.data(), nullptr);
        for (int t = 0; t < n; ++t) {
            last_tok_[0] = last_tok_[1];
            last_tok_[1] = tokens[off + (uint32_t) t];
        }
        out_stats.ple_io_ms += elapsed_ms(tio0);

        const int32_t cur_kv = kv_len_;
        if (!backend_->copy_h2d_async(d_embd_,    h_embd_.data(), (size_t) n * 2048 * sizeof(float)) ||
            !backend_->copy_h2d_async(d_ple_emb_, h_ple_.data(),  (size_t) n * 2048 * sizeof(float)) ||
            !backend_->copy_h2d_async(d_pos_,     h_pos_.data(),  (size_t) n * sizeof(int32_t)) ||
            !backend_->copy_h2d_async(d_kv_len_,  &cur_kv,        sizeof(int32_t))) {
            if (dfp) std::fclose(dfp);
            return false;
        }

        if (cfg_.use_graph) {
            if (!seq_graphs_[n].valid() && !build_step_graph(n, false)) {
                if (dfp) std::fclose(dfp);
                return false;
            }
            if (!backend_->graph_submit_sync(seq_graphs_[n])) {
                if (dfp) std::fclose(dfp);
                return false;
            }
        } else {
            if (!enqueue_40L_body(GraphHandle{}, n, true, false, false) || !backend_->sync()) {
                if (dfp) std::fclose(dfp);
                return false;
            }
        }
        kv_len_ += n;

        if (!backend_->copy_d2h(chunk_logits.data(), d_logits_, (size_t) n * V * sizeof(float))) {
            if (dfp) std::fclose(dfp);
            return false;
        }

        for (int t = 0; t < n; ++t) {
            const float * row = chunk_logits.data() + (size_t) t * V;
            const int32_t tgt = tokens[off + (uint32_t) t + 1u];
            float mx = row[0];
            int32_t best = 0;
            for (uint32_t j = 1; j < V; ++j) {
                if (row[j] > mx) { mx = row[j]; best = (int32_t) j; }
            }
            double sum_exp = 0.0;
            for (uint32_t j = 0; j < V; ++j) {
                sum_exp += std::exp((double) row[j] - (double) mx);
            }
            const double lse = (double) mx + std::log(sum_exp);
            const double tgt_l = (tgt >= 0 && (uint32_t) tgt < V) ? (double) row[(uint32_t) tgt] : (double) mx;
            out_stats.total_nll += (lse - tgt_l);
            if (best == tgt) ++out_stats.top1_hits;

            if (dfp) {
                if (dump_fp16) {
                    for (uint32_t j = 0; j < V; ++j) row_f16[j] = f32_to_f16_ieee(row[j]);
                    if (std::fwrite(row_f16.data(), sizeof(uint16_t), V, dfp) != V) {
                        std::fclose(dfp);
                        return false;
                    }
                } else {
                    if (std::fwrite(row, sizeof(float), V, dfp) != V) {
                        std::fclose(dfp);
                        return false;
                    }
                }
            }
        }
        off += (uint32_t) n;
    }

    out_stats.eval_ms  = elapsed_ms(t0);
    out_stats.mean_nll = out_stats.total_nll / (double) n_scored;
    out_stats.ppl      = std::exp(out_stats.mean_nll);

    if (dfp) {
        QlogHdr hdr{};
        std::memcpy(hdr.magic, "QMLG0001", 8);
        hdr.n_scored   = n_scored;
        hdr.vocab_size = V;
        hdr.dtype      = dump_fp16 ? 1u : 0u;
        hdr.mean_nll   = out_stats.mean_nll;
        std::fseek(dfp, 0, SEEK_SET);
        const bool ok_w = (std::fwrite(&hdr, sizeof(hdr), 1, dfp) == 1);
        std::fclose(dfp);
        if (!ok_w) return false;
    }
    return true;
}

} // namespace quma
