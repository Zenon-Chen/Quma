// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-5800H — Backend-Agnostic Qwen4-35B-A3B + Fast-MTP (blk.40) Inference Engine
#include "quma_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <thread>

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
    if (decode1_df2_graph_.valid()) {
        backend_->graph_destroy(decode1_df2_graph_);
        decode1_df2_graph_ = {};
    }
}

void QumaEngine::destroy_prefill_graph() {
    if (backend_ && prefill_chunk_graph_.valid()) {
        backend_->graph_destroy(prefill_chunk_graph_);
    }
    prefill_chunk_graph_     = {};
    prefill_chunk_graph_df2_ = false;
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
    destroy_prefill_graph();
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
    destroy_prefill_graph();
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
    for (int i = 0; i < 5; ++i) {
        d_df2_kv_k_[i] = 0; d_df2_kv_v_[i] = 0;
        d_df2_draft_k_[i] = 0; d_df2_draft_v_[i] = 0;
    }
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

    // Alg-6: Fixed 2048-slot circular DFlash2 KV ring [5, 2, 2048, 2, 128] F16 (10.0 MiB, saves 10 MiB @ 4K / 70 MiB @ 16K!)
    const uint64_t kv_one = align_up((uint64_t) DF2_RING_SLOTS * 2ULL * 128ULL * sizeof(uint16_t), QUMA_ALIGN);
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

    // Allocate DFlash2 dedicated scratch arena (~2.5 MiB + 40 KiB Alg-6 transient draft KV!)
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
        for (int L = 0; L < 5; ++L) {
            sub(d_df2_draft_k_[L], (uint64_t) MAX_VERIFY_N * 2ULL * 128ULL * sizeof(uint16_t));
            sub(d_df2_draft_v_[L], (uint64_t) MAX_VERIFY_N * 2ULL * 128ULL * sizeof(uint16_t));
        }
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

    // Invalidate any pre-existing target & prefill graphs so they rebuild WITH tap_copy / DF2 inject!
    destroy_prefill_graph();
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
        std::snprintf(sym, sizeof(sym), QUMA_K_LM4_G32_FMT, n);
        k_.lm4_g32[n] = backend_->get_kernel(sym);
        if (model_.lm_head.dtype == QUMA_LM4_I8_G32_SOA && !k_.lm4_g32[n].id) {
            std::fprintf(stderr, "[QumaEngine] Missing required Alg-3 LM4_i8 kernel symbol: %s\n", sym);
            ok = false;
        }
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
    ok &= req(k_.gdn_ba_fused,     QUMA_K_GDN_BA_FUSED);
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

    // Optional/mode-dependent MoE + FWHT kernels (incl. Alg-1 VQ4D-S8 & VQ4D-S10!)
    k_.fwht256_quant   = backend_->get_kernel(QUMA_K_FWHT256_QUANT);
    k_.moe_gu_w4g64    = backend_->get_kernel(QUMA_K_MOE_GU_W4G64);
    k_.moe_dn_w4g64    = backend_->get_kernel(QUMA_K_MOE_DN_W4G64);
    k_.moe_gu_4abm     = backend_->get_kernel(QUMA_K_MOE_GU_4ABM);
    k_.moe_dn_4abm     = backend_->get_kernel(QUMA_K_MOE_DN_4ABM);
    k_.moe_gu_4a_exact = backend_->get_kernel(QUMA_K_MOE_GU_4A_EXACT);
    k_.moe_dn_4a_exact = backend_->get_kernel(QUMA_K_MOE_DN_4A_EXACT);
    k_.moe_gu_base5    = backend_->get_kernel(QUMA_K_MOE_GU_BASE5);
    k_.moe_dn_base5    = backend_->get_kernel(QUMA_K_MOE_DN_BASE5);
    k_.moe_gu_vq4d_s8  = backend_->get_kernel(QUMA_K_MOE_GU_VQ4D_S8);
    k_.moe_dn_vq4d_s8  = backend_->get_kernel(QUMA_K_MOE_DN_VQ4D_S8);
    k_.moe_gu_vq4d_s10 = backend_->get_kernel(QUMA_K_MOE_GU_VQ4D_S10);
    k_.moe_dn_vq4d_s10 = backend_->get_kernel(QUMA_K_MOE_DN_VQ4D_S10);

    auto check_moe_dtype = [&](uint32_t dt, bool is_dn) -> bool {
        switch (dt) {
            case QUMA_W4A16_G64_SOA:      return (is_dn ? k_.moe_dn_w4g64.id    : k_.moe_gu_w4g64.id) != 0;
            case QUMA_BASE5_F16_G256_SOA: return k_.fwht256_quant.id != 0 && (is_dn ? k_.moe_dn_base5.id    : k_.moe_gu_base5.id) != 0;
            case QUMA_4A_BITMASK_F16_SOA: return k_.fwht256_quant.id != 0 && (is_dn ? k_.moe_dn_4abm.id     : k_.moe_gu_4abm.id) != 0;
            case QUMA_4A_EXACT_F16_SOA:   return k_.fwht256_quant.id != 0 && (is_dn ? k_.moe_dn_4a_exact.id : k_.moe_gu_4a_exact.id) != 0;
            case QUMA_VQ4D_S8_F16_SOA:    return k_.fwht256_quant.id != 0 && (is_dn ? k_.moe_dn_vq4d_s8.id  : k_.moe_gu_vq4d_s8.id) != 0;
            case QUMA_VQ4D_S10_F16_SOA:   return k_.fwht256_quant.id != 0 && (is_dn ? k_.moe_dn_vq4d_s10.id : k_.moe_gu_vq4d_s10.id) != 0;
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

    // Optional Alg-5 N<=64 Batch Prefill Suite (cleanly falls back to chunk=8 if absent!)
    k_.dense_w4_g32_pf      = backend_->get_kernel(QUMA_K_DENSE_W4_G32_PREFILL);
    k_.dense_w8_g32_pf      = backend_->get_kernel(QUMA_K_DENSE_W8_G32_PREFILL);
    k_.matvec_f16_pf        = backend_->get_kernel(QUMA_K_MATVEC_F16_PREFILL);
    k_.hc_up_pre_pf         = backend_->get_kernel(QUMA_K_HC_UP_PRE_PREFILL);
    k_.router_topk_dedup_pf = backend_->get_kernel(QUMA_K_ROUTER_TOPK_DEDUP_PREFILL);
    k_.qsa_fa2_pf           = backend_->get_kernel(QUMA_K_QSA_FA2_PREFILL);
    k_.moe_gu_w4g64_pf      = backend_->get_kernel(QUMA_K_MOE_GU_W4G64_PREFILL);
    k_.moe_dn_w4g64_pf      = backend_->get_kernel(QUMA_K_MOE_DN_W4G64_PREFILL);
    k_.moe_gu_4abm_pf       = backend_->get_kernel(QUMA_K_MOE_GU_4ABM_PREFILL);
    k_.moe_dn_4abm_pf       = backend_->get_kernel(QUMA_K_MOE_DN_4ABM_PREFILL);
    k_.moe_gu_4a_exact_pf   = backend_->get_kernel(QUMA_K_MOE_GU_4A_EXACT_PREFILL);
    k_.moe_dn_4a_exact_pf   = backend_->get_kernel(QUMA_K_MOE_DN_4A_EXACT_PREFILL);
    k_.moe_gu_base5_pf      = backend_->get_kernel(QUMA_K_MOE_GU_BASE5_PREFILL);
    k_.moe_dn_base5_pf      = backend_->get_kernel(QUMA_K_MOE_DN_BASE5_PREFILL);
    k_.moe_gu_vq4d_s8_pf    = backend_->get_kernel(QUMA_K_MOE_GU_VQ4D_S8_PREFILL);
    k_.moe_dn_vq4d_s8_pf    = backend_->get_kernel(QUMA_K_MOE_DN_VQ4D_S8_PREFILL);
    k_.moe_gu_vq4d_s10_pf   = backend_->get_kernel(QUMA_K_MOE_GU_VQ4D_S10_PREFILL);
    k_.moe_dn_vq4d_s10_pf   = backend_->get_kernel(QUMA_K_MOE_DN_VQ4D_S10_PREFILL);

    has_prefill_kernels_ = (k_.dense_w4_g32_pf.id != 0 && k_.matvec_f16_pf.id != 0 &&
                            k_.hc_up_pre_pf.id != 0 && k_.router_topk_dedup_pf.id != 0 &&
                            k_.qsa_fa2_pf.id != 0);
    for (int L = 0; L < N_LAYERS && has_prefill_kernels_; ++L) {
        if (model_.layers[L].moe_gu.base_va && !moe_gu_kernel(model_.layers[L].moe_gu.dtype, true).id) {
            has_prefill_kernels_ = false;
        }
        if (model_.layers[L].moe_dn.base_va && !moe_dn_kernel(model_.layers[L].moe_dn.dtype, true).id) {
            has_prefill_kernels_ = false;
        }
    }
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

    // Alg-5: Zero-extra-VRAM N<=64 Prefill scratch aliasing inside the 15.06 MiB idle GDN tree-save region!
    //   d_gdn_qkv_save_all_ (7.50 MiB) + d_gdn_conv_save_all_ (7.50 MiB) + d_gdn_ba_save_all_ (60 KiB) = 15.06 MiB.
    //   Peak N=64 liveness = 7.58 MiB base + 7.02 MiB max overlay = 14.60 MiB <= 15.06 MiB (+0.0 MiB net VRAM!).
    //   Strictly disjoint from d_gdn_ab_all30_, d_res_hc_, d_logits_, d_top1_, and d_mtp_*!
    pf_pool_base_  = d_gdn_qkv_save_all_;
    pf_pool_bytes_ = (d_gdn_ab_all30_ > d_gdn_qkv_save_all_) ? (d_gdn_ab_all30_ - d_gdn_qkv_save_all_) : 0ULL;
    {
        uint64_t cur = pf_pool_base_;
        auto psub = [&](uint64_t & dst, uint64_t bytes) {
            dst = cur;
            cur += align_up(bytes, QUMA_ALIGN);
        };
        constexpr uint64_t PFN = MAX_PREFILL_N;
        // Persistent across all 40 layers of a Prefill chunk (~7.58 MiB)
        psub(pf_res_hc_,      PFN * 8192ULL  * 4);
        psub(pf_ple_emb_,     PFN * 2048ULL  * 4);
        psub(pf_tap_feats_,   PFN * 10240ULL * 4);
        psub(pf_pos_,         PFN * 4ULL);
        psub(pf_hc_inj_part_, PFN * 16ULL    * 4);
        psub(pf_hc_inj_,      PFN * 4ULL     * 4);
        psub(pf_splitk_buf_,  PFN * 1024ULL  * 4);
        psub(pf_x_f16_,       PFN * 10240ULL * 2);
        psub(pf_x_sc_,        PFN * 320ULL   * 4);
        psub(pf_mixed_,       PFN * 2048ULL  * 4);
        psub(pf_block_out_,   PFN * 2048ULL  * 4);

        const uint64_t ov_base = cur;
        uint64_t peak_end = ov_base;
        auto finish_ov = [&]() {
            if (cur > peak_end) peak_end = cur;
            cur = ov_base;
        };

        // Overlay 0 (Init before L0): 0.50 MiB
        psub(pf_embd_, PFN * 2048ULL * 4);
        finish_ov();

        // Overlay 1 (HC Mix): 2.00 MiB
        psub(pf_xn_, PFN * 8192ULL * 4);
        finish_ov();

        // Overlay 2 (L1 PLE): 6.50 MiB
        psub(pf_ple_key_,   PFN * 8192ULL * 4);
        psub(pf_ple_val_,   PFN * 2048ULL * 4);
        psub(pf_ple_gated_, PFN * 8192ULL * 4);
        psub(pf_ple_cin_,   PFN * 8192ULL * 4);
        finish_ov();

        // Overlay 3 (GDN / QSA): 7.02 MiB (Peak!)
        psub(pf_qkvz_,     PFN * 12288ULL * 4);
        psub(pf_ba_,       PFN * 64ULL    * 4);
        psub(pf_conv_out_, PFN * 8192ULL  * 4);
        psub(pf_attn_tmp_, PFN * 4096ULL  * 4);
        psub(pf_attn_o_,   PFN * 4096ULL  * 4);
        finish_ov();

        // Overlay 4 (MoE / ShExp): 5.57 MiB
        psub(pf_router_l_,  PFN * 256ULL * 4);
        psub(pf_shexp_o_,   PFN * 2048ULL * 4);
        psub(pf_hmid_,      PFN * 8ULL * 512ULL * 4);
        psub(pf_moe_pairs_, PFN * 8ULL * 2048ULL * 4);
        psub(pf_n_uniq_,    16ULL);
        psub(pf_ue_,        256ULL * 4);
        psub(pf_uo_,        256ULL * 4);
        psub(pf_uc_,        256ULL * 4);
        psub(pf_pt_,        PFN * 8ULL * 4);
        psub(pf_tpid_,      PFN * 8ULL * 4);
        psub(pf_pw_,        PFN * 8ULL * 4);
        finish_ov();

        // Overlay 5 (Inlined DFlash2 Inject after L39): 1.13 MiB
        psub(pf_df2_inj_h_, PFN * 2048ULL * 4);
        psub(pf_df2_norm_,  PFN * 2048ULL * 4);
        psub(pf_df2_qkv_,   PFN * 512ULL  * 4);
        finish_ov();

        if (peak_end - pf_pool_base_ > pf_pool_bytes_) {
            std::fprintf(stderr, "[QumaEngine] FATAL: N=64 Prefill alias overflow (%llu > %llu B)\n",
                         (unsigned long long)(peak_end - pf_pool_base_),
                         (unsigned long long) pf_pool_bytes_);
            return false;
        }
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
    cfg_.prefill_chunk = (cfg_.prefill_chunk >= MAX_PREFILL_N) ? MAX_PREFILL_N : MAX_VERIFY_N;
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
// Unified Format & Threshold Dispatch Helpers (Alg-1, Alg-3, Alg-6)
// ============================================================================
float QumaEngine::moe_vp_for(uint32_t dt, float hdr_vp) const {
    if (dt == QUMA_W4A16_G64_SOA)    return 1.0f;
    if (dt == QUMA_VQ4D_S8_F16_SOA)  return (cfg_.vq4d_s8_vp  > 0.0f) ? cfg_.vq4d_s8_vp  : 1.0f;
    if (dt == QUMA_VQ4D_S10_F16_SOA) return (cfg_.vq4d_s10_vp > 0.0f) ? cfg_.vq4d_s10_vp : 1.0f;
    if (model_.hdr.moe_mode != QUMA_MOE_PER_LAYER_MIX) return hdr_vp;
    if (dt == QUMA_BASE5_F16_G256_SOA) return 1.042f;
    if (dt == QUMA_4A_EXACT_F16_SOA)   return 1.063f;
    if (dt == QUMA_4A_BITMASK_F16_SOA) return 1.065f;
    return 1.0f;
}

KernelHandle QumaEngine::moe_gu_kernel(uint32_t dt, bool prefill) const {
    switch (dt) {
        case QUMA_4A_BITMASK_F16_SOA: return prefill ? k_.moe_gu_4abm_pf     : k_.moe_gu_4abm;
        case QUMA_4A_EXACT_F16_SOA:   return prefill ? k_.moe_gu_4a_exact_pf : k_.moe_gu_4a_exact;
        case QUMA_BASE5_F16_G256_SOA: return prefill ? k_.moe_gu_base5_pf    : k_.moe_gu_base5;
        case QUMA_VQ4D_S8_F16_SOA:    return prefill ? k_.moe_gu_vq4d_s8_pf  : k_.moe_gu_vq4d_s8;
        case QUMA_VQ4D_S10_F16_SOA:   return prefill ? k_.moe_gu_vq4d_s10_pf : k_.moe_gu_vq4d_s10;
        case QUMA_W4A16_G64_SOA:      return prefill ? k_.moe_gu_w4g64_pf    : k_.moe_gu_w4g64;
        default:                      return {};
    }
}

KernelHandle QumaEngine::moe_dn_kernel(uint32_t dt, bool prefill) const {
    switch (dt) {
        case QUMA_4A_BITMASK_F16_SOA: return prefill ? k_.moe_dn_4abm_pf     : k_.moe_dn_4abm;
        case QUMA_4A_EXACT_F16_SOA:   return prefill ? k_.moe_dn_4a_exact_pf : k_.moe_dn_4a_exact;
        case QUMA_BASE5_F16_G256_SOA: return prefill ? k_.moe_dn_base5_pf    : k_.moe_dn_base5;
        case QUMA_VQ4D_S8_F16_SOA:    return prefill ? k_.moe_dn_vq4d_s8_pf  : k_.moe_dn_vq4d_s8;
        case QUMA_VQ4D_S10_F16_SOA:   return prefill ? k_.moe_dn_vq4d_s10_pf : k_.moe_dn_vq4d_s10;
        case QUMA_W4A16_G64_SOA:      return prefill ? k_.moe_dn_w4g64_pf    : k_.moe_dn_w4g64;
        default:                      return {};
    }
}

KernelHandle QumaEngine::lm_head_kernel(int n) const {
    if (n < 1 || n > MAX_VERIFY_N) return {};
    return (model_.lm_head.dtype == QUMA_LM4_I8_G32_SOA) ? k_.lm4_g32[n] : k_.dense_w4_g32[n];
}

float QumaEngine::dflash_bypass_threshold(int draft_len, bool is_tree) const {
    if (cfg_.dflash_bypass_thresh > 0.0f) return cfg_.dflash_bypass_thresh;
    // Calibrated from #227 live 5800H silicon breakeven measurements
    if (!is_tree && draft_len <= 2) return 1.60f;
    if (draft_len <= 4)             return 1.90f;
    return 2.25f;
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
    KernelHandle kh_gu = moe_gu_kernel(lw.moe_gu.dtype, false);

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
    KernelHandle kh_dn = moe_dn_kernel(lw.moe_dn.dtype, false);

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
            // Alg-4 Stage 1: Fused gdn_ba [64,2048] + sigmoid(b) + exp(softplus(a+dt_bias)*gdn_a)
            QumaGdnBaFusedArgs ba{ lw.gdn_ba, d_mixed_, lw.gdn_a, lw.gdn_dt_bias, ba_dst, 2048u, (uint32_t) N };
            if (!emit(g, k_.gdn_ba_fused, ((uint32_t) N + 7u) / 8u, 64u, 1u, 64u, 1u, 1u, ba)) return false;

            // Alg-4 Stage 2: 1-WG-per-Head (64,1,1)x(128,1,1) Conv1D + SiLU + In-Place Q/K L2-Norm!
            QumaGdnConvArgs gc{ d_qkvz_, lw.gdn_conv1d, d_gdn_conv_[gi], conv_dst,
                                tree_verify ? d_gdn_qkv_save_[gi] : 0ULL,
                                tree_verify ? d_parent_ : 0ULL,
                                (uint32_t) N, tree_verify ? 0u : 1u,
                                model_.hdr.rms_eps, 0u };
            if (!emit(g, k_.gdn_conv, 64u, 1u, 1u, 128u, 1u, 1u, gc)) return false;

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
        if (!emit(g, lm_head_kernel(n_out), V / 64u, 1u, 1u, 64u, 1u, 1u, lm)) return false;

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
    if (!emit(g, lm_head_kernel(N), V / 64u, 1u, 1u, 64u, 1u, 1u, lm)) return false;

    QumaArgmaxArgs am{ d_logits_, d_top1_, d_top1_v_, V, (uint32_t) N };
    return emit(g, k_.argmax_vocab, (uint32_t) N, 1u, 1u, 256u, 1u, 1u, am);
}

// ============================================================================
// Alg-5: N <= 64 L2-Tiled Batch Prefill Emitters (+0.0 MiB Net VRAM Aliasing)
// ============================================================================
bool QumaEngine::enqueue_hc_mix_pf(GraphHandle g,
                                   uint64_t res_hc_va,
                                   uint64_t w_norm_va,
                                   const QumaW4Ref & w_down,
                                   const QumaW4Ref & w_up,
                                   uint64_t w_inj_va,
                                   int N) {
    const uint32_t nt_blks = ((uint32_t) N + 7u) / 8u;
    // 1. HC RMSNorm + hc_inject partial dot + G32 quant (writes Overlay 1 pf_xn_)
    QumaHcNormQuantArgs a1{ res_hc_va, w_norm_va, w_inj_va, pf_xn_, pf_hc_inj_part_,
                            pf_x_f16_, pf_x_sc_, model_.hdr.rms_eps, (uint32_t) N };
    if (!emit(g, k_.hc_norm_quant, 4u, (uint32_t) N, 1u, 512u, 1u, 1u, a1)) return false;

    // 2. hc_down [256, 8192] via L2-tiled Prefill W4 GEMM (sk=1, flags=1u: 16-group hierarchical acc == SK=16 0-ULP!)
    QumaPrefillDenseArgs a2{ w_down.qs_va, w_down.sc_va, pf_x_f16_, pf_x_sc_, pf_splitk_buf_,
                             256u, 8192u, (uint32_t) N, 1u };
    if (!emit(g, k_.dense_w4_g32_pf, nt_blks, 256u / 64u, 1u, 64u, 1u, 1u, a2)) return false;

    // 3. Reuse k_quma_hc_lo_reduce_sk16 with sk=1 + 0.25*scale + SiLU + G32 quant + hc_inject finalize
    QumaHcLoReduceArgs a3{ pf_splitk_buf_, pf_hc_inj_part_, w_inj_va ? pf_hc_inj_ : 0ULL,
                           pf_x_f16_, pf_x_sc_, 1u, (uint32_t) N };
    if (!emit(g, k_.hc_lo_reduce, 1u, (uint32_t) N, 1u, 256u, 1u, 1u, a3)) return false;

    // 4. L2-tiled hc_up [8192, 256] + sigmoid gate + stream mean -> pf_mixed_ [N, 2048]
    QumaHcUpPreGatedArgs a4{ w_up.qs_va, w_up.sc_va, pf_x_f16_, pf_x_sc_, pf_xn_, pf_mixed_, (uint32_t) N, 0u };
    return emit(g, k_.hc_up_pre_pf, nt_blks, 32u, 1u, 256u, 1u, 1u, a4);
}

bool QumaEngine::enqueue_moe_and_shexp_pf(GraphHandle g, const QumaLayerRefs & lw, int N) {
    const uint32_t nt_blks  = ((uint32_t) N + 7u) / 8u;
    const uint32_t max_uniq = std::min<uint32_t>((uint32_t) N * 8u, 256u);

    // 1. Router [256, 2048] FP16 Batch Prefill + Zero-Atomic TopK-8 Dedup (N<=64, tot_p<=512)
    QumaMatvecF16Args rmm{ lw.router, pf_mixed_, pf_router_l_, 256u, 2048u, (uint32_t) N, 1u };
    if (!emit(g, k_.matvec_f16_pf, nt_blks, 256u, 1u, 64u, 1u, 1u, rmm)) return false;

    QumaRouterTopKArgs rtk{ pf_router_l_, pf_ue_, pf_uo_, pf_uc_, pf_pt_, pf_pw_, pf_tpid_, pf_n_uniq_, (uint32_t) N, 1u };
    if (!emit(g, k_.router_topk_dedup_pf, 1u, 1u, 1u, 256u, 1u, 1u, rtk)) return false;

    // 2. MoE Gate+Up input prep & outer-loop L2-reused MoE GU -> pf_hmid_ [N*8, 512]
    if (lw.moe_gu.dtype == QUMA_W4A16_G64_SOA) {
        QumaQuantF16Args qg{ pf_mixed_, pf_x_f16_, pf_x_sc_, 2048u, 64u, (uint32_t) N, 0u };
        if (!emit(g, k_.quant_f16_g64, 8u, (uint32_t) N, 1u, 256u, 1u, 1u, qg)) return false;
    } else {
        const float gu_vp = moe_vp_for(lw.moe_gu.dtype, model_.hdr.moe_gu_vp_scale);
        QumaFwhtQuantArgs fq{ pf_mixed_, d_signs_in_, pf_x_f16_, pf_x_sc_, gu_vp, 2048u, (uint32_t) N, 0u };
        if (!emit(g, k_.fwht256_quant, 8u, (uint32_t) N, 1u, 256u, 1u, 1u, fq)) return false;
    }
    QumaMoeMatmulArgs mgu{ lw.moe_gu.base_va, pf_n_uniq_, pf_ue_, pf_uo_, pf_uc_, pf_pt_, 0ULL,
                           pf_x_f16_, pf_x_sc_, pf_hmid_, lw.moe_gu.qs_bytes, lw.moe_gu.stride_bytes, 1024u, 2048u };
    if (!emit(g, moe_gu_kernel(lw.moe_gu.dtype, true), 1024u / 128u, max_uniq, 1u, 128u, 1u, 1u, mgu)) return false;

    // 3. MoE Down input prep & outer-loop L2-reused MoE DN -> pf_moe_pairs_ [N*8, 2048] + deterministic reduce
    if (lw.moe_dn.dtype == QUMA_W4A16_G64_SOA) {
        QumaQuantF16Args qd{ pf_hmid_, pf_x_f16_, pf_x_sc_, 512u, 64u, (uint32_t)(N * 8), 0u };
        if (!emit(g, k_.quant_f16_g64, 2u, (uint32_t)(N * 8), 1u, 256u, 1u, 1u, qd)) return false;
    } else {
        const float dn_vp = moe_vp_for(lw.moe_dn.dtype, model_.hdr.moe_dn_vp_scale);
        QumaFwhtQuantArgs fd{ pf_hmid_, d_signs_mid_, pf_x_f16_, pf_x_sc_, dn_vp, 512u, (uint32_t)(N * 8), 0u };
        if (!emit(g, k_.fwht256_quant, 2u, (uint32_t)(N * 8), 1u, 256u, 1u, 1u, fd)) return false;
    }
    QumaMoeMatmulArgs mdn{ lw.moe_dn.base_va, pf_n_uniq_, pf_ue_, pf_uo_, pf_uc_, pf_pt_, pf_pw_,
                           pf_x_f16_, pf_x_sc_, pf_moe_pairs_, lw.moe_dn.qs_bytes, lw.moe_dn.stride_bytes, 2048u, 512u };
    if (!emit(g, moe_dn_kernel(lw.moe_dn.dtype, true), 2048u / 128u, max_uniq, 1u, 128u, 1u, 1u, mdn)) return false;

    QumaMoeReduceDetArgs mred{ pf_moe_pairs_, pf_tpid_, pf_block_out_, (uint32_t) N, 0u };
    if (!emit(g, k_.moe_reduce_det, 8u, (uint32_t) N, 1u, 64u, 1u, 1u, mred)) return false;

    // 4. Shared Expert (L2-tiled GU sk=1 -> SwiGLU+Quant -> L2-tiled DN -> Fused Gate + MoE Add + HC Post)
    QumaQuantF16Args qsh{ pf_mixed_, pf_x_f16_, pf_x_sc_, 2048u, 32u, (uint32_t) N, 0u };
    if (!emit(g, k_.quant_f16_g32, 8u, (uint32_t) N, 1u, 256u, 1u, 1u, qsh)) return false;

    QumaPrefillDenseArgs shgu{ lw.shexp_gu.qs_va, lw.shexp_gu.sc_va, pf_x_f16_, pf_x_sc_, pf_splitk_buf_,
                               1024u, 2048u, (uint32_t) N, 1u };
    if (!emit(g, k_.dense_w4_g32_pf, nt_blks, 1024u / 64u, 1u, 64u, 1u, 1u, shgu)) return false;

    QumaShexpReduceArgs shrd{ pf_splitk_buf_, pf_x_f16_, pf_x_sc_, 1u, (uint32_t) N };
    if (!emit(g, k_.shexp_reduce_sk4, 2u, (uint32_t) N, 1u, 256u, 1u, 1u, shrd)) return false;

    QumaPrefillDenseArgs shdn{ lw.shexp_dn.qs_va, lw.shexp_dn.sc_va, pf_x_f16_, pf_x_sc_, pf_shexp_o_,
                               2048u, 512u, (uint32_t) N, 0u };
    if (!emit(g, k_.dense_w4_g32_pf, nt_blks, 2048u / 64u, 1u, 64u, 1u, 1u, shdn)) return false;

    QumaShexpGateHcPostArgs shpost{ pf_mixed_, lw.shexp_gate, pf_shexp_o_, pf_block_out_, pf_hc_inj_, pf_res_hc_, (uint32_t) N, 0u };
    return emit(g, k_.shexp_gate_hc_post, 1u, (uint32_t) N, 1u, 256u, 1u, 1u, shpost);
}

bool QumaEngine::enqueue_dflash_dense_pf(GraphHandle g, const QumaDflashMatRef & w,
                                         uint64_t x_f32_va, uint64_t x_f16_va, uint64_t x_sc_va, uint64_t y_va,
                                         uint32_t M, uint32_t K, int N, uint32_t flags) {
    if (N < 1 || N > MAX_PREFILL_N) return false;
    const uint32_t nt_blks = ((uint32_t) N + 7u) / 8u;
    if (w.dtype == QUMA_F16) {
        QumaMatvecF16Args mm{ w.qs_va, x_f32_va, y_va, M, K, (uint32_t) N, 1u };
        return emit(g, k_.matvec_f16_pf, nt_blks, M, 1u, 64u, 1u, 1u, mm);
    }
    KernelHandle kh = (w.dtype == QUMA_W8A16_G32_SOA) ? k_.dense_w8_g32_pf : k_.dense_w4_g32_pf;
    QumaPrefillDenseArgs a{ w.qs_va, w.sc_va, x_f16_va, x_sc_va, y_va, M, K, (uint32_t) N, flags };
    return emit(g, kh, nt_blks, (M + 63u) / 64u, 1u, 64u, 1u, 1u, a);
}

bool QumaEngine::enqueue_prefill_chunk_body(GraphHandle g, int N, bool mirror_dflash) {
    if (N < 1 || N > MAX_PREFILL_N) return false;
    const uint32_t nt_blks = ((uint32_t) N + 7u) / 8u;

    // Init 4 HC streams from pf_embd_ (Overlay 0 -> consumed immediately before L0 Overlay 1!)
    QumaHcInitArgs init_a{ pf_embd_, pf_res_hc_, (uint32_t) N, 0u };
    if (!emit(g, k_.hc_init, 8u, (uint32_t) N, 1u, 64u, 1u, 1u, init_a)) return false;

    for (int L = 0; L < N_LAYERS; ++L) {
        const auto & lw = model_.layers[L];

        // Layer-1 PLE / Engram (Overlay 2)
        if (lw.has_ple) {
            QumaQuantF16Args qp{ pf_ple_emb_, pf_x_f16_, pf_x_sc_, 2048u, 32u, (uint32_t) N, 0u };
            if (!emit(g, k_.quant_f16_g32, 8u, (uint32_t) N, 1u, 256u, 1u, 1u, qp)) return false;

            QumaPrefillDenseArgs pk{ lw.ple_key.qs_va, lw.ple_key.sc_va, pf_x_f16_, pf_x_sc_, pf_ple_key_, 8192u, 2048u, (uint32_t) N, 0u };
            if (!emit(g, k_.dense_w4_g32_pf, nt_blks, 8192u / 64u, 1u, 64u, 1u, 1u, pk)) return false;

            QumaPrefillDenseArgs pv{ lw.ple_value.qs_va, lw.ple_value.sc_va, pf_x_f16_, pf_x_sc_, pf_ple_val_, 2048u, 2048u, (uint32_t) N, 0u };
            if (!emit(g, k_.dense_w4_g32_pf, nt_blks, 2048u / 64u, 1u, 64u, 1u, 1u, pv)) return false;

            QumaPleGateNormArgs pg{ pf_ple_key_, pf_ple_val_, pf_res_hc_, lw.ple_norm_key, lw.ple_norm_query,
                                    lw.ple_norm_conv, pf_ple_gated_, pf_ple_cin_, model_.hdr.rms_eps, (uint32_t) N };
            if (!emit(g, k_.ple_gate_norm, 4u, (uint32_t) N, 1u, 256u, 1u, 1u, pg)) return false;

            QumaPleConvArgs pc{ pf_res_hc_, pf_ple_gated_, pf_ple_cin_, lw.ple_conv1d, d_ple_conv_,
                                0ULL, (uint32_t) N, 0u };
            if (!emit(g, k_.ple_conv, 32u, 1u, 1u, 256u, 1u, 1u, pc)) return false;
        }

        // Pre-attention HC-4 mixer (Overlay 1)
        if (!enqueue_hc_mix_pf(g, pf_res_hc_, lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up, lw.hc_attn_inject, N)) {
            return false;
        }
        // DFlash2 target feature tap capture (written into persistent pf_tap_feats_)
        if (mirror_dflash && df2_.loaded() && df2_tap_slot_[L] >= 0) {
            QumaDf2TapCopyArgs tc{ pf_mixed_, pf_tap_feats_, (uint32_t) df2_tap_slot_[L],
                                   (uint32_t) N, df2_.hdr.n_target_layers, 0u };
            if (!emit(g, k_.df2_tap_copy, 8u, (uint32_t) N, 1u, 64u, 1u, 1u, tc)) return false;
        }
        QumaQuantF16Args qa{ pf_mixed_, pf_x_f16_, pf_x_sc_, 2048u, 32u, (uint32_t) N, 0u };
        if (!emit(g, k_.quant_f16_g32, 8u, (uint32_t) N, 1u, 256u, 1u, 1u, qa)) return false;

        if (!lw.is_full_attn) {
            // 30-Layer GDN (Overlay 3 + Alg-4 3-Stage 0-Barrier Fusion: loads SSM state 1x for all N=64 tokens!)
            const int gi = gdn_idx_[L];
            QumaPrefillDenseArgs qkvz{ lw.gdn_qkvz.qs_va, lw.gdn_qkvz.sc_va, pf_x_f16_, pf_x_sc_, pf_qkvz_, 12288u, 2048u, (uint32_t) N, 0u };
            if (!emit(g, k_.dense_w4_g32_pf, nt_blks, 12288u / 64u, 1u, 64u, 1u, 1u, qkvz)) return false;

            QumaGdnBaFusedArgs ba{ lw.gdn_ba, pf_mixed_, lw.gdn_a, lw.gdn_dt_bias, pf_ba_, 2048u, (uint32_t) N };
            if (!emit(g, k_.gdn_ba_fused, nt_blks, 64u, 1u, 64u, 1u, 1u, ba)) return false;

            QumaGdnConvArgs gc{ pf_qkvz_, lw.gdn_conv1d, d_gdn_conv_[gi], pf_conv_out_, 0ULL, 0ULL,
                                (uint32_t) N, 1u, model_.hdr.rms_eps, 0u };
            if (!emit(g, k_.gdn_conv, 64u, 1u, 1u, 128u, 1u, 1u, gc)) return false;

            QumaGdnRecArgs gr{ pf_conv_out_, pf_ba_, lw.gdn_a, lw.gdn_dt_bias, d_gdn_ssm_[gi], pf_attn_tmp_,
                               0ULL, 0ULL, model_.hdr.rms_eps, (uint32_t) N, 1u, 0u };
            if (!emit(g, k_.gdn_rec_seq, 32u, 16u, 1u, 64u, 1u, 1u, gr)) return false;

            QumaGdnNormGatedArgs gn{ pf_attn_tmp_, pf_qkvz_, lw.gdn_norm, pf_attn_o_, model_.hdr.rms_eps, (uint32_t) N };
            if (!emit(g, k_.gdn_norm_gated, 32u, (uint32_t) N, 1u, 128u, 1u, 1u, gn)) return false;

            QumaQuantF16Args qo{ pf_attn_o_, pf_x_f16_, pf_x_sc_, 4096u, 32u, (uint32_t) N, 0u };
            if (!emit(g, k_.quant_f16_g32, 16u, (uint32_t) N, 1u, 256u, 1u, 1u, qo)) return false;

            QumaPrefillDenseArgs go{ lw.gdn_out.qs_va, lw.gdn_out.sc_va, pf_x_f16_, pf_x_sc_, pf_block_out_, 2048u, 4096u, (uint32_t) N, 0u };
            if (!emit(g, k_.dense_w4_g32_pf, nt_blks, 2048u / 64u, 1u, 64u, 1u, 1u, go)) return false;
        } else {
            // 10-Layer QSA Full Attention (Overlay 3 + Alg-5 Wave64 4-Wave Shared-kvh FA2!)
            const int ai = attn_idx_[L];
            QumaPrefillDenseArgs qkv{ lw.attn_qkv.qs_va, lw.attn_qkv.sc_va, pf_x_f16_, pf_x_sc_, pf_qkvz_, 9216u, 2048u, (uint32_t) N, 0u };
            if (!emit(g, k_.dense_w4_g32_pf, nt_blks, 9216u / 64u, 1u, 64u, 1u, 1u, qkv)) return false;

            QumaQsaPrepArgs qp{ pf_qkvz_, lw.attn_q_norm, lw.attn_k_norm, pf_pos_, d_kv_len_, pf_attn_tmp_,
                                d_kv_k_[ai], d_kv_v_[ai], model_.hdr.rms_eps, model_.hdr.rope_theta, (uint32_t) N, 0u };
            if (!emit(g, k_.qsa_prep_rope_kv, 18u, (uint32_t) N, 1u, 256u, 1u, 1u, qp)) return false;

            QumaQsaGqaArgs gqa{ pf_attn_tmp_, pf_qkvz_, d_kv_k_[ai], d_kv_v_[ai], 0ULL, d_kv_len_, pf_attn_o_, (uint32_t) N, 0u };
            if (!emit(g, k_.qsa_fa2_pf, ((uint32_t) N + 1u) / 2u, 4u, 1u, 256u, 1u, 1u, gqa)) return false;

            QumaQuantF16Args qo{ pf_attn_o_, pf_x_f16_, pf_x_sc_, 4096u, 32u, (uint32_t) N, 0u };
            if (!emit(g, k_.quant_f16_g32, 16u, (uint32_t) N, 1u, 256u, 1u, 1u, qo)) return false;

            QumaPrefillDenseArgs ao{ lw.attn_o.qs_va, lw.attn_o.sc_va, pf_x_f16_, pf_x_sc_, pf_block_out_, 2048u, 4096u, (uint32_t) N, 0u };
            if (!emit(g, k_.dense_w4_g32_pf, nt_blks, 2048u / 64u, 1u, 64u, 1u, 1u, ao)) return false;
        }

        QumaHcPostArgs hp{ pf_res_hc_, pf_block_out_, pf_hc_inj_, (uint32_t) N, 0u };
        if (!emit(g, k_.hc_post, 8u, (uint32_t) N, 1u, 64u, 1u, 1u, hp)) return false;

        // Pre-FFN HC-4 mixer (Overlay 1) + MoE & SharedExp (Overlay 4)
        if (!enqueue_hc_mix_pf(g, pf_res_hc_, lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up, lw.hc_ffn_inject, N)) {
            return false;
        }
        if (!enqueue_moe_and_shexp_pf(g, lw, N)) return false;
    }

    // Optional inlined N<=64 DFlash2 KV Ring Injection (Overlay 5, kv_imm = -1 -> zero extra sync!)
    if (mirror_dflash && df2_.loaded()) {
        if (df2_.fc.dtype != QUMA_F16) {
            QumaQuantF16Args qf{ pf_tap_feats_, pf_x_f16_, pf_x_sc_, 10240u, 32u, (uint32_t) N, 0u };
            if (!emit(g, k_.quant_f16_g32, 10240u / 256u, (uint32_t) N, 1u, 256u, 1u, 1u, qf)) return false;
        }
        if (!enqueue_dflash_dense_pf(g, df2_.fc, pf_tap_feats_, pf_x_f16_, pf_x_sc_, pf_df2_inj_h_, 2048u, 10240u, N, 0u)) {
            return false;
        }
        bool need_kv_f32 = false, need_kv_q = false;
        for (int L = 0; L < 5; ++L) {
            if (df2_.layers[L].attn_kv_slice.dtype == QUMA_F16) need_kv_f32 = true;
            else need_kv_q = true;
        }
        QumaDf2RmsNormQuantArgs rn{ pf_df2_inj_h_, df2_.enc_output_norm,
                                    need_kv_f32 ? pf_df2_norm_ : 0ULL,
                                    need_kv_q   ? pf_x_f16_    : 0ULL,
                                    need_kv_q   ? pf_x_sc_     : 0ULL,
                                    df2_.hdr.rms_eps, (uint32_t) N };
        if (!emit(g, k_.df2_rmsnorm_quant, (uint32_t) N, 1u, 1u, 256u, 1u, 1u, rn)) return false;

        for (int L = 0; L < 5; ++L) {
            const auto & lw = df2_.layers[L];
            if (!enqueue_dflash_dense_pf(g, lw.attn_kv_slice, pf_df2_norm_, pf_x_f16_, pf_x_sc_,
                                         pf_df2_qkv_, 512u, 2048u, N, 0u)) {
                return false;
            }
            QumaDf2QkRopeKvArgs qk{};
            qk.qkv_va     = pf_df2_qkv_;
            qk.w_qn_va    = 0ULL;
            qk.w_kn_va    = lw.attn_k_norm;
            qk.kv_ctx_va  = d_df2_kv_ctx_;
            qk.q_out_va   = 0ULL;
            qk.k_cache_va = d_df2_kv_k_[L];
            qk.v_cache_va = d_df2_kv_v_[L];
            qk.stride     = 512u;
            qk.k_off      = 0u;
            qk.v_off      = 256u;
            qk.kv_imm     = -1;
            qk.rms_eps    = df2_.hdr.rms_eps;
            qk.rope_theta = df2_.hdr.rope_theta;
            qk.is_inject  = 1u;
            qk.N          = (uint32_t) N;
            qk.draft_k_va = 0ULL;
            qk.draft_v_va = 0ULL;
            qk.ring_mask  = DF2_RING_MASK;
            qk._pad2      = 0u;
            if (!emit(g, k_.df2_qk_rope_kv, 2u, (uint32_t) N, 1u, 128u, 1u, 1u, qk)) return false;
        }
    }
    return true;
}

bool QumaEngine::run_prefill_last_head(int last_row_idx,
                                       int32_t & out_first_tok,
                                       std::vector<float> * out_last_logits) {
    const uint64_t src_va = pf_res_hc_ + (uint64_t) last_row_idx * 8192ULL * sizeof(float);
    if (!backend_->copy_d2d(d_res_hc_, src_va, 8192ULL * sizeof(float))) return false;

    const GraphHandle direct{};
    if (!enqueue_hc_mix(direct, d_res_hc_, model_.head_hc_norm,
                        model_.head_hc_down, model_.head_hc_up, 0ULL, 1)) {
        return false;
    }
    QumaQuantF16Args ql{ d_mixed_, d_x_f16_, d_x_sc_, 2048u, 32u, 1u, 0u };
    if (!emit(direct, k_.quant_f16_g32, 8u, 1u, 1u, 256u, 1u, 1u, ql)) return false;

    const uint32_t V = model_.hdr.vocab_size;
    QumaDenseW4Args lm{ model_.lm_head.qs_va, model_.lm_head.sc_va, d_x_f16_, d_x_sc_, d_logits_, V, 2048u, 0u, 1u };
    if (!emit(direct, lm_head_kernel(1), V / 64u, 1u, 1u, 64u, 1u, 1u, lm)) return false;

    QumaArgmaxArgs am{ d_logits_, d_top1_, d_top1_v_, V, 1u };
    if (!emit(direct, k_.argmax_vocab, 1u, 1u, 1u, 256u, 1u, 1u, am)) return false;
    if (!backend_->sync()) return false;

    if (!backend_->copy_d2h(&out_first_tok, d_top1_, sizeof(int32_t))) return false;
    if (out_last_logits) {
        out_last_logits->resize(V);
        if (!backend_->copy_d2h(out_last_logits->data(), d_logits_, (size_t) V * sizeof(float))) return false;
    }
    return true;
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
    if (n_acc > MAX_VERIFY_N) return false;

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

    // 2. Project K+V into all 5 DFlash2 layers' 2048 circular ring using zero-copy [512, 2048] attn_kv_slice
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
        qk.draft_k_va = 0ULL;
        qk.draft_v_va = 0ULL;
        qk.ring_mask  = DF2_RING_MASK;
        qk._pad2      = 0u;
        if (!emit(direct, k_.df2_qk_rope_kv, 2u, (uint32_t) n_acc, 1u, 128u, 1u, 1u, qk)) return false;
    }

    if (!backend_->sync()) return false;
    df2_kv_ctx_ += n_acc;
    if (out_inject_ms) *out_inject_ms += elapsed_ms(ti0);
    return true;
}

// Alg-6: Inlined N=1 DFlash2 KV injection (kv_imm = -1 -> reads GPU d_df2_kv_ctx_ inside decode1_df2_graph_!)
bool QumaEngine::enqueue_dflash_inject_n1(GraphHandle g) {
    if (!df2_.loaded()) return false;
    if (df2_.fc.dtype != QUMA_F16) {
        QumaQuantF16Args qf{ d_tap_feats_, d_df2_xf16_, d_df2_xsc_, 10240u, 32u, 1u, 0u };
        if (!emit(g, k_.quant_f16_g32, 10240u / 256u, 1u, 1u, 256u, 1u, 1u, qf)) return false;
    }
    if (!enqueue_dflash_dense(g, df2_.fc, d_tap_feats_, d_df2_xf16_, d_df2_xsc_, d_df2_inj_h_, 2048u, 10240u, 1, 1u)) {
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
                                df2_.hdr.rms_eps, 1u };
    if (!emit(g, k_.df2_rmsnorm_quant, 1u, 1u, 1u, 256u, 1u, 1u, rn)) return false;

    for (int L = 0; L < 5; ++L) {
        const auto & lw = df2_.layers[L];
        if (!enqueue_dflash_dense(g, lw.attn_kv_slice, d_df2_norm_, d_df2_xf16_, d_df2_xsc_,
                                  d_df2_qkv_, 512u, 2048u, 1, 0u)) {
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
        qk.kv_imm     = -1;
        qk.rms_eps    = df2_.hdr.rms_eps;
        qk.rope_theta = df2_.hdr.rope_theta;
        qk.is_inject  = 1u;
        qk.N          = 1u;
        qk.draft_k_va = 0ULL;
        qk.draft_v_va = 0ULL;
        qk.ring_mask  = DF2_RING_MASK;
        qk._pad2      = 0u;
        if (!emit(g, k_.df2_qk_rope_kv, 2u, 1u, 1u, 128u, 1u, 1u, qk)) return false;
    }
    return true;
}

// Alg-6: Single-doorbell N=1 decode + 0-hole DFlash2 KV ring maintenance (1,166 AQL pkts << 4096 ring!)
bool QumaEngine::forward_step_dflash_n1(int32_t tok,
                                        int32_t & out_next_tok,
                                        double * out_io_ms,
                                        double * out_gpu_ms,
                                        float * out_logits) {
    if (!initialized_ || !df2_.loaded() || kv_len_ + 1 > cfg_.max_ctx) return false;

    const auto tio0 = std::chrono::steady_clock::now();
    h_pos_[0] = kv_len_;
    model_.read_tok_embd(tok, h_embd_.data());
    ple_.read_batch_ple(model_.hdr, &tok, 1, last_tok_[0], last_tok_[1], h_ple_.data(), nullptr);
    last_tok_[0] = last_tok_[1];
    last_tok_[1] = tok;
    if (out_io_ms) *out_io_ms += elapsed_ms(tio0);

    const auto tg0 = std::chrono::steady_clock::now();
    const int32_t cur_kv     = kv_len_;
    const int32_t cur_df2_kv = df2_kv_ctx_;
    if (!backend_->copy_h2d_async(d_embd_,       h_embd_.data(), 2048 * sizeof(float)) ||
        !backend_->copy_h2d_async(d_ple_emb_,    h_ple_.data(),  2048 * sizeof(float)) ||
        !backend_->copy_h2d_async(d_pos_,        h_pos_.data(),  sizeof(int32_t)) ||
        !backend_->copy_h2d_async(d_kv_len_,     &cur_kv,        sizeof(int32_t)) ||
        !backend_->copy_h2d_async(d_df2_kv_ctx_, &cur_df2_kv,    sizeof(int32_t))) {
        return false;
    }

    if (cfg_.use_graph) {
        if (!decode1_df2_graph_.valid()) {
            GraphHandle g = backend_->graph_begin();
            if (!g.valid()) return false;
            if (!enqueue_40L_body(g, 1, true, false, false) ||
                !enqueue_dflash_inject_n1(g) ||
                !backend_->graph_end(g)) {
                backend_->graph_destroy(g);
                return false;
            }
            decode1_df2_graph_ = g;
        }
        if (!backend_->graph_submit_sync(decode1_df2_graph_)) return false;
    } else {
        if (!enqueue_40L_body(GraphHandle{}, 1, true, false, false) ||
            !enqueue_dflash_inject_n1(GraphHandle{}) ||
            !backend_->sync()) {
            return false;
        }
    }

    kv_len_     += 1;
    df2_kv_ctx_ += 1;
    if (!backend_->copy_d2h(&out_next_tok, d_top1_, sizeof(int32_t))) return false;
    if (out_logits) {
        if (!backend_->copy_d2h(out_logits, d_logits_, (size_t) model_.hdr.vocab_size * sizeof(float))) {
            return false;
        }
    }
    if (out_gpu_ms) *out_gpu_ms += elapsed_ms(tg0);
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
        qk.draft_k_va = d_df2_draft_k_[L];
        qk.draft_v_va = d_df2_draft_v_[L];
        qk.ring_mask  = DF2_RING_MASK;
        qk._pad2      = 0u;
        if (!emit(g, k_.df2_qk_rope_kv, 18u, (uint32_t) B_run, 1u, 128u, 1u, 1u, qk)) return false;

        QumaDf2GqaArgs gqa{ d_df2_q_rope_, d_df2_kv_k_[L], d_df2_kv_v_[L], d_df2_kv_ctx_, d_df2_attn_o_,
                            (uint32_t) B_run, df2_.hdr.sliding_window, df2_.hdr.causal, 0u,
                            d_df2_draft_k_[L], d_df2_draft_v_[L], DF2_RING_MASK, 0u };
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
    if (!emit(g, lm_head_kernel(A), V / 64u, 1u, 1u, 64u, 1u, 1u, lm)) return false;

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
    if (!initialized_ || !df2_.loaded() || draft_len <= 0) {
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

    // Alg-5: N=64 L2-Tiled Batch Prefill + Reusable Static Chunk Graph + CPU Double-Buffered Async Prefetch!
    //   Cleanly falls back to N<=8 path for --prefill-chunk 8 A/B, blk.40 MTP mirror, or prompts <= 8 tokens.
    const bool df2_pf_ok = (!mirror_dflash || !df2_.uses_w8() || k_.dense_w8_g32_pf.id != 0);
    if (prefill_64_active() && !mirror_mtp && df2_pf_ok && prompt.size() > (size_t) MAX_VERIFY_N) {
        std::vector<float>   h_emb[2];
        std::vector<float>   h_ple[2];
        std::vector<int32_t> h_pos[2];
        h_emb[0].resize((size_t) MAX_PREFILL_N * 2048);
        h_emb[1].resize((size_t) MAX_PREFILL_N * 2048);
        h_ple[0].resize((size_t) MAX_PREFILL_N * 2048);
        h_ple[1].resize((size_t) MAX_PREFILL_N * 2048);
        h_pos[0].resize(MAX_PREFILL_N);
        h_pos[1].resize(MAX_PREFILL_N);

        auto prep_chunk = [&](int slot, size_t off, int n) {
            const int32_t prev2 = (off >= 2) ? prompt[off - 2] : -1;
            const int32_t prev1 = (off >= 1) ? prompt[off - 1] : -1;
            for (int t = 0; t < n; ++t) {
                h_pos[slot][t] = (int32_t)(off + (size_t) t);
                model_.read_tok_embd(prompt[off + (size_t) t], h_emb[slot].data() + (size_t) t * 2048);
            }
            ple_.read_batch_ple(model_.hdr, prompt.data() + off, n, prev2, prev1, h_ple[slot].data(), nullptr);
        };

        // Pre-build reusable static N=64 chunk graph once if any full 64-tok chunk exists
        if (cfg_.use_graph && prompt.size() >= (size_t) MAX_PREFILL_N) {
            if (!prefill_chunk_graph_.valid() || prefill_chunk_graph_df2_ != mirror_dflash) {
                destroy_prefill_graph();
                GraphHandle g = backend_->graph_begin();
                if (!g.valid()) return false;
                if (!enqueue_prefill_chunk_body(g, MAX_PREFILL_N, mirror_dflash) || !backend_->graph_end(g)) {
                    backend_->graph_destroy(g);
                    return false;
                }
                prefill_chunk_graph_     = g;
                prefill_chunk_graph_df2_ = mirror_dflash;
            }
        }

        size_t off = 0;
        int cur_slot = 0;
        int cur_n = (int) std::min<size_t>(MAX_PREFILL_N, prompt.size());
        {
            const auto tio0 = std::chrono::steady_clock::now();
            prep_chunk(cur_slot, 0, cur_n);
            if (out_io_ms) *out_io_ms += elapsed_ms(tio0);
        }

        while (off < prompt.size()) {
            const int n = cur_n;
            const size_t next_off = off + (size_t) n;
            const bool is_last = (next_off == prompt.size());
            const int next_n = (next_off < prompt.size())
                                   ? (int) std::min<size_t>(MAX_PREFILL_N, prompt.size() - next_off) : 0;

            if (n <= MAX_VERIFY_N) {
                // Short tail (1..8 tokens) -> use already-prepared host staging via direct N<=8 path
                const int32_t cur_kv = kv_len_;
                if (!backend_->copy_h2d_async(d_embd_,    h_emb[cur_slot].data(), (size_t) n * 2048 * sizeof(float)) ||
                    !backend_->copy_h2d_async(d_ple_emb_, h_ple[cur_slot].data(), (size_t) n * 2048 * sizeof(float)) ||
                    !backend_->copy_h2d_async(d_pos_,     h_pos[cur_slot].data(), (size_t) n * sizeof(int32_t)) ||
                    !backend_->copy_h2d_async(d_kv_len_,  &cur_kv,                sizeof(int32_t))) {
                    return false;
                }
                const bool last_only = (is_last && n > 1);
                if (!enqueue_40L_body(GraphHandle{}, n, is_last, last_only, false) || !backend_->sync()) return false;
                kv_len_ += n;
                for (int t = 0; t < n; ++t) {
                    last_tok_[0] = last_tok_[1];
                    last_tok_[1] = prompt[off + (size_t) t];
                }
                if (is_last) {
                    int32_t top1[MAX_VERIFY_N] = {};
                    if (!backend_->copy_d2h(top1, d_top1_, (size_t) n * sizeof(int32_t))) return false;
                    out_first_tok = top1[n - 1];
                    if (out_last_logits) {
                        const uint64_t loff = last_only ? 0ULL : ((uint64_t)(n - 1) * model_.hdr.vocab_size * sizeof(float));
                        if (!backend_->copy_d2h(out_last_logits->data(), d_logits_ + loff,
                                                (size_t) model_.hdr.vocab_size * sizeof(float))) return false;
                    }
                }
                if (mirror_dflash) {
                    if (!dflash_inject_features(d_tap_feats_, nullptr, n)) return false;
                }
                off = next_off;
                break;
            }

            // Upload current chunk (9..64 tokens) into aliased pf_* scratch region
            const int32_t cur_kv     = kv_len_;
            const int32_t cur_df2_kv = df2_kv_ctx_;
            if (!backend_->copy_h2d_async(pf_embd_,    h_emb[cur_slot].data(), (size_t) n * 2048 * sizeof(float)) ||
                !backend_->copy_h2d_async(pf_ple_emb_, h_ple[cur_slot].data(), (size_t) n * 2048 * sizeof(float)) ||
                !backend_->copy_h2d_async(pf_pos_,     h_pos[cur_slot].data(), (size_t) n * sizeof(int32_t)) ||
                !backend_->copy_h2d_async(d_kv_len_,   &cur_kv,                sizeof(int32_t))) {
                return false;
            }
            if (mirror_dflash) {
                if (!backend_->copy_h2d_async(d_df2_kv_ctx_, &cur_df2_kv, sizeof(int32_t))) return false;
            }

            // Overlap CPU tok_embd + PLE prefetch of next chunk behind GPU chunk execution!
            const int next_slot = 1 - cur_slot;
            std::thread prefetch_thr;
            if (next_n > 0) {
                prefetch_thr = std::thread([&]() { prep_chunk(next_slot, next_off, next_n); });
            }

            bool gpu_ok = false;
            if (cfg_.use_graph && n == MAX_PREFILL_N && prefill_chunk_graph_.valid()) {
                gpu_ok = backend_->graph_submit_sync(prefill_chunk_graph_);
            } else {
                gpu_ok = enqueue_prefill_chunk_body(GraphHandle{}, n, mirror_dflash) && backend_->sync();
            }

            if (prefetch_thr.joinable()) {
                const auto tw0 = std::chrono::steady_clock::now();
                prefetch_thr.join();
                if (out_io_ms) *out_io_ms += elapsed_ms(tw0);
            }
            if (!gpu_ok) return false;

            kv_len_ += n;
            if (mirror_dflash) df2_kv_ctx_ += n;
            for (int t = 0; t < n; ++t) {
                last_tok_[0] = last_tok_[1];
                last_tok_[1] = prompt[off + (size_t) t];
            }

            if (is_last) {
                if (!run_prefill_last_head(n - 1, out_first_tok, out_last_logits)) return false;
            }

            off      = next_off;
            cur_slot = next_slot;
            cur_n    = next_n;
        }
        return true;
    }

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

// Exact Deterministic-Tree Speculative Sampling Walk (Issue #14):
//   DFlash2 / Fast-MTP draft trees are deterministic functions of the committed prefix (never touch rng).
//   At each visited tree node `cur`, we read ONLY d_logits_[cur] on demand, apply request-level baseline +
//   path-incremental penalties, and sample y ~ p_cur via SplitMix64 rng. If y hits a child v of `cur`,
//   we accept v and descend (with y immediately recorded in tracker so children see exact cnt+1);
//   otherwise we stop and emit bonus_tok = y. Guarantees 100% lossless bit-exact parity vs pure Batch=1!
bool QumaEngine::walk_verify_tree_sampled(const QumaDraftTree & tree,
                                          const QumaSamplingParams & params,
                                          QumaSplitMix64 & rng,
                                          QumaGenTracker & tracker,
                                          std::vector<float> & host_logits,
                                          int max_new_tokens,
                                          std::vector<int32_t> & out_tokens,
                                          int32_t * out_path,
                                          int & out_valid_acc,
                                          int32_t & out_bonus_tok,
                                          bool & out_stopped_eog) {
    const uint32_t V       = model_.hdr.vocab_size;
    const bool     has_pen = params.has_penalties();
    const auto     is_eog  = [&](int32_t tok) {
        return tok == (int32_t) model_.hdr.eos_id || tok == (int32_t) model_.hdr.ple_eos_id;
    };

    out_valid_acc   = 0;
    out_bonus_tok   = 0;
    out_stopped_eog = false;
    int cur = 0;

    for (;;) {
        out_path[out_valid_acc++] = cur;
        const uint64_t node_logits_va = d_logits_ + (uint64_t) cur * (uint64_t) V * sizeof(float);
        if (!backend_->copy_d2h(host_logits.data(), node_logits_va, (size_t) V * sizeof(float))) {
            return false;
        }
        if (has_pen) tracker.apply_penalties(host_logits.data(), params);
        const int32_t sampled = sample_logits_vector(host_logits.data(), V, params, rng);

        out_tokens.push_back(sampled);
        if (has_pen) tracker.record(sampled);

        if (is_eog(sampled)) {
            out_stopped_eog = true;
            out_bonus_tok   = sampled;
            break;
        }
        if ((int) out_tokens.size() >= max_new_tokens || kv_len_ + out_valid_acc >= cfg_.max_ctx - 1) {
            out_bonus_tok = sampled;
            break;
        }

        int match = -1;
        for (int v = cur + 1; v < tree.N; ++v) {
            if (tree.parent[v] == cur && tree.tokens[v] == sampled) {
                match = v;
                break;
            }
        }
        if (match < 0) {
            out_bonus_tok = sampled;
            break;
        }
        cur = match;
    }
    return true;
}

// ============================================================================
// End-to-End Generation (Pure Batch=1, Adaptive Fast-MTP, or DFlash2 Speculative)
// ============================================================================
bool QumaEngine::generate(const std::vector<int32_t> & prompt,
                          int max_new_tokens,
                          float temperature,
                          uint64_t rng_seed,
                          std::vector<int32_t> & out_tokens,
                          QumaGenStats * out_stats) {
    QumaSamplingParams params{};
    params.temperature = temperature;
    params.seed        = rng_seed;
    return generate(prompt, max_new_tokens, params, out_tokens, out_stats);
}

bool QumaEngine::generate(const std::vector<int32_t> & prompt,
                          int max_new_tokens,
                          const QumaSamplingParams & params,
                          std::vector<int32_t> & out_tokens,
                          QumaGenStats * out_stats) {
    out_tokens.clear();
    QumaGenStats st{};
    st.prompt_tokens = (int) prompt.size();
    if (!initialized_ || prompt.empty() || max_new_tokens <= 0) return false;

    const uint32_t V           = model_.hdr.vocab_size;
    const bool     pure_greedy = params.is_pure_greedy();
    const bool     need_logits = !pure_greedy;
    const bool     has_pen     = params.has_penalties();
    const bool     use_dflash  = (df2_.loaded() && cfg_.dflash_len > 0);
    const bool     use_spec    = (!use_dflash && model_.mtp.present && cfg_.mtp_max_depth > 0);

    QumaSplitMix64 rng(params.seed);
    QumaGenTracker tracker;
    if (has_pen) tracker.init(V);

    std::vector<float> host_logits;
    if (need_logits) host_logits.resize(V);

    const auto t_pp0 = std::chrono::steady_clock::now();
    int32_t anchor_tok = 0;
    if (!prefill(prompt, anchor_tok, need_logits ? &host_logits : nullptr,
                 &st.ple_io_ms, /*mirror_draft=*/(use_dflash || use_spec))) {
        return false;
    }
    if (need_logits) {
        // First generated token sees empty tracker (prompt tokens are NEVER penalized!)
        anchor_tok = sample_logits_vector(host_logits.data(), V, params, rng);
    }
    st.prefill_ms = elapsed_ms(t_pp0);
    out_tokens.push_back(anchor_tok);
    if (has_pen) tracker.record(anchor_tok);

    const auto is_eog = [&](int32_t tok) {
        return tok == (int32_t) model_.hdr.eos_id || tok == (int32_t) model_.hdr.ple_eos_id;
    };

    const auto t_dec0 = std::chrono::steady_clock::now();
    if (use_dflash) {
        // Native DFlash2 Parallel Block (Chain K=1..7 OR Tree N=2..8) Speculative Decoding
        // + Alg-6: 2048 Circular KV Ring + Unbiased EMA Adaptive 0-Hole Batch=1 Bypass (decode1_df2_graph_)
        // + Issue #14: Exact Deterministic-Tree Speculative Sampling & Request-Level Penalties
        // Guaranteed 100% lossless bit-exact parity vs pure Batch=1 for BOTH greedy & sampling+penalties!
        const float bypass_thresh = dflash_bypass_threshold(cfg_.dflash_len, cfg_.dflash_tree);
        float bypass_ema         = 0.0f;
        int   bypass_rounds_seen = 0;
        int   bypass_b1_rem      = 0;
        int   bypass_reprobe_rem = 0;
        int   reprobe_sum        = 0;

        while ((int) out_tokens.size() < max_new_tokens && kv_len_ + 1 < cfg_.max_ctx) {
            if (is_eog(anchor_tok)) break;

            const int rem   = max_new_tokens - (int) out_tokens.size();
            const int max_k = std::min(cfg_.dflash_len, std::min(rem - 1, cfg_.max_ctx - kv_len_ - 1));
            const bool in_bypass = (cfg_.dflash_bypass && bypass_b1_rem > 0);
            if (max_k <= 0 || in_bypass) {
                int32_t next_tok = 0;
                if (!forward_step_dflash_n1(anchor_tok, next_tok, &st.ple_io_ms, &st.verify_ms,
                                            need_logits ? host_logits.data() : nullptr)) {
                    return false;
                }
                if (need_logits) {
                    if (has_pen) tracker.apply_penalties(host_logits.data(), params);
                    next_tok = sample_logits_vector(host_logits.data(), V, params, rng);
                }
                if (in_bypass) {
                    ++st.spec_b1_bypasses;
                    --bypass_b1_rem;
                    if (bypass_b1_rem == 0) {
                        bypass_reprobe_rem = 2;
                        reprobe_sum        = 0;
                    }
                }
                out_tokens.push_back(next_tok);
                if (has_pen) tracker.record(next_tok);
                anchor_tok = next_tok;
                continue;
            }

            // A. Draft parallel block of K = 1..7 tokens via 5-layer DFlash2 + CPU selector lattice
            QumaDraftTree tree{};
            if (!dflash_draft_block(anchor_tok, max_k, tree, &st.mtp_draft_ms)) return false;

            // B. Verify ALL N = tree.N (2..8) nodes in ONE 40L non-mutating static graph!
            int32_t top1[MAX_VERIFY_N] = {};
            if (!verify_tree(tree, top1, &st.ple_io_ms, &st.verify_ms)) return false;

            // C. Accept walk (zero-overhead GPU argmax fast path when pure_greedy; exact tree sampling otherwise!)
            int32_t path[MAX_VERIFY_N] = {};
            int     valid_acc          = 1;
            int32_t bonus_tok          = top1[0];
            bool    stopped_eog        = false;

            if (pure_greedy) {
                int n_acc = 0;
                int cur   = 0;
                for (;;) {
                    path[n_acc++] = cur;
                    const int32_t pred = top1[cur];
                    int match = -1;
                    for (int v = cur + 1; v < tree.N; ++v) {
                        if (tree.parent[v] == cur && tree.tokens[v] == pred) { match = v; break; }
                    }
                    if (match < 0 || kv_len_ + n_acc >= cfg_.max_ctx - 1) { bonus_tok = pred; break; }
                    cur = match;
                }

                const int emit_limit = max_new_tokens - (int) out_tokens.size();
                valid_acc = 1;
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
            } else {
                if (!walk_verify_tree_sampled(tree, params, rng, tracker, host_logits, max_new_tokens,
                                              out_tokens, path, valid_acc, bonus_tok, stopped_eog)) {
                    return false;
                }
            }

            // D. Commit accepted path in Target (2-launch 30L GDN commit + PLE + optional QSA compact)
            if (!commit_verify_path(tree, path, valid_acc, &st.commit_ms)) return false;

            // E. Inject ONLY accepted target tap features into DFlash2 2048 KV ring (df2_kv_ctx_ == kv_len_!)
            if (!dflash_inject_features(d_tap_feats_, path, valid_acc, &st.dflash_inject_ms)) return false;

            const int n_draft_acc = valid_acc - 1;
            ++st.spec_rounds;
            st.spec_drafted  += (tree.N - 1);
            st.spec_accepted += n_draft_acc;

            // Update DFlash2 adaptive trackers & Alg-6 unbiased bypass EMA
            df2_ema_acc_ = df2_ema_acc_ * 0.80f + (float) valid_acc * 0.20f;
            if (df2_adapt_last_d_ > 0) {
                const int acc_d = std::min(n_draft_acc, df2_adapt_last_d_);
                const int try_d = acc_d + (acc_d < df2_adapt_last_d_ ? 1 : 0);
                df2_adapt_acc_ = df2_adapt_acc_ * 0.88f + (float) acc_d;
                df2_adapt_try_ = df2_adapt_try_ * 0.88f + (float) std::max(1, try_d);
                df2_adapt_last_d_ = 0;
            }

            ++bypass_rounds_seen;
            if (bypass_rounds_seen == 1) {
                bypass_ema = (float) valid_acc; // Unbiased init (zero optimistic prior!)
            } else {
                bypass_ema = bypass_ema * 0.75f + (float) valid_acc * 0.25f;
            }
            if (cfg_.dflash_bypass) {
                if (bypass_reprobe_rem > 0) {
                    reprobe_sum += valid_acc;
                    --bypass_reprobe_rem;
                    if (bypass_reprobe_rem == 0) {
                        bypass_ema = 0.5f * (float) reprobe_sum;
                        if (bypass_ema < bypass_thresh) bypass_b1_rem = 16;
                    }
                } else if (bypass_rounds_seen >= 4 && bypass_ema < bypass_thresh) {
                    bypass_b1_rem = 16;
                }
            }

            anchor_tok = bonus_tok;
            if (stopped_eog) break;
        }
        st.final_ema_acc = (bypass_rounds_seen > 0) ? (double) bypass_ema : (double) df2_ema_acc_;
    } else if (!use_spec) {
        // Pure Batch=1 sequential decode
        while ((int) out_tokens.size() < max_new_tokens && kv_len_ + 1 < cfg_.max_ctx) {
            const int32_t cur = out_tokens.back();
            if (is_eog(cur)) break;
            int32_t next_tok = 0;
            if (!forward_step(&cur, 1, true, &next_tok,
                              need_logits ? host_logits.data() : nullptr,
                              &st.ple_io_ms, true)) {
                return false;
            }
            if (need_logits) {
                if (has_pen) tracker.apply_penalties(host_logits.data(), params);
                next_tok = sample_logits_vector(host_logits.data(), V, params, rng);
            }
            out_tokens.push_back(next_tok);
            if (has_pen) tracker.record(next_tok);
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
                if (!forward_step(&anchor_tok, 1, true, &next_tok,
                                  need_logits ? host_logits.data() : nullptr,
                                  &st.ple_io_ms, true)) {
                    return false;
                }
                if (need_logits) {
                    if (has_pen) tracker.apply_penalties(host_logits.data(), params);
                    next_tok = sample_logits_vector(host_logits.data(), V, params, rng);
                }
                // Ground MTP KV at mtp_kv_len_ with (anchor_tok, d_mtp_h_anchor_) and advance anchor h!
                const int32_t h0 = 0;
                if (!mtp_kv_only_catchup(&anchor_tok, d_mtp_h_anchor_, &h0, 1, mtp_kv_len_)) return false;
                if (!backend_->copy_d2d(d_mtp_h_anchor_, d_res_hc_, 8192ULL * sizeof(float))) return false;
                out_tokens.push_back(next_tok);
                if (has_pen) tracker.record(next_tok);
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

            // C. Accept walk (zero-overhead GPU argmax fast path when pure_greedy; exact sampling otherwise!)
            int32_t path[MAX_VERIFY_N] = {};
            int     valid_acc          = 1;
            int32_t bonus_tok          = top1[0];
            bool    stopped_eog        = false;

            if (pure_greedy) {
                int n_acc = 0;
                int cur   = 0;
                for (;;) {
                    path[n_acc++] = cur;
                    const int32_t pred = top1[cur];
                    int match = -1;
                    for (int v = cur + 1; v < chain.N; ++v) {
                        if (chain.parent[v] == cur && chain.tokens[v] == pred) { match = v; break; }
                    }
                    if (match < 0 || kv_len_ + n_acc >= cfg_.max_ctx - 1) { bonus_tok = pred; break; }
                    cur = match;
                }

                // Clamp n_acc if we hit EOG or max_new_tokens mid-chain
                const int emit_limit = max_new_tokens - (int) out_tokens.size();
                valid_acc = 1; // Anchor was already emitted on previous round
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
            } else {
                if (!walk_verify_tree_sampled(chain, params, rng, tracker, host_logits, max_new_tokens,
                                              out_tokens, path, valid_acc, bonus_tok, stopped_eog)) {
                    return false;
                }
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
            QumaGdnBaFusedArgs ba{ lw.gdn_ba, d_mixed_, lw.gdn_a, lw.gdn_dt_bias, d_ba_, 2048u, (uint32_t) N };
            QumaGdnConvArgs gc{ d_qkvz_, lw.gdn_conv1d, d_gdn_conv_[gi], d_conv_out_, 0ULL, 0ULL,
                                (uint32_t) N, 0u, model_.hdr.rms_eps, 0u };
            QumaGdnRecArgs  gr{ d_conv_out_, d_ba_, lw.gdn_a, lw.gdn_dt_bias, d_gdn_ssm_[gi], d_attn_tmp_,
                                0ULL, 0ULL, model_.hdr.rms_eps, (uint32_t) N, 0u, 0u };
            QumaGdnNormGatedArgs gn{ d_attn_tmp_, d_qkvz_, lw.gdn_norm, d_attn_o_, model_.hdr.rms_eps, (uint32_t) N };
            QumaQuantF16Args qo{ d_attn_o_, d_x_f16_, d_x_sc_, 4096u, 32u, (uint32_t) N, 0u };
            QumaDenseW4Args  go{ lw.gdn_out.qs_va, lw.gdn_out.sc_va, d_x_f16_, d_x_sc_, d_block_out_, 2048u, 4096u, 0u, 1u };
            const uint32_t ba_gx = ((uint32_t) N + 7u) / 8u;
            if (detail) {
                if (!measure([&] { return emit(direct, k_.quant_f16_g32, 8u, (uint32_t) N, 1u, 256u, 1u, 1u, qa); }, s.gdn_quant_in_ms)) return false;
                if (!measure([&] { return emit(direct, k_.dense_w4_g32[N], 192u, 1u, 1u, 64u, 1u, 1u, qkvz); }, s.gdn_qkvz_ms)) return false;
                if (!measure([&] { return emit(direct, k_.gdn_ba_fused, ba_gx, 64u, 1u, 64u, 1u, 1u, ba); }, s.gdn_ba_ms)) return false;
                if (!measure([&] { return emit(direct, k_.gdn_conv, 64u, 1u, 1u, 128u, 1u, 1u, gc); }, s.gdn_conv_ms)) return false;
                if (!measure([&] { return emit(direct, k_.gdn_rec_seq, 32u, 16u, 1u, 64u, 1u, 1u, gr); }, s.gdn_rec_only_ms)) return false;
                if (!measure([&] { return emit(direct, k_.gdn_norm_gated, 32u, (uint32_t) N, 1u, 128u, 1u, 1u, gn); }, s.gdn_norm_ms)) return false;
                if (!measure([&] { return emit(direct, k_.quant_f16_g32, 16u, (uint32_t) N, 1u, 256u, 1u, 1u, qo); }, s.gdn_quant_o_ms)) return false;
                if (!measure([&] { return emit(direct, k_.dense_w4_g32[N], 32u, 1u, 1u, 64u, 1u, 1u, go); }, s.gdn_out_ms)) return false;
            } else {
                if (!measure([&] {
                    return emit(direct, k_.quant_f16_g32, 8u, (uint32_t) N, 1u, 256u, 1u, 1u, qa) &&
                           emit(direct, k_.dense_w4_g32[N], 192u, 1u, 1u, 64u, 1u, 1u, qkvz) &&
                           emit(direct, k_.gdn_ba_fused, ba_gx, 64u, 1u, 64u, 1u, 1u, ba);
                }, s.gdn_mm_ms)) return false;
                if (!measure([&] {
                    return emit(direct, k_.gdn_conv, 64u, 1u, 1u, 128u, 1u, 1u, gc) &&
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
                const float gu_vp = moe_vp_for(lw.moe_gu.dtype, model_.hdr.moe_gu_vp_scale);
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
                const float gu_vp = moe_vp_for(lw.moe_gu.dtype, model_.hdr.moe_gu_vp_scale);
                QumaFwhtQuantArgs fq{ d_mixed_, d_signs_in_, d_x_f16_, d_x_sc_, gu_vp, 2048u, (uint32_t) N, 0u };
                return emit(direct, k_.fwht256_quant, 8u, (uint32_t) N, 1u, 256u, 1u, 1u, fq);
            }, s.router_ms)) return false;
        }

        if (!measure([&] {
            QumaMoeMatmulArgs mgu{ lw.moe_gu.base_va, d_n_uniq_, d_ue_, d_uo_, d_uc_, d_pt_, 0ULL,
                                   d_x_f16_, d_x_sc_, d_hmid_, lw.moe_gu.qs_bytes, lw.moe_gu.stride_bytes, 1024u, 2048u };
            return emit(direct, moe_gu_kernel(lw.moe_gu.dtype, false), 8u, (uint32_t)(N * 8), 1u, 128u, 1u, 1u, mgu);
        }, s.moe_gu_ms)) return false;

        if (!measure([&] {
            if (lw.moe_dn.dtype == QUMA_W4A16_G64_SOA) {
                QumaQuantF16Args qd{ d_hmid_, d_x_f16_, d_x_sc_, 512u, 64u, (uint32_t)(N * 8), 0u };
                return emit(direct, k_.quant_f16_g64, 2u, (uint32_t)(N * 8), 1u, 256u, 1u, 1u, qd);
            }
            const float dn_vp = moe_vp_for(lw.moe_dn.dtype, model_.hdr.moe_dn_vp_scale);
            QumaFwhtQuantArgs fd{ d_hmid_, d_signs_mid_, d_x_f16_, d_x_sc_, dn_vp, 512u, (uint32_t)(N * 8), 0u };
            return emit(direct, k_.fwht256_quant, 2u, (uint32_t)(N * 8), 1u, 256u, 1u, 1u, fd);
        }, detail ? s.moe_quant_dn_ms : s.moe_mid_ms)) return false;

        KernelHandle kh_dn = moe_dn_kernel(lw.moe_dn.dtype, false);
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
        if (!measure([&] { return emit(direct, lm_head_kernel(N), V / 64u, 1u, 1u, 64u, 1u, 1u, lm); }, s.lm_head_ms)) return false;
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
                   emit(direct, lm_head_kernel(N), V / 64u, 1u, 1u, 64u, 1u, 1u, lm) &&
                   emit(direct, k_.argmax_vocab, (uint32_t) N, 1u, 1u, 256u, 1u, 1u, am);
        }, s.head_ms)) return false;
    }

    s.total_ms = s.ple_ms + s.hc_ms + s.gdn_mm_ms + s.gdn_rec_ms + s.qsa_mm_ms + s.qsa_att_ms +
                 s.router_ms + s.moe_gu_ms + s.moe_mid_ms + s.moe_dn_ms + s.shexp_ms + s.head_ms;
    return true;
}

// ============================================================================
// Verification Gates: 2x Determinism + BATCH vs SEQ + Speculative vs Batch=1
// ============================================================================
bool QumaEngine::verify_determinism(const std::vector<int32_t> & prompt,
                                    int n_gen,
                                    int & out_first_diff,
                                    float & out_batch_seq_max_diff,
                                    const QumaSamplingParams & params) {
    out_first_diff = -1;
    out_batch_seq_max_diff = 0.0f;
    if (!initialized_ || prompt.empty()) return false;

    const int saved_mtp = cfg_.mtp_max_depth;
    const int saved_df2 = cfg_.dflash_len;
    cfg_.mtp_max_depth = 0;
    cfg_.dflash_len    = 0;

    // 1. Two independent runs from clean reset_state() with identical params/seed -> must match token-for-token!
    std::vector<int32_t> r1, r2;
    if (!generate(prompt, n_gen, params, r1) || !generate(prompt, n_gen, params, r2)) {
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

bool QumaEngine::debug_bisect_pf64(const std::vector<int32_t> & prompt) {
    if (!initialized_ || prompt.empty() || !has_prefill_kernels_) {
        std::fprintf(stderr, "[PF64-BISECT] Engine not initialized or PF64 kernels missing.\n");
        return false;
    }

    const int N_full = std::min<int>((int) prompt.size(), MAX_PREFILL_N);
    const GraphHandle direct{};

    auto max_diff_vec = [](const float * a, const float * b, size_t cnt, size_t * bad_idx = nullptr) -> float {
        float mx = 0.0f;
        size_t bi = 0;
        for (size_t i = 0; i < cnt; ++i) {
            const float d = std::fabs(a[i] - b[i]);
            if (d > mx || std::isnan(d)) { mx = d; bi = i; if (std::isnan(d)) break; }
        }
        if (bad_idx) *bad_idx = bi;
        return mx;
    };

    auto prep_inputs = [&](int N, std::vector<float> & emb, std::vector<float> & ple, std::vector<int32_t> & pos) {
        emb.assign((size_t) N * 2048, 0.0f);
        ple.assign((size_t) N * 2048, 0.0f);
        pos.resize((size_t) N);
        for (int t = 0; t < N; ++t) {
            pos[t] = t;
            model_.read_tok_embd(prompt[t], emb.data() + (size_t) t * 2048);
        }
        ple_.read_batch_ple(model_.hdr, prompt.data(), N, -1, -1, ple.data(), nullptr);
    };

    // Helper: run one layer L sequentially for a single token t (kv_pos = t) on d_res_hc_
    auto run_seq_layer_tok = [&](int L, int t, const float * ple_t) -> bool {
        const auto & lw = model_.layers[L];
        const int32_t cur_kv = t;
        if (!backend_->copy_h2d(d_ple_emb_, ple_t, 2048 * sizeof(float)) ||
            !backend_->copy_h2d(d_pos_,     &t,    sizeof(int32_t)) ||
            !backend_->copy_h2d(d_kv_len_,  &cur_kv, sizeof(int32_t))) return false;
        if (lw.has_ple) {
            QumaQuantF16Args qp{ d_ple_emb_, d_x_f16_, d_x_sc_, 2048u, 32u, 1u, 0u };
            QumaDenseW4Args  pk{ lw.ple_key.qs_va, lw.ple_key.sc_va, d_x_f16_, d_x_sc_, d_ple_key_, 8192u, 2048u, 0u, 0u };
            QumaDenseW4Args  pv{ lw.ple_value.qs_va, lw.ple_value.sc_va, d_x_f16_, d_x_sc_, d_ple_val_, 2048u, 2048u, 0u, 0u };
            QumaPleGateNormArgs pg{ d_ple_key_, d_ple_val_, d_res_hc_, lw.ple_norm_key, lw.ple_norm_query,
                                    lw.ple_norm_conv, d_ple_gated_, d_ple_cin_, model_.hdr.rms_eps, 1u };
            QumaPleConvArgs pc{ d_res_hc_, d_ple_gated_, d_ple_cin_, lw.ple_conv1d, d_ple_conv_, 0ULL, 1u, 0u };
            if (!emit(direct, k_.quant_f16_g32, 8u, 1u, 1u, 256u, 1u, 1u, qp) ||
                !emit(direct, k_.dense_w4_g32[1], 128u, 1u, 1u, 64u, 1u, 1u, pk) ||
                !emit(direct, k_.dense_w4_g32[1], 32u, 1u, 1u, 64u, 1u, 1u, pv) ||
                !emit(direct, k_.ple_gate_norm, 4u, 1u, 1u, 256u, 1u, 1u, pg) ||
                !emit(direct, k_.ple_conv, 32u, 1u, 1u, 256u, 1u, 1u, pc)) return false;
        }
        if (!enqueue_hc_mix(direct, d_res_hc_, lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up, lw.hc_attn_inject, 1)) return false;
        QumaQuantF16Args qa{ d_mixed_, d_x_f16_, d_x_sc_, 2048u, 32u, 1u, 0u };
        if (!emit(direct, k_.quant_f16_g32, 8u, 1u, 1u, 256u, 1u, 1u, qa)) return false;
        if (!lw.is_full_attn) {
            const int gi = gdn_idx_[L];
            QumaDenseW4Args qkvz{ lw.gdn_qkvz.qs_va, lw.gdn_qkvz.sc_va, d_x_f16_, d_x_sc_, d_qkvz_, 12288u, 2048u, 0u, 1u };
            QumaGdnBaFusedArgs ba{ lw.gdn_ba, d_mixed_, lw.gdn_a, lw.gdn_dt_bias, d_ba_, 2048u, 1u };
            QumaGdnConvArgs gc{ d_qkvz_, lw.gdn_conv1d, d_gdn_conv_[gi], d_conv_out_, 0ULL, 0ULL, 1u, 1u, model_.hdr.rms_eps, 0u };
            QumaGdnRecArgs  gr{ d_conv_out_, d_ba_, lw.gdn_a, lw.gdn_dt_bias, d_gdn_ssm_[gi], d_attn_tmp_, 0ULL, 0ULL, model_.hdr.rms_eps, 1u, 1u, 0u };
            QumaGdnNormGatedArgs gn{ d_attn_tmp_, d_qkvz_, lw.gdn_norm, d_attn_o_, model_.hdr.rms_eps, 1u };
            QumaQuantF16Args qo{ d_attn_o_, d_x_f16_, d_x_sc_, 4096u, 32u, 1u, 0u };
            QumaDenseW4Args  go{ lw.gdn_out.qs_va, lw.gdn_out.sc_va, d_x_f16_, d_x_sc_, d_block_out_, 2048u, 4096u, 0u, 1u };
            if (!emit(direct, k_.dense_w4_g32[1], 192u, 1u, 1u, 64u, 1u, 1u, qkvz) ||
                !emit(direct, k_.gdn_ba_fused, 1u, 64u, 1u, 64u, 1u, 1u, ba) ||
                !emit(direct, k_.gdn_conv, 64u, 1u, 1u, 128u, 1u, 1u, gc) ||
                !emit(direct, k_.gdn_rec_seq, 32u, 16u, 1u, 64u, 1u, 1u, gr) ||
                !emit(direct, k_.gdn_norm_gated, 32u, 1u, 1u, 128u, 1u, 1u, gn) ||
                !emit(direct, k_.quant_f16_g32, 16u, 1u, 1u, 256u, 1u, 1u, qo) ||
                !emit(direct, k_.dense_w4_g32[1], 32u, 1u, 1u, 64u, 1u, 1u, go)) return false;
        } else {
            const int ai = attn_idx_[L];
            QumaDenseW4Args qkv{ lw.attn_qkv.qs_va, lw.attn_qkv.sc_va, d_x_f16_, d_x_sc_, d_qkvz_, 9216u, 2048u, 0u, 1u };
            QumaQsaPrepArgs qp{ d_qkvz_, lw.attn_q_norm, lw.attn_k_norm, d_pos_, d_kv_len_, d_attn_tmp_,
                                d_kv_k_[ai], d_kv_v_[ai], model_.hdr.rms_eps, model_.hdr.rope_theta, 1u, 0u };
            QumaQsaGqaArgs  gqa{ d_attn_tmp_, d_qkvz_, d_kv_k_[ai], d_kv_v_[ai], 0ULL, d_kv_len_, d_attn_o_, 1u, 0u };
            QumaQuantF16Args qo{ d_attn_o_, d_x_f16_, d_x_sc_, 4096u, 32u, 1u, 0u };
            QumaDenseW4Args  ao{ lw.attn_o.qs_va, lw.attn_o.sc_va, d_x_f16_, d_x_sc_, d_block_out_, 2048u, 4096u, 0u, 1u };
            if (!emit(direct, k_.dense_w4_g32[1], 144u, 1u, 1u, 64u, 1u, 1u, qkv) ||
                !emit(direct, k_.qsa_prep_rope_kv, 18u, 1u, 1u, 256u, 1u, 1u, qp) ||
                !emit(direct, k_.qsa_gqa_gated, 4u, 1u, 1u, 256u, 1u, 1u, gqa) ||
                !emit(direct, k_.quant_f16_g32, 16u, 1u, 1u, 256u, 1u, 1u, qo) ||
                !emit(direct, k_.dense_w4_g32[1], 32u, 1u, 1u, 64u, 1u, 1u, ao)) return false;
        }
        QumaHcPostArgs hp{ d_res_hc_, d_block_out_, d_hc_inj_, 1u, 0u };
        if (!emit(direct, k_.hc_post, 8u, 1u, 1u, 64u, 1u, 1u, hp)) return false;
        if (!enqueue_hc_mix(direct, d_res_hc_, lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up, lw.hc_ffn_inject, 1)) return false;
        if (!enqueue_moe_and_shexp(direct, lw, 1)) return false;
        return backend_->sync();
    };

    // Helper: run one layer L in PF64 mode for N tokens on pf_res_hc_
    auto run_pf_layer = [&](int L, int N) -> bool {
        const auto & lw = model_.layers[L];
        const uint32_t nt_blks = ((uint32_t) N + 7u) / 8u;
        if (lw.has_ple) {
            QumaQuantF16Args qp{ pf_ple_emb_, pf_x_f16_, pf_x_sc_, 2048u, 32u, (uint32_t) N, 0u };
            QumaPrefillDenseArgs pk{ lw.ple_key.qs_va, lw.ple_key.sc_va, pf_x_f16_, pf_x_sc_, pf_ple_key_, 8192u, 2048u, (uint32_t) N, 0u };
            QumaPrefillDenseArgs pv{ lw.ple_value.qs_va, lw.ple_value.sc_va, pf_x_f16_, pf_x_sc_, pf_ple_val_, 2048u, 2048u, (uint32_t) N, 0u };
            QumaPleGateNormArgs pg{ pf_ple_key_, pf_ple_val_, pf_res_hc_, lw.ple_norm_key, lw.ple_norm_query,
                                    lw.ple_norm_conv, pf_ple_gated_, pf_ple_cin_, model_.hdr.rms_eps, (uint32_t) N };
            QumaPleConvArgs pc{ pf_res_hc_, pf_ple_gated_, pf_ple_cin_, lw.ple_conv1d, d_ple_conv_, 0ULL, (uint32_t) N, 0u };
            if (!emit(direct, k_.quant_f16_g32, 8u, (uint32_t) N, 1u, 256u, 1u, 1u, qp) ||
                !emit(direct, k_.dense_w4_g32_pf, nt_blks, 128u, 1u, 64u, 1u, 1u, pk) ||
                !emit(direct, k_.dense_w4_g32_pf, nt_blks, 32u, 1u, 64u, 1u, 1u, pv) ||
                !emit(direct, k_.ple_gate_norm, 4u, (uint32_t) N, 1u, 256u, 1u, 1u, pg) ||
                !emit(direct, k_.ple_conv, 32u, 1u, 1u, 256u, 1u, 1u, pc)) return false;
        }
        if (!enqueue_hc_mix_pf(direct, pf_res_hc_, lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up, lw.hc_attn_inject, N)) return false;
        QumaQuantF16Args qa{ pf_mixed_, pf_x_f16_, pf_x_sc_, 2048u, 32u, (uint32_t) N, 0u };
        if (!emit(direct, k_.quant_f16_g32, 8u, (uint32_t) N, 1u, 256u, 1u, 1u, qa)) return false;
        if (!lw.is_full_attn) {
            const int gi = gdn_idx_[L];
            QumaPrefillDenseArgs qkvz{ lw.gdn_qkvz.qs_va, lw.gdn_qkvz.sc_va, pf_x_f16_, pf_x_sc_, pf_qkvz_, 12288u, 2048u, (uint32_t) N, 0u };
            QumaGdnBaFusedArgs ba{ lw.gdn_ba, pf_mixed_, lw.gdn_a, lw.gdn_dt_bias, pf_ba_, 2048u, (uint32_t) N };
            QumaGdnConvArgs gc{ pf_qkvz_, lw.gdn_conv1d, d_gdn_conv_[gi], pf_conv_out_, 0ULL, 0ULL, (uint32_t) N, 1u, model_.hdr.rms_eps, 0u };
            QumaGdnRecArgs  gr{ pf_conv_out_, pf_ba_, lw.gdn_a, lw.gdn_dt_bias, d_gdn_ssm_[gi], pf_attn_tmp_, 0ULL, 0ULL, model_.hdr.rms_eps, (uint32_t) N, 1u, 0u };
            QumaGdnNormGatedArgs gn{ pf_attn_tmp_, pf_qkvz_, lw.gdn_norm, pf_attn_o_, model_.hdr.rms_eps, (uint32_t) N };
            QumaQuantF16Args qo{ pf_attn_o_, pf_x_f16_, pf_x_sc_, 4096u, 32u, (uint32_t) N, 0u };
            QumaPrefillDenseArgs go{ lw.gdn_out.qs_va, lw.gdn_out.sc_va, pf_x_f16_, pf_x_sc_, pf_block_out_, 2048u, 4096u, (uint32_t) N, 0u };
            if (!emit(direct, k_.dense_w4_g32_pf, nt_blks, 192u, 1u, 64u, 1u, 1u, qkvz) ||
                !emit(direct, k_.gdn_ba_fused, nt_blks, 64u, 1u, 64u, 1u, 1u, ba) ||
                !emit(direct, k_.gdn_conv, 64u, 1u, 1u, 128u, 1u, 1u, gc) ||
                !emit(direct, k_.gdn_rec_seq, 32u, 16u, 1u, 64u, 1u, 1u, gr) ||
                !emit(direct, k_.gdn_norm_gated, 32u, (uint32_t) N, 1u, 128u, 1u, 1u, gn) ||
                !emit(direct, k_.quant_f16_g32, 16u, (uint32_t) N, 1u, 256u, 1u, 1u, qo) ||
                !emit(direct, k_.dense_w4_g32_pf, nt_blks, 32u, 1u, 64u, 1u, 1u, go)) return false;
        } else {
            const int ai = attn_idx_[L];
            QumaPrefillDenseArgs qkv{ lw.attn_qkv.qs_va, lw.attn_qkv.sc_va, pf_x_f16_, pf_x_sc_, pf_qkvz_, 9216u, 2048u, (uint32_t) N, 0u };
            QumaQsaPrepArgs qp{ pf_qkvz_, lw.attn_q_norm, lw.attn_k_norm, pf_pos_, d_kv_len_, pf_attn_tmp_,
                                d_kv_k_[ai], d_kv_v_[ai], model_.hdr.rms_eps, model_.hdr.rope_theta, (uint32_t) N, 0u };
            QumaQsaGqaArgs  gqa{ pf_attn_tmp_, pf_qkvz_, d_kv_k_[ai], d_kv_v_[ai], 0ULL, d_kv_len_, pf_attn_o_, (uint32_t) N, 0u };
            QumaQuantF16Args qo{ pf_attn_o_, pf_x_f16_, pf_x_sc_, 4096u, 32u, (uint32_t) N, 0u };
            QumaPrefillDenseArgs ao{ lw.attn_o.qs_va, lw.attn_o.sc_va, pf_x_f16_, pf_x_sc_, pf_block_out_, 2048u, 4096u, (uint32_t) N, 0u };
            if (!emit(direct, k_.dense_w4_g32_pf, nt_blks, 144u, 1u, 64u, 1u, 1u, qkv) ||
                !emit(direct, k_.qsa_prep_rope_kv, 18u, (uint32_t) N, 1u, 256u, 1u, 1u, qp) ||
                !emit(direct, k_.qsa_fa2_pf, ((uint32_t) N + 1u) / 2u, 4u, 1u, 256u, 1u, 1u, gqa) ||
                !emit(direct, k_.quant_f16_g32, 16u, (uint32_t) N, 1u, 256u, 1u, 1u, qo) ||
                !emit(direct, k_.dense_w4_g32_pf, nt_blks, 32u, 1u, 64u, 1u, 1u, ao)) return false;
        }
        QumaHcPostArgs hp{ pf_res_hc_, pf_block_out_, pf_hc_inj_, (uint32_t) N, 0u };
        if (!emit(direct, k_.hc_post, 8u, (uint32_t) N, 1u, 64u, 1u, 1u, hp)) return false;
        if (!enqueue_hc_mix_pf(direct, pf_res_hc_, lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up, lw.hc_ffn_inject, N)) return false;
        if (!enqueue_moe_and_shexp_pf(direct, lw, N)) return false;
        return backend_->sync();
    };

    std::printf("\n=== [PF64-BISECT] Starting Surgical PF64 vs SEQ(N=1) Bisection (prompt=%zu, N_test=%d) ===\n",
                prompt.size(), N_full);

    // ------------------------------------------------------------------------
    // TEST 0: Does enqueue_prefill_chunk_body(N=8) match SEQ(N=1 x 8)?
    //         (Never tested before because prefill() fell back for prompt<=8!)
    // ------------------------------------------------------------------------
    if (N_full >= 8) {
        const int N8 = 8;
        std::vector<float> emb8, ple8; std::vector<int32_t> pos8;
        prep_inputs(N8, emb8, ple8, pos8);
        std::vector<float> seq_hc8((size_t) N8 * 8192), pf_hc8((size_t) N8 * 8192);
        if (!reset_state()) return false;
        for (int t = 0; t < N8; ++t) {
            if (!forward_step(&prompt[t], 1, false, nullptr, nullptr, nullptr, false)) return false;
            if (!backend_->copy_d2h(seq_hc8.data() + (size_t) t * 8192, d_res_hc_, 8192 * sizeof(float))) return false;
        }
        if (!reset_state()) return false;
        const int32_t zero_kv = 0;
        if (!backend_->copy_h2d(pf_embd_,    emb8.data(), (size_t) N8 * 2048 * sizeof(float)) ||
            !backend_->copy_h2d(pf_ple_emb_, ple8.data(), (size_t) N8 * 2048 * sizeof(float)) ||
            !backend_->copy_h2d(pf_pos_,     pos8.data(), (size_t) N8 * sizeof(int32_t)) ||
            !backend_->copy_h2d(d_kv_len_,   &zero_kv,    sizeof(int32_t)) ||
            !enqueue_prefill_chunk_body(direct, N8, false) || !backend_->sync() ||
            !backend_->copy_d2h(pf_hc8.data(), pf_res_hc_, (size_t) N8 * 8192 * sizeof(float))) return false;
        float mx8 = 0.0f;
        std::printf("[PF64-BISECT] TEST 0: PF64(N=8, nt_blks=1) vs SEQ(N=1x8) final res_hc per-token max_diff:");
        for (int t = 0; t < N8; ++t) {
            const float d = max_diff_vec(seq_hc8.data() + (size_t) t * 8192, pf_hc8.data() + (size_t) t * 8192, 8192);
            if (d > mx8) mx8 = d;
            std::printf(" t%d=%.2e", t, d);
        }
        std::printf(" -> %s\n", (mx8 <= 1e-4f) ? "PASS (nt_blks=1 CLEAN!)" : "FAIL (EVEN N=8 DIVERGES!)");
    }

    // ------------------------------------------------------------------------
    // TEST 1: Layer-by-Layer Bisect at N = min(N_full, 16) (captures L_bad!)
    // ------------------------------------------------------------------------
    const int N = std::min(N_full, 16);
    std::vector<float> emb, ple; std::vector<int32_t> pos;
    prep_inputs(N, emb, ple, pos);

    // Run SEQ layer-by-layer and store res_hc[N, 8192] after every layer L=0..39
    std::vector<float> cur_seq_hc((size_t) N * 8192);
    for (int t = 0; t < N; ++t) {
        for (int s = 0; s < 4; ++s) {
            std::memcpy(cur_seq_hc.data() + ((size_t) t * 4 + s) * 2048,
                        emb.data() + (size_t) t * 2048, 2048 * sizeof(float));
        }
    }
    std::vector<std::vector<float>> seq_after_L(N_LAYERS);
    if (!reset_state()) return false;
    for (int L = 0; L < N_LAYERS; ++L) {
        for (int t = 0; t < N; ++t) {
            if (!backend_->copy_h2d(d_res_hc_, cur_seq_hc.data() + (size_t) t * 8192, 8192 * sizeof(float))) return false;
            if (!run_seq_layer_tok(L, t, ple.data() + (size_t) t * 2048)) return false;
            if (!backend_->copy_d2h(cur_seq_hc.data() + (size_t) t * 8192, d_res_hc_, 8192 * sizeof(float))) return false;
        }
        seq_after_L[L] = cur_seq_hc;
    }

    // Now run PF64 layer-by-layer from clean state and find FIRST diverging layer L_bad!
    if (!reset_state()) return false;
    const int32_t zero_kv = 0;
    if (!backend_->copy_h2d(pf_embd_,    emb.data(), (size_t) N * 2048 * sizeof(float)) ||
        !backend_->copy_h2d(pf_ple_emb_, ple.data(), (size_t) N * 2048 * sizeof(float)) ||
        !backend_->copy_h2d(pf_pos_,     pos.data(), (size_t) N * sizeof(int32_t)) ||
        !backend_->copy_h2d(d_kv_len_,   &zero_kv,   sizeof(int32_t))) return false;
    QumaHcInitArgs init_a{ pf_embd_, pf_res_hc_, (uint32_t) N, 0u };
    if (!emit(direct, k_.hc_init, 8u, (uint32_t) N, 1u, 64u, 1u, 1u, init_a) || !backend_->sync()) return false;

    std::vector<float> pf_hc((size_t) N * 8192);
    int L_bad = -1;
    for (int L = 0; L < N_LAYERS; ++L) {
        if (!run_pf_layer(L, N)) return false;
        if (!backend_->copy_d2h(pf_hc.data(), pf_res_hc_, (size_t) N * 8192 * sizeof(float))) return false;
        float mx_all = 0.0f;
        int   bad_t  = -1;
        for (int t = 0; t < N; ++t) {
            const float d = max_diff_vec(seq_after_L[L].data() + (size_t) t * 8192,
                                         pf_hc.data() + (size_t) t * 8192, 8192);
            if (d > mx_all || std::isnan(d)) { mx_all = d; bad_t = t; }
        }
        const float d0 = max_diff_vec(seq_after_L[L].data(), pf_hc.data(), 8192);
        const float d7 = max_diff_vec(seq_after_L[L].data() + (size_t) std::min(7, N - 1) * 8192,
                                      pf_hc.data() + (size_t) std::min(7, N - 1) * 8192, 8192);
        const float d8 = max_diff_vec(seq_after_L[L].data() + (size_t) std::min(8, N - 1) * 8192,
                                      pf_hc.data() + (size_t) std::min(8, N - 1) * 8192, 8192);
        const float dn = max_diff_vec(seq_after_L[L].data() + (size_t)(N - 1) * 8192,
                                      pf_hc.data() + (size_t)(N - 1) * 8192, 8192);
        if (mx_all > 1e-4f || std::isnan(mx_all) || L < 4) {
            std::printf("[PF64-BISECT] L%02d (%s%s, gu=%u dn=%u): max=%.3e(t=%d) | t0=%.2e t7=%.2e t8=%.2e t%d=%.2e\n",
                        L, model_.layers[L].is_full_attn ? "QSA" : "GDN",
                        model_.layers[L].has_ple ? "+PLE" : "",
                        model_.layers[L].moe_gu.dtype, model_.layers[L].moe_dn.dtype,
                        mx_all, bad_t, d0, d7, d8, N - 1, dn);
        }
        if (L_bad < 0 && (mx_all > 1e-4f || std::isnan(mx_all))) {
            L_bad = L;
            break;
        }
    }
    if (L_bad < 0) {
        std::printf("[PF64-BISECT] All 40 layers matched (<=1e-4) at N=%d! Checking run_prefill_last_head...\n", N);
        return true;
    }

    // ------------------------------------------------------------------------
    // TEST 2: Surgical Sub-Op Bisect inside FIRST diverging layer L_bad!
    //         Both SEQ and PF64 start from identical clean entry res_hc & layer state.
    // ------------------------------------------------------------------------
    std::printf("[PF64-BISECT] === Sub-Op Surgical Bisect inside L%02d (N=%d) ===\n", L_bad, N);
    const auto & lw = model_.layers[L_bad];
    std::vector<float> entry_hc((size_t) N * 8192);
    if (L_bad == 0) {
        for (int t = 0; t < N; ++t)
            for (int s = 0; s < 4; ++s)
                std::memcpy(entry_hc.data() + ((size_t) t * 4 + s) * 2048,
                            emb.data() + (size_t) t * 2048, 2048 * sizeof(float));
    } else {
        entry_hc = seq_after_L[L_bad - 1];
    }

    auto report_cmp = [&](const char * tag, const std::vector<float> & ref, const std::vector<float> & got, int cols) {
        float mx = 0.0f; int bt = 0; size_t bc = 0;
        for (int t = 0; t < N; ++t) {
            size_t c = 0;
            const float d = max_diff_vec(ref.data() + (size_t) t * cols, got.data() + (size_t) t * cols, (size_t) cols, &c);
            if (d > mx || std::isnan(d)) { mx = d; bt = t; bc = c; }
        }
        const float d0 = max_diff_vec(ref.data(), got.data(), (size_t) cols);
        const float d7 = max_diff_vec(ref.data() + (size_t) std::min(7, N - 1) * cols,
                                      got.data() + (size_t) std::min(7, N - 1) * cols, (size_t) cols);
        const float d8 = max_diff_vec(ref.data() + (size_t) std::min(8, N - 1) * cols,
                                      got.data() + (size_t) std::min(8, N - 1) * cols, (size_t) cols);
        const float dn = max_diff_vec(ref.data() + (size_t)(N - 1) * cols,
                                      got.data() + (size_t)(N - 1) * cols, (size_t) cols);
        std::printf("  %-22s: max=%.3e (t=%2d c=%4zu seq=%+.5f pf=%+.5f) | t0=%.2e t7=%.2e t8=%.2e t%d=%.2e%s\n",
                    tag, mx, bt, bc,
                    ref[(size_t) bt * cols + bc], got[(size_t) bt * cols + bc],
                    d0, d7, d8, N - 1, dn, (mx > 1e-4f || std::isnan(mx)) ? "  <-- DIVERGED!" : "");
    };

    // Capture all SEQ intermediates for L_bad from zeroed L_bad state (entry_hc already matches exact prefix!)
    if (!reset_state()) return false;
    std::vector<float> s_ple_key((size_t) N * 8192), s_ple_val((size_t) N * 2048), s_hc_ple((size_t) N * 8192);
    std::vector<float> s_axn((size_t) N * 8192), s_adown((size_t) N * 256), s_ainj((size_t) N * 4), s_amix((size_t) N * 2048);
    std::vector<float> s_qkvz((size_t) N * (lw.is_full_attn ? 9216 : 12288));
    std::vector<float> s_ba((size_t) N * 64), s_conv((size_t) N * 8192);
    std::vector<float> s_atmp((size_t) N * 4096), s_ao((size_t) N * 4096), s_bo1((size_t) N * 2048), s_hc_mid((size_t) N * 8192);
    std::vector<float> s_fxn((size_t) N * 8192), s_fdown((size_t) N * 256), s_finj((size_t) N * 4), s_fmix((size_t) N * 2048);
    std::vector<float> s_rlog((size_t) N * 256);
    std::vector<int32_t> s_top_e((size_t) N * 8);
    std::vector<float> s_top_w((size_t) N * 8);
    std::vector<float> s_hmid((size_t) N * 8 * 512), s_mpair((size_t) N * 8 * 2048), s_bo2((size_t) N * 2048);
    std::vector<float> s_shgu((size_t) N * 1024), s_sho((size_t) N * 2048), s_hc_end((size_t) N * 8192);
    std::vector<float> tmp_sk(16 * 1024);

    for (int t = 0; t < N; ++t) {
        const int32_t cur_kv = t;
        if (!backend_->copy_h2d(d_res_hc_,  entry_hc.data() + (size_t) t * 8192, 8192 * sizeof(float)) ||
            !backend_->copy_h2d(d_ple_emb_, ple.data() + (size_t) t * 2048,      2048 * sizeof(float)) ||
            !backend_->copy_h2d(d_pos_,     &t,                                  sizeof(int32_t)) ||
            !backend_->copy_h2d(d_kv_len_,  &cur_kv,                             sizeof(int32_t))) return false;
        if (lw.has_ple) {
            QumaQuantF16Args qp{ d_ple_emb_, d_x_f16_, d_x_sc_, 2048u, 32u, 1u, 0u };
            QumaDenseW4Args  pk{ lw.ple_key.qs_va, lw.ple_key.sc_va, d_x_f16_, d_x_sc_, d_ple_key_, 8192u, 2048u, 0u, 0u };
            QumaDenseW4Args  pv{ lw.ple_value.qs_va, lw.ple_value.sc_va, d_x_f16_, d_x_sc_, d_ple_val_, 2048u, 2048u, 0u, 0u };
            QumaPleGateNormArgs pg{ d_ple_key_, d_ple_val_, d_res_hc_, lw.ple_norm_key, lw.ple_norm_query,
                                    lw.ple_norm_conv, d_ple_gated_, d_ple_cin_, model_.hdr.rms_eps, 1u };
            QumaPleConvArgs pc{ d_res_hc_, d_ple_gated_, d_ple_cin_, lw.ple_conv1d, d_ple_conv_, 0ULL, 1u, 0u };
            if (!emit(direct, k_.quant_f16_g32, 8u, 1u, 1u, 256u, 1u, 1u, qp) ||
                !emit(direct, k_.dense_w4_g32[1], 128u, 1u, 1u, 64u, 1u, 1u, pk) ||
                !emit(direct, k_.dense_w4_g32[1], 32u, 1u, 1u, 64u, 1u, 1u, pv) ||
                !emit(direct, k_.ple_gate_norm, 4u, 1u, 1u, 256u, 1u, 1u, pg) ||
                !emit(direct, k_.ple_conv, 32u, 1u, 1u, 256u, 1u, 1u, pc) || !backend_->sync()) return false;
            backend_->copy_d2h(s_ple_key.data() + (size_t) t * 8192, d_ple_key_, 8192 * sizeof(float));
            backend_->copy_d2h(s_ple_val.data() + (size_t) t * 2048, d_ple_val_, 2048 * sizeof(float));
            backend_->copy_d2h(s_hc_ple.data()  + (size_t) t * 8192, d_res_hc_,  8192 * sizeof(float));
        }
        // Attn HC
        if (!enqueue_hc_mix(direct, d_res_hc_, lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up, lw.hc_attn_inject, 1) || !backend_->sync()) return false;
        backend_->copy_d2h(s_axn.data()  + (size_t) t * 8192, d_xn_,     8192 * sizeof(float));
        backend_->copy_d2h(s_ainj.data() + (size_t) t * 4,    d_hc_inj_, 4    * sizeof(float));
        backend_->copy_d2h(s_amix.data() + (size_t) t * 2048, d_mixed_,  2048 * sizeof(float));
        backend_->copy_d2h(tmp_sk.data(), d_splitk_buf_, 16 * 256 * sizeof(float));
        for (int c = 0; c < 256; ++c) { float sm = 0.0f; for (int sk = 0; sk < 16; ++sk) sm += tmp_sk[sk * 256 + c]; s_adown[(size_t) t * 256 + c] = sm; }

        QumaQuantF16Args qa{ d_mixed_, d_x_f16_, d_x_sc_, 2048u, 32u, 1u, 0u };
        if (!emit(direct, k_.quant_f16_g32, 8u, 1u, 1u, 256u, 1u, 1u, qa)) return false;
        if (!lw.is_full_attn) {
            const int gi = gdn_idx_[L_bad];
            QumaDenseW4Args qkvz{ lw.gdn_qkvz.qs_va, lw.gdn_qkvz.sc_va, d_x_f16_, d_x_sc_, d_qkvz_, 12288u, 2048u, 0u, 1u };
            QumaGdnBaFusedArgs ba{ lw.gdn_ba, d_mixed_, lw.gdn_a, lw.gdn_dt_bias, d_ba_, 2048u, 1u };
            QumaGdnConvArgs gc{ d_qkvz_, lw.gdn_conv1d, d_gdn_conv_[gi], d_conv_out_, 0ULL, 0ULL, 1u, 1u, model_.hdr.rms_eps, 0u };
            QumaGdnRecArgs  gr{ d_conv_out_, d_ba_, lw.gdn_a, lw.gdn_dt_bias, d_gdn_ssm_[gi], d_attn_tmp_, 0ULL, 0ULL, model_.hdr.rms_eps, 1u, 1u, 0u };
            QumaGdnNormGatedArgs gn{ d_attn_tmp_, d_qkvz_, lw.gdn_norm, d_attn_o_, model_.hdr.rms_eps, 1u };
            QumaQuantF16Args qo{ d_attn_o_, d_x_f16_, d_x_sc_, 4096u, 32u, 1u, 0u };
            QumaDenseW4Args  go{ lw.gdn_out.qs_va, lw.gdn_out.sc_va, d_x_f16_, d_x_sc_, d_block_out_, 2048u, 4096u, 0u, 1u };
            if (!emit(direct, k_.dense_w4_g32[1], 192u, 1u, 1u, 64u, 1u, 1u, qkvz) ||
                !emit(direct, k_.gdn_ba_fused, 1u, 64u, 1u, 64u, 1u, 1u, ba) ||
                !emit(direct, k_.gdn_conv, 64u, 1u, 1u, 128u, 1u, 1u, gc) ||
                !emit(direct, k_.gdn_rec_seq, 32u, 16u, 1u, 64u, 1u, 1u, gr) ||
                !emit(direct, k_.gdn_norm_gated, 32u, 1u, 1u, 128u, 1u, 1u, gn) ||
                !emit(direct, k_.quant_f16_g32, 16u, 1u, 1u, 256u, 1u, 1u, qo) ||
                !emit(direct, k_.dense_w4_g32[1], 32u, 1u, 1u, 64u, 1u, 1u, go) || !backend_->sync()) return false;
            backend_->copy_d2h(s_qkvz.data() + (size_t) t * 12288, d_qkvz_,     12288 * sizeof(float));
            backend_->copy_d2h(s_ba.data()   + (size_t) t * 64,    d_ba_,       64    * sizeof(float));
            backend_->copy_d2h(s_conv.data() + (size_t) t * 8192,  d_conv_out_, 8192  * sizeof(float));
            backend_->copy_d2h(s_atmp.data() + (size_t) t * 4096,  d_attn_tmp_, 4096  * sizeof(float));
            backend_->copy_d2h(s_ao.data()   + (size_t) t * 4096,  d_attn_o_,   4096  * sizeof(float));
            backend_->copy_d2h(s_bo1.data()  + (size_t) t * 2048,  d_block_out_,2048  * sizeof(float));
        } else {
            const int ai = attn_idx_[L_bad];
            QumaDenseW4Args qkv{ lw.attn_qkv.qs_va, lw.attn_qkv.sc_va, d_x_f16_, d_x_sc_, d_qkvz_, 9216u, 2048u, 0u, 1u };
            QumaQsaPrepArgs qp{ d_qkvz_, lw.attn_q_norm, lw.attn_k_norm, d_pos_, d_kv_len_, d_attn_tmp_,
                                d_kv_k_[ai], d_kv_v_[ai], model_.hdr.rms_eps, model_.hdr.rope_theta, 1u, 0u };
            QumaQsaGqaArgs  gqa{ d_attn_tmp_, d_qkvz_, d_kv_k_[ai], d_kv_v_[ai], 0ULL, d_kv_len_, d_attn_o_, 1u, 0u };
            QumaQuantF16Args qo{ d_attn_o_, d_x_f16_, d_x_sc_, 4096u, 32u, 1u, 0u };
            QumaDenseW4Args  ao{ lw.attn_o.qs_va, lw.attn_o.sc_va, d_x_f16_, d_x_sc_, d_block_out_, 2048u, 4096u, 0u, 1u };
            if (!emit(direct, k_.dense_w4_g32[1], 144u, 1u, 1u, 64u, 1u, 1u, qkv) ||
                !emit(direct, k_.qsa_prep_rope_kv, 18u, 1u, 1u, 256u, 1u, 1u, qp) ||
                !emit(direct, k_.qsa_gqa_gated, 4u, 1u, 1u, 256u, 1u, 1u, gqa) ||
                !emit(direct, k_.quant_f16_g32, 16u, 1u, 1u, 256u, 1u, 1u, qo) ||
                !emit(direct, k_.dense_w4_g32[1], 32u, 1u, 1u, 64u, 1u, 1u, ao) || !backend_->sync()) return false;
            backend_->copy_d2h(s_qkvz.data() + (size_t) t * 9216, d_qkvz_,     9216 * sizeof(float));
            backend_->copy_d2h(s_atmp.data() + (size_t) t * 4096, d_attn_tmp_, 4096 * sizeof(float));
            backend_->copy_d2h(s_ao.data()   + (size_t) t * 4096, d_attn_o_,   4096 * sizeof(float));
            backend_->copy_d2h(s_bo1.data()  + (size_t) t * 2048, d_block_out_,2048 * sizeof(float));
        }
        QumaHcPostArgs hp{ d_res_hc_, d_block_out_, d_hc_inj_, 1u, 0u };
        if (!emit(direct, k_.hc_post, 8u, 1u, 1u, 64u, 1u, 1u, hp) || !backend_->sync()) return false;
        backend_->copy_d2h(s_hc_mid.data() + (size_t) t * 8192, d_res_hc_, 8192 * sizeof(float));

        // FFN HC
        if (!enqueue_hc_mix(direct, d_res_hc_, lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up, lw.hc_ffn_inject, 1) || !backend_->sync()) return false;
        backend_->copy_d2h(s_fxn.data()  + (size_t) t * 8192, d_xn_,     8192 * sizeof(float));
        backend_->copy_d2h(s_finj.data() + (size_t) t * 4,    d_hc_inj_, 4    * sizeof(float));
        backend_->copy_d2h(s_fmix.data() + (size_t) t * 2048, d_mixed_,  2048 * sizeof(float));
        backend_->copy_d2h(tmp_sk.data(), d_splitk_buf_, 16 * 256 * sizeof(float));
        for (int c = 0; c < 256; ++c) { float sm = 0.0f; for (int sk = 0; sk < 16; ++sk) sm += tmp_sk[sk * 256 + c]; s_fdown[(size_t) t * 256 + c] = sm; }

        // Router + MoE + ShExp
        if (!enqueue_moe_and_shexp(direct, lw, 1) || !backend_->sync()) return false;
        backend_->copy_d2h(s_rlog.data()  + (size_t) t * 256,       d_router_l_,   256       * sizeof(float));
        backend_->copy_d2h(s_top_e.data() + (size_t) t * 8,         d_ue_,         8         * sizeof(int32_t));
        backend_->copy_d2h(s_top_w.data() + (size_t) t * 8,         d_pw_,         8         * sizeof(float));
        backend_->copy_d2h(s_hmid.data()  + (size_t) t * 8 * 512,   d_hmid_,       8 * 512   * sizeof(float));
        backend_->copy_d2h(s_mpair.data() + (size_t) t * 8 * 2048,  d_moe_pairs_,  8 * 2048  * sizeof(float));
        backend_->copy_d2h(s_bo2.data()   + (size_t) t * 2048,      d_block_out_,  2048      * sizeof(float));
        backend_->copy_d2h(tmp_sk.data(), d_splitk_buf_, 4 * 1024 * sizeof(float));
        for (int c = 0; c < 1024; ++c) { float sm = 0.0f; for (int sk = 0; sk < 4; ++sk) sm += tmp_sk[sk * 1024 + c]; s_shgu[(size_t) t * 1024 + c] = sm; }
        backend_->copy_d2h(s_sho.data()   + (size_t) t * 2048,      d_shexp_o_,    2048      * sizeof(float));
        backend_->copy_d2h(s_hc_end.data()+ (size_t) t * 8192,      d_res_hc_,     8192      * sizeof(float));
    }

    // Now run L_bad in PF64 mode from identical zeroed state + entry_hc, checking EVERY SINGLE SUB-OP!
    if (!reset_state()) return false;
    if (!backend_->copy_h2d(pf_res_hc_,  entry_hc.data(), (size_t) N * 8192 * sizeof(float)) ||
        !backend_->copy_h2d(pf_ple_emb_, ple.data(),      (size_t) N * 2048 * sizeof(float)) ||
        !backend_->copy_h2d(pf_pos_,     pos.data(),      (size_t) N * sizeof(int32_t)) ||
        !backend_->copy_h2d(d_kv_len_,   &zero_kv,        sizeof(int32_t))) return false;

    const uint32_t nt_blks  = ((uint32_t) N + 7u) / 8u;
    const uint32_t max_uniq = std::min<uint32_t>((uint32_t) N * 8u, 256u);
    auto read_pf = [&](uint64_t va, size_t cnt) -> std::vector<float> {
        std::vector<float> v(cnt);
        backend_->copy_d2h(v.data(), va, cnt * sizeof(float));
        return v;
    };

    if (lw.has_ple) {
        QumaQuantF16Args qp{ pf_ple_emb_, pf_x_f16_, pf_x_sc_, 2048u, 32u, (uint32_t) N, 0u };
        QumaPrefillDenseArgs pk{ lw.ple_key.qs_va, lw.ple_key.sc_va, pf_x_f16_, pf_x_sc_, pf_ple_key_, 8192u, 2048u, (uint32_t) N, 0u };
        QumaPrefillDenseArgs pv{ lw.ple_value.qs_va, lw.ple_value.sc_va, pf_x_f16_, pf_x_sc_, pf_ple_val_, 2048u, 2048u, (uint32_t) N, 0u };
        QumaPleGateNormArgs pg{ pf_ple_key_, pf_ple_val_, pf_res_hc_, lw.ple_norm_key, lw.ple_norm_query,
                                lw.ple_norm_conv, pf_ple_gated_, pf_ple_cin_, model_.hdr.rms_eps, (uint32_t) N };
        QumaPleConvArgs pc{ pf_res_hc_, pf_ple_gated_, pf_ple_cin_, lw.ple_conv1d, d_ple_conv_, 0ULL, (uint32_t) N, 0u };
        if (!emit(direct, k_.quant_f16_g32, 8u, (uint32_t) N, 1u, 256u, 1u, 1u, qp) ||
            !emit(direct, k_.dense_w4_g32_pf, nt_blks, 128u, 1u, 64u, 1u, 1u, pk) ||
            !emit(direct, k_.dense_w4_g32_pf, nt_blks, 32u, 1u, 64u, 1u, 1u, pv) ||
            !emit(direct, k_.ple_gate_norm, 4u, (uint32_t) N, 1u, 256u, 1u, 1u, pg) ||
            !emit(direct, k_.ple_conv, 32u, 1u, 1u, 256u, 1u, 1u, pc) || !backend_->sync()) return false;
        report_cmp("ple_key (dense_pf)", s_ple_key, read_pf(pf_ple_key_, (size_t) N * 8192), 8192);
        report_cmp("ple_val (dense_pf)", s_ple_val, read_pf(pf_ple_val_, (size_t) N * 2048), 2048);
        report_cmp("ple_conv (res_hc)",  s_hc_ple,  read_pf(pf_res_hc_,  (size_t) N * 8192), 8192);
    }

    // Attn HC
    if (!enqueue_hc_mix_pf(direct, pf_res_hc_, lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up, lw.hc_attn_inject, N) || !backend_->sync()) return false;
    report_cmp("attn.hc_norm (xn)",    s_axn,   read_pf(pf_xn_,         (size_t) N * 8192), 8192);
    report_cmp("attn.hc_down (pf)",    s_adown, read_pf(pf_splitk_buf_, (size_t) N * 256),  256);
    report_cmp("attn.hc_lo_red (inj)", s_ainj,  read_pf(pf_hc_inj_,     (size_t) N * 4),    4);
    report_cmp("attn.hc_up (mixed)",   s_amix,  read_pf(pf_mixed_,      (size_t) N * 2048), 2048);

    QumaQuantF16Args qa{ pf_mixed_, pf_x_f16_, pf_x_sc_, 2048u, 32u, (uint32_t) N, 0u };
    if (!emit(direct, k_.quant_f16_g32, 8u, (uint32_t) N, 1u, 256u, 1u, 1u, qa)) return false;
    if (!lw.is_full_attn) {
        const int gi = gdn_idx_[L_bad];
        QumaPrefillDenseArgs qkvz{ lw.gdn_qkvz.qs_va, lw.gdn_qkvz.sc_va, pf_x_f16_, pf_x_sc_, pf_qkvz_, 12288u, 2048u, (uint32_t) N, 0u };
        QumaGdnBaFusedArgs ba{ lw.gdn_ba, pf_mixed_, lw.gdn_a, lw.gdn_dt_bias, pf_ba_, 2048u, (uint32_t) N };
        QumaGdnConvArgs gc{ pf_qkvz_, lw.gdn_conv1d, d_gdn_conv_[gi], pf_conv_out_, 0ULL, 0ULL, (uint32_t) N, 1u, model_.hdr.rms_eps, 0u };
        QumaGdnRecArgs  gr{ pf_conv_out_, pf_ba_, lw.gdn_a, lw.gdn_dt_bias, d_gdn_ssm_[gi], pf_attn_tmp_, 0ULL, 0ULL, model_.hdr.rms_eps, (uint32_t) N, 1u, 0u };
        QumaGdnNormGatedArgs gn{ pf_attn_tmp_, pf_qkvz_, lw.gdn_norm, pf_attn_o_, model_.hdr.rms_eps, (uint32_t) N };
        QumaQuantF16Args qo{ pf_attn_o_, pf_x_f16_, pf_x_sc_, 4096u, 32u, (uint32_t) N, 0u };
        QumaPrefillDenseArgs go{ lw.gdn_out.qs_va, lw.gdn_out.sc_va, pf_x_f16_, pf_x_sc_, pf_block_out_, 2048u, 4096u, (uint32_t) N, 0u };
        if (!emit(direct, k_.dense_w4_g32_pf, nt_blks, 192u, 1u, 64u, 1u, 1u, qkvz) ||
            !emit(direct, k_.gdn_ba_fused, nt_blks, 64u, 1u, 64u, 1u, 1u, ba) ||
            !emit(direct, k_.gdn_conv, 64u, 1u, 1u, 128u, 1u, 1u, gc) ||
            !emit(direct, k_.gdn_rec_seq, 32u, 16u, 1u, 64u, 1u, 1u, gr) ||
            !emit(direct, k_.gdn_norm_gated, 32u, (uint32_t) N, 1u, 128u, 1u, 1u, gn) ||
            !emit(direct, k_.quant_f16_g32, 16u, (uint32_t) N, 1u, 256u, 1u, 1u, qo) ||
            !emit(direct, k_.dense_w4_g32_pf, nt_blks, 32u, 1u, 64u, 1u, 1u, go) || !backend_->sync()) return false;
        report_cmp("gdn.qkvz (dense_pf)",  s_qkvz, read_pf(pf_qkvz_,     (size_t) N * 12288), 12288);
        report_cmp("gdn.ba (ba_fused)",    s_ba,   read_pf(pf_ba_,       (size_t) N * 64),    64);
        report_cmp("gdn.conv_silu",        s_conv, read_pf(pf_conv_out_, (size_t) N * 8192),  8192);
        report_cmp("gdn.rec_seq",          s_atmp, read_pf(pf_attn_tmp_, (size_t) N * 4096),  4096);
        report_cmp("gdn.norm_gated",       s_ao,   read_pf(pf_attn_o_,   (size_t) N * 4096),  4096);
        report_cmp("gdn.out (dense_pf)",   s_bo1,  read_pf(pf_block_out_,(size_t) N * 2048),  2048);
    } else {
        const int ai = attn_idx_[L_bad];
        QumaPrefillDenseArgs qkv{ lw.attn_qkv.qs_va, lw.attn_qkv.sc_va, pf_x_f16_, pf_x_sc_, pf_qkvz_, 9216u, 2048u, (uint32_t) N, 0u };
        QumaQsaPrepArgs qp{ pf_qkvz_, lw.attn_q_norm, lw.attn_k_norm, pf_pos_, d_kv_len_, pf_attn_tmp_,
                            d_kv_k_[ai], d_kv_v_[ai], model_.hdr.rms_eps, model_.hdr.rope_theta, (uint32_t) N, 0u };
        QumaQsaGqaArgs  gqa{ pf_attn_tmp_, pf_qkvz_, d_kv_k_[ai], d_kv_v_[ai], 0ULL, d_kv_len_, pf_attn_o_, (uint32_t) N, 0u };
        QumaQuantF16Args qo{ pf_attn_o_, pf_x_f16_, pf_x_sc_, 4096u, 32u, (uint32_t) N, 0u };
        QumaPrefillDenseArgs ao{ lw.attn_o.qs_va, lw.attn_o.sc_va, pf_x_f16_, pf_x_sc_, pf_block_out_, 2048u, 4096u, (uint32_t) N, 0u };
        if (!emit(direct, k_.dense_w4_g32_pf, nt_blks, 144u, 1u, 64u, 1u, 1u, qkv) ||
            !emit(direct, k_.qsa_prep_rope_kv, 18u, (uint32_t) N, 1u, 256u, 1u, 1u, qp) ||
            !emit(direct, k_.qsa_fa2_pf, ((uint32_t) N + 1u) / 2u, 4u, 1u, 256u, 1u, 1u, gqa) ||
            !emit(direct, k_.quant_f16_g32, 16u, (uint32_t) N, 1u, 256u, 1u, 1u, qo) ||
            !emit(direct, k_.dense_w4_g32_pf, nt_blks, 32u, 1u, 64u, 1u, 1u, ao) || !backend_->sync()) return false;
        report_cmp("qsa.qkv (dense_pf)",   s_qkvz, read_pf(pf_qkvz_,     (size_t) N * 9216), 9216);
        report_cmp("qsa.prep_rope (q)",    s_atmp, read_pf(pf_attn_tmp_, (size_t) N * 4096), 4096);
        report_cmp("qsa.fa2_pf (attn_o)",  s_ao,   read_pf(pf_attn_o_,   (size_t) N * 4096), 4096);
        report_cmp("qsa.out (dense_pf)",   s_bo1,  read_pf(pf_block_out_,(size_t) N * 2048), 2048);
    }

    QumaHcPostArgs hp{ pf_res_hc_, pf_block_out_, pf_hc_inj_, (uint32_t) N, 0u };
    if (!emit(direct, k_.hc_post, 8u, (uint32_t) N, 1u, 64u, 1u, 1u, hp) || !backend_->sync()) return false;
    report_cmp("post_attn hc_post", s_hc_mid, read_pf(pf_res_hc_, (size_t) N * 8192), 8192);

    // FFN HC
    if (!enqueue_hc_mix_pf(direct, pf_res_hc_, lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up, lw.hc_ffn_inject, N) || !backend_->sync()) return false;
    report_cmp("ffn.hc_norm (xn)",    s_fxn,   read_pf(pf_xn_,         (size_t) N * 8192), 8192);
    report_cmp("ffn.hc_down (pf)",    s_fdown, read_pf(pf_splitk_buf_, (size_t) N * 256),  256);
    report_cmp("ffn.hc_lo_red (inj)", s_finj,  read_pf(pf_hc_inj_,     (size_t) N * 4),    4);
    report_cmp("ffn.hc_up (mixed)",   s_fmix,  read_pf(pf_mixed_,      (size_t) N * 2048), 2048);

    // Router + MoE + ShExp (step-by-step so Overlay 4 buffers are captured cleanly!)
    QumaMatvecF16Args rmm{ lw.router, pf_mixed_, pf_router_l_, 256u, 2048u, (uint32_t) N, 1u };
    QumaRouterTopKArgs rtk{ pf_router_l_, pf_ue_, pf_uo_, pf_uc_, pf_pt_, pf_pw_, pf_tpid_, pf_n_uniq_, (uint32_t) N, 1u };
    if (!emit(direct, k_.matvec_f16_pf, nt_blks, 256u, 1u, 64u, 1u, 1u, rmm) ||
        !emit(direct, k_.router_topk_dedup_pf, 1u, 1u, 1u, 256u, 1u, 1u, rtk) || !backend_->sync()) return false;
    report_cmp("router (matvec_pf)", s_rlog, read_pf(pf_router_l_, (size_t) N * 256), 256);

    int32_t n_uniq = 0;
    std::vector<int32_t> ue(256), uo(256), uc(256), pt((size_t) N * 8), tpid((size_t) N * 8);
    std::vector<float> pw((size_t) N * 8);
    backend_->copy_d2h(&n_uniq, pf_n_uniq_, sizeof(int32_t));
    backend_->copy_d2h(ue.data(), pf_ue_, 256 * sizeof(int32_t));
    backend_->copy_d2h(uo.data(), pf_uo_, 256 * sizeof(int32_t));
    backend_->copy_d2h(uc.data(), pf_uc_, 256 * sizeof(int32_t));
    backend_->copy_d2h(pt.data(), pf_pt_, (size_t) N * 8 * sizeof(int32_t));
    backend_->copy_d2h(tpid.data(), pf_tpid_, (size_t) N * 8 * sizeof(int32_t));
    backend_->copy_d2h(pw.data(), pf_pw_, (size_t) N * 8 * sizeof(float));

    int max_pcnt = 0, topk_id_mism = 0;
    float topk_w_mx = 0.0f;
    std::vector<int32_t> pid_exp((size_t) N * 8, -1), pid_poff((size_t) N * 8, -1), pid_pcnt((size_t) N * 8, -1);
    for (int u = 0; u < std::min(n_uniq, 256); ++u) {
        if (uc[u] > max_pcnt) max_pcnt = uc[u];
        for (int p = 0; p < uc[u]; ++p) {
            const int pid = uo[u] + p;
            if (pid >= 0 && pid < N * 8) { pid_exp[pid] = ue[u]; pid_poff[pid] = uo[u]; pid_pcnt[pid] = uc[u]; }
        }
    }
    for (int i = 0; i < N * 8; ++i) {
        const int pid = tpid[i];
        const int got_e = (pid >= 0 && pid < N * 8) ? pid_exp[pid] : -2;
        const float got_w = (pid >= 0 && pid < N * 8) ? pw[pid] : -99.0f;
        if (got_e != s_top_e[i]) ++topk_id_mism;
        const float dw = std::fabs(got_w - s_top_w[i]);
        if (dw > topk_w_mx) topk_w_mx = dw;
    }
    std::printf("  %-22s: n_uniq=%d max_pcnt=%d id_mismatches=%d w_max_diff=%.3e%s\n",
                "router_topk_dedup_pf", n_uniq, max_pcnt, topk_id_mism, topk_w_mx,
                (topk_id_mism > 0 || topk_w_mx > 1e-4f) ? "  <-- DIVERGED!" : "");

    // MoE GU
    if (lw.moe_gu.dtype == QUMA_W4A16_G64_SOA) {
        QumaQuantF16Args qg{ pf_mixed_, pf_x_f16_, pf_x_sc_, 2048u, 64u, (uint32_t) N, 0u };
        if (!emit(direct, k_.quant_f16_g64, 8u, (uint32_t) N, 1u, 256u, 1u, 1u, qg)) return false;
    } else {
        QumaFwhtQuantArgs fq{ pf_mixed_, d_signs_in_, pf_x_f16_, pf_x_sc_,
                              moe_vp_for(lw.moe_gu.dtype, model_.hdr.moe_gu_vp_scale), 2048u, (uint32_t) N, 0u };
        if (!emit(direct, k_.fwht256_quant, 8u, (uint32_t) N, 1u, 256u, 1u, 1u, fq)) return false;
    }
    QumaMoeMatmulArgs mgu{ lw.moe_gu.base_va, pf_n_uniq_, pf_ue_, pf_uo_, pf_uc_, pf_pt_, 0ULL,
                           pf_x_f16_, pf_x_sc_, pf_hmid_, lw.moe_gu.qs_bytes, lw.moe_gu.stride_bytes, 1024u, 2048u };
    if (!emit(direct, moe_gu_kernel(lw.moe_gu.dtype, true), 8u, max_uniq, 1u, 128u, 1u, 1u, mgu) || !backend_->sync()) return false;
    {
        auto pf_hmid_raw = read_pf(pf_hmid_, (size_t) N * 8 * 512);
        std::vector<float> pf_hmid_ord((size_t) N * 8 * 512, 0.0f);
        float gu_mx = 0.0f; int gu_bt = 0, gu_bk = 0, gu_bpid = 0;
        for (int t = 0; t < N; ++t) {
            for (int k = 0; k < 8; ++k) {
                const int pid = tpid[t * 8 + k];
                if (pid >= 0 && pid < N * 8) {
                    const float * src = pf_hmid_raw.data() + (size_t) pid * 512;
                    std::memcpy(pf_hmid_ord.data() + ((size_t) t * 8 + k) * 512, src, 512 * sizeof(float));
                    const float d = max_diff_vec(s_hmid.data() + ((size_t) t * 8 + k) * 512, src, 512);
                    if (d > gu_mx || std::isnan(d)) { gu_mx = d; gu_bt = t; gu_bk = k; gu_bpid = pid; }
                }
            }
        }
        report_cmp("moe_gu_pf (hmid)", s_hmid, pf_hmid_ord, 8 * 512);
        if (gu_mx > 1e-4f || std::isnan(gu_mx)) {
            std::printf("    -> moe_gu_pf worst pair: t=%d k=%d pid=%d exp=%d poff=%d pcnt=%d slot_in_exp=%d dt=%u\n",
                        gu_bt, gu_bk, gu_bpid, pid_exp[gu_bpid], pid_poff[gu_bpid], pid_pcnt[gu_bpid],
                        gu_bpid - pid_poff[gu_bpid], lw.moe_gu.dtype);
        }
    }

    // MoE DN
    if (lw.moe_dn.dtype == QUMA_W4A16_G64_SOA) {
        QumaQuantF16Args qd{ pf_hmid_, pf_x_f16_, pf_x_sc_, 512u, 64u, (uint32_t)(N * 8), 0u };
        if (!emit(direct, k_.quant_f16_g64, 2u, (uint32_t)(N * 8), 1u, 256u, 1u, 1u, qd)) return false;
    } else {
        QumaFwhtQuantArgs fd{ pf_hmid_, d_signs_mid_, pf_x_f16_, pf_x_sc_,
                              moe_vp_for(lw.moe_dn.dtype, model_.hdr.moe_dn_vp_scale), 512u, (uint32_t)(N * 8), 0u };
        if (!emit(direct, k_.fwht256_quant, 2u, (uint32_t)(N * 8), 1u, 256u, 1u, 1u, fd)) return false;
    }
    QumaMoeMatmulArgs mdn{ lw.moe_dn.base_va, pf_n_uniq_, pf_ue_, pf_uo_, pf_uc_, pf_pt_, pf_pw_,
                           pf_x_f16_, pf_x_sc_, pf_moe_pairs_, lw.moe_dn.qs_bytes, lw.moe_dn.stride_bytes, 2048u, 512u };
    QumaMoeReduceDetArgs mred{ pf_moe_pairs_, pf_tpid_, pf_block_out_, (uint32_t) N, 0u };
    if (!emit(direct, moe_dn_kernel(lw.moe_dn.dtype, true), 16u, max_uniq, 1u, 128u, 1u, 1u, mdn) ||
        !emit(direct, k_.moe_reduce_det, 8u, (uint32_t) N, 1u, 64u, 1u, 1u, mred) || !backend_->sync()) return false;
    {
        auto pf_mp_raw = read_pf(pf_moe_pairs_, (size_t) N * 8 * 2048);
        std::vector<float> pf_mp_ord((size_t) N * 8 * 2048, 0.0f);
        float dn_mx = 0.0f; int dn_bt = 0, dn_bk = 0, dn_bpid = 0;
        for (int t = 0; t < N; ++t) {
            for (int k = 0; k < 8; ++k) {
                const int pid = tpid[t * 8 + k];
                if (pid >= 0 && pid < N * 8) {
                    const float * src = pf_mp_raw.data() + (size_t) pid * 2048;
                    std::memcpy(pf_mp_ord.data() + ((size_t) t * 8 + k) * 2048, src, 2048 * sizeof(float));
                    const float d = max_diff_vec(s_mpair.data() + ((size_t) t * 8 + k) * 2048, src, 2048);
                    if (d > dn_mx || std::isnan(d)) { dn_mx = d; dn_bt = t; dn_bk = k; dn_bpid = pid; }
                }
            }
        }
        report_cmp("moe_dn_pf (pairs)", s_mpair, pf_mp_ord, 8 * 2048);
        if (dn_mx > 1e-4f || std::isnan(dn_mx)) {
            std::printf("    -> moe_dn_pf worst pair: t=%d k=%d pid=%d exp=%d poff=%d pcnt=%d slot_in_exp=%d dt=%u\n",
                        dn_bt, dn_bk, dn_bpid, pid_exp[dn_bpid], pid_poff[dn_bpid], pid_pcnt[dn_bpid],
                        dn_bpid - pid_poff[dn_bpid], lw.moe_dn.dtype);
        }
    }
    report_cmp("moe_reduce_det", s_bo2, read_pf(pf_block_out_, (size_t) N * 2048), 2048);

    // SharedExp
    QumaQuantF16Args qsh{ pf_mixed_, pf_x_f16_, pf_x_sc_, 2048u, 32u, (uint32_t) N, 0u };
    QumaPrefillDenseArgs shgu{ lw.shexp_gu.qs_va, lw.shexp_gu.sc_va, pf_x_f16_, pf_x_sc_, pf_splitk_buf_, 1024u, 2048u, (uint32_t) N, 1u };
    QumaShexpReduceArgs shrd{ pf_splitk_buf_, pf_x_f16_, pf_x_sc_, 1u, (uint32_t) N };
    QumaPrefillDenseArgs shdn{ lw.shexp_dn.qs_va, lw.shexp_dn.sc_va, pf_x_f16_, pf_x_sc_, pf_shexp_o_, 2048u, 512u, (uint32_t) N, 0u };
    QumaShexpGateHcPostArgs shpost{ pf_mixed_, lw.shexp_gate, pf_shexp_o_, pf_block_out_, pf_hc_inj_, pf_res_hc_, (uint32_t) N, 0u };
    if (!emit(direct, k_.quant_f16_g32, 8u, (uint32_t) N, 1u, 256u, 1u, 1u, qsh) ||
        !emit(direct, k_.dense_w4_g32_pf, nt_blks, 16u, 1u, 64u, 1u, 1u, shgu) ||
        !emit(direct, k_.shexp_reduce_sk4, 2u, (uint32_t) N, 1u, 256u, 1u, 1u, shrd) ||
        !emit(direct, k_.dense_w4_g32_pf, nt_blks, 32u, 1u, 64u, 1u, 1u, shdn) ||
        !emit(direct, k_.shexp_gate_hc_post, 1u, (uint32_t) N, 1u, 256u, 1u, 1u, shpost) || !backend_->sync()) return false;
    report_cmp("shexp.gu (dense_pf)", s_shgu,   read_pf(pf_splitk_buf_, (size_t) N * 1024), 1024);
    report_cmp("shexp.dn (dense_pf)", s_sho,    read_pf(pf_shexp_o_,    (size_t) N * 2048), 2048);
    report_cmp("shexp.gate_hc_post",  s_hc_end, read_pf(pf_res_hc_,     (size_t) N * 8192), 8192);
    return true;
}

bool QumaEngine::verify_speculative_parity(const std::vector<int32_t> & prompt,
                                           int n_gen,
                                           int mtp_depth,
                                           int & out_first_diff,
                                           QumaGenStats * out_b1_stats,
                                           QumaGenStats * out_spec_stats,
                                           const QumaSamplingParams & params) {
    out_first_diff = -1;
    const bool test_dflash = (df2_.loaded() && cfg_.dflash_len > 0);
    if (!initialized_ || prompt.empty() || (!test_dflash && !model_.mtp.present)) return false;

    const int saved_mtp = cfg_.mtp_max_depth;
    const int saved_df2 = cfg_.dflash_len;
    std::vector<int32_t> ref_b1, got_spec;

    cfg_.mtp_max_depth = 0;
    cfg_.dflash_len    = 0;
    if (!generate(prompt, n_gen, params, ref_b1, out_b1_stats)) {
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
    if (!generate(prompt, n_gen, params, got_spec, out_spec_stats)) {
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
