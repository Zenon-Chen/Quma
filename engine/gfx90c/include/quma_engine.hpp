#pragma once
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-5800H — Backend-Agnostic Qwen4-35B-A3B + Fast-MTP (blk.40) Inference Engine
//   - Strictly uses QumaBackend + quma_kernel_abi.h + QumaModel + QumaPleReader (zero KFD/VK/HIP deps!)
//   - Static UMA state + scratch arena (< 0.5 GiB even @ 16K ctx)
//   - Complete 40L graph builder (NT = 1..8 incl. NT = 3), Heavy-Light DFS tree/chain verify,
//     2-launch batched 30L GDN commit, native blk.40 Fast-MTP w/ KV-only catch-up & adaptive ema_acc,
//     and direct immediate-dispatch prefill (zero graph leak on one-shot chunks).
#include "quma_backend.hpp"
#include "quma_dflash.hpp"
#include "quma_format.h"
#include "quma_kernel_abi.h"
#include "quma_model.hpp"
#include "quma_ple.hpp"
#include "quma_sampling.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace quma {

// ============================================================================
// Heavy-Light DFS Speculative Draft Tree / Chain (N <= 8, zero-DRAM GDN tree)
// ============================================================================
struct QumaDraftTree {
    static constexpr int MAX_NODES = 8;

    int      N              = 1;
    int32_t  tokens[16]     = {};
    int32_t  parent[16]     = {};
    int32_t  depth[16]      = {};
    uint64_t mask[16]       = {};
    int32_t  dfs_n_ops      = 0;
    int32_t  dfs_ops[32]    = {};
    int32_t  max_stack_used = 0; // 0 for chain, <=1 for N<=6, <=2 for N<=8

    void build_derived() {
        depth[0] = 0;
        mask[0]  = 1ULL;
        for (int u = 1; u < N; ++u) {
            const int p = parent[u];
            depth[u] = depth[p] + 1;
            mask[u]  = mask[p] | (1ULL << u);
        }
        int children[16][16];
        int n_ch[16]   = {};
        int sub_sz[16] = {};
        for (int u = 0; u < N; ++u) sub_sz[u] = 1;
        for (int u = N - 1; u >= 1; --u) {
            children[parent[u]][n_ch[parent[u]]++] = u;
            sub_sz[parent[u]] += sub_sz[u];
        }
        for (int u = 0; u < N; ++u) {
            std::sort(children[u], children[u] + n_ch[u],
                      [&](int a, int b) { return sub_sz[a] < sub_sz[b]; });
        }
        dfs_n_ops      = 0;
        max_stack_used = 0;
        int next_slot  = 0;
        auto dfs = [&](auto & self, int u) -> void {
            dfs_ops[dfs_n_ops++] = u;
            const int nc = n_ch[u];
            if (nc == 0) return;
            if (nc == 1) {
                self(self, children[u][0]);
                return;
            }
            const int slot = next_slot++;
            if (next_slot > max_stack_used) max_stack_used = next_slot;
            dfs_ops[dfs_n_ops++] = -(slot + 1); // PUSH(slot)
            for (int c = 0; c < nc - 1; ++c) {
                if (c > 0) dfs_ops[dfs_n_ops++] = -(slot + 11); // POP(slot)
                self(self, children[u][c]);
            }
            dfs_ops[dfs_n_ops++] = -(slot + 11); // POP(slot)
            --next_slot;
            self(self, children[u][nc - 1]); // Heavy child reuses current state without push
        };
        dfs(dfs, 0);
    }

    static QumaDraftTree make_chain(const int32_t * toks, int n) {
        QumaDraftTree t{};
        t.N = std::clamp(n, 1, MAX_NODES);
        for (int i = 0; i < t.N; ++i) {
            t.tokens[i] = toks[i];
            t.parent[i] = i - 1;
        }
        t.build_derived();
        return t;
    }
};

struct QumaEngineConfig {
    int   max_ctx              = 4096;
    int   mtp_max_depth        = 0;     // 0..4 (0 = pure Batch=1; >0 enables blk.40 Fast-MTP)
    bool  adaptive_mtp         = true;  // Adaptive ema_acc depth scaling (never slower than Batch=1)
    int   dflash_len           = 0;     // 0 = off; 1..7 = DFlash2 draft length K (verify N = 1 + K <= 8)
    bool  dflash_adaptive      = false; // Adaptive expected-gain DFlash2 depth scaling
    bool  dflash_tree          = false; // Calibrated Tree-DFlash2 mode (vs Chain-DFlash2)
    float dflash_tree_temp     = 2.0f;  // Tree-DFlash2 score calibration temperature (1.0 = exact llama.cpp)
    float dflash_depth_pen     = -1.0f; // Tree-DFlash2 depth penalty (< 0 = auto 0.10/0.28; 0.0 = exact llama.cpp)
    bool  dflash_bypass        = true;  // Alg-6: Unbiased EMA adaptive 0-hole Batch=1 bypass (default on)
    float dflash_bypass_thresh = -1.0f; // Alg-6: Override bypass threshold (< 0 = auto 1.60/1.90/2.25)
    int   prefill_chunk        = 64;    // Alg-5: Batch prefill chunk size (64 = default L2-tiled, 8 = A/B baseline)
    float vq4d_s8_vp           = 1.050f;// Alg-1: Calibrated OLS vp_scale for VQ4D-S8 (#243 5800H sweet spot; 1.0=raw)
    float vq4d_s10_vp          = 1.022f;// Alg-1: Calibrated OLS vp_scale for VQ4D-S10 (#243 5800H sweet spot; 1.0=raw)
    int   draft_vocab          = 0;     // 0 = full vocab; >0 = prefix vocab for draft lm_head (target always full)
    int   router_splitk        = 1;     // Router [256,2048] Split-K: 1 (256 Wave64s, default), 4, or 8
    bool  use_graph            = true;  // Pre-baked static graphs for decode/verify NT=1..8 & prefill N=64
    bool  require_all_trunk    = true;  // False only for synthetic minimal-model tests
};

struct QumaXrayStats {
    int    N          = 1;
    bool   has_detail = false;
    // Coarse 12-bucket totals (identical definitions across --xray and --xray-detail!)
    double ple_ms     = 0.0;
    double hc_ms      = 0.0;
    double gdn_mm_ms  = 0.0;
    double gdn_rec_ms = 0.0;
    double qsa_mm_ms  = 0.0;
    double qsa_att_ms = 0.0;
    double router_ms  = 0.0;
    double moe_gu_ms  = 0.0;
    double moe_mid_ms = 0.0;
    double moe_dn_ms  = 0.0;
    double shexp_ms   = 0.0;
    double head_ms    = 0.0;
    double total_ms   = 0.0;

    // End-to-end single-sync 40L graph wall time (reference free of per-kernel sync overhead)
    double graph_e2e_ms = 0.0;

    // Fine-grained per-kernel timings (populated when detail == true)
    // HC-4 (80L mixers + hc_init + 40x hc_post)
    double hc_init_ms      = 0.0;
    double hc_norm_ms      = 0.0;
    double hc_down_ms      = 0.0;
    double hc_lo_red_ms    = 0.0;
    double hc_up_ms        = 0.0;
    double hc_post_ms      = 0.0;
    // GDN (30L)
    double gdn_quant_in_ms = 0.0;
    double gdn_qkvz_ms     = 0.0;
    double gdn_ba_ms       = 0.0;
    double gdn_conv_ms     = 0.0;
    double gdn_rec_only_ms = 0.0;
    double gdn_norm_ms     = 0.0;
    double gdn_quant_o_ms  = 0.0;
    double gdn_out_ms      = 0.0;
    // QSA (10L)
    double qsa_quant_in_ms = 0.0;
    double qsa_qkv_ms      = 0.0;
    double qsa_prep_ms     = 0.0;
    double qsa_gqa_ms      = 0.0;
    double qsa_quant_o_ms  = 0.0;
    double qsa_out_ms      = 0.0;
    // Router + MoE (40L)
    double router_f16_ms   = 0.0;
    double router_topk_ms  = 0.0;
    double moe_quant_gu_ms = 0.0;
    double moe_quant_dn_ms = 0.0;
    double moe_dn_only_ms  = 0.0;
    double moe_reduce_ms   = 0.0;
    // SharedExp (40L)
    double shexp_quant_ms  = 0.0;
    double shexp_gu_ms     = 0.0;
    double shexp_red_ms    = 0.0;
    double shexp_dn_ms     = 0.0;
    double shexp_gate_ms   = 0.0;
    // Final Head + LM Head (1x)
    double head_hc_ms      = 0.0;
    double head_quant_ms   = 0.0;
    double lm_head_ms      = 0.0;
    double argmax_ms       = 0.0;
    // Aggregate activation quantization totals
    double quant_g32_ms    = 0.0;
    double quant_g64_ms    = 0.0;
};

struct QumaPplStats {
    int    n_tokens  = 0;
    int    n_scored  = 0;
    int    top1_hits = 0;
    double total_nll = 0.0;
    double mean_nll  = 0.0;
    double ppl       = 0.0;
    double eval_ms   = 0.0;
    double ple_io_ms = 0.0;
};

struct QumaGenStats {
    int    prompt_tokens    = 0;
    int    gen_tokens       = 0;
    double prefill_ms       = 0.0;
    double decode_ms        = 0.0;
    double ple_io_ms        = 0.0;
    double mtp_draft_ms     = 0.0;
    double dflash_inject_ms = 0.0;
    double verify_ms        = 0.0;
    double commit_ms        = 0.0;
    int    spec_rounds      = 0;
    int    spec_drafted     = 0;
    int    spec_accepted    = 0;
    int    spec_b1_bypasses = 0;
    double final_ema_acc    = 0.0;
};

struct QumaKernelTable {
    KernelHandle quant_f16_g32{};
    KernelHandle quant_f16_g64{};
    KernelHandle dense_w4_g32[9]{};    // 1..8
    KernelHandle dense_w8_g32[9]{};    // 1..8 (DFlash2 W8A16_G32_SOA)
    KernelHandle lm4_g32[9]{};         // 1..8 (Alg-3 LM4_i8 1 KiB half2 LDS)
    KernelHandle dense_w4_sk4[9]{};    // 1..8 (shexp_gu)
    KernelHandle dense_w4_sk16[9]{};   // 1..8 (hc_down)
    KernelHandle matvec_f16_sk1[9]{};  // 1..8 (router / DFlash2 F16)
    KernelHandle matvec_f16_sk4[9]{};  // 1..8 (router Split-K=4)
    KernelHandle matvec_f16_sk8[9]{};  // 1..8 (router Split-K=8)

    KernelHandle hc_init{};
    KernelHandle hc_norm_quant{};
    KernelHandle hc_lo_reduce{};
    KernelHandle hc_up_pre[9]{};       // 1..8
    KernelHandle hc_post{};

    KernelHandle ple_gate_norm{};
    KernelHandle ple_conv{};

    KernelHandle gdn_ba_fused{};       // Alg-4 Stage 1 (N=1..64!)
    KernelHandle gdn_conv{};           // Alg-4 Stage 2 (64,1,1)x(128,1,1) 1-WG/Head!
    KernelHandle gdn_rec_seq{};        // Alg-4 Stage 3 (0-Barrier, 0 B LDS, N=1..64!)
    KernelHandle gdn_rec_tree1{};
    KernelHandle gdn_rec_tree2{};
    KernelHandle gdn_norm_gated{};
    KernelHandle gdn_conv_commit30{};
    KernelHandle gdn_rec_commit30{};

    KernelHandle qsa_prep_rope_kv{};
    KernelHandle qsa_gqa_gated{};
    KernelHandle qsa_kv_compact{};

    KernelHandle router_topk_dedup{};
    KernelHandle fwht256_quant{};
    KernelHandle moe_gu_w4g64{};
    KernelHandle moe_dn_w4g64{};
    KernelHandle moe_gu_4abm{};
    KernelHandle moe_dn_4abm{};
    KernelHandle moe_gu_4a_exact{};
    KernelHandle moe_dn_4a_exact{};
    KernelHandle moe_gu_base5{};
    KernelHandle moe_dn_base5{};
    KernelHandle moe_gu_vq4d_s8{};     // Alg-1 VQ4D-S8
    KernelHandle moe_dn_vq4d_s8{};
    KernelHandle moe_gu_vq4d_s10{};    // Alg-1 VQ4D-S10
    KernelHandle moe_dn_vq4d_s10{};
    KernelHandle moe_reduce_det{};

    KernelHandle shexp_reduce_sk4{};
    KernelHandle shexp_gate_hc_post{};
    KernelHandle argmax_vocab{};
    KernelHandle mtp_prologue{};

    // DFlash2 core ops (10 symbols)
    KernelHandle df2_tap_copy{};
    KernelHandle df2_gather_tap{};
    KernelHandle df2_rmsnorm_quant{};
    KernelHandle df2_conv_in_quant{};
    KernelHandle df2_conv_out_add{};
    KernelHandle df2_qk_rope_kv{};
    KernelHandle df2_gqa_attn{};
    KernelHandle df2_swiglu_quant{};
    KernelHandle df2_topk16_s1{};
    KernelHandle df2_topk16_merge{};

    // Alg-5: N <= 64 Batch Prefill Suite (18 symbols, resolved on demand)
    KernelHandle dense_w4_g32_pf{};
    KernelHandle dense_w8_g32_pf{};
    KernelHandle matvec_f16_pf{};
    KernelHandle hc_up_pre_pf{};
    KernelHandle router_topk_dedup_pf{};
    KernelHandle qsa_fa2_pf{};
    KernelHandle moe_gu_w4g64_pf{};
    KernelHandle moe_dn_w4g64_pf{};
    KernelHandle moe_gu_4abm_pf{};
    KernelHandle moe_dn_4abm_pf{};
    KernelHandle moe_gu_4a_exact_pf{};
    KernelHandle moe_dn_4a_exact_pf{};
    KernelHandle moe_gu_base5_pf{};
    KernelHandle moe_dn_base5_pf{};
    KernelHandle moe_gu_vq4d_s8_pf{};
    KernelHandle moe_dn_vq4d_s8_pf{};
    KernelHandle moe_gu_vq4d_s10_pf{};
    KernelHandle moe_dn_vq4d_s10_pf{};
};

class QumaEngine {
public:
    static constexpr int      MAX_VERIFY_N   = 8;
    static constexpr int      MAX_PREFILL_N  = 64;
    static constexpr int      MAX_MTP_DEPTH  = 4;
    static constexpr int      N_LAYERS       = 40;
    static constexpr int      N_GDN_LAYERS   = 30;
    static constexpr int      N_QSA_LAYERS   = 10;
    static constexpr uint32_t DF2_RING_SLOTS = 2048u;
    static constexpr uint32_t DF2_RING_MASK  = 2047u;

    QumaEngine() = default;
    ~QumaEngine();
    QumaEngine(const QumaEngine &) = delete;
    QumaEngine & operator=(const QumaEngine &) = delete;

    // Initialize model, PLE reader, kernel symbol table, and static GPU state + scratch arenas
    bool init(QumaBackend & backend,
              const char * quma_path,
              const char * ple_gguf_path,
              const QumaEngineConfig & cfg = {});

    void shutdown();

    // Reset all recurrent/KV state (GDN SSM, GDN Conv, PLE Conv, QSA KV, MTP KV)
    bool reset_state();

    // Explicitly build (or rebuild) cached static forward graph for NT in [1..8]
    //   tree_verify=false: sequential mutating decode
    //   tree_verify=true, is_chain=true:  Fast-MTP chain verify (gdn_rec_seq commit=0 -> 10w/SIMD!)
    //   tree_verify=true, is_chain=false: branching tree verify (Heavy-Light DFS gdn_rec_tree_s1/s2)
    bool build_step_graph(int NT, bool tree_verify = false, bool is_chain = false);

    // Direct immediate-dispatch prompt prefill (zero graph capture -> zero graph memory leak!)
    // Returns first predicted token (greedy argmax at last prompt position) and optionally last logits.
    bool prefill(const std::vector<int32_t> & prompt,
                 int32_t & out_first_tok,
                 std::vector<float> * out_last_logits = nullptr,
                 double * out_io_ms = nullptr,
                 bool mirror_draft = true);

    // Single or batch sequential forward (N in 1..8; uses cached seq graph when use_graph=true)
    bool forward_step(const int32_t * tokens,
                      int N,
                      bool compute_logits,
                      int32_t * out_top1 = nullptr,
                      float * out_logits_last = nullptr,
                      double * out_io_ms = nullptr,
                      bool allow_graph = true);

    // Non-mutating speculative tree/chain verify (N in 1..8; uses cached tree graph when use_graph=true)
    bool verify_tree(const QumaDraftTree & tree,
                     int32_t * out_top1,
                     double * out_io_ms = nullptr,
                     double * out_gpu_ms = nullptr);

    // Deterministic 2-launch 30L GDN commit + PLE conv commit + optional QSA KV compact
    bool commit_verify_path(const QumaDraftTree & tree,
                            const int32_t * path,
                            int n_acc,
                            double * out_commit_ms = nullptr);

    // Fast-MTP (blk.40) draft step: generates draft_depth (1..4) candidate tokens from anchor_tok
    // using d_mtp_h_anchor_va, advancing tentative MTP KV cache; overlaps anchor PLE prefetch (<2W)!
    bool mtp_draft_chain(int32_t anchor_tok,
                         int draft_depth,
                         QumaDraftTree & out_chain,
                         double * out_draft_ms = nullptr);

    // Fast-MTP KV-only catch-up on accepted draft tokens (re-grounds MTP KV with true target h_nextn!)
    bool mtp_kv_only_catchup(const int32_t * tokens,
                             uint64_t h_base_va,
                             const int32_t * h_indices,
                             int n_tokens,
                             int start_pos);

    // End-to-end generation (Pure Batch=1, Adaptive Fast-MTP, or DFlash2 Chain/Tree Speculative Sampling)
    bool generate(const std::vector<int32_t> & prompt,
                  int max_new_tokens,
                  const QumaSamplingParams & params,
                  std::vector<int32_t> & out_tokens,
                  QumaGenStats * out_stats = nullptr);

    bool generate(const std::vector<int32_t> & prompt,
                  int max_new_tokens,
                  float temperature,
                  uint64_t rng_seed,
                  std::vector<int32_t> & out_tokens,
                  QumaGenStats * out_stats = nullptr);

    // Slice a contiguous bilingual draft lm_head W4A16_G32_SOA subset into UMA VRAM (~37.8 MiB @ 32K,
    // ~56.7 MiB @ 48K). Draft argmax rows map back via ids[best_row]; target verify ALWAYS uses full 248K!
    bool set_draft_vocab_map(const std::vector<int32_t> & ids, double * out_slice_ms = nullptr);
    void clear_draft_vocab_map();

    // Load / unload native DFlash2 (.qdf) parallel block speculative drafter (W8A16_G32 or W4A16_G32)
    bool load_dflash(const char * qdf_path);
    void unload_dflash();
    bool dflash_inject_features(uint64_t tap_feats_va,
                                const int32_t * path,
                                int n_acc,
                                double * out_inject_ms = nullptr);
    bool dflash_draft_block(int32_t anchor_tok,
                            int draft_len,
                            QumaDraftTree & out_tree,
                            double * out_draft_ms = nullptr);

    // Per-component GPU timing breakdown across all 40 layers + final head (detail=true splits per-kernel)
    bool profile_xray(int N, QumaXrayStats & out_stats, bool detail = false);

    // Diagnostic verification gates (bit-exact 2x determinism + BATCH vs SEQ + Speculative vs Batch=1)
    bool verify_determinism(const std::vector<int32_t> & prompt,
                            int n_gen,
                            int & out_first_diff,
                            float & out_batch_seq_max_diff,
                            const QumaSamplingParams & params = {});

    // Surgical Alg-5 PF64 vs SEQ (N=1) layer-by-layer & per-kernel bisector (prints exact first diverging op)
    bool debug_bisect_pf64(const std::vector<int32_t> & prompt);

    bool verify_speculative_parity(const std::vector<int32_t> & prompt,
                                   int n_gen,
                                   int mtp_depth,
                                   int & out_first_diff,
                                   QumaGenStats * out_b1_stats = nullptr,
                                   QumaGenStats * out_spec_stats = nullptr,
                                   const QumaSamplingParams & params = {});

    // Exact teacher-forced Perplexity & full-248K Logit Dumper (.qlog for exact KL divergence vs ref)
    bool eval_ppl(const std::vector<int32_t> & tokens,
                  QumaPplStats & out_stats,
                  const char * dump_logits_path = nullptr,
                  bool dump_fp16 = true);

    // Telemetry / Inspection
    const QumaModel &        model() const { return model_; }
    const QumaHeader &       header() const { return model_.hdr; }
    const QumaEngineConfig & config() const { return cfg_; }
    const QumaKernelTable &  kernels() const { return k_; }
    int                      kv_len() const { return kv_len_; }
    int                      mtp_kv_len() const { return mtp_kv_len_; }
    int                      dflash_kv_len() const { return df2_kv_ctx_; }
    bool                     has_dflash() const { return df2_.loaded(); }
    const QumaDflashModel &  dflash() const { return df2_; }
    size_t                   dflash_gpu_bytes() const { return df2_.gpu_buf.size + df2_kv_buf_.size + df2_scratch_buf_.size; }
    bool                     has_dflash_graph(int A) const { return A >= 1 && A <= 7 && dflash_graphs_[A].valid(); }
    size_t                   state_bytes() const { return state_buf_.size; }
    size_t                   scratch_bytes() const { return scratch_buf_.size; }
    size_t                   draft_lm_bytes() const { return draft_lm_buf_.size; }
    uint32_t                 active_draft_vocab() const {
        if (!draft_id_map_.empty()) return (uint32_t) draft_id_map_.size();
        if (cfg_.draft_vocab > 0 && (uint32_t) cfg_.draft_vocab < model_.hdr.vocab_size) return (uint32_t) cfg_.draft_vocab;
        return model_.hdr.vocab_size;
    }
    bool                     draft_vocab_is_bilingual() const { return !draft_id_map_.empty(); }
    const std::vector<int32_t> & draft_id_map() const { return draft_id_map_; }
    uint64_t                 draft_lm_qs_va() const { return draft_lm_qs_va_; }
    uint64_t                 draft_lm_sc_va() const { return draft_lm_sc_va_; }
    bool                     has_seq_graph(int N) const { return N >= 1 && N <= MAX_VERIFY_N && seq_graphs_[N].valid(); }
    bool                     has_chain_graph(int N) const { return N >= 1 && N <= MAX_VERIFY_N && chain_graphs_[N].valid(); }
    bool                     has_tree_graph(int N) const { return N >= 1 && N <= MAX_VERIFY_N && tree_graphs_[N].valid(); }
    bool                     has_decode1_df2_graph() const { return decode1_df2_graph_.valid(); }
    bool                     has_prefill_chunk_graph() const { return prefill_chunk_graph_.valid(); }
    bool                     prefill_64_active() const { return cfg_.prefill_chunk >= MAX_PREFILL_N && has_prefill_kernels_; }
    float                    dflash_bypass_threshold(int draft_len, bool is_tree) const;
    int                      adaptive_depth_for(double ema_acc, int max_d) const;

private:
    QumaBackend *    backend_ = nullptr;
    QumaModel        model_;
    QumaPleReader    ple_;
    QumaEngineConfig cfg_{};
    QumaKernelTable  k_{};

    // Static GPU arenas (UMA fast VRAM)
    DeviceBuffer state_buf_{};
    DeviceBuffer scratch_buf_{};
    DeviceBuffer draft_lm_buf_{};
    uint64_t     draft_lm_qs_va_ = 0;
    uint64_t     draft_lm_sc_va_ = 0;
    std::vector<int32_t> draft_id_map_;

    // State sub-allocations (flat 64-bit GPU VAs)
    uint64_t d_gdn_ssm_[N_GDN_LAYERS]{};   // [32, 128, 128] F32 each (60 MiB)
    uint64_t d_gdn_conv_[N_GDN_LAYERS]{};  // [3, 8192] F32 each (2.81 MiB)
    uint64_t d_ple_conv_ = 0;              // [9, 8192] F32 (0.28 MiB)
    uint64_t d_kv_k_[N_QSA_LAYERS]{};      // [max_ctx, 2, 256] F16 each
    uint64_t d_kv_v_[N_QSA_LAYERS]{};      // [max_ctx, 2, 256] F16 each
    uint64_t d_mtp_kv_k_ = 0;              // [max_ctx, 2, 256] F16 (blk.40)
    uint64_t d_mtp_kv_v_ = 0;              // [max_ctx, 2, 256] F16 (blk.40)
    int      gdn_idx_[N_LAYERS]{};
    int      attn_idx_[N_LAYERS]{};

    // Scratch sub-allocations (flat 64-bit GPU VAs, <= 27 MiB total)
    uint64_t d_signs_in_          = 0; // [2048] F32
    uint64_t d_signs_mid_         = 0; // [512] F32
    uint64_t d_embd_              = 0; // [8, 2048] F32
    uint64_t d_ple_emb_           = 0; // [8, 2048] F32
    uint64_t d_ple_key_           = 0; // [8, 8192] F32
    uint64_t d_ple_val_           = 0; // [8, 2048] F32
    uint64_t d_ple_gated_         = 0; // [8, 8192] F32
    uint64_t d_ple_cin_           = 0; // [8, 8192] F32
    uint64_t d_res_hc_            = 0; // [8, 8192] F32
    uint64_t d_xn_                = 0; // [8, 8192] F32
    uint64_t d_hc_inj_part_       = 0; // [8, 16] F32
    uint64_t d_hc_inj_            = 0; // [8, 4] F32
    uint64_t d_mixed_             = 0; // [8, 2048] F32
    uint64_t d_splitk_buf_        = 0; // [16, 8, 1024] F32
    uint64_t d_x_f16_             = 0; // [8, 8192] F16 (128 KiB)
    uint64_t d_x_sc_              = 0; // [8, 256] F32 (8 KiB)
    uint64_t d_qkvz_              = 0; // [8, 12288] F32
    uint64_t d_ba_                = 0; // [8, 64] F32
    uint64_t d_conv_out_          = 0; // [8, 8192] F32
    uint64_t d_attn_tmp_          = 0; // [8, 4096] F32
    uint64_t d_attn_o_            = 0; // [8, 4096] F32
    uint64_t d_block_out_         = 0; // [8, 2048] F32
    uint64_t d_router_l_          = 0; // [8, 8, 256] F32 (covers Split-K up to 8!)
    uint64_t d_shexp_o_           = 0; // [8, 2048] F32
    uint64_t d_hmid_              = 0; // [64, 512] F32
    uint64_t d_moe_pairs_         = 0; // [64, 2048] F32 (512 KiB L2-resident!)
    uint64_t d_n_uniq_            = 0; // [1] I32
    uint64_t d_ue_                = 0; // [64] I32
    uint64_t d_uo_                = 0; // [64] I32
    uint64_t d_uc_                = 0; // [64] I32
    uint64_t d_pt_                = 0; // [64] I32
    uint64_t d_tpid_              = 0; // [64] I32
    uint64_t d_pw_                = 0; // [64] F32
    uint64_t d_pos_               = 0; // [8] I32
    uint64_t d_kv_len_            = 0; // [1] I32
    uint64_t d_tmask_             = 0; // [8] U64
    uint64_t d_parent_            = 0; // [8] I32
    uint64_t d_dfs_ops_           = 0; // [32] I32
    uint64_t d_dfs_n_ops_         = 0; // [1] I32
    uint64_t d_path_              = 0; // [8] I32
    uint64_t d_gdn_qkv_save_all_  = 0; // [30, 8, 8192] F32
    uint64_t d_gdn_conv_save_all_ = 0; // [30, 8, 8192] F32
    uint64_t d_gdn_ba_save_all_   = 0; // [30, 8, 64] F32
    uint64_t d_gdn_ab_all30_      = 0; // [30, 64] F32
    uint64_t d_gdn_qkv_save_[N_GDN_LAYERS]{};
    uint64_t d_gdn_conv_save_[N_GDN_LAYERS]{};
    uint64_t d_gdn_ba_save_[N_GDN_LAYERS]{};
    uint64_t d_mtp_embd_          = 0; // [2, 2048] F32
    uint64_t d_mtp_h_in_          = 0; // [2, 8192] F32
    uint64_t d_mtp_res_hc_        = 0; // [2, 8192] F32 (isolated from trunk d_res_hc_ -> zero aliasing!)
    uint64_t d_mtp_h_anchor_      = 0; // [1, 8192] F32 (last committed target h_nextn)
    uint64_t d_mtp_pos_           = 0; // [2] I32
    uint64_t d_mtp_kv_len_        = 0; // [1] I32
    uint64_t d_logits_            = 0; // [8, vocab_size] F32
    uint64_t d_top1_              = 0; // [8] I32
    uint64_t d_top1_v_            = 0; // [8] F32

    // Cached static graphs (indexed 1..8) + Fast-MTP + DFlash2 (A=1..7 + decode1_df2) + Prefill N=64
    GraphHandle seq_graphs_[MAX_VERIFY_N + 1]{};
    GraphHandle chain_graphs_[MAX_VERIFY_N + 1]{}; // Fast-MTP / DFlash2 chain verify (gdn_rec_seq commit=0 -> 10w/SIMD!)
    GraphHandle tree_graphs_[MAX_VERIFY_N + 1]{};  // Branching verify trees (max_stack>0 -> gdn_rec_tree_s1/s2)
    GraphHandle mtp_step_graph_{};
    GraphHandle dflash_graphs_[8]{};               // Static DFlash2 draft graphs for active draft depth A = 1..7
    GraphHandle decode1_df2_graph_{};              // Alg-6: Single-doorbell N=1 target 40L + inlined N=1 DF2 inject!
    GraphHandle prefill_chunk_graph_{};            // Alg-5: Reusable static N=64 Prefill chunk graph!
    bool        prefill_chunk_graph_df2_ = false;  // Whether prefill_chunk_graph_ includes inlined N=64 DF2 inject
    bool        has_prefill_kernels_     = false;  // True when all required Alg-5 N<=64 Prefill symbols exist

    // Alg-5: Zero-extra-VRAM N<=64 Prefill scratch aliases inside idle GDN tree-save region (14.60 <= 15.06 MiB!)
    uint64_t pf_pool_base_    = 0;
    uint64_t pf_pool_bytes_   = 0;
    uint64_t pf_res_hc_       = 0; // [64, 8192] F32
    uint64_t pf_ple_emb_      = 0; // [64, 2048] F32
    uint64_t pf_tap_feats_    = 0; // [64, 10240] F32
    uint64_t pf_pos_          = 0; // [64] I32
    uint64_t pf_hc_inj_part_  = 0; // [64, 16] F32
    uint64_t pf_hc_inj_       = 0; // [64, 4] F32
    uint64_t pf_splitk_buf_   = 0; // [64, 1024] F32 (sk=1)
    uint64_t pf_x_f16_        = 0; // [64, 10240] F16
    uint64_t pf_x_sc_         = 0; // [64, 320] F32
    uint64_t pf_mixed_        = 0; // [64, 2048] F32
    uint64_t pf_block_out_    = 0; // [64, 2048] F32
    // Mutually exclusive overlays (starting at pf_overlay_base_):
    uint64_t pf_embd_         = 0; // Overlay 0 (Init): [64, 2048] F32
    uint64_t pf_xn_           = 0; // Overlay 1 (HC Mix): [64, 8192] F32
    uint64_t pf_ple_key_      = 0; // Overlay 2 (L1 PLE): [64, 8192] F32
    uint64_t pf_ple_val_      = 0; // [64, 2048] F32
    uint64_t pf_ple_gated_    = 0; // [64, 8192] F32
    uint64_t pf_ple_cin_      = 0; // [64, 8192] F32
    uint64_t pf_qkvz_         = 0; // Overlay 3 (GDN/QSA): [64, 12288] F32
    uint64_t pf_ba_           = 0; // [64, 64] F32
    uint64_t pf_conv_out_     = 0; // [64, 8192] F32
    uint64_t pf_attn_tmp_     = 0; // [64, 4096] F32
    uint64_t pf_attn_o_       = 0; // [64, 4096] F32
    uint64_t pf_router_l_     = 0; // Overlay 4 (MoE/ShExp): [64, 256] F32
    uint64_t pf_shexp_o_      = 0; // [64, 2048] F32
    uint64_t pf_hmid_         = 0; // [512, 512] F32
    uint64_t pf_moe_pairs_    = 0; // [512, 2048] F32
    uint64_t pf_n_uniq_       = 0; // [1] I32
    uint64_t pf_ue_           = 0; // [256] I32
    uint64_t pf_uo_           = 0; // [256] I32
    uint64_t pf_uc_           = 0; // [256] I32
    uint64_t pf_pt_           = 0; // [512] I32
    uint64_t pf_tpid_         = 0; // [512] I32
    uint64_t pf_pw_           = 0; // [512] F32
    uint64_t pf_df2_inj_h_    = 0; // Overlay 5 (DF2 Inject): [64, 2048] F32
    uint64_t pf_df2_norm_     = 0; // [64, 2048] F32
    uint64_t pf_df2_qkv_      = 0; // [64, 512] F32

    // Native DFlash2 runtime state & GPU arenas (allocated only when load_dflash() is active)
    QumaDflashModel df2_;
    DeviceBuffer    df2_kv_buf_{};        // Alg-6: Fixed 2048-slot circular ring (10.0 MiB, saves 10 MiB @ 4K!)
    DeviceBuffer    df2_scratch_buf_{};
    uint64_t        d_df2_kv_k_[5]{};     // [2048, 2, 128] F16 circular ring
    uint64_t        d_df2_kv_v_[5]{};     // [2048, 2, 128] F16 circular ring
    uint64_t        d_df2_draft_k_[5]{};  // Alg-6: [8, 2, 128] F16 transient draft K (20 KiB)
    uint64_t        d_df2_draft_v_[5]{};  // Alg-6: [8, 2, 128] F16 transient draft V (20 KiB)
    uint64_t        d_tap_feats_      = 0; // [8, 10240] F32 (target pre-attn mixed taps!)
    uint64_t        d_df2_tap_gather_ = 0; // [8, 10240] F32
    uint64_t        d_df2_inj_h_      = 0; // [8, 2048]  F32
    uint64_t        d_df2_cur_        = 0; // [8, 2048]  F32
    uint64_t        d_df2_norm_       = 0; // [8, 2048]  F32
    uint64_t        d_df2_dyn_        = 0; // [8, 512]   F32
    uint64_t        d_df2_qkv_        = 0; // [8, 2560]  F32
    uint64_t        d_df2_q_rope_     = 0; // [8, 2048]  F32
    uint64_t        d_df2_attn_o_     = 0; // [8, 2048]  F32
    uint64_t        d_df2_proj_o_     = 0; // [8, 2048]  F32
    uint64_t        d_df2_ffn_gu_     = 0; // [8, 12288] F32
    uint64_t        d_df2_ffn_mid_    = 0; // [8, 6144]  F32 (unquantized SwiGLU out for Native F16 ffn_down)
    uint64_t        d_df2_gate_       = 0; // [7, 256]   F32
    uint64_t        d_df2_xf16_       = 0; // [8, 10240] F16
    uint64_t        d_df2_xsc_        = 0; // [8, 320]   F32
    uint64_t        d_df2_kv_ctx_     = 0; // [1]        I32
    uint64_t        d_df2_path_       = 0; // [8]        I32
    uint64_t        d_df2_part_ids_   = 0; // [7, 256]   I32
    uint64_t        d_df2_part_vals_  = 0; // [7, 256]   F32
    uint64_t        d_df2_top_ids_    = 0; // [7, 16]    I32
    uint64_t        d_df2_top_vals_   = 0; // [7, 16]    F32
    int             df2_tap_slot_[N_LAYERS]{};
    int             df2_kv_ctx_       = 0;
    float           df2_ema_acc_      = 4.2f;
    float           df2_adapt_acc_    = 8.2f;
    float           df2_adapt_try_    = 10.0f;
    int             df2_adapt_last_d_ = 0;

    // Host staging buffers
    std::vector<float>    h_embd_;
    std::vector<float>    h_ple_;
    std::vector<int32_t>  h_pos_;
    std::vector<uint64_t> h_tmask_;
    std::vector<int32_t>  h_par_;
    std::vector<int32_t>  h_top1_;

    // Live runtime cursor state
    int     kv_len_        = 0;
    int     mtp_kv_len_    = 0;
    int32_t last_tok_[2]   = { -1, -1 }; // [t-2, t-1] for PLE N-gram hash
    bool    initialized_   = false;

    // Internal helpers
    bool resolve_kernels();
    bool allocate_arenas();
    void destroy_graphs();

    template <typename ArgsT>
    bool emit(GraphHandle g, KernelHandle kh,
              uint32_t gx, uint32_t gy, uint32_t gz,
              uint32_t bx, uint32_t by, uint32_t bz,
              const ArgsT & args, uint32_t dyn_lds = 0) {
        static_assert(sizeof(ArgsT) <= 128 && (sizeof(ArgsT) % 8 == 0), "Kernarg ABI violation");
        if (!kh.id || (bx % 64u) != 0u || (dyn_lds % 512u) != 0u) return false;
        if (g.valid()) return backend_->graph_dispatch(g, kh, gx, gy, gz, bx, by, bz, &args, sizeof(args), dyn_lds);
        return backend_->dispatch(kh, gx, gy, gz, bx, by, bz, &args, sizeof(args), dyn_lds);
    }

    float        moe_vp_for(uint32_t dt, float hdr_vp) const;
    KernelHandle moe_gu_kernel(uint32_t dt, bool prefill = false) const;
    KernelHandle moe_dn_kernel(uint32_t dt, bool prefill = false) const;
    KernelHandle lm_head_kernel(int n) const;

    bool enqueue_hc_mix(GraphHandle g,
                        uint64_t res_hc_va,
                        uint64_t w_norm_va,
                        const QumaW4Ref & w_down,
                        const QumaW4Ref & w_up,
                        uint64_t w_inj_va,
                        int N);

    bool enqueue_moe_and_shexp(GraphHandle g, const QumaLayerRefs & lw, int N);

    bool enqueue_40L_body(GraphHandle g,
                          int N,
                          bool compute_logits,
                          bool last_token_only_logits,
                          bool tree_verify,
                          bool is_chain = false);

    // Alg-5: N <= 64 L2-Tiled Batch Prefill graph/direct emitters (0 extra VRAM via pf_* aliases)
    bool enqueue_hc_mix_pf(GraphHandle g,
                           uint64_t res_hc_va,
                           uint64_t w_norm_va,
                           const QumaW4Ref & w_down,
                           const QumaW4Ref & w_up,
                           uint64_t w_inj_va,
                           int N);
    bool enqueue_moe_and_shexp_pf(GraphHandle g, const QumaLayerRefs & lw, int N);
    bool enqueue_dflash_dense_pf(GraphHandle g, const QumaDflashMatRef & w,
                                 uint64_t x_f32_va, uint64_t x_f16_va, uint64_t x_sc_va, uint64_t y_va,
                                 uint32_t M, uint32_t K, int N, uint32_t flags);
    bool enqueue_prefill_chunk_body(GraphHandle g, int N, bool mirror_dflash);
    bool run_prefill_last_head(int last_row_idx, int32_t & out_first_tok, std::vector<float> * out_last_logits);
    void destroy_prefill_graph();

    bool enqueue_mtp_body(GraphHandle g, int N, bool kv_only, uint32_t vocab_eval);

    bool enqueue_dflash_dense(GraphHandle g, const QumaDflashMatRef & w,
                              uint64_t x_f32_va, uint64_t x_f16_va, uint64_t x_sc_va, uint64_t y_va,
                              uint32_t M, uint32_t K, int NT, uint32_t flags);
    bool enqueue_dflash_inject_n1(GraphHandle g);
    bool forward_step_dflash_n1(int32_t tok, int32_t & out_next_tok,
                                double * out_io_ms = nullptr, double * out_gpu_ms = nullptr,
                                float * out_logits = nullptr);
    bool enqueue_dflash_block(GraphHandle g, int A);
    void destroy_dflash_graphs();

    bool walk_verify_tree_sampled(const QumaDraftTree & tree,
                                  const QumaSamplingParams & params,
                                  QumaSplitMix64 & rng,
                                  QumaGenTracker & tracker,
                                  std::vector<float> & host_logits,
                                  int max_new_tokens,
                                  std::vector<int32_t> & out_tokens,
                                  int32_t * out_path,
                                  int & out_valid_acc,
                                  int32_t & out_bonus_tok,
                                  bool & out_stopped_eog);
};

} // namespace quma
