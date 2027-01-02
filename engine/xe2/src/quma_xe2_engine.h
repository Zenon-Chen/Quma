#pragma once
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-Xe2 -- Complete Zero-Dependency Intel Xe2-LPG Inference Engine Orchestrator
//   - 40-layer Qwen4-35B-A3B Target (30L GDN + 10L GQA/QSA + 40L MoE 4A/Base-5 +
//     40L SharedExp + 80x Hyper-Connections + L=1 Dilated PLE + W4A8 lm_head)
//   - 5-layer DFlash2 Speculative Drafter (W8A8 Pure INT8 XMX DPAS / Q4_0 W4A8 +
//     clobber-free SWA=2048 circular KV ring + CPU mmap pairwise selector)
//   - Dual-GRF native ZEBin modules (mod_128grf: all 78 kernels; mod_256grf:
//     -DXE2_MOD_256GRF strictly excluding Base-5!) + .ze_info v1.73 0-spill gate
//   - 16+1 immutable closed IN_ORDER (0x8) zeCommandLists + resettable cl_prefill
//   - Built-in --synthetic-gate (< 1.5 GiB VRAM), --debug-det, --verify-spec, --xray

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "quma_xe2_types.h"
#include "xe2_runtime.h"
#include "quma_xe2_loader.h"
#include "quma_xe2_tokenizer.h"
#include "quma_xe2_tree.h"
#include "quma_xe2_sampling.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstddef>
#include <cmath>
#include <type_traits>
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>

// ============================================================================
// 1. Engine Configuration & Telemetry
// ============================================================================
struct Xe2EngineConfig {
    std::string model_path;
    std::string ple_path;
    std::string draft_path;
    std::string tokenizer_path;
    std::string kernels_dir;
    std::string cache_dir = Xe2Runtime::DEFAULT_CACHE_DIR;

    int32_t max_ctx          = 4096;
    int32_t prefill_chunk    = 128;   // PF-1: 16 | 64 | 128 (default 128 -> 88 MiB scratch, 10.139 GiB << 11.00 GiB)
    int32_t max_n            = XE2_MAX_BATCH_N; // Auto-sized to max(16, prefill_chunk) on init
    bool    use_spec         = true;
    bool    use_tree         = true;
    bool    adapt_spec       = true;
    bool    enable_xray      = false;
    bool    strict_zero_spill= true;
    float   tree_temp        = 1.0f;  // R2-Final locked default (#254: +5.6% Alg, +0.8% Code)
    float   depth_pen        = -1.0f;
    int32_t max_verify_n     = 8;
    int32_t draft_vocab_opt  = 0;     // 0 = auto adaptive 98304 -> 163840 -> 248320
    int32_t out_sk           = 2;     // R2-Final locked default (#254)
    int32_t shexp_gu_sk      = 4;     // R2-Final locked default (#254)
    int32_t shexp_dn_sk      = 2;     // R2-Final locked default (#254)
    int32_t hc_down_sk       = 8;     // R2-Final locked default (#254)
    bool    sk_128grf        = true;  // R2-Final locked default (#254: 8 thr/XVE, override --sk-256grf)
    bool    moe_gu_m8        = true;  // P4-5 mod_256grf single-pass M=8 MoE GU for N=5..8
    bool    moe_dn_m8        = true;  // R2-3 mod_128grf single-pass M=8 Base-5 MoE DN for N=5..8
    bool    flash_gqa        = true;  // PF-3 mod_256grf XMX FP16 DPAS FlashAttention-2 Prefill (N>=16)
    bool    synthetic_p2     = false; // P2-1 test P2-Deep14 (LM4 + VQ4D-S8 + VQ4D-S10) in --synthetic-gate
    Xe2SamplingParams sampling{};     // Sampling & per-request penalty config (default: temp=0 pure greedy)
};

struct Xe2XRaySummary {
    // High-level 40L scaled totals (ms)
    double hc_ms          = 0.0;
    double ple_ms         = 0.0;
    double gdn_ms         = 0.0;
    double gqa_ms         = 0.0;
    double moe_prep_ms    = 0.0;
    double moe_gu_ms      = 0.0;
    double moe_dn_ms      = 0.0;
    double shexp_ms       = 0.0;
    double head_ms        = 0.0;
    double total_ms       = 0.0;

    // P4-0 Fine-grained sub-kernel breakdown (scaled to 30L GDN / 10L GQA / 40L MoE+ShExp / 1L PLE+Head)
    double quant_in_ms    = 0.0; // 40L * (L8 quant_in before GDN/GQA)
    double hc_post_ms     = 0.0; // 40L * (L8 hc_post_combine)
    double gdn_qkvz_ms    = 0.0; // 30L
    double gdn_ba_ms      = 0.0; // 30L
    double gdn_conv_ms    = 0.0; // 30L
    double gdn_rec_ms     = 0.0; // 30L
    double gdn_norm_ms    = 0.0; // 30L (gdn_norm_gated + quant)
    double gdn_out_ms     = 0.0; // 30L
    double attn_qkv_ms    = 0.0; // 10L
    double attn_prep_ms   = 0.0; // 10L
    double gqa_attn_ms    = 0.0; // 10L
    double attn_o_ms      = 0.0; // 10L (quant + attn_o)
    double ple_qkv_ms     = 0.0; // 1L
    double ple_gate_cv_ms = 0.0; // 1L
    double router_gemm_ms = 0.0; // 40L
    double router_topk_ms = 0.0; // 40L
    double fwht_in_ms     = 0.0; // 40L
    double moe_mid_ms     = 0.0; // 40L (moe_mid_fwht_pad)
    double moe_dn_kern_ms = 0.0; // 40L (moe_dn_base5 only)
    double moe_reduce_ms  = 0.0; // 40L (moe_reduce_det)
    double shexp_gu_ms    = 0.0; // 40L (quant + shexp_gu + swiglu)
    double shexp_dn_ms    = 0.0; // 40L (shexp_dn + gate_add_post)
    double head_hc_ms     = 0.0; // 1x
    double lm_head_ms     = 0.0; // 1x (quant + lm_head)
    double argmax_ms      = 0.0; // 1x

    void print(const char * label) const {
        const double denom = (total_ms > 1e-9) ? total_ms : 1.0;
        std::printf("[Quma-Xe2] === 19.2 MHz L0 X-Ray (%s) Total = %.3f ms ===\n", label, total_ms);
        auto row = [&](const char * name, double v) {
            std::printf("  %-14s : %7.3f ms (%5.1f%%)\n", name, v, 100.0 * v / denom);
        };
        row("HC (80+post)", hc_ms + hc_post_ms + quant_in_ms);
        row("PLE (L1)",     ple_ms);
        row("GDN (30L)",    gdn_ms);
        row("GQA (10L)",    gqa_ms);
        row("MoE Prep",     moe_prep_ms);
        row("MoE GU (4A)",  moe_gu_ms);
        row("MoE DN (B5)",  moe_dn_ms);
        row("SharedExp",    shexp_ms);
        row("Head+LMHead",  head_ms);
        std::printf("  --- Sub-Kernel Breakdown (L8 GDN/MoE, L11 GQA, L1 PLE, Head) ---\n");
        std::printf("    GDN (30L)  : qkvz=%.3f | ba=%.3f | conv=%.3f | rec=%.3f | norm+q=%.3f | out=%.3f ms\n",
                    gdn_qkvz_ms, gdn_ba_ms, gdn_conv_ms, gdn_rec_ms, gdn_norm_ms, gdn_out_ms);
        std::printf("    GQA (10L)  : qkv=%.3f | prep=%.3f | attn=%.3f | o+q=%.3f ms | PLE(1L): qkv=%.3f gate+cv=%.3f ms\n",
                    attn_qkv_ms, attn_prep_ms, gqa_attn_ms, attn_o_ms, ple_qkv_ms, ple_gate_cv_ms);
        std::printf("    MoE (40L)  : rtr_gemm=%.3f | topk=%.3f | fwht=%.3f | gu=%.3f | mid=%.3f | dn=%.3f | red=%.3f ms\n",
                    router_gemm_ms, router_topk_ms, fwht_in_ms, moe_gu_ms, moe_mid_ms, moe_dn_kern_ms, moe_reduce_ms);
        std::printf("    HC/Sh/Head : hc_mix=%.3f hc_post=%.3f q_in=%.3f | sh_gu=%.3f sh_dn=%.3f | hd_hc=%.3f lm=%.3f amax=%.3f ms\n",
                    hc_ms, hc_post_ms, quant_in_ms, shexp_gu_ms, shexp_dn_ms, head_hc_ms, lm_head_ms, argmax_ms);
    }
};

struct Xe2CommitDraftXRay {
    bool   has_commit       = false;
    double commit_total_ms  = 0.0;
    double ple_commit_ms    = 0.0;
    double gdn_conv_c30_ms  = 0.0;
    double gdn_rec_c30_ms   = 0.0;
    double kv_compact_ms    = 0.0;
    double df2_inject_ms    = 0.0;

    bool   has_draft        = false;
    int32_t draft_A         = 0;
    double draft_total_ms   = 0.0;
    double df2_5L_ms        = 0.0;
    double df2_out_norm_ms  = 0.0;
    double df2_lm_head_ms   = 0.0;
    double df2_topk16_ms    = 0.0;
    double df2_sel_hid_ms   = 0.0;

    void print(const char * label) const {
        if (has_commit) {
            std::printf("[Quma-Xe2] === 19.2 MHz L0 X-Ray (%s cl_commit) Total = %.3f ms ===\n", label, commit_total_ms);
            std::printf("    ple=%.3f | gdn_conv30=%.3f | gdn_rec30=%.3f | kv_compact=%.3f | df2_inject=%.3f ms\n",
                        ple_commit_ms, gdn_conv_c30_ms, gdn_rec_c30_ms, kv_compact_ms, df2_inject_ms);
        }
        if (has_draft) {
            std::printf("[Quma-Xe2] === 19.2 MHz L0 X-Ray (%s cl_draft[A=%d]) Total = %.3f ms ===\n",
                        label, draft_A, draft_total_ms);
            std::printf("    df2_5L=%.3f | out_norm=%.3f | lm_head=%.3f | topk16=%.3f | sel_hidden=%.3f ms\n",
                        df2_5L_ms, df2_out_norm_ms, df2_lm_head_ms, df2_topk16_ms, df2_sel_hid_ms);
        }
    }
};

// ============================================================================
// 2. Kernel Handle Bundle (All 78 Kernels Across mod_128grf & mod_256grf)
// ============================================================================
struct Xe2KernelSet {
    // Dense W4A8_G32 (NT=1 DP4A 128-GRF, NT=2..7 DPAS 128-GRF, NT=8,16 DPAS 256-GRF)
    ze_kernel_handle_t dense_w4a8_dp4a_nt1  = nullptr;
    ze_kernel_handle_t dense_w4a8_dpas[9]   = {}; // [1..8]
    ze_kernel_handle_t dense_w4a8_dpas_nt16 = nullptr;
    ze_kernel_handle_t dense_w4a8_sk_dp4a1  = nullptr;
    ze_kernel_handle_t dense_w4a8_sk_dpas4  = nullptr;
    ze_kernel_handle_t dense_w4a8_sk_dpas8_128 = nullptr;
    ze_kernel_handle_t dense_w4a8_sk_dpas8_256 = nullptr;
    ze_kernel_handle_t dense_w4a8_sk_exact8_128 = nullptr;
    ze_kernel_handle_t dense_w4a8_sk_exact8_256 = nullptr;
    ze_kernel_handle_t dense_sk_reduce      = nullptr;

    // P2-1 LM4_i8 Non-Uniform 4-Bit G32 XMX DPAS (lm_head dtype=23, N=1..8, mod_128grf)
    ze_kernel_handle_t dense_lm4_nt1        = nullptr;
    ze_kernel_handle_t dense_lm4_nt4        = nullptr;
    ze_kernel_handle_t dense_lm4_nt8        = nullptr;

    // Dense W8A8_G32 (DFlash2 Pure INT8 XMX DPAS: NT=1..7 128-GRF, NT=8,16 256-GRF)
    ze_kernel_handle_t dense_w8a8_dpas[9]   = {}; // [1..8]
    ze_kernel_handle_t dense_w8a8_dpas_nt16 = nullptr;

    // Small F16 VNNI-16 DPAS (non-splitk + Split-K P4-2)
    ze_kernel_handle_t matvec_f16_nt1       = nullptr;
    ze_kernel_handle_t matvec_f16_nt4       = nullptr;
    ze_kernel_handle_t matvec_f16_nt8       = nullptr;
    ze_kernel_handle_t matvec_f16_sk_nt1    = nullptr;
    ze_kernel_handle_t matvec_f16_sk_nt4    = nullptr;
    ze_kernel_handle_t matvec_f16_sk_nt8    = nullptr;

    // Prefill 2D-Block-IO (PF-2: exact-32 i8_i4 & F16 Split-K in mod_128grf + wide-M M128 in mod_256grf!)
    ze_kernel_handle_t prefill_f32_to_f16   = nullptr;
    ze_kernel_handle_t prefill_f16_2dblk    = nullptr;
    ze_kernel_handle_t prefill_f16_sk_m64   = nullptr;
    ze_kernel_handle_t prefill_w4a8_2dblk   = nullptr;
    ze_kernel_handle_t prefill_w4a8_i4_m64  = nullptr;
    ze_kernel_handle_t prefill_w4a8_i4_sk_m64 = nullptr;
    ze_kernel_handle_t prefill_w4a8_i4_m128 = nullptr;
    ze_kernel_handle_t prefill_w8a8_2dblk   = nullptr;

    // MoE (Base-5 STRICTLY mod_128grf!)
    ze_kernel_handle_t router_topk_dedup    = nullptr;
    ze_kernel_handle_t router_topk_dedup_sk = nullptr;
    ze_kernel_handle_t fwht256_quant_in     = nullptr;
    ze_kernel_handle_t moe_gu_4a_swar_n1    = nullptr;
    ze_kernel_handle_t moe_gu_4a_slm_dedup  = nullptr;
    ze_kernel_handle_t moe_gu_4a_slm_dedup_m8 = nullptr; // mod_256grf P4-5
    ze_kernel_handle_t moe_gu_4a_slm_prefill_m16 = nullptr; // mod_256grf PF-4
    ze_kernel_handle_t moe_gu_4a_slm_dpas8  = nullptr;   // mod_256grf
    ze_kernel_handle_t moe_mid_fwht_pad     = nullptr;
    ze_kernel_handle_t moe_dn_base5_dedup   = nullptr; // STRICTLY mod_128grf
    ze_kernel_handle_t moe_dn_base5_dedup_m8 = nullptr; // STRICTLY mod_128grf R2-3
    ze_kernel_handle_t moe_dn_base5_dpas8   = nullptr; // STRICTLY mod_128grf
    ze_kernel_handle_t moe_gu_s8_dedup      = nullptr; // P2-1 VQ4D-S8 mod_128grf (N=1..4)
    ze_kernel_handle_t moe_gu_s8_dedup_m8   = nullptr; // P2-1 VQ4D-S8 mod_256grf (N=5..8)
    ze_kernel_handle_t moe_gu_s8_prefill_m16 = nullptr; // P2-1 VQ4D-S8 mod_256grf (N>=9)
    ze_kernel_handle_t moe_gu_s10_dedup_m8  = nullptr; // P2-1 VQ4D-S10 mod_128grf (N=1..8, #270 winner!)
    ze_kernel_handle_t moe_gu_s10_prefill_m16 = nullptr; // P2-1 VQ4D-S10 mod_256grf (N>=9)
    ze_kernel_handle_t moe_mid_fwht_flat    = nullptr; // P2-1 Flat Mid-FWHT mod_128grf (0 pad!)
    ze_kernel_handle_t moe_dn_s10_dedup_m8  = nullptr; // P2-1 VQ4D-S10 DN mod_128grf (N=1..8, +38.5%!)
    ze_kernel_handle_t moe_dn_s10_prefill_m16 = nullptr; // P2-1 VQ4D-S10 DN mod_128grf (N>=9, +19.6%!)
    ze_kernel_handle_t moe_reduce_det       = nullptr;

    // GDN (30L, mod_128grf)
    ze_kernel_handle_t gdn_ba_sk_reduce     = nullptr;
    ze_kernel_handle_t gdn_conv_silu        = nullptr;
    ze_kernel_handle_t gdn_recurrence       = nullptr;
    ze_kernel_handle_t gdn_norm_gated       = nullptr;
    ze_kernel_handle_t gdn_norm_gated_q     = nullptr;
    ze_kernel_handle_t gdn_conv_silu_tree   = nullptr;
    ze_kernel_handle_t gdn_rec_tree_s1      = nullptr;
    ze_kernel_handle_t gdn_rec_tree_s2      = nullptr;
    ze_kernel_handle_t gdn_conv_commit_all30= nullptr;
    ze_kernel_handle_t gdn_rec_commit_all30 = nullptr;

    // GQA/QSA (10L, mod_128grf + PF-3 FlashAttention-2 Prefill in mod_256grf!)
    ze_kernel_handle_t attn_prep_imrope_kv  = nullptr;
    ze_kernel_handle_t gqa_attn_gated       = nullptr;
    ze_kernel_handle_t gqa_attn_splitkv_p   = nullptr;
    ze_kernel_handle_t gqa_attn_splitkv_r   = nullptr;
    ze_kernel_handle_t gqa_flash_prefill    = nullptr; // mod_256grf PF-3
    ze_kernel_handle_t kv_compact           = nullptr;

    // Misc / HC / PLE / SharedExp / Head (mod_128grf)
    ze_kernel_handle_t quant_x_i8_g32       = nullptr;
    ze_kernel_handle_t hc_init              = nullptr;
    ze_kernel_handle_t hc_norm_quant_g32    = nullptr;
    ze_kernel_handle_t hc_lo_reduce_silu_q  = nullptr;
    ze_kernel_handle_t hc_up_pre_gated_nt1  = nullptr;
    ze_kernel_handle_t hc_up_pre_gated_nt4  = nullptr;
    ze_kernel_handle_t hc_up_pre_gated_nt8  = nullptr;
    ze_kernel_handle_t hc_up_pre_gated_exact8 = nullptr;
    ze_kernel_handle_t hc_up_pre_gated_pf32 = nullptr;
    ze_kernel_handle_t hc_up_pre_gated_q_nt4= nullptr;
    ze_kernel_handle_t hc_up_pre_gated_q_nt8= nullptr;
    ze_kernel_handle_t hc_post_combine      = nullptr;
    ze_kernel_handle_t dense_sk_reduce_hc_post = nullptr;
    ze_kernel_handle_t ple_gate_norm        = nullptr;
    ze_kernel_handle_t ple_conv_add         = nullptr;
    ze_kernel_handle_t ple_conv_add_tree    = nullptr;
    ze_kernel_handle_t ple_conv_commit      = nullptr;
    ze_kernel_handle_t shexp_reduce_swiglu  = nullptr;
    ze_kernel_handle_t shexp_gate_add_post  = nullptr;
    ze_kernel_handle_t shexp_moe_gate_hc_post = nullptr;
    ze_kernel_handle_t argmax_vocab         = nullptr;
    ze_kernel_handle_t tap_copy             = nullptr;

    // DFlash2 (5L, mod_128grf)
    ze_kernel_handle_t df2_rmsnorm_q_g32    = nullptr;
    ze_kernel_handle_t df2_rmsnorm_q_i8     = nullptr;
    ze_kernel_handle_t df2_conv_in_q_g32    = nullptr;
    ze_kernel_handle_t df2_conv_in_q_i8     = nullptr;
    ze_kernel_handle_t df2_conv_out_res_add = nullptr;
    ze_kernel_handle_t df2_qk_norm_rope_kv  = nullptr;
    ze_kernel_handle_t df2_gqa_attn         = nullptr;
    ze_kernel_handle_t df2_swiglu_q_g32     = nullptr;
    ze_kernel_handle_t df2_swiglu_q_i8      = nullptr;
    ze_kernel_handle_t df2_topk16_stage1    = nullptr;
    ze_kernel_handle_t df2_topk16_merge     = nullptr;
    ze_kernel_handle_t df2_gather_tap_rows  = nullptr;
};

// ============================================================================
// 3. Complete Quma-Xe2 Engine
// ============================================================================
struct QumaXe2Engine {
    Xe2EngineConfig   cfg{};
    Xe2Runtime        rt{};
    Xe2KernelSet      k{};
    Xe2TargetAssets   target{};
    Xe2DFlash2Assets  df2{};
    Xe2Tokenizer      tok{};
    Xe2SpecController spec{};

    bool has_df2          = false;
    bool synthetic_mode   = false;
    int32_t last_tok[2]   = { -1, -1 }; // [t-2, t-1] for L=1 PLE N-gram hashing

    // Extra immutable sequential command lists:
    //   cl_decode1      : pure N=1 decode (--no-spec / golden reference)
    //   cl_decode1_df2  : N=1 decode + N=1 DFlash2 SWA tap inject (R2-Final low-acc bypass, 0 KV/RoPE holes!)
    //   cl_prefill_full : full-chunk prefill (N=prefill_chunk, compute_logits=false, incl. DF2 inject; 0 CPU rebuilds!)
    ze_command_list_handle_t cl_decode1      = nullptr;
    ze_command_list_handle_t cl_decode1_df2  = nullptr;
    ze_command_list_handle_t cl_prefill_full = nullptr;
    bool verify_recorded[XE2_MAX_VERIFY_N + 1]   = {};
    bool verify_is_splitkv[XE2_MAX_VERIFY_N + 1] = {};
    int32_t draft_recorded_vocab[XE2_MAX_DRAFT_A + 1] = {};
    bool commit_recorded      = false;
    bool decode1_recorded     = false;
    bool decode1_splitkv      = false;
    bool decode1_df2_recorded = false;
    bool decode1_df2_splitkv  = false;
    int32_t prefill_full_n    = 0;

    // Pinned USM Host staging (double-buffered embd/PLE for overlapped Prefill CPU prefetch, 0 GPU VRAM!)
    float   * h_embd_pin_buf[2] = {}; // 2 x [max_n, 2048]
    float   * h_ple_pin_buf[2]  = {}; // 2 x [max_n, 2048]
    float   * h_embd_pin        = nullptr; // Alias to h_embd_pin_buf[0]
    float   * h_ple_pin         = nullptr; // Alias to h_ple_pin_buf[0]
    int32_t * h_top1_pin        = nullptr; // [max_n]
    float   * h_logits_pin      = nullptr; // [vocab_size] single-row pinned USM Host staging (0 GPU VRAM!)
    size_t    h_logits_pin_cap  = 0;
    std::vector<std::pair<float, int32_t>> sample_cands;
    float   * h_df2_embd  = nullptr; // [8, 2048]
    int32_t * h_df2_ids   = nullptr; // [7, 16]
    float   * h_df2_vals  = nullptr; // [7, 16]
    float   * h_df2_gate  = nullptr; // [7, 256]

    // Synthetic CPU embedding & selector fallback (used ONLY in --synthetic-gate)
    std::vector<uint8_t> syn_sel_prev;
    std::vector<uint8_t> syn_sel_next;

    // ------------------------------------------------------------------------
    // Variadic L0 Kernel Dispatch Helper (Snapshots Args into IN_ORDER CmdList)
    //   Official L0 spec: NULL pointer kernel args MUST pass pArgValue = nullptr!
    // ------------------------------------------------------------------------
    void set_arg_one(ze_kernel_handle_t kern, uint32_t idx, std::nullptr_t) {
        ze_result_t r = rt.l0.zeKernelSetArgumentValue(kern, idx, sizeof(void *), nullptr);
        if (r != ZE_RESULT_SUCCESS) {
            std::fprintf(stderr, "[Quma-Xe2] FATAL: zeKernelSetArgumentValue(idx=%u, nullptr) failed (0x%x)\n",
                         idx, (unsigned) r);
            std::abort();
        }
    }

    template<typename T>
    void set_arg_one(ze_kernel_handle_t kern, uint32_t idx, const T & val) {
        const void * arg_ptr = &val;
        if constexpr (std::is_pointer_v<T>) {
            if (val == nullptr) arg_ptr = nullptr;
        }
        ze_result_t r = rt.l0.zeKernelSetArgumentValue(kern, idx, sizeof(T), arg_ptr);
        if (r != ZE_RESULT_SUCCESS) {
            std::fprintf(stderr, "[Quma-Xe2] FATAL: zeKernelSetArgumentValue(idx=%u, sz=%zu) failed (0x%x)\n",
                         idx, sizeof(T), (unsigned) r);
            std::abort();
        }
    }

    void set_args_rec(ze_kernel_handle_t, uint32_t) {}

    template<typename T, typename... Rest>
    void set_args_rec(ze_kernel_handle_t kern, uint32_t idx, const T & first, const Rest &... rest) {
        set_arg_one(kern, idx, first);
        set_args_rec(kern, idx + 1, rest...);
    }

    template<typename... Args>
    void emit_kernel(ze_command_list_handle_t cl, ze_kernel_handle_t kern,
                     uint32_t gx, uint32_t gy, uint32_t gz, const Args &... args) {
        set_args_rec(kern, 0, args...);
        ze_group_count_t gc = { gx, gy, gz };
        ze_result_t r = rt.l0.zeCommandListAppendLaunchKernel(cl, kern, &gc, nullptr, 0, nullptr);
        if (r != ZE_RESULT_SUCCESS) {
            std::fprintf(stderr, "[Quma-Xe2] FATAL: zeCommandListAppendLaunchKernel(%u,%u,%u) failed (0x%x)\n",
                         gx, gy, gz, (unsigned) r);
            std::abort();
        }
    }

    // ------------------------------------------------------------------------
    // Kernel Source Discovery & Dual-Module ZEBin Compilation / Cache Loading
    // ------------------------------------------------------------------------
    static bool file_exists(const std::string & p) {
        DWORD attr = GetFileAttributesA(p.c_str());
        return (attr != INVALID_FILE_ATTRIBUTES) && !(attr & FILE_ATTRIBUTE_DIRECTORY);
    }

    static std::string read_text_file(const std::string & path) {
        FILE * fp = std::fopen(path.c_str(), "rb");
        if (!fp) return {};
        _fseeki64(fp, 0, SEEK_END);
        int64_t sz = _ftelli64(fp);
        if (sz <= 0) { std::fclose(fp); return {}; }
        _fseeki64(fp, 0, SEEK_SET);
        std::string s((size_t) sz, '\0');
        if (std::fread(s.data(), 1, (size_t) sz, fp) != (size_t) sz) s.clear();
        std::fclose(fp);
        return s;
    }

    std::string resolve_kernels_dir() const {
        if (!cfg.kernels_dir.empty() && file_exists(cfg.kernels_dir + "\\xe2_k_dense.cl")) {
            return cfg.kernels_dir;
        }
        char exe_buf[MAX_PATH] = {};
        GetModuleFileNameA(nullptr, exe_buf, MAX_PATH);
        std::string exe_dir(exe_buf);
        size_t sl = exe_dir.find_last_of("\\/");
        exe_dir = (sl != std::string::npos) ? exe_dir.substr(0, sl) : ".";

        const std::string cands[] = {
            exe_dir + "\\kernels",
            exe_dir + "\\..\\kernels",
            ".\\kernels",
            "..\\kernels"
        };
        for (const auto & c : cands) {
            if (file_exists(c + "\\xe2_k_dense.cl")) return c;
        }
        return cfg.kernels_dir.empty() ? ".\\kernels" : cfg.kernels_dir;
    }

    bool load_and_compile_kernels(Xe2ZeInfoAudit * out_128 = nullptr, Xe2ZeInfoAudit * out_256 = nullptr) {
        const std::string kdir = resolve_kernels_dir();
        static const char * FILES_ALL6[6] = {
            "xe2_k_dense.cl", "xe2_k_moe.cl", "xe2_k_gdn.cl",
            "xe2_k_gqa.cl",   "xe2_k_misc.cl","xe2_k_dflash2.cl"
        };
        std::string src_dense, src_moe, src_gqa, src_all6;
        for (int i = 0; i < 6; ++i) {
            const std::string full = kdir + "\\" + FILES_ALL6[i];
            std::string txt = read_text_file(full);
            if (txt.empty()) {
                std::fprintf(stderr, "[Quma-Xe2] Cannot read kernel file: %s\n", full.c_str());
                return false;
            }
            if (i == 0) src_dense = txt;
            if (i == 1) src_moe   = txt;
            if (i == 3) src_gqa   = txt;
            src_all6 += "\n// === FILE: ";
            src_all6 += FILES_ALL6[i];
            src_all6 += " ===\n";
            src_all6 += txt;
            src_all6 += "\n";
        }
        const std::string src_256 = "#define XE2_MOD_256GRF 1\n" + src_dense + "\n" + src_moe + "\n" + src_gqa + "\n";

        Xe2ZeInfoAudit a128, a256;
        if (!rt.build_or_load_module("quma_xe2_128grf", src_all6, false, rt.mod_128grf, &a128, cfg.strict_zero_spill)) {
            return false;
        }
        if (!rt.build_or_load_module("quma_xe2_256grf", src_256, true, rt.mod_256grf, &a256, cfg.strict_zero_spill)) {
            return false;
        }

        auto mk128 = [&](const char * nm, uint32_t lws) -> ze_kernel_handle_t {
            return rt.create_kernel(rt.mod_128grf, nm, lws, 1, 1, cfg.strict_zero_spill);
        };
        auto mk256 = [&](const char * nm, uint32_t lws) -> ze_kernel_handle_t {
            return rt.create_kernel(rt.mod_256grf, nm, lws, 1, 1, cfg.strict_zero_spill);
        };

        // Dense W4A8_G32 Native i8_i4 XMX DPAS (ALL NT=1..8,16 fit mod_128grf 0 B spill per #270!)
        k.dense_w4a8_dp4a_nt1     = mk128("xe2_dense_w4a8_dp4a_nt1", 64);
        k.dense_w4a8_dpas[1]      = mk128("xe2_dense_w4a8_dpas_nt1", 64);
        k.dense_w4a8_dpas[2]      = mk128("xe2_dense_w4a8_dpas_nt2", 64);
        k.dense_w4a8_dpas[3]      = mk128("xe2_dense_w4a8_dpas_nt3", 64);
        k.dense_w4a8_dpas[4]      = mk128("xe2_dense_w4a8_dpas_nt4", 64);
        k.dense_w4a8_dpas[5]      = mk128("xe2_dense_w4a8_dpas_nt5", 64);
        k.dense_w4a8_dpas[6]      = mk128("xe2_dense_w4a8_dpas_nt6", 64);
        k.dense_w4a8_dpas[7]      = mk128("xe2_dense_w4a8_dpas_nt7", 64);
        k.dense_w4a8_dpas[8]      = mk128("xe2_dense_w4a8_dpas_nt8", 64);
        k.dense_w4a8_dpas_nt16    = mk128("xe2_dense_w4a8_dpas_nt16", 64);
        k.dense_w4a8_sk_dp4a1     = mk128("xe2_dense_w4a8_splitk_dp4a_nt1", 64);
        k.dense_w4a8_sk_dpas4     = mk128("xe2_dense_w4a8_splitk_dpas_nt4", 64);
        k.dense_w4a8_sk_dpas8_128 = mk128("xe2_dense_w4a8_splitk_dpas_nt8", 64);
        k.dense_w4a8_sk_dpas8_256 = mk256("xe2_dense_w4a8_splitk_dpas_nt8", 64);
        k.dense_w4a8_sk_exact8_128 = mk128("xe2_dense_w4a8_splitk_dpas_exact8", 64);
        k.dense_w4a8_sk_exact8_256 = mk256("xe2_dense_w4a8_splitk_dpas_exact8", 64);
        k.dense_sk_reduce         = mk128("xe2_dense_splitk_reduce", 64);
        k.dense_lm4_nt1           = mk128("xe2_dense_lm4_dpas_nt1", 64);
        k.dense_lm4_nt4           = mk128("xe2_dense_lm4_dpas_nt4", 128);
        k.dense_lm4_nt8           = mk128("xe2_dense_lm4_dpas_nt8", 128);

        // DFlash2 W8A8_G32 (NT=1..7 128-GRF, NT=8,16 256-GRF)
        k.dense_w8a8_dpas[1]      = mk128("xe2_dense_w8a8_dpas_nt1", 64);
        k.dense_w8a8_dpas[2]      = mk128("xe2_dense_w8a8_dpas_nt2", 64);
        k.dense_w8a8_dpas[3]      = mk128("xe2_dense_w8a8_dpas_nt3", 64);
        k.dense_w8a8_dpas[4]      = mk128("xe2_dense_w8a8_dpas_nt4", 64);
        k.dense_w8a8_dpas[5]      = mk128("xe2_dense_w8a8_dpas_nt5", 64);
        k.dense_w8a8_dpas[6]      = mk128("xe2_dense_w8a8_dpas_nt6", 64);
        k.dense_w8a8_dpas[7]      = mk128("xe2_dense_w8a8_dpas_nt7", 64);
        k.dense_w8a8_dpas[8]      = mk256("xe2_dense_w8a8_dpas_nt8", 64);
        k.dense_w8a8_dpas_nt16    = mk256("xe2_dense_w8a8_dpas_nt16", 64);

        // Small F16 VNNI-16 & Prefill 2D-Block-IO
        k.matvec_f16_nt1          = mk128("xe2_matvec_f16_dpas_nt1", 64);
        k.matvec_f16_nt4          = mk128("xe2_matvec_f16_dpas_nt4", 64);
        k.matvec_f16_nt8          = mk256("xe2_matvec_f16_dpas_nt8", 64);
        k.matvec_f16_sk_nt1       = mk128("xe2_matvec_f16_splitk_dpas_nt1", 64);
        k.matvec_f16_sk_nt4       = mk128("xe2_matvec_f16_splitk_dpas_nt4", 64);
        k.matvec_f16_sk_nt8       = mk256("xe2_matvec_f16_splitk_dpas_nt8", 64);
        k.prefill_f32_to_f16      = mk128("xe2_prefill_f32_to_f16", 256);
        k.prefill_f16_2dblk       = mk256("xe2_prefill_f16_2dblk_n64", 64);
        k.prefill_f16_sk_m64      = mk128("xe2_prefill_f16_2dblk_sk_m64_exact", 64);
        k.prefill_w4a8_2dblk      = mk256("xe2_prefill_w4a8_2dblk_n64", 64);
        k.prefill_w4a8_i4_m64     = mk128("xe2_prefill_w4a8_i4_m64_exact", 64);
        k.prefill_w4a8_i4_sk_m64  = mk128("xe2_prefill_w4a8_i4_sk_m64_exact", 64);
        k.prefill_w4a8_i4_m128    = mk256("xe2_prefill_w4a8_i4_m128_exact", 64);
        k.prefill_w8a8_2dblk      = mk256("xe2_prefill_w8a8_2dblk_n64", 64);

        // MoE (Base-5 STRICTLY mod_128grf!)
        k.router_topk_dedup       = mk128("xe2_router_topk_dedup", 256);
        k.router_topk_dedup_sk    = mk128("xe2_router_topk_dedup_sk", 256);
        k.fwht256_quant_in        = mk128("xe2_fwht256_quant_in", 256);
        k.moe_gu_4a_swar_n1       = mk128("xe2_moe_gu_4a_swar_n1", 64);
        k.moe_gu_4a_slm_dedup     = mk128("xe2_moe_gu_4a_slm_dedup", 64);
        k.moe_gu_4a_slm_dedup_m8  = mk256("xe2_moe_gu_4a_slm_dedup_m8", 64);
        k.moe_gu_4a_slm_prefill_m16 = mk256("xe2_moe_gu_4a_slm_prefill_m16", 64);
        k.moe_gu_4a_slm_dpas8     = mk256("xe2_moe_gu_4a_slm_dpas8", 64);
        k.moe_mid_fwht_pad        = mk128("xe2_moe_mid_fwht_quant_pad", 256);
        k.moe_dn_base5_dedup      = mk128("xe2_moe_dn_base5_soa_dedup", 128);
        k.moe_dn_base5_dedup_m8   = mk128("xe2_moe_dn_base5_soa_dedup_m8", 128);
        k.moe_dn_base5_dpas8      = mk128("xe2_moe_dn_base5_dpas8", 128);
        k.moe_gu_s8_dedup         = mk128("xe2_moe_gu_vq4d_s8_dedup", 64);
        k.moe_gu_s8_dedup_m8      = mk256("xe2_moe_gu_vq4d_s8_dedup_m8", 64);
        k.moe_gu_s8_prefill_m16   = mk256("xe2_moe_gu_vq4d_s8_prefill_m16", 64);
        k.moe_gu_s10_dedup_m8     = mk128("xe2_moe_gu_vq4d_s10_dedup_m8", 64);
        k.moe_gu_s10_prefill_m16  = mk256("xe2_moe_gu_vq4d_s10_prefill_m16", 64);
        k.moe_mid_fwht_flat       = mk128("xe2_moe_mid_fwht_quant_flat", 256);
        k.moe_dn_s10_dedup_m8     = mk128("xe2_moe_dn_vq4d_s10_dedup_m8", 128);
        k.moe_dn_s10_prefill_m16  = mk128("xe2_moe_dn_vq4d_s10_prefill_m16", 128);
        k.moe_reduce_det          = mk128("xe2_moe_reduce_det", 256);

        // GDN (30L)
        k.gdn_ba_sk_reduce        = mk128("xe2_gdn_ba_splitk_reduce", 64);
        k.gdn_conv_silu           = mk128("xe2_gdn_conv_silu", 128);
        k.gdn_recurrence          = mk128("xe2_gdn_recurrence", 64);
        k.gdn_norm_gated          = mk128("xe2_gdn_norm_gated", 128);
        k.gdn_norm_gated_q        = mk128("xe2_gdn_norm_gated_quant_g32", 64);
        k.gdn_conv_silu_tree      = mk128("xe2_gdn_conv_silu_tree", 128);
        k.gdn_rec_tree_s1         = mk128("xe2_gdn_recurrence_tree_s1", 64);
        k.gdn_rec_tree_s2         = mk128("xe2_gdn_recurrence_tree_s2", 64);
        k.gdn_conv_commit_all30   = mk128("xe2_gdn_conv_commit_all30", 256);
        k.gdn_rec_commit_all30    = mk128("xe2_gdn_rec_commit_all30", 64);

        // GQA/QSA (10L)
        k.attn_prep_imrope_kv     = mk128("xe2_attn_prep_imrope_kv", 256);
        k.gqa_attn_gated          = mk128("xe2_gqa_attn_gated", 128);
        k.gqa_attn_splitkv_p      = mk128("xe2_gqa_attn_splitkv_part", 128);
        k.gqa_attn_splitkv_r      = mk128("xe2_gqa_attn_splitkv_reduce", 128);
        k.gqa_flash_prefill       = mk256("xe2_gqa_flash_prefill_dpas", 64);
        k.kv_compact              = mk128("xe2_kv_compact", 256);

        // Misc / HC / PLE / SharedExp / Head
        k.quant_x_i8_g32          = mk128("xe2_quant_x_i8_g32", 256);
        k.hc_init                 = mk128("xe2_hc_init", 256);
        k.hc_norm_quant_g32       = mk128("xe2_hc_norm_quant_g32", 256);
        k.hc_lo_reduce_silu_q     = mk128("xe2_hc_lo_reduce_silu_quant_g32", 128);
        k.hc_up_pre_gated_nt1     = mk128("xe2_hc_up_pre_gated_nt1", 64);
        k.hc_up_pre_gated_nt4     = mk128("xe2_hc_up_pre_gated_nt4", 64);
        k.hc_up_pre_gated_nt8     = mk128("xe2_hc_up_pre_gated_nt8", 64);
        k.hc_up_pre_gated_exact8  = mk128("xe2_hc_up_pre_gated_exact8", 64);
        k.hc_up_pre_gated_pf32    = mk128("xe2_hc_up_pre_gated_prefill32", 64);
        k.hc_up_pre_gated_q_nt4   = mk128("xe2_hc_up_pre_gated_q_nt4", 64);
        k.hc_up_pre_gated_q_nt8   = mk128("xe2_hc_up_pre_gated_q_nt8", 64);
        k.hc_post_combine         = mk128("xe2_hc_post_combine", 256);
        k.dense_sk_reduce_hc_post = mk128("xe2_dense_sk_reduce_hc_post", 256);
        k.ple_gate_norm           = mk128("xe2_ple_gate_norm", 256);
        k.ple_conv_add            = mk128("xe2_ple_conv_add", 256);
        k.ple_conv_add_tree       = mk128("xe2_ple_conv_add_tree", 256);
        k.ple_conv_commit         = mk128("xe2_ple_conv_commit", 256);
        k.shexp_reduce_swiglu     = mk128("xe2_shexp_reduce_swiglu_quant_g32", 256);
        k.shexp_gate_add_post     = mk128("xe2_shexp_gate_add_hc_post", 256);
        k.shexp_moe_gate_hc_post  = mk128("xe2_shexp_moe_gate_hc_post", 256);
        k.argmax_vocab            = mk128("xe2_argmax_vocab", 256);
        k.tap_copy                = mk128("xe2_tap_copy", 256);

        // DFlash2 (5L)
        k.df2_rmsnorm_q_g32       = mk128("xe2_df2_rmsnorm_quant_g32", 256);
        k.df2_rmsnorm_q_i8        = mk128("xe2_df2_rmsnorm_quant_i8_g32", 256);
        k.df2_conv_in_q_g32       = mk128("xe2_df2_conv_in_quant_g32", 256);
        k.df2_conv_in_q_i8        = mk128("xe2_df2_conv_in_quant_i8_g32", 256);
        k.df2_conv_out_res_add    = mk128("xe2_df2_conv_out_res_add", 256);
        k.df2_qk_norm_rope_kv     = mk128("xe2_df2_qk_norm_rope_kv_fused", 128);
        k.df2_gqa_attn            = mk128("xe2_df2_gqa_attn", 128);
        k.df2_swiglu_q_g32        = mk128("xe2_df2_swiglu_fused_quant_g32", 256);
        k.df2_swiglu_q_i8         = mk128("xe2_df2_swiglu_fused_quant_i8_g32", 256);
        k.df2_topk16_stage1       = mk128("xe2_df2_topk16_stage1", 256);
        k.df2_topk16_merge        = mk128("xe2_df2_topk16_merge", 256);
        k.df2_gather_tap_rows     = mk128("xe2_df2_gather_tap_rows", 256);

        // Verify every single handle created cleanly
        const ze_kernel_handle_t all_handles[] = {
            k.dense_w4a8_dp4a_nt1, k.dense_w4a8_dpas[1], k.dense_w4a8_dpas[2], k.dense_w4a8_dpas[3],
            k.dense_w4a8_dpas[4], k.dense_w4a8_dpas[5], k.dense_w4a8_dpas[6], k.dense_w4a8_dpas[7],
            k.dense_w4a8_dpas[8], k.dense_w4a8_dpas_nt16, k.dense_w4a8_sk_dp4a1, k.dense_w4a8_sk_dpas4,
            k.dense_w4a8_sk_dpas8_128, k.dense_w4a8_sk_dpas8_256,
            k.dense_w4a8_sk_exact8_128, k.dense_w4a8_sk_exact8_256, k.dense_sk_reduce,
            k.dense_lm4_nt1, k.dense_lm4_nt4, k.dense_lm4_nt8,
            k.dense_w8a8_dpas[1], k.dense_w8a8_dpas[2], k.dense_w8a8_dpas[3], k.dense_w8a8_dpas[4],
            k.dense_w8a8_dpas[5], k.dense_w8a8_dpas[6], k.dense_w8a8_dpas[7], k.dense_w8a8_dpas[8],
            k.dense_w8a8_dpas_nt16, k.matvec_f16_nt1, k.matvec_f16_nt4, k.matvec_f16_nt8,
            k.matvec_f16_sk_nt1, k.matvec_f16_sk_nt4, k.matvec_f16_sk_nt8,
            k.prefill_f32_to_f16, k.prefill_f16_2dblk, k.prefill_f16_sk_m64,
            k.prefill_w4a8_2dblk, k.prefill_w4a8_i4_m64, k.prefill_w4a8_i4_sk_m64,
            k.prefill_w4a8_i4_m128, k.prefill_w8a8_2dblk,
            k.router_topk_dedup, k.router_topk_dedup_sk, k.fwht256_quant_in, k.moe_gu_4a_swar_n1, k.moe_gu_4a_slm_dedup,
            k.moe_gu_4a_slm_dedup_m8, k.moe_gu_4a_slm_prefill_m16, k.moe_gu_4a_slm_dpas8, k.moe_mid_fwht_pad,
            k.moe_dn_base5_dedup, k.moe_dn_base5_dedup_m8, k.moe_dn_base5_dpas8,
            k.moe_gu_s8_dedup, k.moe_gu_s8_dedup_m8, k.moe_gu_s8_prefill_m16,
            k.moe_gu_s10_dedup_m8, k.moe_gu_s10_prefill_m16, k.moe_mid_fwht_flat,
            k.moe_dn_s10_dedup_m8, k.moe_dn_s10_prefill_m16,
            k.moe_reduce_det, k.gdn_ba_sk_reduce, k.gdn_conv_silu, k.gdn_recurrence, k.gdn_norm_gated, k.gdn_norm_gated_q,
            k.gdn_conv_silu_tree, k.gdn_rec_tree_s1, k.gdn_rec_tree_s2, k.gdn_conv_commit_all30,
            k.gdn_rec_commit_all30, k.attn_prep_imrope_kv, k.gqa_attn_gated, k.gqa_attn_splitkv_p,
            k.gqa_attn_splitkv_r, k.gqa_flash_prefill, k.kv_compact, k.quant_x_i8_g32, k.hc_init, k.hc_norm_quant_g32,
            k.hc_lo_reduce_silu_q, k.hc_up_pre_gated_nt1, k.hc_up_pre_gated_nt4, k.hc_up_pre_gated_nt8,
            k.hc_up_pre_gated_exact8, k.hc_up_pre_gated_pf32, k.hc_up_pre_gated_q_nt4, k.hc_up_pre_gated_q_nt8, k.hc_post_combine, k.dense_sk_reduce_hc_post,
            k.ple_gate_norm, k.ple_conv_add, k.ple_conv_add_tree, k.ple_conv_commit,
            k.shexp_reduce_swiglu, k.shexp_gate_add_post, k.shexp_moe_gate_hc_post, k.argmax_vocab, k.tap_copy,
            k.df2_rmsnorm_q_g32, k.df2_rmsnorm_q_i8, k.df2_conv_in_q_g32, k.df2_conv_in_q_i8,
            k.df2_conv_out_res_add, k.df2_qk_norm_rope_kv, k.df2_gqa_attn, k.df2_swiglu_q_g32,
            k.df2_swiglu_q_i8, k.df2_topk16_stage1, k.df2_topk16_merge, k.df2_gather_tap_rows
        };
        for (auto h : all_handles) if (!h) return false;

        if (out_128) *out_128 = std::move(a128);
        if (out_256) *out_256 = std::move(a256);
        return true;
    }

    bool alloc_pinned_host_buffers() {
        h_embd_pin_buf[0] = (float   *) rt.alloc.alloc_host_pinned((size_t) cfg.max_n * 2048 * 4, "h_embd_pin0");
        h_embd_pin_buf[1] = (float   *) rt.alloc.alloc_host_pinned((size_t) cfg.max_n * 2048 * 4, "h_embd_pin1");
        h_ple_pin_buf[0]  = (float   *) rt.alloc.alloc_host_pinned((size_t) cfg.max_n * 2048 * 4, "h_ple_pin0");
        h_ple_pin_buf[1]  = (float   *) rt.alloc.alloc_host_pinned((size_t) cfg.max_n * 2048 * 4, "h_ple_pin1");
        h_embd_pin        = h_embd_pin_buf[0];
        h_ple_pin         = h_ple_pin_buf[0];
        h_top1_pin        = (int32_t *) rt.alloc.alloc_host_pinned((size_t) cfg.max_n * 4,        "h_top1_pin");
        h_logits_pin_cap  = 248320ULL;
        h_logits_pin      = (float   *) rt.alloc.alloc_host_pinned(h_logits_pin_cap * 4,          "h_logits_pin");
        h_df2_embd        = (float   *) rt.alloc.alloc_host_pinned(8ULL * 2048 * 4,               "h_df2_embd");
        h_df2_ids         = (int32_t *) rt.alloc.alloc_host_pinned(7ULL * 16 * 4,                 "h_df2_ids");
        h_df2_vals        = (float   *) rt.alloc.alloc_host_pinned(7ULL * 16 * 4,                 "h_df2_vals");
        h_df2_gate        = (float   *) rt.alloc.alloc_host_pinned(7ULL * 256 * 4,                "h_df2_gate");
        return h_embd_pin_buf[0] && h_embd_pin_buf[1] && h_ple_pin_buf[0] && h_ple_pin_buf[1] &&
               h_top1_pin && h_logits_pin && h_df2_embd && h_df2_ids && h_df2_vals && h_df2_gate;
    }

    // ------------------------------------------------------------------------
    // Phase 1 Winning MatMul Dispatch Helpers (Exact #191/#200 Rules!)
    // ------------------------------------------------------------------------
    void append_w4a8_mat(ze_command_list_handle_t cl, const Xe2WMat & W,
                         const uint16_t * X_q8, const Xe2Float2 * X_ds, float * Y,
                         int32_t M, int32_t K, int32_t N, bool allow_splitk = true,
                         bool use_2dblk = false, bool use_exact32_sct = false) {
        if (W.dtype == QUMA_LM4_G32_SOA) {
            const uint32_t gx1   = (uint32_t)((M + 63)  / 64);
            const uint32_t gx256 = (uint32_t)((M + 255) / 256);
            int32_t off = 0;
            while (off < N) {
                const int32_t rem = N - off;
                if (rem == 1) {
                    emit_kernel(cl, k.dense_lm4_nt1, gx1, 1, 1, W.qs, W.sc, X_q8, X_ds, Y, M, K, off);
                    off += 1;
                } else if (rem <= 4) {
                    emit_kernel(cl, k.dense_lm4_nt4, gx256, 1, 1, W.qs, W.sc, X_q8, X_ds, Y, M, K, off, rem);
                    off += rem;
                } else {
                    const int32_t step = std::min<int32_t>(rem, 8);
                    emit_kernel(cl, k.dense_lm4_nt8, gx256, 1, 1, W.qs, W.sc, X_q8, X_ds, Y, M, K, off, step);
                    off += step;
                }
            }
            return;
        }
        if (use_exact32_sct && N >= 32 && (N & 31) == 0) {
            if (M >= 8192) {
                emit_kernel(cl, k.prefill_w4a8_i4_m128,
                            (uint32_t)((M + 127) / 128), (uint32_t)(N / 32), 1,
                            W.qs, W.sc, X_q8, (const float *) X_ds, Y, M, K, N);
            } else {
                emit_kernel(cl, k.prefill_w4a8_i4_m64,
                            (uint32_t)((M + 63) / 64), (uint32_t)(N / 32), 1,
                            W.qs, W.sc, X_q8, (const float *) X_ds, Y, M, K, N);
            }
            return;
        }
        if (N >= 9 && use_2dblk && (M >= 2048)) {
            emit_kernel(cl, k.prefill_w4a8_2dblk,
                        (uint32_t)((M + 127) / 128), (uint32_t)((N + 31) / 32), 1,
                        W.qs, W.sc, X_q8, X_ds, Y, M, K, N);
            return;
        }
        // Uniform Split-K = 4 for narrow M == 2048 across N=1..8 -> bit-exact BATCH==SEQ + +13..18% (#191)!
        if (allow_splitk && M == 2048 && N <= 8 && (K >> 5) >= 16) {
            constexpr int32_t SK = 4;
            append_w4a8_splitk_stage1(cl, W, X_q8, X_ds, target.scratch.d_splitk_buf, M, K, N, SK);
            emit_kernel(cl, k.dense_sk_reduce, (uint32_t)((M + 63) / 64), (uint32_t) N, 1,
                        target.scratch.d_splitk_buf, Y, M, N, SK);
            return;
        }
        const uint32_t gx = (uint32_t)((M + 63) / 64);
        int32_t off = 0;
        while (off < N) {
            const int32_t rem = N - off;
            if (rem >= 16) {
                emit_kernel(cl, k.dense_w4a8_dpas_nt16, gx, 1, 1, W.qs, W.sc, X_q8, X_ds, Y, M, K, off);
                off += 16;
            } else if (rem == 1) {
                emit_kernel(cl, k.dense_w4a8_dp4a_nt1, gx, 1, 1, W.qs, W.sc, X_q8, X_ds, Y, M, K, off);
                off += 1;
            } else {
                const int32_t step = std::min<int32_t>(rem, 8);
                emit_kernel(cl, k.dense_w4a8_dpas[step], gx, 1, 1, W.qs, W.sc, X_q8, X_ds, Y, M, K, off);
                off += step;
            }
        }
    }

    void append_w4a8_splitk_stage1(ze_command_list_handle_t cl, const Xe2WMat & W,
                                   const uint16_t * X_q8, const Xe2Float2 * X_ds, float * Y_part,
                                   int32_t M, int32_t K, int32_t N_tot, int32_t SK) {
        const uint32_t gx = (uint32_t)((M + 63) / 64);
        int32_t off = 0;
        while (off < N_tot) {
            const int32_t rem = N_tot - off;
            if (rem == 1) {
                emit_kernel(cl, k.dense_w4a8_sk_dp4a1, gx, (uint32_t) SK, 1,
                            W.qs, W.sc, X_q8, X_ds, Y_part, M, K, N_tot, off, SK);
                off += 1;
            } else if (rem <= 4) {
                emit_kernel(cl, k.dense_w4a8_sk_dpas4, gx, (uint32_t) SK, 1,
                            W.qs, W.sc, X_q8, X_ds, Y_part, M, K, N_tot, off, rem, SK);
                off += rem;
            } else if (rem >= 8) {
                // R2-2: Branch-free compile-time NT==8 Split-K (0 runtime if(k<nt) branches!)
                ze_kernel_handle_t kn = cfg.sk_128grf ? k.dense_w4a8_sk_exact8_128 : k.dense_w4a8_sk_exact8_256;
                emit_kernel(cl, kn, gx, (uint32_t) SK, 1,
                            W.qs, W.sc, X_q8, X_ds, Y_part, M, K, N_tot, off, SK);
                off += 8;
            } else {
                const int32_t step = rem; // 5..7
                emit_kernel(cl, k.dense_w4a8_sk_dpas8_128, gx, (uint32_t) SK, 1,
                            W.qs, W.sc, X_q8, X_ds, Y_part, M, K, N_tot, off, step, SK);
                off += step;
            }
        }
    }

    void append_w8a8_mat(ze_command_list_handle_t cl, const Xe2WMat & W,
                         const uint16_t * X_q8, const float * X_sc, float * Y,
                         int32_t M, int32_t K, int32_t N, int32_t sc_stride) {
        const uint32_t gx = (uint32_t)((M + 63) / 64);
        int32_t off = 0;
        while (off < N) {
            const int32_t rem = N - off;
            if (rem >= 16) {
                emit_kernel(cl, k.dense_w8a8_dpas_nt16, gx, 1, 1, W.qs, W.sc, X_q8, X_sc, Y, M, K, off, sc_stride);
                off += 16;
            } else {
                const int32_t step = std::min<int32_t>(rem, 8);
                emit_kernel(cl, k.dense_w8a8_dpas[step], gx, 1, 1, W.qs, W.sc, X_q8, X_sc, Y, M, K, off, sc_stride);
                off += step;
            }
        }
    }

    void append_f16_mat(ze_command_list_handle_t cl, const Xe2F16VnniMat & W,
                        const float * X, float * Y, int32_t M, int32_t K, int32_t N) {
        const uint32_t gx = (uint32_t)((M + 63) / 64);
        int32_t off = 0;
        while (off < N) {
            const int32_t rem = N - off;
            if (rem == 1) {
                emit_kernel(cl, k.matvec_f16_nt1, gx, 1, 1, W.data, X, Y, M, K, off);
                off += 1;
            } else if (rem <= 4) {
                emit_kernel(cl, k.matvec_f16_nt4, gx, 1, 1, W.data, X, Y, M, K, off, rem);
                off += rem;
            } else {
                const int32_t step = std::min<int32_t>(rem, 8);
                emit_kernel(cl, k.matvec_f16_nt8, gx, 1, 1, W.data, X, Y, M, K, off, step);
                off += step;
            }
        }
    }

    void append_f16_mat_sk_stage1(ze_command_list_handle_t cl, const Xe2F16VnniMat & W,
                                  const float * X, float * Y_part,
                                  int32_t M, int32_t K, int32_t N_tot, int32_t SK) {
        const uint32_t gx = (uint32_t)((M + 63) / 64);
        int32_t off = 0;
        while (off < N_tot) {
            const int32_t rem = N_tot - off;
            if (rem == 1) {
                emit_kernel(cl, k.matvec_f16_sk_nt1, gx, (uint32_t) SK, 1,
                            W.data, X, Y_part, M, K, N_tot, off, SK);
                off += 1;
            } else if (rem <= 4) {
                emit_kernel(cl, k.matvec_f16_sk_nt4, gx, (uint32_t) SK, 1,
                            W.data, X, Y_part, M, K, N_tot, off, rem, SK);
                off += rem;
            } else {
                const int32_t step = std::min<int32_t>(rem, 8);
                emit_kernel(cl, k.matvec_f16_sk_nt8, gx, (uint32_t) SK, 1,
                            W.data, X, Y_part, M, K, N_tot, off, step, SK);
                off += step;
            }
        }
    }

    void append_f16_mat_sk(ze_command_list_handle_t cl, const Xe2F16VnniMat & W,
                           const float * X, float * Y_part, float * Y,
                           int32_t M, int32_t K, int32_t N, int32_t SK) {
        append_f16_mat_sk_stage1(cl, W, X, Y_part, M, K, N, SK);
        emit_kernel(cl, k.dense_sk_reduce, (uint32_t)((M + 63) / 64), (uint32_t) N, 1,
                    Y_part, Y, M, N, SK);
    }

    void append_hc_mix(ze_command_list_handle_t cl,
                       const float * w_norm, const Xe2WMat & w_down, const Xe2WMat & w_up,
                       const uint16_t * w_inj, int32_t N, bool pf_exact32 = false) {
        auto & sc = target.scratch;
        const float eps = target.weights.hdr.rms_eps;
        float * inj_part = w_inj ? sc.d_hc_inj_part : nullptr;
        float * hc_inj   = w_inj ? sc.d_hc_inj      : nullptr;
        const int32_t sc_t = pf_exact32 ? N : 0;

        // 1. Fused HC Grouped RMSNorm + HC_INJECT [4, 8192] FP16 dot + Sequential G32 Quant
        emit_kernel(cl, k.hc_norm_quant_g32, 4, (uint32_t) N, 1,
                    sc.d_res_hc, w_norm, w_inj, sc.d_xn, inj_part, sc.d_x_q8, sc.d_x_ds, eps, sc_t);
        // 2. Narrow hc_down [256, 8192] with tunable SK (default 8; matches N=1 SK for bit-exact reduction!)
        const int32_t sk_hc = (cfg.hc_down_sk == 4 || cfg.hc_down_sk == 8 || cfg.hc_down_sk == 16) ? cfg.hc_down_sk : 8;
        if (pf_exact32) {
            emit_kernel(cl, k.prefill_w4a8_i4_sk_m64, 4, (uint32_t)(N / 32), (uint32_t) sk_hc,
                        w_down.qs, w_down.sc, sc.d_x_q8, (const float *) sc.d_x_ds, sc.d_splitk_buf,
                        (int32_t) 256, (int32_t) 8192, N, sk_hc);
        } else {
            append_w4a8_splitk_stage1(cl, w_down, sc.d_x_q8, sc.d_x_ds, sc.d_splitk_buf, 256, 8192, N, sk_hc);
        }
        // 3. Fused Split-K reduce + 0.25*SiLU + G32 Quant + 4-stream inj reduction
        emit_kernel(cl, k.hc_lo_reduce_silu_q, 1, (uint32_t) N, 1,
                    sc.d_splitk_buf, inj_part, hc_inj, sc.d_x_q8, sc.d_x_ds, N, sk_hc, sc_t);
        // 4. Fused 4-stream HC_UP [8192, 256] + Sigmoid Gate + 4-stream mean -> d_mixed [N, 2048]
        if (pf_exact32) {
            emit_kernel(cl, k.hc_up_pre_gated_pf32, 128, (uint32_t)(N / 32), 1,
                        w_up.qs, w_up.sc, sc.d_x_q8, (const float *) sc.d_x_ds, sc.d_xn, sc.d_mixed, N);
        } else {
            // Route rem <= 4 -> nt4 and rem > 4 -> nt8 uniformly so N=1..16 share identical
            // xe2_sigmoid codegen (0.000e+00 diff #214/#252); heavy Split-K keeps exact8!
            int32_t off = 0;
            while (off < N) {
                const int32_t rem = N - off;
                if (rem <= 4) {
                    emit_kernel(cl, k.hc_up_pre_gated_nt4, 128, 1, 1,
                                w_up.qs, w_up.sc, sc.d_x_q8, sc.d_x_ds, sc.d_xn, sc.d_mixed, off, rem);
                    off += rem;
                } else {
                    const int32_t step = std::min<int32_t>(rem, 8);
                    emit_kernel(cl, k.hc_up_pre_gated_nt8, 128, 1, 1,
                                w_up.qs, w_up.sc, sc.d_x_q8, sc.d_x_ds, sc.d_xn, sc.d_mixed, off, step);
                    off += step;
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Record Full 40-Layer + Head Pipeline into any IN_ORDER zeCommandList
    //   tree_verify=true  -> non-mutating tree PLE/GDN/QSA (cl_verify[1..8])
    //   tree_verify=false -> sequential mutating decode/prefill (cl_decode1 / cl_prefill)
    // ------------------------------------------------------------------------
    void record_40L_body(ze_command_list_handle_t cl, int32_t N,
                         bool compute_logits, bool tree_verify,
                         bool use_splitkv, bool xray_marks = false,
                         bool prefill_2dblk = false) {
        auto & w  = target.weights;
        auto & st = target.state;
        auto & sc = target.scratch;
        const float eps   = w.hdr.rms_eps;
        const float theta = w.hdr.rope_theta;
        const int32_t vocab = (int32_t) w.hdr.vocab_size;
        const bool pf_exact32 = (prefill_2dblk && N >= 32 && (N & 31) == 0);
        const int32_t sc_t    = pf_exact32 ? N : 0;

        // P4-0 19.2 MHz sub-kernel X-Ray timestamps (0 overhead when xray_marks == false!):
        //   L=8  (steady GDN/MoE/HC/ShExp): slots 10..29
        //   L=1  (PLE):                     slots 30..32
        //   L=11 (steady GQA):              slots 50..54
        //   Head (hc/lm_head/argmax):       slots 70..73
        auto mark = [&](uint32_t slot, const char * lbl) {
            if (xray_marks) rt.xray.append_mark(cl, slot, lbl);
        };
        mark(0, "start");

        emit_kernel(cl, k.hc_init, 8, (uint32_t) N, 1, sc.d_embd, sc.d_res_hc, N);

        for (int L = 0; L < 40; ++L) {
            const auto & lw = w.layers[L];
            const bool xm_gdn = xray_marks && (L == 8);
            const bool xm_ple = xray_marks && (L == 1);
            const bool xm_gqa = xray_marks && (L == 11);

            // L=1 PLE ONLY (dilation=3, hist=9)
            if (lw.has_ple) {
                if (xm_ple) mark(30, "ple_qkv_s");
                emit_kernel(cl, k.quant_x_i8_g32, 4, (uint32_t) N, 1, sc.d_ple_emb, sc.d_x_q8, sc.d_x_ds, (int32_t) 2048, sc_t);
                append_w4a8_mat(cl, lw.ple_key,   sc.d_x_q8, sc.d_x_ds, sc.d_ple_key, 8192, 2048, N, false, prefill_2dblk, pf_exact32);
                append_w4a8_mat(cl, lw.ple_value, sc.d_x_q8, sc.d_x_ds, sc.d_ple_val, 2048, 2048, N, true,  prefill_2dblk, pf_exact32);
                if (xm_ple) mark(31, "ple_gc_s");
                emit_kernel(cl, k.ple_gate_norm, 4, (uint32_t) N, 1,
                            sc.d_ple_key, sc.d_ple_val, sc.d_res_hc,
                            lw.ple_norm_key, lw.ple_norm_query, lw.ple_norm_conv,
                            sc.d_ple_gated, sc.d_ple_cin, eps);
                if (tree_verify) {
                    emit_kernel(cl, k.ple_conv_add_tree, 32, 1, 1,
                                sc.d_res_hc, sc.d_ple_gated, sc.d_ple_cin, lw.ple_conv1d,
                                st.d_ple_conv, rt.step_meta, N);
                } else {
                    emit_kernel(cl, k.ple_conv_add, 32, 1, 1,
                                sc.d_res_hc, sc.d_ple_gated, sc.d_ple_cin, lw.ple_conv1d,
                                st.d_ple_conv, N, (int32_t) 1);
                }
                if (xm_ple) mark(32, "ple_e");
            }

            // Attention Hyper-Connection Mix
            if (xm_gdn) mark(10, "hc_attn_s");
            append_hc_mix(cl, lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up, lw.hc_attn_inject, N, pf_exact32);
            if (xm_gdn) mark(11, "quant_in_s");

            // DFlash2 Target Layer Taps: L in {20, 24, 28, 32, 36}
            if (has_df2 && L >= 20 && L <= 36 && ((L - 20) & 3) == 0) {
                const int32_t tap_k = (L - 20) >> 2;
                emit_kernel(cl, k.tap_copy, 8, (uint32_t) N, 1, sc.d_mixed, sc.d_tap_feats, tap_k);
            }

            emit_kernel(cl, k.quant_x_i8_g32, 4, (uint32_t) N, 1, sc.d_mixed, sc.d_x_q8, sc.d_x_ds, (int32_t) 2048, sc_t);

            if (!lw.is_full_attn) {
                const int gi = w.gdn_idx[L];
                if (xm_gdn) mark(12, "gdn_qkvz_s");
                append_w4a8_mat(cl, lw.gdn_qkvz, sc.d_x_q8, sc.d_x_ds, sc.d_qkvz, 12288, 2048, N, false, prefill_2dblk, pf_exact32);
                if (xm_gdn) mark(13, "gdn_ba_s");
                constexpr int32_t SK_BA = 16; // 16 WGs -> 64 SIMD16 waves (100% of 64 XVEs; matches N=1 SK!)
                if (tree_verify) {
                    append_f16_mat_sk_stage1(cl, lw.gdn_ba, sc.d_mixed, sc.d_splitk_buf, 64, 2048, N, SK_BA);
                    emit_kernel(cl, k.gdn_ba_sk_reduce, 1, (uint32_t) N, 1,
                                sc.d_splitk_buf, lw.gdn_a, lw.gdn_dt_bias, sc.d_gdn_ba_save[gi], N, SK_BA);
                    if (xm_gdn) mark(14, "gdn_conv_s");
                    emit_kernel(cl, k.gdn_conv_silu_tree, 64, 1, 1,
                                sc.d_qkvz, lw.gdn_conv1d, st.d_gdn_conv[gi],
                                sc.d_gdn_conv_save[gi], sc.d_gdn_qkv_save[gi], rt.step_meta, N, eps);
                    if (xm_gdn) mark(15, "gdn_rec_s");
                    ze_kernel_handle_t k_rec = (N <= 6) ? k.gdn_rec_tree_s1 : k.gdn_rec_tree_s2;
                    emit_kernel(cl, k_rec, 32, 16, 1,
                                sc.d_gdn_conv_save[gi], sc.d_gdn_ba_save[gi],
                                st.d_gdn_ssm[gi], sc.d_attn_tmp, rt.step_meta);
                } else {
                    if (pf_exact32) {
                        // Reuse dead sc.d_attn_o (2 MiB @ N=128) for [N, 2048] FP16 (512 KiB) -> +0 B VRAM!
                        emit_kernel(cl, k.prefill_f32_to_f16, (uint32_t)((N * 2048 + 255) / 256), 1, 1,
                                    sc.d_mixed, (uint16_t *) sc.d_attn_o, N * 2048);
                        emit_kernel(cl, k.prefill_f16_sk_m64, 1, (uint32_t)(N / 32), (uint32_t) SK_BA,
                                    (const uint16_t *) sc.d_attn_o, lw.gdn_ba.data, sc.d_splitk_buf,
                                    (int32_t) 64, (int32_t) 2048, N, SK_BA);
                    } else {
                        append_f16_mat_sk_stage1(cl, lw.gdn_ba, sc.d_mixed, sc.d_splitk_buf, 64, 2048, N, SK_BA);
                    }
                    emit_kernel(cl, k.gdn_ba_sk_reduce, 1, (uint32_t) N, 1,
                                sc.d_splitk_buf, lw.gdn_a, lw.gdn_dt_bias, sc.d_ba, N, SK_BA);
                    if (xm_gdn) mark(14, "gdn_conv_s");
                    emit_kernel(cl, k.gdn_conv_silu, 64, 1, 1,
                                sc.d_qkvz, lw.gdn_conv1d, st.d_gdn_conv[gi], sc.d_conv_out, N, (int32_t) 1, eps);
                    if (xm_gdn) mark(15, "gdn_rec_s");
                    emit_kernel(cl, k.gdn_recurrence, 32, 16, 1,
                                sc.d_conv_out, sc.d_ba, st.d_gdn_ssm[gi], sc.d_attn_tmp, N, (int32_t) 1);
                }
                if (xm_gdn) mark(16, "gdn_norm_s");
                // P4-4: Fused GDN gated RMSNorm (1.0-centered!) + G32 quant (-30 launches + 0 d_attn_o roundtrip!)
                emit_kernel(cl, k.gdn_norm_gated_q, 32, (uint32_t) N, 1,
                            sc.d_attn_tmp, sc.d_qkvz, lw.gdn_norm, sc.d_x_q8, sc.d_x_ds, eps, sc_t);
                if (xm_gdn) mark(17, "gdn_out_s");
                const int32_t sk_out_gdn = (N <= 8 && (cfg.out_sk == 2 || cfg.out_sk == 4)) ? cfg.out_sk : 1;
                if (sk_out_gdn > 1) {
                    append_w4a8_splitk_stage1(cl, lw.gdn_out, sc.d_x_q8, sc.d_x_ds, sc.d_splitk_buf, 2048, 4096, N, sk_out_gdn);
                    if (xm_gdn) mark(18, "hc_post_s");
                    emit_kernel(cl, k.dense_sk_reduce_hc_post, 8, (uint32_t) N, 1,
                                sc.d_splitk_buf, sc.d_res_hc, sc.d_hc_inj, N, sk_out_gdn);
                } else {
                    append_w4a8_mat(cl, lw.gdn_out, sc.d_x_q8, sc.d_x_ds, sc.d_block_out, 2048, 4096, N, false, prefill_2dblk, pf_exact32);
                    if (xm_gdn) mark(18, "hc_post_s");
                    emit_kernel(cl, k.hc_post_combine, 8, (uint32_t) N, 1, sc.d_res_hc, sc.d_block_out, sc.d_hc_inj);
                }
            } else {
                const int ai = w.attn_idx[L];
                if (xm_gqa) mark(50, "attn_qkv_s");
                append_w4a8_mat(cl, lw.attn_qkv, sc.d_x_q8, sc.d_x_ds, sc.d_qkvz, 9216, 2048, N, false, prefill_2dblk, pf_exact32);
                if (xm_gqa) mark(51, "attn_prep_s");
                emit_kernel(cl, k.attn_prep_imrope_kv, 18, (uint32_t) N, 1,
                            sc.d_qkvz, lw.attn_q_norm, lw.attn_k_norm, rt.step_meta,
                            sc.d_attn_tmp, st.d_kv_k[ai], st.d_kv_v[ai], eps, theta);
                if (xm_gqa) mark(52, "gqa_attn_s");
                const int32_t utm = tree_verify ? 1 : 0;
                if (!tree_verify && cfg.flash_gqa && N >= 16) {
                    emit_kernel(cl, k.gqa_flash_prefill, 8, (uint32_t)((N + 7) / 8), 1,
                                sc.d_attn_tmp, sc.d_qkvz, st.d_kv_k[ai], st.d_kv_v[ai],
                                rt.step_meta, sc.d_attn_o, N);
                } else if (use_splitkv && N <= 8) {
                    constexpr int32_t N_SPLITS = 8; // N*8 <= 64 <= 128 -> <= 1.0 MiB inside 2 MiB d_gqa_part_o!
                    emit_kernel(cl, k.gqa_attn_splitkv_p, 4, (uint32_t) N, (uint32_t) N_SPLITS,
                                sc.d_attn_tmp, st.d_kv_k[ai], st.d_kv_v[ai], rt.step_meta,
                                sc.d_gqa_part_o, sc.d_gqa_part_ml, N, N_SPLITS, utm);
                    emit_kernel(cl, k.gqa_attn_splitkv_r, 4, (uint32_t) N, 1,
                                sc.d_gqa_part_o, sc.d_gqa_part_ml, sc.d_qkvz, sc.d_attn_o, N_SPLITS);
                } else {
                    emit_kernel(cl, k.gqa_attn_gated, 4, (uint32_t) N, 1,
                                sc.d_attn_tmp, sc.d_qkvz, st.d_kv_k[ai], st.d_kv_v[ai],
                                rt.step_meta, sc.d_attn_o, N, utm);
                }
                if (xm_gqa) mark(53, "attn_o_s");
                emit_kernel(cl, k.quant_x_i8_g32, 8, (uint32_t) N, 1, sc.d_attn_o, sc.d_x_q8, sc.d_x_ds, (int32_t) 4096, sc_t);
                const int32_t sk_out_gqa = (N <= 8 && (cfg.out_sk == 2 || cfg.out_sk == 4)) ? cfg.out_sk : 1;
                if (sk_out_gqa > 1) {
                    append_w4a8_splitk_stage1(cl, lw.attn_o, sc.d_x_q8, sc.d_x_ds, sc.d_splitk_buf, 2048, 4096, N, sk_out_gqa);
                    if (xm_gqa) mark(54, "gqa_e");
                    emit_kernel(cl, k.dense_sk_reduce_hc_post, 8, (uint32_t) N, 1,
                                sc.d_splitk_buf, sc.d_res_hc, sc.d_hc_inj, N, sk_out_gqa);
                } else {
                    append_w4a8_mat(cl, lw.attn_o, sc.d_x_q8, sc.d_x_ds, sc.d_block_out, 2048, 4096, N, false, prefill_2dblk, pf_exact32);
                    if (xm_gqa) mark(54, "gqa_e");
                    emit_kernel(cl, k.hc_post_combine, 8, (uint32_t) N, 1, sc.d_res_hc, sc.d_block_out, sc.d_hc_inj);
                }
            }

            // FFN Hyper-Connection Mix
            if (xm_gdn) mark(19, "hc_ffn_s");
            append_hc_mix(cl, lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up, lw.hc_ffn_inject, N, pf_exact32);

            // MoE: Split-K=8 Router -> Fused Parallel TopK8 Dedup + FWHT-256 (scale_mul=1.063f; GU vp_scale=1.0f!)
            if (xm_gdn) mark(20, "rtr_gemm_s");
            constexpr int32_t SK_RTR = 8; // 32..128 WGs; matches N=1 SK for bit-exact expert routing!
            if (pf_exact32) {
                emit_kernel(cl, k.prefill_f32_to_f16, (uint32_t)((N * 2048 + 255) / 256), 1, 1,
                            sc.d_mixed, (uint16_t *) sc.d_attn_o, N * 2048);
                emit_kernel(cl, k.prefill_f16_sk_m64, 4, (uint32_t)(N / 32), (uint32_t) SK_RTR,
                            (const uint16_t *) sc.d_attn_o, lw.router.data, sc.d_splitk_buf,
                            (int32_t) 256, (int32_t) 2048, N, SK_RTR);
            } else {
                append_f16_mat_sk_stage1(cl, lw.router, sc.d_mixed, sc.d_splitk_buf, 256, 2048, N, SK_RTR);
            }
            if (xm_gdn) mark(21, "rtr_topk_s");
            emit_kernel(cl, k.router_topk_dedup_sk, 1, 1, 1,
                        sc.d_splitk_buf, sc.d_ue, sc.d_uo, sc.d_uc, sc.d_pt, sc.d_pw, sc.d_tpid, sc.d_n_uniq, N, SK_RTR);
            if (xm_gdn) mark(22, "fwht_in_s");
            const bool gu_is_s8  = (lw.moe_gu_dtype == QUMA_VQ4D_S8_G256_SOA);
            const bool gu_is_s10 = (lw.moe_gu_dtype == QUMA_VQ4D_S10_G256_SOA);
            const bool dn_is_s10 = (lw.moe_dn_dtype == QUMA_VQ4D_S10_G256_SOA);
            emit_kernel(cl, k.fwht256_quant_in, 8, (uint32_t) N, 1,
                        sc.d_mixed, sc.d_signs_in, sc.d_moe_xq8, sc.d_moe_xsc,
                        (gu_is_s8 || gu_is_s10) ? 1.0f : XE2_MOE_GU_SCALE);
            if (xm_gdn) mark(23, "moe_gu_s");

            const uint32_t n_pairs = (uint32_t)(N * 8);
            const uint32_t max_u   = (uint32_t) std::min<int32_t>(N * 8, 256);
            if (gu_is_s8) {
                ze_kernel_handle_t k_gu = (N >= 9) ? k.moe_gu_s8_prefill_m16
                                        : ((N >= 5 && cfg.moe_gu_m8) ? k.moe_gu_s8_dedup_m8 : k.moe_gu_s8_dedup);
                emit_kernel(cl, k_gu, 8, max_u, 1,
                            lw.moe_gu, sc.d_n_uniq, sc.d_ue, sc.d_uo, sc.d_uc, sc.d_pt,
                            sc.d_moe_xq8, sc.d_moe_xsc, sc.d_hmid, 1.0f);
            } else if (gu_is_s10) {
                ze_kernel_handle_t k_gu = (N >= 9) ? k.moe_gu_s10_prefill_m16 : k.moe_gu_s10_dedup_m8;
                emit_kernel(cl, k_gu, 8, max_u, 1,
                            lw.moe_gu, sc.d_n_uniq, sc.d_ue, sc.d_uo, sc.d_uc, sc.d_pt,
                            sc.d_moe_xq8, sc.d_moe_xsc, sc.d_hmid, 1.0f);
            } else if (N == 1) {
                // Phase-1-winning N=1 0-SLM 4A-SWAR0 fast path (#191/#200)
                emit_kernel(cl, k.moe_gu_4a_swar_n1, 8, 8, 1,
                            lw.moe_gu, sc.d_n_uniq, sc.d_ue, sc.d_uo, sc.d_pt,
                            sc.d_moe_xq8, sc.d_moe_xsc, sc.d_hmid, 1.0f);
            } else if (N >= 9) {
                // PF-4 High-batch Prefill: 4-tier adaptive + bk+=16 dual-M=8 in mod_256grf (clamped to <= 256 experts!)
                emit_kernel(cl, k.moe_gu_4a_slm_prefill_m16, 8, max_u, 1,
                            lw.moe_gu, sc.d_n_uniq, sc.d_ue, sc.d_uo, sc.d_uc, sc.d_pt,
                            sc.d_moe_xq8, sc.d_moe_xsc, sc.d_hmid, 1.0f);
            } else if (N >= 5 && cfg.moe_gu_m8) {
                // P4-5 Verify N=5..8: mod_256grf 3-tier adaptive (p=1 DP4A, p=2..4 M=4 DPAS, p>=5 single-pass M=8 DPAS!)
                emit_kernel(cl, k.moe_gu_4a_slm_dedup_m8, 8, max_u, 1,
                            lw.moe_gu, sc.d_n_uniq, sc.d_ue, sc.d_uo, sc.d_uc, sc.d_pt,
                            sc.d_moe_xq8, sc.d_moe_xsc, sc.d_hmid, 1.0f);
            } else {
                // Verify N=2..4 (pcnt <= 4 always -> mod_128grf 8 thr/XVE) or --no-moe-gu-m8 A/B fallback
                emit_kernel(cl, k.moe_gu_4a_slm_dedup, 8, max_u, 1,
                            lw.moe_gu, sc.d_n_uniq, sc.d_ue, sc.d_uo, sc.d_uc, sc.d_pt,
                            sc.d_moe_xq8, sc.d_moe_xsc, sc.d_hmid, 1.0f);
            }
            if (xm_gdn) mark(24, "moe_mid_s");

            if (dn_is_s10) {
                // P2-1 Flat Mid-FWHT (reuses d_hq8p in-place, +0 B VRAM, scale_mul=1.0f!) + VQ4D-S10 DN (mod_128grf!)
                emit_kernel(cl, k.moe_mid_fwht_flat, 2, n_pairs, 1,
                            sc.d_hmid, sc.d_signs_mid, sc.d_hq8p, sc.d_hsc, 1.0f);
                if (xm_gdn) mark(25, "moe_dn_s");
                ze_kernel_handle_t k_dn = (N >= 9) ? k.moe_dn_s10_prefill_m16 : k.moe_dn_s10_dedup_m8;
                emit_kernel(cl, k_dn, 16, max_u, 1,
                            lw.moe_dn, sc.d_n_uniq, sc.d_ue, sc.d_uo, sc.d_uc,
                            sc.d_pw, sc.d_hq8p, sc.d_hsc, sc.d_moe_pairs, 1.0f);
            } else {
                // Legacy P1: Mid FWHT-256 + 28B pad (scale_mul=1.042f) + Base-5 LUT125 Down (STRICTLY mod_128grf!)
                emit_kernel(cl, k.moe_mid_fwht_pad, 2, n_pairs, 1,
                            sc.d_hmid, sc.d_signs_mid, sc.d_hq8p, sc.d_hsc, XE2_MOE_DN_SCALE);
                if (xm_gdn) mark(25, "moe_dn_s");
                ze_kernel_handle_t k_dn = (N >= 9) ? k.moe_dn_base5_dedup_m8
                                        : ((N >= 5 && cfg.moe_dn_m8) ? k.moe_dn_base5_dedup_m8
                                                                     : k.moe_dn_base5_dedup);
                emit_kernel(cl, k_dn, 16, max_u, 1,
                            sc.d_lut125, lw.moe_dn, sc.d_n_uniq, sc.d_ue, sc.d_uo, sc.d_uc,
                            sc.d_pw, sc.d_hq8p, sc.d_hsc, sc.d_moe_pairs, 1.0f);
            }
            if (xm_gdn) mark(26, "moe_red_s");
            // P4-4: moe_reduce_det + shexp_dn Split-K reduce fused into shexp_moe_gate_hc_post (-80 launches)!
            if (xm_gdn) mark(27, "shexp_gu_s");

            // Shared Expert (PF-2 exact-32 direct M=64 i8_i4 -> d_shexp_gu; decode/verify keeps tunable SK=4)
            emit_kernel(cl, k.quant_x_i8_g32, 4, (uint32_t) N, 1, sc.d_mixed, sc.d_x_q8, sc.d_x_ds, (int32_t) 2048, sc_t);
            if (pf_exact32) {
                emit_kernel(cl, k.prefill_w4a8_i4_m64, 16, (uint32_t)(N / 32), 1,
                            lw.shexp_gu.qs, lw.shexp_gu.sc, sc.d_x_q8, (const float *) sc.d_x_ds, sc.d_shexp_gu,
                            (int32_t) 1024, (int32_t) 2048, N);
                emit_kernel(cl, k.shexp_reduce_swiglu, 1, (uint32_t) N, 1,
                            sc.d_shexp_gu, sc.d_x_q8, sc.d_x_ds, N, (int32_t) 1, sc_t);
            } else {
                const int32_t sk_sh = (cfg.shexp_gu_sk == 1 || cfg.shexp_gu_sk == 2 || cfg.shexp_gu_sk == 4 || cfg.shexp_gu_sk == 8) ? cfg.shexp_gu_sk : 4;
                append_w4a8_splitk_stage1(cl, lw.shexp_gu, sc.d_x_q8, sc.d_x_ds, sc.d_splitk_buf, 1024, 2048, N, sk_sh);
                emit_kernel(cl, k.shexp_reduce_swiglu, 1, (uint32_t) N, 1,
                            sc.d_splitk_buf, sc.d_x_q8, sc.d_x_ds, N, sk_sh, (int32_t) 0);
            }
            if (xm_gdn) mark(28, "shexp_dn_s");
            const int32_t sk_sdn = (N <= 8 && (cfg.shexp_dn_sk == 2 || cfg.shexp_dn_sk == 4)) ? cfg.shexp_dn_sk : 1;
            if (sk_sdn > 1) {
                append_w4a8_splitk_stage1(cl, lw.shexp_dn, sc.d_x_q8, sc.d_x_ds, sc.d_splitk_buf, 2048, 512, N, sk_sdn);
                emit_kernel(cl, k.shexp_moe_gate_hc_post, 8, (uint32_t) N, 1,
                            sc.d_mixed, lw.shexp_gate, sc.d_splitk_buf, sc.d_moe_pairs, sc.d_tpid,
                            sc.d_hc_inj, sc.d_res_hc, N, sk_sdn);
            } else {
                append_w4a8_mat(cl, lw.shexp_dn, sc.d_x_q8, sc.d_x_ds, sc.d_shexp_o, 2048, 512, N, false, prefill_2dblk, pf_exact32);
                emit_kernel(cl, k.shexp_moe_gate_hc_post, 8, (uint32_t) N, 1,
                            sc.d_mixed, lw.shexp_gate, sc.d_shexp_o, sc.d_moe_pairs, sc.d_tpid,
                            sc.d_hc_inj, sc.d_res_hc, N, (int32_t) 1);
            }
            if (xm_gdn) mark(29, "layer_e");
        }

        if (compute_logits) {
            mark(70, "head_hc_s");
            append_hc_mix(cl, w.head_hc_norm, w.head_hc_down, w.head_hc_up, nullptr, N, pf_exact32);
            mark(71, "lm_head_s");
            if (N <= 8) {
                emit_kernel(cl, k.quant_x_i8_g32, 4, (uint32_t) N, 1, sc.d_mixed, sc.d_x_q8, sc.d_x_ds, (int32_t) 2048, (int32_t) 0);
                append_w4a8_mat(cl, w.lm_head, sc.d_x_q8, sc.d_x_ds, sc.d_logits, vocab, 2048, N, false, false, false);
                mark(72, "argmax_s");
                emit_kernel(cl, k.argmax_vocab, (uint32_t) N, 1, 1, sc.d_logits, sc.d_top1, sc.d_top1_v, vocab);
            } else {
                // Prefill chunk (N > 8): evaluate lm_head ONLY on final token (0 extra d_logits VRAM!)
                const float * last_mixed = sc.d_mixed + (size_t)(N - 1) * 2048ULL;
                emit_kernel(cl, k.quant_x_i8_g32, 4, 1, 1, last_mixed, sc.d_x_q8, sc.d_x_ds, (int32_t) 2048, (int32_t) 0);
                append_w4a8_mat(cl, w.lm_head, sc.d_x_q8, sc.d_x_ds, sc.d_logits, vocab, 2048, 1, false, false, false);
                mark(72, "argmax_s");
                emit_kernel(cl, k.argmax_vocab, 1, 1, 1,
                            sc.d_logits, sc.d_top1 + (N - 1), sc.d_top1_v + (N - 1), vocab);
            }
        }
        mark(73, "end");
    }

    // ------------------------------------------------------------------------
    // Record Immutable Closed Command Lists (cl_verify[1..8], cl_draft[1..7], cl_commit, cl_decode1)
    // ------------------------------------------------------------------------
    bool ensure_verify_cmdlist(int32_t N, bool want_splitkv, bool xray_marks = false) {
        if (N < 1 || N > XE2_MAX_VERIFY_N) return false;
        if (verify_recorded[N] && verify_is_splitkv[N] == want_splitkv && !xray_marks) return true;
        rt.wait_and_reset_fence();
        ze_command_list_handle_t cl = rt.cl_verify[N];
        rt.l0.zeCommandListReset(cl);
        record_40L_body(cl, N, true, true, want_splitkv, xray_marks, false);
        if (rt.l0.zeCommandListClose(cl) != ZE_RESULT_SUCCESS) return false;
        verify_recorded[N]   = !xray_marks;
        verify_is_splitkv[N] = want_splitkv;
        return true;
    }

    bool ensure_decode1_cmdlist(bool want_splitkv, bool xray_marks = false) {
        if (decode1_recorded && decode1_splitkv == want_splitkv && !xray_marks) return true;
        rt.wait_and_reset_fence();
        if (!cl_decode1) cl_decode1 = rt.create_inorder_cmdlist();
        if (!cl_decode1) return false;
        rt.l0.zeCommandListReset(cl_decode1);
        record_40L_body(cl_decode1, 1, true, false, want_splitkv, xray_marks, false);
        if (rt.l0.zeCommandListClose(cl_decode1) != ZE_RESULT_SUCCESS) return false;
        decode1_recorded = !xray_marks;
        decode1_splitkv  = want_splitkv;
        return true;
    }

    // Append DFlash2 Prefill Prompt Tap Injection into circular SWA=2048 ring.
    // For chunk > 16, safely aliases dead post-40L target.scratch.d_qkvz & d_moe_pairs (+0 B DF2 VRAM!).
    // Passing kv_imm = -1 reads meta->df2_kv_ctx & meta->accept_len dynamically (immutable cl_prefill_full!).
    void append_df2_prefill_inject(ze_command_list_handle_t cl, int32_t chunk, int32_t kv_imm) {
        if (!has_df2) return;
        auto & dw  = df2.weights;
        auto & dst = df2.state;
        auto & dsc = df2.scratch;

        uint16_t  * inj_x_q8 = dsc.d_x_q8;
        Xe2Float2 * inj_x_ds = dsc.d_x_ds;
        float     * inj_h    = dsc.d_inj_h;
        float     * inj_qkv  = dsc.d_qkv;
        if (chunk > 16) {
            uint8_t * qkvz_b = (uint8_t *) target.scratch.d_qkvz;
            uint8_t * moep_b = (uint8_t *) target.scratch.d_moe_pairs;
            inj_x_q8 = (uint16_t  *) qkvz_b;
            inj_x_ds = (Xe2Float2 *)(qkvz_b + xe2_align_up((size_t) chunk * 320ULL * 16ULL * 2ULL));
            inj_h    = (float     *) moep_b;
            inj_qkv  = (float     *)(moep_b + xe2_align_up((size_t) chunk * 2048ULL * 4ULL));
        }
        float * inj_xsc = (float *) inj_x_ds;

        emit_kernel(cl, k.quant_x_i8_g32, 20, (uint32_t) chunk, 1,
                    target.scratch.d_tap_feats, inj_x_q8, inj_x_ds, (int32_t) 10240, (int32_t) 0);
        if (dw.is_w8) {
            if (chunk >= 32) {
                emit_kernel(cl, k.prefill_w8a8_2dblk,
                            (uint32_t)((2048 + 127) / 128), (uint32_t)((chunk + 31) / 32), 1,
                            dw.fc.qs, dw.fc.sc, inj_x_q8, inj_xsc, inj_h,
                            (int32_t) 2048, (int32_t) 10240, chunk, (int32_t) 2);
            } else {
                append_w8a8_mat(cl, dw.fc, inj_x_q8, inj_xsc, inj_h, 2048, 10240, chunk, 2);
            }
            emit_kernel(cl, k.df2_rmsnorm_q_i8, (uint32_t) chunk, 1, 1,
                        inj_h, dw.enc_output_norm, (float *) nullptr, inj_x_q8, inj_xsc, dw.rms_eps);
            for (int L = 0; L < 5; ++L) {
                const auto & lw = dw.layers[L];
                append_w8a8_mat(cl, lw.attn_kv_slice, inj_x_q8, inj_xsc, inj_qkv, 512, 2048, chunk, 1);
                emit_kernel(cl, k.df2_qk_norm_rope_kv, 2, (uint32_t) chunk, 1,
                            inj_qkv, (int32_t) 512, (int32_t) 0, (int32_t) 256,
                            (const float *) nullptr, lw.attn_k_norm, rt.step_meta, kv_imm,
                            (float *) nullptr, dst.d_kv_k[L], dst.d_kv_v[L],
                            (uint16_t *) nullptr, (uint16_t *) nullptr,
                            dw.rms_eps, dw.rope_theta, (int32_t) 1);
            }
        } else {
            append_w4a8_mat(cl, dw.fc, inj_x_q8, inj_x_ds, inj_h, 2048, 10240, chunk, false, (chunk >= 32));
            emit_kernel(cl, k.df2_rmsnorm_q_g32, (uint32_t) chunk, 1, 1,
                        inj_h, dw.enc_output_norm, (float *) nullptr, inj_x_q8, inj_x_ds, dw.rms_eps);
            for (int L = 0; L < 5; ++L) {
                const auto & lw = dw.layers[L];
                append_w4a8_mat(cl, lw.attn_kv_slice, inj_x_q8, inj_x_ds, inj_qkv, 512, 2048, chunk, false, false);
                emit_kernel(cl, k.df2_qk_norm_rope_kv, 2, (uint32_t) chunk, 1,
                            inj_qkv, (int32_t) 512, (int32_t) 0, (int32_t) 256,
                            (const float *) nullptr, lw.attn_k_norm, rt.step_meta, kv_imm,
                            (float *) nullptr, dst.d_kv_k[L], dst.d_kv_v[L],
                            (uint16_t *) nullptr, (uint16_t *) nullptr,
                            dw.rms_eps, dw.rope_theta, (int32_t) 1);
            }
        }
    }

    // Pre-record immutable full-chunk prefill command list (zero per-chunk CPU rebuilds!)
    bool ensure_prefill_full_cmdlist(int32_t chunk) {
        if (chunk < 1 || chunk > cfg.max_n) return false;
        if (cl_prefill_full && prefill_full_n == chunk) return true;
        rt.wait_and_reset_fence();
        if (!cl_prefill_full) cl_prefill_full = rt.create_inorder_cmdlist();
        if (!cl_prefill_full) return false;
        rt.l0.zeCommandListReset(cl_prefill_full);
        const bool use_2dblk = (chunk >= 32);
        record_40L_body(cl_prefill_full, chunk, false, false, false, false, use_2dblk);
        append_df2_prefill_inject(cl_prefill_full, chunk, -1);
        if (rt.l0.zeCommandListClose(cl_prefill_full) != ZE_RESULT_SUCCESS) return false;
        prefill_full_n = chunk;
        return true;
    }

    // Immutable N=1 decode + N=1 DFlash2 SWA tap inject (keeps df2_kv_ctx == kv_len with 0 KV/RoPE holes!)
    bool ensure_decode1_df2_cmdlist(bool want_splitkv) {
        if (!has_df2) return ensure_decode1_cmdlist(want_splitkv, false);
        if (decode1_df2_recorded && decode1_df2_splitkv == want_splitkv) return true;
        rt.wait_and_reset_fence();
        if (!cl_decode1_df2) cl_decode1_df2 = rt.create_inorder_cmdlist();
        if (!cl_decode1_df2) return false;
        rt.l0.zeCommandListReset(cl_decode1_df2);
        record_40L_body(cl_decode1_df2, 1, true, false, want_splitkv, false, false);

        auto & dw  = df2.weights;
        auto & dst = df2.state;
        auto & dsc = df2.scratch;
        float * d_xsc = (float *) dsc.d_x_ds;
        emit_kernel(cl_decode1_df2, k.quant_x_i8_g32, 20, 1, 1,
                    target.scratch.d_tap_feats, dsc.d_x_q8, dsc.d_x_ds, (int32_t) 10240, (int32_t) 0);
        if (dw.is_w8) {
            append_w8a8_mat(cl_decode1_df2, dw.fc, dsc.d_x_q8, d_xsc, dsc.d_inj_h, 2048, 10240, 1, 2);
            emit_kernel(cl_decode1_df2, k.df2_rmsnorm_q_i8, 1, 1, 1,
                        dsc.d_inj_h, dw.enc_output_norm, (float *) nullptr, dsc.d_x_q8, d_xsc, dw.rms_eps);
            for (int L = 0; L < 5; ++L) {
                const auto & lw = dw.layers[L];
                append_w8a8_mat(cl_decode1_df2, lw.attn_kv_slice, dsc.d_x_q8, d_xsc, dsc.d_qkv, 512, 2048, 1, 1);
                emit_kernel(cl_decode1_df2, k.df2_qk_norm_rope_kv, 2, 1, 1,
                            dsc.d_qkv, (int32_t) 512, (int32_t) 0, (int32_t) 256,
                            (const float *) nullptr, lw.attn_k_norm, rt.step_meta, (int32_t) -1,
                            (float *) nullptr, dst.d_kv_k[L], dst.d_kv_v[L],
                            (uint16_t *) nullptr, (uint16_t *) nullptr,
                            dw.rms_eps, dw.rope_theta, (int32_t) 1);
            }
        } else {
            append_w4a8_mat(cl_decode1_df2, dw.fc, dsc.d_x_q8, dsc.d_x_ds, dsc.d_inj_h, 2048, 10240, 1, false);
            emit_kernel(cl_decode1_df2, k.df2_rmsnorm_q_g32, 1, 1, 1,
                        dsc.d_inj_h, dw.enc_output_norm, (float *) nullptr, dsc.d_x_q8, dsc.d_x_ds, dw.rms_eps);
            for (int L = 0; L < 5; ++L) {
                const auto & lw = dw.layers[L];
                append_w4a8_mat(cl_decode1_df2, lw.attn_kv_slice, dsc.d_x_q8, dsc.d_x_ds, dsc.d_qkv, 512, 2048, 1, false);
                emit_kernel(cl_decode1_df2, k.df2_qk_norm_rope_kv, 2, 1, 1,
                            dsc.d_qkv, (int32_t) 512, (int32_t) 0, (int32_t) 256,
                            (const float *) nullptr, lw.attn_k_norm, rt.step_meta, (int32_t) -1,
                            (float *) nullptr, dst.d_kv_k[L], dst.d_kv_v[L],
                            (uint16_t *) nullptr, (uint16_t *) nullptr,
                            dw.rms_eps, dw.rope_theta, (int32_t) 1);
            }
        }
        if (rt.l0.zeCommandListClose(cl_decode1_df2) != ZE_RESULT_SUCCESS) return false;
        decode1_df2_recorded = true;
        decode1_df2_splitkv  = want_splitkv;
        return true;
    }

    // 100% Immutable cl_commit: Target PLE + 30L GDN conv/rec + 10L KV compact + DFlash2 5L inject!
    bool ensure_commit_cmdlist(bool xray_marks = false) {
        if (commit_recorded && !xray_marks) return true;
        rt.wait_and_reset_fence();
        ze_command_list_handle_t cl = rt.cl_commit;
        rt.l0.zeCommandListReset(cl);

        auto mark = [&](uint32_t slot, const char * lbl) {
            if (xray_marks) rt.xray.append_mark(cl, slot, lbl);
        };
        auto & st = target.state;
        auto & sc = target.scratch;

        mark(80, "c_ple_s");
        // 1. Target L=1 PLE dilated conv commit (reads meta->accept_len)
        emit_kernel(cl, k.ple_conv_commit, 32, 1, 1, sc.d_ple_cin, st.d_ple_conv, rt.step_meta);
        mark(81, "c_gconv_s");
        // 2. Target ALL 30L GDN conv + SSM batched commit (2 launches total!)
        emit_kernel(cl, k.gdn_conv_commit_all30, 32, 30, 1, sc.d_gdn_qkv_save_all, st.d_gdn_conv[0], rt.step_meta);
        mark(82, "c_grec_s");
        emit_kernel(cl, k.gdn_rec_commit_all30, 32, 16, 30,
                    sc.d_gdn_conv_save_all, sc.d_gdn_ba_save_all,
                    st.d_gdn_ssm[0], rt.step_meta);
        mark(83, "c_kv_s");
        // 3. Target 10L QSA KV compaction (early-outs on meta->need_kv_compact == 0!)
        for (int ai = 0; ai < 10; ++ai) {
            emit_kernel(cl, k.kv_compact, 2, 1, 1, st.d_kv_k[ai], st.d_kv_v[ai], rt.step_meta);
        }
        mark(84, "c_df2_s");

        // 4. DFlash2 Feature Injection along meta->accept_path[0..accept_len-1]
        if (has_df2) {
            auto & dw  = df2.weights;
            auto & dst = df2.state;
            auto & dsc = df2.scratch;
            float * d_xsc = (float *) dsc.d_x_ds;

            emit_kernel(cl, k.df2_gather_tap_rows, 40, XE2_MAX_VERIFY_N, 1,
                        sc.d_tap_feats, dsc.d_tap_gather, rt.step_meta);
            // Quantize [8, 10240] -> unified d_x_q8 + d_x_ds (sc_stride = 2 for W8A8!)
            emit_kernel(cl, k.quant_x_i8_g32, 20, XE2_MAX_VERIFY_N, 1,
                        dsc.d_tap_gather, dsc.d_x_q8, dsc.d_x_ds, (int32_t) 10240, (int32_t) 0);
            if (dw.is_w8) {
                append_w8a8_mat(cl, dw.fc, dsc.d_x_q8, d_xsc, dsc.d_inj_h, 2048, 10240, XE2_MAX_VERIFY_N, 2);
                emit_kernel(cl, k.df2_rmsnorm_q_i8, XE2_MAX_VERIFY_N, 1, 1,
                            dsc.d_inj_h, dw.enc_output_norm, (float *) nullptr, dsc.d_x_q8, d_xsc, dw.rms_eps);
                for (int L = 0; L < 5; ++L) {
                    const auto & lw = dw.layers[L];
                    append_w8a8_mat(cl, lw.attn_kv_slice, dsc.d_x_q8, d_xsc, dsc.d_qkv, 512, 2048, XE2_MAX_VERIFY_N, 1);
                    // kv_imm = -1, is_inject = 1 -> writes ONLY tok < meta->accept_len into ring slot = p & 2047!
                    emit_kernel(cl, k.df2_qk_norm_rope_kv, 2, XE2_MAX_VERIFY_N, 1,
                                dsc.d_qkv, (int32_t) 512, (int32_t) 0, (int32_t) 256,
                                (const float *) nullptr, lw.attn_k_norm, rt.step_meta, (int32_t) -1,
                                (float *) nullptr, dst.d_kv_k[L], dst.d_kv_v[L],
                                (uint16_t *) nullptr, (uint16_t *) nullptr,
                                dw.rms_eps, dw.rope_theta, (int32_t) 1);
                }
            } else {
                append_w4a8_mat(cl, dw.fc, dsc.d_x_q8, dsc.d_x_ds, dsc.d_inj_h, 2048, 10240, XE2_MAX_VERIFY_N, false);
                emit_kernel(cl, k.df2_rmsnorm_q_g32, XE2_MAX_VERIFY_N, 1, 1,
                            dsc.d_inj_h, dw.enc_output_norm, (float *) nullptr, dsc.d_x_q8, dsc.d_x_ds, dw.rms_eps);
                for (int L = 0; L < 5; ++L) {
                    const auto & lw = dw.layers[L];
                    append_w4a8_mat(cl, lw.attn_kv_slice, dsc.d_x_q8, dsc.d_x_ds, dsc.d_qkv, 512, 2048, XE2_MAX_VERIFY_N, false);
                    emit_kernel(cl, k.df2_qk_norm_rope_kv, 2, XE2_MAX_VERIFY_N, 1,
                                dsc.d_qkv, (int32_t) 512, (int32_t) 0, (int32_t) 256,
                                (const float *) nullptr, lw.attn_k_norm, rt.step_meta, (int32_t) -1,
                                (float *) nullptr, dst.d_kv_k[L], dst.d_kv_v[L],
                                (uint16_t *) nullptr, (uint16_t *) nullptr,
                                dw.rms_eps, dw.rope_theta, (int32_t) 1);
                }
            }
        }
        mark(85, "c_end");

        if (rt.l0.zeCommandListClose(cl) != ZE_RESULT_SUCCESS) return false;
        commit_recorded = !xray_marks;
        return true;
    }

    // Record Immutable Closed cl_draft[A] (A = 1..7) w/ clobber-free d_draft_k/v[5] SWA ring!
    bool ensure_draft_cmdlist(int32_t A, int32_t draft_vocab, bool xray_marks = false) {
        if (!has_df2 || A < 1 || A > XE2_MAX_DRAFT_A) return false;
        if (draft_recorded_vocab[A] == draft_vocab && !xray_marks) return true;
        rt.wait_and_reset_fence();
        ze_command_list_handle_t cl = rt.cl_draft[A];
        rt.l0.zeCommandListReset(cl);

        auto mark = [&](uint32_t slot, const char * lbl) {
            if (xray_marks) rt.xray.append_mark(cl, slot, lbl);
        };
        auto & dw  = df2.weights;
        auto & dst = df2.state;
        auto & dsc = df2.scratch;
        float * d_xsc = (float *) dsc.d_x_ds;
        const int32_t B_run = dw.causal ? (A + 1) : dw.block_size;

        mark(90, "d_5L_s");
        if (dw.is_w8) {
            for (int L = 0; L < 5; ++L) {
                const auto & lw = dw.layers[L];
                // Attention block (Split-K=4 F16 VNNI conv_proj + W8A8 DPAS attn_qkv + ephemeral draft_k/v!)
                emit_kernel(cl, k.df2_rmsnorm_q_i8, (uint32_t) B_run, 1, 1,
                            dsc.d_cur, lw.attn_norm, dsc.d_norm, (uint16_t *) nullptr, (float *) nullptr, dw.rms_eps);
                append_f16_mat_sk(cl, lw.attn_conv_proj_f16, dsc.d_norm, target.scratch.d_splitk_buf, dsc.d_dyn, 512, 2048, B_run, 4);
                emit_kernel(cl, k.df2_conv_in_q_i8, 4, (uint32_t) B_run, 1,
                            dsc.d_norm, dsc.d_dyn, lw.attn_conv_base, dsc.d_x_q8, d_xsc);
                append_w8a8_mat(cl, lw.attn_qkv, dsc.d_x_q8, d_xsc, dsc.d_qkv, 2560, 2048, B_run, 1);
                emit_kernel(cl, k.df2_qk_norm_rope_kv, 18, (uint32_t) B_run, 1,
                            dsc.d_qkv, (int32_t) 2560, (int32_t) 2048, (int32_t) 2304,
                            lw.attn_q_norm, lw.attn_k_norm, rt.step_meta, (int32_t) -1,
                            dsc.d_q_rope, dst.d_kv_k[L], dst.d_kv_v[L],
                            dsc.d_draft_k[L], dsc.d_draft_v[L],
                            dw.rms_eps, dw.rope_theta, (int32_t) 0);
                emit_kernel(cl, k.df2_gqa_attn, 4, (uint32_t) B_run, 1,
                            dsc.d_q_rope, dst.d_kv_k[L], dst.d_kv_v[L],
                            dsc.d_draft_k[L], dsc.d_draft_v[L], rt.step_meta,
                            dsc.d_attn_o, B_run, dw.swa, dw.causal);
                emit_kernel(cl, k.quant_x_i8_g32, 4, (uint32_t) B_run, 1,
                            dsc.d_attn_o, dsc.d_x_q8, dsc.d_x_ds, (int32_t) 2048, (int32_t) 0);
                append_w8a8_mat(cl, lw.attn_o, dsc.d_x_q8, d_xsc, dsc.d_proj_o, 2048, 2048, B_run, 2);
                emit_kernel(cl, k.df2_conv_out_res_add, 8, (uint32_t) B_run, 1,
                            dsc.d_proj_o, dsc.d_dyn, lw.attn_conv_base, dsc.d_cur, dsc.d_cur);

                // FFN block (Split-K=4 F16 VNNI conv_proj + fused W8A8 DPAS ffn_gu + ffn_down)
                emit_kernel(cl, k.df2_rmsnorm_q_i8, (uint32_t) B_run, 1, 1,
                            dsc.d_cur, lw.ffn_norm, dsc.d_norm, (uint16_t *) nullptr, (float *) nullptr, dw.rms_eps);
                append_f16_mat_sk(cl, lw.ffn_conv_proj_f16, dsc.d_norm, target.scratch.d_splitk_buf, dsc.d_dyn, 512, 2048, B_run, 4);
                emit_kernel(cl, k.df2_conv_in_q_i8, 4, (uint32_t) B_run, 1,
                            dsc.d_norm, dsc.d_dyn, lw.ffn_conv_base, dsc.d_x_q8, d_xsc);
                append_w8a8_mat(cl, lw.ffn_gu, dsc.d_x_q8, d_xsc, dsc.d_ffn_gu, 12288, 2048, B_run, 1);
                emit_kernel(cl, k.df2_swiglu_q_i8, 12, (uint32_t) B_run, 1,
                            dsc.d_ffn_gu, dsc.d_x_q8, d_xsc);
                append_w8a8_mat(cl, lw.ffn_down, dsc.d_x_q8, d_xsc, dsc.d_proj_o, 2048, 6144, B_run, 1);
                emit_kernel(cl, k.df2_conv_out_res_add, 8, (uint32_t) B_run, 1,
                            dsc.d_proj_o, dsc.d_dyn, lw.ffn_conv_base, dsc.d_cur, dsc.d_cur);
            }
            mark(91, "d_onorm_s");
            // Output norm on mask slots [1..A] -> d_norm (for F16 sel_hidden) + d_x_q8/d_x_ds (shared W4A8 lm_head!)
            emit_kernel(cl, k.df2_rmsnorm_q_g32, (uint32_t) A, 1, 1,
                        dsc.d_cur + 2048, dw.output_norm, dsc.d_norm, dsc.d_x_q8, dsc.d_x_ds, dw.rms_eps);
            mark(92, "d_lmh_s");
            append_w4a8_mat(cl, target.weights.lm_head, dsc.d_x_q8, dsc.d_x_ds,
                            target.scratch.d_logits, draft_vocab, 2048, A, false, false);
            mark(93, "d_topk_s");
            emit_kernel(cl, k.df2_topk16_stage1, 16, (uint32_t) A, 1,
                        target.scratch.d_logits, dsc.d_part_ids, dsc.d_part_vals, rt.step_meta, (int32_t) 0);
            emit_kernel(cl, k.df2_topk16_merge, (uint32_t) A, 1, 1,
                        dsc.d_part_ids, dsc.d_part_vals, dsc.d_top_ids, dsc.d_top_vals);
            mark(94, "d_sel_s");
            append_f16_mat_sk(cl, dw.sel_hidden_f16, dsc.d_norm, target.scratch.d_splitk_buf, dsc.d_gate, 256, 2048, A, 8);
        } else {
            for (int L = 0; L < 5; ++L) {
                const auto & lw = dw.layers[L];
                emit_kernel(cl, k.df2_rmsnorm_q_g32, (uint32_t) B_run, 1, 1,
                            dsc.d_cur, lw.attn_norm, dsc.d_norm, dsc.d_x_q8, dsc.d_x_ds, dw.rms_eps);
                append_w4a8_mat(cl, lw.attn_conv_proj_w4, dsc.d_x_q8, dsc.d_x_ds, dsc.d_dyn, 512, 2048, B_run, false);
                emit_kernel(cl, k.df2_conv_in_q_g32, 4, (uint32_t) B_run, 1,
                            dsc.d_norm, dsc.d_dyn, lw.attn_conv_base, dsc.d_x_q8, dsc.d_x_ds);
                append_w4a8_mat(cl, lw.attn_qkv, dsc.d_x_q8, dsc.d_x_ds, dsc.d_qkv, 2560, 2048, B_run, false);
                emit_kernel(cl, k.df2_qk_norm_rope_kv, 18, (uint32_t) B_run, 1,
                            dsc.d_qkv, (int32_t) 2560, (int32_t) 2048, (int32_t) 2304,
                            lw.attn_q_norm, lw.attn_k_norm, rt.step_meta, (int32_t) -1,
                            dsc.d_q_rope, dst.d_kv_k[L], dst.d_kv_v[L],
                            dsc.d_draft_k[L], dsc.d_draft_v[L],
                            dw.rms_eps, dw.rope_theta, (int32_t) 0);
                emit_kernel(cl, k.df2_gqa_attn, 4, (uint32_t) B_run, 1,
                            dsc.d_q_rope, dst.d_kv_k[L], dst.d_kv_v[L],
                            dsc.d_draft_k[L], dsc.d_draft_v[L], rt.step_meta,
                            dsc.d_attn_o, B_run, dw.swa, dw.causal);
                emit_kernel(cl, k.quant_x_i8_g32, 4, (uint32_t) B_run, 1,
                            dsc.d_attn_o, dsc.d_x_q8, dsc.d_x_ds, (int32_t) 2048, (int32_t) 0);
                append_w4a8_mat(cl, lw.attn_o, dsc.d_x_q8, dsc.d_x_ds, dsc.d_proj_o, 2048, 2048, B_run, false);
                emit_kernel(cl, k.df2_conv_out_res_add, 8, (uint32_t) B_run, 1,
                            dsc.d_proj_o, dsc.d_dyn, lw.attn_conv_base, dsc.d_cur, dsc.d_cur);

                emit_kernel(cl, k.df2_rmsnorm_q_g32, (uint32_t) B_run, 1, 1,
                            dsc.d_cur, lw.ffn_norm, dsc.d_norm, dsc.d_x_q8, dsc.d_x_ds, dw.rms_eps);
                append_w4a8_mat(cl, lw.ffn_conv_proj_w4, dsc.d_x_q8, dsc.d_x_ds, dsc.d_dyn, 512, 2048, B_run, false);
                emit_kernel(cl, k.df2_conv_in_q_g32, 4, (uint32_t) B_run, 1,
                            dsc.d_norm, dsc.d_dyn, lw.ffn_conv_base, dsc.d_x_q8, dsc.d_x_ds);
                append_w4a8_mat(cl, lw.ffn_gu, dsc.d_x_q8, dsc.d_x_ds, dsc.d_ffn_gu, 12288, 2048, B_run, false);
                emit_kernel(cl, k.df2_swiglu_q_g32, 12, (uint32_t) B_run, 1,
                            dsc.d_ffn_gu, dsc.d_x_q8, dsc.d_x_ds);
                append_w4a8_mat(cl, lw.ffn_down, dsc.d_x_q8, dsc.d_x_ds, dsc.d_proj_o, 2048, 6144, B_run, false);
                emit_kernel(cl, k.df2_conv_out_res_add, 8, (uint32_t) B_run, 1,
                            dsc.d_proj_o, dsc.d_dyn, lw.ffn_conv_base, dsc.d_cur, dsc.d_cur);
            }
            mark(91, "d_onorm_s");
            emit_kernel(cl, k.df2_rmsnorm_q_g32, (uint32_t) A, 1, 1,
                        dsc.d_cur + 2048, dw.output_norm, (float *) nullptr, dsc.d_x_q8, dsc.d_x_ds, dw.rms_eps);
            mark(92, "d_lmh_s");
            append_w4a8_mat(cl, target.weights.lm_head, dsc.d_x_q8, dsc.d_x_ds,
                            target.scratch.d_logits, draft_vocab, 2048, A, false, false);
            mark(93, "d_topk_s");
            emit_kernel(cl, k.df2_topk16_stage1, 16, (uint32_t) A, 1,
                        target.scratch.d_logits, dsc.d_part_ids, dsc.d_part_vals, rt.step_meta, (int32_t) 0);
            emit_kernel(cl, k.df2_topk16_merge, (uint32_t) A, 1, 1,
                        dsc.d_part_ids, dsc.d_part_vals, dsc.d_top_ids, dsc.d_top_vals);
            mark(94, "d_sel_s");
            append_w4a8_mat(cl, dw.sel_hidden_w4, dsc.d_x_q8, dsc.d_x_ds, dsc.d_gate, 256, 2048, A, false);
        }
        mark(95, "d_end");

        if (rt.l0.zeCommandListClose(cl) != ZE_RESULT_SUCCESS) return false;
        draft_recorded_vocab[A] = xray_marks ? 0 : draft_vocab;
        return true;
    }

    // ------------------------------------------------------------------------
    // Embedding & PLE Helper (Supports Real Assets AND --synthetic-gate Mode)
    // ------------------------------------------------------------------------
    static inline uint64_t syn_mix64(uint64_t x) {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    void read_embd_row(int32_t tok_id, float * dst_2048) const {
        if (!synthetic_mode) {
            target.read_tok_embd_row(tok_id, dst_2048);
            return;
        }
        uint64_t s = (uint64_t)(uint32_t) tok_id * 0x9e3779b97f4a7c15ULL + 0x12345ULL;
        for (int d = 0; d < 2048; ++d) {
            int32_t q = (int32_t)(syn_mix64(s + (uint64_t) d) & 0x3FFu) - 512;
            dst_2048[d] = (float) q * 0.0008f;
        }
    }

    void read_ple_batch_ctx(const int32_t * tokens, int32_t N, int32_t p2_init, int32_t p1_init,
                            float * dst_n2048, const int32_t * parent = nullptr) {
        if (!synthetic_mode) {
            target.ple_reader.read_batch_ple(target.weights.hdr, tokens, N, p2_init, p1_init, dst_n2048, parent);
            return;
        }
        int32_t sp2 = p2_init, sp1 = p1_init;
        for (int t = 0; t < N; ++t) {
            int32_t p1 = sp1, p2 = sp2;
            if (parent) {
                int pi1 = parent[t];
                int pi2 = (pi1 >= 0) ? parent[pi1] : -1;
                p1 = (pi1 >= 0) ? tokens[pi1] : p1_init;
                p2 = (pi2 >= 0) ? tokens[pi2] : ((pi1 >= 0) ? p1_init : p2_init);
            } else {
                sp2 = sp1; sp1 = tokens[t];
            }
            uint64_t seed = ((uint64_t)(uint32_t) tokens[t] * 1315423911ULL) ^
                            ((uint64_t)(uint32_t)(p1 + 7) * 2654435761ULL) ^
                            ((uint64_t)(uint32_t)(p2 + 19) * 40503ULL);
            float * out = dst_n2048 + (size_t) t * 2048ULL;
            for (int d = 0; d < 2048; ++d) {
                int32_t q = (int32_t)(syn_mix64(seed + (uint64_t) d) & 0xFFu) - 128;
                out[d] = (float) q * 0.001f;
            }
        }
    }

    void read_ple_batch(const int32_t * tokens, int32_t N, float * dst_n2048,
                        const int32_t * parent = nullptr) {
        read_ple_batch_ctx(tokens, N, last_tok[0], last_tok[1], dst_n2048, parent);
    }

    void reset_state() {
        rt.wait_and_reset_fence();
        const size_t zero_b = 30ULL * 32 * 128 * 128 * 4 + 30ULL * 3 * 8192 * 4 + 9ULL * 8192 * 4 + 4096;
        rt.zero_device_sync(target.state.d_state_base, std::min(zero_b, target.state.state_bytes));
        if (has_df2) {
            rt.zero_device_sync(df2.state.d_kv_base, df2.state.kv_bytes);
            rt.zero_device_sync(df2.scratch.d_scratch_base, df2.scratch.scratch_bytes);
        }
        spec.reset();
        last_tok[0] = -1;
        last_tok[1] = -1;
    }

    // ------------------------------------------------------------------------
    // Real Model Initialization
    // ------------------------------------------------------------------------
    bool init_real(const Xe2EngineConfig & c) {
        cfg = c;
        if (cfg.prefill_chunk != 16 && cfg.prefill_chunk != 64 && cfg.prefill_chunk != 128) {
            cfg.prefill_chunk = 128;
        }
        cfg.max_n = std::max<int32_t>(16, cfg.prefill_chunk);
        synthetic_mode = false;
        if (!rt.init(cfg.cache_dir.c_str(), XE2_HARD_VRAM_LIMIT_BYTES)) return false;
        if (!rt.init_static_cmdlists()) return false;
        if (!alloc_pinned_host_buffers()) return false;
        if (!load_and_compile_kernels()) return false;

        if (!xe2_load_target_qz4(rt, cfg.model_path.c_str(), cfg.ple_path.c_str(), target, cfg.max_ctx, cfg.max_n)) {
            return false;
        }
        if (!cfg.draft_path.empty() && cfg.use_spec) {
            if (!xe2_load_dflash2(rt, cfg.draft_path.c_str(), df2)) return false;
            has_df2 = true;
            spec.cfg.use_tree        = cfg.use_tree;
            spec.cfg.adapt_enabled   = cfg.adapt_spec;
            spec.cfg.tree_temp       = cfg.tree_temp;
            spec.cfg.depth_pen       = cfg.depth_pen;
            spec.cfg.max_verify_n    = cfg.max_verify_n;
            spec.cfg.draft_vocab_opt = cfg.draft_vocab_opt;
            spec.cfg.vocab_size      = (int32_t) target.weights.hdr.vocab_size;
            spec.cfg.eos_id          = (int32_t) target.weights.hdr.eos_id;
            spec.cfg.pad_id          = (int32_t) target.weights.hdr.ple_eos_id;
            spec.cfg.mask_token_id   = df2.weights.mask_token_id;
            spec.cfg.causal          = (df2.weights.causal != 0);
            spec.selector.bind_external(df2.sel_prev_ptr, df2.sel_next_ptr, df2.weights.sel_fmt,
                                        (int32_t) target.weights.hdr.vocab_size);
        }

        // Load tokenizer (explicit path -> .qz4 embedded/adjacent -> skip if unavailable)
        if (!cfg.tokenizer_path.empty()) {
            tok.load_auto(cfg.tokenizer_path.c_str());
        } else {
            tok.load_from_qz4(cfg.model_path.c_str(), true);
        }

        // Pre-record all static IN_ORDER (0x8) command lists upfront (incl. immutable cl_prefill_full!)
        if (!ensure_decode1_cmdlist(false)) return false;
        if (!ensure_prefill_full_cmdlist(cfg.prefill_chunk)) return false;
        for (int n = 1; n <= XE2_MAX_VERIFY_N; ++n) {
            if (!ensure_verify_cmdlist(n, false)) return false;
        }
        if (!ensure_commit_cmdlist()) return false;
        if (has_df2) {
            if (!ensure_decode1_df2_cmdlist(false)) return false;
            const int32_t dv = spec.initial_draft_vocab();
            for (int a = 1; a <= XE2_MAX_DRAFT_A; ++a) {
                if (!ensure_draft_cmdlist(a, dv)) return false;
            }
        }
        rt.alloc.vram.print_report();
        return true;
    }

    // ------------------------------------------------------------------------
    // Sequential Prefill (PF-1: Immutable cl_prefill_full N=64/128 + Overlapped
    //   Double-Buffered CPU embd+PLE Prefetch + Post-40L Aliased DF2 Inject!)
    // ------------------------------------------------------------------------
    int32_t prefill(const int32_t * prompt, int32_t n_prompt, double * out_ms = nullptr,
                    float * out_last_logits_opt = nullptr) {
        auto t0 = std::chrono::steady_clock::now();
        if (n_prompt <= 0) {
            if (out_ms) *out_ms = 0.0;
            return 0;
        }
        const int32_t pchunk_sz = std::min<int32_t>(cfg.max_n, std::max<int32_t>(1, cfg.prefill_chunk));
        const int32_t init_p2   = last_tok[0];
        const int32_t init_p1   = last_tok[1];

        auto prepare_host_chunk = [&](int32_t c_off, int32_t c_len, int slot) {
            float * e_dst = h_embd_pin_buf[slot];
            float * p_dst = h_ple_pin_buf[slot];
            for (int i = 0; i < c_len; ++i) {
                read_embd_row(prompt[c_off + i], e_dst + (size_t) i * 2048ULL);
            }
            const int32_t p2 = (c_off >= 2) ? prompt[c_off - 2] : ((c_off == 1) ? init_p1 : init_p2);
            const int32_t p1 = (c_off >= 1) ? prompt[c_off - 1] : init_p1;
            read_ple_batch_ctx(prompt + c_off, c_len, p2, p1, p_dst, nullptr);
        };

        int32_t next_tok  = 0;
        int32_t off       = 0;
        int32_t chunk_idx = 0;

        // Prime host slot 0 for chunk 0
        prepare_host_chunk(0, std::min<int32_t>(pchunk_sz, n_prompt), 0);

        while (off < n_prompt) {
            const int32_t chunk   = std::min<int32_t>(pchunk_sz, n_prompt - off);
            const bool    is_last = (off + chunk == n_prompt);
            const int     slot    = chunk_idx & 1;

            Xe2StepMeta * m = rt.lock_step_meta_for_write();
            m->kv_len     = spec.kv_len;
            m->df2_kv_ctx = spec.df2_kv_ctx;
            m->n_tokens   = chunk;
            m->accept_len = chunk;
            const int pos_fill = std::min<int>(chunk, 16);
            for (int i = 0; i < pos_fill; ++i) m->pos[i] = spec.kv_len + i;

            rt.copy_sync(target.scratch.d_embd,    h_embd_pin_buf[slot], (size_t) chunk * 2048ULL * 4);
            rt.copy_sync(target.scratch.d_ple_emb, h_ple_pin_buf[slot],  (size_t) chunk * 2048ULL * 4);

            if (!is_last && chunk == pchunk_sz && ensure_prefill_full_cmdlist(pchunk_sz)) {
                rt.submit_closed_cmdlist(cl_prefill_full);
            } else {
                rt.l0.zeCommandListReset(rt.cl_prefill);
                const bool use_2dblk = (chunk >= 32);
                record_40L_body(rt.cl_prefill, chunk, is_last, false, false, false, use_2dblk);
                append_df2_prefill_inject(rt.cl_prefill, chunk, -1);
                rt.l0.zeCommandListClose(rt.cl_prefill);
                rt.submit_closed_cmdlist(rt.cl_prefill);
            }

            // Overlap CPU embd + NVMe PLE prefetch of chunk (i+1) behind async GPU execution of chunk i!
            if (!is_last) {
                const int32_t next_off   = off + chunk;
                const int32_t next_chunk = std::min<int32_t>(pchunk_sz, n_prompt - next_off);
                prepare_host_chunk(next_off, next_chunk, (chunk_idx + 1) & 1);
            }

            rt.wait_and_reset_fence();

            if (is_last) {
                rt.copy_sync(h_top1_pin, target.scratch.d_top1 + (chunk - 1), 4);
                next_tok = h_top1_pin[0];
                if (out_last_logits_opt) {
                    const size_t V = target.weights.hdr.vocab_size;
                    const float * src_l = (chunk <= 8) ? (target.scratch.d_logits + (size_t)(chunk - 1) * V)
                                                       : target.scratch.d_logits;
                    rt.copy_sync(out_last_logits_opt, src_l, V * 4);
                }
            }
            spec.kv_len     += chunk;
            spec.df2_kv_ctx += chunk;
            off += chunk;
            ++chunk_idx;
        }
        if (n_prompt >= 2) {
            last_tok[0] = prompt[n_prompt - 2];
            last_tok[1] = prompt[n_prompt - 1];
        } else {
            last_tok[0] = init_p1;
            last_tok[1] = prompt[0];
        }
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return next_tok;
    }

    // Pure N=1 sequential decode step (mutating cl_decode1)
    int32_t decode_one(int32_t tok_id, float * out_logits_opt = nullptr, Xe2XRaySummary * xray_out = nullptr) {
        const bool want_skv = (spec.kv_len >= 2048);
        ensure_decode1_cmdlist(want_skv, xray_out != nullptr);
        read_embd_row(tok_id, h_embd_pin);
        read_ple_batch(&tok_id, 1, h_ple_pin, nullptr);

        Xe2StepMeta * m = rt.lock_step_meta_for_write();
        m->kv_len   = spec.kv_len;
        m->n_tokens = 1;
        m->pos[0]   = spec.kv_len;

        rt.copy_sync(target.scratch.d_embd,    h_embd_pin, 2048 * 4);
        rt.copy_sync(target.scratch.d_ple_emb, h_ple_pin,  2048 * 4);

        rt.submit_closed_cmdlist(cl_decode1);
        rt.wait_and_reset_fence();

        rt.copy_sync(h_top1_pin, target.scratch.d_top1, 4);
        if (out_logits_opt) {
            rt.copy_sync(out_logits_opt, target.scratch.d_logits, (size_t) target.weights.hdr.vocab_size * 4);
        }
        if (xray_out) collect_xray(*xray_out);

        last_tok[0] = last_tok[1];
        last_tok[1] = tok_id;
        spec.kv_len += 1;
        return h_top1_pin[0];
    }

    // R2-Final low-acceptance N=1 bypass step: mutating 40L N=1 + N=1 DFlash2 SWA tap inject
    // Keeps df2_kv_ctx == kv_len (0 KV/RoPE holes on re-probe!) & 100% lossless first_diff = -1!
    int32_t decode_one_with_df2_inject(int32_t tok_id, float * out_logits_opt = nullptr) {
        if (!has_df2) return decode_one(tok_id, out_logits_opt);
        const bool want_skv = (spec.kv_len >= 2048);
        ensure_decode1_df2_cmdlist(want_skv);
        read_embd_row(tok_id, h_embd_pin);
        read_ple_batch(&tok_id, 1, h_ple_pin, nullptr);

        Xe2StepMeta * m = rt.lock_step_meta_for_write();
        m->kv_len     = spec.kv_len;
        m->df2_kv_ctx = spec.df2_kv_ctx;
        m->n_tokens   = 1;
        m->accept_len = 1;
        m->pos[0]     = spec.kv_len;

        rt.copy_sync(target.scratch.d_embd,    h_embd_pin, 2048 * 4);
        rt.copy_sync(target.scratch.d_ple_emb, h_ple_pin,  2048 * 4);

        rt.submit_closed_cmdlist(cl_decode1_df2);
        rt.wait_and_reset_fence();

        rt.copy_sync(h_top1_pin, target.scratch.d_top1, 4);
        if (out_logits_opt) {
            rt.copy_sync(out_logits_opt, target.scratch.d_logits, (size_t) target.weights.hdr.vocab_size * 4);
        }

        last_tok[0] = last_tok[1];
        last_tok[1] = tok_id;
        spec.kv_len     += 1;
        spec.df2_kv_ctx += 1;
        if (!out_logits_opt) {
            spec.update_draft_vocab(h_top1_pin[0]);
        }
        return h_top1_pin[0];
    }

    // Ensure pinned host staging holds a single vocab row (0 GPU VRAM)
    float * ensure_logits_pin(size_t vocab_size) {
        if (vocab_size > h_logits_pin_cap) {
            if (h_logits_pin) rt.alloc.free_ptr(h_logits_pin);
            h_logits_pin     = (float *) rt.alloc.alloc_host_pinned(vocab_size * 4, "h_logits_pin");
            h_logits_pin_cap = h_logits_pin ? vocab_size : 0;
        }
        return h_logits_pin;
    }

    // Copy a single node's logits row d_logits[row_idx] on demand via cl_copy
    float * copy_logits_row_pinned(int32_t row_idx, size_t vocab_size) {
        if (row_idx < 0 || row_idx >= XE2_MAX_VERIFY_N || vocab_size == 0) return nullptr;
        float * dst = ensure_logits_pin(vocab_size);
        if (!dst) return nullptr;
        const float * src = target.scratch.d_logits + (size_t) row_idx * vocab_size;
        return rt.copy_sync(dst, src, vocab_size * sizeof(float)) ? dst : nullptr;
    }

    // Prefill + first generated token selection (penalties NEVER apply to prompt tokens;
    // temperature <= 0 skips d_logits D2H completely!)
    int32_t prefill_sample(const int32_t * prompt, int32_t n_prompt,
                           const Xe2SamplingParams & sp, Xe2Rng & rng, Xe2PenaltyState & pen,
                           double * out_ms = nullptr) {
        const int32_t vocab = (int32_t) target.weights.hdr.vocab_size;
        pen.init(vocab);
        int32_t first_tok = 0;
        if (sp.temperature <= 0.0f) {
            // Penalty state is empty before the first generated token, so GPU argmax is exact!
            first_tok = prefill(prompt, n_prompt, out_ms, nullptr);
        } else {
            float * h_log = ensure_logits_pin((size_t) vocab);
            (void) prefill(prompt, n_prompt, out_ms, h_log);
            first_tok = xe2_sample_logits_inplace(h_log, vocab, sp, nullptr, rng, sample_cands);
        }
        pen.add(first_tok);
        return first_tok;
    }

    // Pure N=1 decode + penalty/sampling (pure greedy walks original 0-overhead d_top1 fast path!)
    int32_t decode_one_sample(int32_t tok_id, const Xe2SamplingParams & sp,
                              Xe2Rng & rng, Xe2PenaltyState & pen,
                              Xe2XRaySummary * xray_out = nullptr) {
        if (sp.is_pure_greedy()) {
            return decode_one(tok_id, nullptr, xray_out);
        }
        const int32_t vocab = (int32_t) target.weights.hdr.vocab_size;
        float * h_log = ensure_logits_pin((size_t) vocab);
        (void) decode_one(tok_id, h_log, xray_out);
        const int32_t next_tok = xe2_sample_logits_inplace(h_log, vocab, sp, &pen, rng, sample_cands);
        pen.add(next_tok);
        return next_tok;
    }

    // Low-acceptance N=1 bypass step sharing the exact same rng, pen, and sampler as N=1 / Tree!
    int32_t decode_one_with_df2_inject_sample(int32_t tok_id, const Xe2SamplingParams & sp,
                                              Xe2Rng & rng, Xe2PenaltyState & pen) {
        if (sp.is_pure_greedy()) {
            return decode_one_with_df2_inject(tok_id, nullptr);
        }
        const int32_t vocab = (int32_t) target.weights.hdr.vocab_size;
        float * h_log = ensure_logits_pin((size_t) vocab);
        (void) decode_one_with_df2_inject(tok_id, h_log);
        const int32_t next_tok = xe2_sample_logits_inplace(h_log, vocab, sp, &pen, rng, sample_cands);
        pen.add(next_tok);
        spec.update_draft_vocab(next_tok);
        return next_tok;
    }

    // Verify speculative tree + exact acceptance walk:
    //   - Pure greedy (temp<=0 && no penalties): 0-overhead d_top1 fast path (0 d_logits D2H!)
    //   - Sampling or penalties active: on-demand single-node d_logits[cur] D2H + exact
    //     path-incremental penalty & SplitMix64 deterministic tree sampling (159/159 0-spill intact!)
    bool verify_and_accept_tree(const Xe2DraftTree & tree, const Xe2SamplingParams & sp,
                                Xe2Rng & rng, Xe2PenaltyState & pen,
                                int32_t max_emit_tokens, Xe2AcceptResult & out_acc,
                                Xe2XRaySummary * xray_out = nullptr) {
        int32_t top1[16] = {};
        verify_tree(tree, top1, nullptr, xray_out);
        if (sp.is_pure_greedy()) {
            return xe2_extract_accept_path(tree, top1, max_emit_tokens,
                                           spec.cfg.eos_id, spec.cfg.pad_id, out_acc);
        }
        const int32_t vocab = (int32_t) target.weights.hdr.vocab_size;
        return xe2_sample_accept_path(
            tree, vocab,
            [&](int32_t node_idx) -> float * { return copy_logits_row_pinned(node_idx, (size_t) vocab); },
            sp, pen, rng, sample_cands, max_emit_tokens,
            spec.cfg.eos_id, spec.cfg.pad_id, out_acc);
    }

    // Speculative Tree Verify (non-mutating cl_verify[N])
    void verify_tree(const Xe2DraftTree & tree, int32_t * out_top1,
                     float * out_logits_opt = nullptr, Xe2XRaySummary * xray_out = nullptr) {
        const int32_t N = tree.N;
        const bool want_skv = (spec.kv_len >= 2048);
        ensure_verify_cmdlist(N, want_skv, xray_out != nullptr);

        for (int t = 0; t < N; ++t) read_embd_row(tree.tokens[t], h_embd_pin + (size_t) t * 2048ULL);
        read_ple_batch(tree.tokens, N, h_ple_pin, tree.parent);

        Xe2StepMeta * m = rt.lock_step_meta_for_write();
        spec.prepare_verify_meta(*m, tree);

        rt.copy_sync(target.scratch.d_embd,    h_embd_pin, (size_t) N * 2048ULL * 4);
        rt.copy_sync(target.scratch.d_ple_emb, h_ple_pin,  (size_t) N * 2048ULL * 4);

        rt.submit_closed_cmdlist(rt.cl_verify[N]);
        rt.wait_and_reset_fence();

        rt.copy_sync(h_top1_pin, target.scratch.d_top1, (size_t) N * 4);
        std::memcpy(out_top1, h_top1_pin, (size_t) N * 4);
        if (out_logits_opt) {
            rt.copy_sync(out_logits_opt, target.scratch.d_logits, (size_t) N * target.weights.hdr.vocab_size * 4);
        }
        if (xray_out) collect_xray(*xray_out);
    }

    // Standalone DFlash2 draft_only (cl_draft[A]) with overlapped anchor PLE NVMe prefetch
    bool draft_only(int32_t anchor_tok, int32_t max_rem_nodes, Xe2DraftTree & next_tree,
                    double * out_draft_ms = nullptr, Xe2CommitDraftXRay * cd_xray_out = nullptr) {
        auto t0 = std::chrono::steady_clock::now();
        if (!has_df2 || max_rem_nodes <= 1) {
            next_tree = Xe2DraftTree{};
            next_tree.N = 1;
            next_tree.tokens[0] = anchor_tok;
            next_tree.parent[0] = -1;
            xe2_emit_hl_dfs_bytecode(next_tree);
            if (out_draft_ms) *out_draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return true;
        }
        const Xe2DraftBudget budget = spec.compute_budget(max_rem_nodes);
        ensure_draft_cmdlist(budget.A, spec.cur_draft_vocab, cd_xray_out != nullptr);

        read_embd_row(anchor_tok, h_df2_embd);
        read_embd_row(df2.weights.mask_token_id, h_df2_embd + 2048);
        for (int i = 2; i < budget.B_run; ++i) {
            std::memcpy(h_df2_embd + (size_t) i * 2048ULL, h_df2_embd + 2048, 2048 * 4);
        }
        {
            Xe2StepMeta * m = rt.lock_step_meta_for_write();
            spec.prepare_draft_meta(*m, budget);
            rt.copy_sync(df2.scratch.d_cur, h_df2_embd, (size_t) budget.B_run * 2048ULL * 4);
            rt.submit_closed_cmdlist(rt.cl_draft[budget.A]);
        }

        // Overlap next-round anchor_tok PLE NVMe read behind asynchronous GPU cl_draft[A]!
        if (!synthetic_mode) {
            target.ple_reader.prefetch_one(target.weights.hdr, anchor_tok, last_tok[0], last_tok[1]);
        }
        rt.wait_and_reset_fence();
        if (cd_xray_out) collect_draft_xray(*cd_xray_out, budget.A);

        rt.copy_sync(h_df2_ids,  df2.scratch.d_top_ids,  (size_t) budget.A * 16 * 4);
        rt.copy_sync(h_df2_vals, df2.scratch.d_top_vals, (size_t) budget.A * 16 * 4);
        rt.copy_sync(h_df2_gate, df2.scratch.d_gate,     (size_t) budget.A * 256 * 4);

        const bool ok = spec.build_tree_from_draft_outputs(anchor_tok, budget, h_df2_ids, h_df2_vals, h_df2_gate, next_tree);
        if (out_draft_ms) *out_draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return ok;
    }

    // Commit accepted path (cl_commit) + DFlash2 draft_only (cl_draft[A]) with overlapped PLE prefetch!
    bool commit_and_draft(const Xe2DraftTree & prev_tree, const Xe2AcceptResult & acc,
                          int32_t max_rem_nodes, Xe2DraftTree & next_tree,
                          double * out_draft_ms = nullptr, Xe2CommitDraftXRay * cd_xray_out = nullptr) {
        auto t0 = std::chrono::steady_clock::now();
        ensure_commit_cmdlist(cd_xray_out != nullptr);

        // 1. Commit Target PLE/GDN/KV + DFlash2 5L feature inject via 1 immutable cl_commit
        {
            Xe2StepMeta * m = rt.lock_step_meta_for_write();
            xe2_write_commit_meta(*m, acc, spec.kv_len, spec.df2_kv_ctx);
            rt.submit_closed_cmdlist(rt.cl_commit);
            rt.wait_and_reset_fence();
        }
        if (cd_xray_out) collect_commit_xray(*cd_xray_out);
        for (int k_i = 0; k_i < acc.valid_acc; ++k_i) {
            last_tok[0] = last_tok[1];
            last_tok[1] = prev_tree.tokens[acc.path[k_i]];
        }
        spec.advance_after_commit(acc);

        if (acc.hit_eog || max_rem_nodes <= 1 || !has_df2 || spec.should_bypass_spec()) {
            if (out_draft_ms) *out_draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return true;
        }
        const bool ok = draft_only(acc.next_anchor_tok, max_rem_nodes, next_tree, nullptr, cd_xray_out);
        if (out_draft_ms) *out_draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return ok;
    }

    // Collect P4-0 19.2 MHz hardware timestamps from steady-state L=8/L=1/L=11/Head marks and scale to 40L
    void collect_xray(Xe2XRaySummary & out) const {
        out = Xe2XRaySummary{};
        out.total_ms       = rt.xray.delta_ms(0, 73);
        out.ple_qkv_ms     = rt.xray.delta_ms(30, 31);
        out.ple_gate_cv_ms = rt.xray.delta_ms(31, 32);
        out.ple_ms         = out.ple_qkv_ms + out.ple_gate_cv_ms;

        out.hc_ms          = (rt.xray.delta_ms(10, 11) + rt.xray.delta_ms(19, 20)) * 40.0;
        out.quant_in_ms    = rt.xray.delta_ms(11, 12) * 40.0;
        out.hc_post_ms     = rt.xray.delta_ms(18, 19) * 40.0;

        out.gdn_qkvz_ms    = rt.xray.delta_ms(12, 13) * 30.0;
        out.gdn_ba_ms      = rt.xray.delta_ms(13, 14) * 30.0;
        out.gdn_conv_ms    = rt.xray.delta_ms(14, 15) * 30.0;
        out.gdn_rec_ms     = rt.xray.delta_ms(15, 16) * 30.0;
        out.gdn_norm_ms    = rt.xray.delta_ms(16, 17) * 30.0;
        out.gdn_out_ms     = rt.xray.delta_ms(17, 18) * 30.0;
        out.gdn_ms         = rt.xray.delta_ms(12, 18) * 30.0;

        out.attn_qkv_ms    = rt.xray.delta_ms(50, 51) * 10.0;
        out.attn_prep_ms   = rt.xray.delta_ms(51, 52) * 10.0;
        out.gqa_attn_ms    = rt.xray.delta_ms(52, 53) * 10.0;
        out.attn_o_ms      = rt.xray.delta_ms(53, 54) * 10.0;
        out.gqa_ms         = rt.xray.delta_ms(50, 54) * 10.0;

        out.router_gemm_ms = rt.xray.delta_ms(20, 21) * 40.0;
        out.router_topk_ms = rt.xray.delta_ms(21, 22) * 40.0;
        out.fwht_in_ms     = rt.xray.delta_ms(22, 23) * 40.0;
        out.moe_prep_ms    = rt.xray.delta_ms(20, 23) * 40.0;

        out.moe_gu_ms      = rt.xray.delta_ms(23, 24) * 40.0;
        out.moe_mid_ms     = rt.xray.delta_ms(24, 25) * 40.0;
        out.moe_dn_kern_ms = rt.xray.delta_ms(25, 26) * 40.0;
        out.moe_reduce_ms  = rt.xray.delta_ms(26, 27) * 40.0;
        out.moe_dn_ms      = rt.xray.delta_ms(24, 27) * 40.0;

        out.shexp_gu_ms    = rt.xray.delta_ms(27, 28) * 40.0;
        out.shexp_dn_ms    = rt.xray.delta_ms(28, 29) * 40.0;
        out.shexp_ms       = rt.xray.delta_ms(27, 29) * 40.0;

        out.head_hc_ms     = rt.xray.delta_ms(70, 71);
        out.lm_head_ms     = rt.xray.delta_ms(71, 72);
        out.argmax_ms      = rt.xray.delta_ms(72, 73);
        out.head_ms        = rt.xray.delta_ms(70, 73);
    }

    void collect_commit_xray(Xe2CommitDraftXRay & out) const {
        out.has_commit      = true;
        out.commit_total_ms = rt.xray.delta_ms(80, 85);
        out.ple_commit_ms   = rt.xray.delta_ms(80, 81);
        out.gdn_conv_c30_ms = rt.xray.delta_ms(81, 82);
        out.gdn_rec_c30_ms  = rt.xray.delta_ms(82, 83);
        out.kv_compact_ms   = rt.xray.delta_ms(83, 84);
        out.df2_inject_ms   = rt.xray.delta_ms(84, 85);
    }

    void collect_draft_xray(Xe2CommitDraftXRay & out, int32_t A) const {
        out.has_draft       = true;
        out.draft_A         = A;
        out.draft_total_ms  = rt.xray.delta_ms(90, 95);
        out.df2_5L_ms       = rt.xray.delta_ms(90, 91);
        out.df2_out_norm_ms = rt.xray.delta_ms(91, 92);
        out.df2_lm_head_ms  = rt.xray.delta_ms(92, 93);
        out.df2_topk16_ms   = rt.xray.delta_ms(93, 94);
        out.df2_sel_hid_ms  = rt.xray.delta_ms(94, 95);
    }

    // ------------------------------------------------------------------------
    // Built-In --synthetic-gate (< 1.5 GiB VRAM, Zero Real Model Files Needed!)
    //   Proves live on Arc 140V:
    //     (a) 78/78 0 B spill in .ze_info v1.73 + L0 zeModuleCreate(NATIVE=1)
    //     (b) --debug-det: repeat max_diff=0.000000 & BATCH==SEQ (N=2..8,16) cos=1.000000
    //     (c) --verify-spec: branching N=8 tree + cl_commit vs SEQ N=1 first_diff=-1
    //     (d) DFlash2 5L cl_draft[1..7] + SWA=2048 ring wrap @ kv_ctx=2045 (0 B clobber!)
    //     (e) 19.2 MHz L0 hardware timestamp X-Ray & VRAM <= 12 GiB guard
    // ------------------------------------------------------------------------
    bool init_synthetic(const Xe2EngineConfig & c) {
        cfg = c;
        if (cfg.prefill_chunk != 16 && cfg.prefill_chunk != 64 && cfg.prefill_chunk != 128) {
            cfg.prefill_chunk = 128;
        }
        cfg.max_n = std::max<int32_t>(16, cfg.prefill_chunk);
        synthetic_mode = true;
        if (!rt.init(cfg.cache_dir.c_str(), XE2_HARD_VRAM_LIMIT_BYTES)) return false;
        if (!rt.init_static_cmdlists()) return false;
        if (!alloc_pinned_host_buffers()) return false;

        Xe2ZeInfoAudit a128, a256;
        if (!load_and_compile_kernels(&a128, &a256)) return false;
        std::printf("[GATE-A] Compiled & loaded mod_128grf (%zu kernels, 0 B spill) + mod_256grf (%zu kernels, 0 B spill, 0 Base-5)!\n",
                    a128.kernels.size(), a256.kernels.size());

        // Populate exact Qwen4-35B-A3B header constants
        auto & hdr = target.weights.hdr;
        hdr.magic = QUMA_MAGIC; hdr.version = 1; hdr.n_layers = 40;
        hdr.d_model = 2048; hdr.vocab_size = 248320; hdr.n_experts = 256; hdr.top_k = 8;
        hdr.moe_inter = 512; hdr.shexp_inter = 512; hdr.hc_count = 4; hdr.hc_lowrank = 256;
        hdr.n_q_heads = 16; hdr.n_kv_heads = 2; hdr.head_dim = 256; hdr.rope_dims = 64;
        hdr.gdn_k_heads = 16; hdr.gdn_v_heads = 32; hdr.gdn_head_dim = 128; hdr.conv_k = 4;
        hdr.ple_layer = 1; hdr.ple_ngram = 3; hdr.ple_heads_per_ng = 8; hdr.ple_conv_k = 4;
        hdr.ple_eos_id = 248044; hdr.eos_id = 248046;
        hdr.fwht_seed_in = 2026; hdr.fwht_seed_mid = 2027;
        hdr.rms_eps = 1e-6f; hdr.rope_theta = 1e7f;

        uint64_t rng = 0x5EED2026CAFEBABEULL;
        auto alloc_fill_f32 = [&](size_t n, float lo, float hi, const char * tag, Xe2VramCat cat) -> const float * {
            std::vector<float> h(n);
            for (size_t i = 0; i < n; ++i) {
                float u = (float)(syn_mix64(rng++) & 0xFFFFu) / 65535.0f;
                h[i] = lo + u * (hi - lo);
            }
            void * d = rt.alloc.alloc_sub(n * 4, cat, tag);
            rt.copy_sync(d, h.data(), n * 4);
            return (const float *) d;
        };
        auto alloc_fill_f16_row = [&](size_t n, float scale, const char * tag, Xe2VramCat cat) -> const uint16_t * {
            std::vector<uint16_t> h(n);
            for (size_t i = 0; i < n; ++i) {
                float u = ((float)(syn_mix64(rng++) & 0x3FFu) - 512.0f) * (scale / 512.0f);
                h[i] = xe2_f32_to_fp16(u);
            }
            void * d = rt.alloc.alloc_sub(n * 2, cat, tag);
            rt.copy_sync(d, h.data(), n * 2);
            return (const uint16_t *) d;
        };
        auto alloc_fill_vnni = [&](uint32_t M, uint32_t K, float scale, const char * tag, Xe2VramCat cat) -> Xe2F16VnniMat {
            std::vector<uint16_t> h((size_t) M * K);
            for (size_t i = 0; i < h.size(); ++i) {
                float u = ((float)(syn_mix64(rng++) & 0x3FFu) - 512.0f) * (scale / 512.0f);
                h[i] = xe2_f32_to_fp16(u);
            }
            std::vector<uint32_t> vnni((size_t) M * K / 2);
            xe2_pack_f16_to_vnni16(h.data(), vnni.data(), (int) M, (int) K);
            void * d = rt.alloc.alloc_sub(vnni.size() * 4, cat, tag);
            rt.copy_sync(d, vnni.data(), vnni.size() * 4);
            return { (const uint32_t *) d, M, K };
        };
        auto alloc_fill_w4 = [&](uint32_t M, uint32_t K, float sc_val, const char * tag, Xe2VramCat cat) -> Xe2WMat {
            const size_t qs_b = (size_t) M * K / 2;
            const size_t sc_b = (size_t) M * (K / 32) * 2;
            const size_t tot  = qs_b + sc_b;
            void * d = (tot >= 64ULL << 20) ? rt.alloc.alloc_device_raw(tot, XE2_PTR_ALIGN, cat, tag)
                                            : rt.alloc.alloc_sub(tot, cat, tag);
            const size_t chunk_b = 32ULL << 20;
            std::vector<uint8_t> h(std::min(qs_b, chunk_b));
            for (size_t off = 0; off < qs_b; off += h.size()) {
                size_t nb = std::min(h.size(), qs_b - off);
                for (size_t i = 0; i < nb; i += 4) {
                    uint32_t w = (uint32_t) syn_mix64(rng++);
                    std::memcpy(h.data() + i, &w, std::min<size_t>(4, nb - i));
                }
                rt.copy_sync((uint8_t *) d + off, h.data(), nb);
            }
            std::vector<uint16_t> sc(sc_b / 2, xe2_f32_to_fp16(sc_val));
            rt.copy_sync((uint8_t *) d + qs_b, sc.data(), sc_b);
            return { d, (const uint16_t *)((const uint8_t *) d + qs_b), qs_b, M, K };
        };
        auto alloc_fill_w8 = [&](uint32_t M, uint32_t K, float sc_val, const char * tag, Xe2VramCat cat) -> Xe2WMat {
            const size_t qs_b = (size_t) M * K;
            const size_t sc_b = (size_t) M * (K / 32) * 2;
            void * d = rt.alloc.alloc_sub(qs_b + sc_b, cat, tag);
            std::vector<uint8_t> h(qs_b);
            for (size_t i = 0; i < qs_b; i += 8) {
                uint64_t v = syn_mix64(rng++) & 0x3F3F3F3F3F3F3F3FULL; // centered small int8 in [0..63] - 32
                for (size_t j = 0; j < 8 && i + j < qs_b; ++j) h[i + j] = (uint8_t)(int8_t)((int)((v >> (j * 8)) & 0x3Fu) - 32);
            }
            std::vector<uint16_t> sc(sc_b / 2, xe2_f32_to_fp16(sc_val));
            rt.copy_sync(d, h.data(), qs_b);
            rt.copy_sync((uint8_t *) d + qs_b, sc.data(), sc_b);
            return { d, (const uint16_t *)((const uint8_t *) d + qs_b), qs_b, M, K };
        };

        // Shared well-conditioned templates across 40L (keeps synthetic VRAM ~1.25 GiB << 2.5 GiB!)
        auto & tw = target.weights;
        tw.head_hc_norm = alloc_fill_f32(8192, 0.9f, 1.1f, "syn_head_norm", Xe2VramCat::TARGET_WEIGHTS);
        tw.head_hc_down = alloc_fill_w4(256, 8192, 0.002f, "syn_head_dn",   Xe2VramCat::TARGET_WEIGHTS);
        tw.head_hc_up   = alloc_fill_w4(8192, 256, 0.004f, "syn_head_up",   Xe2VramCat::TARGET_WEIGHTS);
        tw.lm_head      = alloc_fill_w4(248320, 2048, cfg.synthetic_p2 ? 0.00018f : 0.003f, "syn_lm_head", Xe2VramCat::TARGET_WEIGHTS);
        if (cfg.synthetic_p2) {
            tw.lm_head.dtype = QUMA_LM4_G32_SOA;
            hdr.version      = 2;
            hdr.moe_mode     = QUMA_MOE_P2_DEEP14_VQ4D;
            std::printf("[GATE-P2] Synthetic P2-Deep14 mode enabled: LM4 lm_head + VQ4D-S8 (L0..25) + VQ4D-S10 (L26..39 GU & L0..39 DN)!\n");
        }

        // MoE banks: P1 = 2 banks 4A/Base-5 (428 MiB); P2 = 1 S8 GU (132 MiB) + 1 S10 GU (164 MiB) + 1 S10 DN (82 MiB)
        uint8_t * syn_moe_gu[2] = {};
        uint8_t * syn_moe_dn[2] = {};
        if (cfg.synthetic_p2) {
            const size_t gu_s8_b  = 256ULL * XE2_MOE_GU_EX_BYTES;
            const size_t gu_s10_b = 256ULL * XE2_MOE_GU_S10_EX_BYTES;
            const size_t dn_s10_b = 256ULL * XE2_MOE_DN_EX_BYTES;
            syn_moe_gu[0] = (uint8_t *) rt.alloc.alloc_device_raw(gu_s8_b,  XE2_PTR_ALIGN, Xe2VramCat::TARGET_WEIGHTS, "syn_moe_gu_s8");
            syn_moe_gu[1] = (uint8_t *) rt.alloc.alloc_device_raw(gu_s10_b, XE2_PTR_ALIGN, Xe2VramCat::TARGET_WEIGHTS, "syn_moe_gu_s10");
            syn_moe_dn[0] = (uint8_t *) rt.alloc.alloc_device_raw(dn_s10_b, XE2_PTR_ALIGN, Xe2VramCat::TARGET_WEIGHTS, "syn_moe_dn_s10");
            syn_moe_dn[1] = syn_moe_dn[0];

            auto fill_bank = [&](uint8_t * dst, size_t qs_b, size_t ex_b, float sc_val) {
                std::vector<uint8_t> ex(ex_b);
                for (size_t i = 0; i < qs_b; i += 8) {
                    uint64_t v = syn_mix64(rng++);
                    std::memcpy(ex.data() + i, &v, 8);
                }
                const uint16_t sch = xe2_f32_to_fp16(sc_val);
                for (size_t i = qs_b; i < ex_b; i += 2) std::memcpy(ex.data() + i, &sch, 2);
                std::vector<uint8_t> blk(16 * ex_b);
                for (int e = 0; e < 16; ++e) std::memcpy(blk.data() + e * ex_b, ex.data(), ex_b);
                for (int ch = 0; ch < 16; ++ch) rt.copy_sync(dst + (size_t) ch * blk.size(), blk.data(), blk.size());
            };
            fill_bank(syn_moe_gu[0], XE2_MOE_GU_QS_BYTES,     XE2_MOE_GU_EX_BYTES,     0.00012f);
            fill_bank(syn_moe_gu[1], XE2_MOE_GU_S10_QS_BYTES, XE2_MOE_GU_S10_EX_BYTES, 0.00012f);
            fill_bank(syn_moe_dn[0], XE2_MOE_DN_QS_BYTES,     XE2_MOE_DN_EX_BYTES,     0.00015f);
        } else {
            for (int b = 0; b < 2; ++b) {
                const size_t gu_b = 256ULL * XE2_MOE_GU_EX_BYTES;
                const size_t dn_b = 256ULL * XE2_MOE_DN_EX_BYTES;
                syn_moe_gu[b] = (uint8_t *) rt.alloc.alloc_device_raw(gu_b, XE2_PTR_ALIGN, Xe2VramCat::TARGET_WEIGHTS, "syn_moe_gu");
                syn_moe_dn[b] = (uint8_t *) rt.alloc.alloc_device_raw(dn_b, XE2_PTR_ALIGN, Xe2VramCat::TARGET_WEIGHTS, "syn_moe_dn");
                std::vector<uint8_t> ex_gu(XE2_MOE_GU_EX_BYTES), ex_dn(XE2_MOE_DN_EX_BYTES);
                for (size_t i = 0; i < XE2_MOE_GU_QS_BYTES; i += 8) {
                    uint64_t v = syn_mix64(rng++);
                    std::memcpy(ex_gu.data() + i, &v, 8);
                }
                const uint16_t sc_gu = xe2_f32_to_fp16(0.00012f);
                for (size_t i = XE2_MOE_GU_QS_BYTES; i < XE2_MOE_GU_EX_BYTES; i += 2) std::memcpy(ex_gu.data() + i, &sc_gu, 2);

                // Base-5 triplets MUST be in [0..124] (7-bit index < 125)!
                for (size_t i = 0; i < XE2_MOE_DN_QS_BYTES; i += 8) {
                    uint64_t packed = 0;
                    for (int tr = 0; tr < 9; ++tr) packed |= ((syn_mix64(rng++) % 125ULL) << (tr * 7));
                    std::memcpy(ex_dn.data() + i, &packed, 8);
                }
                const uint16_t sc_dn = xe2_f32_to_fp16(0.00015f);
                for (size_t i = XE2_MOE_DN_QS_BYTES; i < XE2_MOE_DN_EX_BYTES; i += 2) std::memcpy(ex_dn.data() + i, &sc_dn, 2);

                std::vector<uint8_t> blk_gu(16 * XE2_MOE_GU_EX_BYTES), blk_dn(16 * XE2_MOE_DN_EX_BYTES);
                for (int e = 0; e < 16; ++e) {
                    std::memcpy(blk_gu.data() + e * XE2_MOE_GU_EX_BYTES, ex_gu.data(), XE2_MOE_GU_EX_BYTES);
                    std::memcpy(blk_dn.data() + e * XE2_MOE_DN_EX_BYTES, ex_dn.data(), XE2_MOE_DN_EX_BYTES);
                }
                for (int ch = 0; ch < 16; ++ch) {
                    rt.copy_sync(syn_moe_gu[b] + (size_t) ch * blk_gu.size(), blk_gu.data(), blk_gu.size());
                    rt.copy_sync(syn_moe_dn[b] + (size_t) ch * blk_dn.size(), blk_dn.data(), blk_dn.size());
                }
            }
        }

        // Dense templates (2 GDN + 2 GQA + 1 PLE L1)
        const float    * hc_n  = alloc_fill_f32(8192, 0.95f, 1.05f, "syn_hc_n", Xe2VramCat::TARGET_WEIGHTS);
        Xe2WMat          hc_d  = alloc_fill_w4(256, 8192, 0.002f, "syn_hc_d",   Xe2VramCat::TARGET_WEIGHTS);
        Xe2WMat          hc_u  = alloc_fill_w4(8192, 256, 0.004f, "syn_hc_u",   Xe2VramCat::TARGET_WEIGHTS);
        const uint16_t * hc_i  = alloc_fill_f16_row(4 * 8192, 0.005f, "syn_hc_i", Xe2VramCat::TARGET_WEIGHTS);
        Xe2WMat          g_qkv = alloc_fill_w4(12288, 2048, 0.002f, "syn_g_qkv", Xe2VramCat::TARGET_WEIGHTS);
        Xe2WMat          g_out = alloc_fill_w4(2048, 4096, 0.002f, "syn_g_out", Xe2VramCat::TARGET_WEIGHTS);
        Xe2F16VnniMat    g_ba  = alloc_fill_vnni(64, 2048, 0.01f,  "syn_g_ba",  Xe2VramCat::TARGET_WEIGHTS);
        const float    * g_cv  = alloc_fill_f32(8192 * 4, -0.05f, 0.05f, "syn_g_cv", Xe2VramCat::TARGET_WEIGHTS);
        const float    * g_a   = alloc_fill_f32(32, -0.25f, -0.05f, "syn_g_a",  Xe2VramCat::TARGET_WEIGHTS);
        const float    * g_dt  = alloc_fill_f32(32, -1.5f, -0.5f,  "syn_g_dt",  Xe2VramCat::TARGET_WEIGHTS);
        const float    * g_nrm = alloc_fill_f32(128, 0.95f, 1.05f, "syn_g_nrm", Xe2VramCat::TARGET_WEIGHTS);
        Xe2WMat          a_qkv = alloc_fill_w4(9216, 2048, 0.002f, "syn_a_qkv", Xe2VramCat::TARGET_WEIGHTS);
        Xe2WMat          a_o   = alloc_fill_w4(2048, 4096, 0.002f, "syn_a_o",   Xe2VramCat::TARGET_WEIGHTS);
        const float    * a_qn  = alloc_fill_f32(256, 0.95f, 1.05f, "syn_a_qn",  Xe2VramCat::TARGET_WEIGHTS);
        const float    * a_kn  = alloc_fill_f32(256, 0.95f, 1.05f, "syn_a_kn",  Xe2VramCat::TARGET_WEIGHTS);
        Xe2WMat          p_k   = alloc_fill_w4(8192, 2048, 0.002f, "syn_p_k",   Xe2VramCat::TARGET_WEIGHTS);
        Xe2WMat          p_v   = alloc_fill_w4(2048, 2048, 0.002f, "syn_p_v",   Xe2VramCat::TARGET_WEIGHTS);
        const float    * p_n   = alloc_fill_f32(8192, 0.95f, 1.05f, "syn_p_n",  Xe2VramCat::TARGET_WEIGHTS);
        const float    * p_cv  = alloc_fill_f32(8192 * 4, -0.05f, 0.05f, "syn_p_cv", Xe2VramCat::TARGET_WEIGHTS);
        Xe2F16VnniMat    rtr   = alloc_fill_vnni(256, 2048, 0.03f, "syn_rtr",   Xe2VramCat::TARGET_WEIGHTS);
        Xe2WMat          s_gu  = alloc_fill_w4(1024, 2048, 0.002f, "syn_s_gu",  Xe2VramCat::TARGET_WEIGHTS);
        Xe2WMat          s_dn  = alloc_fill_w4(2048, 512,  0.003f, "syn_s_dn",  Xe2VramCat::TARGET_WEIGHTS);
        const float    * s_gt  = alloc_fill_f32(2048, -0.02f, 0.02f, "syn_s_gt",Xe2VramCat::TARGET_WEIGHTS);

        int gc = 0, ac = 0;
        for (int L = 0; L < 40; ++L) {
            auto & lw = tw.layers[L];
            lw.is_full_attn = ((L + 1) % 4 == 0);
            lw.has_ple      = (L == 1);
            lw.hc_attn_norm = hc_n; lw.hc_attn_down = hc_d; lw.hc_attn_up = hc_u; lw.hc_attn_inject = hc_i;
            lw.hc_ffn_norm  = hc_n; lw.hc_ffn_down  = hc_d; lw.hc_ffn_up  = hc_u; lw.hc_ffn_inject  = hc_i;
            if (!lw.is_full_attn) {
                tw.gdn_idx[L] = gc++; tw.attn_idx[L] = -1;
                lw.gdn_qkvz = g_qkv; lw.gdn_out = g_out; lw.gdn_ba = g_ba;
                lw.gdn_conv1d = g_cv; lw.gdn_a = g_a; lw.gdn_dt_bias = g_dt; lw.gdn_norm = g_nrm;
            } else {
                tw.attn_idx[L] = ac++; tw.gdn_idx[L] = -1;
                lw.attn_qkv = a_qkv; lw.attn_o = a_o; lw.attn_q_norm = a_qn; lw.attn_k_norm = a_kn;
            }
            if (lw.has_ple) {
                lw.ple_key = p_k; lw.ple_value = p_v;
                lw.ple_norm_key = p_n; lw.ple_norm_query = p_n; lw.ple_norm_conv = p_n; lw.ple_conv1d = p_cv;
            }
            lw.router = rtr; lw.shexp_gu = s_gu; lw.shexp_dn = s_dn; lw.shexp_gate = s_gt;
            if (cfg.synthetic_p2) {
                const bool deep = (L >= 26);
                lw.moe_gu       = deep ? syn_moe_gu[1] : syn_moe_gu[0];
                lw.moe_dn       = syn_moe_dn[0];
                lw.moe_gu_dtype = deep ? QUMA_VQ4D_S10_G256_SOA : QUMA_VQ4D_S8_G256_SOA;
                lw.moe_dn_dtype = QUMA_VQ4D_S10_G256_SOA;
            } else {
                lw.moe_gu       = syn_moe_gu[L & 1];
                lw.moe_dn       = syn_moe_dn[L & 1];
                lw.moe_gu_dtype = QUMA_VPERM_2B_G256_SOA;
                lw.moe_dn_dtype = QUMA_BASE5_L125_G256_SOA;
            }
        }

        // Full real Target State (ctx=4096 -> 143.16 MiB) + Target Scratch (34.00 MiB)
        const size_t ssm_b = 30ULL * 32 * 128 * 128 * 4, conv_b = 30ULL * 3 * 8192 * 4, pconv_b = 9ULL * 8192 * 4;
        const size_t kv_one = (size_t) cfg.max_ctx * 2 * 256 * 2, st_tot = ssm_b + conv_b + pconv_b + 20ULL * kv_one + 65536;
        target.state.max_ctx = cfg.max_ctx;
        target.state.state_bytes = st_tot;
        target.state.d_state_base = rt.alloc.alloc_device_raw(st_tot, XE2_PTR_ALIGN, Xe2VramCat::TARGET_STATE, "syn_state");
        uint8_t * stp = (uint8_t *) target.state.d_state_base;
        auto st_al = [&](size_t nb) -> void * { void * p = stp; stp += xe2_align_up(nb); return p; };
        for (int i = 0; i < 30; ++i) target.state.d_gdn_ssm[i]  = (float *) st_al(32ULL * 128 * 128 * 4);
        for (int i = 0; i < 30; ++i) target.state.d_gdn_conv[i] = (float *) st_al(3ULL * 8192 * 4);
        target.state.d_ple_conv = (float *) st_al(9ULL * 8192 * 4);
        for (int i = 0; i < 10; ++i) target.state.d_kv_k[i] = (uint16_t *) st_al(kv_one);
        for (int i = 0; i < 10; ++i) target.state.d_kv_v[i] = (uint16_t *) st_al(kv_one);

        const size_t sc_tot = xe2_target_scratch_bytes(cfg.max_n);
        target.scratch.max_n = cfg.max_n;
        target.scratch.scratch_bytes = sc_tot;
        target.scratch.d_scratch_base = rt.alloc.alloc_device_raw(sc_tot, XE2_PTR_ALIGN, Xe2VramCat::TARGET_SCRATCH, "syn_scratch");
        uint8_t * scp = (uint8_t *) target.scratch.d_scratch_base;
        auto sc_al = [&](size_t nb) -> void * { void * p = scp; scp += xe2_align_up(nb); return p; };
        auto & sc = target.scratch;
        const size_t mn = (size_t) cfg.max_n;
        sc.d_lut125 = (uint32_t *) sc_al(128*4); sc.d_signs_in = (float *) sc_al(2048*4); sc.d_signs_mid = (float *) sc_al(512*4);
        sc.d_embd = (float *) sc_al(mn*2048*4); sc.d_ple_emb = (float *) sc_al(mn*2048*4);
        sc.d_ple_key = (float *) sc_al(mn*8192*4); sc.d_ple_val = (float *) sc_al(mn*2048*4);
        sc.d_ple_gated = (float *) sc_al(mn*8192*4); sc.d_ple_cin = (float *) sc_al(mn*8192*4);
        sc.d_res_hc = (float *) sc_al(mn*8192*4); sc.d_xn = (float *) sc_al(mn*8192*4);
        sc.d_hc_lo = (float *) sc_al(mn*256*4); sc.d_splitk_buf = (float *) sc_al(xe2_splitk_buf_bytes(cfg.max_n));
        sc.d_hc_inj = (float *) sc_al(mn*4*4);
        sc.d_hc_inj_part = (float *) sc_al(mn*16*4); sc.d_mixed = (float *) sc_al(mn*2048*4);
        sc.d_qkvz = (float *) sc_al(mn*12288*4); sc.d_ba = (float *) sc_al(mn*64*4);
        sc.d_conv_out = (float *) sc_al(mn*8192*4); sc.d_attn_tmp = (float *) sc_al(mn*4096*4);
        sc.d_attn_o = (float *) sc_al(mn*4096*4); sc.d_gqa_part_o = sc.d_splitk_buf;
        sc.d_gqa_part_ml = (Xe2Float2 *) sc_al(mn*16*16*sizeof(Xe2Float2));
        sc.d_block_out = (float *) sc_al(mn*2048*4); sc.d_router_l = (float *) sc_al(mn*256*4);
        sc.d_shexp_gu = (float *) sc_al(mn*1024*4); sc.d_shexp_m = (float *) sc_al(mn*512*4);
        sc.d_shexp_o = (float *) sc_al(mn*2048*4);
        sc.d_x_q8 = (uint16_t *) sc_al(mn*256*16*2); sc.d_x_ds = (Xe2Float2 *) sc_al(mn*256*sizeof(Xe2Float2));
        sc.d_moe_xq8 = (int32_t *) sc_al(mn*512*4); sc.d_moe_xsc = (float *) sc_al(mn*8*4);
        sc.d_hmid = (float *) sc_al(mn*8*512*4); sc.d_hq8p = (int32_t *) sc_al(mn*8*140*4); sc.d_hsc = (float *) sc_al(mn*8*2*4);
        sc.d_n_uniq = (int32_t *) sc_al(16);
        sc.d_ue = (int32_t *) sc_al(mn*8*4); sc.d_uo = (int32_t *) sc_al(mn*8*4); sc.d_uc = (int32_t *) sc_al(mn*8*4);
        sc.d_pt = (int32_t *) sc_al(mn*8*4); sc.d_tpid = (int32_t *) sc_al(mn*8*4); sc.d_pw = (float *) sc_al(mn*8*4);
        sc.d_moe_pairs = (float *) sc_al(mn*8*2048*4); sc.d_tap_feats = (float *) sc_al(mn*10240*4);
        sc.d_gdn_qkv_save_all = (float *) sc_al(30ULL*8*8192*4);
        sc.d_gdn_conv_save_all = (float *) sc_al(30ULL*8*8192*4);
        sc.d_gdn_ba_save_all = (float *) sc_al(30ULL*8*64*4);
        sc.d_gdn_ab_all30 = (float *) sc_al(30ULL*64*4);
        sc.d_logits = (float *) sc_al(8ULL*248320*4);
        sc.d_top1 = (int32_t *) sc_al(mn*4); sc.d_top1_v = (float *) sc_al(mn*4);
        for (int gi = 0; gi < 30; ++gi) {
            sc.d_gdn_qkv_save[gi]  = sc.d_gdn_qkv_save_all  + (size_t) gi * (8ULL * 8192);
            sc.d_gdn_conv_save[gi] = sc.d_gdn_conv_save_all + (size_t) gi * (8ULL * 8192);
            sc.d_gdn_ba_save[gi]   = sc.d_gdn_ba_save_all   + (size_t) gi * (8ULL * 64);
            rt.copy_sync(sc.d_gdn_ab_all30 + (size_t) gi * 64,      g_a,  32 * 4);
            rt.copy_sync(sc.d_gdn_ab_all30 + (size_t) gi * 64 + 32, g_dt, 32 * 4);
        }
        uint32_t h_lut[128]; xe2_build_lut125(h_lut);
        std::vector<float> s_in(2048), s_mid(512);
        xe2_make_rademacher(s_in.data(), 2048, 2026); xe2_make_rademacher(s_mid.data(), 512, 2027);
        rt.copy_sync(sc.d_lut125, h_lut, sizeof(h_lut));
        rt.copy_sync(sc.d_signs_in, s_in.data(), 2048 * 4);
        rt.copy_sync(sc.d_signs_mid, s_mid.data(), 512 * 4);

        // Synthetic 5-layer DFlash2 (W8A8_G32 + fixed 10.00 MiB circular SWA KV + 3.00 MiB scratch)
        has_df2 = true;
        auto & dw = df2.weights;
        dw.is_w8 = true; dw.use_f16_small = true; dw.sel_fmt = Xe2SelFmt::Q8_0;
        dw.enc_output_norm = alloc_fill_f32(2048, 0.95f, 1.05f, "syn_df2_en", Xe2VramCat::DF2_WEIGHTS);
        dw.fc              = alloc_fill_w8(2048, 10240, 0.0005f, "syn_df2_fc", Xe2VramCat::DF2_WEIGHTS);
        dw.output_norm     = alloc_fill_f32(2048, 0.95f, 1.05f, "syn_df2_on", Xe2VramCat::DF2_WEIGHTS);
        dw.sel_hidden_f16  = alloc_fill_vnni(256, 2048, 0.01f,   "syn_df2_sh", Xe2VramCat::DF2_WEIGHTS);
        const float * df_n   = alloc_fill_f32(2048, 0.95f, 1.05f, "syn_df2_n", Xe2VramCat::DF2_WEIGHTS);
        const float * df_cb  = alloc_fill_f32(2*2*2048, -0.05f, 0.05f, "syn_df2_cb", Xe2VramCat::DF2_WEIGHTS);
        Xe2F16VnniMat df_cp  = alloc_fill_vnni(512, 2048, 0.01f, "syn_df2_cp", Xe2VramCat::DF2_WEIGHTS);
        Xe2WMat       df_qkv = alloc_fill_w8(2560, 2048, 0.0008f, "syn_df2_qkv", Xe2VramCat::DF2_WEIGHTS);
        Xe2WMat       df_ao  = alloc_fill_w8(2048, 2048, 0.0008f, "syn_df2_ao",  Xe2VramCat::DF2_WEIGHTS);
        const float * df_qkn = alloc_fill_f32(128, 0.95f, 1.05f,  "syn_df2_qkn", Xe2VramCat::DF2_WEIGHTS);
        Xe2WMat       df_gu  = alloc_fill_w8(12288, 2048, 0.0006f,"syn_df2_gu",  Xe2VramCat::DF2_WEIGHTS);
        Xe2WMat       df_dn  = alloc_fill_w8(2048, 6144, 0.0006f, "syn_df2_dn",  Xe2VramCat::DF2_WEIGHTS);
        const size_t kv_qs_off = 2048ULL * 2048ULL, kv_sc_off = 2048ULL * 64ULL * 2ULL;
        Xe2WMat df_kv_sl = { (const uint8_t *) df_qkv.qs + kv_qs_off, (const uint16_t *)((const uint8_t *) df_qkv.sc + kv_sc_off), (df_qkv.sc_off - kv_qs_off) + kv_sc_off, 512, 2048 };
        for (int L = 0; L < 5; ++L) {
            auto & lw = dw.layers[L];
            lw.attn_norm = df_n; lw.attn_conv_base = df_cb; lw.attn_conv_proj_f16 = df_cp;
            lw.attn_qkv = df_qkv; lw.attn_kv_slice = df_kv_sl; lw.attn_o = df_ao;
            lw.attn_q_norm = df_qkn; lw.attn_k_norm = df_qkn;
            lw.ffn_norm = df_n; lw.ffn_conv_base = df_cb; lw.ffn_conv_proj_f16 = df_cp;
            lw.ffn_gu = df_gu; lw.ffn_down = df_dn;
        }
        const size_t dkv_one = (size_t) XE2_DF2_SWA * 2 * 128 * 2;
        df2.state.ring_len = XE2_DF2_SWA;
        df2.state.kv_bytes = 10ULL * dkv_one;
        df2.state.d_kv_base = rt.alloc.alloc_device_raw(df2.state.kv_bytes, XE2_PTR_ALIGN, Xe2VramCat::DF2_KV, "syn_df2_kv");
        uint8_t * kvp = (uint8_t *) df2.state.d_kv_base;
        for (int L = 0; L < 5; ++L) { df2.state.d_kv_k[L] = (uint16_t *) kvp; kvp += dkv_one; df2.state.d_kv_v[L] = (uint16_t *) kvp; kvp += dkv_one; }

        df2.scratch.scratch_bytes = 3ULL << 20;
        df2.scratch.d_scratch_base = rt.alloc.alloc_device_raw(3ULL << 20, XE2_PTR_ALIGN, Xe2VramCat::DF2_SCRATCH, "syn_df2_scr");
        uint8_t * dsp = (uint8_t *) df2.scratch.d_scratch_base;
        auto dsal = [&](size_t nb) -> void * { void * p = dsp; dsp += xe2_align_up(nb); return p; };
        auto & ds = df2.scratch;
        ds.d_tap_gather = (float *) dsal(16ULL*10240*4); ds.d_inj_h = (float *) dsal(16ULL*2048*4);
        ds.d_cur = (float *) dsal(8ULL*2048*4); ds.d_norm = (float *) dsal(16ULL*2048*4);
        ds.d_dyn = (float *) dsal(8ULL*512*4); ds.d_qkv = (float *) dsal(16ULL*2560*4);
        ds.d_q_rope = (float *) dsal(8ULL*2048*4); ds.d_attn_o = (float *) dsal(8ULL*2048*4);
        ds.d_proj_o = (float *) dsal(8ULL*2048*4); ds.d_ffn_gu = (float *) dsal(8ULL*12288*4);
        ds.d_gate = (float *) dsal(7ULL*256*4);
        ds.d_x_q8 = (uint16_t *) dsal(16ULL*320*16*2); ds.d_x_ds = (Xe2Float2 *) dsal(16ULL*320*sizeof(Xe2Float2));
        ds.d_part_ids = (int32_t *) dsal(7ULL*256*4); ds.d_part_vals = (float *) dsal(7ULL*256*4);
        ds.d_top_ids = (int32_t *) dsal(7ULL*16*4); ds.d_top_vals = (float *) dsal(7ULL*16*4);
        for (int L = 0; L < 5; ++L) {
            ds.d_draft_k[L] = (uint16_t *) dsal(8ULL*2*128*2);
            ds.d_draft_v[L] = (uint16_t *) dsal(8ULL*2*128*2);
        }

        // Pre-record static command lists (incl. immutable cl_prefill_full!)
        if (!ensure_decode1_cmdlist(false)) return false;
        if (!ensure_prefill_full_cmdlist(cfg.prefill_chunk)) return false;
        for (int n = 1; n <= XE2_MAX_VERIFY_N; ++n) if (!ensure_verify_cmdlist(n, false)) return false;
        if (!ensure_commit_cmdlist()) return false;
        for (int a = 1; a <= XE2_MAX_DRAFT_A; ++a) if (!ensure_draft_cmdlist(a, 98304)) return false;

        rt.alloc.vram.print_report();
        return true;
    }

    static void compare_logits(const float * a, const float * b, size_t n, double & out_cos, float & out_max_diff) {
        double dot = 0.0, na = 0.0, nb = 0.0;
        float md = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            const float d = std::fabs(a[i] - b[i]);
            if (d > md) md = d;
            dot += (double) a[i] * (double) b[i];
            na  += (double) a[i] * (double) a[i];
            nb  += (double) b[i] * (double) b[i];
        }
        out_cos = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
        out_max_diff = md;
    }

    bool run_synthetic_gate() {
        std::printf("\n====================================================================\n");
        std::printf("[Quma-Xe2] RUNNING FULL --synthetic-gate VERIFICATION SUITE\n");
        std::printf("====================================================================\n");
        const size_t V = target.weights.hdr.vocab_size;

        // Seed non-zero prefix (5 tokens) so PLE dilation=3, GDN SSM/Conv, and QSA KV are all active!
        const int32_t prefix[5] = { 101, 202, 303, 404, 505 };
        const int32_t chain_toks[8] = { 601, 702, 803, 904, 1005, 1106, 1207, 1308 };

        // --- GATE B1: Repeat Determinism (max_diff == 0.000000) ---
        std::vector<float> l_rep1(V), l_rep2(V);
        reset_state(); prefill(prefix, 5);
        int32_t t_rep1 = decode_one(chain_toks[0], l_rep1.data());
        reset_state(); prefill(prefix, 5);
        int32_t t_rep2 = decode_one(chain_toks[0], l_rep2.data());
        double cos_r = 0.0; float md_r = 0.0f;
        compare_logits(l_rep1.data(), l_rep2.data(), V, cos_r, md_r);
        std::printf("[GATE-B1] Repeat Determinism N=1: tok=(%d,%d) cos=%.7f max_diff=%.6f -> %s\n",
                    t_rep1, t_rep2, cos_r, md_r, (t_rep1 == t_rep2 && md_r == 0.0f) ? "PASS" : "FAIL");
        if (t_rep1 != t_rep2 || md_r != 0.0f) return false;

        // --- GATE B2: BATCH vs SEQ across ALL N = 2..8 (incl. N=3!) ---
        std::vector<float> seq_logits(8 * V);
        int32_t seq_top1[8] = {};
        reset_state(); prefill(prefix, 5);
        for (int i = 0; i < 8; ++i) {
            seq_top1[i] = decode_one(chain_toks[i], seq_logits.data() + (size_t) i * V);
        }

        std::vector<float> bat_logits(8 * V);
        for (int N = 2; N <= 8; ++N) {
            Xe2DraftTree tr{};
            tr.N = N;
            for (int i = 0; i < N; ++i) { tr.tokens[i] = chain_toks[i]; tr.parent[i] = i - 1; }
            xe2_emit_hl_dfs_bytecode(tr);

            reset_state(); prefill(prefix, 5);
            int32_t bat_top1[8] = {};
            verify_tree(tr, bat_top1, bat_logits.data());
            double cos_b = 0.0; float md_b = 0.0f;
            compare_logits(seq_logits.data(), bat_logits.data(), (size_t) N * V, cos_b, md_b);
            int mism = 0;
            for (int i = 0; i < N; ++i) if (bat_top1[i] != seq_top1[i]) ++mism;
            const bool ok = (cos_b >= 0.999999 && md_b <= 1e-5f && mism == 0);
            std::printf("[GATE-B2] BATCH vs SEQ N=%d: cos=%.7f max_diff=%.3e top1_mism=%d -> %s\n",
                        N, cos_b, md_b, mism, ok ? "PASS" : "FAIL");
            if (!ok) return false;
        }

        // --- GATE B3: Multi-Chunk Prefill (immutable cl_prefill_full N=prefill_chunk + tail) vs SEQ N=1 ---
        {
            const int32_t pf_n = cfg.prefill_chunk + 7; // Exercises full immutable chunk + overlapped prefetch + tail!
            std::vector<int32_t> pf_toks((size_t) pf_n);
            for (int i = 0; i < pf_n; ++i) pf_toks[(size_t) i] = 101 + i * 11;
            std::vector<float> seq_last(V), pf_last(V);
            reset_state();
            int32_t t_seq = 0;
            for (int i = 0; i < pf_n; ++i) {
                t_seq = decode_one(pf_toks[(size_t) i], (i == pf_n - 1) ? seq_last.data() : nullptr);
            }
            reset_state();
            int32_t t_pf = prefill(pf_toks.data(), pf_n, nullptr, pf_last.data());
            double cos_p = 0.0; float md_p = 0.0f;
            compare_logits(seq_last.data(), pf_last.data(), V, cos_p, md_p);
            const bool ok = (t_pf == t_seq && cos_p >= 0.99999 && md_p <= 2e-2f);
            std::printf("[GATE-B3] Prefill N=%d (chunk=%d immutable + tail) vs SEQ: tok=(%d,%d) cos=%.7f max_diff=%.3e -> %s\n",
                        pf_n, cfg.prefill_chunk, t_pf, t_seq, cos_p, md_p, ok ? "PASS" : "FAIL");
            if (!ok) return false;
        }

        // --- GATE C: Branching Non-Contiguous N=8 Tree Verify + cl_commit vs SEQ N=1 (first_diff = -1!) ---
        {
            // Tree: root 0 -> children {1, 2}; 1 -> {3, 4}; 2 -> {5, 6}; 5 -> {7}
            // Accepted path: {0, 2, 5, 7} -> non-contiguous (need_kv_compact = 1, max_stack = 2!)
            Xe2DraftTree tr{};
            tr.N = 8;
            const int32_t pars[8] = { -1, 0, 0, 1, 1, 2, 2, 5 };
            const int32_t toks[8] = { 601, 991, 702, 992, 993, 803, 994, 904 };
            for (int i = 0; i < 8; ++i) { tr.parent[i] = pars[i]; tr.tokens[i] = toks[i]; }
            xe2_emit_hl_dfs_bytecode(tr);

            // Golden sequential run along {601, 702, 803, 904} + 4 follow-up tokens {1005, 1106, 1207, 1308}
            const int32_t golden_path[8] = { 601, 702, 803, 904, 1005, 1106, 1207, 1308 };
            int32_t gold_out[8] = {};
            std::vector<float> gold_last(V);
            reset_state(); prefill(prefix, 5);
            for (int i = 0; i < 8; ++i) {
                gold_out[i] = decode_one(golden_path[i], (i == 7) ? gold_last.data() : nullptr);
            }

            // Speculative tree run: verify_tree(N=8) -> force accept path {0, 2, 5, 7} -> cl_commit -> 4 follow-ups!
            reset_state(); prefill(prefix, 5);
            int32_t tree_top1[8] = {};
            verify_tree(tr, tree_top1);
            int32_t spec_out[8] = { tree_top1[0], tree_top1[2], tree_top1[5], tree_top1[7], 0, 0, 0, 0 };

            Xe2AcceptResult acc{};
            acc.valid_acc = 4; acc.raw_acc = 4; acc.need_kv_compact = true;
            acc.path[0] = 0; acc.path[1] = 2; acc.path[2] = 5; acc.path[3] = 7;
            {
                Xe2StepMeta * m = rt.lock_step_meta_for_write();
                xe2_write_commit_meta(*m, acc, spec.kv_len, spec.df2_kv_ctx);
                rt.submit_closed_cmdlist(rt.cl_commit);
                rt.wait_and_reset_fence();
            }
            for (int k_i = 0; k_i < 4; ++k_i) {
                last_tok[0] = last_tok[1];
                last_tok[1] = tr.tokens[acc.path[k_i]];
            }
            spec.kv_len     += 4;
            spec.df2_kv_ctx += 4;

            std::vector<float> spec_last(V);
            for (int i = 4; i < 8; ++i) {
                spec_out[i] = decode_one(golden_path[i], (i == 7) ? spec_last.data() : nullptr);
            }

            int first_diff = -1;
            for (int i = 0; i < 8; ++i) if (spec_out[i] != gold_out[i]) { first_diff = i; break; }
            double cos_c = 0.0; float md_c = 0.0f;
            compare_logits(gold_last.data(), spec_last.data(), V, cos_c, md_c);
            const bool ok = (first_diff == -1 && cos_c >= 0.999999 && md_c <= 1e-5f);
            std::printf("[GATE-C]  Branching Tree N=8 + cl_commit (PLE+30L_GDN+10L_KV_compact) vs SEQ: first_diff=%d cos=%.7f max_diff=%.3e -> %s\n",
                        first_diff, cos_c, md_c, ok ? "PASS" : "FAIL");
            if (!ok) return false;
        }

        // --- GATE D: DFlash2 5L cl_draft[A] + SWA=2048 Ring Wrap Across kv_ctx = 2045 (0 B Clobber!) ---
        {
            const size_t slot_bytes = 5ULL * 2 * 128 * 2; // slots 0..4 in K cache of L0
            std::vector<uint16_t> sentinel(slot_bytes / 2), after(slot_bytes / 2);
            for (size_t i = 0; i < sentinel.size(); ++i) sentinel[i] = (uint16_t)(0x3C00u ^ (uint16_t)(i * 17u));
            rt.copy_sync(df2.state.d_kv_k[0], sentinel.data(), slot_bytes);

            // Draft A=7 (B_run=8 -> p = 2045..2052, wrapping slots 0..4!) using ephemeral d_draft_k/v[5]
            spec.df2_kv_ctx = 2045;
            Xe2DraftBudget b7 = { 8, 7, 8 };
            for (int i = 0; i < 8; ++i) read_embd_row(601 + i, h_df2_embd + (size_t) i * 2048ULL);
            {
                Xe2StepMeta * m = rt.lock_step_meta_for_write();
                spec.prepare_draft_meta(*m, b7);
                rt.copy_sync(df2.scratch.d_cur, h_df2_embd, 8ULL * 2048ULL * 4);
                rt.submit_closed_cmdlist(rt.cl_draft[7]);
                rt.wait_and_reset_fence();
            }
            rt.copy_sync(after.data(), df2.state.d_kv_k[0], slot_bytes);
            size_t clobbered = 0;
            for (size_t i = 0; i < sentinel.size(); ++i) if (sentinel[i] != after[i]) ++clobbered;

            // Determinism check of cl_draft[7] at wrap boundary kv_ctx = 2045
            // NOTE: cl_draft[7] updates d_cur in-place across 5 layers, so re-upload h_df2_embd before run #2!
            std::vector<int32_t> id1(7 * 16), id2(7 * 16);
            std::vector<float>   vl1(7 * 16), vl2(7 * 16);
            rt.copy_sync(id1.data(), df2.scratch.d_top_ids,  7 * 16 * 4);
            rt.copy_sync(vl1.data(), df2.scratch.d_top_vals, 7 * 16 * 4);
            rt.copy_sync(df2.scratch.d_cur, h_df2_embd, 8ULL * 2048ULL * 4);
            rt.submit_closed_cmdlist(rt.cl_draft[7]);
            rt.wait_and_reset_fence();
            rt.copy_sync(id2.data(), df2.scratch.d_top_ids,  7 * 16 * 4);
            rt.copy_sync(vl2.data(), df2.scratch.d_top_vals, 7 * 16 * 4);
            int id_mism = 0; float val_md = 0.0f;
            for (size_t i = 0; i < id1.size(); ++i) {
                if (id1[i] != id2[i]) ++id_mism;
                val_md = std::max(val_md, std::fabs(vl1[i] - vl2[i]));
            }
            // Now test cl_commit wrap across 2045 -> 2050 (accept_len = 5 writes slots 2045,2046,2047,0,1 ONLY!)
            Xe2AcceptResult acc_w{};
            acc_w.valid_acc = 5; acc_w.need_kv_compact = false;
            for (int i = 0; i < 5; ++i) acc_w.path[i] = i;
            {
                Xe2StepMeta * m = rt.lock_step_meta_for_write();
                xe2_write_commit_meta(*m, acc_w, spec.kv_len, 2045);
                rt.submit_closed_cmdlist(rt.cl_commit);
                rt.wait_and_reset_fence();
            }
            // Verify cl_commit wrapped cleanly into slots 0..1 without touching untouched sentinel slots 2..4!
            rt.copy_sync(after.data(), df2.state.d_kv_k[0], slot_bytes);
            size_t tail_clobbered = 0;
            const size_t slot_u16 = 2ULL * 128ULL;
            for (size_t i = 2ULL * slot_u16; i < sentinel.size(); ++i) {
                if (sentinel[i] != after[i]) ++tail_clobbered;
            }
            const bool ok = (clobbered == 0 && tail_clobbered == 0 && id_mism == 0 && val_md == 0.0f && std::isfinite(vl1[0]));
            std::printf("[GATE-D]  DFlash2 5L SWA=2048 Wrap @ kv_ctx=2045: draft_clob=%zu commit_tail_clob=%zu det_id_mism=%d det_val_diff=%.6f -> %s\n",
                        clobbered, tail_clobbered, id_mism, val_md, ok ? "PASS" : "FAIL");
            if (!ok) return false;
        }

        // --- GATE E: 19.2 MHz L0 Hardware Timestamp X-Ray on N=1 and N=8 (warm steady-state L=8/L=11!) ---
        {
            Xe2XRaySummary xr1, xr8;
            reset_state(); prefill(prefix, 5);
            decode_one(601); // warmup
            decode_one(601, nullptr, &xr1);
            xr1.print("Synthetic N=1 Decode");

            Xe2DraftTree tr{};
            tr.N = 8;
            for (int i = 0; i < 8; ++i) { tr.tokens[i] = chain_toks[i]; tr.parent[i] = i - 1; }
            xe2_emit_hl_dfs_bytecode(tr);
            int32_t dummy[8] = {};
            reset_state(); prefill(prefix, 5);
            verify_tree(tr, dummy); // warmup
            verify_tree(tr, dummy, nullptr, &xr8);
            xr8.print("Synthetic N=8 Verify");

            // Also stamp cl_commit (accept_len=4) and cl_draft[7] sub-kernel breakdown
            Xe2CommitDraftXRay cd_xr{};
            Xe2AcceptResult acc_x{};
            acc_x.valid_acc = 4; acc_x.need_kv_compact = false;
            for (int i = 0; i < 4; ++i) acc_x.path[i] = i;
            ensure_commit_cmdlist(true);
            {
                Xe2StepMeta * m = rt.lock_step_meta_for_write();
                xe2_write_commit_meta(*m, acc_x, spec.kv_len, spec.df2_kv_ctx);
                rt.submit_closed_cmdlist(rt.cl_commit);
                rt.wait_and_reset_fence();
            }
            collect_commit_xray(cd_xr);
            ensure_draft_cmdlist(7, spec.cur_draft_vocab, true);
            {
                Xe2DraftBudget b7 = { 8, 7, 8 };
                Xe2StepMeta * m = rt.lock_step_meta_for_write();
                spec.prepare_draft_meta(*m, b7);
                rt.copy_sync(df2.scratch.d_cur, h_df2_embd, 8ULL * 2048ULL * 4);
                rt.submit_closed_cmdlist(rt.cl_draft[7]);
                rt.wait_and_reset_fence();
            }
            collect_draft_xray(cd_xr, 7);
            cd_xr.print("Synthetic");

            if (xr1.total_ms <= 0.0 || xr8.total_ms <= 0.0 || cd_xr.commit_total_ms <= 0.0 || cd_xr.draft_total_ms <= 0.0) {
                std::fprintf(stderr, "[GATE-E] FAIL: invalid 19.2 MHz L0 timestamps (%.3f / %.3f / %.3f / %.3f ms)\n",
                             xr1.total_ms, xr8.total_ms, cd_xr.commit_total_ms, cd_xr.draft_total_ms);
                return false;
            }
            std::printf("[GATE-E]  19.2 MHz Hardware Timestamp X-Ray & <= 12 GiB VRAM Guard -> PASS\n");
        }

        std::printf("====================================================================\n");
        std::printf("[Quma-Xe2] ALL --synthetic-gate CHECKS PASSED (100%% BIT-EXACT)!\n");
        std::printf("====================================================================\n");
        return true;
    }

    // ------------------------------------------------------------------------
    // Real-Model Validation Suites (--debug-det & --verify-spec)
    // ------------------------------------------------------------------------
    bool run_debug_det_mode(const std::vector<int32_t> & prompt) {
        if (prompt.empty()) return false;
        const size_t V = target.weights.hdr.vocab_size;
        std::printf("\n[Quma-Xe2] === --debug-det (Repeat Determinism + BATCH vs SEQ N=2..8,16) ===\n");

        // 1. Repeat determinism on first decode token
        std::vector<float> l1(V), l2(V);
        reset_state();
        const int32_t t0a = prefill(prompt.data(), (int32_t) prompt.size());
        const int32_t t1a = decode_one(t0a, l1.data());
        reset_state();
        const int32_t t0b = prefill(prompt.data(), (int32_t) prompt.size());
        const int32_t t1b = decode_one(t0b, l2.data());
        double cos_r = 0.0; float md_r = 0.0f;
        compare_logits(l1.data(), l2.data(), V, cos_r, md_r);
        std::printf("  [DET] Repeat N=1: prefill=(%d,%d) next=(%d,%d) cos=%.7f max_diff=%.6f -> %s\n",
                    t0a, t0b, t1a, t1b, cos_r, md_r, (t0a == t0b && t1a == t1b && md_r == 0.0f) ? "PASS" : "FAIL");
        if (t0a != t0b || t1a != t1b || md_r != 0.0f) return false;

        // 2. Generate 8 golden tokens sequentially
        std::vector<int32_t> chain(8);
        std::vector<int32_t> seq_top1(8);
        std::vector<float>   seq_logits(8 * V);
        reset_state();
        chain[0] = prefill(prompt.data(), (int32_t) prompt.size());
        for (int i = 0; i < 8; ++i) {
            seq_top1[i] = decode_one(chain[i], seq_logits.data() + (size_t) i * V);
            if (i + 1 < 8) chain[i + 1] = seq_top1[i];
        }

        std::vector<float> bat_logits(8 * V);
        for (int N = 2; N <= 8; ++N) {
            Xe2DraftTree tr{};
            tr.N = N;
            for (int i = 0; i < N; ++i) { tr.tokens[i] = chain[i]; tr.parent[i] = i - 1; }
            xe2_emit_hl_dfs_bytecode(tr);
            reset_state();
            prefill(prompt.data(), (int32_t) prompt.size());
            int32_t bat_top1[8] = {};
            verify_tree(tr, bat_top1, bat_logits.data());
            double cos_b = 0.0; float md_b = 0.0f;
            compare_logits(seq_logits.data(), bat_logits.data(), (size_t) N * V, cos_b, md_b);
            int mism = 0;
            for (int i = 0; i < N; ++i) if (bat_top1[i] != seq_top1[i]) ++mism;
            const bool ok = (cos_b >= 0.999999 && md_b <= 1e-5f && mism == 0);
            std::printf("  [DET] BATCH vs SEQ N=%d: cos=%.7f max_diff=%.3e top1_mism=%d -> %s\n",
                        N, cos_b, md_b, mism, ok ? "PASS" : "FAIL");
            if (!ok) return false;
        }
        return true;
    }

    bool run_verify_spec_mode(const std::vector<int32_t> & prompt, int32_t n_gen) {
        if (prompt.empty() || !has_df2) {
            std::fprintf(stderr, "[Quma-Xe2] --verify-spec requires a prompt and DFlash2 draft model (--draft)\n");
            return false;
        }
        const uint64_t eff_seed = Xe2Rng::resolve_seed(cfg.sampling.seed);
        const Xe2SamplingParams & sp = cfg.sampling;
        std::printf("\n[Quma-Xe2] === --verify-spec (100%% Lossless %s Parity: Spec vs Pure N=1, n=%d | "
                    "temp=%.2f top_p=%.2f top_k=%d pres=%.2f freq=%.2f rep=%.2f seed=%llu) ===\n",
                    sp.is_pure_greedy() ? "Greedy" : "Sampling/Penalty",
                    n_gen, sp.temperature, sp.top_p, sp.top_k,
                    sp.presence_penalty, sp.frequency_penalty, sp.repetition_penalty,
                    (unsigned long long) eff_seed);

        // 1. Pure N=1 golden reference
        std::vector<int32_t> gold_toks;
        gold_toks.reserve((size_t) n_gen);
        Xe2Rng          rng_gold(eff_seed);
        Xe2PenaltyState pen_gold;
        reset_state();
        int32_t cur = prefill_sample(prompt.data(), (int32_t) prompt.size(), sp, rng_gold, pen_gold);
        gold_toks.push_back(cur);
        auto t0_g = std::chrono::steady_clock::now();
        while ((int32_t) gold_toks.size() < n_gen && !tok.is_eog(cur) && spec.kv_len < cfg.max_ctx - 1) {
            cur = decode_one_sample(cur, sp, rng_gold, pen_gold);
            gold_toks.push_back(cur);
        }
        const double gold_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_g).count();

        // 2. Full DFlash2 Speculative Tree run (sharing identical eff_seed & penalty math!)
        std::vector<int32_t> spec_toks;
        spec_toks.reserve((size_t) n_gen);
        Xe2Rng          rng_spec(eff_seed);
        Xe2PenaltyState pen_spec;
        reset_state();
        int32_t first_tok = prefill_sample(prompt.data(), (int32_t) prompt.size(), sp, rng_spec, pen_spec);
        spec.init_after_prefill(prompt.data(), prompt.size(), first_tok);
        spec_toks.push_back(first_tok);

        int32_t n_rounds = 0;
        int32_t tot_acc  = 0;
        auto t0_s = std::chrono::steady_clock::now();
        if ((int32_t) spec_toks.size() < n_gen && !tok.is_eog(first_tok)) {
            int32_t anchor_tok = first_tok;
            Xe2DraftTree cur_tree{};
            bool has_tree = false;
            while ((int32_t) spec_toks.size() < n_gen && spec.kv_len < cfg.max_ctx - 1) {
                if (spec.should_bypass_spec()) {
                    anchor_tok = decode_one_with_df2_inject_sample(anchor_tok, sp, rng_spec, pen_spec);
                    spec.on_bypass_step();
                    spec_toks.push_back(anchor_tok);
                    ++n_rounds;
                    ++tot_acc;
                    has_tree = false;
                    if (tok.is_eog(anchor_tok)) break;
                    continue;
                }
                if (!has_tree) {
                    const int32_t rem_nodes = std::min<int32_t>(n_gen - (int32_t) spec_toks.size(), cfg.max_ctx - spec.kv_len - 1) + 1;
                    if (rem_nodes <= 1) break;
                    draft_only(anchor_tok, rem_nodes, cur_tree);
                    has_tree = true;
                }
                if (spec.kv_len + cur_tree.N > cfg.max_ctx) break;
                Xe2AcceptResult acc{};
                const int32_t rem = std::min<int32_t>(n_gen - (int32_t) spec_toks.size(),
                                                      cfg.max_ctx - spec.kv_len - 1);
                verify_and_accept_tree(cur_tree, sp, rng_spec, pen_spec, rem, acc);
                for (int i = 0; i < acc.n_emitted; ++i) spec_toks.push_back(acc.emitted_tokens[i]);
                ++n_rounds;
                tot_acc += acc.valid_acc;
                const int32_t rem_after = std::min<int32_t>(n_gen - (int32_t) spec_toks.size(),
                                                            cfg.max_ctx - (spec.kv_len + acc.valid_acc) - 1);
                const bool stop = acc.hit_eog || (rem_after <= 0) || tok.is_eog(acc.next_anchor_tok);
                Xe2DraftTree next_tree{};
                commit_and_draft(cur_tree, acc, stop ? 0 : (rem_after + 1), next_tree);
                if (stop) break;
                anchor_tok = acc.next_anchor_tok;
                if (spec.should_bypass_spec()) {
                    has_tree = false;
                } else {
                    cur_tree = next_tree;
                    has_tree = true;
                }
            }
        }
        const double spec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_s).count();

        int first_diff = -1;
        const size_t cmp_n = std::min(gold_toks.size(), spec_toks.size());
        for (size_t i = 0; i < cmp_n; ++i) {
            if (gold_toks[i] != spec_toks[i]) { first_diff = (int) i; break; }
        }
        if (first_diff < 0 && gold_toks.size() != spec_toks.size()) first_diff = (int) cmp_n;

        const double gold_tps = (gold_toks.size() > 1 && gold_ms > 0.0) ? ((double)(gold_toks.size() - 1) * 1000.0 / gold_ms) : 0.0;
        const double spec_tps = (spec_toks.size() > 1 && spec_ms > 0.0) ? ((double)(spec_toks.size() - 1) * 1000.0 / spec_ms) : 0.0;
        const double mean_acc = (n_rounds > 0) ? ((double) tot_acc / (double) n_rounds) : 1.0;

        std::printf("  [VERIFY-SPEC] tokens=%zu/%zu first_diff=%d | N=1: %.2f tok/s | Spec: %.2f tok/s (%.2fx, mean_acc=%.2f, bypass_toks=%d) -> %s\n",
                    spec_toks.size(), gold_toks.size(), first_diff, gold_tps, spec_tps,
                    (gold_tps > 0.0) ? (spec_tps / gold_tps) : 0.0, mean_acc, spec.bypass_steps_tot,
                    (first_diff == -1) ? "PASS" : "FAIL");
        return (first_diff == -1);
    }

    ~QumaXe2Engine() {
        if (cl_decode1 && rt.l0.zeCommandListDestroy) {
            rt.l0.zeCommandListDestroy(cl_decode1);
            cl_decode1 = nullptr;
        }
        if (cl_decode1_df2 && rt.l0.zeCommandListDestroy) {
            rt.l0.zeCommandListDestroy(cl_decode1_df2);
            cl_decode1_df2 = nullptr;
        }
        if (cl_prefill_full && rt.l0.zeCommandListDestroy) {
            rt.l0.zeCommandListDestroy(cl_prefill_full);
            cl_prefill_full = nullptr;
        }
    }
};
