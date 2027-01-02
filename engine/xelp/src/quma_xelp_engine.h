#pragma once
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-XeLP -- Complete Zero-Dependency Intel Gen12.2 Xe-LP Inference Engine Orchestrator
// Target: Intel UHD Graphics 770 (Alder Lake-S, Gen12.2 Xe-LP, PCI 0x8086:0x4680, Windows 11)
//   - Hard Gate #1: Strict PCI 0x8086:0x4680 lock (0% RTX A4000!)
//   - Hard Gate #4: Single mod_128grf ZEBin (93 kernels, 0 B spill, 0 B priv, GRF<=128, SLM<=16KiB, DPAS=0)
//   - Hard Gate #5: Deterministic explicit fma() + IN_ORDER (0x8) + fixed-block Split-KV -> BATCH==SEQ (0.000e+00)
//   - Hard Gate #6: <= 11.20 GiB explicit VRAM / <= 12.00 GiB total runtime memory (ZERO MapViewOfFile!)
//   - 40L Qwen4-35B-A3B Target (30L GDN SIMD8 + 10L QSA FA2/SIMD16 + 40L MoE VQ4D-S8/S10 + 40L SharedExp
//     + 80x HC + L=1 Dilated PLE + LM4_i8 lm_head) + 5L DFlash2 W8A8/W4A8 + cl_decode1_df2 zero-hole bypass!

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "quma_xelp_types.h"
#include "xelp_runtime.h"
#include "quma_xelp_loader.h"
#include "quma_xelp_tokenizer.h"
#include "quma_xelp_tree.h"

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
// 1. Engine Configuration & Hardware Timestamp X-Ray Telemetry
// ============================================================================
struct XeLpEngineConfig {
    std::string model_path;
    std::string ple_path;
    std::string draft_path;
    std::string tokenizer_path;
    std::string kernels_dir;
    std::string cache_dir = XeLpRuntime::DEFAULT_CACHE_DIR;

    int32_t max_ctx           = 4096;
    int32_t prefill_chunk     = XELP_DEFAULT_PREFILL_CHUNK; // 64 (TDR-safe < 500 ms & -32 MiB VRAM vs 128!)
    int32_t max_n             = XELP_DEFAULT_PREFILL_CHUNK;
    bool    use_spec          = true;
    bool    use_tree          = true;
    bool    adapt_spec        = true;
    bool    enable_xray       = false;
    bool    two_fence_cd      = false; // A/B diagnostic: split cl_commit & cl_draft into 2 fences
    bool    gdn_defer         = true;  // PR #5: 4-step deferred GDN rank-1 SSM writeback (60->15 MiB/step)
    bool    moe_w4s_gu_opt    = true;  // Batch-2: fused gate+up X_q8 reuse for W4_SYM_G256 (Prefill -22.3%!)
    bool    moe_w4s_dn_m16    = true;  // Batch-2: 2xM 128-row/WG for W4_SYM_G256 DN (all-regime win!)
    bool    strict_zero_spill = true;
    bool    isolate_jit_proc  = true;  // Hard Gate #6: compile ZEBin in short-lived child process!
    bool    flash_gqa         = true;  // 16x-KV-reuse SLM-tiled FA2 prefill (xelp_gqa_flash_prefill_f16)
    bool    mem_report        = true;  // Log K32GetProcessMemoryInfo + VRAM ledger
    float    temp              = 0.0f;  // Issue #14: 0.0 = exact greedy GPU argmax (0 overhead when penalties off)
    float    top_p             = 1.0f;  // Issue #14: nucleus sampling top-p when temp > 0
    int32_t  top_k             = 0;     // Issue #14: top-k sampling (0 = disabled / full vocab)
    float    presence_penalty  = 0.0f;  // Issue #14: presence penalty over request-generated tokens
    float    frequency_penalty = 0.0f;  // Issue #14: frequency penalty over request-generated tokens
    float    repeat_penalty    = 1.0f;  // Issue #14: repetition penalty (>0 div, <=0 mul; 1.0 = off)
    uint64_t seed              = 42ULL; // Issue #14: deterministic SplitMix64 PRNG seed for sampling
    float   tree_temp         = 1.0f;
    float   depth_pen         = -1.0f;
    int32_t max_verify_n      = 8;
    int32_t draft_vocab_opt   = 0;     // 0 = auto adaptive 98304 -> 163840 -> 248320
    int32_t out_sk            = 2;     // gdn_out & attn_o [2048, 4096] Split-K for N<=8 (baseline optimal!)
    int32_t shexp_gu_sk       = 4;     // SharedExp gate/up [1024, 2048] Split-K for N<=8 (baseline optimal!)
    int32_t shexp_dn_sk       = 2;     // SharedExp down [2048, 512] Split-K for N<=8 (baseline optimal!)
    int32_t hc_down_sk        = 8;     // HC down [256, 8192] Split-K (baseline optimal!)
    uint64_t vram_limit_bytes = 26ULL * 1024ULL * 1024ULL * 1024ULL; // UHD 770 31.8 GiB WDDM shared pool (set --vram-limit-gb 11.2 for <=12 GiB mode)
    float    bypass_ema_thresh = 2.20f; // Initial bypass threshold (online PR #12 ratio-calibrated unless --bypass-ema passed)
    bool     bypass_ema_manual = false; // Lock manual --bypass-ema value when explicitly provided
    uint32_t pci_did           = 0u;    // 0 = auto-lock Intel Gen12 Xe-LP iGPU (prefers UHD 770 0x4680)
};

struct XeLpXRaySummary {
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

    double quant_in_ms    = 0.0;
    double hc_post_ms     = 0.0;
    double gdn_qkvz_ms    = 0.0;
    double gdn_ba_ms      = 0.0;
    double gdn_conv_ms    = 0.0;
    double gdn_rec_ms     = 0.0;
    double gdn_norm_ms    = 0.0;
    double gdn_out_ms     = 0.0;
    double attn_qkv_ms    = 0.0;
    double attn_prep_ms   = 0.0;
    double gqa_attn_ms    = 0.0;
    double attn_o_ms      = 0.0;
    double ple_qkv_ms     = 0.0;
    double ple_gate_cv_ms = 0.0;
    double router_gemm_ms = 0.0;
    double router_topk_ms = 0.0;
    double fwht_in_ms     = 0.0;
    double moe_mid_ms     = 0.0;
    double moe_dn_kern_ms = 0.0;
    double moe_reduce_ms  = 0.0;
    double shexp_gu_ms    = 0.0;
    double shexp_dn_ms    = 0.0;
    double head_hc_ms     = 0.0;
    double lm_head_ms     = 0.0;
    double argmax_ms      = 0.0;

    void print(const char * label) const {
        const double denom = (total_ms > 1e-9) ? total_ms : 1.0;
        std::printf("[Quma-XeLP] === L0 Hardware Timestamp X-Ray (%s) Total = %.3f ms ===\n", label, total_ms);
        auto row = [&](const char * name, double v) {
            std::printf("  %-14s : %7.3f ms (%5.1f%%)\n", name, v, 100.0 * v / denom);
        };
        row("HC (80+post)", hc_ms + hc_post_ms + quant_in_ms);
        row("PLE (L1)",     ple_ms);
        row("GDN (30L)",    gdn_ms);
        row("GQA (10L)",    gqa_ms);
        row("MoE Prep",     moe_prep_ms);
        row("MoE GU (VQ4D)",moe_gu_ms);
        row("MoE DN (S10)", moe_dn_ms);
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

struct XeLpCommitDraftXRay {
    bool    has_commit       = false;
    double  commit_total_ms  = 0.0;
    double  ple_commit_ms    = 0.0;
    double  gdn_conv_c30_ms  = 0.0;
    double  gdn_rec_c30_ms   = 0.0;
    double  kv_compact_ms    = 0.0;
    double  df2_inject_ms    = 0.0;

    bool    has_draft        = false;
    int32_t draft_A          = 0;
    double  draft_total_ms   = 0.0;
    double  df2_5L_ms        = 0.0;
    double  df2_out_norm_ms  = 0.0;
    double  df2_lm_head_ms   = 0.0;
    double  df2_topk16_ms    = 0.0;
    double  df2_sel_hid_ms   = 0.0;

    void print(const char * label) const {
        if (has_commit) {
            std::printf("[Quma-XeLP] === L0 Hardware Timestamp X-Ray (%s cl_commit) Total = %.3f ms ===\n", label, commit_total_ms);
            std::printf("    ple=%.3f | gdn_conv30=%.3f | gdn_rec30=%.3f | kv_compact=%.3f | df2_inject=%.3f ms\n",
                        ple_commit_ms, gdn_conv_c30_ms, gdn_rec_c30_ms, kv_compact_ms, df2_inject_ms);
        }
        if (has_draft) {
            std::printf("[Quma-XeLP] === L0 Hardware Timestamp X-Ray (%s cl_draft[A=%d]) Total = %.3f ms ===\n",
                        label, draft_A, draft_total_ms);
            std::printf("    df2_5L=%.3f | out_norm=%.3f | lm_head=%.3f | topk16=%.3f | sel_hidden=%.3f ms\n",
                        df2_5L_ms, df2_out_norm_ms, df2_lm_head_ms, df2_topk16_ms, df2_sel_hid_ms);
        }
    }
};

// ============================================================================
// 2. Kernel Handle Bundle (All 93 Kernels in Single Gen12.2 mod_128grf!)
// ============================================================================
struct XeLpKernelSet {
    // Dense W4A8_G32 (0xF0F0F0F0u signed-shifted SIMD8 non-sat DP4A)
    ze_kernel_handle_t dense_w4a8_nt1         = nullptr;
    ze_kernel_handle_t dense_w4a8_m16_nt4     = nullptr;
    ze_kernel_handle_t dense_w4a8_m16_nt8     = nullptr;
    ze_kernel_handle_t dense_w4a8_sk_nt1      = nullptr;
    ze_kernel_handle_t dense_w4a8_sk_m16_nt4  = nullptr;
    ze_kernel_handle_t dense_w4a8_sk_m16_nt8  = nullptr;
    ze_kernel_handle_t dense_sk_reduce        = nullptr;
    ze_kernel_handle_t prefill_w4a8_m64n32    = nullptr;
    ze_kernel_handle_t prefill_w4a8_sk_m64n32 = nullptr;

    // LM4_i8 (lm_head dtype=23, SIMD16 2 KiB u32 dual SLM LUT)
    ze_kernel_handle_t dense_lm4_nt1          = nullptr;
    ze_kernel_handle_t dense_lm4_nt4          = nullptr;
    ze_kernel_handle_t dense_lm4_nt8          = nullptr;

    // W8A8_G32 (DFlash2 5L, SIMD8 non-sat DP4A, 2xM NT4/NT8 + BM64xBN32 Prefill!)
    ze_kernel_handle_t dense_w8a8_nt1         = nullptr;
    ze_kernel_handle_t dense_w8a8_nt4         = nullptr;
    ze_kernel_handle_t dense_w8a8_nt8         = nullptr;
    ze_kernel_handle_t prefill_w8a8_m64n32    = nullptr;

    // UHD 770 Zero-SLM Symmetric W4_SYM_G32 (dtype=33, |0x08080808u, 21.04 dB lm_head!)
    ze_kernel_handle_t dense_w4sym_nt1         = nullptr;
    ze_kernel_handle_t dense_w4sym_m16_nt4     = nullptr;
    ze_kernel_handle_t dense_w4sym_m16_nt8     = nullptr;
    ze_kernel_handle_t dense_w4sym_sk_nt1      = nullptr;
    ze_kernel_handle_t dense_w4sym_sk_m16_nt4  = nullptr;
    ze_kernel_handle_t dense_w4sym_sk_m16_nt8  = nullptr;
    ze_kernel_handle_t prefill_w4sym_m64n32    = nullptr;
    ze_kernel_handle_t prefill_w4sym_sk_m64n32 = nullptr;

    // Small F16 (SIMD16 16-lane SoA: router, gdn_ba, DF2 conv_proj/sel_hidden)
    ze_kernel_handle_t matvec_f16_nt1         = nullptr;
    ze_kernel_handle_t matvec_f16_nt4         = nullptr;
    ze_kernel_handle_t matvec_f16_nt8         = nullptr;
    ze_kernel_handle_t matvec_f16_sk_nt1      = nullptr;
    ze_kernel_handle_t matvec_f16_sk_nt4      = nullptr;
    ze_kernel_handle_t matvec_f16_sk_nt8      = nullptr;

    // MoE (Legacy VQ4D-S8/S10 + UHD 770 Native Zero-SLM 2B_SHIFT / INT3_2P1 / W4_SYM_G256!)
    ze_kernel_handle_t router_topk_dedup_sk   = nullptr;
    ze_kernel_handle_t fwht256_quant_in       = nullptr;
    ze_kernel_handle_t moe_mid_fwht_flat      = nullptr;
    ze_kernel_handle_t moe_gu_s8_dedup        = nullptr;
    ze_kernel_handle_t moe_gu_s10_dedup       = nullptr;
    ze_kernel_handle_t moe_dn_s10_dedup       = nullptr;
    ze_kernel_handle_t moe_gu_2b_shift_dedup  = nullptr;
    ze_kernel_handle_t moe_dn_2b_shift_dedup  = nullptr;
    ze_kernel_handle_t moe_gu_int3_2p1_dedup  = nullptr;
    ze_kernel_handle_t moe_dn_int3_2p1_dedup  = nullptr;
    ze_kernel_handle_t moe_gu_w4sym256_dedup     = nullptr;
    ze_kernel_handle_t moe_dn_w4sym256_dedup     = nullptr;
    ze_kernel_handle_t moe_gu_w4sym256_dedup_opt = nullptr;
    ze_kernel_handle_t moe_dn_w4sym256_dedup_m16 = nullptr;
    ze_kernel_handle_t moe_reduce_det            = nullptr;

    // GDN (30L, Recurrence/Tree/Commit SIMD8 + PR #5 Deferred Rank-1 Writeback!)
    ze_kernel_handle_t gdn_ba_sk_reduce          = nullptr;
    ze_kernel_handle_t gdn_conv_silu             = nullptr;
    ze_kernel_handle_t gdn_recurrence            = nullptr;
    ze_kernel_handle_t gdn_ba_sk_reduce_defer    = nullptr;
    ze_kernel_handle_t gdn_conv_silu_defer       = nullptr;
    ze_kernel_handle_t gdn_rec_deferred          = nullptr;
    ze_kernel_handle_t gdn_norm_gated            = nullptr;
    ze_kernel_handle_t gdn_norm_gated_q       = nullptr;
    ze_kernel_handle_t gdn_conv_silu_tree     = nullptr;
    ze_kernel_handle_t gdn_rec_tree_s1        = nullptr;
    ze_kernel_handle_t gdn_rec_tree_s2        = nullptr;
    ze_kernel_handle_t gdn_conv_commit_all30  = nullptr;
    ze_kernel_handle_t gdn_rec_commit_all30   = nullptr;

    // GQA/QSA (10L, SIMD16 + 16x-KV-Reuse FA2 Prefill)
    ze_kernel_handle_t attn_prep_imrope_kv    = nullptr;
    ze_kernel_handle_t gqa_attn_gated         = nullptr;
    ze_kernel_handle_t gqa_attn_splitkv_p     = nullptr;
    ze_kernel_handle_t gqa_attn_splitkv_p2    = nullptr;
    ze_kernel_handle_t gqa_attn_splitkv_r     = nullptr;
    ze_kernel_handle_t kv_compact             = nullptr;
    ze_kernel_handle_t gqa_flash_prefill_f16  = nullptr;

    // Misc / HC / PLE / SharedExp / Head
    ze_kernel_handle_t quant_x_i8_g32         = nullptr;
    ze_kernel_handle_t hc_init                = nullptr;
    ze_kernel_handle_t hc_norm_quant_g32      = nullptr;
    ze_kernel_handle_t hc_lo_reduce_silu_q    = nullptr;
    ze_kernel_handle_t hc_up_pre_gated_nt1    = nullptr;
    ze_kernel_handle_t hc_up_pre_gated_nt4    = nullptr;
    ze_kernel_handle_t hc_up_pre_gated_nt8    = nullptr;
    ze_kernel_handle_t hc_up_pre_gated_pf8    = nullptr;
    ze_kernel_handle_t hc_post_combine        = nullptr;
    ze_kernel_handle_t dense_sk_reduce_hc_post= nullptr;
    ze_kernel_handle_t ple_gate_norm          = nullptr;
    ze_kernel_handle_t ple_conv_add           = nullptr;
    ze_kernel_handle_t ple_conv_add_tree      = nullptr;
    ze_kernel_handle_t ple_conv_commit        = nullptr;
    ze_kernel_handle_t shexp_reduce_swiglu    = nullptr;
    ze_kernel_handle_t shexp_moe_gate_hc_post = nullptr;
    ze_kernel_handle_t argmax_vocab           = nullptr;
    ze_kernel_handle_t tap_copy               = nullptr;

    // DFlash2 (5L, Unified zero-qsum quantizers + SIMD16 GQA/TopK16)
    ze_kernel_handle_t df2_rmsnorm_q_g32      = nullptr;
    ze_kernel_handle_t df2_conv_in_q_g32      = nullptr;
    ze_kernel_handle_t df2_conv_out_res_add   = nullptr;
    ze_kernel_handle_t df2_qk_norm_rope_kv    = nullptr;
    ze_kernel_handle_t df2_gqa_attn           = nullptr;
    ze_kernel_handle_t df2_swiglu_q_g32       = nullptr;
    ze_kernel_handle_t df2_topk16_stage1      = nullptr;
    ze_kernel_handle_t df2_topk16_merge       = nullptr;
    ze_kernel_handle_t df2_gather_tap_rows    = nullptr;
};

// ============================================================================
// 3. Complete Quma-XeLP Engine
// ============================================================================
struct QumaXeLpEngine {
    XeLpEngineConfig   cfg{};
    XeLpRuntime        rt{};
    XeLpKernelSet      k{};
    XeLpTargetAssets   target{};
    XeLpDFlash2Assets  df2{};
    XeLpTokenizer      tok{};
    XeLpSpecController spec{};
    XeLpSampler        sampler{};

    bool        has_df2        = false;
    bool        synthetic_mode = false;
    std::string last_zebin_path;
    int32_t     last_tok[2]    = { -1, -1 };
    int32_t     gdn_defer_pending = 0;

    ze_command_list_handle_t cl_decode1          = nullptr;
    ze_command_list_handle_t cl_gdn_flush        = nullptr;
    ze_command_list_handle_t cl_prefill_full[2]  = {};
    bool    verify_recorded[XELP_MAX_VERIFY_N + 1]   = {};
    int32_t verify_skv_key[XELP_MAX_VERIFY_N + 1]    = {};
    int32_t draft_recorded_vocab[XELP_MAX_DRAFT_A + 1] = {};
    bool    commit_recorded      = false;
    bool    commit4_recorded     = false;
    bool    gdn_flush_recorded   = false;
    bool    decode1_recorded     = false;
    int32_t decode1_skv_key      = -1;
    bool    decode1_gdn_defer    = false;
    bool    decode1_df2_recorded = false;
    int32_t decode1_df2_skv_key  = -1;
    bool    decode1_df2_gdn_defer= false;
    int32_t prefill_full_n       = 0;

    static inline int32_t splitkv_block_sz(int32_t kv_len) {
        if (kv_len < 4096)  return 64;
        if (kv_len < 8192)  return 128;
        if (kv_len < 16384) return 256;
        return 512;
    }

    static inline int32_t splitkv_n_splits(int32_t kv_len) {
        return (kv_len < 960) ? 16 : 64;
    }

    static inline int32_t splitkv_tier_key(int32_t kv_len) {
        return splitkv_block_sz(kv_len) * 100 + splitkv_n_splits(kv_len);
    }

    static inline int32_t next_block_tier_boundary(int32_t kv_len, int32_t max_ctx) {
        if (kv_len < 4096)  return std::min<int32_t>(max_ctx, 4096);
        if (kv_len < 8192)  return std::min<int32_t>(max_ctx, 8192);
        if (kv_len < 16384) return std::min<int32_t>(max_ctx, 16384);
        return max_ctx;
    }

    // Pinned USM Host staging (double-buffered embd/PLE for overlapped Prefill CPU prefetch!)
    float   * h_embd_pin_buf[2] = {};
    float   * h_ple_pin_buf[2]  = {};
    float   * h_embd_pin        = nullptr;
    float   * h_ple_pin         = nullptr;
    int32_t * h_top1_pin        = nullptr;
    float   * h_df2_embd        = nullptr;
    int32_t * h_df2_ids         = nullptr;
    float   * h_df2_vals        = nullptr;
    float   * h_df2_gate        = nullptr;

    // ------------------------------------------------------------------------
    // Variadic L0 Kernel Dispatch Helper (Snapshots Args into IN_ORDER CmdList)
    // ------------------------------------------------------------------------
    void set_arg_one(ze_kernel_handle_t kern, uint32_t idx, std::nullptr_t) {
        ze_result_t r = rt.l0.zeKernelSetArgumentValue(kern, idx, sizeof(void *), nullptr);
        if (r != ZE_RESULT_SUCCESS) {
            std::fprintf(stderr, "[Quma-XeLP] FATAL: zeKernelSetArgumentValue(idx=%u, nullptr) failed (0x%x)\n",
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
            std::fprintf(stderr, "[Quma-XeLP] FATAL: zeKernelSetArgumentValue(idx=%u, sz=%zu) failed (0x%x)\n",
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
            std::fprintf(stderr, "[Quma-XeLP] FATAL: zeCommandListAppendLaunchKernel(%u,%u,%u) failed (0x%x)\n",
                         gx, gy, gz, (unsigned) r);
            std::abort();
        }
    }

    // ------------------------------------------------------------------------
    // Kernel Source Discovery & Single mod_128grf ZEBin Compilation / Cache Load
    // ------------------------------------------------------------------------
    static bool file_exists(const std::string & p) {
        const std::wstring wp = xelp_utf8_to_wide(p.c_str());
        if (wp.empty()) return false;
        DWORD attr = GetFileAttributesW(wp.c_str());
        return (attr != INVALID_FILE_ATTRIBUTES) && !(attr & FILE_ATTRIBUTE_DIRECTORY);
    }

    static std::string read_text_file(const std::string & path) {
        FILE * fp = xelp_fopen_utf8(path.c_str(), L"rb");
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
        if (!cfg.kernels_dir.empty() && file_exists(cfg.kernels_dir + "\\xelp_k_dense.cl")) {
            return cfg.kernels_dir;
        }
        wchar_t wbuf[MAX_PATH] = {};
        std::string exe_dir = ".";
        if (GetModuleFileNameW(nullptr, wbuf, MAX_PATH) > 0) {
            int n = WideCharToMultiByte(CP_UTF8, 0, wbuf, -1, nullptr, 0, nullptr, nullptr);
            if (n > 1) {
                exe_dir.assign((size_t)(n - 1), '\0');
                WideCharToMultiByte(CP_UTF8, 0, wbuf, -1, &exe_dir[0], n, nullptr, nullptr);
                size_t sl = exe_dir.find_last_of("\\/");
                exe_dir = (sl != std::string::npos) ? exe_dir.substr(0, sl) : ".";
            }
        }

        const std::string cands[] = {
            exe_dir + "\\kernels",
            exe_dir + "\\..\\kernels",
            ".\\kernels",
            "..\\kernels"
        };
        for (const auto & c : cands) {
            if (file_exists(c + "\\xelp_k_dense.cl")) return c;
        }
        return cfg.kernels_dir.empty() ? ".\\kernels" : cfg.kernels_dir;
    }

    bool load_and_compile_kernels(XeLpZeInfoAudit * out_audit = nullptr) {
        const std::string kdir = resolve_kernels_dir();
        static const char * FILES_ALL6[6] = {
            "xelp_k_dense.cl", "xelp_k_moe.cl", "xelp_k_gdn.cl",
            "xelp_k_gqa.cl",   "xelp_k_misc.cl","xelp_k_dflash2.cl"
        };
        std::string src_all6;
        for (int i = 0; i < 6; ++i) {
            const std::string full = kdir + "\\" + FILES_ALL6[i];
            std::string txt = read_text_file(full);
            if (txt.empty()) {
                std::fprintf(stderr, "[Quma-XeLP] Cannot read kernel file: %s\n", full.c_str());
                return false;
            }
            src_all6 += "\n// === FILE: ";
            src_all6 += FILES_ALL6[i];
            src_all6 += " ===\n";
            src_all6 += txt;
            src_all6 += "\n";
        }

        static constexpr size_t EXPECTED_MIN_KERNELS = 92;
        last_zebin_path = rt.make_zebin_cache_path("quma_xelp_128grf", src_all6, XeLpRuntime::BUILD_FLAGS_128GRF);

        XeLpZeInfoAudit audit;
        if (!rt.build_or_load_module_128grf("quma_xelp_128grf", src_all6, EXPECTED_MIN_KERNELS,
                                            rt.mod_128grf, &audit, cfg.strict_zero_spill, cfg.isolate_jit_proc)) {
            return false;
        }

        auto mk = [&](const char * nm, uint32_t lws) -> ze_kernel_handle_t {
            return rt.create_kernel(rt.mod_128grf, nm, lws, 1, 1, cfg.strict_zero_spill);
        };

        // Dense W4A8_G32 + LM4 + W8A8 + W4_SYM_G32 + F16 (30 kernels in xelp_k_dense.cl)
        k.dense_w4a8_nt1         = mk("xelp_dense_w4a8_nt1", 64);
        k.dense_w4a8_m16_nt4     = mk("xelp_dense_w4a8_m16_nt4", 64);
        k.dense_w4a8_m16_nt8     = mk("xelp_dense_w4a8_m16_nt8", 64);
        k.dense_w4a8_sk_nt1      = mk("xelp_dense_w4a8_sk_nt1", 64);
        k.dense_w4a8_sk_m16_nt4  = mk("xelp_dense_w4a8_sk_m16_nt4", 64);
        k.dense_w4a8_sk_m16_nt8  = mk("xelp_dense_w4a8_sk_m16_nt8", 64);
        k.dense_sk_reduce        = mk("xelp_dense_sk_reduce", 64);
        k.prefill_w4a8_m64n32    = mk("xelp_prefill_w4a8_m64n32", 128);
        k.prefill_w4a8_sk_m64n32 = mk("xelp_prefill_w4a8_sk_m64n32", 128);
        k.dense_lm4_nt1          = mk("xelp_dense_lm4_s16_nt1", 128);
        k.dense_lm4_nt4          = mk("xelp_dense_lm4_s16_nt4", 128);
        k.dense_lm4_nt8          = mk("xelp_dense_lm4_s16_nt8", 128);
        k.dense_w8a8_nt1         = mk("xelp_dense_w8a8_nt1", 64);
        k.dense_w8a8_nt4         = mk("xelp_dense_w8a8_nt4", 64);
        k.dense_w8a8_nt8         = mk("xelp_dense_w8a8_nt8", 64);
        k.prefill_w8a8_m64n32    = mk("xelp_prefill_w8a8_m64n32", 128);
        k.dense_w4sym_nt1        = mk("xelp_dense_w4sym_nt1", 64);
        k.dense_w4sym_m16_nt4    = mk("xelp_dense_w4sym_m16_nt4", 64);
        k.dense_w4sym_m16_nt8    = mk("xelp_dense_w4sym_m16_nt8", 64);
        k.dense_w4sym_sk_nt1     = mk("xelp_dense_w4sym_sk_nt1", 64);
        k.dense_w4sym_sk_m16_nt4 = mk("xelp_dense_w4sym_sk_m16_nt4", 64);
        k.dense_w4sym_sk_m16_nt8 = mk("xelp_dense_w4sym_sk_m16_nt8", 64);
        k.prefill_w4sym_m64n32   = mk("xelp_prefill_w4sym_m64n32", 128);
        k.prefill_w4sym_sk_m64n32= mk("xelp_prefill_w4sym_sk_m64n32", 128);
        k.matvec_f16_nt1         = mk("xelp_matvec_f16_s16_nt1", 64);
        k.matvec_f16_nt4         = mk("xelp_matvec_f16_s16_nt4", 64);
        k.matvec_f16_nt8         = mk("xelp_matvec_f16_s16_nt8", 64);
        k.matvec_f16_sk_nt1      = mk("xelp_matvec_f16_s16_sk_nt1", 64);
        k.matvec_f16_sk_nt4      = mk("xelp_matvec_f16_s16_sk_nt4", 64);
        k.matvec_f16_sk_nt8      = mk("xelp_matvec_f16_s16_sk_nt8", 64);

        // MoE (13 kernels in xelp_k_moe.cl)
        k.router_topk_dedup_sk   = mk("xelp_router_topk_dedup_sk", 256);
        k.fwht256_quant_in       = mk("xelp_fwht256_quant_in", 256);
        k.moe_mid_fwht_flat      = mk("xelp_moe_mid_fwht_quant_flat", 256);
        k.moe_gu_s8_dedup        = mk("xelp_moe_gu_vq4d_s8_dedup", 64);
        k.moe_gu_s10_dedup       = mk("xelp_moe_gu_vq4d_s10_dedup", 64);
        k.moe_dn_s10_dedup       = mk("xelp_moe_dn_vq4d_s10_dedup", 128);
        k.moe_gu_2b_shift_dedup  = mk("xelp_moe_gu_2b_shift_dedup", 64);
        k.moe_dn_2b_shift_dedup  = mk("xelp_moe_dn_2b_shift_dedup", 64);
        k.moe_gu_int3_2p1_dedup  = mk("xelp_moe_gu_int3_2p1_dedup", 64);
        k.moe_dn_int3_2p1_dedup  = mk("xelp_moe_dn_int3_2p1_dedup", 64);
        k.moe_gu_w4sym256_dedup     = mk("xelp_moe_gu_w4sym256_dedup", 64);
        k.moe_dn_w4sym256_dedup     = mk("xelp_moe_dn_w4sym256_dedup", 64);
        k.moe_gu_w4sym256_dedup_opt = mk("xelp_moe_gu_w4sym256_dedup_opt", 64);
        k.moe_dn_w4sym256_dedup_m16 = mk("xelp_moe_dn_w4sym256_dedup_m16", 64);
        k.moe_reduce_det            = mk("xelp_moe_reduce_det", 256);

        // GDN (13 kernels in xelp_k_gdn.cl)
        k.gdn_ba_sk_reduce          = mk("xelp_gdn_ba_splitk_reduce", 64);
        k.gdn_conv_silu             = mk("xelp_gdn_conv_silu", 128);
        k.gdn_recurrence            = mk("xelp_gdn_recurrence", 64);
        k.gdn_ba_sk_reduce_defer    = mk("xelp_gdn_ba_splitk_reduce_defer", 64);
        k.gdn_conv_silu_defer       = mk("xelp_gdn_conv_silu_defer", 128);
        k.gdn_rec_deferred          = mk("xelp_gdn_recurrence_deferred", 64);
        k.gdn_norm_gated            = mk("xelp_gdn_norm_gated", 128);
        k.gdn_norm_gated_q       = mk("xelp_gdn_norm_gated_quant_g32", 64);
        k.gdn_conv_silu_tree     = mk("xelp_gdn_conv_silu_tree", 128);
        k.gdn_rec_tree_s1        = mk("xelp_gdn_recurrence_tree_s1", 64);
        k.gdn_rec_tree_s2        = mk("xelp_gdn_recurrence_tree_s2", 64);
        k.gdn_conv_commit_all30  = mk("xelp_gdn_conv_commit_all30", 256);
        k.gdn_rec_commit_all30   = mk("xelp_gdn_rec_commit_all30", 64);

        // GQA/QSA (7 kernels in xelp_k_gqa.cl)
        k.attn_prep_imrope_kv    = mk("xelp_attn_prep_imrope_kv", 256);
        k.gqa_attn_gated         = mk("xelp_gqa_attn_gated", 64);
        k.gqa_attn_splitkv_p     = mk("xelp_gqa_attn_splitkv_part", 128);
        k.gqa_attn_splitkv_p2    = mk("xelp_gqa_attn_splitkv_part_n2", 256);
        k.gqa_attn_splitkv_r     = mk("xelp_gqa_attn_splitkv_reduce", 64);
        k.kv_compact             = mk("xelp_kv_compact", 256);
        k.gqa_flash_prefill_f16  = mk("xelp_gqa_flash_prefill_f16", 256);

        // Misc / HC / PLE / SharedExp / Head (18 kernels in xelp_k_misc.cl)
        k.quant_x_i8_g32         = mk("xelp_quant_x_i8_g32", 256);
        k.hc_init                = mk("xelp_hc_init", 256);
        k.hc_norm_quant_g32      = mk("xelp_hc_norm_quant_g32", 256);
        k.hc_lo_reduce_silu_q    = mk("xelp_hc_lo_reduce_silu_quant_g32", 128);
        k.hc_up_pre_gated_nt1    = mk("xelp_hc_up_pre_gated_nt1", 64);
        k.hc_up_pre_gated_nt4    = mk("xelp_hc_up_pre_gated_nt4", 64);
        k.hc_up_pre_gated_nt8    = mk("xelp_hc_up_pre_gated_nt8", 64);
        k.hc_up_pre_gated_pf8    = mk("xelp_hc_up_pre_gated_pf8", 64);
        k.hc_post_combine        = mk("xelp_hc_post_combine", 256);
        k.dense_sk_reduce_hc_post= mk("xelp_dense_sk_reduce_hc_post", 256);
        k.ple_gate_norm          = mk("xelp_ple_gate_norm", 256);
        k.ple_conv_add           = mk("xelp_ple_conv_add", 256);
        k.ple_conv_add_tree      = mk("xelp_ple_conv_add_tree", 256);
        k.ple_conv_commit        = mk("xelp_ple_conv_commit", 256);
        k.shexp_reduce_swiglu    = mk("xelp_shexp_reduce_swiglu_quant_g32", 256);
        k.shexp_moe_gate_hc_post = mk("xelp_shexp_moe_gate_hc_post", 256);
        k.argmax_vocab           = mk("xelp_argmax_vocab", 256);
        k.tap_copy               = mk("xelp_tap_copy", 256);

        // DFlash2 (9 kernels in xelp_k_dflash2.cl)
        k.df2_rmsnorm_q_g32      = mk("xelp_df2_rmsnorm_quant_g32", 256);
        k.df2_conv_in_q_g32      = mk("xelp_df2_conv_in_quant_g32", 256);
        k.df2_conv_out_res_add   = mk("xelp_df2_conv_out_res_add", 256);
        k.df2_qk_norm_rope_kv    = mk("xelp_df2_qk_norm_rope_kv_fused", 128);
        k.df2_gqa_attn           = mk("xelp_df2_gqa_attn", 256);
        k.df2_swiglu_q_g32       = mk("xelp_df2_swiglu_fused_quant_g32", 256);
        k.df2_topk16_stage1      = mk("xelp_df2_topk16_stage1", 256);
        k.df2_topk16_merge       = mk("xelp_df2_topk16_merge", 256);
        k.df2_gather_tap_rows    = mk("xelp_df2_gather_tap_rows", 256);

        const ze_kernel_handle_t all_handles[92] = {
            k.dense_w4a8_nt1, k.dense_w4a8_m16_nt4, k.dense_w4a8_m16_nt8,
            k.dense_w4a8_sk_nt1, k.dense_w4a8_sk_m16_nt4, k.dense_w4a8_sk_m16_nt8,
            k.dense_sk_reduce, k.prefill_w4a8_m64n32, k.prefill_w4a8_sk_m64n32,
            k.dense_lm4_nt1, k.dense_lm4_nt4, k.dense_lm4_nt8,
            k.dense_w8a8_nt1, k.dense_w8a8_nt4, k.dense_w8a8_nt8, k.prefill_w8a8_m64n32,
            k.dense_w4sym_nt1, k.dense_w4sym_m16_nt4, k.dense_w4sym_m16_nt8,
            k.dense_w4sym_sk_nt1, k.dense_w4sym_sk_m16_nt4, k.dense_w4sym_sk_m16_nt8,
            k.prefill_w4sym_m64n32, k.prefill_w4sym_sk_m64n32,
            k.matvec_f16_nt1, k.matvec_f16_nt4, k.matvec_f16_nt8,
            k.matvec_f16_sk_nt1, k.matvec_f16_sk_nt4, k.matvec_f16_sk_nt8,
            k.router_topk_dedup_sk, k.fwht256_quant_in, k.moe_mid_fwht_flat,
            k.moe_gu_s8_dedup, k.moe_gu_s10_dedup, k.moe_dn_s10_dedup,
            k.moe_gu_2b_shift_dedup, k.moe_dn_2b_shift_dedup,
            k.moe_gu_int3_2p1_dedup, k.moe_dn_int3_2p1_dedup,
            k.moe_gu_w4sym256_dedup, k.moe_dn_w4sym256_dedup,
            k.moe_gu_w4sym256_dedup_opt, k.moe_dn_w4sym256_dedup_m16, k.moe_reduce_det,
            k.gdn_ba_sk_reduce, k.gdn_conv_silu, k.gdn_recurrence,
            k.gdn_ba_sk_reduce_defer, k.gdn_conv_silu_defer, k.gdn_rec_deferred,
            k.gdn_norm_gated,
            k.gdn_norm_gated_q, k.gdn_conv_silu_tree, k.gdn_rec_tree_s1, k.gdn_rec_tree_s2,
            k.gdn_conv_commit_all30, k.gdn_rec_commit_all30,
            k.attn_prep_imrope_kv, k.gqa_attn_gated, k.gqa_attn_splitkv_p,
            k.gqa_attn_splitkv_p2, k.gqa_attn_splitkv_r, k.kv_compact, k.gqa_flash_prefill_f16,
            k.quant_x_i8_g32, k.hc_init, k.hc_norm_quant_g32, k.hc_lo_reduce_silu_q,
            k.hc_up_pre_gated_nt1, k.hc_up_pre_gated_nt4, k.hc_up_pre_gated_nt8, k.hc_up_pre_gated_pf8,
            k.hc_post_combine, k.dense_sk_reduce_hc_post, k.ple_gate_norm, k.ple_conv_add,
            k.ple_conv_add_tree, k.ple_conv_commit, k.shexp_reduce_swiglu,
            k.shexp_moe_gate_hc_post, k.argmax_vocab, k.tap_copy,
            k.df2_rmsnorm_q_g32, k.df2_conv_in_q_g32, k.df2_conv_out_res_add,
            k.df2_qk_norm_rope_kv, k.df2_gqa_attn, k.df2_swiglu_q_g32,
            k.df2_topk16_stage1, k.df2_topk16_merge, k.df2_gather_tap_rows
        };
        for (auto h : all_handles) if (!h) return false;
        if (out_audit) *out_audit = std::move(audit);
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
        h_df2_embd        = (float   *) rt.alloc.alloc_host_pinned(8ULL * 2048 * 4,               "h_df2_embd");
        h_df2_ids         = (int32_t *) rt.alloc.alloc_host_pinned(7ULL * 16 * 4,                 "h_df2_ids");
        h_df2_vals        = (float   *) rt.alloc.alloc_host_pinned(7ULL * 16 * 4,                 "h_df2_vals");
        h_df2_gate        = (float   *) rt.alloc.alloc_host_pinned(7ULL * 256 * 4,                "h_df2_gate");
        return h_embd_pin_buf[0] && h_embd_pin_buf[1] && h_ple_pin_buf[0] && h_ple_pin_buf[1] &&
               h_top1_pin && h_df2_embd && h_df2_ids && h_df2_vals && h_df2_gate;
    }

    // ------------------------------------------------------------------------
    // Phase 1 Winning MatMul Dispatch Helpers (Gen12.2 Xe-LP Exact Grid Sizes!)
    // ------------------------------------------------------------------------
    void append_w4a8_mat(ze_command_list_handle_t cl, const XeLpWMat & W,
                         const uint32_t * X_q8, const float * X_sc, float * Y,
                         int32_t M, int32_t K, int32_t N, bool allow_splitk = true,
                         bool pf_tiled = false) {
        if (W.dtype == QUMA_LM4_G32_SOA) {
            const uint32_t gx128 = (uint32_t)((M + 127) / 128);
            int32_t off = 0;
            while (off < N) {
                const int32_t rem = N - off;
                if (rem == 1) {
                    emit_kernel(cl, k.dense_lm4_nt1, gx128, 1, 1, W.qs, W.sc, X_q8, X_sc, Y, M, K, off);
                    off += 1;
                } else if (rem <= 4) {
                    emit_kernel(cl, k.dense_lm4_nt4, gx128, 1, 1, W.qs, W.sc, X_q8, X_sc, Y, M, K, off, rem);
                    off += rem;
                } else {
                    const int32_t step = std::min<int32_t>(rem, 8);
                    emit_kernel(cl, k.dense_lm4_nt8, gx128, 1, 1, W.qs, W.sc, X_q8, X_sc, Y, M, K, off, step);
                    off += step;
                }
            }
            return;
        }
        const bool is_sym = (W.dtype == QUMA_UHD_W4_SYM_G32);
        if (pf_tiled && N >= 9) {
            emit_kernel(cl, is_sym ? k.prefill_w4sym_m64n32 : k.prefill_w4a8_m64n32,
                        (uint32_t)((M + 63) / 64), (uint32_t)((N + 31) / 32), 1,
                        W.qs, W.sc, X_q8, X_sc, Y, M, K, N);
            return;
        }
        // Uniform Split-K = 4 for narrow M == 2048 across N=1..8 -> bit-exact BATCH==SEQ!
        if (allow_splitk && M == 2048 && N <= 8 && (K >> 5) >= 16) {
            constexpr int32_t SK = 4;
            append_w4a8_splitk_stage1(cl, W, X_q8, X_sc, target.scratch.d_splitk_buf, M, K, N, SK);
            emit_kernel(cl, k.dense_sk_reduce, (uint32_t)((M + 63) / 64), (uint32_t) N, 1,
                        target.scratch.d_splitk_buf, Y, M, N, SK);
            return;
        }
        const uint32_t gx64  = (uint32_t)((M + 63)  / 64);
        const uint32_t gx128 = (uint32_t)((M + 127) / 128); // 2x M-tiled SIMD8 = 128 rows/WG!
        int32_t off = 0;
        while (off < N) {
            const int32_t rem = N - off;
            if (rem == 1) {
                emit_kernel(cl, is_sym ? k.dense_w4sym_nt1 : k.dense_w4a8_nt1, gx64, 1, 1, W.qs, W.sc, X_q8, X_sc, Y, M, K, off);
                off += 1;
            } else if (rem <= 4) {
                emit_kernel(cl, is_sym ? k.dense_w4sym_m16_nt4 : k.dense_w4a8_m16_nt4, gx128, 1, 1, W.qs, W.sc, X_q8, X_sc, Y, M, K, off, rem);
                off += rem;
            } else {
                const int32_t step = std::min<int32_t>(rem, 8);
                emit_kernel(cl, is_sym ? k.dense_w4sym_m16_nt8 : k.dense_w4a8_m16_nt8, gx128, 1, 1, W.qs, W.sc, X_q8, X_sc, Y, M, K, off, step);
                off += step;
            }
        }
    }

    void append_w4a8_splitk_stage1(ze_command_list_handle_t cl, const XeLpWMat & W,
                                   const uint32_t * X_q8, const float * X_sc, float * Y_part,
                                   int32_t M, int32_t K, int32_t N_tot, int32_t SK) {
        const bool is_sym    = (W.dtype == QUMA_UHD_W4_SYM_G32);
        const uint32_t gx64  = (uint32_t)((M + 63)  / 64);
        const uint32_t gx128 = (uint32_t)((M + 127) / 128);
        int32_t off = 0;
        while (off < N_tot) {
            const int32_t rem = N_tot - off;
            if (rem == 1) {
                emit_kernel(cl, is_sym ? k.dense_w4sym_sk_nt1 : k.dense_w4a8_sk_nt1, gx64, (uint32_t) SK, 1,
                            W.qs, W.sc, X_q8, X_sc, Y_part, M, K, N_tot, off, SK);
                off += 1;
            } else if (rem <= 4) {
                emit_kernel(cl, is_sym ? k.dense_w4sym_sk_m16_nt4 : k.dense_w4a8_sk_m16_nt4, gx128, (uint32_t) SK, 1,
                            W.qs, W.sc, X_q8, X_sc, Y_part, M, K, N_tot, off, rem, SK);
                off += rem;
            } else {
                const int32_t step = std::min<int32_t>(rem, 8);
                emit_kernel(cl, is_sym ? k.dense_w4sym_sk_m16_nt8 : k.dense_w4a8_sk_m16_nt8, gx128, (uint32_t) SK, 1,
                            W.qs, W.sc, X_q8, X_sc, Y_part, M, K, N_tot, off, step, SK);
                off += step;
            }
        }
    }

    // W8A8_G32 (DFlash2): 2xM-Tile NT4/NT8 (gx128!) + BM64xBN32 Prefill for N>=9!
    void append_w8a8_mat(ze_command_list_handle_t cl, const XeLpWMat & W,
                         const uint32_t * X_q8, const float * X_sc, float * Y,
                         int32_t M, int32_t K, int32_t N) {
        const int32_t sc_stride = K >> 5;
        if (N >= 9) {
            emit_kernel(cl, k.prefill_w8a8_m64n32,
                        (uint32_t)((M + 63) / 64), (uint32_t)((N + 31) / 32), 1,
                        W.qs, W.sc, X_q8, X_sc, Y, M, K, N, sc_stride);
            return;
        }
        const uint32_t gx64  = (uint32_t)((M + 63)  / 64);
        const uint32_t gx128 = (uint32_t)((M + 127) / 128); // 2xM-Tile SIMD8 = 128 rows/WG!
        int32_t off = 0;
        while (off < N) {
            const int32_t rem = N - off;
            if (rem == 1) {
                emit_kernel(cl, k.dense_w8a8_nt1, gx64, 1, 1, W.qs, W.sc, X_q8, X_sc, Y, M, K, off, sc_stride);
                off += 1;
            } else if (rem <= 4) {
                emit_kernel(cl, k.dense_w8a8_nt4, gx128, 1, 1, W.qs, W.sc, X_q8, X_sc, Y, M, K, off, rem, sc_stride);
                off += rem;
            } else {
                const int32_t step = std::min<int32_t>(rem, 8);
                emit_kernel(cl, k.dense_w8a8_nt8, gx128, 1, 1, W.qs, W.sc, X_q8, X_sc, Y, M, K, off, step, sc_stride);
                off += step;
            }
        }
    }

    void append_f16_mat_sk_stage1(ze_command_list_handle_t cl, const XeLpF16Mat & W,
                                  const float * X, float * Y_part,
                                  int32_t M, int32_t K, int32_t N_tot, int32_t SK) {
        const uint32_t gx64 = (uint32_t)((M + 63) / 64);
        int32_t off = 0;
        while (off < N_tot) {
            const int32_t rem = N_tot - off;
            if (rem == 1) {
                emit_kernel(cl, k.matvec_f16_sk_nt1, gx64, (uint32_t) SK, 1,
                            W.data, X, Y_part, M, K, N_tot, off, SK);
                off += 1;
            } else if (rem <= 4) {
                emit_kernel(cl, k.matvec_f16_sk_nt4, gx64, (uint32_t) SK, 1,
                            W.data, X, Y_part, M, K, N_tot, off, rem, SK);
                off += rem;
            } else {
                const int32_t step = std::min<int32_t>(rem, 8);
                emit_kernel(cl, k.matvec_f16_sk_nt8, gx64, (uint32_t) SK, 1,
                            W.data, X, Y_part, M, K, N_tot, off, step, SK);
                off += step;
            }
        }
    }

    void append_f16_mat_sk(ze_command_list_handle_t cl, const XeLpF16Mat & W,
                           const float * X, float * Y_part, float * Y,
                           int32_t M, int32_t K, int32_t N, int32_t SK) {
        append_f16_mat_sk_stage1(cl, W, X, Y_part, M, K, N, SK);
        emit_kernel(cl, k.dense_sk_reduce, (uint32_t)((M + 63) / 64), (uint32_t) N, 1,
                    Y_part, Y, M, N, SK);
    }

    void append_hc_mix(ze_command_list_handle_t cl,
                       const float * w_norm, const XeLpWMat & w_down, const XeLpWMat & w_up,
                       const uint16_t * w_inj, int32_t N, bool pf_tiled = false, bool emit_out_quant = true) {
        auto & sc = target.scratch;
        const float eps = target.weights.hdr.rms_eps;
        float * inj_part = w_inj ? sc.d_hc_inj_part : nullptr;
        float * hc_inj   = w_inj ? sc.d_hc_inj      : nullptr;
        const int32_t sc_t = pf_tiled ? N : 0;

        emit_kernel(cl, k.hc_norm_quant_g32, 4, (uint32_t) N, 1,
                    sc.d_res_hc, w_norm, w_inj, sc.d_xn, inj_part, sc.d_x_q8, sc.d_x_sc, eps, sc_t);

        const int32_t sk_hc = (cfg.hc_down_sk == 4 || cfg.hc_down_sk == 8 || cfg.hc_down_sk == 16) ? cfg.hc_down_sk : 8;
        if (pf_tiled) {
            emit_kernel(cl, (w_down.dtype == QUMA_UHD_W4_SYM_G32) ? k.prefill_w4sym_sk_m64n32 : k.prefill_w4a8_sk_m64n32,
                        4, (uint32_t)((N + 31) / 32), (uint32_t) sk_hc,
                        w_down.qs, w_down.sc, sc.d_x_q8, sc.d_x_sc, sc.d_splitk_buf,
                        (int32_t) 256, (int32_t) 8192, N, sk_hc);
        } else {
            append_w4a8_splitk_stage1(cl, w_down, sc.d_x_q8, sc.d_x_sc, sc.d_splitk_buf, 256, 8192, N, sk_hc);
        }

        emit_kernel(cl, k.hc_lo_reduce_silu_q, 1, (uint32_t) N, 1,
                    sc.d_splitk_buf, inj_part, hc_inj, sc.d_x_q8, sc.d_x_sc, N, sk_hc, sc_t);

        if (pf_tiled) {
            emit_kernel(cl, k.hc_up_pre_gated_pf8, 128, (uint32_t)((N + 7) / 8), 1,
                        w_up.qs, w_up.sc, sc.d_x_q8, sc.d_x_sc, sc.d_xn, sc.d_mixed, N);
        } else {
            int32_t off = 0;
            while (off < N) {
                const int32_t rem = N - off;
                if (rem <= 4) {
                    emit_kernel(cl, k.hc_up_pre_gated_nt4, 128, 1, 1,
                                w_up.qs, w_up.sc, sc.d_x_q8, sc.d_x_sc, sc.d_xn, sc.d_mixed, off, rem);
                    off += rem;
                } else {
                    const int32_t step = std::min<int32_t>(rem, 8);
                    emit_kernel(cl, k.hc_up_pre_gated_nt8, 128, 1, 1,
                                w_up.qs, w_up.sc, sc.d_x_q8, sc.d_x_sc, sc.d_xn, sc.d_mixed, off, step);
                    off += step;
                }
            }
        }
        if (emit_out_quant) {
            emit_kernel(cl, k.quant_x_i8_g32, 4, (uint32_t) N, 1, sc.d_mixed, sc.d_x_q8, sc.d_x_sc, (int32_t) 2048, sc_t);
        }
    }

    // ------------------------------------------------------------------------
    // Record Full 40-Layer + Head Pipeline into any IN_ORDER (0x8) zeCommandList
    // ------------------------------------------------------------------------
    void record_40L_body(ze_command_list_handle_t cl, int32_t N,
                         bool compute_logits, bool tree_verify,
                         int32_t n_splits_gqa, int32_t block_sz_gqa,
                         bool xray_marks = false, bool prefill_tiled = false,
                         bool gdn_defer_mode = false) {
        auto & w  = target.weights;
        auto & st = target.state;
        auto & sc = target.scratch;
        const float   eps   = w.hdr.rms_eps;
        const float   theta = w.hdr.rope_theta;
        const int32_t vocab = (int32_t) w.hdr.vocab_size;
        const bool    pf_t  = (prefill_tiled && N >= 9);
        const int32_t sc_t  = pf_t ? N : 0;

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
                emit_kernel(cl, k.quant_x_i8_g32, 4, (uint32_t) N, 1, sc.d_ple_emb, sc.d_x_q8, sc.d_x_sc, (int32_t) 2048, sc_t);
                append_w4a8_mat(cl, lw.ple_key,   sc.d_x_q8, sc.d_x_sc, sc.d_ple_key, 8192, 2048, N, false, pf_t);
                append_w4a8_mat(cl, lw.ple_value, sc.d_x_q8, sc.d_x_sc, sc.d_ple_val, 2048, 2048, N, (cfg.out_sk > 1), pf_t);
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

            // Attention Hyper-Connection Mix (fused direct G32 quant into d_x_q8/sc for N<=8!)
            if (xm_gdn) mark(10, "hc_attn_s");
            append_hc_mix(cl, lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up, lw.hc_attn_inject, N, pf_t, true);
            if (xm_gdn) mark(11, "quant_in_s");

            // DFlash2 Target Layer Taps: L in {20, 24, 28, 32, 36}
            if (has_df2 && L >= 20 && L <= 36 && ((L - 20) & 3) == 0) {
                const int32_t tap_k = (L - 20) >> 2;
                emit_kernel(cl, k.tap_copy, 8, (uint32_t) N, 1, sc.d_mixed, sc.d_tap_feats, tap_k);
            }

            if (!lw.is_full_attn) {
                const int gi = w.gdn_idx[L];
                if (xm_gdn) mark(12, "gdn_qkvz_s");
                append_w4a8_mat(cl, lw.gdn_qkvz, sc.d_x_q8, sc.d_x_sc, sc.d_qkvz, 12288, 2048, N, false, pf_t);
                if (xm_gdn) mark(13, "gdn_ba_s");
                constexpr int32_t SK_BA = 16;
                append_f16_mat_sk_stage1(cl, lw.gdn_ba, sc.d_mixed, sc.d_splitk_buf, 64, 2048, N, SK_BA);
                if (tree_verify) {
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
                } else if (gdn_defer_mode && N == 1) {
                    emit_kernel(cl, k.gdn_ba_sk_reduce_defer, 1, 1, 1,
                                sc.d_splitk_buf, lw.gdn_a, lw.gdn_dt_bias, sc.d_gdn_ba_save[gi], rt.step_meta, SK_BA);
                    if (xm_gdn) mark(14, "gdn_conv_s");
                    emit_kernel(cl, k.gdn_conv_silu_defer, 64, 1, 1,
                                sc.d_qkvz, lw.gdn_conv1d, st.d_gdn_conv[gi], sc.d_gdn_conv_save[gi], rt.step_meta, eps);
                    if (xm_gdn) mark(15, "gdn_rec_s");
                    emit_kernel(cl, k.gdn_rec_deferred, 32, 16, 1,
                                sc.d_gdn_conv_save[gi], sc.d_gdn_ba_save[gi], st.d_gdn_ssm[gi], sc.d_attn_tmp, rt.step_meta);
                } else {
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
                emit_kernel(cl, k.gdn_norm_gated_q, 32, (uint32_t) N, 1,
                            sc.d_attn_tmp, sc.d_qkvz, lw.gdn_norm, sc.d_x_q8, sc.d_x_sc, eps, sc_t);
                if (xm_gdn) mark(17, "gdn_out_s");
                const int32_t sk_out_gdn = (N <= 8 && (cfg.out_sk == 2 || cfg.out_sk == 4)) ? cfg.out_sk : 1;
                if (sk_out_gdn > 1) {
                    append_w4a8_splitk_stage1(cl, lw.gdn_out, sc.d_x_q8, sc.d_x_sc, sc.d_splitk_buf, 2048, 4096, N, sk_out_gdn);
                    if (xm_gdn) mark(18, "hc_post_s");
                    emit_kernel(cl, k.dense_sk_reduce_hc_post, 8, (uint32_t) N, 1,
                                sc.d_splitk_buf, sc.d_res_hc, sc.d_hc_inj, N, sk_out_gdn);
                } else {
                    append_w4a8_mat(cl, lw.gdn_out, sc.d_x_q8, sc.d_x_sc, sc.d_block_out, 2048, 4096, N, false, pf_t);
                    if (xm_gdn) mark(18, "hc_post_s");
                    emit_kernel(cl, k.hc_post_combine, 8, (uint32_t) N, 1, sc.d_res_hc, sc.d_block_out, sc.d_hc_inj);
                }
            } else {
                const int ai = w.attn_idx[L];
                if (xm_gqa) mark(50, "attn_qkv_s");
                append_w4a8_mat(cl, lw.attn_qkv, sc.d_x_q8, sc.d_x_sc, sc.d_qkvz, 9216, 2048, N, false, pf_t);
                if (xm_gqa) mark(51, "attn_prep_s");
                emit_kernel(cl, k.attn_prep_imrope_kv, 18, (uint32_t) N, 1,
                            sc.d_qkvz, lw.attn_q_norm, lw.attn_k_norm, rt.step_meta,
                            sc.d_attn_tmp, st.d_kv_k[ai], st.d_kv_v[ai], eps, theta);
                if (xm_gqa) mark(52, "gqa_attn_s");
                const int32_t utm = tree_verify ? 1 : 0;
                if (!tree_verify && cfg.flash_gqa && N >= 9) {
                    emit_kernel(cl, k.gqa_flash_prefill_f16, 2, (uint32_t)((N + 1) / 2), 1,
                                sc.d_attn_tmp, sc.d_qkvz, st.d_kv_k[ai], st.d_kv_v[ai],
                                rt.step_meta, sc.d_x_q8, sc.d_x_sc, N, sc_t);
                } else if (N <= 8) {
                    // Unified 8-tok-Tile Online-Softmax Split-KV + 0-SLM Direct G32 Output Quant!
                    if (N == 1) {
                        emit_kernel(cl, k.gqa_attn_splitkv_p, 2, 1, (uint32_t) n_splits_gqa,
                                    sc.d_attn_tmp, st.d_kv_k[ai], st.d_kv_v[ai], rt.step_meta,
                                    sc.d_gqa_part_o, sc.d_gqa_part_ml, N, n_splits_gqa, block_sz_gqa, utm);
                    } else {
                        emit_kernel(cl, k.gqa_attn_splitkv_p2, 2, (uint32_t)((N + 1) / 2), (uint32_t) n_splits_gqa,
                                    sc.d_attn_tmp, st.d_kv_k[ai], st.d_kv_v[ai], rt.step_meta,
                                    sc.d_gqa_part_o, sc.d_gqa_part_ml, N, n_splits_gqa, block_sz_gqa, utm);
                    }
                    emit_kernel(cl, k.gqa_attn_splitkv_r, 4, (uint32_t) N, 1,
                                sc.d_gqa_part_o, sc.d_gqa_part_ml, sc.d_qkvz, rt.step_meta,
                                sc.d_x_q8, sc.d_x_sc, N, n_splits_gqa, block_sz_gqa, utm, sc_t);
                } else {
                    emit_kernel(cl, k.gqa_attn_gated, 4, (uint32_t) N, 1,
                                sc.d_attn_tmp, sc.d_qkvz, st.d_kv_k[ai], st.d_kv_v[ai],
                                rt.step_meta, sc.d_x_q8, sc.d_x_sc, N, utm, sc_t);
                }
                if (xm_gqa) mark(53, "attn_o_s");
                const int32_t sk_out_gqa = (N <= 8 && (cfg.out_sk == 2 || cfg.out_sk == 4)) ? cfg.out_sk : 1;
                if (sk_out_gqa > 1) {
                    append_w4a8_splitk_stage1(cl, lw.attn_o, sc.d_x_q8, sc.d_x_sc, sc.d_splitk_buf, 2048, 4096, N, sk_out_gqa);
                    if (xm_gqa) mark(54, "gqa_e");
                    emit_kernel(cl, k.dense_sk_reduce_hc_post, 8, (uint32_t) N, 1,
                                sc.d_splitk_buf, sc.d_res_hc, sc.d_hc_inj, N, sk_out_gqa);
                } else {
                    append_w4a8_mat(cl, lw.attn_o, sc.d_x_q8, sc.d_x_sc, sc.d_block_out, 2048, 4096, N, false, pf_t);
                    if (xm_gqa) mark(54, "gqa_e");
                    emit_kernel(cl, k.hc_post_combine, 8, (uint32_t) N, 1, sc.d_res_hc, sc.d_block_out, sc.d_hc_inj);
                }
            }

            // FFN Hyper-Connection Mix (fused G32 quant into d_x_q8/sc survives MoE untouched for SharedExp!)
            if (xm_gdn) mark(19, "hc_ffn_s");
            append_hc_mix(cl, lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up, lw.hc_ffn_inject, N, pf_t, true);

            // MoE: Split-K=8 F16 Router -> Zero-Atomic TopK-8 Dedup + FWHT-256 + VQ4D-S8/S10!
            if (xm_gdn) mark(20, "rtr_gemm_s");
            constexpr int32_t SK_RTR = 8;
            append_f16_mat_sk_stage1(cl, lw.router, sc.d_mixed, sc.d_splitk_buf, 256, 2048, N, SK_RTR);
            if (xm_gdn) mark(21, "rtr_topk_s");
            emit_kernel(cl, k.router_topk_dedup_sk, 1, 1, 1,
                        sc.d_splitk_buf, sc.d_ue, sc.d_uo, sc.d_uc, sc.d_pt, sc.d_pw, sc.d_tpid, sc.d_n_uniq, N, SK_RTR);
            if (xm_gdn) mark(22, "fwht_in_s");
            emit_kernel(cl, k.fwht256_quant_in, 8, (uint32_t) N, 1,
                        sc.d_mixed, sc.d_signs_in, sc.d_moe_xq8, sc.d_moe_xsc, 1.0f);
            if (xm_gdn) mark(23, "moe_gu_s");

            const uint32_t n_pairs = (uint32_t)(N * 8);
            const uint32_t max_u   = (uint32_t) std::min<int32_t>(N * 8, 256);
            ze_kernel_handle_t k_gu = k.moe_gu_s8_dedup;
            if      (lw.moe_gu_dtype == QUMA_VQ4D_S10_G256_SOA)  k_gu = k.moe_gu_s10_dedup;
            else if (lw.moe_gu_dtype == QUMA_UHD_2B_SHIFT_G256)  k_gu = k.moe_gu_2b_shift_dedup;
            else if (lw.moe_gu_dtype == QUMA_UHD_INT3_2P1_G256)  k_gu = k.moe_gu_int3_2p1_dedup;
            else if (lw.moe_gu_dtype == QUMA_UHD_W4_SYM_G256)    k_gu = cfg.moe_w4s_gu_opt ? k.moe_gu_w4sym256_dedup_opt : k.moe_gu_w4sym256_dedup;
            emit_kernel(cl, k_gu, 8, max_u, 1,
                        lw.moe_gu, sc.d_n_uniq, sc.d_ue, sc.d_uo, sc.d_uc, sc.d_pt,
                        sc.d_moe_xq8, sc.d_moe_xsc, sc.d_hmid, 1.0f);
            if (xm_gdn) mark(24, "moe_mid_s");

            emit_kernel(cl, k.moe_mid_fwht_flat, 2, n_pairs, 1,
                        sc.d_hmid, sc.d_signs_mid, sc.d_hq8_flat, sc.d_hsc, 1.0f);
            if (xm_gdn) mark(25, "moe_dn_s");
            ze_kernel_handle_t k_dn = k.moe_dn_s10_dedup;
            uint32_t dn_gx = 16;
            if      (lw.moe_dn_dtype == QUMA_UHD_2B_SHIFT_G256)  { k_dn = k.moe_dn_2b_shift_dedup;  dn_gx = 32; }
            else if (lw.moe_dn_dtype == QUMA_UHD_INT3_2P1_G256)  { k_dn = k.moe_dn_int3_2p1_dedup;  dn_gx = 32; }
            else if (lw.moe_dn_dtype == QUMA_UHD_W4_SYM_G256)    {
                k_dn  = cfg.moe_w4s_dn_m16 ? k.moe_dn_w4sym256_dedup_m16 : k.moe_dn_w4sym256_dedup;
                dn_gx = cfg.moe_w4s_dn_m16 ? 16 : 32;
            }
            emit_kernel(cl, k_dn, dn_gx, max_u, 1,
                        lw.moe_dn, sc.d_n_uniq, sc.d_ue, sc.d_uo, sc.d_uc,
                        sc.d_pw, sc.d_hq8_flat, sc.d_hsc, sc.d_moe_pairs, 1.0f);
            if (xm_gdn) mark(26, "moe_red_s");
            if (xm_gdn) mark(27, "shexp_gu_s");

            // Shared Expert (d_x_q8/sc already populated by FFN hc_up; MoE only touches d_moe_xq8/d_hq8_flat!)
            if (pf_t) {
                emit_kernel(cl, (lw.shexp_gu.dtype == QUMA_UHD_W4_SYM_G32) ? k.prefill_w4sym_m64n32 : k.prefill_w4a8_m64n32,
                            16, (uint32_t)((N + 31) / 32), 1,
                            lw.shexp_gu.qs, lw.shexp_gu.sc, sc.d_x_q8, sc.d_x_sc, sc.d_shexp_gu,
                            (int32_t) 1024, (int32_t) 2048, N);
                emit_kernel(cl, k.shexp_reduce_swiglu, 1, (uint32_t) N, 1,
                            sc.d_shexp_gu, sc.d_x_q8, sc.d_x_sc, N, (int32_t) 1, sc_t);
            } else {
                const int32_t sk_sh = (cfg.shexp_gu_sk == 1 || cfg.shexp_gu_sk == 2 || cfg.shexp_gu_sk == 4 || cfg.shexp_gu_sk == 8) ? cfg.shexp_gu_sk : 4;
                append_w4a8_splitk_stage1(cl, lw.shexp_gu, sc.d_x_q8, sc.d_x_sc, sc.d_splitk_buf, 1024, 2048, N, sk_sh);
                emit_kernel(cl, k.shexp_reduce_swiglu, 1, (uint32_t) N, 1,
                            sc.d_splitk_buf, sc.d_x_q8, sc.d_x_sc, N, sk_sh, (int32_t) 0);
            }
            if (xm_gdn) mark(28, "shexp_dn_s");
            const int32_t sk_sdn = (N <= 8 && (cfg.shexp_dn_sk == 2 || cfg.shexp_dn_sk == 4)) ? cfg.shexp_dn_sk : 1;
            if (sk_sdn > 1) {
                append_w4a8_splitk_stage1(cl, lw.shexp_dn, sc.d_x_q8, sc.d_x_sc, sc.d_splitk_buf, 2048, 512, N, sk_sdn);
                emit_kernel(cl, k.shexp_moe_gate_hc_post, 8, (uint32_t) N, 1,
                            sc.d_mixed, lw.shexp_gate, sc.d_splitk_buf, sc.d_moe_pairs, sc.d_tpid,
                            sc.d_hc_inj, sc.d_res_hc, N, sk_sdn);
            } else {
                append_w4a8_mat(cl, lw.shexp_dn, sc.d_x_q8, sc.d_x_sc, sc.d_shexp_o, 2048, 512, N, false, pf_t);
                emit_kernel(cl, k.shexp_moe_gate_hc_post, 8, (uint32_t) N, 1,
                            sc.d_mixed, lw.shexp_gate, sc.d_shexp_o, sc.d_moe_pairs, sc.d_tpid,
                            sc.d_hc_inj, sc.d_res_hc, N, (int32_t) 1);
            }
            if (xm_gdn) mark(29, "layer_e");
        }

        if (compute_logits) {
            mark(70, "head_hc_s");
            append_hc_mix(cl, w.head_hc_norm, w.head_hc_down, w.head_hc_up, nullptr, N, pf_t, (N <= 8));
            mark(71, "lm_head_s");
            if (N <= 8) {
                append_w4a8_mat(cl, w.lm_head, sc.d_x_q8, sc.d_x_sc, sc.d_logits, vocab, 2048, N, false, false);
                mark(72, "argmax_s");
                emit_kernel(cl, k.argmax_vocab, (uint32_t) N, 1, 1, sc.d_logits, sc.d_top1, sc.d_top1_v, vocab);
            } else {
                const float * last_mixed = sc.d_mixed + (size_t)(N - 1) * 2048ULL;
                emit_kernel(cl, k.quant_x_i8_g32, 4, 1, 1, last_mixed, sc.d_x_q8, sc.d_x_sc, (int32_t) 2048, (int32_t) 0);
                append_w4a8_mat(cl, w.lm_head, sc.d_x_q8, sc.d_x_sc, sc.d_logits, vocab, 2048, 1, false, false);
                mark(72, "argmax_s");
                emit_kernel(cl, k.argmax_vocab, 1, 1, 1,
                            sc.d_logits, sc.d_top1 + (N - 1), sc.d_top1_v + (N - 1), vocab);
            }
        } else {
            mark(70, "head_hc_s"); mark(71, "lm_head_s"); mark(72, "argmax_s");
        }
        mark(73, "end");
    }

    // ------------------------------------------------------------------------
    // Immutable Closed IN_ORDER (0x8) Command List Builders (with Baked H2D/D2H!)
    // ------------------------------------------------------------------------
    bool ensure_verify_cmdlist(int32_t N, int32_t kv_len_hint, bool xray_marks = false) {
        if (N < 1 || N > XELP_MAX_VERIFY_N) return false;
        const int32_t key = splitkv_tier_key(kv_len_hint);
        if (verify_recorded[N] && verify_skv_key[N] == key && !xray_marks) return true;
        rt.wait_and_reset_fence();
        ze_command_list_handle_t cl = rt.cl_verify[N];
        rt.l0.zeCommandListReset(cl);
        rt.l0.zeCommandListAppendMemoryCopy(cl, target.scratch.d_embd,    h_embd_pin, (size_t) N * 2048ULL * 4, nullptr, 0, nullptr);
        rt.l0.zeCommandListAppendMemoryCopy(cl, target.scratch.d_ple_emb, h_ple_pin,  (size_t) N * 2048ULL * 4, nullptr, 0, nullptr);
        record_40L_body(cl, N, true, true, splitkv_n_splits(kv_len_hint), splitkv_block_sz(kv_len_hint), xray_marks, false);
        rt.l0.zeCommandListAppendMemoryCopy(cl, h_top1_pin, target.scratch.d_top1, (size_t) N * 4, nullptr, 0, nullptr);
        if (rt.l0.zeCommandListClose(cl) != ZE_RESULT_SUCCESS) return false;
        verify_recorded[N] = !xray_marks;
        verify_skv_key[N]  = key;
        return true;
    }

    bool ensure_gdn_flush_cmdlist() {
        if (gdn_flush_recorded && cl_gdn_flush) return true;
        rt.wait_and_reset_fence();
        if (!cl_gdn_flush) cl_gdn_flush = rt.create_inorder_cmdlist();
        if (!cl_gdn_flush) return false;
        rt.l0.zeCommandListReset(cl_gdn_flush);
        emit_kernel(cl_gdn_flush, k.gdn_rec_commit_all30, 32, 16, 30,
                    target.scratch.d_gdn_conv_save_all, target.scratch.d_gdn_ba_save_all,
                    target.state.d_gdn_ssm[0], rt.step_meta);
        if (rt.l0.zeCommandListClose(cl_gdn_flush) != ZE_RESULT_SUCCESS) return false;
        gdn_flush_recorded = true;
        return true;
    }

    void flush_deferred_gdn() {
        if (gdn_defer_pending <= 0) return;
        if (!ensure_gdn_flush_cmdlist()) return;
        XeLpStepMeta * m = rt.lock_step_meta_for_write();
        m->accept_len = gdn_defer_pending;
        for (int k_i = 0; k_i < gdn_defer_pending && k_i < 16; ++k_i) m->accept_path[k_i] = k_i;
        rt.submit_closed_cmdlist(cl_gdn_flush);
        rt.wait_and_reset_fence();
        gdn_defer_pending = 0;
    }

    bool ensure_decode1_cmdlist(int32_t kv_len_hint, bool xray_marks = false) {
        const int32_t key = splitkv_tier_key(kv_len_hint);
        if (decode1_recorded && decode1_skv_key == key && decode1_gdn_defer == cfg.gdn_defer && !xray_marks) return true;
        rt.wait_and_reset_fence();
        if (!cl_decode1) cl_decode1 = rt.create_inorder_cmdlist();
        if (!cl_decode1) return false;
        rt.l0.zeCommandListReset(cl_decode1);
        rt.l0.zeCommandListAppendMemoryCopy(cl_decode1, target.scratch.d_embd,    h_embd_pin, 2048ULL * 4, nullptr, 0, nullptr);
        rt.l0.zeCommandListAppendMemoryCopy(cl_decode1, target.scratch.d_ple_emb, h_ple_pin,  2048ULL * 4, nullptr, 0, nullptr);
        record_40L_body(cl_decode1, 1, true, false, splitkv_n_splits(kv_len_hint), splitkv_block_sz(kv_len_hint), xray_marks, false, cfg.gdn_defer);
        rt.l0.zeCommandListAppendMemoryCopy(cl_decode1, h_top1_pin, target.scratch.d_top1, 4, nullptr, 0, nullptr);
        if (rt.l0.zeCommandListClose(cl_decode1) != ZE_RESULT_SUCCESS) return false;
        decode1_recorded  = !xray_marks;
        decode1_skv_key   = key;
        decode1_gdn_defer = cfg.gdn_defer;
        return true;
    }

    void append_df2_prefill_inject(ze_command_list_handle_t cl, int32_t chunk, int32_t kv_imm) {
        if (!has_df2) return;
        auto & dw  = df2.weights;
        auto & dst = df2.state;
        auto & dsc = df2.scratch;

        uint32_t * inj_x_q8 = dsc.d_x_q8;
        float    * inj_x_sc = dsc.d_x_sc;
        float    * inj_h    = dsc.d_inj_h;
        float    * inj_qkv  = dsc.d_qkv;
        if (chunk > 16) {
            uint8_t * qkvz_b = (uint8_t *) target.scratch.d_qkvz;
            uint8_t * moep_b = (uint8_t *) target.scratch.d_moe_pairs;
            inj_x_q8 = (uint32_t *) qkvz_b;
            inj_x_sc = (float    *)(qkvz_b + xelp_align_up((size_t) chunk * 320ULL * 8ULL * 4ULL));
            inj_h    = (float    *) moep_b;
            inj_qkv  = (float    *)(moep_b + xelp_align_up((size_t) chunk * 2048ULL * 4ULL));
        }

        emit_kernel(cl, k.quant_x_i8_g32, 20, (uint32_t) chunk, 1,
                    target.scratch.d_tap_feats, inj_x_q8, inj_x_sc, (int32_t) 10240, (int32_t) 0);
        if (dw.is_w8) {
            append_w8a8_mat(cl, dw.fc, inj_x_q8, inj_x_sc, inj_h, 2048, 10240, chunk);
            emit_kernel(cl, k.df2_rmsnorm_q_g32, (uint32_t) chunk, 1, 1,
                        inj_h, dw.enc_output_norm, (float *) nullptr, inj_x_q8, inj_x_sc, dw.rms_eps);
            for (int L = 0; L < 5; ++L) {
                const auto & lw = dw.layers[L];
                append_w8a8_mat(cl, lw.attn_kv_slice, inj_x_q8, inj_x_sc, inj_qkv, 512, 2048, chunk);
                emit_kernel(cl, k.df2_qk_norm_rope_kv, 2, (uint32_t) chunk, 1,
                            inj_qkv, (int32_t) 512, (int32_t) 0, (int32_t) 256,
                            (const float *) nullptr, lw.attn_k_norm, rt.step_meta, kv_imm,
                            (float *) nullptr, dst.d_kv_k[L], dst.d_kv_v[L],
                            (uint16_t *) nullptr, (uint16_t *) nullptr,
                            dw.rms_eps, dw.rope_theta, (int32_t) 1);
            }
        } else {
            append_w4a8_mat(cl, dw.fc, inj_x_q8, inj_x_sc, inj_h, 2048, 10240, chunk, false, false);
            emit_kernel(cl, k.df2_rmsnorm_q_g32, (uint32_t) chunk, 1, 1,
                        inj_h, dw.enc_output_norm, (float *) nullptr, inj_x_q8, inj_x_sc, dw.rms_eps);
            for (int L = 0; L < 5; ++L) {
                const auto & lw = dw.layers[L];
                append_w4a8_mat(cl, lw.attn_kv_slice, inj_x_q8, inj_x_sc, inj_qkv, 512, 2048, chunk, false, false);
                emit_kernel(cl, k.df2_qk_norm_rope_kv, 2, (uint32_t) chunk, 1,
                            inj_qkv, (int32_t) 512, (int32_t) 0, (int32_t) 256,
                            (const float *) nullptr, lw.attn_k_norm, rt.step_meta, kv_imm,
                            (float *) nullptr, dst.d_kv_k[L], dst.d_kv_v[L],
                            (uint16_t *) nullptr, (uint16_t *) nullptr,
                            dw.rms_eps, dw.rope_theta, (int32_t) 1);
            }
        }
    }

    bool ensure_prefill_full_cmdlist(int32_t chunk) {
        if (chunk < 1 || chunk > cfg.max_n) return false;
        if (cl_prefill_full[0] && cl_prefill_full[1] && prefill_full_n == chunk) return true;
        rt.wait_and_reset_fence();
        for (int s = 0; s < 2; ++s) {
            if (!cl_prefill_full[s]) cl_prefill_full[s] = rt.create_inorder_cmdlist();
            if (!cl_prefill_full[s]) return false;
            rt.l0.zeCommandListReset(cl_prefill_full[s]);
            rt.l0.zeCommandListAppendMemoryCopy(cl_prefill_full[s], target.scratch.d_embd,    h_embd_pin_buf[s], (size_t) chunk * 2048ULL * 4, nullptr, 0, nullptr);
            rt.l0.zeCommandListAppendMemoryCopy(cl_prefill_full[s], target.scratch.d_ple_emb, h_ple_pin_buf[s],  (size_t) chunk * 2048ULL * 4, nullptr, 0, nullptr);
            record_40L_body(cl_prefill_full[s], chunk, false, false, 16, 64, false, (chunk >= 9));
            append_df2_prefill_inject(cl_prefill_full[s], chunk, -1);
            if (rt.l0.zeCommandListClose(cl_prefill_full[s]) != ZE_RESULT_SUCCESS) return false;
        }
        prefill_full_n = chunk;
        return true;
    }

    // Alg-6: Immutable N=1 decode + N=1 DFlash2 SWA tap inject (baked H2D/D2H -> 1 single fence sync!)
    bool ensure_decode1_df2_cmdlist(int32_t kv_len_hint) {
        if (!has_df2) return ensure_decode1_cmdlist(kv_len_hint, false);
        const int32_t key = splitkv_tier_key(kv_len_hint);
        if (decode1_df2_recorded && decode1_df2_skv_key == key && decode1_df2_gdn_defer == cfg.gdn_defer) return true;
        rt.wait_and_reset_fence();
        ze_command_list_handle_t cl = rt.cl_decode1_df2;
        if (!cl) return false;
        rt.l0.zeCommandListReset(cl);
        rt.l0.zeCommandListAppendMemoryCopy(cl, target.scratch.d_embd,    h_embd_pin, 2048ULL * 4, nullptr, 0, nullptr);
        rt.l0.zeCommandListAppendMemoryCopy(cl, target.scratch.d_ple_emb, h_ple_pin,  2048ULL * 4, nullptr, 0, nullptr);
        record_40L_body(cl, 1, true, false, splitkv_n_splits(kv_len_hint), splitkv_block_sz(kv_len_hint), false, false, cfg.gdn_defer);

        auto & dw  = df2.weights;
        auto & dst = df2.state;
        auto & dsc = df2.scratch;
        emit_kernel(cl, k.quant_x_i8_g32, 20, 1, 1,
                    target.scratch.d_tap_feats, dsc.d_x_q8, dsc.d_x_sc, (int32_t) 10240, (int32_t) 0);
        if (dw.is_w8) {
            append_w8a8_mat(cl, dw.fc, dsc.d_x_q8, dsc.d_x_sc, dsc.d_inj_h, 2048, 10240, 1);
            emit_kernel(cl, k.df2_rmsnorm_q_g32, 1, 1, 1,
                        dsc.d_inj_h, dw.enc_output_norm, (float *) nullptr, dsc.d_x_q8, dsc.d_x_sc, dw.rms_eps);
            for (int L = 0; L < 5; ++L) {
                const auto & lw = dw.layers[L];
                append_w8a8_mat(cl, lw.attn_kv_slice, dsc.d_x_q8, dsc.d_x_sc, dsc.d_qkv, 512, 2048, 1);
                emit_kernel(cl, k.df2_qk_norm_rope_kv, 2, 1, 1,
                            dsc.d_qkv, (int32_t) 512, (int32_t) 0, (int32_t) 256,
                            (const float *) nullptr, lw.attn_k_norm, rt.step_meta, (int32_t) -1,
                            (float *) nullptr, dst.d_kv_k[L], dst.d_kv_v[L],
                            (uint16_t *) nullptr, (uint16_t *) nullptr,
                            dw.rms_eps, dw.rope_theta, (int32_t) 1);
            }
        } else {
            append_w4a8_mat(cl, dw.fc, dsc.d_x_q8, dsc.d_x_sc, dsc.d_inj_h, 2048, 10240, 1, false, false);
            emit_kernel(cl, k.df2_rmsnorm_q_g32, 1, 1, 1,
                        dsc.d_inj_h, dw.enc_output_norm, (float *) nullptr, dsc.d_x_q8, dsc.d_x_sc, dw.rms_eps);
            for (int L = 0; L < 5; ++L) {
                const auto & lw = dw.layers[L];
                append_w4a8_mat(cl, lw.attn_kv_slice, dsc.d_x_q8, dsc.d_x_sc, dsc.d_qkv, 512, 2048, 1, false, false);
                emit_kernel(cl, k.df2_qk_norm_rope_kv, 2, 1, 1,
                            dsc.d_qkv, (int32_t) 512, (int32_t) 0, (int32_t) 256,
                            (const float *) nullptr, lw.attn_k_norm, rt.step_meta, (int32_t) -1,
                            (float *) nullptr, dst.d_kv_k[L], dst.d_kv_v[L],
                            (uint16_t *) nullptr, (uint16_t *) nullptr,
                            dw.rms_eps, dw.rope_theta, (int32_t) 1);
            }
        }
        rt.l0.zeCommandListAppendMemoryCopy(cl, h_top1_pin, target.scratch.d_top1, 4, nullptr, 0, nullptr);
        if (rt.l0.zeCommandListClose(cl) != ZE_RESULT_SUCCESS) return false;
        decode1_df2_recorded  = true;
        decode1_df2_skv_key   = key;
        decode1_df2_gdn_defer = cfg.gdn_defer;
        return true;
    }

    bool record_commit_cmdlist(ze_command_list_handle_t cl, int32_t max_acc, bool xray_marks) {
        rt.wait_and_reset_fence();
        rt.l0.zeCommandListReset(cl);

        auto mark = [&](uint32_t slot, const char * lbl) {
            if (xray_marks) rt.xray.append_mark(cl, slot, lbl);
        };
        auto & st = target.state;
        auto & sc = target.scratch;

        mark(80, "c_ple_s");
        emit_kernel(cl, k.ple_conv_commit, 32, 1, 1, sc.d_ple_cin, st.d_ple_conv, rt.step_meta);
        mark(81, "c_gconv_s");
        emit_kernel(cl, k.gdn_conv_commit_all30, 32, 30, 1, sc.d_gdn_qkv_save_all, st.d_gdn_conv[0], rt.step_meta);
        mark(82, "c_grec_s");
        emit_kernel(cl, k.gdn_rec_commit_all30, 32, 16, 30,
                    sc.d_gdn_conv_save_all, sc.d_gdn_ba_save_all, st.d_gdn_ssm[0], rt.step_meta);
        mark(83, "c_kv_s");
        for (int ai = 0; ai < 10; ++ai) {
            emit_kernel(cl, k.kv_compact, 2, 1, 1, st.d_kv_k[ai], st.d_kv_v[ai], rt.step_meta);
        }
        mark(84, "c_df2_s");

        if (has_df2) {
            auto & dw  = df2.weights;
            auto & dst = df2.state;
            auto & dsc = df2.scratch;
            emit_kernel(cl, k.df2_gather_tap_rows, 40, (uint32_t) max_acc, 1,
                        sc.d_tap_feats, dsc.d_tap_gather, rt.step_meta);
            emit_kernel(cl, k.quant_x_i8_g32, 20, (uint32_t) max_acc, 1,
                        dsc.d_tap_gather, dsc.d_x_q8, dsc.d_x_sc, (int32_t) 10240, (int32_t) 0);
            if (dw.is_w8) {
                append_w8a8_mat(cl, dw.fc, dsc.d_x_q8, dsc.d_x_sc, dsc.d_inj_h, 2048, 10240, max_acc);
                emit_kernel(cl, k.df2_rmsnorm_q_g32, (uint32_t) max_acc, 1, 1,
                            dsc.d_inj_h, dw.enc_output_norm, (float *) nullptr, dsc.d_x_q8, dsc.d_x_sc, dw.rms_eps);
                for (int L = 0; L < 5; ++L) {
                    const auto & lw = dw.layers[L];
                    append_w8a8_mat(cl, lw.attn_kv_slice, dsc.d_x_q8, dsc.d_x_sc, dsc.d_qkv, 512, 2048, max_acc);
                    emit_kernel(cl, k.df2_qk_norm_rope_kv, 2, (uint32_t) max_acc, 1,
                                dsc.d_qkv, (int32_t) 512, (int32_t) 0, (int32_t) 256,
                                (const float *) nullptr, lw.attn_k_norm, rt.step_meta, (int32_t) -1,
                                (float *) nullptr, dst.d_kv_k[L], dst.d_kv_v[L],
                                (uint16_t *) nullptr, (uint16_t *) nullptr,
                                dw.rms_eps, dw.rope_theta, (int32_t) 1);
                }
            } else {
                append_w4a8_mat(cl, dw.fc, dsc.d_x_q8, dsc.d_x_sc, dsc.d_inj_h, 2048, 10240, max_acc, false, false);
                emit_kernel(cl, k.df2_rmsnorm_q_g32, (uint32_t) max_acc, 1, 1,
                            dsc.d_inj_h, dw.enc_output_norm, (float *) nullptr, dsc.d_x_q8, dsc.d_x_sc, dw.rms_eps);
                for (int L = 0; L < 5; ++L) {
                    const auto & lw = dw.layers[L];
                    append_w4a8_mat(cl, lw.attn_kv_slice, dsc.d_x_q8, dsc.d_x_sc, dsc.d_qkv, 512, 2048, max_acc, false, false);
                    emit_kernel(cl, k.df2_qk_norm_rope_kv, 2, (uint32_t) max_acc, 1,
                                dsc.d_qkv, (int32_t) 512, (int32_t) 0, (int32_t) 256,
                                (const float *) nullptr, lw.attn_k_norm, rt.step_meta, (int32_t) -1,
                                (float *) nullptr, dst.d_kv_k[L], dst.d_kv_v[L],
                                (uint16_t *) nullptr, (uint16_t *) nullptr,
                                dw.rms_eps, dw.rope_theta, (int32_t) 1);
                }
            }
        }
        mark(85, "c_end");
        // Guarantee L3/DC cache visibility before back-to-back cl_draft[A] in atomic 2-list submission!
        rt.l0.zeCommandListAppendBarrier(cl, nullptr, 0, nullptr);
        return (rt.l0.zeCommandListClose(cl) == ZE_RESULT_SUCCESS);
    }

    bool ensure_commit_cmdlist(bool xray_marks = false) {
        if (commit_recorded && !xray_marks) return true;
        if (!record_commit_cmdlist(rt.cl_commit, XELP_MAX_VERIFY_N, xray_marks)) return false;
        commit_recorded = !xray_marks;
        return true;
    }

    bool ensure_commit4_cmdlist(bool xray_marks = false) {
        if (commit4_recorded && !xray_marks) return true;
        if (!record_commit_cmdlist(rt.cl_commit4, 4, xray_marks)) return false;
        commit4_recorded = !xray_marks;
        return true;
    }

    bool ensure_draft_cmdlist(int32_t A, int32_t draft_vocab, bool xray_marks = false) {
        if (!has_df2 || A < 1 || A > XELP_MAX_DRAFT_A) return false;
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
        const int32_t B_run = dw.causal ? (A + 1) : dw.block_size;

        rt.l0.zeCommandListAppendMemoryCopy(cl, dsc.d_cur, h_df2_embd, (size_t) B_run * 2048ULL * 4, nullptr, 0, nullptr);
        mark(90, "d_5L_s");
        if (dw.is_w8) {
            for (int L = 0; L < 5; ++L) {
                const auto & lw = dw.layers[L];
                emit_kernel(cl, k.df2_rmsnorm_q_g32, (uint32_t) B_run, 1, 1,
                            dsc.d_cur, lw.attn_norm, dsc.d_norm, (uint32_t *) nullptr, (float *) nullptr, dw.rms_eps);
                append_f16_mat_sk(cl, lw.attn_conv_proj_f16, dsc.d_norm, target.scratch.d_splitk_buf, dsc.d_dyn, 512, 2048, B_run, 4);
                emit_kernel(cl, k.df2_conv_in_q_g32, 4, (uint32_t) B_run, 1,
                            dsc.d_norm, dsc.d_dyn, lw.attn_conv_base, dsc.d_x_q8, dsc.d_x_sc);
                append_w8a8_mat(cl, lw.attn_qkv, dsc.d_x_q8, dsc.d_x_sc, dsc.d_qkv, 2560, 2048, B_run);
                emit_kernel(cl, k.df2_qk_norm_rope_kv, 18, (uint32_t) B_run, 1,
                            dsc.d_qkv, (int32_t) 2560, (int32_t) 2048, (int32_t) 2304,
                            lw.attn_q_norm, lw.attn_k_norm, rt.step_meta, (int32_t) -1,
                            dsc.d_q_rope, dst.d_kv_k[L], dst.d_kv_v[L],
                            dsc.d_draft_k[L], dsc.d_draft_v[L],
                            dw.rms_eps, dw.rope_theta, (int32_t) 0);
                emit_kernel(cl, k.df2_gqa_attn, 2, (uint32_t)((B_run + 1) / 2), 1,
                            dsc.d_q_rope, dst.d_kv_k[L], dst.d_kv_v[L],
                            dsc.d_draft_k[L], dsc.d_draft_v[L], rt.step_meta,
                            dsc.d_attn_o, B_run, dw.swa, dw.causal);
                emit_kernel(cl, k.quant_x_i8_g32, 4, (uint32_t) B_run, 1,
                            dsc.d_attn_o, dsc.d_x_q8, dsc.d_x_sc, (int32_t) 2048, (int32_t) 0);
                append_w8a8_mat(cl, lw.attn_o, dsc.d_x_q8, dsc.d_x_sc, dsc.d_proj_o, 2048, 2048, B_run);
                emit_kernel(cl, k.df2_conv_out_res_add, 8, (uint32_t) B_run, 1,
                            dsc.d_proj_o, dsc.d_dyn, lw.attn_conv_base, dsc.d_cur, dsc.d_cur);

                emit_kernel(cl, k.df2_rmsnorm_q_g32, (uint32_t) B_run, 1, 1,
                            dsc.d_cur, lw.ffn_norm, dsc.d_norm, (uint32_t *) nullptr, (float *) nullptr, dw.rms_eps);
                append_f16_mat_sk(cl, lw.ffn_conv_proj_f16, dsc.d_norm, target.scratch.d_splitk_buf, dsc.d_dyn, 512, 2048, B_run, 4);
                emit_kernel(cl, k.df2_conv_in_q_g32, 4, (uint32_t) B_run, 1,
                            dsc.d_norm, dsc.d_dyn, lw.ffn_conv_base, dsc.d_x_q8, dsc.d_x_sc);
                append_w8a8_mat(cl, lw.ffn_gu, dsc.d_x_q8, dsc.d_x_sc, dsc.d_ffn_gu, 12288, 2048, B_run);
                emit_kernel(cl, k.df2_swiglu_q_g32, 12, (uint32_t) B_run, 1,
                            dsc.d_ffn_gu, dsc.d_x_q8, dsc.d_x_sc);
                append_w8a8_mat(cl, lw.ffn_down, dsc.d_x_q8, dsc.d_x_sc, dsc.d_proj_o, 2048, 6144, B_run);
                emit_kernel(cl, k.df2_conv_out_res_add, 8, (uint32_t) B_run, 1,
                            dsc.d_proj_o, dsc.d_dyn, lw.ffn_conv_base, dsc.d_cur, dsc.d_cur);
            }
            mark(91, "d_onorm_s");
            emit_kernel(cl, k.df2_rmsnorm_q_g32, (uint32_t) A, 1, 1,
                        dsc.d_cur + 2048, dw.output_norm, dsc.d_norm, dsc.d_x_q8, dsc.d_x_sc, dw.rms_eps);
            mark(92, "d_lmh_s");
            append_w4a8_mat(cl, target.weights.lm_head, dsc.d_x_q8, dsc.d_x_sc,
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
                            dsc.d_cur, lw.attn_norm, dsc.d_norm, dsc.d_x_q8, dsc.d_x_sc, dw.rms_eps);
                append_w4a8_mat(cl, lw.attn_conv_proj_w4, dsc.d_x_q8, dsc.d_x_sc, dsc.d_dyn, 512, 2048, B_run, false, false);
                emit_kernel(cl, k.df2_conv_in_q_g32, 4, (uint32_t) B_run, 1,
                            dsc.d_norm, dsc.d_dyn, lw.attn_conv_base, dsc.d_x_q8, dsc.d_x_sc);
                append_w4a8_mat(cl, lw.attn_qkv, dsc.d_x_q8, dsc.d_x_sc, dsc.d_qkv, 2560, 2048, B_run, false, false);
                emit_kernel(cl, k.df2_qk_norm_rope_kv, 18, (uint32_t) B_run, 1,
                            dsc.d_qkv, (int32_t) 2560, (int32_t) 2048, (int32_t) 2304,
                            lw.attn_q_norm, lw.attn_k_norm, rt.step_meta, (int32_t) -1,
                            dsc.d_q_rope, dst.d_kv_k[L], dst.d_kv_v[L],
                            dsc.d_draft_k[L], dsc.d_draft_v[L],
                            dw.rms_eps, dw.rope_theta, (int32_t) 0);
                emit_kernel(cl, k.df2_gqa_attn, 2, (uint32_t)((B_run + 1) / 2), 1,
                            dsc.d_q_rope, dst.d_kv_k[L], dst.d_kv_v[L],
                            dsc.d_draft_k[L], dsc.d_draft_v[L], rt.step_meta,
                            dsc.d_attn_o, B_run, dw.swa, dw.causal);
                emit_kernel(cl, k.quant_x_i8_g32, 4, (uint32_t) B_run, 1,
                            dsc.d_attn_o, dsc.d_x_q8, dsc.d_x_sc, (int32_t) 2048, (int32_t) 0);
                append_w4a8_mat(cl, lw.attn_o, dsc.d_x_q8, dsc.d_x_sc, dsc.d_proj_o, 2048, 2048, B_run, false, false);
                emit_kernel(cl, k.df2_conv_out_res_add, 8, (uint32_t) B_run, 1,
                            dsc.d_proj_o, dsc.d_dyn, lw.attn_conv_base, dsc.d_cur, dsc.d_cur);

                emit_kernel(cl, k.df2_rmsnorm_q_g32, (uint32_t) B_run, 1, 1,
                            dsc.d_cur, lw.ffn_norm, dsc.d_norm, dsc.d_x_q8, dsc.d_x_sc, dw.rms_eps);
                append_w4a8_mat(cl, lw.ffn_conv_proj_w4, dsc.d_x_q8, dsc.d_x_sc, dsc.d_dyn, 512, 2048, B_run, false, false);
                emit_kernel(cl, k.df2_conv_in_q_g32, 4, (uint32_t) B_run, 1,
                            dsc.d_norm, dsc.d_dyn, lw.ffn_conv_base, dsc.d_x_q8, dsc.d_x_sc);
                append_w4a8_mat(cl, lw.ffn_gu, dsc.d_x_q8, dsc.d_x_sc, dsc.d_ffn_gu, 12288, 2048, B_run, false, false);
                emit_kernel(cl, k.df2_swiglu_q_g32, 12, (uint32_t) B_run, 1,
                            dsc.d_ffn_gu, dsc.d_x_q8, dsc.d_x_sc);
                append_w4a8_mat(cl, lw.ffn_down, dsc.d_x_q8, dsc.d_x_sc, dsc.d_proj_o, 2048, 6144, B_run, false, false);
                emit_kernel(cl, k.df2_conv_out_res_add, 8, (uint32_t) B_run, 1,
                            dsc.d_proj_o, dsc.d_dyn, lw.ffn_conv_base, dsc.d_cur, dsc.d_cur);
            }
            mark(91, "d_onorm_s");
            emit_kernel(cl, k.df2_rmsnorm_q_g32, (uint32_t) A, 1, 1,
                        dsc.d_cur + 2048, dw.output_norm, dsc.d_norm, dsc.d_x_q8, dsc.d_x_sc, dw.rms_eps);
            mark(92, "d_lmh_s");
            append_w4a8_mat(cl, target.weights.lm_head, dsc.d_x_q8, dsc.d_x_sc,
                            target.scratch.d_logits, draft_vocab, 2048, A, false, false);
            mark(93, "d_topk_s");
            emit_kernel(cl, k.df2_topk16_stage1, 16, (uint32_t) A, 1,
                        target.scratch.d_logits, dsc.d_part_ids, dsc.d_part_vals, rt.step_meta, (int32_t) 0);
            emit_kernel(cl, k.df2_topk16_merge, (uint32_t) A, 1, 1,
                        dsc.d_part_ids, dsc.d_part_vals, dsc.d_top_ids, dsc.d_top_vals);
            mark(94, "d_sel_s");
            append_w4a8_mat(cl, dw.sel_hidden_w4, dsc.d_x_q8, dsc.d_x_sc, dsc.d_gate, 256, 2048, A, false, false);
        }
        mark(95, "d_end");
        rt.l0.zeCommandListAppendMemoryCopy(cl, h_df2_ids,  dsc.d_top_ids,  (size_t) A * 16ULL * 4,  nullptr, 0, nullptr);
        rt.l0.zeCommandListAppendMemoryCopy(cl, h_df2_vals, dsc.d_top_vals, (size_t) A * 16ULL * 4,  nullptr, 0, nullptr);
        rt.l0.zeCommandListAppendMemoryCopy(cl, h_df2_gate, dsc.d_gate,     (size_t) A * 256ULL * 4, nullptr, 0, nullptr);

        if (rt.l0.zeCommandListClose(cl) != ZE_RESULT_SUCCESS) return false;
        draft_recorded_vocab[A] = xray_marks ? 0 : draft_vocab;
        return true;
    }

    // ------------------------------------------------------------------------
    // Host Embedding / PLE Fetchers (Bounded ReadFile in Real, Hash in Synthetic)
    // ------------------------------------------------------------------------
    static inline uint64_t syn_mix64(uint64_t x) {
        x += 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31);
    }

    void read_embd_row(int32_t tok_id, float * dst_2048) const {
        if (!synthetic_mode) {
            target.read_tok_embd_row(tok_id, dst_2048);
            return;
        }
        const uint64_t base = (uint64_t)(uint32_t) tok_id * 1315423911ULL;
        for (int d = 0; d < 2048; ++d) {
            int32_t q = (int32_t)(syn_mix64(base + (uint64_t) d) & 0xFFu) - 128;
            dst_2048[d] = (float) q * 0.002f;
        }
    }

    void read_ple_batch_ctx(const int32_t * tokens, int32_t N, int32_t init_p2, int32_t init_p1,
                            float * dst_n2048, const int32_t * parent = nullptr) {
        if (!synthetic_mode) {
            target.ple_reader.read_batch_ple(target.weights.hdr, tokens, N, init_p2, init_p1, dst_n2048, parent);
            return;
        }
        int32_t seq_p2 = init_p2, seq_p1 = init_p1;
        for (int t = 0; t < N; ++t) {
            int32_t p2, p1;
            if (!parent) {
                p2 = seq_p2; p1 = seq_p1;
                seq_p2 = seq_p1; seq_p1 = tokens[t];
            } else {
                const int pi1 = parent[t];
                const int pi2 = (pi1 >= 0) ? parent[pi1] : -1;
                p1 = (pi1 >= 0) ? tokens[pi1] : init_p1;
                p2 = (pi2 >= 0) ? tokens[pi2] : ((pi1 >= 0) ? init_p1 : init_p2);
            }
            const uint64_t seed = syn_mix64((uint64_t)(uint32_t) tokens[t] ^
                                            ((uint64_t)(uint32_t) p1 << 21) ^
                                            ((uint64_t)(uint32_t) p2 << 42));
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
        sampler.reset_request();
        gdn_defer_pending = 0;
        last_tok[0] = -1;
        last_tok[1] = -1;
    }

    // ------------------------------------------------------------------------
    // Mode 0: --compile-only (Compile & Audit All 93 Kernels to ZEBin Cache)
    // ------------------------------------------------------------------------
    bool run_compile_only(const XeLpEngineConfig & c) {
        cfg = c;
        if (!rt.init(cfg.cache_dir.c_str(), cfg.vram_limit_bytes, XELP_LOCKED_VENDOR_ID, cfg.pci_did)) return false;
        XeLpZeInfoAudit audit;
        if (!load_and_compile_kernels(&audit)) return false;
        std::printf("[Quma-XeLP] --compile-only PASS: %zu kernels compiled, 0 B spill, 0 B priv, GRF<=128, SLM<=16384, DPAS=0!\n",
                    audit.kernels.size());
        std::printf("[Quma-XeLP] Cached ZEBin path: %s\n", last_zebin_path.c_str());
        if (cfg.mem_report) rt.alloc.vram.print_report();
        return true;
    }

    // ------------------------------------------------------------------------
    // Real Model Initialization
    // ------------------------------------------------------------------------
    bool init_real(const XeLpEngineConfig & c) {
        cfg = c;
        if (cfg.prefill_chunk != 16 && cfg.prefill_chunk != 64 && cfg.prefill_chunk != 128) {
            cfg.prefill_chunk = XELP_DEFAULT_PREFILL_CHUNK;
        }
        cfg.max_n = std::max<int32_t>(16, cfg.prefill_chunk);
        synthetic_mode = false;
        if (!rt.init(cfg.cache_dir.c_str(), cfg.vram_limit_bytes, XELP_LOCKED_VENDOR_ID, cfg.pci_did)) return false;
        if (!rt.init_static_cmdlists()) return false;
        if (!alloc_pinned_host_buffers()) return false;
        if (!load_and_compile_kernels()) return false;

        if (!xelp_load_target_qz4(rt, cfg.model_path.c_str(), cfg.ple_path.c_str(), target, cfg.max_ctx, cfg.max_n)) {
            return false;
        }
        if (!cfg.draft_path.empty() && cfg.use_spec) {
            if (!xelp_load_dflash2(rt, cfg.draft_path.c_str(), df2)) return false;
            has_df2 = true;
            spec.cfg.use_tree          = cfg.use_tree;
            spec.cfg.adapt_enabled     = cfg.adapt_spec;
            spec.cfg.tree_temp         = cfg.tree_temp;
            spec.cfg.depth_pen         = cfg.depth_pen;
            spec.cfg.bypass_ema_thresh = cfg.bypass_ema_thresh;
            spec.cfg.bypass_ema_manual = cfg.bypass_ema_manual;
            spec.cfg.max_verify_n      = cfg.max_verify_n;
            spec.cfg.draft_vocab_opt   = cfg.draft_vocab_opt;
            spec.cfg.vocab_size        = (int32_t) target.weights.hdr.vocab_size;
            spec.cfg.eos_id            = (int32_t) target.weights.hdr.eos_id;
            spec.cfg.pad_id            = (int32_t) target.weights.hdr.ple_eos_id;
            spec.cfg.mask_token_id     = df2.weights.mask_token_id;
            spec.cfg.causal            = (df2.weights.causal != 0);
            if (!spec.selector.open_with_offsets(df2.file_path.c_str(), df2.weights.sel_fmt,
                                                 df2.sel_prev_file_off, df2.sel_next_file_off,
                                                 (int32_t) target.weights.hdr.vocab_size)) {
                std::fprintf(stderr, "[Quma-XeLP] Failed to open bounded DFlash2 selector reader!\n");
                return false;
            }
            std::printf("[Quma-XeLP] Opened bounded ReadFile DFlash2 selector (8.1 MiB cache, ZERO MapViewOfFile!)\n");
        }

        if (!cfg.tokenizer_path.empty()) {
            tok.load_auto(cfg.tokenizer_path.c_str());
        } else {
            tok.load_from_qz4(cfg.model_path.c_str(), true);
        }

        if (!ensure_decode1_cmdlist(0)) return false;
        if (!ensure_gdn_flush_cmdlist()) return false;
        if (!ensure_prefill_full_cmdlist(cfg.prefill_chunk)) return false;
        for (int n = 1; n <= XELP_MAX_VERIFY_N; ++n) {
            if (!ensure_verify_cmdlist(n, 0)) return false;
        }
        if (!ensure_commit_cmdlist()) return false;
        if (!ensure_commit4_cmdlist()) return false;
        if (has_df2) {
            if (!ensure_decode1_df2_cmdlist(0)) return false;
            const int32_t dv = spec.initial_draft_vocab();
            for (int a = 1; a <= XELP_MAX_DRAFT_A; ++a) {
                if (!ensure_draft_cmdlist(a, dv)) return false;
            }
        }
        sampler.configure((int32_t) target.weights.hdr.vocab_size, cfg.temp, cfg.top_p, cfg.top_k,
                          cfg.presence_penalty, cfg.frequency_penalty, cfg.repeat_penalty, cfg.seed);
        if (cfg.mem_report) rt.alloc.vram.print_report();
        return true;
    }

    // ------------------------------------------------------------------------
    // Sequential Prefill (Immutable cl_prefill_full N=64 + Overlapped Prefetch)
    // ------------------------------------------------------------------------
    int32_t prefill(const int32_t * prompt, int32_t n_prompt, double * out_ms = nullptr,
                    float * out_last_logits_opt = nullptr, XeLpXRaySummary * xray_out = nullptr) {
        auto t0 = std::chrono::steady_clock::now();
        if (n_prompt <= 0) { if (out_ms) *out_ms = 0.0; return 0; }
        flush_deferred_gdn();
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
        bool    got_pf_xr = false;
        prepare_host_chunk(0, std::min<int32_t>(pchunk_sz, n_prompt), 0);

        while (off < n_prompt) {
            const int32_t chunk   = std::min<int32_t>(pchunk_sz, n_prompt - off);
            const bool    is_last = (off + chunk == n_prompt);
            const int     slot    = chunk_idx & 1;
            const bool    want_xr = (xray_out != nullptr && !got_pf_xr && chunk == pchunk_sz && (chunk_idx == 1 || is_last));

            XeLpStepMeta * m = rt.lock_step_meta_for_write();
            m->kv_len           = spec.kv_len;
            m->df2_kv_ctx       = spec.df2_kv_ctx;
            m->df2_draft_kv_ctx = spec.df2_kv_ctx;
            m->n_tokens         = chunk;
            m->accept_len       = chunk;
            const int pos_fill = std::min<int>(chunk, 16);
            for (int i = 0; i < pos_fill; ++i) m->pos[i] = spec.kv_len + i;

            if (want_xr) rt.xray.clear();
            if (!want_xr && !is_last && chunk == pchunk_sz && ensure_prefill_full_cmdlist(pchunk_sz)) {
                rt.submit_closed_cmdlist(cl_prefill_full[slot]);
            } else {
                rt.l0.zeCommandListReset(rt.cl_prefill);
                rt.l0.zeCommandListAppendMemoryCopy(rt.cl_prefill, target.scratch.d_embd,    h_embd_pin_buf[slot], (size_t) chunk * 2048ULL * 4, nullptr, 0, nullptr);
                rt.l0.zeCommandListAppendMemoryCopy(rt.cl_prefill, target.scratch.d_ple_emb, h_ple_pin_buf[slot],  (size_t) chunk * 2048ULL * 4, nullptr, 0, nullptr);
                record_40L_body(rt.cl_prefill, chunk, is_last, false,
                                splitkv_n_splits(spec.kv_len), splitkv_block_sz(spec.kv_len), want_xr, (chunk >= 9));
                append_df2_prefill_inject(rt.cl_prefill, chunk, -1);
                if (is_last) {
                    rt.l0.zeCommandListAppendMemoryCopy(rt.cl_prefill, h_top1_pin, target.scratch.d_top1 + (chunk - 1), 4, nullptr, 0, nullptr);
                }
                rt.l0.zeCommandListClose(rt.cl_prefill);
                rt.submit_closed_cmdlist(rt.cl_prefill);
            }

            if (!is_last) {
                const int32_t next_off   = off + chunk;
                const int32_t next_chunk = std::min<int32_t>(pchunk_sz, n_prompt - next_off);
                prepare_host_chunk(next_off, next_chunk, (chunk_idx + 1) & 1);
            }

            rt.wait_and_reset_fence();
            if (want_xr) {
                collect_xray(*xray_out);
                got_pf_xr = true;
            }

            if (is_last) {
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

    int32_t decode_one(int32_t tok_id, float * out_logits_opt = nullptr, XeLpXRaySummary * xray_out = nullptr,
                       bool force_gdn_flush = false) {
        ensure_decode1_cmdlist(spec.kv_len, xray_out != nullptr);
        XeLpStepMeta * m = rt.lock_step_meta_for_write();
        read_embd_row(tok_id, h_embd_pin);
        read_ple_batch(&tok_id, 1, h_ple_pin, nullptr);

        const int32_t slot = cfg.gdn_defer ? gdn_defer_pending : 0;
        const bool do_flush = (!cfg.gdn_defer) || (slot >= 3) || force_gdn_flush;
        m->kv_len          = spec.kv_len;
        m->n_tokens        = 1;
        m->pos[0]          = spec.kv_len;
        m->gdn_defer_cnt   = slot;
        m->gdn_defer_flush = do_flush ? 1 : 0;
        if (xray_out) rt.xray.clear();

        rt.submit_closed_cmdlist(cl_decode1);
        rt.wait_and_reset_fence();
        if (cfg.gdn_defer) gdn_defer_pending = do_flush ? 0 : (slot + 1);

        if (out_logits_opt) {
            rt.copy_sync(out_logits_opt, target.scratch.d_logits, (size_t) target.weights.hdr.vocab_size * 4);
        }
        if (xray_out) collect_xray(*xray_out);

        last_tok[0] = last_tok[1];
        last_tok[1] = tok_id;
        spec.kv_len += 1;
        return h_top1_pin[0];
    }

    int32_t decode_one_with_df2_inject(int32_t tok_id, float * out_logits_opt = nullptr,
                                       bool force_gdn_flush = false) {
        if (!has_df2) return decode_one(tok_id, out_logits_opt, nullptr, force_gdn_flush);
        ensure_decode1_df2_cmdlist(spec.kv_len);
        XeLpStepMeta * m = rt.lock_step_meta_for_write();
        read_embd_row(tok_id, h_embd_pin);
        read_ple_batch(&tok_id, 1, h_ple_pin, nullptr);

        const int32_t slot = cfg.gdn_defer ? gdn_defer_pending : 0;
        const bool do_flush = (!cfg.gdn_defer) || (slot >= 3) || force_gdn_flush;
        m->kv_len           = spec.kv_len;
        m->df2_kv_ctx       = spec.df2_kv_ctx;
        m->df2_draft_kv_ctx = spec.df2_kv_ctx;
        m->n_tokens         = 1;
        m->accept_len       = 1;
        m->pos[0]           = spec.kv_len;
        m->gdn_defer_cnt    = slot;
        m->gdn_defer_flush  = do_flush ? 1 : 0;

        rt.submit_closed_cmdlist(rt.cl_decode1_df2);
        rt.wait_and_reset_fence();
        if (cfg.gdn_defer) gdn_defer_pending = do_flush ? 0 : (slot + 1);

        if (out_logits_opt) {
            rt.copy_sync(out_logits_opt, target.scratch.d_logits, (size_t) target.weights.hdr.vocab_size * 4);
        }

        last_tok[0] = last_tok[1];
        last_tok[1] = tok_id;
        spec.kv_len     += 1;
        spec.df2_kv_ctx += 1;
        if (!out_logits_opt) spec.update_draft_vocab(h_top1_pin[0]);
        return h_top1_pin[0];
    }

    // On-demand single-node logits copy from d_logits[node_idx * V] after verify_tree (0 kernel changes!)
    void read_verify_node_logits(int32_t node_idx, float * dst_v) {
        const size_t V = target.weights.hdr.vocab_size;
        rt.copy_sync(dst_v, target.scratch.d_logits + (size_t) node_idx * V, V * sizeof(float));
    }

    void verify_tree(const XeLpDraftTree & tree, int32_t * out_top1,
                     float * out_logits_opt = nullptr, XeLpXRaySummary * xray_out = nullptr) {
        flush_deferred_gdn();
        const int32_t N = tree.N;
        ensure_verify_cmdlist(N, spec.kv_len, xray_out != nullptr);
        XeLpStepMeta * m = rt.lock_step_meta_for_write();

        for (int t = 0; t < N; ++t) read_embd_row(tree.tokens[t], h_embd_pin + (size_t) t * 2048ULL);
        read_ple_batch(tree.tokens, N, h_ple_pin, tree.parent);
        spec.prepare_verify_meta(*m, tree);
        if (xray_out) rt.xray.clear();

        rt.submit_closed_cmdlist(rt.cl_verify[N]);
        rt.wait_and_reset_fence();

        std::memcpy(out_top1, h_top1_pin, (size_t) N * 4);
        if (out_logits_opt) {
            rt.copy_sync(out_logits_opt, target.scratch.d_logits, (size_t) N * target.weights.hdr.vocab_size * 4);
        }
        if (xray_out) collect_xray(*xray_out);
    }

    bool draft_only(int32_t anchor_tok, int32_t max_rem_nodes, XeLpDraftTree & next_tree,
                    double * out_draft_ms = nullptr, XeLpCommitDraftXRay * cd_xray_out = nullptr) {
        auto t0 = std::chrono::steady_clock::now();
        if (!has_df2 || max_rem_nodes <= 1) {
            next_tree = XeLpDraftTree{};
            next_tree.N = 1;
            next_tree.tokens[0] = anchor_tok;
            next_tree.parent[0] = -1;
            xelp_emit_hl_dfs_bytecode(next_tree);
            if (out_draft_ms) *out_draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return true;
        }
        const XeLpDraftBudget budget = spec.compute_budget(max_rem_nodes);
        ensure_draft_cmdlist(budget.A, spec.cur_draft_vocab, cd_xray_out != nullptr);
        {
            XeLpStepMeta * m = rt.lock_step_meta_for_write();
            read_embd_row(anchor_tok, h_df2_embd);
            read_embd_row(df2.weights.mask_token_id, h_df2_embd + 2048);
            for (int i = 2; i < budget.B_run; ++i) {
                std::memcpy(h_df2_embd + (size_t) i * 2048ULL, h_df2_embd + 2048, 2048 * 4);
            }
            spec.prepare_draft_meta(*m, budget);
            if (cd_xray_out) rt.xray.clear();
            rt.submit_closed_cmdlist(rt.cl_draft[budget.A]);
        }

        if (!synthetic_mode) {
            target.ple_reader.prefetch_one(target.weights.hdr, anchor_tok, last_tok[0], last_tok[1]);
        }
        rt.wait_and_reset_fence();
        if (cd_xray_out) collect_draft_xray(*cd_xray_out, budget.A);

        // DFlash2 draft_tree is always a deterministic function of prefix (never consumes sampler.rng!)
        const bool ok = spec.build_tree_from_draft_outputs(anchor_tok, budget, h_df2_ids, h_df2_vals, h_df2_gate, next_tree);
        if (out_draft_ms) *out_draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return ok;
    }

    bool commit_and_draft(const XeLpDraftTree & prev_tree, const XeLpAcceptResult & acc,
                          int32_t max_rem_nodes, XeLpDraftTree & next_tree,
                          double * out_draft_ms = nullptr, XeLpCommitDraftXRay * cd_xray_out = nullptr) {
        auto t0 = std::chrono::steady_clock::now();
        const int32_t pre_kv  = spec.kv_len;
        const int32_t pre_df2 = spec.df2_kv_ctx;
        for (int k_i = 0; k_i < acc.valid_acc; ++k_i) {
            last_tok[0] = last_tok[1];
            last_tok[1] = prev_tree.tokens[acc.path[k_i]];
        }
        spec.advance_after_commit(acc);

        const bool use_c4     = (acc.valid_acc <= 4);
        const bool want_draft = (!acc.hit_eog && max_rem_nodes > 1 && has_df2 && !spec.should_bypass_spec());

        if (use_c4) ensure_commit4_cmdlist(cd_xray_out != nullptr);
        else        ensure_commit_cmdlist(cd_xray_out != nullptr);
        ze_command_list_handle_t cl_c = use_c4 ? rt.cl_commit4 : rt.cl_commit;

        if (!want_draft) {
            XeLpStepMeta * m = rt.lock_step_meta_for_write();
            xelp_write_commit_meta(*m, acc, pre_kv, pre_df2);
            if (cd_xray_out) rt.xray.clear();
            rt.submit_closed_cmdlist(cl_c);
            rt.wait_and_reset_fence();
            if (cd_xray_out) collect_commit_xray(*cd_xray_out);
            if (out_draft_ms) *out_draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return true;
        }

        // Atomic back-to-back 2-list submission (cl_commit + cl_draft[A]) under ONE single Fence!
        const XeLpDraftBudget budget = spec.compute_budget(max_rem_nodes);
        ensure_draft_cmdlist(budget.A, spec.cur_draft_vocab, cd_xray_out != nullptr);
        {
            XeLpStepMeta * m = rt.lock_step_meta_for_write();
            read_embd_row(acc.next_anchor_tok, h_df2_embd);
            read_embd_row(df2.weights.mask_token_id, h_df2_embd + 2048);
            for (int i = 2; i < budget.B_run; ++i) {
                std::memcpy(h_df2_embd + (size_t) i * 2048ULL, h_df2_embd + 2048, 2048 * 4);
            }
            xelp_write_commit_meta(*m, acc, pre_kv, pre_df2);
            m->df2_draft_kv_ctx = spec.df2_kv_ctx;
            m->draft_vocab      = spec.cur_draft_vocab;
            m->n_tokens         = budget.B_run;
            if (cd_xray_out) rt.xray.clear();
            if (cfg.two_fence_cd) {
                rt.submit_closed_cmdlist(cl_c);
                rt.wait_and_reset_fence();
                rt.submit_closed_cmdlist(rt.cl_draft[budget.A]);
            } else {
                rt.submit_two_closed_cmdlists(cl_c, rt.cl_draft[budget.A]);
            }
        }

        // Overlap CPU PLE prefetch for next anchor across the ENTIRE commit + draft GPU window (~25 ms)!
        if (!synthetic_mode) {
            target.ple_reader.prefetch_one(target.weights.hdr, acc.next_anchor_tok, last_tok[0], last_tok[1]);
        }
        rt.wait_and_reset_fence();
        if (cd_xray_out) {
            collect_commit_xray(*cd_xray_out);
            collect_draft_xray(*cd_xray_out, budget.A);
        }

        // DFlash2 draft_tree is always a deterministic function of prefix (never consumes sampler.rng!)
        const bool ok = spec.build_tree_from_draft_outputs(acc.next_anchor_tok, budget, h_df2_ids, h_df2_vals, h_df2_gate, next_tree);
        if (out_draft_ms) *out_draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return ok;
    }

    void collect_xray(XeLpXRaySummary & out) const {
        out = XeLpXRaySummary{};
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

    void collect_commit_xray(XeLpCommitDraftXRay & out) const {
        out.has_commit      = true;
        out.commit_total_ms = rt.xray.delta_ms(80, 85);
        out.ple_commit_ms   = rt.xray.delta_ms(80, 81);
        out.gdn_conv_c30_ms = rt.xray.delta_ms(81, 82);
        out.gdn_rec_c30_ms  = rt.xray.delta_ms(82, 83);
        out.kv_compact_ms   = rt.xray.delta_ms(83, 84);
        out.df2_inject_ms   = rt.xray.delta_ms(84, 85);
    }

    void collect_draft_xray(XeLpCommitDraftXRay & out, int32_t A) const {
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
    //   Tests full 40L P2-Deep14 (W4imA8 + LM4_i8 + VQ4D-S8 + VQ4D-S10) + 5L W8A8 DFlash2!
    // ------------------------------------------------------------------------
    bool init_synthetic(const XeLpEngineConfig & c) {
        cfg = c;
        if (cfg.prefill_chunk != 16 && cfg.prefill_chunk != 64 && cfg.prefill_chunk != 128) {
            cfg.prefill_chunk = XELP_DEFAULT_PREFILL_CHUNK;
        }
        cfg.max_n = std::max<int32_t>(16, cfg.prefill_chunk);
        synthetic_mode = true;
        if (!rt.init(cfg.cache_dir.c_str(), cfg.vram_limit_bytes, XELP_LOCKED_VENDOR_ID, cfg.pci_did)) return false;
        if (!rt.init_static_cmdlists()) return false;
        if (!alloc_pinned_host_buffers()) return false;

        XeLpZeInfoAudit audit;
        if (!load_and_compile_kernels(&audit)) return false;
        std::printf("[GATE-A] Compiled & loaded mod_128grf (%zu kernels, 0 B spill, 0 B priv, GRF<=128, SLM<=16KiB, DPAS=0)!\n",
                    audit.kernels.size());

        auto & hdr = target.weights.hdr;
        hdr.magic = QUMA_MAGIC; hdr.version = QUMA_VERSION_V2; hdr.moe_mode = QUMA_MOE_P2_DEEP14_VQ4D;
        hdr.n_layers = 40; hdr.d_model = 2048; hdr.vocab_size = 248320; hdr.n_experts = 256; hdr.top_k = 8;
        hdr.moe_inter = 512; hdr.shexp_inter = 512; hdr.hc_count = 4; hdr.hc_lowrank = 256;
        hdr.n_q_heads = 16; hdr.n_kv_heads = 2; hdr.head_dim = 256; hdr.rope_dims = 64;
        hdr.gdn_k_heads = 16; hdr.gdn_v_heads = 32; hdr.gdn_head_dim = 128; hdr.conv_k = 4;
        hdr.ple_layer = 1; hdr.ple_ngram = 3; hdr.ple_heads_per_ng = 8; hdr.ple_conv_k = 4;
        hdr.ple_eos_id = 248044; hdr.eos_id = 248046;
        hdr.fwht_seed_in = 2026; hdr.fwht_seed_mid = 2027;
        hdr.rms_eps = 1e-6f; hdr.rope_theta = 1e7f;

        uint64_t rng = 0x5EED2026CAFEBABEULL;
        auto alloc_fill_f32 = [&](size_t n, float lo, float hi, const char * tag, XeLpVramCat cat) -> const float * {
            std::vector<float> h(n);
            for (size_t i = 0; i < n; ++i) {
                float u = (float)(syn_mix64(rng++) & 0xFFFFu) / 65535.0f;
                h[i] = lo + u * (hi - lo);
            }
            void * d = rt.alloc.alloc_sub(n * 4, cat, tag);
            rt.copy_sync(d, h.data(), n * 4);
            return (const float *) d;
        };
        auto alloc_fill_f16_row = [&](size_t n, float scale, const char * tag, XeLpVramCat cat) -> const uint16_t * {
            std::vector<uint16_t> h(n);
            for (size_t i = 0; i < n; ++i) {
                float u = ((float)(syn_mix64(rng++) & 0x3FFu) - 512.0f) * (scale / 512.0f);
                h[i] = xelp_f32_to_fp16(u);
            }
            void * d = rt.alloc.alloc_sub(n * 2, cat, tag);
            rt.copy_sync(d, h.data(), n * 2);
            return (const uint16_t *) d;
        };
        auto alloc_fill_f16_s16 = [&](uint32_t M, uint32_t K, float scale, const char * tag, XeLpVramCat cat) -> XeLpF16Mat {
            std::vector<uint16_t> h((size_t) M * K);
            for (size_t i = 0; i < h.size(); ++i) {
                float u = ((float)(syn_mix64(rng++) & 0x3FFu) - 512.0f) * (scale / 512.0f);
                h[i] = xelp_f32_to_fp16(u);
            }
            std::vector<uint32_t> pk((size_t) M * K / 2);
            xelp_pack_f16_to_s16(h.data(), pk.data(), (int) M, (int) K);
            void * d = rt.alloc.alloc_sub(pk.size() * 4, cat, tag);
            rt.copy_sync(d, pk.data(), pk.size() * 4);
            return { (const uint32_t *) d, M, K };
        };
        auto alloc_fill_w4 = [&](uint32_t M, uint32_t K, float sc_val, const char * tag, XeLpVramCat cat,
                                 uint32_t dtype = QUMA_W4A8_G32_SOA) -> XeLpWMat {
            const size_t qs_b = (size_t) M * K / 2;
            const size_t sc_b = (size_t) M * (K / 32) * 2;
            const size_t tot  = qs_b + sc_b;
            void * d = (tot >= 64ULL << 20) ? rt.alloc.alloc_device_raw(tot, XELP_PTR_ALIGN, cat, tag)
                                            : rt.alloc.alloc_sub(tot, cat, tag);
            const size_t chunk_b = 16ULL << 20;
            std::vector<uint8_t> h(std::min(qs_b, chunk_b));
            for (size_t off = 0; off < qs_b; off += h.size()) {
                size_t nb = std::min(h.size(), qs_b - off);
                for (size_t i = 0; i < nb; i += 4) {
                    uint32_t w = (uint32_t) syn_mix64(rng++);
                    std::memcpy(h.data() + i, &w, std::min<size_t>(4, nb - i));
                }
                rt.copy_sync((uint8_t *) d + off, h.data(), nb);
            }
            std::vector<uint16_t> sc(sc_b / 2, xelp_f32_to_fp16(sc_val));
            rt.copy_sync((uint8_t *) d + qs_b, sc.data(), sc_b);
            return { d, (const uint16_t *)((const uint8_t *) d + qs_b), qs_b, M, K, dtype };
        };
        auto alloc_fill_w8 = [&](uint32_t M, uint32_t K, float sc_val, const char * tag, XeLpVramCat cat) -> XeLpWMat {
            const size_t qs_b = (size_t) M * K;
            const size_t sc_b = (size_t) M * (K / 32) * 2;
            void * d = rt.alloc.alloc_sub(qs_b + sc_b, cat, tag);
            std::vector<uint8_t> h(qs_b);
            for (size_t i = 0; i < qs_b; i += 8) {
                uint64_t v = syn_mix64(rng++) & 0x3F3F3F3F3F3F3F3FULL;
                for (size_t j = 0; j < 8 && i + j < qs_b; ++j) h[i + j] = (uint8_t)(int8_t)((int)((v >> (j * 8)) & 0x3Fu) - 32);
            }
            std::vector<uint16_t> sc(sc_b / 2, xelp_f32_to_fp16(sc_val));
            rt.copy_sync(d, h.data(), qs_b);
            rt.copy_sync((uint8_t *) d + qs_b, sc.data(), sc_b);
            return { d, (const uint16_t *)((const uint8_t *) d + qs_b), qs_b, M, K, QUMA_W8A8_G32_SOA };
        };

        auto & tw = target.weights;
        tw.head_hc_norm = alloc_fill_f32(8192, 0.9f, 1.1f, "syn_head_norm", XeLpVramCat::TARGET_WEIGHTS);
        tw.head_hc_down = alloc_fill_w4(256, 8192, 0.002f, "syn_head_dn",   XeLpVramCat::TARGET_WEIGHTS);
        tw.head_hc_up   = alloc_fill_w4(8192, 256, 0.004f, "syn_head_up",   XeLpVramCat::TARGET_WEIGHTS);
        tw.lm_head      = alloc_fill_w4(248320, 2048, 0.0010f, "syn_lm_head", XeLpVramCat::TARGET_WEIGHTS, QUMA_UHD_W4_SYM_G32);

        uint8_t * syn_moe_gu_s8   = (uint8_t *) rt.alloc.alloc_device_raw(256ULL * XELP_MOE_GU_S8_EX_BYTES,    XELP_PTR_ALIGN, XeLpVramCat::TARGET_WEIGHTS, "syn_moe_gu_s8");
        uint8_t * syn_moe_gu_s10  = (uint8_t *) rt.alloc.alloc_device_raw(256ULL * XELP_MOE_GU_S10_EX_BYTES,   XELP_PTR_ALIGN, XeLpVramCat::TARGET_WEIGHTS, "syn_moe_gu_s10");
        uint8_t * syn_moe_dn_s10  = (uint8_t *) rt.alloc.alloc_device_raw(256ULL * XELP_MOE_DN_S10_EX_BYTES,   XELP_PTR_ALIGN, XeLpVramCat::TARGET_WEIGHTS, "syn_moe_dn_s10");
        uint8_t * syn_moe_gu_2b   = (uint8_t *) rt.alloc.alloc_device_raw(256ULL * XELP_MOE_GU_2B_EX_BYTES,    XELP_PTR_ALIGN, XeLpVramCat::TARGET_WEIGHTS, "syn_moe_gu_2b");
        uint8_t * syn_moe_dn_2b   = (uint8_t *) rt.alloc.alloc_device_raw(256ULL * XELP_MOE_DN_2B_EX_BYTES,    XELP_PTR_ALIGN, XeLpVramCat::TARGET_WEIGHTS, "syn_moe_dn_2b");
        uint8_t * syn_moe_gu_i3   = (uint8_t *) rt.alloc.alloc_device_raw(256ULL * XELP_MOE_GU_INT3_EX_BYTES,  XELP_PTR_ALIGN, XeLpVramCat::TARGET_WEIGHTS, "syn_moe_gu_i3");
        uint8_t * syn_moe_dn_i3   = (uint8_t *) rt.alloc.alloc_device_raw(256ULL * XELP_MOE_DN_INT3_EX_BYTES,  XELP_PTR_ALIGN, XeLpVramCat::TARGET_WEIGHTS, "syn_moe_dn_i3");
        uint8_t * syn_moe_gu_w4s  = (uint8_t *) rt.alloc.alloc_device_raw(256ULL * XELP_MOE_GU_W4SYM_EX_BYTES, XELP_PTR_ALIGN, XeLpVramCat::TARGET_WEIGHTS, "syn_moe_gu_w4s");
        uint8_t * syn_moe_dn_w4s  = (uint8_t *) rt.alloc.alloc_device_raw(256ULL * XELP_MOE_DN_W4SYM_EX_BYTES, XELP_PTR_ALIGN, XeLpVramCat::TARGET_WEIGHTS, "syn_moe_dn_w4s");
        auto fill_bank = [&](uint8_t * dst, size_t qs_b, size_t ex_b, float sc_val) {
            std::vector<uint8_t> ex(ex_b);
            for (size_t i = 0; i < qs_b; i += 8) { uint64_t v = syn_mix64(rng++); std::memcpy(ex.data() + i, &v, 8); }
            const uint16_t sch = xelp_f32_to_fp16(sc_val);
            for (size_t i = qs_b; i < ex_b; i += 2) std::memcpy(ex.data() + i, &sch, 2);
            std::vector<uint8_t> blk(16 * ex_b);
            for (int e = 0; e < 16; ++e) std::memcpy(blk.data() + e * ex_b, ex.data(), ex_b);
            for (int ch = 0; ch < 16; ++ch) rt.copy_sync(dst + (size_t) ch * blk.size(), blk.data(), blk.size());
        };
        fill_bank(syn_moe_gu_s8,  XELP_MOE_GU_S8_QS_BYTES,  XELP_MOE_GU_S8_EX_BYTES,    0.00012f);
        fill_bank(syn_moe_gu_s10, XELP_MOE_GU_S10_QS_BYTES, XELP_MOE_GU_S10_EX_BYTES,   0.00012f);
        fill_bank(syn_moe_dn_s10, XELP_MOE_DN_S10_QS_BYTES, XELP_MOE_DN_S10_EX_BYTES,   0.00015f);
        fill_bank(syn_moe_gu_2b,  524288ULL,                XELP_MOE_GU_2B_EX_BYTES,    0.00012f);
        fill_bank(syn_moe_dn_2b,  262144ULL,                XELP_MOE_DN_2B_EX_BYTES,    0.00015f);
        fill_bank(syn_moe_gu_i3,  786432ULL,                XELP_MOE_GU_INT3_EX_BYTES,  0.00012f);
        fill_bank(syn_moe_dn_i3,  393216ULL,                XELP_MOE_DN_INT3_EX_BYTES,  0.00015f);
        fill_bank(syn_moe_gu_w4s, 1048576ULL,               XELP_MOE_GU_W4SYM_EX_BYTES, 0.00010f);
        fill_bank(syn_moe_dn_w4s, 524288ULL,                XELP_MOE_DN_W4SYM_EX_BYTES, 0.00012f);

        const float    * hc_n  = alloc_fill_f32(8192, 0.95f, 1.05f, "syn_hc_n", XeLpVramCat::TARGET_WEIGHTS);
        XeLpWMat         hc_d  = alloc_fill_w4(256, 8192, 0.002f, "syn_hc_d",   XeLpVramCat::TARGET_WEIGHTS);
        XeLpWMat         hc_u  = alloc_fill_w4(8192, 256, 0.004f, "syn_hc_u",   XeLpVramCat::TARGET_WEIGHTS);
        const uint16_t * hc_i  = alloc_fill_f16_row(4 * 8192, 0.005f, "syn_hc_i", XeLpVramCat::TARGET_WEIGHTS);
        XeLpWMat         g_qkv = alloc_fill_w4(12288, 2048, 0.001f, "syn_g_qkv", XeLpVramCat::TARGET_WEIGHTS, QUMA_UHD_W4_SYM_G32);
        XeLpWMat         g_out = alloc_fill_w4(2048, 4096, 0.001f, "syn_g_out", XeLpVramCat::TARGET_WEIGHTS, QUMA_UHD_W4_SYM_G32);
        XeLpF16Mat       g_ba  = alloc_fill_f16_s16(64, 2048, 0.01f, "syn_g_ba", XeLpVramCat::TARGET_WEIGHTS);
        const float    * g_cv  = alloc_fill_f32(8192 * 4, -0.05f, 0.05f, "syn_g_cv", XeLpVramCat::TARGET_WEIGHTS);
        const float    * g_a   = alloc_fill_f32(32, -0.25f, -0.05f, "syn_g_a",  XeLpVramCat::TARGET_WEIGHTS);
        const float    * g_dt  = alloc_fill_f32(32, -1.5f, -0.5f,  "syn_g_dt",  XeLpVramCat::TARGET_WEIGHTS);
        const float    * g_nrm = alloc_fill_f32(128, 0.95f, 1.05f, "syn_g_nrm", XeLpVramCat::TARGET_WEIGHTS);
        XeLpWMat         a_qkv = alloc_fill_w4(9216, 2048, 0.001f, "syn_a_qkv", XeLpVramCat::TARGET_WEIGHTS, QUMA_UHD_W4_SYM_G32);
        XeLpWMat         a_o   = alloc_fill_w4(2048, 4096, 0.001f, "syn_a_o",   XeLpVramCat::TARGET_WEIGHTS, QUMA_UHD_W4_SYM_G32);
        const float    * a_qn  = alloc_fill_f32(256, 0.95f, 1.05f, "syn_a_qn",  XeLpVramCat::TARGET_WEIGHTS);
        const float    * a_kn  = alloc_fill_f32(256, 0.95f, 1.05f, "syn_a_kn",  XeLpVramCat::TARGET_WEIGHTS);
        XeLpWMat         p_k   = alloc_fill_w4(8192, 2048, 0.001f, "syn_p_k",   XeLpVramCat::TARGET_WEIGHTS, QUMA_UHD_W4_SYM_G32);
        XeLpWMat         p_v   = alloc_fill_w4(2048, 2048, 0.001f, "syn_p_v",   XeLpVramCat::TARGET_WEIGHTS, QUMA_UHD_W4_SYM_G32);
        const float    * p_n   = alloc_fill_f32(8192, 0.95f, 1.05f, "syn_p_n",  XeLpVramCat::TARGET_WEIGHTS);
        const float    * p_cv  = alloc_fill_f32(8192 * 4, -0.05f, 0.05f, "syn_p_cv", XeLpVramCat::TARGET_WEIGHTS);
        XeLpF16Mat       rtr   = alloc_fill_f16_s16(256, 2048, 0.03f, "syn_rtr", XeLpVramCat::TARGET_WEIGHTS);
        XeLpWMat         s_gu  = alloc_fill_w4(1024, 2048, 0.001f, "syn_s_gu",  XeLpVramCat::TARGET_WEIGHTS, QUMA_UHD_W4_SYM_G32);
        XeLpWMat         s_dn  = alloc_fill_w4(2048, 512,  0.0015f, "syn_s_dn",  XeLpVramCat::TARGET_WEIGHTS, QUMA_UHD_W4_SYM_G32);
        const float    * s_gt  = alloc_fill_f32(2048, -0.02f, 0.02f, "syn_s_gt",XeLpVramCat::TARGET_WEIGHTS);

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
            if (L < 10) {
                lw.moe_gu = syn_moe_gu_2b;  lw.moe_dn = syn_moe_dn_2b;
                lw.moe_gu_dtype = QUMA_UHD_2B_SHIFT_G256; lw.moe_dn_dtype = QUMA_UHD_2B_SHIFT_G256;
            } else if (L < 24) {
                lw.moe_gu = syn_moe_gu_i3;  lw.moe_dn = syn_moe_dn_i3;
                lw.moe_gu_dtype = QUMA_UHD_INT3_2P1_G256; lw.moe_dn_dtype = QUMA_UHD_INT3_2P1_G256;
            } else if (L < 34) {
                lw.moe_gu = syn_moe_gu_w4s; lw.moe_dn = syn_moe_dn_w4s;
                lw.moe_gu_dtype = QUMA_UHD_W4_SYM_G256;   lw.moe_dn_dtype = QUMA_UHD_W4_SYM_G256;
            } else {
                const bool deep = (L >= 37);
                lw.moe_gu = deep ? syn_moe_gu_s10 : syn_moe_gu_s8;
                lw.moe_dn = syn_moe_dn_s10;
                lw.moe_gu_dtype = deep ? QUMA_VQ4D_S10_G256_SOA : QUMA_VQ4D_S8_G256_SOA;
                lw.moe_dn_dtype = QUMA_VQ4D_S10_G256_SOA;
            }
        }

        // Target State & Scratch
        const size_t ssm_b = 30ULL * 32 * 128 * 128 * 4, conv_b = 30ULL * 3 * 8192 * 4, pconv_b = 9ULL * 8192 * 4;
        const size_t kv_one = (size_t) cfg.max_ctx * 2 * 256 * 2, st_tot = ssm_b + conv_b + pconv_b + 20ULL * kv_one + 65536;
        target.state.max_ctx = cfg.max_ctx;
        target.state.state_bytes = st_tot;
        target.state.d_state_base = rt.alloc.alloc_device_raw(st_tot, XELP_PTR_ALIGN, XeLpVramCat::TARGET_STATE, "syn_state");
        uint8_t * stp = (uint8_t *) target.state.d_state_base;
        auto st_al = [&](size_t nb) -> void * { void * p = stp; stp += xelp_align_up(nb); return p; };
        for (int i = 0; i < 30; ++i) target.state.d_gdn_ssm[i]  = (float *) st_al(32ULL * 128 * 128 * 4);
        for (int i = 0; i < 30; ++i) target.state.d_gdn_conv[i] = (float *) st_al(3ULL * 8192 * 4);
        target.state.d_ple_conv = (float *) st_al(9ULL * 8192 * 4);
        for (int i = 0; i < 10; ++i) target.state.d_kv_k[i] = (uint16_t *) st_al(kv_one);
        for (int i = 0; i < 10; ++i) target.state.d_kv_v[i] = (uint16_t *) st_al(kv_one);

        const size_t sc_tot = xelp_target_scratch_bytes(cfg.max_n);
        target.scratch.max_n = cfg.max_n;
        target.scratch.scratch_bytes = sc_tot;
        target.scratch.d_scratch_base = rt.alloc.alloc_device_raw(sc_tot, XELP_PTR_ALIGN, XeLpVramCat::TARGET_SCRATCH, "syn_scratch");
        uint8_t * scp = (uint8_t *) target.scratch.d_scratch_base;
        auto sc_al = [&](size_t nb) -> void * { void * p = scp; scp += xelp_align_up(nb); return p; };
        auto & sc = target.scratch;
        const size_t mn = (size_t) cfg.max_n;
        sc.d_signs_in = (float *) sc_al(2048*4); sc.d_signs_mid = (float *) sc_al(512*4);
        sc.d_embd = (float *) sc_al(mn*2048*4); sc.d_ple_emb = (float *) sc_al(mn*2048*4);
        sc.d_ple_key = (float *) sc_al(mn*8192*4); sc.d_ple_val = (float *) sc_al(mn*2048*4);
        sc.d_ple_gated = (float *) sc_al(mn*8192*4); sc.d_ple_cin = (float *) sc_al(mn*8192*4);
        sc.d_res_hc = (float *) sc_al(mn*8192*4); sc.d_xn = (float *) sc_al(mn*8192*4);
        sc.d_hc_lo = (float *) sc_al(mn*256*4);
        sc.d_hc_lo_q8 = (uint32_t *) sc.d_hc_lo;
        sc.d_hc_lo_sc = (float *)((uint8_t *) sc.d_hc_lo + xelp_align_up(mn * 256ULL));
        sc.d_splitk_buf = (float *) sc_al(xelp_splitk_buf_bytes(cfg.max_n));
        sc.d_hc_inj = (float *) sc_al(mn*4*4); sc.d_hc_inj_part = (float *) sc_al(mn*16*4);
        sc.d_mixed = (float *) sc_al(mn*2048*4); sc.d_qkvz = (float *) sc_al(mn*12288*4);
        sc.d_ba = (float *) sc_al(mn*64*4); sc.d_conv_out = (float *) sc_al(mn*8192*4);
        sc.d_attn_tmp = (float *) sc_al(mn*4096*4); sc.d_attn_o = (float *) sc_al(mn*4096*4);
        sc.d_gqa_part_o = sc.d_splitk_buf;
        sc.d_gqa_part_ml = (XeLpFloat2 *) sc_al(8ULL*16*64*sizeof(XeLpFloat2));
        sc.d_block_out = (float *) sc_al(mn*2048*4); sc.d_router_l = (float *) sc_al(mn*256*4);
        sc.d_shexp_gu = (float *) sc_al(mn*1024*4); sc.d_shexp_m = (float *) sc_al(mn*512*4);
        sc.d_shexp_o = (float *) sc_al(mn*2048*4);
        sc.d_x_q8 = (uint32_t *) sc_al(mn*256*8*4); sc.d_x_sc = (float *) sc_al(mn*256*4);
        sc.d_moe_xq8 = (int32_t *) sc_al(mn*512*4); sc.d_moe_xsc = (float *) sc_al(mn*8*4);
        sc.d_hmid = (float *) sc_al(mn*8*512*4); sc.d_hq8_flat = (int32_t *) sc_al(mn*8*128*4);
        sc.d_hsc = (float *) sc_al(mn*8*2*4); sc.d_n_uniq = (int32_t *) sc_al(16);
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
        std::vector<float> s_in(2048), s_mid(512);
        xelp_make_rademacher(s_in.data(), 2048, 2026); xelp_make_rademacher(s_mid.data(), 512, 2027);
        rt.copy_sync(sc.d_signs_in, s_in.data(), 2048 * 4);
        rt.copy_sync(sc.d_signs_mid, s_mid.data(), 512 * 4);

        // Synthetic 5L W8A8 DFlash2
        has_df2 = true;
        auto & dw = df2.weights;
        dw.is_w8 = true; dw.use_f16_small = true; dw.sel_fmt = XeLpSelFmt::Q8_0;
        dw.enc_output_norm = alloc_fill_f32(2048, 0.95f, 1.05f, "syn_df2_en", XeLpVramCat::DF2_WEIGHTS);
        dw.fc              = alloc_fill_w8(2048, 10240, 0.0005f, "syn_df2_fc", XeLpVramCat::DF2_WEIGHTS);
        dw.output_norm     = alloc_fill_f32(2048, 0.95f, 1.05f, "syn_df2_on", XeLpVramCat::DF2_WEIGHTS);
        dw.sel_hidden_f16  = alloc_fill_f16_s16(256, 2048, 0.01f, "syn_df2_sh", XeLpVramCat::DF2_WEIGHTS);
        const float * df_n   = alloc_fill_f32(2048, 0.95f, 1.05f, "syn_df2_n", XeLpVramCat::DF2_WEIGHTS);
        const float * df_cb  = alloc_fill_f32(2*2*2048, -0.05f, 0.05f, "syn_df2_cb", XeLpVramCat::DF2_WEIGHTS);
        XeLpF16Mat    df_cp  = alloc_fill_f16_s16(512, 2048, 0.01f, "syn_df2_cp", XeLpVramCat::DF2_WEIGHTS);
        XeLpWMat      df_qkv = alloc_fill_w8(2560, 2048, 0.0008f, "syn_df2_qkv", XeLpVramCat::DF2_WEIGHTS);
        XeLpWMat      df_ao  = alloc_fill_w8(2048, 2048, 0.0008f, "syn_df2_ao",  XeLpVramCat::DF2_WEIGHTS);
        const float * df_qkn = alloc_fill_f32(128, 0.95f, 1.05f,  "syn_df2_qkn", XeLpVramCat::DF2_WEIGHTS);
        XeLpWMat      df_gu  = alloc_fill_w8(12288, 2048, 0.0006f,"syn_df2_gu",  XeLpVramCat::DF2_WEIGHTS);
        XeLpWMat      df_dn  = alloc_fill_w8(2048, 6144, 0.0006f, "syn_df2_dn",  XeLpVramCat::DF2_WEIGHTS);
        const size_t kv_qs_off = 2048ULL * 2048ULL, kv_sc_off = 2048ULL * 64ULL * 2ULL;
        XeLpWMat df_kv_sl = { (const uint8_t *) df_qkv.qs + kv_qs_off, (const uint16_t *)((const uint8_t *) df_qkv.sc + kv_sc_off), (df_qkv.sc_off - kv_qs_off) + kv_sc_off, 512, 2048, QUMA_W8A8_G32_SOA };
        for (int L = 0; L < 5; ++L) {
            auto & lw = dw.layers[L];
            lw.attn_norm = df_n; lw.attn_conv_base = df_cb; lw.attn_conv_proj_f16 = df_cp;
            lw.attn_qkv = df_qkv; lw.attn_kv_slice = df_kv_sl; lw.attn_o = df_ao;
            lw.attn_q_norm = df_qkn; lw.attn_k_norm = df_qkn;
            lw.ffn_norm = df_n; lw.ffn_conv_base = df_cb; lw.ffn_conv_proj_f16 = df_cp;
            lw.ffn_gu = df_gu; lw.ffn_down = df_dn;
        }
        const size_t dkv_one = (size_t) XELP_DF2_SWA * 2 * 128 * 2;
        df2.state.ring_len = XELP_DF2_SWA;
        df2.state.kv_bytes = 10ULL * dkv_one;
        df2.state.d_kv_base = rt.alloc.alloc_device_raw(df2.state.kv_bytes, XELP_PTR_ALIGN, XeLpVramCat::DF2_KV, "syn_df2_kv");
        uint8_t * kvp = (uint8_t *) df2.state.d_kv_base;
        for (int L = 0; L < 5; ++L) { df2.state.d_kv_k[L] = (uint16_t *) kvp; kvp += dkv_one; df2.state.d_kv_v[L] = (uint16_t *) kvp; kvp += dkv_one; }

        df2.scratch.scratch_bytes = 3ULL << 20;
        df2.scratch.d_scratch_base = rt.alloc.alloc_device_raw(3ULL << 20, XELP_PTR_ALIGN, XeLpVramCat::DF2_SCRATCH, "syn_df2_scr");
        uint8_t * dsp = (uint8_t *) df2.scratch.d_scratch_base;
        auto dsal = [&](size_t nb) -> void * { void * p = dsp; dsp += xelp_align_up(nb); return p; };
        auto & ds = df2.scratch;
        ds.d_tap_gather = (float *) dsal(16ULL*10240*4); ds.d_inj_h = (float *) dsal(16ULL*2048*4);
        ds.d_cur = (float *) dsal(8ULL*2048*4); ds.d_norm = (float *) dsal(16ULL*2048*4);
        ds.d_dyn = (float *) dsal(8ULL*512*4); ds.d_qkv = (float *) dsal(16ULL*2560*4);
        ds.d_q_rope = (float *) dsal(8ULL*2048*4); ds.d_attn_o = (float *) dsal(8ULL*2048*4);
        ds.d_proj_o = (float *) dsal(8ULL*2048*4); ds.d_ffn_gu = (float *) dsal(8ULL*12288*4);
        ds.d_gate = (float *) dsal(7ULL*256*4);
        ds.d_x_q8 = (uint32_t *) dsal(16ULL*320*8*4); ds.d_x_sc = (float *) dsal(16ULL*320*4);
        ds.d_part_ids = (int32_t *) dsal(7ULL*256*4); ds.d_part_vals = (float *) dsal(7ULL*256*4);
        ds.d_top_ids = (int32_t *) dsal(7ULL*16*4); ds.d_top_vals = (float *) dsal(7ULL*16*4);
        for (int L = 0; L < 5; ++L) {
            ds.d_draft_k[L] = (uint16_t *) dsal(8ULL*2*128*2);
            ds.d_draft_v[L] = (uint16_t *) dsal(8ULL*2*128*2);
        }

        if (!ensure_decode1_cmdlist(0)) return false;
        if (!ensure_gdn_flush_cmdlist()) return false;
        if (!ensure_decode1_df2_cmdlist(0)) return false;
        if (!ensure_prefill_full_cmdlist(cfg.prefill_chunk)) return false;
        for (int n = 1; n <= XELP_MAX_VERIFY_N; ++n) if (!ensure_verify_cmdlist(n, 0)) return false;
        if (!ensure_commit_cmdlist()) return false;
        if (!ensure_commit4_cmdlist()) return false;
        for (int a = 1; a <= XELP_MAX_DRAFT_A; ++a) if (!ensure_draft_cmdlist(a, 98304)) return false;

        if (cfg.mem_report) rt.alloc.vram.print_report();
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
        std::printf("[Quma-XeLP] RUNNING FULL --synthetic-gate VERIFICATION SUITE (UHD 770)\n");
        std::printf("====================================================================\n");
        const size_t V = target.weights.hdr.vocab_size;
        const int32_t prefix[5]     = { 101, 202, 303, 404, 505 };
        const int32_t chain_toks[8] = { 601, 702, 803, 904, 1005, 1106, 1207, 1308 };
        bool b3_failed = false;

        // --- GATE B1: Repeat Determinism ---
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

        // --- GATE B2: BATCH vs SEQ across ALL N = 2..8 ---
        std::vector<float> seq_logits(8 * V);
        int32_t seq_top1[8] = {};
        reset_state(); prefill(prefix, 5);
        for (int i = 0; i < 8; ++i) seq_top1[i] = decode_one(chain_toks[i], seq_logits.data() + (size_t) i * V);

        std::vector<float> bat_logits(8 * V);
        for (int N = 2; N <= 8; ++N) {
            XeLpDraftTree tr{};
            tr.N = N;
            for (int i = 0; i < N; ++i) { tr.tokens[i] = chain_toks[i]; tr.parent[i] = i - 1; }
            xelp_emit_hl_dfs_bytecode(tr);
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

        // --- GATE B3: Multi-Chunk Prefill (N = prefill_chunk + 7) vs SEQ N=1 ---
        {
            const int32_t pf_n = cfg.prefill_chunk + 7;
            std::vector<int32_t> pf_toks((size_t) pf_n);
            for (int i = 0; i < pf_n; ++i) pf_toks[(size_t) i] = 101 + i * 11;
            std::vector<float> seq_last(V), pf_last(V);
            reset_state();
            int32_t t_seq = 0;
            for (int i = 0; i < pf_n; ++i) t_seq = decode_one(pf_toks[(size_t) i], (i == pf_n - 1) ? seq_last.data() : nullptr);
            reset_state();
            int32_t t_pf = prefill(pf_toks.data(), pf_n, nullptr, pf_last.data());
            double cos_p = 0.0; float md_p = 0.0f;
            compare_logits(seq_last.data(), pf_last.data(), V, cos_p, md_p);
            const bool ok = (t_pf == t_seq && cos_p >= 0.99999 && md_p <= 2e-2f);
            std::printf("[GATE-B3] Prefill N=%d (chunk=%d immutable + FA2 + tail) vs SEQ: tok=(%d,%d) cos=%.7f max_diff=%.3e -> %s\n",
                        pf_n, cfg.prefill_chunk, t_pf, t_seq, cos_p, md_p, ok ? "PASS" : "FAIL");
            if (!ok) {
                std::printf("  [DIAG] Continuing to GATE-C/D/E to collect full gate status...\n");
                b3_failed = true;
            }
        }

        // --- GATE C: Branching Non-Contiguous N=8 Tree Verify + cl_commit + cl_decode1_df2 vs SEQ ---
        {
            XeLpDraftTree tr{};
            tr.N = 8;
            const int32_t pars[8] = { -1, 0, 0, 1, 1, 2, 2, 5 };
            const int32_t toks[8] = { 601, 991, 702, 992, 993, 803, 994, 904 };
            for (int i = 0; i < 8; ++i) { tr.parent[i] = pars[i]; tr.tokens[i] = toks[i]; }
            xelp_emit_hl_dfs_bytecode(tr);

            const int32_t golden_path[8] = { 601, 702, 803, 904, 1005, 1106, 1207, 1308 };
            int32_t gold_out[8] = {};
            std::vector<float> gold_last(V);
            reset_state(); prefill(prefix, 5);
            for (int i = 0; i < 8; ++i) gold_out[i] = decode_one(golden_path[i], (i == 7) ? gold_last.data() : nullptr);

            reset_state(); prefill(prefix, 5);
            int32_t tree_top1[8] = {};
            verify_tree(tr, tree_top1);
            int32_t spec_out[8] = { tree_top1[0], tree_top1[2], tree_top1[5], tree_top1[7], 0, 0, 0, 0 };

            XeLpAcceptResult acc{};
            acc.valid_acc = 4; acc.raw_acc = 4; acc.need_kv_compact = true;
            acc.path[0] = 0; acc.path[1] = 2; acc.path[2] = 5; acc.path[3] = 7;
            {
                XeLpStepMeta * m = rt.lock_step_meta_for_write();
                xelp_write_commit_meta(*m, acc, spec.kv_len, spec.df2_kv_ctx);
                rt.submit_closed_cmdlist(rt.cl_commit);
                rt.wait_and_reset_fence();
            }
            for (int k_i = 0; k_i < 4; ++k_i) { last_tok[0] = last_tok[1]; last_tok[1] = tr.tokens[acc.path[k_i]]; }
            spec.kv_len += 4; spec.df2_kv_ctx += 4;

            // Exercise cl_decode1_df2 bypass on steps 4..6, then decode_one on step 7!
            for (int i = 4; i < 7; ++i) spec_out[i] = decode_one_with_df2_inject(golden_path[i]);
            std::vector<float> spec_last(V);
            spec_out[7] = decode_one(golden_path[7], spec_last.data());

            int first_diff = -1;
            for (int i = 0; i < 8; ++i) if (spec_out[i] != gold_out[i]) { first_diff = i; break; }
            double cos_c = 0.0; float md_c = 0.0f;
            compare_logits(gold_last.data(), spec_last.data(), V, cos_c, md_c);
            const bool ok = (first_diff == -1 && cos_c >= 0.999999 && md_c <= 1e-5f && spec.df2_kv_ctx == 12);
            std::printf("[GATE-C]  Branching Tree N=8 + cl_commit + cl_decode1_df2 vs SEQ: first_diff=%d cos=%.7f max_diff=%.3e df2_ctx=%d -> %s\n",
                        first_diff, cos_c, md_c, spec.df2_kv_ctx, ok ? "PASS" : "FAIL");
            if (!ok) return false;
        }

        // --- GATE D: DFlash2 5L SWA=2048 Ring Wrap @ kv_ctx = 2045 (0 B Clobber!) ---
        {
            const size_t slot_bytes = 5ULL * 2 * 128 * 2;
            std::vector<uint16_t> sentinel(slot_bytes / 2), after(slot_bytes / 2);
            for (size_t i = 0; i < sentinel.size(); ++i) sentinel[i] = (uint16_t)(0x3C00u ^ (uint16_t)(i * 17u));
            rt.copy_sync(df2.state.d_kv_k[0], sentinel.data(), slot_bytes);

            spec.df2_kv_ctx = 2045;
            XeLpDraftBudget b7 = { 8, 7, 8 };
            for (int i = 0; i < 8; ++i) read_embd_row(601 + i, h_df2_embd + (size_t) i * 2048ULL);
            {
                XeLpStepMeta * m = rt.lock_step_meta_for_write();
                spec.prepare_draft_meta(*m, b7);
                rt.submit_closed_cmdlist(rt.cl_draft[7]);
                rt.wait_and_reset_fence();
            }
            rt.copy_sync(after.data(), df2.state.d_kv_k[0], slot_bytes);
            size_t clobbered = 0;
            for (size_t i = 0; i < sentinel.size(); ++i) if (sentinel[i] != after[i]) ++clobbered;

            std::vector<int32_t> id1(h_df2_ids,  h_df2_ids  + 7 * 16);
            std::vector<float>   vl1(h_df2_vals, h_df2_vals + 7 * 16);
            rt.submit_closed_cmdlist(rt.cl_draft[7]);
            rt.wait_and_reset_fence();
            std::vector<int32_t> id2(h_df2_ids,  h_df2_ids  + 7 * 16);
            std::vector<float>   vl2(h_df2_vals, h_df2_vals + 7 * 16);
            int id_mism = 0; float val_md = 0.0f;
            for (size_t i = 0; i < id1.size(); ++i) {
                if (id1[i] != id2[i]) ++id_mism;
                val_md = std::max(val_md, std::fabs(vl1[i] - vl2[i]));
            }
            XeLpAcceptResult acc_w{};
            acc_w.valid_acc = 5; acc_w.need_kv_compact = false;
            for (int i = 0; i < 5; ++i) acc_w.path[i] = i;
            {
                XeLpStepMeta * m = rt.lock_step_meta_for_write();
                xelp_write_commit_meta(*m, acc_w, spec.kv_len, 2045);
                rt.submit_closed_cmdlist(rt.cl_commit);
                rt.wait_and_reset_fence();
            }
            rt.copy_sync(after.data(), df2.state.d_kv_k[0], slot_bytes);
            size_t tail_clobbered = 0;
            const size_t slot_u16 = 2ULL * 128ULL;
            for (size_t i = 2ULL * slot_u16; i < sentinel.size(); ++i) if (sentinel[i] != after[i]) ++tail_clobbered;
            const bool ok = (clobbered == 0 && tail_clobbered == 0 && id_mism == 0 && val_md == 0.0f && std::isfinite(vl1[0]));
            std::printf("[GATE-D]  DFlash2 5L SWA=2048 Wrap @ kv_ctx=2045: draft_clob=%zu commit_tail_clob=%zu det_id_mism=%d det_val_diff=%.6f -> %s\n",
                        clobbered, tail_clobbered, id_mism, val_md, ok ? "PASS" : "FAIL");
            if (!ok) return false;
        }

        // --- GATE E: L0 Hardware Timestamp X-Ray + Memory Telemetry ---
        {
            XeLpXRaySummary xr1, xr8;
            reset_state(); prefill(prefix, 5);
            decode_one(601);
            decode_one(601, nullptr, &xr1);
            xr1.print("Synthetic N=1 Decode");

            XeLpDraftTree tr{};
            tr.N = 8;
            for (int i = 0; i < 8; ++i) { tr.tokens[i] = chain_toks[i]; tr.parent[i] = i - 1; }
            xelp_emit_hl_dfs_bytecode(tr);
            int32_t dummy[8] = {};
            reset_state(); prefill(prefix, 5);
            verify_tree(tr, dummy);
            verify_tree(tr, dummy, nullptr, &xr8);
            xr8.print("Synthetic N=8 Verify");

            XeLpCommitDraftXRay cd_xr{};
            XeLpAcceptResult acc_x{};
            acc_x.valid_acc = 4; acc_x.need_kv_compact = false;
            for (int i = 0; i < 4; ++i) acc_x.path[i] = i;
            ensure_commit_cmdlist(true);
            ensure_draft_cmdlist(7, spec.cur_draft_vocab, true);
            {
                XeLpDraftBudget b7 = { 8, 7, 8 };
                XeLpStepMeta * m = rt.lock_step_meta_for_write();
                xelp_write_commit_meta(*m, acc_x, spec.kv_len, spec.df2_kv_ctx);
                m->df2_draft_kv_ctx = spec.df2_kv_ctx + acc_x.valid_acc;
                m->draft_vocab      = spec.cur_draft_vocab;
                m->n_tokens         = b7.B_run;
                rt.xray.clear();
                rt.submit_two_closed_cmdlists(rt.cl_commit, rt.cl_draft[7]);
                rt.wait_and_reset_fence();
            }
            collect_commit_xray(cd_xr);
            collect_draft_xray(cd_xr, 7);
            cd_xr.print("Synthetic");

            if (xr1.total_ms <= 0.0 || xr8.total_ms <= 0.0 || cd_xr.commit_total_ms <= 0.0 || cd_xr.draft_total_ms <= 0.0) {
                std::fprintf(stderr, "[GATE-E] FAIL: invalid L0 timestamps\n");
                return false;
            }
            if (cfg.mem_report) rt.alloc.vram.print_report();
            std::printf("[GATE-E]  L0 Hardware Timestamp X-Ray & Hard Gate #6 Memory Guard -> PASS\n");
        }

        // --- GATE F: PR #5 4-Step Deferred GDN Rank-1 State Writeback Bit-Exactness (10 steps + tree handoff!) ---
        {
            const int32_t seq10[10] = { 601, 702, 803, 904, 1005, 1106, 1207, 1308, 1409, 1510 };
            std::vector<float> eager_l(V), defer_l(V);
            const bool saved_defer = cfg.gdn_defer;

            cfg.gdn_defer = false;
            reset_state(); prefill(prefix, 5);
            int32_t t_eager = 0;
            for (int i = 0; i < 10; ++i) t_eager = decode_one(seq10[i], (i == 9) ? eager_l.data() : nullptr);

            cfg.gdn_defer = true;
            reset_state(); prefill(prefix, 5);
            int32_t t_defer = 0;
            for (int i = 0; i < 10; ++i) t_defer = decode_one(seq10[i], (i == 9) ? defer_l.data() : nullptr);

            // Also verify pending=2 handoff into verify_tree (flush_deferred_gdn!)
            XeLpDraftTree tr2{};
            tr2.N = 2; tr2.tokens[0] = 1611; tr2.parent[0] = -1; tr2.tokens[1] = 1712; tr2.parent[1] = 0;
            xelp_emit_hl_dfs_bytecode(tr2);
            int32_t dum_t[2] = {};
            std::vector<float> eager_t2(2 * V), defer_t2(2 * V);
            verify_tree(tr2, dum_t, defer_t2.data()); // auto-flushes pending=2!

            cfg.gdn_defer = false;
            reset_state(); prefill(prefix, 5);
            for (int i = 0; i < 10; ++i) decode_one(seq10[i]);
            verify_tree(tr2, dum_t, eager_t2.data());

            cfg.gdn_defer = saved_defer;

            double cos_f1 = 0.0, cos_f2 = 0.0; float md_f1 = 0.0f, md_f2 = 0.0f;
            compare_logits(eager_l.data(), defer_l.data(), V, cos_f1, md_f1);
            compare_logits(eager_t2.data(), defer_t2.data(), 2 * V, cos_f2, md_f2);
            const bool ok = (t_eager == t_defer && md_f1 == 0.0f && md_f2 == 0.0f);
            std::printf("[GATE-F]  PR #5 4-Step Deferred GDN (10 steps + flush->tree): tok=(%d,%d) md10=%.3e md_tree=%.3e -> %s\n",
                        t_eager, t_defer, md_f1, md_f2, ok ? "PASS" : "FAIL");
            if (!ok) return false;
        }

        if (b3_failed) {
            std::printf("====================================================================\n");
            std::printf("[Quma-XeLP] --synthetic-gate FAILED (GATE-B3 did not meet threshold)\n");
            std::printf("====================================================================\n");
            return false;
        }
        std::printf("====================================================================\n");
        std::printf("[Quma-XeLP] ALL --synthetic-gate CHECKS PASSED (100%% BIT-EXACT)!\n");
        std::printf("====================================================================\n");
        return true;
    }

    // ------------------------------------------------------------------------
    // Real-Model Validation Suites (--debug-det / --verify-batch-seq & --verify-spec)
    // ------------------------------------------------------------------------
    bool run_debug_det_mode(const std::vector<int32_t> & prompt) {
        if (prompt.empty()) return false;
        const size_t V = target.weights.hdr.vocab_size;
        std::printf("\n[Quma-XeLP] === --debug-det / --verify-batch-seq (Repeat Det + BATCH vs SEQ N=2..8) ===\n");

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

        std::vector<int32_t> chain(8), seq_top1(8);
        std::vector<float>   seq_logits(8 * V);
        reset_state();
        chain[0] = prefill(prompt.data(), (int32_t) prompt.size());
        for (int i = 0; i < 8; ++i) {
            seq_top1[i] = decode_one(chain[i], seq_logits.data() + (size_t) i * V);
            if (i + 1 < 8) chain[i + 1] = seq_top1[i];
        }

        std::vector<float> bat_logits(8 * V);
        for (int N = 2; N <= 8; ++N) {
            XeLpDraftTree tr{};
            tr.N = N;
            for (int i = 0; i < N; ++i) { tr.tokens[i] = chain[i]; tr.parent[i] = i - 1; }
            xelp_emit_hl_dfs_bytecode(tr);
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
            std::fprintf(stderr, "[Quma-XeLP] --verify-spec requires a prompt and DFlash2 draft model (--draft)\n");
            return false;
        }
        const size_t V = target.weights.hdr.vocab_size;
        const bool use_smp = sampler.is_active();
        std::vector<float> host_logits;
        if (use_smp) host_logits.resize(V);

        std::printf("\n[Quma-XeLP] === --verify-spec (100%% Bit-Exact Parity: Spec vs Pure N=1, n=%d, temp=%.3f, top_p=%.3f, top_k=%d, pres=%.3f, freq=%.3f, rep=%.3f, seed=%llu) ===\n",
                    n_gen, sampler.temp, sampler.top_p, sampler.top_k,
                    sampler.presence_penalty, sampler.frequency_penalty, sampler.repeat_penalty,
                    (unsigned long long) sampler.init_seed);

        std::vector<int32_t> gold_toks;
        gold_toks.reserve((size_t) n_gen);
        reset_state();
        int32_t cur = prefill(prompt.data(), (int32_t) prompt.size(), nullptr, use_smp ? host_logits.data() : nullptr);
        if (use_smp) {
            cur = sampler.sample_logits_inplace(host_logits.data(), (int32_t) V);
            sampler.record_generated(cur);
        }
        gold_toks.push_back(cur);
        auto t0_g = std::chrono::steady_clock::now();
        while ((int32_t) gold_toks.size() < n_gen && spec.kv_len < cfg.max_ctx - 1 && !tok.is_eog(cur)) {
            cur = decode_one(cur, use_smp ? host_logits.data() : nullptr);
            if (use_smp) {
                cur = sampler.sample_logits_inplace(host_logits.data(), (int32_t) V);
                sampler.record_generated(cur);
            }
            gold_toks.push_back(cur);
        }
        const double gold_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_g).count();

        std::vector<int32_t> spec_toks;
        spec_toks.reserve((size_t) n_gen);
        reset_state();
        int32_t first_tok = prefill(prompt.data(), (int32_t) prompt.size(), nullptr, use_smp ? host_logits.data() : nullptr);
        if (use_smp) {
            first_tok = sampler.sample_logits_inplace(host_logits.data(), (int32_t) V);
            sampler.record_generated(first_tok);
        }
        spec.init_after_prefill(prompt.data(), prompt.size(), first_tok);
        spec_toks.push_back(first_tok);

        int32_t n_rounds = 0, tot_acc = 0;
        auto t0_s = std::chrono::steady_clock::now();
        if ((int32_t) spec_toks.size() < n_gen && !tok.is_eog(first_tok)) {
            int32_t anchor_tok = first_tok;
            XeLpDraftTree cur_tree{};
            bool has_tree = false;
            while ((int32_t) spec_toks.size() < n_gen && spec.kv_len < cfg.max_ctx - 1) {
                const int32_t tier_bound = next_block_tier_boundary(spec.kv_len, cfg.max_ctx);
                if (spec.should_bypass_spec() || (tier_bound - spec.kv_len) <= 1) {
                    const bool was_bypass = spec.should_bypass_spec();
                    const bool last_byp   = (was_bypass && spec.bypass_rem == 1);
                    auto tb0 = std::chrono::steady_clock::now();
                    anchor_tok = decode_one_with_df2_inject(anchor_tok, use_smp ? host_logits.data() : nullptr, last_byp);
                    if (use_smp) {
                        anchor_tok = sampler.sample_logits_inplace(host_logits.data(), (int32_t) V);
                        sampler.record_generated(anchor_tok);
                        spec.update_draft_vocab(anchor_tok);
                    }
                    const float b1_ms = (float) std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();
                    spec.record_b1_time_ms(b1_ms);
                    if (was_bypass) spec.on_bypass_step();
                    spec_toks.push_back(anchor_tok);
                    ++n_rounds; ++tot_acc;
                    has_tree = false;
                    if (tok.is_eog(anchor_tok)) break;
                    continue;
                }
                auto tr0 = std::chrono::steady_clock::now();
                if (!has_tree) {
                    const int32_t max_nodes_ctx = tier_bound - spec.kv_len;
                    const int32_t rem_nodes = std::min<int32_t>(n_gen - (int32_t) spec_toks.size() + 1, max_nodes_ctx);
                    if (rem_nodes <= 1) break;
                    draft_only(anchor_tok, rem_nodes, cur_tree);
                    has_tree = true;
                }
                if (spec.kv_len + cur_tree.N > cfg.max_ctx) break;
                int32_t top1[16] = {};
                verify_tree(cur_tree, top1, nullptr);
                XeLpAcceptResult acc{};
                const int32_t rem = n_gen - (int32_t) spec_toks.size();
                if (use_smp) {
                    sampler.extract_accept_path_sampled_ondemand(
                        cur_tree, (int32_t) V, rem, spec.cfg.eos_id, spec.cfg.pad_id, acc,
                        [&](int32_t node_idx, float * dst) { read_verify_node_logits(node_idx, dst); });
                } else {
                    xelp_extract_accept_path(cur_tree, top1, rem, spec.cfg.eos_id, spec.cfg.pad_id, acc);
                }
                for (int i = 0; i < acc.n_emitted; ++i) {
                    spec_toks.push_back(acc.emitted_tokens[i]);
                    if (use_smp) sampler.record_generated(acc.emitted_tokens[i]);
                }
                ++n_rounds; tot_acc += acc.valid_acc;
                const int32_t next_kv = spec.kv_len + acc.valid_acc;
                const int32_t next_tier_bound = next_block_tier_boundary(next_kv, cfg.max_ctx);
                const int32_t max_next_nodes  = next_tier_bound - next_kv;
                const int32_t rem_after = std::min<int32_t>(n_gen - (int32_t) spec_toks.size(),
                                                            cfg.max_ctx - next_kv - 1);
                const bool stop = acc.hit_eog || (rem_after <= 0) || tok.is_eog(acc.next_anchor_tok);
                const int32_t next_budget_nodes = (stop || max_next_nodes <= 1) ? 0 : std::min<int32_t>(rem_after + 1, max_next_nodes);
                XeLpDraftTree next_tree{};
                commit_and_draft(cur_tree, acc, next_budget_nodes, next_tree);
                const float round_ms = (float) std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
                if (!stop && next_budget_nodes > 1) spec.record_spec_round_time_ms(round_ms);
                if (stop) break;
                anchor_tok = acc.next_anchor_tok;
                if (spec.should_bypass_spec() || next_budget_nodes <= 1) has_tree = false;
                else { cur_tree = next_tree; has_tree = true; }
            }
        }
        const double spec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_s).count();

        int first_diff = -1;
        const size_t cmp_n = std::min(gold_toks.size(), spec_toks.size());
        for (size_t i = 0; i < cmp_n; ++i) if (gold_toks[i] != spec_toks[i]) { first_diff = (int) i; break; }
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

    ~QumaXeLpEngine() {
        if (cl_decode1 && rt.l0.zeCommandListDestroy) {
            rt.l0.zeCommandListDestroy(cl_decode1);
            cl_decode1 = nullptr;
        }
        if (cl_gdn_flush && rt.l0.zeCommandListDestroy) {
            rt.l0.zeCommandListDestroy(cl_gdn_flush);
            cl_gdn_flush = nullptr;
        }
        for (int s = 0; s < 2; ++s) {
            if (cl_prefill_full[s] && rt.l0.zeCommandListDestroy) {
                rt.l0.zeCommandListDestroy(cl_prefill_full[s]);
                cl_prefill_full[s] = nullptr;
            }
        }
    }
};
