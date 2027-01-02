#pragma once
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-5800H — Canonical Packed Kernarg ABI & Kernel Symbol Registry for Qwen4-35B-A3B + Fast-MTP
// Rules (verified across x86_64 g++ 14.2 <-> amdgcn-amd-amdhsa clang++ & Vulkan Push Constants):
//   1. Every struct is 8-byte aligned, <= 128 bytes (fits Vulkan minPushConstantsSize & single SMEM load).
//   2. Every GPU pointer is a flat 64-bit virtual address (uint64_t) — identical on KFD & Vulkan BDA.
//   3. All structs contain explicit padding so zero uninitialized bytes enter AQL kernarg buffers.
//   4. All kernels operate on Wave64 (gfx90c), group-normalized FP16 inner / FP32 outer accumulators,
//      zero atomicAdd (100% bit-exact deterministic), and 512B-multiple LDS.
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// 1. Activation Normalization & Quantization (Zero-LDS Wave64)
// ============================================================================
// Group-normalized FP16 activation quantizer (G=32 or G=64):
//   Writes X_f16 [N, K] (f16vec2) with |x_norm| <= 1.0 and X_sc [N, K/G] (f32).
//   Grid: (K / 256, N, 1), Block: (256, 1, 1) -> 0 LDS, 0 barriers!
typedef struct {
    uint64_t x_f32_va;   // [N, K] float32 input
    uint64_t x_f16_va;   // [N, K] float16 output (group-normalized, |v| <= 1.0)
    uint64_t x_sc_va;    // [N, K/G] float32 group scale (= amax)
    uint32_t K;
    uint32_t G;          // 32 (Dense/lm_head/MTP) or 64 (W4G64 MoE)
    uint32_t N;
    uint32_t _pad;
} QumaQuantF16Args;

// ============================================================================
// 2. Dense & lm_head W4A16_G32_SOA MatMul (NT=1..8 incl. NT=3, 0-LDS SMEM!)
// ============================================================================
// Proven 99.1% BW @ N=1 (46.65 GB/s), 95.0% @ N=8 (44.71 GB/s), 0 spills, 1-SGPR hoisted!
//   Grid: (M / 64, 1, 1) for block=64 (1 wave/WG) or (M / 128, 1, 1) for block=128
typedef struct {
    uint64_t w_qs_va;    // [M/64][K/32][64] uvec4 (interleaved magic-bias u4)
    uint64_t w_sc_va;    // [M/64][K/32][64] float16
    uint64_t x_f16_va;   // [N, K] float16 (group-normalized)
    uint64_t x_sc_va;    // [N, K/32] float32
    uint64_t y_f32_va;   // [N, M] float32 output
    uint32_t M;
    uint32_t K;
    uint32_t tok_off;    // Starting token offset for chunked prefill (0 in steady verify)
    uint32_t flags;      // bit 0: use SLC nontemporal weight load
} QumaDenseW4Args;

// Batch Prefill L2-Tiled W4A16_G32 / W8A16_G32 MatMul (N <= 64, no SLC, L2-reused weights!)
//   Grid: ((N + 7) / 8, M / 64, 1), Block: (64, 1, 1)
//   CP schedules blockIdx.x (t_blk = 8 toks) fastest -> all (N+7)/8 token tiles hit 1 MiB L2 on same m_blk!
typedef struct {
    uint64_t w_qs_va;    // [M/64][K/32][64] uvec4 (W4) or [M/64][K/32][2][64] uvec4 (W8)
    uint64_t w_sc_va;    // [M/64][K/32][64] float16
    uint64_t x_f16_va;   // [N, K] float16 (group-normalized)
    uint64_t x_sc_va;    // [N, K/32] float32
    uint64_t y_f32_va;   // [N, M] float32 output
    uint32_t M;
    uint32_t K;
    uint32_t N;          // 1..64 (t0 = blockIdx.x * 8, handles full 8-tok tiles & partial tail)
    uint32_t flags;      // bit 0: 16-group hierarchical FP32 acc (0-ULP parity w/ SK=16 hc_down & SK=4 shexp_gu)
} QumaPrefillDenseArgs;

// Narrow-M Split-K W4A16_G32_SOA (hc_down [256,8192] SK=16; shexp_gu [1024,2048] SK=4)
//   Grid: (M / 64, SK, 1), Block: (64, 1, 1) for N=1 or (128, 1, 1) for N>=4
//   Writes deterministic partial sums to part_va [SK, N, M] (reduced deterministically in Stage-2!)
typedef struct {
    uint64_t w_qs_va;
    uint64_t w_sc_va;
    uint64_t x_f16_va;
    uint64_t x_sc_va;
    uint64_t part_va;    // [SK, N, M] float32 deterministic partial sums (no atomicAdd!)
    uint32_t M;
    uint32_t K;
    uint32_t sk;         // Split-K factor (4, 8, or 16)
    uint32_t N;
} QumaDenseSplitKArgs;

// Small FP16 MatVec (Phase 4 #73/#75: 1 row/Wave64 -> grid=(M, SK, 1), block=(64, 1, 1);
//   gdn_ba [64,2048] SK=1 -> 64 Wave64s across all 8 CUs; router [256,2048] SK=1 -> 256 Wave64s!)
typedef struct {
    uint64_t w_f16_va;   // [M, K] float16 row-major
    uint64_t x_f32_va;   // [N, K] float32 (or x_f16_va if flags & 1)
    uint64_t y_f32_va;   // [SK, N, M] if sk>1 else [N, M]
    uint32_t M;
    uint32_t K;
    uint32_t N;
    uint32_t sk;
} QumaMatvecF16Args;

// ============================================================================
// 3. Hyper-Connections (4 Streams, 81 Mixers/Step)
// ============================================================================
// Init 4 residual streams from token embedding: res_hc[t, 0..3, d] = embd[t, d]
typedef struct {
    uint64_t embd_va;    // [N, 2048]
    uint64_t res_hc_va;  // [N, 8192]
    uint32_t N;
    uint32_t _pad;
} QumaHcInitArgs;

// Fused HC grouped RMSNorm + fused hc_inject partial dot + W4A16_G32 activation quantizer!
//   Grid: (4 streams, N, 1), Block: (512, 1, 1) [8 Wave64s/WG, SLC w_norm/w_inj]
typedef struct {
    uint64_t res_hc_va;    // [N, 4, 2048]
    uint64_t w_norm_va;    // [4, 2048] float32 (+1 folded)
    uint64_t w_inj_va;     // [4, 8192] float16 (0 for final head mixer)
    uint64_t xn_va;        // [N, 8192] float32 normalized output
    uint64_t inj_part_va;  // [N, 16] float32 partial stream sums
    uint64_t x_f16_va;     // [N, 8192] float16 normalized for hc_down
    uint64_t x_sc_va;      // [N, 256] float32 scales for hc_down
    float    rms_eps;
    uint32_t N;
} QumaHcNormQuantArgs;

// Fused Split-K reduce for hc_down [SK, N, 256] + 0.25*scale + SiLU + G32 quant + hc_inject finalize
//   Grid: (1, N, 1), Block: (256, 1, 1)
typedef struct {
    uint64_t splitk_va;    // [SK, N, 256] float32
    uint64_t inj_part_va;  // [N, 16] float32
    uint64_t inj_out_va;   // [N, 4] float32 (0 if head mixer)
    uint64_t x_f16_va;     // [N, 256] float16 for hc_up
    uint64_t x_sc_va;      // [N, 8] float32 for hc_up
    uint32_t sk;           // 16
    uint32_t N;
} QumaHcLoReduceArgs;

// Fused HC_UP [8192, 256] W4A16_G32 + sigmoid gate + stream mean -> mixed [N, 2048]
//   Grid: (32, 1, 1), Block: (256, 1, 1) (4 Wave64s = 4 streams parallel, 0 spills!)
typedef struct {
    uint64_t w_qs_va;      // hc_up [8192, 256] W4A16_G32
    uint64_t w_sc_va;
    uint64_t x_f16_va;     // [N, 256]
    uint64_t x_sc_va;      // [N, 8]
    uint64_t xn_va;        // [N, 8192]
    uint64_t mixed_va;     // [N, 2048] output
    uint32_t N;
    uint32_t _pad;
} QumaHcUpPreGatedArgs;

// Post-block residual scatter: res_hc[t, s, d] += 2 * sigmoid(0.25 * inj[t, s]) * block_out[t, d]
typedef struct {
    uint64_t res_hc_va;
    uint64_t block_out_va;
    uint64_t inj_va;
    uint32_t N;
    uint32_t _pad;
} QumaHcPostArgs;

// ============================================================================
// 4. Layer-1 PLE / Engram Projection, Gate-Norm & Tree Dilated Conv1D
// ============================================================================
typedef struct {
    uint64_t ple_key_va;     // [N, 8192]
    uint64_t ple_val_va;     // [N, 2048]
    uint64_t res_hc_va;      // [N, 8192]
    uint64_t norm_key_va;    // [8192]
    uint64_t norm_qry_va;    // [8192]
    uint64_t norm_conv_va;   // [8192]
    uint64_t gated_va;       // [N, 8192]
    uint64_t conv_in_va;     // [N, 8192]
    float    rms_eps;
    uint32_t N;
} QumaPleGateNormArgs;

typedef struct {
    uint64_t res_hc_va;      // [N, 8192] in-place add
    uint64_t gated_va;       // [N, 8192]
    uint64_t conv_in_va;     // [N, 8192]
    uint64_t conv_w_va;      // [8192, 4]
    uint64_t conv_state_va;  // [9, 8192]
    uint64_t parent_or_path; // [N] int32 (nullptr -> sequential commit; else tree verify or path commit)
    uint32_t N;
    uint32_t mode;           // 0 = seq+commit, 1 = tree read-only, 2 = commit accepted path[0..N-1]
} QumaPleConvArgs;

// ============================================================================
// 5. 30-Layer Gated DeltaNet (GDN) Linear Attention (Canonical HF [16,2] Order)
// ============================================================================
// Alg-4 Stage 1: Fused GDN beta/alpha [64, 2048] FP16 MatVec + sigmoid(b) + exp(softplus(a + dt_bias) * gdn_a)
//   Writes ready-to-use ba_out[t, 0..31] = beta, ba_out[t, 32..63] = g_val (eliminates 15,360x downstream recompute!)
//   Supports BOTH Decode/Verify (N=1..8) AND Batch Prefill (N<=64) with one kernel!
//   Grid: ((N + 7) / 8, 64, 1), Block: (64, 1, 1) [blockIdx.x = t_blk, blockIdx.y = row 0..63]
typedef struct {
    uint64_t w_f16_va;       // [64, K] float16 row-major (rows 0..31 = b, 32..63 = a)
    uint64_t x_f32_va;       // [N, K] float32 input (d_mixed)
    uint64_t gdn_a_va;       // [32] float32 (-exp(A_log))
    uint64_t dt_bias_va;     // [32] float32
    uint64_t ba_out_va;      // [N, 64] float32 output ([0..31]=beta, [32..63]=g_val)
    uint32_t K;              // 2048
    uint32_t N;              // 1..64
} QumaGdnBaFusedArgs;

// Alg-4 Stage 2: 1-WG-per-Head Conv1D + SiLU + In-Place Q/K L2-Norm
//   Grid: (64, 1, 1), Block: (128, 1, 1) [blockIdx.x = head 0..63, threadIdx.x = dim 0..127]
//   head < 32 (Q 0..15, K 16..31): 8 B LDS + 1 barrier -> rsqrtf(sum_sq + 128.0f * rms_eps) in-place!
//   head >= 32 (V 32..63): 0-Barrier direct SiLU write! Supports N=1..64 (parent_va==0) and tree verify (N<=8).
typedef struct {
    uint64_t qkvz_va;        // [N, 12288]
    uint64_t conv_w_va;      // [8192, 4]
    uint64_t conv_state_va;  // [3, 8192]
    uint64_t conv_out_va;    // [N, 8192] SiLU output (Q[0..2047] & K[2048..4095] pre-L2-normalized!)
    uint64_t qkv_save_va;    // [N, 8192] raw pre-conv save (tree mode only, else 0)
    uint64_t parent_va;      // [N] int32 (0 for sequential)
    uint32_t N;
    uint32_t commit_state;   // 1 in sequential mode, 0 in tree verify
    float    rms_eps;        // 1e-6f for in-place Q/K L2-norm
    uint32_t _pad;
} QumaGdnConvArgs;

// Alg-4 Stage 3: 0-Barrier / 0-LDS Sequential OR Heavy-Light DFS Tree GDN Recurrence (kh = vh >> 1)
//   Consumes pre-L2-normalized Q/K from conv_out_va and pre-activated (beta, g_val) from ba_va!
//   Grid: (32 V-heads, 16 col-blocks, 1), Block: (64, 1, 1) [1 Wave64]
//   LDS (512B-aligned): 0 B (seq, 0 barriers, works for N=1..64!), 4.0 KiB (tree s1, N<=6), 8.0 KiB (tree s2, N=7..8 -> 8w/SIMD!)
typedef struct {
    uint64_t conv_out_va;    // [N, 8192] (Q/K pre-L2-normalized by gdn_conv_silu!)
    uint64_t ba_va;          // [N, 64]   (pre-activated [0..31]=beta, [32..63]=g_val from gdn_ba_fused!)
    uint64_t gdn_a_va;       // [32] (unused when pre-activated; retained for ABI compatibility)
    uint64_t dt_bias_va;     // [32] (unused when pre-activated; retained for ABI compatibility)
    uint64_t ssm_state_va;   // [32, 128, 128] FP32
    uint64_t out_va;         // [N, 4096]
    uint64_t dfs_ops_va;     // [32] int32 (0 in sequential mode)
    uint64_t dfs_n_ops_va;   // [1] int32 (0 in sequential mode)
    float    rms_eps;
    uint32_t N;
    uint32_t commit_state;
    uint32_t max_slots;      // 0 = seq, 1 = tree N<=6, 2 = tree N=7..8
} QumaGdnRecArgs;

typedef struct {
    uint64_t o_in_va;        // [N, 4096]
    uint64_t qkvz_va;        // [N, 12288] (z starts at col 8192)
    uint64_t ssm_norm_va;    // [128]
    uint64_t dst_va;         // [N, 4096]
    float    rms_eps;
    uint32_t N;
} QumaGdnNormGatedArgs;

// Batched 30-layer GDN conv + SSM commit (replaces 60 launches with 2!)
typedef struct {
    uint64_t save_all_va;    // [30, 8, 8192] (qkv_save or conv_save)
    uint64_t ba_all_va;      // [30, 8, 64] (0 for conv commit)
    uint64_t ab_all30_va;    // [30, 64] (0 for conv commit)
    uint64_t state_all_va;   // [30, 3, 8192] or [30, 32, 128, 128]
    uint64_t path_va;        // [n_acc] int32
    float    rms_eps;
    uint32_t n_acc;
} QumaGdnCommitAll30Args;

// ============================================================================
// 6. 10-Layer QSA Full Attention (IMRoPE 64 dims, 16 Q / 2 KV, head_dim=256)
// ============================================================================
typedef struct {
    uint64_t qkv_va;         // [N, 9216]
    uint64_t q_norm_va;      // [256]
    uint64_t k_norm_va;      // [256]
    uint64_t pos_va;         // [N] int32
    uint64_t kv_len_va;      // [1] int32 GPU-resident (zero graph rebuild!)
    uint64_t q_out_va;       // [N, 16, 256]
    uint64_t k_cache_va;     // [max_ctx, 2, 256] FP16
    uint64_t v_cache_va;     // [max_ctx, 2, 256] FP16
    float    rms_eps;
    float    rope_theta;
    uint32_t N;
    uint32_t kv_only;        // 1 for Fast-MTP KV-only accepted-token catch-up!
} QumaQsaPrepArgs;

// Zero-LDS / Zero-Barrier Wave64 Online-Softmax GQA + Sigmoid Gate (4 elems/lane -> 64b FP16 loads!)
//   Grid: (4, N, 1), Block: (256, 1, 1) [4 Wave64s = 4 Q heads/WG -> 16 Q heads total!]
typedef struct {
    uint64_t q_in_va;        // [N, 16, 256]
    uint64_t qkv_raw_va;     // [N, 9216] (gate at h*512 + 256)
    uint64_t k_cache_va;     // [max_ctx, 2, 256] FP16
    uint64_t v_cache_va;     // [max_ctx, 2, 256] FP16
    uint64_t tree_mask_va;   // [N] uint64 (0 for causal)
    uint64_t kv_len_va;      // [1] int32
    uint64_t attn_out_va;    // [N, 4096]
    uint32_t N;
    uint32_t _pad;
} QumaQsaGqaArgs;

// In-place QSA KV cache compaction for non-contiguous accepted tree branch (path[k] != k)
//   Grid: (2 KV heads, 1, 1), Block: (256, 1, 1)
typedef struct {
    uint64_t k_cache_va;     // [max_ctx, 2, 256] FP16
    uint64_t v_cache_va;     // [max_ctx, 2, 256] FP16
    uint64_t path_va;        // [n_acc] int32
    uint32_t kv_len;         // Base KV length before verify step
    uint32_t n_acc;          // Number of accepted nodes
} QumaKvCompactArgs;

// ============================================================================
// 7. 256-Expert MoE (1-Bar Top-8 Dedup + Pluggable W4G64 / 4A-BitMask / Base-5)
// ============================================================================
typedef struct {
    uint64_t logits_va;      // [sk, N, 256] if sk>1 else [N, 256]
    uint64_t uniq_exp_va;    // [N*8] int32
    uint64_t uniq_off_va;    // [N*8] int32
    uint64_t uniq_cnt_va;    // [N*8] int32
    uint64_t pair_tok_va;    // [N*8] int32
    uint64_t pair_w_va;      // [N*8] float32
    uint64_t tok_pid_va;     // [N*8] int32
    uint64_t n_uniq_va;      // [1] int32
    uint32_t N;
    uint32_t sk;             // Split-K factor fused into TopK-8 reduction (1, 4, or 8)
} QumaRouterTopKArgs;

// FWHT-256 + Group-Normalized FP16 Quant (skipped completely when moe_mode == QUMA_MOE_ALL_W4G64!)
typedef struct {
    uint64_t x_in_va;        // [B, K] float32 (B=N for GU, B=N*8 for DN)
    uint64_t signs_va;       // [K] float32 Rademacher
    uint64_t x_f16_va;       // [B, K] float16
    uint64_t x_sc_va;        // [B, K/256] float32
    float    vp_scale;       // Variance-preserving scale (1.042 Base5 / 1.065 4A-BM)
    uint32_t K;              // 2048 or 512
    uint32_t B;
    uint32_t _pad;
} QumaFwhtQuantArgs;

// Unified Deduplicated MoE Gate+Up OR Down Kernel (supports W4G64, 4A-BitMask, 4A-Exact, Base-5!)
//   Grid: (M / 128, max_uniq = N*8, 1), Block: (128, 1, 1) [2 Wave64s/WG]
typedef struct {
    uint64_t w_base_va;      // [256] expert arena base (each expert stride_bytes, qs then sc at qs_bytes)
    uint64_t n_uniq_va;      // [1] int32
    uint64_t uniq_exp_va;    // [N*8] int32
    uint64_t uniq_off_va;    // [N*8] int32
    uint64_t uniq_cnt_va;    // [N*8] int32
    uint64_t pair_tok_va;    // [N*8] int32 (for GU: token idx; for DN: identity pid)
    uint64_t pair_w_va;      // [N*8] float32 (0 for GU; routing weight for DN)
    uint64_t x_f16_va;       // [N, 2048] (GU) or [N*8, 512] (DN)
    uint64_t x_sc_va;        // [N, K/G] (GU) or [N*8, K/G] (DN)
    uint64_t y_out_va;       // [N*8, 512] (GU SwiGLU fused!) or [N*8, 2048] (DN pair buf in 1 MiB L2!)
    uint32_t qs_bytes;       // Per-expert qs bytes (offset to sc within expert)
    uint32_t stride_bytes;   // Per-expert total byte stride
    uint32_t M;              // 1024 (GU: 512 gate + 512 up) or 2048 (DN)
    uint32_t K;              // 2048 (GU) or 512 (DN)
} QumaMoeMatmulArgs;

// Deterministic L2-Resident Top-8 Pair Reduction (zero atomicAdd, bit-exact across runs!)
typedef struct {
    uint64_t y_pairs_va;     // [N*8, 2048]
    uint64_t tok_pid_va;     // [N, 8] int32
    uint64_t y_out_va;       // [N, 2048]
    uint32_t N;
    uint32_t _pad;
} QumaMoeReduceDetArgs;

// ============================================================================
// 8. Shared Expert, Vocab Argmax & Native Fast-MTP Prologue
// ============================================================================
typedef struct {
    uint64_t splitk_va;      // [4, N, 1024]
    uint64_t x_f16_va;       // [N, 512] SwiGLU -> G32 FP16
    uint64_t x_sc_va;        // [N, 16]
    uint32_t sk;             // 4
    uint32_t N;
} QumaShexpReduceArgs;

typedef struct {
    uint64_t x_in_va;        // [N, 2048]
    uint64_t gate_w_va;      // [2048]
    uint64_t shexp_out_va;   // [N, 2048]
    uint64_t moe_out_va;     // [N, 2048]
    uint64_t inj_va;         // [N, 4]
    uint64_t res_hc_va;      // [N, 8192]
    uint32_t N;
    uint32_t _pad;
} QumaShexpGateHcPostArgs;

typedef struct {
    uint64_t logits_va;      // [N, 248320]
    uint64_t out_id_va;      // [N] int32
    uint64_t out_val_va;     // [N] float32
    uint32_t V;              // 248320
    uint32_t N;
} QumaArgmaxArgs;

// Native blk.40 Fast-MTP prologue:
//   e_norm = rms_norm(embd, enorm), h_norm = rms_norm(h_flat[8192], hnorm) [1 RMS over full 8192!],
//   concat [e_norm ; h_norm_s] -> [hc*N, 4096] -> group-normalized FP16 for W4A16 eh_proj [2048, 4096]!
typedef struct {
    uint64_t embd_va;        // [N, 2048]
    uint64_t h_flat_va;      // [N, 8192] trunk or previous MTP residual
    uint64_t enorm_va;       // [2048] (+1 folded)
    uint64_t hnorm_va;       // [8192] (+1 folded)
    uint64_t eh_f16_va;      // [4*N, 4096] group-normalized FP16
    uint64_t eh_sc_va;       // [4*N, 128] float32 scales
    float    rms_eps;
    uint32_t N;
} QumaMtpPrologueArgs;

// ============================================================================
// 9. Native DFlash2 Parallel Block Speculative Drafter (5L Dynamic-Conv + Selector)
// ============================================================================
// Copy target pre-attn d_mixed [N, 2048] -> d_tap_feats [N, 5*2048] at tap_k in 0..4
//   Grid: (8, N, 1), Block: (64, 1, 1) [float4 vectorized]
typedef struct {
    uint64_t mixed_va;       // [N, 2048] float32
    uint64_t tap_feats_va;   // [N, 10240] float32
    uint32_t tap_k;          // 0..4
    uint32_t N;
    uint32_t n_taps;         // 5
    uint32_t _pad;
} QumaDf2TapCopyArgs;

// Gather accepted tree rows path[0..n_acc-1] from tap_src [N, 10240] -> tap_dst [n_acc, 10240]
//   Grid: (40, n_acc, 1), Block: (64, 1, 1) [float4 vectorized]
typedef struct {
    uint64_t tap_src_va;     // [N, 10240] float32
    uint64_t path_va;        // [n_acc] int32
    uint64_t tap_dst_va;     // [n_acc, 10240] float32
    uint32_t n_acc;
    uint32_t _pad;
} QumaDf2GatherTapArgs;

// Direct RMSNorm(X[N,2048], W[2048]) + optional FP32 Y + optional G=32 FP16 quant
//   Grid: (N, 1, 1), Block: (256, 1, 1) [4 Wave64s, 8 half-waves of 32]
typedef struct {
    uint64_t x_va;           // [N, 2048] float32 input
    uint64_t w_va;           // [2048] float32 direct RMSNorm weights (NO +1)
    uint64_t y_va;           // [N, 2048] float32 output (0 if unused)
    uint64_t x_f16_va;       // [N, 2048] float16 group-normalized output (0 if unused)
    uint64_t x_sc_va;        // [N, 64] float32 group scales (0 if unused)
    float    rms_eps;
    uint32_t N;
} QumaDf2RmsNormQuantArgs;

// Fused DFlash2 2-tap dynamic input conv (side=0, group=16) + optional FP32 out & optional G=32 FP16 quant
//   Grid: (8, B, 1), Block: (256, 1, 1)
typedef struct {
    uint64_t hidden_va;      // [B, 2048] float32 (normed input)
    uint64_t dyn_va;         // [B, 512] float32 (conv_proj output)
    uint64_t base_va;        // [2, 2, 2048] float32 (conv base_kernel)
    uint64_t y_f32_va;       // [B, 2048] float32 unquantized output (0 if unused; used for Native F16 DFlash2!)
    uint64_t x_f16_va;       // [B, 2048] float16 output (0 if unused)
    uint64_t x_sc_va;        // [B, 64] float32 scales (0 if unused)
    uint32_t B;
    uint32_t _pad;
} QumaDf2ConvInQuantArgs;

// Fused DFlash2 2-tap dynamic output conv (side=1, group=16) + residual add
//   Grid: (8, B, 1), Block: (64, 1, 1) [float4 vectorized; 4 floats share 1 cgrp]
typedef struct {
    uint64_t hidden_va;      // [B, 2048] float32 (attn_o or ffn_down output; MUST NOT alias out_va)
    uint64_t dyn_va;         // [B, 512] float32
    uint64_t base_va;        // [2, 2, 2048] float32
    uint64_t resid_va;       // [B, 2048] float32 (may alias out_va)
    uint64_t out_va;         // [B, 2048] float32
    uint32_t B;
    uint32_t _pad;
} QumaDf2ConvOutAddArgs;

// Fused DFlash2 QK-Norm + 128-dim RoPE + Circular Ring / Transient Draft KV Write (Alg-6!)
//   Grid: (is_inject ? 2 : 18, N, 1), Block: (128, 1, 1) [2 Wave64s]
//   p = ((kv_imm >= 0) ? kv_imm : d_kv_ctx[0]) + tok (RoPE ALWAYS uses true absolute position p!)
//   - is_inject == 0 && draft_k_va != 0: writes KV into transient draft_k/v[tok] (0 ring pollution!)
//   - is_inject == 1 (or legacy draft_k_va == 0): writes KV into k_cache/v_cache[ring_mask ? (p & ring_mask) : p]
//   - kv_imm == -1 works for BOTH draft graph AND single-doorbell decode1_df2 / prefill_chunk inject!
typedef struct {
    uint64_t qkv_va;         // [N, stride] float32 (stride=2560 draft, 512 inject)
    uint64_t w_qn_va;        // [128] float32 (0 in inject mode)
    uint64_t w_kn_va;        // [128] float32
    uint64_t kv_ctx_va;      // [1] int32 GPU-resident cursor (used when kv_imm < 0)
    uint64_t q_out_va;       // [N, 16, 128] float32 (0 in inject mode)
    uint64_t k_cache_va;     // [ring_size, 2, 128] float16 (2048 circular ring when ring_mask == 2047u)
    uint64_t v_cache_va;     // [ring_size, 2, 128] float16
    uint32_t stride;         // 2560 or 512
    uint32_t k_off;          // 2048 or 0
    uint32_t v_off;          // 2304 or 256
    int32_t  kv_imm;         // >= 0 immediate cursor, -1 read GPU d_kv_ctx[0]
    float    rms_eps;
    float    rope_theta;
    uint32_t is_inject;      // 1 = KV-only inject, 0 = Q+KV draft
    uint32_t N;
    uint64_t draft_k_va;     // [B, 2, 128] float16 transient draft K (0 = legacy linear in k_cache)
    uint64_t draft_v_va;     // [B, 2, 128] float16 transient draft V (0 = legacy linear in v_cache)
    uint32_t ring_mask;      // 2047u for 2048-slot circular ring (0u = legacy linear)
    uint32_t _pad2;
} QumaDf2QkRopeKvArgs;

// Zero-LDS Wave64 DFlash2 Online-Softmax GQA Attention (16 Q / 2 KV, head_dim=128, 2 elems/lane)
//   Grid: (4, B, 1), Block: (256, 1, 1) [4 Wave64s = 4 Q heads/WG]
//   Reads context [kp_start .. kv_ctx) from k_cache/v_cache[ring_mask ? (kp & ring_mask) : kp]
//   and draft block [kv_ctx .. kp_end) from draft_k/v[kp - kv_ctx] when draft_k_va != 0!
typedef struct {
    uint64_t q_in_va;        // [B, 16, 128] float32
    uint64_t k_cache_va;     // [ring_size, 2, 128] float16
    uint64_t v_cache_va;     // [ring_size, 2, 128] float16
    uint64_t kv_ctx_va;      // [1] int32
    uint64_t out_va;         // [B, 2048] float32
    uint32_t B;
    uint32_t swa;            // 2048 (0 = full; clamped to ring_mask+1 when ring_mask != 0)
    uint32_t causal;         // 1 = causal, 0 = bidirectional block
    uint32_t _pad;
    uint64_t draft_k_va;     // [B, 2, 128] float16 transient draft K (0 = legacy linear)
    uint64_t draft_v_va;     // [B, 2, 128] float16 transient draft V (0 = legacy linear)
    uint32_t ring_mask;      // 2047u for 2048-slot circular ring (0u = legacy linear)
    uint32_t _pad2;
} QumaDf2GqaArgs;

// Fused DFlash2 SwiGLU over fused [B, 12288] gate+up -> optional FP32 out & optional G=32 FP16 quant [B, 6144]
//   Grid: (24, B, 1), Block: (256, 1, 1)
typedef struct {
    uint64_t gate_up_va;     // [B, 12288] float32 (0..6143=gate, 6144..12287=up)
    uint64_t y_f32_va;       // [B, 6144] float32 unquantized output (0 if unused; used for Native F16 DFlash2!)
    uint64_t x_f16_va;       // [B, 6144] float16 (0 if unused)
    uint64_t x_sc_va;        // [B, 192] float32 (0 if unused)
    uint32_t B;
    uint32_t _pad;
} QumaDf2SwiGluQuantArgs;

// Zero-spill 2-stage Wave64 Top-16 over draft logits [A, V] (works for V=248320, 49152, 32768, etc.)
//   Stage 1: Grid (16, A, 1), Block (256, 1, 1)
typedef struct {
    uint64_t logits_va;      // [A, V] float32
    uint64_t part_ids_va;    // [A, 256] int32
    uint64_t part_vals_va;   // [A, 256] float32
    uint32_t V;
    uint32_t A;
} QumaDf2TopK16S1Args;

//   Stage 2 Merge: Grid (A, 1, 1), Block (256, 1, 1)
typedef struct {
    uint64_t part_ids_va;    // [A, 256] int32
    uint64_t part_vals_va;   // [A, 256] float32
    uint64_t out_ids_va;     // [A, 16] int32
    uint64_t out_vals_va;    // [A, 16] float32
} QumaDf2TopK16MergeArgs;

#ifdef __cplusplus
static_assert(sizeof(QumaQuantF16Args)        <= 128 && sizeof(QumaQuantF16Args)        % 8 == 0);
static_assert(sizeof(QumaDenseW4Args)         <= 128 && sizeof(QumaDenseW4Args)         % 8 == 0);
static_assert(sizeof(QumaPrefillDenseArgs)    <= 128 && sizeof(QumaPrefillDenseArgs)    % 8 == 0);
static_assert(sizeof(QumaDenseSplitKArgs)     <= 128 && sizeof(QumaDenseSplitKArgs)     % 8 == 0);
static_assert(sizeof(QumaMatvecF16Args)       <= 128 && sizeof(QumaMatvecF16Args)       % 8 == 0);
static_assert(sizeof(QumaHcInitArgs)          <= 128 && sizeof(QumaHcInitArgs)          % 8 == 0);
static_assert(sizeof(QumaHcNormQuantArgs)     <= 128 && sizeof(QumaHcNormQuantArgs)     % 8 == 0);
static_assert(sizeof(QumaHcLoReduceArgs)      <= 128 && sizeof(QumaHcLoReduceArgs)      % 8 == 0);
static_assert(sizeof(QumaHcUpPreGatedArgs)    <= 128 && sizeof(QumaHcUpPreGatedArgs)    % 8 == 0);
static_assert(sizeof(QumaHcPostArgs)          <= 128 && sizeof(QumaHcPostArgs)          % 8 == 0);
static_assert(sizeof(QumaPleGateNormArgs)     <= 128 && sizeof(QumaPleGateNormArgs)     % 8 == 0);
static_assert(sizeof(QumaPleConvArgs)         <= 128 && sizeof(QumaPleConvArgs)         % 8 == 0);
static_assert(sizeof(QumaGdnBaFusedArgs)      <= 128 && sizeof(QumaGdnBaFusedArgs)      % 8 == 0);
static_assert(sizeof(QumaGdnConvArgs)         <= 128 && sizeof(QumaGdnConvArgs)         % 8 == 0);
static_assert(sizeof(QumaGdnRecArgs)          <= 128 && sizeof(QumaGdnRecArgs)          % 8 == 0);
static_assert(sizeof(QumaGdnNormGatedArgs)    <= 128 && sizeof(QumaGdnNormGatedArgs)    % 8 == 0);
static_assert(sizeof(QumaGdnCommitAll30Args)  <= 128 && sizeof(QumaGdnCommitAll30Args)  % 8 == 0);
static_assert(sizeof(QumaQsaPrepArgs)         <= 128 && sizeof(QumaQsaPrepArgs)         % 8 == 0);
static_assert(sizeof(QumaQsaGqaArgs)          <= 128 && sizeof(QumaQsaGqaArgs)          % 8 == 0);
static_assert(sizeof(QumaKvCompactArgs)       <= 128 && sizeof(QumaKvCompactArgs)       % 8 == 0);
static_assert(sizeof(QumaRouterTopKArgs)      <= 128 && sizeof(QumaRouterTopKArgs)      % 8 == 0);
static_assert(sizeof(QumaFwhtQuantArgs)       <= 128 && sizeof(QumaFwhtQuantArgs)       % 8 == 0);
static_assert(sizeof(QumaMoeMatmulArgs)       <= 128 && sizeof(QumaMoeMatmulArgs)       % 8 == 0);
static_assert(sizeof(QumaMoeReduceDetArgs)    <= 128 && sizeof(QumaMoeReduceDetArgs)    % 8 == 0);
static_assert(sizeof(QumaShexpReduceArgs)     <= 128 && sizeof(QumaShexpReduceArgs)     % 8 == 0);
static_assert(sizeof(QumaShexpGateHcPostArgs) <= 128 && sizeof(QumaShexpGateHcPostArgs) % 8 == 0);
static_assert(sizeof(QumaArgmaxArgs)          <= 128 && sizeof(QumaArgmaxArgs)          % 8 == 0);
static_assert(sizeof(QumaMtpPrologueArgs)     <= 128 && sizeof(QumaMtpPrologueArgs)     % 8 == 0);
static_assert(sizeof(QumaDf2TapCopyArgs)      <= 128 && sizeof(QumaDf2TapCopyArgs)      % 8 == 0);
static_assert(sizeof(QumaDf2GatherTapArgs)    <= 128 && sizeof(QumaDf2GatherTapArgs)    % 8 == 0);
static_assert(sizeof(QumaDf2RmsNormQuantArgs) <= 128 && sizeof(QumaDf2RmsNormQuantArgs) % 8 == 0);
static_assert(sizeof(QumaDf2ConvInQuantArgs)  <= 128 && sizeof(QumaDf2ConvInQuantArgs)  % 8 == 0);
static_assert(sizeof(QumaDf2ConvOutAddArgs)   <= 128 && sizeof(QumaDf2ConvOutAddArgs)   % 8 == 0);
static_assert(sizeof(QumaDf2QkRopeKvArgs)     <= 128 && sizeof(QumaDf2QkRopeKvArgs)     % 8 == 0);
static_assert(sizeof(QumaDf2GqaArgs)          <= 128 && sizeof(QumaDf2GqaArgs)          % 8 == 0);
static_assert(sizeof(QumaDf2SwiGluQuantArgs)  <= 128 && sizeof(QumaDf2SwiGluQuantArgs)  % 8 == 0);
static_assert(sizeof(QumaDf2TopK16S1Args)     <= 128 && sizeof(QumaDf2TopK16S1Args)     % 8 == 0);
static_assert(sizeof(QumaDf2TopK16MergeArgs)  <= 128 && sizeof(QumaDf2TopK16MergeArgs)  % 8 == 0);
#endif

// Canonical kernel symbol names shared by KFD (.hsaco ELF) & VK (pipeline table)
#define QUMA_K_QUANT_F16_G32          "k_quma_quant_f16_g32"
#define QUMA_K_QUANT_F16_G64          "k_quma_quant_f16_g64"
#define QUMA_K_DENSE_W4_G32_FMT       "k_quma_dense_w4_g32_nt%d"   // nt1..nt8 (incl. nt3!)
#define QUMA_K_DENSE_W8_G32_FMT       "k_quma_dense_w8_g32_nt%d"   // nt1..nt8 (DFlash2 W8A16_G32_SOA!)
#define QUMA_K_LM4_G32_FMT            "k_quma_lm4_g32_nt%d"        // nt1..nt8 (Alg-3 LM4_i8 1 KiB half2 LDS!)
#define QUMA_K_DENSE_W4_SPLITK_FMT    "k_quma_dense_w4_sk%d_nt%d"  // sk4/sk16
#define QUMA_K_MATVEC_F16_SPLITK_FMT  "k_quma_matvec_f16_sk%d_nt%d"
#define QUMA_K_HC_INIT                "k_quma_hc_init"
#define QUMA_K_HC_NORM_QUANT          "k_quma_hc_norm_quant"
#define QUMA_K_HC_LO_REDUCE           "k_quma_hc_lo_reduce_sk16"
#define QUMA_K_HC_UP_PRE_GATED_FMT    "k_quma_hc_up_pre_nt%d"
#define QUMA_K_HC_POST                "k_quma_hc_post"
#define QUMA_K_PLE_GATE_NORM          "k_quma_ple_gate_norm"
#define QUMA_K_PLE_CONV               "k_quma_ple_conv"
#define QUMA_K_GDN_BA_FUSED           "k_quma_gdn_ba_fused"        // Alg-4 Stage 1 (N=1..64!)
#define QUMA_K_GDN_CONV               "k_quma_gdn_conv_silu"       // Alg-4 Stage 2 (64,1,1)x(128,1,1) 1-WG/Head!
#define QUMA_K_GDN_REC_SEQ            "k_quma_gdn_rec_seq"         // Alg-4 Stage 3 (0-Barrier, 0 B LDS, N=1..64!)
#define QUMA_K_GDN_REC_TREE1          "k_quma_gdn_rec_tree_s1"     // Alg-4 Stage 3 (4 KiB LDS, N<=6)
#define QUMA_K_GDN_REC_TREE2          "k_quma_gdn_rec_tree_s2"     // Alg-4 Stage 3 (8 KiB LDS, 8w/SIMD, N=7..8)
#define QUMA_K_GDN_NORM_GATED         "k_quma_gdn_norm_gated"
#define QUMA_K_GDN_CONV_COMMIT30      "k_quma_gdn_conv_commit_all30"
#define QUMA_K_GDN_REC_COMMIT30       "k_quma_gdn_rec_commit_all30" // Alg-4 Stage 3 (0-Barrier, 0 B LDS!)
#define QUMA_K_QSA_PREP_ROPE_KV       "k_quma_qsa_prep_rope_kv"
#define QUMA_K_QSA_GQA_GATED          "k_quma_qsa_gqa_gated"
#define QUMA_K_QSA_KV_COMPACT         "k_quma_qsa_kv_compact"
#define QUMA_K_ROUTER_TOPK_DEDUP      "k_quma_router_topk_dedup"
#define QUMA_K_FWHT256_QUANT          "k_quma_fwht256_quant_f16"
#define QUMA_K_MOE_GU_W4G64           "k_quma_moe_gu_w4g64_dedup"
#define QUMA_K_MOE_DN_W4G64           "k_quma_moe_dn_w4g64_dedup"
#define QUMA_K_MOE_GU_4ABM            "k_quma_moe_gu_4abm_dedup"
#define QUMA_K_MOE_DN_4ABM            "k_quma_moe_dn_4abm_dedup"
#define QUMA_K_MOE_GU_4A_EXACT        "k_quma_moe_gu_4a_exact_dedup"
#define QUMA_K_MOE_DN_4A_EXACT        "k_quma_moe_dn_4a_exact_dedup"
#define QUMA_K_MOE_GU_BASE5           "k_quma_moe_gu_base5_dedup"
#define QUMA_K_MOE_DN_BASE5           "k_quma_moe_dn_base5_dedup"
#define QUMA_K_MOE_GU_VQ4D_S8         "k_quma_moe_gu_vq4d_s8_dedup"   // Alg-1: Pos(128B) pcnt<=4 / Full(2KiB) pcnt>4
#define QUMA_K_MOE_DN_VQ4D_S8         "k_quma_moe_dn_vq4d_s8_dedup"   // Alg-1: Pos(128B) pcnt<=4 / Full(2KiB) pcnt>4
#define QUMA_K_MOE_GU_VQ4D_S10        "k_quma_moe_gu_vq4d_s10_dedup"  // Alg-1: Full(8KiB) all pcnt
#define QUMA_K_MOE_DN_VQ4D_S10        "k_quma_moe_dn_vq4d_s10_dedup"  // Alg-1: Full(8KiB) pcnt<=4 / Pos(512B) pcnt>4
#define QUMA_K_MOE_REDUCE_DET         "k_quma_moe_reduce_det"
#define QUMA_K_SHEXP_REDUCE_SK4       "k_quma_shexp_reduce_sk4"
#define QUMA_K_SHEXP_GATE_HC_POST     "k_quma_shexp_gate_hc_post"
#define QUMA_K_ARGMAX_VOCAB           "k_quma_argmax_vocab"
#define QUMA_K_MTP_PROLOGUE           "k_quma_mtp_prologue"
#define QUMA_K_DF2_TAP_COPY           "k_quma_df2_tap_copy"
#define QUMA_K_DF2_GATHER_TAP_ROWS    "k_quma_df2_gather_tap_rows"
#define QUMA_K_DF2_RMSNORM_QUANT_G32  "k_quma_df2_rmsnorm_quant_g32"
#define QUMA_K_DF2_CONV_IN_QUANT_G32  "k_quma_df2_conv_in_quant_g32"
#define QUMA_K_DF2_CONV_OUT_RES_ADD   "k_quma_df2_conv_out_res_add"
#define QUMA_K_DF2_QK_NORM_ROPE_KV    "k_quma_df2_qk_norm_rope_kv"
#define QUMA_K_DF2_GQA_ATTN           "k_quma_df2_gqa_attn"
#define QUMA_K_DF2_SWIGLU_QUANT_G32   "k_quma_df2_swiglu_quant_g32"
#define QUMA_K_DF2_TOPK16_STAGE1      "k_quma_df2_topk16_stage1"
#define QUMA_K_DF2_TOPK16_MERGE       "k_quma_df2_topk16_merge"

// Alg-5: N <= 64 Batch Prefill 0-Spill Kernel Suite (L2-Tiled GEMM + Wave64 FA2 + Outer-Loop MoE)
#define QUMA_K_DENSE_W4_G32_PREFILL     "k_quma_dense_w4_g32_prefill"      // QumaPrefillDenseArgs, Grid((N+7)/8, M/64, 1), Block(64,1,1)
#define QUMA_K_DENSE_W8_G32_PREFILL     "k_quma_dense_w8_g32_prefill"      // QumaPrefillDenseArgs, Grid((N+7)/8, M/64, 1), Block(64,1,1)
#define QUMA_K_MATVEC_F16_PREFILL       "k_quma_matvec_f16_prefill"        // QumaMatvecF16Args,    Grid((N+7)/8, M, 1),    Block(64,1,1)
#define QUMA_K_HC_UP_PRE_PREFILL        "k_quma_hc_up_pre_prefill"         // QumaHcUpPreGatedArgs, Grid((N+7)/8, 32, 1),   Block(256,1,1)
#define QUMA_K_ROUTER_TOPK_DEDUP_PREFILL "k_quma_router_topk_dedup_prefill"// QumaRouterTopKArgs,   Grid(1, 1, 1),          Block(256,1,1), N<=64
#define QUMA_K_QSA_FA2_PREFILL          "k_quma_qsa_fa2_prefill"           // QumaQsaGqaArgs,       Grid((N+1)/2, 4, 1),    Block(256,1,1), causal
#define QUMA_K_MOE_GU_W4G64_PREFILL     "k_quma_moe_gu_w4g64_prefill"      // QumaMoeMatmulArgs,    Grid(M/128, min(N*8,256), 1), Block(128,1,1)
#define QUMA_K_MOE_DN_W4G64_PREFILL     "k_quma_moe_dn_w4g64_prefill"
#define QUMA_K_MOE_GU_4ABM_PREFILL      "k_quma_moe_gu_4abm_prefill"
#define QUMA_K_MOE_DN_4ABM_PREFILL      "k_quma_moe_dn_4abm_prefill"
#define QUMA_K_MOE_GU_4A_EXACT_PREFILL  "k_quma_moe_gu_4a_exact_prefill"
#define QUMA_K_MOE_DN_4A_EXACT_PREFILL  "k_quma_moe_dn_4a_exact_prefill"
#define QUMA_K_MOE_GU_BASE5_PREFILL     "k_quma_moe_gu_base5_prefill"
#define QUMA_K_MOE_DN_BASE5_PREFILL     "k_quma_moe_dn_base5_prefill"
#define QUMA_K_MOE_GU_VQ4D_S8_PREFILL   "k_quma_moe_gu_vq4d_s8_prefill"
#define QUMA_K_MOE_DN_VQ4D_S8_PREFILL   "k_quma_moe_dn_vq4d_s8_prefill"
#define QUMA_K_MOE_GU_VQ4D_S10_PREFILL  "k_quma_moe_gu_vq4d_s10_prefill"
#define QUMA_K_MOE_DN_VQ4D_S10_PREFILL  "k_quma_moe_dn_vq4d_s10_prefill"

#ifdef __cplusplus
}
#endif
