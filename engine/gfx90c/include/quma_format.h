#pragma once
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-5800H — Unified Bare-Metal Wave64 SoA Weight Format (.quma) for Qwen4-35B-A3B
// Shared identically by:
//   - Primary Track A: Quma-KFD (zero-dependency Linux /dev/kfd + AQL Ring + raw gfx90c .hsaco ISA)
//   - Fallback Track A2: Quma-VK (Vulkan 1.4 Compute + pre-recorded VkCommandBuffer)
// Hardware Target: AMD Cezanne Radeon Vega 8 (gfx90c / GCN5, 8 CU, Wave64, v_pk_fma_f16)
#include <stdint.h>

static constexpr uint64_t QUMA_MAGIC   = 0x0031414D55515647ULL; // "GVQUMA1\0"
static constexpr uint32_t QUMA_VERSION = 1;
static constexpr uint64_t QUMA_ALIGN   = 256;

// Wave64 SoA weight encodings (all Qwen4-35B-A3B M dimensions are exact multiples of 64!)
enum QumaDType : uint32_t {
    QUMA_F32                  = 0,
    QUMA_F16                  = 1,
    // Dense, lm_head, MTP: 64-lane SoA, G=32, IEEE-754 FP16 magic-bias nibble-interleaved (4.50 bpw)
    //   qs: [M/64][K/32][64 lanes] uvec4 (1024B coalesced burst per Wave64)
    //   sc: [M/64][K/32][64 lanes] float16_t
    //   Per uint32 (8 weights w0..w7 in 0..15 representing signed w-8):
    //     low 16b  = [3:0]=w0, [7:4]=w2, [11:8]=w4, [15:12]=w6
    //     high 16b = [19:16]=w1, [23:20]=w3, [27:24]=w5, [31:28]=w7
    QUMA_W4A16_G32_SOA        = 10,
    // High-Quality MoE (zero 2nd-gen collapse from APEX-I-Mini Q3_K/IQ2_S, NO FWHT!): 4.25 bpw
    //   qs: [E][M/64][K/64][2][64] uvec4, sc: [E][M/64][K/64][64] float16_t
    QUMA_W4A16_G64_SOA        = 11,
    // High-Precision DFlash2 (Q8_0 / BF16 -> W8A16_G32_SOA): 8.50 bpw
    //   qs: [M/64][K/32][2][64] uvec4, sc: [M/64][K/32][64] float16_t
    QUMA_W8A16_G32_SOA        = 12,
    // Compact High-SQNR MoE (optimal from native BF16): FWHT-256 + Wave64 SoA Base-5 LUT125 -> f16vec4 (2.5625 bpw)
    //   qs: [E][M/64][K/256][10][64] uint64_t (9 triplets=27 wts in 63 bits), sc: [E][M/64][K/256][64] float16_t
    //   Normalized FP16 levels: {-1.0, -52/121, 0.0, +52/121, +1.0} (11.06 dB SQNR)
    QUMA_BASE5_F16_G256_SOA   = 20,
    // Zero-LDS 0.94-VALU/wt MoE (optimal from native BF16 for peak N=8 BW): FWHT-256 + 4A-BitMask-FP16 (2.0625 bpw)
    //   qs: [E][M/64][K/256][4][64] uvec4 (16 wts/u32 in {15,11}..{4,0} sign+mag bit layout), sc: [E][M/64][K/256][64] f16
    //   Unpack 2 FP16 wts in 1 v_and_or_b32(pk, 0x88008800, 0x34003400) -> {-1.0, -0.25, +0.25, +1.0} (9.26 dB, 0 LDS!)
    QUMA_4A_BITMASK_F16_SOA   = 21,
    // Exact Lloyd-Max 2-bit MoE (KFD v_perm_b32 0-LDS OR VK 2 KiB LUT256): FWHT-256 + 4A-Exact (2.0625 bpw)
    //   qs: [E][M/64][K/256][4][64] uvec4 (16 2-bit codes/u32), sc: [E][M/64][K/256][64] float16_t
    //   Normalized FP16 levels: {-1.0, -36/121, +36/121, +1.0} (9.37 dB SQNR)
    QUMA_4A_EXACT_F16_SOA     = 22,
    // Non-Uniform 4-bit Gaussian Lloyd-Max lm_head (4.50 bpw, +0 B vs W4A16_G32_SOA, +1.34 dB SQNR!):
    //   qs: [M/64][K/32][64] uvec4 (identical byte stride to W4A16_G32_SOA -> bilingual slice 0 changes!),
    //   sc: [M/64][K/32][64] float16_t (= fp16(s_opt)); 1 KiB half2 LDS ds_read_b32, C_f16=f16(LM4_i8), outer *(1/127.0f)
    QUMA_LM4_I8_G32_SOA       = 23,
    // 4D Gaussian Vector-Quantized MoE (2.0625 bpw, +0 B vs 4A): FWHT-256 + 256-entry 4D LUT (Pos/Full hybrid)
    //   qs: [E][M/64][K/256][4 sub64][64] uvec4 (16 x 8-bit 4D codes / uvec4 = 64 wts/sub64), sc: [E][M/64][K/256][64] f16
    //   C_f16 = float16(C_i8), sc = fp16(s_opt), outer FP32 *(1.0f / 121.0f), vp_scale = 1.0f
    QUMA_VQ4D_S8_F16_SOA      = 24,
    // 4D Gaussian Vector-Quantized MoE (2.5625 bpw, +0 B vs Base-5): FWHT-256 + 1024-entry 4D LUT, Wave64 4+1 zero-cross-word
    //   qs: [E][M/64][K/256][4 sub64], each sub64 = 1280 B = [64] uvec4 qlo (1024 B) + [64] uint32 qhi (256 B)
    //   sc: [E][M/64][K/256][64] float16_t; C_f16 = float16(C_i8), sc = fp16(s_opt), outer FP32 *(1.0f / 121.0f), vp_scale = 1.0f
    QUMA_VQ4D_S10_F16_SOA     = 25,
};

enum QumaFlags : uint32_t {
    QUMA_FLAG_NONE      = 0,
    QUMA_FLAG_FWHT_256  = 1u << 0,
    QUMA_FLAG_ON_CPU    = 1u << 1, // Zero-VRAM host mmap (tok_embd)
    QUMA_FLAG_MERGED    = 1u << 2,
    QUMA_FLAG_GTT_OK    = 1u << 3, // Eligible for Heap 0 full-speed GTT spill when arena > UMA_CAP (~15.0 GiB)
    QUMA_FLAG_MTP_LAYER = 1u << 4, // Native blk.40 MTP speculative layer
};

enum QumaMoeMode : uint32_t {
    QUMA_MOE_ALL_W4G64        = 0, // Best from on-host APEX-I-Mini GGUF (~17.7 GiB UMA+GTT, 0 FWHT, ~13.3 dB)
    QUMA_MOE_ALL_BASE5        = 1, // Best quality from native BF16 (~10.9 GiB UMA-only, 11.06 dB)
    QUMA_MOE_MIXED_4ABM_BASE5 = 2, // Peak N=8 speed from native BF16 (~9.6 GiB UMA-only, GU=4A-BitMask + DN=Base5)
    QUMA_MOE_ALL_4ABM         = 3, // Ultra-slim zero-LDS (~9.0 GiB UMA-only)
    QUMA_MOE_ALL_4A_EXACT     = 4, // Ultra-slim v_perm_b32 / LUT256 (~9.0 GiB UMA-only)
    QUMA_MOE_PER_LAYER_MIX    = 5, // Per-layer heterogeneous MoE mix (e.g. hybrid_b5 / sens_w4, <= 9.45 GiB UMA-only)
};

#pragma pack(push, 1)
struct QumaHeader {
    uint64_t magic;
    uint32_t version;
    uint32_t n_tensors;
    uint32_t moe_mode;
    uint32_t has_mtp;          // 1 if blk.40 MTP layer tensors are packed
    uint32_t n_layers;         // 40
    uint32_t d_model;          // 2048
    uint32_t vocab_size;       // 248320
    uint32_t n_experts;        // 256
    uint32_t top_k;            // 8
    uint32_t moe_inter;        // 512
    uint32_t shexp_inter;      // 512
    uint32_t hc_count;         // 4
    uint32_t hc_lowrank;       // 256
    uint32_t n_q_heads;        // 16
    uint32_t n_kv_heads;       // 2
    uint32_t head_dim;         // 256
    uint32_t rope_dims;        // 64
    uint32_t gdn_k_heads;      // 16
    uint32_t gdn_v_heads;      // 32 (canonical HF [16,2] order: kh = vh >> 1)
    uint32_t gdn_head_dim;     // 128
    uint32_t conv_k;           // 4
    uint32_t idx_heads;        // 4
    uint32_t idx_dim;          // 128
    uint32_t idx_budget;       // 2048
    uint32_t idx_compress;     // 4
    uint32_t ple_layer;        // 1
    uint32_t ple_ngram;        // 3
    uint32_t ple_heads_per_ng; // 8
    uint32_t ple_conv_k;       // 4
    uint32_t ple_eos_id;       // 248044
    uint32_t ple_img_id;       // 248056
    uint32_t eos_id;           // 248046
    uint32_t fwht_seed_in;     // 2026
    uint32_t fwht_seed_mid;    // 2027
    float    rms_eps;          // 1e-6f
    float    rope_theta;       // 1e7f
    float    moe_gu_vp_scale;  // 1.0f for W4G64, ~1.042 for Base5, ~1.063 for 4A
    float    moe_dn_vp_scale;  // 1.0f for W4G64, ~1.042 for Base5, ~1.063 for 4A
    uint64_t ple_multipliers[3];
    uint32_t ple_offsets[16];
    uint32_t ple_vocab_sizes[16];
    uint64_t dir_off;
    uint64_t gpu_arena_off;
    uint64_t gpu_arena_bytes;  // Total GPU bytes (UMA + GTT spillover)
    uint64_t uma_arena_bytes;  // Exact 256B-aligned tensor boundary splitting UMA (<=15.0 GiB) vs GTT; NO tensor straddles!
    uint64_t cpu_arena_off;
    uint64_t cpu_arena_bytes;  // Read-only mmap tok_embd F16 (0.947 GiB)
    uint8_t  pad[512 - 8 - 34*4 - 4*4 - 3*8 - 32*4 - 6*8];
};
static_assert(sizeof(QumaHeader) == 512, "QumaHeader must be exactly 512 bytes");

struct QumaTensorDesc {
    char     name[64];
    uint32_t dtype;
    uint32_t flags;
    uint32_t ndim;
    uint32_t dims[4];
    uint64_t offset;       // Relative to gpu_arena_off (or cpu_arena_off if QUMA_FLAG_ON_CPU)
    uint64_t nbytes;
    uint64_t scales_off;   // Offset to scales within tensor (or per-expert qs bytes for MoE)
    uint32_t layer_idx;    // 0..39, 40 for MTP, or 0xFFFFFFFF
    uint32_t stride_bytes; // Per-expert stride bytes for MoE tensors, else 0
    uint32_t reserved;
};
static_assert(sizeof(QumaTensorDesc) == 128, "QumaTensorDesc must be exactly 128 bytes");
#pragma pack(pop)
