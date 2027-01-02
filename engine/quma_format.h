#pragma once
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma — Bare-Metal Static HIP Inference Format (.quma) for Qwen4-35B-A3B
// Targets: AMD RDNA 2 / RDNA 3 / RDNA 3.5 APUs (gfx1036 / gfx1103 / gfx1150 / gfx1151 / gfx1152)
#include <stdint.h>

static constexpr uint64_t QUMA_MAGIC   = 0x003156344E455A51ULL; // "QZEN4V1\0" (kept for binary compatibility with published .quma weights)
static constexpr uint32_t QUMA_VERSION = 1;
static constexpr uint64_t QUMA_ALIGN   = 256;

enum QumaDType : uint32_t {
    QUMA_F32                = 0,
    QUMA_F16                = 1,
    QUMA_W4A8_G128_SOA      = 10, // Legacy Lane-32 SoA G128
    QUMA_W4A8_G32_SOA       = 11, // High-Accuracy Lane-32 SoA G32: qs [M/32][K/32][32] u4 + sc [M/32][K/32][32] f16 (4.50 bpw!)
    QUMA_VPERM_2B_G256_SOA  = 20, // MoE GU SoA:  [E][16][2][8][4][32] u4 + sc [E][16][2][8][32] f16 (540,672 B/exp)
    QUMA_VPERM_2B_DN_SOA    = 21, // MoE DN SoA (all4A): [E][64][2][4][32] u4 + sc [E][64][2][32] f16 (270,336 B/exp)
    QUMA_BASE5_L125_G256_SOA= 22, // MoE DN SoA (Option C): [E][64][2][10][32] u64 + sc [E][64][2][32] f16 (335,872 B/exp)
    QUMA_LM4_G32_SOA        = 23, // Non-Uniform 4-bit Lloyd-Max G32 SoA (lm_head): same exact layout/size as W4A8_G32_SOA (+0 B!)
    QUMA_VQ4D_S10_G256_SOA  = 25, // MoE DN SoA (4D 10-bit Shape-Sign Option A 4+1): [E][64][8][qlo:32 u4 | qhi:32 u32] + sc (335,872 B/exp, +0 B!)
    QUMA_SIGN_1BIT_SOA      = 30, // Deprecated
};

enum QumaFlags : uint32_t {
    QUMA_FLAG_NONE     = 0,
    QUMA_FLAG_FWHT_256 = 1u << 0,
    QUMA_FLAG_ON_CPU   = 1u << 1,
    QUMA_FLAG_MERGED   = 1u << 2,
};

enum QumaMoeMode : uint32_t {
    QUMA_MOE_MIXED_4A_BASE5   = 0, // GU=4A-G256 + DN=Base5-G256    (9.58 GiB GPU arena -> fits 8G UMA!)
    QUMA_MOE_ALL_4A           = 1, // GU=4A-G256 + DN=4A-G256       (8.95 GiB GPU arena)
    QUMA_MOE_MIXED_4A_VQ4DS10 = 2, // GU=4A-G256 + DN=VQ4D-S10-G256 (9.58 GiB GPU arena, +1.76 dB SQNR, +0 B!)
};

#pragma pack(push, 1)
struct QumaHeader {
    uint64_t magic;
    uint32_t version;
    uint32_t n_tensors;
    uint32_t moe_mode;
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
    uint32_t gdn_v_heads;      // 32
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
    uint32_t fwht_seed_in;     // 2026 (for MoE gate_up K=2048)
    uint32_t fwht_seed_mid;    // 2027 (for MoE down K=512)
    float    rms_eps;          // 1e-6f
    float    rope_theta;       // 1e7f
    uint64_t ple_multipliers[3];
    uint32_t ple_offsets[16];
    uint32_t ple_vocab_sizes[16];
    uint64_t dir_off;
    uint64_t gpu_arena_off;
    uint64_t gpu_arena_bytes;
    uint64_t cpu_arena_off;
    uint64_t cpu_arena_bytes;
    uint8_t  pad[512 - 8 - 33*4 - 2*4 - 3*8 - 32*4 - 5*8];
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
    uint32_t layer_idx;    // 0..39 or 0xFFFFFFFF
    uint32_t stride_bytes; // Per-expert stride bytes for MoE tensors, else 0
    uint32_t reserved;
};
static_assert(sizeof(QumaTensorDesc) == 128, "QumaTensorDesc must be exactly 128 bytes");
#pragma pack(pop)
