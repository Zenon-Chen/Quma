#pragma once
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-5800H — Compact Wave64 SoA DFlash2 Speculative Drafter Weight Format (.qdf)
// Targets: incoai/Qwen4-35B-A3B-DFlash2 (5L Dynamic-Conv Block Attention + Low-Rank Pairwise Selector)
// Layout:
//   - Header (512 B) + Tensor Directory (N * 128 B QumaTensorDesc)
//   - Contiguous 256B-aligned GPU Arena (~282 MiB w8g32 / ~163 MiB w4g32 -> fits 100% in 890 MiB free UMA VRAM!)
//       * Heavy projections (fc, fused attn_qkv, attn_o, fused ffn_gu, ffn_down): W8A16_G32_SOA or W4A16_G32_SOA
//       * Control/gate projections (10x conv_proj [512,2048], sel_hidden [256,2048]): exact F16 (21 MiB total)
//       * Norms & dynamic conv base kernels: exact F32
//   - Contiguous CPU-only mmap Arena (0 GPU VRAM!):
//       * sel_prev, sel_next [vocab_size, selector_rank] F16 (242.5 MiB total, ~0.04 ms/round on CPU!)
#include "quma_format.h"

#include <stdint.h>

static constexpr uint64_t QUMA_DFLASH_MAGIC   = 0x003146444D555156ULL; // "VQMDF1\0"
static constexpr uint32_t QUMA_DFLASH_VERSION = 1;
static constexpr uint32_t QUMA_DFLASH_MIXED   = 99u; // Per-matrix mixed precision (e.g. F16 attn + W8/W4 MLP)

#pragma pack(push, 1)
struct QumaDflashHeader {
    uint64_t magic;
    uint32_t version;
    uint32_t n_tensors;
    uint32_t weight_dtype;      // QUMA_F16 (1), QUMA_W4A16_G32_SOA (10), QUMA_W8A16_G32_SOA (12), or QUMA_DFLASH_MIXED (99)
    uint32_t sel_dtype;         // QUMA_F16 (1)
    uint32_t n_layers;          // 5
    uint32_t d_model;           // 2048
    uint32_t ffn_dim;           // 6144
    uint32_t n_q_heads;         // 16
    uint32_t n_kv_heads;        // 2
    uint32_t head_dim;          // 128
    uint32_t rope_dims;         // 128
    uint32_t vocab_size;        // 248320
    uint32_t block_size;        // 8
    uint32_t conv_kernel_size;  // 2
    uint32_t conv_group_size;   // 16
    uint32_t selector_rank;     // 256
    uint32_t selector_top_k;    // 16
    uint32_t sliding_window;    // 2048
    uint32_t causal;            // 1
    int32_t  mask_token_id;     // 248077
    uint32_t n_target_layers;   // 5
    int32_t  target_layers[8];  // {20, 24, 28, 32, 36, -1, -1, -1}
    float    rms_eps;           // 1e-6f
    float    rope_theta;        // 1e7f
    float    logit_scale;       // 1.0f
    uint32_t _reserved0;
    uint64_t dir_off;           // 512
    uint64_t gpu_arena_off;     // 256B-aligned
    uint64_t gpu_arena_bytes;
    uint64_t cpu_arena_off;     // 256B-aligned
    uint64_t cpu_arena_bytes;
    uint8_t  pad[512 - 8 - 21*4 - 8*4 - 4*4 - 5*8];
};
static_assert(sizeof(QumaDflashHeader) == 512, "QumaDflashHeader must be exactly 512 bytes");
#pragma pack(pop)
