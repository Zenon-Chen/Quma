#pragma once
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-Xe2 -- Shared Types, .qz4 Binary Format, Fence-Synced Xe2StepMeta ABI,
//            Hard <= 12.0 GiB VRAM Guard, and Weight/State/Scratch Descriptors
// Target: Intel Core Ultra 7 258V / Arc 140V (Xe2-LPG, Windows 11, Zero-SDK)

#include <stdint.h>
#include <stddef.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>

// ============================================================================
// 1. .qz4 / .quma v1 Container Format (100% binary-compatible with Quma v0.1.0)
// ============================================================================
static constexpr uint64_t QUMA_MAGIC   = 0x003156344E455A51ULL; // "QZEN4V1\0"
static constexpr uint32_t QUMA_VERSION = 1;
static constexpr uint64_t QUMA_ALIGN   = 256ULL;

enum QumaDType : uint32_t {
    QUMA_F32                 = 0,
    QUMA_F16                 = 1,
    QUMA_W4A8_G128_SOA       = 10, // Legacy Lane-32 SoA G128
    QUMA_W4A8_G32_SOA        = 11, // Raw .qz4: qs [M/32][K/32][32] uint4 + sc [M/32][K/32][32] f16 (4.50 bpw)
    QUMA_VPERM_2B_G256_SOA   = 20, // MoE GU SoA: [E][16][2][8][4][32] uint4 + sc [E][16][2][8][32] f16 (540,672 B/exp)
    QUMA_VPERM_2B_DN_SOA     = 21, // MoE DN SoA (all4A): [E][64][2][4][32] uint4 + sc [E][64][2][32] f16 (270,336 B/exp)
    QUMA_BASE5_L125_G256_SOA = 22, // MoE DN SoA (Option C): [E][64][2][10][32] u64 + sc [E][64][2][32] f16 (335,872 B/exp)
    QUMA_LM4_G32_SOA         = 23, // P2 lm_head LM4_i8: [M/32][K/32][32][4] u32 linear 0..15 + f16 (s_opt/127, 4.50 bpw)
    QUMA_VQ4D_S8_G256_SOA    = 24, // P2 MoE GU S8 16-lane SoA: [32][2][8][4][4][16] u32 + f16 (540,672 B/exp)
    QUMA_VQ4D_S10_G256_SOA   = 25, // P2 MoE S10 16-lane SoA (4+1): GU 671,744 B/exp / DN 335,872 B/exp
    QUMA_SIGN_1BIT_SOA       = 30, // Deprecated
};

enum QumaFlags : uint32_t {
    QUMA_FLAG_NONE     = 0,
    QUMA_FLAG_FWHT_256 = 1u << 0,
    QUMA_FLAG_ON_CPU   = 1u << 1,
    QUMA_FLAG_MERGED   = 1u << 2,
};

enum QumaMoeMode : uint32_t {
    QUMA_MOE_MIXED_4A_BASE5 = 0, // GU=4A-G256 + DN=Base5-G256 (9.616 GiB GPU arena)
    QUMA_MOE_ALL_4A         = 1, // GU=4A-G256 + DN=4A-G256    (8.95 GiB GPU arena)
    QUMA_MOE_P2_DEEP14_VQ4D = 4, // P2: GU L0..25 S8 + GU L26..39 S10 + DN L0..39 S10 (10.053 GiB GPU arena)
    QUMA_MOE_P2_ZERO_VQ4D   = 5, // P2: GU L0..39 S8 + DN L0..39 S10 (9.616 GiB GPU arena)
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
    uint32_t ple_layer;        // 1 (0-indexed L=1!)
    uint32_t ple_ngram;        // 3
    uint32_t ple_heads_per_ng; // 8
    uint32_t ple_conv_k;       // 4
    uint32_t ple_eos_id;       // 248044
    uint32_t ple_img_id;       // 248056
    uint32_t eos_id;           // 248046
    uint32_t fwht_seed_in;     // 2026 (MoE gate_up K=2048)
    uint32_t fwht_seed_mid;    // 2027 (MoE down K=512)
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
    uint8_t  pad[512 - 8 - 33 * 4 - 2 * 4 - 3 * 8 - 32 * 4 - 5 * 8];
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

// ============================================================================
// 2. Xe2-LPG Architectural & Model Constants (Rev 1.1, Reconciled #181/#182/#185)
// ============================================================================
static constexpr uint64_t XE2_HARD_VRAM_LIMIT_BYTES  = 12ULL * 1024ULL * 1024ULL * 1024ULL; // 12.0 GiB HARD CEILING
static constexpr uint64_t XE2_SAFE_ALLOC_LIMIT_BYTES = 11ULL * 1024ULL * 1024ULL * 1024ULL; // 11.0 GiB cliff-free verified (#182)
static constexpr size_t   XE2_SLAB_BYTES             = 128ULL * 1024ULL * 1024ULL;          // 128 MiB USM Device slabs / Host staging
static constexpr size_t   XE2_PTR_ALIGN              = 256ULL;                               // 256 B Xe2 L2 cacheline alignment

// Xe2-native weight tile geometries (Load-time packed from .qz4 / GGUF / Safetensors)
static constexpr uint32_t XE2_W4_TILE_M       = 16; // [M/16][K/32][4][16] u32 (block_read4) + [M/16][K/32][16] f16
static constexpr uint32_t XE2_W4_TILE_K       = 32;
static constexpr uint32_t XE2_W8_TILE_M       = 16; // [M/16][K/32][8][16] u32 (block_read8) + [M/16][K/32][16] f16
static constexpr uint32_t XE2_W8_TILE_K       = 32;
static constexpr uint32_t XE2_F16_VNNI_TILE_M = 16; // [M/16][K/16][8][16] u32 (block_read8, 2x fp16/u32)
static constexpr uint32_t XE2_F16_VNNI_TILE_K = 16;

// MoE raw .qz4 per-expert sizes (untouched on load; 16-lane SoA for P2 VQ4D / 32-lane for P1)
static constexpr size_t   XE2_MOE_GU_QS_BYTES     = 524288ULL;
static constexpr size_t   XE2_MOE_GU_EX_BYTES     = 540672ULL;
static constexpr size_t   XE2_MOE_GU_S10_QS_BYTES = 655360ULL;
static constexpr size_t   XE2_MOE_GU_S10_EX_BYTES = 671744ULL;
static constexpr size_t   XE2_MOE_DN_QS_BYTES     = 327680ULL;
static constexpr size_t   XE2_MOE_DN_EX_BYTES     = 335872ULL;
static constexpr float    XE2_MOE_GU_SCALE        = 1.063f; // P1 4A variance-preserving factor
static constexpr float    XE2_MOE_DN_SCALE        = 1.042f; // P1 Base-5 variance-preserving factor

// DFlash2 circular SWA KV constants (fixed 10.00 MiB KV regardless of ctx >= 4096)
static constexpr int32_t  XE2_DF2_SWA         = 2048;
static constexpr int32_t  XE2_DF2_SWA_MASK    = 2047; // slot = p & 2047
static constexpr int32_t  XE2_MAX_VERIFY_N    = 8;
static constexpr int32_t  XE2_MAX_DRAFT_A     = 7;
static constexpr int32_t  XE2_MAX_BATCH_N     = 128;

// Exact Target Scratch arena sizing (fixed 23 MiB + decoupled Split-K 2..4 MiB + 480 KiB/tok).
// N=16 -> 34 MiB | N=64 -> 55 MiB (+21 MiB) | N=128 -> 87 MiB (+53 MiB -> 10.138 GiB P1 / 10.576 GiB P2).
static inline size_t xe2_splitk_buf_bytes(int32_t max_n) {
    return (max_n > 64) ? (4ULL * 1024ULL * 1024ULL) : (2ULL * 1024ULL * 1024ULL);
}

static inline size_t xe2_target_scratch_bytes(int32_t max_n) {
    const size_t mn        = (size_t)((max_n < 16) ? 16 : max_n);
    const size_t fixed_b   = 23ULL * 1024ULL * 1024ULL + xe2_splitk_buf_bytes(max_n);
    const size_t per_tok_b = 480ULL * 1024ULL; // 467 KiB exact + 256B alignment slack
    const size_t raw_b     = fixed_b + mn * per_tok_b;
    const size_t mb        = (raw_b + (1024ULL * 1024ULL) - 1ULL) / (1024ULL * 1024ULL);
    return (mb < 34ULL ? 34ULL : mb) * 1024ULL * 1024ULL;
}

// ============================================================================
// 3. Shared Host <-> OpenCL Kernel Control Block: Xe2StepMeta (512 B Exact!)
//    - Allocated in pinned USM Host memory (zeMemAllocHost, 64B-aligned)
//    - Matches kernels/*.cl ABI byte-for-byte (#190): 2 x 256B Xe2 L2 cachelines
//    - RULE: Host MUST mutate Xe2StepMeta ONLY after zeFenceHostSynchronize()!
// ============================================================================
struct alignas(64) Xe2StepMeta {
    uint64_t tree_mask[16];    //   0..127: ancestor bitmasks (tree QSA GQA)
    int32_t  pos[16];          // 128..191: token positions (IMRoPE)
    int32_t  tree_parent[16];  // 192..255: parent idx (-1 = root) for tree PLE & GDN conv
    int32_t  dfs_ops[32];      // 256..383: Heavy-Light DFS bytecode (>=0 tok, -1..-10 PUSH, -11..-20 POP)
    int32_t  accept_path[16];  // 384..447: accepted node indices [0..accept_len-1]
    int32_t  kv_len;           // 448..451: Target QSA KV prefix len
    int32_t  df2_kv_ctx;       // 452..455: DFlash2 monotonic logical KV prefix (ring slot = p & 2047)
    int32_t  n_tokens;         // 456..459: active batch N (1..16)
    int32_t  dfs_n_ops;        // 460..463: valid length of dfs_ops[]
    int32_t  accept_len;       // 464..467: accepted path length n_acc (1..8) -> 1 immutable cl_commit!
    int32_t  draft_vocab;      // 468..471: active draft vocab (98304 / 163840 / 248320)
    int32_t  need_kv_compact;  // 472..475: 1 if non-contiguous tree branch, 0 if chain (early-out in cl_commit!)
    int32_t  _pad[9];          // 476..511: zero pad -> exact 512 B
};
static_assert(sizeof(Xe2StepMeta) == 512,                       "Xe2StepMeta must be exactly 512 bytes");
static_assert(offsetof(Xe2StepMeta, tree_mask)       == 0,      "offset tree_mask");
static_assert(offsetof(Xe2StepMeta, pos)             == 128,    "offset pos");
static_assert(offsetof(Xe2StepMeta, tree_parent)     == 192,    "offset tree_parent");
static_assert(offsetof(Xe2StepMeta, dfs_ops)         == 256,    "offset dfs_ops");
static_assert(offsetof(Xe2StepMeta, accept_path)     == 384,    "offset accept_path");
static_assert(offsetof(Xe2StepMeta, kv_len)          == 448,    "offset kv_len");
static_assert(offsetof(Xe2StepMeta, df2_kv_ctx)      == 452,    "offset df2_kv_ctx");
static_assert(offsetof(Xe2StepMeta, n_tokens)        == 456,    "offset n_tokens");
static_assert(offsetof(Xe2StepMeta, dfs_n_ops)       == 460,    "offset dfs_n_ops");
static_assert(offsetof(Xe2StepMeta, accept_len)      == 464,    "offset accept_len");
static_assert(offsetof(Xe2StepMeta, draft_vocab)     == 468,    "offset draft_vocab");
static_assert(offsetof(Xe2StepMeta, need_kv_compact) == 472,    "offset need_kv_compact");

// ============================================================================
// 4. Hard <= 12.0 GiB VRAM Accounting & Pre-Allocation Abort Guard
// ============================================================================
enum class Xe2VramCat : uint32_t {
    TARGET_WEIGHTS = 0,
    TARGET_STATE   = 1,
    TARGET_SCRATCH = 2,
    DF2_WEIGHTS    = 3,
    DF2_KV         = 4,
    DF2_SCRATCH    = 5,
    OTHER_DEVICE   = 6,
    USM_HOST_PIN   = 7, // Tracked separately (OS RAM, not counted in device VRAM cap unless desired)
    COUNT          = 8,
};

struct Xe2VramTracker {
    uint64_t hard_limit_bytes = XE2_HARD_VRAM_LIMIT_BYTES;  // 12.0 GiB absolute red line
    uint64_t warn_limit_bytes = XE2_SAFE_ALLOC_LIMIT_BYTES; // 11.0 GiB cliff-free verified (#182)
    uint64_t cat_bytes[(size_t) Xe2VramCat::COUNT] = {};
    uint64_t cur_device_bytes  = 0;
    uint64_t peak_device_bytes = 0;
    uint64_t cur_host_bytes    = 0;
    uint64_t peak_host_bytes   = 0;
    uint32_t device_alloc_count = 0;

    static const char * cat_name(Xe2VramCat c) {
        switch (c) {
            case Xe2VramCat::TARGET_WEIGHTS: return "TargetWeights";
            case Xe2VramCat::TARGET_STATE:   return "TargetState";
            case Xe2VramCat::TARGET_SCRATCH: return "TargetScratch";
            case Xe2VramCat::DF2_WEIGHTS:    return "DFlash2Weights";
            case Xe2VramCat::DF2_KV:         return "DFlash2KV";
            case Xe2VramCat::DF2_SCRATCH:    return "DFlash2Scratch";
            case Xe2VramCat::OTHER_DEVICE:   return "OtherDevice";
            case Xe2VramCat::USM_HOST_PIN:   return "UsmHostPinned";
            default:                         return "Unknown";
        }
    }

    // Non-aborting preflight check (useful in unit tests or graceful fallback logic)
    bool can_allocate_device(uint64_t bytes) const {
        if (bytes > hard_limit_bytes) return false;
        return cur_device_bytes <= (hard_limit_bytes - bytes);
    }

    // Hard-abort guard called BEFORE every zeMemAllocDevice()!
    void reserve_or_abort(uint64_t bytes, Xe2VramCat cat, const char * tag) {
        if (cat == Xe2VramCat::USM_HOST_PIN) {
            cur_host_bytes += bytes;
            cat_bytes[(size_t) cat] += bytes;
            if (cur_host_bytes > peak_host_bytes) peak_host_bytes = cur_host_bytes;
            return;
        }
        if (!can_allocate_device(bytes)) {
            std::fprintf(stderr,
                "\n[Quma-Xe2] FATAL VRAM GUARD ABORT: allocation '%s' (%s, %.2f MiB) would push "
                "device VRAM from %.4f GiB -> %.4f GiB > HARD LIMIT %.2f GiB!\n",
                tag ? tag : "unnamed", cat_name(cat), bytes / 1048576.0,
                cur_device_bytes / 1073741824.0,
                (cur_device_bytes + bytes) / 1073741824.0,
                hard_limit_bytes / 1073741824.0);
            print_report(stderr);
            std::fflush(stderr);
            std::abort();
        }
        cur_device_bytes += bytes;
        cat_bytes[(size_t) cat] += bytes;
        ++device_alloc_count;
        if (cur_device_bytes > peak_device_bytes) peak_device_bytes = cur_device_bytes;
        if (cur_device_bytes > warn_limit_bytes) {
            std::fprintf(stderr,
                "[Quma-Xe2] WARN: device VRAM %.4f GiB exceeds 11.00 GiB tested cliff-free zone (tag=%s)\n",
                cur_device_bytes / 1073741824.0, tag ? tag : "unnamed");
        }
    }

    void release(uint64_t bytes, Xe2VramCat cat) {
        if (cat == Xe2VramCat::USM_HOST_PIN) {
            cur_host_bytes = (cur_host_bytes >= bytes) ? (cur_host_bytes - bytes) : 0;
        } else {
            cur_device_bytes = (cur_device_bytes >= bytes) ? (cur_device_bytes - bytes) : 0;
        }
        auto & cb = cat_bytes[(size_t) cat];
        cb = (cb >= bytes) ? (cb - bytes) : 0;
    }

    void print_report(FILE * out = stdout) const {
        std::fprintf(out, "[Quma-Xe2] === VRAM Accounting (Hard Ceiling: %.2f GiB) ===\n",
                     hard_limit_bytes / 1073741824.0);
        for (size_t i = 0; i < (size_t) Xe2VramCat::USM_HOST_PIN; ++i) {
            if (cat_bytes[i] > 0) {
                std::fprintf(out, "  %-16s : %12llu B (%8.2f MiB | %.4f GiB)\n",
                             cat_name((Xe2VramCat) i),
                             (unsigned long long) cat_bytes[i],
                             cat_bytes[i] / 1048576.0,
                             cat_bytes[i] / 1073741824.0);
            }
        }
        std::fprintf(out, "  %-16s : %12llu B (%8.2f MiB | %.4f GiB) | Peak: %.4f GiB | Margin: %.4f GiB\n",
                     "TOTAL DEVICE",
                     (unsigned long long) cur_device_bytes,
                     cur_device_bytes / 1048576.0,
                     cur_device_bytes / 1073741824.0,
                     peak_device_bytes / 1073741824.0,
                     (hard_limit_bytes - cur_device_bytes) / 1073741824.0);
        std::fprintf(out, "  %-16s : %12llu B (%8.2f MiB) | Peak: %.2f MiB (OS RAM, 0 VRAM)\n",
                     "USM Host Pinned",
                     (unsigned long long) cur_host_bytes,
                     cur_host_bytes / 1048576.0,
                     peak_host_bytes / 1048576.0);
    }
};

// ============================================================================
// 5. Shared Weight, State, Scratch & Speculative Tree ABI Structs
// ============================================================================
struct Xe2Float2 {
    float x;
    float y;
};
static_assert(sizeof(Xe2Float2) == 8, "Xe2Float2 must match OpenCL float2");

// Xe2-native quantized matrix descriptor:
//   W4A8_G32 (dtype=11): qs = [M/16][K/32][4][16] u32 (linear signed i4 via ^0x88888888u), sc = f16
//   LM4_G32  (dtype=23): qs = [M/16][K/32][4][16] u32 (raw linear 0..15 indices),          sc = f16
//   W8A8_G32:            qs = [M/16][K/32][8][16] u32,                                     sc = f16
struct Xe2WMat {
    const void     * qs     = nullptr; // USM Device pointer to packed weights
    const uint16_t * sc     = nullptr; // USM Device pointer to FP16 scales
    uint64_t         sc_off = 0;       // Byte offset (sc - qs) when contiguous in one slab
    uint32_t         M      = 0;
    uint32_t         K      = 0;
    uint32_t         dtype  = QUMA_W4A8_G32_SOA;
};

// Xe2-native VNNI-FP16 matrix descriptor for small F16 GEMMs (router, gdn_ba, DF2 conv_proj/sel_hidden):
//   data = [M/16][K/16][8][16] uint32 (each u32 packs 2 consecutive fp16 along K -> block_read8)
struct Xe2F16VnniMat {
    const uint32_t * data = nullptr;
    uint32_t         M    = 0;
    uint32_t         K    = 0;
};

struct Xe2LayerWeights {
    bool is_full_attn = false;
    bool has_ple      = false;

    // Hyper-Connections (hc_*_inject stays row-major F16 [4, 8192] because it is fused elementwise in hc_norm!)
    const float    * hc_attn_norm   = nullptr; // [8192] F32 (+1 folded)
    Xe2WMat          hc_attn_down{};           // [256, 8192] W4A8_G32 Xe2 SoA
    Xe2WMat          hc_attn_up{};             // [8192, 256] W4A8_G32 Xe2 SoA
    const uint16_t * hc_attn_inject = nullptr; // [4, 8192] row-major F16

    const float    * hc_ffn_norm    = nullptr; // [8192] F32 (+1 folded)
    Xe2WMat          hc_ffn_down{};            // [256, 8192] W4A8_G32 Xe2 SoA
    Xe2WMat          hc_ffn_up{};              // [8192, 256] W4A8_G32 Xe2 SoA
    const uint16_t * hc_ffn_inject  = nullptr; // [4, 8192] row-major F16

    // 30L GDN (linear_attention)
    Xe2WMat          gdn_qkvz{};               // [12288, 2048] W4A8_G32 Xe2 SoA
    Xe2WMat          gdn_out{};                // [2048, 4096]  W4A8_G32 Xe2 SoA
    Xe2F16VnniMat    gdn_ba{};                 // [64, 2048]    F16 VNNI-16
    const float    * gdn_conv1d     = nullptr; // [8192, 4] F32
    const float    * gdn_a          = nullptr; // [32] F32 (-exp(A_log))
    const float    * gdn_dt_bias    = nullptr; // [32] F32
    const float    * gdn_norm       = nullptr; // [128] F32 (1.0-centered, NEVER +1 fold!)

    // 10L GQA/QSA (full_attention)
    Xe2WMat          attn_qkv{};               // [9216, 2048] W4A8_G32 Xe2 SoA
    Xe2WMat          attn_o{};                 // [2048, 4096] W4A8_G32 Xe2 SoA
    Xe2WMat          idx_qk{};                 // [640, 2048]  W4A8_G32 Xe2 SoA
    const float    * attn_q_norm    = nullptr; // [256] F32 (+1 folded)
    const float    * attn_k_norm    = nullptr; // [256] F32 (+1 folded)
    const float    * idx_q_norm     = nullptr; // [128] F32
    const float    * idx_k_norm     = nullptr; // [128] F32

    // L=1 PLE only
    Xe2WMat          ple_key{};                // [8192, 2048] W4A8_G32 Xe2 SoA
    Xe2WMat          ple_value{};              // [2048, 2048] W4A8_G32 Xe2 SoA
    const float    * ple_norm_key   = nullptr; // [8192] F32 (+1 folded)
    const float    * ple_norm_query = nullptr; // [8192] F32 (+1 folded)
    const float    * ple_norm_conv  = nullptr; // [8192] F32 (+1 folded)
    const float    * ple_conv1d     = nullptr; // [8192, 4] F32 (dilation=3)

    // 40L MoE + Shared Expert
    Xe2F16VnniMat    router{};                 // [256, 2048] F16 VNNI-16
    Xe2WMat          shexp_gu{};               // [1024, 2048] W4A8_G32 Xe2 SoA
    Xe2WMat          shexp_dn{};               // [2048, 512]  W4A8_G32 Xe2 SoA
    const float    * shexp_gate     = nullptr; // [2048] F32
    const uint8_t  * moe_gu         = nullptr; // P1 4A (540,672) | P2 S8 (540,672) | P2 S10 (671,744 B/exp)
    const uint8_t  * moe_dn         = nullptr; // P1 Base-5 (335,872) | P2 S10 (335,872 B/exp)
    uint32_t         moe_gu_dtype   = QUMA_VPERM_2B_G256_SOA;
    uint32_t         moe_dn_dtype   = QUMA_BASE5_L125_G256_SOA;
};

struct Xe2TargetWeights {
    QumaHeader       hdr{};
    const float    * head_hc_norm = nullptr;   // [8192] F32
    Xe2WMat          head_hc_down{};           // [256, 8192] W4A8_G32 Xe2 SoA
    Xe2WMat          head_hc_up{};             // [8192, 256] W4A8_G32 Xe2 SoA
    Xe2WMat          lm_head{};                // [248320, 2048] W4A8_G32 Xe2 SoA
    Xe2LayerWeights  layers[40];
    int32_t          gdn_idx[40]  = {};
    int32_t          attn_idx[40] = {};
};

struct Xe2TargetState {
    void     * d_state_base = nullptr;
    size_t     state_bytes  = 0;
    int32_t    max_ctx      = 4096;
    float    * d_gdn_ssm[30]  = {};            // [32, 128, 128] F32 each (60.00 MiB total)
    float    * d_gdn_conv[30] = {};            // [3, 8192] F32 each (2.8125 MiB total)
    float    * d_ple_conv     = nullptr;       // [9, 8192] F32 (0.28125 MiB)
    uint16_t * d_kv_k[10]     = {};            // [max_ctx, 2, 256] FP16 each
    uint16_t * d_kv_v[10]     = {};            // [max_ctx, 2, 256] FP16 each
};

// Static Target Scratch Arena (Unified sequential X_q8 + X_ds -- zero Split-4!)
// Sized by xe2_target_scratch_bytes(max_n): 34 MiB (N=16) / 56 MiB (N=64) / 88 MiB (N=128).
struct Xe2TargetScratch {
    void      * d_scratch_base = nullptr;
    size_t      scratch_bytes  = 0;
    int32_t     max_n          = XE2_MAX_BATCH_N;

    uint32_t  * d_lut125      = nullptr;       // [128] u32
    float     * d_signs_in    = nullptr;       // [2048] F32
    float     * d_signs_mid   = nullptr;       // [512] F32

    float     * d_embd        = nullptr;       // [max_n, 2048]
    float     * d_ple_emb     = nullptr;       // [max_n, 2048]
    float     * d_ple_key     = nullptr;       // [max_n, 8192]
    float     * d_ple_val     = nullptr;       // [max_n, 2048]
    float     * d_ple_gated   = nullptr;       // [max_n, 8192]
    float     * d_ple_cin     = nullptr;       // [max_n, 8192]
    float     * d_res_hc      = nullptr;       // [max_n, 8192]
    float     * d_xn          = nullptr;       // [max_n, 8192]
    float     * d_hc_lo       = nullptr;       // [max_n, 256]
    float     * d_splitk_buf  = nullptr;       // Fixed 2 MiB (N<=64) or 4 MiB (N<=128) Split-K / GQA part buf
    float     * d_hc_inj      = nullptr;       // [max_n, 4]
    float     * d_hc_inj_part = nullptr;       // [max_n, 16]
    float     * d_mixed       = nullptr;       // [max_n, 2048]
    float     * d_qkvz        = nullptr;       // [max_n, 12288]
    float     * d_ba          = nullptr;       // [max_n, 64]
    float     * d_conv_out    = nullptr;       // [max_n, 8192]
    float     * d_attn_tmp    = nullptr;       // [max_n, 4096]
    float     * d_attn_o      = nullptr;       // [max_n, 4096]
    float     * d_gqa_part_o  = nullptr;       // Aliases d_splitk_buf (2.0 MiB -> up to 16 splits @ N=8!)
    Xe2Float2 * d_gqa_part_ml = nullptr;       // [max_n, 16, 16] float2 (32 KiB) for Split-KV GQA!
    float     * d_block_out   = nullptr;       // [max_n, 2048]
    float     * d_router_l    = nullptr;       // [max_n, 256]
    float     * d_shexp_gu    = nullptr;       // [max_n, 1024]
    float     * d_shexp_m     = nullptr;       // [max_n, 512]
    float     * d_shexp_o     = nullptr;       // [max_n, 2048]

    // Unified sequential G32 activation quant buffers (#185/#190):
    //   d_x_q8: [max_n, K/32, 16] uint16_t = 32 sequential int8/group (covers K up to 8192 -> 256 groups!)
    //   d_x_ds: [max_n, K/32]     Xe2Float2 (.x = dx, .y = dx * qsum)
    uint16_t  * d_x_q8        = nullptr;       // [max_n, 256 * 16] u16 (128 KiB @ max_n=16)
    Xe2Float2 * d_x_ds        = nullptr;       // [max_n, 256]      float2

    // MoE FWHT-256 + deduplication + deterministic pair reduction
    int32_t   * d_moe_xq8     = nullptr;       // [max_n, 512] i32 (2048 int8/tok)
    float     * d_moe_xsc     = nullptr;       // [max_n, 8]   F32
    float     * d_hmid        = nullptr;       // [max_n*8, 512]
    int32_t   * d_hq8p        = nullptr;       // [max_n*8, 140]
    float     * d_hsc         = nullptr;       // [max_n*8, 2]
    int32_t   * d_n_uniq      = nullptr;       // [4]
    int32_t   * d_ue          = nullptr;       // [max_n*8]
    int32_t   * d_uo          = nullptr;       // [max_n*8]
    int32_t   * d_uc          = nullptr;       // [max_n*8]
    int32_t   * d_pt          = nullptr;       // [max_n*8]
    int32_t   * d_tpid        = nullptr;       // [max_n*8]
    float     * d_pw          = nullptr;       // [max_n*8]
    float     * d_moe_pairs   = nullptr;       // [max_n*8, 2048]

    // Tree verify GDN saved activations & batched 30L commit tables
    float     * d_tap_feats         = nullptr; // [max_n, 10240]
    float     * d_gdn_qkv_save_all  = nullptr; // [30, 8, 8192]
    float     * d_gdn_conv_save_all = nullptr; // [30, 8, 8192]
    float     * d_gdn_ba_save_all   = nullptr; // [30, 8, 64]
    float     * d_gdn_ab_all30      = nullptr; // [30, 64] (gdn_a[32] | dt_bias[32])
    float     * d_gdn_qkv_save[30]  = {};
    float     * d_gdn_conv_save[30] = {};
    float     * d_gdn_ba_save[30]   = {};

    // Output logits & greedy argmax (N <= 8 in verify; prefill evaluates final token only)
    float     * d_logits      = nullptr;       // [8, 248320] (7.58 MiB)
    int32_t   * d_top1        = nullptr;       // [max_n]
    float     * d_top1_v      = nullptr;       // [max_n]
};

// DFlash2 Drafter GPU Weights / State / Scratch
enum class Xe2SelFmt : uint32_t {
    Q4_0 = 0,
    Q8_0 = 1,
    BF16 = 2,
};

struct Xe2DFlash2LayerWeights {
    const float   * attn_norm      = nullptr;  // [2048] F32
    const float   * attn_conv_base = nullptr;  // [2, 2, 2048] F32
    Xe2WMat         attn_conv_proj_w4{};       // [512, 2048] (Q4_0 mode)
    Xe2F16VnniMat   attn_conv_proj_f16{};      // [512, 2048] F16 VNNI-16 (W8A8 mode)
    Xe2WMat         attn_qkv{};                // FUSED [2560, 2048] (rows 0..2047=Q, 2048..2559=K|V)
    Xe2WMat         attn_kv_slice{};           // Zero-copy [512, 2048] sub-view at row_off=2048 (blk16=128)
    Xe2WMat         attn_o{};                  // [2048, 2048]
    const float   * attn_q_norm    = nullptr;  // [128] F32
    const float   * attn_k_norm    = nullptr;  // [128] F32

    const float   * ffn_norm       = nullptr;  // [2048] F32
    const float   * ffn_conv_base  = nullptr;  // [2, 2, 2048] F32
    Xe2WMat         ffn_conv_proj_w4{};        // [512, 2048] (Q4_0 mode)
    Xe2F16VnniMat   ffn_conv_proj_f16{};       // [512, 2048] F16 VNNI-16 (W8A8 mode)
    Xe2WMat         ffn_gu{};                  // FUSED [12288, 2048] (gate | up)
    Xe2WMat         ffn_down{};                // [2048, 6144]
};

struct Xe2DFlash2Weights {
    bool      is_w8         = true;            // true = W8A8_G32 (Q8_0 GGUF / BF16 safetensors), false = W4A8_G32 (Q4_0)
    bool      use_f16_small = true;
    Xe2SelFmt sel_fmt       = Xe2SelFmt::Q8_0;

    int32_t   n_layer       = 5;
    int32_t   dim           = 2048;
    int32_t   ffn_dim       = 6144;
    int32_t   n_head        = 16;
    int32_t   n_kv          = 2;
    int32_t   head_dim      = 128;
    int32_t   swa           = XE2_DF2_SWA;
    int32_t   block_size    = 8;
    int32_t   top_k         = 16;
    int32_t   rank          = 256;
    int32_t   causal        = 1;
    int32_t   mask_token_id = 248077;
    int32_t   target_layers[5] = { 20, 24, 28, 32, 36 };
    float     rms_eps       = 1e-6f;
    float     rope_theta    = 1e7f;

    const float            * enc_output_norm = nullptr;
    Xe2WMat                  fc{};                      // [2048, 10240]
    const float            * output_norm     = nullptr;
    Xe2WMat                  sel_hidden_w4{};           // [256, 2048] (Q4_0 mode)
    Xe2F16VnniMat            sel_hidden_f16{};          // [256, 2048] F16 VNNI-16 (W8A8 mode)
    Xe2DFlash2LayerWeights   layers[5];
};

struct Xe2DFlash2State {
    void     * d_kv_base = nullptr;
    size_t     kv_bytes  = 0;
    int32_t    ring_len  = XE2_DF2_SWA;        // Fixed 2048-slot SWA ring -> 10.00 MiB exact!
    uint16_t * d_kv_k[5] = {};                 // [2048, 2, 128] FP16 each
    uint16_t * d_kv_v[5] = {};                 // [2048, 2, 128] FP16 each
};

struct Xe2DFlash2Scratch {
    void      * d_scratch_base = nullptr;
    size_t      scratch_bytes  = 0;
    float     * d_tap_gather   = nullptr;      // [16, 10240]
    float     * d_inj_h        = nullptr;      // [16, 2048]
    float     * d_cur          = nullptr;      // [8, 2048]
    float     * d_norm         = nullptr;      // [16, 2048]
    float     * d_dyn          = nullptr;      // [8, 512]
    float     * d_qkv          = nullptr;      // [16, 2560]
    float     * d_q_rope       = nullptr;      // [8, 2048]
    float     * d_attn_o       = nullptr;      // [8, 2048]
    float     * d_proj_o       = nullptr;      // [8, 2048]
    float     * d_ffn_gu       = nullptr;      // [8, 12288]
    float     * d_gate         = nullptr;      // [7, 256]
    uint16_t  * d_x_q8         = nullptr;      // [16, 320 * 16] u16 (covers K=10240 -> 320 groups!)
    Xe2Float2 * d_x_ds         = nullptr;      // [16, 320] float2 (.x = dx, .y = dx*qsum for shared lm_head!)
    int32_t   * d_part_ids     = nullptr;      // [7, 256]
    float     * d_part_vals    = nullptr;      // [7, 256]
    int32_t   * d_top_ids      = nullptr;      // [7, 16]
    float     * d_top_vals     = nullptr;      // [7, 16]
    // Clobber-free ephemeral draft KV for circular SWA=2048 wrap at kv_ctx >= 2041 (#194):
    //   5 layers x 2(K,V) x [8, 2, 128] FP16 = 40 KiB total inside existing 3.00 MiB arena!
    uint16_t  * d_draft_k[5]   = {};
    uint16_t  * d_draft_v[5]   = {};
};

// Heavy-Light DFS Tree Descriptor (0 stack for chain, <= 1 slot for N<=6, <= 2 slots for N<=14)
struct Xe2DraftTree {
    int32_t  N              = 1;
    int32_t  tokens[16]     = {};
    int32_t  parent[16]     = {};
    int32_t  depth[16]      = {};
    uint64_t mask[16]       = {};
    int32_t  dfs_n_ops      = 0;
    int32_t  dfs_ops[32]    = {};
    int32_t  max_stack_used = 0;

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
            self(self, children[u][nc - 1]); // Heavy child last (tail call, no push)
        };
        dfs(dfs, 0);
    }

    // Populate Xe2StepMeta fields for tree verify (caller MUST hold fence-synced ownership of meta!)
    void write_to_meta(Xe2StepMeta & meta, int32_t kv_len) const {
        meta.kv_len    = kv_len;
        meta.n_tokens  = N;
        meta.dfs_n_ops = dfs_n_ops;
        for (int t = 0; t < N; ++t) {
            meta.pos[t]         = kv_len + depth[t];
            meta.tree_parent[t] = parent[t];
            meta.tree_mask[t]   = mask[t];
        }
        for (int i = 0; i < dfs_n_ops; ++i) meta.dfs_ops[i] = dfs_ops[i];
    }
};

// ============================================================================
// 6. Portable Host Scalar Helpers (FP16 / BF16 / Rademacher / Base-5 LUT125)
// ============================================================================
static inline size_t xe2_align_up(size_t n, size_t align = XE2_PTR_ALIGN) {
    return (n + align - 1ULL) & ~(align - 1ULL);
}

static inline float xe2_fp16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t out;
    if (e == 0) {
        if (m == 0) {
            out = s;
        } else {
            e = 1;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3FFu;
            out = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31u) {
        out = s | 0x7F800000u | (m << 13);
    } else {
        out = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

static inline uint16_t xe2_f32_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int      exp  = (int)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        mant = (mant | 0x800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x1000u) >> 13));
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    uint32_t r = mant + 0xFFFU + ((mant >> 13) & 1u);
    if (r & 0x800000u) {
        r = 0;
        ++exp;
        if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t) exp << 10) | (r >> 13));
}

static inline float xe2_bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t) b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline void xe2_make_rademacher(float * out, int K, uint32_t seed) {
    uint32_t s = seed;
    for (int i = 0; i < K; ++i) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        out[i] = (s & 1u) ? -1.0f : 1.0f;
    }
}

static inline void xe2_build_lut125(uint32_t out_lut[128]) {
    static constexpr int8_t ZC5[5] = { -121, -52, 0, 52, 121 };
    std::memset(out_lut, 0, 128 * sizeof(uint32_t));
    for (int i = 0; i < 125; ++i) {
        out_lut[i] = ((uint32_t)(uint8_t) ZC5[i % 5]) |
                     ((uint32_t)(uint8_t) ZC5[(i / 5) % 5] << 8) |
                     ((uint32_t)(uint8_t) ZC5[i / 25] << 16);
    }
}
