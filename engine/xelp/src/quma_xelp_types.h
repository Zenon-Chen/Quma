#pragma once
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-XeLP -- Shared Types, .qz4 Binary Format, Fence-Synced XeLpStepMeta ABI,
//              Hard Gate #6 (<= 11.20 GiB GPU VRAM / <= 12.00 GiB Total Runtime Memory),
//              KERNEL32-Only Process Memory Telemetry, and Weight/State/Scratch Descriptors
// Target: Intel UHD Graphics 770 (Alder Lake-S, Gen12.2 Xe-LP, PCI 0x8086:0x4680, Windows 11)

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <stdint.h>
#include <stddef.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <algorithm>

// ============================================================================
// 1. .qz4 / .quma v1/v2 Container Format (Binary-compatible with Quma-Xe2 P2!)
// ============================================================================
static constexpr uint64_t QUMA_MAGIC      = 0x003156344E455A51ULL; // "QZEN4V1\0"
static constexpr uint32_t QUMA_VERSION    = 1;
static constexpr uint32_t QUMA_VERSION_V2 = 2;
static constexpr uint32_t QUMA_VERSION_V3 = 3;
static constexpr uint64_t QUMA_ALIGN      = 256ULL;

enum QumaDType : uint32_t {
    QUMA_F32                 = 0,
    QUMA_F16                 = 1,
    QUMA_W4A8_G128_SOA       = 10, // Legacy Lane-32 SoA G128
    QUMA_W4A8_G32_SOA        = 11, // Raw .qz4: qs [M/32][K/32][32] uint4 + sc [M/32][K/32][32] f16 (4.50 bpw)
    QUMA_VPERM_2B_G256_SOA   = 20, // Legacy P1 MoE GU SoA (540,672 B/exp)
    QUMA_VPERM_2B_DN_SOA     = 21, // Legacy P1 MoE DN SoA (270,336 B/exp)
    QUMA_BASE5_L125_G256_SOA = 22, // Legacy P1 Base-5 DN SoA (335,872 B/exp)
    QUMA_LM4_G32_SOA         = 23, // P2 lm_head LM4_i8: [M/32][K/32][32][4] u32 linear 0..15 + f16 (4.50 bpw)
    QUMA_VQ4D_S8_G256_SOA    = 24, // P2 MoE GU S8 SoA:  540,672 B/exp (2.0625 bpw)
    QUMA_VQ4D_S10_G256_SOA   = 25, // P2 MoE S10 4+1 SoA: GU 671,744 B/exp / DN 335,872 B/exp (2.5625 bpw)
    QUMA_W8A8_G32_SOA        = 26, // Pure INT8 G32 SoA (DFlash2 W8A8: 8.50 bpw)
    // UHD 770 (Gen12.2 Xe-LP) Native Zero-SLM Pure-Bitwise SIMD8 DP4A Formats (.quma v3!):
    QUMA_UHD_2B_SHIFT_G256   = 30, // 2.0625 bpw 0-SLM 2-op shift {-3,-1,+1,+3} (GU 540,672 / DN 270,336 B/exp)
    QUMA_UHD_INT3_2P1_G256   = 31, // 3.0625 bpw 0-SLM 2+1 sym 8-lvl {-7..+7}   (GU 802,816 / DN 401,408 B/exp)
    QUMA_UHD_W4_SYM_G256     = 32, // 4.0625 bpw 0-SLM sym 16-lvl {-15..+15}    (GU 1,064,960 / DN 532,480 B/exp)
    QUMA_UHD_W4_SYM_G32      = 33, // 4.5000 bpw 0-SLM sym 16-lvl G32 Dense/lm_head (|0x08080808u, 21.04 dB!)
};

enum QumaFlags : uint32_t {
    QUMA_FLAG_NONE     = 0,
    QUMA_FLAG_FWHT_256 = 1u << 0,
    QUMA_FLAG_ON_CPU   = 1u << 1,
    QUMA_FLAG_MERGED   = 1u << 2,
};

enum QumaMoeMode : uint32_t {
    QUMA_MOE_MIXED_4A_BASE5  = 0,
    QUMA_MOE_ALL_4A          = 1,
    QUMA_MOE_P2_DEEP14_VQ4D  = 4, // Legacy Xe2 P2 <= 12 GiB: GU L0..25 S8 + GU L26..39 S10 + DN S10
    QUMA_MOE_P2_ZERO_VQ4D    = 5, // Legacy Xe2 P2: GU All S8 + DN All S10
    QUMA_MOE_P2_DEEP20_VQ4D  = 6, // Legacy Xe2 P2: GU L0..19 S8 + GU L20..39 S10 + DN S10
    QUMA_MOE_UHD_INT3        = 10, // UHD 770 0-SLM All-40L INT3_2P1 (3.0625b, 14.21 dB, 96.7% BW, ~13.9 GiB)
    QUMA_MOE_UHD_W4_SYM      = 11, // UHD 770 0-SLM All-40L W4_SYM_G256 (4.0625b, 19.66 dB, 96.3%/92.5% BW, ~17.6 GiB)
    QUMA_MOE_UHD_MIX_2B3B    = 12, // UHD 770 <=12 GiB Compact: L0..19 GU 2B_SHIFT + L20..39 GU & All DN INT3_2P1
    QUMA_MOE_UHD_MIX_3B4B    = 13, // UHD 770 Hybrid: L0..19 GU INT3_2P1 + L20..39 GU & All DN W4_SYM_G256 (~16.0 GiB)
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
// 2. Gen12.2 Xe-LP Architectural & Hard Gate #6 Memory Constants
// ============================================================================
static constexpr uint32_t XELP_LOCKED_VENDOR_ID      = 0x8086u; // Intel
static constexpr uint32_t XELP_LOCKED_DEVICE_ID      = 0x4680u; // Intel UHD Graphics 770 (Alder Lake-S)

// Gen12 / Xe-LP integrated GPU family check (strictly rejects non-Intel & Intel discrete Arc/DG1 GPUs)
static inline bool xelp_is_supported_xelp_igpu(uint32_t vid, uint32_t did) {
    if (vid != XELP_LOCKED_VENDOR_ID) return false;
    const uint32_t hi = did & 0xFF00u;
    // 0x46xx: Alder Lake (UHD 770/730/Iris Xe), 0xA7xx: Raptor Lake, 0x4Cxx: Rocket Lake, 0x9Axx: Tiger Lake
    return (hi == 0x4600u) || (hi == 0xA700u) || (hi == 0x4C00u) || (hi == 0x9A00u);
}

// Hard Gate #6: STRICT <= 12.00 GiB TOTAL runtime memory (WDDM GPU Shared+Local + Process PeakWorkingSet)!
static constexpr uint64_t XELP_HARD_TOTAL_MEM_BYTES  = 12ULL * 1024ULL * 1024ULL * 1024ULL; // 12.00 GiB total ceiling
static constexpr uint64_t XELP_HARD_VRAM_LIMIT_BYTES = 11468ULL * 1024ULL * 1024ULL;        // 11.20 GiB explicit GPU VRAM hard abort!
static constexpr uint64_t XELP_WARN_VRAM_LIMIT_BYTES = 10956ULL * 1024ULL * 1024ULL;        // 10.70 GiB explicit GPU VRAM warning
static constexpr size_t   XELP_SLAB_BYTES            = 128ULL * 1024ULL * 1024ULL;          // <= 128 MiB USM Device slabs
static constexpr size_t   XELP_LOAD_STAGE_HALF_BYTES = 16ULL * 1024ULL * 1024ULL;           // 16 MiB raw + 16 MiB pinned = 32 MiB peak!
static constexpr size_t   XELP_PTR_ALIGN             = 256ULL;                               // 256 B cacheline alignment

// MoE per-expert sizes (Legacy VQ4D-S8/S10 & UHD 770 Native Zero-SLM 8-lane SoA!)
static constexpr size_t   XELP_MOE_GU_S8_QS_BYTES      = 524288ULL;
static constexpr size_t   XELP_MOE_GU_S8_EX_BYTES      = 540672ULL; // 528 KiB/exp (2.0625 bpw)
static constexpr size_t   XELP_MOE_GU_S10_QS_BYTES     = 655360ULL;
static constexpr size_t   XELP_MOE_GU_S10_EX_BYTES     = 671744ULL; // 656 KiB/exp (2.5625 bpw)
static constexpr size_t   XELP_MOE_DN_S10_QS_BYTES     = 327680ULL;
static constexpr size_t   XELP_MOE_DN_S10_EX_BYTES     = 335872ULL; // 328 KiB/exp (2.5625 bpw)
static constexpr size_t   XELP_MOE_GU_2B_EX_BYTES      = 540672ULL; // 2.0625 bpw 0-SLM
static constexpr size_t   XELP_MOE_DN_2B_EX_BYTES      = 270336ULL;
static constexpr size_t   XELP_MOE_GU_INT3_EX_BYTES    = 802816ULL; // 3.0625 bpw 0-SLM (786432 + 16384)
static constexpr size_t   XELP_MOE_DN_INT3_EX_BYTES    = 401408ULL; // 3.0625 bpw 0-SLM (393216 + 8192)
static constexpr size_t   XELP_MOE_GU_W4SYM_EX_BYTES   = 1064960ULL;// 4.0625 bpw 0-SLM (1048576 + 16384)
static constexpr size_t   XELP_MOE_DN_W4SYM_EX_BYTES   = 532480ULL; // 4.0625 bpw 0-SLM (524288 + 8192)

static inline bool xelp_is_moe_dtype(uint32_t dt) {
    return dt == QUMA_VQ4D_S8_G256_SOA || dt == QUMA_VQ4D_S10_G256_SOA ||
           dt == QUMA_UHD_2B_SHIFT_G256 || dt == QUMA_UHD_INT3_2P1_G256 || dt == QUMA_UHD_W4_SYM_G256;
}

// DFlash2 circular SWA KV constants (fixed 10.00 MiB KV regardless of ctx)
static constexpr int32_t  XELP_DF2_SWA               = 2048;
static constexpr int32_t  XELP_DF2_SWA_MASK          = 2047;
static constexpr int32_t  XELP_MAX_VERIFY_N          = 8;
static constexpr int32_t  XELP_MAX_DRAFT_A           = 7;
static constexpr int32_t  XELP_DEFAULT_PREFILL_CHUNK = 64;  // WDDM TDR-safe (< 500 ms/submit) & saves 32 MiB VRAM vs 128!
static constexpr int32_t  XELP_MAX_BATCH_N           = 128;

static inline size_t xelp_align_up(size_t n, size_t align = XELP_PTR_ALIGN) {
    return (n + align - 1ULL) & ~(align - 1ULL);
}

static inline size_t xelp_splitk_buf_bytes(int32_t max_n) {
    (void) max_n;
    return 8ULL * 1024ULL * 1024ULL; // Covers 64-split GQA (8*16*64*256*4 = 8 MiB) & all Split-K GEMMs!
}

static inline size_t xelp_target_scratch_bytes(int32_t max_n) {
    const size_t mn        = (size_t)((max_n < 16) ? 16 : max_n);
    const size_t fixed_b   = 23ULL * 1024ULL * 1024ULL + xelp_splitk_buf_bytes(max_n);
    const size_t per_tok_b = 480ULL * 1024ULL;
    const size_t raw_b     = fixed_b + mn * per_tok_b;
    const size_t mb        = (raw_b + (1024ULL * 1024ULL) - 1ULL) / (1024ULL * 1024ULL);
    return (mb < 34ULL ? 34ULL : mb) * 1024ULL * 1024ULL;
}

// ============================================================================
// 3. Shared Host <-> OpenCL Kernel Control Block: XeLpStepMeta (512 B Exact!)
// ============================================================================
struct alignas(64) XeLpStepMeta {
    uint64_t tree_mask[16];    //   0..127: ancestor bitmasks (tree QSA GQA)
    int32_t  pos[16];          // 128..191: token positions (IMRoPE)
    int32_t  tree_parent[16];  // 192..255: parent idx (-1 = root) for tree PLE & GDN conv
    int32_t  dfs_ops[32];      // 256..383: Heavy-Light DFS bytecode (>=0 tok, -1..-10 PUSH, -11..-20 POP)
    int32_t  accept_path[16];  // 384..447: accepted node indices [0..accept_len-1]
    int32_t  kv_len;           // 448..451: Target QSA KV prefix len
    int32_t  df2_kv_ctx;       // 452..455: DFlash2 logical KV prefix for inject/commit (ring slot = p & 2047)
    int32_t  n_tokens;         // 456..459: active batch N (1..16)
    int32_t  dfs_n_ops;        // 460..463: valid length of dfs_ops[]
    int32_t  accept_len;       // 464..467: accepted path length n_acc (1..8)
    int32_t  draft_vocab;      // 468..471: active draft vocab (98304 / 163840 / 248320)
    int32_t  need_kv_compact;  // 472..475: 1 if non-contiguous tree branch, 0 if chain
    int32_t  df2_draft_kv_ctx; // 476..479: DFlash2 logical KV prefix for draft (decoupled for atomic commit+draft!)
    int32_t  gdn_defer_cnt;    // 480..483: Deferred GDN SSM writeback pending steps (0..3)
    int32_t  gdn_defer_flush;  // 484..487: 1 = flush deferred GDN SSM updates to VRAM on this step
    int32_t  _pad[6];          // 488..511: zero pad -> exact 512 B
};
static_assert(sizeof(XeLpStepMeta) == 512,                       "XeLpStepMeta must be exactly 512 bytes");
static_assert(offsetof(XeLpStepMeta, tree_mask)       == 0,      "offset tree_mask");
static_assert(offsetof(XeLpStepMeta, pos)             == 128,    "offset pos");
static_assert(offsetof(XeLpStepMeta, tree_parent)     == 192,    "offset tree_parent");
static_assert(offsetof(XeLpStepMeta, dfs_ops)         == 256,    "offset dfs_ops");
static_assert(offsetof(XeLpStepMeta, accept_path)     == 384,    "offset accept_path");
static_assert(offsetof(XeLpStepMeta, kv_len)          == 448,    "offset kv_len");
static_assert(offsetof(XeLpStepMeta, df2_kv_ctx)      == 452,    "offset df2_kv_ctx");
static_assert(offsetof(XeLpStepMeta, n_tokens)        == 456,    "offset n_tokens");
static_assert(offsetof(XeLpStepMeta, dfs_n_ops)       == 460,    "offset dfs_n_ops");
static_assert(offsetof(XeLpStepMeta, accept_len)      == 464,    "offset accept_len");
static_assert(offsetof(XeLpStepMeta, draft_vocab)     == 468,    "offset draft_vocab");
static_assert(offsetof(XeLpStepMeta, need_kv_compact) == 472,    "offset need_kv_compact");
static_assert(offsetof(XeLpStepMeta, df2_draft_kv_ctx)== 476,    "offset df2_draft_kv_ctx");
static_assert(offsetof(XeLpStepMeta, gdn_defer_cnt)   == 480,    "offset gdn_defer_cnt");
static_assert(offsetof(XeLpStepMeta, gdn_defer_flush) == 484,    "offset gdn_defer_flush");

// ============================================================================
// 4. KERNEL32.dll-Only Process Memory Telemetry (Hard Gate #6 Self-Check!)
//    Dynamically resolves K32GetProcessMemoryInfo from KERNEL32.dll (0 new DLLs!)
// ============================================================================
struct XeLpProcMemCountersEx {
    DWORD  cb;
    DWORD  PageFaultCount;
    SIZE_T PeakWorkingSetSize;
    SIZE_T WorkingSetSize;
    SIZE_T QuotaPeakPagedPoolUsage;
    SIZE_T QuotaPagedPoolUsage;
    SIZE_T QuotaPeakNonPagedPoolUsage;
    SIZE_T QuotaNonPagedPoolUsage;
    SIZE_T PagefileUsage;
    SIZE_T PeakPagefileUsage;
    SIZE_T PrivateUsage;
};

struct XeLpProcMemSnapshot {
    uint64_t working_set_bytes      = 0;
    uint64_t peak_working_set_bytes = 0;
    uint64_t private_bytes          = 0;
    uint64_t peak_pagefile_bytes    = 0;
    bool     valid                  = false;

    static XeLpProcMemSnapshot capture() {
        XeLpProcMemSnapshot snap{};
        using PfnK32GetProcMem = BOOL (WINAPI *)(HANDLE, void *, DWORD);
        static PfnK32GetProcMem fn = nullptr;
        static bool resolved = false;
        if (!resolved) {
            resolved = true;
            HMODULE hk32 = GetModuleHandleA("KERNEL32.dll");
            if (hk32) {
                FARPROC raw = GetProcAddress(hk32, "K32GetProcessMemoryInfo");
                if (raw) std::memcpy(&fn, &raw, sizeof(fn));
            }
        }
        if (!fn) return snap;
        XeLpProcMemCountersEx pmc{};
        pmc.cb = sizeof(pmc);
        if (fn(GetCurrentProcess(), &pmc, sizeof(pmc))) {
            snap.working_set_bytes      = (uint64_t) pmc.WorkingSetSize;
            snap.peak_working_set_bytes = (uint64_t) pmc.PeakWorkingSetSize;
            snap.private_bytes          = (uint64_t) pmc.PrivateUsage;
            snap.peak_pagefile_bytes    = (uint64_t) pmc.PeakPagefileUsage;
            snap.valid                  = true;
        }
        return snap;
    }
};

// ============================================================================
// 5. Hard <= 11.20 GiB Explicit GPU VRAM Guard (Hard Gate #6 <= 12.00 GiB Total)
// ============================================================================
enum class XeLpVramCat : uint32_t {
    TARGET_WEIGHTS = 0,
    TARGET_STATE   = 1,
    TARGET_SCRATCH = 2,
    DF2_WEIGHTS    = 3,
    DF2_KV         = 4,
    DF2_SCRATCH    = 5,
    OTHER_DEVICE   = 6,
    USM_HOST_PIN   = 7,
    COUNT          = 8,
};

struct XeLpVramTracker {
    uint64_t hard_limit_bytes   = XELP_HARD_VRAM_LIMIT_BYTES; // 11.20 GiB explicit GPU VRAM hard cap!
    uint64_t warn_limit_bytes   = XELP_WARN_VRAM_LIMIT_BYTES; // 10.70 GiB warning
    uint64_t cat_bytes[(size_t) XeLpVramCat::COUNT] = {};
    uint64_t cur_device_bytes   = 0;
    uint64_t peak_device_bytes  = 0;
    uint64_t cur_host_bytes     = 0;
    uint64_t peak_host_bytes    = 0;
    uint32_t device_alloc_count = 0;

    static const char * cat_name(XeLpVramCat c) {
        switch (c) {
            case XeLpVramCat::TARGET_WEIGHTS: return "TargetWeights";
            case XeLpVramCat::TARGET_STATE:   return "TargetState";
            case XeLpVramCat::TARGET_SCRATCH: return "TargetScratch";
            case XeLpVramCat::DF2_WEIGHTS:    return "DFlash2Weights";
            case XeLpVramCat::DF2_KV:         return "DFlash2KV";
            case XeLpVramCat::DF2_SCRATCH:    return "DFlash2Scratch";
            case XeLpVramCat::OTHER_DEVICE:   return "OtherDevice";
            case XeLpVramCat::USM_HOST_PIN:   return "UsmHostPinned";
            default:                          return "Unknown";
        }
    }

    bool can_allocate_device(uint64_t bytes) const {
        if (bytes > hard_limit_bytes) return false;
        return cur_device_bytes <= (hard_limit_bytes - bytes);
    }

    void reserve_or_abort(uint64_t bytes, XeLpVramCat cat, const char * tag) {
        if (cat == XeLpVramCat::USM_HOST_PIN) {
            cur_host_bytes += bytes;
            cat_bytes[(size_t) cat] += bytes;
            if (cur_host_bytes > peak_host_bytes) peak_host_bytes = cur_host_bytes;
            return;
        }
        if (!can_allocate_device(bytes)) {
            std::fprintf(stderr,
                "\n[Quma-XeLP] FATAL HARD-GATE #6 VRAM ABORT: allocation '%s' (%s, %.2f MiB) would push "
                "explicit GPU VRAM from %.4f GiB -> %.4f GiB > HARD LIMIT %.2f GiB (12.00 GiB total cap)!\n",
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
                "[Quma-XeLP] WARN: explicit GPU VRAM %.4f GiB > %.2f GiB target zone (tag=%s)\n",
                cur_device_bytes / 1073741824.0, warn_limit_bytes / 1073741824.0, tag ? tag : "unnamed");
        }
    }

    void release(uint64_t bytes, XeLpVramCat cat) {
        if (cat == XeLpVramCat::USM_HOST_PIN) {
            cur_host_bytes = (cur_host_bytes >= bytes) ? (cur_host_bytes - bytes) : 0;
        } else {
            cur_device_bytes = (cur_device_bytes >= bytes) ? (cur_device_bytes - bytes) : 0;
        }
        auto & cb = cat_bytes[(size_t) cat];
        cb = (cb >= bytes) ? (cb - bytes) : 0;
    }

    void print_report(FILE * out = stdout) const {
        if (hard_limit_bytes <= XELP_HARD_VRAM_LIMIT_BYTES) {
            std::fprintf(out, "[Quma-XeLP] === Memory Ledger (Compact Gate: <= %.2f GiB Total | <= %.2f GiB Explicit VRAM) ===\n",
                         XELP_HARD_TOTAL_MEM_BYTES / 1073741824.0, hard_limit_bytes / 1073741824.0);
        } else {
            std::fprintf(out, "[Quma-XeLP] === Memory Ledger (WDDM UMA Pool | Explicit VRAM Cap <= %.2f GiB) ===\n",
                         hard_limit_bytes / 1073741824.0);
        }
        for (size_t i = 0; i < (size_t) XeLpVramCat::USM_HOST_PIN; ++i) {
            if (cat_bytes[i] > 0) {
                std::fprintf(out, "  %-16s : %12llu B (%8.2f MiB | %.4f GiB)\n",
                             cat_name((XeLpVramCat) i),
                             (unsigned long long) cat_bytes[i],
                             cat_bytes[i] / 1048576.0,
                             cat_bytes[i] / 1073741824.0);
            }
        }
        std::fprintf(out, "  %-16s : %12llu B (%8.2f MiB | %.4f GiB) | Peak: %.4f GiB | CapMargin: %.4f GiB\n",
                     "TOTAL GPU VRAM",
                     (unsigned long long) cur_device_bytes,
                     cur_device_bytes / 1048576.0,
                     cur_device_bytes / 1073741824.0,
                     peak_device_bytes / 1073741824.0,
                     (hard_limit_bytes - cur_device_bytes) / 1073741824.0);
        std::fprintf(out, "  %-16s : %12llu B (%8.2f MiB) | Peak: %.2f MiB\n",
                     "USM Host Pinned",
                     (unsigned long long) cur_host_bytes,
                     cur_host_bytes / 1048576.0,
                     peak_host_bytes / 1048576.0);
        const auto pm = XeLpProcMemSnapshot::capture();
        if (pm.valid) {
            const uint64_t non_vram_priv_b = (pm.private_bytes > cur_device_bytes) ? (pm.private_bytes - cur_device_bytes) : 0ULL;
            const uint64_t peak_ws_or_pf   = (pm.peak_working_set_bytes > pm.peak_pagefile_bytes)
                                           ? pm.peak_working_set_bytes : pm.peak_pagefile_bytes;
            const uint64_t uma_peak_b      = (peak_ws_or_pf > peak_device_bytes) ? peak_ws_or_pf : peak_device_bytes;
            std::fprintf(out, "  %-16s : CurWS=%7.2f MiB | PeakWS=%7.2f MiB | Private=%7.2f MiB | PeakCommit=%7.2f MiB\n",
                         "Process Host RAM",
                         pm.working_set_bytes / 1048576.0,
                         pm.peak_working_set_bytes / 1048576.0,
                         pm.private_bytes / 1048576.0,
                         pm.peak_pagefile_bytes / 1048576.0);
            std::fprintf(out, "  %-16s : NonVramPriv=%6.2f MiB | UMA_PeakFootprint=%.4f GiB (WDDM UMA backs zeMemAllocDevice in Process WS/Priv)\n",
                         "UMA Gate #6 Est",
                         non_vram_priv_b / 1048576.0,
                         uma_peak_b / 1073741824.0);
        }
    }
};

// ============================================================================
// 6. Weight, State, Scratch & Speculative Tree ABI Structs
// ============================================================================
struct XeLpFloat2 {
    float x;
    float y;
};
static_assert(sizeof(XeLpFloat2) == 8, "XeLpFloat2 must match OpenCL float2");

// Xe-LP native quantized matrix descriptor:
//   W4A8_G32 (dtype=11): signed-shifted [M/SG][K/32][4][SG] u32 (0xF0F0F0F0u DP4A, ZERO qsum!) + f16 sc
//   LM4_G32  (dtype=23): raw linear 0..15 [M/SG][K/32][4][SG] u32 (2 KiB u32 dual SLM LUT) + f16 sc
//   W8A8_G32 (dtype=26): [M/SG][K/32][8][SG] u32 (pure INT8 DP4A) + f16 sc
struct XeLpWMat {
    const void     * qs     = nullptr;
    const uint16_t * sc     = nullptr;
    uint64_t         sc_off = 0;
    uint32_t         M      = 0;
    uint32_t         K      = 0;
    uint32_t         dtype  = QUMA_W4A8_G32_SOA;
};

// Xe-LP native FP16 packed matrix for small F16 GEMMs (router, gdn_ba, DF2 conv_proj/sel_hidden):
//   Phase 1 winner (+35.7%): SIMD16 16-lane SoA -> data = [M/16][K/8][4][16] uint32 (block_read4)
struct XeLpF16Mat {
    const uint32_t * data = nullptr;
    uint32_t         M    = 0;
    uint32_t         K    = 0;
};

struct XeLpLayerWeights {
    bool is_full_attn = false;
    bool has_ple      = false;

    // Hyper-Connections
    const float    * hc_attn_norm   = nullptr; // [8192] F32 (+1 folded)
    XeLpWMat         hc_attn_down{};           // [256, 8192] W4A8_G32
    XeLpWMat         hc_attn_up{};             // [8192, 256] W4A8_G32
    const uint16_t * hc_attn_inject = nullptr; // [4, 8192] row-major F16

    const float    * hc_ffn_norm    = nullptr; // [8192] F32 (+1 folded)
    XeLpWMat         hc_ffn_down{};            // [256, 8192] W4A8_G32
    XeLpWMat         hc_ffn_up{};              // [8192, 256] W4A8_G32
    const uint16_t * hc_ffn_inject  = nullptr; // [4, 8192] row-major F16

    // 30L GDN (linear_attention)
    XeLpWMat         gdn_qkvz{};               // [12288, 2048] W4A8_G32
    XeLpWMat         gdn_out{};                // [2048, 4096]  W4A8_G32
    XeLpF16Mat       gdn_ba{};                 // [64, 2048]    F16 packed
    const float    * gdn_conv1d     = nullptr; // [8192, 4] F32
    const float    * gdn_a          = nullptr; // [32] F32 (-exp(A_log))
    const float    * gdn_dt_bias    = nullptr; // [32] F32
    const float    * gdn_norm       = nullptr; // [128] F32 (1.0-centered, NEVER +1 fold!)

    // 10L GQA/QSA (full_attention)
    XeLpWMat         attn_qkv{};               // [9216, 2048] W4A8_G32
    XeLpWMat         attn_o{};                 // [2048, 4096] W4A8_G32
    XeLpWMat         idx_qk{};                 // [640, 2048]  W4A8_G32
    const float    * attn_q_norm    = nullptr; // [256] F32 (+1 folded)
    const float    * attn_k_norm    = nullptr; // [256] F32 (+1 folded)
    const float    * idx_q_norm     = nullptr; // [128] F32
    const float    * idx_k_norm     = nullptr; // [128] F32

    // L=1 PLE only
    XeLpWMat         ple_key{};                // [8192, 2048] W4A8_G32
    XeLpWMat         ple_value{};              // [2048, 2048] W4A8_G32
    const float    * ple_norm_key   = nullptr; // [8192] F32 (+1 folded)
    const float    * ple_norm_query = nullptr; // [8192] F32 (+1 folded)
    const float    * ple_norm_conv  = nullptr; // [8192] F32 (+1 folded)
    const float    * ple_conv1d     = nullptr; // [8192, 4] F32 (dilation=3)

    // 40L MoE + Shared Expert
    XeLpF16Mat       router{};                 // [256, 2048] F16 packed
    XeLpWMat         shexp_gu{};               // [1024, 2048] W4A8_G32
    XeLpWMat         shexp_dn{};               // [2048, 512]  W4A8_G32
    const float    * shexp_gate     = nullptr; // [2048] F32
    const uint8_t  * moe_gu         = nullptr; // VQ4D-S8 (540,672 B/exp) or VQ4D-S10 (671,744 B/exp)
    const uint8_t  * moe_dn         = nullptr; // VQ4D-S10 (335,872 B/exp)
    uint32_t         moe_gu_dtype   = QUMA_VQ4D_S8_G256_SOA;
    uint32_t         moe_dn_dtype   = QUMA_VQ4D_S10_G256_SOA;
};

struct XeLpTargetWeights {
    QumaHeader       hdr{};
    const float    * head_hc_norm = nullptr;   // [8192] F32
    XeLpWMat         head_hc_down{};           // [256, 8192] W4A8_G32
    XeLpWMat         head_hc_up{};             // [8192, 256] W4A8_G32
    XeLpWMat         lm_head{};                // [248320, 2048] LM4_i8 or W4A8_G32
    XeLpLayerWeights layers[40];
    int32_t          gdn_idx[40]  = {};
    int32_t          attn_idx[40] = {};
};

struct XeLpTargetState {
    void     * d_state_base   = nullptr;
    size_t     state_bytes    = 0;
    int32_t    max_ctx        = 4096;
    float    * d_gdn_ssm[30]  = {};            // [32, 128, 128] F32 each (60.00 MiB)
    float    * d_gdn_conv[30] = {};            // [3, 8192] F32 each (2.8125 MiB)
    float    * d_ple_conv     = nullptr;       // [9, 8192] F32 (0.28125 MiB)
    uint16_t * d_kv_k[10]     = {};            // [max_ctx, 2, 256] FP16 each
    uint16_t * d_kv_v[10]     = {};            // [max_ctx, 2, 256] FP16 each
};

struct XeLpTargetScratch {
    void       * d_scratch_base = nullptr;
    size_t       scratch_bytes  = 0;
    int32_t      max_n          = XELP_DEFAULT_PREFILL_CHUNK;

    float      * d_signs_in     = nullptr;     // [2048] F32
    float      * d_signs_mid    = nullptr;     // [512] F32

    float      * d_embd         = nullptr;     // [max_n, 2048]
    float      * d_ple_emb      = nullptr;     // [max_n, 2048]
    float      * d_ple_key      = nullptr;     // [max_n, 8192]
    float      * d_ple_val      = nullptr;     // [max_n, 2048]
    float      * d_ple_gated    = nullptr;     // [max_n, 8192]
    float      * d_ple_cin      = nullptr;     // [max_n, 8192]
    float      * d_res_hc       = nullptr;     // [max_n, 8192]
    float      * d_xn           = nullptr;     // [max_n, 8192]
    float      * d_hc_lo        = nullptr;     // [max_n, 256] (unused FP32; sub-aliased as d_hc_lo_q8 + d_hc_lo_sc!)
    uint32_t   * d_hc_lo_q8     = nullptr;     // Aliases d_hc_lo[0 .. align_up(max_n*256)) -> 0-race HC_UP input!
    float      * d_hc_lo_sc     = nullptr;     // Aliases d_hc_lo[align_up(max_n*256) ..)   -> [max_n, 8] float!
    float      * d_splitk_buf   = nullptr;     // 2 MiB (N<=64) / 4 MiB (N<=128)
    float      * d_hc_inj       = nullptr;     // [max_n, 4]
    float      * d_hc_inj_part  = nullptr;     // [max_n, 16]
    float      * d_mixed        = nullptr;     // [max_n, 2048]
    float      * d_qkvz         = nullptr;     // [max_n, 12288]
    float      * d_ba           = nullptr;     // [max_n, 64]
    float      * d_conv_out     = nullptr;     // [max_n, 8192]
    float      * d_attn_tmp     = nullptr;     // [max_n, 4096]
    float      * d_attn_o       = nullptr;     // [max_n, 4096]
    float      * d_gqa_part_o   = nullptr;     // Aliases d_splitk_buf
    XeLpFloat2 * d_gqa_part_ml  = nullptr;     // [max_n, 16, 16] float2
    float      * d_block_out    = nullptr;     // [max_n, 2048]
    float      * d_router_l     = nullptr;     // [max_n, 256]
    float      * d_shexp_gu     = nullptr;     // [max_n, 1024]
    float      * d_shexp_m      = nullptr;     // [max_n, 512]
    float      * d_shexp_o      = nullptr;     // [max_n, 2048]

    // Unified zero-qsum G32 INT8 activation buffers (0xF0F0F0F0u W4A8 + LM4 + W8A8!):
    //   d_x_q8: [max_n, 256 * 8] uint32_t (sequential 32 int8 per group, up to K=8192)
    //   d_x_sc: [max_n, 256]     float (decode [N][G] OR prefill transposed [G][N]!)
    uint32_t   * d_x_q8         = nullptr;
    float      * d_x_sc         = nullptr;

    // MoE FWHT-256 + deduplication + deterministic pair reduction (0-padding flat H_q8!)
    int32_t    * d_moe_xq8      = nullptr;     // [max_n, 512] i32
    float      * d_moe_xsc      = nullptr;     // [max_n, 8]   F32
    float      * d_hmid         = nullptr;     // [max_n*8, 512]
    int32_t    * d_hq8_flat     = nullptr;     // [max_n*8, 128] i32 (0-padding for VQ4D-S10!)
    float      * d_hsc          = nullptr;     // [max_n*8, 2]   F32
    int32_t    * d_n_uniq       = nullptr;     // [4]
    int32_t    * d_ue           = nullptr;     // [max_n*8]
    int32_t    * d_uo           = nullptr;     // [max_n*8]
    int32_t    * d_uc           = nullptr;     // [max_n*8]
    int32_t    * d_pt           = nullptr;     // [max_n*8]
    int32_t    * d_tpid         = nullptr;     // [max_n*8]
    float      * d_pw           = nullptr;     // [max_n*8]
    float      * d_moe_pairs    = nullptr;     // [max_n*8, 2048]

    // Tree verify GDN saved activations & batched 30L commit tables
    float      * d_tap_feats         = nullptr; // [max_n, 10240]
    float      * d_gdn_qkv_save_all  = nullptr; // [30, 8, 8192]
    float      * d_gdn_conv_save_all = nullptr; // [30, 8, 8192]
    float      * d_gdn_ba_save_all   = nullptr; // [30, 8, 64]
    float      * d_gdn_ab_all30      = nullptr; // [30, 64]
    float      * d_gdn_qkv_save[30]  = {};
    float      * d_gdn_conv_save[30] = {};
    float      * d_gdn_ba_save[30]   = {};

    // Output logits & greedy argmax
    float      * d_logits       = nullptr;     // [8, 248320] (7.58 MiB)
    int32_t    * d_top1         = nullptr;     // [max_n]
    float      * d_top1_v       = nullptr;     // [max_n]
};

enum class XeLpSelFmt : uint32_t {
    Q4_0 = 0,
    Q8_0 = 1,
    BF16 = 2,
};

struct XeLpDFlash2LayerWeights {
    const float * attn_norm      = nullptr;    // [2048] F32
    const float * attn_conv_base = nullptr;    // [2, 2, 2048] F32
    XeLpWMat      attn_conv_proj_w4{};         // [512, 2048] (Q4_0 mode)
    XeLpF16Mat    attn_conv_proj_f16{};        // [512, 2048] F16 packed (W8A8 mode)
    XeLpWMat      attn_qkv{};                  // FUSED [2560, 2048]
    XeLpWMat      attn_kv_slice{};             // Zero-copy [512, 2048] at row_off=2048
    XeLpWMat      attn_o{};                    // [2048, 2048]
    const float * attn_q_norm    = nullptr;    // [128] F32
    const float * attn_k_norm    = nullptr;    // [128] F32

    const float * ffn_norm       = nullptr;    // [2048] F32
    const float * ffn_conv_base  = nullptr;    // [2, 2, 2048] F32
    XeLpWMat      ffn_conv_proj_w4{};          // [512, 2048]
    XeLpF16Mat    ffn_conv_proj_f16{};         // [512, 2048]
    XeLpWMat      ffn_gu{};                    // FUSED [12288, 2048]
    XeLpWMat      ffn_down{};                  // [2048, 6144]
};

struct XeLpDFlash2Weights {
    bool       is_w8            = true;
    bool       use_f16_small    = true;
    XeLpSelFmt sel_fmt          = XeLpSelFmt::Q8_0;

    int32_t    n_layer          = 5;
    int32_t    dim              = 2048;
    int32_t    ffn_dim          = 6144;
    int32_t    n_head           = 16;
    int32_t    n_kv             = 2;
    int32_t    head_dim         = 128;
    int32_t    swa              = XELP_DF2_SWA;
    int32_t    block_size       = 8;
    int32_t    top_k            = 16;
    int32_t    rank             = 256;
    int32_t    causal           = 1;
    int32_t    mask_token_id    = 248077;
    int32_t    target_layers[5] = { 20, 24, 28, 32, 36 };
    float      rms_eps          = 1e-6f;
    float      rope_theta       = 1e7f;

    const float            * enc_output_norm = nullptr;
    XeLpWMat                 fc{};             // [2048, 10240]
    const float            * output_norm     = nullptr;
    XeLpWMat                 sel_hidden_w4{};  // [256, 2048]
    XeLpF16Mat               sel_hidden_f16{}; // [256, 2048]
    XeLpDFlash2LayerWeights  layers[5];
};

struct XeLpDFlash2State {
    void     * d_kv_base = nullptr;
    size_t     kv_bytes  = 0;
    int32_t    ring_len  = XELP_DF2_SWA;       // Fixed 10.00 MiB circular SWA=2048 KV!
    uint16_t * d_kv_k[5] = {};
    uint16_t * d_kv_v[5] = {};
};

struct XeLpDFlash2Scratch {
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
    uint32_t  * d_x_q8         = nullptr;      // [16, 320 * 8] u32 (up to K=10240!)
    float     * d_x_sc         = nullptr;      // [16, 320] F32 (zero-qsum!)
    int32_t   * d_part_ids     = nullptr;      // [7, 256]
    float     * d_part_vals    = nullptr;      // [7, 256]
    int32_t   * d_top_ids      = nullptr;      // [7, 16]
    float     * d_top_vals     = nullptr;      // [7, 16]
    uint16_t  * d_draft_k[5]   = {};           // Clobber-free SWA wrap scratch (40 KiB)
    uint16_t  * d_draft_v[5]   = {};
};

// Heavy-Light DFS Tree Descriptor (0 stack for chain, <= 1 slot for N<=6, <= 2 slots for N<=14)
struct XeLpDraftTree {
    int32_t  N              = 1;
    int32_t  tokens[16]     = {};
    int32_t  parent[16]     = {};
    int32_t  depth[16]      = {};
    uint64_t mask[16]       = {};
    int32_t  dfs_n_ops      = 0;
    int32_t  dfs_ops[32]    = {};
    int32_t  max_stack_used = 0;
    int32_t  draft_q_ids[16][16]  = {}; // Top-16 draft candidate IDs per node (for lossless rejection sampling)
    float    draft_q_prob[16][16] = {}; // Normalized draft proposal distribution q_u(x) over top-16
    bool     has_draft_q[16]      = {};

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
            if (nc == 1) { self(self, children[u][0]); return; }
            const int slot = next_slot++;
            if (next_slot > max_stack_used) max_stack_used = next_slot;
            dfs_ops[dfs_n_ops++] = -(slot + 1); // PUSH(slot)
            for (int c = 0; c < nc - 1; ++c) {
                if (c > 0) dfs_ops[dfs_n_ops++] = -(slot + 11); // POP(slot)
                self(self, children[u][c]);
            }
            dfs_ops[dfs_n_ops++] = -(slot + 11); // POP(slot)
            --next_slot;
            self(self, children[u][nc - 1]); // Heavy child last
        };
        dfs(dfs, 0);
    }

    void write_to_meta(XeLpStepMeta & meta, int32_t kv_len) const {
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
// 7. Portable UTF-8 Win32 File Helpers & Scalar Helpers (FP16 / BF16 / W4 Pack)
// ============================================================================
static inline std::wstring xelp_utf8_to_wide(const char * utf8) {
    if (!utf8 || !utf8[0]) return {};
    int wn = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8, -1, nullptr, 0);
    if (wn > 0) {
        std::wstring ws((size_t)(wn - 1), L'\0');
        if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8, -1, &ws[0], wn) > 0) return ws;
    }
    wn = MultiByteToWideChar(CP_ACP, 0, utf8, -1, nullptr, 0);
    if (wn <= 0) return {};
    std::wstring ws((size_t)(wn - 1), L'\0');
    MultiByteToWideChar(CP_ACP, 0, utf8, -1, &ws[0], wn);
    return ws;
}

static inline FILE * xelp_fopen_utf8(const char * utf8_path, const wchar_t * wmode) {
    if (!utf8_path || !utf8_path[0] || !wmode) return nullptr;
    const std::wstring wp = xelp_utf8_to_wide(utf8_path);
    if (wp.empty()) return nullptr;
    return _wfopen(wp.c_str(), wmode);
}

static inline HANDLE xelp_create_file_read_utf8(const char * utf8_path, DWORD flags = FILE_FLAG_RANDOM_ACCESS) {
    if (!utf8_path || !utf8_path[0]) return INVALID_HANDLE_VALUE;
    const std::wstring wp = xelp_utf8_to_wide(utf8_path);
    if (wp.empty()) return INVALID_HANDLE_VALUE;
    return CreateFileW(wp.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, flags, nullptr);
}

static inline float xelp_fp16_to_f32(uint16_t h) {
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

static inline uint16_t xelp_f32_to_fp16(float f) {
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

static inline float xelp_bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t) b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline void xelp_make_rademacher(float * out, int K, uint32_t seed) {
    uint32_t s = seed;
    for (int i = 0; i < K; ++i) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        out[i] = (s & 1u) ? -1.0f : 1.0f;
    }
}

// Convert linear .qz4 unsigned offset-8 uint32 (8 nibbles u0..u7) -> Xe-LP signed-shifted DP4A uint32:
//   byte[i] = ((u[i] ^ 8) << 4) | (u[i+4] ^ 8)   for i = 0..3
// In kernel:
//   b0 =  w       & 0xF0F0F0F0u  -> signed int8x4 = 16 * [q0, q1, q2, q3]
//   b1 = (w << 4) & 0xF0F0F0F0u  -> signed int8x4 = 16 * [q4, q5, q6, q7]
//   dp4a(b0, x0) + dp4a(b1, x1) == 16 * dot(q, x), exact zero-qsum!
static inline uint32_t xelp_repack_w4_shifted_u32(uint32_t linear_u4) {
    const uint32_t s = linear_u4 ^ 0x88888888u; // 8 signed 4-bit two's-complement nibbles [q0..q7]
    const uint32_t q0 = (s >>  0) & 0xFu, q1 = (s >>  4) & 0xFu;
    const uint32_t q2 = (s >>  8) & 0xFu, q3 = (s >> 12) & 0xFu;
    const uint32_t q4 = (s >> 16) & 0xFu, q5 = (s >> 20) & 0xFu;
    const uint32_t q6 = (s >> 24) & 0xFu, q7 = (s >> 28) & 0xFu;
    return ((q0 << 4) | q4)
         | (((q1 << 4) | q5) << 8)
         | (((q2 << 4) | q6) << 16)
         | (((q3 << 4) | q7) << 24);
}

// Convert linear unsigned 0..15 code (two's-comp sign-bit-flipped for sym16 {-15..+15}) -> Xe-LP W4_SYM uint32:
//   Input linear nibbles are ALREADY 4-bit two's complement codes c in 0..15 where (c<<4)|0x08 = 8*{+1,+3..+15,-15..-1}!
static inline uint32_t xelp_repack_w4_sym_u32(uint32_t linear_u4) {
    const uint32_t q0 = (linear_u4 >>  0) & 0xFu, q1 = (linear_u4 >>  4) & 0xFu;
    const uint32_t q2 = (linear_u4 >>  8) & 0xFu, q3 = (linear_u4 >> 12) & 0xFu;
    const uint32_t q4 = (linear_u4 >> 16) & 0xFu, q5 = (linear_u4 >> 20) & 0xFu;
    const uint32_t q6 = (linear_u4 >> 24) & 0xFu, q7 = (linear_u4 >> 28) & 0xFu;
    return ((q0 << 4) | q4)
         | (((q1 << 4) | q5) << 8)
         | (((q2 << 4) | q6) << 16)
         | (((q3 << 4) | q7) << 24);
}
