// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-5800H — Complete Backend-Agnostic Engine Verification Suite (MockBackend)
// Verifies:
//   1. Full 878-tensor Qwen4-35B-A3B + blk.40 MTP synthetic .quma load (require_all_trunk=true)
//   2. State + scratch VRAM budgets (< 0.5 GiB @ 4K and 16K ctx)
//   3. Static graph construction for ALL NT = 1..8 (incl. NT = 3), both seq & tree modes:
//      exact dispatch counts, zero null VAs, Wave64 bx%64==0, 512B LDS quantum, kernargs <= 128B
//   4. MoE quantization mode routing (ALL_W4G64 zero-FWHT vs MIXED_4ABM_BASE5 FWHT-256)
//   5. Direct immediate-dispatch prefill (ZERO graph captures/leaks) + MTP KV-only prompt mirror
//   6. Fast-MTP speculative accept / partial-accept / full-reject / adaptive EMA bypass + verify_speculative_parity
//   7. Non-contiguous tree branch commit (2-launch 30L GDN commit + 10L QSA KV compaction)
//   8. 2x greedy determinism + BATCH vs SEQ prefill parity + X-Ray profile + 0 leaks on shutdown
#include "quma_engine.hpp"
#include "quma_mock_backend.hpp"
#include "quma_tokenizer.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

using namespace quma;

static int g_failures = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); \
        ++g_failures; \
    } \
} while (0)

// ============================================================================
// Synthetic Full-878-Tensor .quma Generator (40 Trunk Layers + L1 PLE + blk.40 MTP)
// Uses vocab_size=256 (multiple of 64) so entire synthetic file is < 2 MiB while
// exercising 100% of require_all_trunk=true, dual-heap UMA+GTT split, and mmap tok_embd!
// ============================================================================
static uint16_t synth_f32_to_fp16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t s = (x >> 16) & 0x8000u;
    const int32_t  e = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    const uint32_t m = (x >> 13) & 0x3FFu;
    if (e <= 0) return (uint16_t) s;
    if (e >= 31) return (uint16_t)(s | 0x7C00u);
    return (uint16_t)(s | ((uint32_t) e << 10) | m);
}

static bool write_full_synth_quma(const char * path, uint32_t moe_mode, bool with_mtp,
                                  int per_layer_variant = 0, uint32_t lm_dtype = QUMA_W4A16_G32_SOA,
                                  bool tag_tok_embd_id = false) {
    constexpr uint32_t VOCAB = 256; // exact multiple of 64!
    std::vector<QumaTensorDesc> descs;
    uint64_t uma_off = 0;
    uint64_t gtt_off = 0;

    auto add_tensor = [&](const std::string & name, uint32_t dtype, uint32_t flags,
                          uint64_t nbytes, uint64_t sc_off = 0, uint32_t stride = 0,
                          uint32_t layer = 0xFFFFFFFFu) {
        QumaTensorDesc d{};
        std::strncpy(d.name, name.c_str(), sizeof(d.name) - 1);
        d.dtype        = dtype;
        d.flags        = flags;
        d.ndim         = 2;
        d.nbytes       = nbytes;
        d.scales_off   = sc_off;
        d.layer_idx    = layer;
        d.stride_bytes = stride;
        if (flags & QUMA_FLAG_ON_CPU) {
            d.offset = 0;
        } else if (flags & QUMA_FLAG_GTT_OK) {
            d.offset = gtt_off; // shifted by uma_arena_bytes below
            gtt_off  = (gtt_off + nbytes + QUMA_ALIGN - 1ULL) & ~(QUMA_ALIGN - 1ULL);
        } else {
            d.offset = uma_off;
            uma_off  = (uma_off + nbytes + QUMA_ALIGN - 1ULL) & ~(QUMA_ALIGN - 1ULL);
        }
        descs.push_back(d);
    };

    const uint32_t gu_dt = (moe_mode == QUMA_MOE_ALL_W4G64) ? QUMA_W4A16_G64_SOA
                         : (moe_mode == QUMA_MOE_ALL_BASE5) ? QUMA_BASE5_F16_G256_SOA
                         : (moe_mode == QUMA_MOE_ALL_4A_EXACT) ? QUMA_4A_EXACT_F16_SOA
                                                               : QUMA_4A_BITMASK_F16_SOA;
    const uint32_t dn_dt = (moe_mode == QUMA_MOE_ALL_W4G64) ? QUMA_W4A16_G64_SOA
                         : (moe_mode == QUMA_MOE_ALL_4ABM)  ? QUMA_4A_BITMASK_F16_SOA
                         : (moe_mode == QUMA_MOE_ALL_4A_EXACT) ? QUMA_4A_EXACT_F16_SOA
                                                               : QUMA_BASE5_F16_G256_SOA;

    // Global head + lm_head (in UMA; lm_head has real W4A16_G32_SOA dimensions for byte-exact slice tests!)
    constexpr uint64_t LM_QS_BYTES = (VOCAB / 64ULL) * 64ULL * 64ULL * 16ULL; // 262144 B
    constexpr uint64_t LM_SC_BYTES = (VOCAB / 64ULL) * 64ULL * 64ULL * 2ULL;  //  32768 B
    add_tensor("head.hc_norm", QUMA_F32,          QUMA_FLAG_NONE, 256);
    add_tensor("head.hc_down", QUMA_W4A16_G32_SOA, QUMA_FLAG_NONE, 512, 256);
    add_tensor("head.hc_up",   QUMA_W4A16_G32_SOA, QUMA_FLAG_NONE, 512, 256);
    const uint64_t lm_uma_off = uma_off;
    add_tensor("lm_head",      lm_dtype,          QUMA_FLAG_NONE, LM_QS_BYTES + LM_SC_BYTES, LM_QS_BYTES);

    auto add_layer = [&](int L, bool is_full, bool has_ple, bool is_mtp) {
        const std::string p = "L" + std::to_string(L) + ".";
        const uint32_t base_fl = is_mtp ? QUMA_FLAG_MTP_LAYER : QUMA_FLAG_NONE;
        const uint32_t moe_fl  = (L >= 36 && !is_mtp) ? (base_fl | QUMA_FLAG_GTT_OK) : base_fl;

        add_tensor(p + "hc_attn_norm",   QUMA_F32,           base_fl, 256, 0, 0, (uint32_t) L);
        add_tensor(p + "hc_attn_down",   QUMA_W4A16_G32_SOA, base_fl, 512, 256, 0, (uint32_t) L);
        add_tensor(p + "hc_attn_up",     QUMA_W4A16_G32_SOA, base_fl, 512, 256, 0, (uint32_t) L);
        add_tensor(p + "hc_attn_inject", QUMA_F16,           base_fl, 256, 0, 0, (uint32_t) L);
        add_tensor(p + "hc_ffn_norm",    QUMA_F32,           base_fl, 256, 0, 0, (uint32_t) L);
        add_tensor(p + "hc_ffn_down",    QUMA_W4A16_G32_SOA, base_fl, 512, 256, 0, (uint32_t) L);
        add_tensor(p + "hc_ffn_up",      QUMA_W4A16_G32_SOA, base_fl, 512, 256, 0, (uint32_t) L);
        add_tensor(p + "hc_ffn_inject",  QUMA_F16,           base_fl, 256, 0, 0, (uint32_t) L);

        if (!is_full) {
            add_tensor(p + "gdn_qkvz",    QUMA_W4A16_G32_SOA, base_fl, 512, 256, 0, (uint32_t) L);
            add_tensor(p + "gdn_ba",      QUMA_F16,           base_fl, 256, 0, 0, (uint32_t) L);
            add_tensor(p + "gdn_conv1d",  QUMA_F32,           base_fl, 256, 0, 0, (uint32_t) L);
            add_tensor(p + "gdn_a",       QUMA_F32,           base_fl, 256, 0, 0, (uint32_t) L);
            add_tensor(p + "gdn_dt_bias", QUMA_F32,           base_fl, 256, 0, 0, (uint32_t) L);
            add_tensor(p + "gdn_norm",    QUMA_F32,           base_fl, 256, 0, 0, (uint32_t) L);
            add_tensor(p + "gdn_out",     QUMA_W4A16_G32_SOA, base_fl, 512, 256, 0, (uint32_t) L);
        } else {
            add_tensor(p + "attn_qkv",    QUMA_W4A16_G32_SOA, base_fl, 512, 256, 0, (uint32_t) L);
            add_tensor(p + "attn_q_norm", QUMA_F32,           base_fl, 256, 0, 0, (uint32_t) L);
            add_tensor(p + "attn_k_norm", QUMA_F32,           base_fl, 256, 0, 0, (uint32_t) L);
            add_tensor(p + "attn_o",      QUMA_W4A16_G32_SOA, base_fl, 512, 256, 0, (uint32_t) L);
            add_tensor(p + "idx_qk",      QUMA_W4A16_G32_SOA, base_fl, 512, 256, 0, (uint32_t) L);
            add_tensor(p + "idx_q_norm",  QUMA_F32,           base_fl, 256, 0, 0, (uint32_t) L);
            add_tensor(p + "idx_k_norm",  QUMA_F32,           base_fl, 256, 0, 0, (uint32_t) L);
        }
        if (has_ple) {
            add_tensor(p + "ple_key",        QUMA_W4A16_G32_SOA, base_fl, 512, 256, 0, (uint32_t) L);
            add_tensor(p + "ple_value",      QUMA_W4A16_G32_SOA, base_fl, 512, 256, 0, (uint32_t) L);
            add_tensor(p + "ple_norm_key",   QUMA_F32,           base_fl, 256, 0, 0, (uint32_t) L);
            add_tensor(p + "ple_norm_query", QUMA_F32,           base_fl, 256, 0, 0, (uint32_t) L);
            add_tensor(p + "ple_norm_conv",  QUMA_F32,           base_fl, 256, 0, 0, (uint32_t) L);
            add_tensor(p + "ple_conv1d",     QUMA_F32,           base_fl, 256, 0, 0, (uint32_t) L);
        }
        add_tensor(p + "router",     QUMA_F16,           base_fl, 256, 0, 0, (uint32_t) L);
        add_tensor(p + "shexp_gu",   QUMA_W4A16_G32_SOA, base_fl, 512, 256, 0, (uint32_t) L);
        add_tensor(p + "shexp_dn",   QUMA_W4A16_G32_SOA, base_fl, 512, 256, 0, (uint32_t) L);
        add_tensor(p + "shexp_gate", QUMA_F32,           base_fl, 256, 0, 0, (uint32_t) L);
        uint32_t l_gu = gu_dt;
        uint32_t l_dn = dn_dt;
        if (moe_mode == QUMA_MOE_PER_LAYER_MIX && !is_mtp) {
            if (per_layer_variant == 0) {
                // M3 hybrid_b5: 4A-Exact GU + Base-5 DN on 28 sensitive layers
                static const bool b5_dn[40] = {
                    1,1,1,1,1,1,1,1,1,1, 0,1,0,0,0,1,0,0,0,1,
                    1,0,0,1,1,0,0,1,1,0, 1,1,1,1,1,1,1,1,1,1
                };
                l_gu = QUMA_4A_EXACT_F16_SOA;
                l_dn = b5_dn[L] ? QUMA_BASE5_F16_G256_SOA : QUMA_4A_EXACT_F16_SOA;
            } else if (per_layer_variant == 1) {
                // M4 sens_w4: W4G64 on L0 GU+DN, L1 DN, L39 DN + Base-5 DN on L2,3,36,37,38
                l_gu = (L == 0) ? QUMA_W4A16_G64_SOA : QUMA_4A_EXACT_F16_SOA;
                l_dn = (L == 0 || L == 1 || L == 39) ? QUMA_W4A16_G64_SOA
                     : (L == 2 || L == 3 || L == 36 || L == 37 || L == 38) ? QUMA_BASE5_F16_G256_SOA
                                                                           : QUMA_4A_EXACT_F16_SOA;
            } else {
                // Phase 9B p9_deep12_dn4: 12L GU {26,28,30..39} + 4L DN {26,36,37,39} VQ4D-S10, rest VQ4D-S8!
                const bool s10_gu = (L == 26 || L == 28 || L >= 30);
                const bool s10_dn = (L == 26 || L == 36 || L == 37 || L == 39);
                l_gu = s10_gu ? QUMA_VQ4D_S10_F16_SOA : QUMA_VQ4D_S8_F16_SOA;
                l_dn = s10_dn ? QUMA_VQ4D_S10_F16_SOA : QUMA_VQ4D_S8_F16_SOA;
            }
        }
        add_tensor(p + "moe_gu",     l_gu,               moe_fl,  1024, 512, 1024, (uint32_t) L);
        add_tensor(p + "moe_dn",     l_dn,               moe_fl,  1024, 512, 1024, (uint32_t) L);
    };

    for (int L = 0; L < 40; ++L) add_layer(L, ((L + 1) % 4 == 0), (L == 1), false);
    if (with_mtp) {
        add_tensor("L40.nextn_enorm",   QUMA_F32,           QUMA_FLAG_MTP_LAYER, 256, 0, 0, 40);
        add_tensor("L40.nextn_hnorm",   QUMA_F32,           QUMA_FLAG_MTP_LAYER, 256, 0, 0, 40);
        add_tensor("L40.nextn_eh_proj", QUMA_W4A16_G32_SOA, QUMA_FLAG_MTP_LAYER, 512, 256, 0, 40);
        add_tensor("L40.nextn_hc_norm", QUMA_F32,           QUMA_FLAG_MTP_LAYER, 256, 0, 0, 40);
        add_tensor("L40.nextn_hc_down", QUMA_W4A16_G32_SOA, QUMA_FLAG_MTP_LAYER, 512, 256, 0, 40);
        add_tensor("L40.nextn_hc_up",   QUMA_W4A16_G32_SOA, QUMA_FLAG_MTP_LAYER, 512, 256, 0, 40);
        add_layer(40, true, false, true);
    }

    const uint64_t cpu_bytes = (uint64_t) VOCAB * 2048ULL * sizeof(uint16_t);
    add_tensor("tok_embd", QUMA_F16, QUMA_FLAG_ON_CPU, cpu_bytes);

    // Shift all GTT descriptors to start at uma_off (non-straddling!)
    for (auto & d : descs) {
        if (d.flags & QUMA_FLAG_GTT_OK) d.offset += uma_off;
    }

    QumaHeader hdr{};
    hdr.magic            = QUMA_MAGIC;
    hdr.version          = QUMA_VERSION;
    hdr.n_tensors        = (uint32_t) descs.size();
    hdr.moe_mode         = moe_mode;
    hdr.has_mtp          = with_mtp ? 1u : 0u;
    hdr.n_layers         = 40;
    hdr.d_model          = 2048;
    hdr.vocab_size       = VOCAB;
    hdr.n_experts        = 256;
    hdr.top_k            = 8;
    hdr.moe_inter        = 512;
    hdr.shexp_inter      = 512;
    hdr.hc_count         = 4;
    hdr.hc_lowrank       = 256;
    hdr.n_q_heads        = 16;
    hdr.n_kv_heads       = 2;
    hdr.head_dim         = 256;
    hdr.rope_dims        = 64;
    hdr.gdn_k_heads      = 16;
    hdr.gdn_v_heads      = 32;
    hdr.gdn_head_dim     = 128;
    hdr.conv_k           = 4;
    hdr.ple_layer        = 1;
    hdr.ple_eos_id       = 254;
    hdr.eos_id           = 255;
    hdr.fwht_seed_in     = 2026;
    hdr.fwht_seed_mid    = 2027;
    hdr.rms_eps          = 1e-6f;
    hdr.rope_theta       = 1e7f;
    hdr.moe_gu_vp_scale  = 1.063f;
    hdr.moe_dn_vp_scale  = 1.042f;
    hdr.dir_off          = sizeof(QumaHeader);
    hdr.gpu_arena_off    = (sizeof(QumaHeader) + descs.size() * sizeof(QumaTensorDesc) + QUMA_ALIGN - 1ULL) & ~(QUMA_ALIGN - 1ULL);
    hdr.uma_arena_bytes  = uma_off;
    hdr.gpu_arena_bytes  = uma_off + gtt_off;
    hdr.cpu_arena_off    = hdr.gpu_arena_off + hdr.gpu_arena_bytes;
    hdr.cpu_arena_bytes  = cpu_bytes;

    FILE * fp = std::fopen(path, "wb");
    if (!fp) return false;
    std::fwrite(&hdr, sizeof(hdr), 1, fp);
    std::fwrite(descs.data(), sizeof(QumaTensorDesc), descs.size(), fp);
    const long pos = std::ftell(fp);
    if ((uint64_t) pos < hdr.gpu_arena_off) {
        std::vector<uint8_t> pad((size_t)(hdr.gpu_arena_off - (uint64_t) pos), 0);
        std::fwrite(pad.data(), 1, pad.size(), fp);
    }
    std::vector<uint8_t> gpu_zeros((size_t) hdr.gpu_arena_bytes, 0x11);
    // Tag every lm_head W4A16_G32_SOA row/group/lane with deterministic unique bytes for slice verification!
    for (uint32_t r = 0; r < VOCAB; ++r) {
        const uint32_t blk  = r >> 6;
        const uint32_t lane = r & 63u;
        for (uint32_t g = 0; g < 64u; ++g) {
            const size_t qoff = (size_t) lm_uma_off + ((size_t) blk * 64u * 64u + (size_t) g * 64u + lane) * 16u;
            for (uint32_t b = 0; b < 16u; ++b) {
                gpu_zeros[qoff + b] = (uint8_t)((r * 37u + g * 13u + b * 7u + 3u) & 0xFFu);
            }
            const size_t soff = (size_t) lm_uma_off + (size_t) LM_QS_BYTES +
                                ((size_t) blk * 64u * 64u + (size_t) g * 64u + lane) * 2u;
            gpu_zeros[soff + 0] = (uint8_t)(r & 0xFFu);
            gpu_zeros[soff + 1] = (uint8_t)((g ^ 0xA5u) & 0xFFu);
        }
    }
    std::fwrite(gpu_zeros.data(), 1, gpu_zeros.size(), fp);
    std::vector<uint8_t> cpu_zeros((size_t) cpu_bytes, 0x00);
    if (tag_tok_embd_id) {
        for (uint32_t r = 0; r < VOCAB; ++r) {
            const uint16_t h = synth_f32_to_fp16((float) r);
            std::memcpy(cpu_zeros.data() + (size_t) r * 2048u * sizeof(uint16_t), &h, sizeof(uint16_t));
        }
    }
    std::fwrite(cpu_zeros.data(), 1, cpu_zeros.size(), fp);
    std::fclose(fp);
    return true;
}

// ============================================================================
// Synthetic 66-Tensor DFlash2 .qdf Generator (F16, Mixed F16+W8, W8A16_G32, W4A16_G32)
// ============================================================================
static bool write_synth_qdf(const char * path, uint32_t weight_dtype, uint32_t mlp_dtype = 0u) {
    constexpr uint32_t VOCAB = 256;
    std::vector<QumaTensorDesc> descs;
    uint64_t gpu_off = 0;
    uint64_t cpu_off = 0;

    auto add_gpu = [&](const std::string & name, uint32_t dtype, uint64_t nbytes,
                       uint64_t sc_off = 0, uint32_t layer = 0xFFFFFFFFu) {
        QumaTensorDesc d{};
        std::strncpy(d.name, name.c_str(), sizeof(d.name) - 1);
        d.dtype      = dtype;
        d.flags      = QUMA_FLAG_NONE;
        d.ndim       = 2;
        d.offset     = gpu_off;
        d.nbytes     = nbytes;
        d.scales_off = sc_off;
        d.layer_idx  = layer;
        gpu_off      = (gpu_off + nbytes + QUMA_ALIGN - 1ULL) & ~(QUMA_ALIGN - 1ULL);
        descs.push_back(d);
    };
    auto add_cpu = [&](const std::string & name, uint64_t nbytes) {
        QumaTensorDesc d{};
        std::strncpy(d.name, name.c_str(), sizeof(d.name) - 1);
        d.dtype  = QUMA_F16;
        d.flags  = QUMA_FLAG_ON_CPU;
        d.ndim   = 2;
        d.offset = cpu_off;
        d.nbytes = nbytes;
        cpu_off  = (cpu_off + nbytes + QUMA_ALIGN - 1ULL) & ~(QUMA_ALIGN - 1ULL);
        descs.push_back(d);
    };

    const uint32_t attn_dt = (weight_dtype == QUMA_DFLASH_MIXED) ? QUMA_F16 : weight_dtype;
    const uint32_t ffn_dt  = (weight_dtype == QUMA_DFLASH_MIXED)
                           ? (mlp_dtype ? mlp_dtype : QUMA_W8A16_G32_SOA)
                           : weight_dtype;

    // Keep synthetic GPU matrices compact while preserving exact attn_kv_slice bounds!
    uint64_t qkv_bytes = 0, qkv_sc_off = 0;
    if (attn_dt == QUMA_F16) {
        qkv_bytes = 2560ULL * 2048ULL * 2ULL;
        qkv_sc_off = 0;
    } else {
        const uint64_t qkv_qs = (attn_dt == QUMA_W8A16_G32_SOA) ? (2560ULL * 2048ULL) : (2560ULL * 2048ULL / 2ULL);
        const uint64_t qkv_sc = 2560ULL * 64ULL * 2ULL;
        qkv_bytes = qkv_qs + qkv_sc;
        qkv_sc_off = qkv_qs;
    }
    const uint64_t attn_sc = (attn_dt == QUMA_F16) ? 0ULL : 512ULL;
    const uint64_t ffn_sc  = (ffn_dt  == QUMA_F16) ? 0ULL : 512ULL;

    add_gpu("enc.output_norm", QUMA_F32, 2048 * 4);
    add_gpu("fc",              attn_dt,  1024, attn_sc);
    add_gpu("output_norm",     QUMA_F32, 2048 * 4);
    add_gpu("sel_hidden",      QUMA_F16, 256 * 2048 * 2);
    for (int L = 0; L < 5; ++L) {
        const std::string p = "L" + std::to_string(L) + ".";
        add_gpu(p + "attn_norm",      QUMA_F32, 2048 * 4,        0,          (uint32_t) L);
        add_gpu(p + "attn_conv_base", QUMA_F32, 2 * 2 * 2048 * 4,0,          (uint32_t) L);
        add_gpu(p + "attn_conv_proj", QUMA_F16, 512 * 2048 * 2,  0,          (uint32_t) L);
        add_gpu(p + "attn_q_norm",    QUMA_F32, 128 * 4,         0,          (uint32_t) L);
        add_gpu(p + "attn_k_norm",    QUMA_F32, 128 * 4,         0,          (uint32_t) L);
        add_gpu(p + "attn_qkv",       attn_dt,  qkv_bytes,       qkv_sc_off, (uint32_t) L);
        add_gpu(p + "attn_o",         attn_dt,  1024,            attn_sc,    (uint32_t) L);
        add_gpu(p + "ffn_norm",       QUMA_F32, 2048 * 4,        0,          (uint32_t) L);
        add_gpu(p + "ffn_conv_base",  QUMA_F32, 2 * 2 * 2048 * 4,0,          (uint32_t) L);
        add_gpu(p + "ffn_conv_proj",  QUMA_F16, 512 * 2048 * 2,  0,          (uint32_t) L);
        add_gpu(p + "ffn_gu",         ffn_dt,   1024,            ffn_sc,     (uint32_t) L);
        add_gpu(p + "ffn_down",       ffn_dt,   1024,            ffn_sc,     (uint32_t) L);
    }
    const uint64_t sel_bytes = (uint64_t) VOCAB * 256ULL * sizeof(uint16_t);
    add_cpu("sel_prev", sel_bytes);
    add_cpu("sel_next", sel_bytes);

    QumaDflashHeader hdr{};
    hdr.magic            = QUMA_DFLASH_MAGIC;
    hdr.version          = QUMA_DFLASH_VERSION;
    hdr.n_tensors        = (uint32_t) descs.size();
    hdr.weight_dtype     = weight_dtype;
    hdr.sel_dtype        = QUMA_F16;
    hdr.n_layers         = 5;
    hdr.d_model          = 2048;
    hdr.ffn_dim          = 6144;
    hdr.n_q_heads        = 16;
    hdr.n_kv_heads       = 2;
    hdr.head_dim         = 128;
    hdr.rope_dims        = 128;
    hdr.vocab_size       = VOCAB;
    hdr.block_size       = 8;
    hdr.conv_kernel_size = 2;
    hdr.conv_group_size  = 16;
    hdr.selector_rank    = 256;
    hdr.selector_top_k   = 16;
    hdr.sliding_window   = 2048;
    hdr.causal           = 1;
    hdr.mask_token_id    = 250;
    hdr.n_target_layers  = 5;
    hdr.target_layers[0] = 20;
    hdr.target_layers[1] = 24;
    hdr.target_layers[2] = 28;
    hdr.target_layers[3] = 32;
    hdr.target_layers[4] = 36;
    hdr.target_layers[5] = hdr.target_layers[6] = hdr.target_layers[7] = -1;
    hdr.rms_eps          = 1e-6f;
    hdr.rope_theta       = 1e7f;
    hdr.logit_scale      = 1.0f;
    hdr.dir_off          = sizeof(QumaDflashHeader);
    hdr.gpu_arena_off    = (sizeof(QumaDflashHeader) + descs.size() * sizeof(QumaTensorDesc) + QUMA_ALIGN - 1ULL) & ~(QUMA_ALIGN - 1ULL);
    hdr.gpu_arena_bytes  = gpu_off;
    hdr.cpu_arena_off    = hdr.gpu_arena_off + hdr.gpu_arena_bytes;
    hdr.cpu_arena_bytes  = cpu_off;

    FILE * fp = std::fopen(path, "wb");
    if (!fp) return false;
    std::fwrite(&hdr, sizeof(hdr), 1, fp);
    std::fwrite(descs.data(), sizeof(QumaTensorDesc), descs.size(), fp);
    const long pos = std::ftell(fp);
    if ((uint64_t) pos < hdr.gpu_arena_off) {
        std::vector<uint8_t> pad((size_t)(hdr.gpu_arena_off - (uint64_t) pos), 0);
        std::fwrite(pad.data(), 1, pad.size(), fp);
    }
    std::vector<uint8_t> gpu_zeros((size_t) hdr.gpu_arena_bytes, 0x00);
    std::fwrite(gpu_zeros.data(), 1, gpu_zeros.size(), fp);
    std::vector<uint8_t> cpu_zeros((size_t) hdr.cpu_arena_bytes, 0x00);
    std::fwrite(cpu_zeros.data(), 1, cpu_zeros.size(), fp);
    std::fclose(fp);
    return true;
}

static size_t count_symbol(const std::vector<MockDispatchRec> & log, const std::string & sym) {
    size_t c = 0;
    for (const auto & r : log) if (r.symbol == sym) ++c;
    return c;
}

// ============================================================================
// TEST 11: Issue #14 Exact Deterministic-Tree Speculative Sampling & Request-Level Penalties
//          Separate function keeps Windows 1 MiB default stack frame lean!
// ============================================================================
static void run_test_11_sampling_and_penalties(const char * tmp_qdf_w8,
                                               const std::vector<int32_t> & test_prompt) {
    std::printf("\n=== TEST 11: Issue #14 Exact Tree Speculative Sampling & Request-Level Penalties ===\n");
    const char * tmp_tok_id = "test_tmp_tokid_w4.quma";
    CHECK(write_full_synth_quma(tmp_tok_id, QUMA_MOE_ALL_W4G64, true, 0, QUMA_W4A16_G32_SOA, /*tag_tok_embd_id=*/true),
          "write token-tagged synth .quma");

    // 11a: Greedy + Request-Level Penalties (prompt NEVER penalized; incremental path penalty within verify round!)
    {
        const std::vector<int32_t> rep_prompt = { 42, 42, 42, 10, 11 };
        QumaMockBackend mock;
        mock.oracle = [&](bool is_mtp, int32_t kv_pos, uint32_t N, uint32_t V, int32_t * top1, float * lg) {
            (void) is_mtp;
            for (uint32_t t = 0; t < N; ++t) {
                const int32_t pos = (N == 1u && mock.last_batch_n() > 1u)
                                        ? mock.last_positions()[mock.last_batch_n() - 1u]
                                        : ((N == 1u) ? kv_pos : mock.last_positions()[t]);
                float * row = lg + (size_t) t * V;
                for (uint32_t j = 0; j < V; ++j) row[j] = -5.0f;
                row[42] = 10.0f;
                row[43] = 8.8f;
                row[44] = 8.2f;
                row[50 + (pos % 20)] = 7.6f;
                top1[t] = 42;
            }
        };
        mock.df2_oracle = [&](int32_t kv_pos, uint32_t A, uint32_t V, int32_t * out_ids, float * out_vals) {
            (void) kv_pos;
            const int32_t cands[4] = { 42, 43, 44, 50 };
            for (uint32_t p = 0; p < A; ++p) {
                for (uint32_t j = 0; j < 16u; ++j) {
                    out_ids[p * 16 + j]  = (j < 4u) ? cands[j] : (int32_t)((51u + j) % V);
                    out_vals[p * 16 + j] = 9.0f - 0.25f * (float) j;
                }
            }
        };

        auto eng = std::make_unique<QumaEngine>();
        QumaEngineConfig cfg{};
        cfg.dflash_len    = 4;
        cfg.dflash_tree   = true;
        cfg.dflash_bypass = false;
        CHECK(eng->init(mock, tmp_tok_id, nullptr, cfg), "11a init");
        CHECK(eng->load_dflash(tmp_qdf_w8), "11a load_dflash");

        QumaSamplingParams sp{};
        sp.temperature        = 0.0f;
        sp.presence_penalty   = 1.5f;
        sp.frequency_penalty  = 0.5f;
        sp.repetition_penalty = 1.2f;
        std::vector<int32_t> out_pen;
        QumaGenStats st_pen{};
        CHECK(eng->generate(rep_prompt, 12, sp, out_pen, &st_pen), "11a greedy+penalties Tree-DFlash2 generate");
        CHECK(out_pen.size() == 12 && out_pen[0] == 42 && out_pen[1] == 43 && out_pen[2] == 44,
              "11a prompt NOT penalized (tok0=42), incremental path penalty switches tok1=43, tok2=44!");
        CHECK(st_pen.spec_accepted > 0, "11a accepted penalized draft branches inside verify round!");

        int first_diff = -99;
        CHECK(eng->verify_speculative_parity(rep_prompt, 20, 0, first_diff, nullptr, nullptr, sp),
              "11a Greedy+Penalties Tree-DFlash2 == Batch=1 parity");
        CHECK(first_diff == -1, "11a first_diff must be -1");

        eng->unload_dflash();
        auto eng_mtp = std::make_unique<QumaEngine>();
        QumaEngineConfig cfg_mtp{}; cfg_mtp.mtp_max_depth = 3; cfg_mtp.adaptive_mtp = false;
        CHECK(eng_mtp->init(mock, tmp_tok_id, nullptr, cfg_mtp), "11a MTP init");
        int mtp_diff = -99;
        CHECK(eng_mtp->verify_speculative_parity(rep_prompt, 20, 3, mtp_diff, nullptr, nullptr, sp),
              "11a Greedy+Penalties Fast-MTP == Batch=1 parity");
        CHECK(mtp_diff == -1, "11a MTP first_diff must be -1");

        eng_mtp->shutdown();
        eng->shutdown();
        CHECK(mock.live_allocs() == 0 && mock.live_graphs() == 0 && mock.abi_violations == 0, "11a clean shutdown");
        std::printf("[PASS] 11a Greedy+Penalties: prompt isolated (tok0=%d->%d->%d), DFlash2 & MTP first_diff=-1!\n",
                    out_pen[0], out_pen[1], out_pen[2]);
    }

    // 11b: Multi-Branch Token-Dependent Tree & Chain Sampling + Penalties (K=1..6, Top-K=20, Top-K=0, Top-P)
    {
        auto fill_multimodal = [](int32_t pos, int32_t tok, uint32_t V, float * row, int32_t & out_top1) {
            for (uint32_t j = 0; j < V; ++j) row[j] = -8.0f;
            const uint32_t h = ((uint32_t) pos * 2654435761u) ^ ((uint32_t) tok * 2246822519u);
            const int32_t base = 20 + (int32_t)(h % 160u);
            const float peak_vals[8] = { 4.2f, 3.9f, 3.5f, 3.1f, 2.7f, 2.2f, 1.6f, 1.0f };
            for (int m = 0; m < 8; ++m) {
                const int32_t id = 20 + ((base - 20 + m * 7) % 180);
                row[id] = peak_vals[m];
            }
            out_top1 = base;
        };

        QumaMockBackend mock;
        mock.oracle = [&](bool /*is_mtp*/, int32_t kv_pos, uint32_t N, uint32_t V, int32_t * top1, float * lg) {
            for (uint32_t t = 0; t < N; ++t) {
                const uint32_t idx = (N == 1u && mock.last_batch_n() > 1u) ? (mock.last_batch_n() - 1u) : t;
                const int32_t  pos = (N == 1u && mock.last_batch_n() == 1u) ? kv_pos : mock.last_positions()[idx];
                const int32_t  tok = (int32_t) std::lround(mock.last_embd0()[idx]);
                fill_multimodal(pos, tok, V, lg + (size_t) t * V, top1[t]);
            }
        };
        mock.df2_oracle = [&](int32_t kv_pos, uint32_t A, uint32_t V, int32_t * out_ids, float * out_vals) {
            for (uint32_t p = 0; p < A; ++p) {
                const int32_t pos = kv_pos + (int32_t) p;
                const int32_t anchor_guess = 20 + (int32_t)(((uint32_t) pos * 37u) % 160u);
                for (uint32_t j = 0; j < 16u; ++j) {
                    out_ids[p * 16 + j]  = 20 + (int32_t)(((uint32_t)(anchor_guess - 20) + j * 7u) % 180u);
                    out_vals[p * 16 + j] = 4.0f - 0.12f * (float) j;
                }
            }
            (void) V;
        };

        struct SampleCase {
            const char * name;
            int          K;
            bool         is_tree;
            QumaSamplingParams sp;
        };
        const SampleCase cases[] = {
            { "NonThink-Tree-K4",  4, true,  { 0.7f, 0.80f, 20, 1.5f, 0.0f, 1.0f, 42ULL } },
            { "NonThink-Tree-K6",  6, true,  { 0.7f, 0.80f, 20, 1.5f, 0.3f, 1.15f, 101ULL } },
            { "Thinking-Tree-K5",  5, true,  { 1.0f, 0.95f, 20, 0.0f, 0.0f, 1.0f, 1337ULL } },
            { "FullVocab-Tree-K5", 5, true,  { 0.85f, 0.90f, 0, 0.8f, 0.4f, 1.2f, 0ULL } },
            { "Chain-K1",          1, false, { 0.7f, 0.80f, 20, 1.5f, 0.2f, 1.1f, 99ULL } },
            { "Chain-K3",          3, false, { 0.8f, 0.85f, 10, 1.0f, 0.5f, 1.25f, 2027ULL } },
            { "Chain-K6",          6, false, { 0.9f, 0.95f, 0,  0.5f, 0.2f, 1.05f, 888ULL } },
        };

        for (const auto & tc : cases) {
            auto eng = std::make_unique<QumaEngine>();
            QumaEngineConfig cfg{};
            cfg.dflash_len    = tc.K;
            cfg.dflash_tree   = tc.is_tree;
            cfg.dflash_bypass = false;
            CHECK(eng->init(mock, tmp_tok_id, nullptr, cfg), tc.name);
            CHECK(eng->load_dflash(tmp_qdf_w8), "11b load_dflash");

            int first_diff = -99;
            QumaGenStats b1{}, sp_st{};
            CHECK(eng->verify_speculative_parity(test_prompt, 32, 0, first_diff, &b1, &sp_st, tc.sp), tc.name);
            CHECK(first_diff == -1, "11b sampling+penalties MUST be 100% bit-exact vs Batch=1 (first_diff == -1)");
            CHECK(eng->dflash_kv_len() == eng->kv_len(), "11b df2_kv_ctx == kv_len invariant");

            if (tc.K == 4 && tc.is_tree) {
                int det_diff = -99;
                float bs_diff = -1.0f;
                CHECK(eng->verify_determinism(test_prompt, 16, det_diff, bs_diff, tc.sp), "11b sampling verify_determinism");
                CHECK(det_diff == -1 && bs_diff == 0.0f, "11b 2x sampling determinism bit-exact");
            }

            eng->shutdown();
            CHECK(mock.live_allocs() == 0 && mock.live_graphs() == 0 && mock.abi_violations == 0, "11b clean shutdown");
        }
        std::printf("[PASS] 11b Sampling+Penalties (Tree K=4..6, Chain K=1..6, top_k=20/10/0, seed=0..2027): ALL first_diff=-1!\n");
    }

    // 11c: Alg-6 B=1 Bypass + Re-Probe Recovery under Sampling + Penalties (shared rng & gen_counts!)
    {
        QumaMockBackend mock;
        mock.oracle = [&](bool /*is_mtp*/, int32_t kv_pos, uint32_t N, uint32_t V, int32_t * top1, float * lg) {
            for (uint32_t t = 0; t < N; ++t) {
                const uint32_t idx = (N == 1u && mock.last_batch_n() > 1u) ? (mock.last_batch_n() - 1u) : t;
                const int32_t  pos = (N == 1u && mock.last_batch_n() == 1u) ? kv_pos : mock.last_positions()[idx];
                float * row = lg + (size_t) t * V;
                for (uint32_t j = 0; j < V; ++j) row[j] = -10.0f;
                const int32_t a = 100 + (pos % 40);
                const int32_t b = 100 + ((pos + 1) % 40);
                const int32_t c = 100 + ((pos + 2) % 40);
                row[a] = 5.0f; row[b] = 4.5f; row[c] = 4.0f;
                top1[t] = a;
            }
        };
        mock.df2_oracle = [&](int32_t kv_pos, uint32_t A, uint32_t V, int32_t * out_ids, float * out_vals) {
            const bool high_acc = (kv_pos >= 25);
            for (uint32_t p = 0; p < A; ++p) {
                for (uint32_t j = 0; j < 16u; ++j) {
                    if (!high_acc) {
                        out_ids[p * 16 + j]  = 5 + (int32_t) j;
                        out_vals[p * 16 + j] = 8.0f - 0.1f * (float) j;
                    } else {
                        out_ids[p * 16 + j]  = 100 + (int32_t)(((uint32_t)(kv_pos + (int32_t) p) + j) % 40u);
                        out_vals[p * 16 + j] = (j < 3u) ? (8.0f - 0.15f * (float) j) : (1.0f - 0.1f * (float) j);
                    }
                }
            }
            (void) V;
        };

        auto eng = std::make_unique<QumaEngine>();
        QumaEngineConfig cfg{};
        cfg.dflash_len    = 4;
        cfg.dflash_tree   = true;
        cfg.dflash_bypass = true;
        CHECK(eng->init(mock, tmp_tok_id, nullptr, cfg), "11c init");
        CHECK(eng->load_dflash(tmp_qdf_w8), "11c load_dflash");

        QumaSamplingParams sp{};
        sp.temperature        = 0.7f;
        sp.top_p              = 0.80f;
        sp.top_k              = 20;
        sp.presence_penalty   = 1.5f;
        sp.frequency_penalty  = 0.25f;
        sp.repetition_penalty = 1.10f;
        sp.seed               = 777ULL;

        int first_diff = -99;
        QumaGenStats b1{}, sp_st{};
        CHECK(eng->verify_speculative_parity(test_prompt, 44, 0, first_diff, &b1, &sp_st, sp),
              "11c Alg-6 B=1 Bypass under Sampling+Penalties parity PASS");
        CHECK(first_diff == -1, "11c Alg-6 bypass MUST be 100% bit-exact across bypass/reprobe (first_diff == -1)");
        CHECK(sp_st.spec_b1_bypasses >= 16, "11c triggered >= 16 Alg-6 B=1 bypass steps under sampling!");
        CHECK(sp_st.spec_accepted > 0, "11c recovered speculative acceptance after reprobe under sampling!");
        CHECK(eng->dflash_kv_len() == eng->kv_len(), "11c df2_kv_ctx == kv_len across sampling bypass");

        eng->shutdown();
        CHECK(mock.live_allocs() == 0 && mock.live_graphs() == 0 && mock.abi_violations == 0, "11c clean shutdown");
        std::printf("[PASS] 11c Alg-6 B=1 Bypass under Sampling+Penalties: bypasses=%d, accepted=%d/%d, first_diff=%d!\n",
                    sp_st.spec_b1_bypasses, sp_st.spec_accepted, sp_st.spec_drafted, first_diff);
    }

    // 11d: Fast-MTP (blk.40) + Adaptive Bypass under Sampling + Penalties
    {
        QumaMockBackend mock;
        mock.oracle = [&](bool is_mtp, int32_t kv_pos, uint32_t N, uint32_t V, int32_t * top1, float * lg) {
            for (uint32_t t = 0; t < N; ++t) {
                const uint32_t idx = (N == 1u && mock.last_batch_n() > 1u) ? (mock.last_batch_n() - 1u) : t;
                const int32_t  pos = is_mtp ? (kv_pos + 1 + (int32_t) t)
                                            : ((N == 1u && mock.last_batch_n() == 1u) ? kv_pos : mock.last_positions()[idx]);
                float * row = lg + (size_t) t * V;
                for (uint32_t j = 0; j < V; ++j) row[j] = -10.0f;
                const int32_t a = 60 + (pos % 30);
                const int32_t b = 60 + ((pos + 1) % 30);
                row[a] = 4.5f;
                row[b] = 4.1f;
                top1[t] = (is_mtp && (pos % 3 == 0)) ? 17 : a;
            }
        };

        auto eng = std::make_unique<QumaEngine>();
        QumaEngineConfig cfg{};
        cfg.mtp_max_depth = 3;
        cfg.adaptive_mtp  = true;
        CHECK(eng->init(mock, tmp_tok_id, nullptr, cfg), "11d MTP sampling init");

        QumaSamplingParams sp{};
        sp.temperature        = 0.8f;
        sp.top_p              = 0.90f;
        sp.top_k              = 16;
        sp.presence_penalty   = 1.0f;
        sp.frequency_penalty  = 0.3f;
        sp.repetition_penalty = 1.15f;
        sp.seed               = 314159ULL;

        int first_diff = -99;
        QumaGenStats b1{}, sp_st{};
        CHECK(eng->verify_speculative_parity(test_prompt, 32, 3, first_diff, &b1, &sp_st, sp),
              "11d Fast-MTP Sampling+Penalties parity PASS");
        CHECK(first_diff == -1, "11d Fast-MTP sampling+penalties MUST be 100% bit-exact (first_diff == -1)");
        CHECK(eng->mtp_kv_len() == eng->kv_len() - 1, "11d mtp_kv_len == kv_len - 1 invariant");

        eng->shutdown();
        CHECK(mock.live_allocs() == 0 && mock.live_graphs() == 0 && mock.abi_violations == 0, "11d clean shutdown");
        std::printf("[PASS] 11d Fast-MTP Sampling+Penalties: accepted=%d/%d, bypasses=%d, first_diff=%d!\n",
                    sp_st.spec_accepted, sp_st.spec_drafted, sp_st.spec_b1_bypasses, first_diff);
    }

    // 11e: End-to-End Monte Carlo Distribution Unbiasedness Test on Multi-Branch Tree-DFlash2 Sampling
    {
        const float l0[4] = { 2.2f, 1.8f, 1.3f, 0.9f };
        const float l1[4] = { 2.0f, 1.7f, 1.4f, 1.0f };
        QumaSamplingParams sp{};
        sp.temperature        = 0.8f;
        sp.top_p              = 1.0f;
        sp.top_k              = 4;
        sp.presence_penalty   = 0.8f;
        sp.frequency_penalty  = 0.3f;
        sp.repetition_penalty = 1.1f;

        double p0[4], p1_given_0[4][4];
        {
            double s0 = 0.0;
            for (int i = 0; i < 4; ++i) { p0[i] = std::exp(((double) l0[i] - (double) l0[0]) / (double) sp.temperature); s0 += p0[i]; }
            for (int i = 0; i < 4; ++i) p0[i] /= s0;
            for (int i = 0; i < 4; ++i) {
                float pen1[4];
                float mx = -1e30f;
                for (int j = 0; j < 4; ++j) {
                    pen1[j] = (j == i) ? apply_token_penalty(l1[j], 1u, sp) : l1[j];
                    if (pen1[j] > mx) mx = pen1[j];
                }
                double s1 = 0.0;
                for (int j = 0; j < 4; ++j) {
                    p1_given_0[i][j] = std::exp(((double) pen1[j] - (double) mx) / (double) sp.temperature);
                    s1 += p1_given_0[i][j];
                }
                for (int j = 0; j < 4; ++j) p1_given_0[i][j] /= s1;
            }
        }

        QumaMockBackend mock;
        mock.record_dispatches = false;
        const std::vector<int32_t> short_p = { 1, 2, 3 };
        mock.oracle = [&](bool /*is_mtp*/, int32_t kv_pos, uint32_t N, uint32_t V, int32_t * top1, float * lg) {
            for (uint32_t t = 0; t < N; ++t) {
                const uint32_t idx = (N == 1u && mock.last_batch_n() > 1u) ? (mock.last_batch_n() - 1u) : t;
                const int32_t  pos = (N == 1u && mock.last_batch_n() == 1u) ? kv_pos : mock.last_positions()[idx];
                float * row = lg + (size_t) t * V;
                for (uint32_t j = 0; j < V; ++j) row[j] = -20.0f;
                const float * src = (pos == 2) ? l0 : l1;
                for (int k = 0; k < 4; ++k) row[10 + k] = src[k];
                top1[t] = 10;
            }
        };
        mock.df2_oracle = [&](int32_t /*kv_pos*/, uint32_t A, uint32_t V, int32_t * out_ids, float * out_vals) {
            for (uint32_t p = 0; p < A; ++p) {
                for (uint32_t j = 0; j < 16u; ++j) {
                    out_ids[p * 16 + j]  = (j < 4u) ? (10 + (int32_t) j) : (int32_t)((30u + j) % V);
                    out_vals[p * 16 + j] = (j < 4u) ? (5.0f - 0.1f * (float) j) : -5.0f;
                }
            }
        };

        auto eng = std::make_unique<QumaEngine>();
        QumaEngineConfig cfg{};
        cfg.dflash_len    = 4;
        cfg.dflash_tree   = true;
        cfg.dflash_bypass = false;
        CHECK(eng->init(mock, tmp_tok_id, nullptr, cfg), "11e init");
        CHECK(eng->load_dflash(tmp_qdf_w8), "11e load_dflash");

        auto eng_b1 = std::make_unique<QumaEngine>();
        QumaEngineConfig cfg_b1{};
        cfg_b1.dflash_len = 0;
        CHECK(eng_b1->init(mock, tmp_tok_id, nullptr, cfg_b1), "11e b1 init");

        constexpr int N_SEEDS = 2000;
        int obs[4][4] = {};
        int exact_matches = 0;
        int total_acc = 0;
        for (int s = 0; s < N_SEEDS; ++s) {
            sp.seed = 100000ULL + (uint64_t) s;
            std::vector<int32_t> out_sp;
            QumaGenStats st_sp{};
            // max_new_tokens=5 -> rem=4 -> max_k=4 -> genuine multi-branch Tree-DFlash2 (N=5)!
            CHECK(eng->generate(short_p, 5, sp, out_sp, &st_sp), "11e tree generate");
            total_acc += st_sp.spec_accepted;
            if (s < 100) {
                std::vector<int32_t> out_b1;
                CHECK(eng_b1->generate(short_p, 5, sp, out_b1), "11e b1 generate");
                if (out_sp == out_b1) ++exact_matches;
            }
            const int i = out_sp[0] - 10;
            const int j = out_sp[1] - 10;
            CHECK(i >= 0 && i < 4 && j >= 0 && j < 4, "11e sample in valid support {10..13}");
            if (i >= 0 && i < 4 && j >= 0 && j < 4) ++obs[i][j];
        }
        CHECK(exact_matches == 100, "11e 100/100 seeds match Batch=1 bit-exact!");
        CHECK(total_acc > N_SEEDS, "11e multi-branch tree actually accepted >1 speculative draft/seed!");

        double chi2 = 0.0;
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                const double exp_c = p0[i] * p1_given_0[i][j] * (double) N_SEEDS;
                const double diff  = (double) obs[i][j] - exp_c;
                chi2 += (diff * diff) / exp_c;
            }
        }
        CHECK(chi2 < 38.0, "11e end-to-end Tree-DFlash2 Monte Carlo joint (tok0, tok1) Chi2 must pass!");
        std::printf("[PASS] 11e End-to-End Tree-DFlash2 Monte Carlo (N=%d seeds): 100/100 B1 exact, accepted=%d, joint Chi2=%.2f (<38.0, df=15)!\n",
                    N_SEEDS, total_acc, chi2);

        eng_b1->shutdown();
        eng->shutdown();
        CHECK(mock.live_allocs() == 0 && mock.live_graphs() == 0 && mock.abi_violations == 0, "11e clean shutdown");
    }
    std::remove(tmp_tok_id);
}

int main() {
    const char * tmp_w4  = "test_tmp_full_w4g64.quma";
    const char * tmp_mix = "test_tmp_full_mixed.quma";
    CHECK(write_full_synth_quma(tmp_w4,  QUMA_MOE_ALL_W4G64,        true), "write synth 878-tensor w4g64 .quma");
    CHECK(write_full_synth_quma(tmp_mix, QUMA_MOE_MIXED_4ABM_BASE5, true), "write synth 878-tensor mixed .quma");

    // ------------------------------------------------------------------------
    // TEST 1: Full 878-tensor Load + State/Scratch Memory Budgets (4K & 16K ctx)
    // ------------------------------------------------------------------------
    std::printf("=== TEST 1: Full 878-Tensor Init & Memory Budget ===\n");
    {
        QumaMockBackend mock;
        QumaEngine eng;
        QumaEngineConfig cfg{};
        cfg.max_ctx       = 16384;
        cfg.mtp_max_depth = 4;
        CHECK(eng.init(mock, tmp_w4, nullptr, cfg), "engine init @ 16K ctx");
        CHECK(eng.header().n_tensors == 878, "full Qwen4 + MTP must have 878 tensors");
        const size_t total_rt = eng.state_bytes() + eng.scratch_bytes();
        std::printf("[INFO] 16K ctx runtime: State=%.1f MiB, Scratch=%.1f MiB, Total=%.1f MiB (limit < 512 MiB)\n",
                    eng.state_bytes() / 1048576.0, eng.scratch_bytes() / 1048576.0, total_rt / 1048576.0);
        CHECK(total_rt < 512ULL * 1024 * 1024, "16K ctx State+Scratch must be < 0.5 GiB");
        eng.shutdown();
        CHECK(mock.live_allocs() == 0 && mock.live_graphs() == 0, "0 leaks after 16K shutdown");
        CHECK(mock.abi_violations == 0, "0 ABI violations");
    }

    // ------------------------------------------------------------------------
    // TEST 2: Static Graph Construction NT = 1..8 (Seq & Tree) + Exact Counts
    // ------------------------------------------------------------------------
    std::printf("\n=== TEST 2: Static Graph Builder NT=1..8 (Seq & Tree, W4G64 vs Mixed) ===\n");
    {
        QumaMockBackend mock;
        QumaEngine eng;
        QumaEngineConfig cfg{};
        cfg.max_ctx       = 4096;
        cfg.mtp_max_depth = 3;
        CHECK(eng.init(mock, tmp_w4, nullptr, cfg), "engine init w4g64");

        for (int nt = 1; nt <= 8; ++nt) {
            CHECK(eng.build_step_graph(nt, false, false), "build seq graph");
            CHECK(eng.build_step_graph(nt, true,  true),  "build chain verify graph");
            CHECK(eng.build_step_graph(nt, true,  false), "build tree verify graph");
            CHECK(eng.has_seq_graph(nt) && eng.has_chain_graph(nt) && eng.has_tree_graph(nt), "graph handles valid");
        }
        CHECK(mock.total_graphs_made == 24, "24 graphs created (8 seq + 8 chain + 8 tree)");

        // Inspect NT=3 graphs (1..3=nt1; 4..6=nt2; 7..9=nt3; 10..12=nt4; 19..21=nt7)
        const auto & g3_seq   = mock.graph_logs.at(7);
        const auto & g3_chain = mock.graph_logs.at(8);
        const auto & g3_tree  = mock.graph_logs.at(9);
        const auto & g4_seq   = mock.graph_logs.at(10);
        const auto & g7_tree  = mock.graph_logs.at(21);
        CHECK(count_symbol(g3_seq,   "k_quma_hc_norm_quant")       == 81, "81 HC mixers (80L + 1 head)");
        CHECK(count_symbol(g3_seq,   "k_quma_dense_w4_sk16_nt3")   == 81, "81 hc_down Split-K=16 nt3");
        CHECK(count_symbol(g3_seq,   "k_quma_hc_up_pre_nt3")       == 81, "81 hc_up_pre nt3");
        CHECK(count_symbol(g3_seq,   "k_quma_dense_w4_sk4_nt3")    == 40, "40 shexp_gu Split-K=4 nt3");
        CHECK(count_symbol(g3_seq,   "k_quma_matvec_f16_sk1_nt3")  == 40, "40 matvec_f16_sk1 nt3 (40 default router sk=1)");
        CHECK(count_symbol(g3_seq,   QUMA_K_GDN_BA_FUSED)          == 30, "30 Alg-4 fused gdn_ba");
        CHECK(count_symbol(g3_seq,   QUMA_K_GDN_CONV)              == 30, "30 Alg-4 1-WG/Head gdn_conv_silu");
        CHECK(count_symbol(g3_seq,   "k_quma_gdn_rec_seq")         == 30, "30 GDN seq recurrences");
        CHECK(count_symbol(g3_chain, "k_quma_gdn_rec_seq")         == 30, "30 GDN seq (commit=0) for Fast-MTP chain (#37)");
        CHECK(count_symbol(g3_chain, "k_quma_gdn_rec_tree_s1")     == 0,  "0 tree_s1 on chain verify (#37)");
        CHECK(count_symbol(g3_tree,  "k_quma_gdn_rec_tree_s1")     == 30, "30 GDN tree_s1 recurrences for branching N=3<=6");
        CHECK(count_symbol(g7_tree,  "k_quma_gdn_rec_tree_s2")     == 30, "30 GDN tree_s2 recurrences for branching N=7>6");
        CHECK(count_symbol(g3_seq,   "k_quma_qsa_gqa_gated")       == 10, "10 QSA GQA layers");
        CHECK(count_symbol(g3_seq,   "k_quma_ple_conv")            == 1,  "1 Layer-1 PLE conv");
        CHECK(count_symbol(g3_seq,   "k_quma_moe_gu_w4g64_dedup")  == 40, "40 W4G64 MoE GU");
        CHECK(count_symbol(g3_seq,   "k_quma_moe_dn_w4g64_dedup")  == 40, "40 W4G64 MoE DN");
        CHECK(count_symbol(g3_seq,   "k_quma_fwht256_quant_f16")   == 0,  "0 FWHT dispatches in W4G64 mode");
        CHECK(count_symbol(g3_seq,   "k_quma_argmax_vocab")        == 1,  "1 final argmax");

        // Verify locked #37, Phase 4 (#73/#75) & Phase 9B Alg-4 contracts:
        //   (1) dense_w4 Split-K bx=64 for N<4, bx=128 for N>=4;
        //   (2) matvec_f16 router grid=(256, SK, 1), bx=64; Alg-4 gdn_ba_fused grid=(1, 64, 1), bx=64;
        //   (3) Alg-4 gdn_conv_silu 1-WG/Head grid=(64, 1, 1), bx=128, rms_eps > 0;
        //   (4) hc_norm_quant bx=512; float4 hc_init/hc_post/moe_reduce_det bx=64;
        //   (5) dyn_lds == 0 everywhere; (6) chain GDN commit_state == 0.
        int ba_checks = 0, conv_checks = 0, router_checks = 0;
        for (const auto & r : g3_seq) {
            CHECK(r.dyn_lds == 0u, "#37 rule 2: dyn_lds must be 0 everywhere");
            if (r.symbol == "k_quma_dense_w4_sk16_nt3") CHECK(r.bx == 64u && r.gx == 4u, "#37 rule 1: sk16 N=3 bx=64,gx=4");
            if (r.symbol == "k_quma_hc_norm_quant")     CHECK(r.bx == 512u && r.gx == 4u, "Phase 4: hc_norm_quant bx=512,gx=4");
            if (r.symbol == "k_quma_hc_init")           CHECK(r.bx == 64u && r.gx == 8u, "Phase 4: hc_init float4 bx=64,gx=8");
            if (r.symbol == "k_quma_hc_post")           CHECK(r.bx == 64u && r.gx == 8u, "Phase 4: hc_post float4 bx=64,gx=8");
            if (r.symbol == "k_quma_moe_reduce_det")    CHECK(r.bx == 64u && r.gx == 8u, "Phase 4: moe_reduce_det float4 bx=64,gx=8");
            if (r.symbol == QUMA_K_GDN_BA_FUSED) {
                QumaGdnBaFusedArgs a{}; std::memcpy(&a, r.kernargs.data(), sizeof(a));
                CHECK(r.bx == 64u && r.gx == 1u && r.gy == 64u && a.gdn_a_va && a.dt_bias_va && a.N == 3u,
                      "Alg-4: gdn_ba_fused grid=(1,64,1),bx=64,non-null gdn_a/dt_bias");
                ++ba_checks;
            }
            if (r.symbol == QUMA_K_GDN_CONV) {
                QumaGdnConvArgs a{}; std::memcpy(&a, r.kernargs.data(), sizeof(a));
                CHECK(r.bx == 128u && r.gx == 64u && r.gy == 1u && a.rms_eps > 0.0f && a.N == 3u,
                      "Alg-4: gdn_conv_silu 1-WG/Head grid=(64,1,1),bx=128,rms_eps>0");
                ++conv_checks;
            }
            if (r.symbol == "k_quma_matvec_f16_sk1_nt3") {
                QumaMatvecF16Args a{}; std::memcpy(&a, r.kernargs.data(), sizeof(a));
                CHECK(r.bx == 64u && r.gx == a.M && r.gy == 1u, "Phase 4 #75: matvec_f16 grid=(M,SK,1),bx=64");
                if (a.M == 256u) ++router_checks;
            }
        }
        CHECK(ba_checks == 30 && conv_checks == 30 && router_checks == 40,
              "30 Alg-4 gdn_ba_fused + 30 1-WG/Head gdn_conv + 40 router (gx=256) verified");
        for (const auto & r : g4_seq) {
            CHECK(r.dyn_lds == 0u, "#37 rule 2: dyn_lds must be 0 everywhere");
            if (r.symbol == "k_quma_dense_w4_sk16_nt4") CHECK(r.bx == 128u && r.gx == 2u, "#37 rule 1: sk16 N=4 bx=128,gx=2");
            if (r.symbol == "k_quma_dense_w4_sk4_nt4")  CHECK(r.bx == 128u && r.gx == 8u, "#37 rule 1: sk4 N=4 bx=128,gx=8");
            if (r.symbol == "k_quma_matvec_f16_sk1_nt4") {
                QumaMatvecF16Args a{}; std::memcpy(&a, r.kernargs.data(), sizeof(a));
                CHECK(r.bx == 64u && r.gx == a.M && r.gy == 1u, "Phase 4 #75: matvec_f16 N=4 grid=(M,SK,1),bx=64");
            }
        }
        for (const auto & r : g3_chain) {
            if (r.symbol == QUMA_K_GDN_REC_SEQ) {
                QumaGdnRecArgs a{}; std::memcpy(&a, r.kernargs.data(), sizeof(a));
                CHECK(a.commit_state == 0u && a.max_slots == 0u, "#37 rule 3: chain GDN uses gdn_rec_seq commit_state=0");
            }
        }
        std::printf("[PASS] W4G64 graphs NT=1..8 (24 seq/chain/tree): %zu dispatches/graph, #37 rules verified, 0 ABI violations\n", g3_seq.size());

        // Check zero null GPU VAs inside all critical kernarg structs of g3_tree!
        int nonnull_checks = 0;
        for (const auto & r : g3_tree) {
            if (r.symbol.rfind("k_quma_dense_w4_g32_", 0) == 0) {
                QumaDenseW4Args a{}; std::memcpy(&a, r.kernargs.data(), sizeof(a));
                CHECK(a.w_qs_va && a.w_sc_va && a.x_f16_va && a.x_sc_va && a.y_f32_va, "no null VA in DenseW4");
                ++nonnull_checks;
            } else if (r.symbol == QUMA_K_MOE_GU_W4G64) {
                QumaMoeMatmulArgs a{}; std::memcpy(&a, r.kernargs.data(), sizeof(a));
                CHECK(a.w_base_va && a.n_uniq_va && a.x_f16_va && a.y_out_va, "no null VA in MoE GU");
                ++nonnull_checks;
            }
        }
        CHECK(nonnull_checks > 100, "validated >100 DenseW4/MoE kernarg VA structs");
        eng.shutdown();
        CHECK(mock.live_allocs() == 0 && mock.live_graphs() == 0, "0 leaks after graph test");
        CHECK(mock.abi_violations == 0, "0 ABI violations");
    }

    // Verify MIXED_4ABM_BASE5 routing (FWHT-256 + 4A-BitMask GU + Base-5 DN!)
    {
        QumaMockBackend mock;
        QumaEngine eng;
        CHECK(eng.init(mock, tmp_mix, nullptr, {}), "engine init mixed");
        CHECK(eng.build_step_graph(3, false), "build mixed NT=3 graph");
        const auto & g = mock.graph_logs.at(1);
        CHECK(count_symbol(g, QUMA_K_FWHT256_QUANT) == 80, "80 FWHT-256 dispatches (40 GU + 40 DN)");
        CHECK(count_symbol(g, QUMA_K_MOE_GU_4ABM)   == 40, "40 4A-BitMask GU");
        CHECK(count_symbol(g, QUMA_K_MOE_DN_BASE5)  == 40, "40 Base-5 DN");
        std::printf("[PASS] MIXED_4ABM_BASE5 graph: 80 FWHT + 40 4ABM GU + 40 Base5 DN\n");
        eng.shutdown();
        CHECK(mock.live_allocs() == 0 && mock.live_graphs() == 0, "0 leaks mixed");
    }

    // ------------------------------------------------------------------------
    // TEST 3: Direct Prefill (0 Graph Leaks) + MTP KV-Only Prompt Mirror
    // ------------------------------------------------------------------------
    std::printf("\n=== TEST 3: Direct Immediate Prefill + MTP Prompt Mirror ===\n");
    {
        QumaMockBackend mock;
        QumaEngine eng;
        QumaEngineConfig cfg{};
        cfg.max_ctx       = 4096;
        cfg.mtp_max_depth = 2;
        cfg.use_graph     = true;
        CHECK(eng.init(mock, tmp_w4, nullptr, cfg), "init prefill test");

        std::vector<int32_t> prompt = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13 }; // 8 + 5 chunks
        int32_t first_tok = -1;
        CHECK(eng.prefill(prompt, first_tok), "prefill 13 tokens");
        CHECK(mock.total_graphs_made == 0, "prefill MUST create 0 graphs (no one-shot graph leak!)");
        CHECK(eng.kv_len() == 13, "kv_len must be 13 after 13-token prefill");
        CHECK(eng.mtp_kv_len() == 12, "mtp_kv_len must be P-1 = 12 after prompt mirror");
        // Verify every MTP prompt mirror op was kv_only=1 (zero MTP GQA/MoE/lm_head!)
        int mtp_kv_only_calls = 0;
        for (const auto & r : mock.direct_log) {
            if (r.symbol == QUMA_K_QSA_PREP_ROPE_KV) {
                QumaQsaPrepArgs a{}; std::memcpy(&a, r.kernargs.data(), sizeof(a));
                if (a.kv_only == 1u) ++mtp_kv_only_calls;
            }
        }
        CHECK(mtp_kv_only_calls >= 6, "MTP prompt mirror must execute kv_only=1 catch-up chunks");
        std::printf("[PASS] Prefill 13 tok: 0 graphs created, kv_len=%d, mtp_kv_len=%d, kv_only_chunks=%d\n",
                    eng.kv_len(), eng.mtp_kv_len(), mtp_kv_only_calls);
        eng.shutdown();
        CHECK(mock.live_allocs() == 0 && mock.live_graphs() == 0, "0 leaks prefill");
    }

    // ------------------------------------------------------------------------
    // TEST 4: Fast-MTP State Machine (100% Accept, Partial Accept, Full Reject + Adaptive Bypass)
    // ------------------------------------------------------------------------
    std::printf("\n=== TEST 4: Fast-MTP Accept / Partial / Reject / Adaptive Bypass ===\n");
    const std::vector<int32_t> test_prompt = { 10, 20, 30, 40, 50 };
    auto target_seq_tok = [](int32_t pos) -> int32_t {
        return 100 + (pos % 120); // Deterministic target oracle strictly in [100..219] (never EOG 254/255!)
    };

    // 4a: 100% Exact Acceptance Oracle
    {
        QumaMockBackend mock;
        mock.oracle = [&](bool is_mtp, int32_t kv_pos, uint32_t N, uint32_t V, int32_t * top1, float * lg) {
            for (uint32_t t = 0; t < N; ++t) {
                // MTP at pos p predicts target token at trunk pos (p + 1)!
                const int32_t pred = is_mtp ? target_seq_tok(kv_pos + 1 + (int32_t) t)
                                            : target_seq_tok(kv_pos + (int32_t) t);
                top1[t] = pred;
                lg[(size_t) t * V + (size_t) pred] = 10.0f;
            }
        };
        QumaEngine eng;
        QumaEngineConfig cfg{}; cfg.mtp_max_depth = 3; cfg.adaptive_mtp = true;
        CHECK(eng.init(mock, tmp_w4, nullptr, cfg), "init 4a");
        int first_diff = -99;
        QumaGenStats b1{}, sp{};
        CHECK(eng.verify_speculative_parity(test_prompt, 24, 3, first_diff, &b1, &sp), "4a parity PASS");
        CHECK(first_diff == -1, "4a first_diff must be -1");
        CHECK(sp.spec_rounds > 0 && sp.spec_accepted == sp.spec_drafted, "4a 100% draft acceptance");
        CHECK(eng.mtp_kv_len() == eng.kv_len() - 1, "4a mtp_kv_len == kv_len - 1 invariant");
        std::printf("[PASS] 4a Full-Accept MTP: first_diff=%d, rounds=%d, accepted=%d/%d (ema=%.3f), kv=%d/mtp_kv=%d\n",
                    first_diff, sp.spec_rounds, sp.spec_accepted, sp.spec_drafted, sp.final_ema_acc,
                    eng.kv_len(), eng.mtp_kv_len());
        eng.shutdown();
        CHECK(mock.live_allocs() == 0 && mock.live_graphs() == 0, "0 leaks 4a");
    }

    // 4b: Partial Acceptance Oracle (MTP agrees only on even positions -> partial accept + rollback!)
    {
        QumaMockBackend mock;
        mock.oracle = [&](bool is_mtp, int32_t kv_pos, uint32_t N, uint32_t V, int32_t * top1, float * lg) {
            for (uint32_t t = 0; t < N; ++t) {
                int32_t pred = is_mtp ? target_seq_tok(kv_pos + 1 + (int32_t) t)
                                      : target_seq_tok(kv_pos + (int32_t) t);
                if (is_mtp && ((kv_pos + 1) % 2 != 0)) pred = (pred + 7) % 240; // mismatch every odd pos!
                top1[t] = pred;
                lg[(size_t) t * V + (size_t) pred] = 10.0f;
            }
        };
        QumaEngine eng;
        QumaEngineConfig cfg{}; cfg.mtp_max_depth = 3; cfg.adaptive_mtp = false;
        CHECK(eng.init(mock, tmp_w4, nullptr, cfg), "init 4b");
        int first_diff = -99;
        QumaGenStats b1{}, sp{};
        CHECK(eng.verify_speculative_parity(test_prompt, 24, 3, first_diff, &b1, &sp), "4b partial parity PASS");
        CHECK(first_diff == -1, "4b first_diff must be -1");
        CHECK(sp.spec_accepted > 0 && sp.spec_accepted < sp.spec_drafted, "4b partial acceptance exercised");
        CHECK(eng.mtp_kv_len() == eng.kv_len() - 1, "4b mtp_kv_len == kv_len - 1 invariant");
        std::printf("[PASS] 4b Partial-Accept MTP: first_diff=%d, accepted=%d/%d, kv=%d/mtp_kv=%d\n",
                    first_diff, sp.spec_accepted, sp.spec_drafted, eng.kv_len(), eng.mtp_kv_len());
        eng.shutdown();
        CHECK(mock.live_allocs() == 0 && mock.live_graphs() == 0, "0 leaks 4b");
    }

    // 4c: 0% Adversarial Reject Oracle -> Adaptive EMA Shrink + Batch=1 Bypass + Exact Parity!
    {
        QumaMockBackend mock;
        mock.oracle = [&](bool is_mtp, int32_t kv_pos, uint32_t N, uint32_t V, int32_t * top1, float * lg) {
            for (uint32_t t = 0; t < N; ++t) {
                const int32_t pred = is_mtp ? 13 : target_seq_tok(kv_pos + (int32_t) t); // 13 never in [100..219]!
                top1[t] = pred;
                lg[(size_t) t * V + (size_t) pred] = 10.0f;
            }
        };
        QumaEngine eng;
        QumaEngineConfig cfg{}; cfg.mtp_max_depth = 4; cfg.adaptive_mtp = true;
        CHECK(eng.init(mock, tmp_w4, nullptr, cfg), "init 4c");
        int first_diff = -99;
        QumaGenStats b1{}, sp{};
        CHECK(eng.verify_speculative_parity(test_prompt, 32, 4, first_diff, &b1, &sp), "4c reject parity PASS");
        CHECK(first_diff == -1, "4c first_diff must be -1");
        CHECK(sp.spec_accepted == 0, "4c 0 drafts accepted");
        CHECK(sp.spec_b1_bypasses > 0, "4c adaptive ema_acc MUST trigger Batch=1 bypass!");
        CHECK(eng.mtp_kv_len() == eng.kv_len() - 1, "4c mtp_kv_len == kv_len - 1 preserved across bypass");
        std::printf("[PASS] 4c Adversarial 0%%-Accept MTP: first_diff=%d, b1_bypasses=%d, ema=%.3f, kv=%d/mtp_kv=%d\n",
                    first_diff, sp.spec_b1_bypasses, sp.final_ema_acc, eng.kv_len(), eng.mtp_kv_len());
        eng.shutdown();
        CHECK(mock.live_allocs() == 0 && mock.live_graphs() == 0, "0 leaks 4c");
    }

    // ------------------------------------------------------------------------
    // TEST 5: Non-Contiguous Tree Branch Commit + 2x Determinism + X-Ray
    // ------------------------------------------------------------------------
    std::printf("\n=== TEST 5: Tree Branch Commit, Determinism Gate & X-Ray ===\n");
    {
        QumaMockBackend mock;
        mock.oracle = [&](bool /*is_mtp*/, int32_t kv_pos, uint32_t N, uint32_t V, int32_t * top1, float * lg) {
            for (uint32_t t = 0; t < N; ++t) {
                const int32_t pos = (N == 1u) ? kv_pos : mock.last_positions()[t];
                const int32_t pred = target_seq_tok(pos);
                top1[t] = pred;
                lg[(size_t) t * V + (size_t) pred] = 10.0f;
            }
        };
        QumaEngine eng;
        CHECK(eng.init(mock, tmp_w4, nullptr, {}), "init test 5");

        // Branching tree N=5: 0 -> {1 -> 3, 2 -> 4}; accept non-contiguous branch {0, 2, 4}!
        QumaDraftTree tree{};
        tree.N = 5;
        tree.tokens[0] = 1; tree.parent[0] = -1;
        tree.tokens[1] = 2; tree.parent[1] = 0;
        tree.tokens[2] = 3; tree.parent[2] = 0;
        tree.tokens[3] = 4; tree.parent[3] = 1;
        tree.tokens[4] = 5; tree.parent[4] = 2;
        tree.build_derived();
        CHECK(tree.max_stack_used == 1, "N=5 branching tree must use <=1 Heavy-Light DFS stack slot");
        int32_t top1[8] = {};
        CHECK(eng.verify_tree(tree, top1), "verify branching tree");

        mock.direct_log.clear();
        const int32_t branch_path[3] = { 0, 2, 4 };
        CHECK(eng.commit_verify_path(tree, branch_path, 3), "commit non-contiguous branch");
        CHECK(count_symbol(mock.direct_log, QUMA_K_PLE_CONV)          == 1,  "1 PLE conv commit");
        CHECK(count_symbol(mock.direct_log, QUMA_K_GDN_CONV_COMMIT30) == 1,  "1 batched 30L GDN conv commit");
        CHECK(count_symbol(mock.direct_log, QUMA_K_GDN_REC_COMMIT30)  == 1,  "1 batched 30L GDN SSM commit");
        CHECK(count_symbol(mock.direct_log, QUMA_K_QSA_KV_COMPACT)    == 10, "10 QSA KV compactions on non-contiguous branch");
        CHECK(eng.kv_len() == 3, "kv_len advanced by 3 accepted branch nodes");

        // 2x greedy determinism + BATCH vs SEQ prefill parity
        int det_diff = -99;
        float bs_diff = -1.0f;
        CHECK(eng.verify_determinism(test_prompt, 12, det_diff, bs_diff), "verify_determinism PASS");
        CHECK(det_diff == -1 && bs_diff == 0.0f, "2x greedy & BATCH vs SEQ bit-exact");

        // X-Ray profile at N=1 (coarse), N=3 (coarse), and N=1 (fine-grained --xray-detail!)
        QumaXrayStats xs1{}, xs3{}, xsd{};
        CHECK(eng.profile_xray(1, xs1, false) && eng.profile_xray(3, xs3, false), "profile_xray coarse N=1 & N=3 PASS");
        CHECK(eng.profile_xray(1, xsd, true), "profile_xray --xray-detail N=1 PASS");
        CHECK(xsd.has_detail, "xsd.has_detail must be true");
        const double hc_sum  = xsd.hc_init_ms + xsd.hc_norm_ms + xsd.hc_down_ms + xsd.hc_lo_red_ms + xsd.hc_up_ms + xsd.hc_post_ms;
        const double gdn_sum = xsd.gdn_quant_in_ms + xsd.gdn_qkvz_ms + xsd.gdn_ba_ms + xsd.gdn_quant_o_ms + xsd.gdn_out_ms;
        const double rtr_sum = xsd.router_f16_ms + xsd.router_topk_ms + xsd.moe_quant_gu_ms;
        CHECK(std::fabs(xsd.hc_ms - hc_sum) < 1e-6, "detail hc_ms equals sum of HC-4 sub-ops");
        CHECK(std::fabs(xsd.gdn_mm_ms - gdn_sum) < 1e-6, "detail gdn_mm_ms equals sum of GDN dense sub-ops");
        CHECK(std::fabs(xsd.router_ms - rtr_sum) < 1e-6, "detail router_ms equals sum of router+quant sub-ops");
        std::printf("[PASS] Tree commit (2-launch GDN + 10x KV compact), det_diff=%d, bs_diff=%.1e, xray+detail OK\n",
                    det_diff, bs_diff);

        eng.shutdown();
        CHECK(mock.live_allocs() == 0 && mock.live_graphs() == 0, "0 leaks test 5");
        CHECK(mock.abi_violations == 0, "0 ABI violations test 5");
    }

    // ------------------------------------------------------------------------
    // TEST 6: Bilingual Contiguous Draft lm_head Slicing, Byte-Exact Parity & Lossless MTP Remap
    // ------------------------------------------------------------------------
    std::printf("\n=== TEST 6: Bilingual Draft lm_head Slicing & Lossless MTP Remap ===\n");
    {
        // Build synthetic 256-token bilingual tokenizer: [0..127] non-CJK, [128..239] CJK, [240..255] CONTROL
        QumaTokenizer tok;
        tok.vocab.resize(256);
        tok.token_types.resize(256, QumaTokenizer::TOKEN_TYPE_NORMAL);
        for (int i = 0; i < 128; ++i) {
            tok.vocab[i] = "en_" + std::to_string(i);
        }
        for (int i = 128; i < 240; ++i) {
            // UTF-8 CJK Hanzi U+4E00 + (i - 128) (all in 0x4E00..0x4E6F)
            const uint32_t cp = 0x4E00u + (uint32_t)(i - 128);
            std::string s(3, '\0');
            s[0] = (char)(0xE0u | (cp >> 12));
            s[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
            s[2] = (char)(0x80u | (cp & 0x3Fu));
            tok.vocab[i] = s;
        }
        for (int i = 240; i < 256; ++i) {
            tok.vocab[i] = "<|ctrl_" + std::to_string(i) + "|>";
            tok.token_types[i] = QumaTokenizer::TOKEN_TYPE_CONTROL;
        }

        const auto biling_ids = tok.build_bilingual_draft_ids(128);
        CHECK(biling_ids.size() == 128, "bilingual draft map size == 128 (%64)");
        uint32_t n_ctrl = 0, n_non = 0, n_cjk = 0;
        tok.count_bilingual_stats(biling_ids, n_ctrl, n_non, n_cjk);
        CHECK(n_ctrl == 16 && n_non == 56 && n_cjk == 56, "16 ctrl + 56 non-CJK + 56 CJK = 128");
        bool sorted_unique = true;
        for (size_t i = 1; i < biling_ids.size(); ++i) {
            if (biling_ids[i] <= biling_ids[i - 1]) sorted_unique = false;
        }
        CHECK(sorted_unique, "bilingual draft IDs strictly ascending & unique");

        std::unordered_map<int32_t, int32_t> orig_to_draft;
        for (size_t i = 0; i < biling_ids.size(); ++i) orig_to_draft[biling_ids[i]] = (int32_t) i;

        QumaMockBackend mock;
        // Target emits mix of low EN (10..50), high CJK (128..180 — all in bilingual map!), and out-of-map CJK (200..220)
        auto biling_target_tok = [](int32_t pos) -> int32_t {
            if ((pos % 5) == 0) return 205 + (pos % 10); // Out of bilingual subset -> tests lossless target recovery!
            if ((pos % 2) == 0) return 130 + (pos % 40); // High-ID CJK inside bilingual map (>= 128)!
            return 10 + (pos % 40);                      // Low-ID EN inside bilingual map!
        };

        uint32_t seen_mtp_v = 0, seen_target_v = 0;
        mock.oracle = [&](bool is_mtp, int32_t kv_pos, uint32_t N, uint32_t V, int32_t * top1, float * lg) {
            if (is_mtp) seen_mtp_v = V; else seen_target_v = V;
            for (uint32_t t = 0; t < N; ++t) {
                const int32_t tgt = is_mtp ? biling_target_tok(kv_pos + 1 + (int32_t) t)
                                           : biling_target_tok(kv_pos + (int32_t) t);
                int32_t out_row = tgt;
                if (is_mtp) {
                    // Draft runs over contiguous 128-row bilingual buffer -> return local row index in [0..127]!
                    auto it = orig_to_draft.find(tgt);
                    out_row = (it != orig_to_draft.end()) ? it->second : 0;
                }
                top1[t] = out_row;
                lg[(size_t) t * V + (size_t) out_row] = 10.0f;
            }
        };

        QumaEngine eng;
        QumaEngineConfig cfg{};
        cfg.mtp_max_depth = 3;
        cfg.adaptive_mtp  = true;
        CHECK(eng.init(mock, tmp_w4, nullptr, cfg), "init test 6");
        double slice_ms = -1.0;
        CHECK(eng.set_draft_vocab_map(biling_ids, &slice_ms), "set_draft_vocab_map(128) PASS");
        CHECK(eng.draft_vocab_is_bilingual() && eng.active_draft_vocab() == 128u, "active_draft_vocab == 128");
        CHECK(eng.draft_lm_bytes() == (128ULL / 64ULL) * 64ULL * 64ULL * 18ULL, "exact W4A16_G32_SOA byte size");

        // Bit-exact verify every single sliced uint4 & fp16 scale in draft_lm_buf_ against source lm_head!
        constexpr size_t QS_BYTES = 2ULL * 64ULL * 64ULL * 16ULL;
        constexpr size_t SC_BYTES = 2ULL * 64ULL * 64ULL * 2ULL;
        std::vector<uint8_t> got_qs(QS_BYTES), got_sc(SC_BYTES);
        CHECK(mock.copy_d2h(got_qs.data(), eng.draft_lm_qs_va(), QS_BYTES), "readback draft qs");
        CHECK(mock.copy_d2h(got_sc.data(), eng.draft_lm_sc_va(), SC_BYTES), "readback draft sc");
        int byte_mismatches = 0;
        for (size_t d = 0; d < 128u; ++d) {
            const uint32_t orig_r = (uint32_t) biling_ids[d];
            const size_t   d_blk  = d >> 6;
            const size_t   d_lane = d & 63u;
            for (uint32_t g = 0; g < 64u; ++g) {
                const size_t qoff = (d_blk * 64u * 64u + (size_t) g * 64u + d_lane) * 16u;
                for (uint32_t b = 0; b < 16u; ++b) {
                    const uint8_t exp = (uint8_t)((orig_r * 37u + g * 13u + b * 7u + 3u) & 0xFFu);
                    if (got_qs[qoff + b] != exp) ++byte_mismatches;
                }
                const size_t soff = (d_blk * 64u * 64u + (size_t) g * 64u + d_lane) * 2u;
                if (got_sc[soff + 0] != (uint8_t)(orig_r & 0xFFu) ||
                    got_sc[soff + 1] != (uint8_t)((g ^ 0xA5u) & 0xFFu)) {
                    ++byte_mismatches;
                }
            }
        }
        CHECK(byte_mismatches == 0, "sliced W4A16_G32_SOA draft lm_head must match source lm_head BIT-FOR-BIT!");

        // Verify retuned fast-draft adaptive thresholds vs full-vocab thresholds
        CHECK(eng.adaptive_depth_for(0.15, 3) == 0 && eng.adaptive_depth_for(0.20, 3) == 1 &&
              eng.adaptive_depth_for(0.40, 3) == 2 && eng.adaptive_depth_for(0.58, 3) == 3,
              "fast-draft retuned ema_acc thresholds active");

        // Verify 100% lossless speculative parity (first_diff == -1) on mixed EN + high-ID CJK + OOV CJK!
        int first_diff = -99;
        QumaGenStats b1{}, sp{};
        CHECK(eng.verify_speculative_parity(test_prompt, 30, 3, first_diff, &b1, &sp), "bilingual parity PASS");
        CHECK(first_diff == -1, "bilingual speculative parity MUST be 100% lossless (first_diff == -1)");
        CHECK(seen_mtp_v == 128u && seen_target_v == 256u, "MTP evaluated V=128 while Target ALWAYS evaluated full V=256!");
        CHECK(sp.spec_accepted > 0, "high-ID CJK + EN drafts accepted via draft_id_map remapping");
        std::printf("[PASS] Bilingual draft lm_head: 0/%zu byte diffs, V_draft=%u/V_tgt=%u, accepted=%d/%d, first_diff=%d\n",
                    QS_BYTES + SC_BYTES, seen_mtp_v, seen_target_v, sp.spec_accepted, sp.spec_drafted, first_diff);

        eng.shutdown();
        CHECK(mock.live_allocs() == 0 && mock.live_graphs() == 0, "0 leaks after bilingual draft shutdown");
        CHECK(mock.abi_violations == 0, "0 ABI violations test 6");
    }

    // ------------------------------------------------------------------------
    // TEST 7: Native DFlash2 Parallel Block Drafter (W8G32 & W4G32, K=1..7, Chain & Tree, Bilingual Remap)
    // ------------------------------------------------------------------------
    std::printf("\n=== TEST 7: Native DFlash2 (W8G32/W4G32, K=1..7, Chain/Tree, Bilingual Remap) ===\n");
    const char * tmp_qdf_w8 = "test_tmp_df2_w8.qdf";
    const char * tmp_qdf_w4 = "test_tmp_df2_w4.qdf";
    CHECK(write_synth_qdf(tmp_qdf_w8, QUMA_W8A16_G32_SOA), "write synth W8A16_G32 .qdf");
    CHECK(write_synth_qdf(tmp_qdf_w4, QUMA_W4A16_G32_SOA), "write synth W4A16_G32 .qdf");

    // 7a: Sweep ALL Chain lengths K = 1..7 with W8A16_G32 + Bilingual 128-row draft lm_head -> 100% lossless first_diff=-1!
    {
        QumaTokenizer tok;
        tok.vocab.resize(256);
        tok.token_types.resize(256, QumaTokenizer::TOKEN_TYPE_NORMAL);
        for (int i = 0; i < 128; ++i) tok.vocab[i] = "en_" + std::to_string(i);
        for (int i = 128; i < 240; ++i) {
            const uint32_t cp = 0x4E00u + (uint32_t)(i - 128);
            std::string s(3, '\0');
            s[0] = (char)(0xE0u | (cp >> 12));
            s[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
            s[2] = (char)(0x80u | (cp & 0x3Fu));
            tok.vocab[i] = s;
        }
        for (int i = 240; i < 256; ++i) {
            tok.vocab[i] = "<|ctrl_" + std::to_string(i) + "|>";
            tok.token_types[i] = QumaTokenizer::TOKEN_TYPE_CONTROL;
        }
        const auto biling_ids = tok.build_bilingual_draft_ids(128);
        std::unordered_map<int32_t, int32_t> orig_to_draft;
        for (size_t i = 0; i < biling_ids.size(); ++i) orig_to_draft[biling_ids[i]] = (int32_t) i;

        auto df2_target_tok = [](int32_t pos) -> int32_t {
            if ((pos % 6) == 0) return 210 + (pos % 10); // OOV for bilingual -> tests lossless recovery!
            if ((pos % 2) == 0) return 132 + (pos % 40); // High-ID CJK inside bilingual map!
            return 12 + (pos % 40);                      // Low-ID EN inside bilingual map!
        };

        for (int K = 1; K <= 7; ++K) {
            QumaMockBackend mock;
            uint32_t seen_df2_v = 0, seen_tgt_v = 0;
            mock.oracle = [&](bool /*is_mtp*/, int32_t kv_pos, uint32_t N, uint32_t V, int32_t * top1, float * lg) {
                seen_tgt_v = V;
                for (uint32_t t = 0; t < N; ++t) {
                    const int32_t pred = df2_target_tok(kv_pos + (int32_t) t);
                    top1[t] = pred;
                    lg[(size_t) t * V + (size_t) pred] = 10.0f;
                }
            };
            mock.df2_oracle = [&](int32_t kv_pos, uint32_t A, uint32_t V, int32_t * out_ids, float * out_vals) {
                seen_df2_v = V;
                for (uint32_t p = 0; p < A; ++p) {
                    const int32_t want = df2_target_tok(kv_pos + (int32_t) p);
                    auto it = orig_to_draft.find(want);
                    const int32_t top0 = (it != orig_to_draft.end()) ? it->second : 0;
                    for (uint32_t j = 0; j < 16u; ++j) {
                        out_ids[p * 16 + j]  = (j == 0u) ? top0 : (int32_t)((top0 + (int32_t) j) % (int32_t) V);
                        out_vals[p * 16 + j] = (j == 0u) ? 12.0f : (5.0f - 0.1f * (float) j);
                    }
                }
            };

            QumaEngine eng;
            QumaEngineConfig cfg{};
            cfg.dflash_len = K;
            CHECK(eng.init(mock, tmp_w4, nullptr, cfg), "init DFlash2 W8 sweep");
            CHECK(eng.load_dflash(tmp_qdf_w8), "load_dflash W8");
            CHECK(eng.set_draft_vocab_map(biling_ids), "set bilingual 128 map for DFlash2");

            int first_diff = -99;
            QumaGenStats b1{}, sp{};
            CHECK(eng.verify_speculative_parity(test_prompt, 24, 0, first_diff, &b1, &sp), "DFlash2 K parity PASS");
            CHECK(first_diff == -1, "DFlash2 K must be 100% bit-exact (first_diff == -1)");
            CHECK(eng.dflash_kv_len() == eng.kv_len(), "df2_kv_ctx == kv_len invariant");
            CHECK(eng.has_dflash_graph(K), "static dflash_graphs_[K] baked");
            CHECK(seen_df2_v == 128u && seen_tgt_v == 256u, "DFlash2 uses bilingual V=128 while Target ALWAYS full V=256!");
            CHECK(sp.spec_accepted > 0, "DFlash2 drafts accepted");

            // Check W8A16_G32 symbols + 5 target tap_copy dispatches on K=4
            if (K == 4) {
                bool saw_w8 = false, saw_tap = false;
                for (const auto & kv : mock.graph_logs) {
                    if (count_symbol(kv.second, "k_quma_dense_w8_g32_nt5") == 20) saw_w8 = true; // 5L x (qkv,o,gu,dn)
                    if (count_symbol(kv.second, QUMA_K_DF2_TAP_COPY) == 5) saw_tap = true;       // 5 target taps!
                }
                CHECK(saw_w8,  "DFlash2 W8 K=4 graph emits 20x k_quma_dense_w8_g32_nt5");
                CHECK(saw_tap, "Target verify graph emits 5x k_quma_df2_tap_copy at layers {20,24,28,32,36}");
            }

            eng.shutdown();
            CHECK(mock.live_allocs() == 0 && mock.live_graphs() == 0, "0 leaks after DFlash2 W8 K shutdown");
            CHECK(mock.abi_violations == 0, "0 ABI violations DFlash2 W8 K");
        }
        std::printf("[PASS] 7a DFlash2 W8A16_G32 + Bilingual 128 Chain sweep K=1..7: ALL first_diff=-1, 20x W8 + 5x tap_copy verified, 0 leaks!\n");
    }

    // 7b: DFlash2 W4A16_G32 + Tree Mode + Adaptive Depth (non-contiguous branch gather + inject + first_diff=-1)
    {
        QumaMockBackend mock;
        mock.oracle = [&](bool /*is_mtp*/, int32_t kv_pos, uint32_t N, uint32_t V, int32_t * top1, float * lg) {
            for (uint32_t t = 0; t < N; ++t) {
                const int32_t pos = (N == 1u) ? kv_pos : mock.last_positions()[t];
                const int32_t pred = target_seq_tok(pos);
                top1[t] = pred;
                lg[(size_t) t * V + (size_t) pred] = 10.0f;
            }
        };
        mock.df2_oracle = [&](int32_t kv_pos, uint32_t A, uint32_t V, int32_t * out_ids, float * out_vals) {
            for (uint32_t p = 0; p < A; ++p) {
                const int32_t want = target_seq_tok(kv_pos + (int32_t) p);
                // Put target token as #2 hedge at p==0 so Tree-DFlash2 accepts a non-contiguous branch!
                out_ids[p * 16 + 0]  = (want + 3) % (int32_t) V;
                out_vals[p * 16 + 0] = 8.2f;
                out_ids[p * 16 + 1]  = want;
                out_vals[p * 16 + 1] = 8.0f;
                for (uint32_t j = 2; j < 16u; ++j) {
                    out_ids[p * 16 + j]  = (want + (int32_t) j + 5) % (int32_t) V;
                    out_vals[p * 16 + j] = 2.0f - 0.1f * (float) j;
                }
            }
        };
        QumaEngine eng;
        QumaEngineConfig cfg{};
        cfg.dflash_len      = 5;
        cfg.dflash_tree     = true;
        cfg.dflash_adaptive = true;
        CHECK(eng.init(mock, tmp_w4, nullptr, cfg), "init DFlash2 W4 Tree");
        CHECK(eng.load_dflash(tmp_qdf_w4), "load_dflash W4");
        int first_diff = -99;
        QumaGenStats b1{}, sp{};
        CHECK(eng.verify_speculative_parity(test_prompt, 24, 0, first_diff, &b1, &sp), "DFlash2 W4 Tree parity PASS");
        CHECK(first_diff == -1, "DFlash2 W4 Tree MUST be 100% lossless (first_diff == -1)");
        CHECK(eng.dflash_kv_len() == eng.kv_len(), "Tree df2_kv_ctx == kv_len invariant");
        CHECK(count_symbol(mock.direct_log, QUMA_K_DF2_GATHER_TAP_ROWS) > 0, "Non-contiguous Tree branch triggered k_quma_df2_gather_tap_rows!");
        CHECK(eng.dflash().sel_cache_misses() > 0 && eng.dflash().sel_cache_hits() > 0,
              "Lazy pread DFlash2 selector cache must record misses + hits!");
        std::printf("[PASS] 7b DFlash2 W4A16_G32 Tree+Adaptive: first_diff=%d, accepted=%d/%d, non-contiguous gather & lazy pread selector (%llu miss/%llu hit) verified!\n",
                    first_diff, sp.spec_accepted, sp.spec_drafted,
                    (unsigned long long) eng.dflash().sel_cache_misses(),
                    (unsigned long long) eng.dflash().sel_cache_hits());
        eng.shutdown();
        CHECK(mock.live_allocs() == 0 && mock.live_graphs() == 0, "0 leaks DFlash2 W4 Tree");
        CHECK(mock.abi_violations == 0, "0 ABI violations DFlash2 W4 Tree");
    }

    // 7c: Phase 7 Native F16 (--fmt f16) & Mixed High-Precision (--fmt f16_attn_w8_mlp) DFlash2 Verification!
    const char * tmp_qdf_f16 = "test_tmp_df2_f16.qdf";
    const char * tmp_qdf_mix = "test_tmp_df2_f16_w8.qdf";
    CHECK(write_synth_qdf(tmp_qdf_f16, QUMA_F16), "write synth Native F16 .qdf");
    CHECK(write_synth_qdf(tmp_qdf_mix, QUMA_DFLASH_MIXED, QUMA_W8A16_G32_SOA), "write synth F16_ATTN+W8_MLP .qdf");
    {
        for (int mi = 0; mi < 2; ++mi) {
            const bool is_pure_f16 = (mi == 0);
            const char * qpath = is_pure_f16 ? tmp_qdf_f16 : tmp_qdf_mix;
            QumaMockBackend mock;
            mock.oracle = [&](bool /*is_mtp*/, int32_t kv_pos, uint32_t N, uint32_t V, int32_t * top1, float * lg) {
                for (uint32_t t = 0; t < N; ++t) {
                    const int32_t pred = target_seq_tok(kv_pos + (int32_t) t);
                    top1[t] = pred;
                    lg[(size_t) t * V + (size_t) pred] = 10.0f;
                }
            };
            mock.df2_oracle = [&](int32_t kv_pos, uint32_t A, uint32_t V, int32_t * out_ids, float * out_vals) {
                for (uint32_t p = 0; p < A; ++p) {
                    const int32_t want = target_seq_tok(kv_pos + (int32_t) p);
                    for (uint32_t j = 0; j < 16u; ++j) {
                        out_ids[p * 16 + j]  = (j == 0u) ? want : (int32_t)((want + (int32_t) j + 1) % (int32_t) V);
                        out_vals[p * 16 + j] = (j == 0u) ? 12.0f : (4.0f - 0.1f * (float) j);
                    }
                }
            };
            QumaEngine eng;
            QumaEngineConfig cfg{};
            cfg.dflash_len = 4; // B_run = 5
            CHECK(eng.init(mock, tmp_w4, nullptr, cfg), "init DFlash2 7c");
            CHECK(eng.load_dflash(qpath), "load_dflash 7c");
            CHECK(std::strcmp(eng.dflash().format_name(), is_pure_f16 ? "F16" : "F16_ATTN+W8_MLP") == 0,
                  "7c format_name exact");
            CHECK(eng.dflash().layers[0].attn_kv_slice.qs_va ==
                  eng.dflash().layers[0].attn_qkv.qs_va + 2048ULL * 2048ULL * 2ULL,
                  "7c zero-copy F16 K+V slice byte offset exact");
            CHECK(eng.dflash().uses_w8() == !is_pure_f16, "7c uses_w8 exact");

            int first_diff = -99;
            QumaGenStats b1{}, sp{};
            CHECK(eng.verify_speculative_parity(test_prompt, 24, 0, first_diff, &b1, &sp), "7c parity PASS");
            CHECK(first_diff == -1, "7c first_diff == -1");
            CHECK(eng.dflash_kv_len() == eng.kv_len(), "7c df2_kv_ctx == kv_len");

            // Inspect baked DFlash2 K=4 (B_run=5) graph:
            //   Pure F16:       30x matvec_f16_sk1_nt5 (10 conv_proj + 20 heavy!), 0x dense_w8_g32_nt5, 0x quant_f16_g32!
            //   F16_ATTN+W8:    20x matvec_f16_sk1_nt5 (10 conv_proj + 10 attn),  10x dense_w8_g32_nt5 (10 ffn), 0x quant_f16_g32!
            bool saw_expected_graph = false;
            for (const auto & kv : mock.graph_logs) {
                const size_t n_f16 = count_symbol(kv.second, "k_quma_matvec_f16_sk1_nt5");
                const size_t n_w8  = count_symbol(kv.second, "k_quma_dense_w8_g32_nt5");
                const size_t n_q32 = count_symbol(kv.second, QUMA_K_QUANT_F16_G32);
                if (is_pure_f16 && n_f16 == 30 && n_w8 == 0 && n_q32 == 0) saw_expected_graph = true;
                if (!is_pure_f16 && n_f16 == 20 && n_w8 == 10 && n_q32 == 0) saw_expected_graph = true;
            }
            CHECK(saw_expected_graph, "7c DFlash2 F16/Mixed graph exact kernel dispatch counts (0 quant_f16_g32!)");

            eng.shutdown();
            CHECK(mock.live_allocs() == 0 && mock.live_graphs() == 0 && mock.abi_violations == 0, "0 leaks 7c");
        }
        std::printf("[PASS] 7c Native F16 (30x matvec_f16, 0 quant) & F16_ATTN+W8_MLP (20x matvec_f16 + 10x W8): first_diff=-1, 0 leaks!\n");
    }
    std::remove(tmp_qdf_f16);
    std::remove(tmp_qdf_mix);

    // ------------------------------------------------------------------------
    // TEST 8: Phase 6A Per-Layer Mixed MoE (M3 hybrid_b5 & M4 sens_w4) + eval_ppl & .qlog Dump
    // ------------------------------------------------------------------------
    std::printf("\n=== TEST 8: Phase 6A Per-Layer Mixed MoE (M3/M4) + Exact eval_ppl & .qlog ===\n");
    const char * tmp_m3   = "test_tmp_engine_m3.quma";
    const char * tmp_m4   = "test_tmp_engine_m4.quma";
    const char * tmp_qlog = "test_tmp_eval.qlog";
    CHECK(write_full_synth_quma(tmp_m3, QUMA_MOE_PER_LAYER_MIX, false, 0), "write synth M3 hybrid_b5 (--no-mtp)");
    CHECK(write_full_synth_quma(tmp_m4, QUMA_MOE_PER_LAYER_MIX, false, 1), "write synth M4 sens_w4 (--no-mtp)");

    // 8a: Verify M3 hybrid_b5 (40x 4a_exact GU, 28x base5 DN, 12x 4a_exact DN) + per-layer vp_scale!
    {
        QumaMockBackend mock;
        QumaEngine eng;
        CHECK(eng.init(mock, tmp_m3, nullptr), "init M3 hybrid_b5");
        CHECK(!eng.model().mtp.present, "M3 must be trunk-only (--no-mtp)");
        CHECK(eng.build_step_graph(1, false), "build M3 N=1 graph");
        uint64_t gid = 0;
        for (const auto & kv : mock.graph_logs) gid = kv.first;
        const auto & glog = mock.graph_logs[gid];
        CHECK(count_symbol(glog, QUMA_K_MOE_GU_4A_EXACT) == 40, "M3: 40x 4a_exact GU");
        CHECK(count_symbol(glog, QUMA_K_MOE_DN_BASE5)    == 28, "M3: 28x base5 DN");
        CHECK(count_symbol(glog, QUMA_K_MOE_DN_4A_EXACT) == 12, "M3: 12x 4a_exact DN");
        CHECK(count_symbol(glog, QUMA_K_FWHT256_QUANT)   == 80, "M3: 80x FWHT256");
        // Verify exact per-layer vp_scale: 52x 1.063 (40 GU + 12 DN) and 28x 1.042 (28 Base5 DN)!
        int n_vp_4a = 0, n_vp_b5 = 0;
        for (const auto & r : glog) {
            if (r.symbol == QUMA_K_FWHT256_QUANT && r.kernargs.size() == sizeof(QumaFwhtQuantArgs)) {
                QumaFwhtQuantArgs fa{};
                std::memcpy(&fa, r.kernargs.data(), sizeof(fa));
                if (std::fabs(fa.vp_scale - 1.063f) < 1e-5f) ++n_vp_4a;
                if (std::fabs(fa.vp_scale - 1.042f) < 1e-5f) ++n_vp_b5;
            }
        }
        CHECK(n_vp_4a == 52 && n_vp_b5 == 28, "M3 per-layer vp_scale must be 52x 1.063 + 28x 1.042");
        eng.shutdown();
        CHECK(mock.live_allocs() == 0 && mock.live_graphs() == 0 && mock.abi_violations == 0, "M3 clean shutdown");
        std::printf("[PASS] 8a M3 hybrid_b5: 40x 4A-Exact GU + 28x Base5 DN + 12x 4A-Exact DN, vp_scale=(52x 1.063, 28x 1.042)\n");
    }

    // 8b: Verify M4 sens_w4 (1x W4G64 GU + 39x 4A-Exact GU + 3x W4G64 DN + 5x Base5 DN + 32x 4A-Exact DN) + eval_ppl & .qlog!
    {
        QumaMockBackend mock;
        mock.oracle = [](bool, int32_t kv_pos, uint32_t N, uint32_t V, int32_t * top1, float * lg) {
            for (uint32_t t = 0; t < N; ++t) {
                const int32_t pred = (int32_t)((uint32_t)(kv_pos + (int32_t) t + 1) % V);
                top1[t] = pred;
                for (uint32_t j = 0; j < V; ++j) lg[(size_t) t * V + j] = 0.0f;
                lg[(size_t) t * V + (size_t) pred] = 6.0f;
            }
        };
        QumaEngine eng;
        CHECK(eng.init(mock, tmp_m4, nullptr), "init M4 sens_w4");
        CHECK(eng.build_step_graph(1, false), "build M4 N=1 graph");
        uint64_t gid = 0;
        for (const auto & kv : mock.graph_logs) gid = kv.first;
        const auto & glog = mock.graph_logs[gid];
        CHECK(count_symbol(glog, QUMA_K_MOE_GU_W4G64)    == 1,  "M4: 1x W4G64 GU (L0)");
        CHECK(count_symbol(glog, QUMA_K_MOE_GU_4A_EXACT) == 39, "M4: 39x 4A-Exact GU");
        CHECK(count_symbol(glog, QUMA_K_MOE_DN_W4G64)    == 3,  "M4: 3x W4G64 DN (L0,L1,L39)");
        CHECK(count_symbol(glog, QUMA_K_MOE_DN_BASE5)    == 5,  "M4: 5x Base5 DN (L2,3,36,37,38)");
        CHECK(count_symbol(glog, QUMA_K_MOE_DN_4A_EXACT) == 32, "M4: 32x 4A-Exact DN");
        CHECK(count_symbol(glog, QUMA_K_FWHT256_QUANT)   == 76, "M4: 76x FWHT256 (80 - 4 W4G64)");
        CHECK(count_symbol(glog, QUMA_K_QUANT_F16_G64)   == 4,  "M4: 4x G64 quant for W4G64 layers");

        // Exact teacher-forced eval_ppl over 19 tokens (18 scored: 8 + 8 + 2 chunks!)
        std::vector<int32_t> ev_toks(19);
        for (int i = 0; i < 19; ++i) ev_toks[i] = i;
        QumaPplStats ps{};
        CHECK(eng.eval_ppl(ev_toks, ps, tmp_qlog, true), "eval_ppl + FP16 .qlog dump");
        // Analytical NLL for logits = {6.0 at target, 0.0 at 255 others}: log(e^6 + 255) - 6
        const double exp_nll = std::log(std::exp(6.0) + 255.0) - 6.0;
        CHECK(ps.n_scored == 18 && ps.top1_hits == 18, "eval_ppl scored 18/18 top-1 hits");
        CHECK(std::fabs(ps.mean_nll - exp_nll) < 1e-6, "eval_ppl analytical mean_nll exact!");
        CHECK(std::fabs(ps.ppl - std::exp(exp_nll)) < 1e-6, "eval_ppl analytical PPL exact!");
        // Verify .qlog file size: 32B hdr + 18*4B targets + 18*256*2B FP16 logits = 9320 B
        FILE * qf = std::fopen(tmp_qlog, "rb");
        CHECK(qf != nullptr, ".qlog created");
        if (qf) {
            std::fseek(qf, 0, SEEK_END);
            const long sz = std::ftell(qf);
            std::fclose(qf);
            CHECK(sz == (long)(32 + 18 * 4 + 18 * 256 * 2), ".qlog exact byte size");
        }
        eng.shutdown();
        CHECK(mock.live_allocs() == 0 && mock.live_graphs() == 0 && mock.abi_violations == 0, "M4 clean shutdown");
        std::printf("[PASS] 8b M4 sens_w4 (1/39 GU, 3/5/32 DN, 76 FWHT + 4 G64) + eval_ppl (PPL=%.4f exact, .qlog=9320B)\n", ps.ppl);
    }

    // ------------------------------------------------------------------------
    // TEST 9: Phase 7 Edge-Case Hardening (ENG-1, ENG-2, DF-2, DF-3, HOST-2)
    // ------------------------------------------------------------------------
    std::printf("\n=== TEST 9: Phase 7 Edge-Case Hardening (ENG-1/2, DF-2/3, HOST-2) ===\n");
    {
        QumaMockBackend mock;
        mock.oracle = [&](bool /*is_mtp*/, int32_t kv_pos, uint32_t N, uint32_t V, int32_t * top1, float * lg) {
            for (uint32_t t = 0; t < N; ++t) {
                const int32_t pred = target_seq_tok(kv_pos + (int32_t) t);
                top1[t] = pred;
                lg[(size_t) t * V + (size_t) pred] = 10.0f;
            }
        };
        // DF-3: Emit hostile out-of-range sentinel 0x7FFFFFFF & -5 from DFlash2 Top-16 -> MUST clamp safely!
        mock.df2_oracle = [&](int32_t /*kv_pos*/, uint32_t A, uint32_t /*V*/, int32_t * out_ids, float * out_vals) {
            for (uint32_t p = 0; p < A; ++p) {
                for (uint32_t j = 0; j < 16u; ++j) {
                    out_ids[p * 16 + j]  = (j == 0u) ? 0x7FFFFFFF : -5;
                    out_vals[p * 16 + j] = 1.0f;
                }
            }
        };
        QumaEngine eng;
        QumaEngineConfig cfg{};
        cfg.max_ctx          = 64;
        cfg.dflash_len       = 3;
        cfg.dflash_tree      = true;
        cfg.dflash_tree_temp = 1.0f;
        cfg.dflash_depth_pen = 0.0f;
        CHECK(eng.init(mock, tmp_w4, nullptr, cfg), "init test 9");
        CHECK(eng.load_dflash(tmp_qdf_w8), "load dflash test 9");

        // DF-3: hostile sentinel IDs must be clamped cleanly to [0, vocab)
        QumaDraftTree hostile_tree{};
        CHECK(eng.dflash_draft_block(10, 3, hostile_tree), "DF-3 hostile sentinel draft succeeds");
        for (int u = 1; u < hostile_tree.N; ++u) {
            CHECK(hostile_tree.tokens[u] >= 0 && (uint32_t) hostile_tree.tokens[u] < eng.header().vocab_size,
                  "DF-3 drafted token strictly clamped inside [0, vocab)");
        }

        // ENG-2: Issue #14 unlocks DFlash2 speculative sampling for temp > 0 while keeping df2_kv_len == kv_len;
        //        when dflash_len == 0, temp > 0 skips DFlash2 KV mirroring (df2_kv_len stays 0)!
        std::vector<int32_t> temp_out;
        CHECK(eng.generate(test_prompt, 8, 0.7f, 123ULL, temp_out), "ENG-2 temp>0 DFlash2 speculative sampling PASS");
        CHECK(eng.dflash_kv_len() == eng.kv_len(), "ENG-2 temp>0 with dflash_len>0 keeps df2_kv_len == kv_len (zero desync!)");
        {
            auto eng_b1 = std::make_unique<QumaEngine>();
            QumaEngineConfig cfg_b1 = cfg;
            cfg_b1.dflash_len = 0;
            CHECK(eng_b1->init(mock, tmp_w4, nullptr, cfg_b1), "ENG-2 b1 init");
            CHECK(eng_b1->load_dflash(tmp_qdf_w8), "ENG-2 b1 load_dflash");
            std::vector<int32_t> b1_out;
            CHECK(eng_b1->generate(test_prompt, 8, 0.7f, 123ULL, b1_out), "ENG-2 temp>0 dflash_len=0 PASS");
            CHECK(eng_b1->dflash_kv_len() == 0, "ENG-2 temp>0 with dflash_len=0 skips DFlash2 KV mirror");
            CHECK(temp_out == b1_out, "ENG-2 temp>0 DFlash2 matches Batch=1 bit-exact!");
            eng_b1->shutdown();
        }

        // ENG-1: profile_xray(N) MUST return false when kv_len_ + N > max_ctx (zero KV OOB!)
        std::vector<int32_t> long_prompt(62, 10);
        int32_t ft = 0;
        CHECK(eng.prefill(long_prompt, ft, nullptr, nullptr, false), "prefill 62 tokens @ max_ctx=64");
        QumaXrayStats xs_oob{};
        CHECK(!eng.profile_xray(4, xs_oob, false), "ENG-1 profile_xray(4) rejected at kv_len=62, max_ctx=64!");
        CHECK(eng.profile_xray(2, xs_oob, false),  "ENG-1 profile_xray(2) allowed at kv_len=62, max_ctx=64!");

        // HOST-2: Corrupt/hostile GGUF with absurd string length (100 GiB) returns false without bad_alloc!
        const char * tmp_bad_gguf = "test_tmp_corrupt.gguf";
        {
            FILE * bf = std::fopen(tmp_bad_gguf, "wb");
            CHECK(bf != nullptr, "create corrupt gguf");
            if (bf) {
                const uint32_t ver = 3u;
                const uint64_t nt = 1ULL, nkv = 1ULL, huge_len = 100ULL << 30;
                std::fwrite("GGUF", 1, 4, bf);
                std::fwrite(&ver, 4, 1, bf);
                std::fwrite(&nt,  8, 1, bf);
                std::fwrite(&nkv, 8, 1, bf);
                std::fwrite(&huge_len, 8, 1, bf);
                std::fclose(bf);
            }
        }
        QumaTokenizer bad_tok;
        QumaPleReader bad_ple;
        CHECK(!bad_tok.load_from_gguf(tmp_bad_gguf), "HOST-2 tokenizer rejects corrupt GGUF without crash");
        CHECK(!bad_ple.open(tmp_bad_gguf),           "HOST-2 PLE reader rejects corrupt GGUF without crash");
        std::remove(tmp_bad_gguf);

        eng.shutdown();
        CHECK(mock.live_allocs() == 0 && mock.live_graphs() == 0 && mock.abi_violations == 0, "test 9 clean shutdown");
        std::printf("[PASS] TEST 9: ENG-1 OOB guard, ENG-2 temp>0 sync, DF-2 temp=1/pen=0, DF-3 sentinel clamp, HOST-2 corrupt GGUF ALL PASS!\n");
    }

    // ------------------------------------------------------------------------
    // TEST 10: Phase 9B Full Suite — Alg-1 (VQ4D-S8/S10), Alg-3 (LM4_i8),
    //          Alg-4 (GDN 3-Stage Fusion), Alg-5 (N=64 Batch Prefill + 0-VRAM Alias + Async Prefetch),
    //          Alg-6 (2048 Ring + 40KiB Draft KV + decode1_df2_graph_ + Unbiased bypass_ema & Re-Probe)
    // ------------------------------------------------------------------------
    std::printf("\n=== TEST 10: Phase 9B Alg-1 / Alg-3 / Alg-4 / Alg-5 / Alg-6 Verification ===\n");
    const char * tmp_p9 = "test_tmp_p9_deep12_dn4.quma";
    CHECK(write_full_synth_quma(tmp_p9, QUMA_MOE_PER_LAYER_MIX, false, 2, QUMA_LM4_I8_G32_SOA),
          "write synth p9_deep12_dn4 .quma (VQ4D-S8/S10 + LM4_i8)");

    // 10a: Alg-1 (VQ4D-S8/S10 vp_scale==1.0f exact) + Alg-3 (LM4_i8 Target + DFlash2 + Bilingual Slice)
    {
        QumaMockBackend mock;
        QumaEngine eng;
        QumaEngineConfig cfg{};
        cfg.max_ctx       = 4096;
        cfg.dflash_len    = 4;
        cfg.prefill_chunk = 64;
        CHECK(eng.init(mock, tmp_p9, nullptr, cfg), "10a init p9_deep12_dn4");
        CHECK(eng.model().lm_head.dtype == QUMA_LM4_I8_G32_SOA, "10a lm_head dtype == QUMA_LM4_I8_G32_SOA (23)");
        CHECK(eng.load_dflash(tmp_qdf_w8), "10a load_dflash W8");
        // Verify Alg-6 2048 circular ring VRAM savings: KV buf = 10.0 MiB (+ 40 KiB draft KV in scratch)
        const size_t df2_kv_and_sc = eng.dflash_gpu_bytes() - eng.dflash().gpu_buf.size;
        CHECK(df2_kv_and_sc < 14ULL * 1024 * 1024, "10a Alg-6 2048 circular ring saves 10 MiB @ 4K ctx (<14 MiB KV+scratch!)");

        CHECK(eng.build_step_graph(1, false), "10a build N=1 seq graph");
        CHECK(eng.build_step_graph(5, true, true), "10a build N=5 chain graph");
        const auto & g1 = mock.graph_logs.at(1);
        const auto & g5 = mock.graph_logs.at(2);
        CHECK(count_symbol(g1, QUMA_K_MOE_GU_VQ4D_S10) == 12, "10a: 12x VQ4D-S10 GU");
        CHECK(count_symbol(g1, QUMA_K_MOE_GU_VQ4D_S8)  == 28, "10a: 28x VQ4D-S8 GU");
        CHECK(count_symbol(g1, QUMA_K_MOE_DN_VQ4D_S10) == 4,  "10a: 4x VQ4D-S10 DN");
        CHECK(count_symbol(g1, QUMA_K_MOE_DN_VQ4D_S8)  == 36, "10a: 36x VQ4D-S8 DN");
        CHECK(count_symbol(g1, QUMA_K_FWHT256_QUANT)   == 80, "10a: 80x FWHT256");
        CHECK(count_symbol(g1, "k_quma_lm4_g32_nt1")   == 1,  "10a: Target N=1 uses k_quma_lm4_g32_nt1");
        CHECK(count_symbol(g5, "k_quma_lm4_g32_nt5")   == 1,  "10a: Target N=5 uses k_quma_lm4_g32_nt5");

        int n_vp_s8 = 0, n_vp_s10 = 0;
        for (const auto & r : g1) {
            if (r.symbol == QUMA_K_FWHT256_QUANT && r.kernargs.size() == sizeof(QumaFwhtQuantArgs)) {
                QumaFwhtQuantArgs fa{}; std::memcpy(&fa, r.kernargs.data(), sizeof(fa));
                if (std::fabs(fa.vp_scale - 1.050f) < 1e-6f) ++n_vp_s8;
                if (std::fabs(fa.vp_scale - 1.022f) < 1e-6f) ++n_vp_s10;
            }
        }
        CHECK(n_vp_s8 == 64 && n_vp_s10 == 16,
              "10a: default VQ4D OLS vp_scale (64x S8 @ 1.050 + 16x S10 @ 1.022)!");

        // Verify custom --vq4d-vp override cleanly propagates to FWHT kernargs
        {
            QumaEngine eng_vp;
            QumaEngineConfig cfg_vp = cfg;
            cfg_vp.vq4d_s8_vp  = 1.055f;
            cfg_vp.vq4d_s10_vp = 1.028f;
            CHECK(eng_vp.init(mock, tmp_p9, nullptr, cfg_vp), "10a custom --vq4d-vp init");
            CHECK(eng_vp.build_step_graph(1, false), "10a custom --vq4d-vp build graph");
            const auto & g_vp = mock.graph_logs.at(mock.total_graphs_made);
            int c8 = 0, c10 = 0;
            for (const auto & r : g_vp) {
                if (r.symbol == QUMA_K_FWHT256_QUANT && r.kernargs.size() == sizeof(QumaFwhtQuantArgs)) {
                    QumaFwhtQuantArgs fa{}; std::memcpy(&fa, r.kernargs.data(), sizeof(fa));
                    if (std::fabs(fa.vp_scale - 1.055f) < 1e-6f) ++c8;
                    if (std::fabs(fa.vp_scale - 1.028f) < 1e-6f) ++c10;
                }
            }
            CHECK(c8 == 64 && c10 == 16, "10a: custom --vq4d-vp 1.055,1.028 override exact!");
            eng_vp.shutdown();
        }

        // Draft a block -> verify DFlash2 graph uses k_quma_lm4_g32_nt4 + ring_mask=2047u + non-null draft_k/v!
        QumaDraftTree dt{};
        CHECK(eng.dflash_draft_block(10, 4, dt), "10a dflash_draft_block(K=4) with LM4_i8");
        bool saw_df2_lm4 = false, saw_df2_ring = false;
        for (const auto & kv : mock.graph_logs) {
            if (count_symbol(kv.second, "k_quma_lm4_g32_nt4") == 1) saw_df2_lm4 = true;
            int n_qk_ring = 0, n_gqa_ring = 0;
            for (const auto & r : kv.second) {
                if (r.symbol == QUMA_K_DF2_QK_NORM_ROPE_KV) {
                    QumaDf2QkRopeKvArgs a{}; std::memcpy(&a, r.kernargs.data(), sizeof(a));
                    if (a.is_inject == 0u && a.ring_mask == 2047u && a.draft_k_va && a.draft_v_va) ++n_qk_ring;
                }
                if (r.symbol == QUMA_K_DF2_GQA_ATTN) {
                    QumaDf2GqaArgs a{}; std::memcpy(&a, r.kernargs.data(), sizeof(a));
                    if (a.ring_mask == 2047u && a.draft_k_va && a.draft_v_va) ++n_gqa_ring;
                }
            }
            if (n_qk_ring == 5 && n_gqa_ring == 5) saw_df2_ring = true;
        }
        CHECK(saw_df2_lm4,  "10a: DFlash2 K=4 draft graph dispatches k_quma_lm4_g32_nt4");
        CHECK(saw_df2_ring, "10a: DFlash2 draft graph uses ring_mask=2047u + non-null 40KiB draft_k/v");

        eng.shutdown();
        CHECK(mock.live_allocs() == 0 && mock.live_graphs() == 0 && mock.abi_violations == 0, "10a clean shutdown");
        std::printf("[PASS] 10a Alg-1 (12/28 GU + 4/36 DN VQ4D, OLS vp=1.050/1.022 + --vq4d-vp) & Alg-3 (LM4_i8 Target+DF2) & 2048 Ring verified!\n");
    }

    // 10b: Alg-5 (N=64 Batch Prefill + Static prefill_chunk_graph_ + Async Double-Buffer + Inlined DF2 Inject + BATCH==SEQ)
    {
        QumaMockBackend mock;
        mock.oracle = [&](bool /*is_mtp*/, int32_t kv_pos, uint32_t N, uint32_t V, int32_t * top1, float * lg) {
            for (uint32_t t = 0; t < N; ++t) {
                const int32_t pos = (N == 1u) ? kv_pos : mock.last_positions()[t];
                const int32_t pred = target_seq_tok(pos);
                top1[t] = pred;
                lg[(size_t) t * V + (size_t) pred] = 10.0f;
            }
        };
        QumaEngine eng;
        QumaEngineConfig cfg{};
        cfg.max_ctx       = 4096;
        cfg.dflash_len    = 4;
        cfg.prefill_chunk = 64;
        CHECK(eng.init(mock, tmp_p9, nullptr, cfg), "10b init Alg-5 N=64");
        CHECK(eng.prefill_64_active(), "10b prefill_64_active() == true");
        CHECK(eng.load_dflash(tmp_qdf_w8), "10b load_dflash W8");

        // Test 3 prompt lengths: 140 (64+64+12), 133 (64+64+5), and 64 (exact 64)
        for (int plen : { 140, 133, 64 }) {
            std::vector<int32_t> p(plen);
            for (int i = 0; i < plen; ++i) p[i] = 10 + (i % 200);
            int32_t ft = -1;
            std::vector<float> logits;
            CHECK(eng.prefill(p, ft, &logits, nullptr, true), "10b N=64 prefill succeeds");
            CHECK(eng.kv_len() == plen && eng.dflash_kv_len() == plen, "10b kv_len == df2_kv_ctx == plen");
            CHECK(ft == target_seq_tok(plen - 1), "10b last-token argmax exact across N=64 + tail");
        }
        CHECK(eng.has_prefill_chunk_graph(), "10b reusable static prefill_chunk_graph_ built");
        CHECK(mock.total_graphs_made == 1, "10b ONLY 1 prefill_chunk_graph_ created & reused across all N=64 chunks!");

        // Inspect baked prefill_chunk_graph_ (id == 1)
        const auto & pfg = mock.graph_logs.at(1);
        CHECK(count_symbol(pfg, QUMA_K_DENSE_W4_G32_PREFILL)      > 200, "10b: L2-tiled W4 Prefill GEMM used across 40L");
        CHECK(count_symbol(pfg, QUMA_K_DENSE_W8_G32_PREFILL)      == 6,  "10b: 6x W8 Prefill GEMM for inlined N=64 DF2 inject");
        CHECK(count_symbol(pfg, QUMA_K_HC_UP_PRE_PREFILL)         == 80, "10b: 80x hc_up_pre_prefill");
        CHECK(count_symbol(pfg, QUMA_K_MATVEC_F16_PREFILL)        == 40, "10b: 40x router matvec_f16_prefill");
        CHECK(count_symbol(pfg, QUMA_K_ROUTER_TOPK_DEDUP_PREFILL) == 40, "10b: 40x router_topk_dedup_prefill");
        CHECK(count_symbol(pfg, QUMA_K_QSA_FA2_PREFILL)           == 10, "10b: 10x Wave64 QSA FA2 Prefill");
        CHECK(count_symbol(pfg, QUMA_K_MOE_GU_VQ4D_S10_PREFILL)   == 12, "10b: 12x VQ4D-S10 GU Prefill");
        CHECK(count_symbol(pfg, QUMA_K_MOE_GU_VQ4D_S8_PREFILL)    == 28, "10b: 28x VQ4D-S8 GU Prefill");
        CHECK(count_symbol(pfg, QUMA_K_MOE_DN_VQ4D_S10_PREFILL)   == 4,  "10b: 4x VQ4D-S10 DN Prefill");
        CHECK(count_symbol(pfg, QUMA_K_MOE_DN_VQ4D_S8_PREFILL)    == 36, "10b: 36x VQ4D-S8 DN Prefill");
        CHECK(count_symbol(pfg, QUMA_K_DF2_QK_NORM_ROPE_KV)       == 5,  "10b: 5x inlined N=64 DF2 KV ring inject");
        int n_pf_chunk16 = 0, n_pf_linear = 0;
        for (const auto & r : pfg) {
            if (r.symbol == QUMA_K_DENSE_W4_G32_PREFILL) {
                QumaPrefillDenseArgs a{}; std::memcpy(&a, r.kernargs.data(), sizeof(a));
                const bool expect_c16 = (a.M == 256u && a.K == 8192u) || (a.M == 1024u && a.K == 2048u);
                CHECK(a.flags == (expect_c16 ? 1u : 0u),
                      "10b: hc_down(256x8192) & shexp_gu(1024x2048) MUST set flags=1u (16-grp 0-ULP acc), others 0u");
                if (a.flags == 1u) ++n_pf_chunk16; else ++n_pf_linear;
            }
            if (r.symbol == QUMA_K_QSA_FA2_PREFILL) {
                CHECK(r.gx == 32u && r.gy == 4u && r.bx == 256u, "10b: QSA FA2 grid=(32,4,1),bx=256");
            }
            if (r.symbol == QUMA_K_DF2_QK_NORM_ROPE_KV) {
                QumaDf2QkRopeKvArgs a{}; std::memcpy(&a, r.kernargs.data(), sizeof(a));
                CHECK(a.is_inject == 1u && a.kv_imm == -1 && a.ring_mask == 2047u && a.N == 64u,
                      "10b: inlined N=64 DF2 inject uses kv_imm=-1, ring_mask=2047u, N=64");
            }
        }
        CHECK(n_pf_chunk16 == 120 && n_pf_linear > 100,
              "10b: exact 120x flags=1u (80 hc_down + 40 shexp_gu) hierarchical acc dispatches");

        // Verify N=64 BATCH == N=1 SEQ determinism on 70-token prompt!
        std::vector<int32_t> p70(70);
        for (int i = 0; i < 70; ++i) p70[i] = 15 + (i % 180);
        int det_diff = -99; float bs_diff = -1.0f;
        CHECK(eng.verify_determinism(p70, 8, det_diff, bs_diff), "10b N=64 vs N=1 verify_determinism PASS");
        CHECK(det_diff == -1 && bs_diff == 0.0f, "10b N=64 BATCH == N=1 SEQ 0.000000");

        eng.shutdown();
        CHECK(mock.live_allocs() == 0 && mock.live_graphs() == 0 && mock.abi_violations == 0, "10b clean shutdown");

        // Verify --prefill-chunk 8 A/B switch cleanly disables N=64 path
        QumaEngine eng8;
        QumaEngineConfig cfg8{}; cfg8.prefill_chunk = 8;
        CHECK(eng8.init(mock, tmp_p9, nullptr, cfg8), "10b init chunk=8 A/B");
        CHECK(!eng8.prefill_64_active(), "10b --prefill-chunk 8 disables N=64 path");
        eng8.shutdown();
        CHECK(mock.live_allocs() == 0 && mock.live_graphs() == 0, "10b chunk=8 clean shutdown");
        std::printf("[PASS] 10b Alg-5 N=64 Prefill (%zu pkts/graph, 1 reused graph, inlined DF2 inject, N=64==N=1, chunk=8 A/B)!\n",
                    pfg.size());
    }

    // 10c: Alg-6 (Ring Wrap > 2048 + Unbiased bypass_ema + 16-Step decode1_df2_graph_ + 2-Round Re-Probe & Recovery + A/B)
    {
        // Threshold calibration check
        {
            QumaMockBackend mock;
            QumaEngine eng;
            QumaEngineConfig cfg{};
            CHECK(eng.init(mock, tmp_p9, nullptr, cfg), "10c thresh init");
            CHECK(std::fabs(eng.dflash_bypass_threshold(2, false) - 1.60f) < 1e-5f, "Chain K=2 thresh == 1.60");
            CHECK(std::fabs(eng.dflash_bypass_threshold(4, true)  - 1.90f) < 1e-5f, "Tree K=4 thresh == 1.90");
            CHECK(std::fabs(eng.dflash_bypass_threshold(6, true)  - 2.25f) < 1e-5f, "Tree K=6 thresh == 2.25");
            eng.shutdown();
        }

        // Case 1: Adversarial 0% accept -> 4 warmup + 16x decode1_df2_graph_ + 2 reprobe + next bypass -> first_diff=-1!
        {
            QumaMockBackend mock;
            mock.oracle = [&](bool, int32_t kv_pos, uint32_t N, uint32_t V, int32_t * top1, float * lg) {
                for (uint32_t t = 0; t < N; ++t) {
                    const int32_t pos = (N == 1u) ? kv_pos : mock.last_positions()[t];
                    const int32_t pred = target_seq_tok(pos);
                    top1[t] = pred;
                    lg[(size_t) t * V + (size_t) pred] = 10.0f;
                }
            };
            mock.df2_oracle = [&](int32_t, uint32_t A, uint32_t, int32_t * out_ids, float * out_vals) {
                for (uint32_t p = 0; p < A; ++p) {
                    for (uint32_t j = 0; j < 16u; ++j) {
                        out_ids[p * 16 + j]  = 11 + (int32_t) j; // Never in [100..219] -> 0% accept!
                        out_vals[p * 16 + j] = 10.0f - 0.1f * (float) j;
                    }
                }
            };
            QumaEngine eng;
            QumaEngineConfig cfg{};
            cfg.max_ctx       = 2200;
            cfg.dflash_len    = 4;
            cfg.dflash_tree   = true;
            cfg.dflash_bypass = true;
            CHECK(eng.init(mock, tmp_p9, nullptr, cfg), "10c init adversarial bypass");
            CHECK(eng.load_dflash(tmp_qdf_w8), "10c load_dflash W8");

            // Also test circular ring wrap past 2048! (2055-token prompt -> df2_kv_ctx == 2055 > 2048!)
            std::vector<int32_t> long_p(2055, 25);
            int first_diff = -99;
            QumaGenStats b1{}, sp{};
            CHECK(eng.verify_speculative_parity(long_p, 28, 0, first_diff, &b1, &sp), "10c adversarial bypass + >2048 wrap parity");
            CHECK(first_diff == -1, "10c adversarial bypass + >2048 ring wrap MUST be 100% lossless (first_diff == -1)!");
            CHECK(eng.has_decode1_df2_graph(), "10c single-doorbell decode1_df2_graph_ built!");
            CHECK(sp.spec_rounds == 6, "10c exact 4 warmup + 2 reprobe rounds before 2nd bypass!");
            CHECK(sp.spec_b1_bypasses >= 20, "10c triggered 16-step bypass + re-entered bypass after failed reprobe!");
            CHECK(eng.dflash_kv_len() == eng.kv_len() && eng.dflash_kv_len() > 2080,
                  "10c 0-hole df2_kv_ctx == kv_len invariant preserved across >2048 wrap & bypass!");

            // Verify --no-dflash-bypass disables bypass cleanly
            QumaEngine eng_nb;
            cfg.dflash_bypass = false;
            CHECK(eng_nb.init(mock, tmp_p9, nullptr, cfg), "10c init --no-dflash-bypass");
            CHECK(eng_nb.load_dflash(tmp_qdf_w8), "10c load_dflash --no-dflash-bypass");
            std::vector<int32_t> out_nb;
            QumaGenStats nb_st{};
            CHECK(eng_nb.generate(test_prompt, 24, 0.0f, 0, out_nb, &nb_st), "10c --no-dflash-bypass generate");
            CHECK(nb_st.spec_b1_bypasses == 0, "10c --no-dflash-bypass has 0 bypasses");

            eng_nb.shutdown();
            eng.shutdown();
            CHECK(mock.live_allocs() == 0 && mock.live_graphs() == 0 && mock.abi_violations == 0, "10c adv clean shutdown");
            std::printf("[PASS] 10c-1 Alg-6 Ring>2048 + Unbiased Bypass: rounds=%d (4+2), bypasses=%d, first_diff=%d, kv=%d!\n",
                        sp.spec_rounds, sp.spec_b1_bypasses, first_diff, 2055 + 27);
        }

        // Case 2: Regime Transition Recovery (0% accept -> 16-step bypass -> 2-round reprobe recovers 100% accept!)
        {
            QumaMockBackend mock;
            mock.oracle = [&](bool, int32_t kv_pos, uint32_t N, uint32_t V, int32_t * top1, float * lg) {
                for (uint32_t t = 0; t < N; ++t) {
                    const int32_t pos = (N == 1u) ? kv_pos : mock.last_positions()[t];
                    const int32_t pred = target_seq_tok(pos);
                    top1[t] = pred;
                    lg[(size_t) t * V + (size_t) pred] = 10.0f;
                }
            };
            mock.df2_oracle = [&](int32_t kv_pos, uint32_t A, uint32_t V, int32_t * out_ids, float * out_vals) {
                const bool high_acc_phase = (kv_pos >= 25); // Transitions from high-entropy prose -> code at pos 25!
                for (uint32_t p = 0; p < A; ++p) {
                    const int32_t want = high_acc_phase ? target_seq_tok(kv_pos + (int32_t) p) : 11;
                    for (uint32_t j = 0; j < 16u; ++j) {
                        out_ids[p * 16 + j]  = (j == 0u) ? want : (int32_t)((want + (int32_t) j + 1) % (int32_t) V);
                        out_vals[p * 16 + j] = (j == 0u) ? 12.0f : (4.0f - 0.1f * (float) j);
                    }
                }
            };
            QumaEngine eng;
            QumaEngineConfig cfg{};
            cfg.dflash_len    = 4;
            cfg.dflash_tree   = false;
            cfg.dflash_bypass = true;
            CHECK(eng.init(mock, tmp_p9, nullptr, cfg), "10c-2 init recovery");
            CHECK(eng.load_dflash(tmp_qdf_w8), "10c-2 load_dflash");
            int first_diff = -99;
            QumaGenStats b1{}, sp{};
            CHECK(eng.verify_speculative_parity(test_prompt, 40, 0, first_diff, &b1, &sp), "10c-2 recovery parity PASS");
            CHECK(first_diff == -1, "10c-2 recovery MUST be 100% lossless");
            CHECK(sp.spec_b1_bypasses == 16, "10c-2 executed exactly 16 bypass steps then recovered via 2-round reprobe!");
            CHECK(sp.spec_accepted >= 12 && sp.final_ema_acc >= 2.5, "10c-2 resumed high-speed DFlash2 after recovery!");
            eng.shutdown();
            CHECK(mock.live_allocs() == 0 && mock.live_graphs() == 0 && mock.abi_violations == 0, "10c-2 clean shutdown");
            std::printf("[PASS] 10c-2 Alg-6 Re-Probe Recovery: bypasses=%d, recovered accepted=%d/%d, final_ema=%.2f, first_diff=%d!\n",
                        sp.spec_b1_bypasses, sp.spec_accepted, sp.spec_drafted, sp.final_ema_acc, first_diff);
        }
    }
    run_test_11_sampling_and_penalties(tmp_qdf_w8, test_prompt);

    std::remove(tmp_p9);

    std::remove(tmp_m3);
    std::remove(tmp_m4);
    std::remove(tmp_qlog);
    std::remove(tmp_qdf_w8);
    std::remove(tmp_qdf_w4);
    std::remove(tmp_w4);
    std::remove(tmp_mix);

    std::printf("\n=== ENGINE MOCK SUITE SUMMARY: %s (%d failures) ===\n",
                g_failures == 0 ? "ALL PASSED" : "FAILED", g_failures);
    return g_failures == 0 ? 0 : 1;
}
