// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma — Bare-Metal Static HIP Inference Engine for Qwen4-35B-A3B
//   - Zero llama.cpp / ggml runtime dependency
//   - Single 9.62 GiB static GPU weight arena + static KV/SSM/scratch arena
//   - Full 40 layers: Hyper-Connections (4 streams) + PLE (Layer 1, cached parallel NVMe IQ4_NL)
//     + 30L Gated DeltaNet + 10L QSA Full Attention (IMRoPE) + 40L L2-Dedup SoA MoE
//     + Shared Expert + Final HC Head + Exact W4A8_G32_SOA LM_HEAD
//   - Portable across RDNA 3 & RDNA 3.5 APUs (gfx1103 / gfx1150 / gfx1151 / gfx1152)
#include "quma_host.h"
#include "quma_kernels.cuh"
#include "quma_forward.cuh"
#include "quma_ple.h"
#include "quma_dflash2.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <chrono>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>

static inline void quma_check(hipError_t e, const char * msg) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "[Quma] HIP ERROR at %s: %s\n", msg, hipGetErrorString(e));
        std::exit(1);
    }
}

static void make_rademacher_host(float * out, int K, uint32_t seed) {
    uint32_t s = seed;
    for (int i = 0; i < K; ++i) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        out[i] = (s & 1u) ? -1.0f : 1.0f;
    }
}

// Tensor Pointer Table for Fast O(1) Layer Dispatch
// ============================================================================
struct QumaW4 { const void * ptr = nullptr; uint64_t sc_off = 0; };

struct QumaLayerWeights {
    bool is_full_attn = false;
    bool has_ple = false;
    const float * hc_attn_norm = nullptr;
    QumaW4         hc_attn_down{}, hc_attn_up{};
    const half  * hc_attn_inject = nullptr;

    const float * hc_ffn_norm = nullptr;
    QumaW4         hc_ffn_down{}, hc_ffn_up{};
    const half  * hc_ffn_inject = nullptr;

    // Linear attn (GDN)
    QumaW4         gdn_qkvz{}, gdn_out{};
    const half  * gdn_ba = nullptr;
    const float * gdn_conv1d = nullptr;
    const float * gdn_a = nullptr;
    const float * gdn_dt_bias = nullptr;
    const float * gdn_norm = nullptr;

    // Full attn (QSA)
    QumaW4         attn_qkv{}, attn_o{}, idx_qk{};
    const float * attn_q_norm = nullptr;
    const float * attn_k_norm = nullptr;
    const float * idx_q_norm = nullptr;
    const float * idx_k_norm = nullptr;

    // PLE (Layer 1)
    QumaW4         ple_key{}, ple_value{};
    const float * ple_norm_key = nullptr;
    const float * ple_norm_query = nullptr;
    const float * ple_norm_conv = nullptr;
    const float * ple_conv1d = nullptr;

    // MoE + Shared Expert
    const half  * router = nullptr;
    QumaW4         shexp_gu{}, shexp_dn{};
    const float * shexp_gate = nullptr;
    const uint8_t * moe_gu = nullptr;
    const uint8_t * moe_dn = nullptr;
};

struct QumaEngine {
    QumaHeader hdr{};
    FILE * fp_model = nullptr; // fallback reader for CPU tok_embd
    QumaReadMapping embd_mapping;
    const uint16_t * tok_embd_mmap = nullptr; // zero-commit read-only mmap of CPU tok_embd!
    uint64_t tok_embd_file_off = 0;
    QumaPleReader ple_reader;

    void * d_weights = nullptr; // Single 9.62 GiB static GPU arena!
    void * d_state   = nullptr; // Single static KV + GDN SSM + Conv state arena!
    void * d_scratch = nullptr; // Single static activation arena!
    hipStream_t stream = nullptr;

    // Global weights
    const float * head_hc_norm = nullptr;
    QumaW4         head_hc_down{}, head_hc_up{};
    QumaW4         lm_head{};
    bool           lm_head_is_lm4 = false;
    bool           moe_dn_is_vq4d_s10 = false;
    QumaLayerWeights layers[40];

    // Constant GPU helpers
    uint32_t * d_lut125 = nullptr;
    float    * d_signs_in = nullptr;
    float    * d_signs_mid = nullptr;

    // Runtime state (max_ctx tokens, 30 GDN layers, 10 Full-Attn layers)
    int max_ctx = 4096;
    int max_n   = 64;
    int kv_len  = 0;
    int32_t last_tok[2] = { -1, -1 }; // [t-2, t-1] for PLE!

    float * d_gdn_ssm[30]  = {}; // [32, 128, 128] FP32 each (2 MiB x 30 = 60 MiB)
    float * d_gdn_conv[30] = {}; // [3, 8192] FP32 each (96 KiB x 30 = 2.88 MiB)
    float * d_ple_conv     = nullptr; // [9, 8192] FP32 (288 KiB)
    half  * d_kv_k[10]     = {}; // [max_ctx, 2, 256] FP16 each
    half  * d_kv_v[10]     = {}; // [max_ctx, 2, 256] FP16 each
    int gdn_idx[40] = {};
    int attn_idx[40] = {};

    // Static activation scratch buffers (for N <= max_n)
    float    * d_embd = nullptr;      // [N, 2048]
    float    * d_ple_emb = nullptr;   // [N, 2048]
    float    * d_ple_key = nullptr;   // [N, 8192]
    float    * d_ple_val = nullptr;   // [N, 2048]
    float    * d_ple_gated = nullptr; // [N, 8192]
    float    * d_ple_cin = nullptr;   // [N, 8192]
    float    * d_res_hc = nullptr;    // [N, 8192]
    float    * d_xn = nullptr;        // [N, 8192]
    float    * d_hc_lo = nullptr;     // [N, 256]
    float    * d_splitk_buf = nullptr;// [16, N, 1024] (1 MiB in L2 for Split-K HC & SharedExp!)
    float    * d_hc_gate = nullptr;   // [N, 8192]
    float    * d_hc_inj = nullptr;    // [N, 4]
    float    * d_hc_inj_part = nullptr; // [N, 16] partial stream sums from fused hc_norm_split4!
    float    * d_mixed = nullptr;     // [N, 2048]
    float    * d_qkvz = nullptr;      // [N, 12288]
    float    * d_ba = nullptr;        // [N, 64]
    float    * d_conv_out = nullptr;  // [N, 8192]
    float    * d_attn_tmp = nullptr;  // [N, 4096]
    float    * d_attn_o = nullptr;    // [N, 4096]
    float    * d_block_out = nullptr; // [N, 2048]
    float    * d_router_l = nullptr;  // [N, 256]
    float    * d_shexp_gu = nullptr;  // [N, 1024]
    float    * d_shexp_m  = nullptr;  // [N, 512]
    float    * d_shexp_o  = nullptr;  // [N, 2048]
    uint4    * d_xlo4 = nullptr;      // [N, 256] uint4 (G32: covers K up to 8192!)
    uint4    * d_xhi4 = nullptr;      // [N, 256] uint4
    float2   * d_xds  = nullptr;      // [N, 256] float2
    int32_t  * d_xq8  = nullptr;      // [N, 512]
    float    * d_xsc  = nullptr;      // [N, 8]
    float    * d_hmid = nullptr;      // [N*8, 512]
    int32_t  * d_hq8p = nullptr;      // [N*8, 140]
    float    * d_hsc  = nullptr;      // [N*8, 2]
    int32_t  * d_n_uniq = nullptr;    // [1]
    int32_t  * d_ue = nullptr, * d_uo = nullptr, * d_uc = nullptr, * d_pt = nullptr, * d_tpid = nullptr;
    float    * d_pw = nullptr;
    float    * d_moe_pairs = nullptr; // [N*8, 2048] deterministic L2-resident pair buffer (1 MiB)
    float      moe_gu_scale = 1.0f;
    float      moe_dn_scale = 1.0f;
    int32_t  * d_pos = nullptr;       // [N]
    int32_t  * d_kv_len = nullptr;    // [kv_len, pending GDN updates]
    uint64_t * d_tmask = nullptr;     // [N]
    int32_t  * d_parent = nullptr;    // [N] tree parent indices for verify!
    int32_t  * d_dfs_ops = nullptr;   // [32] DFS bytecode for zero-DRAM tree GDN!
    int32_t  * d_dfs_n_ops = nullptr; // [1]
    int32_t  * d_path = nullptr;      // [16] accepted path indices for commit!
    float    * d_tap_feats = nullptr; // [max_n, 5*2048] DFlash2 target layer taps!
    float    * d_gdn_qkv_save_all  = nullptr; // [30, 8, 8192] contiguous!
    float    * d_gdn_conv_save_all = nullptr; // [30, 8, 8192] contiguous!
    float    * d_gdn_ba_save_all   = nullptr; // [30, 8, 64]   contiguous!
    float    * d_gdn_ab_all30      = nullptr; // [30, 64] contiguous (gdn_a + dt_bias) for 1-launch commit!
    float    * d_gdn_qkv_save[30]  = {};
    float    * d_gdn_conv_save[30] = {};
    float    * d_gdn_ba_save[30]   = {};
    float    * d_logits = nullptr;    // [N, 248320]
    int32_t  * d_top1 = nullptr;      // [N]
    float    * d_top1_v = nullptr;    // [N]
    static constexpr int PEN_CHUNK_CAP = 16384;
    float    * d_top128_val      = nullptr;
    int32_t  * d_top128_id       = nullptr;
    float    * d_raw_tree_logits = nullptr;
    int32_t  * d_tree_toks       = nullptr;
    int32_t  * d_pen_ids         = nullptr;
    int32_t  * d_pen_cnts        = nullptr;

    QumaGfx11Plan plan;
    int  wgp_count = 0;
    bool use_graph = true;
    bool tap_enabled = false;
    hipGraphExec_t graph_exec[17] = {};      // cached static hipGraph per N (1..16) for normal sequential forward!
    hipGraphExec_t prefill64_graph_exec = nullptr; // cached static hipGraph for N=64 causal prefill (logits=false)!
    hipGraphExec_t tree_graph_exec[17] = {}; // cached static hipGraph per N (1..8) for Chain/Tree verify (stack<=1)!
    hipGraphExec_t tree_graph_exec_s2[9] = {}; // rare N>=7 trees with max_stack_used>=2!

    // Pinned host staging buffers (< 450 KiB total -> true async DMA H2D/D2H!)
    float    * h_embd_pin       = nullptr;
    float    * h_ple_pin        = nullptr;
    int32_t  * h_pos_pin        = nullptr;
    int32_t  * h_kv_pin         = nullptr;
    int32_t  * h_top1_pin       = nullptr;
    uint64_t * h_tmask_pin      = nullptr;
    int32_t  * h_par_pin        = nullptr;
    int32_t  * h_dfs_pin        = nullptr;
    int32_t  * h_path_pin       = nullptr;
    float    * h_top128_val_pin = nullptr;
    int32_t  * h_top128_id_pin  = nullptr;
    float    * h_raw_tree_pin   = nullptr;
    int32_t  * h_tree_toks_pin  = nullptr;
    int32_t  * h_pen_ids_pin    = nullptr;
    int32_t  * h_pen_cnts_pin   = nullptr;

    bool init(const char * quma_path, const char * ple_gguf_path, int ctx = 4096, int n_max = 64) {
        max_ctx = ctx; max_n = n_max;
        quma_check(hipStreamCreate(&stream), "stream");

        fp_model = std::fopen(quma_path, "rb");
        if (!fp_model) { std::fprintf(stderr, "[Quma] Cannot open %s\n", quma_path); return false; }
        if (std::fread(&hdr, sizeof(QumaHeader), 1, fp_model) != 1 || hdr.magic != QUMA_MAGIC) {
            std::fprintf(stderr, "[Quma] Invalid .quma header!\n"); return false;
        }
        if (hdr.moe_mode != QUMA_MOE_MIXED_4A_BASE5 && hdr.moe_mode != QUMA_MOE_MIXED_4A_VQ4DS10) {
            std::fprintf(stderr, "[Quma] Unsupported moe_mode=%u (expected 0=Base5 or 2=VQ4D-S10)\n", hdr.moe_mode);
            return false;
        }
        moe_dn_is_vq4d_s10 = (hdr.moe_mode == QUMA_MOE_MIXED_4A_VQ4DS10);
        std::vector<QumaTensorDesc> descs(hdr.n_tensors);
        quma_file_seek(fp_model, (int64_t) hdr.dir_off, SEEK_SET);
        if (std::fread(descs.data(), sizeof(QumaTensorDesc), hdr.n_tensors, fp_model) != hdr.n_tensors) {
            std::fprintf(stderr, "[Quma] Failed to read directory!\n"); return false;
        }

        int wgp = 0; hipDeviceGetAttribute(&wgp, hipDeviceAttributeMultiprocessorCount, 0);
        wgp_count = wgp;
        hipDeviceProp_t prop{}; hipGetDeviceProperties(&prop, 0);
        plan = QumaGfx11Plan::for_device(prop.gcnArchName, wgp);
        size_t free_b = 0, tot_b = 0; hipMemGetInfo(&free_b, &tot_b);
        std::printf("[Quma] Device: %s (%s, %d WGPs = %d CUs) | VRAM Free: %.2f / %.2f GiB\n",
                    prop.name, prop.gcnArchName, wgp, wgp * 2, free_b / 1073741824.0, tot_b / 1073741824.0);
        std::printf("[Quma] Loading %s (GPU Arena = %.3f GiB, %u tensors)...\n",
                    quma_path, hdr.gpu_arena_bytes / 1073741824.0, hdr.n_tensors);

        auto t0 = std::chrono::steady_clock::now();
        quma_check(hipMalloc(&d_weights, hdr.gpu_arena_bytes), "hipMalloc d_weights");
        quma_file_seek(fp_model, (int64_t) hdr.gpu_arena_off, SEEK_SET);
        constexpr size_t CHUNK = 64ULL * 1024 * 1024;
        std::vector<uint8_t> buf(CHUNK);
        size_t rem = hdr.gpu_arena_bytes, off = 0;
        while (rem > 0) {
            size_t rd = rem < CHUNK ? rem : CHUNK;
            if (std::fread(buf.data(), 1, rd, fp_model) != rd) {
                std::fprintf(stderr, "[Quma] Short read at %zu\n", off); return false;
            }
            quma_check(hipMemcpy((uint8_t *) d_weights + off, buf.data(), rd, hipMemcpyHostToDevice), "stream arena");
            off += rd; rem -= rd;
        }
        double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[Quma] Loaded %.3f GiB GPU arena in %.2f s (%.2f GB/s)\n",
                    hdr.gpu_arena_bytes / 1073741824.0, load_s, (hdr.gpu_arena_bytes / 1e9) / load_s);

        // Bind tensor pointers
        std::unordered_map<std::string, QumaTensorDesc> dmap;
        for (const auto & d : descs) dmap[std::string(d.name)] = d;
        auto get_ptr = [&](const std::string & nm) -> const void * {
            auto it = dmap.find(nm);
            if (it == dmap.end()) { std::fprintf(stderr, "[Quma] Missing tensor: %s\n", nm.c_str()); std::exit(1); }
            return (const uint8_t *) d_weights + it->second.offset;
        };
        auto get_w4 = [&](const std::string & nm) -> QumaW4 {
            auto it = dmap.find(nm);
            if (it == dmap.end()) { std::fprintf(stderr, "[Quma] Missing tensor: %s\n", nm.c_str()); std::exit(1); }
            return { (const uint8_t *) d_weights + it->second.offset, it->second.scales_off };
        };

        tok_embd_file_off = hdr.cpu_arena_off + dmap.at("tok_embd").offset;
        // Map ONLY the read-only CPU tok_embd slice (~0.947 GiB, zero commit charge!)
        const uint64_t tok_embd_bytes = (uint64_t) hdr.vocab_size * 2048ULL * 2ULL;
        tok_embd_mmap = reinterpret_cast<const uint16_t *>(
            embd_mapping.map(fp_model, tok_embd_file_off, tok_embd_bytes));
        if (tok_embd_mmap) {
            std::printf("[Quma] Mapped CPU tok_embd view (%.3f GiB read-only, 0 commit)\n",
                        tok_embd_bytes / 1073741824.0);
        }
        head_hc_norm = (const float *) get_ptr("head.hc_norm");
        head_hc_down = get_w4("head.hc_down");
        head_hc_up   = get_w4("head.hc_up");
        lm_head      = get_w4("lm_head");
        lm_head_is_lm4 = (dmap.at("lm_head").dtype == QUMA_LM4_G32_SOA);
        std::printf("[Quma] Weight format: MoE_DN=%s, LM_HEAD=%s\n",
                    moe_dn_is_vq4d_s10 ? "VQ4D-S10(4+1)" : "Base-5(LUT125)",
                    lm_head_is_lm4 ? "LM4_i8" : "W4A8_G32");

        int g_cnt = 0, a_cnt = 0;
        for (int L = 0; L < 40; ++L) {
            auto & lw = layers[L];
            std::string p = "L" + std::to_string(L) + ".";
            lw.is_full_attn = ((L + 1) % 4 == 0);
            lw.has_ple      = (L == (int) hdr.ple_layer);
            lw.hc_attn_norm   = (const float *) get_ptr(p + "hc_attn_norm");
            lw.hc_attn_down   = get_w4(p + "hc_attn_down");
            lw.hc_attn_up     = get_w4(p + "hc_attn_up");
            lw.hc_attn_inject = (const half  *) get_ptr(p + "hc_attn_inject");
            lw.hc_ffn_norm    = (const float *) get_ptr(p + "hc_ffn_norm");
            lw.hc_ffn_down    = get_w4(p + "hc_ffn_down");
            lw.hc_ffn_up      = get_w4(p + "hc_ffn_up");
            lw.hc_ffn_inject  = (const half  *) get_ptr(p + "hc_ffn_inject");
            if (!lw.is_full_attn) {
                gdn_idx[L] = g_cnt++; attn_idx[L] = -1;
                lw.gdn_qkvz    = get_w4(p + "gdn_qkvz");
                lw.gdn_ba      = (const half  *) get_ptr(p + "gdn_ba");
                lw.gdn_conv1d  = (const float *) get_ptr(p + "gdn_conv1d");
                lw.gdn_a       = (const float *) get_ptr(p + "gdn_a");
                lw.gdn_dt_bias = (const float *) get_ptr(p + "gdn_dt_bias");
                lw.gdn_norm    = (const float *) get_ptr(p + "gdn_norm");
                lw.gdn_out     = get_w4(p + "gdn_out");
            } else {
                attn_idx[L] = a_cnt++; gdn_idx[L] = -1;
                lw.attn_qkv    = get_w4(p + "attn_qkv");
                lw.attn_q_norm = (const float *) get_ptr(p + "attn_q_norm");
                lw.attn_k_norm = (const float *) get_ptr(p + "attn_k_norm");
                lw.attn_o      = get_w4(p + "attn_o");
                lw.idx_qk      = get_w4(p + "idx_qk");
                lw.idx_q_norm  = (const float *) get_ptr(p + "idx_q_norm");
                lw.idx_k_norm  = (const float *) get_ptr(p + "idx_k_norm");
            }
            if (lw.has_ple) {
                lw.ple_key        = get_w4("L1.ple_key");
                lw.ple_value      = get_w4("L1.ple_value");
                lw.ple_norm_key   = (const float *) get_ptr("L1.ple_norm_key");
                lw.ple_norm_query = (const float *) get_ptr("L1.ple_norm_query");
                lw.ple_norm_conv  = (const float *) get_ptr("L1.ple_norm_conv");
                lw.ple_conv1d     = (const float *) get_ptr("L1.ple_conv1d");
            }
            lw.router     = (const half    *) get_ptr(p + "router");
            lw.shexp_gu   = get_w4(p + "shexp_gu");
            lw.shexp_dn   = get_w4(p + "shexp_dn");
            lw.shexp_gate = (const float   *) get_ptr(p + "shexp_gate");
            lw.moe_gu     = (const uint8_t *) get_ptr(p + "moe_gu");
            lw.moe_dn     = (const uint8_t *) get_ptr(p + "moe_dn");
        }

        // Open lazy PLE GGUF reader
        if (ple_gguf_path && ple_gguf_path[0]) {
            std::string error;
            if (ple_reader.open(ple_gguf_path, hdr, error) != QUMA_OK) {
                std::fprintf(stderr, "[Quma] %s\n", error.c_str());
                return false;
            }
            std::printf("[Quma] Lazy PLE %s reader opened (%llu rows)\n",
                        ple_reader.format_name(), (unsigned long long) ple_reader.n_rows);
        }

        // Allocate static state arena (30L GDN SSM + Conv + PLE Conv + 10L FP16 KV cache)
        const size_t ssm_b  = 30ULL * 32 * 128 * 128 * 4;     // 60 MiB
        const size_t conv_b = 30ULL * 3 * 8192 * 4;           // 2.81 MiB
        const size_t pconv_b= 9ULL * 8192 * 4;                // 0.28 MiB
        const size_t kv_one = (size_t) max_ctx * 2 * 256 * 2; // 1 KiB/tok per K/V per Full-Attn layer
        const size_t kv_b   = 10ULL * 2 * kv_one;             // 20 KiB/tok across 10 Full-Attn layers
        const size_t state_total = ssm_b + conv_b + pconv_b + kv_b + 65536;
        hipError_t e_st = hipMalloc(&d_state, state_total);
        if (e_st != hipSuccess) {
            size_t fb = 0, tb = 0; (void) hipMemGetInfo(&fb, &tb);
            std::fprintf(stderr,
                "[Quma] Out of GPU memory allocating KV state for ctx_len=%d (KV=%.1f MiB, State=%.1f MiB, "
                "VRAM Free=%.2f / %.2f GiB): %s\n",
                max_ctx, kv_b / 1048576.0, state_total / 1048576.0,
                fb / 1073741824.0, tb / 1073741824.0, hipGetErrorString(e_st));
            return false;
        }
        quma_check(hipMemset(d_state, 0, state_total), "zero d_state");
        uint8_t * stp = (uint8_t *) d_state;
        auto st_alloc = [&](size_t bytes) -> void * {
            void * p = stp; stp += (bytes + 255) & ~(size_t) 255; return p;
        };
        for (int i = 0; i < 30; ++i) d_gdn_ssm[i]  = (float *) st_alloc(32ULL * 128 * 128 * 4);
        for (int i = 0; i < 30; ++i) d_gdn_conv[i] = (float *) st_alloc(3ULL * 8192 * 4);
        d_ple_conv = (float *) st_alloc(9ULL * 8192 * 4);
        for (int i = 0; i < 10; ++i) d_kv_k[i] = (half *) st_alloc(kv_one);
        for (int i = 0; i < 10; ++i) d_kv_v[i] = (half *) st_alloc(kv_one);

        // Allocate static activation scratch arena (46 MiB supporting up to N=64 prefill with clean aliasing!)
        const size_t scratch_total = 46ULL * 1024 * 1024;
        quma_check(hipMalloc(&d_scratch, scratch_total), "hipMalloc d_scratch");
        uint8_t * scp = (uint8_t *) d_scratch;
        auto sc_alloc = [&](size_t bytes) -> void * {
            void * p = scp; scp += (bytes + 255) & ~(size_t) 255;
            if ((size_t)(scp - (uint8_t *) d_scratch) > scratch_total) {
                std::fprintf(stderr, "[Quma] Scratch arena overflow!\n"); std::exit(1);
            }
            return p;
        };
        d_lut125    = (uint32_t *) sc_alloc(128 * 4);
        d_signs_in  = (float *) sc_alloc(2048 * 4);
        d_signs_mid = (float *) sc_alloc(512 * 4);
        d_embd      = (float *) sc_alloc((size_t) max_n * 2048 * 4);
        d_ple_emb   = (float *) sc_alloc((size_t) max_n * 2048 * 4);
        d_ple_cin   = (float *) sc_alloc((size_t) max_n * 8192 * 4);
        d_res_hc    = (float *) sc_alloc((size_t) max_n * 8192 * 4);
        d_xn        = (float *) sc_alloc((size_t) max_n * 8192 * 4);
        d_splitk_buf= (float *) sc_alloc(16ULL * 16 * 1024 * 4);
        d_hc_inj    = (float *) sc_alloc((size_t) max_n * 4 * 4);
        d_hc_inj_part = (float *) sc_alloc((size_t) max_n * 16 * 4);
        d_mixed     = (float *) sc_alloc((size_t) max_n * 2048 * 4);
        d_qkvz      = (float *) sc_alloc((size_t) max_n * 12288 * 4);
        d_ba        = (float *) sc_alloc((size_t) max_n * 64 * 4);
        d_conv_out  = (float *) sc_alloc((size_t) max_n * 8192 * 4);
        d_attn_tmp  = (float *) sc_alloc((size_t) max_n * 4096 * 4);
        d_attn_o    = (float *) sc_alloc((size_t) max_n * 4096 * 4);
        d_block_out = (float *) sc_alloc((size_t) max_n * 2048 * 4);
        d_router_l  = (float *) sc_alloc((size_t) max_n * 256 * 4);
        d_shexp_o   = (float *) sc_alloc((size_t) max_n * 2048 * 4);
        d_xlo4      = (uint4  *) sc_alloc((size_t) max_n * 256 * 16);
        d_xhi4      = (uint4  *) sc_alloc((size_t) max_n * 256 * 16);
        d_xds       = (float2 *) sc_alloc((size_t) max_n * 256 * 8);
        d_xq8       = (int32_t *) sc_alloc((size_t) max_n * 512 * 4);
        d_xsc       = (float   *) sc_alloc((size_t) max_n * 8 * 4);
        d_hmid      = (float   *) sc_alloc((size_t) max_n * 8 * 512 * 4);
        d_hq8p      = (int32_t *) sc_alloc((size_t) max_n * 8 * 140 * 4);
        d_hsc       = (float   *) sc_alloc((size_t) max_n * 8 * 2 * 4);
        d_n_uniq    = (int32_t *) sc_alloc(16);
        d_ue        = (int32_t *) sc_alloc((size_t) max_n * 8 * 4);
        d_uo        = (int32_t *) sc_alloc((size_t) max_n * 8 * 4);
        d_uc        = (int32_t *) sc_alloc((size_t) max_n * 8 * 4);
        d_pt        = (int32_t *) sc_alloc((size_t) max_n * 8 * 4);
        d_tpid      = (int32_t *) sc_alloc((size_t) max_n * 8 * 4);
        d_pw        = (float   *) sc_alloc((size_t) max_n * 8 * 4);
        d_pos       = (int32_t *) sc_alloc((size_t) max_n * 4);
        d_kv_len    = (int32_t *) sc_alloc(16);
        d_tmask     = (uint64_t *) sc_alloc((size_t) max_n * 8);
        d_parent    = (int32_t *) sc_alloc((size_t) max_n * 4);
        d_dfs_ops   = (int32_t *) sc_alloc(32 * 4);
        d_dfs_n_ops = (int32_t *) sc_alloc(16);
        d_path      = (int32_t *) sc_alloc(16 * 4);
        d_tap_feats         = (float *) sc_alloc((size_t) max_n * 10240 * 4);
        d_gdn_qkv_save_all  = (float *) sc_alloc(30ULL * 8 * 8192 * 4);
        d_gdn_conv_save_all = (float *) sc_alloc(30ULL * 8 * 8192 * 4);
        d_gdn_ba_save_all   = (float *) sc_alloc(30ULL * 8 * 64 * 4);
        for (int gi = 0; gi < 30; ++gi) {
            d_gdn_qkv_save[gi]  = d_gdn_qkv_save_all  + (size_t) gi * (8ULL * 8192);
            d_gdn_conv_save[gi] = d_gdn_conv_save_all + (size_t) gi * (8ULL * 8192);
            d_gdn_ba_save[gi]   = d_gdn_ba_save_all   + (size_t) gi * (8ULL * 64);
        }
        d_logits          = (float   *) sc_alloc(8ULL * 248320 * 4); // N <= 8 in verify/decode; prefill N > 8 only evaluates last token!
        d_top1            = (int32_t *) sc_alloc((size_t) max_n * 4);
        d_top1_v          = (float   *) sc_alloc((size_t) max_n * 4);
        d_top128_val      = (float   *) sc_alloc(8ULL * 128 * 4);
        d_top128_id       = (int32_t *) sc_alloc(8ULL * 128 * 4);
        d_raw_tree_logits = (float   *) sc_alloc(8ULL * 8 * 4);
        d_tree_toks       = (int32_t *) sc_alloc(16ULL * 4);
        d_pen_ids         = (int32_t *) sc_alloc((size_t) PEN_CHUNK_CAP * 4);
        d_pen_cnts        = (int32_t *) sc_alloc((size_t) PEN_CHUNK_CAP * 4);
        d_ple_key   = d_qkvz;
        d_ple_val   = d_block_out;
        d_ple_gated = d_conv_out;
        d_moe_pairs = d_logits;

        // Initialize LUT125 and deterministic Rademacher signs
        constexpr int8_t ZC5[5] = { -121, -52, 0, 52, 121 };
        uint32_t h_lut[128] = {};
        for (int i = 0; i < 125; ++i) {
            h_lut[i] = ((uint32_t)(uint8_t) ZC5[i % 5]) |
                       ((uint32_t)(uint8_t) ZC5[(i / 5) % 5] << 8) |
                       ((uint32_t)(uint8_t) ZC5[i / 25] << 16);
        }
        std::vector<float> s_in(2048), s_mid(512);
        make_rademacher_host(s_in.data(),  2048, hdr.fwht_seed_in);
        make_rademacher_host(s_mid.data(), 512,  hdr.fwht_seed_mid);
        quma_check(hipMemcpy(d_lut125, h_lut, sizeof(h_lut), hipMemcpyHostToDevice), "lut");
        quma_check(hipMemcpy(d_signs_in, s_in.data(), 2048 * 4, hipMemcpyHostToDevice), "sin");
        quma_check(hipMemcpy(d_signs_mid, s_mid.data(), 512 * 4, hipMemcpyHostToDevice), "smid");

        quma_check(hipHostMalloc(&h_embd_pin,  (size_t) max_n * 2048 * 4, hipHostMallocDefault), "pin embd");
        quma_check(hipHostMalloc(&h_ple_pin,   (size_t) max_n * 2048 * 4, hipHostMallocDefault), "pin ple");
        quma_check(hipHostMalloc(&h_pos_pin,   (size_t) max_n * 4,        hipHostMallocDefault), "pin pos");
        quma_check(hipHostMalloc(&h_kv_pin,    16,                        hipHostMallocDefault), "pin kv");
        quma_check(hipHostMalloc(&h_top1_pin,  (size_t) max_n * 4,        hipHostMallocDefault), "pin top1");
        quma_check(hipHostMalloc(&h_tmask_pin, (size_t) max_n * 8,        hipHostMallocDefault), "pin tmask");
        quma_check(hipHostMalloc(&h_par_pin,   (size_t) max_n * 4,        hipHostMallocDefault), "pin par");
        quma_check(hipHostMalloc(&h_dfs_pin,        36 * 4,                     hipHostMallocDefault), "pin dfs");
        quma_check(hipHostMalloc(&h_path_pin,       16 * 4,                     hipHostMallocDefault), "pin path");
        quma_check(hipHostMalloc(&h_top128_val_pin, 8ULL * 128 * 4,             hipHostMallocDefault), "pin top128 val");
        quma_check(hipHostMalloc(&h_top128_id_pin,  8ULL * 128 * 4,             hipHostMallocDefault), "pin top128 id");
        quma_check(hipHostMalloc(&h_raw_tree_pin,   8ULL * 8 * 4,               hipHostMallocDefault), "pin raw tree");
        quma_check(hipHostMalloc(&h_tree_toks_pin,  16ULL * 4,                  hipHostMallocDefault), "pin tree toks");
        quma_check(hipHostMalloc(&h_pen_ids_pin,    (size_t) PEN_CHUNK_CAP * 4, hipHostMallocDefault), "pin pen ids");
        quma_check(hipHostMalloc(&h_pen_cnts_pin,   (size_t) PEN_CHUNK_CAP * 4, hipHostMallocDefault), "pin pen cnts");

        hipMemGetInfo(&free_b, &tot_b);
        std::printf("[Quma] Engine Ready! Remaining VRAM Free: %.2f GiB (State=%.1f MiB, Scratch=%.1f MiB)\n",
                    free_b / 1073741824.0, state_total / 1048576.0, scratch_total / 1048576.0);
        return true;
    }

    void reset_state() {
        const size_t ssm_b  = 30ULL * 32 * 128 * 128 * 4;
        const size_t conv_b = 30ULL * 3 * 8192 * 4;
        const size_t pconv_b= 9ULL * 8192 * 4;
        quma_check(hipMemsetAsync(d_state, 0, ssm_b + conv_b + pconv_b + 4096, stream), "reset");
        kv_len = 0;
        last_tok[0] = -1; last_tok[1] = -1;
    }

    inline void read_tok_embd_row(int32_t tok, float * dst_2048) {
        if (tok_embd_mmap) {
            const uint16_t * row_f16 = tok_embd_mmap + (size_t) tok * 2048ULL;
            quma_unpack_f16_to_f32(row_f16, dst_2048, 2048);
        } else {
            uint16_t row_f16[2048];
            quma_file_seek(fp_model, (int64_t)(tok_embd_file_off + (uint64_t) tok * 2048ULL * 2ULL), SEEK_SET);
            std::fread(row_f16, 2, 2048, fp_model);
            quma_unpack_f16_to_f32(row_f16, dst_2048, 2048);
        }
    }

    inline void prefetch_tok_embd_rows(const int32_t * tokens, int N) const {
        if (!tok_embd_mmap || !tokens || N <= 0) return;
        QumaVMemRange vmem[64];
        size_t nv = 0;
        const int n = (N < 64) ? N : 64;
        for (int t = 0; t < n; ++t) {
            const int32_t tok = tokens[t];
            if (tok >= 0 && (uint32_t) tok < hdr.vocab_size) {
                vmem[nv].addr = const_cast<uint16_t *>(tok_embd_mmap + (size_t) tok * 2048ULL);
                vmem[nv].len  = 2048ULL * sizeof(uint16_t);
                ++nv;
            }
        }
        quma_prefetch_vmem(vmem, nv);
    }

    // Speculative Tree/Chain Verify (runs ONE 40L hipGraph without mutating PLE/GDN state!)
    void verify_tree(const QumaDraftTree & tree, int32_t * out_top1, double * out_io_ms = nullptr, double * out_gpu_ms = nullptr) {
        const int N = tree.N;
        auto tio0 = std::chrono::steady_clock::now();
        prefetch_tok_embd_rows(tree.tokens, N);
        if (!ple_reader.read_batch_ple(hdr, tree.tokens, N, last_tok[0], last_tok[1], h_ple_pin, tree.parent)) {
            std::fprintf(stderr, "[Quma] PLE: row read failed\n"); std::exit(1);
        }
        for (int t = 0; t < N; ++t) {
            h_pos_pin[t]   = kv_len + tree.depth[t];
            h_par_pin[t]   = tree.parent[t];
            h_tmask_pin[t] = tree.mask[t];
            read_tok_embd_row(tree.tokens[t], h_embd_pin + (size_t) t * 2048);
        }
        if (out_io_ms) *out_io_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tio0).count();

        auto tg0 = std::chrono::steady_clock::now();
        h_kv_pin[0] = kv_len;
        std::memcpy(h_dfs_pin, tree.dfs_ops, (size_t) tree.dfs_n_ops * 4);
        h_dfs_pin[32] = tree.dfs_n_ops;

        quma_check(hipMemcpyAsync(d_embd,      h_embd_pin,  (size_t) N * 2048 * 4, hipMemcpyHostToDevice, stream), "embd");
        quma_check(hipMemcpyAsync(d_ple_emb,   h_ple_pin,   (size_t) N * 2048 * 4, hipMemcpyHostToDevice, stream), "ple");
        quma_check(hipMemcpyAsync(d_pos,       h_pos_pin,   (size_t) N * 4,        hipMemcpyHostToDevice, stream), "pos");
        quma_check(hipMemcpyAsync(d_parent,    h_par_pin,   (size_t) N * 4,        hipMemcpyHostToDevice, stream), "par");
        quma_check(hipMemcpyAsync(d_tmask,     h_tmask_pin, (size_t) N * 8,        hipMemcpyHostToDevice, stream), "tmask");
        quma_check(hipMemcpyAsync(d_dfs_ops,   h_dfs_pin,   (size_t) tree.dfs_n_ops * 4, hipMemcpyHostToDevice, stream), "dfs");
        quma_check(hipMemcpyAsync(d_dfs_n_ops, h_dfs_pin + 32, 4,                  hipMemcpyHostToDevice, stream), "dfsn");
        quma_check(hipMemcpyAsync(d_kv_len,    h_kv_pin,    4,                     hipMemcpyHostToDevice, stream), "kvlen");

        const bool two_slot = (tree.max_stack_used >= 2);
        const bool need_full_logits = (out_top1 == nullptr);
        const bool split_tree_graph = use_graph && plan.rdna2_610m && N >= 1 && N <= 8;
        if (use_graph && N >= 1 && N <= 8) {
            hipGraphExec_t & tg = two_slot ? tree_graph_exec_s2[N] : tree_graph_exec[N];
            if (tg == nullptr) {
                hipGraph_t g = nullptr;
                quma_check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal), "begin cap tree");
                if (split_tree_graph) quma_gfx11::enqueue_40L_layers(*this, N, true, two_slot ? 2 : 1);
                else                  quma_gfx11::enqueue_40L_body(*this, N, true, true, two_slot ? 2 : 1);
                quma_check(hipStreamEndCapture(stream, &g), "end cap tree");
                quma_check(hipGraphInstantiate(&tg, g, nullptr, nullptr, 0), "inst tree graph");
                (void) hipGraphDestroy(g);
            }
            quma_check(hipGraphLaunch(tg, stream), "launch tree graph");
            if (split_tree_graph) {
                quma_gfx11::enqueue_head_logits(*this, N, true, need_full_logits, !need_full_logits);
            }
        } else {
            quma_gfx11::enqueue_40L_body(*this, N, true, true, two_slot ? 2 : 1, need_full_logits, !need_full_logits);
        }

        if (out_top1) {
            quma_check(hipMemcpyAsync(h_top1_pin, d_top1, (size_t) N * 4, hipMemcpyDeviceToHost, stream), "top1");
            quma_check(hipStreamSynchronize(stream), "verify sync");
            std::memcpy(out_top1, h_top1_pin, (size_t) N * 4);
        }
        if (out_gpu_ms) *out_gpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
    }

    void apply_penalties_gpu(int N, size_t logits_row_off, const int32_t * tree_toks,
                             const QumaGenCounts & gen_counts, const QumaSamplingConfig & cfg) {
        if (!cfg.has_penalty()) return;
        float * d_base = d_logits + logits_row_off * hdr.vocab_size;
        if (N > 1 && tree_toks != nullptr) {
            std::memcpy(h_tree_toks_pin, tree_toks, (size_t) N * 4);
            quma_check(hipMemcpyAsync(d_tree_toks, h_tree_toks_pin, (size_t) N * 4, hipMemcpyHostToDevice, stream), "pen tree_toks H2D");
            k_quma_save_raw_tree_logits<<<1, 64, 0, stream>>>(d_base, d_tree_toks, d_raw_tree_logits, N, (int) hdr.vocab_size);
        }
        const size_t total_pen = gen_counts.active.size();
        for (size_t off = 0; off < total_pen; off += (size_t) PEN_CHUNK_CAP) {
            if (off > 0) quma_check(hipStreamSynchronize(stream), "pen chunk sync");
            const int chunk = (int) std::min<size_t>((size_t) PEN_CHUNK_CAP, total_pen - off);
            for (int i = 0; i < chunk; ++i) {
                const int32_t id = gen_counts.active[off + (size_t) i];
                h_pen_ids_pin[i]  = id;
                h_pen_cnts_pin[i] = gen_counts.counts[id];
            }
            quma_check(hipMemcpyAsync(d_pen_ids,  h_pen_ids_pin,  (size_t) chunk * 4, hipMemcpyHostToDevice, stream), "pen ids H2D");
            quma_check(hipMemcpyAsync(d_pen_cnts, h_pen_cnts_pin, (size_t) chunk * 4, hipMemcpyHostToDevice, stream), "pen cnts H2D");
            k_quma_apply_penalties<<<dim3((chunk + 255) / 256, N), 256, 0, stream>>>(
                d_base, d_pen_ids, d_pen_cnts, chunk, (int) hdr.vocab_size,
                cfg.presence_penalty, cfg.frequency_penalty, cfg.repetition_penalty);
        }
    }

    int32_t sample_single_from_d_logits(
            size_t logits_row_off, const QumaGenCounts & gen_counts, const QumaSamplingConfig & cfg,
            QumaSplitMix64 & rng, std::vector<float> & h_logits,
            std::vector<std::pair<float, int32_t>> & cands) {
        apply_penalties_gpu(1, logits_row_off, nullptr, gen_counts, cfg);
        float * d_row = d_logits + logits_row_off * hdr.vocab_size;
        const int32_t V = (int32_t) hdr.vocab_size;
        if (cfg.use_top128()) {
            quma_launch_top128(stream, d_row, V, 1, d_splitk_buf, d_top128_val, d_top128_id);
            quma_check(hipMemcpyAsync(h_top128_val_pin, d_top128_val, 128 * 4, hipMemcpyDeviceToHost, stream), "top128 val D2H");
            quma_check(hipMemcpyAsync(h_top128_id_pin,  d_top128_id,  128 * 4, hipMemcpyDeviceToHost, stream), "top128 id D2H");
            quma_check(hipStreamSynchronize(stream), "top128 sync");
            return quma_sample_top128_node(
                h_top128_val_pin, h_top128_id_pin, V, nullptr, nullptr, nullptr, 0,
                gen_counts, cfg, rng, cands);
        } else {
            if ((int32_t) h_logits.size() != V) h_logits.resize((size_t) V);
            quma_check(hipMemcpyAsync(h_logits.data(), d_row, (size_t) V * 4, hipMemcpyDeviceToHost, stream), "full logits D2H");
            quma_check(hipStreamSynchronize(stream), "full logits sync");
            return quma_sample_full_logits_node(
                h_logits.data(), V, nullptr, nullptr, nullptr, 0,
                gen_counts, cfg, rng, cands);
        }
    }

    void sample_tree_from_d_logits(
            const QumaDraftTree & tree, const QumaGenCounts & gen_counts, const QumaSamplingConfig & cfg,
            QumaSplitMix64 & rng, std::vector<float> & h_logits,
            std::vector<std::pair<float, int32_t>> & cands,
            int32_t * out_path, int & out_n_acc, int32_t & out_bonus_tok, double * out_gpu_ms = nullptr) {
        auto tg0 = std::chrono::steady_clock::now();
        const int N = tree.N;
        const int32_t V = (int32_t) hdr.vocab_size;
        apply_penalties_gpu(N, 0, tree.tokens, gen_counts, cfg);
        if (cfg.use_top128()) {
            quma_launch_top128(stream, d_logits, V, N, d_splitk_buf, d_top128_val, d_top128_id);
            quma_check(hipMemcpyAsync(h_top128_val_pin, d_top128_val, (size_t) N * 128 * 4, hipMemcpyDeviceToHost, stream), "tree top128 val D2H");
            quma_check(hipMemcpyAsync(h_top128_id_pin,  d_top128_id,  (size_t) N * 128 * 4, hipMemcpyDeviceToHost, stream), "tree top128 id D2H");
            if (cfg.has_penalty() && N > 1) {
                quma_check(hipMemcpyAsync(h_raw_tree_pin, d_raw_tree_logits, (size_t) N * 8 * 4, hipMemcpyDeviceToHost, stream), "tree raw logits D2H");
            }
            quma_check(hipStreamSynchronize(stream), "tree top128 sync");
            if (out_gpu_ms) *out_gpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();

            int n_acc = 0, cur = 0, n_delta = 0;
            int32_t path_toks[8], path_jidx[8];
            int32_t bonus_tok = -1;
            for (;;) {
                out_path[n_acc++] = cur;
                const float * raw_row = (cfg.has_penalty() && N > 1) ? (h_raw_tree_pin + cur * 8) : nullptr;
                const int32_t pred = quma_sample_top128_node(
                    h_top128_val_pin + cur * 128, h_top128_id_pin + cur * 128, V,
                    raw_row, path_toks, path_jidx, n_delta, gen_counts, cfg, rng, cands);
                int match = -1;
                for (int v = cur + 1; v < N; ++v) {
                    if (tree.parent[v] == cur && tree.tokens[v] == pred) { match = v; break; }
                }
                if (match < 0) { bonus_tok = pred; break; }
                path_toks[n_delta] = pred;
                path_jidx[n_delta] = match;
                n_delta++;
                cur = match;
            }
            out_n_acc     = n_acc;
            out_bonus_tok = bonus_tok;
        } else {
            if ((int32_t) h_logits.size() != V) h_logits.resize((size_t) V);
            if (cfg.has_penalty() && N > 1) {
                quma_check(hipMemcpyAsync(h_raw_tree_pin, d_raw_tree_logits, (size_t) N * 8 * 4, hipMemcpyDeviceToHost, stream), "tree raw logits D2H");
            }
            int n_acc = 0, cur = 0, n_delta = 0;
            int32_t path_toks[8], path_jidx[8];
            int32_t bonus_tok = -1;
            for (;;) {
                out_path[n_acc++] = cur;
                quma_check(hipMemcpyAsync(h_logits.data(), d_logits + (size_t) cur * V, (size_t) V * 4, hipMemcpyDeviceToHost, stream), "tree full logits D2H");
                quma_check(hipStreamSynchronize(stream), "tree full logits sync");
                const float * raw_row = (cfg.has_penalty() && N > 1) ? (h_raw_tree_pin + cur * 8) : nullptr;
                const int32_t pred = quma_sample_full_logits_node(
                    h_logits.data(), V, raw_row, path_toks, path_jidx, n_delta, gen_counts, cfg, rng, cands);
                int match = -1;
                for (int v = cur + 1; v < N; ++v) {
                    if (tree.parent[v] == cur && tree.tokens[v] == pred) { match = v; break; }
                }
                if (match < 0) { bonus_tok = pred; break; }
                path_toks[n_delta] = pred;
                path_jidx[n_delta] = match;
                n_delta++;
                cur = match;
            }
            if (out_gpu_ms) *out_gpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
            out_n_acc     = n_acc;
            out_bonus_tok = bonus_tok;
        }
    }

    // Commit ONLY the accepted tree path[0..n_acc-1] into PLE conv, 30L GDN conv+SSM, and 10L QSA KV (3 launches total!)
    void commit_verify_path_async(const QumaDraftTree & tree, const int32_t * path, int n_acc) {
        std::memcpy(h_path_pin, path, (size_t) n_acc * 4);
        quma_check(hipMemcpyAsync(d_path, h_path_pin, (size_t) n_acc * 4, hipMemcpyHostToDevice, stream), "path");

        // 1. PLE conv1d state commit (1 launch)
        k_quma_ple_conv_commit<<<32, 256, 0, stream>>>(d_ple_cin, d_path, d_ple_conv, n_acc);

        // 2. ALL 30 GDN conv1d + SSM state commits in JUST 2 batched launches (Alg-4 0-barrier / 0-LDS!)
        k_quma_gdn_conv_commit_all30<<<dim3(32, 30), 256, 0, stream>>>(
            d_gdn_qkv_save_all, d_path, d_gdn_conv[0], n_acc);
        k_quma_gdn_rec_commit_all30_alg4<<<dim3(32, 16, 30), 64, 0, stream>>>(
            d_gdn_conv_save_all, d_gdn_ba_save_all, d_gdn_ssm[0], d_path, n_acc);

        // 3. 10L QSA KV cache in-place compaction (ONLY needed when path is non-contiguous, i.e. tree branch!)
        bool need_compact = false;
        for (int k = 0; k < n_acc; ++k) if (path[k] != k) { need_compact = true; break; }
        if (need_compact) {
            for (int ai = 0; ai < 10; ++ai) {
                k_quma_kv_compact<<<2, 256, 0, stream>>>(d_kv_k[ai], d_kv_v[ai], kv_len, d_path, n_acc);
            }
        }

        // Advance host metadata (kv_len & PLE last_tok)
        for (int k = 0; k < n_acc; ++k) {
            last_tok[0] = last_tok[1];
            last_tok[1] = tree.tokens[path[k]];
        }
        kv_len += n_acc;
    }

    // Forward pass for N sequential tokens (N <= max_n), with automatic zero-rebuild hipGraph!
    void forward_batch(const int32_t * tokens, int N, bool compute_logits, int32_t * out_top1 = nullptr, float * out_logits_last = nullptr, double * out_io_ms = nullptr, bool allow_graph = true,
                             quma_gfx11::GdnUpdates * updates = nullptr,
                             const int32_t * next_tokens = nullptr, int next_n = 0) {
        auto tio0 = std::chrono::steady_clock::now();
        prefetch_tok_embd_rows(tokens, N);
        if (!ple_reader.read_batch_ple(hdr, tokens, N, last_tok[0], last_tok[1], h_ple_pin)) {
            std::fprintf(stderr, "[Quma] PLE: row read failed\n"); std::exit(1);
        }
        for (int t = 0; t < N; ++t) {
            h_pos_pin[t] = kv_len + t;
            read_tok_embd_row(tokens[t], h_embd_pin + (size_t) t * 2048);
        }
        for (int t = 0; t < N; ++t) { last_tok[0] = last_tok[1]; last_tok[1] = tokens[t]; }
        if (out_io_ms) *out_io_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tio0).count();

        h_kv_pin[0] = kv_len;
        h_kv_pin[1] = updates && plan.fuse_decode(N, false) ? updates->next() : -1;
        quma_check(hipMemcpyAsync(d_embd, h_embd_pin, (size_t) N * 2048 * 4, hipMemcpyHostToDevice, stream), "embd");
        quma_check(hipMemcpyAsync(d_ple_emb, h_ple_pin, (size_t) N * 2048 * 4, hipMemcpyHostToDevice, stream), "ple");
        quma_check(hipMemcpyAsync(d_pos, h_pos_pin, (size_t) N * 4, hipMemcpyHostToDevice, stream), "pos");
        quma_check(hipMemcpyAsync(d_kv_len, h_kv_pin, 2 * sizeof(int32_t), hipMemcpyHostToDevice, stream), "kvlen");

        const bool split_prefill_graph = use_graph && plan.rdna2_610m && compute_logits && (N == 16 || N == 64);
        hipGraphExec_t * g_slot = (N <= 16) ? &graph_exec[N]
                                : (N == 64 && (!compute_logits || split_prefill_graph)) ? &prefill64_graph_exec : nullptr;
        bool can_use_graph = split_prefill_graph || (use_graph && allow_graph && (g_slot != nullptr) && plan.cache_forward(N, compute_logits));
        if (can_use_graph && !compute_logits && *g_slot == nullptr && !plan.rdna2_610m) {
            size_t fb = 0, tb = 0;
            if (hipMemGetInfo(&fb, &tb) != hipSuccess || fb < 256ULL * 1024 * 1024) can_use_graph = false;
        }
        if (can_use_graph) {
            if (*g_slot == nullptr) {
                hipGraph_t g = nullptr;
                quma_check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal), "begin cap");
                if (split_prefill_graph) quma_gfx11::enqueue_40L_layers(*this, N, false);
                else                     quma_gfx11::enqueue_40L_body(*this, N, compute_logits);
                quma_check(hipStreamEndCapture(stream, &g), "end cap");
                quma_check(hipGraphInstantiate(g_slot, g, nullptr, nullptr, 0), "inst graph");
                (void) hipGraphDestroy(g);
            }
            quma_check(hipGraphLaunch(*g_slot, stream), "graph launch");
            if (split_prefill_graph) quma_gfx11::enqueue_head_logits(*this, N, false);
        } else {
            quma_gfx11::enqueue_40L_body(*this, N, compute_logits);
        }

        kv_len += N;
        if (compute_logits) {
            if (out_top1) {
                quma_check(hipMemcpyAsync(h_top1_pin, d_top1, (size_t) N * 4, hipMemcpyDeviceToHost, stream), "top1");
            }
            if (out_logits_last) {
                const size_t loff = (N <= 8) ? ((size_t)(N - 1) * hdr.vocab_size) : 0ULL;
                quma_check(hipMemcpyAsync(out_logits_last, d_logits + loff,
                                         (size_t) hdr.vocab_size * 4, hipMemcpyDeviceToHost, stream), "logits");
            }
        }
        if (next_tokens && next_n > 0) {
            (void) hipStreamQuery(stream);
            prefetch_tok_embd_rows(next_tokens, next_n);
            ple_reader.prefetch_batch_async(hdr, next_tokens, next_n, last_tok[0], last_tok[1]);
        }
        const bool defer_sync = compute_logits && (out_top1 == nullptr) && (out_logits_last == nullptr);
        if (!defer_sync) {
            quma_check(hipStreamSynchronize(stream), "forward sync");
        }
        if (compute_logits && out_top1) std::memcpy(out_top1, h_top1_pin, (size_t) N * 4);
    }

    // Component-level exact GPU timing profile (measures real 40-layer breakdown at any N!)
    void profile_step(int N) {
        hipEvent_t ev[2]; hipEventCreate(&ev[0]); hipEventCreate(&ev[1]);
        auto t_ms = [&](auto fn) -> float {
            hipEventRecord(ev[0], stream);
            fn();
            hipEventRecord(ev[1], stream);
            hipEventSynchronize(ev[1]);
            float ms = 0; hipEventElapsedTime(&ms, ev[0], ev[1]);
            return ms;
        };
        double t_hc = 0, t_gdn_mm = 0, t_gdn_rec = 0, t_qsa_mm = 0, t_qsa_att = 0;
        double t_router = 0, t_moe_gu = 0, t_moe_mid = 0, t_moe_dn = 0, t_shexp = 0, t_head = 0;
        const bool gm = plan.rdna2_610m && N > 1;
        const int gm_n = gm ? N : 0;
        for (int L = 0; L < 40; ++L) {
            const auto & lw = layers[L];
            t_hc += t_ms([&]{ quma_gfx11::run_hc_mix(*this, lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up, lw.hc_attn_inject, N); });
            if (!lw.is_full_attn) {
                const int gi = gdn_idx[L];
                t_gdn_mm += t_ms([&]{
                    k_quma_quant_split4_g32<<<dim3(8, N), 256, 0, stream>>>(d_mixed, d_xlo4, d_xhi4, d_xds, 2048, gm_n);
                    plan.project(stream, lw.gdn_qkvz.ptr, lw.gdn_qkvz.sc_off, d_xlo4, d_xhi4, d_xds, d_qkvz, 12288, 2048, N, gm);
                    plan.gate_ba(stream, lw.gdn_ba, d_mixed, lw.gdn_a, lw.gdn_dt_bias, d_ba, N);
                });
                t_gdn_rec += t_ms([&]{
                    k_quma_gdn_conv_silu_norm_alg4<<<64, 128, 0, stream>>>(d_qkvz, lw.gdn_conv1d, d_gdn_conv[gi], d_conv_out, N, 0, hdr.rms_eps);
                    k_quma_gdn_recurrence_alg4<<<dim3(32, 16), 64, 0, stream>>>(d_conv_out, d_ba, d_gdn_ssm[gi], d_attn_tmp, N, 0);
                    k_quma_gdn_norm_gated<<<dim3(32, N), 128, 0, stream>>>(d_attn_tmp, d_qkvz, lw.gdn_norm, d_attn_o, hdr.rms_eps);
                });
                t_gdn_mm += t_ms([&]{
                    k_quma_quant_split4_g32<<<dim3(16, N), 256, 0, stream>>>(d_attn_o, d_xlo4, d_xhi4, d_xds, 4096, gm_n);
                    plan.project(stream, lw.gdn_out.ptr, lw.gdn_out.sc_off, d_xlo4, d_xhi4, d_xds, d_block_out, 2048, 4096, N, gm);
                });
            } else {
                const int ai = attn_idx[L];
                t_qsa_mm += t_ms([&]{
                    k_quma_quant_split4_g32<<<dim3(8, N), 256, 0, stream>>>(d_mixed, d_xlo4, d_xhi4, d_xds, 2048, gm_n);
                    plan.project(stream, lw.attn_qkv.ptr, lw.attn_qkv.sc_off, d_xlo4, d_xhi4, d_xds, d_qkvz, 9216, 2048, N, gm);
                });
                t_qsa_att += t_ms([&]{
                    k_quma_attn_prep_imrope_kv<<<dim3(18, N), 256, 0, stream>>>(d_qkvz, lw.attn_q_norm, lw.attn_k_norm, d_pos, d_kv_len, d_attn_tmp, d_kv_k[ai], d_kv_v[ai], hdr.rms_eps, hdr.rope_theta);
                    quma_launch_gqa_attn_gated(stream, d_attn_tmp, d_qkvz, d_kv_k[ai], d_kv_v[ai], nullptr, d_kv_len, d_attn_o, d_logits, N);
                });
                t_qsa_mm += t_ms([&]{
                    k_quma_quant_split4_g32<<<dim3(16, N), 256, 0, stream>>>(d_attn_o, d_xlo4, d_xhi4, d_xds, 4096, gm_n);
                    plan.project(stream, lw.attn_o.ptr, lw.attn_o.sc_off, d_xlo4, d_xhi4, d_xds, d_block_out, 2048, 4096, N, gm);
                });
            }
            t_hc += t_ms([&]{
                k_quma_hc_post_combine<<<dim3(8, N), 256, 0, stream>>>(d_res_hc, d_block_out, d_hc_inj);
                quma_gfx11::run_hc_mix(*this, lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up, lw.hc_ffn_inject, N);
            });
            t_router += t_ms([&]{
                plan.gate(stream, lw.router, d_mixed, d_router_l, 256, N);
                plan.route(stream, N, d_router_l, d_ue, d_uo, d_uc, d_pt, d_pw, d_tpid, d_n_uniq);
                k_quma_fwht256_quant_in<<<dim3(8, N), 256, 0, stream>>>(d_mixed, d_signs_in, d_xq8, d_xsc, moe_gu_scale);
            });
            t_moe_gu += t_ms([&]{
                plan.moe_up(stream, N, lw.moe_gu, d_n_uniq, d_ue, d_uo, d_uc, d_pt, (const int4 *) d_xq8, d_xsc, d_hmid);
            });
            t_moe_mid += t_ms([&]{
                if (moe_dn_is_vq4d_s10)
                    k_quma_moe_mid_fwht_quant_flat<<<dim3(2, N * 8), 256, 0, stream>>>(d_hmid, d_signs_mid, d_hq8p, d_hsc, moe_dn_scale);
                else
                    k_quma_moe_mid_fwht_quant_pad<<<dim3(2, N * 8), 256, 0, stream>>>(d_hmid, d_signs_mid, d_hq8p, d_hsc, moe_dn_scale);
            });
            t_moe_dn += t_ms([&]{
                if (moe_dn_is_vq4d_s10)
                    plan.moe_down_vq4d_s10(stream, N, lw.moe_dn, d_n_uniq, d_ue, d_uo, d_uc, d_pw, d_hq8p, d_hsc, d_moe_pairs);
                else
                    plan.moe_down(stream, N, d_lut125, lw.moe_dn, d_n_uniq, d_ue, d_uo, d_uc, d_pt, d_pw, d_hq8p, d_hsc, d_moe_pairs);
                k_quma_moe_reduce_det<<<dim3(8, N), 256, 0, stream>>>(d_moe_pairs, d_tpid, d_block_out);
            });
            t_shexp += t_ms([&]{
                k_quma_quant_split4_g32<<<dim3(8, N), 256, 0, stream>>>(d_mixed, d_xlo4, d_xhi4, d_xds, 2048, gm_n);
                quma_launch_dense_w4a8_splitk<4>(stream, lw.shexp_gu.ptr, lw.shexp_gu.sc_off, d_xlo4, d_xhi4, d_xds, d_splitk_buf, 1024, 2048, N, plan.rdna2_610m, gm);
                k_quma_shexp_reduce_swiglu_split4_g32<4><<<dim3(2, N), 256, 0, stream>>>(d_splitk_buf, d_xlo4, d_xhi4, d_xds, N, gm_n);
                if (plan.rdna2_610m)
                    plan.project(stream, lw.shexp_dn.ptr, lw.shexp_dn.sc_off, d_xlo4, d_xhi4, d_xds, d_shexp_o, 2048, 512, N, gm);
                else
                    quma_launch_dense_w4a8(stream, lw.shexp_dn.ptr, lw.shexp_dn.sc_off, d_xlo4, d_xhi4, d_xds, d_shexp_o, 2048, 512, N, false, false, plan.use_wmma());
                k_quma_shexp_gate_add_hc_post<<<dim3(1, N), 256, 0, stream>>>(d_mixed, lw.shexp_gate, d_shexp_o, d_block_out, d_hc_inj, d_res_hc);
            });
        }
        t_head += t_ms([&]{
            quma_gfx11::run_hc_mix(*this, head_hc_norm, head_hc_down, head_hc_up, nullptr, N);
            if (lm_head_is_lm4) {
                k_quma_quant_i8_g32<<<dim3(8, N), 256, 0, stream>>>(d_mixed, d_xlo4, (float *) d_xds, 2048, gm_n);
                quma_launch_lm4_g32(stream, lm_head.ptr, lm_head.sc_off, (const int32_t *) d_xlo4, (const float *) d_xds, d_logits, (int) hdr.vocab_size, 2048, N, true, plan.rdna2_610m, gm);
            } else {
                k_quma_quant_split4_g32<<<dim3(8, N), 256, 0, stream>>>(d_mixed, d_xlo4, d_xhi4, d_xds, 2048, gm_n);
                plan.project(stream, lm_head.ptr, lm_head.sc_off, d_xlo4, d_xhi4, d_xds, d_logits, (int) hdr.vocab_size, 2048, N, gm);
            }
            plan.argmax(stream, d_logits, hdr.vocab_size, N, d_top1, d_top1_v, d_splitk_buf);
        });
        double sum = t_hc + t_gdn_mm + t_gdn_rec + t_qsa_mm + t_qsa_att + t_router + t_moe_gu + t_moe_mid + t_moe_dn + t_shexp + t_head;
        std::printf("\n=== Quma 40-Layer Real GPU X-Ray Profile (W4A8_G32, N=%d) ===\n", N);
        std::printf("  HC (80x):       %6.2f ms (%4.1f%%)\n", t_hc,      t_hc/sum*100);
        std::printf("  GDN Dense (30L):%6.2f ms (%4.1f%%)\n", t_gdn_mm,  t_gdn_mm/sum*100);
        std::printf("  GDN Rec   (30L):%6.2f ms (%4.1f%%)\n", t_gdn_rec, t_gdn_rec/sum*100);
        std::printf("  QSA Dense (10L):%6.2f ms (%4.1f%%)\n", t_qsa_mm,  t_qsa_mm/sum*100);
        std::printf("  QSA Attn  (10L):%6.2f ms (%4.1f%%)\n", t_qsa_att, t_qsa_att/sum*100);
        std::printf("  Router+FWHT:    %6.2f ms (%4.1f%%)\n", t_router,  t_router/sum*100);
        std::printf("  MoE GU (4A):    %6.2f ms (%4.1f%%)\n", t_moe_gu,  t_moe_gu/sum*100);
        std::printf("  MoE Mid FWHT:   %6.2f ms (%4.1f%%)\n", t_moe_mid, t_moe_mid/sum*100);
        std::printf("  MoE DN (Base5): %6.2f ms (%4.1f%%)\n", t_moe_dn,  t_moe_dn/sum*100);
        std::printf("  SharedExp(40L): %6.2f ms (%4.1f%%)\n", t_shexp,   t_shexp/sum*100);
        std::printf("  Final Head+LM:  %6.2f ms (%4.1f%%)\n", t_head,    t_head/sum*100);
        std::printf("  TOTAL (sum):    %6.2f ms\n", sum);
        hipEventDestroy(ev[0]); hipEventDestroy(ev[1]);
    }

    void debug_determinism(const std::vector<int32_t> & toks) {
        // Run Pass 1 & Pass 2 step-by-step on layer stages to find FIRST point of divergence!
        auto run_trace = [&](std::vector<std::pair<std::string, std::vector<float>>> & tr) {
            reset_state();
            hipMemset(d_scratch, 0, 46ULL * 1024 * 1024);
            // Reload constants wiped by zeroing scratch!
            constexpr int8_t ZC5[5] = { -121, -52, 0, 52, 121 };
            uint32_t h_lut[128] = {};
            for (int i = 0; i < 125; ++i)
                h_lut[i] = ((uint32_t)(uint8_t) ZC5[i % 5]) | ((uint32_t)(uint8_t) ZC5[(i / 5) % 5] << 8) | ((uint32_t)(uint8_t) ZC5[i / 25] << 16);
            std::vector<float> s_in(2048), s_mid(512);
            make_rademacher_host(s_in.data(), 2048, hdr.fwht_seed_in);
            make_rademacher_host(s_mid.data(), 512, hdr.fwht_seed_mid);
            hipMemcpy(d_lut125, h_lut, sizeof(h_lut), hipMemcpyHostToDevice);
            hipMemcpy(d_signs_in, s_in.data(), 2048 * 4, hipMemcpyHostToDevice);
            hipMemcpy(d_signs_mid, s_mid.data(), 512 * 4, hipMemcpyHostToDevice);

            int N = (int) std::min<size_t>(16, toks.size());
            for (int t = 0; t < N; ++t) {
                h_pos_pin[t] = t;
                read_tok_embd_row(toks[t], h_embd_pin + (size_t) t * 2048);
            }
            if (!ple_reader.read_batch_ple(hdr, toks.data(), N, -1, -1, h_ple_pin)) {
                std::fprintf(stderr, "[Quma] PLE: row read failed\n"); std::exit(1);
            }
            h_kv_pin[0] = 0;
            hipMemcpy(d_embd, h_embd_pin, (size_t) N * 2048 * 4, hipMemcpyHostToDevice);
            hipMemcpy(d_ple_emb, h_ple_pin, (size_t) N * 2048 * 4, hipMemcpyHostToDevice);
            hipMemcpy(d_pos, h_pos_pin, (size_t) N * 4, hipMemcpyHostToDevice);
            hipMemcpy(d_kv_len, h_kv_pin, 4, hipMemcpyHostToDevice);

            auto snap = [&](const std::string & tag, const float * d_ptr, int cnt) {
                hipStreamSynchronize(stream);
                std::vector<float> v(cnt);
                hipMemcpy(v.data(), d_ptr, (size_t) cnt * 4, hipMemcpyDeviceToHost);
                tr.push_back({ tag, std::move(v) });
            };

            k_quma_hc_init<<<dim3(8, N), 256, 0, stream>>>(d_embd, d_res_hc, N);
            for (int L = 0; L < 6; ++L) {
                const auto & lw = layers[L];
                std::string p = "L" + std::to_string(L) + ".";
                if (lw.has_ple) {
                    k_quma_quant_split4_g32<<<dim3(8, N), 256, 0, stream>>>(d_ple_emb, d_xlo4, d_xhi4, d_xds, 2048);
                    quma_launch_dense_w4a8(stream, lw.ple_key.ptr, lw.ple_key.sc_off, d_xlo4, d_xhi4, d_xds, d_ple_key, 8192, 2048, N, false, false, plan.use_wmma());
                    quma_launch_dense_w4a8(stream, lw.ple_value.ptr, lw.ple_value.sc_off, d_xlo4, d_xhi4, d_xds, d_ple_val, 2048, 2048, N, false, false, plan.use_wmma());
                    k_quma_ple_gate_norm<<<dim3(4, N), 256, 0, stream>>>(d_ple_key, d_ple_val, d_res_hc, lw.ple_norm_key, lw.ple_norm_query, lw.ple_norm_conv, d_ple_gated, d_ple_cin, hdr.rms_eps);
                    k_quma_ple_conv_add<<<32, 256, 0, stream>>>(d_res_hc, d_ple_gated, d_ple_cin, lw.ple_conv1d, d_ple_conv, N, 1);
                    snap(p + "ple_res", d_res_hc, N * 8192);
                }
                quma_gfx11::run_hc_mix(*this, lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up, lw.hc_attn_inject, N);
                snap(p + "hc_attn_mixed", d_mixed, N * 2048);
                snap(p + "hc_attn_inj",   d_hc_inj, N * 4);
                k_quma_quant_split4_g32<<<dim3(8, N), 256, 0, stream>>>(d_mixed, d_xlo4, d_xhi4, d_xds, 2048);
                if (!lw.is_full_attn) {
                    const int gi = gdn_idx[L];
                    plan.project(stream, lw.gdn_qkvz.ptr, lw.gdn_qkvz.sc_off, d_xlo4, d_xhi4, d_xds, d_qkvz, 12288, 2048, N);
                    snap(p + "gdn_qkvz", d_qkvz, N * 12288);
                    plan.gate_ba(stream, lw.gdn_ba, d_mixed, lw.gdn_a, lw.gdn_dt_bias, d_ba, N);
                    k_quma_gdn_conv_silu_norm_alg4<<<64, 128, 0, stream>>>(d_qkvz, lw.gdn_conv1d, d_gdn_conv[gi], d_conv_out, N, 1, hdr.rms_eps);
                    snap(p + "gdn_conv", d_conv_out, N * 8192);
                    k_quma_gdn_recurrence_alg4<<<dim3(32, 16), 64, 0, stream>>>(d_conv_out, d_ba, d_gdn_ssm[gi], d_attn_tmp, N, 1);
                    snap(p + "gdn_rec", d_attn_tmp, N * 4096);
                    k_quma_gdn_norm_gated<<<dim3(32, N), 128, 0, stream>>>(d_attn_tmp, d_qkvz, lw.gdn_norm, d_attn_o, hdr.rms_eps);
                    snap(p + "gdn_norm", d_attn_o, N * 4096);
                    k_quma_quant_split4_g32<<<dim3(16, N), 256, 0, stream>>>(d_attn_o, d_xlo4, d_xhi4, d_xds, 4096);
                    plan.project(stream, lw.gdn_out.ptr, lw.gdn_out.sc_off, d_xlo4, d_xhi4, d_xds, d_block_out, 2048, 4096, N);
                    snap(p + "gdn_out", d_block_out, N * 2048);
                } else {
                    const int ai = attn_idx[L];
                    plan.project(stream, lw.attn_qkv.ptr, lw.attn_qkv.sc_off, d_xlo4, d_xhi4, d_xds, d_qkvz, 9216, 2048, N);
                    k_quma_attn_prep_imrope_kv<<<dim3(18, N), 256, 0, stream>>>(d_qkvz, lw.attn_q_norm, lw.attn_k_norm, d_pos, d_kv_len, d_attn_tmp, d_kv_k[ai], d_kv_v[ai], hdr.rms_eps, hdr.rope_theta);
                    snap(p + "qsa_q", d_attn_tmp, N * 4096);
                    quma_launch_gqa_attn_gated(stream, d_attn_tmp, d_qkvz, d_kv_k[ai], d_kv_v[ai], nullptr, d_kv_len, d_attn_o, d_logits, N);
                    snap(p + "qsa_att", d_attn_o, N * 4096);
                    k_quma_quant_split4_g32<<<dim3(16, N), 256, 0, stream>>>(d_attn_o, d_xlo4, d_xhi4, d_xds, 4096);
                    plan.project(stream, lw.attn_o.ptr, lw.attn_o.sc_off, d_xlo4, d_xhi4, d_xds, d_block_out, 2048, 4096, N);
                    snap(p + "qsa_out", d_block_out, N * 2048);
                }
                k_quma_hc_post_combine<<<dim3(8, N), 256, 0, stream>>>(d_res_hc, d_block_out, d_hc_inj);
                quma_gfx11::run_hc_mix(*this, lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up, lw.hc_ffn_inject, N);
                snap(p + "hc_ffn_mixed", d_mixed, N * 2048);
                plan.gate(stream, lw.router, d_mixed, d_router_l, 256, N);
                plan.route(stream, N, d_router_l, d_ue, d_uo, d_uc, d_pt, d_pw, d_tpid, d_n_uniq);
                k_quma_fwht256_quant_in<<<dim3(8, N), 256, 0, stream>>>(d_mixed, d_signs_in, d_xq8, d_xsc, moe_gu_scale);
                plan.moe_up(stream, N, lw.moe_gu, d_n_uniq, d_ue, d_uo, d_uc, d_pt, (const int4 *) d_xq8, d_xsc, d_hmid);
                snap(p + "moe_hmid", d_hmid, N * 8 * 512);
                if (moe_dn_is_vq4d_s10) {
                    k_quma_moe_mid_fwht_quant_flat<<<dim3(2, N * 8), 256, 0, stream>>>(d_hmid, d_signs_mid, d_hq8p, d_hsc, moe_dn_scale);
                    plan.moe_down_vq4d_s10(stream, N, lw.moe_dn, d_n_uniq, d_ue, d_uo, d_uc, d_pw,
                                  d_hq8p, d_hsc, d_moe_pairs);
                } else {
                    k_quma_moe_mid_fwht_quant_pad<<<dim3(2, N * 8), 256, 0, stream>>>(d_hmid, d_signs_mid, d_hq8p, d_hsc, moe_dn_scale);
                    plan.moe_down(stream, N, d_lut125, lw.moe_dn, d_n_uniq, d_ue, d_uo, d_uc, d_pt, d_pw,
                                  d_hq8p, d_hsc, d_moe_pairs);
                }
                k_quma_moe_reduce_det<<<dim3(8, N), 256, 0, stream>>>(d_moe_pairs, d_tpid, d_block_out);
                snap(p + "moe_out", d_block_out, N * 2048);
                k_quma_quant_split4_g32<<<dim3(8, N), 256, 0, stream>>>(d_mixed, d_xlo4, d_xhi4, d_xds, 2048);
                quma_launch_dense_w4a8_splitk<4>(stream, lw.shexp_gu.ptr, lw.shexp_gu.sc_off, d_xlo4, d_xhi4, d_xds, d_splitk_buf, 1024, 2048, N, false);
                k_quma_shexp_reduce_swiglu_split4_g32<4><<<dim3(2, N), 256, 0, stream>>>(d_splitk_buf, d_xlo4, d_xhi4, d_xds, N);
                quma_launch_dense_w4a8(stream, lw.shexp_dn.ptr, lw.shexp_dn.sc_off, d_xlo4, d_xhi4, d_xds, d_shexp_o, 2048, 512, N, false, false, plan.use_wmma());
                snap(p + "shexp_o", d_shexp_o, N * 2048);
                k_quma_shexp_gate_add<<<dim3(1, N), 256, 0, stream>>>(d_mixed, lw.shexp_gate, d_shexp_o, d_block_out);
                k_quma_hc_post_combine<<<dim3(8, N), 256, 0, stream>>>(d_res_hc, d_block_out, d_hc_inj);
                snap(p + "res_end", d_res_hc, N * 8192);
            }
        };
        std::vector<std::pair<std::string, std::vector<float>>> a, b;
        run_trace(a); run_trace(b);
        std::printf("\n=== LAYER-BY-LAYER DETERMINISM DIFF (N=%d) ===\n", (int) std::min<size_t>(16, toks.size()));
        for (size_t i = 0; i < a.size(); ++i) {
            float mx = 0.0f, rms = 0.0f; int n_nz = 0;
            for (size_t j = 0; j < a[i].second.size(); ++j) {
                float d = fabsf(a[i].second[j] - b[i].second[j]);
                if (d > mx) mx = d;
                if (d > 1e-4f) n_nz++;
                rms += a[i].second[j] * a[i].second[j];
            }
            rms = sqrtf(rms / (float) a[i].second.size());
            std::printf("  %-18s max_diff=%10.6f  n_diff>1e-4=%6d  rms=%8.4f\n", a[i].first.c_str(), mx, n_nz, rms);
        }
        // Dump Pass A key tensors for exact BF16 cosine comparison!
        FILE * fd = std::fopen("quma_trace.bin", "wb");
        if (fd) {
            uint32_t cnt = (uint32_t) a.size();
            std::fwrite(&cnt, 4, 1, fd);
            for (const auto & kv : a) {
                uint32_t nl = (uint32_t) kv.first.size();
                uint32_t vl = (uint32_t) kv.second.size();
                std::fwrite(&nl, 4, 1, fd); std::fwrite(kv.first.data(), 1, nl, fd);
                std::fwrite(&vl, 4, 1, fd); std::fwrite(kv.second.data(), 4, vl, fd);
            }
            std::fclose(fd);
        }
        // ALSO test N=64 batch prefill vs N=1 token-by-token prefill logits!
        std::vector<float> log_batch(hdr.vocab_size), log_seq(hdr.vocab_size);
        {
            reset_state();
            for (size_t off = 0; off < toks.size(); ) {
                int n = (int) std::min<size_t>(64, toks.size() - off);
                bool last = (off + n == toks.size());
                int32_t t1[64];
                forward_batch(toks.data() + off, n, last, last ? t1 : nullptr, last ? log_batch.data() : nullptr);
                off += n;
            }
            reset_state();
            for (size_t i = 0; i < toks.size(); ++i) {
                bool last = (i + 1 == toks.size());
                int32_t t1 = 0;
                forward_batch(&toks[i], 1, last, last ? &t1 : nullptr, last ? log_seq.data() : nullptr);
            }
            float mx = 0, s_ab = 0, s_a2 = 0, s_b2 = 0;
            int mx_i = 0;
            for (size_t i = 0; i < log_batch.size(); ++i) {
                float d = fabsf(log_batch[i] - log_seq[i]);
                if (d > mx) { mx = d; mx_i = (int) i; }
                s_ab += log_batch[i] * log_seq[i];
                s_a2 += log_batch[i] * log_batch[i];
                s_b2 += log_seq[i] * log_seq[i];
            }
            float cos_bs = s_ab / (sqrtf(s_a2) * sqrtf(s_b2) + 1e-30f);
            int top_b = (int)(std::max_element(log_batch.begin(), log_batch.end()) - log_batch.begin());
            int top_s = (int)(std::max_element(log_seq.begin(), log_seq.end()) - log_seq.begin());
            std::printf("\n=== BATCH(64) vs SEQ(N=1 x %zu) PARITY ===\n", toks.size());
            std::printf("  max_diff=%.6f(@%d: b=%.3f s=%.3f)  cos=%.6f  batch_top1=%d(%.3f)  seq_top1=%d(%.3f)\n",
                        mx, mx_i, log_batch[mx_i], log_seq[mx_i], cos_bs, top_b, log_batch[top_b], top_s, log_seq[top_s]);
        }
    }

    ~QumaEngine() {
        for (int i = 0; i <= 16; ++i) {
            if (graph_exec[i])      (void) hipGraphExecDestroy(graph_exec[i]);
            if (tree_graph_exec[i]) (void) hipGraphExecDestroy(tree_graph_exec[i]);
        }
        for (int i = 0; i <= 8; ++i) {
            if (tree_graph_exec_s2[i]) (void) hipGraphExecDestroy(tree_graph_exec_s2[i]);
        }
        if (prefill64_graph_exec) (void) hipGraphExecDestroy(prefill64_graph_exec);
        if (h_embd_pin)  (void) hipHostFree(h_embd_pin);
        if (h_ple_pin)   (void) hipHostFree(h_ple_pin);
        if (h_pos_pin)   (void) hipHostFree(h_pos_pin);
        if (h_kv_pin)    (void) hipHostFree(h_kv_pin);
        if (h_top1_pin)  (void) hipHostFree(h_top1_pin);
        if (h_tmask_pin) (void) hipHostFree(h_tmask_pin);
        if (h_par_pin)   (void) hipHostFree(h_par_pin);
        if (h_dfs_pin)        (void) hipHostFree(h_dfs_pin);
        if (h_path_pin)       (void) hipHostFree(h_path_pin);
        if (h_top128_val_pin) (void) hipHostFree(h_top128_val_pin);
        if (h_top128_id_pin)  (void) hipHostFree(h_top128_id_pin);
        if (h_raw_tree_pin)   (void) hipHostFree(h_raw_tree_pin);
        if (h_tree_toks_pin)  (void) hipHostFree(h_tree_toks_pin);
        if (h_pen_ids_pin)    (void) hipHostFree(h_pen_ids_pin);
        if (h_pen_cnts_pin)   (void) hipHostFree(h_pen_cnts_pin);
        embd_mapping.reset();
        tok_embd_mmap = nullptr;
        if (fp_model) std::fclose(fp_model);
        if (d_weights) (void) hipFree(d_weights);
        if (d_state)   (void) hipFree(d_state);
        if (d_scratch) (void) hipFree(d_scratch);
        if (stream)    (void) hipStreamDestroy(stream);
    }
};

// ============================================================================
// Standalone CLI Entrypoint: Pure Batch=1 + Native Chain-DFlash2 / Tree-DFlash2 Speculative Decoding!
// ============================================================================
int main(int argc, char ** argv) {
    const char * model_path = nullptr; // required: -m <weights.quma>
    const char * ple_path   = nullptr; // required: --ple <ple.gguf>
    const char * draft_path = nullptr;
    int n_gen = 64;
    int ctx_len = 2048; // default 2048 (matches llama.cpp -c 2048 -> frees +40 MiB VRAM for BF16/Q8_0 DFlash2!)
    int draft_n = 8; // total verify nodes N (adaptive tree auto-shrinks to N=5..6 on low-accept prose!)
    int draft_vocab_opt = 0; // 0 = auto adaptive (98304 EN/Code, 163840 ZH, auto-expand to 248320!)
    float tree_temp = 2.0f;
    bool use_tree = true;
    bool use_adapt = true;
    bool do_graph = true;
    bool do_profile = false;
    bool do_bench_steps = false;
    bool do_debug_det = false;
    bool do_debug_draft = false;
    bool do_verify_spec = false;
    float opt_gu_scale = 1.063f;
    float opt_dn_scale = 0.0f; // 0 = auto (1.0 for VQ4D-S10, 1.042 for Base-5)
    QumaSamplingConfig scfg{};
    uint64_t opt_seed = 0;
    // Default prompt: Qwen4 chat template ("Hello, world" / assistant empty think)
    std::vector<int32_t> prompt = { 248045, 846, 198, 9454, 11, 1879, 248046, 198, 248045, 74759, 198, 248068, 271, 248069, 271 };
    std::string dump_logits_path;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "-m") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (std::strcmp(argv[i], "--ple") == 0 && i + 1 < argc) ple_path = argv[++i];
        else if (std::strcmp(argv[i], "--draft") == 0 && i + 1 < argc) draft_path = argv[++i];
        else if (std::strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) ctx_len = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--draft-n") == 0 && i + 1 < argc) draft_n = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--draft-vocab") == 0 && i + 1 < argc) draft_vocab_opt = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--tree-temp") == 0 && i + 1 < argc) tree_temp = (float) std::atof(argv[++i]);
        else if (std::strcmp(argv[i], "--temp") == 0 && i + 1 < argc) scfg.temperature = (float) std::atof(argv[++i]);
        else if (std::strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) scfg.top_p = (float) std::atof(argv[++i]);
        else if (std::strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) scfg.top_k = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--presence-penalty") == 0 && i + 1 < argc) scfg.presence_penalty = (float) std::atof(argv[++i]);
        else if (std::strcmp(argv[i], "--frequency-penalty") == 0 && i + 1 < argc) scfg.frequency_penalty = (float) std::atof(argv[++i]);
        else if ((std::strcmp(argv[i], "--repeat-penalty") == 0 || std::strcmp(argv[i], "--repetition-penalty") == 0) && i + 1 < argc) scfg.repetition_penalty = (float) std::atof(argv[++i]);
        else if (std::strcmp(argv[i], "--seed") == 0 && i + 1 < argc) opt_seed = std::strtoull(argv[++i], nullptr, 10);
        else if (std::strcmp(argv[i], "--no-adapt") == 0) use_adapt = false;
        else if (std::strcmp(argv[i], "--adapt") == 0) use_adapt = true;
        else if (std::strcmp(argv[i], "--debug-draft") == 0) do_debug_draft = true;
        else if (std::strcmp(argv[i], "--spec-mode") == 0 && i + 1 < argc) {
            const char * m = argv[++i];
            use_tree = (std::strcmp(m, "tree") == 0);
        }
        else if (std::strcmp(argv[i], "--verify-spec") == 0) do_verify_spec = true;
        else if (std::strcmp(argv[i], "-n") == 0 && i + 1 < argc) n_gen = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--no-graph") == 0) do_graph = false;
        else if (std::strcmp(argv[i], "--profile") == 0) do_profile = true;
        else if (std::strcmp(argv[i], "--bench-steps") == 0) do_bench_steps = true;
        else if (std::strcmp(argv[i], "--debug-det") == 0) do_debug_det = true;
        else if (std::strcmp(argv[i], "--moe-gu-scale") == 0 && i + 1 < argc) opt_gu_scale = (float) std::atof(argv[++i]);
        else if (std::strcmp(argv[i], "--moe-dn-scale") == 0 && i + 1 < argc) opt_dn_scale = (float) std::atof(argv[++i]);
        else if (std::strcmp(argv[i], "--dump-logits") == 0 && i + 1 < argc) dump_logits_path = argv[++i];
        else if (std::strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) {
            prompt.clear();
            const char * s = argv[++i];
            while (*s) {
                char * end = nullptr;
                long v = std::strtol(s, &end, 10);
                if (end == s) break;
                prompt.push_back((int32_t) v);
                s = (*end == ',') ? end + 1 : end;
            }
        }
    }
    if (ctx_len < 64 || ctx_len > 262144) {
        std::fprintf(stderr, "[Quma] --ctx out of supported range [64..262144] (got %d)\n", ctx_len);
        return 1;
    }
    if (scfg.repetition_penalty < 0.0f || !std::isfinite(scfg.temperature) || !std::isfinite(scfg.top_p) ||
        !std::isfinite(scfg.presence_penalty) || !std::isfinite(scfg.frequency_penalty) || !std::isfinite(scfg.repetition_penalty)) {
        std::fprintf(stderr, "[Quma] Invalid sampling/penalty arguments\n");
        return 1;
    }
    if (scfg.repetition_penalty == 0.0f) scfg.repetition_penalty = 1.0f;
    if (draft_n < 2) draft_n = 2;
    if (draft_n > 8) draft_n = 8;

    if (!model_path || !ple_path) {
        std::fprintf(stderr,
            "Usage: %s -m <weights.quma> --ple <ple.gguf> [--draft <dflash2 weights>] [-n <tokens>]\n"
            "          [--temp <f>] [--top-p <f>] [--top-k <k>] [--presence-penalty <f>]\n"
            "          [--frequency-penalty <f>] [--repeat-penalty <f>] [--seed <u64>] [options]\n",
            argv[0]);
        return 1;
    }
    if (do_verify_spec && (!draft_path || !draft_path[0])) {
        std::fprintf(stderr, "[Quma] --verify-spec requires --draft\n");
        return 1;
    }

    QumaEngine eng;
    if (!eng.init(model_path, ple_path, ctx_len, 64)) return 1;
    eng.use_graph = do_graph;
    eng.moe_gu_scale = opt_gu_scale;
    eng.moe_dn_scale = (opt_dn_scale > 0.0f) ? opt_dn_scale : (eng.moe_dn_is_vq4d_s10 ? 1.0f : 1.042f);
    if (do_debug_det) { eng.debug_determinism(prompt); return 0; }

    QumaDFlash2 df2;
    bool has_draft = false;
    if (draft_path && draft_path[0]) {
        if (!df2.init(draft_path, ctx_len, eng.plan.rdna2_610m)) return 1;
        df2.adapt_enabled = use_adapt;
        df2.use_graph = do_graph;
        has_draft = true;
        eng.tap_enabled = true;
    }

    const uint64_t effective_seed = (opt_seed != 0)
        ? opt_seed
        : ((uint64_t) std::chrono::high_resolution_clock::now().time_since_epoch().count() ^ 0x9E3779B97F4A7C15ULL);
    const bool fast_greedy = scfg.fast_greedy();
    if (!fast_greedy) {
        std::printf("[Quma] Sampling: temp=%.3f top_p=%.3f top_k=%d pres=%.3f freq=%.3f rep=%.3f seed=%llu (path=%s)\n",
                    scfg.temperature, scfg.top_p, scfg.top_k,
                    scfg.presence_penalty, scfg.frequency_penalty, scfg.repetition_penalty,
                    (unsigned long long) effective_seed, scfg.use_top128() ? "gpu-top128" : "full-vocab");
    }

    auto run_pure_b1 = [&](std::vector<int32_t> & out_gen, double & out_toks_s) {
        eng.reset_state();
        QumaSplitMix64 rng(effective_seed);
        QumaGenCounts gen_counts;
        if (!fast_greedy) gen_counts.init((int32_t) eng.hdr.vocab_size);
        std::vector<float> h_logits;
        std::vector<std::pair<float, int32_t>> sample_cands;

        int32_t next_tok = 0;
        std::vector<float> last_logits;
        if (!dump_logits_path.empty()) last_logits.resize(eng.hdr.vocab_size);
        auto t_pp0 = std::chrono::steady_clock::now();
        for (size_t off = 0; off < prompt.size(); ) {
            int n = (int) std::min<size_t>(64, prompt.size() - off);
            bool is_last = (off + n == prompt.size());
            const int next_n = is_last ? 0 : (int) std::min<size_t>(64, prompt.size() - (off + n));
            int32_t top1[64] = {};
            eng.forward_batch(prompt.data() + off, n, is_last,
                              (is_last && scfg.is_greedy()) ? top1 : nullptr,
                              (is_last && !dump_logits_path.empty()) ? last_logits.data() : nullptr, nullptr, !is_last,
                              nullptr, next_n > 0 ? (prompt.data() + off + n) : nullptr, next_n);
            if (is_last) {
                if (scfg.is_greedy()) {
                    next_tok = top1[n - 1];
                } else {
                    const size_t loff = (n <= 8) ? (size_t)(n - 1) : 0ULL;
                    next_tok = eng.sample_single_from_d_logits(loff, gen_counts, scfg, rng, h_logits, sample_cands);
                }
            }
            off += n;
        }
        double pp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pp0).count();
        std::printf("[Quma] Prefill %zu tok in %.2f ms (%.2f tok/s) | first_pred_tok = %d\n",
                    prompt.size(), pp_ms, prompt.size() / (pp_ms / 1000.0), next_tok);
        if (!dump_logits_path.empty()) {
            FILE * fo = std::fopen(dump_logits_path.c_str(), "wb");
            if (fo) { std::fwrite(last_logits.data(), 4, last_logits.size(), fo); std::fclose(fo); }
            std::vector<std::pair<float, int>> top;
            top.reserve(256);
            for (int i = 0; i < (int) eng.hdr.vocab_size; ++i)
                if (last_logits[i] > 5.0f) top.push_back({ last_logits[i], i });
            std::sort(top.begin(), top.end(), [](auto & a, auto & b){ return a.first > b.first; });
            std::printf("[Quma] Top-5 logits after prompt:");
            for (int i = 0; i < (int) std::min<size_t>(5, top.size()); ++i)
                std::printf(" (%d: %.3f)", top[i].second, top[i].first);
            std::printf("\n");
        }
        out_gen.clear();
        out_gen.push_back(next_tok);
        if (!fast_greedy) gen_counts.add(next_tok);
        quma_gfx11::GdnUpdates updates;
        if (n_gen > 1 && next_tok != (int32_t) eng.hdr.eos_id && next_tok != (int32_t) eng.hdr.ple_eos_id) {
            int32_t cur = out_gen.back(), pred = 0;
            eng.forward_batch(&cur, 1, true, fast_greedy ? &pred : nullptr, nullptr, nullptr, true, &updates);
            if (!fast_greedy) {
                pred = eng.sample_single_from_d_logits(0, gen_counts, scfg, rng, h_logits, sample_cands);
            }
            out_gen.push_back(pred);
            if (!fast_greedy) gen_counts.add(pred);
        }
        double tg_io_ms = 0.0;
        auto t_tg0 = std::chrono::steady_clock::now();
        for (int step = 2; step < n_gen; ++step) {
            int32_t cur = out_gen.back();
            if (cur == (int32_t) eng.hdr.eos_id || cur == (int32_t) eng.hdr.ple_eos_id) break;
            int32_t pred = 0;
            eng.forward_batch(&cur, 1, true, fast_greedy ? &pred : nullptr, nullptr, &tg_io_ms, true, &updates);
            if (!fast_greedy) {
                pred = eng.sample_single_from_d_logits(0, gen_counts, scfg, rng, h_logits, sample_cands);
            }
            out_gen.push_back(pred);
            if (!fast_greedy) gen_counts.add(pred);
        }
        quma_check(updates.finish(eng), "finish GDN updates");
        double tg_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_tg0).count();
        int dec_steps = (int) out_gen.size() - 2;
        out_toks_s = (dec_steps > 0) ? (dec_steps / (tg_ms / 1000.0)) : 0.0;
        std::printf("[Quma] Batch=1 Decode (graph=%d, W4A8_G32) %d tokens in %.2f ms -> %.2f ms/tok (%.2f tok/s, NO draft! | IO=%.2f ms/tok)\n",
                    (int) do_graph, dec_steps, tg_ms,
                    dec_steps > 0 ? tg_ms / dec_steps : 0.0, out_toks_s,
                    dec_steps > 0 ? tg_io_ms / dec_steps : 0.0);
    };

    auto run_speculative = [&](std::vector<int32_t> & out_gen, double & out_toks_s) {
        eng.reset_state();
        df2.reset();
        QumaSplitMix64 rng(effective_seed);
        QumaGenCounts gen_counts;
        if (!fast_greedy) gen_counts.init((int32_t) eng.hdr.vocab_size);
        std::vector<float> h_logits;
        std::vector<std::pair<float, int32_t>> sample_cands;
        auto read_embd_cb = [&](int32_t tok, float * dst) { eng.read_tok_embd_row(tok, dst); };

        // 1. Prefill prompt + inject ALL prompt target features into DFlash2 KV cache!
        auto t_pp0 = std::chrono::steady_clock::now();
        int32_t anchor_tok = 0;
        for (size_t off = 0; off < prompt.size(); ) {
            int n = (int) std::min<size_t>(64, prompt.size() - off);
            bool is_last = (off + n == prompt.size());
            const int next_n = is_last ? 0 : (int) std::min<size_t>(64, prompt.size() - (off + n));
            int32_t top1[64] = {};
            eng.forward_batch(prompt.data() + off, n, is_last,
                              (is_last && scfg.is_greedy()) ? top1 : nullptr, nullptr, nullptr, !is_last,
                              nullptr, next_n > 0 ? (prompt.data() + off + n) : nullptr, next_n);
            if (is_last) {
                if (scfg.is_greedy()) {
                    anchor_tok = top1[n - 1];
                } else {
                    const size_t loff = (n <= 8) ? (size_t)(n - 1) : 0ULL;
                    anchor_tok = eng.sample_single_from_d_logits(loff, gen_counts, scfg, rng, h_logits, sample_cands);
                }
            }
            df2.inject_features(eng.stream, eng.d_tap_feats, nullptr, n);
            off += n;
        }
        double pp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pp0).count();
        std::printf("[Quma] Spec Prefill+Inject %zu tok in %.2f ms (%.2f tok/s) | first_pred_tok = %d\n",
                    prompt.size(), pp_ms, prompt.size() / (pp_ms / 1000.0), anchor_tok);

        // Choose initial adaptive zero-copy draft vocab prefix (Target ALWAYS evaluates full 248,320!)
        // Hysteresis prevents a single stray rare token from permanently locking full 248K draft LM head.
        int mid_vocab_hits = 0, hi_vocab_hits = 0;
        auto choose_vocab_for = [&](int cur_v, int32_t tk) -> int {
            if (draft_vocab_opt > 0) return std::min((int) eng.hdr.vocab_size, (draft_vocab_opt + 31) & ~31);
            if (tk >= 248000 || tk < 0) return cur_v; // special/control tokens don't force expansion
            if (tk >= 163840) {
                ++hi_vocab_hits;
                ++mid_vocab_hits;
                if (hi_vocab_hits >= 4) return (int) eng.hdr.vocab_size;
                if (mid_vocab_hits >= 2 && cur_v < 163840) return 163840;
                return cur_v;
            }
            if (tk >= 98304) {
                ++mid_vocab_hits;
                if (mid_vocab_hits >= 2 && cur_v < 163840) return 163840;
            }
            return cur_v;
        };
        int cur_draft_vocab = (draft_vocab_opt > 0) ? std::min((int) eng.hdr.vocab_size, (draft_vocab_opt + 31) & ~31) : 98304;
        for (int32_t tk : prompt) cur_draft_vocab = choose_vocab_for(cur_draft_vocab, tk);
        cur_draft_vocab = choose_vocab_for(cur_draft_vocab, anchor_tok);

        out_gen.clear();
        out_gen.push_back(anchor_tok);
        if (!fast_greedy) gen_counts.add(anchor_tok);

        // Warmup 1 spec round so both Target Tree hipGraph and DFlash2 hipGraph are captured before steady-state timing!
        int warm_toks = 0;
        double sum_draft_ms = 0, sum_io_ms = 0, sum_verify_ms = 0, sum_commit_ms = 0;
        int n_rounds = 0, n_emitted_timed = 0, n_bypass_steps = 0;
        const bool is_rdna2 = eng.plan.rdna2_610m;
        float bypass_ema = 0.0f;
        float bypass_thresh = is_rdna2 ? 1.50f : ((eng.wgp_count >= 16) ? 2.55f : 1.95f);
        float ema_spec_ms = 0.0f, ema_b1_ms = 0.0f;
        int bypass_spec_cnt = 0, bypass_reprobe = 0;
        const int BYPASS_WARMUP  = is_rdna2 ? 8 : 4;
        const int BYPASS_STEPS   = is_rdna2 ? 8 : 16;
        constexpr int BYPASS_REPROBE = 2;
        auto t_tg0 = std::chrono::steady_clock::now();
        bool timing_started = false;

        while ((int) out_gen.size() < n_gen) {
            if (anchor_tok == (int32_t) eng.hdr.eos_id || anchor_tok == (int32_t) eng.hdr.ple_eos_id) break;
            if (eng.kv_len + draft_n > eng.max_ctx) break;
            if (!timing_started && warm_toks > 0) {
                t_tg0 = std::chrono::steady_clock::now();
                timing_started = true;
            }
            auto t_spec_r0 = std::chrono::steady_clock::now();
            // A. Draft Chain or Tree with DFlash2 (overlaps anchor_tok PLE NVMe read behind GPU draft + CPU selector!)
            QumaDraftTree tree;
            auto overlap_ple_cb = [&]() {
                eng.ple_reader.prefetch_one_async(eng.hdr, anchor_tok, eng.last_tok[0], eng.last_tok[1]);
            };
            df2.draft_tree(eng.stream, anchor_tok, draft_n, use_tree, tree_temp, read_embd_cb, overlap_ple_cb,
                           eng.lm_head.ptr, eng.lm_head.sc_off, eng.d_logits, cur_draft_vocab,
                           tree, timing_started ? &sum_draft_ms : nullptr, eng.lm_head_is_lm4);

            // B. Verify ALL N tree nodes in ONE 40-layer Target hipGraph pass!
            int32_t top1[16] = {};
            eng.verify_tree(tree, fast_greedy ? top1 : nullptr,
                            timing_started ? &sum_io_ms : nullptr,
                            timing_started ? &sum_verify_ms : nullptr);

            // C. Exact tree acceptance walk (fast greedy OR exact deterministic-tree sampling with penalties!)
            int32_t path[16];
            int n_acc = 0;
            int32_t bonus_tok = -1;
            if (fast_greedy) {
                int cur = 0;
                for (;;) {
                    path[n_acc++] = cur;
                    int32_t pred = top1[cur];
                    int match = -1;
                    for (int v = cur + 1; v < tree.N; ++v) {
                        if (tree.parent[v] == cur && tree.tokens[v] == pred) { match = v; break; }
                    }
                    if (match < 0) { bonus_tok = pred; break; }
                    cur = match;
                }
            } else {
                eng.sample_tree_from_d_logits(
                    tree, gen_counts, scfg, rng, h_logits, sample_cands,
                    path, n_acc, bonus_tok, timing_started ? &sum_verify_ms : nullptr);
            }
            if (do_debug_draft && n_rounds < 8) {
                std::printf("  [DF2 dbg r=%d kv=%d dv=%d] anchor=%d | draft=[", n_rounds, eng.kv_len, cur_draft_vocab, anchor_tok);
                for (int u = 1; u < tree.N; ++u) std::printf("%d(p%d)%s", tree.tokens[u], tree.parent[u], u + 1 < tree.N ? "," : "");
                std::printf("] | n_acc=%d bonus=%d\n", n_acc, bonus_tok);
            }
            cur_draft_vocab = choose_vocab_for(cur_draft_vocab, bonus_tok);
            df2.record_acceptance(n_acc - 1);

            // D. Commit accepted path in Target + Inject accepted features into DFlash2 (async on stream!)
            auto tc0 = std::chrono::steady_clock::now();
            eng.commit_verify_path_async(tree, path, n_acc);
            bool is_chain_path = true;
            for (int k = 0; k < n_acc; ++k) if (path[k] != k) { is_chain_path = false; break; }
            df2.inject_features(eng.stream, eng.d_tap_feats, is_chain_path ? nullptr : path, n_acc);
            if (timing_started) {
                sum_commit_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
            }

            // E. Emit accepted draft tokens + bonus token (stopping cleanly at EOS or n_gen!)
            int emitted = 0;
            bool hit_eos = false;
            for (int k = 1; k < n_acc && (int) out_gen.size() < n_gen; ++k) {
                int32_t tk = tree.tokens[path[k]];
                out_gen.push_back(tk);
                if (!fast_greedy) gen_counts.add(tk);
                ++emitted;
                if (tk == (int32_t) eng.hdr.eos_id || tk == (int32_t) eng.hdr.ple_eos_id) { anchor_tok = tk; hit_eos = true; break; }
            }
            if (!hit_eos && (int) out_gen.size() < n_gen) {
                out_gen.push_back(bonus_tok);
                if (!fast_greedy) gen_counts.add(bonus_tok);
                ++emitted;
                anchor_tok = bonus_tok;
                if (bonus_tok == (int32_t) eng.hdr.eos_id || bonus_tok == (int32_t) eng.hdr.ple_eos_id) hit_eos = true;
            }
            if (!timing_started) {
                warm_toks += emitted;
            } else {
                ++n_rounds;
                n_emitted_timed += emitted;
            }

            // F. Alg-6 Zero-KV-Hole Adaptive N=1 Bypass (device-calibrated breakeven threshold!)
            if (timing_started) {
                const float r_ms = (float) std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_spec_r0).count();
                ema_spec_ms = (ema_spec_ms == 0.0f) ? r_ms : (ema_spec_ms * 0.75f + r_ms * 0.25f);
                if (ema_b1_ms > 0.0f) {
                    bypass_thresh = is_rdna2
                        ? std::min(2.20f, std::max(1.45f, 0.85f * (ema_spec_ms / std::max(ema_b1_ms, 0.5f))))
                        : std::min(3.60f, std::max(1.85f, 1.04f * (ema_spec_ms / std::max(ema_b1_ms, 0.5f))));
                }
            }
            bypass_spec_cnt++;
            bypass_ema = (bypass_spec_cnt == 1)
                ? (float) n_acc
                : (is_rdna2 ? (bypass_ema * 0.85f + (float) n_acc * 0.15f)
                            : (bypass_ema * 0.75f + (float) n_acc * 0.25f));
            if (bypass_reprobe > 0) --bypass_reprobe;

            if (!hit_eos && use_adapt && bypass_spec_cnt >= BYPASS_WARMUP &&
                bypass_reprobe == 0 && bypass_ema < bypass_thresh && (int) out_gen.size() < n_gen) {
                int pending_taps = 0;
                int burst_steps = 0;
                auto t_b1_0 = std::chrono::steady_clock::now();
                quma_gfx11::GdnUpdates updates;
                for (int bs = 0; bs < BYPASS_STEPS && (int) out_gen.size() < n_gen; ++bs) {
                    if (anchor_tok == (int32_t) eng.hdr.eos_id || anchor_tok == (int32_t) eng.hdr.ple_eos_id) break;
                    if (eng.kv_len >= eng.max_ctx) break;
                    int32_t pred = 0;
                    eng.forward_batch(&anchor_tok, 1, true, fast_greedy ? &pred : nullptr, nullptr,
                                      timing_started ? &sum_io_ms : nullptr, true, &updates);
                    if (!fast_greedy) {
                        pred = eng.sample_single_from_d_logits(0, gen_counts, scfg, rng, h_logits, sample_cands);
                    }
                    df2.append_target_features(eng.stream, eng.d_tap_feats, pending_taps);
                    out_gen.push_back(pred);
                    if (!fast_greedy) gen_counts.add(pred);
                    anchor_tok = pred;
                    cur_draft_vocab = choose_vocab_for(cur_draft_vocab, anchor_tok);
                    ++burst_steps;
                    if (timing_started) { ++n_rounds; ++n_emitted_timed; ++n_bypass_steps; }
                }
                quma_check(updates.finish(eng), "bypass finish GDN");
                df2.flush_target_features(eng.stream, pending_taps);
                if (burst_steps > 0) {
                    const float step_ms = (float)(std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_b1_0).count() / burst_steps);
                    ema_b1_ms = (ema_b1_ms == 0.0f) ? step_ms : (ema_b1_ms * 0.5f + step_ms * 0.5f);
                    if (ema_spec_ms > 0.0f) {
                        bypass_thresh = is_rdna2
                            ? std::min(2.20f, std::max(1.45f, 0.85f * (ema_spec_ms / std::max(ema_b1_ms, 0.5f))))
                            : std::min(3.60f, std::max(1.85f, 1.04f * (ema_spec_ms / std::max(ema_b1_ms, 0.5f))));
                    }
                }
                bypass_reprobe = BYPASS_REPROBE;
            }
        }
        quma_check(hipStreamSynchronize(eng.stream), "spec end sync");
        double tg_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_tg0).count();
        out_toks_s = (n_emitted_timed > 0 && tg_ms > 0) ? (n_emitted_timed / (tg_ms / 1000.0)) : 0.0;
        double mean_len = (n_rounds > 0) ? ((double) n_emitted_timed / n_rounds) : 0.0;
        std::printf("[Quma] %s-DFlash2 (N=%d) %d tok in %.2f ms (%d rounds, bypass_b1=%d, mean_accept=%.2f tok/step) -> %.2f tok/s\n",
                    use_tree ? "Tree" : "Chain", draft_n, n_emitted_timed, tg_ms, n_rounds, n_bypass_steps, mean_len, out_toks_s);
        if (n_rounds > 0) {
            std::printf("            Breakdown/round: total=%.2f ms | verify_gpu=%.2f ms | draft+inject=%.2f ms | io=%.2f ms | commit_queue=%.2f ms\n",
                        tg_ms / n_rounds, sum_verify_ms / n_rounds, sum_draft_ms / n_rounds,
                        sum_io_ms / n_rounds, sum_commit_ms / n_rounds);
        }
    };

    std::vector<int32_t> gen;
    double toks_s = 0.0;
    if (has_draft && do_verify_spec) {
        std::vector<int32_t> gen_b1, gen_sp;
        double s_b1 = 0, s_sp = 0;
        run_pure_b1(gen_b1, s_b1);
        run_speculative(gen_sp, s_sp);
        int first_diff = -1;
        size_t cmp_n = std::min(gen_b1.size(), gen_sp.size());
        for (size_t i = 0; i < cmp_n; ++i) {
            if (gen_b1[i] != gen_sp[i]) { first_diff = (int) i; break; }
        }
        bool exact = (gen_b1.size() == gen_sp.size() && first_diff < 0);
        std::printf("\n=== SPECULATIVE EXACTNESS CHECK (%s-DFlash2 N=%d vs Pure Batch=1) ===\n",
                    use_tree ? "Tree" : "Chain", draft_n);
        std::printf("  Match: %s (len_b1=%zu, len_spec=%zu, first_diff=%d) | Speedup: %.2fx (%.2f -> %.2f tok/s)\n",
                    exact ? "100% BIT-EXACT PASS!" : "MISMATCH!", gen_b1.size(), gen_sp.size(), first_diff,
                    s_b1 > 0 ? (s_sp / s_b1) : 0.0, s_b1, s_sp);
        if (!exact) return 2;
        gen = gen_sp;
    } else if (has_draft) {
        run_speculative(gen, toks_s);
    } else {
        run_pure_b1(gen, toks_s);
    }

    std::printf("GEN_IDS:");
    for (int32_t id : gen) std::printf(" %d", id);
    std::printf("\n");

    if (do_profile) {
        eng.profile_step(1);
        eng.profile_step(5);
        eng.profile_step(6);
        eng.profile_step(8);
    }
    if (do_bench_steps) {
        std::printf("\n=== Quma Real 40-Layer hipGraph Multi-Token Verify Step Benchmark (W4A8_G32) ===\n");
        int32_t dummy[16];
        int32_t top1[16];
        for (int N : {1, 5, 6, 8}) {
            eng.reset_state();
            for (int i = 0; i < N; ++i) dummy[i] = 100 + i;
            eng.forward_batch(dummy, N, true, top1, nullptr); // capture graph
            const int ITERS = 10;
            double io_ms_cold = 0.0, io_ms_warm = 0.0;
            auto b0 = std::chrono::steady_clock::now();
            for (int it = 0; it < ITERS; ++it) {
                // Use distinct tokens per iter to test REAL uncached PLE burst I/O!
                for (int i = 0; i < N; ++i) dummy[i] = 500 + it * 17 + i * 31;
                eng.forward_batch(dummy, N, true, top1, nullptr, &io_ms_cold);
            }
            double ms_cold = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - b0).count() / ITERS;
            auto b1 = std::chrono::steady_clock::now();
            for (int it = 0; it < ITERS; ++it) {
                for (int i = 0; i < N; ++i) dummy[i] = 500 + it * 17 + i * 31; // warm PLE cache
                eng.forward_batch(dummy, N, true, top1, nullptr, &io_ms_warm);
            }
            double ms_warm = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - b1).count() / ITERS;
            std::printf("  N=%d: cold=%6.2f ms (IO=%4.2f) | warm=%6.2f ms (IO=%4.2f) | @mean_len=4.2 -> %5.1f tok/s\n",
                        N, ms_cold, io_ms_cold / ITERS, ms_warm, io_ms_warm / ITERS, 4.2 / (ms_warm / 1000.0));
        }
    }
    return 0;
}
