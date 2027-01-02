// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma — Pure Bare-Metal Engine DLL (C ABI Implementation)
//
// Architectural boundary:
//   - Token-IDs in / token-IDs out ONLY. Zero tokenizer, chat template, JSON, or HTTP.
//   - Wraps Quma's exact HIP kernels (quma_kernels.cuh) and binary format (quma_format.h).
//   - Library-hardened:
//       * Zero std::exit() / abort() / uncaught exceptions crossing extern "C"
//       * Zero stdout/stderr noise when log_callback == NULL
//       * UTF-8 -> UTF-16 Windows file APIs (CreateFileW / _wfopen)
//       * hipStreamCaptureModeThreadLocal + per-engine mutex + lock-free async cancel
//       * Data-race-free TLS + mutex-guarded last_error (zero pre-lock engine writes)
//       * Automatic session invalidation on mid-flight GPU error (zero corrupt prefix reuse)
//       * Exact prefix reuse & pre-commit stop/cancel evaluation in speculative rounds

#define QUMA_BUILD_DLL 1
#include "quma_host.h"
#include "quma_capi.h"
#include "quma_kernels.cuh"
#include "quma_forward.cuh"
#include "quma_ple.h"
#include "quma_dflash2_lib.cuh"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdarg>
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
#include <memory>
#include <new>

// Verify deterministic zero-implicit-padding x64 C ABI struct sizes
static_assert(sizeof(QumaEngineConfig) == 96,  "QumaEngineConfig ABI size mismatch");
static_assert(sizeof(QumaEngineInfo)   == 240, "QumaEngineInfo ABI size mismatch");
static_assert(sizeof(QumaGenParams)    == 64,  "QumaGenParams ABI size mismatch");
static_assert(offsetof(QumaGenParams, presence_penalty) == QUMA_GEN_PARAMS_V1_0_SIZE,
              "QumaGenParams v1.0 prefix size mismatch");
static_assert(sizeof(QumaGenStats)     == 72,  "QumaGenStats ABI size mismatch");

static constexpr uint64_t QUMA_COMPILED_CAPS =
    QUMA_CAP_HIP_GRAPH     |
    QUMA_CAP_DFLASH2_CHAIN |
    QUMA_CAP_DFLASH2_TREE  |
    QUMA_CAP_PREFIX_REUSE  |
    QUMA_CAP_UTF8_PATHS    |
    QUMA_CAP_TEMP_TOP_P    |
    QUMA_CAP_ASYNC_CANCEL  |
    QUMA_CAP_SPEC_SAMPLING |
    QUMA_CAP_PENALTIES;

// Thread-local error message buffers (zero cross-thread races even on QUMA_ERR_BUSY / pre-lock errors)
static thread_local char g_tls_last_error[512] = "";
static thread_local char g_tls_err_snap[512]   = "";

static void make_rademacher_host(float * out, int K, uint32_t seed) {
    uint32_t s = seed;
    for (int i = 0; i < K; ++i) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        out[i] = (s & 1u) ? -1.0f : 1.0f;
    }
}

// 2. DLL-Safe Core Quma Engine (40-Layer Static HIP Engine)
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

    QumaW4         gdn_qkvz{}, gdn_out{};
    const half  * gdn_ba = nullptr;
    const float * gdn_conv1d = nullptr;
    const float * gdn_a = nullptr;
    const float * gdn_dt_bias = nullptr;
    const float * gdn_norm = nullptr;

    QumaW4         attn_qkv{}, attn_o{}, idx_qk{};
    const float * attn_q_norm = nullptr;
    const float * attn_k_norm = nullptr;
    const float * idx_q_norm = nullptr;
    const float * idx_k_norm = nullptr;

    QumaW4         ple_key{}, ple_value{};
    const float * ple_norm_key = nullptr;
    const float * ple_norm_query = nullptr;
    const float * ple_norm_conv = nullptr;
    const float * ple_conv1d = nullptr;

    const half    * router = nullptr;
    QumaW4          shexp_gu{}, shexp_dn{};
    const float   * shexp_gate = nullptr;
    const uint8_t * moe_gu = nullptr;
    const uint8_t * moe_dn = nullptr;
};

struct QumaEngineCore {
    QumaHeader hdr{};
    FILE * fp_model = nullptr;
    QumaReadMapping embd_mapping;
    const uint16_t * tok_embd_mmap = nullptr;
    uint64_t tok_embd_file_off = 0;
    QumaPleReader ple_reader;

    void * d_weights = nullptr;
    void * d_state   = nullptr;
    void * d_scratch = nullptr;
    hipStream_t stream = nullptr;

    const float * head_hc_norm = nullptr;
    QumaW4         head_hc_down{}, head_hc_up{};
    QumaW4         lm_head{};
    bool           lm_head_is_lm4 = false;
    bool           moe_dn_is_vq4d_s10 = false;
    QumaLayerWeights layers[40];

    uint32_t * d_lut125 = nullptr;
    float    * d_signs_in = nullptr;
    float    * d_signs_mid = nullptr;

    int max_ctx = 2048;
    int max_n   = 64;
    int kv_len  = 0;
    int32_t last_tok[2] = { -1, -1 };

    float * d_gdn_ssm[30]  = {};
    float * d_gdn_conv[30] = {};
    float * d_ple_conv     = nullptr;
    half  * d_kv_k[10]     = {};
    half  * d_kv_v[10]     = {};
    int gdn_idx[40] = {};
    int attn_idx[40] = {};
    size_t recurrent_state_bytes = 0;

    float    * d_embd = nullptr;
    float    * d_ple_emb = nullptr;
    float    * d_ple_key = nullptr;
    float    * d_ple_val = nullptr;
    float    * d_ple_gated = nullptr;
    float    * d_ple_cin = nullptr;
    float    * d_res_hc = nullptr;
    float    * d_xn = nullptr;
    float    * d_hc_lo = nullptr;
    float    * d_splitk_buf = nullptr;
    float    * d_hc_gate = nullptr;
    float    * d_hc_inj = nullptr;
    float    * d_hc_inj_part = nullptr;
    float    * d_mixed = nullptr;
    float    * d_qkvz = nullptr;
    float    * d_ba = nullptr;
    float    * d_conv_out = nullptr;
    float    * d_attn_tmp = nullptr;
    float    * d_attn_o = nullptr;
    float    * d_block_out = nullptr;
    float    * d_router_l = nullptr;
    float    * d_shexp_gu = nullptr;
    float    * d_shexp_m  = nullptr;
    float    * d_shexp_o  = nullptr;
    uint4    * d_xlo4 = nullptr;
    uint4    * d_xhi4 = nullptr;
    float2   * d_xds  = nullptr;
    int32_t  * d_xq8  = nullptr;
    float    * d_xsc  = nullptr;
    float    * d_hmid = nullptr;
    int32_t  * d_hq8p = nullptr;
    float    * d_hsc  = nullptr;
    int32_t  * d_n_uniq = nullptr;
    int32_t  * d_ue = nullptr, * d_uo = nullptr, * d_uc = nullptr, * d_pt = nullptr, * d_tpid = nullptr;
    float    * d_pw = nullptr;
    float    * d_moe_pairs = nullptr;
    float      moe_gu_scale = 1.063f;
    float      moe_dn_scale = 1.042f;
    int32_t  * d_pos = nullptr;
    int32_t  * d_kv_len = nullptr;
    uint64_t * d_tmask = nullptr;
    int32_t  * d_parent = nullptr;
    int32_t  * d_dfs_ops = nullptr;
    int32_t  * d_dfs_n_ops = nullptr;
    int32_t  * d_path = nullptr;
    float    * d_tap_feats = nullptr;
    float    * d_gdn_qkv_save_all  = nullptr;
    float    * d_gdn_conv_save_all = nullptr;
    float    * d_gdn_ba_save_all   = nullptr;
    float    * d_gdn_ab_all30      = nullptr;
    float    * d_gdn_qkv_save[30]  = {};
    float    * d_gdn_conv_save[30] = {};
    float    * d_gdn_ba_save[30]   = {};
    float    * d_logits = nullptr;
    int32_t  * d_top1 = nullptr;
    float    * d_top1_v = nullptr;
    static constexpr int PEN_CHUNK_CAP = 16384;
    float    * d_top128_val      = nullptr;
    int32_t  * d_top128_id       = nullptr;
    float    * d_raw_tree_logits = nullptr;
    int32_t  * d_tree_toks       = nullptr;
    int32_t  * d_pen_ids         = nullptr;
    int32_t  * d_pen_cnts        = nullptr;

    QumaGfx11Plan plan;
    bool use_graph = true;
    bool tap_enabled = false;
    hipGraphExec_t graph_exec[17] = {};
    hipGraphExec_t prefill64_graph_exec = nullptr;
    hipGraphExec_t tree_graph_exec[17] = {};
    hipGraphExec_t tree_graph_exec_s2[9] = {};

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

    char     gpu_name[128] = {};
    char     gpu_arch[32]  = {};
    int32_t  gpu_cu_count  = 0;
    uint64_t vram_total    = 0;
    int      device_id     = 0;

    QumaStatus bind_device(std::string & err_out) const {
        hipError_t e = hipSetDevice(device_id);
        if (e != hipSuccess) return quma_hip_err(e, "hipSetDevice", err_out);
        return QUMA_OK;
    }

    QumaStatus init(const char * quma_path, const char * ple_gguf_path, int requested_device_id,
                    int ctx, int n_max, const QumaLogger & logger, std::string & err_out) {
        max_ctx = ctx;
        max_n   = n_max;

        int dev_cnt = 0;
        hipError_t e = hipGetDeviceCount(&dev_cnt);
        if (e != hipSuccess || dev_cnt <= 0) {
            return quma_hip_err(e != hipSuccess ? e : hipErrorNoDevice, "hipGetDeviceCount", err_out);
        }
        int chosen_dev = requested_device_id;
        if (chosen_dev == QUMA_DEVICE_AUTO) {
            chosen_dev = 0;
            int rdna2_dev = -1;
            for (int d = 0; d < dev_cnt; ++d) {
                hipDeviceProp_t dp{};
                if (hipGetDeviceProperties(&dp, d) == hipSuccess) {
                    if (std::strncmp(dp.gcnArchName, "gfx11", 5) == 0) {
                        chosen_dev = d;
                        rdna2_dev = -1;
                        break;
                    }
                    if (rdna2_dev < 0 && std::strncmp(dp.gcnArchName, "gfx1036", 7) == 0) {
                        rdna2_dev = d;
                    }
                }
            }
            if (rdna2_dev >= 0) chosen_dev = rdna2_dev;
        } else if (chosen_dev < 0 || chosen_dev >= dev_cnt) {
            err_out = "Invalid HIP device_id";
            return QUMA_ERR_INVALID_ARG;
        }
        device_id = chosen_dev;
        if ((e = hipSetDevice(device_id)) != hipSuccess) return quma_hip_err(e, "hipSetDevice", err_out);
        if ((e = hipStreamCreate(&stream)) != hipSuccess) return quma_hip_err(e, "hipStreamCreate", err_out);

        QumaFilePath model_path;
        if (!model_path.assign(quma_path)) {
            err_out = "Invalid UTF-8 model_path";
            return QUMA_ERR_INVALID_ARG;
        }
        fp_model = model_path.open_stream();
        if (!fp_model) {
            err_out = std::string("Cannot open .quma model file: ") + quma_path;
            return QUMA_ERR_IO;
        }
        if (quma_file_seek(fp_model, 0, SEEK_END) != 0) {
            err_out = "Failed to seek .quma file";
            return QUMA_ERR_IO;
        }
        int64_t fsz64 = quma_file_tell(fp_model);
        if (fsz64 < (int64_t) sizeof(QumaHeader)) {
            err_out = "Truncated .quma file (smaller than 512-byte header)";
            return QUMA_ERR_INVALID_FORMAT;
        }
        const uint64_t model_file_size = (uint64_t) fsz64;
        quma_file_seek(fp_model, 0, SEEK_SET);

        if (std::fread(&hdr, sizeof(QumaHeader), 1, fp_model) != 1 || hdr.magic != QUMA_MAGIC) {
            err_out = "Invalid .quma magic or unreadable header";
            return QUMA_ERR_INVALID_FORMAT;
        }
        if (hdr.version != QUMA_VERSION) {
            err_out = "Unsupported .quma format version (expected version 1)";
            return QUMA_ERR_UNSUPPORTED;
        }
        if (hdr.moe_mode != QUMA_MOE_MIXED_4A_BASE5 && hdr.moe_mode != QUMA_MOE_MIXED_4A_VQ4DS10) {
            err_out = "Unsupported .quma moe_mode (expected QUMA_MOE_MIXED_4A_BASE5=0 or QUMA_MOE_MIXED_4A_VQ4DS10=2)";
            return QUMA_ERR_UNSUPPORTED;
        }
        moe_dn_is_vq4d_s10 = (hdr.moe_mode == QUMA_MOE_MIXED_4A_VQ4DS10);
        if (hdr.n_layers != 40 || hdr.d_model != 2048 || hdr.vocab_size == 0 || hdr.vocab_size > 248320 ||
            hdr.n_experts != 256 || hdr.top_k != 8 ||
            hdr.moe_inter != 512 || hdr.shexp_inter != 512 ||
            hdr.hc_count != 4 || hdr.hc_lowrank != 256 ||
            hdr.n_q_heads != 16 || hdr.n_kv_heads != 2 || hdr.head_dim != 256 || hdr.rope_dims != 64 ||
            hdr.gdn_k_heads != 16 || hdr.gdn_v_heads != 32 || hdr.gdn_head_dim != 128 || hdr.conv_k != 4 ||
            hdr.ple_layer != 1 || hdr.ple_ngram != 3 || hdr.ple_heads_per_ng != 8 || hdr.ple_conv_k != 4 ||
            hdr.n_tensors == 0 || hdr.n_tensors > 100000) {
            err_out = "Unsupported Qwen4 architecture dimensions in .quma header";
            return QUMA_ERR_UNSUPPORTED;
        }
        for (int g = 0; g < 16; ++g) {
            if (hdr.ple_vocab_sizes[g] == 0) {
                err_out = "Invalid zero ple_vocab_sizes entry in .quma header";
                return QUMA_ERR_INVALID_FORMAT;
            }
        }
        if (hdr.dir_off > model_file_size ||
            (uint64_t) hdr.n_tensors * sizeof(QumaTensorDesc) > model_file_size - hdr.dir_off ||
            hdr.gpu_arena_bytes == 0 ||
            hdr.gpu_arena_off > model_file_size ||
            hdr.gpu_arena_bytes > model_file_size - hdr.gpu_arena_off) {
            err_out = "Corrupted .quma directory or GPU arena bounds exceed file size";
            return QUMA_ERR_INVALID_FORMAT;
        }

        std::vector<QumaTensorDesc> descs(hdr.n_tensors);
        if (quma_file_seek(fp_model, (int64_t) hdr.dir_off, SEEK_SET) != 0 ||
            std::fread(descs.data(), sizeof(QumaTensorDesc), hdr.n_tensors, fp_model) != hdr.n_tensors) {
            err_out = "Failed to read .quma tensor directory";
            return QUMA_ERR_IO;
        }

        int wgp = 0;
        (void) hipDeviceGetAttribute(&wgp, hipDeviceAttributeMultiprocessorCount, device_id);
        hipDeviceProp_t prop{};
        (void) hipGetDeviceProperties(&prop, device_id);
        plan = QumaGfx11Plan::for_device(prop.gcnArchName, wgp);
        std::snprintf(gpu_name, sizeof(gpu_name), "%s", prop.name);
        std::snprintf(gpu_arch, sizeof(gpu_arch), "%s", prop.gcnArchName);
        gpu_cu_count = wgp * 2;
        size_t free_b = 0, tot_b = 0;
        (void) hipMemGetInfo(&free_b, &tot_b);
        vram_total = (uint64_t) tot_b;

        logger.logf(QUMA_LOG_INFO, "[Quma] Device: %s (%s, %d CUs) | VRAM Free: %.2f / %.2f GiB",
                    gpu_name, gpu_arch, gpu_cu_count, free_b / 1073741824.0, tot_b / 1073741824.0);
        logger.logf(QUMA_LOG_INFO, "[Quma] Loading %s (GPU Arena=%.3f GiB, %u tensors)...",
                    quma_path, hdr.gpu_arena_bytes / 1073741824.0, hdr.n_tensors);

        // NOTE (8G UMA rule): Do NOT pre-reject if free_b < gpu_arena_bytes; WDDM transparently
        // spills ~1.6 GiB into shared system RAM. Attempt hipMalloc directly and report OOM on failure.
        auto t0 = std::chrono::steady_clock::now();
        if ((e = hipMalloc(&d_weights, hdr.gpu_arena_bytes)) != hipSuccess) {
            return quma_hip_err(e, "hipMalloc d_weights", err_out);
        }
        if (quma_file_seek(fp_model, (int64_t) hdr.gpu_arena_off, SEEK_SET) != 0) {
            err_out = "Seek to .quma GPU arena failed";
            return QUMA_ERR_IO;
        }
        constexpr size_t CHUNK = 64ULL * 1024 * 1024;
        std::vector<uint8_t> buf(CHUNK);
        size_t rem = (size_t) hdr.gpu_arena_bytes, off = 0;
        while (rem > 0) {
            size_t rd = rem < CHUNK ? rem : CHUNK;
            if (std::fread(buf.data(), 1, rd, fp_model) != rd) {
                err_out = "Short read while streaming .quma GPU arena";
                return QUMA_ERR_IO;
            }
            if ((e = hipMemcpy((uint8_t *) d_weights + off, buf.data(), rd, hipMemcpyHostToDevice)) != hipSuccess) {
                return quma_hip_err(e, "hipMemcpy stream GPU arena", err_out);
            }
            off += rd; rem -= rd;
        }
        std::vector<uint8_t>().swap(buf);
        double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        logger.logf(QUMA_LOG_INFO, "[Quma] Loaded %.3f GiB GPU arena in %.2f s (%.2f GB/s)",
                    hdr.gpu_arena_bytes / 1073741824.0, load_s,
                    load_s > 0.0 ? ((hdr.gpu_arena_bytes / 1e9) / load_s) : 0.0);

        std::unordered_map<std::string, QumaTensorDesc> dmap;
        dmap.reserve(descs.size() * 2);
        for (const auto & d : descs) {
            char nbuf[65];
            std::memcpy(nbuf, d.name, 64);
            nbuf[64] = '\0';
            dmap[std::string(nbuf)] = d;
        }

        QumaStatus td_err = QUMA_OK;
        auto td_fail = [&]() -> QumaStatus { return td_err != QUMA_OK ? td_err : QUMA_ERR_INVALID_FORMAT; };
        auto get_ptr = [&](const std::string & nm, const void *& out_p) -> bool {
            auto it = dmap.find(nm);
            if (it == dmap.end()) { td_err = QUMA_ERR_INVALID_FORMAT; err_out = "Missing .quma tensor: " + nm; return false; }
            const auto & td = it->second;
            if (td.offset > hdr.gpu_arena_bytes || td.nbytes > hdr.gpu_arena_bytes - td.offset) {
                td_err = QUMA_ERR_INVALID_FORMAT;
                err_out = "Out-of-bounds .quma tensor: " + nm;
                return false;
            }
            out_p = (const uint8_t *) d_weights + td.offset;
            return true;
        };
        auto get_ptr_typed = [&](const std::string & nm, uint32_t expected_dtype, const void *& out_p) -> bool {
            auto it = dmap.find(nm);
            if (it == dmap.end()) { td_err = QUMA_ERR_INVALID_FORMAT; err_out = "Missing .quma tensor: " + nm; return false; }
            const auto & td = it->second;
            if (td.offset > hdr.gpu_arena_bytes || td.nbytes > hdr.gpu_arena_bytes - td.offset) {
                td_err = QUMA_ERR_INVALID_FORMAT;
                err_out = "Out-of-bounds .quma tensor: " + nm;
                return false;
            }
            if (td.dtype != expected_dtype) {
                td_err = QUMA_ERR_UNSUPPORTED;
                err_out = "Unsupported .quma tensor dtype for " + nm +
                          " (got " + std::to_string(td.dtype) + ", expected " + std::to_string(expected_dtype) + ")";
                return false;
            }
            out_p = (const uint8_t *) d_weights + td.offset;
            return true;
        };
        auto get_w4 = [&](const std::string & nm, QumaW4 & out_w) -> bool {
            auto it = dmap.find(nm);
            if (it == dmap.end()) { td_err = QUMA_ERR_INVALID_FORMAT; err_out = "Missing .quma tensor: " + nm; return false; }
            const auto & td = it->second;
            if (td.offset > hdr.gpu_arena_bytes || td.nbytes > hdr.gpu_arena_bytes - td.offset || td.scales_off > td.nbytes) {
                td_err = QUMA_ERR_INVALID_FORMAT;
                err_out = "Out-of-bounds .quma W4 tensor: " + nm;
                return false;
            }
            if (td.dtype != QUMA_W4A8_G32_SOA) {
                td_err = QUMA_ERR_UNSUPPORTED;
                err_out = "Unsupported .quma W4 tensor dtype for " + nm +
                          " (got " + std::to_string(td.dtype) + ", expected QUMA_W4A8_G32_SOA=11)";
                return false;
            }
            out_w = { (const uint8_t *) d_weights + td.offset, td.scales_off };
            return true;
        };

        auto it_emb = dmap.find("tok_embd");
        if (it_emb == dmap.end()) {
            err_out = "Missing .quma tensor: tok_embd";
            return QUMA_ERR_INVALID_FORMAT;
        }
        tok_embd_file_off = hdr.cpu_arena_off + it_emb->second.offset;
        const uint64_t tok_embd_bytes = (uint64_t) hdr.vocab_size * 2048ULL * 2ULL;
        if (tok_embd_file_off > model_file_size || tok_embd_bytes > model_file_size - tok_embd_file_off) {
            err_out = "Out-of-bounds tok_embd slice in .quma file";
            return QUMA_ERR_INVALID_FORMAT;
        }

        tok_embd_mmap = reinterpret_cast<const uint16_t *>(
            embd_mapping.map(fp_model, tok_embd_file_off, tok_embd_bytes));
        if (tok_embd_mmap) {
            std::fclose(fp_model);
            fp_model = nullptr;
            logger.logf(QUMA_LOG_INFO, "[Quma] Mapped CPU tok_embd view (%.3f GiB read-only, 0 commit)",
                        tok_embd_bytes / 1073741824.0);
        }

        const void * tmp_p = nullptr;
        if (!get_ptr("head.hc_norm", tmp_p)) return td_fail();
        head_hc_norm = (const float *) tmp_p;
        if (!get_w4("head.hc_down", head_hc_down) ||
            !get_w4("head.hc_up",   head_hc_up)) return td_fail();
        {
            auto it_lm = dmap.find("lm_head");
            if (it_lm == dmap.end()) { err_out = "Missing .quma tensor: lm_head"; return QUMA_ERR_INVALID_FORMAT; }
            const auto & td = it_lm->second;
            if (td.offset > hdr.gpu_arena_bytes || td.nbytes > hdr.gpu_arena_bytes - td.offset || td.scales_off > td.nbytes) {
                err_out = "Out-of-bounds .quma tensor: lm_head";
                return QUMA_ERR_INVALID_FORMAT;
            }
            if (td.dtype == QUMA_LM4_G32_SOA) {
                lm_head_is_lm4 = true;
            } else if (td.dtype == QUMA_W4A8_G32_SOA) {
                lm_head_is_lm4 = false;
            } else {
                err_out = "Unsupported .quma lm_head dtype (expected W4A8_G32=11 or LM4_G32=23)";
                return QUMA_ERR_UNSUPPORTED;
            }
            lm_head = { (const uint8_t *) d_weights + td.offset, td.scales_off };
        }
        const uint32_t expected_dn_dtype = moe_dn_is_vq4d_s10 ? QUMA_VQ4D_S10_G256_SOA : QUMA_BASE5_L125_G256_SOA;

        int g_cnt = 0, a_cnt = 0;
        for (int L = 0; L < 40; ++L) {
            auto & lw = layers[L];
            std::string p = "L" + std::to_string(L) + ".";
            lw.is_full_attn = ((L + 1) % 4 == 0);
            lw.has_ple      = (L == (int) hdr.ple_layer);
            if (!get_ptr(p + "hc_attn_norm", tmp_p)) return td_fail(); lw.hc_attn_norm = (const float *) tmp_p;
            if (!get_w4 (p + "hc_attn_down", lw.hc_attn_down)) return td_fail();
            if (!get_w4 (p + "hc_attn_up",   lw.hc_attn_up))   return td_fail();
            if (!get_ptr(p + "hc_attn_inject", tmp_p)) return td_fail(); lw.hc_attn_inject = (const half *) tmp_p;
            if (!get_ptr(p + "hc_ffn_norm", tmp_p)) return td_fail(); lw.hc_ffn_norm = (const float *) tmp_p;
            if (!get_w4 (p + "hc_ffn_down", lw.hc_ffn_down)) return td_fail();
            if (!get_w4 (p + "hc_ffn_up",   lw.hc_ffn_up))   return td_fail();
            if (!get_ptr(p + "hc_ffn_inject", tmp_p)) return td_fail(); lw.hc_ffn_inject = (const half *) tmp_p;

            if (!lw.is_full_attn) {
                gdn_idx[L] = g_cnt++; attn_idx[L] = -1;
                if (!get_w4 (p + "gdn_qkvz", lw.gdn_qkvz)) return td_fail();
                if (!get_ptr(p + "gdn_ba", tmp_p)) return td_fail(); lw.gdn_ba = (const half *) tmp_p;
                if (!get_ptr(p + "gdn_conv1d", tmp_p)) return td_fail(); lw.gdn_conv1d = (const float *) tmp_p;
                if (!get_ptr(p + "gdn_a", tmp_p)) return td_fail(); lw.gdn_a = (const float *) tmp_p;
                if (!get_ptr(p + "gdn_dt_bias", tmp_p)) return td_fail(); lw.gdn_dt_bias = (const float *) tmp_p;
                if (!get_ptr(p + "gdn_norm", tmp_p)) return td_fail(); lw.gdn_norm = (const float *) tmp_p;
                if (!get_w4 (p + "gdn_out", lw.gdn_out)) return td_fail();
            } else {
                attn_idx[L] = a_cnt++; gdn_idx[L] = -1;
                if (!get_w4 (p + "attn_qkv", lw.attn_qkv)) return td_fail();
                if (!get_ptr(p + "attn_q_norm", tmp_p)) return td_fail(); lw.attn_q_norm = (const float *) tmp_p;
                if (!get_ptr(p + "attn_k_norm", tmp_p)) return td_fail(); lw.attn_k_norm = (const float *) tmp_p;
                if (!get_w4 (p + "attn_o", lw.attn_o)) return td_fail();
                if (!get_w4 (p + "idx_qk", lw.idx_qk)) return td_fail();
                if (!get_ptr(p + "idx_q_norm", tmp_p)) return td_fail(); lw.idx_q_norm = (const float *) tmp_p;
                if (!get_ptr(p + "idx_k_norm", tmp_p)) return td_fail(); lw.idx_k_norm = (const float *) tmp_p;
            }
            if (lw.has_ple) {
                if (!get_w4 (p + "ple_key", lw.ple_key)) return td_fail();
                if (!get_w4 (p + "ple_value", lw.ple_value)) return td_fail();
                if (!get_ptr(p + "ple_norm_key", tmp_p)) return td_fail(); lw.ple_norm_key = (const float *) tmp_p;
                if (!get_ptr(p + "ple_norm_query", tmp_p)) return td_fail(); lw.ple_norm_query = (const float *) tmp_p;
                if (!get_ptr(p + "ple_norm_conv", tmp_p)) return td_fail(); lw.ple_norm_conv = (const float *) tmp_p;
                if (!get_ptr(p + "ple_conv1d", tmp_p)) return td_fail(); lw.ple_conv1d = (const float *) tmp_p;
            }
            if (!get_ptr(p + "router", tmp_p)) return td_fail(); lw.router = (const half *) tmp_p;
            if (!get_w4 (p + "shexp_gu", lw.shexp_gu)) return td_fail();
            if (!get_w4 (p + "shexp_dn", lw.shexp_dn)) return td_fail();
            if (!get_ptr(p + "shexp_gate", tmp_p)) return td_fail(); lw.shexp_gate = (const float *) tmp_p;
            if (!get_ptr_typed(p + "moe_gu", QUMA_VPERM_2B_G256_SOA, tmp_p)) return td_fail(); lw.moe_gu = (const uint8_t *) tmp_p;
            if (!get_ptr_typed(p + "moe_dn", expected_dn_dtype, tmp_p)) return td_fail(); lw.moe_dn = (const uint8_t *) tmp_p;
        }
        logger.logf(QUMA_LOG_INFO, "[Quma] Weight format: MoE_DN=%s, LM_HEAD=%s",
                    moe_dn_is_vq4d_s10 ? "VQ4D-S10(4+1)" : "Base-5(LUT125)",
                    lm_head_is_lm4 ? "LM4_i8" : "W4A8_G32");

        if (ple_gguf_path && ple_gguf_path[0]) {
            QumaStatus ps = ple_reader.open(ple_gguf_path, hdr, err_out);
            if (ps != QUMA_OK) return ps;
            logger.logf(QUMA_LOG_INFO, "[Quma] Lazy PLE %s reader opened (%llu rows)",
                        ple_reader.format_name(), (unsigned long long) ple_reader.n_rows);
        }

        const size_t ssm_b  = 30ULL * 32 * 128 * 128 * 4;
        const size_t conv_b = 30ULL * 3 * 8192 * 4;
        const size_t pconv_b= 9ULL * 8192 * 4;
        const size_t kv_one = (size_t) max_ctx * 2 * 256 * 2;
        const size_t kv_b   = 10ULL * 2 * kv_one;
        const size_t state_total = ssm_b + conv_b + pconv_b + kv_b + 65536;
        if ((e = hipMalloc(&d_state, state_total)) != hipSuccess) {
            if (e == hipErrorMemoryAllocation) {
                size_t fb = 0, tb = 0; (void) hipMemGetInfo(&fb, &tb);
                const double kv_mib  = kv_b / 1048576.0;
                const double est_gib = (hdr.gpu_arena_bytes + state_total + 46ULL * 1024 * 1024) / 1073741824.0;
                int32_t sug_ctx = 2048;
                const size_t fixed_overhead = ssm_b + conv_b + pconv_b + 65536 + 64ULL * 1024 * 1024;
                if (fb > fixed_overhead) {
                    const size_t avail_kv = fb - fixed_overhead;
                    const int32_t raw_ctx = (int32_t)(avail_kv / (10ULL * 2 * 2 * 256 * 2));
                    sug_ctx = std::max(2048, (raw_ctx / 1024) * 1024);
                    if (sug_ctx >= max_ctx) sug_ctx = std::max(2048, max_ctx / 2);
                }
                char msg[512];
                std::snprintf(msg, sizeof(msg),
                    "Out of GPU memory allocating KV state for ctx_len=%d (KV=%.1f MiB, State=%.1f MiB, "
                    "Target+State=%.2f GiB, VRAM Free=%.2f / %.2f GiB); try lowering --ctx (e.g. --ctx %d)",
                    max_ctx, kv_mib, state_total / 1048576.0, est_gib,
                    fb / 1073741824.0, tb / 1073741824.0, sug_ctx);
                err_out = msg;
                return QUMA_ERR_OUT_OF_MEMORY;
            }
            return quma_hip_err(e, "hipMalloc d_state", err_out);
        }
        if ((e = hipMemset(d_state, 0, state_total)) != hipSuccess) return quma_hip_err(e, "hipMemset d_state", err_out);
        uint8_t * stp = (uint8_t *) d_state;
        auto st_alloc = [&](size_t bytes) -> void * {
            void * p = stp; stp += (bytes + 255) & ~(size_t) 255; return p;
        };
        for (int i = 0; i < 30; ++i) d_gdn_ssm[i]  = (float *) st_alloc(32ULL * 128 * 128 * 4);
        for (int i = 0; i < 30; ++i) d_gdn_conv[i] = (float *) st_alloc(3ULL * 8192 * 4);
        d_ple_conv = (float *) st_alloc(9ULL * 8192 * 4);
        recurrent_state_bytes = (size_t)(stp - (uint8_t *) d_state);
        for (int i = 0; i < 10; ++i) d_kv_k[i] = (half *) st_alloc(kv_one);
        for (int i = 0; i < 10; ++i) d_kv_v[i] = (half *) st_alloc(kv_one);

        const size_t scratch_total = 46ULL * 1024 * 1024;
        if ((e = hipMalloc(&d_scratch, scratch_total)) != hipSuccess) return quma_hip_err(e, "hipMalloc d_scratch", err_out);
        uint8_t * scp = (uint8_t *) d_scratch;
        bool sc_overflow = false;
        auto sc_alloc = [&](size_t bytes) -> void * {
            void * p = scp; scp += (bytes + 255) & ~(size_t) 255;
            if ((size_t)(scp - (uint8_t *) d_scratch) > scratch_total) sc_overflow = true;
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
        // 1.00 MiB exact fit for BOTH hc_down (16 * 64 * 256 * 4) AND shexp_gu (4 * 64 * 1024 * 4)!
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
        d_logits            = (float   *) sc_alloc(8ULL * 248320 * 4);
        d_top1              = (int32_t *) sc_alloc((size_t) max_n * 4);
        d_top1_v            = (float   *) sc_alloc((size_t) max_n * 4);
        d_top128_val        = (float   *) sc_alloc(8ULL * 128 * 4);
        d_top128_id         = (int32_t *) sc_alloc(8ULL * 128 * 4);
        d_raw_tree_logits   = (float   *) sc_alloc(8ULL * 8 * 4);
        d_tree_toks         = (int32_t *) sc_alloc(16ULL * 4);
        d_pen_ids           = (int32_t *) sc_alloc((size_t) PEN_CHUNK_CAP * 4);
        d_pen_cnts          = (int32_t *) sc_alloc((size_t) PEN_CHUNK_CAP * 4);
        // Safe non-overlapping aliases (Layer-1 PLE runs before GDN/Attn; MoE runs before lm_head/GQA!)
        d_ple_key   = d_qkvz;
        d_ple_val   = d_block_out;
        d_ple_gated = d_conv_out;
        d_moe_pairs = d_logits;
        if (sc_overflow) {
            err_out = "Engine scratch arena overflow";
            return QUMA_ERR_INTERNAL;
        }
        for (int gi = 0; gi < 30; ++gi) {
            d_gdn_qkv_save[gi]  = d_gdn_qkv_save_all  + (size_t) gi * (8ULL * 8192);
            d_gdn_conv_save[gi] = d_gdn_conv_save_all + (size_t) gi * (8ULL * 8192);
            d_gdn_ba_save[gi]   = d_gdn_ba_save_all   + (size_t) gi * (8ULL * 64);
        }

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
        if ((e = hipMemcpy(d_lut125,    h_lut,        sizeof(h_lut), hipMemcpyHostToDevice)) != hipSuccess) return quma_hip_err(e, "lut", err_out);
        if ((e = hipMemcpy(d_signs_in,  s_in.data(),  2048 * 4,      hipMemcpyHostToDevice)) != hipSuccess) return quma_hip_err(e, "sin", err_out);
        if ((e = hipMemcpy(d_signs_mid, s_mid.data(), 512 * 4,       hipMemcpyHostToDevice)) != hipSuccess) return quma_hip_err(e, "smid", err_out);

        if ((e = hipHostMalloc(&h_embd_pin,  (size_t) max_n * 2048 * 4, hipHostMallocDefault)) != hipSuccess) return quma_hip_err(e, "pin embd", err_out);
        if ((e = hipHostMalloc(&h_ple_pin,   (size_t) max_n * 2048 * 4, hipHostMallocDefault)) != hipSuccess) return quma_hip_err(e, "pin ple", err_out);
        if ((e = hipHostMalloc(&h_pos_pin,   (size_t) max_n * 4,        hipHostMallocDefault)) != hipSuccess) return quma_hip_err(e, "pin pos", err_out);
        if ((e = hipHostMalloc(&h_kv_pin,    16,                        hipHostMallocDefault)) != hipSuccess) return quma_hip_err(e, "pin kv", err_out);
        if ((e = hipHostMalloc(&h_top1_pin,  (size_t) max_n * 4,        hipHostMallocDefault)) != hipSuccess) return quma_hip_err(e, "pin top1", err_out);
        if ((e = hipHostMalloc(&h_tmask_pin, (size_t) max_n * 8,        hipHostMallocDefault)) != hipSuccess) return quma_hip_err(e, "pin tmask", err_out);
        if ((e = hipHostMalloc(&h_par_pin,   (size_t) max_n * 4,        hipHostMallocDefault)) != hipSuccess) return quma_hip_err(e, "pin par", err_out);
        if ((e = hipHostMalloc(&h_dfs_pin,        36 * 4,                        hipHostMallocDefault)) != hipSuccess) return quma_hip_err(e, "pin dfs", err_out);
        if ((e = hipHostMalloc(&h_path_pin,       16 * 4,                        hipHostMallocDefault)) != hipSuccess) return quma_hip_err(e, "pin path", err_out);
        if ((e = hipHostMalloc(&h_top128_val_pin, 8ULL * 128 * 4,                hipHostMallocDefault)) != hipSuccess) return quma_hip_err(e, "pin top128 val", err_out);
        if ((e = hipHostMalloc(&h_top128_id_pin,  8ULL * 128 * 4,                hipHostMallocDefault)) != hipSuccess) return quma_hip_err(e, "pin top128 id", err_out);
        if ((e = hipHostMalloc(&h_raw_tree_pin,   8ULL * 8 * 4,                  hipHostMallocDefault)) != hipSuccess) return quma_hip_err(e, "pin raw tree", err_out);
        if ((e = hipHostMalloc(&h_tree_toks_pin,  16ULL * 4,                     hipHostMallocDefault)) != hipSuccess) return quma_hip_err(e, "pin tree toks", err_out);
        if ((e = hipHostMalloc(&h_pen_ids_pin,    (size_t) PEN_CHUNK_CAP * 4,    hipHostMallocDefault)) != hipSuccess) return quma_hip_err(e, "pin pen ids", err_out);
        if ((e = hipHostMalloc(&h_pen_cnts_pin,   (size_t) PEN_CHUNK_CAP * 4,    hipHostMallocDefault)) != hipSuccess) return quma_hip_err(e, "pin pen cnts", err_out);

        (void) hipMemGetInfo(&free_b, &tot_b);
        logger.logf(QUMA_LOG_INFO, "[Quma] Engine ready | VRAM Free=%.2f GiB (State=%.1f MiB, Scratch=%.1f MiB)",
                    free_b / 1073741824.0, state_total / 1048576.0, scratch_total / 1048576.0);
        return QUMA_OK;
    }

    QumaStatus reset_state(std::string & err_out) {
        hipError_t e = hipMemsetAsync(d_state, 0, recurrent_state_bytes, stream);
        if (e != hipSuccess) return quma_hip_err(e, "reset_state hipMemsetAsync", err_out);
        kv_len = 0;
        last_tok[0] = -1;
        last_tok[1] = -1;
        return QUMA_OK;
    }

    inline void read_tok_embd_row(int32_t tok, float * dst_2048) {
        if (tok < 0 || (uint32_t) tok >= hdr.vocab_size) {
            std::memset(dst_2048, 0, 2048 * sizeof(float));
            return;
        }
        if (tok_embd_mmap) {
            const uint16_t * row_f16 = tok_embd_mmap + (size_t) tok * 2048ULL;
            quma_unpack_f16_to_f32(row_f16, dst_2048, 2048);
        } else if (fp_model) {
            uint16_t row_f16[2048];
            quma_file_seek(fp_model, (int64_t)(tok_embd_file_off + (uint64_t) tok * 2048ULL * 2ULL), SEEK_SET);
            if (std::fread(row_f16, 2, 2048, fp_model) != 2048) {
                std::memset(dst_2048, 0, 2048 * sizeof(float));
                return;
            }
            quma_unpack_f16_to_f32(row_f16, dst_2048, 2048);
        } else {
            std::memset(dst_2048, 0, 2048 * sizeof(float));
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

    QumaStatus verify_tree(const QumaDraftTree & tree, int32_t * out_top1, std::string & err_out) {
        const int N = tree.N;
        if (N < 1 || N > 8) { err_out = "verify_tree: N out of [1..8]"; return QUMA_ERR_INTERNAL; }
        if (kv_len + N > max_ctx) { err_out = "verify_tree: KV overflow"; return QUMA_ERR_CONTEXT_OVERFLOW; }

        prefetch_tok_embd_rows(tree.tokens, N);
        if (!ple_reader.read_batch_ple(hdr, tree.tokens, N, last_tok[0], last_tok[1], h_ple_pin, tree.parent)) {
            err_out = "PLE: row read failed"; return QUMA_ERR_IO;
        }
        for (int t = 0; t < N; ++t) {
            h_pos_pin[t]   = kv_len + tree.depth[t];
            h_par_pin[t]   = tree.parent[t];
            h_tmask_pin[t] = tree.mask[t];
            read_tok_embd_row(tree.tokens[t], h_embd_pin + (size_t) t * 2048);
        }

        h_kv_pin[0] = kv_len;
        std::memcpy(h_dfs_pin, tree.dfs_ops, (size_t) tree.dfs_n_ops * 4);
        h_dfs_pin[32] = tree.dfs_n_ops;

        hipError_t e;
        if ((e = hipMemcpyAsync(d_embd,      h_embd_pin,  (size_t) N * 2048 * 4, hipMemcpyHostToDevice, stream)) != hipSuccess) return quma_hip_err(e, "verify embd", err_out);
        if ((e = hipMemcpyAsync(d_ple_emb,   h_ple_pin,   (size_t) N * 2048 * 4, hipMemcpyHostToDevice, stream)) != hipSuccess) return quma_hip_err(e, "verify ple", err_out);
        if ((e = hipMemcpyAsync(d_pos,       h_pos_pin,   (size_t) N * 4,        hipMemcpyHostToDevice, stream)) != hipSuccess) return quma_hip_err(e, "verify pos", err_out);
        if ((e = hipMemcpyAsync(d_parent,    h_par_pin,   (size_t) N * 4,        hipMemcpyHostToDevice, stream)) != hipSuccess) return quma_hip_err(e, "verify par", err_out);
        if ((e = hipMemcpyAsync(d_tmask,     h_tmask_pin, (size_t) N * 8,        hipMemcpyHostToDevice, stream)) != hipSuccess) return quma_hip_err(e, "verify tmask", err_out);
        if ((e = hipMemcpyAsync(d_dfs_ops,   h_dfs_pin,   (size_t) tree.dfs_n_ops * 4, hipMemcpyHostToDevice, stream)) != hipSuccess) return quma_hip_err(e, "verify dfs", err_out);
        if ((e = hipMemcpyAsync(d_dfs_n_ops, h_dfs_pin + 32, 4,                  hipMemcpyHostToDevice, stream)) != hipSuccess) return quma_hip_err(e, "verify dfsn", err_out);
        if ((e = hipMemcpyAsync(d_kv_len,    h_kv_pin,    4,                     hipMemcpyHostToDevice, stream)) != hipSuccess) return quma_hip_err(e, "verify kvlen", err_out);

        const bool two_slot = (tree.max_stack_used >= 2);
        const bool need_full_logits = (out_top1 == nullptr);
        const bool split_tree_graph = use_graph && plan.rdna2_610m;
        if (use_graph) {
            hipGraphExec_t & tg = two_slot ? tree_graph_exec_s2[N] : tree_graph_exec[N];
            if (tg == nullptr) {
                hipGraph_t g = nullptr;
                if ((e = hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal)) != hipSuccess) return quma_hip_err(e, "begin cap tree", err_out);
                if (split_tree_graph) quma_gfx11::enqueue_40L_layers(*this, N, true, two_slot ? 2 : 1);
                else                  quma_gfx11::enqueue_40L_body(*this, N, true, true, two_slot ? 2 : 1);
                if ((e = hipStreamEndCapture(stream, &g)) != hipSuccess) return quma_hip_err(e, "end cap tree", err_out);
                e = hipGraphInstantiate(&tg, g, nullptr, nullptr, 0);
                (void) hipGraphDestroy(g);
                if (e != hipSuccess) return quma_hip_err(e, "inst tree graph", err_out);
            }
            if ((e = hipGraphLaunch(tg, stream)) != hipSuccess) return quma_hip_err(e, "launch tree graph", err_out);
            if (split_tree_graph) {
                quma_gfx11::enqueue_head_logits(*this, N, true, need_full_logits, !need_full_logits);
            }
        } else {
            quma_gfx11::enqueue_40L_body(*this, N, true, true, two_slot ? 2 : 1, need_full_logits, !need_full_logits);
        }

        if ((e = hipPeekAtLastError()) != hipSuccess) return quma_hip_err(e, "verify kernel launch", err_out);
        if (out_top1) {
            if ((e = hipMemcpyAsync(h_top1_pin, d_top1, (size_t) N * 4, hipMemcpyDeviceToHost, stream)) != hipSuccess) return quma_hip_err(e, "verify top1", err_out);
            if ((e = hipStreamSynchronize(stream)) != hipSuccess) return quma_hip_err(e, "verify sync", err_out);
            std::memcpy(out_top1, h_top1_pin, (size_t) N * 4);
        }
        return QUMA_OK;
    }

    QumaStatus apply_penalties_gpu(int N, size_t logits_row_off, const int32_t * tree_toks,
                                   const QumaGenCounts & gen_counts, const QumaSamplingConfig & cfg,
                                   std::string & err_out) {
        if (!cfg.has_penalty()) return QUMA_OK;
        hipError_t e;
        float * d_base = d_logits + logits_row_off * hdr.vocab_size;
        if (N > 1 && tree_toks != nullptr) {
            std::memcpy(h_tree_toks_pin, tree_toks, (size_t) N * 4);
            if ((e = hipMemcpyAsync(d_tree_toks, h_tree_toks_pin, (size_t) N * 4, hipMemcpyHostToDevice, stream)) != hipSuccess)
                return quma_hip_err(e, "pen tree_toks H2D", err_out);
            k_quma_save_raw_tree_logits<<<1, 64, 0, stream>>>(d_base, d_tree_toks, d_raw_tree_logits, N, (int) hdr.vocab_size);
        }
        const size_t total_pen = gen_counts.active.size();
        for (size_t off = 0; off < total_pen; off += (size_t) PEN_CHUNK_CAP) {
            if (off > 0) {
                if ((e = hipStreamSynchronize(stream)) != hipSuccess)
                    return quma_hip_err(e, "pen chunk sync", err_out);
            }
            const int chunk = (int) std::min<size_t>((size_t) PEN_CHUNK_CAP, total_pen - off);
            for (int i = 0; i < chunk; ++i) {
                const int32_t id = gen_counts.active[off + (size_t) i];
                h_pen_ids_pin[i]  = id;
                h_pen_cnts_pin[i] = gen_counts.counts[id];
            }
            if ((e = hipMemcpyAsync(d_pen_ids,  h_pen_ids_pin,  (size_t) chunk * 4, hipMemcpyHostToDevice, stream)) != hipSuccess)
                return quma_hip_err(e, "pen ids H2D", err_out);
            if ((e = hipMemcpyAsync(d_pen_cnts, h_pen_cnts_pin, (size_t) chunk * 4, hipMemcpyHostToDevice, stream)) != hipSuccess)
                return quma_hip_err(e, "pen cnts H2D", err_out);
            k_quma_apply_penalties<<<dim3((chunk + 255) / 256, N), 256, 0, stream>>>(
                d_base, d_pen_ids, d_pen_cnts, chunk, (int) hdr.vocab_size,
                cfg.presence_penalty, cfg.frequency_penalty, cfg.repetition_penalty);
        }
        if ((e = hipPeekAtLastError()) != hipSuccess) return quma_hip_err(e, "penalty kernel launch", err_out);
        return QUMA_OK;
    }

    QumaStatus sample_single_from_d_logits(
            size_t logits_row_off, const QumaGenCounts & gen_counts, const QumaSamplingConfig & cfg,
            QumaSplitMix64 & rng, std::vector<float> & h_logits,
            std::vector<std::pair<float, int32_t>> & cands,
            int32_t & out_tok, std::string & err_out) {
        QumaStatus st = apply_penalties_gpu(1, logits_row_off, nullptr, gen_counts, cfg, err_out);
        if (st != QUMA_OK) return st;
        hipError_t e;
        float * d_row = d_logits + logits_row_off * hdr.vocab_size;
        const int32_t V = (int32_t) hdr.vocab_size;
        if (cfg.use_top128()) {
            quma_launch_top128(stream, d_row, V, 1, d_splitk_buf, d_top128_val, d_top128_id);
            if ((e = hipPeekAtLastError()) != hipSuccess) return quma_hip_err(e, "top128 launch", err_out);
            if ((e = hipMemcpyAsync(h_top128_val_pin, d_top128_val, 128 * 4, hipMemcpyDeviceToHost, stream)) != hipSuccess)
                return quma_hip_err(e, "top128 val D2H", err_out);
            if ((e = hipMemcpyAsync(h_top128_id_pin,  d_top128_id,  128 * 4, hipMemcpyDeviceToHost, stream)) != hipSuccess)
                return quma_hip_err(e, "top128 id D2H", err_out);
            if ((e = hipStreamSynchronize(stream)) != hipSuccess)
                return quma_hip_err(e, "top128 sync", err_out);
            out_tok = quma_sample_top128_node(
                h_top128_val_pin, h_top128_id_pin, V, nullptr, nullptr, nullptr, 0,
                gen_counts, cfg, rng, cands);
        } else {
            if ((int32_t) h_logits.size() != V) h_logits.resize((size_t) V);
            if ((e = hipMemcpyAsync(h_logits.data(), d_row, (size_t) V * 4, hipMemcpyDeviceToHost, stream)) != hipSuccess)
                return quma_hip_err(e, "full logits D2H", err_out);
            if ((e = hipStreamSynchronize(stream)) != hipSuccess)
                return quma_hip_err(e, "full logits sync", err_out);
            out_tok = quma_sample_full_logits_node(
                h_logits.data(), V, nullptr, nullptr, nullptr, 0,
                gen_counts, cfg, rng, cands);
        }
        return QUMA_OK;
    }

    QumaStatus sample_tree_from_d_logits(
            const QumaDraftTree & tree, const QumaGenCounts & gen_counts, const QumaSamplingConfig & cfg,
            QumaSplitMix64 & rng, std::vector<float> & h_logits,
            std::vector<std::pair<float, int32_t>> & cands,
            int32_t * out_path, int & out_n_acc, int32_t & out_bonus_tok, std::string & err_out) {
        const int N = tree.N;
        const int32_t V = (int32_t) hdr.vocab_size;
        QumaStatus st = apply_penalties_gpu(N, 0, tree.tokens, gen_counts, cfg, err_out);
        if (st != QUMA_OK) return st;
        hipError_t e;
        if (cfg.use_top128()) {
            quma_launch_top128(stream, d_logits, V, N, d_splitk_buf, d_top128_val, d_top128_id);
            if ((e = hipPeekAtLastError()) != hipSuccess) return quma_hip_err(e, "tree top128 launch", err_out);
            if ((e = hipMemcpyAsync(h_top128_val_pin, d_top128_val, (size_t) N * 128 * 4, hipMemcpyDeviceToHost, stream)) != hipSuccess)
                return quma_hip_err(e, "tree top128 val D2H", err_out);
            if ((e = hipMemcpyAsync(h_top128_id_pin,  d_top128_id,  (size_t) N * 128 * 4, hipMemcpyDeviceToHost, stream)) != hipSuccess)
                return quma_hip_err(e, "tree top128 id D2H", err_out);
            if (cfg.has_penalty() && N > 1) {
                if ((e = hipMemcpyAsync(h_raw_tree_pin, d_raw_tree_logits, (size_t) N * 8 * 4, hipMemcpyDeviceToHost, stream)) != hipSuccess)
                    return quma_hip_err(e, "tree raw logits D2H", err_out);
            }
            if ((e = hipStreamSynchronize(stream)) != hipSuccess)
                return quma_hip_err(e, "tree top128 sync", err_out);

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
                if ((e = hipMemcpyAsync(h_raw_tree_pin, d_raw_tree_logits, (size_t) N * 8 * 4, hipMemcpyDeviceToHost, stream)) != hipSuccess)
                    return quma_hip_err(e, "tree raw logits D2H", err_out);
            }
            int n_acc = 0, cur = 0, n_delta = 0;
            int32_t path_toks[8], path_jidx[8];
            int32_t bonus_tok = -1;
            for (;;) {
                out_path[n_acc++] = cur;
                if ((e = hipMemcpyAsync(h_logits.data(), d_logits + (size_t) cur * V, (size_t) V * 4, hipMemcpyDeviceToHost, stream)) != hipSuccess)
                    return quma_hip_err(e, "tree full logits D2H", err_out);
                if ((e = hipStreamSynchronize(stream)) != hipSuccess)
                    return quma_hip_err(e, "tree full logits sync", err_out);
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
            out_n_acc     = n_acc;
            out_bonus_tok = bonus_tok;
        }
        return QUMA_OK;
    }

    QumaStatus commit_verify_path_async(const QumaDraftTree & tree, const int32_t * path, int n_acc, std::string & err_out) {
        if (n_acc <= 0) return QUMA_OK;
        if (n_acc > 8 || kv_len + n_acc > max_ctx) { err_out = "commit_verify_path: invalid n_acc or KV overflow"; return QUMA_ERR_CONTEXT_OVERFLOW; }
        std::memcpy(h_path_pin, path, (size_t) n_acc * 4);
        hipError_t e = hipMemcpyAsync(d_path, h_path_pin, (size_t) n_acc * 4, hipMemcpyHostToDevice, stream);
        if (e != hipSuccess) return quma_hip_err(e, "commit path H2D", err_out);

        k_quma_ple_conv_commit<<<32, 256, 0, stream>>>(d_ple_cin, d_path, d_ple_conv, n_acc);
        k_quma_gdn_conv_commit_all30<<<dim3(32, 30), 256, 0, stream>>>(d_gdn_qkv_save_all, d_path, d_gdn_conv[0], n_acc);
        k_quma_gdn_rec_commit_all30_alg4<<<dim3(32, 16, 30), 64, 0, stream>>>(
            d_gdn_conv_save_all, d_gdn_ba_save_all, d_gdn_ssm[0], d_path, n_acc);

        bool need_compact = false;
        for (int k = 0; k < n_acc; ++k) if (path[k] != k) { need_compact = true; break; }
        if (need_compact) {
            for (int ai = 0; ai < 10; ++ai) {
                k_quma_kv_compact<<<2, 256, 0, stream>>>(d_kv_k[ai], d_kv_v[ai], kv_len, d_path, n_acc);
            }
        }

        for (int k = 0; k < n_acc; ++k) {
            last_tok[0] = last_tok[1];
            last_tok[1] = tree.tokens[path[k]];
        }
        kv_len += n_acc;
        return QUMA_OK;
    }

    QumaStatus forward_batch(const int32_t * tokens, int N, bool compute_logits,
                             int32_t * out_top1, float * out_logits_last,
                             bool allow_graph, std::string & err_out,
                             quma_gfx11::GdnUpdates * updates = nullptr,
                             const int32_t * next_tokens = nullptr, int next_n = 0) {
        if (N < 1 || N > max_n) { err_out = "forward_batch: N out of [1..max_n]"; return QUMA_ERR_INTERNAL; }
        if (kv_len + N > max_ctx) { err_out = "forward_batch: KV overflow"; return QUMA_ERR_CONTEXT_OVERFLOW; }

        prefetch_tok_embd_rows(tokens, N);
        if (!ple_reader.read_batch_ple(hdr, tokens, N, last_tok[0], last_tok[1], h_ple_pin)) {
            err_out = "PLE: row read failed"; return QUMA_ERR_IO;
        }
        for (int t = 0; t < N; ++t) {
            h_pos_pin[t] = kv_len + t;
            read_tok_embd_row(tokens[t], h_embd_pin + (size_t) t * 2048);
        }

        h_kv_pin[0] = kv_len;
        h_kv_pin[1] = updates && plan.fuse_decode(N, false) ? updates->next() : -1;
        hipError_t e;
        if ((e = hipMemcpyAsync(d_embd,    h_embd_pin, (size_t) N * 2048 * 4, hipMemcpyHostToDevice, stream)) != hipSuccess) return quma_hip_err(e, "fwd embd", err_out);
        if ((e = hipMemcpyAsync(d_ple_emb, h_ple_pin,  (size_t) N * 2048 * 4, hipMemcpyHostToDevice, stream)) != hipSuccess) return quma_hip_err(e, "fwd ple", err_out);
        if ((e = hipMemcpyAsync(d_pos,     h_pos_pin,  (size_t) N * 4,        hipMemcpyHostToDevice, stream)) != hipSuccess) return quma_hip_err(e, "fwd pos", err_out);
        if ((e = hipMemcpyAsync(d_kv_len, h_kv_pin, 2 * sizeof(int32_t), hipMemcpyHostToDevice, stream)) != hipSuccess) return quma_hip_err(e, "fwd kvlen", err_out);

        const bool split_prefill_graph = use_graph && plan.rdna2_610m && compute_logits && (N == 16 || N == 64);
        hipGraphExec_t * g_slot = (N <= 16) ? &graph_exec[N]
                                : (N == 64 && (!compute_logits || split_prefill_graph)) ? &prefill64_graph_exec : nullptr;
        bool can_use_graph = split_prefill_graph || (use_graph && allow_graph && (g_slot != nullptr) && plan.cache_forward(N, compute_logits));
        if (can_use_graph && !compute_logits && *g_slot == nullptr && !plan.rdna2_610m) {
            size_t fb = 0, tb = 0;
            if (hipMemGetInfo(&fb, &tb) != hipSuccess || fb < 256ULL * 1024 * 1024) {
                can_use_graph = false;
            }
        }
        if (can_use_graph) {
            if (*g_slot == nullptr) {
                hipGraph_t g = nullptr;
                if ((e = hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal)) != hipSuccess) return quma_hip_err(e, "begin cap", err_out);
                if (split_prefill_graph) quma_gfx11::enqueue_40L_layers(*this, N, false);
                else                     quma_gfx11::enqueue_40L_body(*this, N, compute_logits, false);
                if ((e = hipStreamEndCapture(stream, &g)) != hipSuccess) return quma_hip_err(e, "end cap", err_out);
                e = hipGraphInstantiate(g_slot, g, nullptr, nullptr, 0);
                (void) hipGraphDestroy(g);
                if (e != hipSuccess) return quma_hip_err(e, "inst graph", err_out);
            }
            if ((e = hipGraphLaunch(*g_slot, stream)) != hipSuccess) return quma_hip_err(e, "graph launch", err_out);
            if (split_prefill_graph) quma_gfx11::enqueue_head_logits(*this, N, false);
        } else {
            quma_gfx11::enqueue_40L_body(*this, N, compute_logits, false);
        }

        if ((e = hipPeekAtLastError()) != hipSuccess) return quma_hip_err(e, "fwd kernel launch", err_out);
        if (compute_logits) {
            if (out_top1) {
                if ((e = hipMemcpyAsync(h_top1_pin, d_top1, (size_t) N * 4, hipMemcpyDeviceToHost, stream)) != hipSuccess)
                    return quma_hip_err(e, "fwd top1", err_out);
            }
            if (out_logits_last) {
                const size_t loff = (N <= 8) ? ((size_t)(N - 1) * hdr.vocab_size) : 0ULL;
                if ((e = hipMemcpyAsync(out_logits_last, d_logits + loff, (size_t) hdr.vocab_size * 4, hipMemcpyDeviceToHost, stream)) != hipSuccess)
                    return quma_hip_err(e, "fwd logits", err_out);
            }
        }
        if (next_tokens && next_n > 0) {
            (void) hipStreamQuery(stream);
            prefetch_tok_embd_rows(next_tokens, next_n);
            const int32_t next_p2 = (N >= 2) ? tokens[N - 2] : last_tok[1];
            const int32_t next_p1 = tokens[N - 1];
            ple_reader.prefetch_batch_async(hdr, next_tokens, next_n, next_p2, next_p1);
        }
        const bool defer_sync = compute_logits && (out_top1 == nullptr) && (out_logits_last == nullptr);
        if (!defer_sync) {
            if ((e = hipStreamSynchronize(stream)) != hipSuccess) return quma_hip_err(e, "fwd sync", err_out);
        }

        for (int t = 0; t < N; ++t) { last_tok[0] = last_tok[1]; last_tok[1] = tokens[t]; }
        kv_len += N;
        if (compute_logits && out_top1) std::memcpy(out_top1, h_top1_pin, (size_t) N * 4);
        return QUMA_OK;
    }

    void release() {
        if (stream || d_weights || d_state || d_scratch || h_embd_pin) {
            (void) hipSetDevice(device_id);
        }
        if (stream) (void) hipStreamSynchronize(stream);
        for (int i = 0; i <= 16; ++i) {
            if (graph_exec[i])      { (void) hipGraphExecDestroy(graph_exec[i]);      graph_exec[i] = nullptr; }
            if (tree_graph_exec[i]) { (void) hipGraphExecDestroy(tree_graph_exec[i]); tree_graph_exec[i] = nullptr; }
        }
        for (int i = 0; i <= 8; ++i) {
            if (tree_graph_exec_s2[i]) { (void) hipGraphExecDestroy(tree_graph_exec_s2[i]); tree_graph_exec_s2[i] = nullptr; }
        }
        if (prefill64_graph_exec) { (void) hipGraphExecDestroy(prefill64_graph_exec); prefill64_graph_exec = nullptr; }
        if (h_embd_pin)       { (void) hipHostFree(h_embd_pin);       h_embd_pin = nullptr; }
        if (h_ple_pin)        { (void) hipHostFree(h_ple_pin);        h_ple_pin = nullptr; }
        if (h_pos_pin)        { (void) hipHostFree(h_pos_pin);        h_pos_pin = nullptr; }
        if (h_kv_pin)         { (void) hipHostFree(h_kv_pin);         h_kv_pin = nullptr; }
        if (h_top1_pin)       { (void) hipHostFree(h_top1_pin);       h_top1_pin = nullptr; }
        if (h_tmask_pin)      { (void) hipHostFree(h_tmask_pin);      h_tmask_pin = nullptr; }
        if (h_par_pin)        { (void) hipHostFree(h_par_pin);        h_par_pin = nullptr; }
        if (h_dfs_pin)        { (void) hipHostFree(h_dfs_pin);        h_dfs_pin = nullptr; }
        if (h_path_pin)       { (void) hipHostFree(h_path_pin);       h_path_pin = nullptr; }
        if (h_top128_val_pin) { (void) hipHostFree(h_top128_val_pin); h_top128_val_pin = nullptr; }
        if (h_top128_id_pin)  { (void) hipHostFree(h_top128_id_pin);  h_top128_id_pin = nullptr; }
        if (h_raw_tree_pin)   { (void) hipHostFree(h_raw_tree_pin);   h_raw_tree_pin = nullptr; }
        if (h_tree_toks_pin)  { (void) hipHostFree(h_tree_toks_pin);  h_tree_toks_pin = nullptr; }
        if (h_pen_ids_pin)    { (void) hipHostFree(h_pen_ids_pin);    h_pen_ids_pin = nullptr; }
        if (h_pen_cnts_pin)   { (void) hipHostFree(h_pen_cnts_pin);   h_pen_cnts_pin = nullptr; }
        ple_reader.close();
        embd_mapping.reset();
        tok_embd_mmap = nullptr;
        if (fp_model)  { std::fclose(fp_model); fp_model = nullptr; }
        if (d_weights) { (void) hipFree(d_weights); d_weights = nullptr; }
        if (d_state)   { (void) hipFree(d_state);   d_state = nullptr; }
        if (d_scratch) { (void) hipFree(d_scratch); d_scratch = nullptr; }
        if (stream)    { (void) hipStreamDestroy(stream); stream = nullptr; }
    }

    ~QumaEngineCore() { release(); }
};

// ============================================================================
// 4. Opaque Engine Handle Wrapper (Thread-Safe Lifecycle + Session State)
// ============================================================================
struct QumaEngineOpaque {
    QumaLogger     logger;
    QumaEngineCore eng;
    QumaDFlash2Lib df2;

    bool    has_draft       = false;
    bool    state_dirty     = false; // Set on any mid-flight GPU error; forces full GPU reset on next generate
    int32_t spec_mode       = QUMA_SPEC_TREE;
    int32_t draft_n         = 8;
    int32_t draft_vocab_opt = 0;
    int32_t cur_draft_vocab = 98304;
    int32_t mid_vocab_hits  = 0;
    int32_t hi_vocab_hits   = 0;
    float   tree_temp       = 2.0f;

    std::vector<int32_t>                   committed_tokens;
    std::vector<float>                     h_logits;
    std::vector<std::pair<float, int32_t>> sample_cands;
    QumaGenCounts                          gen_counts;

    std::mutex            op_mtx;
    std::atomic<bool>     cancel_flag{false};
    std::atomic<uint64_t> cached_vram_free{0};
    std::atomic<int32_t>  cached_committed_len{0};
    char                  last_error[512] = ""; // Accessed ONLY while holding op_mtx!

    int32_t initial_draft_vocab() const {
        if (draft_vocab_opt > 0) {
            return std::min((int32_t) eng.hdr.vocab_size, (draft_vocab_opt + 31) & ~31);
        }
        return std::min((int32_t) eng.hdr.vocab_size, 98304);
    }

    int32_t choose_vocab_for(int32_t cur_v, int32_t tk) {
        if (draft_vocab_opt > 0) return std::min((int32_t) eng.hdr.vocab_size, (draft_vocab_opt + 31) & ~31);
        if (tk >= 248000 || tk < 0) return cur_v;
        if (tk >= 163840) {
            ++hi_vocab_hits;
            ++mid_vocab_hits;
            if (hi_vocab_hits >= 4) return (int32_t) eng.hdr.vocab_size;
            if (mid_vocab_hits >= 2 && cur_v < 163840) return std::min((int32_t) eng.hdr.vocab_size, 163840);
            return cur_v;
        }
        if (tk >= 98304) {
            ++mid_vocab_hits;
            if (mid_vocab_hits >= 2 && cur_v < 163840) return std::min((int32_t) eng.hdr.vocab_size, 163840);
        }
        return cur_v;
    }

    // Called ONLY under op_mtx when any mid-flight GPU error/OOM occurs during quma_generate
    void invalidate_session_on_error_locked() {
        committed_tokens.clear();
        eng.kv_len = 0;
        eng.last_tok[0] = -1;
        eng.last_tok[1] = -1;
        if (has_draft) {
            df2.reset();
            cur_draft_vocab = initial_draft_vocab();
            mid_vocab_hits  = 0;
            hi_vocab_hits   = 0;
        }
        state_dirty = true;
        cached_committed_len.store(0, std::memory_order_release);
    }

    QumaStatus reset_session_locked(std::string & err_out) {
        if (eng.stream) {
            hipError_t e = hipStreamSynchronize(eng.stream);
            if (e != hipSuccess) {
                invalidate_session_on_error_locked();
                return quma_hip_err(e, "reset sync", err_out);
            }
        }
        QumaStatus st = eng.reset_state(err_out);
        if (st != QUMA_OK) {
            invalidate_session_on_error_locked();
            return st;
        }
        if (has_draft) {
            df2.reset();
            cur_draft_vocab = initial_draft_vocab();
            mid_vocab_hits  = 0;
            hi_vocab_hits   = 0;
        }
        committed_tokens.clear();
        state_dirty = false;
        cancel_flag.store(false, std::memory_order_release);
        cached_committed_len.store(0, std::memory_order_release);
        return QUMA_OK;
    }

    ~QumaEngineOpaque() {
        // Ordered teardown: bind device, then sync & release DFlash2 BEFORE tearing down eng.stream!
        std::lock_guard<std::mutex> lk(op_mtx);
        if (eng.stream || eng.d_weights || eng.d_state || eng.d_scratch) {
            (void) hipSetDevice(eng.device_id);
        }
        df2.release(eng.stream);
        eng.release();
    }
};

// Pre-lock / NULL-engine / BUSY error writer: touches TLS ONLY (never races engine->last_error!)
static void set_error_tls(const std::string & msg) {
    std::snprintf(g_tls_last_error, sizeof(g_tls_last_error), "%s", msg.c_str());
}

// Locked error writer: MUST ONLY be called while holding eng->op_mtx!
static void set_error_locked(QumaEngineOpaque * eng, const std::string & msg) {
    std::snprintf(g_tls_last_error, sizeof(g_tls_last_error), "%s", msg.c_str());
    if (eng) {
        std::snprintf(eng->last_error, sizeof(eng->last_error), "%s", msg.c_str());
        eng->logger.logf(QUMA_LOG_ERROR, "[Quma] %s", msg.c_str());
    }
}

static void clear_error_tls() {
    g_tls_last_error[0] = '\0';
}

// Locked error clearer: MUST ONLY be called while holding eng->op_mtx!
static void clear_error_locked(QumaEngineOpaque * eng) {
    g_tls_last_error[0] = '\0';
    if (eng) eng->last_error[0] = '\0';
}

// ============================================================================
// 5. Exported C ABI Entrypoints (All Wrapped in try/catch, Zero std::exit)
// ============================================================================
extern "C" {

QUMA_API uint32_t QUMA_CALL quma_abi_version(void) {
    return QUMA_CAPI_ABI_VERSION;
}

QUMA_API uint64_t QUMA_CALL quma_abi_capabilities(void) {
    return QUMA_COMPILED_CAPS;
}

QUMA_API const char * QUMA_CALL quma_status_string(QumaStatus status) {
    switch (status) {
        case QUMA_OK:                   return "QUMA_OK";
        case QUMA_ERR_INVALID_ARG:      return "QUMA_ERR_INVALID_ARG";
        case QUMA_ERR_ABI_MISMATCH:     return "QUMA_ERR_ABI_MISMATCH";
        case QUMA_ERR_IO:               return "QUMA_ERR_IO";
        case QUMA_ERR_INVALID_FORMAT:   return "QUMA_ERR_INVALID_FORMAT";
        case QUMA_ERR_OUT_OF_MEMORY:    return "QUMA_ERR_OUT_OF_MEMORY";
        case QUMA_ERR_HIP_RUNTIME:      return "QUMA_ERR_HIP_RUNTIME";
        case QUMA_ERR_CONTEXT_OVERFLOW: return "QUMA_ERR_CONTEXT_OVERFLOW";
        case QUMA_ERR_INVALID_TOKEN:    return "QUMA_ERR_INVALID_TOKEN";
        case QUMA_ERR_BUSY:             return "QUMA_ERR_BUSY";
        case QUMA_ERR_UNSUPPORTED:      return "QUMA_ERR_UNSUPPORTED";
        case QUMA_ERR_INTERNAL:         return "QUMA_ERR_INTERNAL";
        default:                        return "QUMA_ERR_UNKNOWN";
    }
}

QUMA_API const char * QUMA_CALL quma_last_error(QumaEngineHandle engine) {
    if (!engine) return g_tls_last_error;
    // Prefer calling thread's TLS error (covers QUMA_ERR_BUSY & pre-lock validation races cleanly!)
    if (g_tls_last_error[0] != '\0') return g_tls_last_error;
    try {
        std::unique_lock<std::mutex> lk(engine->op_mtx, std::try_to_lock);
        if (lk.owns_lock()) {
            std::snprintf(g_tls_err_snap, sizeof(g_tls_err_snap), "%s", engine->last_error);
            return g_tls_err_snap;
        }
    } catch (...) {
    }
    return "";
}

QUMA_API void QUMA_CALL quma_engine_config_default(QumaEngineConfig * out_config) {
    if (!out_config) return;
    std::memset(out_config, 0, sizeof(*out_config));
    out_config->struct_size  = (uint32_t) sizeof(QumaEngineConfig);
    out_config->abi_version  = QUMA_CAPI_ABI_VERSION;
    out_config->device_id    = QUMA_DEVICE_AUTO;
    out_config->ctx_len      = 2048;
    out_config->draft_n      = 8;
    out_config->draft_vocab  = 0;
    out_config->spec_mode    = QUMA_SPEC_TREE;
    out_config->adapt        = 1;
    out_config->use_graph    = 1;
    out_config->log_level    = QUMA_LOG_WARN;
    out_config->tree_temp    = 2.0f;
    out_config->moe_gu_scale = 1.063f;
    out_config->moe_dn_scale = 0.0f; // 0 = auto (1.0 for VQ4D-S10, 1.042 for legacy Base-5)
    out_config->flags        = QUMA_ENGINE_FLAG_NONE;
}

QUMA_API void QUMA_CALL quma_gen_params_default(QumaGenParams * out_params) {
    if (!out_params) return;
    const bool v1_0_caller = (out_params->struct_size == QUMA_GEN_PARAMS_V1_0_SIZE);
    const size_t zero_sz = v1_0_caller ? QUMA_GEN_PARAMS_V1_0_SIZE : sizeof(QumaGenParams);
    std::memset(out_params, 0, zero_sz);
    out_params->struct_size    = (uint32_t) zero_sz;
    out_params->flags          = QUMA_GEN_FLAG_NONE;
    out_params->max_new_tokens = 256;
    out_params->n_stop_ids     = 0;
    out_params->stop_ids       = nullptr;
    out_params->seed           = 0;
    out_params->temperature    = 0.0f;
    out_params->top_p          = 1.0f;
    out_params->top_k          = 0;
    if (!v1_0_caller) {
        out_params->presence_penalty   = 0.0f;
        out_params->frequency_penalty  = 0.0f;
        out_params->repetition_penalty = 1.0f;
        out_params->reserved2          = 0u;
    }
}

QUMA_API QumaStatus QUMA_CALL quma_engine_create(
        const QumaEngineConfig * config,
        QumaEngineHandle       * out_engine) {
    try {
        clear_error_tls();
        if (!out_engine) {
            set_error_tls("quma_engine_create: out_engine is NULL");
            return QUMA_ERR_INVALID_ARG;
        }
        *out_engine = nullptr;
        if (!config) {
            set_error_tls("quma_engine_create: config is NULL");
            return QUMA_ERR_INVALID_ARG;
        }
        if (config->struct_size < sizeof(QumaEngineConfig)) {
            set_error_tls("quma_engine_create: config->struct_size mismatch");
            return QUMA_ERR_ABI_MISMATCH;
        }
        if (config->abi_version != 0 && QUMA_ABI_VERSION_MAJOR(config->abi_version) != QUMA_CAPI_ABI_MAJOR) {
            set_error_tls("quma_engine_create: incompatible ABI major version");
            return QUMA_ERR_ABI_MISMATCH;
        }
        if (!config->model_path || !config->model_path[0]) {
            set_error_tls("quma_engine_create: config->model_path is required");
            return QUMA_ERR_INVALID_ARG;
        }
        if (config->spec_mode < QUMA_SPEC_TREE || config->spec_mode > QUMA_SPEC_DISABLED) {
            set_error_tls("quma_engine_create: invalid spec_mode");
            return QUMA_ERR_INVALID_ARG;
        }

        const int32_t ctx_len = (config->ctx_len > 0) ? config->ctx_len : 2048;
        if (ctx_len < 64 || ctx_len > 262144) {
            set_error_tls("quma_engine_create: ctx_len out of supported range [64..262144]");
            return QUMA_ERR_INVALID_ARG;
        }
        int32_t draft_n = (config->draft_n > 0) ? config->draft_n : 8;
        if (draft_n < 2) draft_n = 2;
        if (draft_n > 8) draft_n = 8;

        auto eng = std::make_unique<QumaEngineOpaque>();
        eng->logger.cb              = config->log_callback;
        eng->logger.user_data       = config->log_user_data;
        eng->logger.max_level       = config->log_level;
        eng->logger.fallback_stderr = (config->flags & QUMA_ENGINE_FLAG_LOG_STDERR) != 0;

        eng->eng.use_graph    = (config->use_graph != 0);
        eng->eng.moe_gu_scale = (config->moe_gu_scale > 0.0f) ? config->moe_gu_scale : 1.063f;
        eng->spec_mode        = config->spec_mode;
        eng->draft_n          = draft_n;
        eng->draft_vocab_opt  = (config->draft_vocab > 0) ? config->draft_vocab : 0;
        eng->tree_temp        = (config->tree_temp > 0.0f) ? config->tree_temp : 2.0f;

        std::string err;
        QumaStatus st = eng->eng.init(config->model_path, config->ple_path,
                                      config->device_id, ctx_len, 64, eng->logger, err);
        if (st != QUMA_OK) {
            eng->logger.logf(QUMA_LOG_ERROR, "[Quma] %s", err.c_str());
            set_error_tls(err);
            return st;
        }
        if (eng->eng.moe_dn_is_vq4d_s10) {
            // VQ4D-S10 is variance-exact (1.0f); treat unset (<= 0) OR legacy Base-5 default (1.042f) as 1.0f
            eng->eng.moe_dn_scale = (config->moe_dn_scale > 0.0f && std::fabs(config->moe_dn_scale - 1.042f) > 1e-4f)
                ? config->moe_dn_scale : 1.0f;
        } else {
            eng->eng.moe_dn_scale = (config->moe_dn_scale > 0.0f) ? config->moe_dn_scale : 1.042f;
        }

        if (config->draft_path && config->draft_path[0] && config->spec_mode != QUMA_SPEC_DISABLED) {
            st = eng->df2.init(config->draft_path, ctx_len, (int) eng->eng.hdr.vocab_size, eng->logger, err, eng->eng.plan.rdna2_610m);
            if (st != QUMA_OK) {
                eng->logger.logf(QUMA_LOG_ERROR, "[Quma] %s", err.c_str());
                set_error_tls(err);
                return st;
            }
            eng->df2.adapt_enabled = (config->adapt != 0);
            eng->df2.use_graph     = eng->eng.use_graph;
            eng->has_draft         = true;
            eng->eng.tap_enabled   = true;
            eng->cur_draft_vocab   = eng->initial_draft_vocab();
        } else {
            eng->has_draft       = false;
            eng->eng.tap_enabled = false;
            eng->spec_mode       = QUMA_SPEC_DISABLED;
        }

        if ((config->flags & QUMA_ENGINE_FLAG_PREWARM_GRAPHS) != 0 && eng->eng.use_graph) {
            auto t_pw0 = std::chrono::steady_clock::now();
            if (eng->has_draft) {
                std::vector<int> hot_ns;
                auto push_n = [&](int n) {
                    if (n >= 2 && n <= eng->draft_n &&
                        std::find(hot_ns.begin(), hot_ns.end(), n) == hot_ns.end()) {
                        hot_ns.push_back(n);
                    }
                };
                if (eng->df2.adapt_enabled && eng->spec_mode == QUMA_SPEC_TREE) {
                    push_n(5);
                    push_n(6);
                    push_n(eng->draft_n);
                } else if (eng->df2.adapt_enabled && eng->spec_mode == QUMA_SPEC_CHAIN) {
                    for (int n = 4; n <= eng->draft_n; ++n) push_n(n);
                    if (hot_ns.empty()) push_n(eng->draft_n);
                } else {
                    push_n(eng->draft_n);
                }

                std::vector<int> hot_as;
                auto push_a = [&](int a) {
                    if (a >= 1 && a <= std::min(7, eng->draft_n - 1) &&
                        std::find(hot_as.begin(), hot_as.end(), a) == hot_as.end()) {
                        hot_as.push_back(a);
                    }
                };
                if (eng->df2.adapt_enabled && eng->spec_mode == QUMA_SPEC_TREE) {
                    push_a(3);
                    push_a(5);
                    push_a(std::min(7, eng->draft_n - 1));
                } else {
                    for (int n : hot_ns) push_a(std::min(7, n - 1));
                }

                for (int n : hot_ns) {
                    QumaDraftTree dummy_tree{};
                    dummy_tree.N = n;
                    for (int i = 0; i < n; ++i) {
                        dummy_tree.tokens[i] = 0;
                        dummy_tree.parent[i] = i - 1;
                    }
                    dummy_tree.build_derived();
                    int32_t dummy_top1[16] = {};
                    st = eng->eng.verify_tree(dummy_tree, dummy_top1, err);
                    if (st != QUMA_OK) {
                        eng->logger.logf(QUMA_LOG_ERROR, "[Quma] prewarm verify_tree(N=%d) failed: %s", n, err.c_str());
                        set_error_tls(err);
                        return st;
                    }
                }

                std::vector<int> hot_vocabs;
                const int v0 = eng->initial_draft_vocab();
                hot_vocabs.push_back(v0);
                if (eng->draft_vocab_opt == 0 && (int) eng->eng.hdr.vocab_size > 98304) {
                    const int v1 = std::min((int) eng->eng.hdr.vocab_size, 163840);
                    if (v1 != v0) hot_vocabs.push_back(v1);
                }
                for (int v : hot_vocabs) {
                    for (int a : hot_as) {
                        st = eng->df2.prewarm_graph(
                            eng->eng.stream,
                            eng->eng.lm_head.ptr, eng->eng.lm_head.sc_off,
                            eng->eng.d_logits, v, a, err, eng->eng.lm_head_is_lm4);
                        if (st != QUMA_OK) {
                            eng->logger.logf(QUMA_LOG_ERROR, "[Quma] prewarm df2(V=%d,A=%d) failed: %s", v, a, err.c_str());
                            set_error_tls(err);
                            return st;
                        }
                    }
                }
            } else {
                const int32_t tok0 = 0;
                int32_t top1 = 0;
                st = eng->eng.forward_batch(&tok0, 1, true, &top1, nullptr, true, err);
                if (st != QUMA_OK) {
                    eng->logger.logf(QUMA_LOG_ERROR, "[Quma] prewarm forward_batch(1) failed: %s", err.c_str());
                    set_error_tls(err);
                    return st;
                }
            }
            st = eng->reset_session_locked(err);
            if (st != QUMA_OK) {
                eng->logger.logf(QUMA_LOG_ERROR, "[Quma] prewarm reset failed: %s", err.c_str());
                set_error_tls(err);
                return st;
            }
            hipError_t se = hipStreamSynchronize(eng->eng.stream);
            if (se != hipSuccess) {
                st = quma_hip_err(se, "prewarm sync", err);
                eng->logger.logf(QUMA_LOG_ERROR, "[Quma] %s", err.c_str());
                set_error_tls(err);
                return st;
            }
            const double pw_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pw0).count();
            size_t fb = 0, tb = 0;
            (void) hipMemGetInfo(&fb, &tb);
            eng->logger.logf(QUMA_LOG_INFO, "[Quma] Pre-warmed HIP graphs in %.1f ms | VRAM Free=%.2f GiB",
                             pw_ms, fb / 1073741824.0);
        }

        size_t free_b = 0, tot_b = 0;
        if (hipMemGetInfo(&free_b, &tot_b) == hipSuccess) {
            eng->cached_vram_free.store((uint64_t) free_b, std::memory_order_release);
        }
        eng->committed_tokens.reserve((size_t) ctx_len);
        *out_engine = eng.release();
        return QUMA_OK;
    } catch (const std::bad_alloc &) {
        set_error_tls("quma_engine_create: host out of memory");
        return QUMA_ERR_OUT_OF_MEMORY;
    } catch (const std::exception & ex) {
        set_error_tls(std::string("quma_engine_create: internal exception: ") + ex.what());
        return QUMA_ERR_INTERNAL;
    } catch (...) {
        set_error_tls("quma_engine_create: unknown internal exception");
        return QUMA_ERR_INTERNAL;
    }
}

QUMA_API void QUMA_CALL quma_engine_destroy(QumaEngineHandle engine) {
    if (!engine) return;
    try {
        delete engine;
    } catch (...) {
    }
}

QUMA_API QumaStatus QUMA_CALL quma_engine_get_info(
        QumaEngineHandle engine,
        QumaEngineInfo * out_info) {
    try {
        if (!engine || !out_info) {
            set_error_tls("quma_engine_get_info: NULL argument");
            return QUMA_ERR_INVALID_ARG;
        }
        const uint32_t caller_sz = (out_info->struct_size == 0)
            ? (uint32_t) sizeof(QumaEngineInfo) : out_info->struct_size;
        if (caller_sz < sizeof(uint32_t) * 2) {
            set_error_tls("quma_engine_get_info: out_info->struct_size too small");
            return QUMA_ERR_ABI_MISMATCH;
        }

        // If engine is idle, query live VRAM; if mid-generation, use cached atomics to avoid racing HIP capture!
        uint64_t vram_free = engine->cached_vram_free.load(std::memory_order_acquire);
        int32_t  comm_len  = engine->cached_committed_len.load(std::memory_order_acquire);
        {
            std::unique_lock<std::mutex> lk(engine->op_mtx, std::try_to_lock);
            if (lk.owns_lock()) {
                (void) hipSetDevice(engine->eng.device_id);
                size_t fb = 0, tb = 0;
                if (hipMemGetInfo(&fb, &tb) == hipSuccess) {
                    vram_free = (uint64_t) fb;
                    engine->cached_vram_free.store(vram_free, std::memory_order_release);
                }
                comm_len = (int32_t) engine->committed_tokens.size();
                engine->cached_committed_len.store(comm_len, std::memory_order_release);
            }
        }

        QumaEngineInfo tmp{};
        tmp.struct_size      = (uint32_t) std::min<size_t>(caller_sz, sizeof(QumaEngineInfo));
        tmp.abi_version      = QUMA_CAPI_ABI_VERSION;
        tmp.capabilities     = QUMA_COMPILED_CAPS;
        tmp.vram_total_bytes = engine->eng.vram_total;
        tmp.vram_free_bytes  = vram_free;
        tmp.vocab_size       = (int32_t) engine->eng.hdr.vocab_size;
        tmp.max_ctx          = engine->eng.max_ctx;
        tmp.n_layers         = (int32_t) engine->eng.hdr.n_layers;
        tmp.d_model          = (int32_t) engine->eng.hdr.d_model;
        tmp.eos_id           = (int32_t) engine->eng.hdr.eos_id;
        tmp.ple_eos_id       = (int32_t) engine->eng.hdr.ple_eos_id;
        tmp.has_draft        = engine->has_draft ? 1 : 0;
        tmp.draft_mode       = engine->has_draft ? (int32_t) engine->df2.draft_mode() : (int32_t) QUMA_DRAFT_NONE;
        tmp.spec_mode        = engine->spec_mode;
        tmp.moe_mode         = (int32_t) engine->eng.hdr.moe_mode;
        tmp.committed_len    = comm_len;
        tmp.gpu_cu_count     = engine->eng.gpu_cu_count;
        std::memcpy(tmp.gpu_name, engine->eng.gpu_name, sizeof(tmp.gpu_name));
        std::memcpy(tmp.gpu_arch, engine->eng.gpu_arch, sizeof(tmp.gpu_arch));

        std::memcpy(out_info, &tmp, tmp.struct_size);
        clear_error_tls();
        return QUMA_OK;
    } catch (...) {
        set_error_tls("quma_engine_get_info: internal exception");
        return QUMA_ERR_INTERNAL;
    }
}

QUMA_API QumaStatus QUMA_CALL quma_session_reset(QumaEngineHandle engine) {
    try {
        if (!engine) {
            set_error_tls("quma_session_reset: engine is NULL");
            return QUMA_ERR_INVALID_ARG;
        }
        std::unique_lock<std::mutex> lk(engine->op_mtx, std::try_to_lock);
        if (!lk.owns_lock()) {
            set_error_tls("quma_session_reset: engine is busy");
            return QUMA_ERR_BUSY;
        }
        clear_error_locked(engine);
        std::string err;
        QumaStatus st = engine->eng.bind_device(err);
        if (st == QUMA_OK) st = engine->reset_session_locked(err);
        if (st != QUMA_OK) set_error_locked(engine, err);
        return st;
    } catch (...) {
        set_error_tls("quma_session_reset: internal exception");
        return QUMA_ERR_INTERNAL;
    }
}

QUMA_API void QUMA_CALL quma_engine_cancel(QumaEngineHandle engine) {
    if (!engine) return;
    engine->cancel_flag.store(true, std::memory_order_release);
}

QUMA_API QumaStatus QUMA_CALL quma_generate(
        QumaEngineHandle      engine,
        const int32_t       * prompt_ids,
        int32_t               n_prompt,
        const QumaGenParams * params,
        quma_token_callback   token_cb,
        void                * user_data,
        QumaGenStats        * out_stats) {
    try {
        // Pre-lock argument validation: writes TLS error ONLY (zero data races with active worker!)
        if (!engine) {
            set_error_tls("quma_generate: engine is NULL");
            return QUMA_ERR_INVALID_ARG;
        }
        if (!prompt_ids || n_prompt <= 0) {
            set_error_tls("quma_generate: prompt_ids must be non-NULL with n_prompt > 0");
            return QUMA_ERR_INVALID_ARG;
        }

        QumaGenParams gp{};
        gp.struct_size = (uint32_t) sizeof(QumaGenParams);
        quma_gen_params_default(&gp);
        if (params) {
            if (params->struct_size < QUMA_GEN_PARAMS_V1_0_SIZE) {
                set_error_tls("quma_generate: params->struct_size mismatch");
                return QUMA_ERR_ABI_MISMATCH;
            }
            const size_t copy_sz = std::min<size_t>(params->struct_size, sizeof(QumaGenParams));
            std::memcpy(&gp, params, copy_sz);
            gp.struct_size = (uint32_t) sizeof(QumaGenParams);
        }
        if (gp.max_new_tokens < 0 || gp.n_stop_ids < 0 || (gp.n_stop_ids > 0 && !gp.stop_ids)) {
            set_error_tls("quma_generate: invalid max_new_tokens or stop_ids");
            return QUMA_ERR_INVALID_ARG;
        }
        if (!std::isfinite(gp.temperature) || !std::isfinite(gp.top_p) ||
            !std::isfinite(gp.presence_penalty) || !std::isfinite(gp.frequency_penalty) ||
            !std::isfinite(gp.repetition_penalty) || gp.repetition_penalty < 0.0f) {
            set_error_tls("quma_generate: sampling/penalty parameters must be finite (repetition_penalty >= 0)");
            return QUMA_ERR_INVALID_ARG;
        }
        if (gp.repetition_penalty == 0.0f) {
            gp.repetition_penalty = 1.0f;
        }

        std::unique_lock<std::mutex> lk(engine->op_mtx, std::try_to_lock);
        if (!lk.owns_lock()) {
            set_error_tls("quma_generate: concurrent call rejected (engine is busy)");
            return QUMA_ERR_BUSY;
        }

        // P1-7: Clear cancel_flag on EVERY exit path while op_mtx is still held (never on entry),
        // eliminating the race where an early quma_engine_cancel() is silently wiped before prefill.
        struct CancelClearGuard {
            std::atomic<bool> & flag;
            ~CancelClearGuard() { flag.store(false, std::memory_order_release); }
        } cancel_clear_guard{ engine->cancel_flag };

        clear_error_locked(engine);
        {
            std::string dev_err;
            QumaStatus dev_st = engine->eng.bind_device(dev_err);
            if (dev_st != QUMA_OK) {
                set_error_locked(engine, dev_err);
                return dev_st;
            }
        }

        // Validate prompt length & ALL token IDs BEFORE modifying any GPU state!
        const int32_t vocab_size = (int32_t) engine->eng.hdr.vocab_size;
        if (n_prompt > engine->eng.max_ctx) {
            char msg[160];
            std::snprintf(msg, sizeof(msg), "quma_generate: n_prompt (%d) exceeds engine max_ctx (%d)",
                          n_prompt, engine->eng.max_ctx);
            set_error_locked(engine, msg);
            return QUMA_ERR_CONTEXT_OVERFLOW;
        }
        for (int32_t i = 0; i < n_prompt; ++i) {
            if (prompt_ids[i] < 0 || prompt_ids[i] >= vocab_size) {
                char msg[160];
                std::snprintf(msg, sizeof(msg), "quma_generate: prompt_ids[%d]=%d out of [0, %d)",
                              i, prompt_ids[i], vocab_size);
                set_error_locked(engine, msg);
                return QUMA_ERR_INVALID_TOKEN;
            }
        }

        QumaGenStats st_out{};
        st_out.struct_size   = (uint32_t) sizeof(QumaGenStats);
        st_out.n_prompt      = n_prompt;
        st_out.stop_token_id = -1;
        st_out.mean_accept   = 1.0;

        auto write_stats = [&]() {
            size_t fb = 0, tb = 0;
            if (hipMemGetInfo(&fb, &tb) == hipSuccess) {
                engine->cached_vram_free.store((uint64_t) fb, std::memory_order_release);
                st_out.vram_free_bytes = (uint64_t) fb;
            } else {
                st_out.vram_free_bytes = engine->cached_vram_free.load(std::memory_order_acquire);
            }
            st_out.committed_len = (int32_t) engine->committed_tokens.size();
            engine->cached_committed_len.store(st_out.committed_len, std::memory_order_release);
            if (out_stats) {
                const uint32_t caller_sz = (out_stats->struct_size == 0)
                    ? (uint32_t) sizeof(QumaGenStats) : out_stats->struct_size;
                const size_t copy_n = std::min<size_t>(caller_sz, sizeof(QumaGenStats));
                st_out.struct_size = (uint32_t) copy_n;
                std::memcpy(out_stats, &st_out, copy_n);
            }
        };

        auto fail_midflight = [&](QumaStatus st, const std::string & msg) -> QumaStatus {
            engine->invalidate_session_on_error_locked();
            set_error_locked(engine, msg);
            write_stats();
            return st;
        };

        // Honor pre-prefill cancel without mutating committed_tokens or GPU state!
        if (engine->cancel_flag.load(std::memory_order_acquire)) {
            st_out.finish_reason = QUMA_FINISH_CANCELLED;
            write_stats();
            return QUMA_OK;
        }

        // Inner try/catch while holding op_mtx so mid-flight host OOM/exceptions cleanly invalidate session!
        try {
            QumaSamplingConfig scfg{};
            scfg.temperature        = gp.temperature;
            scfg.top_p              = gp.top_p;
            scfg.top_k              = gp.top_k;
            scfg.presence_penalty   = gp.presence_penalty;
            scfg.frequency_penalty  = gp.frequency_penalty;
            scfg.repetition_penalty = gp.repetition_penalty;
            scfg.force_greedy       = (gp.flags & QUMA_GEN_FLAG_GREEDY) != 0;

            const bool is_greedy    = scfg.is_greedy();
            const bool fast_greedy  = scfg.fast_greedy();
            const bool include_stop = (gp.flags & QUMA_GEN_FLAG_INCLUDE_STOP_TOKEN) != 0;
            const bool use_def_eos  = (gp.flags & QUMA_GEN_FLAG_NO_DEFAULT_EOS) == 0;
            const bool force_reset  = (gp.flags & QUMA_GEN_FLAG_FORCE_RESET) != 0;
            const bool use_draft    = engine->has_draft &&
                                      (engine->spec_mode != QUMA_SPEC_DISABLED) &&
                                      ((gp.flags & QUMA_GEN_FLAG_NO_DRAFT) == 0);

            if (!fast_greedy && !scfg.use_top128() && (int) engine->h_logits.size() != vocab_size) {
                engine->h_logits.resize((size_t) vocab_size);
            }
            if (!fast_greedy) {
                engine->gen_counts.init(vocab_size);
            }
            QumaSplitMix64 rng(gp.seed);

            auto is_stop_token = [&](int32_t tk, int32_t & out_reason) -> bool {
                if (use_def_eos && (tk == (int32_t) engine->eng.hdr.eos_id || tk == (int32_t) engine->eng.hdr.ple_eos_id)) {
                    out_reason = QUMA_FINISH_EOS;
                    return true;
                }
                for (int32_t i = 0; i < gp.n_stop_ids; ++i) {
                    if (tk == gp.stop_ids[i]) {
                        out_reason = QUMA_FINISH_STOP_ID;
                        return true;
                    }
                }
                return false;
            };

            std::string err;
            QumaStatus status = QUMA_OK;

            // 1. Multi-turn prefix matching (strict extension required; also force reset if state_dirty!)
            const int32_t prev_len = (int32_t) engine->committed_tokens.size();
            const bool prefix_match = (!force_reset && !engine->state_dirty &&
                                       prev_len > 0 && n_prompt > prev_len &&
                                       std::memcmp(prompt_ids, engine->committed_tokens.data(),
                                                   (size_t) prev_len * sizeof(int32_t)) == 0);
            int32_t n_reused = 0;
            if (prefix_match) {
                n_reused = prev_len;
            } else {
                status = engine->reset_session_locked(err);
                if (status != QUMA_OK) return fail_midflight(status, err);
                n_reused = 0;
            }
            st_out.n_prefix_reused = n_reused;

            // 2. Delta prefill (+ DFlash2 feature inject whenever engine->has_draft so df2.kv_ctx == eng.kv_len!)
            auto t_pp0 = std::chrono::steady_clock::now();
            int32_t first_tok = -1;
            for (int32_t off = n_reused; off < n_prompt; ) {
                if (engine->cancel_flag.load(std::memory_order_acquire)) {
                    hipError_t se = hipStreamSynchronize(engine->eng.stream);
                    if (se != hipSuccess) return fail_midflight(quma_hip_err(se, "prefill cancel sync", err), err);
                    st_out.prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pp0).count();
                    st_out.finish_reason = QUMA_FINISH_CANCELLED;
                    write_stats();
                    return QUMA_OK;
                }
                const int n = std::min(64, n_prompt - off);
                const bool is_last = (off + n == n_prompt);
                const int next_n = is_last ? 0 : std::min(64, n_prompt - (off + n));
                const bool want_logits = is_last && (gp.max_new_tokens > 0);
                int32_t top1[64] = {};
                status = engine->eng.forward_batch(
                    prompt_ids + off, n, want_logits,
                    (want_logits && is_greedy) ? top1 : nullptr,
                    nullptr,
                    !is_last, err, nullptr,
                    next_n > 0 ? (prompt_ids + off + n) : nullptr, next_n);
                if (status != QUMA_OK) return fail_midflight(status, err);

                if (want_logits) {
                    if (is_greedy) {
                        first_tok = top1[n - 1];
                    } else {
                        const size_t loff = (n <= 8) ? (size_t)(n - 1) : 0ULL;
                        status = engine->eng.sample_single_from_d_logits(
                            loff, engine->gen_counts, scfg, rng, engine->h_logits, engine->sample_cands, first_tok, err);
                        if (status != QUMA_OK) return fail_midflight(status, err);
                    }
                }

                if (engine->has_draft) {
                    status = engine->df2.inject_features(engine->eng.stream, engine->eng.d_tap_feats, nullptr, n, err);
                    if (status != QUMA_OK) return fail_midflight(status, err);
                    for (int i = 0; i < n; ++i) {
                        engine->cur_draft_vocab = engine->choose_vocab_for(engine->cur_draft_vocab, prompt_ids[off + i]);
                    }
                }
                engine->committed_tokens.insert(engine->committed_tokens.end(), prompt_ids + off, prompt_ids + off + n);
                engine->cached_committed_len.store((int32_t) engine->committed_tokens.size(), std::memory_order_release);
                st_out.n_prompt_eval += n;
                off += n;
            }
            if (engine->has_draft && gp.max_new_tokens == 0) {
                hipError_t e = hipStreamSynchronize(engine->eng.stream);
                if (e != hipSuccess) return fail_midflight(quma_hip_err(e, "prefill-only sync", err), err);
            }
            st_out.prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pp0).count();

            if (gp.max_new_tokens == 0) {
                st_out.finish_reason = QUMA_FINISH_LENGTH;
                write_stats();
                return QUMA_OK;
            }

            // 3. Emit first predicted token (from prompt tail logits; NOT yet committed into GPU state)
            auto t_tg0 = std::chrono::steady_clock::now();
            if (engine->cancel_flag.load(std::memory_order_acquire)) {
                hipError_t se = hipStreamSynchronize(engine->eng.stream);
                if (se != hipSuccess) return fail_midflight(quma_hip_err(se, "first-tok cancel sync", err), err);
                st_out.finish_reason = QUMA_FINISH_CANCELLED;
                write_stats();
                return QUMA_OK;
            }
            {
                int32_t sr = QUMA_FINISH_NONE;
                if (is_stop_token(first_tok, sr)) {
                    st_out.stop_token_id = first_tok;
                    st_out.finish_reason = sr;
                    if (include_stop) {
                        if (token_cb) (void) token_cb(first_tok, user_data);
                        st_out.n_generated++;
                    }
                    if (engine->has_draft) {
                        hipError_t se = hipStreamSynchronize(engine->eng.stream);
                        if (se != hipSuccess) return fail_midflight(quma_hip_err(se, "first-stop sync", err), err);
                    }
                    st_out.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_tg0).count();
                    write_stats();
                    return QUMA_OK;
                }
                int32_t cb_rc = token_cb ? token_cb(first_tok, user_data) : 0;
                st_out.n_generated++;
                if (!fast_greedy) engine->gen_counts.add(first_tok);
                if (cb_rc != 0 || engine->cancel_flag.load(std::memory_order_acquire)) {
                    st_out.finish_reason = QUMA_FINISH_CANCELLED;
                    if (engine->has_draft) {
                        hipError_t se = hipStreamSynchronize(engine->eng.stream);
                        if (se != hipSuccess) return fail_midflight(quma_hip_err(se, "first-cb-cancel sync", err), err);
                    }
                    st_out.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_tg0).count();
                    write_stats();
                    return QUMA_OK;
                }
                if (st_out.n_generated >= gp.max_new_tokens) {
                    st_out.finish_reason = QUMA_FINISH_LENGTH;
                    if (engine->has_draft) {
                        hipError_t se = hipStreamSynchronize(engine->eng.stream);
                        if (se != hipSuccess) return fail_midflight(quma_hip_err(se, "first-len sync", err), err);
                    }
                    st_out.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_tg0).count();
                    write_stats();
                    return QUMA_OK;
                }
            }

            // 4. Decode loop (Speculative DFlash2 OR Pure Batch=1)
            int32_t anchor_tok = first_tok;
            if (engine->has_draft) {
                engine->cur_draft_vocab = engine->choose_vocab_for(engine->cur_draft_vocab, anchor_tok);
            }

            int32_t spec_emitted_sum = 0;
            auto read_embd_cb = [&](int32_t tok, float * dst) { engine->eng.read_tok_embd_row(tok, dst); };

            if (use_draft) {
                // Alg-6 Zero-KV-Hole Adaptive N=1 Bypass (device-calibrated breakeven threshold!)
                const bool is_rdna2   = engine->eng.plan.rdna2_610m;
                float bypass_ema      = 0.0f;
                float bypass_thresh   = is_rdna2 ? 1.50f : ((engine->eng.gpu_cu_count >= 32) ? 2.55f : 1.95f);
                float ema_spec_ms     = 0.0f;
                float ema_b1_ms       = 0.0f;
                int   bypass_spec_cnt = 0;
                int   bypass_reprobe  = 0;
                const int BYPASS_WARMUP  = is_rdna2 ? 8 : 4;
                const int BYPASS_STEPS   = is_rdna2 ? 8 : 16;
                constexpr int BYPASS_REPROBE = 2;

                while (st_out.n_generated < gp.max_new_tokens) {
                    if (engine->cancel_flag.load(std::memory_order_acquire)) {
                        st_out.finish_reason = QUMA_FINISH_CANCELLED;
                        break;
                    }
                    const int rem_ctx = engine->eng.max_ctx - engine->eng.kv_len;
                    if (rem_ctx <= 0) {
                        st_out.finish_reason = QUMA_FINISH_CTX_LIMIT;
                        break;
                    }
                    if (rem_ctx == 1) {
                        break;
                    }
                    const int eff_draft_n = std::min(engine->draft_n, rem_ctx);
                    auto t_spec_r0 = std::chrono::steady_clock::now();

                    QumaDraftTree tree;
                    auto overlap_ple_cb = [&]() {
                        engine->eng.ple_reader.prefetch_one_async(
                            engine->eng.hdr, anchor_tok, engine->eng.last_tok[0], engine->eng.last_tok[1]);
                    };
                    status = engine->df2.draft_tree(
                        engine->eng.stream, anchor_tok, eff_draft_n,
                        engine->spec_mode == QUMA_SPEC_TREE, engine->tree_temp,
                        read_embd_cb, overlap_ple_cb,
                        engine->eng.lm_head.ptr, engine->eng.lm_head.sc_off,
                        engine->eng.d_logits, engine->cur_draft_vocab,
                        tree, err, engine->eng.lm_head_is_lm4);
                    if (status != QUMA_OK) return fail_midflight(status, err);

                    if (engine->cancel_flag.load(std::memory_order_acquire)) {
                        st_out.finish_reason = QUMA_FINISH_CANCELLED;
                        break;
                    }

                    int32_t top1[16] = {};
                    status = engine->eng.verify_tree(tree, fast_greedy ? top1 : nullptr, err);
                    if (status != QUMA_OK) return fail_midflight(status, err);

                    if (engine->cancel_flag.load(std::memory_order_acquire)) {
                        st_out.finish_reason = QUMA_FINISH_CANCELLED;
                        break;
                    }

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
                        status = engine->eng.sample_tree_from_d_logits(
                            tree, engine->gen_counts, scfg, rng, engine->h_logits, engine->sample_cands,
                            path, n_acc, bonus_tok, err);
                        if (status != QUMA_OK) return fail_midflight(status, err);
                    }

                    // Evaluate stop/cancel/max_new BEFORE committing to irreversible GDN/PLE state!
                    int  n_commit      = 0;
                    bool stop_loop     = false;
                    bool truncated     = false;
                    int  round_emitted = 0;

                    for (int k = 1; k < n_acc; ++k) {
                        const int32_t tk = tree.tokens[path[k]];
                        int32_t sr = QUMA_FINISH_NONE;
                        if (is_stop_token(tk, sr)) {
                            st_out.stop_token_id = tk;
                            st_out.finish_reason = sr;
                            if (include_stop) {
                                if (token_cb) (void) token_cb(tk, user_data);
                                st_out.n_generated++;
                                round_emitted++;
                            }
                            n_commit  = k;
                            stop_loop = true;
                            truncated = true;
                            break;
                        }
                        int32_t cb_rc = token_cb ? token_cb(tk, user_data) : 0;
                        st_out.n_generated++;
                        round_emitted++;
                        if (!fast_greedy) engine->gen_counts.add(tk);
                        if (cb_rc != 0 || engine->cancel_flag.load(std::memory_order_acquire)) {
                            st_out.finish_reason = QUMA_FINISH_CANCELLED;
                            n_commit  = k;
                            stop_loop = true;
                            truncated = true;
                            break;
                        }
                        if (st_out.n_generated >= gp.max_new_tokens) {
                            st_out.finish_reason = QUMA_FINISH_LENGTH;
                            n_commit  = k;
                            stop_loop = true;
                            truncated = true;
                            break;
                        }
                    }

                    if (!stop_loop) {
                        // P1-3: All n_acc tokens (path[0..n_acc-1]) are already accepted/emitted;
                        // queue async GPU commit + DFlash2 feature inject BEFORE token_cb(bonus_tok)
                        // so GPU commit overlaps host SSE/callback processing!
                        status = engine->eng.commit_verify_path_async(tree, path, n_acc, err);
                        if (status != QUMA_OK) return fail_midflight(status, err);
                        bool is_chain_path = true;
                        for (int k = 0; k < n_acc; ++k) if (path[k] != k) { is_chain_path = false; break; }
                        status = engine->df2.inject_features(
                            engine->eng.stream, engine->eng.d_tap_feats,
                            is_chain_path ? nullptr : path, n_acc, err);
                        if (status != QUMA_OK) return fail_midflight(status, err);

                        for (int k = 0; k < n_acc; ++k) {
                            engine->committed_tokens.push_back(tree.tokens[path[k]]);
                        }
                        engine->cached_committed_len.store((int32_t) engine->committed_tokens.size(), std::memory_order_release);

                        int32_t sr = QUMA_FINISH_NONE;
                        if (is_stop_token(bonus_tok, sr)) {
                            st_out.stop_token_id = bonus_tok;
                            st_out.finish_reason = sr;
                            if (include_stop) {
                                if (token_cb) (void) token_cb(bonus_tok, user_data);
                                st_out.n_generated++;
                                round_emitted++;
                            }
                            stop_loop = true;
                        } else {
                            int32_t cb_rc = token_cb ? token_cb(bonus_tok, user_data) : 0;
                            st_out.n_generated++;
                            round_emitted++;
                            if (!fast_greedy) engine->gen_counts.add(bonus_tok);
                            if (cb_rc != 0 || engine->cancel_flag.load(std::memory_order_acquire)) {
                                st_out.finish_reason = QUMA_FINISH_CANCELLED;
                                stop_loop = true;
                            } else if (st_out.n_generated >= gp.max_new_tokens) {
                                st_out.finish_reason = QUMA_FINISH_LENGTH;
                                stop_loop = true;
                            } else {
                                anchor_tok = bonus_tok;
                            }
                        }
                    } else if (n_commit > 0) {
                        status = engine->eng.commit_verify_path_async(tree, path, n_commit, err);
                        if (status != QUMA_OK) return fail_midflight(status, err);
                        bool is_chain_path = true;
                        for (int k = 0; k < n_commit; ++k) if (path[k] != k) { is_chain_path = false; break; }
                        status = engine->df2.inject_features(
                            engine->eng.stream, engine->eng.d_tap_feats,
                            is_chain_path ? nullptr : path, n_commit, err);
                        if (status != QUMA_OK) return fail_midflight(status, err);

                        for (int k = 0; k < n_commit; ++k) {
                            engine->committed_tokens.push_back(tree.tokens[path[k]]);
                        }
                        engine->cached_committed_len.store((int32_t) engine->committed_tokens.size(), std::memory_order_release);
                    }

                    if (round_emitted > 0 || !truncated) {
                        st_out.n_spec_rounds++;
                        spec_emitted_sum += round_emitted;
                    }
                    if (!truncated) {
                        engine->df2.record_acceptance(n_acc - 1);
                        if (bypass_spec_cnt >= 1) {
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
                    }
                    if (!stop_loop) {
                        engine->cur_draft_vocab = engine->choose_vocab_for(engine->cur_draft_vocab, anchor_tok);
                        if (engine->df2.adapt_enabled && !truncated &&
                            bypass_spec_cnt >= BYPASS_WARMUP && bypass_reprobe == 0 &&
                            bypass_ema < bypass_thresh && st_out.n_generated < gp.max_new_tokens) {
                            int pending_taps = 0;
                            int burst_steps = 0;
                            auto t_b1_0 = std::chrono::steady_clock::now();
                            quma_gfx11::GdnUpdates updates;
                            bool burst_stopped = false;
                            for (int bs = 0; bs < BYPASS_STEPS && st_out.n_generated < gp.max_new_tokens; ++bs) {
                                if (engine->cancel_flag.load(std::memory_order_acquire)) {
                                    st_out.finish_reason = QUMA_FINISH_CANCELLED;
                                    burst_stopped = true;
                                    break;
                                }
                                if (engine->eng.kv_len >= engine->eng.max_ctx) {
                                    st_out.finish_reason = QUMA_FINISH_CTX_LIMIT;
                                    burst_stopped = true;
                                    break;
                                }
                                int32_t pred = 0;
                                status = engine->eng.forward_batch(
                                    &anchor_tok, 1, true, fast_greedy ? &pred : nullptr, nullptr, true, err, &updates);
                                if (status != QUMA_OK) return fail_midflight(status, err);
                                if (!fast_greedy) {
                                    status = engine->eng.sample_single_from_d_logits(
                                        0, engine->gen_counts, scfg, rng, engine->h_logits, engine->sample_cands, pred, err);
                                    if (status != QUMA_OK) return fail_midflight(status, err);
                                }
                                status = engine->df2.append_target_features(engine->eng.stream, engine->eng.d_tap_feats, pending_taps, err);
                                if (status != QUMA_OK) return fail_midflight(status, err);
                                ++burst_steps;
                                engine->committed_tokens.push_back(anchor_tok);
                                engine->cached_committed_len.store((int32_t) engine->committed_tokens.size(), std::memory_order_release);
                                engine->cur_draft_vocab = engine->choose_vocab_for(engine->cur_draft_vocab, anchor_tok);

                                int32_t sr = QUMA_FINISH_NONE;
                                if (is_stop_token(pred, sr)) {
                                    st_out.stop_token_id = pred;
                                    st_out.finish_reason = sr;
                                    if (include_stop) {
                                        if (token_cb) (void) token_cb(pred, user_data);
                                        st_out.n_generated++;
                                        st_out.n_spec_rounds++;
                                        spec_emitted_sum++;
                                    }
                                    burst_stopped = true;
                                    break;
                                }
                                int32_t cb_rc = token_cb ? token_cb(pred, user_data) : 0;
                                st_out.n_generated++;
                                st_out.n_spec_rounds++;
                                spec_emitted_sum++;
                                if (!fast_greedy) engine->gen_counts.add(pred);
                                if (cb_rc != 0 || engine->cancel_flag.load(std::memory_order_acquire)) {
                                    st_out.finish_reason = QUMA_FINISH_CANCELLED;
                                    burst_stopped = true;
                                    break;
                                }
                                anchor_tok = pred;
                                engine->cur_draft_vocab = engine->choose_vocab_for(engine->cur_draft_vocab, anchor_tok);
                                if (st_out.n_generated >= gp.max_new_tokens) {
                                    st_out.finish_reason = QUMA_FINISH_LENGTH;
                                    burst_stopped = true;
                                    break;
                                }
                            }
                            hipError_t flush_e = updates.finish(engine->eng);
                            if (flush_e != hipSuccess) return fail_midflight(quma_hip_err(flush_e, "bypass finish GDN", err), err);
                            status = engine->df2.flush_target_features(engine->eng.stream, pending_taps, err);
                            if (status != QUMA_OK) return fail_midflight(status, err);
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
                            if (burst_stopped) break;
                            bypass_reprobe = BYPASS_REPROBE;
                        }
                    } else {
                        break;
                    }
                }
                hipError_t e = hipStreamSynchronize(engine->eng.stream);
                if (e != hipSuccess) return fail_midflight(quma_hip_err(e, "spec end sync", err), err);
            }

            if (st_out.finish_reason == QUMA_FINISH_NONE) {
                int pending_taps = 0;
                quma_gfx11::GdnUpdates updates;
                while (st_out.n_generated < gp.max_new_tokens) {
                    if (engine->cancel_flag.load(std::memory_order_acquire)) {
                        st_out.finish_reason = QUMA_FINISH_CANCELLED;
                        break;
                    }
                    if (engine->eng.kv_len >= engine->eng.max_ctx) {
                        st_out.finish_reason = QUMA_FINISH_CTX_LIMIT;
                        break;
                    }
                    int32_t pred = 0;
                    status = engine->eng.forward_batch(
                        &anchor_tok, 1, true, fast_greedy ? &pred : nullptr, nullptr,
                        true, err, &updates);
                    if (status != QUMA_OK) return fail_midflight(status, err);

                    int32_t next_tok = pred;
                    if (!fast_greedy) {
                        status = engine->eng.sample_single_from_d_logits(
                            0, engine->gen_counts, scfg, rng, engine->h_logits, engine->sample_cands, next_tok, err);
                        if (status != QUMA_OK) return fail_midflight(status, err);
                    }

                    if (engine->has_draft) {
                        status = (engine->eng.plan.strix_point || engine->eng.plan.rdna2_610m)
                            ? engine->df2.append_target_features(engine->eng.stream, engine->eng.d_tap_feats,
                                                                  pending_taps, err)
                            : engine->df2.inject_features(engine->eng.stream, engine->eng.d_tap_feats,
                                                          nullptr, 1, err);
                        if (status != QUMA_OK) return fail_midflight(status, err);
                        engine->cur_draft_vocab = engine->choose_vocab_for(engine->cur_draft_vocab, anchor_tok);
                    }
                    engine->committed_tokens.push_back(anchor_tok);
                    engine->cached_committed_len.store((int32_t) engine->committed_tokens.size(), std::memory_order_release);

                    int32_t sr = QUMA_FINISH_NONE;
                    if (is_stop_token(next_tok, sr)) {
                        st_out.stop_token_id = next_tok;
                        st_out.finish_reason = sr;
                        if (include_stop) {
                            if (token_cb) (void) token_cb(next_tok, user_data);
                            st_out.n_generated++;
                        }
                        break;
                    }
                    int32_t cb_rc = token_cb ? token_cb(next_tok, user_data) : 0;
                    st_out.n_generated++;
                    if (!fast_greedy) engine->gen_counts.add(next_tok);
                    if (cb_rc != 0 || engine->cancel_flag.load(std::memory_order_acquire)) {
                        st_out.finish_reason = QUMA_FINISH_CANCELLED;
                        break;
                    }
                    anchor_tok = next_tok;
                }
                hipError_t flush = updates.finish(engine->eng);
                if (flush != hipSuccess)
                    return fail_midflight(quma_hip_err(flush, "finish GDN updates", err), err);
                if (engine->has_draft) {
                    // Includes EOS, length, stop IDs and cancellation. A future
                    // strict prefix extension may immediately resume speculation.
                    status = engine->df2.flush_target_features(engine->eng.stream, pending_taps, err);
                    if (status != QUMA_OK) return fail_midflight(status, err);
                    hipError_t e = hipStreamSynchronize(engine->eng.stream);
                    if (e != hipSuccess) return fail_midflight(quma_hip_err(e, "b1 end sync", err), err);
                }
                if (st_out.finish_reason == QUMA_FINISH_NONE && st_out.n_generated >= gp.max_new_tokens) {
                    st_out.finish_reason = QUMA_FINISH_LENGTH;
                }
            }

            st_out.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_tg0).count();
            st_out.mean_accept = (st_out.n_spec_rounds > 0)
                ? ((double) spec_emitted_sum / (double) st_out.n_spec_rounds) : 1.0;

            write_stats();
            return QUMA_OK;
        } catch (const std::bad_alloc &) {
            return fail_midflight(QUMA_ERR_OUT_OF_MEMORY, "quma_generate: host out of memory");
        } catch (const std::exception & ex) {
            return fail_midflight(QUMA_ERR_INTERNAL, std::string("quma_generate: internal exception: ") + ex.what());
        } catch (...) {
            return fail_midflight(QUMA_ERR_INTERNAL, "quma_generate: unknown internal exception");
        }
    } catch (const std::bad_alloc &) {
        set_error_tls("quma_generate: host out of memory");
        return QUMA_ERR_OUT_OF_MEMORY;
    } catch (const std::exception & ex) {
        set_error_tls(std::string("quma_generate: internal exception: ") + ex.what());
        return QUMA_ERR_INTERNAL;
    } catch (...) {
        set_error_tls("quma_generate: unknown internal exception");
        return QUMA_ERR_INTERNAL;
    }
}

} // extern "C"
