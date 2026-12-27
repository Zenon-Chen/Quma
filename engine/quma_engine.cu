// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma — Bare-Metal Static HIP Inference Engine for Qwen4-35B-A3B
//   - Zero llama.cpp / ggml runtime dependency
//   - Single 9.62 GiB static GPU weight arena + static KV/SSM/scratch arena
//   - Full 40 layers: Hyper-Connections (4 streams) + PLE (Layer 1, cached parallel NVMe IQ4_NL)
//     + 30L Gated DeltaNet + 10L QSA Full Attention (IMRoPE) + 40L L2-Dedup SoA MoE
//     + Shared Expert + Final HC Head + Exact W4A8_G32_SOA LM_HEAD
//   - Portable across RDNA 3 & RDNA 3.5 APUs (gfx1103 / gfx1150 / gfx1151 / gfx1152)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include "quma_kernels.cuh"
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

static inline float fp16_bits_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t out;
    if (e == 0) {
        if (m == 0) out = s;
        else {
            e = 1;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            m &= 0x3FFu;
            out = s | ((e + 112) << 23) | (m << 13);
        }
    } else if (e == 31) {
        out = s | 0x7F800000u | (m << 13);
    } else {
        out = s | ((e + 112) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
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

// ============================================================================
// Fast Cached Parallel-NVMe IQ4_NL PLE Table Reader (reads directly from the Unsloth engram GGUF)
//   - 64K direct-mapped RAM cache (5.0 MiB) -> <5 us on repeated tokens/ngrams
//   - 4 independent Win32 FILE_FLAG_RANDOM_ACCESS handles + persistent worker burst
//     for lockless parallel NVMe reads on cache misses (N=1..16)!
// ============================================================================
struct QumaPleReader {
    static constexpr size_t CACHE_SIZE = 262144; // 20 MiB direct-mapped RAM cache (4x larger -> far fewer NVMe misses!)
    static constexpr size_t CACHE_MASK = CACHE_SIZE - 1;
    static constexpr int    N_IO       = 16;     // QD=16 concurrent NVMe random-access reads!
    static constexpr int8_t KVALUES_IQ4NL[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };

    struct CacheSlot {
        uint64_t row_id = ~0ULL;
        uint8_t  raw[72];
    };
    struct MissReq {
        int      out_idx;
        uint64_t row_id;
    };

    HANDLE h_io[N_IO] = {
        INVALID_HANDLE_VALUE, INVALID_HANDLE_VALUE, INVALID_HANDLE_VALUE, INVALID_HANDLE_VALUE,
        INVALID_HANDLE_VALUE, INVALID_HANDLE_VALUE, INVALID_HANDLE_VALUE, INVALID_HANDLE_VALUE,
        INVALID_HANDLE_VALUE, INVALID_HANDLE_VALUE, INVALID_HANDLE_VALUE, INVALID_HANDLE_VALUE,
        INVALID_HANDLE_VALUE, INVALID_HANDLE_VALUE, INVALID_HANDLE_VALUE, INVALID_HANDLE_VALUE
    };
    uint64_t data_start = 0;
    uint64_t n_rows = 0;
    std::vector<CacheSlot> cache;

    // Persistent 3-worker burst pool (main thread acts as worker 0 -> 4 concurrent handles!)
    std::thread workers[N_IO - 1];
    std::mutex mtx;
    std::condition_variable cv_start, cv_done;
    bool stop_pool = false;
    uint64_t job_gen = 0;
    int active_workers = 0;
    const MissReq * cur_misses = nullptr;
    uint8_t (*cur_bufs)[72] = nullptr;
    int cur_n_miss = 0;
    std::atomic<int> cur_next{0};

    static inline bool pread72(HANDLE h, uint64_t off, uint8_t * dst) {
        OVERLAPPED ov{};
        ov.Offset     = (DWORD)(off & 0xFFFFFFFFu);
        ov.OffsetHigh = (DWORD)(off >> 32);
        DWORD br = 0;
        return ReadFile(h, dst, 72, &br, &ov) && br == 72;
    }

    void worker_loop(int wid) {
        uint64_t seen_gen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_start.wait(lk, [&] { return stop_pool || job_gen != seen_gen; });
                if (stop_pool) return;
                seen_gen = job_gen;
            }
            for (;;) {
                int m = cur_next.fetch_add(1, std::memory_order_relaxed);
                if (m >= cur_n_miss) break;
                uint64_t off = data_start + cur_misses[m].row_id * 72ULL;
                if (!pread72(h_io[wid], off, cur_bufs[m])) std::memset(cur_bufs[m], 0, 72);
            }
            {
                std::lock_guard<std::mutex> lk(mtx);
                if (--active_workers == 0) cv_done.notify_one();
            }
        }
    }

    bool open(const char * gguf_path) {
        if (!gguf_path || !gguf_path[0]) return false;
        FILE * fp = std::fopen(gguf_path, "rb");
        if (!fp) return false;
        char magic[4];
        uint32_t ver = 0; uint64_t nt = 0, nkv = 0;
        if (std::fread(magic, 1, 4, fp) != 4 || std::memcmp(magic, "GGUF", 4) != 0) { std::fclose(fp); return false; }
        std::fread(&ver, 4, 1, fp);
        std::fread(&nt, 8, 1, fp);
        std::fread(&nkv, 8, 1, fp);
        auto skip_str = [&]() {
            uint64_t l = 0; std::fread(&l, 8, 1, fp);
            _fseeki64(fp, (int64_t) l, SEEK_CUR);
        };
        auto skip_val = [&](auto & self, uint32_t vt) -> void {
            static const int sz[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
            if (vt == 8) { skip_str(); return; }
            if (vt == 9) {
                uint32_t et = 0; uint64_t n = 0;
                std::fread(&et, 4, 1, fp); std::fread(&n, 8, 1, fp);
                if (et < 13 && sz[et] > 0) _fseeki64(fp, (int64_t)(n * (uint64_t) sz[et]), SEEK_CUR);
                else for (uint64_t i = 0; i < n; ++i) self(self, et);
                return;
            }
            if (vt < 13) _fseeki64(fp, sz[vt], SEEK_CUR);
        };
        for (uint64_t i = 0; i < nkv; ++i) {
            skip_str();
            uint32_t vt = 0; std::fread(&vt, 4, 1, fp);
            skip_val(skip_val, vt);
        }
        uint64_t t_off = 0;
        for (uint64_t i = 0; i < nt; ++i) {
            skip_str();
            uint32_t nd = 0; std::fread(&nd, 4, 1, fp);
            uint64_t dims[4] = {1,1,1,1};
            for (uint32_t d = 0; d < nd; ++d) std::fread(&dims[d], 8, 1, fp);
            uint32_t tt = 0; uint64_t off = 0;
            std::fread(&tt, 4, 1, fp); std::fread(&off, 8, 1, fp);
            if (i == 0) { n_rows = dims[1]; t_off = off; }
        }
        int64_t pos = _ftelli64(fp);
        std::fclose(fp);
        data_start = (((uint64_t) pos + 31ULL) & ~31ULL) + t_off;

        for (int i = 0; i < N_IO; ++i) {
            h_io[i] = CreateFileA(gguf_path, GENERIC_READ, FILE_SHARE_READ, nullptr,
                                  OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, nullptr);
            if (h_io[i] == INVALID_HANDLE_VALUE) { close(); return false; }
        }
        cache.assign(CACHE_SIZE, CacheSlot{});
        stop_pool = false;
        job_gen = 0;
        for (int i = 0; i < N_IO - 1; ++i) {
            workers[i] = std::thread(&QumaPleReader::worker_loop, this, i + 1);
        }
        return true;
    }

    void close() {
        if (workers[0].joinable()) {
            {
                std::lock_guard<std::mutex> lk(mtx);
                stop_pool = true;
            }
            cv_start.notify_all();
            for (int i = 0; i < N_IO - 1; ++i) {
                if (workers[i].joinable()) workers[i].join();
            }
        }
        for (int i = 0; i < N_IO; ++i) {
            if (h_io[i] != INVALID_HANDLE_VALUE) { CloseHandle(h_io[i]); h_io[i] = INVALID_HANDLE_VALUE; }
        }
        cache.clear();
    }
    ~QumaPleReader() { close(); }

    static inline size_t slot_of(uint64_t row) {
        return (size_t)((row * 11400714819323198485ULL) >> 46) & CACHE_MASK;
    }

    static inline void dequant_iq4nl_128(const uint8_t * blk_buf, float * dst) {
        for (int b = 0; b < 4; ++b) {
            const uint8_t * bp = blk_buf + b * 18;
            uint16_t dh = (uint16_t) bp[0] | ((uint16_t) bp[1] << 8);
            float d = fp16_bits_to_f32(dh);
            const uint8_t * qs = bp + 2;
            for (int j = 0; j < 16; ++j) {
                dst[b * 32 + j]      = d * (float) KVALUES_IQ4NL[qs[j] & 0x0F];
                dst[b * 32 + 16 + j] = d * (float) KVALUES_IQ4NL[qs[j] >> 4];
            }
        }
    }

    void prefetch_one(const QumaHeader & hdr, int32_t tok, int32_t p2, int32_t p1) {
        if (h_io[0] == INVALID_HANDLE_VALUE) return;
        float dummy[2048];
        read_batch_ple(hdr, &tok, 1, p2, p1, dummy, nullptr);
    }

    void read_batch_ple(const QumaHeader & hdr, const int32_t * tokens, int N, int32_t p2, int32_t p1, float * out_n2048, const int32_t * parent = nullptr) {
        if (h_io[0] == INVALID_HANDLE_VALUE) { std::memset(out_n2048, 0, (size_t) N * 2048 * 4); return; }
        constexpr int MAX_REQS = 16 * 16;
        uint64_t req_rows[MAX_REQS];
        MissReq  misses[MAX_REQS];
        uint8_t  miss_bufs[MAX_REQS][72];
        int n_miss = 0;

        const int64_t eos = (int64_t) hdr.ple_eos_id;
        int32_t seq_p2 = p2, seq_p1 = p1;
        for (int t = 0; t < N; ++t) {
            int32_t tok = tokens[t];
            int32_t prev[2];
            if (!parent) {
                prev[0] = seq_p2; prev[1] = seq_p1;
                seq_p2 = seq_p1; seq_p1 = tok;
            } else {
                int pi1 = parent[t];
                int pi2 = (pi1 >= 0) ? parent[pi1] : -1;
                prev[1] = (pi1 >= 0) ? tokens[pi1] : p1;
                prev[0] = (pi2 >= 0) ? tokens[pi2] : ((pi1 >= 0) ? p1 : p2);
            }
            uint64_t mixed = (uint64_t)(int64_t) tok * hdr.ple_multipliers[0];
            bool cut = false;
            for (int s = 1; s < 3; ++s) {
                int32_t pt = cut ? -1 : prev[2 - s];
                cut = cut || (pt < 0) || (pt == (int32_t) eos);
                mixed ^= (uint64_t)(cut ? eos : (int64_t) pt) * hdr.ple_multipliers[s];
                int base = (s - 1) * 8;
                for (int g = 0; g < 8; ++g) {
                    uint64_t r = (uint64_t)(mixed % hdr.ple_vocab_sizes[base + g] + hdr.ple_offsets[base + g]);
                    int idx = t * 16 + base + g;
                    req_rows[idx] = r;
                    const CacheSlot & sl = cache[slot_of(r)];
                    if (sl.row_id == r) {
                        dequant_iq4nl_128(sl.raw, out_n2048 + (size_t) idx * 128);
                    } else {
                        misses[n_miss++] = { idx, r };
                    }
                }
            }
        }

        if (n_miss > 0) {
            if (n_miss >= 6) {
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    cur_misses = misses;
                    cur_bufs   = miss_bufs;
                    cur_n_miss = n_miss;
                    cur_next.store(0, std::memory_order_relaxed);
                    active_workers = N_IO - 1;
                    ++job_gen;
                }
                cv_start.notify_all();
                // Main thread helps as worker 0!
                for (;;) {
                    int m = cur_next.fetch_add(1, std::memory_order_relaxed);
                    if (m >= n_miss) break;
                    uint64_t off = data_start + misses[m].row_id * 72ULL;
                    if (!pread72(h_io[0], off, miss_bufs[m])) std::memset(miss_bufs[m], 0, 72);
                }
                {
                    std::unique_lock<std::mutex> lk(mtx);
                    cv_done.wait(lk, [&] { return active_workers == 0; });
                }
            } else {
                for (int m = 0; m < n_miss; ++m) {
                    uint64_t off = data_start + misses[m].row_id * 72ULL;
                    if (!pread72(h_io[0], off, miss_bufs[m])) std::memset(miss_bufs[m], 0, 72);
                }
            }
            for (int m = 0; m < n_miss; ++m) {
                CacheSlot & sl = cache[slot_of(misses[m].row_id)];
                sl.row_id = misses[m].row_id;
                std::memcpy(sl.raw, miss_bufs[m], 72);
                dequant_iq4nl_128(miss_bufs[m], out_n2048 + (size_t) misses[m].out_idx * 128);
            }
        }
    }
};

// ============================================================================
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
    HANDLE h_embd_file = INVALID_HANDLE_VALUE;
    HANDLE h_embd_map  = nullptr;
    const void     * embd_map_view = nullptr;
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
    QumaLayerWeights layers[40];

    // Constant GPU helpers
    uint32_t * d_lut125 = nullptr;
    float    * d_signs_in = nullptr;
    float    * d_signs_mid = nullptr;

    // Runtime state (max_ctx tokens, 30 GDN layers, 10 Full-Attn layers)
    int max_ctx = 4096;
    int max_n   = 16;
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
    int32_t  * d_kv_len = nullptr;    // [1] GPU-resident kv_len (zero graph rebuild!)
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

    bool use_graph = true;
    bool tap_enabled = false;
    hipGraphExec_t graph_exec[17] = {};      // cached static hipGraph per N (1..16) for normal sequential forward!
    hipGraphExec_t tree_graph_exec[17] = {}; // cached static hipGraph per N (1..8) for Chain/Tree speculative verify!

    // Pinned host staging buffers (< 300 KiB total -> true async DMA H2D/D2H!)
    float    * h_embd_pin  = nullptr;
    float    * h_ple_pin   = nullptr;
    int32_t  * h_pos_pin   = nullptr;
    int32_t  * h_kv_pin    = nullptr;
    int32_t  * h_top1_pin  = nullptr;
    uint64_t * h_tmask_pin = nullptr;
    int32_t  * h_par_pin   = nullptr;
    int32_t  * h_dfs_pin   = nullptr;
    int32_t  * h_path_pin  = nullptr;

    bool init(const char * quma_path, const char * ple_gguf_path, int ctx = 4096, int n_max = 16) {
        max_ctx = ctx; max_n = n_max;
        quma_check(hipStreamCreate(&stream), "stream");

        fp_model = std::fopen(quma_path, "rb");
        if (!fp_model) { std::fprintf(stderr, "[Quma] Cannot open %s\n", quma_path); return false; }
        if (std::fread(&hdr, sizeof(QumaHeader), 1, fp_model) != 1 || hdr.magic != QUMA_MAGIC) {
            std::fprintf(stderr, "[Quma] Invalid .quma header!\n"); return false;
        }
        std::vector<QumaTensorDesc> descs(hdr.n_tensors);
        _fseeki64(fp_model, (int64_t) hdr.dir_off, SEEK_SET);
        if (std::fread(descs.data(), sizeof(QumaTensorDesc), hdr.n_tensors, fp_model) != hdr.n_tensors) {
            std::fprintf(stderr, "[Quma] Failed to read directory!\n"); return false;
        }

        int wgp = 0; hipDeviceGetAttribute(&wgp, hipDeviceAttributeMultiprocessorCount, 0);
        hipDeviceProp_t prop{}; hipGetDeviceProperties(&prop, 0);
        size_t free_b = 0, tot_b = 0; hipMemGetInfo(&free_b, &tot_b);
        std::printf("[Quma] Device: %s (%s, %d WGPs = %d CUs) | VRAM Free: %.2f / %.2f GiB\n",
                    prop.name, prop.gcnArchName, wgp, wgp * 2, free_b / 1073741824.0, tot_b / 1073741824.0);
        std::printf("[Quma] Loading %s (GPU Arena = %.3f GiB, %u tensors)...\n",
                    quma_path, hdr.gpu_arena_bytes / 1073741824.0, hdr.n_tensors);

        auto t0 = std::chrono::steady_clock::now();
        quma_check(hipMalloc(&d_weights, hdr.gpu_arena_bytes), "hipMalloc d_weights");
        _fseeki64(fp_model, (int64_t) hdr.gpu_arena_off, SEEK_SET);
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
        {
            const uint64_t gran = 65536ULL;
            const uint64_t map_off = tok_embd_file_off & ~(gran - 1ULL);
            const uint64_t map_delta = tok_embd_file_off - map_off;
            const size_t   map_bytes = (size_t) map_delta + (size_t) hdr.vocab_size * 2048ULL * 2ULL;
            h_embd_file = CreateFileA(quma_path, GENERIC_READ, FILE_SHARE_READ, nullptr,
                                      OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (h_embd_file != INVALID_HANDLE_VALUE) {
                h_embd_map = CreateFileMappingA(h_embd_file, nullptr, PAGE_READONLY, 0, 0, nullptr);
                if (h_embd_map) {
                    embd_map_view = MapViewOfFile(h_embd_map, FILE_MAP_READ,
                                                  (DWORD)(map_off >> 32), (DWORD)(map_off & 0xFFFFFFFFu), map_bytes);
                    if (embd_map_view) {
                        tok_embd_mmap = (const uint16_t *)((const uint8_t *) embd_map_view + map_delta);
                        std::printf("[Quma] Mapped CPU tok_embd view (%.3f GiB read-only, 0 commit)\n",
                                    (hdr.vocab_size * 2048.0 * 2.0) / 1073741824.0);
                    }
                }
            }
        }
        head_hc_norm = (const float *) get_ptr("head.hc_norm");
        head_hc_down = get_w4("head.hc_down");
        head_hc_up   = get_w4("head.hc_up");
        lm_head      = get_w4("lm_head");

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
            if (ple_reader.open(ple_gguf_path)) {
                std::printf("[Quma] Lazy PLE IQ4_NL reader opened (%llu rows, offset=%llu)\n",
                            (unsigned long long) ple_reader.n_rows, (unsigned long long) ple_reader.data_start);
            } else {
                std::fprintf(stderr, "[Quma] WARN: Could not open PLE GGUF %s (PLE zeroed)\n", ple_gguf_path);
            }
        }

        // Allocate static state arena (30L GDN SSM + Conv + PLE Conv + 10L FP16 KV cache)
        const size_t ssm_b  = 30ULL * 32 * 128 * 128 * 4;     // 60 MiB
        const size_t conv_b = 30ULL * 3 * 8192 * 4;           // 2.81 MiB
        const size_t pconv_b= 9ULL * 8192 * 4;                // 0.28 MiB
        const size_t kv_one = (size_t) max_ctx * 2 * 256 * 2; // 4 MiB @ 4096 ctx
        const size_t kv_b   = 10ULL * 2 * kv_one;             // 80 MiB @ 4096 ctx
        const size_t state_total = ssm_b + conv_b + pconv_b + kv_b + 65536;
        quma_check(hipMalloc(&d_state, state_total), "hipMalloc d_state");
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

        // Allocate static activation scratch arena (34 MiB — exact fit with d_logits[8], zero wasted VRAM!)
        const size_t scratch_total = 34ULL * 1024 * 1024;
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
        d_ple_key   = (float *) sc_alloc((size_t) max_n * 8192 * 4);
        d_ple_val   = (float *) sc_alloc((size_t) max_n * 2048 * 4);
        d_ple_gated = (float *) sc_alloc((size_t) max_n * 8192 * 4);
        d_ple_cin   = (float *) sc_alloc((size_t) max_n * 8192 * 4);
        d_res_hc    = (float *) sc_alloc((size_t) max_n * 8192 * 4);
        d_xn        = (float *) sc_alloc((size_t) max_n * 8192 * 4);
        d_hc_lo     = (float *) sc_alloc((size_t) max_n * 256 * 4);
        d_splitk_buf= (float *) sc_alloc(16ULL * max_n * 1024 * 4);
        d_hc_gate   = (float *) sc_alloc((size_t) max_n * 8192 * 4);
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
        d_shexp_gu  = (float *) sc_alloc((size_t) max_n * 1024 * 4);
        d_shexp_m   = (float *) sc_alloc((size_t) max_n * 512 * 4);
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
        d_moe_pairs = (float   *) sc_alloc((size_t) max_n * 8 * 2048 * 4);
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
        d_gdn_ab_all30      = (float *) sc_alloc(30ULL * 64 * 4);
        for (int gi = 0; gi < 30; ++gi) {
            d_gdn_qkv_save[gi]  = d_gdn_qkv_save_all  + (size_t) gi * (8ULL * 8192);
            d_gdn_conv_save[gi] = d_gdn_conv_save_all + (size_t) gi * (8ULL * 8192);
            d_gdn_ba_save[gi]   = d_gdn_ba_save_all   + (size_t) gi * (8ULL * 64);
        }
        // Pack all 30 GDN layers' (gdn_a[32], dt_bias[32]) contiguously for 1-launch batched commit!
        for (int L = 0; L < 40; ++L) {
            if (!layers[L].is_full_attn) {
                int gi = gdn_idx[L];
                quma_check(hipMemcpy(d_gdn_ab_all30 + (size_t) gi * 64,      layers[L].gdn_a,       32 * 4, hipMemcpyDeviceToDevice), "ab a");
                quma_check(hipMemcpy(d_gdn_ab_all30 + (size_t) gi * 64 + 32, layers[L].gdn_dt_bias, 32 * 4, hipMemcpyDeviceToDevice), "ab dt");
            }
        }
        d_logits    = (float   *) sc_alloc(8ULL * 248320 * 4); // N <= 8 in verify/decode; prefill N > 8 only evaluates last token!
        d_top1      = (int32_t *) sc_alloc((size_t) max_n * 4);
        d_top1_v    = (float   *) sc_alloc((size_t) max_n * 4);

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
        quma_check(hipHostMalloc(&h_dfs_pin,   36 * 4,                    hipHostMallocDefault), "pin dfs");
        quma_check(hipHostMalloc(&h_path_pin,  16 * 4,                    hipHostMallocDefault), "pin path");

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
            for (int d = 0; d < 2048; ++d) dst_2048[d] = fp16_bits_to_f32(row_f16[d]);
        } else {
            uint16_t row_f16[2048];
            _fseeki64(fp_model, (int64_t)(tok_embd_file_off + (uint64_t) tok * 2048ULL * 2ULL), SEEK_SET);
            std::fread(row_f16, 2, 2048, fp_model);
            for (int d = 0; d < 2048; ++d) dst_2048[d] = fp16_bits_to_f32(row_f16[d]);
        }
    }

    void run_hc_mix(const float * w_norm, QumaW4 w_down, QumaW4 w_up, const half * w_inj, int N) {
        // 4 ultra-fast fused G32 kernels (hc_inject fused straight into hc_norm + hc_lo_reduce -> 80 launches eliminated!)
        k_quma_hc_norm_split4_g32<<<dim3(4, N), 256, 0, stream>>>(
            d_res_hc, w_norm, w_inj, d_xn, d_hc_inj_part, d_xlo4, d_xhi4, d_xds, hdr.rms_eps);
        quma_launch_dense_w4a8_splitk<16>(stream, w_down.ptr, w_down.sc_off, d_xlo4, d_xhi4, d_xds, d_splitk_buf, 256, 8192, N, false);
        k_quma_hc_lo_reduce_silu_split4_g32<16><<<dim3(1, N), 256, 0, stream>>>(
            d_splitk_buf, d_hc_inj_part, w_inj ? d_hc_inj : nullptr, d_xlo4, d_xhi4, d_xds, N);
        quma_launch_hc_up_pre_gated(stream, w_up.ptr, w_up.sc_off, d_xlo4, d_xhi4, d_xds, d_xn, d_mixed, N);
    }

    // Record the complete 40-layer + head GPU execution body on `stream` (100% hipGraph-capturable!)
    //   `tree_verify = true` uses non-mutating tree-aware PLE/GDN/QSA kernels so ANY Chain/Tree can be verified
    //   in ONE static hipGraph pass with ZERO 60 MiB state backup/restore!
    void enqueue_40L_body(int N, bool compute_logits, bool tree_verify = false) {
        k_quma_hc_init<<<dim3(8, N), 256, 0, stream>>>(d_embd, d_res_hc, N);

        for (int L = 0; L < 40; ++L) {
            const auto & lw = layers[L];
            if (lw.has_ple) {
                k_quma_quant_split4_g32<<<dim3(8, N), 256, 0, stream>>>(d_ple_emb, d_xlo4, d_xhi4, d_xds, 2048);
                quma_launch_dense_w4a8(stream, lw.ple_key.ptr, lw.ple_key.sc_off, d_xlo4, d_xhi4, d_xds, d_ple_key, 8192, 2048, N, false);
                quma_launch_dense_w4a8(stream, lw.ple_value.ptr, lw.ple_value.sc_off, d_xlo4, d_xhi4, d_xds, d_ple_val, 2048, 2048, N, false);
                k_quma_ple_gate_norm<<<dim3(4, N), 256, 0, stream>>>(
                    d_ple_key, d_ple_val, d_res_hc, lw.ple_norm_key, lw.ple_norm_query, lw.ple_norm_conv,
                    d_ple_gated, d_ple_cin, hdr.rms_eps);
                if (tree_verify) {
                    k_quma_ple_conv_add_tree<<<32, 256, 0, stream>>>(
                        d_res_hc, d_ple_gated, d_ple_cin, lw.ple_conv1d, d_ple_conv, d_parent, N);
                } else {
                    k_quma_ple_conv_add<<<32, 256, 0, stream>>>(
                        d_res_hc, d_ple_gated, d_ple_cin, lw.ple_conv1d, d_ple_conv, N, 1);
                }
            }

            run_hc_mix(lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up, lw.hc_attn_inject, N);
            if (tap_enabled && L >= 20 && L <= 36 && ((L - 20) & 3) == 0) {
                k_quma_tap_copy<<<dim3(8, N), 256, 0, stream>>>(d_mixed, d_tap_feats, (L - 20) >> 2);
            }
            k_quma_quant_split4_g32<<<dim3(8, N), 256, 0, stream>>>(d_mixed, d_xlo4, d_xhi4, d_xds, 2048);

            if (!lw.is_full_attn) {
                const int gi = gdn_idx[L];
                quma_launch_dense_w4a8(stream, lw.gdn_qkvz.ptr, lw.gdn_qkvz.sc_off, d_xlo4, d_xhi4, d_xds, d_qkvz, 12288, 2048, N, true);
                if (tree_verify) {
                    quma_launch_matvec_f16(stream, lw.gdn_ba, d_mixed, d_gdn_ba_save[gi], 64, 2048, N);
                    k_quma_gdn_conv_silu_tree<<<32, 256, 0, stream>>>(
                        d_qkvz, lw.gdn_conv1d, d_gdn_conv[gi], d_gdn_conv_save[gi], d_gdn_qkv_save[gi], d_parent, N);
                    if (N <= 6) {
                        k_quma_gdn_recurrence_tree<1><<<dim3(32, 16), 64, 0, stream>>>(
                            d_gdn_conv_save[gi], d_gdn_ba_save[gi], lw.gdn_a, lw.gdn_dt_bias, d_gdn_ssm[gi], d_attn_tmp,
                            d_dfs_ops, d_dfs_n_ops, hdr.rms_eps);
                    } else {
                        k_quma_gdn_recurrence_tree<2><<<dim3(32, 16), 64, 0, stream>>>(
                            d_gdn_conv_save[gi], d_gdn_ba_save[gi], lw.gdn_a, lw.gdn_dt_bias, d_gdn_ssm[gi], d_attn_tmp,
                            d_dfs_ops, d_dfs_n_ops, hdr.rms_eps);
                    }
                } else {
                    quma_launch_matvec_f16(stream, lw.gdn_ba, d_mixed, d_ba, 64, 2048, N);
                    k_quma_gdn_conv_silu<<<32, 256, 0, stream>>>(d_qkvz, lw.gdn_conv1d, d_gdn_conv[gi], d_conv_out, N, 1);
                    k_quma_gdn_recurrence<<<dim3(32, 16), 64, 0, stream>>>(
                        d_conv_out, d_ba, lw.gdn_a, lw.gdn_dt_bias, d_gdn_ssm[gi], d_attn_tmp, N, 1, hdr.rms_eps);
                }
                k_quma_gdn_norm_gated<<<dim3(32, N), 128, 0, stream>>>(d_attn_tmp, d_qkvz, lw.gdn_norm, d_attn_o, hdr.rms_eps);
                k_quma_quant_split4_g32<<<dim3(16, N), 256, 0, stream>>>(d_attn_o, d_xlo4, d_xhi4, d_xds, 4096);
                quma_launch_dense_w4a8(stream, lw.gdn_out.ptr, lw.gdn_out.sc_off, d_xlo4, d_xhi4, d_xds, d_block_out, 2048, 4096, N, true);
            } else {
                const int ai = attn_idx[L];
                quma_launch_dense_w4a8(stream, lw.attn_qkv.ptr, lw.attn_qkv.sc_off, d_xlo4, d_xhi4, d_xds, d_qkvz, 9216, 2048, N, true);
                k_quma_attn_prep_imrope_kv<<<dim3(18, N), 256, 0, stream>>>(
                    d_qkvz, lw.attn_q_norm, lw.attn_k_norm, d_pos, d_kv_len, d_attn_tmp, d_kv_k[ai], d_kv_v[ai],
                    hdr.rms_eps, hdr.rope_theta);
                k_quma_gqa_attn_gated<<<dim3(4, N), 128, 0, stream>>>(
                    d_attn_tmp, d_qkvz, d_kv_k[ai], d_kv_v[ai], tree_verify ? d_tmask : nullptr, d_kv_len, d_attn_o, N);
                k_quma_quant_split4_g32<<<dim3(16, N), 256, 0, stream>>>(d_attn_o, d_xlo4, d_xhi4, d_xds, 4096);
                quma_launch_dense_w4a8(stream, lw.attn_o.ptr, lw.attn_o.sc_off, d_xlo4, d_xhi4, d_xds, d_block_out, 2048, 4096, N, true);
            }
            k_quma_hc_post_combine<<<dim3(8, N), 256, 0, stream>>>(d_res_hc, d_block_out, d_hc_inj);

            run_hc_mix(lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up, lw.hc_ffn_inject, N);
            quma_launch_matvec_f16(stream, lw.router, d_mixed, d_router_l, 256, 2048, N);
            k_quma_router_topk_dedup<<<1, 256, 0, stream>>>(d_router_l, d_ue, d_uo, d_uc, d_pt, d_pw, d_tpid, d_n_uniq, N);
            k_quma_fwht256_quant_in<<<dim3(8, N), 256, 0, stream>>>(d_mixed, d_signs_in, d_xq8, d_xsc, moe_gu_scale);
            const int max_grid_u = N * 8;
            k_quma_moe_gu_4a_soa_dedup<<<dim3(8, max_grid_u), 64, 0, stream>>>(
                lw.moe_gu, d_n_uniq, d_ue, d_uo, d_uc, d_pt, (const int4 *) d_xq8, d_xsc, d_hmid);
            k_quma_moe_mid_fwht_quant_pad<<<dim3(2, N * 8), 256, 0, stream>>>(d_hmid, d_signs_mid, d_hq8p, d_hsc, moe_dn_scale);
            k_quma_moe_dn_base5_soa_dedup<<<dim3(16, max_grid_u), 128, 0, stream>>>(
                d_lut125, lw.moe_dn, d_n_uniq, d_ue, d_uo, d_uc, d_pt, d_pw, d_hq8p, d_hsc, d_moe_pairs);
            k_quma_moe_reduce_det<<<dim3(8, N), 256, 0, stream>>>(d_moe_pairs, d_tpid, d_block_out);

            k_quma_quant_split4_g32<<<dim3(8, N), 256, 0, stream>>>(d_mixed, d_xlo4, d_xhi4, d_xds, 2048);
            quma_launch_dense_w4a8_splitk<4>(stream, lw.shexp_gu.ptr, lw.shexp_gu.sc_off, d_xlo4, d_xhi4, d_xds, d_splitk_buf, 1024, 2048, N, false);
            k_quma_shexp_reduce_swiglu_split4_g32<4><<<dim3(2, N), 256, 0, stream>>>(d_splitk_buf, d_xlo4, d_xhi4, d_xds, N);
            quma_launch_dense_w4a8(stream, lw.shexp_dn.ptr, lw.shexp_dn.sc_off, d_xlo4, d_xhi4, d_xds, d_shexp_o, 2048, 512, N, false);
            k_quma_shexp_gate_add_hc_post<<<dim3(1, N), 256, 0, stream>>>(
                d_mixed, lw.shexp_gate, d_shexp_o, d_block_out, d_hc_inj, d_res_hc);
        }

        if (compute_logits) {
            run_hc_mix(head_hc_norm, head_hc_down, head_hc_up, nullptr, N);
            if (N <= 8) {
                k_quma_quant_split4_g32<<<dim3(8, N), 256, 0, stream>>>(d_mixed, d_xlo4, d_xhi4, d_xds, 2048);
                quma_launch_dense_w4a8(stream, lm_head.ptr, lm_head.sc_off, d_xlo4, d_xhi4, d_xds, d_logits, (int) hdr.vocab_size, 2048, N, true);
                k_quma_argmax_vocab<<<N, 256, 0, stream>>>(d_logits, d_top1, d_top1_v, (int) hdr.vocab_size);
            } else {
                // Prefill chunk (N > 8): only last token needs lm_head (halves d_logits VRAM & speeds up prefill!)
                k_quma_quant_split4_g32<<<dim3(8, 1), 256, 0, stream>>>(d_mixed + (size_t)(N - 1) * 2048, d_xlo4, d_xhi4, d_xds, 2048);
                quma_launch_dense_w4a8(stream, lm_head.ptr, lm_head.sc_off, d_xlo4, d_xhi4, d_xds, d_logits, (int) hdr.vocab_size, 2048, 1, true);
                k_quma_argmax_vocab<<<1, 256, 0, stream>>>(d_logits, d_top1 + (N - 1), d_top1_v + (N - 1), (int) hdr.vocab_size);
            }
        }
    }

    // Speculative Tree/Chain Verify (runs ONE 40L hipGraph without mutating PLE/GDN state!)
    void verify_tree(const QumaDraftTree & tree, int32_t * out_top1, double * out_io_ms = nullptr, double * out_gpu_ms = nullptr) {
        const int N = tree.N;
        auto tio0 = std::chrono::steady_clock::now();
        for (int t = 0; t < N; ++t) {
            h_pos_pin[t]   = kv_len + tree.depth[t];
            h_par_pin[t]   = tree.parent[t];
            h_tmask_pin[t] = tree.mask[t];
            read_tok_embd_row(tree.tokens[t], h_embd_pin + (size_t) t * 2048);
        }
        ple_reader.read_batch_ple(hdr, tree.tokens, N, last_tok[0], last_tok[1], h_ple_pin, tree.parent);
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

        if (use_graph && N >= 1 && N <= 8) {
            if (tree_graph_exec[N] == nullptr) {
                hipGraph_t g = nullptr;
                quma_check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal), "begin cap tree");
                enqueue_40L_body(N, true, true);
                quma_check(hipStreamEndCapture(stream, &g), "end cap tree");
                quma_check(hipGraphInstantiate(&tree_graph_exec[N], g, nullptr, nullptr, 0), "inst tree graph");
                (void) hipGraphDestroy(g);
            }
            quma_check(hipGraphLaunch(tree_graph_exec[N], stream), "launch tree graph");
        } else {
            enqueue_40L_body(N, true, true);
        }

        quma_check(hipMemcpyAsync(h_top1_pin, d_top1, (size_t) N * 4, hipMemcpyDeviceToHost, stream), "top1");
        quma_check(hipStreamSynchronize(stream), "verify sync");
        std::memcpy(out_top1, h_top1_pin, (size_t) N * 4);
        if (out_gpu_ms) *out_gpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
    }

    // Commit ONLY the accepted tree path[0..n_acc-1] into PLE conv, 30L GDN conv+SSM, and 10L QSA KV (3 launches total!)
    void commit_verify_path_async(const QumaDraftTree & tree, const int32_t * path, int n_acc) {
        std::memcpy(h_path_pin, path, (size_t) n_acc * 4);
        quma_check(hipMemcpyAsync(d_path, h_path_pin, (size_t) n_acc * 4, hipMemcpyHostToDevice, stream), "path");

        // 1. PLE conv1d state commit (1 launch)
        k_quma_ple_conv_commit<<<32, 256, 0, stream>>>(d_ple_cin, d_path, d_ple_conv, n_acc);

        // 2. ALL 30 GDN conv1d + SSM state commits in JUST 2 batched launches (down from 60 launches!)
        k_quma_gdn_conv_commit_all30<<<dim3(32, 30), 256, 0, stream>>>(
            d_gdn_qkv_save_all, d_path, d_gdn_conv[0], n_acc);
        k_quma_gdn_rec_commit_all30<<<dim3(32, 16, 30), 64, 0, stream>>>(
            d_gdn_conv_save_all, d_gdn_ba_save_all, d_gdn_ab_all30, d_gdn_ssm[0],
            d_path, n_acc, hdr.rms_eps);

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
    void forward_batch(const int32_t * tokens, int N, bool compute_logits, int32_t * out_top1 = nullptr, float * out_logits_last = nullptr, double * out_io_ms = nullptr, bool allow_graph = true) {
        auto tio0 = std::chrono::steady_clock::now();
        for (int t = 0; t < N; ++t) {
            h_pos_pin[t] = kv_len + t;
            read_tok_embd_row(tokens[t], h_embd_pin + (size_t) t * 2048);
        }
        ple_reader.read_batch_ple(hdr, tokens, N, last_tok[0], last_tok[1], h_ple_pin);
        for (int t = 0; t < N; ++t) { last_tok[0] = last_tok[1]; last_tok[1] = tokens[t]; }
        if (out_io_ms) *out_io_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tio0).count();

        h_kv_pin[0] = kv_len;
        quma_check(hipMemcpyAsync(d_embd, h_embd_pin, (size_t) N * 2048 * 4, hipMemcpyHostToDevice, stream), "embd");
        quma_check(hipMemcpyAsync(d_ple_emb, h_ple_pin, (size_t) N * 2048 * 4, hipMemcpyHostToDevice, stream), "ple");
        quma_check(hipMemcpyAsync(d_pos, h_pos_pin, (size_t) N * 4, hipMemcpyHostToDevice, stream), "pos");
        quma_check(hipMemcpyAsync(d_kv_len, h_kv_pin, 4, hipMemcpyHostToDevice, stream), "kvlen");

        if (use_graph && allow_graph && compute_logits && N >= 1 && N <= 8) {
            if (graph_exec[N] == nullptr) {
                hipGraph_t g = nullptr;
                quma_check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal), "begin cap");
                enqueue_40L_body(N, true);
                quma_check(hipStreamEndCapture(stream, &g), "end cap");
                quma_check(hipGraphInstantiate(&graph_exec[N], g, nullptr, nullptr, 0), "inst graph");
                (void) hipGraphDestroy(g);
            }
            quma_check(hipGraphLaunch(graph_exec[N], stream), "graph launch");
        } else {
            enqueue_40L_body(N, compute_logits);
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
        quma_check(hipStreamSynchronize(stream), "forward sync");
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
        for (int L = 0; L < 40; ++L) {
            const auto & lw = layers[L];
            t_hc += t_ms([&]{ run_hc_mix(lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up, lw.hc_attn_inject, N); });
            if (!lw.is_full_attn) {
                const int gi = gdn_idx[L];
                t_gdn_mm += t_ms([&]{
                    k_quma_quant_split4_g32<<<dim3(8, N), 256, 0, stream>>>(d_mixed, d_xlo4, d_xhi4, d_xds, 2048);
                    quma_launch_dense_w4a8(stream, lw.gdn_qkvz.ptr, lw.gdn_qkvz.sc_off, d_xlo4, d_xhi4, d_xds, d_qkvz, 12288, 2048, N, true);
                    quma_launch_matvec_f16(stream, lw.gdn_ba, d_mixed, d_ba, 64, 2048, N);
                });
                t_gdn_rec += t_ms([&]{
                    k_quma_gdn_conv_silu<<<32, 256, 0, stream>>>(d_qkvz, lw.gdn_conv1d, d_gdn_conv[gi], d_conv_out, N, 0);
                    k_quma_gdn_recurrence<<<dim3(32, 16), 64, 0, stream>>>(d_conv_out, d_ba, lw.gdn_a, lw.gdn_dt_bias, d_gdn_ssm[gi], d_attn_tmp, N, 0, hdr.rms_eps);
                    k_quma_gdn_norm_gated<<<dim3(32, N), 128, 0, stream>>>(d_attn_tmp, d_qkvz, lw.gdn_norm, d_attn_o, hdr.rms_eps);
                });
                t_gdn_mm += t_ms([&]{
                    k_quma_quant_split4_g32<<<dim3(16, N), 256, 0, stream>>>(d_attn_o, d_xlo4, d_xhi4, d_xds, 4096);
                    quma_launch_dense_w4a8(stream, lw.gdn_out.ptr, lw.gdn_out.sc_off, d_xlo4, d_xhi4, d_xds, d_block_out, 2048, 4096, N, true);
                });
            } else {
                const int ai = attn_idx[L];
                t_qsa_mm += t_ms([&]{
                    k_quma_quant_split4_g32<<<dim3(8, N), 256, 0, stream>>>(d_mixed, d_xlo4, d_xhi4, d_xds, 2048);
                    quma_launch_dense_w4a8(stream, lw.attn_qkv.ptr, lw.attn_qkv.sc_off, d_xlo4, d_xhi4, d_xds, d_qkvz, 9216, 2048, N, true);
                });
                t_qsa_att += t_ms([&]{
                    k_quma_attn_prep_imrope_kv<<<dim3(18, N), 256, 0, stream>>>(d_qkvz, lw.attn_q_norm, lw.attn_k_norm, d_pos, d_kv_len, d_attn_tmp, d_kv_k[ai], d_kv_v[ai], hdr.rms_eps, hdr.rope_theta);
                    k_quma_gqa_attn_gated<<<dim3(4, N), 128, 0, stream>>>(d_attn_tmp, d_qkvz, d_kv_k[ai], d_kv_v[ai], nullptr, d_kv_len, d_attn_o, N);
                });
                t_qsa_mm += t_ms([&]{
                    k_quma_quant_split4_g32<<<dim3(16, N), 256, 0, stream>>>(d_attn_o, d_xlo4, d_xhi4, d_xds, 4096);
                    quma_launch_dense_w4a8(stream, lw.attn_o.ptr, lw.attn_o.sc_off, d_xlo4, d_xhi4, d_xds, d_block_out, 2048, 4096, N, true);
                });
            }
            t_hc += t_ms([&]{
                k_quma_hc_post_combine<<<dim3(8, N), 256, 0, stream>>>(d_res_hc, d_block_out, d_hc_inj);
                run_hc_mix(lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up, lw.hc_ffn_inject, N);
            });
            t_router += t_ms([&]{
                quma_launch_matvec_f16(stream, lw.router, d_mixed, d_router_l, 256, 2048, N);
                k_quma_router_topk_dedup<<<1, 256, 0, stream>>>(d_router_l, d_ue, d_uo, d_uc, d_pt, d_pw, d_tpid, d_n_uniq, N);
                k_quma_fwht256_quant_in<<<dim3(8, N), 256, 0, stream>>>(d_mixed, d_signs_in, d_xq8, d_xsc, moe_gu_scale);
            });
            t_moe_gu += t_ms([&]{
                k_quma_moe_gu_4a_soa_dedup<<<dim3(8, N * 8), 64, 0, stream>>>(lw.moe_gu, d_n_uniq, d_ue, d_uo, d_uc, d_pt, (const int4 *) d_xq8, d_xsc, d_hmid);
            });
            t_moe_mid += t_ms([&]{
                k_quma_moe_mid_fwht_quant_pad<<<dim3(2, N * 8), 256, 0, stream>>>(d_hmid, d_signs_mid, d_hq8p, d_hsc, moe_dn_scale);
            });
            t_moe_dn += t_ms([&]{
                k_quma_moe_dn_base5_soa_dedup<<<dim3(16, N * 8), 128, 0, stream>>>(d_lut125, lw.moe_dn, d_n_uniq, d_ue, d_uo, d_uc, d_pt, d_pw, d_hq8p, d_hsc, d_moe_pairs);
                k_quma_moe_reduce_det<<<dim3(8, N), 256, 0, stream>>>(d_moe_pairs, d_tpid, d_block_out);
            });
            t_shexp += t_ms([&]{
                k_quma_quant_split4_g32<<<dim3(8, N), 256, 0, stream>>>(d_mixed, d_xlo4, d_xhi4, d_xds, 2048);
                quma_launch_dense_w4a8_splitk<4>(stream, lw.shexp_gu.ptr, lw.shexp_gu.sc_off, d_xlo4, d_xhi4, d_xds, d_splitk_buf, 1024, 2048, N, false);
                k_quma_shexp_reduce_swiglu_split4_g32<4><<<dim3(2, N), 256, 0, stream>>>(d_splitk_buf, d_xlo4, d_xhi4, d_xds, N);
                quma_launch_dense_w4a8(stream, lw.shexp_dn.ptr, lw.shexp_dn.sc_off, d_xlo4, d_xhi4, d_xds, d_shexp_o, 2048, 512, N, false);
                k_quma_shexp_gate_add_hc_post<<<dim3(1, N), 256, 0, stream>>>(d_mixed, lw.shexp_gate, d_shexp_o, d_block_out, d_hc_inj, d_res_hc);
            });
        }
        t_head += t_ms([&]{
            run_hc_mix(head_hc_norm, head_hc_down, head_hc_up, nullptr, N);
            k_quma_quant_split4_g32<<<dim3(8, N), 256, 0, stream>>>(d_mixed, d_xlo4, d_xhi4, d_xds, 2048);
            quma_launch_dense_w4a8(stream, lm_head.ptr, lm_head.sc_off, d_xlo4, d_xhi4, d_xds, d_logits, (int) hdr.vocab_size, 2048, N, true);
            k_quma_argmax_vocab<<<N, 256, 0, stream>>>(d_logits, d_top1, d_top1_v, (int) hdr.vocab_size);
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
            hipMemset(d_scratch, 0, 34ULL * 1024 * 1024);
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
            ple_reader.read_batch_ple(hdr, toks.data(), N, -1, -1, h_ple_pin);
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
                    quma_launch_dense_w4a8(stream, lw.ple_key.ptr, lw.ple_key.sc_off, d_xlo4, d_xhi4, d_xds, d_ple_key, 8192, 2048, N, false);
                    quma_launch_dense_w4a8(stream, lw.ple_value.ptr, lw.ple_value.sc_off, d_xlo4, d_xhi4, d_xds, d_ple_val, 2048, 2048, N, false);
                    k_quma_ple_gate_norm<<<dim3(4, N), 256, 0, stream>>>(d_ple_key, d_ple_val, d_res_hc, lw.ple_norm_key, lw.ple_norm_query, lw.ple_norm_conv, d_ple_gated, d_ple_cin, hdr.rms_eps);
                    k_quma_ple_conv_add<<<32, 256, 0, stream>>>(d_res_hc, d_ple_gated, d_ple_cin, lw.ple_conv1d, d_ple_conv, N, 1);
                    snap(p + "ple_res", d_res_hc, N * 8192);
                }
                run_hc_mix(lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up, lw.hc_attn_inject, N);
                snap(p + "hc_attn_mixed", d_mixed, N * 2048);
                snap(p + "hc_attn_inj",   d_hc_inj, N * 4);
                k_quma_quant_split4_g32<<<dim3(8, N), 256, 0, stream>>>(d_mixed, d_xlo4, d_xhi4, d_xds, 2048);
                if (!lw.is_full_attn) {
                    const int gi = gdn_idx[L];
                    quma_launch_dense_w4a8(stream, lw.gdn_qkvz.ptr, lw.gdn_qkvz.sc_off, d_xlo4, d_xhi4, d_xds, d_qkvz, 12288, 2048, N, true);
                    snap(p + "gdn_qkvz", d_qkvz, N * 12288);
                    quma_launch_matvec_f16(stream, lw.gdn_ba, d_mixed, d_ba, 64, 2048, N);
                    k_quma_gdn_conv_silu<<<32, 256, 0, stream>>>(d_qkvz, lw.gdn_conv1d, d_gdn_conv[gi], d_conv_out, N, 1);
                    snap(p + "gdn_conv", d_conv_out, N * 8192);
                    k_quma_gdn_recurrence<<<dim3(32, 16), 64, 0, stream>>>(d_conv_out, d_ba, lw.gdn_a, lw.gdn_dt_bias, d_gdn_ssm[gi], d_attn_tmp, N, 1, hdr.rms_eps);
                    snap(p + "gdn_rec", d_attn_tmp, N * 4096);
                    k_quma_gdn_norm_gated<<<dim3(32, N), 128, 0, stream>>>(d_attn_tmp, d_qkvz, lw.gdn_norm, d_attn_o, hdr.rms_eps);
                    snap(p + "gdn_norm", d_attn_o, N * 4096);
                    k_quma_quant_split4_g32<<<dim3(16, N), 256, 0, stream>>>(d_attn_o, d_xlo4, d_xhi4, d_xds, 4096);
                    quma_launch_dense_w4a8(stream, lw.gdn_out.ptr, lw.gdn_out.sc_off, d_xlo4, d_xhi4, d_xds, d_block_out, 2048, 4096, N, true);
                    snap(p + "gdn_out", d_block_out, N * 2048);
                } else {
                    const int ai = attn_idx[L];
                    quma_launch_dense_w4a8(stream, lw.attn_qkv.ptr, lw.attn_qkv.sc_off, d_xlo4, d_xhi4, d_xds, d_qkvz, 9216, 2048, N, true);
                    k_quma_attn_prep_imrope_kv<<<dim3(18, N), 256, 0, stream>>>(d_qkvz, lw.attn_q_norm, lw.attn_k_norm, d_pos, d_kv_len, d_attn_tmp, d_kv_k[ai], d_kv_v[ai], hdr.rms_eps, hdr.rope_theta);
                    snap(p + "qsa_q", d_attn_tmp, N * 4096);
                    k_quma_gqa_attn_gated<<<dim3(4, N), 128, 0, stream>>>(d_attn_tmp, d_qkvz, d_kv_k[ai], d_kv_v[ai], nullptr, d_kv_len, d_attn_o, N);
                    snap(p + "qsa_att", d_attn_o, N * 4096);
                    k_quma_quant_split4_g32<<<dim3(16, N), 256, 0, stream>>>(d_attn_o, d_xlo4, d_xhi4, d_xds, 4096);
                    quma_launch_dense_w4a8(stream, lw.attn_o.ptr, lw.attn_o.sc_off, d_xlo4, d_xhi4, d_xds, d_block_out, 2048, 4096, N, true);
                    snap(p + "qsa_out", d_block_out, N * 2048);
                }
                k_quma_hc_post_combine<<<dim3(8, N), 256, 0, stream>>>(d_res_hc, d_block_out, d_hc_inj);
                run_hc_mix(lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up, lw.hc_ffn_inject, N);
                snap(p + "hc_ffn_mixed", d_mixed, N * 2048);
                quma_launch_matvec_f16(stream, lw.router, d_mixed, d_router_l, 256, 2048, N);
                k_quma_router_topk_dedup<<<1, 256, 0, stream>>>(d_router_l, d_ue, d_uo, d_uc, d_pt, d_pw, d_tpid, d_n_uniq, N);
                k_quma_fwht256_quant_in<<<dim3(8, N), 256, 0, stream>>>(d_mixed, d_signs_in, d_xq8, d_xsc, moe_gu_scale);
                k_quma_moe_gu_4a_soa_dedup<<<dim3(8, N * 8), 64, 0, stream>>>(lw.moe_gu, d_n_uniq, d_ue, d_uo, d_uc, d_pt, (const int4 *) d_xq8, d_xsc, d_hmid);
                snap(p + "moe_hmid", d_hmid, N * 8 * 512);
                k_quma_moe_mid_fwht_quant_pad<<<dim3(2, N * 8), 256, 0, stream>>>(d_hmid, d_signs_mid, d_hq8p, d_hsc, moe_dn_scale);
                k_quma_moe_dn_base5_soa_dedup<<<dim3(16, N * 8), 128, 0, stream>>>(d_lut125, lw.moe_dn, d_n_uniq, d_ue, d_uo, d_uc, d_pt, d_pw, d_hq8p, d_hsc, d_moe_pairs);
                k_quma_moe_reduce_det<<<dim3(8, N), 256, 0, stream>>>(d_moe_pairs, d_tpid, d_block_out);
                snap(p + "moe_out", d_block_out, N * 2048);
                k_quma_quant_split4_g32<<<dim3(8, N), 256, 0, stream>>>(d_mixed, d_xlo4, d_xhi4, d_xds, 2048);
                quma_launch_dense_w4a8_splitk<4>(stream, lw.shexp_gu.ptr, lw.shexp_gu.sc_off, d_xlo4, d_xhi4, d_xds, d_splitk_buf, 1024, 2048, N, false);
                k_quma_shexp_reduce_swiglu_split4_g32<4><<<dim3(2, N), 256, 0, stream>>>(d_splitk_buf, d_xlo4, d_xhi4, d_xds, N);
                quma_launch_dense_w4a8(stream, lw.shexp_dn.ptr, lw.shexp_dn.sc_off, d_xlo4, d_xhi4, d_xds, d_shexp_o, 2048, 512, N, false);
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
        // ALSO test N=16 batch prefill vs N=1 token-by-token prefill logits!
        std::vector<float> log_batch(hdr.vocab_size), log_seq(hdr.vocab_size);
        {
            reset_state();
            for (size_t off = 0; off < toks.size(); ) {
                int n = (int) std::min<size_t>(16, toks.size() - off);
                bool last = (off + n == toks.size());
                int32_t t1[16];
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
            std::printf("\n=== BATCH(16+12) vs SEQ(N=1 x 28) PARITY ===\n");
            std::printf("  max_diff=%.4f(@%d: b=%.3f s=%.3f)  cos=%.6f  batch_top1=%d(%.3f)  seq_top1=%d(%.3f)\n",
                        mx, mx_i, log_batch[mx_i], log_seq[mx_i], cos_bs, top_b, log_batch[top_b], top_s, log_seq[top_s]);
        }
    }

    ~QumaEngine() {
        for (int i = 0; i <= 16; ++i) {
            if (graph_exec[i])      (void) hipGraphExecDestroy(graph_exec[i]);
            if (tree_graph_exec[i]) (void) hipGraphExecDestroy(tree_graph_exec[i]);
        }
        if (h_embd_pin)  (void) hipHostFree(h_embd_pin);
        if (h_ple_pin)   (void) hipHostFree(h_ple_pin);
        if (h_pos_pin)   (void) hipHostFree(h_pos_pin);
        if (h_kv_pin)    (void) hipHostFree(h_kv_pin);
        if (h_top1_pin)  (void) hipHostFree(h_top1_pin);
        if (h_tmask_pin) (void) hipHostFree(h_tmask_pin);
        if (h_par_pin)   (void) hipHostFree(h_par_pin);
        if (h_dfs_pin)   (void) hipHostFree(h_dfs_pin);
        if (h_path_pin)  (void) hipHostFree(h_path_pin);
        if (embd_map_view) UnmapViewOfFile(embd_map_view);
        if (h_embd_map)    CloseHandle(h_embd_map);
        if (h_embd_file != INVALID_HANDLE_VALUE) CloseHandle(h_embd_file);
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
    float opt_dn_scale = 1.042f;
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
    if (draft_n < 2) draft_n = 2;
    if (draft_n > 8) draft_n = 8;

    if (!model_path || !ple_path) {
        std::fprintf(stderr, "Usage: %s -m <weights.quma> --ple <ple.gguf> [--draft <dflash2 weights>] [-n <tokens>] [options]\n", argv[0]);
        return 1;
    }

    QumaEngine eng;
    if (!eng.init(model_path, ple_path, ctx_len, 16)) return 1;
    eng.use_graph = do_graph;
    eng.moe_gu_scale = opt_gu_scale;
    eng.moe_dn_scale = opt_dn_scale;
    if (do_debug_det) { eng.debug_determinism(prompt); return 0; }

    QumaDFlash2 df2;
    bool has_draft = false;
    if (draft_path && draft_path[0]) {
        if (!df2.init(draft_path, std::max(2048, ctx_len))) return 1;
        df2.adapt_enabled = use_adapt;
        has_draft = true;
        eng.tap_enabled = true;
    }

    auto run_pure_b1 = [&](std::vector<int32_t> & out_gen, double & out_toks_s) {
        eng.reset_state();
        int32_t next_tok = 0;
        std::vector<float> last_logits;
        if (!dump_logits_path.empty()) last_logits.resize(eng.hdr.vocab_size);
        auto t_pp0 = std::chrono::steady_clock::now();
        for (size_t off = 0; off < prompt.size(); ) {
            int n = (int) std::min<size_t>(16, prompt.size() - off);
            bool is_last = (off + n == prompt.size());
            int32_t top1[16] = {};
            eng.forward_batch(prompt.data() + off, n, is_last, is_last ? top1 : nullptr,
                              (is_last && !dump_logits_path.empty()) ? last_logits.data() : nullptr, nullptr, false);
            if (is_last) next_tok = top1[n - 1];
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
        if (n_gen > 1) {
            int32_t cur = out_gen.back(), pred = 0;
            eng.forward_batch(&cur, 1, true, &pred, nullptr);
            out_gen.push_back(pred);
        }
        double tg_io_ms = 0.0;
        auto t_tg0 = std::chrono::steady_clock::now();
        for (int step = 2; step < n_gen; ++step) {
            int32_t cur = out_gen.back();
            if (cur == (int32_t) eng.hdr.eos_id || cur == (int32_t) eng.hdr.ple_eos_id) break;
            int32_t pred = 0;
            eng.forward_batch(&cur, 1, true, &pred, nullptr, &tg_io_ms);
            out_gen.push_back(pred);
        }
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
        auto read_embd_cb = [&](int32_t tok, float * dst) { eng.read_tok_embd_row(tok, dst); };

        // 1. Prefill prompt + inject ALL prompt target features into DFlash2 KV cache!
        auto t_pp0 = std::chrono::steady_clock::now();
        int32_t anchor_tok = 0;
        for (size_t off = 0; off < prompt.size(); ) {
            int n = (int) std::min<size_t>(16, prompt.size() - off);
            bool is_last = (off + n == prompt.size());
            int32_t top1[16] = {};
            eng.forward_batch(prompt.data() + off, n, is_last, is_last ? top1 : nullptr, nullptr, nullptr, false);
            df2.inject_features(eng.stream, eng.d_tap_feats, nullptr, n);
            if (is_last) anchor_tok = top1[n - 1];
            off += n;
        }
        double pp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pp0).count();
        std::printf("[Quma] Spec Prefill+Inject %zu tok in %.2f ms (%.2f tok/s) | first_pred_tok = %d\n",
                    prompt.size(), pp_ms, prompt.size() / (pp_ms / 1000.0), anchor_tok);

        // Choose initial adaptive zero-copy draft vocab prefix (Target ALWAYS evaluates full 248,320!)
        auto choose_vocab_for = [&](int cur_v, int32_t tk) -> int {
            if (draft_vocab_opt > 0) return std::min((int) eng.hdr.vocab_size, (draft_vocab_opt + 31) & ~31);
            if (tk >= 248000 || tk < 0) return cur_v; // special/control tokens don't force expansion
            if (tk >= 163840) return (int) eng.hdr.vocab_size;
            if (tk >= 98304 && cur_v < 163840) return 163840;
            return cur_v;
        };
        int cur_draft_vocab = (draft_vocab_opt > 0) ? std::min((int) eng.hdr.vocab_size, (draft_vocab_opt + 31) & ~31) : 98304;
        for (int32_t tk : prompt) cur_draft_vocab = choose_vocab_for(cur_draft_vocab, tk);
        cur_draft_vocab = choose_vocab_for(cur_draft_vocab, anchor_tok);

        out_gen.clear();
        out_gen.push_back(anchor_tok);

        // Warmup 1 spec round so both Target Tree hipGraph and DFlash2 hipGraph are captured before steady-state timing!
        int warm_toks = 0;
        double sum_draft_ms = 0, sum_io_ms = 0, sum_verify_ms = 0, sum_commit_ms = 0;
        int n_rounds = 0, n_emitted_timed = 0;
        auto t_tg0 = std::chrono::steady_clock::now();
        bool timing_started = false;

        while ((int) out_gen.size() < n_gen) {
            if (anchor_tok == (int32_t) eng.hdr.eos_id || anchor_tok == (int32_t) eng.hdr.ple_eos_id) break;
            if (!timing_started && warm_toks > 0) {
                t_tg0 = std::chrono::steady_clock::now();
                timing_started = true;
            }
            // A. Draft Chain or Tree with DFlash2 (overlaps anchor_tok PLE NVMe read behind GPU draft!)
            QumaDraftTree tree;
            auto overlap_ple_cb = [&]() {
                eng.ple_reader.prefetch_one(eng.hdr, anchor_tok, eng.last_tok[0], eng.last_tok[1]);
            };
            df2.draft_tree(eng.stream, anchor_tok, draft_n, use_tree, tree_temp, read_embd_cb, overlap_ple_cb,
                           eng.lm_head.ptr, eng.lm_head.sc_off, eng.d_logits, cur_draft_vocab,
                           tree, timing_started ? &sum_draft_ms : nullptr);

            // B. Verify ALL N tree nodes in ONE 40-layer Target hipGraph pass!
            int32_t top1[16] = {};
            eng.verify_tree(tree, top1, timing_started ? &sum_io_ms : nullptr, timing_started ? &sum_verify_ms : nullptr);

            // C. Greedy walk to find longest exact-matching path in the tree!
            int32_t path[16];
            int n_acc = 0;
            int cur = 0;
            int32_t bonus_tok = -1;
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
            if (do_debug_draft && n_rounds < 8) {
                std::printf("  [DF2 dbg r=%d kv=%d dv=%d] anchor=%d | draft=[", n_rounds, eng.kv_len, cur_draft_vocab, anchor_tok);
                for (int u = 1; u < tree.N; ++u) std::printf("%d(p%d)%s", tree.tokens[u], tree.parent[u], u + 1 < tree.N ? "," : "");
                std::printf("] | tgt_top1=[");
                for (int u = 0; u < tree.N; ++u) std::printf("%d%s", top1[u], u + 1 < tree.N ? "," : "");
                std::printf("] | n_acc=%d\n", n_acc);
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
            for (int k = 1; k < n_acc && (int) out_gen.size() < n_gen; ++k) {
                int32_t tk = tree.tokens[path[k]];
                out_gen.push_back(tk);
                ++emitted;
                if (tk == (int32_t) eng.hdr.eos_id || tk == (int32_t) eng.hdr.ple_eos_id) { anchor_tok = tk; goto done_round; }
            }
            if ((int) out_gen.size() < n_gen) {
                out_gen.push_back(bonus_tok);
                ++emitted;
            }
            anchor_tok = bonus_tok;
        done_round:
            if (!timing_started) {
                warm_toks += emitted;
            } else {
                ++n_rounds;
                n_emitted_timed += emitted;
            }
        }
        quma_check(hipStreamSynchronize(eng.stream), "spec end sync");
        double tg_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_tg0).count();
        out_toks_s = (n_emitted_timed > 0 && tg_ms > 0) ? (n_emitted_timed / (tg_ms / 1000.0)) : 0.0;
        double mean_len = (n_rounds > 0) ? ((double) n_emitted_timed / n_rounds) : 0.0;
        std::printf("[Quma] %s-DFlash2 (N=%d) %d tok in %.2f ms (%d rounds, mean_accept=%.2f tok/step) -> %.2f tok/s\n",
                    use_tree ? "Tree" : "Chain", draft_n, n_emitted_timed, tg_ms, n_rounds, mean_len, out_toks_s);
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
