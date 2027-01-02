// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-5800H — Zero-Dependency Bare-Metal Qwen4-35B-A3B Inference CLI
//   Supports: --model, --gguf, --ple, --backend <kfd|vk|mock>, --prompt, --tokens,
//             -n, --ctx, --mtp <0..4>, --no-adapt, --dflash, --dflash-len <1..7>,
//             --dflash-adaptive, --dflash-tree, --dflash-temp, --draft-vocab,
//             --draft-vocab-bilingual, --router-splitk, --temp, --top-p, --top-k,
//             --presence-penalty, --frequency-penalty, --repeat-penalty, --seed, --no-graph,
//             --bench, --debug-det, --verify-spec, --xray [N], --xray-detail [N],
//             --eval-ppl <file|->, --dump-logits <out.qlog>, --dump-logits-f32,
//             --max-mem-gib <float>
#include "quma_backend.hpp"
#include "quma_engine.hpp"
#include "quma_kernels_hsaco.h"
#include "quma_mock_backend.hpp"
#include "quma_tokenizer.hpp"

#if defined(__linux__) && !defined(QUMA_DISABLE_KFD) && !defined(QUMA_HAVE_KFD)
#define QUMA_HAVE_KFD 1
#endif

#ifdef QUMA_HAVE_KFD
#include "quma_kfd_backend.hpp"
#endif
#ifdef QUMA_HAVE_HIP_WIN
#include "quma_hip_win_backend.hpp"
#endif
#ifdef QUMA_HAVE_VK
#include "vk_backend.hpp"
#endif

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace quma;

// ============================================================================
// Portable Total-Memory Footprint Sampler (VRAM + GTT + Host VmRSS / VmHWM)
// ============================================================================
struct QumaMemSnap {
    uint64_t vram_used = 0;
    uint64_t gtt_used  = 0;
    uint64_t vm_rss    = 0;
    uint64_t vm_hwm    = 0;
    bool     has_gpu   = false;
};

static uint64_t read_u64_file(const std::string & path, bool & ok) {
    ok = false;
    FILE * fp = std::fopen(path.c_str(), "rb");
    if (!fp) return 0;
    unsigned long long val = 0;
    if (std::fscanf(fp, "%llu", &val) == 1) ok = true;
    std::fclose(fp);
    return (uint64_t) val;
}

static QumaMemSnap sample_memory(const QumaBackend * backend) {
    QumaMemSnap s{};
#ifdef __linux__
    // 1. Hardware DRM sysfs VRAM & GTT used (includes ALL KFD/DRM allocations incl. CWSR & AQL ring!)
    for (int minor = 128; minor < 144; ++minor) {
        const std::string base = "/sys/class/drm/renderD" + std::to_string(minor) + "/device/";
        bool ok_v = false, ok_g = false;
        const uint64_t vu = read_u64_file(base + "mem_info_vram_used", ok_v);
        const uint64_t gu = read_u64_file(base + "mem_info_gtt_used", ok_g);
        if (ok_v || ok_g) {
            s.vram_used = vu;
            s.gtt_used  = gu;
            s.has_gpu   = true;
            break;
        }
    }
    // 2. Host process VmRSS & VmHWM from /proc/self/status
    if (FILE * fp = std::fopen("/proc/self/status", "rb")) {
        char line[256];
        while (std::fgets(line, sizeof(line), fp)) {
            unsigned long long kb = 0;
            if (std::strncmp(line, "VmRSS:", 6) == 0 && std::sscanf(line + 6, "%llu", &kb) == 1) {
                s.vm_rss = (uint64_t) kb * 1024ULL;
            } else if (std::strncmp(line, "VmHWM:", 6) == 0 && std::sscanf(line + 6, "%llu", &kb) == 1) {
                s.vm_hwm = (uint64_t) kb * 1024ULL;
            }
        }
        std::fclose(fp);
    }
#else
    (void) &read_u64_file;
#endif
    if (!s.has_gpu && backend) {
        MemInfo mi{};
        if (backend->mem_info(mi)) {
            s.vram_used = (mi.vram_total > mi.vram_free) ? (mi.vram_total - mi.vram_free) : 0ULL;
            s.gtt_used  = (mi.gtt_total  > mi.gtt_free)  ? (mi.gtt_total  - mi.gtt_free)  : 0ULL;
            s.has_gpu   = true;
        }
    }
    return s;
}

static bool report_mem_and_gate(const QumaMemSnap & base,
                                const QumaMemSnap & peak,
                                double max_mem_gib) {
    const uint64_t vram_d = (peak.vram_used > base.vram_used) ? (peak.vram_used - base.vram_used) : 0ULL;
    const uint64_t gtt_d  = (peak.gtt_used  > base.gtt_used)  ? (peak.gtt_used  - base.gtt_used)  : 0ULL;
    const uint64_t total  = vram_d + gtt_d + peak.vm_hwm;
    const double   tot_g  = (double) total / 1073741824.0;
    std::printf("[MEM] VRAM_delta=%.1f MiB | GTT_delta=%.1f MiB | VmRSS=%.1f MiB | VmHWM=%.1f MiB | "
                "TOTAL=%.1f MiB (%.3f GiB)\n",
                (double) vram_d / 1048576.0,
                (double) gtt_d / 1048576.0,
                (double) peak.vm_rss / 1048576.0,
                (double) peak.vm_hwm / 1048576.0,
                (double) total / 1048576.0,
                tot_g);
    if (max_mem_gib > 0.0) {
        const bool pass = (tot_g <= max_mem_gib);
        std::printf("[MEM-GATE] %s (%.3f GiB %s %.3f GiB limit)\n",
                    pass ? "PASS" : "FAIL", tot_g, pass ? "<=" : ">", max_mem_gib);
        return pass;
    }
    return true;
}

static void print_usage(const char * prog) {
    std::printf(
        "Quma-5800H Bare-Metal Qwen4-35B-A3B Inference CLI (gfx90c Wave64)\n"
        "Usage: %s --model <file.quma> [options]\n\n"
        "Options:\n"
        "  --model <path>         Converted .quma model file (required)\n"
        "  --gguf <path>          Source GGUF for zero-dep BPE tokenizer (optional if --tokens used)\n"
        "  --ple <path>           PLE/Engram GGUF file (Q5_1 96B/row or IQ4_NL 72B/row)\n"
        "  --backend <name>       Compute backend: kfd | hip | vk | mock (default: kfd on Linux, hip on Windows)\n"
        "  --prompt <text>        Input prompt text (tokenized via --gguf)\n"
        "  --tokens <csv>         Explicit comma-separated prompt token IDs\n"
        "  -n <int>               Max new tokens to generate (default: 64)\n"
        "  --ctx <int>            Max KV context length (default: 4096)\n"
        "  --mtp <0..4>           Fast-MTP (blk.40) draft depth (default: 0 = pure Batch=1)\n"
        "  --no-adapt             Disable adaptive ema_acc MTP depth scaling\n"
        "  --dflash <path.qdf>    DFlash2 .qdf drafter (F16 / F16+W8 / W8A16_G32 / F16+W4 / W4A16_G32)\n"
        "  --dflash-len <1..7>    DFlash2 draft length K (verify N = 1 + K; default: 4 with --dflash)\n"
        "  --dflash-adaptive      Enable adaptive expected-gain DFlash2 depth scaling\n"
        "  --dflash-tree          Enable calibrated Tree-DFlash2 mode (vs Chain-DFlash2)\n"
        "  --dflash-temp <flt>    Tree-DFlash2 score calibration temperature (default: 2.0; 1.0 = llama.cpp)\n"
        "  --dflash-depth-pen <f> Tree-DFlash2 depth penalty (<0 = auto 0.10/0.28; 0.0 = llama.cpp)\n"
        "  --no-dflash-bypass     Disable Alg-6 unbiased EMA adaptive 0-hole Batch=1 bypass\n"
        "  --dflash-bypass-thresh <f>\n"
        "                         Override Alg-6 DFlash2 bypass threshold (<0 = auto 1.60/1.90/2.25)\n"
        "  --prefill-chunk <8|64> Alg-5 batch prefill chunk size (default: 64; use 8 for A/B baseline)\n"
        "  --vq4d-vp <s8,s10>     Override Alg-1 VQ4D OLS vp_scale (default: 1.050,1.022; 1.0,1.0 = raw)\n"
        "  --debug-pf64           Run surgical PF64 vs SEQ(N=1) layer & per-kernel bisector\n"
        "  --draft-vocab <int>    Raw prefix draft lm_head size (0 = force full 248320 vocab)\n"
        "  --draft-vocab-bilingual <int>\n"
        "                         Bilingual contiguous draft lm_head (default: 49152 for --mtp>=1 & --gguf;\n"
        "                         0 = full 248320 default for --dflash; target ALWAYS full 248320!)\n"
        "  --router-splitk <n>    Router [256,2048] Split-K factor: 1 (default), 4, or 8\n"
        "  --temp <float>         Sampling temperature (default: 0.0 = deterministic greedy)\n"
        "  --top-p <float>        Nucleus sampling probability mass in (0, 1] (default: 1.0 = off)\n"
        "  --top-k <int>          Top-K sampling cutoff (default: 0 = full vocab)\n"
        "  --presence-penalty <f> Subtract once from logits of tokens already generated (default: 0.0)\n"
        "  --frequency-penalty <f>\n"
        "                         Subtract (val * count) from logits of generated tokens (default: 0.0)\n"
        "  --repeat-penalty <f>   Repetition penalty on generated tokens (>0 div, <0 mul; default: 1.0)\n"
        "  --seed <u64>           SplitMix64 RNG seed for --temp > 0 (default: 42)\n"
        "  --no-graph             Disable static decode/verify graph capture\n"
        "  --bench                Print detailed throughput & latency telemetry\n"
        "  --debug-det            Run 2x greedy determinism + BATCH vs SEQ prefill parity gate\n"
        "  --verify-spec          Run --mtp 0 vs --mtp/--dflash parity gate (enforces first_diff = -1)\n"
        "  --eval-ppl <path|->    Run exact teacher-forced NLL/PPL over text file (or '-' for --prompt/--tokens)\n"
        "  --dump-logits <path>   Dump full-vocab .qlog logits during --eval-ppl (default FP16)\n"
        "  --dump-logits-f32      Dump FP32 logits instead of FP16 with --dump-logits\n"
        "  --max-mem-gib <float>  Hard memory gate: fail (rc=2) if VRAM_delta+GTT_delta+VmHWM > limit\n"
        "  --xray [N]             Run 40-layer coarse GPU X-Ray profile (N=1..8)\n"
        "  --xray-detail [N]      Run 40-layer fine-grained per-kernel GPU X-Ray profile (N=1..8)\n"
        "  -h, --help             Show this help message\n",
        prog);
}

static std::unique_ptr<QumaBackend> create_backend(const std::string & name) {
    if (name == "mock") {
        return std::make_unique<QumaMockBackend>();
    }
#ifdef QUMA_HAVE_KFD
    if (name == "kfd") {
        return std::make_unique<KfdBackend>();
    }
#endif
#ifdef QUMA_HAVE_HIP_WIN
    if (name == "hip") {
        auto b = std::make_unique<HipWinBackend>();
        if (!b->is_ready()) return nullptr;
        return b;
    }
#endif
#ifdef QUMA_HAVE_VK
    if (name == "vk") {
        return std::make_unique<VkBackend>();
    }
#endif
    std::fprintf(stderr,
                 "[quma-cli] Backend '%s' is not compiled into this binary (available: mock"
#ifdef QUMA_HAVE_KFD
                 ", kfd"
#endif
#ifdef QUMA_HAVE_HIP_WIN
                 ", hip"
#endif
#ifdef QUMA_HAVE_VK
                 ", vk"
#endif
                 ").\n",
                 name.c_str());
    return nullptr;
}

static void print_gen_stats(const QumaGenStats & st, int mtp_depth, int dflash_len = 0, bool dflash_tree = false) {
    const double pp_tps = (st.prefill_ms > 0.0) ? (st.prompt_tokens * 1000.0 / st.prefill_ms) : 0.0;
    const int dec_n = (st.gen_tokens > 1) ? (st.gen_tokens - 1) : 0;
    const double tg_tps = (st.decode_ms > 0.0 && dec_n > 0) ? (dec_n * 1000.0 / st.decode_ms) : 0.0;
    const double ms_tok = (dec_n > 0) ? (st.decode_ms / dec_n) : 0.0;
    std::printf("\n=== Quma-5800H Benchmark Telemetry ===\n");
    std::printf("  Prefill:  %d tok in %.2f ms (%.2f tok/s)\n", st.prompt_tokens, st.prefill_ms, pp_tps);
    std::printf("  Decode:   %d tok in %.2f ms -> %.2f ms/tok (%.2f tok/s) | PLE IO: %.2f ms\n",
                dec_n, st.decode_ms, ms_tok, tg_tps, st.ple_io_ms);
    if (dflash_len > 0 && (st.spec_rounds > 0 || st.spec_b1_bypasses > 0)) {
        const double acc_rate = (st.spec_drafted > 0)
                                    ? (100.0 * st.spec_accepted / st.spec_drafted) : 0.0;
        const double tok_per_round = (st.spec_rounds > 0)
                                    ? ((double)(st.spec_accepted + st.spec_rounds) / st.spec_rounds) : 0.0;
        std::printf("  DFlash2 (%s K=%d): rounds=%d | drafted=%d | accepted=%d (%.1f%%, %.2f tok/round) | "
                    "b1_bypasses=%d | ema=%.2f\n",
                    dflash_tree ? "Tree" : "Chain", dflash_len,
                    st.spec_rounds, st.spec_drafted, st.spec_accepted, acc_rate, tok_per_round,
                    st.spec_b1_bypasses, st.final_ema_acc);
        std::printf("  Breakdown: draft=%.2f ms | inject=%.2f ms | verify=%.2f ms | commit=%.2f ms\n",
                    st.mtp_draft_ms, st.dflash_inject_ms, st.verify_ms, st.commit_ms);
    } else if (mtp_depth > 0 && st.spec_rounds > 0) {
        const double acc_rate = (st.spec_drafted > 0)
                                    ? (100.0 * st.spec_accepted / st.spec_drafted) : 0.0;
        const double tok_per_round = (double)(st.spec_accepted + st.spec_rounds) / st.spec_rounds;
        std::printf("  Fast-MTP: rounds=%d | drafted=%d | accepted=%d (%.1f%%, %.2f tok/round) | "
                    "b1_bypasses=%d | ema_acc=%.3f\n",
                    st.spec_rounds, st.spec_drafted, st.spec_accepted, acc_rate, tok_per_round,
                    st.spec_b1_bypasses, st.final_ema_acc);
        std::printf("  Breakdown: draft=%.2f ms | verify=%.2f ms | commit=%.2f ms\n",
                    st.mtp_draft_ms, st.verify_ms, st.commit_ms);
    }
}

int main(int argc, char ** argv) {
    // Capture baseline hardware VRAM/GTT BEFORE creating KFD/DRM backend so even CWSR/ring is accounted for!
    const QumaMemSnap mem_base = sample_memory(nullptr);

    std::string model_path;
    std::string gguf_path;
    std::string ple_path;
    std::string dflash_path;
    std::string eval_ppl_path;
    std::string dump_logits_path;
    bool        dump_logits_f32     = false;
    double      max_mem_gib         = 0.0;
    bool        dflash_len_explicit = false;
#ifdef QUMA_HAVE_KFD
    std::string backend_name = "kfd";
#elif defined(QUMA_HAVE_HIP_WIN)
    std::string backend_name = "hip";
#else
    std::string backend_name = "mock";
#endif
    std::string prompt_text;
    std::vector<int32_t> prompt_ids;

    QumaEngineConfig   cfg{};
    QumaSamplingParams sp{};
    int      max_new              = 64;
    bool     do_bench             = false;
    bool     do_det               = false;
    bool     do_pf64_bisect       = false;
    bool     do_ver_spec          = false;
    bool     do_xray              = false;
    bool     do_xray_detail       = false;
    int      xray_n               = 1;
    bool     draft_vocab_explicit = false;
    int      draft_vocab_biling   = -1;

    for (int i = 1; i < argc; ++i) {
        const char * a = argv[i];
        if (std::strcmp(a, "-h") == 0 || std::strcmp(a, "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (std::strcmp(a, "--model") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if (std::strcmp(a, "--gguf") == 0 && i + 1 < argc) {
            gguf_path = argv[++i];
        } else if (std::strcmp(a, "--ple") == 0 && i + 1 < argc) {
            ple_path = argv[++i];
        } else if (std::strcmp(a, "--backend") == 0 && i + 1 < argc) {
            backend_name = argv[++i];
        } else if (std::strcmp(a, "--prompt") == 0 && i + 1 < argc) {
            prompt_text = argv[++i];
        } else if (std::strcmp(a, "--tokens") == 0 && i + 1 < argc) {
            prompt_ids.clear();
            const char * s = argv[++i];
            while (*s) {
                char * end = nullptr;
                long v = std::strtol(s, &end, 10);
                if (end == s) break;
                prompt_ids.push_back((int32_t) v);
                s = (*end == ',') ? end + 1 : end;
            }
        } else if (std::strcmp(a, "-n") == 0 && i + 1 < argc) {
            max_new = std::atoi(argv[++i]);
        } else if (std::strcmp(a, "--ctx") == 0 && i + 1 < argc) {
            cfg.max_ctx = std::atoi(argv[++i]);
        } else if (std::strcmp(a, "--mtp") == 0 && i + 1 < argc) {
            cfg.mtp_max_depth = std::atoi(argv[++i]);
        } else if (std::strcmp(a, "--no-adapt") == 0) {
            cfg.adaptive_mtp = false;
        } else if (std::strcmp(a, "--dflash") == 0 && i + 1 < argc) {
            dflash_path = argv[++i];
        } else if (std::strcmp(a, "--dflash-len") == 0 && i + 1 < argc) {
            cfg.dflash_len = std::atoi(argv[++i]);
            dflash_len_explicit = true;
        } else if (std::strcmp(a, "--dflash-adaptive") == 0) {
            cfg.dflash_adaptive = true;
        } else if (std::strcmp(a, "--dflash-tree") == 0) {
            cfg.dflash_tree = true;
        } else if (std::strcmp(a, "--dflash-temp") == 0 && i + 1 < argc) {
            cfg.dflash_tree_temp = (float) std::atof(argv[++i]);
        } else if (std::strcmp(a, "--dflash-depth-pen") == 0 && i + 1 < argc) {
            cfg.dflash_depth_pen = (float) std::atof(argv[++i]);
        } else if (std::strcmp(a, "--no-dflash-bypass") == 0) {
            cfg.dflash_bypass = false;
        } else if (std::strcmp(a, "--dflash-bypass-thresh") == 0 && i + 1 < argc) {
            cfg.dflash_bypass_thresh = (float) std::atof(argv[++i]);
        } else if (std::strcmp(a, "--prefill-chunk") == 0 && i + 1 < argc) {
            cfg.prefill_chunk = std::atoi(argv[++i]);
        } else if (std::strcmp(a, "--vq4d-vp") == 0 && i + 1 < argc) {
            float v8 = 0.0f, v10 = 0.0f;
            if (std::sscanf(argv[++i], "%f,%f", &v8, &v10) == 2) {
                cfg.vq4d_s8_vp  = v8;
                cfg.vq4d_s10_vp = v10;
            } else {
                std::fprintf(stderr, "[quma-cli] Invalid --vq4d-vp format (expected <s8,s10>, e.g. 1.050,1.022)\n");
                return 1;
            }
        } else if (std::strcmp(a, "--debug-pf64") == 0) {
            do_pf64_bisect = true;
        } else if (std::strcmp(a, "--draft-vocab") == 0 && i + 1 < argc) {
            cfg.draft_vocab      = std::atoi(argv[++i]);
            draft_vocab_explicit = true;
            draft_vocab_biling   = 0;
        } else if (std::strcmp(a, "--draft-vocab-bilingual") == 0 && i + 1 < argc) {
            draft_vocab_biling   = std::atoi(argv[++i]);
            draft_vocab_explicit = true;
            cfg.draft_vocab      = 0;
        } else if (std::strcmp(a, "--router-splitk") == 0 && i + 1 < argc) {
            cfg.router_splitk = std::atoi(argv[++i]);
        } else if (std::strcmp(a, "--temp") == 0 && i + 1 < argc) {
            sp.temperature = (float) std::atof(argv[++i]);
        } else if (std::strcmp(a, "--top-p") == 0 && i + 1 < argc) {
            sp.top_p = (float) std::atof(argv[++i]);
        } else if (std::strcmp(a, "--top-k") == 0 && i + 1 < argc) {
            sp.top_k = std::atoi(argv[++i]);
        } else if (std::strcmp(a, "--presence-penalty") == 0 && i + 1 < argc) {
            sp.presence_penalty = (float) std::atof(argv[++i]);
        } else if (std::strcmp(a, "--frequency-penalty") == 0 && i + 1 < argc) {
            sp.frequency_penalty = (float) std::atof(argv[++i]);
        } else if ((std::strcmp(a, "--repeat-penalty") == 0 || std::strcmp(a, "--repetition-penalty") == 0) && i + 1 < argc) {
            sp.repetition_penalty = (float) std::atof(argv[++i]);
        } else if (std::strcmp(a, "--seed") == 0 && i + 1 < argc) {
            sp.seed = std::strtoull(argv[++i], nullptr, 10);
        } else if (std::strcmp(a, "--no-graph") == 0) {
            cfg.use_graph = false;
        } else if (std::strcmp(a, "--bench") == 0) {
            do_bench = true;
        } else if (std::strcmp(a, "--debug-det") == 0) {
            do_det = true;
        } else if (std::strcmp(a, "--verify-spec") == 0) {
            do_ver_spec = true;
        } else if (std::strcmp(a, "--eval-ppl") == 0 && i + 1 < argc) {
            eval_ppl_path = argv[++i];
        } else if (std::strcmp(a, "--dump-logits") == 0 && i + 1 < argc) {
            dump_logits_path = argv[++i];
        } else if (std::strcmp(a, "--dump-logits-f32") == 0) {
            dump_logits_f32 = true;
        } else if (std::strcmp(a, "--max-mem-gib") == 0 && i + 1 < argc) {
            max_mem_gib = std::atof(argv[++i]);
        } else if (std::strcmp(a, "--xray") == 0) {
            do_xray = true;
            if (i + 1 < argc && argv[i + 1][0] >= '1' && argv[i + 1][0] <= '8' && argv[i + 1][1] == '\0') {
                xray_n = std::atoi(argv[++i]);
            }
        } else if (std::strcmp(a, "--xray-detail") == 0) {
            do_xray        = true;
            do_xray_detail = true;
            if (i + 1 < argc && argv[i + 1][0] >= '1' && argv[i + 1][0] <= '8' && argv[i + 1][1] == '\0') {
                xray_n = std::atoi(argv[++i]);
            }
        } else {
            std::fprintf(stderr, "[quma-cli] Unknown argument: %s\n", a);
            print_usage(argv[0]);
            return 1;
        }
    }

    if (model_path.empty()) {
        std::fprintf(stderr, "[quma-cli] --model <file.quma> is required.\n");
        print_usage(argv[0]);
        return 1;
    }
    if (!std::isfinite(sp.temperature) || !std::isfinite(sp.top_p) ||
        !std::isfinite(sp.presence_penalty) || !std::isfinite(sp.frequency_penalty) ||
        !std::isfinite(sp.repetition_penalty) || sp.repetition_penalty <= 0.0f) {
        std::fprintf(stderr, "[quma-cli] Invalid sampling/penalty parameters (all floats must be finite, --repeat-penalty > 0).\n");
        return 1;
    }

    auto backend = create_backend(backend_name);
    if (!backend) return 1;
    if (!backend->load_module(kQumaGfx90cHsaco, kQumaGfx90cHsacoSize)) {
        std::fprintf(stderr, "[quma-cli] Failed to load embedded gfx90c 138-kernel HSACO (%zu bytes).\n",
                     kQumaGfx90cHsacoSize);
        return 1;
    }

    QumaTokenizer tok;
    bool has_tok = false;
    if (!gguf_path.empty()) {
        has_tok = tok.load_from_gguf(gguf_path.c_str());
        if (!has_tok) {
            std::fprintf(stderr, "[quma-cli] Failed to load tokenizer from %s\n", gguf_path.c_str());
            return 1;
        }
    }

    if (!eval_ppl_path.empty() && eval_ppl_path != "-") {
        if (!has_tok) {
            std::fprintf(stderr, "[quma-cli] --eval-ppl <file> requires --gguf <tokenizer.gguf> (or use --eval-ppl - with --tokens).\n");
            return 1;
        }
        std::ifstream ifs(eval_ppl_path, std::ios::binary);
        if (!ifs) {
            std::fprintf(stderr, "[quma-cli] Failed to open --eval-ppl file: %s\n", eval_ppl_path.c_str());
            return 1;
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        prompt_ids = tok.encode(oss.str(), true);
    } else if (prompt_ids.empty()) {
        if (!prompt_text.empty()) {
            if (!has_tok) {
                std::fprintf(stderr, "[quma-cli] --prompt requires --gguf <tokenizer.gguf> (or pass --tokens).\n");
                return 1;
            }
            prompt_ids = tok.encode(prompt_text, true);
        } else {
            // Default Qwen4 ChatML sanity prompt
            prompt_ids = { 248045, 846, 198, 9454, 11, 1879, 248046, 198, 248045, 74455, 198, 248068, 198 };
        }
    }

    if (!dflash_path.empty() && !dflash_len_explicit) {
        cfg.dflash_len = 4; // Clean default K=4 (verify N=5) when --dflash is passed without --dflash-len
    }

    QumaEngine engine;
    if (!engine.init(*backend, model_path.c_str(), ple_path.empty() ? nullptr : ple_path.c_str(), cfg)) {
        std::fprintf(stderr, "[quma-cli] Engine init failed.\n");
        return 1;
    }

    if (!dflash_path.empty()) {
        if (!engine.load_dflash(dflash_path.c_str())) {
            std::fprintf(stderr, "[quma-cli] Failed to load DFlash2 model: %s\n", dflash_path.c_str());
            return 1;
        }
        const auto & dh = engine.dflash().hdr;
        std::printf("[quma-cli] DFlash2: %s (%s, %s K=%d, adapt=%d, bypass=%d@%.2f, ring=2048) | GPU=%.1f MiB (%s), CPU_pread=%.1f MiB (2 MiB cache) | "
                    "taps=[%d,%d,%d,%d,%d] mask=%d\n",
                    dflash_path.c_str(),
                    engine.dflash().format_name(),
                    engine.config().dflash_tree ? "Tree" : "Chain",
                    engine.config().dflash_len,
                    engine.config().dflash_adaptive ? 1 : 0,
                    engine.config().dflash_bypass ? 1 : 0,
                    engine.dflash_bypass_threshold(engine.config().dflash_len, engine.config().dflash_tree),
                    engine.dflash_gpu_bytes() / 1048576.0,
                    engine.dflash().gpu_buf.is_vram ? "VRAM" : "GTT",
                    dh.cpu_arena_bytes / 1048576.0,
                    dh.target_layers[0], dh.target_layers[1], dh.target_layers[2],
                    dh.target_layers[3], dh.target_layers[4], dh.mask_token_id);
    }

    const bool wants_mtp_spec = (engine.config().mtp_max_depth > 0 || (do_ver_spec && !engine.has_dflash())) &&
                                engine.model().mtp.present;
    const bool wants_spec     = wants_mtp_spec || (engine.has_dflash() && engine.config().dflash_len > 0);
    // Auto-bilingual 48K ONLY for blk.40 Fast-MTP; DFlash2 defaults to Full 248K (0 extra VRAM/VmHWM & higher code acc!)
    if (!draft_vocab_explicit && wants_mtp_spec && has_tok) {
        draft_vocab_biling = 49152;
    }
    if (draft_vocab_biling > 0) {
        if (!has_tok) {
            std::fprintf(stderr, "[quma-cli] WARN: --draft-vocab-bilingual requires --gguf tokenizer; using full vocab.\n");
        } else {
            auto biling_ids = tok.build_bilingual_draft_ids((uint32_t) draft_vocab_biling);
            if (!biling_ids.empty()) {
                double slice_ms = 0.0;
                if (engine.set_draft_vocab_map(biling_ids, &slice_ms)) {
                    uint32_t n_ctrl = 0, n_non = 0, n_cjk = 0;
                    tok.count_bilingual_stats(biling_ids, n_ctrl, n_non, n_cjk);
                    std::printf("[quma-cli] Draft lm_head: bilingual %u/%u (ctrl=%u, non-CJK=%u, CJK=%u | "
                                "%.1f MiB UMA sliced in %.1f ms; target ALWAYS full %u!)\n",
                                engine.active_draft_vocab(), engine.header().vocab_size,
                                n_ctrl, n_non, n_cjk,
                                engine.draft_lm_bytes() / 1048576.0, slice_ms,
                                engine.header().vocab_size);
                } else {
                    std::fprintf(stderr, "[quma-cli] WARN: Bilingual draft lm_head slicing failed; falling back to full vocab.\n");
                }
            }
        }
    } else if (engine.config().draft_vocab > 0 && wants_spec) {
        std::printf("[quma-cli] Draft lm_head: prefix %u/%u (target ALWAYS full %u)\n",
                    engine.active_draft_vocab(), engine.header().vocab_size, engine.header().vocab_size);
    }

    std::printf("[quma-cli] Backend: %s | Model: %s (layers=%u, vocab=%u, moe_mode=%u, lm=%s, mtp=%u, pf_chunk=%d, vq4d_vp=%.3f/%.3f, router_sk=%d)\n",
                backend->device_name().c_str(), model_path.c_str(),
                engine.header().n_layers, engine.header().vocab_size,
                engine.header().moe_mode,
                (engine.model().lm_head.dtype == QUMA_LM4_I8_G32_SOA) ? "LM4_i8" : "W4G32",
                engine.header().has_mtp,
                engine.prefill_64_active() ? 64 : 8,
                engine.config().vq4d_s8_vp, engine.config().vq4d_s10_vp,
                engine.config().router_splitk);
    std::printf("[quma-cli] Arenas: UMA=%.2f GiB, GTT=%.2f GiB, State=%.1f MiB, Scratch=%.1f MiB, DraftLM=%.1f MiB (ctx=%d)\n",
                engine.header().uma_arena_bytes / 1073741824.0,
                (engine.header().gpu_arena_bytes - engine.header().uma_arena_bytes) / 1073741824.0,
                engine.state_bytes() / 1048576.0,
                engine.scratch_bytes() / 1048576.0,
                engine.draft_lm_bytes() / 1048576.0,
                engine.config().max_ctx);

    if (!eval_ppl_path.empty()) {
        QumaPplStats ps{};
        const char * dump_p = dump_logits_path.empty() ? nullptr : dump_logits_path.c_str();
        if (!engine.eval_ppl(prompt_ids, ps, dump_p, !dump_logits_f32)) {
            std::fprintf(stderr, "[quma-cli] --eval-ppl failed.\n");
            return 1;
        }
        const double tps = (ps.eval_ms > 0.0) ? (ps.n_scored * 1000.0 / ps.eval_ms) : 0.0;
        std::printf("\n=== Quma-5800H Exact Perplexity Evaluation ===\n");
        std::printf("  Tokens:   %d total (%d scored) in %.2f ms (%.2f tok/s | PLE IO: %.2f ms)\n",
                    ps.n_tokens, ps.n_scored, ps.eval_ms, tps, ps.ple_io_ms);
        std::printf("  Metrics:  mean_nll=%.6f | PPL=%.4f | Top-1=%.2f%% (%d/%d)\n",
                    ps.mean_nll, ps.ppl,
                    ps.n_scored > 0 ? (100.0 * ps.top1_hits / ps.n_scored) : 0.0,
                    ps.top1_hits, ps.n_scored);
        if (dump_p) {
            std::printf("  Logits:   dumped %s (%s, [%d, %u])\n",
                        dump_p, dump_logits_f32 ? "FP32" : "FP16", ps.n_scored, engine.header().vocab_size);
        }
        const QumaMemSnap mem_peak = sample_memory(backend.get());
        const bool mem_ok = report_mem_and_gate(mem_base, mem_peak, max_mem_gib);
        return mem_ok ? 0 : 2;
    }

    if (do_xray) {
        QumaXrayStats xs{};
        if (!engine.profile_xray(xray_n, xs, do_xray_detail)) {
            std::fprintf(stderr, "[quma-cli] X-Ray profile failed.\n");
            return 1;
        }
        const double inv = (xs.total_ms > 0.0) ? (100.0 / xs.total_ms) : 0.0;
        std::printf("\n=== Quma-5800H 40-Layer GPU X-Ray Profile (N=%d%s) ===\n",
                    xs.N, xs.has_detail ? ", DETAILED" : "");
        std::printf("  1-Sync Graph E2E: %7.2f ms (%.2f tok/s)\n",
                    xs.graph_e2e_ms, xs.graph_e2e_ms > 0.0 ? (xs.N * 1000.0 / xs.graph_e2e_ms) : 0.0);
        std::printf("  PLE (L1):        %7.2f ms (%4.1f%%)\n", xs.ple_ms,     xs.ple_ms     * inv);
        std::printf("  HC-4 (80x):      %7.2f ms (%4.1f%%)\n", xs.hc_ms,      xs.hc_ms      * inv);
        std::printf("  GDN Dense (30L): %7.2f ms (%4.1f%%)\n", xs.gdn_mm_ms,  xs.gdn_mm_ms  * inv);
        std::printf("  GDN Rec   (30L): %7.2f ms (%4.1f%%)\n", xs.gdn_rec_ms, xs.gdn_rec_ms * inv);
        std::printf("  QSA Dense (10L): %7.2f ms (%4.1f%%)\n", xs.qsa_mm_ms,  xs.qsa_mm_ms  * inv);
        std::printf("  QSA Attn  (10L): %7.2f ms (%4.1f%%)\n", xs.qsa_att_ms, xs.qsa_att_ms * inv);
        std::printf("  Router+Quant:    %7.2f ms (%4.1f%%)\n", xs.router_ms,  xs.router_ms  * inv);
        std::printf("  MoE GU    (40L): %7.2f ms (%4.1f%%)\n", xs.moe_gu_ms,  xs.moe_gu_ms  * inv);
        std::printf("  MoE Mid   (40L): %7.2f ms (%4.1f%%)\n", xs.moe_mid_ms, xs.moe_mid_ms * inv);
        std::printf("  MoE DN    (40L): %7.2f ms (%4.1f%%)\n", xs.moe_dn_ms,  xs.moe_dn_ms  * inv);
        std::printf("  SharedExp (40L): %7.2f ms (%4.1f%%)\n", xs.shexp_ms,   xs.shexp_ms   * inv);
        std::printf("  Final Head+LM:   %7.2f ms (%4.1f%%)\n", xs.head_ms,    xs.head_ms    * inv);
        std::printf("  SUM (per-op):    %7.2f ms (%.2f tok/s)\n",
                    xs.total_ms, xs.total_ms > 0.0 ? (xs.N * 1000.0 / xs.total_ms) : 0.0);

        if (xs.has_detail) {
            auto row = [&](const char * label, int calls, double ms) {
                const double us_call = (calls > 0) ? (ms * 1000.0 / calls) : 0.0;
                std::printf("    %-20s (%2dx): %7.2f ms (%6.1f us/call | %4.1f%%)\n",
                            label, calls, ms, us_call, ms * inv);
            };
            std::printf("\n--- Fine-Grained Sub-Op Breakdown (N=%d) ---\n", xs.N);
            std::printf("  [HC-4 (80L)]\n");
            row("hc_init",           1,  xs.hc_init_ms);
            row("hc_norm_quant",     80, xs.hc_norm_ms);
            row("hc_down_sk16",      80, xs.hc_down_ms);
            row("hc_lo_reduce_sk16", 80, xs.hc_lo_red_ms);
            row("hc_up_pre",         80, xs.hc_up_ms);
            row("hc_post",           40, xs.hc_post_ms);
            std::printf("  [GDN (30L)]\n");
            row("gdn_quant_in_g32",  30, xs.gdn_quant_in_ms);
            row("gdn_qkvz",          30, xs.gdn_qkvz_ms);
            row("gdn_ba_f16",        30, xs.gdn_ba_ms);
            row("gdn_conv_silu",     30, xs.gdn_conv_ms);
            row("gdn_rec_seq",       30, xs.gdn_rec_only_ms);
            row("gdn_norm_gated",    30, xs.gdn_norm_ms);
            row("gdn_quant_out_g32", 30, xs.gdn_quant_o_ms);
            row("gdn_ssm_out",       30, xs.gdn_out_ms);
            std::printf("  [QSA (10L)]\n");
            row("qsa_quant_in_g32",  10, xs.qsa_quant_in_ms);
            row("qsa_qkv",           10, xs.qsa_qkv_ms);
            row("qsa_prep_rope_kv",  10, xs.qsa_prep_ms);
            row("qsa_gqa_gated",     10, xs.qsa_gqa_ms);
            row("qsa_quant_out_g32", 10, xs.qsa_quant_o_ms);
            row("qsa_attn_o",        10, xs.qsa_out_ms);
            std::printf("  [Router + MoE (40L)]\n");
            row("router_f16",        40, xs.router_f16_ms);
            row("router_topk_dedup", 40, xs.router_topk_ms);
            row("moe_quant_gu",      40, xs.moe_quant_gu_ms);
            row("moe_gu",            40, xs.moe_gu_ms);
            row("moe_quant_dn",      40, xs.moe_quant_dn_ms);
            row("moe_dn",            40, xs.moe_dn_only_ms);
            row("moe_reduce_det",    40, xs.moe_reduce_ms);
            std::printf("  [SharedExp (40L)]\n");
            row("shexp_quant_g32",   40, xs.shexp_quant_ms);
            row("shexp_gu_sk4",      40, xs.shexp_gu_ms);
            row("shexp_reduce_sk4",  40, xs.shexp_red_ms);
            row("shexp_dn",          40, xs.shexp_dn_ms);
            row("shexp_gate_post",   40, xs.shexp_gate_ms);
            std::printf("  [Final Head + LM]\n");
            row("head_hc_mix",       1,  xs.head_hc_ms);
            row("head_quant_g32",    1,  xs.head_quant_ms);
            row("lm_head_248k",      1,  xs.lm_head_ms);
            row("argmax_vocab",      1,  xs.argmax_ms);
            std::printf("  [Aggregate Quant Totals]\n");
            std::printf("    quant_g32_total (121x): %7.2f ms (%4.1f%%) | quant_g64/fwht (80x): %7.2f ms (%4.1f%%)\n",
                        xs.quant_g32_ms, xs.quant_g32_ms * inv, xs.quant_g64_ms, xs.quant_g64_ms * inv);
        }
        const QumaMemSnap mem_peak = sample_memory(backend.get());
        const bool mem_ok = report_mem_and_gate(mem_base, mem_peak, max_mem_gib);
        return mem_ok ? 0 : 2;
    }

    if (do_pf64_bisect) {
        if (!engine.debug_bisect_pf64(prompt_ids)) {
            std::fprintf(stderr, "[quma-cli] --debug-pf64 failed.\n");
            return 1;
        }
        return 0;
    }

    if (do_det) {
        int first_diff = -1;
        float bs_max_diff = 0.0f;
        const bool ok = engine.verify_determinism(prompt_ids, max_new, first_diff, bs_max_diff, sp);
        std::printf("[quma-cli] --debug-det (temp=%.2f top_p=%.2f top_k=%d pen=[%.2f,%.2f,%.2f] seed=%llu): "
                    "%s | 2x_first_diff=%d | batch_vs_seq_max_diff=%.6e\n",
                    sp.temperature, sp.top_p, sp.top_k,
                    sp.presence_penalty, sp.frequency_penalty, sp.repetition_penalty,
                    (unsigned long long) sp.seed,
                    ok ? "PASS" : "FAIL", first_diff, bs_max_diff);
        if (!ok && engine.prefill_64_active() && bs_max_diff > 1e-4f) {
            (void) engine.debug_bisect_pf64(prompt_ids);
        }
        const QumaMemSnap mem_peak = sample_memory(backend.get());
        const bool mem_ok = report_mem_and_gate(mem_base, mem_peak, max_mem_gib);
        return (ok && mem_ok) ? 0 : (ok ? 2 : 1);
    }

    if (do_ver_spec) {
        const bool is_df2 = (engine.has_dflash() && engine.config().dflash_len > 0);
        const int depth = is_df2 ? engine.config().dflash_len : ((cfg.mtp_max_depth > 0) ? cfg.mtp_max_depth : 2);
        int first_diff = -1;
        QumaGenStats b1_st{}, sp_st{};
        const bool ok = engine.verify_speculative_parity(prompt_ids, max_new, depth, first_diff, &b1_st, &sp_st, sp);
        if (is_df2) {
            std::printf("[quma-cli] --verify-spec (--mtp 0 vs --dflash-len %d %s | temp=%.2f top_p=%.2f top_k=%d pen=[%.2f,%.2f,%.2f] seed=%llu): "
                        "%s | first_diff=%d\n",
                        depth, engine.config().dflash_tree ? "Tree" : "Chain",
                        sp.temperature, sp.top_p, sp.top_k,
                        sp.presence_penalty, sp.frequency_penalty, sp.repetition_penalty,
                        (unsigned long long) sp.seed,
                        ok ? "PASS" : "FAIL", first_diff);
        } else {
            std::printf("[quma-cli] --verify-spec (--mtp 0 vs --mtp %d | temp=%.2f top_p=%.2f top_k=%d pen=[%.2f,%.2f,%.2f] seed=%llu): "
                        "%s | first_diff=%d\n",
                        depth,
                        sp.temperature, sp.top_p, sp.top_k,
                        sp.presence_penalty, sp.frequency_penalty, sp.repetition_penalty,
                        (unsigned long long) sp.seed,
                        ok ? "PASS" : "FAIL", first_diff);
        }
        if (do_bench) {
            print_gen_stats(b1_st, 0, 0, false);
            print_gen_stats(sp_st, is_df2 ? 0 : depth, is_df2 ? depth : 0, engine.config().dflash_tree);
        }
        const QumaMemSnap mem_peak = sample_memory(backend.get());
        const bool mem_ok = report_mem_and_gate(mem_base, mem_peak, max_mem_gib);
        return (ok && mem_ok) ? 0 : (ok ? 2 : 1);
    }

    std::vector<int32_t> out_toks;
    QumaGenStats st{};
    if (!engine.generate(prompt_ids, max_new, sp, out_toks, &st)) {
        std::fprintf(stderr, "[quma-cli] Generation failed.\n");
        return 1;
    }

    if (has_tok) {
        std::printf("\n%s\n", tok.decode(out_toks, false).c_str());
    } else {
        std::printf("TOKENS (%zu):", out_toks.size());
        for (size_t i = 0; i < out_toks.size(); ++i) {
            std::printf("%s%d", i == 0 ? " " : ",", out_toks[i]);
        }
        std::printf("\n");
    }

    if (do_bench) {
        print_gen_stats(st, engine.config().mtp_max_depth,
                        engine.has_dflash() ? engine.config().dflash_len : 0,
                        engine.config().dflash_tree);
    }
    const QumaMemSnap mem_peak = sample_memory(backend.get());
    const bool mem_ok = report_mem_and_gate(mem_base, mem_peak, max_mem_gib);
    return mem_ok ? 0 : 2;
}
