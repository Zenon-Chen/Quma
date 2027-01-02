// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-XeLP -- Zero-Dependency Intel Gen12.2 Xe-LP (UHD Graphics 770) Inference Engine CLI
//   - Strictly KERNEL32.dll-ONLY static import (dynamic LoadLibraryA ze_loader.dll + lazy OpenCL.dll)
//   - Hard Gate #1: Locked PCI 0x8086:0x4680 (0% NVIDIA RTX A4000!)
//   - Hard Gate #6: <= 11.20 GiB explicit VRAM / <= 12.00 GiB total runtime memory (ZERO MapViewOfFile!)

#include "quma_xelp_engine.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <chrono>

static void print_usage(const char * prog) {
    std::printf(
        "Quma-XeLP -- Zero-Dependency Intel UHD Graphics 770 (Gen12.2 Xe-LP) LLM + DFlash2 Engine\n"
        "Usage: %s [options]\n\n"
        "Modes:\n"
        "  --compile-only         Compile & audit all 93 OpenCL kernels -> ZEBin cache (0 B spill gate) and exit\n"
        "  --synthetic-gate       Run full 40L UHD 770 zero-SLM + 5L DFlash2 synthetic gate (no model files)\n"
        "  --debug-det            Run repeat determinism + BATCH vs SEQ (N=2..8) check on -m model\n"
        "  --verify-batch-seq     Alias for --debug-det\n"
        "  --verify-spec          Compare Speculative Tree vs pure N=1 golden output (first_diff = -1)\n\n"
        "Model & Paths:\n"
        "  -m, --model <path>     Path to Qwen4-35B-A3B .quma v3 (or legacy v2) model file\n"
        "  --ple <path>           Path to Qwen4 PLE IQ4_NL GGUF file (optional; QD=16 OVERLAPPED)\n"
        "  --draft <path>         Path to DFlash2 draft model (.safetensors BF16 or .gguf Q8_0/Q4_0)\n"
        "  --tokenizer <path>     Explicit tiktoken.model / GGUF tokenizer path (auto-detected if omitted)\n"
        "  --kernels-dir <dir>    Directory containing xelp_k_*.cl (auto-discovered if omitted)\n"
        "  --cache-dir <dir>      ZEBin native cache directory (default: .\\xelp_cache)\n"
        "  --pci-did <hex>        Lock specific Intel Gen12 Xe-LP iGPU PCI Device ID (0 = auto, prefers 0x4680)\n\n"
        "Generation & Tuning:\n"
        "  -p, --prompt <text>    Input prompt text (UTF-8)\n"
        "  -f, --file <path>      Load UTF-8 input prompt from file\n"
        "  --system <text>        Optional system prompt (enables Qwen4 chat template)\n"
        "  --chat                 Wrap prompt in canonical Qwen4 anti-injection chat template\n"
        "  --no-think             Disable <think> reasoning block in --chat mode\n"
        "  -n, --n-predict <N>    Max tokens to generate (default: 128)\n"
        "  --ctx <N>              Max Target KV context length: 256..32768 (default: 4096)\n"
        "  --prefill-chunk <N>    Prefill chunk size: 16, 64, or 128 (default: 64, WDDM TDR-safe)\n"
        "  --vram-limit-gb <f>    Explicit GPU VRAM safety cap in GiB (default: 26.0; use 11.2 for <=12 GiB mode)\n"
        "  --no-spec              Disable DFlash2 speculative decoding (pure N=1 decode)\n"
        "  --no-tree              Use linear chain instead of calibrated DFlash2 candidate tree\n"
        "  --no-adapt             Disable ema_acc adaptive tree budget & low-acc N=1 bypass\n"
        "  --bypass-ema <float>   Manual low-acc N=1 bypass EMA threshold (default: auto PR #12 ratio-calibrated, init 2.20)\n"
        "  --tree-temp <float>    Calibrated tree softmax temperature (default: 1.0)\n"
        "  --depth-pen <float>    Calibrated tree depth penalty (default: -1.0)\n"
        "  --max-verify-n <2..8>  Max target verify batch N (default: 8)\n"
        "  --draft-vocab <N>      Fixed DFlash2 draft vocab rows (0 = auto 98304->163840->248320)\n"
        "  --out-sk <1|2|4>       gdn_out & attn_o [2048,4096] Split-K for N<=8 (default: 2)\n"
        "  --shexp-gu-sk <1|2|4|8> SharedExp gate/up [1024,2048] Split-K (default: 4)\n"
        "  --shexp-dn-sk <1|2|4>  SharedExp down [2048,512] Split-K for N<=8 (default: 2)\n"
        "  --hc-down-sk <4|8|16>  HC down [256,8192] Split-K (default: 8)\n"
        "  --no-flash-gqa         Disable 16x-KV-reuse SLM-tiled FA2 Prefill (A/B knob)\n"
        "  --no-gdn-defer         Disable PR #5 4-step deferred GDN rank-1 writeback (A/B knob)\n"
        "  --no-moe-w4s-gu-opt    Disable fused gate+up X_q8 reuse for W4_SYM_G256 MoE GU (default: ON)\n"
        "  --no-moe-w4s-dn-m16    Disable 2xM 128-row/WG for W4_SYM_G256 MoE DN (default: ON)\n"
        "  --two-fence-cd         Use separate fences for cl_commit & cl_draft (A/B knob)\n"
        "  --temp <float>             Sampling temperature (default: 0.0 = exact greedy; >0 = exact deterministic-tree spec sampling)\n"
        "  --top-p <float>            Nucleus sampling top-p when --temp > 0 (default: 1.0)\n"
        "  --top-k <int>              Top-k sampling when --temp > 0 (default: 0 = disabled / full vocab)\n"
        "  --presence-penalty <f>     Presence penalty over request-generated tokens (default: 0.0)\n"
        "  --frequency-penalty <f>    Frequency penalty over request-generated tokens (default: 0.0)\n"
        "  --repeat-penalty <f>       Repetition penalty over request-generated tokens (>0 div, <=0 mul; default: 1.0 = off)\n"
        "  --seed <uint64>            Deterministic SplitMix64 PRNG seed for sampling (default: 42)\n"
        "                             (Qwen4 presets -- Thinking: --temp 1.0 --top-p 0.95 --top-k 20 --presence-penalty 0.0;\n"
        "                                              Non-thinking: --temp 0.7 --top-p 0.80 --top-k 20 --presence-penalty 1.5)\n"
        "  --no-isolate-jit       Compile ZEBin in-process instead of isolated JIT child process\n"
        "  --xray                 Capture and print L0 hardware timestamp breakdown\n"
        "  --mem-report           Print full VRAM + K32GetProcessMemoryInfo ledger (default: ON)\n"
        "  --no-mem-report        Suppress verbose memory ledger\n"
        "  -h, --help             Show this help message\n",
        prog);
}

static std::string xelp_wstr_to_utf8(const std::wstring & ws) {
    if (ws.empty()) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, ws.data(), (int) ws.size(), nullptr, 0, nullptr, nullptr);
    if (n <= 0) return {};
    std::string out((size_t) n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, ws.data(), (int) ws.size(), out.data(), n, nullptr, nullptr);
    return out;
}

static std::vector<std::string> xelp_get_utf8_argv(int argc, char ** argv) {
    const wchar_t * p = GetCommandLineW();
    if (!p || !*p) {
        std::vector<std::string> fb;
        fb.reserve((size_t) argc);
        for (int i = 0; i < argc; ++i) fb.emplace_back(argv[i]);
        return fb;
    }
    std::vector<std::string> args;
    while (*p == L' ' || *p == L'\t') ++p;
    {
        std::wstring prog;
        bool in_q = false;
        while (*p) {
            if (*p == L'"') { in_q = !in_q; ++p; }
            else if (!in_q && (*p == L' ' || *p == L'\t')) break;
            else prog.push_back(*p++);
        }
        args.push_back(xelp_wstr_to_utf8(prog));
    }
    while (*p) {
        while (*p == L' ' || *p == L'\t') ++p;
        if (!*p) break;
        std::wstring cur;
        bool in_q = false;
        while (*p) {
            if (!in_q && (*p == L' ' || *p == L'\t')) break;
            size_t n_bs = 0;
            while (*p == L'\\') { ++n_bs; ++p; }
            if (*p == L'"') {
                cur.append(n_bs / 2, L'\\');
                if ((n_bs & 1u) != 0u) { cur.push_back(L'"'); ++p; }
                else if (in_q && p[1] == L'"') { cur.push_back(L'"'); p += 2; }
                else { in_q = !in_q; ++p; }
            } else {
                cur.append(n_bs, L'\\');
                if (*p && (in_q || (*p != L' ' && *p != L'\t'))) cur.push_back(*p++);
            }
        }
        args.push_back(xelp_wstr_to_utf8(cur));
    }
    return args;
}

static bool xelp_read_utf8_prompt_file(const std::string & path, std::string & out) {
    int wn = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    if (wn <= 0) return false;
    std::wstring wpath((size_t)(wn - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, &wpath[0], wn);
    FILE * fp = _wfopen(wpath.c_str(), L"rb");
    if (!fp) return false;
    _fseeki64(fp, 0, SEEK_END);
    int64_t sz = _ftelli64(fp);
    if (sz < 0) { std::fclose(fp); return false; }
    _fseeki64(fp, 0, SEEK_SET);
    out.assign((size_t) sz, '\0');
    if (sz > 0 && std::fread(out.data(), 1, (size_t) sz, fp) != (size_t) sz) {
        std::fclose(fp);
        return false;
    }
    std::fclose(fp);
    // Strip UTF-8 BOM if present
    if (out.size() >= 3 && (uint8_t) out[0] == 0xEFu && (uint8_t) out[1] == 0xBBu && (uint8_t) out[2] == 0xBFu) {
        out.erase(0, 3);
    }
    return true;
}

int main(int argc, char ** argv) {
    SetConsoleOutputCP(CP_UTF8);
    const std::vector<std::string> utf8_args = xelp_get_utf8_argv(argc, argv);
    const int n_args = (int) utf8_args.size();
    const char * prog_name = (n_args > 0) ? utf8_args[0].c_str() : "quma_xelp.exe";

    // Handle isolated JIT child subprocess BEFORE any Level Zero initialization!
    if (n_args == 8 && utf8_args[1] == "--internal-compile-zebin") {
        const size_t   min_k  = (size_t)   std::strtoull(utf8_args[4].c_str(), nullptr, 0);
        const uint32_t vid    = (uint32_t) std::strtoul(utf8_args[5].c_str(),  nullptr, 0);
        const uint32_t did    = (uint32_t) std::strtoul(utf8_args[6].c_str(),  nullptr, 0);
        const bool     strict = (std::atoi(utf8_args[7].c_str()) != 0);
        return XeLpRuntime::run_internal_compile_subprocess(
            utf8_args[2].c_str(), utf8_args[3].c_str(), min_k, vid, did, strict);
    }

    XeLpEngineConfig cfg{};
    std::string prompt_text = "Explain how vector quantized weights accelerate LLM inference on integrated GPUs in three concise points.";
    std::string prompt_file;
    std::string system_text;
    int32_t n_predict       = 128;
    bool    compile_only    = false;
    bool    synthetic_gate  = false;
    bool    debug_det       = false;
    bool    verify_spec     = false;
    bool    use_chat        = false;
    bool    enable_thinking = true;

    for (int i = 1; i < n_args; ++i) {
        const std::string & arg = utf8_args[(size_t) i];
        auto need_val = [&](const char * opt) -> const char * {
            if (i + 1 >= n_args) {
                std::fprintf(stderr, "[Quma-XeLP] Missing value for %s\n", opt);
                std::exit(1);
            }
            return utf8_args[(size_t)(++i)].c_str();
        };

        if (arg == "-h" || arg == "--help") {
            print_usage(prog_name);
            return 0;
        } else if (arg == "--compile-only") {
            compile_only = true;
        } else if (arg == "--synthetic-gate") {
            synthetic_gate = true;
        } else if (arg == "--debug-det" || arg == "--verify-batch-seq") {
            debug_det = true;
        } else if (arg == "--verify-spec") {
            verify_spec = true;
        } else if (arg == "-m" || arg == "--model") {
            cfg.model_path = need_val(arg.c_str());
        } else if (arg == "--ple") {
            cfg.ple_path = need_val(arg.c_str());
        } else if (arg == "--draft") {
            cfg.draft_path = need_val(arg.c_str());
        } else if (arg == "--tokenizer") {
            cfg.tokenizer_path = need_val(arg.c_str());
        } else if (arg == "--kernels-dir") {
            cfg.kernels_dir = need_val(arg.c_str());
        } else if (arg == "--cache-dir") {
            cfg.cache_dir = need_val(arg.c_str());
        } else if (arg == "--pci-did") {
            cfg.pci_did = (uint32_t) std::strtoul(need_val(arg.c_str()), nullptr, 0);
        } else if (arg == "-p" || arg == "--prompt") {
            prompt_text = need_val(arg.c_str());
            prompt_file.clear();
        } else if (arg == "-f" || arg == "--file") {
            prompt_file = need_val(arg.c_str());
        } else if (arg == "--system") {
            system_text = need_val(arg.c_str());
            use_chat = true;
        } else if (arg == "--chat") {
            use_chat = true;
        } else if (arg == "--no-think") {
            enable_thinking = false;
        } else if (arg == "-n" || arg == "--n-predict") {
            n_predict = std::atoi(need_val(arg.c_str()));
            if (n_predict < 1) n_predict = 1;
        } else if (arg == "--ctx") {
            cfg.max_ctx = std::atoi(need_val(arg.c_str()));
            if (cfg.max_ctx < 256) cfg.max_ctx = 256;
            if (cfg.max_ctx > 32768) {
                std::fprintf(stderr, "[Quma-XeLP] Clamping --ctx %d to 32768\n", cfg.max_ctx);
                cfg.max_ctx = 32768;
            }
        } else if (arg == "--prefill-chunk") {
            cfg.prefill_chunk = std::atoi(need_val(arg.c_str()));
            if (cfg.prefill_chunk != 16 && cfg.prefill_chunk != 64 && cfg.prefill_chunk != 128) {
                std::fprintf(stderr, "[Quma-XeLP] --prefill-chunk must be 16, 64, or 128 (got %d)\n", cfg.prefill_chunk);
                return 1;
            }
        } else if (arg == "--vram-limit-gb") {
            const double gb = std::atof(need_val(arg.c_str()));
            if (gb < 1.0 || gb > 30.0) {
                std::fprintf(stderr, "[Quma-XeLP] --vram-limit-gb must be in [1.0, 30.0]\n");
                return 1;
            }
            cfg.vram_limit_bytes = (uint64_t)(gb * 1073741824.0);
        } else if (arg == "--bypass-ema") {
            cfg.bypass_ema_thresh = (float) std::atof(need_val(arg.c_str()));
            cfg.bypass_ema_manual = true;
        } else if (arg == "--no-spec") {
            cfg.use_spec = false;
        } else if (arg == "--no-tree") {
            cfg.use_tree = false;
        } else if (arg == "--no-adapt") {
            cfg.adapt_spec = false;
        } else if (arg == "--tree-temp") {
            cfg.tree_temp = (float) std::atof(need_val(arg.c_str()));
        } else if (arg == "--depth-pen") {
            cfg.depth_pen = (float) std::atof(need_val(arg.c_str()));
        } else if (arg == "--max-verify-n") {
            cfg.max_verify_n = std::atoi(need_val(arg.c_str()));
            if (cfg.max_verify_n < 2) cfg.max_verify_n = 2;
            if (cfg.max_verify_n > XELP_MAX_VERIFY_N) cfg.max_verify_n = XELP_MAX_VERIFY_N;
        } else if (arg == "--draft-vocab") {
            cfg.draft_vocab_opt = std::atoi(need_val(arg.c_str()));
        } else if (arg == "--out-sk") {
            cfg.out_sk = std::atoi(need_val(arg.c_str()));
            if (cfg.out_sk != 1 && cfg.out_sk != 2 && cfg.out_sk != 4) return 1;
        } else if (arg == "--shexp-gu-sk") {
            cfg.shexp_gu_sk = std::atoi(need_val(arg.c_str()));
            if (cfg.shexp_gu_sk != 1 && cfg.shexp_gu_sk != 2 && cfg.shexp_gu_sk != 4 && cfg.shexp_gu_sk != 8) return 1;
        } else if (arg == "--shexp-dn-sk") {
            cfg.shexp_dn_sk = std::atoi(need_val(arg.c_str()));
            if (cfg.shexp_dn_sk != 1 && cfg.shexp_dn_sk != 2 && cfg.shexp_dn_sk != 4) return 1;
        } else if (arg == "--hc-down-sk") {
            cfg.hc_down_sk = std::atoi(need_val(arg.c_str()));
            if (cfg.hc_down_sk != 4 && cfg.hc_down_sk != 8 && cfg.hc_down_sk != 16) return 1;
        } else if (arg == "--no-flash-gqa") {
            cfg.flash_gqa = false;
        } else if (arg == "--no-gdn-defer") {
            cfg.gdn_defer = false;
        } else if (arg == "--moe-w4s-gu-opt") {
            cfg.moe_w4s_gu_opt = true;
        } else if (arg == "--no-moe-w4s-gu-opt") {
            cfg.moe_w4s_gu_opt = false;
        } else if (arg == "--moe-w4s-dn-m16") {
            cfg.moe_w4s_dn_m16 = true;
        } else if (arg == "--no-moe-w4s-dn-m16") {
            cfg.moe_w4s_dn_m16 = false;
        } else if (arg == "--temp") {
            cfg.temp = (float) std::atof(need_val(arg.c_str()));
            if (!std::isfinite(cfg.temp) || cfg.temp < 0.0f) cfg.temp = 0.0f;
        } else if (arg == "--top-p") {
            cfg.top_p = (float) std::atof(need_val(arg.c_str()));
            if (!std::isfinite(cfg.top_p) || cfg.top_p <= 0.0f || cfg.top_p > 1.0f) cfg.top_p = 1.0f;
        } else if (arg == "--top-k") {
            cfg.top_k = std::atoi(need_val(arg.c_str()));
            if (cfg.top_k < 0) cfg.top_k = 0;
        } else if (arg == "--presence-penalty") {
            cfg.presence_penalty = (float) std::atof(need_val(arg.c_str()));
            if (!std::isfinite(cfg.presence_penalty)) {
                std::fprintf(stderr, "[Quma-XeLP] --presence-penalty must be finite\n");
                return 1;
            }
        } else if (arg == "--frequency-penalty") {
            cfg.frequency_penalty = (float) std::atof(need_val(arg.c_str()));
            if (!std::isfinite(cfg.frequency_penalty)) {
                std::fprintf(stderr, "[Quma-XeLP] --frequency-penalty must be finite\n");
                return 1;
            }
        } else if (arg == "--repeat-penalty" || arg == "--repetition-penalty") {
            cfg.repeat_penalty = (float) std::atof(need_val(arg.c_str()));
            if (!std::isfinite(cfg.repeat_penalty) || cfg.repeat_penalty <= 0.0f) {
                std::fprintf(stderr, "[Quma-XeLP] --repeat-penalty must be finite and > 0.0\n");
                return 1;
            }
        } else if (arg == "--repeat-last-n") {
            (void) std::atoi(need_val(arg.c_str()));
            std::fprintf(stderr, "[Quma-XeLP] Note: --repeat-last-n is deprecated; penalties apply across all request-generated tokens.\n");
        } else if (arg == "--seed") {
            cfg.seed = (uint64_t) std::strtoull(need_val(arg.c_str()), nullptr, 0);
        } else if (arg == "--no-isolate-jit") {
            cfg.isolate_jit_proc = false;
        } else if (arg == "--xray") {
            cfg.enable_xray = true;
        } else if (arg == "--two-fence-cd") {
            cfg.two_fence_cd = true;
        } else if (arg == "--mem-report") {
            cfg.mem_report = true;
        } else if (arg == "--no-mem-report") {
            cfg.mem_report = false;
        } else {
            std::fprintf(stderr, "[Quma-XeLP] Unknown option: %s\n", arg.c_str());
            print_usage(prog_name);
            return 1;
        }
    }

    if (!prompt_file.empty()) {
        if (!xelp_read_utf8_prompt_file(prompt_file, prompt_text)) {
            std::fprintf(stderr, "[Quma-XeLP] Failed to read prompt file: %s\n", prompt_file.c_str());
            return 1;
        }
    }

    QumaXeLpEngine eng;

    // Mode 0: --compile-only
    if (compile_only) {
        return eng.run_compile_only(cfg) ? 0 : 1;
    }

    // Mode 1: --synthetic-gate
    if (synthetic_gate) {
        if (!eng.init_synthetic(cfg)) {
            std::fprintf(stderr, "[Quma-XeLP] init_synthetic FAILED!\n");
            return 1;
        }
        return eng.run_synthetic_gate() ? 0 : 1;
    }

    if (cfg.model_path.empty()) {
        std::fprintf(stderr, "[Quma-XeLP] Specify -m <model.quma>, --compile-only, or --synthetic-gate (use --help)\n");
        return 1;
    }

    // Mode 2: Real Qwen4-35B-A3B (+ Optional PLE + Optional DFlash2)
    auto t_init0 = std::chrono::steady_clock::now();
    if (!eng.init_real(cfg)) {
        std::fprintf(stderr, "[Quma-XeLP] init_real FAILED!\n");
        return 1;
    }
    const double init_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_init0).count();
    std::printf("[Quma-XeLP] Engine ready in %.2f s (DFlash2=%s, PLE=%s, Tokenizer=%s, ctx=%d, prefill_chunk=%d)\n",
                init_s,
                eng.has_df2 ? "ON" : "OFF",
                eng.target.ple_reader.n_rows > 0 ? "ON" : "OFF",
                eng.tok.loaded() ? "ON" : "OFF",
                cfg.max_ctx,
                cfg.prefill_chunk);

    std::vector<int32_t> prompt_ids;
    if (eng.tok.loaded()) {
        prompt_ids = use_chat
            ? eng.tok.encode_simple_chat(prompt_text, system_text, enable_thinking, true)
            : eng.tok.encode(prompt_text, true);
    }
    if (prompt_ids.empty()) {
        prompt_ids = { 9707, 11, 1246, 525, 498, 30 };
    }
    if ((int32_t) prompt_ids.size() >= cfg.max_ctx - 8) {
        std::fprintf(stderr, "[Quma-XeLP] Prompt length %zu exceeds max_ctx %d!\n", prompt_ids.size(), cfg.max_ctx);
        return 1;
    }

    if (debug_det) {
        if (!eng.run_debug_det_mode(prompt_ids)) return 1;
        if (!verify_spec) {
            if (cfg.mem_report) eng.rt.alloc.vram.print_report();
            return 0;
        }
    }
    if (verify_spec) {
        const bool ok = eng.run_verify_spec_mode(prompt_ids, n_predict);
        if (cfg.mem_report) eng.rt.alloc.vram.print_report();
        return ok ? 0 : 1;
    }

    // Standard Generation Loop (Zero-overhead GPU argmax when temp==0 & penalties off;
    // exact deterministic-tree speculative sampling + on-demand node logits when active!)
    eng.reset_state();
    const size_t V_vocab = eng.target.weights.hdr.vocab_size;
    const bool   use_smp = eng.sampler.is_active();
    std::vector<float> host_logits;
    if (use_smp) host_logits.resize(V_vocab);

    double prefill_ms = 0.0;
    XeLpXRaySummary pf_xray_sample{};
    int32_t first_tok = eng.prefill(prompt_ids.data(), (int32_t) prompt_ids.size(), &prefill_ms,
                                    use_smp ? host_logits.data() : nullptr,
                                    cfg.enable_xray ? &pf_xray_sample : nullptr);
    if (use_smp) {
        first_tok = eng.sampler.sample_logits_inplace(host_logits.data(), (int32_t) V_vocab);
        eng.sampler.record_generated(first_tok);
    }
    if (eng.has_df2) eng.spec.init_after_prefill(prompt_ids.data(), prompt_ids.size(), first_tok);
    const double prefill_tps = (prefill_ms > 0.0) ? ((double) prompt_ids.size() * 1000.0 / prefill_ms) : 0.0;
    std::printf("[Quma-XeLP] Prefill %zu tok in %.1f ms (%.1f tok/s)\n---\n",
                prompt_ids.size(), prefill_ms, prefill_tps);

    XeLpUtf8StreamDecoder utf8_dec;
    auto emit_tok_stdout = [&](int32_t id) {
        if (eng.tok.loaded()) {
            const std::string s = utf8_dec.push_bytes(eng.tok.decode_piece(id, false));
            if (!s.empty()) { std::fwrite(s.data(), 1, s.size(), stdout); std::fflush(stdout); }
        } else {
            std::printf("%d ", id);
            std::fflush(stdout);
        }
    };

    std::vector<int32_t> generated;
    generated.reserve((size_t) n_predict);
    generated.push_back(first_tok);
    emit_tok_stdout(first_tok);

    int32_t n_rounds = 0, tot_acc = 0;
    double  tot_draft_ms = 0.0;
    XeLpXRaySummary     xray_sample{};
    XeLpCommitDraftXRay cd_xray_sample{};
    bool                got_xray = false;

    auto t_dec0 = std::chrono::steady_clock::now();
    if ((int32_t) generated.size() < n_predict && !eng.tok.is_eog(first_tok)) {
        if (!eng.has_df2) {
            int32_t cur = first_tok;
            while ((int32_t) generated.size() < n_predict && eng.spec.kv_len < cfg.max_ctx - 1) {
                XeLpXRaySummary * xr = (cfg.enable_xray && !got_xray && n_rounds == 1) ? &xray_sample : nullptr;
                cur = eng.decode_one(cur, use_smp ? host_logits.data() : nullptr, xr);
                if (use_smp) {
                    cur = eng.sampler.sample_logits_inplace(host_logits.data(), (int32_t) V_vocab);
                    eng.sampler.record_generated(cur);
                }
                if (xr) got_xray = true;
                generated.push_back(cur);
                emit_tok_stdout(cur);
                ++n_rounds; ++tot_acc;
                if (eng.tok.is_eog(cur)) break;
            }
        } else {
            int32_t anchor_tok = first_tok;
            XeLpDraftTree cur_tree{};
            bool has_tree = false;
            while ((int32_t) generated.size() < n_predict && eng.spec.kv_len < cfg.max_ctx - 1) {
                const int32_t tier_bound = QumaXeLpEngine::next_block_tier_boundary(eng.spec.kv_len, cfg.max_ctx);
                if (eng.spec.should_bypass_spec() || (tier_bound - eng.spec.kv_len) <= 1) {
                    const bool was_bypass = eng.spec.should_bypass_spec();
                    const bool last_byp   = (was_bypass && eng.spec.bypass_rem == 1);
                    auto tb0 = std::chrono::steady_clock::now();
                    anchor_tok = eng.decode_one_with_df2_inject(anchor_tok, use_smp ? host_logits.data() : nullptr, last_byp);
                    if (use_smp) {
                        anchor_tok = eng.sampler.sample_logits_inplace(host_logits.data(), (int32_t) V_vocab);
                        eng.sampler.record_generated(anchor_tok);
                        eng.spec.update_draft_vocab(anchor_tok);
                    }
                    const float b1_ms = (float) std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();
                    eng.spec.record_b1_time_ms(b1_ms);
                    if (was_bypass) eng.spec.on_bypass_step();
                    generated.push_back(anchor_tok);
                    emit_tok_stdout(anchor_tok);
                    ++n_rounds; ++tot_acc;
                    has_tree = false;
                    if (eng.tok.is_eog(anchor_tok)) break;
                    continue;
                }
                auto tr0 = std::chrono::steady_clock::now();
                if (!has_tree) {
                    double dms = 0.0;
                    const int32_t max_nodes_ctx = tier_bound - eng.spec.kv_len;
                    const int32_t rem_nodes = std::min<int32_t>(n_predict - (int32_t) generated.size() + 1, max_nodes_ctx);
                    if (rem_nodes <= 1) break;
                    eng.draft_only(anchor_tok, rem_nodes, cur_tree, &dms);
                    tot_draft_ms += dms;
                    has_tree = true;
                }
                if (eng.spec.kv_len + cur_tree.N > cfg.max_ctx) break;

                int32_t top1[16] = {};
                XeLpXRaySummary * xr = (cfg.enable_xray && !got_xray && n_rounds == 1) ? &xray_sample : nullptr;
                eng.verify_tree(cur_tree, top1, nullptr, xr);
                if (xr) got_xray = true;

                XeLpAcceptResult acc{};
                const int32_t rem = n_predict - (int32_t) generated.size();
                if (use_smp) {
                    eng.sampler.extract_accept_path_sampled_ondemand(
                        cur_tree, (int32_t) V_vocab, rem, eng.spec.cfg.eos_id, eng.spec.cfg.pad_id, acc,
                        [&](int32_t node_idx, float * dst) { eng.read_verify_node_logits(node_idx, dst); });
                } else {
                    xelp_extract_accept_path(cur_tree, top1, rem, eng.spec.cfg.eos_id, eng.spec.cfg.pad_id, acc);
                }
                for (int i = 0; i < acc.n_emitted; ++i) {
                    generated.push_back(acc.emitted_tokens[i]);
                    if (use_smp) eng.sampler.record_generated(acc.emitted_tokens[i]);
                    emit_tok_stdout(acc.emitted_tokens[i]);
                }
                ++n_rounds; tot_acc += acc.valid_acc;

                const int32_t next_kv = eng.spec.kv_len + acc.valid_acc;
                const int32_t next_tier_bound = QumaXeLpEngine::next_block_tier_boundary(next_kv, cfg.max_ctx);
                const int32_t max_next_nodes  = next_tier_bound - next_kv;
                const int32_t rem_after = std::min<int32_t>(
                    n_predict - (int32_t) generated.size(),
                    cfg.max_ctx - next_kv - 1);
                const bool stop = acc.hit_eog || (rem_after <= 0) || eng.tok.is_eog(acc.next_anchor_tok);
                const int32_t next_budget_nodes = (stop || max_next_nodes <= 1) ? 0 : std::min<int32_t>(rem_after + 1, max_next_nodes);

                XeLpDraftTree next_tree{};
                double cm_ms = 0.0;
                XeLpCommitDraftXRay * cd_xr = (xr != nullptr) ? &cd_xray_sample : nullptr;
                eng.commit_and_draft(cur_tree, acc, next_budget_nodes, next_tree, &cm_ms, cd_xr);
                tot_draft_ms += cm_ms;
                const float round_ms = (float) std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
                if (!stop && next_budget_nodes > 1) eng.spec.record_spec_round_time_ms(round_ms);
                if (stop) break;
                anchor_tok = acc.next_anchor_tok;
                if (eng.spec.should_bypass_spec() || next_budget_nodes <= 1) has_tree = false;
                else { cur_tree = next_tree; has_tree = true; }
            }
        }
    }
    const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
    if (eng.tok.loaded()) {
        const std::string tail = utf8_dec.flush();
        if (!tail.empty()) std::fwrite(tail.data(), 1, tail.size(), stdout);
    }

    const int32_t n_dec    = (generated.size() > 1) ? (int32_t)(generated.size() - 1) : 0;
    const double  dec_tps  = (n_dec > 0 && dec_ms > 0.0) ? ((double) n_dec * 1000.0 / dec_ms) : 0.0;
    const double  mean_acc = (n_rounds > 0) ? ((double) tot_acc / (double) n_rounds) : 1.0;

    std::printf("\n---\n[Quma-XeLP] Generated %zu tokens (%d decode steps in %.1f ms = %.2f tok/s | rounds=%d | mean_acc=%.2f | bypass_toks=%d | bypass_th=%.2f | draft+commit=%.1f ms | VRAM=%.2f MiB)\n",
                generated.size(), n_dec, dec_ms, dec_tps, n_rounds, mean_acc, eng.spec.bypass_steps_tot,
                eng.spec.effective_bypass_thresh(), tot_draft_ms,
                (double) eng.rt.alloc.vram.cur_device_bytes / (1024.0 * 1024.0));

    if (cfg.enable_xray && pf_xray_sample.total_ms > 0.0) {
        pf_xray_sample.print("Real Prefill Full Chunk");
    }
    if (got_xray) {
        xray_sample.print(eng.has_df2 ? "Real Spec Verify" : "Real N=1 Decode");
        if (eng.has_df2) cd_xray_sample.print("Real Spec");
    }
    if (cfg.mem_report) eng.rt.alloc.vram.print_report();
    return 0;
}
