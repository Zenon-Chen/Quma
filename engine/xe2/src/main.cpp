// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-Xe2 -- Zero-Dependency Intel Xe2-LPG (Arc 140V) Inference Engine CLI
//   Single-binary C++17 runtime: links ONLY kernel32.lib (LoadLibrary of
//   System32 ze_loader.dll + lazy OpenCL.dll on ZEBin cache miss).
//   Hard VRAM ceiling <= 12.0 GiB; default ZEBin cache in .\xe2_cache.

#include "quma_xe2_engine.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <chrono>

static void print_usage(const char * prog) {
    std::printf(
        "Quma-Xe2 -- Zero-Dependency Intel Xe2-LPG (Arc 140V) LLM + DFlash2 Engine\n"
        "Usage: %s [options]\n\n"
        "Modes:\n"
        "  --synthetic-gate       Run full 40L + 5L DFlash2 synthetic verification (<1.5 GiB VRAM,\n"
        "                         no real model files required: 0-spill, det, BATCH==SEQ, Tree+Commit,\n"
        "                         SWA-2048 wrap, 19.2 MHz L0 X-Ray)\n"
        "  --synthetic-p2         With --synthetic-gate, exercise P2-Deep14 (LM4 + VQ4D-S8 + VQ4D-S10)\n"
        "  --debug-det            Run repeat determinism + BATCH vs SEQ (N=2..8) check on -m model\n"
        "  --verify-spec          Compare Speculative Tree vs pure N=1 golden output (first_diff=-1,\n"
        "                         honors --temp/--top-p/--top-k/*-penalty/--seed with identical RNG!)\n\n"
        "Model & Paths:\n"
        "  -m, --model <path>     Path to Qwen4-35B-A3B .qz4 model file\n"
        "  --ple <path>           Path to Qwen4 PLE GGUF file (optional; NVMe QD=16 overlapped)\n"
        "  --draft <path>         Path to DFlash2 draft model (.gguf Q8_0/Q4_0 or .safetensors BF16)\n"
        "  --tokenizer <path>     Explicit tiktoken.model / GGUF tokenizer path (auto-detected if omitted)\n"
        "  --kernels-dir <dir>    Directory containing xe2_k_*.cl (auto-discovered if omitted)\n"
        "  --cache-dir <dir>      ZEBin native cache directory (default: .\\xe2_cache)\n\n"
        "Sampling & Penalties (Exact Lossless Deterministic-Tree Speculative Sampling):\n"
        "  --temp <float>         Sampling temperature (0 = greedy deterministic benchmark, default: 0.0)\n"
        "  --top-p <float>        Nucleus sampling threshold in (0, 1] (default: 1.0, disabled)\n"
        "  --top-k <int>          Top-K candidate cutoff (<= 0 disables, default: 0)\n"
        "  --presence-penalty <f> Subtracted once for tokens generated in this request (default: 0.0)\n"
        "  --frequency-penalty <f> Subtracted * count for tokens generated in this request (default: 0.0)\n"
        "  --repeat-penalty <f>   Multiplicative penalty (> 0, 1.0 disables; default: 1.0)\n"
        "  --seed <u64>           Deterministic SplitMix64 PRNG seed (default: 42; 0 = time-based auto)\n"
        "  Presets (Qwen4 official):\n"
        "    Greedy benchmark : --temp 0\n"
        "    Thinking         : --temp 1.0 --top-p 0.95 --top-k 20 --presence-penalty 0.0\n"
        "    Non-thinking     : --temp 0.7 --top-p 0.80 --top-k 20 --presence-penalty 1.5\n\n"
        "Generation & Tuning:\n"
        "  -p, --prompt <text>    Input prompt text\n"
        "  --system <text>        Optional system prompt (enables Qwen4 chat template)\n"
        "  --chat                 Wrap -p prompt in canonical Qwen4 anti-injection chat template\n"
        "  --no-think             Disable <think> reasoning block in --chat mode\n"
        "  -n, --n-predict <N>    Max tokens to generate (default: 128)\n"
        "  --ctx <N>              Max Target KV context length: 2048 or 4096 (default: 4096)\n"
        "  --prefill-chunk <N>    Prefill chunk size: 16, 64, or 128 (default: 128)\n"
        "  --no-spec              Disable DFlash2 speculative decoding (pure N=1 decode)\n"
        "  --no-tree              Use linear chain instead of calibrated DFlash2 candidate tree\n"
        "  --no-adapt             Disable ema_acc adaptive tree budget & low-acc N=1 bypass\n"
        "  --tree-temp <float>    Calibrated tree softmax temperature (default: 1.0)\n"
        "  --depth-pen <float>    Calibrated tree depth penalty (default: -1.0)\n"
        "  --max-verify-n <2..8>  Max target verify batch N (default: 8)\n"
        "  --draft-vocab <N>      Fixed DFlash2 draft vocab rows (0 = auto 98304->163840->248320)\n"
        "  --out-sk <1|2|4>       gdn_out & attn_o [2048,4096] Split-K for N<=8 (default: 2)\n"
        "  --shexp-gu-sk <1|2|4|8> SharedExp gate/up [1024,2048] Split-K (default: 4)\n"
        "  --shexp-dn-sk <1|2|4>  SharedExp down [2048,512] Split-K for N<=8 (default: 2)\n"
        "  --hc-down-sk <4|8|16>  HC down [256,8192] Split-K (default: 8)\n"
        "  --sk-128grf            Use mod_128grf for NT=8 Split-K (default)\n"
        "  --sk-256grf            Use mod_256grf for NT=8 Split-K (A/B override)\n"
        "  --no-moe-gu-m8         Disable mod_256grf single-pass M=8 MoE GU for N=5..8 (A/B knob)\n"
        "  --no-moe-dn-m8         Disable mod_128grf single-pass M=8 Base-5 MoE DN for N=5..8 (A/B knob)\n"
        "  --no-flash-gqa         Disable PF-3 XMX FP16 DPAS FlashAttention-2 Prefill (A/B knob)\n"
        "  --xray                 Capture and print 19.2 MHz L0 hardware timestamp breakdown\n"
        "  -h, --help             Show this help message\n",
        prog);
}

#ifdef _WIN32
// Pure KERNEL32.dll UTF-16 GetCommandLineW() -> UTF-8 argv parser (zero SHELL32.dll dependency!).
// Fixes zh-CN Windows CP936 ANSI corruption of native UTF-8 prompts passed to main(argc, argv).
static std::string xe2_wstr_to_utf8(const std::wstring & ws) {
    if (ws.empty()) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, ws.data(), (int) ws.size(), nullptr, 0, nullptr, nullptr);
    if (n <= 0) return {};
    std::string out((size_t) n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, ws.data(), (int) ws.size(), out.data(), n, nullptr, nullptr);
    return out;
}

static std::vector<std::string> xe2_get_utf8_argv(int argc, char ** argv) {
    const wchar_t * p = GetCommandLineW();
    if (!p || !*p) {
        std::vector<std::string> fb;
        fb.reserve((size_t) argc);
        for (int i = 0; i < argc; ++i) fb.emplace_back(argv[i]);
        return fb;
    }
    std::vector<std::string> args;
    while (*p == L' ' || *p == L'\t') ++p;
    // argv[0]: program path (standard Windows CRT rule: quotes toggle without backslash escaping)
    {
        std::wstring prog;
        bool in_q = false;
        while (*p) {
            if (*p == L'"') {
                in_q = !in_q;
                ++p;
            } else if (!in_q && (*p == L' ' || *p == L'\t')) {
                break;
            } else {
                prog.push_back(*p++);
            }
        }
        args.push_back(xe2_wstr_to_utf8(prog));
    }
    // argv[1..]: standard Windows CRT backslash/quote escaping rules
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
                if ((n_bs & 1u) != 0u) {
                    cur.push_back(L'"');
                    ++p;
                } else if (in_q && p[1] == L'"') {
                    cur.push_back(L'"');
                    p += 2;
                } else {
                    in_q = !in_q;
                    ++p;
                }
            } else {
                cur.append(n_bs, L'\\');
                if (*p && (in_q || (*p != L' ' && *p != L'\t'))) {
                    cur.push_back(*p++);
                }
            }
        }
        args.push_back(xe2_wstr_to_utf8(cur));
    }
    return args;
}
#endif

int main(int argc, char ** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    const std::vector<std::string> utf8_args = xe2_get_utf8_argv(argc, argv);
#else
    std::vector<std::string> utf8_args;
    utf8_args.reserve((size_t) argc);
    for (int i = 0; i < argc; ++i) utf8_args.emplace_back(argv[i]);
#endif
    const int n_args = (int) utf8_args.size();
    const char * prog_name = (n_args > 0) ? utf8_args[0].c_str() : "quma_xe2.exe";

    Xe2EngineConfig cfg{};
    std::string prompt_text = "Explain how systolic matrix engines accelerate LLM inference in three concise points.";
    std::string system_text;
    int32_t n_predict       = 128;
    bool    synthetic_gate  = false;
    bool    debug_det       = false;
    bool    verify_spec     = false;
    bool    use_chat        = false;
    bool    enable_thinking = true;

    for (int i = 1; i < n_args; ++i) {
        const std::string & arg = utf8_args[(size_t) i];
        auto need_val = [&](const char * opt) -> const char * {
            if (i + 1 >= n_args) {
                std::fprintf(stderr, "[Quma-Xe2] Missing value for %s\n", opt);
                std::exit(1);
            }
            return utf8_args[(size_t) (++i)].c_str();
        };

        if (arg == "-h" || arg == "--help") {
            print_usage(prog_name);
            return 0;
        } else if (arg == "--synthetic-gate") {
            synthetic_gate = true;
        } else if (arg == "--synthetic-p2") {
            cfg.synthetic_p2 = true;
        } else if (arg == "--debug-det") {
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
        } else if (arg == "-p" || arg == "--prompt") {
            prompt_text = need_val(arg.c_str());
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
            if (cfg.max_ctx > 4096) {
                std::fprintf(stderr, "[Quma-Xe2] Clamping --ctx %d to 4096 (<= 12 GiB budget)\n", cfg.max_ctx);
                cfg.max_ctx = 4096;
            }
        } else if (arg == "--prefill-chunk") {
            cfg.prefill_chunk = std::atoi(need_val(arg.c_str()));
            if (cfg.prefill_chunk != 16 && cfg.prefill_chunk != 64 && cfg.prefill_chunk != 128) {
                std::fprintf(stderr, "[Quma-Xe2] --prefill-chunk must be 16, 64, or 128 (got %d)\n", cfg.prefill_chunk);
                return 1;
            }
        } else if (arg == "--temp" || arg == "--temperature") {
            cfg.sampling.temperature = (float) std::atof(need_val(arg.c_str()));
        } else if (arg == "--top-p") {
            cfg.sampling.top_p = (float) std::atof(need_val(arg.c_str()));
        } else if (arg == "--top-k") {
            cfg.sampling.top_k = std::atoi(need_val(arg.c_str()));
        } else if (arg == "--presence-penalty") {
            cfg.sampling.presence_penalty = (float) std::atof(need_val(arg.c_str()));
        } else if (arg == "--frequency-penalty") {
            cfg.sampling.frequency_penalty = (float) std::atof(need_val(arg.c_str()));
        } else if (arg == "--repeat-penalty" || arg == "--repetition-penalty") {
            cfg.sampling.repetition_penalty = (float) std::atof(need_val(arg.c_str()));
        } else if (arg == "--seed") {
            cfg.sampling.seed = (uint64_t) std::strtoull(need_val(arg.c_str()), nullptr, 10);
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
            if (cfg.max_verify_n > XE2_MAX_VERIFY_N) cfg.max_verify_n = XE2_MAX_VERIFY_N;
        } else if (arg == "--draft-vocab") {
            cfg.draft_vocab_opt = std::atoi(need_val(arg.c_str()));
        } else if (arg == "--out-sk") {
            cfg.out_sk = std::atoi(need_val(arg.c_str()));
            if (cfg.out_sk != 1 && cfg.out_sk != 2 && cfg.out_sk != 4) {
                std::fprintf(stderr, "[Quma-Xe2] --out-sk must be 1, 2, or 4 (got %d)\n", cfg.out_sk);
                return 1;
            }
        } else if (arg == "--shexp-gu-sk") {
            cfg.shexp_gu_sk = std::atoi(need_val(arg.c_str()));
            if (cfg.shexp_gu_sk != 1 && cfg.shexp_gu_sk != 2 && cfg.shexp_gu_sk != 4 && cfg.shexp_gu_sk != 8) {
                std::fprintf(stderr, "[Quma-Xe2] --shexp-gu-sk must be 1, 2, 4, or 8 (got %d)\n", cfg.shexp_gu_sk);
                return 1;
            }
        } else if (arg == "--shexp-dn-sk") {
            cfg.shexp_dn_sk = std::atoi(need_val(arg.c_str()));
            if (cfg.shexp_dn_sk != 1 && cfg.shexp_dn_sk != 2 && cfg.shexp_dn_sk != 4) {
                std::fprintf(stderr, "[Quma-Xe2] --shexp-dn-sk must be 1, 2, or 4 (got %d)\n", cfg.shexp_dn_sk);
                return 1;
            }
        } else if (arg == "--hc-down-sk") {
            cfg.hc_down_sk = std::atoi(need_val(arg.c_str()));
            if (cfg.hc_down_sk != 4 && cfg.hc_down_sk != 8 && cfg.hc_down_sk != 16) {
                std::fprintf(stderr, "[Quma-Xe2] --hc-down-sk must be 4, 8, or 16 (got %d)\n", cfg.hc_down_sk);
                return 1;
            }
        } else if (arg == "--sk-128grf") {
            cfg.sk_128grf = true;
        } else if (arg == "--sk-256grf") {
            cfg.sk_128grf = false;
        } else if (arg == "--no-moe-gu-m8") {
            cfg.moe_gu_m8 = false;
        } else if (arg == "--no-moe-dn-m8") {
            cfg.moe_dn_m8 = false;
        } else if (arg == "--no-flash-gqa") {
            cfg.flash_gqa = false;
        } else if (arg == "--xray") {
            cfg.enable_xray = true;
        } else {
            std::fprintf(stderr, "[Quma-Xe2] Unknown option: %s\n", arg.c_str());
            print_usage(prog_name);
            return 1;
        }
    }

    {
        std::string samp_err;
        if (!cfg.sampling.validate(&samp_err)) {
            std::fprintf(stderr, "[Quma-Xe2] Invalid sampling config: %s\n", samp_err.c_str());
            return 1;
        }
    }

    QumaXe2Engine eng;

    // ------------------------------------------------------------------------
    // Mode 1: Built-in --synthetic-gate (Zero Model Files Needed, < 1.5 GiB!)
    // ------------------------------------------------------------------------
    if (synthetic_gate) {
        if (!eng.init_synthetic(cfg)) {
            std::fprintf(stderr, "[Quma-Xe2] init_synthetic FAILED!\n");
            return 1;
        }
        return eng.run_synthetic_gate() ? 0 : 1;
    }

    if (cfg.model_path.empty()) {
        std::fprintf(stderr, "[Quma-Xe2] Specify -m <model.qz4> or --synthetic-gate (use --help for options)\n");
        return 1;
    }

    // ------------------------------------------------------------------------
    // Mode 2: Real Qwen4-35B-A3B (+ Optional PLE + Optional DFlash2)
    // ------------------------------------------------------------------------
    auto t_init0 = std::chrono::steady_clock::now();
    if (!eng.init_real(cfg)) {
        std::fprintf(stderr, "[Quma-Xe2] init_real FAILED!\n");
        return 1;
    }
    const double init_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_init0).count();
    std::printf("[Quma-Xe2] Engine ready in %.2f s (DFlash2=%s, PLE=%s, Tokenizer=%s, ctx=%d, prefill_chunk=%d)\n",
                init_s,
                eng.has_df2 ? "ON" : "OFF",
                eng.target.ple_reader.n_rows > 0 ? "ON" : "OFF",
                eng.tok.loaded() ? "ON" : "OFF",
                cfg.max_ctx,
                cfg.prefill_chunk);

    // Encode prompt tokens (fallback to fixed deterministic token IDs if no tokenizer present)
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
        std::fprintf(stderr, "[Quma-Xe2] Prompt length %zu exceeds max_ctx %d!\n", prompt_ids.size(), cfg.max_ctx);
        return 1;
    }

    if (debug_det) {
        if (!eng.run_debug_det_mode(prompt_ids)) return 1;
        if (!verify_spec) return 0;
    }
    if (verify_spec) {
        return eng.run_verify_spec_mode(prompt_ids, n_predict) ? 0 : 1;
    }

    // ------------------------------------------------------------------------
    // Standard Generation Loop (Prefill -> Speculative Tree or Pure N=1 Decode)
    // ------------------------------------------------------------------------
    const uint64_t eff_seed = Xe2Rng::resolve_seed(cfg.sampling.seed);
    Xe2Rng          rng(eff_seed);
    Xe2PenaltyState pen;

    eng.reset_state();
    double prefill_ms = 0.0;
    const int32_t first_tok = eng.prefill_sample(prompt_ids.data(), (int32_t) prompt_ids.size(),
                                                 cfg.sampling, rng, pen, &prefill_ms);
    if (eng.has_df2) {
        eng.spec.init_after_prefill(prompt_ids.data(), prompt_ids.size(), first_tok);
    }
    const double prefill_tps = (prefill_ms > 0.0) ? ((double) prompt_ids.size() * 1000.0 / prefill_ms) : 0.0;
    if (cfg.sampling.is_pure_greedy()) {
        std::printf("[Quma-Xe2] Prefill %zu tok in %.1f ms (%.1f tok/s | mode=greedy)\n---\n",
                    prompt_ids.size(), prefill_ms, prefill_tps);
    } else {
        std::printf("[Quma-Xe2] Prefill %zu tok in %.1f ms (%.1f tok/s | temp=%.2f top_p=%.2f top_k=%d pres=%.2f freq=%.2f rep=%.2f seed=%llu)\n---\n",
                    prompt_ids.size(), prefill_ms, prefill_tps,
                    cfg.sampling.temperature, cfg.sampling.top_p, cfg.sampling.top_k,
                    cfg.sampling.presence_penalty, cfg.sampling.frequency_penalty,
                    cfg.sampling.repetition_penalty, (unsigned long long) eff_seed);
    }

    Xe2Utf8StreamDecoder utf8_dec;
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

    int32_t n_rounds    = 0;
    int32_t tot_acc     = 0;
    double  tot_draft_ms = 0.0;
    Xe2XRaySummary     xray_sample{};
    Xe2CommitDraftXRay cd_xray_sample{};
    bool               got_xray    = false;

    auto t_dec0 = std::chrono::steady_clock::now();
    if ((int32_t) generated.size() < n_predict && !eng.tok.is_eog(first_tok)) {
        if (!eng.has_df2) {
            // Pure N=1 sequential decode
            int32_t cur = first_tok;
            while ((int32_t) generated.size() < n_predict && eng.spec.kv_len < cfg.max_ctx - 1) {
                Xe2XRaySummary * xr = (cfg.enable_xray && !got_xray && n_rounds == 1) ? &xray_sample : nullptr;
                cur = eng.decode_one_sample(cur, cfg.sampling, rng, pen, xr);
                if (xr) got_xray = true;
                generated.push_back(cur);
                emit_tok_stdout(cur);
                ++n_rounds;
                ++tot_acc;
                if (eng.tok.is_eog(cur)) break;
            }
        } else {
            // Full DFlash2 Speculative Tree Loop + R2-Final adaptive low-acc N=1 bypass (0 KV/RoPE holes!)
            int32_t anchor_tok = first_tok;
            Xe2DraftTree cur_tree{};
            bool has_tree = false;

            while ((int32_t) generated.size() < n_predict && eng.spec.kv_len < cfg.max_ctx - 1) {
                if (eng.spec.should_bypass_spec()) {
                    anchor_tok = eng.decode_one_with_df2_inject_sample(anchor_tok, cfg.sampling, rng, pen);
                    eng.spec.on_bypass_step();
                    generated.push_back(anchor_tok);
                    emit_tok_stdout(anchor_tok);
                    ++n_rounds;
                    ++tot_acc;
                    has_tree = false;
                    if (eng.tok.is_eog(anchor_tok)) break;
                    continue;
                }
                if (!has_tree) {
                    double dms = 0.0;
                    const int32_t max_ctx_rem = cfg.max_ctx - eng.spec.kv_len - 1;
                    const int32_t rem0 = std::min<int32_t>(n_predict - (int32_t) generated.size(), max_ctx_rem);
                    if (rem0 <= 0) break;
                    eng.draft_only(anchor_tok, rem0 + 1, cur_tree, &dms);
                    tot_draft_ms += dms;
                    has_tree = true;
                }
                if (eng.spec.kv_len + cur_tree.N > cfg.max_ctx) break;

                Xe2AcceptResult acc{};
                const int32_t rem = std::min<int32_t>(
                    n_predict - (int32_t) generated.size(),
                    cfg.max_ctx - eng.spec.kv_len - 1);
                Xe2XRaySummary * xr = (cfg.enable_xray && !got_xray && n_rounds == 1) ? &xray_sample : nullptr;
                eng.verify_and_accept_tree(cur_tree, cfg.sampling, rng, pen, rem, acc, xr);
                if (xr) got_xray = true;

                for (int i = 0; i < acc.n_emitted; ++i) {
                    generated.push_back(acc.emitted_tokens[i]);
                    emit_tok_stdout(acc.emitted_tokens[i]);
                }
                ++n_rounds;
                tot_acc += acc.valid_acc;

                const int32_t rem_after = std::min<int32_t>(
                    n_predict - (int32_t) generated.size(),
                    cfg.max_ctx - (eng.spec.kv_len + acc.valid_acc) - 1);
                const bool stop = acc.hit_eog || (rem_after <= 0) || eng.tok.is_eog(acc.next_anchor_tok);

                Xe2DraftTree next_tree{};
                double cm_ms = 0.0;
                Xe2CommitDraftXRay * cd_xr = (xr != nullptr) ? &cd_xray_sample : nullptr;
                eng.commit_and_draft(cur_tree, acc, stop ? 0 : (rem_after + 1), next_tree, &cm_ms, cd_xr);
                tot_draft_ms += cm_ms;
                if (stop) break;
                anchor_tok = acc.next_anchor_tok;
                if (eng.spec.should_bypass_spec()) {
                    has_tree = false;
                } else {
                    cur_tree = next_tree;
                    has_tree = true;
                }
            }
        }
    }
    const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
    if (eng.tok.loaded()) {
        const std::string tail = utf8_dec.flush();
        if (!tail.empty()) std::fwrite(tail.data(), 1, tail.size(), stdout);
    }

    const int32_t n_dec = (generated.size() > 1) ? (int32_t)(generated.size() - 1) : 0;
    const double dec_tps = (n_dec > 0 && dec_ms > 0.0) ? ((double) n_dec * 1000.0 / dec_ms) : 0.0;
    const double mean_acc = (n_rounds > 0) ? ((double) tot_acc / (double) n_rounds) : 1.0;

    std::printf("\n---\n[Quma-Xe2] Generated %zu tokens (%d decode steps in %.1f ms = %.2f tok/s | rounds=%d | mean_acc=%.2f | bypass_toks=%d | draft+commit=%.1f ms | VRAM=%.2f MiB)\n",
                generated.size(), n_dec, dec_ms, dec_tps, n_rounds, mean_acc, eng.spec.bypass_steps_tot, tot_draft_ms,
                (double) eng.rt.alloc.vram.cur_device_bytes / (1024.0 * 1024.0));

    if (got_xray) {
        xray_sample.print(eng.has_df2 ? "Real Spec Verify" : "Real N=1 Decode");
        if (eng.has_df2) cd_xray_sample.print("Real Spec");
    }
    return 0;
}
