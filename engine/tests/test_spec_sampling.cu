// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// GPU + Host unit tests for Issue #14:
//   1. Exact penalty math (GPU vs CPU bit-for-bit parity, rep -> pres -> freq order)
//   2. Zero-spill GPU Top-128 extraction (V=248320, adversarial clusters, ties, V<128)
//   3. Exact Deterministic-Tree Speculative Sampling vs Pure B=1 (100% bit-exact parity
//      across Top-128, full-vocab fallback, multi-branch trees, incremental path penalties,
//      negative/boosting penalties, and B=1 bypass steps)
//   4. Monte Carlo distribution unbiasedness & optimal acceptance rate verification
#include "../quma_kernels.cuh"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef NDEBUG
#error Build test_spec_sampling without NDEBUG
#endif

static void check(hipError_t st, const char * msg) {
    if (st != hipSuccess) {
        std::fprintf(stderr, "HIP error at %s: %s\n", msg, hipGetErrorString(st));
        std::exit(1);
    }
}

static void test_penalty_gpu_cpu_bitexact() {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    constexpr int V = 16384;
    constexpr int N = 4;
    std::vector<float> h_raw(N * V);
    QumaSplitMix64 rng(123456789ULL);
    for (int i = 0; i < N * V; ++i) {
        float u = rng.next_f32() * 20.0f - 10.0f;
        if (i % 97 == 0) u = 0.0f;
        h_raw[i] = u;
    }

    std::vector<int32_t> pen_ids, pen_cnts;
    for (int i = 0; i < V; i += 7) {
        pen_ids.push_back(i);
        pen_cnts.push_back((i % 13) + 1);
    }
    const int n_pen = (int) pen_ids.size();

    float * d_logits = nullptr;
    int32_t * d_ids = nullptr;
    int32_t * d_cnts = nullptr;
    check(hipMalloc(&d_logits, h_raw.size() * sizeof(float)), "malloc logits");
    check(hipMalloc(&d_ids,    pen_ids.size() * sizeof(int32_t)), "malloc ids");
    check(hipMalloc(&d_cnts,   pen_cnts.size() * sizeof(int32_t)), "malloc cnts");
    check(hipMemcpy(d_ids,  pen_ids.data(),  pen_ids.size() * sizeof(int32_t), hipMemcpyHostToDevice), "h2d ids");
    check(hipMemcpy(d_cnts, pen_cnts.data(), pen_cnts.size() * sizeof(int32_t), hipMemcpyHostToDevice), "h2d cnts");

    struct Case { float pres, freq, rep; };
    const Case cases[] = {
        { 1.5f,  0.0f,  1.0f },
        { 0.0f,  0.35f, 1.0f },
        { 0.0f,  0.0f,  1.25f },
        { 1.5f,  0.25f, 1.15f },
        { -1.2f, -0.15f, 0.85f },
    };

    std::vector<float> h_gpu(N * V), h_cpu(N * V);
    for (const auto & c : cases) {
        h_cpu = h_raw;
        for (int r = 0; r < N; ++r) {
            for (int i = 0; i < n_pen; ++i) {
                int32_t id = pen_ids[i];
                int32_t cnt = pen_cnts[i];
                float v = h_cpu[(size_t) r * V + id];
                // Explicitly verify canonical order: rep_pen -> -pres -> -freq * cnt
                if (c.rep > 0.0f && c.rep != 1.0f) v = (v > 0.0f) ? (v / c.rep) : (v * c.rep);
                if (c.pres != 0.0f) v -= c.pres;
                if (c.freq != 0.0f) v -= c.freq * (float) cnt;
                h_cpu[(size_t) r * V + id] = v;
            }
        }
        check(hipMemcpy(d_logits, h_raw.data(), h_raw.size() * sizeof(float), hipMemcpyHostToDevice), "h2d logits");
        k_quma_apply_penalties<<<dim3((n_pen + 255) / 256, N), 256>>>(
            d_logits, d_ids, d_cnts, n_pen, V, c.pres, c.freq, c.rep);
        check(hipDeviceSynchronize(), "sync pen");
        check(hipMemcpy(h_gpu.data(), d_logits, h_gpu.size() * sizeof(float), hipMemcpyDeviceToHost), "d2h logits");
        for (size_t i = 0; i < h_gpu.size(); ++i) {
            uint32_t bg, bc;
            std::memcpy(&bg, &h_gpu[i], 4);
            std::memcpy(&bc, &h_cpu[i], 4);
            if (bg != bc) {
                std::fprintf(stderr, "Penalty mismatch at %zu: gpu=%.8f (0x%08x) cpu=%.8f (0x%08x)\n",
                             i, h_gpu[i], bg, h_cpu[i], bc);
                std::exit(1);
            }
        }
    }

    check(hipFree(d_logits), "free logits");
    check(hipFree(d_ids),    "free ids");
    check(hipFree(d_cnts),   "free cnts");
    std::printf("[PASS] test_penalty_gpu_cpu_bitexact (5 cases, N=%d, V=%d, 0 ULP diff)\n", N, V);
}

static void verify_top128_case(const char * label, const std::vector<float> & h_logits, int N, int V) {
    float * d_logits = nullptr;
    float * d_ws = nullptr;
    float * d_out_v = nullptr;
    int32_t * d_out_i = nullptr;
    check(hipMalloc(&d_logits, h_logits.size() * sizeof(float)), "malloc logits");
    check(hipMalloc(&d_ws,     (size_t) N * 16 * 128 * 8), "malloc ws");
    check(hipMalloc(&d_out_v,  (size_t) N * 128 * sizeof(float)), "malloc out_v");
    check(hipMalloc(&d_out_i,  (size_t) N * 128 * sizeof(int32_t)), "malloc out_i");

    check(hipMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), hipMemcpyHostToDevice), "h2d");
    quma_launch_top128(nullptr, d_logits, V, N, d_ws, d_out_v, d_out_i);
    check(hipDeviceSynchronize(), "sync top128");

    std::vector<float>   gpu_v(N * 128);
    std::vector<int32_t> gpu_i(N * 128);
    check(hipMemcpy(gpu_v.data(), d_out_v, gpu_v.size() * sizeof(float), hipMemcpyDeviceToHost), "d2h v");
    check(hipMemcpy(gpu_i.data(), d_out_i, gpu_i.size() * sizeof(int32_t), hipMemcpyDeviceToHost), "d2h i");

    const int K = std::min(128, V);
    std::vector<std::pair<float, int32_t>> ref(V);
    for (int r = 0; r < N; ++r) {
        for (int j = 0; j < V; ++j) ref[j] = { h_logits[(size_t) r * V + j], j };
        std::partial_sort(ref.begin(), ref.begin() + K, ref.end(), quma_cand_better);
        for (int k = 0; k < K; ++k) {
            if (gpu_i[r * 128 + k] != ref[k].second || gpu_v[r * 128 + k] != ref[k].first) {
                std::fprintf(stderr, "Top128 FAIL [%s] row=%d k=%d: gpu=(%.6f,%d) ref=(%.6f,%d)\n",
                             label, r, k, gpu_v[r * 128 + k], gpu_i[r * 128 + k], ref[k].first, ref[k].second);
                std::exit(1);
            }
        }
        for (int k = K; k < 128; ++k) {
            assert(gpu_i[r * 128 + k] == 0x7fffffff);
        }
    }

    check(hipFree(d_logits), "free logits");
    check(hipFree(d_ws),     "free ws");
    check(hipFree(d_out_v),  "free out_v");
    check(hipFree(d_out_i),  "free out_i");
    std::printf("[PASS] test_top128 [%s] (N=%d, V=%d)\n", label, N, V);
}

static void test_top128_suite() {
    constexpr int V = 248320;
    QumaSplitMix64 rng(987654321ULL);

    // 1. Real Qwen4 vocab size, N=8 random logits
    {
        std::vector<float> h(8ULL * V);
        for (size_t i = 0; i < h.size(); ++i) h[i] = rng.next_f32() * 30.0f - 15.0f;
        verify_top128_case("qwen4_random_N8", h, 8, V);
    }
    // 2. Adversarial: ALL top-128 clustered inside stripe 0 (ids 0..127)
    {
        std::vector<float> h(2ULL * V, -5.0f);
        for (int r = 0; r < 2; ++r) {
            for (int i = 0; i < 128; ++i) h[(size_t) r * V + i] = 10.0f + (float) i * 0.1f;
        }
        verify_top128_case("clustered_stripe0", h, 2, V);
    }
    // 3. Adversarial: strictly ascending across entire V (maximizes staging flushes!)
    {
        std::vector<float> h(V);
        for (int i = 0; i < V; ++i) h[i] = (float) i * 0.001f;
        verify_top128_case("strictly_ascending_V", h, 1, V);
    }
    // 4. Exact tie-breaking: 300 tokens share exact same max value
    {
        std::vector<float> h(V, -2.0f);
        for (int i = 0; i < 300; ++i) h[i * 777 + 13] = 42.0f;
        verify_top128_case("exact_ties_300", h, 1, V);
    }
    // 5. Small vocab V=37 < 128
    {
        std::vector<float> h(3 * 37);
        for (size_t i = 0; i < h.size(); ++i) h[i] = rng.next_f32() * 10.0f - 5.0f;
        verify_top128_case("small_vocab_37", h, 3, 37);
    }
}

// Deterministic synthetic "target model": logits are a pure function of token prefix hash
static void synth_logits(uint64_t prefix_hash, int V, std::vector<float> & out) {
    out.resize(V);
    QumaSplitMix64 r(prefix_hash ^ 0x517cc1b727220a95ULL);
    for (int i = 0; i < V; ++i) out[i] = r.next_f32() * 4.0f - 2.0f;
    // Create a realistic peaked distribution on 16 hot tokens + some repeated tokens
    for (int k = 0; k < 16; ++k) {
        int id = (int)(r.next_u64() % (uint64_t) V);
        out[id] = 8.0f + r.next_f32() * 4.0f;
    }
    // Also give fixed tokens 5..12 strong logits so repetition/path penalties actively fire!
    for (int id = 5; id <= 12; ++id) {
        out[id] = 10.0f + (float)(r.next_u64() % 100) * 0.03f;
    }
}

static uint64_t hash_step(uint64_t h, int32_t tok) {
    uint64_t z = h ^ ((uint64_t)(uint32_t) tok + 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void test_tree_spec_sampling_bitexact() {
    constexpr int V = 4096;
    constexpr int STEPS = 32;

    float   * d_logits = nullptr;
    float   * d_ws = nullptr;
    float   * d_top_v = nullptr;
    int32_t * d_top_i = nullptr;
    float   * d_raw = nullptr;
    int32_t * d_ttoks = nullptr;
    int32_t * d_pids = nullptr;
    int32_t * d_pcnts = nullptr;
    check(hipMalloc(&d_logits, 8ULL * V * sizeof(float)), "m logits");
    check(hipMalloc(&d_ws,     8ULL * 16 * 128 * 8), "m ws");
    check(hipMalloc(&d_top_v,  8ULL * 128 * sizeof(float)), "m tv");
    check(hipMalloc(&d_top_i,  8ULL * 128 * sizeof(int32_t)), "m ti");
    check(hipMalloc(&d_raw,    8ULL * 8 * sizeof(float)), "m raw");
    check(hipMalloc(&d_ttoks,  16ULL * sizeof(int32_t)), "m tt");
    check(hipMalloc(&d_pids,   4096ULL * sizeof(int32_t)), "m pid");
    check(hipMalloc(&d_pcnts,  4096ULL * sizeof(int32_t)), "m pcnt");

    struct TestCfg {
        const char * name;
        QumaSamplingConfig cfg;
        uint64_t seed;
    };
    const TestCfg configs[] = {
        { "greedy_with_penalties",     { 0.0f, 1.00f,  0,  1.5f,  0.25f, 1.20f, true  }, 42ULL },
        { "qwen4_non_thinking_top128", { 0.7f, 0.80f, 20,  1.5f,  0.00f, 1.00f, false }, 42ULL },
        { "qwen4_thinking_top128",     { 1.0f, 0.95f, 20,  0.0f,  0.00f, 1.00f, false }, 42ULL },
        { "full_vocab_top_k_0",        { 0.8f, 0.90f,  0,  1.2f,  0.30f, 1.15f, false }, 777ULL },
        { "boosting_neg_pen_top128",   { 0.9f, 0.95f, 20, -1.5f, -0.20f, 0.80f, false }, 2026ULL },
    };

    auto gpu_eval_single = [&](const std::vector<float> & raw, const QumaGenCounts & gc,
                               const QumaSamplingConfig & cfg, QumaSplitMix64 & rng) -> int32_t {
        check(hipMemcpy(d_logits, raw.data(), V * sizeof(float), hipMemcpyHostToDevice), "h2d s");
        if (cfg.has_penalty() && !gc.active.empty()) {
            std::vector<int32_t> cnts(gc.active.size());
            for (size_t i = 0; i < gc.active.size(); ++i) cnts[i] = gc.counts[gc.active[i]];
            check(hipMemcpy(d_pids,  gc.active.data(), gc.active.size() * 4, hipMemcpyHostToDevice), "h2d pid");
            check(hipMemcpy(d_pcnts, cnts.data(),      cnts.size() * 4,      hipMemcpyHostToDevice), "h2d pcnt");
            k_quma_apply_penalties<<<dim3(((int) gc.active.size() + 255) / 256, 1), 256>>>(
                d_logits, d_pids, d_pcnts, (int) gc.active.size(), V,
                cfg.presence_penalty, cfg.frequency_penalty, cfg.repetition_penalty);
        }
        std::vector<std::pair<float, int32_t>> cands;
        if (cfg.use_top128()) {
            quma_launch_top128(nullptr, d_logits, V, 1, d_ws, d_top_v, d_top_i);
            check(hipDeviceSynchronize(), "sync s top");
            float tv[128]; int32_t ti[128];
            check(hipMemcpy(tv, d_top_v, 128 * 4, hipMemcpyDeviceToHost), "d2h tv");
            check(hipMemcpy(ti, d_top_i, 128 * 4, hipMemcpyDeviceToHost), "d2h ti");
            return quma_sample_top128_node(tv, ti, V, nullptr, nullptr, nullptr, 0, gc, cfg, rng, cands);
        } else {
            std::vector<float> hl(V);
            check(hipDeviceSynchronize(), "sync s full");
            check(hipMemcpy(hl.data(), d_logits, V * 4, hipMemcpyDeviceToHost), "d2h full");
            return quma_sample_full_logits_node(hl.data(), V, nullptr, nullptr, nullptr, 0, gc, cfg, rng, cands);
        }
    };

    for (const auto & tc : configs) {
        // A. Pure Batch=1 rollout
        std::vector<int32_t> seq_b1;
        uint64_t h_b1 = 0x123456789ABCDEFULL;
        QumaGenCounts gc_b1; gc_b1.init(V);
        QumaSplitMix64 rng_b1(tc.seed);
        std::vector<float> row;
        for (int s = 0; s < STEPS; ++s) {
            synth_logits(h_b1, V, row);
            int32_t y = gpu_eval_single(row, gc_b1, tc.cfg, rng_b1);
            seq_b1.push_back(y);
            gc_b1.add(y);
            h_b1 = hash_step(h_b1, y);
        }

        // B. Speculative multi-branch Tree + Alg-6 B=1 Bypass rollout
        std::vector<int32_t> seq_sp;
        uint64_t h_sp = 0x123456789ABCDEFULL;
        QumaGenCounts gc_sp; gc_sp.init(V);
        QumaSplitMix64 rng_sp(tc.seed);

        // First token (from prefill)
        synth_logits(h_sp, V, row);
        int32_t anchor = gpu_eval_single(row, gc_sp, tc.cfg, rng_sp);
        seq_sp.push_back(anchor);
        gc_sp.add(anchor);
        h_sp = hash_step(h_sp, anchor);

        int round = 0;
        while ((int) seq_sp.size() < STEPS) {
            // Every 3rd round exercises Alg-6 B=1 bypass for 2 steps!
            if (round % 3 == 2) {
                for (int bs = 0; bs < 2 && (int) seq_sp.size() < STEPS; ++bs) {
                    synth_logits(h_sp, V, row);
                    int32_t y = gpu_eval_single(row, gc_sp, tc.cfg, rng_sp);
                    seq_sp.push_back(y);
                    gc_sp.add(y);
                    h_sp = hash_step(h_sp, y);
                    anchor = y;
                }
                ++round;
                continue;
            }

            // Build deterministic branching draft tree of N=7 nodes (root=0, branches at 0 and 1,
            // intentionally including repeated tokens 5..12 so path delta penalties fire!)
            int32_t t_tok[7];
            int32_t t_par[7] = { -1, 0, 0, 1, 1, 2, 3 };
            uint64_t t_hash[7];
            t_tok[0]  = anchor;
            t_hash[0] = h_sp;

            // Deterministic drafter proposes top logits (pure function of prefix, zero RNG!)
            for (int u = 1; u < 7; ++u) {
                int p = t_par[u];
                synth_logits(t_hash[p], V, row);
                // Pick 1st or 2nd best token depending on sibling index
                int rank = 0;
                for (int prev = 1; prev < u; ++prev) if (t_par[prev] == p) rank++;
                std::vector<std::pair<float, int32_t>> tmp;
                for (int j = 0; j < V; ++j) if (row[j] > 7.5f) tmp.push_back({ row[j], j });
                std::sort(tmp.begin(), tmp.end(), quma_cand_better);
                t_tok[u]  = tmp[std::min<size_t>((size_t) rank, tmp.size() - 1)].second;
                t_hash[u] = hash_step(t_hash[p], t_tok[u]);
            }

            // Target evaluates all 7 tree nodes in parallel into d_logits[7, V]
            std::vector<float> h_batch(7 * V);
            for (int u = 0; u < 7; ++u) {
                synth_logits(t_hash[u], V, row);
                std::memcpy(h_batch.data() + (size_t) u * V, row.data(), V * sizeof(float));
            }
            check(hipMemcpy(d_logits, h_batch.data(), h_batch.size() * sizeof(float), hipMemcpyHostToDevice), "h2d tree");

            if (tc.cfg.has_penalty()) {
                check(hipMemcpy(d_ttoks, t_tok, 7 * 4, hipMemcpyHostToDevice), "h2d tt");
                k_quma_save_raw_tree_logits<<<1, 64>>>(d_logits, d_ttoks, d_raw, 7, V);
                if (!gc_sp.active.empty()) {
                    std::vector<int32_t> cnts(gc_sp.active.size());
                    for (size_t i = 0; i < gc_sp.active.size(); ++i) cnts[i] = gc_sp.counts[gc_sp.active[i]];
                    check(hipMemcpy(d_pids,  gc_sp.active.data(), gc_sp.active.size() * 4, hipMemcpyHostToDevice), "h2d pid");
                    check(hipMemcpy(d_pcnts, cnts.data(),         cnts.size() * 4,         hipMemcpyHostToDevice), "h2d pcnt");
                    k_quma_apply_penalties<<<dim3(((int) gc_sp.active.size() + 255) / 256, 7), 256>>>(
                        d_logits, d_pids, d_pcnts, (int) gc_sp.active.size(), V,
                        tc.cfg.presence_penalty, tc.cfg.frequency_penalty, tc.cfg.repetition_penalty);
                }
            }

            float h_raw[7 * 8] = {};
            if (tc.cfg.has_penalty()) {
                check(hipMemcpy(h_raw, d_raw, 7 * 8 * 4, hipMemcpyDeviceToHost), "d2h raw");
            }

            int32_t path[8]; int n_acc = 0, cur = 0, n_delta = 0;
            int32_t path_toks[8], path_jidx[8];
            int32_t bonus_tok = -1;
            std::vector<std::pair<float, int32_t>> cands;

            if (tc.cfg.use_top128()) {
                quma_launch_top128(nullptr, d_logits, V, 7, d_ws, d_top_v, d_top_i);
                check(hipDeviceSynchronize(), "sync t top");
                std::vector<float> tv(7 * 128);
                std::vector<int32_t> ti(7 * 128);
                check(hipMemcpy(tv.data(), d_top_v, 7 * 128 * 4, hipMemcpyDeviceToHost), "d2h tv");
                check(hipMemcpy(ti.data(), d_top_i, 7 * 128 * 4, hipMemcpyDeviceToHost), "d2h ti");
                for (;;) {
                    path[n_acc++] = cur;
                    const float * rr = tc.cfg.has_penalty() ? (h_raw + cur * 8) : nullptr;
                    int32_t pred = quma_sample_top128_node(
                        tv.data() + cur * 128, ti.data() + cur * 128, V,
                        rr, path_toks, path_jidx, n_delta, gc_sp, tc.cfg, rng_sp, cands);
                    int match = -1;
                    for (int v = cur + 1; v < 7; ++v) {
                        if (t_par[v] == cur && t_tok[v] == pred) { match = v; break; }
                    }
                    if (match < 0) { bonus_tok = pred; break; }
                    path_toks[n_delta] = pred;
                    path_jidx[n_delta] = match;
                    n_delta++;
                    cur = match;
                }
            } else {
                std::vector<float> hl(V);
                for (;;) {
                    path[n_acc++] = cur;
                    check(hipMemcpy(hl.data(), d_logits + (size_t) cur * V, V * 4, hipMemcpyDeviceToHost), "d2h hl");
                    const float * rr = tc.cfg.has_penalty() ? (h_raw + cur * 8) : nullptr;
                    int32_t pred = quma_sample_full_logits_node(
                        hl.data(), V, rr, path_toks, path_jidx, n_delta, gc_sp, tc.cfg, rng_sp, cands);
                    int match = -1;
                    for (int v = cur + 1; v < 7; ++v) {
                        if (t_par[v] == cur && t_tok[v] == pred) { match = v; break; }
                    }
                    if (match < 0) { bonus_tok = pred; break; }
                    path_toks[n_delta] = pred;
                    path_jidx[n_delta] = match;
                    n_delta++;
                    cur = match;
                }
            }

            // Emit accepted path + bonus token
            for (int k = 1; k < n_acc && (int) seq_sp.size() < STEPS; ++k) {
                int32_t tk = t_tok[path[k]];
                seq_sp.push_back(tk);
                gc_sp.add(tk);
                h_sp = hash_step(h_sp, tk);
            }
            if ((int) seq_sp.size() < STEPS) {
                seq_sp.push_back(bonus_tok);
                gc_sp.add(bonus_tok);
                h_sp = hash_step(h_sp, bonus_tok);
                anchor = bonus_tok;
            }
            ++round;
        }

        assert(seq_b1.size() == seq_sp.size());
        for (size_t i = 0; i < seq_b1.size(); ++i) {
            if (seq_b1[i] != seq_sp[i]) {
                std::fprintf(stderr, "SPEC PARITY FAIL [%s] at step %zu: b1=%d spec=%d\n",
                             tc.name, i, seq_b1[i], seq_sp[i]);
                std::exit(1);
            }
        }
        std::printf("[PASS] test_tree_spec_sampling_bitexact [%s] (%d steps, 100%% bit-exact!)\n", tc.name, STEPS);
    }

    check(hipFree(d_logits), "f logits");
    check(hipFree(d_ws),     "f ws");
    check(hipFree(d_top_v),  "f tv");
    check(hipFree(d_top_i),  "f ti");
    check(hipFree(d_raw),    "f raw");
    check(hipFree(d_ttoks),  "f tt");
    check(hipFree(d_pids),   "f pid");
    check(hipFree(d_pcnts),  "f pcnt");
}

static void test_monte_carlo_unbiased() {
    // 5-token vocabulary with known exact probabilities, branching tree with 2 children of root
    constexpr int V = 5;
    const float logits[V] = { 2.0f, 1.5f, 1.0f, 0.2f, -0.5f };
    QumaSamplingConfig cfg{};
    cfg.temperature = 0.8f;
    cfg.top_p = 1.0f;
    cfg.top_k = 5;

    // Exact target probabilities
    double p_true[V], sum = 0.0;
    for (int i = 0; i < V; ++i) {
        p_true[i] = std::exp((double)((logits[i] - logits[0]) / cfg.temperature));
        sum += p_true[i];
    }
    for (int i = 0; i < V; ++i) p_true[i] /= sum;

    // Draft tree has children {0, 2} under root -> theoretical acceptance prob = p_true[0] + p_true[2]
    const int32_t top_id[128] = { 0, 1, 2, 3, 4 };
    float top_val[128];
    int32_t top_id_full[128];
    for (int i = 0; i < 128; ++i) {
        top_val[i]     = (i < V) ? logits[i] : -1e30f;
        top_id_full[i] = (i < V) ? top_id[i] : 0x7fffffff;
    }

    constexpr int TRIALS = 40000;
    int counts[V] = {};
    int accepted = 0;
    QumaGenCounts empty_gc; empty_gc.init(V);
    std::vector<std::pair<float, int32_t>> cands;

    for (int t = 1; t <= TRIALS; ++t) {
        QumaSplitMix64 rng((uint64_t) t * 0x9E3779B97F4A7C15ULL + 17ULL);
        int32_t y = quma_sample_top128_node(top_val, top_id_full, V, nullptr, nullptr, nullptr, 0,
                                            empty_gc, cfg, rng, cands);
        assert(y >= 0 && y < V);
        counts[y]++;
        if (y == 0 || y == 2) accepted++;
    }

    double max_err = 0.0;
    for (int i = 0; i < V; ++i) {
        double emp = (double) counts[i] / TRIALS;
        max_err = std::max(max_err, std::fabs(emp - p_true[i]));
    }
    double emp_acc = (double) accepted / TRIALS;
    double theo_acc = p_true[0] + p_true[2];
    assert(max_err < 0.008);
    assert(std::fabs(emp_acc - theo_acc) < 0.008);
    std::printf("[PASS] test_monte_carlo_unbiased (trials=%d, max_prob_err=%.5f, acc=%.4f vs theo=%.4f)\n",
                TRIALS, max_err, emp_acc, theo_acc);
}

int main() {
    test_penalty_gpu_cpu_bitexact();
    test_top128_suite();
    test_tree_spec_sampling_bitexact();
    test_monte_carlo_unbiased();
    std::printf("ALL SPEC SAMPLING + PENALTY GPU TESTS PASSED!\n");
    return 0;
}
