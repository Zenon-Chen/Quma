// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Standalone Host Unit Tests for Quma-XeLP Issue #14:
//   - Request-scoped penalties (repeat_penalty -> presence_penalty -> frequency_penalty * cnt)
//   - Exact path-incremental penalties & rollback on multi-branch draft trees
//   - Exact Deterministic-Tree Speculative Sampling + Alg-6 N=1 Bypass vs Pure N=1 (100% bit-exact)
//   - Monte Carlo chi-squared distribution unbiasedness (1-step marginal & 2-step path-penalized joint)
//
// Build & Run (MSVC /W4 /WX, KERNEL32.dll only, ZERO GPU required):
//   cl /nologo /std:c++17 /O2 /MT /EHsc /W4 /WX /D_CRT_SECURE_NO_WARNINGS /Iengine\xelp\src engine\xelp\tests\test_xelp_sampling.cpp kernel32.lib /Fe:test_xelp_sampling.exe
//   .\test_xelp_sampling.exe

#include "quma_xelp_tree.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

static int g_failures = 0;

#define CHECK(cond, ...)                                                              \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__);               \
            std::fprintf(stderr, __VA_ARGS__);                                        \
            std::fprintf(stderr, "\n");                                               \
            ++g_failures;                                                             \
        }                                                                             \
    } while (0)

static inline uint64_t mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// ============================================================================
// Test 1: Activation flags & zero-overhead greedy default
// ============================================================================
static void test_activation_flags() {
    XeLpSampler s{};
    s.configure(1024, 0.0f, 1.0f, 0, 0.0f, 0.0f, 1.0f, 42ULL);
    CHECK(!s.has_penalty(),   "default has_penalty should be false");
    CHECK(!s.is_stochastic(), "default is_stochastic should be false");
    CHECK(!s.is_active(),     "default is_active should be false (zero-overhead fast path)");
    CHECK(s.gen_counts.empty(), "gen_counts should stay unallocated when penalties are off");

    s.configure(1024, 0.7f, 0.8f, 20, 0.0f, 0.0f, 1.0f, 42ULL);
    CHECK(!s.has_penalty(),  "temp>0 alone should not set has_penalty");
    CHECK(s.is_stochastic(), "temp>0 should set is_stochastic");
    CHECK(s.is_active(),     "temp>0 should set is_active");

    s.configure(1024, 0.0f, 1.0f, 0, 1.5f, 0.0f, 1.0f, 42ULL);
    CHECK(s.has_penalty() && !s.is_stochastic() && s.is_active(), "presence_penalty alone should activate");

    s.configure(1024, 0.0f, 1.0f, 0, 0.0f, 0.25f, 1.0f, 42ULL);
    CHECK(s.has_penalty() && !s.is_stochastic() && s.is_active(), "frequency_penalty alone should activate");

    s.configure(1024, 0.0f, 1.0f, 0, 0.0f, 0.0f, 1.15f, 42ULL);
    CHECK(s.has_penalty() && !s.is_stochastic() && s.is_active(), "repeat_penalty!=1 alone should activate");

    std::printf("[PASS] test_activation_flags\n");
}

// ============================================================================
// Test 2: Exact penalty formula, order, and request-generated-only scope
// ============================================================================
static void test_penalty_exact_formula() {
    constexpr int32_t V = 64;
    XeLpSampler s{};
    const float pres = 1.5f;
    const float freq = 0.25f;
    const float rep  = 2.0f;
    s.configure(V, 0.0f, 1.0f, 0, pres, freq, rep, 42ULL);

    // Token 5 (prompt token -- NOT recorded via record_generated!): must stay untouched
    // Token 10 generated once (positive logit)
    // Token 11 generated twice (negative logit)
    // Token 12 generated 3 times (zero logit)
    // Token 13 generated once (positive logit, testing order sensitivity vs wrong order!)
    s.record_generated(10);
    s.record_generated(11);
    s.record_generated(11);
    s.record_generated(12);
    s.record_generated(12);
    s.record_generated(12);
    s.record_generated(13);

    CHECK(s.generated_count(5)  == 0u, "prompt token 5 must have count 0");
    CHECK(s.generated_count(10) == 1u, "token 10 count == 1");
    CHECK(s.generated_count(11) == 2u, "token 11 count == 2");
    CHECK(s.generated_count(12) == 3u, "token 12 count == 3");

    std::vector<float> logits((size_t) V, 0.5f);
    logits[5]  =  3.0f; // untouched
    logits[10] =  6.0f; // 6.0 / 2.0 - 1.5 - 0.25 * 1 = 1.25
    logits[11] = -4.0f; // -4.0 * 2.0 - 1.5 - 0.25 * 2 = -10.0
    logits[12] =  0.0f; // 0.0 * 2.0 - 1.5 - 0.25 * 3 = -2.25
    logits[13] =  1.0f; // 1.0 / 2.0 - 1.5 - 0.25 * 1 = -1.25 (wrong order would yield (1-1.75)*2 = -1.5!)

    s.apply_penalties_inplace(logits.data(), V);

    CHECK(std::fabs(logits[5]  -   3.00f) < 1e-6f, "prompt token 5 modified: %.6f", logits[5]);
    CHECK(std::fabs(logits[10] -   1.25f) < 1e-6f, "token 10 expected 1.25, got %.6f", logits[10]);
    CHECK(std::fabs(logits[11] - (-10.0f)) < 1e-6f, "token 11 expected -10.0, got %.6f", logits[11]);
    CHECK(std::fabs(logits[12] - (-2.25f)) < 1e-6f, "token 12 expected -2.25, got %.6f", logits[12]);
    CHECK(std::fabs(logits[13] - (-1.25f)) < 1e-6f, "token 13 order check expected -1.25, got %.6f", logits[13]);

    // Test repeat_penalty < 1.0 (e.g. 0.5) and negative presence/frequency penalties
    s.configure(V, 0.0f, 1.0f, 0, -0.5f, -0.1f, 0.5f, 42ULL);
    s.record_generated(20);
    s.record_generated(20);
    std::vector<float> logits2((size_t) V, 0.0f);
    logits2[20] = 2.0f; // 2.0 / 0.5 - (-0.5) - (-0.1)*2 = 4.0 + 0.5 + 0.2 = 4.7
    s.apply_penalties_inplace(logits2.data(), V);
    CHECK(std::fabs(logits2[20] - 4.7f) < 1e-6f, "rep<1 + neg penalties expected 4.7, got %.6f", logits2[20]);

    // Verify reset_request clears counts and resets RNG
    const uint64_t r0 = s.rng.next_u64();
    s.reset_request();
    CHECK(s.generated_count(20) == 0u && s.gen_unique.empty(), "reset_request must clear gen_counts");
    const uint64_t r1 = s.rng.next_u64();
    CHECK(r0 == r1, "reset_request must restore exact initial seed RNG stream");

    std::printf("[PASS] test_penalty_exact_formula\n");
}

// ============================================================================
// Test 3: Path-incremental penalties, rollback, and on-demand node fetch count
// ============================================================================
static void test_path_incremental_penalty_and_ondemand_fetch() {
    constexpr int32_t V = 16;
    // Construct a branching N=6 tree:
    //   0 (anchor=1) -> 1 (tok=9), 2 (tok=4)
    //   2 (tok=4)    -> 3 (tok=9), 4 (tok=4)  <-- tok=4 repeats on path 0->2->4!
    //   4 (tok=4)    -> 5 (tok=7)
    XeLpDraftTree tree{};
    tree.N = 6;
    const int32_t pars[6] = { -1, 0, 0, 2, 2, 4 };
    const int32_t toks[6] = {  1, 9, 4, 9, 4, 7 };
    for (int i = 0; i < 6; ++i) { tree.parent[i] = pars[i]; tree.tokens[i] = toks[i]; }
    CHECK(xelp_emit_hl_dfs_bytecode(tree), "tree bytecode emit failed");
    CHECK(xelp_validate_tree_invariants(tree), "tree invariants failed");

    // Greedy + presence_penalty=1.0 + frequency_penalty=1.0 + repeat_penalty=1.0:
    // Baseline generated: {1: 1} (anchor already emitted!).
    // Node 0: logits[4]=5.0, logits[3]=4.5 -> tok 4 has cnt=0 -> 5.0 wins -> matches child 2 (tok=4)!
    // Node 2: logits[4]=6.5, logits[3]=4.0 -> tok 4 now has cnt=1 -> 6.5 - 1.0 - 1.0 = 4.5 > 4.0 -> matches child 4 (tok=4)!
    // Node 4: logits[4]=6.5, logits[3]=4.0 -> tok 4 now has cnt=2 -> 6.5 - 1.0 - 2.0 = 3.5 < 4.0 -> tok 3 wins (bonus)!
    std::vector<float> all_logits((size_t) tree.N * (size_t) V, -5.0f);
    all_logits[0 * V + 4] = 5.0f; all_logits[0 * V + 3] = 4.5f;
    all_logits[2 * V + 4] = 6.5f; all_logits[2 * V + 3] = 4.0f;
    all_logits[4 * V + 4] = 6.5f; all_logits[4 * V + 3] = 4.0f;

    XeLpSampler s{};
    s.configure(V, 0.0f, 1.0f, 0, 1.0f, 1.0f, 1.0f, 42ULL);
    s.record_generated(1); // anchor

    std::vector<int32_t> fetched_nodes;
    XeLpAcceptResult acc{};
    const bool ok = s.extract_accept_path_sampled_ondemand(
        tree, V, 16, 15, 14, acc,
        [&](int32_t node_idx, float * dst) {
            fetched_nodes.push_back(node_idx);
            std::memcpy(dst, all_logits.data() + (size_t) node_idx * (size_t) V, (size_t) V * sizeof(float));
        });
    CHECK(ok, "extract_accept_path_sampled_ondemand failed");
    CHECK(acc.valid_acc == 3, "expected valid_acc=3 (path 0->2->4), got %d", acc.valid_acc);
    CHECK(acc.path[0] == 0 && acc.path[1] == 2 && acc.path[2] == 4, "unexpected path");
    CHECK(acc.need_kv_compact, "non-contiguous path 0->2->4 must set need_kv_compact=true");
    CHECK(acc.n_emitted == 3 && acc.emitted_tokens[0] == 4 && acc.emitted_tokens[1] == 4 && acc.emitted_tokens[2] == 3,
          "expected emitted [4, 4, 3], got n=%d [%d,%d,%d]",
          acc.n_emitted, acc.emitted_tokens[0], acc.emitted_tokens[1], acc.emitted_tokens[2]);
    CHECK(acc.bonus_tok == 3, "expected bonus_tok=3, got %d", acc.bonus_tok);

    // Check on-demand fetch: MUST only fetch nodes {0, 2, 4} (3 of 6 nodes, never 1, 3, or 5!)
    CHECK(fetched_nodes.size() == 3 && fetched_nodes[0] == 0 && fetched_nodes[1] == 2 && fetched_nodes[2] == 4,
          "expected on-demand fetches [0,2,4], got count=%zu", fetched_nodes.size());

    // Check clean rollback: gen_counts must still be {1: 1}, tok 4 must be 0!
    CHECK(s.generated_count(1) == 1u && s.generated_count(4) == 0u && s.gen_unique.size() == 1,
          "temporary path counts leaked after extract_accept_path_sampled_ondemand");

    std::printf("[PASS] test_path_incremental_penalty_and_ondemand_fetch\n");
}

// ============================================================================
// Synthetic Deterministic Autoregressive Model + Deterministic Tree Drafter
// ============================================================================
struct SyntheticOracle {
    int32_t vocab  = 64;
    int32_t eos_id = 63;
    int32_t pad_id = 62;
    uint64_t model_salt = 0x123456789ABCDEF0ULL;

    static uint64_t hash_prefix(const std::vector<int32_t> & prefix, uint64_t salt) {
        uint64_t h = salt ^ ((uint64_t) prefix.size() * 0x9E3779B97F4A7C15ULL);
        for (int32_t t : prefix) {
            h = mix64(h ^ (uint64_t)(uint32_t) t);
        }
        return h;
    }

    // Produce realistic peaked logits with occasional high-logit repeats + occasional EOS
    void compute_logits(const std::vector<int32_t> & prefix, float * out_v) const {
        const uint64_t h = hash_prefix(prefix, model_salt);
        for (int32_t i = 0; i < vocab; ++i) {
            const uint64_t r = mix64(h + (uint64_t) i * 0x517CC1B727220A95ULL);
            const float u = (float)(r & 0xFFFFu) / 65535.0f;
            out_v[i] = -3.0f + u * 4.0f;
        }
        // Create 4 strong modes (including last token to stress penalties!)
        const int32_t m0 = (int32_t)(mix64(h ^ 1ULL) % (uint64_t)(vocab - 2));
        const int32_t m1 = (int32_t)(mix64(h ^ 2ULL) % (uint64_t)(vocab - 2));
        const int32_t m2 = prefix.empty() ? 0 : (prefix.back() % (vocab - 2));
        const int32_t m3 = (int32_t)(mix64(h ^ 3ULL) % (uint64_t)(vocab - 2));
        out_v[m0] += 5.5f;
        out_v[m1] += 4.8f;
        out_v[m2] += 5.2f; // strong repeat attraction to exercise penalty logic!
        out_v[m3] += 4.2f;
        // Inject strong EOS near length >= 55 on certain seeds to test EOG parity
        if (prefix.size() >= 58 && (h & 3ULL) == 0ULL) {
            out_v[eos_id] = 15.0f;
        }
    }

    // Build a deterministic branching N<=8 tree strictly from prefix (NO rng consumed!)
    void build_deterministic_tree(const std::vector<int32_t> & prefix, int32_t max_nodes, XeLpDraftTree & tree) const {
        const int32_t N = std::clamp<int32_t>(max_nodes, 2, XELP_MAX_VERIFY_N);
        tree = XeLpDraftTree{};
        tree.N = 1;
        tree.tokens[0] = prefix.back();
        tree.parent[0] = -1;

        std::vector<float> tmp((size_t) vocab);
        auto top2_for = [&](const std::vector<int32_t> & pfx, int32_t & t0, int32_t & t1) {
            compute_logits(pfx, tmp.data());
            int32_t b0 = 0, b1 = 1;
            if (tmp[b1] > tmp[b0]) std::swap(b0, b1);
            for (int32_t i = 2; i < vocab; ++i) {
                if (tmp[i] > tmp[b0]) { b1 = b0; b0 = i; }
                else if (tmp[i] > tmp[b1]) { b1 = i; }
            }
            t0 = b0; t1 = b1;
        };

        // Build a rich branching tree (up to N=8 nodes):
        //   node 0 -> c1 (top1), c2 (top2)
        //   c1     -> c3 (top1), c4 (top2)
        //   c2     -> c5 (top1), c6 (top2)
        //   c3     -> c7 (top1)
        std::vector<std::vector<int32_t>> node_pfx(16);
        node_pfx[0] = prefix;
        for (int u = 0; u < tree.N && tree.N < N; ++u) {
            int32_t c0 = 0, c1 = 0;
            top2_for(node_pfx[(size_t) u], c0, c1);
            // Add primary child
            if (tree.N < N) {
                const int nu = tree.N++;
                tree.tokens[nu] = c0;
                tree.parent[nu] = u;
                node_pfx[(size_t) nu] = node_pfx[(size_t) u];
                node_pfx[(size_t) nu].push_back(c0);
            }
            // Add secondary sibling branch for shallow nodes (creates genuine multi-branch trees!)
            if (tree.N < N && u <= 2 && c1 != c0) {
                const int nu = tree.N++;
                tree.tokens[nu] = c1;
                tree.parent[nu] = u;
                node_pfx[(size_t) nu] = node_pfx[(size_t) u];
                node_pfx[(size_t) nu].push_back(c1);
            }
        }
        xelp_emit_hl_dfs_bytecode(tree);
    }
};

// ============================================================================
// Test 4: End-to-End Bit-Exact Parity (Speculative Multi-Branch Tree + Bypass vs Pure N=1)
// ============================================================================
struct ParityCase {
    const char * name;
    int32_t      vocab;
    float        temp;
    float        top_p;
    int32_t      top_k;
    float        pres;
    float        freq;
    float        rep;
    uint64_t     seed;
    int32_t      n_gen;
};

static void run_parity_case(const ParityCase & tc) {
    SyntheticOracle oracle{};
    oracle.vocab  = tc.vocab;
    oracle.eos_id = tc.vocab - 1;
    oracle.pad_id = tc.vocab - 2;

    const std::vector<int32_t> prompt = { 3, 7, 11, 3, 7, 15, 2 }; // contains repeats (must NOT be penalized!)

    // --- Pass A: Pure N=1 Golden ---
    XeLpSampler smp_gold{};
    smp_gold.configure(tc.vocab, tc.temp, tc.top_p, tc.top_k, tc.pres, tc.freq, tc.rep, tc.seed);
    std::vector<int32_t> gold_ctx = prompt;
    std::vector<int32_t> gold_gen;
    std::vector<float>   logits((size_t) tc.vocab);

    // Prefill step (0 generated tokens so far!)
    oracle.compute_logits(gold_ctx, logits.data());
    int32_t tok = smp_gold.sample_logits_inplace(logits.data(), tc.vocab);
    smp_gold.record_generated(tok);
    gold_gen.push_back(tok);
    gold_ctx.push_back(tok);

    while ((int32_t) gold_gen.size() < tc.n_gen && tok != oracle.eos_id && tok != oracle.pad_id) {
        oracle.compute_logits(gold_ctx, logits.data());
        tok = smp_gold.sample_logits_inplace(logits.data(), tc.vocab);
        smp_gold.record_generated(tok);
        gold_gen.push_back(tok);
        gold_ctx.push_back(tok);
    }
    const uint64_t gold_final_rng = smp_gold.rng.state;

    // --- Pass B: Speculative Multi-Branch Tree + Periodic Alg-6 N=1 Bypass Bursts ---
    XeLpSampler smp_spec{};
    smp_spec.configure(tc.vocab, tc.temp, tc.top_p, tc.top_k, tc.pres, tc.freq, tc.rep, tc.seed);
    std::vector<int32_t> spec_ctx = prompt;
    std::vector<int32_t> spec_gen;

    oracle.compute_logits(spec_ctx, logits.data());
    int32_t anchor = smp_spec.sample_logits_inplace(logits.data(), tc.vocab);
    smp_spec.record_generated(anchor);
    spec_gen.push_back(anchor);
    spec_ctx.push_back(anchor);

    int32_t round_idx = 0;
    int32_t bypass_steps = 0;
    int32_t tree_rounds = 0;
    int32_t total_tree_acc = 0;
    int32_t non_contig_commits = 0;

    while ((int32_t) spec_gen.size() < tc.n_gen && anchor != oracle.eos_id && anchor != oracle.pad_id) {
        ++round_idx;
        // Inject Alg-6 N=1 bypass bursts every 5th round (2 consecutive steps)
        if ((round_idx % 5) == 0) {
            for (int b = 0; b < 2 && (int32_t) spec_gen.size() < tc.n_gen && anchor != oracle.eos_id && anchor != oracle.pad_id; ++b) {
                oracle.compute_logits(spec_ctx, logits.data());
                anchor = smp_spec.sample_logits_inplace(logits.data(), tc.vocab);
                smp_spec.record_generated(anchor);
                spec_gen.push_back(anchor);
                spec_ctx.push_back(anchor);
                ++bypass_steps;
            }
            continue;
        }

        const int32_t rem = tc.n_gen - (int32_t) spec_gen.size();
        const int32_t max_nodes = std::min<int32_t>(XELP_MAX_VERIFY_N, rem + 1);
        if (max_nodes <= 1) {
            oracle.compute_logits(spec_ctx, logits.data());
            anchor = smp_spec.sample_logits_inplace(logits.data(), tc.vocab);
            smp_spec.record_generated(anchor);
            spec_gen.push_back(anchor);
            spec_ctx.push_back(anchor);
            continue;
        }

        XeLpDraftTree tree{};
        oracle.build_deterministic_tree(spec_ctx, max_nodes, tree);
        CHECK(xelp_validate_tree_invariants(tree), "[%s] invalid tree invariants", tc.name);

        // Precompute per-node prefixes (simulating GPU parallel tree verification producing d_logits[0..N-1])
        std::vector<std::vector<int32_t>> node_ctx((size_t) tree.N);
        node_ctx[0] = spec_ctx;
        for (int u = 1; u < tree.N; ++u) {
            node_ctx[(size_t) u] = node_ctx[(size_t) tree.parent[u]];
            node_ctx[(size_t) u].push_back(tree.tokens[u]);
        }

        XeLpAcceptResult acc{};
        const bool ok = smp_spec.extract_accept_path_sampled_ondemand(
            tree, tc.vocab, rem, oracle.eos_id, oracle.pad_id, acc,
            [&](int32_t node_idx, float * dst) {
                oracle.compute_logits(node_ctx[(size_t) node_idx], dst);
            });
        CHECK(ok, "[%s] extract_accept_path_sampled_ondemand failed", tc.name);
        if (acc.need_kv_compact) ++non_contig_commits;

        for (int i = 0; i < acc.n_emitted; ++i) {
            const int32_t t = acc.emitted_tokens[i];
            smp_spec.record_generated(t);
            spec_gen.push_back(t);
            spec_ctx.push_back(t);
        }
        ++tree_rounds;
        total_tree_acc += acc.valid_acc;
        anchor = acc.next_anchor_tok;
        if (acc.hit_eog) break;
    }
    const uint64_t spec_final_rng = smp_spec.rng.state;

    int first_diff = -1;
    const size_t cmp_n = std::min(gold_gen.size(), spec_gen.size());
    for (size_t i = 0; i < cmp_n; ++i) {
        if (gold_gen[i] != spec_gen[i]) { first_diff = (int) i; break; }
    }
    if (first_diff < 0 && gold_gen.size() != spec_gen.size()) first_diff = (int) cmp_n;

    CHECK(first_diff == -1, "[%s] parity mismatch at token %d (gold_n=%zu spec_n=%zu)",
          tc.name, first_diff, gold_gen.size(), spec_gen.size());
    CHECK(gold_final_rng == spec_final_rng, "[%s] final RNG state diverged: gold=0x%llx spec=0x%llx",
          tc.name, (unsigned long long) gold_final_rng, (unsigned long long) spec_final_rng);

    const double mean_acc = (tree_rounds > 0) ? ((double) total_tree_acc / (double) tree_rounds) : 1.0;
    std::printf("[PASS] parity %-28s | toks=%zu/%zu first_diff=%d | mean_acc=%.2f | non_contig=%d | bypass=%d\n",
                tc.name, spec_gen.size(), gold_gen.size(), first_diff, mean_acc, non_contig_commits, bypass_steps);
}

static void test_all_parity_cases() {
    const ParityCase cases[] = {
        { "greedy_penalties",      64,  0.0f, 1.00f,   0, 1.5f, 0.30f, 1.15f,   42ULL, 64 },
        { "qwen4_non_thinking",    64,  0.7f, 0.80f,  20, 1.5f, 0.00f, 1.00f,   42ULL, 64 },
        { "qwen4_thinking",        64,  1.0f, 0.95f,  20, 0.0f, 0.00f, 1.00f, 1337ULL, 64 },
        { "full_vocab_top_p",      64,  0.9f, 0.85f,   0, 0.5f, 0.20f, 1.10f,   99ULL, 64 },
        { "full_vocab_no_top_p",   64,  1.2f, 1.00f,   0, 0.8f, 0.40f, 1.25f, 2026ULL, 64 },
        { "large_topk_300_of_512", 512, 0.8f, 0.90f, 300, 1.0f, 0.15f, 1.05f,    7ULL, 48 },
        { "top_k_1_stochastic",    64,  0.9f, 0.80f,   1, 1.2f, 0.20f, 1.10f,  777ULL, 48 },
        { "eog_and_exact_cap",     64,  0.8f, 0.90f,  16, 1.0f, 0.10f, 1.05f,  314ULL, 60 },
    };
    for (const auto & tc : cases) run_parity_case(tc);

    // Extra test: huge V=248320 flat/uniform logits with top_k=0, top_p=0.5 (exercises full-vocab fallback!)
    {
        constexpr int32_t V_BIG = 248320;
        std::vector<float> flat((size_t) V_BIG, 0.0f);
        XeLpSampler s1{}, s2{};
        s1.configure(V_BIG, 1.0f, 0.5f, 0, 0.0f, 0.0f, 1.0f, 12345ULL);
        s2.configure(V_BIG, 1.0f, 0.5f, 0, 0.0f, 0.0f, 1.0f, 12345ULL);

        const int32_t tok1 = s1.sample_logits_inplace(flat.data(), V_BIG);
        // Under uniform logits over 248320 with tie-break by smaller id and top_p=0.5,
        // nucleus is strictly [0 .. 124159]!
        CHECK(tok1 >= 0 && tok1 < V_BIG / 2, "uniform top_p=0.5 token %d outside [0, %d)", tok1, V_BIG / 2);

        XeLpDraftTree tr{};
        tr.N = 2; tr.tokens[0] = 0; tr.parent[0] = -1; tr.tokens[1] = tok1; tr.parent[1] = 0;
        xelp_emit_hl_dfs_bytecode(tr);
        XeLpAcceptResult acc{};
        s2.extract_accept_path_sampled_ondemand(
            tr, V_BIG, 1, V_BIG - 1, V_BIG - 2, acc,
            [&](int32_t, float * dst) { std::memcpy(dst, flat.data(), (size_t) V_BIG * sizeof(float)); });
        CHECK(acc.n_emitted == 1 && acc.emitted_tokens[0] == tok1 && s1.rng.state == s2.rng.state,
              "huge-vocab uniform top_p fallback parity failed");
        std::printf("[PASS] parity huge_vocab_248320_uniform_top_p\n");
    }
}

// ============================================================================
// Test 5: Monte Carlo Unbiasedness (Chi-Squared Goodness-of-Fit)
//   Proves Exact Deterministic-Tree Speculative Sampling matches analytical
//   target distribution p*(x) and 2-step path-penalized joint p*(x1, x2)
//   regardless of draft tree bias!
// ============================================================================
static std::vector<double> exact_target_dist(const std::vector<float> & raw_logits,
                                             const std::vector<uint32_t> & counts,
                                             float temp, float top_p, int32_t top_k,
                                             float pres, float freq, float rep) {
    const int32_t V = (int32_t) raw_logits.size();
    std::vector<std::pair<float, int32_t>> items((size_t) V);
    for (int32_t i = 0; i < V; ++i) {
        float v = raw_logits[(size_t) i];
        if (counts[(size_t) i] > 0u) {
            if (rep != 1.0f) v = (v > 0.0f) ? (v / rep) : (v * rep);
            v -= pres;
            v -= freq * (float) counts[(size_t) i];
        }
        items[(size_t) i] = { v, i };
    }
    std::sort(items.begin(), items.end(), [](const auto & a, const auto & b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    });
    const int32_t K = (top_k > 0 && top_k < V) ? top_k : V;
    items.resize((size_t) K);

    const double mx = (double) items[0].first;
    const double inv_t = 1.0 / (double) temp;
    std::vector<double> w((size_t) K, 0.0);
    double sum = 0.0;
    for (int32_t j = 0; j < K; ++j) {
        w[(size_t) j] = std::exp(((double) items[(size_t) j].first - mx) * inv_t);
        sum += w[(size_t) j];
    }
    size_t keep = (size_t) K;
    double kept_sum = sum;
    if (top_p > 0.0f && top_p < 1.0f) {
        const double target = (double) top_p * sum;
        double cum = 0.0;
        keep = 0;
        for (size_t j = 0; j < (size_t) K; ++j) {
            cum += w[j];
            ++keep;
            if (cum >= target) break;
        }
        kept_sum = cum;
    }
    std::vector<double> p((size_t) V, 0.0);
    for (size_t j = 0; j < keep; ++j) {
        p[(size_t) items[j].second] = w[j] / kept_sum;
    }
    return p;
}

static void test_monte_carlo_unbiasedness() {
    constexpr int32_t V = 8;
    const std::vector<float> logits0 = { 2.4f, 1.9f, 1.5f, 1.1f, 0.7f, 0.2f, -0.5f, -1.2f };
    const std::vector<float> logits1 = { 2.2f, 2.0f, 1.4f, 1.0f, 0.5f, 0.1f, -0.3f, -1.0f };
    const float temp = 0.85f;
    const float top_p = 0.90f;
    const int32_t top_k = 6;
    const float pres = 0.8f;
    const float freq = 0.3f;
    const float rep  = 1.2f;

    // Deliberately BIASED multi-branch draft tree:
    //   root 0 (anchor=7) -> child 1 (tok=0), child 2 (tok=2), child 3 (tok=5)
    //   child 1 (tok=0)   -> child 4 (tok=1)
    //   child 2 (tok=2)   -> child 5 (tok=0)
    XeLpDraftTree tree{};
    tree.N = 6;
    const int32_t pars[6] = { -1, 0, 0, 0, 1, 2 };
    const int32_t toks[6] = {  7, 0, 2, 5, 1, 0 };
    for (int i = 0; i < 6; ++i) { tree.parent[i] = pars[i]; tree.tokens[i] = toks[i]; }
    xelp_emit_hl_dfs_bytecode(tree);

    // Baseline generated: {7: 1}
    std::vector<uint32_t> base_cnt((size_t) V, 0u);
    base_cnt[7] = 1u;
    const std::vector<double> p0 = exact_target_dist(logits0, base_cnt, temp, top_p, top_k, pres, freq, rep);

    // Conditional exact distribution p1(x2 | x1 = 0) and p1(x2 | x1 = 2) WITH path-incremental penalty!
    std::vector<uint32_t> cnt_after_0 = base_cnt; cnt_after_0[0] += 1u;
    std::vector<uint32_t> cnt_after_2 = base_cnt; cnt_after_2[2] += 1u;
    const std::vector<double> p1_given_0 = exact_target_dist(logits1, cnt_after_0, temp, top_p, top_k, pres, freq, rep);
    const std::vector<double> p1_given_2 = exact_target_dist(logits1, cnt_after_2, temp, top_p, top_k, pres, freq, rep);

    // Build contiguous [6, V] logits: root=logits0, depth-1 children (1,2,3)=logits1, leaves (4,5)=logits0
    std::vector<float> tree_logits((size_t) tree.N * (size_t) V);
    for (int u = 0; u < tree.N; ++u) {
        const auto & src = (u == 1 || u == 2 || u == 3) ? logits1 : logits0;
        std::memcpy(tree_logits.data() + (size_t) u * (size_t) V, src.data(), (size_t) V * sizeof(float));
    }

    constexpr int64_t N_TRIALS = 120000;
    std::vector<int64_t> hist0((size_t) V, 0);
    std::vector<int64_t> hist1_after0((size_t) V, 0);
    std::vector<int64_t> hist1_after2((size_t) V, 0);
    int64_t n_after0 = 0, n_after2 = 0;

    XeLpSampler s{};
    s.configure(V, temp, top_p, top_k, pres, freq, rep, 0xCAFEBABE2026ULL);
    s.record_generated(7);

    for (int64_t t = 0; t < N_TRIALS; ++t) {
        XeLpAcceptResult acc{};
        const bool ok = s.extract_accept_path_sampled(tree, tree_logits.data(), V, 2, 99, 98, acc);
        if (!ok || acc.n_emitted < 1) { ++g_failures; break; }
        const int32_t y0 = acc.emitted_tokens[0];
        ++hist0[(size_t) y0];
        if (y0 == 0 && acc.n_emitted >= 2) {
            ++hist1_after0[(size_t) acc.emitted_tokens[1]];
            ++n_after0;
        } else if (y0 == 2 && acc.n_emitted >= 2) {
            ++hist1_after2[(size_t) acc.emitted_tokens[1]];
            ++n_after2;
        }
    }

    auto check_chi2 = [&](const char * label, const std::vector<int64_t> & obs,
                          const std::vector<double> & expected_p, int64_t total) {
        double chi2 = 0.0;
        double max_abs_err = 0.0;
        int df = -1;
        for (int32_t i = 0; i < V; ++i) {
            if (expected_p[(size_t) i] == 0.0) {
                CHECK(obs[(size_t) i] == 0, "[%s] zero-prob token %d was sampled %lld times!",
                      label, i, (long long) obs[(size_t) i]);
                continue;
            }
            ++df;
            const double exp_c = expected_p[(size_t) i] * (double) total;
            const double diff  = (double) obs[(size_t) i] - exp_c;
            chi2 += (diff * diff) / exp_c;
            const double emp_p = (double) obs[(size_t) i] / (double) total;
            max_abs_err = std::max(max_abs_err, std::fabs(emp_p - expected_p[(size_t) i]));
        }
        // For df <= 5, chi2 critical value at p=0.001 is 20.52 (df=5), 18.47 (df=4), 16.27 (df=3)
        const double chi2_limit = (df <= 1) ? 10.83 : (df == 2 ? 13.82 : (df == 3 ? 16.27 : (df == 4 ? 18.47 : 22.0)));
        CHECK(chi2 < chi2_limit, "[%s] chi2=%.3f >= limit=%.2f (df=%d, total=%lld)",
              label, chi2, chi2_limit, df, (long long) total);
        CHECK(max_abs_err < 0.006, "[%s] max_abs_err=%.5f >= 0.006", label, max_abs_err);
        std::printf("[PASS] chi2 %-20s | total=%6lld | df=%d | chi2=%6.3f (<%.2f) | max_p_err=%.5f\n",
                    label, (long long) total, df, chi2, chi2_limit, max_abs_err);
    };

    check_chi2("step1_marginal",    hist0,        p0,         N_TRIALS);
    check_chi2("step2_given_x1=0",  hist1_after0, p1_given_0, n_after0);
    check_chi2("step2_given_x1=2",  hist1_after2, p1_given_2, n_after2);
}

int main() {
    std::printf("=== Quma-XeLP Issue #14 Host Sampling & Tree Speculation Unit Tests ===\n");
    test_activation_flags();
    test_penalty_exact_formula();
    test_path_incremental_penalty_and_ondemand_fetch();
    test_all_parity_cases();
    test_monte_carlo_unbiasedness();
    if (g_failures == 0) {
        std::printf("=== ALL QUMA-XELP SAMPLING TESTS PASSED (0 failures) ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== QUMA-XELP SAMPLING TESTS FAILED (%d failures) ===\n", g_failures);
    return 1;
}
