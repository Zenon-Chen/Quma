// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-Xe2 -- Standalone Host Unit Tests for Penalty Math & Exact Deterministic-Tree
//             Speculative Sampling (zero GPU required, zero external dependencies).
//
// Build (MSVC):
//   cl /nologo /std:c++17 /O2 /MT /EHsc /W4 /WX /D_CRT_SECURE_NO_WARNINGS
//      /I..\src test_xe2_sampling.cpp kernel32.lib /Fe:test_xe2_sampling.exe
// Build (MinGW):
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -I../src test_xe2_sampling.cpp -o test_xe2_sampling.exe -lkernel32

#include "quma_xe2_sampling.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int g_failures = 0;

#define CHECK_TRUE(cond, msg)                                                                  \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));             \
            ++g_failures;                                                                      \
            return false;                                                                      \
        }                                                                                      \
    } while (0)

#define CHECK_NEAR(a, b, tol, msg)                                                             \
    do {                                                                                       \
        const double _va = (double)(a);                                                        \
        const double _vb = (double)(b);                                                        \
        if (std::fabs(_va - _vb) > (double)(tol)) {                                            \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (got %.9f, expected %.9f, diff %.3e > %.3e)\n", \
                         __FILE__, __LINE__, (msg), _va, _vb, std::fabs(_va - _vb), (double)(tol)); \
            ++g_failures;                                                                      \
            return false;                                                                      \
        }                                                                                      \
    } while (0)

// ============================================================================
// 1. Canonical SplitMix64 Cross-Check (Bit-Exact with QumaRng in quma_engine_dll.cu)
// ============================================================================
static bool test_splitmix64_reference() {
    auto ref_step = [](uint64_t & st) -> uint64_t {
        uint64_t z = (st += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };

    Xe2Rng rng(42ULL);
    uint64_t ref_st = 42ULL;
    for (int i = 0; i < 16; ++i) {
        const uint64_t got = rng.next_u64();
        const uint64_t exp = ref_step(ref_st);
        CHECK_TRUE(got == exp, "SplitMix64 next_u64 mismatch vs reference");
    }

    Xe2Rng rng_f(123456789ULL);
    uint64_t ref_f = 123456789ULL;
    for (int i = 0; i < 32; ++i) {
        const float got = rng_f.next_f32();
        const float exp = (float)(ref_step(ref_f) >> 40) * (1.0f / 16777216.0f);
        CHECK_TRUE(got == exp && got >= 0.0f && got < 1.0f, "SplitMix64 next_f32 mismatch or out of [0,1)");
    }

    std::printf("[PASS] test_splitmix64_reference\n");
    return true;
}

// ============================================================================
// 2. Exact Penalty Formula, Order & Prompt-Exclusion Verification
//    Order: rep_pen (>0 div, <0 mul) -> -presence_penalty -> -frequency_penalty * cnt
// ============================================================================
static bool test_penalty_exact_formula_and_order() {
    Xe2SamplingParams p{};
    p.repetition_penalty = 1.25f;
    p.presence_penalty   = 1.50f;
    p.frequency_penalty  = 0.40f;
    p.temperature        = 0.7f;
    p.top_p              = 0.8f;
    p.top_k              = 20;

    std::string err;
    CHECK_TRUE(p.validate(&err), "valid sampling params rejected");
    CHECK_TRUE(p.has_penalties(), "has_penalties() must be true");
    CHECK_TRUE(!p.is_pure_greedy(), "is_pure_greedy() must be false");

    // Untouched token (cnt == 0): bit-exact original logit
    CHECK_TRUE(xe2_apply_token_penalty(3.25f, 0, p) == 3.25f, "cnt=0 must not modify positive logit");
    CHECK_TRUE(xe2_apply_token_penalty(-2.75f, 0, p) == -2.75f, "cnt=0 must not modify negative logit");

    // Positive logit (+4.0f), cnt=3: (4.0 / 1.25) - 1.50 - 0.40 * 3 = 3.2 - 1.5 - 1.2 = 0.5
    // (Note: wrong order subtracting first would give (4.0 - 2.7) / 1.25 = 1.04!)
    const float pos_res = xe2_apply_token_penalty(4.0f, 3, p);
    CHECK_NEAR(pos_res, 0.5f, 1e-6f, "positive logit penalty order mismatch");

    // Negative logit (-4.0f), cnt=3: (-4.0 * 1.25) - 1.50 - 0.40 * 3 = -5.0 - 1.5 - 1.2 = -7.7
    // (Note: wrong order subtracting first would give (-4.0 - 2.7) * 1.25 = -8.375!)
    const float neg_res = xe2_apply_token_penalty(-4.0f, 3, p);
    CHECK_NEAR(neg_res, -7.7f, 1e-6f, "negative logit penalty order mismatch");

    // Zero logit (0.0f), cnt=2: 0.0 - 1.50 - 0.40 * 2 = -2.3
    const float zero_res = xe2_apply_token_penalty(0.0f, 2, p);
    CHECK_NEAR(zero_res, -2.3f, 1e-6f, "zero logit penalty mismatch");

    // Prompt exclusion & sparse apply_in_place vs const sampler bit-exact parity
    constexpr int32_t V = 64;
    Xe2PenaltyState pen;
    pen.init(V);
    // Suppose prompt tokens were {1, 2, 3} -- they are NEVER added to pen!
    // Only generated tokens {5 (x2), 11 (x1)} are added:
    pen.add(5);
    pen.add(5);
    pen.add(11);
    CHECK_TRUE(pen.count(1) == 0 && pen.count(2) == 0 && pen.count(3) == 0, "prompt tokens must have count 0");
    CHECK_TRUE(pen.count(5) == 2 && pen.count(11) == 1 && pen.unique_count() == 2, "generated counts mismatch");

    std::vector<float> base_logits(V);
    Xe2Rng init_rng(777ULL);
    for (int32_t i = 0; i < V; ++i) {
        base_logits[(size_t) i] = (init_rng.next_f32() - 0.5f) * 8.0f;
    }

    std::vector<std::pair<float, int32_t>> cands_a, cands_b;
    for (uint64_t s = 1; s <= 50; ++s) {
        std::vector<float> mut_logits = base_logits;
        Xe2Rng ra(s), rb(s);
        const int32_t ta = xe2_sample_logits_inplace(mut_logits.data(), V, p, &pen, ra, cands_a);
        const int32_t tb = xe2_sample_logits(base_logits.data(), V, p, &pen, rb, cands_b);
        CHECK_TRUE(ta == tb && ra.state == rb.state, "inplace vs const sampler mismatch");
        // Verify untouched prompt tokens were untouched in mut_logits
        CHECK_TRUE(mut_logits[1] == base_logits[1] && mut_logits[2] == base_logits[2], "prompt logit unexpectedly modified");
        // Verify generated token 5 was modified accurately
        CHECK_NEAR(mut_logits[5], xe2_apply_token_penalty(base_logits[5], 2, p), 1e-6f, "inplace penalty value mismatch");
    }

    // Invalid parameter rejection checks
    Xe2SamplingParams bad_t{}; bad_t.temperature = -0.1f;
    CHECK_TRUE(!bad_t.validate(&err), "negative temp must fail validate");
    Xe2SamplingParams bad_r{}; bad_r.repetition_penalty = 0.0f;
    CHECK_TRUE(!bad_r.validate(&err), "zero repeat_penalty must fail validate");

    std::printf("[PASS] test_penalty_exact_formula_and_order\n");
    return true;
}

// ============================================================================
// 3. Greedy + Penalties Mode (temp=0): Anti-Repetition, Tie-Breaking & Zero RNG Drift
// ============================================================================
static bool test_greedy_with_penalties_and_ties() {
    constexpr int32_t V = 8;
    std::vector<float> base = { 1.0f, 5.0f, 4.0f, 4.0f, 2.0f, 0.5f, -1.0f, -2.0f };

    Xe2SamplingParams p{};
    p.temperature      = 0.0f;
    p.presence_penalty = 1.5f;
    CHECK_TRUE(p.has_penalties() && !p.is_pure_greedy(), "greedy+penalty flags mismatch");

    Xe2PenaltyState pen;
    pen.init(V);
    Xe2Rng rng(999ULL);
    const uint64_t initial_rng_state = rng.state;
    std::vector<std::pair<float, int32_t>> cands;

    // Step 0: no generated tokens yet -> tok 1 (5.0f)
    const int32_t t0 = xe2_sample_logits(base.data(), V, p, &pen, rng, cands);
    CHECK_TRUE(t0 == 1, "step 0 must pick tok 1");
    pen.add(t0);

    // Step 1: tok 1 drops from 5.0 -> 3.5; tok 2 & tok 3 tie at 4.0 -> smaller ID (tok 2) wins!
    const int32_t t1 = xe2_sample_logits(base.data(), V, p, &pen, rng, cands);
    CHECK_TRUE(t1 == 2, "step 1 must break tie in favor of smaller token ID 2");
    pen.add(t1);

    // Step 2: tok 2 drops to 2.5 -> tok 3 (4.0f) wins!
    const int32_t t2 = xe2_sample_logits(base.data(), V, p, &pen, rng, cands);
    CHECK_TRUE(t2 == 3, "step 2 must pick tok 3");
    pen.add(t2);

    // Step 3: tok 3 drops to 2.5; tok 1 is still 3.5 -> tok 1 wins again!
    const int32_t t3 = xe2_sample_logits(base.data(), V, p, &pen, rng, cands);
    CHECK_TRUE(t3 == 1, "step 3 must pick tok 1 (3.5 > 2.5)");

    // Verify RNG state was NEVER touched in temp=0 mode!
    CHECK_TRUE(rng.state == initial_rng_state, "temp=0 mode must not consume RNG");

    std::printf("[PASS] test_greedy_with_penalties_and_ties\n");
    return true;
}

// ============================================================================
// 4. Path-Incremental Penalties & On-Demand Node Logits Fetch in Speculative Tree
// ============================================================================
static bool test_tree_path_incremental_penalty_and_ondemand_fetch() {
    // Tree (N=8):
    //   0 (anchor=10) -> { 1 (tok=99), 2 (tok=20) }
    //   1 -> { 3 (tok=98), 4 (tok=97) }
    //   2 -> { 5 (tok=20), 6 (tok=30) }
    //   5 -> { 7 (tok=30) }
    // Non-contiguous accepted path we will engineer via frequency_penalty:
    //   At node 0: raw logits favor tok=20 (+6.0) over tok=30 (+4.5). Baseline cnt=0 -> picks 20 -> accepts node 2!
    //   At node 2: raw logits favor tok=20 (+6.0) over tok=30 (+4.5). Now path cnt(20)=1!
    //              With freq_pen=1.0, pres_pen=0.0: 20 drops to 5.0 > 4.5 -> picks 20 AGAIN -> accepts node 5!
    //   At node 5: raw logits STILL favor tok=20 (+6.0) over tok=30 (+4.5). Now path cnt(20)=2!
    //              20 drops to 4.0 < 4.5 -> picks 30 -> accepts node 7!
    //   At node 7: raw logits favor tok=40 (+7.0) -> no children -> emits bonus_tok = 40!
    // Expected path: [0, 2, 5, 7], need_kv_compact = true, emitted = [20, 20, 30, 40],
    // fetched nodes ONLY {0, 2, 5, 7} (nodes 1, 3, 4, 6 MUST NEVER be fetched!).
    constexpr int32_t V = 64;
    Xe2DraftTree tree{};
    tree.N = 8;
    const int32_t pars[8] = { -1,  0,  0,  1,  1,  2,  2,  5 };
    const int32_t toks[8] = { 10, 99, 20, 98, 97, 20, 30, 30 };
    for (int i = 0; i < 8; ++i) { tree.parent[i] = pars[i]; tree.tokens[i] = toks[i]; }
    CHECK_TRUE(xe2_emit_hl_dfs_bytecode(tree) && xe2_validate_tree_invariants(tree), "tree invariants failed");

    std::vector<std::vector<float>> node_logits(8, std::vector<float>(V, -5.0f));
    for (int u : { 0, 2, 5 }) {
        node_logits[(size_t) u][20] = 6.0f;
        node_logits[(size_t) u][30] = 4.5f;
    }
    node_logits[7][40] = 7.0f;
    // Put poison NaNs on unvisited nodes {1, 3, 4, 6} to prove they are never read!
    for (int u : { 1, 3, 4, 6 }) {
        node_logits[(size_t) u][0] = std::numeric_limits<float>::quiet_NaN();
    }

    Xe2SamplingParams sp{};
    sp.temperature       = 0.0f;
    sp.frequency_penalty = 1.0f;

    Xe2PenaltyState pen;
    pen.init(V);
    pen.add(10); // anchor already generated

    Xe2Rng rng(42ULL);
    std::vector<std::pair<float, int32_t>> cands;
    std::vector<float> scratch_row(V);
    int fetch_counts[8] = {};

    Xe2AcceptResult acc{};
    const bool ok = xe2_sample_accept_path(
        tree, V,
        [&](int32_t idx) -> float * {
            ++fetch_counts[idx];
            scratch_row = node_logits[(size_t) idx];
            return scratch_row.data();
        },
        sp, pen, rng, cands, 16, 62, 63, acc);

    CHECK_TRUE(ok, "xe2_sample_accept_path returned false");
    CHECK_TRUE(acc.valid_acc == 4, "expected valid_acc == 4");
    CHECK_TRUE(acc.path[0] == 0 && acc.path[1] == 2 && acc.path[2] == 5 && acc.path[3] == 7, "expected path [0,2,5,7]");
    CHECK_TRUE(acc.need_kv_compact, "non-contiguous path must set need_kv_compact=true");
    CHECK_TRUE(acc.n_emitted == 4, "expected 4 emitted tokens");
    CHECK_TRUE(acc.emitted_tokens[0] == 20 && acc.emitted_tokens[1] == 20 &&
               acc.emitted_tokens[2] == 30 && acc.emitted_tokens[3] == 40, "emitted tokens mismatch");
    CHECK_TRUE(acc.bonus_tok == 40 && acc.next_anchor_tok == 40, "bonus_tok mismatch");
    CHECK_TRUE(pen.count(10) == 1 && pen.count(20) == 2 && pen.count(30) == 1 && pen.count(40) == 1,
               "final pen_state counts mismatch after tree walk");

    // Verify strictly on-demand fetch: ONLY {0, 2, 5, 7} fetched once each; {1, 3, 4, 6} fetched 0 times!
    CHECK_TRUE(fetch_counts[0] == 1 && fetch_counts[2] == 1 && fetch_counts[5] == 1 && fetch_counts[7] == 1,
               "visited nodes must be fetched exactly once");
    CHECK_TRUE(fetch_counts[1] == 0 && fetch_counts[3] == 0 && fetch_counts[4] == 0 && fetch_counts[6] == 0,
               "rejected sibling branches must NEVER be fetched");

    std::printf("[PASS] test_tree_path_incremental_penalty_and_ondemand_fetch\n");
    return true;
}

// ============================================================================
// 5. Stateful Autoregressive Mock Target + Speculative Tree + Bypass vs Pure N=1
//    Proves 100% Token-for-Token Parity (first_diff == -1) Across All Regimes!
// ============================================================================
static inline uint64_t mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// Deterministic autoregressive mock logits depending on exact prefix hash + length.
// Produces realistic peaked top-10 + occasional ties + optional EOG + negative tail.
static void mock_target_logits(const std::vector<int32_t> & prefix, int32_t V,
                               int32_t eos_id, int32_t pad_id, bool inject_eog,
                               std::vector<float> & out_logits) {
    out_logits.assign((size_t) V, -6.0f);
    uint64_t h = 0x123456789ABCDEF0ULL ^ ((uint64_t) prefix.size() * 0x9E3779B97F4A7C15ULL);
    for (int32_t t : prefix) {
        h = mix64(h ^ (uint64_t)(uint32_t) t);
    }
    // 16 hot candidate tokens in [0..V-1] (including near-ties and occasional repeated favorites)
    for (int k = 0; k < 16; ++k) {
        const uint64_t r = mix64(h + (uint64_t) k * 31ULL);
        int32_t tid = (int32_t)(r % (uint64_t) std::min<int32_t>(V, 64));
        if (k >= 12 && V > 64) {
            tid = (int32_t)(r % (uint64_t) V); // exercise full vocab tail too!
        }
        const float lv = 5.5f - (float) k * 0.35f + (float)((r >> 16) & 7u) * 0.05f;
        if (lv > out_logits[(size_t) tid]) out_logits[(size_t) tid] = lv;
    }
    // Add some negative logits in [-4, -0.5] to test rep_pen < 0 branch
    for (int k = 0; k < 8; ++k) {
        const uint64_t r = mix64(h + 1000ULL + (uint64_t) k);
        const int32_t tid = (int32_t)(r % (uint64_t) V);
        if (out_logits[(size_t) tid] < -5.5f) {
            out_logits[(size_t) tid] = -0.5f - (float)(r & 31u) * 0.1f;
        }
    }
    if (inject_eog && prefix.size() >= 19) {
        out_logits[(size_t) eos_id] = 9.0f;
        out_logits[(size_t) pad_id] = 8.5f;
    }
}

// Deterministic mock drafter (pure function of prefix, matching DFlash2's determinism theorem!).
// When `low_acc_mode` is true, crafts intentionally noisy trees so Xe2SpecController triggers
// real adaptive N=1 bypass bursts (bypass_rem = 16) and re-probes back to tree spec!
static void mock_build_draft_tree(const std::vector<int32_t> & prefix, int32_t anchor_tok,
                                  int32_t V, int32_t eff_n, int32_t eos_id, int32_t pad_id,
                                  bool inject_eog, bool low_acc_mode, Xe2DraftTree & tree) {
    tree = Xe2DraftTree{};
    const int32_t N = std::clamp<int32_t>(eff_n, 1, XE2_MAX_VERIFY_N);
    tree.N = N;
    tree.tokens[0] = anchor_tok;
    tree.parent[0] = -1;

    // Multi-branch topology for N>=5 to exercise non-contiguous paths & need_kv_compact=true
    // N=8: 0 -> {1, 2}, 1 -> {3}, 2 -> {4, 5}, 4 -> {6}, 5 -> {7}
    static const int32_t PAR8[8] = { -1, 0, 0, 1, 2, 2, 4, 5 };
    std::vector<std::vector<int32_t>> node_prefix((size_t) N);
    node_prefix[0] = prefix;
    node_prefix[0].push_back(anchor_tok);

    std::vector<float> tmp_logits;
    for (int32_t u = 1; u < N; ++u) {
        const int32_t p = (N >= 5) ? PAR8[u] : (u - 1);
        tree.parent[u] = p;
        // Count how many siblings under p already exist so each child proposes a distinct top candidate!
        int sib_rank = 0;
        for (int32_t prev = 1; prev < u; ++prev) {
            if (tree.parent[prev] == p) ++sib_rank;
        }
        mock_target_logits(node_prefix[(size_t) p], V, eos_id, pad_id, inject_eog, tmp_logits);
        // Find top-(sib_rank + 1) raw logit token (or intentionally miss in low_acc_mode)
        int32_t picked = 0;
        if (low_acc_mode && (u & 1) == 1) {
            picked = (int32_t)((mix64((uint64_t) u + prefix.size() * 13ULL)) % (uint64_t) V);
        } else {
            std::vector<std::pair<float, int32_t>> top;
            top.reserve(32);
            for (int32_t i = 0; i < V; ++i) {
                if (tmp_logits[(size_t) i] > -5.5f) top.push_back({ tmp_logits[(size_t) i], i });
            }
            std::sort(top.begin(), top.end(), [](const auto & a, const auto & b) {
                return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
            });
            const size_t idx = (size_t) sib_rank < top.size() ? (size_t) sib_rank : 0;
            picked = top.empty() ? 0 : top[idx].second;
        }
        tree.tokens[u] = picked;
        node_prefix[(size_t) u] = node_prefix[(size_t) p];
        node_prefix[(size_t) u].push_back(picked);
    }
    xe2_emit_hl_dfs_bytecode(tree);
}

static bool run_parity_case(const char * name, int32_t V, int32_t n_gen,
                            const Xe2SamplingParams & sp, bool inject_eog, bool low_acc_mode,
                            bool require_bypass = false) {
    const int32_t eos_id = V - 2;
    const int32_t pad_id = V - 1;
    const std::vector<int32_t> prompt = { 7, 13, 29, 3, 41, 19 };
    const uint64_t eff_seed = Xe2Rng::resolve_seed(sp.seed);

    // --- 1. Pure N=1 Golden Run ---
    std::vector<int32_t> gold_toks;
    gold_toks.reserve((size_t) n_gen);
    Xe2Rng rng_gold(eff_seed);
    Xe2PenaltyState pen_gold;
    pen_gold.init(V);
    std::vector<std::pair<float, int32_t>> cands_g;
    std::vector<float> logits_g;

    std::vector<int32_t> hist_g = prompt;
    mock_target_logits(hist_g, V, eos_id, pad_id, inject_eog, logits_g);
    int32_t cur = xe2_sample_logits_inplace(logits_g.data(), V, sp, nullptr, rng_gold, cands_g);
    pen_gold.add(cur);
    gold_toks.push_back(cur);

    while ((int32_t) gold_toks.size() < n_gen && cur != eos_id && cur != pad_id) {
        hist_g.push_back(cur);
        mock_target_logits(hist_g, V, eos_id, pad_id, inject_eog, logits_g);
        cur = xe2_sample_logits_inplace(logits_g.data(), V, sp, &pen_gold, rng_gold, cands_g);
        pen_gold.add(cur);
        gold_toks.push_back(cur);
    }

    // --- 2. Speculative Tree + Bypass Run ---
    std::vector<int32_t> spec_toks;
    spec_toks.reserve((size_t) n_gen);
    Xe2Rng rng_spec(eff_seed);
    Xe2PenaltyState pen_spec;
    pen_spec.init(V);
    std::vector<std::pair<float, int32_t>> cands_s;
    std::vector<float> logits_s;

    Xe2SpecController spec{};
    spec.cfg.vocab_size   = V;
    spec.cfg.eos_id       = eos_id;
    spec.cfg.pad_id       = pad_id;
    spec.cfg.adapt_enabled = true;
    spec.cfg.use_tree     = true;
    spec.cfg.max_verify_n = 8;

    std::vector<int32_t> hist_s = prompt;
    mock_target_logits(hist_s, V, eos_id, pad_id, inject_eog, logits_s);
    int32_t first_tok = xe2_sample_logits_inplace(logits_s.data(), V, sp, nullptr, rng_spec, cands_s);
    pen_spec.add(first_tok);
    spec.init_after_prefill(prompt.data(), prompt.size(), first_tok);
    spec_toks.push_back(first_tok);

    int32_t rounds = 0;
    int32_t tot_acc = 0;
    int32_t compact_hits = 0;

    if ((int32_t) spec_toks.size() < n_gen && first_tok != eos_id && first_tok != pad_id) {
        int32_t anchor_tok = first_tok;
        while ((int32_t) spec_toks.size() < n_gen) {
            if (spec.should_bypass_spec()) {
                // Exact mirror of QumaXe2Engine::decode_one_with_df2_inject_sample!
                hist_s.push_back(anchor_tok);
                mock_target_logits(hist_s, V, eos_id, pad_id, inject_eog, logits_s);
                anchor_tok = xe2_sample_logits_inplace(logits_s.data(), V, sp, &pen_spec, rng_spec, cands_s);
                pen_spec.add(anchor_tok);
                spec.kv_len     += 1;
                spec.df2_kv_ctx += 1;
                spec.update_draft_vocab(anchor_tok);
                spec.on_bypass_step();
                spec_toks.push_back(anchor_tok);
                ++rounds;
                ++tot_acc;
                if (anchor_tok == eos_id || anchor_tok == pad_id) break;
                continue;
            }

            const int32_t rem = n_gen - (int32_t) spec_toks.size();
            const Xe2DraftBudget budget = spec.compute_budget(rem + 1);
            Xe2DraftTree tree{};
            mock_build_draft_tree(hist_s, anchor_tok, V, budget.eff_n_nodes, eos_id, pad_id,
                                  inject_eog, low_acc_mode, tree);
            CHECK_TRUE(xe2_validate_tree_invariants(tree), "draft tree invariants failed");

            // Precompute exact prefix for each tree node (simulating cl_verify[N])
            std::vector<std::vector<int32_t>> node_hist((size_t) tree.N);
            node_hist[0] = hist_s;
            node_hist[0].push_back(tree.tokens[0]);
            for (int32_t u = 1; u < tree.N; ++u) {
                node_hist[(size_t) u] = node_hist[(size_t) tree.parent[u]];
                node_hist[(size_t) u].push_back(tree.tokens[u]);
            }

            Xe2AcceptResult acc{};
            if (sp.is_pure_greedy()) {
                int32_t top1[16] = {};
                for (int32_t u = 0; u < tree.N; ++u) {
                    mock_target_logits(node_hist[(size_t) u], V, eos_id, pad_id, inject_eog, logits_s);
                    top1[u] = xe2_sample_prepared_logits(logits_s.data(), V, sp, rng_spec, cands_s);
                }
                CHECK_TRUE(xe2_extract_accept_path(tree, top1, rem, eos_id, pad_id, acc), "greedy extract failed");
                for (int i = 0; i < acc.n_emitted; ++i) pen_spec.add(acc.emitted_tokens[i]);
            } else {
                const bool ok = xe2_sample_accept_path(
                    tree, V,
                    [&](int32_t node_idx) -> float * {
                        mock_target_logits(node_hist[(size_t) node_idx], V, eos_id, pad_id, inject_eog, logits_s);
                        return logits_s.data();
                    },
                    sp, pen_spec, rng_spec, cands_s, rem, eos_id, pad_id, acc);
                CHECK_TRUE(ok, "xe2_sample_accept_path failed");
            }

            if (acc.need_kv_compact) ++compact_hits;
            for (int i = 0; i < acc.n_emitted; ++i) spec_toks.push_back(acc.emitted_tokens[i]);
            for (int k = 0; k < acc.valid_acc; ++k) {
                hist_s.push_back(tree.tokens[acc.path[k]]);
            }
            spec.advance_after_commit(acc);
            ++rounds;
            tot_acc += acc.valid_acc;

            const bool stop = acc.hit_eog || ((int32_t) spec_toks.size() >= n_gen) ||
                              acc.next_anchor_tok == eos_id || acc.next_anchor_tok == pad_id;
            if (stop) break;
            anchor_tok = acc.next_anchor_tok;
        }
    }

    // Compare token sequences bit-for-bit!
    int first_diff = -1;
    const size_t cmp_n = std::min(gold_toks.size(), spec_toks.size());
    for (size_t i = 0; i < cmp_n; ++i) {
        if (gold_toks[i] != spec_toks[i]) { first_diff = (int) i; break; }
    }
    if (first_diff < 0 && gold_toks.size() != spec_toks.size()) first_diff = (int) cmp_n;

    if (first_diff != -1) {
        std::fprintf(stderr, "[FAIL] parity '%s': first_diff=%d (gold=%zu, spec=%zu)\n",
                     name, first_diff, gold_toks.size(), spec_toks.size());
        ++g_failures;
        return false;
    }
    CHECK_TRUE(rng_gold.state == rng_spec.state, "final RNG state diverged between N=1 and Spec!");
    for (int32_t t : gold_toks) {
        CHECK_TRUE(pen_gold.count(t) == pen_spec.count(t), "final penalty count diverged between N=1 and Spec!");
    }
    if (require_bypass) {
        CHECK_TRUE(spec.bypass_steps_tot > 0, "expected low_acc_mode to trigger bypass burst steps");
    }

    std::printf("[PASS] parity %-34s | toks=%3zu | first_diff=-1 | mean_acc=%.2f | compact=%d | bypass=%d\n",
                name, spec_toks.size(),
                (rounds > 0) ? ((double) tot_acc / (double) rounds) : 1.0,
                compact_hits, spec.bypass_steps_tot);
    return true;
}

static bool test_spec_tree_and_bypass_vs_n1_bitexact() {
    // 1. Pure greedy
    {
        Xe2SamplingParams sp{};
        if (!run_parity_case("pure_greedy_V2048", 2048, 96, sp, false, false)) return false;
    }
    // 2. Greedy + all 3 penalties
    {
        Xe2SamplingParams sp{};
        sp.temperature        = 0.0f;
        sp.presence_penalty   = 1.5f;
        sp.frequency_penalty  = 0.35f;
        sp.repetition_penalty = 1.18f;
        if (!run_parity_case("greedy_all_penalties", 2048, 96, sp, false, false)) return false;
    }
    // 3. Qwen4 Non-Thinking official preset
    {
        Xe2SamplingParams sp{};
        sp.temperature      = 0.7f;
        sp.top_p            = 0.80f;
        sp.top_k            = 20;
        sp.presence_penalty = 1.5f;
        sp.seed             = 42ULL;
        if (!run_parity_case("qwen4_non_thinking_preset", 2048, 128, sp, false, false)) return false;
    }
    // 4. Qwen4 Thinking official preset
    {
        Xe2SamplingParams sp{};
        sp.temperature      = 1.0f;
        sp.top_p            = 0.95f;
        sp.top_k            = 20;
        sp.presence_penalty = 0.0f;
        sp.seed             = 42ULL;
        if (!run_parity_case("qwen4_thinking_preset", 2048, 128, sp, false, false)) return false;
    }
    // 5. Full-vocab (top_k=0) + all 3 penalties
    {
        Xe2SamplingParams sp{};
        sp.temperature        = 0.9f;
        sp.top_p              = 1.0f;
        sp.top_k              = 0;
        sp.presence_penalty   = 0.5f;
        sp.frequency_penalty  = 0.25f;
        sp.repetition_penalty = 1.20f;
        sp.seed               = 1337ULL;
        if (!run_parity_case("full_vocab_all_penalties", 2048, 100, sp, false, false)) return false;
    }
    // 6. Forced bypass burst (tree -> bypass 16 steps -> re-probe tree!) with sampling + penalties
    {
        Xe2SamplingParams sp{};
        sp.temperature        = 1.1f;
        sp.top_p              = 0.90f;
        sp.top_k              = 16;
        sp.presence_penalty   = 0.8f;
        sp.frequency_penalty  = 0.2f;
        sp.repetition_penalty = 1.15f;
        sp.seed               = 2027ULL;
        if (!run_parity_case("tree_plus_bypass_burst", 2048, 120, sp, false, true, true)) return false;
    }
    // 7. Mid-tree EOG termination
    {
        Xe2SamplingParams sp{};
        sp.temperature      = 0.7f;
        sp.top_p            = 0.80f;
        sp.top_k            = 20;
        sp.presence_penalty = 1.5f;
        sp.seed             = 99ULL;
        if (!run_parity_case("mid_tree_eog_stop", 2048, 64, sp, true, false)) return false;
    }
    // 8. Exact n_predict edge clamps (1, 2, 3, 5, 7, 17)
    {
        Xe2SamplingParams sp{};
        sp.temperature      = 0.8f;
        sp.top_p            = 0.85f;
        sp.top_k            = 12;
        sp.presence_penalty = 1.0f;
        sp.seed             = 555ULL;
        for (int32_t ng : { 1, 2, 3, 5, 7, 17 }) {
            char label[64];
            std::snprintf(label, sizeof(label), "n_predict_clamp_%d", ng);
            if (!run_parity_case(label, 512, ng, sp, false, false)) return false;
        }
    }
    // 9. Realistic full Qwen4 vocab size V=248320 (both top_k=20 and top_k=0!)
    {
        Xe2SamplingParams sp{};
        sp.temperature      = 0.7f;
        sp.top_p            = 0.80f;
        sp.top_k            = 20;
        sp.presence_penalty = 1.5f;
        sp.seed             = 42ULL;
        if (!run_parity_case("qwen4_V248320_topk20", 248320, 24, sp, false, false)) return false;

        sp.top_k = 0;
        sp.top_p = 0.92f;
        sp.seed  = 77ULL;
        if (!run_parity_case("qwen4_V248320_fullvocab", 248320, 20, sp, false, false)) return false;
    }
    return true;
}

// ============================================================================
// 6. Monte Carlo Distribution Unbiasedness Proof (Exact Theoretical Match)
//    Proves xe2_sample_accept_path produces 100% unbiased samples from the exact
//    penalized + temperature + top_k + top_p target distribution regardless of
//    draft tree topology, AND hits theoretical max acceptance sum_{v in ch(0)} p_0(x_v)!
// ============================================================================
static std::vector<double> exact_target_probs(const std::vector<float> & raw_logits,
                                              const Xe2PenaltyState & pen,
                                              const Xe2SamplingParams & p) {
    const int32_t V = (int32_t) raw_logits.size();
    std::vector<float> adj((size_t) V);
    float mx = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < V; ++i) {
        adj[(size_t) i] = xe2_apply_token_penalty(raw_logits[(size_t) i], pen.count(i), p);
        if (adj[(size_t) i] > mx) mx = adj[(size_t) i];
    }
    std::vector<std::pair<float, int32_t>> cands;
    for (int32_t i = 0; i < V; ++i) {
        const float sc = (adj[(size_t) i] - mx) / p.temperature;
        if (sc >= -20.0f) cands.push_back({ sc, i });
    }
    auto cmp = [](const auto & a, const auto & b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    };
    std::sort(cands.begin(), cands.end(), cmp);
    if (p.top_k > 0 && (int32_t) cands.size() > p.top_k) cands.resize((size_t) p.top_k);

    double sum = 0.0;
    for (auto & c : cands) { c.first = std::exp(c.first); sum += (double) c.first; }
    size_t keep = cands.size();
    if (p.top_p > 0.0f && p.top_p < 1.0f) {
        double cum = 0.0;
        const double thresh = (double) p.top_p * sum;
        for (size_t i = 0; i < cands.size(); ++i) {
            cum += (double) cands[i].first;
            if (cum >= thresh) { keep = i + 1; break; }
        }
        sum = cum;
    }
    std::vector<double> probs((size_t) V, 0.0);
    for (size_t i = 0; i < keep; ++i) {
        probs[(size_t) cands[i].second] = (double) cands[i].first / sum;
    }
    return probs;
}

static bool test_monte_carlo_unbiasedness() {
    constexpr int32_t V = 8;
    const std::vector<float> logits_root = { 2.4f, 1.9f, 1.5f, 1.1f, 0.6f, 0.2f, -0.5f, -1.2f };
    // Step 1 logits depend on which child was accepted:
    const std::vector<float> logits_ch1  = { 1.8f, 2.2f, 1.4f, 0.9f, 0.3f, -0.1f, -0.7f, -1.0f };
    const std::vector<float> logits_ch2  = { 0.8f, 1.2f, 2.5f, 1.6f, 0.7f,  0.1f, -0.4f, -0.8f };

    // Deliberately partial / adversarial tree:
    //   0 (anchor=7) -> { 1 (tok=1), 2 (tok=3) }  (misses top-0 token=0 on purpose!)
    //   1 -> { 3 (tok=2) }
    //   2 -> { 4 (tok=0) }
    Xe2DraftTree tree{};
    tree.N = 5;
    tree.tokens[0] = 7; tree.parent[0] = -1;
    tree.tokens[1] = 1; tree.parent[1] = 0;
    tree.tokens[2] = 3; tree.parent[2] = 0;
    tree.tokens[3] = 2; tree.parent[3] = 1;
    tree.tokens[4] = 0; tree.parent[4] = 2;
    CHECK_TRUE(xe2_emit_hl_dfs_bytecode(tree) && xe2_validate_tree_invariants(tree), "MC tree invalid");

    Xe2SamplingParams sp{};
    sp.temperature        = 0.85f;
    sp.top_k              = 6;
    sp.top_p              = 0.88f;
    sp.presence_penalty   = 1.20f;
    sp.frequency_penalty  = 0.30f;
    sp.repetition_penalty = 1.15f;

    // Exact analytical distributions
    Xe2PenaltyState pen_base; pen_base.init(V); pen_base.add(7);
    const std::vector<double> p0 = exact_target_probs(logits_root, pen_base, sp);

    Xe2PenaltyState pen_ch1 = pen_base; pen_ch1.add(1);
    const std::vector<double> p1_given_1 = exact_target_probs(logits_ch1, pen_ch1, sp);

    Xe2PenaltyState pen_ch2 = pen_base; pen_ch2.add(3);
    const std::vector<double> p1_given_3 = exact_target_probs(logits_ch2, pen_ch2, sp);

    const double theo_accept_rate = p0[1] + p0[3];

    constexpr int64_t N_MC = 200000;
    int64_t cnt_x0[V] = {};
    int64_t cnt_x1_g1[V] = {};
    int64_t cnt_x1_g3[V] = {};
    int64_t n_acc_step0 = 0;

    std::vector<float> scratch(V);
    std::vector<std::pair<float, int32_t>> cands;

    for (int64_t trial = 0; trial < N_MC; ++trial) {
        Xe2Rng rng((uint64_t)(trial + 1) * 0x9E3779B97F4A7C15ULL);
        Xe2PenaltyState pen;
        pen.init(V);
        pen.add(7);

        Xe2AcceptResult acc{};
        const bool ok = xe2_sample_accept_path(
            tree, V,
            [&](int32_t idx) -> float * {
                if (idx == 0)      scratch = logits_root;
                else if (idx == 1) scratch = logits_ch1;
                else if (idx == 2) scratch = logits_ch2;
                else               scratch = logits_root; // leaf bonus (not tested for x2)
                return scratch.data();
            },
            sp, pen, rng, cands, 2, 99, 98, acc);
        CHECK_TRUE(ok && acc.n_emitted >= 1, "MC sample failed");

        const int32_t x0 = acc.emitted_tokens[0];
        ++cnt_x0[x0];
        if (acc.valid_acc >= 2) {
            ++n_acc_step0;
            CHECK_TRUE(acc.n_emitted == 2, "accepted step-0 child with cap=2 must emit 2 tokens");
            const int32_t x1 = acc.emitted_tokens[1];
            if (x0 == 1) ++cnt_x1_g1[x1];
            else if (x0 == 3) ++cnt_x1_g3[x1];
            else CHECK_TRUE(false, "unexpected accepted token");
        }
    }

    // 1. Check step-0 empirical marginal vs exact p0 (within 4.5 sigma & Pearson chi-square)
    double chi2 = 0.0;
    int df = -1;
    for (int32_t i = 0; i < V; ++i) {
        const double emp = (double) cnt_x0[i] / (double) N_MC;
        if (p0[(size_t) i] == 0.0) {
            CHECK_TRUE(cnt_x0[i] == 0, "truncated-out token (outside top_k/top_p) must NEVER be sampled!");
        } else {
            const double se = std::sqrt(p0[(size_t) i] * (1.0 - p0[(size_t) i]) / (double) N_MC);
            CHECK_NEAR(emp, p0[(size_t) i], 4.5 * se, "step-0 empirical marginal outside 4.5 sigma");
            const double exp_c = p0[(size_t) i] * (double) N_MC;
            const double d = (double) cnt_x0[i] - exp_c;
            chi2 += (d * d) / exp_c;
            ++df;
        }
    }
    // For df <= 7, chi2 < 30.0 corresponds to p > 1e-4 (expected value = df)
    CHECK_TRUE(chi2 < 30.0, "step-0 Pearson chi-square failed unbiasedness check");

    // 2. Check theoretical max acceptance rate sum_{v in ch(0)} p_0(x_v)
    const double emp_acc = (double) n_acc_step0 / (double) N_MC;
    const double se_acc  = std::sqrt(theo_accept_rate * (1.0 - theo_accept_rate) / (double) N_MC);
    CHECK_NEAR(emp_acc, theo_accept_rate, 4.5 * se_acc, "acceptance rate outside 4.5 sigma of theoretical max");

    // 3. Check step-1 conditional distributions P(X1 | X0=1) and P(X1 | X0=3) (with path penalty!)
    auto check_cond = [&](const char * lbl, int64_t n_sub, const int64_t * cnts, const std::vector<double> & p_theo) -> bool {
        CHECK_TRUE(n_sub > 5000, "insufficient conditional samples");
        for (int32_t i = 0; i < V; ++i) {
            const double emp = (double) cnts[i] / (double) n_sub;
            if (p_theo[(size_t) i] == 0.0) {
                CHECK_TRUE(cnts[i] == 0, lbl);
            } else {
                const double se = std::sqrt(p_theo[(size_t) i] * (1.0 - p_theo[(size_t) i]) / (double) n_sub);
                CHECK_NEAR(emp, p_theo[(size_t) i], 4.5 * se, lbl);
            }
        }
        return true;
    };
    if (!check_cond("conditional P(X1|X0=1) unbiasedness", cnt_x0[1], cnt_x1_g1, p1_given_1)) return false;
    if (!check_cond("conditional P(X1|X0=3) unbiasedness", cnt_x0[3], cnt_x1_g3, p1_given_3)) return false;

    std::printf("[PASS] test_monte_carlo_unbiasedness (N=%lld, chi2=%.2f [df=%d], emp_acc=%.5f vs theo=%.5f)\n",
                (long long) N_MC, chi2, df, emp_acc, theo_accept_rate);
    return true;
}

int main() {
    std::printf("=== Quma-Xe2 Sampling & Penalty Unit Test Suite ===\n");
    test_splitmix64_reference();
    test_penalty_exact_formula_and_order();
    test_greedy_with_penalties_and_ties();
    test_tree_path_incremental_penalty_and_ondemand_fetch();
    test_spec_tree_and_bypass_vs_n1_bitexact();
    test_monte_carlo_unbiasedness();

    if (g_failures > 0) {
        std::fprintf(stderr, "=== FAILED (%d failure(s)) ===\n", g_failures);
        return 1;
    }
    std::printf("=== ALL QUMA-XE2 SAMPLING TESTS PASSED (0 FAILURES) ===\n");
    return 0;
}
