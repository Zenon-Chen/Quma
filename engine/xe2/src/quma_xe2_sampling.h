#pragma once
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-Xe2 -- Exact Lossless Deterministic-Tree Speculative Sampler & Penalty Engine
//   - 100% mathematically aligned with Quma gfx11 / gfx90c / xelp:
//       * Penalties applied ONLY to tokens generated in the current request (never prompt)
//       * Exact penalty order: repetition_penalty (>0 divide, <0 multiply)
//                              -> -presence_penalty -> -frequency_penalty * count
//       * Deterministic SplitMix64 PRNG (identical to QumaRng in quma_engine_dll.cu)
//       * Sampling order: penalties -> temperature -> top_k (tie-broken) -> softmax -> top_p -> draw
//       * Exact Deterministic-Tree Speculative Sampling:
//           For node `cur`, apply baseline + accepted-path incremental penalties to d_logits[cur],
//           sample y with shared rng: if y matches child v of cur, accept v and descend;
//           otherwise emit bonus_tok = y and stop.
//           Guarantees 100% mathematical unbiasedness and 100% token-for-token parity vs pure N=1!
//   - Zero external dependencies (pure C++17 STL + quma_xe2_tree.h), zero GPU VRAM overhead.

#include "quma_xe2_types.h"
#include "quma_xe2_tree.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

// ============================================================================
// 1. Sampling & Penalty Parameters
// ============================================================================
struct Xe2SamplingParams {
    float    temperature        = 0.0f;  // <= 0 => deterministic greedy argmax (penalties still apply!)
    float    top_p              = 1.0f;  // Nucleus cutoff in (0, 1); <= 0 or >= 1 disables
    int32_t  top_k              = 0;     // Top-K cutoff; <= 0 disables
    float    presence_penalty   = 0.0f;  // Subtracted once if gen_count[tok] > 0
    float    frequency_penalty  = 0.0f;  // Subtracted * gen_count[tok] if gen_count[tok] > 0
    float    repetition_penalty = 1.0f;  // > 0: if logit > 0 divide, else multiply (1.0 disables)
    uint64_t seed               = 42ULL; // SplitMix64 seed (0 = time-based auto seed)

    bool has_penalties() const {
        return (presence_penalty != 0.0f) ||
               (frequency_penalty != 0.0f) ||
               (repetition_penalty != 1.0f);
    }

    bool is_pure_greedy() const {
        return (temperature <= 0.0f) && !has_penalties();
    }

    bool validate(std::string * err_out = nullptr) const {
        if (!std::isfinite(temperature) || temperature < 0.0f) {
            if (err_out) *err_out = "--temp must be finite and >= 0";
            return false;
        }
        if (!std::isfinite(top_p)) {
            if (err_out) *err_out = "--top-p must be finite";
            return false;
        }
        if (!std::isfinite(presence_penalty)) {
            if (err_out) *err_out = "--presence-penalty must be finite";
            return false;
        }
        if (!std::isfinite(frequency_penalty)) {
            if (err_out) *err_out = "--frequency-penalty must be finite";
            return false;
        }
        if (!std::isfinite(repetition_penalty) || repetition_penalty <= 0.0f) {
            if (err_out) *err_out = "--repeat-penalty must be finite and > 0";
            return false;
        }
        return true;
    }
};

// ============================================================================
// 2. Deterministic SplitMix64 PRNG (Bit-Exact Match to QumaRng)
// ============================================================================
struct Xe2Rng {
    uint64_t state = 0;

    static uint64_t resolve_seed(uint64_t seed) {
        if (seed == 0) {
            seed = (uint64_t) std::chrono::high_resolution_clock::now().time_since_epoch().count()
                 ^ 0x9E3779B97F4A7C15ULL;
            if (seed == 0) seed = 0x9E3779B97F4A7C15ULL;
        }
        return seed;
    }

    explicit Xe2Rng(uint64_t seed = 42ULL) : state(resolve_seed(seed)) {}

    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    float next_f32() {
        return (float)(next_u64() >> 40) * (1.0f / 16777216.0f);
    }
};

// ============================================================================
// 3. Exact Penalty Formula & Sparse-Tracked Per-Request Token Counter
//    Order: rep_pen (>0 div, <0 mul) -> -presence_penalty -> -frequency_penalty * cnt
// ============================================================================
static inline float xe2_apply_token_penalty(float logit, int32_t cnt, const Xe2SamplingParams & p) {
    if (cnt <= 0) return logit;
    float v = logit;
    if (p.repetition_penalty != 1.0f && p.repetition_penalty > 0.0f) {
        if (v > 0.0f) {
            v /= p.repetition_penalty;
        } else {
            v *= p.repetition_penalty;
        }
    }
    if (p.presence_penalty != 0.0f) {
        v -= p.presence_penalty;
    }
    if (p.frequency_penalty != 0.0f) {
        v -= p.frequency_penalty * (float) cnt;
    }
    return v;
}

struct Xe2PenaltyState {
    std::vector<int32_t> counts;
    std::vector<int32_t> touched;
    int64_t              total_tokens = 0;

    void init(int32_t vocab_size) {
        if (vocab_size < 0) vocab_size = 0;
        if ((int32_t) counts.size() != vocab_size) {
            counts.assign((size_t) vocab_size, 0);
            touched.clear();
            total_tokens = 0;
        } else {
            reset();
        }
    }

    void reset() {
        for (int32_t tok : touched) {
            if (tok >= 0 && (size_t) tok < counts.size()) {
                counts[(size_t) tok] = 0;
            }
        }
        touched.clear();
        total_tokens = 0;
    }

    void add(int32_t tok) {
        if (tok < 0 || (size_t) tok >= counts.size()) return;
        int32_t & c = counts[(size_t) tok];
        if (c == 0) touched.push_back(tok);
        ++c;
        ++total_tokens;
    }

    void remove(int32_t tok) {
        if (tok < 0 || (size_t) tok >= counts.size()) return;
        int32_t & c = counts[(size_t) tok];
        if (c > 0) {
            --c;
            if (total_tokens > 0) --total_tokens;
        }
    }

    int32_t count(int32_t tok) const {
        if (tok < 0 || (size_t) tok >= counts.size()) return 0;
        return counts[(size_t) tok];
    }

    size_t unique_count() const {
        size_t n = 0;
        for (int32_t tok : touched) {
            if (tok >= 0 && (size_t) tok < counts.size() && counts[(size_t) tok] > 0) ++n;
        }
        return n;
    }

    // O(#distinct generated tokens) in-place penalty patching on a mutable logits row
    void apply_in_place(float * logits, int32_t vocab_size, const Xe2SamplingParams & p) const {
        if (!logits || vocab_size <= 0 || !p.has_penalties()) return;
        const int32_t lim = std::min<int32_t>(vocab_size, (int32_t) counts.size());
        for (int32_t tok : touched) {
            if (tok < 0 || tok >= lim) continue;
            const int32_t c = counts[(size_t) tok];
            if (c > 0) {
                logits[tok] = xe2_apply_token_penalty(logits[tok], c, p);
            }
        }
    }
};

// ============================================================================
// 4. Deterministic Host Logits Sampler (In-Place Fast Path & Const Reference)
//    - Tie-breaking: strictly smaller token ID wins (matches GPU xe2_argmax_vocab)
//    - temperature <= 0: argmax after penalties, does NOT consume rng!
//    - temperature > 0 : penalties -> (v - mx)/temp -> top_k -> softmax -> top_p -> rng
// ============================================================================
static inline int32_t xe2_sample_prepared_logits(
        const float                            * logits,
        int32_t                                  vocab_size,
        const Xe2SamplingParams                & p,
        Xe2Rng                                 & rng,
        std::vector<std::pair<float, int32_t>> & cands) {
    if (!logits || vocab_size <= 0) return 0;

    float   mx      = -std::numeric_limits<float>::infinity();
    int32_t best_id = 0;
    for (int32_t i = 0; i < vocab_size; ++i) {
        const float v = logits[i];
        if (v > mx) {
            mx      = v;
            best_id = i;
        }
    }
    if (p.temperature <= 0.0f || !std::isfinite(mx)) {
        return best_id;
    }

    const float inv_t = 1.0f / p.temperature;
    cands.clear();
    if (cands.capacity() < 512) cands.reserve(512);
    for (int32_t i = 0; i < vocab_size; ++i) {
        const float sc = (logits[i] - mx) * inv_t;
        if (sc >= -20.0f) {
            cands.push_back({ sc, i });
        }
    }
    if (cands.empty()) return best_id;

    auto cmp_cand = [](const std::pair<float, int32_t> & a, const std::pair<float, int32_t> & b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    };

    if (p.top_k > 0 && (int32_t) cands.size() > p.top_k) {
        std::nth_element(cands.begin(), cands.begin() + p.top_k, cands.end(), cmp_cand);
        cands.resize((size_t) p.top_k);
    }
    std::sort(cands.begin(), cands.end(), cmp_cand);

    double sum = 0.0;
    for (auto & c : cands) {
        c.first = std::exp(c.first);
        sum += (double) c.first;
    }
    if (sum <= 0.0) return best_id;

    size_t keep = cands.size();
    if (p.top_p > 0.0f && p.top_p < 1.0f) {
        double cum = 0.0;
        const double thresh = (double) p.top_p * sum;
        for (size_t i = 0; i < cands.size(); ++i) {
            cum += (double) cands[i].first;
            if (cum >= thresh) {
                keep = i + 1;
                break;
            }
        }
        sum = cum;
    }

    const double u = (double) rng.next_f32() * sum;
    double acc = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        acc += (double) cands[i].first;
        if (u <= acc) return cands[i].second;
    }
    return cands[keep - 1].second;
}

// Fast in-place variant: patches only pen->touched indices on caller's scratch logits buffer
static inline int32_t xe2_sample_logits_inplace(
        float                                  * logits,
        int32_t                                  vocab_size,
        const Xe2SamplingParams                & p,
        const Xe2PenaltyState                  * pen,
        Xe2Rng                                 & rng,
        std::vector<std::pair<float, int32_t>> & cands) {
    if (pen && p.has_penalties()) {
        pen->apply_in_place(logits, vocab_size, p);
    }
    return xe2_sample_prepared_logits(logits, vocab_size, p, rng, cands);
}

// Non-mutating reference variant (100% bit-exact with xe2_sample_logits_inplace)
static inline int32_t xe2_sample_logits(
        const float                            * logits,
        int32_t                                  vocab_size,
        const Xe2SamplingParams                & p,
        const Xe2PenaltyState                  * pen,
        Xe2Rng                                 & rng,
        std::vector<std::pair<float, int32_t>> & cands) {
    if (!logits || vocab_size <= 0) return 0;
    if (!pen || !p.has_penalties()) {
        return xe2_sample_prepared_logits(logits, vocab_size, p, rng, cands);
    }

    float   mx      = -std::numeric_limits<float>::infinity();
    int32_t best_id = 0;
    for (int32_t i = 0; i < vocab_size; ++i) {
        const float v = xe2_apply_token_penalty(logits[i], pen->count(i), p);
        if (v > mx) {
            mx      = v;
            best_id = i;
        }
    }
    if (p.temperature <= 0.0f || !std::isfinite(mx)) {
        return best_id;
    }

    const float inv_t = 1.0f / p.temperature;
    cands.clear();
    if (cands.capacity() < 512) cands.reserve(512);
    for (int32_t i = 0; i < vocab_size; ++i) {
        const float v  = xe2_apply_token_penalty(logits[i], pen->count(i), p);
        const float sc = (v - mx) * inv_t;
        if (sc >= -20.0f) {
            cands.push_back({ sc, i });
        }
    }
    if (cands.empty()) return best_id;

    auto cmp_cand = [](const std::pair<float, int32_t> & a, const std::pair<float, int32_t> & b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    };

    if (p.top_k > 0 && (int32_t) cands.size() > p.top_k) {
        std::nth_element(cands.begin(), cands.begin() + p.top_k, cands.end(), cmp_cand);
        cands.resize((size_t) p.top_k);
    }
    std::sort(cands.begin(), cands.end(), cmp_cand);

    double sum = 0.0;
    for (auto & c : cands) {
        c.first = std::exp(c.first);
        sum += (double) c.first;
    }
    if (sum <= 0.0) return best_id;

    size_t keep = cands.size();
    if (p.top_p > 0.0f && p.top_p < 1.0f) {
        double cum = 0.0;
        const double thresh = (double) p.top_p * sum;
        for (size_t i = 0; i < cands.size(); ++i) {
            cum += (double) cands[i].first;
            if (cum >= thresh) {
                keep = i + 1;
                break;
            }
        }
        sum = cum;
    }

    const double u = (double) rng.next_f32() * sum;
    double acc = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        acc += (double) cands[i].first;
        if (u <= acc) return cands[i].second;
    }
    return cands[keep - 1].second;
}

// ============================================================================
// 5. Exact Lossless Deterministic-Tree Speculative Sampling Walk
//    - Fetches logits ON DEMAND ONLY for visited nodes along the accepted path:
//        float * fetch_node_logits(int32_t node_idx)
//      (On Xe2 GPU: copies ONLY d_logits[node_idx] to pinned host buffer;
//       unvisited rejected branches incur ZERO D2H traffic!)
//    - Updates `pen_state` incrementally with every accepted draft token BEFORE
//      sampling the next child, and finally with `bonus_tok` if emitted.
//    - Guarantees path[0] == 0 < path[1] < ... < path[valid_acc - 1], hence
//      path[k] >= k (strictly hazard-free for in-place xe2_kv_compact!).
// ============================================================================
template<typename FetchLogitsFn>
static inline bool xe2_sample_accept_path(
        const Xe2DraftTree                     & tree,
        int32_t                                  vocab_size,
        FetchLogitsFn                         && fetch_node_logits,
        const Xe2SamplingParams                & p,
        Xe2PenaltyState                        & pen_state,
        Xe2Rng                                 & rng,
        std::vector<std::pair<float, int32_t>> & cands,
        int32_t                                  max_emit_tokens,
        int32_t                                  eos_id,
        int32_t                                  pad_id,
        Xe2AcceptResult                        & out) {
    out = Xe2AcceptResult{};
    if (tree.N < 1 || tree.N > XE2_MAX_BATCH_N || vocab_size <= 0) return false;

    const int32_t emit_cap = (max_emit_tokens >= 0) ? std::min<int32_t>(max_emit_tokens, 16) : 16;
    if (emit_cap <= 0) {
        out.path[0]         = 0;
        out.raw_acc         = 1;
        out.valid_acc       = 1;
        out.n_emitted       = 0;
        out.need_kv_compact = false;
        out.hit_eog         = false;
        out.bonus_tok       = tree.tokens[0];
        out.next_anchor_tok = tree.tokens[0];
        return true;
    }

    int32_t cur       = 0;
    int32_t valid_acc = 0;
    out.n_emitted     = 0;
    out.hit_eog       = false;

    for (;;) {
        out.path[valid_acc++] = cur;

        float * node_logits = fetch_node_logits(cur);
        if (!node_logits) return false;
        const int32_t sampled = xe2_sample_logits_inplace(node_logits, vocab_size, p, &pen_state, rng, cands);

        // Search direct children of `cur` (topological order guarantees v > cur)
        int32_t match = -1;
        for (int32_t v = cur + 1; v < tree.N; ++v) {
            if (tree.parent[v] == cur && tree.tokens[v] == sampled) {
                match = v;
                break;
            }
        }

        if (match < 0) {
            // Sampled token missed all draft children of `cur`: emit as bonus_tok and stop
            out.bonus_tok = sampled;
            if (out.n_emitted < emit_cap) {
                out.emitted_tokens[out.n_emitted++] = sampled;
                pen_state.add(sampled);
            }
            out.next_anchor_tok = sampled;
            break;
        }

        // Accepted draft child `match` (tree.tokens[match] == sampled)
        const int32_t dt = tree.tokens[match];
        out.emitted_tokens[out.n_emitted++] = dt;
        pen_state.add(dt);

        if (dt == eos_id || dt == pad_id) {
            out.path[valid_acc++] = match;
            out.bonus_tok         = dt;
            out.hit_eog           = true;
            out.next_anchor_tok   = dt;
            break;
        }

        if (out.n_emitted >= emit_cap) {
            out.path[valid_acc++] = match;
            out.bonus_tok         = dt;
            out.next_anchor_tok   = dt;
            break;
        }

        // Descend to accepted child `match`; pen_state already includes `dt`!
        cur = match;
    }

    out.raw_acc         = valid_acc;
    out.valid_acc       = valid_acc;
    out.need_kv_compact = false;
    for (int32_t k = 0; k < valid_acc; ++k) {
        if (out.path[k] != k) {
            out.need_kv_compact = true;
            break;
        }
    }
    return true;
}
