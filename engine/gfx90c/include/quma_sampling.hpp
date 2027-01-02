#pragma once
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-5800H — Deterministic Sampling, Token Penalties & SplitMix64 PRNG (4-Platform Bit-Exact Math)
//   - Penalties apply strictly to tokens generated in the current request (NEVER prompt tokens):
//       1. repetition_penalty (> 0 && != 1): logit > 0 ? logit / rep : logit * rep
//       2. presence_penalty   (!= 0):        logit -= presence_penalty
//       3. frequency_penalty  (!= 0):        logit -= frequency_penalty * count
//   - Pure greedy fast-path predicate (temperature <= 0 && !has_penalties()) preserves zero-overhead GPU argmax.
//   - Exact SplitMix64 PRNG + deterministic tie-breaking (smaller token ID wins) ensures 100% bit-exact parity
//     between pure Batch=1 sampling and deterministic-tree speculative sampling (DFlash2 / Fast-MTP / B=1 bypass).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace quma {

struct QumaSamplingParams {
    float    temperature        = 0.0f;  // <= 0.0f = greedy argmax (after penalties if enabled)
    float    top_p              = 1.0f;  // (0, 1) enables nucleus truncation; <= 0 or >= 1 disables
    int32_t  top_k              = 0;     // > 0 keeps top-K highest logits; <= 0 disables (full vocab)
    float    presence_penalty   = 0.0f;  // subtracted once for tokens generated >= 1 time
    float    frequency_penalty  = 0.0f;  // subtracted * count for tokens generated `count` times
    float    repetition_penalty = 1.0f;  // > 0 && != 1: > 0 divide, <= 0 multiply (applied first)
    uint64_t seed               = 42ULL; // SplitMix64 PRNG seed

    bool has_penalties() const {
        return presence_penalty != 0.0f ||
               frequency_penalty != 0.0f ||
               (repetition_penalty > 0.0f && repetition_penalty != 1.0f);
    }

    bool is_pure_greedy() const {
        return temperature <= 0.0f && !has_penalties();
    }
};

// Canonical Sebastiano Vigna SplitMix64 PRNG (deterministic for every 64-bit seed including 0)
struct QumaSplitMix64 {
    uint64_t state = 42ULL;

    explicit QumaSplitMix64(uint64_t seed = 42ULL) : state(seed) {}

    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    // 53-bit uniform double in [0.0, 1.0)
    double next_f64() {
        return (double)(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

// Apply request-level generation penalties to a single token logit in exact 4-platform order:
//   repetition_penalty (>0 divide, <=0 multiply) -> -presence_penalty -> -frequency_penalty * count
inline float apply_token_penalty(float logit, uint32_t count, const QumaSamplingParams & params) {
    if (count == 0u) return logit;
    if (params.repetition_penalty > 0.0f && params.repetition_penalty != 1.0f) {
        if (logit > 0.0f) logit /= params.repetition_penalty;
        else              logit *= params.repetition_penalty;
    }
    if (params.presence_penalty != 0.0f) {
        logit -= params.presence_penalty;
    }
    if (params.frequency_penalty != 0.0f) {
        logit -= params.frequency_penalty * (float) count;
    }
    return logit;
}

// O(|unique_generated|) generated-token count tracker (zero hashing, < 1 us per decode step)
struct QumaGenTracker {
    std::vector<uint32_t> counts;
    std::vector<int32_t>  unique_tokens;

    void init(uint32_t vocab_size) {
        counts.assign(vocab_size, 0u);
        unique_tokens.clear();
        unique_tokens.reserve(256);
    }

    void reset() {
        for (int32_t tok : unique_tokens) {
            if (tok >= 0 && (uint32_t) tok < counts.size()) {
                counts[(uint32_t) tok] = 0u;
            }
        }
        unique_tokens.clear();
    }

    void record(int32_t tok) {
        if (tok < 0 || (uint32_t) tok >= counts.size()) return;
        uint32_t & c = counts[(uint32_t) tok];
        if (c == 0u) unique_tokens.push_back(tok);
        ++c;
    }

    uint32_t count_of(int32_t tok) const {
        if (tok < 0 || (uint32_t) tok >= counts.size()) return 0u;
        return counts[(uint32_t) tok];
    }

    void apply_penalties(float * logits, const QumaSamplingParams & params) const {
        if (!logits || !params.has_penalties()) return;
        for (int32_t tok : unique_tokens) {
            const uint32_t u = (uint32_t) tok;
            const uint32_t c = counts[u];
            if (c > 0u) {
                logits[u] = apply_token_penalty(logits[u], c, params);
            }
        }
    }
};

// Sample a token ID from (already penalized) logits[0..V-1] using temperature / top_k / top_p & SplitMix64.
// Guarantees deterministic tie-breaking (smaller token ID wins) matching GPU k_quma_argmax_vocab.
inline int32_t sample_logits_vector(const float * logits,
                                    uint32_t V,
                                    const QumaSamplingParams & params,
                                    QumaSplitMix64 & rng) {
    if (!logits || V == 0u) return 0;

    if (params.temperature <= 0.0f) {
        int32_t best_id = 0;
        float   best_v  = -std::numeric_limits<float>::infinity();
        for (uint32_t i = 0; i < V; ++i) {
            const float v = logits[i];
            if (v > best_v) {
                best_v  = v;
                best_id = (int32_t) i;
            }
        }
        return best_id;
    }

    // Strict descending order: higher logit first; exact tie -> smaller token ID first
    auto better = [](const std::pair<float, int32_t> & a, const std::pair<float, int32_t> & b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    };

    std::vector<std::pair<float, int32_t>> cands;
    float   mx      = -std::numeric_limits<float>::infinity();
    int32_t best_id = 0;

    if (params.top_k > 0 && params.top_k <= 256) {
        // Exact single-pass Top-K min-heap (front() is worst of kept top-K under `better`)
        const size_t K = std::min<size_t>((size_t) params.top_k, (size_t) V);
        cands.reserve(K);
        for (uint32_t i = 0; i < V; ++i) {
            const float v = logits[i];
            if (std::isnan(v)) continue;
            if (v > mx) { mx = v; best_id = (int32_t) i; }
            const std::pair<float, int32_t> item{ v, (int32_t) i };
            if (cands.size() < K) {
                cands.push_back(item);
                if (cands.size() == K) std::make_heap(cands.begin(), cands.end(), better);
            } else if (better(item, cands.front())) {
                std::pop_heap(cands.begin(), cands.end(), better);
                cands.back() = item;
                std::push_heap(cands.begin(), cands.end(), better);
            }
        }
        if (cands.empty()) return best_id;
        std::sort(cands.begin(), cands.end(), better);
    } else {
        for (uint32_t i = 0; i < V; ++i) {
            const float v = logits[i];
            if (v > mx) { mx = v; best_id = (int32_t) i; }
        }
        if (!std::isfinite(mx)) return best_id;

        const double inv_t = 1.0 / (double) params.temperature;
        cands.reserve(std::min<size_t>((size_t) V, 512u));
        for (uint32_t i = 0; i < V; ++i) {
            const float v = logits[i];
            if (std::isnan(v)) continue;
            const double sc = ((double) v - (double) mx) * inv_t;
            if (sc >= -30.0) {
                cands.emplace_back(v, (int32_t) i);
            }
        }
        if (cands.empty()) return best_id;
        if (params.top_k > 0 && (size_t) params.top_k < cands.size()) {
            std::nth_element(cands.begin(), cands.begin() + params.top_k, cands.end(), better);
            cands.resize((size_t) params.top_k);
        }
        std::sort(cands.begin(), cands.end(), better);
    }

    const double inv_t = 1.0 / (double) params.temperature;
    const double mx_d  = (double) cands[0].first;
    if (!std::isfinite(mx_d)) return best_id;

    std::vector<double> probs(cands.size());
    double sum = 0.0;
    for (size_t i = 0; i < cands.size(); ++i) {
        const double p = std::exp(((double) cands[i].first - mx_d) * inv_t);
        probs[i] = p;
        sum += p;
    }
    if (!(sum > 0.0)) return best_id;

    size_t keep = cands.size();
    if (params.top_p > 0.0f && params.top_p < 1.0f) {
        double cum = 0.0;
        const double thresh = (double) params.top_p * sum;
        for (size_t i = 0; i < cands.size(); ++i) {
            cum += probs[i];
            if (cum >= thresh) {
                keep = i + 1;
                break;
            }
        }
        if (keep < 1) keep = 1;
        sum = cum;
    }

    const double u = rng.next_f64() * sum;
    double acc = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        acc += probs[i];
        if (u < acc) return cands[i].second;
    }
    return cands[keep - 1].second;
}

} // namespace quma
