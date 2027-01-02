#pragma once
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-XeLP -- Zero-Dependency DFlash2 Host Speculation Controller
//   - Hard Gate #6 Compliant: ZERO MapViewOfFile! Pairwise selector uses direct Win32
//     ReadFile/OVERLAPPED + bounded 8.1 MiB direct-mapped RAM cache (16,384 rows)!
//   - Components:
//       1. Bounded ReadFile/OVERLAPPED low-rank pairwise selector (rank=256, Q8_0 / BF16 / Q4_0)
//       2. Calibrated tree_temp & depth-penalty candidate tree builder (N <= 8, A <= 7)
//          plus greedy chain builder
//       3. Heavy-Light DFS bytecode emitter & invariant verifier (dfs_ops[32],
//          mathematically guaranteeing <= 1 stack slot for N <= 6 and <= 2 slots for N = 7..8)
//       4. Exact greedy accept_path[16] extractor + need_kv_compact detector + direct
//          XeLpStepMeta writers for cl_draft[A], cl_verify[N], and immutable cl_commit
//       5. ema_acc-driven adaptive budget controller (N=8->6->5, A=7->5->3) + zero-hole N=1 bypass

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "quma_xelp_types.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

// ============================================================================
// 0. Deterministic SplitMix64 PRNG & Issue #14 Sampler / Lossless SpecInfer Verifier
// ============================================================================
struct XeLpRng {
    uint64_t state = 0x9E3779B97F4A7C15ULL;

    void seed(uint64_t s) {
        state = (s != 0ULL) ? s : 0x9E3779B97F4A7C15ULL;
    }

    inline uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    // Uniform float in [0.0f, 1.0f)
    inline float next_f32() {
        return (float)(next_u64() >> 40) * (1.0f / 16777216.0f);
    }
};

// ============================================================================
// 1. Heavy-Light DFS Bytecode Emitter, Invariant Checker & XeLpStepMeta Writers
// ============================================================================

static inline bool xelp_emit_hl_dfs_bytecode(XeLpDraftTree & tree) {
    if (tree.N < 1 || tree.N > XELP_MAX_BATCH_N) return false;
    if (tree.parent[0] != -1) return false;
    for (int u = 1; u < tree.N; ++u) {
        if (tree.parent[u] < 0 || tree.parent[u] >= u) return false;
    }
    tree.build_derived();
    if (tree.dfs_n_ops < tree.N || tree.dfs_n_ops > 32) return false;
    if (tree.N <= 6  && tree.max_stack_used > 1) return false;
    if (tree.N <= 14 && tree.max_stack_used > 2) return false;
    return true;
}

static inline bool xelp_validate_tree_invariants(const XeLpDraftTree & tree) {
    const int N = tree.N;
    if (N < 1 || N > XELP_MAX_BATCH_N) return false;
    if (tree.parent[0] != -1 || tree.depth[0] != 0 || tree.mask[0] != 1ULL) return false;

    for (int u = 1; u < N; ++u) {
        const int p = tree.parent[u];
        if (p < 0 || p >= u) return false;
        if (tree.depth[u] != tree.depth[p] + 1) return false;
        if (tree.mask[u] != (tree.mask[p] | (1ULL << u))) return false;
    }

    const int max_allowed_slots = (N <= 6) ? 1 : ((N <= 14) ? 2 : 10);
    if (tree.dfs_n_ops < N || tree.dfs_n_ops > 32) return false;
    if (tree.max_stack_used > max_allowed_slots) return false;

    int cur_state = -1;
    int stack_state[10];
    bool stack_live[10] = {};
    for (int i = 0; i < 10; ++i) stack_state[i] = -999;

    int visit_count[16] = {};
    int peak_slot_plus1 = 0;

    for (int pc = 0; pc < tree.dfs_n_ops; ++pc) {
        const int op = tree.dfs_ops[pc];
        if (op < 0) {
            if (op >= -10) {
                const int sl = -op - 1;
                if (sl < 0 || sl >= max_allowed_slots) return false;
                stack_state[sl] = cur_state;
                stack_live[sl]  = true;
                if (sl + 1 > peak_slot_plus1) peak_slot_plus1 = sl + 1;
            } else if (op >= -20) {
                const int sl = -op - 11;
                if (sl < 0 || sl >= max_allowed_slots || !stack_live[sl]) return false;
                cur_state = stack_state[sl];
            } else {
                return false;
            }
        } else {
            if (op >= N) return false;
            if (cur_state != tree.parent[op]) return false;
            ++visit_count[op];
            cur_state = op;
        }
    }

    for (int u = 0; u < N; ++u) {
        if (visit_count[u] != 1) return false;
    }
    if (peak_slot_plus1 != tree.max_stack_used) return false;
    return true;
}

struct XeLpAcceptResult {
    int32_t path[16]           = {};
    int32_t raw_acc            = 1;
    int32_t valid_acc          = 1;
    int32_t bonus_tok          = 0;
    int32_t emitted_tokens[16] = {};
    int32_t n_emitted          = 0;
    bool    need_kv_compact    = false;
    bool    hit_eog            = false;
    int32_t next_anchor_tok    = 0;
};

static inline bool xelp_extract_accept_path(
        const XeLpDraftTree & tree,
        const int32_t       * target_top1,
        int32_t               max_emit_tokens,
        int32_t               eos_id,
        int32_t               pad_id,
        XeLpAcceptResult    & out) {
    out = XeLpAcceptResult{};
    if (tree.N < 1 || tree.N > XELP_MAX_BATCH_N || !target_top1) return false;

    int32_t cur = 0;
    int32_t n_acc = 0;
    int32_t bonus_tok = target_top1[0];
    for (;;) {
        out.path[n_acc++] = cur;
        const int32_t pred = target_top1[cur];
        int32_t match = -1;
        for (int32_t v = cur + 1; v < tree.N; ++v) {
            if (tree.parent[v] == cur && tree.tokens[v] == pred) {
                match = v;
                break;
            }
        }
        if (match < 0) {
            bonus_tok = pred;
            break;
        }
        cur = match;
    }

    out.raw_acc   = n_acc;
    out.bonus_tok = bonus_tok;

    const int32_t emit_cap = (max_emit_tokens >= 0) ? std::min<int32_t>(max_emit_tokens, 16) : 16;
    int32_t valid_acc = 1;
    out.n_emitted = 0;
    out.hit_eog   = false;

    for (int32_t k = 1; k < n_acc; ++k) {
        if (out.n_emitted >= emit_cap) break;
        const int32_t dt = tree.tokens[out.path[k]];
        out.emitted_tokens[out.n_emitted++] = dt;
        ++valid_acc;
        if (dt == eos_id || dt == pad_id) {
            out.hit_eog         = true;
            out.next_anchor_tok = dt;
            break;
        }
    }
    if (!out.hit_eog) {
        if (out.n_emitted < emit_cap) {
            out.emitted_tokens[out.n_emitted++] = bonus_tok;
        }
        out.next_anchor_tok = bonus_tok;
    }

    out.valid_acc = valid_acc;
    out.need_kv_compact = false;
    for (int32_t k = 0; k < valid_acc; ++k) {
        if (out.path[k] != k) {
            out.need_kv_compact = true;
            break;
        }
    }
    return true;
}

static inline void xelp_write_draft_meta(
        XeLpStepMeta & meta,
        int32_t        df2_kv_ctx,
        int32_t        draft_vocab,
        int32_t        A,
        bool           causal = true,
        int32_t        block_size = 8) {
    meta.df2_kv_ctx       = df2_kv_ctx;
    meta.df2_draft_kv_ctx = df2_kv_ctx;
    meta.draft_vocab      = draft_vocab;
    meta.n_tokens         = causal ? (A + 1) : block_size;
}

static inline void xelp_write_verify_meta(
        XeLpStepMeta        & meta,
        const XeLpDraftTree & tree,
        int32_t               kv_len) {
    meta.kv_len    = kv_len;
    meta.n_tokens  = tree.N;
    meta.dfs_n_ops = tree.dfs_n_ops;
    for (int t = 0; t < tree.N; ++t) {
        meta.pos[t]         = kv_len + tree.depth[t];
        meta.tree_parent[t] = tree.parent[t];
        meta.tree_mask[t]   = tree.mask[t];
    }
    for (int t = tree.N; t < 16; ++t) {
        meta.pos[t]         = 0;
        meta.tree_parent[t] = -1;
        meta.tree_mask[t]   = 0ULL;
    }
    for (int i = 0; i < tree.dfs_n_ops; ++i) meta.dfs_ops[i] = tree.dfs_ops[i];
    for (int i = tree.dfs_n_ops; i < 32; ++i) meta.dfs_ops[i] = 0;
}

static inline void xelp_write_commit_meta(
        XeLpStepMeta           & meta,
        const XeLpAcceptResult & acc,
        int32_t                  pre_commit_kv_len,
        int32_t                  pre_commit_df2_kv_ctx) {
    meta.kv_len           = pre_commit_kv_len;
    meta.df2_kv_ctx       = pre_commit_df2_kv_ctx;
    meta.df2_draft_kv_ctx = pre_commit_df2_kv_ctx + acc.valid_acc;
    meta.accept_len       = acc.valid_acc;
    meta.need_kv_compact  = acc.need_kv_compact ? 1 : 0;
    for (int k = 0; k < acc.valid_acc && k < 16; ++k) {
        meta.accept_path[k] = acc.path[k];
    }
    for (int k = acc.valid_acc; k < 16; ++k) {
        meta.accept_path[k] = 0;
    }
}

// ============================================================================
// 2. Bounded ReadFile/OVERLAPPED Low-Rank Pairwise Selector (ZERO MapViewOfFile!)
//    - Direct-mapped 8.125 MiB software cache (16,384 slots x 520 B)
//    - Hard Gate #6 compliant: 0 GPU VRAM, 0 unbounded OS page-cache WS bloat!
// ============================================================================
class XeLpSelectorReader {
public:
    static constexpr int32_t RANK       = 256;
    static constexpr size_t  CACHE_SIZE = 16384; // 16384 * 520 B = 8.125 MiB <= 16 MiB total cache budget!
    static constexpr size_t  CACHE_MASK = CACHE_SIZE - 1;

    struct CacheSlot {
        uint64_t key = ~0ULL;
        uint8_t  raw[512]; // BF16=512 B, Q8_0=272 B, Q4_0=144 B
    };

    XeLpSelFmt sel_fmt       = XeLpSelFmt::Q8_0;
    int32_t    vocab_size    = 248320;
    uint64_t   sel_prev_off  = 0;
    uint64_t   sel_next_off  = 0;
    uint64_t   file_size_    = 0;

    XeLpSelectorReader() = default;
    XeLpSelectorReader(const XeLpSelectorReader &) = delete;
    XeLpSelectorReader & operator=(const XeLpSelectorReader &) = delete;
    ~XeLpSelectorReader() { close(); }

    bool ready() const {
        return (h_file_ != INVALID_HANDLE_VALUE || (mem_prev_ != nullptr && mem_next_ != nullptr))
               && vocab_size > 0;
    }

    static inline size_t row_bytes_for(XeLpSelFmt fmt) {
        if (fmt == XeLpSelFmt::BF16) return 512ULL;
        if (fmt == XeLpSelFmt::Q8_0) return 272ULL;
        return 144ULL;
    }

    // Bind directly to an on-disk DFlash2 file via Win32 ReadFile/OVERLAPPED (ZERO MapViewOfFile!)
    bool open_with_offsets(const char * utf8_path,
                           XeLpSelFmt   fmt,
                           uint64_t     prev_file_off,
                           uint64_t     next_file_off,
                           int32_t      target_vocab_size = 248320) {
        close();
        if (!utf8_path || !utf8_path[0] || target_vocab_size <= 0) return false;
        int wn = MultiByteToWideChar(CP_UTF8, 0, utf8_path, -1, nullptr, 0);
        if (wn <= 0) return false;
        std::wstring wpath((size_t)(wn - 1), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, utf8_path, -1, &wpath[0], wn);
        h_file_ = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                              OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (h_file_ == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER fsz{};
        if (!GetFileSizeEx(h_file_, &fsz) || fsz.QuadPart < 16) { close(); return false; }
        file_size_   = (uint64_t) fsz.QuadPart;
        sel_fmt      = fmt;
        vocab_size   = target_vocab_size;
        sel_prev_off = prev_file_off;
        sel_next_off = next_file_off;
        const uint64_t need = (uint64_t) vocab_size * row_bytes_for(fmt);
        if (sel_prev_off > file_size_ || need > file_size_ - sel_prev_off ||
            sel_next_off > file_size_ || need > file_size_ - sel_next_off) {
            close();
            return false;
        }
        cache_.assign(CACHE_SIZE, CacheSlot{});
        return true;
    }

    // Bind in-memory synthetic buffer (used ONLY by --synthetic-gate!)
    bool bind_memory(const uint8_t * prev_ptr, const uint8_t * next_ptr,
                     XeLpSelFmt fmt, int32_t target_vocab_size = 248320) {
        close();
        if (!prev_ptr || !next_ptr || target_vocab_size <= 0) return false;
        sel_fmt    = fmt;
        vocab_size = target_vocab_size;
        mem_prev_  = prev_ptr;
        mem_next_  = next_ptr;
        return true;
    }

    void close() {
        if (h_file_ != INVALID_HANDLE_VALUE) { CloseHandle(h_file_); h_file_ = INVALID_HANDLE_VALUE; }
        mem_prev_    = nullptr;
        mem_next_    = nullptr;
        sel_prev_off = 0;
        sel_next_off = 0;
        file_size_   = 0;
        cache_.clear();
        cache_.shrink_to_fit();
    }

    static inline size_t slot_of(uint64_t key) {
        return (size_t)((key * 11400714819323198485ULL) >> 50) & CACHE_MASK;
    }

    inline void dequant_row_256(bool is_next, int32_t tok_id, float * out_256) const {
        if (tok_id < 0 || tok_id >= vocab_size) {
            std::memset(out_256, 0, RANK * sizeof(float));
            return;
        }
        const size_t rb = row_bytes_for(sel_fmt);
        const uint8_t * raw_ptr = nullptr;
        uint8_t local_buf[512];

        if (mem_prev_ && mem_next_) {
            raw_ptr = (is_next ? mem_next_ : mem_prev_) + (size_t) tok_id * rb;
        } else if (h_file_ != INVALID_HANDLE_VALUE) {
            const uint64_t key = (is_next ? (1ULL << 32) : 0ULL) | (uint32_t) tok_id;
            CacheSlot & sl = cache_[slot_of(key)];
            if (sl.key != key) {
                const uint64_t off = (is_next ? sel_next_off : sel_prev_off) + (uint64_t) tok_id * rb;
                OVERLAPPED ov{};
                ov.Offset     = (DWORD)(off & 0xFFFFFFFFu);
                ov.OffsetHigh = (DWORD)(off >> 32);
                DWORD br = 0;
                if (ReadFile(h_file_, sl.raw, (DWORD) rb, &br, &ov) && br == (DWORD) rb) {
                    sl.key = key;
                } else {
                    std::memset(local_buf, 0, rb);
                    raw_ptr = local_buf;
                }
            }
            if (!raw_ptr) raw_ptr = sl.raw;
        } else {
            std::memset(out_256, 0, RANK * sizeof(float));
            return;
        }

        if (sel_fmt == XeLpSelFmt::BF16) {
            const uint16_t * row = (const uint16_t *) raw_ptr;
            for (int i = 0; i < 256; ++i) out_256[i] = xelp_bf16_to_f32(row[i]);
        } else if (sel_fmt == XeLpSelFmt::Q8_0) {
            for (int b = 0; b < 8; ++b) {
                const uint8_t * bp = raw_ptr + b * 34;
                const float     d  = xelp_fp16_to_f32((uint16_t) bp[0] | ((uint16_t) bp[1] << 8));
                const int8_t  * qs = (const int8_t *)(bp + 2);
                float * dst = out_256 + b * 32;
                for (int j = 0; j < 32; ++j) dst[j] = d * (float) qs[j];
            }
        } else {
            for (int b = 0; b < 8; ++b) {
                const uint8_t * bp = raw_ptr + b * 18;
                const float     d  = xelp_fp16_to_f32((uint16_t) bp[0] | ((uint16_t) bp[1] << 8));
                const uint8_t * qs = bp + 2;
                float * dst = out_256 + b * 32;
                for (int j = 0; j < 16; ++j) {
                    dst[j]      = d * (float)((int)(qs[j] & 0x0Fu) - 8);
                    dst[j + 16] = d * (float)((int)(qs[j] >> 4)   - 8);
                }
            }
        }
    }

    void score_lattice(int32_t         anchor_tok,
                       int32_t         A,
                       const int32_t * top_ids_in,
                       const float   * top_vals_in,
                       const float   * gate_in,
                       float           out_scores[7][16][16],
                       int32_t         out_ids[7 * 16],
                       float           logit_scale = 1.0f,
                       const int32_t * draft_id_map = nullptr,
                       size_t          draft_id_map_len = 0) const {
        if (A < 1) A = 1;
        if (A > XELP_MAX_DRAFT_A) A = XELP_MAX_DRAFT_A;

        const int32_t n_tot = A * 16;
        if (draft_id_map && draft_id_map_len > 0) {
            for (int32_t k = 0; k < n_tot; ++k) {
                const int32_t r = top_ids_in[k];
                out_ids[k] = (r >= 0 && (size_t) r < draft_id_map_len) ? draft_id_map[(size_t) r] : draft_id_map[0];
            }
        } else {
            for (int32_t k = 0; k < n_tot; ++k) {
                const int32_t id = top_ids_in[k];
                out_ids[k] = (id >= 0 && id < vocab_size) ? id : 0;
            }
        }

        const float lscale = (logit_scale != 0.0f && logit_scale != 1.0f) ? logit_scale : 1.0f;
        float succ_buf[16][RANK];
        float prev_buf[RANK];
        float cond_buf[RANK];

        for (int32_t p = 0; p < A; ++p) {
            const int32_t * cids = out_ids     + p * 16;
            const float   * uval = top_vals_in + p * 16;
            const float   * gvec = gate_in     + p * RANK;

            for (int j = 0; j < 16; ++j) {
                dequant_row_256(true, cids[j], succ_buf[j]);
            }
            const int n_pred = (p == 0) ? 1 : 16;
            for (int i = 0; i < n_pred; ++i) {
                const int32_t pid = (p == 0) ? anchor_tok : out_ids[(p - 1) * 16 + i];
                dequant_row_256(false, pid, prev_buf);
                for (int r = 0; r < RANK; ++r) cond_buf[r] = prev_buf[r] * gvec[r];
                for (int j = 0; j < 16; ++j) {
                    float dot = 0.0f;
                    const float * sv = succ_buf[j];
                    for (int r = 0; r < RANK; ++r) dot += sv[r] * cond_buf[r];
                    out_scores[p][i][j] = dot + uval[j] * lscale;
                }
            }
        }
    }

private:
    HANDLE                          h_file_   = INVALID_HANDLE_VALUE;
    const uint8_t                 * mem_prev_ = nullptr;
    const uint8_t                 * mem_next_ = nullptr;
    mutable std::vector<CacheSlot>  cache_;
};

// ============================================================================
// 3. Adaptive Speculation Budget & Calibrated DFlash2 Tree Controller
// ============================================================================
struct XeLpSpecConfig {
    bool    adapt_enabled   = true;
    bool    use_tree        = true;
    bool    causal          = true;
    float   tree_temp         = 1.0f;
    float   depth_pen         = -1.0f;
    float   logit_scale       = 1.0f;
    float   bypass_ema_thresh = 2.20f;
    bool    bypass_ema_manual = false; // true if user passed --bypass-ema; else PR #12 online ratio calibration
    int32_t max_verify_n      = 8;
    int32_t block_size      = 8;
    int32_t vocab_size      = 248320;
    int32_t draft_vocab_opt = 0;
    int32_t eos_id          = 248046;
    int32_t pad_id          = 248044;
    int32_t mask_token_id   = 248077;
};

struct XeLpDraftBudget {
    int32_t eff_n_nodes = 8;
    int32_t A           = 7;
    int32_t B_run       = 8;
};

class XeLpSpecController {
public:
    XeLpSpecConfig     cfg{};
    XeLpSelectorReader selector{};

    float   ema_acc          = 4.2f;
    float   bypass_ema       = 3.0f;
    float   adapt_acc        = 8.2f;
    float   adapt_try        = 10.0f;
    int32_t adapt_last_depth = 0;
    int32_t cur_draft_vocab  = 98304;
    int32_t kv_len           = 0;
    int32_t df2_kv_ctx       = 0;
    int32_t spec_rounds      = 0;
    int32_t bypass_rem       = 0;
    int32_t probe_rem        = 0;
    int32_t bypass_streak    = 0;
    int32_t bypass_steps_tot = 0;
    float   ema_b1_ms        = 0.0f;
    float   ema_spec_ms      = 0.0f;
    float   dyn_bypass_th    = 2.20f;

    void reset() {
        ema_acc          = 4.2f;
        bypass_ema       = 3.0f;
        adapt_acc        = 8.2f;
        adapt_try        = 10.0f;
        adapt_last_depth = 0;
        cur_draft_vocab  = initial_draft_vocab();
        kv_len           = 0;
        df2_kv_ctx       = 0;
        spec_rounds      = 0;
        bypass_rem       = 0;
        probe_rem        = 0;
        bypass_streak    = 0;
        bypass_steps_tot = 0;
        ema_b1_ms        = 0.0f;
        ema_spec_ms      = 0.0f;
        dyn_bypass_th    = cfg.bypass_ema_thresh;
    }

    float effective_bypass_thresh() const {
        return cfg.bypass_ema_manual ? cfg.bypass_ema_thresh : dyn_bypass_th;
    }

    void update_dyn_bypass_thresh() {
        if (!cfg.bypass_ema_manual && ema_b1_ms > 1.0f && ema_spec_ms > 1.0f) {
            const float raw = 1.04f * (ema_spec_ms / ema_b1_ms);
            dyn_bypass_th = std::clamp(raw, 1.85f, 3.60f);
        }
    }

    void record_b1_time_ms(float ms) {
        if (ms <= 0.5f || ms > 5000.0f) return;
        ema_b1_ms = (ema_b1_ms <= 0.0f) ? ms : (ema_b1_ms * 0.80f + ms * 0.20f);
        update_dyn_bypass_thresh();
    }

    void record_spec_round_time_ms(float ms) {
        if (ms <= 0.5f || ms > 10000.0f) return;
        ema_spec_ms = (ema_spec_ms <= 0.0f) ? ms : (ema_spec_ms * 0.80f + ms * 0.20f);
        update_dyn_bypass_thresh();
    }

    bool should_bypass_spec() const {
        return cfg.adapt_enabled && bypass_rem > 0;
    }

    void on_bypass_step() {
        if (bypass_rem > 0) {
            --bypass_rem;
            ++bypass_steps_tot;
            if (bypass_rem == 0) {
                probe_rem = 2;
            }
        }
    }

    int32_t initial_draft_vocab() const {
        if (cfg.draft_vocab_opt > 0) {
            return std::min<int32_t>(cfg.vocab_size, (cfg.draft_vocab_opt + 31) & ~31);
        }
        return std::min<int32_t>(cfg.vocab_size, 98304);
    }

    int32_t update_draft_vocab(int32_t tok) {
        if (cfg.draft_vocab_opt > 0) {
            cur_draft_vocab = std::min<int32_t>(cfg.vocab_size, (cfg.draft_vocab_opt + 31) & ~31);
            return cur_draft_vocab;
        }
        if (tok < 0 || tok >= 248000) return cur_draft_vocab;
        if (tok >= 163840) {
            cur_draft_vocab = cfg.vocab_size;
        } else if (tok >= 98304 && cur_draft_vocab < 163840) {
            cur_draft_vocab = std::min<int32_t>(cfg.vocab_size, 163840);
        }
        return cur_draft_vocab;
    }

    void init_after_prefill(const int32_t * prompt, size_t n_prompt, int32_t first_tok) {
        reset();
        kv_len     = (int32_t) n_prompt;
        df2_kv_ctx = (int32_t) n_prompt;
        for (size_t i = 0; i < n_prompt; ++i) update_draft_vocab(prompt[i]);
        update_draft_vocab(first_tok);
    }

    XeLpDraftBudget compute_budget(int32_t max_remaining_nodes = XELP_MAX_VERIFY_N) const {
        int32_t target_n = std::min<int32_t>(cfg.max_verify_n, max_remaining_nodes);
        if (target_n < 2) target_n = 2;
        if (target_n > XELP_MAX_VERIFY_N) target_n = XELP_MAX_VERIFY_N;

        int32_t eff_n = target_n;
        int32_t A     = std::min<int32_t>(cfg.block_size - 1, eff_n - 1);
        if (A < 1) A = 1;

        if (cfg.adapt_enabled && target_n >= 5) {
            if (!cfg.use_tree) {
                const float p_hat = adapt_acc / std::max(1.0f, adapt_try);
                int32_t best_d = A;
                float best_sc = -1.0f;
                const int32_t max_d = std::min<int32_t>(XELP_MAX_DRAFT_A, target_n - 1);
                for (int32_t d = 3; d <= max_d; ++d) {
                    float e = 1.0f, pk = 1.0f;
                    for (int32_t k = 1; k <= d; ++k) { pk *= p_hat; e += pk; }
                    const float sc = e / (1.0f + 0.14f * (float) d);
                    if (sc > best_sc) { best_sc = sc; best_d = d; }
                }
                A     = best_d;
                eff_n = A + 1;
            } else {
                if (ema_acc < 2.65f) {
                    A     = std::min<int32_t>(3, A);
                    eff_n = std::min<int32_t>(5, target_n);
                } else if (ema_acc < 3.70f) {
                    A     = std::min<int32_t>(5, A);
                    eff_n = std::min<int32_t>(6, target_n);
                }
            }
        }

        XeLpDraftBudget b{};
        b.eff_n_nodes = eff_n;
        b.A           = A;
        b.B_run       = cfg.causal ? (A + 1) : cfg.block_size;
        return b;
    }

    bool build_tree_from_scores(int32_t                 anchor_tok,
                                const XeLpDraftBudget & budget,
                                const int32_t         * top_ids,
                                const float             scores[7][16][16],
                                XeLpDraftTree         & out_tree,
                                float                   sample_temp = 0.0f,
                                XeLpRng               * rng = nullptr) {
        const int32_t A           = std::clamp<int32_t>(budget.A, 1, XELP_MAX_DRAFT_A);
        const int32_t eff_n_nodes = std::clamp<int32_t>(budget.eff_n_nodes, 2, XELP_MAX_VERIFY_N);

        out_tree = XeLpDraftTree{};
        out_tree.N         = 1;
        out_tree.tokens[0] = anchor_tok;
        out_tree.parent[0] = -1;

        // Issue #14: Lossless Stochastic Proposal Tree for temp > 0 (exact SpecInfer without-replacement sampling!)
        if (sample_temp > 0.0f && rng != nullptr) {
            const float inv_t = 1.0f / std::max(sample_temp, 0.05f);
            auto fill_node_q = [&](int u, int p, int pi) {
                const float * row = scores[p][pi];
                float mx = row[0];
                for (int j = 1; j < 16; ++j) if (row[j] > mx) mx = row[j];
                double sm = 0.0;
                float q[16];
                for (int j = 0; j < 16; ++j) {
                    q[j] = std::exp((row[j] - mx) * inv_t);
                    sm += (double) q[j];
                }
                const float inv_s = (sm > 1e-30) ? (float)(1.0 / sm) : (1.0f / 16.0f);
                out_tree.has_draft_q[u] = true;
                for (int j = 0; j < 16; ++j) {
                    out_tree.draft_q_ids[u][j]  = top_ids[p * 16 + j];
                    out_tree.draft_q_prob[u][j] = q[j] * inv_s;
                }
            };
            auto sample_q_masked = [&](int u, const bool used_mask[16]) -> int {
                double rem_sum = 0.0;
                for (int j = 0; j < 16; ++j) if (!used_mask[j]) rem_sum += (double) out_tree.draft_q_prob[u][j];
                if (rem_sum <= 1e-12) return -1;
                const double thr = (double) rng->next_f32() * rem_sum;
                double acc = 0.0;
                int last_valid = -1;
                for (int j = 0; j < 16; ++j) {
                    if (used_mask[j]) continue;
                    last_valid = j;
                    acc += (double) out_tree.draft_q_prob[u][j];
                    if (acc >= thr) return j;
                }
                return last_valid;
            };

            bool used[16][16] = {};
            int  node_dp[16]  = {};
            int  node_cj[16]  = {};
            int  cur_u        = 0;
            // Primary sampled chain along depth 0..A-1
            for (int32_t p = 0; p < A && out_tree.N < eff_n_nodes; ++p) {
                const int pi = (p == 0) ? 0 : node_cj[cur_u];
                if (!out_tree.has_draft_q[cur_u]) fill_node_q(cur_u, p, pi);
                const int j = sample_q_masked(cur_u, used[cur_u]);
                if (j < 0) break;
                used[cur_u][j] = true;
                const int nu = out_tree.N++;
                out_tree.tokens[nu] = out_tree.draft_q_ids[cur_u][j];
                out_tree.parent[nu] = cur_u;
                node_dp[nu] = p + 1;
                node_cj[nu] = j;
                cur_u = nu;
            }
            // If budget has extra slots (e.g. eff_n_nodes > A+1), add without-replacement sibling branches at shallow nodes
            for (int pass = 0; pass < 4 && out_tree.N < eff_n_nodes; ++pass) {
                for (int u = 0; u < out_tree.N && out_tree.N < eff_n_nodes; ++u) {
                    const int p = node_dp[u];
                    if (p >= A) continue;
                    if (!out_tree.has_draft_q[u]) fill_node_q(u, p, (p == 0) ? 0 : node_cj[u]);
                    const int j = sample_q_masked(u, used[u]);
                    if (j < 0) continue;
                    used[u][j] = true;
                    const int nu = out_tree.N++;
                    out_tree.tokens[nu] = out_tree.draft_q_ids[u][j];
                    out_tree.parent[nu] = u;
                    node_dp[nu] = p + 1;
                    node_cj[nu] = j;
                }
            }
            int mx_d = 1;
            for (int u = 1; u < out_tree.N; ++u) if (node_dp[u] > mx_d) mx_d = node_dp[u];
            adapt_last_depth = mx_d;
            return xelp_emit_hl_dfs_bytecode(out_tree);
        }

        if (!cfg.use_tree) {
            int prev_idx = 0;
            for (int32_t p = 0; p < A; ++p) {
                const float * row = scores[p][p == 0 ? 0 : prev_idx];
                int best_j = 0;
                for (int j = 1; j < 16; ++j) {
                    if (row[j] > row[best_j]) best_j = j;
                }
                prev_idx = best_j;
                const int u = out_tree.N++;
                out_tree.tokens[u] = top_ids[p * 16 + best_j];
                out_tree.parent[u] = u - 1;
            }
            adapt_last_depth = A;
        } else {
            const float inv_t     = 1.0f / (cfg.tree_temp > 0.05f ? cfg.tree_temp : 2.0f);
            const float depth_pen = (cfg.depth_pen >= 0.0f)
                                  ? cfg.depth_pen
                                  : ((ema_acc < 2.8f) ? 0.28f : 0.10f);

            float logp[7][16][16];
            for (int32_t p = 0; p < A; ++p) {
                const int n_pred = (p == 0) ? 1 : 16;
                for (int i = 0; i < n_pred; ++i) {
                    const float * row = scores[p][i];
                    float mx = row[0];
                    for (int j = 1; j < 16; ++j) if (row[j] > mx) mx = row[j];
                    float sm = 0.0f;
                    for (int j = 0; j < 16; ++j) sm += std::exp((row[j] - mx) * inv_t);
                    const float lse = mx * inv_t + std::log(sm);
                    const float pen = (p > 0) ? depth_pen : 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        logp[p][i][j] = (row[j] * inv_t - lse) - pen;
                    }
                }
            }

            float node_lp[16]  = {};
            int   node_cj[16]  = {};
            int   node_dp[16]  = {};
            bool  used[16][16] = {};

            while (out_tree.N < eff_n_nodes) {
                int   best_u  = -1;
                int   best_p  = 0;
                int   best_j  = 0;
                float best_lp = -1e30f;
                for (int u = 0; u < out_tree.N; ++u) {
                    const int p = node_dp[u];
                    if (p >= A) continue;
                    const int pi = (p == 0) ? 0 : node_cj[u];
                    for (int j = 0; j < 16; ++j) {
                        if (used[u][j]) continue;
                        const float jlp = node_lp[u] + logp[p][pi][j];
                        if (jlp > best_lp) {
                            best_lp = jlp;
                            best_u  = u;
                            best_p  = p;
                            best_j  = j;
                        }
                    }
                }
                if (best_u < 0) break;
                used[best_u][best_j] = true;
                const int nu = out_tree.N++;
                out_tree.tokens[nu] = top_ids[best_p * 16 + best_j];
                out_tree.parent[nu] = best_u;
                node_lp[nu] = best_lp;
                node_cj[nu] = best_j;
                node_dp[nu] = best_p + 1;
            }
            int mx_d = 1;
            for (int u = 1; u < out_tree.N; ++u) {
                if (node_dp[u] > mx_d) mx_d = node_dp[u];
            }
            adapt_last_depth = mx_d;
        }

        return xelp_emit_hl_dfs_bytecode(out_tree);
    }

    bool build_tree_from_draft_outputs(int32_t                 anchor_tok,
                                       const XeLpDraftBudget & budget,
                                       const int32_t         * h_top_ids,
                                       const float           * h_top_vals,
                                       const float           * h_gate,
                                       XeLpDraftTree         & out_tree,
                                       const int32_t         * draft_id_map = nullptr,
                                       size_t                  draft_id_map_len = 0,
                                       float                   sample_temp = 0.0f,
                                       XeLpRng               * rng = nullptr) {
        if (!selector.ready()) return false;
        float   scores[7][16][16];
        int32_t clean_ids[7 * 16];
        selector.score_lattice(anchor_tok, budget.A, h_top_ids, h_top_vals, h_gate,
                               scores, clean_ids, cfg.logit_scale, draft_id_map, draft_id_map_len);
        return build_tree_from_scores(anchor_tok, budget, clean_ids, scores, out_tree, sample_temp, rng);
    }

    void record_acceptance(int32_t n_accepted_draft) {
        const float acc_f = (float)(n_accepted_draft + 1);
        ++spec_rounds;
        ema_acc    = ema_acc * 0.80f + acc_f * 0.20f;
        bypass_ema = (spec_rounds == 1) ? acc_f : (bypass_ema * 0.70f + acc_f * 0.30f);
        if (probe_rem > 0) --probe_rem;
        if (cfg.adapt_enabled && probe_rem == 0) {
            const float eff_th    = effective_bypass_thresh();
            const bool early_bad  = (spec_rounds >= 2 && bypass_ema < 1.65f);
            const bool steady_bad = (spec_rounds >= 4 && bypass_ema < eff_th);
            if (early_bad || steady_bad) {
                ++bypass_streak;
                bypass_rem = std::min<int32_t>(48, 16 * bypass_streak); // Backoff 16 -> 32 -> 48 on persistent low-acc prose!
            } else if (bypass_ema >= eff_th + 0.25f) {
                bypass_streak = 0;
            }
        }
        if (adapt_last_depth <= 0) return;
        const int32_t acc_d = std::min<int32_t>(n_accepted_draft, adapt_last_depth);
        const int32_t try_d = acc_d + (acc_d < adapt_last_depth ? 1 : 0);
        adapt_acc = adapt_acc * 0.88f + (float) acc_d;
        adapt_try = adapt_try * 0.88f + (float) std::max<int32_t>(1, try_d);
        adapt_last_depth = 0;
    }

    void prepare_draft_meta(XeLpStepMeta & meta, const XeLpDraftBudget & budget) const {
        xelp_write_draft_meta(meta, df2_kv_ctx, cur_draft_vocab, budget.A, cfg.causal, cfg.block_size);
    }

    void prepare_verify_meta(XeLpStepMeta & meta, const XeLpDraftTree & tree) const {
        xelp_write_verify_meta(meta, tree, kv_len);
    }

    bool accept_and_prepare_commit(const XeLpDraftTree & tree,
                                   const int32_t       * target_top1,
                                   int32_t               max_emit_tokens,
                                   XeLpStepMeta        & meta,
                                   XeLpAcceptResult    & out_acc) const {
        if (!xelp_extract_accept_path(tree, target_top1, max_emit_tokens, cfg.eos_id, cfg.pad_id, out_acc)) {
            return false;
        }
        xelp_write_commit_meta(meta, out_acc, kv_len, df2_kv_ctx);
        return true;
    }

    void advance_after_commit(const XeLpAcceptResult & acc) {
        kv_len     += acc.valid_acc;
        df2_kv_ctx += acc.valid_acc;
        record_acceptance(acc.valid_acc - 1);
        update_draft_vocab(acc.next_anchor_tok);
    }
};

// ============================================================================
// 4. Issue #14: Zero-Overhead Greedy Default + Repeat Penalty + Lossless SpecInfer Sampler
// ============================================================================
struct XeLpSampler {
    float    temp           = 0.0f;
    float    top_p          = 1.0f;
    float    repeat_penalty = 1.0f;
    int32_t  repeat_last_n  = 64;
    uint64_t init_seed      = 42ULL;
    XeLpRng  rng{};

    std::vector<uint32_t>                  seen_stamp;
    uint32_t                               cur_stamp = 1u;
    std::vector<float>                     prob_buf;
    std::vector<std::pair<float, int32_t>> cand_buf;

    void configure(int32_t vocab, float t, float tp, float rp, int32_t rln, uint64_t sd) {
        temp           = (t > 0.0f) ? t : 0.0f;
        top_p          = std::clamp(tp, 0.01f, 1.0f);
        repeat_penalty = std::clamp(rp, 1.0f, 2.5f);
        repeat_last_n  = std::clamp(rln, 0, 4096);
        init_seed      = sd;
        rng.seed(sd);
        if (is_active() && vocab > 0) {
            if (seen_stamp.size() < (size_t) vocab) seen_stamp.assign((size_t) vocab, 0u);
            if (temp > 0.0f && prob_buf.size() < (size_t) vocab) prob_buf.assign((size_t) vocab, 0.0f);
        }
    }

    void reset_rng() { rng.seed(init_seed); }
    bool is_active() const { return temp > 0.0f || repeat_penalty != 1.0f; }
    bool is_stochastic() const { return temp > 0.0f; }

    void apply_repeat_penalty(float * logits, int32_t vocab, const int32_t * hist, size_t hist_len) {
        if (repeat_penalty == 1.0f || repeat_last_n <= 0 || !hist || hist_len == 0) return;
        if (seen_stamp.size() < (size_t) vocab) seen_stamp.assign((size_t) vocab, 0u);
        ++cur_stamp;
        if (cur_stamp == 0u) {
            std::fill(seen_stamp.begin(), seen_stamp.end(), 0u);
            cur_stamp = 1u;
        }
        const size_t n_win = std::min<size_t>(hist_len, (size_t) repeat_last_n);
        const size_t start = hist_len - n_win;
        const float  inv_rp = 1.0f / repeat_penalty;
        for (size_t i = start; i < hist_len; ++i) {
            const int32_t tid = hist[i];
            if (tid < 0 || tid >= vocab) continue;
            if (seen_stamp[(size_t) tid] == cur_stamp) continue;
            seen_stamp[(size_t) tid] = cur_stamp;
            const float v = logits[tid];
            logits[tid] = (v > 0.0f) ? (v * inv_rp) : (v * repeat_penalty);
        }
    }

    static inline int32_t argmax_host(const float * logits, int32_t vocab) {
        int32_t best_i = 0;
        float   best_v = logits[0];
        for (int32_t i = 1; i < vocab; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best_i = i; }
        }
        return best_i;
    }

    // Build exact normalized target probability distribution p[0..vocab-1] (with optional top-p nucleus)
    void build_target_dist(const float * logits, int32_t vocab) {
        if (prob_buf.size() < (size_t) vocab) prob_buf.assign((size_t) vocab, 0.0f);
        float mx = logits[0];
        for (int32_t i = 1; i < vocab; ++i) if (logits[i] > mx) mx = logits[i];
        const float inv_t = 1.0f / std::max(temp, 1e-4f);
        double sm = 0.0;
        for (int32_t i = 0; i < vocab; ++i) {
            const float d = (logits[i] - mx) * inv_t;
            const float e = (d > -80.0f) ? std::exp(d) : 0.0f;
            prob_buf[(size_t) i] = e;
            sm += (double) e;
        }
        const float inv_s = (sm > 1e-30) ? (float)(1.0 / sm) : 0.0f;
        for (int32_t i = 0; i < vocab; ++i) prob_buf[(size_t) i] *= inv_s;

        if (top_p < 0.9999f) {
            cand_buf.clear();
            for (int32_t i = 0; i < vocab; ++i) {
                const float p = prob_buf[(size_t) i];
                if (p > 1e-7f) cand_buf.emplace_back(p, i);
                prob_buf[(size_t) i] = 0.0f;
            }
            if (!cand_buf.empty()) {
                std::sort(cand_buf.begin(), cand_buf.end(),
                          [](const auto & a, const auto & b) {
                              return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                          });
                double cum = 0.0;
                size_t keep = 0;
                for (; keep < cand_buf.size(); ++keep) {
                    cum += (double) cand_buf[keep].first;
                    if (cum >= (double) top_p) { ++keep; break; }
                }
                if (keep == 0) keep = 1;
                const float renorm = (cum > 1e-30) ? (float)(1.0 / cum) : 1.0f;
                for (size_t k = 0; k < keep; ++k) {
                    prob_buf[(size_t) cand_buf[k].second] = cand_buf[k].first * renorm;
                }
            } else {
                prob_buf[(size_t) argmax_host(logits, vocab)] = 1.0f;
            }
        }
    }

    int32_t sample_from_prob_buf(int32_t vocab, double total_mass, const float * fallback_logits) {
        if (total_mass <= 1e-12) return argmax_host(fallback_logits, vocab);
        const double thr = (double) rng.next_f32() * total_mass;
        double acc = 0.0;
        int32_t last_nz = 0;
        for (int32_t i = 0; i < vocab; ++i) {
            const float p = prob_buf[(size_t) i];
            if (p > 0.0f) {
                last_nz = i;
                acc += (double) p;
                if (acc >= thr) return i;
            }
        }
        return last_nz;
    }

    int32_t sample_logits_inplace(float * logits, int32_t vocab, const int32_t * hist, size_t hist_len) {
        apply_repeat_penalty(logits, vocab, hist, hist_len);
        if (temp <= 0.0f) return argmax_host(logits, vocab);
        build_target_dist(logits, vocab);
        return sample_from_prob_buf(vocab, 1.0, logits);
    }

    // Exact Speculative Tree Acceptance for repeat_penalty (deterministic) & temp > 0 (Lossless SpecInfer!)
    bool extract_accept_path_sampled(
            const XeLpDraftTree & tree,
            float               * logits_n_v, // [N, vocab], modified in-place
            int32_t               vocab,
            const int32_t       * hist,
            size_t                hist_len,
            int32_t               max_emit_tokens,
            int32_t               eos_id,
            int32_t               pad_id,
            XeLpAcceptResult    & out) {
        out = XeLpAcceptResult{};
        if (tree.N < 1 || tree.N > XELP_MAX_BATCH_N || !logits_n_v || vocab <= 0) return false;

        std::vector<int32_t> path_hist;
        if (repeat_penalty != 1.0f && repeat_last_n > 0 && hist && hist_len > 0) {
            const size_t n_keep = std::min<size_t>(hist_len, (size_t) repeat_last_n);
            path_hist.assign(hist + (hist_len - n_keep), hist + hist_len);
        }

        int32_t cur = 0;
        int32_t n_acc = 0;
        int32_t bonus_tok = 0;

        for (;;) {
            out.path[n_acc++] = cur;
            float * row = logits_n_v + (size_t) cur * (size_t) vocab;
            apply_repeat_penalty(row, vocab, path_hist.data(), path_hist.size());

            if (temp <= 0.0f) {
                const int32_t pred = argmax_host(row, vocab);
                int32_t match = -1;
                for (int32_t v = cur + 1; v < tree.N; ++v) {
                    if (tree.parent[v] == cur && tree.tokens[v] == pred) { match = v; break; }
                }
                if (match < 0) { bonus_tok = pred; break; }
                if (repeat_penalty != 1.0f) path_hist.push_back(pred);
                cur = match;
            } else {
                build_target_dist(row, vocab);
                int32_t ch_nodes[16];
                int32_t n_ch = 0;
                for (int32_t v = cur + 1; v < tree.N; ++v) {
                    if (tree.parent[v] == cur && n_ch < 16) ch_nodes[n_ch++] = v;
                }
                int32_t accepted_v = -1;
                double  Z_cur      = 1.0;
                if (n_ch > 0 && tree.has_draft_q[cur]) {
                    float q_rem[16];
                    for (int k = 0; k < 16; ++k) q_rem[k] = tree.draft_q_prob[cur][k];
                    for (int ci = 0; ci < n_ch; ++ci) {
                        const int32_t v   = ch_nodes[ci];
                        const int32_t tok = tree.tokens[v];
                        int j = -1;
                        for (int k = 0; k < 16; ++k) {
                            if (tree.draft_q_ids[cur][k] == tok) { j = k; break; }
                        }
                        const double qv = (j >= 0) ? (double) q_rem[j] : 0.0;
                        const double pv = (tok >= 0 && tok < vocab) ? (double) prob_buf[(size_t) tok] : 0.0;
                        const double r  = (double) rng.next_f32();
                        if (qv > 0.0 && r * qv * Z_cur < pv) {
                            accepted_v = v;
                            break;
                        }
                        // Exact O(16) residual update: p_new_raw(x) = max(0, p_raw(x) - Z_cur * q_rem(x))
                        double removed = 0.0;
                        for (int k = 0; k < 16; ++k) {
                            if (q_rem[k] <= 0.0f) continue;
                            const int32_t tid = tree.draft_q_ids[cur][k];
                            if (tid < 0 || tid >= vocab) continue;
                            const float sub   = (float)(Z_cur * (double) q_rem[k]);
                            const float old_p = prob_buf[(size_t) tid];
                            const float new_p = (old_p > sub) ? (old_p - sub) : 0.0f;
                            removed += (double)(old_p - new_p);
                            prob_buf[(size_t) tid] = new_p;
                        }
                        Z_cur = std::max(0.0, Z_cur - removed);
                        if (j >= 0) q_rem[j] = 0.0f;
                        double qsum = 0.0;
                        for (int k = 0; k < 16; ++k) qsum += (double) q_rem[k];
                        if (qsum > 1e-12) {
                            const float inv_q = (float)(1.0 / qsum);
                            for (int k = 0; k < 16; ++k) q_rem[k] *= inv_q;
                        } else {
                            for (int k = 0; k < 16; ++k) q_rem[k] = 0.0f;
                        }
                    }
                }
                if (accepted_v >= 0) {
                    if (repeat_penalty != 1.0f) path_hist.push_back(tree.tokens[accepted_v]);
                    cur = accepted_v;
                } else {
                    bonus_tok = sample_from_prob_buf(vocab, Z_cur, row);
                    break;
                }
            }
        }

        out.raw_acc   = n_acc;
        out.bonus_tok = bonus_tok;
        const int32_t emit_cap = (max_emit_tokens >= 0) ? std::min<int32_t>(max_emit_tokens, 16) : 16;
        int32_t valid_acc = 1;
        out.n_emitted = 0;
        out.hit_eog   = false;
        for (int32_t k = 1; k < n_acc; ++k) {
            if (out.n_emitted >= emit_cap) break;
            const int32_t dt = tree.tokens[out.path[k]];
            out.emitted_tokens[out.n_emitted++] = dt;
            ++valid_acc;
            if (dt == eos_id || dt == pad_id) {
                out.hit_eog         = true;
                out.next_anchor_tok = dt;
                break;
            }
        }
        if (!out.hit_eog) {
            if (out.n_emitted < emit_cap) out.emitted_tokens[out.n_emitted++] = bonus_tok;
            out.next_anchor_tok = bonus_tok;
        }
        out.valid_acc = valid_acc;
        out.need_kv_compact = false;
        for (int32_t k = 0; k < valid_acc; ++k) {
            if (out.path[k] != k) { out.need_kv_compact = true; break; }
        }
        return true;
    }
};
