#pragma once
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-Xe2 -- Zero-Dependency DFlash2 Host Speculation Controller
//   - Ported cleanly from Quma (quma_dflash2_lib.cuh + quma_engine.cu + gfx90c/quma_engine.cpp)
//   - Pure-ASCII C++17, depends ONLY on quma_xe2_types.h + OS mmap APIs (zero GPU SDK deps)
//   - Components:
//       1. Zero-VRAM CPU mmap low-rank pairwise selector (rank=256, Q8_0 / BF16 / Q4_0),
//          supporting both standalone file mmap AND zero-copy binding to Xe2DFlash2Assets
//       2. Calibrated tree_temp & depth-penalty candidate tree builder (N <= 8, A <= 7)
//          plus greedy chain builder
//       3. Heavy-Light DFS bytecode emitter & invariant verifier (dfs_ops[32],
//          mathematically guaranteeing <= 1 stack slot for N <= 6 and <= 2 slots for N = 7..8)
//       4. Exact greedy accept_path[16] extractor + need_kv_compact detector + direct
//          Xe2StepMeta (#190) writers for cl_draft[A], cl_verify[N], and immutable cl_commit
//       5. ema_acc-driven adaptive budget controller (N=8->6->5, A=7->5->3) & draft vocab tiering

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "quma_xe2_types.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

// ============================================================================
// 1. Heavy-Light DFS Bytecode Emitter, Invariant Checker & Xe2StepMeta Writers
// ============================================================================

// Emit derived tree fields (depth[], mask[], Heavy-Light DFS dfs_ops[32], max_stack_used)
// and enforce Xe2 SLM stack bounds: N <= 6 -> max_stack_used <= 1; N <= 14 -> max_stack_used <= 2.
static inline bool xe2_emit_hl_dfs_bytecode(Xe2DraftTree & tree) {
    if (tree.N < 1 || tree.N > XE2_MAX_BATCH_N) return false;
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

// Execute a pure-CPU reference simulation of the exact Xe2 Heavy-Light DFS GDN state machine
// (xe2_gdn_recurrence_tree_s1 / s2) and verify ALL structural & stack invariants!
static inline bool xe2_validate_tree_invariants(const Xe2DraftTree & tree) {
    const int N = tree.N;
    if (N < 1 || N > XE2_MAX_BATCH_N) return false;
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

    // Simulate state ID: -1 = initial pre-root state; after processing node u, active state = u.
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
                const int sl = -op - 1; // PUSH(sl)
                if (sl < 0 || sl >= max_allowed_slots) return false;
                stack_state[sl] = cur_state;
                stack_live[sl]  = true;
                if (sl + 1 > peak_slot_plus1) peak_slot_plus1 = sl + 1;
            } else if (op >= -20) {
                const int sl = -op - 11; // POP(sl)
                if (sl < 0 || sl >= max_allowed_slots || !stack_live[sl]) return false;
                cur_state = stack_state[sl];
            } else {
                return false;
            }
        } else {
            if (op >= N) return false;
            // Every node u MUST be evaluated from the state of its exact parent[u]!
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

// Result of exact greedy acceptance walk over target top-1 predictions on a candidate tree
struct Xe2AcceptResult {
    int32_t path[16]           = {};    // Accepted node indices in tree [0..valid_acc-1], path[0] == 0
    int32_t raw_acc            = 1;     // Full greedy walk length before max_emit / EOG clamping
    int32_t valid_acc          = 1;     // Number of committed nodes (1..N) -> written to meta.accept_len
    int32_t bonus_tok          = 0;     // Target prediction after the last accepted node
    int32_t emitted_tokens[16] = {};    // Newly generated tokens to append (accepted drafts + optional bonus)
    int32_t n_emitted          = 0;     // Number of valid entries in emitted_tokens[]
    bool    need_kv_compact    = false; // true iff any k < valid_acc has path[k] != k
    bool    hit_eog            = false; // true iff an accepted draft token hit eos_id / pad_id
    int32_t next_anchor_tok    = 0;     // Next round's anchor token (= bonus_tok unless hit_eog)
};

// Exact greedy acceptance walk matching Quma (quma_engine.cu / gfx90c/quma_engine.cpp):
//   - Guarantees bit-exact 100% lossless greedy parity vs Batch=1 target decode
//   - Guarantees path[0] == 0 < path[1] < ... < path[valid_acc - 1], hence path[k] >= k
//     (strictly hazard-free for in-place xe2_kv_compact!)
static inline bool xe2_extract_accept_path(
        const Xe2DraftTree & tree,
        const int32_t      * target_top1,
        int32_t              max_emit_tokens,
        int32_t              eos_id,
        int32_t              pad_id,
        Xe2AcceptResult    & out) {
    out = Xe2AcceptResult{};
    if (tree.N < 1 || tree.N > XE2_MAX_BATCH_N || !target_top1) return false;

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
    int32_t valid_acc = 1; // Anchor node 0 was already emitted on the previous step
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

// Write Xe2StepMeta fields for cl_draft[A] (caller MUST hold fence-synced ownership!)
static inline void xe2_write_draft_meta(
        Xe2StepMeta & meta,
        int32_t       df2_kv_ctx,
        int32_t       draft_vocab,
        int32_t       A,
        bool          causal = true,
        int32_t       block_size = 8) {
    meta.df2_kv_ctx  = df2_kv_ctx;
    meta.draft_vocab = draft_vocab;
    meta.n_tokens    = causal ? (A + 1) : block_size;
}

// Write Xe2StepMeta fields for cl_verify[tree.N] (caller MUST hold fence-synced ownership!)
static inline void xe2_write_verify_meta(
        Xe2StepMeta        & meta,
        const Xe2DraftTree & tree,
        int32_t              kv_len) {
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

// Write Xe2StepMeta fields for immutable cl_commit (caller MUST hold fence-synced ownership!)
//   IMPORTANT: Pass PRE-commit kv_len and PRE-commit df2_kv_ctx! Advance host counters
//              (kv_len += acc.valid_acc, df2_kv_ctx += acc.valid_acc) AFTER submitting cl_commit.
static inline void xe2_write_commit_meta(
        Xe2StepMeta           & meta,
        const Xe2AcceptResult & acc,
        int32_t                 pre_commit_kv_len,
        int32_t                 pre_commit_df2_kv_ctx) {
    meta.kv_len          = pre_commit_kv_len;
    meta.df2_kv_ctx      = pre_commit_df2_kv_ctx;
    meta.accept_len      = acc.valid_acc;
    meta.need_kv_compact = acc.need_kv_compact ? 1 : 0;
    for (int k = 0; k < acc.valid_acc && k < 16; ++k) {
        meta.accept_path[k] = acc.path[k];
    }
    for (int k = acc.valid_acc; k < 16; ++k) {
        meta.accept_path[k] = 0;
    }
}

// ============================================================================
// 2. Zero-VRAM CPU mmap Low-Rank Pairwise Selector (rank=256, Q8_0/BF16/Q4_0)
// ============================================================================
class Xe2SelectorMmap {
public:
    static constexpr int32_t RANK = 256;

    Xe2SelFmt       sel_fmt        = Xe2SelFmt::Q8_0;
    int32_t         vocab_size     = 248320;
    const uint8_t * sel_prev_ptr   = nullptr;
    const uint8_t * sel_next_ptr   = nullptr;
    size_t          sel_prev_bytes = 0;
    size_t          sel_next_bytes = 0;

    Xe2SelectorMmap() = default;
    Xe2SelectorMmap(const Xe2SelectorMmap &) = delete;
    Xe2SelectorMmap & operator=(const Xe2SelectorMmap &) = delete;
    ~Xe2SelectorMmap() { close(); }

    bool ready() const {
        return sel_prev_ptr != nullptr && sel_next_ptr != nullptr && vocab_size > 0;
    }

    static inline size_t row_bytes_for(Xe2SelFmt fmt) {
        if (fmt == Xe2SelFmt::BF16) return 512ULL; // 256 * 2 B
        if (fmt == Xe2SelFmt::Q8_0) return 272ULL; // 8 * (2 B f16 + 32 B i8)
        return 144ULL;                             // 8 * (2 B f16 + 16 B u4x2)
    }

    // Zero-copy bind to already-mmapped pointers (e.g. from Xe2DFlash2Assets in quma_xe2_loader.h)
    bool bind_external(const uint8_t * prev_ptr,
                       const uint8_t * next_ptr,
                       Xe2SelFmt       fmt,
                       int32_t         target_vocab_size = 248320,
                       size_t          prev_bytes = 0,
                       size_t          next_bytes = 0) {
        close();
        if (!prev_ptr || !next_ptr || target_vocab_size <= 0) return false;
        const size_t min_bytes = (size_t) target_vocab_size * row_bytes_for(fmt);
        sel_fmt        = fmt;
        vocab_size     = target_vocab_size;
        sel_prev_ptr   = prev_ptr;
        sel_next_ptr   = next_ptr;
        sel_prev_bytes = (prev_bytes > 0) ? prev_bytes : min_bytes;
        sel_next_bytes = (next_bytes > 0) ? next_bytes : min_bytes;
        return true;
    }

    // Standalone read-only OS mmap directly from DFlash2 GGUF (Q8_0/Q4_0) or BF16 Safetensors
    bool open_from_file(const char * path,
                        int32_t      target_vocab_size = 248320,
                        std::string * err_out = nullptr) {
        close();
        if (!path || !path[0] || target_vocab_size <= 0) {
            if (err_out) *err_out = "Xe2SelectorMmap: invalid path or vocab_size";
            return false;
        }
        if (!map_file_readonly(path, err_out)) return false;

        vocab_size = target_vocab_size;
        if (file_size_ < 16) {
            if (err_out) *err_out = "Xe2SelectorMmap: file too small";
            close();
            return false;
        }

        const bool is_gguf = (std::memcmp(mmap_base_, "GGUF", 4) == 0);
        const bool ok = is_gguf ? bind_gguf_selector(err_out) : bind_safetensors_selector(err_out);
        if (!ok) {
            close();
            return false;
        }
        return true;
    }

    void close() {
        sel_prev_ptr   = nullptr;
        sel_next_ptr   = nullptr;
        sel_prev_bytes = 0;
        sel_next_bytes = 0;
#ifdef _WIN32
        if (mmap_base_) { UnmapViewOfFile(mmap_base_); mmap_base_ = nullptr; }
        if (h_map_)     { CloseHandle(h_map_); h_map_ = nullptr; }
        if (h_file_ != INVALID_HANDLE_VALUE) { CloseHandle(h_file_); h_file_ = INVALID_HANDLE_VALUE; }
#else
        if (mmap_base_) { munmap((void *) mmap_base_, file_size_); mmap_base_ = nullptr; }
        if (fd_ >= 0)   { ::close(fd_); fd_ = -1; }
#endif
        file_size_ = 0;
    }

    inline void dequant_row_256(bool is_next, int32_t tok_id, float * out_256) const {
        const uint8_t * base      = is_next ? sel_next_ptr   : sel_prev_ptr;
        const size_t    max_bytes = is_next ? sel_next_bytes : sel_prev_bytes;
        const size_t    rb        = row_bytes_for(sel_fmt);
        if (!base || tok_id < 0 || tok_id >= vocab_size || ((size_t) tok_id + 1ULL) * rb > max_bytes) {
            std::memset(out_256, 0, RANK * sizeof(float));
            return;
        }
        if (sel_fmt == Xe2SelFmt::BF16) {
            const uint16_t * row = (const uint16_t *)(base + (size_t) tok_id * 512ULL);
            for (int i = 0; i < 256; ++i) out_256[i] = xe2_bf16_to_f32(row[i]);
        } else if (sel_fmt == Xe2SelFmt::Q8_0) {
            const uint8_t * row_ptr = base + (size_t) tok_id * 272ULL;
            for (int b = 0; b < 8; ++b) {
                const uint8_t * bp = row_ptr + b * 34;
                const float     d  = xe2_fp16_to_f32((uint16_t) bp[0] | ((uint16_t) bp[1] << 8));
                const int8_t  * qs = (const int8_t *)(bp + 2);
                float * dst = out_256 + b * 32;
                for (int j = 0; j < 32; ++j) dst[j] = d * (float) qs[j];
            }
        } else {
            // Q4_0: 8 blocks x 18 B (2 B fp16 scale + 16 B nibbles; low nibble -> j=0..15, high -> j=16..31)
            const uint8_t * row_ptr = base + (size_t) tok_id * 144ULL;
            for (int b = 0; b < 8; ++b) {
                const uint8_t * bp = row_ptr + b * 18;
                const float     d  = xe2_fp16_to_f32((uint16_t) bp[0] | ((uint16_t) bp[1] << 8));
                const uint8_t * qs = bp + 2;
                float * dst = out_256 + b * 32;
                for (int j = 0; j < 16; ++j) {
                    dst[j]      = d * (float)((int)(qs[j] & 0x0Fu) - 8);
                    dst[j + 16] = d * (float)((int)(qs[j] >> 4)   - 8);
                }
            }
        }
    }

    // Score the 7x16x16 candidate lattice (exact match to Quma quma_dflash2_lib.cuh / quma_engine.cpp):
    //   scores[p][i][j] = dot(sel_next[cand(p,j)], sel_prev[pred(p,i)] * gate[p]) + logit_scale * top_vals[p,j]
    void score_lattice(int32_t         anchor_tok,
                       int32_t         A,
                       const int32_t * top_ids_in,       // [A, 16]
                       const float   * top_vals_in,      // [A, 16]
                       const float   * gate_in,          // [A, 256]
                       float           out_scores[7][16][16],
                       int32_t         out_ids[7 * 16],
                       float           logit_scale = 1.0f,
                       const int32_t * draft_id_map = nullptr,
                       size_t          draft_id_map_len = 0) const {
        if (A < 1) A = 1;
        if (A > XE2_MAX_DRAFT_A) A = XE2_MAX_DRAFT_A;

        // Remap bilingual draft vocab row indices (if active) and sanitize sentinel IDs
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
#ifdef _WIN32
    HANDLE h_file_ = INVALID_HANDLE_VALUE;
    HANDLE h_map_  = nullptr;
#else
    int    fd_     = -1;
#endif
    const uint8_t * mmap_base_ = nullptr;
    size_t          file_size_ = 0;

    bool map_file_readonly(const char * utf8_path, std::string * err_out) {
#ifdef _WIN32
        int wn = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8_path, -1, nullptr, 0);
        if (wn <= 0) {
            if (err_out) *err_out = "Xe2SelectorMmap: invalid UTF-8 path";
            return false;
        }
        std::wstring wpath((size_t)(wn - 1), L'\0');
        MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8_path, -1, &wpath[0], wn);
        h_file_ = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                              OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h_file_ == INVALID_HANDLE_VALUE) {
            if (err_out) *err_out = std::string("Xe2SelectorMmap: cannot open ") + utf8_path;
            return false;
        }
        LARGE_INTEGER fsz{};
        if (!GetFileSizeEx(h_file_, &fsz) || fsz.QuadPart < 16) {
            if (err_out) *err_out = "Xe2SelectorMmap: unreadable or empty file";
            return false;
        }
        file_size_ = (size_t) fsz.QuadPart;
        h_map_ = CreateFileMappingW(h_file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!h_map_) {
            if (err_out) *err_out = "Xe2SelectorMmap: CreateFileMappingW failed";
            return false;
        }
        mmap_base_ = (const uint8_t *) MapViewOfFile(h_map_, FILE_MAP_READ, 0, 0, 0);
        if (!mmap_base_) {
            if (err_out) *err_out = "Xe2SelectorMmap: MapViewOfFile failed";
            return false;
        }
        return true;
#else
        fd_ = ::open(utf8_path, O_RDONLY);
        if (fd_ < 0) {
            if (err_out) *err_out = std::string("Xe2SelectorMmap: cannot open ") + utf8_path;
            return false;
        }
        struct stat st{};
        if (fstat(fd_, &st) != 0 || st.st_size < 16) {
            if (err_out) *err_out = "Xe2SelectorMmap: unreadable or empty file";
            return false;
        }
        file_size_ = (size_t) st.st_size;
        void * p = mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (p == MAP_FAILED) {
            if (err_out) *err_out = "Xe2SelectorMmap: mmap failed";
            return false;
        }
        mmap_base_ = (const uint8_t *) p;
        return true;
#endif
    }

    bool bind_gguf_selector(std::string * err_out) {
        size_t pos = 4;
        auto rd = [&](void * dst, size_t n) -> bool {
            if (pos > file_size_ || n > file_size_ - pos) return false;
            std::memcpy(dst, mmap_base_ + pos, n);
            pos += n;
            return true;
        };
        uint32_t ver = 0; uint64_t nt = 0, nkv = 0;
        if (!rd(&ver, 4) || !rd(&nt, 8) || !rd(&nkv, 8) || nt > 100000 || nkv > 100000) {
            if (err_out) *err_out = "Xe2SelectorMmap: invalid GGUF header";
            return false;
        }
        auto rd_str = [&](std::string & out_s) -> bool {
            uint64_t l = 0;
            if (!rd(&l, 8) || l > 16ULL * 1024 * 1024 || l > file_size_ - pos) return false;
            out_s.assign((const char *)(mmap_base_ + pos), (size_t) l);
            pos += (size_t) l;
            return true;
        };
        static constexpr int SZ[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
        auto skip_val = [&](auto & self, uint32_t vt, int depth) -> bool {
            if (depth > 8) return false;
            if (vt == 8) {
                uint64_t l = 0;
                if (!rd(&l, 8) || l > file_size_ - pos) return false;
                pos += (size_t) l;
                return true;
            }
            if (vt == 9) {
                uint32_t et = 0; uint64_t n = 0;
                if (!rd(&et, 4) || !rd(&n, 8)) return false;
                if (et < 13 && SZ[et] > 0) {
                    const uint64_t rem = (uint64_t)(file_size_ - pos);
                    if (n > rem / (uint64_t) SZ[et]) return false;
                    pos += (size_t)(n * (uint64_t) SZ[et]);
                    return true;
                }
                if (n > (uint64_t)(file_size_ - pos)) return false;
                for (uint64_t i = 0; i < n; ++i) if (!self(self, et, depth + 1)) return false;
                return true;
            }
            if (vt < 13 && SZ[vt] > 0) {
                if ((size_t) SZ[vt] > file_size_ - pos) return false;
                pos += (size_t) SZ[vt];
                return true;
            }
            return false;
        };

        for (uint64_t i = 0; i < nkv; ++i) {
            std::string k;
            uint32_t vt = 0;
            if (!rd_str(k) || !rd(&vt, 4) || !skip_val(skip_val, vt, 0)) {
                if (err_out) *err_out = "Xe2SelectorMmap: truncated GGUF KV";
                return false;
            }
        }

        struct TInfo { uint32_t tt = 0; uint64_t off = 0; bool found = false; };
        TInfo ti_prev{}, ti_next{};
        for (uint64_t i = 0; i < nt; ++i) {
            std::string nm;
            uint32_t nd = 0;
            if (!rd_str(nm) || !rd(&nd, 4) || nd > 4) {
                if (err_out) *err_out = "Xe2SelectorMmap: invalid GGUF tensor desc";
                return false;
            }
            for (uint32_t d = 0; d < nd; ++d) {
                uint64_t dim = 0;
                if (!rd(&dim, 8)) return false;
            }
            uint32_t tt = 0; uint64_t off = 0;
            if (!rd(&tt, 4) || !rd(&off, 8)) return false;
            if (nm == "selector_predecessor.weight") ti_prev = { tt, off, true };
            else if (nm == "selector_successor.weight") ti_next = { tt, off, true };
        }
        const size_t data_start = (pos + 31ULL) & ~31ULL;
        if (!ti_prev.found || !ti_next.found || data_start > file_size_) {
            if (err_out) *err_out = "Xe2SelectorMmap: missing selector tensors in GGUF";
            return false;
        }
        if ((ti_prev.tt != 2u && ti_prev.tt != 8u) || ti_prev.tt != ti_next.tt) {
            if (err_out) *err_out = "Xe2SelectorMmap: unsupported selector GGUF type (expected Q4_0=2 or Q8_0=8)";
            return false;
        }
        sel_fmt = (ti_prev.tt == 8u) ? Xe2SelFmt::Q8_0 : Xe2SelFmt::Q4_0;
        const size_t need = (size_t) vocab_size * row_bytes_for(sel_fmt);
        if (ti_prev.off > file_size_ - data_start || need > file_size_ - data_start - ti_prev.off ||
            ti_next.off > file_size_ - data_start || need > file_size_ - data_start - ti_next.off) {
            if (err_out) *err_out = "Xe2SelectorMmap: truncated selector tensor in GGUF";
            return false;
        }
        sel_prev_ptr   = mmap_base_ + data_start + ti_prev.off;
        sel_next_ptr   = mmap_base_ + data_start + ti_next.off;
        sel_prev_bytes = file_size_ - data_start - ti_prev.off;
        sel_next_bytes = file_size_ - data_start - ti_next.off;
        return true;
    }

    bool bind_safetensors_selector(std::string * err_out) {
        uint64_t hlen = 0;
        std::memcpy(&hlen, mmap_base_, 8);
        if (hlen == 0 || hlen > 64ULL * 1024 * 1024 || 8ULL + hlen >= file_size_) {
            if (err_out) *err_out = "Xe2SelectorMmap: invalid safetensors header";
            return false;
        }
        const std::string jstr((const char *)(mmap_base_ + 8), (size_t) hlen);
        const size_t st_data = 8 + (size_t) hlen;

        auto find_bf16 = [&](const std::string & tname, const uint8_t *& out_ptr, size_t & out_bytes) -> bool {
            const std::string key = "\"" + tname + "\"";
            size_t sp = 0;
            while ((sp = jstr.find(key, sp)) != std::string::npos) {
                size_t p = sp + key.size();
                while (p < jstr.size() && (jstr[p] == ' ' || jstr[p] == '\t' || jstr[p] == '\r' || jstr[p] == '\n')) ++p;
                if (p >= jstr.size() || jstr[p] != ':') { sp += key.size(); continue; }
                ++p;
                while (p < jstr.size() && (jstr[p] == ' ' || jstr[p] == '\t' || jstr[p] == '\r' || jstr[p] == '\n')) ++p;
                if (p >= jstr.size() || jstr[p] != '{') { sp += key.size(); continue; }
                const size_t obj_end = jstr.find('}', p);
                if (obj_end == std::string::npos) break;

                const size_t dtp = jstr.find("\"dtype\"", p);
                const size_t dob = jstr.find("\"data_offsets\"", p);
                if (dtp == std::string::npos || dtp > obj_end || dob == std::string::npos || dob > obj_end) {
                    sp = obj_end + 1;
                    continue;
                }
                const size_t dc  = jstr.find(':', dtp + 7);
                const size_t dq1 = (dc != std::string::npos && dc < obj_end) ? jstr.find('"', dc + 1) : std::string::npos;
                const size_t dq2 = (dq1 != std::string::npos && dq1 < obj_end) ? jstr.find('"', dq1 + 1) : std::string::npos;
                if (dq1 == std::string::npos || dq2 == std::string::npos || dq2 > obj_end ||
                    jstr.compare(dq1 + 1, dq2 - dq1 - 1, "BF16") != 0) {
                    if (err_out) *err_out = "Xe2SelectorMmap: expected BF16 dtype for " + tname;
                    return false;
                }
                const size_t lb = jstr.find('[', dob);
                const size_t cm = (lb != std::string::npos && lb < obj_end) ? jstr.find(',', lb) : std::string::npos;
                const size_t rb = (cm != std::string::npos && cm < obj_end) ? jstr.find(']', cm) : std::string::npos;
                if (lb == std::string::npos || cm == std::string::npos || rb == std::string::npos || rb > obj_end) {
                    if (err_out) *err_out = "Xe2SelectorMmap: malformed data_offsets for " + tname;
                    return false;
                }
                const size_t o0 = (size_t) std::strtoull(jstr.c_str() + lb + 1, nullptr, 10);
                const size_t o1 = (size_t) std::strtoull(jstr.c_str() + cm + 1, nullptr, 10);
                const size_t need = (size_t) vocab_size * 512ULL;
                if (o0 > o1 || st_data + o1 > file_size_ || (o1 - o0) < need) {
                    if (err_out) *err_out = "Xe2SelectorMmap: out-of-bounds safetensors slice for " + tname;
                    return false;
                }
                out_ptr   = mmap_base_ + st_data + o0;
                out_bytes = o1 - o0;
                return true;
            }
            if (err_out) *err_out = "Xe2SelectorMmap: missing safetensors key " + tname;
            return false;
        };

        sel_fmt = Xe2SelFmt::BF16;
        if (!find_bf16("candidate_selector.predecessor_codebook", sel_prev_ptr, sel_prev_bytes)) return false;
        if (!find_bf16("candidate_selector.successor_codebook",   sel_next_ptr, sel_next_bytes)) return false;
        return true;
    }
};

// ============================================================================
// 3. Adaptive Speculation Budget & Calibrated DFlash2 Tree Controller
// ============================================================================
struct Xe2SpecConfig {
    bool    adapt_enabled   = true;
    bool    use_tree        = true;
    bool    causal          = true;
    float   tree_temp       = 1.0f;    // R2-Final empirically tuned default (#254: +5.6% Alg, +0.8% Code)
    float   depth_pen       = -1.0f;   // < 0 => auto (ema_acc < 2.8 ? 0.28 : 0.10)
    float   logit_scale     = 1.0f;
    int32_t max_verify_n    = 8;       // Target tree/chain verify nodes N (2..8)
    int32_t block_size      = 8;       // DFlash2 block size (8 -> max A = 7)
    int32_t vocab_size      = 248320;
    int32_t draft_vocab_opt = 0;       // 0 => auto adaptive 98304 -> 163840 -> 248320
    int32_t eos_id          = 248046;
    int32_t pad_id          = 248044;
    int32_t mask_token_id   = 248077;
};

struct Xe2DraftBudget {
    int32_t eff_n_nodes = 8; // Total verify tree/chain nodes N (2..8)
    int32_t A           = 7; // Active DFlash2 draft mask slots (1..7)
    int32_t B_run       = 8; // DFlash2 forward batch size (causal ? A+1 : block_size)
};

class Xe2SpecController {
public:
    Xe2SpecConfig   cfg{};
    Xe2SelectorMmap selector{};

    // Adaptive tracking state (exact Quma initial values + R2-Final low-acc N=1 bypass)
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
    int32_t bypass_steps_tot = 0;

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
        bypass_steps_tot = 0;
    }

    bool should_bypass_spec() const {
        return cfg.adapt_enabled && bypass_rem > 0;
    }

    void on_bypass_step() {
        if (bypass_rem > 0) {
            --bypass_rem;
            ++bypass_steps_tot;
            if (bypass_rem == 0) {
                probe_rem = 2; // Re-probe 2 spec rounds cleanly before deciding again
            }
        }
    }

    int32_t initial_draft_vocab() const {
        if (cfg.draft_vocab_opt > 0) {
            return std::min<int32_t>(cfg.vocab_size, (cfg.draft_vocab_opt + 31) & ~31);
        }
        return std::min<int32_t>(cfg.vocab_size, 98304);
    }

    // Zero-copy adaptive draft vocab tiering (Target ALWAYS verifies full 248,320!)
    int32_t update_draft_vocab(int32_t tok) {
        if (cfg.draft_vocab_opt > 0) {
            cur_draft_vocab = std::min<int32_t>(cfg.vocab_size, (cfg.draft_vocab_opt + 31) & ~31);
            return cur_draft_vocab;
        }
        if (tok < 0 || tok >= 248000) return cur_draft_vocab; // Special tokens do not force expansion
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

    // ema_acc-driven adaptive budget (Tree: N=8->6->5, A=7->5->3; Chain: expected-gain DP)
    Xe2DraftBudget compute_budget(int32_t max_remaining_nodes = XE2_MAX_VERIFY_N) const {
        int32_t target_n = std::min<int32_t>(cfg.max_verify_n, max_remaining_nodes);
        if (target_n < 2) target_n = 2;
        if (target_n > XE2_MAX_VERIFY_N) target_n = XE2_MAX_VERIFY_N;

        int32_t eff_n = target_n;
        int32_t A     = std::min<int32_t>(cfg.block_size - 1, eff_n - 1);
        if (A < 1) A = 1;

        if (cfg.adapt_enabled && target_n >= 5) {
            if (!cfg.use_tree) {
                const float p_hat = adapt_acc / std::max(1.0f, adapt_try);
                int32_t best_d = A;
                float best_sc = -1.0f;
                const int32_t max_d = std::min<int32_t>(XE2_MAX_DRAFT_A, target_n - 1);
                for (int32_t d = 3; d <= max_d; ++d) {
                    float e = 1.0f, pk = 1.0f;
                    for (int32_t k = 1; k <= d; ++k) { pk *= p_hat; e += pk; }
                    const float sc = e / (1.0f + 0.14f * (float) d);
                    if (sc > best_sc) { best_sc = sc; best_d = d; }
                }
                A     = best_d;
                eff_n = A + 1;
            } else {
                // Exact Quma / #183 adaptive tree tiering:
                //   ema_acc < 2.65 -> N=5, A=3 (<= 1 SLM stack slot)
                //   ema_acc < 3.70 -> N=6, A=5 (<= 1 SLM stack slot)
                //   else           -> N=8, A=7 (<= 2 SLM stack slots)
                if (ema_acc < 2.65f) {
                    A     = std::min<int32_t>(3, A);
                    eff_n = std::min<int32_t>(5, target_n);
                } else if (ema_acc < 3.70f) {
                    A     = std::min<int32_t>(5, A);
                    eff_n = std::min<int32_t>(6, target_n);
                }
            }
        }

        Xe2DraftBudget b{};
        b.eff_n_nodes = eff_n;
        b.A           = A;
        b.B_run       = cfg.causal ? (A + 1) : cfg.block_size;
        return b;
    }

    // Build candidate Chain or Calibrated Tree directly from precomputed lattice scores[p][i][j]
    bool build_tree_from_scores(int32_t              anchor_tok,
                                const Xe2DraftBudget & budget,
                                const int32_t      * top_ids, // [A, 16] sanitized vocab IDs
                                const float          scores[7][16][16],
                                Xe2DraftTree       & out_tree) {
        const int32_t A           = std::clamp<int32_t>(budget.A, 1, XE2_MAX_DRAFT_A);
        const int32_t eff_n_nodes = std::clamp<int32_t>(budget.eff_n_nodes, 2, XE2_MAX_VERIFY_N);

        out_tree = Xe2DraftTree{};
        out_tree.N         = 1;
        out_tree.tokens[0] = anchor_tok;
        out_tree.parent[0] = -1;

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

        return xe2_emit_hl_dfs_bytecode(out_tree);
    }

    // End-to-end host selector + tree builder from DFlash2 GPU outputs (top_ids, top_vals, gate)
    bool build_tree_from_draft_outputs(int32_t                anchor_tok,
                                       const Xe2DraftBudget & budget,
                                       const int32_t        * h_top_ids,       // [A, 16]
                                       const float          * h_top_vals,      // [A, 16]
                                       const float          * h_gate,          // [A, 256]
                                       Xe2DraftTree         & out_tree,
                                       const int32_t        * draft_id_map = nullptr,
                                       size_t                 draft_id_map_len = 0) {
        if (!selector.ready()) return false;
        float   scores[7][16][16];
        int32_t clean_ids[7 * 16];
        selector.score_lattice(anchor_tok, budget.A, h_top_ids, h_top_vals, h_gate,
                               scores, clean_ids, cfg.logit_scale, draft_id_map, draft_id_map_len);
        return build_tree_from_scores(anchor_tok, budget, clean_ids, scores, out_tree);
    }

    void record_acceptance(int32_t n_accepted_draft) {
        const float acc_f = (float)(n_accepted_draft + 1);
        ++spec_rounds;
        ema_acc    = ema_acc * 0.80f + acc_f * 0.20f;
        bypass_ema = (spec_rounds == 1) ? acc_f : (bypass_ema * 0.70f + acc_f * 0.30f);
        if (probe_rem > 0) --probe_rem;
        if (cfg.adapt_enabled && spec_rounds >= 4 && probe_rem == 0 && bypass_ema < 1.95f) {
            bypass_rem = 16;
        }
        if (adapt_last_depth <= 0) return;
        const int32_t acc_d = std::min<int32_t>(n_accepted_draft, adapt_last_depth);
        const int32_t try_d = acc_d + (acc_d < adapt_last_depth ? 1 : 0);
        adapt_acc = adapt_acc * 0.88f + (float) acc_d;
        adapt_try = adapt_try * 0.88f + (float) std::max<int32_t>(1, try_d);
        adapt_last_depth = 0;
    }

    // Convenience Xe2StepMeta lifecycle helpers (caller holds fence-synced meta ownership!)
    void prepare_draft_meta(Xe2StepMeta & meta, const Xe2DraftBudget & budget) const {
        xe2_write_draft_meta(meta, df2_kv_ctx, cur_draft_vocab, budget.A, cfg.causal, cfg.block_size);
    }

    void prepare_verify_meta(Xe2StepMeta & meta, const Xe2DraftTree & tree) const {
        xe2_write_verify_meta(meta, tree, kv_len);
    }

    bool accept_and_prepare_commit(const Xe2DraftTree & tree,
                                   const int32_t      * target_top1,
                                   int32_t              max_emit_tokens,
                                   Xe2StepMeta        & meta,
                                   Xe2AcceptResult    & out_acc) const {
        if (!xe2_extract_accept_path(tree, target_top1, max_emit_tokens, cfg.eos_id, cfg.pad_id, out_acc)) {
            return false;
        }
        xe2_write_commit_meta(meta, out_acc, kv_len, df2_kv_ctx);
        return true;
    }

    void advance_after_commit(const Xe2AcceptResult & acc) {
        kv_len     += acc.valid_acc;
        df2_kv_ctx += acc.valid_acc;
        record_acceptance(acc.valid_acc - 1);
        update_draft_vocab(acc.next_anchor_tok);
    }
};
