#pragma once
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-5800H — Deterministic Mock Backend for CI, Graph/ABI Audits & State-Machine Verification
//   - Strictly validates every GPU VA, kernarg size (<=128B, %8==0), Wave64 block size,
//     512B LDS quantum, allocation/free balance, and graph create/destroy balance.
//   - Simulates deterministic argmax_vocab / logits / DFlash2 Top-16 execution with configurable
//     target vs MTP / DFlash2 oracle functions so speculative accept/reject/rollback/EMA bypass
//     and bilingual draft remap can be live-tested!
#include "quma_backend.hpp"
#include "quma_kernel_abi.h"

#include <cstring>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace quma {

struct MockDispatchRec {
    std::string          symbol;
    uint32_t             gx, gy, gz;
    uint32_t             bx, by, bz;
    uint32_t             dyn_lds;
    std::vector<uint8_t> kernargs;
};

class QumaMockBackend final : public QumaBackend {
public:
    struct AllocBlock {
        uint64_t             va = 0;
        bool                 is_vram = true;
        std::vector<uint8_t> data;
    };

    // Optional oracle invoked on k_quma_argmax_vocab(is_mtp_step, seq_pos_or_step, N, V, out_top1[N], out_logits[N*V])
    using ArgmaxOracle = std::function<void(bool is_mtp, int32_t kv_pos, uint32_t N, uint32_t V,
                                            int32_t * out_top1, float * out_logits)>;
    ArgmaxOracle oracle;

    // Optional oracle invoked on k_quma_df2_topk16_merge(df2_kv_pos, A, V, out_ids[A*16], out_vals[A*16])
    using Df2Oracle = std::function<void(int32_t kv_pos, uint32_t A, uint32_t V,
                                         int32_t * out_ids, float * out_vals)>;
    Df2Oracle df2_oracle;

    // Telemetry counters
    uint64_t total_allocs       = 0;
    uint64_t total_frees        = 0;
    uint64_t total_graphs_made  = 0;
    uint64_t total_graphs_freed = 0;
    uint64_t total_dispatches   = 0;
    uint64_t total_graph_runs   = 0;
    uint64_t abi_violations     = 0;
    bool     record_dispatches  = true;

    std::vector<MockDispatchRec>                direct_log;
    std::unordered_map<uint64_t, std::vector<MockDispatchRec>> graph_logs;

    size_t live_allocs() const { return allocs_.size(); }
    size_t live_graphs() const { return graphs_.size(); }
    const int32_t * last_positions() const { return last_positions_; }
    const float *   last_embd0() const { return last_embd0_; }
    uint32_t        last_batch_n() const { return last_batch_n_; }

    std::string device_name() const override { return "Mock gfx90c Vega 8 (Wave64)"; }
    bool mem_info(MemInfo & out) const override {
        out.vram_total = 16ULL << 30;
        out.vram_free  = 15ULL << 30;
        out.gtt_total  = 8ULL << 30;
        out.gtt_free   = 7ULL << 30;
        return true;
    }

    DeviceBuffer alloc_vram(size_t bytes, bool /*host_visible*/) override {
        return alloc_impl(bytes, true);
    }
    DeviceBuffer alloc_gtt(size_t bytes, bool /*host_visible*/) override {
        return alloc_impl(bytes, false);
    }
    void free_buf(DeviceBuffer & buf) override {
        if (!buf.gpu_va) return;
        auto it = allocs_.find(buf.handle);
        if (it != allocs_.end()) {
            allocs_.erase(it);
            ++total_frees;
        }
        buf = {};
    }

    bool copy_h2d(uint64_t dst_va, const void * src, size_t bytes) override {
        if (bytes == 0) return true;
        uint8_t * p = resolve_va(dst_va, bytes);
        if (!p) { ++abi_violations; return false; }
        std::memcpy(p, src, bytes);
        return true;
    }
    bool copy_d2h(void * dst, uint64_t src_va, size_t bytes) override {
        if (bytes == 0) return true;
        uint8_t * p = resolve_va(src_va, bytes);
        if (!p) { ++abi_violations; return false; }
        std::memcpy(dst, p, bytes);
        return true;
    }
    bool copy_d2d(uint64_t dst_va, uint64_t src_va, size_t bytes) override {
        if (bytes == 0 || dst_va == src_va) return true;
        uint8_t * d = resolve_va(dst_va, bytes);
        uint8_t * s = resolve_va(src_va, bytes);
        if (!d || !s) { ++abi_violations; return false; }
        std::memmove(d, s, bytes);
        return true;
    }
    bool memset_async(uint64_t dst_va, uint8_t value, size_t bytes) override {
        if (bytes == 0) return true;
        uint8_t * p = resolve_va(dst_va, bytes);
        if (!p) { ++abi_violations; return false; }
        std::memset(p, value, bytes);
        return true;
    }

    bool load_module(const void *, size_t) override { return true; }
    KernelHandle get_kernel(const char * symbol_name) override {
        if (!symbol_name || !symbol_name[0]) return {};
        auto it = sym_to_id_.find(symbol_name);
        uint64_t id = 0;
        if (it == sym_to_id_.end()) {
            id = ++next_kid_;
            sym_to_id_[symbol_name] = id;
            id_to_sym_[id] = symbol_name;
        } else {
            id = it->second;
        }
        return { id, 128u, 0u, 32u, 32u, 10u };
    }

    bool dispatch(KernelHandle k,
                  uint32_t gx, uint32_t gy, uint32_t gz,
                  uint32_t bx, uint32_t by, uint32_t bz,
                  const void * kernargs, size_t arg_bytes,
                  uint32_t dynamic_lds = 0) override {
        MockDispatchRec rec{};
        if (!validate_and_pack(k, gx, gy, gz, bx, by, bz, kernargs, arg_bytes, dynamic_lds, rec)) {
            return false;
        }
        ++total_dispatches;
        if (record_dispatches) direct_log.push_back(rec);
        return execute_mock_op(rec);
    }

    GraphHandle graph_begin() override {
        const uint64_t gid = ++next_gid_;
        graphs_[gid] = {};
        ++total_graphs_made;
        return { gid };
    }
    bool graph_dispatch(GraphHandle g, KernelHandle k,
                        uint32_t gx, uint32_t gy, uint32_t gz,
                        uint32_t bx, uint32_t by, uint32_t bz,
                        const void * kernargs, size_t arg_bytes,
                        uint32_t dynamic_lds = 0) override {
        auto it = graphs_.find(g.id);
        if (it == graphs_.end()) { ++abi_violations; return false; }
        MockDispatchRec rec{};
        if (!validate_and_pack(k, gx, gy, gz, bx, by, bz, kernargs, arg_bytes, dynamic_lds, rec)) {
            return false;
        }
        it->second.push_back(std::move(rec));
        return true;
    }
    bool graph_end(GraphHandle g) override {
        auto it = graphs_.find(g.id);
        if (it == graphs_.end()) return false;
        graph_logs[g.id] = it->second;
        return true;
    }
    bool graph_submit_sync(GraphHandle g) override {
        auto it = graphs_.find(g.id);
        if (it == graphs_.end()) { ++abi_violations; return false; }
        ++total_graph_runs;
        last_step_is_mtp_ = false;
        for (const auto & rec : it->second) {
            ++total_dispatches;
            if (!execute_mock_op(rec)) return false;
        }
        return true;
    }
    void graph_destroy(GraphHandle g) override {
        auto it = graphs_.find(g.id);
        if (it != graphs_.end()) {
            graphs_.erase(it);
            ++total_graphs_freed;
        }
    }
    bool sync() override { return true; }

private:
    uint64_t next_vram_va_ = 0x100000000ULL;
    uint64_t next_gtt_va_  = 0x800000000ULL;
    uint64_t next_handle_  = 0;
    uint64_t next_kid_     = 0;
    uint64_t next_gid_     = 0;
    bool     last_step_is_mtp_ = false;
    int32_t  last_kv_pos_  = 0;
    uint32_t last_batch_n_ = 1;
    int32_t  last_positions_[64]{};
    float    last_embd0_[64]{};
    int32_t  last_df2_kv_pos_ = 0;
    uint32_t last_df2_v_      = 0;
    uint32_t last_df2_a_      = 0;

    std::unordered_map<uint64_t, AllocBlock>                  allocs_;
    std::unordered_map<std::string, uint64_t>                 sym_to_id_;
    std::unordered_map<uint64_t, std::string>                 id_to_sym_;
    std::unordered_map<uint64_t, std::vector<MockDispatchRec>> graphs_;

    DeviceBuffer alloc_impl(size_t bytes, bool is_vram) {
        const uint64_t h = ++next_handle_;
        const uint64_t aligned = (bytes + 4095ULL) & ~4095ULL;
        const uint64_t va = is_vram ? next_vram_va_ : next_gtt_va_;
        if (is_vram) next_vram_va_ += aligned + 4096ULL;
        else         next_gtt_va_  += aligned + 4096ULL;

        AllocBlock blk{};
        blk.va = va;
        blk.is_vram = is_vram;
        blk.data.assign(bytes, 0);
        void * hptr = is_vram ? nullptr : blk.data.data();
        allocs_.emplace(h, std::move(blk));
        ++total_allocs;
        return { va, hptr, bytes, h, is_vram };
    }

    uint8_t * resolve_va(uint64_t va, size_t nbytes) {
        for (auto & kv : allocs_) {
            auto & b = kv.second;
            if (va >= b.va && va - b.va <= b.data.size() && nbytes <= b.data.size() - (va - b.va)) {
                return b.data.data() + (va - b.va);
            }
        }
        return nullptr;
    }

    bool validate_and_pack(KernelHandle k,
                           uint32_t gx, uint32_t gy, uint32_t gz,
                           uint32_t bx, uint32_t by, uint32_t bz,
                           const void * kernargs, size_t arg_bytes,
                           uint32_t dynamic_lds,
                           MockDispatchRec & out) {
        auto it = id_to_sym_.find(k.id);
        if (it == id_to_sym_.end() || gx == 0 || gy == 0 || gz == 0 ||
            bx == 0 || by == 0 || bz == 0 || (bx % 64u) != 0u ||
            (dynamic_lds % 512u) != 0u || arg_bytes == 0 || arg_bytes > 128u ||
            (arg_bytes % 8u) != 0u || !kernargs) {
            ++abi_violations;
            return false;
        }
        out.symbol  = it->second;
        out.gx = gx; out.gy = gy; out.gz = gz;
        out.bx = bx; out.by = by; out.bz = bz;
        out.dyn_lds = dynamic_lds;
        out.kernargs.resize(arg_bytes);
        std::memcpy(out.kernargs.data(), kernargs, arg_bytes);
        return true;
    }

    bool execute_mock_op(const MockDispatchRec & rec) {
        if (rec.symbol == QUMA_K_HC_INIT) {
            last_step_is_mtp_ = false;
            if (rec.kernargs.size() == sizeof(QumaHcInitArgs)) {
                QumaHcInitArgs a{};
                std::memcpy(&a, rec.kernargs.data(), sizeof(a));
                const uint32_t n = (a.N >= 1u && a.N <= 64u) ? a.N : 1u;
                if (uint8_t * ep = resolve_va(a.embd_va, (size_t) n * 2048ULL * sizeof(float))) {
                    const float * fp = reinterpret_cast<const float *>(ep);
                    for (uint32_t i = 0; i < n; ++i) last_embd0_[i] = fp[(size_t) i * 2048u];
                }
            }
            return true;
        }
        if (rec.symbol == QUMA_K_MTP_PROLOGUE) {
            last_step_is_mtp_ = true;
            return true;
        }
        if (rec.symbol == QUMA_K_QSA_PREP_ROPE_KV && rec.kernargs.size() == sizeof(QumaQsaPrepArgs)) {
            QumaQsaPrepArgs a{};
            std::memcpy(&a, rec.kernargs.data(), sizeof(a));
            if (uint8_t * kp = resolve_va(a.kv_len_va, sizeof(int32_t))) {
                std::memcpy(&last_kv_pos_, kp, sizeof(int32_t));
            }
            last_batch_n_ = (a.N >= 1 && a.N <= 64) ? a.N : 1u;
            if (uint8_t * pp = resolve_va(a.pos_va, (size_t) last_batch_n_ * sizeof(int32_t))) {
                std::memcpy(last_positions_, pp, (size_t) last_batch_n_ * sizeof(int32_t));
            } else {
                for (uint32_t i = 0; i < last_batch_n_; ++i) last_positions_[i] = last_kv_pos_ + (int32_t) i;
            }
            return true;
        }
        if (rec.symbol == QUMA_K_ARGMAX_VOCAB && rec.kernargs.size() == sizeof(QumaArgmaxArgs)) {
            QumaArgmaxArgs a{};
            std::memcpy(&a, rec.kernargs.data(), sizeof(a));
            auto * out_id = (int32_t *) resolve_va(a.out_id_va, (size_t) a.N * sizeof(int32_t));
            auto * out_lg = (float *)   resolve_va(a.logits_va, (size_t) a.N * a.V * sizeof(float));
            if (!out_id || !out_lg) { ++abi_violations; return false; }
            std::memset(out_lg, 0, (size_t) a.N * a.V * sizeof(float));
            // For prefill last_token_only_logits (a.N == 1 && last_batch_n_ > 1), base pos is last token's pos!
            const int32_t base_pos = (a.N == 1u && last_batch_n_ > 1u)
                                         ? last_positions_[last_batch_n_ - 1u]
                                         : last_positions_[0];
            if (oracle) {
                oracle(last_step_is_mtp_, base_pos, a.N, a.V, out_id, out_lg);
            } else {
                for (uint32_t t = 0; t < a.N; ++t) {
                    const int32_t p = (a.N == 1u && last_batch_n_ > 1u)
                                          ? last_positions_[last_batch_n_ - 1u]
                                          : ((t < last_batch_n_) ? last_positions_[t] : (base_pos + (int32_t) t));
                    const int32_t tok = (int32_t)((uint32_t)(p + 7) % a.V);
                    out_id[t] = tok;
                    out_lg[(size_t) t * a.V + (size_t) tok] = 10.0f;
                }
            }
            return true;
        }
        if (rec.symbol == QUMA_K_DF2_QK_NORM_ROPE_KV && rec.kernargs.size() == sizeof(QumaDf2QkRopeKvArgs)) {
            QumaDf2QkRopeKvArgs a{};
            std::memcpy(&a, rec.kernargs.data(), sizeof(a));
            if (a.kv_imm >= 0) {
                last_df2_kv_pos_ = a.kv_imm;
            } else if (uint8_t * kp = resolve_va(a.kv_ctx_va, sizeof(int32_t))) {
                std::memcpy(&last_df2_kv_pos_, kp, sizeof(int32_t));
            }
            return true;
        }
        if (rec.symbol == QUMA_K_DF2_TOPK16_STAGE1 && rec.kernargs.size() == sizeof(QumaDf2TopK16S1Args)) {
            QumaDf2TopK16S1Args a{};
            std::memcpy(&a, rec.kernargs.data(), sizeof(a));
            last_df2_v_ = a.V;
            last_df2_a_ = a.A;
            return true;
        }
        if (rec.symbol == QUMA_K_DF2_TOPK16_MERGE && rec.kernargs.size() == sizeof(QumaDf2TopK16MergeArgs)) {
            QumaDf2TopK16MergeArgs a{};
            std::memcpy(&a, rec.kernargs.data(), sizeof(a));
            const uint32_t A = (last_df2_a_ >= 1u && last_df2_a_ <= 7u) ? last_df2_a_ : rec.gx;
            const uint32_t V = last_df2_v_ ? last_df2_v_ : 256u;
            auto * out_ids  = (int32_t *) resolve_va(a.out_ids_va,  (size_t) A * 16 * sizeof(int32_t));
            auto * out_vals = (float *)   resolve_va(a.out_vals_va, (size_t) A * 16 * sizeof(float));
            if (!out_ids || !out_vals) { ++abi_violations; return false; }
            if (df2_oracle) {
                df2_oracle(last_df2_kv_pos_, A, V, out_ids, out_vals);
            } else {
                for (uint32_t p = 0; p < A; ++p) {
                    for (uint32_t j = 0; j < 16u; ++j) {
                        out_ids[p * 16 + j]  = (int32_t)((p + j) % V);
                        out_vals[p * 16 + j] = 10.0f - (float) j;
                    }
                }
            }
            return true;
        }
        return true;
    }
};

} // namespace quma
