#pragma once
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-5800H — Streaming Dual-Heap .quma Model Loader (UMA <= 15.0 GiB + GTT Overflow, Zero Straddling)
//   - Backend-agnostic: streams weights via QumaBackend (KFD primary / VK fallback) in 8 MiB chunks
//     so host VmHWM stays minimal (< 10 MiB staging, host-RSS-safe & <= 10.0 GiB Medium compliant!).
//   - Resolves EVERY tensor to a flat 64-bit GPU VA; enforces zero UMA/GTT straddling at load time.
//   - Reads CPU-only tok_embd F16 (0.947 GiB) via Zero-RSS lazy pread + 4 MiB direct-mapped row cache
//     (1024 x 4 KiB rows, EINTR-safe, 0 GPU VRAM, saves ~966 MiB host RSS vs mmap!).
#include "quma_backend.hpp"
#include "quma_format.h"
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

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
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace quma {

struct QumaW4Ref {
    uint64_t qs_va = 0;
    uint64_t sc_va = 0;
    uint32_t dtype = QUMA_W4A16_G32_SOA;
};

struct QumaMoeRef {
    uint64_t base_va      = 0;
    uint32_t qs_bytes     = 0; // Per-expert offset to scales
    uint32_t stride_bytes = 0; // Per-expert total stride
    uint32_t dtype        = 0; // QUMA_W4A16_G64_SOA / BASE5 / 4A_BITMASK / 4A_EXACT / VQ4D_S8 / VQ4D_S10
    uint32_t flags        = 0; // QUMA_FLAG_FWHT_256 etc.
};

struct QumaLayerRefs {
    bool is_full_attn = false;
    bool has_ple      = false;

    uint64_t  hc_attn_norm   = 0;
    QumaW4Ref hc_attn_down{}, hc_attn_up{};
    uint64_t  hc_attn_inject = 0;

    uint64_t  hc_ffn_norm    = 0;
    QumaW4Ref hc_ffn_down{}, hc_ffn_up{};
    uint64_t  hc_ffn_inject  = 0;

    // 30 GDN layers
    QumaW4Ref gdn_qkvz{}, gdn_out{};
    uint64_t  gdn_ba      = 0;
    uint64_t  gdn_conv1d  = 0;
    uint64_t  gdn_a       = 0;
    uint64_t  gdn_dt_bias = 0;
    uint64_t  gdn_norm    = 0;

    // 10 QSA layers (+ blk.40 MTP)
    QumaW4Ref attn_qkv{}, attn_o{}, idx_qk{};
    uint64_t  attn_q_norm = 0;
    uint64_t  attn_k_norm = 0;
    uint64_t  idx_q_norm  = 0;
    uint64_t  idx_k_norm  = 0;

    // Layer 1 PLE projections
    QumaW4Ref ple_key{}, ple_value{};
    uint64_t  ple_norm_key   = 0;
    uint64_t  ple_norm_query = 0;
    uint64_t  ple_norm_conv  = 0;
    uint64_t  ple_conv1d     = 0;

    // MoE + Shared Expert
    uint64_t   router     = 0;
    QumaW4Ref  shexp_gu{}, shexp_dn{};
    uint64_t   shexp_gate = 0;
    QumaMoeRef moe_gu{}, moe_dn{};
};

struct QumaMtpRefs {
    bool          present = false;
    uint64_t      enorm   = 0;
    uint64_t      hnorm   = 0;
    QumaW4Ref     eh_proj{};
    uint64_t      hc_head_norm = 0;
    QumaW4Ref     hc_head_down{}, hc_head_up{};
    QumaLayerRefs layer{}; // Full-attention QSA + MoE + ShExp (blk.40)
};

struct QumaArenaSlab {
    uint64_t     arena_off = 0; // Byte offset in [0, hdr.gpu_arena_bytes)
    uint64_t     nbytes    = 0;
    DeviceBuffer buf{};
};

class QumaModel {
public:
    QumaHeader                 hdr{};
    DeviceBuffer               uma_buf{};
    DeviceBuffer               gtt_buf{};
    std::vector<QumaArenaSlab> uma_slabs;
    std::vector<QumaArenaSlab> gtt_slabs;

    uint64_t total_uma_bytes() const {
        if (uma_buf.gpu_va) return uma_buf.size;
        uint64_t sum = 0;
        for (const auto & s : uma_slabs) if (s.buf.is_vram) sum += s.buf.size;
        return sum;
    }
    uint64_t total_gtt_bytes() const {
        uint64_t sum = gtt_buf.gpu_va ? gtt_buf.size : 0;
        for (const auto & s : uma_slabs) if (!s.buf.is_vram) sum += s.buf.size;
        for (const auto & s : gtt_slabs) sum += s.buf.size;
        return sum;
    }

    // Global GPU tensors
    uint64_t      head_hc_norm = 0;
    QumaW4Ref     head_hc_down{}, head_hc_up{};
    QumaW4Ref     lm_head{};
    QumaLayerRefs layers[40]{};
    QumaMtpRefs   mtp{};

    bool     has_tok_embd() const { return embd_ready_; }
    uint64_t tok_embd_cache_hits() const { return embd_hits_; }
    uint64_t tok_embd_cache_misses() const { return embd_misses_; }

private:
    static constexpr size_t EMBD_CACHE_SLOTS = 1024; // 1024 * 4096 B = 4.0 MiB bounded cache
    static constexpr size_t EMBD_ROW_ELEMS   = 2048;
    static constexpr size_t EMBD_ROW_BYTES   = EMBD_ROW_ELEMS * sizeof(uint16_t);

    QumaBackend * backend_           = nullptr;
    bool          embd_ready_        = false;
    uint64_t      tok_embd_file_off_ = 0;
    mutable uint64_t             embd_hits_   = 0;
    mutable uint64_t             embd_misses_ = 0;
    mutable std::vector<int32_t>  embd_cache_tag_;
    mutable std::vector<uint16_t> embd_cache_rows_;
#ifdef _WIN32
    HANDLE embd_fh_ = INVALID_HANDLE_VALUE;
#else
    int    embd_fd_ = -1;
#endif

    static bool seek_abs(FILE * fp, uint64_t off) {
#ifdef _WIN32
        return _fseeki64(fp, (int64_t) off, SEEK_SET) == 0;
#else
        return fseeko(fp, (off_t) off, SEEK_SET) == 0;
#endif
    }

    static inline float fp16_to_f32(uint16_t h) {
        uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
        uint32_t e = (h >> 10) & 0x1Fu;
        uint32_t m = h & 0x3FFu;
        uint32_t out;
        if (e == 0) {
            if (m == 0) out = s;
            else {
                e = 1;
                while ((m & 0x400u) == 0) { m <<= 1; --e; }
                m &= 0x3FFu;
                out = s | ((e + 112u) << 23) | (m << 13);
            }
        } else if (e == 31) {
            out = s | 0x7F800000u | (m << 13);
        } else {
            out = s | ((e + 112u) << 23) | (m << 13);
        }
        float f;
        std::memcpy(&f, &out, 4);
        return f;
    }

    bool open_lazy_tok_embd(const char * path, uint64_t file_off) {
        tok_embd_file_off_ = file_off;
#ifdef _WIN32
        embd_fh_ = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr,
                               OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (embd_fh_ == INVALID_HANDLE_VALUE) return false;
#else
        embd_fd_ = ::open(path, O_RDONLY | O_CLOEXEC);
        if (embd_fd_ < 0) return false;
#endif
        embd_cache_tag_.assign(EMBD_CACHE_SLOTS, -1);
        embd_cache_rows_.assign(EMBD_CACHE_SLOTS * EMBD_ROW_ELEMS, 0);
        embd_hits_ = 0;
        embd_misses_ = 0;
        embd_ready_ = true;
        return true;
    }

    bool pread_exact(void * dst, size_t nbytes, uint64_t file_off) const {
        uint8_t * p = reinterpret_cast<uint8_t *>(dst);
        size_t done = 0;
#ifdef _WIN32
        while (done < nbytes) {
            OVERLAPPED ov{};
            const uint64_t off = file_off + done;
            ov.Offset     = (DWORD)(off & 0xFFFFFFFFULL);
            ov.OffsetHigh = (DWORD)(off >> 32);
            DWORD rd = 0;
            const DWORD want = (DWORD) std::min<size_t>(nbytes - done, 0x40000000u);
            if (!ReadFile(embd_fh_, p + done, want, &rd, &ov) || rd == 0) return false;
            done += rd;
        }
        return true;
#else
        while (done < nbytes) {
            const ssize_t r = ::pread(embd_fd_, p + done, nbytes - done, (off_t)(file_off + done));
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) return false;
            done += (size_t) r;
        }
        return true;
#endif
    }

    bool stream_file_to_gpu(FILE * fp, uint64_t file_off, uint64_t dst_va, uint64_t nbytes) {
        if (nbytes == 0) return true;
        if (!seek_abs(fp, file_off)) return false;
        constexpr uint64_t CHUNK = 8ULL * 1024 * 1024; // 8 MiB bounded staging (minimal VmHWM!)
        std::vector<uint8_t> staging((size_t) std::min<uint64_t>(CHUNK, nbytes));
        uint64_t rem = nbytes, off = 0;
        while (rem > 0) {
            size_t rd = (size_t) std::min<uint64_t>(staging.size(), rem);
            if (std::fread(staging.data(), 1, rd, fp) != rd) return false;
            if (!backend_->copy_h2d(dst_va + off, staging.data(), rd)) return false;
            off += rd; rem -= rd;
        }
        return true;
    }

public:
    ~QumaModel() { unload(); }

    void unload() {
        embd_ready_ = false;
        tok_embd_file_off_ = 0;
        std::vector<int32_t>().swap(embd_cache_tag_);
        std::vector<uint16_t>().swap(embd_cache_rows_);
#ifdef _WIN32
        if (embd_fh_ != INVALID_HANDLE_VALUE) { CloseHandle(embd_fh_); embd_fh_ = INVALID_HANDLE_VALUE; }
#else
        if (embd_fd_ >= 0) { ::close(embd_fd_); embd_fd_ = -1; }
#endif
        if (backend_) {
            for (auto & s : gtt_slabs) {
                if (s.buf.gpu_va) backend_->free_buf(s.buf);
            }
            for (auto & s : uma_slabs) {
                if (s.buf.gpu_va) backend_->free_buf(s.buf);
            }
            gtt_slabs.clear();
            uma_slabs.clear();
            if (gtt_buf.gpu_va) backend_->free_buf(gtt_buf);
            if (uma_buf.gpu_va) backend_->free_buf(uma_buf);
            backend_ = nullptr;
        }
    }

    bool load(QumaBackend & backend, const char * quma_path, bool require_all_trunk = true) {
        unload();
        backend_ = &backend;
        FILE * fp = std::fopen(quma_path, "rb");
        if (!fp) return false;
        if (std::fread(&hdr, sizeof(QumaHeader), 1, fp) != 1 || hdr.magic != QUMA_MAGIC || hdr.version != QUMA_VERSION) {
            std::fclose(fp); return false;
        }
        if (hdr.uma_arena_bytes > hdr.gpu_arena_bytes || (hdr.uma_arena_bytes % QUMA_ALIGN) != 0) {
            std::fclose(fp); return false;
        }
        std::vector<QumaTensorDesc> descs(hdr.n_tensors);
        if (!seek_abs(fp, hdr.dir_off) ||
            std::fread(descs.data(), sizeof(QumaTensorDesc), hdr.n_tensors, fp) != hdr.n_tensors) {
            std::fclose(fp); return false;
        }

        // Strict non-straddling & overflow-safe validation BEFORE allocating a single GPU byte!
        std::unordered_map<std::string, QumaTensorDesc> dmap;
        dmap.reserve(descs.size() * 2);
        for (const auto & d : descs) {
            if ((d.flags & QUMA_FLAG_ON_CPU) == 0) {
                if ((d.flags & QUMA_FLAG_GTT_OK) == 0) {
                    if (d.offset > hdr.uma_arena_bytes || d.nbytes > hdr.uma_arena_bytes - d.offset) {
                        std::fclose(fp); return false;
                    }
                } else {
                    if (d.offset < hdr.uma_arena_bytes || d.offset > hdr.gpu_arena_bytes ||
                        d.nbytes > hdr.gpu_arena_bytes - d.offset) {
                        std::fclose(fp); return false;
                    }
                }
            } else {
                if (d.offset > hdr.cpu_arena_bytes || d.nbytes > hdr.cpu_arena_bytes - d.offset) {
                    std::fclose(fp); return false;
                }
            }
            size_t nlen = 0;
            while (nlen < sizeof(d.name) && d.name[nlen] != '\0') ++nlen;
            dmap[std::string(d.name, nlen)] = d;
        }

        // Helper: multi-slab tensor-boundary allocation fallback when a single monolithic
        // allocation exceeds OS/driver single-buffer caps (e.g. Windows WDDM ~5 GiB hipMalloc cap).
        auto alloc_multi_slab = [&](bool is_gtt_region, std::vector<QumaArenaSlab> & out_slabs) -> bool {
            struct Span { uint64_t start, end; };
            std::vector<Span> raw;
            for (const auto & d : descs) {
                if ((d.flags & QUMA_FLAG_ON_CPU) != 0 || d.nbytes == 0) continue;
                const bool d_gtt = ((d.flags & QUMA_FLAG_GTT_OK) != 0);
                if (d_gtt != is_gtt_region) continue;
                raw.push_back({ d.offset, d.offset + d.nbytes });
            }
            if (raw.empty()) return true;
            std::sort(raw.begin(), raw.end(), [](const Span & a, const Span & b) {
                return a.start < b.start || (a.start == b.start && a.end < b.end);
            });
            // Merge strictly-overlapping intervals into atomic non-splittable spans
            // (keep adjacent disjoint tensors separate so slabs split cleanly at tensor boundaries!)
            std::vector<Span> spans;
            for (const auto & r : raw) {
                if (spans.empty() || r.start >= spans.back().end) {
                    spans.push_back(r);
                } else if (r.end > spans.back().end) {
                    spans.back().end = r.end;
                }
            }

            uint64_t slab_cap = 2ULL * 1024ULL * 1024ULL * 1024ULL; // Start at 2 GiB per slab
            bool vram_exhausted = is_gtt_region;
            size_t idx = 0;
            while (idx < spans.size()) {
                // Greedily group spans up to current slab_cap
                size_t end_idx = idx + 1;
                const uint64_t base_off = spans[idx].start;
                while (end_idx < spans.size()) {
                    const uint64_t cand_bytes = spans[end_idx].end - base_off;
                    if (cand_bytes > slab_cap) break;
                    ++end_idx;
                }

                // Attempt allocation; if multi-span slab fails, halve group until single span,
                // then fall back to GTT (hipHostMalloc) if VRAM heap is full.
                DeviceBuffer db{};
                uint64_t slab_bytes = 0;
                while (true) {
                    slab_bytes = spans[end_idx - 1].end - base_off;
                    if (!vram_exhausted) {
                        db = backend_->alloc_vram((size_t) slab_bytes, false);
                    } else {
                        db = backend_->alloc_gtt((size_t) slab_bytes, true);
                    }
                    if (db.gpu_va) break;
                    if (end_idx > idx + 1) {
                        end_idx = idx + (end_idx - idx) / 2;
                        slab_cap = std::min(slab_cap, spans[end_idx - 1].end - base_off);
                        continue;
                    }
                    // Single atomic span failed alloc_vram -> spill this and subsequent slabs to GTT
                    if (!vram_exhausted) {
                        vram_exhausted = true;
                        db = backend_->alloc_gtt((size_t) slab_bytes, true);
                        if (db.gpu_va) break;
                    }
                    return false;
                }

                if (!stream_file_to_gpu(fp, hdr.gpu_arena_off + base_off, db.gpu_va, slab_bytes)) {
                    backend_->free_buf(db);
                    return false;
                }
                out_slabs.push_back({ base_off, slab_bytes, db });
                idx = end_idx;
            }
            return true;
        };

        // Allocate dual-heap GPU arenas (fast monolithic path first; automatic multi-slab fallback)
        if (hdr.uma_arena_bytes > 0) {
            uma_buf = backend_->alloc_vram((size_t) hdr.uma_arena_bytes, false);
            if (uma_buf.gpu_va) {
                if (!stream_file_to_gpu(fp, hdr.gpu_arena_off, uma_buf.gpu_va, hdr.uma_arena_bytes)) {
                    std::fclose(fp); unload(); return false;
                }
            } else {
                if (!alloc_multi_slab(false, uma_slabs)) {
                    std::fclose(fp); unload(); return false;
                }
                uint64_t v_b = 0, g_b = 0;
                for (const auto & s : uma_slabs) {
                    if (s.buf.is_vram) v_b += s.buf.size; else g_b += s.buf.size;
                }
                std::fprintf(stderr,
                             "[QumaModel] Monolithic UMA alloc (%.1f MiB) failed; loaded via %zu slabs "
                             "(VRAM=%.1f MiB, GTT_spill=%.1f MiB).\n",
                             (double) hdr.uma_arena_bytes / 1048576.0, uma_slabs.size(),
                             (double) v_b / 1048576.0, (double) g_b / 1048576.0);
            }
        }
        const uint64_t gtt_bytes = hdr.gpu_arena_bytes - hdr.uma_arena_bytes;
        if (gtt_bytes > 0) {
            gtt_buf = backend_->alloc_gtt((size_t) gtt_bytes, true);
            if (gtt_buf.gpu_va) {
                if (!stream_file_to_gpu(fp, hdr.gpu_arena_off + hdr.uma_arena_bytes, gtt_buf.gpu_va, gtt_bytes)) {
                    std::fclose(fp); unload(); return false;
                }
            } else {
                if (!alloc_multi_slab(true, gtt_slabs)) {
                    std::fclose(fp); unload(); return false;
                }
                std::fprintf(stderr,
                             "[QumaModel] Monolithic GTT alloc (%.1f MiB) failed; loaded via %zu slabs.\n",
                             (double) gtt_bytes / 1048576.0, gtt_slabs.size());
            }
        }
        std::fclose(fp);

        // Open lazy pread handle for CPU tok_embd F16 (0 GPU VRAM, 4 MiB bounded cache, saves ~966 MiB RSS!)
        auto it_emb = dmap.find("tok_embd");
        if (it_emb != dmap.end()) {
            const uint64_t need_bytes = (uint64_t) hdr.vocab_size * EMBD_ROW_BYTES;
            if (it_emb->second.nbytes < need_bytes ||
                !open_lazy_tok_embd(quma_path, hdr.cpu_arena_off + it_emb->second.offset)) {
                unload(); return false;
            }
        } else if (require_all_trunk) {
            std::fprintf(stderr, "[QumaModel] Missing required CPU tensor: tok_embd\n");
            unload(); return false;
        }

        auto resolve_slab_va = [](const std::vector<QumaArenaSlab> & slabs, const QumaTensorDesc & d) -> uint64_t {
            for (const auto & s : slabs) {
                if (d.offset >= s.arena_off && d.offset - s.arena_off <= s.nbytes &&
                    d.nbytes <= s.nbytes - (d.offset - s.arena_off)) {
                    return s.buf.gpu_va + (d.offset - s.arena_off);
                }
            }
            return 0;
        };
        auto resolve_va = [&](const QumaTensorDesc & d) -> uint64_t {
            if (d.flags & QUMA_FLAG_GTT_OK) {
                return !gtt_slabs.empty()
                    ? resolve_slab_va(gtt_slabs, d)
                    : (gtt_buf.gpu_va + (d.offset - hdr.uma_arena_bytes));
            }
            return !uma_slabs.empty()
                ? resolve_slab_va(uma_slabs, d)
                : (uma_buf.gpu_va + d.offset);
        };
        auto get_va = [&](const std::string & nm, bool required = true) -> uint64_t {
            auto it = dmap.find(nm);
            if (it == dmap.end()) {
                if (required) { std::fprintf(stderr, "[QumaModel] Missing tensor: %s\n", nm.c_str()); }
                return 0;
            }
            return resolve_va(it->second);
        };
        auto get_w4 = [&](const std::string & nm, bool required = true) -> QumaW4Ref {
            auto it = dmap.find(nm);
            if (it == dmap.end()) {
                if (required) { std::fprintf(stderr, "[QumaModel] Missing W4 tensor: %s\n", nm.c_str()); }
                return {};
            }
            uint64_t base = resolve_va(it->second);
            return { base, base + it->second.scales_off, it->second.dtype };
        };
        auto get_moe = [&](const std::string & nm, bool required = true) -> QumaMoeRef {
            auto it = dmap.find(nm);
            if (it == dmap.end()) {
                if (required) { std::fprintf(stderr, "[QumaModel] Missing MoE tensor: %s\n", nm.c_str()); }
                return {};
            }
            return { resolve_va(it->second), (uint32_t) it->second.scales_off, it->second.stride_bytes, it->second.dtype, it->second.flags };
        };

        if (!require_all_trunk) {
            // Minimal binding mode for synthetic unit tests
            head_hc_norm = get_va("head.hc_norm", false);
            head_hc_down = get_w4("head.hc_down", false);
            lm_head      = get_w4("lm_head", false);
            layers[0].moe_gu = get_moe("L0.moe_gu", false);
            return true;
        }

        head_hc_norm = get_va("head.hc_norm");
        head_hc_down = get_w4("head.hc_down");
        head_hc_up   = get_w4("head.hc_up");
        lm_head      = get_w4("lm_head");
        if (!head_hc_norm || !head_hc_down.qs_va || !head_hc_up.qs_va || !lm_head.qs_va) { unload(); return false; }

        auto bind_layer = [&](QumaLayerRefs & lw, int L, bool is_full, bool has_ple) -> bool {
            const std::string p = "L" + std::to_string(L) + ".";
            lw.is_full_attn   = is_full;
            lw.has_ple        = has_ple;
            lw.hc_attn_norm   = get_va(p + "hc_attn_norm");
            lw.hc_attn_down   = get_w4(p + "hc_attn_down");
            lw.hc_attn_up     = get_w4(p + "hc_attn_up");
            lw.hc_attn_inject = get_va(p + "hc_attn_inject");
            lw.hc_ffn_norm    = get_va(p + "hc_ffn_norm");
            lw.hc_ffn_down    = get_w4(p + "hc_ffn_down");
            lw.hc_ffn_up      = get_w4(p + "hc_ffn_up");
            lw.hc_ffn_inject  = get_va(p + "hc_ffn_inject");
            bool ok = lw.hc_attn_norm && lw.hc_attn_down.qs_va && lw.hc_attn_up.qs_va && lw.hc_attn_inject &&
                      lw.hc_ffn_norm  && lw.hc_ffn_down.qs_va  && lw.hc_ffn_up.qs_va  && lw.hc_ffn_inject;
            if (!is_full) {
                lw.gdn_qkvz    = get_w4(p + "gdn_qkvz");
                lw.gdn_ba      = get_va(p + "gdn_ba");
                lw.gdn_conv1d  = get_va(p + "gdn_conv1d");
                lw.gdn_a       = get_va(p + "gdn_a");
                lw.gdn_dt_bias = get_va(p + "gdn_dt_bias");
                lw.gdn_norm    = get_va(p + "gdn_norm");
                lw.gdn_out     = get_w4(p + "gdn_out");
                ok = ok && lw.gdn_qkvz.qs_va && lw.gdn_ba && lw.gdn_conv1d &&
                     lw.gdn_a && lw.gdn_dt_bias && lw.gdn_norm && lw.gdn_out.qs_va;
            } else {
                lw.attn_qkv    = get_w4(p + "attn_qkv");
                lw.attn_q_norm = get_va(p + "attn_q_norm");
                lw.attn_k_norm = get_va(p + "attn_k_norm");
                lw.attn_o      = get_w4(p + "attn_o");
                lw.idx_qk      = get_w4(p + "idx_qk");
                lw.idx_q_norm  = get_va(p + "idx_q_norm");
                lw.idx_k_norm  = get_va(p + "idx_k_norm");
                ok = ok && lw.attn_qkv.qs_va && lw.attn_q_norm && lw.attn_k_norm &&
                     lw.attn_o.qs_va && lw.idx_qk.qs_va && lw.idx_q_norm && lw.idx_k_norm;
            }
            if (has_ple) {
                lw.ple_key        = get_w4(p + "ple_key");
                lw.ple_value      = get_w4(p + "ple_value");
                lw.ple_norm_key   = get_va(p + "ple_norm_key");
                lw.ple_norm_query = get_va(p + "ple_norm_query");
                lw.ple_norm_conv  = get_va(p + "ple_norm_conv");
                lw.ple_conv1d     = get_va(p + "ple_conv1d");
                ok = ok && lw.ple_key.qs_va && lw.ple_value.qs_va && lw.ple_norm_key &&
                     lw.ple_norm_query && lw.ple_norm_conv && lw.ple_conv1d;
            }
            lw.router     = get_va(p + "router");
            lw.shexp_gu   = get_w4(p + "shexp_gu");
            lw.shexp_dn   = get_w4(p + "shexp_dn");
            lw.shexp_gate = get_va(p + "shexp_gate");
            lw.moe_gu     = get_moe(p + "moe_gu");
            lw.moe_dn     = get_moe(p + "moe_dn");
            return ok && lw.router && lw.shexp_gu.qs_va && lw.shexp_dn.qs_va &&
                   lw.shexp_gate && lw.moe_gu.base_va && lw.moe_dn.base_va;
        };

        for (int L = 0; L < 40; ++L) {
            if (!bind_layer(layers[L], L, ((L + 1) % 4 == 0), (L == (int) hdr.ple_layer))) {
                unload(); return false;
            }
        }

        mtp.present = (hdr.has_mtp != 0);
        if (mtp.present) {
            mtp.enorm        = get_va("L40.nextn_enorm");
            mtp.hnorm        = get_va("L40.nextn_hnorm");
            mtp.eh_proj      = get_w4("L40.nextn_eh_proj");
            mtp.hc_head_norm = get_va("L40.nextn_hc_norm");
            mtp.hc_head_down = get_w4("L40.nextn_hc_down");
            mtp.hc_head_up   = get_w4("L40.nextn_hc_up");
            if (!mtp.enorm || !mtp.hnorm || !mtp.eh_proj.qs_va ||
                !mtp.hc_head_norm || !mtp.hc_head_down.qs_va || !mtp.hc_head_up.qs_va ||
                !bind_layer(mtp.layer, 40, true, false)) {
                unload(); return false;
            }
        }
        return true;
    }

    inline void read_tok_embd(int32_t tok, float * dst_2048) const {
        if (!embd_ready_ || tok < 0 || (uint32_t) tok >= hdr.vocab_size) {
            std::memset(dst_2048, 0, EMBD_ROW_ELEMS * sizeof(float));
            return;
        }
        const size_t slot = ((uint32_t) tok * 2654435761u) & (EMBD_CACHE_SLOTS - 1u);
        uint16_t * row = embd_cache_rows_.data() + slot * EMBD_ROW_ELEMS;
        if (embd_cache_tag_[slot] == tok) {
            ++embd_hits_;
        } else {
            ++embd_misses_;
            const uint64_t off = tok_embd_file_off_ + (uint64_t)(uint32_t) tok * EMBD_ROW_BYTES;
            if (!pread_exact(row, EMBD_ROW_BYTES, off)) {
                embd_cache_tag_[slot] = -1;
                std::memset(dst_2048, 0, EMBD_ROW_ELEMS * sizeof(float));
                return;
            }
            embd_cache_tag_[slot] = tok;
        }
        for (size_t d = 0; d < EMBD_ROW_ELEMS; ++d) dst_2048[d] = fp16_to_f32(row[d]);
    }
};

} // namespace quma
