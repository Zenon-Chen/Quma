#pragma once
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-5800H — Streaming Bare-Metal DFlash2 (.qdf) Model Loader (UMA-Primary w/ GTT Spill + Zero-RSS Lazy pread Selector)
//   - Backend-agnostic: streams ~282 MiB (w8g32) or ~159 MiB (w4g32) GPU weights via QumaBackend in 8 MiB chunks.
//   - Pre-computes zero-copy [512, 2048] K+V sub-slices at row_off=2048 of fused attn_qkv [2560, 2048].
//   - Reads CPU-only selector_predecessor/successor F16 (242.5 MiB) via EINTR-safe lazy pread + 2 MiB bounded
//     direct-mapped row cache (2 x 2048 x 512 B) -> 0 GPU VRAM and saves ~240.5 MiB host RSS vs mmap!
#include "quma_backend.hpp"
#include "quma_dflash_format.h"
#include "quma_model.hpp"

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
#include <unistd.h>
#endif

namespace quma {

struct QumaDflashMatRef {
    uint64_t qs_va = 0;
    uint64_t sc_va = 0;
    uint32_t dtype = 0; // QUMA_F16, QUMA_W8A16_G32_SOA, or QUMA_W4A16_G32_SOA
};

struct QumaDflashLayerRefs {
    uint64_t        attn_norm      = 0;
    uint64_t        attn_conv_base = 0; // [2, 2, 2048] F32
    uint64_t        attn_conv_proj = 0; // [512, 2048] F16
    uint64_t        attn_q_norm    = 0; // [128] F32
    uint64_t        attn_k_norm    = 0; // [128] F32
    QumaDflashMatRef attn_qkv{};        // Fused [2560, 2048] F16 / W8A16_G32_SOA / W4A16_G32_SOA
    QumaDflashMatRef attn_kv_slice{};   // Zero-copy [512, 2048] K+V slice at row_off=2048 for inject!
    QumaDflashMatRef attn_o{};          // [2048, 2048]
    uint64_t        ffn_norm       = 0;
    uint64_t        ffn_conv_base  = 0; // [2, 2, 2048] F32
    uint64_t        ffn_conv_proj  = 0; // [512, 2048] F16
    QumaDflashMatRef ffn_gu{};          // Fused [12288, 2048]
    QumaDflashMatRef ffn_down{};        // [2048, 6144]
};

class QumaDflashModel {
public:
    QumaDflashHeader    hdr{};
    DeviceBuffer        gpu_buf{};
    uint64_t            enc_output_norm = 0;
    QumaDflashMatRef    fc{};
    uint64_t            output_norm     = 0;
    uint64_t            sel_hidden      = 0;
    QumaDflashLayerRefs layers[5]{};

    bool     loaded() const { return loaded_; }
    bool     is_w8()  const { return hdr.weight_dtype == QUMA_W8A16_G32_SOA; }
    bool     uses_w8() const {
        if (fc.dtype == QUMA_W8A16_G32_SOA) return true;
        for (int L = 0; L < 5; ++L) {
            if (layers[L].attn_qkv.dtype == QUMA_W8A16_G32_SOA ||
                layers[L].attn_o.dtype   == QUMA_W8A16_G32_SOA ||
                layers[L].ffn_gu.dtype   == QUMA_W8A16_G32_SOA ||
                layers[L].ffn_down.dtype == QUMA_W8A16_G32_SOA) return true;
        }
        return false;
    }
    const char * format_name() const {
        if (hdr.weight_dtype == QUMA_F16)           return "F16";
        if (hdr.weight_dtype == QUMA_W8A16_G32_SOA) return "W8A16_G32";
        if (hdr.weight_dtype == QUMA_W4A16_G32_SOA) return "W4A16_G32";
        if (fc.dtype == QUMA_F16 && layers[0].ffn_gu.dtype == QUMA_W8A16_G32_SOA) return "F16_ATTN+W8_MLP";
        if (fc.dtype == QUMA_F16 && layers[0].ffn_gu.dtype == QUMA_W4A16_G32_SOA) return "F16_ATTN+W4_MLP";
        return "MIXED";
    }
    uint64_t sel_cache_hits() const { return sel_hits_; }
    uint64_t sel_cache_misses() const { return sel_misses_; }

private:
    static constexpr size_t SEL_CACHE_SLOTS = 2048; // 2 tables * 2048 * 512 B = 2.0 MiB bounded cache
    static constexpr size_t SEL_ROW_ELEMS   = 256;
    static constexpr size_t SEL_ROW_BYTES   = SEL_ROW_ELEMS * sizeof(uint16_t);

    QumaBackend * backend_           = nullptr;
    bool          loaded_            = false;
    uint64_t      sel_prev_file_off_ = 0;
    uint64_t      sel_next_file_off_ = 0;
    mutable uint64_t              sel_hits_   = 0;
    mutable uint64_t              sel_misses_ = 0;
    mutable std::vector<int32_t>  prev_tag_;
    mutable std::vector<uint16_t> prev_rows_;
    mutable std::vector<int32_t>  next_tag_;
    mutable std::vector<uint16_t> next_rows_;
#ifdef _WIN32
    HANDLE sel_fh_ = INVALID_HANDLE_VALUE;
#else
    int    sel_fd_ = -1;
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

    bool open_lazy_selector(const char * path, uint64_t prev_off, uint64_t next_off) {
        sel_prev_file_off_ = prev_off;
        sel_next_file_off_ = next_off;
#ifdef _WIN32
        sel_fh_ = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr,
                              OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (sel_fh_ == INVALID_HANDLE_VALUE) return false;
#else
        sel_fd_ = ::open(path, O_RDONLY | O_CLOEXEC);
        if (sel_fd_ < 0) return false;
#endif
        prev_tag_.assign(SEL_CACHE_SLOTS, -1);
        prev_rows_.assign(SEL_CACHE_SLOTS * SEL_ROW_ELEMS, 0);
        next_tag_.assign(SEL_CACHE_SLOTS, -1);
        next_rows_.assign(SEL_CACHE_SLOTS * SEL_ROW_ELEMS, 0);
        sel_hits_ = 0;
        sel_misses_ = 0;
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
            if (!ReadFile(sel_fh_, p + done, want, &rd, &ov) || rd == 0) return false;
            done += rd;
        }
        return true;
#else
        while (done < nbytes) {
            const ssize_t r = ::pread(sel_fd_, p + done, nbytes - done, (off_t)(file_off + done));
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

    inline void read_sel_cached(uint64_t base_off,
                                std::vector<int32_t> & tags,
                                std::vector<uint16_t> & rows,
                                int32_t tok_id,
                                float * out_256) const {
        if (!loaded_ || tok_id < 0 || (uint32_t) tok_id >= hdr.vocab_size) {
            std::memset(out_256, 0, SEL_ROW_ELEMS * sizeof(float));
            return;
        }
        const size_t slot = ((uint32_t) tok_id * 2654435761u) & (SEL_CACHE_SLOTS - 1u);
        uint16_t * row = rows.data() + slot * SEL_ROW_ELEMS;
        if (tags[slot] == tok_id) {
            ++sel_hits_;
        } else {
            ++sel_misses_;
            const uint64_t off = base_off + (uint64_t)(uint32_t) tok_id * SEL_ROW_BYTES;
            if (!pread_exact(row, SEL_ROW_BYTES, off)) {
                tags[slot] = -1;
                std::memset(out_256, 0, SEL_ROW_ELEMS * sizeof(float));
                return;
            }
            tags[slot] = tok_id;
        }
        for (size_t i = 0; i < SEL_ROW_ELEMS; ++i) out_256[i] = fp16_to_f32(row[i]);
    }

    bool stream_file_to_gpu(FILE * fp, uint64_t file_off, uint64_t dst_va, uint64_t nbytes) {
        if (nbytes == 0) return true;
        if (!seek_abs(fp, file_off)) return false;
        constexpr uint64_t CHUNK = 8ULL * 1024 * 1024; // 8 MiB bounded staging (minimal VmHWM!)
        std::vector<uint8_t> staging((size_t) std::min<uint64_t>(CHUNK, nbytes));
        uint64_t rem = nbytes, off = 0;
        while (rem > 0) {
            const size_t rd = (size_t) std::min<uint64_t>(staging.size(), rem);
            if (std::fread(staging.data(), 1, rd, fp) != rd) return false;
            if (!backend_->copy_h2d(dst_va + off, staging.data(), rd)) return false;
            off += rd;
            rem -= rd;
        }
        return true;
    }

public:
    ~QumaDflashModel() { unload(); }

    void unload() {
        loaded_ = false;
        sel_prev_file_off_ = 0;
        sel_next_file_off_ = 0;
        std::vector<int32_t>().swap(prev_tag_);
        std::vector<uint16_t>().swap(prev_rows_);
        std::vector<int32_t>().swap(next_tag_);
        std::vector<uint16_t>().swap(next_rows_);
#ifdef _WIN32
        if (sel_fh_ != INVALID_HANDLE_VALUE) { CloseHandle(sel_fh_); sel_fh_ = INVALID_HANDLE_VALUE; }
#else
        if (sel_fd_ >= 0) { ::close(sel_fd_); sel_fd_ = -1; }
#endif
        if (backend_ && gpu_buf.gpu_va) {
            backend_->free_buf(gpu_buf);
        }
        gpu_buf = {};
        backend_ = nullptr;
    }

    bool load(QumaBackend & backend, const char * qdf_path) {
        unload();
        backend_ = &backend;
        FILE * fp = std::fopen(qdf_path, "rb");
        if (!fp) return false;
        if (std::fread(&hdr, sizeof(QumaDflashHeader), 1, fp) != 1 ||
            hdr.magic != QUMA_DFLASH_MAGIC || hdr.version != QUMA_DFLASH_VERSION) {
            std::fclose(fp);
            return false;
        }
        if (hdr.n_layers != 5 || hdr.d_model != 2048 || hdr.ffn_dim != 6144 ||
            hdr.n_q_heads != 16 || hdr.n_kv_heads != 2 || hdr.head_dim != 128 ||
            hdr.n_target_layers != 5 || hdr.selector_rank != 256 ||
            (hdr.weight_dtype != QUMA_F16 && hdr.weight_dtype != QUMA_W8A16_G32_SOA &&
             hdr.weight_dtype != QUMA_W4A16_G32_SOA && hdr.weight_dtype != QUMA_DFLASH_MIXED)) {
            std::fprintf(stderr, "[QumaDflash] Unsupported .qdf config (L=%u, d=%u, dtype=%u)\n",
                         hdr.n_layers, hdr.d_model, hdr.weight_dtype);
            std::fclose(fp);
            return false;
        }

        std::vector<QumaTensorDesc> descs(hdr.n_tensors);
        if (!seek_abs(fp, hdr.dir_off) ||
            std::fread(descs.data(), sizeof(QumaTensorDesc), hdr.n_tensors, fp) != hdr.n_tensors) {
            std::fclose(fp);
            return false;
        }

        std::unordered_map<std::string, QumaTensorDesc> dmap;
        dmap.reserve(descs.size() * 2);
        for (const auto & d : descs) {
            if ((d.flags & QUMA_FLAG_ON_CPU) == 0) {
                if (d.offset > hdr.gpu_arena_bytes || d.nbytes > hdr.gpu_arena_bytes - d.offset) {
                    std::fclose(fp);
                    return false;
                }
            } else {
                if (d.offset > hdr.cpu_arena_bytes || d.nbytes > hdr.cpu_arena_bytes - d.offset) {
                    std::fclose(fp);
                    return false;
                }
            }
            size_t nlen = 0;
            while (nlen < sizeof(d.name) && d.name[nlen] != '\0') ++nlen;
            dmap[std::string(d.name, nlen)] = d;
        }

        // Allocate GPU weights in UMA VRAM first; cleanly overflow to full-speed GTT if UMA is tight
        if (hdr.gpu_arena_bytes > 0) {
            gpu_buf = backend_->alloc_vram((size_t) hdr.gpu_arena_bytes, false);
            if (!gpu_buf.gpu_va) {
                gpu_buf = backend_->alloc_gtt((size_t) hdr.gpu_arena_bytes, true);
            }
            if (!gpu_buf.gpu_va || !stream_file_to_gpu(fp, hdr.gpu_arena_off, gpu_buf.gpu_va, hdr.gpu_arena_bytes)) {
                std::fclose(fp);
                unload();
                return false;
            }
        }
        std::fclose(fp);

        // Open lazy pread handle for zero-VRAM CPU selector codebooks (F16 [vocab_size, 256])
        auto it_prev = dmap.find("sel_prev");
        auto it_next = dmap.find("sel_next");
        if (it_prev == dmap.end() || it_next == dmap.end()) {
            std::fprintf(stderr, "[QumaDflash] Missing sel_prev/sel_next CPU codebooks\n");
            unload();
            return false;
        }
        const uint64_t need_sel = (uint64_t) hdr.vocab_size * SEL_ROW_BYTES;
        if (it_prev->second.nbytes < need_sel || it_next->second.nbytes < need_sel) {
            unload();
            return false;
        }
        if (!open_lazy_selector(qdf_path,
                                hdr.cpu_arena_off + it_prev->second.offset,
                                hdr.cpu_arena_off + it_next->second.offset)) {
            unload();
            return false;
        }

        auto get_va = [&](const std::string & nm) -> uint64_t {
            auto it = dmap.find(nm);
            if (it == dmap.end()) {
                std::fprintf(stderr, "[QumaDflash] Missing GPU tensor: %s\n", nm.c_str());
                return 0;
            }
            return gpu_buf.gpu_va + it->second.offset;
        };
        auto get_w = [&](const std::string & nm) -> QumaDflashMatRef {
            auto it = dmap.find(nm);
            if (it == dmap.end()) {
                std::fprintf(stderr, "[QumaDflash] Missing GPU matrix: %s\n", nm.c_str());
                return {};
            }
            const uint32_t dt = it->second.dtype;
            if (dt != QUMA_F16 && dt != QUMA_W8A16_G32_SOA && dt != QUMA_W4A16_G32_SOA) {
                std::fprintf(stderr, "[QumaDflash] Unsupported matrix dtype %u on %s\n", dt, nm.c_str());
                return {};
            }
            const uint64_t base = gpu_buf.gpu_va + it->second.offset;
            const uint64_t sc   = (dt == QUMA_F16) ? 0ULL : (base + it->second.scales_off);
            return { base, sc, dt };
        };

        enc_output_norm = get_va("enc.output_norm");
        fc              = get_w("fc");
        output_norm     = get_va("output_norm");
        sel_hidden      = get_va("sel_hidden");
        bool ok = enc_output_norm && fc.qs_va && output_norm && sel_hidden;

        for (int L = 0; L < 5 && ok; ++L) {
            const std::string p = "L" + std::to_string(L) + ".";
            auto & lw = layers[L];
            lw.attn_norm      = get_va(p + "attn_norm");
            lw.attn_conv_base = get_va(p + "attn_conv_base");
            lw.attn_conv_proj = get_va(p + "attn_conv_proj");
            lw.attn_q_norm    = get_va(p + "attn_q_norm");
            lw.attn_k_norm    = get_va(p + "attn_k_norm");
            lw.attn_qkv       = get_w(p + "attn_qkv");
            if (lw.attn_qkv.dtype == QUMA_F16) {
                lw.attn_kv_slice = { lw.attn_qkv.qs_va + 2048ULL * 2048ULL * 2ULL, 0ULL, QUMA_F16 };
            } else {
                const uint64_t kv_qs_off = (lw.attn_qkv.dtype == QUMA_W8A16_G32_SOA)
                                         ? (2048ULL * 2048ULL) : (2048ULL * 2048ULL / 2ULL);
                const uint64_t kv_sc_off = 2048ULL * (2048ULL / 32ULL) * 2ULL;
                lw.attn_kv_slice = { lw.attn_qkv.qs_va + kv_qs_off, lw.attn_qkv.sc_va + kv_sc_off, lw.attn_qkv.dtype };
            }
            lw.attn_o         = get_w(p + "attn_o");
            lw.ffn_norm       = get_va(p + "ffn_norm");
            lw.ffn_conv_base  = get_va(p + "ffn_conv_base");
            lw.ffn_conv_proj  = get_va(p + "ffn_conv_proj");
            lw.ffn_gu         = get_w(p + "ffn_gu");
            lw.ffn_down       = get_w(p + "ffn_down");
            ok = lw.attn_norm && lw.attn_conv_base && lw.attn_conv_proj && lw.attn_q_norm && lw.attn_k_norm &&
                 lw.attn_qkv.qs_va && lw.attn_o.qs_va && lw.ffn_norm && lw.ffn_conv_base && lw.ffn_conv_proj &&
                 lw.ffn_gu.qs_va && lw.ffn_down.qs_va;
        }
        if (!ok) {
            unload();
            return false;
        }
        loaded_ = true;
        return true;
    }

    inline void read_sel_prev(int32_t tok_id, float * out_256) const {
        read_sel_cached(sel_prev_file_off_, prev_tag_, prev_rows_, tok_id, out_256);
    }

    inline void read_sel_next(int32_t tok_id, float * out_256) const {
        read_sel_cached(sel_next_file_off_, next_tag_, next_rows_, tok_id, out_256);
    }
};

} // namespace quma
