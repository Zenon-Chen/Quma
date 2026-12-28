#pragma once
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-5800H — Zero-Dependency Lazy PLE / Engram Reader (Linux pread + 256K RAM Cache)
//   - Auto-locates `per_layer_token_embd.weight` in EITHER:
//       * Dedicated Q5_1 engram file (`Qwen4-35B-A3B-engram-Q5_1.gguf_file`, 96 B/row)
//       * Split shard-2 GGUF (`Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf`, IQ4_NL 72 B/row)
//       * Complete single-file GGUF (`APEX-I-Mini.gguf` / `d0305aa...`, IQ4_NL or Q4_0 72 B/row)
//   - 256K-slot direct-mapped RAM cache (~28 MiB) + bounded <=4-thread burst pread + async prefetch
//     (<2W CPU overhead overlapped behind GPU decode, zero concurrent heavy CPU compute).
#include "quma_format.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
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

class QumaPleReader {
public:
    static constexpr size_t CACHE_SIZE    = 262144; // 256K slots (~28 MiB RAM)
    static constexpr size_t CACHE_MASK    = CACHE_SIZE - 1;
    static constexpr int    MAX_IO_THREADS = 4;     // Low-PPT (<2W) burst pool on 5800H
    static constexpr int    MAX_ROW_BYTES  = 96;    // Q5_1 = 96 B/row (4x24B); IQ4_NL/Q4_0 = 72 B/row (4x18B)

    static constexpr uint32_t GGML_TYPE_Q4_0   = 2;
    static constexpr uint32_t GGML_TYPE_Q5_1   = 7;
    static constexpr uint32_t GGML_TYPE_IQ4_NL = 20;

    static constexpr int8_t KVALUES_IQ4NL[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };

    uint64_t data_start  = 0;
    uint64_t n_rows      = 0;
    uint32_t ggml_type   = 0;
    uint32_t row_bytes   = 0;
    bool     row_paired  = false; // True if ne[0] == 256 (two 128-dim rows packed per GGUF row)

private:
    struct CacheSlot {
        uint64_t row_id = ~0ULL;
        uint8_t  raw[MAX_ROW_BYTES]{};
    };
    struct MissReq {
        int      out_idx;
        uint64_t row_id;
    };

#ifdef _WIN32
    HANDLE fd_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
    std::vector<CacheSlot> cache_;

    // Persistent sleeping 3-worker burst pread pool (caller + 3 helpers = 4 threads, 0% CPU when idle, 0 per-round spawn/join!)
    static constexpr int    IO_POOL_WORKERS = MAX_IO_THREADS - 1;
    std::thread             io_threads_[IO_POOL_WORKERS];
    std::mutex              io_mtx_;
    std::condition_variable io_cv_go_, io_cv_done_;
    bool                    io_stop_     = false;
    uint64_t                io_gen_      = 0;
    int                     io_active_   = 0;
    int                     io_nm_       = 0;
    std::atomic<int>        io_next_{0};
    const MissReq *         io_misses_   = nullptr;
    std::array<uint8_t, MAX_ROW_BYTES> * io_bufs_ = nullptr;

    // Reusable per-batch staging vectors (protected by cache_mtx_ -> 0 heap allocs during decode!)
    std::vector<MissReq>                            misses_scratch_;
    std::vector<std::array<uint8_t, MAX_ROW_BYTES>> bufs_scratch_;

    // Background async prefetch thread (<2W single-thread overlap behind GPU decode)
    std::thread             pf_thread_;
    std::mutex              pf_mtx_;
    std::condition_variable pf_cv_go_, pf_cv_done_;
    bool                    pf_stop_    = false;
    bool                    pf_pending_ = false;
    QumaHeader              pf_hdr_{};
    int32_t                 pf_tok_ = 0, pf_p2_ = -1, pf_p1_ = -1;
    std::mutex              cache_mtx_;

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

    static inline size_t slot_of(uint64_t row) {
        return (size_t)((row * 11400714819323198485ULL) >> 46) & CACHE_MASK;
    }

    bool pread_exact(uint64_t off, uint8_t * dst, uint32_t nbytes) const {
#ifdef _WIN32
        if (fd_ == INVALID_HANDLE_VALUE) return false;
        OVERLAPPED ov{};
        ov.Offset     = (DWORD)(off & 0xFFFFFFFFu);
        ov.OffsetHigh = (DWORD)(off >> 32);
        DWORD br = 0;
        return ReadFile(fd_, dst, nbytes, &br, &ov) && br == nbytes;
#else
        if (fd_ < 0) return false;
        size_t got = 0;
        while (got < nbytes) {
            ssize_t r = ::pread(fd_, dst + got, nbytes - got, (off_t)(off + got));
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) return false;
            got += (size_t) r;
        }
        return true;
#endif
    }

    static bool seek_rel(FILE * fp, int64_t off) {
#ifdef _WIN32
        return _fseeki64(fp, off, SEEK_CUR) == 0;
#else
        return fseeko(fp, (off_t) off, SEEK_CUR) == 0;
#endif
    }
    static int64_t tell64(FILE * fp) {
#ifdef _WIN32
        return _ftelli64(fp);
#else
        return (int64_t) ftello(fp);
#endif
    }

    void io_worker_loop() {
        uint64_t seen_gen = 0;
        for (;;) {
            const MissReq * misses = nullptr;
            std::array<uint8_t, MAX_ROW_BYTES> * bufs = nullptr;
            int nm = 0;
            {
                std::unique_lock<std::mutex> lk(io_mtx_);
                io_cv_go_.wait(lk, [&] { return io_stop_ || io_gen_ != seen_gen; });
                if (io_stop_) return;
                seen_gen = io_gen_;
                misses   = io_misses_;
                bufs     = io_bufs_;
                nm       = io_nm_;
            }
            for (;;) {
                const int m = io_next_.fetch_add(1, std::memory_order_relaxed);
                if (m >= nm) break;
                const uint64_t off = data_start + misses[(size_t) m].row_id * (uint64_t) row_bytes;
                if (!pread_exact(off, bufs[(size_t) m].data(), row_bytes))
                    std::memset(bufs[(size_t) m].data(), 0, row_bytes);
            }
            {
                std::lock_guard<std::mutex> lk(io_mtx_);
                if (--io_active_ == 0) io_cv_done_.notify_one();
            }
        }
    }

    void prefetch_loop() {
        for (;;) {
            QumaHeader h{};
            int32_t tok = 0, p2 = -1, p1 = -1;
            {
                std::unique_lock<std::mutex> lk(pf_mtx_);
                pf_cv_go_.wait(lk, [&] { return pf_stop_ || pf_pending_; });
                if (pf_stop_) return;
                h = pf_hdr_; tok = pf_tok_; p2 = pf_p2_; p1 = pf_p1_;
            }
            float dummy[2048];
            read_batch_ple_locked(h, &tok, 1, p2, p1, dummy, nullptr);
            {
                std::lock_guard<std::mutex> lk(pf_mtx_);
                pf_pending_ = false;
            }
            pf_cv_done_.notify_all();
        }
    }

public:
    static void dequant_row_iq4nl_128(const uint8_t * raw72, float * dst128) {
        for (int b = 0; b < 4; ++b) {
            const uint8_t * bp = raw72 + b * 18;
            const float d = fp16_to_f32((uint16_t) bp[0] | ((uint16_t) bp[1] << 8));
            const uint8_t * qs = bp + 2;
            for (int j = 0; j < 16; ++j) {
                dst128[b * 32 + j]      = d * (float) KVALUES_IQ4NL[qs[j] & 0x0Fu];
                dst128[b * 32 + 16 + j] = d * (float) KVALUES_IQ4NL[qs[j] >> 4];
            }
        }
    }

    static void dequant_row_q4_0_128(const uint8_t * raw72, float * dst128) {
        for (int b = 0; b < 4; ++b) {
            const uint8_t * bp = raw72 + b * 18;
            const float d = fp16_to_f32((uint16_t) bp[0] | ((uint16_t) bp[1] << 8));
            const uint8_t * qs = bp + 2;
            for (int j = 0; j < 16; ++j) {
                dst128[b * 32 + j]      = d * (float)((int)(qs[j] & 0x0Fu) - 8);
                dst128[b * 32 + 16 + j] = d * (float)((int)(qs[j] >> 4) - 8);
            }
        }
    }

    // Exact GGML Q5_1 dequantizer (4 blocks x 24 B = 96 B -> 128 float32):
    //   block_q5_1 { f16 d; f16 m; u32 qh; u8 qs[16]; }
    static void dequant_row_q5_1_128(const uint8_t * raw96, float * dst128) {
        for (int b = 0; b < 4; ++b) {
            const uint8_t * bp = raw96 + b * 24;
            const float d = fp16_to_f32((uint16_t) bp[0] | ((uint16_t) bp[1] << 8));
            const float m = fp16_to_f32((uint16_t) bp[2] | ((uint16_t) bp[3] << 8));
            uint32_t qh = 0;
            std::memcpy(&qh, bp + 4, 4);
            const uint8_t * qs = bp + 8;
            for (int j = 0; j < 16; ++j) {
                const uint32_t xh0 = ((qh >> j)        & 1u) << 4;
                const uint32_t xh1 = ((qh >> (j + 16)) & 1u) << 4;
                const uint32_t x0  = (uint32_t)(qs[j] & 0x0Fu) | xh0;
                const uint32_t x1  = (uint32_t)(qs[j] >> 4)    | xh1;
                dst128[b * 32 + j]      = d * (float) x0 + m;
                dst128[b * 32 + 16 + j] = d * (float) x1 + m;
            }
        }
    }

    inline void dequant_128(const uint8_t * raw, float * dst128) const {
        if (ggml_type == GGML_TYPE_Q5_1)        dequant_row_q5_1_128(raw, dst128);
        else if (ggml_type == GGML_TYPE_IQ4_NL) dequant_row_iq4nl_128(raw, dst128);
        else if (ggml_type == GGML_TYPE_Q4_0)   dequant_row_q4_0_128(raw, dst128);
        else std::memset(dst128, 0, 128 * sizeof(float));
    }

    // Exact Qwen4 PLE N-gram hash (matches qwen4exp.cpp::qwen4exp_ple_rows bit-for-bit!)
    static void compute_ple_row_ids(
        const QumaHeader & hdr, int32_t tok, int32_t p2, int32_t p1, uint64_t out_rows[16]) {
        const int64_t eos = (int64_t) hdr.ple_eos_id;
        const int32_t prev[2] = { p2, p1 };
        uint64_t mixed = (uint64_t)(int64_t) tok * hdr.ple_multipliers[0];
        bool cut = false;
        for (int s = 1; s < 3; ++s) {
            const int32_t pt = cut ? -1 : prev[2 - s];
            cut = cut || (pt < 0) || (pt == (int32_t) eos);
            mixed ^= (uint64_t)(cut ? eos : (int64_t) pt) * hdr.ple_multipliers[s];
            const int base = (s - 1) * 8;
            for (int g = 0; g < 8; ++g) {
                out_rows[base + g] = (mixed % (uint64_t) hdr.ple_vocab_sizes[base + g]) + (uint64_t) hdr.ple_offsets[base + g];
            }
        }
    }

    bool open(const char * gguf_path) {
        close();
        if (!gguf_path || !gguf_path[0]) return false;
        FILE * fp = std::fopen(gguf_path, "rb");
        if (!fp) return false;
        char magic[4];
        uint32_t ver = 0; uint64_t nt = 0, nkv = 0;
        if (std::fread(magic, 1, 4, fp) != 4 || std::memcmp(magic, "GGUF", 4) != 0 ||
            std::fread(&ver, 4, 1, fp) != 1 || std::fread(&nt, 8, 1, fp) != 1 || std::fread(&nkv, 8, 1, fp) != 1 ||
            nt > 1000000ULL || nkv > 1000000ULL) {
            std::fclose(fp); return false;
        }

        constexpr uint64_t MAX_STR_BYTES = 16ULL * 1024 * 1024;
        constexpr uint64_t MAX_ARR_ELEMS = 4000000ULL;
        bool parse_ok = true;
        auto read_str = [&]() -> std::string {
            uint64_t l = 0;
            if (std::fread(&l, 8, 1, fp) != 1 || l > MAX_STR_BYTES) { parse_ok = false; return {}; }
            std::string s((size_t) l, '\0');
            if (l > 0 && std::fread(s.data(), 1, (size_t) l, fp) != (size_t) l) { parse_ok = false; return {}; }
            return s;
        };
        auto skip_str = [&]() -> bool {
            uint64_t l = 0;
            if (std::fread(&l, 8, 1, fp) != 1 || l > MAX_STR_BYTES) { parse_ok = false; return false; }
            if (l > 0 && !seek_rel(fp, (int64_t) l)) { parse_ok = false; return false; }
            return true;
        };
        static constexpr int SZ[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
        auto skip_val = [&](auto & self, uint32_t vt, int depth) -> bool {
            if (depth > 4) { parse_ok = false; return false; }
            if (vt == 8) return skip_str();
            if (vt == 9) {
                uint32_t et = 0; uint64_t n = 0;
                if (std::fread(&et, 4, 1, fp) != 1 || std::fread(&n, 8, 1, fp) != 1 || n > MAX_ARR_ELEMS) {
                    parse_ok = false; return false;
                }
                if (et < 13 && SZ[et] > 0) {
                    if (!seek_rel(fp, (int64_t)(n * (uint64_t) SZ[et]))) { parse_ok = false; return false; }
                    return true;
                }
                if (et == 8 || et == 9) {
                    for (uint64_t i = 0; i < n; ++i) {
                        if (!self(self, et, depth + 1)) return false;
                    }
                    return true;
                }
                parse_ok = false; return false;
            }
            if (vt < 13 && SZ[vt] > 0) {
                if (!seek_rel(fp, SZ[vt])) { parse_ok = false; return false; }
                return true;
            }
            parse_ok = false; return false;
        };
        uint64_t alignment = 32;
        for (uint64_t i = 0; i < nkv && parse_ok; ++i) {
            std::string key = read_str();
            uint32_t vt = 0;
            if (!parse_ok || std::fread(&vt, 4, 1, fp) != 1) { parse_ok = false; break; }
            if (key == "general.alignment" && vt == 4) {
                uint32_t a = 32;
                if (std::fread(&a, 4, 1, fp) != 1) { parse_ok = false; break; }
                if (a > 0 && (a & (a - 1)) == 0) alignment = a;
            } else {
                skip_val(skip_val, vt, 0);
            }
        }

        bool found = false;
        uint64_t t_off = 0, dim0 = 0, dim1 = 0;
        uint32_t t_type = 0;
        for (uint64_t i = 0; i < nt && parse_ok; ++i) {
            std::string tname = read_str();
            uint32_t nd = 0;
            if (!parse_ok || std::fread(&nd, 4, 1, fp) != 1 || nd > 16u) { parse_ok = false; break; }
            uint64_t dims[4] = {1, 1, 1, 1};
            for (uint32_t d = 0; d < nd; ++d) {
                uint64_t v = 1;
                if (std::fread(&v, 8, 1, fp) != 1) { parse_ok = false; break; }
                if (d < 4) dims[d] = v;
            }
            uint32_t tt = 0; uint64_t off = 0;
            if (!parse_ok || std::fread(&tt, 4, 1, fp) != 1 || std::fread(&off, 8, 1, fp) != 1) {
                parse_ok = false; break;
            }
            if (tname == "per_layer_token_embd.weight" || (nt == 1 && i == 0)) {
                found = true; dim0 = dims[0]; dim1 = dims[1]; t_type = tt; t_off = off;
            }
        }
        const int64_t pos = tell64(fp);
        std::fclose(fp);
        if (!parse_ok || !found || pos < 0) return false;
        if (t_type != GGML_TYPE_Q5_1 && t_type != GGML_TYPE_IQ4_NL && t_type != GGML_TYPE_Q4_0) return false;
        if (dim0 != 128 && dim0 != 256) return false;

        ggml_type  = t_type;
        row_bytes  = (t_type == GGML_TYPE_Q5_1) ? 96u : 72u;
        row_paired = (dim0 == 256);
        n_rows     = row_paired ? (dim1 * 2ULL) : dim1;
        data_start = (((uint64_t) pos + alignment - 1ULL) & ~(alignment - 1ULL)) + t_off;

#ifdef _WIN32
        fd_ = CreateFileA(gguf_path, GENERIC_READ, FILE_SHARE_READ, nullptr,
                          OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (fd_ == INVALID_HANDLE_VALUE) return false;
#else
        fd_ = ::open(gguf_path, O_RDONLY | O_CLOEXEC);
        if (fd_ < 0) return false;
#endif
        cache_.assign(CACHE_SIZE, CacheSlot{});
        misses_scratch_.reserve(128);
        bufs_scratch_.reserve(128);
        io_stop_ = false; io_gen_ = 0; io_active_ = 0; io_nm_ = 0;
        io_misses_ = nullptr; io_bufs_ = nullptr;
        for (int w = 0; w < IO_POOL_WORKERS; ++w) {
            io_threads_[w] = std::thread(&QumaPleReader::io_worker_loop, this);
        }
        pf_stop_ = false; pf_pending_ = false;
        pf_thread_ = std::thread(&QumaPleReader::prefetch_loop, this);
        return true;
    }

    void close() {
        // 1. Stop & join prefetch thread FIRST so no background read can touch io_threads_ or fd_
        if (pf_thread_.joinable()) {
            {
                std::lock_guard<std::mutex> lk(pf_mtx_);
                pf_stop_ = true;
            }
            pf_cv_go_.notify_all();
            pf_thread_.join();
        }
        // 2. Stop & join persistent sleeping I/O worker pool BEFORE closing fd_
        {
            std::lock_guard<std::mutex> lk(io_mtx_);
            io_stop_ = true;
        }
        io_cv_go_.notify_all();
        for (int w = 0; w < IO_POOL_WORKERS; ++w) {
            if (io_threads_[w].joinable()) io_threads_[w].join();
        }
        // 3. Close file descriptor & release 28 MiB cache + scratch vectors deterministically
#ifdef _WIN32
        if (fd_ != INVALID_HANDLE_VALUE) { CloseHandle(fd_); fd_ = INVALID_HANDLE_VALUE; }
#else
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
#endif
        std::vector<CacheSlot>().swap(cache_);
        std::vector<MissReq>().swap(misses_scratch_);
        std::vector<std::array<uint8_t, MAX_ROW_BYTES>>().swap(bufs_scratch_);
    }
    ~QumaPleReader() { close(); }

    bool is_open() const {
#ifdef _WIN32
        return fd_ != INVALID_HANDLE_VALUE;
#else
        return fd_ >= 0;
#endif
    }

    // Async prefetch 1 token (anchor_tok) overlapped behind GPU decode/draft (<2W single thread)
    void prefetch_async(const QumaHeader & hdr, int32_t tok, int32_t p2, int32_t p1) {
        if (!is_open()) return;
        wait_prefetch();
        std::lock_guard<std::mutex> lk(pf_mtx_);
        pf_hdr_ = hdr; pf_tok_ = tok; pf_p2_ = p2; pf_p1_ = p1; pf_pending_ = true;
        pf_cv_go_.notify_one();
    }

    void wait_prefetch() {
        std::unique_lock<std::mutex> lk(pf_mtx_);
        pf_cv_done_.wait(lk, [&] { return !pf_pending_; });
    }

    void read_batch_ple(
        const QumaHeader & hdr, const int32_t * tokens, int N,
        int32_t p2, int32_t p1, float * out_n2048, const int32_t * parent = nullptr) {
        wait_prefetch();
        read_batch_ple_locked(hdr, tokens, N, p2, p1, out_n2048, parent);
    }

private:
    void read_batch_ple_locked(
        const QumaHeader & hdr, const int32_t * tokens, int N,
        int32_t p2, int32_t p1, float * out_n2048, const int32_t * parent) {
        if (!is_open()) {
            std::memset(out_n2048, 0, (size_t) N * 2048 * sizeof(float));
            return;
        }
        std::lock_guard<std::mutex> ck(cache_mtx_);
        auto & misses = misses_scratch_;
        misses.clear();
        misses.reserve((size_t) N * 16);

        int32_t seq_p2 = p2, seq_p1 = p1;
        for (int t = 0; t < N; ++t) {
            const int32_t tok = tokens[t];
            int32_t prev2 = -1, prev1 = -1;
            if (!parent) {
                prev2 = seq_p2; prev1 = seq_p1;
                seq_p2 = seq_p1; seq_p1 = tok;
            } else {
                int pi1 = parent[t];
                int pi2 = (pi1 >= 0) ? parent[pi1] : -1;
                prev1 = (pi1 >= 0) ? tokens[pi1] : p1;
                prev2 = (pi2 >= 0) ? tokens[pi2] : ((pi1 >= 0) ? p1 : p2);
            }
            uint64_t rids[16];
            compute_ple_row_ids(hdr, tok, prev2, prev1, rids);
            for (int h = 0; h < 16; ++h) {
                const int idx = t * 16 + h;
                const uint64_t r = rids[h];
                if (r >= n_rows) {
                    std::memset(out_n2048 + (size_t) idx * 128, 0, 128 * sizeof(float));
                    continue;
                }
                const CacheSlot & sl = cache_[slot_of(r)];
                if (sl.row_id == r) {
                    dequant_128(sl.raw, out_n2048 + (size_t) idx * 128);
                } else {
                    misses.push_back({ idx, r });
                }
            }
        }

        if (!misses.empty()) {
            auto & bufs = bufs_scratch_;
            bufs.resize(misses.size());
            const int nm = (int) misses.size();
            if (nm >= 8 && io_threads_[0].joinable()) {
                {
                    std::lock_guard<std::mutex> lk(io_mtx_);
                    io_misses_ = misses.data();
                    io_bufs_   = bufs.data();
                    io_nm_     = nm;
                    io_next_.store(0, std::memory_order_relaxed);
                    io_active_ = IO_POOL_WORKERS;
                    ++io_gen_;
                }
                io_cv_go_.notify_all();
                for (;;) {
                    const int m = io_next_.fetch_add(1, std::memory_order_relaxed);
                    if (m >= nm) break;
                    const uint64_t off = data_start + misses[(size_t) m].row_id * (uint64_t) row_bytes;
                    if (!pread_exact(off, bufs[(size_t) m].data(), row_bytes))
                        std::memset(bufs[(size_t) m].data(), 0, row_bytes);
                }
                {
                    std::unique_lock<std::mutex> lk(io_mtx_);
                    io_cv_done_.wait(lk, [&] { return io_active_ == 0; });
                    io_misses_ = nullptr;
                    io_bufs_   = nullptr;
                    io_nm_     = 0;
                }
            } else {
                for (int m = 0; m < nm; ++m) {
                    const uint64_t off = data_start + misses[(size_t) m].row_id * (uint64_t) row_bytes;
                    if (!pread_exact(off, bufs[(size_t) m].data(), row_bytes))
                        std::memset(bufs[(size_t) m].data(), 0, row_bytes);
                }
            }
            for (int m = 0; m < nm; ++m) {
                CacheSlot & sl = cache_[slot_of(misses[(size_t) m].row_id)];
                sl.row_id = misses[(size_t) m].row_id;
                std::memcpy(sl.raw, bufs[(size_t) m].data(), row_bytes);
                dequant_128(bufs[(size_t) m].data(), out_n2048 + (size_t) misses[(size_t) m].out_idx * 128);
            }
        }
    }
};

} // namespace quma
