#pragma once
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Shared host-side Qwen4 PLE reader for the GFX11 CLI and DLL.
#include "quma_host.h"
#include "quma_format.h"
#include "quma_capi.h"
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <thread>
#include <vector>

struct QumaPleReader {
    static constexpr size_t CACHE_SIZE  = 262144;
    static constexpr size_t CACHE_MASK  = CACHE_SIZE - 1;
    static constexpr int    N_IO        = 16;     // QD=16 concurrent NVMe random-access reads
    static constexpr int    MAX_BATCH_N = 64;     // Supports up to N=64 causal prefill batches
    static constexpr int    MAX_REQS    = MAX_BATCH_N * 16;
    static constexpr int8_t KVALUES_IQ4NL[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };

    // Four GGML blocks, each containing a half scale and 32 weights.
    static constexpr size_t IQ4_BYTES = 4 * (2 + 16);
    static constexpr size_t Q8_BYTES  = 4 * (2 + 32);
    size_t row_bytes = IQ4_BYTES;
    const char * format_name() const { return row_bytes == Q8_BYTES ? "Q8_0" : "IQ4_NL"; }

    struct MissReq {
        int      out_idx;
        uint64_t row_id;
    };

    QumaReadHandle h_io[N_IO];
    uint64_t data_start = 0;
    uint64_t n_rows = 0;
    uint64_t file_size = 0;
    std::vector<uint64_t> tags;
    std::vector<uint8_t> cache;
    std::vector<MissReq> miss_reqs;
    std::vector<uint8_t> miss_bufs;

    std::thread workers[N_IO - 1];
    std::mutex mtx;
    std::condition_variable cv_start, cv_done;
    bool stop_pool = false;
    uint64_t job_gen = 0;
    int active_workers = 0;
    const MissReq * cur_misses = nullptr;
    uint8_t * cur_bufs = nullptr;
    int cur_n_miss = 0;
    std::atomic<int> cur_next{0};
    std::atomic<bool> io_failed{false};

    // Non-blocking background prefetch state (reuses worker pool without spawning extra threads)
    bool                 prefetch_in_flight = false;
    int                  prefetch_n_miss    = 0;
    std::vector<MissReq> prefetch_reqs;
    std::vector<uint8_t> prefetch_bufs;

    QumaPleReader() {
        for (int i = 0; i < N_IO; ++i) h_io[i] = QUMA_INVALID_READ_HANDLE;
    }

    void read_row(QumaReadHandle handle, uint64_t row, uint8_t * dst) {
        if (row >= n_rows || !quma_read_at(handle, dst, row_bytes, data_start + row * row_bytes))
            io_failed.store(true, std::memory_order_relaxed);
    }

    void worker_loop(int wid) {
        uint64_t seen_gen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_start.wait(lk, [&] { return stop_pool || job_gen != seen_gen; });
                if (stop_pool) return;
                seen_gen = job_gen;
            }
            for (;;) {
                int m = cur_next.fetch_add(1, std::memory_order_relaxed);
                if (m >= cur_n_miss) break;
                read_row(h_io[wid], cur_misses[m].row_id, cur_bufs + (size_t) m * Q8_BYTES);
            }
            {
                std::lock_guard<std::mutex> lk(mtx);
                if (--active_workers == 0) cv_done.notify_one();
            }
        }
    }

    QumaStatus open(const char * gguf_path, const QumaHeader & hdr, std::string & err_out) {
        close();
        QumaFilePath path;
        if (!path.assign(gguf_path)) {
            err_out = "PLE: invalid UTF-8 ple_path";
            return QUMA_ERR_INVALID_ARG;
        }
        FILE * fp = path.open_stream();
        if (!fp) {
            err_out = std::string("PLE: cannot open PLE GGUF: ") + gguf_path;
            return QUMA_ERR_IO;
        }
        if (quma_file_seek(fp, 0, SEEK_END) != 0) { std::fclose(fp); err_out = "PLE: seek failed"; return QUMA_ERR_IO; }
        int64_t fsz = quma_file_tell(fp);
        if (fsz < 32) { std::fclose(fp); err_out = "PLE: file too small"; return QUMA_ERR_INVALID_FORMAT; }
        file_size = (uint64_t) fsz;
        quma_file_seek(fp, 0, SEEK_SET);

        auto rd = [&](void * dst, size_t n) -> bool {
            return std::fread(dst, 1, n, fp) == n;
        };
        char magic[4];
        uint32_t ver = 0; uint64_t nt = 0, nkv = 0;
        if (!rd(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 ||
            !rd(&ver, 4) || !rd(&nt, 8) || !rd(&nkv, 8) || (ver != 2 && ver != 3) || nkv > 100000) {
            std::fclose(fp);
            err_out = "PLE: invalid GGUF header";
            return QUMA_ERR_INVALID_FORMAT;
        }
        if (nt != 1) {
            std::fclose(fp);
            err_out = "PLE: expected a single-tensor GGUF (got " + std::to_string(nt) + " tensors)";
            return QUMA_ERR_INVALID_FORMAT;
        }
        auto skip_str = [&]() -> bool {
            uint64_t l = 0;
            if (!rd(&l, 8) || l > (16ULL * 1024 * 1024)) return false;
            int64_t cur_pos = quma_file_tell(fp);
            if (cur_pos < 0 || (uint64_t) cur_pos > file_size || l > file_size - (uint64_t) cur_pos) return false;
            return quma_file_seek(fp, (int64_t) l, SEEK_CUR) == 0;
        };
        auto skip_val = [&](auto & self, uint32_t vt, int depth) -> bool {
            static const int sz[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
            if (depth > 8) return false;
            if (vt == 8) return skip_str();
            if (vt == 9) {
                uint32_t et = 0; uint64_t n = 0;
                if (!rd(&et, 4) || !rd(&n, 8)) return false;
                int64_t cur_pos = quma_file_tell(fp);
                if (cur_pos < 0 || (uint64_t) cur_pos > file_size) return false;
                const uint64_t rem = file_size - (uint64_t) cur_pos;
                if (et < 13 && sz[et] > 0) {
                    if (n > rem / (uint64_t) sz[et]) return false;
                    return quma_file_seek(fp, (int64_t)(n * (uint64_t) sz[et]), SEEK_CUR) == 0;
                }
                if (n > rem) return false;
                for (uint64_t i = 0; i < n; ++i) if (!self(self, et, depth + 1)) return false;
                return true;
            }
            if (vt < 13) return quma_file_seek(fp, sz[vt], SEEK_CUR) == 0;
            return false;
        };
        uint32_t alignment = 32;
        for (uint64_t i = 0; i < nkv; ++i) {
            uint64_t len = 0;
            if (!rd(&len, 8) || len > (16ULL * 1024 * 1024)) {
                std::fclose(fp);
                err_out = "PLE: invalid GGUF key";
                return QUMA_ERR_INVALID_FORMAT;
            }
            bool is_alignment = false;
            if (len == 17) {
                char key[17];
                if (!rd(key, sizeof(key))) {
                    std::fclose(fp);
                    err_out = "PLE: invalid GGUF key";
                    return QUMA_ERR_INVALID_FORMAT;
                }
                is_alignment = (std::memcmp(key, "general.alignment", 17) == 0);
            } else {
                int64_t cur_pos = quma_file_tell(fp);
                if (cur_pos < 0 || (uint64_t) cur_pos > file_size || len > file_size - (uint64_t) cur_pos ||
                    quma_file_seek(fp, (int64_t) len, SEEK_CUR) != 0) {
                    std::fclose(fp);
                    err_out = "PLE: invalid GGUF key";
                    return QUMA_ERR_INVALID_FORMAT;
                }
            }
            uint32_t vt = 0;
            if (!rd(&vt, 4)) {
                std::fclose(fp);
                err_out = "PLE: invalid GGUF key";
                return QUMA_ERR_INVALID_FORMAT;
            }
            if (is_alignment) {
                if (vt != 4 || !rd(&alignment, 4) || !alignment || (alignment & (alignment - 1))) {
                    std::fclose(fp);
                    err_out = "PLE: invalid GGUF alignment";
                    return QUMA_ERR_INVALID_FORMAT;
                }
            } else if (!skip_val(skip_val, vt, 0)) {
                std::fclose(fp);
                err_out = "PLE: malformed GGUF KV section";
                return QUMA_ERR_INVALID_FORMAT;
            }
        }
        uint64_t t_off = 0;
        {
            constexpr char tensor[] = "per_layer_token_embd.weight";
            char name[sizeof(tensor) - 1];
            uint64_t len = 0;
            uint32_t nd = 0;
            if (!rd(&len, 8) || len != sizeof(name) || !rd(name, sizeof(name)) ||
                std::memcmp(name, tensor, sizeof(name)) || !rd(&nd, 4) || nd < 2 || nd > 4) {
                std::fclose(fp);
                err_out = "PLE: expected a 2D..4D per_layer_token_embd.weight tensor";
                return QUMA_ERR_INVALID_FORMAT;
            }
            uint64_t dims[4] = {1,1,1,1};
            for (uint32_t d = 0; d < nd; ++d) {
                if (!rd(&dims[d], 8)) { std::fclose(fp); err_out = "PLE: truncated dims"; return QUMA_ERR_INVALID_FORMAT; }
            }
            uint32_t tt = 0; uint64_t off = 0;
            if (!rd(&tt, 4) || !rd(&off, 8)) { std::fclose(fp); err_out = "PLE: truncated tensor entry"; return QUMA_ERR_INVALID_FORMAT; }
            if (dims[0] != 128 || dims[2] != 1 || dims[3] != 1) {
                std::fclose(fp);
                err_out = "PLE: expected per_layer_token_embd.weight with shape [128, rows(, 1, 1)]";
                return QUMA_ERR_INVALID_FORMAT;
            }
            if (tt != 20 && tt != 8) {
                std::fclose(fp);
                err_out = "PLE: unsupported tensor quantization type " + std::to_string(tt) + " (expected IQ4_NL=20 or Q8_0=8)";
                return QUMA_ERR_UNSUPPORTED;
            }
            row_bytes = tt == 8 ? Q8_BYTES : IQ4_BYTES;
            n_rows = dims[1];
            t_off = off;
        }
        int64_t pos = quma_file_tell(fp);
        std::fclose(fp);
        if (pos < 0 || n_rows == 0) {
            err_out = "PLE: empty PLE tensor table";
            return QUMA_ERR_INVALID_FORMAT;
        }
        const uint64_t mask = alignment - 1;
        const uint64_t base = ((uint64_t) pos + mask) & ~mask;
        if (base > file_size || t_off > file_size - base ||
            n_rows > (file_size - base - t_off) / row_bytes) {
            err_out = "PLE: truncated tensor data";
            return QUMA_ERR_INVALID_FORMAT;
        }

        data_start = base + t_off;
        for (int g = 0; g < 16; ++g) {
            if (!hdr.ple_vocab_sizes[g] ||
                (uint64_t) hdr.ple_offsets[g] > n_rows ||
                (uint64_t) hdr.ple_vocab_sizes[g] > n_rows - (uint64_t) hdr.ple_offsets[g]) {
                err_out = "PLE: hash range exceeds GGUF rows";
                return QUMA_ERR_INVALID_FORMAT;
            }
        }

        for (int i = 0; i < N_IO; ++i) {
            h_io[i] = path.open_random();
            if (h_io[i] == QUMA_INVALID_READ_HANDLE) {
                close();
                err_out = "PLE: failed to open parallel read handles";
                return QUMA_ERR_IO;
            }
        }
        tags.assign(CACHE_SIZE, ~0ULL);
        cache.resize(CACHE_SIZE * row_bytes);
        miss_reqs.resize(MAX_REQS);
        miss_bufs.resize((size_t) MAX_REQS * Q8_BYTES);
        prefetch_reqs.resize(MAX_REQS);
        prefetch_bufs.resize((size_t) MAX_REQS * Q8_BYTES);
        stop_pool = false;
        job_gen = 0;
        for (int i = 0; i < N_IO - 1; ++i) {
            workers[i] = std::thread(&QumaPleReader::worker_loop, this, i + 1);
        }
        return QUMA_OK;
    }

    void close() {
        wait_prefetch();
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop_pool = true;
        }
        cv_start.notify_all();
        for (int i = 0; i < N_IO - 1; ++i) {
            if (workers[i].joinable()) workers[i].join();
        }
        for (int i = 0; i < N_IO; ++i) {
            if (h_io[i] != QUMA_INVALID_READ_HANDLE) { quma_close_read_handle(h_io[i]); h_io[i] = QUMA_INVALID_READ_HANDLE; }
        }
        cache.clear();
        tags.clear();
        miss_reqs.clear();
        miss_bufs.clear();
        prefetch_reqs.clear();
        prefetch_bufs.clear();
        n_rows = 0;
        data_start = 0;
        file_size = 0;
    }
    ~QumaPleReader() { close(); }

    static inline size_t slot_of(uint64_t row) {
        return (size_t)((row * 11400714819323198485ULL) >> 46) & CACHE_MASK;
    }

    static inline void dequant_iq4nl_128(const uint8_t * blk_buf, float * dst) {
        quma_dequant_iq4nl_128(blk_buf, dst, KVALUES_IQ4NL);
    }

    inline void unpack(const uint8_t * src, float * dst) const {
        if (row_bytes == IQ4_BYTES) {
            dequant_iq4nl_128(src, dst);
            return;
        }
        for (int b = 0; b < 4; ++b, src += 34) {
            const float scale = fp16_bits_to_f32(uint16_t(src[0]) | (uint16_t(src[1]) << 8));
            for (int j = 0; j < 32; ++j)
                dst[b * 32 + j] = scale * static_cast<int8_t>(src[2 + j]);
        }
    }

    void wait_prefetch() {
        if (!prefetch_in_flight) return;
        {
            std::unique_lock<std::mutex> lk(mtx);
            cv_done.wait(lk, [&] { return active_workers == 0; });
        }
        prefetch_in_flight = false;
        if (!io_failed.load(std::memory_order_relaxed)) {
            for (int m = 0; m < prefetch_n_miss; ++m) {
                const uint8_t * row_ptr = prefetch_bufs.data() + (size_t) m * Q8_BYTES;
                const size_t slot = slot_of(prefetch_reqs[m].row_id);
                tags[slot] = prefetch_reqs[m].row_id;
                std::memcpy(cache.data() + slot * row_bytes, row_ptr, row_bytes);
            }
        }
        prefetch_n_miss = 0;
    }

    // Launch sequential-batch PLE misses asynchronously on the existing I/O worker pool
    // so NVMe reads overlap GPU execution (prefill chunk k+1 behind chunk k, or anchor behind draft).
    void prefetch_batch_async(const QumaHeader & hdr, const int32_t * tokens, int N, int32_t p2, int32_t p1) {
        if (h_io[0] == QUMA_INVALID_READ_HANDLE || !tokens || N <= 0) return;
        if (N > MAX_BATCH_N) N = MAX_BATCH_N;
        wait_prefetch();
        if ((int) prefetch_reqs.size() < MAX_REQS) return;
        const int64_t eos = (int64_t) hdr.ple_eos_id;
        int32_t seq_p2 = p2, seq_p1 = p1;
        int n_miss = 0;
        for (int t = 0; t < N; ++t) {
            const int32_t tok = tokens[t];
            const int32_t prev[2] = { seq_p2, seq_p1 };
            seq_p2 = seq_p1;
            seq_p1 = tok;
            uint64_t mixed = (uint64_t)(int64_t) tok * hdr.ple_multipliers[0];
            bool cut = false;
            for (int s = 1; s < 3; ++s) {
                int32_t pt = cut ? -1 : prev[2 - s];
                cut = cut || (pt < 0) || (pt == (int32_t) eos);
                mixed ^= (uint64_t)(cut ? eos : (int64_t) pt) * hdr.ple_multipliers[s];
                const int base = (s - 1) * 8;
                for (int g = 0; g < 8; ++g) {
                    const uint64_t r = (uint64_t)(mixed % hdr.ple_vocab_sizes[base + g] + hdr.ple_offsets[base + g]);
                    if (tags[slot_of(r)] != r) {
                        prefetch_reqs[n_miss++] = { t * 16 + base + g, r };
                    }
                }
            }
        }
        if (n_miss == 0) return;
        io_failed.store(false, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mtx);
            cur_misses = prefetch_reqs.data();
            cur_bufs   = prefetch_bufs.data();
            cur_n_miss = n_miss;
            cur_next.store(0, std::memory_order_relaxed);
            active_workers = N_IO - 1;
            ++job_gen;
        }
        prefetch_n_miss    = n_miss;
        prefetch_in_flight = true;
        cv_start.notify_all();
    }

    // Launch anchor-token PLE misses asynchronously on the existing I/O worker pool
    // so NVMe reads overlap both GPU draft execution and CPU selector evaluation.
    void prefetch_one_async(const QumaHeader & hdr, int32_t tok, int32_t p2, int32_t p1) {
        prefetch_batch_async(hdr, &tok, 1, p2, p1);
    }

    void prefetch_one(const QumaHeader & hdr, int32_t tok, int32_t p2, int32_t p1) {
        if (h_io[0] == QUMA_INVALID_READ_HANDLE) return;
        float dummy[2048];
        read_batch_ple(hdr, &tok, 1, p2, p1, dummy, nullptr);
    }

    bool read_batch_ple(const QumaHeader & hdr, const int32_t * tokens, int N,
                        int32_t p2, int32_t p1, float * out_n2048, const int32_t * parent = nullptr) {
        wait_prefetch();
        if (N <= 0 || N > MAX_BATCH_N) return false;
        if (h_io[0] == QUMA_INVALID_READ_HANDLE) { std::memset(out_n2048, 0, (size_t) N * 2048 * 4); return true; }
        MissReq * misses = miss_reqs.data();
        uint8_t * bufs   = miss_bufs.data();
        int n_miss = 0;

        const int64_t eos = (int64_t) hdr.ple_eos_id;
        int32_t seq_p2 = p2, seq_p1 = p1;
        for (int t = 0; t < N; ++t) {
            int32_t tok = tokens[t];
            int32_t prev[2];
            if (!parent) {
                prev[0] = seq_p2; prev[1] = seq_p1;
                seq_p2 = seq_p1; seq_p1 = tok;
            } else {
                int pi1 = parent[t];
                int pi2 = (pi1 >= 0) ? parent[pi1] : -1;
                prev[1] = (pi1 >= 0) ? tokens[pi1] : p1;
                prev[0] = (pi2 >= 0) ? tokens[pi2] : ((pi1 >= 0) ? p1 : p2);
            }
            uint64_t mixed = (uint64_t)(int64_t) tok * hdr.ple_multipliers[0];
            bool cut = false;
            for (int s = 1; s < 3; ++s) {
                int32_t pt = cut ? -1 : prev[2 - s];
                cut = cut || (pt < 0) || (pt == (int32_t) eos);
                mixed ^= (uint64_t)(cut ? eos : (int64_t) pt) * hdr.ple_multipliers[s];
                int base = (s - 1) * 8;
                for (int g = 0; g < 8; ++g) {
                    uint64_t r = (uint64_t)(mixed % hdr.ple_vocab_sizes[base + g] + hdr.ple_offsets[base + g]);
                    int idx = t * 16 + base + g;
                    const size_t slot = slot_of(r);
                    if (tags[slot] == r) {
                        unpack(cache.data() + slot * row_bytes, out_n2048 + (size_t) idx * 128);
                    } else {
                        misses[n_miss++] = { idx, r };
                    }
                }
            }
        }

        if (n_miss > 0) {
            io_failed.store(false, std::memory_order_relaxed);
            if (n_miss >= 6) {
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    cur_misses = misses;
                    cur_bufs   = bufs;
                    cur_n_miss = n_miss;
                    cur_next.store(0, std::memory_order_relaxed);
                    active_workers = N_IO - 1;
                    ++job_gen;
                }
                cv_start.notify_all();
                for (;;) {
                    int m = cur_next.fetch_add(1, std::memory_order_relaxed);
                    if (m >= n_miss) break;
                    read_row(h_io[0], misses[m].row_id, bufs + (size_t) m * Q8_BYTES);
                }
                {
                    std::unique_lock<std::mutex> lk(mtx);
                    cv_done.wait(lk, [&] { return active_workers == 0; });
                }
            } else {
                for (int m = 0; m < n_miss; ++m) {
                    read_row(h_io[0], misses[m].row_id, bufs + (size_t) m * Q8_BYTES);
                }
            }
            // A prefetch may be retried. Never cache zeros on an I/O error.
            if (io_failed.load(std::memory_order_relaxed)) return false;
            for (int m = 0; m < n_miss; ++m) {
                const uint8_t * row_ptr = bufs + (size_t) m * Q8_BYTES;
                const size_t slot = slot_of(misses[m].row_id);
                tags[slot] = misses[m].row_id;
                std::memcpy(cache.data() + slot * row_bytes, row_ptr, row_bytes);
                unpack(row_ptr, out_n2048 + (size_t) misses[m].out_idx * 128);
            }
        }
        return true;
    }
};
