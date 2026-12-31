#pragma once
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-Xe2 -- Streaming 128 MiB Staging Weight Loader, Load-Time Xe2 SoA/VNNI Packers,
//            Zero-VRAM CPU MapViewOfFile (tok_embd + DFlash2 selector), and
//            QD=16 Win32 OVERLAPPED Async IQ4_NL PLE Reader
//   - Peak load-time host staging <= 128 MiB, 0 extra GPU VRAM, 0 disk re-conversion!
//   - Dense + lm_head (.qz4 W4A8_G32): load-time 16-lane SoA transpose + [0,4,1,5,2,6,3,7]
//     nibble de-interleave -> [M/16][K/32][4][16] u32 (block_read4) + sequential X_q8
//   - Small F16 GEMMs (router, gdn_ba, DF2 conv_proj/sel_hidden): VNNI-FP16 [M/16][K/16][8][16] u32
//     (hc_*_inject [4,8192] kept row-major F16 for fused hc_norm!)
//   - MoE 4A (5.156 GiB) & Base-5 LUT125 (3.203 GiB): raw untouched .qz4 bytes in per-layer slabs
//   - DFlash2 (Q8_0 GGUF / Q4_0 GGUF / BF16 Safetensors): packs directly into Xe2 DPAS
//     [M/16][K/32][8][16] u32 (W8A8) or [M/16][K/32][4][16] u32 (W4A8) in 3 <= 128 MiB slabs

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "quma_xe2_types.h"
#include "xe2_runtime.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <chrono>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>

// ============================================================================
// 1. Pure CPU Load-Time Layout Transforms (Bit-Exact, Multi-Threaded, Unit-Testable)
// ============================================================================

// De-interleave 8 nibbles in a uint32: [n0,n1,n2,n3,n4,n5,n6,n7] -> [n0,n4,n1,n5,n2,n6,n3,n7]
//   Result: (out & 0x0F0F0F0Fu) == bytes(n0, n1, n2, n3)  -> k = 0..3
//           ((out>>4) & 0x0F0F0F0Fu) == bytes(n4, n5, n6, n7) -> k = 4..7
// Matches unified sequential X_q8 [k=0..31] for BOTH DP4A and XMX DPAS!
static inline uint32_t xe2_deinterleave_nibbles_u32(uint32_t w) {
    const uint32_t n0 = (w >>  0) & 0xFu;
    const uint32_t n1 = (w >>  4) & 0xFu;
    const uint32_t n2 = (w >>  8) & 0xFu;
    const uint32_t n3 = (w >> 12) & 0xFu;
    const uint32_t n4 = (w >> 16) & 0xFu;
    const uint32_t n5 = (w >> 20) & 0xFu;
    const uint32_t n6 = (w >> 24) & 0xFu;
    const uint32_t n7 = (w >> 28) & 0xFu;
    return  n0        | (n4 <<  4) |
           (n1 <<  8) | (n5 << 12) |
           (n2 << 16) | (n6 << 20) |
           (n3 << 24) | (n7 << 28);
}

// Transpose n_blk32 raw .qz4 4-bit G32 SoA blocks:
//   src_qs: [n_blk32][K_g][32 lanes][4 u32] (linear nibbles k=0..31)
//   src_sc: [n_blk32][K_g][32 lanes] u16
// Into 2*n_blk32 Xe2 16-lane SoA blocks:
//   dst_qs: [2*n_blk32][K_g][4 u32][16 lanes] u32
//     xor_sign == true  (dtype=11 W4A8): ^ 0x88888888u -> native i8_i4 signed [-8..+7]
//     xor_sign == false (dtype=23 LM4):  raw linear [0..15] indices -> SLM s_lm4[256]
//   dst_sc: [2*n_blk32][K_g][16 lanes] u16
static inline void xe2_transpose_qz4_w4a8_blk32_range(
        const uint32_t * src_qs,
        const uint16_t * src_sc,
        uint32_t       * dst_qs,
        uint16_t       * dst_sc,
        int              n_blk32,
        int              K_g,
        int              n_threads = 8,
        bool             xor_sign  = true) {
    const uint32_t xmask = xor_sign ? 0x88888888u : 0u;
    auto worker = [&](int b0, int b1) {
        for (int b32 = b0; b32 < b1; ++b32) {
            const uint32_t * sq = src_qs + (size_t) b32 * K_g * 128ULL;
            const uint16_t * ss = src_sc + (size_t) b32 * K_g * 32ULL;
            for (int h = 0; h < 2; ++h) {
                const int b16 = b32 * 2 + h;
                uint32_t * dq = dst_qs + (size_t) b16 * K_g * 64ULL;
                uint16_t * ds = dst_sc + (size_t) b16 * K_g * 16ULL;
                for (int g = 0; g < K_g; ++g) {
                    const uint32_t * sq_g = sq + (size_t) g * 128ULL + (size_t)(h * 16) * 4ULL;
                    const uint16_t * ss_g = ss + (size_t) g * 32ULL  + (size_t)(h * 16);
                    uint32_t       * dq_g = dq + (size_t) g * 64ULL;
                    uint16_t       * ds_g = ds + (size_t) g * 16ULL;
                    for (int lane = 0; lane < 16; ++lane) {
                        ds_g[lane] = ss_g[lane];
                        const uint32_t * lw = sq_g + lane * 4;
                        dq_g[0 * 16 + lane] = lw[0] ^ xmask;
                        dq_g[1 * 16 + lane] = lw[1] ^ xmask;
                        dq_g[2 * 16 + lane] = lw[2] ^ xmask;
                        dq_g[3 * 16 + lane] = lw[3] ^ xmask;
                    }
                }
            }
        }
    };
    const int nt = (n_blk32 >= 16 && n_threads > 1) ? std::min(n_threads, 8) : 1;
    if (nt == 1) { worker(0, n_blk32); return; }
    std::thread th[8];
    const int chunk = (n_blk32 + nt - 1) / nt;
    for (int t = 0; t < nt; ++t) {
        int b0 = t * chunk;
        int b1 = std::min(n_blk32, b0 + chunk);
        if (b0 < b1) th[t] = std::thread(worker, b0, b1);
    }
    for (int t = 0; t < nt; ++t) if (th[t].joinable()) th[t].join();
}

// Pack row-major FP16 [M, K] (M % 16 == 0, K % 16 == 0) -> Xe2 DPAS VNNI-FP16 [M/16][K/16][8][16] u32
//   Matches intel_sub_group_block_read8 -> intel_sub_group_f16_f16_matrix_mad_k16 (#182: 100.4-102.1 GB/s)!
static inline void xe2_pack_f16_to_vnni16(const uint16_t * src, uint32_t * dst, int M, int K) {
    const int M16 = M >> 4;
    const int K16 = K >> 4;
    for (int b16 = 0; b16 < M16; ++b16) {
        for (int kg = 0; kg < K16; ++kg) {
            uint32_t * d_blk = dst + ((size_t) b16 * K16 + kg) * 128ULL;
            for (int lane = 0; lane < 16; ++lane) {
                const uint16_t * row = src + (size_t)(b16 * 16 + lane) * K + kg * 16;
                for (int s = 0; s < 8; ++s) {
                    d_blk[s * 16 + lane] = (uint32_t) row[2 * s] | ((uint32_t) row[2 * s + 1] << 16);
                }
            }
        }
    }
}

static inline void xe2_convert_bf16_to_vnni16(const uint16_t * src_bf16, uint32_t * dst, int M, int K) {
    const int M16 = M >> 4;
    const int K16 = K >> 4;
    for (int b16 = 0; b16 < M16; ++b16) {
        for (int kg = 0; kg < K16; ++kg) {
            uint32_t * d_blk = dst + ((size_t) b16 * K16 + kg) * 128ULL;
            for (int lane = 0; lane < 16; ++lane) {
                const uint16_t * row = src_bf16 + (size_t)(b16 * 16 + lane) * K + kg * 16;
                for (int s = 0; s < 8; ++s) {
                    const uint16_t h0 = xe2_f32_to_fp16(xe2_bf16_to_f32(row[2 * s]));
                    const uint16_t h1 = xe2_f32_to_fp16(xe2_bf16_to_f32(row[2 * s + 1]));
                    d_blk[s * 16 + lane] = (uint32_t) h0 | ((uint32_t) h1 << 16);
                }
            }
        }
    }
}

static inline void xe2_dequant_q8_0_to_vnni16(const uint8_t * src_q8, uint32_t * dst, int M, int K) {
    const int K_g = K >> 5;
    std::vector<uint16_t> tmp_f16((size_t) M * K);
    for (int r = 0; r < M; ++r) {
        for (int g = 0; g < K_g; ++g) {
            const uint8_t * bp = src_q8 + ((size_t) r * K_g + g) * 34ULL;
            const float     d  = xe2_fp16_to_f32((uint16_t) bp[0] | ((uint16_t) bp[1] << 8));
            const int8_t  * qs = (const int8_t *)(bp + 2);
            for (int j = 0; j < 32; ++j) {
                tmp_f16[(size_t) r * K + g * 32 + j] = xe2_f32_to_fp16(d * (float) qs[j]);
            }
        }
    }
    xe2_pack_f16_to_vnni16(tmp_f16.data(), dst, M, K);
}

// Pack Q8_0 GGUF rows directly into Xe2 DPAS W8A8_G32 [M_tot/16][K/32][8][16] u32 + [M_tot/16][K/32][16] f16!
//   Matches intel_sub_group_block_read8 -> intel_sub_group_i8_i8_matrix_mad_k32 (#182: 98.2-100.1 GB/s, 0 err)!
static inline void xe2_pack_q8_0_rows_to_xe2_w8a8(
        const uint8_t * src, int M_src, int K,
        uint8_t       * dst_base, int M_tot, int row_dst_off,
        uint64_t      & out_sc_off) {
    const int    K_g  = K >> 5;
    const size_t qs_b = (size_t) M_tot * K; // 1 B/wt
    out_sc_off        = qs_b;
    uint32_t * dst_qs = (uint32_t *) dst_base;
    uint16_t * dst_sc = (uint16_t *)(dst_base + qs_b);

    for (int r = 0; r < M_src; ++r) {
        const int rd   = row_dst_off + r;
        const int b16  = rd >> 4;
        const int lane = rd & 15;
        const uint8_t * row_src = src + (size_t) r * K_g * 34ULL;
        for (int g = 0; g < K_g; ++g) {
            const uint8_t * bp = row_src + (size_t) g * 34ULL;
            dst_sc[((size_t) b16 * K_g + g) * 16ULL + lane] = (uint16_t) bp[0] | ((uint16_t) bp[1] << 8);
            uint32_t w[8];
            std::memcpy(w, bp + 2, 32);
            uint32_t * dq = dst_qs + ((size_t) b16 * K_g + g) * 128ULL;
            for (int s = 0; s < 8; ++s) dq[s * 16 + lane] = w[s];
        }
    }
}

// Pack native BF16 rows -> Xe2 DPAS W8A8_G32 [M_tot/16][K/32][8][16] u32 + [M_tot/16][K/32][16] f16 (45.4 dB SQNR!)
static inline void xe2_pack_bf16_rows_to_xe2_w8a8(
        const uint16_t * src, int M_src, int K,
        uint8_t        * dst_base, int M_tot, int row_dst_off,
        uint64_t       & out_sc_off) {
    const int    K_g  = K >> 5;
    const size_t qs_b = (size_t) M_tot * K;
    out_sc_off        = qs_b;
    uint32_t * dst_qs = (uint32_t *) dst_base;
    uint16_t * dst_sc = (uint16_t *)(dst_base + qs_b);

    auto worker = [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const int rd   = row_dst_off + r;
            const int b16  = rd >> 4;
            const int lane = rd & 15;
            const uint16_t * row_src = src + (size_t) r * K;
            for (int g = 0; g < K_g; ++g) {
                float fv[32];
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    const float v  = xe2_bf16_to_f32(row_src[g * 32 + j]);
                    fv[j] = v;
                    const float av = std::fabs(v);
                    if (av > amax) amax = av;
                }
                const uint16_t dh    = xe2_f32_to_fp16(amax / 127.0f);
                const float    d_eff = xe2_fp16_to_f32(dh);
                const float    isc   = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
                dst_sc[((size_t) b16 * K_g + g) * 16ULL + lane] = dh;

                uint8_t q8[32];
                for (int j = 0; j < 32; ++j) {
                    int qi = (int) std::nearbyintf(fv[j] * isc);
                    if (qi < -127) qi = -127;
                    if (qi >  127) qi =  127;
                    q8[j] = (uint8_t)(int8_t) qi;
                }
                uint32_t w[8];
                std::memcpy(w, q8, 32);
                uint32_t * dq = dst_qs + ((size_t) b16 * K_g + g) * 128ULL;
                for (int s = 0; s < 8; ++s) dq[s * 16 + lane] = w[s];
            }
        }
    };
    const int n_thr = (M_src >= 512) ? 8 : 1;
    if (n_thr == 1) { worker(0, M_src); return; }
    std::thread th[8];
    const int chunk = (M_src + n_thr - 1) / n_thr;
    for (int t = 0; t < n_thr; ++t) {
        int r0 = t * chunk, r1 = std::min(M_src, r0 + chunk);
        if (r0 < r1) th[t] = std::thread(worker, r0, r1);
    }
    for (int t = 0; t < n_thr; ++t) if (th[t].joinable()) th[t].join();
}

// Pack Q4_0 GGUF rows directly into Xe2 W4A8_G32 [M_tot/16][K/32][4][16] u32 (de-interleaved) + [M_tot/16][K/32][16] f16!
static inline void xe2_pack_q4_0_rows_to_xe2_w4a8(
        const uint8_t * src, int M_src, int K,
        uint8_t       * dst_base, int M_tot, int row_dst_off,
        uint64_t      & out_sc_off) {
    const int    K_g  = K >> 5;
    const size_t qs_b = (size_t) M_tot * K / 2;
    out_sc_off        = qs_b;
    uint32_t * dst_qs = (uint32_t *) dst_base;
    uint16_t * dst_sc = (uint16_t *)(dst_base + qs_b);

    for (int r = 0; r < M_src; ++r) {
        const int rd   = row_dst_off + r;
        const int b16  = rd >> 4;
        const int lane = rd & 15;
        const uint8_t * row_src = src + (size_t) r * K_g * 18ULL;
        for (int g = 0; g < K_g; ++g) {
            const uint8_t * bp = row_src + (size_t) g * 18ULL;
            dst_sc[((size_t) b16 * K_g + g) * 16ULL + lane] = (uint16_t) bp[0] | ((uint16_t) bp[1] << 8);
            const uint8_t * qs = bp + 2;
            uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
            for (int b = 0; b < 8; ++b) {
                w0 |= ((uint32_t)(qs[b]     & 0x0Fu)) << (b * 4);
                w1 |= ((uint32_t)(qs[b + 8] & 0x0Fu)) << (b * 4);
                w2 |= ((uint32_t)(qs[b]     >> 4   )) << (b * 4);
                w3 |= ((uint32_t)(qs[b + 8] >> 4   )) << (b * 4);
            }
            uint32_t * dq = dst_qs + ((size_t) b16 * K_g + g) * 64ULL;
            dq[0 * 16 + lane] = w0 ^ 0x88888888u;
            dq[1 * 16 + lane] = w1 ^ 0x88888888u;
            dq[2 * 16 + lane] = w2 ^ 0x88888888u;
            dq[3 * 16 + lane] = w3 ^ 0x88888888u;
        }
    }
}

// ============================================================================
// 2. Zero-VRAM CPU Read-Only MapViewOfFile Slice (tok_embd + DFlash2 selector)
// ============================================================================
struct Xe2MmapSlice {
    HANDLE          h_file   = INVALID_HANDLE_VALUE;
    HANDLE          h_map    = nullptr;
    const void    * view     = nullptr;
    const uint8_t * data     = nullptr;
    size_t          size     = 0;
    uint64_t        file_sz  = 0;

    bool map_slice(const char * path, uint64_t offset, size_t length) {
        close();
        h_file = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr,
                             OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h_file == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER fsz{};
        if (!GetFileSizeEx(h_file, &fsz)) { close(); return false; }
        file_sz = (uint64_t) fsz.QuadPart;
        if (length == 0) {
            if (offset > file_sz) { close(); return false; }
            length = (size_t)(file_sz - offset);
        }
        if (offset + length > file_sz) { close(); return false; }

        h_map = CreateFileMappingA(h_file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!h_map) { close(); return false; }

        const uint64_t gran      = 65536ULL;
        const uint64_t map_off   = offset & ~(gran - 1ULL);
        const uint64_t map_delta = offset - map_off;
        const size_t   map_bytes = (size_t) map_delta + length;
        view = MapViewOfFile(h_map, FILE_MAP_READ,
                             (DWORD)(map_off >> 32), (DWORD)(map_off & 0xFFFFFFFFu), map_bytes);
        if (!view) { close(); return false; }
        data = (const uint8_t *) view + map_delta;
        size = length;
        return true;
    }

    bool map_whole(const char * path) { return map_slice(path, 0, 0); }

    void close() {
        if (view)  { UnmapViewOfFile(view); view = nullptr; }
        if (h_map) { CloseHandle(h_map); h_map = nullptr; }
        if (h_file != INVALID_HANDLE_VALUE) { CloseHandle(h_file); h_file = INVALID_HANDLE_VALUE; }
        data    = nullptr;
        size    = 0;
        file_sz = 0;
    }

    ~Xe2MmapSlice() { close(); }
};

// ============================================================================
// 3. QD=16 Win32 OVERLAPPED Async IQ4_NL PLE Table Reader (256K-Slot RAM Cache)
//    - 0 GPU VRAM, 20 MiB RAM cache, 16 concurrent random-access NVMe handles!
// ============================================================================
struct Xe2PleReader {
    static constexpr size_t CACHE_SIZE = 262144; // 20 MiB direct-mapped RAM cache
    static constexpr size_t CACHE_MASK = CACHE_SIZE - 1;
    static constexpr int    N_IO       = 16;     // QD=16 concurrent NVMe random-access reads
    static constexpr int8_t KVALUES_IQ4NL[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };

    struct CacheSlot {
        uint64_t row_id = ~0ULL;
        uint8_t  raw[72];
    };
    struct MissReq {
        int      out_idx;
        uint64_t row_id;
    };

    HANDLE h_io[N_IO];
    uint64_t data_start = 0;
    uint64_t n_rows     = 0;
    std::vector<CacheSlot> cache;
    std::vector<MissReq>   miss_reqs_buf;
    std::vector<uint64_t>  uniq_rows_buf;
    std::vector<uint8_t>   miss_data_buf;

    std::thread workers[N_IO - 1];
    std::mutex mtx;
    std::condition_variable cv_start, cv_done;
    bool stop_pool = false;
    uint64_t job_gen = 0;
    int active_workers = 0;
    const uint64_t * cur_uniq_rows = nullptr;
    uint8_t * cur_bufs = nullptr;
    int cur_n_miss = 0;
    std::atomic<int> cur_next{0};

    Xe2PleReader() {
        for (int i = 0; i < N_IO; ++i) h_io[i] = INVALID_HANDLE_VALUE;
    }

    static inline bool pread72(HANDLE h, uint64_t off, uint8_t * dst) {
        OVERLAPPED ov{};
        ov.Offset     = (DWORD)(off & 0xFFFFFFFFu);
        ov.OffsetHigh = (DWORD)(off >> 32);
        DWORD br = 0;
        return ReadFile(h, dst, 72, &br, &ov) && br == 72;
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
                const int m = cur_next.fetch_add(1, std::memory_order_relaxed);
                if (m >= cur_n_miss) break;
                const uint64_t off = data_start + cur_uniq_rows[m] * 72ULL;
                uint8_t * dst = cur_bufs + (size_t) m * 72ULL;
                if (!pread72(h_io[wid], off, dst)) std::memset(dst, 0, 72);
            }
            {
                std::lock_guard<std::mutex> lk(mtx);
                if (--active_workers == 0) cv_done.notify_one();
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
        if (std::fread(magic, 1, 4, fp) != 4 || std::memcmp(magic, "GGUF", 4) != 0) {
            std::fclose(fp);
            return false;
        }
        std::fread(&ver, 4, 1, fp);
        std::fread(&nt,  8, 1, fp);
        std::fread(&nkv, 8, 1, fp);
        auto skip_str = [&]() {
            uint64_t l = 0; std::fread(&l, 8, 1, fp);
            _fseeki64(fp, (int64_t) l, SEEK_CUR);
        };
        auto skip_val = [&](auto & self, uint32_t vt) -> void {
            static const int sz[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
            if (vt == 8) { skip_str(); return; }
            if (vt == 9) {
                uint32_t et = 0; uint64_t n = 0;
                std::fread(&et, 4, 1, fp); std::fread(&n, 8, 1, fp);
                if (et < 13 && sz[et] > 0) _fseeki64(fp, (int64_t)(n * (uint64_t) sz[et]), SEEK_CUR);
                else for (uint64_t i = 0; i < n; ++i) self(self, et);
                return;
            }
            if (vt < 13) _fseeki64(fp, sz[vt], SEEK_CUR);
        };
        for (uint64_t i = 0; i < nkv; ++i) {
            skip_str();
            uint32_t vt = 0; std::fread(&vt, 4, 1, fp);
            skip_val(skip_val, vt);
        }
        uint64_t t_off = 0;
        for (uint64_t i = 0; i < nt; ++i) {
            skip_str();
            uint32_t nd = 0; std::fread(&nd, 4, 1, fp);
            uint64_t dims[4] = {1,1,1,1};
            for (uint32_t d = 0; d < nd; ++d) std::fread(&dims[d], 8, 1, fp);
            uint32_t tt = 0; uint64_t off = 0;
            std::fread(&tt, 4, 1, fp); std::fread(&off, 8, 1, fp);
            if (i == 0) { n_rows = dims[1]; t_off = off; }
        }
        const int64_t pos = _ftelli64(fp);
        std::fclose(fp);
        data_start = (((uint64_t) pos + 31ULL) & ~31ULL) + t_off;

        for (int i = 0; i < N_IO; ++i) {
            h_io[i] = CreateFileA(gguf_path, GENERIC_READ, FILE_SHARE_READ, nullptr,
                                  OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, nullptr);
            if (h_io[i] == INVALID_HANDLE_VALUE) { close(); return false; }
        }
        cache.assign(CACHE_SIZE, CacheSlot{});
        stop_pool = false;
        job_gen   = 0;
        for (int i = 0; i < N_IO - 1; ++i) {
            workers[i] = std::thread(&Xe2PleReader::worker_loop, this, i + 1);
        }
        return true;
    }

    void close() {
        if (workers[0].joinable()) {
            {
                std::lock_guard<std::mutex> lk(mtx);
                stop_pool = true;
            }
            cv_start.notify_all();
            for (int i = 0; i < N_IO - 1; ++i) {
                if (workers[i].joinable()) workers[i].join();
            }
        }
        for (int i = 0; i < N_IO; ++i) {
            if (h_io[i] != INVALID_HANDLE_VALUE) { CloseHandle(h_io[i]); h_io[i] = INVALID_HANDLE_VALUE; }
        }
        cache.clear();
    }
    ~Xe2PleReader() { close(); }

    static inline size_t slot_of(uint64_t row) {
        return (size_t)((row * 11400714819323198485ULL) >> 46) & CACHE_MASK;
    }

    static inline void dequant_iq4nl_128(const uint8_t * blk_buf, float * dst) {
        for (int b = 0; b < 4; ++b) {
            const uint8_t * bp = blk_buf + b * 18;
            const uint16_t  dh = (uint16_t) bp[0] | ((uint16_t) bp[1] << 8);
            const float     d  = xe2_fp16_to_f32(dh);
            const uint8_t * qs = bp + 2;
            for (int j = 0; j < 16; ++j) {
                dst[b * 32 + j]      = d * (float) KVALUES_IQ4NL[qs[j] & 0x0F];
                dst[b * 32 + 16 + j] = d * (float) KVALUES_IQ4NL[qs[j] >> 4];
            }
        }
    }

    void prefetch_one(const QumaHeader & hdr, int32_t tok, int32_t p2, int32_t p1) {
        if (h_io[0] == INVALID_HANDLE_VALUE) return;
        float dummy[2048];
        read_batch_ple(hdr, &tok, 1, p2, p1, dummy, nullptr);
    }

    void read_batch_ple(const QumaHeader & hdr, const int32_t * tokens, int N,
                        int32_t p2, int32_t p1, float * out_n2048,
                        const int32_t * parent = nullptr) {
        if (h_io[0] == INVALID_HANDLE_VALUE) {
            std::memset(out_n2048, 0, (size_t) N * 2048 * sizeof(float));
            return;
        }
        miss_reqs_buf.clear();
        if (miss_reqs_buf.capacity() < (size_t) N * 16ULL) {
            miss_reqs_buf.reserve((size_t) N * 16ULL);
        }

        const int64_t eos = (int64_t) hdr.ple_eos_id;
        int32_t seq_p2 = p2, seq_p1 = p1;
        for (int t = 0; t < N; ++t) {
            const int32_t tok = tokens[t];
            int32_t prev[2];
            if (!parent) {
                prev[0] = seq_p2; prev[1] = seq_p1;
                seq_p2  = seq_p1; seq_p1  = tok;
            } else {
                const int pi1 = parent[t];
                const int pi2 = (pi1 >= 0) ? parent[pi1] : -1;
                prev[1] = (pi1 >= 0) ? tokens[pi1] : p1;
                prev[0] = (pi2 >= 0) ? tokens[pi2] : ((pi1 >= 0) ? p1 : p2);
            }
            uint64_t mixed = (uint64_t)(int64_t) tok * hdr.ple_multipliers[0];
            bool cut = false;
            for (int s = 1; s < 3; ++s) {
                const int32_t pt = cut ? -1 : prev[2 - s];
                cut = cut || (pt < 0) || (pt == (int32_t) eos);
                mixed ^= (uint64_t)(cut ? eos : (int64_t) pt) * hdr.ple_multipliers[s];
                const int base = (s - 1) * 8;
                for (int g = 0; g < 8; ++g) {
                    const uint64_t r = (uint64_t)(mixed % hdr.ple_vocab_sizes[base + g] + hdr.ple_offsets[base + g]);
                    const int idx = t * 16 + base + g;
                    const CacheSlot & sl = cache[slot_of(r)];
                    if (sl.row_id == r) {
                        dequant_iq4nl_128(sl.raw, out_n2048 + (size_t) idx * 128);
                    } else {
                        miss_reqs_buf.push_back({ idx, r });
                    }
                }
            }
        }

        if (!miss_reqs_buf.empty()) {
            // Sort & deduplicate row_id misses so repeated n-grams in a 64/128-tok chunk hit NVMe ONCE!
            std::sort(miss_reqs_buf.begin(), miss_reqs_buf.end(),
                      [](const MissReq & a, const MissReq & b) {
                          return (a.row_id < b.row_id) || (a.row_id == b.row_id && a.out_idx < b.out_idx);
                      });
            uniq_rows_buf.clear();
            for (const auto & mr : miss_reqs_buf) {
                if (uniq_rows_buf.empty() || uniq_rows_buf.back() != mr.row_id) {
                    uniq_rows_buf.push_back(mr.row_id);
                }
            }
            const int n_uniq = (int) uniq_rows_buf.size();
            miss_data_buf.resize((size_t) n_uniq * 72ULL);

            if (n_uniq >= 6) {
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    cur_uniq_rows  = uniq_rows_buf.data();
                    cur_bufs       = miss_data_buf.data();
                    cur_n_miss     = n_uniq;
                    cur_next.store(0, std::memory_order_relaxed);
                    active_workers = N_IO - 1;
                    ++job_gen;
                }
                cv_start.notify_all();
                for (;;) {
                    const int m = cur_next.fetch_add(1, std::memory_order_relaxed);
                    if (m >= n_uniq) break;
                    const uint64_t off = data_start + uniq_rows_buf[(size_t) m] * 72ULL;
                    uint8_t * dst = miss_data_buf.data() + (size_t) m * 72ULL;
                    if (!pread72(h_io[0], off, dst)) std::memset(dst, 0, 72);
                }
                {
                    std::unique_lock<std::mutex> lk(mtx);
                    cv_done.wait(lk, [&] { return active_workers == 0; });
                }
            } else {
                for (int m = 0; m < n_uniq; ++m) {
                    const uint64_t off = data_start + uniq_rows_buf[(size_t) m] * 72ULL;
                    uint8_t * dst = miss_data_buf.data() + (size_t) m * 72ULL;
                    if (!pread72(h_io[0], off, dst)) std::memset(dst, 0, 72);
                }
            }
            size_t u = 0;
            for (const auto & mr : miss_reqs_buf) {
                while (u + 1 < uniq_rows_buf.size() && uniq_rows_buf[u] != mr.row_id) ++u;
                const uint8_t * raw = miss_data_buf.data() + u * 72ULL;
                CacheSlot & sl = cache[slot_of(mr.row_id)];
                if (sl.row_id != mr.row_id) {
                    sl.row_id = mr.row_id;
                    std::memcpy(sl.raw, raw, 72);
                }
                dequant_iq4nl_128(raw, out_n2048 + (size_t) mr.out_idx * 128);
            }
        }
    }
};

// ============================================================================
// 4. Target .qz4 Streaming Loader + CPU tok_embd mmap + State/Scratch Setup
//    - Peak temporary host RAM <= 128 MiB (64 MiB raw read + 64 MiB pinned DMA)
//    - 0 extra GPU VRAM; strictly guarded by Xe2VramTracker <= 12.0 GiB!
// ============================================================================
struct Xe2TargetAssets {
    Xe2TargetWeights weights{};
    Xe2TargetState   state{};
    Xe2TargetScratch scratch{};
    Xe2MmapSlice     tok_embd_mmap{}; // 970.00 MiB read-only CPU mmap (0 GPU VRAM, 0 commit!)
    Xe2PleReader     ple_reader{};

    inline void read_tok_embd_row(int32_t tok, float * dst_2048) const {
        if (!tok_embd_mmap.data || tok < 0 || (uint32_t) tok >= weights.hdr.vocab_size) {
            std::memset(dst_2048, 0, 2048 * sizeof(float));
            return;
        }
        const uint16_t * row_f16 = (const uint16_t *) tok_embd_mmap.data + (size_t) tok * 2048ULL;
        for (int d = 0; d < 2048; ++d) dst_2048[d] = xe2_fp16_to_f32(row_f16[d]);
    }
};

static inline bool xe2_is_vnni_f16_tensor(const std::string & name) {
    // router [256,2048] and gdn_ba [64,2048] -> VNNI-FP16 DPAS!
    // hc_*_inject [4,8192] stays row-major F16 (fused elementwise in hc_norm)!
    return (name.size() >= 7 && name.compare(name.size() - 7, 7, ".router") == 0) ||
           (name.size() >= 7 && name.compare(name.size() - 7, 7, ".gdn_ba") == 0);
}

static inline bool xe2_load_target_qz4(
        Xe2Runtime       & rt,
        const char       * quma_path,
        const char       * ple_gguf_path,
        Xe2TargetAssets  & out,
        int32_t            max_ctx = 4096,
        int32_t            max_n   = XE2_MAX_BATCH_N) {
    auto t0 = std::chrono::steady_clock::now();

    FILE * fp = std::fopen(quma_path, "rb");
    if (!fp) {
        std::fprintf(stderr, "[Quma-Xe2] Cannot open .qz4 file: %s\n", quma_path);
        return false;
    }
    if (std::fread(&out.weights.hdr, sizeof(QumaHeader), 1, fp) != 1 || out.weights.hdr.magic != QUMA_MAGIC ||
        (out.weights.hdr.version != 1 && out.weights.hdr.version != 2)) {
        std::fprintf(stderr, "[Quma-Xe2] Invalid .qz4 header/version (%u) in %s\n",
                     out.weights.hdr.version, quma_path);
        std::fclose(fp);
        return false;
    }
    const QumaHeader & hdr = out.weights.hdr;
    std::printf("[Quma-Xe2] Loading .qz4 v%u (moe_mode=%u, tensors=%u): %s\n",
                hdr.version, hdr.moe_mode, hdr.n_tensors, quma_path);
    std::vector<QumaTensorDesc> descs(hdr.n_tensors);
    _fseeki64(fp, (int64_t) hdr.dir_off, SEEK_SET);
    if (std::fread(descs.data(), sizeof(QumaTensorDesc), hdr.n_tensors, fp) != hdr.n_tensors) {
        std::fprintf(stderr, "[Quma-Xe2] Failed to read .qz4 tensor directory\n");
        std::fclose(fp);
        return false;
    }

    // Reused 128 MiB streaming staging pair: 64 MiB host read buf + 64 MiB pinned USM Host DMA buf!
    static constexpr size_t STAGE_HALF = 64ULL * 1024ULL * 1024ULL;
    std::vector<uint8_t> raw_stage(STAGE_HALF);
    uint8_t * pin_stage = (uint8_t *) rt.alloc.alloc_host_pinned(STAGE_HALF, "qz4_stage_64m", 64);
    if (!pin_stage) { std::fclose(fp); return false; }

    struct LoadedTensor {
        void     * d_ptr  = nullptr;
        uint64_t   sc_off = 0;
        uint32_t   M      = 0;
        uint32_t   K      = 0;
        uint32_t   dtype  = 0;
    };
    std::unordered_map<std::string, LoadedTensor> tmap;
    tmap.reserve(descs.size());

    double transpose_ms = 0.0;
    uint64_t cpu_tok_embd_off = 0;
    uint64_t cpu_tok_embd_sz  = 0;

    for (const auto & d : descs) {
        const std::string nm(d.name);
        if (d.flags & QUMA_FLAG_ON_CPU) {
            if (nm == "tok_embd") {
                cpu_tok_embd_off = hdr.cpu_arena_off + d.offset;
                cpu_tok_embd_sz  = d.nbytes;
            }
            continue;
        }

        const uint64_t file_off = hdr.gpu_arena_off + d.offset;
        const bool is_moe = (d.dtype == QUMA_VPERM_2B_G256_SOA   ||
                             d.dtype == QUMA_VPERM_2B_DN_SOA     ||
                             d.dtype == QUMA_BASE5_L125_G256_SOA ||
                             d.dtype == QUMA_VQ4D_S8_G256_SOA    ||
                             d.dtype == QUMA_VQ4D_S10_G256_SOA);

        // Allocate in <= 128 MiB bump slabs (or dedicated slab for >= 80 MiB tensors: lm_head / MoE layers)
        void * d_buf = (is_moe || d.nbytes >= 80ULL * 1024ULL * 1024ULL)
                     ? rt.alloc.alloc_device_raw((size_t) d.nbytes, XE2_PTR_ALIGN, Xe2VramCat::TARGET_WEIGHTS, d.name)
                     : rt.alloc.alloc_sub((size_t) d.nbytes, Xe2VramCat::TARGET_WEIGHTS, d.name);
        if (!d_buf) {
            rt.alloc.free_ptr(pin_stage);
            std::fclose(fp);
            return false;
        }

        if (d.dtype == QUMA_W4A8_G32_SOA || d.dtype == QUMA_LM4_G32_SOA) {
            // Load-time 16-lane SoA transpose (W4A8: ^0x88888888u signed i4; LM4: raw 0..15 indices!)
            // Stream in <= 56 MiB blk32 chunks so even 272.81 MiB lm_head stays <= 128 MiB host RAM!
            const uint32_t M   = d.dims[0];
            const uint32_t K   = d.dims[1];
            const int      K_g = (int)(K >> 5);
            const int      n_blk32 = (int)(M >> 5);
            const size_t   blk32_qs_b = (size_t) K_g * 512ULL; // 32 lanes * 16B
            const size_t   blk32_sc_b = (size_t) K_g * 64ULL;  // 32 lanes * 2B
            const int      max_chunk_blk32 = std::max(1, (int)((56ULL * 1024ULL * 1024ULL) / (blk32_qs_b + blk32_sc_b)));
            const bool     xor_sign = (d.dtype == QUMA_W4A8_G32_SOA);

            uint8_t * d_qs_base = (uint8_t *) d_buf;
            uint8_t * d_sc_base = (uint8_t *) d_buf + d.scales_off;

            for (int b0 = 0; b0 < n_blk32; b0 += max_chunk_blk32) {
                const int nb     = std::min(max_chunk_blk32, n_blk32 - b0);
                const size_t q_b = (size_t) nb * blk32_qs_b;
                const size_t s_b = (size_t) nb * blk32_sc_b;

                _fseeki64(fp, (int64_t)(file_off + (uint64_t) b0 * blk32_qs_b), SEEK_SET);
                if (std::fread(raw_stage.data(), 1, q_b, fp) != q_b) { rt.alloc.free_ptr(pin_stage); std::fclose(fp); return false; }

                _fseeki64(fp, (int64_t)(file_off + d.scales_off + (uint64_t) b0 * blk32_sc_b), SEEK_SET);
                if (std::fread(raw_stage.data() + q_b, 1, s_b, fp) != s_b) { rt.alloc.free_ptr(pin_stage); std::fclose(fp); return false; }

                auto tt0 = std::chrono::steady_clock::now();
                xe2_transpose_qz4_w4a8_blk32_range(
                    (const uint32_t *) raw_stage.data(),
                    (const uint16_t *)(raw_stage.data() + q_b),
                    (uint32_t *) pin_stage,
                    (uint16_t *)(pin_stage + q_b),
                    nb, K_g, 8, xor_sign);
                transpose_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tt0).count();

                if (!rt.copy_sync(d_qs_base + (size_t) b0 * blk32_qs_b, pin_stage, q_b) ||
                    !rt.copy_sync(d_sc_base + (size_t) b0 * blk32_sc_b, pin_stage + q_b, s_b)) {
                    rt.alloc.free_ptr(pin_stage);
                    std::fclose(fp);
                    return false;
                }
            }
            tmap[nm] = { d_buf, d.scales_off, M, K, d.dtype };
        } else if (d.dtype == QUMA_F16 && xe2_is_vnni_f16_tensor(nm)) {
            // Pack router [256,2048] and gdn_ba [64,2048] into Xe2 DPAS VNNI-FP16!
            const uint32_t M = d.dims[0];
            const uint32_t K = d.dims[1];
            _fseeki64(fp, (int64_t) file_off, SEEK_SET);
            if (std::fread(raw_stage.data(), 1, (size_t) d.nbytes, fp) != (size_t) d.nbytes) {
                rt.alloc.free_ptr(pin_stage); std::fclose(fp); return false;
            }
            xe2_pack_f16_to_vnni16((const uint16_t *) raw_stage.data(), (uint32_t *) pin_stage, (int) M, (int) K);
            if (!rt.copy_sync(d_buf, pin_stage, (size_t) d.nbytes)) {
                rt.alloc.free_ptr(pin_stage); std::fclose(fp); return false;
            }
            tmap[nm] = { d_buf, 0, M, K, d.dtype };
        } else {
            // Stream untouched raw bytes (P1 MoE 4A/Base-5, P2 MoE VQ4D-S8/S10 16-lane SoA, F32 norms, F16 hc_inject)
            _fseeki64(fp, (int64_t) file_off, SEEK_SET);
            size_t rem = (size_t) d.nbytes;
            size_t off = 0;
            while (rem > 0) {
                const size_t rd = std::min(rem, STAGE_HALF);
                if (std::fread(pin_stage, 1, rd, fp) != rd) {
                    rt.alloc.free_ptr(pin_stage); std::fclose(fp); return false;
                }
                if (!rt.copy_sync((uint8_t *) d_buf + off, pin_stage, rd)) {
                    rt.alloc.free_ptr(pin_stage); std::fclose(fp); return false;
                }
                off += rd;
                rem -= rd;
            }
            tmap[nm] = { d_buf, d.scales_off, d.dims[0], d.dims[1], d.dtype };
        }
    }
    std::fclose(fp);
    rt.alloc.free_ptr(pin_stage);
    std::vector<uint8_t>().swap(raw_stage);

    // Bind O(1) layer pointers
    auto get_t = [&](const std::string & nm) -> const LoadedTensor & {
        auto it = tmap.find(nm);
        if (it == tmap.end()) {
            std::fprintf(stderr, "[Quma-Xe2] Missing required tensor in .qz4: %s\n", nm.c_str());
            std::abort();
        }
        return it->second;
    };
    auto get_wmat = [&](const std::string & nm) -> Xe2WMat {
        const auto & t = get_t(nm);
        return { t.d_ptr, (const uint16_t *)((const uint8_t *) t.d_ptr + t.sc_off), t.sc_off, t.M, t.K, t.dtype };
    };
    auto get_vnni = [&](const std::string & nm) -> Xe2F16VnniMat {
        const auto & t = get_t(nm);
        return { (const uint32_t *) t.d_ptr, t.M, t.K };
    };

    out.weights.head_hc_norm = (const float *) get_t("head.hc_norm").d_ptr;
    out.weights.head_hc_down = get_wmat("head.hc_down");
    out.weights.head_hc_up   = get_wmat("head.hc_up");
    out.weights.lm_head      = get_wmat("lm_head");

    int g_cnt = 0, a_cnt = 0;
    for (int L = 0; L < 40; ++L) {
        auto & lw = out.weights.layers[L];
        const std::string p = "L" + std::to_string(L) + ".";
        lw.is_full_attn   = ((L + 1) % 4 == 0);
        lw.has_ple        = (L == (int) hdr.ple_layer);
        lw.hc_attn_norm   = (const float *)    get_t(p + "hc_attn_norm").d_ptr;
        lw.hc_attn_down   = get_wmat(p + "hc_attn_down");
        lw.hc_attn_up     = get_wmat(p + "hc_attn_up");
        lw.hc_attn_inject = (const uint16_t *) get_t(p + "hc_attn_inject").d_ptr;
        lw.hc_ffn_norm    = (const float *)    get_t(p + "hc_ffn_norm").d_ptr;
        lw.hc_ffn_down    = get_wmat(p + "hc_ffn_down");
        lw.hc_ffn_up      = get_wmat(p + "hc_ffn_up");
        lw.hc_ffn_inject  = (const uint16_t *) get_t(p + "hc_ffn_inject").d_ptr;
        if (!lw.is_full_attn) {
            out.weights.gdn_idx[L]  = g_cnt++;
            out.weights.attn_idx[L] = -1;
            lw.gdn_qkvz    = get_wmat(p + "gdn_qkvz");
            lw.gdn_ba      = get_vnni(p + "gdn_ba");
            lw.gdn_conv1d  = (const float *) get_t(p + "gdn_conv1d").d_ptr;
            lw.gdn_a       = (const float *) get_t(p + "gdn_a").d_ptr;
            lw.gdn_dt_bias = (const float *) get_t(p + "gdn_dt_bias").d_ptr;
            lw.gdn_norm    = (const float *) get_t(p + "gdn_norm").d_ptr;
            lw.gdn_out     = get_wmat(p + "gdn_out");
        } else {
            out.weights.attn_idx[L] = a_cnt++;
            out.weights.gdn_idx[L]  = -1;
            lw.attn_qkv    = get_wmat(p + "attn_qkv");
            lw.attn_q_norm = (const float *) get_t(p + "attn_q_norm").d_ptr;
            lw.attn_k_norm = (const float *) get_t(p + "attn_k_norm").d_ptr;
            lw.attn_o      = get_wmat(p + "attn_o");
            lw.idx_qk      = get_wmat(p + "idx_qk");
            lw.idx_q_norm  = (const float *) get_t(p + "idx_q_norm").d_ptr;
            lw.idx_k_norm  = (const float *) get_t(p + "idx_k_norm").d_ptr;
        }
        if (lw.has_ple) {
            lw.ple_key        = get_wmat("L1.ple_key");
            lw.ple_value      = get_wmat("L1.ple_value");
            lw.ple_norm_key   = (const float *) get_t("L1.ple_norm_key").d_ptr;
            lw.ple_norm_query = (const float *) get_t("L1.ple_norm_query").d_ptr;
            lw.ple_norm_conv  = (const float *) get_t("L1.ple_norm_conv").d_ptr;
            lw.ple_conv1d     = (const float *) get_t("L1.ple_conv1d").d_ptr;
        }
        lw.router       = get_vnni(p + "router");
        lw.shexp_gu     = get_wmat(p + "shexp_gu");
        lw.shexp_dn     = get_wmat(p + "shexp_dn");
        lw.shexp_gate   = (const float   *) get_t(p + "shexp_gate").d_ptr;
        const auto & t_mgu = get_t(p + "moe_gu");
        const auto & t_mdn = get_t(p + "moe_dn");
        lw.moe_gu       = (const uint8_t *) t_mgu.d_ptr;
        lw.moe_dn       = (const uint8_t *) t_mdn.d_ptr;
        lw.moe_gu_dtype = t_mgu.dtype;
        lw.moe_dn_dtype = t_mdn.dtype;
    }

    // Map zero-VRAM CPU tok_embd slice (~970.00 MiB read-only)
    if (cpu_tok_embd_sz > 0) {
        if (out.tok_embd_mmap.map_slice(quma_path, cpu_tok_embd_off, (size_t) cpu_tok_embd_sz)) {
            std::printf("[Quma-Xe2] Mapped CPU tok_embd (%.2f MiB read-only, 0 GPU VRAM)\n",
                        cpu_tok_embd_sz / 1048576.0);
        }
    }

    // Open lazy QD=16 async PLE IQ4_NL reader (0 GPU VRAM)
    if (ple_gguf_path && ple_gguf_path[0]) {
        if (out.ple_reader.open(ple_gguf_path)) {
            std::printf("[Quma-Xe2] Opened QD=16 async PLE IQ4_NL reader (%llu rows, offset=%llu, 0 GPU VRAM)\n",
                        (unsigned long long) out.ple_reader.n_rows, (unsigned long long) out.ple_reader.data_start);
        } else {
            std::fprintf(stderr, "[Quma-Xe2] WARN: Could not open PLE GGUF %s\n", ple_gguf_path);
        }
    }

    // Allocate Target State Arena (GDN SSM 60 MiB + Conv 2.81 MiB + PLE 0.28 MiB + QSA KV 40/80 MiB)
    const size_t ssm_b   = 30ULL * 32 * 128 * 128 * 4;
    const size_t conv_b  = 30ULL * 3 * 8192 * 4;
    const size_t pconv_b = 9ULL * 8192 * 4;
    const size_t kv_one  = (size_t) max_ctx * 2 * 256 * 2;
    const size_t kv_b    = 10ULL * 2 * kv_one;
    const size_t st_tot  = ssm_b + conv_b + pconv_b + kv_b + 65536;

    out.state.max_ctx      = max_ctx;
    out.state.state_bytes  = st_tot;
    out.state.d_state_base = rt.alloc.alloc_device_raw(st_tot, XE2_PTR_ALIGN, Xe2VramCat::TARGET_STATE, "target_state");
    if (!out.state.d_state_base) return false;
    rt.zero_device_sync(out.state.d_state_base, st_tot);

    uint8_t * stp = (uint8_t *) out.state.d_state_base;
    auto st_alloc = [&](size_t nb) -> void * {
        void * p = stp; stp += xe2_align_up(nb); return p;
    };
    for (int i = 0; i < 30; ++i) out.state.d_gdn_ssm[i]  = (float *) st_alloc(32ULL * 128 * 128 * 4);
    for (int i = 0; i < 30; ++i) out.state.d_gdn_conv[i] = (float *) st_alloc(3ULL * 8192 * 4);
    out.state.d_ple_conv = (float *) st_alloc(9ULL * 8192 * 4);
    for (int i = 0; i < 10; ++i) out.state.d_kv_k[i] = (uint16_t *) st_alloc(kv_one);
    for (int i = 0; i < 10; ++i) out.state.d_kv_v[i] = (uint16_t *) st_alloc(kv_one);

    // Allocate Target Scratch Arena (sized tightly to max_n: 34/56/88 MiB, decoupled Split-K!)
    const size_t sc_tot = xe2_target_scratch_bytes(max_n);
    out.scratch.max_n          = max_n;
    out.scratch.scratch_bytes  = sc_tot;
    out.scratch.d_scratch_base = rt.alloc.alloc_device_raw(sc_tot, XE2_PTR_ALIGN, Xe2VramCat::TARGET_SCRATCH, "target_scratch");
    if (!out.scratch.d_scratch_base) return false;

    uint8_t * scp = (uint8_t *) out.scratch.d_scratch_base;
    auto sc_alloc = [&](size_t nb) -> void * {
        void * p = scp;
        scp += xe2_align_up(nb);
        if ((size_t)(scp - (uint8_t *) out.scratch.d_scratch_base) > sc_tot) {
            std::fprintf(stderr, "[Quma-Xe2] FATAL: Target scratch arena overflow (> %.2f MiB)\n",
                         sc_tot / 1048576.0);
            std::abort();
        }
        return p;
    };
    auto & sc = out.scratch;
    sc.d_lut125            = (uint32_t  *) sc_alloc(128 * 4);
    sc.d_signs_in          = (float     *) sc_alloc(2048 * 4);
    sc.d_signs_mid         = (float     *) sc_alloc(512 * 4);
    sc.d_embd              = (float     *) sc_alloc((size_t) max_n * 2048 * 4);
    sc.d_ple_emb           = (float     *) sc_alloc((size_t) max_n * 2048 * 4);
    sc.d_ple_key           = (float     *) sc_alloc((size_t) max_n * 8192 * 4);
    sc.d_ple_val           = (float     *) sc_alloc((size_t) max_n * 2048 * 4);
    sc.d_ple_gated         = (float     *) sc_alloc((size_t) max_n * 8192 * 4);
    sc.d_ple_cin           = (float     *) sc_alloc((size_t) max_n * 8192 * 4);
    sc.d_res_hc            = (float     *) sc_alloc((size_t) max_n * 8192 * 4);
    sc.d_xn                = (float     *) sc_alloc((size_t) max_n * 8192 * 4);
    sc.d_hc_lo             = (float     *) sc_alloc((size_t) max_n * 256 * 4);
    sc.d_splitk_buf        = (float     *) sc_alloc(xe2_splitk_buf_bytes(max_n)); // 2 MiB (N<=64) / 4 MiB (N<=128)
    sc.d_hc_inj            = (float     *) sc_alloc((size_t) max_n * 4 * 4);
    sc.d_hc_inj_part       = (float     *) sc_alloc((size_t) max_n * 16 * 4);
    sc.d_mixed             = (float     *) sc_alloc((size_t) max_n * 2048 * 4);
    sc.d_qkvz              = (float     *) sc_alloc((size_t) max_n * 12288 * 4);
    sc.d_ba                = (float     *) sc_alloc((size_t) max_n * 64 * 4);
    sc.d_conv_out          = (float     *) sc_alloc((size_t) max_n * 8192 * 4);
    sc.d_attn_tmp          = (float     *) sc_alloc((size_t) max_n * 4096 * 4);
    sc.d_attn_o            = (float     *) sc_alloc((size_t) max_n * 4096 * 4);
    sc.d_gqa_part_o        = sc.d_splitk_buf; // Safe alias (never live with HC/SharedExp Split-K!)
    sc.d_gqa_part_ml       = (Xe2Float2 *) sc_alloc((size_t) max_n * 16 * 16 * sizeof(Xe2Float2));
    sc.d_block_out         = (float     *) sc_alloc((size_t) max_n * 2048 * 4);
    sc.d_router_l          = (float     *) sc_alloc((size_t) max_n * 256 * 4);
    sc.d_shexp_gu          = (float     *) sc_alloc((size_t) max_n * 1024 * 4);
    sc.d_shexp_m           = (float     *) sc_alloc((size_t) max_n * 512 * 4);
    sc.d_shexp_o           = (float     *) sc_alloc((size_t) max_n * 2048 * 4);
    sc.d_x_q8              = (uint16_t  *) sc_alloc((size_t) max_n * 256 * 16 * 2);
    sc.d_x_ds              = (Xe2Float2 *) sc_alloc((size_t) max_n * 256 * sizeof(Xe2Float2));
    sc.d_moe_xq8           = (int32_t   *) sc_alloc((size_t) max_n * 512 * 4);
    sc.d_moe_xsc           = (float     *) sc_alloc((size_t) max_n * 8 * 4);
    sc.d_hmid              = (float     *) sc_alloc((size_t) max_n * 8 * 512 * 4);
    sc.d_hq8p              = (int32_t   *) sc_alloc((size_t) max_n * 8 * 140 * 4);
    sc.d_hsc               = (float     *) sc_alloc((size_t) max_n * 8 * 2 * 4);
    sc.d_n_uniq            = (int32_t   *) sc_alloc(16);
    sc.d_ue                = (int32_t   *) sc_alloc((size_t) max_n * 8 * 4);
    sc.d_uo                = (int32_t   *) sc_alloc((size_t) max_n * 8 * 4);
    sc.d_uc                = (int32_t   *) sc_alloc((size_t) max_n * 8 * 4);
    sc.d_pt                = (int32_t   *) sc_alloc((size_t) max_n * 8 * 4);
    sc.d_tpid              = (int32_t   *) sc_alloc((size_t) max_n * 8 * 4);
    sc.d_pw                = (float     *) sc_alloc((size_t) max_n * 8 * 4);
    sc.d_moe_pairs         = (float     *) sc_alloc((size_t) max_n * 8 * 2048 * 4);
    sc.d_tap_feats         = (float     *) sc_alloc((size_t) max_n * 10240 * 4);
    sc.d_gdn_qkv_save_all  = (float     *) sc_alloc(30ULL * 8 * 8192 * 4);
    sc.d_gdn_conv_save_all = (float     *) sc_alloc(30ULL * 8 * 8192 * 4);
    sc.d_gdn_ba_save_all   = (float     *) sc_alloc(30ULL * 8 * 64 * 4);
    sc.d_gdn_ab_all30      = (float     *) sc_alloc(30ULL * 64 * 4);
    sc.d_logits            = (float     *) sc_alloc(8ULL * 248320 * 4);
    sc.d_top1              = (int32_t   *) sc_alloc((size_t) max_n * 4);
    sc.d_top1_v            = (float     *) sc_alloc((size_t) max_n * 4);

    for (int gi = 0; gi < 30; ++gi) {
        sc.d_gdn_qkv_save[gi]  = sc.d_gdn_qkv_save_all  + (size_t) gi * (8ULL * 8192);
        sc.d_gdn_conv_save[gi] = sc.d_gdn_conv_save_all + (size_t) gi * (8ULL * 8192);
        sc.d_gdn_ba_save[gi]   = sc.d_gdn_ba_save_all   + (size_t) gi * (8ULL * 64);
    }
    for (int L = 0; L < 40; ++L) {
        if (!out.weights.layers[L].is_full_attn) {
            const int gi = out.weights.gdn_idx[L];
            rt.copy_sync(sc.d_gdn_ab_all30 + (size_t) gi * 64,      out.weights.layers[L].gdn_a,       32 * 4);
            rt.copy_sync(sc.d_gdn_ab_all30 + (size_t) gi * 64 + 32, out.weights.layers[L].gdn_dt_bias, 32 * 4);
        }
    }

    // Upload Base-5 LUT125 and deterministic FWHT Rademacher signs
    uint32_t h_lut[128];
    xe2_build_lut125(h_lut);
    std::vector<float> s_in(2048), s_mid(512);
    xe2_make_rademacher(s_in.data(),  2048, hdr.fwht_seed_in);
    xe2_make_rademacher(s_mid.data(), 512,  hdr.fwht_seed_mid);
    rt.copy_sync(sc.d_lut125,    h_lut,        sizeof(h_lut));
    rt.copy_sync(sc.d_signs_in,  s_in.data(),  2048 * 4);
    rt.copy_sync(sc.d_signs_mid, s_mid.data(), 512  * 4);

    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[Quma-Xe2] Loaded .qz4 target in %.2f s (W4A8 SoA transpose=%.1f ms, scratch used=%.2f/%.2f MiB, max_n=%d)\n",
                load_s, transpose_ms, (scp - (uint8_t *) sc.d_scratch_base) / 1048576.0,
                sc_tot / 1048576.0, max_n);
    return true;
}

// ============================================================================
// 5. DFlash2 Loader (Q8_0 GGUF, Q4_0 GGUF, OR Native BF16 Safetensors!)
//    - Packs directly into Xe2 DPAS [M/16][K/32][8][16] u32 (W8A8) / [4][16] (W4A8)
//    - Uploads in 3 <= 128 MiB slabs (<= 128 MiB peak host staging, 0 extra VRAM)
//    - Fixed 10.00 MiB circular SWA=2048 KV + 3.00 MiB scratch + CPU mmap selector!
// ============================================================================
struct Xe2DFlash2Assets {
    Xe2DFlash2Weights weights{};
    Xe2DFlash2State   state{};
    Xe2DFlash2Scratch scratch{};
    Xe2MmapSlice      file_mmap{};     // Zero-VRAM CPU mmap backing selector_predecessor/successor!
    const uint8_t   * sel_prev_ptr = nullptr;
    const uint8_t   * sel_next_ptr = nullptr;
    void            * d_weight_slabs[3] = {};

    inline void dequant_selector_row_256(const uint8_t * base, int32_t tok_id, float * out_256) const {
        if (weights.sel_fmt == Xe2SelFmt::BF16) {
            const uint16_t * row = (const uint16_t *)(base + (size_t) tok_id * 512ULL);
            for (int i = 0; i < 256; ++i) out_256[i] = xe2_bf16_to_f32(row[i]);
        } else if (weights.sel_fmt == Xe2SelFmt::Q8_0) {
            const uint8_t * row_ptr = base + (size_t) tok_id * 272ULL;
            for (int b = 0; b < 8; ++b) {
                const uint8_t * bp = row_ptr + b * 34;
                const float     d  = xe2_fp16_to_f32((uint16_t) bp[0] | ((uint16_t) bp[1] << 8));
                const int8_t  * qs = (const int8_t *)(bp + 2);
                float * dst = out_256 + b * 32;
                for (int j = 0; j < 32; ++j) dst[j] = d * (float) qs[j];
            }
        } else {
            const uint8_t * row_ptr = base + (size_t) tok_id * 144ULL;
            for (int b = 0; b < 8; ++b) {
                const uint8_t * bp = row_ptr + b * 18;
                const float     d  = xe2_fp16_to_f32((uint16_t) bp[0] | ((uint16_t) bp[1] << 8));
                const uint8_t * qs = bp + 2;
                float * dst = out_256 + b * 32;
                for (int j = 0; j < 16; ++j) {
                    dst[j]      = d * (float)((int)(qs[j] & 0x0F) - 8);
                    dst[j + 16] = d * (float)((int)(qs[j] >> 4)   - 8);
                }
            }
        }
    }
};

static inline bool xe2_load_dflash2(
        Xe2Runtime       & rt,
        const char       * path,
        Xe2DFlash2Assets & out) {
    auto t0 = std::chrono::steady_clock::now();
    if (!out.file_mmap.map_whole(path)) {
        std::fprintf(stderr, "[Quma-Xe2] DFlash2: cannot mmap %s\n", path);
        return false;
    }
    const uint8_t * mm  = out.file_mmap.data;
    const size_t    fsz = out.file_mmap.size;
    const bool is_gguf  = (fsz >= 16 && std::memcmp(mm, "GGUF", 4) == 0);

    // Source accessor abstraction so GGUF (Q8_0/Q4_0) and BF16 Safetensors share identical 3-slab packing!
    std::unordered_map<std::string, const uint8_t *> st_ptrs;
    struct GgufTInfo { uint32_t tt; uint64_t off; };
    std::unordered_map<std::string, GgufTInfo> gguf_tmap;
    size_t gguf_data_start = 0;

    if (!is_gguf) {
        uint64_t hlen = 0;
        std::memcpy(&hlen, mm, 8);
        if (hlen == 0 || 8ULL + hlen >= fsz) {
            std::fprintf(stderr, "[Quma-Xe2] DFlash2: invalid safetensors header\n");
            return false;
        }
        std::string jstr((const char *)(mm + 8), (size_t) hlen);
        const size_t st_data = 8 + (size_t) hlen;

        auto bind_st = [&](const std::string & key) -> const uint8_t * {
            const std::string qk = "\"" + key + "\"";
            size_t p = jstr.find(qk);
            if (p == std::string::npos) {
                std::fprintf(stderr, "[Quma-Xe2] DFlash2 safetensors missing key: %s\n", key.c_str());
                std::abort();
            }
            size_t dob = jstr.find("\"data_offsets\"", p);
            size_t lb  = jstr.find('[', dob);
            size_t off0 = (size_t) std::strtoull(jstr.c_str() + lb + 1, nullptr, 10);
            const uint8_t * ptr = mm + st_data + off0;
            st_ptrs[key] = ptr;
            return ptr;
        };
        out.weights.is_w8         = true;
        out.weights.use_f16_small = true;
        out.weights.sel_fmt       = Xe2SelFmt::BF16;
        out.sel_prev_ptr          = bind_st("candidate_selector.predecessor_codebook");
        out.sel_next_ptr          = bind_st("candidate_selector.successor_codebook");
        bind_st("hidden_norm.weight");
        bind_st("fc.weight");
        bind_st("norm.weight");
        bind_st("candidate_selector.hidden_projection.weight");
        for (int L = 0; L < 5; ++L) {
            std::string sp = "layers." + std::to_string(L) + ".";
            bind_st(sp + "input_layernorm.weight");
            bind_st(sp + "attention_conv.base_kernel");
            bind_st(sp + "attention_conv.kernel_projection.weight");
            bind_st(sp + "self_attn.q_norm.weight");
            bind_st(sp + "self_attn.k_norm.weight");
            bind_st(sp + "self_attn.q_proj.weight");
            bind_st(sp + "self_attn.k_proj.weight");
            bind_st(sp + "self_attn.v_proj.weight");
            bind_st(sp + "self_attn.o_proj.weight");
            bind_st(sp + "post_attention_layernorm.weight");
            bind_st(sp + "mlp_conv.base_kernel");
            bind_st(sp + "mlp_conv.kernel_projection.weight");
            bind_st(sp + "mlp.gate_proj.weight");
            bind_st(sp + "mlp.up_proj.weight");
            bind_st(sp + "mlp.down_proj.weight");
        }
    } else {
        size_t pos = 4;
        auto rd = [&](void * dst, size_t n) { std::memcpy(dst, mm + pos, n); pos += n; };
        uint32_t ver = 0; uint64_t nt = 0, nkv = 0;
        rd(&ver, 4); rd(&nt, 8); rd(&nkv, 8);
        auto rd_str = [&]() -> std::string {
            uint64_t l = 0; rd(&l, 8);
            std::string s((const char *)(mm + pos), (size_t) l);
            pos += (size_t) l;
            return s;
        };
        auto skip_val = [&](auto & self, uint32_t vt) -> void {
            static const int sz[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
            if (vt == 8) { uint64_t l = 0; rd(&l, 8); pos += (size_t) l; return; }
            if (vt == 9) {
                uint32_t et = 0; uint64_t n = 0; rd(&et, 4); rd(&n, 8);
                if (et < 13 && sz[et] > 0) pos += (size_t)(n * (uint64_t) sz[et]);
                else for (uint64_t i = 0; i < n; ++i) self(self, et);
                return;
            }
            if (vt < 13) pos += sz[vt];
        };
        for (uint64_t i = 0; i < nkv; ++i) {
            std::string k = rd_str();
            uint32_t vt = 0; rd(&vt, 4);
            if (k == "dflash.attention.causal" && vt == 7) { uint8_t b = 1; rd(&b, 1); out.weights.causal = b ? 1 : 0; }
            else if (k == "dflash.attention.sliding_window" && vt == 4) { uint32_t v = 2048; rd(&v, 4); out.weights.swa = (int32_t) v; }
            else if (k == "dflash.rope.freq_base" && vt == 6) { rd(&out.weights.rope_theta, 4); }
            else if (k == "dflash.attention.layer_norm_rms_epsilon" && vt == 6) { rd(&out.weights.rms_eps, 4); }
            else if (k == "tokenizer.ggml.mask_token_id" && vt == 4) { uint32_t v = 248077; rd(&v, 4); out.weights.mask_token_id = (int32_t) v; }
            else if (k == "dflash.target_layers" && vt == 9) {
                uint32_t et = 0; uint64_t n = 0; rd(&et, 4); rd(&n, 8);
                for (uint64_t j = 0; j < n; ++j) {
                    int32_t lid = 0; rd(&lid, 4);
                    if (j < 5) out.weights.target_layers[j] = lid;
                }
            } else skip_val(skip_val, vt);
        }
        for (uint64_t i = 0; i < nt; ++i) {
            std::string nm = rd_str();
            uint32_t nd = 0; rd(&nd, 4);
            uint64_t dims[4] = {1,1,1,1};
            for (uint32_t d = 0; d < nd; ++d) rd(&dims[d], 8);
            uint32_t tt = 0; uint64_t off = 0; rd(&tt, 4); rd(&off, 8);
            gguf_tmap[nm] = { tt, off };
        }
        gguf_data_start = (pos + 31ULL) & ~31ULL;
        const uint32_t main_tt = gguf_tmap.at("fc.weight").tt;
        if (main_tt != 2 && main_tt != 8) {
            std::fprintf(stderr, "[Quma-Xe2] DFlash2: unsupported GGUF tensor type %u (need Q4_0=2 or Q8_0=8)\n", main_tt);
            return false;
        }
        out.weights.is_w8         = (main_tt == 8);
        out.weights.use_f16_small = out.weights.is_w8;
        out.weights.sel_fmt       = (gguf_tmap.at("selector_predecessor.weight").tt == 8) ? Xe2SelFmt::Q8_0 : Xe2SelFmt::Q4_0;
        out.sel_prev_ptr          = mm + gguf_data_start + gguf_tmap.at("selector_predecessor.weight").off;
        out.sel_next_ptr          = mm + gguf_data_start + gguf_tmap.at("selector_successor.weight").off;
    }

    const bool is_w8      = out.weights.is_w8;
    const bool f16_small  = out.weights.use_f16_small;
    auto w_bytes = [&](int M, int K) -> size_t {
        return xe2_align_up((size_t) M * (K / 32) * (is_w8 ? 34ULL : 18ULL));
    };
    auto layer_bytes = [&]() -> size_t {
        return xe2_align_up(2048 * 4) * 2 +
               xe2_align_up(2 * 2 * 2048 * 4) * 2 +
               xe2_align_up(128 * 4) * 2 +
               (f16_small ? xe2_align_up(512 * 2048 * 2) : w_bytes(512, 2048)) * 2 +
               w_bytes(2560, 2048) + w_bytes(2048, 2048) + w_bytes(12288, 2048) + w_bytes(2048, 6144);
    };
    const size_t hdr_bytes = xe2_align_up(2048 * 4) * 2 +
                             w_bytes(2048, 10240) +
                             (f16_small ? xe2_align_up(256 * 2048 * 2) : w_bytes(256, 2048));
    const size_t lyr_b     = layer_bytes();

    // 3 strictly <= 128 MiB slabs (Slab 0: header + L0..L1; Slab 1: L2..L3; Slab 2: L4)
    // Peak host staging buffer = max slab (~118 MiB <= 128 MiB)!
    const size_t slab_sz[3] = { hdr_bytes + 2 * lyr_b, 2 * lyr_b, lyr_b };
    const size_t max_slab   = std::max(slab_sz[0], std::max(slab_sz[1], slab_sz[2]));
    uint8_t * pin_slab      = (uint8_t *) rt.alloc.alloc_host_pinned(max_slab, "df2_stage_slab", 64);
    if (!pin_slab) return false;

    for (int s = 0; s < 3; ++s) {
        char tag[32];
        std::snprintf(tag, sizeof(tag), "df2_weights_slab%d", s);
        out.d_weight_slabs[s] = rt.alloc.alloc_device_raw(slab_sz[s], XE2_PTR_ALIGN, Xe2VramCat::DF2_WEIGHTS, tag);
        if (!out.d_weight_slabs[s]) { rt.alloc.free_ptr(pin_slab); return false; }
    }

    auto gsrc = [&](const std::string & nm) -> const uint8_t * {
        return mm + gguf_data_start + gguf_tmap.at(nm).off;
    };
    auto pack_f32_into = [&](uint8_t * dst, size_t & cur, const std::string & st_k, const std::string & g_k, size_t n) -> size_t {
        const size_t off = cur;
        if (!is_gguf) {
            const uint16_t * src = (const uint16_t *) st_ptrs.at(st_k);
            float * out_f = (float *)(dst + off);
            for (size_t i = 0; i < n; ++i) out_f[i] = xe2_bf16_to_f32(src[i]);
        } else {
            std::memcpy(dst + off, gsrc(g_k), n * 4);
        }
        cur += xe2_align_up(n * 4);
        return off;
    };
    auto pack_mat_into = [&](uint8_t * dst, size_t & cur, const std::string & st_k, const std::string & g_k,
                             int M, int K, bool small_f16, uint64_t & out_sc) -> size_t {
        const size_t off = cur;
        out_sc = 0;
        if (small_f16) {
            if (!is_gguf) xe2_convert_bf16_to_vnni16((const uint16_t *) st_ptrs.at(st_k), (uint32_t *)(dst + off), M, K);
            else          xe2_dequant_q8_0_to_vnni16(gsrc(g_k), (uint32_t *)(dst + off), M, K);
            cur += xe2_align_up((size_t) M * K * 2);
        } else {
            if (!is_gguf)   xe2_pack_bf16_rows_to_xe2_w8a8((const uint16_t *) st_ptrs.at(st_k), M, K, dst + off, M, 0, out_sc);
            else if (is_w8) xe2_pack_q8_0_rows_to_xe2_w8a8(gsrc(g_k), M, K, dst + off, M, 0, out_sc);
            else            xe2_pack_q4_0_rows_to_xe2_w4a8(gsrc(g_k), M, K, dst + off, M, 0, out_sc);
            cur += w_bytes(M, K);
        }
        return off;
    };

    auto pack_layer = [&](int L, uint8_t * host_buf, uint8_t * dev_base, size_t & cur) {
        const std::string sp = "layers." + std::to_string(L) + ".";
        const std::string gp = "blk."    + std::to_string(L) + ".";
        auto & lw = out.weights.layers[L];
        uint64_t sc = 0;

        size_t o = pack_f32_into(host_buf, cur, sp + "input_layernorm.weight", gp + "attn_norm.weight", 2048);
        lw.attn_norm = (const float *)(dev_base + o);

        o = pack_f32_into(host_buf, cur, sp + "attention_conv.base_kernel", gp + "attn_conv_base", 2 * 2 * 2048);
        lw.attn_conv_base = (const float *)(dev_base + o);

        o = pack_mat_into(host_buf, cur, sp + "attention_conv.kernel_projection.weight", gp + "attn_conv_proj.weight", 512, 2048, f16_small, sc);
        if (f16_small) lw.attn_conv_proj_f16 = { (const uint32_t *)(dev_base + o), 512, 2048 };
        else           lw.attn_conv_proj_w4  = { dev_base + o, (const uint16_t *)(dev_base + o + sc), sc, 512, 2048 };

        o = pack_f32_into(host_buf, cur, sp + "self_attn.q_norm.weight", gp + "attn_q_norm.weight", 128);
        lw.attn_q_norm = (const float *)(dev_base + o);

        o = pack_f32_into(host_buf, cur, sp + "self_attn.k_norm.weight", gp + "attn_k_norm.weight", 128);
        lw.attn_k_norm = (const float *)(dev_base + o);

        // Fused attn_qkv [2560, 2048] + zero-copy [512, 2048] K+V sub-slice at row_off = 2048 (blk16 = 128)!
        const size_t qkv_off = cur;
        uint64_t sc_qkv = 0;
        if (!is_gguf) {
            xe2_pack_bf16_rows_to_xe2_w8a8((const uint16_t *) st_ptrs.at(sp + "self_attn.q_proj.weight"), 2048, 2048, host_buf + qkv_off, 2560, 0,    sc_qkv);
            xe2_pack_bf16_rows_to_xe2_w8a8((const uint16_t *) st_ptrs.at(sp + "self_attn.k_proj.weight"), 256,  2048, host_buf + qkv_off, 2560, 2048, sc_qkv);
            xe2_pack_bf16_rows_to_xe2_w8a8((const uint16_t *) st_ptrs.at(sp + "self_attn.v_proj.weight"), 256,  2048, host_buf + qkv_off, 2560, 2304, sc_qkv);
        } else if (is_w8) {
            xe2_pack_q8_0_rows_to_xe2_w8a8(gsrc(gp + "attn_q.weight"), 2048, 2048, host_buf + qkv_off, 2560, 0,    sc_qkv);
            xe2_pack_q8_0_rows_to_xe2_w8a8(gsrc(gp + "attn_k.weight"), 256,  2048, host_buf + qkv_off, 2560, 2048, sc_qkv);
            xe2_pack_q8_0_rows_to_xe2_w8a8(gsrc(gp + "attn_v.weight"), 256,  2048, host_buf + qkv_off, 2560, 2304, sc_qkv);
        } else {
            xe2_pack_q4_0_rows_to_xe2_w4a8(gsrc(gp + "attn_q.weight"), 2048, 2048, host_buf + qkv_off, 2560, 0,    sc_qkv);
            xe2_pack_q4_0_rows_to_xe2_w4a8(gsrc(gp + "attn_k.weight"), 256,  2048, host_buf + qkv_off, 2560, 2048, sc_qkv);
            xe2_pack_q4_0_rows_to_xe2_w4a8(gsrc(gp + "attn_v.weight"), 256,  2048, host_buf + qkv_off, 2560, 2304, sc_qkv);
        }
        cur += w_bytes(2560, 2048);
        lw.attn_qkv = { dev_base + qkv_off, (const uint16_t *)(dev_base + qkv_off + sc_qkv), sc_qkv, 2560, 2048 };
        const size_t kv_qs_off = (size_t) 2048 * (is_w8 ? 2048ULL : 1024ULL);
        const size_t kv_sc_off = (size_t) 2048 * (2048ULL / 32ULL) * 2ULL;
        lw.attn_kv_slice = {
            dev_base + qkv_off + kv_qs_off,
            (const uint16_t *)(dev_base + qkv_off + sc_qkv + kv_sc_off),
            (sc_qkv - kv_qs_off) + kv_sc_off,
            512, 2048
        };

        o = pack_mat_into(host_buf, cur, sp + "self_attn.o_proj.weight", gp + "attn_output.weight", 2048, 2048, false, sc);
        lw.attn_o = { dev_base + o, (const uint16_t *)(dev_base + o + sc), sc, 2048, 2048 };

        o = pack_f32_into(host_buf, cur, sp + "post_attention_layernorm.weight", gp + "ffn_norm.weight", 2048);
        lw.ffn_norm = (const float *)(dev_base + o);

        o = pack_f32_into(host_buf, cur, sp + "mlp_conv.base_kernel", gp + "ffn_conv_base", 2 * 2 * 2048);
        lw.ffn_conv_base = (const float *)(dev_base + o);

        o = pack_mat_into(host_buf, cur, sp + "mlp_conv.kernel_projection.weight", gp + "ffn_conv_proj.weight", 512, 2048, f16_small, sc);
        if (f16_small) lw.ffn_conv_proj_f16 = { (const uint32_t *)(dev_base + o), 512, 2048 };
        else           lw.ffn_conv_proj_w4  = { dev_base + o, (const uint16_t *)(dev_base + o + sc), sc, 512, 2048 };

        // Fused ffn_gu [12288, 2048]
        const size_t gu_off = cur;
        uint64_t sc_gu = 0;
        if (!is_gguf) {
            xe2_pack_bf16_rows_to_xe2_w8a8((const uint16_t *) st_ptrs.at(sp + "mlp.gate_proj.weight"), 6144, 2048, host_buf + gu_off, 12288, 0,    sc_gu);
            xe2_pack_bf16_rows_to_xe2_w8a8((const uint16_t *) st_ptrs.at(sp + "mlp.up_proj.weight"),   6144, 2048, host_buf + gu_off, 12288, 6144, sc_gu);
        } else if (is_w8) {
            xe2_pack_q8_0_rows_to_xe2_w8a8(gsrc(gp + "ffn_gate.weight"), 6144, 2048, host_buf + gu_off, 12288, 0,    sc_gu);
            xe2_pack_q8_0_rows_to_xe2_w8a8(gsrc(gp + "ffn_up.weight"),   6144, 2048, host_buf + gu_off, 12288, 6144, sc_gu);
        } else {
            xe2_pack_q4_0_rows_to_xe2_w4a8(gsrc(gp + "ffn_gate.weight"), 6144, 2048, host_buf + gu_off, 12288, 0,    sc_gu);
            xe2_pack_q4_0_rows_to_xe2_w4a8(gsrc(gp + "ffn_up.weight"),   6144, 2048, host_buf + gu_off, 12288, 6144, sc_gu);
        }
        cur += w_bytes(12288, 2048);
        lw.ffn_gu = { dev_base + gu_off, (const uint16_t *)(dev_base + gu_off + sc_gu), sc_gu, 12288, 2048 };

        o = pack_mat_into(host_buf, cur, sp + "mlp.down_proj.weight", gp + "ffn_down.weight", 2048, 6144, false, sc);
        lw.ffn_down = { dev_base + o, (const uint16_t *)(dev_base + o + sc), sc, 2048, 6144 };
    };

    // Pack and DMA Slab 0 (Header + L0..L1), Slab 1 (L2..L3), Slab 2 (L4) strictly one at a time!
    {
        std::memset(pin_slab, 0, slab_sz[0]);
        size_t cur = 0;
        uint8_t * d0 = (uint8_t *) out.d_weight_slabs[0];
        uint64_t sc = 0;
        size_t o = pack_f32_into(pin_slab, cur, "hidden_norm.weight", "enc.output_norm.weight", 2048);
        out.weights.enc_output_norm = (const float *)(d0 + o);
        o = pack_mat_into(pin_slab, cur, "fc.weight", "fc.weight", 2048, 10240, false, sc);
        out.weights.fc = { d0 + o, (const uint16_t *)(d0 + o + sc), sc, 2048, 10240 };
        o = pack_f32_into(pin_slab, cur, "norm.weight", "output_norm.weight", 2048);
        out.weights.output_norm = (const float *)(d0 + o);
        o = pack_mat_into(pin_slab, cur, "candidate_selector.hidden_projection.weight", "selector_hidden.weight", 256, 2048, f16_small, sc);
        if (f16_small) out.weights.sel_hidden_f16 = { (const uint32_t *)(d0 + o), 256, 2048 };
        else           out.weights.sel_hidden_w4  = { d0 + o, (const uint16_t *)(d0 + o + sc), sc, 256, 2048 };
        pack_layer(0, pin_slab, d0, cur);
        pack_layer(1, pin_slab, d0, cur);
        if (cur != slab_sz[0] || !rt.copy_sync(d0, pin_slab, cur)) { rt.alloc.free_ptr(pin_slab); return false; }
    }
    {
        std::memset(pin_slab, 0, slab_sz[1]);
        size_t cur = 0;
        uint8_t * d1 = (uint8_t *) out.d_weight_slabs[1];
        pack_layer(2, pin_slab, d1, cur);
        pack_layer(3, pin_slab, d1, cur);
        if (cur != slab_sz[1] || !rt.copy_sync(d1, pin_slab, cur)) { rt.alloc.free_ptr(pin_slab); return false; }
    }
    {
        std::memset(pin_slab, 0, slab_sz[2]);
        size_t cur = 0;
        uint8_t * d2 = (uint8_t *) out.d_weight_slabs[2];
        pack_layer(4, pin_slab, d2, cur);
        if (cur != slab_sz[2] || !rt.copy_sync(d2, pin_slab, cur)) { rt.alloc.free_ptr(pin_slab); return false; }
    }
    rt.alloc.free_ptr(pin_slab);

    // Fixed 10.00 MiB circular SWA=2048 KV (slot = p & 2047 in kernels/xe2_k_dflash2.cl!)
    const size_t kv_one = (size_t) XE2_DF2_SWA * 2 * 128 * 2; // 1.00 MiB per tensor
    const size_t kv_tot = 5ULL * 2 * kv_one;                  // 10.00 MiB exact!
    out.state.ring_len  = XE2_DF2_SWA;
    out.state.kv_bytes  = kv_tot;
    out.state.d_kv_base = rt.alloc.alloc_device_raw(kv_tot, XE2_PTR_ALIGN, Xe2VramCat::DF2_KV, "df2_kv_ring");
    if (!out.state.d_kv_base) return false;
    rt.zero_device_sync(out.state.d_kv_base, kv_tot);
    uint8_t * kvp = (uint8_t *) out.state.d_kv_base;
    for (int L = 0; L < 5; ++L) {
        out.state.d_kv_k[L] = (uint16_t *) kvp; kvp += kv_one;
        out.state.d_kv_v[L] = (uint16_t *) kvp; kvp += kv_one;
    }

    // 3.00 MiB DFlash2 Scratch Arena (unified sequential X_q8 + X_ds)
    const size_t sc_tot = 3ULL * 1024ULL * 1024ULL;
    out.scratch.scratch_bytes  = sc_tot;
    out.scratch.d_scratch_base = rt.alloc.alloc_device_raw(sc_tot, XE2_PTR_ALIGN, Xe2VramCat::DF2_SCRATCH, "df2_scratch");
    if (!out.scratch.d_scratch_base) return false;
    uint8_t * sp = (uint8_t *) out.scratch.d_scratch_base;
    auto salloc = [&](size_t nb) -> void * {
        void * r = sp; sp += xe2_align_up(nb);
        if ((size_t)(sp - (uint8_t *) out.scratch.d_scratch_base) > sc_tot) {
            std::fprintf(stderr, "[Quma-Xe2] FATAL: DFlash2 scratch overflow (> 3 MiB)\n");
            std::abort();
        }
        return r;
    };
    auto & ds = out.scratch;
    ds.d_tap_gather = (float     *) salloc(16ULL * 10240 * 4);
    ds.d_inj_h      = (float     *) salloc(16ULL * 2048  * 4);
    ds.d_cur        = (float     *) salloc(8ULL  * 2048  * 4);
    ds.d_norm       = (float     *) salloc(16ULL * 2048  * 4);
    ds.d_dyn        = (float     *) salloc(8ULL  * 512   * 4);
    ds.d_qkv        = (float     *) salloc(16ULL * 2560  * 4);
    ds.d_q_rope     = (float     *) salloc(8ULL  * 2048  * 4);
    ds.d_attn_o     = (float     *) salloc(8ULL  * 2048  * 4);
    ds.d_proj_o     = (float     *) salloc(8ULL  * 2048  * 4);
    ds.d_ffn_gu     = (float     *) salloc(8ULL  * 12288 * 4);
    ds.d_gate       = (float     *) salloc(7ULL  * 256   * 4);
    ds.d_x_q8       = (uint16_t  *) salloc(16ULL * 320 * 16 * 2); // K<=10240 (320 groups)
    ds.d_x_ds       = (Xe2Float2 *) salloc(16ULL * 320 * sizeof(Xe2Float2));
    ds.d_part_ids   = (int32_t   *) salloc(7ULL  * 256 * 4);
    ds.d_part_vals  = (float     *) salloc(7ULL  * 256 * 4);
    ds.d_top_ids    = (int32_t   *) salloc(7ULL  * 16  * 4);
    ds.d_top_vals   = (float     *) salloc(7ULL  * 16  * 4);
    // 40 KiB ephemeral draft_k/draft_v [8, 2, 128] FP16 per layer (clobber-free SWA wrap #194)
    for (int L = 0; L < 5; ++L) {
        ds.d_draft_k[L] = (uint16_t *) salloc(8ULL * 2 * 128 * 2);
        ds.d_draft_v[L] = (uint16_t *) salloc(8ULL * 2 * 128 * 2);
    }

    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[Quma-Xe2] Loaded DFlash2 (%s, %s) in %.1f ms | Slabs: %.1f + %.1f + %.1f MiB | KV=10.0 MiB (SWA ring) | Scr=%.2f/3.0 MiB\n",
                path, !is_gguf ? "BF16->W8A8_Xe2" : (is_w8 ? "Q8_0->W8A8_Xe2" : "Q4_0->W4A8_Xe2"),
                load_ms, slab_sz[0] / 1048576.0, slab_sz[1] / 1048576.0, slab_sz[2] / 1048576.0,
                (sp - (uint8_t *) ds.d_scratch_base) / 1048576.0);
    return true;
}
