#pragma once
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-XeLP -- Streaming <= 32 MiB Host Staging Weight Loader (Hard Gate #6 Compliant!)
//              ZERO MapViewOfFile! Direct Win32 ReadFile/OVERLAPPED + <= 16 MiB Total Caches!
// Target: Intel UHD Graphics 770 (Alder Lake-S, Gen12.2 Xe-LP, PCI 0x8086:0x4680)
//
// Phase 1 Locked Layout Transforms (100% compatible with convert_bf16_to_qz4_xelp.py v2):
//   - Dense W4imA8 (dtype=11):     32-lane linear SoA -> 8-lane SoA signed-shifted 0xF0F0F0F0u
//                                  [M/8][K/32][4][8] u32 + [M/8][K/32][8] f16 (zero-qsum DP4A!)
//   - lm_head LM4_i8 (dtype=23):   32-lane linear SoA -> 16-lane SoA linear 0..15
//                                  [M/16][K/32][4][16] u32 + [M/16][K/32][16] f16 (2 KiB u32 LUT)
//   - Small F16 (router, gdn_ba,   row-major F16 -> 16-lane SoA [M/16][K/8][4][16] u32 (block_read4)
//     DF2 conv_proj/sel_hidden):   (hc_*_inject [4,8192] stays row-major F16!)
//   - MoE GU VQ4D-S8  (dtype=24):  raw untouched 16-lane SoA (540,672 B/exp)
//   - MoE GU VQ4D-S10 (dtype=25):  raw untouched 16-lane SoA 4+1 (671,744 B/exp)
//   - MoE DN VQ4D-S10 (dtype=25):  raw untouched 16-lane SoA 4+1 (335,872 B/exp)
//   - DFlash2 (BF16 safetensors / Q8_0 GGUF / Q4_0 GGUF): streamed <= 16 MiB chunks into
//                                  8-lane SoA W8A8_G32 [M/8][K/32][8][8] u32 or signed-shifted W4A8!
//   - Bounded Host Caches (ZERO MapViewOfFile!):
//       * tok_embd : Win32 ReadFile/OVERLAPPED + 2.0 MiB direct-mapped cache (512 rows x 4096 B)
//       * PLE      : Win32 QD=16 OVERLAPPED    + 5.0 MiB direct-mapped cache (65536 rows x 80 B)
//       * DF2 sel  : Win32 ReadFile/OVERLAPPED + 8.1 MiB cache in XeLpSelectorReader -> 15.1 MiB total!

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "quma_xelp_types.h"
#include "xelp_runtime.h"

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
// 1. Pure CPU Load-Time Layout Transforms (Bit-Exact, Multi-Threaded)
// ============================================================================

// Dense W4A8_G32 (dtype=11): raw .qz4 32-lane linear SoA -> Xe-LP 8-lane SoA signed-shifted 0xF0F0F0F0u!
//   src_qs: [n_blk32][K_g][32 lanes][4 u32]
//   src_sc: [n_blk32][K_g][32 lanes] u16
//   dst_qs: [4*n_blk32][K_g][4 u32][8 lanes] u32  (each u32 repacked via xelp_repack_w4_shifted_u32!)
//   dst_sc: [4*n_blk32][K_g][8 lanes] u16
static inline void xelp_transpose_qz4_w4a8_to_s8_shifted(
        const uint32_t * src_qs,
        const uint16_t * src_sc,
        uint32_t       * dst_qs,
        uint16_t       * dst_sc,
        int              n_blk32,
        int              K_g,
        int              n_threads = 8) {
    auto worker = [&](int b0, int b1) {
        for (int b32 = b0; b32 < b1; ++b32) {
            const uint32_t * sq = src_qs + (size_t) b32 * K_g * 128ULL;
            const uint16_t * ss = src_sc + (size_t) b32 * K_g * 32ULL;
            for (int q = 0; q < 4; ++q) {
                const int b8 = b32 * 4 + q;
                uint32_t * dq = dst_qs + (size_t) b8 * K_g * 32ULL;
                uint16_t * ds = dst_sc + (size_t) b8 * K_g * 8ULL;
                for (int g = 0; g < K_g; ++g) {
                    const uint32_t * sq_g = sq + (size_t) g * 128ULL + (size_t)(q * 8) * 4ULL;
                    const uint16_t * ss_g = ss + (size_t) g * 32ULL  + (size_t)(q * 8);
                    uint32_t       * dq_g = dq + (size_t) g * 32ULL;
                    uint16_t       * ds_g = ds + (size_t) g * 8ULL;
                    for (int lane = 0; lane < 8; ++lane) {
                        ds_g[lane] = ss_g[lane];
                        const uint32_t * lw = sq_g + lane * 4;
                        dq_g[0 * 8 + lane] = xelp_repack_w4_shifted_u32(lw[0]);
                        dq_g[1 * 8 + lane] = xelp_repack_w4_shifted_u32(lw[1]);
                        dq_g[2 * 8 + lane] = xelp_repack_w4_shifted_u32(lw[2]);
                        dq_g[3 * 8 + lane] = xelp_repack_w4_shifted_u32(lw[3]);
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
        int b0 = t * chunk, b1 = std::min(n_blk32, b0 + chunk);
        if (b0 < b1) th[t] = std::thread(worker, b0, b1);
    }
    for (int t = 0; t < nt; ++t) if (th[t].joinable()) th[t].join();
}

// UHD 770 Zero-SLM Symmetric W4_SYM_G32 (dtype=33): raw .quma 32-lane linear SoA -> 8-lane SoA |0x08080808u!
static inline void xelp_transpose_qz4_w4sym_to_s8(
        const uint32_t * src_qs,
        const uint16_t * src_sc,
        uint32_t       * dst_qs,
        uint16_t       * dst_sc,
        int              n_blk32,
        int              K_g,
        int              n_threads = 8) {
    auto worker = [&](int b0, int b1) {
        for (int b32 = b0; b32 < b1; ++b32) {
            const uint32_t * sq = src_qs + (size_t) b32 * K_g * 128ULL;
            const uint16_t * ss = src_sc + (size_t) b32 * K_g * 32ULL;
            for (int q = 0; q < 4; ++q) {
                const int b8 = b32 * 4 + q;
                uint32_t * dq = dst_qs + (size_t) b8 * K_g * 32ULL;
                uint16_t * ds = dst_sc + (size_t) b8 * K_g * 8ULL;
                for (int g = 0; g < K_g; ++g) {
                    const uint32_t * sq_g = sq + (size_t) g * 128ULL + (size_t)(q * 8) * 4ULL;
                    const uint16_t * ss_g = ss + (size_t) g * 32ULL  + (size_t)(q * 8);
                    uint32_t       * dq_g = dq + (size_t) g * 32ULL;
                    uint16_t       * ds_g = ds + (size_t) g * 8ULL;
                    for (int lane = 0; lane < 8; ++lane) {
                        ds_g[lane] = ss_g[lane];
                        const uint32_t * lw = sq_g + lane * 4;
                        dq_g[0 * 8 + lane] = xelp_repack_w4_sym_u32(lw[0]);
                        dq_g[1 * 8 + lane] = xelp_repack_w4_sym_u32(lw[1]);
                        dq_g[2 * 8 + lane] = xelp_repack_w4_sym_u32(lw[2]);
                        dq_g[3 * 8 + lane] = xelp_repack_w4_sym_u32(lw[3]);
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
        int b0 = t * chunk, b1 = std::min(n_blk32, b0 + chunk);
        if (b0 < b1) th[t] = std::thread(worker, b0, b1);
    }
    for (int t = 0; t < nt; ++t) if (th[t].joinable()) th[t].join();
}

// lm_head LM4_G32 (dtype=23): raw .qz4 32-lane linear SoA -> Xe-LP 16-lane SoA linear 0..15!
//   dst_qs: [2*n_blk32][K_g][4 u32][16 lanes] u32 (untouched linear 0..15 indices for 2 KiB u32 LUT!)
//   dst_sc: [2*n_blk32][K_g][16 lanes] u16
static inline void xelp_transpose_qz4_lm4_to_s16(
        const uint32_t * src_qs,
        const uint16_t * src_sc,
        uint32_t       * dst_qs,
        uint16_t       * dst_sc,
        int              n_blk32,
        int              K_g,
        int              n_threads = 8) {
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
                        dq_g[0 * 16 + lane] = lw[0];
                        dq_g[1 * 16 + lane] = lw[1];
                        dq_g[2 * 16 + lane] = lw[2];
                        dq_g[3 * 16 + lane] = lw[3];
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
        int b0 = t * chunk, b1 = std::min(n_blk32, b0 + chunk);
        if (b0 < b1) th[t] = std::thread(worker, b0, b1);
    }
    for (int t = 0; t < nt; ++t) if (th[t].joinable()) th[t].join();
}

// Pack row-major FP16 [M, K] (M % 16 == 0, K % 8 == 0) -> Xe-LP SIMD16 16-lane SoA [M/16][K/8][4][16] u32
static inline void xelp_pack_f16_to_s16(const uint16_t * src, uint32_t * dst, int M, int K) {
    const int M16 = M >> 4;
    const int K8  = K >> 3;
    for (int b16 = 0; b16 < M16; ++b16) {
        for (int g = 0; g < K8; ++g) {
            uint32_t * d_blk = dst + ((size_t) b16 * K8 + g) * 64ULL;
            for (int lane = 0; lane < 16; ++lane) {
                const uint16_t * row = src + (size_t)(b16 * 16 + lane) * K + g * 8;
                for (int s = 0; s < 4; ++s) {
                    d_blk[s * 16 + lane] = (uint32_t) row[2 * s] | ((uint32_t) row[2 * s + 1] << 16);
                }
            }
        }
    }
}

static inline void xelp_convert_bf16_to_f16_s16(const uint16_t * src_bf16, uint32_t * dst, int M, int K) {
    const int M16 = M >> 4;
    const int K8  = K >> 3;
    for (int b16 = 0; b16 < M16; ++b16) {
        for (int g = 0; g < K8; ++g) {
            uint32_t * d_blk = dst + ((size_t) b16 * K8 + g) * 64ULL;
            for (int lane = 0; lane < 16; ++lane) {
                const uint16_t * row = src_bf16 + (size_t)(b16 * 16 + lane) * K + g * 8;
                for (int s = 0; s < 4; ++s) {
                    const uint16_t h0 = xelp_f32_to_fp16(xelp_bf16_to_f32(row[2 * s]));
                    const uint16_t h1 = xelp_f32_to_fp16(xelp_bf16_to_f32(row[2 * s + 1]));
                    d_blk[s * 16 + lane] = (uint32_t) h0 | ((uint32_t) h1 << 16);
                }
            }
        }
    }
}

static inline void xelp_dequant_q8_0_to_f16_s16(const uint8_t * src_q8, uint32_t * dst, int M, int K) {
    const int M16 = M >> 4;
    const int K_g = K >> 5;
    const int K8  = K >> 3;
    for (int b16 = 0; b16 < M16; ++b16) {
        for (int lane = 0; lane < 16; ++lane) {
            const int r = b16 * 16 + lane;
            for (int g32 = 0; g32 < K_g; ++g32) {
                const uint8_t * bp = src_q8 + ((size_t) r * K_g + g32) * 34ULL;
                const float     d  = xelp_fp16_to_f32((uint16_t) bp[0] | ((uint16_t) bp[1] << 8));
                const int8_t  * qs = (const int8_t *)(bp + 2);
                for (int sub = 0; sub < 4; ++sub) {
                    uint32_t * d_blk = dst + ((size_t) b16 * K8 + (g32 * 4 + sub)) * 64ULL;
                    for (int s = 0; s < 4; ++s) {
                        const uint16_t h0 = xelp_f32_to_fp16(d * (float) qs[sub * 8 + 2 * s]);
                        const uint16_t h1 = xelp_f32_to_fp16(d * (float) qs[sub * 8 + 2 * s + 1]);
                        d_blk[s * 16 + lane] = (uint32_t) h0 | ((uint32_t) h1 << 16);
                    }
                }
            }
        }
    }
}

// Pack M_chunk rows (M_chunk % 8 == 0) of Q8_0 GGUF -> Xe-LP SIMD8 8-lane SoA W8A8_G32:
//   dst_qs: [M_chunk/8][K/32][8][8] u32 (block_read8)
//   dst_sc: [M_chunk/8][K/32][8] f16
static inline void xelp_pack_q8_0_chunk_to_s8_w8a8(
        const uint8_t * src, int M_chunk, int K,
        uint32_t      * dst_qs, uint16_t * dst_sc) {
    const int K_g = K >> 5;
    for (int r = 0; r < M_chunk; ++r) {
        const int b8   = r >> 3;
        const int lane = r & 7;
        const uint8_t * row_src = src + (size_t) r * K_g * 34ULL;
        for (int g = 0; g < K_g; ++g) {
            const uint8_t * bp = row_src + (size_t) g * 34ULL;
            dst_sc[((size_t) b8 * K_g + g) * 8ULL + lane] = (uint16_t) bp[0] | ((uint16_t) bp[1] << 8);
            uint32_t w[8];
            std::memcpy(w, bp + 2, 32);
            uint32_t * dq = dst_qs + ((size_t) b8 * K_g + g) * 64ULL;
            for (int s = 0; s < 8; ++s) dq[s * 8 + lane] = w[s];
        }
    }
}

// Pack M_chunk rows (M_chunk % 8 == 0) of BF16 -> Xe-LP SIMD8 8-lane SoA W8A8_G32
static inline void xelp_pack_bf16_chunk_to_s8_w8a8(
        const uint16_t * src, int M_chunk, int K,
        uint32_t       * dst_qs, uint16_t * dst_sc) {
    const int K_g = K >> 5;
    auto worker = [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const int b8   = r >> 3;
            const int lane = r & 7;
            const uint16_t * row_src = src + (size_t) r * K;
            for (int g = 0; g < K_g; ++g) {
                float fv[32];
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    const float v  = xelp_bf16_to_f32(row_src[g * 32 + j]);
                    fv[j] = v;
                    const float av = std::fabs(v);
                    if (av > amax) amax = av;
                }
                const uint16_t dh    = xelp_f32_to_fp16(amax / 127.0f);
                const float    d_eff = xelp_fp16_to_f32(dh);
                const float    isc   = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
                dst_sc[((size_t) b8 * K_g + g) * 8ULL + lane] = dh;

                uint8_t q8[32];
                for (int j = 0; j < 32; ++j) {
                    int qi = (int) std::nearbyintf(fv[j] * isc);
                    if (qi < -127) qi = -127;
                    if (qi >  127) qi =  127;
                    q8[j] = (uint8_t)(int8_t) qi;
                }
                uint32_t w[8];
                std::memcpy(w, q8, 32);
                uint32_t * dq = dst_qs + ((size_t) b8 * K_g + g) * 64ULL;
                for (int s = 0; s < 8; ++s) dq[s * 8 + lane] = w[s];
            }
        }
    };
    const int n_thr = (M_chunk >= 256) ? 8 : 1;
    if (n_thr == 1) { worker(0, M_chunk); return; }
    std::thread th[8];
    const int step = ((M_chunk / 8 + n_thr - 1) / n_thr) * 8;
    for (int t = 0; t < n_thr; ++t) {
        int r0 = t * step, r1 = std::min(M_chunk, r0 + step);
        if (r0 < r1) th[t] = std::thread(worker, r0, r1);
    }
    for (int t = 0; t < n_thr; ++t) if (th[t].joinable()) th[t].join();
}

// Pack M_chunk rows (M_chunk % 8 == 0) of Q4_0 GGUF -> Xe-LP SIMD8 8-lane SoA signed-shifted W4A8_G32!
static inline void xelp_pack_q4_0_chunk_to_s8_w4a8(
        const uint8_t * src, int M_chunk, int K,
        uint32_t      * dst_qs, uint16_t * dst_sc) {
    const int K_g = K >> 5;
    for (int r = 0; r < M_chunk; ++r) {
        const int b8   = r >> 3;
        const int lane = r & 7;
        const uint8_t * row_src = src + (size_t) r * K_g * 18ULL;
        for (int g = 0; g < K_g; ++g) {
            const uint8_t * bp = row_src + (size_t) g * 18ULL;
            dst_sc[((size_t) b8 * K_g + g) * 8ULL + lane] = (uint16_t) bp[0] | ((uint16_t) bp[1] << 8);
            const uint8_t * qs = bp + 2;
            uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
            for (int b = 0; b < 8; ++b) {
                w0 |= ((uint32_t)(qs[b]     & 0x0Fu)) << (b * 4);
                w1 |= ((uint32_t)(qs[b + 8] & 0x0Fu)) << (b * 4);
                w2 |= ((uint32_t)(qs[b]     >> 4   )) << (b * 4);
                w3 |= ((uint32_t)(qs[b + 8] >> 4   )) << (b * 4);
            }
            uint32_t * dq = dst_qs + ((size_t) b8 * K_g + g) * 32ULL;
            dq[0 * 8 + lane] = xelp_repack_w4_shifted_u32(w0);
            dq[1 * 8 + lane] = xelp_repack_w4_shifted_u32(w1);
            dq[2 * 8 + lane] = xelp_repack_w4_shifted_u32(w2);
            dq[3 * 8 + lane] = xelp_repack_w4_shifted_u32(w3);
        }
    }
}

// ============================================================================
// 2. Bounded ReadFile/OVERLAPPED tok_embd Reader (ZERO MapViewOfFile! 2.0 MiB Cache!)
// ============================================================================
struct XeLpTokEmbdReader {
    static constexpr size_t CACHE_SIZE = 512; // 512 * 4104 B = 2.00 MiB exact!
    static constexpr size_t CACHE_MASK = CACHE_SIZE - 1;

    struct Slot {
        int32_t  tok_id = -1;
        uint16_t row_f16[2048];
    };

    HANDLE   h_file     = INVALID_HANDLE_VALUE;
    uint64_t data_off   = 0;
    uint32_t vocab_size = 0;
    mutable std::vector<Slot> cache;

    bool open(const char * qz4_path, uint64_t embd_file_off, uint32_t n_vocab) {
        close();
        if (!qz4_path || !qz4_path[0] || n_vocab == 0) return false;
        h_file = xelp_create_file_read_utf8(qz4_path, FILE_FLAG_RANDOM_ACCESS);
        if (h_file == INVALID_HANDLE_VALUE) return false;
        data_off   = embd_file_off;
        vocab_size = n_vocab;
        cache.assign(CACHE_SIZE, Slot{});
        return true;
    }

    void close() {
        if (h_file != INVALID_HANDLE_VALUE) { CloseHandle(h_file); h_file = INVALID_HANDLE_VALUE; }
        data_off   = 0;
        vocab_size = 0;
        cache.clear();
        cache.shrink_to_fit();
    }

    ~XeLpTokEmbdReader() { close(); }

    void read_row(int32_t tok, float * dst_2048) const {
        if (h_file == INVALID_HANDLE_VALUE || tok < 0 || (uint32_t) tok >= vocab_size) {
            std::memset(dst_2048, 0, 2048 * sizeof(float));
            return;
        }
        const size_t idx = (size_t)((uint32_t) tok * 2654435761u) & CACHE_MASK;
        Slot & sl = cache[idx];
        if (sl.tok_id != tok) {
            const uint64_t off = data_off + (uint64_t) tok * 4096ULL;
            OVERLAPPED ov{};
            ov.Offset     = (DWORD)(off & 0xFFFFFFFFu);
            ov.OffsetHigh = (DWORD)(off >> 32);
            DWORD br = 0;
            if (ReadFile(h_file, sl.row_f16, 4096, &br, &ov) && br == 4096) {
                sl.tok_id = tok;
            } else {
                std::memset(dst_2048, 0, 2048 * sizeof(float));
                return;
            }
        }
        for (int d = 0; d < 2048; ++d) dst_2048[d] = xelp_fp16_to_f32(sl.row_f16[d]);
    }
};

// ============================================================================
// 3. QD=16 Win32 OVERLAPPED Async IQ4_NL PLE Table Reader (5.0 MiB RAM Cache!)
//    - 0 GPU VRAM, ZERO MapViewOfFile, 65,536-slot direct-mapped RAM cache (5.0 MiB)!
// ============================================================================
struct XeLpPleReader {
    static constexpr size_t CACHE_SIZE = 65536; // 65536 * 80 B = 5.0 MiB (Hard Gate #6!)
    static constexpr size_t CACHE_MASK = CACHE_SIZE - 1;
    static constexpr int    N_IO       = 16;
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

    XeLpPleReader() {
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
        FILE * fp = xelp_fopen_utf8(gguf_path, L"rb");
        if (!fp) return false;
        _fseeki64(fp, 0, SEEK_END);
        const int64_t fsz_i64 = _ftelli64(fp);
        if (fsz_i64 < 32) { std::fclose(fp); return false; }
        const uint64_t file_bytes = (uint64_t) fsz_i64;
        _fseeki64(fp, 0, SEEK_SET);

        char magic[4];
        uint32_t ver = 0; uint64_t nt = 0, nkv = 0;
        if (std::fread(magic, 1, 4, fp) != 4 || std::memcmp(magic, "GGUF", 4) != 0 ||
            std::fread(&ver, 4, 1, fp) != 1 || std::fread(&nt, 8, 1, fp) != 1 || std::fread(&nkv, 8, 1, fp) != 1 ||
            nt == 0 || nt > 100000ULL || nkv > 1000000ULL) {
            std::fclose(fp);
            return false;
        }
        bool parse_ok = true;
        auto rd_bytes = [&](void * dst, size_t n) -> bool {
            if (!parse_ok || std::fread(dst, 1, n, fp) != n) { parse_ok = false; return false; }
            return true;
        };
        auto rd_str = [&](std::string & s_out) -> bool {
            uint64_t l = 0;
            if (!rd_bytes(&l, 8) || l > (1ULL << 24)) { parse_ok = false; return false; }
            s_out.resize((size_t) l);
            if (l > 0 && !rd_bytes(s_out.data(), (size_t) l)) return false;
            return true;
        };
        auto skip_str = [&]() -> bool {
            uint64_t l = 0;
            if (!rd_bytes(&l, 8) || l > file_bytes || _fseeki64(fp, (int64_t) l, SEEK_CUR) != 0) {
                parse_ok = false; return false;
            }
            return true;
        };
        auto skip_val = [&](auto & self, uint32_t vt) -> bool {
            static const int sz[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
            if (!parse_ok) return false;
            if (vt == 8) return skip_str();
            if (vt == 9) {
                uint32_t et = 0; uint64_t n = 0;
                if (!rd_bytes(&et, 4) || !rd_bytes(&n, 8) || et >= 13) { parse_ok = false; return false; }
                if (sz[et] > 0) {
                    if (n > file_bytes / (uint64_t) sz[et] || _fseeki64(fp, (int64_t)(n * (uint64_t) sz[et]), SEEK_CUR) != 0) {
                        parse_ok = false; return false;
                    }
                    return true;
                }
                for (uint64_t i = 0; i < n; ++i) if (!self(self, et)) return false;
                return true;
            }
            if (vt >= 13 || sz[vt] <= 0 || _fseeki64(fp, sz[vt], SEEK_CUR) != 0) { parse_ok = false; return false; }
            return true;
        };

        uint64_t gguf_align = 32ULL;
        for (uint64_t i = 0; i < nkv && parse_ok; ++i) {
            std::string key;
            uint32_t vt = 0;
            if (!rd_str(key) || !rd_bytes(&vt, 4)) break;
            if (key == "general.alignment" && (vt == 4 || vt == 10)) {
                uint64_t av = 0;
                if (vt == 4) { uint32_t v32 = 0; if (!rd_bytes(&v32, 4)) break; av = v32; }
                else         { if (!rd_bytes(&av, 8)) break; }
                if (av >= 1 && av <= 65536ULL && (av & (av - 1ULL)) == 0ULL) gguf_align = av;
            } else {
                skip_val(skip_val, vt);
            }
        }
        uint64_t t_off = 0;
        bool found_valid_t0 = false;
        for (uint64_t i = 0; i < nt && parse_ok; ++i) {
            if (!skip_str()) break;
            uint32_t nd = 0;
            if (!rd_bytes(&nd, 4) || nd < 2 || nd > 4) { parse_ok = false; break; }
            uint64_t dims[4] = {1, 1, 1, 1};
            for (uint32_t d = 0; d < nd; ++d) {
                if (!rd_bytes(&dims[d], 8)) break;
            }
            uint32_t tt = 0; uint64_t off = 0;
            if (!rd_bytes(&tt, 4) || !rd_bytes(&off, 8)) break;
            if (i == 0) {
                // Validate IQ4_NL (GGML_TYPE_IQ4_NL == 20), row width == 128, trailing dims == 1
                if (tt != 20u || dims[0] != 128ULL || dims[1] == 0ULL || dims[2] != 1ULL || dims[3] != 1ULL) {
                    std::fprintf(stderr,
                        "[Quma-XeLP] PLE GGUF validation failed: need IQ4_NL (type=20) shape [128, rows], got type=%u dims=[%llu,%llu,%llu,%llu]\n",
                        tt, (unsigned long long) dims[0], (unsigned long long) dims[1],
                        (unsigned long long) dims[2], (unsigned long long) dims[3]);
                    parse_ok = false;
                    break;
                }
                n_rows = dims[1];
                t_off  = off;
                found_valid_t0 = true;
            }
        }
        const int64_t pos = _ftelli64(fp);
        std::fclose(fp);
        if (!parse_ok || !found_valid_t0 || pos < 0) { n_rows = 0; return false; }

        const uint64_t aligned_pos = (((uint64_t) pos + gguf_align - 1ULL) & ~(gguf_align - 1ULL));
        if (aligned_pos > file_bytes || t_off > file_bytes - aligned_pos) { n_rows = 0; return false; }
        data_start = aligned_pos + t_off;
        if (n_rows > (file_bytes - data_start) / 72ULL) {
            std::fprintf(stderr, "[Quma-XeLP] PLE GGUF truncated: need %llu rows x 72 B past offset %llu (file=%llu B)\n",
                         (unsigned long long) n_rows, (unsigned long long) data_start, (unsigned long long) file_bytes);
            n_rows = 0;
            return false;
        }

        for (int i = 0; i < N_IO; ++i) {
            h_io[i] = xelp_create_file_read_utf8(gguf_path, FILE_FLAG_RANDOM_ACCESS);
            if (h_io[i] == INVALID_HANDLE_VALUE) { close(); return false; }
        }
        cache.assign(CACHE_SIZE, CacheSlot{});
        stop_pool = false;
        job_gen   = 0;
        for (int i = 0; i < N_IO - 1; ++i) {
            workers[i] = std::thread(&XeLpPleReader::worker_loop, this, i + 1);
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
        cache.shrink_to_fit();
    }
    ~XeLpPleReader() { close(); }

    static inline size_t slot_of(uint64_t row) {
        return (size_t)((row * 11400714819323198485ULL) >> 48) & CACHE_MASK;
    }

    static inline void dequant_iq4nl_128(const uint8_t * blk_buf, float * dst) {
        for (int b = 0; b < 4; ++b) {
            const uint8_t * bp = blk_buf + b * 18;
            const uint16_t  dh = (uint16_t) bp[0] | ((uint16_t) bp[1] << 8);
            const float     d  = xelp_fp16_to_f32(dh);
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
                    const uint32_t vsz = hdr.ple_vocab_sizes[base + g];
                    const int idx = t * 16 + base + g;
                    if (vsz == 0u) {
                        std::memset(out_n2048 + (size_t) idx * 128, 0, 128 * sizeof(float));
                        continue;
                    }
                    const uint64_t r = (uint64_t)(mixed % (uint64_t) vsz) + (uint64_t) hdr.ple_offsets[base + g];
                    if (r >= n_rows) {
                        std::memset(out_n2048 + (size_t) idx * 128, 0, 128 * sizeof(float));
                        continue;
                    }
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
// 4. Target .qz4 Streaming Loader (<= 32 MiB Host Staging, ZERO MapViewOfFile!)
// ============================================================================
struct XeLpTargetAssets {
    XeLpTargetWeights weights{};
    XeLpTargetState   state{};
    XeLpTargetScratch scratch{};
    XeLpTokEmbdReader tok_embd_reader{}; // 2.0 MiB bounded ReadFile cache (ZERO MapViewOfFile!)
    XeLpPleReader     ple_reader{};      // 5.0 MiB bounded QD=16 OVERLAPPED cache (ZERO MapViewOfFile!)

    inline void read_tok_embd_row(int32_t tok, float * dst_2048) const {
        tok_embd_reader.read_row(tok, dst_2048);
    }
};

static inline bool xelp_is_packed_f16_tensor(const std::string & name) {
    return (name.size() >= 7 && name.compare(name.size() - 7, 7, ".router") == 0) ||
           (name.size() >= 7 && name.compare(name.size() - 7, 7, ".gdn_ba") == 0);
}

static inline const char * xelp_moe_mode_name(uint32_t mode) {
    switch (mode) {
        case QUMA_MOE_P2_DEEP14_VQ4D: return "p2-deep14 (L0..25 S8 + L26..39 S10 GU, All S10 DN)";
        case QUMA_MOE_P2_ZERO_VQ4D:   return "p2-zero (All S8 GU, All S10 DN)";
        case QUMA_MOE_P2_DEEP20_VQ4D: return "p2-deep20 (L0..19 S8 + L20..39 S10 GU, All S10 DN)";
        case QUMA_MOE_UHD_INT3:       return "uhd-int3 (All 40L 0-SLM INT3_2P1 3.0625b, 14.21 dB)";
        case QUMA_MOE_UHD_W4_SYM:     return "uhd-w4s (All 40L 0-SLM W4_SYM_G256 4.0625b, 19.66 dB)";
        case QUMA_MOE_UHD_MIX_2B3B:   return "uhd-2b3b (<=12 GiB: L0..19 GU 2B_SHIFT + Rest INT3_2P1)";
        case QUMA_MOE_UHD_MIX_3B4B:   return "uhd-3b4b (L0..19 GU INT3_2P1 + L20..39 GU & All DN W4_SYM)";
        default:                      return "other/legacy";
    }
}

static inline bool xelp_load_target_qz4(
        XeLpRuntime      & rt,
        const char       * quma_path,
        const char       * ple_gguf_path,
        XeLpTargetAssets & out,
        int32_t            max_ctx = 4096,
        int32_t            max_n   = XELP_DEFAULT_PREFILL_CHUNK) {
    auto t0 = std::chrono::steady_clock::now();

    FILE * fp = xelp_fopen_utf8(quma_path, L"rb");
    if (!fp) {
        std::fprintf(stderr, "[Quma-XeLP] Cannot open .quma file: %s\n", quma_path);
        return false;
    }
    if (std::fread(&out.weights.hdr, sizeof(QumaHeader), 1, fp) != 1 || out.weights.hdr.magic != QUMA_MAGIC ||
        (out.weights.hdr.version != 1 && out.weights.hdr.version != 2 && out.weights.hdr.version != 3)) {
        std::fprintf(stderr, "[Quma-XeLP] Invalid .quma header/version (%u) in %s\n",
                     out.weights.hdr.version, quma_path);
        std::fclose(fp);
        return false;
    }
    const QumaHeader & hdr = out.weights.hdr;
    std::printf("[Quma-XeLP] Loading .quma v%u (moe_mode=%u [%s], tensors=%u): %s\n",
                hdr.version, hdr.moe_mode, xelp_moe_mode_name(hdr.moe_mode), hdr.n_tensors, quma_path);

    std::vector<QumaTensorDesc> descs(hdr.n_tensors);
    _fseeki64(fp, (int64_t) hdr.dir_off, SEEK_SET);
    if (std::fread(descs.data(), sizeof(QumaTensorDesc), hdr.n_tensors, fp) != hdr.n_tensors) {
        std::fprintf(stderr, "[Quma-XeLP] Failed to read .quma tensor directory\n");
        std::fclose(fp);
        return false;
    }

    // Hard Gate #6: STRICT <= 32 MiB streaming staging (16 MiB raw + 16 MiB pinned, freed immediately post-load!)
    static constexpr size_t STAGE_HALF = XELP_LOAD_STAGE_HALF_BYTES; // 16 MiB
    std::vector<uint8_t> raw_stage(STAGE_HALF);
    uint8_t * pin_stage = (uint8_t *) rt.alloc.alloc_host_pinned(STAGE_HALF, "quma_stage_16m", 64);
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

    // Pre-sum exact sub-allocated TARGET_WEIGHTS bytes so the final bump slab wastes ~0 MiB!
    size_t target_sub_total = 0;
    for (const auto & d : descs) {
        if (d.flags & QUMA_FLAG_ON_CPU) continue;
        const bool is_moe = xelp_is_moe_dtype(d.dtype);
        if (!is_moe && d.nbytes < 80ULL * 1024ULL * 1024ULL) {
            target_sub_total += xelp_align_up((size_t) d.nbytes, XELP_PTR_ALIGN);
        }
    }
    if (target_sub_total > 0) rt.alloc.set_sub_budget(XeLpVramCat::TARGET_WEIGHTS, target_sub_total);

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
        const bool is_moe = xelp_is_moe_dtype(d.dtype);

        void * d_buf = (is_moe || d.nbytes >= 80ULL * 1024ULL * 1024ULL)
                     ? rt.alloc.alloc_device_raw((size_t) d.nbytes, XELP_PTR_ALIGN, XeLpVramCat::TARGET_WEIGHTS, d.name)
                     : rt.alloc.alloc_sub((size_t) d.nbytes, XeLpVramCat::TARGET_WEIGHTS, d.name);
        if (!d_buf) {
            rt.alloc.free_ptr(pin_stage);
            std::fclose(fp);
            return false;
        }

        if (d.dtype == QUMA_W4A8_G32_SOA || d.dtype == QUMA_LM4_G32_SOA || d.dtype == QUMA_UHD_W4_SYM_G32) {
            // Stream in <= 14 MiB blk32 chunks so PeakWorkingSet stays tightly bounded!
            const uint32_t M   = d.dims[0];
            const uint32_t K   = d.dims[1];
            const int      K_g = (int)(K >> 5);
            const int      n_blk32 = (int)(M >> 5);
            const size_t   blk32_qs_b = (size_t) K_g * 512ULL;
            const size_t   blk32_sc_b = (size_t) K_g * 64ULL;
            const int      max_chunk_blk32 = std::max(1, (int)((14ULL * 1024ULL * 1024ULL) / (blk32_qs_b + blk32_sc_b)));
            const bool     is_lm4   = (d.dtype == QUMA_LM4_G32_SOA);
            const bool     is_w4sym = (d.dtype == QUMA_UHD_W4_SYM_G32);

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
                if (is_lm4) {
                    xelp_transpose_qz4_lm4_to_s16(
                        (const uint32_t *) raw_stage.data(), (const uint16_t *)(raw_stage.data() + q_b),
                        (uint32_t *) pin_stage, (uint16_t *)(pin_stage + q_b), nb, K_g, 8);
                } else if (is_w4sym) {
                    xelp_transpose_qz4_w4sym_to_s8(
                        (const uint32_t *) raw_stage.data(), (const uint16_t *)(raw_stage.data() + q_b),
                        (uint32_t *) pin_stage, (uint16_t *)(pin_stage + q_b), nb, K_g, 8);
                } else {
                    xelp_transpose_qz4_w4a8_to_s8_shifted(
                        (const uint32_t *) raw_stage.data(), (const uint16_t *)(raw_stage.data() + q_b),
                        (uint32_t *) pin_stage, (uint16_t *)(pin_stage + q_b), nb, K_g, 8);
                }
                transpose_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tt0).count();

                if (!rt.copy_sync(d_qs_base + (size_t) b0 * blk32_qs_b, pin_stage, q_b) ||
                    !rt.copy_sync(d_sc_base + (size_t) b0 * blk32_sc_b, pin_stage + q_b, s_b)) {
                    rt.alloc.free_ptr(pin_stage);
                    std::fclose(fp);
                    return false;
                }
            }
            tmap[nm] = { d_buf, d.scales_off, M, K, d.dtype };
        } else if (d.dtype == QUMA_F16 && xelp_is_packed_f16_tensor(nm)) {
            const uint32_t M = d.dims[0];
            const uint32_t K = d.dims[1];
            if (d.nbytes > STAGE_HALF) {
                std::fprintf(stderr, "[Quma-XeLP] FATAL: packed F16 tensor %s (%llu B) exceeds 16 MiB staging!\n",
                             nm.c_str(), (unsigned long long) d.nbytes);
                rt.alloc.free_ptr(pin_stage); std::fclose(fp); return false;
            }
            _fseeki64(fp, (int64_t) file_off, SEEK_SET);
            if (std::fread(raw_stage.data(), 1, (size_t) d.nbytes, fp) != (size_t) d.nbytes) {
                rt.alloc.free_ptr(pin_stage); std::fclose(fp); return false;
            }
            xelp_pack_f16_to_s16((const uint16_t *) raw_stage.data(), (uint32_t *) pin_stage, (int) M, (int) K);
            if (!rt.copy_sync(d_buf, pin_stage, (size_t) d.nbytes)) {
                rt.alloc.free_ptr(pin_stage); std::fclose(fp); return false;
            }
            tmap[nm] = { d_buf, 0, M, K, d.dtype };
        } else {
            // Stream untouched raw bytes (16-lane SoA VQ4D-S8/S10 MoE, F32 norms, row-major F16 hc_inject)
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

    auto get_t = [&](const std::string & nm) -> const LoadedTensor & {
        auto it = tmap.find(nm);
        if (it == tmap.end()) {
            std::fprintf(stderr, "[Quma-XeLP] Missing required tensor in .qz4: %s\n", nm.c_str());
            std::abort();
        }
        return it->second;
    };
    auto get_wmat = [&](const std::string & nm) -> XeLpWMat {
        const auto & t = get_t(nm);
        return { t.d_ptr, (const uint16_t *)((const uint8_t *) t.d_ptr + t.sc_off), t.sc_off, t.M, t.K, t.dtype };
    };
    auto get_f16 = [&](const std::string & nm) -> XeLpF16Mat {
        const auto & t = get_t(nm);
        return { (const uint32_t *) t.d_ptr, t.M, t.K };
    };

    out.weights.head_hc_norm = (const float *) get_t("head.hc_norm").d_ptr;
    out.weights.head_hc_down = get_wmat("head.hc_down");
    out.weights.head_hc_up   = get_wmat("head.hc_up");
    out.weights.lm_head      = get_wmat("lm_head");

    int g_cnt = 0, a_cnt = 0;
    int s8_gu_cnt = 0, s10_gu_cnt = 0, uhd2b_gu_cnt = 0, uhdi3_gu_cnt = 0, uhdw4_gu_cnt = 0;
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
            lw.gdn_ba      = get_f16(p + "gdn_ba");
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
        lw.router       = get_f16(p + "router");
        lw.shexp_gu     = get_wmat(p + "shexp_gu");
        lw.shexp_dn     = get_wmat(p + "shexp_dn");
        lw.shexp_gate   = (const float   *) get_t(p + "shexp_gate").d_ptr;
        const auto & t_mgu = get_t(p + "moe_gu");
        const auto & t_mdn = get_t(p + "moe_dn");
        lw.moe_gu       = (const uint8_t *) t_mgu.d_ptr;
        lw.moe_dn       = (const uint8_t *) t_mdn.d_ptr;
        lw.moe_gu_dtype = t_mgu.dtype;
        lw.moe_dn_dtype = t_mdn.dtype;
        if      (lw.moe_gu_dtype == QUMA_VQ4D_S8_G256_SOA)  ++s8_gu_cnt;
        else if (lw.moe_gu_dtype == QUMA_VQ4D_S10_G256_SOA) ++s10_gu_cnt;
        else if (lw.moe_gu_dtype == QUMA_UHD_2B_SHIFT_G256) ++uhd2b_gu_cnt;
        else if (lw.moe_gu_dtype == QUMA_UHD_INT3_2P1_G256) ++uhdi3_gu_cnt;
        else if (lw.moe_gu_dtype == QUMA_UHD_W4_SYM_G256)   ++uhdw4_gu_cnt;
        if (!xelp_is_moe_dtype(lw.moe_gu_dtype) || !xelp_is_moe_dtype(lw.moe_dn_dtype) ||
            lw.moe_dn_dtype == QUMA_VQ4D_S8_G256_SOA) {
            std::fprintf(stderr, "[Quma-XeLP] FATAL: Layer %d unsupported MoE dtype (gu=%u, dn=%u)!\n",
                         L, lw.moe_gu_dtype, lw.moe_dn_dtype);
            return false;
        }
    }

    // Open bounded ReadFile/OVERLAPPED tok_embd reader (2.0 MiB cache, ZERO MapViewOfFile!)
    if (cpu_tok_embd_sz > 0) {
        if (out.tok_embd_reader.open(quma_path, cpu_tok_embd_off, hdr.vocab_size)) {
            std::printf("[Quma-XeLP] Opened bounded ReadFile tok_embd reader (2.0 MiB cache, ZERO MapViewOfFile, 0 GPU VRAM)\n");
        }
    }

    // Open lazy QD=16 async PLE IQ4_NL reader (5.0 MiB cache, ZERO MapViewOfFile!)
    if (ple_gguf_path && ple_gguf_path[0]) {
        if (out.ple_reader.open(ple_gguf_path)) {
            std::printf("[Quma-XeLP] Opened QD=16 OVERLAPPED PLE IQ4_NL reader (%llu rows, 5.0 MiB cache, 0 GPU VRAM)\n",
                        (unsigned long long) out.ple_reader.n_rows);
        } else {
            std::fprintf(stderr, "[Quma-XeLP] ERROR: Failed to open/validate explicit --ple GGUF: %s\n", ple_gguf_path);
            return false;
        }
    }

    // Allocate Target State Arena
    const size_t ssm_b   = 30ULL * 32 * 128 * 128 * 4;
    const size_t conv_b  = 30ULL * 3 * 8192 * 4;
    const size_t pconv_b = 9ULL * 8192 * 4;
    const size_t kv_one  = (size_t) max_ctx * 2 * 256 * 2;
    const size_t kv_b    = 10ULL * 2 * kv_one;
    const size_t st_tot  = ssm_b + conv_b + pconv_b + kv_b + 65536;

    out.state.max_ctx      = max_ctx;
    out.state.state_bytes  = st_tot;
    out.state.d_state_base = rt.alloc.alloc_device_raw(st_tot, XELP_PTR_ALIGN, XeLpVramCat::TARGET_STATE, "target_state");
    if (!out.state.d_state_base) return false;
    rt.zero_device_sync(out.state.d_state_base, st_tot);

    uint8_t * stp = (uint8_t *) out.state.d_state_base;
    auto st_alloc = [&](size_t nb) -> void * {
        void * p = stp; stp += xelp_align_up(nb); return p;
    };
    for (int i = 0; i < 30; ++i) out.state.d_gdn_ssm[i]  = (float *) st_alloc(32ULL * 128 * 128 * 4);
    for (int i = 0; i < 30; ++i) out.state.d_gdn_conv[i] = (float *) st_alloc(3ULL * 8192 * 4);
    out.state.d_ple_conv = (float *) st_alloc(9ULL * 8192 * 4);
    for (int i = 0; i < 10; ++i) out.state.d_kv_k[i] = (uint16_t *) st_alloc(kv_one);
    for (int i = 0; i < 10; ++i) out.state.d_kv_v[i] = (uint16_t *) st_alloc(kv_one);

    // Allocate Target Scratch Arena (sized tightly to max_n: 56 MiB @ N=64, 34 MiB @ N=16!)
    const size_t sc_tot = xelp_target_scratch_bytes(max_n);
    out.scratch.max_n          = max_n;
    out.scratch.scratch_bytes  = sc_tot;
    out.scratch.d_scratch_base = rt.alloc.alloc_device_raw(sc_tot, XELP_PTR_ALIGN, XeLpVramCat::TARGET_SCRATCH, "target_scratch");
    if (!out.scratch.d_scratch_base) return false;

    uint8_t * scp = (uint8_t *) out.scratch.d_scratch_base;
    auto sc_alloc = [&](size_t nb) -> void * {
        void * p = scp;
        scp += xelp_align_up(nb);
        if ((size_t)(scp - (uint8_t *) out.scratch.d_scratch_base) > sc_tot) {
            std::fprintf(stderr, "[Quma-XeLP] FATAL: Target scratch arena overflow (> %.2f MiB)\n",
                         sc_tot / 1048576.0);
            std::abort();
        }
        return p;
    };
    auto & sc = out.scratch;
    sc.d_signs_in          = (float      *) sc_alloc(2048 * 4);
    sc.d_signs_mid         = (float      *) sc_alloc(512 * 4);
    sc.d_embd              = (float      *) sc_alloc((size_t) max_n * 2048 * 4);
    sc.d_ple_emb           = (float      *) sc_alloc((size_t) max_n * 2048 * 4);
    sc.d_ple_key           = (float      *) sc_alloc((size_t) max_n * 8192 * 4);
    sc.d_ple_val           = (float      *) sc_alloc((size_t) max_n * 2048 * 4);
    sc.d_ple_gated         = (float      *) sc_alloc((size_t) max_n * 8192 * 4);
    sc.d_ple_cin           = (float      *) sc_alloc((size_t) max_n * 8192 * 4);
    sc.d_res_hc            = (float      *) sc_alloc((size_t) max_n * 8192 * 4);
    sc.d_xn                = (float      *) sc_alloc((size_t) max_n * 8192 * 4);
    sc.d_hc_lo             = (float      *) sc_alloc((size_t) max_n * 256 * 4);
    sc.d_hc_lo_q8          = (uint32_t   *) sc.d_hc_lo;
    sc.d_hc_lo_sc          = (float      *)((uint8_t *) sc.d_hc_lo + xelp_align_up((size_t) max_n * 256ULL));
    sc.d_splitk_buf        = (float      *) sc_alloc(xelp_splitk_buf_bytes(max_n));
    sc.d_hc_inj            = (float      *) sc_alloc((size_t) max_n * 4 * 4);
    sc.d_hc_inj_part       = (float      *) sc_alloc((size_t) max_n * 16 * 4);
    sc.d_mixed             = (float      *) sc_alloc((size_t) max_n * 2048 * 4);
    sc.d_qkvz              = (float      *) sc_alloc((size_t) max_n * 12288 * 4);
    sc.d_ba                = (float      *) sc_alloc((size_t) max_n * 64 * 4);
    sc.d_conv_out          = (float      *) sc_alloc((size_t) max_n * 8192 * 4);
    sc.d_attn_tmp          = (float      *) sc_alloc((size_t) max_n * 4096 * 4);
    sc.d_attn_o            = (float      *) sc_alloc((size_t) max_n * 4096 * 4);
    sc.d_gqa_part_o        = sc.d_splitk_buf;
    sc.d_gqa_part_ml       = (XeLpFloat2 *) sc_alloc(8ULL * 16 * 64 * sizeof(XeLpFloat2));
    sc.d_block_out         = (float      *) sc_alloc((size_t) max_n * 2048 * 4);
    sc.d_router_l          = (float      *) sc_alloc((size_t) max_n * 256 * 4);
    sc.d_shexp_gu          = (float      *) sc_alloc((size_t) max_n * 1024 * 4);
    sc.d_shexp_m           = (float      *) sc_alloc((size_t) max_n * 512 * 4);
    sc.d_shexp_o           = (float      *) sc_alloc((size_t) max_n * 2048 * 4);
    sc.d_x_q8              = (uint32_t   *) sc_alloc((size_t) max_n * 256 * 8 * 4);
    sc.d_x_sc              = (float      *) sc_alloc((size_t) max_n * 256 * 4);
    sc.d_moe_xq8           = (int32_t    *) sc_alloc((size_t) max_n * 512 * 4);
    sc.d_moe_xsc           = (float      *) sc_alloc((size_t) max_n * 8 * 4);
    sc.d_hmid              = (float      *) sc_alloc((size_t) max_n * 8 * 512 * 4);
    sc.d_hq8_flat          = (int32_t    *) sc_alloc((size_t) max_n * 8 * 128 * 4);
    sc.d_hsc               = (float      *) sc_alloc((size_t) max_n * 8 * 2 * 4);
    sc.d_n_uniq            = (int32_t    *) sc_alloc(16);
    sc.d_ue                = (int32_t    *) sc_alloc((size_t) max_n * 8 * 4);
    sc.d_uo                = (int32_t    *) sc_alloc((size_t) max_n * 8 * 4);
    sc.d_uc                = (int32_t    *) sc_alloc((size_t) max_n * 8 * 4);
    sc.d_pt                = (int32_t    *) sc_alloc((size_t) max_n * 8 * 4);
    sc.d_tpid              = (int32_t    *) sc_alloc((size_t) max_n * 8 * 4);
    sc.d_pw                = (float      *) sc_alloc((size_t) max_n * 8 * 4);
    sc.d_moe_pairs         = (float      *) sc_alloc((size_t) max_n * 8 * 2048 * 4);
    sc.d_tap_feats         = (float      *) sc_alloc((size_t) max_n * 10240 * 4);
    sc.d_gdn_qkv_save_all  = (float      *) sc_alloc(30ULL * 8 * 8192 * 4);
    sc.d_gdn_conv_save_all = (float      *) sc_alloc(30ULL * 8 * 8192 * 4);
    sc.d_gdn_ba_save_all   = (float      *) sc_alloc(30ULL * 8 * 64 * 4);
    sc.d_gdn_ab_all30      = (float      *) sc_alloc(30ULL * 64 * 4);
    sc.d_logits            = (float      *) sc_alloc(8ULL * 248320 * 4);
    sc.d_top1              = (int32_t    *) sc_alloc((size_t) max_n * 4);
    sc.d_top1_v            = (float      *) sc_alloc((size_t) max_n * 4);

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

    std::vector<float> s_in(2048), s_mid(512);
    xelp_make_rademacher(s_in.data(),  2048, hdr.fwht_seed_in);
    xelp_make_rademacher(s_mid.data(), 512,  hdr.fwht_seed_mid);
    rt.copy_sync(sc.d_signs_in,  s_in.data(),  2048 * 4);
    rt.copy_sync(sc.d_signs_mid, s_mid.data(), 512  * 4);

    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[Quma-XeLP] Loaded .quma target in %.2f s (GU: 2B=%d INT3=%d W4S=%d S8=%d S10=%d | lm_head=%u | repack=%.1f ms | scratch=%.2f/%.2f MiB | max_n=%d)\n",
                load_s, uhd2b_gu_cnt, uhdi3_gu_cnt, uhdw4_gu_cnt, s8_gu_cnt, s10_gu_cnt, out.weights.lm_head.dtype,
                transpose_ms, (scp - (uint8_t *) sc.d_scratch_base) / 1048576.0, sc_tot / 1048576.0, max_n);
    return true;
}

// ============================================================================
// 5. DFlash2 Streaming Loader (BF16 Safetensors / Q8_0 GGUF / Q4_0 GGUF)
//    - Hard Gate #6 Compliant: ZERO MapViewOfFile! Streams every tensor via FILE*
//      in <= 16 MiB chunks into 3 <= 128 MiB GPU device slabs (<= 32 MiB host peak!)
//    - Exposes sel_prev_file_off / sel_next_file_off for XeLpSelectorReader!
// ============================================================================
struct XeLpDFlash2Assets {
    XeLpDFlash2Weights weights{};
    XeLpDFlash2State   state{};
    XeLpDFlash2Scratch scratch{};
    std::string        file_path;
    uint64_t           sel_prev_file_off = 0;
    uint64_t           sel_next_file_off = 0;
    void             * d_weight_slabs[3] = {};
};

static inline bool xelp_load_dflash2(
        XeLpRuntime       & rt,
        const char        * path,
        XeLpDFlash2Assets & out) {
    auto t0 = std::chrono::steady_clock::now();
    out.file_path = path ? path : "";

    FILE * fp = xelp_fopen_utf8(path, L"rb");
    if (!fp) {
        std::fprintf(stderr, "[Quma-XeLP] DFlash2: cannot open %s\n", path ? path : "");
        return false;
    }
    _fseeki64(fp, 0, SEEK_END);
    const uint64_t fsz = (uint64_t) _ftelli64(fp);
    _fseeki64(fp, 0, SEEK_SET);
    if (fsz < 16) { std::fclose(fp); return false; }

    uint8_t magic8[8] = {};
    if (std::fread(magic8, 1, 8, fp) != 8) { std::fclose(fp); return false; }
    const bool is_gguf = (std::memcmp(magic8, "GGUF", 4) == 0);

    std::unordered_map<std::string, uint64_t> st_offs;
    struct GgufTInfo { uint32_t tt; uint64_t off; };
    std::unordered_map<std::string, GgufTInfo> gguf_tmap;
    uint64_t gguf_data_start = 0;

    if (!is_gguf) {
        uint64_t hlen = 0;
        std::memcpy(&hlen, magic8, 8);
        if (hlen == 0 || hlen > 64ULL * 1024 * 1024 || 8ULL + hlen >= fsz) {
            std::fprintf(stderr, "[Quma-XeLP] DFlash2: invalid safetensors header\n");
            std::fclose(fp);
            return false;
        }
        std::string jstr((size_t) hlen, '\0');
        if (std::fread(jstr.data(), 1, (size_t) hlen, fp) != (size_t) hlen) {
            std::fclose(fp);
            return false;
        }
        const uint64_t st_data = 8ULL + hlen;

        auto bind_st = [&](const std::string & key) -> uint64_t {
            const std::string qk = "\"" + key + "\"";
            size_t p = jstr.find(qk);
            if (p == std::string::npos) {
                std::fprintf(stderr, "[Quma-XeLP] DFlash2 safetensors missing key: %s\n", key.c_str());
                std::abort();
            }
            size_t dob  = jstr.find("\"data_offsets\"", p);
            size_t lb   = jstr.find('[', dob);
            uint64_t o0 = (uint64_t) std::strtoull(jstr.c_str() + lb + 1, nullptr, 10);
            st_offs[key] = st_data + o0;
            return st_data + o0;
        };
        out.weights.is_w8         = true;
        out.weights.use_f16_small = true;
        out.weights.sel_fmt       = XeLpSelFmt::BF16;
        out.sel_prev_file_off     = bind_st("candidate_selector.predecessor_codebook");
        out.sel_next_file_off     = bind_st("candidate_selector.successor_codebook");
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
        _fseeki64(fp, 4, SEEK_SET);
        uint32_t ver = 0; uint64_t nt = 0, nkv = 0;
        std::fread(&ver, 4, 1, fp);
        std::fread(&nt,  8, 1, fp);
        std::fread(&nkv, 8, 1, fp);
        auto rd_str = [&]() -> std::string {
            uint64_t l = 0; std::fread(&l, 8, 1, fp);
            std::string s((size_t) l, '\0');
            if (l > 0) std::fread(s.data(), 1, (size_t) l, fp);
            return s;
        };
        auto skip_val = [&](auto & self, uint32_t vt) -> void {
            static const int sz[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
            if (vt == 8) { uint64_t l = 0; std::fread(&l, 8, 1, fp); _fseeki64(fp, (int64_t) l, SEEK_CUR); return; }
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
            std::string k = rd_str();
            uint32_t vt = 0; std::fread(&vt, 4, 1, fp);
            if (k == "dflash.attention.causal" && vt == 7) { uint8_t b = 1; std::fread(&b, 1, 1, fp); out.weights.causal = b ? 1 : 0; }
            else if (k == "dflash.attention.sliding_window" && vt == 4) { uint32_t v = 2048; std::fread(&v, 4, 1, fp); out.weights.swa = (int32_t) v; }
            else if (k == "dflash.rope.freq_base" && vt == 6) { std::fread(&out.weights.rope_theta, 4, 1, fp); }
            else if (k == "dflash.attention.layer_norm_rms_epsilon" && vt == 6) { std::fread(&out.weights.rms_eps, 4, 1, fp); }
            else if (k == "tokenizer.ggml.mask_token_id" && vt == 4) { uint32_t v = 248077; std::fread(&v, 4, 1, fp); out.weights.mask_token_id = (int32_t) v; }
            else if (k == "dflash.target_layers" && vt == 9) {
                uint32_t et = 0; uint64_t n = 0;
                std::fread(&et, 4, 1, fp); std::fread(&n, 8, 1, fp);
                for (uint64_t j = 0; j < n; ++j) {
                    int32_t lid = 0; std::fread(&lid, 4, 1, fp);
                    if (j < 5) out.weights.target_layers[j] = lid;
                }
            } else skip_val(skip_val, vt);
        }
        for (uint64_t i = 0; i < nt; ++i) {
            std::string nm = rd_str();
            uint32_t nd = 0; std::fread(&nd, 4, 1, fp);
            for (uint32_t d = 0; d < nd; ++d) { uint64_t dm = 0; std::fread(&dm, 8, 1, fp); }
            uint32_t tt = 0; uint64_t off = 0;
            std::fread(&tt, 4, 1, fp); std::fread(&off, 8, 1, fp);
            gguf_tmap[nm] = { tt, off };
        }
        gguf_data_start = ((uint64_t) _ftelli64(fp) + 31ULL) & ~31ULL;
        const uint32_t main_tt = gguf_tmap.at("fc.weight").tt;
        if (main_tt != 2 && main_tt != 8) {
            std::fprintf(stderr, "[Quma-XeLP] DFlash2: unsupported GGUF tensor type %u (need Q4_0=2 or Q8_0=8)\n", main_tt);
            std::fclose(fp);
            return false;
        }
        out.weights.is_w8         = (main_tt == 8);
        out.weights.use_f16_small = out.weights.is_w8;
        out.weights.sel_fmt       = (gguf_tmap.at("selector_predecessor.weight").tt == 8) ? XeLpSelFmt::Q8_0 : XeLpSelFmt::Q4_0;
        out.sel_prev_file_off     = gguf_data_start + gguf_tmap.at("selector_predecessor.weight").off;
        out.sel_next_file_off     = gguf_data_start + gguf_tmap.at("selector_successor.weight").off;
    }

    const bool is_w8     = out.weights.is_w8;
    const bool f16_small = out.weights.use_f16_small;
    auto w_bytes = [&](int M, int K) -> size_t {
        return xelp_align_up((size_t) M * (K / 32) * (is_w8 ? 34ULL : 18ULL));
    };
    auto layer_bytes = [&]() -> size_t {
        return xelp_align_up(2048 * 4) * 2 +
               xelp_align_up(2 * 2 * 2048 * 4) * 2 +
               xelp_align_up(128 * 4) * 2 +
               (f16_small ? xelp_align_up(512 * 2048 * 2) : w_bytes(512, 2048)) * 2 +
               w_bytes(2560, 2048) + w_bytes(2048, 2048) + w_bytes(12288, 2048) + w_bytes(2048, 6144);
    };
    const size_t hdr_bytes = xelp_align_up(2048 * 4) * 2 +
                             w_bytes(2048, 10240) +
                             (f16_small ? xelp_align_up(256 * 2048 * 2) : w_bytes(256, 2048));
    const size_t lyr_b     = layer_bytes();
    const size_t slab_sz[3] = { hdr_bytes + 2 * lyr_b, 2 * lyr_b, lyr_b };

    for (int s = 0; s < 3; ++s) {
        char tag[32];
        std::snprintf(tag, sizeof(tag), "df2_weights_slab%d", s);
        out.d_weight_slabs[s] = rt.alloc.alloc_device_raw(slab_sz[s], XELP_PTR_ALIGN, XeLpVramCat::DF2_WEIGHTS, tag);
        if (!out.d_weight_slabs[s]) { std::fclose(fp); return false; }
    }

    // Hard Gate #6: STRICT <= 32 MiB host staging (16 MiB raw + 16 MiB pinned) -- freed immediately post-load!
    static constexpr size_t STAGE_HALF = XELP_LOAD_STAGE_HALF_BYTES; // 16 MiB
    std::vector<uint8_t> raw_stage(STAGE_HALF);
    uint8_t * pin_stage = (uint8_t *) rt.alloc.alloc_host_pinned(STAGE_HALF, "df2_stage_16m", 64);
    if (!pin_stage) { std::fclose(fp); return false; }

    auto file_off_of = [&](const std::string & st_k, const std::string & g_k) -> uint64_t {
        return !is_gguf ? st_offs.at(st_k) : (gguf_data_start + gguf_tmap.at(g_k).off);
    };
    auto read_at = [&](uint64_t off, void * dst, size_t nb) -> bool {
        _fseeki64(fp, (int64_t) off, SEEK_SET);
        return std::fread(dst, 1, nb, fp) == nb;
    };

    auto stream_f32 = [&](uint8_t * dev_base, size_t & cur, const std::string & st_k, const std::string & g_k, size_t n) -> const float * {
        const size_t off = cur;
        const uint64_t foff = file_off_of(st_k, g_k);
        if (!is_gguf) {
            if (!read_at(foff, raw_stage.data(), n * 2)) std::abort();
            const uint16_t * src = (const uint16_t *) raw_stage.data();
            float * dst = (float *) pin_stage;
            for (size_t i = 0; i < n; ++i) dst[i] = xelp_bf16_to_f32(src[i]);
        } else {
            if (!read_at(foff, pin_stage, n * 4)) std::abort();
        }
        if (!rt.copy_sync(dev_base + off, pin_stage, n * 4)) std::abort();
        cur += xelp_align_up(n * 4);
        return (const float *)(dev_base + off);
    };

    auto stream_f16_s16 = [&](uint8_t * dev_base, size_t & cur, const std::string & st_k, const std::string & g_k, int M, int K) -> XeLpF16Mat {
        const size_t off = cur;
        const uint64_t foff = file_off_of(st_k, g_k);
        if (!is_gguf) {
            const size_t src_b = (size_t) M * K * 2;
            if (!read_at(foff, raw_stage.data(), src_b)) std::abort();
            xelp_convert_bf16_to_f16_s16((const uint16_t *) raw_stage.data(), (uint32_t *) pin_stage, M, K);
        } else {
            const size_t src_b = (size_t) M * (K / 32) * 34ULL;
            if (!read_at(foff, raw_stage.data(), src_b)) std::abort();
            xelp_dequant_q8_0_to_f16_s16(raw_stage.data(), (uint32_t *) pin_stage, M, K);
        }
        const size_t dst_b = (size_t) M * K * 2;
        if (!rt.copy_sync(dev_base + off, pin_stage, dst_b)) std::abort();
        cur += xelp_align_up(dst_b);
        return { (const uint32_t *)(dev_base + off), (uint32_t) M, (uint32_t) K };
    };

    // Stream rows [row_dst_off .. row_dst_off + M_src) of a quantized matrix into GPU dev_mat_base
    // in <= 14 MiB row chunks (multiples of 8 rows for 8-lane SoA!)
    auto stream_q_rows = [&](uint8_t * dev_mat_base, int M_tot, int K,
                             int row_dst_off, int M_src, uint64_t foff) {
        const int    K_g      = K >> 5;
        const size_t qs_tot_b = (size_t) M_tot * (is_w8 ? (size_t) K : (size_t) K / 2);
        const size_t row_qs_b = is_w8 ? (size_t) K : (size_t) K / 2;
        const size_t row_sc_b = (size_t) K_g * 2ULL;
        const size_t src_row_b = !is_gguf ? ((size_t) K * 2ULL)
                                          : ((size_t) K_g * (is_w8 ? 34ULL : 18ULL));
        const size_t max_row_b = std::max(src_row_b, row_qs_b + row_sc_b);
        int chunk_rows = (int)((14ULL * 1024ULL * 1024ULL) / max_row_b);
        chunk_rows = std::max(8, chunk_rows & ~7);

        for (int r0 = 0; r0 < M_src; r0 += chunk_rows) {
            const int nr = std::min(chunk_rows, M_src - r0);
            if (!read_at(foff + (uint64_t) r0 * src_row_b, raw_stage.data(), (size_t) nr * src_row_b)) std::abort();
            const size_t q_b = (size_t) nr * row_qs_b;
            const size_t s_b = (size_t) nr * row_sc_b;
            if (!is_gguf) {
                xelp_pack_bf16_chunk_to_s8_w8a8((const uint16_t *) raw_stage.data(), nr, K,
                                                (uint32_t *) pin_stage, (uint16_t *)(pin_stage + q_b));
            } else if (is_w8) {
                xelp_pack_q8_0_chunk_to_s8_w8a8(raw_stage.data(), nr, K,
                                                (uint32_t *) pin_stage, (uint16_t *)(pin_stage + q_b));
            } else {
                xelp_pack_q4_0_chunk_to_s8_w4a8(raw_stage.data(), nr, K,
                                                (uint32_t *) pin_stage, (uint16_t *)(pin_stage + q_b));
            }
            const size_t dst_q_off = (size_t)(row_dst_off + r0) * row_qs_b;
            const size_t dst_s_off = qs_tot_b + (size_t)(row_dst_off + r0) * row_sc_b;
            if (!rt.copy_sync(dev_mat_base + dst_q_off, pin_stage,       q_b) ||
                !rt.copy_sync(dev_mat_base + dst_s_off, pin_stage + q_b, s_b)) {
                std::abort();
            }
        }
    };

    auto stream_q_mat = [&](uint8_t * dev_base, size_t & cur, const std::string & st_k, const std::string & g_k, int M, int K) -> XeLpWMat {
        const size_t off = cur;
        const size_t qs_b = (size_t) M * (is_w8 ? (size_t) K : (size_t) K / 2);
        stream_q_rows(dev_base + off, M, K, 0, M, file_off_of(st_k, g_k));
        cur += w_bytes(M, K);
        return { dev_base + off, (const uint16_t *)(dev_base + off + qs_b), qs_b,
                 (uint32_t) M, (uint32_t) K, is_w8 ? QUMA_W8A8_G32_SOA : QUMA_W4A8_G32_SOA };
    };

    auto load_layer = [&](int L, uint8_t * dev_base, size_t & cur) {
        const std::string sp = "layers." + std::to_string(L) + ".";
        const std::string gp = "blk."    + std::to_string(L) + ".";
        auto & lw = out.weights.layers[L];

        lw.attn_norm      = stream_f32(dev_base, cur, sp + "input_layernorm.weight", gp + "attn_norm.weight", 2048);
        lw.attn_conv_base = stream_f32(dev_base, cur, sp + "attention_conv.base_kernel", gp + "attn_conv_base", 2 * 2 * 2048);
        if (f16_small) lw.attn_conv_proj_f16 = stream_f16_s16(dev_base, cur, sp + "attention_conv.kernel_projection.weight", gp + "attn_conv_proj.weight", 512, 2048);
        else           lw.attn_conv_proj_w4  = stream_q_mat(dev_base, cur, sp + "attention_conv.kernel_projection.weight", gp + "attn_conv_proj.weight", 512, 2048);
        lw.attn_q_norm = stream_f32(dev_base, cur, sp + "self_attn.q_norm.weight", gp + "attn_q_norm.weight", 128);
        lw.attn_k_norm = stream_f32(dev_base, cur, sp + "self_attn.k_norm.weight", gp + "attn_k_norm.weight", 128);

        // Fused attn_qkv [2560, 2048] + zero-copy [512, 2048] K+V slice at row_off = 2048 (multiple of 8!)
        const size_t qkv_off = cur;
        const size_t qkv_qs  = (size_t) 2560 * (is_w8 ? 2048ULL : 1024ULL);
        stream_q_rows(dev_base + qkv_off, 2560, 2048, 0,    2048, file_off_of(sp + "self_attn.q_proj.weight", gp + "attn_q.weight"));
        stream_q_rows(dev_base + qkv_off, 2560, 2048, 2048, 256,  file_off_of(sp + "self_attn.k_proj.weight", gp + "attn_k.weight"));
        stream_q_rows(dev_base + qkv_off, 2560, 2048, 2304, 256,  file_off_of(sp + "self_attn.v_proj.weight", gp + "attn_v.weight"));
        cur += w_bytes(2560, 2048);
        lw.attn_qkv = { dev_base + qkv_off, (const uint16_t *)(dev_base + qkv_off + qkv_qs), qkv_qs,
                        2560, 2048, is_w8 ? QUMA_W8A8_G32_SOA : QUMA_W4A8_G32_SOA };
        const size_t kv_qs_off = 2048ULL * (is_w8 ? 2048ULL : 1024ULL);
        const size_t kv_sc_off = 2048ULL * (2048ULL / 32ULL) * 2ULL;
        lw.attn_kv_slice = {
            dev_base + qkv_off + kv_qs_off,
            (const uint16_t *)(dev_base + qkv_off + qkv_qs + kv_sc_off),
            (qkv_qs - kv_qs_off) + kv_sc_off,
            512, 2048, lw.attn_qkv.dtype
        };

        lw.attn_o = stream_q_mat(dev_base, cur, sp + "self_attn.o_proj.weight", gp + "attn_output.weight", 2048, 2048);
        lw.ffn_norm      = stream_f32(dev_base, cur, sp + "post_attention_layernorm.weight", gp + "ffn_norm.weight", 2048);
        lw.ffn_conv_base = stream_f32(dev_base, cur, sp + "mlp_conv.base_kernel", gp + "ffn_conv_base", 2 * 2 * 2048);
        if (f16_small) lw.ffn_conv_proj_f16 = stream_f16_s16(dev_base, cur, sp + "mlp_conv.kernel_projection.weight", gp + "ffn_conv_proj.weight", 512, 2048);
        else           lw.ffn_conv_proj_w4  = stream_q_mat(dev_base, cur, sp + "mlp_conv.kernel_projection.weight", gp + "ffn_conv_proj.weight", 512, 2048);

        // Fused ffn_gu [12288, 2048]
        const size_t gu_off = cur;
        const size_t gu_qs  = (size_t) 12288 * (is_w8 ? 2048ULL : 1024ULL);
        stream_q_rows(dev_base + gu_off, 12288, 2048, 0,    6144, file_off_of(sp + "mlp.gate_proj.weight", gp + "ffn_gate.weight"));
        stream_q_rows(dev_base + gu_off, 12288, 2048, 6144, 6144, file_off_of(sp + "mlp.up_proj.weight",   gp + "ffn_up.weight"));
        cur += w_bytes(12288, 2048);
        lw.ffn_gu = { dev_base + gu_off, (const uint16_t *)(dev_base + gu_off + gu_qs), gu_qs,
                      12288, 2048, is_w8 ? QUMA_W8A8_G32_SOA : QUMA_W4A8_G32_SOA };

        lw.ffn_down = stream_q_mat(dev_base, cur, sp + "mlp.down_proj.weight", gp + "ffn_down.weight", 2048, 6144);
    };

    // Slab 0 (Header + L0..L1), Slab 1 (L2..L3), Slab 2 (L4)
    {
        size_t cur = 0;
        uint8_t * d0 = (uint8_t *) out.d_weight_slabs[0];
        out.weights.enc_output_norm = stream_f32(d0, cur, "hidden_norm.weight", "enc.output_norm.weight", 2048);
        out.weights.fc              = stream_q_mat(d0, cur, "fc.weight", "fc.weight", 2048, 10240);
        out.weights.output_norm     = stream_f32(d0, cur, "norm.weight", "output_norm.weight", 2048);
        if (f16_small) out.weights.sel_hidden_f16 = stream_f16_s16(d0, cur, "candidate_selector.hidden_projection.weight", "selector_hidden.weight", 256, 2048);
        else           out.weights.sel_hidden_w4  = stream_q_mat(d0, cur, "candidate_selector.hidden_projection.weight", "selector_hidden.weight", 256, 2048);
        load_layer(0, d0, cur);
        load_layer(1, d0, cur);
        if (cur != slab_sz[0]) { rt.alloc.free_ptr(pin_stage); std::fclose(fp); return false; }
    }
    {
        size_t cur = 0;
        uint8_t * d1 = (uint8_t *) out.d_weight_slabs[1];
        load_layer(2, d1, cur);
        load_layer(3, d1, cur);
        if (cur != slab_sz[1]) { rt.alloc.free_ptr(pin_stage); std::fclose(fp); return false; }
    }
    {
        size_t cur = 0;
        uint8_t * d2 = (uint8_t *) out.d_weight_slabs[2];
        load_layer(4, d2, cur);
        if (cur != slab_sz[2]) { rt.alloc.free_ptr(pin_stage); std::fclose(fp); return false; }
    }

    std::fclose(fp);
    rt.alloc.free_ptr(pin_stage);
    std::vector<uint8_t>().swap(raw_stage);

    // Fixed 10.00 MiB circular SWA=2048 KV
    const size_t kv_one = (size_t) XELP_DF2_SWA * 2 * 128 * 2;
    const size_t kv_tot = 5ULL * 2 * kv_one;
    out.state.ring_len  = XELP_DF2_SWA;
    out.state.kv_bytes  = kv_tot;
    out.state.d_kv_base = rt.alloc.alloc_device_raw(kv_tot, XELP_PTR_ALIGN, XeLpVramCat::DF2_KV, "df2_kv_ring");
    if (!out.state.d_kv_base) return false;
    rt.zero_device_sync(out.state.d_kv_base, kv_tot);
    uint8_t * kvp = (uint8_t *) out.state.d_kv_base;
    for (int L = 0; L < 5; ++L) {
        out.state.d_kv_k[L] = (uint16_t *) kvp; kvp += kv_one;
        out.state.d_kv_v[L] = (uint16_t *) kvp; kvp += kv_one;
    }

    // 3.00 MiB DFlash2 Scratch Arena (unified zero-qsum X_q8 + float X_sc!)
    const size_t sc_tot = 3ULL * 1024ULL * 1024ULL;
    out.scratch.scratch_bytes  = sc_tot;
    out.scratch.d_scratch_base = rt.alloc.alloc_device_raw(sc_tot, XELP_PTR_ALIGN, XeLpVramCat::DF2_SCRATCH, "df2_scratch");
    if (!out.scratch.d_scratch_base) return false;
    uint8_t * sp = (uint8_t *) out.scratch.d_scratch_base;
    auto salloc = [&](size_t nb) -> void * {
        void * r = sp; sp += xelp_align_up(nb);
        if ((size_t)(sp - (uint8_t *) out.scratch.d_scratch_base) > sc_tot) {
            std::fprintf(stderr, "[Quma-XeLP] FATAL: DFlash2 scratch overflow (> 3 MiB)\n");
            std::abort();
        }
        return r;
    };
    auto & ds = out.scratch;
    ds.d_tap_gather = (float    *) salloc(16ULL * 10240 * 4);
    ds.d_inj_h      = (float    *) salloc(16ULL * 2048  * 4);
    ds.d_cur        = (float    *) salloc(8ULL  * 2048  * 4);
    ds.d_norm       = (float    *) salloc(16ULL * 2048  * 4);
    ds.d_dyn        = (float    *) salloc(8ULL  * 512   * 4);
    ds.d_qkv        = (float    *) salloc(16ULL * 2560  * 4);
    ds.d_q_rope     = (float    *) salloc(8ULL  * 2048  * 4);
    ds.d_attn_o     = (float    *) salloc(8ULL  * 2048  * 4);
    ds.d_proj_o     = (float    *) salloc(8ULL  * 2048  * 4);
    ds.d_ffn_gu     = (float    *) salloc(8ULL  * 12288 * 4);
    ds.d_gate       = (float    *) salloc(7ULL  * 256   * 4);
    ds.d_x_q8       = (uint32_t *) salloc(16ULL * 320 * 8 * 4);
    ds.d_x_sc       = (float    *) salloc(16ULL * 320 * 4);
    ds.d_part_ids   = (int32_t  *) salloc(7ULL  * 256 * 4);
    ds.d_part_vals  = (float    *) salloc(7ULL  * 256 * 4);
    ds.d_top_ids    = (int32_t  *) salloc(7ULL  * 16  * 4);
    ds.d_top_vals   = (float    *) salloc(7ULL  * 16  * 4);
    for (int L = 0; L < 5; ++L) {
        ds.d_draft_k[L] = (uint16_t *) salloc(8ULL * 2 * 128 * 2);
        ds.d_draft_v[L] = (uint16_t *) salloc(8ULL * 2 * 128 * 2);
    }

    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[Quma-XeLP] Loaded DFlash2 (%s, %s, ZERO MapViewOfFile!) in %.1f ms | Slabs: %.1f+%.1f+%.1f MiB | KV=10.0 MiB | Scr=%.2f/3.0 MiB\n",
                path, !is_gguf ? "BF16->W8A8_S8" : (is_w8 ? "Q8_0->W8A8_S8" : "Q4_0->W4A8_S8"),
                load_ms, slab_sz[0] / 1048576.0, slab_sz[1] / 1048576.0, slab_sz[2] / 1048576.0,
                (sp - (uint8_t *) ds.d_scratch_base) / 1048576.0);
    return true;
}
