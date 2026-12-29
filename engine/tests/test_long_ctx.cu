// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Long-context GPU unit tests & benchmarks:
//   1. DFlash2 SWA power-of-two ring KV buffer bit-exact parity across wrap points (2048, 2064, 4096, 5000).
//   2. GQA-8Q Shared-KV + Graph-Safe Split-KV FlashDecoding accuracy & speedup vs legacy k_quma_gqa_attn_gated
//      across kv_len={1,64,511,512,513,2048,8192,32768}, N={1,8,16}, causal & random tree_mask.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include "../quma_dflash2_lib.cuh"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#ifdef NDEBUG
#error Build test_long_ctx without NDEBUG
#endif

static void check(hipError_t status, const char * where = "") {
    if (status != hipSuccess) {
        std::fprintf(stderr, "HIP error at %s: %s\n", where, hipGetErrorString(status));
        std::exit(1);
    }
}

static uint16_t f32_to_f16(float f) {
    return QumaDFlash2Lib::f32_to_fp16_u16(f);
}

static void test_df2_ring_buffer() {
    constexpr int SWA = 2048;
    constexpr int RING_CAP = 4096;
    constexpr int RING_MASK = RING_CAP - 1;
    constexpr int LIN_CAP = 5200;
    constexpr int B = 8;
    constexpr float EPS = 1e-6f;
    constexpr float ROPE_THETA = 1e7f;

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    // Prepare random Q/K/V streams and norms
    std::vector<float> h_qn(128), h_kn(128);
    for (int i = 0; i < 128; ++i) { h_qn[i] = 1.0f + 0.1f * dist(rng); h_kn[i] = 1.0f + 0.1f * dist(rng); }

    float * d_qn = nullptr, * d_kn = nullptr, * d_qkv_inj = nullptr, * d_qkv_blk = nullptr;
    float * d_q_lin = nullptr, * d_q_ring = nullptr, * d_out_lin = nullptr, * d_out_ring = nullptr;
    half * d_k_lin = nullptr, * d_v_lin = nullptr, * d_k_ring = nullptr, * d_v_ring = nullptr;
    int32_t * d_kv_ctx = nullptr;

    check(hipMalloc(&d_qn, 128 * sizeof(float)), "df2 qn");
    check(hipMalloc(&d_kn, 128 * sizeof(float)), "df2 kn");
    check(hipMalloc(&d_qkv_inj, 16 * 512 * sizeof(float)), "df2 inj");
    check(hipMalloc(&d_qkv_blk, B * 2560 * sizeof(float)), "df2 blk");
    check(hipMalloc(&d_q_lin, B * 2048 * sizeof(float)), "df2 qlin");
    check(hipMalloc(&d_q_ring, B * 2048 * sizeof(float)), "df2 qring");
    check(hipMalloc(&d_out_lin, B * 2048 * sizeof(float)), "df2 olin");
    check(hipMalloc(&d_out_ring, B * 2048 * sizeof(float)), "df2 oring");
    check(hipMalloc(&d_k_lin, (size_t) LIN_CAP * 2 * 128 * sizeof(half)), "df2 klin");
    check(hipMalloc(&d_v_lin, (size_t) LIN_CAP * 2 * 128 * sizeof(half)), "df2 vlin");
    check(hipMalloc(&d_k_ring, (size_t) RING_CAP * 2 * 128 * sizeof(half)), "df2 kring");
    check(hipMalloc(&d_v_ring, (size_t) RING_CAP * 2 * 128 * sizeof(half)), "df2 vring");
    check(hipMalloc(&d_kv_ctx, sizeof(int32_t)), "df2 kvctx");

    check(hipMemcpy(d_qn, h_qn.data(), 128 * sizeof(float), hipMemcpyHostToDevice));
    check(hipMemcpy(d_kn, h_kn.data(), 128 * sizeof(float), hipMemcpyHostToDevice));
    check(hipMemset(d_k_lin, 0, (size_t) LIN_CAP * 2 * 128 * sizeof(half)));
    check(hipMemset(d_v_lin, 0, (size_t) LIN_CAP * 2 * 128 * sizeof(half)));
    check(hipMemset(d_k_ring, 0, (size_t) RING_CAP * 2 * 128 * sizeof(half)));
    check(hipMemset(d_v_ring, 0, (size_t) RING_CAP * 2 * 128 * sizeof(half)));

    std::vector<float> h_inj(16 * 512), h_blk(B * 2560);
    std::vector<float> h_out_lin(B * 2048), h_out_ring(B * 2048);

    const int checkpoints[] = { 64, 2048, 2064, 4096, 5000 };
    int cur_pos = 0;
    for (int cp : checkpoints) {
        while (cur_pos < cp) {
            const int chunk = std::min(16, cp - cur_pos);
            for (int i = 0; i < chunk * 512; ++i) h_inj[i] = dist(rng);
            check(hipMemcpy(d_qkv_inj, h_inj.data(), (size_t) chunk * 512 * sizeof(float), hipMemcpyHostToDevice));
            k_df2_qk_norm_rope_kv_fused<<<dim3(2, chunk), 128>>>(
                d_qkv_inj, 512, 0, 256, nullptr, d_kn, d_kv_ctx, cur_pos, nullptr,
                d_k_lin, d_v_lin, EPS, ROPE_THETA, 1, 0);
            k_df2_qk_norm_rope_kv_fused<<<dim3(2, chunk), 128>>>(
                d_qkv_inj, 512, 0, 256, nullptr, d_kn, d_kv_ctx, cur_pos, nullptr,
                d_k_ring, d_v_ring, EPS, ROPE_THETA, 1, RING_MASK);
            cur_pos += chunk;
        }
        check(hipMemcpy(d_kv_ctx, &cp, sizeof(int32_t), hipMemcpyHostToDevice));
        for (int i = 0; i < B * 2560; ++i) h_blk[i] = dist(rng);
        check(hipMemcpy(d_qkv_blk, h_blk.data(), (size_t) B * 2560 * sizeof(float), hipMemcpyHostToDevice));

        for (int causal : { 1, 0 }) {
            k_df2_qk_norm_rope_kv_fused<<<dim3(18, B), 128>>>(
                d_qkv_blk, 2560, 2048, 2304, d_qn, d_kn, d_kv_ctx, -1, d_q_lin,
                d_k_lin, d_v_lin, EPS, ROPE_THETA, 0, 0);
            k_df2_gqa_attn<<<dim3(4, B), 128>>>(
                d_q_lin, d_k_lin, d_v_lin, d_kv_ctx, d_out_lin, B, SWA, causal, 0);

            k_df2_qk_norm_rope_kv_fused<<<dim3(18, B), 128>>>(
                d_qkv_blk, 2560, 2048, 2304, d_qn, d_kn, d_kv_ctx, -1, d_q_ring,
                d_k_ring, d_v_ring, EPS, ROPE_THETA, 0, RING_MASK);
            k_df2_gqa_attn<<<dim3(4, B), 128>>>(
                d_q_ring, d_k_ring, d_v_ring, d_kv_ctx, d_out_ring, B, SWA, causal, RING_MASK);

            check(hipDeviceSynchronize(), "df2 ring sync");
            check(hipMemcpy(h_out_lin.data(), d_out_lin, h_out_lin.size() * sizeof(float), hipMemcpyDeviceToHost));
            check(hipMemcpy(h_out_ring.data(), d_out_ring, h_out_ring.size() * sizeof(float), hipMemcpyDeviceToHost));

            float max_err = 0.0f;
            for (size_t i = 0; i < h_out_lin.size(); ++i) {
                float e = std::fabs(h_out_lin[i] - h_out_ring[i]);
                if (e > max_err) max_err = e;
            }
            const bool exact = (std::memcmp(h_out_lin.data(), h_out_ring.data(), h_out_lin.size() * sizeof(float)) == 0);
            std::printf("[DF2 Ring] kv_ctx=%4d causal=%d max_err=%.3e bit_exact=%s\n",
                        cp, causal, max_err, exact ? "YES" : "NO");
            assert(exact && max_err == 0.0f);
        }
    }

    hipFree(d_qn); hipFree(d_kn); hipFree(d_qkv_inj); hipFree(d_qkv_blk);
    hipFree(d_q_lin); hipFree(d_q_ring); hipFree(d_out_lin); hipFree(d_out_ring);
    hipFree(d_k_lin); hipFree(d_v_lin); hipFree(d_k_ring); hipFree(d_v_ring);
    hipFree(d_kv_ctx);
    std::puts("[PASS] DFlash2 SWA ring KV buffer 100% bit-exact across 2048/2064/4096/5000 wraps!");
}

static void test_gqa_split_kv() {
    constexpr int MAX_KV = 32768 + 16;
    constexpr int MAX_N  = 16;
    constexpr size_t LOGITS_FLOATS = 8ULL * 248320ULL; // exact d_logits size reused as Split-KV workspace

    std::mt19937 rng(1103);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<uint16_t> h_k((size_t) MAX_KV * 2 * 256);
    std::vector<uint16_t> h_v((size_t) MAX_KV * 2 * 256);
    for (size_t i = 0; i < h_k.size(); ++i) {
        h_k[i] = f32_to_f16(dist(rng));
        h_v[i] = f32_to_f16(dist(rng));
    }
    std::vector<float> h_q((size_t) MAX_N * 16 * 256);
    std::vector<float> h_qkv((size_t) MAX_N * 9216);
    for (auto & x : h_q) x = dist(rng);
    for (auto & x : h_qkv) x = dist(rng);

    // Random valid 8-node tree masks (root=0, branching children, ancestor bitmask)
    const uint64_t h_tree_mask[8] = {
        0b00000001ULL,
        0b00000011ULL,
        0b00000101ULL,
        0b00001011ULL,
        0b00010011ULL,
        0b00100101ULL,
        0b01001011ULL,
        0b10100101ULL
    };

    half * d_k = nullptr, * d_v = nullptr;
    float * d_q = nullptr, * d_qkv = nullptr, * d_out_ref = nullptr, * d_out_new = nullptr, * d_work = nullptr;
    uint64_t * d_tmask = nullptr;
    int32_t * d_kv_len = nullptr;

    check(hipMalloc(&d_k, h_k.size() * sizeof(half)), "gqa dk");
    check(hipMalloc(&d_v, h_v.size() * sizeof(half)), "gqa dv");
    check(hipMalloc(&d_q, h_q.size() * sizeof(float)), "gqa dq");
    check(hipMalloc(&d_qkv, h_qkv.size() * sizeof(float)), "gqa dqkv");
    check(hipMalloc(&d_out_ref, (size_t) MAX_N * 4096 * sizeof(float)), "gqa ref");
    check(hipMalloc(&d_out_new, (size_t) MAX_N * 4096 * sizeof(float)), "gqa new");
    check(hipMalloc(&d_work, LOGITS_FLOATS * sizeof(float)), "gqa work");
    check(hipMalloc(&d_tmask, 8 * sizeof(uint64_t)), "gqa tmask");
    check(hipMalloc(&d_kv_len, sizeof(int32_t)), "gqa kvlen");

    check(hipMemcpy(d_k, h_k.data(), h_k.size() * sizeof(half), hipMemcpyHostToDevice));
    check(hipMemcpy(d_v, h_v.data(), h_v.size() * sizeof(half), hipMemcpyHostToDevice));
    check(hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), hipMemcpyHostToDevice));
    check(hipMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(float), hipMemcpyHostToDevice));
    check(hipMemcpy(d_tmask, h_tree_mask, sizeof(h_tree_mask), hipMemcpyHostToDevice));

    std::vector<float> out_ref((size_t) MAX_N * 4096), out_new((size_t) MAX_N * 4096);
    const int kv_lens[] = { 1, 64, 511, 512, 513, 2048, 8192, 32768 };
    const int ns[]      = { 1, 2, 3, 5, 6, 8, 16 };

    float global_max_err = 0.0f;
    int total_cases = 0;
    for (int kv : kv_lens) {
        for (int n : ns) {
            const int modes = (n == 5 || n == 6 || n == 8) ? 2 : 1; // mode 0: causal, mode 1: random tree_mask
            for (int m = 0; m < modes; ++m) {
                ++total_cases;
                const uint64_t * tm = (m == 1) ? d_tmask : nullptr;
                // Set kv_prefix_len so kv_end reaches kv (or kv-1+n) without exceeding MAX_KV
                const int32_t prefix = (kv == 1 && m == 0) ? 0 : std::min(kv, MAX_KV - n);
                check(hipMemcpy(d_kv_len, &prefix, sizeof(int32_t), hipMemcpyHostToDevice));
                check(hipMemset(d_out_ref, 0, (size_t) n * 4096 * sizeof(float)));
                check(hipMemset(d_out_new, 0, (size_t) n * 4096 * sizeof(float)));

                k_quma_gqa_attn_gated<<<dim3(4, n), 128>>>(
                    d_q, d_qkv, d_k, d_v, tm, d_kv_len, d_out_ref, n);
                quma_launch_gqa_attn_gated(
                    nullptr, d_q, d_qkv, d_k, d_v, tm, d_kv_len, d_out_new, d_work, n);
                check(hipPeekAtLastError(), "gqa launch");
                check(hipDeviceSynchronize(), "gqa sync");

                check(hipMemcpy(out_ref.data(), d_out_ref, (size_t) n * 4096 * sizeof(float), hipMemcpyDeviceToHost));
                check(hipMemcpy(out_new.data(), d_out_new, (size_t) n * 4096 * sizeof(float), hipMemcpyDeviceToHost));

                float max_err = 0.0f;
                for (int i = 0; i < n * 4096; ++i) {
                    assert(std::isfinite(out_new[i]));
                    float e = std::fabs(out_ref[i] - out_new[i]);
                    if (e > max_err) max_err = e;
                }
                if (max_err > global_max_err) global_max_err = max_err;
                if (max_err >= 1e-4f) {
                    std::fprintf(stderr, "FAIL kv_prefix=%d N=%d tree=%d max_err=%.6e\n", prefix, n, m, max_err);
                    std::exit(2);
                }
            }
        }
    }
    std::printf("[PASS] GQA-8Q Split-KV accuracy across all %d cases (kv=1..32768, N=1/2/3/5/6/8/16, causal+tree): global_max_err=%.3e\n",
                total_cases, global_max_err);

    // STRICT BIT-EXACTNESS CHECK: N=8 non-contiguous tree_mask vs N=1 sequential compressed KV!
    // Verifies 0.000e+00 (memcmp == 0) across EVERY 4-key & 128-key & 2048-key split boundary!
    {
        const int tree_prefixes[] = {
            0, 1, 3, 4, 108, 109, 110, 111, 125, 126, 127, 128,
            254, 255, 256, 510, 511, 512, 2045, 2046, 2047, 2048,
            2400, 8190, 8192, 32760
        };
        half * d_k_seq = nullptr, * d_v_seq = nullptr;
        check(hipMalloc(&d_k_seq, h_k.size() * sizeof(half)), "tree dk_seq");
        check(hipMalloc(&d_v_seq, h_v.size() * sizeof(half)), "tree dv_seq");
        check(hipMemcpy(d_k_seq, d_k, h_k.size() * sizeof(half), hipMemcpyDeviceToDevice));
        check(hipMemcpy(d_v_seq, d_v, h_v.size() * sizeof(half), hipMemcpyDeviceToDevice));
        std::vector<float> out_tree(8 * 4096), out_b1(4096);
        int bit_exact_checks = 0;
        for (int P : tree_prefixes) {
            const int32_t pref = P;
            check(hipMemcpy(d_kv_len, &pref, sizeof(int32_t), hipMemcpyHostToDevice));
            check(hipMemset(d_out_new, 0, 8ULL * 4096 * sizeof(float)));
            quma_launch_gqa_attn_gated(nullptr, d_q, d_qkv, d_k, d_v, d_tmask, d_kv_len, d_out_new, d_work, 8);
            check(hipDeviceSynchronize(), "tree N=8");
            check(hipMemcpy(out_tree.data(), d_out_new, 8ULL * 4096 * sizeof(float), hipMemcpyDeviceToHost));

            // For EVERY tree node u = 0..7 (including sparse paths like 0b10100101), compact its
            // active tail keys contiguously right after [0..P-1] and verify N=1 is 100% bit-identical!
            for (int u = 0; u < 8; ++u) {
                const uint64_t tm = h_tree_mask[u];
                int n_act = 0;
                for (int v = 0; v < 8; ++v) {
                    if ((tm >> v) & 1ULL) {
                        const size_t src_off = (size_t)(P + v) * 2 * 256;
                        const size_t dst_off = (size_t)(P + n_act) * 2 * 256;
                        check(hipMemcpy(d_k_seq + dst_off, d_k + src_off, 2 * 256 * sizeof(half), hipMemcpyDeviceToDevice));
                        check(hipMemcpy(d_v_seq + dst_off, d_v + src_off, 2 * 256 * sizeof(half), hipMemcpyDeviceToDevice));
                        ++n_act;
                    }
                }
                const int32_t b1_prefix = P + n_act - 1;
                check(hipMemcpy(d_kv_len, &b1_prefix, sizeof(int32_t), hipMemcpyHostToDevice));
                check(hipMemset(d_out_ref, 0, 4096 * sizeof(float)));
                quma_launch_gqa_attn_gated(
                    nullptr, d_q + (size_t) u * 4096, d_qkv + (size_t) u * 9216,
                    d_k_seq, d_v_seq, nullptr, d_kv_len, d_out_ref, d_work, 1);
                check(hipDeviceSynchronize(), "tree N=1");
                check(hipMemcpy(out_b1.data(), d_out_ref, 4096 * sizeof(float), hipMemcpyDeviceToHost));

                // Restore overwritten [P..P+n_act-1] in d_k_seq/d_v_seq for next P
                check(hipMemcpy(d_k_seq + (size_t) P * 2 * 256, d_k + (size_t) P * 2 * 256,
                                (size_t) n_act * 2 * 256 * sizeof(half), hipMemcpyDeviceToDevice));
                check(hipMemcpy(d_v_seq + (size_t) P * 2 * 256, d_v + (size_t) P * 2 * 256,
                                (size_t) n_act * 2 * 256 * sizeof(half), hipMemcpyDeviceToDevice));

                const float * tree_u = out_tree.data() + (size_t) u * 4096;
                float max_d = 0.0f;
                int bit_diffs = 0;
                for (int i = 0; i < 4096; ++i) {
                    float d = std::fabs(tree_u[i] - out_b1[i]);
                    if (d > max_d) max_d = d;
                    if (std::memcmp(&tree_u[i], &out_b1[i], sizeof(float)) != 0) ++bit_diffs;
                }
                if (bit_diffs != 0) {
                    std::fprintf(stderr, "FAIL tree vs seq bit-exact: P=%d u=%d mask=0x%llx max_d=%.6e bit_diffs=%d\n",
                                 P, u, (unsigned long long) tm, max_d, bit_diffs);
                    std::exit(3);
                }
                ++bit_exact_checks;
            }
        }
        hipFree(d_k_seq); hipFree(d_v_seq);
        std::printf("[PASS] Tree-Verify (N=8 sparse tree_mask) vs Batch=1 (N=1 seq) 100%% BIT-EXACT across %d checks (P=0..32760, 0 bit diffs)!\n",
                    bit_exact_checks);

        // STRICT BIT-EXACTNESS CHECK #2: N=15 causal (debug-det BATCH vs SEQ) & N=8 full chain (n_act=1..8)!
        // Catches any 1-ULP codegen / FMA-contraction divergence between Part A (prefix) & Part B (tail, a0>=4)!
        {
            const uint64_t h_chain_mask[8] = {
                0x01ULL, 0x03ULL, 0x07ULL, 0x0FULL, 0x1FULL, 0x3FULL, 0x7FULL, 0xFFULL
            };
            uint64_t * d_cmask = nullptr;
            check(hipMalloc(&d_cmask, sizeof(h_chain_mask)), "chain mask");
            check(hipMemcpy(d_cmask, h_chain_mask, sizeof(h_chain_mask), hipMemcpyHostToDevice));

            // 2a. N=15 causal at P = 0, 110, 120, 2040 vs N=1 sequential
            const int causal_ps[] = { 0, 110, 120, 2040 };
            std::vector<float> out_c15(15 * 4096);
            int c15_checks = 0;
            for (int P : causal_ps) {
                const int32_t pref = P;
                check(hipMemcpy(d_kv_len, &pref, sizeof(int32_t), hipMemcpyHostToDevice));
                check(hipMemset(d_out_new, 0, 15ULL * 4096 * sizeof(float)));
                quma_launch_gqa_attn_gated(nullptr, d_q, d_qkv, d_k, d_v, nullptr, d_kv_len, d_out_new, d_work, 15);
                check(hipDeviceSynchronize(), "causal N=15");
                check(hipMemcpy(out_c15.data(), d_out_new, 15ULL * 4096 * sizeof(float), hipMemcpyDeviceToHost));

                for (int t = 0; t < 15; ++t) {
                    const int32_t b1_pref = P + t;
                    check(hipMemcpy(d_kv_len, &b1_pref, sizeof(int32_t), hipMemcpyHostToDevice));
                    check(hipMemset(d_out_ref, 0, 4096 * sizeof(float)));
                    quma_launch_gqa_attn_gated(
                        nullptr, d_q + (size_t) t * 4096, d_qkv + (size_t) t * 9216,
                        d_k, d_v, nullptr, d_kv_len, d_out_ref, d_work, 1);
                    check(hipDeviceSynchronize(), "causal N=1");
                    check(hipMemcpy(out_b1.data(), d_out_ref, 4096 * sizeof(float), hipMemcpyDeviceToHost));

                    const float * c_t = out_c15.data() + (size_t) t * 4096;
                    float max_d = 0.0f;
                    int bit_diffs = 0;
                    for (int i = 0; i < 4096; ++i) {
                        float d = std::fabs(c_t[i] - out_b1[i]);
                        if (d > max_d) max_d = d;
                        if (std::memcmp(&c_t[i], &out_b1[i], sizeof(float)) != 0) ++bit_diffs;
                    }
                    if (bit_diffs != 0) {
                        std::fprintf(stderr, "FAIL causal N=15 vs N=1 bit-exact: P=%d t=%d max_d=%.6e bit_diffs=%d\n",
                                     P, t, max_d, bit_diffs);
                        std::exit(4);
                    }
                    ++c15_checks;
                }
            }

            // 2b. N=8 full chain (n_act=1..8) at P = 0, 1, 28, 110, 125, 254, 2045, 2400, 8190 vs N=1 sequential
            const int chain_ps[] = { 0, 1, 28, 110, 125, 254, 2045, 2400, 8190 };
            int chain_checks = 0;
            for (int P : chain_ps) {
                const int32_t pref = P;
                check(hipMemcpy(d_kv_len, &pref, sizeof(int32_t), hipMemcpyHostToDevice));
                check(hipMemset(d_out_new, 0, 8ULL * 4096 * sizeof(float)));
                quma_launch_gqa_attn_gated(nullptr, d_q, d_qkv, d_k, d_v, d_cmask, d_kv_len, d_out_new, d_work, 8);
                check(hipDeviceSynchronize(), "chain N=8");
                check(hipMemcpy(out_tree.data(), d_out_new, 8ULL * 4096 * sizeof(float), hipMemcpyDeviceToHost));

                for (int u = 0; u < 8; ++u) {
                    const int32_t b1_pref = P + u;
                    check(hipMemcpy(d_kv_len, &b1_pref, sizeof(int32_t), hipMemcpyHostToDevice));
                    check(hipMemset(d_out_ref, 0, 4096 * sizeof(float)));
                    quma_launch_gqa_attn_gated(
                        nullptr, d_q + (size_t) u * 4096, d_qkv + (size_t) u * 9216,
                        d_k, d_v, nullptr, d_kv_len, d_out_ref, d_work, 1);
                    check(hipDeviceSynchronize(), "chain N=1");
                    check(hipMemcpy(out_b1.data(), d_out_ref, 4096 * sizeof(float), hipMemcpyDeviceToHost));

                    const float * ch_u = out_tree.data() + (size_t) u * 4096;
                    float max_d = 0.0f;
                    int bit_diffs = 0;
                    for (int i = 0; i < 4096; ++i) {
                        float d = std::fabs(ch_u[i] - out_b1[i]);
                        if (d > max_d) max_d = d;
                        if (std::memcmp(&ch_u[i], &out_b1[i], sizeof(float)) != 0) ++bit_diffs;
                    }
                    if (bit_diffs != 0) {
                        std::fprintf(stderr, "FAIL chain N=8 vs N=1 bit-exact: P=%d u=%d max_d=%.6e bit_diffs=%d\n",
                                     P, u, max_d, bit_diffs);
                        std::exit(5);
                    }
                    ++chain_checks;
                }
            }
            hipFree(d_cmask);
            std::printf("[PASS] Causal N=15 (%d checks) + Full-Chain N=8 (%d checks) vs Batch=1 100%% BIT-EXACT (0 bit diffs)!\n",
                        c15_checks, chain_checks);
        }
    }

    // Real single-layer GPU timing speedup benchmark (legacy vs GQA-8Q Split-KV)
    hipEvent_t ev0, ev1;
    check(hipEventCreate(&ev0)); check(hipEventCreate(&ev1));
    std::puts("\n=== Single Full-Attn Layer Latency: Legacy vs GQA-8Q Split-KV (gfx1103) ===");
    const int bench_kvs[] = { 512, 2048, 8192, 32768 };
    const int bench_ns[]  = { 1, 8, 16 };
    for (int kv : bench_kvs) {
        for (int n : bench_ns) {
            const int32_t prefix = std::min(kv, MAX_KV - n);
            check(hipMemcpy(d_kv_len, &prefix, sizeof(int32_t), hipMemcpyHostToDevice));
            constexpr int WARM = 5, ITERS = 20;
            for (int i = 0; i < WARM; ++i)
                k_quma_gqa_attn_gated<<<dim3(4, n), 128>>>(d_q, d_qkv, d_k, d_v, nullptr, d_kv_len, d_out_ref, n);
            check(hipDeviceSynchronize());
            check(hipEventRecord(ev0));
            for (int i = 0; i < ITERS; ++i)
                k_quma_gqa_attn_gated<<<dim3(4, n), 128>>>(d_q, d_qkv, d_k, d_v, nullptr, d_kv_len, d_out_ref, n);
            check(hipEventRecord(ev1)); check(hipEventSynchronize(ev1));
            float ms_old = 0.0f; check(hipEventElapsedTime(&ms_old, ev0, ev1));
            ms_old /= ITERS;

            for (int i = 0; i < WARM; ++i)
                quma_launch_gqa_attn_gated(nullptr, d_q, d_qkv, d_k, d_v, nullptr, d_kv_len, d_out_new, d_work, n);
            check(hipDeviceSynchronize());
            check(hipEventRecord(ev0));
            for (int i = 0; i < ITERS; ++i)
                quma_launch_gqa_attn_gated(nullptr, d_q, d_qkv, d_k, d_v, nullptr, d_kv_len, d_out_new, d_work, n);
            check(hipEventRecord(ev1)); check(hipEventSynchronize(ev1));
            float ms_new = 0.0f; check(hipEventElapsedTime(&ms_new, ev0, ev1));
            ms_new /= ITERS;

            std::printf("  kv=%5d N=%2d | legacy=%7.3f ms -> split_kv=%7.3f ms | speedup=%5.2fx | 10L=%6.2f -> %6.2f ms\n",
                        kv, n, ms_old, ms_new, ms_old / std::max(ms_new, 1e-6f), ms_old * 10.0f, ms_new * 10.0f);
        }
    }
    hipEventDestroy(ev0); hipEventDestroy(ev1);
    hipFree(d_k); hipFree(d_v); hipFree(d_q); hipFree(d_qkv);
    hipFree(d_out_ref); hipFree(d_out_new); hipFree(d_work);
    hipFree(d_tmask); hipFree(d_kv_len);
}

int main() {
    test_df2_ring_buffer();
    test_gqa_split_kv();
    std::puts("\nALL LONG-CONTEXT GPU UNIT TESTS PASSED!");
    return 0;
}
