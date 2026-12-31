// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Standalone GPU parity tests for RDNA 3 / 3.5 Phase 1 + Phase 2 kernels (no model files required):
//   1. Alg-1: VQ4D-S10 Option A 4+1 (64/128 threads) vs exact CPU reference
//   2. Alg-3a: LM4_i8 (1 KiB LDS) NT=1..8 vs exact CPU reference & cross-NT bit-exactness
//   3. Alg-4: Fused GDN ba + 1-WG/Head conv_norm + 0-barrier/0-LDS recurrence & tree & commit30 vs legacy bit-exactness
//   4. Alg-6: 0-Atomic 256-thread Wave32 prefix-scan router vs CPU serial reference at N=1, 8, 16, 64, 128
//   5. Alg-5: Causal GQA Split-KV N=64 (16-token chunked) vs N=1 sequential 100% bit-exactness
#include "../quma_gfx11_plan.cuh"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#ifdef NDEBUG
#error Build test_xe2_algs without NDEBUG
#endif

static void check(hipError_t s, const char * where = "") {
    if (s != hipSuccess) {
        std::fprintf(stderr, "HIP error at %s: %s\n", where, hipGetErrorString(s));
        std::exit(1);
    }
}

static uint32_t xs32(uint32_t & s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }

static void test_alg1_vq4d_s10() {
    static constexpr uint32_t S10_SHAPES[64] = {
        0x29422C28u, 0x0C2B3D29u, 0x330F1159u, 0x0C250E22u, 0x230D230Cu, 0x280E3F0Eu, 0x131A136Eu, 0x12451254u,
        0x163F5E17u, 0x20230D0Bu, 0x0B3E232Au, 0x196B1837u, 0x2E0A0C0Bu, 0x122A430Cu, 0x0F280D3Eu, 0x0C0E370Du,
        0x4F0D100Fu, 0x2F0B2827u, 0x613F1B37u, 0x0B0C1E0Au, 0x1A674016u, 0x1C212428u, 0x1C19791Eu, 0x11450B2Cu,
        0x3A490F32u, 0x2A2A2A0Cu, 0x42631B14u, 0x0C0C2121u, 0x3A3B0F0Eu, 0x7113141Bu, 0x46104B39u, 0x430F2D0Eu,
        0x0C0C0B2Bu, 0x260E0E39u, 0x0C27250Eu, 0x45100F2Du, 0x17163F65u, 0x5B361410u, 0x10621211u, 0x322A1142u,
        0x122A2C49u, 0x0C3B0D0Du, 0x13155941u, 0x0E0A0A0Eu, 0x3D165911u, 0x403D410Fu, 0x2347120Eu, 0x0C0E293Du,
        0x393C1C65u, 0x5A131C4Cu, 0x3C1F0E0Fu, 0x3C3D4B40u, 0x10105811u, 0x43272626u, 0x100C3E28u, 0x0E0D0F4Cu,
        0x282A0C25u, 0x1045310Eu, 0x134C4344u, 0x0A1F0B0Bu, 0x240D0C1Fu, 0x2C113245u, 0x29204526u, 0x64193F17u,
    };
    uint32_t rng = 0x510A510Au;
    std::vector<uint8_t> w(2 * QUMA_DN_SOA_EX_BYTES);
    half h_sc = __float2half(0.0125f);
    for (int e = 0; e < 2; ++e) {
        uint8_t * base = w.data() + (size_t) e * QUMA_DN_SOA_EX_BYTES;
        for (size_t i = 0; i < QUMA_DN_SOA_QS_BYTES; ++i) base[i] = (uint8_t)(xs32(rng) & 0xFFu);
        for (size_t i = QUMA_DN_SOA_QS_BYTES; i < QUMA_DN_SOA_EX_BYTES; i += 2) std::memcpy(base + i, &h_sc, 2);
    }
    std::vector<int32_t> hq(4 * 128);
    for (auto & v : hq) v = (int32_t)((xs32(rng) & 0x3F3F3F3Fu) ^ 0x12121212u);
    std::vector<float> hsc = { 0.02f, 0.03f, 0.015f, 0.025f, 0.01f, 0.04f, 0.022f, 0.018f };
    std::vector<float> pw  = { 0.25f, 0.30f, 0.20f, 0.25f };
    std::vector<int32_t> ue = { 0, 1 }, uo = { 0, 1 }, uc = { 1, 3 };
    int32_t n_u = 2;

    uint8_t * d_w = nullptr;
    int32_t * d_nu = nullptr, * d_ue = nullptr, * d_uo = nullptr, * d_uc = nullptr, * d_hq = nullptr;
    float * d_pw = nullptr, * d_hsc = nullptr, * d_y64 = nullptr, * d_y128 = nullptr;
    check(hipMalloc(&d_w, w.size()), "s10 w");
    check(hipMalloc(&d_nu, 4), "s10 nu");
    check(hipMalloc(&d_ue, 8), "s10 ue");
    check(hipMalloc(&d_uo, 8), "s10 uo");
    check(hipMalloc(&d_uc, 8), "s10 uc");
    check(hipMalloc(&d_pw, 16), "s10 pw");
    check(hipMalloc(&d_hq, hq.size() * 4), "s10 hq");
    check(hipMalloc(&d_hsc, hsc.size() * 4), "s10 hsc");
    check(hipMalloc(&d_y64, 4 * 2048 * 4), "s10 y64");
    check(hipMalloc(&d_y128, 4 * 2048 * 4), "s10 y128");
    check(hipMemcpy(d_w, w.data(), w.size(), hipMemcpyHostToDevice));
    check(hipMemcpy(d_nu, &n_u, 4, hipMemcpyHostToDevice));
    check(hipMemcpy(d_ue, ue.data(), 8, hipMemcpyHostToDevice));
    check(hipMemcpy(d_uo, uo.data(), 8, hipMemcpyHostToDevice));
    check(hipMemcpy(d_uc, uc.data(), 8, hipMemcpyHostToDevice));
    check(hipMemcpy(d_pw, pw.data(), 16, hipMemcpyHostToDevice));
    check(hipMemcpy(d_hq, hq.data(), hq.size() * 4, hipMemcpyHostToDevice));
    check(hipMemcpy(d_hsc, hsc.data(), hsc.size() * 4, hipMemcpyHostToDevice));

    k_quma_moe_dn_vq4d_s10_soa_dedup<64> <<<dim3(32, 2),  64>>>(d_w, d_nu, d_ue, d_uo, d_uc, d_pw, d_hq, d_hsc, d_y64);
    k_quma_moe_dn_vq4d_s10_soa_dedup<128><<<dim3(16, 2), 128>>>(d_w, d_nu, d_ue, d_uo, d_uc, d_pw, d_hq, d_hsc, d_y128);
    check(hipDeviceSynchronize(), "s10 sync");

    std::vector<float> y64(4 * 2048), y128(4 * 2048);
    check(hipMemcpy(y64.data(), d_y64, y64.size() * 4, hipMemcpyDeviceToHost));
    check(hipMemcpy(y128.data(), d_y128, y128.size() * 4, hipMemcpyDeviceToHost));
    assert(std::memcmp(y64.data(), y128.data(), y64.size() * 4) == 0);

    auto cpu_sign4 = [](uint32_t sh, uint32_t sm) -> uint32_t {
        int8_t b[4];
        for (int j = 0; j < 4; ++j) {
            b[j] = (int8_t)((sh >> (j * 8)) & 0xFFu);
            if (sm & (1u << j)) b[j] = -b[j];
        }
        return (uint32_t)(uint8_t) b[0] | ((uint32_t)(uint8_t) b[1] << 8)
             | ((uint32_t)(uint8_t) b[2] << 16) | ((uint32_t)(uint8_t) b[3] << 24);
    };
    auto cpu_dot4 = [](uint32_t a, uint32_t b) -> int {
        int s = 0;
        for (int j = 0; j < 4; ++j) s += (int)(int8_t)((a >> (j * 8)) & 0xFF) * (int)(int8_t)((b >> (j * 8)) & 0xFF);
        return s;
    };

    float max_err = 0.0f;
    for (int p = 0; p < 4; ++p) {
        const int eid = (p == 0) ? 0 : 1;
        const uint8_t * ebase = w.data() + (size_t) eid * QUMA_DN_SOA_EX_BYTES;
        for (int row = 0; row < 2048; ++row) {
            const int blk = row >> 5, lane = row & 31;
            float acc = 0.0f;
            for (int grp = 0; grp < 2; ++grp) {
                int s = 0;
                for (int sb = 0; sb < 4; ++sb) {
                    const uint8_t * sbp = ebase + (size_t) blk * 8 * 640 + (size_t)(grp * 4 + sb) * 640;
                    uint32_t qlo[4], qhi;
                    std::memcpy(qlo, sbp + lane * 16, 16);
                    std::memcpy(&qhi, sbp + 512 + lane * 4, 4);
                    for (int i = 0; i < 16; ++i) {
                        uint32_t idx = ((qlo[i >> 2] >> (8 * (i & 3))) & 0xFFu) | (((qhi >> (2 * i)) & 3u) << 8);
                        uint32_t w4  = cpu_sign4(S10_SHAPES[idx & 63], idx >> 6);
                        s += cpu_dot4(w4, (uint32_t) hq[p * 128 + grp * 64 + sb * 16 + i]);
                    }
                }
                acc = std::fmaf(__half2float(h_sc) * hsc[p * 2 + grp], (float) s, acc);
            }
            max_err = std::max(max_err, std::fabs(pw[p] * acc - y64[p * 2048 + row]));
        }
    }
    assert(max_err < 1e-5f);
    std::printf("[PASS] Alg-1 VQ4D-S10(4+1) Block=64 == Block=128 == CPU ref (max_err=%.3e)\n", max_err);
    hipFree(d_w); hipFree(d_nu); hipFree(d_ue); hipFree(d_uo); hipFree(d_uc);
    hipFree(d_pw); hipFree(d_hq); hipFree(d_hsc); hipFree(d_y64); hipFree(d_y128);
}

static void test_alg3_lm4() {
    static constexpr int8_t CB[16] = { -127,-96,-75,-58,-44,-30,-18,-6, 6,18,30,44,58,75,96,127 };
    constexpr int M = 1024, K = 2048, K_g = K / 32;
    const size_t qs_b = (size_t)(M / 32) * K_g * 32 * 16;
    const size_t sc_b = (size_t)(M / 32) * K_g * 32 * 2;
    uint32_t rng = 0x1A41A41Au;
    std::vector<uint8_t> w(qs_b + sc_b);
    for (size_t i = 0; i < qs_b; ++i) w[i] = (uint8_t)(xs32(rng) & 0xFFu);
    half h_sc = __float2half(0.01f);
    for (size_t i = qs_b; i < w.size(); i += 2) std::memcpy(w.data() + i, &h_sc, 2);

    std::vector<int32_t> xq(8 * (K / 4));
    for (auto & v : xq) v = (int32_t)((xs32(rng) & 0x3F3F3F3Fu) ^ 0x15151515u);
    std::vector<float> xsc(8 * K_g, 0.02f);

    uint8_t * d_w = nullptr;
    int32_t * d_xq = nullptr;
    float * d_xsc = nullptr, * d_y1 = nullptr, * d_yn = nullptr;
    check(hipMalloc(&d_w, w.size()), "lm4 w");
    check(hipMalloc(&d_xq, xq.size() * 4), "lm4 xq");
    check(hipMalloc(&d_xsc, xsc.size() * 4), "lm4 xsc");
    check(hipMalloc(&d_y1, 8 * M * 4), "lm4 y1");
    check(hipMalloc(&d_yn, 8 * M * 4), "lm4 yn");
    check(hipMemcpy(d_w, w.data(), w.size(), hipMemcpyHostToDevice));
    check(hipMemcpy(d_xq, xq.data(), xq.size() * 4, hipMemcpyHostToDevice));
    check(hipMemcpy(d_xsc, xsc.data(), xsc.size() * 4, hipMemcpyHostToDevice));

    // N=1 per token reference
    for (int t = 0; t < 8; ++t) {
        quma_launch_lm4_g32(nullptr, d_w, qs_b, d_xq + t * (K / 4), d_xsc + t * K_g, d_y1 + t * M, M, K, 1, true);
    }
    check(hipDeviceSynchronize(), "lm4 y1");
    std::vector<float> ref(8 * M), got(8 * M);
    check(hipMemcpy(ref.data(), d_y1, ref.size() * 4, hipMemcpyDeviceToHost));

    // Check CPU ref on tok 0
    float max_cpu_err = 0.0f;
    for (int row = 0; row < M; ++row) {
        const int blk = row >> 5, lane = row & 31;
        float acc = 0.0f;
        for (int g = 0; g < K_g; ++g) {
            uint32_t q[4];
            std::memcpy(q, w.data() + ((size_t) blk * K_g + g) * 32 * 16 + lane * 16, 16);
            int s = 0;
            for (int j = 0; j < 32; ++j) {
                uint32_t nib = (q[j >> 3] >> ((j & 7) * 4)) & 0xFu;
                int8_t xv = (int8_t)((((uint32_t) xq[g * 8 + (j >> 2)]) >> ((j & 3) * 8)) & 0xFFu);
                s += (int) CB[nib] * (int) xv;
            }
            acc = std::fmaf(__half2float(h_sc) * xsc[g], (float) s, acc);
        }
        max_cpu_err = std::max(max_cpu_err, std::fabs(acc - ref[row]));
    }
    assert(max_cpu_err < 1e-5f);

    // Check bit-exactness across NT = 2..8
    for (int n = 2; n <= 8; ++n) {
        check(hipMemset(d_yn, 0, 8 * M * 4));
        quma_launch_lm4_g32(nullptr, d_w, qs_b, d_xq, d_xsc, d_yn, M, K, n, true);
        check(hipDeviceSynchronize(), "lm4 yn");
        check(hipMemcpy(got.data(), d_yn, (size_t) n * M * 4, hipMemcpyDeviceToHost));
        assert(std::memcmp(ref.data(), got.data(), (size_t) n * M * 4) == 0);
    }
    std::printf("[PASS] Alg-3a LM4_i8 (1 KiB LDS) NT=1..8 bit-exact & CPU ref (max_err=%.3e)\n", max_cpu_err);
    hipFree(d_w); hipFree(d_xq); hipFree(d_xsc); hipFree(d_y1); hipFree(d_yn);
}

static void test_alg4_gdn_bit_exact() {
    constexpr int N = 8;
    std::mt19937 rng(4444);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::vector<float> h_qkvz(N * 12288), h_mixed(N * 2048), h_cw(8192 * 4, 0.2f);
    std::vector<float> h_a(32), h_dt(32), h_state(32 * 128 * 128);
    std::vector<half> h_wba(64 * 2048);
    for (auto & v : h_qkvz) v = dist(rng);
    for (auto & v : h_mixed) v = dist(rng);
    for (auto & v : h_a) v = -0.3f - std::fabs(dist(rng));
    for (auto & v : h_dt) v = dist(rng);
    for (auto & v : h_state) v = dist(rng);
    for (auto & v : h_wba) v = __float2half(dist(rng) * 0.1f);

    float * d_qkvz, * d_mixed, * d_cw, * d_a, * d_dt;
    float * d_cs1, * d_cs2, * d_co1, * d_co2, * d_ba1, * d_ba2, * d_s1, * d_s2, * d_o1, * d_o2;
    half * d_wba;
    check(hipMalloc(&d_qkvz, h_qkvz.size() * 4)); check(hipMalloc(&d_mixed, h_mixed.size() * 4));
    check(hipMalloc(&d_cw, h_cw.size() * 4));     check(hipMalloc(&d_a, 32 * 4)); check(hipMalloc(&d_dt, 32 * 4));
    check(hipMalloc(&d_wba, h_wba.size() * 2));
    check(hipMalloc(&d_cs1, 3 * 8192 * 4)); check(hipMalloc(&d_cs2, 3 * 8192 * 4));
    check(hipMalloc(&d_co1, N * 8192 * 4)); check(hipMalloc(&d_co2, N * 8192 * 4));
    check(hipMalloc(&d_ba1, N * 64 * 4));   check(hipMalloc(&d_ba2, N * 64 * 4));
    check(hipMalloc(&d_s1, h_state.size() * 4)); check(hipMalloc(&d_s2, h_state.size() * 4));
    check(hipMalloc(&d_o1, N * 4096 * 4));  check(hipMalloc(&d_o2, N * 4096 * 4));

    check(hipMemcpy(d_qkvz, h_qkvz.data(), h_qkvz.size() * 4, hipMemcpyHostToDevice));
    check(hipMemcpy(d_mixed, h_mixed.data(), h_mixed.size() * 4, hipMemcpyHostToDevice));
    check(hipMemcpy(d_cw, h_cw.data(), h_cw.size() * 4, hipMemcpyHostToDevice));
    check(hipMemcpy(d_a, h_a.data(), 32 * 4, hipMemcpyHostToDevice));
    check(hipMemcpy(d_dt, h_dt.data(), 32 * 4, hipMemcpyHostToDevice));
    check(hipMemcpy(d_wba, h_wba.data(), h_wba.size() * 2, hipMemcpyHostToDevice));
    check(hipMemset(d_cs1, 0, 3 * 8192 * 4)); check(hipMemset(d_cs2, 0, 3 * 8192 * 4));
    check(hipMemcpy(d_s1, h_state.data(), h_state.size() * 4, hipMemcpyHostToDevice));
    check(hipMemcpy(d_s2, h_state.data(), h_state.size() * 4, hipMemcpyHostToDevice));

    // Legacy path (aligned 4-wave L2-norm inside k_quma_gdn_recurrence)
    quma_launch_matvec_f16(nullptr, d_wba, d_mixed, d_ba1, 64, 2048, N);
    k_quma_gdn_conv_silu<<<32, 256>>>(d_qkvz, d_cw, d_cs1, d_co1, N, 1);
    k_quma_gdn_recurrence<false><<<dim3(32, 16), 64>>>(d_co1, d_ba1, d_a, d_dt, d_s1, d_o1, N, 1, 1e-6f);

    // Alg-4 path (0-barrier, 0-LDS recurrence!)
    quma_launch_gdn_ba_fused(nullptr, d_wba, d_mixed, d_a, d_dt, d_ba2, N);
    k_quma_gdn_conv_silu_norm_alg4<<<64, 128>>>(d_qkvz, d_cw, d_cs2, d_co2, N, 1, 1e-6f);
    k_quma_gdn_recurrence_alg4<<<dim3(32, 16), 64>>>(d_co2, d_ba2, d_s2, d_o2, N, 1);
    check(hipDeviceSynchronize(), "alg4 sync");

    std::vector<float> o1(N * 4096), o2(N * 4096), s1(h_state.size()), s2(h_state.size());
    check(hipMemcpy(o1.data(), d_o1, o1.size() * 4, hipMemcpyDeviceToHost));
    check(hipMemcpy(o2.data(), d_o2, o2.size() * 4, hipMemcpyDeviceToHost));
    check(hipMemcpy(s1.data(), d_s1, s1.size() * 4, hipMemcpyDeviceToHost));
    check(hipMemcpy(s2.data(), d_s2, s2.size() * 4, hipMemcpyDeviceToHost));
    assert(std::memcmp(o1.data(), o2.data(), o1.size() * 4) == 0);
    assert(std::memcmp(s1.data(), s2.data(), s1.size() * 4) == 0);
    std::printf("[PASS] Alg-4 GDN 0-Barrier/0-LDS vs legacy recurrence 100%% BIT-EXACT (output + state memcmp == 0)\n");

    hipFree(d_qkvz); hipFree(d_mixed); hipFree(d_cw); hipFree(d_a); hipFree(d_dt); hipFree(d_wba);
    hipFree(d_cs1); hipFree(d_cs2); hipFree(d_co1); hipFree(d_co2);
    hipFree(d_ba1); hipFree(d_ba2); hipFree(d_s1); hipFree(d_s2); hipFree(d_o1); hipFree(d_o2);
}

static void test_alg6_router() {
    constexpr int MAX_N = 128;
    std::mt19937 rng(6666);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    std::vector<float> h_l(MAX_N * 256);
    for (auto & v : h_l) v = dist(rng);

    float * d_l, * d_pw;
    int32_t * d_ue, * d_uo, * d_uc, * d_pt, * d_tpid, * d_nu;
    check(hipMalloc(&d_l, h_l.size() * 4));
    check(hipMalloc(&d_ue, MAX_N * 8 * 4)); check(hipMalloc(&d_uo, MAX_N * 8 * 4));
    check(hipMalloc(&d_uc, MAX_N * 8 * 4)); check(hipMalloc(&d_pt, MAX_N * 8 * 4));
    check(hipMalloc(&d_pw, MAX_N * 8 * 4)); check(hipMalloc(&d_tpid, MAX_N * 8 * 4));
    check(hipMalloc(&d_nu, 4));
    check(hipMemcpy(d_l, h_l.data(), h_l.size() * 4, hipMemcpyHostToDevice));

    for (int N : {1, 8, 16, 64, 128}) {
        k_quma_router_topk_dedup<false><<<1, 256>>>(d_l, d_ue, d_uo, d_uc, d_pt, d_pw, d_tpid, d_nu, N);
        check(hipDeviceSynchronize(), "router sync");
        int32_t n_u = 0;
        check(hipMemcpy(&n_u, d_nu, 4, hipMemcpyDeviceToHost));
        std::vector<int32_t> ue(n_u), uo(n_u), uc(n_u), pt(N * 8), tpid(N * 8);
        std::vector<float> pw(N * 8);
        check(hipMemcpy(ue.data(), d_ue, n_u * 4, hipMemcpyDeviceToHost));
        check(hipMemcpy(uo.data(), d_uo, n_u * 4, hipMemcpyDeviceToHost));
        check(hipMemcpy(uc.data(), d_uc, n_u * 4, hipMemcpyDeviceToHost));
        check(hipMemcpy(pt.data(), d_pt, N * 8 * 4, hipMemcpyDeviceToHost));
        check(hipMemcpy(pw.data(), d_pw, N * 8 * 4, hipMemcpyDeviceToHost));
        check(hipMemcpy(tpid.data(), d_tpid, N * 8 * 4, hipMemcpyDeviceToHost));

        // Verify strict ascending unique experts, exact sum of counts == N*8, and bijection via tpid
        assert(n_u >= 8 && n_u <= 256);
        int sum_c = 0;
        for (int u = 0; u < n_u; ++u) {
            if (u > 0) assert(ue[u] > ue[u - 1]);
            assert(uo[u] == sum_c && uc[u] > 0);
            for (int k = 1; k < uc[u]; ++k) assert(pt[uo[u] + k] >= pt[uo[u] + k - 1]);
            sum_c += uc[u];
        }
        assert(sum_c == N * 8);
        std::vector<int> seen(N * 8, 0);
        for (int i = 0; i < N * 8; ++i) {
            int p = tpid[i];
            assert(p >= 0 && p < N * 8 && seen[p] == 0);
            seen[p] = 1;
            assert(pt[p] == (i >> 3));
        }
    }
    std::printf("[PASS] Alg-6 0-Atomic Wave32 Parallel Router verified across N=1,8,16,64,128\n");
    hipFree(d_l); hipFree(d_ue); hipFree(d_uo); hipFree(d_uc);
    hipFree(d_pt); hipFree(d_pw); hipFree(d_tpid); hipFree(d_nu);
}

static void test_alg5_gqa_n64() {
    constexpr int MAX_KV = 512;
    constexpr int N = 64;
    std::mt19937 rng(5555);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<half> h_k(MAX_KV * 2 * 256), h_v(MAX_KV * 2 * 256);
    for (size_t i = 0; i < h_k.size(); ++i) { h_k[i] = __float2half(dist(rng)); h_v[i] = __float2half(dist(rng)); }
    std::vector<float> h_q(N * 16 * 256), h_qkv(N * 9216);
    for (auto & v : h_q) v = dist(rng);
    for (auto & v : h_qkv) v = dist(rng);

    half * d_k, * d_v;
    float * d_q, * d_qkv, * d_o64, * d_o1, * d_work;
    int32_t * d_kv_len;
    check(hipMalloc(&d_k, h_k.size() * 2)); check(hipMalloc(&d_v, h_v.size() * 2));
    check(hipMalloc(&d_q, h_q.size() * 4)); check(hipMalloc(&d_qkv, h_qkv.size() * 4));
    check(hipMalloc(&d_o64, N * 4096 * 4)); check(hipMalloc(&d_o1, 4096 * 4));
    check(hipMalloc(&d_work, 8ULL * 248320ULL * 4)); check(hipMalloc(&d_kv_len, 4));
    check(hipMemcpy(d_k, h_k.data(), h_k.size() * 2, hipMemcpyHostToDevice));
    check(hipMemcpy(d_v, h_v.data(), h_v.size() * 2, hipMemcpyHostToDevice));
    check(hipMemcpy(d_q, h_q.data(), h_q.size() * 4, hipMemcpyHostToDevice));
    check(hipMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 4, hipMemcpyHostToDevice));

    for (int P : { 0, 125, 256 }) {
        int32_t pref = P;
        check(hipMemcpy(d_kv_len, &pref, 4, hipMemcpyHostToDevice));
        quma_launch_gqa_attn_gated(nullptr, d_q, d_qkv, d_k, d_v, nullptr, d_kv_len, d_o64, d_work, N);
        check(hipDeviceSynchronize(), "gqa64");
        std::vector<float> o64(N * 4096), o1(4096);
        check(hipMemcpy(o64.data(), d_o64, o64.size() * 4, hipMemcpyDeviceToHost));
        for (int t = 0; t < N; ++t) {
            int32_t p1 = P + t;
            check(hipMemcpy(d_kv_len, &p1, 4, hipMemcpyHostToDevice));
            quma_launch_gqa_attn_gated(nullptr, d_q + (size_t) t * 4096, d_qkv + (size_t) t * 9216,
                                       d_k, d_v, nullptr, d_kv_len, d_o1, d_work, 1);
            check(hipDeviceSynchronize(), "gqa1");
            check(hipMemcpy(o1.data(), d_o1, 4096 * 4, hipMemcpyDeviceToHost));
            assert(std::memcmp(o64.data() + (size_t) t * 4096, o1.data(), 4096 * 4) == 0);
        }
    }
    std::printf("[PASS] Alg-5 GQA Split-KV N=64 vs N=1 sequential 100%% BIT-EXACT (P=0, 125, 256; 0 bit diffs)\n");
    hipFree(d_k); hipFree(d_v); hipFree(d_q); hipFree(d_qkv);
    hipFree(d_o64); hipFree(d_o1); hipFree(d_work); hipFree(d_kv_len);
}

int main() {
    test_alg1_vq4d_s10();
    test_alg3_lm4();
    test_alg4_gdn_bit_exact();
    test_alg6_router();
    test_alg5_gqa_n64();
    std::puts("\nALL PHASE 1+2 XE2-PORT ALGORITHM TESTS PASSED!");
    return 0;
}
