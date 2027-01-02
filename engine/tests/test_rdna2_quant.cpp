// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Host-side exact mathematical verification of the RDNA 2 (gfx1036 / Radeon 610M)
// W4A8_G32_SOA split-4 dot-product identity against the RDNA 3 (gfx11) formulation.
//
// Build & run on Windows (no ROCm required):
//   cl.exe /nologo /std:c++17 /EHsc /O2 engine\tests\test_rdna2_quant.cpp /Fe:test-rdna2.exe
//   .\test-rdna2.exe
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>

#ifdef NDEBUG
#error Build test_rdna2_quant without NDEBUG
#endif

static inline int32_t sign_extend_4(uint32_t nib) {
    nib &= 0xFu;
    return (nib & 0x8u) ? static_cast<int32_t>(nib | 0xFFFFFFF0u) : static_cast<int32_t>(nib);
}

// Emulates RDNA 3 __builtin_amdgcn_sudot8(false, u4, false, b4, acc, false)
static inline int32_t ref_udot8_u(uint32_t u4, uint32_t b4, int32_t acc) {
    for (int i = 0; i < 8; ++i) {
        int32_t a = static_cast<int32_t>((u4 >> (4 * i)) & 0xFu);
        int32_t b = static_cast<int32_t>((b4 >> (4 * i)) & 0xFu);
        acc += a * b;
    }
    return acc;
}

// Emulates RDNA 3 __builtin_amdgcn_sudot8(false, u4, true, s4, acc, false)
static inline int32_t ref_rdna3_udot8_s(uint32_t u4, uint32_t s4, int32_t acc) {
    for (int i = 0; i < 8; ++i) {
        int32_t a = static_cast<int32_t>((u4 >> (4 * i)) & 0xFu);
        int32_t b = sign_extend_4(s4 >> (4 * i));
        acc += a * b;
    }
    return acc;
}

// Emulates RDNA 2 __builtin_amdgcn_sdot8(u4 ^ 0x88888888u, s4, acc, false)
static inline int32_t ref_rdna2_udot8_s(uint32_t u4, uint32_t s4, int32_t acc) {
    const uint32_t w_signed = u4 ^ 0x88888888u;
    for (int i = 0; i < 8; ++i) {
        int32_t a = sign_extend_4(w_signed >> (4 * i));
        int32_t b = sign_extend_4(s4 >> (4 * i));
        acc += a * b;
    }
    return acc;
}

int main() {
    // 1. Exhaustive element-wise proof for every weight w in [0..15] and quantized x in [-127..127]
    for (int w = 0; w <= 15; ++w) {
        const int32_t w_xor = sign_extend_4(static_cast<uint32_t>(w) ^ 0x8u);
        assert(w_xor == w - 8);
        for (int qi = -127; qi <= 127; ++qi) {
            const uint32_t l4 = static_cast<uint32_t>(qi & 0xF);
            const uint32_t h4 = static_cast<uint32_t>(((qi - static_cast<int>(l4)) >> 4) & 0xF);
            const int32_t h4_s = sign_extend_4(h4);
            assert(16 * h4_s + static_cast<int32_t>(l4) == qi);

            const int32_t exact = (w - 8) * qi;
            const int32_t rdna3 = (w * h4_s) * 16 + (w * static_cast<int32_t>(l4)) - 8 * qi;
            const int32_t rdna2 = (w_xor * h4_s) * 16 + (w * static_cast<int32_t>(l4)) - 8 * static_cast<int32_t>(l4);
            assert(rdna3 == exact);
            assert(rdna2 == exact);
        }
    }

    // 2. Randomized 32-element W4A8_G32_SOA wave-group verification (10,000 groups)
    std::mt19937 rng(20261036u);
    std::uniform_real_distribution<float> dist_x(-3.5f, 3.5f);
    std::uniform_int_distribution<uint32_t> dist_w(0u, 15u);

    float max_rel_fp32_diff = 0.0f;
    for (int trial = 0; trial < 10000; ++trial) {
        float x[32];
        float am = 0.0f;
        for (int i = 0; i < 32; ++i) {
            x[i] = (trial == 0) ? 0.0f : dist_x(rng);
            am = std::fmax(am, std::fabs(x[i]));
        }
        const float dx = am * (1.0f / 127.0f);
        const float isc = (am > 0.0f) ? (127.0f / am) : 0.0f;

        uint32_t q[4] = {}, xl[4] = {}, xh[4] = {};
        int32_t qsum = 0, lsum = 0, exact_int_dot = 0;
        for (int lane = 0; lane < 32; ++lane) {
            int qi = static_cast<int>(std::lrintf(x[lane] * isc));
            qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
            const uint32_t l4 = static_cast<uint32_t>(qi & 0xF);
            const uint32_t h4 = static_cast<uint32_t>(((qi - static_cast<int>(l4)) >> 4) & 0xF);
            const uint32_t w  = dist_w(rng);

            const int word = lane >> 3;
            const int sh   = (lane & 7) * 4;
            q[word]  |= (w  << sh);
            xl[word] |= (l4 << sh);
            xh[word] |= (h4 << sh);

            qsum += qi;
            lsum += static_cast<int32_t>(l4);
            exact_int_dot += (static_cast<int32_t>(w) - 8) * qi;
        }

        int32_t slo = 0, shi_r3 = 0, shi_r2 = 0;
        for (int w = 0; w < 4; ++w) {
            slo    = ref_udot8_u(q[w], xl[w], slo);
            shi_r3 = ref_rdna3_udot8_s(q[w], xh[w], shi_r3);
            shi_r2 = ref_rdna2_udot8_s(q[w], xh[w], shi_r2);
        }

        // Exact integer parity (must be 0 error!)
        const int32_t int_r3 = ((shi_r3 << 4) + slo) - 8 * qsum;
        const int32_t int_r2 = ((shi_r2 << 4) + slo) - 8 * lsum;
        assert(int_r3 == exact_int_dot);
        assert(int_r2 == exact_int_dot);

        // FP32 scaled parity matching kernel line:
        //   dw * (ds.x * (float)((shi << 4) + slo) - 8.0f * ds.y)
        const float dw = 0.03125f;
        const float fp_r3 = dw * (dx * static_cast<float>((shi_r3 << 4) + slo) - 8.0f * (dx * static_cast<float>(qsum)));
        const float fp_r2 = dw * (dx * static_cast<float>((shi_r2 << 4) + slo) - 8.0f * (dx * static_cast<float>(lsum)));
        const float denom = std::fmax(1.0f, std::fabs(fp_r3));
        const float rel = std::fabs(fp_r3 - fp_r2) / denom;
        if (rel > max_rel_fp32_diff) max_rel_fp32_diff = rel;
        assert(rel < 1e-6f);
    }

    std::printf("RDNA 2 (gfx1036) W4A8_G32_SOA parity PASSED (exhaustive + 10000 random groups, max_rel_fp32_diff=%.3e)\n",
                max_rel_fp32_diff);
    return 0;
}
