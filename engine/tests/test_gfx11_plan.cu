// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Run both launch plans on one GPU. No model or driver-specific test data.
#include "../quma_gfx11_plan.cuh"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <vector>

// These tests use assertions even in an optimized build.
#ifdef NDEBUG
#error Build test_gfx11_plan without NDEBUG
#endif

static void check(hipError_t status) {
    if (status != hipSuccess) {
        std::fprintf(stderr, "%s\n", hipGetErrorString(status));
        std::exit(1);
    }
}

static void check_projection(QumaGfx11Plan base, QumaGfx11Plan tuned, int m, int k) {
    const int groups = k / 32;
    const size_t packed = size_t(m) * groups * sizeof(uint4);
    const size_t bytes = packed + size_t(m) * groups * sizeof(half);
    const size_t input = 16 * groups * sizeof(uint4);
    const size_t output = 16 * m * sizeof(float);
    uint8_t * weights;
    uint4 * lo, * hi;
    float2 * scales;
    float * y;
    check(hipMalloc(&weights, bytes));
    check(hipMalloc(&lo, input));
    check(hipMalloc(&hi, input));
    check(hipMalloc(&scales, input / 2));
    check(hipMalloc(&y, output));
    std::vector<uint8_t> w(bytes, 0x31);
    std::vector<uint4> x(groups * 16);
    std::vector<float2> ds(groups * 16);
    for (size_t i = 0; i < packed; ++i) w[i] = uint8_t((i * 37) ^ (i >> 9));
    for (size_t i = 0; i < x.size(); ++i) {
        const unsigned v = unsigned(i) * 2654435761u;
        x[i] = make_uint4(v, ~v, v >> 4, v << 2);
        ds[i] = make_float2(float(i + 1) / 137.0f, float(i % 19));
    }
    check(hipMemcpy(weights, w.data(), bytes, hipMemcpyHostToDevice));
    check(hipMemcpy(lo, x.data(), input, hipMemcpyHostToDevice));
    check(hipMemset(hi, 0x82, input));
    check(hipMemcpy(scales, ds.data(), input / 2, hipMemcpyHostToDevice));
    std::vector<float> expected(16 * m), actual(16 * m);
    for (int n : {1, 8, 9, 10, 11, 12, 13, 14, 15, 16}) {
        // Compare the unused rows as well to catch a rounded-up tile write.
        check(hipMemset(y, 0xff, output));
        base.project(nullptr, weights, packed, lo, hi, scales, y, m, k, n);
        check(hipMemcpy(expected.data(), y, output, hipMemcpyDeviceToHost));
        check(hipMemset(y, 0xff, output));
        tuned.project(nullptr, weights, packed, lo, hi, scales, y, m, k, n);
        check(hipMemcpy(actual.data(), y, output, hipMemcpyDeviceToHost));
        assert(std::memcmp(expected.data(), actual.data(), output) == 0);
    }
    if (m == 8192 && k == 256) {
        // All four residual streams contribute to a single 2048-wide result.
        float * xn;
        check(hipMalloc(&xn, m * sizeof(float)));
        check(hipMemset(xn, 0x3b, m * sizeof(float)));
        constexpr size_t mixed_bytes = 2048 * sizeof(float);
        base.hc_up(nullptr, weights, packed, lo, hi, scales, xn, y, 1);
        check(hipMemcpy(expected.data(), y, mixed_bytes, hipMemcpyDeviceToHost));
        check(hipMemset(y, 0xff, mixed_bytes));
        tuned.hc_up(nullptr, weights, packed, lo, hi, scales, xn, y, 1);
        check(hipMemcpy(actual.data(), y, mixed_bytes, hipMemcpyDeviceToHost));
        assert(std::memcmp(expected.data(), actual.data(), mixed_bytes) == 0);
        check(hipFree(xn));
    }
    check(hipFree(y));
    check(hipFree(scales));
    check(hipFree(hi));
    check(hipFree(lo));
    check(hipFree(weights));
}

template<class T>
static T * upload(const std::vector<T> & src) {
    T * dst;
    const size_t bytes = src.size() * sizeof(T);
    check(hipMalloc(&dst, bytes));
    check(hipMemcpy(dst, src.data(), bytes, hipMemcpyHostToDevice));
    return dst;
}

static void check_gates(QumaGfx11Plan base, QumaGfx11Plan tuned) {
    std::vector<uint16_t> w(256 * 2048);
    std::vector<float> x(2048);
    for (unsigned i = 0; i < w.size(); ++i) {
        unsigned v = i * 2654435761u;
        w[i] = uint16_t(0x3000 | ((v >> 20) & 0xfff) | (v & 0x8000));
    }
    for (unsigned i = 0; i < x.size(); ++i)
        x[i] = float(int((i * 1237) % 307) - 153) / 97.0f;
    auto weights = upload(w);
    auto input = upload(x);
    auto scores = upload(std::vector<float>(256));
    for (int rows : {64, 256}) {
        float expected[256], actual[256];
        auto run = [&](QumaGfx11Plan plan, float * dst) {
            check(hipMemset(scores, 0xff, rows * sizeof(float)));
            plan.gate(nullptr, reinterpret_cast<const half *>(weights), input, scores, rows, 1);
            check(hipMemcpy(dst, scores, rows * sizeof(float), hipMemcpyDeviceToHost));
        };
        run(base, expected);
        run(tuned, actual);
        assert(std::memcmp(expected, actual, rows * sizeof(float)) == 0);
    }

    // Compare every intermediate routing array, including the ordering of
    // equal scores and the permutation used by the final weighted sum.
    auto indices = upload(std::vector<int32_t>(41));
    auto probs = upload(std::vector<float>(8));
    auto route = [&](QumaGfx11Plan plan) {
        plan.route(nullptr, 1, scores, indices, indices + 8, indices + 16,
                   indices + 24, probs, indices + 32, indices + 40);
        std::vector<int32_t> result(49);
        check(hipMemcpy(result.data(), indices, 41 * sizeof(int32_t), hipMemcpyDeviceToHost));
        check(hipMemcpy(result.data() + 41, probs, 8 * sizeof(float), hipMemcpyDeviceToHost));
        assert(result[40] == 8);
        return result;
    };
    for (int test = 0; test < 3; ++test) {
        if (test == 1) check(hipMemset(scores, 0, 256 * sizeof(float)));
        if (test == 2) {
            for (int i = 0; i < 256; ++i) x[i] = float((i * 47) % 17);
            check(hipMemcpy(scores, x.data(), 256 * sizeof(float), hipMemcpyHostToDevice));
        }
        auto expected = route(base);
        check(hipMemset(indices, 0xff, 41 * sizeof(int32_t)));
        check(hipMemset(probs, 0xff, 8 * sizeof(float)));
        assert(route(tuned) == expected);
    }
    check(hipFree(indices));
    check(hipFree(probs));
    check(hipFree(weights));
    check(hipFree(input));
    check(hipFree(scores));
}

static void check_moe_down(QumaGfx11Plan base, QumaGfx11Plan tuned) {
    // Six experts serve eight routes. Cover the scalar path, a pair with
    // an odd tail, inactive grid rows, and both halves of the shared LUT.
    std::vector<uint8_t> w(6 * QUMA_DN_SOA_EX_BYTES, 0x34);
    for (int e = 0; e < 6; ++e) {
        for (size_t i = 0; i < QUMA_DN_SOA_QS_BYTES; ++i)
            w[e * QUMA_DN_SOA_EX_BYTES + i] = uint8_t(i * 17 + (i >> 8) + e);
    }
    std::vector<uint32_t> table(128, 0);
    for (unsigned i = 0; i < 125; ++i) table[i] = i * 0x00010307u;
    std::vector<int32_t> x(8 * 140);
    for (unsigned i = 0; i < x.size(); ++i) x[i] = int32_t(i * 2654435761u);
    auto lut = upload(table);
    auto weights = upload(w);
    auto count = upload<int32_t>({6});
    auto ids = upload<int32_t>({4, 1, 2, 3, 5, 0});
    auto offsets = upload<int32_t>({0, 1, 4, 5, 6, 7});
    auto counts = upload<int32_t>({1, 3, 1, 1, 1, 1});
    auto tokens = upload(std::vector<int32_t>(8));
    auto probs = upload(std::vector<float>(8, 0.125f));
    auto input = upload(x);
    auto scales = upload(std::vector<float>(16, 0.3f));
    float * dst;
    constexpr size_t bytes = 8 * 2048 * sizeof(float);
    check(hipMalloc(&dst, bytes));
    auto run = [&](QumaGfx11Plan plan, int pattern) {
        std::vector<float> result(8 * 2048);
        check(hipMemset(dst, pattern, bytes));
        plan.moe_down(nullptr, 1, lut, weights, count, ids, offsets, counts, tokens,
                      probs, input, scales, dst);
        check(hipMemcpy(result.data(), dst, bytes, hipMemcpyDeviceToHost));
        return result;
    };
    auto expected = run(base, 0);
    auto actual = run(tuned, 0xff);
    assert(std::memcmp(expected.data(), actual.data(), bytes) == 0);
    for (void * p : std::vector<void *>{lut, weights, count, ids, offsets, counts, tokens,
                                      probs, input, scales, dst}) check(hipFree(p));
}

static __global__ void expand_codes(uint32_t * out) {
    out[threadIdx.x] = quma_perm_lloyd4(0xabcdef00u | threadIdx.x);
}

static void check_codes() {
    uint32_t actual[256];
    uint32_t * dst;
    check(hipMalloc(&dst, sizeof(actual)));
    expand_codes<<<1, 256>>>(dst);
    check(hipMemcpy(actual, dst, sizeof(actual), hipMemcpyDeviceToHost));
    check(hipFree(dst));
    for (unsigned i = 0; i < 256; ++i) {
        uint32_t expected = 0;
        for (int j = 0; j < 4; ++j) {
            unsigned code = (i >> (2 * j)) & 3u;
            expected |= ((QUMA_LLOYD4_I8X4 >> (8 * code)) & 255u) << (8 * j);
        }
        assert(actual[i] == expected);
    }
}

static void check_wmma_n64(QumaGfx11Plan phoenix, QumaGfx11Plan high_cu, int m, int k) {
    const int groups = k / 32;
    const size_t packed = size_t(m) * groups * sizeof(uint4);
    const size_t bytes = packed + size_t(m) * groups * sizeof(half);
    const size_t input = 64 * groups * sizeof(uint4);
    const size_t output = 64 * m * sizeof(float);
    uint8_t * weights;
    uint4 * lo, * hi;
    float2 * scales;
    float * y;
    check(hipMalloc(&weights, bytes));
    check(hipMalloc(&lo, input));
    check(hipMalloc(&hi, input));
    check(hipMalloc(&scales, input / 2));
    check(hipMalloc(&y, output));
    std::vector<uint8_t> w(bytes, 0x31);
    std::vector<uint4> x(groups * 64);
    std::vector<float2> ds(groups * 64);
    for (size_t i = 0; i < packed; ++i) w[i] = uint8_t((i * 37) ^ (i >> 9));
    for (size_t i = 0; i < x.size(); ++i) {
        const unsigned v = unsigned(i) * 2654435761u;
        x[i] = make_uint4(v, ~v, v >> 4, v << 2);
        ds[i] = make_float2(float((i % 251) + 1) / 137.0f, 0.0f);
    }
    check(hipMemcpy(weights, w.data(), bytes, hipMemcpyHostToDevice));
    check(hipMemcpy(lo, x.data(), input, hipMemcpyHostToDevice));
    check(hipMemset(hi, 0x82, input));
    check(hipMemcpy(scales, ds.data(), input / 2, hipMemcpyHostToDevice));

    std::vector<float> expected(64 * m), actual_ph(64 * m), actual_hc(64 * m);
    // Scalar NT=16 reference (four 16-token slices)
    check(hipMemset(y, 0xff, output));
    const auto * wq = reinterpret_cast<const uint4 *>(weights);
    const auto * ws = reinterpret_cast<const half *>(weights + packed);
    for (int off = 0; off < 64; off += 16) {
        if (m <= 4096) k_quma_dense_w4a8_g32_soa_v2<16, true, 64> <<<m / 64,  64>>>(wq, ws, lo, hi, scales, y, m, k, off);
        else           k_quma_dense_w4a8_g32_soa_v2<16, true, 128><<<m / 128, 128>>>(wq, ws, lo, hi, scales, y, m, k, off);
    }
    check(hipMemcpy(expected.data(), y, output, hipMemcpyDeviceToHost));

    // Phoenix WMMA (m64n64)
    check(hipMemset(y, 0xff, output));
    phoenix.project(nullptr, weights, packed, lo, hi, scales, y, m, k, 64);
    check(hipMemcpy(actual_ph.data(), y, output, hipMemcpyDeviceToHost));
    assert(std::memcmp(expected.data(), actual_ph.data(), output) == 0);

    // High-CU WMMA (m32n64 for M<=4096, m64n64 for M>4096)
    check(hipMemset(y, 0xff, output));
    high_cu.project(nullptr, weights, packed, lo, hi, scales, y, m, k, 64);
    check(hipMemcpy(actual_hc.data(), y, output, hipMemcpyDeviceToHost));
    assert(std::memcmp(expected.data(), actual_hc.data(), output) == 0);

    check(hipFree(y));
    check(hipFree(scales));
    check(hipFree(hi));
    check(hipFree(lo));
    check(hipFree(weights));
}

int main() {
    check_codes();
    hipDeviceProp_t dp{};
    check(hipGetDeviceProperties(&dp, 0));
    const bool running_on_rdna2 = std::strncmp(dp.gcnArchName, "gfx103", 6) == 0;

    const auto base = QumaGfx11Plan::for_device("gfx1199");
    const auto r610m = QumaGfx11Plan::for_device("gfx1036:xnack-");
    assert(r610m.rdna2_610m && r610m.tuned_gfx11() && !r610m.use_wmma() && !r610m.high_cu && !base.rdna2_610m);
    assert(QumaGfx11Plan::for_device("gfx1036").rdna2_610m);
    assert(!QumaGfx11Plan::for_device("gfx10360").rdna2_610m);
    assert(r610m.cache_forward(16, false) && r610m.cache_forward(64, false) && !r610m.cache_forward(16, true));
    assert(!r610m.cache_forward(15, false) && r610m.fuse_decode(1, false) && !r610m.fuse_decode(1, true));
    check_projection(base, r610m, 12288, 2048);
    check_projection(base, r610m, 9216, 2048);
    check_projection(base, r610m, 2048, 4096);
    check_projection(base, r610m, 8192, 256);
    check_gates(base, r610m);
    check_moe_down(base, r610m);

    const auto phoenix = QumaGfx11Plan::for_device("gfx1103:xnack-");
    const auto halo = QumaGfx11Plan::for_device("gfx1151:xnack-");
    const auto krackan = QumaGfx11Plan::for_device("gfx1152");
    const auto navi31 = QumaGfx11Plan::for_device("gfx1100");
    const auto wgp_high = QumaGfx11Plan::for_device("gfx1199", 20);
    assert(phoenix.phoenix && !phoenix.strix_point && !phoenix.high_cu && !base.phoenix && !base.high_cu);
    assert(halo.high_cu && !halo.strix_point && halo.fuse_decode(1, false));
    assert(navi31.high_cu && navi31.fuse_decode(1, false) && navi31.cache_forward(64, false));
    assert(krackan.krackan && krackan.tuned_gfx11() && !krackan.high_cu && krackan.cache_forward(64, false));
    assert(wgp_high.high_cu && wgp_high.fuse_decode(1, false));
    assert(QumaGfx11Plan::for_device("gfx1103").phoenix);
    assert(!QumaGfx11Plan::for_device("gfx11030").phoenix);
    assert(phoenix.cache_forward(16, false) && phoenix.cache_forward(64, false) && !phoenix.cache_forward(16, true) && !phoenix.cache_forward(64, true));
    assert(!phoenix.cache_forward(15, false) && !phoenix.fuse_decode(1, false));
    check_projection(base, phoenix, 12288, 2048);
    check_projection(base, phoenix, 9216, 2048);
    check_projection(base, phoenix, 2048, 4096);
    if (!running_on_rdna2) {
        check_wmma_n64(phoenix, navi31, 2048, 4096);
        check_wmma_n64(phoenix, navi31, 9216, 2048);
    } else {
        check_wmma_n64(r610m, r610m, 2048, 4096);
        check_wmma_n64(r610m, r610m, 9216, 2048);
    }
    check_moe_down(base, phoenix);
    const auto tuned = QumaGfx11Plan::for_device("gfx1150:xnack-");
    assert(tuned.strix_point && tuned.high_cu && !base.strix_point);
    assert(!QumaGfx11Plan::for_device("gfx11500").strix_point);
    assert(!base.cache_forward(16, false) && tuned.cache_forward(16, false) && tuned.cache_forward(64, false));
    assert(!tuned.cache_forward(16, true) && !tuned.cache_forward(8, false));
    assert(tuned.cache_forward(8, true));
    check_projection(base, tuned, 12288, 2048);
    check_projection(base, tuned, 9216, 2048);
    check_projection(base, tuned, 2048, 4096);
    check_projection(base, tuned, 8192, 256);
    check_gates(base, tuned);
    check_gates(base, navi31);
    check_moe_down(base, tuned);
    check_moe_down(base, halo);

    constexpr int vocab = 248320;
    float * logits, * scratch, * scores;
    int32_t * ids;
    check(hipMalloc(&logits, 8 * vocab * sizeof(float)));
    check(hipMalloc(&scratch, 4096));
    check(hipMalloc(&scores, 8 * sizeof(float)));
    check(hipMalloc(&ids, 8 * sizeof(int32_t)));
    for (int v : {32, 16384, vocab}) {
        std::vector<float> data(8 * v, -10.0f);
        for (int t = 0; t < 8; ++t) {
            // Ties in separate stripes, including a late stripe with a lower ID.
            data[t * v + (v > 32 ? 9000 + t : t)] = 1.0f + t;
            data[t * v + v - 1] = 1.0f + t;
        }
        check(hipMemcpy(logits, data.data(), data.size() * sizeof(float), hipMemcpyHostToDevice));
        for (int n : {1, 2, 5, 6, 8}) {
            for (auto plan : {base, tuned, phoenix, r610m}) {
                plan.argmax(nullptr, logits, v, n, ids, scores, scratch);
                int32_t result[8];
                float values[8];
                check(hipMemcpy(result, ids, n * sizeof(int32_t), hipMemcpyDeviceToHost));
                check(hipMemcpy(values, scores, n * sizeof(float), hipMemcpyDeviceToHost));
                for (int t = 0; t < n; ++t) {
                    assert(result[t] == (v > 32 ? 9000 + t : t));
                    assert(values[t] == 1.0f + t);
                }
            }
        }
    }
    check(hipFree(ids));
    check(hipFree(scores));
    check(hipFree(scratch));
    check(hipFree(logits));
    std::puts("GFX11 dispatch, graph keys, projection, MoE and argmax parity passed");
}
