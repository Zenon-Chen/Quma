// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Synthetic weights and valid top-8 routes (including hot-expert pcnt > 4 and N=64). Run on one GPU without a model.
#include "../quma_gfx11_plan.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void check(hipError_t rc) {
    if (rc != hipSuccess) {
        std::fprintf(stderr, "%s\n", hipGetErrorString(rc));
        std::exit(1);
    }
}

template<class T>
static T * upload(const std::vector<T> & v) {
    T * dst;
    check(hipMalloc(&dst, v.size() * sizeof(T)));
    check(hipMemcpy(dst, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
    return dst;
}

int main() {
    const auto phoenix = QumaGfx11Plan::for_device("gfx1103:xnack-");
    const auto high_cu = QumaGfx11Plan::for_device("gfx1100");
    const auto rdna2   = QumaGfx11Plan::for_device("gfx1036");
    std::mt19937 rng(1103);
    auto weights = [&](size_t size, size_t packed) {
        std::vector<uint8_t> w(256 * size);
        for (size_t i = 0; i < w.size(); ++i)
            w[i] = (i % size < packed) ? rng() : 0x11 + rng() % 24;
        return upload(w);
    };
    auto gu = weights(QUMA_GU_SOA_EX_BYTES, QUMA_GU_SOA_QS_BYTES);
    auto dn = weights(QUMA_DN_SOA_EX_BYTES, QUMA_DN_SOA_QS_BYTES);
    std::vector<uint32_t> lut(128);
    for (uint32_t & v : lut) v = rng() & 0x00ffffff;
    auto table = upload(lut);
    constexpr int MAX_PAIRS = 64 * 8;
    std::vector<int32_t> q(MAX_PAIRS * 140);
    for (int32_t & v : q) v = int32_t(rng());
    auto input = upload(q);
    std::vector<float> scales(MAX_PAIRS * 2), probs(MAX_PAIRS);
    for (float & v : scales) v = (1 + rng() % 128) / 8192.f;
    for (float & v : probs) v = (1 + rng() % 128) / 1024.f;
    auto sc = upload(scales);
    auto pw = upload(probs);
    auto out = upload(std::vector<float>((size_t) MAX_PAIRS * 2048));
    auto metadata = upload(std::vector<int32_t>(1 + 4 * MAX_PAIRS));
    auto ids = metadata + 1, offsets = ids + MAX_PAIRS, counts = offsets + MAX_PAIRS, tokens = counts + MAX_PAIRS;

    std::vector<int> ns = {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 64};
    for (int n : ns) {
        const int n_trials = (n == 64) ? 4 : 10;
        const int max_grid_u = (n * 8 < 256) ? (n * 8) : 256;
        for (int trial = 0; trial < n_trials; ++trial) {
            // Cover fully shared (pcnt == n, tests hot-expert cached path > 4!), disjoint, and mixed routes.
            std::vector<int> pairs[256];
            for (int t = 0; t < n; ++t) {
                const int first = (trial == 0) ? 248
                                : (trial == 1) ? ((8 * t) % 248)
                                : int(rng() % std::min(248, std::max(1, trial * 16)));
                for (int k = 0; k < 8; ++k) pairs[first + k].push_back(t);
            }
            std::vector<int32_t> data(1 + 4 * MAX_PAIRS, -1);
            int experts = 0, pos = 0;
            for (int e = 0; e < 256; ++e) {
                if (pairs[e].empty()) continue;
                data[1 + experts] = e;
                data[1 + MAX_PAIRS + experts] = pos;
                data[1 + 2 * MAX_PAIRS + experts++] = int(pairs[e].size());
                for (int t : pairs[e]) data[1 + 3 * MAX_PAIRS + pos++] = t;
            }
            data[0] = experts;
            check(hipMemcpy(metadata, data.data(), data.size() * sizeof(int32_t), hipMemcpyHostToDevice));
            for (int kind = 0; kind < 3; ++kind) { // 0=GU, 1=Base5 DN, 2=VQ4D-S10 DN
                const size_t len = (size_t)(kind == 0 ? 512 : 2048) * 8 * n;
                std::vector<float> a(len), b(len);
                const auto & plan = (trial % 3 == 0) ? rdna2 : ((trial % 3 == 1) ? high_cu : phoenix);
                for (bool tuned : {false, true}) {
                    check(hipMemset(out, tuned ? 0xff : 0, len * sizeof(float)));
                    if (kind == 0) {
                        auto x = reinterpret_cast<const int4 *>(input);
                        if (tuned)
                            plan.moe_up(nullptr, n, gu, metadata, ids, offsets, counts, tokens, x, sc, out);
                        else
                            k_quma_moe_gu_4a_soa_dedup<<<dim3(8, max_grid_u), 64>>>(
                                gu, metadata, ids, offsets, counts, tokens, x, sc, out);
                    } else if (kind == 1) {
                        if (tuned)
                            plan.moe_down(nullptr, n, table, dn, metadata, ids, offsets, counts,
                                          tokens, pw, input, sc, out);
                        else
                            k_quma_moe_dn_base5_soa_dedup<64><<<dim3(32, max_grid_u), 64>>>(
                                table, dn, metadata, ids, offsets, counts, tokens, pw, input, sc, out);
                    } else {
                        if (tuned)
                            plan.moe_down_vq4d_s10(nullptr, n, dn, metadata, ids, offsets, counts,
                                                   pw, input, sc, out);
                        else
                            k_quma_moe_dn_vq4d_s10_soa_dedup<64><<<dim3(32, max_grid_u), 64>>>(
                                dn, metadata, ids, offsets, counts, pw, input, sc, out);
                    }
                    check(hipGetLastError());
                    check(hipMemcpy((tuned ? b : a).data(), out, len * sizeof(float), hipMemcpyDeviceToHost));
                }
                if (std::memcmp(a.data(), b.data(), len * sizeof(float))) {
                    std::fprintf(stderr, "MoE parity failed n=%d trial=%d kind=%d\n", n, trial, kind);
                    return 2;
                }
            }
        }
    }
    for (void * p : std::vector<void *>{gu, dn, table, input, sc, pw, out, metadata}) check(hipFree(p));
    std::puts("MoE GU, Base-5 DN, and VQ4D-S10 DN multi-token cached reuse parity passed (N=1..64)");
}
