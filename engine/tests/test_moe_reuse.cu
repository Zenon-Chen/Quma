// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Synthetic weights and valid top-8 routes. Run on one GPU without a model.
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
    std::vector<int32_t> q(128 * 140);
    for (int32_t & v : q) v = int32_t(rng());
    auto input = upload(q);
    std::vector<float> scales(256), probs(128);
    for (float & v : scales) v = (1 + rng() % 128) / 8192.f;
    for (float & v : probs) v = (1 + rng() % 128) / 1024.f;
    auto sc = upload(scales);
    auto pw = upload(probs);
    auto out = upload(std::vector<float>(128 * 2048));
    auto metadata = upload(std::vector<int32_t>(1 + 4 * 128));
    auto ids = metadata + 1, offsets = ids + 128, counts = offsets + 128, tokens = counts + 128;

    for (int n = 1; n <= 16; ++n) {
        for (int trial = 0; trial < 16; ++trial) {
            // Include fully shared, disjoint and partially shared assignments.
            std::vector<int> pairs[256];
            for (int t = 0; t < n; ++t) {
                const int first = trial == 0 ? 248 : trial == 1 ? 8 * t : int(rng() % (trial * 8));
                for (int k = 0; k < 8; ++k) pairs[first + k].push_back(t);
            }
            std::vector<int32_t> data(1 + 4 * 128, -1);
            int experts = 0, pos = 0;
            for (int e = 0; e < 256; ++e) {
                if (pairs[e].empty()) continue;
                data[1 + experts] = e;
                data[129 + experts] = pos;
                data[257 + experts++] = int(pairs[e].size());
                for (int t : pairs[e]) data[385 + pos++] = t;
            }
            data[0] = experts;
            check(hipMemcpy(metadata, data.data(), data.size() * sizeof(int32_t), hipMemcpyHostToDevice));
            for (bool down : {false, true}) {
                const size_t len = (down ? 2048 : 512) * 8 * n;
                std::vector<float> a(len), b(len);
                for (bool tuned : {false, true}) {
                    check(hipMemset(out, tuned ? 0xff : 0, len * sizeof(float)));
                    if (down) {
                        if (tuned)
                            phoenix.moe_down(nullptr, n, table, dn, metadata, ids, offsets, counts,
                                             tokens, pw, input, sc, out);
                        else
                            k_quma_moe_dn_base5_soa_dedup<64><<<dim3(32, 8 * n), 64>>>(
                                table, dn, metadata, ids, offsets, counts, tokens, pw, input, sc, out);
                    } else {
                        auto x = reinterpret_cast<const int4 *>(input);
                        if (tuned)
                            phoenix.moe_up(nullptr, n, gu, metadata, ids, offsets, counts, tokens, x, sc, out);
                        else
                            k_quma_moe_gu_4a_soa_dedup<<<dim3(8, 8 * n), 64>>>(
                                gu, metadata, ids, offsets, counts, tokens, x, sc, out);
                    }
                    check(hipGetLastError());
                    check(hipMemcpy((tuned ? b : a).data(), out, len * sizeof(float), hipMemcpyDeviceToHost));
                }
                if (std::memcmp(a.data(), b.data(), len * sizeof(float))) {
                    std::fprintf(stderr, "MoE parity failed n=%d trial=%d down=%d\n", n, trial, down);
                    return 2;
                }
            }
        }
    }
    for (void * p : std::vector<void *>{gu, dn, table, input, sc, pw, out, metadata}) check(hipFree(p));
    std::puts("MoE gate/up and down parity passed for 256 routes");
}
