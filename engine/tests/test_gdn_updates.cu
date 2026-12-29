// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Compare every FP32 output and state word, including early flushes.
#include "../quma_forward.cuh"
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static void check(hipError_t status) {
    if (status != hipSuccess) {
        std::fprintf(stderr, "%s\n", hipGetErrorString(status));
        std::exit(1);
    }
}

template<typename T> struct Buffer {
    T * data = nullptr;
    explicit Buffer(size_t count) { check(hipMalloc(&data, count * sizeof(T))); }
    ~Buffer() { check(hipFree(data)); }
    Buffer(const Buffer &) = delete;
    Buffer & operator=(const Buffer &) = delete;
    void put(const T * src, size_t n) { check(hipMemcpy(data, src, n * sizeof(T), hipMemcpyHostToDevice)); }
    void get(T * dst, size_t n) { check(hipMemcpy(dst, data, n * sizeof(T), hipMemcpyDeviceToHost)); }
};

struct Context {
    hipStream_t stream = nullptr;
    float * d_gdn_ssm[1];
    float * d_gdn_qkv_save_all;
};

int main() {
    using namespace quma_gfx11;
    constexpr size_t layer_size = 32 * 128 * 128;
    constexpr size_t n_state = 30 * layer_size;
    constexpr size_t n_out = 30 * 4096;
    Buffer<float> state(n_state), scratch(30 * GDN_LAYER_STRIDE);
    Buffer<float> inputs(8 * 8192), gates(8 * 64), a(32), bias(32), out(n_out);
    Buffer<int32_t> pending(1);
    Context ctx{nullptr, {state.data}, scratch.data};
    std::mt19937 rng(1150);
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
    std::vector<float> initial(n_state), reference(n_state), actual(n_state);
    std::vector<float> expected(8 * n_out), observed(n_out);
    for (auto & v : initial) v = dist(rng);
    inputs.put(initial.data(), 8 * 8192);
    gates.put(initial.data() + 8 * 8192, 8 * 64);
    bias.put(initial.data() + 9 * 8192, 32);
    std::vector<float> decay(32);
    for (auto & v : decay) v = -std::abs(dist(rng));
    a.put(decay.data(), 32);

    for (int steps : {1, 2, 3, 4, 5, 7, 8}) {
        for (bool fused : {false, true}) {
            state.put(initial.data(), n_state);
            check(hipMemset(scratch.data, 0xff, 30 * GDN_LAYER_STRIDE * sizeof(float)));
            GdnUpdates updates;
            for (int t = 0; t < steps; ++t) {
                const int32_t cursor = updates.next();
                pending.put(&cursor, 1);
                for (int layer = 0; layer < 30; ++layer) {
                    float * base = state.data + layer * layer_size;
                    float * y = out.data + layer * 4096;
                    if (fused) {
                        k_quma_gdn_recurrence<true><<<dim3(32, 16), 64>>>(
                            inputs.data + t * 8192, gates.data + t * 64, a.data, bias.data,
                            base, y, 1, 1, 1e-6f, scratch.data + layer * GDN_LAYER_STRIDE, pending.data);
                    } else {
                        k_quma_gdn_recurrence<false><<<dim3(32, 16), 64>>>(
                            inputs.data + t * 8192, gates.data + t * 64, a.data, bias.data,
                            base, y, 1, 1, 1e-6f);
                    }
                }
                float * saved = expected.data() + t * n_out;
                out.get(fused ? observed.data() : saved, n_out);
                if (fused && std::memcmp(observed.data(), saved, n_out * sizeof(float))) {
                    std::fprintf(stderr, "output differs at step %d\n", t);
                    return 2;
                }
            }
            if (fused) check(updates.finish(ctx));
            state.get(fused ? actual.data() : reference.data(), n_state);
        }
        if (std::memcmp(actual.data(), reference.data(), n_state * sizeof(float))) {
            std::fprintf(stderr, "state differs after %d steps\n", steps);
            return 3;
        }
    }
    std::puts("GDN sequential outputs and 30-layer state match for all flush positions");
}
