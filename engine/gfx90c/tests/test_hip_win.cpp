// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Live Windows HIP Backend Verification & Telemetry Suite for AMD gfx90c (Vega 8)
#include "quma_hip_win_backend.hpp"
#include "quma_kernel_abi.h"
#include "quma_kernels_hsaco.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace quma;

static int g_failures = 0;
#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));         \
            ++g_failures;                                                                  \
            return 1;                                                                      \
        }                                                                                  \
    } while (0)

int main() {
    std::printf("=== Quma gfx90c Windows HIP Live Verification ===\n");

    HipWinBackend backend;
    CHECK(backend.is_ready(), "HipWinBackend failed to initialize");
    std::printf("[INFO] Device: %s | WaveSize: %u | RuntimeVer: %d\n",
                backend.device_name().c_str(), backend.wave_size(), backend.runtime_version());

    MemInfo mi{};
    CHECK(backend.mem_info(mi), "mem_info failed");
    std::printf("[INFO] HIP Mem: free=%.2f GiB / total=%.2f GiB | Host RAM: avail=%.2f GiB / total=%.2f GiB\n",
                (double) mi.vram_free / 1073741824.0,
                (double) mi.vram_total / 1073741824.0,
                (double) mi.gtt_free / 1073741824.0,
                (double) mi.gtt_total / 1073741824.0);

    // 1. Load embedded 107-kernel gfx90c HSACO
    CHECK(backend.load_module(kQumaGfx90cHsaco, kQumaGfx90cHsacoSize), "load_module failed");
    std::printf("[PASS] Loaded embedded gfx90c HSACO (%zu bytes, cov5_fallback=%d)\n",
                kQumaGfx90cHsacoSize, backend.abi_patched_cov5() ? 1 : 0);

    // 2. Verify core kernel symbol resolution
    const char * core_syms[] = {
        "k_quma_hc_init",
        "k_quma_hc_norm_quant",
        "k_quma_hc_lo_reduce",
        "k_quma_hc_post",
        "k_quma_quant_f16_g32",
        "k_quma_quant_f16_g64",
        "k_quma_rmsnorm_f32",
        "k_quma_silu_mul",
        "k_quma_copy_f32"
    };
    int resolved = 0;
    for (const char * s : core_syms) {
        if (backend.get_kernel(s).id != 0) {
            ++resolved;
        }
    }
    std::printf("[INFO] Core spot-check symbols resolved: %d/%zu\n",
                resolved, sizeof(core_syms) / sizeof(core_syms[0]));
    KernelHandle kh_hc_init = backend.get_kernel("k_quma_hc_init");
    CHECK(kh_hc_init.id != 0, "k_quma_hc_init not found");

    // 3. Test VRAM + GTT allocation & H2D/D2H roundtrip
    constexpr int N = 4;
    std::vector<float> h_embd((size_t) N * 2048);
    for (size_t i = 0; i < h_embd.size(); ++i) {
        h_embd[i] = std::sin((float) i * 0.013f) * 3.5f;
    }
    DeviceBuffer d_embd = backend.alloc_vram(h_embd.size() * sizeof(float));
    DeviceBuffer d_res  = backend.alloc_vram((size_t) N * 8192 * sizeof(float));
    CHECK(d_embd.gpu_va != 0 && d_res.gpu_va != 0, "VRAM alloc failed");
    CHECK(backend.copy_h2d(d_embd.gpu_va, h_embd.data(), h_embd.size() * sizeof(float)), "copy_h2d failed");
    CHECK(backend.memset_async(d_res.gpu_va, 0, (size_t) N * 8192 * sizeof(float)), "memset_async failed");
    CHECK(backend.sync(), "sync after memset failed");

    QumaHcInitArgs hc_args{};
    hc_args.embd_va   = d_embd.gpu_va;
    hc_args.res_hc_va = d_res.gpu_va;
    hc_args.N         = (uint32_t) N;
    CHECK(backend.dispatch(kh_hc_init, 8, (uint32_t) N, 1, 64, 1, 1, &hc_args, sizeof(hc_args)),
          "dispatch(k_quma_hc_init) failed");
    CHECK(backend.sync(), "sync after k_quma_hc_init failed");

    std::vector<float> h_res((size_t) N * 8192, -1.0f);
    CHECK(backend.copy_d2h(h_res.data(), d_res.gpu_va, h_res.size() * sizeof(float)), "copy_d2h failed");

    double max_err = 0.0;
    for (int t = 0; t < N; ++t) {
        for (int s = 0; s < 4; ++s) {
            for (int d = 0; d < 2048; ++d) {
                const float got = h_res[(size_t) t * 8192 + (size_t) s * 2048 + d];
                const float exp = h_embd[(size_t) t * 2048 + d];
                const double e  = std::fabs((double) got - (double) exp);
                if (e > max_err) max_err = e;
            }
        }
    }
    CHECK(max_err == 0.0, "k_quma_hc_init output mismatch");
    std::printf("[PASS] k_quma_hc_init (N=%d) live GPU execution: max_err=%.6e\n", N, max_err);

    // 4. Test GTT pinned allocation
    DeviceBuffer gtt = backend.alloc_gtt(4 * 1024 * 1024, true);
    CHECK(gtt.gpu_va != 0 && gtt.host_ptr != nullptr, "alloc_gtt failed");
    std::memset(gtt.host_ptr, 0x5A, 4096);
    CHECK(backend.copy_d2d(d_res.gpu_va, gtt.gpu_va, 4096), "copy_d2d GTT->VRAM failed");
    uint8_t check_b[4]{};
    CHECK(backend.copy_d2h(check_b, d_res.gpu_va, 4), "copy_d2h check failed");
    CHECK(check_b[0] == 0x5A && check_b[3] == 0x5A, "GTT->VRAM copy content mismatch");
    backend.free_buf(gtt);
    std::printf("[PASS] GTT pinned alloc & GTT->VRAM copy_d2d verified\n");

    // 5. Test 100-node graph capture & replay latency
    CHECK(backend.memset_async(d_res.gpu_va, 0, (size_t) N * 8192 * sizeof(float)), "memset before graph failed");
    GraphHandle gh = backend.graph_begin();
    CHECK(gh.valid(), "graph_begin failed");
    constexpr int kNodes = 100;
    for (int i = 0; i < kNodes; ++i) {
        CHECK(backend.graph_dispatch(gh, kh_hc_init, 8, (uint32_t) N, 1, 64, 1, 1, &hc_args, sizeof(hc_args)),
              "graph_dispatch failed");
    }
    CHECK(backend.graph_end(gh), "graph_end failed");
    // Warmup
    CHECK(backend.graph_submit_sync(gh), "graph_submit_sync warmup failed");
    constexpr int kIters = 20;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
        CHECK(backend.graph_submit_sync(gh), "graph_submit_sync iter failed");
    }
    auto t1 = std::chrono::steady_clock::now();
    const double avg_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / kIters;
    const double us_per_node = (avg_ms * 1000.0) / kNodes;
    std::printf("[PASS] %d-node graph replay: %.3f ms/submit (%.2f us/dispatch, avg over %d iters)\n",
                kNodes, avg_ms, us_per_node, kIters);
    backend.graph_destroy(gh);

    backend.free_buf(d_embd);
    backend.free_buf(d_res);

    // 6. H2D / D2H / D2D bandwidth benchmark (256 MiB)
    constexpr size_t kBwBytes = 256ULL * 1024ULL * 1024ULL;
    DeviceBuffer bw_a = backend.alloc_vram(kBwBytes);
    DeviceBuffer bw_b = backend.alloc_vram(kBwBytes);
    if (bw_a.gpu_va != 0 && bw_b.gpu_va != 0) {
        CHECK(backend.memset_async(bw_a.gpu_va, 1, kBwBytes), "bw memset failed");
        CHECK(backend.sync(), "bw memset sync failed");
        CHECK(backend.copy_d2d(bw_b.gpu_va, bw_a.gpu_va, kBwBytes), "bw warmup d2d failed");
        CHECK(backend.sync(), "bw warmup sync failed");
        auto bt0 = std::chrono::steady_clock::now();
        constexpr int kBwIters = 8;
        for (int i = 0; i < kBwIters; ++i) {
            CHECK(backend.copy_d2d(bw_b.gpu_va, bw_a.gpu_va, kBwBytes), "bw d2d failed");
        }
        CHECK(backend.sync(), "bw sync failed");
        auto bt1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(bt1 - bt0).count();
        const double gbps = (2.0 * (double) kBwBytes * kBwIters) / sec / 1e9;
        std::printf("[BENCH] D2D copy (256 MiB, R+W): %.2f GB/s\n", gbps);
    }
    backend.free_buf(bw_a);
    backend.free_buf(bw_b);

    std::printf("\n=== SUMMARY: ALL LIVE GPU TESTS PASSED (0 failures) ===\n");
    return g_failures ? 1 : 0;
}
