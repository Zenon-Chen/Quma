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
#include <string>
#include <vector>

using namespace quma;

// Extract all AMDHSA kernel descriptor (*.kd) symbols from embedded HSACO ELF
static std::vector<std::string> extract_hsaco_kernels(const uint8_t * elf, size_t sz) {
    std::vector<std::string> out;
    if (sz < 64 || elf[0] != 0x7f || elf[1] != 'E' || elf[2] != 'L' || elf[3] != 'F') return out;
    uint64_t shoff = 0;
    uint16_t shentsize = 0, shnum = 0;
    std::memcpy(&shoff, elf + 40, 8);
    std::memcpy(&shentsize, elf + 58, 2);
    std::memcpy(&shnum, elf + 60, 2);
    if (shoff == 0 || shentsize < 64 || shoff + (uint64_t) shentsize * shnum > sz) return out;
    for (uint16_t i = 0; i < shnum; ++i) {
        const uint8_t * sh = elf + shoff + (size_t) i * shentsize;
        uint32_t sh_type = 0, sh_link = 0;
        uint64_t sh_offset = 0, sh_size = 0, sh_entsize = 0;
        std::memcpy(&sh_type, sh + 4, 4);
        std::memcpy(&sh_offset, sh + 24, 8);
        std::memcpy(&sh_size, sh + 32, 8);
        std::memcpy(&sh_link, sh + 40, 4);
        std::memcpy(&sh_entsize, sh + 56, 8);
        if (sh_type != 11 && sh_type != 2) continue;
        if (sh_link >= shnum || sh_entsize < 24 || sh_offset + sh_size > sz) continue;
        const uint8_t * strsh = elf + shoff + (size_t) sh_link * shentsize;
        uint64_t str_off = 0, str_sz = 0;
        std::memcpy(&str_off, strsh + 24, 8);
        std::memcpy(&str_sz, strsh + 32, 8);
        if (str_off + str_sz > sz) continue;
        for (uint64_t off = 0; off + sh_entsize <= sh_size; off += sh_entsize) {
            uint32_t st_name = 0;
            std::memcpy(&st_name, elf + sh_offset + off, 4);
            if (st_name >= str_sz) continue;
            const char * s = (const char *)(elf + str_off + st_name);
            size_t len = std::strlen(s);
            if (len > 3 && std::strcmp(s + len - 3, ".kd") == 0) {
                std::string kname(s, len - 3);
                bool dup = false;
                for (const auto & ex : out) if (ex == kname) { dup = true; break; }
                if (!dup) out.push_back(std::move(kname));
            }
        }
        if (!out.empty()) break;
    }
    return out;
}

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
    std::printf("[INFO] Device #%d: %s | CC=%d.%d | CU=%d | Integrated=%d | WaveSize=%u | RuntimeVer=%d\n",
                backend.device_id(), backend.device_name().c_str(),
                backend.compute_major(), backend.compute_minor(),
                backend.cu_count(), backend.is_integrated() ? 1 : 0,
                backend.wave_size(), backend.runtime_version());

    MemInfo mi{};
    CHECK(backend.mem_info(mi), "mem_info failed");
    std::printf("[INFO] HIP Mem: free=%.2f GiB / total=%.2f GiB | GTT tracked: used=%.1f MiB / host=%.2f GiB\n",
                (double) mi.vram_free / 1073741824.0,
                (double) mi.vram_total / 1073741824.0,
                (double)(mi.gtt_total - mi.gtt_free) / 1048576.0,
                (double) mi.gtt_total / 1073741824.0);

    // 1. Load embedded gfx90c HSACO & verify 100% of kernel symbols resolve
    CHECK(backend.load_module(kQumaGfx90cHsaco, kQumaGfx90cHsacoSize), "load_module failed");
    std::printf("[PASS] Loaded embedded gfx90c HSACO (%zu bytes, cov5_fallback=%d)\n",
                kQumaGfx90cHsacoSize, backend.abi_patched_cov5() ? 1 : 0);

    // 2. Verify ALL embedded .kd kernel symbols resolve (100% parity, zero stale names)
    auto all_syms = extract_hsaco_kernels(kQumaGfx90cHsaco, kQumaGfx90cHsacoSize);
    CHECK(!all_syms.empty(), "ELF .kd symbol extraction failed");
    int resolved = 0;
    for (const auto & s : all_syms) {
        if (backend.get_kernel(s.c_str()).id != 0) {
            ++resolved;
        } else {
            std::fprintf(stderr, "[FAIL] Missing HSACO kernel symbol: %s\n", s.c_str());
        }
    }
    CHECK(resolved == (int) all_syms.size(), "Not all embedded HSACO kernels resolved");
    std::printf("[PASS] Embedded HSACO kernel symbols resolved: %d/%zu\n", resolved, all_syms.size());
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

    // 4. Test GTT pinned allocation, async H2D/D2H, and mem_info() non-double-counting
    {
        MemInfo m_before{};
        CHECK(backend.mem_info(m_before), "mem_info before failed");
        const size_t gtt_used_before = m_before.gtt_total - m_before.gtt_free;
        DeviceBuffer vprobe = backend.alloc_vram(64 * 1024 * 1024);
        CHECK(vprobe.gpu_va != 0, "alloc_vram(64 MiB) failed");
        CHECK(backend.memset_async(vprobe.gpu_va, 0x22, vprobe.size) && backend.sync(), "vprobe memset failed");
        MemInfo m_after_vram{};
        CHECK(backend.mem_info(m_after_vram), "mem_info after vram failed");
        CHECK((m_after_vram.gtt_total - m_after_vram.gtt_free) == gtt_used_before,
              "alloc_vram must NOT inflate gtt_used (double-counting regression)");
        backend.free_buf(vprobe);
    }

    DeviceBuffer gtt = backend.alloc_gtt(4 * 1024 * 1024, true);
    CHECK(gtt.gpu_va != 0 && gtt.host_ptr != nullptr, "alloc_gtt failed");
    {
        MemInfo m_gtt{};
        CHECK(backend.mem_info(m_gtt), "mem_info during gtt failed");
        CHECK((m_gtt.gtt_total - m_gtt.gtt_free) == 4 * 1024 * 1024, "gtt_used tracking mismatch");
    }
    std::memset(gtt.host_ptr, 0x5A, 4096);
    CHECK(backend.copy_d2d(d_res.gpu_va, gtt.gpu_va, 4096) && backend.sync(), "copy_d2d GTT->VRAM failed");
    uint8_t check_b[4]{};
    CHECK(backend.copy_d2h_async(check_b, d_res.gpu_va, 4) && backend.sync(), "copy_d2h_async check failed");
    CHECK(check_b[0] == 0x5A && check_b[3] == 0x5A, "GTT->VRAM copy content mismatch");
    backend.free_buf(gtt);
    {
        MemInfo m_after{};
        CHECK(backend.mem_info(m_after), "mem_info after gtt free failed");
        CHECK((m_after.gtt_total - m_after.gtt_free) == 0, "gtt_used leak after free_buf");
    }
    std::printf("[PASS] GTT pinned alloc, async copy, mem_info non-double-count & GTT->VRAM copy_d2d verified\n");

    // 5. Test 100-node graph capture & replay latency
    GraphHandle gh = backend.graph_begin();
    CHECK(gh.valid(), "graph_begin failed");
    constexpr int kNodes = 100;
    for (int i = 0; i < kNodes; ++i) {
        CHECK(backend.graph_dispatch(gh, kh_hc_init, 8, (uint32_t) N, 1, 64, 1, 1, &hc_args, sizeof(hc_args)),
              "graph_dispatch failed");
    }
    CHECK(backend.graph_end(gh), "graph_end failed");
    const bool native_graph = backend.graph_is_native(gh);
    // Clear d_res AFTER graph_end() so we strictly verify graph_submit_sync() itself executes GPU work!
    CHECK(backend.memset_async(d_res.gpu_va, 0, (size_t) N * 8192 * sizeof(float)) && backend.sync(),
          "memset before graph_submit_sync failed");
    // Warmup & verify graph actually wrote bit-exact output (catches empty/no-op captures!)
    CHECK(backend.graph_submit_sync(gh), "graph_submit_sync warmup failed");
    std::vector<float> h_graph_res((size_t) N * 8192, -1.0f);
    CHECK(backend.copy_d2h(h_graph_res.data(), d_res.gpu_va, h_graph_res.size() * sizeof(float)),
          "copy_d2h after graph failed");
    double graph_max_err = 0.0;
    for (int t = 0; t < N; ++t) {
        for (int s = 0; s < 4; ++s) {
            for (int d = 0; d < 2048; ++d) {
                const float got = h_graph_res[(size_t) t * 8192 + (size_t) s * 2048 + d];
                const float exp = h_embd[(size_t) t * 2048 + d];
                const double e  = std::fabs((double) got - (double) exp);
                if (e > graph_max_err) graph_max_err = e;
            }
        }
    }
    CHECK(graph_max_err == 0.0, "graph_submit_sync output mismatch (empty/corrupt graph!)");
    constexpr int kIters = 20;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
        CHECK(backend.graph_submit_sync(gh), "graph_submit_sync iter failed");
    }
    auto t1 = std::chrono::steady_clock::now();
    const double avg_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / kIters;
    const double us_per_node = (avg_ms * 1000.0) / kNodes;
    std::printf("[PASS] %d-node graph replay (native_hipGraph=%d, max_err=%.6e): %.3f ms/submit (%.2f us/dispatch, avg over %d iters)\n",
                kNodes, native_graph ? 1 : 0, graph_max_err, avg_ms, us_per_node, kIters);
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
