#pragma once
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-gfx90c — Zero-SDK Windows Dynamic amdhip64.dll Backend
// Dynamically loads WHQL AMD Adrenalin amdhip64_7.dll or amdhip64.dll (HIP 5.7+)
// with zero compile-time ROCm/HIP SDK dependency.
//
// Features:
//   - Executes the embedded 107-kernel gfx90c AMDHSA HSACO bundle directly.
//   - Automatic EI_ABIVERSION 4 -> 3 fallback on older HIP 5.7 drivers (e.g. Adrenalin 24.3.1)
//     when hipModuleLoadData returns hipErrorSharedObjectInitFailed (303).
//   - Dual-heap allocation: VRAM (hipMalloc) + GTT/pinned overflow (hipHostMalloc).
//   - Graph replay via hipGraphCreate/hipGraphLaunch with automatic sequential fallback.

#include "quma_backend.hpp"

#ifdef _WIN32

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace quma {

class HipWinBackend final : public QumaBackend {
public:
    HipWinBackend() { init(); }

    ~HipWinBackend() override { shutdown(); }

    HipWinBackend(const HipWinBackend &) = delete;
    HipWinBackend & operator=(const HipWinBackend &) = delete;

    bool is_ready() const { return ready_; }

    std::string device_name() const override {
        return dev_name_.empty() ? "AMD Radeon (HIP-Win)" : dev_name_;
    }

    uint32_t wave_size() const override { return warp_size_ ? warp_size_ : 64u; }

    bool mem_info(MemInfo & out) const override {
        out = {};
        if (!ready_ || !p_hipMemGetInfo_) return false;
        size_t free_b = 0, total_b = 0;
        if (p_hipMemGetInfo_(&free_b, &total_b) != 0) return false;
        out.vram_free  = free_b;
        out.vram_total = total_b;
        // Report only HipWinBackend-owned pinned GTT allocations instead of OS-wide
        // GlobalMemoryStatusEx deltas: on Windows WDDM APUs, hipMalloc spillover past
        // BIOS UMA reduces BOTH hipMemGetInfo.free and ullAvailPhys, which would cause
        // main.cpp's (vram_delta + gtt_delta) gate to double-count shared-RAM weights.
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        const size_t phys_total = GlobalMemoryStatusEx(&ms) ? (size_t) ms.ullTotalPhys : 0;
        const size_t gtt_used   = gtt_allocated_bytes_.load(std::memory_order_relaxed);
        out.gtt_total = (phys_total > gtt_used) ? phys_total : gtt_used;
        out.gtt_free  = out.gtt_total - gtt_used;
        return true;
    }

    DeviceBuffer alloc_vram(size_t bytes, bool /*host_visible*/ = false) override {
        DeviceBuffer buf{};
        if (!ready_ || bytes == 0 || !p_hipMalloc_) return buf;
        void * ptr = nullptr;
        int rc = p_hipMalloc_(&ptr, bytes);
        if (rc != 0 || !ptr) {
            std::fprintf(stderr, "[HipWin] hipMalloc(%zu B / %.1f MiB) failed: rc=%d (%s)\n",
                         bytes, (double) bytes / 1048576.0, rc, err_str(rc));
            return buf;
        }
        buf.gpu_va   = (uint64_t)(uintptr_t) ptr;
        buf.host_ptr = nullptr;
        buf.size     = (uint64_t) bytes;
        buf.handle   = kHandleDevice;
        buf.is_vram  = true;
        return buf;
    }

    DeviceBuffer alloc_gtt(size_t bytes, bool /*host_visible*/ = true) override {
        DeviceBuffer buf{};
        if (!ready_ || bytes == 0 || !p_hipHostMalloc_) return buf;
        void * hptr = nullptr;
        // hipHostMallocMapped = 0x02
        int rc = p_hipHostMalloc_(&hptr, bytes, 0x02u);
        if (rc != 0 || !hptr) {
            std::fprintf(stderr, "[HipWin] hipHostMalloc(%zu B / %.1f MiB) failed: rc=%d (%s)\n",
                         bytes, (double) bytes / 1048576.0, rc, err_str(rc));
            return buf;
        }
        void * dptr = hptr;
        if (p_hipHostGetDevicePointer_) {
            int grc = p_hipHostGetDevicePointer_(&dptr, hptr, 0);
            if (grc != 0 || !dptr) {
                std::fprintf(stderr, "[HipWin] hipHostGetDevicePointer failed: rc=%d (%s)\n",
                             grc, err_str(grc));
                if (p_hipHostFree_) p_hipHostFree_(hptr);
                return buf;
            }
        }
        buf.gpu_va   = (uint64_t)(uintptr_t) dptr;
        buf.host_ptr = hptr;
        buf.size     = (uint64_t) bytes;
        buf.handle   = kHandleHost;
        buf.is_vram  = false;
        gtt_allocated_bytes_.fetch_add(bytes, std::memory_order_relaxed);
        return buf;
    }

    void free_buf(DeviceBuffer & buf) override {
        if (!ready_ || buf.gpu_va == 0) {
            buf = {};
            return;
        }
        if (buf.handle == kHandleHost && buf.host_ptr && p_hipHostFree_) {
            p_hipHostFree_(buf.host_ptr);
            size_t cur = gtt_allocated_bytes_.load(std::memory_order_relaxed);
            while (cur > 0) {
                const size_t next = (cur > (size_t) buf.size) ? (cur - (size_t) buf.size) : 0;
                if (gtt_allocated_bytes_.compare_exchange_weak(cur, next, std::memory_order_relaxed)) break;
            }
        } else if (p_hipFree_) {
            p_hipFree_((void *)(uintptr_t) buf.gpu_va);
        }
        buf = {};
    }

    bool copy_h2d(uint64_t dst_va, const void * src, size_t bytes) override {
        if (bytes == 0) return true;
        if (!ready_ || !src || dst_va == 0) return false;
        if (stream_) {
            return copy_h2d_async(dst_va, src, bytes) && sync();
        }
        if (p_hipMemcpyHtoD_) {
            int rc = p_hipMemcpyHtoD_((void *)(uintptr_t) dst_va, src, bytes);
            if (rc == 0) return true;
        }
        if (!p_hipMemcpy_) return false;
        // hipMemcpyHostToDevice = 1
        return p_hipMemcpy_((void *)(uintptr_t) dst_va, src, bytes, 1) == 0;
    }

    bool copy_d2h(void * dst, uint64_t src_va, size_t bytes) override {
        if (bytes == 0) return true;
        if (!ready_ || !dst || src_va == 0) return false;
        if (stream_) {
            return copy_d2h_async(dst, src_va, bytes) && sync();
        }
        if (p_hipMemcpyDtoH_) {
            int rc = p_hipMemcpyDtoH_(dst, (const void *)(uintptr_t) src_va, bytes);
            if (rc == 0) return true;
        }
        if (!p_hipMemcpy_) return false;
        // hipMemcpyDeviceToHost = 2
        return p_hipMemcpy_(dst, (const void *)(uintptr_t) src_va, bytes, 2) == 0;
    }

    bool copy_h2d_async(uint64_t dst_va, const void * src, size_t bytes) override {
        if (bytes == 0) return true;
        if (!ready_ || !src || dst_va == 0) return false;
        if (p_hipMemcpyHtoDAsync_) {
            if (p_hipMemcpyHtoDAsync_((void *)(uintptr_t) dst_va, src, bytes, stream_) == 0) return true;
        }
        if (p_hipMemcpyAsync_) {
            if (p_hipMemcpyAsync_((void *)(uintptr_t) dst_va, src, bytes, 1, stream_) == 0) return true;
        }
        if (p_hipMemcpyHtoD_) {
            if (p_hipMemcpyHtoD_((void *)(uintptr_t) dst_va, src, bytes) == 0) return true;
        }
        if (!p_hipMemcpy_) return false;
        return p_hipMemcpy_((void *)(uintptr_t) dst_va, src, bytes, 1) == 0;
    }

    bool copy_d2h_async(void * dst, uint64_t src_va, size_t bytes) override {
        if (bytes == 0) return true;
        if (!ready_ || !dst || src_va == 0) return false;
        if (p_hipMemcpyDtoHAsync_) {
            if (p_hipMemcpyDtoHAsync_(dst, (const void *)(uintptr_t) src_va, bytes, stream_) == 0) return true;
        }
        if (p_hipMemcpyAsync_) {
            if (p_hipMemcpyAsync_(dst, (const void *)(uintptr_t) src_va, bytes, 2, stream_) == 0) return true;
        }
        if (p_hipMemcpyDtoH_) {
            if (p_hipMemcpyDtoH_(dst, (const void *)(uintptr_t) src_va, bytes) == 0) return true;
        }
        if (!p_hipMemcpy_) return false;
        return p_hipMemcpy_(dst, (const void *)(uintptr_t) src_va, bytes, 2) == 0;
    }

    bool copy_d2d(uint64_t dst_va, uint64_t src_va, size_t bytes) override {
        if (bytes == 0 || dst_va == src_va) return true;
        if (!ready_) return false;
        if (p_hipMemcpyDtoDAsync_) {
            if (p_hipMemcpyDtoDAsync_((void *)(uintptr_t) dst_va,
                                      (const void *)(uintptr_t) src_va, bytes, stream_) == 0) return true;
        }
        if (p_hipMemcpyDtoD_) {
            int rc = p_hipMemcpyDtoD_((void *)(uintptr_t) dst_va,
                                      (const void *)(uintptr_t) src_va, bytes);
            if (rc == 0) return true;
        }
        if (p_hipMemcpy_) {
            // hipMemcpyDeviceToDevice = 3
            return p_hipMemcpy_((void *)(uintptr_t) dst_va,
                                (const void *)(uintptr_t) src_va, bytes, 3) == 0;
        }
        return QumaBackend::copy_d2d(dst_va, src_va, bytes);
    }

    bool memset_async(uint64_t dst_va, uint8_t value, size_t bytes) override {
        if (bytes == 0) return true;
        if (!ready_ || dst_va == 0) return false;
        if (p_hipMemsetD8Async_) {
            return p_hipMemsetD8Async_((void *)(uintptr_t) dst_va, value, bytes, stream_) == 0;
        }
        if (p_hipMemset_) {
            return p_hipMemset_((void *)(uintptr_t) dst_va, (int) value, bytes) == 0;
        }
        return false;
    }

    bool load_module(const void * code_obj, size_t bytes) override {
        if (!ready_ || !code_obj || bytes < 64 || !p_hipModuleLoadData_) return false;
        void * mod = nullptr;
        int rc = p_hipModuleLoadData_(&mod, code_obj);
        if (rc == 303 /* hipErrorSharedObjectInitFailed */) {
            // Older Windows HIP runtimes (e.g. Adrenalin 24.3.1 / HIP 5.7) reject
            // AMDHSA ELF EI_ABIVERSION=4 (COv6). Retry on a mutable copy patched to 3 (COv5).
            const uint8_t * raw = (const uint8_t *) code_obj;
            if (raw[0] == 0x7f && raw[1] == 'E' && raw[2] == 'L' && raw[3] == 'F' &&
                raw[7] == 64 /* ELFOSABI_AMDGPU_HSA */ && raw[8] == 4) {
                std::vector<uint8_t> patched(raw, raw + bytes);
                patched[8] = 3;
                rc = p_hipModuleLoadData_(&mod, patched.data());
                if (rc == 0 && mod) {
                    abi_patched_cov5_ = true;
                    std::fprintf(stderr,
                                 "[HipWin] Loaded gfx90c HSACO using COv5 ABI fallback (EI_ABIVERSION 4->3) for HIP %d.\n",
                                 hip_runtime_ver_);
                }
            }
        }
        if (rc != 0 || !mod) {
            std::fprintf(stderr, "[HipWin] hipModuleLoadData failed: rc=%d (%s)\n", rc, err_str(rc));
            return false;
        }
        modules_.push_back(mod);
        return true;
    }

    KernelHandle get_kernel(const char * symbol_name) override {
        KernelHandle kh{};
        if (!ready_ || !symbol_name || !symbol_name[0] || !p_hipModuleGetFunction_) return kh;
        auto it = kernel_cache_.find(symbol_name);
        if (it != kernel_cache_.end()) return it->second;

        for (void * mod : modules_) {
            void * fn = nullptr;
            if (p_hipModuleGetFunction_(&fn, mod, symbol_name) == 0 && fn) {
                kh.id = (uint64_t)(uintptr_t) fn;
                kernel_cache_.emplace(symbol_name, kh);
                return kh;
            }
        }
        return kh;
    }

    bool dispatch(
        KernelHandle k,
        uint32_t gx, uint32_t gy, uint32_t gz,
        uint32_t bx, uint32_t by, uint32_t bz,
        const void * kernargs, size_t arg_bytes,
        uint32_t dynamic_lds = 0) override {
        if (!ready_ || k.id == 0 || !p_hipModuleLaunchKernel_) return false;
        return launch_raw((void *)(uintptr_t) k.id, gx, gy, gz, bx, by, bz,
                          kernargs, arg_bytes, dynamic_lds);
    }

    GraphHandle graph_begin() override {
        GraphHandle gh{};
        if (!ready_) return gh;
        auto g = std::make_unique<HipGraph>();
        const uint64_t id = next_graph_id_++;
        graphs_.emplace(id, std::move(g));
        gh.id = id;
        return gh;
    }

    bool graph_dispatch(
        GraphHandle gh, KernelHandle k,
        uint32_t gx, uint32_t gy, uint32_t gz,
        uint32_t bx, uint32_t by, uint32_t bz,
        const void * kernargs, size_t arg_bytes,
        uint32_t dynamic_lds = 0) override {
        if (!ready_ || k.id == 0) return false;
        auto it = graphs_.find(gh.id);
        if (it == graphs_.end() || it->second->finalized) return false;
        GraphNode node{};
        node.fn          = (void *)(uintptr_t) k.id;
        node.gx          = gx;
        node.gy          = gy;
        node.gz          = gz;
        node.bx          = bx;
        node.by          = by;
        node.bz          = bz;
        node.dynamic_lds = dynamic_lds;
        if (kernargs && arg_bytes > 0) {
            node.args.resize(arg_bytes);
            std::memcpy(node.args.data(), kernargs, arg_bytes);
        }
        it->second->nodes.push_back(std::move(node));
        return true;
    }

    bool graph_end(GraphHandle gh) override {
        if (!ready_) return false;
        auto it = graphs_.find(gh.id);
        if (it == graphs_.end() || it->second->finalized) return false;
        HipGraph & g = *it->second;
        g.finalized = true;

        // Native hipGraph stream capture requires HIP 6.0+ (hip_runtime_ver_ >= 60000000):
        // HIP 5.x runtimes (e.g. 5.2 / 5.7) reject hipFunction_t in hipGraphAddKernelNode
        // AND do not capture driver-API hipModuleLaunchKernel during stream capture (which
        // can execute kernels immediately and leave the stream in a bad state).
        // On HIP 6.0+, capture on a disposable temporary stream so stream_ is never affected,
        // and verify hipGraphGetNodes() == g.nodes.size() before instantiating.
        if (hip_runtime_ver_ >= 60000000 && p_hipStreamCreateWithFlags_ && p_hipStreamDestroy_ &&
            p_hipStreamBeginCapture_ && p_hipStreamEndCapture_ &&
            p_hipGraphGetNodes_ && p_hipGraphInstantiate_ && p_hipGraphLaunch_ &&
            p_hipGraphDestroy_ && p_hipGraphExecDestroy_ && !g.nodes.empty()) {
            void * cap_stream = nullptr;
            if (p_hipStreamCreateWithFlags_(&cap_stream, 1u /* hipStreamNonBlocking */) == 0 && cap_stream) {
                void * graph = nullptr;
                int rc = p_hipStreamBeginCapture_(cap_stream, 2 /* hipStreamCaptureModeRelaxed */);
                const char * stage = "hipStreamBeginCapture";
                size_t captured_nodes = 0;
                if (rc == 0) {
                    bool ok = true;
                    for (GraphNode & n : g.nodes) {
                        if (!launch_raw_on(cap_stream, n.fn, n.gx, n.gy, n.gz, n.bx, n.by, n.bz,
                                           n.args.empty() ? nullptr : n.args.data(),
                                           n.args.size(), n.dynamic_lds)) {
                            ok = false;
                            rc = -1;
                            stage = "hipModuleLaunchKernel(capture)";
                            break;
                        }
                    }
                    int end_rc = p_hipStreamEndCapture_(cap_stream, &graph);
                    if (ok && end_rc == 0 && graph) {
                        int gn_rc = p_hipGraphGetNodes_(graph, nullptr, &captured_nodes);
                        if (gn_rc == 0 && captured_nodes == g.nodes.size()) {
                            void * exec = nullptr;
                            rc = p_hipGraphInstantiate_(&exec, graph, nullptr, nullptr, 0);
                            stage = "hipGraphInstantiate";
                            if (rc == 0 && exec) {
                                g.graph = graph;
                                g.exec  = exec;
                                p_hipStreamDestroy_(cap_stream);
                                return true;
                            }
                        } else {
                            rc = gn_rc;
                            stage = "hipGraphGetNodes(partial_or_empty_capture)";
                        }
                    } else if (ok) {
                        rc = end_rc;
                        stage = "hipStreamEndCapture";
                    }
                    if (graph) p_hipGraphDestroy_(graph);
                }
                p_hipStreamDestroy_(cap_stream);
                if (!logged_graph_fallback_) {
                    logged_graph_fallback_ = true;
                    std::fprintf(stderr,
                                 "[HipWin] INFO: %s (rc=%d, captured=%zu/%zu) on HIP %d; using single-sync stream replay.\n",
                                 stage, rc, captured_nodes, g.nodes.size(), hip_runtime_ver_);
                }
            }
        } else if (!g.nodes.empty() && !logged_graph_fallback_) {
            logged_graph_fallback_ = true;
            std::fprintf(stderr,
                         "[HipWin] INFO: HIP %d uses single-sync stream replay (native driver-API hipGraph capture requires HIP >= 6.0).\n",
                         hip_runtime_ver_);
        }
        return true; // Single-sync stream replay ready
    }

    bool graph_submit_sync(GraphHandle gh) override {
        if (!ready_) return false;
        auto it = graphs_.find(gh.id);
        if (it == graphs_.end() || !it->second->finalized) return false;
        HipGraph & g = *it->second;
        if (g.exec && p_hipGraphLaunch_) {
            int rc = p_hipGraphLaunch_(g.exec, stream_);
            if (rc == 0) return sync();
            std::fprintf(stderr, "[HipWin] hipGraphLaunch failed: rc=%d (%s); falling back.\n",
                         rc, err_str(rc));
        }
        for (GraphNode & n : g.nodes) {
            if (!launch_raw(n.fn, n.gx, n.gy, n.gz, n.bx, n.by, n.bz,
                            n.args.empty() ? nullptr : n.args.data(),
                            n.args.size(), n.dynamic_lds)) {
                return false;
            }
        }
        return sync();
    }

    void graph_destroy(GraphHandle gh) override {
        auto it = graphs_.find(gh.id);
        if (it == graphs_.end()) return;
        HipGraph & g = *it->second;
        if (g.exec && p_hipGraphExecDestroy_) p_hipGraphExecDestroy_(g.exec);
        if (g.graph && p_hipGraphDestroy_) p_hipGraphDestroy_(g.graph);
        graphs_.erase(it);
    }

    bool sync() override {
        if (!ready_) return false;
        if (p_hipStreamSynchronize_ && stream_) {
            return p_hipStreamSynchronize_(stream_) == 0;
        }
        if (p_hipDeviceSynchronize_) {
            return p_hipDeviceSynchronize_() == 0;
        }
        return false;
    }

    bool graph_is_native(GraphHandle gh) const {
        auto it = graphs_.find(gh.id);
        return it != graphs_.end() && it->second->exec != nullptr;
    }

    bool abi_patched_cov5() const { return abi_patched_cov5_; }
    int  runtime_version() const { return hip_runtime_ver_; }
    int  device_id() const { return dev_id_; }
    int  compute_major() const { return cc_major_; }
    int  compute_minor() const { return cc_minor_; }
    int  cu_count() const { return cu_count_; }
    bool is_integrated() const { return is_integrated_; }

private:
    static constexpr uint64_t kHandleDevice = 1ULL;
    static constexpr uint64_t kHandleHost   = 2ULL;

    struct GraphNode {
        void *               fn = nullptr;
        uint32_t             gx = 1, gy = 1, gz = 1;
        uint32_t             bx = 64, by = 1, bz = 1;
        uint32_t             dynamic_lds = 0;
        std::vector<uint8_t> args;
    };

    struct HipGraph {
        bool                   finalized = false;
        void *                 graph     = nullptr;
        void *                 exec      = nullptr;
        std::vector<GraphNode> nodes;
    };

    // Dynamically resolved HIP function pointers
    using fn_hipInit_t                 = int (*)(unsigned int);
    using fn_hipGetDeviceCount_t       = int (*)(int *);
    using fn_hipSetDevice_t            = int (*)(int);
    using fn_hipRuntimeGetVersion_t    = int (*)(int *);
    using fn_hipDeviceGetName_t        = int (*)(char *, int, int);
    using fn_hipDeviceGetAttribute_t   = int (*)(int *, int, int);
    using fn_hipMemGetInfo_t           = int (*)(size_t *, size_t *);
    using fn_hipGetErrorString_t       = const char * (*)(int);
    using fn_hipMalloc_t               = int (*)(void **, size_t);
    using fn_hipFree_t                 = int (*)(void *);
    using fn_hipHostMalloc_t           = int (*)(void **, size_t, unsigned int);
    using fn_hipHostFree_t             = int (*)(void *);
    using fn_hipHostGetDevicePointer_t = int (*)(void **, void *, unsigned int);
    using fn_hipMemcpy_t               = int (*)(void *, const void *, size_t, int);
    using fn_hipMemcpyAsync_t          = int (*)(void *, const void *, size_t, int, void *);
    using fn_hipMemcpyHtoD_t           = int (*)(void *, const void *, size_t);
    using fn_hipMemcpyDtoH_t           = int (*)(void *, const void *, size_t);
    using fn_hipMemcpyDtoD_t           = int (*)(void *, const void *, size_t);
    using fn_hipMemcpyHtoDAsync_t      = int (*)(void *, const void *, size_t, void *);
    using fn_hipMemcpyDtoHAsync_t      = int (*)(void *, const void *, size_t, void *);
    using fn_hipMemcpyDtoDAsync_t      = int (*)(void *, const void *, size_t, void *);
    using fn_hipMemset_t               = int (*)(void *, int, size_t);
    using fn_hipMemsetD8Async_t        = int (*)(void *, unsigned char, size_t, void *);
    using fn_hipDeviceSynchronize_t    = int (*)();
    using fn_hipStreamCreateWithFlags_t= int (*)(void **, unsigned int);
    using fn_hipStreamDestroy_t        = int (*)(void *);
    using fn_hipStreamSynchronize_t    = int (*)(void *);
    using fn_hipModuleLoadData_t       = int (*)(void **, const void *);
    using fn_hipModuleUnload_t         = int (*)(void *);
    using fn_hipModuleGetFunction_t    = int (*)(void **, void *, const char *);
    using fn_hipModuleLaunchKernel_t   = int (*)(void *, unsigned int, unsigned int, unsigned int,
                                                 unsigned int, unsigned int, unsigned int,
                                                 unsigned int, void *, void **, void **);
    using fn_hipStreamBeginCapture_t   = int (*)(void *, int);
    using fn_hipStreamEndCapture_t     = int (*)(void *, void **);
    using fn_hipGraphGetNodes_t        = int (*)(void *, void **, size_t *);
    using fn_hipGraphInstantiate_t     = int (*)(void **, void *, void **, char *, size_t);
    using fn_hipGraphLaunch_t          = int (*)(void *, void *);
    using fn_hipGraphDestroy_t         = int (*)(void *);
    using fn_hipGraphExecDestroy_t     = int (*)(void *);

    HMODULE dll_                  = nullptr;
    bool    ready_                = false;
    bool    abi_patched_cov5_     = false;
    bool    logged_graph_fallback_= false;
    int     hip_runtime_ver_  = 0;
    int     dev_id_           = 0;
    int     cc_major_         = 0;
    int     cc_minor_         = 0;
    int     cu_count_         = 0;
    bool    is_integrated_    = false;
    uint32_t warp_size_       = 64;
    void *  stream_           = nullptr;
    std::string dev_name_;
    std::atomic<size_t> gtt_allocated_bytes_{0};

    std::vector<void *>                            modules_;
    std::unordered_map<std::string, KernelHandle>  kernel_cache_;
    std::unordered_map<uint64_t, std::unique_ptr<HipGraph>> graphs_;
    uint64_t next_graph_id_ = 1;

    fn_hipInit_t                 p_hipInit_                 = nullptr;
    fn_hipGetDeviceCount_t       p_hipGetDeviceCount_       = nullptr;
    fn_hipSetDevice_t            p_hipSetDevice_            = nullptr;
    fn_hipRuntimeGetVersion_t    p_hipRuntimeGetVersion_    = nullptr;
    fn_hipDeviceGetName_t        p_hipDeviceGetName_        = nullptr;
    fn_hipDeviceGetAttribute_t   p_hipDeviceGetAttribute_   = nullptr;
    fn_hipMemGetInfo_t           p_hipMemGetInfo_           = nullptr;
    fn_hipGetErrorString_t       p_hipGetErrorString_       = nullptr;
    fn_hipMalloc_t               p_hipMalloc_               = nullptr;
    fn_hipFree_t                 p_hipFree_                 = nullptr;
    fn_hipHostMalloc_t           p_hipHostMalloc_           = nullptr;
    fn_hipHostFree_t             p_hipHostFree_             = nullptr;
    fn_hipHostGetDevicePointer_t p_hipHostGetDevicePointer_ = nullptr;
    fn_hipMemcpy_t               p_hipMemcpy_               = nullptr;
    fn_hipMemcpyAsync_t          p_hipMemcpyAsync_          = nullptr;
    fn_hipMemcpyHtoD_t           p_hipMemcpyHtoD_           = nullptr;
    fn_hipMemcpyDtoH_t           p_hipMemcpyDtoH_           = nullptr;
    fn_hipMemcpyDtoD_t           p_hipMemcpyDtoD_           = nullptr;
    fn_hipMemcpyHtoDAsync_t      p_hipMemcpyHtoDAsync_      = nullptr;
    fn_hipMemcpyDtoHAsync_t      p_hipMemcpyDtoHAsync_      = nullptr;
    fn_hipMemcpyDtoDAsync_t      p_hipMemcpyDtoDAsync_      = nullptr;
    fn_hipMemset_t               p_hipMemset_               = nullptr;
    fn_hipMemsetD8Async_t        p_hipMemsetD8Async_        = nullptr;
    fn_hipDeviceSynchronize_t    p_hipDeviceSynchronize_    = nullptr;
    fn_hipStreamCreateWithFlags_t p_hipStreamCreateWithFlags_ = nullptr;
    fn_hipStreamDestroy_t        p_hipStreamDestroy_        = nullptr;
    fn_hipStreamSynchronize_t    p_hipStreamSynchronize_    = nullptr;
    fn_hipModuleLoadData_t       p_hipModuleLoadData_       = nullptr;
    fn_hipModuleUnload_t         p_hipModuleUnload_         = nullptr;
    fn_hipModuleGetFunction_t    p_hipModuleGetFunction_    = nullptr;
    fn_hipModuleLaunchKernel_t   p_hipModuleLaunchKernel_   = nullptr;
    fn_hipStreamBeginCapture_t   p_hipStreamBeginCapture_   = nullptr;
    fn_hipStreamEndCapture_t     p_hipStreamEndCapture_     = nullptr;
    fn_hipGraphGetNodes_t        p_hipGraphGetNodes_        = nullptr;
    fn_hipGraphInstantiate_t     p_hipGraphInstantiate_     = nullptr;
    fn_hipGraphLaunch_t          p_hipGraphLaunch_          = nullptr;
    fn_hipGraphDestroy_t         p_hipGraphDestroy_         = nullptr;
    fn_hipGraphExecDestroy_t     p_hipGraphExecDestroy_     = nullptr;

    template <typename T>
    T sym(const char * name) const {
        return reinterpret_cast<T>(GetProcAddress(dll_, name));
    }

    const char * err_str(int rc) const {
        if (p_hipGetErrorString_) {
            const char * s = p_hipGetErrorString_(rc);
            if (s) return s;
        }
        return "unknown";
    }

    bool launch_raw_on(void * s, void * fn,
                       uint32_t gx, uint32_t gy, uint32_t gz,
                       uint32_t bx, uint32_t by, uint32_t bz,
                       const void * kernargs, size_t arg_bytes,
                       uint32_t dynamic_lds) const {
        size_t sz = arg_bytes;
        void * extra[5] = {
            (void *)(uintptr_t) 1, // HIP_LAUNCH_PARAM_BUFFER_POINTER
            const_cast<void *>(kernargs),
            (void *)(uintptr_t) 2, // HIP_LAUNCH_PARAM_BUFFER_SIZE
            &sz,
            (void *)(uintptr_t) 3  // HIP_LAUNCH_PARAM_END
        };
        const int rc = p_hipModuleLaunchKernel_(fn, gx, gy, gz, bx, by, bz,
                                                dynamic_lds, s, nullptr, extra);
        if (rc != 0) {
            std::fprintf(stderr, "[HipWin] hipModuleLaunchKernel failed: rc=%d (%s)\n", rc, err_str(rc));
            return false;
        }
        return true;
    }

    bool launch_raw(void * fn,
                    uint32_t gx, uint32_t gy, uint32_t gz,
                    uint32_t bx, uint32_t by, uint32_t bz,
                    const void * kernargs, size_t arg_bytes,
                    uint32_t dynamic_lds) const {
        return launch_raw_on(stream_, fn, gx, gy, gz, bx, by, bz, kernargs, arg_bytes, dynamic_lds);
    }

    void init() {
        const char * candidates[] = { "amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll" };
        for (const char * name : candidates) {
            dll_ = LoadLibraryA(name);
            if (dll_) break;
        }
        if (!dll_) {
            std::fprintf(stderr, "[HipWin] Failed to load amdhip64*.dll from system search path.\n");
            return;
        }

        p_hipInit_                 = sym<fn_hipInit_t>("hipInit");
        p_hipGetDeviceCount_       = sym<fn_hipGetDeviceCount_t>("hipGetDeviceCount");
        p_hipSetDevice_            = sym<fn_hipSetDevice_t>("hipSetDevice");
        p_hipRuntimeGetVersion_    = sym<fn_hipRuntimeGetVersion_t>("hipRuntimeGetVersion");
        p_hipDeviceGetName_        = sym<fn_hipDeviceGetName_t>("hipDeviceGetName");
        p_hipDeviceGetAttribute_   = sym<fn_hipDeviceGetAttribute_t>("hipDeviceGetAttribute");
        p_hipMemGetInfo_           = sym<fn_hipMemGetInfo_t>("hipMemGetInfo");
        p_hipGetErrorString_       = sym<fn_hipGetErrorString_t>("hipGetErrorString");
        p_hipMalloc_               = sym<fn_hipMalloc_t>("hipMalloc");
        p_hipFree_                 = sym<fn_hipFree_t>("hipFree");
        p_hipHostMalloc_           = sym<fn_hipHostMalloc_t>("hipHostMalloc");
        p_hipHostFree_             = sym<fn_hipHostFree_t>("hipHostFree");
        p_hipHostGetDevicePointer_ = sym<fn_hipHostGetDevicePointer_t>("hipHostGetDevicePointer");
        p_hipMemcpy_               = sym<fn_hipMemcpy_t>("hipMemcpy");
        p_hipMemcpyAsync_          = sym<fn_hipMemcpyAsync_t>("hipMemcpyAsync");
        p_hipMemcpyHtoD_           = sym<fn_hipMemcpyHtoD_t>("hipMemcpyHtoD");
        p_hipMemcpyDtoH_           = sym<fn_hipMemcpyDtoH_t>("hipMemcpyDtoH");
        p_hipMemcpyDtoD_           = sym<fn_hipMemcpyDtoD_t>("hipMemcpyDtoD");
        p_hipMemcpyHtoDAsync_      = sym<fn_hipMemcpyHtoDAsync_t>("hipMemcpyHtoDAsync");
        p_hipMemcpyDtoHAsync_      = sym<fn_hipMemcpyDtoHAsync_t>("hipMemcpyDtoHAsync");
        p_hipMemcpyDtoDAsync_      = sym<fn_hipMemcpyDtoDAsync_t>("hipMemcpyDtoDAsync");
        p_hipMemset_               = sym<fn_hipMemset_t>("hipMemset");
        p_hipMemsetD8Async_        = sym<fn_hipMemsetD8Async_t>("hipMemsetD8Async");
        p_hipDeviceSynchronize_    = sym<fn_hipDeviceSynchronize_t>("hipDeviceSynchronize");
        p_hipStreamCreateWithFlags_= sym<fn_hipStreamCreateWithFlags_t>("hipStreamCreateWithFlags");
        p_hipStreamDestroy_        = sym<fn_hipStreamDestroy_t>("hipStreamDestroy");
        p_hipStreamSynchronize_    = sym<fn_hipStreamSynchronize_t>("hipStreamSynchronize");
        p_hipModuleLoadData_       = sym<fn_hipModuleLoadData_t>("hipModuleLoadData");
        p_hipModuleUnload_         = sym<fn_hipModuleUnload_t>("hipModuleUnload");
        p_hipModuleGetFunction_    = sym<fn_hipModuleGetFunction_t>("hipModuleGetFunction");
        p_hipModuleLaunchKernel_   = sym<fn_hipModuleLaunchKernel_t>("hipModuleLaunchKernel");
        p_hipStreamBeginCapture_   = sym<fn_hipStreamBeginCapture_t>("hipStreamBeginCapture");
        p_hipStreamEndCapture_     = sym<fn_hipStreamEndCapture_t>("hipStreamEndCapture");
        p_hipGraphGetNodes_        = sym<fn_hipGraphGetNodes_t>("hipGraphGetNodes");
        p_hipGraphInstantiate_     = sym<fn_hipGraphInstantiate_t>("hipGraphInstantiate");
        p_hipGraphLaunch_          = sym<fn_hipGraphLaunch_t>("hipGraphLaunch");
        p_hipGraphDestroy_         = sym<fn_hipGraphDestroy_t>("hipGraphDestroy");
        p_hipGraphExecDestroy_     = sym<fn_hipGraphExecDestroy_t>("hipGraphExecDestroy");

        if (!p_hipInit_ || !p_hipGetDeviceCount_ || !p_hipSetDevice_ ||
            !p_hipMalloc_ || !p_hipFree_ || !p_hipModuleLoadData_ ||
            !p_hipModuleGetFunction_ || !p_hipModuleLaunchKernel_ ||
            !p_hipDeviceSynchronize_) {
            std::fprintf(stderr, "[HipWin] Required HIP symbols missing from loaded DLL.\n");
            return;
        }
        if (p_hipInit_(0) != 0) return;
        int count = 0;
        if (p_hipGetDeviceCount_(&count) != 0 || count <= 0) {
            std::fprintf(stderr, "[HipWin] No HIP-capable AMD GPU detected.\n");
            return;
        }
        // Select best gfx90c APU device using ABI-stable hipDeviceGetAttribute queries
        // (avoids hipDeviceProp_t struct layout drift across HIP 5.2 / 5.7 / 6.x / 7.x).
        constexpr int kAttrIntegrated = 16; // hipDeviceAttributeIntegrated
        constexpr int kAttrMajor      = 23; // hipDeviceAttributeComputeCapabilityMajor
        constexpr int kAttrMinor      = 61; // hipDeviceAttributeComputeCapabilityMinor
        constexpr int kAttrCuCount    = 63; // hipDeviceAttributeMultiprocessorCount
        constexpr int kAttrWarpSize   = 87; // hipDeviceAttributeWarpSize

        int chosen = 0;
        const char * env_dev = std::getenv("QUMA_HIP_DEVICE");
        if (env_dev && env_dev[0]) {
            int req_id = std::atoi(env_dev);
            if (req_id >= 0 && req_id < count) chosen = req_id;
        } else if (count > 1 && p_hipDeviceGetAttribute_) {
            int best_score = -1;
            for (int d = 0; d < count; ++d) {
                int integ = 0, maj = 0, min = 0, ws = 64;
                p_hipDeviceGetAttribute_(&integ, kAttrIntegrated, d);
                p_hipDeviceGetAttribute_(&maj, kAttrMajor, d);
                p_hipDeviceGetAttribute_(&min, kAttrMinor, d);
                p_hipDeviceGetAttribute_(&ws, kAttrWarpSize, d);
                int score = 0;
                if (maj == 9 && min == 0) score += 100; // GCN5 / gfx90c
                if (integ != 0)           score += 50;  // APU / iGPU
                if (ws == 64)             score += 10;  // Wave64
                if (score > best_score) {
                    best_score = score;
                    chosen = d;
                }
            }
        }
        dev_id_ = chosen;
        if (p_hipSetDevice_(dev_id_) != 0) return;
        if (p_hipRuntimeGetVersion_) p_hipRuntimeGetVersion_(&hip_runtime_ver_);

        if (p_hipDeviceGetAttribute_) {
            int integ = 0, maj = 0, min = 0, cus = 0, ws = 64;
            if (p_hipDeviceGetAttribute_(&integ, kAttrIntegrated, dev_id_) == 0) is_integrated_ = (integ != 0);
            if (p_hipDeviceGetAttribute_(&maj, kAttrMajor, dev_id_) == 0)        cc_major_ = maj;
            if (p_hipDeviceGetAttribute_(&min, kAttrMinor, dev_id_) == 0)        cc_minor_ = min;
            if (p_hipDeviceGetAttribute_(&cus, kAttrCuCount, dev_id_) == 0)      cu_count_ = cus;
            if (p_hipDeviceGetAttribute_(&ws, kAttrWarpSize, dev_id_) == 0 && ws > 0) warp_size_ = (uint32_t) ws;
        }
        if (p_hipStreamCreateWithFlags_) {
            void * s = nullptr;
            // hipStreamDefault = 0 (strictly ordered with legacy default-stream ops)
            if (p_hipStreamCreateWithFlags_(&s, 0u) == 0 && s) stream_ = s;
        }

        char name[256]{};
        if (p_hipDeviceGetName_ && p_hipDeviceGetName_(name, (int) sizeof(name), dev_id_) == 0) {
            dev_name_ = std::string(name) + " (HIP-Win " + std::to_string(hip_runtime_ver_) + ")";
        }
        ready_ = true;
    }

    void shutdown() {
        for (auto & kv : graphs_) {
            if (kv.second->exec && p_hipGraphExecDestroy_) p_hipGraphExecDestroy_(kv.second->exec);
            if (kv.second->graph && p_hipGraphDestroy_) p_hipGraphDestroy_(kv.second->graph);
        }
        graphs_.clear();
        if (stream_ && p_hipStreamDestroy_) {
            p_hipStreamDestroy_(stream_);
            stream_ = nullptr;
        }
        if (p_hipModuleUnload_) {
            for (void * mod : modules_) p_hipModuleUnload_(mod);
        }
        modules_.clear();
        kernel_cache_.clear();
        gtt_allocated_bytes_.store(0, std::memory_order_relaxed);
        if (dll_) {
            FreeLibrary(dll_);
            dll_ = nullptr;
        }
        ready_ = false;
    }
};

} // namespace quma

#endif // _WIN32
