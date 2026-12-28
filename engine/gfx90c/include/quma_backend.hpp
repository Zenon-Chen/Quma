#pragma once
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-5800H — Thin Backend-Agnostic Compute Launcher Interface
// Implemented by:
//   - Primary Track A:  KfdBackend (zero-dep Linux /dev/kfd + AQL packet ring + .hsaco)
//   - Fallback Track A2: VkBackend (Vulkan 1.4 Compute + BDA + pre-recorded VkCommandBuffer)
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace quma {

struct DeviceBuffer {
    uint64_t gpu_va   = 0;     // Flat 64-bit GPU virtual address (KFD VA or Vulkan BDA)
    void *   host_ptr = nullptr; // Non-null if host-mapped (ReBAR VRAM or GTT)
    uint64_t size     = 0;
    uint64_t handle   = 0;     // Backend-private handle (KFD gem/mem handle or VkBuffer/VkDeviceMemory idx)
    bool     is_vram  = true;  // true = fast UMA VRAM heap, false = GTT host-visible heap
};

struct KernelHandle {
    uint64_t id           = 0; // KFD kernel_object VA (.kd) or VkPipeline index
    uint32_t kernarg_size = 0; // Expected kernarg struct bytes
    uint32_t lds_bytes    = 0; // Static LDS bytes (must be 512B-aligned on GCN5)
    uint32_t sgprs        = 0;
    uint32_t vgprs        = 0;
    uint32_t waves_simd   = 0; // Achieved occupancy out of 10 on gfx90c
};

struct GraphHandle {
    uint64_t id = 0;           // Pre-baked AQL ring slice (KFD) or VkCommandBuffer (VK)
    bool valid() const { return id != 0; }
};

struct MemInfo {
    size_t vram_free  = 0;
    size_t vram_total = 0;
    size_t gtt_free   = 0;
    size_t gtt_total  = 0;
};

class QumaBackend {
public:
    virtual ~QumaBackend() = default;

    // Device identity & memory telemetry
    virtual std::string device_name() const = 0;
    virtual uint32_t    wave_size()   const { return 64; } // gfx90c GCN5 Wave64
    virtual bool        mem_info(MemInfo & out) const = 0;

    // Dual-heap device memory management (VRAM <= 15.0 GiB fast UMA; GTT overflow <= 7.77 GiB)
    virtual DeviceBuffer alloc_vram(size_t bytes, bool host_visible = false) = 0;
    virtual DeviceBuffer alloc_gtt(size_t bytes, bool host_visible = true) = 0;
    virtual void         free_buf(DeviceBuffer & buf) = 0;

    // Synchronous & asynchronous host <-> device transfers and zeroing
    virtual bool copy_h2d(uint64_t dst_va, const void * src, size_t bytes) = 0;
    virtual bool copy_d2h(void * dst, uint64_t src_va, size_t bytes) = 0;
    virtual bool copy_h2d_async(uint64_t dst_va, const void * src, size_t bytes) {
        return copy_h2d(dst_va, src, bytes);
    }
    virtual bool copy_d2h_async(void * dst, uint64_t src_va, size_t bytes) {
        return copy_d2h(dst, src_va, bytes);
    }
    virtual bool copy_d2d(uint64_t dst_va, uint64_t src_va, size_t bytes) {
        if (bytes == 0 || dst_va == src_va) return true;
        std::vector<uint8_t> tmp(bytes);
        return copy_d2h(tmp.data(), src_va, bytes) && copy_h2d(dst_va, tmp.data(), bytes);
    }
    virtual bool memset_async(uint64_t dst_va, uint8_t value, size_t bytes) = 0;

    // Code object (.hsaco ELF for KFD; SPIR-V bundle for VK) & kernel lookup
    virtual bool         load_module(const void * code_obj, size_t bytes) = 0;
    virtual KernelHandle get_kernel(const char * symbol_name) = 0;

    // Immediate kernel dispatch (prefill, one-shot commits, microbenchmarks)
    virtual bool dispatch(
        KernelHandle k,
        uint32_t gx, uint32_t gy, uint32_t gz, // Grid workgroups (NOT threads — backend multiplies by block if needed!)
        uint32_t bx, uint32_t by, uint32_t bz, // Workgroup threads (bx must be multiple of 64 for Wave64!)
        const void * kernargs, size_t arg_bytes,
        uint32_t dynamic_lds = 0) = 0;

    // Pre-baked static graph capture & single-doorbell / single-submit execution (N = 1..8 decode/verify!)
    //   KFD: copies kernargs into GPU kernarg arena, appends barrier-chained AQL packets, rings doorbell ONCE.
    //   VK:  records VkCommandBuffer with pipeline barriers, submits via vkQueueSubmit + fence.
    virtual GraphHandle graph_begin() = 0;
    virtual bool        graph_dispatch(
        GraphHandle g, KernelHandle k,
        uint32_t gx, uint32_t gy, uint32_t gz,
        uint32_t bx, uint32_t by, uint32_t bz,
        const void * kernargs, size_t arg_bytes,
        uint32_t dynamic_lds = 0) = 0;
    virtual bool        graph_end(GraphHandle g) = 0;
    virtual bool        graph_submit_sync(GraphHandle g) = 0;
    virtual void        graph_destroy(GraphHandle g) = 0;

    // Wait for all pending asynchronous operations / dispatches on the default compute queue
    virtual bool sync() = 0;
};

} // namespace quma
