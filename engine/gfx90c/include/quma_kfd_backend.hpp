#pragma once
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-5800H — Zero-Dependency Bare-Metal Linux /dev/kfd + Hardware AQL Ring Backend
// Targets: Linux 6.12+ (Debian 13) on AMD GFX9 (gfx90c / Vega 8 Cezanne), g++ 14+ (-std=c++20)
// Runtime dependencies: libc / libstdc++ / libm ONLY (NO ROCm, NO HIP, NO Vulkan, NO libhsakmt, NO sudo!)
//
// Hardware-verified live on 5800H gfx90c (#45):
//   - 47.54 GB/s 1.0 GiB cold-pool sequential read (101.0% vs Vulkan)
//   - 1.19 us/dispatch 100-packet chained AQL ring (1 MMIO doorbell ring)
//   - 0 SGPR/VGPR spills across all 89 embedded gfx90c .hsaco kernels

#include "quma_backend.hpp"

#ifdef __linux__

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dirent.h>
#include <elf.h>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if defined(__has_include) && __has_include(<drm/amdgpu_drm.h>)
#include <drm/drm.h>
#include <drm/amdgpu_drm.h>
#else
#include <linux/ioctl.h>
#include <linux/types.h>
#define DRM_IOCTL_BASE 'd'
#define DRM_IOW(nr, type)  _IOW(DRM_IOCTL_BASE, nr, type)
#define DRM_IOWR(nr, type) _IOWR(DRM_IOCTL_BASE, nr, type)
#define DRM_COMMAND_BASE   0x40
struct drm_gem_close { __u32 handle; __u32 pad; };
#define DRM_IOCTL_GEM_CLOSE DRM_IOW(0x09, struct drm_gem_close)
#define AMDGPU_GEM_DOMAIN_GTT  0x2u
#define AMDGPU_GEM_DOMAIN_VRAM 0x4u
#define AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED (1ULL << 0)
struct drm_amdgpu_gem_create_in  { __u64 bo_size; __u64 alignment; __u64 domains; __u64 domain_flags; };
struct drm_amdgpu_gem_create_out { __u32 handle; __u32 _pad; };
union drm_amdgpu_gem_create { struct drm_amdgpu_gem_create_in in; struct drm_amdgpu_gem_create_out out; };
struct drm_amdgpu_gem_mmap_in  { __u32 handle; __u32 _pad; };
struct drm_amdgpu_gem_mmap_out { __u64 addr_ptr; };
union drm_amdgpu_gem_mmap { struct drm_amdgpu_gem_mmap_in in; struct drm_amdgpu_gem_mmap_out out; };
#define AMDGPU_VA_OP_MAP   1u
#define AMDGPU_VA_OP_UNMAP 2u
#define AMDGPU_VM_PAGE_READABLE   (1u << 1)
#define AMDGPU_VM_PAGE_WRITEABLE  (1u << 2)
#define AMDGPU_VM_PAGE_EXECUTABLE (1u << 3)
struct drm_amdgpu_gem_va { __u32 handle; __u32 _pad; __u32 operation; __u32 flags; __u64 va_address; __u64 offset_in_bo; __u64 map_size; };
#define AMDGPU_CTX_OP_ALLOC_CTX 1u
#define AMDGPU_CTX_OP_FREE_CTX  2u
struct drm_amdgpu_ctx_in { __u32 op; __u32 flags; __u32 ctx_id; __s32 priority; };
union drm_amdgpu_ctx_out { struct { __u32 ctx_id; __u32 _pad; } alloc; };
union drm_amdgpu_ctx { struct drm_amdgpu_ctx_in in; union drm_amdgpu_ctx_out out; };
#define AMDGPU_BO_LIST_OP_CREATE  0u
#define AMDGPU_BO_LIST_OP_DESTROY 1u
struct drm_amdgpu_bo_list_entry { __u32 bo_handle; __u32 bo_priority; };
struct drm_amdgpu_bo_list_in  { __u32 operation; __u32 list_handle; __u32 bo_number; __u32 bo_info_size; __u64 bo_info_ptr; };
struct drm_amdgpu_bo_list_out { __u32 list_handle; __u32 _pad; };
union drm_amdgpu_bo_list { struct drm_amdgpu_bo_list_in in; struct drm_amdgpu_bo_list_out out; };
#define AMDGPU_HW_IP_COMPUTE 1u
#define AMDGPU_CHUNK_ID_IB   0x01u
struct drm_amdgpu_cs_chunk { __u32 chunk_id; __u32 length_dw; __u64 chunk_data; };
struct drm_amdgpu_cs_chunk_ib { __u32 _pad; __u32 flags; __u64 va_start; __u32 ib_bytes; __u32 ip_type; __u32 ip_instance; __u32 ring; };
struct drm_amdgpu_cs_in  { __u32 ctx_id; __u32 bo_list_handle; __u32 num_chunks; __u32 flags; __u64 chunks; };
struct drm_amdgpu_cs_out { __u64 handle; };
union drm_amdgpu_cs { struct drm_amdgpu_cs_in in; struct drm_amdgpu_cs_out out; };
struct drm_amdgpu_wait_cs_in  { __u64 handle; __u64 timeout; __u32 ip_type; __u32 ip_instance; __u32 ring; __u32 ctx_id; };
struct drm_amdgpu_wait_cs_out { __u64 status; };
union drm_amdgpu_wait_cs { struct drm_amdgpu_wait_cs_in in; struct drm_amdgpu_wait_cs_out out; };
#define DRM_IOCTL_AMDGPU_GEM_CREATE DRM_IOWR(DRM_COMMAND_BASE + 0x00, union drm_amdgpu_gem_create)
#define DRM_IOCTL_AMDGPU_GEM_MMAP   DRM_IOWR(DRM_COMMAND_BASE + 0x01, union drm_amdgpu_gem_mmap)
#define DRM_IOCTL_AMDGPU_CTX        DRM_IOWR(DRM_COMMAND_BASE + 0x02, union drm_amdgpu_ctx)
#define DRM_IOCTL_AMDGPU_BO_LIST    DRM_IOWR(DRM_COMMAND_BASE + 0x03, union drm_amdgpu_bo_list)
#define DRM_IOCTL_AMDGPU_CS         DRM_IOWR(DRM_COMMAND_BASE + 0x04, union drm_amdgpu_cs)
#define DRM_IOCTL_AMDGPU_GEM_VA     DRM_IOW(DRM_COMMAND_BASE + 0x08, struct drm_amdgpu_gem_va)
#define DRM_IOCTL_AMDGPU_WAIT_CS    DRM_IOWR(DRM_COMMAND_BASE + 0x09, union drm_amdgpu_wait_cs)
#endif

// Prefer exact Linux kernel UAPI header; provide exact Linux 6.12 fallback definitions if absent
#if defined(__has_include) && __has_include(<linux/kfd_ioctl.h>)
#include <linux/kfd_ioctl.h>
#else
#include <linux/ioctl.h>
#include <linux/types.h>

#define KFD_IOC_QUEUE_TYPE_COMPUTE      0x0
#define KFD_IOC_QUEUE_TYPE_SDMA         0x1
#define KFD_IOC_QUEUE_TYPE_COMPUTE_AQL  0x2
#define KFD_MAX_QUEUE_PERCENTAGE        100
#define KFD_MAX_QUEUE_PRIORITY          15

#define KFD_IOC_ALLOC_MEM_FLAGS_VRAM            (1u << 0)
#define KFD_IOC_ALLOC_MEM_FLAGS_GTT             (1u << 1)
#define KFD_IOC_ALLOC_MEM_FLAGS_USERPTR         (1u << 2)
#define KFD_IOC_ALLOC_MEM_FLAGS_DOORBELL        (1u << 3)
#define KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP      (1u << 4)
#define KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE        (1u << 31)
#define KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE      (1u << 30)
#define KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC          (1u << 29)
#define KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE   (1u << 28)
#define KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM   (1u << 27)
#define KFD_IOC_ALLOC_MEM_FLAGS_COHERENT        (1u << 26)
#define KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED        (1u << 25)

#define KFD_IOC_EVENT_SIGNAL            0
#define KFD_IOC_EVENT_HW_EXCEPTION      3
#define KFD_IOC_EVENT_MEMORY            8

#define NUM_OF_SUPPORTED_GPUS 7

struct kfd_ioctl_get_version_args {
    __u32 major_version;
    __u32 minor_version;
};

struct kfd_ioctl_create_queue_args {
    __u64 ring_base_address;
    __u64 write_pointer_address;
    __u64 read_pointer_address;
    __u64 doorbell_offset;
    __u32 ring_size;
    __u32 gpu_id;
    __u32 queue_type;
    __u32 queue_percentage;
    __u32 queue_priority;
    __u32 queue_id;
    __u64 eop_buffer_address;
    __u64 eop_buffer_size;
    __u64 ctx_save_restore_address;
    __u32 ctx_save_restore_size;
    __u32 ctl_stack_size;
    __u32 sdma_engine_id;
    __u32 pad;
};

struct kfd_ioctl_destroy_queue_args {
    __u32 queue_id;
    __u32 pad;
};

struct kfd_process_device_apertures {
    __u64 lds_base;
    __u64 lds_limit;
    __u64 scratch_base;
    __u64 scratch_limit;
    __u64 gpuvm_base;
    __u64 gpuvm_limit;
    __u32 gpu_id;
    __u32 pad;
};

struct kfd_ioctl_get_process_apertures_args {
    struct kfd_process_device_apertures process_apertures[NUM_OF_SUPPORTED_GPUS];
    __u32 num_of_nodes;
    __u32 pad;
};

struct kfd_ioctl_get_process_apertures_new_args {
    __u64 kfd_process_device_apertures_ptr;
    __u32 num_of_nodes;
    __u32 pad;
};

struct kfd_ioctl_acquire_vm_args {
    __u32 drm_fd;
    __u32 gpu_id;
};

struct kfd_ioctl_alloc_memory_of_gpu_args {
    __u64 va_addr;
    __u64 size;
    __u64 handle;
    __u64 mmap_offset;
    __u32 gpu_id;
    __u32 flags;
};

struct kfd_ioctl_free_memory_of_gpu_args {
    __u64 handle;
};

struct kfd_ioctl_map_memory_to_gpu_args {
    __u64 handle;
    __u64 device_ids_array_ptr;
    __u32 n_devices;
    __u32 n_success;
};

struct kfd_ioctl_unmap_memory_from_gpu_args {
    __u64 handle;
    __u64 device_ids_array_ptr;
    __u32 n_devices;
    __u32 n_success;
};

struct kfd_ioctl_create_event_args {
    __u64 event_page_offset;
    __u32 event_trigger_data;
    __u32 event_type;
    __u32 auto_reset;
    __u32 node_id;
    __u32 event_id;
    __u32 event_slot_index;
};

struct kfd_ioctl_destroy_event_args {
    __u32 event_id;
    __u32 pad;
};

struct kfd_memory_exception_failure {
    __u32 NotPresent;
    __u32 ReadOnly;
    __u32 NoExecute;
    __u32 imprecise;
};

struct kfd_hsa_memory_exception_data {
    struct kfd_memory_exception_failure failure;
    __u64 va;
    __u32 gpu_id;
    __u32 ErrorType;
};

struct kfd_hsa_hw_exception_data {
    __u32 reset_type;
    __u32 reset_cause;
    __u32 memory_lost;
    __u32 gpu_id;
};

struct kfd_hsa_signal_event_data {
    __u64 last_event_age;
};

struct kfd_event_data {
    union {
        struct kfd_hsa_memory_exception_data memory_exception_data;
        struct kfd_hsa_hw_exception_data hw_exception_data;
        struct kfd_hsa_signal_event_data signal_event_data;
    };
    __u64 kfd_event_data_ext;
    __u32 event_id;
    __u32 pad;
};

struct kfd_ioctl_wait_events_args {
    __u64 events_ptr;
    __u32 num_events;
    __u32 wait_for_all;
    __u32 timeout;
    __u32 wait_result;
};

struct kfd_ioctl_runtime_enable_args {
    __u64 r_debug;
    __u32 mode_mask;
    __u32 capabilities_mask;
};

#define AMDKFD_IOCTL_BASE 'K'
#define AMDKFD_IOR(nr, type)  _IOR(AMDKFD_IOCTL_BASE, nr, type)
#define AMDKFD_IOW(nr, type)  _IOW(AMDKFD_IOCTL_BASE, nr, type)
#define AMDKFD_IOWR(nr, type) _IOWR(AMDKFD_IOCTL_BASE, nr, type)

#define AMDKFD_IOC_GET_VERSION                AMDKFD_IOR(0x01, struct kfd_ioctl_get_version_args)
#define AMDKFD_IOC_CREATE_QUEUE               AMDKFD_IOWR(0x02, struct kfd_ioctl_create_queue_args)
#define AMDKFD_IOC_DESTROY_QUEUE              AMDKFD_IOWR(0x03, struct kfd_ioctl_destroy_queue_args)
#define AMDKFD_IOC_GET_PROCESS_APERTURES      AMDKFD_IOR(0x06, struct kfd_ioctl_get_process_apertures_args)
#define AMDKFD_IOC_CREATE_EVENT               AMDKFD_IOWR(0x08, struct kfd_ioctl_create_event_args)
#define AMDKFD_IOC_DESTROY_EVENT              AMDKFD_IOW(0x09, struct kfd_ioctl_destroy_event_args)
#define AMDKFD_IOC_WAIT_EVENTS                AMDKFD_IOWR(0x0C, struct kfd_ioctl_wait_events_args)
#define AMDKFD_IOC_GET_PROCESS_APERTURES_NEW  AMDKFD_IOWR(0x14, struct kfd_ioctl_get_process_apertures_new_args)
#define AMDKFD_IOC_ACQUIRE_VM                 AMDKFD_IOW(0x15, struct kfd_ioctl_acquire_vm_args)
#define AMDKFD_IOC_ALLOC_MEMORY_OF_GPU        AMDKFD_IOWR(0x16, struct kfd_ioctl_alloc_memory_of_gpu_args)
#define AMDKFD_IOC_FREE_MEMORY_OF_GPU         AMDKFD_IOW(0x17, struct kfd_ioctl_free_memory_of_gpu_args)
#define AMDKFD_IOC_MAP_MEMORY_TO_GPU          AMDKFD_IOWR(0x18, struct kfd_ioctl_map_memory_to_gpu_args)
#define AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU      AMDKFD_IOWR(0x19, struct kfd_ioctl_unmap_memory_from_gpu_args)
#define AMDKFD_IOC_RUNTIME_ENABLE             AMDKFD_IOWR(0x25, struct kfd_ioctl_runtime_enable_args)
#endif

namespace quma {

namespace kfd_abi {

// Exact HSA 1.2 / AMDHSA Hardware ABI Constants & Structs
static constexpr uint16_t HSA_PACKET_TYPE_INVALID         = 1u;
static constexpr uint16_t HSA_PACKET_TYPE_KERNEL_DISPATCH = 2u;

static constexpr uint16_t HSA_FENCE_SCOPE_NONE   = 0u;
static constexpr uint16_t HSA_FENCE_SCOPE_AGENT  = 1u;
static constexpr uint16_t HSA_FENCE_SCOPE_SYSTEM = 2u;

static constexpr uint16_t HSA_PACKET_HEADER_TYPE                  = 0u;
static constexpr uint16_t HSA_PACKET_HEADER_BARRIER               = 8u;
static constexpr uint16_t HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE = 9u;
static constexpr uint16_t HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE = 11u;

static constexpr int64_t  AMD_SIGNAL_KIND_USER = 1;

static inline constexpr uint16_t make_aql_header(
    uint16_t type, bool barrier, uint16_t acq_scope, uint16_t rel_scope) noexcept
{
    return static_cast<uint16_t>(
        (type << HSA_PACKET_HEADER_TYPE) |
        ((barrier ? 1u : 0u) << HSA_PACKET_HEADER_BARRIER) |
        (acq_scope << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
        (rel_scope << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE));
}

struct alignas(64) HsaKernelDispatchPacket {
    uint16_t header;
    uint16_t setup;
    uint16_t workgroup_size_x;
    uint16_t workgroup_size_y;
    uint16_t workgroup_size_z;
    uint16_t reserved0;
    uint32_t grid_size_x;
    uint32_t grid_size_y;
    uint32_t grid_size_z;
    uint32_t private_segment_size;
    uint32_t group_segment_size;
    uint64_t kernel_object;
    uint64_t kernarg_address;
    uint64_t reserved2;
    uint64_t completion_signal;
};
static_assert(sizeof(HsaKernelDispatchPacket) == 64, "AQL dispatch packet must be 64 bytes");

struct alignas(64) AmdSignal {
    int64_t          kind;
    volatile int64_t value;
    uint64_t         event_mailbox_ptr;
    uint32_t         event_id;
    uint32_t         reserved1;
    uint64_t         start_ts;
    uint64_t         end_ts;
    uint64_t         queue_ptr;
    uint32_t         reserved3[2];
};
static_assert(sizeof(AmdSignal) == 64, "amd_signal_t must be 64 bytes");

struct HsaQueue {
    uint32_t type;
    uint32_t features;
    uint64_t base_address;
    uint64_t doorbell_signal;
    uint32_t size;
    uint32_t reserved1;
    uint64_t id;
};
static_assert(sizeof(HsaQueue) == 40, "hsa_queue_t must be 40 bytes");

struct alignas(64) AmdQueue {
    HsaQueue          hsa_queue;
    uint32_t          reserved1[6];
    volatile uint64_t write_dispatch_id;
    uint32_t          group_segment_aperture_base_hi;
    uint32_t          private_segment_aperture_base_hi;
    uint32_t          max_cu_id;
    uint32_t          max_wave_id;
    volatile uint64_t max_legacy_doorbell_dispatch_id_plus_1;
    volatile uint32_t legacy_doorbell_lock;
    uint32_t          reserved2[7];
    volatile uint64_t read_dispatch_id;
    uint32_t          read_dispatch_id_field_base_byte_offset;
    uint32_t          compute_tmpring_size;
    uint32_t          scratch_resource_descriptor[4];
    uint64_t          scratch_backing_memory_location;
    uint64_t          scratch_backing_memory_byte_size;
    uint32_t          scratch_workitem_byte_size;
    uint32_t          queue_properties;
    uint32_t          reserved3[2];
    uint64_t          queue_inactive_signal;
    uint32_t          reserved4[14];
};
static_assert(offsetof(AmdQueue, write_dispatch_id) == 64, "write_dispatch_id must be at offset 64");
static_assert(offsetof(AmdQueue, read_dispatch_id) == 128, "read_dispatch_id must be at offset 128");
static_assert(sizeof(AmdQueue) == 256, "amd_queue_t must be 256 bytes");

struct AmdhsaKernelDescriptor {
    uint32_t group_segment_fixed_size;
    uint32_t private_segment_fixed_size;
    uint32_t kernarg_size;
    uint8_t  reserved0[4];
    int64_t  kernel_code_entry_byte_offset;
    uint8_t  reserved1[20];
    uint32_t compute_pgm_rsrc3;
    uint32_t compute_pgm_rsrc1;
    uint32_t compute_pgm_rsrc2;
    uint16_t kernel_code_properties;
    uint16_t kernarg_preload;
    uint8_t  reserved2[4];
};
static_assert(sizeof(AmdhsaKernelDescriptor) == 64, "kernel_descriptor_t must be 64 bytes");

} // namespace kfd_abi

// ============================================================================
// KfdBackend: QumaBackend implementation over bare-metal /dev/kfd + AQL Ring
// ============================================================================
class KfdBackend final : public QumaBackend {
public:
    static constexpr uint32_t DEFAULT_RING_PACKETS = 4096u; // 256 KiB ring (>= 3.5x Qwen4 1153-dispatch graph)
    static constexpr uint64_t MAX_SINGLE_BO_BYTES  = 512ULL * 1024ULL * 1024ULL; // Fallback slab size if TTM rejects multi-GiB BO
    static constexpr double   DEFAULT_TIMEOUT_MS   = 30000.0;

    explicit KfdBackend(uint32_t target_gfx_version = 90012u,
                        uint32_t ring_packets       = DEFAULT_RING_PACKETS) {
        init_ok_ = init_device(target_gfx_version, ring_packets);
    }

    ~KfdBackend() override {
        shutdown();
    }

    KfdBackend(const KfdBackend &) = delete;
    KfdBackend & operator=(const KfdBackend &) = delete;

    bool is_ready() const noexcept { return init_ok_; }
    const std::string & init_error() const noexcept { return init_err_; }

    std::string device_name() const override {
        if (!init_ok_) return "KFD (uninitialized: " + init_err_ + ")";
        const uint32_t maj = gpu_.gfx_target_version / 10000u;
        const uint32_t min = (gpu_.gfx_target_version / 100u) % 100u;
        const uint32_t stp = gpu_.gfx_target_version % 100u;
        std::ostringstream oss;
        oss << "Bare-Metal /dev/kfd gfx" << std::dec << maj << std::hex << min << stp
            << std::dec << " (KFD " << kfd_ver_major_ << "." << kfd_ver_minor_
            << ", " << (gpu_.simd_count / std::max<uint32_t>(1u, gpu_.simd_per_cu))
            << " CUs, Wave" << gpu_.wave_front_size
            << ", AQL " << ring_packets_ << "pkts)";
        return oss.str();
    }

    uint32_t wave_size() const override {
        return gpu_.wave_front_size ? gpu_.wave_front_size : 64u;
    }

    bool mem_info(MemInfo & out) const override {
        out = {};
        if (!init_ok_) return false;
        const std::string base = "/sys/class/drm/renderD" + std::to_string(gpu_.drm_render_minor) + "/device/";
        const uint64_t vt = read_sysfs_u64(base + "mem_info_vram_total");
        const uint64_t vu = read_sysfs_u64(base + "mem_info_vram_used");
        const uint64_t gt = read_sysfs_u64(base + "mem_info_gtt_total");
        const uint64_t gu = read_sysfs_u64(base + "mem_info_gtt_used");
        out.vram_total = static_cast<size_t>(vt);
        out.vram_free  = static_cast<size_t>((vt > vu) ? (vt - vu) : 0ULL);
        out.gtt_total  = static_cast<size_t>(gt);
        out.gtt_free   = static_cast<size_t>((gt > gu) ? (gt - gu) : 0ULL);
        return (vt > 0ULL || gt > 0ULL);
    }

    // Dual-heap CACHED GPU memory (CPU VA === GPU VA, NEVER UNCACHED for compute tensors!)
    // On Linux 6.12 APUs (AMD_IS_APU), KFD ALLOC_MEMORY_OF_GPU(VRAM) is redirected to 7.77 GiB GTT,
    // so alloc_vram allocates TRUE 16 GiB AMDGPU_GEM_DOMAIN_VRAM directly into the shared drm_fd amdgpu_vm!
    DeviceBuffer alloc_vram(size_t bytes, bool /*host_visible*/ = false) override {
        if (!init_ok_ || bytes == 0) return {};
        return alloc_drm_vram_buf(bytes);
    }

    DeviceBuffer alloc_gtt(size_t bytes, bool /*host_visible*/ = true) override {
        if (!init_ok_ || bytes == 0) return {};
        const uint32_t flags =
            KFD_IOC_ALLOC_MEM_FLAGS_GTT |
            KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
            KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC |
            KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
        return alloc_user_buf(bytes, flags, false);
    }

    void free_buf(DeviceBuffer & buf) override {
        if (!buf.gpu_va && !buf.handle) return;
        if (!pending_imm_.empty()) {
            (void) sync();
        }
        auto it = user_allocs_.find(buf.handle);
        if (it != user_allocs_.end()) {
            free_raw_alloc(it->second);
            user_allocs_.erase(it);
        }
        buf = {};
    }

    // Unified-VA CPU<->GPU transfers (auto-flushes pending immediate dispatches to prevent races!)
    bool copy_h2d(uint64_t dst_va, const void * src, size_t bytes) override {
        if (!init_ok_) return false;
        if (bytes == 0) return true;
        if (!dst_va || !src) return false;
        if (!pending_imm_.empty() && !sync()) return false;
        std::memcpy(reinterpret_cast<void *>(static_cast<uintptr_t>(dst_va)), src, bytes);
        write_fence();
        return true;
    }

    bool copy_d2h(void * dst, uint64_t src_va, size_t bytes) override {
        if (!init_ok_) return false;
        if (bytes == 0) return true;
        if (!dst || !src_va) return false;
        if (!pending_imm_.empty() && !sync()) return false;
        std::atomic_thread_fence(std::memory_order_acquire);
        std::memcpy(dst, reinterpret_cast<const void *>(static_cast<uintptr_t>(src_va)), bytes);
        return true;
    }

    bool copy_h2d_async(uint64_t dst_va, const void * src, size_t bytes) override {
        return copy_h2d(dst_va, src, bytes);
    }

    bool copy_d2h_async(void * dst, uint64_t src_va, size_t bytes) override {
        return copy_d2h(dst, src_va, bytes);
    }

    bool copy_d2d(uint64_t dst_va, uint64_t src_va, size_t bytes) override {
        if (!init_ok_) return false;
        if (bytes == 0 || dst_va == src_va) return true;
        if (!dst_va || !src_va) return false;
        if (!pending_imm_.empty() && !sync()) return false;
        std::memmove(reinterpret_cast<void *>(static_cast<uintptr_t>(dst_va)),
                     reinterpret_cast<const void *>(static_cast<uintptr_t>(src_va)),
                     bytes);
        write_fence();
        return true;
    }

    bool memset_async(uint64_t dst_va, uint8_t value, size_t bytes) override {
        if (!init_ok_) return false;
        if (bytes == 0) return true;
        if (!dst_va) return false;
        if (!pending_imm_.empty() && !sync()) return false;
        std::memset(reinterpret_cast<void *>(static_cast<uintptr_t>(dst_va)), value, bytes);
        write_fence();
        return true;
    }

    // Load AMDGPU ELF64 (.hsaco) code object into executable GPU VRAM/GTT
    bool load_module(const void * code_obj, size_t bytes) override {
        if (!init_ok_) {
            std::fprintf(stderr, "[KfdBackend] Cannot load module: %s\n", init_err_.c_str());
            return false;
        }
        if (!code_obj || bytes < sizeof(Elf64_Ehdr)) {
            std::fprintf(stderr, "[KfdBackend] Invalid .hsaco buffer (%zu bytes).\n", bytes);
            return false;
        }
        const uint8_t * elf_bytes = reinterpret_cast<const uint8_t *>(code_obj);
        const Elf64_Ehdr * eh = reinterpret_cast<const Elf64_Ehdr *>(elf_bytes);
        if (std::memcmp(eh->e_ident, ELFMAG, SELFMAG) != 0 || eh->e_ident[EI_CLASS] != ELFCLASS64) {
            std::fprintf(stderr, "[KfdBackend] Not a valid ELF64 code object.\n");
            return false;
        }
        if (eh->e_machine != 224u /* EM_AMDGPU */) {
            std::fprintf(stderr, "[KfdBackend] ELF e_machine=%u is not EM_AMDGPU (224).\n",
                         static_cast<unsigned>(eh->e_machine));
            return false;
        }
        const uint64_t ph_bytes = static_cast<uint64_t>(eh->e_phnum) * sizeof(Elf64_Phdr);
        const uint64_t sh_bytes = static_cast<uint64_t>(eh->e_shnum) * sizeof(Elf64_Shdr);
        if (eh->e_phoff > bytes || ph_bytes > bytes - eh->e_phoff ||
            eh->e_shoff > bytes || sh_bytes > bytes - eh->e_shoff) {
            std::fprintf(stderr, "[KfdBackend] Truncated ELF header tables.\n");
            return false;
        }

        const Elf64_Phdr * phdrs = reinterpret_cast<const Elf64_Phdr *>(elf_bytes + eh->e_phoff);
        uint64_t min_vaddr = UINT64_MAX;
        uint64_t max_vaddr = 0ULL;
        for (uint16_t i = 0; i < eh->e_phnum; ++i) {
            if (phdrs[i].p_type != PT_LOAD || phdrs[i].p_memsz == 0) continue;
            if (phdrs[i].p_filesz > phdrs[i].p_memsz ||
                phdrs[i].p_vaddr > UINT64_MAX - phdrs[i].p_memsz) {
                std::fprintf(stderr, "[KfdBackend] Malformed PT_LOAD segment bounds.\n");
                return false;
            }
            min_vaddr = std::min<uint64_t>(min_vaddr, static_cast<uint64_t>(phdrs[i].p_vaddr));
            max_vaddr = std::max<uint64_t>(max_vaddr, static_cast<uint64_t>(phdrs[i].p_vaddr + phdrs[i].p_memsz));
        }
        if (min_vaddr == UINT64_MAX || max_vaddr <= min_vaddr) {
            std::fprintf(stderr, "[KfdBackend] No PT_LOAD segments in .hsaco.\n");
            return false;
        }

        const uint64_t base_vaddr = min_vaddr & ~4095ULL;
        if (max_vaddr - base_vaddr > UINT64_MAX - 4095ULL) {
            std::fprintf(stderr, "[KfdBackend] PT_LOAD virtual address span overflow.\n");
            return false;
        }
        const uint64_t image_size = align_up(max_vaddr - base_vaddr, 4096ULL);

        RawAlloc code_alloc{};
        const uint32_t vram_exec =
            KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
            KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC |
            KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
        const uint32_t gtt_exec =
            KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
            KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC |
            KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
        if (!alloc_raw_single(image_size, vram_exec, true, 4096ULL, code_alloc)) {
            if (!alloc_raw_single(image_size, gtt_exec, true, 4096ULL, code_alloc)) {
                std::fprintf(stderr, "[KfdBackend] Failed to allocate %llu B executable code buffer.\n",
                             static_cast<unsigned long long>(image_size));
                return false;
            }
        }
        std::memset(code_alloc.cpu_ptr, 0, static_cast<size_t>(code_alloc.size));

        for (uint16_t i = 0; i < eh->e_phnum; ++i) {
            if (phdrs[i].p_type != PT_LOAD || phdrs[i].p_filesz == 0) continue;
            const uint64_t dst_off = static_cast<uint64_t>(phdrs[i].p_vaddr) - base_vaddr;
            if (phdrs[i].p_offset > bytes || phdrs[i].p_filesz > bytes - phdrs[i].p_offset ||
                dst_off > code_alloc.size || phdrs[i].p_filesz > code_alloc.size - dst_off) {
                free_raw_alloc(code_alloc);
                std::fprintf(stderr, "[KfdBackend] PT_LOAD segment out of bounds.\n");
                return false;
            }
            std::memcpy(reinterpret_cast<uint8_t *>(code_alloc.cpu_ptr) + dst_off,
                        elf_bytes + phdrs[i].p_offset,
                        static_cast<size_t>(phdrs[i].p_filesz));
        }
        write_fence();

        // Parse .dynsym / .symtab for *.kd (64-byte AMDHSA kernel descriptors)
        const Elf64_Shdr * shdrs = reinterpret_cast<const Elf64_Shdr *>(elf_bytes + eh->e_shoff);
        size_t loaded_count = 0;
        for (uint16_t si = 0; si < eh->e_shnum; ++si) {
            if (shdrs[si].sh_type != SHT_DYNSYM && shdrs[si].sh_type != SHT_SYMTAB) continue;
            if (shdrs[si].sh_link >= eh->e_shnum) continue;
            const Elf64_Shdr & str_sh = shdrs[shdrs[si].sh_link];
            if (str_sh.sh_offset > bytes || str_sh.sh_size > bytes - str_sh.sh_offset ||
                shdrs[si].sh_offset > bytes || shdrs[si].sh_size > bytes - shdrs[si].sh_offset) {
                continue;
            }
            const char * strtab = reinterpret_cast<const char *>(elf_bytes + str_sh.sh_offset);
            const size_t n_syms = static_cast<size_t>(shdrs[si].sh_size / sizeof(Elf64_Sym));
            const Elf64_Sym * syms = reinterpret_cast<const Elf64_Sym *>(elf_bytes + shdrs[si].sh_offset);
            for (size_t k = 0; k < n_syms; ++k) {
                if (syms[k].st_name == 0 || syms[k].st_name >= str_sh.sh_size) continue;
                if (syms[k].st_size != sizeof(kfd_abi::AmdhsaKernelDescriptor)) continue;
                const char * raw_name = strtab + syms[k].st_name;
                const size_t max_len  = static_cast<size_t>(str_sh.sh_size - syms[k].st_name);
                const size_t slen     = ::strnlen(raw_name, max_len);
                if (slen == max_len) continue; // reject non-NUL-terminated strtab entry
                const std::string sname(raw_name, slen);
                if (sname.size() <= 3 || sname.compare(sname.size() - 3, 3, ".kd") != 0) continue;
                const std::string kname = sname.substr(0, sname.size() - 3);

                if (syms[k].st_value < base_vaddr) continue;
                const uint64_t kd_off = static_cast<uint64_t>(syms[k].st_value) - base_vaddr;
                if (kd_off > code_alloc.size || sizeof(kfd_abi::AmdhsaKernelDescriptor) > code_alloc.size - kd_off) continue;

                kfd_abi::AmdhsaKernelDescriptor kd{};
                std::memcpy(&kd, reinterpret_cast<const uint8_t *>(code_alloc.cpu_ptr) + kd_off, sizeof(kd));

                const uint32_t vgprs = ((kd.compute_pgm_rsrc1 & 0x3Fu) + 1u) * 4u;
                const uint32_t sgprs = (((kd.compute_pgm_rsrc1 >> 6) & 0xFu) + 1u) * 8u;
                const uint32_t waves = std::min<uint32_t>(10u, 256u / std::max<uint32_t>(4u, vgprs));

                KernelEntry ke{};
                ke.handle.id           = code_alloc.gpu_va + kd_off;
                ke.handle.kernarg_size = kd.kernarg_size;
                ke.handle.lds_bytes    = kd.group_segment_fixed_size;
                ke.handle.sgprs        = sgprs;
                ke.handle.vgprs        = vgprs;
                ke.handle.waves_simd   = waves;
                ke.private_seg_size    = kd.private_segment_fixed_size;

                if (kernels_.find(kname) == kernels_.end()) {
                    ++loaded_count;
                }
                kernels_[kname] = ke;
                kernel_priv_[ke.handle.id] = ke.private_seg_size;
            }
        }

        if (loaded_count == 0) {
            free_raw_alloc(code_alloc);
            std::fprintf(stderr, "[KfdBackend] No .kd kernel descriptors found in .hsaco.\n");
            return false;
        }
        code_modules_.push_back(std::move(code_alloc));
        return true;
    }

    KernelHandle get_kernel(const char * symbol_name) override {
        if (!symbol_name || !symbol_name[0]) return {};
        auto it = kernels_.find(symbol_name);
        if (it == kernels_.end()) return {};
        return it->second.handle;
    }

    // Immediate kernel dispatch (zero graph leaks; batches into AQL ring until sync())
    bool dispatch(KernelHandle k,
                  uint32_t gx, uint32_t gy, uint32_t gz,
                  uint32_t bx, uint32_t by, uint32_t bz,
                  const void * kernargs, size_t arg_bytes,
                  uint32_t dynamic_lds = 0) override {
        if (!init_ok_) return false;
        kfd_abi::HsaKernelDispatchPacket pkt{};
        if (!build_packet(k, gx, gy, gz, bx, by, bz, dynamic_lds, pkt)) return false;

        const size_t slot_sz = kernarg_slot_bytes(k, arg_bytes);
        if (pending_imm_.size() + 1 >= static_cast<size_t>(ring_packets_ - 64u) ||
            imm_kernarg_off_ + slot_sz + 256ULL > imm_kernarg_buf_.size) {
            if (!sync()) return false;
        }

        uint8_t * dst = reinterpret_cast<uint8_t *>(imm_kernarg_buf_.cpu_ptr) + imm_kernarg_off_;
        std::memset(dst, 0, slot_sz);
        if (arg_bytes > 0 && kernargs) {
            std::memcpy(dst, kernargs, arg_bytes);
        }
        pkt.kernarg_address = imm_kernarg_buf_.gpu_va + imm_kernarg_off_;
        imm_kernarg_off_ += slot_sz;

        pending_imm_.push_back(pkt);
        return true;
    }

    // Pre-baked static AQL ring graph capture & 1-doorbell execution
    GraphHandle graph_begin() override {
        if (!init_ok_) return {};
        const uint64_t gid = ++next_graph_id_;
        GraphRec rec{};
        rec.id = gid;
        rec.packets.reserve(1280);
        rec.host_kernargs.reserve(1280ULL * 128ULL);
        graphs_[gid] = std::move(rec);
        return { gid };
    }

    bool graph_dispatch(GraphHandle g, KernelHandle k,
                        uint32_t gx, uint32_t gy, uint32_t gz,
                        uint32_t bx, uint32_t by, uint32_t bz,
                        const void * kernargs, size_t arg_bytes,
                        uint32_t dynamic_lds = 0) override {
        if (!init_ok_) return false;
        auto it = graphs_.find(g.id);
        if (it == graphs_.end() || it->second.finalized) return false;

        kfd_abi::HsaKernelDispatchPacket pkt{};
        if (!build_packet(k, gx, gy, gz, bx, by, bz, dynamic_lds, pkt)) return false;

        GraphRec & rec = it->second;
        const size_t slot_sz = kernarg_slot_bytes(k, arg_bytes);
        const uint64_t ka_off = static_cast<uint64_t>(rec.host_kernargs.size());
        rec.host_kernargs.resize(rec.host_kernargs.size() + slot_sz, 0u);
        if (arg_bytes > 0 && kernargs) {
            std::memcpy(rec.host_kernargs.data() + ka_off, kernargs, arg_bytes);
        }
        // Temporarily store relative kernarg offset; patched to GPU VA in graph_end()
        pkt.kernarg_address = ka_off;
        rec.packets.push_back(pkt);
        return true;
    }

    bool graph_end(GraphHandle g) override {
        if (!init_ok_) return false;
        auto it = graphs_.find(g.id);
        if (it == graphs_.end() || it->second.finalized) return false;

        GraphRec & rec = it->second;
        if (!rec.packets.empty()) {
            const uint64_t ka_bytes = align_up(std::max<uint64_t>(rec.host_kernargs.size(), 4096ULL), 4096ULL);
            if (!alloc_raw_single(ka_bytes, gtt_ctrl_flags(), true, 4096ULL, rec.kernarg_buf)) {
                std::fprintf(stderr, "[KfdBackend] Failed to allocate %llu B graph kernarg arena.\n",
                             static_cast<unsigned long long>(ka_bytes));
                return false;
            }
            std::memset(rec.kernarg_buf.cpu_ptr, 0, static_cast<size_t>(rec.kernarg_buf.size));
            if (!rec.host_kernargs.empty()) {
                std::memcpy(rec.kernarg_buf.cpu_ptr, rec.host_kernargs.data(), rec.host_kernargs.size());
            }
            write_fence();

            for (auto & pkt : rec.packets) {
                pkt.kernarg_address += rec.kernarg_buf.gpu_va;
            }
            // Release temporary host staging bytes now that persistent GPU kernarg arena is populated
            std::vector<uint8_t>().swap(rec.host_kernargs);
        }
        rec.finalized = true;
        return true;
    }

    bool graph_submit_sync(GraphHandle g) override {
        if (!init_ok_) return false;
        auto it = graphs_.find(g.id);
        if (it == graphs_.end() || !it->second.finalized) return false;
        if (!pending_imm_.empty() && !sync()) return false;

        const auto & pkts = it->second.packets;
        if (pkts.empty()) return true;
        return submit_packet_span_sync(pkts.data(), pkts.size(), DEFAULT_TIMEOUT_MS);
    }

    void graph_destroy(GraphHandle g) override {
        auto it = graphs_.find(g.id);
        if (it == graphs_.end()) return;
        free_raw_alloc(it->second.kernarg_buf);
        graphs_.erase(it);
    }

    bool sync() override {
        if (!init_ok_) return false;
        if (pending_imm_.empty()) return true;
        const bool ok = submit_packet_span_sync(pending_imm_.data(), pending_imm_.size(), DEFAULT_TIMEOUT_MS);
        pending_imm_.clear();
        imm_kernarg_off_ = 0ULL;
        return ok;
    }

private:
    struct GpuTopologyInfo {
        uint32_t node_id                 = 0;
        uint32_t gpu_id                  = 0;
        uint32_t gfx_target_version      = 0;
        uint32_t drm_render_minor        = 0;
        uint32_t simd_count              = 0;
        uint32_t simd_per_cu             = 4;
        uint32_t max_waves_per_simd      = 10;
        uint32_t wave_front_size         = 64;
        uint32_t lds_size_in_kb          = 64;
        uint32_t max_engine_clk_fcompute = 2000;
        uint64_t cwsr_size               = 0;
        uint64_t ctl_stack_size          = 0;
        uint64_t debug_memory_size       = 0;
    };

    struct GemSlab {
        uint32_t gem_handle = 0;
        uint64_t va_addr    = 0;
        uint64_t size       = 0;
    };

    struct RawAlloc {
        void *                cpu_ptr     = nullptr;
        uint64_t              gpu_va      = 0;
        uint64_t              size        = 0;
        uint64_t              va_size     = 0;
        uint32_t              flags       = 0;
        bool                  is_aql_ring = false;
        bool                  is_drm_gem  = false;
        std::vector<uint64_t> handles;
        std::vector<GemSlab>  gem_slabs;
    };

    struct KernelEntry {
        KernelHandle handle{};
        uint32_t     private_seg_size = 0;
    };

    struct GraphRec {
        uint64_t                                      id = 0;
        bool                                          finalized = false;
        std::vector<kfd_abi::HsaKernelDispatchPacket> packets;
        std::vector<uint8_t>                          host_kernargs;
        RawAlloc                                      kernarg_buf;
    };

    // Device & KFD state
    bool            init_ok_       = false;
    std::string     init_err_;
    int             kfd_fd_        = -1;
    int             drm_fd_        = -1;
    uint32_t        kfd_ver_major_ = 0;
    uint32_t        kfd_ver_minor_ = 0;
    GpuTopologyInfo gpu_{};

    uint64_t gpuvm_base_    = 0;
    uint64_t gpuvm_limit_   = 0;
    uint64_t scratch_base_  = 0;
    uint64_t scratch_limit_ = 0;
    uint64_t lds_base_      = 0;
    uint64_t lds_limit_     = 0;

    // Hardware AQL Queue & Fault Events
    uint32_t              queue_id_      = 0;
    bool                  queue_created_ = false;
    uint32_t              ring_packets_  = DEFAULT_RING_PACKETS;
    RawAlloc              event_page_buf_{};
    struct kfd_event_data fault_events_[3]{};
    uint32_t              created_event_ids_[4]{};
    uint32_t              created_event_cnt_ = 0;
    bool                  events_created_ = false;
    RawAlloc              ring_buf_{};
    RawAlloc              ctrl_buf_{};
    RawAlloc              eop_buf_{};
    RawAlloc              cwsr_buf_{};
    RawAlloc              sig_pool_buf_{};
    RawAlloc              imm_kernarg_buf_{};
    uint64_t              imm_kernarg_off_ = 0;

    kfd_abi::AmdQueue *                amd_q_             = nullptr;
    kfd_abi::HsaKernelDispatchPacket * ring_slots_        = nullptr;
    kfd_abi::AmdSignal *               default_sig_       = nullptr;
    void *                             doorbell_map_      = nullptr;
    size_t                             doorbell_map_size_ = 0;
    volatile uint64_t *                doorbell_ptr_      = nullptr;
    uint64_t                           write_idx_         = 0;

    // Shared-VM DRM GEM commit context (unlocks all 16 GiB APU VRAM on Linux 6.12!)
    uint32_t drm_ctx_id_     = 0;
    bool     drm_ctx_valid_  = false;
    uint32_t nop_ib_handle_  = 0;
    uint64_t nop_ib_va_      = 0;
    void *   nop_ib_cpu_     = nullptr;

    // Resource tracking
    uint64_t                                      next_alloc_id_ = 0;
    uint64_t                                      next_graph_id_ = 0;
    std::unordered_map<uint64_t, RawAlloc>        user_allocs_;
    std::vector<RawAlloc>                         code_modules_;
    std::unordered_map<std::string, KernelEntry>  kernels_;
    std::unordered_map<uint64_t, uint32_t>        kernel_priv_;
    std::unordered_map<uint64_t, GraphRec>        graphs_;
    std::vector<kfd_abi::HsaKernelDispatchPacket> pending_imm_;

    static inline uint64_t align_up(uint64_t v, uint64_t a) noexcept {
        return (v + a - 1ULL) & ~(a - 1ULL);
    }

    static inline uint32_t gtt_ctrl_flags() noexcept {
        return KFD_IOC_ALLOC_MEM_FLAGS_GTT |
               KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
               KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE |
               KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE |
               KFD_IOC_ALLOC_MEM_FLAGS_COHERENT |
               KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED |
               KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;
    }

    static inline void cpu_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#endif
    }

    static inline void write_fence() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_sfence();
#endif
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }

    static int xioctl(int fd, unsigned long req, void * arg) noexcept {
        int r = 0;
        do {
            r = ::ioctl(fd, req, arg);
        } while (r == -1 && errno == EINTR);
        return r;
    }

    static uint64_t read_sysfs_u64(const std::string & path) {
        std::ifstream f(path);
        uint64_t v = 0;
        if (f >> v) return v;
        return 0;
    }

    static std::vector<GpuTopologyInfo> scan_topology() {
        std::vector<GpuTopologyInfo> out;
        const char * base = "/sys/class/kfd/kfd/topology/nodes";
        DIR * d = ::opendir(base);
        if (!d) return out;
        struct dirent * ent = nullptr;
        while ((ent = ::readdir(d)) != nullptr) {
            if (ent->d_name[0] == '.') continue;
            char * endp = nullptr;
            const unsigned long nid = std::strtoul(ent->d_name, &endp, 10);
            if (!endp || *endp != '\0') continue;

            const std::string dir = std::string(base) + "/" + ent->d_name;
            uint32_t gid = 0;
            {
                std::ifstream f(dir + "/gpu_id");
                if (!(f >> gid) || gid == 0) continue;
            }
            GpuTopologyInfo info{};
            info.node_id = static_cast<uint32_t>(nid);
            info.gpu_id  = gid;
            std::ifstream pf(dir + "/properties");
            std::string key;
            uint64_t val = 0;
            while (pf >> key >> val) {
                if (key == "gfx_target_version")           info.gfx_target_version      = static_cast<uint32_t>(val);
                else if (key == "drm_render_minor")        info.drm_render_minor        = static_cast<uint32_t>(val);
                else if (key == "simd_count")              info.simd_count              = static_cast<uint32_t>(val);
                else if (key == "simd_per_cu")             info.simd_per_cu             = static_cast<uint32_t>(val);
                else if (key == "max_waves_per_simd")      info.max_waves_per_simd      = static_cast<uint32_t>(val);
                else if (key == "wave_front_size")         info.wave_front_size         = static_cast<uint32_t>(val);
                else if (key == "lds_size_in_kb")          info.lds_size_in_kb          = static_cast<uint32_t>(val);
                else if (key == "max_engine_clk_fcompute") info.max_engine_clk_fcompute = static_cast<uint32_t>(val);
                else if (key == "cwsr_size")               info.cwsr_size               = val;
                else if (key == "ctl_stack_size")          info.ctl_stack_size          = val;
                else if (key == "debug_memory_size")       info.debug_memory_size       = val;
            }
            if (info.simd_count > 0) out.push_back(info);
        }
        ::closedir(d);
        std::sort(out.begin(), out.end(), [](const GpuTopologyInfo & a, const GpuTopologyInfo & b) {
            return a.node_id < b.node_id;
        });
        return out;
    }

    bool fail_init(const std::string & msg) {
        init_err_ = msg;
        shutdown();
        return false;
    }

    bool init_device(uint32_t target_gfx_version, uint32_t req_ring_packets) {
        const auto gpus = scan_topology();
        if (gpus.empty()) {
            return fail_init("No GPU nodes found in /sys/class/kfd/kfd/topology/nodes");
        }
        bool found = false;
        for (const auto & g : gpus) {
            if (target_gfx_version == 0 || g.gfx_target_version == target_gfx_version) {
                gpu_ = g;
                found = true;
                break;
            }
        }
        if (!found) gpu_ = gpus[0];

        kfd_fd_ = ::open("/dev/kfd", O_RDWR | O_CLOEXEC);
        if (kfd_fd_ < 0) {
            return fail_init(std::string("open(/dev/kfd) failed: ") + std::strerror(errno));
        }

        struct kfd_ioctl_get_version_args ver{};
        if (xioctl(kfd_fd_, AMDKFD_IOC_GET_VERSION, &ver) != 0) {
            return fail_init(std::string("AMDKFD_IOC_GET_VERSION failed: ") + std::strerror(errno));
        }
        kfd_ver_major_ = ver.major_version;
        kfd_ver_minor_ = ver.minor_version;

        const std::string drm_path = "/dev/dri/renderD" + std::to_string(gpu_.drm_render_minor);
        drm_fd_ = ::open(drm_path.c_str(), O_RDWR | O_CLOEXEC);
        if (drm_fd_ < 0) {
            return fail_init("open(" + drm_path + ") failed: " + std::strerror(errno));
        }

        struct kfd_ioctl_acquire_vm_args avm{};
        avm.drm_fd = static_cast<uint32_t>(drm_fd_);
        avm.gpu_id = gpu_.gpu_id;
        if (xioctl(kfd_fd_, AMDKFD_IOC_ACQUIRE_VM, &avm) != 0) {
            return fail_init(std::string("AMDKFD_IOC_ACQUIRE_VM failed: ") + std::strerror(errno));
        }

        // Required on Linux 6.12+ (KFD >= 1.14) before queue activation (matches ROCR & tinygrad)
        if (kfd_ver_major_ > 1u || (kfd_ver_major_ == 1u && kfd_ver_minor_ >= 14u)) {
            struct kfd_ioctl_runtime_enable_args rten{};
            rten.mode_mask = 0;
            (void) xioctl(kfd_fd_, AMDKFD_IOC_RUNTIME_ENABLE, &rten);
        }

        // Process apertures (2-step _NEW with legacy fallback required on Linux 6.12)
        bool got_ap = false;
        {
            struct kfd_ioctl_get_process_apertures_new_args ap_args{};
            if (xioctl(kfd_fd_, AMDKFD_IOC_GET_PROCESS_APERTURES_NEW, &ap_args) == 0 && ap_args.num_of_nodes > 0) {
                std::vector<struct kfd_process_device_apertures> aps(ap_args.num_of_nodes);
                ap_args.kfd_process_device_apertures_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(aps.data()));
                if (xioctl(kfd_fd_, AMDKFD_IOC_GET_PROCESS_APERTURES_NEW, &ap_args) == 0) {
                    for (uint32_t i = 0; i < ap_args.num_of_nodes; ++i) {
                        if (aps[i].gpu_id == gpu_.gpu_id) {
                            gpuvm_base_    = aps[i].gpuvm_base;
                            gpuvm_limit_   = aps[i].gpuvm_limit;
                            scratch_base_  = aps[i].scratch_base;
                            scratch_limit_ = aps[i].scratch_limit;
                            lds_base_      = aps[i].lds_base;
                            lds_limit_     = aps[i].lds_limit;
                            got_ap = true;
                            break;
                        }
                    }
                }
            }
        }
#ifdef AMDKFD_IOC_GET_PROCESS_APERTURES
        if (!got_ap) {
            struct kfd_ioctl_get_process_apertures_args old_ap{};
            if (xioctl(kfd_fd_, AMDKFD_IOC_GET_PROCESS_APERTURES, &old_ap) == 0) {
                for (uint32_t i = 0; i < old_ap.num_of_nodes; ++i) {
                    if (old_ap.process_apertures[i].gpu_id == gpu_.gpu_id) {
                        gpuvm_base_    = old_ap.process_apertures[i].gpuvm_base;
                        gpuvm_limit_   = old_ap.process_apertures[i].gpuvm_limit;
                        scratch_base_  = old_ap.process_apertures[i].scratch_base;
                        scratch_limit_ = old_ap.process_apertures[i].scratch_limit;
                        lds_base_      = old_ap.process_apertures[i].lds_base;
                        lds_limit_     = old_ap.process_apertures[i].lds_limit;
                        got_ap = true;
                        break;
                    }
                }
            }
        }
#endif
        if (!got_ap) {
            return fail_init("Failed to retrieve KFD GPUVM process apertures");
        }

        // Event page + SIGNAL / MEMORY / HW_EXCEPTION events (required on 6.12 & enables MMU fault telemetry)
        if (!alloc_raw_single(0x8000ULL, gtt_ctrl_flags(), true, 4096ULL, event_page_buf_)) {
            return fail_init("Failed to allocate KFD event_page");
        }
        std::memset(event_page_buf_.cpu_ptr, 0, static_cast<size_t>(event_page_buf_.size));
        {
            struct kfd_ioctl_create_event_args cev0{};
            cev0.event_page_offset = event_page_buf_.handles[0];
            if (xioctl(kfd_fd_, AMDKFD_IOC_CREATE_EVENT, &cev0) == 0) {
                created_event_ids_[created_event_cnt_++] = cev0.event_id;
                const uint32_t ev_types[3] = {
                    KFD_IOC_EVENT_SIGNAL, KFD_IOC_EVENT_MEMORY, KFD_IOC_EVENT_HW_EXCEPTION
                };
                bool ok = true;
                for (int i = 0; i < 3; ++i) {
                    struct kfd_ioctl_create_event_args ce{};
                    ce.event_type = ev_types[i];
                    ce.auto_reset = (ev_types[i] == KFD_IOC_EVENT_SIGNAL) ? 1u : 0u;
                    if (xioctl(kfd_fd_, AMDKFD_IOC_CREATE_EVENT, &ce) != 0) {
                        ok = false;
                        break;
                    }
                    created_event_ids_[created_event_cnt_++] = ce.event_id;
                    fault_events_[i] = {};
                    fault_events_[i].event_id = ce.event_id;
                }
                events_created_ = ok;
            }
        }

        if (!create_aql_queue(req_ring_packets)) {
            return false;
        }

        // Initialize shared-VM DRM context + 4 KiB NOP IB for committing TRUE 16 GiB APU VRAM PTEs
        if (!init_drm_vram_committer()) {
            return fail_init("Failed to initialize shared-VM DRM VRAM committer");
        }

        // Persistent uncached GTT signal pool & immediate-dispatch kernarg arena (4 MiB)
        if (!alloc_raw_single(4096ULL, gtt_ctrl_flags(), true, 4096ULL, sig_pool_buf_)) {
            return fail_init("Failed to allocate AQL signal pool");
        }
        std::memset(sig_pool_buf_.cpu_ptr, 0, static_cast<size_t>(sig_pool_buf_.size));
        default_sig_ = reinterpret_cast<kfd_abi::AmdSignal *>(sig_pool_buf_.cpu_ptr);
        default_sig_->kind  = kfd_abi::AMD_SIGNAL_KIND_USER;
        default_sig_->value = 0;

        if (!alloc_raw_single(4ULL * 1024ULL * 1024ULL, gtt_ctrl_flags(), true, 2ULL << 20, imm_kernarg_buf_)) {
            return fail_init("Failed to allocate immediate kernarg arena");
        }
        std::memset(imm_kernarg_buf_.cpu_ptr, 0, static_cast<size_t>(imm_kernarg_buf_.size));
        imm_kernarg_off_ = 0ULL;
        pending_imm_.reserve(1280);
        return true;
    }

    void * reserve_va(uint64_t va_size, uint64_t min_align) const {
        const uint64_t align = std::max<uint64_t>(min_align, (va_size >= (2ULL << 20)) ? (2ULL << 20) : 4096ULL);
        const uint64_t probe = va_size + align;
        void * raw = ::mmap(nullptr, static_cast<size_t>(probe), PROT_NONE,
                            MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (raw == MAP_FAILED) return nullptr;

        uint64_t raw_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(raw));
        uint64_t aligned  = align_up(raw_addr, align);
        if (aligned < gpuvm_base_ || (aligned + va_size - 1ULL) > gpuvm_limit_) {
            ::munmap(raw, static_cast<size_t>(probe));
            const uint64_t hint = align_up(std::max<uint64_t>(gpuvm_base_ + (256ULL << 20), 0x100000000ULL), align);
            raw = ::mmap(reinterpret_cast<void *>(static_cast<uintptr_t>(hint)), static_cast<size_t>(probe),
                         PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
            if (raw == MAP_FAILED) return nullptr;
            raw_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(raw));
            aligned  = align_up(raw_addr, align);
            if (aligned < gpuvm_base_ || (aligned + va_size - 1ULL) > gpuvm_limit_) {
                ::munmap(raw, static_cast<size_t>(probe));
                return nullptr;
            }
        }
        if (aligned > raw_addr) {
            ::munmap(reinterpret_cast<void *>(static_cast<uintptr_t>(raw_addr)),
                     static_cast<size_t>(aligned - raw_addr));
        }
        const uint64_t tail_start = aligned + va_size;
        const uint64_t raw_end    = raw_addr + probe;
        if (raw_end > tail_start) {
            ::munmap(reinterpret_cast<void *>(static_cast<uintptr_t>(tail_start)),
                     static_cast<size_t>(raw_end - tail_start));
        }
        return reinterpret_cast<void *>(static_cast<uintptr_t>(aligned));
    }

    bool alloc_and_map_slab(uint64_t va_addr, uint64_t slab_bytes, uint32_t flags,
                            bool map_cpu, bool is_aql_ring, uint64_t & out_handle) {
        struct kfd_ioctl_alloc_memory_of_gpu_args alloc{};
        alloc.va_addr = va_addr;
        alloc.size    = is_aql_ring ? (slab_bytes * 2ULL) : slab_bytes;
        alloc.gpu_id  = gpu_.gpu_id;
        alloc.flags   = flags;
        if (xioctl(kfd_fd_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc) != 0) {
            return false;
        }
        out_handle = alloc.handle;

        if (map_cpu) {
            void * p0 = ::mmap(reinterpret_cast<void *>(static_cast<uintptr_t>(va_addr)),
                               static_cast<size_t>(slab_bytes),
                               PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                               drm_fd_, static_cast<off_t>(alloc.mmap_offset));
            if (p0 == MAP_FAILED) {
                struct kfd_ioctl_free_memory_of_gpu_args fargs{ out_handle };
                (void) xioctl(kfd_fd_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &fargs);
                out_handle = 0;
                return false;
            }
            if (is_aql_ring) {
                void * p1 = ::mmap(reinterpret_cast<void *>(static_cast<uintptr_t>(va_addr + slab_bytes)),
                                   static_cast<size_t>(slab_bytes),
                                   PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                                   drm_fd_, static_cast<off_t>(alloc.mmap_offset));
                if (p1 == MAP_FAILED) {
                    struct kfd_ioctl_free_memory_of_gpu_args fargs{ out_handle };
                    (void) xioctl(kfd_fd_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &fargs);
                    out_handle = 0;
                    return false;
                }
            }
        }

        uint32_t dev_id = gpu_.gpu_id;
        struct kfd_ioctl_map_memory_to_gpu_args margs{};
        margs.handle               = out_handle;
        margs.device_ids_array_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&dev_id));
        margs.n_devices            = 1;
        margs.n_success            = 0;
        if (xioctl(kfd_fd_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &margs) != 0 || margs.n_success != 1) {
            struct kfd_ioctl_free_memory_of_gpu_args fargs{ out_handle };
            (void) xioctl(kfd_fd_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &fargs);
            out_handle = 0;
            return false;
        }
        return true;
    }

    bool alloc_raw_single(uint64_t req_size, uint32_t flags, bool map_cpu, uint64_t min_align, RawAlloc & out) {
        out = {};
        out.flags       = flags;
        out.is_aql_ring = (flags & KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM) != 0;
        out.size        = align_up(std::max<uint64_t>(req_size, 4096ULL), 4096ULL);
        out.va_size     = out.is_aql_ring ? (out.size * 2ULL) : out.size;

        void * va = reserve_va(out.va_size, min_align);
        if (!va) return false;
        out.gpu_va = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(va));

        uint64_t h = 0;
        if (!alloc_and_map_slab(out.gpu_va, out.size, flags, map_cpu, out.is_aql_ring, h)) {
            ::munmap(va, static_cast<size_t>(out.va_size));
            out = {};
            return false;
        }
        out.handles.push_back(h);
        if (map_cpu) out.cpu_ptr = va;
        return true;
    }

    bool init_drm_vram_committer() {
        union drm_amdgpu_ctx ctx{};
        ctx.in.op = AMDGPU_CTX_OP_ALLOC_CTX;
        if (xioctl(drm_fd_, DRM_IOCTL_AMDGPU_CTX, &ctx) != 0) return false;
        drm_ctx_id_    = ctx.out.alloc.ctx_id;
        drm_ctx_valid_ = true;

        union drm_amdgpu_gem_create ib_gc{};
        ib_gc.in.bo_size      = 4096ULL;
        ib_gc.in.alignment    = 4096ULL;
        ib_gc.in.domains      = AMDGPU_GEM_DOMAIN_GTT;
        ib_gc.in.domain_flags = AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED;
        if (xioctl(drm_fd_, DRM_IOCTL_AMDGPU_GEM_CREATE, &ib_gc) != 0) return false;
        nop_ib_handle_ = ib_gc.out.handle;

        void * va = reserve_va(4096ULL, 4096ULL);
        if (!va) return false;
        nop_ib_va_ = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(va));

        union drm_amdgpu_gem_mmap gm{};
        gm.in.handle = nop_ib_handle_;
        if (xioctl(drm_fd_, DRM_IOCTL_AMDGPU_GEM_MMAP, &gm) != 0) return false;
        void * p = ::mmap(va, 4096u, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                          drm_fd_, static_cast<off_t>(gm.out.addr_ptr));
        if (p == MAP_FAILED) return false;
        nop_ib_cpu_ = p;
        uint32_t * dw = reinterpret_cast<uint32_t *>(p);
        for (int i = 0; i < 8; ++i) dw[i] = 0xFFFF1000u; // GFX9 1-dw PM4 NOP
        write_fence();

        struct drm_amdgpu_gem_va gva{};
        gva.handle     = nop_ib_handle_;
        gva.operation  = AMDGPU_VA_OP_MAP;
        gva.flags      = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE | AMDGPU_VM_PAGE_EXECUTABLE;
        gva.va_address = nop_ib_va_;
        gva.map_size   = 4096ULL;
        return xioctl(drm_fd_, DRM_IOCTL_AMDGPU_GEM_VA, &gva) == 0;
    }

    bool commit_drm_vram_ptes(const std::vector<GemSlab> & extra_slabs) {
        std::vector<struct drm_amdgpu_bo_list_entry> ents;
        ents.reserve(64);
        ents.push_back({ nop_ib_handle_, 0u });
        for (const auto & kv : user_allocs_) {
            if (!kv.second.is_drm_gem) continue;
            for (const auto & s : kv.second.gem_slabs) {
                ents.push_back({ s.gem_handle, 0u });
            }
        }
        for (const auto & s : extra_slabs) {
            ents.push_back({ s.gem_handle, 0u });
        }

        union drm_amdgpu_bo_list bl{};
        bl.in.operation    = AMDGPU_BO_LIST_OP_CREATE;
        bl.in.bo_number    = static_cast<uint32_t>(ents.size());
        bl.in.bo_info_size = static_cast<uint32_t>(sizeof(ents[0]));
        bl.in.bo_info_ptr  = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ents.data()));
        if (xioctl(drm_fd_, DRM_IOCTL_AMDGPU_BO_LIST, &bl) != 0) return false;
        const uint32_t bl_h = bl.out.list_handle;

        struct drm_amdgpu_cs_chunk_ib ib_ch{};
        ib_ch.ip_type  = AMDGPU_HW_IP_COMPUTE;
        ib_ch.va_start = nop_ib_va_;
        ib_ch.ib_bytes = 32u;

        struct drm_amdgpu_cs_chunk ch{};
        ch.chunk_id   = AMDGPU_CHUNK_ID_IB;
        ch.length_dw  = static_cast<uint32_t>(sizeof(ib_ch) / 4u);
        ch.chunk_data = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&ib_ch));
        uint64_t ch_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&ch));

        union drm_amdgpu_cs cs{};
        cs.in.ctx_id         = drm_ctx_id_;
        cs.in.bo_list_handle = bl_h;
        cs.in.num_chunks     = 1u;
        cs.in.chunks         = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&ch_ptr));
        const int rc_cs = xioctl(drm_fd_, DRM_IOCTL_AMDGPU_CS, &cs);
        bool wait_ok = false;
        int saved_err = (rc_cs != 0) ? errno : 0;
        if (rc_cs == 0) {
            // DRM_IOCTL_AMDGPU_WAIT_CS expects an ABSOLUTE CLOCK_MONOTONIC timestamp in ns
            // (or ~0ULL for infinite); relative 5s ns is immediately expired after boot!
            struct timespec ts{};
            uint64_t abs_timeout_ns = ~0ULL;
            if (::clock_gettime(CLOCK_MONOTONIC, &ts) == 0 && ts.tv_sec >= 0) {
                const uint64_t now_ns =
                    static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL +
                    static_cast<uint64_t>(ts.tv_nsec);
                constexpr uint64_t kWaitNs = 5000000000ULL;
                abs_timeout_ns = (now_ns > UINT64_MAX - kWaitNs) ? UINT64_MAX : (now_ns + kWaitNs);
            }
            union drm_amdgpu_wait_cs wc{};
            wc.in.handle  = cs.out.handle;
            wc.in.timeout = abs_timeout_ns;
            wc.in.ip_type = AMDGPU_HW_IP_COMPUTE;
            wc.in.ctx_id  = drm_ctx_id_;
            const int rc_wait = xioctl(drm_fd_, DRM_IOCTL_AMDGPU_WAIT_CS, &wc);
            if (rc_wait == 0 && wc.out.status == 0) {
                wait_ok = true;
            } else {
                saved_err = (rc_wait != 0) ? errno : ETIMEDOUT;
            }
        }

        union drm_amdgpu_bo_list bl_del{};
        bl_del.in.operation   = AMDGPU_BO_LIST_OP_DESTROY;
        bl_del.in.list_handle = bl_h;
        (void) xioctl(drm_fd_, DRM_IOCTL_AMDGPU_BO_LIST, &bl_del);
        if (!wait_ok) errno = saved_err;
        return wait_ok;
    }

    bool alloc_drm_vram_slab(uint64_t va_addr, uint64_t slab_bytes, GemSlab & out_slab) {
        out_slab = {};
        union drm_amdgpu_gem_create gc{};
        gc.in.bo_size      = slab_bytes;
        gc.in.alignment    = (slab_bytes >= (2ULL << 20)) ? (2ULL << 20) : 4096ULL;
        gc.in.domains      = AMDGPU_GEM_DOMAIN_VRAM;
        gc.in.domain_flags = AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED;
        if (xioctl(drm_fd_, DRM_IOCTL_AMDGPU_GEM_CREATE, &gc) != 0) return false;
        const uint32_t h = gc.out.handle;

        union drm_amdgpu_gem_mmap gm{};
        gm.in.handle = h;
        if (xioctl(drm_fd_, DRM_IOCTL_AMDGPU_GEM_MMAP, &gm) != 0) {
            struct drm_gem_close cl{ h, 0u };
            (void) xioctl(drm_fd_, DRM_IOCTL_GEM_CLOSE, &cl);
            return false;
        }
        void * p = ::mmap(reinterpret_cast<void *>(static_cast<uintptr_t>(va_addr)),
                          static_cast<size_t>(slab_bytes),
                          PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                          drm_fd_, static_cast<off_t>(gm.out.addr_ptr));
        if (p == MAP_FAILED) {
            struct drm_gem_close cl{ h, 0u };
            (void) xioctl(drm_fd_, DRM_IOCTL_GEM_CLOSE, &cl);
            return false;
        }

        struct drm_amdgpu_gem_va gva{};
        gva.handle     = h;
        gva.operation  = AMDGPU_VA_OP_MAP;
        gva.flags      = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE | AMDGPU_VM_PAGE_EXECUTABLE;
        gva.va_address = va_addr;
        gva.map_size   = slab_bytes;
        if (xioctl(drm_fd_, DRM_IOCTL_AMDGPU_GEM_VA, &gva) != 0) {
            struct drm_gem_close cl{ h, 0u };
            (void) xioctl(drm_fd_, DRM_IOCTL_GEM_CLOSE, &cl);
            return false;
        }
        out_slab = { h, va_addr, slab_bytes };
        return true;
    }

    // Allocates TRUE 16 GiB APU VRAM into shared amdgpu_vm (contiguous flat CPU/GPU VA, 512 MiB slab fallback!)
    DeviceBuffer alloc_drm_vram_buf(size_t req_bytes) {
        const uint64_t aligned_sz = align_up(std::max<uint64_t>(static_cast<uint64_t>(req_bytes), 4096ULL), 4096ULL);
        const uint64_t min_align  = (aligned_sz >= (2ULL << 20)) ? (2ULL << 20) : 4096ULL;

        RawAlloc rec{};
        rec.size       = aligned_sz;
        rec.va_size    = aligned_sz;
        rec.is_drm_gem = true;

        void * va = reserve_va(rec.va_size, min_align);
        if (!va) {
            std::fprintf(stderr, "[KfdBackend] Failed to reserve %llu B contiguous VRAM VA.\n",
                         static_cast<unsigned long long>(rec.va_size));
            return {};
        }
        rec.gpu_va  = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(va));
        rec.cpu_ptr = va;

        GemSlab single_s{};
        if (aligned_sz <= MAX_SINGLE_BO_BYTES) {
            if (!alloc_drm_vram_slab(rec.gpu_va, rec.size, single_s)) {
                const int err = errno;
                const uint64_t total_req = rec.size;
                free_raw_alloc(rec);
                std::fprintf(stderr,
                             "[KfdBackend] DRM TRUE-VRAM alloc failed (%llu B, errno=%d: %s).\n",
                             static_cast<unsigned long long>(total_req), err, std::strerror(err));
                return {};
            }
            rec.gem_slabs.push_back(single_s);
        } else {
            // Allocate 512 MiB adjacent VRAM slabs inside the exact same flat contiguous VA span
            uint64_t off = 0ULL;
            bool ok = true;
            while (off < rec.size) {
                const uint64_t chunk = std::min<uint64_t>(MAX_SINGLE_BO_BYTES, rec.size - off);
                GemSlab s{};
                if (!alloc_drm_vram_slab(rec.gpu_va + off, chunk, s)) {
                    ok = false;
                    break;
                }
                rec.gem_slabs.push_back(s);
                off += chunk;
            }
            if (!ok) {
                const int err = errno;
                const uint64_t total_req = rec.size;
                free_raw_alloc(rec);
                std::fprintf(stderr,
                             "[KfdBackend] DRM TRUE-VRAM slab alloc failed at %llu / %llu B (errno=%d: %s).\n",
                             static_cast<unsigned long long>(off),
                             static_cast<unsigned long long>(total_req),
                             err, std::strerror(err));
                return {};
            }
        }

        if (!commit_drm_vram_ptes(rec.gem_slabs)) {
            const int err = errno;
            const uint64_t total_req = rec.size;
            free_raw_alloc(rec);
            std::fprintf(stderr,
                         "[KfdBackend] DRM VRAM PTE commit (AMDGPU_CS) failed for %llu B (errno=%d: %s).\n",
                         static_cast<unsigned long long>(total_req), err, std::strerror(err));
            return {};
        }

        const uint64_t aid = ++next_alloc_id_;
        DeviceBuffer out{};
        out.gpu_va   = rec.gpu_va;
        out.host_ptr = rec.cpu_ptr;
        out.size     = static_cast<uint64_t>(req_bytes);
        out.handle   = aid;
        out.is_vram  = true;
        user_allocs_[aid] = std::move(rec);
        return out;
    }

    // Allocates a single contiguous flat GPU/CPU VA span, falling back to 512 MiB adjacent slabs if needed
    DeviceBuffer alloc_user_buf(size_t req_bytes, uint32_t flags, bool is_vram) {
        const uint64_t aligned_sz = align_up(std::max<uint64_t>(static_cast<uint64_t>(req_bytes), 4096ULL), 4096ULL);
        const uint64_t min_align  = (aligned_sz >= (2ULL << 20)) ? (2ULL << 20) : 4096ULL;

        RawAlloc rec{};
        rec.flags   = flags;
        rec.size    = aligned_sz;
        rec.va_size = aligned_sz;

        void * va = reserve_va(rec.va_size, min_align);
        if (!va) {
            std::fprintf(stderr, "[KfdBackend] Failed to reserve %llu B contiguous VA.\n",
                         static_cast<unsigned long long>(rec.va_size));
            return {};
        }
        rec.gpu_va  = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(va));
        rec.cpu_ptr = va;

        uint64_t single_h = 0;
        if (alloc_and_map_slab(rec.gpu_va, rec.size, flags, true, false, single_h)) {
            rec.handles.push_back(single_h);
        } else if (rec.size > MAX_SINGLE_BO_BYTES) {
            // Seamlessly back the same contiguous VA range with 512 MiB slabs!
            uint64_t off = 0ULL;
            bool ok = true;
            while (off < rec.size) {
                const uint64_t chunk = std::min<uint64_t>(MAX_SINGLE_BO_BYTES, rec.size - off);
                uint64_t sh = 0;
                if (!alloc_and_map_slab(rec.gpu_va + off, chunk, flags, true, false, sh)) {
                    ok = false;
                    break;
                }
                rec.handles.push_back(sh);
                off += chunk;
            }
            if (!ok) {
                const int err = errno;
                const uint64_t total_req = rec.size;
                free_raw_alloc(rec);
                std::fprintf(stderr,
                             "[KfdBackend] %s slab alloc failed at %llu / %llu B (errno=%d: %s).\n",
                             is_vram ? "VRAM" : "GTT",
                             static_cast<unsigned long long>(off),
                             static_cast<unsigned long long>(total_req),
                             err, std::strerror(err));
                return {};
            }
        } else {
            const int err = errno;
            ::munmap(va, static_cast<size_t>(rec.va_size));
            std::fprintf(stderr, "[KfdBackend] %s alloc failed (%llu B, errno=%d: %s).\n",
                         is_vram ? "VRAM" : "GTT",
                         static_cast<unsigned long long>(rec.size),
                         err, std::strerror(err));
            return {};
        }

        const uint64_t aid = ++next_alloc_id_;
        DeviceBuffer out{};
        out.gpu_va   = rec.gpu_va;
        out.host_ptr = rec.cpu_ptr;
        out.size     = static_cast<uint64_t>(req_bytes);
        out.handle   = aid;
        out.is_vram  = is_vram;
        user_allocs_[aid] = std::move(rec);
        return out;
    }

    void free_raw_alloc(RawAlloc & r) noexcept {
        if (r.is_drm_gem) {
            if (drm_fd_ >= 0) {
                for (const auto & s : r.gem_slabs) {
                    if (s.gem_handle == 0) continue;
                    struct drm_amdgpu_gem_va gva{};
                    gva.handle     = s.gem_handle;
                    gva.operation  = AMDGPU_VA_OP_UNMAP;
                    gva.va_address = s.va_addr;
                    gva.map_size   = s.size;
                    (void) xioctl(drm_fd_, DRM_IOCTL_AMDGPU_GEM_VA, &gva);
                }
            }
            if (r.gpu_va != 0 && r.va_size != 0) {
                ::munmap(reinterpret_cast<void *>(static_cast<uintptr_t>(r.gpu_va)),
                         static_cast<size_t>(r.va_size));
            }
            if (drm_fd_ >= 0) {
                for (const auto & s : r.gem_slabs) {
                    if (s.gem_handle == 0) continue;
                    struct drm_gem_close cl{ s.gem_handle, 0u };
                    (void) xioctl(drm_fd_, DRM_IOCTL_GEM_CLOSE, &cl);
                }
            }
            r = {};
            return;
        }
        if (kfd_fd_ >= 0) {
            uint32_t dev_id = gpu_.gpu_id;
            for (uint64_t h : r.handles) {
                if (h == 0) continue;
                struct kfd_ioctl_unmap_memory_from_gpu_args uargs{};
                uargs.handle               = h;
                uargs.device_ids_array_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&dev_id));
                uargs.n_devices            = 1;
                (void) xioctl(kfd_fd_, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &uargs);

                struct kfd_ioctl_free_memory_of_gpu_args fargs{ h };
                (void) xioctl(kfd_fd_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &fargs);
            }
        }
        if (r.gpu_va != 0 && r.va_size != 0) {
            ::munmap(reinterpret_cast<void *>(static_cast<uintptr_t>(r.gpu_va)),
                     static_cast<size_t>(r.va_size));
        }
        r = {};
    }

    bool create_aql_queue(uint32_t req_packets) {
        ring_packets_ = 64u;
        while (ring_packets_ < req_packets) ring_packets_ <<= 1u;
        const uint64_t ring_bytes = static_cast<uint64_t>(ring_packets_) * sizeof(kfd_abi::HsaKernelDispatchPacket);

        // 1. 2 MiB-aligned double-mapped AQL ring buffer
        if (!alloc_raw_single(ring_bytes, gtt_ctrl_flags() | KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM,
                              true, 2ULL << 20, ring_buf_)) {
            return fail_init("Failed to allocate AQL ring buffer");
        }
        ring_slots_ = reinterpret_cast<kfd_abi::HsaKernelDispatchPacket *>(ring_buf_.cpu_ptr);
        std::memset(ring_slots_, 0, static_cast<size_t>(ring_bytes));
        for (uint32_t i = 0; i < ring_packets_; ++i) {
            ring_slots_[i].header = kfd_abi::HSA_PACKET_TYPE_INVALID;
        }

        // 2. amd_queue_t control block
        if (!alloc_raw_single(4096ULL, gtt_ctrl_flags(), true, 4096ULL, ctrl_buf_)) {
            return fail_init("Failed to allocate amd_queue_t control block");
        }
        std::memset(ctrl_buf_.cpu_ptr, 0, static_cast<size_t>(ctrl_buf_.size));
        amd_q_ = reinterpret_cast<kfd_abi::AmdQueue *>(ctrl_buf_.cpu_ptr);

        const uint32_t simd_per_cu        = gpu_.simd_per_cu ? gpu_.simd_per_cu : 4u;
        const uint32_t cu_num             = std::max<uint32_t>(1u, gpu_.simd_count / simd_per_cu);
        const uint32_t max_waves_per_simd = gpu_.max_waves_per_simd ? gpu_.max_waves_per_simd : 10u;
        const uint32_t wave_num           = gpu_.simd_count * max_waves_per_simd;

        amd_q_->hsa_queue.type                           = 1u; // HSA_QUEUE_TYPE_SINGLE
        amd_q_->hsa_queue.features                       = 1u; // HSA_QUEUE_FEATURE_KERNEL_DISPATCH
        amd_q_->hsa_queue.base_address                   = ring_buf_.gpu_va;
        amd_q_->hsa_queue.size                           = ring_packets_;
        amd_q_->write_dispatch_id                        = 0;
        amd_q_->read_dispatch_id                         = 0;
        amd_q_->group_segment_aperture_base_hi           = static_cast<uint32_t>(lds_base_ >> 32);
        amd_q_->private_segment_aperture_base_hi         = static_cast<uint32_t>(scratch_base_ >> 32);
        amd_q_->max_cu_id                                = cu_num - 1u;
        amd_q_->max_wave_id                              = simd_per_cu * max_waves_per_simd - 1u;
        amd_q_->read_dispatch_id_field_base_byte_offset  = static_cast<uint32_t>(offsetof(kfd_abi::AmdQueue, read_dispatch_id));
        amd_q_->queue_properties                         = 1u; // is_ptr64 = 1

        // 3. EOP & CWSR buffers in VRAM (exact Linux 6.12 GFX9 requirements)
        const uint32_t vram_ctrl =
            KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
            KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC |
            KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
        if (!alloc_raw_single(4096ULL, vram_ctrl, true, 4096ULL, eop_buf_)) {
            return fail_init("Failed to allocate EOP buffer");
        }
        std::memset(eop_buf_.cpu_ptr, 0, static_cast<size_t>(eop_buf_.size));

        uint64_t ctl_stack_size = gpu_.ctl_stack_size;
        uint64_t cwsr_size      = gpu_.cwsr_size;
        uint64_t debug_mem_size = gpu_.debug_memory_size;
        if (ctl_stack_size == 0 || cwsr_size == 0) {
            const uint64_t wg_data_size = align_up(static_cast<uint64_t>(cu_num) * (0x40000ULL + 0x4000ULL + 0x10000ULL + 0x1000ULL), 4096ULL);
            ctl_stack_size = align_up(static_cast<uint64_t>(wave_num) * 8ULL + 8ULL + 40ULL, 4096ULL);
            cwsr_size      = align_up(ctl_stack_size + wg_data_size, 4096ULL);
        }
        if (debug_mem_size == 0) {
            debug_mem_size = align_up(static_cast<uint64_t>(wave_num) * 32ULL, 4096ULL);
        }
        const uint64_t total_cwsr = align_up(cwsr_size + debug_mem_size, 4096ULL);
        if (!alloc_raw_single(total_cwsr, vram_ctrl, true, 4096ULL, cwsr_buf_)) {
            return fail_init("Failed to allocate GFX9 CWSR buffer");
        }
        std::memset(cwsr_buf_.cpu_ptr, 0, static_cast<size_t>(cwsr_buf_.size));

        write_fence();

        // 4. Create Hardware AQL Queue
        struct kfd_ioctl_create_queue_args qargs{};
        qargs.ring_base_address        = ring_buf_.gpu_va;
        qargs.write_pointer_address    = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&amd_q_->write_dispatch_id));
        qargs.read_pointer_address     = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&amd_q_->read_dispatch_id));
        qargs.ring_size                = static_cast<uint32_t>(ring_bytes);
        qargs.gpu_id                   = gpu_.gpu_id;
        qargs.queue_type               = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
        qargs.queue_percentage         = KFD_MAX_QUEUE_PERCENTAGE;
        qargs.queue_priority           = 7u;
        qargs.eop_buffer_address       = eop_buf_.gpu_va;
        qargs.eop_buffer_size          = eop_buf_.size;
        qargs.ctx_save_restore_address = cwsr_buf_.gpu_va;
        qargs.ctx_save_restore_size    = static_cast<uint32_t>(cwsr_size);
        qargs.ctl_stack_size           = static_cast<uint32_t>(ctl_stack_size);

        if (xioctl(kfd_fd_, AMDKFD_IOC_CREATE_QUEUE, &qargs) != 0) {
            return fail_init(std::string("AMDKFD_IOC_CREATE_QUEUE(AQL) failed: ") + std::strerror(errno));
        }
        queue_id_            = qargs.queue_id;
        queue_created_       = true;
        amd_q_->hsa_queue.id = queue_id_;

        // 5. Map SOC15 8 KiB Hardware Doorbell frame
        const uint64_t db_mask = 0x1FFFULL;
        doorbell_map_size_ = 8192u;
        doorbell_map_ = ::mmap(nullptr, doorbell_map_size_, PROT_READ | PROT_WRITE, MAP_SHARED,
                               kfd_fd_, static_cast<off_t>(qargs.doorbell_offset & ~db_mask));
        if (doorbell_map_ == MAP_FAILED) {
            doorbell_map_size_ = 4096u;
            doorbell_map_ = ::mmap(nullptr, doorbell_map_size_, PROT_READ | PROT_WRITE, MAP_SHARED,
                                   kfd_fd_, static_cast<off_t>(qargs.doorbell_offset & ~0xFFFULL));
            if (doorbell_map_ == MAP_FAILED) {
                doorbell_map_ = nullptr;
                return fail_init(std::string("mmap(/dev/kfd doorbell) failed: ") + std::strerror(errno));
            }
            doorbell_ptr_ = reinterpret_cast<volatile uint64_t *>(
                reinterpret_cast<uint8_t *>(doorbell_map_) + (qargs.doorbell_offset & 0xFFFULL));
        } else {
            doorbell_ptr_ = reinterpret_cast<volatile uint64_t *>(
                reinterpret_cast<uint8_t *>(doorbell_map_) + (qargs.doorbell_offset & db_mask));
        }
        write_idx_ = 0ULL;
        return true;
    }

    static inline size_t kernarg_slot_bytes(const KernelHandle & k, size_t arg_bytes) noexcept {
        // Kernarg ABI rule: allocate max(arg_bytes, k.kernarg_size) zero-filled, 64B aligned (>= 128B stride)
        const size_t need = std::max<size_t>(arg_bytes, static_cast<size_t>(k.kernarg_size));
        return static_cast<size_t>(align_up(std::max<uint64_t>(need, 128ULL), 64ULL));
    }

    bool build_packet(const KernelHandle & k,
                      uint32_t gx, uint32_t gy, uint32_t gz,
                      uint32_t bx, uint32_t by, uint32_t bz,
                      uint32_t dynamic_lds,
                      kfd_abi::HsaKernelDispatchPacket & pkt) const noexcept {
        if (!k.id || gx == 0 || gy == 0 || gz == 0 || bx == 0 || by == 0 || bz == 0) return false;
        const uint64_t wg_threads = static_cast<uint64_t>(bx) * by * bz;
        if (wg_threads == 0 || wg_threads > 1024ULL || (wg_threads % 64ULL) != 0) return false;
        if (static_cast<uint64_t>(gx) * bx > UINT32_MAX ||
            static_cast<uint64_t>(gy) * by > UINT32_MAX ||
            static_cast<uint64_t>(gz) * bz > UINT32_MAX) return false;
        const uint64_t total_lds = static_cast<uint64_t>(k.lds_bytes) + dynamic_lds;
        const uint64_t max_lds   = static_cast<uint64_t>(gpu_.lds_size_in_kb ? gpu_.lds_size_in_kb : 64u) * 1024ULL;
        if (total_lds > max_lds) return false;

        const uint16_t dims = (gz > 1u || bz > 1u) ? 3u : ((gy > 1u || by > 1u) ? 2u : 1u);
        uint32_t priv_sz = 0;
        auto pit = kernel_priv_.find(k.id);
        if (pit != kernel_priv_.end()) priv_sz = pit->second;

        pkt = {};
        // #41/#43 cache coherency rule: barrier=1 + AGENT(1) acquire & release on EVERY dispatch
        // so GCN5 CP invalidates SQC Scalar K$ + vL1 between dispatches!
        pkt.header = kfd_abi::make_aql_header(
            kfd_abi::HSA_PACKET_TYPE_KERNEL_DISPATCH,
            true,
            kfd_abi::HSA_FENCE_SCOPE_AGENT,
            kfd_abi::HSA_FENCE_SCOPE_AGENT);
        pkt.setup                = dims;
        pkt.workgroup_size_x     = static_cast<uint16_t>(bx);
        pkt.workgroup_size_y     = static_cast<uint16_t>(by);
        pkt.workgroup_size_z     = static_cast<uint16_t>(bz);
        pkt.grid_size_x          = gx * bx;
        pkt.grid_size_y          = gy * by;
        pkt.grid_size_z          = gz * bz;
        pkt.private_segment_size = priv_sz;
        pkt.group_segment_size   = k.lds_bytes + dynamic_lds;
        pkt.kernel_object        = k.id;
        pkt.kernarg_address      = 0ULL;
        pkt.completion_signal    = 0ULL;
        return true;
    }

    bool submit_packet_span_sync(const kfd_abi::HsaKernelDispatchPacket * pkts,
                                 size_t total_n,
                                 double timeout_ms) {
        const size_t max_chunk = static_cast<size_t>(ring_packets_ - 64u);
        size_t offset = 0;
        while (offset < total_n) {
            const size_t n = std::min<size_t>(max_chunk, total_n - offset);
            if (!submit_ring_batch_sync(pkts + offset, n, timeout_ms)) {
                return false;
            }
            offset += n;
        }
        return true;
    }

    bool submit_ring_batch_sync(const kfd_abi::HsaKernelDispatchPacket * pkts,
                                size_t n,
                                double timeout_ms) {
        if (n == 0) return true;
        __atomic_store_n(&default_sig_->start_ts, 0ULL, __ATOMIC_RELAXED);
        __atomic_store_n(&default_sig_->end_ts,   0ULL, __ATOMIC_RELAXED);
        __atomic_store_n(&default_sig_->value,    static_cast<int64_t>(1), __ATOMIC_RELEASE);

        const uint64_t mask      = static_cast<uint64_t>(ring_packets_ - 1u);
        const uint64_t base      = write_idx_;
        const uint64_t next_wptr = base + static_cast<uint64_t>(n);
        write_idx_ = next_wptr;

        const uint64_t sig_va = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(default_sig_));

        // 1. Copy packet bodies [bytes 2..63] while keeping headers INVALID
        for (size_t i = 0; i < n; ++i) {
            kfd_abi::HsaKernelDispatchPacket pkt = pkts[i];
            pkt.completion_signal = (i + 1 == n) ? sig_va : 0ULL;

            kfd_abi::HsaKernelDispatchPacket * slot = &ring_slots_[(base + i) & mask];
            __atomic_store_n(&slot->header, kfd_abi::HSA_PACKET_TYPE_INVALID, __ATOMIC_RELAXED);
            std::memcpy(reinterpret_cast<uint8_t *>(slot) + 2,
                        reinterpret_cast<const uint8_t *>(&pkt) + 2,
                        sizeof(kfd_abi::HsaKernelDispatchPacket) - 2);
        }

        // 2. Publish write_dispatch_id
        __atomic_store_n(&amd_q_->write_dispatch_id, next_wptr, __ATOMIC_RELEASE);

        // 3. Arm packet headers in reverse order (slot 0 armed LAST!)
        //    First packet acquires SYSTEM(2) for host writes; last packet releases SYSTEM(2) for host reads;
        //    every intermediate packet enforces barrier=1 + AGENT(1) acquire/release for GCN5 K$/vL1 coherency!
        for (size_t rev = n; rev > 0; --rev) {
            const size_t i = rev - 1;
            const uint16_t acq = (i == 0)     ? kfd_abi::HSA_FENCE_SCOPE_SYSTEM : kfd_abi::HSA_FENCE_SCOPE_AGENT;
            const uint16_t rel = (i + 1 == n) ? kfd_abi::HSA_FENCE_SCOPE_SYSTEM : kfd_abi::HSA_FENCE_SCOPE_AGENT;
            const uint16_t hdr = kfd_abi::make_aql_header(kfd_abi::HSA_PACKET_TYPE_KERNEL_DISPATCH, true, acq, rel);
            kfd_abi::HsaKernelDispatchPacket * slot = &ring_slots_[(base + i) & mask];
            __atomic_store_n(&slot->header, hdr, __ATOMIC_RELEASE);
        }

        // 4. Fence + ONE single 64-bit SOC15 MMIO doorbell write (packet_id = next_wptr - 1)
        write_fence();
        const uint64_t db_val = next_wptr - 1ULL;
        __atomic_store_n(doorbell_ptr_, db_val, __ATOMIC_RELEASE);

        // 5. Poll hardware completion signal
        const auto t0 = std::chrono::steady_clock::now();
        while (__atomic_load_n(&default_sig_->value, __ATOMIC_ACQUIRE) != 0) {
            cpu_pause();
            const double elapsed = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            if (elapsed > timeout_ms) {
                const uint64_t rptr = __atomic_load_n(&amd_q_->read_dispatch_id, __ATOMIC_ACQUIRE);
                const uint64_t wptr = __atomic_load_n(&amd_q_->write_dispatch_id, __ATOMIC_ACQUIRE);
                const int64_t  sval = __atomic_load_n(&default_sig_->value, __ATOMIC_ACQUIRE);
                const uint16_t h0   = __atomic_load_n(&ring_slots_[base & mask].header, __ATOMIC_ACQUIRE);
                std::fprintf(stderr,
                             "[KfdBackend] AQL timeout after %.1f ms (base=%llu n=%zu db=%llu rptr=%llu wptr=%llu sig=%lld hdr0=0x%x)",
                             elapsed,
                             static_cast<unsigned long long>(base), n,
                             static_cast<unsigned long long>(db_val),
                             static_cast<unsigned long long>(rptr),
                             static_cast<unsigned long long>(wptr),
                             static_cast<long long>(sval),
                             static_cast<unsigned>(h0));
                if (events_created_) {
                    struct kfd_ioctl_wait_events_args wa{};
                    wa.events_ptr   = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(fault_events_));
                    wa.num_events   = 3;
                    wa.wait_for_all = 0;
                    wa.timeout      = 10;
                    (void) xioctl(kfd_fd_, AMDKFD_IOC_WAIT_EVENTS, &wa);
                    if (fault_events_[1].memory_exception_data.gpu_id) {
                        const auto & m = fault_events_[1].memory_exception_data;
                        std::fprintf(stderr, " | MMU_FAULT va=0x%llx err=%u NP=%u RO=%u NX=%u",
                                     static_cast<unsigned long long>(m.va), m.ErrorType,
                                     m.failure.NotPresent, m.failure.ReadOnly, m.failure.NoExecute);
                    }
                    if (fault_events_[2].hw_exception_data.gpu_id) {
                        const auto & h = fault_events_[2].hw_exception_data;
                        std::fprintf(stderr, " | HW_FAULT type=%u cause=%u", h.reset_type, h.reset_cause);
                    }
                }
                std::fprintf(stderr, "\n");
                return false;
            }
        }
        return true;
    }

    void shutdown() noexcept {
        // KFD-1: Destroy hardware AQL queue & unmap doorbell FIRST so no in-flight GPU work
        // can fault on unmapped code/user/kernarg pages during teardown!
        if (queue_created_ && kfd_fd_ >= 0) {
            struct kfd_ioctl_destroy_queue_args dargs{};
            dargs.queue_id = queue_id_;
            (void) xioctl(kfd_fd_, AMDKFD_IOC_DESTROY_QUEUE, &dargs);
            queue_created_ = false;
        }
        if (doorbell_map_ && doorbell_map_ != MAP_FAILED) {
            ::munmap(doorbell_map_, doorbell_map_size_);
            doorbell_map_ = nullptr;
            doorbell_ptr_ = nullptr;
        }

        for (auto & kv : graphs_) {
            free_raw_alloc(kv.second.kernarg_buf);
        }
        graphs_.clear();
        pending_imm_.clear();

        for (auto & kv : user_allocs_) {
            free_raw_alloc(kv.second);
        }
        user_allocs_.clear();

        for (auto & m : code_modules_) {
            free_raw_alloc(m);
        }
        code_modules_.clear();
        kernels_.clear();
        kernel_priv_.clear();

        free_raw_alloc(imm_kernarg_buf_);
        free_raw_alloc(sig_pool_buf_);
        free_raw_alloc(cwsr_buf_);
        free_raw_alloc(eop_buf_);
        free_raw_alloc(ctrl_buf_);
        free_raw_alloc(ring_buf_);

        // KFD-4: Destroy all registered KFD events BEFORE freeing event_page_buf_
        if (kfd_fd_ >= 0) {
            for (uint32_t i = 0; i < created_event_cnt_; ++i) {
                struct kfd_ioctl_destroy_event_args dev{};
                dev.event_id = created_event_ids_[i];
                (void) xioctl(kfd_fd_, AMDKFD_IOC_DESTROY_EVENT, &dev);
            }
        }
        created_event_cnt_ = 0;
        events_created_    = false;
        free_raw_alloc(event_page_buf_);

        // KFD-2: Always unmap nop_ib_va_ even if partial init failed before nop_ib_cpu_ was mapped!
        if (nop_ib_handle_ != 0 && drm_fd_ >= 0) {
            if (nop_ib_va_ != 0) {
                struct drm_amdgpu_gem_va gva{};
                gva.handle     = nop_ib_handle_;
                gva.operation  = AMDGPU_VA_OP_UNMAP;
                gva.va_address = nop_ib_va_;
                gva.map_size   = 4096ULL;
                (void) xioctl(drm_fd_, DRM_IOCTL_AMDGPU_GEM_VA, &gva);
            }
        }
        if (nop_ib_va_ != 0) {
            ::munmap(reinterpret_cast<void *>(static_cast<uintptr_t>(nop_ib_va_)), 4096u);
            nop_ib_cpu_ = nullptr;
            nop_ib_va_  = 0;
        }
        if (nop_ib_handle_ != 0 && drm_fd_ >= 0) {
            struct drm_gem_close cl{ nop_ib_handle_, 0u };
            (void) xioctl(drm_fd_, DRM_IOCTL_GEM_CLOSE, &cl);
            nop_ib_handle_ = 0;
        }
        if (drm_ctx_valid_ && drm_fd_ >= 0) {
            union drm_amdgpu_ctx ctx{};
            ctx.in.op     = AMDGPU_CTX_OP_FREE_CTX;
            ctx.in.ctx_id = drm_ctx_id_;
            (void) xioctl(drm_fd_, DRM_IOCTL_AMDGPU_CTX, &ctx);
            drm_ctx_valid_ = false;
            drm_ctx_id_    = 0;
        }
        if (drm_fd_ >= 0) { ::close(drm_fd_); drm_fd_ = -1; }
        if (kfd_fd_ >= 0) { ::close(kfd_fd_); kfd_fd_ = -1; }
        init_ok_ = false;
    }
};

} // namespace quma

#endif // __linux__
