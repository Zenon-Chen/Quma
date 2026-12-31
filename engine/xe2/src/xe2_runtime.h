#pragma once
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-Xe2 -- Zero-Dependency Intel Xe2-LPG Runtime (OpenCL.dll IGC JIT -> ZEBin ELF
//            .ze_info v1.73 Zero-Spill Gate -> ze_loader.dll Reusable IN_ORDER CmdLists)
//   - ZERO external SDKs, headers, or BLAS/oneDNN libraries
//   - Loads ONLY Windows System32 ze_loader.dll (+ lazy OpenCL.dll on cache miss)
//   - Dual-module GRF split: mod_128grf (-cl-std=CL3.0 -cl-mad-enable) and
//     mod_256grf (-cl-std=CL3.0 -cl-intel-256-GRF-per-thread -cl-mad-enable)
//   - Hard <= 12.0 GiB USM Device VRAM guard via Xe2VramTracker
//   - 16 immutable closed IN_ORDER (0x8) zeCommandLists + fence-synced Xe2StepMeta
//   - 19.2 MHz L0 hardware timestamp X-Ray profiler

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "quma_xe2_types.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cctype>
#include <string>
#include <vector>
#include <unordered_map>
#include <utility>
#include <algorithm>

// ============================================================================
// 1. Minimal Level Zero 1.18 C ABI (Verified Exact vs oneapi-src/level-zero ze_api.h)
// ============================================================================
#define XE2_ZE_APICALL __stdcall

typedef int32_t  ze_result_t;
typedef uint32_t ze_init_flags_t;
typedef uint32_t ze_structure_type_t;
typedef uint32_t ze_device_type_t;
typedef uint32_t ze_device_property_flags_t;
typedef uint32_t ze_command_queue_group_property_flags_t;
typedef uint32_t ze_context_flags_t;
typedef uint32_t ze_command_queue_flags_t;
typedef uint32_t ze_command_queue_mode_t;
typedef uint32_t ze_command_queue_priority_t;
typedef uint32_t ze_command_list_flags_t;
typedef uint32_t ze_device_mem_alloc_flags_t;
typedef uint32_t ze_host_mem_alloc_flags_t;
typedef uint32_t ze_fence_flags_t;
typedef uint32_t ze_event_pool_flags_t;
typedef uint32_t ze_event_scope_flags_t;
typedef uint32_t ze_module_format_t;
typedef uint32_t ze_kernel_flags_t;

typedef struct _ze_driver_handle_t        * ze_driver_handle_t;
typedef struct _ze_device_handle_t        * ze_device_handle_t;
typedef struct _ze_context_handle_t       * ze_context_handle_t;
typedef struct _ze_command_queue_handle_t * ze_command_queue_handle_t;
typedef struct _ze_command_list_handle_t  * ze_command_list_handle_t;
typedef struct _ze_fence_handle_t         * ze_fence_handle_t;
typedef struct _ze_event_pool_handle_t    * ze_event_pool_handle_t;
typedef struct _ze_event_handle_t         * ze_event_handle_t;
typedef struct _ze_module_handle_t        * ze_module_handle_t;
typedef struct _ze_module_build_log_t     * ze_module_build_log_handle_t;
typedef struct _ze_kernel_handle_t        * ze_kernel_handle_t;

static constexpr ze_result_t ZE_RESULT_SUCCESS   = 0;
static constexpr ze_result_t ZE_RESULT_NOT_READY = 1;

static constexpr ze_structure_type_t ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES              = 0x1;
static constexpr ze_structure_type_t ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES = 0x6;
static constexpr ze_structure_type_t ZE_STRUCTURE_TYPE_CONTEXT_DESC                   = 0xd;
static constexpr ze_structure_type_t ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC             = 0xe;
static constexpr ze_structure_type_t ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC              = 0xf;
static constexpr ze_structure_type_t ZE_STRUCTURE_TYPE_EVENT_POOL_DESC                = 0x10;
static constexpr ze_structure_type_t ZE_STRUCTURE_TYPE_EVENT_DESC                     = 0x11;
static constexpr ze_structure_type_t ZE_STRUCTURE_TYPE_FENCE_DESC                     = 0x12;
static constexpr ze_structure_type_t ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC          = 0x15;
static constexpr ze_structure_type_t ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC            = 0x16;
static constexpr ze_structure_type_t ZE_STRUCTURE_TYPE_MODULE_DESC                    = 0x1b;
static constexpr ze_structure_type_t ZE_STRUCTURE_TYPE_KERNEL_DESC                    = 0x1d;
static constexpr ze_structure_type_t ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES              = 0x1e;
static constexpr ze_structure_type_t ZE_STRUCTURE_TYPE_DEVICE_IP_VERSION_EXT          = 0x1000f;
static constexpr ze_structure_type_t ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2          = 0x00020006;

static constexpr ze_device_type_t    ZE_DEVICE_TYPE_GPU = 1;

// CRITICAL (#182 verified): ZE_COMMAND_LIST_FLAG_IN_ORDER is 0x8 (1<<3), NEVER 0x4 (EXPLICIT_ONLY)!
static constexpr ze_command_list_flags_t ZE_COMMAND_LIST_FLAG_RELAXED_ORDERING    = 1u << 0;
static constexpr ze_command_list_flags_t ZE_COMMAND_LIST_FLAG_MAXIMIZE_THROUGHPUT = 1u << 1;
static constexpr ze_command_list_flags_t ZE_COMMAND_LIST_FLAG_EXPLICIT_ONLY       = 1u << 2;
static constexpr ze_command_list_flags_t ZE_COMMAND_LIST_FLAG_IN_ORDER            = 1u << 3;

static constexpr ze_command_queue_group_property_flags_t ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE = 1u << 0;
static constexpr ze_command_queue_group_property_flags_t ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY    = 1u << 1;

static constexpr ze_command_queue_mode_t     ZE_COMMAND_QUEUE_MODE_DEFAULT      = 0;
static constexpr ze_command_queue_mode_t     ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS = 2;
static constexpr ze_command_queue_priority_t ZE_COMMAND_QUEUE_PRIORITY_NORMAL   = 0;

static constexpr ze_device_mem_alloc_flags_t ZE_DEVICE_MEM_ALLOC_FLAG_BIAS_CACHED = 1u << 0;
static constexpr ze_host_mem_alloc_flags_t   ZE_HOST_MEM_ALLOC_FLAG_BIAS_CACHED   = 1u << 0;

static constexpr ze_event_pool_flags_t  ZE_EVENT_POOL_FLAG_HOST_VISIBLE     = 1u << 0;
static constexpr ze_event_pool_flags_t  ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP = 1u << 2; // 0x4
static constexpr ze_event_scope_flags_t ZE_EVENT_SCOPE_FLAG_DEVICE          = 1u << 1;
static constexpr ze_event_scope_flags_t ZE_EVENT_SCOPE_FLAG_HOST            = 1u << 2;

// CRITICAL (official ze_api.h): SPIRV = 0, NATIVE (ZEBin ELF) = 1!
static constexpr ze_module_format_t ZE_MODULE_FORMAT_IL_SPIRV = 0;
static constexpr ze_module_format_t ZE_MODULE_FORMAT_NATIVE   = 1;

struct ze_driver_uuid_t { uint8_t id[16]; };
struct ze_device_uuid_t { uint8_t id[16]; };
struct ze_kernel_uuid_t { uint8_t kid[16]; uint8_t mid[16]; };

struct ze_driver_properties_t {
    ze_structure_type_t stype;
    void              * pNext;
    ze_driver_uuid_t    uuid;
    uint32_t            driverVersion;
};

struct ze_device_ip_version_ext_t {
    ze_structure_type_t stype;
    const void        * pNext;
    uint32_t            ipVersion;
};

struct ze_device_properties_t {
    ze_structure_type_t        stype;
    void                     * pNext;
    ze_device_type_t           type;
    uint32_t                   vendorId;
    uint32_t                   deviceId;
    ze_device_property_flags_t flags;
    uint32_t                   subdeviceId;
    uint32_t                   coreClockRate;
    uint64_t                   maxMemAllocSize;
    uint32_t                   maxHardwareContexts;
    uint32_t                   maxCommandQueuePriority;
    uint32_t                   numThreadsPerEU;
    uint32_t                   physicalEUSimdWidth;
    uint32_t                   numEUsPerSubslice;
    uint32_t                   numSubslicesPerSlice;
    uint32_t                   numSlices;
    uint64_t                   timerResolution;          // Hz when stype == DEVICE_PROPERTIES_1_2!
    uint32_t                   timestampValidBits;
    uint32_t                   kernelTimestampValidBits;
    ze_device_uuid_t           uuid;
    char                       name[256];
};

struct ze_command_queue_group_properties_t {
    ze_structure_type_t                     stype;
    void                                  * pNext;
    ze_command_queue_group_property_flags_t flags;
    size_t                                  maxMemoryFillPatternSize;
    uint32_t                                numQueues;
};

struct ze_context_desc_t {
    ze_structure_type_t stype;
    const void        * pNext;
    ze_context_flags_t  flags;
};

struct ze_command_queue_desc_t {
    ze_structure_type_t         stype;
    const void                * pNext;
    uint32_t                    ordinal;
    uint32_t                    index;
    ze_command_queue_flags_t    flags;
    ze_command_queue_mode_t     mode;
    ze_command_queue_priority_t priority;
};

struct ze_command_list_desc_t {
    ze_structure_type_t     stype;
    const void            * pNext;
    uint32_t                commandQueueGroupOrdinal;
    ze_command_list_flags_t flags;
};

struct ze_device_mem_alloc_desc_t {
    ze_structure_type_t         stype;
    const void                * pNext;
    ze_device_mem_alloc_flags_t flags;
    uint32_t                    ordinal;
};

struct ze_host_mem_alloc_desc_t {
    ze_structure_type_t       stype;
    const void              * pNext;
    ze_host_mem_alloc_flags_t flags;
};

struct ze_fence_desc_t {
    ze_structure_type_t stype;
    const void        * pNext;
    ze_fence_flags_t    flags;
};

struct ze_event_pool_desc_t {
    ze_structure_type_t   stype;
    const void          * pNext;
    ze_event_pool_flags_t flags;
    uint32_t              count;
};

struct ze_event_desc_t {
    ze_structure_type_t    stype;
    const void           * pNext;
    uint32_t               index;
    ze_event_scope_flags_t signal;
    ze_event_scope_flags_t wait;
};

struct ze_module_constants_t {
    uint32_t          numConstants;
    const uint32_t  * pConstantIds;
    const void     ** pConstantValues;
};

struct ze_module_desc_t {
    ze_structure_type_t           stype;
    const void                  * pNext;
    ze_module_format_t            format;
    size_t                        inputSize;
    const uint8_t               * pInputModule;
    const char                  * pBuildFlags;
    const ze_module_constants_t * pConstants;
};

struct ze_kernel_desc_t {
    ze_structure_type_t stype;
    const void        * pNext;
    ze_kernel_flags_t   flags;
    const char        * pKernelName;
};

struct ze_kernel_properties_t {
    ze_structure_type_t stype;
    void              * pNext;
    uint32_t            numKernelArgs;
    uint32_t            requiredGroupSizeX;
    uint32_t            requiredGroupSizeY;
    uint32_t            requiredGroupSizeZ;
    uint32_t            requiredNumSubGroups;
    uint32_t            requiredSubgroupSize;
    uint32_t            maxSubgroupSize;
    uint32_t            maxNumSubgroups;
    uint32_t            localMemSize;
    uint32_t            privateMemSize;
    uint32_t            spillMemSize;
    ze_kernel_uuid_t    uuid;
};

struct ze_kernel_timestamp_data_t {
    uint64_t kernelStart;
    uint64_t kernelEnd;
};

struct ze_kernel_timestamp_result_t {
    ze_kernel_timestamp_data_t global;
    ze_kernel_timestamp_data_t context;
};

struct ze_group_count_t {
    uint32_t groupCountX;
    uint32_t groupCountY;
    uint32_t groupCountZ;
};

// ============================================================================
// 2. Minimal OpenCL 3.0 C ABI (Lazy-Loaded ONLY on ZEBin Disk Cache Miss!)
// ============================================================================
#define XE2_CL_APICALL __stdcall

typedef int32_t  cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef uint64_t cl_device_type;
typedef struct _cl_platform_id * cl_platform_id;
typedef struct _cl_device_id   * cl_device_id;
typedef struct _cl_context     * cl_context;
typedef struct _cl_program     * cl_program;
typedef struct _cl_kernel      * cl_kernel;

static constexpr cl_int         CL_SUCCESS                     = 0;
static constexpr cl_uint        CL_PLATFORM_NAME               = 0x0902;
static constexpr cl_device_type CL_DEVICE_TYPE_GPU             = 1ULL << 2;
static constexpr cl_uint        CL_DEVICE_VENDOR_ID            = 0x1001;
static constexpr cl_uint        CL_DEVICE_NAME                 = 0x102B;
static constexpr cl_uint        CL_DRIVER_VERSION              = 0x102D;
static constexpr cl_uint        CL_PROGRAM_BINARY_SIZES        = 0x1165;
static constexpr cl_uint        CL_PROGRAM_BINARIES            = 0x1166;
static constexpr cl_uint        CL_PROGRAM_BUILD_LOG           = 0x1183;
static constexpr cl_uint        CL_KERNEL_SPILL_MEM_SIZE_INTEL = 0x4109;

// ============================================================================
// 3. Built-In Zero-Dependency SHA-256 (FIPS 180-4) for ZEBin Disk Cache Keys
// ============================================================================
struct Xe2Sha256 {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint64_t total_bits = 0;
    uint8_t  buf[64]    = {};
    size_t   buf_len    = 0;

    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

    void compress(const uint8_t block[64]) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = ((uint32_t) block[i * 4 + 0] << 24) |
                   ((uint32_t) block[i * 4 + 1] << 16) |
                   ((uint32_t) block[i * 4 + 2] <<  8) |
                   ((uint32_t) block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1   = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch   = (e & f) ^ ((~e) & g);
            uint32_t t1   = hh + S1 + ch + K[i] + w[i];
            uint32_t S0   = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj  = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2   = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const void * data, size_t len) {
        const uint8_t * p = (const uint8_t *) data;
        total_bits += (uint64_t) len * 8ULL;
        while (len > 0) {
            size_t take = std::min(len, 64 - buf_len);
            std::memcpy(buf + buf_len, p, take);
            buf_len += take;
            p       += take;
            len     -= take;
            if (buf_len == 64) {
                compress(buf);
                buf_len = 0;
            }
        }
    }

    void update_str(const std::string & s) { update(s.data(), s.size()); }

    std::string final_hex() {
        buf[buf_len++] = 0x80u;
        if (buf_len > 56) {
            std::memset(buf + buf_len, 0, 64 - buf_len);
            compress(buf);
            buf_len = 0;
        }
        std::memset(buf + buf_len, 0, 56 - buf_len);
        for (int i = 0; i < 8; ++i) {
            buf[56 + i] = (uint8_t)(total_bits >> (56 - i * 8));
        }
        compress(buf);
        static constexpr char HEX[17] = "0123456789abcdef";
        std::string out(64, '0');
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                out[i * 8 + j] = HEX[(h[i] >> (28 - j * 4)) & 0xFu];
            }
        }
        return out;
    }
};

// ============================================================================
// 4. Built-In ZEBin ELF64 .ze_info v1.73 YAML Parser & Zero-Spill Gate
//    - Parses raw CL_PROGRAM_BINARIES ELF (\x7fELF @ offset 0) with 0 external tools
//    - Extracts grf_count, eu_thread_count, simd_size, slm_size, spill_size,
//      private_size, has_dpas, has_4gb_buffers for every compiled kernel
// ============================================================================
struct Xe2KernelZeInfo {
    std::string name;
    int32_t     simd_size       = 0;
    int32_t     grf_count       = 0;
    int32_t     eu_thread_count = 0;
    uint32_t    slm_size        = 0;
    uint32_t    spill_size      = 0;
    uint32_t    private_size    = 0;
    bool        has_dpas        = false;
    bool        has_4gb_buffers = false;
};

struct Xe2ZeInfoAudit {
    std::string                  zeinfo_version;
    std::vector<Xe2KernelZeInfo> kernels;

    static std::string trim_ws(const std::string & s) {
        size_t a = 0, b = s.size();
        while (a < b && std::isspace((unsigned char) s[a])) ++a;
        while (b > a && std::isspace((unsigned char) s[b - 1])) --b;
        return s.substr(a, b - a);
    }

    static std::string strip_quotes(std::string s) {
        s = trim_ws(s);
        if (s.size() >= 2 && ((s.front() == '"' && s.back() == '"') ||
                              (s.front() == '\'' && s.back() == '\''))) {
            return s.substr(1, s.size() - 2);
        }
        return s;
    }

    // Extract raw .ze_info section bytes from an ELF64 ZEBin buffer (full bounds checks!)
    static bool extract_zeinfo_section(const uint8_t * elf, size_t elf_size, std::string & out_yaml) {
        if (!elf || elf_size < 64) return false;
        if (elf[0] != 0x7Fu || elf[1] != 'E' || elf[2] != 'L' || elf[3] != 'F') return false;
        if (elf[4] != 2u || elf[5] != 1u) return false; // Must be ELF64 Little-Endian

        auto rd16 = [&](size_t off) -> uint16_t { uint16_t v; std::memcpy(&v, elf + off, 2); return v; };
        auto rd32 = [&](size_t off) -> uint32_t { uint32_t v; std::memcpy(&v, elf + off, 4); return v; };
        auto rd64 = [&](size_t off) -> uint64_t { uint64_t v; std::memcpy(&v, elf + off, 8); return v; };

        const uint64_t e_shoff     = rd64(40);
        const uint16_t e_shentsize = rd16(58);
        const uint16_t e_shnum     = rd16(60);
        const uint16_t e_shstrndx  = rd16(62);
        if (e_shoff == 0 || e_shentsize < 64 || e_shnum == 0 || e_shstrndx >= e_shnum) return false;
        if (e_shoff > elf_size || (uint64_t) e_shnum * e_shentsize > elf_size - e_shoff) return false;

        const uint64_t shstr_hdr = e_shoff + (uint64_t) e_shstrndx * e_shentsize;
        const uint64_t shstr_off = rd64((size_t) shstr_hdr + 24);
        const uint64_t shstr_sz  = rd64((size_t) shstr_hdr + 32);
        if (shstr_off > elf_size || shstr_sz > elf_size - shstr_off) return false;

        static constexpr uint32_t SHT_ZEBIN_ZEINFO = 0xFF000011u;
        for (uint16_t i = 0; i < e_shnum; ++i) {
            const size_t   sh      = (size_t)(e_shoff + (uint64_t) i * e_shentsize);
            const uint32_t sh_name = rd32(sh + 0);
            const uint32_t sh_type = rd32(sh + 4);
            const uint64_t sh_off  = rd64(sh + 24);
            const uint64_t sh_size = rd64(sh + 32);

            bool match = (sh_type == SHT_ZEBIN_ZEINFO);
            if (!match && sh_name < shstr_sz) {
                const char * nm = (const char *)(elf + shstr_off + sh_name);
                const size_t max_len = (size_t)(shstr_sz - sh_name);
                if (max_len >= 8 && std::strncmp(nm, ".ze_info", 8) == 0 && (max_len == 8 || nm[8] == '\0')) {
                    match = true;
                }
            }
            if (match) {
                if (sh_off > elf_size || sh_size > elf_size - sh_off) return false;
                out_yaml.assign((const char *)(elf + sh_off), (size_t) sh_size);
                return true;
            }
        }
        return false;
    }

    bool parse_yaml(const std::string & yaml) {
        kernels.clear();
        zeinfo_version.clear();
        bool in_kernels = false;
        bool in_exec    = false;
        int  exec_indent = -1;
        Xe2KernelZeInfo * cur = nullptr;

        size_t pos = 0;
        while (pos < yaml.size()) {
            size_t nl = yaml.find('\n', pos);
            if (nl == std::string::npos) nl = yaml.size();
            std::string raw = yaml.substr(pos, nl - pos);
            pos = (nl < yaml.size()) ? (nl + 1) : yaml.size();
            if (!raw.empty() && raw.back() == '\r') raw.pop_back();

            int indent = 0;
            while (indent < (int) raw.size() && raw[indent] == ' ') ++indent;
            std::string line = trim_ws(raw);
            if (line.empty() || line[0] == '#' || line == "---" || line == "...") continue;

            if (indent == 0 && line.rfind("version:", 0) == 0) {
                zeinfo_version = strip_quotes(line.substr(8));
                continue;
            }
            if (indent == 0 && line.rfind("kernels:", 0) == 0) {
                in_kernels = true;
                in_exec    = false;
                cur        = nullptr;
                continue;
            }
            if (indent == 0 && line[0] != '-') {
                in_kernels = false;
                in_exec    = false;
                cur        = nullptr;
                continue;
            }
            if (!in_kernels) continue;

            if (line == "-") {
                kernels.push_back(Xe2KernelZeInfo{});
                cur = &kernels.back();
                in_exec = false;
                exec_indent = -1;
                continue;
            }
            if (line.rfind("- name:", 0) == 0) {
                kernels.push_back(Xe2KernelZeInfo{});
                cur = &kernels.back();
                cur->name = strip_quotes(line.substr(7));
                in_exec = false;
                exec_indent = -1;
                continue;
            }
            if (!cur) continue;
            if (!in_exec && line.rfind("name:", 0) == 0 && cur->name.empty()) {
                cur->name = strip_quotes(line.substr(5));
                continue;
            }

            if (line.rfind("execution_env:", 0) == 0) {
                in_exec     = true;
                exec_indent = indent;
                continue;
            }
            if (in_exec && indent <= exec_indent) {
                in_exec = false;
            }
            if (!in_exec) continue;

            size_t col = line.find(':');
            if (col == std::string::npos) continue;
            std::string k = trim_ws(line.substr(0, col));
            std::string v = strip_quotes(line.substr(col + 1));

            auto parse_u32 = [](const std::string & s) -> uint32_t {
                return (uint32_t) std::strtoul(s.c_str(), nullptr, 0);
            };
            auto parse_bool = [](const std::string & s) -> bool {
                return (s == "true" || s == "True" || s == "1");
            };

            if      (k == "simd_size")                        cur->simd_size       = (int32_t) parse_u32(v);
            else if (k == "grf_count")                        cur->grf_count       = (int32_t) parse_u32(v);
            else if (k == "eu_thread_count")                  cur->eu_thread_count = (int32_t) parse_u32(v);
            else if (k == "slm_size")                         cur->slm_size        = parse_u32(v);
            else if (k == "spill_size" || k == "spill_mem_size")
                                                              cur->spill_size      = parse_u32(v);
            else if (k == "private_size" || k == "private_mem_size" || k == "per_thread_scratch_size")
                                                              cur->private_size    = parse_u32(v);
            else if (k == "has_dpas")                         cur->has_dpas        = parse_bool(v);
            else if (k == "has_4gb_buffers")                  cur->has_4gb_buffers = parse_bool(v);
        }
        return !kernels.empty();
    }

    bool parse_zebin(const uint8_t * elf, size_t elf_size) {
        std::string yaml;
        if (!extract_zeinfo_section(elf, elf_size, yaml)) return false;
        return parse_yaml(yaml);
    }

    bool enforce_zero_spill(const char * mod_tag, bool strict_abort = true, bool verbose = true) const {
        uint32_t n_spill = 0;
        if (verbose) {
            std::printf("[Quma-Xe2] .ze_info v%s Audit (%s): %zu kernel(s)\n",
                        zeinfo_version.empty() ? "?" : zeinfo_version.c_str(),
                        mod_tag ? mod_tag : "module", kernels.size());
        }
        for (const auto & k : kernels) {
            const bool bad = (k.spill_size > 0 || k.private_size > 0);
            if (bad) ++n_spill;
            if (verbose || bad) {
                std::printf("  %-38s | SIMD%-2d | GRF=%-3d | Thr=%d | SLM=%6u B | Spill=%5u B | Priv=%5u B | DPAS=%d%s\n",
                            k.name.c_str(), k.simd_size, k.grf_count, k.eu_thread_count,
                            k.slm_size, k.spill_size, k.private_size, k.has_dpas ? 1 : 0,
                            bad ? "  [SPILL FAIL!]" : "");
            }
        }
        if (n_spill > 0) {
            std::fprintf(stderr,
                "[Quma-Xe2] FATAL ZERO-SPILL GATE FAILED in '%s': %u kernel(s) have spill_size > 0 or private_size > 0!\n",
                mod_tag ? mod_tag : "module", n_spill);
            std::fflush(stderr);
            if (strict_abort) std::abort();
            return false;
        }
        return true;
    }
};

// ============================================================================
// 5. Dynamic Dispatch Tables for ze_loader.dll & Lazy OpenCL.dll
// ============================================================================
struct Xe2L0Api {
    HMODULE dll = nullptr;

    ze_result_t (XE2_ZE_APICALL * zeInit)(ze_init_flags_t) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeDriverGet)(uint32_t *, ze_driver_handle_t *) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeDriverGetProperties)(ze_driver_handle_t, ze_driver_properties_t *) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeDeviceGet)(ze_driver_handle_t, uint32_t *, ze_device_handle_t *) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeDeviceGetProperties)(ze_device_handle_t, ze_device_properties_t *) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeDeviceGetCommandQueueGroupProperties)(ze_device_handle_t, uint32_t *, ze_command_queue_group_properties_t *) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeContextCreate)(ze_driver_handle_t, const ze_context_desc_t *, ze_context_handle_t *) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeContextDestroy)(ze_context_handle_t) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeCommandQueueCreate)(ze_context_handle_t, ze_device_handle_t, const ze_command_queue_desc_t *, ze_command_queue_handle_t *) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeCommandQueueDestroy)(ze_command_queue_handle_t) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeCommandQueueExecuteCommandLists)(ze_command_queue_handle_t, uint32_t, ze_command_list_handle_t *, ze_fence_handle_t) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeCommandQueueSynchronize)(ze_command_queue_handle_t, uint64_t) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeCommandListCreate)(ze_context_handle_t, ze_device_handle_t, const ze_command_list_desc_t *, ze_command_list_handle_t *) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeCommandListDestroy)(ze_command_list_handle_t) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeCommandListClose)(ze_command_list_handle_t) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeCommandListReset)(ze_command_list_handle_t) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeCommandListAppendBarrier)(ze_command_list_handle_t, ze_event_handle_t, uint32_t, ze_event_handle_t *) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeCommandListAppendMemoryCopy)(ze_command_list_handle_t, void *, const void *, size_t, ze_event_handle_t, uint32_t, ze_event_handle_t *) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeCommandListAppendMemoryFill)(ze_command_list_handle_t, void *, const void *, size_t, size_t, ze_event_handle_t, uint32_t, ze_event_handle_t *) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeCommandListAppendLaunchKernel)(ze_command_list_handle_t, ze_kernel_handle_t, const ze_group_count_t *, ze_event_handle_t, uint32_t, ze_event_handle_t *) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeCommandListAppendWriteGlobalTimestamp)(ze_command_list_handle_t, uint64_t *, ze_event_handle_t, uint32_t, ze_event_handle_t *) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeMemAllocDevice)(ze_context_handle_t, const ze_device_mem_alloc_desc_t *, size_t, size_t, ze_device_handle_t, void **) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeMemAllocHost)(ze_context_handle_t, const ze_host_mem_alloc_desc_t *, size_t, size_t, void **) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeMemFree)(ze_context_handle_t, void *) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeFenceCreate)(ze_command_queue_handle_t, const ze_fence_desc_t *, ze_fence_handle_t *) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeFenceDestroy)(ze_fence_handle_t) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeFenceHostSynchronize)(ze_fence_handle_t, uint64_t) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeFenceReset)(ze_fence_handle_t) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeEventPoolCreate)(ze_context_handle_t, const ze_event_pool_desc_t *, uint32_t, ze_device_handle_t *, ze_event_pool_handle_t *) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeEventPoolDestroy)(ze_event_pool_handle_t) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeEventCreate)(ze_event_pool_handle_t, const ze_event_desc_t *, ze_event_handle_t *) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeEventDestroy)(ze_event_handle_t) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeEventHostReset)(ze_event_handle_t) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeEventQueryKernelTimestamp)(ze_event_handle_t, ze_kernel_timestamp_result_t *) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeModuleCreate)(ze_context_handle_t, ze_device_handle_t, const ze_module_desc_t *, ze_module_handle_t *, ze_module_build_log_handle_t *) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeModuleDestroy)(ze_module_handle_t) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeModuleBuildLogGetString)(ze_module_build_log_handle_t, size_t *, char *) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeModuleBuildLogDestroy)(ze_module_build_log_handle_t) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeKernelCreate)(ze_module_handle_t, const ze_kernel_desc_t *, ze_kernel_handle_t *) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeKernelDestroy)(ze_kernel_handle_t) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeKernelGetProperties)(ze_kernel_handle_t, ze_kernel_properties_t *) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeKernelSetGroupSize)(ze_kernel_handle_t, uint32_t, uint32_t, uint32_t) = nullptr;
    ze_result_t (XE2_ZE_APICALL * zeKernelSetArgumentValue)(ze_kernel_handle_t, uint32_t, size_t, const void *) = nullptr;

    template<typename T>
    bool load_sym(T & fn, const char * name) {
        FARPROC raw = GetProcAddress(dll, name);
        static_assert(sizeof(T) == sizeof(FARPROC), "Function pointer size mismatch");
        std::memcpy(&fn, &raw, sizeof(fn));
        if (!fn) {
            std::fprintf(stderr, "[Quma-Xe2] Missing ze_loader.dll symbol: %s\n", name);
            return false;
        }
        return true;
    }

    bool load() {
        if (dll) return true;
        dll = LoadLibraryA("ze_loader.dll");
        if (!dll) {
            std::fprintf(stderr, "[Quma-Xe2] LoadLibraryA(\"ze_loader.dll\") failed (err=%lu)\n", GetLastError());
            return false;
        }
        bool ok = true;
        ok &= load_sym(zeInit,                                 "zeInit");
        ok &= load_sym(zeDriverGet,                            "zeDriverGet");
        ok &= load_sym(zeDriverGetProperties,                  "zeDriverGetProperties");
        ok &= load_sym(zeDeviceGet,                            "zeDeviceGet");
        ok &= load_sym(zeDeviceGetProperties,                  "zeDeviceGetProperties");
        ok &= load_sym(zeDeviceGetCommandQueueGroupProperties, "zeDeviceGetCommandQueueGroupProperties");
        ok &= load_sym(zeContextCreate,                        "zeContextCreate");
        ok &= load_sym(zeContextDestroy,                       "zeContextDestroy");
        ok &= load_sym(zeCommandQueueCreate,                   "zeCommandQueueCreate");
        ok &= load_sym(zeCommandQueueDestroy,                  "zeCommandQueueDestroy");
        ok &= load_sym(zeCommandQueueExecuteCommandLists,      "zeCommandQueueExecuteCommandLists");
        ok &= load_sym(zeCommandQueueSynchronize,              "zeCommandQueueSynchronize");
        ok &= load_sym(zeCommandListCreate,                    "zeCommandListCreate");
        ok &= load_sym(zeCommandListDestroy,                   "zeCommandListDestroy");
        ok &= load_sym(zeCommandListClose,                     "zeCommandListClose");
        ok &= load_sym(zeCommandListReset,                     "zeCommandListReset");
        ok &= load_sym(zeCommandListAppendBarrier,             "zeCommandListAppendBarrier");
        ok &= load_sym(zeCommandListAppendMemoryCopy,          "zeCommandListAppendMemoryCopy");
        ok &= load_sym(zeCommandListAppendMemoryFill,          "zeCommandListAppendMemoryFill");
        ok &= load_sym(zeCommandListAppendLaunchKernel,        "zeCommandListAppendLaunchKernel");
        ok &= load_sym(zeCommandListAppendWriteGlobalTimestamp,"zeCommandListAppendWriteGlobalTimestamp");
        ok &= load_sym(zeMemAllocDevice,                       "zeMemAllocDevice");
        ok &= load_sym(zeMemAllocHost,                         "zeMemAllocHost");
        ok &= load_sym(zeMemFree,                              "zeMemFree");
        ok &= load_sym(zeFenceCreate,                          "zeFenceCreate");
        ok &= load_sym(zeFenceDestroy,                         "zeFenceDestroy");
        ok &= load_sym(zeFenceHostSynchronize,                 "zeFenceHostSynchronize");
        ok &= load_sym(zeFenceReset,                           "zeFenceReset");
        ok &= load_sym(zeEventPoolCreate,                      "zeEventPoolCreate");
        ok &= load_sym(zeEventPoolDestroy,                     "zeEventPoolDestroy");
        ok &= load_sym(zeEventCreate,                          "zeEventCreate");
        ok &= load_sym(zeEventDestroy,                         "zeEventDestroy");
        ok &= load_sym(zeEventHostReset,                       "zeEventHostReset");
        ok &= load_sym(zeEventQueryKernelTimestamp,            "zeEventQueryKernelTimestamp");
        ok &= load_sym(zeModuleCreate,                         "zeModuleCreate");
        ok &= load_sym(zeModuleDestroy,                        "zeModuleDestroy");
        ok &= load_sym(zeModuleBuildLogGetString,              "zeModuleBuildLogGetString");
        ok &= load_sym(zeModuleBuildLogDestroy,                "zeModuleBuildLogDestroy");
        ok &= load_sym(zeKernelCreate,                         "zeKernelCreate");
        ok &= load_sym(zeKernelDestroy,                        "zeKernelDestroy");
        ok &= load_sym(zeKernelGetProperties,                  "zeKernelGetProperties");
        ok &= load_sym(zeKernelSetGroupSize,                   "zeKernelSetGroupSize");
        ok &= load_sym(zeKernelSetArgumentValue,               "zeKernelSetArgumentValue");
        return ok;
    }

    void unload() {
        if (dll) { FreeLibrary(dll); dll = nullptr; }
    }
};

struct Xe2OclJitApi {
    HMODULE dll = nullptr;

    cl_int     (XE2_CL_APICALL * clGetPlatformIDs)(cl_uint, cl_platform_id *, cl_uint *) = nullptr;
    cl_int     (XE2_CL_APICALL * clGetPlatformInfo)(cl_platform_id, cl_uint, size_t, void *, size_t *) = nullptr;
    cl_int     (XE2_CL_APICALL * clGetDeviceIDs)(cl_platform_id, cl_device_type, cl_uint, cl_device_id *, cl_uint *) = nullptr;
    cl_int     (XE2_CL_APICALL * clGetDeviceInfo)(cl_device_id, cl_uint, size_t, void *, size_t *) = nullptr;
    cl_context (XE2_CL_APICALL * clCreateContext)(const intptr_t *, cl_uint, const cl_device_id *, void (XE2_CL_APICALL *)(const char *, const void *, size_t, void *), void *, cl_int *) = nullptr;
    cl_int     (XE2_CL_APICALL * clReleaseContext)(cl_context) = nullptr;
    cl_program (XE2_CL_APICALL * clCreateProgramWithSource)(cl_context, cl_uint, const char **, const size_t *, cl_int *) = nullptr;
    cl_int     (XE2_CL_APICALL * clBuildProgram)(cl_program, cl_uint, const cl_device_id *, const char *, void (XE2_CL_APICALL *)(cl_program, void *), void *) = nullptr;
    cl_int     (XE2_CL_APICALL * clGetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void *, size_t *) = nullptr;
    cl_int     (XE2_CL_APICALL * clGetProgramInfo)(cl_program, cl_uint, size_t, void *, size_t *) = nullptr;
    cl_int     (XE2_CL_APICALL * clReleaseProgram)(cl_program) = nullptr;
    cl_int     (XE2_CL_APICALL * clCreateKernelsInProgram)(cl_program, cl_uint, cl_kernel *, cl_uint *) = nullptr;
    cl_int     (XE2_CL_APICALL * clGetKernelWorkGroupInfo)(cl_kernel, cl_device_id, cl_uint, size_t, void *, size_t *) = nullptr;
    cl_int     (XE2_CL_APICALL * clReleaseKernel)(cl_kernel) = nullptr;

    template<typename T>
    bool load_sym(T & fn, const char * name) {
        FARPROC raw = GetProcAddress(dll, name);
        static_assert(sizeof(T) == sizeof(FARPROC), "Function pointer size mismatch");
        std::memcpy(&fn, &raw, sizeof(fn));
        if (!fn) {
            std::fprintf(stderr, "[Quma-Xe2] Missing OpenCL.dll symbol: %s\n", name);
            return false;
        }
        return true;
    }

    bool load() {
        if (dll) return true;
        dll = LoadLibraryA("OpenCL.dll");
        if (!dll) {
            std::fprintf(stderr, "[Quma-Xe2] LoadLibraryA(\"OpenCL.dll\") failed (err=%lu)\n", GetLastError());
            return false;
        }
        bool ok = true;
        ok &= load_sym(clGetPlatformIDs,          "clGetPlatformIDs");
        ok &= load_sym(clGetPlatformInfo,         "clGetPlatformInfo");
        ok &= load_sym(clGetDeviceIDs,            "clGetDeviceIDs");
        ok &= load_sym(clGetDeviceInfo,           "clGetDeviceInfo");
        ok &= load_sym(clCreateContext,           "clCreateContext");
        ok &= load_sym(clReleaseContext,          "clReleaseContext");
        ok &= load_sym(clCreateProgramWithSource, "clCreateProgramWithSource");
        ok &= load_sym(clBuildProgram,            "clBuildProgram");
        ok &= load_sym(clGetProgramBuildInfo,     "clGetProgramBuildInfo");
        ok &= load_sym(clGetProgramInfo,          "clGetProgramInfo");
        ok &= load_sym(clReleaseProgram,          "clReleaseProgram");
        ok &= load_sym(clCreateKernelsInProgram,  "clCreateKernelsInProgram");
        ok &= load_sym(clGetKernelWorkGroupInfo,  "clGetKernelWorkGroupInfo");
        ok &= load_sym(clReleaseKernel,           "clReleaseKernel");
        return ok;
    }

    // Compile OpenCL C source in-process via driver IGC and extract raw ZEBin ELF (\x7fELF)
    bool compile_to_zebin(
            const std::string    & cl_source,
            const char           * build_flags,
            uint32_t               target_vendor_id,
            std::vector<uint8_t> & out_zebin,
            bool                   strict_ocl_spill_check = true) {
        if (!load()) return false;

        cl_uint n_plat = 0;
        if (clGetPlatformIDs(0, nullptr, &n_plat) != CL_SUCCESS || n_plat == 0) {
            std::fprintf(stderr, "[Quma-Xe2] OpenCL: no platforms found\n");
            return false;
        }
        std::vector<cl_platform_id> plats(n_plat);
        clGetPlatformIDs(n_plat, plats.data(), nullptr);

        cl_device_id chosen_dev = nullptr;
        for (cl_platform_id p : plats) {
            cl_uint n_dev = 0;
            if (clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, nullptr, &n_dev) != CL_SUCCESS || n_dev == 0) continue;
            std::vector<cl_device_id> devs(n_dev);
            clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, n_dev, devs.data(), nullptr);
            for (cl_device_id d : devs) {
                cl_uint vid = 0;
                clGetDeviceInfo(d, CL_DEVICE_VENDOR_ID, sizeof(vid), &vid, nullptr);
                if (vid == target_vendor_id || (target_vendor_id == 0 && vid == 0x8086u)) {
                    chosen_dev = d;
                    break;
                }
            }
            if (chosen_dev) break;
        }
        if (!chosen_dev) {
            std::fprintf(stderr, "[Quma-Xe2] OpenCL: no matching Intel GPU (vendor=0x%x) found\n", target_vendor_id);
            return false;
        }

        cl_int err = CL_SUCCESS;
        cl_context ctx = clCreateContext(nullptr, 1, &chosen_dev, nullptr, nullptr, &err);
        if (!ctx || err != CL_SUCCESS) {
            std::fprintf(stderr, "[Quma-Xe2] clCreateContext failed (%d)\n", err);
            return false;
        }

        const char * src_ptr = cl_source.c_str();
        const size_t src_len = cl_source.size();
        cl_program prog = clCreateProgramWithSource(ctx, 1, &src_ptr, &src_len, &err);
        if (!prog || err != CL_SUCCESS) {
            std::fprintf(stderr, "[Quma-Xe2] clCreateProgramWithSource failed (%d)\n", err);
            clReleaseContext(ctx);
            return false;
        }

        err = clBuildProgram(prog, 1, &chosen_dev, build_flags, nullptr, nullptr);
        if (err != CL_SUCCESS) {
            size_t log_sz = 0;
            clGetProgramBuildInfo(prog, chosen_dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_sz);
            std::string log(log_sz + 1, '\0');
            if (log_sz > 0) clGetProgramBuildInfo(prog, chosen_dev, CL_PROGRAM_BUILD_LOG, log_sz, log.data(), nullptr);
            std::fprintf(stderr, "[Quma-Xe2] clBuildProgram FAILED (%d) flags='%s':\n%s\n",
                         err, build_flags ? build_flags : "", log.c_str());
            clReleaseProgram(prog);
            clReleaseContext(ctx);
            return false;
        }

        // Cross-check CL_KERNEL_SPILL_MEM_SIZE_INTEL (0x4109) directly from driver runtime!
        if (strict_ocl_spill_check) {
            cl_uint nk = 0;
            if (clCreateKernelsInProgram(prog, 0, nullptr, &nk) == CL_SUCCESS && nk > 0) {
                std::vector<cl_kernel> ks(nk, nullptr);
                if (clCreateKernelsInProgram(prog, nk, ks.data(), nullptr) == CL_SUCCESS) {
                    bool any_spill = false;
                    for (cl_uint i = 0; i < nk; ++i) {
                        size_t spill_b = 0;
                        if (clGetKernelWorkGroupInfo(ks[i], chosen_dev, CL_KERNEL_SPILL_MEM_SIZE_INTEL,
                                                     sizeof(spill_b), &spill_b, nullptr) == CL_SUCCESS) {
                            if (spill_b > 0) {
                                std::fprintf(stderr, "[Quma-Xe2] OpenCL spill cross-check FAIL: kernel #%u spill=%zu B\n", i, spill_b);
                                any_spill = true;
                            }
                        }
                        clReleaseKernel(ks[i]);
                    }
                    if (any_spill) {
                        clReleaseProgram(prog);
                        clReleaseContext(ctx);
                        return false;
                    }
                }
            }
        }

        size_t bin_sz = 0;
        if (clGetProgramInfo(prog, CL_PROGRAM_BINARY_SIZES, sizeof(bin_sz), &bin_sz, nullptr) != CL_SUCCESS || bin_sz < 64) {
            std::fprintf(stderr, "[Quma-Xe2] clGetProgramInfo(BINARY_SIZES) failed (sz=%zu)\n", bin_sz);
            clReleaseProgram(prog);
            clReleaseContext(ctx);
            return false;
        }
        out_zebin.resize(bin_sz);
        unsigned char * bin_ptrs[1] = { out_zebin.data() };
        if (clGetProgramInfo(prog, CL_PROGRAM_BINARIES, sizeof(bin_ptrs), bin_ptrs, nullptr) != CL_SUCCESS) {
            std::fprintf(stderr, "[Quma-Xe2] clGetProgramInfo(BINARIES) failed\n");
            clReleaseProgram(prog);
            clReleaseContext(ctx);
            return false;
        }

        // Immediately release OpenCL resources so OpenCL holds ZERO residual GPU memory!
        clReleaseProgram(prog);
        clReleaseContext(ctx);
        return true;
    }

    void unload() {
        if (dll) { FreeLibrary(dll); dll = nullptr; }
    }
};

// ============================================================================
// 6. 128 MiB USM Device Slab Allocator (Strict <= 12.0 GiB Hard Ceiling Guard!)
// ============================================================================
struct Xe2SlabAllocator {
    struct OwnedBlock {
        void     * ptr   = nullptr;
        size_t     bytes = 0;
        Xe2VramCat cat   = Xe2VramCat::OTHER_DEVICE;
    };
    struct BumpSlab {
        uint8_t  * base  = nullptr;
        size_t     cap   = 0;
        size_t     used  = 0;
        Xe2VramCat cat   = Xe2VramCat::TARGET_WEIGHTS;
    };

    Xe2L0Api           * l0   = nullptr;
    ze_context_handle_t  ctx  = nullptr;
    ze_device_handle_t   dev  = nullptr;
    Xe2VramTracker       vram{};
    std::vector<OwnedBlock> owned_blocks;
    std::vector<BumpSlab>   bump_slabs;

    void bind(Xe2L0Api * api, ze_context_handle_t hCtx, ze_device_handle_t hDev) {
        l0  = api;
        ctx = hCtx;
        dev = hDev;
    }

    void * alloc_device_raw(size_t bytes, size_t align, Xe2VramCat cat, const char * tag) {
        bytes = xe2_align_up(bytes, align);
        vram.reserve_or_abort(bytes, cat, tag);

        ze_device_mem_alloc_desc_t desc{};
        desc.stype   = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
        desc.pNext   = nullptr;
        desc.flags   = ZE_DEVICE_MEM_ALLOC_FLAG_BIAS_CACHED;
        desc.ordinal = 0;

        void * ptr = nullptr;
        ze_result_t res = l0->zeMemAllocDevice(ctx, &desc, bytes, align, dev, &ptr);
        if (res != ZE_RESULT_SUCCESS || !ptr) {
            vram.release(bytes, cat);
            std::fprintf(stderr, "[Quma-Xe2] zeMemAllocDevice('%s', %.2f MiB) FAILED (ze_result=0x%x)\n",
                         tag ? tag : "unnamed", bytes / 1048576.0, (unsigned) res);
            return nullptr;
        }
        owned_blocks.push_back({ ptr, bytes, cat });
        return ptr;
    }

    // Bump-pack small/medium tensors into <= 128 MiB USM Device slabs (256B cacheline aligned)
    void * alloc_sub(size_t bytes, Xe2VramCat cat, const char * tag, size_t align = XE2_PTR_ALIGN) {
        const size_t aligned = xe2_align_up(bytes, align);
        if (aligned >= XE2_SLAB_BYTES) {
            return alloc_device_raw(aligned, align, cat, tag);
        }
        for (auto & s : bump_slabs) {
            if (s.cat != cat) continue;
            const size_t off = xe2_align_up(s.used, align);
            if (off + aligned <= s.cap) {
                s.used = off + aligned;
                return s.base + off;
            }
        }
        // Open a fresh 128 MiB slab (or tighter slab if close to hard ceiling)
        const uint64_t rem_budget = (vram.hard_limit_bytes > vram.cur_device_bytes)
                                  ? (vram.hard_limit_bytes - vram.cur_device_bytes) : 0;
        const size_t slab_cap = std::max(aligned, std::min<size_t>(XE2_SLAB_BYTES, (size_t) rem_budget));
        uint8_t * base = (uint8_t *) alloc_device_raw(slab_cap, XE2_PTR_ALIGN, cat, tag);
        if (!base) return nullptr;
        bump_slabs.push_back({ base, slab_cap, aligned, cat });
        return base;
    }

    // Pinned USM Host memory (0 GPU VRAM; tracked in USM_HOST_PIN)
    void * alloc_host_pinned(size_t bytes, const char * tag, size_t align = 64) {
        bytes = xe2_align_up(bytes, align);
        vram.reserve_or_abort(bytes, Xe2VramCat::USM_HOST_PIN, tag);

        ze_host_mem_alloc_desc_t desc{};
        desc.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
        desc.pNext = nullptr;
        desc.flags = ZE_HOST_MEM_ALLOC_FLAG_BIAS_CACHED;

        void * ptr = nullptr;
        ze_result_t res = l0->zeMemAllocHost(ctx, &desc, bytes, align, &ptr);
        if (res != ZE_RESULT_SUCCESS || !ptr) {
            vram.release(bytes, Xe2VramCat::USM_HOST_PIN);
            std::fprintf(stderr, "[Quma-Xe2] zeMemAllocHost('%s', %.2f MiB) FAILED (ze_result=0x%x)\n",
                         tag ? tag : "unnamed", bytes / 1048576.0, (unsigned) res);
            return nullptr;
        }
        owned_blocks.push_back({ ptr, bytes, Xe2VramCat::USM_HOST_PIN });
        return ptr;
    }

    void free_ptr(void * ptr) {
        if (!ptr || !l0 || !ctx) return;
        for (size_t i = 0; i < owned_blocks.size(); ++i) {
            if (owned_blocks[i].ptr == ptr) {
                l0->zeMemFree(ctx, ptr);
                vram.release(owned_blocks[i].bytes, owned_blocks[i].cat);
                owned_blocks[i] = owned_blocks.back();
                owned_blocks.pop_back();
                return;
            }
        }
    }

    void free_all() {
        if (!l0 || !ctx) return;
        for (auto & b : owned_blocks) {
            if (b.ptr) {
                l0->zeMemFree(ctx, b.ptr);
                vram.release(b.bytes, b.cat);
            }
        }
        owned_blocks.clear();
        bump_slabs.clear();
    }
};

// ============================================================================
// 7. 19.2 MHz Level Zero Hardware Timestamp X-Ray Profiler
//    - Supports BOTH zero-event global timestamps inside closed IN_ORDER CmdLists
//      (zeCommandListAppendWriteGlobalTimestamp) AND per-kernel timestamp events!
// ============================================================================
struct Xe2TimestampXRay {
    static constexpr uint32_t MAX_SLOTS = 256;

    Xe2L0Api * l0                  = nullptr;
    uint64_t * h_global_ts         = nullptr; // Pinned USM Host [MAX_SLOTS]
    uint64_t   timer_hz            = 19200000ULL;
    uint64_t   ts_mask             = ~0ULL;
    uint64_t   kernel_ts_mask      = ~0ULL;
    std::vector<std::string> slot_names;

    ze_event_pool_handle_t ev_pool = nullptr;
    std::vector<ze_event_handle_t> evs;

    bool init(Xe2SlabAllocator & alloc, const ze_device_properties_t & dev_props,
              ze_context_handle_t ctx, ze_device_handle_t dev, uint32_t n_kernel_events = 64) {
        l0       = alloc.l0;
        timer_hz = (dev_props.timerResolution > 0) ? dev_props.timerResolution : 19200000ULL;
        ts_mask        = (dev_props.timestampValidBits       >= 64 || dev_props.timestampValidBits       == 0)
                         ? ~0ULL : ((1ULL << dev_props.timestampValidBits) - 1ULL);
        kernel_ts_mask = (dev_props.kernelTimestampValidBits >= 64 || dev_props.kernelTimestampValidBits == 0)
                         ? ~0ULL : ((1ULL << dev_props.kernelTimestampValidBits) - 1ULL);

        h_global_ts = (uint64_t *) alloc.alloc_host_pinned(MAX_SLOTS * sizeof(uint64_t), "xray_global_ts");
        if (!h_global_ts) return false;
        std::memset(h_global_ts, 0, MAX_SLOTS * sizeof(uint64_t));
        slot_names.clear();
        slot_names.resize(MAX_SLOTS);

        if (n_kernel_events > 0) {
            ze_event_pool_desc_t pdesc{};
            pdesc.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
            pdesc.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE | ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP;
            pdesc.count = n_kernel_events;
            if (l0->zeEventPoolCreate(ctx, &pdesc, 1, &dev, &ev_pool) == ZE_RESULT_SUCCESS) {
                evs.resize(n_kernel_events, nullptr);
                for (uint32_t i = 0; i < n_kernel_events; ++i) {
                    ze_event_desc_t edesc{};
                    edesc.stype  = ZE_STRUCTURE_TYPE_EVENT_DESC;
                    edesc.index  = i;
                    edesc.signal = ZE_EVENT_SCOPE_FLAG_HOST;
                    edesc.wait   = 0;
                    l0->zeEventCreate(ev_pool, &edesc, &evs[i]);
                }
            }
        }
        return true;
    }

    // Record a global hardware timestamp inside a closed IN_ORDER command list!
    ze_result_t append_mark(ze_command_list_handle_t cl, uint32_t slot, const char * label = nullptr) {
        if (slot >= MAX_SLOTS || !h_global_ts) return -1;
        if (label) slot_names[slot] = label;
        return l0->zeCommandListAppendWriteGlobalTimestamp(cl, h_global_ts + slot, nullptr, 0, nullptr);
    }

    double delta_ms(uint32_t slot_start, uint32_t slot_end) const {
        if (!h_global_ts || slot_start >= MAX_SLOTS || slot_end >= MAX_SLOTS) return 0.0;
        const uint64_t dt = (h_global_ts[slot_end] - h_global_ts[slot_start]) & ts_mask;
        return (double) dt * 1000.0 / (double) timer_hz;
    }

    double query_event_ms(uint32_t ev_idx) const {
        if (ev_idx >= evs.size() || !evs[ev_idx]) return 0.0;
        ze_kernel_timestamp_result_t r{};
        if (l0->zeEventQueryKernelTimestamp(evs[ev_idx], &r) != ZE_RESULT_SUCCESS) return 0.0;
        const uint64_t dt = (r.global.kernelEnd - r.global.kernelStart) & kernel_ts_mask;
        return (double) dt * 1000.0 / (double) timer_hz;
    }

    void reset_events() {
        for (auto e : evs) if (e) l0->zeEventHostReset(e);
    }

    void destroy() {
        if (l0) {
            for (auto e : evs) if (e) l0->zeEventDestroy(e);
            if (ev_pool) l0->zeEventPoolDestroy(ev_pool);
        }
        evs.clear();
        ev_pool = nullptr;
        h_global_ts = nullptr; // Freed by Xe2SlabAllocator
    }
};

// ============================================================================
// 8. Main Quma-Xe2 Zero-SDK Runtime
// ============================================================================
struct Xe2Runtime {
    // Verified deterministic build flags (#182/#185/#191):
    //   -cl-fp32-correctly-rounded-divide-sqrt eliminates 2.5-ULP OCL divide .5-tie drift -> 0/16384 quant mismatches!
    //   STRICTLY NO -cl-fast-relaxed-math!
    static constexpr const char * BUILD_FLAGS_128GRF = "-cl-std=CL3.0 -cl-mad-enable -cl-fp32-correctly-rounded-divide-sqrt";
    static constexpr const char * BUILD_FLAGS_256GRF = "-cl-std=CL3.0 -cl-intel-256-GRF-per-thread -cl-mad-enable -cl-fp32-correctly-rounded-divide-sqrt";
    static constexpr const char * DEFAULT_CACHE_DIR  = ".\\xe2_cache";

    Xe2L0Api                   l0{};
    Xe2OclJitApi               ocl{}; // Lazy-loaded ONLY on ZEBin cache miss!
    ze_driver_handle_t         hDriver = nullptr;
    ze_device_handle_t         hDevice = nullptr;
    ze_context_handle_t        hContext = nullptr;
    ze_command_queue_handle_t  hQueue = nullptr;
    ze_fence_handle_t          hFence = nullptr;
    bool                       fence_in_flight = false;

    uint32_t                   compute_ordinal = 0;
    ze_driver_properties_t     drv_props{};
    ze_device_properties_t     dev_props{};
    uint32_t                   ip_version = 0;
    std::string                cache_dir  = DEFAULT_CACHE_DIR;

    Xe2SlabAllocator           alloc{};
    Xe2TimestampXRay           xray{};

    // Dual-GRF native ZEBin modules + kernel registry
    ze_module_handle_t         mod_128grf = nullptr;
    ze_module_handle_t         mod_256grf = nullptr;
    std::unordered_map<std::string, ze_kernel_handle_t> kernels;

    // 16 immutable closed IN_ORDER (0x8) command lists + 2 resettable utility lists
    ze_command_list_handle_t   cl_verify[XE2_MAX_VERIFY_N + 1] = {}; // [1..8]
    ze_command_list_handle_t   cl_draft[XE2_MAX_DRAFT_A + 1]   = {}; // [1..7]
    ze_command_list_handle_t   cl_commit                       = nullptr;
    ze_command_list_handle_t   cl_prefill                      = nullptr; // Resettable (NEVER leak one-shot graphs!)
    ze_command_list_handle_t   cl_copy                         = nullptr; // Resettable H2D/D2H/fill helper

    // Fence-synchronized 512 B pinned USM Host control block (shared with all closed CmdLists)
    Xe2StepMeta              * step_meta = nullptr;

    static void ensure_dir(const std::string & path) {
        if (path.empty()) return;
        std::string cur;
        for (size_t i = 0; i < path.size(); ++i) {
            char c = path[i];
            cur.push_back(c);
            if ((c == '\\' || c == '/') && cur.size() > 3) {
                CreateDirectoryA(cur.c_str(), nullptr);
            }
        }
        CreateDirectoryA(cur.c_str(), nullptr);
    }

    static bool read_file_bytes(const std::string & path, std::vector<uint8_t> & out) {
        FILE * fp = std::fopen(path.c_str(), "rb");
        if (!fp) return false;
        _fseeki64(fp, 0, SEEK_END);
        int64_t sz = _ftelli64(fp);
        if (sz <= 0) { std::fclose(fp); return false; }
        _fseeki64(fp, 0, SEEK_SET);
        out.resize((size_t) sz);
        bool ok = (std::fread(out.data(), 1, (size_t) sz, fp) == (size_t) sz);
        std::fclose(fp);
        return ok;
    }

    static bool write_file_atomic(const std::string & path, const uint8_t * data, size_t size) {
        std::string tmp = path + ".tmp";
        FILE * fp = std::fopen(tmp.c_str(), "wb");
        if (!fp) return false;
        bool ok = (std::fwrite(data, 1, size, fp) == size);
        std::fclose(fp);
        if (!ok) { DeleteFileA(tmp.c_str()); return false; }
        return MoveFileExA(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING) != 0;
    }

    bool init(const char * zebin_cache_dir = DEFAULT_CACHE_DIR, uint64_t hard_vram_limit = XE2_HARD_VRAM_LIMIT_BYTES) {
        if (zebin_cache_dir && zebin_cache_dir[0]) cache_dir = zebin_cache_dir;
        alloc.vram.hard_limit_bytes = hard_vram_limit;

        if (!l0.load()) return false;
        ze_result_t r = l0.zeInit(0);
        if (r != ZE_RESULT_SUCCESS) {
            std::fprintf(stderr, "[Quma-Xe2] zeInit(0) failed (0x%x)\n", (unsigned) r);
            return false;
        }

        uint32_t n_drv = 0;
        l0.zeDriverGet(&n_drv, nullptr);
        if (n_drv == 0) { std::fprintf(stderr, "[Quma-Xe2] No Level Zero drivers found\n"); return false; }
        std::vector<ze_driver_handle_t> drvs(n_drv);
        l0.zeDriverGet(&n_drv, drvs.data());

        // Select Intel GPU (prefer PCI vendor 0x8086)
        for (auto drv : drvs) {
            uint32_t n_dev = 0;
            l0.zeDeviceGet(drv, &n_dev, nullptr);
            if (n_dev == 0) continue;
            std::vector<ze_device_handle_t> devs(n_dev);
            l0.zeDeviceGet(drv, &n_dev, devs.data());
            for (auto dev : devs) {
                ze_device_ip_version_ext_t ip_ext{};
                ip_ext.stype = ZE_STRUCTURE_TYPE_DEVICE_IP_VERSION_EXT;
                ze_device_properties_t dp{};
                dp.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2;
                dp.pNext = &ip_ext;
                if (l0.zeDeviceGetProperties(dev, &dp) == ZE_RESULT_SUCCESS &&
                    dp.type == ZE_DEVICE_TYPE_GPU && dp.vendorId == 0x8086u) {
                    hDriver    = drv;
                    hDevice    = dev;
                    dev_props  = dp;
                    ip_version = ip_ext.ipVersion;
                    break;
                }
            }
            if (hDevice) break;
        }
        if (!hDevice) {
            std::fprintf(stderr, "[Quma-Xe2] No Intel GPU found via ze_loader.dll\n");
            return false;
        }

        drv_props.stype = ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES;
        drv_props.pNext = nullptr;
        l0.zeDriverGetProperties(hDriver, &drv_props);

        // Select compute queue group ordinal
        uint32_t n_grp = 0;
        l0.zeDeviceGetCommandQueueGroupProperties(hDevice, &n_grp, nullptr);
        std::vector<ze_command_queue_group_properties_t> grps(n_grp);
        for (auto & g : grps) { g.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES; g.pNext = nullptr; }
        if (n_grp > 0) {
            l0.zeDeviceGetCommandQueueGroupProperties(hDevice, &n_grp, grps.data());
            for (uint32_t i = 0; i < n_grp; ++i) {
                if (grps[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) {
                    compute_ordinal = i;
                    break;
                }
            }
        }

        ze_context_desc_t cdesc{};
        cdesc.stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC;
        if (l0.zeContextCreate(hDriver, &cdesc, &hContext) != ZE_RESULT_SUCCESS) return false;

        ze_command_queue_desc_t qdesc{};
        qdesc.stype    = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
        qdesc.ordinal  = compute_ordinal;
        qdesc.index    = 0;
        qdesc.flags    = 0;
        qdesc.mode     = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
        qdesc.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
        if (l0.zeCommandQueueCreate(hContext, hDevice, &qdesc, &hQueue) != ZE_RESULT_SUCCESS) return false;

        ze_fence_desc_t fdesc{};
        fdesc.stype = ZE_STRUCTURE_TYPE_FENCE_DESC;
        if (l0.zeFenceCreate(hQueue, &fdesc, &hFence) != ZE_RESULT_SUCCESS) return false;

        alloc.bind(&l0, hContext, hDevice);
        xray.init(alloc, dev_props, hContext, hDevice);

        // Allocate pinned USM Host 512 B Xe2StepMeta control block
        step_meta = (Xe2StepMeta *) alloc.alloc_host_pinned(sizeof(Xe2StepMeta), "Xe2StepMeta", 64);
        if (!step_meta) return false;
        std::memset(step_meta, 0, sizeof(Xe2StepMeta));

        // Create resettable utility IN_ORDER (0x8) command lists (prefill & copy)
        cl_prefill = create_inorder_cmdlist();
        cl_copy    = create_inorder_cmdlist();
        if (!cl_prefill || !cl_copy) return false;

        const uint32_t total_xves = dev_props.numSlices * dev_props.numSubslicesPerSlice * dev_props.numEUsPerSubslice;
        std::printf("[Quma-Xe2] Device: %s (PCI 0x%04x:0x%04x, IP 0x%08x, drvVer 0x%08x)\n",
                    dev_props.name, dev_props.vendorId, dev_props.deviceId, ip_version, drv_props.driverVersion);
        std::printf("[Quma-Xe2] Topology: %u Slices x %u XeCores x %u XVEs = %u XVEs | PhysSIMD=%u | %u thr/EU | %u MHz | Timer=%.2f MHz\n",
                    dev_props.numSlices, dev_props.numSubslicesPerSlice, dev_props.numEUsPerSubslice,
                    total_xves, dev_props.physicalEUSimdWidth, dev_props.numThreadsPerEU,
                    dev_props.coreClockRate, dev_props.timerResolution / 1e6);
        return true;
    }

    // Create a standard reusable IN_ORDER command list (flag = 0x8 exact, NEVER 0x4!)
    ze_command_list_handle_t create_inorder_cmdlist() {
        ze_command_list_desc_t desc{};
        desc.stype                    = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
        desc.pNext                    = nullptr;
        desc.commandQueueGroupOrdinal = compute_ordinal;
        desc.flags                    = ZE_COMMAND_LIST_FLAG_IN_ORDER; // 0x8 = 1<<3
        ze_command_list_handle_t cl = nullptr;
        ze_result_t r = l0.zeCommandListCreate(hContext, hDevice, &desc, &cl);
        if (r != ZE_RESULT_SUCCESS) {
            std::fprintf(stderr, "[Quma-Xe2] zeCommandListCreate(IN_ORDER=0x8) failed (0x%x)\n", (unsigned) r);
            return nullptr;
        }
        return cl;
    }

    // Allocate all 16 immutable static replay command lists (call before recording)
    bool init_static_cmdlists() {
        for (int n = 1; n <= XE2_MAX_VERIFY_N; ++n) {
            if (!cl_verify[n]) cl_verify[n] = create_inorder_cmdlist();
            if (!cl_verify[n]) return false;
        }
        for (int a = 1; a <= XE2_MAX_DRAFT_A; ++a) {
            if (!cl_draft[a]) cl_draft[a] = create_inorder_cmdlist();
            if (!cl_draft[a]) return false;
        }
        if (!cl_commit) cl_commit = create_inorder_cmdlist();
        return cl_commit != nullptr;
    }

    // Content-hashed ZEBin cache path for (tag, source, flags, driver, device, ip)
    std::string make_zebin_cache_path(const char * tag, const std::string & cl_source, const char * build_flags) const {
        Xe2Sha256 sha;
        sha.update_str(cl_source);
        sha.update("|", 1);
        sha.update(build_flags, std::strlen(build_flags));
        sha.update("|", 1);
        sha.update(&drv_props.driverVersion, sizeof(drv_props.driverVersion));
        sha.update(&dev_props.vendorId,      sizeof(dev_props.vendorId));
        sha.update(&dev_props.deviceId,      sizeof(dev_props.deviceId));
        sha.update(&ip_version,              sizeof(ip_version));
        sha.update("QUMA_XE2_ZEBIN_V1", 17);
        const std::string digest = sha.final_hex().substr(0, 16);
        return cache_dir + "\\" + std::string(tag ? tag : "mod") + "_" + digest + ".zebin";
    }

    // Compile (via lazy OpenCL.dll IGC JIT) or load cached ZEBin ELF directly into ze_loader.dll!
    bool build_or_load_module(
            const char           * tag,
            const std::string    & cl_source,
            bool                   use_256_grf,
            ze_module_handle_t   & out_mod,
            Xe2ZeInfoAudit       * out_audit        = nullptr,
            bool                   strict_zero_spill = true) {
        const char * flags = use_256_grf ? BUILD_FLAGS_256GRF : BUILD_FLAGS_128GRF;
        const std::string cpath = make_zebin_cache_path(tag, cl_source, flags);

        std::vector<uint8_t> zebin;
        Xe2ZeInfoAudit audit;
        bool cache_hit = false;

        // 1. Warm startup path: load verified ZEBin directly from disk WITHOUT touching OpenCL.dll!
        if (!cache_dir.empty() && read_file_bytes(cpath, zebin)) {
            if (audit.parse_zebin(zebin.data(), zebin.size())) {
                cache_hit = true;
                std::printf("[Quma-Xe2] ZEBin cache HIT (%s): %s (%.1f KiB, OpenCL.dll bypassed!)\n",
                            tag, cpath.c_str(), zebin.size() / 1024.0);
            } else {
                zebin.clear();
            }
        }

        // 2. Cold startup path: lazy-load OpenCL.dll -> IGC JIT -> raw ZEBin ELF -> cache write
        if (!cache_hit) {
            std::printf("[Quma-Xe2] ZEBin cache MISS (%s): invoking in-process OpenCL.dll IGC JIT (%s)...\n",
                        tag, flags);
            if (!ocl.compile_to_zebin(cl_source, flags, dev_props.vendorId, zebin, strict_zero_spill)) {
                return false;
            }
            if (!audit.parse_zebin(zebin.data(), zebin.size())) {
                std::fprintf(stderr, "[Quma-Xe2] FATAL: failed to parse .ze_info from compiled ZEBin (%s)\n", tag);
                return false;
            }
        }

        // Phase 1 guard (#191/#192): Base-5 MoE kernels suffer -35..-39% regression in 256-GRF;
        // enforce keeping Base-5 kernels strictly inside mod_128grf!
        if (use_256_grf) {
            for (const auto & k : audit.kernels) {
                std::string low = k.name;
                for (char & c : low) c = (char) std::tolower((unsigned char) c);
                if (low.find("base5") != std::string::npos) {
                    std::fprintf(stderr,
                        "[Quma-Xe2] FATAL POLICY GUARD: Base-5 kernel '%s' MUST live in mod_128grf, NEVER mod_256grf (#191)!\n",
                        k.name.c_str());
                    if (strict_zero_spill) std::abort();
                    return false;
                }
            }
        }
        // 3. Mandatory .ze_info v1.73 zero-spill gate (aborts on spill_size > 0 or private_size > 0!)
        if (!audit.enforce_zero_spill(tag, strict_zero_spill, true)) return false;

        if (!cache_hit && !cache_dir.empty()) {
            ensure_dir(cache_dir);
            if (write_file_atomic(cpath, zebin.data(), zebin.size())) {
                std::printf("[Quma-Xe2] Cached ZEBin -> %s (%.1f KiB)\n", cpath.c_str(), zebin.size() / 1024.0);
            }
        }

        // 4. Load raw ZEBin ELF directly into Level Zero via ZE_MODULE_FORMAT_NATIVE (= 1)!
        ze_module_desc_t mdesc{};
        mdesc.stype        = ZE_STRUCTURE_TYPE_MODULE_DESC;
        mdesc.pNext        = nullptr;
        mdesc.format       = ZE_MODULE_FORMAT_NATIVE;
        mdesc.inputSize    = zebin.size();
        mdesc.pInputModule = zebin.data();
        mdesc.pBuildFlags  = nullptr;
        mdesc.pConstants   = nullptr;

        ze_module_build_log_handle_t blog = nullptr;
        ze_result_t r = l0.zeModuleCreate(hContext, hDevice, &mdesc, &out_mod, &blog);
        if (r != ZE_RESULT_SUCCESS) {
            std::fprintf(stderr, "[Quma-Xe2] zeModuleCreate(NATIVE, '%s') FAILED (0x%x)\n", tag, (unsigned) r);
            if (blog) {
                size_t lsz = 0;
                l0.zeModuleBuildLogGetString(blog, &lsz, nullptr);
                std::string lstr(lsz + 1, '\0');
                if (lsz > 0) l0.zeModuleBuildLogGetString(blog, &lsz, lstr.data());
                std::fprintf(stderr, "%s\n", lstr.c_str());
                l0.zeModuleBuildLogDestroy(blog);
            }
            return false;
        }
        if (blog) l0.zeModuleBuildLogDestroy(blog);
        if (out_audit) *out_audit = std::move(audit);
        return true;
    }

    // Create kernel handle from mod_128grf or mod_256grf and enforce L0 zero-spill cross-check!
    ze_kernel_handle_t create_kernel(ze_module_handle_t mod, const char * kernel_name,
                                     uint32_t gsx, uint32_t gsy = 1, uint32_t gsz = 1,
                                     bool strict_zero_spill = true) {
        ze_kernel_desc_t kdesc{};
        kdesc.stype       = ZE_STRUCTURE_TYPE_KERNEL_DESC;
        kdesc.pNext       = nullptr;
        kdesc.flags       = 0;
        kdesc.pKernelName = kernel_name;

        ze_kernel_handle_t k = nullptr;
        ze_result_t r = l0.zeKernelCreate(mod, &kdesc, &k);
        if (r != ZE_RESULT_SUCCESS || !k) {
            std::fprintf(stderr, "[Quma-Xe2] zeKernelCreate('%s') failed (0x%x)\n", kernel_name, (unsigned) r);
            return nullptr;
        }

        // Level Zero runtime spill/private cross-check
        ze_kernel_properties_t kprops{};
        kprops.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
        if (l0.zeKernelGetProperties(k, &kprops) == ZE_RESULT_SUCCESS) {
            if (strict_zero_spill && (kprops.spillMemSize > 0 || kprops.privateMemSize > 0)) {
                std::fprintf(stderr,
                    "[Quma-Xe2] FATAL L0 SPILL CHECK FAILED for '%s': spillMemSize=%u B, privateMemSize=%u B\n",
                    kernel_name, kprops.spillMemSize, kprops.privateMemSize);
                std::abort();
            }
        }
        if (l0.zeKernelSetGroupSize(k, gsx, gsy, gsz) != ZE_RESULT_SUCCESS) {
            std::fprintf(stderr, "[Quma-Xe2] zeKernelSetGroupSize('%s', %u,%u,%u) failed\n", kernel_name, gsx, gsy, gsz);
            l0.zeKernelDestroy(k);
            return nullptr;
        }
        const std::string key = std::string((mod == mod_256grf && mod_256grf != nullptr) ? "256:" : "128:") + kernel_name;
        kernels[key] = k;
        return k;
    }

    // ========================================================================
    // Fence-Synchronized Step Execution & Zero-Race Xe2StepMeta Ownership
    // ========================================================================
    void wait_and_reset_fence() {
        if (!fence_in_flight) return;
        ze_result_t r = l0.zeFenceHostSynchronize(hFence, UINT64_MAX);
        if (r != ZE_RESULT_SUCCESS) {
            std::fprintf(stderr, "[Quma-Xe2] zeFenceHostSynchronize failed (0x%x)\n", (unsigned) r);
            std::abort();
        }
        l0.zeFenceReset(hFence);
        fence_in_flight = false;
    }

    // Returns mutable pointer to pinned Xe2StepMeta ONLY after ensuring GPU is idle!
    Xe2StepMeta * lock_step_meta_for_write() {
        wait_and_reset_fence();
        return step_meta;
    }

    // Submit an immutable closed IN_ORDER command list (cl_verify[N], cl_draft[A], cl_commit)
    void submit_closed_cmdlist(ze_command_list_handle_t cl) {
        wait_and_reset_fence();
        ze_result_t r = l0.zeCommandQueueExecuteCommandLists(hQueue, 1, &cl, hFence);
        if (r != ZE_RESULT_SUCCESS) {
            std::fprintf(stderr, "[Quma-Xe2] zeCommandQueueExecuteCommandLists failed (0x%x)\n", (unsigned) r);
            std::abort();
        }
        fence_in_flight = true;
    }

    // Synchronous H2D / D2H / D2D / memset helpers via resettable cl_copy
    bool copy_sync(void * dst, const void * src, size_t bytes) {
        if (bytes == 0) return true;
        wait_and_reset_fence();
        l0.zeCommandListReset(cl_copy);
        if (l0.zeCommandListAppendMemoryCopy(cl_copy, dst, src, bytes, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) return false;
        if (l0.zeCommandListClose(cl_copy) != ZE_RESULT_SUCCESS) return false;
        submit_closed_cmdlist(cl_copy);
        wait_and_reset_fence();
        return true;
    }

    bool zero_device_sync(void * dst, size_t bytes) {
        if (bytes == 0) return true;
        wait_and_reset_fence();
        const uint32_t zero_pat = 0;
        l0.zeCommandListReset(cl_copy);
        if (l0.zeCommandListAppendMemoryFill(cl_copy, dst, &zero_pat, sizeof(zero_pat), bytes, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) return false;
        if (l0.zeCommandListClose(cl_copy) != ZE_RESULT_SUCCESS) return false;
        submit_closed_cmdlist(cl_copy);
        wait_and_reset_fence();
        return true;
    }

    void shutdown() {
        if (hQueue && hFence && fence_in_flight) wait_and_reset_fence();
        for (auto & kv : kernels) if (kv.second) l0.zeKernelDestroy(kv.second);
        kernels.clear();
        if (mod_128grf) { l0.zeModuleDestroy(mod_128grf); mod_128grf = nullptr; }
        if (mod_256grf) { l0.zeModuleDestroy(mod_256grf); mod_256grf = nullptr; }
        for (int n = 1; n <= XE2_MAX_VERIFY_N; ++n) {
            if (cl_verify[n]) { l0.zeCommandListDestroy(cl_verify[n]); cl_verify[n] = nullptr; }
        }
        for (int a = 1; a <= XE2_MAX_DRAFT_A; ++a) {
            if (cl_draft[a]) { l0.zeCommandListDestroy(cl_draft[a]); cl_draft[a] = nullptr; }
        }
        if (cl_commit)  { l0.zeCommandListDestroy(cl_commit);  cl_commit  = nullptr; }
        if (cl_prefill) { l0.zeCommandListDestroy(cl_prefill); cl_prefill = nullptr; }
        if (cl_copy)    { l0.zeCommandListDestroy(cl_copy);    cl_copy    = nullptr; }
        xray.destroy();
        alloc.free_all();
        step_meta = nullptr;
        if (hFence)   { l0.zeFenceDestroy(hFence);          hFence   = nullptr; }
        if (hQueue)   { l0.zeCommandQueueDestroy(hQueue);   hQueue   = nullptr; }
        if (hContext) { l0.zeContextDestroy(hContext);      hContext = nullptr; }
        ocl.unload();
        l0.unload();
    }

    ~Xe2Runtime() { shutdown(); }
};
