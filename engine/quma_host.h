#pragma once
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>

#if !defined(__HIP_DEVICE_COMPILE__) && (defined(__x86_64__) || defined(_M_X64))
#ifdef _WIN32
#include <intrin.h>
#endif
#include <immintrin.h>
#endif

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>

static inline bool quma_utf8_to_wide(const char * utf8, std::wstring & out) {
    if (!utf8 || !utf8[0]) { out.clear(); return false; }
    int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8, -1, nullptr, 0);
    if (n <= 0) return false;
    out.resize((size_t)n);
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8, -1, &out[0], n) <= 0) {
        out.clear();
        return false;
    }
    out.pop_back();
    return true;
}

using QumaReadHandle = HANDLE;
inline const QumaReadHandle QUMA_INVALID_READ_HANDLE = INVALID_HANDLE_VALUE;
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

using QumaReadHandle = int;
inline constexpr QumaReadHandle QUMA_INVALID_READ_HANDLE = -1;
static_assert(sizeof(off_t) >= 8, "Quma requires 64-bit file offsets");
#endif

class QumaFilePath {
public:
    bool assign(const char * path) {
#ifdef _WIN32
        return quma_utf8_to_wide(path, path_);
#else
        if (!path || !path[0]) return false;
        path_ = path;
        return true;
#endif
    }

    FILE * open_stream() const {
#ifdef _WIN32
        return _wfopen(path_.c_str(), L"rb");
#else
        return std::fopen(path_.c_str(), "rb");
#endif
    }

    QumaReadHandle open_random() const {
#ifdef _WIN32
        return CreateFileW(path_.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                           OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, nullptr);
#else
        const int fd = open(path_.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd >= 0) posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
        return fd;
#endif
    }

private:
#ifdef _WIN32
    std::wstring path_;
#else
    std::string path_;
#endif
};

static inline int quma_file_seek(FILE * fp, int64_t offset, int origin) {
#ifdef _WIN32
    return _fseeki64(fp, offset, origin);
#else
    return fseeko(fp, offset, origin);
#endif
}

static inline int64_t quma_file_tell(FILE * fp) {
#ifdef _WIN32
    return _ftelli64(fp);
#else
    return ftello(fp);
#endif
}

static inline void quma_close_read_handle(QumaReadHandle handle) {
#ifdef _WIN32
    CloseHandle(handle);
#else
    close(handle);
#endif
}

static inline bool quma_read_at(QumaReadHandle handle, uint8_t * dst, size_t len, uint64_t offset) {
#ifdef _WIN32
    OVERLAPPED ov{};
    ov.Offset = (DWORD) offset;
    ov.OffsetHigh = (DWORD) (offset >> 32);
    DWORD read = 0;
    return ReadFile(handle, dst, (DWORD) len, &read, &ov) && read == len;
#else
    while (len) {
        const ssize_t read = pread(handle, dst, len, (off_t) offset);
        if (read < 0 && errno == EINTR) continue;
        if (read <= 0) return false;
        dst += read;
        len -= (size_t) read;
        offset += (size_t) read;
    }
    return true;
#endif
}

class QumaReadMapping {
public:
    QumaReadMapping() = default;
    QumaReadMapping(const QumaReadMapping &) = delete;
    QumaReadMapping & operator=(const QumaReadMapping &) = delete;
    ~QumaReadMapping() { reset(); }

    const uint8_t * map(FILE * fp, uint64_t offset, uint64_t length) {
        reset();
        if (!fp || !length) return nullptr;
#ifdef _WIN32
        SYSTEM_INFO info{};
        GetSystemInfo(&info);
        const uint64_t granularity = info.dwAllocationGranularity;
#else
        const long page_size = sysconf(_SC_PAGE_SIZE);
        if (page_size <= 0) return nullptr;
        const uint64_t granularity = (uint64_t) page_size;
#endif
        const uint64_t delta = offset % granularity;
        const uint64_t aligned = offset - delta;
        if (length > (std::numeric_limits<size_t>::max)() - delta) return nullptr;
        const size_t bytes = (size_t) (length + delta);
#ifdef _WIN32
        HANDLE file = reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(fp)));
        if (file == INVALID_HANDLE_VALUE) return nullptr;
        HANDLE mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mapping) return nullptr;
        view_ = MapViewOfFile(mapping, FILE_MAP_READ, (DWORD) (aligned >> 32), (DWORD) aligned, bytes);
        CloseHandle(mapping);
#else
        const int fd = fileno(fp);
        if (fd < 0) return nullptr;
        struct stat file_info{};
        if (fstat(fd, &file_info) != 0 || file_info.st_size < 0) return nullptr;
        const uint64_t file_size = (uint64_t) file_info.st_size;
        if (offset > file_size || length > file_size - offset) return nullptr;
        void * view = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, (off_t) aligned);
        if (view != MAP_FAILED) {
            view_ = view;
            size_ = bytes;
        }
#endif
        return view_ ? static_cast<const uint8_t *>(view_) + delta : nullptr;
    }

    void reset() {
        if (!view_) return;
#ifdef _WIN32
        UnmapViewOfFile(view_);
#else
        munmap(view_, size_);
        size_ = 0;
#endif
        view_ = nullptr;
    }

private:
    void * view_ = nullptr;
#ifndef _WIN32
    size_t size_ = 0;
#endif
};

static inline float fp16_bits_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t out;
    if (e == 0) {
        if (m == 0) out = s;
        else {
            e = 1;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            m &= 0x3FFu;
            out = s | ((e + 112) << 23) | (m << 13);
        }
    } else if (e == 31) {
        out = s | 0x7F800000u | (m << 13);
    } else {
        out = s | ((e + 112) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

struct QumaVMemRange {
    void * addr;
    size_t len;
};

static inline void quma_prefetch_t0(const void * ptr) {
#if !defined(__HIP_DEVICE_COMPILE__) && (defined(__x86_64__) || defined(_M_X64))
    _mm_prefetch(reinterpret_cast<const char *>(ptr), _MM_HINT_T0);
#else
    (void) ptr;
#endif
}

static inline void quma_prefetch_vmem(const QumaVMemRange * ranges, size_t count) {
#if !defined(__HIP_DEVICE_COMPILE__)
    if (!ranges || count == 0) return;
#ifdef _WIN32
    using PrefetchVMemFn = BOOL (WINAPI *)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
    static const PrefetchVMemFn fn = []() -> PrefetchVMemFn {
        HMODULE h = GetModuleHandleW(L"kernel32.dll");
        return h ? reinterpret_cast<PrefetchVMemFn>(GetProcAddress(h, "PrefetchVirtualMemory")) : nullptr;
    }();
    if (!fn) return;
    WIN32_MEMORY_RANGE_ENTRY batch[64];
    size_t off = 0;
    while (off < count) {
        const size_t n = (count - off < 64) ? (count - off) : 64;
        for (size_t i = 0; i < n; ++i) {
            batch[i].VirtualAddress = ranges[off + i].addr;
            batch[i].NumberOfBytes  = ranges[off + i].len;
        }
        fn(GetCurrentProcess(), (ULONG_PTR) n, batch, 0);
        off += n;
    }
#else
    static const size_t page_sz = []() -> size_t {
        const long p = sysconf(_SC_PAGE_SIZE);
        return (p > 0) ? (size_t) p : 4096ULL;
    }();
    const size_t mask = ~(page_sz - 1);
    for (size_t i = 0; i < count; ++i) {
        if (!ranges[i].addr || ranges[i].len == 0) continue;
        const uintptr_t p0 = reinterpret_cast<uintptr_t>(ranges[i].addr);
        const uintptr_t a0 = p0 & mask;
        const size_t    al = (size_t)(p0 - a0) + ranges[i].len;
        (void) madvise(reinterpret_cast<void *>(a0), al, MADV_WILLNEED);
    }
#endif
#else
    (void) ranges; (void) count;
#endif
}

static inline bool quma_cpu_has_avx2_fma_f16c() {
#if !defined(__HIP_DEVICE_COMPILE__) && (defined(__x86_64__) || defined(_M_X64)) && (defined(__clang__) || defined(__GNUC__))
#ifdef _WIN32
    static const bool supported = []() -> bool {
        int r[4] = {};
        __cpuidex(r, 0, 0);
        if (r[0] < 7) return false;
        __cpuidex(r, 1, 0);
        const uint32_t ecx1 = (uint32_t) r[2];
        // FMA (12), OSXSAVE (27), AVX (28), F16C (29)
        const uint32_t req1 = (1u << 12) | (1u << 27) | (1u << 28) | (1u << 29);
        if ((ecx1 & req1) != req1) return false;
        const uint64_t xcr0 = _xgetbv(0);
        if ((xcr0 & 0x6ULL) != 0x6ULL) return false;
        __cpuidex(r, 7, 0);
        const uint32_t ebx7 = (uint32_t) r[1];
        return (ebx7 & (1u << 5)) != 0; // AVX2
    }();
    return supported;
#else
    static const bool supported =
        __builtin_cpu_supports("avx2") &&
        __builtin_cpu_supports("fma") &&
        __builtin_cpu_supports("f16c");
    return supported;
#endif
#else
    return false;
#endif
}

#if !defined(__HIP_DEVICE_COMPILE__) && (defined(__x86_64__) || defined(_M_X64)) && (defined(__clang__) || defined(__GNUC__))
__attribute__((target("avx2,fma,f16c")))
static inline void quma_unpack_f16_to_f32_f16c(const uint16_t * src, float * dst, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + i));
        const __m256  f = _mm256_cvtph_ps(h);
        _mm256_storeu_ps(dst + i, f);
    }
    for (; i < n; ++i) dst[i] = fp16_bits_to_f32(src[i]);
}

__attribute__((target("avx2,fma,f16c")))
static inline float quma_hsum256_avx2(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

__attribute__((target("avx2,fma,f16c")))
static inline void quma_dequant_sel_q8_256_avx2(const uint8_t * row_ptr, float * out_256) {
    for (int b = 0; b < 8; ++b) {
        const uint8_t * bp = row_ptr + b * 34;
        const uint16_t dh = (uint16_t) bp[0] | ((uint16_t) bp[1] << 8);
        const __m256 vd = _mm256_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) dh))));
        const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(bp + 2));
        const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(bp + 18));
        const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0));
        const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8)));
        const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1));
        const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8)));
        float * dst = out_256 + b * 32;
        _mm256_storeu_ps(dst +  0, _mm256_mul_ps(vd, f0));
        _mm256_storeu_ps(dst +  8, _mm256_mul_ps(vd, f1));
        _mm256_storeu_ps(dst + 16, _mm256_mul_ps(vd, f2));
        _mm256_storeu_ps(dst + 24, _mm256_mul_ps(vd, f3));
    }
}

__attribute__((target("avx2,fma,f16c")))
static inline void quma_dequant_sel_bf16_256_avx2(const uint16_t * row, float * out_256) {
    for (int i = 0; i < 256; i += 8) {
        const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i *>(row + i));
        const __m256i u = _mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16);
        _mm256_storeu_ps(out_256 + i, _mm256_castsi256_ps(u));
    }
}

__attribute__((target("avx2,fma,f16c")))
static inline void quma_dequant_sel_q4_256_avx2(const uint8_t * row_ptr, float * out_256) {
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m128i bias8   = _mm_set1_epi8(8);
    for (int b = 0; b < 8; ++b) {
        const uint8_t * bp = row_ptr + b * 18;
        const uint16_t dh = (uint16_t) bp[0] | ((uint16_t) bp[1] << 8);
        const __m256 vd = _mm256_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) dh))));
        const __m128i q  = _mm_loadu_si128(reinterpret_cast<const __m128i *>(bp + 2));
        const __m128i lo = _mm_sub_epi8(_mm_and_si128(q, mask_lo), bias8);
        const __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), mask_lo), bias8);
        float * dst = out_256 + b * 32;
        _mm256_storeu_ps(dst +  0, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo))));
        _mm256_storeu_ps(dst +  8, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)))));
        _mm256_storeu_ps(dst + 16, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi))));
        _mm256_storeu_ps(dst + 24, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)))));
    }
}

__attribute__((target("avx2,fma,f16c")))
static inline void quma_mul256_avx2(const float * a, const float * b, float * out) {
    for (int r = 0; r < 256; r += 8) {
        _mm256_storeu_ps(out + r, _mm256_mul_ps(_mm256_loadu_ps(a + r), _mm256_loadu_ps(b + r)));
    }
}

__attribute__((target("avx2,fma,f16c")))
static inline void quma_selector_dots_16x256_avx2(
        const float * __restrict__ cond_256,
        const float succ_buf[16][256],
        const float * __restrict__ uval,
        float * __restrict__ out_16) {
    for (int j = 0; j < 16; j += 4) {
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        const float * s0 = succ_buf[j + 0];
        const float * s1 = succ_buf[j + 1];
        const float * s2 = succ_buf[j + 2];
        const float * s3 = succ_buf[j + 3];
        for (int r = 0; r < 256; r += 8) {
            const __m256 c = _mm256_loadu_ps(cond_256 + r);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(s0 + r), c, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(s1 + r), c, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(s2 + r), c, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(s3 + r), c, a3);
        }
        out_16[j + 0] = quma_hsum256_avx2(a0) + uval[j + 0];
        out_16[j + 1] = quma_hsum256_avx2(a1) + uval[j + 1];
        out_16[j + 2] = quma_hsum256_avx2(a2) + uval[j + 2];
        out_16[j + 3] = quma_hsum256_avx2(a3) + uval[j + 3];
    }
}

__attribute__((target("avx2,fma,f16c")))
static inline void quma_dequant_iq4nl_128_avx2(const uint8_t * blk_buf, float * dst) {
    const __m128i lut = _mm_setr_epi8(
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113);
    const __m128i mlo = _mm_set1_epi8(0x0F);
    for (int b = 0; b < 4; ++b) {
        const uint8_t * bp = blk_buf + b * 18;
        const uint16_t dh = (uint16_t) bp[0] | ((uint16_t) bp[1] << 8);
        const __m256 vd = _mm256_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) dh))));
        const __m128i q  = _mm_loadu_si128(reinterpret_cast<const __m128i *>(bp + 2));
        const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(q, mlo));
        const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q, 4), mlo));
        float * out = dst + b * 32;
        _mm256_storeu_ps(out +  0, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo))));
        _mm256_storeu_ps(out +  8, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)))));
        _mm256_storeu_ps(out + 16, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi))));
        _mm256_storeu_ps(out + 24, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)))));
    }
}
#endif

static inline void quma_unpack_f16_to_f32(const uint16_t * src, float * dst, int n) {
#if !defined(__HIP_DEVICE_COMPILE__) && (defined(__x86_64__) || defined(_M_X64)) && (defined(__clang__) || defined(__GNUC__))
    if (quma_cpu_has_avx2_fma_f16c()) {
        quma_unpack_f16_to_f32_f16c(src, dst, n);
        return;
    }
#endif
    for (int i = 0; i < n; ++i) dst[i] = fp16_bits_to_f32(src[i]);
}

static inline void quma_dequant_iq4nl_128(const uint8_t * blk_buf, float * dst, const int8_t kvals[16]) {
#if !defined(__HIP_DEVICE_COMPILE__) && (defined(__x86_64__) || defined(_M_X64)) && (defined(__clang__) || defined(__GNUC__))
    if (quma_cpu_has_avx2_fma_f16c()) {
        quma_dequant_iq4nl_128_avx2(blk_buf, dst);
        return;
    }
#endif
    for (int b = 0; b < 4; ++b) {
        const uint8_t * bp = blk_buf + b * 18;
        const uint16_t dh = (uint16_t) bp[0] | ((uint16_t) bp[1] << 8);
        const float d = fp16_bits_to_f32(dh);
        const uint8_t * qs = bp + 2;
        for (int j = 0; j < 16; ++j) {
            dst[b * 32 + j]      = d * (float) kvals[qs[j] & 0x0F];
            dst[b * 32 + 16 + j] = d * (float) kvals[qs[j] >> 4];
        }
    }
}
