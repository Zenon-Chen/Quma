#pragma once
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>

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
