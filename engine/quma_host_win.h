#pragma once
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#include <windows.h>
#include <cstdint>
#include <cstring>
#include <string>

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
