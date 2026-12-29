// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Windows host test, independent of ROCm, weights and the graphics driver.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "../quma_ple_win.h"
#include <array>
#include <cassert>
#include <filesystem>
#include <fstream>

namespace fs = std::filesystem;

static void fixture(const fs::path & path, uint32_t dtype, bool truncate = false) {
    std::ofstream f(path, std::ios::binary);
    auto put = [&](auto v) { f.write(reinterpret_cast<const char *>(&v), sizeof(v)); };
    auto str = [&](const char * s) { put(uint64_t(std::strlen(s))); f << s; };
    f << "GGUF";
    put(uint32_t(3));
    put(uint64_t(1));
    put(uint64_t(1));
    str("general.alignment"); put(uint32_t(4)); put(uint32_t(256));
    str("per_layer_token_embd.weight");
    put(uint32_t(2)); put(uint64_t(128)); put(uint64_t(16));
    put(dtype); put(uint64_t(0));
    f.seekp(256);
    for (int r = 0; r < (truncate ? 15 : 16); ++r) {
        for (int b = 0; b < 4; ++b) {
            put(uint16_t(0x3800)); // scale = 0.5
            if (dtype == 8) {
                for (int j = 0; j < 32; ++j) put(int8_t(j - r - b));
            } else {
                for (int j = 0; j < 16; ++j) put(uint8_t(((15 - j) << 4) | j));
            }
        }
    }
    assert(f.good());
}

int main() {
    const auto path = fs::temp_directory_path() /
        ("quma-ple-" + std::to_string(GetCurrentProcessId()) + ".gguf");
    QumaHeader h{};
    for (int i = 0; i < 16; ++i) {
        h.ple_offsets[i] = i;
        h.ple_vocab_sizes[i] = 1;
    }
    QumaPleReader reader;
    std::string error;
    int32_t ids[3] = {1, 2, 3}, parents[3] = {-1, 0, 0};
    std::array<float, 3 * 2048> a{}, b{};
    for (uint32_t type : {20u, 8u}) {
        fixture(path, type);
        assert(reader.open(path.u8string().c_str(), h, error) == QUMA_OK);
        assert(reader.read_batch_ple(h, ids, 3, -1, -1, a.data(), parents));
        assert(reader.read_batch_ple(h, ids, 3, -1, -1, b.data()));
        assert(a == b);
        for (int r = 0; r < 16; ++r) {
            const float * row = a.data() + r * 128;
            if (type == 8) {
                for (int j = 0; j < 128; ++j)
                    assert(row[j] == 0.5f * (j % 32 - r - j / 32));
            } else {
                assert(row[0] == -63.5f && row[16] == 56.5f && row[127] == -63.5f);
            }
        }
        reader.close();
        fixture(path, type, true);
        assert(reader.open(path.u8string().c_str(), h, error) == QUMA_ERR_INVALID_FORMAT);
    }
    fixture(path, 2);
    assert(reader.open(path.u8string().c_str(), h, error) == QUMA_ERR_INVALID_FORMAT);
    fs::remove(path);
    std::puts("PLE IQ4_NL/Q8_0, cache, alignment and format checks passed");
}
