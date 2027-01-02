// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Host-only test; requires no ROCm, model weights, or GPU driver.
#include "../quma_ple.h"
#include <array>
#include <cassert>
#include <filesystem>
#include <fstream>

namespace fs = std::filesystem;

static void fixture(const fs::path & path, uint32_t dtype, bool truncate = false,
                    uint32_t nd = 2, uint64_t d2 = 1, bool add_long_key = false, uint64_t nt = 1) {
    std::ofstream f(path, std::ios::binary);
    auto put = [&](auto v) { f.write(reinterpret_cast<const char *>(&v), sizeof(v)); };
    auto str = [&](const char * s) { put(uint64_t(std::strlen(s))); f << s; };
    f << "GGUF";
    put(uint32_t(3));
    put(nt);
    put(uint64_t(add_long_key ? 2 : 1));
    if (add_long_key) {
        std::string long_key(300, 'k');
        put(uint64_t(long_key.size())); f.write(long_key.data(), (std::streamsize)long_key.size());
        put(uint32_t(4)); put(uint32_t(42));
    }
    str("general.alignment"); put(uint32_t(4)); put(uint32_t(256));
    str("per_layer_token_embd.weight");
    put(nd); put(uint64_t(128)); put(uint64_t(16));
    if (nd >= 3) put(d2);
    if (nd >= 4) put(uint64_t(1));
    put(dtype); put(uint64_t(0));
    if (nt > 1) {
        str("extra.weight");
        put(uint32_t(2)); put(uint64_t(128)); put(uint64_t(1));
        put(dtype); put(uint64_t(0));
    }
    const auto cur = (uint64_t) f.tellp();
    const uint64_t base = (cur + 255ULL) & ~255ULL;
    f.seekp((std::streamoff) base);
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
#ifdef _WIN32
    const auto pid = GetCurrentProcessId();
#else
    const auto pid = getpid();
#endif
    const auto path = fs::temp_directory_path() /
        ("quma-ple-" + std::to_string(pid) + ".gguf");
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
    assert(reader.open(path.u8string().c_str(), h, error) == QUMA_ERR_UNSUPPORTED);

    // 4D GGUF [128, 16, 1, 1] + >256-byte unrelated KV key must succeed and match 2D output.
    fixture(path, 20, false, 2, 1, false, 1);
    assert(reader.open(path.u8string().c_str(), h, error) == QUMA_OK);
    assert(reader.read_batch_ple(h, ids, 3, -1, -1, a.data()));
    reader.close();
    fixture(path, 20, false, 4, 1, true, 1);
    assert(reader.open(path.u8string().c_str(), h, error) == QUMA_OK);
    assert(reader.read_batch_ple(h, ids, 3, -1, -1, b.data()));
    assert(a == b);
    reader.close();

    // Non-unit trailing 4D dim and multi-tensor GGUF must be rejected cleanly.
    fixture(path, 20, false, 4, 2, false, 1);
    assert(reader.open(path.u8string().c_str(), h, error) == QUMA_ERR_INVALID_FORMAT);
    fixture(path, 20, false, 2, 1, false, 2);
    assert(reader.open(path.u8string().c_str(), h, error) == QUMA_ERR_INVALID_FORMAT);
    assert(error.find("single-tensor") != std::string::npos);

    // Verify with a non-page-aligned slice that the mapping outlives the FILE stream.
    fixture(path, 20u);
    const std::string path_utf8 = path.u8string();
    QumaFilePath mapped_path;
    assert(mapped_path.assign(path_utf8.c_str()));
    FILE * fp = mapped_path.open_stream();
    assert(fp);
    QumaReadMapping mapping;
    assert(!mapping.map(fp, 1ULL << 32, 1));
    const auto * view = mapping.map(fp, 1, 3);
    std::fclose(fp);
    assert(view && std::memcmp(view, "GUF", 3) == 0);
    mapping.reset();
    fs::remove(path);
    std::puts("PLE IQ4_NL/Q8_0, 4D, long-key, cache, alignment and format checks passed");
}
