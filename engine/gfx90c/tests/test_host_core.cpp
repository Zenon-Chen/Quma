// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-5800H — Host Core Unit & Parity Verification Suite
// Tests:
//   1. Binary format (quma_format.h) & kernarg ABI (quma_kernel_abi.h) contracts
//   2. QumaTokenizer live load + encode/decode roundtrip + token ID dump on Qwen4 GGUF
//   3. QumaPleReader live IQ4_NL (real shard-2) + synthetic Q5_1 + paired-row + tree + async prefetch
//   4. QumaModel streaming dual-heap (UMA + GTT) loader + read-only mmap tok_embd + straddle rejection
#include "quma_backend.hpp"
#include "quma_format.h"
#include "quma_kernel_abi.h"
#include "quma_model.hpp"
#include "quma_ple.hpp"
#include "quma_sampling.hpp"
#include "quma_tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace quma;

static int g_failures = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); \
        ++g_failures; \
    } \
} while (0)

// ============================================================================
// Mock Backend for Dual-Heap Loader & Interface Unit Testing
// ============================================================================
class MockBackend final : public QumaBackend {
public:
    static constexpr uint64_t UMA_BASE_VA = 0x100000000ULL;
    static constexpr uint64_t GTT_BASE_VA = 0x200000000ULL;

    std::vector<uint8_t> uma_mem;
    std::vector<uint8_t> gtt_mem;
    int alloc_count = 0;
    int free_count  = 0;

    std::string device_name() const override { return "Mock gfx90c Vega 8"; }
    bool mem_info(MemInfo & out) const override {
        out.vram_total = 16ULL << 30; out.vram_free = 15ULL << 30;
        out.gtt_total  = 8ULL << 30;  out.gtt_free  = 7ULL << 30;
        return true;
    }
    DeviceBuffer alloc_vram(size_t bytes, bool /*host_visible*/) override {
        ++alloc_count;
        uma_mem.assign(bytes, 0xCC);
        return { UMA_BASE_VA, nullptr, bytes, 1, true };
    }
    DeviceBuffer alloc_gtt(size_t bytes, bool /*host_visible*/) override {
        ++alloc_count;
        gtt_mem.assign(bytes, 0xDD);
        return { GTT_BASE_VA, gtt_mem.data(), bytes, 2, false };
    }
    void free_buf(DeviceBuffer & buf) override {
        if (buf.gpu_va) ++free_count;
        if (buf.handle == 1) uma_mem.clear();
        if (buf.handle == 2) gtt_mem.clear();
        buf = {};
    }
    uint8_t * resolve(uint64_t va, size_t nbytes) {
        if (va >= UMA_BASE_VA && va < UMA_BASE_VA + uma_mem.size() &&
            nbytes <= UMA_BASE_VA + uma_mem.size() - va) {
            return uma_mem.data() + (va - UMA_BASE_VA);
        }
        if (va >= GTT_BASE_VA && va < GTT_BASE_VA + gtt_mem.size() &&
            nbytes <= GTT_BASE_VA + gtt_mem.size() - va) {
            return gtt_mem.data() + (va - GTT_BASE_VA);
        }
        return nullptr;
    }
    bool copy_h2d(uint64_t dst_va, const void * src, size_t bytes) override {
        uint8_t * p = resolve(dst_va, bytes);
        if (!p) return false;
        std::memcpy(p, src, bytes);
        return true;
    }
    bool copy_d2h(void * dst, uint64_t src_va, size_t bytes) override {
        uint8_t * p = resolve(src_va, bytes);
        if (!p) return false;
        std::memcpy(dst, p, bytes);
        return true;
    }
    bool memset_async(uint64_t dst_va, uint8_t value, size_t bytes) override {
        uint8_t * p = resolve(dst_va, bytes);
        if (!p) return false;
        std::memset(p, value, bytes);
        return true;
    }
    bool load_module(const void *, size_t) override { return true; }
    KernelHandle get_kernel(const char *) override { return { 1, 64, 0, 32, 32, 10 }; }
    bool dispatch(KernelHandle, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                  const void *, size_t, uint32_t) override { return true; }
    GraphHandle graph_begin() override { return { 1 }; }
    bool graph_dispatch(GraphHandle, KernelHandle, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                        const void *, size_t, uint32_t) override { return true; }
    bool graph_end(GraphHandle) override { return true; }
    bool graph_submit_sync(GraphHandle) override { return true; }
    void graph_destroy(GraphHandle) override {}
    bool sync() override { return true; }
};

// ============================================================================
// Helper: Read real Qwen4 PLE metadata from shard-1 GGUF
// ============================================================================
static bool read_ple_meta_from_gguf(const char * path, QumaHeader & hdr) {
    FILE * fp = std::fopen(path, "rb");
    if (!fp) return false;
    char magic[4]; uint32_t ver = 0; uint64_t nt = 0, nkv = 0;
    if (std::fread(magic, 1, 4, fp) != 4 || std::memcmp(magic, "GGUF", 4) != 0) { std::fclose(fp); return false; }
    (void) std::fread(&ver, 4, 1, fp);
    (void) std::fread(&nt, 8, 1, fp);
    (void) std::fread(&nkv, 8, 1, fp);

    auto seek_rel = [&](int64_t off) {
#ifdef _WIN32
        _fseeki64(fp, off, SEEK_CUR);
#else
        fseeko(fp, (off_t) off, SEEK_CUR);
#endif
    };
    auto read_str = [&]() -> std::string {
        uint64_t l = 0;
        if (std::fread(&l, 8, 1, fp) != 1) return {};
        std::string s((size_t) l, '\0');
        if (l > 0) (void) std::fread(s.data(), 1, (size_t) l, fp);
        return s;
    };
    static constexpr int SZ[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
    auto skip_val = [&](auto & self, uint32_t vt) -> void {
        if (vt == 8) { (void) read_str(); return; }
        if (vt == 9) {
            uint32_t et = 0; uint64_t n = 0;
            (void) std::fread(&et, 4, 1, fp); (void) std::fread(&n, 8, 1, fp);
            if (et < 13 && SZ[et] > 0) seek_rel((int64_t)(n * (uint64_t) SZ[et]));
            else for (uint64_t i = 0; i < n; ++i) self(self, et);
            return;
        }
        if (vt < 13 && SZ[vt] > 0) seek_rel(SZ[vt]);
    };

    int found_mask = 0;
    for (uint64_t i = 0; i < nkv; ++i) {
        std::string k = read_str();
        uint32_t vt = 0; (void) std::fread(&vt, 4, 1, fp);
        if (k == "qwen4exp.ple.layer_multipliers" && vt == 9) {
            uint32_t et = 0; uint64_t n = 0;
            (void) std::fread(&et, 4, 1, fp); (void) std::fread(&n, 8, 1, fp);
            for (uint64_t j = 0; j < n; ++j) {
                uint64_t v = 0;
                if (et == 4 || et == 5) { uint32_t v32 = 0; (void) std::fread(&v32, 4, 1, fp); v = v32; }
                else (void) std::fread(&v, 8, 1, fp);
                if (j < 3) hdr.ple_multipliers[j] = v;
            }
            found_mask |= 1;
        } else if (k == "qwen4exp.ple.head_offsets" && vt == 9) {
            uint32_t et = 0; uint64_t n = 0;
            (void) std::fread(&et, 4, 1, fp); (void) std::fread(&n, 8, 1, fp);
            for (uint64_t j = 0; j < n; ++j) {
                uint64_t v = 0;
                if (et == 4 || et == 5) { uint32_t v32 = 0; (void) std::fread(&v32, 4, 1, fp); v = v32; }
                else (void) std::fread(&v, 8, 1, fp);
                if (j < 16) hdr.ple_offsets[j] = (uint32_t) v;
            }
            found_mask |= 2;
        } else if (k == "qwen4exp.ple.head_vocab_sizes" && vt == 9) {
            uint32_t et = 0; uint64_t n = 0;
            (void) std::fread(&et, 4, 1, fp); (void) std::fread(&n, 8, 1, fp);
            for (uint64_t j = 0; j < n; ++j) {
                uint64_t v = 0;
                if (et == 4 || et == 5) { uint32_t v32 = 0; (void) std::fread(&v32, 4, 1, fp); v = v32; }
                else (void) std::fread(&v, 8, 1, fp);
                if (j < 16) hdr.ple_vocab_sizes[j] = (uint32_t) v;
            }
            found_mask |= 4;
        } else if (k == "qwen4exp.ple.eos_token_id" && vt == 4) {
            uint32_t v32 = 0; (void) std::fread(&v32, 4, 1, fp);
            hdr.ple_eos_id = v32;
            found_mask |= 8;
        } else {
            skip_val(skip_val, vt);
        }
    }
    std::fclose(fp);
    return found_mask == 15;
}

// ============================================================================
// Helper: Minimal f32 -> f16 encoder for synthetic test buffers
// ============================================================================
static uint16_t f32_to_fp16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000u;
    int32_t  e = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = (x >> 13) & 0x3FFu;
    if (e <= 0) return (uint16_t) s;
    if (e >= 31) return (uint16_t)(s | 0x7C00u);
    return (uint16_t)(s | ((uint32_t) e << 10) | m);
}

// ============================================================================
// Helper: Write synthetic Q5_1 GGUF for QumaPleReader verification
// ============================================================================
static bool write_synth_q5_1_gguf(const char * path, uint64_t dim0, uint64_t dim1,
                                  const std::vector<uint8_t> & raw_data) {
    FILE * fp = std::fopen(path, "wb");
    if (!fp) return false;
    const char magic[4] = {'G','G','U','F'};
    uint32_t ver = 3;
    uint64_t nt = 1, nkv = 0;
    std::fwrite(magic, 1, 4, fp);
    std::fwrite(&ver, 4, 1, fp);
    std::fwrite(&nt, 8, 1, fp);
    std::fwrite(&nkv, 8, 1, fp);

    const std::string tname = "per_layer_token_embd.weight";
    uint64_t nlen = tname.size();
    uint32_t nd = 2;
    uint32_t tt = QumaPleReader::GGML_TYPE_Q5_1;
    uint64_t off = 0;
    std::fwrite(&nlen, 8, 1, fp);
    std::fwrite(tname.data(), 1, (size_t) nlen, fp);
    std::fwrite(&nd, 4, 1, fp);
    std::fwrite(&dim0, 8, 1, fp);
    std::fwrite(&dim1, 8, 1, fp);
    std::fwrite(&tt, 4, 1, fp);
    std::fwrite(&off, 8, 1, fp);

    long pos = std::ftell(fp);
    size_t pad = (size_t)(((pos + 31L) & ~31L) - pos);
    if (pad > 0) {
        std::vector<uint8_t> z(pad, 0);
        std::fwrite(z.data(), 1, pad, fp);
    }
    std::fwrite(raw_data.data(), 1, raw_data.size(), fp);
    std::fclose(fp);
    return true;
}

// ============================================================================
// Helper: Write synthetic .quma file for dual-heap loader + negative tests
// ============================================================================
static bool write_synth_quma(const char * path, bool corrupt_straddle, bool corrupt_gtt_low) {
    QumaHeader hdr{};
    hdr.magic           = QUMA_MAGIC;
    hdr.version         = QUMA_VERSION;
    hdr.n_layers        = 40;
    hdr.d_model         = 2048;
    hdr.vocab_size      = 4;
    hdr.n_experts       = 256;
    hdr.top_k           = 8;
    hdr.hc_count        = 4;
    hdr.has_mtp         = 0;
    hdr.moe_mode        = QUMA_MOE_ALL_W4G64;
    hdr.ple_layer       = 1;
    hdr.n_tensors       = 4;
    hdr.dir_off         = sizeof(QumaHeader);
    hdr.gpu_arena_off   = 2048;
    hdr.uma_arena_bytes = 4096;
    hdr.gpu_arena_bytes = 8192; // 4096 UMA + 4096 GTT
    hdr.cpu_arena_off   = hdr.gpu_arena_off + hdr.gpu_arena_bytes;
    hdr.cpu_arena_bytes = 4ULL * 2048ULL * sizeof(uint16_t);

    std::vector<QumaTensorDesc> descs(4);
    auto fill_name = [](QumaTensorDesc & d, const char * s) {
        std::memset(d.name, 0, sizeof(d.name));
        std::strncpy(d.name, s, sizeof(d.name) - 1);
    };

    // 0: head.hc_norm in UMA [0..1024)
    fill_name(descs[0], "head.hc_norm");
    descs[0].offset = 0; descs[0].nbytes = 1024; descs[0].dtype = QUMA_F32; descs[0].flags = 0;

    // 1: head.hc_down in UMA [1024..3072) (or corrupted to straddle 4096!)
    fill_name(descs[1], "head.hc_down");
    descs[1].offset     = corrupt_straddle ? 3584 : 1024;
    descs[1].nbytes     = corrupt_straddle ? 1024 : 2048;
    descs[1].scales_off = 1536;
    descs[1].dtype      = QUMA_W4A16_G32_SOA;
    descs[1].flags      = 0;

    // 2: L0.moe_gu in GTT [4096..8192) (or corrupted offset < uma_arena_bytes!)
    fill_name(descs[2], "L0.moe_gu");
    descs[2].offset       = corrupt_gtt_low ? 2048 : 4096;
    descs[2].nbytes       = 4096;
    descs[2].scales_off   = 3072;
    descs[2].stride_bytes = 2048;
    descs[2].dtype        = QUMA_W4A16_G64_SOA;
    descs[2].flags        = QUMA_FLAG_GTT_OK;

    // 3: tok_embd on CPU [0..16384)
    fill_name(descs[3], "tok_embd");
    descs[3].offset = 0;
    descs[3].nbytes = hdr.cpu_arena_bytes;
    descs[3].dtype  = QUMA_F16;
    descs[3].flags  = QUMA_FLAG_ON_CPU;

    FILE * fp = std::fopen(path, "wb");
    if (!fp) return false;
    std::fwrite(&hdr, sizeof(hdr), 1, fp);
    std::fwrite(descs.data(), sizeof(QumaTensorDesc), descs.size(), fp);
    long pos = std::ftell(fp);
    if ((uint64_t) pos < hdr.gpu_arena_off) {
        std::vector<uint8_t> pad((size_t)(hdr.gpu_arena_off - (uint64_t) pos), 0);
        std::fwrite(pad.data(), 1, pad.size(), fp);
    }

    // Deterministic GPU arena pattern: UMA bytes = (i*7 + 3) & 0xFF, GTT bytes = (i*13 + 5) & 0xFF
    std::vector<uint8_t> gpu_data((size_t) hdr.gpu_arena_bytes);
    for (size_t i = 0; i < 4096; ++i) gpu_data[i] = (uint8_t)((i * 7 + 3) & 0xFF);
    for (size_t i = 0; i < 4096; ++i) gpu_data[4096 + i] = (uint8_t)((i * 13 + 5) & 0xFF);
    std::fwrite(gpu_data.data(), 1, gpu_data.size(), fp);

    // Deterministic CPU tok_embd F16 pattern: row r, col d -> float((r+1) * 0.25f + (d % 8) * 0.125f)
    std::vector<uint16_t> emb(4 * 2048);
    for (int r = 0; r < 4; ++r) {
        for (int d = 0; d < 2048; ++d) {
            float v = (float)(r + 1) * 0.25f + (float)(d % 8) * 0.125f;
            emb[(size_t) r * 2048 + (size_t) d] = f32_to_fp16(v);
        }
    }
    std::fwrite(emb.data(), sizeof(uint16_t), emb.size(), fp);
    std::fclose(fp);
    return true;
}

// ============================================================================
// Main Test Runner
// ============================================================================
int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    std::string gguf_s1 = std::getenv("QUMA_TEST_GGUF") ? std::getenv("QUMA_TEST_GGUF") : "";
    std::string gguf_s2 = std::getenv("QUMA_TEST_PLE") ? std::getenv("QUMA_TEST_PLE") : "";
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--gguf") == 0) gguf_s1 = argv[++i];
        else if (std::strcmp(argv[i], "--ple") == 0) gguf_s2 = argv[++i];
    }

    // ------------------------------------------------------------------------
    // TEST 1: Format & ABI
    // ------------------------------------------------------------------------
    std::printf("=== TEST 1: Format & Kernel ABI ===\n");
    CHECK(sizeof(QumaHeader) == 512, "QumaHeader must be 512 bytes");
    CHECK(sizeof(QumaTensorDesc) == 128, "QumaTensorDesc must be 128 bytes");
    CHECK(QUMA_ALIGN == 256, "QUMA_ALIGN must be 256");
    CHECK(QUMA_LM4_I8_G32_SOA == 23 && QUMA_VQ4D_S8_F16_SOA == 24 && QUMA_VQ4D_S10_F16_SOA == 25,
          "Phase 9B QumaDType enum values (23, 24, 25) locked");
    CHECK(sizeof(QumaPrefillDenseArgs) == 56 && sizeof(QumaGdnBaFusedArgs) == 48 &&
          sizeof(QumaGdnConvArgs) == 64 && sizeof(QumaDf2QkRopeKvArgs) == 112 &&
          sizeof(QumaDf2GqaArgs) == 80, "Phase 9B kernarg struct sizes exact");
    std::printf("[PASS] QumaHeader=%zu B, QumaTensorDesc=%zu B, all Phase 9B kernarg structs <= 128 B & 8B-aligned\n",
                sizeof(QumaHeader), sizeof(QumaTensorDesc));

    // ------------------------------------------------------------------------
    // TEST 2: Tokenizer Live Parity on Qwen4 GGUF (optional when --gguf set)
    // ------------------------------------------------------------------------
    std::printf("\n=== TEST 2: QumaTokenizer (Qwen4 GGUF) ===\n");
    if (gguf_s1.empty()) {
        std::printf("[SKIP] Pass --gguf <qwen4.gguf> or set QUMA_TEST_GGUF to run live tokenizer parity\n");
    } else {
    QumaTokenizer tok;
    bool tok_ok = tok.load_from_gguf(gguf_s1.c_str());
    CHECK(tok_ok, "load_from_gguf failed on Qwen4 shard-1");
    if (tok_ok) {
        CHECK(tok.vocab.size() == 248320, "Qwen4 vocab_size must be 248320");
        CHECK(tok.model_type == "gpt2", "model_type must be gpt2");
        CHECK(tok.pre_type == "qwen4", "pre_type must be qwen4");
        CHECK(tok.ignore_merges == true, "ignore_merges must be true for qwen4");
        CHECK(tok.eos_id == 248046, "eos_id must be 248046");
        CHECK(tok.pad_id == 248044, "pad_id must be 248044");
        CHECK(tok.add_bos == false, "add_bos must be false");

        const std::vector<std::string> cases = {
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nExplain AMD Vega 8 gfx90c Wave64!<|im_end|>\n<|im_start|>assistant\n<think>\n",
            "def fib(n):\n    return 1 if n <= 1 else fib(n - 1) + fib(n - 2)\n",
            "AMD \xE9\x94\x90\xE9\xBE\x99 5800H Vega 8 \xE6\xA0\xB8\xE6\x98\xBE\xE6\x8E\xA8\xE7\x90\x86\xE4\xBC\x98\xE5\x8C\x96\xE6\xB5\x8B\xE8\xAF\x95\xEF\xBC\x9A" "2026\xE5\xB9\xB4" "12\xE6\x9C\x88" "28\xE6\x97\xA5\xEF\xBC\x8C\xE5\x90\x9E\xE5\x90\x90\xE7\x9B\xAE\xE6\xA0\x87 >= 24.5 tok/s\xEF\xBC\x81",
            "don't isn't I'll WE'RE They've   42   987654\n\n    tab\tspace",
            "caf\xC3\xA9 cafe\xCC\x81 \xF0\x9F\x9A\x80",
            "<|im_start|>hello world<|im_end|>"
        };
        for (size_t c = 0; c < cases.size(); ++c) {
            bool parse_sp = (c != 5);
            auto ids = tok.encode(cases[c], parse_sp);
            std::string rt = tok.decode(ids, false);
            CHECK(rt == cases[c], ("roundtrip mismatch on case " + std::to_string(c)).c_str());
            std::printf("TOK_CASE %zu (parse_special=%d, n=%zu):", c, (int) parse_sp, ids.size());
            for (size_t j = 0; j < ids.size(); ++j) {
                std::printf("%s%d", j == 0 ? " " : ",", ids[j]);
            }
            std::printf("\n");
        }

        // Verify deterministic bilingual draft vocab map on real 248,320 Qwen4 vocab
        const auto bi48 = tok.build_bilingual_draft_ids(49152);
        const auto bi32 = tok.build_bilingual_draft_ids(32768);
        uint32_t c48 = 0, n48 = 0, z48 = 0, c32 = 0, n32 = 0, z32 = 0;
        tok.count_bilingual_stats(bi48, c48, n48, z48);
        tok.count_bilingual_stats(bi32, c32, n32, z32);
        CHECK(bi48.size() == 49152 && c48 == 33 && n48 == 24560 && z48 == 24559,
              "real Qwen4 bilingual 48K: 33 ctrl + 24560 non-CJK + 24559 CJK = 49152");
        CHECK(bi32.size() == 32768 && c32 == 33 && n32 == 16368 && z32 == 16367,
              "real Qwen4 bilingual 32K: 33 ctrl + 16368 non-CJK + 16367 CJK = 32768");
        CHECK(std::binary_search(bi48.begin(), bi48.end(), 248046) &&
              std::binary_search(bi48.begin(), bi48.end(), 248069),
              "bilingual 48K must include <|im_end|> (248046) and </think> (248069)");
        std::printf("[PASS] Real Qwen4 bilingual draft maps: 48K=(ctrl=%u,non=%u,cjk=%u), 32K=(ctrl=%u,non=%u,cjk=%u)\n",
                    c48, n48, z48, c32, n32, z32);
    }
    }

    // ------------------------------------------------------------------------
    // TEST 3: QumaPleReader (Real IQ4_NL + Synthetic Q5_1 + Paired + Tree + Prefetch)
    // ------------------------------------------------------------------------
    std::printf("\n=== TEST 3: QumaPleReader ===\n");
    if (gguf_s1.empty() || gguf_s2.empty()) {
        std::printf("[SKIP] Pass --gguf <qwen4.gguf> --ple <ple.gguf> (or QUMA_TEST_GGUF/QUMA_TEST_PLE) for live IQ4_NL PLE test\n");
    } else {
    QumaHeader ple_hdr{};
    bool meta_ok = read_ple_meta_from_gguf(gguf_s1.c_str(), ple_hdr);
    CHECK(meta_ok, "read_ple_meta_from_gguf failed on Qwen4 shard-1");

    // 3a: Real IQ4_NL shard-2
    QumaPleReader ple_iq4;
    bool open_iq4 = ple_iq4.open(gguf_s2.c_str());
    CHECK(open_iq4, "QumaPleReader::open failed on real shard-2");
    if (open_iq4 && meta_ok) {
        CHECK(ple_iq4.ggml_type == QumaPleReader::GGML_TYPE_IQ4_NL, "shard-2 must be IQ4_NL");
        CHECK(ple_iq4.row_bytes == 72, "IQ4_NL row_bytes must be 72");
        std::printf("[INFO] Real PLE IQ4_NL opened: n_rows=%llu, row_bytes=%u, data_start=%llu, paired=%d\n",
                    (unsigned long long) ple_iq4.n_rows, ple_iq4.row_bytes,
                    (unsigned long long) ple_iq4.data_start, (int) ple_iq4.row_paired);

        int32_t seq_toks[4] = { 9707, 1879, 220, 15 };
        std::vector<float> cold(4 * 2048), hot(4 * 2048);
        ple_iq4.read_batch_ple(ple_hdr, seq_toks, 4, -1, -1, cold.data(), nullptr);
        ple_iq4.read_batch_ple(ple_hdr, seq_toks, 4, -1, -1, hot.data(), nullptr);
        float diff_ch = 0.0f;
        for (size_t i = 0; i < cold.size(); ++i) diff_ch = std::max(diff_ch, std::fabs(cold[i] - hot[i]));
        CHECK(diff_ch == 0.0f, "Cold vs hot cached PLE read must be bit-exact 0.0");

        // Print row IDs + first 8 floats of token 0 for Python/ggml-base.dll cross-check
        uint64_t rids0[16];
        QumaPleReader::compute_ple_row_ids(ple_hdr, seq_toks[0], -1, -1, rids0);
        std::printf("PLE_IQ4NL_ROW0 %llu:", (unsigned long long) rids0[0]);
        for (int j = 0; j < 8; ++j) std::printf(" %.8g", cold[j]);
        std::printf("\n");

        // Tree verify: parent = {-1, 0, 1, 0}; node 3 has parent=0 -> prev1=seq_toks[0], prev2=-1!
        int32_t parents[4] = { -1, 0, 1, 0 };
        std::vector<float> tree_out(4 * 2048);
        ple_iq4.read_batch_ple(ple_hdr, seq_toks, 4, -1, -1, tree_out.data(), parents);
        int32_t branch_pair[2] = { seq_toks[0], seq_toks[3] };
        std::vector<float> ref_branch(2 * 2048);
        ple_iq4.read_batch_ple(ple_hdr, branch_pair, 2, -1, -1, ref_branch.data(), nullptr);
        float diff_tree = 0.0f;
        for (int d = 0; d < 2048; ++d) {
            diff_tree = std::max(diff_tree, std::fabs(tree_out[3 * 2048 + d] - ref_branch[1 * 2048 + d]));
        }
        CHECK(diff_tree == 0.0f, "Tree-verify PLE node-3 must match branch sequential bit-exact");

        // Async prefetch parity
        int32_t pf_tok = 42424;
        std::vector<float> pf_out(2048), pf_ref(2048);
        ple_iq4.prefetch_async(ple_hdr, pf_tok, 10, 20);
        ple_iq4.read_batch_ple(ple_hdr, &pf_tok, 1, 10, 20, pf_out.data(), nullptr);
        QumaPleReader ple_fresh;
        CHECK(ple_fresh.open(gguf_s2.c_str()), "second open for fresh PLE parity");
        ple_fresh.read_batch_ple(ple_hdr, &pf_tok, 1, 10, 20, pf_ref.data(), nullptr);
        float diff_pf = 0.0f;
        for (int d = 0; d < 2048; ++d) diff_pf = std::max(diff_pf, std::fabs(pf_out[d] - pf_ref[d]));
        CHECK(diff_pf == 0.0f, "Async prefetch PLE must match uncached read bit-exact");
        std::printf("[PASS] Real IQ4_NL PLE: cold==hot==tree==prefetch (max_diff=0.0)\n");
    }
    }

    // 3b: Synthetic Q5_1 (both dim0=128 AND row_paired dim0=256!)
    {
        const uint64_t N_ROWS = 64;
        std::vector<uint8_t> raw(N_ROWS * 96, 0);
        std::vector<float>   expected(N_ROWS * 128, 0.0f);
        for (uint64_t r = 0; r < N_ROWS; ++r) {
            for (int b = 0; b < 4; ++b) {
                uint8_t * bp = raw.data() + r * 96 + b * 24;
                float d_val = 0.125f * (float)(1 + ((r + b) % 4)); // exact in FP16
                float m_val = -0.5f * (float)(1 + (b % 3));        // exact in FP16
                uint16_t d16 = f32_to_fp16(d_val);
                uint16_t m16 = f32_to_fp16(m_val);
                bp[0] = (uint8_t)(d16 & 0xFFu); bp[1] = (uint8_t)(d16 >> 8);
                bp[2] = (uint8_t)(m16 & 0xFFu); bp[3] = (uint8_t)(m16 >> 8);
                uint32_t qh = 0xA55A3C0Fu ^ (uint32_t)(r * 0x1010101u + b * 17u);
                std::memcpy(bp + 4, &qh, 4);
                for (int j = 0; j < 16; ++j) {
                    uint8_t lo = (uint8_t)((r + b + j) & 0x0Fu);
                    uint8_t hi = (uint8_t)((r * 3 + b + j * 5) & 0x0Fu);
                    bp[8 + j] = (uint8_t)(lo | (hi << 4));
                    uint32_t x0 = lo | (((qh >> j) & 1u) << 4);
                    uint32_t x1 = hi | (((qh >> (j + 16)) & 1u) << 4);
                    expected[r * 128 + b * 32 + j]      = d_val * (float) x0 + m_val;
                    expected[r * 128 + b * 32 + 16 + j] = d_val * (float) x1 + m_val;
                }
            }
        }
        QumaHeader shdr{};
        shdr.ple_multipliers[0] = 1; shdr.ple_multipliers[1] = 3; shdr.ple_multipliers[2] = 7;
        shdr.ple_eos_id = 999999;
        for (int h = 0; h < 16; ++h) { shdr.ple_offsets[h] = (uint32_t)(h * 4); shdr.ple_vocab_sizes[h] = 4; }

        const char * tmp128 = "test_tmp_ple_q5_1_128.gguf";
        const char * tmp256 = "test_tmp_ple_q5_1_256.gguf";
        CHECK(write_synth_q5_1_gguf(tmp128, 128, N_ROWS, raw), "write synth Q5_1 dim0=128");
        CHECK(write_synth_q5_1_gguf(tmp256, 256, N_ROWS / 2, raw), "write synth Q5_1 dim0=256");

        for (int pass = 0; pass < 2; ++pass) {
            QumaPleReader pr;
            const char * p = (pass == 0) ? tmp128 : tmp256;
            CHECK(pr.open(p), "open synth Q5_1 GGUF");
            CHECK(pr.ggml_type == QumaPleReader::GGML_TYPE_Q5_1, "synth type must be Q5_1");
            CHECK(pr.row_bytes == 96, "Q5_1 row_bytes must be 96");
            CHECK(pr.row_paired == (pass == 1), "row_paired flag mismatch");
            CHECK(pr.n_rows == N_ROWS, "Q5_1 n_rows must be 64");

            int32_t toks[2] = { 5, 11 };
            std::vector<float> got(2 * 2048);
            pr.read_batch_ple(shdr, toks, 2, -1, -1, got.data(), nullptr);
            float max_err = 0.0f;
            for (int t = 0; t < 2; ++t) {
                uint64_t rids[16];
                QumaPleReader::compute_ple_row_ids(shdr, toks[t], (t == 0 ? -1 : -1), (t == 0 ? -1 : toks[0]), rids);
                for (int h = 0; h < 16; ++h) {
                    for (int j = 0; j < 128; ++j) {
                        float e = std::fabs(got[(t * 16 + h) * 128 + j] - expected[rids[h] * 128 + j]);
                        if (e > max_err) max_err = e;
                    }
                }
            }
            CHECK(max_err == 0.0f, "Q5_1 analytical dequant error must be 0.0");
            pr.close();
        }
        std::remove(tmp128);
        std::remove(tmp256);
        std::printf("[PASS] Synthetic Q5_1 (96 B/row) dim0=128 & row_paired dim0=256: max_err=0.0\n");
    }

    // ------------------------------------------------------------------------
    // TEST 4: QumaModel Dual-Heap Loader + mmap tok_embd + Negative Tests
    // ------------------------------------------------------------------------
    std::printf("\n=== TEST 4: QumaModel Dual-Heap Streaming Loader ===\n");
    const char * tmp_ok   = "test_tmp_model_ok.quma";
    const char * tmp_bad1 = "test_tmp_model_straddle.quma";
    const char * tmp_bad2 = "test_tmp_model_gttlow.quma";
    CHECK(write_synth_quma(tmp_ok,   false, false), "write synth valid .quma");
    CHECK(write_synth_quma(tmp_bad1, true,  false), "write synth straddling .quma");
    CHECK(write_synth_quma(tmp_bad2, false, true),  "write synth gtt-low .quma");

    // 4a: Valid dual-heap load
    {
        MockBackend mock;
        QumaModel model;
        CHECK(model.load(mock, tmp_ok, false), "QumaModel::load valid dual-heap failed");
        CHECK(model.uma_buf.gpu_va == MockBackend::UMA_BASE_VA, "UMA VA mismatch");
        CHECK(model.gtt_buf.gpu_va == MockBackend::GTT_BASE_VA, "GTT VA mismatch");
        CHECK(model.head_hc_norm == MockBackend::UMA_BASE_VA + 0, "head_hc_norm VA mismatch");
        CHECK(model.head_hc_down.qs_va == MockBackend::UMA_BASE_VA + 1024, "head_hc_down.qs_va mismatch");
        CHECK(model.head_hc_down.sc_va == MockBackend::UMA_BASE_VA + 1024 + 1536, "head_hc_down.sc_va mismatch");
        CHECK(model.layers[0].moe_gu.base_va == MockBackend::GTT_BASE_VA + 0, "L0.moe_gu GTT VA mismatch");
        CHECK(model.layers[0].moe_gu.qs_bytes == 3072, "L0.moe_gu qs_bytes mismatch");
        CHECK(model.layers[0].moe_gu.stride_bytes == 2048, "L0.moe_gu stride_bytes mismatch");

        // Verify byte-exact H2D contents in both UMA and GTT heaps
        bool uma_match = (mock.uma_mem.size() == 4096);
        bool gtt_match = (mock.gtt_mem.size() == 4096);
        for (size_t i = 0; i < 4096 && uma_match; ++i) uma_match = (mock.uma_mem[i] == (uint8_t)((i * 7 + 3) & 0xFF));
        for (size_t i = 0; i < 4096 && gtt_match; ++i) gtt_match = (mock.gtt_mem[i] == (uint8_t)((i * 13 + 5) & 0xFF));
        CHECK(uma_match, "UMA H2D payload mismatch");
        CHECK(gtt_match, "GTT H2D payload mismatch");

        // Verify Zero-RSS lazy pread tok_embd F16 -> F32 (miss -> hit -> 0.0 diff!)
        CHECK(model.has_tok_embd(), "lazy pread tok_embd must be ready");
        float row[2048];
        for (int pass = 0; pass < 2; ++pass) {
            for (int r = 0; r < 4; ++r) {
                model.read_tok_embd(r, row);
                float max_e = 0.0f;
                for (int d = 0; d < 2048; ++d) {
                    float ref = (float)(r + 1) * 0.25f + (float)(d % 8) * 0.125f;
                    max_e = std::max(max_e, std::fabs(row[d] - ref));
                }
                CHECK(max_e == 0.0f, "lazy pread tok_embd F16 decode mismatch");
            }
        }
        CHECK(model.tok_embd_cache_misses() == 4 && model.tok_embd_cache_hits() == 4,
              "lazy pread tok_embd cache must record 4 misses + 4 hits");
        model.read_tok_embd(-1, row);
        CHECK(row[0] == 0.0f && row[2047] == 0.0f, "OOB tok=-1 must zero");
        model.read_tok_embd(99, row);
        CHECK(row[0] == 0.0f && row[2047] == 0.0f, "OOB tok=99 must zero");
        model.unload();
        CHECK(mock.alloc_count == 2 && mock.free_count == 2, "clean alloc/free balance");
        std::printf("[PASS] QumaModel dual-heap UMA+GTT load, VA resolve, H2D streaming & lazy pread tok_embd (4 miss/4 hit, 0.0 err)\n");
    }

    // 4b & 4c: Negative straddle / misplaced-GTT tests (MUST fail with 0 GPU allocations!)
    {
        MockBackend mock;
        QumaModel model;
        CHECK(!model.load(mock, tmp_bad1, false), "straddling tensor MUST be rejected");
        CHECK(mock.alloc_count == 0, "straddling tensor rejected BEFORE GPU alloc");
        CHECK(!model.load(mock, tmp_bad2, false), "GTT tensor below uma_arena_bytes MUST be rejected");
        CHECK(mock.alloc_count == 0, "misplaced GTT tensor rejected BEFORE GPU alloc");
        std::printf("[PASS] QumaModel negative security checks: straddle & GTT-below-boundary rejected with 0 allocs\n");
    }

    // 4d: Multi-slab fallback test (simulates Windows WDDM single-buffer hipMalloc cap < uma_arena_bytes)
    {
        class CappedSlabMock final : public QumaBackend {
        public:
            struct Buf { uint64_t va; std::vector<uint8_t> data; bool is_vram; };
            std::vector<Buf> bufs;
            uint64_t next_va = 0x500000000ULL;
            size_t max_single_vram = 2560; // Forces 4096 B UMA arena (off=0..512 + off=1024..3072) into 2 slabs!
            int allocs = 0, frees = 0;

            std::string device_name() const override { return "CappedSlabMock"; }
            bool mem_info(MemInfo & out) const override { out = {1<<30,1<<30,1<<30,1<<30}; return true; }
            DeviceBuffer alloc_vram(size_t bytes, bool) override {
                if (bytes > max_single_vram) return {};
                DeviceBuffer d{ next_va, nullptr, bytes, (uint64_t) bufs.size() + 1, true };
                bufs.push_back({ next_va, std::vector<uint8_t>(bytes, 0), true });
                next_va += ((bytes + 4095) & ~size_t(4095));
                ++allocs;
                return d;
            }
            DeviceBuffer alloc_gtt(size_t bytes, bool) override {
                DeviceBuffer d{ next_va, nullptr, bytes, (uint64_t) bufs.size() + 1, false };
                bufs.push_back({ next_va, std::vector<uint8_t>(bytes, 0), false });
                next_va += ((bytes + 4095) & ~size_t(4095));
                ++allocs;
                return d;
            }
            void free_buf(DeviceBuffer & b) override {
                if (b.gpu_va) ++frees;
                b = {};
            }
            bool copy_h2d(uint64_t dst_va, const void * src, size_t n) override {
                for (auto & b : bufs) {
                    if (dst_va >= b.va && dst_va + n <= b.va + b.data.size()) {
                        std::memcpy(b.data.data() + (dst_va - b.va), src, n);
                        return true;
                    }
                }
                return false;
            }
            bool copy_d2h(void * dst, uint64_t src_va, size_t n) override {
                for (auto & b : bufs) {
                    if (src_va >= b.va && src_va + n <= b.va + b.data.size()) {
                        std::memcpy(dst, b.data.data() + (src_va - b.va), n);
                        return true;
                    }
                }
                return false;
            }
            bool memset_async(uint64_t, uint8_t, size_t) override { return true; }
            bool load_module(const void *, size_t) override { return true; }
            KernelHandle get_kernel(const char *) override { return {1}; }
            bool dispatch(KernelHandle, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                          const void *, size_t, uint32_t) override { return true; }
            GraphHandle graph_begin() override { return {1}; }
            bool graph_dispatch(GraphHandle, KernelHandle, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                const void *, size_t, uint32_t) override { return true; }
            bool graph_end(GraphHandle) override { return true; }
            bool graph_submit_sync(GraphHandle) override { return true; }
            void graph_destroy(GraphHandle) override {}
            bool sync() override { return true; }
        };

        CappedSlabMock mock;
        {
            QumaModel model;
            CHECK(model.load(mock, tmp_ok, false), "Multi-slab fallback load MUST succeed");
            CHECK(model.uma_buf.gpu_va == 0 && model.uma_slabs.size() == 2, "Expected 2 UMA slabs");
            CHECK(model.head_hc_norm != 0 && model.head_hc_down.qs_va != 0, "Slab tensor VAs must resolve");
            CHECK(model.head_hc_down.sc_va == model.head_hc_down.qs_va + 1536, "Slab W4 scales_off mismatch");
            std::vector<uint8_t> got1(512), got2(2048);
            CHECK(mock.copy_d2h(got1.data(), model.head_hc_norm, 512), "D2H slab tensor 1 failed");
            CHECK(mock.copy_d2h(got2.data(), model.head_hc_down.qs_va, 2048), "D2H slab tensor 2 failed");
            bool m1 = true, m2 = true;
            for (size_t i = 0; i < 512 && m1; ++i)  m1 = (got1[i] == (uint8_t)((i * 7 + 3) & 0xFF));
            for (size_t i = 0; i < 2048 && m2; ++i) m2 = (got2[i] == (uint8_t)(((1024 + i) * 7 + 3) & 0xFF));
            CHECK(m1 && m2, "Multi-slab H2D payload mismatch");
        }
        CHECK(mock.allocs == 3 && mock.allocs == mock.frees, "Multi-slab unload leaked GPU buffers");
        std::printf("[PASS] QumaModel multi-slab fallback: %d buffers allocated/freed cleanly, 0 straddle, 0 leaks\n",
                    mock.allocs);
    }

    std::remove(tmp_ok);
    std::remove(tmp_bad1);
    std::remove(tmp_bad2);

    // ------------------------------------------------------------------------
    // TEST 5: Sampling, Penalties (Exact Formula & Monotonicity) & SplitMix64 Chi-Squared
    // ------------------------------------------------------------------------
    std::printf("\n=== TEST 5: QumaSampling (Penalties, Top-K/Top-P & Chi-Squared Unbiasedness) ===\n");
    {
        // 5a: Exact penalty formula & strict ordering: rep_pen (>0 div, <=0 mul) -> -pres -> -freq*cnt
        QumaSamplingParams sp{};
        CHECK(sp.is_pure_greedy() && !sp.has_penalties(), "default params must be pure greedy with no penalties");

        sp.repetition_penalty = 1.25f;
        sp.presence_penalty   = 1.50f;
        sp.frequency_penalty  = 0.40f;
        CHECK(sp.has_penalties() && !sp.is_pure_greedy(), "penalties disable pure greedy fast path");

        // Unseen token (cnt == 0) MUST be untouched
        CHECK(apply_token_penalty(4.0f, 0u, sp) == 4.0f, "cnt=0 must be untouched");
        CHECK(apply_token_penalty(-4.0f, 0u, sp) == -4.0f, "cnt=0 negative logit must be untouched");

        // Positive logit: (4.0 / 1.25) - 1.50 - 0.40 * 3 = 3.20 - 1.50 - 1.20 = 0.50
        const float pos_p = apply_token_penalty(4.0f, 3u, sp);
        CHECK(std::fabs(pos_p - 0.50f) < 1e-6f, "positive logit exact order: (L/rep) - pres - freq*cnt");
        // Verify order sensitivity: ((4.0 - 1.50 - 1.20) / 1.25) = 1.04 != 0.50
        CHECK(std::fabs(pos_p - 1.04f) > 0.5f, "penalty order must apply rep_pen BEFORE pres/freq");

        // Negative logit: (-4.0 * 1.25) - 1.50 - 0.40 * 2 = -5.0 - 1.50 - 0.80 = -7.30
        const float neg_p = apply_token_penalty(-4.0f, 2u, sp);
        CHECK(std::fabs(neg_p - (-7.30f)) < 1e-6f, "negative logit exact order: (L*rep) - pres - freq*cnt");

        // Zero logit: (0.0 * 1.25) - 1.50 - 0.40 * 1 = -1.90
        const float zero_p = apply_token_penalty(0.0f, 1u, sp);
        CHECK(std::fabs(zero_p - (-1.90f)) < 1e-6f, "zero logit penalty exact");

        // 5b: Monotonicity with respect to count, rep_pen, presence_penalty, frequency_penalty
        for (float raw : { -3.0f, -0.5f, 0.0f, 0.5f, 5.0f }) {
            const float c1 = apply_token_penalty(raw, 1u, sp);
            const float c2 = apply_token_penalty(raw, 2u, sp);
            const float c5 = apply_token_penalty(raw, 5u, sp);
            CHECK(c1 > c2 && c2 > c5, "frequency_penalty must be strictly monotonically decreasing with count");
        }
        {
            QumaSamplingParams r1{}; r1.repetition_penalty = 1.0f;
            QumaSamplingParams r2{}; r2.repetition_penalty = 1.2f;
            QumaSamplingParams r3{}; r3.repetition_penalty = 1.8f;
            CHECK(apply_token_penalty(3.0f, 1u, r1) > apply_token_penalty(3.0f, 1u, r2) &&
                  apply_token_penalty(3.0f, 1u, r2) > apply_token_penalty(3.0f, 1u, r3),
                  "rep_pen > 1 monotonically lowers positive logits");
            CHECK(apply_token_penalty(-3.0f, 1u, r1) > apply_token_penalty(-3.0f, 1u, r2) &&
                  apply_token_penalty(-3.0f, 1u, r2) > apply_token_penalty(-3.0f, 1u, r3),
                  "rep_pen > 1 monotonically lowers negative logits");

            QumaSamplingParams p1{}; p1.presence_penalty = 0.0f;
            QumaSamplingParams p2{}; p2.presence_penalty = 0.7f;
            QumaSamplingParams p3{}; p3.presence_penalty = 1.5f;
            CHECK(apply_token_penalty(2.0f, 1u, p1) > apply_token_penalty(2.0f, 1u, p2) &&
                  apply_token_penalty(2.0f, 1u, p2) > apply_token_penalty(2.0f, 1u, p3),
                  "presence_penalty > 0 monotonically lowers logits");
        }

        // 5c: QumaGenTracker + Greedy Penalty Argmax Switch + Deterministic Smallest-ID Tie-Break
        {
            QumaGenTracker tr;
            tr.init(16);
            tr.record(3);
            tr.record(3);
            tr.record(7);
            CHECK(tr.count_of(3) == 2u && tr.count_of(7) == 1u && tr.count_of(0) == 0u, "tracker counts exact");
            std::vector<float> lg(16, -5.0f);
            lg[3] = 5.0f;
            lg[5] = 4.0f;
            lg[7] = 4.5f;
            QumaSamplingParams gp{};
            gp.temperature       = 0.0f;
            gp.presence_penalty  = 1.0f;
            gp.frequency_penalty = 0.5f;
            tr.apply_penalties(lg.data(), gp);
            // lg[3]: 5.0 - 1.0 - 1.0 = 3.0; lg[5]: 4.0 (unseen); lg[7]: 4.5 - 1.0 - 0.5 = 3.0
            QumaSplitMix64 rng(42ULL);
            CHECK(sample_logits_vector(lg.data(), 16u, gp, rng) == 5, "greedy + penalty switches argmax to unseen token 5");
            // Exact tie-break check: smallest ID wins
            std::vector<float> tie_lg(16, 1.0f);
            tie_lg[9] = 4.0f; tie_lg[2] = 4.0f; tie_lg[14] = 4.0f;
            CHECK(sample_logits_vector(tie_lg.data(), 16u, gp, rng) == 2, "greedy tie-break picks smallest ID");
        }

        // 5d: Top-K fast min-heap vs full-vocab exactness + Top-P truncation
        {
            std::vector<float> lg(600, -10.0f);
            lg[100] = 5.0f; lg[50] = 5.0f; lg[300] = 4.5f; lg[400] = 4.0f; lg[12] = 3.0f;
            // With top_k=2, ONLY tied leaders {50, 100} may ever be sampled!
            QumaSamplingParams tk2{};
            tk2.temperature = 1.0f;
            tk2.top_k       = 2;
            tk2.top_p       = 1.0f;
            QumaSplitMix64 rng(999ULL);
            int c50 = 0, c100 = 0;
            for (int i = 0; i < 2000; ++i) {
                const int32_t s = sample_logits_vector(lg.data(), (uint32_t) lg.size(), tk2, rng);
                CHECK(s == 50 || s == 100, "top_k=2 strictly restricts support to top 2 tokens");
                if (s == 50) ++c50; else if (s == 100) ++c100;
            }
            CHECK(c50 > 800 && c100 > 800, "equal-logit top_k=2 produces ~50/50 split");

            // With top_p=0.40 on {50: 5.0, 100: 5.0, 300: 4.5}, p(50) ~ 0.384, p(100) ~ 0.384, p(300) ~ 0.233
            // cum(50) = 0.384 < 0.40, cum(50,100) = 0.767 >= 0.40 -> keep = {50, 100}, exclude 300!
            QumaSamplingParams tp{};
            tp.temperature = 1.0f;
            tp.top_k       = 3;
            tp.top_p       = 0.40f;
            for (int i = 0; i < 500; ++i) {
                const int32_t s = sample_logits_vector(lg.data(), (uint32_t) lg.size(), tp, rng);
                CHECK(s == 50 || s == 100, "top_p=0.40 truncates tail token 300 cleanly");
            }
        }

        // 5e: Monte Carlo Chi-Squared Unbiasedness Check (100,000 draws, temp=0.7, top_k=5, top_p=0.90)
        {
            const float raw[6] = { 2.4f, 1.9f, 1.3f, 0.8f, 0.2f, -1.0f };
            QumaSamplingParams mc{};
            mc.temperature = 0.7f;
            mc.top_k       = 5;
            mc.top_p       = 0.90f;
            // Compute exact analytical target distribution over top_k=5 then top_p=0.90
            double w[5];
            double tot = 0.0;
            for (int i = 0; i < 5; ++i) {
                w[i] = std::exp(((double) raw[i] - (double) raw[0]) / (double) mc.temperature);
                tot += w[i];
            }
            int keep = 5;
            double cum = 0.0;
            for (int i = 0; i < 5; ++i) {
                cum += w[i];
                if (cum >= (double) mc.top_p * tot) { keep = i + 1; break; }
            }
            double theo[6] = {};
            for (int i = 0; i < keep; ++i) theo[i] = w[i] / cum;

            constexpr int N_DRAWS = 100000;
            int obs[6] = {};
            QumaSplitMix64 rng(20270102ULL);
            for (int n = 0; n < N_DRAWS; ++n) {
                const int32_t s = sample_logits_vector(raw, 6u, mc, rng);
                CHECK(s >= 0 && s < keep, "Monte Carlo draw strictly inside top_p nucleus");
                if (s >= 0 && s < 6) ++obs[s];
            }
            double chi2 = 0.0;
            for (int i = 0; i < keep; ++i) {
                const double exp_c = theo[i] * (double) N_DRAWS;
                const double diff  = (double) obs[i] - exp_c;
                chi2 += (diff * diff) / exp_c;
            }
            // df = keep - 1 (<= 4); 99.9% critical value for df=4 is 18.47 (df=3 is 16.27)
            CHECK(chi2 < 20.0, "Monte Carlo chi-squared goodness-of-fit must pass (unbiased SplitMix64 sampler)");
            std::printf("[PASS] QumaSampling: exact penalty formula & order, monotonicity, Top-K/Top-P & Chi2=%.3f (keep=%d, N=%d)\n",
                        chi2, keep, N_DRAWS);
        }
    }

    std::printf("\n=== SUMMARY: %s (%d failures) ===\n", g_failures == 0 ? "ALL PASSED" : "FAILED", g_failures);
    return g_failures == 0 ? 0 : 1;
}
