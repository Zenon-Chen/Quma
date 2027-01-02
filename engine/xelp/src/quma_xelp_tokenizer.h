#pragma once
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-XeLP -- Zero-Dependency Qwen4 BPE Tokenizer & Anti-Injection Chat Encoder
//   - Ported cleanly from Quma (quma_tokenizer.hpp + quma-server/tokenizer.rs + encoding_qwen4.py)
//   - Pure-ASCII C++17, zero external JSON / regex / ICU / base64 / Python dependencies
//   - Supports:
//       1. Qwen4 tiktoken.model (248,044 base base64 ranks + 276 special/reserved = 248,320)
//          with optional tokenizer_config.json override
//       2. Qwen4 GGUF embedded tokenizer (tokenizer.ggml.{tokens, merges, token_type, pre, ...})
//       3. .qz4 embedded CPU vocab tensor ("tokenizer.tiktoken" / "tokenizer.gguf") or adjacent tiktoken.model
//   - Canonical Qwen4 IDs:
//       vocab_size = 248320, eos = 248046 (<|im_end|>), bos/pad/ple_eos = 248044 (<|endoftext|>),
//       im_start = 248045, think = 248068/248069, mask = 248077
//   - Exact Qwen4 pre-tokenizer + rank-ordered O(L log L) BPE + anti-injection EncodeSegment chat protocol
//   - Includes streaming UTF-8 decoder and bilingual draft vocab map builder

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "quma_xelp_types.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <queue>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

// ============================================================================
// 1. Canonical Qwen4 Special Token Constants
// ============================================================================
static constexpr uint32_t XELP_QWEN4_BASE_VOCAB        = 248044u;
static constexpr uint32_t XELP_QWEN4_RESERVED_SPECIALS = 276u;
static constexpr uint32_t XELP_QWEN4_VOCAB_SIZE        = XELP_QWEN4_BASE_VOCAB + XELP_QWEN4_RESERVED_SPECIALS; // 248320

static constexpr int32_t  XELP_TOK_ENDOFTEXT           = 248044; // bos / pad / ple_eos
static constexpr int32_t  XELP_TOK_IM_START            = 248045;
static constexpr int32_t  XELP_TOK_IM_END              = 248046; // eos
static constexpr int32_t  XELP_TOK_VISION_START        = 248053;
static constexpr int32_t  XELP_TOK_VISION_END          = 248054;
static constexpr int32_t  XELP_TOK_IMAGE_PAD           = 248056;
static constexpr int32_t  XELP_TOK_VIDEO_PAD           = 248057;
static constexpr int32_t  XELP_TOK_TOOL_CALL_START     = 248058;
static constexpr int32_t  XELP_TOK_TOOL_CALL_END       = 248059;
static constexpr int32_t  XELP_TOK_THINK_START         = 248068;
static constexpr int32_t  XELP_TOK_THINK_END           = 248069;
static constexpr int32_t  XELP_TOK_MASK                = 248077; // DFlash2 mask token

// ============================================================================
// 2. Chat Protocol Types (1:1 port of Qwen4 encoding_qwen4.py / Quma tokenizer.rs)
// ============================================================================
enum class XeLpReasoningEffort : int32_t {
    XHigh = 0,
    High  = 1,
    Low   = 2,
    Off   = 3,
};

static inline const char * xelp_reasoning_effort_str(XeLpReasoningEffort e) {
    switch (e) {
        case XeLpReasoningEffort::XHigh: return "xhigh";
        case XeLpReasoningEffort::High:  return "high";
        case XeLpReasoningEffort::Low:   return "low";
        case XeLpReasoningEffort::Off:   return "off";
        default:                        return "high";
    }
}

struct XeLpChatMessage {
    std::string role;              // "system", "developer", "user", "assistant", "tool"
    std::string content;
    std::string reasoning_content; // optional assistant reasoning
};

struct XeLpEncodeSegment {
    std::string text;
    bool        allow_special = false;
};

struct XeLpChatOptions {
    XeLpReasoningEffort reasoning_effort         = XeLpReasoningEffort::High;
    bool               add_generation_prompt    = true;
    bool               preserve_thinking        = true;
    bool               include_reasoning_system = true;
};

// ============================================================================
// 3. Streaming UTF-8 Incremental Decoder (zero mid-character U+FFFD splits)
// ============================================================================
struct XeLpUtf8StreamDecoder {
    std::string pending;

    void reset() { pending.clear(); }

    static inline size_t utf8_seq_len(uint8_t b0) {
        if (b0 < 0x80u) return 1;
        if ((b0 & 0xE0u) == 0xC0u) return 2;
        if ((b0 & 0xF0u) == 0xE0u) return 3;
        if ((b0 & 0xF8u) == 0xF0u) return 4;
        return 1;
    }

    // Feed raw bytes decoded from one or more tokens; returns all complete UTF-8 sequences.
    std::string push_bytes(const std::string & raw) {
        pending.append(raw);
        std::string out;
        size_t pos = 0;
        const size_t n = pending.size();
        while (pos < n) {
            const uint8_t b0 = (uint8_t) pending[pos];
            const size_t need = utf8_seq_len(b0);
            if (pos + need > n) break; // Wait for remaining continuation bytes
            bool valid = true;
            for (size_t k = 1; k < need; ++k) {
                if (((uint8_t) pending[pos + k] & 0xC0u) != 0x80u) {
                    valid = false;
                    break;
                }
            }
            if (!valid) {
                // Invalid UTF-8 lead byte -> emit U+FFFD replacement bytes and advance 1
                out.append("\xEF\xBF\xBD", 3);
                pos += 1;
            } else {
                out.append(pending, pos, need);
                pos += need;
            }
        }
        if (pos > 0) pending.erase(0, pos);
        return out;
    }

    // Flush any remaining trailing incomplete bytes at end-of-stream.
    std::string flush() {
        std::string out;
        if (!pending.empty()) {
            out.append("\xEF\xBF\xBD", 3);
            pending.clear();
        }
        return out;
    }
};

// ============================================================================
// 4. Zero-Dependency Qwen4 Tokenizer (tiktoken.model / GGUF / .qz4)
// ============================================================================
class XeLpTokenizer {
public:
    static constexpr int32_t TOKEN_TYPE_NORMAL       = 1;
    static constexpr int32_t TOKEN_TYPE_CONTROL      = 3;
    static constexpr int32_t TOKEN_TYPE_USER_DEFINED = 4;

    enum class LoadMode : int32_t {
        NONE     = 0,
        TIKTOKEN = 1, // Raw byte tokens, merge priority = rank (0..248043)
        GGUF_BPE = 2, // GPT-2 byte-level tokens + explicit tokenizer.ggml.merges ranks
    };

    LoadMode    mode          = LoadMode::NONE;
    std::string model_type    = "gpt2";
    std::string pre_type      = "qwen4";
    uint32_t    vocab_size_   = 0;
    uint32_t    num_base_     = 0;
    int32_t     bos_id        = XELP_TOK_ENDOFTEXT;
    int32_t     eos_id        = XELP_TOK_IM_END;
    int32_t     pad_id        = XELP_TOK_ENDOFTEXT;
    int32_t     mask_id       = XELP_TOK_MASK;
    bool        add_bos       = false;
    bool        ignore_merges = true;

    XeLpTokenizer() { init_gpt2_byte_tables(); }
    XeLpTokenizer(const XeLpTokenizer &) = delete;
    XeLpTokenizer & operator=(const XeLpTokenizer &) = delete;
    XeLpTokenizer(XeLpTokenizer &&) noexcept = default;
    XeLpTokenizer & operator=(XeLpTokenizer &&) noexcept = default;

    bool loaded() const { return mode != LoadMode::NONE && vocab_size_ > 0; }
    uint32_t vocab_size() const { return vocab_size_; }
    uint32_t num_base_tokens() const { return num_base_; }

    bool is_eog(int32_t id) const {
        return id == eos_id || id == pad_id;
    }

    bool is_special(int32_t id) const {
        if (id < 0 || (uint32_t) id >= vocab_size_) return false;
        const int32_t tt = token_types_[(size_t) id];
        return tt == TOKEN_TYPE_CONTROL || tt == TOKEN_TYPE_USER_DEFINED;
    }

    int32_t token_id(std::string_view surface) const {
        auto it_sp = special_to_id_.find(surface);
        if (it_sp != special_to_id_.end()) return it_sp->second;
        if (mode == LoadMode::TIKTOKEN) {
            auto it = bytes_to_id_.find(surface);
            if (it != bytes_to_id_.end()) return it->second;
        } else if (mode == LoadMode::GGUF_BPE) {
            auto it = gguf_tok_to_id_.find(surface);
            if (it != gguf_tok_to_id_.end()) return it->second;
        }
        return -1;
    }

    // ------------------------------------------------------------------------
    // Loaders: tiktoken.model, GGUF, .qz4 (embedded or adjacent), and auto
    // ------------------------------------------------------------------------
    bool load_from_tiktoken_bytes(const char * data, size_t nbytes,
                                  const char * tokenizer_config_path = nullptr) {
        clear_vocab();
        if (!data || nbytes == 0) return false;

        std::vector<std::string> raw_tokens;
        raw_tokens.reserve(XELP_QWEN4_BASE_VOCAB);

        size_t pos = 0;
        uint32_t max_rank = 0;
        bool saw_any = false;
        while (pos < nbytes) {
            size_t line_end = pos;
            while (line_end < nbytes && data[line_end] != '\n' && data[line_end] != '\r') ++line_end;
            size_t s = pos;
            size_t e = line_end;
            while (s < e && (data[s] == ' ' || data[s] == '\t')) ++s;
            while (e > s && (data[e - 1] == ' ' || data[e - 1] == '\t')) --e;
            pos = line_end;
            while (pos < nbytes && (data[pos] == '\n' || data[pos] == '\r')) ++pos;
            if (s >= e) continue;

            size_t sp = s;
            while (sp < e && data[sp] != ' ' && data[sp] != '\t') ++sp;
            if (sp >= e) { clear_vocab(); return false; }
            size_t r_start = sp;
            while (r_start < e && (data[r_start] == ' ' || data[r_start] == '\t')) ++r_start;
            if (r_start >= e) { clear_vocab(); return false; }

            uint64_t rank_u64 = 0;
            for (size_t k = r_start; k < e; ++k) {
                const char c = data[k];
                if (c < '0' || c > '9') { clear_vocab(); return false; }
                rank_u64 = rank_u64 * 10ULL + (uint64_t)(c - '0');
                if (rank_u64 > 4000000ULL) { clear_vocab(); return false; }
            }
            const uint32_t rank = (uint32_t) rank_u64;
            std::string decoded;
            if (!base64_decode(data + s, sp - s, decoded)) { clear_vocab(); return false; }
            if (rank >= raw_tokens.size()) raw_tokens.resize((size_t) rank + 1);
            raw_tokens[rank] = std::move(decoded);
            if (rank > max_rank) max_rank = rank;
            saw_any = true;
        }
        if (!saw_any || raw_tokens.empty()) { clear_vocab(); return false; }

        num_base_ = (uint32_t) raw_tokens.size();
        const uint32_t total_vocab = num_base_ + XELP_QWEN4_RESERVED_SPECIALS;

        // Build default Qwen4 special table, optionally overridden from tokenizer_config.json
        std::unordered_map<int32_t, std::string> known_specials;
        known_specials.reserve(64);
        populate_default_qwen4_specials(known_specials);
        if (tokenizer_config_path && tokenizer_config_path[0]) {
            parse_tokenizer_config_specials(tokenizer_config_path, known_specials);
        }

        // Pack all raw bytes & special surface strings into ONE contiguous blob (zero heap fragmentation!)
        size_t total_blob = 0;
        for (const auto & s : raw_tokens) total_blob += s.size();
        std::vector<std::string> spec_strings(XELP_QWEN4_RESERVED_SPECIALS);
        for (uint32_t i = 0; i < XELP_QWEN4_RESERVED_SPECIALS; ++i) {
            const int32_t tid = (int32_t)(num_base_ + i);
            auto it = known_specials.find(tid);
            if (it != known_specials.end()) {
                spec_strings[i] = it->second;
            } else {
                char buf[48];
                std::snprintf(buf, sizeof(buf), "<|reserved_token_%d|>", tid);
                spec_strings[i] = buf;
            }
            total_blob += spec_strings[i].size();
        }

        vocab_blob_.reserve(total_blob + 16);
        spans_.resize(total_vocab);
        token_types_.assign(total_vocab, TOKEN_TYPE_NORMAL);

        for (uint32_t r = 0; r < num_base_; ++r) {
            const uint32_t off = (uint32_t) vocab_blob_.size();
            const uint32_t len = (uint32_t) raw_tokens[r].size();
            vocab_blob_.insert(vocab_blob_.end(), raw_tokens[r].begin(), raw_tokens[r].end());
            spans_[r] = { off, len };
        }
        std::vector<std::string>().swap(raw_tokens);

        for (uint32_t i = 0; i < XELP_QWEN4_RESERVED_SPECIALS; ++i) {
            const uint32_t tid = num_base_ + i;
            const uint32_t off = (uint32_t) vocab_blob_.size();
            const uint32_t len = (uint32_t) spec_strings[i].size();
            vocab_blob_.insert(vocab_blob_.end(), spec_strings[i].begin(), spec_strings[i].end());
            spans_[tid]       = { off, len };
            token_types_[tid] = TOKEN_TYPE_CONTROL;
        }
        std::vector<std::string>().swap(spec_strings);

        // Finalize string_view hash tables (vocab_blob_ is immutable from here on)
        vocab_size_   = total_vocab;
        mode          = LoadMode::TIKTOKEN;
        model_type    = "gpt2";
        pre_type      = "qwen4";
        bos_id        = XELP_TOK_ENDOFTEXT;
        eos_id        = XELP_TOK_IM_END;
        pad_id        = XELP_TOK_ENDOFTEXT;
        mask_id       = XELP_TOK_MASK;
        add_bos       = false;
        ignore_merges = true;

        bytes_to_id_.reserve((size_t) num_base_ * 2);
        for (uint32_t r = 0; r < num_base_; ++r) {
            bytes_to_id_.emplace(span_view(r), (int32_t) r);
        }
        rebuild_special_index();
        return true;
    }

    bool load_from_tiktoken(const char * tiktoken_path,
                            const char * tokenizer_config_path = nullptr) {
        if (!tiktoken_path || !tiktoken_path[0]) return false;
        std::string file_buf;
        if (!read_entire_file(tiktoken_path, file_buf, 64ULL * 1024 * 1024)) return false;

        std::string auto_cfg;
        const char * cfg_p = tokenizer_config_path;
        if (!cfg_p || !cfg_p[0]) {
            const std::string dir = parent_dir(tiktoken_path);
            if (!dir.empty()) {
                auto_cfg = dir + "/tokenizer_config.json";
                if (file_exists(auto_cfg.c_str())) cfg_p = auto_cfg.c_str();
            }
        }
        return load_from_tiktoken_bytes(file_buf.data(), file_buf.size(), cfg_p);
    }

    bool load_from_gguf(const char * gguf_path) {
        if (!gguf_path || !gguf_path[0]) return false;
        FILE * fp = open_file_rb(gguf_path);
        if (!fp) return false;
        const bool ok = load_from_gguf_fp(fp);
        std::fclose(fp);
        return ok;
    }

    bool load_from_qz4(const char * qz4_path, bool search_adjacent_tiktoken = true) {
        if (!qz4_path || !qz4_path[0]) return false;
        FILE * fp = open_file_rb(qz4_path);
        if (!fp) return false;

        QumaHeader hdr{};
        if (std::fread(&hdr, sizeof(QumaHeader), 1, fp) != 1 || hdr.magic != QUMA_MAGIC) {
            std::fclose(fp);
            return false;
        }
        if (hdr.n_tensors > 100000u) {
            std::fclose(fp);
            return false;
        }
        std::vector<QumaTensorDesc> descs(hdr.n_tensors);
        if (!seek_abs(fp, hdr.dir_off) ||
            (hdr.n_tensors > 0 && std::fread(descs.data(), sizeof(QumaTensorDesc), hdr.n_tensors, fp) != hdr.n_tensors)) {
            std::fclose(fp);
            return false;
        }

        // Check for embedded CPU vocab blob inside .qz4
        for (const auto & d : descs) {
            if ((d.flags & QUMA_FLAG_ON_CPU) == 0) continue;
            size_t nlen = 0;
            while (nlen < sizeof(d.name) && d.name[nlen] != '\0') ++nlen;
            const std::string_view nm(d.name, nlen);
            if (nm == "tokenizer.tiktoken" || nm == "tiktoken.model" || nm == "vocab.tiktoken") {
                if (d.nbytes == 0 || d.nbytes > 64ULL * 1024 * 1024) continue;
                std::string buf((size_t) d.nbytes, '\0');
                const uint64_t off = hdr.cpu_arena_off + d.offset;
                if (seek_abs(fp, off) && std::fread(&buf[0], 1, (size_t) d.nbytes, fp) == (size_t) d.nbytes) {
                    std::fclose(fp);
                    if (load_from_tiktoken_bytes(buf.data(), buf.size(), nullptr)) {
                        eos_id = (int32_t) hdr.eos_id;
                        pad_id = (int32_t) hdr.ple_eos_id;
                        bos_id = (int32_t) hdr.ple_eos_id;
                        return true;
                    }
                    return false;
                }
            } else if (nm == "tokenizer.gguf" || nm == "vocab.gguf") {
                const uint64_t off = hdr.cpu_arena_off + d.offset;
                if (seek_abs(fp, off)) {
                    const bool ok = load_from_gguf_fp(fp);
                    std::fclose(fp);
                    if (ok) {
                        eos_id = (int32_t) hdr.eos_id;
                        pad_id = (int32_t) hdr.ple_eos_id;
                        bos_id = (int32_t) hdr.ple_eos_id;
                    }
                    return ok;
                }
            }
        }
        std::fclose(fp);

        // Fallback: search adjacent tiktoken.model alongside .qz4 (e.g. <dir>/tiktoken.model, ../bf16/tiktoken.model)
        if (search_adjacent_tiktoken) {
            const std::string dir = parent_dir(qz4_path);
            const std::string pdir = parent_dir(dir.c_str());
            const std::string candidates[3] = {
                dir.empty()  ? "tiktoken.model" : (dir + "/tiktoken.model"),
                pdir.empty() ? ""               : (pdir + "/bf16/tiktoken.model"),
                pdir.empty() ? ""               : (pdir + "/tiktoken.model"),
            };
            for (const auto & cand : candidates) {
                if (!cand.empty() && file_exists(cand.c_str())) {
                    if (load_from_tiktoken(cand.c_str(), nullptr)) {
                        eos_id = (int32_t) hdr.eos_id;
                        pad_id = (int32_t) hdr.ple_eos_id;
                        bos_id = (int32_t) hdr.ple_eos_id;
                        return true;
                    }
                }
            }
        }
        return false;
    }

    // Auto-detect file type by magic bytes (GGUF -> load_from_gguf, QZEN4V1 -> load_from_qz4, else tiktoken.model)
    bool load_auto(const char * path, const char * tokenizer_config_path = nullptr) {
        if (!path || !path[0]) return false;
        FILE * fp = open_file_rb(path);
        if (!fp) return false;
        uint8_t magic[8] = {};
        const size_t rd = std::fread(magic, 1, 8, fp);
        std::fclose(fp);
        if (rd >= 4 && std::memcmp(magic, "GGUF", 4) == 0) {
            return load_from_gguf(path);
        }
        if (rd == 8) {
            uint64_t m64 = 0;
            std::memcpy(&m64, magic, 8);
            if (m64 == QUMA_MAGIC) return load_from_qz4(path, true);
        }
        return load_from_tiktoken(path, tokenizer_config_path);
    }

    // ------------------------------------------------------------------------
    // Encoding & Decoding (exact Qwen4 pre-tokenizer + deterministic BPE)
    // ------------------------------------------------------------------------
    void encode_into(const std::string & text, bool parse_special, std::vector<int32_t> & out) const {
        if (!loaded() || text.empty()) return;

        auto flush_plain = [&](size_t a, size_t b) {
            if (b <= a) return;
            std::vector<std::string_view> chunks;
            pretokenize_qwen4(std::string_view(text.data() + a, b - a), chunks);
            for (const auto & ch : chunks) {
                if (mode == LoadMode::TIKTOKEN) encode_tiktoken_piece(ch, out);
                else                            encode_gguf_bpe_piece(ch, out);
            }
        };

        if (!parse_special || special_tokens_.empty()) {
            flush_plain(0, text.size());
            return;
        }

        size_t pos = 0;
        size_t plain_start = 0;
        const size_t n = text.size();
        while (pos < n) {
            int32_t hit_id  = -1;
            size_t  hit_len = 0;
            if (special_first_byte_[(uint8_t) text[pos]]) {
                for (const auto & sp : special_tokens_) {
                    if (pos + sp.first.size() <= n &&
                        std::memcmp(text.data() + pos, sp.first.data(), sp.first.size()) == 0) {
                        hit_id  = sp.second;
                        hit_len = sp.first.size();
                        break;
                    }
                }
            }
            if (hit_id >= 0) {
                flush_plain(plain_start, pos);
                out.push_back(hit_id);
                pos += hit_len;
                plain_start = pos;
            } else {
                ++pos;
            }
        }
        flush_plain(plain_start, n);
    }

    std::vector<int32_t> encode(const std::string & text, bool parse_special = true) const {
        std::vector<int32_t> out;
        if (add_bos && bos_id >= 0) out.push_back(bos_id);
        encode_into(text, parse_special, out);
        return out;
    }

    // Decode a single token to raw bytes (for base tokens) or surface string (for special tokens).
    std::string decode_piece(int32_t id, bool skip_special = false) const {
        if (!loaded() || id < 0 || (uint32_t) id >= vocab_size_) return {};
        const int32_t tt = token_types_[(size_t) id];
        const std::string_view sv = span_view((uint32_t) id);
        if (tt == TOKEN_TYPE_CONTROL || tt == TOKEN_TYPE_USER_DEFINED) {
            return skip_special ? std::string{} : std::string(sv);
        }
        if (mode == LoadMode::TIKTOKEN) {
            return std::string(sv);
        }
        // GGUF_BPE: invert GPT-2 byte-level UTF-8 mapping back to raw bytes
        std::string bytes;
        bytes.reserve(sv.size());
        size_t p = 0;
        while (p < sv.size()) {
            uint32_t cp = 0;
            size_t l = 0;
            decode_utf8_at(sv, p, cp, l);
            auto it = cp_to_byte_.find(cp);
            if (it != cp_to_byte_.end()) bytes.push_back((char) it->second);
            else bytes.append(sv.data() + p, l);
            p += l;
        }
        return bytes;
    }

    std::string decode(const std::vector<int32_t> & ids, bool skip_special = false) const {
        std::string out;
        for (int32_t id : ids) out += decode_piece(id, skip_special);
        return out;
    }

    std::string decode(const int32_t * ids, size_t n, bool skip_special = false) const {
        std::string out;
        for (size_t i = 0; i < n; ++i) out += decode_piece(ids[i], skip_special);
        return out;
    }

    // ------------------------------------------------------------------------
    // Canonical Qwen4 Anti-Injection Chat Template (encoding_qwen4.py 1:1 port)
    //   - Protocol delimiters (<|im_start|>, <|im_end|>, <think>, </think>) use allow_special=true
    //   - User/system/assistant/tool data segments use allow_special=false (anti-injection!)
    // ------------------------------------------------------------------------
    static std::vector<XeLpEncodeSegment> build_chat_segments(
            const std::vector<XeLpChatMessage> & messages,
            const XeLpChatOptions & opts = XeLpChatOptions{}) {
        std::vector<XeLpChatMessage> msgs = messages;

        for (auto & m : msgs) {
            if (m.role == "developer") m.role = "system";
        }

        if (!opts.preserve_thinking) {
            int last_user = -1;
            for (int i = (int) msgs.size() - 1; i >= 0; --i) {
                if (msgs[(size_t) i].role == "user") { last_user = i; break; }
            }
            if (last_user >= 0) {
                for (int i = 0; i < last_user; ++i) {
                    if (msgs[(size_t) i].role == "assistant") {
                        msgs[(size_t) i].reasoning_content.clear();
                    }
                }
            }
        }

        if (opts.include_reasoning_system) {
            XeLpChatMessage effort_msg{};
            effort_msg.role = "system";
            effort_msg.content = std::string("Reasoning effort is set to ") +
                                 xelp_reasoning_effort_str(opts.reasoning_effort) + ".";
            msgs.insert(msgs.begin(), std::move(effort_msg));
        }

        std::vector<XeLpEncodeSegment> segs;
        segs.reserve(msgs.size() * 4 + 4);
        auto push_sp = [&](const std::string & s) {
            if (!s.empty()) segs.push_back({ s, true });
        };
        auto push_dt = [&](const std::string & s) {
            if (!s.empty()) segs.push_back({ s, false });
        };
        auto trim_ws = [](const std::string & s) -> std::string {
            size_t a = 0, b = s.size();
            while (a < b && std::isspace((unsigned char) s[a])) ++a;
            while (b > a && std::isspace((unsigned char) s[b - 1])) --b;
            return s.substr(a, b - a);
        };

        for (const auto & m : msgs) {
            if (m.role == "system") {
                push_sp("<|im_start|>system\n");
                push_dt(m.content);
                push_sp("<|im_end|>\n");
            } else if (m.role == "user") {
                push_sp("<|im_start|>user\n");
                push_dt(m.content);
                push_sp("<|im_end|>\n");
            } else if (m.role == "tool") {
                push_sp("<|im_start|>tool\n");
                push_dt(m.content);
                push_sp("\n<|im_end|>\n");
            } else if (m.role == "assistant") {
                push_sp("<|im_start|>assistant\n");
                push_sp("<think>");
                push_dt(trim_ws(m.reasoning_content));
                push_sp("</think>");
                push_dt(trim_ws(m.content));
                push_sp("<|im_end|>\n");
            }
        }

        if (opts.add_generation_prompt) {
            push_sp("<|im_start|>assistant\n");
            push_sp("<think>");
            if (opts.reasoning_effort == XeLpReasoningEffort::Off) {
                push_sp("</think>");
            }
        }
        return segs;
    }

    std::vector<int32_t> encode_chat(
            const std::vector<XeLpChatMessage> & messages,
            const XeLpChatOptions & opts = XeLpChatOptions{}) const {
        const auto segs = build_chat_segments(messages, opts);
        std::vector<int32_t> ids;
        ids.reserve(segs.size() * 8);
        for (const auto & seg : segs) {
            encode_into(seg.text, seg.allow_special, ids);
        }
        return ids;
    }

    std::vector<int32_t> encode_simple_chat(
            const std::string & user_prompt,
            const std::string & system_prompt = "",
            bool enable_thinking = true,
            bool add_generation_prompt = true) const {
        std::vector<XeLpChatMessage> msgs;
        if (!system_prompt.empty()) msgs.push_back({ "system", system_prompt, "" });
        msgs.push_back({ "user", user_prompt, "" });
        XeLpChatOptions opts{};
        opts.reasoning_effort      = enable_thinking ? XeLpReasoningEffort::High : XeLpReasoningEffort::Off;
        opts.add_generation_prompt = add_generation_prompt;
        return encode_chat(msgs, opts);
    }

    // ------------------------------------------------------------------------
    // Bilingual Draft Vocab Map Builder (exact port from QumaTokenizer)
    // ------------------------------------------------------------------------
    static bool is_cjk_codepoint(uint32_t cp) {
        return (cp >= 0x4E00u && cp <= 0x9FFFu) ||
               (cp >= 0x3400u && cp <= 0x4DBFu) ||
               (cp >= 0x3000u && cp <= 0x303Fu) ||
               (cp >= 0xFF00u && cp <= 0xFFEFu) ||
               (cp >= 0x20000u && cp <= 0x2FA1Fu);
    }

    bool piece_has_cjk(int32_t id) const {
        const std::string decoded = decode_piece(id, true);
        size_t p = 0;
        const std::string_view sv(decoded);
        while (p < sv.size()) {
            uint32_t cp = 0;
            size_t l = 0;
            decode_utf8_at(sv, p, cp, l);
            if (is_cjk_codepoint(cp)) return true;
            p += l;
        }
        return false;
    }

    std::vector<int32_t> build_bilingual_draft_ids(uint32_t target_count) const {
        if (!loaded() || target_count == 0u) return {};
        const uint32_t want = (target_count + 63u) & ~63u;
        if (want >= vocab_size_) return {};

        std::vector<int32_t> ctrl, non_cjk, cjk;
        ctrl.reserve(300);
        non_cjk.reserve(want);
        cjk.reserve(want);

        for (uint32_t i = 0; i < vocab_size_; ++i) {
            const int32_t tt = token_types_[i];
            if (tt == TOKEN_TYPE_CONTROL || tt == TOKEN_TYPE_USER_DEFINED) {
                ctrl.push_back((int32_t) i);
            } else if (piece_has_cjk((int32_t) i)) {
                cjk.push_back((int32_t) i);
            } else {
                non_cjk.push_back((int32_t) i);
            }
        }

        std::vector<int32_t> out;
        out.reserve(want);
        const size_t take_ctrl = std::min<size_t>(ctrl.size(), want);
        out.insert(out.end(), ctrl.begin(), ctrl.begin() + (ptrdiff_t) take_ctrl);

        const size_t rem = (size_t) want - out.size();
        size_t take_cjk = std::min<size_t>(cjk.size(), rem / 2u);
        size_t take_non = std::min<size_t>(non_cjk.size(), rem - take_cjk);
        if (take_cjk + take_non < rem) {
            take_cjk += std::min<size_t>(cjk.size() - take_cjk, rem - (take_cjk + take_non));
            take_non += std::min<size_t>(non_cjk.size() - take_non, rem - (take_cjk + take_non));
        }
        out.insert(out.end(), non_cjk.begin(), non_cjk.begin() + (ptrdiff_t) take_non);
        out.insert(out.end(), cjk.begin(), cjk.begin() + (ptrdiff_t) take_cjk);
        std::sort(out.begin(), out.end());
        return out;
    }

    void count_bilingual_stats(const std::vector<int32_t> & ids,
                               uint32_t & n_ctrl,
                               uint32_t & n_non_cjk,
                               uint32_t & n_cjk) const {
        n_ctrl = 0; n_non_cjk = 0; n_cjk = 0;
        for (int32_t id : ids) {
            if (id < 0 || (uint32_t) id >= vocab_size_) continue;
            const int32_t tt = token_types_[(size_t) id];
            if (tt == TOKEN_TYPE_CONTROL || tt == TOKEN_TYPE_USER_DEFINED) ++n_ctrl;
            else if (piece_has_cjk(id)) ++n_cjk;
            else ++n_non_cjk;
        }
    }

private:
    struct Span {
        uint32_t off = 0;
        uint32_t len = 0;
    };

    std::vector<char>    vocab_blob_;   // Heap-backed immutable storage for all string_view keys
    std::vector<Span>    spans_;
    std::vector<int32_t> token_types_;

    std::unordered_map<std::string_view, int32_t> bytes_to_id_;     // TIKTOKEN raw bytes -> rank
    std::unordered_map<std::string_view, int32_t> gguf_tok_to_id_;  // GGUF_BPE gpt2-glyph str -> id
    std::unordered_map<uint64_t, int32_t>         gguf_merge_id_;   // (id_l << 32 | id_r) -> rank
    std::vector<char>                             merge_str_blob_;  // fallback if any merge half missing
    std::unordered_map<std::string_view, int32_t> gguf_merge_str_;
    bool                                          has_str_merges_ = false;

    std::unordered_map<std::string_view, int32_t> special_to_id_;
    std::vector<std::pair<std::string_view, int32_t>> special_tokens_; // sorted longest-first
    std::array<bool, 256>        special_first_byte_{};
    std::array<std::string, 256> byte_to_utf8_;
    std::unordered_map<uint32_t, uint8_t> cp_to_byte_;

    inline std::string_view span_view(uint32_t id) const {
        const Span & s = spans_[id];
        return std::string_view(vocab_blob_.data() + s.off, s.len);
    }

    void clear_vocab() {
        mode           = LoadMode::NONE;
        vocab_size_    = 0;
        num_base_      = 0;
        has_str_merges_ = false;
        bytes_to_id_.clear();
        gguf_tok_to_id_.clear();
        gguf_merge_id_.clear();
        gguf_merge_str_.clear();
        special_to_id_.clear();
        special_tokens_.clear();
        special_first_byte_.fill(false);
        spans_.clear();
        token_types_.clear();
        vocab_blob_.clear();
        merge_str_blob_.clear();
    }

    void rebuild_special_index() {
        special_to_id_.clear();
        special_tokens_.clear();
        special_first_byte_.fill(false);
        for (uint32_t i = 0; i < vocab_size_; ++i) {
            const int32_t tt = token_types_[i];
            const std::string_view sv = span_view(i);
            if ((tt == TOKEN_TYPE_CONTROL || tt == TOKEN_TYPE_USER_DEFINED) && !sv.empty()) {
                special_to_id_.emplace(sv, (int32_t) i);
                special_tokens_.emplace_back(sv, (int32_t) i);
                special_first_byte_[(uint8_t) sv[0]] = true;
            }
        }
        std::sort(special_tokens_.begin(), special_tokens_.end(),
                  [](const auto & a, const auto & b) {
                      return a.first.size() != b.first.size()
                                 ? a.first.size() > b.first.size()
                                 : a.second < b.second;
                  });
    }

    static void populate_default_qwen4_specials(std::unordered_map<int32_t, std::string> & out) {
        static constexpr struct { int32_t id; const char * text; } TABLE[] = {
            { 248044, "<|endoftext|>" },
            { 248045, "<|im_start|>" },
            { 248046, "<|im_end|>" },
            { 248047, "<|object_ref_start|>" },
            { 248048, "<|object_ref_end|>" },
            { 248049, "<|box_start|>" },
            { 248050, "<|box_end|>" },
            { 248051, "<|quad_start|>" },
            { 248052, "<|quad_end|>" },
            { 248053, "<|vision_start|>" },
            { 248054, "<|vision_end|>" },
            { 248055, "<|vision_pad|>" },
            { 248056, "<|image_pad|>" },
            { 248057, "<|video_pad|>" },
            { 248058, "<tool_call>" },
            { 248059, "</tool_call>" },
            { 248060, "<|fim_prefix|>" },
            { 248061, "<|fim_middle|>" },
            { 248062, "<|fim_suffix|>" },
            { 248063, "<|fim_pad|>" },
            { 248064, "<|repo_name|>" },
            { 248065, "<|file_sep|>" },
            { 248066, "<tool_response>" },
            { 248067, "</tool_response>" },
            { 248068, "<think>" },
            { 248069, "</think>" },
            { 248070, "<|audio_start|>" },
            { 248071, "<|audio_end|>" },
            { 248072, "<tts_pad>" },
            { 248073, "<tts_text_bos>" },
            { 248074, "<tts_text_eod>" },
            { 248075, "<tts_text_bos_single>" },
            { 248076, "<|audio_pad|>" },
        };
        for (const auto & e : TABLE) out[e.id] = e.text;
    }

    // Minimal zero-dependency parser for "added_tokens_decoder" in tokenizer_config.json
    static void parse_tokenizer_config_specials(
            const char * cfg_path,
            std::unordered_map<int32_t, std::string> & out) {
        std::string txt;
        if (!read_entire_file(cfg_path, txt, 4ULL * 1024 * 1024)) return;
        const size_t atd = txt.find("\"added_tokens_decoder\"");
        if (atd == std::string::npos) return;
        size_t pos = txt.find('{', atd);
        if (pos == std::string::npos) return;
        ++pos;

        auto skip_ws = [&]() {
            while (pos < txt.size() && (txt[pos] == ' ' || txt[pos] == '\t' || txt[pos] == '\r' || txt[pos] == '\n')) ++pos;
        };
        auto read_json_str = [&](std::string & s_out) -> bool {
            skip_ws();
            if (pos >= txt.size() || txt[pos] != '"') return false;
            ++pos;
            s_out.clear();
            while (pos < txt.size() && txt[pos] != '"') {
                if (txt[pos] == '\\' && pos + 1 < txt.size()) {
                    ++pos;
                    const char esc = txt[pos++];
                    if      (esc == 'n')  s_out.push_back('\n');
                    else if (esc == 'r')  s_out.push_back('\r');
                    else if (esc == 't')  s_out.push_back('\t');
                    else if (esc == '"' || esc == '\\' || esc == '/') s_out.push_back(esc);
                    else s_out.push_back(esc);
                } else {
                    s_out.push_back(txt[pos++]);
                }
            }
            if (pos >= txt.size() || txt[pos] != '"') return false;
            ++pos;
            return true;
        };

        int brace_depth = 1;
        while (pos < txt.size() && brace_depth > 0) {
            skip_ws();
            if (pos >= txt.size()) break;
            if (txt[pos] == '}') { --brace_depth; ++pos; break; }
            if (txt[pos] == ',') { ++pos; continue; }
            std::string key;
            if (!read_json_str(key)) break;
            skip_ws();
            if (pos >= txt.size() || txt[pos] != ':') break;
            ++pos;
            skip_ws();
            if (pos >= txt.size() || txt[pos] != '{') break;
            const size_t obj_start = pos++;
            int d = 1;
            bool in_str = false;
            while (pos < txt.size() && d > 0) {
                const char c = txt[pos++];
                if (in_str) {
                    if (c == '\\' && pos < txt.size()) ++pos;
                    else if (c == '"') in_str = false;
                } else {
                    if (c == '"') in_str = true;
                    else if (c == '{') ++d;
                    else if (c == '}') --d;
                }
            }
            const size_t obj_end = pos;
            bool all_digits = !key.empty();
            for (char c : key) if (c < '0' || c > '9') { all_digits = false; break; }
            if (!all_digits) continue;
            const int32_t tid = (int32_t) std::strtol(key.c_str(), nullptr, 10);
            const size_t cp = txt.find("\"content\"", obj_start);
            if (cp != std::string::npos && cp < obj_end) {
                const size_t colon = txt.find(':', cp + 9);
                if (colon != std::string::npos && colon < obj_end) {
                    const size_t saved = pos;
                    pos = colon + 1;
                    std::string content;
                    if (read_json_str(content) && pos <= obj_end) {
                        out[tid] = std::move(content);
                    }
                    pos = saved;
                }
            }
        }
    }

    static bool base64_decode(const char * src, size_t len, std::string & out) {
        static constexpr int8_t DEC[256] = {
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
            52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
            -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
            15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
            -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
            41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
        };
        if ((len & 3u) != 0) return false;
        out.clear();
        out.reserve((len / 4) * 3);
        for (size_t i = 0; i < len; i += 4) {
            const int8_t v0 = DEC[(uint8_t) src[i + 0]];
            const int8_t v1 = DEC[(uint8_t) src[i + 1]];
            const int8_t v2 = DEC[(uint8_t) src[i + 2]];
            const int8_t v3 = DEC[(uint8_t) src[i + 3]];
            if (v0 < 0 || v1 < 0 || v2 == -1 || v3 == -1) return false;
            out.push_back((char)((v0 << 2) | (v1 >> 4)));
            if (v2 != -2) {
                out.push_back((char)(((v1 & 0x0F) << 4) | (v2 >> 2)));
                if (v3 != -2) {
                    out.push_back((char)(((v2 & 0x03) << 6) | v3));
                }
            } else if (v3 != -2) {
                return false;
            }
        }
        return true;
    }

    static void append_utf8(std::string & out, uint32_t cp) {
        if (cp < 0x80u) {
            out.push_back((char) cp);
        } else if (cp < 0x800u) {
            out.push_back((char)(0xC0u | (cp >> 6)));
            out.push_back((char)(0x80u | (cp & 0x3Fu)));
        } else if (cp < 0x10000u) {
            out.push_back((char)(0xE0u | (cp >> 12)));
            out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back((char)(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back((char)(0xF0u | (cp >> 18)));
            out.push_back((char)(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back((char)(0x80u | (cp & 0x3Fu)));
        }
    }

    static bool decode_utf8_at(std::string_view s, size_t pos, uint32_t & cp, size_t & len) {
        if (pos >= s.size()) return false;
        const uint8_t c0 = (uint8_t) s[pos];
        if (c0 < 0x80u) { cp = c0; len = 1; return true; }
        if ((c0 & 0xE0u) == 0xC0u && pos + 1 < s.size()) {
            cp = ((uint32_t)(c0 & 0x1Fu) << 6) | ((uint8_t) s[pos + 1] & 0x3Fu);
            len = 2; return true;
        }
        if ((c0 & 0xF0u) == 0xE0u && pos + 2 < s.size()) {
            cp = ((uint32_t)(c0 & 0x0Fu) << 12) | (((uint8_t) s[pos + 1] & 0x3Fu) << 6) |
                 ((uint8_t) s[pos + 2] & 0x3Fu);
            len = 3; return true;
        }
        if ((c0 & 0xF8u) == 0xF0u && pos + 3 < s.size()) {
            cp = ((uint32_t)(c0 & 0x07u) << 18) | (((uint8_t) s[pos + 1] & 0x3Fu) << 12) |
                 (((uint8_t) s[pos + 2] & 0x3Fu) << 6) | ((uint8_t) s[pos + 3] & 0x3Fu);
            len = 4; return true;
        }
        cp = c0; len = 1; return true;
    }

    void init_gpt2_byte_tables() {
        std::array<bool, 256> direct{};
        for (int b = '!'; b <= '~'; ++b) direct[(size_t) b] = true;
        for (int b = 0xA1; b <= 0xAC; ++b) direct[(size_t) b] = true;
        for (int b = 0xAE; b <= 0xFF; ++b) direct[(size_t) b] = true;
        cp_to_byte_.clear();
        uint32_t n = 0;
        for (int b = 0; b < 256; ++b) {
            const uint32_t cp = direct[(size_t) b] ? (uint32_t) b : (256u + n++);
            byte_to_utf8_[(size_t) b].clear();
            append_utf8(byte_to_utf8_[(size_t) b], cp);
            cp_to_byte_[cp] = (uint8_t) b;
        }
    }

    // Minimal Unicode category predicates matching Qwen4 / Qwen3.5 pat_str (zero ICU dep)
    static bool is_ws(uint32_t cp) {
        return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v' ||
               cp == 0xA0u || cp == 0x3000u || (cp >= 0x2000u && cp <= 0x200Au);
    }
    static bool is_digit(uint32_t cp) {
        return (cp >= '0' && cp <= '9') || (cp >= 0xFF10u && cp <= 0xFF19u);
    }
    static bool is_mark(uint32_t cp) {
        return (cp >= 0x0300u && cp <= 0x036Fu) || (cp >= 0x1AB0u && cp <= 0x1AFFu) ||
               (cp >= 0x20D0u && cp <= 0x20FFu) || (cp >= 0xFE00u && cp <= 0xFE0Fu);
    }
    static bool is_letter(uint32_t cp) {
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
        if (cp < 0x80u) return false;
        if ((cp >= 0x00C0u && cp <= 0x02AFu) && cp != 0x00D7u && cp != 0x00F7u) return true;
        if ((cp >= 0x0370u && cp <= 0x052Fu) || (cp >= 0x0590u && cp <= 0x06FFu)) return true;
        if ((cp >= 0x3040u && cp <= 0x30FFu) || (cp >= 0x3400u && cp <= 0x4DBFu)) return true;
        if ((cp >= 0x4E00u && cp <= 0x9FFFu) || (cp >= 0xAC00u && cp <= 0xD7AFu)) return true;
        if ((cp >= 0xF900u && cp <= 0xFAFFu) || (cp >= 0x20000u && cp <= 0x2FA1Fu)) return true;
        return false;
    }

    static bool match_en_contraction(std::string_view s, size_t pos, size_t & out_len) {
        if (pos + 1 >= s.size() || s[pos] != '\'') return false;
        const char c1 = (char) std::tolower((unsigned char) s[pos + 1]);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') { out_len = 2; return true; }
        if (pos + 2 < s.size()) {
            const char c2 = (char) std::tolower((unsigned char) s[pos + 2]);
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                out_len = 3; return true;
            }
        }
        return false;
    }

    // Exact Qwen4 pre-tokenizer split:
    //   (?i:'s|'t|'re|'ve|'m|'ll|'d)
    //   | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    //   | \p{N}
    //   |  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
    //   | \s*[\r\n]+ | \s+(?!\S) | \s+
    static void pretokenize_qwen4(std::string_view text, std::vector<std::string_view> & chunks) {
        size_t pos = 0;
        const size_t n = text.size();
        while (pos < n) {
            size_t clen = 0;
            if (match_en_contraction(text, pos, clen)) {
                chunks.push_back(text.substr(pos, clen));
                pos += clen;
                continue;
            }
            uint32_t cp0 = 0; size_t l0 = 0;
            decode_utf8_at(text, pos, cp0, l0);

            auto consume_letters = [&](size_t start_p) -> size_t {
                size_t cur = start_p;
                while (cur < n) {
                    uint32_t c = 0; size_t l = 0;
                    decode_utf8_at(text, cur, c, l);
                    if (is_letter(c) || is_mark(c)) cur += l; else break;
                }
                return cur;
            };
            if (is_letter(cp0) || is_mark(cp0)) {
                const size_t end = consume_letters(pos + l0);
                chunks.push_back(text.substr(pos, end - pos));
                pos = end;
                continue;
            }
            if (cp0 != '\r' && cp0 != '\n' && !is_digit(cp0) && pos + l0 < n) {
                uint32_t cp1 = 0; size_t l1 = 0;
                decode_utf8_at(text, pos + l0, cp1, l1);
                if (is_letter(cp1) || is_mark(cp1)) {
                    const size_t end = consume_letters(pos + l0 + l1);
                    chunks.push_back(text.substr(pos, end - pos));
                    pos = end;
                    continue;
                }
            }

            if (is_digit(cp0)) {
                chunks.push_back(text.substr(pos, l0));
                pos += l0;
                continue;
            }

            auto is_punct_core = [](uint32_t c) {
                return !is_ws(c) && !is_letter(c) && !is_mark(c) && !is_digit(c);
            };
            bool punct_match = false;
            size_t p_cur = pos;
            if (cp0 == ' ' && pos + l0 < n) {
                uint32_t cp1 = 0; size_t l1 = 0;
                decode_utf8_at(text, pos + l0, cp1, l1);
                if (is_punct_core(cp1)) { p_cur = pos + l0 + l1; punct_match = true; }
            } else if (is_punct_core(cp0)) {
                p_cur = pos + l0; punct_match = true;
            }
            if (punct_match) {
                while (p_cur < n) {
                    uint32_t c = 0; size_t l = 0;
                    decode_utf8_at(text, p_cur, c, l);
                    if (is_punct_core(c)) p_cur += l; else break;
                }
                while (p_cur < n && (text[p_cur] == '\r' || text[p_cur] == '\n')) ++p_cur;
                chunks.push_back(text.substr(pos, p_cur - pos));
                pos = p_cur;
                continue;
            }

            if (is_ws(cp0)) {
                size_t ws_end = pos;
                size_t last_nl_end = std::string_view::npos;
                size_t last_ws_start = pos;
                while (ws_end < n) {
                    uint32_t c = 0; size_t l = 0;
                    decode_utf8_at(text, ws_end, c, l);
                    if (!is_ws(c)) break;
                    last_ws_start = ws_end;
                    ws_end += l;
                    if (c == '\r' || c == '\n') last_nl_end = ws_end;
                }
                if (last_nl_end != std::string_view::npos) {
                    chunks.push_back(text.substr(pos, last_nl_end - pos));
                    pos = last_nl_end;
                } else if (ws_end < n && last_ws_start > pos) {
                    chunks.push_back(text.substr(pos, last_ws_start - pos));
                    pos = last_ws_start;
                } else {
                    chunks.push_back(text.substr(pos, ws_end - pos));
                    pos = ws_end;
                }
                continue;
            }

            chunks.push_back(text.substr(pos, l0));
            pos += l0;
        }
    }

    // Rank-ordered tiktoken BPE merge over raw UTF-8 bytes: O(L log L), zero per-step string alloc!
    void encode_tiktoken_piece(std::string_view piece, std::vector<int32_t> & out) const {
        if (piece.empty()) return;
        auto it_full = bytes_to_id_.find(piece);
        if (it_full != bytes_to_id_.end()) {
            out.push_back(it_full->second);
            return;
        }
        const size_t L = piece.size();
        if (L == 1) return;

        struct Node { int start, end, prev, next; bool alive; };
        std::vector<Node> nodes(L);
        for (size_t i = 0; i < L; ++i) {
            nodes[i] = { (int) i, (int) i + 1, (int) i - 1, (i + 1 < L) ? (int) i + 1 : -1, true };
        }
        struct Cand {
            int32_t rank;
            int     left;
            int     right;
            bool operator>(const Cand & o) const {
                return rank != o.rank ? rank > o.rank : left > o.left;
            }
        };
        std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;
        auto try_push = [&](int l, int r) {
            if (l < 0 || r < 0) return;
            const std::string_view merged = piece.substr((size_t) nodes[l].start,
                                                         (size_t)(nodes[r].end - nodes[l].start));
            auto it = bytes_to_id_.find(merged);
            if (it != bytes_to_id_.end()) pq.push({ it->second, l, r });
        };
        for (size_t i = 0; i + 1 < L; ++i) try_push((int) i, (int) i + 1);

        while (!pq.empty()) {
            const Cand c = pq.top();
            pq.pop();
            if (!nodes[c.left].alive || !nodes[c.right].alive || nodes[c.left].next != c.right) continue;
            const std::string_view merged = piece.substr((size_t) nodes[c.left].start,
                                                         (size_t)(nodes[c.right].end - nodes[c.left].start));
            auto it = bytes_to_id_.find(merged);
            if (it == bytes_to_id_.end() || it->second != c.rank) continue;
            nodes[c.left].end    = nodes[c.right].end;
            nodes[c.right].alive = false;
            const int nr         = nodes[c.right].next;
            nodes[c.left].next   = nr;
            if (nr >= 0) nodes[nr].prev = c.left;
            try_push(nodes[c.left].prev, c.left);
            try_push(c.left, nr);
        }

        for (int cur = 0; cur >= 0; cur = nodes[cur].next) {
            if (!nodes[cur].alive) continue;
            const std::string_view sub = piece.substr((size_t) nodes[cur].start,
                                                      (size_t)(nodes[cur].end - nodes[cur].start));
            auto it = bytes_to_id_.find(sub);
            if (it != bytes_to_id_.end()) out.push_back(it->second);
        }
    }

    // GPT-2 byte-level BPE for GGUF-loaded tokenizers (exact match to QumaTokenizer)
    void encode_gguf_bpe_piece(std::string_view raw_bytes, std::vector<int32_t> & out) const {
        if (raw_bytes.empty()) return;
        std::string enc;
        enc.reserve(raw_bytes.size() * 2);
        for (size_t i = 0; i < raw_bytes.size(); ++i) {
            enc += byte_to_utf8_[(uint8_t) raw_bytes[i]];
        }
        if (ignore_merges) {
            auto it = gguf_tok_to_id_.find(enc);
            if (it != gguf_tok_to_id_.end()) {
                out.push_back(it->second);
                return;
            }
        }
        const size_t L = raw_bytes.size();
        if (L == 1) {
            auto it = gguf_tok_to_id_.find(enc);
            if (it != gguf_tok_to_id_.end()) out.push_back(it->second);
            return;
        }

        struct Node { int start, end, prev, next; int32_t tid; bool alive; };
        std::vector<Node> nodes(L);
        int cur_off = 0;
        for (size_t i = 0; i < L; ++i) {
            const std::string & g = byte_to_utf8_[(uint8_t) raw_bytes[i]];
            const int end_off = cur_off + (int) g.size();
            auto it = gguf_tok_to_id_.find(g);
            const int32_t tid = (it != gguf_tok_to_id_.end()) ? it->second : -1;
            nodes[i] = { cur_off, end_off, (int) i - 1, (i + 1 < L) ? (int) i + 1 : -1, tid, true };
            cur_off = end_off;
        }

        auto lookup_merge = [&](int l, int r, int32_t & rank_out) -> bool {
            if (nodes[l].tid >= 0 && nodes[r].tid >= 0) {
                const uint64_t key = ((uint64_t)(uint32_t) nodes[l].tid << 32) | (uint32_t) nodes[r].tid;
                auto it = gguf_merge_id_.find(key);
                if (it != gguf_merge_id_.end()) { rank_out = it->second; return true; }
            }
            if (has_str_merges_) {
                std::string k;
                k.reserve((size_t)(nodes[l].end - nodes[l].start + nodes[r].end - nodes[r].start + 1));
                k.append(enc, (size_t) nodes[l].start, (size_t)(nodes[l].end - nodes[l].start));
                k.push_back(' ');
                k.append(enc, (size_t) nodes[r].start, (size_t)(nodes[r].end - nodes[r].start));
                auto it = gguf_merge_str_.find(k);
                if (it != gguf_merge_str_.end()) { rank_out = it->second; return true; }
            }
            return false;
        };

        struct Cand {
            int32_t rank;
            int     left;
            int     right;
            bool operator>(const Cand & o) const {
                return rank != o.rank ? rank > o.rank : left > o.left;
            }
        };
        std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;
        auto try_push = [&](int l, int r) {
            if (l < 0 || r < 0) return;
            int32_t rk = 0;
            if (lookup_merge(l, r, rk)) pq.push({ rk, l, r });
        };
        for (size_t i = 0; i + 1 < L; ++i) try_push((int) i, (int) i + 1);

        while (!pq.empty()) {
            const Cand c = pq.top();
            pq.pop();
            if (!nodes[c.left].alive || !nodes[c.right].alive || nodes[c.left].next != c.right) continue;
            int32_t rk = 0;
            if (!lookup_merge(c.left, c.right, rk) || rk != c.rank) continue;
            nodes[c.left].end    = nodes[c.right].end;
            nodes[c.right].alive = false;
            const std::string_view merged(enc.data() + nodes[c.left].start,
                                          (size_t)(nodes[c.left].end - nodes[c.left].start));
            auto it_m = gguf_tok_to_id_.find(merged);
            nodes[c.left].tid  = (it_m != gguf_tok_to_id_.end()) ? it_m->second : -1;
            const int nr       = nodes[c.right].next;
            nodes[c.left].next = nr;
            if (nr >= 0) nodes[nr].prev = c.left;
            try_push(nodes[c.left].prev, c.left);
            try_push(c.left, nr);
        }

        for (int cur = 0; cur >= 0; cur = nodes[cur].next) {
            if (!nodes[cur].alive) continue;
            if (nodes[cur].tid >= 0) out.push_back(nodes[cur].tid);
        }
    }

    bool load_from_gguf_fp(FILE * fp) {
        clear_vocab();
        char magic[4];
        uint32_t ver = 0; uint64_t nt = 0, nkv = 0;
        if (std::fread(magic, 1, 4, fp) != 4 || std::memcmp(magic, "GGUF", 4) != 0) return false;
        if (std::fread(&ver, 4, 1, fp) != 1 || std::fread(&nt, 8, 1, fp) != 1 ||
            std::fread(&nkv, 8, 1, fp) != 1 || nkv > 1000000ULL) {
            return false;
        }

        static constexpr uint64_t MAX_STR_BYTES = 16ULL * 1024 * 1024;
        static constexpr uint64_t MAX_ARR_ELEMS = 4000000ULL;
        bool parse_ok = true;
        auto read_str = [&]() -> std::string {
            uint64_t l = 0;
            if (std::fread(&l, 8, 1, fp) != 1 || l > MAX_STR_BYTES) { parse_ok = false; return {}; }
            std::string s((size_t) l, '\0');
            if (l > 0 && std::fread(&s[0], 1, (size_t) l, fp) != (size_t) l) { parse_ok = false; return {}; }
            return s;
        };
        auto skip_str = [&]() -> bool {
            uint64_t l = 0;
            if (std::fread(&l, 8, 1, fp) != 1 || l > MAX_STR_BYTES) { parse_ok = false; return false; }
            if (l > 0 && !seek_rel(fp, (int64_t) l)) { parse_ok = false; return false; }
            return true;
        };
        static constexpr int SZ[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
        auto skip_val = [&](auto & self, uint32_t vt, int depth) -> bool {
            if (depth > 4) { parse_ok = false; return false; }
            if (vt == 8) return skip_str();
            if (vt == 9) {
                uint32_t et = 0; uint64_t n = 0;
                if (std::fread(&et, 4, 1, fp) != 1 || std::fread(&n, 8, 1, fp) != 1 || n > MAX_ARR_ELEMS) {
                    parse_ok = false; return false;
                }
                if (et < 13 && SZ[et] > 0) {
                    if (!seek_rel(fp, (int64_t)(n * (uint64_t) SZ[et]))) { parse_ok = false; return false; }
                    return true;
                }
                if (et == 8 || et == 9) {
                    for (uint64_t i = 0; i < n; ++i) if (!self(self, et, depth + 1)) return false;
                    return true;
                }
                parse_ok = false; return false;
            }
            if (vt < 13 && SZ[vt] > 0) {
                if (!seek_rel(fp, SZ[vt])) { parse_ok = false; return false; }
                return true;
            }
            parse_ok = false; return false;
        };

        std::vector<std::string> raw_vocab;
        std::vector<std::string> raw_merges;
        bool has_ignore_merges_kv = false;
        bool kv_ignore_merges     = false;

        bos_id  = -1;
        eos_id  = XELP_TOK_IM_END;
        pad_id  = XELP_TOK_ENDOFTEXT;
        mask_id = XELP_TOK_MASK;
        add_bos = false;
        model_type.clear();
        pre_type.clear();

        for (uint64_t i = 0; i < nkv && parse_ok; ++i) {
            const std::string key = read_str();
            uint32_t vt = 0;
            if (!parse_ok || std::fread(&vt, 4, 1, fp) != 1) { parse_ok = false; break; }

            if (key == "tokenizer.ggml.model" && vt == 8) {
                model_type = read_str();
            } else if (key == "tokenizer.ggml.pre" && vt == 8) {
                pre_type = read_str();
            } else if (key == "tokenizer.ggml.eos_token_id" && vt == 4) {
                uint32_t v = 0; if (std::fread(&v, 4, 1, fp) != 1) { parse_ok = false; break; }
                eos_id = (int32_t) v;
            } else if (key == "tokenizer.ggml.bos_token_id" && vt == 4) {
                uint32_t v = 0; if (std::fread(&v, 4, 1, fp) != 1) { parse_ok = false; break; }
                bos_id = (int32_t) v;
            } else if (key == "tokenizer.ggml.padding_token_id" && vt == 4) {
                uint32_t v = 0; if (std::fread(&v, 4, 1, fp) != 1) { parse_ok = false; break; }
                pad_id = (int32_t) v;
            } else if (key == "tokenizer.ggml.mask_token_id" && vt == 4) {
                uint32_t v = 0; if (std::fread(&v, 4, 1, fp) != 1) { parse_ok = false; break; }
                mask_id = (int32_t) v;
            } else if (key == "tokenizer.ggml.add_bos_token" && vt == 7) {
                uint8_t v = 0; if (std::fread(&v, 1, 1, fp) != 1) { parse_ok = false; break; }
                add_bos = (v != 0);
            } else if (key == "tokenizer.ggml.ignore_merges" && vt == 7) {
                uint8_t v = 0; if (std::fread(&v, 1, 1, fp) != 1) { parse_ok = false; break; }
                kv_ignore_merges = (v != 0); has_ignore_merges_kv = true;
            } else if (key == "tokenizer.ggml.tokens" && vt == 9) {
                uint32_t et = 0; uint64_t n = 0;
                if (std::fread(&et, 4, 1, fp) != 1 || std::fread(&n, 8, 1, fp) != 1 || et != 8u || n > MAX_ARR_ELEMS) {
                    parse_ok = false; break;
                }
                raw_vocab.resize((size_t) n);
                for (uint64_t k = 0; k < n && parse_ok; ++k) raw_vocab[(size_t) k] = read_str();
            } else if (key == "tokenizer.ggml.token_type" && vt == 9) {
                uint32_t et = 0; uint64_t n = 0;
                if (std::fread(&et, 4, 1, fp) != 1 || std::fread(&n, 8, 1, fp) != 1 || n > MAX_ARR_ELEMS) {
                    parse_ok = false; break;
                }
                token_types_.resize((size_t) n);
                if ((et == 4 || et == 5) && n > 0) {
                    if (std::fread(token_types_.data(), 4, (size_t) n, fp) != (size_t) n) { parse_ok = false; break; }
                } else if (et < 13 && SZ[et] > 0) {
                    if (!seek_rel(fp, (int64_t)(n * (uint64_t) SZ[et]))) { parse_ok = false; break; }
                    token_types_.assign((size_t) n, TOKEN_TYPE_NORMAL);
                } else {
                    parse_ok = false; break;
                }
            } else if (key == "tokenizer.ggml.merges" && vt == 9) {
                uint32_t et = 0; uint64_t n = 0;
                if (std::fread(&et, 4, 1, fp) != 1 || std::fread(&n, 8, 1, fp) != 1 || et != 8u || n > MAX_ARR_ELEMS) {
                    parse_ok = false; break;
                }
                raw_merges.resize((size_t) n);
                for (uint64_t k = 0; k < n && parse_ok; ++k) raw_merges[(size_t) k] = read_str();
            } else {
                skip_val(skip_val, vt, 0);
            }
        }
        if (!parse_ok || raw_vocab.empty()) { clear_vocab(); return false; }

        size_t blob_sz = 0;
        for (const auto & s : raw_vocab) blob_sz += s.size();
        vocab_blob_.reserve(blob_sz + 16);
        vocab_size_ = (uint32_t) raw_vocab.size();
        spans_.resize(vocab_size_);
        if (token_types_.size() < vocab_size_) token_types_.resize(vocab_size_, TOKEN_TYPE_NORMAL);

        uint32_t base_cnt = 0;
        for (uint32_t i = 0; i < vocab_size_; ++i) {
            const uint32_t off = (uint32_t) vocab_blob_.size();
            const uint32_t len = (uint32_t) raw_vocab[i].size();
            vocab_blob_.insert(vocab_blob_.end(), raw_vocab[i].begin(), raw_vocab[i].end());
            spans_[i] = { off, len };
            if (token_types_[i] == TOKEN_TYPE_NORMAL) ++base_cnt;
        }
        num_base_ = base_cnt;
        std::vector<std::string>().swap(raw_vocab);

        gguf_tok_to_id_.reserve((size_t) vocab_size_ * 2);
        for (uint32_t i = 0; i < vocab_size_; ++i) {
            gguf_tok_to_id_.emplace(span_view(i), (int32_t) i);
        }

        // Index merges by packed (id_l << 32 | id_r) -> rank, with string fallback if any half not in vocab
        gguf_merge_id_.reserve(raw_merges.size() * 2);
        std::vector<std::pair<size_t, int32_t>> fallback_entries;
        for (size_t k = 0; k < raw_merges.size(); ++k) {
            const std::string & m = raw_merges[k];
            const size_t sp = m.find(' ');
            if (sp == std::string::npos) continue;
            const std::string_view sl(m.data(), sp);
            const std::string_view sr(m.data() + sp + 1, m.size() - sp - 1);
            auto itl = gguf_tok_to_id_.find(sl);
            auto itr = gguf_tok_to_id_.find(sr);
            if (itl != gguf_tok_to_id_.end() && itr != gguf_tok_to_id_.end()) {
                const uint64_t key = ((uint64_t)(uint32_t) itl->second << 32) | (uint32_t) itr->second;
                gguf_merge_id_.emplace(key, (int32_t) k);
            } else {
                fallback_entries.emplace_back(k, (int32_t) k);
            }
        }
        if (!fallback_entries.empty()) {
            size_t fb_bytes = 0;
            for (const auto & e : fallback_entries) fb_bytes += raw_merges[e.first].size();
            merge_str_blob_.reserve(fb_bytes + 16);
            std::vector<std::pair<Span, int32_t>> fb_spans;
            fb_spans.reserve(fallback_entries.size());
            for (const auto & e : fallback_entries) {
                const std::string & m = raw_merges[e.first];
                const uint32_t off = (uint32_t) merge_str_blob_.size();
                merge_str_blob_.insert(merge_str_blob_.end(), m.begin(), m.end());
                fb_spans.push_back({ { off, (uint32_t) m.size() }, e.second });
            }
            gguf_merge_str_.reserve(fb_spans.size() * 2);
            for (const auto & e : fb_spans) {
                gguf_merge_str_.emplace(std::string_view(merge_str_blob_.data() + e.first.off, e.first.len), e.second);
            }
            has_str_merges_ = true;
        }
        std::vector<std::string>().swap(raw_merges);

        if (bos_id < 0) bos_id = pad_id;
        ignore_merges = has_ignore_merges_kv ? kv_ignore_merges : (pre_type == "qwen4");
        mode = LoadMode::GGUF_BPE;
        rebuild_special_index();
        return true;
    }

    // ------------------------------------------------------------------------
    // Portable File Helpers (UTF-8 path safe on Windows)
    // ------------------------------------------------------------------------
    static FILE * open_file_rb(const char * utf8_path) {
#ifdef _WIN32
        int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8_path, -1, nullptr, 0);
        if (n > 0) {
            std::wstring wp((size_t)(n - 1), L'\0');
            if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8_path, -1, &wp[0], n) > 0) {
#ifdef _MSC_VER
                FILE * fp = nullptr;
                return (_wfopen_s(&fp, wp.c_str(), L"rb") == 0) ? fp : nullptr;
#else
                return _wfopen(wp.c_str(), L"rb");
#endif
            }
        }
#endif
#ifdef _MSC_VER
        FILE * fp = nullptr;
        return (fopen_s(&fp, utf8_path, "rb") == 0) ? fp : nullptr;
#else
        return std::fopen(utf8_path, "rb");
#endif
    }

    static bool file_exists(const char * utf8_path) {
        FILE * fp = open_file_rb(utf8_path);
        if (!fp) return false;
        std::fclose(fp);
        return true;
    }

    static bool seek_abs(FILE * fp, uint64_t off) {
#ifdef _WIN32
        return _fseeki64(fp, (int64_t) off, SEEK_SET) == 0;
#else
        return fseeko(fp, (off_t) off, SEEK_SET) == 0;
#endif
    }

    static bool seek_rel(FILE * fp, int64_t off) {
#ifdef _WIN32
        return _fseeki64(fp, off, SEEK_CUR) == 0;
#else
        return fseeko(fp, (off_t) off, SEEK_CUR) == 0;
#endif
    }

    static bool read_entire_file(const char * path, std::string & out, uint64_t max_bytes) {
        FILE * fp = open_file_rb(path);
        if (!fp) return false;
#ifdef _WIN32
        if (_fseeki64(fp, 0, SEEK_END) != 0) { std::fclose(fp); return false; }
        const int64_t sz = _ftelli64(fp);
        if (sz <= 0 || (uint64_t) sz > max_bytes || _fseeki64(fp, 0, SEEK_SET) != 0) {
            std::fclose(fp); return false;
        }
#else
        if (fseeko(fp, 0, SEEK_END) != 0) { std::fclose(fp); return false; }
        const off_t sz = ftello(fp);
        if (sz <= 0 || (uint64_t) sz > max_bytes || fseeko(fp, 0, SEEK_SET) != 0) {
            std::fclose(fp); return false;
        }
#endif
        out.resize((size_t) sz);
        const size_t rd = std::fread(&out[0], 1, (size_t) sz, fp);
        std::fclose(fp);
        if (rd != (size_t) sz) { out.clear(); return false; }
        return true;
    }

    static std::string parent_dir(const char * path) {
        if (!path) return {};
        const std::string s(path);
        const size_t p = s.find_last_of("/\\");
        if (p == std::string::npos) return {};
        return s.substr(0, p);
    }
};
