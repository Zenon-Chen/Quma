#pragma once
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quma-5800H — Zero-Dependency GGUF BPE Tokenizer (Qwen4 / GPT-2 Byte-Level BPE)
//   - Loads tokenizer.ggml.{tokens, merges, token_type, pre, bos/eos/padding_token_id} directly from GGUF.
//   - Implements exact Qwen4 / Qwen3.5 pre-tokenizer + ignore_merges=true + priority-ranked BPE merges.
//   - Zero external JSON / ICU / regex / Python dependencies (pure C++20 + libc).
#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <queue>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace quma {

class QumaTokenizer {
public:
    static constexpr int32_t TOKEN_TYPE_NORMAL       = 1;
    static constexpr int32_t TOKEN_TYPE_CONTROL      = 3;
    static constexpr int32_t TOKEN_TYPE_USER_DEFINED = 4;

    std::vector<std::string> vocab;
    std::vector<int32_t>     token_types;
    std::string              model_type;
    std::string              pre_type;
    int32_t                  bos_id       = -1;
    int32_t                  eos_id       = 248046;
    int32_t                  pad_id       = 248044;
    bool                     add_bos      = false;
    bool                     ignore_merges = false;

private:
    std::unordered_map<std::string, int32_t> token_to_id_;
    // Merge rank keyed by packed (left_id << 32 | right_id) -> rank (lower merges first)
    // Also supports piece-string pair lookup for byte-level BPE pieces.
    struct PairHash {
        size_t operator()(const std::pair<std::string, std::string> & p) const noexcept {
            size_t h1 = std::hash<std::string>{}(p.first);
            size_t h2 = std::hash<std::string>{}(p.second);
            return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
        }
    };
    std::unordered_map<std::pair<std::string, std::string>, int32_t, PairHash> merge_ranks_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_; // sorted longest-first for greedy match
    std::array<bool, 256> special_first_byte_{};
    std::array<std::string, 256> byte_to_utf8_;
    std::unordered_map<uint32_t, uint8_t> cp_to_byte_;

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

    static bool decode_utf8_at(const std::string & s, size_t pos, uint32_t & cp, size_t & len) {
        if (pos >= s.size()) return false;
        uint8_t c0 = (uint8_t) s[pos];
        if (c0 < 0x80u) { cp = c0; len = 1; return true; }
        if ((c0 & 0xE0u) == 0xC0u && pos + 1 < s.size()) {
            cp = ((uint32_t)(c0 & 0x1Fu) << 6) | ((uint8_t) s[pos + 1] & 0x3Fu);
            len = 2; return true;
        }
        if ((c0 & 0xF0u) == 0xE0u && pos + 2 < s.size()) {
            cp = ((uint32_t)(c0 & 0x0Fu) << 12) | (((uint8_t) s[pos + 1] & 0x3Fu) << 6) | ((uint8_t) s[pos + 2] & 0x3Fu);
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
        // Exact GPT-2 bytes_to_unicode bijection
        std::array<bool, 256> direct{};
        for (int b = '!'; b <= '~'; ++b) direct[b] = true;
        for (int b = 0xA1; b <= 0xAC; ++b) direct[b] = true;
        for (int b = 0xAE; b <= 0xFF; ++b) direct[b] = true;
        cp_to_byte_.clear();
        uint32_t n = 0;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = direct[b] ? (uint32_t) b : (256u + n++);
            byte_to_utf8_[b].clear();
            append_utf8(byte_to_utf8_[b], cp);
            cp_to_byte_[cp] = (uint8_t) b;
        }
    }

    // Minimal Unicode general-category predicates for Qwen4 / Qwen3.5 pre-tokenizer (zero ICU dep)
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
        if ((cp >= 0x00C0u && cp <= 0x02AFu) && cp != 0x00D7u && cp != 0x00F7u) return true; // Latin Ext
        if ((cp >= 0x0370u && cp <= 0x052Fu) || (cp >= 0x0590u && cp <= 0x06FFu)) return true; // Greek/Cyrillic/Hebrew/Arabic
        if ((cp >= 0x3040u && cp <= 0x30FFu) || (cp >= 0x3400u && cp <= 0x4DBFu)) return true; // Kana + CJK Ext A
        if ((cp >= 0x4E00u && cp <= 0x9FFFu) || (cp >= 0xAC00u && cp <= 0xD7AFu)) return true; // CJK Unified + Hangul
        if ((cp >= 0xF900u && cp <= 0xFAFFu) || (cp >= 0x20000u && cp <= 0x2FA1Fu)) return true;
        return false;
    }

    static bool match_en_contraction(const std::string & s, size_t pos, size_t & out_len) {
        if (pos + 1 >= s.size() || s[pos] != '\'') return false;
        char c1 = (char) std::tolower((unsigned char) s[pos + 1]);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') { out_len = 2; return true; }
        if (pos + 2 < s.size()) {
            char c2 = (char) std::tolower((unsigned char) s[pos + 2]);
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                out_len = 3; return true;
            }
        }
        return false;
    }

    // Exact Qwen4 / Qwen3.5 pre-tokenizer split:
    //   (?i:'s|'t|'re|'ve|'m|'ll|'d)
    //   | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    //   | \p{N}
    //   |  ?[^\s\p{L}\p{N}]+[\r\n]*
    //   | \s*[\r\n]+ | \s+(?!\S) | \s+
    static void pretokenize_qwen4(const std::string & text, std::vector<std::string> & chunks) {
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

            // Branch 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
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
                size_t end = consume_letters(pos + l0);
                chunks.push_back(text.substr(pos, end - pos));
                pos = end;
                continue;
            }
            if (cp0 != '\r' && cp0 != '\n' && !is_digit(cp0) && pos + l0 < n) {
                uint32_t cp1 = 0; size_t l1 = 0;
                decode_utf8_at(text, pos + l0, cp1, l1);
                if (is_letter(cp1) || is_mark(cp1)) {
                    size_t end = consume_letters(pos + l0 + l1);
                    chunks.push_back(text.substr(pos, end - pos));
                    pos = end;
                    continue;
                }
            }

            // Branch 3: \p{N} (single digit!)
            if (is_digit(cp0)) {
                chunks.push_back(text.substr(pos, l0));
                pos += l0;
                continue;
            }

            // Branch 4: ' '?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
            auto is_punct_core = [](uint32_t c) { return !is_ws(c) && !is_letter(c) && !is_mark(c) && !is_digit(c); };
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

            // Branch 5: \s*[\r\n]+ | \s+(?!\S) | \s+
            if (is_ws(cp0)) {
                size_t ws_end = pos;
                size_t last_nl_end = std::string::npos;
                size_t last_ws_start = pos;
                while (ws_end < n) {
                    uint32_t c = 0; size_t l = 0;
                    decode_utf8_at(text, ws_end, c, l);
                    if (!is_ws(c)) break;
                    last_ws_start = ws_end;
                    ws_end += l;
                    if (c == '\r' || c == '\n') last_nl_end = ws_end;
                }
                if (last_nl_end != std::string::npos) {
                    chunks.push_back(text.substr(pos, last_nl_end - pos));
                    pos = last_nl_end;
                } else if (ws_end < n && last_ws_start > pos) {
                    // \s+(?!\S): keep trailing single whitespace attached to next token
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

    void encode_bpe_piece(const std::string & raw_bytes, std::vector<int32_t> & out) const {
        if (raw_bytes.empty()) return;
        std::string enc;
        enc.reserve(raw_bytes.size() * 2);
        for (unsigned char b : raw_bytes) enc += byte_to_utf8_[b];

        // Qwen4 ignore_merges=true: exact direct vocab lookup bypasses BPE merge tree!
        if (ignore_merges) {
            auto it = token_to_id_.find(enc);
            if (it != token_to_id_.end()) {
                out.push_back(it->second);
                return;
            }
        }

        // Split into initial UTF-8 symbols (each byte's mapped UTF-8 glyph)
        std::vector<std::string> syms;
        syms.reserve(raw_bytes.size());
        for (unsigned char b : raw_bytes) syms.push_back(byte_to_utf8_[b]);

        if (syms.size() > 1) {
            // Doubly-linked symbol list + min-heap over merge ranks -> O(L log L)
            struct Node { std::string text; int prev, next; bool alive; };
            std::vector<Node> nodes(syms.size());
            for (size_t i = 0; i < syms.size(); ++i) {
                nodes[i] = { std::move(syms[i]), (int) i - 1, (i + 1 < syms.size()) ? (int) i + 1 : -1, true };
            }
            struct Cand {
                int32_t rank; int left; int right;
                bool operator>(const Cand & o) const { return rank != o.rank ? rank > o.rank : left > o.left; }
            };
            std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;
            auto try_push = [&](int l, int r) {
                if (l < 0 || r < 0) return;
                auto it = merge_ranks_.find({nodes[l].text, nodes[r].text});
                if (it != merge_ranks_.end()) pq.push({it->second, l, r});
            };
            for (size_t i = 0; i + 1 < nodes.size(); ++i) try_push((int) i, (int) i + 1);

            while (!pq.empty()) {
                Cand c = pq.top(); pq.pop();
                if (!nodes[c.left].alive || !nodes[c.right].alive || nodes[c.left].next != c.right) continue;
                auto it = merge_ranks_.find({nodes[c.left].text, nodes[c.right].text});
                if (it == merge_ranks_.end() || it->second != c.rank) continue;
                nodes[c.left].text += nodes[c.right].text;
                nodes[c.right].alive = false;
                int nr = nodes[c.right].next;
                nodes[c.left].next = nr;
                if (nr >= 0) nodes[nr].prev = c.left;
                try_push(nodes[c.left].prev, c.left);
                try_push(c.left, nr);
            }
            for (int cur = 0; cur >= 0; cur = nodes[cur].next) {
                if (!nodes[cur].alive) continue;
                auto it = token_to_id_.find(nodes[cur].text);
                if (it != token_to_id_.end()) out.push_back(it->second);
            }
        } else {
            auto it = token_to_id_.find(syms[0]);
            if (it != token_to_id_.end()) out.push_back(it->second);
        }
    }

    static bool seek_rel(FILE * fp, int64_t off) {
#ifdef _WIN32
        return _fseeki64(fp, off, SEEK_CUR) == 0;
#else
        return fseeko(fp, (off_t) off, SEEK_CUR) == 0;
#endif
    }

public:
    QumaTokenizer() { init_gpt2_byte_tables(); }

    bool load_from_gguf(const char * gguf_path) {
        FILE * fp = std::fopen(gguf_path, "rb");
        if (!fp) return false;
        char magic[4];
        uint32_t ver = 0; uint64_t nt = 0, nkv = 0;
        if (std::fread(magic, 1, 4, fp) != 4 || std::memcmp(magic, "GGUF", 4) != 0) { std::fclose(fp); return false; }
        if (std::fread(&ver, 4, 1, fp) != 1 || std::fread(&nt, 8, 1, fp) != 1 || std::fread(&nkv, 8, 1, fp) != 1 ||
            nkv > 1000000ULL) {
            std::fclose(fp); return false;
        }

        constexpr uint64_t MAX_STR_BYTES = 16ULL * 1024 * 1024;
        constexpr uint64_t MAX_ARR_ELEMS = 4000000ULL;
        bool parse_ok = true;
        auto read_str = [&]() -> std::string {
            uint64_t l = 0;
            if (std::fread(&l, 8, 1, fp) != 1 || l > MAX_STR_BYTES) { parse_ok = false; return {}; }
            std::string s((size_t) l, '\0');
            if (l > 0 && std::fread(s.data(), 1, (size_t) l, fp) != (size_t) l) { parse_ok = false; return {}; }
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
                    for (uint64_t i = 0; i < n; ++i) {
                        if (!self(self, et, depth + 1)) return false;
                    }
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

        vocab.clear(); token_types.clear(); token_to_id_.clear();
        merge_ranks_.clear(); special_tokens_.clear();
        bool has_ignore_merges_kv = false;
        bool kv_ignore_merges = false;

        for (uint64_t i = 0; i < nkv && parse_ok; ++i) {
            std::string key = read_str();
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
                vocab.resize((size_t) n);
                token_to_id_.reserve((size_t) n * 2);
                for (uint64_t k = 0; k < n && parse_ok; ++k) {
                    vocab[(size_t) k] = read_str();
                    if (!parse_ok) break;
                    token_to_id_.emplace(vocab[(size_t) k], (int32_t) k);
                }
            } else if (key == "tokenizer.ggml.token_type" && vt == 9) {
                uint32_t et = 0; uint64_t n = 0;
                if (std::fread(&et, 4, 1, fp) != 1 || std::fread(&n, 8, 1, fp) != 1 || n > MAX_ARR_ELEMS) {
                    parse_ok = false; break;
                }
                token_types.resize((size_t) n);
                if ((et == 4 || et == 5) && n > 0) {
                    if (std::fread(token_types.data(), 4, (size_t) n, fp) != (size_t) n) { parse_ok = false; break; }
                } else if (et < 13 && SZ[et] > 0) {
                    if (!seek_rel(fp, (int64_t)(n * (uint64_t) SZ[et]))) { parse_ok = false; break; }
                } else {
                    parse_ok = false; break;
                }
            } else if (key == "tokenizer.ggml.merges" && vt == 9) {
                uint32_t et = 0; uint64_t n = 0;
                if (std::fread(&et, 4, 1, fp) != 1 || std::fread(&n, 8, 1, fp) != 1 || et != 8u || n > MAX_ARR_ELEMS) {
                    parse_ok = false; break;
                }
                merge_ranks_.reserve((size_t) n * 2);
                for (uint64_t k = 0; k < n && parse_ok; ++k) {
                    std::string m = read_str();
                    if (!parse_ok) break;
                    size_t sp = m.find(' ');
                    if (sp != std::string::npos) {
                        merge_ranks_.emplace(std::make_pair(m.substr(0, sp), m.substr(sp + 1)), (int32_t) k);
                    }
                }
            } else {
                skip_val(skip_val, vt, 0);
            }
        }
        std::fclose(fp);
        if (!parse_ok || vocab.empty()) {
            vocab.clear(); token_types.clear(); token_to_id_.clear();
            merge_ranks_.clear(); special_tokens_.clear();
            return false;
        }

        ignore_merges = has_ignore_merges_kv ? kv_ignore_merges : (pre_type == "qwen4");
        special_first_byte_.fill(false);
        for (size_t i = 0; i < vocab.size(); ++i) {
            int32_t tt = (i < token_types.size()) ? token_types[i] : TOKEN_TYPE_NORMAL;
            if ((tt == TOKEN_TYPE_CONTROL || tt == TOKEN_TYPE_USER_DEFINED) && !vocab[i].empty()) {
                special_tokens_.emplace_back(vocab[i], (int32_t) i);
                special_first_byte_[(uint8_t) vocab[i][0]] = true;
            }
        }
        std::sort(special_tokens_.begin(), special_tokens_.end(),
                  [](const auto & a, const auto & b) { return a.first.size() > b.first.size(); });
        return true;
    }

    int32_t token_id(const std::string & tok) const {
        auto it = token_to_id_.find(tok);
        return it == token_to_id_.end() ? -1 : it->second;
    }

    std::vector<int32_t> encode(const std::string & text, bool parse_special = true) const {
        std::vector<int32_t> out;
        if (add_bos && bos_id >= 0) out.push_back(bos_id);
        if (text.empty()) return out;

        size_t pos = 0;
        const size_t n = text.size();
        auto flush_plain = [&](size_t a, size_t b) {
            if (b <= a) return;
            std::vector<std::string> chunks;
            pretokenize_qwen4(text.substr(a, b - a), chunks);
            for (const auto & ch : chunks) encode_bpe_piece(ch, out);
        };

        if (!parse_special || special_tokens_.empty()) {
            flush_plain(0, n);
            return out;
        }

        size_t plain_start = 0;
        while (pos < n) {
            int32_t hit_id = -1;
            size_t  hit_len = 0;
            if (special_first_byte_[(uint8_t) text[pos]]) {
                for (const auto & sp : special_tokens_) {
                    if (pos + sp.first.size() <= n &&
                        std::memcmp(text.data() + pos, sp.first.data(), sp.first.size()) == 0) {
                        hit_id = sp.second;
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
        return out;
    }

    std::string decode_piece(int32_t id, bool skip_special = false) const {
        if (id < 0 || (size_t) id >= vocab.size()) return {};
        int32_t tt = ((size_t) id < token_types.size()) ? token_types[(size_t) id] : TOKEN_TYPE_NORMAL;
        if (tt == TOKEN_TYPE_CONTROL || tt == TOKEN_TYPE_USER_DEFINED) {
            return skip_special ? std::string{} : vocab[(size_t) id];
        }
        const std::string & s = vocab[(size_t) id];
        std::string bytes;
        bytes.reserve(s.size());
        size_t p = 0;
        while (p < s.size()) {
            uint32_t cp = 0; size_t l = 0;
            decode_utf8_at(s, p, cp, l);
            auto it = cp_to_byte_.find(cp);
            if (it != cp_to_byte_.end()) bytes.push_back((char) it->second);
            else bytes.append(s, p, l);
            p += l;
        }
        return bytes;
    }

    std::string decode(const std::vector<int32_t> & ids, bool skip_special = false) const {
        std::string out;
        for (int32_t id : ids) out += decode_piece(id, skip_special);
        return out;
    }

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
        while (p < decoded.size()) {
            uint32_t cp = 0;
            size_t l = 0;
            decode_utf8_at(decoded, p, cp, l);
            if (is_cjk_codepoint(cp)) return true;
            p += l;
        }
        return false;
    }

    // Build deterministic bilingual contiguous draft lm_head token ID map (size rounded up to %64):
    //   1. ALL CONTROL / USER_DEFINED tokens (e.g. all 33 Qwen4 special tokens 248044..248076).
    //   2. Balanced 50/50 split of lowest-ID non-CJK (EN/Code/ASCII/digits) + lowest-ID CJK (Chinese).
    //   3. Sorted ascending by original token ID for sequential 64-row block slicing locality.
    // Returns empty vector if target_count == 0 or >= vocab.size() (caller uses full lm_head directly).
    std::vector<int32_t> build_bilingual_draft_ids(uint32_t target_count) const {
        if (vocab.empty() || target_count == 0u) return {};
        uint32_t want = (target_count + 63u) & ~63u;
        if (want >= (uint32_t) vocab.size()) return {};

        std::vector<int32_t> ctrl;
        std::vector<int32_t> non_cjk;
        std::vector<int32_t> cjk;
        ctrl.reserve(64);
        non_cjk.reserve(want);
        cjk.reserve(want);

        const size_t V = vocab.size();
        for (size_t i = 0; i < V; ++i) {
            const int32_t tt = (i < token_types.size()) ? token_types[i] : TOKEN_TYPE_NORMAL;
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
        // Top up from whichever bucket still has tokens if one script ran short
        if (take_cjk + take_non < rem) {
            const size_t extra_cjk = std::min<size_t>(cjk.size() - take_cjk, rem - (take_cjk + take_non));
            take_cjk += extra_cjk;
            const size_t extra_non = std::min<size_t>(non_cjk.size() - take_non, rem - (take_cjk + take_non));
            take_non += extra_non;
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
            if (id < 0 || (size_t) id >= vocab.size()) continue;
            const int32_t tt = ((size_t) id < token_types.size()) ? token_types[(size_t) id] : TOKEN_TYPE_NORMAL;
            if (tt == TOKEN_TYPE_CONTROL || tt == TOKEN_TYPE_USER_DEFINED) ++n_ctrl;
            else if (piece_has_cjk(id)) ++n_cjk;
            else ++n_non_cjk;
        }
    }
};

} // namespace quma
