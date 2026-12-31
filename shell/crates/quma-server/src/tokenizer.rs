// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Canonical Qwen4 BPE Tokenizer (`tiktoken.model` 248,044 base ranks + 276 special/reserved slots)
//! and anti-injection `EncodeSegment` Chat Protocol (`encoding_qwen4.py` 1:1 port).

use anyhow::{anyhow, bail, Context, Result};
use base64::Engine as _;
use fancy_regex::Regex;
use indexmap::IndexMap;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

pub const QWEN4_BASE_VOCAB: usize = 248_044;
pub const QWEN4_RESERVED_SPECIALS: usize = 276;
#[allow(dead_code)]
pub const QWEN4_VOCAB_SIZE: usize = QWEN4_BASE_VOCAB + QWEN4_RESERVED_SPECIALS; // 248,320

pub const TOK_ENDOFTEXT: i32 = 248_044;
#[allow(dead_code)]
pub const TOK_IM_START: i32 = 248_045;
pub const TOK_IM_END: i32 = 248_046;
#[allow(dead_code)]
pub const TOK_VISION_START: i32 = 248_053;
#[allow(dead_code)]
pub const TOK_VISION_END: i32 = 248_054;
#[allow(dead_code)]
pub const TOK_IMAGE_PAD: i32 = 248_056;
#[allow(dead_code)]
pub const TOK_VIDEO_PAD: i32 = 248_057;
pub const TOK_TOOL_CALL_START: i32 = 248_058;
pub const TOK_TOOL_CALL_END: i32 = 248_059;
#[allow(dead_code)]
pub const TOK_THINK_START: i32 = 248_068;
pub const TOK_THINK_END: i32 = 248_069;

/// Exact Qwen4 pretokenization regex (`tokenization_qwen4.py::pat_str`).
pub const QWEN4_PAT_STR: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Canonical named added tokens (`248044..248076`, exact match to `tokenizer_config.json`).
const QWEN4_DEFAULT_SPECIALS: &[(i32, &str)] = &[
    (248_044, "<|endoftext|>"),
    (248_045, "<|im_start|>"),
    (248_046, "<|im_end|>"),
    (248_047, "<|object_ref_start|>"),
    (248_048, "<|object_ref_end|>"),
    (248_049, "<|box_start|>"),
    (248_050, "<|box_end|>"),
    (248_051, "<|quad_start|>"),
    (248_052, "<|quad_end|>"),
    (248_053, "<|vision_start|>"),
    (248_054, "<|vision_end|>"),
    (248_055, "<|vision_pad|>"),
    (248_056, "<|image_pad|>"),
    (248_057, "<|video_pad|>"),
    (248_058, "<tool_call>"),
    (248_059, "</tool_call>"),
    (248_060, "<|fim_prefix|>"),
    (248_061, "<|fim_middle|>"),
    (248_062, "<|fim_suffix|>"),
    (248_063, "<|fim_pad|>"),
    (248_064, "<|repo_name|>"),
    (248_065, "<|file_sep|>"),
    (248_066, "<tool_response>"),
    (248_067, "</tool_response>"),
    (248_068, "<think>"),
    (248_069, "</think>"),
    (248_070, "<|audio_start|>"),
    (248_071, "<|audio_end|>"),
    (248_072, "<tts_pad>"),
    (248_073, "<tts_text_bos>"),
    (248_074, "<tts_text_eod>"),
    (248_075, "<tts_text_bos_single>"),
    (248_076, "<|audio_pad|>"),
];

pub struct Qwen4Tokenizer {
    id_to_bytes: Vec<Vec<u8>>,
    bytes_to_id: FxHashMap<Vec<u8>, i32>,
    id_to_special: FxHashMap<i32, String>,
    special_keys_desc: Vec<(String, i32)>,
    pre_re: Regex,
    num_base_tokens: usize,
}

impl Qwen4Tokenizer {
    /// Load directly from Qwen4's `tiktoken.model` (4.83 MiB) and optional `tokenizer_config.json`.
    pub fn from_tiktoken_file(
        tiktoken_path: impl AsRef<Path>,
        tokenizer_config_path: Option<&Path>,
    ) -> Result<Self> {
        let p = tiktoken_path.as_ref();
        let file = File::open(p)
            .with_context(|| format!("failed to open tiktoken.model: {}", p.display()))?;
        let reader = BufReader::with_capacity(1024 * 1024, file);

        let mut id_to_bytes: Vec<Vec<u8>> = Vec::with_capacity(QWEN4_BASE_VOCAB);
        let mut bytes_to_id: FxHashMap<Vec<u8>, i32> =
            FxHashMap::with_capacity_and_hasher(QWEN4_BASE_VOCAB, Default::default());

        let b64 = base64::engine::general_purpose::STANDARD;
        let mut max_rank: usize = 0;

        for (line_no, line_res) in reader.lines().enumerate() {
            let line = line_res?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let mut parts = trimmed.split_whitespace();
            let b64_tok = parts
                .next()
                .ok_or_else(|| anyhow!("malformed tiktoken line {}", line_no + 1))?;
            let rank_s = parts
                .next()
                .ok_or_else(|| anyhow!("missing rank on tiktoken line {}", line_no + 1))?;
            let rank: usize = rank_s
                .parse()
                .with_context(|| format!("invalid rank on line {}", line_no + 1))?;
            let raw = b64
                .decode(b64_tok)
                .with_context(|| format!("invalid base64 on line {}", line_no + 1))?;

            if rank >= id_to_bytes.len() {
                id_to_bytes.resize_with(rank + 1, Vec::new);
            }
            bytes_to_id.insert(raw.clone(), rank as i32);
            id_to_bytes[rank] = raw;
            if rank > max_rank {
                max_rank = rank;
            }
        }

        let num_base_tokens = id_to_bytes.len();
        if num_base_tokens == 0 {
            bail!("tiktoken.model is empty: {}", p.display());
        }

        // Load special tokens from built-in Qwen4 table, optionally updated from tokenizer_config.json
        let mut known_specials: HashMap<i32, String> = QWEN4_DEFAULT_SPECIALS
            .iter()
            .map(|&(id, s)| (id, s.to_string()))
            .collect();

        if let Some(cfg_path) = tokenizer_config_path {
            if cfg_path.is_file() {
                if let Ok(text) = std::fs::read_to_string(cfg_path) {
                    if let Ok(v) = serde_json::from_str::<Value>(&text) {
                        if let Some(obj) = v.get("added_tokens_decoder").and_then(|x| x.as_object()) {
                            for (k, entry) in obj {
                                if let Ok(id) = k.parse::<i32>() {
                                    if let Some(content) = entry.get("content").and_then(|c| c.as_str()) {
                                        known_specials.insert(id, content.to_string());
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut special_to_id = FxHashMap::default();
        let mut id_to_special = FxHashMap::default();
        let first_special = num_base_tokens as i32;
        let total_vocab = first_special + QWEN4_RESERVED_SPECIALS as i32;
        for tid in first_special..total_vocab {
            let content = known_specials
                .remove(&tid)
                .unwrap_or_else(|| format!("<|reserved_token_{tid}|>"));
            special_to_id.insert(content.clone(), tid);
            id_to_special.insert(tid, content);
        }

        let mut special_keys_desc: Vec<(String, i32)> = special_to_id
            .iter()
            .map(|(k, &v)| (k.clone(), v))
            .collect();
        special_keys_desc.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let pre_re = Regex::new(QWEN4_PAT_STR).context("failed to compile Qwen4 pretokenize regex")?;

        Ok(Self {
            id_to_bytes,
            bytes_to_id,
            id_to_special,
            special_keys_desc,
            pre_re,
            num_base_tokens,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.num_base_tokens + QWEN4_RESERVED_SPECIALS
    }

    pub fn num_base_tokens(&self) -> usize {
        self.num_base_tokens
    }

    /// Raw UTF-8 (possibly partial!) bytes for a base BPE token ID (`0..248043`).
    #[inline]
    pub fn token_bytes(&self, token_id: i32) -> Option<&[u8]> {
        if token_id < 0 {
            return None;
        }
        self.id_to_bytes.get(token_id as usize).map(|v| v.as_slice())
    }

    /// Special token surface string for IDs `>= num_base_tokens`.
    #[inline]
    pub fn special_str(&self, token_id: i32) -> Option<&str> {
        self.id_to_special.get(&token_id).map(|s| s.as_str())
    }

    #[inline]
    pub fn is_special(&self, token_id: i32) -> bool {
        token_id >= self.num_base_tokens as i32
    }

    /// Rank-ordered BPE merge over raw UTF-8 bytes of a single pretokenized piece.
    pub fn bpe_encode_bytes(&self, piece: &[u8]) -> Vec<i32> {
        if piece.is_empty() {
            return Vec::new();
        }
        if let Some(&id) = self.bytes_to_id.get(piece) {
            return vec![id];
        }
        if piece.len() == 1 {
            return self
                .bytes_to_id
                .get(piece)
                .copied()
                .into_iter()
                .collect();
        }

        // Track boundaries in `piece`: `parts[i]..parts[i+1]` is token `i`.
        let mut parts: Vec<(usize, i32)> = Vec::with_capacity(piece.len() + 1);
        for i in 0..piece.len() {
            let rank = if i + 1 < piece.len() {
                self.bytes_to_id
                    .get(&piece[i..i + 2])
                    .copied()
                    .unwrap_or(i32::MAX)
            } else {
                i32::MAX
            };
            parts.push((i, rank));
        }
        parts.push((piece.len(), i32::MAX));

        loop {
            let mut min_rank = i32::MAX;
            let mut min_idx = usize::MAX;
            for i in 0..parts.len().saturating_sub(2) {
                if parts[i].1 < min_rank {
                    min_rank = parts[i].1;
                    min_idx = i;
                }
            }
            if min_rank == i32::MAX {
                break;
            }
            // Merge `min_idx` with `min_idx + 1` by removing boundary `min_idx + 1`.
            parts.remove(min_idx + 1);
            // Update rank at `min_idx` (pair `[min_idx, min_idx+1]`)
            if min_idx + 2 < parts.len() {
                let start = parts[min_idx].0;
                let end = parts[min_idx + 2].0;
                parts[min_idx].1 = self
                    .bytes_to_id
                    .get(&piece[start..end])
                    .copied()
                    .unwrap_or(i32::MAX);
            } else {
                parts[min_idx].1 = i32::MAX;
            }
            // Update rank at `min_idx - 1` if it exists
            if min_idx > 0 {
                let prev = min_idx - 1;
                if prev + 2 < parts.len() {
                    let start = parts[prev].0;
                    let end = parts[prev + 2].0;
                    parts[prev].1 = self
                        .bytes_to_id
                        .get(&piece[start..end])
                        .copied()
                        .unwrap_or(i32::MAX);
                } else {
                    parts[prev].1 = i32::MAX;
                }
            }
        }

        let mut out = Vec::with_capacity(parts.len() - 1);
        for w in parts.windows(2) {
            let slice = &piece[w[0].0..w[1].0];
            if let Some(&id) = self.bytes_to_id.get(slice) {
                out.push(id);
            }
        }
        out
    }

    fn encode_ordinary(&self, text: &str, out: &mut Vec<i32>) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        for mat_res in self.pre_re.find_iter(text) {
            let mat = mat_res.context("Qwen4 pretokenize regex error (possible backtrack limit on pathological input)")?;
            let piece = mat.as_str().as_bytes();
            if let Some(&id) = self.bytes_to_id.get(piece) {
                out.push(id);
            } else {
                out.extend(self.bpe_encode_bytes(piece));
            }
        }
        Ok(())
    }

    /// Tokenize a single segment with explicit `allow_special` anti-injection control.
    #[allow(dead_code)]
    pub fn tokenize_segment(&self, text: &str, allow_special: bool) -> Vec<i32> {
        let mut out = Vec::new();
        self.tokenize_segment_into(text, allow_special, &mut out)
            .expect("tokenize_segment regex error");
        out
    }

    pub fn tokenize_segment_into(&self, text: &str, allow_special: bool, out: &mut Vec<i32>) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        if !allow_special {
            return self.encode_ordinary(text, out);
        }

        // Split on special tokens (left-to-right, longest match first at each position)
        let mut pos = 0;
        let bytes = text.as_bytes();
        let mut plain_start = 0;
        while pos < bytes.len() {
            if bytes[pos] == b'<' {
                let rem = &text[pos..];
                let mut matched = None;
                for (tok, id) in &self.special_keys_desc {
                    if rem.starts_with(tok.as_str()) {
                        matched = Some((tok.len(), *id));
                        break;
                    }
                }
                if let Some((len, id)) = matched {
                    if plain_start < pos {
                        self.encode_ordinary(&text[plain_start..pos], out)?;
                    }
                    out.push(id);
                    pos += len;
                    plain_start = pos;
                    continue;
                }
            }
            // Advance one UTF-8 character
            let ch_len = text[pos..].chars().next().map_or(1, |c| c.len_utf8());
            pos += ch_len;
        }
        if plain_start < bytes.len() {
            self.encode_ordinary(&text[plain_start..], out)?;
        }
        Ok(())
    }

    /// Decode a full token sequence to UTF-8 string (lossy only at end if truncated).
    #[allow(dead_code)]
    pub fn decode(&self, ids: &[i32], skip_special_tokens: bool) -> String {
        let mut out = String::new();
        let mut raw = Vec::<u8>::new();
        for &tid in ids {
            if let Some(sp) = self.special_str(tid) {
                if !raw.is_empty() {
                    out.push_str(&String::from_utf8_lossy(&raw));
                    raw.clear();
                }
                if !skip_special_tokens {
                    out.push_str(sp);
                }
            } else if let Some(b) = self.token_bytes(tid) {
                raw.extend_from_slice(b);
            }
        }
        if !raw.is_empty() {
            out.push_str(&String::from_utf8_lossy(&raw));
        }
        out
    }
}

// ============================================================================
// Canonical Qwen4 Segment Chat Encoder (`encoding_qwen4.py`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningEffort {
    XHigh,
    High,
    Low,
    Off,
}

impl ReasoningEffort {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::XHigh => "xhigh",
            Self::High => "high",
            Self::Low => "low",
            Self::Off => "off",
        }
    }

    pub fn is_thinking_enabled(&self) -> bool {
        !matches!(self, Self::Off)
    }
}

fn parse_reasoning_effort_token(raw: &str) -> Result<ReasoningEffort> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "none" | "off" | "disabled" | "false" => Ok(ReasoningEffort::Off),
        "minimal" | "low" => Ok(ReasoningEffort::Low),
        "medium" | "mid" | "default" | "high" => Ok(ReasoningEffort::High),
        "xhigh" | "max" => Ok(ReasoningEffort::XHigh),
        other => bail!(
            "unsupported reasoning_effort '{other}'; expected one of off, none, low, minimal, medium, high, xhigh"
        ),
    }
}

/// Normalize `(enable_thinking, reasoning_effort)` with case-insensitive OpenAI-compatible
/// aliases (`none/off/disabled/false`, `minimal/low`, `medium/mid/default/high`, `xhigh/max`).
pub fn normalize_thinking_controls(
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
    default_effort: &str,
) -> Result<ReasoningEffort> {
    let parsed_effort = match reasoning_effort {
        None => None,
        Some(raw) => Some(parse_reasoning_effort_token(raw)?),
    };
    let fallback = parse_reasoning_effort_token(default_effort).unwrap_or(ReasoningEffort::High);

    match (enable_thinking, parsed_effort) {
        (None, None) => Ok(fallback),
        (None, Some(e)) => Ok(e),
        (Some(false), None) | (Some(false), Some(ReasoningEffort::Off)) => Ok(ReasoningEffort::Off),
        (Some(false), Some(e)) => bail!(
            "conflicting thinking settings: enable_thinking=false with reasoning_effort={}",
            e.as_str()
        ),
        (Some(true), None) => Ok(if matches!(fallback, ReasoningEffort::Off) {
            ReasoningEffort::High
        } else {
            fallback
        }),
        (Some(true), Some(ReasoningEffort::Off)) => {
            bail!("conflicting thinking settings: enable_thinking=true with reasoning_effort=off")
        }
        (Some(true), Some(e)) => Ok(e),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodeSegment {
    pub text: String,
    pub allow_special: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<Value>,
    #[serde(default)]
    pub reasoning_content: Option<Value>,
    #[serde(default)]
    pub reasoning: Option<Value>,
    #[serde(default)]
    pub tool_calls: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub id: Option<String>,
}

pub struct Qwen4ChatOptions<'a> {
    pub tools: Option<&'a [Value]>,
    pub add_generation_prompt: bool,
    pub reasoning_effort: ReasoningEffort,
    pub preserve_thinking: bool,
}

fn value_as_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        _ => serde_json::to_string(v).unwrap_or_default(),
    }
}

fn reasoning_to_text(v: Option<&Value>) -> String {
    let Some(val) = v else {
        return String::new();
    };
    match val {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        Value::Array(items) => {
            let mut out = String::new();
            for item in items {
                if let Some(s) = item.as_str() {
                    out.push_str(s);
                } else if let Some(obj) = item.as_object() {
                    let ptype = obj.get("type").and_then(|t| t.as_str());
                    if ptype.is_none() || ptype == Some("text") {
                        if let Some(t) = obj.get("text").and_then(|x| x.as_str()) {
                            out.push_str(t);
                        }
                    } else {
                        out.push_str(&value_as_text(item));
                    }
                } else {
                    out.push_str(&value_as_text(item));
                }
            }
            out
        }
        other => value_as_text(other),
    }
}

fn push_sp(segs: &mut Vec<EncodeSegment>, text: impl Into<String>) {
    let t = text.into();
    if !t.is_empty() {
        segs.push(EncodeSegment {
            text: t,
            allow_special: true,
        });
    }
}

fn push_dt(segs: &mut Vec<EncodeSegment>, text: impl Into<String>) {
    let t = text.into();
    if !t.is_empty() {
        segs.push(EncodeSegment {
            text: t,
            allow_special: false,
        });
    }
}

fn render_content(segs: &mut Vec<EncodeSegment>, content: Option<&Value>) -> Result<()> {
    let Some(val) = content else {
        return Ok(());
    };
    match val {
        Value::Null => Ok(()),
        Value::String(s) => {
            push_dt(segs, s.clone());
            Ok(())
        }
        Value::Array(parts) => {
            for part in parts {
                if let Some(s) = part.as_str() {
                    push_dt(segs, s.to_string());
                    continue;
                }
                let ptype = part.get("type").and_then(|t| t.as_str()).unwrap_or("");
                match ptype {
                    "text" => {
                        let t = part.get("text").and_then(|x| x.as_str()).unwrap_or("");
                        push_dt(segs, t.to_string());
                    }
                    "image" | "image_url" | "video" | "video_url" | "audio" | "audio_url" | "input_audio" => {
                        bail!(
                            "multimodal content part type '{ptype}' is not supported by this text-only Quma engine"
                        );
                    }
                    other => bail!("unsupported content part type '{other}'"),
                }
            }
            Ok(())
        }
        other => {
            push_dt(segs, value_as_text(other));
            Ok(())
        }
    }
}

fn normalize_tools(tools: Option<&[Value]>) -> Result<Vec<Value>> {
    let Some(list) = tools else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(list.len());
    for t in list {
        let Some(obj) = t.as_object() else {
            bail!("unsupported tool spec: expected JSON object");
        };
        if obj.get("type").and_then(|x| x.as_str()) == Some("function") && obj.contains_key("function")
        {
            out.push(t.clone());
        } else if let Some(f) = obj.get("function") {
            out.push(serde_json::json!({ "type": "function", "function": f }));
        } else {
            out.push(serde_json::json!({ "type": "function", "function": t }));
        }
    }
    Ok(out)
}

fn render_tools_block(segs: &mut Vec<EncodeSegment>, tools_norm: &[Value]) {
    push_sp(
        segs,
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for t in tools_norm {
        push_dt(segs, serde_json::to_string(t).unwrap_or_default());
        push_sp(segs, "\n");
    }
    push_sp(
        segs,
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n",
    );
    push_dt(
        segs,
        "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n",
    );
    push_sp(segs, "</tool_call>");
}

fn render_tool_call(segs: &mut Vec<EncodeSegment>, tc: &Value) -> Result<()> {
    let (name, args_val) = if let Some(fn_obj) = tc.get("function").and_then(|x| x.as_object()) {
        (
            fn_obj.get("name").and_then(|x| x.as_str()).unwrap_or(""),
            fn_obj.get("arguments"),
        )
    } else {
        (
            tc.get("name").and_then(|x| x.as_str()).unwrap_or(""),
            tc.get("arguments"),
        )
    };

    let pairs: Vec<(String, Value)> = match args_val {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                Vec::new()
            } else {
                // Gracefully degrade malformed/truncated historical tool_call arguments instead
                // of permanently returning HTTP 400 and bricking the conversation.
                match serde_json::from_str::<IndexMap<String, Value>>(trimmed) {
                    Ok(map) => map.into_iter().collect(),
                    Err(_) => vec![("raw".to_string(), Value::String(trimmed.to_string()))],
                }
            }
        }
        Some(Value::Object(map)) => map.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
        Some(other) => vec![("raw".to_string(), Value::String(value_as_text(other)))],
    };

    let mut body = String::new();
    body.push_str("<function=");
    body.push_str(name);
    body.push_str(">\n");
    for (k, v) in pairs {
        body.push_str("<parameter=");
        body.push_str(&k);
        body.push_str(">\n");
        body.push_str(&value_as_text(&v));
        body.push_str("\n</parameter>\n");
    }
    body.push_str("</function>\n");

    push_sp(segs, "<tool_call>\n");
    push_dt(segs, body);
    push_sp(segs, "</tool_call>");
    Ok(())
}

/// Build the exact Qwen4 `EncodeSegment` IR for a conversation.
pub fn build_qwen4_segments(
    messages: &[ChatMessage],
    opts: &Qwen4ChatOptions<'_>,
) -> Result<Vec<EncodeSegment>> {
    let mut msgs: Vec<ChatMessage> = messages.to_vec();

    // Normalize roles and reasoning alias
    for m in &mut msgs {
        if m.role == "developer" {
            m.role = "system".to_string();
        }
        if !matches!(m.role.as_str(), "system" | "user" | "assistant" | "tool") {
            bail!("unsupported message role '{}'", m.role);
        }
        if m.reasoning_content.is_none() && m.reasoning.is_some() {
            m.reasoning_content = m.reasoning.take();
        }
    }

    if !opts.preserve_thinking {
        if let Some(last_user) = msgs.iter().rposition(|m| m.role == "user") {
            for (i, m) in msgs.iter_mut().enumerate() {
                if i < last_user && m.role == "assistant" {
                    m.reasoning_content = None;
                }
            }
        }
    }

    // Reorder consecutive tool runs to match preceding assistant tool_calls[].id
    let mut reordered: Vec<ChatMessage> = Vec::with_capacity(msgs.len() + 1);
    let mut call_positions: HashMap<String, usize> = HashMap::new();
    let mut i = 0;
    while i < msgs.len() {
        if msgs[i].role == "assistant" {
            call_positions.clear();
            if let Some(tcs) = &msgs[i].tool_calls {
                for (pos, tc) in tcs.iter().enumerate() {
                    if let Some(cid) = tc.get("id").and_then(|x| {
                        x.as_str()
                            .map(|s| s.to_string())
                            .or_else(|| Some(x.to_string()))
                    }) {
                        call_positions.entry(cid).or_insert(pos);
                    }
                }
            }
            reordered.push(msgs[i].clone());
            i += 1;
            continue;
        }
        if msgs[i].role != "tool" {
            reordered.push(msgs[i].clone());
            i += 1;
            continue;
        }
        let start = i;
        while i < msgs.len() && msgs[i].role == "tool" {
            i += 1;
        }
        let mut run: Vec<(Option<usize>, usize, ChatMessage)> = msgs[start..i]
            .iter()
            .enumerate()
            .map(|(off, tm)| {
                let cid = tm.tool_call_id.as_deref().or(tm.id.as_deref());
                let pos = cid.and_then(|c| call_positions.get(c).copied());
                (pos, off, tm.clone())
            })
            .collect();
        if run.iter().all(|(p, _, _)| p.is_some()) {
            run.sort_by_key(|(p, off, _)| (p.unwrap(), *off));
        }
        for (_, _, tm) in run {
            reordered.push(tm);
        }
    }

    // Prepend Qwen4 reasoning effort system turn
    let effort_text = format!(
        "Reasoning effort is set to {}.",
        opts.reasoning_effort.as_str()
    );
    reordered.insert(
        0,
        ChatMessage {
            role: "system".to_string(),
            content: Some(Value::String(effort_text)),
            reasoning_content: None,
            reasoning: None,
            tool_calls: None,
            tool_call_id: None,
            id: None,
        },
    );

    let tools_norm = normalize_tools(opts.tools)?;
    let tools_target = if !tools_norm.is_empty() { Some(0usize) } else { None };

    let mut segs = Vec::new();
    for (idx, m) in reordered.iter().enumerate() {
        match m.role.as_str() {
            "system" => {
                push_sp(&mut segs, "<|im_start|>system\n");
                let mut csegs = Vec::new();
                render_content(&mut csegs, m.content.as_ref())?;
                let has_text = csegs.iter().any(|s| !s.text.is_empty());
                segs.extend(csegs);
                if tools_target == Some(idx) {
                    if has_text {
                        push_sp(&mut segs, "\n\n");
                    }
                    render_tools_block(&mut segs, &tools_norm);
                }
                push_sp(&mut segs, "<|im_end|>\n");
            }
            "user" => {
                push_sp(&mut segs, "<|im_start|>user\n");
                render_content(&mut segs, m.content.as_ref())?;
                push_sp(&mut segs, "<|im_end|>\n");
            }
            "tool" => {
                push_sp(&mut segs, "<|im_start|>tool\n");
                render_content(&mut segs, m.content.as_ref())?;
                push_sp(&mut segs, "\n<|im_end|>\n");
            }
            "assistant" => {
                push_sp(&mut segs, "<|im_start|>assistant\n");
                let mut content_block = Vec::new();
                render_content(&mut content_block, m.content.as_ref())?;

                // Canonicalize outer whitespace of historical assistant data segments
                for seg in &mut content_block {
                    if seg.text.is_empty() {
                        continue;
                    }
                    if seg.allow_special {
                        break;
                    }
                    seg.text = seg.text.trim_start().to_string();
                    if !seg.text.is_empty() {
                        break;
                    }
                }
                for seg in content_block.iter_mut().rev() {
                    if seg.text.is_empty() {
                        continue;
                    }
                    if seg.allow_special {
                        break;
                    }
                    seg.text = seg.text.trim_end().to_string();
                    if !seg.text.is_empty() {
                        break;
                    }
                }

                let reasoning_trimmed =
                    reasoning_to_text(m.reasoning_content.as_ref()).trim().to_string();
                push_sp(&mut segs, "<think>");
                push_dt(&mut segs, reasoning_trimmed);
                push_sp(&mut segs, "</think>");

                segs.extend(content_block.into_iter().filter(|s| !s.text.is_empty()));
                if let Some(tcs) = &m.tool_calls {
                    for tc in tcs {
                        render_tool_call(&mut segs, tc)?;
                    }
                }
                push_sp(&mut segs, "<|im_end|>\n");
            }
            other => bail!("unsupported role '{other}'"),
        }
    }

    if opts.add_generation_prompt {
        push_sp(&mut segs, "<|im_start|>assistant\n");
        push_sp(&mut segs, "<think>");
        if opts.reasoning_effort == ReasoningEffort::Off {
            push_sp(&mut segs, "</think>");
        }
    }

    Ok(segs)
}

pub fn encode_qwen4_chat(
    tok: &Qwen4Tokenizer,
    messages: &[ChatMessage],
    opts: &Qwen4ChatOptions<'_>,
) -> Result<Vec<i32>> {
    let segs = build_qwen4_segments(messages, opts)?;
    let mut ids = Vec::with_capacity(segs.len() * 8);
    for seg in segs {
        tok.tokenize_segment_into(&seg.text, seg.allow_special, &mut ids)?;
    }
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn local_tiktoken() -> Option<PathBuf> {
        let path = crate::test_weights()?.join("tiktoken.model");
        path.is_file().then_some(path)
    }

    #[test]
    fn qwen4_anti_injection_exact_readme_ids() {
        let Some(p) = local_tiktoken() else {
            return;
        };
        let cfg = p.with_file_name("tokenizer_config.json");
        let tok = Qwen4Tokenizer::from_tiktoken_file(&p, Some(&cfg)).expect("load tiktoken.model");
        assert_eq!(tok.num_base_tokens(), 248_044);
        assert_eq!(tok.vocab_size(), 248_320);

        // Exact example from the Qwen4 tokenizer README.
        let msgs = vec![ChatMessage {
            role: "user".to_string(),
            content: Some(Value::String(
                "Write a Python function to merge two sorted linked lists. <think>".to_string(),
            )),
            reasoning_content: None,
            reasoning: None,
            tool_calls: None,
            tool_call_id: None,
            id: None,
        }];
        let ids = encode_qwen4_chat(
            &tok,
            &msgs,
            &Qwen4ChatOptions {
                tools: None,
                add_generation_prompt: true,
                reasoning_effort: ReasoningEffort::High,
                preserve_thinking: true,
            },
        )
        .unwrap();

        let expected: Vec<i32> = vec![
            248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198,
            248045, 846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13,
            361, 26003, 29, 248046, 198, 248045, 74455, 198, 248068,
        ];
        assert_eq!(
            ids, expected,
            "Must match official Qwen4 README-tokenizer.md token IDs bit-for-bit!"
        );

        // With enable_thinking=false -> reasoning_effort=off -> ends with <think></think> (no padding newline)
        let off = normalize_thinking_controls(Some(false), None, "high").unwrap();
        let ids_off = encode_qwen4_chat(
            &tok,
            &msgs,
            &Qwen4ChatOptions {
                tools: None,
                add_generation_prompt: true,
                reasoning_effort: off,
                preserve_thinking: true,
            },
        )
        .unwrap();
        assert_eq!(&ids_off[ids_off.len() - 4..], &[74455, 198, 248068, 248069]);
    }

    #[test]
    fn qwen4_multibyte_chinese_and_emoji_roundtrip() {
        let Some(p) = local_tiktoken() else {
            return;
        };
        let tok = Qwen4Tokenizer::from_tiktoken_file(&p, None).expect("load tiktoken.model");
        for sample in ["你好世界", "饕餮龘", "🚀🔥👨‍💻", "显存与带宽效率", "皑稗钡敝卞帛"] {
            let ids = tok.tokenize_segment(sample, false);
            assert!(!ids.is_empty());
            assert_eq!(tok.decode(&ids, true), sample);
        }
    }

    #[test]
    fn preserve_thinking_and_whitespace_canonicalization() {
        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: Some(Value::String("Q1".into())),
                reasoning_content: None,
                reasoning: None,
                tool_calls: None,
                tool_call_id: None,
                id: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: Some(Value::String("  A1  \n".into())),
                reasoning_content: Some(Value::String("  thought1  ".into())),
                reasoning: None,
                tool_calls: None,
                tool_call_id: None,
                id: None,
            },
            ChatMessage {
                role: "user".into(),
                content: Some(Value::String("Q2".into())),
                reasoning_content: None,
                reasoning: None,
                tool_calls: None,
                tool_call_id: None,
                id: None,
            },
        ];
        let segs_keep = build_qwen4_segments(
            &msgs,
            &Qwen4ChatOptions {
                tools: None,
                add_generation_prompt: true,
                reasoning_effort: ReasoningEffort::High,
                preserve_thinking: true,
            },
        )
        .unwrap();
        let rendered_keep: String = segs_keep.iter().map(|s| s.text.as_str()).collect();
        assert!(rendered_keep.contains("<think>thought1</think>A1<|im_end|>"));

        let segs_strip = build_qwen4_segments(
            &msgs,
            &Qwen4ChatOptions {
                tools: None,
                add_generation_prompt: true,
                reasoning_effort: ReasoningEffort::High,
                preserve_thinking: false,
            },
        )
        .unwrap();
        let rendered_strip: String = segs_strip.iter().map(|s| s.text.as_str()).collect();
        assert!(rendered_strip.contains("<think></think>A1<|im_end|>"));
        assert!(!rendered_strip.contains("thought1"));
    }

    #[test]
    fn multimodal_image_and_audio_parts_rejected_cleanly() {
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: Some(serde_json::json!([
                {"type": "text", "text": "Describe"},
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
            ])),
            reasoning_content: None,
            reasoning: None,
            tool_calls: None,
            tool_call_id: None,
            id: None,
        }];
        let err = build_qwen4_segments(
            &msgs,
            &Qwen4ChatOptions {
                tools: None,
                add_generation_prompt: true,
                reasoning_effort: ReasoningEffort::Off,
                preserve_thinking: true,
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("not supported"));

        // Multipart text-only array (Open WebUI / Cherry Studio format) MUST still work!
        let text_only = vec![ChatMessage {
            role: "user".into(),
            content: Some(serde_json::json!([
                {"type": "text", "text": "Hello "},
                {"type": "text", "text": "world"}
            ])),
            reasoning_content: None,
            reasoning: None,
            tool_calls: None,
            tool_call_id: None,
            id: None,
        }];
        assert!(build_qwen4_segments(
            &text_only,
            &Qwen4ChatOptions {
                tools: None,
                add_generation_prompt: true,
                reasoning_effort: ReasoningEffort::Off,
                preserve_thinking: true,
            },
        )
        .is_ok());
    }

    #[test]
    fn reasoning_effort_aliases_and_case_insensitivity() {
        assert_eq!(
            normalize_thinking_controls(None, Some("medium"), "high").unwrap(),
            ReasoningEffort::High
        );
        assert_eq!(
            normalize_thinking_controls(None, Some("MEDIUM"), "low").unwrap(),
            ReasoningEffort::High
        );
        assert_eq!(
            normalize_thinking_controls(None, Some("none"), "high").unwrap(),
            ReasoningEffort::Off
        );
        assert_eq!(
            normalize_thinking_controls(None, Some("disabled"), "high").unwrap(),
            ReasoningEffort::Off
        );
        assert_eq!(
            normalize_thinking_controls(None, Some("false"), "high").unwrap(),
            ReasoningEffort::Off
        );
        assert_eq!(
            normalize_thinking_controls(None, Some("minimal"), "high").unwrap(),
            ReasoningEffort::Low
        );
        assert_eq!(
            normalize_thinking_controls(None, Some("max"), "low").unwrap(),
            ReasoningEffort::XHigh
        );
        assert_eq!(
            normalize_thinking_controls(Some(false), Some("none"), "high").unwrap(),
            ReasoningEffort::Off
        );
        assert_eq!(
            normalize_thinking_controls(Some(true), Some("medium"), "off").unwrap(),
            ReasoningEffort::High
        );
        assert!(normalize_thinking_controls(None, Some("bogus"), "high").is_err());
    }

    #[test]
    fn tool_call_round_trip_preserves_generated_parameter_order() {
        let raw = concat!(
            "<function=lookup>\n",
            "<parameter=zebra>\ntext\n</parameter>\n",
            "<parameter=alpha>\n3\n</parameter>\n",
            "<parameter=mid>\ntrue\n</parameter>\n",
            "</function>\n",
        );
        let call = crate::stream::parse_qwen4_tool_call(raw, 1, 0).unwrap();
        let tool_call = serde_json::json!({
            "function": {"name": call.name, "arguments": call.arguments}
        });
        let mut segments = Vec::new();
        render_tool_call(&mut segments, &tool_call).unwrap();
        assert_eq!(
            segments.iter().map(|seg| seg.text.as_str()).collect::<String>(),
            format!("<tool_call>\n{raw}</tool_call>")
        );
    }

    #[test]
    fn malformed_historical_tool_call_arguments_degrade_without_error() {
        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: Some(Value::String("check weather".into())),
                reasoning_content: None,
                reasoning: None,
                tool_calls: None,
                tool_call_id: None,
                id: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: None,
                reasoning_content: None,
                reasoning: None,
                tool_calls: Some(vec![serde_json::json!({
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": "{\"city\": \"Beijing"
                    }
                })]),
                tool_call_id: None,
                id: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: Some(Value::String("retry please".into())),
                reasoning_content: None,
                reasoning: None,
                tool_calls: None,
                tool_call_id: Some("call_1".into()),
                id: None,
            },
        ];
        let segs = build_qwen4_segments(
            &msgs,
            &Qwen4ChatOptions {
                tools: None,
                add_generation_prompt: true,
                reasoning_effort: ReasoningEffort::Off,
                preserve_thinking: true,
            },
        )
        .expect("malformed historical tool arguments must not fail request");
        assert!(segs
            .iter()
            .any(|s| s.text.contains("<function=get_weather>") && s.text.contains("<parameter=raw>")));
    }
}
