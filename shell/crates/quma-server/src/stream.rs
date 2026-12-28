// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Rolling UTF-8 byte-buffer streaming detokenizer, token-ID `<think>`/`</think>` and
//! `<tool_call>`/`</tool_call>` state machine, and minimal-lag stop-string holdback.

use crate::tokenizer::{
    Qwen4Tokenizer, TOK_ENDOFTEXT, TOK_IM_END, TOK_THINK_END, TOK_TOOL_CALL_END,
    TOK_TOOL_CALL_START,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamPhase {
    InReasoning,
    InContent,
    InToolCall,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub index: usize,
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamDelta {
    Reasoning(String),
    Content(String),
    ToolCall(ParsedToolCall),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenStep {
    Continue,
    StopMatched,
    EosMatched,
}

pub struct IncrementalDetokenizer {
    phase: StreamPhase,
    pending_utf8: Vec<u8>,
    stop_holdback: String,
    tool_buf: String,
    stop_strings: Vec<String>,
    skip_special_tokens: bool,
    stop_matched: bool,
    tool_call_count: usize,
    req_id: u64,
}

impl IncrementalDetokenizer {
    pub fn new(
        thinking_enabled: bool,
        stop_strings: Vec<String>,
        req_id: u64,
        skip_special_tokens: bool,
    ) -> Self {
        let stop_strings = stop_strings
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect();
        Self {
            phase: if thinking_enabled {
                StreamPhase::InReasoning
            } else {
                StreamPhase::InContent
            },
            pending_utf8: Vec::with_capacity(8),
            stop_holdback: String::new(),
            tool_buf: String::new(),
            stop_strings,
            skip_special_tokens,
            stop_matched: false,
            tool_call_count: 0,
            req_id,
        }
    }

    pub fn stop_matched(&self) -> bool {
        self.stop_matched
    }

    pub fn has_tool_calls(&self) -> bool {
        self.tool_call_count > 0
    }

    /// Flush all valid UTF-8 characters from `pending_utf8`, retaining ONLY an incomplete
    /// 1..3 byte trailing sequence (never emitting U+FFFD mid-CJK/emoji!).
    fn decode_pending_incremental(&mut self, extra: &[u8]) -> String {
        self.pending_utf8.extend_from_slice(extra);
        let mut out = String::new();
        loop {
            if self.pending_utf8.is_empty() {
                break;
            }
            match std::str::from_utf8(&self.pending_utf8) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending_utf8.clear();
                    break;
                }
                Err(e) => {
                    let valid_up_to = e.valid_up_to();
                    if valid_up_to > 0 {
                        // Safe: guaranteed valid UTF-8 prefix
                        let prefix = std::str::from_utf8(&self.pending_utf8[..valid_up_to])
                            .unwrap_or_default();
                        out.push_str(prefix);
                    }
                    match e.error_len() {
                        None => {
                            // Incomplete multi-byte UTF-8 sequence (1..3 bytes) at end: wait for next token!
                            if valid_up_to > 0 {
                                self.pending_utf8.drain(..valid_up_to);
                            }
                            break;
                        }
                        Some(bad_len) => {
                            // Genuinely invalid UTF-8 bytes that can never become valid
                            out.push('\u{FFFD}');
                            self.pending_utf8.drain(..valid_up_to + bad_len);
                        }
                    }
                }
            }
        }
        out
    }

    /// Flush any remaining bytes in `pending_utf8` at a boundary or stream end.
    fn flush_pending_lossy(&mut self) -> String {
        if self.pending_utf8.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending_utf8).into_owned();
        self.pending_utf8.clear();
        s
    }

    fn emit_for_phase(phase: StreamPhase, text: String, out: &mut Vec<StreamDelta>) {
        if text.is_empty() {
            return;
        }
        match phase {
            StreamPhase::InReasoning => out.push(StreamDelta::Reasoning(text)),
            StreamPhase::InContent => out.push(StreamDelta::Content(text)),
            StreamPhase::InToolCall => {}
        }
    }

    /// Minimal-lag stop-string holdback: emits everything strictly before the longest
    /// suffix that is a proper prefix of any stop string.
    /// Per OpenAI reasoning conventions, user `stop` strings apply ONLY in `InContent`,
    /// never inside internal `<think>` reasoning (`InReasoning`) or `<tool_call>` bodies.
    fn push_with_stop_filter(&mut self, chunk: &str, out: &mut Vec<StreamDelta>) -> bool {
        if chunk.is_empty() {
            return false;
        }
        if self.phase == StreamPhase::InToolCall {
            self.tool_buf.push_str(chunk);
            return false;
        }
        if self.phase == StreamPhase::InReasoning || self.stop_strings.is_empty() {
            Self::emit_for_phase(self.phase, chunk.to_string(), out);
            return false;
        }

        self.stop_holdback.push_str(chunk);

        // 1. Check earliest match across all stop strings
        let mut earliest: Option<usize> = None;
        for s in &self.stop_strings {
            if let Some(pos) = self.stop_holdback.find(s.as_str()) {
                earliest = Some(match earliest {
                    Some(cur) => cur.min(pos),
                    None => pos,
                });
            }
        }
        if let Some(pos) = earliest {
            let prefix = self.stop_holdback[..pos].to_string();
            self.stop_holdback.clear();
            Self::emit_for_phase(self.phase, prefix, out);
            self.stop_matched = true;
            return true;
        }

        // 2. Keep ONLY longest suffix (on char boundary) that is a proper prefix of any stop string
        let mut keep_bytes = 0usize;
        for (idx, _) in self.stop_holdback.char_indices() {
            let suffix = &self.stop_holdback[idx..];
            if self
                .stop_strings
                .iter()
                .any(|st| st.len() > suffix.len() && st.starts_with(suffix))
            {
                keep_bytes = suffix.len();
                break;
            }
        }

        let emit_len = self.stop_holdback.len() - keep_bytes;
        if emit_len > 0 {
            let emit = self.stop_holdback[..emit_len].to_string();
            self.stop_holdback.drain(..emit_len);
            Self::emit_for_phase(self.phase, emit, out);
        }
        false
    }

    fn flush_holdback_for_current_phase(&mut self, out: &mut Vec<StreamDelta>) {
        if !self.stop_holdback.is_empty() {
            let tail = std::mem::take(&mut self.stop_holdback);
            Self::emit_for_phase(self.phase, tail, out);
        }
    }

    /// Process one generated token ID from `quma_token_callback`.
    pub fn push_token(
        &mut self,
        tok: &Qwen4Tokenizer,
        token_id: i32,
        out: &mut Vec<StreamDelta>,
    ) -> TokenStep {
        // Defense-in-depth EOS check (engine already withholds default EOS unless INCLUDE_STOP_TOKEN set)
        if token_id == TOK_IM_END || token_id == TOK_ENDOFTEXT {
            let tail = self.flush_pending_lossy();
            let _ = self.push_with_stop_filter(&tail, out);
            self.flush_holdback_for_current_phase(out);
            return TokenStep::EosMatched;
        }

        // Token-ID-driven control transitions (NEVER matched by literal string!)
        if token_id == TOK_THINK_END && self.phase == StreamPhase::InReasoning {
            let tail = self.flush_pending_lossy();
            if self.push_with_stop_filter(&tail, out) {
                return TokenStep::StopMatched;
            }
            self.flush_holdback_for_current_phase(out);
            self.phase = StreamPhase::InContent;
            return TokenStep::Continue;
        }

        if token_id == TOK_TOOL_CALL_START {
            let tail = self.flush_pending_lossy();
            if self.push_with_stop_filter(&tail, out) {
                return TokenStep::StopMatched;
            }
            self.flush_holdback_for_current_phase(out);
            self.tool_buf.clear();
            self.phase = StreamPhase::InToolCall;
            return TokenStep::Continue;
        }

        if token_id == TOK_TOOL_CALL_END && self.phase == StreamPhase::InToolCall {
            let tail = self.flush_pending_lossy();
            self.tool_buf.push_str(&tail);
            if let Some(tc) = parse_qwen4_tool_call(&self.tool_buf, self.req_id, self.tool_call_count) {
                self.tool_call_count += 1;
                out.push(StreamDelta::ToolCall(tc));
            }
            self.tool_buf.clear();
            self.phase = StreamPhase::InContent;
            return TokenStep::Continue;
        }

        // Other special tokens: skip in text output by default
        if tok.is_special(token_id) {
            if !self.skip_special_tokens {
                if let Some(sp) = tok.special_str(token_id) {
                    let tail = self.flush_pending_lossy();
                    if self.push_with_stop_filter(&tail, out) {
                        return TokenStep::StopMatched;
                    }
                    if self.push_with_stop_filter(sp, out) {
                        return TokenStep::StopMatched;
                    }
                }
            }
            return TokenStep::Continue;
        }

        // Ordinary base BPE token bytes -> incremental UTF-8 -> stop-string holdback
        if let Some(raw) = tok.token_bytes(token_id) {
            let chunk = self.decode_pending_incremental(raw);
            if self.push_with_stop_filter(&chunk, out) {
                return TokenStep::StopMatched;
            }
        }
        TokenStep::Continue
    }

    /// Flush trailing buffered bytes/holdback after `quma_generate()` returns cleanly.
    pub fn finish(&mut self, out: &mut Vec<StreamDelta>) {
        if self.stop_matched {
            self.pending_utf8.clear();
            self.stop_holdback.clear();
            return;
        }
        let tail = self.flush_pending_lossy();
        if self.phase == StreamPhase::InToolCall {
            self.tool_buf.push_str(&tail);
            if !self.tool_buf.is_empty() {
                // Generation truncated mid-tool-call (e.g. max_tokens): preserve partial text rather than silently dropping
                let partial = std::mem::take(&mut self.tool_buf);
                out.push(StreamDelta::Content(format!("<tool_call>{partial}")));
            }
            return;
        }
        if !self.push_with_stop_filter(&tail, out) {
            self.flush_holdback_for_current_phase(out);
        }
    }
}

/// Parse Qwen4 XML-ish `<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>` block.
pub fn parse_qwen4_tool_call(body: &str, req_id: u64, index: usize) -> Option<ParsedToolCall> {
    let trimmed = body.trim();
    let rest = trimmed.strip_prefix("<function=")?;
    let end_name = rest.find('>')?;
    let name = rest[..end_name].trim().to_string();
    let after_name = &rest[end_name + 1..];
    let inner = after_name
        .strip_suffix("</function>")
        .or_else(|| after_name.rsplit_once("</function>").map(|(a, _)| a))
        .unwrap_or(after_name);

    let mut args = Map::new();
    let mut cursor = inner;
    while let Some(p_start) = cursor.find("<parameter=") {
        let after_p = &cursor[p_start + "<parameter=".len()..];
        let Some(k_end) = after_p.find('>') else {
            break;
        };
        let key = after_p[..k_end].trim().to_string();
        let mut val_part = &after_p[k_end + 1..];
        if let Some(stripped) = val_part.strip_prefix("\r\n") {
            val_part = stripped;
        } else if let Some(stripped) = val_part.strip_prefix('\n') {
            val_part = stripped;
        }
        let Some(v_end) = val_part.find("</parameter>") else {
            break;
        };
        let mut raw_val = &val_part[..v_end];
        if let Some(stripped) = raw_val.strip_suffix("\r\n") {
            raw_val = stripped;
        } else if let Some(stripped) = raw_val.strip_suffix('\n') {
            raw_val = stripped;
        }
        let json_val = serde_json::from_str::<Value>(raw_val)
            .unwrap_or_else(|_| Value::String(raw_val.to_string()));
        args.insert(key, json_val);
        cursor = &val_part[v_end + "</parameter>".len()..];
    }

    let arguments = serde_json::to_string(&Value::Object(args)).unwrap_or_else(|_| "{}".into());
    Some(ParsedToolCall {
        index,
        id: format!("call_quma_{req_id}_{index}"),
        name,
        arguments,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn load_local_tok() -> Option<Qwen4Tokenizer> {
        let p = PathBuf::from(r"D:\models\qwen4\bf16\tiktoken.model");
        if p.is_file() {
            Some(Qwen4Tokenizer::from_tiktoken_file(&p, None).unwrap())
        } else {
            None
        }
    }

    #[test]
    fn split_cjk_emoji_and_mixed_token_618_zero_mojibake() {
        let Some(tok) = load_local_tok() else {
            return;
        };
        // Verified split tokens:
        // "饕餮" -> [96286 (e9a5), 243 (95), 96682 (e9a4), 106 (ae)]
        // "🚀" -> [9008 (f09f), 248 (9a), 222 (80)]
        // Mixed token 618 = b" \xe2\x80" followed by b"\x94" (token 242 -> em-dash U+2014!)
        let mut detok = IncrementalDetokenizer::new(false, vec![], 1, true);
        let mut all_chunks = Vec::new();
        let stream_ids = [96286, 243, 96682, 106, 9008, 248, 222, 618, 242];
        for tid in stream_ids {
            let mut deltas = Vec::new();
            assert_eq!(detok.push_token(&tok, tid, &mut deltas), TokenStep::Continue);
            for d in deltas {
                if let StreamDelta::Content(s) = d {
                    assert!(!s.contains('\u{FFFD}'), "saw mojibake in chunk: {s:?}");
                    all_chunks.push(s);
                }
            }
        }
        let mut tail = Vec::new();
        detok.finish(&mut tail);
        for d in tail {
            if let StreamDelta::Content(s) = d {
                all_chunks.push(s);
            }
        }
        let joined: String = all_chunks.concat();
        assert_eq!(joined, "饕餮🚀 —");
        // Verify mixed token 618 flushed its leading ASCII space immediately before receiving 242!
        assert!(all_chunks.iter().any(|c| c == " "));
    }

    #[test]
    fn think_fsm_splits_reasoning_and_content_by_token_id() {
        let Some(tok) = load_local_tok() else {
            return;
        };
        let mut detok = IncrementalDetokenizer::new(true, vec![], 2, true);
        let mut ids = tok.tokenize_segment("先思考", false);
        ids.push(TOK_THINK_END);
        ids.extend(tok.tokenize_segment("最终答案", false));

        let mut reasoning = String::new();
        let mut content = String::new();
        for tid in ids {
            let mut deltas = Vec::new();
            assert_eq!(detok.push_token(&tok, tid, &mut deltas), TokenStep::Continue);
            for d in deltas {
                match d {
                    StreamDelta::Reasoning(s) => reasoning.push_str(&s),
                    StreamDelta::Content(s) => content.push_str(&s),
                    _ => {}
                }
            }
        }
        let mut tail = Vec::new();
        detok.finish(&mut tail);
        assert_eq!(reasoning, "先思考");
        assert_eq!(content, "最终答案");
    }

    #[test]
    fn stop_string_holdback_triggers_mid_stream_with_zero_leak() {
        let Some(tok) = load_local_tok() else {
            return;
        };
        let mut detok = IncrementalDetokenizer::new(false, vec!["STOP_HERE".to_string()], 3, true);
        let ids = tok.tokenize_segment("Hello world STOP_HERE trailing text", false);
        let mut emitted = String::new();
        let mut stopped = false;
        for tid in ids {
            let mut deltas = Vec::new();
            let step = detok.push_token(&tok, tid, &mut deltas);
            for d in deltas {
                if let StreamDelta::Content(s) = d {
                    emitted.push_str(&s);
                }
            }
            if step == TokenStep::StopMatched {
                stopped = true;
                break;
            }
        }
        assert!(stopped);
        assert!(detok.stop_matched());
        assert_eq!(emitted, "Hello world ");
    }

    #[test]
    fn stop_string_holdback_handles_chinese_utf8_boundaries() {
        let Some(tok) = load_local_tok() else {
            return;
        };
        let mut detok = IncrementalDetokenizer::new(false, vec!["停止标记".to_string()], 4, true);
        let ids = tok.tokenize_segment("这是测试文本停止标记后面的内容不应该输出", false);
        let mut emitted = String::new();
        let mut stopped = false;
        for tid in ids {
            let mut deltas = Vec::new();
            let step = detok.push_token(&tok, tid, &mut deltas);
            for d in deltas {
                if let StreamDelta::Content(s) = d {
                    emitted.push_str(&s);
                }
            }
            if step == TokenStep::StopMatched {
                stopped = true;
                break;
            }
        }
        assert!(stopped);
        assert_eq!(emitted, "这是测试文本");
    }

    #[test]
    fn stop_string_does_not_trigger_inside_think_reasoning() {
        let Some(tok) = load_local_tok() else {
            return;
        };
        let mut detok = IncrementalDetokenizer::new(true, vec!["END".to_string()], 5, true);
        let mut ids = tok.tokenize_segment("Thinking END still thinking", false);
        ids.push(TOK_THINK_END);
        ids.extend(tok.tokenize_segment("Answer body END ignored", false));

        let mut reasoning = String::new();
        let mut content = String::new();
        let mut stopped = false;
        for tid in ids {
            let mut deltas = Vec::new();
            let step = detok.push_token(&tok, tid, &mut deltas);
            for d in deltas {
                match d {
                    StreamDelta::Reasoning(s) => reasoning.push_str(&s),
                    StreamDelta::Content(s) => content.push_str(&s),
                    _ => {}
                }
            }
            if step == TokenStep::StopMatched {
                stopped = true;
                break;
            }
        }
        assert!(stopped);
        assert_eq!(reasoning, "Thinking END still thinking");
        assert_eq!(content, "Answer body ");
    }

    #[test]
    fn parse_qwen4_tool_call_xml_block() {
        let raw = "\n<function=get_weather>\n<parameter=city>\nBeijing\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n";
        let tc1 = parse_qwen4_tool_call(raw, 10, 0).expect("parse tool call");
        let tc2 = parse_qwen4_tool_call(raw, 11, 0).expect("parse tool call");
        assert_eq!(tc1.name, "get_weather");
        assert_eq!(tc1.id, "call_quma_10_0");
        assert_ne!(tc1.id, tc2.id, "tool call IDs must be unique across turns");
        let v: Value = serde_json::from_str(&tc1.arguments).unwrap();
        assert_eq!(v["city"], "Beijing");
        assert_eq!(v["days"], 3);
    }
}
