// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! OpenAI-compatible HTTP + SSE API (`/health`, `/v1/models`, `/v1/models/:id`,
//! `/v1/chat/completions`, `/v1/quma/reset`).

use crate::stream::{ParsedToolCall, StreamDelta};
use crate::tokenizer::{
    encode_qwen4_chat, normalize_thinking_controls, ChatMessage, Qwen4ChatOptions, Qwen4Tokenizer,
};
use crate::worker::{CancelOnDrop, GenerationJob, JobEvent, ResetError, WorkerHandle};
use axum::extract::rejection::JsonRejection;
use axum::extract::{Path as AxumPath, Query, State};
use axum::http::{HeaderValue, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::Stream;
use quma_core::capi::*;
use quma_core::schema::Preset;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::convert::Infallible;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;
use tower_http::cors::{AllowOrigin, Any, CorsLayer};
use tracing::info;

const MAX_STOP_STRINGS: usize = 16;
const MAX_STOP_STRING_BYTES: usize = 128;

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[derive(Clone)]
pub struct AppState {
    pub worker: WorkerHandle,
    pub tokenizer: Arc<Qwen4Tokenizer>,
    pub preset: Arc<Preset>,
    pub model_id: String,
    pub bundle_id: String,
    pub spec_mode: String,
    pub allow_sampling: bool,
    pub greedy_locked: bool,
    pub use_graph: bool,
    pub estimated_vram_gib: f64,
    pub request_timeout_sec: u64,
    pub started_at: Instant,
    pub created_ts: u64,
    pub cors_allow_all: bool,
}

/// Match an HTTP `Origin` header against configured patterns (e.g. `http://localhost:*`,
/// `http://127.0.0.1:*`, exact origin, or explicit `"*"`).
pub fn is_origin_allowed(origin: &str, patterns: &[String]) -> bool {
    for pat in patterns {
        let p = pat.trim();
        if p == "*" {
            return true;
        }
        if let Some(prefix) = p.strip_suffix(":*") {
            // Match exact host (default port) OR host:<digits>
            if origin.eq_ignore_ascii_case(prefix) {
                return true;
            }
            if let Some(rest) = origin
                .get(..prefix.len())
                .filter(|s| s.eq_ignore_ascii_case(prefix))
                .and_then(|_| origin.get(prefix.len()..))
            {
                if let Some(port) = rest.strip_prefix(':') {
                    if !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()) {
                        return true;
                    }
                }
            }
        } else if origin.eq_ignore_ascii_case(p) {
            return true;
        }
    }
    false
}

pub fn build_router(state: AppState) -> Router {
    let cors = if state.cors_allow_all
        || state
            .preset
            .server_defaults
            .cors_allow_origins
            .iter()
            .any(|o| o.trim() == "*")
    {
        CorsLayer::new()
            .allow_origin(Any)
            .allow_methods(Any)
            .allow_headers(Any)
    } else {
        let mut allowed = state.preset.server_defaults.cors_allow_origins.clone();
        if allowed.is_empty() {
            allowed = vec![
                "http://localhost:*".to_string(),
                "http://127.0.0.1:*".to_string(),
                "http://[::1]:*".to_string(),
            ];
        }
        let patterns = Arc::new(allowed);
        CorsLayer::new()
            .allow_origin(AllowOrigin::predicate(move |origin: &HeaderValue, _| {
                origin
                    .to_str()
                    .map(|s| is_origin_allowed(s, &patterns))
                    .unwrap_or(false)
            }))
            .allow_methods(Any)
            .allow_headers(Any)
    };

    Router::new()
        .route("/health", get(health_handler))
        .route("/v1/models", get(models_handler))
        .route("/v1/models/:id", get(model_by_id_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route("/v1/quma/reset", post(reset_handler))
        .layer(cors)
        .with_state(state)
}

fn openai_error(
    status: StatusCode,
    err_type: &str,
    code: &str,
    message: impl Into<String>,
) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": message.into(),
                "type": err_type,
                "param": Value::Null,
                "code": code
            }
        })),
    )
        .into_response()
}

fn map_quma_status_to_http(status_code: i32) -> (StatusCode, &'static str, &'static str) {
    match status_code {
        QUMA_ERR_INVALID_ARG
        | QUMA_ERR_CONTEXT_OVERFLOW
        | QUMA_ERR_INVALID_TOKEN
        | QUMA_ERR_UNSUPPORTED => (
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_request",
        ),
        QUMA_ERR_BUSY => (
            StatusCode::TOO_MANY_REQUESTS,
            "rate_limit_error",
            "server_busy",
        ),
        QUMA_ERR_OUT_OF_MEMORY => (
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "out_of_vram",
        ),
        _ => (
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "engine_error",
        ),
    }
}

fn map_finish_reason(
    stats: &QumaGenStats,
    shell_stop_matched: bool,
    has_tool_calls: bool,
) -> &'static str {
    if has_tool_calls
        && (shell_stop_matched
            || stats.finish_reason == QUMA_FINISH_EOS
            || stats.finish_reason == QUMA_FINISH_STOP_ID)
    {
        return "tool_calls";
    }
    if shell_stop_matched {
        return "stop";
    }
    match stats.finish_reason {
        QUMA_FINISH_EOS | QUMA_FINISH_STOP_ID => "stop",
        QUMA_FINISH_LENGTH | QUMA_FINISH_CTX_LIMIT => "length",
        QUMA_FINISH_CANCELLED => "stop",
        _ => "stop",
    }
}

async fn health_handler(State(state): State<AppState>) -> Response {
    let info = match state.worker.live_info() {
        Ok(i) => i,
        Err(e) => {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({
                    "status": "degraded",
                    "error": e.to_string(),
                })),
            )
                .into_response();
        }
    };

    let abi = state.worker.abi_version();
    Json(json!({
        "status": "ok",
        "bundle_id": state.bundle_id,
        "model_id": state.model_id,
        "engine_abi_version": format!("0x{:08X}", abi),
        "gpu_name": info.gpu_name_str(),
        "gpu_arch": info.gpu_arch_str(),
        "gpu_cu_count": info.gpu_cu_count,
        "vocab_size": info.vocab_size,
        "max_ctx": info.max_ctx,
        "has_draft": info.has_draft != 0,
        "spec_mode": state.spec_mode,
        "greedy_locked": state.greedy_locked,
        "allow_sampling": state.allow_sampling,
        "spec_sampling_enabled": info.has_draft != 0 && !state.greedy_locked,
        "penalties_supported": (info.capabilities & QUMA_CAP_PENALTIES) != 0,
        "default_reasoning_effort": state.preset.tokenizer_config.chat_protocol.default_reasoning_effort,
        "use_graph": state.use_graph,
        "estimated_vram_gib": state.estimated_vram_gib,
        "request_timeout_sec": state.request_timeout_sec,
        "vram_total_bytes": info.vram_total_bytes,
        "vram_free_bytes": info.vram_free_bytes,
        "committed_len": info.committed_len,
        "queue_depth": state.worker.queue_depth(),
        "busy": state.worker.is_busy(),
        "uptime_sec": state.started_at.elapsed().as_secs(),
    }))
    .into_response()
}

fn model_object_json(state: &AppState) -> Value {
    let info = state.worker.static_info();
    json!({
        "id": state.model_id,
        "object": "model",
        "created": state.created_ts,
        "owned_by": "quma",
        "max_context_length": info.max_ctx,
        "vocab_size": info.vocab_size,
        "bundle_id": state.bundle_id,
    })
}

async fn models_handler(State(state): State<AppState>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [model_object_json(&state)]
    }))
}

async fn model_by_id_handler(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    if id.eq_ignore_ascii_case(&state.model_id) {
        Json(model_object_json(&state)).into_response()
    } else {
        openai_error(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "model_not_found",
            format!("model '{id}' not found; active model is '{}'", state.model_id),
        )
    }
}

#[derive(Debug, Deserialize, Default)]
struct ResetQuery {
    #[serde(default)]
    force: bool,
}

async fn reset_handler(
    State(state): State<AppState>,
    Query(query): Query<ResetQuery>,
) -> Response {
    match state.worker.reset_session(query.force).await {
        Ok(()) => Json(json!({ "status": "ok", "committed_len": 0 })).into_response(),
        Err(ResetError::Busy) => openai_error(
            StatusCode::CONFLICT,
            "invalid_request_error",
            "engine_busy",
            "GPU engine is currently busy processing a request; retry when idle or pass ?force=true to cancel active generation and reset.",
        ),
        Err(ResetError::Internal(msg)) => openai_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "reset_failed",
            msg,
        ),
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum StopSpec {
    Single(String),
    Multi(Vec<String>),
}

#[derive(Debug, Deserialize, Default)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

#[derive(Debug, Deserialize, Default)]
struct ChatTemplateKwargs {
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    preserve_thinking: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    max_tokens: Option<i32>,
    #[serde(default)]
    max_completion_tokens: Option<i32>,
    #[serde(default)]
    n: Option<i32>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<i32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stop: Option<StopSpec>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    preserve_thinking: Option<bool>,
    #[serde(default)]
    chat_template_kwargs: Option<ChatTemplateKwargs>,
    #[serde(default)]
    force_reset: bool,
    #[serde(default)]
    no_draft: bool,
}

#[derive(Serialize)]
struct UsagePayload {
    prompt_tokens: i32,
    completion_tokens: i32,
    total_tokens: i32,
    prompt_tokens_details: PromptTokensDetails,
}

#[derive(Serialize)]
struct PromptTokensDetails {
    cached_tokens: i32,
}

fn build_usage(stats: &QumaGenStats) -> UsagePayload {
    UsagePayload {
        prompt_tokens: stats.n_prompt,
        completion_tokens: stats.n_generated,
        total_tokens: stats.n_prompt + stats.n_generated,
        prompt_tokens_details: PromptTokensDetails {
            cached_tokens: stats.n_prefix_reused,
        },
    }
}

fn is_tool_choice_none(tc: Option<&Value>) -> bool {
    tc.and_then(|v| v.as_str())
        .map(|s| s.trim().eq_ignore_ascii_case("none"))
        .unwrap_or(false)
}

fn build_timings(stats: &QumaGenStats, greedy_locked: bool, effective_temperature: f32) -> Value {
    // First token is predicted at the end of prefill; `decode_ms` times the remaining (n_generated - 1) tokens.
    let decode_tokens = (stats.n_generated - 1).max(0) as f64;
    let decode_tok_s = if stats.decode_ms > 0.0 && decode_tokens > 0.0 {
        decode_tokens / (stats.decode_ms / 1000.0)
    } else {
        0.0
    };
    json!({
        "prefill_ms": stats.prefill_ms,
        "decode_ms": stats.decode_ms,
        "tok_per_s": decode_tok_s,
        "n_prefix_reused": stats.n_prefix_reused,
        "n_prompt_eval": stats.n_prompt_eval,
        "n_spec_rounds": stats.n_spec_rounds,
        "mean_accept": stats.mean_accept,
        "vram_free_bytes": stats.vram_free_bytes,
        "greedy_locked": greedy_locked,
        "effective_temperature": effective_temperature,
    })
}

fn format_tool_call_openai(tc: &ParsedToolCall) -> Value {
    json!({
        "index": tc.index,
        "id": tc.id,
        "type": "function",
        "function": {
            "name": tc.name,
            "arguments": tc.arguments
        }
    })
}

#[derive(Debug, PartialEq)]
struct ValidatedGenRequest {
    requested_max: Option<i32>,
    client_temperature: Option<f32>,
    effective_temperature: f32,
    effective_top_p: f32,
    effective_top_k: i32,
    effective_presence_penalty: f32,
    effective_frequency_penalty: f32,
    effective_repetition_penalty: f32,
    effective_seed: u64,
    stop_strings: Vec<String>,
}

fn default_sampling_profile(preset: &Preset, thinking_enabled: bool) -> (f32, f32, i32, f32, f32, f32) {
    let prof = if thinking_enabled {
        preset.generation_defaults.thinking_defaults.as_ref()
    } else {
        preset.generation_defaults.non_thinking_defaults.as_ref()
    };
    if let Some(p) = prof {
        return (
            p.temperature,
            p.top_p,
            p.top_k.max(0),
            p.presence_penalty,
            p.frequency_penalty,
            if p.repetition_penalty > 0.0 { p.repetition_penalty } else { 1.0 },
        );
    }
    if thinking_enabled {
        (1.0_f32, 0.95_f32, 20_i32, 0.0_f32, 0.0_f32, 1.0_f32)
    } else {
        (0.7_f32, 0.80_f32, 20_i32, 1.5_f32, 0.0_f32, 1.0_f32)
    }
}

fn validate_gen_request(
    req: &ChatCompletionRequest,
    preset: &Preset,
    greedy_locked: bool,
    thinking_enabled: bool,
) -> Result<ValidatedGenRequest, (&'static str, String)> {
    if req.messages.is_empty() {
        return Err(("empty_messages", "messages must be a non-empty array".into()));
    }
    if let Some(n) = req.n {
        if n != 1 {
            return Err((
                "unsupported_n",
                format!("only n=1 is supported on single-flight UMA engine (got n={n})"),
            ));
        }
    }

    // Omitted max_tokens/max_completion_tokens (or -1 from bridge adapters) fills remaining_ctx.
    let raw_max = req.max_completion_tokens.or(req.max_tokens);
    let requested_max = match raw_max {
        None | Some(-1) => None,
        Some(v) if v >= 1 => Some(v),
        Some(v) => {
            return Err((
                "invalid_max_tokens",
                format!("max_tokens must be >= 1 (or omitted / -1 for auto; got {v})"),
            ));
        }
    };

    if let Some(t) = req.temperature {
        if !t.is_finite() || t < 0.0 {
            return Err((
                "invalid_temperature",
                format!("temperature must be a finite number >= 0.0 (got {t})"),
            ));
        }
    }

    if let Some(p) = req.top_p {
        if !p.is_finite() {
            return Err((
                "invalid_top_p",
                format!("top_p must be a finite number (got {p})"),
            ));
        }
        if !greedy_locked && (p <= 0.0 || p > 1.0) {
            return Err((
                "invalid_top_p",
                format!("top_p must be a finite number in (0.0, 1.0] (got {p})"),
            ));
        }
    }

    if let Some(pp) = req.presence_penalty {
        if !pp.is_finite() || !(-2.0..=2.0).contains(&pp) {
            return Err((
                "invalid_presence_penalty",
                format!("presence_penalty must be a finite number in [-2.0, 2.0] (got {pp})"),
            ));
        }
    }

    if let Some(fp) = req.frequency_penalty {
        if !fp.is_finite() || !(-2.0..=2.0).contains(&fp) {
            return Err((
                "invalid_frequency_penalty",
                format!("frequency_penalty must be a finite number in [-2.0, 2.0] (got {fp})"),
            ));
        }
    }

    if let Some(rp) = req.repetition_penalty {
        if !rp.is_finite() || rp <= 0.0 {
            return Err((
                "invalid_repetition_penalty",
                format!("repetition_penalty must be a finite number > 0.0 (got {rp})"),
            ));
        }
    }

    let (def_temp, def_top_p, def_top_k, def_pres, def_freq, def_rep) =
        default_sampling_profile(preset, thinking_enabled);

    // Normalize common client conventions like top_k = -1 ("disabled") to 0.
    let normalized_top_k = match req.top_k {
        Some(k) if k <= 0 => 0,
        Some(k) => k,
        None => def_top_k,
    };

    let (
        effective_temperature,
        effective_top_p,
        effective_top_k,
        effective_presence_penalty,
        effective_frequency_penalty,
        effective_repetition_penalty,
        effective_seed,
    ) = if greedy_locked {
        (0.0_f32, 1.0_f32, 0_i32, 0.0_f32, 0.0_f32, 1.0_f32, 0_u64)
    } else {
        (
            req.temperature.unwrap_or(def_temp),
            req.top_p.unwrap_or(def_top_p),
            normalized_top_k,
            req.presence_penalty.unwrap_or(def_pres),
            req.frequency_penalty.unwrap_or(def_freq),
            req.repetition_penalty.unwrap_or(def_rep),
            req.seed.unwrap_or(preset.generation_defaults.seed),
        )
    };

    let stop_strings = match &req.stop {
        Some(StopSpec::Single(s)) => vec![s.clone()],
        Some(StopSpec::Multi(v)) => v.clone(),
        None => preset.generation_defaults.default_stop_strings.clone(),
    };
    if stop_strings.len() > MAX_STOP_STRINGS {
        return Err((
            "too_many_stop_sequences",
            format!(
                "at most {MAX_STOP_STRINGS} stop sequences are allowed (got {})",
                stop_strings.len()
            ),
        ));
    }
    for s in &stop_strings {
        if s.len() > MAX_STOP_STRING_BYTES {
            return Err((
                "stop_sequence_too_long",
                format!(
                    "each stop sequence must be <= {MAX_STOP_STRING_BYTES} bytes (got {} bytes)",
                    s.len()
                ),
            ));
        }
    }

    Ok(ValidatedGenRequest {
        requested_max,
        client_temperature: req.temperature,
        effective_temperature,
        effective_top_p,
        effective_top_k,
        effective_presence_penalty,
        effective_frequency_penalty,
        effective_repetition_penalty,
        effective_seed,
        stop_strings,
    })
}

async fn chat_completions_handler(
    State(state): State<AppState>,
    payload: Result<Json<ChatCompletionRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(j) => j,
        Err(rej) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_json",
                rej.body_text(),
            );
        }
    };

    let ctk = req.chat_template_kwargs.as_ref();
    let enable_thinking = req.enable_thinking.or(ctk.and_then(|c| c.enable_thinking));
    let reasoning_effort_str = req
        .reasoning_effort
        .as_deref()
        .or(ctk.and_then(|c| c.reasoning_effort.as_deref()));
    let preserve_thinking = req
        .preserve_thinking
        .or(ctk.and_then(|c| c.preserve_thinking))
        .unwrap_or(
            state
                .preset
                .tokenizer_config
                .chat_protocol
                .default_preserve_thinking,
        );

    let effort = match normalize_thinking_controls(
        enable_thinking,
        reasoning_effort_str,
        &state
            .preset
            .tokenizer_config
            .chat_protocol
            .default_reasoning_effort,
    ) {
        Ok(e) => e,
        Err(e) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_thinking_config",
                e.to_string(),
            );
        }
    };

    let validated = match validate_gen_request(
        &req,
        &state.preset,
        state.greedy_locked,
        effort.is_thinking_enabled(),
    ) {
        Ok(v) => v,
        Err((code, msg)) => {
            return openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", code, msg);
        }
    };

    let effective_tools = if is_tool_choice_none(req.tool_choice.as_ref()) {
        None
    } else {
        req.tools.as_deref()
    };

    let prompt_ids = match encode_qwen4_chat(
        &state.tokenizer,
        &req.messages,
        &Qwen4ChatOptions {
            tools: effective_tools,
            add_generation_prompt: true,
            reasoning_effort: effort,
            preserve_thinking,
        },
    ) {
        Ok(ids) => ids,
        Err(e) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "chat_template_error",
                e.to_string(),
            );
        }
    };

    let max_ctx = state.worker.static_info().max_ctx;
    let prompt_len_i32 = match i32::try_from(prompt_ids.len()) {
        Ok(n) if n < max_ctx => n,
        _ => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "context_length_exceeded",
                format!(
                    "prompt length ({}) exceeds or equals engine max_ctx ({})",
                    prompt_ids.len(),
                    max_ctx
                ),
            );
        }
    };

    let remaining_ctx = (max_ctx - prompt_len_i32).max(1);
    let max_new_tokens = match validated.requested_max {
        Some(v) => v.min(remaining_ctx),
        None => remaining_ctx,
    };

    let temperature = validated.effective_temperature;
    let top_p = validated.effective_top_p;
    let top_k = validated.effective_top_k;
    let presence_penalty = validated.effective_presence_penalty;
    let frequency_penalty = validated.effective_frequency_penalty;
    let repetition_penalty = validated.effective_repetition_penalty;
    let seed = validated.effective_seed;
    let stop_strings = validated.stop_strings;

    let mut flags = QUMA_GEN_FLAG_NONE;
    if state.greedy_locked {
        flags |= QUMA_GEN_FLAG_GREEDY;
        if let Some(ct) = validated.client_temperature {
            if ct > 0.0 {
                info!(
                    "Greedy locked (--greedy-lock): overrode client temperature={:.3} -> 0.0.",
                    ct
                );
            }
        }
    } else if temperature <= 0.0 {
        flags |= QUMA_GEN_FLAG_GREEDY;
    }
    if req.force_reset || !state.preset.server_defaults.prefix_reuse_enabled {
        flags |= QUMA_GEN_FLAG_FORCE_RESET;
    }
    if req.no_draft {
        flags |= QUMA_GEN_FLAG_NO_DRAFT;
    }
    if state.preset.generation_defaults.include_stop_token {
        flags |= QUMA_GEN_FLAG_INCLUDE_STOP_TOKEN;
    }
    if !state.preset.generation_defaults.use_default_eos {
        flags |= QUMA_GEN_FLAG_NO_DEFAULT_EOS;
    }

    let (event_tx, event_rx) = mpsc::unbounded_channel();
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let job_id = WorkerHandle::next_job_id();

    let job = GenerationJob {
        job_id,
        prompt_ids,
        max_new_tokens,
        temperature,
        top_p,
        top_k,
        presence_penalty,
        frequency_penalty,
        repetition_penalty,
        seed,
        flags,
        stop_ids: state.preset.generation_defaults.stop_token_ids.clone(),
        stop_strings,
        thinking_enabled: effort.is_thinking_enabled(),
        skip_special_tokens: state
            .preset
            .tokenizer_config
            .chat_protocol
            .skip_special_tokens_in_text,
        cancel_flag,
        event_tx,
    };

    let guard = match state.worker.try_submit(job) {
        Ok(g) => g,
        Err(_) => {
            return openai_error(
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limit_error",
                "server_busy",
                "Quma GPU request queue is full; retry shortly.",
            );
        }
    };

    let response_model = req.model.unwrap_or_else(|| state.model_id.clone());
    let created = unix_timestamp();
    let completion_id = format!("chatcmpl-quma-{created}-{job_id}");
    let timeout_sec = state.request_timeout_sec;
    let greedy_locked = state.greedy_locked;

    if req.stream {
        let include_usage = req.stream_options.map(|o| o.include_usage).unwrap_or(false);
        let deadline = if timeout_sec > 0 {
            Some(Box::pin(tokio::time::sleep(Duration::from_secs(timeout_sec))))
        } else {
            None
        };
        let sse_stream = QumaSseStream {
            rx: event_rx,
            guard,
            completion_id,
            model: response_model,
            created,
            sent_role: false,
            include_usage,
            greedy_locked,
            effective_temperature: temperature,
            deadline,
            pending_events: std::collections::VecDeque::new(),
            done: false,
        };
        let heartbeat = state.preset.server_defaults.sse_heartbeat_sec.max(5);
        Sse::new(sse_stream)
            .keep_alive(KeepAlive::new().interval(Duration::from_secs(heartbeat)))
            .into_response()
    } else {
        handle_non_streaming(
            event_rx,
            guard,
            completion_id,
            response_model,
            created,
            timeout_sec,
            greedy_locked,
            temperature,
        )
        .await
    }
}

#[allow(clippy::too_many_arguments)]
async fn handle_non_streaming(
    mut rx: mpsc::UnboundedReceiver<JobEvent>,
    mut guard: CancelOnDrop,
    completion_id: String,
    model: String,
    created: u64,
    timeout_sec: u64,
    greedy_locked: bool,
    effective_temperature: f32,
) -> Response {
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_calls: Vec<ParsedToolCall> = Vec::new();

    let deadline = if timeout_sec > 0 {
        Some(tokio::time::Instant::now() + Duration::from_secs(timeout_sec))
    } else {
        None
    };

    loop {
        let next_ev = if let Some(dl) = deadline {
            match tokio::time::timeout_at(dl, rx.recv()).await {
                Ok(ev) => ev,
                Err(_) => {
                    // Drop armed guard -> immediately cancels GPU inference!
                    drop(guard);
                    return openai_error(
                        StatusCode::GATEWAY_TIMEOUT,
                        "server_error",
                        "request_timeout",
                        format!("request exceeded configured timeout of {timeout_sec}s"),
                    );
                }
            }
        } else {
            rx.recv().await
        };

        let Some(ev) = next_ev else {
            break;
        };

        match ev {
            JobEvent::Delta(StreamDelta::Reasoning(s)) => reasoning.push_str(&s),
            JobEvent::Delta(StreamDelta::Content(s)) => content.push_str(&s),
            JobEvent::Delta(StreamDelta::ToolCall(tc)) => tool_calls.push(tc),
            JobEvent::Finished {
                stats,
                shell_stop_matched,
                has_tool_calls,
            } => {
                guard.disarm();
                let finish_reason = map_finish_reason(&stats, shell_stop_matched, has_tool_calls);
                let mut msg = json!({
                    "role": "assistant",
                    "content": if content.is_empty() && !tool_calls.is_empty() { Value::Null } else { Value::String(content) },
                });
                if !reasoning.is_empty() {
                    msg["reasoning_content"] = Value::String(reasoning);
                }
                if !tool_calls.is_empty() {
                    msg["tool_calls"] = Value::Array(
                        tool_calls.iter().map(format_tool_call_openai).collect(),
                    );
                }
                return Json(json!({
                    "id": completion_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "message": msg,
                        "finish_reason": finish_reason
                    }],
                    "usage": build_usage(&stats),
                    "quma_timings": build_timings(&stats, greedy_locked, effective_temperature),
                }))
                .into_response();
            }
            JobEvent::Error {
                status_code,
                message,
            } => {
                guard.disarm();
                let (http_st, err_type, code) = map_quma_status_to_http(status_code);
                return openai_error(http_st, err_type, code, message);
            }
        }
    }

    guard.disarm();
    openai_error(
        StatusCode::INTERNAL_SERVER_ERROR,
        "server_error",
        "worker_disconnected",
        "GPU worker channel closed unexpectedly",
    )
}

/// Custom SSE stream holding `CancelOnDrop` so client disconnect or timeout cancels GPU inference immediately!
struct QumaSseStream {
    rx: mpsc::UnboundedReceiver<JobEvent>,
    guard: CancelOnDrop,
    completion_id: String,
    model: String,
    created: u64,
    sent_role: bool,
    include_usage: bool,
    greedy_locked: bool,
    effective_temperature: f32,
    deadline: Option<Pin<Box<tokio::time::Sleep>>>,
    pending_events: std::collections::VecDeque<Event>,
    done: bool,
}

impl QumaSseStream {
    fn make_chunk(&self, delta: Value, finish_reason: Option<&str>) -> Event {
        let payload = json!({
            "id": self.completion_id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [{
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason
            }]
        });
        Event::default().data(payload.to_string())
    }

    fn ensure_role_queued(&mut self) {
        if !self.sent_role {
            self.sent_role = true;
            let ev = self.make_chunk(json!({ "role": "assistant" }), None);
            self.pending_events.push_back(ev);
        }
    }
}

impl Stream for QumaSseStream {
    type Item = Result<Event, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if let Some(ev) = self.pending_events.pop_front() {
            return Poll::Ready(Some(Ok(ev)));
        }
        if self.done {
            return Poll::Ready(None);
        }

        // Enforce request_timeout_sec even while waiting on GPU prefill/decode
        if let Some(dl) = self.deadline.as_mut() {
            if dl.as_mut().poll(cx).is_ready() {
                self.done = true;
                let err_ev = Event::default().data(
                    json!({
                        "error": {
                            "message": "request exceeded configured timeout",
                            "type": "server_error",
                            "code": "request_timeout"
                        }
                    })
                    .to_string(),
                );
                self.pending_events.push_back(err_ev);
                self.pending_events.push_back(Event::default().data("[DONE]"));
                // Leave guard armed so dropping stream cancels active GPU job!
                return Poll::Ready(self.pending_events.pop_front().map(Ok));
            }
        }

        match self.rx.poll_recv(cx) {
            Poll::Pending => Poll::Pending,
            Poll::Ready(None) => {
                self.done = true;
                self.guard.disarm();
                Poll::Ready(Some(Ok(Event::default().data("[DONE]"))))
            }
            Poll::Ready(Some(job_ev)) => match job_ev {
                JobEvent::Delta(StreamDelta::Reasoning(s)) => {
                    self.ensure_role_queued();
                    let ev = self.make_chunk(json!({ "reasoning_content": s }), None);
                    self.pending_events.push_back(ev);
                    Poll::Ready(self.pending_events.pop_front().map(Ok))
                }
                JobEvent::Delta(StreamDelta::Content(s)) => {
                    self.ensure_role_queued();
                    let ev = self.make_chunk(json!({ "content": s }), None);
                    self.pending_events.push_back(ev);
                    Poll::Ready(self.pending_events.pop_front().map(Ok))
                }
                JobEvent::Delta(StreamDelta::ToolCall(tc)) => {
                    self.ensure_role_queued();
                    let ev = self.make_chunk(
                        json!({ "tool_calls": [format_tool_call_openai(&tc)] }),
                        None,
                    );
                    self.pending_events.push_back(ev);
                    Poll::Ready(self.pending_events.pop_front().map(Ok))
                }
                JobEvent::Finished {
                    stats,
                    shell_stop_matched,
                    has_tool_calls,
                } => {
                    self.guard.disarm();
                    self.done = true;
                    self.ensure_role_queued();
                    let fr = map_finish_reason(&stats, shell_stop_matched, has_tool_calls);
                    let final_choice = json!({
                        "id": self.completion_id,
                        "object": "chat.completion.chunk",
                        "created": self.created,
                        "model": self.model,
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": fr
                        }],
                        "quma_timings": build_timings(&stats, self.greedy_locked, self.effective_temperature)
                    });
                    self.pending_events
                        .push_back(Event::default().data(final_choice.to_string()));

                    // OpenAI spec: when stream_options.include_usage is true, emit a dedicated
                    // trailing chunk with `choices: []` and `usage: {...}` before `[DONE]`.
                    if self.include_usage {
                        let usage_chunk = json!({
                            "id": self.completion_id,
                            "object": "chat.completion.chunk",
                            "created": self.created,
                            "model": self.model,
                            "choices": [],
                            "usage": build_usage(&stats),
                        });
                        self.pending_events
                            .push_back(Event::default().data(usage_chunk.to_string()));
                    }
                    self.pending_events.push_back(Event::default().data("[DONE]"));
                    Poll::Ready(self.pending_events.pop_front().map(Ok))
                }
                JobEvent::Error {
                    status_code,
                    message,
                } => {
                    self.guard.disarm();
                    self.done = true;
                    // Notice `ensure_role_queued` is intentionally NOT called on immediate error!
                    let err_ev = Event::default().data(
                        json!({
                            "error": {
                                "message": message,
                                "code": status_code
                            }
                        })
                        .to_string(),
                    );
                    self.pending_events.push_back(err_ev);
                    self.pending_events.push_back(Event::default().data("[DONE]"));
                    Poll::Ready(self.pending_events.pop_front().map(Ok))
                }
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_preset() -> Preset {
        serde_json::from_str(include_str!(
            "../../../../bundles/presets/qwen4-35b-a3b-gfx11.json"
        ))
        .unwrap()
    }

    fn dummy_req() -> ChatCompletionRequest {
        ChatCompletionRequest {
            model: None,
            messages: vec![ChatMessage {
                role: "user".into(),
                content: Some(Value::String("hi".into())),
                reasoning_content: None,
                reasoning: None,
                tool_calls: None,
                tool_call_id: None,
                id: None,
            }],
            tools: None,
            tool_choice: None,
            stream: false,
            stream_options: None,
            max_tokens: Some(32),
            max_completion_tokens: None,
            n: None,
            temperature: Some(0.0),
            top_p: Some(1.0),
            top_k: Some(0),
            presence_penalty: None,
            frequency_penalty: None,
            repetition_penalty: None,
            seed: None,
            stop: None,
            enable_thinking: None,
            reasoning_effort: None,
            preserve_thinking: None,
            chat_template_kwargs: None,
            force_reset: false,
            no_draft: false,
        }
    }

    #[test]
    fn cors_predicate_honors_localhost_and_blocks_evil_origin() {
        let patterns = vec![
            "http://localhost:*".to_string(),
            "http://127.0.0.1:*".to_string(),
        ];
        assert!(is_origin_allowed("http://localhost:3000", &patterns));
        assert!(is_origin_allowed("http://localhost", &patterns));
        assert!(is_origin_allowed("http://127.0.0.1:8080", &patterns));
        assert!(!is_origin_allowed("https://evil.example.com", &patterns));
        assert!(!is_origin_allowed("http://localhost.evil.com:3000", &patterns));
        assert!(is_origin_allowed("https://any.example", &["*".to_string()]));
    }

    #[test]
    fn input_validation_rejects_nan_neg_max_tokens_and_huge_stop() {
        let preset = test_preset();

        let mut r = dummy_req();
        r.temperature = Some(f32::NAN);
        assert_eq!(
            validate_gen_request(&r, &preset, false, true).unwrap_err().0,
            "invalid_temperature"
        );
        assert_eq!(
            validate_gen_request(&r, &preset, true, true).unwrap_err().0,
            "invalid_temperature"
        );

        let mut r = dummy_req();
        r.temperature = Some(f32::INFINITY);
        assert_eq!(
            validate_gen_request(&r, &preset, false, true).unwrap_err().0,
            "invalid_temperature"
        );

        let mut r = dummy_req();
        r.top_p = Some(0.0);
        // Rejected when sampling unlocked, tolerated when greedy_locked
        assert_eq!(
            validate_gen_request(&r, &preset, false, true).unwrap_err().0,
            "invalid_top_p"
        );
        let ok_locked = validate_gen_request(&r, &preset, true, true).expect("greedy_locked ignores top_p=0");
        assert_eq!(ok_locked.effective_top_p, 1.0);

        let mut r = dummy_req();
        r.max_tokens = Some(0);
        assert_eq!(
            validate_gen_request(&r, &preset, false, true).unwrap_err().0,
            "invalid_max_tokens"
        );

        let mut r = dummy_req();
        r.max_tokens = Some(-5);
        assert_eq!(
            validate_gen_request(&r, &preset, false, true).unwrap_err().0,
            "invalid_max_tokens"
        );

        // -1 or omitted max_tokens resolves to None (use full remaining_ctx)
        let mut r = dummy_req();
        r.max_tokens = Some(-1);
        assert_eq!(validate_gen_request(&r, &preset, true, true).unwrap().requested_max, None);
        r.max_tokens = None;
        assert_eq!(validate_gen_request(&r, &preset, true, true).unwrap().requested_max, None);

        // top_k = -1 normalizes to 0 (disabled) in both modes
        let mut r = dummy_req();
        r.top_k = Some(-1);
        assert_eq!(validate_gen_request(&r, &preset, false, true).unwrap().effective_top_k, 0);

        // greedy_locked overrides client temperature=0.7 / top_p / top_k / penalties / seed
        let mut r = dummy_req();
        r.temperature = Some(0.7);
        r.top_p = Some(0.9);
        r.top_k = Some(40);
        r.presence_penalty = Some(1.5);
        r.frequency_penalty = Some(0.5);
        r.repetition_penalty = Some(1.2);
        r.seed = Some(12345);
        let locked = validate_gen_request(&r, &preset, true, false).unwrap();
        assert_eq!(locked.effective_temperature, 0.0);
        assert_eq!(locked.effective_top_p, 1.0);
        assert_eq!(locked.effective_top_k, 0);
        assert_eq!(locked.effective_presence_penalty, 0.0);
        assert_eq!(locked.effective_frequency_penalty, 0.0);
        assert_eq!(locked.effective_repetition_penalty, 1.0);
        assert_eq!(locked.effective_seed, 0);
        assert_eq!(locked.client_temperature, Some(0.7));

        let unlocked = validate_gen_request(&r, &preset, false, false).unwrap();
        assert_eq!(unlocked.effective_temperature, 0.7);
        assert_eq!(unlocked.effective_top_p, 0.9);
        assert_eq!(unlocked.effective_top_k, 40);
        assert_eq!(unlocked.effective_presence_penalty, 1.5);
        assert_eq!(unlocked.effective_frequency_penalty, 0.5);
        assert_eq!(unlocked.effective_repetition_penalty, 1.2);
        assert_eq!(unlocked.effective_seed, 12345);

        let mut r = dummy_req();
        r.n = Some(2);
        assert_eq!(
            validate_gen_request(&r, &preset, false, true).unwrap_err().0,
            "unsupported_n"
        );

        let mut r = dummy_req();
        r.stop = Some(StopSpec::Multi(vec!["x".into(); MAX_STOP_STRINGS + 1]));
        assert_eq!(
            validate_gen_request(&r, &preset, false, true).unwrap_err().0,
            "too_many_stop_sequences"
        );

        let mut r = dummy_req();
        r.stop = Some(StopSpec::Single("a".repeat(MAX_STOP_STRING_BYTES + 1)));
        assert_eq!(
            validate_gen_request(&r, &preset, false, true).unwrap_err().0,
            "stop_sequence_too_long"
        );

        let ok = dummy_req();
        assert!(validate_gen_request(&ok, &preset, true, true).is_ok());
    }

    #[test]
    fn penalty_validation_and_qwen4_thinking_non_thinking_defaults() {
        let preset = test_preset();

        // 1. Omitted sampling params -> Qwen4 official Thinking defaults (temp=1.0, top_p=0.95, top_k=20, pres=0.0)
        let mut r = dummy_req();
        r.temperature = None;
        r.top_p = None;
        r.top_k = None;
        let th = validate_gen_request(&r, &preset, false, true).unwrap();
        assert!((th.effective_temperature - 1.0).abs() < 1e-6);
        assert!((th.effective_top_p - 0.95).abs() < 1e-6);
        assert_eq!(th.effective_top_k, 20);
        assert!((th.effective_presence_penalty - 0.0).abs() < 1e-6);
        assert!((th.effective_frequency_penalty - 0.0).abs() < 1e-6);
        assert!((th.effective_repetition_penalty - 1.0).abs() < 1e-6);

        // 2. Omitted sampling params -> Qwen4 official Non-thinking defaults (temp=0.7, top_p=0.80, top_k=20, pres=1.5)
        let nth = validate_gen_request(&r, &preset, false, false).unwrap();
        assert!((nth.effective_temperature - 0.7).abs() < 1e-6);
        assert!((nth.effective_top_p - 0.80).abs() < 1e-6);
        assert_eq!(nth.effective_top_k, 20);
        assert!((nth.effective_presence_penalty - 1.5).abs() < 1e-6);
        assert!((nth.effective_frequency_penalty - 0.0).abs() < 1e-6);
        assert!((nth.effective_repetition_penalty - 1.0).abs() < 1e-6);

        // 3. Explicit temperature=0 strictly respected as greedy in both modes
        let mut r_greedy = dummy_req();
        r_greedy.temperature = Some(0.0);
        r_greedy.top_p = None;
        r_greedy.top_k = None;
        assert_eq!(validate_gen_request(&r_greedy, &preset, false, true).unwrap().effective_temperature, 0.0);
        assert_eq!(validate_gen_request(&r_greedy, &preset, false, false).unwrap().effective_temperature, 0.0);

        // 4. Penalty range checks: presence/frequency in [-2.0, 2.0], repetition > 0.0
        for bad in [-2.1_f32, 2.1_f32, f32::NAN, f32::INFINITY] {
            let mut rp = dummy_req();
            rp.presence_penalty = Some(bad);
            assert_eq!(validate_gen_request(&rp, &preset, false, true).unwrap_err().0, "invalid_presence_penalty");

            let mut rf = dummy_req();
            rf.frequency_penalty = Some(bad);
            assert_eq!(validate_gen_request(&rf, &preset, false, true).unwrap_err().0, "invalid_frequency_penalty");
        }
        for bad_rep in [0.0_f32, -0.5_f32, f32::NAN, f32::INFINITY] {
            let mut rr = dummy_req();
            rr.repetition_penalty = Some(bad_rep);
            assert_eq!(validate_gen_request(&rr, &preset, false, true).unwrap_err().0, "invalid_repetition_penalty");
        }
        // Boundary valid penalties pass
        let mut rb = dummy_req();
        rb.presence_penalty = Some(-2.0);
        rb.frequency_penalty = Some(2.0);
        rb.repetition_penalty = Some(1.15);
        let ok_b = validate_gen_request(&rb, &preset, false, true).unwrap();
        assert_eq!(ok_b.effective_presence_penalty, -2.0);
        assert_eq!(ok_b.effective_frequency_penalty, 2.0);
        assert!((ok_b.effective_repetition_penalty - 1.15).abs() < 1e-6);
    }

    #[test]
    fn tool_choice_none_and_timings_contract() {
        assert!(is_tool_choice_none(Some(&Value::String("none".into()))));
        assert!(is_tool_choice_none(Some(&Value::String("NONE".into()))));
        assert!(!is_tool_choice_none(Some(&Value::String("auto".into()))));
        assert!(!is_tool_choice_none(None));

        let mut stats = QumaGenStats::default();
        stats.n_generated = 101;
        stats.decode_ms = 1000.0;
        stats.n_spec_rounds = 20;
        stats.mean_accept = 5.0;
        let t = build_timings(&stats, true, 0.0);
        assert_eq!(t["greedy_locked"], Value::Bool(true));
        assert_eq!(t["effective_temperature"], json!(0.0));
        // (101 - 1) / 1.0s = 100.0 tok/s
        assert!((t["tok_per_s"].as_f64().unwrap() - 100.0).abs() < 1e-6);

        // Single generated token (predicted at end of prefill) reports 0.0 decode tok/s instead of spike
        stats.n_generated = 1;
        stats.decode_ms = 0.01;
        let t1 = build_timings(&stats, true, 0.0);
        assert_eq!(t1["tok_per_s"].as_f64().unwrap(), 0.0);
    }
}
