// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Explicit MiniCPM-o mode for a dedicated local llama-server. The backend owns
//! the GGUF tokenizer, template and KV state for text chat.
use super::*;
use crate::{default_builtin_preset, resolve_request_timeout_sec, Cli};
use anyhow::{ensure, Context as _, Result};
use futures_util::{stream, TryStreamExt};
use reqwest::Client;
use std::{collections::VecDeque, io};
use tokio::{
    io::AsyncBufReadExt,
    sync::{OwnedSemaphorePermit, Semaphore},
};
use tokio_util::io::StreamReader;

const BUNDLE: &str = "minicpm-o-5.5-gguf";

struct Bridge {
    client: Client,
    backend: String,
    expected_ctx: Option<i32>,
    model: String,
    default_thinking: String,
    timeout: u64,
    start: Instant,
    slot: Arc<Semaphore>,
    defaults: Preset,
}
type Shared = Arc<Bridge>;

pub(crate) async fn serve(cli: Cli, port: u16) -> Result<()> {
    let addr: std::net::SocketAddr = format!(
        "{}:{}",
        cli.host.as_deref().unwrap_or("127.0.0.1"),
        cli.port.unwrap_or(8080)
    )
    .parse()?;
    ensure!(
        addr.ip().is_loopback(),
        "MiniCPM mode requires a loopback address"
    );
    ensure!(
        addr.port() != port,
        "backend and listener ports must differ"
    );
    let defaults = default_builtin_preset();
    let timeout = resolve_request_timeout_sec(
        cli.request_timeout,
        cli.ctx.unwrap_or_default(),
        defaults.server_defaults.request_timeout_sec,
    );
    let mut client = Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(4));
    if timeout > 0 {
        client = client.timeout(Duration::from_secs(timeout));
    }
    let default_thinking =
        normalize_thinking_controls(None, cli.default_thinking.as_deref(), "off")?
            .as_str()
            .to_owned();
    let app = Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/models/:id", get(model_by_id))
        .route("/v1/quma/reset", post(reset))
        .route("/v1/chat/completions", post(chat))
        .layer(local_cors(cli.cors_allow_all, &[]))
        .with_state(Arc::new(Bridge {
            client: client.build()?,
            backend: format!("http://127.0.0.1:{port}"),
            expected_ctx: cli.ctx,
            model: cli.model_id.unwrap_or_else(|| "minicpm-o-5.5".into()),
            default_thinking,
            timeout,
            start: Instant::now(),
            slot: Arc::new(Semaphore::new(1)),
            defaults,
        }));
    let listener = tokio::net::TcpListener::bind(addr).await?;
    info!("Quma MiniCPM-o listening at http://{addr}/v1 via llama-server on 127.0.0.1:{port}");
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}

fn unavailable(e: impl std::fmt::Display) -> Response {
    openai_error(
        StatusCode::SERVICE_UNAVAILABLE,
        "server_error",
        "backend_unavailable",
        e.to_string(),
    )
}

fn invalid(e: impl std::fmt::Display) -> Response {
    openai_error(
        StatusCode::BAD_REQUEST,
        "invalid_request_error",
        "invalid_request",
        e.to_string(),
    )
}

fn busy() -> Response {
    openai_error(
        StatusCode::CONFLICT,
        "invalid_request_error",
        "engine_busy",
        "MiniCPM is busy. Retry when idle.",
    )
}

impl Bridge {
    async fn get(&self, path: &str) -> Result<Value> {
        Ok(self
            .client
            .get(format!("{}{path}", self.backend))
            .timeout(Duration::from_secs(5))
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?)
    }

    async fn metadata(&self) -> Result<Value> {
        let (props, listing) = tokio::try_join!(self.get("/props"), self.get("/v1/models"))?;
        ensure!(
            props["total_slots"] == 1,
            "MiniCPM requires llama-server --parallel 1"
        );
        let ctx = props["default_generation_settings"]["n_ctx"]
            .as_u64()
            .context("missing context length in /props")?;
        if let Some(expected) = self.expected_ctx {
            ensure!(
                ctx == expected as u64,
                "expected --ctx {expected}, got {ctx} from llama-server"
            );
        }
        let model = &listing["data"][0];
        let id = model["id"].as_str().context("empty model list")?;
        let name = format!("{} {}", id, props["model_path"])
            .to_ascii_lowercase()
            .replace(['-', '_', '.'], "");
        ensure!(
            name.contains("minicpmo55"),
            "expected a MiniCPM-o 5.5 backend"
        );
        Ok(json!({
            "id":self.model, "object":"model","created":model["created"],"owned_by":"quma",
            "backend":"llama.cpp", "backend_model":id, "bundle_id":BUNDLE,
            "max_context_length":ctx, "vocab_size":model["meta"]["n_vocab"],
            "modalities":{"vision":false,"audio":false},
        }))
    }

    async fn erase(&self) -> Result<()> {
        let res = self
            .client
            .post(format!("{}/slots/0?action=erase", self.backend))
            .json(&json!({}))
            .send()
            .await?
            .error_for_status()
            .context("reset requires llama-server --slot-save-path <directory> --cache-ram 0")?;
        let report: Value = res.json().await?;
        ensure!(
            report["id_slot"] == 0 && report["n_erased"].is_number(),
            "invalid reset response from llama-server"
        );
        Ok(())
    }
}

async fn health(State(s): State<Shared>) -> Response {
    match s.metadata().await {
        Ok(model) => Json(json!({
            "status":"ok", "model_id":s.model, "bundle_id":BUNDLE,
            "backend":"llama.cpp", "backend_model":model["backend_model"],
            "modalities":model["modalities"],
            "max_ctx":model["max_context_length"], "vocab_size":model["vocab_size"],
            "has_draft":false,"spec_mode":"disabled","greedy_locked":false,"allow_sampling":true,
            "default_reasoning_effort":s.default_thinking,"request_timeout_sec":s.timeout,
            "uptime_sec":s.start.elapsed().as_secs(),"busy":s.slot.available_permits()==0
        }))
        .into_response(),
        Err(e) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status":"degraded","error":e.to_string()})),
        )
            .into_response(),
    }
}

async fn models(State(s): State<Shared>) -> Response {
    match s.metadata().await {
        Ok(model) => Json(json!({"object":"list","data":[model]})).into_response(),
        Err(e) => unavailable(e),
    }
}

async fn model_by_id(State(s): State<Shared>, AxumPath(id): AxumPath<String>) -> Response {
    if !s.model.eq_ignore_ascii_case(&id) {
        return openai_error(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "model_not_found",
            "Unknown model",
        );
    }
    match s.metadata().await {
        Ok(model) => Json(model).into_response(),
        Err(e) => unavailable(e),
    }
}

async fn reset(State(s): State<Shared>) -> Response {
    let Ok(_permit) = s.slot.clone().try_acquire_owned() else {
        return busy();
    };
    if let Err(e) = s.metadata().await {
        return unavailable(e);
    }
    match s.erase().await {
        Ok(()) => Json(json!({"status":"ok","committed_len":0})).into_response(),
        Err(e) => unavailable(e),
    }
}

// Forward only text messages. In particular, never ask llama-server to
// resolve a URL, a local file, or a second type of media.
fn backend_messages(messages: &[ChatMessage]) -> Result<Vec<Value>> {
    let mut result = Vec::with_capacity(messages.len());
    for message in messages {
        match &message.content {
            Some(Value::String(_)) => (),
            Some(Value::Array(parts)) if !parts.is_empty() => {
                for part in parts {
                    ensure!(
                        part["type"] == "text" && part["text"].is_string(),
                        "MiniCPM mode only accepts text content"
                    );
                }
            }
            None if message.role == "assistant" && message.tool_calls.is_some() => (),
            _ => anyhow::bail!("expected text content"),
        }
        // llama.cpp b13844 checks for the presence of optional fields like
        // reasoning_content and tool_call_id, then reads them as strings.
        let mut item = serde_json::to_value(message)?;
        if let Value::Object(fields) = &mut item {
            fields.retain(|_, v| !v.is_null());
        }
        result.push(item);
    }
    Ok(result)
}

async fn chat(
    State(s): State<Shared>,
    body: Result<Json<ChatCompletionRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match body {
        Ok(b) => b,
        Err(e) => return invalid(e.body_text()),
    };
    if req
        .model
        .as_ref()
        .is_some_and(|m| !s.model.eq_ignore_ascii_case(m))
    {
        return openai_error(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "model_not_found",
            format!("active model is {}", s.model),
        );
    }
    let valid = match validate_gen_request(&req, &s.defaults, false) {
        Ok(v) => v,
        Err((code, e)) => {
            return openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", code, e)
        }
    };
    let messages = match backend_messages(&req.messages) {
        Ok(v) => v,
        Err(e) => return invalid(e),
    };
    let template = req.chat_template_kwargs.unwrap_or_default();
    let effort = match normalize_thinking_controls(
        req.enable_thinking.or(template.enable_thinking),
        req.reasoning_effort
            .as_deref()
            .or(template.reasoning_effort.as_deref()),
        &s.default_thinking,
    ) {
        Ok(e) => e,
        Err(e) => return invalid(e),
    };
    let Ok(permit) = s.slot.clone().try_acquire_owned() else {
        return busy();
    };
    let metadata = match s.metadata().await {
        Ok(m) => m,
        Err(e) => return unavailable(e),
    };
    if req.force_reset {
        if let Err(e) = s.erase().await {
            return unavailable(e);
        }
    }
    let usage = req.stream_options.is_some_and(|opt| opt.include_usage);
    // Construct the backend request explicitly. llama.cpp-specific passthrough
    // options such as n_predict could otherwise override the validated limit.
    let mut data = json!({
        "model":metadata["backend_model"],
        "messages":messages,
        "max_tokens":valid.requested_max.unwrap_or(-1),
        "temperature":valid.effective_temperature,
        "top_p":valid.effective_top_p,
        "top_k":valid.effective_top_k,
        "seed":valid.effective_seed,
        "stop":valid.stop_strings,
        "stream":req.stream,
        "id_slot":0,
        "cache_prompt":true,
        "chat_template_kwargs":{
            "enable_thinking":effort.is_thinking_enabled(),
            "preserve_thinking":req.preserve_thinking.or(template.preserve_thinking).unwrap_or(true)
        }
    });
    if req.stream {
        data["stream_options"] = json!({"include_usage":usage});
    }
    if let Some(tools) = req.tools {
        data["tools"] = json!(tools);
    }
    if let Some(choice) = req.tool_choice {
        data["tool_choice"] = choice;
    }
    let response = match s
        .client
        .post(format!("{}/v1/chat/completions", s.backend))
        .json(&data)
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => return unavailable(e),
    };
    let status = response.status();
    if !status.is_success() || !req.stream {
        return match response.json::<Value>().await {
            Ok(mut value) => {
                if status.is_success() {
                    decorate(&mut value, &s.model, valid.effective_temperature);
                }
                (status, Json(value)).into_response()
            }
            Err(e) => unavailable(e),
        };
    }
    relay(
        response,
        permit,
        s.model.clone(),
        valid.effective_temperature,
        usage,
    )
}

// Keep llama.cpp's raw timings. Quma counts tokens AFTER the first prediction
// when calculating decode rate, and reports prefill separately.
fn decorate(value: &mut Value, model: &str, temperature: f32) {
    if value.get("choices").is_none() {
        return;
    }
    value["model"] = json!(model);
    let t = &value["timings"];
    let (Some(ms), Some(n)) = (t["predicted_ms"].as_f64(), t["predicted_n"].as_u64()) else {
        return;
    };
    let tps = if ms > 0.0 {
        n.saturating_sub(1) as f64 * 1000.0 / ms
    } else {
        0.0
    };
    value["quma_timings"] = json!({
        "prefill_ms":t["prompt_ms"],"decode_ms":ms,"tok_per_s":tps,
        "n_prefix_reused":t["cache_n"],"n_prompt_eval":t["prompt_n"],
        "n_spec_rounds":0,"mean_accept":null,"vram_free_bytes":null,
        "greedy_locked":false,"effective_temperature":temperature
    });
}

fn relay(
    response: reqwest::Response,
    permit: OwnedSemaphorePermit,
    model: String,
    temp: f32,
    usage: bool,
) -> Response {
    let reader = StreamReader::new(response.bytes_stream().map_err(io::Error::other));
    let state = (
        reader.lines(),
        permit,
        model,
        None::<Value>,
        VecDeque::<String>::new(),
        false,
    );
    let events = stream::unfold(state, move |mut state| async move {
        let (lines, _permit, model, held, ready, done) = &mut state;
        while ready.is_empty() {
            if *done {
                return None;
            }
            let line = match lines.next_line().await {
                Ok(Some(line)) => line,
                _ => {
                    ready.push_back(json!({"error":{"code":"backend_stream_ended","message":"Backend stream ended before [DONE]"}}).to_string());
                    *done = true;
                    continue;
                }
            };
            let Some(data) = line.strip_prefix("data:").map(str::trim) else {
                continue;
            };
            if data == "[DONE]" {
                if let Some(v) = held.take() {
                    ready.push_back(v.to_string());
                }
                ready.push_back(data.to_string());
                *done = true;
                continue;
            }
            let Ok(mut v) = serde_json::from_str::<Value>(data) else {
                ready.push_back(
                    json!({"error":{"code":"invalid_stream","message":"Invalid backend SSE JSON"}})
                        .to_string(),
                );
                *done = true;
                continue;
            };
            decorate(&mut v, model, temp);
            // llama.cpp puts timings on the optional usage chunk. Quma clients
            // expect them on the preceding finish chunk, so hold that chunk only.
            if let Some(mut end) = held.take() {
                if let Some(t) = v.get("quma_timings") {
                    end["quma_timings"] = t.clone();
                }
                ready.push_back(end.to_string());
            }
            if usage
                && v["choices"][0]["finish_reason"].is_string()
                && v.get("quma_timings").is_none()
            {
                *held = Some(v);
            } else {
                ready.push_back(v.to_string());
            }
        }
        Some((
            Ok::<_, Infallible>(Event::default().data(ready.pop_front().unwrap())),
            state,
        ))
    });
    Sse::new(events)
        .keep_alive(KeepAlive::default())
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn exclusive_backend_options() {
        let args = ["quma-server", "--minicpm-port", "8081"];
        assert!(Cli::try_parse_from(args).is_ok());
        assert!(Cli::try_parse_from(["quma-server", "--minicpm-port", "0"]).is_err());
        for option in ["--no-prewarm", "--no-ple", "--no-draft", "--allow-sampling"] {
            assert!(Cli::try_parse_from(args.into_iter().chain([option])).is_err());
        }
        for option in ["--engine", "--model", "--manifest", "--tokenizer"] {
            assert!(Cli::try_parse_from(args.into_iter().chain([option, "path"])).is_err());
        }
    }

    #[test]
    fn forward_text_without_null_optional_fields() {
        let messages = json!([
            {"role":"user", "content":"你好"},
            {"role":"assistant","content":[{"type":"text","text":"Hello"}]}
        ]);
        let parsed: Vec<ChatMessage> = serde_json::from_value(messages.clone()).unwrap();
        assert_eq!(json!(backend_messages(&parsed).unwrap()), messages);
        for content in [
            json!([{"type":"image_url"}]),
            json!([{"type":"input_audio"}]),
            json!([{"type":"text","text":123}]),
            json!(null),
        ] {
            let message = serde_json::from_value(json!({"role":"user","content":content})).unwrap();
            assert!(backend_messages(&[message]).is_err());
        }
    }

    #[test]
    fn preserve_usage_and_exclude_first_token_from_decode() {
        for (tokens, ms, rate) in [(0, 0, 0.0), (1, 10, 0.0), (11, 1250, 8.0)] {
            let mut chunk = json!({
                "choices":[], "usage":{"completion_tokens": tokens},
                "timings":{"predicted_n":tokens,"predicted_ms":ms,"prompt_ms":56,"prompt_n":5,"cache_n":12}
            });
            decorate(&mut chunk, "mini", 0.0);
            assert_eq!(chunk["model"], "mini");
            assert_eq!(chunk["usage"]["completion_tokens"], tokens);
            assert_eq!(chunk["timings"]["predicted_ms"], ms);
            assert_eq!(chunk["quma_timings"]["tok_per_s"], rate);
            assert_eq!(chunk["quma_timings"]["n_prefix_reused"], 12);
            assert_eq!(chunk["quma_timings"]["n_prompt_eval"], 5);
        }
    }
}
