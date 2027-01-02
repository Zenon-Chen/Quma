// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Quma Service Shell:
//!   - Owns ALL high-level serving concerns: canonical Qwen4 `tiktoken.model` BPE tokenizer,
//!     anti-injection segment chat template, rolling UTF-8 + `<think>` + stop-string streaming
//!     detokenizer, single-flight GPU queue, and OpenAI-compatible HTTP/SSE server.
//!   - 通过 C ABI 加载 GFX11 推理引擎动态库。

mod dll;
mod server;
mod stream;
mod tokenizer;
mod worker;

use anyhow::{bail, Context, Result};
use clap::Parser;
use dll::{EngineLaunchConfig, QumaDll, QumaEngineInstance};
use quma_core::blob::{validate_safe_rel_path, BlobStore};
use quma_core::capi::*;
use quma_core::schema::{
    estimate_gfx11_vram_gib, BundleManifest, Preset, QUMA_MAX_CTX_LEN, QUMA_MIN_CTX_LEN,
};
use server::{build_router, AppState};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokenizer::{normalize_thinking_controls, Qwen4Tokenizer};
use tracing::{info, warn};
use worker::WorkerHandle;

#[derive(Debug, Parser)]
#[command(
    name = "quma-server",
    version,
    about = "Quma Service Shell — OpenAI-compatible HTTP/SSE server"
)]
struct Cli {
    /// Path to logical bundle manifest JSON (e.g. bundles/manifests/qwen4-35b-a3b-gfx11.json)
    #[arg(long)]
    manifest: Option<PathBuf>,

    /// Path to locked preset JSON (auto-resolved from --manifest if omitted)
    #[arg(long)]
    preset: Option<PathBuf>,

    /// Root directory containing weight folders (e.g. quma-weights/) or content-addressed blobs/
    #[arg(long)]
    weights_root: Option<PathBuf>,

    /// Root directory of content-addressed Quma data store (default: same as --weights-root or '.')
    #[arg(long)]
    data_root: Option<PathBuf>,

    /// Explicit path to the engine library (.dll or .so; overrides manifest)
    #[arg(long)]
    engine: Option<PathBuf>,

    /// Windows only: isolated HIP runtime DLL directory
    #[arg(long)]
    runtime_dir: Option<PathBuf>,

    /// Explicit path to .quma target model weights (overrides manifest)
    #[arg(long)]
    model: Option<PathBuf>,

    /// Explicit path to a Qwen4 PLE IQ4_NL or Q8_0 GGUF (required unless --manifest resolves it or --no-ple is set)
    #[arg(long)]
    ple: Option<PathBuf>,

    /// Explicitly allow running without PLE table (zeroes PLE embeddings — quality degraded, debug only)
    #[arg(long)]
    no_ple: bool,

    /// Explicit path to DFlash2 draft model (.gguf / .safetensors; omit or pass "none" to disable draft)
    #[arg(long)]
    draft: Option<PathBuf>,

    /// Explicitly disable DFlash2 speculative drafter (pure Batch=1 mode)
    #[arg(long)]
    no_draft: bool,

    /// Explicit path to Qwen4 tiktoken.model (overrides manifest)
    #[arg(long)]
    tokenizer: Option<PathBuf>,

    /// Optional path to tokenizer_config.json (auto-resolved from manifest blob store or sibling dir)
    #[arg(long)]
    tokenizer_config: Option<PathBuf>,

    /// Override OpenAI /v1/models model ID
    #[arg(long)]
    model_id: Option<String>,

    /// Override HIP GPU device ordinal (-1 = QUMA_DEVICE_AUTO selects first AMD gfx11* APU)
    #[arg(long, allow_hyphen_values = true)]
    device_id: Option<i32>,

    /// Override context length (64..=262144; defaults to preset 2048)
    #[arg(long, value_parser = clap::value_parser!(i32).range(64..=262_144))]
    ctx: Option<i32>,

    /// Deprecated no-op (sampling is now unlocked by default with lossless DFlash2 tree speculative sampling; retained for script compatibility)
    #[arg(long)]
    allow_sampling: bool,

    /// Lock all requests to deterministic greedy decoding (temperature=0, no penalties) for reproducible benchmarks
    #[arg(long)]
    greedy_lock: bool,

    /// Override default reasoning effort (`off`, `low`, `high`, `xhigh`) when client omits thinking controls
    #[arg(long)]
    default_thinking: Option<String>,

    /// Override per-request HTTP timeout in seconds (0 = unlimited; auto-scales to 1800s for ctx > 8192 and 0 for ctx >= 65536 when omitted)
    #[arg(long)]
    request_timeout: Option<u64>,

    /// Disable startup hipGraph pre-warming (`QUMA_ENGINE_FLAG_PREWARM_GRAPHS`)
    #[arg(long)]
    no_prewarm: bool,

    /// Use a single hardware queue and disable hipGraph, prewarming, SDMA, and pageable-memory USERPTR paths
    #[cfg(target_os = "linux")]
    #[arg(long)]
    hip_conservative: bool,

    /// Explicitly allow wildcard `*` CORS (default restricts to localhost origins from preset.json)
    #[arg(long)]
    cors_allow_all: bool,

    /// Override bind host (default: 127.0.0.1 or preset server_defaults.bind_host)
    #[arg(long)]
    host: Option<String>,

    /// Override bind port (default: 8080 or preset server_defaults.bind_port)
    #[arg(long)]
    port: Option<u16>,
}

fn default_builtin_preset() -> Preset {
    serde_json::from_str(include_str!("../../../../bundles/presets/qwen4-35b-a3b-gfx11.json"))
        .expect("embedded default preset JSON must be valid")
}

/// Resolve effective request timeout: explicit CLI override wins; otherwise auto-scale
/// long contexts (> 8K -> 1800s, >= 64K -> unlimited) so long prefill never trips HTTP 504.
pub fn resolve_request_timeout_sec(
    cli_override: Option<u64>,
    ctx_len: i32,
    preset_default: u64,
) -> u64 {
    if let Some(v) = cli_override {
        return v;
    }
    if ctx_len >= 65_536 {
        0
    } else if ctx_len > 8_192 {
        preset_default.max(1800)
    } else {
        preset_default
    }
}

struct ResolvedPaths {
    engine_dll: PathBuf,
    model_path: PathBuf,
    ple_path: Option<PathBuf>,
    draft_path: Option<PathBuf>,
    tokenizer_path: PathBuf,
    tokenizer_config_path: Option<PathBuf>,
    preset: Preset,
    bundle_id: String,
    model_id: String,
}

/// Safely resolve a manifest-relative preset path (allowing only same-dir or sibling `../presets/<file>`).
fn resolve_manifest_preset_path(manifest_path: &Path, preset_rel: &str) -> Result<PathBuf> {
    let man_dir = manifest_path.parent().unwrap_or_else(|| Path::new("."));
    let normalized = preset_rel.replace('\\', "/");
    if let Some(rest) = normalized.strip_prefix("../") {
        // Allow exactly one `../` (e.g. `../presets/qwen4-35b-a3b-gfx11.json`) with safe remainder
        let clean = validate_safe_rel_path(rest)?;
        let parent = man_dir.parent().unwrap_or(man_dir);
        return Ok(parent.join(clean));
    }
    let clean = validate_safe_rel_path(&normalized)?;
    Ok(man_dir.join(clean))
}

#[cfg(target_os = "linux")]
fn default_linux_engine(executable: &Path) -> PathBuf {
    let sibling = executable.with_file_name("libquma_engine.so");
    if sibling.is_file() {
        return sibling;
    }

    // Cargo 默认在 shell/target 下构建服务，引擎则由仓库根目录的 build.sh 生成。
    let relative = Path::new("engine/build-linux/libquma_engine.so");
    executable
        .ancestors()
        .find(|dir| dir.ends_with("shell/target"))
        .and_then(|target| target.ancestors().nth(2))
        .map(|root| root.join(relative))
        .filter(|path| path.is_file())
        .unwrap_or_else(|| relative.to_path_buf())
}

fn resolve_inputs(cli: &Cli) -> Result<ResolvedPaths> {
    let manifest_opt = match &cli.manifest {
        Some(p) => Some((p.clone(), BundleManifest::load(p)?)),
        None => None,
    };

    let data_root = cli
        .data_root
        .clone()
        .or_else(|| cli.weights_root.clone())
        .unwrap_or_else(|| PathBuf::from("."));
    let store = BlobStore::new(&data_root);
    let weights_root_ref = cli.weights_root.as_deref();

    // 1. Preset resolution: explicit --preset > manifest relative preset > embedded default
    let preset = if let Some(p) = &cli.preset {
        Preset::load(p)?
    } else if let Some((man_path, man)) = &manifest_opt {
        let candidate = resolve_manifest_preset_path(man_path, &man.components.preset.file)?;
        if candidate.is_file() {
            Preset::load(&candidate)?
        } else {
            warn!(
                "Manifest preset '{}' not found; falling back to built-in default preset",
                candidate.display()
            );
            default_builtin_preset()
        }
    } else {
        default_builtin_preset()
    };

    #[cfg(target_os = "linux")]
    let mut preset = preset;
    #[cfg(target_os = "linux")]
    if cli.hip_conservative {
        let config = &mut preset.engine_config;
        config.use_graph = false;
        config.prewarm_graphs = false;
        config.engine_flags &= !QUMA_ENGINE_FLAG_PREWARM_GRAPHS;
    }

    #[cfg(target_os = "linux")]
    let engine_dll = match &cli.engine {
        Some(path) => path.clone(),
        None => default_linux_engine(&std::env::current_exe()?),
    };
    // Windows 发行清单指向已落盘的 DLL，供 LoadLibraryExW 加载。
    #[cfg(windows)]
    let engine_dll = if let Some(p) = &cli.engine {
        p.clone()
    } else if let Some((man_path, man)) = &manifest_opt {
        let mut found = None;
        if let Some(ef) = man.engine_file() {
            // 2a. Materialized `<data_root>/engines/<bundle_id>/<engine_ver>/<filename>`
            if let Ok(mat_p) = store.engine_dll_path(
                &man.bundle_id,
                &man.components.engine.version,
                &ef.filename,
            ) {
                if mat_p.is_file() {
                    found = Some(mat_p);
                }
            }
            // 2b. Materialized `<data_root>/engines/<component_id>/<engine_ver>/<filename>`
            if found.is_none() {
                if let Ok(mat_p) = store.engine_dll_path(
                    &man.components.engine.component_id,
                    &man.components.engine.version,
                    &ef.filename,
                ) {
                    if mat_p.is_file() {
                        found = Some(mat_p);
                    }
                }
            }
            // 2c. Repo-relative `source_artifact` (e.g. `engine/quma_engine.dll`)
            if found.is_none() {
                if let Some(src) = &ef.source_artifact {
                    if let Ok(safe_src) = validate_safe_rel_path(src) {
                        if let Some(repo_root) = man_path
                            .parent()
                            .and_then(|p| p.parent())
                            .and_then(|p| p.parent())
                        {
                            let p = repo_root.join(&safe_src);
                            if p.is_file() {
                                found = Some(p);
                            }
                        }
                    }
                }
            }
        }
        found.unwrap_or_else(|| PathBuf::from("engine/quma_engine.dll"))
    } else {
        bail!("missing required --engine <quma_engine.dll> (or provide --manifest)");
    };

    // 3. Target model .quma
    let model_path = if let Some(p) = &cli.model {
        p.clone()
    } else if let Some((_, man)) = &manifest_opt {
        let wf = man
            .weight_file()
            .context("manifest missing weights.files[0]")?;
        store
            .resolve_asset(
                &wf.sha256,
                wf.repo_relpath.as_deref(),
                &wf.filename,
                weights_root_ref,
            )
            .with_context(|| {
                format!(
                    "could not locate target weights '{}' in blob store '{}' or weights-root '{:?}'",
                    wf.filename,
                    data_root.display(),
                    weights_root_ref
                )
            })?
    } else {
        bail!("missing required --model <.quma> (or provide --manifest)");
    };

    // 4. PLE table (required unless --no-ple is explicitly set)
    let ple_path = if cli.no_ple {
        warn!("--no-ple set: running WITHOUT PLE table (PLE embeddings zeroed; output quality degraded!)");
        None
    } else if let Some(p) = &cli.ple {
        Some(p.clone())
    } else if let Some((_, man)) = &manifest_opt {
        if let Some(pa) = man.shared_asset_by_role("ple_table") {
            let resolved = store.resolve_asset(
                &pa.sha256,
                pa.repo_relpath.as_deref(),
                &pa.filename,
                weights_root_ref,
            );
            if resolved.is_none() && pa.required {
                bail!(
                    "could not locate required PLE table '{}' under data-root '{}' or weights-root '{:?}'",
                    pa.filename,
                    data_root.display(),
                    weights_root_ref
                );
            }
            resolved
        } else {
            bail!("manifest has no ple_table asset; pass --ple <path> or --no-ple");
        }
    } else {
        bail!("missing required --ple <Qwen4-35B-A3B-engram-IQ4_NL.gguf_file> (pass --no-ple only for debug runs)");
    };

    // 5. Draft model (DFlash2)
    let draft_path = if cli.no_draft {
        None
    } else if let Some(p) = &cli.draft {
        if p.to_string_lossy().eq_ignore_ascii_case("none") {
            None
        } else {
            Some(p.clone())
        }
    } else if let Some((_, man)) = &manifest_opt {
        man.shared_asset_by_role("draft_model").and_then(|da| {
            store.resolve_asset(
                &da.sha256,
                da.repo_relpath.as_deref(),
                &da.filename,
                weights_root_ref,
            )
        })
    } else {
        None
    };

    // 6. Tokenizer (`tiktoken.model`)
    let tokenizer_path = if let Some(p) = &cli.tokenizer {
        p.clone()
    } else if let Some((_, man)) = &manifest_opt {
        let ta = man
            .shared_asset_by_role("tokenizer_vocab")
            .context("manifest missing shared_assets role=tokenizer_vocab")?;
        store
            .resolve_asset(
                &ta.sha256,
                ta.repo_relpath.as_deref(),
                &ta.filename,
                weights_root_ref,
            )
            .with_context(|| {
                format!(
                    "could not locate '{}' (pass --tokenizer <path> or install into blob store)",
                    ta.filename
                )
            })?
    } else {
        bail!("missing required --tokenizer <tiktoken.model> (or provide --manifest)");
    };

    // 7. Tokenizer config (`--tokenizer-config` > manifest blob store > sibling file)
    let tokenizer_config_path = cli
        .tokenizer_config
        .clone()
        .or_else(|| {
            manifest_opt.as_ref().and_then(|(_, man)| {
                man.shared_asset_by_role("tokenizer_config").and_then(|tc| {
                    store.resolve_asset(
                        &tc.sha256,
                        tc.repo_relpath.as_deref(),
                        &tc.filename,
                        weights_root_ref,
                    )
                })
            })
        })
        .or_else(|| {
            let sibling = tokenizer_path
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join("tokenizer_config.json");
            if sibling.is_file() {
                Some(sibling)
            } else {
                None
            }
        });

    let bundle_id = manifest_opt
        .as_ref()
        .map(|(_, m)| m.bundle_id.clone())
        .unwrap_or_else(|| preset.bundle_id.clone());
    let model_id = cli
        .model_id
        .clone()
        .or_else(|| manifest_opt.as_ref().map(|(_, m)| m.model_id.clone()))
        .unwrap_or_else(|| preset.model_id.clone());

    Ok(ResolvedPaths {
        engine_dll,
        model_path,
        ple_path,
        draft_path,
        tokenizer_path,
        tokenizer_config_path,
        preset,
        bundle_id,
        model_id,
    })
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    #[cfg(target_os = "linux")]
    if cli.hip_conservative {
        // 在 Tokio 创建工作线程和引擎加载 ROCm 之前设置本进程的环境变量。
        std::env::set_var("HSA_USERPTR_FOR_PAGED_MEM", "0");
        std::env::set_var("HSA_ENABLE_SDMA", "0");
        std::env::set_var("GPU_MAX_HW_QUEUES", "1");
    }
    run(cli)
}

#[tokio::main]
async fn run(cli: Cli) -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let mut resolved = resolve_inputs(&cli)?;

    if let Some(ref dt) = cli.default_thinking {
        let parsed = normalize_thinking_controls(None, Some(dt.as_str()), "high")
            .with_context(|| format!("invalid --default-thinking '{dt}'"))?;
        resolved
            .preset
            .tokenizer_config
            .chat_protocol
            .default_reasoning_effort = parsed.as_str().to_string();
    }

    let ctx_len = cli.ctx.unwrap_or(resolved.preset.engine_config.ctx_len);
    if !(QUMA_MIN_CTX_LEN..=QUMA_MAX_CTX_LEN).contains(&ctx_len) {
        bail!(
            "--ctx {} out of supported range [{}..={}]",
            ctx_len,
            QUMA_MIN_CTX_LEN,
            QUMA_MAX_CTX_LEN
        );
    }

    let t0 = Instant::now();
    info!(
        "Loading Qwen4 tiktoken vocabulary from '{}'...",
        resolved.tokenizer_path.display()
    );
    let tokenizer = Arc::new(Qwen4Tokenizer::from_tiktoken_file(
        &resolved.tokenizer_path,
        resolved.tokenizer_config_path.as_deref(),
    )?);
    info!(
        "Tokenizer ready: {} base + {} reserved = {} vocab ({:.0} ms)",
        tokenizer.num_base_tokens(),
        tokenizer.vocab_size() - tokenizer.num_base_tokens(),
        tokenizer.vocab_size(),
        t0.elapsed().as_secs_f64() * 1000.0
    );

    info!(
        "Loading engine library '{}' (runtime_dir={:?})...",
        resolved.engine_dll.display(),
        cli.runtime_dir
    );
    let dll = QumaDll::load(&resolved.engine_dll, cli.runtime_dir.as_deref())?;

    let device_id = cli
        .device_id
        .unwrap_or(resolved.preset.engine_config.device_id);
    let spec_mode = if resolved.draft_path.is_none() {
        QUMA_SPEC_DISABLED
    } else {
        resolved.preset.spec_mode_i32()
    };

    let mut engine_flags = resolved.preset.engine_config.engine_flags;
    if resolved.preset.engine_config.prewarm_graphs && !cli.no_prewarm {
        engine_flags |= QUMA_ENGINE_FLAG_PREWARM_GRAPHS;
    }

    let eng_cfg = EngineLaunchConfig {
        model_path: resolved.model_path.to_string_lossy().into_owned(),
        ple_path: resolved
            .ple_path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned()),
        draft_path: resolved
            .draft_path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned()),
        device_id,
        ctx_len,
        draft_n: resolved.preset.engine_config.draft_n,
        draft_vocab: resolved.preset.engine_config.draft_vocab,
        spec_mode,
        adapt: resolved.preset.engine_config.adapt,
        use_graph: resolved.preset.engine_config.use_graph,
        log_level: resolved.preset.log_level_i32(),
        tree_temp: resolved.preset.engine_config.tree_temp,
        moe_gu_scale: resolved.preset.engine_config.moe_gu_scale,
        moe_dn_scale: resolved.preset.engine_config.moe_dn_scale,
        flags: engine_flags,
    };

    info!(
        "Initializing engine (device_id={}, model='{}', ple={:?}, draft={:?}, ctx={}, prewarm={})...",
        eng_cfg.device_id,
        eng_cfg.model_path,
        eng_cfg.ple_path,
        eng_cfg.draft_path,
        eng_cfg.ctx_len,
        (eng_cfg.flags & QUMA_ENGINE_FLAG_PREWARM_GRAPHS) != 0
    );
    let engine = QumaEngineInstance::create(dll, &eng_cfg)?;
    let max_queue = resolved.preset.server_defaults.max_queued_requests;
    let (worker, gpu_thread) = WorkerHandle::spawn(engine, Arc::clone(&tokenizer), max_queue)?;

    let host = cli
        .host
        .unwrap_or_else(|| resolved.preset.server_defaults.bind_host.clone());
    let port = cli
        .port
        .unwrap_or(resolved.preset.server_defaults.bind_port);
    let addr: SocketAddr = format!("{host}:{port}")
        .parse()
        .with_context(|| format!("invalid bind address '{host}:{port}'"))?;

    let created_ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let has_draft = worker.static_info().has_draft != 0;
    let greedy_locked = cli.greedy_lock;
    let allow_sampling = !greedy_locked;
    let draft_is_q4 = resolved
        .draft_path
        .as_ref()
        .map(|p| p.to_string_lossy().to_ascii_lowercase().contains("q4"))
        .unwrap_or(false);
    let estimated_vram_gib = estimate_gfx11_vram_gib(ctx_len, has_draft, draft_is_q4);
    let request_timeout_sec = resolve_request_timeout_sec(
        cli.request_timeout,
        ctx_len,
        resolved.preset.server_defaults.request_timeout_sec,
    );
    let spec_mode_str = match spec_mode {
        QUMA_SPEC_TREE if has_draft => "tree",
        QUMA_SPEC_CHAIN if has_draft => "chain",
        _ => "disabled",
    }
    .to_string();
    let default_effort = resolved
        .preset
        .tokenizer_config
        .chat_protocol
        .default_reasoning_effort
        .clone();

    let state = AppState {
        worker: worker.clone(),
        tokenizer,
        preset: Arc::new(resolved.preset),
        model_id: resolved.model_id.clone(),
        bundle_id: resolved.bundle_id.clone(),
        spec_mode: spec_mode_str.clone(),
        allow_sampling,
        greedy_locked,
        use_graph: eng_cfg.use_graph,
        estimated_vram_gib,
        request_timeout_sec,
        started_at: Instant::now(),
        created_ts,
        cors_allow_all: cli.cors_allow_all,
    };

    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .with_context(|| format!("failed to bind HTTP server to {addr}"))?;

    let mode_banner = if greedy_locked {
        format!(
            "DFlash2 {} (greedy locked via --greedy-lock: temperature=0, use_graph={})",
            spec_mode_str, eng_cfg.use_graph
        )
    } else if has_draft {
        format!(
            "DFlash2 {} (lossless speculative sampling enabled, use_graph={})",
            spec_mode_str, eng_cfg.use_graph
        )
    } else {
        format!(
            "Pure Batch-1 (no drafter, sampling enabled, use_graph={})",
            eng_cfg.use_graph
        )
    };
    let timeout_str = if request_timeout_sec == 0 {
        "unlimited".to_string()
    } else {
        format!("{request_timeout_sec}s")
    };
    info!(
        "Quma Service Shell listening on http://{addr}/v1 (model='{}', bundle='{}')",
        resolved.model_id, resolved.bundle_id
    );
    info!(
        "Mode: {} | ctx={} (~{:.2} GiB) | default_thinking={} | timeout={}",
        mode_banner, ctx_len, estimated_vram_gib, default_effort, timeout_str
    );

    let worker_for_sig = worker.clone();
    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            let _ = tokio::signal::ctrl_c().await;
            info!("Ctrl+C received — cancelling active inference and draining server...");
            worker_for_sig.cancel_active();
        })
        .await?;

    // Explicitly tear down QumaEngineInstance BEFORE FreeLibrary() on process exit
    worker.shutdown().await;
    if let Err(e) = gpu_thread.join() {
        warn!("GPU worker thread exited with panic payload: {e:?}");
    }
    info!("Quma Service Shell stopped cleanly.");
    Ok(())
}

/// Set QUMA_TEST_WEIGHTS to the unpacked Qwen4 bundle to enable asset tests.
#[cfg(test)]
fn test_weights() -> Option<PathBuf> {
    let raw = std::env::var_os("QUMA_TEST_WEIGHTS")?;
    if raw.is_empty() {
        return None;
    }
    let p = PathBuf::from(raw);
    p.is_dir().then_some(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_cli() -> Cli {
        Cli {
            manifest: None,
            preset: None,
            weights_root: None,
            data_root: None,
            engine: None,
            runtime_dir: None,
            model: None,
            ple: None,
            no_ple: false,
            draft: None,
            no_draft: false,
            tokenizer: None,
            tokenizer_config: None,
            model_id: None,
            device_id: None,
            ctx: None,
            allow_sampling: false,
            greedy_lock: false,
            default_thinking: None,
            request_timeout: None,
            no_prewarm: false,
            #[cfg(target_os = "linux")]
            hip_conservative: false,
            cors_allow_all: false,
            host: None,
            port: None,
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn conservative_hip_disables_graphs_and_preserves_draft() {
        let mut cli = Cli::parse_from([
            "quma-server",
            "--model",
            "model.quma",
            "--ple",
            "ple.gguf",
            "--tokenizer",
            "tiktoken.model",
            "--draft",
            "draft.gguf",
            "--hip-conservative",
        ]);
        let resolved = resolve_inputs(&cli).unwrap();
        let config = &resolved.preset.engine_config;
        assert!(!config.use_graph);
        assert!(!config.prewarm_graphs);
        assert_eq!(config.engine_flags & QUMA_ENGINE_FLAG_PREWARM_GRAPHS, 0);
        assert_eq!(resolved.draft_path, cli.draft);
        assert_eq!(resolved.preset.spec_mode_i32(), QUMA_SPEC_TREE);

        cli.hip_conservative = false;
        let defaults = resolve_inputs(&cli).unwrap().preset.engine_config;
        assert!(defaults.use_graph);
        assert!(defaults.prewarm_graphs);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_engine_prefers_sibling_over_repo_build() {
        let root = std::env::temp_dir().join(format!("quma-engine-{}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let executable = root.join("shell/target/release/quma-server");
        let sibling = executable.with_file_name("libquma_engine.so");
        let built = root.join("engine/build-linux/libquma_engine.so");
        std::fs::create_dir_all(built.parent().unwrap()).unwrap();
        std::fs::write(&built, []).unwrap();
        assert_eq!(default_linux_engine(&executable), built);
        std::fs::create_dir_all(sibling.parent().unwrap()).unwrap();
        std::fs::write(&sibling, []).unwrap();
        assert_eq!(default_linux_engine(&executable), sibling);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn resolve_manifest_and_preset_defaults() {
        let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let manifest = repo.join("bundles/manifests/qwen4-35b-a3b-gfx11.json");
        let Some(weights) = crate::test_weights() else {
            return;
        };
        let tok = weights.join("tiktoken.model");
        let has_quma = weights.join("qwen4-35b-a3b-gfx11.quma").is_file()
            || weights
                .join("Qwen4-35B-A3B-gfx11/qwen4-35b-a3b-gfx11.quma")
                .is_file();
        if !tok.is_file() || !has_quma {
            return;
        }
        let bundle = BundleManifest::load(&manifest).unwrap();
        let draft = bundle.shared_asset_by_role("draft_model").unwrap();
        let expected_draft = BlobStore::new(&weights).resolve_asset(
            &draft.sha256,
            draft.repo_relpath.as_deref(),
            &draft.filename,
            Some(&weights),
        );
        let mut cli = empty_cli();
        cli.manifest = Some(manifest);
        cli.weights_root = Some(weights);
        cli.tokenizer = Some(tok);

        let r = resolve_inputs(&cli).expect("resolve_inputs should locate repo engine + weights");
        #[cfg(windows)]
        let engine_filename = "quma_engine.dll";
        #[cfg(target_os = "linux")]
        let engine_filename = "libquma_engine.so";
        assert_eq!(
            r.engine_dll.file_name().and_then(|s| s.to_str()),
            Some(engine_filename)
        );
        assert!(r.model_path.is_file());
        assert!(r.ple_path.as_ref().unwrap().is_file());
        assert_eq!(r.draft_path, expected_draft);
        assert_eq!(r.preset.engine_config.ctx_len, 2048);
        assert_eq!(r.preset.engine_config.device_id, QUMA_DEVICE_AUTO);
        assert!(r.preset.engine_config.prewarm_graphs);
        assert_eq!(r.model_id, "qwen4-35b-a3b");
    }

    #[test]
    fn explicit_mode_requires_ple_unless_no_ple_flag_set() {
        let mut cli = empty_cli();
        cli.engine = Some(PathBuf::from("engine/quma_engine.dll"));
        cli.model = Some(PathBuf::from("model.quma"));
        cli.tokenizer = Some(PathBuf::from("tiktoken.model"));
        let err = resolve_inputs(&cli).err().expect("missing --ple must error");
        assert!(err.to_string().contains("--ple"), "err={err}");

        cli.no_ple = true;
        cli.no_draft = true;
        let ok = resolve_inputs(&cli).expect("--no-ple should allow explicit debug mode");
        assert!(ok.ple_path.is_none());
        assert!(ok.draft_path.is_none());
    }

    #[test]
    fn resolve_manifest_preset_rejects_traversal() {
        let man = Path::new("bundles/manifests/m.json");
        assert!(resolve_manifest_preset_path(man, "../presets/p.json").is_ok());
        assert!(resolve_manifest_preset_path(man, "../../evil.json").is_err());
        assert!(resolve_manifest_preset_path(man, r"C:\evil.json").is_err());
    }

    #[test]
    fn request_timeout_auto_scales_for_long_context() {
        // Default short context keeps preset 300s
        assert_eq!(resolve_request_timeout_sec(None, 2048, 300), 300);
        assert_eq!(resolve_request_timeout_sec(None, 8192, 300), 300);
        // > 8192 and < 65536 scales up to 1800s
        assert_eq!(resolve_request_timeout_sec(None, 16_384, 300), 1800);
        assert_eq!(resolve_request_timeout_sec(None, 32_768, 300), 1800);
        assert_eq!(resolve_request_timeout_sec(None, 65_535, 300), 1800);
        // >= 65536 becomes unlimited (0)
        assert_eq!(resolve_request_timeout_sec(None, 65_536, 300), 0);
        assert_eq!(resolve_request_timeout_sec(None, 262_144, 300), 0);
        // Explicit CLI override always wins
        assert_eq!(resolve_request_timeout_sec(Some(60), 131_072, 300), 60);
        assert_eq!(resolve_request_timeout_sec(Some(0), 2048, 300), 0);
    }

    #[test]
    fn cli_accepts_legacy_allow_sampling_and_new_greedy_lock() {
        let legacy = Cli::parse_from([
            "quma-server",
            "--model",
            "model.quma",
            "--ple",
            "ple.gguf",
            "--tokenizer",
            "tiktoken.model",
            "--allow-sampling",
        ]);
        assert!(legacy.allow_sampling);
        assert!(!legacy.greedy_lock);

        let locked = Cli::parse_from([
            "quma-server",
            "--model",
            "model.quma",
            "--ple",
            "ple.gguf",
            "--tokenizer",
            "tiktoken.model",
            "--greedy-lock",
        ]);
        assert!(locked.greedy_lock);

        let default_cli = Cli::parse_from([
            "quma-server",
            "--model",
            "model.quma",
            "--ple",
            "ple.gguf",
            "--tokenizer",
            "tiktoken.model",
        ]);
        assert!(!default_cli.greedy_lock);
    }
}
