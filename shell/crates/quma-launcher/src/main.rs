// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2026 ZenonChen
//
// Quma Out-of-the-Box Launcher (`quma.exe`)
// Subcommands:
//   - `quma probe [--json]`   : Win32 DXGI / UMA / RAM / OS / NVMe / System32 HIP 7 preflight
//   - `quma doctor`           : Match hardware against `catalog.json` & verify required assets
//   - `quma install`          : Mirror latency race + chunked resumable SHA-256 blob installer
//   - `quma serve`            : Preflight + Job-Object supervised `quma-server.exe` + `/health` wait

mod download;
mod job;
mod probe;

use anyhow::{anyhow, bail, Context, Result};
use clap::{Parser, Subcommand};
use download::{
    atomic_write_bytes, build_install_plan, execute_download_item, extract_zip_safely,
    materialize_engine_dll, race_mirrors, safe_join_under, specs_from_manifest,
    validate_safe_basename, MirrorPreference, PlanAction, DISK_STAGING_MARGIN_BYTES, VCREDIST_URL,
};
use job::JobObject;
use quma_core::blob::is_valid_sha256_hex;
use quma_core::{
    estimate_gfx11_vram_gib, recommend_safe_max_ctx, sha256_file, BlobStore, BundleManifest,
    Catalog, MirrorSpec, Preset, ProbeReport, QUMA_WDDM_HIP_OVERHEAD_GIB,
};
use serde::{Deserialize, Serialize};
use std::fs;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[derive(Parser, Debug)]
#[command(
    name = "quma",
    version,
    about = "Quma Launcher — Hardware/GPU memory preflight, bundle installer, and supervised service runner"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Detect GPU PCI ID, 64-bit BIOS UMA, SMBIOS RAM, OS build, NVMe seek penalty, and System32 HIP 7 runtime.
    Probe {
        /// Output machine-readable JSON (`quma_core::ProbeReport`).
        #[arg(long)]
        json: bool,
        /// Optional path/volume to inspect for free disk space and NVMe/HDD seek penalty.
        #[arg(long)]
        dir: Option<PathBuf>,
    },

    /// Match detected hardware against `catalog.json` and check required bundle assets.
    Doctor {
        /// Path to `bundles/catalog.json`.
        #[arg(long)]
        catalog: PathBuf,
        /// Optional local weights directory (`Qwen4-35B-A3B-gfx11/`, `Qwen4-35B-A3B-engram-IQ4_NL/`, etc.).
        #[arg(long)]
        weights_root: Option<PathBuf>,
        /// Optional content-addressed blob store root (default: `<LOCALAPPDATA>\Quma`).
        #[arg(long)]
        data_root: Option<PathBuf>,
        /// Optional explicit bundle_id override.
        #[arg(long)]
        bundle: Option<String>,
        /// Optional explicit path to `quma_engine.dll` to verify alongside weights.
        #[arg(long)]
        engine: Option<PathBuf>,
        /// Optional explicit path to `tiktoken.model` to verify alongside weights.
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        /// Run full SHA-256 verification on existing files (slow on 21.7 GiB weights).
        #[arg(long)]
        verify_sha256: bool,
        /// Output JSON summary.
        #[arg(long)]
        json: bool,
    },

    /// Probe ModelScope vs Hugging Face mirrors and install a logical bundle into the SHA-256 blob store.
    Install {
        /// Path to `bundles/catalog.json`.
        #[arg(long)]
        catalog: PathBuf,
        /// Optional bundle_id override (defaults to highest-priority recommended bundle for this hardware).
        #[arg(long)]
        bundle: Option<String>,
        /// Mirror selection policy (`auto`, `modelscope`, or `hf`).
        #[arg(long, value_enum, default_value_t = MirrorPreference::Auto)]
        mirror: MirrorPreference,
        /// Target data root for content-addressed `blobs/sha256/...` store.
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Optional existing local weights directory to detect already-present weights.
        #[arg(long)]
        weights_root: Option<PathBuf>,
        /// Print the exact install/deduplication plan without touching the network or writing files.
        #[arg(long)]
        dry_run: bool,
        /// Output install plan as JSON.
        #[arg(long)]
        json: bool,
    },

    /// Run preflight, launch `quma-server.exe` inside a Win32 Job Object, wait for `/health`, and forward shutdown signals.
    Serve {
        /// Data root created by `quma install` (enables zero-flag `quma serve --dir <path>`).
        #[arg(long, alias = "data-root")]
        dir: Option<PathBuf>,
        /// Path to `bundles/catalog.json` (optional when installed via `quma install`).
        #[arg(long)]
        catalog: Option<PathBuf>,
        /// Path to bundle manifest JSON (optional when installed via `quma install`).
        #[arg(long)]
        manifest: Option<PathBuf>,
        /// Path to compiled `quma_engine.dll` (optional when materialized by `quma install`).
        #[arg(long)]
        engine: Option<PathBuf>,
        /// Directory containing model weights (or blob store root; optional after `quma install`).
        #[arg(long)]
        weights_root: Option<PathBuf>,
        /// Path to canonical Qwen4 `tiktoken.model` (optional after `quma install`).
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        /// Optional explicit path to `tokenizer_config.json` (auto-resolved from blob store or sibling).
        #[arg(long)]
        tokenizer_config: Option<PathBuf>,
        /// Optional locked preset JSON override (defaults to `manifest.components.preset.file`).
        #[arg(long)]
        preset: Option<PathBuf>,
        /// Optional isolated HIP runtime DLL folder (auto-resolved from `<data_root>\runtimes\...` when needed).
        #[arg(long)]
        runtime_dir: Option<PathBuf>,
        /// Optional explicit path to `quma-server.exe` (defaults to sibling of `quma.exe`).
        #[arg(long)]
        server_bin: Option<PathBuf>,
        /// HIP GPU device ordinal (`-1` = `QUMA_DEVICE_AUTO`, auto-selecting the first AMD gfx11 APU).
        #[arg(long, default_value_t = -1, allow_hyphen_values = true)]
        device_id: i32,
        /// Override context length (`64..=262144`, defaults to preset `2048`).
        #[arg(long, value_parser = clap::value_parser!(i32).range(64..=262_144))]
        ctx: Option<i32>,
        /// Deprecated no-op (sampling is now unlocked by default with lossless DFlash2 tree speculative sampling; retained for compatibility).
        #[arg(long)]
        allow_sampling: bool,
        /// Lock all requests to deterministic greedy decoding (`temperature=0`, no penalties) for reproducible benchmarks.
        #[arg(long)]
        greedy_lock: bool,
        /// Override default reasoning effort (`off`, `low`, `high`, `xhigh`) when client omits thinking controls.
        #[arg(long)]
        default_thinking: Option<String>,
        /// Override per-request HTTP timeout in seconds (`0` = unlimited; auto-scales for `ctx > 8192`).
        #[arg(long)]
        request_timeout: Option<u64>,
        /// Explicitly allow wildcard `*` CORS origins (default restricts to localhost).
        #[arg(long)]
        cors_allow_all: bool,
        /// Disable DFlash2 speculative drafter (pure batch-1 decode).
        #[arg(long)]
        no_draft: bool,
        /// Disable startup hipGraph prewarming in `quma-server.exe`.
        #[arg(long)]
        no_prewarm: bool,
        /// Bind host passed to `quma-server.exe`.
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Bind port passed to `quma-server.exe`.
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// Max seconds to wait for `GET /health` HTTP 200 during weight loading.
        #[arg(long, default_value_t = 180)]
        health_timeout_sec: u64,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct LauncherConfig {
    schema_version: String,
    active_bundle_id: String,
    data_root: PathBuf,
    catalog_path: Option<PathBuf>,
    manifest_path: PathBuf,
    preset_path: Option<PathBuf>,
    engine_dll_path: PathBuf,
    runtime_dir: Option<PathBuf>,
    weights_root: Option<PathBuf>,
    tokenizer_path: Option<PathBuf>,
    tokenizer_config_path: Option<PathBuf>,
}

#[derive(Debug, Serialize)]
struct DoctorAssetStatus {
    role: String,
    filename: String,
    expected_bytes: u64,
    found: bool,
    size_ok: bool,
    sha256_ok: Option<bool>,
    resolved_path: Option<String>,
}

#[derive(Debug, Serialize)]
struct DoctorReport {
    status: String,
    matched_profile: Option<String>,
    matched_bundle: Option<String>,
    diagnostic_code: Option<String>,
    probe: ProbeReport,
    assets: Vec<DoctorAssetStatus>,
}

fn default_data_root() -> PathBuf {
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        PathBuf::from(local).join("Quma")
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join("quma_data")
    }
}

fn load_launcher_config(data_root: &Path) -> Option<LauncherConfig> {
    let path = data_root.join("config.json");
    let text = fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

/// Maps bind-all wildcard addresses (`0.0.0.0`, `::`) to loopback for local Windows HTTP health checks.
pub fn health_probe_host(bind_host: &str) -> String {
    let trimmed = bind_host.trim();
    if trimmed == "0.0.0.0" || trimmed.is_empty() {
        "127.0.0.1".into()
    } else if trimmed == "::" || trimmed == "[::]" {
        "[::1]".into()
    } else if trimmed.contains(':') && !trimmed.starts_with('[') {
        format!("[{}]", trimmed)
    } else {
        trimmed.to_string()
    }
}

/// Verifies `host:port` is free BEFORE spawning `quma-server.exe` so we never trigger a second
/// concurrent 10 GiB GPU arena load on an 8 GiB UMA APU or connect `/health` to an existing server.
pub fn precheck_port_available(host: &str, port: u16) -> Result<()> {
    let bind_addr = if host.contains(':') && !host.starts_with('[') {
        format!("[{}]:{}", host, port)
    } else {
        format!("{}:{}", host, port)
    };
    match TcpListener::bind(&bind_addr) {
        Ok(listener) => {
            drop(listener);
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::AddrInUse => {
            bail!(
                "port {} is already in use on '{}' — stop the existing Quma/HTTP service or choose another --port before launching (prevents concurrent 8 GiB UMA GPU OOM)",
                port,
                host
            );
        }
        Err(e) => {
            bail!("cannot bind precheck address '{}': {}", bind_addr, e);
        }
    }
}

fn resolve_manifest_from_catalog(
    catalog_path: &Path,
    catalog: &Catalog,
    probe_report: &ProbeReport,
    bundle_override: Option<&str>,
) -> Result<(Option<String>, Option<String>, Option<PathBuf>, Option<String>)> {
    let selected_gpu = probe_report
        .preflight
        .selected_gpu_index
        .and_then(|i| probe_report.gpus.get(i as usize));

    let matched_profile = selected_gpu.and_then(|g| {
        catalog.match_gpu_with_memory(
            &g.vendor_id,
            &g.device_id,
            Some(&g.quma_arch.arch_id),
            g.dedicated_video_memory_bytes,
            g.combined_gpu_memory_bytes(),
        )
    });

    let Some(profile) = matched_profile else {
        return Ok((None, None, None, Some("GPU_UNSUPPORTED".into())));
    };

    if profile.status != "supported" {
        return Ok((
            Some(profile.profile_id.clone()),
            None,
            None,
            profile.diagnostic_code.clone(),
        ));
    }

    let chosen_bundle = if let Some(wanted) = bundle_override {
        profile
            .recommended_bundles
            .iter()
            .find(|b| b.bundle_id == wanted)
            .or_else(|| {
                catalog
                    .hardware_profiles
                    .iter()
                    .flat_map(|p| p.recommended_bundles.iter())
                    .find(|b| b.bundle_id == wanted)
            })
            .ok_or_else(|| anyhow!("bundle_id '{}' not found in catalog", wanted))?
    } else {
        profile
            .recommended_bundles
            .iter()
            .find(|b| b.role == "default")
            .or_else(|| profile.recommended_bundles.first())
            .ok_or_else(|| anyhow!("profile '{}' lists no recommended bundles", profile.profile_id))?
    };

    let catalog_dir = catalog_path.parent().unwrap_or_else(|| Path::new("."));
    let mut manifest_path = None;
    if let Some(rel) = chosen_bundle.manifest_path.as_deref() {
        let candidate = safe_join_under(catalog_dir, rel, 0)
            .with_context(|| format!("unsafe catalog manifest_path '{}'", rel))?;
        if candidate.is_file() {
            manifest_path = Some(candidate);
        }
    }
    // Only fall back to default local manifest if its bundle_id genuinely matches chosen_bundle!
    if manifest_path.is_none() {
        let fallback = catalog_dir.join("manifests/qwen4-35b-a3b-gfx11.json");
        if fallback.is_file() {
            if let Ok(m) = BundleManifest::load(&fallback) {
                if m.bundle_id == chosen_bundle.bundle_id {
                    manifest_path = Some(fallback);
                }
            }
        }
    }

    Ok((
        Some(profile.profile_id.clone()),
        Some(chosen_bundle.bundle_id.clone()),
        manifest_path,
        None,
    ))
}

fn print_catalog_diagnostic(catalog: &Catalog, code: &str, report: &ProbeReport) {
    if let Some(d) = catalog.preflight_diagnostics.get(code) {
        let selected_gpu = report
            .preflight
            .selected_gpu_index
            .and_then(|i| report.gpus.get(i as usize));
        let gpu_name = selected_gpu
            .map(|g| g.description.as_str())
            .unwrap_or("Unknown GPU");
        let shared_gpu_gib = selected_gpu
            .map(|g| g.shared_system_memory_gib)
            .unwrap_or(0.0);
        let vendor_id = selected_gpu.map(|g| g.vendor_id.as_str()).unwrap_or("0x0000");
        let device_id = selected_gpu.map(|g| g.device_id.as_str()).unwrap_or("0x0000");
        let family = selected_gpu
            .map(|g| g.quma_arch.family.as_str())
            .unwrap_or("Unknown GPU");
        let combined_gib = if report.preflight.combined_gpu_mem_gib > 0.0 {
            report.preflight.combined_gpu_mem_gib
        } else {
            selected_gpu
                .map(|g| g.combined_gpu_budget_gib)
                .unwrap_or(report.preflight.uma_gib)
        };
        let fill = |tpl: &str| {
            tpl.replace("{gpu_name}", gpu_name)
                .replace("{detected_uma_gib}", &format!("{:.2}", report.preflight.uma_gib))
                .replace("{shared_gpu_mem_gib}", &format!("{:.2}", shared_gpu_gib))
                .replace("{combined_gpu_mem_gib}", &format!("{:.2}", combined_gib))
                .replace("{vendor_id}", vendor_id)
                .replace("{device_id}", device_id)
                .replace("{family}", family)
                .replace(
                    "{physical_ram_gib}",
                    &format!("{:.2}", report.memory.installed_physical_ram_gib),
                )
                .replace(
                    "{os_visible_ram_gib}",
                    &format!("{:.2}", report.memory.os_visible_ram_gib),
                )
                .replace("{os_build}", &report.os.build_number.to_string())
        };
        let msg_en = fill(&d.message_en);
        let msg_zh = fill(&d.message_zh);

        eprintln!("\n[{}] {} / {}", code, d.title_en, d.title_zh);
        eprintln!("  EN: {}", msg_en);
        eprintln!("  ZH: {}", msg_zh);
        if !d.remediation_en.is_empty() {
            eprintln!("  Remediation (EN):");
            for (idx, step) in d.remediation_en.iter().enumerate() {
                eprintln!("    {}. {}", idx + 1, step);
            }
        }
        if !d.remediation_zh.is_empty() {
            eprintln!("  修复指引 (ZH):");
            for (idx, step) in d.remediation_zh.iter().enumerate() {
                eprintln!("    {}. {}", idx + 1, step);
            }
        }
    }
}

fn print_human_probe(report: &ProbeReport) {
    println!("Quma Hardware & Runtime Preflight (v{})", report.probe_version);
    println!(
        "  OS      : Windows {}.{} Build {}.{} ({} {}, {})",
        report.os.major,
        report.os.minor,
        report.os.build_number,
        report.os.ubr,
        report.os.display_version,
        report.os.edition_id,
        report.os.arch
    );
    println!(
        "  RAM     : {:.2} GiB installed physical | {:.2} GiB OS-visible ({:.2} GiB avail | ~{:.2} GiB UMA carve-out)",
        report.memory.installed_physical_ram_gib,
        report.memory.os_visible_ram_gib,
        report.memory.os_available_ram_gib,
        report.memory.estimated_uma_carveout_gib
    );
    if let Some(st) = &report.storage {
        let media = match st.incurs_seek_penalty {
            Some(false) => "SSD/NVMe",
            Some(true) => "HDD (seek penalty)",
            None => "Unknown",
        };
        println!(
            "  Storage : {} | {:.2} GiB free | {}",
            st.checked_path, st.free_gib, media
        );
    }
    println!(
        "  Runtime : system_hip7_ready={} (amdhip64_7={} v{}, rocm_kpack={}, amd_comgr_3={} v{}) | vcredist_ready={}",
        report.system_runtime.system_hip7_ready,
        report.system_runtime.amdhip64_7_dll.present,
        report.system_runtime.amdhip64_7_dll.version,
        report.system_runtime.rocm_kpack_dll.present,
        report.system_runtime.amd_comgr_3_dll.present,
        report.system_runtime.amd_comgr_3_dll.version,
        report.system_runtime.vcredist_ready
    );
    println!("  GPUs    :");
    for g in &report.gpus {
        println!(
            "    [{}] {} ({}:{}) | UMA={:.2} GiB | Shared={:.2} GiB | Combined={:.2} GiB | {} [{}]{}",
            g.index,
            g.description,
            g.vendor_id,
            g.device_id,
            g.dedicated_video_memory_gib,
            g.shared_system_memory_gib,
            g.combined_gpu_budget_gib,
            g.quma_arch.arch_id,
            g.quma_arch.support_status,
            if g.is_software { " (software)" } else { "" }
        );
    }
    println!(
        "  Status  : {} (arch={}, gpu_mem_ok={} [combined={:.2} GiB >= {:.1} GiB, uma={:.2} GiB], ram_ok={}, os_ok={}, hip7_ready={})",
        report.preflight.status,
        report
            .preflight
            .recommended_arch
            .as_deref()
            .unwrap_or("none"),
        report.preflight.gpu_mem_ok,
        report.preflight.combined_gpu_mem_gib,
        probe::MIN_COMBINED_GPU_MEM_GIB,
        report.preflight.uma_gib,
        report.preflight.ram_ok,
        report.preflight.os_ok,
        report.preflight.system_hip7_ready
    );
    for d in &report.preflight.diagnostics {
        println!("  Note    : {}", d);
    }
}

#[allow(clippy::too_many_arguments)]
fn check_asset_status(
    role: &str,
    filename: &str,
    expected_bytes: u64,
    sha256: &str,
    repo_relpath: Option<&str>,
    explicit_override: Option<&Path>,
    store: &BlobStore,
    weights_root: Option<&Path>,
    verify_sha256: bool,
) -> DoctorAssetStatus {
    let resolved = explicit_override
        .filter(|p| p.is_file())
        .map(|p| p.to_path_buf())
        .or_else(|| store.resolve_asset(sha256, repo_relpath, filename, weights_root));

    let Some(path) = resolved else {
        return DoctorAssetStatus {
            role: role.into(),
            filename: filename.into(),
            expected_bytes,
            found: false,
            size_ok: false,
            sha256_ok: None,
            resolved_path: None,
        };
    };

    let size_ok = fs::metadata(&path)
        .map(|m| expected_bytes == 0 || m.len() == expected_bytes)
        .unwrap_or(false);
    let sha_ok = if verify_sha256 && is_valid_sha256_hex(sha256) {
        Some(
            sha256_file(&path)
                .map(|got| got.eq_ignore_ascii_case(sha256))
                .unwrap_or(false),
        )
    } else {
        None
    };

    DoctorAssetStatus {
        role: role.into(),
        filename: filename.into(),
        expected_bytes,
        found: true,
        size_ok,
        sha256_ok: sha_ok,
        resolved_path: Some(path.display().to_string()),
    }
}

#[allow(clippy::too_many_arguments)]
fn cmd_doctor(
    catalog_path: &Path,
    weights_root: Option<&Path>,
    data_root: Option<&Path>,
    bundle_override: Option<&str>,
    engine_override: Option<&Path>,
    tokenizer_override: Option<&Path>,
    verify_sha256: bool,
    json: bool,
) -> Result<()> {
    let catalog = Catalog::load(catalog_path)?;
    let probe_dir = weights_root.or(data_root).or_else(|| catalog_path.parent());
    let report = probe::run_probe(probe_dir);

    let (profile_id, bundle_id, manifest_path, diag_code) =
        resolve_manifest_from_catalog(catalog_path, &catalog, &report, bundle_override)?;

    let store_root = data_root
        .map(|p| p.to_path_buf())
        .unwrap_or_else(default_data_root);
    let store = BlobStore::new(&store_root);
    let mut assets = Vec::new();
    let mut all_assets_ok = true;

    if let Some(mpath) = &manifest_path {
        let manifest = BundleManifest::load(mpath)?;
        if let Some(eng) = manifest.engine_file() {
            let repo_eng = catalog_path
                .parent()
                .and_then(|p| p.parent())
                .map(|r| r.join("engine").join(&eng.filename));
            let mat_eng = store_root
                .join("engines")
                .join(&manifest.bundle_id)
                .join(&manifest.components.engine.version)
                .join(&eng.filename);
            let eff_eng = engine_override
                .or_else(|| mat_eng.is_file().then_some(mat_eng.as_path()))
                .or(repo_eng.as_deref());
            let st = check_asset_status(
                &eng.role,
                &eng.filename,
                eng.size_bytes,
                &eng.sha256,
                eng.repo_relpath.as_deref(),
                eff_eng,
                &store,
                weights_root,
                verify_sha256,
            );
            if !st.found || !st.size_ok || st.sha256_ok == Some(false) {
                all_assets_ok = false;
            }
            assets.push(st);
        }
        if let Some(w) = manifest.weight_file() {
            let st = check_asset_status(
                &w.role,
                &w.filename,
                w.size_bytes,
                &w.sha256,
                w.repo_relpath.as_deref(),
                None,
                &store,
                weights_root,
                verify_sha256,
            );
            if !st.found || !st.size_ok || st.sha256_ok == Some(false) {
                all_assets_ok = false;
            }
            assets.push(st);
        }
        for a in &manifest.components.shared_assets.assets {
            if !a.required {
                continue;
            }
            let sibling_tok_cfg = if a.role == "tokenizer_config" {
                tokenizer_override
                    .and_then(|p| p.parent())
                    .map(|dir| dir.join(&a.filename))
            } else {
                None
            };
            let override_p = if a.role == "tokenizer_vocab" {
                tokenizer_override
            } else {
                sibling_tok_cfg.as_deref()
            };
            let st = check_asset_status(
                &a.role,
                &a.filename,
                a.size_bytes,
                &a.sha256,
                a.repo_relpath.as_deref(),
                override_p,
                &store,
                weights_root,
                verify_sha256,
            );
            if !st.found || !st.size_ok || st.sha256_ok == Some(false) {
                all_assets_ok = false;
            }
            assets.push(st);
        }
    } else {
        all_assets_ok = false;
    }

    let overall_status = if diag_code.is_some() || report.preflight.status != "READY" {
        "BLOCKED".to_string()
    } else if !all_assets_ok {
        "ASSETS_MISSING".to_string()
    } else {
        "READY".to_string()
    };

    let doc = DoctorReport {
        status: overall_status.clone(),
        matched_profile: profile_id.clone(),
        matched_bundle: bundle_id.clone(),
        diagnostic_code: diag_code.clone(),
        probe: report.clone(),
        assets,
    };

    if json {
        println!("{}", serde_json::to_string_pretty(&doc)?);
    } else {
        print_human_probe(&doc.probe);
        println!(
            "\nCatalog Match: profile={} | bundle={}",
            doc.matched_profile.as_deref().unwrap_or("none"),
            doc.matched_bundle.as_deref().unwrap_or("none")
        );
        if let Some(code) = &doc.diagnostic_code {
            print_catalog_diagnostic(&catalog, code, &doc.probe);
        }
        if !doc.assets.is_empty() {
            println!("\nBundle Assets:");
            for a in &doc.assets {
                let tag = if !a.found {
                    "MISSING"
                } else if !a.size_ok {
                    "SIZE_MISMATCH"
                } else if a.sha256_ok == Some(false) {
                    "SHA256_MISMATCH"
                } else {
                    "OK"
                };
                println!(
                    "  [{:<15}] {:<16} {} ({:.2} MiB) -> {}",
                    tag,
                    a.role,
                    a.filename,
                    a.expected_bytes as f64 / (1024.0 * 1024.0),
                    a.resolved_path.as_deref().unwrap_or("(not found)")
                );
            }
        }
        println!("\nDoctor Verdict: {}", doc.status);
    }

    if overall_status != "READY" {
        bail!("doctor verdict: {}", overall_status);
    }
    Ok(())
}

fn runtime_extract_dir(data_root: &Path, manifest: &BundleManifest) -> Result<PathBuf> {
    let comp = validate_safe_basename(&manifest.components.runtime.component_id)?;
    BlobStore::new(data_root).runtime_dir(comp)
}

fn has_extracted_rocm_runtime(dir: &Path) -> bool {
    dir.join("amdhip64_7.dll").is_file()
        && dir.join("rocm_kpack.dll").is_file()
        && dir.join("amd_comgr.dll").is_file()
}

/// Checks whether a locally built `quma_engine.dll` links against HIP 6 (`amdhip64_6.dll`)
/// rather than HIP 7 (`amdhip64_7.dll`), allowing direct System32 loading on drivers that
/// ship WHQL `amdhip64_6.dll` (e.g. Adrenalin 25.9.x on Windows 10/11).
fn engine_imports_hip6_only(engine_path: &Path) -> bool {
    let Ok(bytes) = std::fs::read(engine_path) else {
        return false;
    };
    let contains_ascii_ci = |haystack: &[u8], needle: &[u8]| {
        haystack
            .windows(needle.len())
            .any(|w| w.eq_ignore_ascii_case(needle))
    };
    contains_ascii_ci(&bytes, b"amdhip64_6.dll") && !contains_ascii_ci(&bytes, b"amdhip64_7.dll")
}

#[allow(clippy::too_many_arguments)]
async fn cmd_install(
    catalog_path: &Path,
    bundle_override: Option<&str>,
    mirror_pref: MirrorPreference,
    dir: Option<&Path>,
    weights_root: Option<&Path>,
    dry_run: bool,
    json: bool,
) -> Result<()> {
    let catalog = Catalog::load(catalog_path)?;
    let data_root = dir.map(|p| p.to_path_buf()).unwrap_or_else(default_data_root);
    let probe_report = probe::run_probe(Some(&data_root));

    let (profile_id, bundle_id, manifest_path, diag_code) =
        resolve_manifest_from_catalog(catalog_path, &catalog, &probe_report, bundle_override)?;

    if let Some(code) = &diag_code {
        if !json {
            print_catalog_diagnostic(&catalog, code, &probe_report);
        }
        if !dry_run {
            bail!(
                "preflight blocked by {} (profile={:?}); resolve hardware diagnostic before installing",
                code,
                profile_id
            );
        }
    }

    let manifest_path = manifest_path.ok_or_else(|| {
        anyhow!(
            "no local manifest file resolved for bundle {:?} under {}",
            bundle_id,
            catalog_path.display()
        )
    })?;
    let manifest = BundleManifest::load(&manifest_path)?;
    let specs = specs_from_manifest(&manifest);
    let store = BlobStore::new(&data_root);

    let mut winner: Option<String> = None;
    if !dry_run && mirror_pref == MirrorPreference::Auto {
        let probe_mirrors: Vec<MirrorSpec> = manifest
            .weight_file()
            .map(|w| w.mirrors.clone())
            .unwrap_or_default();
        if !probe_mirrors.is_empty() {
            eprintln!(
                "[quma] racing {} mirrors (256 KiB Range probe)...",
                probe_mirrors.len()
            );
            let results = race_mirrors(&probe_mirrors).await;
            for r in &results {
                eprintln!(
                    "  mirror {:<14} region={:<6} ok={:<5} latency={}ms speed={:.2} Mbps {}",
                    r.name,
                    r.region,
                    r.ok,
                    r.latency_ms,
                    r.throughput_mbps,
                    r.error.as_deref().unwrap_or("")
                );
            }
            winner = results.into_iter().find(|r| r.ok).map(|r| r.name);
        }
    }

    let plan = build_install_plan(
        &specs,
        &store,
        weights_root,
        probe_report.system_runtime.system_hip7_ready,
        probe_report.system_runtime.vcredist_ready,
        mirror_pref,
        winner.as_deref(),
        false,
    )?;

    if json {
        println!("{}", serde_json::to_string_pretty(&plan)?);
    } else {
        println!(
            "Quma Install Plan — bundle={} (profile={}) {}",
            manifest.bundle_id,
            profile_id.as_deref().unwrap_or("none"),
            if dry_run { "[DRY-RUN]" } else { "" }
        );
        println!("  Data Root         : {}", plan.data_root.display());
        println!(
            "  System32 HIP 7    : {} (runtime saved: {:.2} MiB)",
            plan.system_hip7_ready,
            plan.runtime_bytes_saved as f64 / (1024.0 * 1024.0)
        );
        println!(
            "  Total Required    : {:.2} GiB | To Download: {:.2} GiB | Reused/Skipped: {:.2} GiB",
            plan.total_required_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            plan.bytes_to_download as f64 / (1024.0 * 1024.0 * 1024.0),
            plan.bytes_reused_or_skipped as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        for item in &plan.items {
            let mirror_str = item
                .ordered_mirrors
                .first()
                .map(|m| m.name.as_str())
                .unwrap_or("none");
            println!(
                "  - [{:?}] {:<24} {} ({:.2} MiB, mirror={}) -> {}",
                item.action,
                item.role,
                item.filename,
                item.size_bytes as f64 / (1024.0 * 1024.0),
                mirror_str,
                item.destination.display()
            );
        }
    }

    if dry_run {
        return Ok(());
    }

    // P1-1: Pre-download free disk space check BEFORE preallocating multi-GiB `.part` files.
    if plan.bytes_to_download > 0 {
        if let Some(st) = &probe_report.storage {
            let needed = plan.bytes_to_download.saturating_add(DISK_STAGING_MARGIN_BYTES);
            if st.free_bytes < needed {
                bail!(
                    "insufficient free space on {}: {:.2} GiB free, need {:.2} GiB ({:.2} GiB download + 1.00 GiB staging margin). Choose another drive via --dir.",
                    st.checked_path,
                    st.free_gib,
                    needed as f64 / (1024.0 * 1024.0 * 1024.0),
                    plan.bytes_to_download as f64 / (1024.0 * 1024.0 * 1024.0)
                );
            }
        }
    }

    let mut extracted_runtime_dir: Option<PathBuf> = None;
    let mut engine_blob_path: Option<PathBuf> = None;
    let mut tokenizer_path: Option<PathBuf> = None;
    let mut tokenizer_config_path: Option<PathBuf> = None;
    let mut warn_vcredist = false;

    for item in &plan.items {
        let final_path = match item.action {
            PlanAction::Download => execute_download_item(&store, item).await?,
            PlanAction::SkipAlreadyVerified | PlanAction::SkipLocalWeightsPresent => {
                item.destination.clone()
            }
            PlanAction::ManualVcredistRequired => {
                warn_vcredist = true;
                continue;
            }
            PlanAction::SkipSystemRuntimeReady
            | PlanAction::SkipVcredistReady
            | PlanAction::SkipOptional => continue,
        };

        match item.role.as_str() {
            "runtime_fallback_archive" => {
                let rt_dir = runtime_extract_dir(&data_root, &manifest)?;
                eprintln!(
                    "[quma] extracting isolated HIP runtime archive to {} ...",
                    rt_dir.display()
                );
                let extracted = extract_zip_safely(&final_path, &rt_dir)?;
                eprintln!("[quma] extracted {} runtime files.", extracted.len());
                extracted_runtime_dir = Some(rt_dir);
            }
            "engine_dll" => {
                engine_blob_path = Some(final_path);
            }
            "tokenizer_vocab" => {
                tokenizer_path = Some(final_path);
            }
            "tokenizer_config" => {
                tokenizer_config_path = Some(final_path);
            }
            _ => {}
        }
    }

    // P0-2: Materialize `quma_engine.dll` with a real `.dll` extension under `<data_root>\engines\...`
    let eng_meta = manifest
        .engine_file()
        .ok_or_else(|| anyhow!("manifest missing components.engine.files[0]"))?;
    let engine_src = engine_blob_path.ok_or_else(|| {
        anyhow!(
            "engine DLL '{}' was not resolved during install",
            eng_meta.filename
        )
    })?;
    let materialized_engine = materialize_engine_dll(
        &engine_src,
        &data_root,
        &manifest.bundle_id,
        &manifest.components.engine.version,
        &eng_meta.filename,
    )?;

    // Persist catalog, manifest, preset, and launcher `config.json` for zero-flag `quma serve`
    let safe_bundle = validate_safe_basename(&manifest.bundle_id)?;
    let bundle_dir = data_root.join("bundles").join(safe_bundle);
    fs::create_dir_all(&bundle_dir)?;
    let saved_manifest = bundle_dir.join("manifest.json");
    atomic_write_bytes(&saved_manifest, &fs::read(&manifest_path)?)?;

    let saved_catalog = data_root.join("catalog.cache.json");
    atomic_write_bytes(&saved_catalog, &fs::read(catalog_path)?)?;

    let mut saved_preset: Option<PathBuf> = None;
    let manifest_dir = manifest_path.parent().unwrap_or_else(|| Path::new("."));
    if let Ok(preset_src) = safe_join_under(manifest_dir, &manifest.components.preset.file, 1) {
        if preset_src.is_file() {
            let dst = bundle_dir.join("preset.json");
            atomic_write_bytes(&dst, &fs::read(&preset_src)?)?;
            saved_preset = Some(dst);
        }
    }

    let cfg = LauncherConfig {
        schema_version: "quma.launcher.config.v1".into(),
        active_bundle_id: manifest.bundle_id.clone(),
        data_root: data_root.clone(),
        catalog_path: Some(saved_catalog),
        manifest_path: saved_manifest,
        preset_path: saved_preset,
        engine_dll_path: materialized_engine,
        runtime_dir: extracted_runtime_dir,
        weights_root: weights_root.map(|p| p.to_path_buf()),
        tokenizer_path,
        tokenizer_config_path,
    };
    atomic_write_bytes(
        &data_root.join("config.json"),
        &serde_json::to_vec_pretty(&cfg)?,
    )?;

    if warn_vcredist {
        eprintln!(
            "[quma] WARNING: VC++ 2015-2022 Redistributable DLLs were not found in System32. Install {} if launching fails with missing MSVCP140.dll/VCRUNTIME140.dll.",
            VCREDIST_URL
        );
    }

    eprintln!(
        "[quma] install complete! Run `quma serve --dir \"{}\"` to start.",
        data_root.display()
    );
    Ok(())
}

fn locate_server_bin(explicit: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = explicit {
        if p.is_file() {
            return Ok(p.to_path_buf());
        }
        bail!("--server-bin not found: {}", p.display());
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join("quma-server.exe");
            if sibling.is_file() {
                return Ok(sibling);
            }
        }
    }
    Ok(PathBuf::from("quma-server.exe"))
}

async fn wait_shutdown_signal() {
    #[cfg(windows)]
    {
        let ctrl_c = tokio::signal::ctrl_c();
        let mut ctrl_break_sig = tokio::signal::windows::ctrl_break().ok();
        let mut ctrl_close_sig = tokio::signal::windows::ctrl_close().ok();

        let wait_break = async {
            match ctrl_break_sig.as_mut() {
                Some(s) => {
                    s.recv().await;
                }
                None => std::future::pending::<()>().await,
            }
        };
        let wait_close = async {
            match ctrl_close_sig.as_mut() {
                Some(s) => {
                    s.recv().await;
                }
                None => std::future::pending::<()>().await,
            }
        };

        tokio::select! {
            _ = ctrl_c => {}
            _ = wait_break => {}
            _ = wait_close => {}
        }
    }
    #[cfg(not(windows))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

/// Evaluate whether requested `--ctx` exceeds estimated available HIP GPU memory
/// (`combined_gpu_mem_gib - 0.87 GiB`). Returns `(estimated_vram_gib, avail_hip_gib, recommended_safe_ctx)`
/// along with `exceeds_budget`.
pub fn check_serve_vram_guardrail(
    combined_gpu_mem_gib: f64,
    ctx_len: i32,
    has_draft: bool,
    draft_is_q4: bool,
) -> (f64, f64, i32, bool) {
    let est = estimate_gfx11_vram_gib(ctx_len, has_draft, draft_is_q4);
    let avail = (combined_gpu_mem_gib - QUMA_WDDM_HIP_OVERHEAD_GIB).max(0.0);
    let safe_ctx = recommend_safe_max_ctx(combined_gpu_mem_gib, has_draft, draft_is_q4);
    (est, avail, safe_ctx, est > avail)
}

#[allow(clippy::too_many_arguments)]
async fn cmd_serve(
    dir_opt: Option<&Path>,
    catalog_opt: Option<&Path>,
    manifest_opt: Option<&Path>,
    engine_opt: Option<&Path>,
    weights_root_opt: Option<&Path>,
    tokenizer_opt: Option<&Path>,
    tokenizer_config_opt: Option<&Path>,
    preset_override: Option<&Path>,
    runtime_dir_opt: Option<&Path>,
    server_bin: Option<&Path>,
    device_id: i32,
    ctx_opt: Option<i32>,
    allow_sampling: bool,
    greedy_lock: bool,
    default_thinking_opt: Option<&str>,
    request_timeout_opt: Option<u64>,
    cors_allow_all: bool,
    no_draft: bool,
    no_prewarm: bool,
    host: &str,
    port: u16,
    health_timeout_sec: u64,
) -> Result<()> {
    let data_root = dir_opt
        .map(|p| p.to_path_buf())
        .unwrap_or_else(default_data_root);
    let saved_cfg = load_launcher_config(&data_root);
    let store = BlobStore::new(&data_root);

    let catalog_path = catalog_opt
        .map(|p| p.to_path_buf())
        .or_else(|| saved_cfg.as_ref().and_then(|c| c.catalog_path.clone()));
    let manifest_path = manifest_opt
        .map(|p| p.to_path_buf())
        .or_else(|| saved_cfg.as_ref().map(|c| c.manifest_path.clone()))
        .ok_or_else(|| {
            anyhow!(
                "missing --manifest (and no installed config found at '{}'). Run `quma install` or pass --manifest.",
                data_root.join("config.json").display()
            )
        })?;

    let weights_root = weights_root_opt
        .map(|p| p.to_path_buf())
        .or_else(|| saved_cfg.as_ref().and_then(|c| c.weights_root.clone()))
        .unwrap_or_else(|| data_root.clone());

    // 1. Hardware & UMA preflight gate
    let catalog_opt_loaded = match &catalog_path {
        Some(p) if p.is_file() => Some(Catalog::load(p)?),
        Some(p) => bail!("catalog file not found: {}", p.display()),
        None => None,
    };
    let report = probe::run_probe(Some(&weights_root));
    if report.preflight.status != "READY" {
        if let Some(catalog) = &catalog_opt_loaded {
            if let Some(g) = report
                .preflight
                .selected_gpu_index
                .and_then(|i| report.gpus.get(i as usize))
            {
                if let Some(prof) = catalog.match_gpu_with_memory(
                    &g.vendor_id,
                    &g.device_id,
                    Some(&g.quma_arch.arch_id),
                    g.dedicated_video_memory_bytes,
                    g.combined_gpu_memory_bytes(),
                ) {
                    if let Some(code) = &prof.diagnostic_code {
                        print_catalog_diagnostic(catalog, code, &report);
                    }
                }
            }
        }
        bail!(
            "preflight failed (status={}, combined_gpu_mem={:.2} GiB, uma={:.2} GiB); aborting launch",
            report.preflight.status,
            report.preflight.combined_gpu_mem_gib,
            report.preflight.uma_gib
        );
    }

    // 2. P1-3: Pre-check TCP port BEFORE spawning quma-server.exe (protects 8 GiB UMA from double GPU load!)
    precheck_port_available(host, port)?;

    // 3. Validate manifest, locked preset, engine DLL (materialized `.dll`), tokenizer, and runtime dir
    let manifest = BundleManifest::load(&manifest_path)?;
    let preset_path = if let Some(p) = preset_override {
        p.to_path_buf()
    } else if let Some(p) = saved_cfg.as_ref().and_then(|c| c.preset_path.clone()) {
        p
    } else {
        let mdir = manifest_path.parent().unwrap_or_else(|| Path::new("."));
        safe_join_under(mdir, &manifest.components.preset.file, 1)
            .with_context(|| format!("unsafe preset path '{}'", manifest.components.preset.file))?
    };
    let preset = if preset_path.is_file() {
        Some(Preset::load(&preset_path)?)
    } else {
        None
    };

    // Pre-launch VRAM guardrail for requested --ctx (non-blocking warning so power users can probe)
    let effective_ctx = ctx_opt
        .or_else(|| preset.as_ref().map(|p| p.engine_config.ctx_len))
        .unwrap_or(2048);
    let draft_asset = manifest.shared_asset_by_role("draft_model");
    let has_draft_planned = !no_draft && draft_asset.is_some();
    let draft_is_q4 = draft_asset
        .map(|a| a.filename.to_ascii_lowercase().contains("q4"))
        .unwrap_or(false);
    let (est_vram_gib, avail_hip_gib, safe_ctx, exceeds_vram) = check_serve_vram_guardrail(
        report.preflight.combined_gpu_mem_gib,
        effective_ctx,
        has_draft_planned,
        draft_is_q4,
    );
    if exceeds_vram {
        eprintln!(
            "[quma] WARNING: --ctx {} estimated GPU memory is ~{:.2} GiB, exceeding estimated HIP budget ~{:.2} GiB (combined {:.2} GiB - {:.2} GiB WDDM overhead). Recommended safe --ctx <= {} (or pass --no-draft). Continuing launch...",
            effective_ctx,
            est_vram_gib,
            avail_hip_gib,
            report.preflight.combined_gpu_mem_gib,
            QUMA_WDDM_HIP_OVERHEAD_GIB,
            safe_ctx
        );
        eprintln!(
            "[quma] 警告：--ctx {} 预计占用显存约 {:.2} GiB，超出本机估算 HIP 可用预算约 {:.2} GiB，可能触发显存不足或换页降速；建议调低至 --ctx {} 以内（或加 --no-draft）。仍继续尝试启动...",
            effective_ctx, est_vram_gib, avail_hip_gib, safe_ctx
        );
    }

    let engine_path = if let Some(p) = engine_opt {
        p.to_path_buf()
    } else if let Some(p) = saved_cfg.as_ref().map(|c| c.engine_dll_path.clone()) {
        p
    } else if let Some(eng) = manifest.engine_file() {
        let mat = data_root
            .join("engines")
            .join(validate_safe_basename(&manifest.bundle_id)?)
            .join(validate_safe_basename(&manifest.components.engine.version)?)
            .join(validate_safe_basename(&eng.filename)?);
        if mat.is_file() {
            mat
        } else if let Ok(blob) = store.blob_path(&eng.sha256) {
            if blob.is_file() {
                materialize_engine_dll(
                    &blob,
                    &data_root,
                    &manifest.bundle_id,
                    &manifest.components.engine.version,
                    &eng.filename,
                )?
            } else {
                bail!("engine DLL not found; pass --engine or run `quma install`");
            }
        } else {
            bail!("engine DLL not found; pass --engine or run `quma install`");
        }
    } else {
        bail!("missing --engine <quma_engine.dll>");
    };

    let tokenizer_path = if let Some(p) = tokenizer_opt {
        p.to_path_buf()
    } else if let Some(p) = saved_cfg.as_ref().and_then(|c| c.tokenizer_path.clone()) {
        p
    } else if let Some(tok) = manifest.shared_asset_by_role("tokenizer_vocab") {
        store
            .resolve_asset(
                &tok.sha256,
                tok.repo_relpath.as_deref(),
                &tok.filename,
                Some(&weights_root),
            )
            .ok_or_else(|| anyhow!("tokenizer '{}' not found; pass --tokenizer or run `quma install`", tok.filename))?
    } else {
        bail!("missing --tokenizer <tiktoken.model>");
    };

    let tokenizer_config_path = tokenizer_config_opt
        .map(|p| p.to_path_buf())
        .or_else(|| {
            saved_cfg
                .as_ref()
                .and_then(|c| c.tokenizer_config_path.clone())
        })
        .or_else(|| {
            let sibling = tokenizer_path
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join("tokenizer_config.json");
            sibling.is_file().then_some(sibling)
        })
        .or_else(|| {
            manifest
                .shared_asset_by_role("tokenizer_config")
                .and_then(|a| {
                    store.resolve_asset(
                        &a.sha256,
                        a.repo_relpath.as_deref(),
                        &a.filename,
                        Some(&weights_root),
                    )
                })
        });

    if !engine_path.is_file() {
        bail!("engine DLL not found: {}", engine_path.display());
    }
    if !tokenizer_path.is_file() {
        bail!("tokenizer file not found: {}", tokenizer_path.display());
    }

    // P0-1: Auto-resolve extracted isolated runtime dir when System32 WHQL HIP 7 is unavailable.
    // If the caller supplied a locally compiled HIP 6 engine DLL (`amdhip64_6.dll`) and System32
    // provides `amdhip64_6.dll`, allow the System32 fast path directly.
    let use_system32_hip6 =
        report.system_runtime.amdhip64_6_dll.present && engine_imports_hip6_only(&engine_path);
    let resolved_runtime_dir: Option<PathBuf> = if let Some(rt) = runtime_dir_opt {
        Some(rt.to_path_buf())
    } else if report.system_runtime.system_hip7_ready || use_system32_hip6 {
        None
    } else {
        let candidate = saved_cfg
            .as_ref()
            .and_then(|c| c.runtime_dir.clone())
            .or_else(|| runtime_extract_dir(&data_root, &manifest).ok());
        match candidate {
            Some(dir) if has_extracted_rocm_runtime(&dir) => Some(dir),
            _ => {
                if report.system_runtime.amdhip64_7_dll.present
                    && report.system_runtime.amd_comgr_3_dll.present
                    && !report.system_runtime.vcredist_ready
                {
                    bail!(
                        "System32 Adrenalin HIP 7 DLLs exist but VC++ 2015-2022 Redistributable is missing; install {} first",
                        VCREDIST_URL
                    );
                }
                bail!(
                    "System32 HIP 7 runtime is not available and no extracted fallback runtime was found under '{}'. Run `quma install`, pass --runtime-dir, build a HIP 6 engine DLL against System32\\amdhip64_6.dll, or update AMD Adrenalin drivers.",
                    data_root.join("runtimes").display()
                );
            }
        }
    };

    let server_exe = locate_server_bin(server_bin)?;

    // 4. Create Win32 Job Object (JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE)
    let job = JobObject::create_kill_on_close()
        .context("failed to create Win32 KILL_ON_JOB_CLOSE Job Object")?;

    // 5. Spawn quma-server.exe matching its exact CLI contract
    let mut cmd = Command::new(&server_exe);
    cmd.arg("--manifest")
        .arg(&manifest_path)
        .arg("--weights-root")
        .arg(&weights_root)
        .arg("--engine")
        .arg(&engine_path)
        .arg("--tokenizer")
        .arg(&tokenizer_path)
        .arg("--device-id")
        .arg(device_id.to_string())
        .arg("--host")
        .arg(host)
        .arg("--port")
        .arg(port.to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());

    if let Some(c) = ctx_opt {
        cmd.arg("--ctx").arg(c.to_string());
    }
    if allow_sampling {
        cmd.arg("--allow-sampling");
    }
    if greedy_lock {
        cmd.arg("--greedy-lock");
    }
    if let Some(dt) = default_thinking_opt {
        cmd.arg("--default-thinking").arg(dt);
    }
    if let Some(rt) = request_timeout_opt {
        cmd.arg("--request-timeout").arg(rt.to_string());
    }
    if cors_allow_all {
        cmd.arg("--cors-allow-all");
    }
    if no_draft {
        cmd.arg("--no-draft");
    }
    if no_prewarm {
        cmd.arg("--no-prewarm");
    }
    if data_root.is_dir() {
        cmd.arg("--data-root").arg(&data_root);
    }
    if let Some(tok_cfg) = &tokenizer_config_path {
        if tok_cfg.is_file() {
            cmd.arg("--tokenizer-config").arg(tok_cfg);
        }
    }
    if preset.is_some() {
        cmd.arg("--preset").arg(&preset_path);
    }
    if let Some(rt) = &resolved_runtime_dir {
        cmd.arg("--runtime-dir").arg(rt);
        cmd.env_remove("ROCM_PATH");
        cmd.env_remove("ROCM_ROOT");
    } else if report.system_runtime.system_hip7_ready {
        // Zero-ROCm-SDK isolation: rely on System32 WHQL Adrenalin HIP 7
        cmd.env_remove("ROCM_PATH");
        cmd.env_remove("ROCM_ROOT");
    }

    eprintln!(
        "[quma] launching {} (bundle={}, arch={}, device_id={}, combined_gpu_mem={:.2} GiB, uma={:.2} GiB, hip7_system32={}, runtime_dir={:?})",
        server_exe.display(),
        manifest.bundle_id,
        report
            .preflight
            .recommended_arch
            .as_deref()
            .unwrap_or("unknown"),
        device_id,
        report.preflight.combined_gpu_mem_gib,
        report.preflight.uma_gib,
        report.system_runtime.system_hip7_ready,
        resolved_runtime_dir
    );

    let mut child = cmd
        .spawn()
        .with_context(|| format!("failed to spawn {}", server_exe.display()))?;
    job.assign_child(&child)
        .context("failed to assign quma-server.exe to Win32 Job Object")?;

    // 6. Poll GET /health until HTTP 200 ready (mapping 0.0.0.0/:: -> loopback on Windows!)
    let probe_host = health_probe_host(host);
    let health_url = format!("http://{}:{}/health", probe_host, port);
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .no_proxy()
        .build()?;
    let deadline = Instant::now() + Duration::from_secs(health_timeout_sec);
    let ready_body: Option<serde_json::Value> = loop {
        if let Some(st) = child.try_wait()? {
            bail!(
                "quma-server.exe exited before becoming healthy (status: {})",
                st
            );
        }
        if Instant::now() > deadline {
            let _ = child.kill();
            bail!(
                "timed out after {}s waiting for {}",
                health_timeout_sec,
                health_url
            );
        }
        match client.get(&health_url).send().await {
            Ok(resp) if resp.status().is_success() => {
                break resp.json::<serde_json::Value>().await.ok();
            }
            _ => {}
        }

        tokio::select! {
            _ = wait_shutdown_signal() => {
                eprintln!("[quma] shutdown signal received during startup, stopping server...");
                wait_or_terminate(&mut child, job).await;
                return Ok(());
            }
            _ = tokio::time::sleep(Duration::from_millis(250)) => {}
        }
    };

    // 7. Print ready OpenAI API summary
    let gpu_name = ready_body
        .as_ref()
        .and_then(|v| v.get("gpu_name"))
        .and_then(|v| v.as_str())
        .unwrap_or("AMD Radeon Graphics");
    let gpu_arch = ready_body
        .as_ref()
        .and_then(|v| v.get("gpu_arch"))
        .and_then(|v| v.as_str())
        .unwrap_or("gfx11");
    let vram_free_gib = ready_body
        .as_ref()
        .and_then(|v| v.get("vram_free_bytes"))
        .and_then(|v| v.as_u64())
        .map(|b| b as f64 / (1024.0 * 1024.0 * 1024.0))
        .unwrap_or(0.0);
    let live_ctx = ready_body
        .as_ref()
        .and_then(|v| v.get("max_ctx"))
        .and_then(|v| v.as_i64())
        .map(|v| v as i32)
        .unwrap_or(effective_ctx);
    let live_has_draft = ready_body
        .as_ref()
        .and_then(|v| v.get("has_draft"))
        .and_then(|v| v.as_bool())
        .unwrap_or(has_draft_planned);
    let live_spec_mode = ready_body
        .as_ref()
        .and_then(|v| v.get("spec_mode"))
        .and_then(|v| v.as_str())
        .unwrap_or(if live_has_draft { "tree" } else { "disabled" });
    let live_greedy_locked = ready_body
        .as_ref()
        .and_then(|v| v.get("greedy_locked"))
        .and_then(|v| v.as_bool())
        .unwrap_or(greedy_lock);
    let live_use_graph = ready_body
        .as_ref()
        .and_then(|v| v.get("use_graph"))
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let live_est_vram = ready_body
        .as_ref()
        .and_then(|v| v.get("estimated_vram_gib"))
        .and_then(|v| v.as_f64())
        .unwrap_or(est_vram_gib);
    let mode_line = if live_greedy_locked {
        format!(
            "DFlash2 {} (greedy locked via --greedy-lock: temperature=0, use_graph={}) | ctx={} (~{:.2} GiB)",
            live_spec_mode, live_use_graph, live_ctx, live_est_vram
        )
    } else if live_has_draft {
        format!(
            "DFlash2 {} (lossless speculative sampling enabled, use_graph={}) | ctx={} (~{:.2} GiB)",
            live_spec_mode, live_use_graph, live_ctx, live_est_vram
        )
    } else {
        format!(
            "Pure Batch-1 (no drafter, sampling enabled, use_graph={}) | ctx={} (~{:.2} GiB)",
            live_use_graph, live_ctx, live_est_vram
        )
    };

    println!("============================================================");
    println!("Quma Ready — OpenAI-Compatible Local Inference Service");
    println!("  Endpoint : http://{}:{}/v1", probe_host, port);
    println!("  Model ID : {}", manifest.model_id);
    println!("  Bundle   : {}", manifest.bundle_id);
    println!("  Mode     : {}", mode_line);
    println!(
        "  Hardware : {} ({}, GPU Mem {:.2} GiB [UMA {:.2} GiB], VRAM Free {:.2} GiB)",
        gpu_name, gpu_arch, report.preflight.combined_gpu_mem_gib, report.preflight.uma_gib, vram_free_gib
    );
    if let Some(p) = &preset {
        println!(
            "  Preset   : ctx={} draft_n={} spec_mode={} adapt={}",
            live_ctx,
            p.engine_config.draft_n,
            live_spec_mode,
            p.engine_config.adapt
        );
    }
    println!("  Press Ctrl+C to stop cleanly (zero orphan processes).");
    println!("============================================================");

    // 8. Supervise child until shutdown signal or child exit (propagating non-zero crash codes!)
    loop {
        if let Some(st) = child.try_wait()? {
            drop(job);
            if st.success() {
                eprintln!("[quma] quma-server.exe exited cleanly ({}).", st);
                return Ok(());
            } else {
                bail!("quma-server.exe crashed unexpectedly (status: {})", st);
            }
        }
        tokio::select! {
            _ = wait_shutdown_signal() => {
                eprintln!("[quma] shutdown signal received — waiting for graceful quma_engine_destroy()...");
                wait_or_terminate(&mut child, job).await;
                return Ok(());
            }
            _ = tokio::time::sleep(Duration::from_millis(200)) => {}
        }
    }
}

async fn wait_or_terminate(child: &mut std::process::Child, job: JobObject) {
    // Console CTRL_C_EVENT / CTRL_CLOSE_EVENT is delivered to quma-server.exe so it cancels
    // active work and calls quma_engine_destroy() before FreeLibrary(). Allow up to 5s before
    // JobObject hard-terminates to guarantee zero orphan processes.
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if let Ok(Some(st)) = child.try_wait() {
            eprintln!("[quma] quma-server.exe stopped cleanly ({}).", st);
            drop(job);
            return;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    eprintln!("[quma] server did not exit within 5s; terminating via Win32 Job Object.");
    let _ = child.kill();
    let _ = child.wait();
    drop(job);
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Probe { json, dir } => {
            let report = probe::run_probe(dir.as_deref());
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print_human_probe(&report);
            }
            Ok(())
        }
        Commands::Doctor {
            catalog,
            weights_root,
            data_root,
            bundle,
            engine,
            tokenizer,
            verify_sha256,
            json,
        } => cmd_doctor(
            &catalog,
            weights_root.as_deref(),
            data_root.as_deref(),
            bundle.as_deref(),
            engine.as_deref(),
            tokenizer.as_deref(),
            verify_sha256,
            json,
        ),
        Commands::Install {
            catalog,
            bundle,
            mirror,
            dir,
            weights_root,
            dry_run,
            json,
        } => {
            cmd_install(
                &catalog,
                bundle.as_deref(),
                mirror,
                dir.as_deref(),
                weights_root.as_deref(),
                dry_run,
                json,
            )
            .await
        }
        Commands::Serve {
            dir,
            catalog,
            manifest,
            engine,
            weights_root,
            tokenizer,
            tokenizer_config,
            preset,
            runtime_dir,
            server_bin,
            device_id,
            ctx,
            allow_sampling,
            greedy_lock,
            default_thinking,
            request_timeout,
            cors_allow_all,
            no_draft,
            no_prewarm,
            host,
            port,
            health_timeout_sec,
        } => {
            cmd_serve(
                dir.as_deref(),
                catalog.as_deref(),
                manifest.as_deref(),
                engine.as_deref(),
                weights_root.as_deref(),
                tokenizer.as_deref(),
                tokenizer_config.as_deref(),
                preset.as_deref(),
                runtime_dir.as_deref(),
                server_bin.as_deref(),
                device_id,
                ctx,
                allow_sampling,
                greedy_lock,
                default_thinking.as_deref(),
                request_timeout,
                cors_allow_all,
                no_draft,
                no_prewarm,
                &host,
                port,
                health_timeout_sec,
            )
            .await
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_health_probe_host_maps_wildcards_for_windows_winsock() {
        assert_eq!(health_probe_host("0.0.0.0"), "127.0.0.1");
        assert_eq!(health_probe_host("::"), "[::1]");
        assert_eq!(health_probe_host("[::]"), "[::1]");
        assert_eq!(health_probe_host("127.0.0.1"), "127.0.0.1");
        assert_eq!(health_probe_host("::1"), "[::1]");
    }

    #[test]
    fn test_precheck_port_available_detects_occupied_port() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let port = listener.local_addr().unwrap().port();
        let err = precheck_port_available("127.0.0.1", port);
        assert!(err.is_err(), "occupied port must fail precheck");
        assert!(err.unwrap_err().to_string().contains("already in use"));
        drop(listener);
        precheck_port_available("127.0.0.1", port).expect("released port should pass precheck");
    }

    #[test]
    fn test_resolve_manifest_from_live_catalog_issues_1_and_2() {
        let catalog_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../bundles/catalog.json");
        let catalog = Catalog::load(&catalog_path).expect("load live catalog.json");

        let make_report = |vid: u32, did: u32, desc: &str, uma_gib: f64, shared_gib: f64, ram_gib: f64, os_ram_gib: f64| -> ProbeReport {
            let uma_b = (uma_gib * 1024.0 * 1024.0 * 1024.0).round() as u64;
            let shared_b = (shared_gib * 1024.0 * 1024.0 * 1024.0).round() as u64;
            let os = quma_core::OsInfo {
                major: 10,
                minor: 0,
                build_number: 26_300,
                ubr: 0,
                display_version: "26H2".into(),
                edition_id: "Professional".into(),
                is_windows_11: true,
                arch: "x64".into(),
            };
            let memory = quma_core::MemoryInfo {
                installed_physical_ram_bytes: (ram_gib * 1024.0 * 1024.0 * 1024.0).round() as u64,
                installed_physical_ram_gib: ram_gib,
                os_visible_ram_bytes: (os_ram_gib * 1024.0 * 1024.0 * 1024.0).round() as u64,
                os_visible_ram_gib: os_ram_gib,
                os_available_ram_bytes: 8 * 1024 * 1024 * 1024,
                os_available_ram_gib: 8.0,
                estimated_uma_carveout_gib: (ram_gib - os_ram_gib).max(0.0),
            };
            let ok_dll = quma_core::DllProbeInfo {
                present: true,
                size_bytes: 1024,
                version: "1.0.0.0".into(),
            };
            let rt = quma_core::SystemRuntimeInfo {
                system_hip7_ready: true,
                vcredist_ready: true,
                amdhip64_7_dll: ok_dll.clone(),
                rocm_kpack_dll: ok_dll.clone(),
                amd_comgr_3_dll: ok_dll.clone(),
                amdhip64_6_dll: ok_dll,
            };
            let gpus = vec![quma_core::GpuAdapterInfo {
                index: 0,
                description: desc.into(),
                vendor_id: format!("0x{:04X}", vid),
                vendor_name: probe::vendor_name(vid).into(),
                device_id: format!("0x{:04X}", did),
                subsys_id: "0x00000000".into(),
                revision: 0,
                is_software: false,
                dedicated_video_memory_bytes: uma_b,
                dedicated_video_memory_gib: probe::bytes_to_gib(uma_b),
                dedicated_system_memory_bytes: 0,
                shared_system_memory_bytes: shared_b,
                shared_system_memory_gib: probe::bytes_to_gib(shared_b),
                combined_gpu_budget_gib: probe::bytes_to_gib(uma_b + shared_b),
                quma_arch: probe::classify_gpu_with_description(vid, did, desc),
            }];
            let preflight = probe::evaluate_preflight(&os, &memory, None, &rt, &gpus);
            ProbeReport {
                probe_version: probe::PROBE_VERSION.into(),
                os,
                memory,
                system_runtime: rt,
                gpus,
                storage: None,
                preflight,
            }
        };

        // 1. Issue #1/#2 exact machine: 0x1002:0x1900, 32G RAM, 3.91G UMA + 13.90G Shared = 17.81G
        let r1 = make_report(0x1002, 0x1900, "AMD Radeon 780M Graphics", 3.91, 13.90, 32.0, 27.81);
        assert_eq!(r1.preflight.status, "READY");
        let (prof1, bundle1, mpath1, diag1) =
            resolve_manifest_from_catalog(&catalog_path, &catalog, &r1, None).unwrap();
        assert_eq!(prof1.as_deref(), Some("amd-rdna3-35-apu-16g-combined"));
        assert_eq!(bundle1.as_deref(), Some("qwen4-35b-a3b-gfx11-q8df2"));
        assert!(mpath1.as_deref().map(|p| p.is_file()).unwrap_or(false));
        assert!(diag1.is_none());

        // 2. 32G / 512M Auto UMA (16.06 GiB combined) -> resolves supported + local manifest
        let r2 = make_report(0x1002, 0x1900, "AMD Radeon 780M Graphics", 0.41, 15.65, 32.0, 31.31);
        assert_eq!(r2.preflight.status, "READY");
        let (_, bundle2, mpath2, diag2) =
            resolve_manifest_from_catalog(&catalog_path, &catalog, &r2, None).unwrap();
        assert_eq!(bundle2.as_deref(), Some("qwen4-35b-a3b-gfx11-q8df2"));
        assert!(mpath2.as_deref().map(|p| p.is_file()).unwrap_or(false));
        assert!(diag2.is_none());

        // 3. Unlisted OEM 0x1002:0x19FF matched via Radeon 780M name fallback -> resolves supported
        let r3 = make_report(0x1002, 0x19FF, "AMD Radeon 780M Graphics", 7.91, 3.83, 16.0, 7.66);
        assert_eq!(r3.preflight.status, "READY");
        let (prof3, bundle3, mpath3, diag3) =
            resolve_manifest_from_catalog(&catalog_path, &catalog, &r3, None).unwrap();
        assert_eq!(prof3.as_deref(), Some("amd-rdna3-35-apu-11g-combined"));
        assert_eq!(bundle3.as_deref(), Some("qwen4-35b-a3b-gfx11-q8df2"));
        assert!(mpath3.as_deref().map(|p| p.is_file()).unwrap_or(false));
        assert!(diag3.is_none());

        // 4. 16G / 6G UMA (10.74 GiB combined) -> blocked with UMA_TOO_LOW
        let r4 = make_report(0x1002, 0x1900, "AMD Radeon 780M Graphics", 5.91, 4.83, 16.0, 9.66);
        assert_eq!(r4.preflight.status, "WARN_LOW_GPU_MEM");
        let (_, _, _, diag4) =
            resolve_manifest_from_catalog(&catalog_path, &catalog, &r4, None).unwrap();
        assert_eq!(diag4.as_deref(), Some("UMA_TOO_LOW"));

        // 5. Krackan Point 2e (0x1002:0x1902, gfx1153) -> blocked with GPU_UNSUPPORTED_PLANNED
        let r5 = make_report(0x1002, 0x1902, "AMD Radeon 820M Graphics", 3.91, 13.90, 32.0, 27.81);
        assert_eq!(r5.preflight.status, "COMING_SOON_GPU");
        let (_, _, _, diag5) =
            resolve_manifest_from_catalog(&catalog_path, &catalog, &r5, None).unwrap();
        assert_eq!(diag5.as_deref(), Some("GPU_UNSUPPORTED_PLANNED"));

        // 6. Radeon 610M (0x1002:0x164E, gfx1036, 32G / 512M UMA = 16.06 GiB) -> resolves supported
        let r6 = make_report(0x1002, 0x164E, "AMD Radeon(TM) 610M", 0.50, 15.56, 32.0, 31.22);
        assert_eq!(r6.preflight.status, "READY");
        let (prof6, bundle6, mpath6, diag6) =
            resolve_manifest_from_catalog(&catalog_path, &catalog, &r6, None).unwrap();
        assert_eq!(prof6.as_deref(), Some("amd-rdna3-35-apu-16g-combined"));
        assert_eq!(bundle6.as_deref(), Some("qwen4-35b-a3b-gfx11-q8df2"));
        assert!(mpath6.as_deref().map(|p| p.is_file()).unwrap_or(false));
        assert!(diag6.is_none());
    }

    #[test]
    fn test_serve_vram_guardrail_flags_64k_on_16g_and_passes_on_32g() {
        // 16G/8G UMA (11.74 GiB combined -> 10.87 GiB HIP budget)
        let (est_2k, avail_16g, _, warn_2k) = check_serve_vram_guardrail(11.74, 2048, true, false);
        assert!(!warn_2k, "2K must fit 16G/8G UMA (est={est_2k}, avail={avail_16g})");

        let (est_64k, _, safe_16g, warn_64k) =
            check_serve_vram_guardrail(11.74, 65_536, true, false);
        assert!(warn_64k, "64K must trigger VRAM guardrail on 16G/8G UMA (est={est_64k})");
        assert!(safe_16g >= 16_384 && safe_16g <= 32_768);

        // 32G/4G UMA (17.81 GiB combined -> 16.94 GiB HIP budget) passes even 256K
        let (est_256k, _, safe_32g, warn_256k) =
            check_serve_vram_guardrail(17.81, 262_144, true, false);
        assert!(!warn_256k, "256K must fit 32G/4G UMA (est={est_256k})");
        assert_eq!(safe_32g, 262_144);
    }

    #[test]
    fn test_serve_cli_accepts_allow_sampling_and_greedy_lock() {
        let cli_legacy = Cli::parse_from(["quma", "serve", "--allow-sampling"]);
        match cli_legacy.command {
            Commands::Serve { allow_sampling, greedy_lock, .. } => {
                assert!(allow_sampling);
                assert!(!greedy_lock);
            }
            _ => panic!("expected Serve"),
        }

        let cli_locked = Cli::parse_from(["quma", "serve", "--greedy-lock"]);
        match cli_locked.command {
            Commands::Serve { allow_sampling, greedy_lock, .. } => {
                assert!(!allow_sampling);
                assert!(greedy_lock);
            }
            _ => panic!("expected Serve"),
        }
    }
}
