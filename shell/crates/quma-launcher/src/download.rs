// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2026 ZenonChen
//
// ModelScope vs Hugging Face mirror speed racer, hardened content-addressed
// SHA-256 blob store installer, Zip-Slip-safe runtime extractor, Windows atomic
// MoveFileExW replace, and 16 MiB chunked HTTP Range resumable downloader.

use anyhow::{anyhow, bail, Context, Result};
use futures_util::StreamExt;
use quma_core::blob::is_valid_sha256_hex;
use quma_core::{sha256_file, BlobStore, BundleManifest, MirrorSpec};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, Instant};

pub const CHUNK_SIZE_BYTES: u64 = 16 * 1024 * 1024; // 16 MiB resumable chunks
pub const MIRROR_PROBE_RANGE_BYTES: u64 = 256 * 1024; // 256 KiB latency/throughput probe
pub const MAX_CHUNK_RETRIES: usize = 3;
pub const DISK_STAGING_MARGIN_BYTES: u64 = 1024 * 1024 * 1024; // 1 GiB headroom
pub const VCREDIST_URL: &str = "https://aka.ms/vs/17/release/vc_redist.x64.exe";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum MirrorPreference {
    Auto,
    #[value(name = "modelscope")]
    ModelScope,
    #[value(name = "hf")]
    Hf,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloadSpec {
    pub role: String,
    pub filename: String,
    pub repo_relpath: Option<String>,
    pub size_bytes: u64,
    pub sha256: String,
    pub mirrors: Vec<MirrorSpec>,
    pub is_runtime_fallback: bool,
    pub is_vcredist: bool,
    pub optional: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanAction {
    SkipSystemRuntimeReady,
    SkipVcredistReady,
    ManualVcredistRequired,
    SkipAlreadyVerified,
    SkipLocalWeightsPresent,
    SkipOptional,
    Download,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlannedItem {
    pub role: String,
    pub filename: String,
    pub size_bytes: u64,
    pub sha256: String,
    pub action: PlanAction,
    pub destination: PathBuf,
    pub ordered_mirrors: Vec<MirrorSpec>,
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InstallPlan {
    pub data_root: PathBuf,
    pub mirror_preference: MirrorPreference,
    pub system_hip7_ready: bool,
    pub vcredist_ready: bool,
    pub total_required_bytes: u64,
    pub bytes_to_download: u64,
    pub bytes_reused_or_skipped: u64,
    pub runtime_bytes_saved: u64,
    pub items: Vec<PlannedItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MirrorProbeResult {
    pub name: String,
    pub region: String,
    pub url: String,
    pub ok: bool,
    pub latency_ms: u64,
    pub throughput_mbps: f64,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PartDownloadState {
    total_bytes: u64,
    chunk_size: u64,
    etag: Option<String>,
    url: String,
    completed_chunks: BTreeSet<u64>,
}

/// Rejects path separators, traversal segments, drive prefixes, control characters,
/// and Windows reserved device names (`CON`, `NUL`, `PRN`, `AUX`, `COM1..9`, `LPT1..9`).
pub fn validate_safe_basename(name: &str) -> Result<&str> {
    if name.is_empty() || name == "." || name == ".." {
        bail!("invalid filename '{}': empty or dot segment", name);
    }
    if name.contains('/')
        || name.contains('\\')
        || name.contains(':')
        || name.bytes().any(|b| b < 0x20)
    {
        bail!(
            "invalid filename '{}': path separators, drive letters, or control chars forbidden",
            name
        );
    }
    if name.ends_with('.') || name.ends_with(' ') || name.starts_with(' ') {
        bail!("invalid filename '{}': leading/trailing space or trailing dot", name);
    }
    let stem = name.split('.').next().unwrap_or(name).to_ascii_uppercase();
    let reserved = matches!(
        stem.as_str(),
        "CON"
            | "PRN"
            | "AUX"
            | "NUL"
            | "COM1"
            | "COM2"
            | "COM3"
            | "COM4"
            | "COM5"
            | "COM6"
            | "COM7"
            | "COM8"
            | "COM9"
            | "LPT1"
            | "LPT2"
            | "LPT3"
            | "LPT4"
            | "LPT5"
            | "LPT6"
            | "LPT7"
            | "LPT8"
            | "LPT9"
    );
    if reserved {
        bail!("invalid filename '{}': reserved Windows device name", name);
    }
    Ok(name)
}

/// Joins `rel` safely under `base`, rejecting absolute paths, drive prefixes, UNC paths,
/// and any `..` traversal deeper than `max_parent_hops` (0 forbids all `..`).
pub fn safe_join_under(base: &Path, rel: &str, max_parent_hops: usize) -> Result<PathBuf> {
    if rel.is_empty() || rel.bytes().any(|b| b == 0 || b < 0x20) {
        bail!("invalid relative path '{}'", rel);
    }
    if rel.starts_with('/') || rel.starts_with('\\') || rel.contains(':') {
        bail!("absolute or drive-prefixed path rejected: '{}'", rel);
    }

    let mut depth: isize = 0;
    let mut min_depth: isize = 0;
    let mut parts: Vec<Component<'_>> = Vec::new();
    for comp in Path::new(rel).components() {
        match comp {
            Component::Normal(seg) => {
                let s = seg
                    .to_str()
                    .ok_or_else(|| anyhow!("non-UTF-8 path segment in '{}'", rel))?;
                validate_safe_basename(s)?;
                depth += 1;
                parts.push(comp);
            }
            Component::CurDir => {}
            Component::ParentDir => {
                depth -= 1;
                if depth < min_depth {
                    min_depth = depth;
                }
                if (-min_depth) as usize > max_parent_hops {
                    bail!("path traversal rejected in '{}'", rel);
                }
                parts.push(comp);
            }
            Component::RootDir | Component::Prefix(_) => {
                bail!("rooted/prefixed path rejected: '{}'", rel);
            }
        }
    }

    if parts.is_empty() {
        bail!("empty normalized path from '{}'", rel);
    }

    let mut out = base.to_path_buf();
    for p in parts {
        match p {
            Component::ParentDir => {
                if !out.pop() {
                    bail!("path traversal escaped root in '{}'", rel);
                }
            }
            Component::Normal(seg) => out.push(seg),
            _ => {}
        }
    }
    Ok(out)
}

/// Atomically replaces `dst` with `src` on Windows using
/// `MoveFileExW(MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)` with retry on
/// transient Defender/AV sharing locks (`ERROR_SHARING_VIOLATION` / `ERROR_ACCESS_DENIED`).
pub fn atomic_replace_file(src: &Path, dst: &Path) -> Result<()> {
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)?;
    }

    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::Storage::FileSystem::{
            MoveFileExW, MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH,
        };

        let src_w: Vec<u16> = src.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        let dst_w: Vec<u16> = dst.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        let flags = MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH;

        let mut last_err = io::Error::other("MoveFileExW did not run");
        for attempt in 0..5u32 {
            let ok = unsafe { MoveFileExW(src_w.as_ptr(), dst_w.as_ptr(), flags) };
            if ok != 0 {
                return Ok(());
            }
            last_err = io::Error::last_os_error();
            let raw = last_err.raw_os_error().unwrap_or(0);
            if raw == 32 || raw == 5 {
                // ERROR_SHARING_VIOLATION (32) or transient AV ERROR_ACCESS_DENIED (5)
                std::thread::sleep(Duration::from_millis(50 * (attempt as u64 + 1)));
                continue;
            }
            break;
        }
        Err(last_err).with_context(|| {
            format!(
                "MoveFileExW('{}' -> '{}') failed",
                src.display(),
                dst.display()
            )
        })
    }

    #[cfg(not(windows))]
    {
        fs::rename(src, dst)
            .with_context(|| format!("rename '{}' -> '{}'", src.display(), dst.display()))
    }
}

/// Atomically writes `data` to `path` via a sibling `.tmp` file + `atomic_replace_file`.
pub fn atomic_write_bytes(path: &Path, data: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut tmp_os = path.as_os_str().to_os_string();
    tmp_os.push(format!(".{}.tmp", std::process::id()));
    let tmp_path = PathBuf::from(tmp_os);
    {
        let mut f = File::create(&tmp_path)
            .with_context(|| format!("create temp file '{}'", tmp_path.display()))?;
        f.write_all(data)?;
        f.sync_all()?;
    }
    atomic_replace_file(&tmp_path, path)
}

/// Materializes `quma_engine.dll` from an extensionless SHA-256 blob into
/// `<data_root>\engines\<bundle_id>\<version>\<dll_filename>` so Windows `LoadLibraryExW`
/// receives a real `.dll` extension (preventing `ERROR_MOD_NOT_FOUND 126`).
pub fn materialize_engine_dll(
    src_path: &Path,
    data_root: &Path,
    bundle_id: &str,
    version: &str,
    dll_filename: &str,
) -> Result<PathBuf> {
    let safe_bundle = validate_safe_basename(bundle_id)?;
    let safe_ver = validate_safe_basename(version)?;
    let safe_dll = validate_safe_basename(dll_filename)?;
    if !safe_dll.to_ascii_lowercase().ends_with(".dll") {
        bail!("engine filename '{}' must end with .dll", safe_dll);
    }

    let store = BlobStore::new(data_root);
    let dest = store.engine_dll_path(safe_bundle, safe_ver, safe_dll)?;
    let dest_dir = dest
        .parent()
        .ok_or_else(|| anyhow!("invalid materialized engine path"))?;
    fs::create_dir_all(dest_dir)?;

    // If source is already the exact same file path, nothing to do.
    if let (Ok(a), Ok(b)) = (fs::canonicalize(src_path), fs::canonicalize(&dest)) {
        if a == b {
            return Ok(dest);
        }
    }

    // Try NTFS hard link via temp name + atomic replace (0 extra bytes), fallback to copy.
    let tmp = dest_dir.join(format!("{}.{}.tmp", safe_dll, std::process::id()));
    let _ = fs::remove_file(&tmp);
    if fs::hard_link(src_path, &tmp).is_err() {
        fs::copy(src_path, &tmp).with_context(|| {
            format!(
                "failed to copy engine DLL '{}' -> '{}'",
                src_path.display(),
                tmp.display()
            )
        })?;
    }
    atomic_replace_file(&tmp, &dest)?;
    Ok(dest)
}

/// Safely extracts a ZIP archive into `dest_dir`, rejecting Zip-Slip (`..`), absolute/rooted
/// paths, drive letters, reserved device names, and symlinks.
pub fn extract_zip_safely(zip_path: &Path, dest_dir: &Path) -> Result<Vec<PathBuf>> {
    let file = File::open(zip_path)
        .with_context(|| format!("open runtime archive '{}'", zip_path.display()))?;
    let mut archive = zip::ZipArchive::new(file)
        .with_context(|| format!("parse ZIP archive '{}'", zip_path.display()))?;
    fs::create_dir_all(dest_dir)?;

    let mut extracted = Vec::new();
    for idx in 0..archive.len() {
        let mut entry = archive.by_index(idx)?;
        let raw_name = entry.name().to_string();

        // Reject symlinks (POSIX S_IFLNK = 0o120000)
        if let Some(mode) = entry.unix_mode() {
            if (mode & 0o170000) == 0o120000 {
                bail!("refusing to extract symlink entry '{}' from ZIP", raw_name);
            }
        }

        // Reject Zip Slip via BOTH zip crate's enclosed_name() AND strict Windows path checks
        if entry.enclosed_name().is_none() {
            bail!("Zip-Slip path traversal rejected in archive entry '{}'", raw_name);
        }
        let cleaned = raw_name.trim_end_matches(['/', '\\']);
        if cleaned.is_empty() {
            continue;
        }
        let target = safe_join_under(dest_dir, cleaned, 0)
            .with_context(|| format!("unsafe ZIP entry '{}'", raw_name))?;

        if entry.is_dir() {
            fs::create_dir_all(&target)?;
            continue;
        }

        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = target.with_extension(format!("extract.{}.tmp", std::process::id()));
        {
            let mut out = File::create(&tmp)?;
            io::copy(&mut entry, &mut out)?;
            out.sync_all()?;
        }
        atomic_replace_file(&tmp, &target)?;
        extracted.push(target);
    }

    Ok(extracted)
}

/// Extracts all downloadable component specs from a `BundleManifest`.
pub fn specs_from_manifest(manifest: &BundleManifest) -> Vec<DownloadSpec> {
    let mut specs = Vec::new();

    // 1. Engine DLL (~2.57 MiB, independently hot-updatable)
    for f in &manifest.components.engine.files {
        specs.push(DownloadSpec {
            role: f.role.clone(),
            filename: f.filename.clone(),
            repo_relpath: f.repo_relpath.clone(),
            size_bytes: f.size_bytes,
            sha256: f.sha256.clone(),
            mirrors: f.mirrors.clone(),
            is_runtime_fallback: false,
            is_vcredist: false,
            optional: !f.required,
        });
    }

    // 2. Runtime fallback archive (0 MiB when System32 WHQL HIP 7 is ready!)
    if let Some(archive) = &manifest.components.runtime.fallback_archive {
        let size = archive
            .size_bytes
            .filter(|&s| s > 0)
            .or_else(|| {
                (archive.compressed_size_bytes_approx > 0)
                    .then_some(archive.compressed_size_bytes_approx)
            })
            .unwrap_or(archive.uncompressed_total_bytes);
        specs.push(DownloadSpec {
            role: "runtime_fallback_archive".into(),
            filename: archive.archive_filename.clone(),
            repo_relpath: None,
            size_bytes: size,
            sha256: archive.sha256.clone().unwrap_or_default(),
            mirrors: archive.mirrors.clone(),
            is_runtime_fallback: true,
            is_vcredist: false,
            optional: false,
        });
    }

    // VC++ CRT entries: may have empty `mirrors` because they are bundled inside `fallback_archive`
    // or installed via Microsoft's official `vc_redist.x64.exe`.
    for f in &manifest.components.runtime.files {
        let is_vc = f
            .required_when
            .as_deref()
            .map(|w| w.contains("vcredist_ready") && !w.contains("system_hip7_ready"))
            .unwrap_or(false)
            || f.role.starts_with("vcredist_");
        if is_vc {
            specs.push(DownloadSpec {
                role: f.role.clone(),
                filename: f.filename.clone(),
                repo_relpath: f.repo_relpath.clone(),
                size_bytes: f.size_bytes,
                sha256: f.sha256.clone(),
                mirrors: f.mirrors.clone(),
                is_runtime_fallback: false,
                is_vcredist: true,
                optional: false,
            });
        }
    }

    // 3. Architecture-specific target weights (.quma)
    for f in &manifest.components.weights.files {
        specs.push(DownloadSpec {
            role: f.role.clone(),
            filename: f.filename.clone(),
            repo_relpath: f.repo_relpath.clone(),
            size_bytes: f.size_bytes,
            sha256: f.sha256.clone(),
            mirrors: f.mirrors.clone(),
            is_runtime_fallback: false,
            is_vcredist: false,
            optional: !f.required,
        });
    }

    // 4. Shared deduplicated assets (PLE table, DFlash2 drafter, tiktoken.model, configs)
    for a in &manifest.components.shared_assets.assets {
        specs.push(DownloadSpec {
            role: a.role.clone(),
            filename: a.filename.clone(),
            repo_relpath: a.repo_relpath.clone(),
            size_bytes: a.size_bytes,
            sha256: a.sha256.clone(),
            mirrors: a.mirrors.clone(),
            is_runtime_fallback: false,
            is_vcredist: false,
            optional: !a.required,
        });
    }

    specs
}

pub fn destination_for(store: &BlobStore, sha256: &str, filename: &str) -> Result<PathBuf> {
    if let Ok(p) = store.blob_path(sha256) {
        return Ok(p);
    }
    let safe_name = validate_safe_basename(filename)?;
    Ok(store.root().join("blobs").join("unpinned").join(safe_name))
}

/// Orders mirrors according to user preference or a winning mirror name from `race_mirrors`.
pub fn order_mirrors(
    mirrors: &[MirrorSpec],
    pref: MirrorPreference,
    preferred_name: Option<&str>,
) -> Vec<MirrorSpec> {
    let mut out = mirrors.to_vec();
    out.sort_by_key(|m| {
        let name = m.name.to_ascii_lowercase();
        let region = m.region.to_ascii_lowercase();
        if let Some(win) = preferred_name {
            if name == win.to_ascii_lowercase() {
                return 0u8;
            }
        }
        match pref {
            MirrorPreference::ModelScope => {
                if name.contains("modelscope") || region == "cn" {
                    1
                } else {
                    2
                }
            }
            MirrorPreference::Hf => {
                if name.contains("hugging") || name == "hf" || name.contains("github") {
                    1
                } else {
                    2
                }
            }
            MirrorPreference::Auto => {
                if name.contains("modelscope") {
                    1
                } else if name.contains("hugging") || name.contains("github") {
                    2
                } else {
                    3
                }
            }
        }
    });
    out
}

/// Builds a deterministic, offline-testable `InstallPlan` without touching the network.
#[allow(clippy::too_many_arguments)]
pub fn build_install_plan(
    specs: &[DownloadSpec],
    store: &BlobStore,
    local_weights_root: Option<&Path>,
    system_hip7_ready: bool,
    vcredist_ready: bool,
    mirror_pref: MirrorPreference,
    preferred_mirror_name: Option<&str>,
    verify_existing_hash: bool,
) -> Result<InstallPlan> {
    let mut items = Vec::with_capacity(specs.len());
    let mut total_required_bytes = 0u64;
    let mut bytes_to_download = 0u64;
    let mut bytes_reused_or_skipped = 0u64;
    let mut runtime_bytes_saved = 0u64;

    for spec in specs {
        let dest = destination_for(store, &spec.sha256, &spec.filename)?;
        let ordered = order_mirrors(&spec.mirrors, mirror_pref, preferred_mirror_name);

        if spec.is_runtime_fallback && system_hip7_ready {
            runtime_bytes_saved = runtime_bytes_saved.saturating_add(spec.size_bytes);
            items.push(PlannedItem {
                role: spec.role.clone(),
                filename: spec.filename.clone(),
                size_bytes: spec.size_bytes,
                sha256: spec.sha256.clone(),
                action: PlanAction::SkipSystemRuntimeReady,
                destination: dest,
                ordered_mirrors: ordered,
                note: "System32 WHQL Adrenalin HIP 7 runtime ready (0 MiB download)".into(),
            });
            continue;
        }

        if spec.is_vcredist {
            if vcredist_ready {
                runtime_bytes_saved = runtime_bytes_saved.saturating_add(spec.size_bytes);
                items.push(PlannedItem {
                    role: spec.role.clone(),
                    filename: spec.filename.clone(),
                    size_bytes: spec.size_bytes,
                    sha256: spec.sha256.clone(),
                    action: PlanAction::SkipVcredistReady,
                    destination: dest,
                    ordered_mirrors: ordered,
                    note: "VC++ 2015-2022 Redistributable already present in System32".into(),
                });
                continue;
            } else if ordered.is_empty() {
                // P0-1: Never bail install on mirrorless VC++ entries — surface clear guidance
                // (also extracted automatically if fallback_archive includes them).
                items.push(PlannedItem {
                    role: spec.role.clone(),
                    filename: spec.filename.clone(),
                    size_bytes: spec.size_bytes,
                    sha256: spec.sha256.clone(),
                    action: PlanAction::ManualVcredistRequired,
                    destination: dest,
                    ordered_mirrors: ordered,
                    note: format!(
                        "VC++ CRT missing from System32; extracted from runtime ZIP if present, or install {}",
                        VCREDIST_URL
                    ),
                });
                continue;
            }
        }

        if spec.optional {
            items.push(PlannedItem {
                role: spec.role.clone(),
                filename: spec.filename.clone(),
                size_bytes: spec.size_bytes,
                sha256: spec.sha256.clone(),
                action: PlanAction::SkipOptional,
                destination: dest,
                ordered_mirrors: ordered,
                note: "Optional asset skipped by default".into(),
            });
            continue;
        }

        total_required_bytes = total_required_bytes.saturating_add(spec.size_bytes);

        // 1. Check content-addressed blob store
        if let Ok(meta) = fs::metadata(&dest) {
            let size_ok = spec.size_bytes == 0 || meta.len() == spec.size_bytes;
            let hash_ok = if verify_existing_hash && is_valid_sha256_hex(&spec.sha256) {
                sha256_file(&dest)
                    .map(|h| h.eq_ignore_ascii_case(&spec.sha256))
                    .unwrap_or(false)
            } else {
                true
            };
            if size_ok && hash_ok {
                bytes_reused_or_skipped = bytes_reused_or_skipped.saturating_add(spec.size_bytes);
                items.push(PlannedItem {
                    role: spec.role.clone(),
                    filename: spec.filename.clone(),
                    size_bytes: spec.size_bytes,
                    sha256: spec.sha256.clone(),
                    action: PlanAction::SkipAlreadyVerified,
                    destination: dest,
                    ordered_mirrors: ordered,
                    note: "Already verified in content-addressed blob store".into(),
                });
                continue;
            }
        }

        // 2. Check optional local weights directory (pre-downloaded repo layout)
        if let Some(rel) = spec.repo_relpath.as_deref() {
            // Validate repo_relpath before resolving against local_weights_root
            let _ = safe_join_under(Path::new("."), rel, 0)?;
        }
        if let Some(resolved_local) = store.resolve_asset(
            &spec.sha256,
            spec.repo_relpath.as_deref(),
            &spec.filename,
            local_weights_root,
        ) {
            if let Ok(meta) = fs::metadata(&resolved_local) {
                if spec.size_bytes == 0 || meta.len() == spec.size_bytes {
                    bytes_reused_or_skipped =
                        bytes_reused_or_skipped.saturating_add(spec.size_bytes);
                    items.push(PlannedItem {
                        role: spec.role.clone(),
                        filename: spec.filename.clone(),
                        size_bytes: spec.size_bytes,
                        sha256: spec.sha256.clone(),
                        action: PlanAction::SkipLocalWeightsPresent,
                        destination: resolved_local,
                        ordered_mirrors: ordered,
                        note: "Already present in local weights directory".into(),
                    });
                    continue;
                }
            }
        }

        bytes_to_download = bytes_to_download.saturating_add(spec.size_bytes);
        items.push(PlannedItem {
            role: spec.role.clone(),
            filename: spec.filename.clone(),
            size_bytes: spec.size_bytes,
            sha256: spec.sha256.clone(),
            action: PlanAction::Download,
            destination: dest,
            ordered_mirrors: ordered,
            note: "Scheduled for chunked resumable download".into(),
        });
    }

    Ok(InstallPlan {
        data_root: store.root().to_path_buf(),
        mirror_preference: mirror_pref,
        system_hip7_ready,
        vcredist_ready,
        total_required_bytes,
        bytes_to_download,
        bytes_reused_or_skipped,
        runtime_bytes_saved,
        items,
    })
}

/// Races candidate mirrors with concurrent 256 KiB HTTP Range GET probes (3s connect / 5s total).
pub async fn race_mirrors(candidates: &[MirrorSpec]) -> Vec<MirrorProbeResult> {
    let client = match reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(3))
        .timeout(Duration::from_secs(5))
        .user_agent(concat!("Quma-Launcher/", env!("CARGO_PKG_VERSION")))
        .build()
    {
        Ok(c) => c,
        Err(e) => {
            return candidates
                .iter()
                .map(|m| MirrorProbeResult {
                    name: m.name.clone(),
                    region: m.region.clone(),
                    url: m.url.clone(),
                    ok: false,
                    latency_ms: u64::MAX,
                    throughput_mbps: 0.0,
                    error: Some(e.to_string()),
                })
                .collect();
        }
    };

    let mut handles = Vec::with_capacity(candidates.len());
    for m in candidates {
        let client = client.clone();
        let m = m.clone();
        handles.push(tokio::spawn(async move {
            let start = Instant::now();
            let range_hdr = format!("bytes=0-{}", MIRROR_PROBE_RANGE_BYTES - 1);
            let resp = client.get(&m.url).header("Range", range_hdr).send().await;
            match resp {
                Ok(r) if r.status().is_success() || r.status().as_u16() == 206 => {
                    if is_html_content_type(&r) {
                        return MirrorProbeResult {
                            name: m.name,
                            region: m.region,
                            url: m.url,
                            ok: false,
                            latency_ms: start.elapsed().as_millis() as u64,
                            throughput_mbps: 0.0,
                            error: Some("unexpected text/html response".into()),
                        };
                    }
                    let mut stream = r.bytes_stream();
                    let mut got: u64 = 0;
                    while let Some(chunk) = stream.next().await {
                        match chunk {
                            Ok(b) => {
                                got += b.len() as u64;
                                if got >= MIRROR_PROBE_RANGE_BYTES {
                                    break;
                                }
                            }
                            Err(e) => {
                                return MirrorProbeResult {
                                    name: m.name,
                                    region: m.region,
                                    url: m.url,
                                    ok: false,
                                    latency_ms: start.elapsed().as_millis() as u64,
                                    throughput_mbps: 0.0,
                                    error: Some(e.to_string()),
                                };
                            }
                        }
                    }
                    let elapsed = start.elapsed().as_secs_f64().max(0.001);
                    let mbps = (got as f64 * 8.0) / (elapsed * 1_000_000.0);
                    MirrorProbeResult {
                        name: m.name,
                        region: m.region,
                        url: m.url,
                        ok: got > 0,
                        latency_ms: start.elapsed().as_millis() as u64,
                        throughput_mbps: (mbps * 100.0).round() / 100.0,
                        error: None,
                    }
                }
                Ok(r) => MirrorProbeResult {
                    name: m.name,
                    region: m.region,
                    url: m.url,
                    ok: false,
                    latency_ms: start.elapsed().as_millis() as u64,
                    throughput_mbps: 0.0,
                    error: Some(format!("HTTP {}", r.status())),
                },
                Err(e) => MirrorProbeResult {
                    name: m.name,
                    region: m.region,
                    url: m.url,
                    ok: false,
                    latency_ms: start.elapsed().as_millis() as u64,
                    throughput_mbps: 0.0,
                    error: Some(e.to_string()),
                },
            }
        }));
    }

    let mut results = Vec::with_capacity(handles.len());
    for h in handles {
        if let Ok(r) = h.await {
            results.push(r);
        }
    }
    results.sort_by(|a, b| {
        b.ok.cmp(&a.ok).then_with(|| {
            b.throughput_mbps
                .partial_cmp(&a.throughput_mbps)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
    });
    results
}

fn is_html_content_type(resp: &reqwest::Response) -> bool {
    resp.headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_ascii_lowercase().contains("text/html"))
        .unwrap_or(false)
}

/// Downloads a single planned item with 16 MiB HTTP Range resumption, ETag checks,
/// read timeouts, retries, SHA-256 verification, and Windows atomic MoveFileExW commit.
pub async fn execute_download_item(store: &BlobStore, item: &PlannedItem) -> Result<PathBuf> {
    if item.ordered_mirrors.is_empty() {
        bail!("no download mirrors configured for {}", item.filename);
    }
    validate_safe_basename(&item.filename)?;

    store.ensure_dirs()?;
    let key = if is_valid_sha256_hex(&item.sha256) {
        item.sha256.to_ascii_lowercase()
    } else {
        item.filename.clone()
    };
    let part_path = store.tmp_part_path(&key);
    let state_path = store.tmp_state_path(&key);
    if let Some(parent) = item.destination.parent() {
        fs::create_dir_all(parent)?;
    }

    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .read_timeout(Duration::from_secs(30))
        .user_agent(concat!("Quma-Launcher/", env!("CARGO_PKG_VERSION")))
        .build()?;

    let mut last_err: Option<anyhow::Error> = None;
    for mirror in &item.ordered_mirrors {
        eprintln!(
            "[quma] downloading {} ({:.2} MiB) from {} ({})",
            item.filename,
            item.size_bytes as f64 / (1024.0 * 1024.0),
            mirror.name,
            mirror.url
        );

        let res = if item.size_bytes > CHUNK_SIZE_BYTES {
            download_chunked_resumable(
                &client,
                &mirror.url,
                item.size_bytes,
                &part_path,
                &state_path,
            )
            .await
        } else {
            download_single_stream_with_retry(&client, &mirror.url, item.size_bytes, &part_path)
                .await
        };

        match res {
            Ok(()) => {
                if item.size_bytes > 0 {
                    let actual_len = fs::metadata(&part_path)?.len();
                    if actual_len != item.size_bytes {
                        last_err = Some(anyhow!(
                            "size mismatch for {}: expected {} B, got {} B",
                            item.filename,
                            item.size_bytes,
                            actual_len
                        ));
                        continue;
                    }
                }
                if is_valid_sha256_hex(&item.sha256) {
                    eprintln!("[quma] verifying SHA-256 for {} ...", item.filename);
                    let got_sha = sha256_file(&part_path)?;
                    if !got_sha.eq_ignore_ascii_case(&item.sha256) {
                        let _ = fs::remove_file(&state_path);
                        let _ = fs::remove_file(&part_path);
                        last_err = Some(anyhow!(
                            "SHA-256 mismatch for {}: expected {}, got {}",
                            item.filename,
                            item.sha256,
                            got_sha
                        ));
                        continue;
                    }
                }
                atomic_replace_file(&part_path, &item.destination)?;
                let _ = fs::remove_file(&state_path);
                return Ok(item.destination.clone());
            }
            Err(e) => {
                eprintln!("[quma] mirror {} failed: {}", mirror.name, e);
                last_err = Some(e);
            }
        }
    }

    Err(last_err.unwrap_or_else(|| anyhow!("all mirrors failed for {}", item.filename)))
}

async fn download_single_stream_with_retry(
    client: &reqwest::Client,
    url: &str,
    expected_bytes: u64,
    part_path: &Path,
) -> Result<()> {
    let mut last_err = None;
    for attempt in 0..MAX_CHUNK_RETRIES {
        match download_single_stream(client, url, expected_bytes, part_path).await {
            Ok(()) => return Ok(()),
            Err(e) => {
                last_err = Some(e);
                if attempt + 1 < MAX_CHUNK_RETRIES {
                    tokio::time::sleep(Duration::from_millis(500 * (attempt as u64 + 1))).await;
                }
            }
        }
    }
    Err(last_err.unwrap_or_else(|| anyhow!("download failed for {}", url)))
}

async fn download_single_stream(
    client: &reqwest::Client,
    url: &str,
    expected_bytes: u64,
    part_path: &Path,
) -> Result<()> {
    let resp = client.get(url).send().await?.error_for_status()?;
    if is_html_content_type(&resp) {
        bail!("refusing unexpected text/html response from {}", url);
    }
    if expected_bytes > 0 {
        if let Some(cl) = resp.content_length() {
            if cl != expected_bytes {
                bail!(
                    "Content-Length mismatch from {}: expected {}, got {}",
                    url,
                    expected_bytes,
                    cl
                );
            }
        }
    }
    let mut file = File::create(part_path)?;
    let mut written: u64 = 0;
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let data = chunk?;
        file.write_all(&data)?;
        written = written.saturating_add(data.len() as u64);
    }
    file.set_len(written)?;
    file.flush()?;
    Ok(())
}

async fn download_chunked_resumable(
    client: &reqwest::Client,
    url: &str,
    total_bytes: u64,
    part_path: &Path,
    state_path: &Path,
) -> Result<()> {
    let total_chunks = total_bytes.div_ceil(CHUNK_SIZE_BYTES);

    let mut state = fs::read_to_string(state_path)
        .ok()
        .and_then(|s| serde_json::from_str::<PartDownloadState>(&s).ok())
        .filter(|st| {
            st.total_bytes == total_bytes
                && st.chunk_size == CHUNK_SIZE_BYTES
                && part_path.exists()
        })
        .unwrap_or_else(|| PartDownloadState {
            total_bytes,
            chunk_size: CHUNK_SIZE_BYTES,
            etag: None,
            url: url.to_string(),
            completed_chunks: BTreeSet::new(),
        });

    let mut file = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .open(part_path)?;
    if file.metadata()?.len() != total_bytes {
        file.set_len(total_bytes)?;
        state.completed_chunks.clear();
        state.etag = None;
    }

    let mut restarted_for_etag = false;
    let mut chunk_idx: u64 = 0;
    while chunk_idx < total_chunks {
        if state.completed_chunks.contains(&chunk_idx) {
            chunk_idx += 1;
            continue;
        }
        let start = chunk_idx * CHUNK_SIZE_BYTES;
        let end = ((chunk_idx + 1) * CHUNK_SIZE_BYTES - 1).min(total_bytes - 1);
        let expected_chunk_len = (end - start + 1) as usize;
        let range_hdr = format!("bytes={}-{}", start, end);

        let mut chunk_ok = false;
        let mut restart_all = false;
        let mut last_chunk_err: Option<anyhow::Error> = None;

        for attempt in 0..MAX_CHUNK_RETRIES {
            let req = client.get(url).header("Range", &range_hdr);
            let resp_res = req.send().await.and_then(|r| r.error_for_status());
            let resp = match resp_res {
                Ok(r) => r,
                Err(e) => {
                    last_chunk_err = Some(e.into());
                    if attempt + 1 < MAX_CHUNK_RETRIES {
                        tokio::time::sleep(Duration::from_millis(500 * (attempt as u64 + 1)))
                            .await;
                    }
                    continue;
                }
            };

            if is_html_content_type(&resp) {
                bail!("refusing unexpected text/html response from {}", url);
            }

            let resp_etag = resp
                .headers()
                .get(reqwest::header::ETAG)
                .and_then(|v| v.to_str().ok())
                .map(|s| s.to_string());

            // P1-1: Verify ETag consistency across resumed chunks; restart from 0 if changed.
            if let (Some(prev), Some(curr)) = (&state.etag, &resp_etag) {
                if prev != curr {
                    if restarted_for_etag {
                        bail!("remote ETag changed repeatedly ({} -> {})", prev, curr);
                    }
                    eprintln!(
                        "[quma] remote ETag changed ({} -> {}); restarting download cleanly from chunk 0",
                        prev, curr
                    );
                    state.completed_chunks.clear();
                    state.etag = Some(curr.clone());
                    restarted_for_etag = true;
                    restart_all = true;
                    break;
                }
            } else if state.etag.is_none() {
                state.etag = resp_etag;
            }

            // P1-1: Handle servers ignoring Range (HTTP 200 OK) with Content-Length check + truncate.
            if resp.status().as_u16() == 200 {
                if let Some(cl) = resp.content_length() {
                    if cl != total_bytes {
                        bail!(
                            "HTTP 200 full-body Content-Length mismatch: expected {}, got {}",
                            total_bytes,
                            cl
                        );
                    }
                }
                file.seek(SeekFrom::Start(0))?;
                let mut written: u64 = 0;
                let mut stream = resp.bytes_stream();
                while let Some(piece) = stream.next().await {
                    let data = piece?;
                    file.write_all(&data)?;
                    written = written.saturating_add(data.len() as u64);
                }
                file.set_len(written)?;
                file.flush()?;
                if written != total_bytes {
                    bail!(
                        "HTTP 200 full-body short read ({} != {} bytes)",
                        written,
                        total_bytes
                    );
                }
                return Ok(());
            }

            if resp.status().as_u16() != 206 {
                bail!("expected HTTP 206 Partial Content, got {}", resp.status());
            }

            // Validate Content-Range when provided
            if let Some(cr) = resp
                .headers()
                .get(reqwest::header::CONTENT_RANGE)
                .and_then(|v| v.to_str().ok())
            {
                let expected_prefix = format!("bytes {}-{}/", start, end);
                if !cr.starts_with(&expected_prefix) {
                    bail!(
                        "Content-Range mismatch: expected prefix '{}', got '{}'",
                        expected_prefix,
                        cr
                    );
                }
            }

            file.seek(SeekFrom::Start(start))?;
            let mut written = 0usize;
            let mut stream = resp.bytes_stream();
            let mut stream_err = None;
            while let Some(piece) = stream.next().await {
                match piece {
                    Ok(data) => {
                        file.write_all(&data)?;
                        written += data.len();
                    }
                    Err(e) => {
                        stream_err = Some(e);
                        break;
                    }
                }
            }
            if let Some(e) = stream_err {
                last_chunk_err = Some(e.into());
                if attempt + 1 < MAX_CHUNK_RETRIES {
                    tokio::time::sleep(Duration::from_millis(500 * (attempt as u64 + 1))).await;
                }
                continue;
            }
            if written != expected_chunk_len {
                last_chunk_err = Some(anyhow!(
                    "short range chunk {} ({} != {} bytes)",
                    chunk_idx,
                    written,
                    expected_chunk_len
                ));
                if attempt + 1 < MAX_CHUNK_RETRIES {
                    tokio::time::sleep(Duration::from_millis(500 * (attempt as u64 + 1))).await;
                }
                continue;
            }

            chunk_ok = true;
            break;
        }

        if restart_all {
            chunk_idx = 0;
            continue;
        }
        if !chunk_ok {
            return Err(last_chunk_err
                .unwrap_or_else(|| anyhow!("chunk {} failed after retries", chunk_idx)));
        }

        state.completed_chunks.insert(chunk_idx);
        state.url = url.to_string();
        let state_json = serde_json::to_vec_pretty(&state)?;
        atomic_write_bytes(state_path, &state_json)?;

        if (chunk_idx + 1) % 8 == 0 || chunk_idx + 1 == total_chunks {
            eprintln!(
                "[quma]   chunk {}/{} ({:.1}%)",
                chunk_idx + 1,
                total_chunks,
                ((chunk_idx + 1) as f64 / total_chunks as f64) * 100.0
            );
        }
        chunk_idx += 1;
    }

    file.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use quma_core::sha256_bytes;
    use zip::write::SimpleFileOptions;

    fn repo_manifest_path() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../bundles/manifests/qwen4-35b-a3b-gfx11.json")
    }

    #[test]
    fn test_dry_run_plan_from_live_manifest_skips_runtime_when_system_hip7_ready() {
        let manifest = BundleManifest::load(repo_manifest_path()).expect("load live manifest");
        let specs = specs_from_manifest(&manifest);
        let tmp = std::env::temp_dir().join("quma_launcher_test_live_plan");
        let _ = fs::remove_dir_all(&tmp);
        let store = BlobStore::new(&tmp);

        let plan = build_install_plan(
            &specs,
            &store,
            None,
            true,
            true,
            MirrorPreference::ModelScope,
            None,
            false,
        )
        .expect("build plan");

        let rt = plan
            .items
            .iter()
            .find(|i| i.role == "runtime_fallback_archive")
            .expect("runtime fallback entry");
        assert_eq!(rt.action, PlanAction::SkipSystemRuntimeReady);
        assert!(is_valid_sha256_hex(&rt.sha256));
        assert!(plan.runtime_bytes_saved >= 49_000_000);
        // Accounting invariant: bytes_reused_or_skipped <= total_required_bytes
        assert!(plan.bytes_reused_or_skipped <= plan.total_required_bytes);

        let weight = plan
            .items
            .iter()
            .find(|i| i.role == "target_model")
            .expect("target model entry");
        assert_eq!(weight.action, PlanAction::Download);
        assert_eq!(weight.ordered_mirrors[0].name, "modelscope");
    }

    #[test]
    fn test_mirrorless_vcredist_marks_manual_instead_of_crashing_install() {
        let manifest = BundleManifest::load(repo_manifest_path()).expect("load live manifest");
        let specs = specs_from_manifest(&manifest);
        let tmp = std::env::temp_dir().join("quma_launcher_test_vcredist_manual");
        let _ = fs::remove_dir_all(&tmp);
        let store = BlobStore::new(&tmp);

        let plan = build_install_plan(
            &specs,
            &store,
            None,
            true,
            false, // virgin Win11 missing VC++ CRT
            MirrorPreference::Auto,
            None,
            false,
        )
        .expect("build plan");

        let vc_items: Vec<_> = plan
            .items
            .iter()
            .filter(|i| i.role.starts_with("vcredist_"))
            .collect();
        assert_eq!(vc_items.len(), 3);
        for item in vc_items {
            assert_eq!(item.action, PlanAction::ManualVcredistRequired);
        }
    }

    #[test]
    fn test_dry_run_plan_skips_verified_blob_and_respects_hf_mirror() {
        let tmp = std::env::temp_dir().join("quma_launcher_test_plan_cached");
        let _ = fs::remove_dir_all(&tmp);
        let store = BlobStore::new(&tmp);
        let payload = b"quma-blob-verification-payload";
        let sha = sha256_bytes(payload);
        let blob = store.blob_path(&sha).unwrap();
        fs::create_dir_all(blob.parent().unwrap()).unwrap();
        fs::write(&blob, payload).unwrap();

        let specs = vec![DownloadSpec {
            role: "tokenizer_vocab".into(),
            filename: "tiny.bin".into(),
            repo_relpath: None,
            size_bytes: payload.len() as u64,
            sha256: sha,
            mirrors: vec![
                MirrorSpec {
                    name: "modelscope".into(),
                    region: "cn".into(),
                    url: "https://example.cn/tiny.bin".into(),
                },
                MirrorSpec {
                    name: "huggingface".into(),
                    region: "global".into(),
                    url: "https://example.org/tiny.bin".into(),
                },
            ],
            is_runtime_fallback: false,
            is_vcredist: false,
            optional: false,
        }];

        let plan = build_install_plan(
            &specs,
            &store,
            None,
            false,
            false,
            MirrorPreference::Hf,
            None,
            true,
        )
        .expect("plan");
        assert_eq!(plan.items[0].action, PlanAction::SkipAlreadyVerified);
        assert_eq!(plan.items[0].ordered_mirrors[0].name, "huggingface");
        assert_eq!(plan.bytes_to_download, 0);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_path_traversal_and_reserved_names_rejected() {
        assert!(validate_safe_basename("quma_engine.dll").is_ok());
        assert!(validate_safe_basename("../evil.dll").is_err());
        assert!(validate_safe_basename("a\\b.dll").is_err());
        assert!(validate_safe_basename("C:evil.dll").is_err());
        assert!(validate_safe_basename("CON.dll").is_err());
        assert!(validate_safe_basename("NUL").is_err());

        let base = Path::new(r"D:\QumaData\bundles\manifests");
        assert!(safe_join_under(base, "sub/ok.json", 0).is_ok());
        assert!(safe_join_under(base, "../escape.json", 0).is_err());
        assert!(safe_join_under(base, r"C:\Windows\evil.dll", 1).is_err());
        assert!(safe_join_under(base, r"\\server\share\evil.dll", 1).is_err());
        assert!(safe_join_under(base, "../presets/qwen4.json", 1).is_ok());
        assert!(safe_join_under(base, "../../outside.json", 1).is_err());
    }

    #[test]
    fn test_materialize_engine_dll_preserves_dll_extension() {
        let tmp = std::env::temp_dir().join("quma_launcher_test_mat_dll");
        let _ = fs::remove_dir_all(&tmp);
        let store = BlobStore::new(&tmp);
        let payload = b"MZ-fake-pe-engine-dll-bytes";
        let sha = sha256_bytes(payload);
        let blob = store.blob_path(&sha).unwrap();
        fs::create_dir_all(blob.parent().unwrap()).unwrap();
        fs::write(&blob, payload).unwrap();

        let mat = materialize_engine_dll(
            &blob,
            &tmp,
            "qwen4-35b-a3b-gfx11-q8df2",
            "0.1.0",
            "quma_engine.dll",
        )
        .expect("materialize engine dll");
        assert_eq!(mat.file_name().unwrap(), "quma_engine.dll");
        assert_eq!(fs::read(&mat).unwrap(), payload);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_extract_zip_safely_extracts_valid_and_rejects_zip_slip() {
        let tmp = std::env::temp_dir().join("quma_launcher_test_zip");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        // 1. Valid runtime ZIP
        let good_zip = tmp.join("good.zip");
        {
            let f = File::create(&good_zip).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            zw.start_file("amdhip64_7.dll", SimpleFileOptions::default())
                .unwrap();
            zw.write_all(b"hip7-bytes").unwrap();
            zw.start_file("THIRD_PARTY_NOTICES.txt", SimpleFileOptions::default())
                .unwrap();
            zw.write_all(b"MIT + Apache-2.0").unwrap();
            zw.finish().unwrap();
        }
        let out_dir = tmp.join("extracted");
        let files = extract_zip_safely(&good_zip, &out_dir).expect("extract valid zip");
        assert_eq!(files.len(), 2);
        assert_eq!(fs::read(out_dir.join("amdhip64_7.dll")).unwrap(), b"hip7-bytes");

        // 2. Malicious Zip-Slip ZIP
        let bad_zip = tmp.join("evil.zip");
        {
            let f = File::create(&bad_zip).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            zw.start_file("../../pwned.dll", SimpleFileOptions::default())
                .unwrap();
            zw.write_all(b"evil").unwrap();
            zw.finish().unwrap();
        }
        let err = extract_zip_safely(&bad_zip, &tmp.join("evil_out"));
        assert!(err.is_err(), "Zip-Slip entry MUST be rejected");
        assert!(!tmp.join("pwned.dll").exists());

        let _ = fs::remove_dir_all(&tmp);
    }
}
