// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Serde schemas for Quma catalog, logical bundle manifests, locked presets,
//! and Win32 DXGI hardware preflight probe reports.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

// ============================================================================
// 1. Hardware Catalog (`bundles/catalog.json`)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Catalog {
    pub schema_version: String,
    pub catalog_revision: String,
    #[serde(default)]
    pub min_launcher_version: String,
    #[serde(default)]
    pub mirrors: HashMap<String, CatalogMirror>,
    pub host_requirements: HostRequirements,
    pub hardware_profiles: Vec<HardwareProfile>,
    #[serde(default)]
    pub preflight_diagnostics: HashMap<String, PreflightDiagnostic>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CatalogMirror {
    pub base_url: String,
    pub region: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HostRequirements {
    pub os: String,
    pub arch: String,
    pub os_min_build_recommended: u32,
    pub os_min_build_warn_floor: u32,
    pub os_hard_min_build: u32,
    #[serde(default)]
    pub notes: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub profile_id: String,
    pub status: String,
    pub priority: i32,
    pub family: String,
    #[serde(rename = "match")]
    pub matcher: HardwareMatch,
    #[serde(default)]
    pub diagnostic_code: Option<String>,
    #[serde(default)]
    pub recommended_bundles: Vec<RecommendedBundle>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareMatch {
    pub vendor_id: String,
    #[serde(default)]
    pub pci_device_ids: Vec<String>,
    #[serde(default)]
    pub gfx_arches: Vec<String>,
    #[serde(default)]
    pub pci_id_labels: HashMap<String, String>,
    #[serde(default)]
    pub min_uma_gib: Option<f64>,
    #[serde(default)]
    pub bios_target_uma_gib: Option<f64>,
    #[serde(default)]
    pub min_uma_bytes_effective: Option<u64>,
    #[serde(default)]
    pub max_uma_bytes_exclusive: Option<u64>,
    #[serde(default)]
    pub min_combined_gpu_mem_gib: Option<f64>,
    #[serde(default)]
    pub min_combined_gpu_mem_bytes: Option<u64>,
    #[serde(default)]
    pub max_combined_gpu_mem_bytes_exclusive: Option<u64>,
    #[serde(default)]
    pub min_physical_ram_gib: Option<f64>,
    #[serde(default)]
    pub recommended_physical_ram_gib: Option<f64>,
    #[serde(default)]
    pub min_os_visible_ram_gib: Option<f64>,
    #[serde(default)]
    pub min_disk_free_gib: Option<f64>,
    #[serde(default)]
    pub prefer_ssd_nvme: Option<bool>,
    #[serde(default)]
    pub os_min_build: Option<u32>,
    #[serde(default)]
    pub os_recommended_build: Option<u32>,
    #[serde(default)]
    pub min_amd_driver_version: Option<String>,
    #[serde(default)]
    pub memory_gate_mode: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecommendedBundle {
    pub bundle_id: String,
    pub role: String,
    pub display_name: String,
    #[serde(default)]
    pub manifest_path: Option<String>,
    #[serde(default)]
    pub manifest_url: Option<String>,
    #[serde(default)]
    pub hip_gpu_alloc_gib: Option<f64>,
    #[serde(default)]
    pub disk_footprint_gib: Option<f64>,
    #[serde(default)]
    pub notes: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreflightDiagnostic {
    pub severity: String,
    pub title_zh: String,
    pub title_en: String,
    pub message_zh: String,
    pub message_en: String,
    #[serde(default)]
    pub remediation_zh: Vec<String>,
    #[serde(default)]
    pub remediation_en: Vec<String>,
    #[serde(default)]
    pub docs_url: Option<String>,
}

impl Catalog {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        let text = fs::read_to_string(p)
            .with_context(|| format!("failed to read catalog JSON: {}", p.display()))?;
        serde_json::from_str(&text)
            .with_context(|| format!("failed to parse catalog JSON: {}", p.display()))
    }

    /// Match a probed GPU + combined GPU-accessible memory byte count against ordered `hardware_profiles`.
    pub fn match_gpu(
        &self,
        vendor_id: &str,
        device_id: &str,
        combined_gpu_bytes: u64,
    ) -> Option<&HardwareProfile> {
        self.match_gpu_with_memory(vendor_id, device_id, None, combined_gpu_bytes, combined_gpu_bytes)
    }

    /// Match a probed GPU against ordered `hardware_profiles` using PCI Device ID
    /// (or optional `gfx_arch` fallback for unlisted OEM SKUs) and combined GPU memory.
    pub fn match_gpu_with_arch(
        &self,
        vendor_id: &str,
        device_id: &str,
        gfx_arch: Option<&str>,
        combined_gpu_bytes: u64,
    ) -> Option<&HardwareProfile> {
        self.match_gpu_with_memory(
            vendor_id,
            device_id,
            gfx_arch,
            combined_gpu_bytes,
            combined_gpu_bytes,
        )
    }

    /// Match a probed GPU against ordered `hardware_profiles` using PCI Device ID (or `gfx_arch`
    /// fallback) plus both dedicated UMA and combined (dedicated + shared) GPU memory budgets.
    pub fn match_gpu_with_memory(
        &self,
        vendor_id: &str,
        device_id: &str,
        gfx_arch: Option<&str>,
        uma_bytes: u64,
        combined_gpu_bytes: u64,
    ) -> Option<&HardwareProfile> {
        let mut profiles: Vec<&HardwareProfile> = self.hardware_profiles.iter().collect();
        profiles.sort_by(|a, b| b.priority.cmp(&a.priority));

        for p in profiles {
            if !p.matcher.vendor_id.eq_ignore_ascii_case(vendor_id) {
                continue;
            }
            let pci_hit = !p.matcher.pci_device_ids.is_empty()
                && p.matcher
                    .pci_device_ids
                    .iter()
                    .any(|id| id.eq_ignore_ascii_case(device_id));
            let arch_hit = gfx_arch.map_or(false, |a| {
                p.matcher
                    .gfx_arches
                    .iter()
                    .any(|g| g.eq_ignore_ascii_case(a))
            });
            if !p.matcher.pci_device_ids.is_empty() && !pci_hit && !arch_hit {
                continue;
            }
            if let Some(min_comb) = p.matcher.min_combined_gpu_mem_bytes {
                if combined_gpu_bytes < min_comb {
                    continue;
                }
            }
            if let Some(max_comb) = p.matcher.max_combined_gpu_mem_bytes_exclusive {
                if combined_gpu_bytes >= max_comb {
                    continue;
                }
            }
            if let Some(min_b) = p.matcher.min_uma_bytes_effective {
                if uma_bytes < min_b {
                    continue;
                }
            }
            if let Some(max_b) = p.matcher.max_uma_bytes_exclusive {
                if uma_bytes >= max_b {
                    continue;
                }
            }
            return Some(p);
        }
        None
    }
}

// ============================================================================
// 2. Logical Inference Bundle Manifest (`bundles/manifests/*.json`)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BundleManifest {
    pub schema_version: String,
    pub bundle_id: String,
    pub bundle_version: String,
    pub model_id: String,
    pub display_name: String,
    #[serde(default)]
    pub created_at: Option<String>,
    pub target_hardware: TargetHardware,
    #[serde(default)]
    pub storage_policy: Option<StoragePolicy>,
    pub components: ManifestComponents,
    #[serde(default)]
    pub totals: Option<ManifestTotals>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TargetHardware {
    pub vendor_id: String,
    pub gfx_arches: Vec<String>,
    #[serde(default)]
    pub min_uma_gib: f64,
    #[serde(default)]
    pub bios_target_uma_gib: Option<f64>,
    #[serde(default)]
    pub min_uma_bytes_effective: Option<u64>,
    #[serde(default)]
    pub min_combined_gpu_mem_gib: Option<f64>,
    #[serde(default)]
    pub min_combined_gpu_mem_bytes: Option<u64>,
    pub min_physical_ram_gib: f64,
    #[serde(default)]
    pub recommended_physical_ram_gib: Option<f64>,
    pub os: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoragePolicy {
    pub blob_store_layout: String,
    pub blob_path_template: String,
    #[serde(default)]
    pub deduplicate_shared_assets: bool,
    #[serde(default)]
    pub verify_sha256_on_download: bool,
    #[serde(default)]
    pub verify_size_on_launch: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManifestComponents {
    pub engine: EngineComponent,
    pub runtime: RuntimeComponent,
    pub weights: WeightsComponent,
    pub shared_assets: SharedAssetsComponent,
    pub preset: PresetRef,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MirrorSpec {
    pub name: String,
    pub region: String,
    pub url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssetFile {
    pub role: String,
    pub filename: String,
    #[serde(default)]
    pub source_artifact: Option<String>,
    #[serde(default)]
    pub repo_relpath: Option<String>,
    #[serde(default = "default_true")]
    pub required: bool,
    #[serde(default)]
    pub required_when: Option<String>,
    pub size_bytes: u64,
    pub sha256: String,
    #[serde(default)]
    pub license: Option<String>,
    #[serde(default)]
    pub mirrors: Vec<MirrorSpec>,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineComponent {
    pub component_id: String,
    pub version: String,
    pub abi_version: String,
    pub abi_major: u32,
    pub abi_minor: u32,
    pub license: String,
    #[serde(default)]
    pub independent_update: bool,
    pub entry_dll: String,
    #[serde(default)]
    pub expected_exports: Vec<String>,
    pub files: Vec<AssetFile>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeComponent {
    pub component_id: String,
    pub version: String,
    pub resolution_strategy: String,
    #[serde(default)]
    pub probe_order: Vec<String>,
    #[serde(default)]
    pub system32_whql_fast_path: Option<System32FastPath>,
    #[serde(default)]
    pub fallback_archive: Option<FallbackArchive>,
    #[serde(default)]
    pub files: Vec<AssetFile>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct System32FastPath {
    #[serde(default)]
    pub probe_method: Option<String>,
    #[serde(default)]
    pub required_system32_files: Vec<String>,
    #[serde(default)]
    pub optional_hip717_kpack_file: Option<String>,
    #[serde(default)]
    pub download_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FallbackArchive {
    pub required_when: String,
    pub archive_filename: String,
    #[serde(default)]
    pub size_bytes: Option<u64>,
    #[serde(default)]
    pub sha256: Option<String>,
    #[serde(default)]
    pub compressed_size_bytes_approx: u64,
    #[serde(default)]
    pub uncompressed_rocm_bytes: u64,
    #[serde(default)]
    pub uncompressed_vcredist_bytes: u64,
    #[serde(default)]
    pub uncompressed_total_bytes: u64,
    #[serde(default)]
    pub license_notice_file: Option<String>,
    #[serde(default)]
    pub mirrors: Vec<MirrorSpec>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WeightsComponent {
    pub component_id: String,
    pub version: String,
    pub license: String,
    pub format: String,
    #[serde(default)]
    pub arch_scope: Vec<String>,
    pub files: Vec<AssetFile>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SharedAssetsComponent {
    pub deduplication_scope: String,
    pub license: String,
    pub assets: Vec<SharedAsset>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SharedAsset {
    pub asset_id: String,
    pub role: String,
    #[serde(default = "default_true")]
    pub required: bool,
    pub filename: String,
    #[serde(default)]
    pub repo_relpath: Option<String>,
    pub size_bytes: u64,
    pub sha256: String,
    #[serde(default)]
    pub mirrors: Vec<MirrorSpec>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PresetRef {
    pub preset_id: String,
    pub file: String,
    #[serde(default = "default_true")]
    pub locked: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManifestTotals {
    pub required_download_bytes: u64,
    pub required_download_gib: f64,
    #[serde(default)]
    pub runtime_fast_path_bytes: u64,
    #[serde(default)]
    pub runtime_fallback_zip_bytes_approx: u64,
    #[serde(default)]
    pub runtime_fallback_raw_bytes: u64,
    #[serde(default)]
    pub engine_hot_update_bytes: u64,
    #[serde(default)]
    pub shared_dedup_bytes: u64,
}

impl BundleManifest {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        let text = fs::read_to_string(p)
            .with_context(|| format!("failed to read manifest JSON: {}", p.display()))?;
        serde_json::from_str(&text)
            .with_context(|| format!("failed to parse manifest JSON: {}", p.display()))
    }

    pub fn shared_asset_by_role(&self, role: &str) -> Option<&SharedAsset> {
        self.components.shared_assets.assets.iter().find(|a| a.role == role)
    }

    pub fn weight_file(&self) -> Option<&AssetFile> {
        self.components.weights.files.first()
    }

    pub fn engine_file(&self) -> Option<&AssetFile> {
        self.components.engine.files.first()
    }
}

// ============================================================================
// 3. Locked Hardware Preset (`bundles/presets/*.json`)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Preset {
    pub schema_version: String,
    pub preset_id: String,
    pub bundle_id: String,
    pub model_id: String,
    #[serde(default = "default_true")]
    pub locked: bool,
    #[serde(default)]
    pub description: Option<String>,
    pub engine_config: EnginePresetConfig,
    pub tokenizer_config: TokenizerPresetConfig,
    pub generation_defaults: GenerationDefaults,
    pub server_defaults: ServerDefaults,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnginePresetConfig {
    #[serde(default = "default_device_auto")]
    pub device_id: i32,
    pub ctx_len: i32,
    pub draft_n: i32,
    pub draft_vocab: i32,
    pub spec_mode: String,
    #[serde(default)]
    pub spec_mode_enum: i32,
    pub adapt: bool,
    pub use_graph: bool,
    #[serde(default = "default_true")]
    pub prewarm_graphs: bool,
    #[serde(default = "default_log_level")]
    pub log_level: String,
    #[serde(default = "default_log_level_enum")]
    pub log_level_enum: i32,
    pub tree_temp: f32,
    pub moe_gu_scale: f32,
    pub moe_dn_scale: f32,
    #[serde(default)]
    pub engine_flags: u32,
}

fn default_device_auto() -> i32 {
    crate::capi::QUMA_DEVICE_AUTO
}

fn default_log_level() -> String {
    "warn".to_string()
}

fn default_log_level_enum() -> i32 {
    2
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenizerPresetConfig {
    pub protocol: String,
    pub vocab_size: usize,
    pub base_vocab_size: usize,
    pub reserved_special_slots: usize,
    pub pretokenize_regex: String,
    pub eos_token_ids: Vec<i32>,
    pub pad_token_id: i32,
    pub control_token_ids: ControlTokenIds,
    pub chat_protocol: ChatProtocolConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ControlTokenIds {
    pub endoftext: i32,
    pub im_start: i32,
    pub im_end: i32,
    pub vision_start: i32,
    pub vision_end: i32,
    pub image_pad: i32,
    pub video_pad: i32,
    pub tool_call_start: i32,
    pub tool_call_end: i32,
    pub think_start: i32,
    pub think_end: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatProtocolConfig {
    pub default_reasoning_effort: String,
    #[serde(default)]
    pub supported_reasoning_efforts: Vec<String>,
    #[serde(default = "default_true")]
    pub default_preserve_thinking: bool,
    #[serde(default = "default_true")]
    pub anti_injection_data_segments: bool,
    #[serde(default = "default_true")]
    pub canonicalize_historical_assistant_whitespace: bool,
    #[serde(default = "default_true")]
    pub think_prefill_no_padding_newline: bool,
    #[serde(default = "default_reasoning_field")]
    pub expose_reasoning_field: String,
    #[serde(default = "default_true")]
    pub skip_special_tokens_in_text: bool,
}

fn default_reasoning_field() -> String {
    "reasoning_content".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SamplingProfile {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    #[serde(default)]
    pub presence_penalty: f32,
    #[serde(default)]
    pub frequency_penalty: f32,
    #[serde(default = "default_repetition_penalty")]
    pub repetition_penalty: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationDefaults {
    pub max_new_tokens: i32,
    #[serde(default)]
    pub greedy: bool,
    #[serde(default)]
    pub gen_flags: u32,
    #[serde(default = "default_thinking_temp")]
    pub temperature: f32,
    #[serde(default = "default_top_p")]
    pub top_p: f32,
    #[serde(default)]
    pub top_k: i32,
    #[serde(default)]
    pub presence_penalty: f32,
    #[serde(default)]
    pub frequency_penalty: f32,
    #[serde(default = "default_repetition_penalty")]
    pub repetition_penalty: f32,
    #[serde(default)]
    pub thinking_defaults: Option<SamplingProfile>,
    #[serde(default)]
    pub non_thinking_defaults: Option<SamplingProfile>,
    #[serde(default)]
    pub seed: u64,
    #[serde(default)]
    pub include_stop_token: bool,
    #[serde(default = "default_true")]
    pub use_default_eos: bool,
    #[serde(default)]
    pub stop_token_ids: Vec<i32>,
    #[serde(default)]
    pub default_stop_strings: Vec<String>,
}

fn default_thinking_temp() -> f32 {
    1.0
}

fn default_top_p() -> f32 {
    0.95
}

fn default_repetition_penalty() -> f32 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerDefaults {
    pub bind_host: String,
    pub bind_port: u16,
    #[serde(default)]
    pub cors_allow_origins: Vec<String>,
    #[serde(default = "default_one")]
    pub max_concurrent_gpu_executions: usize,
    #[serde(default = "default_queue")]
    pub max_queued_requests: usize,
    #[serde(default = "default_timeout")]
    pub request_timeout_sec: u64,
    #[serde(default = "default_heartbeat")]
    pub sse_heartbeat_sec: u64,
    #[serde(default = "default_true")]
    pub prefix_reuse_enabled: bool,
}

fn default_one() -> usize {
    1
}
fn default_queue() -> usize {
    8
}
fn default_timeout() -> u64 {
    300
}
fn default_heartbeat() -> u64 {
    15
}

impl Preset {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        let text = fs::read_to_string(p)
            .with_context(|| format!("failed to read preset JSON: {}", p.display()))?;
        serde_json::from_str(&text)
            .with_context(|| format!("failed to parse preset JSON: {}", p.display()))
    }

    pub fn spec_mode_i32(&self) -> i32 {
        match self.engine_config.spec_mode.to_ascii_lowercase().as_str() {
            "tree" => crate::capi::QUMA_SPEC_TREE,
            "chain" => crate::capi::QUMA_SPEC_CHAIN,
            "disabled" | "none" => crate::capi::QUMA_SPEC_DISABLED,
            _ => self.engine_config.spec_mode_enum,
        }
    }

    pub fn log_level_i32(&self) -> i32 {
        match self.engine_config.log_level.to_ascii_lowercase().as_str() {
            "none" | "off" => crate::capi::QUMA_LOG_NONE,
            "error" => crate::capi::QUMA_LOG_ERROR,
            "warn" => crate::capi::QUMA_LOG_WARN,
            "info" => crate::capi::QUMA_LOG_INFO,
            "debug" => crate::capi::QUMA_LOG_DEBUG,
            _ => self.engine_config.log_level_enum,
        }
    }
}

// ============================================================================
// 4. Hardware Probe Report (shared between `quma probe --json` & `quma doctor`)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbeReport {
    pub probe_version: String,
    pub os: OsInfo,
    pub memory: MemoryInfo,
    pub system_runtime: SystemRuntimeInfo,
    pub gpus: Vec<GpuAdapterInfo>,
    #[serde(default)]
    pub storage: Option<StorageProbeInfo>,
    pub preflight: PreflightSummary,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OsInfo {
    pub major: u32,
    pub minor: u32,
    pub build_number: u32,
    pub ubr: u32,
    pub display_version: String,
    pub edition_id: String,
    pub is_windows_11: bool,
    pub arch: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryInfo {
    pub installed_physical_ram_bytes: u64,
    pub installed_physical_ram_gib: f64,
    pub os_visible_ram_bytes: u64,
    pub os_visible_ram_gib: f64,
    pub os_available_ram_bytes: u64,
    pub os_available_ram_gib: f64,
    pub estimated_uma_carveout_gib: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DllProbeInfo {
    pub present: bool,
    pub size_bytes: u64,
    pub version: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SystemRuntimeInfo {
    pub system_hip7_ready: bool,
    pub vcredist_ready: bool,
    pub amdhip64_7_dll: DllProbeInfo,
    pub rocm_kpack_dll: DllProbeInfo,
    pub amd_comgr_3_dll: DllProbeInfo,
    pub amdhip64_6_dll: DllProbeInfo,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuAdapterInfo {
    pub index: u32,
    pub description: String,
    pub vendor_id: String,
    pub vendor_name: String,
    pub device_id: String,
    pub subsys_id: String,
    pub revision: u32,
    pub is_software: bool,
    pub dedicated_video_memory_bytes: u64,
    pub dedicated_video_memory_gib: f64,
    pub dedicated_system_memory_bytes: u64,
    pub shared_system_memory_bytes: u64,
    pub shared_system_memory_gib: f64,
    pub combined_gpu_budget_gib: f64,
    pub quma_arch: QumaArchMatch,
}

impl GpuAdapterInfo {
    /// Total GPU-accessible memory exposed by WDDM/DXGI (`DedicatedVideoMemory + SharedSystemMemory`).
    pub fn combined_gpu_memory_bytes(&self) -> u64 {
        self.dedicated_video_memory_bytes
            .saturating_add(self.shared_system_memory_bytes)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QumaArchMatch {
    pub arch_id: String,
    pub family: String,
    pub backend: String,
    pub support_status: String,
    pub match_confidence: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StorageProbeInfo {
    pub checked_path: String,
    pub free_bytes: u64,
    pub free_gib: f64,
    pub incurs_seek_penalty: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreflightSummary {
    pub status: String,
    pub selected_gpu_index: Option<u32>,
    pub recommended_arch: Option<String>,
    pub uma_gib: f64,
    #[serde(default)]
    pub combined_gpu_mem_gib: f64,
    #[serde(default)]
    pub gpu_mem_ok: bool,
    pub uma_ok: bool,
    pub ram_ok: bool,
    pub os_ok: bool,
    pub system_hip7_ready: bool,
    #[serde(default)]
    pub diagnostics: Vec<String>,
}

pub const QUMA_MIN_CTX_LEN: i32 = 64;
pub const QUMA_MAX_CTX_LEN: i32 = 262_144;
pub const QUMA_WDDM_HIP_OVERHEAD_GIB: f64 = 0.87;

/// Estimate total GPU memory (GiB) required on AMD RDNA 3 / 3.5 (`gfx11xx`) for Qwen4-35B-A3B
/// given `ctx_len`, whether DFlash2 speculative drafting is active, and whether the drafter is Q4_0.
///
/// Accounts for:
/// - Target model arena + 30L GDN/PLE state + scratch (~9.711 GiB fixed)
/// - Target 10-layer Full-Attn FP16 KV (`20 KiB / token`)
/// - DFlash2 drafter weights/scratch (Q8_0 ~284.72 MiB; Q4_0 ~147.13 MiB)
/// - DFlash2 5-layer SWA circular KV (`(ctx + 16) * 5 KiB` when `ctx <= 2048`, else fixed `4096 * 5 KiB = 20.00 MiB`)
pub fn estimate_gfx11_vram_gib(ctx_len: i32, has_draft: bool, draft_is_q4: bool) -> f64 {
    let ctx = (ctx_len.max(QUMA_MIN_CTX_LEN)) as f64;
    let target_fixed_gib = 9.711_f64;
    let target_kv_gib = (ctx * 20.0) / (1024.0 * 1024.0);
    let draft_gib = if has_draft {
        let draft_fixed_mib = if draft_is_q4 { 147.13_f64 } else { 284.72_f64 };
        let draft_kv_mib = if ctx_len <= 2048 {
            ((ctx + 16.0) * 5.0) / 1024.0
        } else {
            20.00_f64
        };
        (draft_fixed_mib + draft_kv_mib) / 1024.0
    } else {
        0.0
    };
    ((target_fixed_gib + target_kv_gib + draft_gib) * 100.0).round() / 100.0
}

/// Recommend a safe `--ctx` ceiling (floored to 2048-token steps in `[2048..=262144]`)
/// for a machine with `combined_gpu_mem_gib` (Dedicated + Shared WDDM budget).
pub fn recommend_safe_max_ctx(
    combined_gpu_mem_gib: f64,
    has_draft: bool,
    draft_is_q4: bool,
) -> i32 {
    let avail_hip_gib = (combined_gpu_mem_gib - QUMA_WDDM_HIP_OVERHEAD_GIB).max(0.0);
    // Reserve ~0.20 GiB for desktop/DWM jitter on shared UMA
    let usable_gib = (avail_hip_gib - 0.20).max(0.0);
    let fixed_base_gib = 9.711_f64
        + if has_draft {
            let draft_fixed_mib = if draft_is_q4 { 147.13_f64 } else { 284.72_f64 };
            (draft_fixed_mib + 20.00_f64) / 1024.0
        } else {
            0.0
        };
    let rem_kv_gib = (usable_gib - fixed_base_gib).max(0.0);
    let raw_tokens = (rem_kv_gib * 1024.0 * 1024.0 / 20.0).floor() as i32;
    let stepped = (raw_tokens / 2048) * 2048;
    stepped.clamp(2048, QUMA_MAX_CTX_LEN)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn repo_bundles_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../bundles")
    }

    #[test]
    fn parse_live_catalog_manifest_preset() {
        let bundles = repo_bundles_dir();
        let cat = Catalog::load(bundles.join("catalog.json")).expect("catalog.json");
        let man = BundleManifest::load(bundles.join("manifests/qwen4-35b-a3b-gfx11.json"))
            .expect("manifest");
        let pre = Preset::load(bundles.join("presets/qwen4-35b-a3b-gfx11.json")).expect("preset");

        assert_eq!(cat.schema_version, "quma.catalog.v1");
        assert_eq!(man.schema_version, "quma.manifest.v1");
        assert_eq!(pre.schema_version, "quma.preset.v1");
        assert_eq!(man.bundle_id, pre.bundle_id);
        assert_eq!(man.model_id, pre.model_id);
        assert_eq!(pre.engine_config.ctx_len, 2048);

        // Empirical 16 GiB RAM / 8 GiB BIOS UMA: 7.91 GiB UMA + 3.83 GiB shared = 11.74 GiB combined
        let uma_8g = 8_496_537_600u64;
        let shared_16g_8g = 4_110_043_136u64;
        let matched = cat
            .match_gpu_with_memory("0x1002", "0x15BF", Some("gfx1103"), uma_8g, uma_8g + shared_16g_8g)
            .expect("should match 11G+ combined profile");
        assert_eq!(matched.status, "supported");
        assert_eq!(matched.profile_id, "amd-rdna3-35-apu-11g-combined");

        // Issue #1 & #2 exact machine: Hawk Point 0x1900, 32 GiB RAM, 3.91 GiB UMA + 13.90 GiB shared = 17.81 GiB
        let uma_4g = 4_198_330_368u64;
        let shared_32g_4g = 14_925_011_354u64;
        let issue12 = cat
            .match_gpu_with_memory(
                "0x1002",
                "0x1900",
                Some("gfx1103"),
                uma_4g,
                uma_4g + shared_32g_4g,
            )
            .expect("should match high-mem combined profile for 32G/4G UMA Hawk Point");
        assert_eq!(issue12.status, "supported");
        assert_eq!(issue12.profile_id, "amd-rdna3-35-apu-16g-combined");

        // 16 GiB RAM / 4 GiB UMA (9.74 GiB combined < 11.0 GiB) triggers remediable UMA_TOO_LOW
        let shared_16g_4g = 6_259_914_342u64;
        let blocked = cat
            .match_gpu_with_memory(
                "0x1002",
                "0x15BF",
                Some("gfx1103"),
                uma_4g,
                uma_4g + shared_16g_4g,
            )
            .expect("should hit UMA_TOO_LOW");
        assert_eq!(blocked.diagnostic_code.as_deref(), Some("UMA_TOO_LOW"));

        // 16 GiB RAM / 6 GiB UMA (10.74 GiB combined < 11.0 GiB) still blocked
        let uma_6g = 6_345_814_016u64;
        let shared_16g_6g = 5_186_172_928u64;
        let blocked_6g = cat
            .match_gpu_with_memory(
                "0x1002",
                "0x1900",
                Some("gfx1103"),
                uma_6g,
                uma_6g + shared_16g_6g,
            )
            .expect("16G/6G UMA should hit UMA_TOO_LOW");
        assert_eq!(blocked_6g.diagnostic_code.as_deref(), Some("UMA_TOO_LOW"));

        // Unlisted OEM PCI ID matched via gfx_arch fallback still resolves catalog profile
        let arch_fallback = cat
            .match_gpu_with_memory(
                "0x1002",
                "0x19FF",
                Some("gfx1103"),
                uma_4g,
                uma_4g + shared_32g_4g,
            )
            .expect("gfx_arch fallback should match supported profile");
        assert_eq!(arch_fallback.status, "supported");

        // Krackan Point 2e (0x1902, gfx1153) must route to planned profile, NOT supported gfx11xx
        let k2e = cat
            .match_gpu_with_memory(
                "0x1002",
                "0x1902",
                Some("gfx1153"),
                uma_4g,
                uma_4g + shared_32g_4g,
            )
            .expect("0x1902 should hit planned profile");
        assert_eq!(k2e.status, "planned");
        assert_eq!(k2e.diagnostic_code.as_deref(), Some("GPU_UNSUPPORTED_PLANNED"));
    }

    #[test]
    fn vram_estimation_and_safe_ctx_recommendations() {
        // Empirical 2K points match measured HIP allocations
        assert!((estimate_gfx11_vram_gib(2048, true, false) - 10.04).abs() <= 0.02);
        assert!((estimate_gfx11_vram_gib(2048, true, true) - 9.90).abs() <= 0.02);
        assert!((estimate_gfx11_vram_gib(2048, false, false) - 9.75).abs() <= 0.02);

        // Long context scaling with circular DF2 SWA KV (20 MiB cap > 2K)
        assert!((estimate_gfx11_vram_gib(32_768, true, false) - 10.63).abs() <= 0.03);
        assert!((estimate_gfx11_vram_gib(65_536, true, false) - 11.26).abs() <= 0.03);
        assert!((estimate_gfx11_vram_gib(131_072, true, false) - 12.51).abs() <= 0.03);
        assert!((estimate_gfx11_vram_gib(262_144, true, false) - 15.01).abs() <= 0.03);

        // 16G/8G UMA (11.74 GiB combined -> ~10.87 GiB HIP budget) should cap below 64K
        let safe_16g = recommend_safe_max_ctx(11.74, true, false);
        assert!(safe_16g >= 16_384 && safe_16g <= 32_768, "safe_16g={safe_16g}");
        // 32G/4G UMA (17.81 GiB combined -> ~16.94 GiB HIP budget) comfortably reaches 256K
        assert_eq!(recommend_safe_max_ctx(17.81, true, false), QUMA_MAX_CTX_LEN);
    }
}
