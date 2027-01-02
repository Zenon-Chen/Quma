// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2026 ZenonChen
//
// Zero-dependency native Windows DXGI / Win32 hardware, UMA, RAM, OS,
// NVMe seek-penalty, and System32 Adrenalin HIP 7 preflight probe.

#[cfg(all(windows, not(target_pointer_width = "64")))]
compile_error!("Quma Launcher requires 64-bit Windows (x86_64) for 64-bit DXGI UMA detection.");

use quma_core::{
    DllProbeInfo, GpuAdapterInfo, MemoryInfo, OsInfo, PreflightSummary, ProbeReport, QumaArchMatch,
    StorageProbeInfo, SystemRuntimeInfo,
};
use std::path::{Path, PathBuf};

pub const PROBE_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const MIN_COMBINED_GPU_MEM_GIB: f64 = 11.0;
pub const MIN_COMBINED_GPU_MEM_BYTES: u64 = 11_811_160_064; // 11.0 GiB (binary) Dedicated + Shared WDDM budget
pub const MIN_PHYSICAL_RAM_GIB: f64 = 15.0;
pub const MIN_OS_VISIBLE_RAM_GIB: f64 = 6.5;
pub const MIN_DISK_FREE_GIB: f64 = 30.0;
pub const WIN11_BUILD_FLOOR: u32 = 22_000;
pub const WIN_HARD_MIN_BUILD: u32 = 19_041;
pub const VCREDIST_DOWNLOAD_URL: &str = "https://aka.ms/vs/17/release/vc_redist.x64.exe";

pub fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

pub fn bytes_to_gib(b: u64) -> f64 {
    round2(b as f64 / (1024.0 * 1024.0 * 1024.0))
}

pub fn vendor_name(vendor_id: u32) -> &'static str {
    match vendor_id {
        0x1002 => "AMD",
        0x8086 => "Intel",
        0x10DE => "NVIDIA",
        0x1414 => "Microsoft",
        _ => "Unknown",
    }
}

/// Normalizes a Windows path for storage probing:
/// - resolves relative paths against `cwd`
/// - strips `\\?\` (preserving `\\?\UNC\server\share` -> `\\server\share`)
/// - extracts drive letter (`C`..`Z`) if local drive-letter volume
/// - finds the deepest existing ancestor for `GetDiskFreeSpaceExW` when target dir doesn't exist yet
pub fn resolve_storage_probe_target(
    target: Option<&Path>,
    cwd: &Path,
) -> (PathBuf, String, Option<char>) {
    let raw = match target {
        Some(p) if p.is_absolute() => p.to_path_buf(),
        Some(p) => cwd.join(p),
        None => cwd.to_path_buf(),
    };

    // Strip Win32 extended-length prefix cleanly without mangling UNC paths
    let raw_s = raw.to_string_lossy();
    let clean_s = if let Some(rest) = raw_s.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{}", rest)
    } else if let Some(rest) = raw_s.strip_prefix(r"\\?\") {
        rest.to_string()
    } else {
        raw_s.into_owned()
    };
    let clean_path = PathBuf::from(&clean_s);

    // Extract ASCII drive letter (e.g. "D:\foo" or "d:/bar")
    let drive_letter = {
        let mut chars = clean_s.chars();
        match (chars.next(), chars.next()) {
            (Some(c), Some(':')) if c.is_ascii_alphabetic() => Some(c.to_ascii_uppercase()),
            _ => None,
        }
    };

    // Prefer volume root `X:\` for drive-letter paths (always exists even when target subdir isn't
    // created yet); otherwise walk ancestors to deepest existing path for UNC/mountpoints.
    let query_path = if let Some(c) = drive_letter {
        PathBuf::from(format!(r"{}:\", c))
    } else {
        clean_path
            .ancestors()
            .find(|a| a.exists())
            .map(|a| a.to_path_buf())
            .unwrap_or_else(|| clean_path.clone())
    };

    let display_volume = drive_letter
        .map(|c| format!(r"{}:\", c))
        .unwrap_or_else(|| query_path.to_string_lossy().into_owned());

    (query_path, display_volume, drive_letter)
}

/// Maps PCI VendorID + DeviceID to Quma's supported (gfx1103/1150/1151/1152)
/// and planned (gfx1153, AMD GCN 5.1 gfx90c, Intel Xe-LP) APU targets.
#[allow(dead_code)]
pub fn classify_gpu(vendor_id: u32, device_id: u32) -> QumaArchMatch {
    classify_gpu_with_description(vendor_id, device_id, "")
}

fn classify_amd_description_fallback(description: &str) -> Option<QumaArchMatch> {
    let upper = description.to_ascii_uppercase();
    if !upper.contains("RADEON") {
        return None;
    }

    let tokens: Vec<&str> = upper
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| !t.is_empty())
        .collect();
    let has = |tok: &str| tokens.iter().any(|&t| t == tok);

    // Exclude discrete GPUs (Radeon RX ..., Radeon PRO Wxxxx, Instinct, FirePro, WX)
    // while NOT falsely excluding "Ryzen 7 PRO 8840U w/ Radeon 780M Graphics".
    let is_pro_workstation_dgpu = has("PRO")
        && tokens.iter().any(|t| {
            t.starts_with('W')
                && t.len() >= 4
                && t[1..].chars().all(|c| c.is_ascii_digit())
        });
    if has("RX")
        || has("INSTINCT")
        || has("FIREPRO")
        || has("WX")
        || is_pro_workstation_dgpu
    {
        return None;
    }

    let mk = |arch_id: &str, family: &str, backend: &str, status: &str| QumaArchMatch {
        arch_id: arch_id.to_string(),
        family: family.to_string(),
        backend: backend.to_string(),
        support_status: status.to_string(),
        match_confidence: "name_fallback".to_string(),
    };

    if has("610M") {
        return Some(mk(
            "gfx1036",
            "AMD RDNA 2 APU (Adapter Name Fallback - Radeon 610M, 2 CU)",
            "hip_gfx11",
            "supported",
        ));
    }
    if has("780M") || has("760M") || has("740M") {
        return Some(mk(
            "gfx1103",
            "AMD RDNA 3 APU (Adapter Name Fallback - Radeon 780M/760M/740M)",
            "hip_gfx11",
            "supported",
        ));
    }
    if has("890M") || has("880M") {
        return Some(mk(
            "gfx1150",
            "AMD RDNA 3.5 APU (Adapter Name Fallback - Radeon 890M/880M)",
            "hip_gfx11",
            "supported",
        ));
    }
    if has("8065S") || has("8060S") || has("8050S") || has("8040S") {
        return Some(mk(
            "gfx1151",
            "AMD RDNA 3.5 APU (Adapter Name Fallback - Radeon 8065S/8060S/8050S/8040S)",
            "hip_gfx11",
            "supported",
        ));
    }
    if has("860M") || has("840M") {
        return Some(mk(
            "gfx1152",
            "AMD RDNA 3.5 APU (Adapter Name Fallback - Radeon 860M/840M)",
            "hip_gfx11",
            "supported",
        ));
    }
    if has("820M") {
        return Some(mk(
            "gfx1153",
            "AMD RDNA 3.5 APU (Krackan Point 2e - Radeon 820M, gfx1153 coming soon)",
            "planned_gfx1153",
            "coming_soon",
        ));
    }

    None
}

/// Maps PCI VendorID + DeviceID (with adapter description fallback for unlisted OEM/refresh
/// AMD RDNA 3 / 3.5 APUs) to Quma's supported and planned APU targets.
pub fn classify_gpu_with_description(
    vendor_id: u32,
    device_id: u32,
    description: &str,
) -> QumaArchMatch {
    let mk = |arch_id: &str, family: &str, backend: &str, status: &str, conf: &str| QumaArchMatch {
        arch_id: arch_id.to_string(),
        family: family.to_string(),
        backend: backend.to_string(),
        support_status: status.to_string(),
        match_confidence: conf.to_string(),
    };

    match vendor_id {
        0x1002 => match device_id {
            // Supported AMD RDNA 2 APUs (gfx1036, 2 CU, Wave32 — shares gfx11 .quma weights)
            0x164E => mk(
                "gfx1036",
                "AMD RDNA 2 APU (Raphael / Dragon Range - Ryzen 7000 / 7045HX Radeon 610M)",
                "hip_gfx11",
                "supported",
                "exact_pci_id",
            ),
            0x13C0 => mk(
                "gfx1036",
                "AMD RDNA 2 APU (Granite Ridge - Ryzen 9000 Radeon 610M)",
                "hip_gfx11",
                "supported",
                "exact_pci_id",
            ),
            0x1506 => mk(
                "gfx1036",
                "AMD RDNA 2 APU (Mendocino - Ryzen 7020 Radeon 610M)",
                "hip_gfx11",
                "supported",
                "exact_pci_id",
            ),
            // Supported AMD RDNA 3 APUs (gfx1103) — cross-verified against Adrenalin U0206916.INF
            0x15BF => mk(
                "gfx1103",
                "AMD RDNA 3 APU (Phoenix / Hawk Point - Radeon 780M/760M/740M)",
                "hip_gfx11",
                "supported",
                "exact_pci_id",
            ),
            0x15C8 => mk(
                "gfx1103",
                "AMD RDNA 3 APU (Phoenix 2 - Radeon 740M)",
                "hip_gfx11",
                "supported",
                "exact_pci_id",
            ),
            0x1900 => mk(
                "gfx1103",
                "AMD RDNA 3 APU (Hawk Point / Ryzen 8040 & 200 - Radeon 780M/760M)",
                "hip_gfx11",
                "supported",
                "exact_pci_id",
            ),
            0x1901 => mk(
                "gfx1103",
                "AMD RDNA 3 APU (Hawk Point 2 / Ryzen 200 - Radeon 740M)",
                "hip_gfx11",
                "supported",
                "exact_pci_id",
            ),
            // Supported AMD RDNA 3.5 APUs (gfx1150 / gfx1151 / gfx1152)
            0x150E => mk(
                "gfx1150",
                "AMD RDNA 3.5 APU (Strix Point / Gorgon Point - Radeon 890M/880M/860M)",
                "hip_gfx11",
                "supported",
                "exact_pci_id",
            ),
            0x1586 => mk(
                "gfx1151",
                "AMD RDNA 3.5 APU (Strix Halo / Gorgon Halo - Radeon 8065S/8060S/8050S/8040S)",
                "hip_gfx11",
                "supported",
                "exact_pci_id",
            ),
            0x1114 => mk(
                "gfx1152",
                "AMD RDNA 3.5 APU (Krackan Point - Radeon 860M/840M)",
                "hip_gfx11",
                "supported",
                "exact_pci_id",
            ),
            // Krackan Point 2e (gfx1153) is not yet compiled into the gfx11 engine fat binary
            0x1902 => mk(
                "gfx1153",
                "AMD RDNA 3.5 APU (Krackan Point 2e - Radeon 820M/840M/860M)",
                "planned_gfx1153",
                "coming_soon",
                "exact_pci_id",
            ),
            // AMD GCN 5.1 Vega APUs (gfx90c - Linux /dev/kfd supported; Windows launcher coming soon)
            0x1636 => mk(
                "gfx90c",
                "AMD GCN 5.1 APU (Renoir - Ryzen 4000 Vega iGPU)",
                "planned_gcn51",
                "coming_soon",
                "exact_pci_id",
            ),
            0x1638 => mk(
                "gfx90c",
                "AMD GCN 5.1 APU (Cezanne - Ryzen 5000 Vega iGPU)",
                "planned_gcn51",
                "coming_soon",
                "exact_pci_id",
            ),
            0x15E7 => mk(
                "gfx90c",
                "AMD GCN 5.1 APU (Barcelo / Barcelo-R - Ryzen 5000 Vega iGPU)",
                "planned_gcn51",
                "coming_soon",
                "exact_pci_id",
            ),
            0x164C => mk(
                "gfx90c",
                "AMD GCN 5.1 APU (Lucienne - Ryzen 5000U Vega iGPU)",
                "planned_gcn51",
                "coming_soon",
                "exact_pci_id",
            ),
            _ => classify_amd_description_fallback(description).unwrap_or_else(|| {
                mk(
                    "amd_other",
                    "AMD GPU (Unmapped PCI Device ID)",
                    "unknown",
                    "unsupported",
                    "none",
                )
            }),
        },
        0x8086 => match device_id {
            // Planned Intel Xe-LP (11th / 12th / 13th Gen Core H45 / P / U)
            0x9A40 | 0x9A49 | 0x9A59 | 0x9A60 | 0x9A68 | 0x9A70 | 0x9A78 => mk(
                "xe_lp",
                "Intel Xe-LP (11th Gen Tiger Lake)",
                "planned_xe_lp",
                "coming_soon",
                "exact_pci_id",
            ),
            0x4626 | 0x4628 | 0x462A | 0x46A0 | 0x46A1 | 0x46A2 | 0x46A3 | 0x46A6 | 0x46A8
            | 0x46AA | 0x46B0..=0x46B3 | 0x46C0..=0x46C3 => mk(
                "xe_lp",
                "Intel Xe-LP (12th Gen Alder Lake)",
                "planned_xe_lp",
                "coming_soon",
                "exact_pci_id",
            ),
            0xA720 | 0xA721 | 0xA7A0 | 0xA7A1 | 0xA7A8 | 0xA7A9 | 0xA7AC | 0xA7AD => mk(
                "xe_lp",
                "Intel Xe-LP (13th/14th Gen Raptor Lake)",
                "planned_xe_lp",
                "coming_soon",
                "exact_pci_id",
            ),
            d if matches!(d & 0xFF00, 0x9A00 | 0x4600 | 0xA700) => mk(
                "xe_lp",
                "Intel Xe-LP (Heuristic PCI Range Match)",
                "planned_xe_lp",
                "coming_soon",
                "heuristic_range",
            ),
            _ => mk(
                "intel_other",
                "Intel GPU (Unmapped PCI Device ID)",
                "unknown",
                "unsupported",
                "none",
            ),
        },
        0x10DE => mk("nvidia", "NVIDIA GPU", "unsupported", "unsupported", "none"),
        0x1414 => mk(
            "microsoft_warp",
            "Microsoft Basic Render Driver (Software)",
            "none",
            "unsupported",
            "exact_pci_id",
        ),
        _ => mk("unknown", "Unknown GPU Vendor", "unknown", "unsupported", "none"),
    }
}

/// Evaluates empirical hardware, UMA, RAM, OS, storage, and System32 HIP 7 / VC++ CRT gates.
pub fn evaluate_preflight(
    os: &OsInfo,
    memory: &MemoryInfo,
    storage: Option<&StorageProbeInfo>,
    runtime: &SystemRuntimeInfo,
    gpus: &[GpuAdapterInfo],
) -> PreflightSummary {
    let selected_gpu_index = gpus
        .iter()
        .position(|g| !g.is_software && g.quma_arch.support_status == "supported")
        .or_else(|| {
            gpus.iter()
                .position(|g| !g.is_software && g.quma_arch.support_status == "coming_soon")
        })
        .or_else(|| gpus.iter().position(|g| !g.is_software))
        .map(|i| i as u32);

    let physical_ram_gib = if memory.installed_physical_ram_bytes > 0 {
        memory.installed_physical_ram_gib
    } else {
        memory.os_visible_ram_gib
    };
    let ram_ok = physical_ram_gib >= MIN_PHYSICAL_RAM_GIB
        && memory.os_visible_ram_gib >= MIN_OS_VISIBLE_RAM_GIB;
    let os_ok = os.build_number >= WIN_HARD_MIN_BUILD;

    let mut diagnostics = Vec::new();
    let mut uma_gib = 0.0;
    let mut combined_gpu_mem_gib = 0.0;
    let mut gpu_mem_ok = false;
    let mut recommended_arch = None;
    let mut status = "UNSUPPORTED_GPU".to_string();

    if let Some(idx) = selected_gpu_index {
        let g = &gpus[idx as usize];
        recommended_arch = Some(g.quma_arch.arch_id.clone());
        uma_gib = g.dedicated_video_memory_gib;
        let combined_bytes = g.combined_gpu_memory_bytes();
        combined_gpu_mem_gib = if combined_bytes > 0 {
            bytes_to_gib(combined_bytes)
        } else {
            g.combined_gpu_budget_gib
        };

        if g.quma_arch.match_confidence == "name_fallback" {
            diagnostics.push(format!(
                "[GPU_NAME_FALLBACK] Matched '{}' ({}:{}) as {} via adapter description fallback (unlisted OEM/refresh PCI ID); please open a GitHub issue with this PCI ID so it can be added to the static table. / 通过显卡名称回退匹配到 {}（未收录的 PCI ID {}:{}），欢迎提交 Issue 补充收录。",
                g.description, g.vendor_id, g.device_id, g.quma_arch.arch_id, g.quma_arch.arch_id, g.vendor_id, g.device_id
            ));
        }

        if g.quma_arch.arch_id == "gfx1036" {
            diagnostics.push(
                "[RDNA2_610M_NOTE] Detected AMD Radeon 610M (RDNA 2, gfx1036, 2 CU): reuses standard gfx11 .quma weights without repacking; requires a gfx1036-enabled quma_engine.dll built via build.bat (2 CU throughput will be lower than 12-CU 780M). / 检测到 AMD Radeon 610M（RDNA 2, gfx1036, 2 CU）：可直接复用标准 gfx11 .quma 权重，需使用包含 gfx1036 目标编译的 quma_engine.dll。"
                    .into(),
            );
        }

        match g.quma_arch.support_status.as_str() {
            "supported" => {
                // Gate on combined WDDM GPU-accessible memory (Dedicated + Shared) >= 11.0 GiB (binary).
                // Passes 16G/8G UMA (11.74 GiB), 24G/512M (12.04 GiB), 32G/512M (16.06 GiB), 32G/4G (17.81 GiB);
                // blocks 16G/4G (9.74 GiB) and 16G/6G (10.74 GiB) which would OOM the ~10.04 GiB HIP allocation.
                gpu_mem_ok = if combined_bytes > 0 {
                    combined_bytes >= MIN_COMBINED_GPU_MEM_BYTES
                } else {
                    combined_gpu_mem_gib >= MIN_COMBINED_GPU_MEM_GIB
                };
                if gpu_mem_ok {
                    status = "READY".to_string();
                } else {
                    status = "WARN_LOW_GPU_MEM".to_string();
                    diagnostics.push(format!(
                        "[UMA_TOO_LOW] Combined GPU-accessible memory is {:.2} GiB (Dedicated UMA {:.2} GiB + Shared {:.2} GiB < {:.1} GiB required for ~10.04 GiB HIP allocation). On 16 GB RAM machines, set BIOS UMA Frame Buffer Size >= 8G (~11.74 GiB combined); on 24 GB / 32 GB+ RAM machines even Auto/512M/4G UMA already meets >= 11.0 GiB. / 核显可用总显存为 {:.2} GiB（专用 UMA {:.2} GiB + 共享 {:.2} GiB，低于所需的 {:.1} GiB）。若为 16 GB 物理内存，请在 BIOS 中将 UMA Frame Buffer Size 设为 8G（例如 AMD CBS -> GFX Configuration -> UMA_SPECIFIED -> 8G，或 ThinkPad Config -> Display -> 8G）。",
                        combined_gpu_mem_gib,
                        uma_gib,
                        g.shared_system_memory_gib,
                        MIN_COMBINED_GPU_MEM_GIB,
                        combined_gpu_mem_gib,
                        uma_gib,
                        g.shared_system_memory_gib,
                        MIN_COMBINED_GPU_MEM_GIB
                    ));
                }
            }
            "coming_soon" => {
                status = "COMING_SOON_GPU".to_string();
                diagnostics.push(format!(
                    "[GPU_UNSUPPORTED_PLANNED] Detected {} ({}:{}), planned on Quma Windows roadmap; v{} Windows launcher currently supports AMD RDNA 3/3.5 (gfx1103/1150/1151/1152). / 检测到即将支持的 Windows 平台 {}。",
                    g.quma_arch.family, g.vendor_id, g.device_id, PROBE_VERSION, g.quma_arch.family
                ));
            }
            _ => {
                diagnostics.push(format!(
                    "[GPU_UNSUPPORTED] No supported AMD RDNA 3/3.5 APU detected (primary GPU: {} {}:{}). / 未检测到受支持的 AMD RDNA 3/3.5 核显。",
                    g.description, g.vendor_id, g.device_id
                ));
            }
        }
    } else {
        diagnostics.push(
            "[GPU_UNSUPPORTED] No hardware DXGI GPU adapter detected. / 未检测到硬件 DXGI 显卡。"
                .into(),
        );
    }

    if !ram_ok {
        if status == "READY" {
            status = "BLOCKED".to_string();
        }
        diagnostics.push(format!(
            "[RAM_INSUFFICIENT] Installed physical RAM is {:.2} GiB (OS-visible {:.2} GiB); require >= {:.1} GiB physical and >= {:.1} GiB OS-visible. / 物理内存 {:.2} GiB 不足（建议 >= 16 GiB）。",
            physical_ram_gib, memory.os_visible_ram_gib, MIN_PHYSICAL_RAM_GIB, MIN_OS_VISIBLE_RAM_GIB, physical_ram_gib
        ));
    }

    if os.build_number < WIN_HARD_MIN_BUILD {
        if status == "READY" {
            status = "BLOCKED".to_string();
        }
        diagnostics.push(format!(
            "[OS_TOO_OLD] Windows Build {} is below hard minimum {}. / Windows 版本过低，请升级至 Windows 11 x64。",
            os.build_number, WIN_HARD_MIN_BUILD
        ));
    } else if !os.is_windows_11 {
        diagnostics.push(format!(
            "[OS_WIN10_UNTESTED] Windows 10 Build {} detected; Windows 11 x64 (Build >= {}) is recommended. / 当前为 Windows 10（未经完整测试）。",
            os.build_number, WIN11_BUILD_FLOOR
        ));
    }

    if let Some(st) = storage {
        if st.free_gib < MIN_DISK_FREE_GIB {
            diagnostics.push(format!(
                "[DISK_INSUFFICIENT] Free disk space on {} is {:.2} GiB (< {:.0} GiB needed for a fresh 21.7 GiB bundle download). / 目标磁盘剩余空间 {:.2} GiB 不足（建议 >= 30 GiB）。",
                st.checked_path, st.free_gib, MIN_DISK_FREE_GIB, st.free_gib
            ));
        }
        if st.incurs_seek_penalty == Some(true) {
            diagnostics.push(format!(
                "[DISK_HDD_DETECTED] {} reports seek penalty (HDD); NVMe SSD is strongly recommended for QD=16 PLE table reads. / 检测到机械硬盘，强烈建议使用 NVMe SSD。",
                st.checked_path
            ));
        }
    }

    if let Some(idx) = selected_gpu_index {
        if gpus[idx as usize].quma_arch.backend == "hip_gfx11" {
            // P2-1: Distinguish missing VC++ CRT on virgin Win11 + modern Adrenalin from old driver.
            let sys32_hip7_files_present =
                runtime.amdhip64_7_dll.present && runtime.amd_comgr_3_dll.present;
            if runtime.system_hip7_ready {
                diagnostics.push(
                    "System32 Adrenalin HIP 7 runtime detected (LoadLibraryExW(amdhip64_7.dll, SYSTEM32) + amd_comgr_3.dll): 0 MiB ROCm runtime download needed."
                        .into(),
                );
            } else if sys32_hip7_files_present && !runtime.vcredist_ready {
                diagnostics.push(format!(
                    "[VCREDIST_MISSING] System32\\amdhip64_7.dll + amd_comgr_3.dll ARE present (Adrenalin HIP 7 installed), but failed to load because VC++ 2015-2022 Redistributable (msvcp140.dll / vcruntime140.dll / vcruntime140_1.dll) is missing. Install {} (0 MiB ROCm download needed once VC++ CRT is installed). / 系统已安装 Adrenalin HIP 7 驱动，但缺少 VC++ 运行库导致加载失败，请安装 {}。",
                    VCREDIST_DOWNLOAD_URL, VCREDIST_DOWNLOAD_URL
                ));
            } else if runtime.amdhip64_6_dll.present {
                diagnostics.push(format!(
                    "[HIP_DRIVER_TOO_OLD] System32 has HIP 6 runtime (amdhip64_6.dll v{}) instead of HIP 7 (amdhip64_7.dll + amd_comgr_3.dll): a locally compiled HIP 6 engine DLL can use System32 directly, while HIP 7 release DLLs require the 47.5 MiB TheRock fallback runtime or a newer Adrenalin driver. / 系统已内置 HIP 6 运行时（amdhip64_6.dll），本地用 HIP SDK 6.x 编译的引擎可直接运行；HIP 7 发布版 DLL 则需 47.5 MiB 隔离运行时或升级驱动。",
                    runtime.amdhip64_6_dll.version
                ));
            } else {
                diagnostics.push(
                    "[HIP_DRIVER_TOO_OLD] System32 lacks loadable amdhip64_7.dll + amd_comgr_3.dll: launcher will fetch & extract the isolated 47.5 MiB TheRock 3-DLL fallback runtime or update AMD Adrenalin for 0 MiB runtime. / 未检测到系统 Adrenalin HIP 7 运行时。"
                        .into(),
                );
            }
            if !runtime.vcredist_ready && !(sys32_hip7_files_present && !runtime.system_hip7_ready)
            {
                diagnostics.push(format!(
                    "[VCREDIST_MISSING] VC++ 2015-2022 Redistributable (msvcp140.dll + vcruntime140.dll + vcruntime140_1.dll) missing from System32: install {} or place app-local CRT DLLs in runtime dir. / 缺少 VC++ 2015-2022 运行库，请安装 {}。",
                    VCREDIST_DOWNLOAD_URL, VCREDIST_DOWNLOAD_URL
                ));
            }
        }
    }

    PreflightSummary {
        status,
        selected_gpu_index,
        recommended_arch,
        uma_gib,
        combined_gpu_mem_gib,
        gpu_mem_ok,
        uma_ok: gpu_mem_ok,
        ram_ok,
        os_ok,
        system_hip7_ready: runtime.system_hip7_ready,
        diagnostics,
    }
}

/// Runs the live hardware probe on Windows against `target_disk_path` (defaults to current dir).
pub fn run_probe(target_disk_path: Option<&Path>) -> ProbeReport {
    #[cfg(windows)]
    {
        win32::run_probe_windows(target_disk_path)
    }
    #[cfg(not(windows))]
    {
        let _ = target_disk_path;
        let os = OsInfo {
            major: 0,
            minor: 0,
            build_number: 0,
            ubr: 0,
            display_version: String::new(),
            edition_id: String::new(),
            is_windows_11: false,
            arch: std::env::consts::ARCH.to_string(),
        };
        let memory = MemoryInfo {
            installed_physical_ram_bytes: 0,
            installed_physical_ram_gib: 0.0,
            os_visible_ram_bytes: 0,
            os_visible_ram_gib: 0.0,
            os_available_ram_bytes: 0,
            os_available_ram_gib: 0.0,
            estimated_uma_carveout_gib: 0.0,
        };
        let empty = DllProbeInfo {
            present: false,
            size_bytes: 0,
            version: String::new(),
        };
        let runtime = SystemRuntimeInfo {
            system_hip7_ready: false,
            vcredist_ready: false,
            amdhip64_7_dll: empty.clone(),
            rocm_kpack_dll: empty.clone(),
            amd_comgr_3_dll: empty.clone(),
            amdhip64_6_dll: empty,
        };
        let gpus = Vec::new();
        let preflight = evaluate_preflight(&os, &memory, None, &runtime, &gpus);
        ProbeReport {
            probe_version: PROBE_VERSION.into(),
            os,
            memory,
            system_runtime: runtime,
            gpus,
            storage: None,
            preflight,
        }
    }
}

#[cfg(windows)]
mod win32 {
    use super::*;
    use std::ffi::{c_void, OsStr};
    use std::os::windows::ffi::OsStrExt;
    use std::ptr::{null, null_mut};
    use windows_sys::Win32::Foundation::{CloseHandle, FreeLibrary, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Storage::FileSystem::{
        GetDiskFreeSpaceExW, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING,
    };
    use windows_sys::Win32::System::Ioctl::{
        PropertyStandardQuery, StorageDeviceSeekPenaltyProperty, DEVICE_SEEK_PENALTY_DESCRIPTOR,
        IOCTL_STORAGE_QUERY_PROPERTY, STORAGE_PROPERTY_QUERY,
    };
    use windows_sys::Win32::System::LibraryLoader::{
        GetModuleHandleW, GetProcAddress, LoadLibraryExW, LOAD_LIBRARY_SEARCH_SYSTEM32,
    };
    use windows_sys::Win32::System::Registry::{
        RegGetValueW, HKEY_LOCAL_MACHINE, RRF_RT_REG_DWORD, RRF_RT_REG_SZ,
    };
    use windows_sys::Win32::System::SystemInformation::{
        GetPhysicallyInstalledSystemMemory, GetSystemDirectoryW, GlobalMemoryStatusEx,
        MEMORYSTATUSEX,
    };
    use windows_sys::Win32::System::IO::DeviceIoControl;

    const DXGI_ERROR_NOT_FOUND: i32 = 0x887A_0002u32 as i32;
    const DXGI_ADAPTER_FLAG_SOFTWARE: u32 = 2;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    // 770aae78-f26f-4dba-a829-253c83d1b387
    const IID_IDXGIFACTORY1: Guid = Guid {
        data1: 0x770a_ae78,
        data2: 0xf26f,
        data3: 0x4dba,
        data4: [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87],
    };

    #[repr(C)]
    struct Luid {
        low_part: u32,
        high_part: i32,
    }

    #[repr(C)]
    struct DxgiAdapterDesc1 {
        description: [u16; 128],
        vendor_id: u32,
        device_id: u32,
        sub_sys_id: u32,
        revision: u32,
        dedicated_video_memory: usize,
        dedicated_system_memory: usize,
        shared_system_memory: usize,
        adapter_luid: Luid,
        flags: u32,
    }

    #[repr(C)]
    struct RtlOsVersionInfoW {
        dw_os_version_info_size: u32,
        dw_major_version: u32,
        dw_minor_version: u32,
        dw_build_number: u32,
        dw_platform_id: u32,
        sz_csd_version: [u16; 128],
    }

    #[repr(C)]
    struct VsFixedFileInfo {
        dw_signature: u32,
        dw_struc_version: u32,
        dw_file_version_ms: u32,
        dw_file_version_ls: u32,
        dw_product_version_ms: u32,
        dw_product_version_ls: u32,
        dw_file_flags_mask: u32,
        dw_file_flags: u32,
        dw_file_os: u32,
        dw_file_type: u32,
        dw_file_subtype: u32,
        dw_file_date_ms: u32,
        dw_file_date_ls: u32,
    }

    #[link(name = "dxgi")]
    extern "system" {
        fn CreateDXGIFactory1(riid: *const Guid, pp_factory: *mut *mut c_void) -> i32;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateFileW(
            lp_file_name: *const u16,
            dw_desired_access: u32,
            dw_share_mode: u32,
            lp_security_attributes: *const c_void,
            dw_creation_disposition: u32,
            dw_flags_and_attributes: u32,
            h_template_file: *mut c_void,
        ) -> *mut c_void;
    }

    #[link(name = "version")]
    extern "system" {
        fn GetFileVersionInfoSizeW(lptstr_filename: *const u16, lpdw_handle: *mut u32) -> u32;
        fn GetFileVersionInfoW(
            lptstr_filename: *const u16,
            dw_handle: u32,
            dw_len: u32,
            lp_data: *mut c_void,
        ) -> i32;
        fn VerQueryValueW(
            p_block: *const c_void,
            lp_sub_block: *const u16,
            lplp_buffer: *mut *const c_void,
            pu_len: *mut u32,
        ) -> i32;
    }

    fn to_wide_null(s: &str) -> Vec<u16> {
        OsStr::new(s).encode_wide().chain(std::iter::once(0)).collect()
    }

    fn wide_buf_to_string(buf: &[u16]) -> String {
        let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        String::from_utf16_lossy(&buf[..len])
    }

    fn read_reg_string(subkey: &str, value: &str) -> String {
        let sk = to_wide_null(subkey);
        let val = to_wide_null(value);
        let mut buf = [0u16; 256];
        let mut sz = (buf.len() * 2) as u32;
        let rc = unsafe {
            RegGetValueW(
                HKEY_LOCAL_MACHINE,
                sk.as_ptr(),
                val.as_ptr(),
                RRF_RT_REG_SZ,
                null_mut(),
                buf.as_mut_ptr() as *mut c_void,
                &mut sz,
            )
        };
        if rc == 0 {
            wide_buf_to_string(&buf)
        } else {
            String::new()
        }
    }

    fn read_reg_dword(subkey: &str, value: &str) -> u32 {
        let sk = to_wide_null(subkey);
        let val = to_wide_null(value);
        let mut out: u32 = 0;
        let mut sz: u32 = 4;
        let rc = unsafe {
            RegGetValueW(
                HKEY_LOCAL_MACHINE,
                sk.as_ptr(),
                val.as_ptr(),
                RRF_RT_REG_DWORD,
                null_mut(),
                (&mut out as *mut u32) as *mut c_void,
                &mut sz,
            )
        };
        if rc == 0 { out } else { 0 }
    }

    fn probe_os() -> OsInfo {
        let mut osvi = RtlOsVersionInfoW {
            dw_os_version_info_size: std::mem::size_of::<RtlOsVersionInfoW>() as u32,
            dw_major_version: 0,
            dw_minor_version: 0,
            dw_build_number: 0,
            dw_platform_id: 0,
            sz_csd_version: [0; 128],
        };
        unsafe {
            let ntdll = GetModuleHandleW(to_wide_null("ntdll.dll").as_ptr());
            if !ntdll.is_null() {
                if let Some(proc) = GetProcAddress(ntdll, b"RtlGetVersion\0".as_ptr()) {
                    let rtl_get_version: extern "system" fn(*mut RtlOsVersionInfoW) -> i32 =
                        std::mem::transmute(proc);
                    rtl_get_version(&mut osvi);
                }
            }
        }
        let subkey = r"SOFTWARE\Microsoft\Windows NT\CurrentVersion";
        let display_version = read_reg_string(subkey, "DisplayVersion");
        let edition_id = read_reg_string(subkey, "EditionID");
        let ubr = read_reg_dword(subkey, "UBR");
        let is_windows_11 = osvi.dw_major_version > 10
            || (osvi.dw_major_version == 10 && osvi.dw_build_number >= WIN11_BUILD_FLOOR);

        OsInfo {
            major: osvi.dw_major_version,
            minor: osvi.dw_minor_version,
            build_number: osvi.dw_build_number,
            ubr,
            display_version,
            edition_id,
            is_windows_11,
            arch: if cfg!(target_arch = "x86_64") {
                "x64".into()
            } else {
                std::env::consts::ARCH.into()
            },
        }
    }

    fn probe_memory() -> MemoryInfo {
        let mut installed_kb: u64 = 0;
        let has_installed = unsafe { GetPhysicallyInstalledSystemMemory(&mut installed_kb) } != 0;
        let installed_bytes = if has_installed {
            installed_kb.saturating_mul(1024)
        } else {
            0
        };

        let mut mem: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        mem.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        let ok = unsafe { GlobalMemoryStatusEx(&mut mem) } != 0;
        let (total_phys, avail_phys) = if ok {
            (mem.ullTotalPhys, mem.ullAvailPhys)
        } else {
            (0, 0)
        };
        let carveout = installed_bytes.saturating_sub(total_phys);

        MemoryInfo {
            installed_physical_ram_bytes: installed_bytes,
            installed_physical_ram_gib: bytes_to_gib(installed_bytes),
            os_visible_ram_bytes: total_phys,
            os_visible_ram_gib: bytes_to_gib(total_phys),
            os_available_ram_bytes: avail_phys,
            os_available_ram_gib: bytes_to_gib(avail_phys),
            estimated_uma_carveout_gib: bytes_to_gib(carveout),
        }
    }

    fn system_directory() -> String {
        let mut buf = vec![0u16; 260];
        let n = unsafe { GetSystemDirectoryW(buf.as_mut_ptr(), buf.len() as u32) } as usize;
        if n == 0 {
            return r"C:\Windows\System32".into();
        }
        if n >= buf.len() {
            buf.resize(n + 1, 0);
            let n2 = unsafe { GetSystemDirectoryW(buf.as_mut_ptr(), buf.len() as u32) } as usize;
            if n2 == 0 || n2 >= buf.len() {
                return r"C:\Windows\System32".into();
            }
            return String::from_utf16_lossy(&buf[..n2]);
        }
        String::from_utf16_lossy(&buf[..n])
    }

    fn probe_system32_dll(sysdir: &str, dll_name: &str) -> DllProbeInfo {
        let full = format!("{}\\{}", sysdir, dll_name);
        let meta = match std::fs::metadata(&full) {
            Ok(m) => m,
            Err(_) => {
                return DllProbeInfo {
                    present: false,
                    size_bytes: 0,
                    version: String::new(),
                }
            }
        };

        let mut version = String::new();
        let wpath = to_wide_null(&full);
        let mut dummy: u32 = 0;
        let visz = unsafe { GetFileVersionInfoSizeW(wpath.as_ptr(), &mut dummy) };
        if visz > 0 {
            let mut data = vec![0u8; visz as usize];
            if unsafe {
                GetFileVersionInfoW(wpath.as_ptr(), 0, visz, data.as_mut_ptr() as *mut c_void)
            } != 0
            {
                let mut ptr: *const c_void = null();
                let mut len: u32 = 0;
                let root = to_wide_null("\\");
                if unsafe {
                    VerQueryValueW(
                        data.as_ptr() as *const c_void,
                        root.as_ptr(),
                        &mut ptr,
                        &mut len,
                    )
                } != 0
                    && !ptr.is_null()
                    && (len as usize) >= std::mem::size_of::<VsFixedFileInfo>()
                {
                    let ffi = unsafe { &*(ptr as *const VsFixedFileInfo) };
                    version = format!(
                        "{}.{}.{}.{}",
                        (ffi.dw_file_version_ms >> 16) & 0xFFFF,
                        ffi.dw_file_version_ms & 0xFFFF,
                        (ffi.dw_file_version_ls >> 16) & 0xFFFF,
                        ffi.dw_file_version_ls & 0xFFFF
                    );
                }
            }
        }

        DllProbeInfo {
            present: true,
            size_bytes: meta.len(),
            version,
        }
    }

    fn probe_system_runtime() -> SystemRuntimeInfo {
        let sysdir = system_directory();
        let amdhip64_7_dll = probe_system32_dll(&sysdir, "amdhip64_7.dll");
        let rocm_kpack_dll = probe_system32_dll(&sysdir, "rocm_kpack.dll");
        let amd_comgr_3_dll = probe_system32_dll(&sysdir, "amd_comgr_3.dll");
        let amdhip64_6_dll = probe_system32_dll(&sysdir, "amdhip64_6.dll");
        let msvcp140 = probe_system32_dll(&sysdir, "msvcp140.dll");
        let vcruntime140 = probe_system32_dll(&sysdir, "vcruntime140.dll");
        let vcruntime140_1 = probe_system32_dll(&sysdir, "vcruntime140_1.dll");
        let vcredist_ready = msvcp140.present && vcruntime140.present && vcruntime140_1.present;

        // Check LoadLibraryExW(..., LOAD_LIBRARY_SEARCH_SYSTEM32) only when amdhip64_7.dll exists
        // and VC++ CRT is present (or pre-kpack driver without rocm_kpack.dll), avoiding false
        // "driver too old" misclassification on virgin Win11 missing VC++ Redistributable.
        let hip7_loadable = if amdhip64_7_dll.present && (vcredist_ready || !rocm_kpack_dll.present)
        {
            let h = unsafe {
                LoadLibraryExW(
                    to_wide_null("amdhip64_7.dll").as_ptr(),
                    null_mut(),
                    LOAD_LIBRARY_SEARCH_SYSTEM32,
                )
            };
            if !h.is_null() {
                unsafe {
                    FreeLibrary(h);
                }
                true
            } else {
                false
            }
        } else {
            false
        };

        let system_hip7_ready = hip7_loadable && amd_comgr_3_dll.present;

        SystemRuntimeInfo {
            system_hip7_ready,
            vcredist_ready,
            amdhip64_7_dll,
            rocm_kpack_dll,
            amd_comgr_3_dll,
            amdhip64_6_dll,
        }
    }

    fn probe_storage(target: Option<&Path>) -> Option<StorageProbeInfo> {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from(r"C:\"));
        let (query_path, display_volume, drive_letter) =
            resolve_storage_probe_target(target, &cwd);

        let mut free_avail: u64 = 0;
        let mut total_bytes: u64 = 0;
        let mut total_free: u64 = 0;
        let wvol = to_wide_null(&query_path.to_string_lossy());
        let ok = unsafe {
            GetDiskFreeSpaceExW(
                wvol.as_ptr(),
                &mut free_avail,
                &mut total_bytes,
                &mut total_free,
            )
        };
        if ok == 0 {
            return None;
        }

        // Metadata-only query (dwDesiredAccess=0) requires zero Administrator privileges.
        let incurs_seek_penalty = drive_letter.and_then(|c| {
            let dev = format!(r"\\.\{}:", c);
            let h = unsafe {
                CreateFileW(
                    to_wide_null(&dev).as_ptr(),
                    0,
                    FILE_SHARE_READ | FILE_SHARE_WRITE,
                    null(),
                    OPEN_EXISTING,
                    0,
                    null_mut(),
                )
            };
            if h == INVALID_HANDLE_VALUE || h.is_null() {
                return None;
            }
            let query = STORAGE_PROPERTY_QUERY {
                PropertyId: StorageDeviceSeekPenaltyProperty,
                QueryType: PropertyStandardQuery,
                AdditionalParameters: [0],
            };
            let mut out: DEVICE_SEEK_PENALTY_DESCRIPTOR = unsafe { std::mem::zeroed() };
            let mut returned: u32 = 0;
            let io_ok = unsafe {
                DeviceIoControl(
                    h,
                    IOCTL_STORAGE_QUERY_PROPERTY,
                    (&query as *const STORAGE_PROPERTY_QUERY) as *const c_void,
                    std::mem::size_of::<STORAGE_PROPERTY_QUERY>() as u32,
                    (&mut out as *mut DEVICE_SEEK_PENALTY_DESCRIPTOR) as *mut c_void,
                    std::mem::size_of::<DEVICE_SEEK_PENALTY_DESCRIPTOR>() as u32,
                    &mut returned,
                    null_mut(),
                )
            };
            unsafe {
                CloseHandle(h);
            }
            if io_ok != 0 && returned >= 9 {
                Some(out.IncursSeekPenalty != 0)
            } else {
                None
            }
        });

        Some(StorageProbeInfo {
            checked_path: display_volume,
            free_bytes: free_avail,
            free_gib: bytes_to_gib(free_avail),
            incurs_seek_penalty,
        })
    }

    unsafe fn com_release(obj: *mut c_void) {
        if obj.is_null() {
            return;
        }
        let vtbl = *(obj as *const *const *const c_void);
        let release: extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*vtbl.add(2));
        release(obj);
    }

    fn probe_gpus_dxgi() -> Vec<GpuAdapterInfo> {
        let mut gpus = Vec::new();
        let mut factory: *mut c_void = null_mut();
        let hr = unsafe { CreateDXGIFactory1(&IID_IDXGIFACTORY1, &mut factory) };
        if hr < 0 || factory.is_null() {
            return gpus;
        }

        unsafe {
            let f_vtbl = *(factory as *const *const *const c_void);
            // IDXGIFactory1Vtbl slot [12] = EnumAdapters1
            let enum_adapters1: extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32 =
                std::mem::transmute(*f_vtbl.add(12));

            let mut idx: u32 = 0;
            loop {
                let mut adapter: *mut c_void = null_mut();
                let ehr = enum_adapters1(factory, idx, &mut adapter);
                if ehr == DXGI_ERROR_NOT_FOUND || ehr < 0 || adapter.is_null() {
                    break;
                }

                let a_vtbl = *(adapter as *const *const *const c_void);
                // IDXGIAdapter1Vtbl slot [10] = GetDesc1
                let get_desc1: extern "system" fn(*mut c_void, *mut DxgiAdapterDesc1) -> i32 =
                    std::mem::transmute(*a_vtbl.add(10));

                let mut desc: DxgiAdapterDesc1 = std::mem::zeroed();
                if get_desc1(adapter, &mut desc) >= 0 {
                    let description = wide_buf_to_string(&desc.description);
                    let ded_vram = desc.dedicated_video_memory as u64;
                    let ded_sys = desc.dedicated_system_memory as u64;
                    let shared_sys = desc.shared_system_memory as u64;
                    let arch =
                        classify_gpu_with_description(desc.vendor_id, desc.device_id, &description);

                    gpus.push(GpuAdapterInfo {
                        index: idx,
                        description,
                        vendor_id: format!("0x{:04X}", desc.vendor_id),
                        vendor_name: vendor_name(desc.vendor_id).into(),
                        device_id: format!("0x{:04X}", desc.device_id),
                        subsys_id: format!("0x{:08X}", desc.sub_sys_id),
                        revision: desc.revision,
                        is_software: (desc.flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0,
                        dedicated_video_memory_bytes: ded_vram,
                        dedicated_video_memory_gib: bytes_to_gib(ded_vram),
                        dedicated_system_memory_bytes: ded_sys,
                        shared_system_memory_bytes: shared_sys,
                        shared_system_memory_gib: bytes_to_gib(shared_sys),
                        combined_gpu_budget_gib: bytes_to_gib(ded_vram.saturating_add(shared_sys)),
                        quma_arch: arch,
                    });
                }
                com_release(adapter);
                idx += 1;
            }
            com_release(factory);
        }
        gpus
    }

    pub fn run_probe_windows(target_disk_path: Option<&Path>) -> ProbeReport {
        let os = probe_os();
        let memory = probe_memory();
        let storage = probe_storage(target_disk_path);
        let system_runtime = probe_system_runtime();
        let gpus = probe_gpus_dxgi();
        let preflight =
            evaluate_preflight(&os, &memory, storage.as_ref(), &system_runtime, &gpus);

        ProbeReport {
            probe_version: PROBE_VERSION.into(),
            os,
            memory,
            system_runtime,
            gpus,
            storage,
            preflight,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gib_to_bytes(gib: f64) -> u64 {
        (gib * 1024.0 * 1024.0 * 1024.0).round() as u64
    }

    #[allow(clippy::too_many_arguments)]
    fn mock_env_custom(
        vendor_id: u32,
        device_id: u32,
        description: &str,
        uma_bytes: u64,
        shared_bytes: u64,
        phys_ram_gib: f64,
        os_ram_gib: f64,
        build: u32,
        runtime: SystemRuntimeInfo,
    ) -> PreflightSummary {
        let os = OsInfo {
            major: 10,
            minor: 0,
            build_number: build,
            ubr: 0,
            display_version: "25H2".into(),
            edition_id: "Professional".into(),
            is_windows_11: build >= WIN11_BUILD_FLOOR,
            arch: "x64".into(),
        };
        let memory = MemoryInfo {
            installed_physical_ram_bytes: gib_to_bytes(phys_ram_gib),
            installed_physical_ram_gib: phys_ram_gib,
            os_visible_ram_bytes: gib_to_bytes(os_ram_gib),
            os_visible_ram_gib: os_ram_gib,
            os_available_ram_bytes: gib_to_bytes(4.0),
            os_available_ram_gib: 4.0,
            estimated_uma_carveout_gib: (phys_ram_gib - os_ram_gib).max(0.0),
        };
        let storage = StorageProbeInfo {
            checked_path: "D:\\".into(),
            free_bytes: 100 * 1024 * 1024 * 1024,
            free_gib: 100.0,
            incurs_seek_penalty: Some(false),
        };
        let gpus = vec![GpuAdapterInfo {
            index: 0,
            description: description.into(),
            vendor_id: format!("0x{:04X}", vendor_id),
            vendor_name: vendor_name(vendor_id).into(),
            device_id: format!("0x{:04X}", device_id),
            subsys_id: "0x231817AA".into(),
            revision: 221,
            is_software: false,
            dedicated_video_memory_bytes: uma_bytes,
            dedicated_video_memory_gib: bytes_to_gib(uma_bytes),
            dedicated_system_memory_bytes: 0,
            shared_system_memory_bytes: shared_bytes,
            shared_system_memory_gib: bytes_to_gib(shared_bytes),
            combined_gpu_budget_gib: bytes_to_gib(uma_bytes.saturating_add(shared_bytes)),
            quma_arch: classify_gpu_with_description(vendor_id, device_id, description),
        }];
        evaluate_preflight(&os, &memory, Some(&storage), &runtime, &gpus)
    }

    fn mock_env_with_runtime(
        uma_bytes: u64,
        shared_bytes: u64,
        phys_ram_gib: f64,
        os_ram_gib: f64,
        build: u32,
        runtime: SystemRuntimeInfo,
    ) -> PreflightSummary {
        mock_env_custom(
            0x1002,
            0x15BF,
            "AMD Radeon Graphics",
            uma_bytes,
            shared_bytes,
            phys_ram_gib,
            os_ram_gib,
            build,
            runtime,
        )
    }

    fn ready_runtime() -> SystemRuntimeInfo {
        let ok_dll = DllProbeInfo {
            present: true,
            size_bytes: 1024,
            version: "1.0.0.0".into(),
        };
        SystemRuntimeInfo {
            system_hip7_ready: true,
            vcredist_ready: true,
            amdhip64_7_dll: ok_dll.clone(),
            rocm_kpack_dll: ok_dll.clone(),
            amd_comgr_3_dll: ok_dll.clone(),
            amdhip64_6_dll: ok_dll,
        }
    }

    fn mock_env(
        uma_bytes: u64,
        shared_bytes: u64,
        phys_ram_gib: f64,
        os_ram_gib: f64,
        build: u32,
    ) -> PreflightSummary {
        mock_env_with_runtime(
            uma_bytes,
            shared_bytes,
            phys_ram_gib,
            os_ram_gib,
            build,
            ready_runtime(),
        )
    }

    #[test]
    fn test_probe_version_matches_cargo_pkg_version() {
        assert_eq!(PROBE_VERSION, env!("CARGO_PKG_VERSION"));
        assert_ne!(PROBE_VERSION, "0.1.0");
    }

    #[test]
    fn test_pci_arch_mapping_all_targets() {
        assert_eq!(classify_gpu(0x1002, 0x164E).arch_id, "gfx1036");
        assert_eq!(classify_gpu(0x1002, 0x164E).support_status, "supported");
        assert_eq!(classify_gpu(0x1002, 0x13C0).arch_id, "gfx1036");
        assert_eq!(classify_gpu(0x1002, 0x13C0).support_status, "supported");
        assert_eq!(classify_gpu(0x1002, 0x1506).arch_id, "gfx1036");
        assert_eq!(classify_gpu(0x1002, 0x1506).support_status, "supported");
        assert_eq!(classify_gpu(0x1002, 0x15BF).arch_id, "gfx1103");
        assert_eq!(classify_gpu(0x1002, 0x15BF).support_status, "supported");
        assert_eq!(classify_gpu(0x1002, 0x15C8).arch_id, "gfx1103");
        assert_eq!(classify_gpu(0x1002, 0x1900).arch_id, "gfx1103");
        assert_eq!(classify_gpu(0x1002, 0x1900).support_status, "supported");
        assert_eq!(classify_gpu(0x1002, 0x1901).arch_id, "gfx1103");
        assert_eq!(classify_gpu(0x1002, 0x1901).support_status, "supported");
        assert_eq!(classify_gpu(0x1002, 0x150E).arch_id, "gfx1150");
        assert_eq!(classify_gpu(0x1002, 0x1586).arch_id, "gfx1151");
        assert_eq!(classify_gpu(0x1002, 0x1114).arch_id, "gfx1152");
        assert_eq!(classify_gpu(0x1002, 0x1902).arch_id, "gfx1153");
        assert_eq!(classify_gpu(0x1002, 0x1902).support_status, "coming_soon");
        assert_eq!(classify_gpu(0x1002, 0x1636).arch_id, "gfx90c");
        assert_eq!(classify_gpu(0x1002, 0x1638).support_status, "coming_soon");
        assert_eq!(classify_gpu(0x1002, 0x15E7).arch_id, "gfx90c");
        assert_eq!(classify_gpu(0x1002, 0x164C).arch_id, "gfx90c");
        assert_eq!(classify_gpu(0x8086, 0x9A60).arch_id, "xe_lp");
        assert_eq!(classify_gpu(0x8086, 0x46A6).support_status, "coming_soon");
        assert_eq!(classify_gpu(0x8086, 0xA7A0).arch_id, "xe_lp");
        assert_eq!(classify_gpu(0x1414, 0x008C).arch_id, "microsoft_warp");
    }

    #[test]
    fn test_amd_adapter_description_fallback_and_discrete_exclusions() {
        let m1 = classify_gpu_with_description(0x1002, 0x19FF, "AMD Radeon 780M Graphics");
        assert_eq!(m1.arch_id, "gfx1103");
        assert_eq!(m1.support_status, "supported");
        assert_eq!(m1.match_confidence, "name_fallback");

        let m2 = classify_gpu_with_description(0x1002, 0x19FE, "AMD Radeon(TM)  860M");
        assert_eq!(m2.arch_id, "gfx1152");
        assert_eq!(m2.support_status, "supported");
        assert_eq!(m2.match_confidence, "name_fallback");

        let m3 = classify_gpu_with_description(
            0x1002,
            0x19FD,
            "AMD Ryzen 7 PRO 8840U w/ RadeonT 780M Graphics",
        );
        assert_eq!(m3.arch_id, "gfx1103");
        assert_eq!(m3.support_status, "supported");

        let m4 = classify_gpu_with_description(0x1002, 0x19FC, "AMD Radeon 8065S Graphics");
        assert_eq!(m4.arch_id, "gfx1151");
        assert_eq!(m4.support_status, "supported");

        let m5 = classify_gpu_with_description(0x1002, 0x19FB, "AMD Radeon 890M Graphics");
        assert_eq!(m5.arch_id, "gfx1150");
        assert_eq!(m5.support_status, "supported");

        let m6 = classify_gpu_with_description(0x1002, 0x19F9, "AMD Radeon(TM) 610M");
        assert_eq!(m6.arch_id, "gfx1036");
        assert_eq!(m6.support_status, "supported");
        assert_eq!(m6.match_confidence, "name_fallback");

        // 820M (gfx1153) must NOT be classified as supported yet
        let k2e = classify_gpu_with_description(0x1002, 0x19FA, "AMD Radeon 820M Graphics");
        assert_eq!(k2e.arch_id, "gfx1153");
        assert_eq!(k2e.support_status, "coming_soon");

        // Discrete GPUs must be excluded even if a synthetic string mentions an iGPU-like token
        let dgpu_rx = classify_gpu_with_description(0x1002, 0x7480, "AMD Radeon RX 780M Test");
        assert_eq!(dgpu_rx.support_status, "unsupported");
        let dgpu_pro = classify_gpu_with_description(0x1002, 0x7448, "AMD Radeon PRO W7800");
        assert_eq!(dgpu_pro.support_status, "unsupported");
        let dgpu_instinct =
            classify_gpu_with_description(0x1002, 0x740F, "AMD Instinct Radeon 780M");
        assert_eq!(dgpu_instinct.support_status, "unsupported");
        // Non-AMD vendor never triggers AMD fallback
        let non_amd = classify_gpu_with_description(0x10DE, 0x19FF, "AMD Radeon 780M Graphics");
        assert_eq!(non_amd.support_status, "unsupported");
    }

    #[test]
    fn test_issue1_and_issue2_hawk_point_0x1900_32g_4g_uma_passes() {
        // Exact Issue #1/#2 user machine: Ryzen 7 8845H (0x1002:0x1900), 32 GiB RAM,
        // 3.91 GiB dedicated UMA + 13.90 GiB shared = 17.81 GiB combined.
        let pf = mock_env_custom(
            0x1002,
            0x1900,
            "AMD Radeon 780M Graphics",
            gib_to_bytes(3.91),
            gib_to_bytes(13.90),
            32.0,
            27.81,
            26_300,
            ready_runtime(),
        );
        assert_eq!(pf.status, "READY");
        assert!(pf.gpu_mem_ok);
        assert!(pf.uma_ok);
        assert!(pf.ram_ok);
        assert!(pf.os_ok);
        assert_eq!(pf.recommended_arch.as_deref(), Some("gfx1103"));
        assert!((pf.combined_gpu_mem_gib - 17.81).abs() < 0.02);
        assert!(!pf.diagnostics.iter().any(|d| d.contains("UMA_TOO_LOW")));
    }

    #[test]
    fn test_32g_512m_auto_uma_passes_combined_gate() {
        // 32 GiB RAM + 512 MiB Auto UMA: 0.41 GiB UMA + 15.65 GiB shared = 16.06 GiB combined -> READY
        let pf = mock_env_custom(
            0x1002,
            0x1900,
            "AMD Radeon 780M Graphics",
            gib_to_bytes(0.41),
            gib_to_bytes(15.65),
            32.0,
            31.31,
            26_200,
            ready_runtime(),
        );
        assert_eq!(pf.status, "READY");
        assert!(pf.gpu_mem_ok);
        assert!(pf.uma_ok);
        assert!(pf.ram_ok);
    }

    #[test]
    fn test_unknown_amd_pci_id_with_780m_name_fallback_passes_with_note() {
        let pf = mock_env_custom(
            0x1002,
            0x19FF,
            "AMD Radeon 780M Graphics",
            gib_to_bytes(3.91),
            gib_to_bytes(13.90),
            32.0,
            27.81,
            26_200,
            ready_runtime(),
        );
        assert_eq!(pf.status, "READY");
        assert_eq!(pf.recommended_arch.as_deref(), Some("gfx1103"));
        assert!(pf
            .diagnostics
            .iter()
            .any(|d| d.contains("GPU_NAME_FALLBACK")));
    }

    #[test]
    fn test_empirical_16g_8g_uma_11_74_gib_combined_passes() {
        // 16 GiB RAM / 8 GiB BIOS UMA: 7.91 GiB UMA + 3.83 GiB shared = 11.74 GiB combined -> READY
        let pf = mock_env(8_496_537_600, 4_110_043_136, 16.0, 7.66, 26_200);
        assert_eq!(pf.status, "READY");
        assert!(pf.gpu_mem_ok);
        assert!(pf.uma_ok);
        assert!(pf.ram_ok);
        assert!(pf.os_ok);
        assert_eq!(pf.recommended_arch.as_deref(), Some("gfx1103"));
    }

    #[test]
    fn test_16g_4g_uma_blocked_with_bilingual_bios_guidance() {
        // 16 GiB RAM / 4 GiB UMA: 3.91 + 5.83 = 9.74 GiB combined (< 11.0 GiB) -> BLOCKED
        let pf = mock_env(gib_to_bytes(3.91), gib_to_bytes(5.83), 16.0, 11.66, 26_200);
        assert_eq!(pf.status, "WARN_LOW_GPU_MEM");
        assert!(!pf.gpu_mem_ok);
        assert!(!pf.uma_ok);
        assert!(pf
            .diagnostics
            .iter()
            .any(|d| d.contains("UMA_TOO_LOW") && d.contains("BIOS") && d.contains("11.0")));
    }

    #[test]
    fn test_16g_6g_uma_blocked_strict_binary_11_gib_boundary() {
        // 16 GiB RAM / 6 GiB UMA: 5.91 + 4.83 = 10.74 GiB (11.53 decimal GB!) -> MUST STILL BLOCK
        let pf = mock_env(gib_to_bytes(5.91), gib_to_bytes(4.83), 16.0, 9.66, 26_200);
        assert_eq!(pf.status, "WARN_LOW_GPU_MEM");
        assert!(!pf.gpu_mem_ok);
        assert!(!pf.uma_ok);
        assert!(pf.diagnostics.iter().any(|d| d.contains("UMA_TOO_LOW")));
    }

    #[test]
    fn test_ram_and_win10_gates() {
        let low_ram = mock_env(8_496_537_600, 4_110_043_136, 12.0, 4.0, 26_200);
        assert_eq!(low_ram.status, "BLOCKED");
        assert!(!low_ram.ram_ok);

        let win10 = mock_env(8_496_537_600, 4_110_043_136, 16.0, 7.66, 19_045);
        assert_eq!(win10.status, "READY");
        assert!(win10.os_ok);
        assert!(win10.diagnostics.iter().any(|d| d.contains("OS_WIN10_UNTESTED")));
    }

    #[test]
    fn test_virgin_win11_missing_vcredist_distinguished_from_old_driver() {
        let mut rt = ready_runtime();
        rt.system_hip7_ready = false;
        rt.vcredist_ready = false;
        let pf = mock_env_with_runtime(8_496_537_600, 4_110_043_136, 16.0, 7.66, 26_200, rt);
        assert!(pf
            .diagnostics
            .iter()
            .any(|d| d.contains("VCREDIST_MISSING") && d.contains("vc_redist.x64.exe")));
        assert!(!pf.diagnostics.iter().any(|d| d.contains("HIP_DRIVER_TOO_OLD")));
    }

    #[cfg(windows)]
    #[test]
    fn test_storage_path_resolution_handles_relative_nonexistent_and_extended_prefix() {
        let cwd = Path::new(r"D:\workspace\Quma");
        let (q1, v1, d1) = resolve_storage_probe_target(Some(Path::new(r".\data\new")), cwd);
        assert_eq!(q1, PathBuf::from(r"D:\"));
        assert_eq!(v1, r"D:\");
        assert_eq!(d1, Some('D'));

        let (q2, v2, d2) =
            resolve_storage_probe_target(Some(Path::new(r"\\?\E:\QumaData\sub")), cwd);
        assert_eq!(q2, PathBuf::from(r"E:\"));
        assert_eq!(v2, r"E:\");
        assert_eq!(d2, Some('E'));

        let (q3, v3, d3) = resolve_storage_probe_target(None, Path::new(r"c:\users\test"));
        assert_eq!(q3, PathBuf::from(r"C:\"));
        assert_eq!(v3, r"C:\");
        assert_eq!(d3, Some('C'));
    }
}
