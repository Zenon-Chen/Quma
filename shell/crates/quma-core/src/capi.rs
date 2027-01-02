// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! 1:1 Rust FFI bindings for Quma Pure Engine C ABI (`engine/quma_capi.h`, v1.1 = 0x00010001).

use std::ffi::{c_char, c_void, CStr};

pub const QUMA_CAPI_ABI_MAJOR: u32 = 1;
pub const QUMA_CAPI_ABI_MINOR: u32 = 1;
pub const QUMA_CAPI_ABI_VERSION: u32 = ((QUMA_CAPI_ABI_MAJOR & 0xFFFF) << 16) | (QUMA_CAPI_ABI_MINOR & 0xFFFF);
pub const QUMA_GEN_PARAMS_V1_0_SIZE: usize = 48;

#[inline]
pub const fn quma_abi_version_major(ver: u32) -> u32 {
    (ver >> 16) & 0xFFFF
}

#[inline]
pub const fn quma_abi_version_minor(ver: u32) -> u32 {
    ver & 0xFFFF
}

/// Opaque engine handle pointer (`typedef struct QumaEngineOpaque * QumaEngineHandle`).
#[repr(C)]
pub struct QumaEngineOpaque {
    _private: [u8; 0],
}
pub type QumaEngineHandle = *mut QumaEngineOpaque;

// QumaStatus codes
pub const QUMA_OK: i32 = 0;
pub const QUMA_ERR_INVALID_ARG: i32 = -1;
pub const QUMA_ERR_ABI_MISMATCH: i32 = -2;
pub const QUMA_ERR_IO: i32 = -3;
pub const QUMA_ERR_INVALID_FORMAT: i32 = -4;
pub const QUMA_ERR_OUT_OF_MEMORY: i32 = -5;
pub const QUMA_ERR_HIP_RUNTIME: i32 = -6;
pub const QUMA_ERR_CONTEXT_OVERFLOW: i32 = -7;
pub const QUMA_ERR_INVALID_TOKEN: i32 = -8;
pub const QUMA_ERR_BUSY: i32 = -9;
pub const QUMA_ERR_UNSUPPORTED: i32 = -10;
pub const QUMA_ERR_INTERNAL: i32 = -99;

// QumaSpecMode
pub const QUMA_SPEC_TREE: i32 = 0;
pub const QUMA_SPEC_CHAIN: i32 = 1;
pub const QUMA_SPEC_DISABLED: i32 = 2;

// QumaDraftMode
pub const QUMA_DRAFT_NONE: i32 = 0;
pub const QUMA_DRAFT_Q4_0: i32 = 1;
pub const QUMA_DRAFT_Q8_0: i32 = 2;
pub const QUMA_DRAFT_BF16: i32 = 3;

// QumaLogLevel
pub const QUMA_LOG_NONE: i32 = 0;
pub const QUMA_LOG_ERROR: i32 = 1;
pub const QUMA_LOG_WARN: i32 = 2;
pub const QUMA_LOG_INFO: i32 = 3;
pub const QUMA_LOG_DEBUG: i32 = 4;

// QumaFinishReason
pub const QUMA_FINISH_NONE: i32 = 0;
pub const QUMA_FINISH_EOS: i32 = 1;
pub const QUMA_FINISH_STOP_ID: i32 = 2;
pub const QUMA_FINISH_LENGTH: i32 = 3;
pub const QUMA_FINISH_CANCELLED: i32 = 4;
pub const QUMA_FINISH_CTX_LIMIT: i32 = 5;

// Capability bitmask flags
pub const QUMA_CAP_HIP_GRAPH: u64 = 1u64 << 0;
pub const QUMA_CAP_DFLASH2_CHAIN: u64 = 1u64 << 1;
pub const QUMA_CAP_DFLASH2_TREE: u64 = 1u64 << 2;
pub const QUMA_CAP_PREFIX_REUSE: u64 = 1u64 << 3;
pub const QUMA_CAP_UTF8_PATHS: u64 = 1u64 << 4;
pub const QUMA_CAP_TEMP_TOP_P: u64 = 1u64 << 5;
pub const QUMA_CAP_ASYNC_CANCEL: u64 = 1u64 << 6;
pub const QUMA_CAP_SPEC_SAMPLING: u64 = 1u64 << 7;
pub const QUMA_CAP_PENALTIES: u64 = 1u64 << 8;

// Device selection
pub const QUMA_DEVICE_AUTO: i32 = -1;

// Engine creation flags
pub const QUMA_ENGINE_FLAG_NONE: u32 = 0;
pub const QUMA_ENGINE_FLAG_LOG_STDERR: u32 = 1u32 << 0;
pub const QUMA_ENGINE_FLAG_PREWARM_GRAPHS: u32 = 1u32 << 1;

// Generation flags
pub const QUMA_GEN_FLAG_NONE: u32 = 0;
pub const QUMA_GEN_FLAG_GREEDY: u32 = 1u32 << 0;
pub const QUMA_GEN_FLAG_FORCE_RESET: u32 = 1u32 << 1;
pub const QUMA_GEN_FLAG_NO_DRAFT: u32 = 1u32 << 2;
pub const QUMA_GEN_FLAG_INCLUDE_STOP_TOKEN: u32 = 1u32 << 3;
pub const QUMA_GEN_FLAG_NO_DEFAULT_EOS: u32 = 1u32 << 4;

// Callbacks (`__cdecl` == `extern "C"` on x86_64 Windows)
pub type QumaLogCallback = Option<unsafe extern "C" fn(level: i32, msg: *const c_char, user_data: *mut c_void)>;
pub type QumaTokenCallback = Option<unsafe extern "C" fn(token_id: i32, user_data: *mut c_void) -> i32>;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QumaEngineConfig {
    pub struct_size: u32,
    pub abi_version: u32,
    pub model_path: *const c_char,
    pub ple_path: *const c_char,
    pub draft_path: *const c_char,
    pub device_id: i32,
    pub ctx_len: i32,
    pub draft_n: i32,
    pub draft_vocab: i32,
    pub spec_mode: i32,
    pub adapt: i32,
    pub use_graph: i32,
    pub log_level: i32,
    pub tree_temp: f32,
    pub moe_gu_scale: f32,
    pub moe_dn_scale: f32,
    pub flags: u32,
    pub log_callback: QumaLogCallback,
    pub log_user_data: *mut c_void,
}

impl Default for QumaEngineConfig {
    fn default() -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>() as u32,
            abi_version: QUMA_CAPI_ABI_VERSION,
            model_path: std::ptr::null(),
            ple_path: std::ptr::null(),
            draft_path: std::ptr::null(),
            device_id: QUMA_DEVICE_AUTO,
            ctx_len: 2048,
            draft_n: 8,
            draft_vocab: 0,
            spec_mode: QUMA_SPEC_TREE,
            adapt: 1,
            use_graph: 1,
            log_level: QUMA_LOG_WARN,
            tree_temp: 2.0,
            moe_gu_scale: 1.063,
            moe_dn_scale: 0.0,
            flags: QUMA_ENGINE_FLAG_NONE,
            log_callback: None,
            log_user_data: std::ptr::null_mut(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QumaEngineInfo {
    pub struct_size: u32,
    pub abi_version: u32,
    pub capabilities: u64,
    pub vram_total_bytes: u64,
    pub vram_free_bytes: u64,
    pub vocab_size: i32,
    pub max_ctx: i32,
    pub n_layers: i32,
    pub d_model: i32,
    pub eos_id: i32,
    pub ple_eos_id: i32,
    pub has_draft: i32,
    pub draft_mode: i32,
    pub spec_mode: i32,
    pub moe_mode: i32,
    pub committed_len: i32,
    pub gpu_cu_count: i32,
    pub gpu_name: [c_char; 128],
    pub gpu_arch: [c_char; 32],
}

impl Default for QumaEngineInfo {
    fn default() -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>() as u32,
            abi_version: 0,
            capabilities: 0,
            vram_total_bytes: 0,
            vram_free_bytes: 0,
            vocab_size: 0,
            max_ctx: 0,
            n_layers: 0,
            d_model: 0,
            eos_id: 0,
            ple_eos_id: 0,
            has_draft: 0,
            draft_mode: 0,
            spec_mode: 0,
            moe_mode: 0,
            committed_len: 0,
            gpu_cu_count: 0,
            gpu_name: [0; 128],
            gpu_arch: [0; 32],
        }
    }
}

impl QumaEngineInfo {
    pub fn gpu_name_str(&self) -> String {
        c_char_array_to_string(&self.gpu_name)
    }

    pub fn gpu_arch_str(&self) -> String {
        c_char_array_to_string(&self.gpu_arch)
    }
}

fn c_char_array_to_string(buf: &[c_char]) -> String {
    let bytes: Vec<u8> = buf
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Convert a possibly-null C string pointer to a Rust String safely.
pub unsafe fn cstr_to_string(ptr: *const c_char) -> String {
    if ptr.is_null() {
        String::new()
    } else {
        CStr::from_ptr(ptr).to_string_lossy().into_owned()
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QumaGenParams {
    pub struct_size: u32,
    pub flags: u32,
    pub max_new_tokens: i32,
    pub n_stop_ids: i32,
    pub stop_ids: *const i32,
    pub seed: u64,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub reserved: u32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub reserved2: u32,
}

impl Default for QumaGenParams {
    fn default() -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>() as u32,
            flags: QUMA_GEN_FLAG_NONE,
            max_new_tokens: 1024,
            n_stop_ids: 0,
            stop_ids: std::ptr::null(),
            seed: 0,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            reserved: 0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            reserved2: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QumaGenStats {
    pub struct_size: u32,
    pub finish_reason: i32,
    pub n_prompt: i32,
    pub n_prefix_reused: i32,
    pub n_prompt_eval: i32,
    pub n_generated: i32,
    pub n_spec_rounds: i32,
    pub stop_token_id: i32,
    pub committed_len: i32,
    pub reserved: u32,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub mean_accept: f64,
    pub vram_free_bytes: u64,
}

impl Default for QumaGenStats {
    fn default() -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>() as u32,
            finish_reason: QUMA_FINISH_NONE,
            n_prompt: 0,
            n_prefix_reused: 0,
            n_prompt_eval: 0,
            n_generated: 0,
            n_spec_rounds: 0,
            stop_token_id: -1,
            committed_len: 0,
            reserved: 0,
            prefill_ms: 0.0,
            decode_ms: 0.0,
            mean_accept: 0.0,
            vram_free_bytes: 0,
        }
    }
}

// Function pointer typedefs matching engine/quma_capi.h Section 6
pub type PfnQumaAbiVersion = unsafe extern "C" fn() -> u32;
pub type PfnQumaAbiCapabilities = unsafe extern "C" fn() -> u64;
pub type PfnQumaStatusString = unsafe extern "C" fn(status: i32) -> *const c_char;
pub type PfnQumaLastError = unsafe extern "C" fn(engine: QumaEngineHandle) -> *const c_char;
pub type PfnQumaEngineConfigDefault = unsafe extern "C" fn(out_config: *mut QumaEngineConfig);
pub type PfnQumaGenParamsDefault = unsafe extern "C" fn(out_params: *mut QumaGenParams);
pub type PfnQumaEngineCreate =
    unsafe extern "C" fn(config: *const QumaEngineConfig, out_engine: *mut QumaEngineHandle) -> i32;
pub type PfnQumaEngineDestroy = unsafe extern "C" fn(engine: QumaEngineHandle);
pub type PfnQumaEngineGetInfo =
    unsafe extern "C" fn(engine: QumaEngineHandle, out_info: *mut QumaEngineInfo) -> i32;
pub type PfnQumaSessionReset = unsafe extern "C" fn(engine: QumaEngineHandle) -> i32;
pub type PfnQumaEngineCancel = unsafe extern "C" fn(engine: QumaEngineHandle);
pub type PfnQumaGenerate = unsafe extern "C" fn(
    engine: QumaEngineHandle,
    prompt_ids: *const i32,
    n_prompt: i32,
    params: *const QumaGenParams,
    token_cb: QumaTokenCallback,
    user_data: *mut c_void,
    out_stats: *mut QumaGenStats,
) -> i32;

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn capi_struct_sizes_match_x64_header() {
        assert_eq!(QUMA_CAPI_ABI_VERSION, 0x0001_0001);
        assert_eq!(size_of::<QumaEngineConfig>(), 96);
        assert_eq!(size_of::<QumaEngineInfo>(), 240);
        assert_eq!(size_of::<QumaGenParams>(), 64);
        assert_eq!(size_of::<QumaGenStats>(), 72);

        // Strictly verify v1.0 prefix offsets remain untouched (backward compatibility)
        assert_eq!(offset_of!(QumaGenParams, struct_size), 0);
        assert_eq!(offset_of!(QumaGenParams, flags), 4);
        assert_eq!(offset_of!(QumaGenParams, max_new_tokens), 8);
        assert_eq!(offset_of!(QumaGenParams, n_stop_ids), 12);
        assert_eq!(offset_of!(QumaGenParams, stop_ids), 16);
        assert_eq!(offset_of!(QumaGenParams, seed), 24);
        assert_eq!(offset_of!(QumaGenParams, temperature), 32);
        assert_eq!(offset_of!(QumaGenParams, top_p), 36);
        assert_eq!(offset_of!(QumaGenParams, top_k), 40);
        assert_eq!(offset_of!(QumaGenParams, reserved), 44);
        assert_eq!(offset_of!(QumaGenParams, presence_penalty), QUMA_GEN_PARAMS_V1_0_SIZE);
        assert_eq!(offset_of!(QumaGenParams, frequency_penalty), 52);
        assert_eq!(offset_of!(QumaGenParams, repetition_penalty), 56);
        assert_eq!(offset_of!(QumaGenParams, reserved2), 60);
    }
}
