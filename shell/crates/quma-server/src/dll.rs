// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! GFX11 推理引擎 C ABI v1.0（`0x00010000`）的动态加载与实例管理。
//!
//! 实例、动态库和回调的生命周期约束：
//!   1. `QumaEngineInstance` and `QumaControlHandle` share `Arc<RwLock<Option<QumaEngineHandle>>>`.
//!      `QumaEngineInstance::drop` acquires the write lock, `.take()`s the handle, and runs
//!      `quma_engine_destroy()` while holding the write lock so no concurrent `/health` or
//!      `CancelOnDrop` caller can ever Use-After-Free the C++ engine pointer.
//!   2. `QumaEngineInstance` holds `Arc<QumaDll>` so `quma_engine_destroy()` ALWAYS completes
//!      BEFORE the final `Arc<QumaDll>` drops and calls `FreeLibrary()` (avoiding Windows
//!      loader-lock deadlock with `QumaPleReader`'s 15 worker threads).
//!   3. All `extern "C"` callbacks wrap Rust code in `std::panic::catch_unwind` so a panic
//!      can NEVER unwind across FFI into C++/HIP frames.

use anyhow::{anyhow, bail, Context, Result};
use quma_core::capi::*;
use std::ffi::{c_char, c_void, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
#[cfg(windows)]
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use tracing::{debug, error, info, warn};
#[cfg(windows)]
mod platform {
    use super::*;
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Foundation::{FreeLibrary, GetLastError, HMODULE};
    use windows_sys::Win32::System::LibraryLoader::{
        AddDllDirectory, GetProcAddress, LoadLibraryExW, RemoveDllDirectory,
        SetDefaultDllDirectories, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32,
    };

    fn to_wide_null(s: &OsStr) -> Vec<u16> {
        s.encode_wide().chain(std::iter::once(0)).collect()
    }

    /// Normalize canonicalized Windows paths safely for `LoadLibraryExW` / `AddDllDirectory`:
    /// - Converts `\\?\UNC\server\share\...` to `\\server\share\...` (preserving UNC shares!)
    /// - Strips `\\?\` only when the resulting path fits safely under `MAX_PATH` (< 248 chars);
    ///   keeps `\\?\` intact for long paths.
    pub(super) fn normalize_windows_load_path(path: &Path) -> PathBuf {
        let abs = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let s = abs.to_string_lossy();
        if let Some(unc_rest) = s.strip_prefix(r"\\?\UNC\") {
            let unc = format!(r"\\{unc_rest}");
            if unc.len() < 248 {
                return PathBuf::from(unc);
            }
            return abs;
        }
        if let Some(local_rest) = s.strip_prefix(r"\\?\") {
            if local_rest.len() < 248 {
                return PathBuf::from(local_rest);
            }
        }
        abs
    }

    pub(super) struct EngineLibrary {
        hmod: HMODULE,
        dll_dir_cookie: *mut c_void,
    }

    impl EngineLibrary {
        pub(super) fn open(dll_path: &Path, runtime_dir: Option<&Path>) -> Result<Self> {
            let clean_dll = normalize_windows_load_path(dll_path);
            if clean_dll.extension().is_none() {
                bail!(
                "engine DLL path '{}' has no '.dll' extension; Windows LoadLibraryExW would auto-append '.dll' and fail (error 126). Materialize to engines/<bundle>/<ver>/quma_engine.dll.",
                clean_dll.display()
            );
            }
            let dll_wide = to_wide_null(clean_dll.as_os_str());

            unsafe {
                let mut cookie: *mut c_void = std::ptr::null_mut();
                let flags = if let Some(rt_dir) = runtime_dir {
                    let clean_rt = normalize_windows_load_path(rt_dir);
                    let rt_wide = to_wide_null(clean_rt.as_os_str());
                    SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
                    cookie = AddDllDirectory(rt_wide.as_ptr());
                    if cookie.is_null() {
                        bail!(
                            "AddDllDirectory('{}') failed (Win32 error {})",
                            clean_rt.display(),
                            GetLastError()
                        );
                    }
                    LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS
                } else {
                    LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32
                };

                let hmod = LoadLibraryExW(dll_wide.as_ptr(), std::ptr::null_mut(), flags);
                if hmod.is_null() {
                    let err = GetLastError();
                    if !cookie.is_null() {
                        RemoveDllDirectory(cookie);
                    }
                    bail!(
                    "LoadLibraryExW('{}') failed (Win32 error {}). Ensure matching AMD Adrenalin HIP 6/7 runtime is installed in System32 or pass --runtime-dir.",
                    clean_dll.display(),
                    err
                );
                }

                Ok(Self {
                    hmod,
                    dll_dir_cookie: cookie,
                })
            }
        }

        pub(super) unsafe fn symbol<T: Copy>(&self, name: &'static CStr) -> Result<T> {
            let ptr = GetProcAddress(self.hmod, name.as_ptr().cast());
            if ptr.is_none() {
                bail!(
                    "quma_engine.dll missing required C ABI export '{}' (Win32 error {})",
                    name.to_string_lossy(),
                    GetLastError()
                );
            }
            assert_eq!(std::mem::size_of::<T>(), std::mem::size_of_val(&ptr));
            Ok(std::mem::transmute_copy(&ptr))
        }
    }

    impl Drop for EngineLibrary {
        fn drop(&mut self) {
            unsafe {
                FreeLibrary(self.hmod);
                if !self.dll_dir_cookie.is_null() {
                    RemoveDllDirectory(self.dll_dir_cookie);
                }
            }
        }
    }
}
#[cfg(target_os = "linux")]
mod platform {
    use super::*;
    use std::os::unix::ffi::OsStrExt;

    pub(super) struct EngineLibrary(*mut c_void);

    impl EngineLibrary {
        pub(super) fn open(path: &Path, runtime_dir: Option<&Path>) -> Result<Self> {
            if runtime_dir.is_some() {
                bail!("--runtime-dir is Windows-only; use the system ROCm runtime on Linux");
            }
            let path = path
                .canonicalize()
                .with_context(|| format!("resolving engine path '{}'", path.display()))?;
            let name = CString::new(path.as_os_str().as_bytes()).context("invalid engine path")?;
            unsafe {
                let handle = libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
                if handle.is_null() {
                    bail!("failed to load '{}': {}", path.display(), dl_error());
                }
                Ok(Self(handle))
            }
        }

        pub(super) unsafe fn symbol<T: Copy>(&self, name: &'static CStr) -> Result<T> {
            let _ = libc::dlerror();
            let ptr = libc::dlsym(self.0, name.as_ptr());
            if ptr.is_null() {
                bail!(
                    "missing required C ABI export '{}': {}",
                    name.to_string_lossy(),
                    dl_error()
                );
            }
            assert_eq!(std::mem::size_of::<T>(), std::mem::size_of_val(&ptr));
            Ok(std::mem::transmute_copy(&ptr))
        }
    }

    unsafe fn dl_error() -> String {
        let message = libc::dlerror();
        if message.is_null() {
            return "unknown dynamic loader error".into();
        }
        CStr::from_ptr(message).to_string_lossy().into_owned()
    }

    impl Drop for EngineLibrary {
        fn drop(&mut self) {
            unsafe { libc::dlclose(self.0) };
        }
    }
}

use platform::EngineLibrary;

unsafe extern "C" fn quma_log_bridge(level: i32, msg: *const c_char, _user_data: *mut c_void) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if msg.is_null() {
            return;
        }
        let text = CStr::from_ptr(msg).to_string_lossy();
        let trimmed = text.trim_end();
        if trimmed.is_empty() {
            return;
        }
        match level {
            QUMA_LOG_ERROR => error!(target: "quma_engine", "{trimmed}"),
            QUMA_LOG_WARN => warn!(target: "quma_engine", "{trimmed}"),
            QUMA_LOG_INFO => info!(target: "quma_engine", "{trimmed}"),
            _ => debug!(target: "quma_engine", "{trimmed}"),
        }
    }));
}

/// 已加载的推理引擎动态库及 12 个 C ABI 函数。
pub struct QumaDll {
    _library: EngineLibrary,
    pub abi_version: PfnQumaAbiVersion,
    pub abi_capabilities: PfnQumaAbiCapabilities,
    pub status_string: PfnQumaStatusString,
    pub last_error: PfnQumaLastError,
    pub engine_config_default: PfnQumaEngineConfigDefault,
    pub gen_params_default: PfnQumaGenParamsDefault,
    pub engine_create: PfnQumaEngineCreate,
    pub engine_destroy: PfnQumaEngineDestroy,
    pub engine_get_info: PfnQumaEngineGetInfo,
    pub session_reset: PfnQumaSessionReset,
    pub engine_cancel: PfnQumaEngineCancel,
    pub generate: PfnQumaGenerate,
}

unsafe impl Send for QumaDll {}
unsafe impl Sync for QumaDll {}

impl QumaDll {
    pub fn load(engine_path: &Path, runtime_dir: Option<&Path>) -> Result<Arc<Self>> {
        let library = EngineLibrary::open(engine_path, runtime_dir)?;
        unsafe {
            let dll = Self {
                abi_version: library.symbol(c"quma_abi_version")?,
                abi_capabilities: library.symbol(c"quma_abi_capabilities")?,
                status_string: library.symbol(c"quma_status_string")?,
                last_error: library.symbol(c"quma_last_error")?,
                engine_config_default: library.symbol(c"quma_engine_config_default")?,
                gen_params_default: library.symbol(c"quma_gen_params_default")?,
                engine_create: library.symbol(c"quma_engine_create")?,
                engine_destroy: library.symbol(c"quma_engine_destroy")?,
                engine_get_info: library.symbol(c"quma_engine_get_info")?,
                session_reset: library.symbol(c"quma_session_reset")?,
                engine_cancel: library.symbol(c"quma_engine_cancel")?,
                generate: library.symbol(c"quma_generate")?,
                _library: library,
            };
            let ver = (dll.abi_version)();
            if quma_abi_version_major(ver) != QUMA_CAPI_ABI_MAJOR {
                bail!(
                    "ERR_ABI_MISMATCH: engine ABI version is 0x{:08X} ({}.{}), expected major {}",
                    ver,
                    quma_abi_version_major(ver),
                    quma_abi_version_minor(ver),
                    QUMA_CAPI_ABI_MAJOR
                );
            }

            let caps = (dll.abi_capabilities)();
            info!(
                "Loaded '{}' (ABI v{}.{} = 0x{:08X}, caps = 0x{:X})",
                engine_path.display(),
                quma_abi_version_major(ver),
                quma_abi_version_minor(ver),
                ver,
                caps
            );

            Ok(Arc::new(dll))
        }
    }

    pub fn format_status(&self, status: i32, handle: QumaEngineHandle) -> String {
        unsafe {
            let st_str = cstr_to_string((self.status_string)(status));
            let err_str = cstr_to_string((self.last_error)(handle));
            if err_str.is_empty() {
                format!("{st_str} ({status})")
            } else {
                format!("{st_str} ({status}): {err_str}")
            }
        }
    }
}

/// Parameters for instantiating a live `QumaEngineInstance`.
#[derive(Debug, Clone)]
pub struct EngineLaunchConfig {
    pub model_path: String,
    pub ple_path: Option<String>,
    pub draft_path: Option<String>,
    pub device_id: i32,
    pub ctx_len: i32,
    pub draft_n: i32,
    pub draft_vocab: i32,
    pub spec_mode: i32,
    pub adapt: bool,
    pub use_graph: bool,
    pub log_level: i32,
    pub tree_temp: f32,
    pub moe_gu_scale: f32,
    pub moe_dn_scale: f32,
    pub flags: u32,
}

/// Send+Sync wrapper around raw `QumaEngineHandle` guarded by an `RwLock<Option<...>>`.
struct SharedHandleSlot(Option<QumaEngineHandle>);
unsafe impl Send for SharedHandleSlot {}
unsafe impl Sync for SharedHandleSlot {}

/// Thread-safe handle view permitting ONLY lock-free `cancel()` and busy-safe `get_info()`.
/// Protected by `RwLock<SharedHandleSlot>` so shutdown/panic can NEVER cause a Use-After-Free.
#[derive(Clone)]
pub struct QumaControlHandle {
    dll: Arc<QumaDll>,
    slot: Arc<RwLock<SharedHandleSlot>>,
}

impl QumaControlHandle {
    /// Async cancel (safe to call from HTTP disconnect watcher thread; no-op after engine destroy).
    pub fn cancel(&self) {
        if let Ok(guard) = self.slot.read() {
            if let Some(h) = guard.0 {
                unsafe { (self.dll.engine_cancel)(h) };
            }
        }
    }

    /// Busy-safe live metadata & VRAM snapshot (safe to call from `/health` during streaming).
    pub fn get_info(&self) -> Result<QumaEngineInfo> {
        let guard = self
            .slot
            .read()
            .map_err(|_| anyhow!("engine control handle lock poisoned"))?;
        let Some(h) = guard.0 else {
            bail!("engine instance is shut down");
        };
        let mut info = QumaEngineInfo::default();
        let st = unsafe { (self.dll.engine_get_info)(h, &mut info) };
        if st != QUMA_OK {
            return Err(anyhow!("{}", self.dll.format_status(st, h)));
        }
        Ok(info)
    }

    pub fn abi_version(&self) -> u32 {
        unsafe { (self.dll.abi_version)() }
    }
}

/// Exclusive owner of a live `QumaEngineHandle` (lives strictly on the dedicated GPU worker thread).
pub struct QumaEngineInstance {
    dll: Arc<QumaDll>,
    handle: QumaEngineHandle,
    slot: Arc<RwLock<SharedHandleSlot>>,
}

unsafe impl Send for QumaEngineInstance {}

impl QumaEngineInstance {
    pub fn create(dll: Arc<QumaDll>, cfg: &EngineLaunchConfig) -> Result<Self> {
        let c_model = CString::new(cfg.model_path.as_str())
            .context("model_path contains interior NUL byte")?;
        let c_ple = match &cfg.ple_path {
            Some(p) if !p.is_empty() => {
                Some(CString::new(p.as_str()).context("ple_path contains interior NUL byte")?)
            }
            _ => None,
        };
        let c_draft = match &cfg.draft_path {
            Some(p) if !p.is_empty() => {
                Some(CString::new(p.as_str()).context("draft_path contains interior NUL byte")?)
            }
            _ => None,
        };

        let mut raw = QumaEngineConfig::default();
        unsafe { (dll.engine_config_default)(&mut raw) };
        raw.struct_size = std::mem::size_of::<QumaEngineConfig>() as u32;
        raw.abi_version = QUMA_CAPI_ABI_VERSION;
        raw.model_path = c_model.as_ptr();
        raw.ple_path = c_ple.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());
        raw.draft_path = c_draft.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());
        raw.device_id = cfg.device_id;
        raw.ctx_len = cfg.ctx_len;
        raw.draft_n = cfg.draft_n;
        raw.draft_vocab = cfg.draft_vocab;
        raw.spec_mode = cfg.spec_mode;
        raw.adapt = if cfg.adapt { 1 } else { 0 };
        raw.use_graph = if cfg.use_graph { 1 } else { 0 };
        raw.log_level = cfg.log_level;
        raw.tree_temp = cfg.tree_temp;
        raw.moe_gu_scale = cfg.moe_gu_scale;
        raw.moe_dn_scale = cfg.moe_dn_scale;
        raw.flags = cfg.flags;
        raw.log_callback = Some(quma_log_bridge);
        raw.log_user_data = std::ptr::null_mut();

        let mut handle: QumaEngineHandle = std::ptr::null_mut();
        let st = unsafe { (dll.engine_create)(&raw, &mut handle) };
        if st != QUMA_OK || handle.is_null() {
            bail!(
                "quma_engine_create failed: {}",
                dll.format_status(st, std::ptr::null_mut())
            );
        }

        let slot = Arc::new(RwLock::new(SharedHandleSlot(Some(handle))));
        Ok(Self { dll, handle, slot })
    }

    /// Create a thread-safe, UAF-safe control handle.
    pub fn control_handle(&self) -> QumaControlHandle {
        QumaControlHandle {
            dll: Arc::clone(&self.dll),
            slot: Arc::clone(&self.slot),
        }
    }

    pub fn get_info(&self) -> Result<QumaEngineInfo> {
        let mut info = QumaEngineInfo::default();
        let st = unsafe { (self.dll.engine_get_info)(self.handle, &mut info) };
        if st != QUMA_OK {
            bail!("{}", self.dll.format_status(st, self.handle));
        }
        Ok(info)
    }

    pub fn reset_session(&mut self) -> Result<()> {
        let st = unsafe { (self.dll.session_reset)(self.handle) };
        if st != QUMA_OK {
            bail!("{}", self.dll.format_status(st, self.handle));
        }
        Ok(())
    }

    pub fn default_gen_params(&self) -> QumaGenParams {
        let mut params = QumaGenParams::default();
        unsafe { (self.dll.gen_params_default)(&mut params) };
        params
    }

    /// Invoke `quma_generate` synchronously with a panic-isolated Rust token closure.
    /// Returning `false` from `on_token` (or catching a panic) immediately cancels generation (`1`).
    pub fn generate<F>(
        &mut self,
        prompt_ids: &[i32],
        params: &QumaGenParams,
        mut on_token: F,
    ) -> Result<QumaGenStats, (i32, String)>
    where
        F: FnMut(i32) -> bool,
    {
        unsafe extern "C" fn trampoline<F: FnMut(i32) -> bool>(
            token_id: i32,
            user_data: *mut c_void,
        ) -> i32 {
            let res = catch_unwind(AssertUnwindSafe(|| {
                let cb = &mut *(user_data as *mut F);
                cb(token_id)
            }));
            match res {
                Ok(true) => 0,
                Ok(false) => 1,
                Err(_) => {
                    error!("Caught panic inside quma_token_callback FFI boundary -> cancelling generation");
                    1
                }
            }
        }

        let mut stats = QumaGenStats::default();
        let st = unsafe {
            (self.dll.generate)(
                self.handle,
                prompt_ids.as_ptr(),
                prompt_ids.len() as i32,
                params,
                Some(trampoline::<F>),
                (&mut on_token as *mut F) as *mut c_void,
                &mut stats,
            )
        };
        if st != QUMA_OK {
            return Err((st, self.dll.format_status(st, self.handle)));
        }
        Ok(stats)
    }
}

impl Drop for QumaEngineInstance {
    fn drop(&mut self) {
        // Acquire exclusive write lock across quma_engine_destroy so every in-flight
        // QumaControlHandle::get_info()/cancel() finishes BEFORE the C++ object is freed.
        let mut guard = match self.slot.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(h) = guard.0.take() {
            info!("Destroying Quma engine instance...");
            unsafe { (self.dll.engine_destroy)(h) };
        }
        self.handle = std::ptr::null_mut();
        drop(guard);
        // `self.dll` Arc drops AFTER `quma_engine_destroy` completes!
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(windows)]
    fn normalize_windows_load_path_preserves_unc_and_long() {
        use super::platform::normalize_windows_load_path;
        // Standard short local path strips \\?\
        let p = Path::new(r"\\?\C:\Quma\quma_engine.dll");
        let n = normalize_windows_load_path(p);
        assert_eq!(n, PathBuf::from(r"C:\Quma\quma_engine.dll"));

        // UNC path preserves \\server\share prefix
        let unc = Path::new(r"\\?\UNC\fileserver\share\quma_engine.dll");
        let nu = normalize_windows_load_path(unc);
        assert_eq!(nu, PathBuf::from(r"\\fileserver\share\quma_engine.dll"));

        // Long path (>= 248 chars) preserves \\?\
        let long_str = format!(r"\\?\C:\{}\quma_engine.dll", "a".repeat(250));
        let nl = normalize_windows_load_path(Path::new(&long_str));
        assert!(nl.to_string_lossy().starts_with(r"\\?\"));
    }

    #[test]
    fn ffi_trampoline_catches_panic_without_unwinding() {
        fn run_trampoline<F: FnMut(i32) -> bool>(mut f: F) -> i32 {
            unsafe extern "C" fn test_trampoline<F: FnMut(i32) -> bool>(
                token_id: i32,
                user_data: *mut c_void,
            ) -> i32 {
                let res = catch_unwind(AssertUnwindSafe(|| {
                    let cb = &mut *(user_data as *mut F);
                    cb(token_id)
                }));
                match res {
                    Ok(true) => 0,
                    Ok(false) | Err(_) => 1,
                }
            }
            unsafe { test_trampoline::<F>(42, (&mut f as *mut F) as *mut c_void) }
        }
        let rc = run_trampoline(|_tid: i32| -> bool {
            panic!("simulated callback panic");
        });
        assert_eq!(rc, 1, "caught panic must cleanly return cancel (1)");
    }
}
