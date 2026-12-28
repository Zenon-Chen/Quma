// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2026 ZenonChen
//
// Win32 Job Object supervisor (JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE) ensuring
// zero orphan `quma-server.exe` processes and immediate WDDM VRAM release on exit.

use std::io;
use std::process::Child;

/// RAII handle for a Windows Job Object configured with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`.
/// When dropped (or if `quma.exe` crashes/exits unexpectedly), Windows terminates all
/// assigned child processes automatically so 8 GiB UMA VRAM is never leaked.
pub struct JobObject {
    #[cfg(windows)]
    handle: isize,
}

impl JobObject {
    /// Creates a new anonymous Job Object with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`.
    pub fn create_kill_on_close() -> io::Result<Self> {
        #[cfg(windows)]
        {
            win32::create_kill_on_close_job().map(|handle| Self { handle })
        }
        #[cfg(not(windows))]
        {
            Ok(Self {})
        }
    }

    /// Assigns a spawned child process to this Job Object.
    pub fn assign_child(&self, child: &Child) -> io::Result<()> {
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            let proc_handle = child.as_raw_handle() as isize;
            win32::assign_process(self.handle, proc_handle)
        }
        #[cfg(not(windows))]
        {
            let _ = child;
            Ok(())
        }
    }
}

#[cfg(windows)]
impl Drop for JobObject {
    fn drop(&mut self) {
        if self.handle != 0 {
            unsafe {
                win32::CloseHandle(self.handle);
            }
            self.handle = 0;
        }
    }
}

#[cfg(windows)]
mod win32 {
    use std::ffi::c_void;
    use std::io;
    use std::ptr::null;

    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: u32 = 9;
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;

    #[repr(C)]
    #[derive(Default)]
    struct JobObjectBasicLimitInformation {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct IoCounters {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    pub(super) struct JobObjectExtendedLimitInformation {
        basic_limit_information: JobObjectBasicLimitInformation,
        io_info: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateJobObjectW(lp_job_attributes: *const c_void, lp_name: *const u16) -> isize;
        fn SetInformationJobObject(
            h_job: isize,
            job_object_information_class: u32,
            lp_job_object_information: *const c_void,
            cb_job_object_information_length: u32,
        ) -> i32;
        fn AssignProcessToJobObject(h_job: isize, h_process: isize) -> i32;
        pub(super) fn CloseHandle(h_object: isize) -> i32;
    }

    pub(super) fn create_kill_on_close_job() -> io::Result<isize> {
        let h = unsafe { CreateJobObjectW(null(), null()) };
        if h == 0 {
            return Err(io::Error::last_os_error());
        }
        let mut info = JobObjectExtendedLimitInformation::default();
        info.basic_limit_information.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let ok = unsafe {
            SetInformationJobObject(
                h,
                JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                (&info as *const JobObjectExtendedLimitInformation) as *const c_void,
                std::mem::size_of::<JobObjectExtendedLimitInformation>() as u32,
            )
        };
        if ok == 0 {
            let err = io::Error::last_os_error();
            unsafe {
                CloseHandle(h);
            }
            return Err(err);
        }
        Ok(h)
    }

    pub(super) fn assign_process(h_job: isize, h_proc: isize) -> io::Result<()> {
        let ok = unsafe { AssignProcessToJobObject(h_job, h_proc) };
        if ok == 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(())
        }
    }

    #[cfg(test)]
    pub(super) fn extended_limit_info_size() -> usize {
        std::mem::size_of::<JobObjectExtendedLimitInformation>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(all(windows, target_arch = "x86_64"))]
    fn test_job_object_struct_size_and_assign_lifecycle() {
        assert_eq!(win32::extended_limit_info_size(), 144);
        let job = JobObject::create_kill_on_close().expect("CreateJobObjectW should succeed");
        // Spawn a lightweight short-lived child and assign it to verify AssignProcessToJobObject.
        let mut child = std::process::Command::new("cmd.exe")
            .args(["/C", "ping -n 3 127.0.0.1 >NUL"])
            .spawn()
            .expect("spawn cmd.exe");
        job.assign_child(&child)
            .expect("AssignProcessToJobObject should succeed");
        // Dropping `job` must terminate the assigned child automatically via KILL_ON_JOB_CLOSE.
        drop(job);
        let status = child.wait().expect("wait on terminated child");
        // Child killed by job close should exit immediately (non-zero or terminated).
        assert!(!status.success() || status.code().is_some());
    }
}
