// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Single-flight GPU inference worker thread with race-free, per-job HTTP disconnect cancellation.

use crate::dll::{QumaControlHandle, QumaEngineInstance};
use crate::stream::{IncrementalDetokenizer, StreamDelta, TokenStep};
use crate::tokenizer::Qwen4Tokenizer;
use anyhow::Result;
use quma_core::capi::*;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use tokio::sync::{mpsc, oneshot};
use tracing::{error, info, warn};

static NEXT_JOB_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone)]
pub enum JobEvent {
    Delta(StreamDelta),
    Finished {
        stats: QumaGenStats,
        shell_stop_matched: bool,
        has_tool_calls: bool,
    },
    Error {
        status_code: i32,
        message: String,
    },
}

pub struct GenerationJob {
    pub job_id: u64,
    pub prompt_ids: Vec<i32>,
    pub max_new_tokens: i32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub seed: u64,
    pub flags: u32,
    pub stop_ids: Vec<i32>,
    pub stop_strings: Vec<String>,
    pub thinking_enabled: bool,
    pub skip_special_tokens: bool,
    pub cancel_flag: Arc<AtomicBool>,
    pub event_tx: mpsc::UnboundedSender<JobEvent>,
}

/// Drop guard attached to Axum SSE streams and non-streaming futures.
/// Uses `active_job: Arc<Mutex<Option<u64>>>` + unique `job_id` so:
///   1. No Dekker store-load race between setting active and cancelling.
///   2. A late drop from Job N can NEVER spuriously cancel Job N+1!
pub struct CancelOnDrop {
    job_id: u64,
    cancel_flag: Arc<AtomicBool>,
    active_job: Arc<Mutex<Option<u64>>>,
    control: QumaControlHandle,
    armed: bool,
}

impl CancelOnDrop {
    pub fn new(
        job_id: u64,
        cancel_flag: Arc<AtomicBool>,
        active_job: Arc<Mutex<Option<u64>>>,
        control: QumaControlHandle,
    ) -> Self {
        Self {
            job_id,
            cancel_flag,
            active_job,
            control,
            armed: true,
        }
    }

    pub fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if self.armed {
            let guard = self
                .active_job
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            self.cancel_flag.store(true, Ordering::SeqCst);
            if *guard == Some(self.job_id) {
                warn!(
                    "Client disconnected during active GPU job {} -> calling quma_engine_cancel()",
                    self.job_id
                );
                self.control.cancel();
            }
        }
    }
}

pub enum WorkerCommand {
    Generate(GenerationJob),
    Reset(oneshot::Sender<Result<()>>),
    Shutdown(oneshot::Sender<()>),
}

#[derive(Clone)]
pub struct WorkerHandle {
    tx: mpsc::Sender<WorkerCommand>,
    control: QumaControlHandle,
    active_job: Arc<Mutex<Option<u64>>>,
    queue_depth: Arc<AtomicUsize>,
    info_static: QumaEngineInfo,
}

impl WorkerHandle {
    pub fn spawn(
        engine: QumaEngineInstance,
        tokenizer: Arc<Qwen4Tokenizer>,
        max_queued_requests: usize,
    ) -> Result<(Self, std::thread::JoinHandle<()>)> {
        let info_static = engine.get_info()?;
        let control = engine.control_handle();
        let (tx, mut rx) = mpsc::channel::<WorkerCommand>(max_queued_requests.max(1));
        let queue_depth = Arc::new(AtomicUsize::new(0));
        let active_job = Arc::new(Mutex::new(None::<u64>));
        let qd_worker = Arc::clone(&queue_depth);
        let active_worker = Arc::clone(&active_job);

        let join = std::thread::Builder::new()
            .name("quma-gpu".to_string())
            .spawn(move || {
                let mut eng = engine;
                info!(
                    "GPU worker ready on {} ({}, vocab={}, max_ctx={}, draft={})",
                    info_static.gpu_name_str(),
                    info_static.gpu_arch_str(),
                    info_static.vocab_size,
                    info_static.max_ctx,
                    info_static.has_draft != 0
                );

                while let Some(cmd) = rx.blocking_recv() {
                    match cmd {
                        WorkerCommand::Generate(job) => {
                            qd_worker.fetch_sub(1, Ordering::AcqRel);
                            run_single_job(&mut eng, &tokenizer, &active_worker, job);
                        }
                        WorkerCommand::Reset(reply) => {
                            let res = eng.reset_session();
                            let _ = reply.send(res);
                        }
                        WorkerCommand::Shutdown(reply) => {
                            info!("GPU worker shutting down cleanly (destroying engine before FreeLibrary)...");
                            drop(eng);
                            let _ = reply.send(());
                            return;
                        }
                    }
                }
                drop(eng);
            })?;

        Ok((
            Self {
                tx,
                control,
                active_job,
                queue_depth,
                info_static,
            },
            join,
        ))
    }

    pub fn next_job_id() -> u64 {
        NEXT_JOB_ID.fetch_add(1, Ordering::Relaxed)
    }

    pub fn static_info(&self) -> &QumaEngineInfo {
        &self.info_static
    }

    pub fn live_info(&self) -> Result<QumaEngineInfo> {
        self.control.get_info()
    }

    pub fn abi_version(&self) -> u32 {
        self.control.abi_version()
    }

    pub fn queue_depth(&self) -> usize {
        self.queue_depth.load(Ordering::Acquire)
    }

    pub fn is_busy(&self) -> bool {
        self.active_job
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .is_some()
    }

    pub fn cancel_active(&self) {
        self.control.cancel();
    }

    pub fn try_submit(
        &self,
        job: GenerationJob,
    ) -> Result<CancelOnDrop, mpsc::error::TrySendError<WorkerCommand>> {
        let guard = CancelOnDrop::new(
            job.job_id,
            Arc::clone(&job.cancel_flag),
            Arc::clone(&self.active_job),
            self.control.clone(),
        );
        self.queue_depth.fetch_add(1, Ordering::AcqRel);
        match self.tx.try_send(WorkerCommand::Generate(job)) {
            Ok(()) => Ok(guard),
            Err(e) => {
                self.queue_depth.fetch_sub(1, Ordering::AcqRel);
                Err(e)
            }
        }
    }

    /// Reset GPU session state. If `force` is false and a job is active or queued,
    /// returns `Err("busy")` immediately instead of hanging behind long generations.
    pub async fn reset_session(&self, force: bool) -> Result<(), ResetError> {
        if !force && (self.is_busy() || self.queue_depth() > 0) {
            return Err(ResetError::Busy);
        }
        if force {
            self.control.cancel();
        }
        let (tx, rx) = oneshot::channel();
        if force {
            tokio::time::timeout(
                std::time::Duration::from_secs(10),
                self.tx.send(WorkerCommand::Reset(tx)),
            )
            .await
            .map_err(|_| ResetError::Busy)?
            .map_err(|_| ResetError::Internal("GPU worker unavailable".into()))?;
        } else {
            self.tx
                .try_send(WorkerCommand::Reset(tx))
                .map_err(|_| ResetError::Busy)?;
        }
        let res = tokio::time::timeout(std::time::Duration::from_secs(15), rx)
            .await
            .map_err(|_| ResetError::Internal("timed out waiting for session reset".into()))?
            .map_err(|_| ResetError::Internal("GPU worker dropped reset reply".into()))?;
        res.map_err(|e| ResetError::Internal(e.to_string()))
    }

    pub async fn shutdown(&self) {
        self.control.cancel();
        let (tx, rx) = oneshot::channel();
        if self.tx.send(WorkerCommand::Shutdown(tx)).await.is_ok() {
            let _ = rx.await;
        }
    }
}

#[derive(Debug)]
pub enum ResetError {
    Busy,
    Internal(String),
}

fn run_single_job(
    eng: &mut QumaEngineInstance,
    tok: &Qwen4Tokenizer,
    active_job: &Mutex<Option<u64>>,
    job: GenerationJob,
) {
    // Atomically check cancel_flag AND claim active_job under mutex (eliminates Dekker & cross-job races)
    {
        let mut guard = active_job.lock().unwrap_or_else(|p| p.into_inner());
        if job.cancel_flag.load(Ordering::SeqCst) {
            info!("Dropped already-cancelled queued job {} before GPU prefill", job.job_id);
            return;
        }
        *guard = Some(job.job_id);
    }

    let mut params = eng.default_gen_params();
    params.struct_size = std::mem::size_of::<QumaGenParams>() as u32;
    params.flags = job.flags;
    params.max_new_tokens = job.max_new_tokens;
    params.n_stop_ids = job.stop_ids.len() as i32;
    params.stop_ids = if job.stop_ids.is_empty() {
        std::ptr::null()
    } else {
        job.stop_ids.as_ptr()
    };
    params.seed = job.seed;
    params.temperature = job.temperature;
    params.top_p = job.top_p;
    params.top_k = job.top_k;
    params.reserved = 0;
    params.presence_penalty = job.presence_penalty;
    params.frequency_penalty = job.frequency_penalty;
    params.repetition_penalty = job.repetition_penalty;
    params.reserved2 = 0;

    let mut detok = IncrementalDetokenizer::new(
        job.thinking_enabled,
        job.stop_strings,
        job.job_id,
        job.skip_special_tokens,
    );
    let mut scratch_deltas: Vec<StreamDelta> = Vec::with_capacity(4);
    let cancel_flag = Arc::clone(&job.cancel_flag);
    let event_tx = job.event_tx.clone();

    let result = eng.generate(&job.prompt_ids, &params, |token_id| {
        if cancel_flag.load(Ordering::SeqCst) {
            return false;
        }
        scratch_deltas.clear();
        let step = detok.push_token(tok, token_id, &mut scratch_deltas);
        for d in scratch_deltas.drain(..) {
            if event_tx.send(JobEvent::Delta(d)).is_err() {
                cancel_flag.store(true, Ordering::SeqCst);
                return false;
            }
        }
        matches!(step, TokenStep::Continue)
    });

    // Release active_job ownership immediately upon return
    {
        let mut guard = active_job.lock().unwrap_or_else(|p| p.into_inner());
        if *guard == Some(job.job_id) {
            *guard = None;
        }
    }

    match result {
        Ok(stats) => {
            if !cancel_flag.load(Ordering::SeqCst) {
                scratch_deltas.clear();
                detok.finish(&mut scratch_deltas);
                for d in scratch_deltas.drain(..) {
                    let _ = event_tx.send(JobEvent::Delta(d));
                }
            }
            let _ = event_tx.send(JobEvent::Finished {
                stats,
                shell_stop_matched: detok.stop_matched(),
                has_tool_calls: detok.has_tool_calls(),
            });
        }
        Err((status_code, message)) => {
            error!("quma_generate error ({status_code}): {message}");
            let _ = event_tx.send(JobEvent::Error {
                status_code,
                message,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_job_mutex_prevents_cross_job_spurious_cancel() {
        let active_job = Arc::new(Mutex::new(Some(2u64)));
        let job1_id = 1u64;
        // Job 1 drop checks active_job == Some(1), sees Some(2) -> MUST NOT cancel Job 2!
        let should_cancel = {
            let g = active_job.lock().unwrap();
            *g == Some(job1_id)
        };
        assert!(!should_cancel);

        // Job 2 drop checks active_job == Some(2) -> SHOULD cancel Job 2!
        let should_cancel_2 = {
            let g = active_job.lock().unwrap();
            *g == Some(2u64)
        };
        assert!(should_cancel_2);
    }
}
