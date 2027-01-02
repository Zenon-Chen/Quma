/* SPDX-License-Identifier: LicenseRef-MITNC-1.0
 *
 * Quma Pure Engine C ABI (quma_capi.h)
 *
 * Architectural contract:
 *   - Pure bare-metal token-IDs in / token-IDs out GPU inference engine.
 *   - ZERO tokenizer, chat template, JSON parser, or HTTP/SSE logic lives in
 *     this DLL; those belong strictly to the Service Shell layer.
 *   - Designed for dynamic loading on Windows via LoadLibraryW + GetProcAddress
 *     from Rust, Go, C, or C++ Service Shells with zero HIP/Windows header deps.
 *   - Zero std::exit() / abort() calls on runtime or load errors: all failures
 *     return structured QumaStatus codes with diagnostics via quma_last_error().
 */
#ifndef QUMA_CAPI_H
#define QUMA_CAPI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. Versioning & Export Macros
 * ============================================================================ */

#define QUMA_ABI_MAKE_VERSION(major, minor) \
    ((((uint32_t)(major) & 0xFFFFu) << 16) | ((uint32_t)(minor) & 0xFFFFu))
#define QUMA_ABI_VERSION_MAJOR(ver) (((uint32_t)(ver) >> 16) & 0xFFFFu)
#define QUMA_ABI_VERSION_MINOR(ver) ((uint32_t)(ver) & 0xFFFFu)

#define QUMA_CAPI_ABI_MAJOR 1u
#define QUMA_CAPI_ABI_MINOR 1u
#define QUMA_CAPI_ABI_VERSION QUMA_ABI_MAKE_VERSION(QUMA_CAPI_ABI_MAJOR, QUMA_CAPI_ABI_MINOR)

/* Exact byte size of v1.0 QumaGenParams prefix (backward-compatibility floor) */
#define QUMA_GEN_PARAMS_V1_0_SIZE 48u

#if defined(_WIN32) && !defined(__HIP_DEVICE_COMPILE__)
  #if defined(QUMA_BUILD_DLL)
    #define QUMA_API __declspec(dllexport)
  #elif defined(QUMA_USE_DLL)
    #define QUMA_API __declspec(dllimport)
  #else
    #define QUMA_API
  #endif
  #define QUMA_CALL __cdecl
#elif defined(__HIP_DEVICE_COMPILE__)
  #define QUMA_API
  #define QUMA_CALL
#else
  #if defined(QUMA_BUILD_DLL)
    #define QUMA_API __attribute__((visibility("default")))
  #else
    #define QUMA_API
  #endif
  #define QUMA_CALL
#endif

/* ============================================================================
 * 2. Opaque Handle, Status Codes, Enums, and Capability Flags
 * ============================================================================ */

typedef struct QumaEngineOpaque * QumaEngineHandle;

typedef enum QumaStatus {
    QUMA_OK                   =   0,
    QUMA_ERR_INVALID_ARG      =  -1,
    QUMA_ERR_ABI_MISMATCH     =  -2,
    QUMA_ERR_IO               =  -3,
    QUMA_ERR_INVALID_FORMAT   =  -4,
    QUMA_ERR_OUT_OF_MEMORY    =  -5,
    QUMA_ERR_HIP_RUNTIME      =  -6,
    QUMA_ERR_CONTEXT_OVERFLOW =  -7,
    QUMA_ERR_INVALID_TOKEN    =  -8,
    QUMA_ERR_BUSY             =  -9,
    QUMA_ERR_UNSUPPORTED      = -10,
    QUMA_ERR_INTERNAL         = -99
} QumaStatus;

typedef enum QumaSpecMode {
    QUMA_SPEC_TREE     = 0, /* Adaptive Tree-DFlash2 speculative decoding (default when draft loaded) */
    QUMA_SPEC_CHAIN    = 1, /* Adaptive Chain-DFlash2 speculative decoding */
    QUMA_SPEC_DISABLED = 2  /* Pure Batch=1 target decoding even if draft path provided */
} QumaSpecMode;

typedef enum QumaDraftMode {
    QUMA_DRAFT_NONE = 0,
    QUMA_DRAFT_Q4_0 = 1,
    QUMA_DRAFT_Q8_0 = 2,
    QUMA_DRAFT_BF16 = 3
} QumaDraftMode;

typedef enum QumaLogLevel {
    QUMA_LOG_NONE  = 0,
    QUMA_LOG_ERROR = 1,
    QUMA_LOG_WARN  = 2,
    QUMA_LOG_INFO  = 3,
    QUMA_LOG_DEBUG = 4
} QumaLogLevel;

typedef enum QumaFinishReason {
    QUMA_FINISH_NONE      = 0,
    QUMA_FINISH_EOS       = 1, /* Stopped on model built-in eos_id or ple_eos_id */
    QUMA_FINISH_STOP_ID   = 2, /* Stopped on caller-supplied QumaGenParams.stop_ids[] */
    QUMA_FINISH_LENGTH    = 3, /* Reached QumaGenParams.max_new_tokens */
    QUMA_FINISH_CANCELLED = 4, /* Cancelled via token_cb != 0 or quma_engine_cancel() */
    QUMA_FINISH_CTX_LIMIT = 5  /* Reached engine max_ctx KV capacity */
} QumaFinishReason;

/* Engine capability flags returned by quma_abi_capabilities() and QumaEngineInfo.capabilities */
#define QUMA_CAP_HIP_GRAPH      (1ULL << 0)
#define QUMA_CAP_DFLASH2_CHAIN  (1ULL << 1)
#define QUMA_CAP_DFLASH2_TREE   (1ULL << 2)
#define QUMA_CAP_PREFIX_REUSE   (1ULL << 3)
#define QUMA_CAP_UTF8_PATHS     (1ULL << 4)
#define QUMA_CAP_TEMP_TOP_P     (1ULL << 5)
#define QUMA_CAP_ASYNC_CANCEL   (1ULL << 6)
#define QUMA_CAP_SPEC_SAMPLING  (1ULL << 7)
#define QUMA_CAP_PENALTIES      (1ULL << 8)

/* Special QumaEngineConfig.device_id value: auto-select first AMD RDNA 3/3.5 (gfx11*)
 * or RDNA 2 Radeon 610M (gfx1036) HIP device (falling back to device 0 if none match). */
#define QUMA_DEVICE_AUTO (-1)

/* Engine creation flags (QumaEngineConfig.flags) */
#define QUMA_ENGINE_FLAG_NONE           0u
#define QUMA_ENGINE_FLAG_LOG_STDERR     (1u << 0) /* Fallback to stderr when log_callback == NULL */
#define QUMA_ENGINE_FLAG_PREWARM_GRAPHS (1u << 1) /* Pre-capture hot hipGraphs during quma_engine_create */

/* Per-request generation flags (QumaGenParams.flags) */
#define QUMA_GEN_FLAG_NONE               0u
#define QUMA_GEN_FLAG_GREEDY             (1u << 0) /* Force greedy argmax regardless of temperature */
#define QUMA_GEN_FLAG_FORCE_RESET        (1u << 1) /* Reset session state before prefill (skip prefix reuse) */
#define QUMA_GEN_FLAG_NO_DRAFT           (1u << 2) /* Disable DFlash2 speculative decoding for this call */
#define QUMA_GEN_FLAG_INCLUDE_STOP_TOKEN (1u << 3) /* Deliver triggering stop/EOS token to token_cb & count in n_generated */
#define QUMA_GEN_FLAG_NO_DEFAULT_EOS     (1u << 4) /* Do not auto-stop on model eos_id/ple_eos_id; use stop_ids[] only */

/* ============================================================================
 * 3. Callback Typedefs
 * ============================================================================ */

/* Optional engine diagnostic logger. Never invoked with NULL msg.
 * If NULL (and QUMA_ENGINE_FLAG_LOG_STDERR is not set), the DLL emits zero
 * stdout/stderr output. */
typedef void (QUMA_CALL * quma_log_callback)(
    int32_t      level,
    const char * msg,
    void       * user_data);

/* Streaming token-ID callback invoked sequentially for each generated token.
 * Return 0 to continue generation, or any non-zero value to cancel immediately.
 * When cancelled mid-speculative-round, only tokens strictly prior to the
 * cancelled token are committed to GPU state (zero phantom committed tokens). */
typedef int32_t (QUMA_CALL * quma_token_callback)(
    int32_t token_id,
    void  * user_data);

/* ============================================================================
 * 4. Versioned ABI Structs (explicitly aligned, zero implicit padding on x64)
 * ============================================================================ */

typedef struct QumaEngineConfig {
    uint32_t          struct_size;   /* Must be sizeof(QumaEngineConfig) */
    uint32_t          abi_version;   /* Must match QUMA_CAPI_ABI_MAJOR (0 accepted as current) */
    const char      * model_path;    /* UTF-8 path to .quma weights (REQUIRED) */
    const char      * ple_path;      /* UTF-8 path to PLE IQ4_NL or Q8_0 GGUF (NULL zeroes PLE) */
    const char      * draft_path;    /* UTF-8 path to DFlash2 .gguf/.safetensors (optional; NULL = no draft) */
    int32_t           device_id;     /* HIP device ordinal, or QUMA_DEVICE_AUTO (-1, default) */
    int32_t           ctx_len;       /* Max KV context length in [64..262144] (0 -> 2048; recommended <= 4096 on 8 GiB UMA) */
    int32_t           draft_n;       /* Max verify tree/chain nodes in [2..8] (0 -> 8) */
    int32_t           draft_vocab;   /* 0 = adaptive (98304/163840/248320), >0 = fixed prefix */
    int32_t           spec_mode;     /* QumaSpecMode: 0=TREE, 1=CHAIN, 2=DISABLED */
    int32_t           adapt;         /* Adaptive draft depth/tree: 1=on, 0=off, <0=default(1) */
    int32_t           use_graph;     /* Static hipGraph capture/replay: 1=on, 0=off, <0=default(1) */
    int32_t           log_level;     /* QumaLogLevel (0=NONE .. 4=DEBUG) */
    float             tree_temp;     /* Tree softmax temperature (<=0 -> default 2.0f) */
    float             moe_gu_scale;  /* MoE gate_up quant scale (<=0 -> default 1.063f) */
    float             moe_dn_scale;  /* MoE down quant scale (<=0 -> auto: 1.0f for VQ4D-S10, 1.042f for Base-5) */
    uint32_t          flags;         /* QUMA_ENGINE_FLAG_* bitmask */
    quma_log_callback log_callback;  /* Optional log callback (NULL = silent unless LOG_STDERR flag) */
    void            * log_user_data; /* Opaque pointer forwarded to log_callback */
} QumaEngineConfig;

typedef struct QumaEngineInfo {
    uint32_t struct_size;      /* Caller sets sizeof(QumaEngineInfo); DLL writes actual filled size */
    uint32_t abi_version;      /* QUMA_CAPI_ABI_VERSION */
    uint64_t capabilities;     /* QUMA_CAP_* bitmask */
    uint64_t vram_total_bytes; /* Total device VRAM reported by HIP */
    uint64_t vram_free_bytes;  /* Live free VRAM queried at call time */
    int32_t  vocab_size;       /* Model vocabulary size (e.g. 248320) */
    int32_t  max_ctx;          /* Configured KV context capacity */
    int32_t  n_layers;         /* Model layer count (40) */
    int32_t  d_model;          /* Hidden size (2048) */
    int32_t  eos_id;           /* Primary EOS token ID (248046 = <|im_end|>) */
    int32_t  ple_eos_id;       /* Secondary/PLE EOS token ID (248044 = <|endoftext|>) */
    int32_t  has_draft;        /* 1 if DFlash2 draft model is loaded & enabled, else 0 */
    int32_t  draft_mode;       /* QumaDraftMode (NONE / Q4_0 / Q8_0 / BF16) */
    int32_t  spec_mode;        /* Active QumaSpecMode */
    int32_t  moe_mode;         /* .quma header moe_mode (0=MIXED_4A_BASE5, 1=ALL_4A, 2=MIXED_4A_VQ4DS10) */
    int32_t  committed_len;    /* Current committed prefix length in GPU state */
    int32_t  gpu_cu_count;     /* Active GPU Compute Units */
    char     gpu_name[128];    /* Null-terminated UTF-8 active GPU device name */
    char     gpu_arch[32];     /* Null-terminated UTF-8 GCN/RDNA arch (e.g. "gfx1103") */
} QumaEngineInfo;

typedef struct QumaGenParams {
    uint32_t        struct_size;        /* sizeof(QumaGenParams) (64 in v1.1; 48 accepted for v1.0 callers) */
    uint32_t        flags;              /* QUMA_GEN_FLAG_* bitmask */
    int32_t         max_new_tokens;     /* Max tokens to generate (>= 0; 0 = prefill only) */
    int32_t         n_stop_ids;         /* Number of entries in stop_ids[] (>= 0) */
    const int32_t * stop_ids;           /* Optional array of extra stop token IDs */
    uint64_t        seed;               /* PRNG seed for sampling (0 = auto; ignored in greedy mode) */
    float           temperature;        /* <= 0.0f => greedy argmax; >0 => exact speculative/B=1 sampling */
    float           top_p;              /* Nucleus sampling threshold in (0, 1]; <=0 or >=1 disables */
    int32_t         top_k;              /* Top-K sampling cutoff; <=0 disables */
    uint32_t        reserved;           /* Reserved, must be 0 */
    /* v1.1 penalty fields (appended at offset 48; strictly backward-compatible with v1.0 48B callers) */
    float           presence_penalty;   /* Additive penalty applied once to generated tokens (default 0.0f) */
    float           frequency_penalty;  /* Additive penalty * count applied to generated tokens (default 0.0f) */
    float           repetition_penalty; /* Multiplicative penalty (>0 div / <0 mul; default 1.0f; 0.0f => 1.0f) */
    uint32_t        reserved2;          /* Explicit 8-byte alignment padding, must be 0 */
} QumaGenParams;

typedef struct QumaGenStats {
    uint32_t struct_size;     /* Caller sets sizeof(QumaGenStats); DLL writes actual filled size */
    int32_t  finish_reason;   /* QumaFinishReason */
    int32_t  n_prompt;        /* Total prompt_ids supplied */
    int32_t  n_prefix_reused; /* Leading tokens reused without re-prefill */
    int32_t  n_prompt_eval;   /* Delta prompt tokens actually prefilled (n_prompt - n_prefix_reused) */
    int32_t  n_generated;     /* Tokens emitted (respecting INCLUDE_STOP_TOKEN flag) */
    int32_t  n_spec_rounds;   /* Speculative decode rounds executed (0 in pure B=1) */
    int32_t  stop_token_id;   /* Triggering EOS/stop token ID, or -1 */
    int32_t  committed_len;   /* Engine committed prefix length after call completes */
    uint32_t reserved;        /* Reserved (0) */
    double   prefill_ms;      /* Elapsed ms for delta prefill (+ DFlash2 feature inject) */
    double   decode_ms;       /* Elapsed ms for decode phase */
    double   mean_accept;     /* Mean accepted+bonus tokens per spec round (1.0 in pure B=1) */
    uint64_t vram_free_bytes; /* Live free VRAM queried after call completes */
} QumaGenStats;

/* ============================================================================
 * 5. Exported C ABI Functions
 * ============================================================================ */

/* Returns packed ABI version (QUMA_CAPI_ABI_VERSION). Always safe before init. */
QUMA_API uint32_t QUMA_CALL quma_abi_version(void);

/* Returns QUMA_CAP_* bitmask compiled into this DLL. Always safe before init. */
QUMA_API uint64_t QUMA_CALL quma_abi_capabilities(void);

/* Returns static human-readable name for a QumaStatus code. Never returns NULL. */
QUMA_API const char * QUMA_CALL quma_status_string(QumaStatus status);

/* Returns last error message string (UTF-8, null-terminated, never NULL; "" if none).
 * Pass engine == NULL to retrieve the calling thread's last error (e.g. after a
 * failed quma_engine_create or QUMA_ERR_BUSY). Thread-safe; valid until the next
 * API call on the same thread. */
QUMA_API const char * QUMA_CALL quma_last_error(QumaEngineHandle engine);

/* Populates default values for QumaEngineConfig / QumaGenParams. */
QUMA_API void QUMA_CALL quma_engine_config_default(QumaEngineConfig * out_config);
QUMA_API void QUMA_CALL quma_gen_params_default(QumaGenParams * out_params);

/* Creates an engine instance, loads .quma GPU arena, mmaps tok_embd, opens PLE
 * reader, and optionally loads DFlash2 draft model. On failure, *out_engine is
 * set to NULL and detailed diagnostics are available via quma_last_error(NULL). */
QUMA_API QumaStatus QUMA_CALL quma_engine_create(
    const QumaEngineConfig * config,
    QumaEngineHandle       * out_engine);

/* Destroys an engine instance and frees all GPU, pinned host, mmap, thread pool,
 * and file handles. Safe to pass NULL. Caller must ensure no concurrent call to
 * quma_generate() is active on the handle, and must call quma_engine_destroy()
 * before FreeLibrary() on Windows. */
QUMA_API void QUMA_CALL quma_engine_destroy(QumaEngineHandle engine);

/* Queries static model metadata and live GPU/session state (including live
 * vram_free_bytes and committed_len, or cached atomic snapshots while busy). */
QUMA_API QumaStatus QUMA_CALL quma_engine_get_info(
    QumaEngineHandle engine,
    QumaEngineInfo * out_info);

/* Explicitly resets recurrent GDN SSM, GDN conv1d, PLE conv1d, PLE last_tok[2],
 * QSA KV length, DFlash2 KV/adaptive state, and committed_tokens[] history. */
QUMA_API QumaStatus QUMA_CALL quma_session_reset(QumaEngineHandle engine);

/* Thread-safe lock-free cancellation signal for an in-flight quma_generate() call
 * (safe to invoke from an HTTP disconnect watcher thread during prefill or decode).
 *
 * Handshake: cancel_flag is cleared on EXIT of quma_generate() (and on
 * quma_session_reset()), NOT on entry, so a cancel triggered right before
 * quma_generate() acquires its mutex is never lost. Callers using an active-job
 * mutex must clear active_job immediately when quma_generate() finishes and only
 * call quma_engine_cancel() for the currently active job. */
QUMA_API void QUMA_CALL quma_engine_cancel(QumaEngineHandle engine);

/* Runs prefix-aware prefill + streaming token-ID generation.
 *
 * Multi-turn prefix reuse contract:
 *   - Engine tracks committed_tokens[0..committed_len-1] reflecting the exact
 *     sequence currently resident in GPU state (GDN SSM + conv1d + PLE conv1d
 *     + QSA KV + DFlash2 KV).
 *   - Because GDN SSM and PLE conv1d are recurrent states that cannot rewind
 *     mid-sequence without snapshotting, prefix reuse triggers if and only if:
 *       !(flags & QUMA_GEN_FLAG_FORCE_RESET)
 *       && committed_len > 0
 *       && n_prompt > committed_len
 *       && prompt_ids[0..committed_len-1] == committed_tokens[0..committed_len-1].
 *   - When matched, only delta prompt_ids[committed_len..n_prompt-1] is prefilled.
 *   - Otherwise, engine cleanly resets all recurrent/KV state and prefills from 0.
 *
 * Concurrency: single-flight per engine handle; concurrent calls return QUMA_ERR_BUSY.
 */
QUMA_API QumaStatus QUMA_CALL quma_generate(
    QumaEngineHandle      engine,
    const int32_t       * prompt_ids,
    int32_t               n_prompt,
    const QumaGenParams * params,
    quma_token_callback   token_cb,
    void                * user_data,
    QumaGenStats        * out_stats);

/* ============================================================================
 * 6. Function Pointer Typedefs for Dynamic Loading (GetProcAddress / dlsym)
 * ============================================================================ */

typedef uint32_t     (QUMA_CALL * PFN_quma_abi_version)(void);
typedef uint64_t     (QUMA_CALL * PFN_quma_abi_capabilities)(void);
typedef const char * (QUMA_CALL * PFN_quma_status_string)(QumaStatus);
typedef const char * (QUMA_CALL * PFN_quma_last_error)(QumaEngineHandle);
typedef void         (QUMA_CALL * PFN_quma_engine_config_default)(QumaEngineConfig *);
typedef void         (QUMA_CALL * PFN_quma_gen_params_default)(QumaGenParams *);
typedef QumaStatus   (QUMA_CALL * PFN_quma_engine_create)(const QumaEngineConfig *, QumaEngineHandle *);
typedef void         (QUMA_CALL * PFN_quma_engine_destroy)(QumaEngineHandle);
typedef QumaStatus   (QUMA_CALL * PFN_quma_engine_get_info)(QumaEngineHandle, QumaEngineInfo *);
typedef QumaStatus   (QUMA_CALL * PFN_quma_session_reset)(QumaEngineHandle);
typedef void         (QUMA_CALL * PFN_quma_engine_cancel)(QumaEngineHandle);
typedef QumaStatus   (QUMA_CALL * PFN_quma_generate)(
    QumaEngineHandle, const int32_t *, int32_t, const QumaGenParams *,
    quma_token_callback, void *, QumaGenStats *);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* QUMA_CAPI_H */
