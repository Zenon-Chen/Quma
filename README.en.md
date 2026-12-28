<div align="center">

# Quma

**English** | [简体中文](README.md) | [Changelog](CHANGELOG.md)

High-performance, out-of-the-box AI inference engine for desktop UMA platforms

[![Version](https://img.shields.io/badge/version-v0.2.0-orange.svg)](CHANGELOG.md) [![License](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE) [![Platform](https://img.shields.io/badge/Platform-Windows%2011-0078D4.svg?logo=windows&logoColor=white)](#prerequisites) [![C++](https://img.shields.io/badge/C%2B%2B-17-00599C.svg?logo=c%2B%2B&logoColor=white)](#build-from-source) [![Rust](https://img.shields.io/badge/Rust-2021-DEA584.svg?logo=rust&logoColor=white)](#build-from-source) [![Model](https://img.shields.io/badge/Model-Qwen4--35B--A3B-6F42C1.svg)](#weights)

</div>

---

## Why This Project

Most general-purpose inference engines are optimized for CPUs or discrete GPUs. On desktop integrated-graphics platforms they tend to be inefficient, too large for the available video memory, or hard to deploy. This project sets out to build an efficient, usable, and approachable local inference platform for laptops, mini PCs, and other iGPU machines, so that this valuable edge compute can actually be put to use. We take care of the lengthy testing and tuning; users only need to enjoy an out-of-the-box AI service.

## Key Features

- **Tuned specifically for iGPUs**: the optimal memory layout and quantization strategy are baked into a custom `.quma` weight format. No time-consuming testing or tuning is needed on the user's side: the same out-of-the-box high performance on matching hardware.
- **One architecture, one strategy**: inference kernels are written by hand for this hardware, squeezing the most out of it instead of wasting memory bandwidth.
- **3-layer out-of-the-box distribution**: a zero-dependency Launcher (`quma.exe`), a full OpenAI-compatible Service Shell (`quma-server.exe`), and a pure bare-metal HIP Engine (`quma_engine.dll`) cleanly separated — runs with **zero ROCm SDK install**.

> The project is currently developed on the Ryzen 7 7840U with its Radeon 780M iGPU, and supports all AMD APUs on the RDNA 3 and RDNA 3.5 architectures (codenames GFX1103, GFX1150, GFX1151, and GFX1152). Support for Xe-LP (11th/12th/13th-gen Core H45 platforms) and GCN 5.1 (Ryzen 4000 and 5000 H45 platforms) is coming soon, along with packaged weights in more sizes and support for more models. Issues and PRs are welcome.

## 3-Layer Out-of-the-Box Architecture

```text
Users / OpenAI Clients (Cherry Studio, Open WebUI, Cursor, Python SDK)
        │  HTTP / SSE (/v1/chat/completions, /v1/models, /health)
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 1. Launcher (quma.exe · 3.55 MiB, zero-dependency static Rust binary)   │
│    DXGI GPU & 64-bit UMA preflight · ModelScope/HF mirror speed race ·  │
│    resumable SHA-256 blob installer · Win32 Job Object supervision      │
├─────────────────────────────────────────────────────────────────────────┤
│ 2. Service Shell (quma-server.exe · 3.43 MiB, zero-dep static Rust)     │
│    Canonical Qwen4 tiktoken.model BPE & anti-injection chat encoder ·   │
│    rolling UTF-8 stream decoder (0 mojibake) · <think>/<tool_call> FSM ·│
│    single-flight GPU queue + disconnect cancel · LoadLibraryExW host    │
├─────────────────────────────────────────────────────────────────────────┤
│ 3. Pure Bare-Metal Engine (engine\quma_engine.dll · 2.59 MiB)           │
│    Strictly token-IDs in / out (quma_capi.h ABI v1.0), 0 tokenizer/HTTP │
│    4-arch fat binary (gfx1103/1150/1151/1152) · graph prewarm · 4-tier  │
└─────────────────────────────────────────────────────────────────────────┘
```

- **Zero-ROCm-SDK Deployment**:
  - **Modern AMD Adrenalin Drivers**: Windows `C:\Windows\System32` already ships WHQL-signed HIP 7 runtime DLLs (`amdhip64_7.dll` + `amd_comgr_3.dll`) — **0 MiB runtime download**, runs immediately out of the box.
  - **Older Adrenalin Drivers / Virgin Windows 11**: [GitHub Release v0.2.0](https://github.com/Zenon-Chen/Quma/releases/tag/v0.2.0) ships a compact **Fallback HIP Runtime ZIP (~48 MiB)**. `quma.exe` automatically detects when it is needed, verifies and extracts it safely, and passes `--runtime-dir` for isolated `AddDllDirectory` loading without ever touching global `PATH`.
- **Content-Addressed Bundles & Independent Hot Updates**: Code (`MITNC-1.0`) and model weights (`Apache-2.0`) are separated by SHA-256 in `bundles/manifests/`. Upgrading the 2.59 MiB `quma_engine.dll` never re-downloads the 21.7 GiB weights.

## Quick Deploy

Copy the prompt below and hand it to your agent. It takes care of the whole local deployment in one go: preflight checks, download, launching the OpenAI-compatible server, and first verification.

```text
Please deploy Quma v0.2.0 on this machine and verify one successful end-to-end inference run. Quma is an out-of-the-box AI service engine for desktop UMA platforms running on AMD integrated graphics (RDNA 3 / RDNA 3.5 APUs).

Repository & Releases: https://github.com/Zenon-Chen/Quma (pre-built binaries in Releases v0.2.0)
Weight download URL (either one, identical contents):
  - Hugging Face: https://huggingface.co/TurmpC/Quma
  - ModelScope: https://www.modelscope.cn/models/ZenonChen/Quma
Install directory: pick it yourself (see step 2)

1. Check the environment first. If any item fails, stop and tell me.
1) OS: Windows 11 x64 (Windows 10 is untested; if I am on Windows 10, tell me and let me decide).
2) GPU: AMD APU with RDNA 3 or RDNA 3.5 integrated graphics (gfx1103 / gfx1150 / gfx1151 / gfx1152).
3) UMA: at least 8 GiB assigned to the iGPU in BIOS (~7.91 GiB reported by DXGI) and >= 16 GB physical RAM.
4) Disk: at least 30 GB free on an NVMe/SSD drive for the install directory below.
5) Prefer the pre-built GitHub Release v0.2.0 binaries (quma.exe, quma-server.exe, quma_engine.dll — NO ROCm SDK install required; download the Fallback HIP Runtime ZIP from the same release only if System32 lacks HIP 7). Only check ROCm SDK / Windows SDK / Rust if building from source.

2. Download & Preflight
1) Pick an NVMe/SSD drive with >= 30 GB free as <install directory>.
2) Run quma.exe probe --json and quma.exe doctor to confirm status READY.
3) Run quma.exe install --catalog bundles\catalog.json --dir <install directory> (or fetch target .quma 10.56 GiB, PLE table 10.73 GiB, DFlash2 Q8_0 411 MiB, and Qwen4 tiktoken.model 4.83 MiB).

3. Launch & Verify
1) Start the OpenAI-compatible server: quma.exe serve --dir <install directory> --port 8080
2) Check GET http://127.0.0.1:8080/health (confirm status == "ok" and has_draft == true).
3) Send one English coding prompt and one Chinese prompt to POST http://127.0.0.1:8080/v1/chat/completions (stream: true), verify clean UTF-8 SSE output, and report measured tok/s and remaining free VRAM.

Note: Under 8 GiB UMA, do not run other heavy GPU apps concurrently.
```

## Benchmarks

Test platform: Ryzen 7 PRO 7840U / Radeon 780M 12 CU / 16 GB LPDDR5X / 8G UMA / 28W. All measurements are full end-to-end greedy generation on identical Qwen4 prompts, never run concurrently.

| Task | `llama.cpp` GPU B=1 (`IQ2_XXS`) | `llama.cpp` GPU + `Q8_0` DF2 (`phoenix_turbo`) | `Quma` Pure B=1 | **`Quma` + `Q4_0` Tree (`N=8`)** | **`Quma` + `Q8_0` Tree (`N=8`)** | **`Quma` + Native `BF16` Tree (`N=8`)** | Speedup vs `llama.cpp` GPU + DF2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Python `LRUCache` (340t)** | 32.40 tok/s | 46.19 tok/s (`acc=3.74`) | 33.54 tok/s | 68.88–71.23 tok/s (`acc=4.50`) | **72.81–74.00 tok/s** (`acc=4.76`) | 71.90 tok/s (`acc=4.76`) | **`+58% ~ +60%`** |
| **MergeSort + BinarySearch (300t)** | 31.89 tok/s | 46.76 tok/s (`acc=4.11`) | 33.63 tok/s | **93.62 tok/s** (`acc=6.00`) | 86.51–88.19 tok/s (`acc=5.88`) | 86.30 tok/s (`acc=5.88`) | **`+85% ~ +100%` (`2.0×`)** |
| **Chinese RDNA3 Tech Q&A (180t)** | 31.84 tok/s | 18.83 tok/s (`acc=1.65`) | 33.85 tok/s | **40.61 tok/s** (`acc=2.19`) | 40.20–40.23 tok/s (`acc=2.30`) | 40.01 tok/s (`acc=2.30`) | **`+113% ~ +116%` (`2.16×`)** |

### v0.2.0 Full-Chain OpenAI HTTP/SSE Measurements (Zero ROCm SDK, System32 WHQL HIP 7)

Measured end-to-end through `quma.exe serve` → `quma-server.exe` → `quma_engine.dll` → HTTP SSE (canonical Qwen4 chat encoder + `PREWARM_GRAPHS` + 4-tier draft graph cache) on the same 780M 8G UMA machine — pure DLL + Rust Shell hot-path overhead is **`~0.0 ms/round`** (zero regression, `0` `\uFFFD` mojibake):

- **`CODE_QS` (MergeSort + BinarySearch, 300t)**: `Q4_0` drafter up to **`102.54 tok/s`** decode / **`94.30 tok/s`** E2E wall (`94.23 tok/s` immediately on Turn 1 after prewarm, `VRAM Free = 0.25 GiB`); `Q8_0` drafter **`89.99–94.17 tok/s`** decode (`acc = 6.36`).
- **`EN_LRU` (Python `LRUCache`, 340–550t)**: `Q8_0` `68.07 tok/s` (`acc = 4.73`, generated code passes `exec()` unit test); `Q4_0` `72.93 tok/s`.
- **`ZH_RDNA3` (Chinese RDNA3 Q&A, 180t)**: `Q8_0` **`39.38 tok/s`** (`55.74 ms/round`, zero EN↔ZH graph recapture thrashing, 100% deterministic across turns).
- **Speculative exactness (`--verify-spec`)**: **100% BIT-EXACT PASS (`first_diff = -1`)** across both `quma-cli.exe` and `quma_engine.dll`.
- **Real 40-layer `hipGraph` verify step times**: `N=1: 29.20 ms`, `N=5: 42.96 ms`, `N=6: 45.51 ms`, `N=8: 52.20 ms`.

## Prerequisites

### Pre-built Release Binaries (Recommended — Zero ROCm SDK)

- Windows 11 x64
- An AMD APU with RDNA 3 or RDNA 3.5 graphics (`gfx1103` / `gfx1150` / `gfx1151` / `gfx1152`)
- BIOS UMA frame buffer of 8 GiB or more (`>= 16 GB` physical RAM; NVMe SSD recommended for the PLE table)
- **AMD Adrenalin Graphics Driver**: modern Adrenalin releases already include WHQL HIP 7 in `System32` (0 MiB extra runtime download); older drivers work out of the box with the ~48 MiB Fallback HIP Runtime ZIP attached to GitHub Release `v0.2.0`

### Build From Source (Developers)

- Hardware and OS above
- ROCm for Windows with HIP and `clang++` (tested with ROCm 10.2.0 and AMD clang 24.0.0)
- Windows 10/11 SDK + MSVC Build Tools
- Rust stable toolchain (`cargo` / `rustc`, required only when building `shell/`)

## Weights

Weight repository (either one, same content):

- Hugging Face: https://huggingface.co/TurmpC/Quma
- ModelScope: https://www.modelscope.cn/models/ZenonChen/Quma

| Folder | File | Size | What it is |
| :--- | :--- | ---: | :--- |
| `Qwen4-35B-A3B-gfx11/` | `qwen4-35b-a3b-gfx11.quma` | 10.56 GiB | Target model, `.quma` format |
| `Qwen4-35B-A3B-DFlash2/` | `dflash-Qwen4-35B-A3B-Q8_0.gguf` | 411 MiB | Speculative-decoding drafter, `Q8_0` GGUF |
| `Qwen4-35B-A3B-DFlash2/` | `model.safetensors` | 754 MiB | The same drafter in native BF16 |
| `Qwen4-35B-A3B-engram-IQ4_NL/` | `Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` | 10.73 GiB | PLE (n-gram embedding) table |
| *(tokenizer)* | `tiktoken.model` + `tokenizer_config.json` | 4.83 MiB | Canonical Qwen4 BPE vocab (auto-fetched by `quma.exe install`) |

The model weights are released under the Apache 2.0 license. The PLE table is reproduced from [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/engram), the DFlash2 drafter from [incoai/Qwen4-35B-A3B-DFlash2](https://www.modelscope.cn/models/incoai/Qwen4-35B-A3B-DFlash2), and the tokenizer from [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).

## Quick Start

### Option A: Pre-built Release Binaries (Zero ROCm SDK)

Download `quma.exe`, `quma-server.exe`, `quma_engine.dll`, and `bundles/` from [GitHub Releases v0.2.0](https://github.com/Zenon-Chen/Quma/releases/tag/v0.2.0) (if your driver lacks System32 HIP 7, `quma.exe install` automatically fetches the Fallback HIP Runtime ZIP from the same release):

```cmd
REM 1. Probe iGPU, 64-bit DXGI UMA, physical RAM, and System32 HIP 7 runtime
quma.exe probe

REM 2. Auto-select fastest mirror (Hugging Face / ModelScope) and install verified blobs
quma.exe install --catalog bundles\catalog.json --dir D:\QumaData

REM 3. Start the OpenAI-compatible HTTP/SSE server (default http://127.0.0.1:8080/v1)
quma.exe serve --dir D:\QumaData --port 8080
```

Once `/health` is ready, point Cherry Studio, Open WebUI, Cursor, or `curl` at `http://127.0.0.1:8080/v1`:

```cmd
curl http://127.0.0.1:8080/v1/chat/completions ^
  -H "Content-Type: application/json" ^
  -d "{\"model\":\"qwen4-35b-a3b\",\"stream\":true,\"enable_thinking\":false,\"messages\":[{\"role\":\"user\",\"content\":\"Write a clean Python LRUCache class.\"}]}"
```

> Already have a local weights directory? Launch directly without re-downloading:
> `quma.exe serve --catalog bundles\catalog.json --manifest bundles\manifests\qwen4-35b-a3b-gfx11.json --engine engine\quma_engine.dll --weights-root D:\weights --tokenizer D:\models\qwen4\bf16\tiktoken.model --port 8080`

### Build From Source

```cmd
REM 1. Build pure bare-metal engine: produces both 4-arch engine\quma-cli.exe and engine\quma_engine.dll
set ROCM_PATH=C:\path\to\rocm
build.bat

REM 2. Build zero-dependency Rust Launcher + Service Shell (+crt-static)
cd shell
cargo build --release
REM Outputs: shell\target\release\quma.exe and shell\target\release\quma-server.exe
```

`build.bat` locates ROCm in this order: `ROCM_PATH`, `ROCM_ROOT`, then the script default, and auto-detects the installed Windows SDK version.

### Direct Pure-Engine CLI (Benchmark / Debug)

```cmd
REM Pure batch-1 decoding
engine\quma-cli.exe -m weights\Qwen4-35B-A3B-gfx11\qwen4-35b-a3b-gfx11.quma --ple weights\Qwen4-35B-A3B-engram-IQ4_NL\Qwen4-35B-A3B-engram-IQ4_NL.gguf_file -n 256

REM Adaptive tree speculative decoding with a DFlash2 drafter (Q4_0 GGUF, Q8_0 GGUF, or BF16 .safetensors)
engine\quma-cli.exe -m weights\Qwen4-35B-A3B-gfx11\qwen4-35b-a3b-gfx11.quma --ple weights\Qwen4-35B-A3B-engram-IQ4_NL\Qwen4-35B-A3B-engram-IQ4_NL.gguf_file --draft weights\Qwen4-35B-A3B-DFlash2\dflash-Qwen4-35B-A3B-Q8_0.gguf -n 300

REM Check that speculative output is bit-identical to batch-1 decoding
engine\quma-cli.exe -m weights\Qwen4-35B-A3B-gfx11\qwen4-35b-a3b-gfx11.quma --ple weights\Qwen4-35B-A3B-engram-IQ4_NL\Qwen4-35B-A3B-engram-IQ4_NL.gguf_file --draft weights\Qwen4-35B-A3B-DFlash2\dflash-Qwen4-35B-A3B-Q8_0.gguf --verify-spec -n 200
```

## CLI Reference

### Launcher (`quma.exe`) & Service Shell (`quma-server.exe`)

| Command / Flag | Description |
| :--- | :--- |
| `quma.exe probe [--json] [--dir <path>]` | Probe PCI GPU ID, 64-bit DXGI UMA, physical RAM, NVMe seek penalty, and System32 HIP 7 status. |
| `quma.exe doctor --catalog <path> [--weights-root <dir>]` | Match hardware against `catalog.json` and verify engine DLL, weights, and runtime integrity. |
| `quma.exe install --catalog <path> [--dir <path>] [--mirror auto\|modelscope\|hf] [--dry-run]` | Race mirrors and perform resumable chunked SHA-256 download into the content-addressed store. |
| `quma.exe serve [--dir <path>] [--host 127.0.0.1] [--port 8080] [--device-id -1] [--no-draft] [--no-prewarm]` | Precheck port availability, auto-wire isolated runtime dir if needed, and supervise `quma-server.exe` in a Win32 Job Object. |
| `quma-server.exe` HTTP Endpoints | `POST /v1/chat/completions` (SSE / JSON), `GET /v1/models`, `GET /v1/models/:id`, `GET /health`, `POST /v1/quma/reset`. |

### Pure Engine CLI (`engine\quma-cli.exe`)

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-m <path>` | required | Target-model weights (`.quma`). |
| `--ple <path>` | required | GGUF file that holds the PLE (n-gram embedding) table. |
| `--draft <path>` | none | DFlash2 drafter weights: `Q4_0` GGUF, `Q8_0` GGUF, or BF16 `.safetensors`. Without it, decoding is plain batch 1. |
| `-n <count>` | `64` | Number of tokens to generate. |
| `--ctx <length>` | `2048` | Context length. |
| `--draft-n <n>` | `8` | Tree nodes verified per speculative round (clamped to 2–8). |
| `--draft-vocab <size>` | `0` (auto) | Drafter vocabulary size; `0` adapts it to the prompt and the tokens being generated. |
| `--tree-temp <t>` | `2.0` | Temperature used when building the draft tree. |
| `--spec-mode <mode>` | `tree` | `tree` or `chain` drafting. |
| `--adapt` / `--no-adapt` | adapt on | Turn the adaptive verify-budget and draft-depth scheduler on or off. |
| `--verify-spec` | off | Check that speculative output is bit-identical to batch-1 decoding. |
| `--no-graph` | off | Disable `hipGraph` capture and replay. |
| `--profile` | off | Print a per-module timing breakdown for batch sizes 1, 5, 6, and 8. |
| `--bench-steps` | off | Benchmark 40-layer step times for batch sizes 1, 5, 6, and 8. |
| `--debug-det` | off | Run the determinism check and exit. |
| `--debug-draft` | off | Print drafter diagnostics for the first rounds. |
| `--moe-gu-scale <s>` | `1.063` | Runtime scale for the MoE `gate_up` output. |
| `--moe-dn-scale <s>` | `1.042` | Runtime scale for the MoE `down` output. |
| `--dump-logits <path>` | none | Write the logits after the prompt to a file (raw float32) and print the top 5. |
| `--tokens <ids>` | built-in prompt | Prompt as comma-separated token IDs. |

## Known Limitations

- The APU must expose at least 8 GiB of BIOS UMA frame buffer (~7.91 GiB in DXGI), with `>= 16 GB` physical RAM recommended.
- Under 8 GiB UMA, inference runs strictly single-flight; avoid running other heavy GPU workloads concurrently.
- DFlash2 tree speculative decoding applies to greedy decoding (`temperature = 0`); `temperature > 0` falls back to pure batch-1 sampling.

## Docs

| 中文文档 | English Docs | Description |
|---|---|---|
| [为什么做](README.md#为什么做) | [Why This Project](#why-this-project) | Where the project comes from and what it aims for |
| [核心特性](README.md#核心特性) | [Key Features](#key-features) | iGPU-specific tuning, dedicated inference kernels, 3-layer distribution |
| [三层开箱即用架构](README.md#三层开箱即用架构) | [3-Layer Out-of-the-Box Architecture](#3-layer-out-of-the-box-architecture) | Launcher, Service Shell, and Pure Engine boundaries |
| [快速部署](README.md#快速部署) | [Quick Deploy](#quick-deploy) | Hand one prompt to an agent and finish local deployment in one go |
| [性能基准](README.md#性能基准) | [Benchmarks](#benchmarks) | Comparison benchmarks and v0.2.0 full-chain HTTP/SSE measurements |
| [环境要求](README.md#环境要求) | [Prerequisites](#prerequisites) | Zero-ROCm-SDK release prerequisites and source-build toolchain |
| [权重](README.md#权重) | [Weights](#weights) | Weight repository links, file list, and license |
| [快速开始](README.md#快速开始) | [Quick Start](#quick-start) | Pre-built release quick start, source build, and CLI examples |
| [CLI 参数](README.md#cli-参数) | [CLI Reference](#cli-reference) | Launcher, Service Shell, and engine CLI flags |
| [已知限制](README.md#已知限制) | [Known Limitations](#known-limitations) | Known limitations |
| [目录结构](README.md#目录结构) | [Directory Layout](#directory-layout) | Repository layout and module map |
| [许可协议](README.md#许可协议) | [License](#license) | Code under MITNC-1.0, weights under Apache 2.0 |
| [更新日志](CHANGELOG.md) | [Changelog](CHANGELOG.md) | Release history and change details |

## Directory Layout

```
Quma/
├── README.md                             Chinese README
├── README.en.md                          English README (this file)
├── CHANGELOG.md                          Release history
├── LICENSE                               MITNC-1.0 license
├── .gitignore                            Files kept out of version control
├── build.bat                             Builds both engine\quma-cli.exe and engine\quma_engine.dll
├── engine/                               Pure bare-metal C++/HIP engine (zero tokenizer / zero HTTP)
│   ├── quma_capi.h                       Pure token-ID C ABI v1.0 header (extern "C")
│   ├── quma_engine_dll.cu                Hardened DLL exports, graph prewarm, and error-safe lifecycle
│   ├── quma_dflash2_lib.cuh              Library-mode DFlash2 (4-tier draft graph cache, zero exit())
│   ├── quma_format.h                     .quma weight format definition
│   ├── quma_kernels.cuh                  HIP kernels for the target model and speculative verify path
│   ├── quma_dflash2.cuh                  CLI DFlash2 drafter and adaptive tree scheduler
│   └── quma_engine.cu                    CLI entry point, PLE reader, and hipGraph orchestration
├── shell/                                Zero-dependency Rust Launcher & Service Shell (+crt-static)
│   ├── Cargo.toml                        Cargo workspace manifest
│   ├── .cargo/config.toml                Windows MSVC static CRT config
│   └── crates/
│       ├── quma-core/                    Shared schemas, SHA-256, content-addressed BlobStore, C ABI types
│       ├── quma-server/                  OpenAI HTTP/SSE Service Shell (tiktoken, UTF-8 FSM, DLL host)
│       └── quma-launcher/                Launcher (DXGI probe, mirror racer, resumable downloader, Job Object)
└── bundles/                              Logical inference bundle catalog, manifests, and locked presets
    ├── catalog.json                      Hardware PCI/UMA match rules and bilingual BIOS UMA diagnostics
    ├── manifests/qwen4-35b-a3b-gfx11.jsonContent-addressed bundle manifest (engine/runtime/weights/shared)
    └── presets/qwen4-35b-a3b-gfx11.json  Hardware-locked optimal parameters for RDNA 3 / 3.5 8G UMA
```

## License

The code in this project is released under the MITNC-1.0 license; see [LICENSE](LICENSE). The model weights are released under the Apache 2.0 license. The optional Fallback HIP Runtime ZIP bundles third-party components from AMD TheRock (MIT / Apache-2.0 WITH LLVM-exception) and Microsoft Visual C++ Redistributable; see `THIRD_PARTY_NOTICES.txt` inside the archive.

## Acknowledgments

Thanks to [llama.cpp](https://github.com/ggml-org/llama.cpp) and [Unsloth](https://unsloth.ai). Without their exceptionally outstanding work, this project would not exist.

Our very special thanks go to BeatSeat, who provided tremendous help to this project.

Thanks to frankandleaf and emikeliu for the inspiration and unstinting support.
