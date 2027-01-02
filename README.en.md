<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/quma-lockup-dark.png">
    <img src="docs/media/quma-lockup-light.png" alt="Quma" width="340">
  </picture>
</p>

<h3 align="center">High-performance, out-of-the-box AI service engine for desktop UMA platforms</h3>

<p align="center">
  <a href="#hardware">Hardware</a> · <a href="#versions">Versions</a> ·
  <a href="#compatible-clients">Clients</a> · <a href="#quick-deploy"><b>Quick Deploy</b></a> ·
  <a href="#quick-start">Quick Start</a> · <a href="#benchmarks">Benchmarks</a> ·
  <a href="#cli-reference">CLI</a> · <a href="#community--feedback">Community</a> ·
  <a href="#acknowledgments">Acknowledgments</a>
</p>

<p align="center">
  <a href="https://github.com/Zenon-Chen/Quma/releases/latest"><img src="https://img.shields.io/github/v/release/Zenon-Chen/Quma?label=release&color=orange" alt="Release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MITNC--1.0-red.svg" alt="License"></a>
  <a href="#hardware"><img src="https://img.shields.io/badge/Platform-Windows%2011%20%7C%20Linux-0078D4.svg" alt="Platform"></a>
  <a href="#compatible-clients"><img src="https://img.shields.io/badge/OpenAI%20API-Compatible-10A37F.svg" alt="OpenAI API Compatible"></a>
  <a href="https://github.com/Zenon-Chen/Quma/stargazers"><img src="https://img.shields.io/github/stars/Zenon-Chen/Quma?style=flat&color=1f6feb" alt="GitHub Stars"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="README.md">简体中文</a> · <a href="CHANGELOG.md">Changelog</a></sub></p>

**Most general-purpose inference engines are optimized for CPUs or discrete GPUs. On desktop integrated-graphics platforms they tend to be inefficient, too large for the available video memory, or hard to deploy. This project sets out to build an efficient, usable, and approachable local inference platform for laptops, mini PCs, and other iGPU machines, so that this valuable edge compute can actually be put to use. We take care of the lengthy testing and tuning; users only need to enjoy an out-of-the-box AI service.**

## Key Features

- **Tuned specifically for iGPUs**: the optimal memory layout and quantization strategy are baked into a custom `.quma` weight format. No time-consuming testing or tuning is needed on the user's side: the same out-of-the-box high performance on matching hardware.
- **One architecture, one strategy**: inference kernels are written by hand for each hardware family, squeezing the most out of memory bandwidth; all four backends support exact lossless deterministic-tree speculative sampling (`temperature > 0`) and request-scoped repetition/presence/frequency penalties.
- **3-layer out-of-the-box distribution**: a zero-dependency Launcher (`quma.exe`), a full OpenAI-compatible Service Shell (`quma-server`), and a pure bare-metal Engine (`quma_engine.dll` / `libquma_engine.so`) cleanly separated — **zero external GPU compute SDK required on Windows** (no bulky ROCm / oneAPI toolchains to install).

## Hardware

| Architecture | Representative CPUs / iGPUs | Status |
| :--- | :--- | :---: |
| **AMD RDNA 3 / 3.5 (`GFX11xx`)** | Ryzen 7040 / 8040 / 200 / AI 300 / AI Max (Phoenix Point, Hawk Point, Strix Point, Strix Halo, Krackan Point; Windows 11 out-of-the-box & native Linux HIP) | ✅ Supported |
| **Intel Xe2-LPG (Arc 140V / 130V)** | Core Ultra 200V (Lunar Lake, e.g., Ultra 7 258V, Windows native Level Zero CLI) | ✅ Supported |
| **Intel Xe-LP (Gen12.2)** | 12th / 13th / 14th-gen Core UHD 770 / Iris Xe (e.g., i7-12700, Windows native Level Zero CLI) | ✅ Supported |
| **AMD GCN 5.1 (Vega, `GFX90C`)** | Ryzen 4000 / 5000 H45 / U platforms (e.g., R7-5800H / 5700U, Linux `/dev/kfd` & Windows dynamic `amdhip64.dll` CLI) | ✅ Supported |

> Not sure which iGPU architecture your machine has? Download and run `quma.exe probe` for a 3-second hardware and driver check that automatically matches the optimal build for your platform. We are continuously expanding architecture and model coverage — issues and PRs are welcome.

<a id="weights"></a>

## Versions

<details>
<summary><b>GFX11xx</b> (RDNA 3 / 3.5 iGPU platforms, including Phoenix Point, Hawk Point, Strix Point, and Strix Halo)</summary>

<blockquote>

<details>
<summary><b>Qwen4-35B-A3B</b></summary>

| Folder | File | Size | What it is |
| :--- | :--- | ---: | :--- |
| `Qwen4-35B-A3B-gfx11/` | `qwen4-35b-a3b-gfx11.quma` | 10.56 GiB | Target model, `.quma` v2 (`VQ4D-S10 + LM4_i8`, +0 B size; engine stays backward-compatible with v1 Base-5) |
| `Qwen4-35B-A3B-DFlash2/` | `dflash-Qwen4-35B-A3B-Q8_0.gguf` | 411 MiB | Speculative-decoding drafter, `Q8_0` GGUF |
| `Qwen4-35B-A3B-DFlash2/` | `model.safetensors` | 754 MiB | The same drafter in native BF16 |
| `Qwen4-35B-A3B-engram-IQ4_NL/` | `Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` | 10.73 GiB | PLE (n-gram embedding) table |
| *(tokenizer)* | `tiktoken.model` + `tokenizer_config.json` | 4.83 MiB | Canonical Qwen4 BPE vocab (auto-fetched by `quma.exe install`) |

The PLE table is reproduced from [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/engram), the DFlash2 drafter from [incoai/Qwen4-35B-A3B-DFlash2](https://www.modelscope.cn/models/incoai/Qwen4-35B-A3B-DFlash2), and the tokenizer from [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).

</details>

</blockquote>

</details>

<details>
<summary><b>GFX90C</b> (GCN 5.1 / Vega iGPU platforms, e.g., R7-5800H / 5700U, Linux <code>/dev/kfd</code> &amp; Windows dynamic <code>amdhip64.dll</code>)</summary>

<blockquote>

<details>
<summary><b>Qwen4-35B-A3B</b></summary>

| Folder | File | Size | What it is |
| :--- | :--- | ---: | :--- |
| `Qwen4-35B-A3B-gfx90c/` | `qwen4-35b-a3b-gfx90c-medium.quma` | 10.38 GiB | Unified Medium target model (138-kernel `VQ4D-S8/S10 + W4im + LM4_i8`, `<= 10.0 GiB` peak) |
| `Qwen4-35B-A3B-gfx90c/` | `qwen4-35b-a3b-gfx90c-dflash2-w4g32.qdf` | 402 MiB | DFlash2 drafter, `W4G32` (`171 MiB` VRAM, recommended) |
| `Qwen4-35B-A3B-gfx90c/` | `qwen4-35b-a3b-gfx90c-dflash2-w8g32.qdf` | 524 MiB | DFlash2 drafter, `W8G32` (`294 MiB` VRAM) |
| `Qwen4-35B-A3B-engram-IQ4_NL/` | `Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` | 10.73 GiB | PLE (n-gram embedding) table (reused; `Q5_1` also supported) |

</details>

</blockquote>

</details>

<details>
<summary><b>Intel Xe2-LPG</b> (Lunar Lake iGPU platforms, e.g., Core Ultra 7 258V / Arc 140V · 130V, Windows native Level Zero CLI)</summary>

<blockquote>

<details>
<summary><b>Qwen4-35B-A3B</b></summary>

| Folder | File | Size | What it is |
| :--- | :--- | ---: | :--- |
| `Qwen4-35B-A3B-xe2/` | `qwen4-35b-a3b-xe2-p2-deep14.quma` | 11.00 GiB | `P2-Deep14-Strict11` target model (`.qz4` v2: `W4imA8 + LM4_i8 + VQ4D-S8/S10`, strict `<= 11.00 GiB` incl. driver; currently hosted on Hugging Face) |
| `Qwen4-35B-A3B-DFlash2/` | `dflash-Qwen4-35B-A3B-Q8_0.gguf` | 411 MiB | DFlash2 drafter, `Q8_0` GGUF (reused) |
| `Qwen4-35B-A3B-engram-IQ4_NL/` | `Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` | 10.73 GiB | PLE (n-gram embedding) table (reused, NVMe QD=16 async prefetch) |
| *(tokenizer)* | `tiktoken.model` | 4.83 MiB | Canonical Qwen4 BPE vocab |

See `bundles/manifests/qwen4-35b-a3b-xe2.json` and [`engine/xe2/README.md`](engine/xe2/README.md).

</details>

</blockquote>

</details>

<details>
<summary><b>Intel Xe-LP</b> (Gen12.2 iGPU platforms, e.g., i7-12700 / UHD Graphics 770, Windows native Level Zero CLI)</summary>

<blockquote>

<details>
<summary><b>Qwen4-35B-A3B</b></summary>

| Folder | File | Size | What it is |
| :--- | :--- | ---: | :--- |
| `Qwen4-35B-A3B-xelp/` | `qwen4-35b-a3b-uhd770-w4s.quma` | 17.44 GiB | Champion target model (`.quma` v3: 0-SLM `W4_SYM_G256` MoE + `W4_SYM_G32` Dense/`lm_head`, `17.19 GiB` PeakWS; currently hosted on ModelScope) |
| `Qwen4-35B-A3B-xelp/` | `qwen4-35b-a3b-uhd770-int3.quma` | 13.69 GiB | Compact target model (`.quma` v3: 0-SLM `INT3_2P1_G256` MoE + `W4_SYM_G32` Dense/`lm_head`, `13.44 GiB` PeakWS; currently hosted on ModelScope) |
| `Qwen4-35B-A3B-DFlash2/` | `dflash-Qwen4-35B-A3B-Q8_0.gguf` | 411 MiB | DFlash2 drafter, `Q8_0` GGUF (reused; native BF16 `model.safetensors` also supported) |
| `Qwen4-35B-A3B-engram-IQ4_NL/` | `Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` | 10.73 GiB | PLE (n-gram embedding) table (reused, zero-`MapViewOfFile` `QD=16 OVERLAPPED` async reads) |
| *(tokenizer)* | `tiktoken.model` | 4.83 MiB | Canonical Qwen4 BPE vocab (loaded directly by built-in tokenizer) |

See `bundles/manifests/qwen4-35b-a3b-xelp.json`, `bundles/manifests/qwen4-35b-a3b-xelp-int3.json`, and [`engine/xelp/README.md`](engine/xelp/README.md).

</details>

</blockquote>

</details>

<!-- Add upcoming architectures as sibling collapsible sections below -->

Weight repositories (`GFX11xx`, `GFX90C`, `DFlash2`, and `PLE` are mirrored identically on both platforms; `Intel Xe2-LPG` is currently hosted on Hugging Face and `Intel Xe-LP` on ModelScope):

- Hugging Face: https://huggingface.co/TurmpC/Quma
- ModelScope: https://www.modelscope.cn/models/ZenonChen/Quma

The model weights are released under the Apache 2.0 license.

## Compatible Clients

**Cherry Studio · Open WebUI · SillyTavern · Cursor · Cline · OpenCode · Python OpenAI SDK**, and any other application or workflow that speaks the standard OpenAI API (`/v1/chat/completions`, `/v1/models`).

Once running, Quma listens on `http://127.0.0.1:8080/v1` by default — point your client at that base URL to connect immediately.

## Quick Deploy

Copy the prompt below and hand it to your agent. It takes care of the whole local deployment in one go: hardware check, platform matching, verified download, launching the OpenAI-compatible server, and first verification.

<details open>
<summary><b>Agent deployment prompt</b></summary>

```text
Please deploy the latest release of Quma on this machine and verify one successful end-to-end inference run. Quma is an out-of-the-box AI service engine for desktop UMA platforms.

Repository & Releases: https://github.com/Zenon-Chen/Quma (latest pre-built binaries: https://github.com/Zenon-Chen/Quma/releases/latest)
Weight repositories:
  - Hugging Face: https://huggingface.co/TurmpC/Quma
  - ModelScope: https://www.modelscope.cn/models/ZenonChen/Quma
Install directory: pick it yourself (see step 2)

1. Check the base environment first. If any item fails, stop and tell me.
1) OS: Windows 11 x64 (Windows 10 is untested; if I am on Windows 10, tell me and let me decide).
2) RAM & Disk: >= 16 GB physical RAM and at least 30 GB free on an NVMe/SSD drive for the install directory below.
3) Prefer the pre-built GitHub latest release binaries (quma.exe, quma-server.exe, engine DLL, and bundles/ — NO GPU compute SDK install required). Only check build toolchains if building from source.

2. Hardware Probe, Download & Preflight
1) Pick an NVMe/SSD drive with >= 30 GB free as <install directory>.
2) Run quma.exe probe --json to auto-detect the local iGPU architecture, combined GPU memory, and runtime status. If the probe reports insufficient GPU memory (< 11 GiB combined dedicated + shared) or unsupported hardware/driver requirements, stop and share the full diagnostic with me.
3) Run quma.exe install --catalog bundles\catalog.json --dir <install directory> to race mirrors and install the verified bundle (and runtime if needed) matched to this machine.
4) Run quma.exe doctor to confirm hardware, weights, and runtime status are READY.

3. Launch & Verify
1) Start the OpenAI-compatible server: quma.exe serve --dir <install directory> --port 8080
2) Check GET http://127.0.0.1:8080/health (confirm status == "ok") and query GET http://127.0.0.1:8080/v1/models to get the loaded model ID.
3) Send one English coding prompt and one Chinese prompt to POST http://127.0.0.1:8080/v1/chat/completions (stream: true), verify clean UTF-8 SSE output, and report measured tok/s and remaining free memory/VRAM.

Note: On shared-memory (UMA) platforms, avoid running other heavy GPU-memory apps concurrently.
```

</details>

## Quick Start

### Option A: Pre-built Release Binaries (Out-of-the-Box, Zero GPU SDK)

Download `quma.exe`, `quma-server.exe`, the engine DLL, and `bundles/` from [GitHub Releases (latest)](https://github.com/Zenon-Chen/Quma/releases/latest) (if `quma.exe probe` detects a missing platform runtime, `quma.exe install` automatically fetches and isolates the matching Fallback Runtime archive from the release):

<details open>
<summary><b>Install and launch commands</b></summary>

```cmd
REM 1. Probe local iGPU architecture, memory/UMA size, and runtime status
quma.exe probe

REM 2. Auto-match hardware, select fastest mirror (Hugging Face / ModelScope), and install verified blobs
quma.exe install --catalog bundles\catalog.json --dir D:\QumaData

REM 3. Start the OpenAI-compatible HTTP/SSE server (default http://127.0.0.1:8080/v1)
quma.exe serve --dir D:\QumaData --port 8080
```

Once `/health` is ready, point Cherry Studio, Open WebUI, SillyTavern, Cursor, or `curl` at `http://127.0.0.1:8080/v1` (query `GET /v1/models` to check the loaded model ID):

```cmd
curl http://127.0.0.1:8080/v1/chat/completions ^
  -H "Content-Type: application/json" ^
  -d "{\"model\":\"qwen4-35b-a3b\",\"stream\":true,\"enable_thinking\":false,\"messages\":[{\"role\":\"user\",\"content\":\"Write a clean Python LRUCache class.\"}]}"
```

> Already have a local weights directory? Launch directly without re-downloading:
> `quma.exe serve --catalog bundles\catalog.json --manifest bundles\manifests\qwen4-35b-a3b-gfx11.json --engine engine\quma_engine.dll --weights-root D:\weights --tokenizer D:\models\qwen4\bf16\tiktoken.model --port 8080`

</details>

<a id="build-from-source"></a>

<details>
<summary><b>Build From Source (Windows / Linux)</b></summary>

```cmd
REM 1. Windows AMD GFX11xx: produces 4-arch engine\quma-cli.exe and engine\quma_engine.dll
set ROCM_PATH=C:\path\to\rocm
build.bat

REM 2. Build zero-dependency Rust Launcher + Service Shell (+crt-static)
cd shell
cargo build --release
REM Outputs: shell\target\release\quma.exe and shell\target\release\quma-server.exe
```

`build.bat` locates ROCm in this order: `ROCM_PATH`, `ROCM_ROOT`, then the script default, and auto-detects the installed Windows SDK version. On Radeon 890M (`gfx1150`) and high-CU RDNA 3 / 3.5 GPUs, the CLI and DLL automatically select the matching optimized dispatch plan. See [GFX11 correctness checks and pure B=1 benchmarks](engine/tests/README.md).

```bash
# Linux AMD GFX11xx native HIP engine + OpenAI-compatible server (requires ROCm; set ROCM_PATH or HIPCXX if needed)
./build.sh
# Outputs: engine/build-linux/quma-cli and engine/build-linux/libquma_engine.so

cd shell
cargo build --release -p quma-server
# Launch Linux OpenAI server (add --hip-conservative if your ROCm/kernel hits MES queue resets)
./target/release/quma-server \
  --engine ../engine/build-linux/libquma_engine.so \
  --model /path/to/qwen4-35b-a3b-gfx11.quma \
  --ple /path/to/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file \
  --draft /path/to/dflash-Qwen4-35B-A3B-Q8_0.gguf \
  --tokenizer /path/to/tiktoken.model \
  --port 8080
```

```bash
# Linux / Windows AMD GFX90C (GCN 5.1 / Vega 8) zero-SDK engine (/dev/kfd on Linux, dynamic amdhip64.dll on Windows)
cmake -S engine/gfx90c -B engine/gfx90c/build -DCMAKE_BUILD_TYPE=Release
cmake --build engine/gfx90c/build -j
# Output: engine/gfx90c/build/quma-cli (embeds 138 zero-spill gfx90c HSACO kernels)
```

```cmd
REM Windows Intel Xe2-LPG (Lunar Lake / Arc 140V · 130V) zero-SDK Level Zero engine (MSVC or MinGW-w64 only, no oneAPI)
engine\xe2\build.bat
REM Output: engine\xe2\build\quma_xe2.exe (static KERNEL32.dll only, 159/159 zero-spill kernels)

REM Windows Intel Gen12.2 Xe-LP (UHD Graphics 770) zero-SDK Level Zero engine (MSVC or MinGW-w64 only, no oneAPI)
engine\xelp\build.bat
REM Output: engine\xelp\build\quma_xelp.exe (static KERNEL32.dll only, 93/93 zero-spill kernels)
```

</details>

<details>
<summary><b>Direct Pure-Engine CLI (Benchmark / Debug)</b></summary>

```cmd
REM Pure batch-1 decoding
engine\quma-cli.exe -m weights\Qwen4-35B-A3B-gfx11\qwen4-35b-a3b-gfx11.quma --ple weights\Qwen4-35B-A3B-engram-IQ4_NL\Qwen4-35B-A3B-engram-IQ4_NL.gguf_file -n 256

REM Adaptive tree speculative decoding with DFlash2 (supports both greedy and lossless --temp > 0 speculative sampling)
engine\quma-cli.exe -m weights\Qwen4-35B-A3B-gfx11\qwen4-35b-a3b-gfx11.quma --ple weights\Qwen4-35B-A3B-engram-IQ4_NL\Qwen4-35B-A3B-engram-IQ4_NL.gguf_file --draft weights\Qwen4-35B-A3B-DFlash2\dflash-Qwen4-35B-A3B-Q8_0.gguf -n 300

REM Verify bit-exact parity vs batch-1 decoding (works for greedy as well as --temp / penalty sampling)
engine\quma-cli.exe -m weights\Qwen4-35B-A3B-gfx11\qwen4-35b-a3b-gfx11.quma --ple weights\Qwen4-35B-A3B-engram-IQ4_NL\Qwen4-35B-A3B-engram-IQ4_NL.gguf_file --draft weights\Qwen4-35B-A3B-DFlash2\dflash-Qwen4-35B-A3B-Q8_0.gguf --verify-spec -n 200
```

</details>

## Prerequisites

### General Requirements (Pre-built Release Binaries — Recommended)

- Windows 11 x64 (Linux is distributed as a source-build bundle via `./build.sh` or `cmake`)
- A supported desktop/mobile UMA iGPU platform (see [Hardware](#hardware) above)
- `>= 16 GB` physical RAM; NVMe SSD with at least 30 GB free space recommended
- **Zero GPU compute SDK required on Windows**: no ROCm / oneAPI installation needed

### Platform-Specific Notes

- **AMD `GFX11xx` (RDNA 3 / 3.5 — `gfx1103` / `gfx1150` / `gfx1151` / `gfx1152`)**: Combined GPU-accessible memory (BIOS dedicated UMA + WDDM shared memory) of **11 GiB or more** (24 GB / 32 GB+ RAM laptops work out of the box even with Auto / 512M / 4G UMA; 16 GB RAM machines still require 8 GiB BIOS UMA to reach ~11.74 GiB combined); modern AMD Adrenalin drivers already include WHQL HIP 7 in `System32` (0 MiB extra runtime download), and older drivers work out of the box with the ~48 MiB Fallback HIP Runtime ZIP attached to GitHub Releases. On Linux, requires ROCm HIP runtime (tested with ROCm 7.2.3) and `/dev/kfd` access.
- **AMD `GFX90C` (GCN 5.1 / Vega 8)**: On Linux, requires Linux 6.12+ with read/write access to `/dev/kfd` and `/dev/dri/renderD*` (zero ROCm / HIP / Vulkan dependency), 32 GiB RAM and 16 GiB BIOS UMA recommended; on Windows, dynamically loads system `amdhip64.dll` with automatic COv5→COv4 fallback (`<= 10.0 GiB` total footprint).
- **Intel `Xe2-LPG` (Lunar Lake / Arc 140V · 130V, Windows native Level Zero CLI)**: Windows 11 x64 with Intel Graphics Driver (dynamically loads `System32\ze_loader.dll` and lazily loads `OpenCL.dll` only on ZEBin cache miss, zero oneAPI SDK dependency); `>= 32 GB` RAM recommended (strict `<= 11.00 GiB` GPU footprint).
- **Intel `Xe-LP` (Gen12.2 / UHD Graphics 770, Windows native Level Zero CLI)**: Windows 11 x64 with Intel Graphics Driver (dynamically loads `System32\ze_loader.dll` and isolated-child lazy `OpenCL.dll`, zero oneAPI SDK dependency); `>= 32 GB` RAM recommended (`17.19 GiB` PeakWS for `uhd-w4s`, `13.44 GiB` for compact `uhd-int3`).

<!-- Add platform-specific notes for upcoming backends here -->

<details>
<summary><b>Build From Source (Developers)</b></summary>

- Hardware and OS above
- Windows 10/11 SDK + MSVC Build Tools (Windows) or GCC 14+ / Clang + CMake 3.20+ (Linux)
- Rust stable toolchain (`cargo` / `rustc`, required only when building `shell/`)
- **AMD `GFX11xx` engine backend**: ROCm for Windows (tested with ROCm 10.2.0 / AMD clang 24.0.0) or Linux ROCm (tested with ROCm 7.2.3)
- **AMD `GFX90C` engine backend**: GCC / Clang / MSVC (C++20) and CMake 3.20+ (138-kernel HSACO is pre-embedded; ROCm Clang is only needed to rebuild `.hip` kernels)
- **Intel `Xe2-LPG` / `Xe-LP` engine backends (Windows)**: MSVC Build Tools or MinGW-w64 GCC (C++17) only — zero Intel oneAPI / OpenCL SDK required

</details>

## Benchmarks

### GFX11xx · Radeon 780M (Qwen4-35B-A3B)

Test platform: Ryzen 7 PRO 7840U / Radeon 780M 12 CU / 16 GB LPDDR5X / 8G UMA / 28W. All measurements are full end-to-end greedy generation on identical Qwen4 prompts, never run concurrently (in `v0.3.0` with `VQ4D-S10 + LM4_i8` v2 weights, `N=64` prefill, INT8 WMMA, and high-CU scheduling, 780M reaches **`276.81 tok/s`** at `3,603t` prefill and **`83.93 tok/s`** on `CODE_QS`; RX 7900 XT reaches **`1,130.42 tok/s`** at `2,048t` prefill).

| Task | `llama.cpp` GPU B=1 (`IQ2_XXS`) | `llama.cpp` GPU + `Q8_0` DF2 (`phoenix_turbo`) | `Quma` Pure B=1 | **`Quma` + `Q4_0` Tree (`N=8`)** | **`Quma` + `Q8_0` Tree (`N=8`)** | **`Quma` + Native `BF16` Tree (`N=8`)** | Speedup vs `llama.cpp` GPU + DF2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Python `LRUCache` (340t)** | 32.40 tok/s | 46.19 tok/s (`acc=3.74`) | 33.54 tok/s | **72.93 tok/s** | 68.07 tok/s (`acc=4.73`) | 71.90 tok/s (`acc=4.76`) | **`+47% ~ +58%`** |
| **MergeSort + BinarySearch (300t)** | 31.89 tok/s | 46.76 tok/s (`acc=4.11`) | 33.63 tok/s | **94.30 tok/s** E2E / **102.54 tok/s** decode | 89.99–94.17 tok/s (`acc=6.36`) | 86.30 tok/s (`acc=5.88`) | **`+92% ~ +119%` (`2.0×–2.2×`)** |
| **Chinese RDNA3 Tech Q&A (180t)** | 31.84 tok/s | 18.83 tok/s (`acc=1.65`) | 33.85 tok/s | **40.61 tok/s** (`acc=2.19`) | 39.38 tok/s | 40.01 tok/s (`acc=2.30`) | **`+109% ~ +116%` (`2.16×`)** |

### GFX90C · Radeon Vega 8 (Qwen4-35B-A3B, 138-Kernel Unified Medium, Linux `/dev/kfd`)

Test platform: Ryzen 7 5800H / Radeon Vega 8 (`gfx90c`, 8 CU) / 32 GB DDR4-3200 / 16G UMA / Debian 13 Linux 6.12, bare-metal `/dev/kfd` with zero ROCm/Vulkan dependencies, unified `qwen4-35b-a3b-gfx90c-medium.quma` (`PPL = 3.5395`, peak footprint `<= 10.0 GiB`, `78/78` passing & bit-exact under `--verify-spec`).

| Benchmark | Measured Result | Peak Footprint | Notes / Lift |
| :--- | :--- | :---: | :--- |
| **Pure B=1 Decode (`-n 128`)** | **`22.54 tok/s`** | `9.695 GiB` | `1.54×` `llama.cpp` Vulkan B=1 (`14.60 tok/s`) |
| **English Code (`K=6`, `W4` DF2)** | **`55.78 tok/s`** (`acc=5.52`) | `9.869 GiB` | **`3.82×`** Vulkan B=1 (`W8` DF2 `54.26 tok/s`, `9.989 GiB`) |
| **Algorithm (`K=4`, `W4` DF2)** | **`31.01 tok/s`** (`acc=3.06`) | `9.869 GiB` | **`2.12×`** Vulkan B=1 |
| **ZH-Prose (`K=4`, `W4` + B=1 Bypass)** | **`23.85 tok/s`** (`+18.4%`) | `9.869 GiB` | Zero-hole unbiased EMA adaptive bypass |
| **Batch Prefill `PF512` / `PF2048`** | **`163.10`** / **`143.45 tok/s`** | `<= 9.87 GiB` | `1.60–1.71×` vs `PF8` (`+0.0 MiB` VRAM) |

### Intel Xe2-LPG · Arc 140V (Qwen4-35B-A3B, Windows Native Level Zero)

Test platform: Intel Core Ultra 7 258V / Arc 140V (Lunar Lake, Xe2-LPG) / 32 GB LPDDR5X-8533 / Windows 11 (driver `32.0.101.9261`, `ctx=4096`, `IQ4_NL` PLE ON, strictly serial; full-throttle `SCR=0` and matched-state `SCR=1` labeled).

| Workload / Metric | `llama.cpp b13801` Vulkan (`UD-IQ1_S/M`, `SCR=1`) | `Quma-Xe2` Pure `N=1` | `Quma-Xe2` `P1` + `Q8_0` Tree | **`Quma-Xe2` `P2-Deep14` + `Q8_0` Tree** | Lift / Quality |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Prefill `1,927t` (`c=128`)** | `320.5 tok/s` | — | `560.2` (`SCR=1`) / `557.2` (`SCR=0`) | **`579.1 tok/s`** (`SCR=0`) | **`1.75×`** (`SCR=1`) / **`3.15×`** vs `N=16` |
| **Prefill `3,819t` (`c=128`)** | — | — | `408.4` (`SCR=1`) / `501.9` (`SCR=0`) | **`526.6 tok/s`** (`SCR=0`) | `P2` `+4.9%` (`SCR=0`) |
| **Pure `N=1` Decode** | `24.3–25.2 tok/s` | `36.8–37.9` (`SCR=1`) / **`39.5–40.2`** (`SCR=0`) | — | — | **`1.51×`** Vk / **`3.35×`** CPU (`SCR=1`) |
| **EN Code `LRUCache`** | `37.0–44.4 tok/s` (`O(1)` FAIL) | `39.6–40.2` (`SCR=0`) | `109.5` (`SCR=1`) / **`121.7`** (`SCR=0`) | **`101.9 tok/s`** (`SCR=0`, `O(1)` **PASS**) | **`2.46×`** length-matched / `2.96×` raw (`SCR=1`) |
| **Algorithm `LIS`** | `10.1 tok/s` (FAIL) | `37.9` (`SCR=1`) | **`64.3 tok/s`** (`SCR=1`) | Exact LIS **PASS** | **`6.39×`** (`SCR=1`) |
| **ZH Tech Q&A** | `13.1 tok/s` | `37.9` (`SCR=1`) | **`51.5 tok/s`** (`SCR=1`) | **`+16.2%`** speed / **`+45.7%`** acc vs `P1` | **`3.93×`** (`SCR=1`) |

### Intel Xe-LP · UHD Graphics 770 (Qwen4-35B-A3B, Windows Native Level Zero)

Test platform: Intel Core i7-12700 / UHD Graphics 770 (`PCI 0x8086:0x4680`, Gen12.2 Xe-LP, 32 EU, fixed `128-GRF`, zero XMX/DPAS) / 64 GB DDR4-3200 (`42.27 GB/s` cold-pool ceiling) / Windows 11 x64. All compared models were quantized from the exact same official BF16 checkpoint, IMatrix, `IQ4_NL` PLE, and DFlash2 drafter; strictly serial single-process alternating runs (`ctx=4096`, greedy, `--no-think`, bit-exact under `--verify-spec`, co-installed dGPU `0 %, 0 MiB`).

| Workload | `llama.cpp b13852` Vulkan0 iGPU (`N=1` / `DF2 n=3`) | `llama.cpp b13852` CPU 12T (`N=1` / `DF2 n=3`) | `Quma-XeLP` `uhd-w4s` Pure `N=1` | **`Quma-XeLP` `uhd-w4s` + DF2 Tree (`N=8`)** | Speedup vs Vulkan0 / CPU 12T |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **EN Code `LRUCache`** | PF `18.8/19.6` · DEC `6.50 / 9.94` | PF `95.4/79.4` · DEC `15.26 / 23.59` | PF **`101.2`** · DEC **`17.29`** | PF **`100.4`** · DEC **`43.70`** (`38.10` @768t, `acc=6.10`) | **`4.40×` iGPU** / **`1.85×` CPU 12T** |
| **Algorithm `LIS`** | PF `13.6/13.5` · DEC `6.54 / 8.57` | PF `90.6/75.4` · DEC `15.39 / 20.44` | PF `99.3` · DEC `16.75` | PF **`102.2`** · DEC **`27.55`** (`acc=3.56`) | **`3.21×` iGPU** / **`1.35×` CPU 12T** |
| **ZH Prose (Low-Entropy)** | PF `8.2/8.6` · DEC `6.29 / 4.17` (`-33.7%`!) | PF `80.9/65.9` · DEC `15.82 / 10.73` (`-32.2%`!) | PF `93.1` · DEC `16.62` | PF **`94.0`** · DEC **`16.63`** (dynamic bypass, `0%` loss) | **`3.99×` iGPU** / **`1.55×` CPU 12T** |
| **Long Context `2110t` (`c=128`, 3/3)** | PF `43.5/41.9` · DEC `5.49 / 9.28` | PF `80.4/69.6` · DEC `14.28 / 23.55` | PF `99.7` · DEC `16.37` | PF **`110.3`** · DEC **`40.09`** (`acc=6.80`; `41.91` @8K) | **`4.32×` iGPU** / **`1.70×` CPU 12T** |
| **Peak Working Set (`PeakWS`)** | `30.29 / 30.97 GiB` | `35.96 / 36.42 GiB` | **`16.87 GiB`** | **`17.19 GiB`** (`uhd-int3`: **`13.44 GiB`**) | **`-44.5%` / `-52.8%` RAM** |

<!-- Add upcoming benchmark subsections below -->

## CLI Reference

<details open>
<summary><b>Launcher (<code>quma.exe</code>) &amp; Service Shell (<code>quma-server</code>)</b></summary>

| Command / Flag | Description |
| :--- | :--- |
| `quma.exe probe [--json] [--dir <path>]` | Probe PCI GPU ID, iGPU architecture, 64-bit DXGI UMA, physical RAM, NVMe seek penalty, and runtime status. |
| `quma.exe doctor --catalog <path> [--weights-root <dir>]` | Match hardware against `catalog.json` and verify engine DLL, weights, and runtime integrity. |
| `quma.exe install --catalog <path> [--dir <path>] [--mirror auto\|modelscope\|hf] [--dry-run]` | Race mirrors and perform resumable chunked SHA-256 download into the content-addressed store. |
| `quma.exe serve [--dir <path>] [--host 127.0.0.1] [--port 8080] [--ctx 2048] [--default-thinking high] [--greedy-lock] [--no-draft] [--no-prewarm]` | Precheck port availability, auto-wire isolated runtime dir if needed, and supervise `quma-server` in a Win32 Job Object (unlocks lossless speculative sampling by default with official Qwen4 defaults; `--greedy-lock` locks deterministic greedy mode). |
| `quma-server` Linux-only Flag | `--hip-conservative`: single hardware queue, disables hipGraph, prewarming, SDMA, and pageable USERPTR to avoid MES queue resets on affected ROCm/kernel combos. |
| `quma-server` HTTP Endpoints | `POST /v1/chat/completions` (SSE / JSON, with `presence_penalty` / `frequency_penalty` / `repetition_penalty`), `GET /v1/models`, `GET /v1/models/:id`, `GET /health`, `POST /v1/quma/reset`. |

</details>

<details>
<summary><b>Pure Engine CLI (<code>engine\quma-cli.exe</code> / <code>quma-cli</code>)</b></summary>

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-m <path>` | required | Target-model weights (`.quma`). |
| `--ple <path>` | required | GGUF file that holds the PLE (n-gram embedding) table. |
| `--draft <path>` | none | DFlash2 drafter weights: `Q4_0` GGUF, `Q8_0` GGUF, or BF16 `.safetensors`. Without it, decoding is plain batch 1. |
| `-n <count>` | `64` | Number of tokens to generate. |
| `--ctx <length>` | `2048` | Context length. |
| `--temp <t>` | `0.0` | Sampling temperature; `0` runs pure greedy, `> 0` runs exact lossless deterministic-tree speculative sampling. |
| `--top-p <p>` / `--top-k <k>` | `1.0` / `0` | Nucleus sampling threshold and Top-K cutoff (`0` = full vocabulary). |
| `--presence-penalty` / `--frequency-penalty` / `--repeat-penalty` | `0.0` / `0.0` / `1.0` | Request-scoped generated-token penalties (prompt tokens are never penalized). |
| `--seed <u64>` | `0` | Deterministic SplitMix64 sampling seed. |
| `--draft-n <n>` | `8` | Tree nodes verified per speculative round (clamped to 2–8). |
| `--draft-vocab <size>` | `0` (auto) | Drafter vocabulary size; `0` adapts it to the prompt and the tokens being generated. |
| `--tree-temp <t>` | `2.0` | Temperature used when building the draft tree. |
| `--spec-mode <mode>` | `tree` | `tree` or `chain` drafting. |
| `--adapt` / `--no-adapt` | adapt on | Turn the adaptive verify-budget and draft-depth scheduler on or off. |
| `--verify-spec` | off | Check that speculative output is bit-identical to batch-1 decoding (works for both greedy and sampled/penalized modes). |
| `--no-graph` | off | Disable `hipGraph` capture and replay. |
| `--profile` | off | Print a per-module timing breakdown for batch sizes 1, 5, 6, and 8. |
| `--bench-steps` | off | Benchmark 40-layer step times for batch sizes 1, 5, 6, and 8. |
| `--debug-det` | off | Run the determinism check and exit. |
| `--debug-draft` | off | Print drafter diagnostics for the first rounds. |
| `--moe-gu-scale <s>` | `1.063` | Runtime scale for the MoE `gate_up` output. |
| `--moe-dn-scale <s>` | auto (`1.0` v2 / `1.042` v1) | Runtime scale for the MoE `down` output. |
| `--dump-logits <path>` | none | Write the logits after the prompt to a file (raw float32) and print the top 5. |
| `--tokens <ids>` | built-in prompt | Prompt as comma-separated token IDs. |

</details>

## Known Limitations

- **`GFX11xx` (RDNA 3 / 3.5)**: The APU must expose at least **11 GiB** of combined GPU-accessible memory (`DedicatedVideoMemory + SharedSystemMemory`, with `>= 16 GB` physical RAM recommended; 24 GB / 32 GB+ RAM machines work even with 4 GiB or Auto/512M UMA, whereas 16 GB RAM machines still require 8 GiB BIOS UMA to reach ~11.74 GiB combined). Inference runs strictly single-flight — avoid running other heavy GPU workloads concurrently. On Linux, `quma-server` and `quma-cli` are built and launched directly from source.
- **`GFX90C` (GCN 5.1 / Vega 8)**: Provides the Linux `/dev/kfd` and zero-SDK Windows dynamic `amdhip64.dll` source-built CLI engine and converters (`engine/gfx90c/`, 138-kernel HSACO); the Windows launcher and OpenAI service shell remain `GFX11xx`-only.
- **`Intel Xe2-LPG` (Arc 140V / 130V) & `Intel Xe-LP` (UHD Graphics 770)**: Currently provide zero-SDK native Windows Level Zero CLI engines, offline converters (`engine/xe2/`, `engine/xelp/`), and weight manifests; Windows launcher and OpenAI service shell integration is planned.
- **Speculative sampling & defaults**: All four architectures support exact lossless deterministic-tree speculative sampling (`temperature > 0`) and repetition penalties. `quma-server` / `quma serve` unlocks sampling by default using official Qwen4 Thinking/Non-thinking defaults; pass `--greedy-lock` or send `temperature: 0` for deterministic greedy benchmarks.

## Directory Layout

<details>
<summary><b>Repository layout and module map</b></summary>

```
Quma/
├── README.md                             Chinese README
├── README.en.md                          English README (this file)
├── CHANGELOG.md                          Release history
├── LICENSE                               MITNC-1.0 license
├── .gitignore                            Files kept out of version control
├── build.bat                             Windows build script for engine\quma-cli.exe and engine\quma_engine.dll
├── build.sh                              Linux build script for engine/build-linux/quma-cli and libquma_engine.so
├── docs/assets/qq-group-2151071903.jpg   Quma Developer QQ Group (2151071903) QR code
├── engine/                               Pure bare-metal C++/HIP & Level Zero engines (zero tokenizer / zero HTTP)
│   ├── quma_capi.h                       Pure token-ID C ABI v1.1 header (v1.0 backward-compatible, extern "C")
│   ├── quma_engine_dll.cu                Hardened library exports, graph prewarm, and error-safe lifecycle
│   ├── quma_dflash2_lib.cuh              Library-mode DFlash2 (4-tier draft graph cache, zero exit())
│   ├── quma_format.h                     .quma weight format definition (dual v1 Base-5 + v2 VQ4D-S10/LM4_i8)
│   ├── quma_host.h / quma_ple.h          Cross-platform (Windows/Linux) file mapping and validated PLE reader
│   ├── quma_kernels.cuh                  HIP kernels for target model, INT8 WMMA prefill, and lossless sampling/penalties
│   ├── quma_dflash2.cuh                  CLI DFlash2 drafter and adaptive tree scheduler
│   ├── quma_engine.cu                    CLI entry point, PLE reader, and hipGraph orchestration
│   ├── gfx90c/                           AMD GCN 5.1 (Vega 8) Linux /dev/kfd + Windows dynamic HIP engine, 138-kernel HSACO, converters & tests
│   ├── xe2/                              Intel Xe2-LPG (Arc 140V) zero-SDK Windows Level Zero engine, 159 zero-spill OpenCL 3.0 kernels & converters
│   └── xelp/                             Intel Gen12.2 Xe-LP (UHD 770) zero-SDK Windows Level Zero engine, 93 zero-spill OpenCL 3.0 kernels & converter
├── shell/                                Zero-dependency Rust Launcher & Service Shell (+crt-static)
│   ├── Cargo.toml                        Cargo workspace manifest
│   ├── .cargo/config.toml                Windows MSVC static CRT config
│   └── crates/
│       ├── quma-core/                    Shared schemas, SHA-256, content-addressed BlobStore, C ABI v1.1 types
│       ├── quma-server/                  OpenAI HTTP/SSE Service Shell (Windows/Linux, tiktoken, UTF-8 FSM, tool-arg order)
│       └── quma-launcher/                Windows Launcher (DXGI probe, mirror racer, resumable downloader, Job Object)
└── bundles/                              Logical inference bundle catalog, manifests, and locked presets
    ├── catalog.json                      Hardware PCI/UMA match rules and bilingual BIOS UMA diagnostics
    ├── manifests/qwen4-35b-a3b-gfx11.jsonContent-addressed bundle manifest (engine/runtime/weights/shared)
    ├── manifests/qwen4-35b-a3b-xe2.json  Intel Xe2-LPG (Arc 140V `P2-Deep14`) bundle manifest
    ├── manifests/qwen4-35b-a3b-xelp.json Intel Gen12.2 Xe-LP champion 4-bit (`uhd-w4s`) bundle manifest
    ├── manifests/qwen4-35b-a3b-xelp-int3.json Intel Gen12.2 Xe-LP compact 3-bit (`uhd-int3`) bundle manifest
    └── presets/qwen4-35b-a3b-gfx11.json  Hardware-locked optimal parameters for RDNA 3 / 3.5 (with Qwen4 sampling defaults)
```

</details>

## Docs

<details>
<summary><b>Bilingual section index</b></summary>

| 中文文档 | English Docs | Description |
|---|---|---|
| [核心特性](README.md#核心特性) | [Key Features](#key-features) | iGPU-specific tuning, dedicated inference kernels, 3-layer distribution |
| [硬件支持](README.md#硬件支持) | [Hardware](#hardware) | Supported iGPU architectures and `probe` hardware check |
| [版本](README.md#版本) | [Versions](#versions) | Platform editions, weight repository links, file list, and license |
| [兼容客户端](README.md#兼容客户端) | [Compatible Clients](#compatible-clients) | OpenAI-compatible ecosystem apps and tools |
| [快速部署](README.md#快速部署) | [Quick Deploy](#quick-deploy) | Hand one prompt to an agent and finish local deployment in one go |
| [快速开始](README.md#快速开始) | [Quick Start](#quick-start) | Pre-built release quick start, Windows/Linux source build, and CLI examples |
| [环境要求](README.md#环境要求) | [Prerequisites](#prerequisites) | General and platform prerequisites plus source-build toolchain |
| [性能基准](README.md#性能基准) | [Benchmarks](#benchmarks) | Per-platform comparison benchmarks |
| [CLI 参数](README.md#cli-参数) | [CLI Reference](#cli-reference) | Launcher, Service Shell, and engine CLI flags |
| [已知限制](README.md#已知限制) | [Known Limitations](#known-limitations) | Known limitations |
| [目录结构](README.md#目录结构) | [Directory Layout](#directory-layout) | Repository layout and module map |
| [开发交流与反馈](README.md#开发交流与反馈) | [Community & Feedback](#community--feedback) | Quma Developer QQ Group (`2151071903`) and GitHub Issues |
| [许可协议](README.md#许可协议) | [License](#license) | Code under MITNC-1.0, weights under Apache 2.0 |
| [更新日志](CHANGELOG.md) | [Changelog](CHANGELOG.md) | Release history and change details |

</details>

## Community & Feedback

Join the **Quma Developer QQ Group: `2151071903`** to discuss iGPU architecture support, benchmark results, weight deployment, and contributions — or open an issue on [GitHub Issues](https://github.com/Zenon-Chen/Quma/issues).

<p align="center">
  <img src="docs/assets/qq-group-2151071903.jpg" alt="Quma Developer QQ Group 2151071903" width="260"><br>
  <sub>Scan to join Quma Developer QQ Group: <b>2151071903</b></sub>
</p>

## License

The code in this project is released under the MITNC-1.0 license; see [LICENSE](LICENSE). The model weights are released under the Apache 2.0 license. The optional Fallback HIP Runtime ZIP bundles third-party components from AMD TheRock (MIT / Apache-2.0 WITH LLVM-exception) and Microsoft Visual C++ Redistributable; see `THIRD_PARTY_NOTICES.txt` inside the archive.

## Acknowledgments

Thanks to [llama.cpp](https://github.com/ggml-org/llama.cpp) and [Unsloth](https://unsloth.ai). Without their exceptionally outstanding work, this project would not exist.

Our very special thanks go to BeatSeat, who provided tremendous help to this project.

Thanks to frankandleaf and emikeliu for the inspiration and unstinting support.

Thanks to all community contributors — especially our `v0.3.0` first-time contributors **[@kamilikk](https://github.com/kamilikk)** (PR #7), **[@CloverIris](https://github.com/CloverIris)** (PR #6), **[@philippe-granet](https://github.com/philippe-granet)** (PR #13), and **[@lyongji](https://github.com/lyongji)** (PR #16), as well as earlier contributor **[@yuunnn-w](https://github.com/yuunnn-w)** (PR #5).

<sub><a href="LICENSE">MITNC-1.0 License</a> · <a href="CHANGELOG.md">Changelog</a> · <a href="README.md">简体中文</a></sub>
