<div align="center">

# Quma

**English** | [简体中文](README.md) | [Changelog](CHANGELOG.md)

High-performance, out-of-the-box AI inference engine for desktop UMA platforms

[![Version](https://img.shields.io/badge/version-v0.1.0-orange.svg)](CHANGELOG.md) [![License](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE) [![Platform](https://img.shields.io/badge/Platform-Windows%2011-0078D4.svg?logo=windows&logoColor=white)](#prerequisites) [![C++](https://img.shields.io/badge/C%2B%2B-17-00599C.svg?logo=c%2B%2B&logoColor=white)](#prerequisites) [![Model](https://img.shields.io/badge/Model-Qwen4--35B--A3B-6F42C1.svg)](#weights)

</div>

---

## Why This Project

Most general-purpose inference engines are optimized for CPUs or discrete GPUs. On desktop integrated-graphics platforms they tend to be inefficient, too large for the available video memory, or hard to deploy. This project sets out to build an efficient, usable, and approachable local inference platform for laptops, mini PCs, and other iGPU machines, so that this valuable edge compute can actually be put to use. We take care of the lengthy testing and tuning; users only need to enjoy an out-of-the-box AI service.

## Key Features

- **Tuned specifically for iGPUs**: the optimal memory layout and quantization strategy are baked into a custom `.quma` weight format. No time-consuming testing or tuning is needed on the user's side: the same out-of-the-box high performance on matching hardware.
- **One architecture, one strategy**: inference kernels are written by hand for this hardware, squeezing the most out of it instead of wasting memory bandwidth.
- **Bare-metal, written from scratch**: no redundant baggage. Lean and efficient, wasting none of the user's memory or storage.

> The project is currently developed on the Ryzen 7 7840U with its Radeon 780M iGPU, and supports all AMD APUs on the RDNA 3 and RDNA 3.5 architectures (codenames GFX1103, GFX1150, GFX1151, and GFX1152). Support for Xe-LP (11th/12th/13th-gen Core H45 platforms) and GCN 5.1 (Ryzen 4000 and 5000 H45 platforms) is coming soon, along with packaged weights in more sizes and support for more models. Issues and PRs are welcome. A desktop release with richer features is also in development. Stay tuned.

## Quick Deploy

Copy the prompt below and hand it to your agent. It takes care of the whole local deployment in one go: downloading weights, building, verifying, and the first run, so you only have to confirm the result at the end.

```text
Please deploy Quma on this machine and get one successful inference run. Quma is an AI inference engine for desktop UMA platforms, running on AMD integrated graphics (RDNA 3 / RDNA 3.5 APUs).

Repository URL: https://github.com/Zenon-Chen/Quma
Weight download URL (either one):
  - Hugging Face: https://huggingface.co/TurmpC/Quma
  - ModelScope: https://www.modelscope.cn/models/ZenonChen/Quma
Install directory: pick it yourself (see step 2)

1. Check the environment first. If any item fails, stop and tell me.
1) OS: Windows 10 or Windows 11, x64. This project is developed and tested on Windows 11; Windows 10 is untested. If I am on Windows 10, tell me that and let me decide whether to continue.
2) GPU: an AMD APU whose integrated graphics are RDNA 3 or RDNA 3.5.
3) UMA: at least 8 GiB of memory assigned to the iGPU in the BIOS. 16 GB or more of system RAM is recommended.
4) Disk: at least 30 GB free for the install drive below.
5) ROCm: ROCm for Windows installed (the development package with HIP and clang++). Tell me its install path. If it is missing, stop and explain; do not download or install it on your own.
6) Windows SDK: Windows 10/11 SDK installed.

2. Download
1) Pick an install directory yourself: choose the drive with the most free space that meets the 30 GB requirement above, and use a path without spaces or non-ASCII characters. Tell me the path you chose.
2) Clone the repository into <install directory>\Quma.
3) Download the weights from the repository above into <install directory>\weights, keeping the three subfolders, and check the file sizes:
   - Qwen4-35B-A3B-gfx11\qwen4-35b-a3b-gfx11.quma: about 10.56 GiB (target-model weights)
   - Qwen4-35B-A3B-engram-IQ4_NL\Qwen4-35B-A3B-engram-IQ4_NL.gguf_file: about 10.73 GiB (PLE table)
   - Qwen4-35B-A3B-DFlash2\dflash-Qwen4-35B-A3B-Q8_0.gguf: about 411 MiB (speculative-decoding drafter)
   Alternatively, hf download TurmpC/Quma --include "Qwen4-35B-A3B-gfx11/*" "Qwen4-35B-A3B-DFlash2/dflash-*Q8_0.gguf" "Qwen4-35B-A3B-engram-IQ4_NL/*" --local-dir <install directory>\weights fetches only the three required files.

3. Build
1) Open a command prompt and set ROCM_PATH to my ROCm install path, for example: set ROCM_PATH=C:\path\to\rocm
2) Run build.bat and confirm that engine\quma-cli.exe exists. The script detects the installed Windows SDK version automatically. If it reports that ROCm or the SDK cannot be found, paste the full error output to me.

4. Verify
Run the following from <install directory>\Quma (make sure %ROCM_PATH%\bin is on PATH), replacing <install directory> with the path you chose:

engine\quma-cli.exe -m <install directory>\weights\Qwen4-35B-A3B-gfx11\qwen4-35b-a3b-gfx11.quma --ple <install directory>\weights\Qwen4-35B-A3B-engram-IQ4_NL\Qwen4-35B-A3B-engram-IQ4_NL.gguf_file --draft <install directory>\weights\Qwen4-35B-A3B-DFlash2\dflash-Qwen4-35B-A3B-Q8_0.gguf --verify-spec -n 200

Confirm that the output contains first_diff = -1, which means speculative decoding matches token-by-token decoding bit for bit.

5. Run
Generate 256 tokens with the command below, then decode the generated token IDs into text and show it to me:

engine\quma-cli.exe -m <install directory>\weights\Qwen4-35B-A3B-gfx11\qwen4-35b-a3b-gfx11.quma --ple <install directory>\weights\Qwen4-35B-A3B-engram-IQ4_NL\Qwen4-35B-A3B-engram-IQ4_NL.gguf_file --draft <install directory>\weights\Qwen4-35B-A3B-DFlash2\dflash-Qwen4-35B-A3B-Q8_0.gguf -n 256

Notes:
- The engine uses graphics memory only. Do not run anything else that uses the GPU at the same time.
- The engine accepts token IDs only, not text. To ask a different question, the text has to be tokenized with the Qwen4 tokenizer first and passed via --tokens as comma-separated IDs.
- When everything is done, report the verification result, the measured generation speed (tok/s), and the remaining free video memory.
```

## Benchmarks

Test platform: Ryzen 7 PRO 7840U / Radeon 780M 12 CU / 16 GB LPDDR5X / 8G UMA / 28W. All measurements are full end-to-end greedy generation on identical Qwen4 prompts, never run concurrently.

| Task | `llama.cpp` GPU B=1 (`IQ2_XXS`) | `llama.cpp` GPU + `Q8_0` DF2 (`phoenix_turbo`) | `Quma` Pure B=1 | **`Quma` + `Q4_0` Tree (`N=8`)** | **`Quma` + `Q8_0` Tree (`N=8`)** | **`Quma` + Native `BF16` Tree (`N=8`)** | Speedup vs `llama.cpp` GPU + DF2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Python `LRUCache` (340t)** | 32.40 tok/s | 46.19 tok/s (`acc=3.74`) | 33.54 tok/s | 68.88–71.23 tok/s (`acc=4.50`) | **72.81–74.00 tok/s** (`acc=4.76`) | 71.90 tok/s (`acc=4.76`) | **`+58% ~ +60%`** |
| **MergeSort + BinarySearch (300t)** | 31.89 tok/s | 46.76 tok/s (`acc=4.11`) | 33.63 tok/s | **93.62 tok/s** (`acc=6.00`) | 86.51–88.19 tok/s (`acc=5.88`) | 86.30 tok/s (`acc=5.88`) | **`+85% ~ +100%` (`2.0×`)** |
| **Chinese RDNA3 Tech Q&A (180t)** | 31.84 tok/s | 18.83 tok/s (`acc=1.65`) | 33.85 tok/s | **40.61 tok/s** (`acc=2.19`) | 40.20–40.23 tok/s (`acc=2.30`) | 40.01 tok/s (`acc=2.30`) | **`+113% ~ +116%` (`2.16×`)** |

- Reference: CPU Unsloth Original `IQ2_XS` + `Q8_0` DF2 (full 248K vocab) reaches `EN_LRU` `12.30 tok/s (acc=4.15)`, `CODE_QS` `13.20 tok/s (acc=4.62)`, `ZH_RDNA3` `8.39 tok/s (acc=2.14)`, so Quma matches or exceeds the original Unsloth `IQ2_XS` acceptance on every task.
- Real 40-layer `hipGraph` verify step times: `N=1: 29.20 ms`, `N=5: 42.96 ms`, `N=6: 45.51 ms`, `N=8: 52.20 ms`.
- Speculative exactness (`--verify-spec`): **100% BIT-EXACT PASS (`first_diff = -1`, 200/200 tokens)** for both `Q4_0` and native `BF16` DFlash2.

## Prerequisites

- Windows 11 x64
- An AMD APU with RDNA 3 or RDNA 3.5 graphics
- BIOS UMA frame buffer of 8 GiB or more
- ROCm for Windows with HIP and `clang++` (tested with ROCm 10.2.0 and AMD clang 24.0.0)
- Windows 10/11 SDK
- At run time, the ROCm `bin` directory on `PATH`, so that `amdhip64_7.dll` can be loaded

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

The model weights are released under the Apache 2.0 license. The PLE table is reproduced from [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/engram) and the DFlash2 drafter from [incoai/Qwen4-35B-A3B-DFlash2](https://www.modelscope.cn/models/incoai/Qwen4-35B-A3B-DFlash2); both can be downloaded from either place.

## Quick Start

### Build

```cmd
set ROCM_PATH=C:\path\to\rocm
build.bat
```

`build.bat` locates ROCm in this order: the `ROCM_PATH` environment variable, the `ROCM_ROOT` environment variable, then the default path inside the script. The Windows SDK version is detected automatically. The build writes `engine\quma-cli.exe`.

### Run

```cmd
REM Pure batch-1 decoding
engine\quma-cli.exe -m weights\Qwen4-35B-A3B-gfx11\qwen4-35b-a3b-gfx11.quma --ple weights\Qwen4-35B-A3B-engram-IQ4_NL\Qwen4-35B-A3B-engram-IQ4_NL.gguf_file -n 256

REM Adaptive tree speculative decoding with a DFlash2 drafter (Q4_0 GGUF, Q8_0 GGUF, or BF16 .safetensors)
engine\quma-cli.exe -m weights\Qwen4-35B-A3B-gfx11\qwen4-35b-a3b-gfx11.quma --ple weights\Qwen4-35B-A3B-engram-IQ4_NL\Qwen4-35B-A3B-engram-IQ4_NL.gguf_file --draft weights\Qwen4-35B-A3B-DFlash2\dflash-Qwen4-35B-A3B-Q8_0.gguf -n 300

REM Check that speculative output is bit-identical to batch-1 decoding
engine\quma-cli.exe -m weights\Qwen4-35B-A3B-gfx11\qwen4-35b-a3b-gfx11.quma --ple weights\Qwen4-35B-A3B-engram-IQ4_NL\Qwen4-35B-A3B-engram-IQ4_NL.gguf_file --draft weights\Qwen4-35B-A3B-DFlash2\model.safetensors --verify-spec -n 200
```

## CLI Reference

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
| `--tokens <ids>` | built-in "Hello, world" prompt | Prompt as comma-separated token IDs. |

## Known Limitations

- The APU must expose at least 8 GiB of UMA (BIOS frame buffer).

## Docs

| 中文文档 | English Docs | Description |
|---|---|---|
| [为什么做](README.md#为什么做) | [Why This Project](#why-this-project) | Where the project comes from and what it aims for |
| [核心特性](README.md#核心特性) | [Key Features](#key-features) | iGPU-specific tuning, dedicated inference kernels, bare-metal implementation |
| [快速部署](README.md#快速部署) | [Quick Deploy](#quick-deploy) | Hand one prompt to an agent and finish the local deployment in one go |
| [性能基准](README.md#性能基准) | [Benchmarks](#benchmarks) | Test platform and end-to-end comparison data |
| [环境要求](README.md#环境要求) | [Prerequisites](#prerequisites) | System, hardware, and ROCm toolchain |
| [权重](README.md#权重) | [Weights](#weights) | Weight repository links, file list, and license |
| [快速开始](README.md#快速开始) | [Quick Start](#quick-start) | Build and run examples |
| [CLI 参数](README.md#cli-参数) | [CLI Reference](#cli-reference) | All command-line flags |
| [已知限制](README.md#已知限制) | [Known Limitations](#known-limitations) | Known limitations |
| [目录结构](README.md#目录结构) | [Directory Layout](#directory-layout) | What each file in the repository does |
| [许可协议](README.md#许可协议) | [License](#license) | Code under MITNC-1.0, weights under Apache 2.0 |
| [更新日志](CHANGELOG.md) | [Changelog](CHANGELOG.md) | Release history and change details |

## Directory Layout

```
Quma/
├── README.md              Chinese README
├── README.en.md           English README (this file)
├── CHANGELOG.md           Release history
├── LICENSE                MITNC-1.0 license
├── .gitignore             Files kept out of version control
├── build.bat              One-click build script
└── engine/
    ├── quma_format.h     .quma weight format definition
    ├── quma_kernels.cuh  HIP kernels for the target model and the speculative verify path
    ├── quma_dflash2.cuh  DFlash2 drafter: loader, GPU drafter, and adaptive tree scheduler
    └── quma_engine.cu    Engine, PLE reader, hipGraph orchestration, and CLI entry point
```

## License

The code in this project is released under the MITNC-1.0 license; see [LICENSE](LICENSE). The model weights are released under the Apache 2.0 license.

## Acknowledgments

Thanks to [llama.cpp](https://github.com/ggml-org/llama.cpp) and [Unsloth](https://unsloth.ai). Without their exceptionally outstanding work, this project would not exist.

Our very special thanks go to BeatSeat, who provided tremendous help to this project.

Thanks to frankandleaf and emikeliu for the inspiration and unstinting support.
