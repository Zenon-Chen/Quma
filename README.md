<div align="center">

# Quma

**简体中文** | [English](README.en.md) | [更新日志](CHANGELOG.md)

面向桌面端 UMA 架构平台的高性能开箱即用 AI 服务引擎

[![Version](https://img.shields.io/badge/version-v0.2.0-orange.svg)](CHANGELOG.md) [![License](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE) [![Platform](https://img.shields.io/badge/Platform-Windows%2011-0078D4.svg?logo=windows&logoColor=white)](#环境要求) [![C++](https://img.shields.io/badge/C%2B%2B-17-00599C.svg?logo=c%2B%2B&logoColor=white)](#从源码构建) [![Rust](https://img.shields.io/badge/Rust-2021-DEA584.svg?logo=rust&logoColor=white)](#从源码构建) [![Model](https://img.shields.io/badge/Model-Qwen4--35B--A3B-6F42C1.svg)](#权重)

</div>

---

## 为什么做

目前通用的推理引擎大多为 CPU 或独显进行优化，在桌面核显平台上存在效率低下、放不进显存或是部署困难等问题。本项目旨在为笔记本或小主机、核显主机等平台开发一个高效、可用、易用的本地推理平台，充分解放出这些具有较高价值的边缘算力，复杂的测试调优过程由我们来解决，用户只需要享受开箱即用的 AI 服务。

## 核心特性

- **在 iGPU 上专门调优**：将最优的内存排布与量化策略固化为自定义的 `.quma` 权重格式，用户无需费时费力进行复杂的测试和调优，即可在对应硬件上获得开箱即用的高性能。
- **一个架构、一个策略**：专门编写高效的推理内核，将硬件效率发挥到极致，避免带宽的浪费。
- **三层解耦的开箱即用架构**：零外部依赖的启动器（`quma.exe`）、完整 OpenAI 兼容服务壳层（`quma-server.exe`）与纯裸金属推理引擎（`quma_engine.dll`）彻底解耦，无需安装 ROCm SDK 即可直接运行。

> 项目目前基于 Ryzen 7 7840U 的 780M 核显平台开发，支持所有 RDNA 3 与 RDNA 3.5 架构（代号 GFX1103、GFX1150、GFX1151、GFX1152）的 AMD APU。我们将很快提供对 Xe-LP 架构（11、12、13 代酷睿 H45 平台）与 GCN 5.1（4000 系与 5000 系锐龙 H45 平台）的支持，并将提供更多尺寸的封装权重，支持更多模型。欢迎向我们提出 issue 与 PR。

## 三层开箱即用架构

```text
用户 / OpenAI 客户端（Cherry Studio、Open WebUI、Cursor、Python SDK）
        │  HTTP / SSE (/v1/chat/completions, /v1/models, /health)
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 1. 启动器 Launcher（quma.exe · 3.55 MiB，Rust 零依赖静态单文件）          │
│    DXGI 核显与 UMA 预检 · ModelScope/HF 双镜像测速与 SHA-256 断点续传 ·   │
│    逻辑推理包匹配（bundles/）· Win32 Job Object 托管与防孤儿进程清理      │
├─────────────────────────────────────────────────────────────────────────┤
│ 2. 服务壳层 Service Shell（quma-server.exe · 3.43 MiB，Rust 零依赖）      │
│    Qwen4 官方 tiktoken.model 分词与反注入聊天模板 · 增量 UTF-8 防乱码 ·   │
│    <think>/<tool_call> 状态机 · 单并发 GPU 队列与断连即刻取消 ·           │
│    LoadLibraryExW 隔离加载纯引擎 DLL（不污染全局 PATH）                   │
├─────────────────────────────────────────────────────────────────────────┤
│ 3. 纯裸金属引擎 Pure Engine（engine\quma_engine.dll · 2.59 MiB）          │
│    严格 token-ID 进 / token-ID 出（quma_capi.h ABI v1.0），零分词/零 HTTP │
│    4 架构胖二进制（gfx1103/1150/1151/1152）· 启动图预热 · 4 档词表图缓存  │
└─────────────────────────────────────────────────────────────────────────┘
```

- **零 ROCm SDK 部署**：
  - **现代 AMD Adrenalin 驱动**：系统 `C:\Windows\System32` 已自带 WHQL 签名 HIP 7 运行时（`amdhip64_7.dll` + `amd_comgr_3.dll`），**0 MiB 额外运行时下载**，直接运行。
  - **旧版 Adrenalin 驱动 / 全新 Win11**：[GitHub Release v0.2.0](https://github.com/Zenon-Chen/Quma/releases/tag/v0.2.0) 随附精简 **Fallback HIP 运行时库压缩包（~48 MiB）**，`quma.exe` 会自动探测、校验解压并通过 `--runtime-dir` 隔离加载，无需安装数 GB 的 ROCm SDK，也不修改全局 `PATH`。
- **内容寻址与独立热更新**：代码（MITNC-1.0）与模型权重（Apache-2.0）在 `bundles/manifests/` 中按 SHA-256 分离管理；升级 2.59 MiB 的 `quma_engine.dll` 无需重新下载 21.7 GiB 模型权重。

## 快速部署

把下面这段提示词复制给你的 Agent，即可一次性完成本地部署：硬件检查、下载、启动 OpenAI 兼容服务和首次验证都由它代劳，你只需要在最后确认结果。

```text
请帮我在本机部署 Quma v0.2.0 —— 一个面向桌面端 UMA 架构平台、在 AMD 核显（RDNA 3 / RDNA 3.5 APU）上运行的开箱即用 AI 服务引擎，并完成一次成功的推理验证。

仓库与发布页：https://github.com/Zenon-Chen/Quma （预编译包见 Releases v0.2.0）
权重下载地址（任选其一，内容相同）：
  - ModelScope：https://www.modelscope.cn/models/ZenonChen/Quma
  - Hugging Face：https://huggingface.co/TurmpC/Quma
安装目录：由你自己选择（见第二步）

一、先检查环境，不满足就停下来告诉我
1. 系统：Windows 11 x64（Windows 10 未经完整测试；若为 Windows 10 请先告诉我由我决定）。
2. 显卡：AMD APU，核显为 RDNA 3 或 RDNA 3.5（gfx1103 / gfx1150 / gfx1151 / gfx1152）。
3. UMA 显存：BIOS 中分配给核显的显存不少于 8 GiB（DXGI 实测约 7.91 GiB），物理内存 16 GB 及以上。
4. 磁盘：目标 NVMe/SSD 安装盘剩余空间不少于 30 GB。
5. 运行方式：优先直接从 GitHub Releases v0.2.0 下载预编译的 quma.exe、quma-server.exe、quma_engine.dll（无需安装 ROCm SDK；若系统缺少 HIP 7 运行时，一并下载同版本 Release 中的 Fallback HIP Runtime ZIP）。若选择从源码编译，再检查 ROCm SDK、Windows SDK 与 Rust。

二、下载与校验
1. 选剩余空间 >= 30 GB 的 NVMe/SSD 盘作为 <安装目录>。
2. 运行 quma.exe probe --json 与 quma.exe doctor 确认硬件与运行时状态为 READY。
3. 使用 quma.exe install --catalog bundles\catalog.json --dir <安装目录>（或从 ModelScope/HF 下载主模型 .quma 10.56 GiB、PLE 表 10.73 GiB、DFlash2 Q8_0 411 MiB 及 Qwen4 tiktoken.model 4.83 MiB）。

三、启动服务与验证
1. 启动 OpenAI 兼容服务：quma.exe serve --dir <安装目录> --port 8080
2. 请求 GET http://127.0.0.1:8080/health 确认 status == "ok" 且 has_draft == true。
3. 发送一条中文和一条英文代码请求到 POST http://127.0.0.1:8080/v1/chat/completions（stream: true），确认 SSE 流式输出无乱码，并汇报实测生成速度（tok/s）与剩余显存。

注意：8 GiB UMA 下同一时间不要运行其他占显存的程序。
```

## 性能基准

测试平台：Ryzen 7 PRO 7840U / Radeon 780M 12 CU / 16 GB LPDDR5X / 8G UMA / 28W。以下全部是相同 Qwen4 提示词上的端到端贪心生成实测，从不并发运行。

| 任务 | `llama.cpp` GPU B=1 (`IQ2_XXS`) | `llama.cpp` GPU + `Q8_0` DF2 (`phoenix_turbo`) | `Quma` 纯 B=1 | **`Quma` + `Q4_0` 树 (`N=8`)** | **`Quma` + `Q8_0` 树 (`N=8`)** | **`Quma` + 原生 `BF16` 树 (`N=8`)** | 相对 `llama.cpp` GPU + DF2 的加速 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Python `LRUCache` (340t)** | 32.40 tok/s | 46.19 tok/s (`acc=3.74`) | 33.54 tok/s | 68.88–71.23 tok/s (`acc=4.50`) | **72.81–74.00 tok/s** (`acc=4.76`) | 71.90 tok/s (`acc=4.76`) | **`+58% ~ +60%`** |
| **MergeSort + BinarySearch (300t)** | 31.89 tok/s | 46.76 tok/s (`acc=4.11`) | 33.63 tok/s | **93.62 tok/s** (`acc=6.00`) | 86.51–88.19 tok/s (`acc=5.88`) | 86.30 tok/s (`acc=5.88`) | **`+85% ~ +100%` (`2.0×`)** |
| **中文 RDNA3 技术问答 (180t)** | 31.84 tok/s | 18.83 tok/s (`acc=1.65`) | 33.85 tok/s | **40.61 tok/s** (`acc=2.19`) | 40.20–40.23 tok/s (`acc=2.30`) | 40.01 tok/s (`acc=2.30`) | **`+113% ~ +116%` (`2.16×`)** |

### v0.2.0 全链路 OpenAI HTTP/SSE 实测（零 ROCm SDK，System32 WHQL HIP 7）

通过 `quma.exe serve` → `quma-server.exe` → `quma_engine.dll` → HTTP SSE（官方 Qwen4 聊天模板 + `PREWARM_GRAPHS` + 4 档词表图缓存）在同一 780M 8G UMA 平台实测，纯 DLL + Rust 服务壳层热路径额外耗时 **`~0.0 ms/round`**（零回归，全链路 0 `\uFFFD` 乱码）：

- **`CODE_QS`（MergeSort + BinarySearch, 300t）**：`Q4_0` 草稿最高 **`102.54 tok/s`** 解码 / **`94.30 tok/s`** 端到端（首轮预热后即达 `94.23 tok/s`，`VRAM Free = 0.25 GiB`）；`Q8_0` 草稿 **`89.99–94.17 tok/s`** 解码（`acc = 6.36`）。
- **`EN_LRU`（Python `LRUCache`, 340–550t）**：`Q8_0` `68.07 tok/s`（`acc = 4.73`，生成代码通过 `exec()` 单元测试）；`Q4_0` `72.93 tok/s`。
- **`ZH_RDNA3`（中文 RDNA3 问答, 180t）**：`Q8_0` **`39.38 tok/s`**（`55.74 ms/round`，EN↔ZH 切换零图重捕抖动，首尾轮 100% 确定性一致）。
- **投机等价性（`--verify-spec`）**：`quma-cli.exe` 与 `quma_engine.dll` 均为 **100% 逐位一致（`first_diff = -1`）**。
- **40 层 `hipGraph` 验证单步耗时**：`N=1: 29.20 ms`、`N=5: 42.96 ms`、`N=6: 45.51 ms`、`N=8: 52.20 ms`。

## 环境要求

### 直接使用预编译发布包（推荐，无需 ROCm SDK）

- Windows 11 x64
- 图形核心为 RDNA 3 或 RDNA 3.5 的 AMD APU（`gfx1103` / `gfx1150` / `gfx1151` / `gfx1152`）
- BIOS UMA 帧缓冲不少于 8 GiB（物理内存 16 GB 及以上；推荐 NVMe SSD 存放 PLE 表）
- **AMD Adrenalin 显卡驱动**：现代 Adrenalin 驱动已内置 WHQL HIP 7 运行时（0 MiB 额外下载）；旧版驱动可直接使用 GitHub Release `v0.2.0` 附带的 Fallback HIP Runtime ZIP（~48 MiB）

### 从源码构建（开发者）

- 以上硬件与系统要求
- 带 HIP 与 `clang++` 的 Windows 版 ROCm（实测 ROCm 10.2.0 / AMD clang 24.0.0）
- Windows 10/11 SDK + MSVC Build Tools
- Rust stable 工具链（`cargo` / `rustc`，仅编译 `shell/` 时需要）

## 权重

权重仓库（任选其一，内容相同）：

- ModelScope：https://www.modelscope.cn/models/ZenonChen/Quma
- Hugging Face：https://huggingface.co/TurmpC/Quma

| 目录 | 文件 | 大小 | 说明 |
| :--- | :--- | ---: | :--- |
| `Qwen4-35B-A3B-gfx11/` | `qwen4-35b-a3b-gfx11.quma` | 10.56 GiB | 主模型，`.quma` 格式 |
| `Qwen4-35B-A3B-DFlash2/` | `dflash-Qwen4-35B-A3B-Q8_0.gguf` | 411 MiB | 投机解码草稿模型，`Q8_0` GGUF |
| `Qwen4-35B-A3B-DFlash2/` | `model.safetensors` | 754 MiB | 同一个草稿模型的原生 BF16 |
| `Qwen4-35B-A3B-engram-IQ4_NL/` | `Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` | 10.73 GiB | PLE（n-gram embedding）表 |
| *(分词器)* | `tiktoken.model` + `tokenizer_config.json` | 4.83 MiB | Qwen4 官方 BPE 词表（`quma.exe install` 自动下载） |

模型权重以 Apache 2.0 许可发布。PLE 表原样转载自 [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/engram)，DFlash2 草稿模型转载自 [incoai/Qwen4-35B-A3B-DFlash2](https://www.modelscope.cn/models/incoai/Qwen4-35B-A3B-DFlash2)，分词器来自 [Qwen/Qwen4-35B-A3B](https://www.modelscope.cn/models/Qwen/Qwen4-35B-A3B)。

## 快速开始

### 方式一：预编译发布包（零 ROCm SDK，开箱即用）

从 [GitHub Releases v0.2.0](https://github.com/Zenon-Chen/Quma/releases/tag/v0.2.0) 下载 `quma.exe`、`quma-server.exe`、`quma_engine.dll` 与 `bundles/` 目录（若运行 `quma.exe probe` 提示系统缺少 HIP 7 运行时，会自动下载同页的 Fallback HIP Runtime ZIP）：

```cmd
REM 1. 检测核显、BIOS UMA 大小与 System32 HIP 7 运行时状态
quma.exe probe

REM 2. 自动选择最快镜像（ModelScope / Hugging Face）并校验下载推理包
quma.exe install --catalog bundles\catalog.json --dir D:\QumaData

REM 3. 一键启动 OpenAI 兼容 HTTP/SSE 服务（默认 http://127.0.0.1:8080/v1）
quma.exe serve --dir D:\QumaData --port 8080
```

服务就绪后，可直接接入 Cherry Studio、Open WebUI、Cursor 或用 `curl` 调用：

```cmd
curl http://127.0.0.1:8080/v1/chat/completions ^
  -H "Content-Type: application/json" ^
  -d "{\"model\":\"qwen4-35b-a3b\",\"stream\":true,\"enable_thinking\":false,\"messages\":[{\"role\":\"user\",\"content\":\"请简短介绍 AMD RDNA 3 架构。\"}]}"
```

> 已有本地权重目录（例如 `weights\`）时，可直接跳过下载启动：
> `quma.exe serve --catalog bundles\catalog.json --manifest bundles\manifests\qwen4-35b-a3b-gfx11.json --engine engine\quma_engine.dll --weights-root D:\weights --tokenizer D:\models\qwen4\bf16\tiktoken.model --port 8080`

### 方式二：从源码构建

```cmd
REM 1. 编译纯引擎：同时生成 4 架构 engine\quma-cli.exe 与 engine\quma_engine.dll
set ROCM_PATH=C:\path\to\rocm
build.bat

REM 2. 编译 Rust 启动器与服务壳层（+crt-static 零外部依赖）
cd shell
cargo build --release
REM 产物：shell\target\release\quma.exe 与 shell\target\release\quma-server.exe
```

`build.bat` 按以下顺序确定 ROCm 位置：环境变量 `ROCM_PATH`、环境变量 `ROCM_ROOT`、脚本内的默认值，并自动探测 Windows SDK 版本。

### 直接运行纯引擎 CLI（调试 / 基准测试）

```cmd
REM 纯 batch 1 解码
engine\quma-cli.exe -m weights\Qwen4-35B-A3B-gfx11\qwen4-35b-a3b-gfx11.quma --ple weights\Qwen4-35B-A3B-engram-IQ4_NL\Qwen4-35B-A3B-engram-IQ4_NL.gguf_file -n 256

REM 使用 DFlash2 草稿模型做自适应树投机解码（Q4_0 GGUF、Q8_0 GGUF 或 BF16 .safetensors）
engine\quma-cli.exe -m weights\Qwen4-35B-A3B-gfx11\qwen4-35b-a3b-gfx11.quma --ple weights\Qwen4-35B-A3B-engram-IQ4_NL\Qwen4-35B-A3B-engram-IQ4_NL.gguf_file --draft weights\Qwen4-35B-A3B-DFlash2\dflash-Qwen4-35B-A3B-Q8_0.gguf -n 300

REM 检查投机解码输出与 batch 1 逐位一致
engine\quma-cli.exe -m weights\Qwen4-35B-A3B-gfx11\qwen4-35b-a3b-gfx11.quma --ple weights\Qwen4-35B-A3B-engram-IQ4_NL\Qwen4-35B-A3B-engram-IQ4_NL.gguf_file --draft weights\Qwen4-35B-A3B-DFlash2\dflash-Qwen4-35B-A3B-Q8_0.gguf --verify-spec -n 200
```

## CLI 参数

### 启动器（`quma.exe`）与服务壳层（`quma-server.exe`）

| 命令 / 参数 | 说明 |
| :--- | :--- |
| `quma.exe probe [--json] [--dir <path>]` | 检测 GPU PCI ID、64 位 DXGI UMA 显存、物理内存、SSD 寻道属性与 System32 HIP 7 运行时 |
| `quma.exe doctor --catalog <path> [--weights-root <dir>]` | 按硬件目录校验所需权重、引擎 DLL 与运行时的完整性 |
| `quma.exe install --catalog <path> [--dir <path>] [--mirror auto\|modelscope\|hf] [--dry-run]` | 自动双镜像测速、分块断点续传并按 SHA-256 校验安装到内容寻址目录 |
| `quma.exe serve [--dir <path>] [--host 127.0.0.1] [--port 8080] [--device-id -1] [--no-draft] [--no-prewarm]` | 端口冲突预检、自动关联运行时目录并在 Win32 Job Object 中托管启动 `quma-server.exe` |
| `quma-server.exe` API 端点 | `POST /v1/chat/completions`（SSE / JSON）、`GET /v1/models`、`GET /v1/models/:id`、`GET /health`、`POST /v1/quma/reset` |

### 纯引擎 CLI（`engine\quma-cli.exe`）

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `-m <path>` | 必填 | 目标模型权重（`.quma`） |
| `--ple <path>` | 必填 | 含 PLE（n-gram embedding）表的 GGUF 文件 |
| `--draft <path>` | 无 | DFlash2 草稿权重：`Q4_0` GGUF、`Q8_0` GGUF 或 BF16 `.safetensors`。不传则按 batch 1 逐 token 解码 |
| `-n <count>` | `64` | 生成的 token 数 |
| `--ctx <length>` | `2048` | 上下文长度 |
| `--draft-n <n>` | `8` | 每轮投机验证的树节点数（取值范围 2–8） |
| `--draft-vocab <size>` | `0`（自动） | 草稿词表大小；`0` 表示按提示词和已生成 token 自适应 |
| `--tree-temp <t>` | `2.0` | 构建候选树时使用的温度 |
| `--spec-mode <mode>` | `tree` | `tree`（树）或 `chain`（链）起草 |
| `--adapt` / `--no-adapt` | 自适应开启 | 开关自适应验证预算与起草深度调度 |
| `--verify-spec` | 关 | 检查投机解码输出与 batch 1 逐位一致 |
| `--no-graph` | 关 | 禁用 `hipGraph` 捕获与回放 |
| `--profile` | 关 | 打印 batch 1、5、6、8 的分模块耗时 |
| `--bench-steps` | 关 | 测 batch 1、5、6、8 的 40 层单步耗时 |
| `--debug-det` | 关 | 运行确定性检查后退出 |
| `--debug-draft` | 关 | 打印前几轮的草稿诊断信息 |
| `--moe-gu-scale <s>` | `1.063` | MoE `gate_up` 输出的运行时缩放 |
| `--moe-dn-scale <s>` | `1.042` | MoE `down` 输出的运行时缩放 |
| `--dump-logits <path>` | 无 | 把提示词后的 logits 写入文件（float32 原始数据）并打印前 5 |
| `--tokens <ids>` | 内置提示词 | 以逗号分隔的 token ID 提示词 |

## 已知限制

- APU 必须提供至少 8 GiB 的 BIOS UMA 帧缓冲（DXGI 实测约 7.91 GiB），物理内存建议 16 GB 及以上。
- 8 GiB UMA 下默认单并发队列执行，同一时间请勿运行其他重显存占用程序。
- DFlash2 树投机解码仅在贪心解码（`temperature = 0`）时启用；传入 `temperature > 0` 会自动回退到纯 Batch=1 采样。

## 文档导航

| 文档（中文） | English Docs | 内容说明 |
|---|---|---|
| [为什么做](#为什么做) | [Why This Project](README.en.md#why-this-project) | 项目的出发点与目标 |
| [核心特性](#核心特性) | [Key Features](README.en.md#key-features) | iGPU 专用调优、专用推理内核、三层开箱即用架构 |
| [三层开箱即用架构](#三层开箱即用架构) | [3-Layer Out-of-the-Box Architecture](README.en.md#3-layer-out-of-the-box-architecture) | 启动器、服务壳层与纯引擎边界设计 |
| [快速部署](#快速部署) | [Quick Deploy](README.en.md#quick-deploy) | 把一段提示词交给 Agent，一次性完成本地部署 |
| [性能基准](#性能基准) | [Benchmarks](README.en.md#benchmarks) | 对比基准与 v0.2.0 全链路 HTTP/SSE 实测 |
| [环境要求](#环境要求) | [Prerequisites](README.en.md#prerequisites) | 预编译零 ROCm SDK 运行要求与源码编译工具链 |
| [权重](#权重) | [Weights](README.en.md#weights) | 权重仓库链接、文件清单与许可 |
| [快速开始](#快速开始) | [Quick Start](README.en.md#quick-start) | 预编译开箱启动、源码构建与 CLI 运行示例 |
| [CLI 参数](#cli-参数) | [CLI Reference](README.en.md#cli-reference) | 启动器、服务壳层与引擎 CLI 全部参数 |
| [已知限制](#已知限制) | [Known Limitations](README.en.md#known-limitations) | 已知限制 |
| [目录结构](#目录结构) | [Directory Layout](README.en.md#directory-layout) | 仓库目录与模块说明 |
| [许可协议](#许可协议) | [License](README.en.md#license) | 代码 MITNC-1.0，权重 Apache 2.0 |
| [更新日志](CHANGELOG.md) | [Changelog](CHANGELOG.md) | 版本发布记录与变更明细 |

## 目录结构

```
Quma/
├── README.md                             中文说明（你正在看的这份）
├── README.en.md                          English README
├── CHANGELOG.md                          更新日志
├── LICENSE                               MITNC-1.0 许可证
├── .gitignore                            不提交的文件清单
├── build.bat                             一键构建 engine\quma-cli.exe 与 engine\quma_engine.dll
├── engine/                               纯裸金属 C++/HIP 推理引擎（零分词/零 HTTP）
│   ├── quma_capi.h                       纯 token-ID C ABI v1.0 头文件（extern "C"）
│   ├── quma_engine_dll.cu                动态库导出、生命周期、图预热与安全边界实现
│   ├── quma_dflash2_lib.cuh              库模式 DFlash2（4 档词表图缓存、无 exit 异常安全）
│   ├── quma_format.h                     .quma 权重格式定义
│   ├── quma_kernels.cuh                  目标模型与投机验证的 HIP kernel
│   ├── quma_dflash2.cuh                  CLI 版 DFlash2 草稿模型与自适应树调度
│   └── quma_engine.cu                    CLI 入口、PLE 读取器与 hipGraph 编排
├── shell/                                Rust 零依赖启动器与服务壳层（+crt-static）
│   ├── Cargo.toml                        Cargo 工作区定义
│   ├── .cargo/config.toml                Windows MSVC 静态 CRT 配置
│   └── crates/
│       ├── quma-core/                    共享 Schema、SHA-256、内容寻址 BlobStore 与 C ABI 常量
│       ├── quma-server/                  OpenAI HTTP/SSE 服务壳层（tiktoken、UTF-8 流、DLL 加载器）
│       └── quma-launcher/                启动器（DXGI 预检、双镜像断点下载、Win32 Job Object）
└── bundles/                              逻辑推理包目录、清单与硬件锁定预设
    ├── catalog.json                      硬件 PCI/UMA 匹配规则与中英双语 BIOS 诊断指南
    ├── manifests/qwen4-35b-a3b-gfx11.json内容寻址推理包清单（引擎/运行时/权重/共享资产分离）
    └── presets/qwen4-35b-a3b-gfx11.json  RDNA 3 / 3.5 8G UMA 锁定最优参数预设
```

## 许可协议

本项目代码以 MITNC-1.0 许可发布，见 [LICENSE](LICENSE)。模型权重以 Apache 2.0 许可发布。Fallback HIP 运行时压缩包包含来自 AMD TheRock（MIT / Apache-2.0 WITH LLVM-exception）与 Microsoft VC++ Redistributable 的第三方组件，详见包内 `THIRD_PARTY_NOTICES.txt`。

## 致谢

感谢 [llama.cpp](https://github.com/ggml-org/llama.cpp) 与 [Unsloth](https://unsloth.ai) 两个项目。如果没有他们极其优秀的工作，就没有这个项目。

特别特别感谢 BeatSeat 老师，为本项目提供了巨大的帮助。

感谢 frankandleaf 与 emikeliu 提供灵感与不懈支持。
