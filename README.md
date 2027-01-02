<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/quma-lockup-dark.png">
    <img src="docs/media/quma-lockup-light.png" alt="Quma" width="340">
  </picture>
</p>

<h3 align="center">面向桌面端 UMA 架构平台的高性能开箱即用 AI 服务引擎</h3>

<p align="center">
  <a href="#硬件支持">硬件支持</a> · <a href="#版本">版本</a> ·
  <a href="#兼容客户端">兼容客户端</a> · <a href="#快速部署"><b>快速部署</b></a> ·
  <a href="#快速开始">快速开始</a> · <a href="#性能基准">性能基准</a> ·
  <a href="#cli-参数">CLI 参数</a> · <a href="#开发交流与反馈">开发交流与反馈</a> ·
  <a href="#致谢">致谢</a>
</p>

<p align="center">
  <a href="https://github.com/Zenon-Chen/Quma/releases/latest"><img src="https://img.shields.io/github/v/release/Zenon-Chen/Quma?label=release&color=orange" alt="Release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MITNC--1.0-red.svg" alt="License"></a>
  <a href="#硬件支持"><img src="https://img.shields.io/badge/Platform-Windows%2011%20%7C%20Linux-0078D4.svg" alt="Platform"></a>
  <a href="#兼容客户端"><img src="https://img.shields.io/badge/OpenAI%20API-Compatible-10A37F.svg" alt="OpenAI API Compatible"></a>
  <a href="https://github.com/Zenon-Chen/Quma/stargazers"><img src="https://img.shields.io/github/stars/Zenon-Chen/Quma?style=flat&color=1f6feb" alt="GitHub Stars"></a>
</p>

<p align="center"><sub><b>简体中文</b> · <a href="README.en.md">English</a> · <a href="CHANGELOG.md">更新日志</a></sub></p>

**目前通用的推理引擎大多为 CPU 或独显进行优化，在桌面核显平台上存在效率低下、放不进显存或是部署困难等问题。本项目旨在为笔记本或小主机、核显主机等平台开发一个高效、可用、易用的本地推理平台，充分解放出这些具有较高价值的边缘算力，复杂的测试调优过程由我们来解决，用户只需要享受开箱即用的 AI 服务。**

## 核心特性

- **在 iGPU 上专门调优**：将最优的内存排布与量化策略固化为自定义的 `.quma` 权重格式，用户无需费时费力进行复杂的测试和调优，即可在对应硬件上获得开箱即用的高性能。
- **一个架构、一个策略**：专门编写高效的推理内核，将硬件效率发挥到极致，避免带宽的浪费；全四架构均已支持精确无损确定性树投机采样（`temperature > 0`）与请求级重复/存在/频率惩罚。
- **三层解耦的开箱即用架构**：零外部依赖的启动器（`quma.exe`）、完整 OpenAI 兼容服务壳层（`quma-server`）与纯裸金属推理引擎（`quma_engine.dll` / `libquma_engine.so`）彻底解耦，Windows 端零外部 GPU 计算 SDK 依赖（无需安装 ROCm / oneAPI 等庞大工具链），开箱即用。

## 硬件支持

| 架构平台 | 代表处理器 / 核显 | 状态 |
| :--- | :--- | :---: |
| **AMD RDNA 3 / 3.5（`GFX11xx`）** | Ryzen 7040 / 8040 / 200 / AI 300 / AI Max（Phoenix Point、Hawk Point、Strix Point、Strix Halo、Krackan Point；Windows 11 开箱即用 & Linux 原生 HIP） | ✅ 已支持 |
| **Intel Xe2-LPG（Arc 140V / 130V）** | Core Ultra 200V（Lunar Lake，如 Ultra 7 258V，Windows 原生 Level Zero CLI） | ✅ 已支持 |
| **Intel Xe-LP（Gen12.2）** | 12 / 13 / 14 代酷睿 UHD 770 / Iris Xe 平台（如 i7-12700 等，Windows 原生 Level Zero CLI） | ✅ 已支持 |
| **AMD GCN 5.1（Vega，`GFX90C`）** | 锐龙 4000 / 5000 H45 / U 平台（如 R7-5800H / 5700U 等，Linux `/dev/kfd` & Windows 动态 `amdhip64.dll` CLI） | ✅ 已支持 |

> 分不清自己电脑是什么核显架构？直接下载运行 `quma.exe probe`，3 秒帮你体检硬件与驱动环境，并自动匹配对应平台的最优版本。我们将持续适配更多核显架构、模型与尺寸的封装权重，欢迎提交 Issue 与 PR。

<a id="权重"></a>

## 版本

<details>
<summary><b>GFX11xx</b>（RDNA 3 / 3.5 架构核显平台，包括 Phoenix Point、Hawk Point、Strix Point、Strix Halo）</summary>

<blockquote>

<details>
<summary><b>Qwen4-35B-A3B</b></summary>

| 目录 | 文件 | 大小 | 说明 |
| :--- | :--- | ---: | :--- |
| `Qwen4-35B-A3B-gfx11/` | `qwen4-35b-a3b-gfx11.quma` | 10.56 GiB | 主模型，`.quma` v2（`VQ4D-S10 + LM4_i8`，+0 B 体积升级，引擎亦向后兼容 v1 Base-5） |
| `Qwen4-35B-A3B-DFlash2/` | `dflash-Qwen4-35B-A3B-Q8_0.gguf` | 411 MiB | 投机解码草稿模型，`Q8_0` GGUF |
| `Qwen4-35B-A3B-DFlash2/` | `model.safetensors` | 754 MiB | 同一个草稿模型的原生 BF16 |
| `Qwen4-35B-A3B-engram-IQ4_NL/` | `Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` | 10.73 GiB | PLE（n-gram embedding）表 |
| *(分词器)* | `tiktoken.model` + `tokenizer_config.json` | 4.83 MiB | Qwen4 官方 BPE 词表（`quma.exe install` 自动下载） |

PLE 表原样转载自 [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/engram)，DFlash2 草稿模型转载自 [incoai/Qwen4-35B-A3B-DFlash2](https://www.modelscope.cn/models/incoai/Qwen4-35B-A3B-DFlash2)，分词器来自 [Qwen/Qwen4-35B-A3B](https://www.modelscope.cn/models/Qwen/Qwen4-35B-A3B)。

</details>

</blockquote>

</details>

<details>
<summary><b>GFX90C</b>（GCN 5.1 / Vega 架构核显平台，如 R7-5800H / 5700U，Linux <code>/dev/kfd</code> &amp; Windows 动态 <code>amdhip64.dll</code>）</summary>

<blockquote>

<details>
<summary><b>Qwen4-35B-A3B</b></summary>

| 目录 | 文件 | 大小 | 说明 |
| :--- | :--- | ---: | :--- |
| `Qwen4-35B-A3B-gfx90c/` | `qwen4-35b-a3b-gfx90c-medium.quma` | 10.38 GiB | 主模型统一 Medium 版（138 核 `VQ4D-S8/S10 + W4im + LM4_i8`，运行峰值 `<= 10.0 GiB`） |
| `Qwen4-35B-A3B-gfx90c/` | `qwen4-35b-a3b-gfx90c-dflash2-w4g32.qdf` | 402 MiB | DFlash2 草稿模型，`W4G32`（`171 MiB` VRAM，推荐） |
| `Qwen4-35B-A3B-gfx90c/` | `qwen4-35b-a3b-gfx90c-dflash2-w8g32.qdf` | 524 MiB | DFlash2 草稿模型，`W8G32`（`294 MiB` VRAM） |
| `Qwen4-35B-A3B-engram-IQ4_NL/` | `Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` | 10.73 GiB | PLE（n-gram embedding）表（复用同仓文件，亦支持 `Q5_1`） |

</details>

</blockquote>

</details>

<details>
<summary><b>Intel Xe2-LPG</b>（Lunar Lake 核显平台，如 Core Ultra 7 258V / Arc 140V · 130V，Windows 原生 Level Zero CLI）</summary>

<blockquote>

<details>
<summary><b>Qwen4-35B-A3B</b></summary>

| 目录 | 文件 | 大小 | 说明 |
| :--- | :--- | ---: | :--- |
| `Qwen4-35B-A3B-xe2/` | `qwen4-35b-a3b-xe2-p2-deep14.quma` | 11.00 GiB | 主模型 `P2-Deep14-Strict11`（`.qz4` v2：`W4imA8 + LM4_i8 + VQ4D-S8/S10`，含驱动严格 `<= 11.00 GiB`；当前托管于 Hugging Face） |
| `Qwen4-35B-A3B-DFlash2/` | `dflash-Qwen4-35B-A3B-Q8_0.gguf` | 411 MiB | DFlash2 草稿模型，`Q8_0` GGUF（复用同仓文件） |
| `Qwen4-35B-A3B-engram-IQ4_NL/` | `Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` | 10.73 GiB | PLE（n-gram embedding）表（复用同仓文件，NVMe QD=16 异步预取） |
| *(分词器)* | `tiktoken.model` | 4.83 MiB | Qwen4 官方 BPE 词表 |

详见 `bundles/manifests/qwen4-35b-a3b-xe2.json` 与 [`engine/xe2/README.md`](engine/xe2/README.md)。

</details>

</blockquote>

</details>

<details>
<summary><b>Intel Xe-LP</b>（Gen12.2 核显平台，如 i7-12700 / UHD Graphics 770，Windows 原生 Level Zero CLI）</summary>

<blockquote>

<details>
<summary><b>Qwen4-35B-A3B</b></summary>

| 目录 | 文件 | 大小 | 说明 |
| :--- | :--- | ---: | :--- |
| `Qwen4-35B-A3B-xelp/` | `qwen4-35b-a3b-uhd770-w4s.quma` | 17.44 GiB | 主模型推荐冠军版（`.quma` v3：全 0-SLM `W4_SYM_G256` MoE + `W4_SYM_G32` Dense/`lm_head`，运行峰值 `17.19 GiB`；当前托管于 ModelScope） |
| `Qwen4-35B-A3B-xelp/` | `qwen4-35b-a3b-uhd770-int3.quma` | 13.69 GiB | 主模型紧凑版（`.quma` v3：全 0-SLM `INT3_2P1_G256` MoE + `W4_SYM_G32` Dense/`lm_head`，运行峰值 `13.44 GiB`；当前托管于 ModelScope） |
| `Qwen4-35B-A3B-DFlash2/` | `dflash-Qwen4-35B-A3B-Q8_0.gguf` | 411 MiB | DFlash2 草稿模型，`Q8_0` GGUF（复用同仓文件，亦支持原生 BF16 `model.safetensors`） |
| `Qwen4-35B-A3B-engram-IQ4_NL/` | `Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` | 10.73 GiB | PLE（n-gram embedding）表（复用同仓文件，零 `MapViewOfFile` `QD=16 OVERLAPPED` 异步读取） |
| *(分词器)* | `tiktoken.model` | 4.83 MiB | Qwen4 官方 BPE 词表（内置解析器直接加载） |

详见 `bundles/manifests/qwen4-35b-a3b-xelp.json`、`bundles/manifests/qwen4-35b-a3b-xelp-int3.json` 与 [`engine/xelp/README.md`](engine/xelp/README.md)。

</details>

</blockquote>

</details>

<!-- 后续新增其他架构平台时，直接在此并列追加折叠块 -->

权重仓库（`GFX11xx`、`GFX90C`、`DFlash2` 与 `PLE` 双平台内容完全一致；`Intel Xe2-LPG` 当前托管于 Hugging Face，`Intel Xe-LP` 当前托管于 ModelScope）：

- ModelScope：https://www.modelscope.cn/models/ZenonChen/Quma
- Hugging Face：https://huggingface.co/TurmpC/Quma

模型权重以 Apache 2.0 许可发布。

## 兼容客户端

**Cherry Studio · Open WebUI · SillyTavern · Cursor · Cline · OpenCode · Python OpenAI SDK**，以及任何支持标准 OpenAI API（`/v1/chat/completions`、`/v1/models`）的应用与工具。

启动服务后默认监听 `http://127.0.0.1:8080/v1`，在客户端中直接填入该地址即可接入使用。

## 快速部署

把下面这段提示词复制给你的 Agent，即可一次性完成本地部署：硬件体检、自动匹配平台包、下载校验、启动 OpenAI 兼容服务和首次验证都由它代劳，你只需要在最后确认结果。

<details open>
<summary><b>Agent 一键部署提示词</b></summary>

```text
请帮我在本机部署 Quma（最新版本）—— 一个面向桌面端 UMA 架构平台的开箱即用 AI 服务引擎，并完成一次成功的端到端推理验证。

仓库与发布页：https://github.com/Zenon-Chen/Quma （预编译包见 Releases 最新版：https://github.com/Zenon-Chen/Quma/releases/latest）
权重仓库：
  - ModelScope：https://www.modelscope.cn/models/ZenonChen/Quma
  - Hugging Face：https://huggingface.co/TurmpC/Quma
安装目录：由你自己选择（见第二步）

一、先检查基础环境，不满足就停下来告诉我
1. 系统：Windows 11 x64（Windows 10 未经完整测试；若为 Windows 10 请先告诉我由我决定）。
2. 内存与磁盘：物理内存 16 GB 及以上；目标 NVMe/SSD 安装盘剩余空间不少于 30 GB。
3. 运行方式：优先直接从 GitHub Releases 最新版下载预编译发布包（quma.exe、quma-server.exe、引擎 DLL 与 bundles/ 目录，无需安装 GPU 计算 SDK）。仅当明确需要从源码编译时再检查对应编译工具链。

二、硬件体检、下载与校验
1. 选剩余空间 >= 30 GB 的 NVMe/SSD 盘作为 <安装目录>。
2. 运行 quma.exe probe --json 自动探测本机核显架构、内存/可用显存与运行时环境；如果探测结果提示可用显存（>= 11 GiB 专用 + 共享）或驱动/硬件不满足要求，先停下来把诊断信息完整告诉我。
3. 使用 quma.exe install --catalog bundles\catalog.json --dir <安装目录> 自动测速并按本机硬件下载校验匹配的推理包与运行时（如有需要）。
4. 运行 quma.exe doctor 确认硬件、权重与运行时状态为 READY。

三、启动服务与验证
1. 启动 OpenAI 兼容服务：quma.exe serve --dir <安装目录> --port 8080
2. 请求 GET http://127.0.0.1:8080/health 确认 status == "ok"，并通过 GET http://127.0.0.1:8080/v1/models 获取当前已加载的模型 ID。
3. 发送一条中文和一条英文代码请求到 POST http://127.0.0.1:8080/v1/chat/completions（stream: true），确认 SSE 流式输出无乱码，并汇报实测生成速度（tok/s）与剩余显存/内存状态。

注意：在共享显存（UMA）平台上，推理时请勿同时运行其他重显存占用的程序。
```

</details>

## 快速开始

### 方式一：预编译发布包（开箱即用，零 GPU SDK 依赖）

从 [GitHub Releases 最新版](https://github.com/Zenon-Chen/Quma/releases/latest) 下载 `quma.exe`、`quma-server.exe`、引擎 DLL 与 `bundles/` 目录（若运行 `quma.exe probe` 提示系统缺少对应平台运行时，会自动下载同页随附的精简 Fallback 运行时包并隔离加载）：

<details open>
<summary><b>安装与启动命令</b></summary>

```cmd
REM 1. 体检本机核显架构、内存/UMA 大小与运行时环境
quma.exe probe

REM 2. 自动匹配硬件架构、选择最快镜像（ModelScope / Hugging Face）并校验下载推理包
quma.exe install --catalog bundles\catalog.json --dir D:\QumaData

REM 3. 一键启动 OpenAI 兼容 HTTP/SSE 服务（默认 http://127.0.0.1:8080/v1）
quma.exe serve --dir D:\QumaData --port 8080
```

服务就绪后，可直接接入 Cherry Studio、Open WebUI、SillyTavern、Cursor 或用 `curl` 调用（`model` 字段可通过 `GET /v1/models` 查看）：

```cmd
curl http://127.0.0.1:8080/v1/chat/completions ^
  -H "Content-Type: application/json" ^
  -d "{\"model\":\"qwen4-35b-a3b\",\"stream\":true,\"enable_thinking\":false,\"messages\":[{\"role\":\"user\",\"content\":\"你好，请简要介绍一下你自己。\"}]}"
```

> 已有本地权重目录（例如 `weights\`）时，可直接跳过下载启动：
> `quma.exe serve --catalog bundles\catalog.json --manifest bundles\manifests\qwen4-35b-a3b-gfx11.json --engine engine\quma_engine.dll --weights-root D:\weights --tokenizer D:\models\qwen4\bf16\tiktoken.model --port 8080`

</details>

<a id="从源码构建"></a>
<a id="方式二从源码构建"></a>

<details>
<summary><b>方式二：从源码构建（Windows / Linux 全平台）</b></summary>

```cmd
REM 1. Windows AMD GFX11xx：同时生成 4 架构 engine\quma-cli.exe 与 engine\quma_engine.dll
set ROCM_PATH=C:\path\to\rocm
build.bat

REM 2. 编译 Rust 启动器与服务壳层（+crt-static 零外部依赖）
cd shell
cargo build --release
REM 产物：shell\target\release\quma.exe 与 shell\target\release\quma-server.exe
```

`build.bat` 按以下顺序确定 ROCm 位置：环境变量 `ROCM_PATH`、环境变量 `ROCM_ROOT`、脚本内的默认值，并自动探测 Windows SDK 版本。在 Radeon 890M（`gfx1150`）与高 CU RDNA 3 / 3.5 设备上，CLI 和 DLL 会自动选用对应优化调度计划。参见 [GFX11 精度检查和纯 B=1 基准测试](engine/tests/README.md)。

```bash
# Linux AMD GFX11xx 原生 HIP 引擎与 OpenAI 兼容服务（需要已安装 ROCm，可设 ROCM_PATH 或 HIPCXX）
./build.sh
# 产物：engine/build-linux/quma-cli 与 engine/build-linux/libquma_engine.so

cd shell
cargo build --release -p quma-server
# 启动 Linux OpenAI 兼容服务（若遇部分 ROCm/内核 MES 队列重置，可附加 --hip-conservative）
./target/release/quma-server \
  --engine ../engine/build-linux/libquma_engine.so \
  --model /path/to/qwen4-35b-a3b-gfx11.quma \
  --ple /path/to/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file \
  --draft /path/to/dflash-Qwen4-35B-A3B-Q8_0.gguf \
  --tokenizer /path/to/tiktoken.model \
  --port 8080
```

```bash
# Linux / Windows AMD GFX90C（GCN 5.1 / Vega 8）零 SDK 引擎（Linux 走 /dev/kfd，Windows 走动态 amdhip64.dll）
cmake -S engine/gfx90c -B engine/gfx90c/build -DCMAKE_BUILD_TYPE=Release
cmake --build engine/gfx90c/build -j
# 产物：engine/gfx90c/build/quma-cli（内嵌 138 个零溢出 gfx90c HSACO 内核）
```

```cmd
REM Windows Intel Xe2-LPG（Lunar Lake / Arc 140V · 130V）零 SDK Level Zero 引擎（仅需 MSVC 或 MinGW-w64，无需 oneAPI）
engine\xe2\build.bat
REM 产物：engine\xe2\build\quma_xe2.exe（静态仅链接 KERNEL32.dll，159/159 核零溢出）

REM Windows Intel Gen12.2 Xe-LP（UHD Graphics 770）零 SDK Level Zero 引擎（仅需 MSVC 或 MinGW-w64，无需 oneAPI）
engine\xelp\build.bat
REM 产物：engine\xelp\build\quma_xelp.exe（静态仅链接 KERNEL32.dll，93/93 核零溢出）
```

</details>

<details>
<summary><b>直接运行纯引擎 CLI（调试 / 基准测试）</b></summary>

```cmd
REM 纯 batch 1 解码
engine\quma-cli.exe -m weights\Qwen4-35B-A3B-gfx11\qwen4-35b-a3b-gfx11.quma --ple weights\Qwen4-35B-A3B-engram-IQ4_NL\Qwen4-35B-A3B-engram-IQ4_NL.gguf_file -n 256

REM 使用 DFlash2 草稿模型做自适应树投机解码（支持贪心与 --temp > 0 精确无损树投机采样）
engine\quma-cli.exe -m weights\Qwen4-35B-A3B-gfx11\qwen4-35b-a3b-gfx11.quma --ple weights\Qwen4-35B-A3B-engram-IQ4_NL\Qwen4-35B-A3B-engram-IQ4_NL.gguf_file --draft weights\Qwen4-35B-A3B-DFlash2\dflash-Qwen4-35B-A3B-Q8_0.gguf -n 300

REM 检查投机解码输出与 batch 1 逐位一致（支持叠加 --temp / --presence-penalty 等参数验证）
engine\quma-cli.exe -m weights\Qwen4-35B-A3B-gfx11\qwen4-35b-a3b-gfx11.quma --ple weights\Qwen4-35B-A3B-engram-IQ4_NL\Qwen4-35B-A3B-engram-IQ4_NL.gguf_file --draft weights\Qwen4-35B-A3B-DFlash2\dflash-Qwen4-35B-A3B-Q8_0.gguf --verify-spec -n 200
```

</details>

## 环境要求

### 通用要求（直接使用预编译发布包，推荐）

- Windows 11 x64（Linux 提供源码构建包，按上方 `./build.sh` 或 `cmake` 编译运行）
- 受支持的桌面/移动端 UMA 核显平台（见上方[硬件支持](#硬件支持)列表）
- 物理内存 16 GB 及以上；推荐 NVMe SSD，预留不少于 30 GB 可用空间
- **Windows 端零 GPU 计算 SDK 依赖**：无需手动安装 ROCm / oneAPI 等开发套件

### 平台专属说明

- **AMD `GFX11xx`（RDNA 3 / 3.5，`gfx1103` / `gfx1150` / `gfx1151` / `gfx1152`）**：核显可用总显存（BIOS 专用 UMA + Windows 共享显存）不少于 **11 GiB**（例如 24 GB / 32 GB 及以上内存机型即使保持 Auto / 512M / 4G UMA 亦可直接运行；16 GB 内存机型仍需在 BIOS 中设置 8 GiB UMA 以达到 ~11.74 GiB 可用显存）；现代 AMD Adrenalin 驱动已内置 WHQL HIP 7 运行时（0 MiB 额外下载），旧版驱动可直接使用 GitHub Release 附带的 Fallback HIP Runtime ZIP（~48 MiB）。Linux 端需已安装 ROCm HIP 运行时（实测 ROCm 7.2.3）及读写 `/dev/kfd` 权限。
- **AMD `GFX90C`（GCN 5.1 / Vega 8）**：Linux 端需 Linux 6.12+ 及 `/dev/kfd` 与 `/dev/dri/renderD*` 读写权限（零 ROCm/Vulkan 依赖），推荐 32 GiB 物理内存与 16 GiB BIOS UMA；Windows 端动态加载系统 `amdhip64.dll`（支持旧版 Adrenalin 自动 COv5→COv4 回退），全链路运行峰值 `<= 10.0 GiB`。
- **Intel `Xe2-LPG`（Lunar Lake / Arc 140V · 130V，Windows 原生 Level Zero CLI）**：Windows 11 x64 与官方 Intel 核显驱动（自动动态加载 `System32\ze_loader.dll`，仅在 ZEBin 缓存未命中时懒加载 `OpenCL.dll`，零 oneAPI SDK 依赖）；推荐 32 GB 内存（显存占用严格 `<= 11.00 GiB`）。
- **Intel `Xe-LP`（Gen12.2 / UHD Graphics 770，Windows 原生 Level Zero CLI）**：Windows 11 x64 与官方 Intel 核显驱动（自动动态加载 `System32\ze_loader.dll` 与隔离进程懒加载 `OpenCL.dll`，零 oneAPI SDK 依赖）；推荐 32 GB 及以上物理内存（`uhd-w4s` 峰值 `17.19 GiB`，`uhd-int3` 紧凑档峰值 `13.44 GiB`）。

<!-- 后续新增其他平台说明在此追加 -->

<details>
<summary><b>从源码构建（开发者）</b></summary>

- 以上硬件与系统要求
- Windows 10/11 SDK + MSVC Build Tools（Windows 构建）或 GCC 14+ / Clang + CMake 3.20+（Linux 构建）
- Rust stable 工具链（`cargo` / `rustc`，仅编译 `shell/` 时需要）
- **AMD `GFX11xx` 引擎后端**：Windows 版 ROCm（实测 ROCm 10.2.0 / AMD clang 24.0.0）或 Linux 版 ROCm（实测 ROCm 7.2.3）
- **AMD `GFX90C` 引擎后端**：GCC / Clang / MSVC（C++20）与 CMake 3.20+（已内嵌 138 核 HSACO；仅重编 `.hip` 内核时需要 ROCm Clang）
- **Intel `Xe2-LPG` / `Xe-LP` 引擎后端（Windows）**：仅需 MSVC Build Tools 或 MinGW-w64 GCC（C++17，零 Intel oneAPI / OpenCL SDK 依赖）

</details>

## 性能基准

### GFX11xx · Radeon 780M（Qwen4-35B-A3B）

测试平台：Ryzen 7 PRO 7840U / Radeon 780M 12 CU / 16 GB LPDDR5X / 8G UMA / 28W。以下为相同 Qwen4 提示词上的端到端贪心生成实测，从不并发运行（`v0.3.0` 升级至 `VQ4D-S10 + LM4_i8` v2 权重 + `N=64` Prefill + INT8 WMMA + High-CU 统一调度后，780M `3,603t` Prefill 达 **`276.81 tok/s`**、`CODE_QS` 达 **`83.93 tok/s`**，RX 7900 XT `2,048t` Prefill 达 **`1,130.42 tok/s`**）。

| 任务 | `llama.cpp` GPU B=1 (`IQ2_XXS`) | `llama.cpp` GPU + `Q8_0` DF2 (`phoenix_turbo`) | `Quma` 纯 B=1 | **`Quma` + `Q4_0` 树 (`N=8`)** | **`Quma` + `Q8_0` 树 (`N=8`)** | **`Quma` + 原生 `BF16` 树 (`N=8`)** | 相对 `llama.cpp` GPU + DF2 的加速 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Python `LRUCache` (340t)** | 32.40 tok/s | 46.19 tok/s (`acc=3.74`) | 33.54 tok/s | **72.93 tok/s** | 68.07 tok/s (`acc=4.73`) | 71.90 tok/s (`acc=4.76`) | **`+47% ~ +58%`** |
| **MergeSort + BinarySearch (300t)** | 31.89 tok/s | 46.76 tok/s (`acc=4.11`) | 33.63 tok/s | **94.30 tok/s** 端到端 / **102.54 tok/s** 解码 | 89.99–94.17 tok/s (`acc=6.36`) | 86.30 tok/s (`acc=5.88`) | **`+92% ~ +119%` (`2.0×–2.2×`)** |
| **中文 RDNA3 技术问答 (180t)** | 31.84 tok/s | 18.83 tok/s (`acc=1.65`) | 33.85 tok/s | **40.61 tok/s** (`acc=2.19`) | 39.38 tok/s | 40.01 tok/s (`acc=2.30`) | **`+109% ~ +116%` (`2.16×`)** |

### GFX90C · Radeon Vega 8（Qwen4-35B-A3B，138 核统一 Medium，Linux `/dev/kfd`）

测试平台：Ryzen 7 5800H / Radeon Vega 8（`gfx90c`，8 CU）/ 32 GB DDR4-3200 / 16G UMA / Debian 13 Linux 6.12，零 ROCm/Vulkan 依赖裸金属 `/dev/kfd`，统一权重 `qwen4-35b-a3b-gfx90c-medium.quma`（`PPL = 3.5395`，运行内存全程 `<= 10.0 GiB`，`78/78` 全量回归与 `--verify-spec` 逐位一致）。

| 测试项 | 实测指标 | 运行内存峰值 | 相对基线 / 说明 |
| :--- | :--- | :---: | :--- |
| **纯 B=1 解码 (`-n 128`)** | **`22.54 tok/s`** | `9.695 GiB` | `1.54×` `llama.cpp` Vulkan B=1 (`14.60 tok/s`) |
| **英文代码生成 (`K=6`, `W4` DF2)** | **`55.78 tok/s`** (`acc=5.52`) | `9.869 GiB` | **`3.82×`** Vulkan B=1（`W8` DF2 `54.26 tok/s`，`9.989 GiB`） |
| **算法题生成 (`K=4`, `W4` DF2)** | **`31.01 tok/s`** (`acc=3.06`) | `9.869 GiB` | **`2.12×`** Vulkan B=1 |
| **中文散文 (`K=4`, `W4` + B=1 旁路)** | **`23.85 tok/s`** (`+18.4%`) | `9.869 GiB` | 0-Hole 无偏 EMA 自适应 Bypass 生效 |
| **批量 Prefill `PF512` / `PF2048`** | **`163.10`** / **`143.45 tok/s`** | `<= 9.87 GiB` | `1.60–1.71×` vs `PF8`（`+0.0 MiB` 显存开销） |

### Intel Xe2-LPG · Arc 140V（Qwen4-35B-A3B，Windows 原生 Level Zero）

测试平台：Intel Core Ultra 7 258V / Arc 140V（Lunar Lake，Xe2-LPG）/ 32 GB LPDDR5X-8533 / Windows 11（驱动 `32.0.101.9261`，`ctx=4096`，`IQ4_NL` PLE ON，严格串行；标注全速 `SCR=0` 与同条件息屏 `SCR=1`）。

| 任务 / 指标 | `llama.cpp b13801` Vulkan (`UD-IQ1_S/M`, `SCR=1`) | `Quma-Xe2` 纯 `N=1` | `Quma-Xe2` `P1` + `Q8_0` 树 | **`Quma-Xe2` `P2-Deep14` + `Q8_0` 树** | 提升 / 质量 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Prefill `1,927t` (`c=128`)** | `320.5 tok/s` | — | `560.2` (`SCR=1`) / `557.2` (`SCR=0`) | **`579.1 tok/s`** (`SCR=0`) | **`1.75×`** (`SCR=1`) / **`3.15×`** vs `N=16` |
| **Prefill `3,819t` (`c=128`)** | — | — | `408.4` (`SCR=1`) / `501.9` (`SCR=0`) | **`526.6 tok/s`** (`SCR=0`) | `P2` `+4.9%` (`SCR=0`) |
| **纯 `N=1` 解码** | `24.3–25.2 tok/s` | `36.8–37.9` (`SCR=1`) / **`39.5–40.2`** (`SCR=0`) | — | — | **`1.51×`** Vk / **`3.35×`** CPU (`SCR=1`) |
| **英文代码 `LRUCache`** | `37.0–44.4 tok/s` (`O(1)` FAIL) | `39.6–40.2` (`SCR=0`) | `109.5` (`SCR=1`) / **`121.7`** (`SCR=0`) | **`101.9 tok/s`** (`SCR=0`, `O(1)` **PASS**) | **`2.46×`** 等长 / `2.96×` 原始 (`SCR=1`) |
| **算法题 `LIS`** | `10.1 tok/s` (FAIL) | `37.9` (`SCR=1`) | **`64.3 tok/s`** (`SCR=1`) | Exact LIS **PASS** | **`6.39×`** (`SCR=1`) |
| **中文技术问答** | `13.1 tok/s` | `37.9` (`SCR=1`) | **`51.5 tok/s`** (`SCR=1`) | 较 `P1` 提速 **`+16.2%`** / 接受率 **`+45.7%`** | **`3.93×`** (`SCR=1`) |

### Intel Xe-LP · UHD Graphics 770（Qwen4-35B-A3B，Windows 原生 Level Zero）

测试平台：Intel Core i7-12700 / UHD Graphics 770（`PCI 0x8086:0x4680`，Gen12.2 Xe-LP，32 EU，固定 `128-GRF`，无 XMX/DPAS）/ 64 GB DDR4-3200（冷池物理带宽墙 `42.27 GB/s`）/ Windows 11 x64。以下对比全部源自同一份官方 BF16 主干、同一份 IMatrix、同一份 Unsloth `IQ4_NL` PLE 与同一份 DFlash2 草稿权重，严格单进程串行交替实测（`ctx=4096`，贪心关闭思考，`--verify-spec` 全量逐位一致，同机独显全程 `0 %, 0 MiB`）。

| 任务 / 指标 | `llama.cpp b13852` Vulkan0 核显 (`N=1` / `DF2 n=3`) | `llama.cpp b13852` CPU 12T (`N=1` / `DF2 n=3`) | `Quma-XeLP` `uhd-w4s` 纯 `N=1` | **`Quma-XeLP` `uhd-w4s` + DF2 树 (`N=8`)** | 相对同卡 Vulkan0 / 12 核 CPU 的加速 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **英文代码 `LRUCache`** | PF `18.8/19.6` · DEC `6.50 / 9.94` | PF `95.4/79.4` · DEC `15.26 / 23.59` | PF **`101.2`** · DEC **`17.29`** | PF **`100.4`** · DEC **`43.70`** (`38.10` @768t, `acc=6.10`) | **`4.40×` 核显** / **`1.85×` CPU 12T** |
| **算法题 `LIS`** | PF `13.6/13.5` · DEC `6.54 / 8.57` | PF `90.6/75.4` · DEC `15.39 / 20.44` | PF `99.3` · DEC `16.75` | PF **`102.2`** · DEC **`27.55`** (`acc=3.56`) | **`3.21×` 核显** / **`1.35×` CPU 12T** |
| **中文散文（低熵抗负加速）** | PF `8.2/8.6` · DEC `6.29 / 4.17`（`-33.7%`!） | PF `80.9/65.9` · DEC `15.82 / 10.73`（`-32.2%`!） | PF `93.1` · DEC `16.62` | PF **`94.0`** · DEC **`16.63`**（动态 Bypass 零损耗） | **`3.99×` 核显** / **`1.55×` CPU 12T** |
| **长上下文 `2110t` (`c=128`, 3/3 针)** | PF `43.5/41.9` · DEC `5.49 / 9.28` | PF `80.4/69.6` · DEC `14.28 / 23.55` | PF `99.7` · DEC `16.37` | PF **`110.3`** · DEC **`40.09`** (`acc=6.80`; 8K 下 `41.91`) | **`4.32×` 核显** / **`1.70×` CPU 12T** |
| **进程峰值内存 (`PeakWS`)** | `30.29 / 30.97 GiB` | `35.96 / 36.42 GiB` | **`16.87 GiB`** | **`17.19 GiB`**（`uhd-int3`: **`13.44 GiB`**） | **内存省 `44.5%` / `52.8%`** |

<!-- 后续新增其他架构基准测试小节直接在此并列追加 -->

## CLI 参数

<details open>
<summary><b>启动器（<code>quma.exe</code>）与服务壳层（<code>quma-server</code>）</b></summary>

| 命令 / 参数 | 说明 |
| :--- | :--- |
| `quma.exe probe [--json] [--dir <path>]` | 检测 GPU PCI ID、核显架构、64 位 DXGI UMA 显存、物理内存、SSD 寻道属性与运行时环境 |
| `quma.exe doctor --catalog <path> [--weights-root <dir>]` | 按硬件目录校验所需权重、引擎 DLL 与运行时的完整性 |
| `quma.exe install --catalog <path> [--dir <path>] [--mirror auto\|modelscope\|hf] [--dry-run]` | 自动双镜像测速、分块断点续传并按 SHA-256 校验安装到内容寻址目录 |
| `quma.exe serve [--dir <path>] [--host 127.0.0.1] [--port 8080] [--ctx 2048] [--default-thinking high] [--greedy-lock] [--no-draft] [--no-prewarm]` | 端口冲突预检、自动关联运行时目录并在 Win32 Job Object 中托管启动 `quma-server`（默认解锁无损树投机采样并按 Qwen4 官方默认参数运行；`--greedy-lock` 锁定贪心基准模式） |
| `quma-server` Linux 专属参数 | `--hip-conservative`：单硬件队列并关闭 HIP Graph、预热、SDMA 与可分页 USERPTR，避免部分 ROCm/内核组合下的 MES 队列重置 |
| `quma-server` API 端点 | `POST /v1/chat/completions`（SSE / JSON，支持 `presence_penalty` / `frequency_penalty` / `repetition_penalty`）、`GET /v1/models`、`GET /v1/models/:id`、`GET /health`、`POST /v1/quma/reset` |

</details>

<details>
<summary><b>纯引擎 CLI（<code>engine\quma-cli.exe</code> / <code>quma-cli</code>）</b></summary>

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `-m <path>` | 必填 | 目标模型权重（`.quma`） |
| `--ple <path>` | 必填 | 含 PLE（n-gram embedding）表的 GGUF 文件 |
| `--draft <path>` | 无 | DFlash2 草稿权重：`Q4_0` GGUF、`Q8_0` GGUF 或 BF16 `.safetensors`。不传则按 batch 1 逐 token 解码 |
| `-n <count>` | `64` | 生成的 token 数 |
| `--ctx <length>` | `2048` | 上下文长度 |
| `--temp <t>` | `0.0` | 采样温度；`0` 为纯贪心，`> 0` 启用精确无损确定性树投机采样 |
| `--top-p <p>` / `--top-k <k>` | `1.0` / `0` | Nucleus 核采样阈值与 Top-K 截断（`0` 表示全词表） |
| `--presence-penalty` / `--frequency-penalty` / `--repeat-penalty` | `0.0` / `0.0` / `1.0` | 请求级生成惩罚（仅作用于当前请求生成 token，绝不惩罚提示词） |
| `--seed <u64>` | `0` | 确定性 SplitMix64 采样随机种子 |
| `--draft-n <n>` | `8` | 每轮投机验证的树节点数（取值范围 2–8） |
| `--draft-vocab <size>` | `0`（自动） | 草稿词表大小；`0` 表示按提示词和已生成 token 自适应 |
| `--tree-temp <t>` | `2.0` | 构建候选树时使用的温度 |
| `--spec-mode <mode>` | `tree` | `tree`（树）或 `chain`（链）起草 |
| `--adapt` / `--no-adapt` | 自适应开启 | 开关自适应验证预算与起草深度调度 |
| `--verify-spec` | 关 | 检查投机解码输出与 batch 1 逐位一致（支持贪心与采样/惩罚模式） |
| `--no-graph` | 关 | 禁用 `hipGraph` 捕获与回放 |
| `--profile` | 关 | 打印 batch 1、5、6、8 的分模块耗时 |
| `--bench-steps` | 关 | 测 batch 1、5、6、8 的 40 层单步耗时 |
| `--debug-det` | 关 | 运行确定性检查后退出 |
| `--debug-draft` | 关 | 打印前几轮的草稿诊断信息 |
| `--moe-gu-scale <s>` | `1.063` | MoE `gate_up` 输出的运行时缩放 |
| `--moe-dn-scale <s>` | 自动（v2 `1.0` / v1 `1.042`） | MoE `down` 输出的运行时缩放 |
| `--dump-logits <path>` | 无 | 把提示词后的 logits 写入文件（float32 原始数据）并打印前 5 |
| `--tokens <ids>` | 内置提示词 | 以逗号分隔的 token ID 提示词 |

</details>

## 已知限制

- **`GFX11xx`（RDNA 3 / 3.5）**：核显可用总显存（BIOS 专用 UMA + Windows 共享显存）须不少于 **11 GiB**（物理内存建议 16 GB 及以上；32 GB / 24 GB 内存机型在 4 GiB 或 Auto/512M UMA 下即可直接运行，16 GB 内存机型需在 BIOS 中设置至少 8 GiB UMA 以达到 ~11.74 GiB 合并显存）；推理时默认单并发队列执行，同一时间请勿运行其他重显存占用程序。Linux 端目前通过源码构建直接运行 `quma-server` / `quma-cli`。
- **`GFX90C`（GCN 5.1 / Vega 8）**：提供 Linux `/dev/kfd` 与 Windows 零 SDK 动态 `amdhip64.dll` 源码 CLI 引擎与转换器（`engine/gfx90c/`，138 核零溢出 HSACO）；Windows 启动器与 OpenAI 服务壳层目前仍仅面向 `GFX11xx`。
- **`Intel Xe2-LPG`（Arc 140V / 130V）与 `Intel Xe-LP`（UHD Graphics 770）**：目前提供零 SDK Windows 原生 Level Zero CLI 引擎、离线转换器（`engine/xe2/`、`engine/xelp/`）及对应权重清单；Windows 启动器与 OpenAI 服务壳层集成在规划中。
- **投机采样与默认参数**：全四架构均已支持精确无损确定性树投机采样（`temperature > 0`）与重复惩罚；`quma-server` / `quma serve` 默认解锁采样并按 Qwen4 官方 Thinking / Non-thinking 默认参数运行，如需确定性贪心基准请传入 `--greedy-lock` 或在请求中显式指定 `temperature: 0`。

## 目录结构

<details>
<summary><b>仓库目录与模块说明</b></summary>

```
Quma/
├── README.md                             中文说明（你正在看的这份）
├── README.en.md                          English README
├── CHANGELOG.md                          更新日志
├── LICENSE                               MITNC-1.0 许可证
├── .gitignore                            不提交的文件清单
├── build.bat                             Windows 一键构建 engine\quma-cli.exe 与 engine\quma_engine.dll
├── build.sh                              Linux 一键构建 engine/build-linux/quma-cli 与 libquma_engine.so
├── docs/assets/qq-group-2151071903.jpg   Quma 开发交流 QQ 群（2151071903）二维码
├── engine/                               纯裸金属 C++/HIP & Level Zero 推理引擎（零分词/零 HTTP）
│   ├── quma_capi.h                       纯 token-ID C ABI v1.1 头文件（向后兼容 v1.0，extern "C"）
│   ├── quma_engine_dll.cu                动态库导出、生命周期、图预热与安全边界实现
│   ├── quma_dflash2_lib.cuh              库模式 DFlash2（4 档词表图缓存、无 exit 异常安全）
│   ├── quma_format.h                     .quma 权重格式定义（双支持 v1 Base-5 与 v2 VQ4D-S10 + LM4_i8）
│   ├── quma_host.h / quma_ple.h          跨平台（Windows/Linux）宿主机文件映射与校验版 PLE 读取器
│   ├── quma_kernels.cuh                  目标模型、INT8 WMMA Prefill 与无损采样/惩罚 HIP kernel
│   ├── quma_dflash2.cuh                  CLI 版 DFlash2 草稿模型与自适应树调度
│   ├── quma_engine.cu                    CLI 入口、PLE 读取器与 hipGraph 编排
│   ├── gfx90c/                           AMD GCN 5.1 (Vega 8) Linux /dev/kfd + Windows 动态 HIP 引擎、138 核 HSACO、转换器与单测
│   ├── xe2/                              Intel Xe2-LPG (Arc 140V) 零 SDK Windows Level Zero 引擎、159 核零溢出 OpenCL 3.0 与转换器
│   └── xelp/                             Intel Gen12.2 Xe-LP (UHD 770) 零 SDK Windows Level Zero 引擎、93 核零溢出 OpenCL 3.0 与转换器
├── shell/                                Rust 零依赖启动器与服务壳层（+crt-static）
│   ├── Cargo.toml                        Cargo 工作区定义
│   ├── .cargo/config.toml                Windows MSVC 静态 CRT 配置
│   └── crates/
│       ├── quma-core/                    共享 Schema、SHA-256、内容寻址 BlobStore 与 C ABI v1.1 常量
│       ├── quma-server/                  OpenAI HTTP/SSE 服务壳层（Windows/Linux，tiktoken、UTF-8 流、工具参数保序）
│       └── quma-launcher/                Windows 启动器（DXGI 预检、双镜像断点下载、Win32 Job Object）
└── bundles/                              逻辑推理包目录、清单与硬件锁定预设
    ├── catalog.json                      硬件 PCI/UMA 匹配规则与中英双语 BIOS 诊断指南
    ├── manifests/qwen4-35b-a3b-gfx11.json内容寻址推理包清单（引擎/运行时/权重/共享资产分离）
    ├── manifests/qwen4-35b-a3b-xe2.json  Intel Xe2-LPG（Arc 140V `P2-Deep14`）权重与推理包清单
    ├── manifests/qwen4-35b-a3b-xelp.json Intel Gen12.2 Xe-LP 推荐 4-bit（`uhd-w4s`）推理包与权重清单
    ├── manifests/qwen4-35b-a3b-xelp-int3.json Intel Gen12.2 Xe-LP 紧凑 3-bit（`uhd-int3`）推理包与权重清单
    └── presets/qwen4-35b-a3b-gfx11.json  RDNA 3 / 3.5 8G UMA 锁定最优参数预设（含 Qwen4 采样默认配置）
```

</details>

## 文档导航

<details>
<summary><b>中英双语文档索引</b></summary>

| 文档（中文） | English Docs | 内容说明 |
|---|---|---|
| [核心特性](#核心特性) | [Key Features](README.en.md#key-features) | iGPU 专用调优、专用推理内核、三层开箱即用架构 |
| [硬件支持](#硬件支持) | [Hardware](README.en.md#hardware) | 各核显架构平台支持状态与 `probe` 硬件体检 |
| [版本](#版本) | [Versions](README.en.md#versions) | 各架构平台适配版本、权重仓库链接、文件清单与许可 |
| [兼容客户端](#兼容客户端) | [Compatible Clients](README.en.md#compatible-clients) | OpenAI 兼容生态工具与客户端接入 |
| [快速部署](#快速部署) | [Quick Deploy](README.en.md#quick-deploy) | 把一段提示词交给 Agent，一次性完成本地部署 |
| [快速开始](#快速开始) | [Quick Start](README.en.md#quick-start) | 预编译开箱启动、Windows/Linux 源码构建与 CLI 运行示例 |
| [环境要求](#环境要求) | [Prerequisites](README.en.md#prerequisites) | 通用与平台运行要求及源码编译工具链 |
| [性能基准](#性能基准) | [Benchmarks](README.en.md#benchmarks) | 各平台对比基准实测 |
| [CLI 参数](#cli-参数) | [CLI Reference](README.en.md#cli-reference) | 启动器、服务壳层与引擎 CLI 全部参数 |
| [已知限制](#已知限制) | [Known Limitations](README.en.md#known-limitations) | 已知限制 |
| [目录结构](#目录结构) | [Directory Layout](README.en.md#directory-layout) | 仓库目录与模块说明 |
| [开发交流与反馈](#开发交流与反馈) | [Community & Feedback](README.en.md#community--feedback) | Quma 开发交流 QQ 群（`2151071903`）与 Issue 反馈 |
| [许可协议](#许可协议) | [License](README.en.md#license) | 代码 MITNC-1.0，权重 Apache 2.0 |
| [更新日志](CHANGELOG.md) | [Changelog](CHANGELOG.md) | 版本发布记录与变更明细 |

</details>

## 开发交流与反馈

欢迎加入 **Quma 开发交流 QQ 群：`2151071903`**，讨论核显架构适配、性能实测、权重部署与开发贡献；也欢迎通过 [GitHub Issues](https://github.com/Zenon-Chen/Quma/issues) 提交缺陷报告或功能建议。

<p align="center">
  <img src="docs/assets/qq-group-2151071903.jpg" alt="Quma 开发交流 QQ 群 2151071903" width="260"><br>
  <sub>扫码加入 Quma 开发交流 QQ 群：<b>2151071903</b></sub>
</p>

## 许可协议

本项目代码以 MITNC-1.0 许可发布，见 [LICENSE](LICENSE)。模型权重以 Apache 2.0 许可发布。Fallback HIP 运行时压缩包包含来自 AMD TheRock（MIT / Apache-2.0 WITH LLVM-exception）与 Microsoft VC++ Redistributable 的第三方组件，详见包内 `THIRD_PARTY_NOTICES.txt`。

## 致谢

感谢 [llama.cpp](https://github.com/ggml-org/llama.cpp) 与 [Unsloth](https://unsloth.ai) 两个项目。如果没有他们极其优秀的工作，就没有这个项目。

特别特别感谢 BeatSeat 老师，为本项目提供了巨大的帮助。

感谢 frankandleaf 与 emikeliu 提供灵感与不懈支持。

感谢所有为 Quma 贡献代码的社区开发者，特别鸣谢 `v0.3.0` 周期首次贡献代码的 **[@kamilikk](https://github.com/kamilikk)**（PR #7）、**[@CloverIris](https://github.com/CloverIris)**（PR #6）、**[@philippe-granet](https://github.com/philippe-granet)**（PR #13）与 **[@lyongji](https://github.com/lyongji)**（PR #16），以及此前参与优化的 **[@yuunnn-w](https://github.com/yuunnn-w)**（PR #5）。

<sub><a href="LICENSE">MITNC-1.0 许可协议</a> · <a href="CHANGELOG.md">更新日志</a> · <a href="README.en.md">English</a></sub>
