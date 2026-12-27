<div align="center">

# Quma

**简体中文** | [English](README.en.md) | [更新日志](CHANGELOG.md)

面向桌面端 UMA 架构平台的高性能开箱即用 AI 服务引擎

[![Version](https://img.shields.io/badge/version-v0.1.0-orange.svg)](CHANGELOG.md) [![License](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE) [![Platform](https://img.shields.io/badge/Platform-Windows%2011-0078D4.svg?logo=windows&logoColor=white)](#环境要求) [![C++](https://img.shields.io/badge/C%2B%2B-17-00599C.svg?logo=c%2B%2B&logoColor=white)](#环境要求) [![Model](https://img.shields.io/badge/Model-Qwen4--35B--A3B-6F42C1.svg)](#权重)

</div>

---

## 为什么做

目前通用的推理引擎大多为 CPU 或独显进行优化，在桌面核显平台上存在效率低下、放不进显存或是部署困难等问题。本项目旨在为笔记本或小主机、核显主机等平台开发一个高效、可用、易用的本地推理平台，充分解放出这些具有较高价值的边缘算力，复杂的测试调优过程由我们来解决，用户只需要享受开箱即用的 AI 服务。

## 核心特性

- **在 iGPU 上专门调优**：将最优的内存排布与量化策略固化为自定义的 `.quma` 权重格式，用户无需费时费力进行复杂的测试和调优，即可在对应硬件上获得开箱即用的高性能。
- **一个架构、一个策略**：专门编写高效的推理内核，将硬件效率发挥到极致，避免带宽的浪费。
- **从零编写的裸金属程序**：消除所有冗余的负载，简洁高效，完全不浪费用户的内存与存储空间。

> 项目目前基于 Ryzen 7 7840U 的 780M 核显平台开发，支持所有 RDNA 3 与 RDNA 3.5 架构（代号 GFX1103、GFX1150、GFX1151、GFX1152）的 AMD APU。我们将很快提供对 Xe-LP 架构（11、12、13 代酷睿 H45 平台）与 GCN 5.1（4000 系与 5000 系锐龙 H45 平台）的支持，并将提供更多尺寸的封装权重，支持更多模型。欢迎向我们提出 issue 与 PR。我们还在开发拥有更丰富功能的桌面版，敬请期待。

## 快速部署

把下面这段提示词复制给你的 Agent，即可一次性完成本地部署：权重下载、编译、校验和首次运行都由它代劳，你只需要在最后确认结果。

```text
请帮我在本机部署 Quma —— 一个面向桌面端 UMA 架构平台、在 AMD 核显（RDNA 3 / RDNA 3.5 APU）上运行的 AI 推理引擎，并完成一次成功的推理。

仓库地址：https://github.com/Zenon-Chen/Quma
权重下载地址（任选其一）：
  - Hugging Face：https://huggingface.co/TurmpC/Quma
  - ModelScope：https://www.modelscope.cn/models/ZenonChen/Quma
安装目录：由你自己选择（见第二步）

一、先检查环境，不满足就停下来告诉我
1. 系统：Windows 10 或 Windows 11，64 位。本项目在 Windows 11 上开发和测试，Windows 10 未经测试；如果我是 Windows 10，请告诉我这一情况，由我决定是否继续。
2. 显卡：AMD APU，核显为 RDNA 3 或 RDNA 3.5。
3. UMA 显存：BIOS 中分配给核显的显存不少于 8 GiB。系统内存建议 16 GB 以上。
4. 磁盘：下面的安装盘剩余空间不少于 30 GB。
5. ROCm：已安装 Windows 版 ROCm（开发包，带 HIP 和 clang++）。请告诉我它的安装路径；如果没装，请先停下来说明情况，不要自行下载安装。
6. Windows SDK：已安装 Windows 10/11 SDK。

二、下载
1. 安装目录由你自己决定：选剩余空间最多、且满足上面 30 GB 要求的那个盘，路径里不要有空格或中文。定好后把路径告诉我。
2. 把仓库克隆到 <安装目录>\Quma。
3. 从上面的权重仓库下载到 <安装目录>\weights，保持仓库里的三个子文件夹结构，下载后核对文件大小：
   - Qwen4-35B-A3B-gfx11\qwen4-35b-a3b-gfx11.quma：约 10.56 GiB（主模型权重）
   - Qwen4-35B-A3B-engram-IQ4_NL\Qwen4-35B-A3B-engram-IQ4_NL.gguf_file：约 10.73 GiB（PLE 表）
   - Qwen4-35B-A3B-DFlash2\dflash-Qwen4-35B-A3B-Q8_0.gguf：约 411 MiB（投机解码草稿模型）
   也可以用 hf download TurmpC/Quma --include "Qwen4-35B-A3B-gfx11/*" "Qwen4-35B-A3B-DFlash2/dflash-*Q8_0.gguf" "Qwen4-35B-A3B-engram-IQ4_NL/*" --local-dir <安装目录>\weights 只下载必需的三个文件。

三、编译
1. 打开命令行，设置环境变量 ROCM_PATH 为我的 ROCm 安装路径，例如：set ROCM_PATH=C:\path\to\rocm
2. 运行 build.bat，确认生成 engine\quma-cli.exe。脚本会自动探测已安装的 Windows SDK 版本；如果它报错找不到 ROCm 或 SDK，把完整的报错贴给我。

四、校验
在 <安装目录>\Quma 目录下运行下面的命令（确保 %ROCM_PATH%\bin 已加入 PATH），把 <安装目录> 换成你选定的路径：

engine\quma-cli.exe -m <安装目录>\weights\Qwen4-35B-A3B-gfx11\qwen4-35b-a3b-gfx11.quma --ple <安装目录>\weights\Qwen4-35B-A3B-engram-IQ4_NL\Qwen4-35B-A3B-engram-IQ4_NL.gguf_file --draft <安装目录>\weights\Qwen4-35B-A3B-DFlash2\dflash-Qwen4-35B-A3B-Q8_0.gguf --verify-spec -n 200

确认输出中出现 first_diff = -1，说明投机解码的结果与逐 token 解码逐位一致。

五、运行
运行下面的命令生成 256 个 token，并把生成的 token 解码成文字给我看：

engine\quma-cli.exe -m <安装目录>\weights\Qwen4-35B-A3B-gfx11\qwen4-35b-a3b-gfx11.quma --ple <安装目录>\weights\Qwen4-35B-A3B-engram-IQ4_NL\Qwen4-35B-A3B-engram-IQ4_NL.gguf_file --draft <安装目录>\weights\Qwen4-35B-A3B-DFlash2\dflash-Qwen4-35B-A3B-Q8_0.gguf -n 256

注意：
- 这个程序只用显卡内存，同一时间不要运行别的占用显存的程序。
- 引擎只接受 token ID，不接受文字。要让它回答别的问题，需要先用 Qwen4 的分词器把文字转成 token ID，再用 --tokens 传入，格式为逗号分隔。
- 全部完成后，把校验结果、实际生成速度（tok/s）和剩余显存汇报给我。
```

## 性能基准

测试平台：Ryzen 7 PRO 7840U / Radeon 780M 12 CU / 16 GB LPDDR5X / 8G UMA / 28W。以下全部是相同 Qwen4 提示词上的端到端贪心生成实测，从不并发运行。

| 任务 | `llama.cpp` GPU B=1 (`IQ2_XXS`) | `llama.cpp` GPU + `Q8_0` DF2 (`phoenix_turbo`) | `Quma` 纯 B=1 | **`Quma` + `Q4_0` 树 (`N=8`)** | **`Quma` + `Q8_0` 树 (`N=8`)** | **`Quma` + 原生 `BF16` 树 (`N=8`)** | 相对 `llama.cpp` GPU + DF2 的加速 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Python `LRUCache` (340t)** | 32.40 tok/s | 46.19 tok/s (`acc=3.74`) | 33.54 tok/s | 68.88–71.23 tok/s (`acc=4.50`) | **72.81–74.00 tok/s** (`acc=4.76`) | 71.90 tok/s (`acc=4.76`) | **`+58% ~ +60%`** |
| **MergeSort + BinarySearch (300t)** | 31.89 tok/s | 46.76 tok/s (`acc=4.11`) | 33.63 tok/s | **93.62 tok/s** (`acc=6.00`) | 86.51–88.19 tok/s (`acc=5.88`) | 86.30 tok/s (`acc=5.88`) | **`+85% ~ +100%` (`2.0×`)** |
| **中文 RDNA3 技术问答 (180t)** | 31.84 tok/s | 18.83 tok/s (`acc=1.65`) | 33.85 tok/s | **40.61 tok/s** (`acc=2.19`) | 40.20–40.23 tok/s (`acc=2.30`) | 40.01 tok/s (`acc=2.30`) | **`+113% ~ +116%` (`2.16×`)** |

- 参考：CPU 上原始 Unsloth `IQ2_XS` + `Q8_0` DF2（全 248K 词表）为 `EN_LRU` `12.30 tok/s (acc=4.15)`、`CODE_QS` `13.20 tok/s (acc=4.62)`、`ZH_RDNA3` `8.39 tok/s (acc=2.14)`，说明 Quma 在每个任务上的接受率都不低于原始 Unsloth `IQ2_XS`。
- 40 层 `hipGraph` 验证单步耗时：`N=1: 29.20 ms`、`N=5: 42.96 ms`、`N=6: 45.51 ms`、`N=8: 52.20 ms`。
- 投机等价性（`--verify-spec`）：`Q4_0` 与原生 `BF16` DFlash2 均为 **100% 逐位一致（`first_diff = -1`，200/200 tokens）**。

## 环境要求

- Windows 11 x64
- 图形核心为 RDNA 3 或 RDNA 3.5 的 AMD APU
- BIOS UMA 帧缓冲不少于 8 GiB
- 带 HIP 与 `clang++` 的 Windows 版 ROCm（实测 ROCm 10.2.0 / AMD clang 24.0.0）
- Windows 10/11 SDK
- 运行时需把 ROCm 的 `bin` 目录加入 `PATH`，以便加载 `amdhip64_7.dll`

## 权重

权重仓库（任选其一，内容相同）：

- Hugging Face：https://huggingface.co/TurmpC/Quma
- ModelScope：https://www.modelscope.cn/models/ZenonChen/Quma

| 目录 | 文件 | 大小 | 说明 |
| :--- | :--- | ---: | :--- |
| `Qwen4-35B-A3B-gfx11/` | `qwen4-35b-a3b-gfx11.quma` | 10.56 GiB | 主模型，`.quma` 格式 |
| `Qwen4-35B-A3B-DFlash2/` | `dflash-Qwen4-35B-A3B-Q8_0.gguf` | 411 MiB | 投机解码草稿模型，`Q8_0` GGUF |
| `Qwen4-35B-A3B-DFlash2/` | `model.safetensors` | 754 MiB | 同一个草稿模型的原生 BF16 |
| `Qwen4-35B-A3B-engram-IQ4_NL/` | `Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` | 10.73 GiB | PLE（n-gram embedding）表 |

模型权重以 Apache 2.0 许可发布。PLE 表原样转载自 [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/engram)，DFlash2 草稿模型转载自 [incoai/Qwen4-35B-A3B-DFlash2](https://www.modelscope.cn/models/incoai/Qwen4-35B-A3B-DFlash2)，两处均可直接下载到同样的文件。

## 快速开始

### 构建

```cmd
set ROCM_PATH=C:\path\to\rocm
build.bat
```

`build.bat` 按以下顺序确定 ROCm 位置：环境变量 `ROCM_PATH`、环境变量 `ROCM_ROOT`、脚本内的默认值。Windows SDK 版本会自动探测。构建产物是 `engine\quma-cli.exe`。

### 运行

```cmd
REM 纯 batch 1 解码
engine\quma-cli.exe -m weights\Qwen4-35B-A3B-gfx11\qwen4-35b-a3b-gfx11.quma --ple weights\Qwen4-35B-A3B-engram-IQ4_NL\Qwen4-35B-A3B-engram-IQ4_NL.gguf_file -n 256

REM 使用 DFlash2 草稿模型做自适应树投机解码（Q4_0 GGUF、Q8_0 GGUF 或 BF16 .safetensors）
engine\quma-cli.exe -m weights\Qwen4-35B-A3B-gfx11\qwen4-35b-a3b-gfx11.quma --ple weights\Qwen4-35B-A3B-engram-IQ4_NL\Qwen4-35B-A3B-engram-IQ4_NL.gguf_file --draft weights\Qwen4-35B-A3B-DFlash2\dflash-Qwen4-35B-A3B-Q8_0.gguf -n 300

REM 检查投机解码输出与 batch 1 逐位一致
engine\quma-cli.exe -m weights\Qwen4-35B-A3B-gfx11\qwen4-35b-a3b-gfx11.quma --ple weights\Qwen4-35B-A3B-engram-IQ4_NL\Qwen4-35B-A3B-engram-IQ4_NL.gguf_file --draft weights\Qwen4-35B-A3B-DFlash2\model.safetensors --verify-spec -n 200
```

## CLI 参数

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
| `--tokens <ids>` | 内置 "Hello, world" 提示词 | 以逗号分隔的 token ID 提示词 |

## 已知限制

- APU 必须提供至少 8 GiB 的 UMA（BIOS 帧缓冲）。

## 文档导航

| 文档（中文） | English Docs | 内容说明 |
|---|---|---|
| [为什么做](#为什么做) | [Why This Project](README.en.md#why-this-project) | 项目的出发点与目标 |
| [核心特性](#核心特性) | [Key Features](README.en.md#key-features) | iGPU 专用调优、专用推理内核、裸金属实现 |
| [快速部署](#快速部署) | [Quick Deploy](README.en.md#quick-deploy) | 把一段提示词交给 Agent，一次性完成本地部署 |
| [性能基准](#性能基准) | [Benchmarks](README.en.md#benchmarks) | 测试平台与端到端对比数据 |
| [环境要求](#环境要求) | [Prerequisites](README.en.md#prerequisites) | 系统、硬件与 ROCm 工具链 |
| [权重](#权重) | [Weights](README.en.md#weights) | 权重仓库链接、文件清单与许可 |
| [快速开始](#快速开始) | [Quick Start](README.en.md#quick-start) | 构建与运行示例 |
| [CLI 参数](#cli-参数) | [CLI Reference](README.en.md#cli-reference) | 全部命令行参数 |
| [已知限制](#已知限制) | [Known Limitations](README.en.md#known-limitations) | 已知限制 |
| [目录结构](#目录结构) | [Directory Layout](README.en.md#directory-layout) | 仓库文件说明 |
| [许可协议](#许可协议) | [License](README.en.md#license) | 代码 MITNC-1.0，权重 Apache 2.0 |
| [更新日志](CHANGELOG.md) | [Changelog](CHANGELOG.md) | 版本发布记录与变更明细 |

## 目录结构

```
Quma/
├── README.md              中文说明（你正在看的这份）
├── README.en.md           English README
├── CHANGELOG.md           更新日志
├── LICENSE                MITNC-1.0 许可证
├── .gitignore             不提交的文件清单
├── build.bat              一键构建脚本
└── engine/
    ├── quma_format.h     .quma 权重格式定义
    ├── quma_kernels.cuh  目标模型与投机验证的 HIP kernel
    ├── quma_dflash2.cuh  DFlash2 草稿模型：加载器、GPU 起草与自适应树调度
    └── quma_engine.cu    引擎主体、PLE 读取器、hipGraph 编排与命令行入口
```

## 许可协议

本项目代码以 MITNC-1.0 许可发布，见 [LICENSE](LICENSE)。模型权重以 Apache 2.0 许可发布。

## 致谢

感谢 [llama.cpp](https://github.com/ggml-org/llama.cpp) 与 [Unsloth](https://unsloth.ai) 两个项目。如果没有他们极其优秀的工作，就没有这个项目。

特别特别感谢 BeatSeat 老师，为本项目提供了巨大的帮助。

感谢 frankandleaf 与 emikeliu 提供灵感与不懈支持。
