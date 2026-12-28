# 更新日志 / Changelog

本文件记录 Quma 的版本发布与变更，格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)。

## [0.2.1] - 2026-12-29

新增 AMD GCN 5.1 / Vega 8（`gfx90c`）零依赖 Linux `/dev/kfd` 裸金属推理引擎（`engine/gfx90c/`）。

### 中文

- **AMD `gfx90c`（GCN 5.1 / Vega 8）零依赖 Linux `/dev/kfd` 裸金属后端（`engine/gfx90c/`）**：
  - 通过原生 Linux `/dev/kfd` + `/dev/dri/renderD*` ioctl、用户态 AQL 环形队列与 AMDHSA Code Object v5 实现端到端 GPU 推理，运行时**零 ROCm / HIP / Vulkan 依赖**；内嵌统一编译的 107 个 Wave64 `gfx90c` 内核（`include/quma_kernels_hsaco.h`，零寄存器溢出、零 scratch、零原子操作）。
  - 针对 Vega 8 `v_pk_fma_f16` / `v_perm_b32` 与 16 GiB UMA 带宽定制 Wave64 SoA 量化内核：`W4A16_G32_SOA` 稠密层、0-LDS `4A-Exact` / `4A-Bitmask` 与 `Base-5` 异构 MoE（`M1`–`M4` 均控制在 `<= 10.0 GiB`）、4-Wave 协同 KV-Tiled GQA 与 `AMDGPU_WAIT_CS` 绝对 `CLOCK_MONOTONIC` 超时处理。
  - 新增零依赖宿主机组件：流式双堆（UMA + GTT）加载器、惰性 `pread` 词嵌入与持久化休眠冷 PLE 线程池（支持 `IQ4_NL` / `Q5_1` engram 与跨 2048 滑动窗口）、内置 Qwen4 BPE 分词器，以及 `W4G32` / `W8G32` / `f16_attn_w8_mlp` / 原生 `F16` 四档 DFlash2 树投机解码（`--verify-spec` 全量逐位一致）。
  - 随附离线流式权重转换器（`converter/quma_convert.py`、`converter/quma_dflash_convert.py`）、内核重编脚本与单元测试（`test_host_core`、`test_engine_mock`）；既有 RDNA 3 / 3.5（`GFX11xx`）Windows 引擎、启动器、服务壳层与推理包清单保持零改动兼容。
  - 实测（Ryzen 7 5800H / Vega 8 8 CU / 32 GB DDR4-3200 / Debian 13 Linux 6.12，Qwen4-35B-A3B `<= 10.0 GiB`）：纯 B=1 解码 `22.5–22.8 tok/s`，配合 DFlash2 树投机解码英文代码最高 **`56.62 tok/s`**（`3.88×` `llama.cpp` Vulkan B=1）、算法题最高 **`39.14 tok/s`**（`2.68×`）、中文技术问答 **`25.91 tok/s`**（`1.77×`）。

### English

- **Zero-Dependency Linux `/dev/kfd` Bare-Metal Engine for AMD `gfx90c` / GCN 5.1 Vega 8 (`engine/gfx90c/`)**:
  - Direct Linux `/dev/kfd` + `/dev/dri/renderD*` ioctl, user-mode AQL ring queue, and AMDHSA Code Object v5 loader with **zero ROCm / HIP / Vulkan runtime dependencies**; embeds a unified 107-kernel Wave64 `gfx90c` HSACO (`include/quma_kernels_hsaco.h`, zero register spills, zero scratch, zero atomics).
  - Purpose-built Wave64 SoA kernels targeting `v_pk_fma_f16` / `v_perm_b32`: `W4A16_G32_SOA` dense matvec, zero-LDS `4A-Exact` / `4A-Bitmask` and `Base-5` heterogeneous MoE (`<= 10.0 GiB` total footprint), 4-wave cooperative KV-tiled GQA, and absolute `CLOCK_MONOTONIC` `AMDGPU_WAIT_CS` timeout handling.
  - Added zero-dependency host runtime: streaming dual-heap (UMA + GTT) loader, lazy `pread` token embeddings, persistent sleeping cold-PLE worker pool (`IQ4_NL` / `Q5_1` engram, verified past `pos=2048` SWA), built-in Qwen4 BPE tokenizer, and 4-tier (`W4G32` / `W8G32` / `f16_attn_w8_mlp` / native `F16`) DFlash2 tree speculative decoding (bit-exact under `--verify-spec`).
  - Includes streaming weight converters (`converter/quma_convert.py`, `converter/quma_dflash_convert.py`), HSACO rebuild scripts, and unit tests (`test_host_core`, `test_engine_mock`); all existing Windows RDNA 3 / 3.5 (`GFX11xx`) engine, shell, and bundle files remain untouched.
  - Benchmarks (Ryzen 7 5800H / Vega 8 8 CU / 32 GB DDR4-3200 / Debian 13 Linux 6.12, Qwen4-35B-A3B `<= 10.0 GiB`): pure B=1 `22.5–22.8 tok/s`; with DFlash2 tree decoding, up to **`56.62 tok/s`** on English code (`3.88×` `llama.cpp` Vulkan B=1), **`39.14 tok/s`** on algorithm tasks (`2.68×`), and **`25.91 tok/s`** on Chinese Q&A (`1.77×`).

## [0.2.0] - 2026-12-28

三层开箱即用分发架构（启动器 + OpenAI 服务壳层 + 纯引擎 C ABI DLL），零 ROCm SDK 部署。

### 中文

- **纯裸金属推理引擎动态库（`engine/quma_engine.dll`，2.59 MiB）**：
  - 新增纯 token-ID 进出 C ABI v1.0（`engine/quma_capi.h`），零分词器、零 HTTP/JSON 依赖，`build.bat` 一键同时编译 4 架构（`gfx1103` / `gfx1150` / `gfx1151` / `gfx1152`）`quma_engine.dll` 与 `quma-cli.exe`。
  - 彻底移除库模式中的 `std::exit()` / 未捕获异常，支持 UTF-8 中文路径、线程安全锁外异步取消（`quma_engine_cancel`）、多轮严格前缀复用（`committed_tokens`）、`QUMA_DEVICE_AUTO`（`-1`）自动核显选择。
  - 新增 `QUMA_ENGINE_FLAG_PREWARM_GRAPHS` 启动期 `hipGraph` 预热与 4 档草稿词表图缓存（`draft_graphs[4][8]`），消除首轮图捕获与 EN↔ZH 切换重捕抖动，投机提交与宿主回调异步重叠。
- **Rust 零依赖 OpenAI 服务壳层（`shell/crates/quma-server` → `quma-server.exe`，3.43 MiB）**：
  - 完整实现 Qwen4 官方 `tiktoken.model` BPE 分词器与反注入分段聊天模板（`encoding_qwen4.py` 逐 token 对齐）。
  - 新增增量 UTF-8 字节缓冲流式解码（彻底消除多字节中文与 Emoji 拆 token 导致的 `\uFFFD` 乱码）、按 token ID 驱动的 `<think>`/`</think>`（`reasoning_content`）与 `<tool_call>` 状态机、低延迟停用词缓冲。
  - 提供 OpenAI 兼容 HTTP/SSE 接口（`/v1/chat/completions`、`/v1/models`、`/v1/models/:id`、`/health`、`/v1/quma/reset`），支持单并发 GPU 队列、客户端断连即时取消、localhost CORS 防护与完整参数校验。
- **Rust 零依赖启动器与逻辑推理包（`shell/crates/quma-launcher` → `quma.exe`，3.55 MiB + `bundles/`）**：
  - 新增 `probe` / `doctor` / `install` / `serve` 子命令：原生 Win32 DXGI 64 位 UMA 探测、物理内存与 NVMe 寻道检测、中英双语 BIOS 8G UMA 设置指南。
  - 现代 AMD Adrenalin 驱动自动复用 `System32` WHQL HIP 7 运行时（**0 MiB 运行时下载**）；旧版驱动或全新 Win11 自动下载并安全解压 GitHub Release 随附的 Fallback HIP Runtime ZIP 并通过 `--runtime-dir` 隔离加载。
  - 支持 ModelScope / Hugging Face 双镜像测速、分块 HTTP Range 断点续传与 SHA-256 内容寻址去重、端口冲突预检与 Win32 Job Object 托管清理。

### English

- **Pure Bare-Metal Engine DLL (`engine/quma_engine.dll`, 2.59 MiB)**:
  - Added versioned pure token-ID C ABI v1.0 (`engine/quma_capi.h`) with zero tokenizer/HTTP/JSON inside the engine; `build.bat` builds both 4-arch (`gfx1103` / `gfx1150` / `gfx1151` / `gfx1152`) `quma_engine.dll` and `quma-cli.exe`.
  - Hardened library mode: zero `std::exit()` / unhandled exceptions, UTF-8 Windows path support, lock-free `quma_engine_cancel()`, strict-extension multi-turn prefix reuse, and `QUMA_DEVICE_AUTO` (`-1`) iGPU selection.
  - Added `QUMA_ENGINE_FLAG_PREWARM_GRAPHS` startup `hipGraph` pre-warming, a 4-tier draft vocab graph cache (`draft_graphs[4][8]`) eliminating EN↔ZH recapture thrashing, and async commit overlap before bonus-token callbacks.
- **Zero-Dependency Rust Service Shell (`shell/crates/quma-server` → `quma-server.exe`, 3.43 MiB)**:
  - Implemented canonical Qwen4 `tiktoken.model` BPE tokenization and anti-injection segment chat encoding (bit-exact with `encoding_qwen4.py`).
  - Added rolling UTF-8 byte-buffer streaming detokenization (zero `\uFFFD` mojibake on split multi-byte CJK/emoji tokens), token-ID `<think>`/`</think>` (`reasoning_content`) and `<tool_call>` FSM, and minimal-lag stop-string holdback.
  - Exposed OpenAI-compatible HTTP/SSE endpoints (`/v1/chat/completions`, `/v1/models`, `/v1/models/:id`, `/health`, `/v1/quma/reset`) with single-flight GPU queuing, instant disconnect cancellation, localhost-scoped CORS, and strict input validation.
- **Zero-Dependency Rust Launcher & Logical Inference Bundles (`shell/crates/quma-launcher` → `quma.exe`, 3.55 MiB + `bundles/`)**:
  - Added `probe`, `doctor`, `install`, and `serve` subcommands with native Win32 DXGI 64-bit UMA detection, physical RAM & NVMe seek-penalty probing, and bilingual BIOS 8G UMA guidance.
  - Automatically uses `System32` WHQL HIP 7 on modern AMD Adrenalin drivers (**0 MiB runtime download**), or safely extracts and isolates the GitHub Release Fallback HIP Runtime ZIP via `--runtime-dir` on older drivers / virgin Windows 11.
  - Added ModelScope vs Hugging Face mirror speed racing, chunked HTTP Range resumable SHA-256 downloads into a content-addressed blob store, port-in-use prechecks, and Win32 Job Object child supervision.

## [0.1.0] - 2026-12-26

首次公开发布。

### 中文

- 项目定名为 Quma，首次开源，支持所有 RDNA 3 与 RDNA 3.5 APU。
- 支持 Qwen4-35B-A3B 的 `.quma` 权重，PLE 表从 Unsloth 的 engram GGUF 懒加载。
- DFlash2 投机解码：自适应候选树，草稿权重支持 `Q4_0` GGUF、`Q8_0` GGUF 与原生 BF16 `.safetensors`。
- 批量解码与逐 token 解码的结果逐位一致（`--verify-spec`）。
- 仓库只含推理引擎；权重转换器与基准测试脚本不在其中，权重另行发布。

### English

- First public release under the name Quma, supporting all RDNA 3 and RDNA 3.5 APUs.
- Runs Qwen4-35B-A3B `.quma` weights and lazily loads the PLE table from the Unsloth engram GGUF.
- DFlash2 speculative decoding with an adaptive candidate tree; drafter weights load from `Q4_0` GGUF, `Q8_0` GGUF, or native BF16 `.safetensors`.
- Batched and token-by-token decoding agree bit for bit (`--verify-spec`).
- The repository contains the inference engine only; the weight converter and benchmark scripts are not included, and weights are published separately.
