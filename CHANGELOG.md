# 更新日志 / Changelog

本文件记录 Quma 的版本发布与变更，格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)。

## [0.3.0] - 2027-01-02

面向四大核显架构（AMD `GFX11xx`、`GFX90C`、Intel `Xe2-LPG`、`Xe-LP`）的里程碑版本：全平台上新 **精确无损确定性树投机采样与重复惩罚（PR #17–#20）**、`GFX11xx` v2 权重与 `N=64` / INT8 WMMA / High-CU 优化（PR #7 / #11 / #12）、**Linux 原生 HIP 服务（PR #16）**、工具调用前缀缓存修复（PR #13）、`GFX90C` 138 核升级与 Windows 零 SDK 动态 HIP 后端（PR #6 / #8），以及 Intel `Xe2-LPG`（PR #10）与 `Xe-LP`（PR #15）零 SDK Windows Level Zero 引擎。

### 首次贡献者鸣谢 / New Contributors

- **@kamilikk**（PR #7）：针对 Radeon 780M（`gfx1103`）优化提示词投影与 4-token MoE 解包权重复用内核。
- **@CloverIris**（PR #6）：贡献 AMD `gfx90c`（Vega 8 / 5700U）零 SDK Windows 动态 `amdhip64.dll` 后端（`HipWinBackend`）。
- **@philippe-granet**（PR #13）：修复多参数工具调用重排导致 `quma-server` 前缀缓存失效的问题。
- **@lyongji**（PR #16）：贡献 AMD `GFX11xx` 原生 Linux HIP 推理构建脚本、OpenAI 兼容服务与 `--hip-conservative` 保守模式。

### 中文

- **全四平台精确无损确定性树投机采样、请求级重复惩罚与默认解锁采样（PR #17, #18, #19, #20）**：
  - **`gfx11` / `gfx90c` / `xe2` / `xelp` 四端数学严格对齐**：实现请求级生成惩罚（仅统计当前请求已生成 token，绝不惩罚提示词；统一执行顺序 `repetition_penalty` → `-presence_penalty` → `-frequency_penalty * cnt`）与精确无损确定性树投机采样（按路径增量施加惩罚并采用统一 SplitMix64 PRNG 采样），解除 `temperature > 0` 回退至纯 `N=1` 的限制；`--verify-spec` 在采样与惩罚开启下与纯 `N=1` 100% 逐 token 一致（`first_diff = -1`），默认纯贪心路径维持零开销。
  - **向后兼容 C ABI v1.1 与零溢出 GPU 采样核（PR #18）**：`QumaGenParams` 安全扩展至 64 字节（`0x00010001`，新增 `QUMA_CAP_SPEC_SAMPLING` / `QUMA_CAP_PENALTIES`，对 `struct_size == 48` 的 v1.0 调用方零越界兼容）；新增 4 个零溢出 GPU 惩罚与 Top-128 核（`gfx1103`/`gfx1150` `222/222` 内核 0 SGPR/VGPR spill）。
  - **Rust 服务壳层默认解锁采样与 Qwen4 官方默认参数**：`quma-server` / `quma serve` 默认开启无损树投机采样（保留 `--allow-sampling` 兼容空操作，新增 `--greedy-lock` 供确定性基准复现），支持 OpenAI `presence_penalty` / `frequency_penalty` / `repetition_penalty` 校验透传；客户端省略采样参数时自动套用 Qwen4 官方默认值（Thinking：`1.0 / 0.95 / 20 / pres=0.0`；Non-thinking：`0.7 / 0.80 / 20 / pres=1.5`；显式 `temperature=0` 仍走贪心）。
- **AMD `GFX11xx`（RDNA 3 / 3.5）性能大升级与 v2 权重双支持（PR #7, #11, #12）**：
  - **Radeon 780M 投影与 4-Token MoE 复用（PR #7，@kamilikk）**：16-token 块投影与单专家最多 4-token 解包权重复用，14 组端到端请求总耗时降低 **9.81%**、多场景提速最高 **+17.18%**。
  - **v2 权重（`VQ4D-S10 4+1` + `LM4_i8`）与 `N=64` 预填充（PR #11）**：在 `+0 B` 显存与权重体积下双支持新版 `VQ4D-S10` MoE（`L0.moe_dn` SQNR `+1.76 dB`）与 `LM4_i8` `lm_head`（`+1.22 dB`），100% 向后兼容 `v1 Base-5 + W4A8`；引入 `^0x88888888u` `sdot8`、`N=64` 分块 Prefill、0-Barrier Wave32 GDN、0-Atomic Router 与零空洞自适应 `N=1` Bypass，并附 `--strict-zero-spill` 审计脚本。
  - **High-CU 统一调度、零误差 INT8 WMMA Prefill 与 `inject_features` 图缓存（PR #12）**：按 `arch + wgp_count` 自动激活 `gfx1150 / gfx1151 / gfx1152 / gfx1100+` 高 CU 路径；新增 `N=64` Causal Prefill `hipGraph`、非阻塞异步 PLE 预取、零误差 RDNA 3 INT8 WMMA 预填充核、全 `gfx11` 泛化 4-token `VQ4D-S10` MoE 复用（含热专家缓存加载）及动态 `BYPASS_THRESH` EMA 校准。实测 Radeon 780M `3,603t` Prefill 达 **`276.81 tok/s`**（`+76%` vs `v0.2.3`），RX 7900 XT `2048t` Prefill 达 **`1,130.42 tok/s`**（`2.15×`）。
- **Linux 原生 `GFX11xx` HIP 支持与服务壳层工具调用修复（PR #13, #16）**：
  - **Linux 原生 HIP 引擎与 OpenAI 服务（PR #16，@lyongji）**：新增 `./build.sh` 一键编译 4 架构 `quma-cli` 与 `libquma_engine.so`（`mmap` + 多线程 `pread` 加载模型与 PLE），统一跨平台 `engine/quma_host.h` 与 `engine/quma_ple.h`；Linux 版 `quma-server` 通过 `dlopen` 加载引擎，并新增可选 `--hip-conservative` 保守模式（禁用图捕获/预热并设置单队列/禁用 SDMA 与 USERPTR），同时修复 `use_graph=false` 下 DFlash2 注入/草稿图的守卫逻辑。
  - **修复工具调用参数重排导致前缀缓存失效（PR #13，@philippe-granet）**：在生成序列化与历史重建两端严格保留顶层工具参数键序，避免多轮多参数工具调用触发全量重算（复现对话前缀复用由 `0` 恢复至 `8,063 / 8,935` tokens，Prefill 从 ~143s 降至 ~17s）。
- **AMD GCN 5.1 / Vega 8（`gfx90c`）138 核升级与 Windows 零 SDK 动态 HIP 后端（PR #6, #8）**：
  - **Windows 零 SDK 动态 `amdhip64.dll` 后端（PR #6，@CloverIris）**：新增 `HipWinBackend` 动态加载 `amdhip64_7.dll` / `amdhip64_6.dll` / `amdhip64.dll`，支持旧版 Adrenalin 驱动自动 COv5→COv4 回退、双堆分配与 `hipGraph` 捕获，并补齐多 Slab UMA 回退、WDDM `mem_info` 与 MSVC `/utf-8` 加固。
  - **138 核零溢出 HSACO 与统一 Medium 权重（PR #8）**：新增 `VQ4D-S8/S10`、`W4im` 与 `LM4_i8`，合并为统一 **`qwen4-35b-a3b-gfx90c-medium.quma`**（`10.38 GiB`，`PPL = 3.5395`）；引入 0-Barrier GDN、`PF64` 零增量显存 Prefill（`PF512 163.10 tok/s`、`PF2048 143.45 tok/s`）、2048 槽环形 KV（`W4G32 171 MiB`、`W8G32 294 MiB`，全链路 `<= 10.0 GiB`）与无偏 EMA `N=1` Bypass；Ryzen 7 5800H 实机 `78/78` 全量回归通过（`EN Code 55.78 tok/s`、`Algorithm 31.01 tok/s`、`ZH-Prose 23.85 tok/s`）。
- **新增 Intel `Xe2-LPG`（Lunar Lake / Arc 140V · 130V）零 SDK 依赖 Windows 原生 Level Zero 引擎（`engine/xe2/`，PR #10）**：
  - 单二进制 C++17 引擎（`engine\xe2\build.bat`），静态 PE 导入严格仅 `KERNEL32.dll`，动态加载 `System32\ze_loader.dll` 并按需懒加载 `OpenCL.dll`；159/159 核零溢出（`.ze_info v1.73`），集成 `N=64/128` XMX DPAS Prefill、`.qz4` v2 `P2-Deep14-Strict11`（`<= 11.00 GiB` 严格红线）与静态 `IN_ORDER` 命令列表。Arc 140V 实测全速 `SCR=0` Prefill `1,927t` **`579.1 tok/s`**、纯 `N=1` **`39.5–40.2 tok/s`**、英文代码 **`101.9–121.7 tok/s`**；同步新增 `bundles/manifests/qwen4-35b-a3b-xe2.json` 与 `catalog.json` Lunar Lake PCI ID。
- **新增 Intel Gen12.2 `Xe-LP`（UHD Graphics 770）零 SDK Windows 原生 Level Zero 引擎（`engine/xelp/`，PR #15）**：
  - 单文件 C++17 CLI（`engine\xelp\build.bat`），静态 PE 导入严格仅 `KERNEL32.dll`，隔离编译子进程懒加载 `OpenCL.dll` 消除常驻 IGC 内存；93/93 核零溢出（`.ze_info v1.58`），提供零 SLM 位运算 SIMD8 DP4A `.quma` v3 两档权重 `uhd-w4s`（`17.44 GiB`）与 `uhd-int3`（`13.69 GiB`）；i7-12700 / UHD 770 实测英文代码 **`43.70 tok/s`**（`4.40×` Vulkan0 / `1.85×` CPU 12T）、`2110t` Prefill **`110.3 tok/s`** / Spec **`40.09 tok/s`**，进程峰值内存仅 `17.19 GiB`（`uhd-int3` `13.44 GiB`）；同步新增 `qwen4-35b-a3b-xelp.json` 与 `qwen4-35b-a3b-xelp-int3.json`。
- **文档与社区**：在 `README.md` 与 `README.en.md` 新增「开发交流与反馈 / Community & Feedback」栏目（Quma 开发交流 QQ 群 `2151071903` 及二维码），同步更新全四架构硬件状态、版本文件表与贡献者鸣谢。

### English

- **Exact Lossless Deterministic-Tree Speculative Sampling, Request-Scoped Penalties & Default-Unlocked Sampling Across All 4 Backends (PR #17, #18, #19, #20)**:
  - **4-Platform Mathematical Parity (`gfx11`, `gfx90c`, `xe2`, `xelp`)**: Added request-scoped generated-token penalties (prompt tokens untouched; unified order `repetition_penalty` → `-presence_penalty` → `-frequency_penalty * cnt`) and exact lossless deterministic-tree speculative sampling (path-incremental penalties + unified SplitMix64 PRNG), removing the `temperature > 0` fallback to pure `N=1`. Verified 100% bit-exact (`--verify-spec first_diff = -1`) against pure `N=1` under the same seed while preserving the zero-overhead pure greedy fast path.
  - **Backward-Compatible C ABI v1.1 & Zero-Spill GPU Sampling Kernels (PR #18)**: Extended `QumaGenParams` from 48 to 64 bytes (`0x00010001`, adding `QUMA_CAP_SPEC_SAMPLING` and `QUMA_CAP_PENALTIES`) with strict backward compatibility for 48-byte v1.0 callers; added 4 zero-spill GPU penalty/Top-128 kernels (`222/222` kernels clean on `gfx1103` & `gfx1150`).
  - **Service Shell Unlocked by Default with Official Qwen4 Defaults**: `quma-server` and `quma serve` now unlock lossless speculative sampling by default (`--allow-sampling` retained as no-op; `--greedy-lock` added for deterministic benchmarks), expose OpenAI `presence_penalty` / `frequency_penalty` / `repetition_penalty`, and apply official Qwen4 Thinking (`1.0 / 0.95 / 20 / pres=0.0`) and Non-thinking (`0.7 / 0.80 / 20 / pres=1.5`) defaults when omitted (`temperature=0` stays strictly greedy).
- **AMD `GFX11xx` (RDNA 3 / 3.5) Throughput Upgrades & v2 Weight Dual Support (PR #7, #11, #12)**:
  - **Radeon 780M Prompt Projections & 4-Token MoE Reuse (PR #7, @kamilikk)**: 16-token prompt projections and up to 4-token unpacked MoE weight reuse cutting 14-pair E2E time by **9.81%** (up to **+17.18%** per-scenario decode gain).
  - **v2 Weights (`VQ4D-S10 4+1` + `LM4_i8`) & `N=64` Prefill (PR #11)**: Zero-overhead (`+0 B`) dual support for `VQ4D-S10` MoE (`+1.76 dB` SQNR) and `LM4_i8` `lm_head` (`+1.22 dB` SQNR) while staying 100% compatible with v1 Base-5/W4A8; adds `^0x88888888u` `sdot8`, `N=64` chunked prefill, 0-barrier Wave32 GDN, 0-atomic router, zero-hole adaptive `N=1` bypass, and `--strict-zero-spill` audit tooling.
  - **High-CU Unified Plan, Exact INT8 WMMA Prefill & DFlash2 Inject Graph (PR #12)**: Capability/WGP-driven `QumaGfx11Plan::for_device(arch, wgp_count)` for `gfx1150 / gfx1151 / gfx1152 / gfx1100+`, `N=64` causal prefill `hipGraph`, async PLE prefetch, exact INT8 WMMA prefill kernels, generalized 4-token `VQ4D-S10` MoE reuse with hot-expert cached loads, and dynamic EMA `BYPASS_THRESH` calibration (`3,603t` prefill **`276.81 tok/s`** on 780M; `2,048t` prefill **`1,130.42 tok/s`** on RX 7900 XT).
- **Native Linux `GFX11xx` HIP Support & Tool-Call Prefix-Cache Fix (PR #13, #16)**:
  - **Native Linux HIP Engine & OpenAI Server (PR #16, @lyongji)**: Added `./build.sh` building 4-arch `quma-cli` and `libquma_engine.so` (`mmap` + multi-threaded `pread` PLE), unified cross-platform `engine/quma_host.h` & `engine/quma_ple.h`, `dlopen` loading in Linux `quma-server` with optional `--hip-conservative` mode, and `use_graph` guards on DFlash2 inject/draft graphs.
  - **Preserved Tool-Call Argument Order (PR #13, @philippe-granet)**: Preserves top-level generated parameter ordering across tool-call serialization and prompt reconstruction, restoring prefix-cache reuse from `0` to `8,063 / 8,935` tokens (~143s → ~17s prefill).
- **AMD GCN 5.1 / Vega 8 (`gfx90c`) 138-Kernel Upgrade & Zero-SDK Windows Dynamic HIP Backend (PR #6, #8)**:
  - **Zero-SDK Windows Dynamic `amdhip64.dll` Backend (PR #6, @CloverIris)**: Added `HipWinBackend` loading `amdhip64_7.dll` / `amdhip64_6.dll` / `amdhip64.dll` with automatic COv5→COv4 fallback for older Adrenalin drivers, dual-heap allocation, `hipGraph` replay, multi-slab UMA fallback, and MSVC `/utf-8` hardening.
  - **138 Zero-Spill Kernels & Unified Medium Weight (PR #8)**: Added `VQ4D-S8/S10`, `W4im`, and `LM4_i8` unified into **`qwen4-35b-a3b-gfx90c-medium.quma`** (`10.38 GiB`, `PPL = 3.5395`), 0-barrier GDN, zero-overhead `PF64` prefill (`163.10 tok/s` `PF512`), 2048-slot circular KV (`W4G32 171 MiB`, `W8G32 294 MiB`, `<= 10.0 GiB` total), and unbiased EMA `N=1` bypass (`78/78` passing on Ryzen 7 5800H: `55.78 tok/s` EN code, `31.01 tok/s` Algorithm, `23.85 tok/s` ZH-Prose).
- **Added Zero-SDK Windows Native Level Zero Engine for Intel `Xe2-LPG` / Arc 140V (`engine/xe2/`, PR #10)**:
  - Single-binary C++17 CLI (`engine\xe2\build.bat`) linking strictly `KERNEL32.dll`, dynamically loading `System32\ze_loader.dll` + lazy `OpenCL.dll`; `159/159` zero-spill kernels (`.ze_info v1.73`), `N=64/128` XMX DPAS prefill, `.qz4` v2 `P2-Deep14-Strict11` (`<= 11.00 GiB`), and immutable `IN_ORDER` command lists (Arc 140V `SCR=0`: `579.1 tok/s` `1,927t` prefill, `39.5–40.2 tok/s` pure `N=1`, `101.9–121.7 tok/s` EN code); added `bundles/manifests/qwen4-35b-a3b-xe2.json` and Lunar Lake PCI IDs in `catalog.json`.
- **Added Zero-SDK Windows Native Level Zero Engine for Intel Gen12.2 `Xe-LP` / UHD Graphics 770 (`engine/xelp/`, PR #15)**:
  - Single-binary C++17 CLI (`engine\xelp\build.bat`) linking strictly `KERNEL32.dll` with isolated-child lazy `OpenCL.dll` compilation; `93/93` zero-spill kernels (`.ze_info v1.58`), zero-SLM bitwise SIMD8 DP4A `.quma` v3 `uhd-w4s` (`17.44 GiB`) and compact `uhd-int3` (`13.69 GiB`) weights (i7-12700 / UHD 770: `43.70 tok/s` EN code = `4.40×` Vulkan0 / `1.85×` CPU 12T, `110.3 tok/s` prefill / `40.09 tok/s` spec at `2110t`, `17.19 GiB` PeakWS / `13.44 GiB` compact); added `xelp` manifests and `catalog.json` entries.
- **Docs & Community**: Added bilingual "开发交流与反馈 / Community & Feedback" section featuring Quma Developer QQ Group `2151071903` + QR code, synced all 4-platform hardware/weight/CLI docs, and credited first-time contributors.

## [0.2.3] - 2026-12-29

合入 `gfx1150`（Radeon 890M）批量内存优化与共享校验版 PLE 读取器（PR #5），原生支持最高 **256K（`262144`）** 长上下文（修复 #4），并全面收口服务壳层用户参数（默认锁定 `temperature = 0` 保障 DFlash2 满血加速）。

### 中文

- **原生 256K 长上下文、DFlash2 环形 KV 与 GQA-8Q Split-KV FlashDecoding（修复 #4）**：
  - 将 `quma_engine.dll` 与 `quma-server` / `quma serve` 的 `ctx_len` 上限由 `32768` 放宽至 Qwen4 原生 **`262144`（256K）**（保持 C ABI v1.0 `0x00010000` 100% 兼容，默认 preset 仍锁定 `2048` 保护 16 GB 机型），并补齐清晰的 `QUMA_ERR_OUT_OF_MEMORY` 显存账单与建议 `--ctx` 提示。
  - DFlash2 5 层 SWA KV 升级为固定 `4096` 槽环形缓冲（`ctx > 2048` 时恒定仅占 **`20.0 MiB`**，128K 立省 `620 MiB`、256K 立省 `1.26 GiB`；`<= 2048` 保持 `10.1 MiB` 零增量），跨越 `pos > 2064` 回绕经实测 100% 逐位一致。
  - 10 层 Full-Attn 升级为 8-Q 共享 KV + `hipGraph` 安全 Split-KV FlashDecoding（复用前向期空闲 `d_logits` 实现零新增常驻显存，双架构 172 核零寄存器溢出），单层注意力在 `gfx1103` 上 `32K` 实测最高提速 **`19.7×`**，且与纯 B=1 / Tree-DFlash2 `--verify-spec` 100% 逐位一致。
- **合入 PR #5：`gfx1150`（Radeon 890M）单 token 算子融合优化与共享校验版 PLE 读取器**：
  - 合并 CLI/DLL 重复 PLE 代码至 `engine/quma_ple_win.h`，新增 `IQ4_NL` / `Q8_0` 识别、2D/4D 维度与类型/截断/越界校验及 UTF-8 路径支持。
  - 为 `gfx1150` 新增架构特化调度计划、B=1 算子融合与 4 步延迟 GDN 状态写回（并补齐 `NaN` 路由越界、`out_val` 判空、显式 FMA 舍入对齐与 Rust 测试环境变量边界修复）。
- **推理层用户参数收口与防踩坑（`quma-server.exe` & `quma.exe serve`）**：
  - 挂载 DFlash2 草稿模型时默认锁定 **`temperature = 0.0`**（自动忽略客户端默认发送的 `0.6/0.7/1.0`，杜绝静默退回纯 B=1 ~30 tok/s；开发者可通过 `--allow-sampling` 或 `--no-draft` 解锁采样），同时兼容 `top_k = -1` / `top_p = 0`。
  - `quma.exe serve` 新增 `--ctx <64..=262144>`、`--default-thinking <off|low|high|xhigh>`、`--allow-sampling`、`--request-timeout` 透传与启动前显存估算护栏；长上下文（`> 8K` / `>= 64K`）自动放宽请求超时避免 Prefill 触发 HTTP 504。
  - 修复 `reasoning_effort` 宽容映射（支持 `medium`/`none`/`minimal`/`max` 等主流客户端取值）、省略或 `-1` 的 `max_tokens` 自动用满剩余上下文、`GET /v1/models/:id` 大小写不敏感、`tool_choice: "none"` 跳过工具注入与畸形历史 `tool_calls` 降级保护；`/health`、启动横幅与 `quma_timings` 补齐 `greedy_locked` / `spec_mode` / `estimated_vram_gib` 可观测性。

### English

- **Native 256K Context, Circular DFlash2 SWA KV & GQA-8Q Split-KV FlashDecoding (Fixes #4)**:
  - Raised `ctx_len` ceiling from `32768` to Qwen4's native **`262144` (256K)** across `quma_engine.dll`, `quma-server`, and `quma serve` (100% C ABI v1.0 `0x00010000` compatible; default preset stays `2048` for 16 GB systems), with actionable `QUMA_ERR_OUT_OF_MEMORY` diagnostics and suggested `--ctx`.
  - Converted DFlash2's 5-layer SWA KV cache into a fixed `4096`-slot ring buffer (**`20.0 MiB`** constant for `ctx > 2048`, saving `620 MiB` at 128K and `1.26 GiB` at 256K; unchanged `10.1 MiB` for `<= 2048`), verified 100% bit-exact across wrap-around (`pos > 2064`).
  - Upgraded the 10 full-attention layers to GQA-8Q shared-KV + `hipGraph`-safe Split-KV FlashDecoding (zero added persistent scratch by reusing idle `d_logits`, 172/172 kernels zero-spill on `gfx1103` & `gfx1150`), delivering up to **`19.7×`** single-layer speedup at `32K` on `gfx1103` with 100% bit-exact `--verify-spec` parity.
- **Merged PR #5: `gfx1150` (Radeon 890M) B=1 Kernel Fusion & Shared Validated PLE Reader**:
  - Unified CLI/DLL PLE loading in `engine/quma_ple_win.h` with `IQ4_NL` + `Q8_0` support, 2D/4D shape/dtype/truncation validation, and UTF-8 paths.
  - Added `gfx1150`-specialized dispatch, B=1 operator fusion, and 4-step deferred GDN state writeback (hardened with `NaN`-safe router dedup, `out_val` null guard, explicit FMA rounding parity, and safe `QUMA_TEST_WEIGHTS` test guards).
- **Hardened User-Facing Inference Parameters (`quma-server.exe` & `quma.exe serve`)**:
  - Locked **`temperature = 0.0` by default** when a DFlash2 drafter is loaded so OpenAI clients sending default `0.6/0.7/1.0` never silently fall back to pure B=1 (~30 tok/s); unlock stochastic sampling explicitly via `--allow-sampling` or `--no-draft`. Normalized `top_k <= 0` (including `-1`).
  - Added `--ctx`, `--default-thinking`, `--allow-sampling`, and `--request-timeout` pass-through plus pre-launch VRAM guardrail to `quma.exe serve`, and auto-scaled request timeouts for `ctx > 8192` (`1800s`) / `>= 65536` (`unlimited`).
  - Added case-insensitive OpenAI `reasoning_effort` aliases (`medium`/`none`/`minimal`/`max`), full `remaining_ctx` default when `max_tokens` is omitted or `-1`, case-insensitive `GET /v1/models/:id`, `tool_choice: "none"` handling, graceful degradation for truncated historical `tool_calls` JSON, and enriched `/health`, startup banner, and `quma_timings` (`greedy_locked`, `spec_mode`, `estimated_vram_gib`).

## [0.2.2] - 2026-12-29

修复 Windows 启动器与目录中的 AMD Hawk Point 核显识别问题（Issue #1）与大内存低 UMA 机型误拦截问题（Issue #2）。

### 中文

- **扩展 AMD RDNA 3 / 3.5 核显 PCI ID 列表并新增名称回退识别（修复 #1）**：
  - 依据 AMD 官方 Adrenalin 驱动 INF 补充收录 `0x1900`（Hawk Point / Ryzen 8040H/HS 如 8845H、Ryzen 200 Radeon 780M/760M，`gfx1103`）与 `0x1901`（Hawk Point 2 Radeon 740M，`gfx1103`），并将尚未编译进引擎胖二进制的 `0x1902`（Krackan Point 2e，`gfx1153`）安全归类为 `coming_soon`。
  - 针对尚未收录的 OEM/刷新版 AMD `0x1002` PCI ID 新增显卡名称回退匹配（大小写不敏感、词边界匹配 `780M/760M/740M/890M/880M/860M/840M/8065S/8060S/8050S/8040S`，排除 `RX` / `PRO Wxxxx` / `Instinct` / `FirePro` 独显，并在 `probe` 中附带提示信息）。
  - 修复 `quma.exe probe`、`quma --version` 与下载器 User-Agent 中残留的 `v0.1.0` 硬编码版本号，统一绑定至 Cargo 工作区版本 `0.2.2`；同时将 `manifest.json` 中 `fallback_archive.sha256` 正式接入下载校验。
- **GPU 显存预检改按可用总显存 `>= 11 GiB` 判定（修复 #2）**：
  - `quma.exe`（`probe` / `doctor` / `install` / `serve`）与 `bundles/catalog.json` 改按 WDDM 合并可用显存（`DedicatedVideoMemory + SharedSystemMemory >= 11.0 GiB`，即 `11,811,160,064 B`）判定就绪，不再硬性要求 BIOS 专用 UMA `>= 8 GiB`。
  - 24 GB / 32 GB 及以上内存机型即使保持 Auto / 512M / 4G UMA（如 32G/4G 合并 `17.81 GiB`、32G/512M 合并 `16.06 GiB`）均可直接放行；16 GB 内存机型在 8G UMA（合并 `11.74 GiB`）下通过，而在 4G / 6G UMA（`9.74` / `10.74 GiB`）下仍安全拦截并给出双语 BIOS 8G UMA 调整指引。
  - 纯引擎 `quma_engine.dll`（C ABI v1.0）与 `v0.2.1` Linux `engine/gfx90c/` 保持零破坏兼容，无需重编引擎。

### English

- **Expanded AMD RDNA 3 / 3.5 PCI ID Table & Adapter-Name Fallback (Fixes #1)**:
  - Added Adrenalin INF-verified PCI IDs `0x1900` (Hawk Point / Ryzen 8040H/HS e.g. 8845H, Ryzen 200 Radeon 780M/760M, `gfx1103`) and `0x1901` (Hawk Point 2 Radeon 740M, `gfx1103`), while safely marking `0x1902` (Krackan Point 2e, `gfx1153`, not yet in the engine fat binary) as `coming_soon`.
  - Added a resilient adapter-description fallback for unlisted OEM/refresh `0x1002` SKUs (word-bounded case-insensitive match for `780M/760M/740M/890M/880M/860M/840M/8065S/8060S/8050S/8040S`, excluding discrete `RX`, `PRO Wxxxx`, `Instinct`, and `FirePro` GPUs, with an informational `probe` note).
  - Fixed stale `v0.1.0` strings in `quma.exe probe`, `quma --version`, and HTTP User-Agent by wiring `CARGO_PKG_VERSION` (`0.2.2`); also wired `fallback_archive.sha256` from `manifest.json` into the launcher downloader.
- **Combined GPU Memory Gate `>= 11 GiB` Instead of Hard 8 GiB UMA (Fixes #2)**:
  - Updated `quma.exe` (`probe` / `doctor` / `install` / `serve`), `bundles/catalog.json`, and `bundles/manifests/qwen4-35b-a3b-gfx11.json` to gate on WDDM combined GPU-accessible memory (`DedicatedVideoMemory + SharedSystemMemory >= 11.0 GiB` = `11,811,160,064 B`).
  - 24 GB / 32 GB+ RAM machines now pass out of the box even with Auto / 512M / 4G UMA (e.g., 32G/4G = `17.81 GiB`, 32G/512M = `16.06 GiB`), while 16 GB RAM machines still pass at 8G UMA (`11.74 GiB`) and stay safely blocked at 4G/6G UMA (`9.74`/`10.74 GiB`) with bilingual BIOS guidance.
  - Pure engine `quma_engine.dll` (C ABI v1.0) and `v0.2.1` Linux `engine/gfx90c/` remain untouched and fully compatible.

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
