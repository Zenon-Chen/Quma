# 更新日志 / Changelog

本文件记录 Quma 的版本发布与变更，格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)。

## [Unreleased]

### 中文

- **新增 Intel Gen12.2 Xe-LP（UHD Graphics 770）零 SDK Windows 原生 Level Zero 推理引擎（`engine/xelp/`）**：
  - 单文件纯 C++17 可执行程序（`engine\xelp\build.bat`，支持 MSVC `/W4 /WX` 与 MinGW-w64），`dumpbin /dependents` 严格仅静态依赖 `KERNEL32.dll`；动态加载 `System32\ze_loader.dll`，并在 ZEBin 缓存未命中时通过隔离编译子进程懒加载 `OpenCL.dll`，零 oneAPI SDK 依赖、零 IGC 常驻内存。
  - 针对 Gen12.2 固定 `128-GRF × 32 B`、无 XMX/DPAS 的微架构硬限，打造 93 个零溢出 OpenCL 3.0 内核（`.ze_info v1.58` 强门禁 `0 B spill / 0 B priv / GRF <= 128 / SLM <= 16 KiB / DPAS = 0`）及原生零 SLM 纯位运算 SIMD8 DP4A `.quma` v3 格式：`uhd-w4s`（`W4_SYM_G256` MoE + `W4_SYM_G32` Dense/`lm_head`，`17.44 GiB`）与紧凑版 `uhd-int3`（`INT3_2P1_G256`，`13.69 GiB`），附带纯 NumPy 流式转换器 `convert_bf16_to_quma_uhd770.py`。
  - 集成 18 条静态不可变 `IN_ORDER` Level Zero 命令列、PR #5 4 步延迟 GDN 秩一写回（`+0 B` 显存）、融合 `gate+up` / `2xM` 128 行 MoE 内核、8-tok 瓦片在线 Softmax GQA Split-KV（`--ctx` 最高 `32768`）、零 `MapViewOfFile` `QD=16 OVERLAPPED` PLE 异步直读、PR #12 动态比值自校准 `N=1` Bypass，以及 Issue #14 防复读惩罚与无损 SpecInfer 残差拒绝采样（`--verify-spec` 全量逐位一致）。
  - 实测（i7-12700 / UHD Graphics 770 32 EU / 64 GB DDR4-3200，Qwen4-35B-A3B，同源对比 `llama.cpp b13852`）：英文代码 **`43.70 tok/s`**（`4.40×` 同卡 Vulkan0 / `1.85×` CPU 12T）、`2110 tok` 长上下文 Prefill **`110.3 tok/s`** / Spec **`40.09 tok/s`**（`--ctx 8192` 下 `41.91 tok/s`）、纯 `N=1` **`17.29 tok/s`**，进程峰值内存仅 **`17.19 GiB`**（`uhd-int3` 仅 **`13.44 GiB`**），较 `llama.cpp` 节省 `44.5%–52.8%`。
  - 同步新增权重清单 `bundles/manifests/qwen4-35b-a3b-xelp.json` 与 `qwen4-35b-a3b-xelp-int3.json`，并更新 `bundles/catalog.json`、`README.md` 与 `README.en.md`；既有 AMD `GFX11xx` / `GFX90C` 引擎与 Rust 壳层零改动。
- **大幅升级 AMD GCN 5.1 / Vega 8（`gfx90c`）推理引擎（`engine/gfx90c/`，138 核零溢出）**：
  - **统一 Medium 权重与三大新量化算法（`VQ4D-S8/S10` + `W4im` + `LM4_i8`）**：新增 4D 球面向量量化 MoE 格式 `VQ4D-S8`（256 码本 / 2.0 bpw）与 `VQ4D-S10`（1024 码本 / 2.5 bpw），配合 LDS `ds_read_b64` 码本查找与 OLS 方差补偿校准（默认 `--vq4d-vp 1.050,1.022`），MoE `GU`/`DN` 实测耗时分别降低 **`-26.6%`** / **`-18.4%`**；新增 `W4im` 与 `LM4_i8`（`1 KiB` LDS LUT），统一单文件 **`qwen4-35b-a3b-gfx90c-medium.quma`**（`10.38 GiB`），`eval_corpus.txt`（526t，`IQ4_NL` PLE）实测 **`PPL = 3.5395`**，`N=6` 单步 `1-Sync E2E` 降至 **`59.92 ms`**（`+9.3%`）。
  - **3 阶段 0-Barrier GDN 状态递推与 `PF64` 零增量显存批量 Prefill**：重写 GDN 门控与状态递推内核，`gdn_rec_seq` 耗时降低 **`-14.0%`**；新增 64-token 批量 Prefill 通道（`--prefill-chunk 64`，复用 `d_logits` 实现 **`+0.0 MiB`** 显存开销），`PF512` 实测 **`163.10 tok/s`**、`PF2048` **`143.45 tok/s`**（相对 `PF8` 提速 `1.60–1.71×`），`HIER16` 归约实现与 `SEQ(N=1)` **`0.000000e+00`** 逐位一致。
  - **DFlash2 无偏 EMA 0-Hole Batch=1 旁路与 2048 环形 KV 缓存**：自动跳过低接受率草稿并零空洞切换回纯 Batch=1（`ZH-Prose 23.85 tok/s`，**`+18.4%`**）；5 层 SWA KV 升级为固定 `2048` 槽环形缓冲，VRAM 占用立省 `10 MiB`（`W4G32` `171 MiB`，`W8G32` `294 MiB` 并与 Medium 同框压入 `<= 10.0 GiB`），跨越 `2048` 回绕 `--verify-spec` 全程 `first_diff=-1`。
  - **138 核零溢出 HSACO 与全量实机验证**：内嵌 `include/quma_kernels_hsaco.h` 升级至 **138 核**（`46` 核心 + `92` GEMV/MoE；`0` 寄存器溢出、`0` scratch、`0` 原子操作），新增 `--prefill-chunk`、`--no-dflash-bypass`、`--dflash-bypass-thresh`、`--vq4d-vp`、`--debug-pf64` 参数；Ryzen 7 5800H 实机 `78/78` 全量回归通过（`EN Code` **`55.78 tok/s`**、`Algorithm` **`31.01 tok/s`**、`ZH-Prose` **`23.85 tok/s`**、`ZH-OpenQA` **`22.31 tok/s`**）。
- **新增 Intel `Xe2-LPG`（Lunar Lake / Arc 140V · 130V）零 SDK 依赖 Windows 原生 Level Zero 推理引擎（`engine/xe2/`）**：
  - 单二进制 C++17 引擎（`engine\xe2\build.bat`），静态 PE 导入**仅 `KERNEL32.dll`**（MSVC `/W4 /WX` 与 MinGW-w64 `-Wall -Wextra -Werror` 零警告通过），运行时动态加载 Windows `System32\ze_loader.dll`（Level Zero），仅在原生 ZEBin 缓存未命中时惰性加载 `OpenCL.dll`（Intel IGC），彻底告别 oneAPI / SYCL / OpenCL SDK。
  - 双 GRF 原生 ZEBin 管线与内置 `.ze_info` v1.73 零溢出审计护栏：**`159/159` 内核 `0 B` 寄存器溢出、`0 B` 私有内存**（`mod_128grf` `106/106` + `mod_256grf` `53/53`，`0` 个 Base-5 内核落入 `256-GRF`）；采用 16+1+3 静态不可变闭合 `IN_ORDER`（`0x8`）命令列表、512 B 锁定 USM Host 元数据与 `19.2 MHz` 硬件 X-Ray 时间戳。
  - **高吞吐 `N=64/128` 分块 Prefill 管线**：引入原生 Xe2 `intel_sub_group_i8_i4_matrix_mad_k32`（加载期 `^ 0x88888888u` 零重排转码，峰值 `9.18 TOPS`）、XMX FP16 DPAS FlashAttention-2（`xe2_gqa_flash_prefill_dpas`，`11,456 B` SLM / 4 WG/核）、`M=16` 批处理 MoE Prefill 与双缓冲重叠 CPU `tok_embd` + NVMe QD=16 PLE 预取，Prefill 较旧 `N=16` 提速 **`2.90×–3.15×`**。
  - **`P2-Deep14-Strict11`（`.qz4` v2）精度与速度双重升级（100% 兼容 `.qz4` v1）**：稠密层 `W4imA8` + `LM4_i8` `lm_head`（`P2-2` `v3_m32_slm32` 将全速 `SCR=0` 冷池 `N=8` 由 `4.49 ms` 降至 **`2.88 ms` / `99.4 GB/s`**；未抢占内核 X-Ray 在 `SCR=1` 下实测对比 `P2-1` `SCR=0`：`N=8` Verify `4.59 → 3.02 ms`、`cl_draft[A=7]` `1.76 → 1.20 ms`）+ `VQ4D-S8`（MoE GU `L0..25`）+ `VQ4D-S10` 16-lane SoA Option A `4+1`（MoE GU `L26..39` & DN `L0..39`，MoE DN 较 Base-5 提速 **`1.42×`**）。全量显式显存 **`10.58 GiB`**（含驱动 `10.98 GiB <= 11.00 GiB` 严格红线），`--debug-det` `7/7 0.000e+00` 与 `--verify-spec` `64/64` 逐位一致。
  - 新增 `bundles/manifests/qwen4-35b-a3b-xe2.json`、更新 `bundles/catalog.json`（登记 Lunar Lake PCI ID `0x64A0`/`0x64B0`/`0x6420`），并附离线转换器（`tools/convert_bf16_to_qz4_p2.py`、`tools/gaussian_codebooks.json`、`tools/convert_bf16_to_qz4.py`）与 `.ze_info` 审计工具（`tools/audit_xe2_resources.py`）；既有 AMD `GFX11xx`、`GFX90C` 与 `shell/` 代码保持零改动。
  - 实测（Core Ultra 7 258V / Arc 140V / 32 GB LPDDR5X-8533 / Windows 11 `32.0.101.9261`，`ctx=4096`，`IQ4_NL` PLE ON）：全速 `SCR=0` 下 Prefill `1,927t` **`579.1 tok/s`**、`3,819t` **`526.6 tok/s`**、纯 `N=1` **`39.5–40.2 tok/s`**、英文代码 **`101.9 tok/s`**（`P2` 真 `O(1)` `OrderedDict` PASS）/ `121.7 tok/s`（`P1`）；同条件 `SCR=1` 对照 `llama.cpp b13801` Vulkan：Prefill `508t` **`532.1 tok/s`**（`2.46×`）、`1,927t` **`560.2 tok/s`**（`1.75×`）、纯 `N=1` `36.8–37.9 tok/s`（`1.51×`）、英文代码 `109.5 tok/s`（`2.46×` 等长 / `2.96×` 原始）、算法 **`64.3 tok/s`**（`6.39×`）、中文问答 **`51.5 tok/s`**（`3.93×`，`P2` 同条件 `SCR=1` A/B 较 `P1` 提速 `+16.2%` / 接受率 `+45.7%`）。

### English

- **Added Zero-SDK Windows Native Level Zero Engine for Intel Gen12.2 Xe-LP / UHD Graphics 770 (`engine/xelp/`)**:
  - Single-binary C++17 CLI (`engine\xelp\build.bat`, MSVC `/W4 /WX` & MinGW-w64) linking strictly `KERNEL32.dll`; dynamically loads `System32\ze_loader.dll` and isolates lazy `OpenCL.dll` IGC compilation in a child process on ZEBin cache miss (zero oneAPI SDK, zero steady-state IGC RSS).
  - Purpose-built for Gen12.2's fixed `128-GRF x 32 B` and zero-XMX/DPAS constraints: 93/93 OpenCL 3.0 kernels fail-closed audited via `.ze_info v1.58` (`0 B spill / 0 B priv / GRF <= 128 / SLM <= 16 KiB / DPAS = 0`) and native zero-SLM bitwise SIMD8 DP4A `.quma` v3 formats (`uhd-w4s` `17.44 GiB` and compact `uhd-int3` `13.69 GiB`) with a NumPy-only streaming converter (`convert_bf16_to_quma_uhd770.py`).
  - Features static immutable `IN_ORDER` Level Zero command lists, PR #5 4-step deferred GDN writeback (`+0 B` VRAM), fused `gate+up` & `2xM` MoE kernels, 8-tok online-softmax GQA Split-KV (up to `--ctx 32768`), zero-`MapViewOfFile` `QD=16 OVERLAPPED` PLE reads, PR #12 dynamic ratio-calibrated `N=1` bypass, and Issue #14 anti-repeat penalty + lossless SpecInfer rejection sampling (100% bit-exact under `--verify-spec`).
  - Verified on i7-12700 / UHD Graphics 770 (32 EU, 64 GB DDR4-3200, Qwen4-35B-A3B vs same-source `llama.cpp b13852`): **`43.70 tok/s`** EN code (`4.40x` Vulkan0 iGPU / `1.85x` CPU 12T), **`110.3 tok/s`** prefill & **`40.09 tok/s`** spec at `2110t` (`41.91 tok/s` at 8K), **`17.29 tok/s`** pure `N=1`, and **`17.19 GiB`** PeakWS (`13.44 GiB` for `uhd-int3`, `-44.5%` to `-52.8%` RAM vs `llama.cpp`).
  - Added `bundles/manifests/qwen4-35b-a3b-xelp.json`, `qwen4-35b-a3b-xelp-int3.json`, and `bundles/catalog.json` entries; all existing AMD `GFX11xx` / `GFX90C` engine and Rust shell files remain untouched.
- **Major AMD GCN 5.1 / Vega 8 (`gfx90c`) Engine Upgrade (`engine/gfx90c/`, 138 Zero-Spill Kernels)**:
  - **Unified Medium Weight & New Quantization Formats (`VQ4D-S8/S10` + `W4im` + `LM4_i8`)**: Added 4D spherical VQ MoE formats `VQ4D-S8` (2.0 bpw) and `VQ4D-S10` (2.5 bpw) with LDS `ds_read_b64` codebook lookup and calibrated OLS variance compensation (`--vq4d-vp 1.050,1.022`), cutting MoE `GU`/`DN` latency by **`-26.6%`** / **`-18.4%`**; added `W4im` dense and `LM4_i8` `lm_head` quantization, unifying into **`qwen4-35b-a3b-gfx90c-medium.quma`** (`10.38 GiB`, **`PPL = 3.5395`**, `59.92 ms` `N=6` `1-Sync E2E`, `+9.3%`).
  - **3-Stage Zero-Barrier GDN Recurrence & Zero-Overhead `PF64` Batch Prefill**: Rebuilt GDN recurrence (`-14.0%` `gdn_rec_seq`); added 64-token batch prefill (`--prefill-chunk 64`, **`+0.0 MiB`** VRAM via idle `d_logits` aliasing) achieving **`163.10 tok/s`** (`PF512`) and **`143.45 tok/s`** (`PF2048`, `1.60–1.71×` vs `PF8`) with **`0.000000e+00`** bit-exact parity via `HIER16`.
  - **DFlash2 Unbiased EMA Zero-Hole Batch=1 Bypass & 2048-Slot Circular KV Ring**: Auto-bypasses drafting on low-acceptance stretches (`ZH-Prose 23.85 tok/s`, **`+18.4%`**); converted 5-layer SWA KV into a fixed `2048`-slot ring saving `10 MiB` VRAM (`W4G32` `171 MiB`, `W8G32` `294 MiB`, both fitting `<= 10.0 GiB` with Medium), verified `first_diff=-1` past wrap-around.
  - **138-Kernel Zero-Spill HSACO & Full Silicon Validation**: Expanded embedded `include/quma_kernels_hsaco.h` to **138 zero-spill kernels** (`46` core + `92` GEMV/MoE; `0` spills, `0` scratch, `0` atomics), added `--prefill-chunk`, `--no-dflash-bypass`, `--dflash-bypass-thresh`, `--vq4d-vp`, and `--debug-pf64` CLI flags; passed `78/78` live tests on Ryzen 7 5800H (`EN Code` **`55.78 tok/s`**, `Algorithm` **`31.01 tok/s`**, `ZH-Prose` **`23.85 tok/s`**, `ZH-OpenQA` **`22.31 tok/s`**).
- **Added Zero-SDK Windows Native Level Zero Bare-Metal Engine for Intel `Xe2-LPG` / Lunar Lake Arc 140V (`engine/xe2/`)**:
  - Single-binary C++17 engine (`engine\xe2\build.bat`) with **static PE imports restricted strictly to `KERNEL32.dll`** (zero warnings under MSVC `/W4 /WX` and MinGW-w64 `-Wall -Wextra -Werror`); dynamically loads Windows `System32\ze_loader.dll` (Level Zero) and lazily loads `OpenCL.dll` (Intel IGC) only on native ZEBin cache misses — zero Intel oneAPI / SYCL / OpenCL SDK required.
  - Dual-GRF native ZEBin pipeline with built-in `.ze_info` v1.73 zero-spill gate: **`159/159` kernels at `0 B` register spill and `0 B` private memory** (`106/106` `mod_128grf` + `53/53` `mod_256grf`, zero Base-5 kernels in `256-GRF`), driven by 16+1+3 pre-recorded immutable `IN_ORDER` (`0x8`) command lists, 512 B pinned USM Host metadata, and `19.2 MHz` hardware X-Ray timestamps.
  - **High-Throughput `N=64/128` Chunked Prefill Pipeline**: Native Xe2 `intel_sub_group_i8_i4_matrix_mad_k32` (`^ 0x88888888u` zero-repack load-time conversion, up to `9.18 TOPS`), XMX FP16 DPAS FlashAttention-2 (`xe2_gqa_flash_prefill_dpas`, `11,456 B` SLM / 4 WGs per core), batched `M=16` MoE prefill, and overlapped double-buffered CPU `tok_embd` + NVMe QD=16 PLE prefetch (`2.90×–3.15×` prefill lift over legacy `N=16`).
  - **`P2-Deep14-Strict11` (`.qz4` v2) Quality & Throughput Upgrade (100% `.qz4` v1 backward-compatible)**: `W4imA8` dense + `LM4_i8` `lm_head` (`P2-2` `v3_m32_slm32` cuts `SCR=0` cold-pool `N=8` from `4.49 ms` to **`2.88 ms` / `99.4 GB/s`**, with unpreempted live kernel X-Ray under `SCR=1` vs `P2-1` `SCR=0` confirming `N=8` Verify `4.59 → 3.02 ms` and `cl_draft[A=7]` `1.76 → 1.20 ms`) + `VQ4D-S8` (MoE GU `L0..25`) + `VQ4D-S10` 16-lane SoA Option A `4+1` (MoE GU `L26..39` & DN `L0..39`, **`1.42×` faster MoE DN** than Base-5). Explicit GPU allocation **`10.58 GiB`** (`10.98 GiB <= 11.00 GiB` strict incl. driver overhead), bit-exact under `--debug-det` (`7/7 0.000e+00`) and `--verify-spec` (`64/64`).
  - Added `bundles/manifests/qwen4-35b-a3b-xe2.json`, updated `bundles/catalog.json` (Lunar Lake PCI IDs `0x64A0`/`0x64B0`/`0x6420`), and bundled offline converters (`tools/convert_bf16_to_qz4_p2.py`, `tools/gaussian_codebooks.json`, `tools/convert_bf16_to_qz4.py`) and `.ze_info` auditor (`tools/audit_xe2_resources.py`); existing AMD `GFX11xx`, `GFX90C`, and `shell/` files remain untouched.
  - Benchmarks (Core Ultra 7 258V / Arc 140V / 32 GB LPDDR5X-8533 / Windows 11 `32.0.101.9261`, `ctx=4096`, `IQ4_NL` PLE ON): full-throttle `SCR=0` Prefill `1,927t` **`579.1 tok/s`**, `3,819t` **`526.6 tok/s`**, pure `N=1` **`39.5–40.2 tok/s`**, EN Code **`101.9 tok/s`** (`P2` true `O(1)` `OrderedDict` PASS) / `121.7 tok/s` (`P1`); matched `SCR=1` vs `llama.cpp b13801` Vulkan: Prefill `508t` **`532.1 tok/s`** (`2.46×`), `1,927t` **`560.2 tok/s`** (`1.75×`), pure `N=1` `36.8–37.9 tok/s` (`1.51×`), EN Code `109.5 tok/s` (`2.46×` length-matched / `2.96×` raw), Algorithm **`64.3 tok/s`** (`6.39×`), Chinese Q&A **`51.5 tok/s`** (`3.93×`, `P2` `+16.2%` speed / `+45.7%` acc over `P1` in matched `SCR=1` A/B).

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
