# Quma-XeLP (Intel Gen12.2 Xe-LP / UHD Graphics 770)

Zero-dependency, driver-level C++17 / Level Zero / OpenCL 3.0 inference engine for **Qwen4-35B-A3B** (30L Gated DeltaNet + 10L QSA Full Attention + 40L 256-expert MoE + 80x Hyper-Connections + L=1 Dilated PLE) + **5L DFlash2 Adaptive Tree Speculative Decoding**, engineered from first principles for **Intel Gen12.2 Xe-LP integrated GPUs (UHD Graphics 770, 32 EU, fixed 128-GRF x 32 B, zero XMX/DPAS)**.

## Architecture Highlights

- **Zero External GPU SDKs (`KERNEL32.dll` ONLY)**: Single-binary C++17 executable linking strictly `kernel32.lib` (MSVC `/W4 /WX`) or `-lkernel32` (MinGW `-Wall -Wextra -Werror`). Dynamically resolves Windows `System32\ze_loader.dll` (Level Zero) and lazily loads `OpenCL.dll` (Intel IGC) in an isolated JIT child process solely on native ZEBin cache misses, keeping steady-state inference free of IGC compiler RSS.
- **Fixed 128-GRF Native ZEBin Pipeline + `.ze_info` v1.58 Zero-Spill Gate (`93/93` `0 B` spill)**:
  - Gen12.2 Xe-LP has **no 256-GRF mode, no XMX/DPAS, and no `2d_block_read`**, leaving only `4 KiB` register file per thread (`128 x 32 B`).
  - All `93/93` kernels across 6 OpenCL 3.0 modules are compiled into a single `mod_128grf` native ZEBin and fail-closed audited on load: **`0 B` spill, `0 B` private memory, `GRF <= 128`, `SLM <= 16384 B`, `DPAS = 0`**.
- **Native Zero-SLM Pure-Bitwise SIMD8 DP4A `.quma` v3 Formats** (selected from a 16-format BF16 SQNR + 27-kernel `1.60 GiB` cold-pool arena on UHD 770, `42.27 GB/s` DRAM ceiling):
  - **Why not SLM LUTs (`VQ4D` / `LM4`) or FP16 dequant on UHD 770?** On 32-EU Xe-LP, SLM LUT lookups throttle `NT=8` bandwidth to `18.6-25.2 GB/s` (`44%-60%`), while FP16 dequant collapses to `4.3-9.1 GB/s` under `0.768 TFLOPS` FP32/FP16 saturation.
  - **Dense & `lm_head` (`dtype=33`, `QUMA_UHD_W4_SYM_G32`, `4.50 bpw`)**: Symmetric 16-level `{-15,-13,...,+15}` with IMatrix-weighted LS (`19.6-22.4 dB` H-SQNR), unpacked purely in registers (`| 0x08080808u`) directly into hardware DP4A (`cl_khr_integer_dot_product`), hitting **`39.99 GB/s` (`94.6%` ceiling)** at `NT=1` and **`44.10 GB/s`** (L3-assisted) on `lm_head`.
  - **MoE Champion (`dtype=32`, `QUMA_UHD_W4_SYM_G256`, `4.0625 bpw`, `uhd-w4s`, `17.44 GiB`)**: FWHT-256 rotated symmetric 4-bit SoA with 3-op bitwise signed unpack (`0xF0F0F0F0u`), **`19.66 dB`** real BF16 SQNR, **`40.71 GB/s` (`96.3%`)** at `NT=1`, **`39.10 GB/s` (`92.5%`)** at `NT=8`, fused `gate+up` activation reuse (`xelp_moe_gu_w4sym256_dedup_opt`), and `2xM` 128-row/WG down-projection (`xelp_moe_dn_w4sym256_dedup_m16`).
  - **MoE Compact (`dtype=31`, `QUMA_UHD_INT3_2P1_G256`, `3.0625 bpw`, `uhd-int3`, `13.69 GiB`)**: Zero-SLM 3-bit `2+1` split-plane DP4A (`14.21 dB`, `40.86 GB/s` at `NT=1`, saves `3.75 GiB` RAM/VRAM).
- **Static Immutable Level Zero Graph Replay + Zero-`MapViewOfFile` I/O**:
  - Pre-recorded closed `IN_ORDER` (`0x8`) command lists (`cl_verify[1..8]`, `cl_decode1_df2`, `cl_draft[1..7]`, `cl_commit`, `cl_gdn_flush`) with single-fence dual-list commit+draft submission, PR #5 4-step deferred GDN rank-1 writeback (`+0 B` VRAM), 8-tok SLM-tiled online-softmax GQA Split-KV (supporting `--ctx` up to `32768`), and `19.2 MHz` hardware X-Ray timestamps.
  - Strict zero-`MapViewOfFile` host I/O: Win32 `OVERLAPPED` `QD=16` asynchronous `ReadFile` for the `10.73 GiB` `IQ4_NL` PLE table and `tok_embd` keeps non-VRAM host RSS at **`~182-190 MiB`** (total peak working set **`17.19 GiB`** for `uhd-w4s`, **`13.44 GiB`** for `uhd-int3`).
- **Lossless Tree Speculative Decoding + Dynamic Ratio-Calibrated Bypass + Exact Sampling & Penalties**:
  - Calibrated DFlash2 candidate tree (`N=8`) with Heavy-Light DFS zero-snapshot GDN recurrence, circular `SWA=2048` clobber-free DFlash2 KV ring, runtime `ema_spec_ms / ema_b1_ms` dynamic `N=1` bypass (`cl_decode1_df2`) eliminating low-entropy negative speedup, plus request-scoped penalties (`--presence-penalty`, `--frequency-penalty`, `--repeat-penalty`) and exact deterministic-tree speculative sampling (`--temp`, `--top-p`, `--top-k`, `--seed`) achieving 100% bit-exact parity (`--verify-spec first_diff = -1`) with pure `N=1` decoding at zero overhead in greedy mode.

## Build (Zero External GPU SDKs)

### Quick Build Script
```cmd
engine\xelp\build.bat
```
Outputs `engine\xelp\build\quma_xelp.exe` (auto-detects MSVC `cl.exe` via `vswhere.exe` or falls back to MinGW-w64 `g++.exe`; `quma_xelp.exe` automatically discovers `..\kernels`).

### Manual MSVC 2022 (`x64 Native Tools Command Prompt`)
```cmd
cd engine\xelp
cl /nologo /std:c++17 /O2 /MT /EHsc /W4 /WX /D_CRT_SECURE_NO_WARNINGS /Isrc src\main.cpp kernel32.lib /Fe:build\quma_xelp.exe
dumpbin /dependents build\quma_xelp.exe
```
`dumpbin /dependents` must report **`KERNEL32.dll` ONLY**.

## Usage

```cmd
REM 1. Compile & audit all 93 kernels to native ZEBin cache (0 B spill gate)
engine\xelp\build\quma_xelp.exe --compile-only

REM 2. Run 40L + 5L DFlash2 synthetic determinism & PR #5 deferred GDN gate (no model files required)
engine\xelp\build\quma_xelp.exe --synthetic-gate

REM 3. Standard inference with DFlash2 tree speculative decoding + IQ4_NL PLE
engine\xelp\build\quma_xelp.exe ^
  -m qwen4-35b-a3b-uhd770-w4s.quma ^
  --ple Qwen4-35B-A3B-engram-IQ4_NL.gguf_file ^
  --draft dflash-Qwen4-35B-A3B-Q8_0.gguf ^
  --tokenizer tiktoken.model ^
  --chat --no-think -n 256 -p "Write a clean O(1) Python LRUCache class."

REM 4. Bit-exactness verification (Speculative Tree vs pure N=1 golden, first_diff = -1)
engine\xelp\build\quma_xelp.exe ^
  -m qwen4-35b-a3b-uhd770-w4s.quma ^
  --ple Qwen4-35B-A3B-engram-IQ4_NL.gguf_file ^
  --draft dflash-Qwen4-35B-A3B-Q8_0.gguf ^
  --tokenizer tiktoken.model --verify-spec -n 128

REM 5. Long-context (8K/32K) + 128-tok prefill chunk + L0 hardware X-Ray profiling
engine\xelp\build\quma_xelp.exe ^
  -m qwen4-35b-a3b-uhd770-w4s.quma ^
  --ple Qwen4-35B-A3B-engram-IQ4_NL.gguf_file ^
  --draft dflash-Qwen4-35B-A3B-Q8_0.gguf ^
  --tokenizer tiktoken.model --ctx 8192 --prefill-chunk 128 --xray -n 128

REM 6. Sampling with penalties + exact deterministic-tree speculative sampling (100% --verify-spec parity!)
engine\xelp\build\quma_xelp.exe ^
  -m qwen4-35b-a3b-uhd770-w4s.quma ^
  --ple Qwen4-35B-A3B-engram-IQ4_NL.gguf_file ^
  --draft dflash-Qwen4-35B-A3B-Q8_0.gguf ^
  --tokenizer tiktoken.model --temp 0.7 --top-p 0.80 --top-k 20 --presence-penalty 1.5 --seed 42 -n 256
```

Locked defaults (all overridable via CLI flags):
`--ctx 4096 --prefill-chunk 64 --out-sk 2 --shexp-gu-sk 4 --shexp-dn-sk 2 --hc-down-sk 8 --tree-temp 1.0 --cache-dir .\xelp_cache` (PR #5 deferred GDN, MoE `W4_SYM_G256` fused GU + `2xM` DN, adaptive tree budget, and dynamic `N=1` bypass ON by default). First launch compiles via isolated `OpenCL.dll` IGC child process and caches `.zebin` into `--cache-dir`; subsequent launches load ZEBin directly via `ze_loader.dll`.

### Converting Official BF16 Weights to `.quma` v3

```bash
# Champion 4-bit zero-SLM preset (17.44 GiB, recommended for >= 24/32 GiB RAM)
python engine/xelp/tools/convert_bf16_to_quma_uhd770.py \
  --bf16-dir /path/to/Qwen4-35B-A3B-bf16 \
  --imatrix /path/to/qwen4_imatrix.gguf \
  --preset uhd-w4s \
  --out qwen4-35b-a3b-uhd770-w4s.quma

# Compact 3-bit zero-SLM preset (13.69 GiB)
python engine/xelp/tools/convert_bf16_to_quma_uhd770.py \
  --bf16-dir /path/to/Qwen4-35B-A3B-bf16 \
  --imatrix /path/to/qwen4_imatrix.gguf \
  --preset uhd-int3 \
  --out qwen4-35b-a3b-uhd770-int3.quma
```

## Verified Intel UHD Graphics 770 Benchmarks (i7-12700, 64 GiB DDR4-3200, `IQ4_NL` PLE ON)

All measurements are strictly serial single-process runs on **Intel Core i7-12700 / UHD Graphics 770** (`PCI 0x8086:0x4680`, 32 EU, Windows 11 x64, `42.27 GB/s` cold-pool ceiling). Co-installed discrete GPU remained strictly idle (`0 %, 0 MiB`) across all runs. All models (`Quma-XeLP` `uhd-w4s` / `uhd-int3` and `llama.cpp b13852` `Q4_K_S` `18.75 GiB`) were quantized from the exact same official `Qwen/Qwen4-35B-A3B` BF16 checkpoint, IMatrix, `IQ4_NL` PLE, and DFlash2 drafter.

Correctness gates passed live on real weights: **`93/93` `0 B` spill**, **`--synthetic-gate` (`GATE-A..F`, incl. PR #5 10-step deferred GDN) `0.000e+00`**, **`--debug-det` `0.000e+00`**, **`p5_boundary_2040 --verify-spec` `64/64 first_diff = -1`** (across `pos 2047->2048` Split-KV & SWA boundary), **`--repeat-penalty 1.05 --verify-spec` `64/64 first_diff = -1`**, and **`--ctx 8192` `41.91 tok/s (acc=7.11)`**.

### End-to-End Comparison vs Same-Source `llama.cpp b13852` (`ctx=4096`, greedy, `--no-think`)

| Workload | `llama.cpp b13852` Vulkan0 iGPU (`N=1` / `DF2 n=3`) | `llama.cpp b13852` CPU 12T (`N=1` / `DF2 n=3`) | `Quma-XeLP` `uhd-w4s` Pure `N=1` | **`Quma-XeLP` `uhd-w4s` + DF2 Tree (`N=8`)** | Lift vs `llama.cpp` Vulkan0 / CPU 12T |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **EN Code `LRUCache`** | PF `18.8/19.6` · DEC `6.50 / 9.94` | PF `95.4/79.4` · DEC `15.26 / 23.59` | PF **`101.2`** · DEC **`17.29`** | PF **`100.4`** · DEC **`43.70`** (`38.10` @768t, `acc=6.10`) | **`4.40x` iGPU** / **`1.85x` CPU 12T** |
| **Algorithm `LIS`** | PF `13.6/13.5` · DEC `6.54 / 8.57` | PF `90.6/75.4` · DEC `15.39 / 20.44` | PF `99.3` · DEC `16.75` | PF **`102.2`** · DEC **`27.55`** (`acc=3.56`) | **`3.21x` iGPU** / **`1.35x` CPU 12T** |
| **ZH Prose (Low-Entropy)** | PF `8.2/8.6` · DEC `6.29 / 4.17` (`-33.7%`!) | PF `80.9/65.9` · DEC `15.82 / 10.73` (`-32.2%`!) | PF `93.1` · DEC `16.62` | PF **`94.0`** · DEC **`16.63`** (Bypass active, `0%` loss) | **`3.99x` iGPU** / **`1.55x` CPU 12T** |
| **Long Context `2110t` (`c=128`, 3/3 needles)** | PF `43.5/41.9` · DEC `5.49 / 9.28` | PF `80.4/69.6` · DEC `14.28 / 23.55` | PF `99.7` · DEC `16.37` | PF **`110.3`** · DEC **`40.09`** (`acc=6.80`; `41.91` @8K) | **`4.32x` iGPU** / **`1.70x` CPU 12T** |
| **Peak Working Set (`PeakWS`)** | `30.29 / 30.97 GiB` | `35.96 / 36.42 GiB` | **`16.87 GiB`** | **`17.19 GiB`** (`uhd-int3`: **`13.44 GiB`**) | **`-44.5%` vs Vk0** / **`-52.8%` vs CPU** |

### L0 Hardware X-Ray Utilization (`uhd-w4s`, `42.27 GB/s` DRAM / `0.768 TFLOPS` FP32 Ceiling)

| Stage | Total GPU Time | Key Operator Utilization |
| :--- | ---: | :--- |
| **Decode `N=1` (40L + Head)** | **`56.64 ms`** (`17.29 tok/s`) | `GDN qkvz 40.11 GB/s (94.9%)`, `MoE DN 38.19 GB/s (90.3%)`, `lm_head 44.10 GB/s (104.3% L3)`, PR #5 deferred GDN |
| **Spec Verify `N=8` (40L + Head)** | **`117.60 ms`** | `GQA 8-tok attn 1.86 ms (-18.8%)`, `MoE GU 26.70 ms`, `MoE DN 13.37 ms` |
| **Prefill `chunk=128` (40L)** | **`1072.13 ms`** (`110.3 tok/s` E2E) | `GDN rec 0.70 / 0.768 TFLOPS (91.1% FP32)`, `DP4A 1.01 TOPS`, `MoE DN 39.07 GB/s (92.4% DRAM)`, `FA2 15.0 ms (1.2%)` |

## Layout

- `build.bat` -- Zero-SDK Windows MSVC / MinGW-w64 build script (`build\quma_xelp.exe`).
- `src/xelp_runtime.h` -- Pure-`LoadLibrary` Level Zero + isolated-child lazy OpenCL IGC JIT + `.ze_info` v1.58 zero-spill parser + VRAM tracker.
- `src/quma_xelp_types.h` -- Shared `XeLpStepMeta`, `.quma` v3 / v2 header (`QZEN4V1\0`), quantized weight/state/scratch descriptors.
- `src/quma_xelp_loader.h` -- `.quma` streaming loader (`<= 32 MiB` staging, zero `MapViewOfFile`), load-time transposes, Win32 `OVERLAPPED` `QD=16` PLE reader, DFlash2 BF16/GGUF loader.
- `src/quma_xelp_tree.h` -- Heavy-Light DFS bytecode emitter, calibrated tree builder, PR #12 dynamic ratio-calibrated `N=1` bypass, Issue #14 request-scoped penalties & exact deterministic-tree speculative sampler.
- `tests/test_xelp_sampling.cpp` -- Standalone C++17 host unit tests for penalty math, path-incremental penalties, multi-branch tree + bypass bit-exact parity vs pure `N=1`, and Monte Carlo unbiasedness.
- `src/quma_xelp_tokenizer.h` -- Standalone Tiktoken + GGUF tokenizer & Qwen4 anti-injection chat template.
- `src/quma_xelp_engine.h` -- Full 40L + 5L DFlash2 static command-list orchestrator, PR #5 4-step deferred GDN state machine, `N=16/64/128` prefill pipeline, & `--synthetic-gate` / `--debug-det` / `--verify-spec` suites.
- `src/main.cpp` -- Pure-`KERNEL32.dll` UTF-8 Windows CLI entry point.
- `kernels/xelp_k_{dense,moe,gdn,gqa,misc,dflash2}.cl` -- Hand-tuned OpenCL 3.0 Gen12.2 Xe-LP kernels (`93/93` `0 B` spill, fixed `128-GRF`, zero DPAS).
- `tools/convert_bf16_to_quma_uhd770.py` -- Standalone NumPy-only BF16 -> `.quma` v3 streaming converter (`uhd-w4s`, `uhd-int3`, `uhd-2b3b`, `uhd-3b4b`).
- `tools/audit_xelp_resources.py` -- Standalone `.ze_info` v1.58 binary spill/GRF/SLM/DPAS auditor.
