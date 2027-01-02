# Quma-Xe2 (Intel Xe2-LPG / Arc 140V)

Zero-dependency, driver-level C++17 / Level Zero / OpenCL 3.0 inference engine for **Qwen4-35B-A3B** (30L Gated DeltaNet + 10L QSA Full Attention + 40L 256-expert MoE + 80x Hyper-Connections + L=1 Dilated PLE) + **5L DFlash2 Adaptive Tree Speculative Decoding**, engineered specifically for **Intel Core Ultra 200V / Arc 140V & 130V (Xe2-LPG, Lunar Lake)** under a strict **`<= 11.00 GiB`** GPU memory budget (`10.58 GiB` explicit + driver overhead).

## Architecture Highlights

- **Zero External GPU SDKs (`KERNEL32.dll` ONLY)**: Single-binary C++17 executable linking strictly `kernel32.lib` (MSVC `/W4 /WX`) or `-lkernel32` (MinGW `-Wall -Wextra -Werror`). Dynamically resolves Windows `System32\ze_loader.dll` (Level Zero) and lazily loads `OpenCL.dll` (Intel IGC) solely on native ZEBin disk-cache misses.
- **Dual-GRF Native ZEBin Pipeline + `.ze_info` v1.73 Zero-Spill Gate (`159/159` `0 B` spill)**:
  - `mod_128grf` (`106/106` kernels, `8` HW threads/XVE, `0 B` spill, `0 B` private memory): DP4A, GDN, GQA decode/verify, HC, PLE, DFlash2, Split-K `NT=8`, `VQ4D-S10` decode/verify & DN prefill, `P2-2` `LM4_i8` `v3_m32_slm32` `lm_head`, and all legacy Base-5 MoE kernels (strictly excluded from `256-GRF`).
  - `mod_256grf` (`53/53` kernels, `4` HW threads/XVE, `0 B` spill, `0 B` private memory): high-register `NT=8/16` XMX DPAS, `N=64/128` native Xe2 `intel_sub_group_i8_i4_matrix_mad_k32` prefill (`^ 0x88888888u` load-time signed nibble conversion), XMX FP16 DPAS FlashAttention-2 (`xe2_gqa_flash_prefill_dpas`, `11,456 B` SLM, 4 WGs/Xe2-Core), `M=16` batched MoE prefill, and `0` Base-5 kernels.
- **`.qz4` v2 (`P2-Deep14-Strict11`) Precision & Speedup** (100% backward-compatible with `.qz4` v1 `P1`):
  - Dense 40L (`dtype=11`): `W4imA8` imatrix-weighted LS fed directly into Xe2 `i8_i4` XMX DPAS (up to `9.18 TOPS` prefill).
  - `lm_head` (`dtype=23`): `LM4_i8` (`22.11 dB` vs `20.85 dB` W4A8), accelerated via `v3_m32_slm32` (`2 KiB` dual 32-bit SLM, branch-free `g`-loop, `mod_128grf`): `4.49 -> 2.88 ms` (`99.4 GB/s`, `1.56x`, `SCR=0` cold-pool) and unpreempted live kernel X-Ray `4.59 -> 3.02 ms` (`N=8` verify) / `1.76 -> 1.20 ms` (`cl_draft[A=7]`, observed under `SCR=1` vs `P2-1` `SCR=0`).
  - MoE GU `L0..25` (`dtype=24`): `VQ4D-S8` 16-lane Xe2 SoA (`9.99 dB` vs `9.37 dB` 4A).
  - MoE GU `L26..39` & MoE DN `L0..39` (`dtype=25`): `VQ4D-S10` 16-lane Xe2 SoA Option A `4+1` zero-cross-word packing (`12.80-12.81 dB`, `+3.45 dB` deep GU / `+1.76 dB` DN, and **`1.42x` faster MoE DN** than Base-5).
- **Static Immutable Level Zero Graph Replay**: Pre-recorded closed `IN_ORDER` (`0x8`) command lists (`cl_decode1`, `cl_decode1_df2`, `cl_verify[1..8]`, `cl_commit`, `cl_draft[1..7]`, plus immutable `cl_prefill_full` for `N=64/128` prefill with double-buffered overlapped CPU `tok_embd` + NVMe QD=16 PLE prefetch) + `512 B` pinned USM Host `Xe2StepMeta` + `19.2 MHz` hardware X-Ray timestamps.
- **Lossless Tree Speculative Decoding + Exact Sampling & Penalties**: Heavy-Light DFS zero-snapshot GDN tree recurrence, circular `SWA=2048` clobber-free DFlash2 KV ring, overlapped Win32 `OVERLAPPED` NVMe QD=16 PLE prefetch, unbiased low-acceptance `N=1` bypass (`cl_decode1_df2`), and exact deterministic-tree speculative sampling (`--temp`, `--top-p`, `--top-k`, `--presence-penalty`, `--frequency-penalty`, `--repeat-penalty`, `--seed`) with on-demand single-node `d_logits[cur]` host reads (zero OpenCL kernel changes, `159/159` `0 B` spill preserved, zero overhead on `--temp 0` greedy fast path).
- **Pure 7-Bit ASCII + Native UTF-8 Windows CLI**: Custom `KERNEL32.dll`-only `GetCommandLineW()` -> UTF-8 argument parser (no `SHELL32.dll`) handles multilingual prompts cleanly on non-UTF-8 Windows locales.

## Build (Zero External GPU SDKs)

### Quick Build Script
```cmd
engine\xe2\build.bat
```
Outputs `engine\xe2\build\quma_xe2.exe` (auto-detects MSVC `cl.exe` via `vswhere.exe` or falls back to MinGW-w64 `g++.exe`; `quma_xe2.exe` automatically locates `..\kernels`).

### Manual MSVC 2022 (`x64 Native Tools Command Prompt`)
```cmd
cd engine\xe2
cl /nologo /std:c++17 /O2 /MT /EHsc /W4 /WX /D_CRT_SECURE_NO_WARNINGS /Isrc src\main.cpp kernel32.lib /Fe:build\quma_xe2.exe
dumpbin /dependents build\quma_xe2.exe
```
Static PE import table must list **`KERNEL32.dll` ONLY**.

### Manual MinGW-w64 GCC (`g++`)
```bash
cd engine/xe2
g++ -std=c++17 -O2 -Wall -Wextra -Werror -Isrc src/main.cpp -o build/quma_xe2.exe -lkernel32
```

## Pre-Quantized Weights

Pre-quantized **`P2-Deep14-Strict11`** weights (`qwen4-35b-a3b-xe2-p2-deep14.quma`, `11,811,757,056 B` = `11.00 GiB`) and shared assets (DFlash2 `Q8_0`, PLE `IQ4_NL`, `tiktoken.model`) are published on both Quma weight mirrors (see `bundles/manifests/qwen4-35b-a3b-xe2.json` for verified SHA-256 checksums):

- ModelScope: `https://www.modelscope.cn/models/ZenonChen/Quma` (`Qwen4-35B-A3B-xe2/qwen4-35b-a3b-xe2-p2-deep14.quma`)
- Hugging Face: `https://huggingface.co/TurmpC/Quma` (`Qwen4-35B-A3B-xe2/qwen4-35b-a3b-xe2-p2-deep14.quma`)

### Offline Conversion (BF16 -> `.qz4` v2 `P2-Deep14-Strict11`)

Pure Python + NumPy standalone converter (zero GPU required, uses `tools/gaussian_codebooks.json`):
```bash
python engine/xe2/tools/convert_bf16_to_qz4_p2.py \
    --bf16-dir <path_to_qwen4_bf16> \
    --imatrix <path_to_imatrix_npz> \
    --codebooks engine/xe2/tools/gaussian_codebooks.json \
    --out qwen4-35b-a3b-xe2-p2-deep14.quma \
    --preset p2-deep14 --threads 8
```
(Legacy `.qz4` v1 `P1` converter is retained at `tools/convert_bf16_to_qz4.py`, and standalone `.ze_info` v1.73 spill auditing is provided by `tools/audit_xe2_resources.py`.)

## Memory Budget (`<= 11.00 GiB` Strict Budget)

Measured live on Intel Core Ultra 7 258V (32 GB LPDDR5X-8533) + Intel Arc 140V (`0x8086:0x64A0`, `ctx=4096`, `--prefill-chunk 128`, `qwen4-35b-a3b-xe2-p2-deep14.quma` + `IQ4_NL` PLE + `Q8_0` DFlash2):

| Component | `P2-Deep14` GPU VRAM | Host / NVMe |
| :--- | ---: | :--- |
| Target `.qz4` v2 Weights (`W4imA8` + `LM4_i8` + `VQ4D-S8/S10`) | `10.0532 GiB` | CPU `MapViewOfFile` `tok_embd` `0.9473 GiB` |
| Target State (`30L GDN SSM+Conv` + `L1 PLE` + `10L QSA KV @ ctx=4096`) | `0.1398 GiB` | -- |
| Target Scratch Arena (`N=128` prefill + `N=8` verify) | `0.0951 GiB` | -- |
| DFlash2 5L Drafter (`W8A8_Xe2` + `SWA=2048` KV + Scratch) | `0.2878 GiB` | CPU `MapViewOfFile` Selector (`0 B` VRAM) |
| L=1 Dilated PLE Table (`IQ4_NL` GGUF, overlapped NVMe QD=16) | `0.0000 GiB` | Direct overlapped NVMe reads |
| **Total Explicit GPU VRAM (`N=1` / `+ DFlash2 Q8_0`)** | **`10.2881 / 10.5759 GiB`** | **`10.9759 GiB <= 11.00 GiB` incl. `+0.40 GiB` driver** |

Active minimum free OS RAM during full-context execution on 32 GB Lunar Lake: **`9.04-10.32 GiB`** (vs `7.48-11.36 GiB` active free OS RAM under `llama.cpp b13801` Vulkan).

## Usage

```cmd
REM 1. Built-in synthetic self-gates (P1 & P2, < 1.5 GiB VRAM, no real weights needed)
engine\xe2\build\quma_xe2.exe --synthetic-gate
engine\xe2\build\quma_xe2.exe --synthetic-gate --synthetic-p2

REM 2. Real-model bit-exact determinism & speculative parity gates (greedy & sampling)
engine\xe2\build\quma_xe2.exe -m qwen4-35b-a3b-xe2-p2-deep14.quma --ple Qwen4-35B-A3B-engram-IQ4_NL.gguf_file --draft dflash-Qwen4-35B-A3B-Q8_0.gguf --tokenizer tiktoken.model --debug-det --verify-spec -n 64
engine\xe2\build\quma_xe2.exe -m qwen4-35b-a3b-xe2-p2-deep14.quma --ple Qwen4-35B-A3B-engram-IQ4_NL.gguf_file --draft dflash-Qwen4-35B-A3B-Q8_0.gguf --tokenizer tiktoken.model --verify-spec --temp 0.7 --top-p 0.80 --top-k 20 --presence-penalty 1.5 --seed 42 -n 64

REM 3. Single-prompt chat generation (ctx=4096, N=128 XMX prefill, adaptive DFlash2 tree)
REM    Qwen4 Thinking preset     : --temp 1.0 --top-p 0.95 --top-k 20 --presence-penalty 0.0
REM    Qwen4 Non-Thinking preset : --no-think --temp 0.7 --top-p 0.80 --top-k 20 --presence-penalty 1.5
engine\xe2\build\quma_xe2.exe -m qwen4-35b-a3b-xe2-p2-deep14.quma --ple Qwen4-35B-A3B-engram-IQ4_NL.gguf_file --draft dflash-Qwen4-35B-A3B-Q8_0.gguf --tokenizer tiktoken.model --ctx 4096 --prefill-chunk 128 --chat --temp 1.0 --top-p 0.95 --top-k 20 -p "Write an O(1) LRUCache in Python." -n 512

REM 4. Pure N=1 decode (no drafter) or 19.2 MHz hardware X-Ray profiling
engine\xe2\build\quma_xe2.exe -m qwen4-35b-a3b-xe2-p2-deep14.quma --ple Qwen4-35B-A3B-engram-IQ4_NL.gguf_file --tokenizer tiktoken.model --no-spec --xray -n 128
```

Locked defaults (all overridable via CLI flags):
`--prefill-chunk 128 --out-sk 2 --shexp-gu-sk 4 --shexp-dn-sk 2 --hc-down-sk 8 --sk-128grf --tree-temp 1.0 --cache-dir .\xe2_cache` (adaptive tree budget + low-acc `N=1` bypass ON; disable via `--no-adapt`). First launch compiles via `OpenCL.dll` IGC and caches `.zebin` into `--cache-dir`; subsequent launches load ZEBin directly via `ze_loader.dll` without touching `OpenCL.dll`.

## Verified Intel Arc 140V Benchmarks (`32.0.101.9261`, `ctx=4096`, `IQ4_NL` PLE ON)

All measurements are strictly serial on Intel Core Ultra 7 258V / Arc 140V (`32 GB LPDDR5X-8533`). Full-throttle (`SCR=0`) and matched-state (`SCR=1` / OLED screensaver active across both compared engines) runs are explicitly labeled below. Correctness gates passed live on real weights at `SCR=0`: **`159/159` `0 B` spill**, **`7/7 0.000e+00`** `BATCH == SEQ` (`--debug-det`), **`64/64 first_diff = -1`** (`--verify-spec`).

### Prefill (`--prefill-chunk 128`, XMX `i8_i4` + FP16 DPAS FlashAttention-2 + `M=16` MoE)

| Prompt Length | `llama.cpp b13801` Vulkan (`UD-IQ1_S/M`, matched `SCR=1`) | Legacy `Quma-Xe2` (`N=16`, `SCR=1`) | `Quma-Xe2` `P1` (`c=128`) | **`Quma-Xe2` `P2-Deep14` (`c=128`, `SCR=0`)** | Lift vs `llama.cpp` Vk / Legacy `N=16` |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **`508` tokens** | `215.8 tok/s` | `183.8 tok/s` | **`532.1 tok/s`** (`SCR=1`) | -- | **`2.46x`** / **`2.90x`** (matched `SCR=1`) |
| **`1,927` tokens** | `320.5 tok/s` | `178.0 tok/s` | `560.2` (`SCR=1`) / `557.2` (`SCR=0`) | **`579.1 tok/s`** | **`1.75x`** (matched `SCR=1`) / **`3.15x`** vs `N=16` |
| **`3,819` tokens** | -- | `167.7 tok/s` | `408.4` (`SCR=1`) / `501.9` (`SCR=0`) | **`526.6 tok/s`** | **`2.44x`** (`SCR=1`) / **`+4.9%`** `P2` vs `P1` (`SCR=0`) |

### Decode & DFlash2 Speculative Decoding (`Q8_0` Drafter, Bit-Exact `--verify-spec`)

| Task | `llama.cpp b13801` Vulkan (`UD-IQ1_S/M`, `SCR=1`) | `Quma-Xe2` Pure `N=1` | `Quma-Xe2` `P1` + DF2 `Q8_0` | **`Quma-Xe2` `P2-Deep14` + DF2 `Q8_0`** | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Pure `N=1` Decode** | `24.3-25.2 tok/s` (`11.3` CPU 8T) | `36.8-37.9` (`SCR=1`) / **`39.5-40.2`** (`SCR=0`) | -- | -- | **`1.51x`** vs Vk / `3.35x` vs CPU (matched `SCR=1`) |
| **EN Code (`LRUCache`)** | `37.0-44.4 tok/s` (FAIL `O(1)`) | `36.8` (`SCR=1`) / `39.6-40.2` (`SCR=0`) | `109.5` (`SCR=1`) / `121.7` (`SCR=0`) | **`101.9 tok/s`** (`SCR=0`, **PASS `O(1)`**) | `2.46x` length-matched / `2.96x` raw (`SCR=1`); `P2` upgrades to true `O(1)` `OrderedDict` |
| **Algorithm (`LIS`)** | `10.1 tok/s` (FAIL) | `37.9` (`SCR=1`) | **`64.3 tok/s`** (`SCR=1`) | exact LIS **PASS** | **`6.39x`** vs `llama.cpp` Vk (matched `SCR=1`) |
| **ZH Tech Q&A** | `13.1 tok/s` | `37.9` (`SCR=1`) | **`51.5 tok/s`** (`SCR=1`) | **`+16.2%` speed / `+45.7%` acc** vs `P1` (matched `SCR=1` A/B) | **`3.93x`** vs `llama.cpp` Vk (matched `SCR=1`) |
| **`P2-2` `LM4_i8` `lm_head`** | -- | -- | `2.85 ms` (`i8_i4`, `SCR=0` cold-pool) | **`2.88 ms` (`99.4 GB/s`, `SCR=0` cold-pool)** / **`3.02 ms`** live `N=8` (`SCR=1` unpreempted) | Cold-pool `4.49 -> 2.88 ms` (`SCR=0`); live unpreempted kernel X-Ray (`SCR=1`) vs `P2-1` (`SCR=0`): `4.59 -> 3.02 ms` (`N=8`), `1.76 -> 1.20 ms` (`cl_draft[A=7]`) |

## Layout

- `build.bat` -- Zero-SDK Windows MSVC / MinGW-w64 build script (`build\quma_xe2.exe`).
- `src/xe2_runtime.h` -- Pure-`LoadLibrary` Level Zero + lazy OpenCL IGC JIT + `.ze_info` v1.73 0-spill parser + VRAM tracker.
- `src/quma_xe2_types.h` -- Shared `Xe2StepMeta` (`512 B`), `.qz4` v1/v2 header (`QZEN4V1\0`), quantized weight/state/scratch descriptors.
- `src/quma_xe2_loader.h` -- `.qz4` v1/v2 loader, load-time transposes, overlapped NVMe QD=16 PLE reader, DFlash2 GGUF/BF16 loader.
- `src/quma_xe2_tree.h` -- Heavy-Light DFS bytecode emitter, CPU `MapViewOfFile` selector, calibrated tree builder, adaptive budget + low-acc `N=1` bypass.
- `src/quma_xe2_sampling.h` -- Deterministic SplitMix64 PRNG, per-request penalty state (`rep_pen` -> `-presence` -> `-frequency * cnt`), host logits sampler, and on-demand exact deterministic-tree speculative sampling walk.
- `src/quma_xe2_tokenizer.h` -- Standalone Tiktoken + GGUF tokenizer & Qwen4 chat template.
- `src/quma_xe2_engine.h` -- Full 40L + 5L DFlash2 static command-list orchestrator, `N=64/128` prefill pipeline, & `--synthetic-gate`/`--synthetic-p2`/`--debug-det`/`--verify-spec` suites.
- `src/main.cpp` -- Pure-`KERNEL32.dll` UTF-8 Windows CLI entry point.
- `tests/test_xe2_sampling.cpp` -- Standalone C++17 host unit tests for penalty math, path-incremental tree penalties, multi-branch tree + bypass vs `N=1` parity (`first_diff = -1`), and Monte Carlo distribution unbiasedness.
- `kernels/xe2_k_{dense,moe,gdn,gqa,misc,dflash2}.cl` -- Hand-tuned OpenCL 3.0 Xe2 kernels (`106` `128-GRF` + `53` `256-GRF` = `159/159` `0 B` spill).
- `tools/convert_bf16_to_qz4_p2.py` & `tools/gaussian_codebooks.json` -- Standalone BF16 -> `.qz4` v2 (`P2-Deep14-Strict11`) quantizer & Gaussian VQ4D codebooks.
- `tools/convert_bf16_to_qz4.py` -- Legacy BF16 -> `.qz4` v1 (`P1`) quantizer.
- `tools/audit_xe2_resources.py` -- Standalone `.ze_info` v1.73 binary spill/GRF/SLM auditor.
