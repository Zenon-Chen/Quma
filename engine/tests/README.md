# Qwen4 on GFX11

## Phoenix (gfx1103)

Full 16-token prompt tiles use a single projection with 128 threads for wide matrices and 64 for the output projection. Intermediate tiles can reuse graph slot 16. Shorter tiles use the generic projection. Phoenix uses the two-wave Base5 down projection and striped vocabulary scan described below. Its Gate/Up path expands a packed byte into four two-bit selectors with two masked multiplies. No model repacking is required.

For batches of three or more tokens, Phoenix reuses each unpacked Gate/Up and Base5 Down weight across up to four tokens routed to the same expert. Each expert's final group uses the exact remaining width. Batches of one or two tokens keep the previous kernels.

Run the plan test with --offload-arch=gfx1103 to exercise the Phoenix device code. It checks every packed byte, compares the Phoenix plan with the generic dispatch, and also exercises the Strix Point plan.

Build `engine/tests/test_moe_reuse.cu` with the same HIP flags as the plan test and target gfx1103. It compares both projections byte for byte against the original kernels on 256 synthetic routes, covering batch sizes 1 through 16, fully shared experts, disjoint experts and partial overlap.

## What changes on Strix Point

The launch plan lives in `engine/quma_gfx11_plan.cuh`. Both the CLI and DLL select it once from the HIP device architecture. It reuses the existing Qwen4 weights, W4A8 kernel and C ABI.

Both entry points record their production graph through `quma_forward.cuh`. On gfx1150, the sequential single-token path fuses the HC output with activation packing, the GDN input projection with causal convolution, the GDN gated normalization with activation packing, and the attention output projection with the residual update. Tree verification keeps its non-mutating history and separate graph cache. The CLI's diagnostic `--profile` and `--debug-det` passes retain the intermediate tensors for inspection. Use end-to-end runs to measure the fused path.

During single-token decode, `quma_gdn_updates.cuh` keeps the last zero to three rank-one updates as FP32 operands in otherwise idle tree scratch. It replays the multiplications in the original order and writes the full 60 MiB state every fourth step. The decode loop flushes any partial window before returning a reusable session, including early stops. Prefill and graph warmup always request immediate writeback. The number of pending updates is a device input, so the graph does not need to be recaptured for each position.

* Prompt tiles of 9 through 16 tokens use a single 64-thread projection for each GDN and attention matrix. Dispatching the exact width avoids reading the weights twice and requires no padded rows. The K reduction order stays the same.
* The Base5 expert down projection uses two Wave32s per workgroup, with two chunks unrolled per iteration. The grid covers the same 2048 output rows. Each thread loads two lookup entries after the block checks for an active expert. Targets other than gfx1103 and gfx1150 retain four Wave32s per workgroup.
* Single-token decoding specializes the GDN/GQA output projections, the HC up projection and the FP16 GDN/router gates. The router ranks the eight distinct selected experts directly. It preserves ascending expert order and the permutation for the final top-eight sum.
* When a draft is loaded but the request uses single-token decoding, the DLL stages up to 16 rows of target features in the existing gather buffer. The last partial batch is flushed on every normal loop exit, including cancellation, before another request can reuse the prefix. A server started with `--no-draft` runs without this work.
* Graph slot 16 is reserved for full intermediate prompt tiles without the LM head. The final tile still computes logits. Tree graphs have a separate cache.
* The vocabulary scan uses 64 stripes per token and a second Wave32 reduction. Both passes break ties by the lowest ID. The second pass reuses space in the completed Split-K workspace, with no extra GPU allocation.
* On GFX11 devices other than gfx1103 and gfx1150 the plan selects the existing tile sizes and single-block vocabulary scan.

The Windows launcher keeps the combined dedicated and shared GPU memory check introduced in v0.2.2. The HIP architecture selects the kernel plan independently of the amount of memory reserved in firmware.

## Build and check

Run from the repository root in PowerShell with the same Windows SDK, MSVC and ROCm compiler used by `build.bat`. Set `ROCM_PATH` to the SDK root. The standard GFX11 bundle provides the model, separate IQ4_NL PLE, Q8_0 draft and tokenizer files.

```powershell
.\build.bat
$env:QUMA_TEST_WEIGHTS = 'D:\QumaData\weights'
Push-Location shell
cargo test --locked --release --workspace
cargo build --locked --release
Pop-Location

cl.exe /nologo /std:c++17 /EHsc /O2 engine\tests\test_ple_win.cpp /Fe:test-ple.exe
.\test-ple.exe
$sdk = $env:ROCM_PATH
& "$sdk\lib\llvm\bin\clang++.exe" -x hip -std=c++17 -O3 --offload-arch=gfx1150 `
  "--rocm-path=$sdk" "--rocm-device-lib-path=$sdk\lib\llvm\amdgcn\bitcode" `
  -I "$sdk\include" -L "$sdk\lib" -lamdhip64 engine\tests\test_gfx11_plan.cu -o test-plan.exe
.\test-plan.exe
& "$sdk\lib\llvm\bin\clang++.exe" -x hip -std=c++17 -O3 --offload-arch=gfx1150 `
  "--rocm-path=$sdk" "--rocm-device-lib-path=$sdk\lib\llvm\amdgcn\bitcode" `
  -I "$sdk\include" -L "$sdk\lib" -lamdhip64 engine\tests\test_gdn_updates.cu -o test-gdn.exe
.\test-gdn.exe
```

The GDN test compares each output and the entire 30-layer state byte for byte against immediate updates. It includes complete and partial windows. Run this test with the same compiler and flags as the engine, since fused multiply-add contraction can change rounding.

The host test uses small synthetic GGUF files. The HIP test compares the three plans on the same GPU without model weights. It covers projection widths 1 and 8 through 16, untouched tail rows, HC up, both FP16 gate shapes, routing arrays including equal scores, repeated expert hits and argmax ties. Set the target architecture to the GPU that will run the test. The optional Rust asset tests expect an unpacked weights directory with `tiktoken.model` at its root and a built DLL in `engine/`.

## Compare services

Use one server at a time. Compare the baseline and candidate with the same weights, driver, power settings and other workload. On a low-reservation system the older launcher may reject the device, so use the same server binary with an explicit DLL path for both runs.

```powershell
$w = $env:QUMA_TEST_WEIGHTS
.\shell\target\release\quma-server.exe --manifest bundles\manifests\qwen4-35b-a3b-gfx11.json `
  --weights-root $w --engine (Resolve-Path engine\quma_engine.dll).Path --port 8080
```

In another terminal, run `python engine/tests/bench_qwen4.py --repeat 3 --tokens 96 > candidate.jsonl`. Use a different output file for each build. Compare each case's token count and SHA-256 of the UTF-8 text across builds. The script warms up both modes, forces fresh prompts, and checks that greedy and speculative outputs agree within each run. It measures time to first visible content and total elapsed time over SSE. Decode throughput excludes the first token, which is predicted during prefill. For a combined rate divide total tokens by total time.

For a **pure batch-one** comparison, append `--no-draft` to the server command and run `python engine/tests/bench_qwen4.py --pure-b1 --repeat 3 --tokens 96`. This checks `/health` for an unloaded drafter. The request flag `no_draft` alone still maintains the loaded draft's history. Record CPU and memory activity from other processes when benchmarking a shared-memory APU.

For exact token IDs and the prompt's complete FP32 logit vector, run the following command with each CLI and compare the two output files and `GEN_IDS` lines. Include prompts that end at and on either side of the 16-token boundary. Repeat with `--no-graph` to test direct dispatch.

```powershell
.\engine\quma-cli.exe -m "$w\qwen4-35b-a3b-gfx11.quma" `
  --ple "$w\Qwen4-35B-A3B-engram-IQ4_NL.gguf_file" `
  --draft "$w\dflash-Qwen4-35B-A3B-Q8_0.gguf" `
  --tokens 248045,846,198,9454,11,1879,248046,198,248045,74455,198,248068,248069,198,1,2,3 `
  --verify-spec --dump-logits candidate.bin -n 64
```

## PLE precision

Both Windows entry points use `quma_ple_win.h` for external Qwen4 PLE files. Pass `--ple` to the CLI or server to select a separate single-tensor GGUF with 128 columns, named `per_layer_token_embd.weight`. The reader supports IQ4_NL (72 bytes per row) and Q8_0 (136 bytes). An unsupported type, truncated file, or out-of-range hash table fails loading. Read errors during inference fail the request. The recommended bundle still uses IQ4_NL. Changing PLE quantization can change output tokens, so compare decoding modes using identical tables.
