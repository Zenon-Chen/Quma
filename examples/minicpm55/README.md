# MiniCPM-o 5.5 on Windows

This example adds an opt-in, text-only MiniCPM-o 5.5 route beside Quma's native Qwen4 service. It uses the official Windows x64 [`llama.cpp` b13844](https://github.com/ggml-org/llama.cpp/releases/tag/b13844) `llama-server.exe` and the OpenBMB [`MiniCPM-o-5_5-gguf`](https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf) `mix_q3gud_im` GGUF. Quma stays in front as the OpenAI-compatible API and keeps the backend on loopback.

## Scope

- Text chat only. Vision, audio, tools, and multimodal projectors are intentionally not exposed.
- One local request at a time. The bridge checks `/props`, `/v1/models`, the context length, and the single backend slot before serving.
- The normal Qwen4 launcher and engine are unchanged. This example is opt-in through `--minicpm-port`.
- The optional Zen 4 kernels are a separate CPU plugin. They are disabled unless `--zen4` is passed. `--local-q8` and `--verify` require `--zen4`.

## Build the bridge

From the repository root, install Rust and run:

```powershell
Push-Location shell
cargo test --locked --release -p quma-server
cargo build --locked --release -p quma-server
Pop-Location
```

The binary is `shell/target/release/quma-server.exe`. The offline adapter tests can also be run directly:

```powershell
python examples/minicpm55/test_bridge.py shell/target/release/quma-server.exe
```

## Run the stock backend

Download the `MiniCPM-o-5_5-mix_q3gud_im.gguf` file from the OpenBMB repository and unpack the b13844 Windows x64 release. Then start both processes with the standard-library launcher:

```powershell
python examples/minicpm55/serve.py `
  --model D:\models\MiniCPM-o-5_5-mix_q3gud_im.gguf `
  --llama-server D:\llama-b13844\llama-server.exe
```

The launcher starts a private backend port and Quma on `127.0.0.1:8080`. Query the service with any OpenAI-compatible client, or use:

```powershell
$body = @{ model = 'minicpm-o-5.5'; stream = $true; messages = @(@{ role = 'user'; content = '请用三句话介绍量化推理。' }) } | ConvertTo-Json -Depth 8
Invoke-RestMethod http://127.0.0.1:8080/v1/chat/completions -Method Post -ContentType 'application/json' -Body $body
```

The bridge forwards llama.cpp usage and timing fields and adds `quma_timings` with prompt evaluation, generated-token, prefix-reuse, and tokens-per-second values. `POST /v1/quma/reset` clears the single backend slot.

## Optional Zen 4 CPU plugin

The plugin builder exports a clean, pinned copy of llama.cpp b13844, injects the MiniCPM dispatches in a temporary source tree, and writes a standalone runtime. It never edits the source or runtime directories supplied as inputs:

```powershell
$env:PATH = 'D:\toolchains\llvm-mingw\bin;' + $env:PATH
python examples/minicpm55/zen4/build.py `
  D:\src\llama.cpp `
  D:\llama-b13844 `
  D:\runtimes\minicpm-zen4
```

Use the resulting `llama-server.exe` with the launcher. The default path uses upstream ggml. Opt-in flags enable the extra kernels, private per-worker Q8 expert inputs, or bitwise verification:

```powershell
python examples/minicpm55/serve.py `
  --model D:\models\MiniCPM-o-5_5-mix_q3gud_im.gguf `
  --llama-server D:\runtimes\minicpm-zen4\llama-server.exe `
  --zen4 --local-q8 --verify
```

`--verify` is intended for short smoke tests because it performs reference checks. The plugin build has the same llama.cpp model format and must remain at the pinned b13844 revision.

## Direct bridge invocation

If a compatible local llama-server is already running on a loopback port, the bridge can be started without `serve.py`:

```powershell
shell\target\release\quma-server.exe `
  --host 127.0.0.1 --port 8080 `
  --minicpm-port 18080 --ctx 4096 --model-id minicpm-o-5.5
```

The backend must expose `/props`, `/v1/models`, `/v1/chat/completions`, and `/slots/0?action=erase`. Its reported context must equal `--ctx`, and it must report exactly one slot. The bridge refuses non-loopback listeners and conflicting native Quma flags.

## Limitations

This is a local text bridge and does not package model weights, llama.cpp binaries, or a GPU kernel. CPU throughput and memory use depend on the selected GGUF, thread count, and host. The Zen 4 path is experimental and targets Windows x64 CPUs with the Zen 4 instruction set. Remove `--zen4` and `--local-q8` to use the stock backend.
