# 更新日志 / Changelog

本文件记录 Quma 的版本发布与变更，格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)。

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
