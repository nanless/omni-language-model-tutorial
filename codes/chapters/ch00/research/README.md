# Layer-2 源码剖析与 GPU 复现研究手册总索引（HB-00）

🌐 **简体中文** ｜ [English](../research_en/README.md)

本目录存放全书 **7 篇 Layer-2 源码与工程复现手册**，用于把重型多卡 GPU 训练/推理脚本、具体仓库文件路径与行号、张量轴序差异、四层开源许可审计与日期戳定量榜单快照，与教科书正文（Layer 1，恒久原理与零 GPU 纯 NumPy 核）清晰解耦。

> **环境边界提示**：仓库根目录的 `.venv` 仅锁定 6 个零 GPU 轻量包。复现本目录中的 PyTorch/CUDA、vLLM-Omni、ms-swift、llama.cpp-omni 或 LiveKit/Pipecat 配方时，请在独立隔离的 Python/C++ 环境中运行，不要污染主 `.venv`。

## 四级证据与复现徽章约定

- **`[A-一手源码核验]`**：已对照锁定提交或本地权威源码文件逐行核对架构与张量形状。
- **`[B-官方文档与论文]`**：核验自原始 arXiv 论文、官方技术报告或官方 API 文档。
- **`[C-隔离环境复现配方]`**：提供可直接运行的 CLI / YAML / Python 最小配方（需独立 GPU 或客户端环境）。
- **`[D-仅索引登记]`**：仅登记于 [`SOURCES.lock.json`](../SOURCES.lock.json)，尚未执行本地编译或权重拉取。

## 7 篇手册总览（全部已发布）

| 编号 | 文件 | 主题与核心源码对象 | 状态 |
|---|---|---|---|
| **HB-00** | [`README.md`](README.md)（本页） | 总索引、环境隔离约定与四级验证徽章 | 已发布 |
| **HB-01** | [`01_codecs_and_tokenizers.md`](01_codecs_and_tokenizers.md) | `Mimi`、`S3Tokenizer`/`CosyVoice 3`、`X-Codec 2.0`、`Qwen3-TTS-12Hz`、`FocalCodec`/`ZipCodec` 源码与轴序对照 | 已发布 |
| **HB-02** | [`02_asr_tts_and_omni_models.md`](02_asr_tts_and_omni_models.md) | `qwen3-asr-streaming`、`FunASR`、`X-ASR`、`sherpa-asr-mic`、`Qwen3-Omni`、`Audio Flamingo 3`、`F5-TTS`、`SAM Audio` | 已发布 |
| **HB-03** | [`03_training_sft_and_rl_recipes.md`](03_training_sft_and_rl_recipes.md) | `ms-swift`（LoRA / ZeRO-2 / Megatron MoE / GRPO）、`verl-omni`、`Lhotse`/`Emilia` | 已发布 |
| **HB-04** | [`04_serving_edge_and_voice_agents.md`](04_serving_edge_and_voice_agents.md) | `MiniCPM-o 4.5` 1 Hz TDM、`llama.cpp-omni` 5-GGUF + ANE、`Gander` 小脑-大脑运行时、`vLLM-Omni`、`VoxServe`、`LiveKit`/`Pipecat` | 已发布 |
| **HB-05** | [`05_exercises_audio_and_labs.md`](05_exercises_audio_and_labs.md) | 331 道零 GPU 练习唯一映射表、102 段确定性音频 + 16 段真实锚点规范与 6 个浏览器实验室校验说明 | 已发布 |
| **HB-06** | [`06_benchmarks_errata_and_licenses.md`](06_benchmarks_errata_and_licenses.md) | 58 个完整语料全表、`2026-12` 定量榜单/价格快照、141 仓库四层许可审计与勘误总账 | 已发布 |
