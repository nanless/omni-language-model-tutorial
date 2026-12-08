# Layer-2 源码剖析与 GPU 复现研究手册总索引（HB-00）

🌐 **简体中文** ｜ [English](../research_en/README.md)

本目录存放全书 **8 篇 Layer-2 源码与工程复现手册**，与扩展后的 **25 篇主文档 + 8 篇研究手册**双语架构配套。各手册把重型多卡 GPU 训练与推理脚本、具体仓库路径、张量轴序桥接、四层开源许可审计与日期戳定量快照，同 Layer-1 教科书正文（恒久原理与零 GPU 纯 NumPy 核）清晰解耦。

> **信息截止日期：2026-12-08**。本书仅采用 2026-12-08 及之前公开发布的论文、模型、基准、代码快照与商业价格信息；该日期之后的模型发布、接口变更或价格调整不在覆盖范围内。

> **环境边界提示**：仓库根目录的 `.venv` 仅锁定 6 个零 GPU 轻量包。复现本目录中的 PyTorch/CUDA、vLLM-Omni、ms-swift、llama.cpp-omni 或 LiveKit/Pipecat 配方时，请在独立隔离的 Python/C++ 环境中运行，不要污染主 `.venv`。

## 1. 四级证据与复现徽章约定

- **`[A-一手源码核验]`**：已对照锁定提交或本地权威源码文件逐行核对架构与张量形状。
- **`[B-官方文档与论文]`**：核验自原始 arXiv 论文、官方技术报告或官方 API 文档。
- **`[C-隔离环境复现配方]`**：提供可直接运行的 CLI / YAML / Python 最小配方（需独立 GPU 或客户端环境）。
- **`[D-仅索引登记]`**：仅登记于 [`SOURCES.lock.json`](../SOURCES.lock.json)，尚未执行本地编译或权重拉取。

## 2. 文献核验方法论与防幻觉门禁

全书 25 篇主文档与 8 篇手册均执行全量一手溯源与自动化门禁核查，确保架构参数、开源许可与榜单数据持续收敛：

- **888 仓内唯一编号与 901 联合审计全量实时核验**：对全仓库与审校候选并集共计 **901 个**唯一 arXiv 编号逐一对照 `arxiv.org` 官方摘要页完成 **100%** 实时核验（含仓内 **867 个**活跃实测编号与 **21 个**禁用清单编号，合计 **888 个**），剔除跨领域误引、错配与管理员撤稿条目，并统一修正作者姓名、论文标题与版本归属。
- **21 个黑名单编号与 6 个退役简称硬门禁**：在 [`scripts/book_manifest.json`](../../../../scripts/book_manifest.json) 与 [`SOURCES.lock.json`](../SOURCES.lock.json) 中统一维护 **21 项 `denylisted_arxiv_ids` 守卫名单**及 **6 项 `retired_acronyms` 退役非规范简称名单**，由 `scripts/style_lint.py --strict` 与质量检查脚本在全仓库正文、手册及参考文献区自动拦截。
- **单一权威口径分层**：机器可读的日期戳榜单与价格锚点统一归口于 [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json)，详尽数据集、基准与四层许可总账归口于 [`06_benchmarks_errata_and_licenses.md`](06_benchmarks_errata_and_licenses.md)（`HB-06`）；其余手册聚焦源码契约与可运行配方，避免重复维护导致数值漂移。
- **架构演进索引**：第 3 部分新增核心章节 **`10a`**（`10a_data-engineering-and-multimodal-pretraining.md`），专责数据工程、音频去重防污染与四模态联合预训练，与第 11 章后训练强化学习清晰分工；Layer-2 新增 **`HB-07`** 端到端综合实战手册，闭环从入门到生产的工程落地。

## 3. 8 篇手册总览（25 章 + 8 手册架构）

| 编号 | 文件 | 对应主文档 | 主题与核心源码对象 | 状态 |
|---|---|---|---|---|
| **HB-00** | [`README.md`](README.md)（本页） | 全书总览 | 总索引、环境隔离约定、四级徽章与 867 活跃 / 888 仓内（901 联合审计）核验门禁 | 已发布 |
| **HB-01** | [`01_codecs_and_tokenizers.md`](01_codecs_and_tokenizers.md) | 第 2～3 章 | `Mimi`、`S3 Tokenizer`、`X-Codec 2.0`、`Qwen3-TTS-12Hz`、`FocalCodec`、`MOSS-Audio-Tokenizer`、`NeuCodec` 源码与 SSL 谱系 | 已发布 |
| **HB-02** | [`02_asr_tts_and_omni_models.md`](02_asr_tts_and_omni_models.md) | 第 5～8 章 | 流式 ASR 剖析、`Granite 5.0 TurboCTC`、`Qwen3/3.5/3.8-Omni`、`AF-Next`、`MiDashengLM`、`Pocket TTS`、`MMAudio`、`ACE-Step 1.5`、`SAM Audio` | 已发布 |
| **HB-03** | [`03_training_sft_and_rl_recipes.md`](03_training_sft_and_rl_recipes.md) | 第 10a、11 章 | `Emilia-Pipe`、`ms-swift`（LoRA / ZeRO-2 / Megatron MoE / GRPO / DAPO）、`verl-omni`、`TRL`、`OpenRLHF` | 已发布 |
| **HB-04** | [`04_serving_edge_and_voice_agents.md`](04_serving_edge_and_voice_agents.md) | 第 9、10、12 章 | `MiniCPM-o 4.5`、`llama.cpp-omni`、`vLLM-Omni`、`SGLang-Omni`、`VoxServe`、`Gander`、MCP 语音工具、`Kyutai Unmute`、`LiveKit`/`Pipecat` | 已发布 |
| **HB-05** | [`05_exercises_audio_and_labs.md`](05_exercises_audio_and_labs.md) | 第 0～21 章 | 331 道零 GPU 练习唯一映射表、102 段确定性音频 + 16 段真实锚点规范与 6 个浏览器实验室校验说明 | 已发布 |
| **HB-06** | [`06_benchmarks_errata_and_licenses.md`](06_benchmarks_errata_and_licenses.md) | 第 13 章及全书 | 单行化旗舰语料与基准全表、`2026-12` 七大定量矩阵与价格快照、全量锁定仓库四层许可审计与勘误总账 | 已发布 |
| **HB-07** | [`07_capstone_voice_agent_and_omni_sft.md`](07_capstone_voice_agent_and_omni_sft.md) | 第 10、10a、11、12、20 章 | 端到端 WebRTC Voice Agent（Pipecat/LiveKit + MCP + 幻影回滚）与全模态 LoRA 微调部署综合实战 | 已发布 |
