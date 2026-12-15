# 文档索引 · Documentation Index

本目录收录《全模态与语音语言模型教程》的 **15 份活跃配套文档**，分为读者指南（随 GitHub Pages 同步发布为离线 HTML）、单一事实源与证据总账、以及维护者质检与发布手册三类。面向编程代理的自动化操作规程（Agent Operational Runbooks）请参见仓库根目录下的 `.agents/skills/`。

This directory indexes all **15 active companion documents** for *Omni & Speech Language Model Tutorial*, grouped into reader-facing guides (staged as HTML on GitHub Pages), single-source-of-truth (SSOT) evidence ledgers, and maintainer QA & release playbooks. For agent operational runbooks, see `.agents/skills/` at the repository root.

## 1. 读者指南 · Reader-Facing Guides (Staged to GitHub Pages HTML)

下列 6 份指南由 [`scripts/stage_pages.py`](../scripts/stage_pages.py) 同步编译为静态课程站页面：

| 文档 / Document | 语种 / Lang | 内容与用途 / Scope & Purpose |
|---|---|---|
| [glossary.md](glossary.md) | 中英双语 / Bilingual | 全书 151 条核心术语中英对照与首见章节速查 / Bilingual technical glossary with first-appearance sections. |
| [learning-path.md](learning-path.md) | 简体中文 / ZH | 四站零 GPU 交互自测路线（配 `scripts/learning_path.py`）/ Four-checkpoint interactive practice guide (ZH). |
| [learning-path-en.md](learning-path-en.md) | English / EN | English companion to the four-checkpoint interactive practice guide. |
| [audio-listening.md](audio-listening.md) | 中英双语 / Bilingual | 112 段合成 WAV + 9 段真人锚点核验与离线配对盲听协议 / Audio inventory verification and offline paired listening protocol. |
| [evidence-review.md](evidence-review.md) | 中英双语 / Bilingual | 251 锁定仓、869 条 arXiv 题录与命题级原始依据检索指南 / Upstream lockfile, arXiv reference, and claim-level provenance guide. |
| [replay-duplex.md](replay-duplex.md) | 中英双语 / Bilingual | 双声道静音回放验证与硬件/真人/辅助技术分层登记表 / Stereo mute replay verification and layered field-test ledger. |

## 2. 单一事实源与证据总账 · SSOT & Evidence Ledgers

| 文档 / Document | 语种 / Lang | 内容与用途 / Scope & Purpose |
|---|---|---|
| [source-authority.md](source-authority.md) | 中英双语 / Bilingual | 编解码器、`T-Mimi` 量化与 `vLLM-Omni` 延迟三口径全仓唯一事实源 / Cross-repo SSOT ledger for codec, quantization, and serving latency metrics. |
| [benchmark-sources.md](benchmark-sources.md) | 中英双语 / Bilingual | 七组 SOTA 矩阵 1,154 字段、88 语料与 88 基准的原表核对指南 / Primary-table verification guide for the 7 SOTA matrices, 88 datasets, and 88 benchmarks. |
| [figure-evidence.md](figure-evidence.md) | 中英双语 / Bilingual | 全部 169 对双语插图、99 份 JSON 报告与 6 张入口 SVG 的证据总索引 / Complete provenance and audit index for all 169 bilingual figures, 99 reports, and 6 SVGs. |
| [figure-grayscale.md](figure-grayscale.md) | 中英双语 / Bilingual | 14 张多系列关键插图的无色彩/灰度打印读图指引 / Non-color and grayscale reading guide for 14 dense multi-series figures. |

## 3. 维护者质检与发布手册 · Maintainer QA & Release Playbooks

| 文档 / Document | 语种 / Lang | 内容与用途 / Scope & Purpose |
|---|---|---|
| [bilingual-review.md](bilingual-review.md) | 中英双语 / Bilingual | 双语段落、公式、483 对表格与条件/方向线索的分诊复核规程 / Bilingual section, formula, table, and condition/direction triage playbook. |
| [exercise-checks.md](exercise-checks.md) | 中英双语 / Bilingual | 338 道正文练习 + 4 道 CLI 扩展（751 数值项与 57 迁移对照）核验说明 / Verification manual for 342 exercise mappings, 751 numeric checks, and 57 transfer controls. |
| [pdf-reading-check.md](pdf-reading-check.md) | 简体中文 / ZH | 合订本 PDF 构建比对方法与每版视觉/读屏抽查表（中文主本）/ Bound PDF build comparison and per-release visual/screen-reader checklist (ZH). |
| [pdf-reading-check-en.md](pdf-reading-check-en.md) | English / EN | English companion for bound PDF build comparison and per-release reading checks. |
| [release-verification.md](release-verification.md) | 中英双语 / Bilingual | 全量离线质检、正式双册 PDF 构建、Pages 暂存发布与回退演练手册 / End-to-end release verification, bound PDF build, staging, and rollback playbook. |

## 4. 代理工作流技能 · Agent Workspace Skills

使用代理工作流的维护者可查阅 [`.agents/skills/`](../.agents/skills/) 下的全部 6 套技能：`omni-figure-pipeline`、`omni-chapter-evidence-sync`、`omni-release-and-ci`、`omni-audio-lab-authoring`、`omni-exercises-and-kernels` 与 `omni-upstream-and-benchmarks`。

For maintainers using agent workflows, all six workspace skills live in [`.agents/skills/`](../.agents/skills/): `omni-figure-pipeline`, `omni-chapter-evidence-sync`, `omni-release-and-ci`, `omni-audio-lab-authoring`, `omni-exercises-and-kernels`, and `omni-upstream-and-benchmarks`.
