# 文档索引 · Documentation Index

> **版次与信息截止**：`2026-12-25`（历史归档如 `errata-2026-12-15.md` 保留原档日期不改写）。

本目录收录《全模态与语音语言模型教程》的 **18 份活跃配套文档与数据资产 + 1 份历史归档（含 `docs/beginner_qa.json` 与 `docs/maintainers/denylist-and-governance.md`）**，按读者角色严格区隔为**第一部分：读者指南（面向首次学习与动手实验者，随 GitHub Pages 同步发布为离线 HTML）**与**第二部分：维护与审计档案（面向审稿、核源与发布维护者，普通学习者不必先读）**。面向编程代理的自动化操作规程（Agent Operational Runbooks）位于仓库根目录 `.agents/skills/`。

This directory indexes **18 active companion documents and data assets + 1 historical archive (including `docs/beginner_qa.json` and `docs/maintainers/denylist-and-governance.md`)** for *Omni & Speech Language Model Tutorial* (edition cutoff `2026-12-25`), clearly separated into **Part I: Reader-Facing Guides** (staged as HTML on GitHub Pages) and **Part II: Maintainer & Audit Archives** (SSOT evidence ledgers, QA playbooks, and machine-readable audit records). For agent operational runbooks, see `.agents/skills/` at the repository root.

---

## 一、读者指南 · Reader-Facing Guides (Staged to GitHub Pages HTML)

普通学习者只需按需阅读下列 6 份指南（由 [`scripts/stage_pages.py`](../scripts/stage_pages.py) 同步编译为静态课程站页面）：

| 文档 / Document | 语种 / Lang | 内容与用途 / Scope & Purpose |
|---|---|---|
| [glossary.md](glossary.md) | 中英双语 / Bilingual | 全书 151 条核心术语中英对照与首见章节速查 / Bilingual technical glossary with first-appearance sections. |
| [learning-path.md](learning-path.md) | 简体中文 / ZH | 四站零 GPU 交互自测路线（配 `scripts/learning_path.py`）/ Four-checkpoint interactive practice guide (ZH). |
| [learning-path-en.md](learning-path-en.md) | English / EN | English companion to the four-checkpoint interactive practice guide. |
| [audio-listening.md](audio-listening.md) | 中英双语 / Bilingual | 全仓 162 段随仓 WAV（18 段母源 + 9 段 LibriVox + 112 段章节对照 + 23 段 Audio Pack v2）核验与离线配对盲听协议 / Audio inventory verification (162 bundled WAVs: 18 masters + 9 LibriVox + 112 chapter audition + 23 Audio Pack v2) and offline paired listening protocol. |
| [evidence-review.md](evidence-review.md) | 中英双语 / Bilingual | 268 锁定仓、831 条 arXiv 题录与命题级原始依据检索指南 / Upstream lockfile (268 repos), arXiv reference, and claim-level provenance guide. |
| [replay-duplex.md](replay-duplex.md) | 中英双语 / Bilingual | 双声道静音回放验证与硬件/真人/辅助技术分层登记表 / Stereo mute replay verification and layered field-test ledger. |

### 2.0 核心动手与扩展子目录入口 · Edition 2.0 Core Subdirectory Entry Points

| 子目录入口 / Subdirectory Entry | 语种 / Lang | 用途 / Scope & Purpose |
|---|---|---|
| [exercises/README.md](../exercises/README.md) · [exercises_en/README.md](../exercises_en/README.md) | 中英双语 / Bilingual | 23 + 23 册独立习题册（卷三，338 道 CLI 习题 + 12 道独立 `CAP-XX` 系统设计大题，分开计数）/ 23 + 23 standalone exercise workbooks (Vol. III, 338 CLI exercises + 12 standalone `CAP-XX` system-design capstones, counted separately). |
| [codes/toys/README.md](../codes/toys/README.md) · [codes/toys/README_EN.md](../codes/toys/README_EN.md) | 中英双语 / Bilingual | 14 套 `<120` 行可听反例微玩具（配 `omni_lab.py toy 01..14`，含 `toy13` 音频反讽与 `toy14` 评测陷阱）/ 14 audible-collapse micro-toys (`<120` lines each, via `omni_lab.py toy 01..14`, including `toy13` audio sarcasm and `toy14` evaluation traps). |
| [workshops/README.md](../workshops/README.md) · [workshops/README_EN.md](../workshops/README_EN.md) | 中英双语 / Bilingual | 4 营零 GPU 端到端实战营（20 项冒烟测试：`6+3+5+6`，`omni_lab.py workshop smoke`）/ 4 zero-GPU end-to-end workshops (20 smoke checks: `6+3+5+6`, via `omni_lab.py workshop smoke`). |
| [assets/audio/v2/README.md](../assets/audio/v2/README.md) · [assets/audio/v2/README_EN.md](../assets/audio/v2/README_EN.md) | 中英双语 / Bilingual | Audio Pack v2 教学音频资产包（索引 37 段含 23 段新建 WAV 与 14 段复用真实母源）/ Audio Pack v2 pedagogical audio catalog (37 indexed clips: 23 new WAVs + 14 reused real masters). |

---

## 二、维护与审计档案 · Maintainer & Audit Archives

> **读者提示**：以下第 2～5 节面向教材审稿、指标核源与版本发布维护者，包含机器台账、单测校验与合订本构建规程；初次阅读教程可跳过，仅在核对某项数字来源或参与贡献时查阅。

### 2. 单一事实源与证据总账 · SSOT & Evidence Ledgers

> 以下 `source-authority.md` 与 `benchmark-sources.md` 同样由 `scripts/stage_pages.py` 编译打包进离线发布包供查阅，在角色上偏向证据台账，与上节 6 份入门读者指南分工互补。

| 文档 / Document | 语种 / Lang | 内容与用途 / Scope & Purpose |
|---|---|---|
| [source-authority.md](source-authority.md) | 中英双语 / Bilingual | 编解码器、`T-Mimi` 量化与 `vLLM-Omni` 延迟三口径全仓唯一事实源（随站点发布包同步打包） / Cross-repo SSOT ledger for codec, quantization, and serving latency metrics (packaged with the static site bundle). |
| [benchmark-sources.md](benchmark-sources.md) | 中英双语 / Bilingual | 七组 SOTA 矩阵 1,211 字段、88 语料与 88 基准的原表核对指南（随站点发布包同步打包） / Primary-table verification guide for the 7 SOTA matrices (1,211 fields), 88 datasets, and 88 benchmarks (packaged with the static site bundle). |
| [figure-evidence.md](figure-evidence.md) | 中英双语 / Bilingual | 全部 169 对双语插图、99 份 JSON 报告、6 张入口 SVG 与 92 对双语 SVG（45 对教学示意图 + 47 对原生架构图 `svg_arch_*.svg`）的证据索引 / Complete provenance and audit index for all 169 bilingual figures, 99 reports, 6 entry SVGs, and 92 bilingual SVG pairs (45 pedagogical + 47 native architecture `svg_arch_*.svg`). |
| [figure-grayscale.md](figure-grayscale.md) | 中英双语 / Bilingual | 14 张多系列关键插图的无色彩/灰度打印读图指引 / Non-color and grayscale reading guide for 14 dense multi-series figures. |
| [beginner_qa.json](beginner_qa.json) | 中英双语 JSON | 96 条初学者高频自然语言问答索引数据，供静态课程站检索与 `sync_ssot_artifacts.py` 校验 / 96-question bilingual natural-language search dataset powering the static site and validated by `sync_ssot_artifacts.py`. |
| [maintainers/denylist-and-governance.md](maintainers/denylist-and-governance.md) | 中英双语 / Bilingual | 维护者治理总账：21 个永久禁用 arXiv 编号、6 个退役缩写、易错编号正解与 18 组上游仓库规范迁移路径 / Maintainer governance ledger: 21 denylisted arXiv IDs, 6 retired acronyms, disambiguation table, and 18 canonical repo migrations. |

### 3. 维护者质检与发布手册 · Maintainer QA & Release Playbooks

| 文档 / Document | 语种 / Lang | 内容与用途 / Scope & Purpose |
|---|---|---|
| [bilingual-review.md](bilingual-review.md) | 中英双语 / Bilingual | 双语 205 对二级节、463 对显示式、272 对表格与条件/方向线索的分诊复核规程 / Bilingual 205-section, 463-display, 272-table, and condition/direction triage playbook. |
| [exercise-checks.md](exercise-checks.md) | 中英双语 / Bilingual | 338 道正文 CLI 练习 + 4 道 CLI 扩展（751 数值项与 57 迁移对照；另配 12 道独立 `CAP-XX` 系统设计大题分开计数）核验说明 / Verification manual for 342 CLI exercise mappings (751 numeric checks, 57 transfer controls), alongside 12 standalone `CAP-XX` system-design capstones counted separately. |
| [pdf-reading-check.md](pdf-reading-check.md) | 简体中文 / ZH | 三卷精装 PDF（6 册 + 2 份兼容主册）构建比对方法与物理页视觉/读屏抽查记录（中文主本）/ Three-volume PDF (6 volumes + 2 compatible main files) build comparison and physical page inspection log (ZH). |
| [pdf-reading-check-en.md](pdf-reading-check-en.md) | English / EN | English companion for three-volume PDF build comparison and per-release reading checks. |
| [errata-2026-12-25.md](errata-2026-12-25.md) | 中英双语 / Bilingual | 2026-12-25（1.0 基线）勘误清单、18 段真实音频母源明细及 2.0 架构与资产演进总表 / 2026-12-25 (1.0 baseline) errata, 18 real audio masters, and Edition 2.0 evolution summary. |
| [errata-2026-12-15.md](errata-2026-12-15.md) | 中英双语 / Bilingual | 2026-12-15 版 49 组修订的历史归档复算入口与适用条件（保留原档） / Archived reproduction notes for the 49 correction groups from the 2026-12-15 edition. |
| [release-verification.md](release-verification.md) | 中英双语 / Bilingual | 全量离线质检（含 `2,930` 项实时 SHA-256 校验、92 对 SVG、140 份（70 对）双语语言栏、86 套 / 896 项单测与 4 营 20 项冒烟，默认 `--strict-deep-links` / `--strict-fragments`）、本地双进程三卷正式 PDF 构建、Pages 暂存发布与回退演练手册 / End-to-end release verification (`2,930` live SHA-256 checks, 92 SVG pairs, 140 bilingual language bars / 70 pairs, 86 suites / 896 tests + 4 workshops / 20 smoke tests, default `--strict-deep-links` / `--strict-fragments`), isolated dual-process local three-volume PDF build, staging, and rollback playbook. |

### 4. `reports/` 机器可读证据台账（核心 13 份） · Machine-Readable Evidence Ledgers

仓库根目录下的 `reports/` 核心包含 **13 份**离线机器可读证据台账与快照，支撑全仓定量图、基准矩阵、arXiv 引用、上游源码摘录、双语复核与双声道回放校验（其余 8 份 JSON 文件为章节映射与阶段守恒审计基线，供 `verify_phase2_conservation.py` 与便携 CI 守卫）：

The `reports/` directory centers on **13 offline machine-readable evidence ledgers and snapshots** backing quantitative figures, benchmark matrices, arXiv references, upstream source readings, bilingual triage, and stereo replay checks (the remaining 8 JSON files provide chapter-mapping and phase-conservation audit baselines consumed by `verify_phase2_conservation.py` and the portable CI gate):

| 台账文件 / Ledger File | 读写脚本 / Producer & Consumer Scripts | 用途 / Scope & Purpose |
|---|---|---|
| [`quant_part1_data.json`](../reports/quant_part1_data.json) | `scripts/make_quant_part1.py` | 第一组 44 张定量图（Ch 0–8）聚合数值与源码摘要 / Grouped numerical summary and source digest for 44 Part-1 quant figures (Ch 0–8). |
| [`quant_part2_data.json`](../reports/quant_part2_data.json) | `scripts/make_quant_part2.py` | 第二组 55 张定量图（Ch 9–App C）聚合数值与源码摘要 / Grouped numerical summary and source digest for 55 Part-2 quant figures (Ch 9–App C). |
| [`snapshots/2026-12.json`](../reports/snapshots/2026-12.json) | `scripts/benchmark_evidence.py`、`make_quant_part2.py`、`portable_figure_report_checks.py`、`stage_pages.py` | `2026-12` 基准快照（七组矩阵，目录核读另表） / Seven benchmark matrices. Catalog readings are separate. |
| [`benchmark_sources.json`](../reports/benchmark_sources.json) | `scripts/benchmark_evidence.py`、`asr_plot_data.py`、`portable_figure_report_checks.py`、`stage_pages.py` | 1,211 项快照字段的原表出处、定位与校验状态 / Primary-table provenance, locators, and check status for 1,211 snapshot cells. |
| [`benchmark_followup.tsv`](../reports/benchmark_followup.tsv) | `scripts/review_benchmark_cells.py`、`stage_pages.py` | `not_listed` 与 `unmatched` 字段的补查与异口径隔离记录 / Follow-up readings isolating `not_listed` and `unmatched` benchmark cells. |
| [`catalog_readings.tsv`](../reports/catalog_readings.tsv) | `scripts/review_benchmark_cells.py`、`scripts/relocate_evidence_lines.py`、`stage_pages.py` | `HB-06` 88 语料（`D01–D88`）与 88 基准（`B01–B88`）逐行核读 / Row-by-row primary-source readings for `HB-06` `D01–D88` and `B01–B88`. |
| [`claim_readings.json`](../reports/claim_readings.json) | `scripts/review_evidence.py`、`scripts/relocate_evidence_lines.py`、`evidence_search.py`、`stage_pages.py` | 命题级原始依据及双语原句 SHA-256 / `reading_sha256` 绑定 / Claim-level primary provenance bound to bilingual line and reading SHA-256 digests. |
| [`paper_readings.tsv`](../reports/paper_readings.tsv) | `scripts/paper_readings.py`、`scripts/relocate_evidence_lines.py`、`stage_pages.py` | 命题台账外 802 条 arXiv 编号的代表双语语境与核读判定 / Representative bilingual passages and verdicts for 802 arXiv IDs outside `claim_readings.json`. |
| [`reference_titles.json`](../reports/reference_titles.json) | `scripts/review_evidence.py`、`evidence_search.py`、`stage_pages.py` | 全书 831 条可用 arXiv 编号离线题名索引 / Offline title index for all 831 active arXiv IDs powering course-site search. |
| [`upstream_readings.json`](../reports/upstream_readings.json) | `scripts/review_evidence.py`、`evidence_search.py`、`stage_pages.py` | `2026-12-15` 基线 251 仓中，29 仓有 49 个文件的选段核读，未登记模型复跑（`2026-12-25` 增补的 17 仓详见 `evidence-review.md`） / Among the `2026-12-15` baseline of 251 pinned repositories, 29 have selected-passage readings across 49 files; no model reproduction is logged (the 17 repos added on `2026-12-25` are indexed in `evidence-review.md`). |
| [`bilingual_readings.json`](../reports/bilingual_readings.json) | `scripts/bilingual_triage.py` | 34 篇文档 205 对二级节双语核读（当前登记 1 对去空白异形显示式 `chapters/10_voice-agent-engineering.md:139`，按双语 TeX 原文 SHA-256 锁定核算说明） / Bilingual reading records for 34 documents and 205 section pairs (1 registered whitespace-normalized non-identical display equation at `chapters/10_voice-agent-engineering.md:139`, keyed by bilingual TeX SHA-256). |
| [`bilingual_conditions.tsv`](../reports/bilingual_conditions.tsv) | `scripts/bilingual_triage.py`（历史归档快照） | 历史归档快照（提交 `061d576`/`f81f88c4`，对应重组前章节路径与行号，非现行同步台账）：记录 1,912 条双语条件与方向线索的逐项判定与修订行号 / Historical archive snapshot (commits `061d576`/`f81f88c4`, reflecting pre-reorganization chapter paths and line numbers; not an active synced ledger): itemized verdicts and edited lines for 1,912 bilingual condition and direction cues. |
| [`replay_duplex.json`](../reports/replay_duplex.json) | `scripts/replay_duplex.py`、`run_portable_ci.py`、`stage_pages.py` | 第 9 章 10 段双声道静音无头浏览器回放 20 项摘要存档 / Archived 20-digest headless-browser stereo mute replay record for Ch 9 audio. |

### 5. 代理工作流技能 · Agent Workspace Skills

使用代理工作流的维护者可查阅 [`.agents/skills/`](../.agents/skills/) 下的全部 6 套技能：`omni-figure-pipeline`、`omni-chapter-evidence-sync`、`omni-release-and-ci`、`omni-audio-lab-authoring`、`omni-exercises-and-kernels` 与 `omni-upstream-and-benchmarks`。

For maintainers using agent workflows, all six workspace skills live in [`.agents/skills/`](../.agents/skills/): `omni-figure-pipeline`, `omni-chapter-evidence-sync`, `omni-release-and-ci`, `omni-audio-lab-authoring`, `omni-exercises-and-kernels`, and `omni-upstream-and-benchmarks`.
