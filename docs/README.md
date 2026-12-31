# 文档索引 · Documentation Index

> **版次与信息截止**：`v3.0.0` · `2026-12-25`（历史归档如 `errata-2026-12-15.md` 与 `errata-2026-12-25.md` 保留原档不改写）。全局计数唯一权威源为 [`schema/counts_ssot.json`](../schema/counts_ssot.json) 与 [`dist/PDF_MANIFEST.json`](../dist/PDF_MANIFEST.json)。

本目录收录《全模态与语音语言模型教程（v3.0.0）》全部配套文档与数据资产，含本索引页共 **24 份**（其中含 `docs/extensions/` 下 **4 份**网站延伸选修专题、`docs/beginner_qa.json` 与 `docs/maintainers/denylist-and-governance.md`），按读者角色严格区隔为**第一部分：读者指南与延伸专题（面向首次学习、动手实验与专题拓展，随 GitHub Pages 同步发布为离线 HTML）**与**第二部分：维护与审计档案（面向审稿、核源、CI 门禁与发布维护者，普通学习者不必先读）**。面向编程代理的自动化操作规程（Agent Operational Runbooks）位于仓库根目录 `.agents/skills/`。

This directory indexes all **24 companion documents and data assets** (including this index, **4** web-only electives under `docs/extensions/`, `docs/beginner_qa.json`, and `docs/maintainers/denylist-and-governance.md`) for *Omni & Speech Language Model Tutorial (v3.0.0)* (cutoff `2026-12-25`), separated into **Part I: Reader-Facing Guides & Web Extensions** and **Part II: Maintainer & Audit Archives**. Agent operational runbooks live in `.agents/skills/` at the repository root.

---

## 一、读者指南与延伸专题 · Reader-Facing Guides and Web Extensions

普通学习者只需按需阅读下列 6 份核心指南与 4 份延伸专题文件（由 [`scripts/stage_pages.py`](../scripts/stage_pages.py) 同步编译为静态课程站页面）：

| 文档 / Document | 语种 / Lang | 内容与用途 / Scope & Purpose |
|---|---|---|
| [glossary.md](glossary.md) | 中英双语 / Bilingual | 全书核心术语中英对照与首见章节速查 / Bilingual technical glossary with first-appearance sections. |
| [learning-path.md](learning-path.md) | 简体中文 / ZH | 九卷四轨学习路线与四站零 GPU 自测（配 `scripts/learning_path.py`）/ Nine-volume four-track path and four-station practice guide (ZH). |
| [learning-path-en.md](learning-path-en.md) | English / EN | English companion to the nine-volume four-track learning path and four-station quiz. |
| [audio-listening.md](audio-listening.md) | 中英双语 / Bilingual | 全仓 162 段随仓 WAV + 120 段真实基准 Opus（20 共享增益组）核验与离线配对盲听协议 / Audio inventory verification (162 WAVs + 120 real-benchmark Opus clips across 20 shared-gain groups) and offline paired listening protocol. |
| [evidence-review.md](evidence-review.md) | 中英双语 / Bilingual | 278 锁定仓、898 条核验 arXiv 白名单与命题级原始依据检索指南 / Upstream lockfile (278 repos), 898 verified arXiv allowlist, and claim-level provenance guide. |
| [replay-duplex.md](replay-duplex.md) | 中英双语 / Bilingual | 第 18～19 章（底层兼容目录 `ch11`）双声道静音回放验证与硬件/真人/辅助技术分层登记表 / Chapters 18–19 (`ch11`) stereo mute replay verification and layered field-test ledger. |
| [extensions/README.md](extensions/README.md) | 简体中文 / ZH | 网站延伸选修专题目录说明与不入九卷 PDF 出版边界（中文）/ Web-only extension modules scope and publication policy (ZH). |
| [extensions/README_EN.md](extensions/README_EN.md) | English / EN | Web-only extension modules scope and publication policy (EN). |
| [extensions/clinical-neuro-scientific-acoustics.md](extensions/clinical-neuro-scientific-acoustics.md) | 简体中文 / ZH | 无障碍临床病理、神经脑机语音与生物工业声学独立延伸专题（配 10 段 WAV 与 `E20-01`～`E20-11` 兼容题号）/ Clinical, neuro-BCI, bioacoustic, and industrial acoustics web extension (ZH). |
| [extensions/clinical-neuro-scientific-acoustics_EN.md](extensions/clinical-neuro-scientific-acoustics_EN.md) | English / EN | English companion to the clinical, neuro-BCI, bioacoustic, and industrial acoustics extension. |

### v3.0.0 核心动手、真声基准与生态子目录入口 · Core Subdirectory Entry Points

| 子目录或清单入口 / Entry Point | 语种 / Lang | 实测规模与用途 / Verified Scope & Purpose |
|---|---|---|
| [exercises/README.md](../exercises/README.md) · [exercises_en/README.md](../exercises_en/README.md) | 中英双语 / Bilingual | **38 + 38 册**独立纯题解（**420** 道活跃 CLI 题 + 82 项归档兼容规格）+ **16 + 16 道**独立系统设计大题 [`capstones.md`](../exercises/capstones.md)（`CAP-01`–`CAP-16`，分开计数）/ 38 + 38 workbooks (420 active CLI exercises) + 16 standalone capstones (`CAP-01`–`CAP-16`). |
| [codes/kernels/](../codes/kernels/) | Python / NumPy | **40 套**独立纯 NumPy v3 教学核（`g01`–`g40`）与 6 套快速 v3 习题包（164 题，926 项数值校验 + 40 核 155 项迁移探针）/ 40 standalone pure-NumPy v3 kernels (`g01`–`g40`) and 6 fast v3 exercise packages. |
| [codes/omni_mini/](../codes/omni_mini/) | Python / NumPy | **6 站**零 GPU 极简全模态教学流水线 / 6-station zero-GPU mini omni pipeline. |
| [codes/toys/README.md](../codes/toys/README.md) · [codes/toys/README_EN.md](../codes/toys/README_EN.md) | 中英双语 / Bilingual | **18 套** `<120` 行可听反例微玩具（`omni_lab.py toy 01..18`）/ 18 audible-collapse micro-toys (`<120` lines each). |
| [workshops/README.md](../workshops/README.md) · [workshops/README_EN.md](../workshops/README_EN.md) | 中英双语 / Bilingual | **5 座**零 GPU 端到端实战营（**28 项**冒烟测试：`6+5+5+6+6`，`omni_lab.py workshop smoke`）/ 5 zero-GPU workshops (28 smoke checks: `6+5+5+6+6`). |
| [assets/audio/v2/README.md](../assets/audio/v2/README.md) · [assets/audio/real_bench/MANIFEST_REAL.json](../assets/audio/real_bench/MANIFEST_REAL.json) | 中英双语 / JSON | **162 段**随仓 WAV（含 Audio Pack v2 23 段专项 WAV）+ **120 段**真实基准 Opus 真声库（20 共享增益组，`scripts/audit_audio_real_bench.py`）/ 162 bundled WAVs + 120 real-world benchmark Opus clips (20 shared-gain groups). |
| [assets/readme/lab/](../assets/readme/lab/) | 双语 HTML | **18 枚**离线浏览器 HTML：**14 枚**活跃工具（6 综合实验室 + 8 微仿真器，其中 9 枚含音频、8 枚内置 Audio Pack v2）+ 4 枚融合重定向壳（`sim02/14/18/19`）/ 14 active offline browser tools (9 audio-enabled, 8 with Audio Pack v2) + 4 redirect shells. |
| [docs/extensions/README.md](extensions/README.md) · [README_EN.md](extensions/README_EN.md) | 中英双语 / Bilingual | 网站延伸选修专题入口（不编入九卷印刷 PDF）/ Web-only elective modules (excluded from printed PDFs). |
| [ecosystem/README.md](../ecosystem/README.md) · [ecosystem/README_EN.md](../ecosystem/README_EN.md) | 中英双语 / Bilingual | **4 + 4 篇** Layer-4 活体生态看板（定价与 TCO、季度选型、27 条 API 退市日历与 7 项法规）/ 4 + 4 Layer-4 live ecosystem boards (pricing/TCO, selection, API sunset calendar, regulations). |
| [schema/](../schema/) | JSON SSOT | 全局计数（`counts_ssot.json`）、语料基准（`datasets_benchmarks_ssot.json`，269 有效项 + `B46` 墓碑）、习题注册（`exercise_registry_v3.json`）、arXiv 白名单（`arxiv_verified_allowlist.json`，898 项）与架构展品（59 件）/ Single-source JSON schemas. |
| [dist/PDF_MANIFEST.json](../dist/PDF_MANIFEST.json) | JSON / Releases | **18 册** `v3.0.0` 九卷精装正式 PDF/UA-1 分发清单（`3,829` 页 / `178.03 MiB`，由 `scripts/download_pdfs.py` 按需校验下载）/ 18-volume `v3.0.0` PDF/UA-1 release manifest. |

---

## 二、维护与审计档案 · Maintainer and Audit Archives

> **读者提示**：以下第 2～6 节面向教材审稿、指标核源与版本发布维护者，包含机器台账、单测校验、六大零幻觉守卫与三档 CI 门禁；初次阅读教程可跳过，仅在核对某项数字来源或参与贡献时查阅。

### 2. 单一事实源与证据总账 · SSOT and Evidence Ledgers

> 以下 `source-authority.md` 与 `benchmark-sources.md` 同样由 `scripts/stage_pages.py` 编译打包进离线发布包供查阅，在角色上偏向证据台账，与上节读者指南分工互补。

| 文档 / Document | 语种 / Lang | 内容与用途 / Scope & Purpose |
|---|---|---|
| [source-authority.md](source-authority.md) | 中英双语 / Bilingual | 覆盖 44 篇主文的编解码器（`Ch17`）、`T-Mimi` 量化与 `vLLM-Omni` 延迟（`Ch22`）及 `Ch32` 图 67(d) 全仓唯一事实源 / Cross-repo SSOT ledger for codec, quantization, and serving latency metrics across all 44 chapters. |
| [benchmark-sources.md](benchmark-sources.md) | 中英双语 / Bilingual | 七组 SOTA 矩阵 1,211 字段原表核对指南，显式区分 `catalog_readings.tsv`（88+88 历史基线）与现行 `datasets_benchmarks_ssot.json`（144 语料 + 125 有效基准 + `B46` 墓碑 = 269 有效项）/ Primary-table verification guide distinguishing historical 88+88 catalog readings from the active 269-item SSOT. |
| [figure-evidence.md](figure-evidence.md) | 中英双语 / Bilingual | 全部 **169 对**双语 PNG（`3,943` 条 `exact`）、**99 份** JSON 报告、**6 张**入口 SVG、**145 对**双语 SVG（98 教学 + 47 架构，21 个渲染脚本）与 **87 张**一手论文原图（54 Tier-1 + 33 Tier-2）的证据索引 / Complete provenance index for 169 PNG pairs, 99 reports, 6 entry SVGs, 145 bilingual SVG pairs, and 87 paper figures. |
| [figure-grayscale.md](figure-grayscale.md) | 中英双语 / Bilingual | 14 张多系列关键插图的无色彩/灰度打印读图指引 / Non-color and grayscale reading guide for 14 dense multi-series figures. |
| [beginner_qa.json](beginner_qa.json) | 中英双语 JSON | 初学者高频自然语言问答索引数据，供静态课程站检索与 `sync_ssot_artifacts.py` 校验 / Bilingual natural-language Q&A index powering static site search. |
| [maintainers/denylist-and-governance.md](maintainers/denylist-and-governance.md) | 中英双语 / Bilingual | 维护者治理总账：21 项清单禁用 + 3 项历史误引永久黑名单（共 24 项守卫）arXiv 黑名单、6 项退役缩写、易错编号正解、18 组仓库迁移与 Guard `N-01` 巡检命令 / Maintainer governance ledger and Guard `N-01` audit commands. |

### 3. 维护者质检与发布手册 · Maintainer QA and Release Playbooks

| 文档 / Document | 语种 / Lang | 内容与用途 / Scope & Purpose |
|---|---|---|
| [bilingual-review.md](bilingual-review.md) | 中英双语 / Bilingual | 双语 **52 篇**（44 主文 + 8 手册）/ **344 节** / **622 显示式**（601 `\tag`）/ **459 表** / **0 异形 TeX** 实时分诊复核规程及历史基线说明 / Bilingual triage playbook for 52 docs (344 sections, 622 displays, 459 tables, 0 divergent TeX) plus archived snapshot notes. |
| [exercise-checks.md](exercise-checks.md) | 中英双语 / Bilingual | v3.0 双命名空间与 `exercise_registry_v3.json` 核验说明：**502** 条 CLI 映射（420 活跃 + 82 归档）/ **1,677** 项字段校验（含 v3 6 包 926 数值）+ **212** 项迁移探针（含 40 核 155 迁移探针），另配 16 道 `CAP-01`–`CAP-16` / Verification manual for 502 CLI mappings (1,677 checks) and 212 transfer probes plus 16 capstones. |
| [pdf-reading-check.md](pdf-reading-check.md) | 简体中文 / ZH | `v3.0.0` 九卷精装 18 册正式 PDF/UA-1（`3,829` 页 / `178.03 MiB`）清单核验、构建比对与 150 DPI 10 页实检记录（中文主本）/ v3.0.0 nine-volume 18-PDF manifest, build comparison, and 10-page 150 DPI visual inspection log (ZH). |
| [pdf-reading-check-en.md](pdf-reading-check-en.md) | English / EN | English companion for v3.0.0 nine-volume 18-PDF verification and reading checks. |
| [errata-2026-12-25.md](errata-2026-12-25.md) | 中英双语 / Bilingual | `v1.0 → v2.0` 历史勘误归档与 18 段真实音频母源实录（保留原档，现行 v3.0.0 基线见本页与 `schema/counts_ssot.json`）/ Archived `v1.0 -> v2.0` errata and 18 real audio masters record. |
| [errata-2026-12-15.md](errata-2026-12-15.md) | 中英双语 / Bilingual | `2026-12-15` 版 49 组修订的历史归档复算入口与适用条件（保留原档）/ Archived reproduction notes for the 49 correction groups from `2026-12-15`. |
| [release-verification.md](release-verification.md) | 中英双语 / Bilingual | `v3.0.0` 全量发布与回退手册：六大零幻觉守卫、三档 CI Profile、145 对 SVG、87 原图、162 WAV + 120 Opus、416 站内 `<audio>`、220 语言栏、95 套 / 1,082 单测、5 营 28 冒烟、S3 零秒 404 发布与 18 册 Releases PDF 验收 / End-to-end v3.0.0 release verification and rollback playbook. |

### 4. 六大零幻觉守卫、核心质量守卫与三档 CI Profile 速查

```bash
# 六大零幻觉守卫（N-01..N-06）
.venv/bin/python scripts/verify_arxiv_ids.py --check                # N-01: 239 文件 / 898 白名单 / 24 黑名单
.venv/bin/python scripts/sync_counts_ssot.py --check                # N-02: 全局计数、269 语料基准与 reports/ 21 文件锁
.venv/bin/python scripts/audit_arithmetic_consistency.py --strict   # N-03: 跨文算术与计数闭合审计
.venv/bin/python scripts/audit_paper_figures.py --strict            # N-04: 87 张一手论文原图（54+33）合规审计
.venv/bin/python scripts/audit_audio_real_bench.py                  # N-05: 120 段真实基准 Opus（20 共享增益组）零孤儿审计
.venv/bin/python scripts/download_pdfs.py --check-manifest          # N-06: dist/PDF_MANIFEST.json 18 册校验

# 核心质量守卫（双语同步、语言栏、题库、图文与单测）
.venv/bin/python scripts/language_bars.py --check                   # 220 份双语语言栏
.venv/bin/python scripts/figure_evidence.py --sync-index --check    # 169 对图索引与宿主同步
.venv/bin/python scripts/style_lint.py --strict && .venv/bin/python scripts/style_lint.py --strict --en
.venv/bin/python scripts/prose_lint_en.py --strict
.venv/bin/python scripts/omni_lab.py workshop smoke                 # 5 营 28 项冒烟（6+5+5+6+6）
.venv/bin/python -m unittest discover -s tests -v                   # 95 套 / 1,082 项单元测试

# 三档 CI Profile（另支持 --profile auto）
.venv/bin/python scripts/run_portable_ci.py --profile zh-dev
.venv/bin/python scripts/run_portable_ci.py --profile ci-headless
.venv/bin/python scripts/run_portable_ci.py --profile full-release
```

### 5. `reports/` 机器可读证据台账（21 文件硬锁：核心 13 份 + 8 份守恒基线）

仓库根目录下的 `reports/` 由 Guard `N-02` 严格锁定为恰好 **21 个文件**：核心 **13 份**离线机器可读证据台账与快照 + **8 份**章节映射与守恒审计基线 JSON（供 `verify_phase2_conservation.py` 与便携 CI 守卫），不得增删或写入过程评审 Markdown：

| 台账文件 / Ledger File | 读写脚本 / Producer & Consumer Scripts | 用途 / Scope & Purpose |
|---|---|---|
| [`quant_part1_data.json`](../reports/quant_part1_data.json) | `scripts/make_quant_part1.py` | 第一组 44 张定量图聚合数值与源码摘要 / Grouped numerical summary for 44 Part-1 quant figures. |
| [`quant_part2_data.json`](../reports/quant_part2_data.json) | `scripts/make_quant_part2.py` | 第二组 55 张定量图聚合数值与源码摘要 / Grouped numerical summary for 55 Part-2 quant figures. |
| [`snapshots/2026-12.json`](../reports/snapshots/2026-12.json) | `scripts/benchmark_evidence.py`、`make_quant_part2.py`、`portable_figure_report_checks.py`、`stage_pages.py` | `2026-12` 基准快照（七组矩阵）/ Seven benchmark matrices snapshot. |
| [`benchmark_sources.json`](../reports/benchmark_sources.json) | `scripts/benchmark_evidence.py`、`asr_plot_data.py`、`portable_figure_report_checks.py`、`stage_pages.py` | 1,211 项快照字段的原表出处、定位与校验状态 / Primary-table provenance for 1,211 snapshot cells. |
| [`benchmark_followup.tsv`](../reports/benchmark_followup.tsv) | `scripts/review_benchmark_cells.py`、`stage_pages.py` | `not_listed` 与 `unmatched` 字段的补查与异口径隔离记录 / Follow-up readings isolating `not_listed` and `unmatched` cells. |
| [`catalog_readings.tsv`](../reports/catalog_readings.tsv) | `scripts/review_benchmark_cells.py`、`scripts/relocate_evidence_lines.py`、`stage_pages.py` | 历史基线：`HB-06` 88 语料（`D01–D88`）与 88 基准（`B01–B88`）逐行核读（现行 269 有效项全集见 `schema/datasets_benchmarks_ssot.json`）/ Historical 88+88 primary-source readings (active 269-item SSOT in `schema/datasets_benchmarks_ssot.json`). |
| [`claim_readings.json`](../reports/claim_readings.json) | `scripts/review_evidence.py`、`scripts/relocate_evidence_lines.py`、`evidence_search.py`、`stage_pages.py` | 命题级原始依据及双语原句 SHA-256 / `reading_sha256` 绑定 / Claim-level primary provenance bound to SHA-256 digests. |
| [`paper_readings.tsv`](../reports/paper_readings.tsv) | `scripts/paper_readings.py`、`scripts/relocate_evidence_lines.py`、`stage_pages.py` | 命题台账外代表 arXiv 编号的双语语境与核读判定（全书白名单见 `schema/arxiv_verified_allowlist.json`，898 项）/ Representative bilingual paper readings (full 898-entry allowlist in `schema/arxiv_verified_allowlist.json`). |
| [`reference_titles.json`](../reports/reference_titles.json) | `scripts/review_evidence.py`、`evidence_search.py`、`stage_pages.py` | arXiv 编号离线题名索引，供课程站检索使用 / Offline arXiv title index powering course-site search. |
| [`upstream_readings.json`](../reports/upstream_readings.json) | `scripts/review_evidence.py`、`evidence_search.py`、`stage_pages.py` | `2026-12-15` 基线 251 仓中 29 仓 49 文件的选段核读（现行 278 锁定仓见 `SOURCES.lock.json` 与 `evidence-review.md`）/ Selected-passage readings for 29 baseline repos (278 active locked repos in `SOURCES.lock.json`). |
| [`bilingual_readings.json`](../reports/bilingual_readings.json) | `scripts/bilingual_triage.py`（历史基线快照） | 早期 34 篇文档 205 对二级节双语核读历史快照（实时 52 篇 / 344 节 / 622 显示式 / 459 表 / 0 异形 TeX 口径见 `bilingual-review.md`）/ Historical 34-doc bilingual snapshot (live 52-doc / 344-section / 0-divergent-TeX status in `bilingual-review.md`). |
| [`bilingual_conditions.tsv`](../reports/bilingual_conditions.tsv) | `scripts/bilingual_triage.py`（历史归档快照） | 历史归档快照（提交 `061d576`/`f81f88c4`，对应重组前章节路径与行号）：记录 1,912 条双语条件与方向线索的逐项判定 / Historical archive snapshot of 1,912 bilingual condition and direction cues. |
| [`replay_duplex.json`](../reports/replay_duplex.json) | `scripts/replay_duplex.py`、`run_portable_ci.py`、`stage_pages.py` | 正文第 18～19 章（底层兼容目录 `ch11`）10 段双声道静音无头浏览器回放 20 项摘要存档 / Archived 20-digest headless-browser stereo mute replay record for Chapters 18–19 (`ch11`). |

### 6. 代理工作流技能 · Agent Workspace Skills

使用代理工作流的维护者可查阅 [`.agents/skills/`](../.agents/skills/) 下的全部 6 套技能：`omni-figure-pipeline`、`omni-chapter-evidence-sync`、`omni-release-and-ci`、`omni-audio-lab-authoring`、`omni-exercises-and-kernels` 与 `omni-upstream-and-benchmarks`。

For maintainers using agent workflows, all six workspace skills live in [`.agents/skills/`](../.agents/skills/): `omni-figure-pipeline`, `omni-chapter-evidence-sync`, `omni-release-and-ci`, `omni-audio-lab-authoring`, `omni-exercises-and-kernels`, and `omni-upstream-and-benchmarks`.
