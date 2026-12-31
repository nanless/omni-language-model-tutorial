# 双语课程发布与回退（v3.0.0）

[English](#english)

教材构建保留三种独立证据：教学数值由手算、外部原表或独立算法核对；站点与分卷 PDF 的输入摘要用于判定材料是否同步；发布目录与 `dist/PDF_MANIFEST.json` 中的逐文件 SHA-256 用于确认传输后交付的整套文件。即使文件字节完全一致，仍须单独核查内容正确性。

当前 `v3.0.0` 全量验收规模（单一权威源见 [`schema/counts_ssot.json`](../schema/counts_ssot.json) 与 [`dist/PDF_MANIFEST.json`](../dist/PDF_MANIFEST.json)）：

- **视觉资产**：**169 对双语自绘 PNG**（99 定量 + 70 概念）、**145 对双语 SVG**（98 对教学示意图 + 47 对原生双语架构图 `svg_arch_*.svg`，21 个渲染脚本）、**87 张一手论文原图**（54 张 Tier-1 + 33 张 Tier-2，经 `audit_paper_figures.py --strict` 审计）与 **99 份 JSON 数值报告**（729 条数值路径与 54 项领域预言机）；
- **音频资产**：**162 段随仓 WAV**（18 段母源 + 9 段 LibriVox + 112 段章节对照 + 23 段 Audio Pack v2）+ **120 段真实基准 Opus**（20 共享增益组，经 `audit_audio_real_bench.py` 零孤儿守卫）；每座静态课程站共渲染 **416 个 `<audio>` 播放器**；
- **文本、公式与双语对齐**：**44 + 44 篇主文**、**38 + 38 册独立题解**（420 活跃 CLI 题 + 82 归档 = 502 映射 / 1,677 字段校验 + 212 迁移探针）、**16 + 16 道 CAP 大题**、**8 + 8 篇研究手册**、**1 + 1 篇网站延伸页**与 **4 + 4 篇生态看板**；**220 份双语语言栏**；单语 `\tag` 编号公式计 **590 处正文** / **867 处（含题解）** / **878 处（含手册）**，90 个公式命名空间零撞号；双语分诊实测 52 篇文档 / 344 节 / 622 显示式 / 459 表 / `0` 异形 TeX；
- **代码、单测与站点**：**95 套测试模块 / 1,082 项单元测试**（`tests/`）+ **5 座零 GPU 实战营 / 28 项冒烟测试**（`workshops/`：`6+5+5+6+6`）；每座静态站 **101 活页 + 73 条一跳兼容重定向 = 174 HTML**（含四大工作台 `labs.html` / `architectures.html` / `ecosystem.html` / `glossary.html`），全站与便携首页同步支持 9 档页面内容整体缩放（`70%～150%`、`Alt+-/=/0`、`localStorage.omni_content_zoom` 跨页记忆与打印自动复位）；
- **九卷精装 PDF/UA-1（GitHub Releases `v3.0.0`）**：**18 册正式 PDF/UA-1**（中文 9 卷 `1,839 页 / 96.72 MiB` + 英文 9 卷 `1,990 页 / 81.31 MiB` = **`3,829 页 / 178.03 MiB`**），由 `dist/PDF_MANIFEST.json` 锚定全部 SHA-256 与不可变发布 URL（详见[九卷精装 PDF 阅读验收记录](pdf-reading-check.md)与 [English Reading Checks](pdf-reading-check-en.md)）。`quality_check{,_en}.py` 默认启用 `--strict-deep-links`，`prose_lint_en.py` 默认启用 `--strict-fragments`。

## 1　六大零幻觉守卫与全量离线核验

在仓库根目录使用 `.venv` 执行。未指定 `--verify-remote` 的校验仅读本地文件（Windows 将 `.venv/bin/python` 换为 `.venv\Scripts\python.exe`）。

~~~sh
# 六大零幻觉守卫（N-01..N-06）
.venv/bin/python scripts/verify_arxiv_ids.py --check
.venv/bin/python scripts/sync_counts_ssot.py --check
.venv/bin/python scripts/audit_arithmetic_consistency.py --strict
.venv/bin/python scripts/audit_paper_figures.py --strict
.venv/bin/python scripts/audit_audio_real_bench.py
.venv/bin/python scripts/download_pdfs.py --check-manifest

# 习题、双语、证据、插图、音频与文风专项核验
.venv/bin/python scripts/check_exercise_catalog.py --run
.venv/bin/python scripts/review_exercises.py --verify --json > /dev/null
.venv/bin/python scripts/review_exercises.py --transfer
.venv/bin/python scripts/review_bilingual.py
.venv/bin/python scripts/bilingual_triage.py
.venv/bin/python scripts/review_evidence.py --check
.venv/bin/python scripts/benchmark_evidence.py
.venv/bin/python scripts/review_benchmark_cells.py
.venv/bin/python scripts/figure_evidence.py --sync-index --check
.venv/bin/python scripts/portable_figure_report_checks.py
.venv/bin/python scripts/audit_figure_layout.py --lang both --fail-on-error
.venv/bin/python scripts/svg_kit/build_all.py --check
.venv/bin/python scripts/make_svgs_en.py --check
.venv/bin/python scripts/audit_audio_inventory.py
.venv/bin/python scripts/build_audio_pack_v2.py --check
.venv/bin/python scripts/audit_audio_v2.py
.venv/bin/python scripts/sync_ssot_artifacts.py --check
.venv/bin/python scripts/language_bars.py --check
.venv/bin/python scripts/style_lint.py --strict
.venv/bin/python scripts/style_lint.py --strict --en
.venv/bin/python scripts/prose_lint_en.py --strict
~~~

- 双语审阅脚本列出需要人工判断的候选。核查定义位置、比较条件、单位和数字所指的对象，保留合理的翻译差异。一个测试不能代替对整节前提的核实。
- 练习采用 v3.0 双命名空间（正文题号 `E01..E40` 与底层 CLI 键分离，统一注册在 `schema/exercise_registry_v3.json`）。先对题面输入，后改一个参数，分别记录预期和实际结果。
- 评测快照逐格索引可加 `--tsv` 导出。`table_checked` 表示有独立表格校对值，`protocol_only` 表示只有协议或来源线索，`missing` 表示原始字段为空。不同面板、预算或版本的分数不得自动排序。
- 每次上游变更都应重看接口、模型与相应授权材料。未执行的模型标为未运行。实机与听测按[独立记录表](audio-listening.md)处理，未得到实测结果时只说明演示行为。
- 排版审计默认以 `--fail-on-error` 校验版面与重叠；加可选参数 `--strict-font-floor` 可对 A4 有效打印字号底线（`< 4.5 pt`）严格报错，单图排查可加 `--only <figID> --errors-only`。

## 2　三档 CI Profile、站点重建与本地双进程九卷 PDF 构建

按[生成脚本索引](../scripts/README.md)自上游向下游重建：音频与真声基准 → 定量/概念图与 145 对 SVG → 双语静态课程站（各 `101` 活页 + `73` 重定向 = `174` HTML）→ 便携介绍页 → 本地九卷正式 PDF。**本地交互式正式 PDF 构建一律采用独立双进程并行**，各自通过 `dist/.publication.lock` 原子提交（`--fast` 仅限草稿，正式发布禁传）。

~~~sh
# 双语静态站与便携首页检查
.venv/bin/python scripts/build_site.py && .venv/bin/python scripts/build_site_en.py
.venv/bin/python scripts/course_home/export_portable.py --check
.venv/bin/python scripts/course_home_en/export_portable.py --check

# 本地独立双进程并行构建 18 册正式 PDF/UA-1
.venv/bin/python scripts/build_pdf.py --volume all --build-date 2026-12-25 &
.venv/bin/python scripts/build_pdf_en.py --volume all --build-date 2026-12-25 &
wait

# 三档 CI Profile（另支持 --profile auto）
.venv/bin/python scripts/run_portable_ci.py --profile zh-dev         # 中文主干快速本地开发验收
.venv/bin/python scripts/run_portable_ci.py --profile ci-headless    # 无头 CI 全量门禁（不含本地二进制 PDF）
.venv/bin/python scripts/run_portable_ci.py --profile full-release   # 发布全量门禁（含 release-manifest 与完整验收）

# 独立验证 5 座实战营冒烟（28 项：6+5+5+6+6）与全部 95 套单元测试（1,082 项）
.venv/bin/python scripts/omni_lab.py workshop smoke
.venv/bin/python -m unittest discover -s tests -v
~~~

`build_pdf.py`、`build_pdf_en.py` 与 `run_portable_ci.py` 任何一步失败都必须保留实际非零退出码。执行 `run_portable_ci.py` 时须区分数值精度失败与主机高负载时的墙钟超时，不得删除耗时断言或缩小数据量来掩盖失败。跨环境单元测试 `skipped` 数量存在预期差异：含按需字体的本机 macOS 桌面环境为 `skipped=0`；无按需字体的 Linux/macOS CI 为 `skipped=1`；Windows CI 因额外跳过 1 项 POSIX 权限测试为 `skipped=2`。

## 3　S3 零秒 404 发布顺序、`release-manifest` 验收与回退演练

由于 18 册正式 PDF 通过 GitHub Releases 不可变标签分发，静态站与 `README` 均按 `dist/PDF_MANIFEST.json` 指向对应 Release 资产，上线必须严格遵循 **S3 零秒 404 发布顺序**：

1. **先发不可变 Release 资产**：创建目标版本标签（如 `v3.0.0`），上传全部 18 册正式 PDF/UA-1 与校验清单，确保所有 `release_url` 均可公开 `HEAD`/`GET` 返回 HTTP `200`；
2. **校验远端与清单一致性**：在本地或 CI 执行 `release-manifest` 双语门禁与远端 18 册字节/可达性实测：
   ~~~sh
   .venv/bin/python scripts/quality_check.py --pdf-mode release-manifest
   .venv/bin/python scripts/quality_check_en.py --pdf-mode release-manifest
   .venv/bin/python scripts/download_pdfs.py --verify-remote --lang both
   ~~~
3. **再推送 Pages 暂存目录与清单记录**：确认 18 册 Release 资产全部可达后再切换 GitHub Pages 暂存发布，消除用户点击 PDF 链接遇到 404 的窗口期：
   ~~~sh
   .venv/bin/python scripts/stage_pages.py /path/to/empty-candidate
   .venv/bin/python scripts/release_record.py /path/to/empty-candidate /path/to/candidate.json --create
   ~~~

**回退演练**：上一版静态暂存目录与可信清单必须分别保留。恢复到独立目录后执行下列命令，并依次注入缺失文件、内容篡改文件与多余文件，三次均应失败；确认全套文件集合与哈希匹配，且抽查音频、书签、语言切换与 `PDF_MANIFEST.json` 链接全部通过后，再按发布权限切换。禁止混拼旧图与新 PDF；回退无需改写 Git 历史。

~~~sh
.venv/bin/python scripts/release_record.py /path/to/restored-bundle /path/to/previous.json
.venv/bin/python scripts/stage_pages.py /path/to/restored-bundle --check
~~~

## English

Each `v3.0.0` release relies on three independent layers of evidence: hand- or source-verified instructional numbers, input digests confirming synced sites and PDFs, and per-file SHA-256 manifests (`release_record.py` and `dist/PDF_MANIFEST.json`). Identical bytes still require content review.

Current verified `v3.0.0` scope (anchored in [`schema/counts_ssot.json`](../schema/counts_ssot.json) and [`dist/PDF_MANIFEST.json`](../dist/PDF_MANIFEST.json)):

- **Visuals & Audio**: **169 bilingual self-drawn PNG pairs** (99 quant + 70 concept), **145 bilingual SVG pairs** (98 pedagogical + 47 native architecture `svg_arch_*.svg` across 21 renderers), **87 primary paper figures** (54 Tier-1 + 33 Tier-2 audited by `audit_paper_figures.py --strict`), **99 JSON numerical reports** (729 paths and 54 domain oracles), and **162 bundled WAVs** plus **120 real-benchmark Opus clips** (20 shared-gain groups guarded by `audit_audio_real_bench.py`; **416** `<audio>` players per static site).
- **Text, Equations & Tests**: **220 bilingual language-bar documents**, **590** main-text `\tag` equations (**867** including workbooks / **878** including handbooks across 90 disjoint namespaces), **52** bilingual-triage docs (`344` sections / `622` displays / `459` tables / `0` divergent TeX), and **95 unit-test modules / 1,082 unit tests** plus **5 workshops / 28 smoke tests** (`6+5+5+6+6`).
- **Sites & PDFs**: **101 live pages + 73 redirects = 174 HTML** per static site with 9-step site-wide content zoom (`70%–150%`, `Alt+-/=/0`, `localStorage.omni_content_zoom` persistence, portable-homepage sync, and print reset), and **18 official `v3.0.0` GitHub Releases PDF/UA-1 volumes** (Chinese 9 volumes `1,839 pages / 96.72 MiB` + English 9 volumes `1,990 pages / 81.31 MiB` = **`3,829 pages / 178.03 MiB`**, see [pdf-reading-check-en.md](pdf-reading-check-en.md)).

Run all six zero-hallucination guards (`N-01` `verify_arxiv_ids.py --check`, `N-02` `sync_counts_ssot.py --check`, `N-03` `audit_arithmetic_consistency.py --strict`, `N-04` `audit_paper_figures.py --strict`, `N-05` `audit_audio_real_bench.py`, and `N-06` `download_pdfs.py --check-manifest`) alongside Section 1 verification scripts before rebuilding. `quality_check{,_en}.py` enforces `--strict-deep-links` and `prose_lint_en.py` enforces `--strict-fragments` by default.

Rebuild upstream assets before both static sites (`174` HTML each), portable intros, and local PDFs. Local interactive official PDF builds must launch `build_pdf.py --volume all` and `build_pdf_en.py --volume all` as two fault-isolated parallel processes (`--fast` is draft-only).

Use the three portable CI profiles (`--profile zh-dev`, `--profile ci-headless`, `--profile full-release`) and preserve actual non-zero exit codes. Expected `skipped` counts across the `1,082`-test suite vary by environment (`skipped=0` on desktop macOS with on-demand fonts, `skipped=1` on headless Linux/macOS CI, `skipped=2` on Windows CI).

For **S3 zero-second-404 publishing**, publish the immutable `v3.0.0` GitHub Release with all 18 PDF/UA-1 assets first, verify reachability and manifest integrity via `quality_check{,_en}.py --pdf-mode release-manifest` and `download_pdfs.py --verify-remote --lang both`, and only then stage and switch GitHub Pages. Archive each candidate's `release_record.py` manifest separately and run missing-, modified-, and extra-file rollback drills in an isolated directory before switching live deployments.
