# 双语课程发布与回退

[English](#english)

教材构建要保留三种独立证据。教学数值由手算、外部原表或独立算法核对。站点和合订本的输入摘要用来判断材料是否同步。发布目录里的逐文件 SHA-256 用来确认传输后交付的整套文件。即使文件字节相同，也仍须单独检查内容是否正确。

当前全量验收规模：**169 对双语插图**（99 定量 + 70 概念）、**92 对双语 SVG**（45 对教学示意图 + 47 对原生双语架构图 `svg_arch_*.svg`）、**99 份 JSON 数值报告**（729 条数值路径与 54 项领域预言机）、**162 段随仓 WAV**（18 段母源 + 9 段 LibriVox + 112 段章节对照 + 23 段 Audio Pack v2；每站活页 315 个 `<audio>` 播放器：首页 12 + 正文与附录 269 + 手册 6 + 习题册 5 + 实验室大厅 23）、**140 份（70 对）双语语言栏文档**、**441 处单编号 `\tag{c-k}` 正文公式 + 第 15 章 3 处聚合分组 `\tag`（共 444 处正文 `\tag`；门禁下限 `min_equations: 420`）**、**2,930 项实时 SHA-256 校验**、**86 套 / 896 项单元测试**（`tests/`）+ **4 营 / 20 项实战营冒烟测试**（`workshops/`：`6+3+5+6`），以及 `2026-12-25` 正式 PDF/UA 三卷精装出版物（6 册分卷 + 2 份与卷一逐字节一致的默认兼容主册 `dist/omni-lm-tutorial{,-en}.pdf`：中文卷一 `450 页 / 26.82 MiB / 430 书签`、卷二 `253 页 / 11.21 MiB / 239 书签`、卷三 `309 页 / 9.36 MiB / 95 书签`，合计 **1,012 页 / 47.39 MiB / 764 书签 / 8,952 公式**；英文卷一 `481 页 / 23.46 MiB / 430 书签`、卷二 `267 页 / 9.08 MiB / 239 书签`、卷三 `319 页 / 8.35 MiB / 95 书签`，合计 **1,067 页 / 40.90 MiB / 764 书签 / 8,897 公式**；视觉与读屏核对见[三卷精装 PDF 阅读验收记录](pdf-reading-check.md)与 [Reading checks for the three-volume PDF editions](pdf-reading-check-en.md)）。`quality_check{,_en}.py` 默认启用 `--strict-deep-links`，`prose_lint_en.py` 默认启用 `--strict-fragments`（降级诊断需显式传 `--no-strict-*`）。

## 1　修订前确定来源，分开实测与示例

从仓库根目录运行下列命令。未指定网络来源的校验只读本地文件。用当前虚拟环境执行，Windows 将 Python 路径换为 .venv 下的 Scripts/python.exe。

~~~sh
.venv/bin/python scripts/check_exercise_catalog.py --run
.venv/bin/python scripts/review_exercises.py --transfer
.venv/bin/python scripts/review_bilingual.py
.venv/bin/python scripts/bilingual_triage.py
.venv/bin/python scripts/review_evidence.py --check
.venv/bin/python scripts/benchmark_evidence.py
.venv/bin/python scripts/review_benchmark_cells.py
.venv/bin/python scripts/figure_evidence.py
.venv/bin/python scripts/portable_figure_report_checks.py
.venv/bin/python scripts/audit_figure_layout.py --lang both --fail-on-error
.venv/bin/python scripts/audit_audio_inventory.py
.venv/bin/python scripts/build_audio_pack_v2.py --check
.venv/bin/python scripts/audit_audio_v2.py
.venv/bin/python scripts/sync_ssot_artifacts.py --check
.venv/bin/python scripts/language_bars.py --check
.venv/bin/python scripts/prose_lint_en.py --strict
~~~

- 双语审阅脚本列出需要人工判断的候选。核查定义位置、比较条件、单位和数字所指的对象，保留合理的翻译差异。一个测试不能代替对整节前提的核实。
- 练习的正文题号、运行主键和命令别名分开。终端目录的 textbook_ids 为空表示程序扩展。先对题面输入，后改一个参数，分别记录预期和实际结果。附录 B 的合并卡片不能用另一个同名键覆盖。
- 评测快照逐格索引可加 --tsv 与文件名导出。table_checked 表示该列有独立表格校对值，protocol_only 表示只有协议或来源线索，missing 表示原始字段为空。数量含参数和空值字段。不同面板、预算或版本的分数不得自动排序。
- 首包时间按模型、并发和阶段登记。[Qwen3-TTS 表 2](https://arxiv.org/html/2601.15621v1) 的 12 Hz 1.7B 分别为 97+4、190+5、328+5 ms。图 19 第一柱是分解示意。图 66 中图的七点是示意序列，图旁的相关系数来自另一项评测，不能用来校准练习中的八个观测。
- 每次上游变更都应重看接口、模型与相应授权材料。未执行的模型标为未运行。实机与听测按[独立记录表](audio-listening.md)处理，未得到实测结果时只说明演示行为。
- 排版审计默认以 `--fail-on-error` 校验版面与重叠；加可选参数 `--strict-font-floor` 可对 A4 有效打印字号底线（`< 4.5 pt`）严格报错，单图排查可加 `--only <figID> --errors-only`。

## 2　按实际消费关系重建

在独立工作目录保留旧版的提交、构建日期和验收记录。按[生成脚本索引](../scripts/README.md)重建音频、定量图、概念图和英文图。插图摘要覆盖图源及声明的依赖，第二组定量图额外扫描本地核心实现的传递导入。改总翻译表后须重建英文全套。

生成两站（各 62 活页 + 28 重定向 = 90 HTML，含四大工作台 `labs.html` / `architectures.html` / `ecosystem.html` / `glossary.html`）后再导出便携介绍。与 [`AGENTS.md`](../AGENTS.md) 保持一致，**本地交互式正式 PDF 构建一律采用独立双进程并行**，各自通过 `dist/.publication.lock` 原子提交，避免单边失败导致共用暂存目录中的另一语种成品被清理；`scripts/build_pdf_both.py` 仅限于无状态 CI 工作流（如 `.github/workflows/candidate.yml`）。生成后按[三卷精装 PDF 阅读验收记录](pdf-reading-check.md)与 [Reading checks for the three-volume PDF editions](pdf-reading-check-en.md)留存抽查记录与版本比对 JSON。草稿（`--fast`）不用于正式验收。构建期间若同一组输入变化，重新构建受影响的版本。

~~~sh
.venv/bin/python scripts/build_pdf.py --volume all --build-date 2026-12-25 &
.venv/bin/python scripts/build_pdf_en.py --volume all --build-date 2026-12-25 &
wait
.venv/bin/python scripts/run_portable_ci.py
.venv/bin/python scripts/omni_lab.py workshop smoke
.venv/bin/python scripts/stage_pages.py /path/to/empty-candidate
.venv/bin/python scripts/release_record.py /path/to/empty-candidate /path/to/candidate.json --create
~~~

`build_pdf.py`、`build_pdf_en.py` 与 `run_portable_ci.py` 任何一步失败都要保留实际非零退出码。执行 `run_portable_ci.py` 时须区分数值精度失败与主机高负载时的墙钟超时。复测性能时记录设备、进程用时、墙钟与并行任务，不得删除耗时断言、缩小数据量或用 CPU 时间替换墙钟来让失败消失。

运行全量 896 项单元测试（86 套）、140 份（70 对）双语语言栏校验与 20 项实战营冒烟测试（4 套：`6+3+5+6`）时，跨环境 `skipped` 数量存在预期差异：作者本机 macOS 桌面环境（含按需字体与 POSIX 权限支持）为 `skipped=0`；无按需字体的 Linux/macOS CI 为 `skipped=1`；Windows CI 因额外跳过 1 项 POSIX 权限测试为 `skipped=2`。

## 3　发布与回退演练

Pages 只上传暂存目录。工作流在上传前按文件和片段检查内部引用，把候选的精确文件清单另存为同一运行的独立附件。上一版文件副本与可信清单必须分别保留。记录包含生成时的提交和工作区跟踪文件状态。正式版本应来自干净提交。保留 CI 运行链接及附件，不能把尚未验收的快照登记为可回退版本。

~~~sh
.venv/bin/python scripts/release_record.py /path/to/restored-bundle /path/to/previous.json
.venv/bin/python scripts/stage_pages.py /path/to/restored-bundle --check
~~~

恢复到独立目录并与上一版记录比对。先注入缺失的英文 PDF，再换上一份内容不同的同名文件，最后加入多余文件。三次都应失败。恢复全套后验证文件集合及哈希，抽查音频、书签和语言切换，通过后才能按发布权限切换。不要把旧图和新 PDF 拼成一个版本。回退无需改写提交历史。

## English

Each release relies on three independent checks: hand- or source-verified instructional numbers, input digests confirming synced sites and bound PDFs, and per-file SHA-256 manifests for the staged bundle. Identical bytes still require content review.

Before rebuilding, run the local verification scripts in Section 1 from the repository root. The suite covers 169 bilingual figure pairs, 92 bilingual SVG pairs (45 pedagogical + 47 native architecture `svg_arch_*.svg`), 99 JSON numerical reports (729 paths and 54 domain oracles), 162 bundled WAVs (18 masters + 9 LibriVox + 112 chapter audition + 23 Audio Pack v2; 315 `<audio>` players per site: 12 homepage + 269 chapters & appendices + 6 handbooks + 5 workbooks + 23 labs hub), 140 bilingual language-bar documents (70 pairs), 441 unique single-numbered `\tag{c-k}` main-text equations plus 3 grouped-tag blocks in Ch. 15 (444 total main-text `\tag` occurrences; gate floor `min_equations: 420`), 2,930 live SHA-256 checks, 896 unit tests across 86 modules plus 20 workshop smoke tests (`6+3+5+6`) across 4 workshops, default strict gates (`--strict-deep-links` in `quality_check{,_en}.py` and `--strict-fragments` in `prose_lint_en.py`, pass `--no-strict-*` for audit-only diagnostics), and the `2026-12-25` three-volume PDF/UA editions (6 volumes plus 2 default compatible files `dist/omni-lm-tutorial{,-en}.pdf` byte-identical to Vol. I: Chinese 450/253/309 pages, total 1,012 pages / 47.39 MiB / 764 bookmarks / 8,952 formulas; English 481/267/319 pages, total 1,067 pages / 40.90 MiB / 764 bookmarks / 8,897 formulas). Log live hardware or listening checks separately in [audio-listening.md](audio-listening.md#english).

For figure layout audits, `scripts/audit_figure_layout.py --lang both --fail-on-error` is the baseline gate. Pass `--strict-font-floor` optionally for strict `< 4.5 pt` A4 effective print font checks, or `--only <figID> --errors-only` for a single figure.

Rebuild upstream assets before both static sites (62 live pages + 28 redirects = 90 HTML each, including four workbenches `labs.html`, `architectures.html`, `ecosystem.html`, and `glossary.html`), portable intros, and official PDFs. Consistent with [`AGENTS_EN.md`](../AGENTS_EN.md), **local interactive release builds MUST launch `build_pdf.py` and `build_pdf_en.py` as two fault-isolated parallel processes** (each committing via `dist/.publication.lock`; `--fast` is draft-only), reserving `build_pdf_both.py` strictly for stateless CI workflows such as `.github/workflows/candidate.yml`. Record visual and screen-reader checks in [pdf-reading-check-en.md](pdf-reading-check-en.md). Both PDF builders and `run_portable_ci.py` must preserve actual non-zero exit codes.

When `run_portable_ci.py` fails, separate numerical accuracy regressions from wall-clock timeouts under host load. Record hardware, process time, wall clock, and concurrent load on reruns instead of dropping timing assertions or shrinking inputs. Expected `skipped` counts across the 896-test suite (86 modules, alongside 140 bilingual language-bar checks across 70 pairs and 20 workshop smoke tests) vary by environment: `skipped=0` on the author's local macOS desktop, `skipped=1` on Linux/macOS CI runners without on-demand font packs, and `skipped=2` on Windows CI runners (which also skip one POSIX-permission test).

Stage only the candidate bundle to GitHub Pages and archive its `release_record.py` manifest separately from the previous release. Verify rollback in an isolated directory with missing, modified, and extra file drills before switching live deployments.
