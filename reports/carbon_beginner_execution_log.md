# Phase 0 施工与回归验证日志（`carbon_beginner_execution_log.md`）

- **记录时间**：`2026-12-20`（含监工第 1 轮验收返工与全门禁终态闭环落盘）
- **执行角色**：Assistant `Carbon`
- **基线提交**：`main` @ `71de4bfc83f7957d9b27f926bcc03458609a3028`（工作区零未授权提交，未执行 `git add` / `git commit` / `git push` / `git branch`）
- **锁定的主管架构裁决（全程遵循）**：
  - **D1 (`v1.x`)**：保持 `04 → 05 → 06` 物理章节编号与文件名不变；后续在 Phase 2 编辑 `Ch04 §4.0` 时显式引导零基础读者按 **`Ch05（单任务听写）→ Ch04（多流合脑）→ Ch06（发声）`** 阅读（严禁写成 `05→06→04`）。
  - **D2（方案 A）**：仅在后续 Phase 2 将吸收态掩码扩散 / `Flow-GRPO` 的掩码时间参数改记为 `\tau_{\mathrm{mask}}` 并同步 `fig73/133`；前向 `OT-CFM / LSD` 流匹配积分时间 `\tau` 全书保持不动。
  - **D3**：保留历史 PNG 文件名前缀，仅在后续图件阶段修正视觉内容；所有非 Stage A 实锤候选缺陷须先核对一手源码或文献后再改。

## 1. Phase 0 授权施工范围与逐项落实清单

本次施工严格限制在主管授权的四项基础底座、学生填空台改造，以及监工第 1 轮返工授权就地同步刷新的合法衍生构建产物（`site/`、`site_en/`、由 `cli_runner.py` 摘要联动的 Part-2 图件溯源报告与重渲图、双语正式 `dist/*.pdf`）内；**零触碰**正文 Markdown（`chapters/`、`chapters_en/`、`research/`、`docs/`）、图件视觉设计、WAV 音频、`core/` 参考算法逻辑及已入库的审计/规划报告。

### ① 构建器底座（`scripts/build_pdf.py`、`scripts/build_site.py` 及测试）
1. **`scripts/build_pdf.py`（最小化新增 `data-pdf-mode="open-compact"` 打印排版模式，保留既有提示框 `auto` 跨页基线）**：
   - 在 `PDF_CSS` 常规样式与 `@media print` 中同步新增 `details[data-pdf-mode="open-compact"]` 规则：`font-size: 9pt; line-height: 1.42`（内部表格与代码块 `8.5pt`），`break-inside: auto; page-break-inside: auto; orphans: 3; widows: 3` 允许跨页排布长篇选读深潜框而不撑出整页空白，同时保持 `> summary` `break-after: avoid; page-break-after: avoid` 防止标题孤行。
   - **首轮发现问题 → 返工终态**：首轮曾将普通提示框选择器收紧为 `.tutorial-hint-box:not([data-pdf-mode="open-compact"]) { avoid }`；按监工第 1 轮返工要求已撤销该非 compact 变更，100% 恢复基线对所有普通 `.tutorial-hint-box` / `details` 的 `break-inside: auto; page-break-inside: auto;` 自然跨页行为，杜绝引入新大留白回归。
   - 保持 `force_open_pdf_details` 与 PDF/UA-1 标签映射（`/Details -> /Sect`、`/Summary -> /P`）100% 兼容。
2. **`scripts/build_site.py`（修复 `BGP-UX-A01` 顶部导航栏术语表链接）**：
   - 将 `render_topbar()` 中 `glossary_href` 由原先指向附录小节的 `f"{prefix}20_appendix-symbols-math.html#sec-20-3"` 更新为：
     - 中文站：`f"{lab_prefix}docs/glossary.md"`（根目录为 `../docs/glossary.md`，`research/` 子目录为 `../../docs/glossary.md`）；
     - 英文站：`f"{lab_prefix}docs/glossary.md#english"`（根目录为 `../docs/glossary.md#english`，`research/` 子目录为 `../../docs/glossary.md#english`）。
   - 与首页 `site/index.html` 既有约定一致，且经 `scripts/stage_pages.py::guide_links()` 自动改写为 `docs/glossary.html` 与 `docs/glossary.html#english`。
3. **新增单元测试（`tests/test_build_site_and_pdf.py`）**：
   - 新增 `test_pdf_details_open_compact_mode_css_and_force_open`（同时锁定新增 `open-compact` 紧凑跨页规则与既有普通 `.tutorial-hint-box` 的 `auto` 基线行为不被改坏）与 `test_render_topbar_glossary_href_bilingual_and_stage_pages_rewrite`，未弱化任何既有断言。

### ② CLI 学生报错与模式体验（`codes/chapters/ch00/cli_runner.py` 及测试）
1. **`--check-student` 自动启用 `student` 模式与冲突拦截**：
   - 核实 `ChapterCLI.run()` 在省略 `--mode` 时传入 `--check-student` 会自动切换 `effective_mode = "student"`，并在显式传入 `--mode ref --check-student` 时以退出码 `2` 报错提示；同步更新 `--check-student` 参数帮助说明以明确该行为。
2. **运行时异常精确文件/行号提取与取消 160 字符截断**：
   - 引入标准库 `traceback`（保持 `cli_runner.py` 纯标准库零第三方依赖不变量），新增 `_normalize_tb_path()` 与 `_extract_runtime_error_details()`。
   - 替换原先 `f"{type(exc).__name__}: {exc}"[:160]` 截断逻辑，在 JSON 与中英文终端卡片中完整保留未截断异常消息，并输出 `error_file`、`error_line`、`error_location`（如 `codes/chapters/ch03/student/stubs.py:144`）、触发异常的源码行 `error_source` 以及内部辅助函数帧 `error_inner_location`（若存在），同时**绝不输出** `"Traceback (most recent call last)"` 原始多行栈，100% 满足 `test_student_stubs.py` 零栈泄露与零答案泄露门禁。
3. **新增单元测试（`tests/test_cli_runner.py`）**：
   - 新增 `TestStudentCheckAndRuntimeErrorDetails`，覆盖 `--check-student` 免 `--mode` 自动切换、`--mode ref --check-student` 退出码 `2` 拒绝，以及超 200 字符异常消息与精确行号/源码行提取测试。

### ③ `ch11` 全双工五态机默认参数对齐（`codes/chapters/ch11/student/stubs.py` + `codes/chapters/ch11/student/__init__.py`）
- 将 `todo_e11_05_duplex_five_state_fsm` 的默认参数由 `int_thresh: float = 0.65, sys_turn_frames: int = 14` 修正为 `int_thresh: float = 0.60, sys_turn_frames: int = 12`，与函数文档字符串、第 11 章 `§11.1.3` 正文契约以及参考实现 `codes/chapters/ch11/core/duplex_state_machine.py` 完全对齐。
- 同步更新 `codes/chapters/ch11/student/__init__.py` 中的 `_ref_e11_05`、`_call_e11_05` 与 `ParamSpec("int_thresh", "float", 0.60, ...)`。

### ④ 全书 20 章学生填空模板去剧透与 `shape/dtype` 契约加固（`codes/chapters/ch00..ch19/student/stubs.py`）
- 对 `ch00` 至 `ch19` 全部 **20 个** `student/stubs.py` 文件（共 **48 个** `todo_*` 填空函数）完成系统性清扫：
  - 彻底剥离 `equation=`、`hint_zh=`、`hint_en=` 及文档字符串中直接粘贴的 Python/NumPy 参考实现表达式（涵盖 `ch00`、`ch02`、`ch03`、`ch05`、`ch08`、`ch09`、`ch11`、`ch12`、`ch13`、`ch15`、`ch17`、`ch18`、`ch19` 等全部剧透点），统一改写为概念级分步思路 + 教材公式编号 `Eq. (X-Y)` 引用。
  - 全面补齐输入张量/序列的 `shape`、`dtype`、返回值字典键名与标量类型、随机数生成器（RNG）采样顺序、浮点舍入位数及空集/零方差/静音除零等边界契约。
  - 严守英文字符串零中文字符（Zero-CJK in `equation` / `hint_en` / `expected_contract`）、零 `core` 模块导入、零超 4 位小数魔法常数等全部 AST 门禁。

## 2. 注入异常实测与 CLI 行为核验记录

在 `codes/chapters/ch03/student/stubs.py` 的 `todo_e03_11_codec_bitrate_bps`（第 144 行）临时注入 `_bad = 1 / 0  # injected failure test`，不带 `--mode` 直接运行 `--check-student --exercise E03-11`，实测输出如下（测后立即无损恢复原文件并校验 SHA-256 一致：`ff679574f004f1e472760a75b8a60021a6fe9023594558953e9595e96f70e710`）：

```text
[E03-11] [RUNTIME_ERROR] [T3 Code Lab] Mimi, Qwen and Four Single-Stream Bitrates
  Target: codes/chapters/ch03/student/stubs.py::todo_e03_11_codec_bitrate_bps
  Equations: Eq. 3-11, Eq. 3-21
  --------------------------------------------------------------------------
  Error: ZeroDivisionError: division by zero
  Location: codes/chapters/ch03/student/stubs.py:144 (line 144)
  Source: _bad = 1 / 0  # injected failure test
  Hint: Bitrate equals frame rate multiplied by the sum of log2(V_q) across active codebooks.
```

同时验证 `--mode ref --check-student` 冲突拦截：
- `python3 -m codes.chapters.ch11.chapter11_experiments --mode ref --check-student --exercise E11-05 --lang en` → 退出码 `2`，输出 `Cannot combine --mode ref with --check-student. Omit --mode ref or use --mode student --check-student.`。

## 3. 监工第 1 轮返工闭环与全仓 73 套件 / PDF / 双语质量门禁终态结果

### 3.1 历史演进记录（首轮检出 3 类衍生指纹失效 → 第 1 轮返工就地闭环 → 当前全绿终态）
- **首轮状态回顾（已全部修复闭环，非当前状态）**：首轮仅修改 26 个源码/测试文件时，未同步重建受 `scripts/build_site.py`、`codes/chapters/ch00/cli_runner.py`、`scripts/build_pdf.py` 输入指纹联动影响的预构建衍生资产，导致 `test_phase2_regressions`（`site{,_en}/search_index.js` 的 `site_digest`）、`test_quality_gates_adversarial`（5 份 Part-2 图件溯源 JSON 的 `cli_runner.py` SHA-256）及 `test_phase5_pdf_regressions`（`dist/*.pdf` 的 `/SourceDigest`）三类新鲜度门禁忠实告警。
- **监工第 1 轮返工就地闭环结果（当前工作树 100% 全绿）**：按“每个验收检查点 CI 全绿、零削弱断言、零跳测冒充”原则，已在 Phase 0 原地按仓库正规构建链路全部刷新并实证全绿：
  1. **最小化 PDF CSS 补丁核验（Item 1）**：撤销普通 `.tutorial-hint-box` 的 `avoid` 改动、恢复 `auto` 跨页基线，仅保留 `details[data-pdf-mode="open-compact"]` 规则；实跑 `python3 -m unittest -v tests.test_build_site_and_pdf` → **`Ran 31 tests in 0.584s — OK`**。
  2. **双语站点与 `/tmp` 独立 `stage_pages.py` 暂存链路实证（Item 2）**：按序执行 `scripts/build_site.py` 与 `scripts/build_site_en.py`，刷新 `site/`（`site_digest = ffd11ee608d9`，34 个文件）与 `site_en/`（`site_digest = b62bc60f33dc`，34 个文件）；实跑 `python3 -m unittest -v tests.test_phase2_regressions` → **`Ran 15 tests in 4.999s — OK`**。额外执行 `scripts/stage_pages.py` 输出至 `/tmp` 独立暂存目录，实测全站 **14,596 条本地链接 0 缺失**，中英顶栏术语表最终精确落为 `docs/glossary.html` 与 `docs/glossary.html#english`，且目标页存在 `<h2 id="english">English</h2>` 锚点。
  3. **Part-2 图件溯源正规重跑闭环（Item 3）**：按 `omni-figure-pipeline` 正规命令运行 `scripts/make_quant_part2.py` 与 `scripts/make_figures_en.py scripts/make_quant_part2.py`（未手改任何 JSON/PNG，未改动图面视觉设计），精确刷新由 `cli_runner.py` SHA-256 联动失效的 **16 个衍生文件**（`fig57`、`fig61`、`fig69`、`fig87`、`fig160` 的 5 份 `figures/*.report.json` + 5 张 `figures/*.png` + 5 张 `figures_en/*.png` + `reports/quant_part2_data.json`）；实跑 `scripts/portable_figure_report_checks.py`（**2,927 项实时 SHA-256 摘要 100% 通过**）与 `tests.test_quality_gates_adversarial` + `tests.test_publication_regressions`（**`Ran 33 tests in 13.647s — OK`**）全绿。

### 3.2 双语正式 PDF/UA-1 重编产物身份与同方法版面/底部留白实测对比（Item 4）
按仓库正式构建参数 `--build-date 2026-12-20`（无 `--fast`，嵌入宿主同源 `STHeiti` / `HelveticaNeue` / `Menlo` `/Type0` 字体，0 康熙部首码点污染、0 窄表短引用孤行折行）完成双语正式 PDF/UA-1 重编，经安装前摘要/体积/可读性校验后，在 `scripts.build_pdf_both.publication_lock(Path("dist"))` 锁保护下通过 `os.replace` 原子发布至 `dist/omni-lm-tutorial.pdf` 与 `dist/omni-lm-tutorial-en.pdf`。发布后 `dist/` 目录仅含 `['.publication.lock', 'omni-lm-tutorial-en.pdf', 'omni-lm-tutorial.pdf']`，零 `combined*.html` 或 `.print-*` 临时残留。

使用完全同一套 `pypdfium2` 版面渲染测量脚本（`scale=0.5`，墨迹阈值 `any(RGB < 248)`，A4 正文可用高度扣除顶 `16mm` 与底 `18mm` 页边距，统计 `p > 5` 全部正文页）对 `HEAD` 基线正式 PDF 与新重编正式 PDF 逐页对比结果如下：

| 指标 | 中文卷基线 (`HEAD`) | 中文卷新正式版 (`dist/omni-lm-tutorial.pdf`) | 英文卷基线 (`HEAD`) | 英文卷新正式版 (`dist/omni-lm-tutorial-en.pdf`) |
| :--- | :--- | :--- | :--- | :--- |
| 文件体积（`< 50 MiB` 门禁） | `42,601,795 B` (`40.63 MiB`) | **`41,369,348 B` (`40,399.8 KiB` / `39.45 MiB`)** | `40,686,648 B` (`38.80 MiB`) | **`40,038,275 B` (`39,099.9 KiB` / `38.18 MiB`)** |
| 文件 SHA-256 | `e9a697844bc176443a73773202248f7df27f87834c18223e5133e32e777d5caf` | **`960eb3eb461cb284f89c6c9c4d8f6d699e48419e495b01682bf1180a45d7ddf6`** | `93ff9dae852c8bb997cfdfb35a8a872fc6612e7cdd97383e04fc7f88d29a8c96` | **`82852bc050b9cb4d858980483706d274d299e5a10ab5bc5c0734a061071fd4c1`** |
| 总页数 | `1,294` | **`1,294`（0 页漂移）** | `1,350` | **`1,350`（0 页漂移）** |
| `/BuildDate` | `2026-12-20` | **`2026-12-20`** | `2026-12-20` | **`2026-12-20`** |
| `/SourceDigest` | `f422ef1d6222` | **`d729db9932c4`（匹配实时 `pdf_source_digest()`）** | `77a70ad3a385` | **`53488d768eda`（匹配实时 `pdf_en_source_digest()`）** |
| `/HTMLInputSHA256` | `b63b5d3cb429fa3628e5a5ef2510561745d0b4ac20651a57a48a1de72f1d83c4` | **`a10f8cc3579267118377bc18d9f3157c014847f295979d460e167c10c51fac2c`** | `20db279b92db0cefd2e1bf490121c92c5ab241f7d39e08ff6c284061fa7a1527` | **`beea437d21e68654e08860370ae8edf31ff620a5c907889966241e32182870cd`** |
| `/Formula` / `/ActualText` | `22,182 / 22,182` | **`22,182 / 22,182`（`/LBody=4712`, `/RoleMap=2`, `XMP=True`）** | `21,336 / 21,336` | **`21,336 / 21,336`（`/LBody=4734`, `/RoleMap=2`, `XMP=True`）** |
| `min_CTM` / 大纲书签 / TOC 页码压印 | `0.7500 / 632 / 632` | **`0.7500 / 632 (25/156/451) / 632`** | `0.7500 / 632 / 632` | **`0.7500 / 632 (25/156/451) / 632`** |
| 内外部链接（`internal + external`） | `4,016 + 1,696` | **`4,016 + 1,696`** | `4,022 + 1,726` | **`4,022 + 1,726`** |
| 632 个书签标题与落页一致度 | 基线参照 | **`629 / 632` 同页（仅 3 处跨页临界标题 `±1` 页：`p.44→45`、`p.1269→1268` ×2）** | 基线参照 | **`632 / 632` 同页（0 处跨页差异）** |
| 正文 `>65%` 大留白页数 (`p > 5`) | `13` 页 | **`13` 页（零增加，页号与百分比逐页 0.0% 变化）** | `8` 页 | **`8` 页（零增加，页号与百分比逐页 0.0% 变化）** |
| 正文异常全空白页 (`p > 5`) | `0` 页 | **`0` 页** | `0` 页 | **`0` 页** |
| 底部留白 `mean / median / P90 / P99 / max` | `6.98% / 4.30% / 14.78% / 62.06% / 94.35%` | **`6.97% / 4.30% / 14.78% / 62.06% / 94.35%`** | `6.64% / 4.30% / 13.98% / 51.39% / 94.62%` | **`6.65% / 4.30% / 13.98% / 51.39% / 94.62%`** |

- **大留白页逐页对照核验（双卷合计 `13 + 8 = 21` 页 → `13 + 8 = 21` 页，`+0` 零恶化）**：
  - 中文卷 13 页（新旧完全一致）：`[(17, 75.5), (35, 71.5), (144, 86.0), (249, 84.1), (490, 82.5), (548, 87.9), (596, 78.5), (788, 78.0), (850, 67.7), (960, 94.4), (1131, 76.6), (1252, 76.1), (1294, 76.1)]`。
  - 英文卷 8 页（新旧完全一致）：`[(261, 68.8), (317, 94.6), (571, 76.3), (620, 75.0), (752, 80.4), (1065, 76.3), (1182, 92.2), (1350, 76.1)]`。

### 3.3 全量 73 套单元测试与四大质量门禁最终实跑输出（Item 5，0 失败 / 0 错误 / 0 跳过）
在宿主机当前最终工作树上完整实跑全部验证门禁，全部 `exit_code = 0` 通过，未弱化任何断言，零 `skip`：
1. **全量 73 套单元测试（`python3 -m unittest discover -s tests -p "test_*.py" -v`）**：
   - Carbon 宿主实跑结果：**`Ran 763 tests in 560.006s — OK`**（覆盖 `tests/` 下全部 `73` 个 `test_*.py` 套件，**`0 failures`、`0 errors`、`0 skipped`**；监工独立复跑同样确认为 **`Ran 763 tests in 653.001s — OK`**）。
   - 其中关键套件明细：`tests.test_phase5_pdf_regressions`（`Ran 23 tests in 471.720s — OK`，0 skip）、`tests.test_cli_runner`（16 项 `OK`）、`tests.test_student_stubs`（8 项全书 20 章 48 题 AST/零泄露/参考解闭合门禁 `OK`）、`tests.test_build_site_and_pdf`（31 项 `OK`）、`tests.test_phase2_regressions`（15 项 `OK`）、`tests.test_quality_gates_adversarial` + `tests.test_publication_regressions`（33 项 `OK`）。
2. **中文全仓质量门禁（`python3 scripts/quality_check.py`）**：
   - `QUALITY CHECK PASSED: 25 authored chapters, 8 research handbooks, 169 ZH figures & 99 reports, 6 labs, 112 WAVs (162 site players), 338 exercises, 548 equation tags, 251 lockfile repos, site/ & dist/omni-lm-tutorial.pdf verified.`
3. **英文全仓质量门禁（`python3 scripts/quality_check_en.py`）**：
   - `ENGLISH QUALITY CHECK PASSED: 84 language-bar docs, 25 EN chapters, 8 EN handbooks, 169 EN figures & 99 reports, 338 exercises, 548 equation tags, 162 site_en players, site_en/ & dist/omni-lm-tutorial-en.pdf verified.`
4. **可移植双语图件与溯源账本门禁（`python3 scripts/portable_figure_report_checks.py`）**：
   - `PORTABLE FIGURE & REPORT CHECKS PASSED: 169/169 ZH PNGs (99 quant + 70 palette-P concept), 169/169 EN PNGs (99 quant + 70 palette-P concept), 99/99 JSON reports (729 numeric schema paths, 54 domain oracles), 2927 live SHA-256 digests verified.`

## 4. 最终变更文件统计与临时环境清理确认

- **Git Diff 汇总统计（`git diff --shortstat`）**：
  - **`112 files changed, 1877 insertions(+), 886 deletions(-)`**（共 **112 个**已追踪修改文件 + **1 个**未追踪执行日志 `reports/carbon_beginner_execution_log.md`；未执行 `git add` / `git commit` / `git push` / `git branch`）。
- **112 个已追踪修改文件分类明细**：
  1. **Phase 0 源码与单测（26 个文件）**：
     - 构建器（2）：`scripts/build_pdf.py`、`scripts/build_site.py`
     - 实验运行器（1）：`codes/chapters/ch00/cli_runner.py`
     - 学生任务与填空模板（21）：`codes/chapters/ch11/student/__init__.py`、`codes/chapters/ch00..ch19/student/stubs.py`（共 20 个 `stubs.py`）
     - 单元测试（2）：`tests/test_build_site_and_pdf.py`、`tests/test_cli_runner.py`
  2. **由 `scripts/build_site.py` 重建刷新的双语静态站产物（68 个文件）**：
     - `site/` 下 34 个文件（33 个章节/手册 HTML + `site/search_index.js`）
     - `site_en/` 下 34 个文件（33 个章节/手册 HTML + `site_en/search_index.js`）
  3. **由 `codes/chapters/ch00/cli_runner.py` 输入摘要联动刷新的 Part-2 图件与溯源报告（16 个文件）**：
     - 溯源报告与定量汇总（6）：`codes/chapters/ch10/reports/figure57_ch11_diffro_gumbel_temp.json`、`codes/chapters/ch13/reports/figure61_ch12_hetero_quant_tmimi.json`、`codes/chapters/ch15/reports/figure69_ch14_se_asr_opd_oa.json`、`codes/chapters/appendix_c/reports/figure87_appc_hessian_quant_sensitivity.json`、`codes/chapters/ch14/reports/figure160_ch14_bt_elo_ci_fad_inf.json`、`reports/quant_part2_data.json`
     - 对应重渲双语 PNG（10）：`figures/` 与 `figures_en/` 各 `fig57_ch11_diffro_gumbel_temp.png`、`fig61_ch12_hetero_quant_tmimi.png`、`fig69_ch14_se_asr_opd_oa.png`、`fig87_appc_hessian_quant_sensitivity.png`、`fig160_ch14_bt_elo_ci_fad_inf.png`（图面设计零改动）
  4. **由 `build_pdf.py` / `build_site.py` 刷新的双语正式发布 PDF/UA-1（2 个文件）**：
     - `dist/omni-lm-tutorial.pdf`、`dist/omni-lm-tutorial-en.pdf`
- **临时文件与缓存清理确认**：
  - 宿主机 `/tmp/omni_baseline_zh.pdf`、`/tmp/omni_baseline_en.pdf`、`/tmp/omni_unittest_73.log` 已清理；
  - 任务 `$GEMINI_WORKSPACE_DIR` 下的 `staged_zh.pdf`、`staged_en.pdf`、`cft_mac_arm64`、`mac_chrome_wrapper.sh`、`delta_inputs.tar.gz` 已清理（剩余为空目录 `[]`）；
  - 云端 VM 临时构建目录 `pdf_build_repo` 与分块缓存已清理；
  - 宿主 `dist/` 目录经核验仅存 `.publication.lock`、`omni-lm-tutorial.pdf`、`omni-lm-tutorial-en.pdf`，工作树处于可直接供监工验收提交的洁净绿树终态。
