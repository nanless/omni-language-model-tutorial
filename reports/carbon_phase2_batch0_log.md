# Phase 2 Batch 0 施工、终验与跨平台 CI 修复报告（守恒基线护栏 + PDF `open-compact` 最小修复 + 双卷正式 PDF/UA-1 + 三平台确定性夹具）

- **分支与提交基线**：唯一分支 `main`，Batch 0 首轮提交 `aaa9fd07d6151a44386b25eeb08cddb26afb8d85`（父提交 `2996be9d7783c6b91d8f0bc5caae68a6d82cb4c6`）；当前工作树在 `aaa9fd0` 之上仅含跨平台单测修复与本报告两项未提交修改，未执行任何 `git add / commit / push / branch`，未进入 Batch 1。
- **施工范围与红线核验**：
  - **零**章节拆分、挪移或重编号；**零**教材正文、习题、题号、配图 PNG、定量 JSON、音频 WAV、`SOURCES.lock.json`、三份证据账本及双语站点（`site/`、`site_en/`）修改；
  - **零** `requirements.txt` 修改：全部新增脚本与单测 100% 仅依赖仓库锁定的 6 个零 GPU 包（`numpy`、`matplotlib`、`Markdown`、`pypdf`、`pillow`、`fonttools`）与 Python 标准库，**零** `pypdfium2` / `fitz` 导入；
  - **零**既有单元测试修改或生产校验削弱（`tests/test_build_site_and_pdf.py`、`tests/test_phase5_pdf_regressions.py` 等既有 73 个测试模块均为 `0` 行改动；`postprocess_and_validate_pdf` / `validate_pdf_pages` / `validate_pdf_structure_tags` 全部门禁原样生效）。

## 1. 当前工作树范围（相对 `aaa9fd0`）与 Batch 0 全量交付物 SHA-256 清单

- **当前未提交工作树（相对 `HEAD = aaa9fd0`）**：仅修改 `tests/test_phase2_batch0_pdf_compact.py` 与 `reports/carbon_phase2_batch0_log.md` 两个文件；`scripts/build_pdf.py`、`scripts/verify_phase2_conservation.py`、`reports/phase2_conservation_baseline_2996be9.json`、`tests/test_phase2_conservation.py`、`dist/omni-lm-tutorial.pdf`、`dist/omni-lm-tutorial-en.pdf` 与 `aaa9fd0` 保持 100% 字节一致（**无需重编双卷正式 PDF**）。

| 路径 | 相对 `aaa9fd0` 状态 | 字节数 | 行数 / 变更 | SHA-256 |
|---|---|---:|---:|---|
| `tests/test_phase2_batch0_pdf_compact.py` | `M` 跨平台确定性修复 | `40,371` | `868` 行（`+340 / -58`，`5` 测试） | `be9399c4a65bd3535df189ef143df3ee771a0c65797162cf08d91051471a9902` |
| `reports/carbon_phase2_batch0_log.md` | `M` 增补 CI 诊断与复测记录 | 本报告 | 含 `aaa9fd0` CI 根因与修复核验 | 宿主实盘核验 |
| `scripts/build_pdf.py` | 与 `aaa9fd0` 一致（未变） | `212,654` | 相对 `2996be9` `+132 / -1` | `357427680ab9ff895335c77801e976a9788f76462f7bd487980271940306e578` |
| `scripts/verify_phase2_conservation.py` | 与 `aaa9fd0` 一致（未变） | `63,581` | `1,458` 行 | `fd19ddcb7b36db5e37c871122a92b4a05312e5b885a4d50069d933c9ff0f3cc4` |
| `reports/phase2_conservation_baseline_2996be9.json` | 与 `aaa9fd0` 一致（未变） | `2,116,819` | `55,154` 行 | `139a89c2e8f121a6fa9c6a6a5391cece1640d7192c8d1a1fa18cfd3007b20cb7` |
| `tests/test_phase2_conservation.py` | 与 `aaa9fd0` 一致（未变） | `24,366` | `508` 行（`8` 测试） | `bb16145a5604bb6d250d3b243e435e97b4bf55c22d8ee57a06b5eeb09c4b70ff` |
| `dist/omni-lm-tutorial.pdf` | 与 `aaa9fd0` 一致（合法有效） | `41,399,646` | `1,294` 页，`digest=62c7aee7fc54` | `ddcba00d145508fe4be07daaf71cb3343216ba555aeab74b3973e112fb7930b6` |
| `dist/omni-lm-tutorial-en.pdf` | 与 `aaa9fd0` 一致（合法有效） | `40,064,875` | `1,350` 页，`digest=6f6ce9d09833` | `2748ae65ccf9f433f2dc9f11a1d355072e778b63bc0a1bba640ee06c8f359fdc` |

## 2. `aaa9fd0` 真实 GitHub Actions CI / Pages 失败现象、三平台根因诊断与跨平台修复

### 2.1 `aaa9fd0` GitHub Actions 真实运行结果核查

- **CI Quality & Unit Tests（run `50837204037`，提交 `aaa9fd0`）**：
  - `verify (ubuntu-latest)`（job `156899557583`）：**`failure`**（Step 7 `Run portable CI verification suite`）；
  - `verify (macos-15)`（job `156899565260`）：**`failure`**（Step 7 `Run portable CI verification suite`）；
  - `verify (windows-latest)`（job `156899558249`）：**`success`**（因 `build_pdf.find_chrome()` 仅检索 POSIX 可执行名 `google-chrome`/`chromium`/`chromium-browser`，Windows runner 原先跳过了该浏览器子进程用例，未实际覆盖 Windows Chrome 渲染）。
- **Publish course to GitHub Pages（run `50837203945`，提交 `aaa9fd0`）**：
  - `build`（job `156899558146`，`ubuntu-latest`）：**`failure`**（Step 7 `Verify exact workspace before staging`）；`deploy`（job `156909937650`）：**`skipped`**。
  - 失败堆栈精确定位：全套 775 项单测中其余 773 项通过、1 项跳过，唯独新增测试 `test_phase2_batch0_pdf_compact.TestPhase2Batch0PdfCompact.test_live_chromium_open_compact_eliminates_blank_page_orphan_lead_and_h4_inversion` 在 `_render_synthetic_monograph -> postprocess_and_validate_pdf -> validate_pdf_pages` 抛出：
    `SystemExit: PDF final page (p4) missing end marker '—— 全书完 · End of Monograph ——'`。

### 2.2 根因诊断（为何宿主 macOS 本地全绿而 GitHub `ubuntu-latest` 与 `macos-15` 失败）

1. **合成测试夹具隐式依赖宿主已安装的 `STHeiti` 中文字体（核心根因）**：
   - `aaa9fd0` 版 `test_phase2_batch0_pdf_compact.py` 的合成专著使用中文模式（`english=False, lang="zh-CN"`，中文填充句 + `—— 全书完 · End of Monograph ——`），但未通过 `@font-face` 内嵌任何仓库自带字体。
   - 在 GitHub **`ubuntu-latest`** runner（`ci.yml` 与 `pages.yml` 均仅安装 `requirements.txt` 6 个 Python 包，不预装中文字体包）上，Chrome 对 `全书完` 及正文汉字无可用字形，全部输出无 `/ToUnicode` 映射的 `.notdef` 豆腐块，`pypdf` 提取第 4 页文本仅得 `"—— · End of Monograph ——"`（缺失 `全书完`），触发 `validate_pdf_pages` 报 `missing end marker '—— 全书完 · End of Monograph ——'`。
   - 在无预激活 `STHeiti` 而回退至其他系统 CJK 字体（如 `DroidSansFallback` 或部分 macOS 系统回退字体）的环境（云端用纯 `/usr/share/fonts` `FONTCONFIG_FILE` 独立复现验证，以及 GitHub **`macos-15`** 干净镜像环境）中，回退 CJK 字体的共享字形反向 CMap 会吐出 `U+2E80..U+2FDF` 康熙部首码位（触发 `validate_pdf_text_codepoints` `SystemExit`）或改变字宽度量。宿主本地 macOS 之所以通过，仅因为本机预装并激活了 `STHeiti`，不具跨平台代表性。
2. **填充句宽度踩在 `180mm`（`680.3 px`）折行临界点且末章直接以 `</details>` 收尾**：
   - 原中文填充句像素宽度约 `680 px`，距 A4 版心宽度 `680.3 px` 不足 `1 px`，跨平台 CoreText / FreeType / DirectWrite 亚像素字距差异即可令 `(10)..(21)` 在 1 行与 2 行间翻转；同时合成章节直接以 `</details>` 结束而非 `<p>` 段落结束，绕过了 `append_book_end` 对末段 `<div class="book-ending">` 的防拆绑定。
3. **Windows 平台 Chrome 发现、无特权符号链接与子进程句柄清理缺口**：
   - Windows runner 的 `chrome.exe` / `msedge.exe` 位于 `Program Files` 标准路径而非 `google-chrome`，原先导致 Windows 走 skip；非管理员 Windows 下 `os.symlink` 可能抛 `WinError 1314`；`Popen` 管道与 `--user-data-dir` 临时目录在 Windows `crashpad_handler.exe` 延迟退出时需显式关闭流并开启 `ignore_cleanup_errors=True`。
4. **生产代码与正式 PDF 影响评估**：
   - 缺陷 100% 位于测试文件 `tests/test_phase2_batch0_pdf_compact.py` 的合成夹具构造，生产生成器 `scripts/build_pdf.py` 无缺陷、无需改动（`0` 行变化）；`pdf_source_digest`（`62c7aee7fc54`）与 `pdf_en_source_digest`（`6f6ce9d09833`）完全不变，已提交的双卷正式 PDF 无需重编。

### 2.3 跨平台确定性修复方案（仅修改 `tests/test_phase2_batch0_pdf_compact.py`）

1. **100% 仓库内置 WOFF 字体度量归一化内嵌（彻底解耦宿主 OS 字体）**：
   - 新增 `_materialize_portable_fixture_fonts()`：仅用已锁定的 `fontTools.ttLib.TTFont` 读取仓库内置且 SHA-256 锁定的 `scripts/vendor/mathjax-3.2.2/output/chtml/fonts/woff-v2/MathJax_SansSerif-{Regular,Bold}.woff` 与 `MathJax_Typewriter-Regular.woff`，在测试临时目录生成 `sans-reg.woff`、`sans-bold.woff`、`mono-reg.woff`；将原本面向数学基线的 `hhea`/`OS/2` 度量（`+30/-30`）统一归一化为 `+800 / -200 / lineGap=0` 并置位 `OS/2.fsSelection` 第 7 位 `USE_TYPO_METRICS`（同时将封面使用的 `U+00B7` `·` 与 `U+007C` `|` 映射至实有字形），配合 `font-kerning: none; font-synthesis: none;` 通过 `build_combined_html_for_edition(..., english=True, extra_css=PORTABLE_FIXTURE_EXTRA_CSS)` 注入。
   - 封面、目录、正文、表格、代码块及英文尾页标记 `— End of Monograph —` 的 **100% 字符均由仓库自带 WOFF 渲染**，在 FreeType（Ubuntu）、CoreText（macOS）与 DirectWrite（Windows）下拥有完全一致的行高与字宽，且完整跑通生产 `postprocess_and_validate_pdf` 全部校验门禁（零削弱、零吞异常）。
2. **宽裕多行迟滞窗口 + 标准收尾段落绑定尾注**：
   - 填充行改为宽度不足版心 35% 的短句 `"Deterministic single-line step XX for compact flow."`，消除跨 DPI 折行翻转；
   - `Case A`（`na=13`）居中落在 `na ∈ {11..15}` 的 **`150 pt`（5 整行）迟滞窗口**内：修复前 `5` 页、`SUM_A` 被推至第 4 页（`782.7 pt`）、第 3 页底留白 `44.1%`（`>=30%`）；修复后 `4` 页、`SUM_A` 在第 3 页自然起排（`347.7 pt`）、第 3 页底留白降至 `3.5%`（`<15%`）；
   - `Case B`（`nb=21`）居中落在 `nb ∈ {20..22}` 的 **`90 pt`（3 整行）迟滞窗口**内：修复前 `OUTER_LEAD_B` 悬孤在第 3 页底（`109.9 pt`）而 `SUM_B` 跳至第 4 页顶（`782.7 pt`）、内部 `H4_B` 字号倒挂为 `14.625 pt`（`>11 pt`）；修复后 `OUTER_LEAD_B` 与 `SUM_B` 同处第 4 页（`784.2 pt` 紧邻 `752.7 pt` 之上），`H4_B` 收敛为 `9.495 pt`（`<=9.7 pt`），`/Formula=1`、`/ActualText=1`、`XMP=True`；
   - 合成章节在 `</details>` 后附标准收尾段落，由生产 `append_book_end` 自动包裹 `<div class="book-ending">...<p class="book-end">— End of Monograph —</p></div>`，确保尾页非空且必含结束标记。
3. **Windows 浏览器探测、无符号链接回退与零 `ResourceWarning` 管道清理**：
   - `_iter_chrome_candidates()` 补齐 Windows `ProgramFiles` / `ProgramFiles(x86)` / `LocalAppData` 下的 `chrome.exe` 与 `msedge.exe`；
   - `_stage_vendor_scripts()` 在 `os.symlink` 抛 `OSError`（如 Windows `WinError 1314`）时自动回退为 `shutil.copytree` 拷贝 `vendor/mathjax-3.2.2`；
   - `_print_pdf_with_chrome_portable()` 显式关闭 `stdout`/`stderr` 管道并对临时配置目录启用 `ignore_cleanup_errors=True`；新增第 5 个单测方法 `test_portable_fixture_fonts_and_windows_no_symlink_fallback` 专项锁死上述跨平台契约（全仓单测总数由 `775` 增至 **`776`** 项）。

## 3. Part A & Part B 核心成果与红队 7 项加固汇总（自 `aaa9fd0` 完整保留）

- **Phase 2 守恒基线护栏**（`scripts/verify_phase2_conservation.py` + `reports/phase2_conservation_baseline_2996be9.json`，`fingerprint_sha256 = 97621b1a8a3b9dab9b501c316a4425a78210efc8968a84bb59505400023fe172`）：锁定 `25+25` 主教材章节、`8+8` 研究手册、`6` 实验室、`549` 公式 `\tag`（`548` 数字 + `1` `c-k`）及 `709` 展示公式块（`548` 带标号 + `161` 无标号）、`338+338` 习题（`1,014` 习题 `<details>` + `17` 正文 `<details>`）、`48/20` `student/stubs.py` 顶层 `raise StudentTodoError`、`169+169` PNG、`99` 定量 JSON、`112+9` WAV（`36` `gain_groups`）、`251` 锁表仓库、`1,131` 证据锁（`863+176+92`）；`baseline` 与 `migration` 双模零漂移 `PASS`。
- **`scripts/build_pdf.py` `open-compact` 最小版面修复（相对 `2996be9` `+132 / -1`）与红队 7 项加固**：
  1. `_COMPACT_LEAD_BEFORE_BLOCK_RE` `<p>` 体限定 `(?:(?!</?p\b).)*?`，修复长段紧邻短表题跨段漏标；
  2. `_mark_open_compact_short_leads()` 采用 `<details>` 深度栈扫描，隔离嵌套普通 `<details>`；
  3. `--mode migration` 同时拦截无标号 `$$` 公式丢失与未授权新增注入；
  4. 强制校验 `approved_deltas` 中每个 ID 真实存在于基线或现树；
  5. `student/stubs.py` 强制函数体顶层直接 `raise StudentTodoError` 并在迁移态锁定文件 SHA-256；
  6. 迁移态保留习题 `<summary>` 哈希并绑定 `carbon_phase2_chapter_mapping_2026-12-21.json` 授权目标章；
  7. 迁移态强制要求映射表存在、校验 TSV `path:line` 行号不越界、锁定 `claim_readings.json` 双语 `text_sha256` 与 `36` 个合成音频 `gain_groups` 集合。

## 4. 双卷正式 PDF/UA-1 指纹与留白审阅表（与 `aaa9fd0` 完全一致，无需重编）

| 指标 | 中文 `dist/omni-lm-tutorial.pdf` | 英文 `dist/omni-lm-tutorial-en.pdf` |
|---|---|---|
| 字节数（KiB / `< 50 MiB` 门禁） | `41,399,646 B`（`40,429.3 KiB`，较 `2996be9` `-674 B`，PASS） | `40,064,875 B`（`39,125.9 KiB`，较 `2996be9` `-28,325 B`，PASS） |
| 文件 SHA-256 | `ddcba00d145508fe4be07daaf71cb3343216ba555aeab74b3973e112fb7930b6` | `2748ae65ccf9f433f2dc9f11a1d355072e778b63bc0a1bba640ee06c8f359fdc` |
| 总页数 / `/SourceDigest` | `1,294` 页（零漂移） / `62c7aee7fc54` | `1,350` 页（零漂移） / `6f6ce9d09833` |
| `/HTMLInputSHA256` | `5c5cbe074946becd52f60381ee65d03a1e81a959b3a542d8348f1df64439f593` | `810b776e9697dbec33144688bc678bbccc6ff13ffc53470c1f349da2e6ced58b` |
| `/BuildDate` & PDF/UA 根属性 | `2026-12-21`，`Marked=True`，`StructTreeRoot=True`，`Lang=zh-CN`，`XMP=True` | `2026-12-21`，`Marked=True`，`StructTreeRoot=True`，`Lang=en-US`，`XMP=True` |
| 结构化标签、书签与链接 | `/Formula=22,182`，`/ActualText=22,182`，`/LBody=4,712`，`/RoleMap=2`，`min_CTM=0.7500`，`632` 书签 & TOC，`4,015` 内链 + `1,696` 外链 | `/Formula=21,336`，`/ActualText=21,336`，`/LBody=4,734`，`/RoleMap=2`，`min_CTM=0.7500`，`632` 书签 & TOC，`4,022` 内链 + `1,726` 外链 |
| `fitz` 留白（监工宿主独立复核） | `>65%` 留白 `14` 页，与 Phase 1 基线同集合、零恶化 | `>65%` 留白 `8` 页 `(261,317,571,620,752,1065,1182,1350)`，与 Phase 1 基线同集合、零恶化 |
| `pypdfium2` 留白（云端像素复核，`p>5`） | `>65%` 留白 `13` 页，`mean 6.53% / med 3.82% / P90 14.19% / P99 61.39%` | `>65%` 留白 `8` 页，`mean 6.29% / med 3.82% / P90 13.64% / P99 49.52%` |

## 5. 验证执行记录（如实区分本地/云端模拟已验证项与真实 GitHub Runner 边界）

全仓现共 `75` 个测试文件、`776` 个测试方法（原 `763` + `test_phase2_conservation.py` `8` + `test_phase2_batch0_pdf_compact.py` `5`）：

1. **跨平台 CI 失败复现与修复后多环境实测（`tests.test_phase2_batch0_pdf_compact`，`5` 项）**：
   - **云端纯净 Linux `/usr/share/fonts` 隔离环境**（通过 `FONTCONFIG_FILE` 屏蔽全部宿主附加字体，先成功复现无 `STHeiti` 下 `aaa9fd0` 旧夹具 `validate_pdf_pages` `SystemExit`，修复后开启 `-W error::ResourceWarning` 实跑）：**`Ran 5 tests in 6.341s — OK`（`0` skip，`0` warning）**；
   - **云端禁用 `os.symlink`（`patch("os.symlink", side_effect=OSError("WinError 1314"))` 模拟无特权 Windows）+ 纯净 Linux 字体环境**：**`Ran 5 tests — OK`（`0` skip）**；
   - **云端含 macOS 字体镜像环境**（开启 `-W error::ResourceWarning`）：**`Ran 5 tests in 5.830s — OK`**，4 份编译 PDF 字节大小（`80.4 / 79.3 / 84.5 / 84.4 KiB`）与文本基线 `y_pt` 坐标与纯净 Linux 环境 `0.00 pt` 差异；
   - **宿主 Mac 纯 `.venv`（`python3 -S` 隔离，断言 `import pypdfium2 -> ModuleNotFoundError`，开启 `PYTHONWARNINGS=error::ResourceWarning`）**：`tests.test_phase2_batch0_pdf_compact`（`5` 项）+ `tests.test_phase2_conservation`（`8` 项）共 **`Ran 13 tests in 91.554s — OK (skipped=1)`**（仅文件夹沙箱拦截 `/Applications` 跳过 1 个浏览器子进程项；在宿主标准 `.venv` 终端中 5 项全部运行）。
2. **`aaa9fd0` 全量门禁基线与后续真实验收边界**：
   - 在 `aaa9fd0` 上，监工已在宿主 `.venv` 独立跑通 `quality_check.py`（`RC=0`）、`quality_check_en.py`（`RC=0`）、便携 `2,927` 摘要（`PASS`）、`verify_phase2_conservation.py` 双模（`PASS`）及重编前 `775` 项全量单测（`Ran 775 tests in 792.583s — OK`；云端镜像此前 `774/775` 中唯一 `test_lab_grid_and_chapter_totals` 失败系云端容器子 `bash` 启动 `cwd` 切至 `/working_dir` 的镜像环境边界所致）；
   - 本次相对 `aaa9fd0` 仅修改 `tests/test_phase2_batch0_pdf_compact.py` 与本报告，现已落盘宿主供监工在宿主本地 `.venv` 独立复跑 `5/5`（及全量 `776` 项），并以推送后 GitHub Actions `ubuntu-latest` / `macos-15` / `windows-latest` 三平台 CI 与 Pages 真实绿灯作为最终跨平台验收依据。
