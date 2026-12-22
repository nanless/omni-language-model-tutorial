# Phase 2 · Batch 2 施工与终验报告（Part 0–II 零基础入门改造 + `04/05/06` 三章原子重排重编号 + 双轨红队 6 项加固 + 双卷正式 PDF/UA-1 留白修复 + 站点模板尾随空白收口终验）

- **终稿更新时间**：`2026-12-22T02:01:00-08:00`（`2026-12-22T10:01:00Z`）
- **执行代理与会话接续说明**：
  - 前序施工会话 Carbon (`c_554e1248ac9cf015`) 完成 Stage 1–4A、PDF 留白构建规则修复及正式双卷 PDF 落盘宿主（`15:57–15:58`），后因云端超时与上下文过长由监工关闭；其关闭前未落盘的旧云端验证轮次一律不计入通过证据。
  - 续接收口会话 Carbon (`c_e77df25eecfcde95`) 首先在宿主单路串行跑通官方 `scripts/run_portable_ci.py`（全量 `77` 模块 `795` 项单测、双模式守恒与双语 `quality_check`，日志 `/tmp/carbon_batch2_final_ci.log`）；随后针对监工 `git add -A` 后通过 `git diff --cached --check` 检出的 `build_site{,_en}.py` 空 `course_html` 模板缩进空白漏项，完成模板定点修复、按官方顺序重建 `site/` 与 `site_en/`（含全文搜索索引）、核验 `A1` PDF 摘要零变动，并单路串行跑通 `git diff HEAD --check`（`RC = 0`）、`109` 项站点/搜索/A1/Batch2/守恒/PDF 元数据定向单测、双模式守恒、中英双语 `quality_check` 与 `stage_pages.py` `14,659` 条链接校验（日志 `/tmp/carbon_batch2_wsfix_verify.log`，`WSFIX_ALL_OK 2026-12-22T09:59:18Z`）。
- **宿主仓库与基准提交**：`/Users/francis7999/code/github_repos/omni-language-model-tutorial`（唯一分支 `main`，基准 `HEAD = 8434b437228dee7d5d2d3bffc62b3e139ae6f4b7`）。所有收口验证均已实测通过；Carbon 未执行任何 `git reset / add / commit / push / branch`，待监工重新暂存（`git add -A`）并提交；未启动 Batch 3。
- **授权边界核验**：严格限定于 `reports/carbon_phase2_architecture_replan_2026-12-21.md` §⑥ **Phase 2 Batch 2（Part 0–II 重排重编号 + 零基础入门改造）**；`Ch 00 §0.2.6` 强化学习数学原封不动保留原位（留待 Batch 3 迁入新 `Ch 13`），`Ch 09..22` 保持现行章号，内部代码包 `codes/chapters/ch00..ch19`、PNG 与 WAV 文件名 100% 冻结未改，零 `requirements.txt` 变更（仅使用锁定的 6 个零 GPU 依赖：`numpy`、`matplotlib`、`Markdown`、`pypdf`、`pillow`、`fonttools`）。
- **终验状态**：**`FINAL / 全部门禁与 git diff HEAD --check 实测通过（待监工重新暂存并验收提交）`**

## 1. Stage 1–4A 施工范围、双路独立红队审计与 6 项返工闭环

### 1.1 Part 0–II 零基础入门瘦身、三章原子重排与跨仓引用根治（Stage 1–3）

1. **Part 0 入门减负与定量直觉钩子**：
   - `00_overview.md`（中英同步）：全景总表由 `19` 张精简整合为 `6` 张高信息密度导航表，同步更新 Part II `Ch 04 ASR → Ch 05 TTS → Ch 06 Multi-Stream` 拓扑顺序；
   - `00a_quickstart.md`（中英同步）：植入音频-文本速率失配（`1,440,000` vs `36,000,000`、`75.0%`）与零 WER 反讽语义坍塌（`0.1887` / `81.13%`）定量钩子，数值与 `E01-02,E01-11 --trace` 逐位对齐；
   - `00_math-foundations.md`（中英同步）：将 4 段高密度证明收纳为 `data-pdf-mode="open-compact"` 教学折叠抽屉，增补 `~45` 分钟 Track A 零基础直觉导览，同时保持 `§0.2.6` 强化学习数学及 `\tag{0-13}..\tag{0-15}` 逐字节未动。
2. **Part II 三章原子重排、代码包解耦与向后兼容路由**：
   - 读者可见章节顺序切换为“先单工识别/合成、再多流全模态主干”：
     - 旧 `05_asr-translation-speaker` → 新 **`04_asr-translation-speaker`**（`topic_no=4`，`code_pkg="ch05"`，`20` 题 `E04-01..20` 保留旧 `E05-01..20` CLI 别名）；
     - 旧 `06_tts-speech-generation` → 新 **`05_tts-speech-generation`**（`topic_no=5`，`code_pkg="ch06"`，`18` 题 `E05-01..18` 保留旧 `E06-01..18` CLI 别名）；
     - 旧 `04_multistream-omni-architectures` → 新 **`06_multistream-omni-architectures`**（`topic_no=6`，`code_pkg="ch04"`，`18` 题 `E06-01..18` 保留旧 `E04-01..18` CLI 别名）；
   - 合计 `56` 个双向 CLI 历史题号 `aliases`、`17` 条活跃旧 HTML 一跳重定向（含 `#sec-*`、`#eXX-YY` 及 `83` 条 `#eq-*` 公式锚点）、中英 H1 与 `<title>`、外围 32 份文档跨章引用、`docs/glossary.md`（`151/151` 词条）、`1,131` 条三账本证据封条、不可变基线 `reports/phase2_conservation_baseline_2996be9.json`（SHA `139a89c2...` 未改）及最小化 `reports/phase2_batch2_approved_deltas.json` + `reports/phase2_conservation_batch2.json` 快照全部闭环。

### 1.2 双路独立红队审计与 6 项返工（Stage 4A，均已物化宿主并固入单测）

1. **Track A（数学事实、零基础教学与前后文时序一致性审计，`c_9dd2c0f821588c69`）**：
   - 核验 `00a_quickstart` 全部定量数值与 `E01-02,E01-11 --trace` 一致、`Ch 00–08` 中英 `61` 处“上一章/下一章/前文/后文”时序表述 `0` 颠倒、`§0.2.6` 逐字节未变；
   - **`RT-A1` 修复**：修正 `00_math-foundations.md`（中英同步）将 FlashAttention 误指第 4/12 章的跨章引用，对齐真实主讲章 **第 9 章与第 10 章**，并由 `test_phase2_batch2_part0_2.py` 锁定。
2. **Track B（守恒器绕过漏洞、CLI 别名碰撞、旧路由片段与证据测试审计，`c_37ee76b7dd233973`）**：
   - 核验 `approved_deltas` 全部 `14` 题 / `6` claim / `20` paper 100% 仅为合法 `4/5/6` 重编号、三章 `ChapterCLI` 包级隔离 `0` 别名碰撞；
   - **`RT-B1..B5` 守恒器加固**：在 `scripts/verify_phase2_conservation.py` 中补齐 `--mode migration` 逐公式 `(target_file, expected_tag) -> invariant_math_sha256` 映射防同章/跨章公式互换、`equations` 与 `untagged_equations` 标签/哈希精确域限定、离线 `extracted_state` 下 `paper_readings.record_digest` 引文封条重算、`paper_locks` / `claim_locks` 源坐标与唯一性校验，并在 `tests/test_phase2_conservation.py` 新增对抗负例单测；
   - **`RT-B6` 旧公式锚点补齐**：在 `scripts/legacy_redirects.json` 补齐三章全部 **`83`** 条 `#eq-*` 旧公式片段一跳重定向（`34 + 25 + 24`），逐条校验 `site/` 与 `site_en/` 真实 DOM `id="eq-*"`。

## 2. Stage 4B 中文 PDF 留白退化根因修复、双卷正式 PDF/UA-1 与 Stage 4C 站点模板尾随空白修复

### 2.1 首版 PDF 留白阻断根因与构建规则修复（不手改 PDF、不放宽阈值、零跨章串扰）

1. **首版阻断根因（监工 `fitz` `page.get_text("blocks")` `(height - max_y1) / height > 65%` 同口径）**：
   - **`p104 = 92.8%` 孤字页**：`00_math-foundations.md` 4 段长证明折入 `9pt` `open-compact` 后全章高度恰超整数页 1 行（`15.5 pt`），且 Chromium Blink 分页器在含内联 MathJax SVG 的 `<li>` 上不触发常规 `widows: 3`，导致 `E00-08` 答案末句最后 4 字 `积不变。` 孤落 `p104`；
   - **`p17 = 88.7%` 目录尾页**：`00_overview.md` 精简后全书目录大纲由 `632` 条变为 `623` 条，前 15 页目录排完 `620` 条后仅剩附录 C 末尾 3 条（`22.6.3 / 22.6.4 / 22.7`）溢至 `p17`。
2. **精确作用域构建规则修复与单测硬门禁固化**：
   - `scripts/build_pdf.py`：新增 `html[lang="zh-CN"] .toc-list { line-height: 1.66; }` 将最后 3 条目录完整收回 `p16`（`.toc-page` 带强制分页，对正文零串扰）；新增 `html[lang="zh-CN"] section.chap[data-chapter-id="ch00"] details.tutorial-disclosure, ... details.tutorial-solution` 紧凑间距与 `details.tutorial-solution li { break-inside: avoid; page-break-inside: avoid; }`，将 `E00-08` 全题稳收于 `p102` 并从规则上根除答案 `<li>` 残句拆页（`Ch 01` 带 `.chap` 强制分页，对 `Ch 01..22` 与英文卷零串扰）；
   - `tests/test_phase5_pdf_regressions.py`：在 `test_release_pdf_phase2_to_4_prose_spot_checks` 中新增对中英正式双卷逐页执行 `build_pdf.pdf_page_is_sparse` 必须为 `[]`（零稀疏孤页）的硬断言，并校验 `04 → 05 → 06` 书签顺序及中英 `623 == 623` 大纲一致性。

### 2.2 正式无 `--fast` 双卷 PDF/UA-1 指纹与监工独立 `fitz` 留白核验对照表

正式无 `--fast` 双卷已落盘宿主 `dist/`，经监工宿主独立 `fitz`/UA/书签复核及宿主全量 `test_phase5_pdf_regressions` + 双语 `quality_check` 交叉验证通过：

| 指标 | 中文卷 `dist/omni-lm-tutorial.pdf` | 英文卷 `dist/omni-lm-tutorial-en.pdf` |
|---|---|---|
| 字节数（KiB / `< 50 MiB` 门禁） | `41,452,412 B`（`40,480.9 KiB`，PASS） | `40,130,277 B`（`39,189.7 KiB`，PASS） |
| 文件 SHA-256 | `bc61b08b83d17f2e6f966055dda1c09cf4b65ee75cb7a2c467256908169f356b` | `19054166a6059595c02eb6baaa65b0d7a6cb45a5fd3804d749eccfdb5d4b549f` |
| 总页数 / `/SourceDigest` | `1,293` 页 / `6727eacce8ae` | `1,352` 页 / `27487e924fe4` |
| `/HTMLInputSHA256` | `4696b47f3d2f9868ed0f6cfe07801ea5d045819370cab64a7b18f17e6d60e2ff` | `054a8913af70650e69ba11c0c200109fae755c4f04b27e08bda7bb60b85d9fd8` |
| `/BuildDate` & PDF/UA-1 属性 | `2026-12-21`，`Marked=True`，`StructTreeRoot=True`，`Lang=zh-CN`，`pdfuaid:part=1` | `2026-12-21`，`Marked=True`，`StructTreeRoot=True`，`Lang=en-US`，`pdfuaid:part=1` |
| 书签结构与新章序 | `25` 顶级书签 / 共 `623` 条，`04 → 05 → 06` 顺序与页码全绿 | `25` 顶级书签 / 共 `623` 条，`04 → 05 → 06` 顺序与页码全绿 |
| 稀疏孤页硬门禁（`pdf_page_is_sparse`） | `[]`（`0` 页；`p16` 收回全部目录，`p102` 含完整 `E00-08` 末句“点积不变。”，无 `p104` 孤页） | `[]`（`0` 页） |
| 监工独立 `fitz` `>65%` 底部留白核验 | 共 **`12` 页**，`worst = 89.6%`（优于 Batch 1 基线的 `14` 页 / `89.6%`）：`[(142, 82.3), (247, 80.6), (466, 68.0), (489, 79.1), (547, 84.1), (595, 75.5), (787, 75.1), (849, 66.2), (959, 89.6), (1130, 74.1), (1251, 74.6), (1293, 73.3)]` | 共 **`8` 页**，`worst = 89.7%`（与 Batch 1 基线完全一致、零恶化） |

### 2.3 Stage 4C 监工提交前 `git diff --cached --check` 尾随空白漏项定点修复与 `A1` PDF 隔离实证

1. **漏项复盘与根因**：
   - 首轮收口仅执行 `git diff --check`（未覆盖未暂存的新增重命名文件 `??`），在监工执行 `git add -A` 暂存全部变更后，`git diff --cached --check`（同 `git diff HEAD --check`）精准检出 6 份重命名新 HTML（`site{,_en}/{04_asr-translation-speaker,05_tts-speech-generation,06_multistream-omni-architectures}.html`）在 `<nav class="breadcrumb">` 之前各含 1 行 4 空格纯缩进空行（`'    '`）；
   - 根因位于 `scripts/build_site.py`（`render_page` 原 L1675）与 `scripts/build_site_en.py`（`render_page_en` 原 L310）：模板硬编码 `    {course_html}`，当章节页与研究手册页 `course_html == ""` 时残留纯缩进空白行。
2. **模板定点修复、双站重建与 `A1` PDF 摘要零变动验证**：
   - 在 `scripts/build_site.py` 与 `scripts/build_site_en.py` 中以 `course_block = f"\n    {course_html}" if course_html.strip() else ""` 拼入 `{main_open}{course_block}`：非空首页（`site/index.html` 与 `site_en/index.html`）实测除 12 位源摘要令牌外 **100% 字节恒等**（`HOMEPAGE_SEMANTICS_100_PERCENT_IDENTICAL=True`），章节与研究手册页彻底消除该 4 空格空行（`CHAPTER_RESEARCH_NO_BLANK_COURSE_HTML_LINE=True`）；
   - 按官方顺序重跑 `scripts/build_site.py` 与 `scripts/build_site_en.py`（同步重建离线全文搜索资产 `site_search.js` / `search_index.js`），新源摘要更新为 **`site/ = 4d2739a44eb6`**（原 `d026f1ca0c87`）、**`site_en/ = 3cdbf1bf7d35`**（原 `52a4c7df430e`）；
   - 得益于 Batch 1 `A1`（`shared_content_render.py`）解耦，实测 `build_pdf.pdf_source_digest()` 仍为 **`6727eacce8ae`**、`build_pdf_en.pdf_en_source_digest()` 仍为 **`27487e924fe4`**，与宿主 `dist/` 下两份正式 PDF 的 `/SourceDigest` 及文件 SHA-256（`bc61b08b...` / `19054166...`）**100% 一致，无需重编 PDF**。

## 3. 宿主单路串行回归与门禁实测证据（严格区分模板修复前后两轮实跑）

### 3.1 模板空白修复前全仓一站式全量回归（`/tmp/carbon_batch2_final_ci.log`，`DONE_ALL_OK 2026-12-22T09:38:37Z`）

- **Batch 2 核心 6 篇双语文档（中英共 12 篇）`style_lint.py --strict --fail-on-soft`**：**`0 HARD / 0 SOFT`（`RC = 0`）**；全仓中英 8 组目标 `style_lint.py --strict` **`0 HARD`（`RC = 0`，ZH `7.11s` / EN `9.12s`）**。（注：全仓加 `--fail-on-soft-style` 仅命中 `HEAD = 8434b43` 未触碰基线章节的既有软遥测，如中文 `15_spatial:564` 与 `research/04_serving:472` 共 2 条，`git diff HEAD` 为 `0` 字节；官方 `.github/workflows/{ci,pages,candidate}.yml` 均运行 `python scripts/run_portable_ci.py`。）
- **官方 `scripts/run_portable_ci.py` 全量通过**：**`=== ALL PORTABLE CI GATES PASSED (2036.71s) ===`（`RC = 0`）**，含 Node `v22.22.2` 6 浏览器实验室（`35.94s`）、`251/251` 锁表、`relocate_evidence_lines.py --check`（`1,131` 条 `0` 漂移，`8.54s`）、`portable_figure_report_checks.py`（`169+169` PNG、`99` JSON、`2,927` SHA-256，`2.09s`）、双模式守恒（`migration` `11.89s` + `baseline` `4.56s`）、`19` 章实验、`3` 附录核验、`18` 音频清单、**全量 `77` 模块单元测试 `Ran 795 tests in 1399.705s — OK (skipped=1)`**（`794` 项实跑全绿，含 `test_phase5_pdf_regressions` `23` 项零稀疏孤页与书签大纲校验；唯一 `skipped=1` 为文件夹沙箱禁访问 `/Applications/Google Chrome.app` 的 `test_live_chromium_open_compact...`）及双语 `quality_check`。

### 3.2 模板空白修复并重建双站后定向与发布门禁实跑（`/tmp/carbon_batch2_wsfix_verify.log`，`WSFIX_ALL_OK 2026-12-22T09:59:18Z`）

（如实披露：修复 `build_site{,_en}.py` 模板缩进并重编 `site/`、`site_en/` 后未重复跑与站点模板无关的 23 分钟全量 795 项单测，而是单路串行完整跑通全部受影响测试集与双语发布总门禁：）

1. **Git 空白与权限模式硬检查**：
   - **`git diff HEAD --check`**：**`RC = 0`（零输出，原 6 份重命名新 HTML 的尾随空白 100% 清零）**；
   - `git diff --check`：**`RC = 0`**；`git diff HEAD --summary`：**`ZERO_MODE_CHANGES`**。
2. **受影响 8 组定向单测（覆盖 `build_site{,_en}`、离线全文搜索与摘要、`legacy_redirects`、`A1` 隔离、Batch 2 H1/DOM、守恒器与正式 PDF 元数据摘要）**：
   - `python3 -m unittest -v tests.test_build_site_and_pdf tests.test_phase2_batch1_infra tests.test_phase2_batch2_part0_2 tests.test_phase2_regressions tests.test_phase3_regressions tests.test_revision_publication tests.test_phase2_conservation tests.test_phase5_pdf_regressions.TestCompiledReleasePdfContracts.test_release_pdf_size_and_metadata_digests`：
   - 原始输出：**`Ran 109 tests in 120.342s` — `OK`（`RC = 0`，`0 failures` / `0 errors` / `0 skipped`）**。
3. **Phase 2 双模式守恒与便携课程主页复验**：
   - `course_home/export_portable.py --check`（`98,443 B`）与 `course_home_en/export_portable.py --check`（`97,397 B, 0 stray CJK`）：**`OK`（`RC = 0`）**；
   - `verify_phase2_conservation.py --verify --mode migration` 与 `--mode baseline`：**双模式均 `[PASS]`（`RC = 0`）**。
4. **重建后双语发布总门禁（含新站点摘要、全文搜索索引与既有正式 PDF 交叉校验）**：
   - `scripts/quality_check.py`（**`RC = 0`**，新 `site/` 源摘要 `4d2739a44eb6` + 既有 `dist/omni-lm-tutorial.pdf` `6727eacce8ae`）：
     `QUALITY CHECK PASSED: 25 authored chapters, 8 research handbooks, 169 ZH figures & 99 reports, 6 labs, 112 WAVs (162 site players), 338 exercises, 548 equation tags, 251 lockfile repos, site/ & dist/omni-lm-tutorial.pdf verified.`
   - `scripts/quality_check_en.py`（**`RC = 0`**，新 `site_en/` 源摘要 `3cdbf1bf7d35` + 既有 `dist/omni-lm-tutorial-en.pdf` `27487e924fe4`）：
     `ENGLISH QUALITY CHECK PASSED: 84 language-bar docs, 25 EN chapters, 8 EN handbooks, 169 EN figures & 99 reports, 338 exercises, 548 equation tags, 162 site_en players, site_en/ & dist/omni-lm-tutorial-en.pdf verified.`
5. **重建后离线 Pages 整包构建与全链锚点核验（`scripts/stage_pages.py`）**：
   - 在 `/tmp/carbon_batch2_pages_stage2` 完整打包校验后即刻清理（零工作树残留）：
     **`Verified 14659 local links inside /tmp/carbon_batch2_pages_stage2`（`RC = 0`）**。

## 4. 最终工作树范围、Git 卫生与核心交付文件 SHA-256 清单

- **Git 状态与卫生核验（相对 `HEAD = 8434b437228dee7d5d2d3bffc62b3e139ae6f4b7`）**：`git diff HEAD --shortstat` 为 `192 files changed, 79036 insertions(+), 26334 deletions(-)`（监工已将首轮变更暂存并折叠 `6` 对重命名 `R`；本次定点修改 `scripts/build_site.py`、`scripts/build_site_en.py`、重编 `site/` + `site_en/` 及更新本报告 `reports/carbon_phase2_batch2_log.md` 后，请监工统一重新 `git add -A` 刷新暂存区）；**`git diff HEAD --check` 零空白错误（`RC = 0`）**，`git diff HEAD --summary` **`ZERO_MODE_CHANGES`**。

| 路径 | 权限 | 字节数 | SHA-256 |
|---|---|---:|---|
| `reports/phase2_conservation_baseline_2996be9.json` | `0644` | `2,116,819` | `139a89c2e8f121a6fa9c6a6a5391cece1640d7192c8d1a1fa18cfd3007b20cb7` |
| `reports/carbon_phase2_chapter_mapping_2026-12-21.json` | `0644` | `28,221` | `1a86e8876d5d4d4f107dd6b987efb7bc852552751fa1e6bc725e4fbd9d18cd26` |
| `reports/phase2_batch2_approved_deltas.json` | `0644` | `21,967` | `6c12c829bb4c29edf9b126f0ca7dae63f88d928aba77769db295e2f40d43647a` |
| `reports/phase2_conservation_batch2.json` | `0644` | `2,116,824` | `3f843c488dcae7d11c1eb9ce5caafd4aceb96d6b150d89e5f9ab5fb8c82f1d25` |
| `scripts/book_manifest.json` | `0644` | `58,016` | `f119c12933bd4fbdedafb7906dc865c84f1e30bc36c752007ad9a1522c5b9dc8` |
| `scripts/legacy_redirects.json` | `0644` | `33,880` | `b6b00e9107f10ff8bf7a1dba35e28290ca54cd73f9f41c5950ed30e21ec76e87` |
| `scripts/verify_phase2_conservation.py` | `0755` | `89,132` | `d52cb7c4330ba59d4cdd4af7989bcf1897707ba90d6bedfdbd215cb20603c51e` |
| `scripts/build_site.py` | `0644` | `74,997` | `12ac03dd45b78559f9c145c9d1d87bbb8e97e574b9d87d786ad89d23f37c2edd` |
| `scripts/build_site_en.py` | `0644` | `19,450` | `97f42d5ed66d6f115ed670c940dceab0f77fc5cb2905f79bbb51741444a522a1` |
| `scripts/build_pdf.py` | `0644` | `213,283` | `808b95edaaec0ba6c51c9306476c0399a76ed3b382249529bf77a1d84dd515c1` |
| `scripts/portable_figure_report_checks.py` | `0755` | `158,157` | `4167bf561013031b241b882e6538acb814a8c71d8864719940e3e77b5fd25a3e` |
| `scripts/run_portable_ci.py` | `0644` | `9,171` | `82debe532bc2654189c4d60835da75e7f70a74f2820f7cbadf4651831912c429` |
| `scripts/sync_glossary.py` | `0644` | `55,860` | `0a11735f14ef5a95df807b1fda1b7c167161620665854d6c7b43770d48887d70` |
| `scripts/exercise_numeric_checks.py` | `0644` | `35,950` | `4891d41021e08f41d8ccdc1208411619d3d7ea5193539297140647f17ca1e366` |
| `scripts/exercise_transfer_checks.py` | `0644` | `7,947` | `96efdeff2868c3da77f18d6b9474e019ff1dc0bbea2edf8bb6a64545ba7462c2` |
| `docs/glossary.md` | `0644` | `85,015` | `e88e6413ad66c6c13d5d4ddf6f48a8ae2013c452d0339e34ee5984e9ba310164` |
| `reports/paper_readings.tsv` | `0644` | `432,191` | `a985dbc28e5b10a2ac34359bcaea11396d6dc516a9d38e11ed8bfd2426320279` |
| `reports/claim_readings.json` | `0644` | `82,935` | `0ab2875c4d19727daba634ae49ba2627c9b8207390018d8e118fda3c3f266873` |
| `reports/bilingual_readings.json` | `0644` | `95,411` | `b23f363c76e092696bdcfa94b0cab8e0bcb3690795e796ac37a8b280f233ec07` |
| `chapters/00_overview.md` | `0644` | `49,415` | `8b6eb522d511f1e744250df4fd6cde20392f1c72b9ab77378e1ddd0a02978e01` |
| `chapters/00a_quickstart.md` | `0644` | `34,280` | `4fb5143cbb6f5dbe207b7e67f9e5632a401e44b5bf256f78a885abd059091c65` |
| `chapters/00_math-foundations.md` | `0644` | `151,543` | `2e49664443ac718f1a2de2ef8140576171e8bee6c972690b73af5afae4f8e6fc` |
| `chapters/04_asr-translation-speaker.md` | `0644` | `169,385` | `085fd463ed5b5b1b2c37a35d6c5d25f8bb25c9297a17c857e1fe4c89f1a9f61d` |
| `chapters/05_tts-speech-generation.md` | `0644` | `158,552` | `b29e599ec9e7901d822e4e05b343646b1b49549a8858276675cec9a38eed506d` |
| `chapters/06_multistream-omni-architectures.md` | `0644` | `132,347` | `2ffac99a20b5739c699ea41819364faca2fbb026c017a22590d2933462f68a29` |
| `chapters_en/00_overview.md` | `0644` | `47,237` | `1cc326025447f89e82dce3ccf6a39a4d4ca212365f3928604f649bf919827fb6` |
| `chapters_en/00a_quickstart.md` | `0644` | `33,368` | `ac634dbd4259bbe6c042a2da6aa3d1bd4cf74241ac8ebf924ef3b96670806a3e` |
| `chapters_en/00_math-foundations.md` | `0644` | `150,405` | `9bb535635d3ae014f85f71d54698e07c351ddd7ddb6d9a32bda1f7612f4a7ad1` |
| `chapters_en/04_asr-translation-speaker.md` | `0644` | `173,294` | `90c519d9492a167821ff918fd315ddc7f7d96559b091918017b132a85992e137` |
| `chapters_en/05_tts-speech-generation.md` | `0644` | `158,301` | `ec64cb234021717c53d8c4bdb6d2f3883d0bf2c8f7a364061780ef19f21d1ff4` |
| `chapters_en/06_multistream-omni-architectures.md` | `0644` | `126,599` | `1a0e257fb3c34c4557fe839908b07f10c118277b53ae8c087369589caa811c92` |
| `site/04_asr-translation-speaker.html` | `0644` | `298,343` | `2f8b2a293b890b890c62b29f08ed37ae1f85454d1f66a97a3d341abed0edcb09` |
| `site/05_tts-speech-generation.html` | `0644` | `286,096` | `88ce61f768ff1f98c16f45c1be8203f564a88e28dc03888c4eac68ed3fd9e2e0` |
| `site/06_multistream-omni-architectures.html` | `0644` | `254,726` | `2c892de12a4d32910e426fcd5160835d569d17c7c9beef290c1c93aeb801d161` |
| `site_en/04_asr-translation-speaker.html` | `0644` | `303,863` | `5f2b9f9bc2e630a87707416ebbb6c07518a78bf16c419f1a6c65f22b48e9db32` |
| `site_en/05_tts-speech-generation.html` | `0644` | `287,612` | `1bf66f75748085a3701aa9db5c034696e7a6cf796dfac22faf594ebe9d4a474d` |
| `site_en/06_multistream-omni-architectures.html` | `0644` | `249,485` | `aa6973c7ca2232a0d2806f5e31523b075fe421705eeafd46a0eaac463f623031` |
| `tests/test_phase2_batch2_part0_2.py` | `0644` | `20,597` | `6d77528c0025fef3ab1022d432658273e90fb8e35cecb439610969eafd1d5077` |
| `tests/test_phase2_conservation.py` | `0644` | `32,184` | `897242cd4a349e715ffb931fe0550a296727099e2f4c7e7197a7032b2cfc040a` |
| `tests/test_phase5_pdf_regressions.py` | `0644` | `66,336` | `4d2abce0e169b86ef8acbed1fc156436a03c5ed4925149901edf25ed6977205f` |
| `dist/omni-lm-tutorial.pdf` | `0644` | `41,452,412` | `bc61b08b83d17f2e6f966055dda1c09cf4b65ee75cb7a2c467256908169f356b` |
| `dist/omni-lm-tutorial-en.pdf` | `0644` | `40,130,277` | `19054166a6059595c02eb6baaa65b0d7a6cb45a5fd3804d749eccfdb5d4b549f` |
