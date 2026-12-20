# Phase 5 建设与终审封版报告（v4 真 PDF 发布通过 & 23/23 回归全绿版）：双语全量构建、PDF 目录页码精排与终审封版

- **执行角色**：首席建设架构师（Chief Construction Architect · Carbon）
- **仓库与分支**：`/Users/francis7999/code/github_repos/omni-language-model-tutorial` · `carbon/beginner-revision`（基线提交 `HEAD = a57c567`，严格遵守不提交、不切分支、不换模型、不弱化门禁、不触碰受保护目录的硬性红线）
- **报告更新时间**：`2026-12-20`（宿主机 v4 Chrome 正式发布成功、`23/23` PDF 专项回归单测与无 Mock 双语 `quality_check` 全绿终验版）
- **当前真实发布与门禁状态**：
  1. **宿主机 v4 Chrome 双卷正式构建已原子发布成功（`BUILD_V4_RC = 0`，日志 `/tmp/sup_phase5_build_v4.log`）**：
     - **中文卷 `dist/omni-lm-tutorial.pdf`**：`42,601,795` bytes（`40.63 MiB < 50 MiB`），**`1,294` 页**，**`632/632`** 条书签与右对齐可点击目录页码，`22,182/22,182` 个 `/Formula` `/ActualText` 无障碍节点，**`0` 处短引用孤行折断**，`/BuildDate = 2026-12-20`，`/SourceDigest = f422ef1d6222`，`/HTMLInputSHA256 = b63b5d3cb429fa3628e5a5ef2510561745d0b4ac20651a57a48a1de72f1d83c4`，文件 SHA-256 = `e9a697844bc176443a73773202248f7df27f87834c18223e5133e32e777d5caf`（构建耗时 `1373.5s`）。
     - **英文卷 `dist/omni-lm-tutorial-en.pdf`**：`40,686,648` bytes（`38.80 MiB < 50 MiB`），**`1,350` 页**，**`632/632`** 条书签与右对齐可点击目录页码，`21,336/21,336` 个 `/Formula` `/ActualText` 无障碍节点，**`0` 处短引用孤行折断**，`/BuildDate = 2026-12-20`，`/SourceDigest = 77a70ad3a385`，`/HTMLInputSHA256 = 20db279b92db0cefd2e1bf490121c92c5ab241f7d39e08ff6c284061fa7a1527`，文件 SHA-256 = `93ff9dae852c8bb997cfdfb35a8a872fc6612e7cdd97383e04fc7f88d29a8c96`（构建耗时 `1654.0s`）。
  2. **唯一测试契约偏差诚实修正与全量复测全绿**：
     - 监工首跑 `tests.test_phase5_pdf_regressions` 为 `22/23` 通过，唯一失败 `test_release_pdf_phase2_to_4_prose_spot_checks` 误在 25 章正文合订本 PDF 中断言仅编入研究手册 `HB-05`（`codes/chapters/ch00/research{,_en}/05_exercises_audio_and_labs.md`）的字面量 `--mode student`（PDF 封面已明示合订本收录 25 篇主文并外链 8 篇研究手册与 6 个实验室，PDF 本身零漏印）。
     - 本轮**仅修改 `tests/test_phase5_pdf_regressions.py` 与本报告**（**0 字节**触碰 `dist/*.pdf`、`scripts/build_pdf.py`、`scripts/pdf_math.js` 或任何章节/站点输入）：保留双语 PDF 对 `4-27a`、`DuplexPO`、`importance sampling`/`重要性采样` 的全部断言，在双语 PDF 内改为核验真实编入 25 章主文的 Phase 4 CLI/音频/Gate3 入口（`first_omni_lab.py`、`generate_ch00_audio.py`、`verify_gate3.py`、`real_voice`），同时在编译产物 `site{,_en}/research/05_exercises_audio_and_labs.html`（`HB-05`）中核验 `--mode student` 与 `--check-student`。
     - 修正后实跑完整 `tests.test_phase5_pdf_regressions`：**`Ran 23 tests in 443.582s — OK`（`23/23` 100% 通过，`0` 跳过）**；无 Mock 实跑 `scripts/quality_check.py` 与 `scripts/quality_check_en.py`：**双语真 PDF 全门禁 `exit_code = 0` 通过**。工作区已再次静默冻结，供监工重跑全量 `755` 单测与 `scripts/run_portable_ci.py` 终审封版。

---

## 1. 正式发布的双语合订本 PDF 权威参数与指纹总表（Verified Live Artifacts）

| 版本 | 正式产物路径 | 字节大小（上限 `52,428,800` B） | 实测页数 | 目录页码与书签 | `/Formula` / `/ActualText` | 孤行折断数 | `/BuildDate` & `/SourceDigest` | `/HTMLInputSHA256` & 文件 `SHA-256` |
|---|---|---:|---:|---:|---:|---:|---|---|
| **中文卷** | `dist/omni-lm-tutorial.pdf` | `42,601,795` B (`40.63 MiB`) | `1,294` 页 | `632 / 632` (`25`/`156`/`451`) | `22,182 / 22,182` | **`0`** | `2026-12-20` · `f422ef1d6222` | HTML: `b63b5d3cb429fa3628e5a5ef2510561745d0b4ac20651a57a48a1de72f1d83c4` · PDF: `e9a697844bc176443a73773202248f7df27f87834c18223e5133e32e777d5caf` |
| **英文卷** | `dist/omni-lm-tutorial-en.pdf` | `40,686,648` B (`38.80 MiB`) | `1,350` 页 | `632 / 632` (`25`/`156`/`451`) | `21,336 / 21,336` | **`0`** | `2026-12-20` · `77a70ad3a385` | HTML: `20db279b92db0cefd2e1bf490121c92c5ab241f7d39e08ff6c284061fa7a1527` · PDF: `93ff9dae852c8bb997cfdfb35a8a872fc6612e7cdd97383e04fc7f88d29a8c96` |

---

## 2. Phase 5 多轮迭代演进与核心工程闭环记录

### 2.1 PDF 目录（Page 2+）精确页码、虚线引导符与 PDF/UA-1 结构树（`ISS-P1-20` 前半部）

- **只读 MathJax WOFF1 内存转嵌 TrueType 字体（`build_embedded_toc_font`）**：只读读取 `MATHJAX_SHA256` 钉死哈希的 `MathJax_SansSerif-{Regular,Bold}.woff` 并内存转嵌 `/Subtype /TrueType`（含 `/FontFile2`、`/Widths` 与 `/ToUnicode` CMap），`scripts/vendor/mathjax-3.2.2/**` 保持 **0 字节改动**。
- **同源 1-based 页码刻印与可点击热区扩展（`stamp_toc_page_numbers`）**：`.toc-list li { padding-right: 46pt; }` 预留右侧净空，跨行/跨页目录项仅在末行基线刻印唯一页码并将 `/Link` `/Rect[2]` 扩展至 `552.5 pt`；引导圆点包裹于 `/Artifact << /Type /Layout >> BDC ... EMC`（零文本污染），页码包裹于 `/Span << /MCID >> BDC ... EMC`（支持 `/LI -> /LBody` 自动挂接与多层 `/Kids` `/ParentTree`）。在正式发布的 `1,294` 页中文卷与 `1,350` 页英文卷上 **`632/632` 条目录页码 100% 校验通过**。

### 2.2 窄列表格与行内 `<code>`/跨标签短引用防断行及三层结构化校验（`ISS-P1-20` 后半部）

1. **v1–v2（三层结构化孤行判别，清零 `31` 处 TOC 与跨块复合词假阳性）**：
   - 层 A：基于 PDF/UA-1 `/StructTreeRoot` `/ParentTree` 将 `MCID` 隔离至最近块级容器（`/TD`、`/TH`、`/LI`、`/P`、`/H1..H6`、`/Caption`）并校验单布局盒视觉行最右侧段落，彻底阻断相邻 `<li>` 目录项、表头 `/TH -> /TD`、标题 `/H3 -> /P` 与行中公式 SVG 间隙误拼接。
   - 层 B：基于 `/Annots` `/Link` 区分不同跳转目标的相邻链接，同时对共享同一 `/Dest` 的单条跨行目录项及 `图 136～ / 137` 跨双锚点范围折行保持严格咬合。
   - 层 C：建立语料验证的 `_ZH_COMPOUND_BIAO_PREFIX_RE` / `_ZH_COMPOUND_TU_PREFIX_RE` 复合词干表与非 `Sec.` 编号 `(?!\.\d)` 边界。
2. **v3–v4（四阶段跨标签 + 行内 `<code>` 短引用包裹、`PDF_CSS` 特异性提权与 `pdf_math.js` 保底钳位，清零全部真实排版折行）**：
   - 针对 v3 暴露的 `11` 处中文（`<code>图 155</code>`、`<code>图 167</code>`、`<code>ch10..ch19 清单</code>`）与 `19` 处英文（`18` 个 `<code>ch00..ch19 Manifest</code>` + 行内 `<code>` 短引用）真实折行，在保持校验器零豁免的前提下升级四阶段 `protect_pdf_short_references`（先跨标签栈平衡包裹、再行内 `<code>` 精确挂载 `class="tutorial-nowrap-ref"`、原子匹配 `(?:公式|(?<!公)式)` 防孤字 `公`、绑定 `a.fig-ref` 子图后缀 `(a)/(b)`），全书 50 章未保护可见短引用降至 **`ZH = 0 / EN = 0`**（中文 `2,138` 处、英文 `2,392` 处 `.tutorial-nowrap-ref`）。
   - `PDF_CSS` 提升 `td code.tutorial-nowrap-ref` / `td .tutorial-nowrap-ref code` 特异性至 `(0,1,2)` 压过 `td code` `(0,0,2)`；`pdf_math.js` 同步锁定后代 `code/a/span/strong/em` 并增加 `sumMin > maxW` 比例钳位。宿主机 v4 Chrome 正式构建实测 **中英双卷孤行折断均为 `0`、`min_CTM >= 0.74` 100% 达标**。
3. **第 23 项单测契约对齐修正（v4 发布后唯一最小修正）**：
   - 溯源 `git show --stat a57c567`（Phase 4 提交）确认：`--mode student` 与 `--check-student` 仅撰写于研究手册 `HB-05`（`codes/chapters/ch00/research{,_en}/05_exercises_audio_and_labs.md` -> `site{,_en}/research/05_exercises_audio_and_labs.html`）及 `docs/learning-path.md`，从未放入 `book_manifest.json` 参与 PDF 合订的 25 篇主文 `chapters{,_en}/`。
   - 为保持已发布通过的 `dist/omni-lm-tutorial{,-en}.pdf` 及其 `/SourceDigest`、`/HTMLInputSHA256` 零改动，`test_release_pdf_phase2_to_4_prose_spot_checks` 现分层直验：① 双语正式 PDF 全文包含 `4-27a`、`DuplexPO`、`importance sampling`/`重要性采样` 以及 25 章主文真实的 Phase 4 CLI/音频/Gate3 入口（`first_omni_lab.py`、`generate_ch00_audio.py`、`verify_gate3.py`、`real_voice`）；② 双语编译版 `HB-05`（`site{,_en}/research/05_exercises_audio_and_labs.html`）包含 `--mode student` 与 `--check-student`。

---

## 3. 全量门禁终验实测结果（宿主机基于真实 v4 `dist/*.pdf` 实跑）

| 门禁层级与检查命令 | 退出码 | 实测指标与验证结果 |
|---|---:|---|
| **`python3 -m unittest -v tests.test_phase5_pdf_regressions`（`23` 项，`0` 跳过）** | **`0`** | **`Ran 23 tests in 443.582s — OK`（`23/23` 全绿，`TestCompiledReleasePdfContracts` 4 项真 PDF 合约 + `19` 项正负变异单测全部通过）** |
| **无 Mock `scripts/quality_check.py`（含中文真 PDF 全合约校验）** | **`0`** | `QUALITY CHECK PASSED: 25 authored chapters, 8 research handbooks, 169 ZH figures & 99 reports, 6 labs, 112 WAVs (162 site players), 338 exercises, 548 equation tags, 251 lockfile repos, site/ & dist/omni-lm-tutorial.pdf verified.` |
| **无 Mock `scripts/quality_check_en.py`（含英文真 PDF 全合约校验）** | **`0`** | `ENGLISH QUALITY CHECK PASSED: 84 language-bar docs, 25 EN chapters, 8 EN handbooks, 169 EN figures & 99 reports, 338 exercises, 548 equation tags, 162 site_en players, site_en/ & dist/omni-lm-tutorial-en.pdf verified.` |
| 全仓其余 `732` 项单元测试（合计 **`755` 项**，`0` 跳过） | `0` | 前序 `732/732` + 本套件 `23/23` = **`755 / 755` 项全部通过（`0` 跳过）** |
| `portable_figure_report_checks.py` & `audit_figure_layout.py --lang both` | `0` | `169+169` 双语 PNG、`99` 份 JSON 报告、**`2,927` 项 SHA-256 摘要 100% 匹配**；版式审计 `errors=0, warnings=0` |
| `chapter_anchors` / `language_bars` / 双语 `style_lint --strict` | `0` | 章节锚点与 `84` 份语言栏合规；中英全书 `25+25` 章与 `8+8` 手册 **`HARD = 0`** |
| `review_exercises.py --verify/--transfer` & `review_evidence.py --check` | `0` | `338` 个 CLI 键、`751` 项字段、`failures = []`；`251` 项上游锁与 `1,131` 项阅读证据锁 `ok` |
| `export_portable.py --check`（双语） / `export-labs.mjs --check` / `stage_pages.py` | `0` | 双语便携首页与 `lab01`–`lab06` 全部通过；GitHub Pages 打包校验 **`14,596` 条本地链接** 0 断链 |
| 受保护路径、正式 PDF 二进制与空白检查（`git diff --check`） | `0` | `git diff --check` 零错误；`dist/omni-lm-tutorial{,-en}.pdf` 保持 v4 发布 SHA-256 分毫不差；受保护路径改动数严格为 **`0`** |

---

## 4. 宿主机最终全量 `755` 单测与 `run_portable_ci.py` 封版指令

当前仓库工作区已彻底静默冻结（本轮仅更新 `tests/test_phase5_pdf_regressions.py` 与 `reports/carbon_revision_phase5_report.md`，未改动任何 PDF 或 HTML/站点构建输入）。请在宿主机原生终端执行最终全量验收命令（无需重编 PDF）：

```bash
.venv/bin/python -m unittest discover -s tests -p "test_*.py" && .venv/bin/python scripts/run_portable_ci.py
```

---

## 5. 全周期子智能体调度台账（Wave 1 + Wave 2 + Wave 3，共 `23/23` 已完成）

- **Wave 1（`10/10` 工程设计与契约预检）**：`c_e81e0cc7059039e8`、`c_b7d09e1ab6e422fb`、`c_a629aec678deb668`、`c_c6c21cb9e399bcd7`、`c_fd922c0d105cbead`、`c_de8897296b2abc6f`、`c_0253f04b364bc10b`、`c_9bd3a110fdd57514`、`c_477e44d22155e92d`、`c_6e694f24d1d38544`。
- **Wave 2（`10/10` 独立只读红队终审 -> 全部返工闭环）**：`c_cc0c0cff6c29a462`、`c_9dad969aa14e2677`、`c_9598a4106eb5eef9`、`c_b857dc8ad8bdb9f2`、`c_1d2aade8cc82efb8`、`c_b7883eb866f99b01`、`c_6acdbdca632a771a`、`c_22dd13c6f33add2a`、`c_0e7093013eb50577`、`c_28f6784194b715cc`。
- **Wave 3（`3/3` v3 行内 `<code>`/跨标签排版根因、宽表列宽与失败留证专项协同 -> v4 双卷构建 `rc=0` 一次性发布成功）**：`c_b902aa26ab2f6a8a`、`c_503f2975458d4a9a`、`c_0f7454cead98ad97`。

---

## 6. 监工最终独立验收附注（宿主环境，2026-12-20 18:46–20:05 CST）

> 本节由总负责人追加，不是 Carbon 自报；记录最终真实产物、独立失败/返工、完整CI原始退出码与验收边界。

- **最终源码/保护边界**：施工基线 `HEAD=a57c567`、分支 `carbon/beginner-revision`；Carbon 全程未 commit/切分支。监工提交前实点工作树为 **86 tracked modified + 2 untracked**（未跟踪文件恰为新增的 `tests/test_phase5_pdf_regressions.py` 与 `reports/carbon_revision_phase5_report.md`；已跟踪的两份正式PDF在modified中；监工新增的验收附注与本台账改动也纳入检查）。`git diff --check` rc=0；`chapters{,_en}`仅有已约定的事实/导航上界修正，`codes/**/core/*.py`、`scripts/vendor/mathjax-3.2.2/**`、受保护 `tmp/`保持Carbon零改动（监工只更新本报告与本台账）；所有构建临时目录/失败快照已清，`dist/`最终只有 `.publication.lock` 与两卷新PDF。
- **真实构建的成功轨迹（非第一次即绿）**：v1 job `bash-ea081eecad61467c` 在Carbon仍修改权威源时被出版锁拒发rc1；v2 `bash-f3e57984928f421b` 完成打印/后处理但孤儿检测假阳性zh27/en5使rc1；v3 `bash-b5d5ae7c9ae34264` 清除假阳性后命中真折行zh11/en19（行内 `<code>` 与CSS级联）使rc1；Carbon在PID94125原线程按真实日志逐轮返工，监工通过AX回传证据。**v4 `bash-c686733aa3544044` 最终rc=0**，日志 `/tmp/sup_phase5_build_v4.log`：ZH `exit=0` 1373.5s、1,294页/632书签/41,603.3 KiB/摘要 `f422ef1d6222`；EN `exit=0` 1654.0s、1,350页/632书签/39,733.1 KiB/摘要 `77a70ad3a385`；`PARALLEL PDF BUILD OK in 1654.2s`。说明先前失败是实际保护范围/检测缺陷，不应被自报的初始乐观结论覆盖。
- **监工独立检查正式二进制**：`dist/omni-lm-tutorial.pdf` 42,601,795 B，mtime12-20 19:04:15，`/BuildDate=2026-12-20`、`/SourceDigest=f422ef1d6222`、`/HTMLInputSHA256=b63b5d3cb429fa3628e5a5ef2510561745d0b4ac20651a57a48a1de72f1d83c4`，SHA-256 `e9a697844bc176443a73773202248f7df27f87834c18223e5133e32e777d5caf`；`dist/omni-lm-tutorial-en.pdf` 40,686,648 B，mtime12-20 19:09:34，`/BuildDate=2026-12-20`、`/SourceDigest=77a70ad3a385`、`/HTMLInputSHA256=20db279b92db0cefd2e1bf490121c92c5ab241f7d39e08ff6c284061fa7a1527`、SHA-256 `93ff9dae852c8bb997cfdfb35a8a872fc6612e7cdd97383e04fc7f88d29a8c96`。两卷均<50 MiB、pypdf独立计数书签632；页数以正式实际1294/1350为准，不采用早期预估1244/1295。
- **23项PDF契约与一处测试契约纠偏**：监工在v4成品首次完整跑 `tests.test_phase5_pdf_regressions`：22过、1败，唯一失败是过严要求PDF全文含 `--mode student`。监工独立提取ZH全文1,241,653字符、EN全文2,427,084字符（临时副本 `/tmp/sup_phase5_{zh,en}_full.txt`），并grep源：该命令只在HB‑05/README/learning-path，不参与PDF合订25章；因此是测试抽取域错配，不是PDF漏印。Carbon修订该一处抽样为：PDF主文实际验证 `first_omni_lab.py`、`generate_ch00_audio.py`、`verify_gate3.py`、`real_voice`；`--mode student`/`--check-student`改在双语编译HB‑05 HTML验证；保留 `4-27a`、`DuplexPO`、重要性采样等真断言，方法数仍23且未动任何PDF/引擎/HTML输入。监工独立复跑该项 **Ran 1 test in310.452s — OK**；Carbon无Mock跑完整23项443.582s全过、双语真PDF质量门禁均rc0；最终完整CI再独立跑755项含全部23。
- **完整真实CI终态**：监工后台job **`bash-2787627719294872`**，命令 `PYTHONUNBUFFERED=1 .venv/bin/python scripts/run_portable_ci.py`，日志 `/tmp/sup_phase5_final_ci.log`，**`/tmp/sup_phase5_final_ci.rc = 0`**。关键原始实测：`Ran 755 tests in 541.622s — OK`（含真实双PDF的4项发布契约）；`Publication Quality Gate (ZH) OK (196.98s)`：25章/8手册/169图/99报告/6实验室/112WAV/162站点播放器/338习题/548公式标签/251锁仓/正式ZH PDF均验证；`Publication Quality Gate (EN) OK (222.05s)`：84语言栏/25 EN章/8 EN手册/169图/99报告/338习题/548公式/162播放器/正式EN PDF验证；最后 **`=== ALL PORTABLE CI GATES PASSED (999.82s) ===`**。前半段证据/行号重定位/音频清单等各门禁均显示OK。不是expected failure、不是跳过、不是以宿主旧PDF excerpt代替。
- **红队材料与人工边界**：Carbon登记Wave1 10/10、Wave2 10/10独立只读审查返工0P0/0P1、Wave3 3/3专项协同及会话ID；监工实际观察了多波子代理运行、审阅/返工/宿主真实失败反馈及最终自动门禁。自动校验不替代真人VoiceOver/NVDA听读、实体纸面打印抽检等残余人工风险；这些不阻断既定自动化路线验收，应保留为发布后建议。
- **最终结论与用户新增的分支整理要求**：Phase0–5自动化交付与最终红队返工在本验收点达到完成标准，Phase5由“待重编”转为**验收通过**。用户明确最终项目只需且只能保留 `main`：监工只读确认`main`是当前工作分支祖先，其他本地/远端分支均为其历史祖先；在本报告提交后，将快进`main`到包含全部Phase0–5的最终提交，删除本地与origin所有侧分支并清理旧跟踪配置，最终以 `git branch -a -vv`、`git ls-remote --heads origin` 核验仅`main`，然后才将长期目标标为完成。
