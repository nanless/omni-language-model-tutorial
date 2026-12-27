# AGENTS.md — 本仓库的长期协作规范

🌐 **简体中文** ｜ [English](AGENTS_EN.md)

> 每次修改本仓库前先通读本文件。本文件规定内容质量、数学与实验规范、三层分流、单一事实归属（SSOT）、工程边界及发布验证门禁。
> 规则发生冲突时，按第 2.1 节的优先级处理，不要机械执行低优先级条款。

## 1. 项目定位与文件地图

### 1.1 教程定位与教学承诺

本项目是一套中英双语开源系统教材《全模态与语音语言模型教程：从底层原理到 Voice Agent 工程实践》（`omni-language-model-tutorial`），对标姊妹书《麦克风阵列信号处理》，服务于本科生/研一初学者、算法研究者与实时语音系统工程师。

全书 2.0 完整双语版本已交付并由 `scripts/run_portable_ci.py` 持续守卫：涵盖 **26 + 26 篇双语主文档**（导读、`00a`、第 0～16 章核心主线、4 篇前沿与 3 篇附录）、**8 + 8 篇 Layer-2 源码与实战手册**（`HB-00`–`HB-07`）、**23 + 23 册独立习题册**（332 道分章题 + 6 道附录 C 题 = **338 道 CLI 习题**，另含 **12 道独立 `CAP-XX` 系统设计大题** `CAP-03/04/05/06/07/09/10/11/13/14/15/19`，分开计数）、**441 处单编号 `\tag{c-k}` 公式（另含第 15 章 3 处聚合分组 `\tag`，共 444 处正文公式 `\tag`；门禁下限 `min_equations: 420`）**，以及上游锁表与证据底座（**268 个锁定开源仓库**、**88 个 D2 扩展模型 `extended_catalog`**、**7 项全球音频 AI 法规 `regulations`**、**28 条 API 生命周期通告**、**831 篇活跃论文**、**88 语料 + 88 基准**、**1,070 项证据锁**、**17 个闭源系统**与 `L01–L29`（29 条）四层许可审计）。

配套实验与离线出版物包括 **36 套零 GPU 纯 NumPy 内核**、**14 套 `< 120` 行微玩具（`codes/toys/toy01..14`，含 `toy13` 音频反讽与 `toy14` 评测陷阱）**、**4 营零 GPU 实战营（`workshops/01..04/`，20 项冒烟测试：`6+3+5+6`）**、**86 套 / 896 项单元测试**、**92 对双语 SVG（45 对教学示意图 + 47 对原生双语架构图 `svg_arch_*.svg`）+ 169 对双语编号 PNG**（配 99 份定量 JSON 核验报告）、**162 段随仓 WAV**（含 Audio Pack v2）、**17 枚离线双语交互浏览器工具**（6 综合实验室 + 11 微仿真器 `sim01..19`，其中 9 枚含音频听诊条）、**每站 62 活页 + 28 重定向 = 90 HTML** 的双语离线课程站（含四大工作台 `labs.html` / `architectures.html`〔59 件展品 / 12 大赛道〕/ `ecosystem.html` / `glossary.html` 与每站 315 个 `<audio>` 播放器：首页 12 + 正文与附录 269 + 手册 6 + 习题册 5 + 实验室大厅 23）、全仓 **140 份（70 对）双语语言栏文档**，以及 `dist/` 中入库的 8 份 2026-12-25 标签化三卷 PDF/UA-1 出版物（6 册三卷 + 2 份默认兼容主册：中文三卷合计 `1,012 页 / 47.39 MiB / 764 书签 / 8,952 公式`，英文三卷合计 `1,067 页 / 40.90 MiB / 764 书签 / 8,897 公式`；分卷与资产细分台账见 `README.md` 与 `scripts/book_manifest.json`）。

每章正文均同时交付四项内容：

1. **准确的定义与物理/信息论直觉**（零先用后定义）；
2. **不跳关键步骤的完整推导**（禁用跳步省略措辞）；
3. **可纸笔复算并配有纯 NumPy 零 GPU 代码的数字算例**（关键听觉机制配统一导出增益 WAV）；
4. **明确的适用前提、一句话可证伪失效边界与工程选型依据**。

### 1.2 源文件与生成物分类表

修改前先判断文件属于**权威源文件**还是**衍生生成物**。生成物出现问题时，必须修改对应源文件或构建脚本并重新生成，不得直接手改 PNG、WAV、HTML 或 PDF。

| 资产类别 | 权威路径与产物 | 作用 | 修改与核验规则 |
|---|---|---|---|
| **全书清单 SSOT** | `scripts/book_manifest.json` | 章节、手册、交互工具、图表、21 项禁用 arXiv ID、6 项退役简称与容量上限唯一配置 | 维护章节或图表清单时同步更新 `authored` 标记，由构建器与门禁共同读取 |
| **正文与独立习题源** | `chapters/*.md`、`chapters_en/*.md`、`exercises/*.md` 与 `exercises_en/*.md` | 26 + 26 篇双语主文档与 23 + 23 册独立习题册（正文 441 处单编号 `\tag{c-k}` 公式 + 第 15 章 3 处聚合分组 `\tag` = 444 处） | 单章软目标 `<= 235 KB`，**CI 硬上限 `250 KB`**；核对跨章链接、习题锚点、标题层级与中英 `\tag{c-k}` 一致性；**参与 PDF 编译的正文严禁硬编码当前 PDF 精确页数** |
| **零 GPU 教学代码核、微玩具与实战营** | `codes/chapters/{ch00..ch19,appendix_a..c}/`（共 23 包；第 12/13 章共用 `ch10`，映射见 `scripts/omni_lab.py list`）、`codes/toys/`、`workshops/01..04/`、`codes/chapters/ch00/cli_runner.py`、`scripts/omni_lab.py` | 36 套纯 NumPy 逻辑核（58 个 `core/*.py` 模块）、14 套 `< 120` 行微玩具（`toy01..14`）、4 营实战营（20 项冒烟测试：`6+3+5+6`）、共用 `cli_runner.py` 与 `omni_lab.py` **8 子命令**（`list / labs / run / audio / doctor / toy / check / workshop`）、338 道 CLI 习题（+ 4 道仅 CLI 扩展 `E11-09`–`E11-12`；另配 12 道独立 `CAP-XX` 系统设计大题分开计数）与 `io_contracts.py` | 只改唯一真实实现，单章练习执行 `<= 0.6 s`；`pyproject.toml` 核心仅依赖 `numpy>=1.26`（Python `>=3.10`），出版 5 包位于 `.[publish]`；全量单测与实战营冒烟测试离线 CPU 运行，测试期望不得循环自产自验 |
| **试听音频资产** | `codes/chapters/ch00/audio/MANIFEST.json`、各章 `audio/`、`assets/audio/real_voice/`、`assets/audio/real_voice/downloaded/`、`assets/audio/v2/MANIFEST_V2.json` 与 `assets/audio/audio_peaks.json` | 随仓 162 段 WAV（真实母源、LibriVox 切片、18 套章节对照与 Audio Pack v2 专有教学 WAV）、波形峰值索引及 16 段规划中 CC0/CC-BY 真实短锚点规范 | 同组共用显式导出增益，禁止逐文件峰值归一化；HTML `<audio>` 禁用自动播放并提示调低音量；Audio Pack v2 须通过 `build_audio_pack_v2.py --check` 与 `audit_audio_v2.py` |
| **Layer-2 源码手册与锁表** | `codes/chapters/ch00/research/*.md`、`research_en/*.md`、`SOURCES.lock.json`、`COVERAGE{,_EN}.md`、`THIRD_PARTY{,_EN}.md`、根目录 `THIRD_PARTY.md`、`docs/`（含 `docs/beginner_qa.json` 与 `docs/maintainers/denylist-and-governance.md`）与 `reports/`（含 `reports/snapshots/2026-12.json`） | `HB-00`–`HB-07` 双语手册、268 仓五级四层许可锁表（默认可拉取 201 仓 + 显式授权 67 仓含 `strong_copyleft`）、语料/基准与证据锁表、`docs/` 读者与评审指南，以及 `reports/` 21 份核心台账 | 仅记录一手官方源与四层许可（代码/权重/数据/依赖）；商业价格与榜单以日期戳隔离；`reports/` 仅保留 13 份核心证据台账 + 8 份 Phase 2 守恒 JSON（共 21 份文件），严禁写入过程审查 Markdown 或删除这 21 份文件 |
| **绘图脚本与编号插图** | `scripts/make_quant_part{1,2}.py`、`scripts/quant_style.py`、`scripts/concept_part{1..5}.py`、`scripts/make_figures_en.py`、`scripts/svg_kit/`（14 个渲染脚本：6 个教学脚本 + 8 个 `render_arch_01..08_*.py`，配 `layouts.py`、`arch_primitives.py`、`build_all.py`、`chrome_audit.py`）、`scripts/make_svgs_en.py`、`scripts/svg_en_translations.json`（`1,994` exact / `6` `svg_overrides` / `7` `style_overrides`）→ `figures/`、`figures_en/`、`figures/svg/` 与 `figures_en/svg/` | 92 对双语 SVG（45 对教学示意图 + 47 对原生双语架构图 `svg_arch_*.svg`）、169 对双语编号 PNG（99 张 160 DPI 不透明定量图 + 70 张不透明 256 色 `P` 模式概念图）与 99 份定量 JSON 报告；含 `imshow`/`pcolormesh`/`contourf` 的连续频谱热力图如 `fig02/16/32/34/35/37/40/42/51/71/84/161` 保持 24-bit `RGB` 防色带 | 统一经 `quant_style.save_figure_png(..., palette_quantize="auto")` 保留 160 DPI（`pHYs`）并嵌入 `SourceScript`/`SourceScriptDigest`、`NumericalReportDigest` 与 `TranslationTableDigest`；`pdf_optimize.py` 将 `<= 256` 色光栅图无损转为 PDF `/Indexed` 8-bit；不得手改 PNG/SVG 或烘焙审计术语 |
| **交互式浏览器工具** | `assets/readme/lab/lab01..lab06_*.html`、`sim01..sim19_*.html`、`export-labs.mjs`、`check-labs-browser.mjs` | 17 枚零安装离线双语交互浏览器工具（6 综合实验室 + 11 章节微仿真器，含 `sim17_audio_reasoning_sarcasm.html`、`sim18_duplex_timeline_microscope.html`、`sim19_serving_rl_step_sandbox.html`；Lab 1/3/4/5/6 与 Sim-01/02/13/16 含音频/Audio Pack v2 听诊条，全部支持 `?embed=1&tab=<name>`） | 每实验室必配“关键反例”开关与共享增益合成；与对应 Python 核交叉验证，经 `export-labs.mjs` 离线校验并由 `check-labs-browser.mjs` 做浏览器烟测；英文链接务必带 `?lang=en` |
| **构建与发布门禁** | `scripts/` 69 个顶层 `.py`（不含 `__init__.py`；含 `build_{site,pdf}{,_en}.py`、`build_pdf_both.py`、`pdf_optimize.py`、`stage_pages.py`、`site_shell.py`、`site_data_bundle.py`、`omni_lab.py`、`quality_check{,_en}.py`〔默认启用 `--strict-deep-links`〕、`portable_figure_report_checks.py`、`style_lint.py`、`prose_lint_en.py`〔默认启用 `--strict-fragments`〕、`sync_ssot_artifacts.py`、`build_audio_pack_v2.py`、`audit_audio_v2.py`、`extract_exercises_v2.py`、`run_portable_ci.py` 等）、`schema/architectures_ssot.json`、`scripts/site_assets/{site.js,architectures_app.js}`、`serve_site.py`、`verify_site_browser.mjs`、`scripts/vendor/mathjax-3.2.2/` | 双语离线课程站（每站 62 活页 + 28 重定向 = 90 HTML，四大工作台 `labs.html` / `architectures.html`〔59 件展品 / 12 大赛道〕/ `ecosystem.html` / `glossary.html`，每站 315 个 `<audio>` 播放器；`site_shell.py` 顶栏左侧 5 项主导航 + 右侧 4 项控件；`site.js` 经 `mathReflowChain` + `watchMathStartup()` 串行重排并调用 `fitWideDisplayMath`）、Pages 打包发布、本地 HTTP 206 预览与三视口 CDP 站点验收（`--viewports 1440x900,1280x800,390x844`）、140 份（70 对）语言切换顶栏同步、证据行号重定位与哈希核验、离线 MathJax SVG 标签化三卷 PDF/UA 出版物（`--volume all`）与 GitHub Actions | `scripts/vendor/mathjax-3.2.2/` 保持原字节与 Apache-2.0；`quality_check{,_en}.py` 默认启用 `--strict-deep-links`，`prose_lint_en.py` 默认启用 `--strict-fragments`（降级诊断需显式传 `--no-strict-*`）；PDF 强制 `< 50 MiB`、CTM `>= 0.74`、`pdf_min_pages: 320`、`pdf_min_formulas: 2500` |
| **工作区任务技能** | [`omni-figure-pipeline`](.agents/skills/omni-figure-pipeline/SKILL.md)、[`omni-chapter-evidence-sync`](.agents/skills/omni-chapter-evidence-sync/SKILL.md)、[`omni-release-and-ci`](.agents/skills/omni-release-and-ci/SKILL.md)、[`omni-audio-lab-authoring`](.agents/skills/omni-audio-lab-authoring/SKILL.md)、[`omni-exercises-and-kernels`](.agents/skills/omni-exercises-and-kernels/SKILL.md)、[`omni-upstream-and-benchmarks`](.agents/skills/omni-upstream-and-benchmarks/SKILL.md) | 6 套标准化工作流技能，覆盖制图审计、章节证据同步、发布 CI 门禁、音频/浏览器实验室、零 GPU 代码核练习与上游锁表/基准核验 | 涉及对应流程时先按 `SKILL.md` 核对步骤与门禁；变更脚本接口时同步更新技能文档 |
| **编译产物** | `site/**`、`site_en/**`、`dist/combined*.html`、`dist/omni-lm-tutorial-vol{1,2,3}.pdf`、`dist/omni-lm-tutorial-en-vol{1,2,3}.pdf`、`dist/omni-lm-tutorial.pdf`、`dist/omni-lm-tutorial-en.pdf` | 衍生生成物 | 禁止手改；`combined*.html` 不入 Git，`dist/` 入库全部 8 份正式 PDF（6 册三卷 + 2 份默认兼容主册）并写 `/SourceDigest`、`/HTMLInputSHA256`、`/BuildDate` |

### 1.3 高频构建与核验命令

所有命令均在仓库根目录使用 `.venv`（`pyproject.toml` 核心仅依赖 `numpy>=1.26`、Python `>=3.10`；出版与构建 5 包位于 `.[publish]`）执行：

```bash
# 1. 运行一键体检、微玩具、实战营冒烟测试与全量单元测试（86 套 / 896 项 + 4 营 / 20 项）
.venv/bin/python scripts/omni_lab.py doctor
.venv/bin/python scripts/omni_lab.py toy 01
.venv/bin/python scripts/omni_lab.py workshop smoke
.venv/bin/python -m unittest discover -s tests -v

# 2. 生成插图并同步章节锚点与 140 份（70 对）双语顶栏
.venv/bin/python scripts/make_quant_part1.py
.venv/bin/python scripts/chapter_anchors.py --write
.venv/bin/python scripts/language_bars.py --check

# 3. 构建双语静态课程站（每站 62 活页 + 28 重定向 = 90 HTML）与离线 MathJax 标签化三卷 A4 PDF
.venv/bin/python scripts/build_site.py
.venv/bin/python scripts/build_site_en.py
# 本地交互式正式构建一律采用独立双进程并行（故障隔离，各自经 dist/.publication.lock 原子提交；--fast 仅限草稿严禁发布）
# 注：scripts/build_pdf_both.py 因单边失败会销毁共用临时目录中的另一语种成品，仅限于无状态 CI workflow（如 .github/workflows/candidate.yml）
.venv/bin/python scripts/build_pdf.py --volume all --build-date 2026-12-25 &
.venv/bin/python scripts/build_pdf_en.py --volume all --build-date 2026-12-25 &
wait

# 4. 执行双语文风审计、事实与数据同步门禁、Audio Pack v2 审计、证据行号核验、图表版面审计、发布质量门禁与全量便携 CI
.venv/bin/python scripts/style_lint.py --strict
.venv/bin/python scripts/style_lint.py --strict --en
.venv/bin/python scripts/prose_lint_en.py --strict
.venv/bin/python scripts/audit_fact_preservation.py --baseline-ref HEAD --mode check
.venv/bin/python scripts/sync_ssot_artifacts.py --check
.venv/bin/python scripts/site_data_bundle.py --check
.venv/bin/python scripts/apply_real_voice_fade.py --check
.venv/bin/python scripts/build_audio_pack_v2.py --check
.venv/bin/python scripts/audit_audio_v2.py
.venv/bin/python scripts/sync_glossary.py --check
.venv/bin/python scripts/svg_kit/build_all.py --check
.venv/bin/python scripts/make_svgs_en.py --check
.venv/bin/python scripts/build_audio_peaks.py --check
.venv/bin/python scripts/relocate_evidence_lines.py --check
.venv/bin/python scripts/portable_figure_report_checks.py
.venv/bin/python scripts/audit_figure_layout.py --lang both --fail-on-error
.venv/bin/python scripts/figure_evidence.py
.venv/bin/python scripts/quality_check.py
.venv/bin/python scripts/quality_check_en.py
.venv/bin/python scripts/run_portable_ci.py

# 5. 可选：全部 17 枚交互浏览器工具无头烟测（6 个综合实验室 + 11 枚章节微仿真器；需本机 Node.js 22+ 与 Chrome/Chromium，基于 CDP 零 npm 依赖）
node assets/readme/lab/check-labs-browser.mjs
```

## 2. 规则优先级、单源归属与变更边界

### 2.1 三项不可妥协硬约束

- **遵守系统安全与数据完整边界**：不执行越权或破坏性操作，不覆写用户已有改动或破坏 Git 历史。
- **遵守任务范围与授权边界**：绝不为填表、补数字或迎合语气编造事实、公式、基准分、URL 或 arXiv 编号；未公开超参明确标注边界。
- **保证事实与数学准确**：每篇引用须对应核验通过的一手来源；不得写入 [`scripts/book_manifest.json`](scripts/book_manifest.json) 登记的 **21 项禁用 arXiv ID**（`denylisted_arxiv_ids`）或 **6 项退役非规范简称**（`retired_acronyms`），完整勘误总账归档于 `HB-06`。

满足上述硬约束后，质量权衡按严格顺位：**① 原始来源可靠与结果可复现 → ② 读者可理解与自然教学叙事 → ③ 跨章一致与生成物同步 → ④ 版式与局部润色**。

### 2.2 单一事实来源（SSOT）防重复铁律

- **模型、算法与基准唯一归口**：每个旗舰模型与核心模块只在主责章节做完整解剖——`Mimi`/`NeuCodec` 归第 3 章、`Qwen3/3.5-Omni` 归第 6 章、`Audio Flamingo 3`/`Step-Audio-R1` 归第 7 章、`Meta SAM Audio` 归第 8 章、`Moshi`/`PersonaPlex`/`MiniCPM-o 4.5` 归第 9 章、`Gander` 归第 10 章、数据治理与多模态预训练归**第 `11` 章**、多模态 SFT 与音频 RL 推导唯一归**第 12～13 章**与附录 C `§23.1`（第 5/7/9 章不得抢先推导 RL 公式）、七大 SOTA 矩阵与 88 语料/88 基准归第 15 章与 `HB-06`、`VibeVoice`/`VoxCPM2`/`DIFFA-2` 归第 17 章、端到端综合实战归 **`HB-07`**；其余章节仅允许 1～3 句对比与反向链接。同时，**第 3 章 §3.3.4**（声调 $f_0$）与**第 4 章 §4.2.5**（语码转换）与**第 4 章 `§4.3`**并列为 Track B 核心扩展。
- **零先用后定义（Zero-PUBD）**：第 3/4/8/11 章在首次提及评测指标时须配 5 行“最小操作指标盒”并指向第 15 章；不得把关卡 3 数学漏入第 0 章。
- **无占位符发布**：发布版 Markdown、HTML 与 PDF 不得残留未完成占位标记或空白链接。

## 3. 四条音频评测红线与八要素性能口径

凡正文或表格给出定量指标，须齐备八要素——数据集与划分、声学条件、算法与因果/前瞻配置、指标定义与优劣方向、同条件基线、统计聚合与种子、算力与延迟语境、一手出处——并严守四条音频领域红线：

1. **禁止跨听测面板直接比较绝对 MOS 分**（仅限同组盲听、CMOS、MUSHRA 或置信区间对比）；
2. **代理指标（UTMOS、FAD、Whisper/Audio-LLM 裁判）绝不等同于真人盲听**（同时区分 `SIM-o` 与 `SIM-r` 及 Whisper 文本归一化陷阱）；
3. **严格区分 `streaming`、`strictly causal` 与实测实时**（明确前瞻帧数、硬件 SKU、并发路数与按**新增帧移时长**归一化之 `RTF`）；
4. **伪影探针强制核查**（降噪、量化、低码率编解码均须同步检查副语言、声调与高频擦音畸变）。

## 4. 深度数学五步法、全局符号（`N1–N9`）与文风宪章

- **五步展开协议**：① 物理/信息论直觉（中文 $\le 120$ 字 / 英文 $\le 75$ 词，零未定义符号）→ ② 1D/2D 极小手算玩具例 → ③ 零跳步 `aligned` 推导与退化极限自检 → ④ 配套图示导读 → ⑤ 一句话可证伪失效边界。
- **全局符号基准 `N1–N9`**（详见附录 A `21_appendix-symbols-math.md`）：
  - `N1`：波形采样 $n$（$f_s$），STFT $[k,\ell]$，离散 token 步 $t$（$f_r$），码本层 $q\in\{1,\dots,Q\}$，文本索引 $i$，RNN-T 标签 $u$；
  - `N2`：连续流时间 $\tau\in[0,1]$（两端 $\tau_{\mathrm{src}},\tau_{\mathrm{dst}}$），延迟偏移 $\Delta$；
  - `N3`：向量 $\mathbf{h}_t$、矩阵 $\mathbf{W}$、梅尔谱 $\mathbf{M}_{\mathrm{mel}}$、二值掩码 $\mathbf{m}_{\mathrm{bin}}$、码本 $\mathbf{e}_{q,k}$；
  - `N4`：双流上标 $^{(\mathrm{usr})}, ^{(\mathrm{sys})}$，双系统上标 $^{\mathrm{think}}, ^{\mathrm{talk}}$；
  - `N5`：引导强度 $w_{\mathrm{cfg}}$，温度 $T_{\mathrm{temp}}, T_g$，策略 $\pi_\theta$，组相对优势 $\hat{A}_j$；
  - `N6`：基频 $f_0$，FOA 压力 $W_{\mathrm{FOA}}$，判别器 $\mathcal{D}_\phi$ vs WER 删除数 $N_D$；
  - `N7`：十进制 `bps/kbps`，二进制 `MiB/GiB`，`RTF` 按帧移归一化；
  - `N8`：`\mathrm{j}`、`^\top`、`^H`、`\mathbb{E}[\cdot]`，仅用 `$`/`$$`，公式内不得混入中文标点；
  - `N9`：跨仓张量轴序统一在附录 A 显式对照（如 `(B,T,Q)` vs `(B,Q,T)`）。
- **文风与三层分流**：正文平实克制，称“本书/本教程”；中文范围用全角“～”，小数带前导零；段落建议目标中文 200～520 字（软告警 `> 580` 字，防倾倒硬上限 `1,200` 字）、英文 60～155 词（软告警 `> 175` 词、单句段软告警 `> 110` 词，防倾倒硬上限 `360` 词），括号内补充软告警 `> 120` 字（鼓励将复杂括号展开为独立教学短句；防倾倒硬上限 `360` 字），文献堆砌软告警与硬阻断分层拦截（软告警 `survey_wall`：`>= 5` 个唯一 arXiv ID 或 `> 300` 字内 `>= 4` 个年份；硬阻断 `citation_dump_wall`：`>= 8` 个唯一 arXiv ID 或 `> 300` 字内 `>= 7` 个年份）；杜绝嵌套括号、跳步速通词、严厉训斥与防御式免责刷屏；绝不将 Layer 2（SDK 样板与 GPU 命令）和 Layer 3（SHA、单测名、内部审计号）倒灌进 Layer 1 正文。

## 5. 双重许可与多轮对抗收敛

- **双重许可**：原创代码、脚本与测试采用 **MIT 许可证**（[`LICENSE`](LICENSE)）；原创正文、研究手册与教学插图采用 **CC BY-NC-SA 4.0**（[`LICENSE-DOCS`](LICENSE-DOCS)）；第三方组件（本地 `scripts/vendor/mathjax-3.2.2/`）、随仓真人语音切片（`assets/audio/real_voice/`）、真实短语音锚点及 `_downloads/` 严格保留原许可，绝不重新许可，完整声明见 [`THIRD_PARTY.md`](THIRD_PARTY.md)。
- **多轮对抗收敛**：多模块或全书级改稿与盲审默认按 **8 路并行独立子代理**（文件写入范围严格互斥）拆解派发；大规模并行修改完成后，须另派全新只读视角独立交叉盲审并按严重度闭环修复——硬发布门槛为连续一轮盲审收敛至 **`0 P0 / 0 P1`**，重大版本终审进一步清零全部可操作 **`P2`**，并复验最新成品且通过全部门禁：`style_lint.py --strict`、`style_lint.py --strict --en`、`prose_lint_en.py --strict`（默认启用 `--strict-fragments`，检查全部 `chapters_en/*.md`，改动英文习题册/手册时附 `--files <paths...>` 覆盖全量目标，降级诊断传 `--no-strict-fragments`）、`sync_ssot_artifacts.py --check`、`build_audio_pack_v2.py --check`、`audit_audio_v2.py`、`portable_figure_report_checks.py`、`quality_check.py`、`quality_check_en.py`（默认均启用 `--strict-deep-links`，降级诊断传 `--no-strict-deep-links`）、`run_portable_ci.py`，以及独立执行 **`omni_lab.py workshop smoke`**（`run_portable_ci.py` 未自动运行 `workshops/`）。
