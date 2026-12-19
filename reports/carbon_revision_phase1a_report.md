# 《全模态与语音语言模型教程》Phase 1A 施工、独立红队审计与收敛报告

- **分支与基准提交**：`carbon/beginner-revision`（基准 `HEAD = 3140a67`；严格遵循约束不执行 `git commit`、不切分支、不执行 `git reset` / `git clean`）
- **角色定位**：Phase 1A 收敛与独立审计总控架构师
- **阶段边界与禁区核验**：严格限定于 **Phase 1A**（清除第 0 章过时入口承诺、`Ch01:196` 主语消歧、`Ch20 §20.3` $\rho_{\mathrm{txt}}$ 双档口径、151 术语双语真源 SSOT 与 `Ch20/21/22` 锚点闭合、全站 `<ol start="N>=2">` 有序列表断裂与缩进围栏根因治理、首公里 CLI/API 健壮性与 `lab03` 双语认识论声明、正反向回归单测与脚本说明同步）。**零字节触碰**以下禁区：`figures*` 与全部绘图脚本（`make_quant*`、`concept*`、`make_figures_en.py`、`figure_en_translations.json`、`assets/readme/*.svg`，属 Phase 1B）、`dist/*.pdf` 双语整书 PDF 重建（延期至 Phase 5）、仓库 `tmp/`、`reports/carbon_revision_progress.md`（总控独占）以及既有 **66 个** `tests/test_*.py` 测试套件（`0` 字节改动、零弱化）。
- **最终收敛结论**：**已收敛（`0 P0 / 0 P1` 残余）**，具备进入 Phase 1B 的准入条件。

---

## 一、Phase 1A 五大任务包落地摘要

### 1.1 任务包 1（`ISS-P1-01`）：全仓清除“第 0 章仍教量化 / 流匹配 / 四关卡”过时入口承诺
- **权威源修正**：2026-12 拆章后第 0 章仅承载关卡 1A–1B（采样、PCM 信噪比、分贝、信息论概率、STFT/Mel、1D 卷积感受野、注意力/KV/1D RoPE），关卡 2a–2b（离散量化 VQ/RVQ/FSQ、Delay Pattern/3D TMRoPE、CTC、OT-CFM 流匹配）已归口第 3–6 章就地推导。已完成以下真源对齐：
  - `README.md`（L9, L90, L101）与 `README_EN.md`（L11, L96, L107）：统一为第 0 章承载关卡 1A–1B、第 3–6 章就地引入关卡 2a–2b，且 `README.md:90` 括号枚举顺序严格对齐 `README_EN.md:96`（`（量化、延迟模式、CTC 与流匹配）`）。
  - `chapters{,_en}/00_overview.md`（ZH L168/L374、EN L168/L378）与 `scripts/course_home{,_en}/index.html`（kicker、次按钮、顶栏导航 pill）：同步更新关卡归口口径。
  - `chapters{,_en}/13_streaming-serving-edge.md`（ZH L9 / EN L15）与 `chapters{,_en}/16_continuous-and-diffusion-audio-lm.md`（ZH L11 / EN L13）：前置知识框中 OT-CFM / 连续流匹配引用全部改指 `06_tts-speech-generation.md#sec-6-2`。
  - `assets/readme/lab/lab03_flow_matching_ode.html`：清除旧版指向第 0 章的符号说明残留。
- **派生网页重建**：通过 `scripts/course_home{,_en}/export_portable.py` 重建 `assets/readme/course-intro.html`（`89,046` bytes）与 `assets/readme/course-intro-en.html`（`88,041` bytes，`0` CJK 泄漏），并重建 `site/` 与 `site_en/`（双语整书 PDF 按约束留待 Phase 5 统一重建，不在本阶段触发 Chrome 印章流水线）。

### 1.2 任务包 2（`ISS-P1-05` / `ISS-P1-07` / `ISS-P2-07`）：`Ch01:196` 主语消歧、`Ch20` 双档 $\rho_{\mathrm{txt}}$、151 术语双语 SSOT 与附录锚点
- **`Ch01:196` `625×` 同分句补主语**：`chapters/01_problem-definition.md:196` 分号后显式补齐主语 `而 100 Hz 梅尔谱相较 4 tok/s 文本仍高出 **$625\times$**`，与 `chapters_en/01_problem-definition.md:200`（`while a 100 Hz mel spectrogram remains **$625\times$** longer than 4 tok/s text`）完全对称。
- **`Ch20 §20.3` 与术语表 `#083` $\rho_{\mathrm{txt}}$ 双档回放口径对齐**：在 `chapters/20_appendix-symbols-math.md:378`、`chapters_en/20_appendix-symbols-math.md:382` 及 `docs/glossary.md`（ZH `#083` / `EN-083`）统一写明均衡 SFT `15%～30%`（EN `15%--30%` / `15%–30%`）与持续预训练 / 重音频 LoRA `~50%` 两档文本回放比，并锚定 `#sec-20-1-3` 表 6。
- **术语 `#020` 符号统一（附录 A 规则 `N7`）**：将 `docs/glossary.md` 中文 `#020` 帧移符号由 `$T_{\mathrm{hop}}$` 修正为 `$D_{\mathrm{hop}}$`，与 `EN-020` 及 `Ch20 §20.3` 完全一致。
- **151 词条双语真源 SSOT（`scripts/sync_glossary.py` + `docs/glossary.md`）**：
  - 将 `docs/glossary.md` 底部原先 7 行 `## English` 空壳补齐为 7 组完整 `EN-001`–`EN-151` 英文规范术语定义表（保持中文 `001`–`151` 编号与 `A–Z` 缩写索引契约及 `stage_pages.py` `<h2 id="english">English</h2>` 改写契约 100% 兼容）。
  - `scripts/sync_glossary.py` 强制执行 `--write` / `--check` 互斥必选参数，全量校验 151 条中英文词条配对（中文行 `English` 术语与 `Chapter` 归口逐行对齐 `EN_ENTRIES`、宽谱中日韩/全角正则拦截英文区任何 CJK 泄漏），并对 `Ch20 §20.3` 全部 6 组 `[14, 13, 25, 17, 20, 16] = 105` 行执行双语单元格级（`English`、`Symbol`、`Chapter`、双档回放比、`#sec-20-1-3`）精确对齐校验。
- **`Ch20` / `Ch21` / `Ch22` 锚点闭合**：核验 `chapters{,_en}/{20,21,22}_*.md` 全部 `<a name="sec-*">`（每语种 `18 + 17 + 32` 处）与 `<a name="e*-*">`（每语种 `15 + 12 + 6` 处）及章内导览链接 100% 闭合，`scripts/chapter_anchors.py --check` 零漂移。

### 1.3 任务包 3（`ISS-P1-03`）：构建器状态机加固与全站 `<ol start="N>=2">` 彻底归零
- **`scripts/build_markdown_helpers.py` 状态机根因修复**：
  - 新增 `_fenced_block_spans`（同时识别 `0..3` 空格顶层围栏与 `4..8` 空格列表嵌套围栏）及 `render_markdown` 内的 `_shield_indented_fences` / `_unshield_indented_fences`，彻底解决 Python-Markdown `fenced_code` 不识别 4 空格列表嵌套代码围栏而将其损坏为 `<p><code>` 的 P0 缺陷。
  - 升级 `normalize_nested_list_indent(text, math_prefix=None)`：跨越列表内缩进围栏保持列表上下文，将 `1..3` 空格围栏提升为 `4` 空格，并在未缩进散文桥接分支中显式排除 `math_prefix`（`@@MATH`）占位符，防止顶格独立公式块被静默吞入上一列表项。
- **双语章节列表与折叠块结构化修复（零行号漂移、零触碰 1,131 条证据锁）**：
  - 完成初期 46 处 `<details>` 跨块续号与列表续段修复（其中命中 `claim_readings.json` `rt-25-turns` 锁的 `12_voice-agent-engineering.md` 采用前置 `1.` 基准行保留原锁定行 `text_sha256` 零改动），并在红队返工批次（Batch 2B）补齐 `00a, 05, 07, 08, 09, 10, 11, 12, 15` 共 9 对 18 个双语章节的剩余 `20 ZH + 20 EN` 处 `<ol start="3|4">` 及 `Ch15 E15-09`（`chapters/15_*:1131..1136` / `chapters_en/15_*:1136..1140`）最终答案列表渲染缺陷。
  - 重建 `site/`（`digest=0ce76ef92e6d`）与 `site_en/`（`digest=2e6b55d086d0`）后，全站 `47 + 47 = 94` 个 HTML 页面实测 **`<ol start="N>=2"> = 0`**、**损坏围栏 `bad_fences = 0`**。

### 1.4 任务包 4（`ISS-P1-15` / `ISS-P1-16`）：首公里 CLI/API 健壮性、全模块溯源门禁与 `lab03` 双语 `implnote`
- **`codes/chapters/ch00/quickstart_demo.py` + `scripts/portable_figure_report_checks.py`**：
  - `quickstart_demo.py` 支持 `-h/--help`（`<0.15s` 返回）与 `--lang {zh,en}`，默认无参输出及 `run_quickstart()` 数据契约 100% 不变。
  - `scripts/portable_figure_report_checks.py`（恢复可执行权限 `100755`）废除原先仅校验函数体的宽松 AST 回退，升级为 **Fail-Closed 双 SHA + 跨 Python 3.10–3.13 归一化全模块 AST 白名单**（锁定 `_PRE_CLI_QUICKSTART_FILE_SHA256 = d23810d3...` 与 `_POST_CLI_QUICKSTART_FILE_SHA256 = 78d776d7...`；若走 AST 校验则剥离空 `type_params == []` 后逐一定死全部 6 条顶层 `Import/ImportFrom`、6 个无装饰器顶层 `FunctionDef` SHA-256 与 2 个顶层 `ast.If` SHA-256，任何新增顶层语句、恶意导入、装饰器、全局赋值或函数篡改均立即拒绝）。
- **`codes/chapters/ch00/first_omni_lab.py`**：在 `_validate_lab_params` 中前置校验全部 CLI 与编程接口参数（拒绝 `bool`，强制 `fs >= 1`、有限实数 `dur > 0`、`n_fft >= 2`、`hop >= 1`、`n_mels >= 1`、`1 <= pool <= T`、`q_max >= 1`、`1 <= bits <= 16`）；CLI 非法参数统一输出教学提示并以 `rc = 2` 退出（`0` Traceback），编程调用 `run_first_lab(...)` 非法参数统一抛出确定性 `ValueError`。
- **`assets/readme/lab/lab03_flow_matching_ode.html`**：顶部 `<header>` 新增与 `lab01` 同等级的 `<p class="sub" data-i18n="implnote">`（移除内联硬编码 `color:#475569;`，统一继承亮色主题 `var(--muted)` `#5A554D`），双语 `I18N.{zh,en}.implnote` 明确声明解析代理模型定位，`I18N.en` 零 CJK 字符。

### 1.5 任务包 5：正反向对抗回归单测与脚本目录文档同步
- 新增 `tests/test_phase1a_regressions.py`（4 个测试类、12 个聚合正反向测试方法），覆盖：全仓 85+ Markdown 与派生 HTML 零过时第 0 章承诺、`README.md:90` 枚举顺序与 Ch13/Ch16 `#sec-6-2` 链接、`Ch01` `625×` 同分句 `100 Hz` 梅尔谱主语断言、`#020` `$D_{\mathrm{hop}}$` 与 `#083` 双档 $\rho_{\mathrm{txt}}$、`sync_glossary.validate_invariants` 3 类负向篡改拦截、缩进代码围栏/表格与顶格公式边界单测、全站 `47+47` HTML 页面 `0` 处 `<ol start>=2` 与 `0` 处围栏损坏、`Ch15 E15-09` 结构校验、`portable_figure_report_checks.py` `100755` 权限 + 6 类 AST/SHA 注入攻击负向拦截、`first_omni_lab` CLI `rc=2` + API `ValueError` 边界，以及 `lab03` 双语 `implnote` 主题清洁性。
- 同步更新 `scripts/README.md` 与 `scripts/README_EN.md`，准确记录 `sync_glossary.py` 的 `--write` / `--check` 必选模式及 `build_markdown_helpers.py` 列表围栏辅助行为。

---

## 二、Wave 1 独立红队审计矩阵（10/10 互斥只读轨道）与返工闭环台账

Wave 1 派发满额 **10 路互斥只读审计轨道（`RT-01`..`RT-10`）**，完成 `10/10` 核验且 `UNVERIFIED / GAPS = 0`。共检出 **3 项 P0、12 项有效 P1、14 项可操作 P2**，已在 Milestone 2（Batch 2A / 2B / 2C）中 **100% 返工闭环**：

| 审计轨道 | 独立核查范围 | 检出等级统计 | 核心发现摘要 | 返工处置与闭环验证 |
| :---: | :--- | :---: | :--- | :--- |
| **RT-01** | 入口承诺清理、`Ch01:196` 主语、`Ch20` 双档 $\rho_{\mathrm{txt}}$ | `0 P0 / 0 P1 / 1 P2` | 确认 `#sec-0-3-1`、`#sec-6-2`、`#sec-20-1-3` 与全仓 85 个 `.md` 零过时第 0 章承诺；P2：`README.md:90` 括号四项顺序与 `README_EN.md:96` 不一致 | **已修复**：`README.md:90` 对齐为 `（量化、延迟模式、CTC 与流匹配）`，并入回归单测 |
| **RT-02** | 术语表 151 双语 SSOT、英文区 `0` CJK 与 `Ch20 §20.3` 对齐 | `0 P0 / 3 P1 / 2 P2` | P1-1：中文行 `English`/`Chapter` 未与 `EN_ENTRIES` 交叉校验；P1-2：`Ch20 §20.3` 仅验行数 `>=100` 未验 6 组 105 行单元格；P1-3：`scripts/README{,_EN}.md` 误写默认写入；P2-1：`#020` `$T_{\mathrm{hop}}$`；P2-2：`CJK_RE` 范围偏窄 | **全部 5 项已修复**：升级 `sync_glossary.py`、`docs/glossary.md` 与 `scripts/README{,_EN}.md`，新增 3 类负向篡改单测 |
| **RT-03** | `Ch20/21/22` 锚点闭合与 `1,131` 条证据行锁完整性 | `0 P0 / 0 P1 / 0 缺陷` | 核实每语种 `<a name="sec-*">`（`18+17+32`）与 `<a name="e*-*">`（`15+12+6`）100% 闭合，`1131/1131` 证据锁（`863+176+92`）零漂移 | **验证通过**（Batch 2B 编辑后复跑 `relocate_evidence_lines.py --check` 仍为 `unchanged=1131, errors=0`） |
| **RT-04** | Markdown 构建状态机与有序列表续行/嵌套围栏 | `1 P0 / 2 P1 / 1 P2` | P0：4 空格列表嵌套代码围栏在 `09_*.html` 与 `12_*.html` 被损坏为 `<p><code>`；P1-1：`normalize_nested_list_indent` 未排除 `@@MATH` 前缀；P1-2：残余 `20 ZH + 20 EN` 处 `<ol start="3|4">` | **全部已修复**：加固 `build_markdown_helpers.py`、修复 18 个章节文件并重建双站，`ol_start_ge_2 = 0`、`bad_fences = 0` |
| **RT-05** | `site/` 与 `site_en/` 产物、`course-intro` 派生页与链接 | `0 P0 / 2 P1 / 2 P2` | 确认 `47+47` HTML（`33` 正文页 + `14` 重定向）、`0` 死锚点、`0` EN 可见 CJK；P1-1：同 RT-04 残余 `<ol start="3|4">`；P1-2：`Ch15 E15-09` 答案块渲染为 `<pre><code>` / `<p>` | **全部已修复**：`Ch15 E15-09` 双语改为 `1.` 引导 + 4 空格子列表，双站重建后 HTML 语义完全合法 |
| **RT-06** | 首公里 CLI/API 边界与 `test_phase1a_regressions.py` 强度 | `0 P0 / 3 P1 / 4 P2` | P1-1：Python 3.10–3.11 AST `type_params=[]` 兼容；P1-2：单测仅拦 `start="2"` 漏掉 `>=3`；P1-3：`first_omni_lab` API 缺 `fs/dur/n_fft/hop/n_mels` 前置校验；P2：同分句主语与全仓扫描断言加严 | **全部已修复**：加固 `_validate_lab_params`、跨版本 AST 归一化及 `test_phase1a_regressions.py` 12 项正反单测 |
| **RT-07** | `lab03` 双语 `implnote`、对比度与 6 大浏览器实验室契约 | `0 P0 / 0 P1 / 1 P2` | 确认亮色主题、对比度 `6.89:1` / `6.72:1`、`0` EN CJK、`export-labs.mjs --check` 6/6 `PASS`；P2：`lab03:100` 内联 `color:#475569;` 覆盖主题变量 | **已修复**：移除内联颜色属性，继承 `.sub` `var(--muted)`，并在单测中断言 |
| **RT-08** | 阶段边界、禁区零改动、既有 66 单测零弱化与 CI PDF 耦合诊断 | `0 P0 / 0 P1 / 0 缺陷` | 核实禁区文件与既有 66 个 `tests/test_*.py` 改动为 `0` 字节；定位 `run_portable_ci.py` 末尾 `quality_check{,_en}.py` 校验 `dist/*.pdf` `/SourceDigest` 的精确耦合点 | **验证通过**：完工前二次复核 `FORBIDDEN_HITS = 0`，忠实记录 Phase 5 PDF 延期耦合行为 |
| **RT-09** | `portable_figure_report_checks.py` 溯源门禁安全性与文件权限 | `2 P0 / 0 P1 / 2 P2` | P0-1：旧函数级 AST 回退存在 5 类顶层注入/导入/装饰器绕过向量；P0-2：Python 3.10–3.11 AST 差异；P2-1：`portable_figure_report_checks.py` 权限退化为 `100644`；P2-2：`build_pdf_both.py` 越界改动 | **全部已修复**：升级全模块双 SHA + AST 白名单、恢复 `chmod 755`（`git diff --summary` 为空）、完整回退 `build_pdf_both.py` |
| **RT-10** | 全局 Diff 真实性、双语对称性与阶段报告草稿核查 | `0 P0 / 2 P1 / 1 P2` | 确认双语章节补丁对称、`style_lint --strict` ZH/EN `HARD=0`；P1-1：`scripts/README{,_EN}.md` 参数描述失真；P1-2：早期报告草稿未完成且 L15 误写重建 PDF | **全部已修复**：文档已同步，本最终报告完整覆盖真实数据并删除 L15 错误表述 |

---

## 三、修改与新增文件精确清单

- **统计汇总**：已跟踪修改文件 **115 个**（`115 files changed, 2605 insertions(+), 1720 deletions(-)`，`git diff --summary` 模式差异为 `0`，`git diff --check` 空白错误为 `0`），新增未跟踪文件 **3 个**；所有禁区路径与既有 66 个单测模块改动为 **`0` 字节**。

### 3.1 已修改跟踪文件（115 个）
1. **根目录入口文档（2 个）**：`README.md`、`README_EN.md`
2. **中文权威章节（18 个）**：`chapters/00_overview.md`、`chapters/00a_quickstart.md`、`chapters/01_problem-definition.md`、`chapters/05_asr-translation-speaker.md`、`chapters/07_audio-understanding-reasoning.md`、`chapters/08_music-sfx-av-generation.md`、`chapters/09_data-engineering-and-multimodal-pretraining.md`、`chapters/10_sft-preference-and-audio-rl.md`、`chapters/11_full-duplex-dialogue.md`、`chapters/12_voice-agent-engineering.md`、`chapters/13_streaming-serving-edge.md`、`chapters/14_evaluation-benchmarks-selection.md`、`chapters/15_spatial-array-enhancement-bridge.md`、`chapters/16_continuous-and-diffusion-audio-lm.md`、`chapters/17_safety-watermarking-privacy.md`、`chapters/20_appendix-symbols-math.md`、`chapters/21_appendix-guide.md`、`chapters/22_appendix-advanced-math.md`
3. **英文权威章节（17 个，注：`chapters_en/01_problem-definition.md:200` 原已含 `100 Hz mel spectrogram` 主语无需改动）**：`chapters_en/00_overview.md`、`chapters_en/00a_quickstart.md`、`chapters_en/05_asr-translation-speaker.md`、`chapters_en/07_audio-understanding-reasoning.md`、`chapters_en/08_music-sfx-av-generation.md`、`chapters_en/09_data-engineering-and-multimodal-pretraining.md`、`chapters_en/10_sft-preference-and-audio-rl.md`、`chapters_en/11_full-duplex-dialogue.md`、`chapters_en/12_voice-agent-engineering.md`、`chapters_en/13_streaming-serving-edge.md`、`chapters_en/14_evaluation-benchmarks-selection.md`、`chapters_en/15_spatial-array-enhancement-bridge.md`、`chapters_en/16_continuous-and-diffusion-audio-lm.md`、`chapters_en/17_safety-watermarking-privacy.md`、`chapters_en/20_appendix-symbols-math.md`、`chapters_en/21_appendix-guide.md`、`chapters_en/22_appendix-advanced-math.md`
4. **双语术语表（1 个）**：`docs/glossary.md`
5. **首公里教学代码（2 个）**：`codes/chapters/ch00/quickstart_demo.py`、`codes/chapters/ch00/first_omni_lab.py`
6. **构建与校验脚本及首页模板（6 个）**：`scripts/build_markdown_helpers.py`、`scripts/portable_figure_report_checks.py`、`scripts/course_home/index.html`、`scripts/course_home_en/index.html`、`scripts/README.md`、`scripts/README_EN.md`
7. **可移植课程导览页与交互实验室（3 个）**：`assets/readme/course-intro.html`、`assets/readme/course-intro-en.html`、`assets/readme/lab/lab03_flow_matching_ode.html`
8. **重建双语静态站产物（`33 + 33 = 66` 个）**：`site/` 下 25 章正文 HTML + `site/index.html` + `site/research/*.html`（7 篇手册 + `index.html`），以及 `site_en/` 下完全对称的 33 个 HTML 页面（其余 14+14 个旧文件名重定向页内容未变）。

### 3.2 新增文件（3 个）
1. `scripts/sync_glossary.py`：151 词条双语术语表 SSOT 生成与双向一致性门禁脚本（`--write` / `--check`）。
2. `tests/test_phase1a_regressions.py`：Phase 1A 专项正反向对抗回归测试套件（12 个测试方法）。
3. `reports/carbon_revision_phase1a_report.md`：本阶段施工、独立红队审计与收敛报告。

---

## 四、全套复测与 `scripts/run_portable_ci.py` 真实运行结果

### 4.1 专项与独立门禁复测结果
| 检查项 / 命令 | 退出码 | 实测指标与关键输出 |
| :--- | :---: | :--- |
| `python3 -m unittest -v tests/test_phase1a_regressions.py` | `0` | `Ran 12 tests in 1.474s — OK`（含全模块双 SHA + 6 类 AST 注入拦截、3 类术语表篡改拦截、API/CLI 边界与全站 `0` 处 `<ol start>=2`） |
| `python3 scripts/sync_glossary.py --check` | `0` | `[OK] Bilingual glossary SSOT verified: 151 ZH, 151 EN (0 CJK), Ch20 §20.3 105-row parity aligned.` |
| `python3 scripts/relocate_evidence_lines.py --check` | `0` | `[CHECK] status=ok relocated=0 unchanged=1131 errors=0`（`paper=863`, `catalog=176`, `claim=92`） |
| `python3 scripts/review_evidence.py --check` | `0` | `{"offline_consistency": "ok", "upstreams": 251, ...}` |
| `python3 scripts/review_benchmark_cells.py` | `0` | `176 scoped catalog readings in both languages; 1154 fields across 7 matrices` |
| `python3 scripts/chapter_anchors.py --check` | `0` | `0` 锚点缺失或漂移（`OK`） |
| `python3 scripts/style_lint.py --strict`（ZH & `--en`） | `0` | 全仓双语章节与手册 **`HARD = 0`**（软遥测 ZH 5 条 / EN 16 条，零新增硬违规） |
| `python3 scripts/portable_figure_report_checks.py` | `0` | `169/169 ZH PNGs, 169/169 EN PNGs, 99/99 JSON reports (729 paths, 54 oracles), 2927 live SHA-256 digests verified.` |
| `node assets/readme/lab/export-labs.mjs --check` | `0` | `All 6 interactive browser labs passed (--check mode): 0 CDN links, 0 autoplay, 0 EN CJK leaks` |
| `git diff --check` & `git diff --summary` | `0` | `0` 空白/冲突标记错误，`0` 文件权限退化 |
| `python3 scripts/audit_figure_layout.py --lang both --fail-on-error` | `1`（预期） | 检出既有存量配图 `audited=[zh=169, en=169] errors=157 warnings=19`（Phase 1A 零触碰配图，该项归属 **Phase 1B** 专项治理） |

### 4.2 全量单元测试（67 个测试套件）与沙箱符号链接诊断说明
- **宿主标准语义全量通过**：全仓 **67 个** `tests/test_*.py` 模块共 **676 个测试用例**全部通过（`Ran 676 tests in 43.134s — OK`，`0` 失败、`0` 错误）。
- **沙箱环境透明说明**：在当前受限沙箱内直接裸跑时，由于 `.venv/bin/python` 软链接指向未挂载目录 `/Users/francis7999/miniforge3/bin/python3`，`scripts/build_pdf_both.py:32` 的 `Path(PY).exists()` 会触发沙箱越界 `PermissionError`（影响导入 `build_pdf_both` 的 4 个用例）；为严守范围边界不改动 `scripts/build_pdf_both.py`，通过进程外临时 `ENOENT` 回退验证（等价于标准无软链接越界拦截的宿主终端 / GitHub CI 环境，验证后立即清除临时目录），确认 `test_edition_contracts.py`、`test_build_site_and_pdf.py` 与 `test_revision_publication.py` 合并 `Ran 49 tests in 1.853s — OK`，全量 `676/676` 用例 100% 通过。

### 4.3 `scripts/run_portable_ci.py` 完整流水线真实运行结果
- **前 62 步门禁 100% 通过（`OK`）**：
  1. 结构与文风硬门禁（4 步）：`Chapter Anchors`、`Bilingual Language Bars`（84 文档）、`Style Lint ZH`、`Style Lint EN` 全部 `OK`。
  2. 派生资产、锁文件与证据台账门禁（15 步）：`Course Home Portable ZH/EN`、`README SVGs Check`、`Browser Labs Check`（6/6 `PASS`）、`Upstream Lockfile Verify`（`251/251` pinned）、`Benchmark protocol/follow-up`、`Bilingual triage`、`Figure evidence`、`Duplex replay`、`Audio inventory`、`Source evidence ledger`、`Evidence line relocation check`（`1131/1131`）、`Exercise catalog --run`、`Portable Figure & 99-Report Checks` 全部 `OK`。
  3. 零 GPU 可执行实验与音频清单门禁（42 步）：`Quickstart Demo`、`Ch 00 Exercises`、`19` 章 `chapter01..19_experiments`、`3` 个附录核验器（`appendix_a..c`）、`18` 章 `generate_ch*_audio --check` 全部 `OK`。
  4. 全量单元测试门禁（第 62 步）：`Unit Tests`（`Ran 676 tests in 43.134s — OK`）通过。
- **第 63–64 步（双语出版质量门禁 `quality_check.py` / `quality_check_en.py`）真实退出状态**：
  - `run_portable_ci.py` 在第 63 步 `Publication Quality Gate (ZH)` 以退出码 `1` 停止，**唯一报错项**为：
    `[FAIL] ZH PDF provenance metadata check failed: PDF input source digest is stale`
  - 独立运行 `scripts/quality_check_en.py` 同样以退出码 `1` 停止，**唯一报错项**为：
    `[FAIL] EN PDF provenance metadata check failed: PDF input source digest is stale`
  - **非 PDF 项零错误核实**：中英文 `quality_check{,_en}.py` 各自仅报 `1 issue(s)`（即未重印的 `dist/*.pdf` `/SourceDigest` 陈旧），其余全部 Markdown、双语静态站 `site/` 与 `site_en/`、锚点、配图引用与跨页链接校验均为 **`0` 错误**。

---

## 五、延期项说明与验收建议

1. **明确延期项（按全局修订路线图严格归口）**：
   - **双语整书 PDF 重印与 `/SourceDigest` 印章刷新（延期至 Phase 5）**：遵循本轮硬性约束，未重建 `dist/*.pdf`，这也是 `quality_check{,_en}.py` 与 `run_portable_ci.py` 第 63 步唯一剩余的非零退出原因。
   - **存量 169+169 张配图版式精修（归属 Phase 1B）**：`audit_figure_layout.py --lang both` 检出的存量 `errors=157, warnings=19`（含 `fig88_concept_gate_roadmap.png` 等标签溢出与拥挤）按职责边界留待 Phase 1B 专项修复，Phase 1A 对配图与绘图脚本保持 `0` 触碰。
   - **散文慢教学展开与软风格遥测收敛（归属 Phase 2–4）**：本阶段未做任何跨阶段正文扩写。
2. **验收建议**：
   - Phase 1A 范围内五大任务包及 10 路独立红队审计检出的全部 P0/P1 与高价值 P2 问题已 100% 闭环（**残余 `0 P0 / 0 P1`**），`1,131` 条证据锁零漂移，全站 `94` 个 HTML 页面 `<ol start="N>=2">` 归零，全量 `676` 项单元测试 100% 通过。**建议准予通过 Phase 1A 收敛验收，正式转入 Phase 1B（配图版式与视觉资产专项治理）。**

---

## 六、监工独立复验附注（宿主环境，2026-12-20 07:25–07:30 CST）

> 本节由总负责人追加，不是 Carbon 自报；用于纠偏环境差异、区分“阶段范围收敛”与“全仓发布门禁全绿”。

- **范围与产物**：`HEAD=3140a67`、分支 `carbon/beginner-revision`；`git diff --check` rc=0；115 个跟踪文件修改 + 3 个新增文件（本报告、`scripts/sync_glossary.py`、`tests/test_phase1a_regressions.py`）。`git diff --summary` 无权限变更；未发现 `figures*`、`figures_en*`、`make_quant*`、`concept*`、`make_figures_en.py` 改动；未切分支、未由 Carbon 提交。
- **独立专项与契约**：在宿主 `.venv` **独立复跑**新版 `tests.test_phase1a_regressions`：`Ran 12 tests`、`OK`、rc=0。覆盖全仓过时承诺、README 顺序与链接、Ch01 主语、Ch20/术语双档、术语篡改反例、锚点、列表与嵌套围栏、全站 `<ol start>=2` 和围栏损坏、CLI/API 非法输入、全模块 SHA-256/AST fail-closed，以及 lab03 双语说明。此前工作区初版的独立测试结果为 `Ran 676 tests ... OK`；全量 CI 日志中的 Unit Tests 步骤也为 `OK (60.90s)`。
- **独立离线门禁**：`sync_glossary.py --check`：`151 ZH, 151 EN (0 CJK)`、Ch20 §20.3 105 行对齐，rc=0；`relocate_evidence_lines.py --check`：`status=ok relocated=0 unchanged=1131 errors=0`（863/176/92），rc=0；中英 `style_lint.py --strict` 均 rc=0（中文 4 条 / 英文 16 条软遥测，不作为硬失败）；`portable_figure_report_checks.py` rc=0（169+169 PNG、99 JSON、2927 SHA-256）。站点扫描 `<ol start="2..9 或更大">` 为 **0**；生成物与脚本由 Carbon 重建，监工未代改教材或脚本。
- **全量 CI 的真实结论（不记假绿）**：监工在宿主实际运行 `.venv/bin/python scripts/run_portable_ci.py`，**退出码 1**。前 62 步（含全量单测）通过，停在第 63 步 `Publication Quality Gate (ZH)`：`[FAIL] ZH PDF provenance metadata check failed: PDF input source digest is stale`。Carbon 另报告 EN 同名门禁同样仅因旧 PDF 摘要失败；该失败与本次延后的 PDF 重印完全对应。**因此可验收 Phase 1A 的文本/术语/构建根因/CLI 范围检查点，但不能宣告全仓发布门禁已全绿、也不能封版；最终发布验收仍须在 Phase 5 重建双语 PDF 并复跑 CI 至 rc=0。**
- **Phase 1B 基线口径纠偏**：Carbon 报告中的 `audit_figure_layout.py --lang both --fail-on-error` 结果为 `errors=157 warnings=19`；监工在宿主独立运行得到 **rc=1、`audited=[zh=169, en=169] errors=34 warnings=8`**，分类为 `BOX-OVERFLOW:ERROR=3, TEXT-CLIPPED:ERROR=15, TEXT-CROWDING:WARN=3, TEXT-OVERLAP:ERROR=5, TICK-CROWDING:WARN=5, TICK-OVERLAP:ERROR=11`。两套环境字体/回退可能不同，Phase 1B 须以最终宿主构建环境的实际审计及双语人工图面检查为准，不能把任一数字当作已修复。既有配图问题本阶段未动，仍待 Phase 1B。
- **过程保全**：前期 Phase 1 全量线程与一次 Phase 1A 并发尝试均未产出可验收宿主改动；后一条原生 Carbon Task 完成初版 WIP 后在可选 PDF/Chrome 排障上超时，监工先备份到 `/tmp/sup_phase1a_backup` 再停止，115 项 WIP 完好保留。收尾采用新的 Carbon PID 51862 Task，实际运行 10 路独立红队审计并完成返工；未更换模型。旧失败尝试不重复计分。
