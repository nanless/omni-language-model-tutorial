# Scripts：插图生成、课程站点与合订本 PDF 构建工具链

🌐 **简体中文** ｜ [English](README_EN.md)

**[← 返回项目主页](../README.md)** · **[全书导读目录](../chapters/00_overview.md)** · **[教学代码与音频索引](../codes/chapters/README.md)** · **[中文合订本 PDF](../dist/omni-lm-tutorial.pdf)**

本目录集中存放全书 **70 个顶层工具链 Python 脚本**（不含 `__init__.py`），并配 **`course_home/`、`course_home_en/`、`site_assets/`、`svg_kit/` 4 个辅助子目录**（另含 `vendor/`），涵盖 **2 × 169 张编号插图绘图流水线**（7 个中文制图脚本、[`quant_style.py`](quant_style.py) 与英文重绘器 [`make_figures_en.py`](make_figures_en.py)）、**92 对双语 SVG（45 对教学示意图 + 47 对原生双语架构图 `svg_arch_*.svg`）与 6 张主页架构 SVG 工具**（[`svg_kit/`](svg_kit/)、[`make_svgs_en.py`](make_svgs_en.py)、[`generate_readme_svgs.py`](generate_readme_svgs.py)）、**中英文离线静态课程站点构建与预览器**（[`build_site.py`](build_site.py)、[`build_site_en.py`](build_site_en.py)、[`serve_site.py`](serve_site.py)）以及**中英文标签化 A4 出版 PDF 构建器**（[`build_pdf.py`](build_pdf.py)、[`build_pdf_en.py`](build_pdf_en.py)、[`build_pdf_both.py`](build_pdf_both.py)）。同时，全仓单源清单、8 子命令语义 CLI 路由、Audio Pack v2 构建与审计、独立习题册抽取、英文散文可读性检查与自动化质量门禁也统一维护在本目录。

算法与工程教学内核位于 [`codes/chapters/`](../codes/chapters/README.md)（36 个纯 NumPy 逻辑核 / 58 个 `core/*.py` 模块、23 套统一 `cli_runner.py` 入口、338 道零 GPU CLI 练习〔另配 12 道独立 `CAP-XX` 系统设计大题，分开计数〕、18 套共 112 段确定性音频与 99 份分图数值报告），配套 [`codes/toys/`](../codes/toys/README.md)（14 套 `<120` 行微玩具 `toy01..14`）与 [`workshops/`](../workshops/README.md)（4 营 20 项冒烟测试：`6+3+5+6`）。核心学习运行时在 [`pyproject.toml`](../pyproject.toml) 中仅依赖 `numpy>=1.26`（Python `>=3.10`）；运行本目录完整绘图、站点与 PDF 出版脚本时，须从**仓库根目录**安装并启用 `.[publish]`（5 个出版依赖，兼容 [`requirements.txt`](../requirements.txt) 锁定基线）。

<a id="course-entrypoints"></a>

## 课程入口、单文件简介与自动化发布

读者可在线访问 [GitHub Pages 中文课程站](https://nanless.github.io/omni-language-model-tutorial/site/) 或 [English Course Site](https://nanless.github.io/omni-language-model-tutorial/site_en/)，按基础、核心任务、实时工程与前沿专题阅读，并直接启动 17 枚免安装双语交互浏览器工具（6 Labs + 11 Sims，总索引见 [`assets/readme/lab/README.md`](../assets/readme/lab/README.md)）与四大离线工作台（`labs.html`、`architectures.html`、`ecosystem.html`、`glossary.html`）。

本地克隆仓库后，直接打开 [`site/index.html`](../site/index.html) 或 [`site_en/index.html`](../site_en/index.html) 即可完全离线阅读（每站含 **62 活页 + 28 重定向 = 90 HTML**）。公式使用本地 [MathJax](vendor/mathjax-3.2.2/README.md)。请在完整站点离线试听全仓 **162 段随仓 WAV**（18 段真实母源 + 9 段独立 LibriVox 切片 + 112 段章节对照 WAV + 23 段 Audio Pack v2 专有教学 WAV），每站离线静态站共渲染 **315 个 `<audio>` 播放器**（首页 12 + 正文与附录 269 + 手册 6 + 习题册 5 + 实验室大厅 23）。PDF 中的试听链接通往网络。

推送更新至 `main` 分支后，[CI 质量门禁工作流](../.github/workflows/ci.yml)会在 `ubuntu-latest`、`macos-15` 与 `windows-latest` 三平台运行 [`run_portable_ci.py`](run_portable_ci.py)；[GitHub Pages 工作流](../.github/workflows/pages.yml)复核双语发布门禁与便携首页后经 [`stage_pages.py`](stage_pages.py) 与 [`release_record.py`](release_record.py) 打包发布；[候选重印工作流](../.github/workflows/candidate.yml)支持按需在 `macos-15` 重编译双语 PDF。

中英文课程首页源文件位于 [`course_home/`](course_home/) 与 [`course_home_en/`](course_home_en/)，各含 `index.html`、`home.css`、`home.js` 与 `export_portable.py`。修改首页模板、样式、交互或 README 主图后，从仓库根目录运行：

```bash
.venv/bin/python scripts/generate_readme_svgs.py
.venv/bin/python scripts/generate_readme_svgs.py --check
.venv/bin/python scripts/course_home/export_portable.py
.venv/bin/python scripts/course_home/export_portable.py --check
.venv/bin/python scripts/course_home_en/export_portable.py
.venv/bin/python scripts/course_home_en/export_portable.py --check
.venv/bin/python scripts/build_site.py
.venv/bin/python scripts/build_site_en.py
```

`export_portable.py` 会将首页模板、样式与脚本内联导出为单文件 [`assets/readme/course-intro.html`](../assets/readme/course-intro.html) 与 [`assets/readme/course-intro-en.html`](../assets/readme/course-intro-en.html)，校验站内相对路径与零自动播放约束，英文版还会检查零残留 CJK 字符。只改 `course_home/` 样式或脚本不影响合订本 PDF。

## 工具链脚本分类清单

### 1. 单一事实清单（SSOT）与文档卫生

| 文件 | 职责与核心规则 | 常用参数 / 产出 |
|---|---|---|
| [`book_manifest.json`](book_manifest.json) | 全书唯一权威清单：登记 26 篇主文档、8 篇研究手册（含 `HB-07`）、17 枚交互浏览器工具（6 Labs + 11 Sims）、169 张图、21 个禁用 arXiv ID、6 个退役简称、250 KB 单章上限与 50 MiB PDF 上限 | 由构建器、文风器与门禁共同读取 |
| [`manifest_utils.py`](manifest_utils.py) | 共享严格 JSON 加载器，通过 `strict_json_loads` 拒绝重复键与非有限浮点，提供 `authored_*` 过滤函数 | 供脚本导入，无独立输出 |
| [`language_bars.py`](language_bars.py) | 同步全仓 **140 份双语配对文档**（70 对：12 对根/导航与资产文档 + 26 篇正文 + 8 篇研究手册 + 24 份习题册与索引）顶部 `🌐` 语言切换行 | 无参写回；`--check` 只读核验 |
| [`chapter_anchors.py`](chapter_anchors.py) | 在 `chapters/` 与 `chapters_en/` 编号标题前自动维护 GitHub 可见的 `<a name="sec-..."></a>` 显式锚点 | `--write` 同步；`--check` 只读核验 |
| [`style_lint.py`](style_lint.py) | 只读教学文风、反幻觉与防膨胀审计（硬阻断与软遥测解耦）：硬阻断 `>250 KB` 章节、TeX 中文标点、21 个禁用 arXiv ID、6 个退役简称、40 位 SHA、占位符、测试泄漏、附录 A `N1/N5/N6/N7/N8` 记号冲突及极端长段/堆砌墙（单段 `>1200` 中文字符/`>360` 英文词/`>=8` 个 arXiv ID）；软遥测在 `--strict` 下非阻断，提示偏长段（`>580` 中文字符/`>175` 英文词/`>110` 英文单句词）、长/嵌套括号（`>120` 字符）、跳跃/惊悚/口语词与中度综述墙 | `--strict`、`--en`、`--verbose`、`--fail-on-soft`、`--max-soft-warnings`、`--max-zh-chars`、`--max-en-words`、`--max-paren-chars`；可传入指定文件或目录 |
| [`prose_lint_en.py`](prose_lint_en.py) | 原生英文可读性与表达卫生检查器：校验英文章节与文档的句子节奏、机械翻译腔、独立 `Where ...` 残句（默认启用 `--strict-fragments`，`default=True`）与格式卫生 | `--strict`、`--no-strict-fragments`（降级诊断）、`--files <path...>` |
| [`sync_ssot_artifacts.py`](sync_ssot_artifacts.py) | 校验、渲染并导出 2.0 双语单一事实源（符号基准、术语表与 [`docs/beginner_qa.json`](../docs/beginner_qa.json) 96 问自然语言检索数据） | `--check`、`--render-symbols-md`、`--lang {zh,en}`、`--export-dir <dir>`、`--root <path>` |
| [`extract_exercises_v2.py`](extract_exercises_v2.py) | 中文习题册一次性抽取脚本（非幂等）：将未拆离章节中的习题抽取至 `exercises/`（共 23 册、332 分章题；另 6 题在附录 C，全书 338 题）；已完成习题拆离的仓库勿直接重跑，以免覆盖清单与 `exercises/README.md`；双语校验由 `check_exercise_catalog.py` 与 `quality_check{,_en}.py` 承担 | 无 CLI 参数（一次性迁移用，勿在已分离仓库重复执行） |
| [`build_markdown_helpers.py`](build_markdown_helpers.py) | 共享 Markdown 数学、代码块与有序列表缩进边界保护器、锚点清理及 TeX 中文标点检查，防止表格解析误切公式内竖线或 3 空格续行拆裂 `<ol start="2">` | 供构建器与文风器导入 |
| [`shared_content_render.py`](shared_content_render.py) | Web 与 PDF 共享的纯内容渲染原语（Markdown、折叠块、公式锚点与图号引用），与站点导航及样式解耦以防纯站内改动触发 PDF 摘要失效 | 供 `build_site.py` 与 `build_pdf.py` 导入 |
| [`omni_lab.py`](omni_lab.py) | 全书统一语义 CLI 路由，提供 **8 个子命令**（`list`、`labs`、`run`、`audio`、`doctor`、`toy`、`check`、`workshop`），按 `book_manifest.json` 的 `code_pkg` 路由全部 26 章练习、14 套微玩具（`toy01..14`）、4 营实战营与 17 枚交互工具 | `omni_lab.py list|labs|run|audio|doctor|toy|check|workshop` |
| [`sync_glossary.py`](sync_glossary.py) | 同步并只读校验 [`docs/glossary.md`](../docs/glossary.md) 中英文 151 条核心术语表、`## English` 双语分区与附录 A `§21.3` 对齐 | `--write` 同步；`--check` 只读核验 |

### 2. 编号插图、架构 SVG 与英文重绘流水线

全书 **169 张编号插图**由以下 7 个自包含制图脚本确定性生成。全部 7 个脚本共享统一六色学术色盘与固定随机种子，并向 PNG 内嵌 `SourceScript` 与 `SourceScriptDigest` 溯源块；前 2 个定量脚本（`make_quant_part1.py`、`make_quant_part2.py`）共享 [`quant_style.py`](quant_style.py) 排版助手并同步写出 99 份分图 JSON 核验报告与两份汇总数据文件（输出 160 DPI 不透明 RGB 或 256 色调色板 PNG），后 5 个概念脚本采用 256 色自适应调色板压缩：

| 脚本 | 负责图号（张数） | 对应章节范围 | 同步输出产物 |
|---|---|---|---|
| [`make_quant_part1.py`](make_quant_part1.py) | `fig00`～`fig44`（不含已退役 `fig05`，44 张定量图） | 导读、第 0～8 章 | `figures/fig00`～`fig44_*.png` + 44 份 `codes/chapters/ch00`～`ch08/reports/*.json` + [`reports/quant_part1_data.json`](../reports/quant_part1_data.json) |
| [`make_quant_part2.py`](make_quant_part2.py) | `fig45`～`fig87`（含 `fig80b`/`fig82b`，不含已退役 `fig57b`）与 `fig155`～`fig164`（55 张定量图） | 第 3/4/7/9～20 章、附录 A～C | `figures/fig45`～`fig87_*.png`、`fig155`～`fig164_*.png` + 55 份 `codes/chapters/ch{03,05,07,09..19,appendix_a..c}/reports/*.json` + [`reports/quant_part2_data.json`](../reports/quant_part2_data.json) |
| [`concept_part1.py`](concept_part1.py) | `fig88`～`fig103`（16 张概念/视觉证明图） | 第 0～3、5～6 章 | `figures/fig88`～`fig103_*.png`（256 色量化） |
| [`concept_part2.py`](concept_part2.py) | `fig104`～`fig115`（12 张概念/视觉证明图） | 第 4～5、7～8 章 | `figures/fig104`～`fig115_*.png`（256 色量化） |
| [`concept_part3.py`](concept_part3.py) | `fig116`～`fig129`（14 张概念/视觉证明图） | 第 9～16 章 | `figures/fig116`～`fig129_*.png`（256 色量化） |
| [`concept_part4.py`](concept_part4.py) | `fig130`～`fig142`（13 张概念/视觉证明图） | 第 17～20 章、附录 A～C | `figures/fig130`～`fig142_*.png`（256 色量化） |
| [`concept_part5.py`](concept_part5.py) | `fig143`～`fig154` 与 `fig165`～`fig167`（15 张入门概念引导图） | 导读、入门前哨与第 0～17 章重点直觉桥接 | `figures/fig143`～`fig154_*.png` 与 `fig165`～`fig167_*.png`（256 色量化） |

含上述两份定量汇总文件在内，[`reports/`](../reports/) 下共包含 21 份文件：其中 13 份核心发布证据与快照台账在 [`docs/README.md`](../docs/README.md) 统一索引，另含 8 份章节映射与结构守恒基线 JSON（供 `verify_phase2_conservation.py` 与便携 CI 守卫）。除上述 7 个中文制图脚本外，本类还包含 **11 项**配套模块、翻译词表与 SVG 渲染工具：

| 文件 | 作用 | 参数 / 产出 |
|---|---|---|
| [`quant_style.py`](quant_style.py) | 定量图共享排版与保存引擎：提供结论型总标题、双轴配色、`better_corner` 方向角标、最小字号自检与 160 DPI 不透明 RGB 或调色板写出 | 供 `make_quant_part1.py`、`make_quant_part2.py`、`make_figures_en.py`、`audit_figure_layout.py`、`figure_evidence.py`、`portable_figure_report_checks.py` 导入 |
| [`asr_plot_data.py`](asr_plot_data.py) | 供 `fig26` 与 `fig67` 复用的 Open ASR Table 3 六模型固定子集数据表 | 供 `make_quant_part1.py`、`make_quant_part2.py`、`portable_figure_report_checks.py` 导入 |
| [`figure_dependencies.py`](figure_dependencies.py) | 静态 AST 解析单图函数的本地 Python 源码依赖，无需导入执行 | 供 [`make_quant_part2.py`](make_quant_part2.py) 与 [`portable_figure_report_checks.py`](portable_figure_report_checks.py) 调用 |
| [`make_figures_en.py`](make_figures_en.py) | 无损英文插图流水线：在进程内运行全部 7 个绘图脚本并将输出重定向至 `figures_en/`，将报告隔离至临时目录，校验零残留中文/全角字符并执行版面溢出检测 | 可指定子脚本；支持 `--check-layout`、`--strict-layout`、`--extract-missing` |
| [`figure_en_translations.json`](figure_en_translations.json) | 全部 169 张英文图的图题、图例、轴标与注释词表，含 `3,820` 条 `exact` 词条与 `18` 条 `figure_overrides`（覆盖 3 张图）；其摘要作为 `TranslationTableDigest` 写入每张英文 PNG | 修改后须全量重跑 `make_figures_en.py` |
| [`audit_figure_layout.py`](audit_figure_layout.py) | 只读中英双语插图版面与排版审计器：在临时目录复跑 7 个制图脚本，核查 `FancyBboxPatch`/`Rectangle`/`Ellipse`/`Circle` 与居中柱标二维/弦宽溢出、同轴刻度重叠与拥挤（`--strict-crowding`）、坐标轴裁切字形、图例重叠、A4 有效打印字号下限及缺字告警 | `--lang both|zh|en`、`--only`、`--fail-on-error`、`--strict-crowding`、可选 `--strict-font-floor` |
| [`generate_readme_svgs.py`](generate_readme_svgs.py) | 确定性生成并校验 6 张主页架构 SVG（中英动静封面图 4 张 + 双工时序对比图 2 张），支持 `prefers-reduced-motion` | 无参重建；`--check` 只读逐字节比对 |
| [`svg_kit/`](svg_kit/)（14 个渲染脚本 + [`layouts.py`](svg_kit/layouts.py) + [`arch_primitives.py`](svg_kit/arch_primitives.py) + [`build_all.py`](svg_kit/build_all.py) + [`chrome_audit.py`](svg_kit/chrome_audit.py)） | 确定性生成全部 **92 对**双语 SVG（`figures/svg/` 与 `figures_en/svg/`）：6 个教学脚本产出 **45** 张中文教学 SVG（[`render_mvp_svgs.py`](svg_kit/render_mvp_svgs.py)〔8〕、[`render_pedagogy_svgs.py`](svg_kit/render_pedagogy_svgs.py)〔8〕、[`render_wave2_svgs.py`](svg_kit/render_wave2_svgs.py)〔8〕、[`render_wave3_svgs.py`](svg_kit/render_wave3_svgs.py)〔6〕、[`render_wave4_svgs.py`](svg_kit/render_wave4_svgs.py)〔9〕、[`render_wave5_svgs.py`](svg_kit/render_wave5_svgs.py)〔6〕），8 个架构图脚本 `render_arch_01..08_*.py` 原生双语产出 **47 对** `svg_arch_*.svg` | 运行 `scripts/svg_kit/build_all.py` 生成或 `--check` 校验 `figures/svg/*.svg` 与原生双语架构图；`chrome_audit.py` 做无头边界核查 |
| [`svg_kit/shape_overlap_audit.py`](svg_kit/shape_overlap_audit.py) | 无头 Chrome 只读审计：取每个非空 `<text>` 的渲染包围盒，与同一 SVG 内其他非容器 `<rect>/<circle>/<ellipse>` 求交；自动跳过整幅背景、完全包住文字的卡片/药丸与细线，超过 `--threshold`（默认 `0.10`）即报告，并标出压在文字上层的形状（`covers`）。补足 `chrome_audit.py` 只查文字对文字碰撞的缺口 | `.venv/bin/python scripts/svg_kit/shape_overlap_audit.py figures/svg`（英文用 `figures_en/svg`，可加 `--only`、`--threshold`）；只读，用于人工复核，不写文件 |
| [`make_svgs_en.py`](make_svgs_en.py) | 依据 [`svg_en_translations.json`](svg_en_translations.json) 将 **45 张**中文章节教学 SVG 确定性翻译并重排为 `figures_en/svg/`，并与 47 对原生双语 `svg_arch_*.svg` 一并校验 92 对 1:1 对齐、零残留中文与 XML 完整性 | 无参重建；`--check` 幂等比对；`--chrome-audit` 无头浏览器边界审计 |
| [`svg_en_translations.json`](svg_en_translations.json) | 章节教学 SVG 的英文翻译与重排词表（`1,994` 条 `exact` 词条、`7` 张 `svg_overrides`、`7` 张 `style_overrides`） | 修改后须重跑 `make_svgs_en.py` 并以 `--check` 校验 |

### 3. 课程首页、静态站点与标签化 PDF 构建器

| 文件 | 作用 | 输出产物 |
|---|---|---|
| [`course_home/export_portable.py`](course_home/export_portable.py)、[`course_home_en/export_portable.py`](course_home_en/export_portable.py) | 将 `course_home{,_en}/` 下的 `index.html`、`home.css`、`home.js` 导出为独立单文件简介并校验链接与零自动播放 | [`assets/readme/course-intro.html`](../assets/readme/course-intro.html)、[`assets/readme/course-intro-en.html`](../assets/readme/course-intro-en.html) |
| [`build_site.py`](build_site.py) | 构建中文离线静态课程站：26 篇主文档 + 8 篇研究手册 + 23 册习题册 + `index.html` / `labs.html` / `architectures.html` / `glossary.html` / `ecosystem.html`（共 **62 活页 + 28 份旧章号重定向 = 90 HTML**），内联课程首页、四大工作台（含 59 件展品 / 12 大赛道架构图鉴与 6-Tab 生态看板）、96 问检索、315 个 `<audio>` 播放器与本地 MathJax SVG 并写入源摘要 | [`site/`](../site/index.html)（62 活页 + 28 重定向） |
| [`build_site_en.py`](build_site_en.py) | 构建英文离线静态课程站：26 篇英文文档 + 8 篇英文研究手册 + 23 册英文习题册 + `index.html` / `labs.html` / `architectures.html` / `glossary.html` / `ecosystem.html`（共 **62 活页 + 28 份旧章号重定向 = 90 HTML**），引用 `../figures_en/`、315 个 `<audio>` 播放器与本地 MathJax SVG | [`site_en/`](../site_en/index.html)（62 活页 + 28 重定向） |
| [`site_shell.py`](site_shell.py) | 离线课程站共享前端壳层与资源打包器：复制 `site_assets/` 下的 `site.css`、`site.js`、`highlight.js`、`architectures_app.js` 等，渲染顶栏（左侧 5 项主导航 + 右侧 4 项控件）与页面工具条 | `site{,_en}/assets/` |
| [`site_data_bundle.py`](site_data_bundle.py) | 编译离线前端结构化数据包：汇总 151 条双语术语、268 仓锁表、88 个 D2 扩展模型（`extended_catalog`）、7 项全球音频 AI 法规（`regulations`）、28 条 API 生命周期通告、29 条许可陷阱、七组 SOTA 矩阵、6-Tab 生态看板、96 问检索数据、17 枚浏览器交互工具与 `schema/architectures_ssot.json`（59 件展品 / 12 大赛道），支持 `--check` 校验 | `site{,_en}/assets/{glossary,ecosystem,labs,architectures}_data.js` |
| [`legacy_redirects.py`](legacy_redirects.py) | 维护并校验 28 份旧章号 HTML 重定向页与跨文件片段跳转表（读取 `legacy_redirects.json`） | `site{,_en}/` 旧章号重定向 HTML |
| [`serve_site.py`](serve_site.py) | 零依赖本地 HTTP 静态预览服务器：支持 RFC 9110 `Range` `206 Partial Content` 音频拖动、路径白名单及 `403`/`416` 边界防护 | `serve_site.py --host 127.0.0.1 --port 8877` |
| [`build_audio_pack_v2.py`](build_audio_pack_v2.py)、[`audit_audio_v2.py`](audit_audio_v2.py) | 确定性构建并只读审计 Audio Pack v2（`assets/audio/v2/` 含 23 段专有教学 WAV，`MANIFEST_V2.json` 共索引 37 段含 14 复用真实母源；全仓随仓 WAV 达 162 段） | `assets/audio/v2/`、`MANIFEST_V2.json`；`build_audio_pack_v2.py --check` 与 `audit_audio_v2.py [--manifest <path>] [--json]` |
| [`build_audio_peaks.py`](build_audio_peaks.py)、[`apply_real_voice_fade.py`](apply_real_voice_fade.py) | 纯标准库提取全仓 WAV 的 160 点归一化波形包络供网页拖动渲染；为 `real_voice` 真实音频施加 15 ms 尾部余弦淡出并同步 `MANIFEST.json` | `assets/audio/audio_peaks.json`（`89.8 KiB` / 162 段）、`assets/audio/real_voice/MANIFEST.json` |
| [`site_search.py`](site_search.py) | 确定性离线全文检索索引构建与安全校验器：聚合 26 篇章节、8 篇研究手册、23 册习题册、151 条双语术语表、96 问自然语言问答、338 道 CLI 习题（+ 12 道独立 `CAP-XX` 系统设计大题）与 17 枚交互浏览器工具，按 `\u003c` 转义输出零外部依赖的 `search_index.js` 与纯 DOM `site_search.js`，并由 `quality_check{,_en}.py` 校验 `site_digest` | `site{,_en}/search_index.js`、`site{,_en}/site_search.js` |
| [`build_pdf.py`](build_pdf.py)、[`build_pdf_en.py`](build_pdf_en.py)、[`build_pdf_both.py`](build_pdf_both.py) | 构建中英标签化三卷 A4 出版 PDF：支持 `--volume vol1_core\|vol2_frontiers_handbooks\|vol3_workbook_reference\|all\|legacy` 及默认兼容主册（`dist/` 共入库 8 份 PDF）；本地正式构建用独立双进程并行，`build_pdf_both.py` 限无状态 CI | `dist/combined*.html`（Git 忽略）、`dist/omni-lm-tutorial-vol{1,2,3}.pdf`、`dist/omni-lm-tutorial-en-vol{1,2,3}.pdf`、[`dist/omni-lm-tutorial.pdf`](../dist/omni-lm-tutorial.pdf)、[`dist/omni-lm-tutorial-en.pdf`](../dist/omni-lm-tutorial-en.pdf) |
| [`verify_pdf_math_preflight.py`](verify_pdf_math_preflight.py) | 只读 TeX 语法与本地 MathJax 3.2.2 预检器：在无头 Chrome 打印前拦截双上下标、未登记中文公式标注及 `<merror>` 节点 | 只读预检报告（不写入 `dist/`） |
| [`pdf_input_identity.py`](pdf_input_identity.py)、[`publication_inputs.py`](publication_inputs.py) | 汇总网页与 PDF 共享输入依赖；在打印前后核对规范 HTML 与源摘要，写入 `/SourceDigest`、`/HTMLInputSHA256` 与 `/BuildDate` 防止源产物漂移 | 供站点、PDF 构建器与门禁导入 |
| [`pdf_optimize.py`](pdf_optimize.py) | 无损 PDF 体积优化：`/Indexed` 8-bit 调色板重压、PNG Up 预测器压缩、MathJax SVG 重复字形 Form XObject 去重与 ISO 32000-1 `/ObjStm` 对象流压缩，保留 `/Formula`、`/ActualText`、`/LBody` 与 XMP PDF/UA-1 标签结构 | 当前三卷入库基线（`2026-12-25`）：中文三卷合计 `1,002 页 / 48.61 MiB`（卷一 `449`、卷二 `244`、卷三 `309`），英文三卷合计 `1,056 页 / 41.23 MiB`（卷一 `481`、卷二 `256`、卷三 `319`）。完整核对记录见 [PDF 阅读清单](../docs/pdf-reading-check.md) |
| [`compare_pdf_editions.py`](compare_pdf_editions.py) | 对比同一语种两份构建版 PDF 的字节差异与关键阅读性指标，供跨宿主机重印复核 | 输出对比摘要报告 |
| [`pdf_wrap_audit.py`](pdf_wrap_audit.py) | 只读检测已编译 PDF 中被浏览器折断的 `<pre>` 行：特征是满宽分隔线下方多出一段仅含 `=`、`-`、`─` 等字符的碎片行；逐页列出可疑页，便于转 PNG 目检 | 当前 6 册三卷 PDF 检出 `0` 处；发布前随转图目检一并运行，未接入 `quality_check` 门禁 |
| [`stage_pages.py`](stage_pages.py)、[`release_record.py`](release_record.py) | 按 GitHub Pages 发布口径组装离线站点包并核对站内相对链接，生成不可变发布清单与校验记录 | `_pages/` 暂存包、`release-record.json` |
| [`evidence_search.py`](evidence_search.py)（配 [`evidence_search.html`](evidence_search.html)） | 将已登记的一手阅读证据索引渲染为离线自包含检索页，由 `stage_pages.py` 打包入 `_pages/`（不由 `build_site*.py` 写入 `site/` 或 `site_en/`） | 供 `stage_pages.py` 打包入 `_pages/` |
| [`inline_layout.js`](inline_layout.js)、[`pdf_math.js`](pdf_math.js) | 行内公式与练习编号防断行脚本；合订本公式 TeX 摘要绑定、MathML→SRE 英文语义校验与中文标注词表翻译 | 嵌入静态页与合订 HTML 并计入源摘要 |
| [`vendor/mathjax-3.2.2/`](vendor/mathjax-3.2.2/README.md) | 固化的 Apache-2.0 MathJax 3.2.2 SVG、WOFF 度量字体与 SRE 4.0.6 英文规则，提供离线公式排版与无障碍文本 | 由站点与 PDF 构建器直接加载并核对 SHA-256 |

### 4. 自动化质量门禁与跨平台便携 CI

| 脚本 | 核验范围 | 失败阻断条件 |
|---|---|---|
| [`portable_figure_report_checks.py`](portable_figure_report_checks.py) | 独立硬编码基线核验全部 169 张中文图、169 张英文图与 99 份分图 JSON 报告（覆盖 `729` 条数值模式路径、`54` 项物理/领域断言与 `2,930` 项 SHA-256 摘要） | PNG 溯源摘要或翻译表摘要陈旧、英文图残留 CJK、概念图超 256 色、JSON 重复键/非有限浮点或断言漂移 |
| [`fetch_upstreams.py`](../codes/chapters/ch00/upstream/fetch_upstreams.py)（`--verify --report`） | 离线核验 `SOURCES.lock.json` 的 268 个上游项目（9 大领域、5 级许可含 `strong_copyleft`，201 默认可拉取 + 67 显式授权）、100% 锁定 40 位提交 SHA、四层许可字段与本地 `_downloads/` 检出状态 | 锁表 JSON 损坏、仓库总数/锁定数低于基线、缺失必需许可字段或本地检出提交漂移 |
| [`export-labs.mjs`](../assets/readme/lab/export-labs.mjs)（`node ... --check`）与 [`check-labs-browser.mjs`](../assets/readme/lab/check-labs-browser.mjs) | 零依赖 Node 契约核验覆盖全部 17 枚交互浏览器工具（6 Labs + 11 Sims：离线策略、17 工具切换器、`?lang=en` 零 CJK，并对 6 个综合实验室校验确定性数学核与 WAV 不变量）；`check-labs-browser.mjs` 另提供 Node 22+ 无头 Chrome 真实浏览器渲染与 390/1366 视口核验 | 外部 CDN 链接、自动播放属性、缺失音量提示、数值/音频不变量失配、英文界面/Canvas 残留 CJK 或无头渲染异常 |
| [`quality_check.py`](quality_check.py) | 中文主发布门禁（默认启用 `--strict-deep-links`，降级诊断传 `--no-strict-deep-links`）：26 篇正文 + 8 篇研究手册 + 23 册习题册、`441` 单编号 / 共 `444` 正文公式 `\tag{c-k[a]}` 单调性（支持字母子号 `#eq-c-ka`）、相对链接与深链、169 张中文图与 99 份报告、92 对双语 SVG、17 枚交互浏览器工具（9 枚含音频）、268 仓 `SOURCES.lock.json`、62 个 `site/` 活页页面（+28 重定向 = 90 HTML；每站 315 个 `<audio>` 播放器；全仓 162 段随仓 WAV）与中文 PDF/UA-1 | 断链或深链违例、非单调公式号/子号、未登记 `real_voice` WAV、陈旧图/站摘要、自动播放、缺失 `/StructTreeRoot` / `/Formula` / `/ActualText` / `/LBody` / XMP、CTM `< 0.74`、PDF 超 50 MiB |
| [`quality_check_en.py`](quality_check_en.py) | 英文与双语发布门禁（默认启用 `--strict-deep-links`，降级诊断传 `--no-strict-deep-links`）：140 份双语顶栏（70 对）、26 篇英文正文 + 8 篇英文手册 + 23 册英文习题册、中英 `441` 单编号 / 共 `444` 正文公式 `\tag{c-k[a]}` 与练习锚点 1:1 一致、169 张英文图、92 张英文 SVG、62 个 `site_en/` 活页页面（+28 重定向 = 90 HTML；每站 315 个 `<audio>` 播放器；全仓 162 段随仓 WAV）与英文 PDF/UA-1 | 顶栏漂移、残留 CJK、误引 `../figures/`、断链或深链违例、陈旧翻译表摘要、缺失 `/Formula` / `/ActualText` / `/LBody` / XMP 或 CTM `< 0.74` |
| [`run_portable_ci.py`](run_portable_ci.py) | 全仓跨平台便携 CI 单入口：串联锚点、140 份顶栏、双语文风与英文散文检查（默认 `--strict-fragments`，可选 `--fail-on-soft-style`）、首页/92 对 SVG、17 枚浏览器实验室、268 仓锁表、`relocate_evidence_lines.py --check`、证据/榜单/双语分诊/音频与 Audio Pack v2/双工回放/习题核验、169 图/99 份报告、全部零 GPU 实验、18 套音频 `--check`、896 项单元测试（86 个测试套件）与中英发布门禁（默认 `--strict-deep-links`） | 任一子步骤返回非零退出码即中止，并报告精确耗时与失败步骤名；支持 `--fail-on-soft-style` |

除主发布门禁外，以下专项脚本负责插图证据、练习复核、一手文献、基准核验、双语审校与音频回放（标注“CI”者已接入 `run_portable_ci.py`）：

| 脚本 | 接入范围与核验内容 | 常用参数 / 配套模块 |
|---|---|---|
| [`figure_evidence.py`](figure_evidence.py) | **CI**：无需重绘即可核验双语插图源码依赖、99 份报告、PNG 可读性线索与主页 SVG | 默认只读核验 |
| [`check_exercise_catalog.py`](check_exercise_catalog.py)、[`review_exercises.py`](review_exercises.py) | **CI**（目录核验）+ 独立复核：对照双语正文与合并卡片校验全部 342 条目录记录（338 道正文稳定编号题 + 4 道仅 CLI 扩展 `E11-09`～`E11-12`），并按需生成双语练习阅读清单与独立数值/迁移抽检 | `check_exercise_catalog.py --run`；`review_exercises.py --verify` / `--transfer` / `--json` / `--id`；配套 [`exercise_numeric_checks.py`](exercise_numeric_checks.py)、[`exercise_transfer_checks.py`](exercise_transfer_checks.py) |
| [`review_evidence.py`](review_evidence.py)、[`paper_readings.py`](paper_readings.py) | **CI**（`review_evidence.py --check`）+ 独立核验：离线关联锁定上游提交、段落级论文阅读笔记与双语引用位置；`paper_readings.py` 为纯库模块，供 `review_evidence.py`、`evidence_search.py` 与 `stage_pages.py` 导入 | `review_evidence.py` 专有参数 `--check`、`--upstream ID` |
| [`relocate_evidence_lines.py`](relocate_evidence_lines.py) | **CI**（`--check`）+ 证据重定位：基于 `reading_sha256` / `text_sha256` 内容摘要校验并在正文前部增删段落后原子重定位 `paper_readings.tsv`、`catalog_readings.tsv` 行号区间及核验 `claim_readings.json`（零匹配或重复片段歧义立即安全失败） | `--check`、`--dry-run`、`--apply`、`--backup` |
| [`benchmark_evidence.py`](benchmark_evidence.py)、[`review_benchmark_cells.py`](review_benchmark_cells.py) | **CI**：将冻结基准单元格与独立版本化源账本比对，并关联后续复核记录（不跨口径排榜） | 默认只读核验 |
| [`bilingual_triage.py`](bilingual_triage.py)、[`review_bilingual.py`](review_bilingual.py) | **CI**（分诊）+ 独立审校：定位中英成对章节、公式与表格并路由双语审校提示，防止词面匹配冒充终审定稿 | 默认只读核验 |
| [`audit_audio_inventory.py`](audit_audio_inventory.py)、[`replay_duplex.py`](replay_duplex.py) | **CI**：独立于生成器核验 18 段真实母源 + 9 段 LibriVox 切片 + 112 段章节对照 WAV（共 139 段）的 PCM16 声学清单，并在内存中回放第 9 章双声道全双工 WAV（Audio Pack v2 专有 23 段教学 WAV 另由 `audit_audio_v2.py` 核验，全仓随仓 WAV 合计 162 段） | `replay_duplex.py --check reports/replay_duplex.json` |
| [`audit_fact_preservation.py`](audit_fact_preservation.py) | **CI**：语义事实保真、跨文件截止日期一致性与公式差异门禁（Formula Diff Guard），核查 21 个禁用 arXiv ID 零泄漏及块级公式符号/算符变更 | `--chapters`、`--baseline-ref`、`--mode check|report` |
| [`verify_phase2_conservation.py`](verify_phase2_conservation.py) | **CI**：章节结构守恒核验工具，在 `run_portable_ci.py` 中分别以 `--mode migration`（核验章节映射与批准差值守恒）和 `--mode baseline`（核验现行锁定结构基线快照）执行 | `--verify --mode baseline|migration` |
| [`verify_site_browser.mjs`](verify_site_browser.mjs) | 零第三方依赖真实浏览器 CDP 自动化验收脚本（Node 22+）：验证 `serve_site.py` 的 HTTP `206 Partial Content` / `416` / `403`、零 JS 报错与零外链 CDN、`1440×900` 与 `1280×800` 零横向溢出、SVG 越界/文本重叠、裸露 Markdown/尖括号吞字及搜索弹窗 | `node scripts/verify_site_browser.mjs --url http://127.0.0.1:8877/site/index.html` |
| [`learning_path.py`](learning_path.py)、[`listening_panel.py`](listening_panel.py) | 独立教学辅助：交互式重演 4 个导学定位案例；准备离线盲听文件夹或分析固定真实母源衍生对照 WAV 实验 | 按需从 CLI 调用 |

[`tests/`](../tests/) 目录下的 **86 个 `test_*.py` 套件（896 项单元测试）**按四层职责划分（另含 [`workshops/`](../workshops/README.md) 4 套 / 20 项实战营冒烟测试：`6+3+5+6`）：

| 测试分层 | 套件数 | 代表文件与覆盖范围 |
|---|---:|---|
| 章节、附录与微玩具算法核套件 | 22 | `ch00`～`ch19` 逐章测试、附录合并套件与 `test_toys_v2.py`，覆盖全部纯 NumPy 教学内核、练习与 14 套微玩具契约 |
| 证据、双语、练习、音频与手册修订套件 | 37 | `test_revision_*.py`、`test_audio_pack_v2.py`、`test_audio_guide_freshness.py`、`test_exercise_pedagogy_cli.py`、`test_paper_readings.py`、`test_relocate_evidence_lines.py`、`test_benchmark_*.py`、`test_claim_evidence.py`、`test_exercise_numeric_checks.py`、`test_student_stubs.py`、`test_cli_runner.py`、`test_listening_panel.py`、`test_replay_duplex.py`、`test_learning_path.py` 等 |
| 发布、站点/PDF 与对抗质量门禁套件 | 26 | `test_build_site_and_pdf.py`、`test_publication_regressions.py`、`test_v2_search_and_ecosystem.py`、`test_v2_ssot_and_lint.py`、`test_phase1a..5_*regressions.py`、`test_edition_contracts.py`、`test_pdf_comparison.py`、`test_pdf_math_preflight.py`、`test_release_record.py`、`test_quality_gates_adversarial.py`、`test_pedagogical_guardrails.py`、`test_toolchain_and_manifest.py`、`test_style_lint_thresholds.py`、`test_quant_style.py`、`test_followup_contracts.py`、`test_frontend_and_audio_tooling.py` 等 |
| 工作区技能、版面审计与 Pages 暂存守卫 | 1 | `test_skills_and_layout_guards.py`（16 项快速守卫测试） |

<a id="rebuild-and-check"></a>

## 常用一键命令：只读核验与全量重建

### 只读快速核验（零写入，随时可运行）

以下只读命令不会修改任何磁盘文件，适合提交前与排查漂移时快速运行：

```bash
.venv/bin/python scripts/chapter_anchors.py --check
.venv/bin/python scripts/language_bars.py --check
.venv/bin/python scripts/generate_readme_svgs.py --check
.venv/bin/python scripts/make_svgs_en.py --check
.venv/bin/python scripts/site_data_bundle.py --check
.venv/bin/python scripts/course_home/export_portable.py --check
.venv/bin/python scripts/course_home_en/export_portable.py --check
node assets/readme/lab/export-labs.mjs --check
node assets/readme/lab/check-labs-browser.mjs
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --verify --report
.venv/bin/python scripts/figure_evidence.py
.venv/bin/python scripts/audit_figure_layout.py --lang both --fail-on-error
.venv/bin/python scripts/review_exercises.py
.venv/bin/python scripts/portable_figure_report_checks.py
.venv/bin/python scripts/sync_glossary.py --check
.venv/bin/python scripts/relocate_evidence_lines.py --check
.venv/bin/python scripts/style_lint.py --strict chapters codes/chapters/ch00/research codes/chapters/ch00/COVERAGE.md codes/chapters/ch00/THIRD_PARTY.md README.md scripts/README.md codes/chapters/README.md codes/chapters/ch00/upstream/README.md
.venv/bin/python scripts/style_lint.py --strict --en chapters_en codes/chapters/ch00/research_en codes/chapters/ch00/COVERAGE_EN.md codes/chapters/ch00/THIRD_PARTY_EN.md README_EN.md scripts/README_EN.md codes/chapters/README_EN.md codes/chapters/ch00/upstream/README_EN.md
.venv/bin/python scripts/quality_check.py
.venv/bin/python scripts/quality_check_en.py
.venv/bin/python scripts/run_portable_ci.py
# 可选：启动本地 HTTP 206 预览服务（serve_site.py --port 8877）后运行真浏览器 CDP 整站验收
node scripts/verify_site_browser.mjs --url http://127.0.0.1:8877/site/index.html
```

### 从源码全量重生成顺序

修改音频生成器、制图脚本、翻译表或正文源后，按以下顺序从仓库根目录重建衍生资产并执行终验：

```bash
# 1. 重生成 18 套共 112 段确定性对照音频（仅检查时追加 --check；导听加 --guide）与网页波形包络
for m in ch00 ch02 ch03 ch04 ch05 ch06 ch07 ch08 ch09 ch10 ch11 ch12 ch13 ch15 ch16 ch17 ch18 ch19; do
  .venv/bin/python -m "codes.chapters.${m}.examples.generate_${m}_audio"
done
.venv/bin/python scripts/build_audio_peaks.py

# 2. 重绘 169 张中文插图（同步写出 99 份 JSON 数值报告）与 169 张英文插图
.venv/bin/python scripts/make_quant_part1.py
.venv/bin/python scripts/make_quant_part2.py
.venv/bin/python scripts/concept_part1.py
.venv/bin/python scripts/concept_part2.py
.venv/bin/python scripts/concept_part3.py
.venv/bin/python scripts/concept_part4.py
.venv/bin/python scripts/concept_part5.py
.venv/bin/python scripts/make_figures_en.py --strict-layout

# 3. 重绘 92 对双语 SVG（45 对教学 + 47 对原生架构图，14 个渲染脚本统一由 build_all.py 调度 + 英文重排）、6 张主页 SVG、151 条术语表、显式锚点与 140 份双语顶栏
.venv/bin/python scripts/svg_kit/build_all.py
.venv/bin/python scripts/svg_kit/build_all.py --check
.venv/bin/python scripts/make_svgs_en.py
.venv/bin/python scripts/generate_readme_svgs.py
.venv/bin/python scripts/sync_glossary.py --write
.venv/bin/python scripts/sync_ssot_artifacts.py --check
.venv/bin/python scripts/chapter_anchors.py --write
.venv/bin/python scripts/language_bars.py

# 4. 构建中英静态课程站（各 62 活页 + 28 重定向 = 90 HTML）与标签化三卷 A4 出版 PDF（本地一律用独立双进程并行）
.venv/bin/python scripts/build_site.py
.venv/bin/python scripts/build_site_en.py
.venv/bin/python scripts/course_home/export_portable.py
.venv/bin/python scripts/course_home_en/export_portable.py
.venv/bin/python scripts/build_pdf.py --volume all --build-date 2026-12-25 &
.venv/bin/python scripts/build_pdf_en.py --volume all --build-date 2026-12-25 &
wait

# 5. 运行全仓跨平台便携 CI 与实战营冒烟终验
.venv/bin/python scripts/run_portable_ci.py
.venv/bin/python scripts/omni_lab.py workshop smoke
```

> **Windows PowerShell 说明**：在 Windows 终端中，先执行 `$env:PYTHONUTF8 = "1"` 确保 UTF-8 字节一致，再将 `.venv/bin/python` 替换为 `.\.venv\Scripts\python.exe`。循环重建 18 套音频可写为 `foreach ($m in 'ch00','ch02','ch03','ch04','ch05','ch06','ch07','ch08','ch09','ch10','ch11','ch12','ch13','ch15','ch16','ch17','ch18','ch19') { .\.venv\Scripts\python.exe -m "codes.chapters.$m.examples.generate_${m}_audio" }`。

## 发布与排版验收说明

- **PDF 构建参数与临时产物边界**：`build_pdf.py` 与 `build_pdf_en.py` 均支持 `--build-date YYYY-MM-DD` 固定封面日期、`--fast` 草稿模式（跳过 PDF/UA 标记、深度校验与无损压缩）、`--html-only` 仅生成中间合订 HTML、`--min-pages N` 最低页数门禁、`--skip-if-unchanged` 按源摘要缓存跳过重复重印，以及内部暂存目录参数 `--stage-directory`（供 `build_pdf_both.py` 并行原子替换）。`dist/combined.html` 与 `dist/combined_en.html` 仅为打印排查中间文件，`dist/.publication.lock` 为并发发布原子锁文件，三者均已由 [`.gitignore`](../.gitignore) 忽略且绝不入库；正式 PDF 写入 `/SourceDigest`、`/HTMLInputSHA256` 与 `/BuildDate`，跨日 CI 按自身日期复算核对。
- **防整书缩页与字号门禁**：中文合订本正文为 `16 px`，英文合订本正文为 `15.5 px`，均加载本地 `MathJax_Math-Regular.woff` 标定 TeX `ex` 高度。门禁通过 `pypdf` 抽检页面文字变换矩阵（CSS 像素到 PDF 点正常比例 `0.75`），只要检测到缩放比低于 `0.74` 立即失败，阻断宽表或长公式引发的 Chrome 整书缩小。
- **`<pre>` 超宽处理**：代码块与分隔线等 `<pre>` 内容超出 A4 版心时，先自动缩小字号（下限 `9 px`）；缩到下限仍放不下时，按 `pre-wrap` 折行。`scripts/pdf_wrap_audit.py` 检测折断后残留的分隔线碎片，当前 6 册 `0` 处。
- **离线公式与无障碍说明**：所有 PDF 公式均由离线 MathJax 3.2.2 生成 SVG 路径，并经 SRE 4.0.6 英文规则写出非空 `ActualText` 与 `/StructTreeRoot` 结构树。中文公式内的自然语言标注须登记在 [`pdf_math.js`](pdf_math.js) 的 `englishLabels` 词表中，未登记汉字会阻断打印；详细资源校验与辅助技术边界见 [`vendor/mathjax-3.2.2/README.md`](vendor/mathjax-3.2.2/README.md)。
- **高频修改联动提示**：改动 [`figure_en_translations.json`](figure_en_translations.json) 后须全量重跑 `make_figures_en.py` 刷新全部 169 张英文图的 `TranslationTableDigest`；改动任一正文或研究手册后须同步重建对应静态站；改动正文后还须重打对应语种 PDF，使门禁校验的源摘要保持一致。
