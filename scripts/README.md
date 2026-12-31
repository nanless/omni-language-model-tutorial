# Scripts：插图生成、课程站点、九卷 PDF 与六大零幻觉守卫工具链

🌐 **简体中文** ｜ [English](README_EN.md)

**[← 返回项目主页](../README.md)** · **[全书 44 篇导读目录](../chapters/00_overview.md)** · **[教学代码与音频索引](../codes/chapters/README.md)** · **[18 册 PDF 分发清单](../dist/PDF_MANIFEST.json)** · **[PDF 校验下载器](download_pdfs.py)**

本目录集中存放全书 **77 个顶层工具链 Python 脚本**（不含 `__init__.py`），并配 **`course_home/`、`course_home_en/`、`site_assets/`、`svg_kit/` 4 个辅助子目录**（另含 `vendor/`）。

视觉管线覆盖 **2 × 169 张编号 PNG 插图**（7 个中文制图脚本、[`quant_style.py`](quant_style.py) 与英文重绘器 [`make_figures_en.py`](make_figures_en.py)）、**145 对双语 SVG（98 对教学/v3 原生图 + 47 对原生架构图）与 6 张主页架构 SVG**（[`svg_kit/`](svg_kit/)、[`make_svgs_en.py`](make_svgs_en.py)、[`generate_readme_svgs.py`](generate_readme_svgs.py)），以及 **87 张一手论文原图许可审计**（[`audit_paper_figures.py`](audit_paper_figures.py)）。发布管线包含 **中英离线静态课程站与 HTTP 206 预览器**（[`build_site.py`](build_site.py)、[`build_site_en.py`](build_site_en.py)、[`serve_site.py`](serve_site.py)）和 **九卷 18 册标签化 A4 PDF/UA-1 构建与 S2/S3 Releases 分发校验器**（[`build_pdf.py`](build_pdf.py)、[`build_pdf_en.py`](build_pdf_en.py)、[`build_pdf_both.py`](build_pdf_both.py)、[`download_pdfs.py`](download_pdfs.py)）。

纯 NumPy 教学内核与实验代码分置在 [`codes/kernels/`](../codes/kernels/README.md)（40 套 v3 独立核 `g01`–`g40` + 6 套 164 题扩展包）、[`codes/chapters/`](../codes/chapters/README.md)（23 套向后兼容物理包 / 58 个 `core/*.py` 模块、18 套 112 段 WAV、99 份分图报告）、[`codes/omni_mini/`](../codes/omni_mini/README.md)（6 站端到端流水线）、[`codes/recipes/`](../codes/recipes/README.md)（10 套单卡与实机配方）、[`codes/toys/`](../codes/toys/README.md)（18 套 `<120` 行微玩具）与 [`workshops/`](../workshops/README.md)（5 营 28 项冒烟测试：`6+5+5+6+6`）。核心学习环境在 [`pyproject.toml`](../pyproject.toml) 中仅依赖 `numpy>=1.26`（Python `>=3.10`）；运行完整制图、站点与 PDF 出版脚本时，须在仓库根目录安装 `.[publish]`（兼容 [`requirements.txt`](../requirements.txt)）。

<a id="course-entrypoints"></a>

## 课程入口、单文件简介与自动化发布

读者可在线访问 [GitHub Pages 中文课程站](https://nanless.github.io/omni-language-model-tutorial/site/) 或 [English Course Site](https://nanless.github.io/omni-language-model-tutorial/site_en/)，按 `Vol.0`–`Vol.8` 九卷结构阅读，并启动 **14 枚活跃双语交互浏览器工具**（6 Labs + 8 Sims，另留 4 枚融合重定向壳 `sim02/14/18/19`，共 18 HTML；详见 [`assets/readme/lab/README.md`](../assets/readme/lab/README.md)）与四大离线工作台（`labs.html`、`architectures.html`、`ecosystem.html`、`glossary.html`）。

本地克隆仓库后，直接打开 [`site/index.html`](../site/index.html) 或 [`site_en/index.html`](../site_en/index.html) 即可完全离线阅读（每站含 **101 活页 + 73 重定向 = 174 HTML**）。公式使用本地 [MathJax](vendor/mathjax-3.2.2/README.md)。离线站点内嵌全仓 **162 段随仓 WAV**（18 真实母源 + 9 LibriVox 切片 + 112 章节对照 + 23 Audio Pack v2 教学 WAV）与 **120 段真实基准 Opus 真声库**（20 共享增益组），每站静态站共渲染 **416 个 `<audio>` 播放器**。九卷 18 册正式 PDF/UA-1 经 GitHub Releases 分发，清单锚定于 [`dist/PDF_MANIFEST.json`](../dist/PDF_MANIFEST.json)，可经 [`download_pdfs.py`](download_pdfs.py) 校验下载。

推送更新至 `main` 分支后，[CI 质量门禁工作流](../.github/workflows/ci.yml)在 `ubuntu-latest`、`macos-15` 与 `windows-latest` 三平台运行 [`run_portable_ci.py`](run_portable_ci.py)；[GitHub Pages 工作流](../.github/workflows/pages.yml)经 [`stage_pages.py`](stage_pages.py) 与 [`release_record.py`](release_record.py) 打包发布；[候选重印工作流](../.github/workflows/candidate.yml)支持按需在 `macos-15` 重编译双语九卷 PDF。

中英文课程首页源文件位于 [`course_home/`](course_home/) 与 [`course_home_en/`](course_home_en/)，各含 `index.html`、`home.css`、`home.js` 与 `export_portable.py`（其中独立单文件导出页同样内置 9 档 `70%–150%` 全局内容缩放胶囊 `- / 100% / +`、`Alt+-/=/0` 快捷键、`localStorage.omni_content_zoom` 预绘防 FOUC 持久化、跨标签 `storage` 同步与打印自动复位）。修改首页模板、样式或 README 主图后，在仓库根目录运行：

```bash
.venv/bin/python scripts/generate_readme_svgs.py --check
.venv/bin/python scripts/course_home/export_portable.py --check
.venv/bin/python scripts/course_home_en/export_portable.py --check
.venv/bin/python scripts/build_site.py && .venv/bin/python scripts/build_site_en.py
```

`export_portable.py` 导出单文件 [`assets/readme/course-intro.html`](../assets/readme/course-intro.html) 与 [`assets/readme/course-intro-en.html`](../assets/readme/course-intro-en.html)，校验相对链接与零自动播放约束，英文版同步检查零残留 CJK。只改 `course_home/` 样式不影响 PDF 源摘要。

## 工具链脚本分类清单（77 个顶层 `.py`）

### 1. 单一事实清单（SSOT）、Wave-0 守卫与文档卫生

| 文件 | 职责与核心规则 | 常用参数 / 产出 |
|---|---|---|
| [`book_manifest.json`](book_manifest.json) | 全书唯一权威清单：登记 44 篇主文档（`Vol.0`–`Vol.7`）、8 篇研究手册（`Vol.8`）、14 活跃交互工具 + 4 重定向壳、18 套微玩具、169 张自绘 PNG、21 禁用 arXiv ID 与 6 退役简称 | 由构建器、文风器与门禁共同读取 |
| [`manifest_utils.py`](manifest_utils.py) | 共享严格 JSON 加载器（`strict_json_loads` 拒绝重复键与非有限浮点）与 `authored_*`、`is_v3_active` 等辅助函数 | 供脚本导入 |
| [`verify_arxiv_ids.py`](verify_arxiv_ids.py) | **Guard N-01**：双层 arXiv 零幻觉门禁，拦截 24 项禁用 ID（21 manifest + 3 历史误引永久黑名单）并核验全部引用已登记于 `schema/arxiv_verified_allowlist.json`（898 verified IDs） | `--check`、`--json`、`--files`、`--verbose` |
| [`sync_counts_ssot.py`](sync_counts_ssot.py) | **Guard N-02**：从磁盘唯一键重算全局计数，守卫 `schema/counts_ssot.json`、`datasets_benchmarks_ssot.json`（269 有效 + `B46` 墓碑）、`exercise_registry_v3.json`（420 活跃 + 82 归档）及 `reports/` 21 文件硬锁 | `--check`、`--write`、`--json` |
| [`audit_arithmetic_consistency.py`](audit_arithmetic_consistency.py) | **Guard N-03**：纯标准库只读算术与计数闭合一致性审计，拦截正文/清单/表格间的跨文件计数漂移与算术矛盾 | `--strict`、`--check`、`--json` |
| [`language_bars.py`](language_bars.py) | 同步全仓 **220 份双语配对文档**（110 对：根/导航与资产、44 篇正文、38 册独立题解 + `capstones` + 索引、8 篇手册、4 篇生态看板、1 篇延伸页）顶部 `🌐` 语言切换行 | 无参写回；`--check` 只读核验 |
| [`chapter_anchors.py`](chapter_anchors.py) | 在 `chapters/` 与 `chapters_en/` 编号标题前维护 GitHub 可见的 `<a name="sec-..."></a>` 显式锚点 | `--write` 同步；`--check` 只读核验 |
| [`style_lint.py`](style_lint.py) | 只读教学文风、反幻觉与防膨胀审计：硬阻断 `>250 KB` 章节、TeX 中文标点、21 禁用 arXiv ID、6 退役简称、40 位 SHA、占位符、`N1–N8` 记号冲突及极端长段/文献堆砌墙；软遥测提示偏长段与长/嵌套括号 | `--strict`、`--en`、`--fail-on-soft`、`--verbose` |
| [`prose_lint_en.py`](prose_lint_en.py) | 原生英文可读性与表达卫生检查器：默认启用 `--strict-fragments` 拦截独立 `Where ...` 残句、机械翻译腔与格式异常 | `--strict`、`--no-strict-fragments`、`--files` |
| [`sync_ssot_artifacts.py`](sync_ssot_artifacts.py) | 校验、渲染并导出双语单一事实源（符号基准、术语表与 [`docs/beginner_qa.json`](../docs/beginner_qa.json) 问答检索数据） | `--check`、`--render-symbols-md`、`--lang {zh,en}` |
| [`sync_glossary.py`](sync_glossary.py) | 同步并只读校验 [`docs/glossary.md`](../docs/glossary.md) 中英核心术语表与附录 A 对齐 | `--write`、`--check` |
| [`build_markdown_helpers.py`](build_markdown_helpers.py)、[`shared_content_render.py`](shared_content_render.py) | 共享 Markdown 数学/代码/列表边界保护、锚点清理及 Web/PDF 纯内容渲染原语（与站点导航解耦，防止纯站内改动触发 PDF 摘要失效） | 供构建器与文风器导入 |
| [`omni_lab.py`](omni_lab.py) | 全书统一语义 CLI 路由，提供 **8 个顶层子命令**（`list / labs / run / audio / doctor / toy / check / workshop`），覆盖 44 篇正文、420 道 CLI 题、18 套微玩具、5 营 28 项冒烟、6 站 Omni-Mini 与 14 活跃交互工具 | `omni_lab.py <subcmd> ...` |

### 2. 编号 PNG 插图、145 对双语 SVG 与 87 张一手论文原图流水线

全书 **169 对双语自绘 PNG** 由 7 个确定性中文制图脚本与 [`make_figures_en.py`](make_figures_en.py) 生成，共享 [`quant_style.py`](quant_style.py) 并嵌入 `SourceScript` / `SourceScriptDigest` 校验块；2 个定量脚本同步写出 99 份分图 JSON 报告与 2 份定量汇总文件（[`reports/`](../reports/) 严格锁定 21 份文件，由 `sync_counts_ssot.py` 守卫）：

| 脚本 | 负责图号（张数） | 对应范围与同步产物 |
|---|---|---|
| [`make_quant_part1.py`](make_quant_part1.py) | `fig00`～`fig44`（不含已退役 `fig05`，44 张定量图） | 写出 44 份 `codes/chapters/ch00..ch08/reports/*.json` + [`reports/quant_part1_data.json`](../reports/quant_part1_data.json) |
| [`make_quant_part2.py`](make_quant_part2.py) | `fig45`～`fig87`（含 `80b`/`82b`，不含已退役 `fig57b`）与 `fig155`～`fig164`（55 张定量图） | 写出 55 份分图 JSON 报告 + [`reports/quant_part2_data.json`](../reports/quant_part2_data.json) |
| [`concept_part1.py`](concept_part1.py)–[`concept_part5.py`](concept_part5.py) | `fig88`～`fig154` 与 `fig165`～`fig167`（合计 70 张概念/视觉证明图，256 色自适应调色板） | 分别生成 `16 + 12 + 14 + 13 + 15 = 70` 张 PNG |

配套视觉管线、SVG 渲染工具与论文原图守卫：

| 文件 | 作用 | 参数 / 产出 |
|---|---|---|
| [`quant_style.py`](quant_style.py)、[`asr_plot_data.py`](asr_plot_data.py)、[`figure_dependencies.py`](figure_dependencies.py) | 定量图统一配色/保存与校验摘要引擎；Open ASR 固定子集表；单图函数 AST 依赖静态解析器 | 供制图与证据审计脚本导入 |
| [`make_figures_en.py`](make_figures_en.py) 与 [`figure_en_translations.json`](figure_en_translations.json) | 进程内重绘全部 169 张英文 PNG 至 `figures_en/`，写入 `TranslationTableDigest` 并检查零 CJK 与版面溢出；词表含 **`3,943` 条 `exact` 翻译**与 3 张图 `figure_overrides` | `--check-layout`、`--strict-layout`、`--extract-missing` |
| [`audit_figure_layout.py`](audit_figure_layout.py) | 只读中英插图排版审计：检查容器溢出、刻度拥挤、坐标轴裁切、图例重叠与 A4 打印字号下限 | `--lang both|zh|en`、`--fail-on-error`、`--strict-crowding` |
| [`audit_paper_figures.py`](audit_paper_figures.py) | **Guard N-04**：87 张一手论文原图（54 Tier-1 + 33 Tier-2，`figures/papers/MANIFEST.json`）合规、来源溯源、SHA-256 与印刷清晰度门禁 | `--strict`、`--check`、`--json` |
| [`generate_readme_svgs.py`](generate_readme_svgs.py) | 确定性生成并校验 6 张主页架构 SVG（4 张动静封面 + 2 张双工时序图），支持 `prefers-reduced-motion` | 无参重建；`--check` 逐字节比对 |
| [`svg_kit/`](svg_kit/)（**27 个 `.py` 文件**〔含 `__init__.py`〕，其中 **21 个 `render_*.py`**） | 确定性生成全部 **145 对（290 张）双语 SVG**：6 个基础教学渲染器产出 45 对教学 SVG，8 个架构渲染器 `render_arch_01..08_*.py` 产出 **47 对原生双语架构图**，7 个 v3 分卷渲染器 `render_v3_vol{1..6,8}.py` 产出 **53 对原生双语 v3 SVG**（合计 98 教学 + 47 架构 = 145 对）；含 `build_all.py`、`layouts.py`、`arch_primitives.py`、`chrome_audit.py`、`shape_overlap_audit.py` | `scripts/svg_kit/build_all.py [--check]`；`chrome_audit.py` 与 `shape_overlap_audit.py` 做无头 Chrome 越界/重叠复核 |
| [`make_svgs_en.py`](make_svgs_en.py) 与 [`svg_en_translations.json`](svg_en_translations.json) | 依据 `1,994` 条 `exact` 词表翻译重排 45 张基础教学 SVG，并与 47 对原生架构 SVG + 53 对 v3 原生双语 SVG 一并校验 **145 对 1:1 对齐**、零残留中文与 XML 完整性 | 无参重建；`--check`；`--chrome-audit` |

### 3. 静态站点、双音频资产与九卷 18 册 Releases PDF 构建器

| 文件 | 作用 | 输出产物 / 校验口径 |
|---|---|---|
| [`course_home/export_portable.py`](course_home/export_portable.py)、[`course_home_en/export_portable.py`](course_home_en/export_portable.py) | 导出单文件课程简介并校验相对路径、零自动播放与英文零 CJK | [`assets/readme/course-intro.html`](../assets/readme/course-intro.html)、[`assets/readme/course-intro-en.html`](../assets/readme/course-intro-en.html) |
| [`build_site.py`](build_site.py)、[`build_site_en.py`](build_site_en.py) | 构建中英离线静态课程站：44 篇主文 + 38 册独立题解 + 8 篇研究手册 + 4 篇生态看板 + 1 篇网站延伸页 + 6 顶层工作台页（`index/labs/architectures/glossary/ecosystem/capstones.html`），每站共 **101 活页 + 73 重定向 = 174 HTML** 与 **416 个 `<audio>` 播放器** | [`site/`](../site/index.html)、[`site_en/`](../site_en/index.html) |
| [`site_shell.py`](site_shell.py)、[`site_data_bundle.py`](site_data_bundle.py)、[`site_search.py`](site_search.py) | 站点外壳与 `site_assets/` 打包：内置 9 档（`70%–150%`）全局内容缩放胶囊（`- / 100% / +`）、`Alt+-/=/0` 快捷键、`localStorage.omni_content_zoom` 预绘防 FOUC 持久化、跨标签 `storage` 同步、打印复位与 MathJax `fitWideDisplayMath` 坐标校准；编译 XSS 加固前端数据包（278 仓锁表、269 有效语料基准、7 项法规、27 条 API 生命周期通告、29 条许可陷阱、59 架构展品 / 12 赛道、14 活跃交互工具）；生成 `\u003c` 转义离线全文索引 `search_index.js` | `site{,_en}/assets/*_data.js`、`site{,_en}/search_index.js`；支持 `site_data_bundle.py --check` |
| [`legacy_redirects.py`](legacy_redirects.py)、[`serve_site.py`](serve_site.py) | 维护并校验 **73 份 1-hop 旧章号 HTML 重定向**（`legacy_redirects.json`）；零依赖本地 HTTP 预览服务（支持 RFC 9110 `206 Partial Content` 音视频拖动与 `403`/`416` 防护） | `site{,_en}/` 重定向页；`serve_site.py --host 127.0.0.1 --port 8877` |
| [`build_audio_pack_v2.py`](build_audio_pack_v2.py)、[`audit_audio_v2.py`](audit_audio_v2.py)、[`audit_audio_real_bench.py`](audit_audio_real_bench.py) | 构建并审计 Audio Pack v2（23 段专有教学 WAV；全仓 **162 段随仓 WAV**）；**Guard N-05**（`audit_audio_real_bench.py`）离线校验 **120 段真实基准 Opus**（`assets/audio/real_bench/MANIFEST_REAL.json`，20 共享增益组）与 `audio_peaks_opus.json` | `--check`、`--json` |
| [`build_audio_peaks.py`](build_audio_peaks.py)、[`apply_real_voice_fade.py`](apply_real_voice_fade.py) | 纯标准库提取 WAV/Opus 波形包络用于网页 Canvas 拖动；为 `real_voice` 真实母源施加 15 ms 余弦尾部淡出并同步清单 | `assets/audio/audio_peaks.json`、`assets/audio/real_bench/audio_peaks_opus.json` |
| [`build_pdf.py`](build_pdf.py)、[`build_pdf_en.py`](build_pdf_en.py)、[`build_pdf_both.py`](build_pdf_both.py)、[`download_pdfs.py`](download_pdfs.py) | 构建 **九卷 18 册正式 PDF/UA-1**（`--volume vol0..vol8\|all`；本地采用独立双进程并行，`build_pdf_both.py` 限无状态 CI）；**Guard N-06**（`download_pdfs.py`）校验 [`dist/PDF_MANIFEST.json`](../dist/PDF_MANIFEST.json)、执行 `--verify-remote` 远端 HEAD 核验并按需 SHA-256 校验下载 | 2026-12-25 18 册基线合计 **`3,829 页 / 178.03 MiB`**：中文 9 卷 **`1,839 页 / 96.72 MiB`**（`Vol.0` 46、`Vol.1` 262、`Vol.2` 211、`Vol.3` 197、`Vol.4` 172、`Vol.5` 194、`Vol.6` 101、`Vol.7` 474、`Vol.8` 182）；英文 9 卷 **`1,990 页 / 81.31 MiB`**（`Vol.0` 48、`Vol.1` 269、`Vol.2` 223、`Vol.3` 214、`Vol.4` 184、`Vol.5` 208、`Vol.6` 114、`Vol.7` 537、`Vol.8` 193） |
| [`verify_pdf_math_preflight.py`](verify_pdf_math_preflight.py)、[`pdf_input_identity.py`](pdf_input_identity.py)、[`publication_inputs.py`](publication_inputs.py)、[`pdf_optimize.py`](pdf_optimize.py)、[`compare_pdf_editions.py`](compare_pdf_editions.py)、[`pdf_wrap_audit.py`](pdf_wrap_audit.py) | MathJax 3.2.2 预检；源摘要与 `/HTMLInputSHA256` 绑定；无损 `/ObjStm` + XObject 去重优化（保留 PDF/UA-1 标签）；跨宿主机版本比对；`<pre>` 断行碎片审计 | 只读预检与压缩辅助（`dist/combined*.html` 均已 `.gitignore` 忽略） |
| [`stage_pages.py`](stage_pages.py)、[`release_record.py`](release_record.py)、[`evidence_search.py`](evidence_search.py)、[`inline_layout.js`](inline_layout.js)、[`pdf_math.js`](pdf_math.js) | GitHub Pages 暂存与不可变发布记录；离线一手证据检索页；行内公式防断行与离线 MathJax/SRE 4.0.6 无障碍标签绑定（[`vendor/mathjax-3.2.2/`](vendor/mathjax-3.2.2/README.md)） | `_pages/`、`release-record.json` |

### 4. 自动化质量门禁、v3 非循环核验与三档便携 CI

| 脚本 | 核验范围与接入状态 | 关键参数 / 失败阻断条件 |
|---|---|---|
| [`run_portable_ci.py`](run_portable_ci.py) | **全仓跨平台便携 CI 单入口**，支持 **三档 Profile**（`zh-dev` / `ci-headless` / `full-release`，另支持 `auto`），串联六大零幻觉守卫（`N-01`–`N-06`）、220 份顶栏、双语文风与英文散文检查、145 对 SVG、14 活跃交互工具 + 4 壳、278 仓锁表、162 WAV + 120 Opus、95 测试套件 / 1,082 单测及双语发布门禁 | `--profile zh-dev\|ci-headless\|full-release\|auto`、`--pdf-mode release-manifest\|local`、`--fail-on-soft-style` |
| [`quality_check.py`](quality_check.py)、[`quality_check_en.py`](quality_check_en.py) | **中英双语主发布门禁**（默认 `--strict-deep-links`）：核验 44+44 篇正文、38+38 册题解、8+8 篇手册、4+4 生态看板、1+1 延伸页、90 公式前缀互斥命名空间、Wave 10 论文原图/Opus 真声/90 命名空间守卫、101 活页 + 73 重定向 = 174 HTML、416 `<audio>` 播放器与 S2/S3 `release-manifest` 18 册 PDF 契约 | `--pdf-mode release-manifest\|local`、`--no-strict-deep-links` |
| [`exercise_numeric_checks_v3.py`](exercise_numeric_checks_v3.py)、[`exercise_transfer_checks_v3.py`](exercise_transfer_checks_v3.py) | **v3 非循环独立习题与核验证**：`exercise_numeric_checks_v3.py` 校验全部 164 道 `V3-EXX-YY` 扩展题（**926 项独立数值断言**）；`exercise_transfer_checks_v3.py` 在多组非默认参数下扫描 **40 套核（`G01`–`G40`）、155 个迁移探针** | `--check`、`--id <ID>`、`--json` |
| [`check_exercise_catalog.py`](check_exercise_catalog.py)、[`review_exercises.py`](review_exercises.py)、[`exercise_numeric_checks.py`](exercise_numeric_checks.py)、[`exercise_transfer_checks.py`](exercise_transfer_checks.py) | 核验全书 420 道活跃 CLI 题 + 82 项归档兼容规格（502 注册规格 / 506 条数值用例）与 38+38 册题解对齐，支持独立数值/迁移抽检 | `check_exercise_catalog.py --run`；`review_exercises.py --verify --transfer` |
| [`portable_figure_report_checks.py`](portable_figure_report_checks.py)、[`figure_evidence.py`](figure_evidence.py) | 独立基线核验 169 对自绘 PNG 与 99 份分图 JSON 报告的源码依赖、翻译摘要、零 CJK 与物理断言 | 只读核验（接入 CI） |
| [`review_evidence.py`](review_evidence.py)、[`paper_readings.py`](paper_readings.py)、[`relocate_evidence_lines.py`](relocate_evidence_lines.py)、[`benchmark_evidence.py`](benchmark_evidence.py)、[`review_benchmark_cells.py`](review_benchmark_cells.py) | 离线关联 278 仓锁定提交、段落级论文阅读笔记、冻结基准账本与行号重定位守卫 | `review_evidence.py --check`、`relocate_evidence_lines.py --check` |
| [`bilingual_triage.py`](bilingual_triage.py)、[`review_bilingual.py`](review_bilingual.py)、[`audit_fact_preservation.py`](audit_fact_preservation.py)、[`verify_phase2_conservation.py`](verify_phase2_conservation.py) | 双语成对章节/公式分诊、语义事实与截止日期保真门禁、历史结构守恒基线工具 | `--check`、`--verify` |
| [`audit_audio_inventory.py`](audit_audio_inventory.py)、[`replay_duplex.py`](replay_duplex.py)、[`learning_path.py`](learning_path.py)、[`listening_panel.py`](listening_panel.py) | 独立于生成器核验 139 段核心 WAV（加 Audio Pack v2 23 段共 162 WAV）、内存中回放全双工立体声 WAV，并提供导学路径与离线盲听面板工具 | `replay_duplex.py --check reports/replay_duplex.json` |
| [`verify_site_browser.mjs`](verify_site_browser.mjs) | 零第三方依赖真实浏览器 CDP 自动化验收（Node 22+）：验证 HTTP `206`/`416`/`403`、零 JS 报错、多视口零横向溢出、SVG 越界/重叠与搜索弹窗 | `node scripts/verify_site_browser.mjs --url http://127.0.0.1:8877/site/index.html` |

[`tests/`](../tests/) 目录共组织 **95 个 `test_*.py` 套件（1,082 项单元测试）**（另配 [`workshops/`](../workshops/README.md) **5 座实战营 / 28 项冒烟测试**：`6+5+5+6+6`）：

| 测试分层 | 套件数 | 代表文件与覆盖范围 |
|---|---:|---|
| 章节兼容核、40 套 v3 内核、Omni-Mini、配方与 18 微玩具 | 30 | `test_codes_ch00..ch19.py`、`test_codes_appendices.py`、`test_toys_v2.py`、`test_kernels_g01_g08..g33_g40.py`（5 套）、`test_v3_exercises.py`、`test_omni_mini_and_ws05.py`、`test_recipes_dryrun.py` |
| 证据、双语、练习、音频与手册修订套件 | 37 | `test_revision_*.py`、`test_audio_pack_v2.py`、`test_audio_guide_freshness.py`、`test_exercise_pedagogy_cli.py`、`test_paper_readings.py`、`test_relocate_evidence_lines.py`、`test_benchmark_*.py`、`test_claim_evidence.py`、`test_exercise_numeric_checks.py`、`test_student_stubs.py`、`test_cli_runner.py`、`test_listening_panel.py`、`test_replay_duplex.py`、`test_learning_path.py` 等 |
| 发布、站点/PDF、v3 事实守卫与对抗质量门禁套件 | 27 | `test_v3_fact_guards.py`、`test_build_site_and_pdf.py`、`test_publication_regressions.py`、`test_v2_search_and_ecosystem.py`、`test_v2_ssot_and_lint.py`、`test_phase1a..5_*regressions.py`、`test_edition_contracts.py`、`test_pdf_comparison.py`、`test_pdf_math_preflight.py`、`test_release_record.py`、`test_quality_gates_adversarial.py`、`test_pedagogical_guardrails.py`、`test_toolchain_and_manifest.py`、`test_style_lint_thresholds.py`、`test_quant_style.py` 等 |
| 工作区技能、版面审计与 Pages 暂存守卫 | 1 | `test_skills_and_layout_guards.py` |

<a id="rebuild-and-check"></a>

## 常用一键命令：六大守卫、只读核验与全量重建

### 只读快速核验（零写入，随时可运行）

```bash
# 六大 Wave-0 零幻觉守卫（N-01..N-06）
.venv/bin/python scripts/verify_arxiv_ids.py --check
.venv/bin/python scripts/sync_counts_ssot.py --check
.venv/bin/python scripts/audit_arithmetic_consistency.py --strict
.venv/bin/python scripts/audit_paper_figures.py --strict
.venv/bin/python scripts/audit_audio_real_bench.py
.venv/bin/python scripts/download_pdfs.py --check-manifest

# 顶栏、锚点、SVG、浏览器实验室、278 仓锁表、v3 习题与文风门禁
.venv/bin/python scripts/language_bars.py --check
.venv/bin/python scripts/chapter_anchors.py --check
.venv/bin/python scripts/make_svgs_en.py --check
node assets/readme/lab/export-labs.mjs --check
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --verify --report
.venv/bin/python scripts/exercise_numeric_checks_v3.py --check
.venv/bin/python scripts/exercise_transfer_checks_v3.py --check
.venv/bin/python scripts/style_lint.py --strict chapters codes/chapters/ch00/research
.venv/bin/python scripts/style_lint.py --strict --en chapters_en codes/chapters/ch00/research_en
.venv/bin/python scripts/prose_lint_en.py --strict

# 三档便携 CI 与 S2/S3 release-manifest 双语发布门禁
.venv/bin/python scripts/run_portable_ci.py --profile zh-dev
.venv/bin/python scripts/run_portable_ci.py --profile ci-headless
.venv/bin/python scripts/run_portable_ci.py --profile full-release
.venv/bin/python scripts/quality_check.py --pdf-mode release-manifest
.venv/bin/python scripts/quality_check_en.py --pdf-mode release-manifest
.venv/bin/python scripts/download_pdfs.py --verify-remote --lang both
```

### 从源码全量重生成顺序

```bash
# 1. 重建 169 对自绘 PNG（含 99 份 JSON 报告）、145 对双语 SVG 与 6 张主页 SVG
.venv/bin/python scripts/make_quant_part1.py && .venv/bin/python scripts/make_quant_part2.py
.venv/bin/python scripts/concept_part1.py && .venv/bin/python scripts/concept_part2.py
.venv/bin/python scripts/concept_part3.py && .venv/bin/python scripts/concept_part4.py && .venv/bin/python scripts/concept_part5.py
.venv/bin/python scripts/make_figures_en.py --strict-layout
.venv/bin/python scripts/svg_kit/build_all.py && .venv/bin/python scripts/make_svgs_en.py
.venv/bin/python scripts/generate_readme_svgs.py

# 2. 同步术语、锚点、220 份语言顶栏与全局计数 SSOT
.venv/bin/python scripts/sync_glossary.py --write
.venv/bin/python scripts/chapter_anchors.py --write
.venv/bin/python scripts/language_bars.py
.venv/bin/python scripts/sync_counts_ssot.py --check

# 3. 构建双语离线静态站（每站 101 活页 + 73 重定向 = 174 HTML）与九卷 18 册 PDF/UA-1
.venv/bin/python scripts/build_site.py && .venv/bin/python scripts/build_site_en.py
.venv/bin/python scripts/course_home/export_portable.py && .venv/bin/python scripts/course_home_en/export_portable.py
.venv/bin/python scripts/build_pdf.py --volume all --build-date 2026-12-25 &
.venv/bin/python scripts/build_pdf_en.py --volume all --build-date 2026-12-25 &
wait

# 4. 运行完整便携 CI、95 套单元测试与 5 营 28 项冒烟终验
.venv/bin/python scripts/run_portable_ci.py --profile full-release
.venv/bin/python scripts/omni_lab.py workshop smoke
```

> **Windows PowerShell 说明**：先执行 `$env:PYTHONUTF8 = "1"` 确保 UTF-8 字节一致，再将 `.venv/bin/python` 替换为 `.\.venv\Scripts\python.exe`。

## 发布与排版验收说明

- **九卷 S2/S3 分发与临时文件**：18 册正式 PDF/UA-1（`Vol.0`–`Vol.8` 中英各 9 册，合计 `3,829 页 / 178.03 MiB`）通过 GitHub Releases 分发，由 [`dist/PDF_MANIFEST.json`](../dist/PDF_MANIFEST.json) 记录字节数、页数、SHA-256 与 `/SourceDigest`；`dist/combined*.html` 与 `dist/.publication.lock` 为中间与锁文件，绝不入库。`--fast` 仅限草稿预览，正式发布禁传。
- **防整书缩页与 `<pre>` 折行门禁**：中文正文 `16 px`、英文正文 `15.5 px`，加载本地 `MathJax_Math-Regular.woff` 标定 `ex` 高度；门禁通过 `pypdf` 核查文字变换矩阵（CTM `< 0.74` 立即失败）。超宽 `<pre>` 先缩字号（下限 `9 px`），仍超宽时按 `pre-wrap` 折行，由 `pdf_wrap_audit.py` 复核零碎片。
- **离线公式与无障碍**：PDF 公式均经本地 MathJax 3.2.2 SVG 与 SRE 4.0.6 写出非空 `ActualText` 与 `/StructTreeRoot`；中文公式标注须登记于 [`pdf_math.js`](pdf_math.js) 的 `englishLabels`，未登记汉字阻断打印。
- **联动重绘约束**：改动 [`figure_en_translations.json`](figure_en_translations.json) 后须全量重跑 `make_figures_en.py` 刷新 169 张英文图摘要；改动正文、题解或手册后须同步重建静态站并刷新对应分卷 PDF 与清单。
