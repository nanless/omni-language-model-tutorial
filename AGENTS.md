# AGENTS.md — 本仓库的长期协作规范

🌐 **简体中文** ｜ [English](AGENTS_EN.md)

> 每次修改本仓库前先通读本文件。本文件规定内容质量、数学与实验规范、三层分流、单一事实归属（SSOT）、工程边界及发布验证门禁。
> 规则发生冲突时，按第 2.1 节的优先级处理，不要机械执行低优先级条款。

## 1. 项目定位与文件地图

### 1.1 教程定位与教学承诺

本项目是一套中英双语开源系统教材《全模态、语音与音频语言模型及 Voice Agent：从底层原理到工程实践》（`omni-language-model-tutorial`），对标姊妹书《麦克风阵列信号处理》，服务于本科生/研一初学者、算法研究者与实时语音系统工程师。

全书完整双语版本已全部交付并由 `scripts/run_portable_ci.py` 持续守卫：涵盖 **24 篇中文 + 24 篇英文主文档**（导读 + 15 分钟入门前哨 + 第 0 章数学与深度学习预备 + 13 章核心主线 + 5 篇前沿扩展专题 + 3 篇附录工具箱）、**7 + 7 篇 Layer-2 源码与 GPU 复现研究手册**、**331 道可运行练习**、**143 + 143 张双语编号图**、**88 份分图 JSON 数值核验报告**、**102 段确定性 WAV**、**6 个双语浏览器实验室**、离线课程站（`site/` + `site_en/`）以及 PDF/UA 合订本（`dist/omni-lm-tutorial*.pdf`）。

每章正文均同时交付四项内容：

1. **准确的定义与物理/信息论直觉**（零先用后定义）；
2. **不跳关键步骤的完整推导**（禁用“显然/易得/立得”）；
3. **可纸笔复算并配有纯 NumPy 零 GPU 代码的数字算例**（关键听觉机制配统一导出增益 WAV）；
4. **明确的适用前提、一句话可证伪失效边界与工程选型依据**。

### 1.2 源文件与生成物分类表

修改前先判断文件属于**权威源文件**还是**衍生生成物**。生成物出现问题时，必须修改对应源文件或构建脚本并重新生成，不得直接手改 PNG、WAV、HTML 或 PDF。

| 资产类别 | 权威路径与产物 | 作用 | 修改与核验规则 |
|---|---|---|---|
| **全书清单 SSOT** | `scripts/book_manifest.json` | 唯一权威章节、手册、实验室、插图、黑名单与容量上限配置 | 新增/完工章节或图表时同步更新 `authored` 标记，由构建器与门禁共同读取 |
| **正文源** | `chapters/*.md` 与 `chapters_en/*.md` | 24 + 24 篇双语主文档 | 单章软目标 `<= 235 KB`，**CI 硬上限 `250 KB`**；核对跨章链接、标题层级与中英 `\tag{c-k}` 一致性 |
| **零 GPU 教学代码核** | `codes/chapters/{ch00..ch18,appendix_a..c}/` | 35 个纯 NumPy 算法核、331 道稳定编号练习（`E00`–`E20`）与 `io_contracts.py` | 只改唯一真实实现，单章练习执行 `<= 0.6 s`（全量 CPU CI `< 20 s`），测试期望不得循环自产自验 |
| **试听音频资产** | `codes/chapters/ch00/audio/MANIFEST.json` 与各章 `audio/` | 102 段确定性纯 NumPy 合成 WAV（15 章）+ 16 段 CC0/CC-BY 真实短锚点规范 | 同组共用显式导出增益，禁止逐文件峰值归一化；HTML `<audio>` 禁用自动播放并提示调低音量 |
| **Layer-2 源码手册与锁表** | `codes/chapters/ch00/research/*.md`、`research_en/*.md`、`SOURCES.lock.json`、`COVERAGE{,_EN}.md`、`THIRD_PARTY{,_EN}.md`、`reports/snapshots/*.json` | 7 + 7 篇真实源码/GPU 复现手册、141 个上游仓库四层许可锁表、日期戳榜单/价格快照 | 仅记录一手官方源与四层许可（代码/权重/数据/依赖）；商业价格与榜单以日期戳隔离，不直接混作恒久正文 |
| **绘图脚本与编号插图** | `scripts/make_quant_part{1,2}.py`、`scripts/concept_part{1..4}.py`、`scripts/make_figures_en.py` → `figures/` 与 `figures_en/` | 143 + 143 张双语确定性编号 PNG（各 88 定量 + 55 概念 256 色量化）与 88 份 JSON 报告 | 固定种子并嵌入 `SourceScript`/`SourceScriptDigest` 与 `TranslationTableDigest`；严禁手改 PNG 或在图面烘焙审计术语 |
| **交互式浏览器实验室** | `assets/readme/lab/lab01..lab06_*.html` | 6 个零安装离线双语 WebAudio 互动实验室 | 每实验室必配“关键反例”开关与共享增益合成；与对应 Python 核交叉验证 |
| **构建与发布门禁** | `scripts/build_{site,pdf}{,_en}.py`、`quality_check.py`、`quality_check_en.py`、`portable_figure_report_checks.py`、`style_lint.py`、`chapter_anchors.py`、`language_bars.py`、`run_portable_ci.py`、`vendor/mathjax-3.2.2/` | 中英静态课程站、离线 MathJax SVG 标签化 PDF/UA 合订本与自动化质量门禁 | `mathjax-3.2.2/` 保持原字节与 Apache-2.0；PDF 强制 `< 50 MiB`、CTM `>= 0.74` |
| **编译产物** | `site/**`、`site_en/**`、`dist/combined*.html`、`dist/omni-lm-tutorial.pdf`、`dist/omni-lm-tutorial-en.pdf` | 衍生生成物 | 禁止手改；`combined*.html` 不入 Git，中英正式 PDF 入库并写 `/SourceDigest`、`/HTMLInputSHA256`、`/BuildDate` |

### 1.3 高频构建与核验命令

所有命令均在仓库根目录使用 `.venv`（仅含 6 个零 GPU 依赖）执行：

```bash
# 1. 运行入门实验、第 0 章数学练习与单元测试
.venv/bin/python -m codes.chapters.ch00.quickstart_demo
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises
.venv/bin/python -m unittest discover -s tests -v

# 2. 生成插图并同步章节锚点
.venv/bin/python scripts/make_quant_part1.py
.venv/bin/python scripts/chapter_anchors.py --write

# 3. 构建静态课程站与离线 MathJax 标签化 A4 PDF
.venv/bin/python scripts/build_site.py
.venv/bin/python scripts/build_pdf.py --build-date 2026-12-07

# 4. 执行文风审计、图/报告核验、双语发布质量门禁与全量便携 CI
.venv/bin/python scripts/style_lint.py --strict
.venv/bin/python scripts/portable_figure_report_checks.py
.venv/bin/python scripts/quality_check.py
.venv/bin/python scripts/quality_check_en.py
.venv/bin/python scripts/run_portable_ci.py
```

## 2. 规则优先级、单源归属与变更边界

### 2.1 三项不可妥协硬约束

- **遵守系统安全与数据完整边界**：不执行越权或破坏性操作，不覆写用户已有改动或破坏 Git 历史。
- **遵守任务范围与授权边界**：绝不为填表、补数字或迎合语气编造事实、公式、基准分、URL 或 arXiv 编号；未公开超参明确标注边界。
- **保证事实与数学准确**：每篇引用均须对应核验通过的一手来源；严禁写入已剔除的 6 个错误 arXiv ID（`2409.15258`、`2502.03613`、`2502.17515`、`2309.06824`、`2310.17577`、`2406.14606`）或 3 个非规范虚构简称（`AudioSafe`、`SafetyBench-Audio`、`LongAudioBench`）。

满足上述硬约束后，质量权衡按严格顺位：**① 原始来源可靠与结果可复现 → ② 读者可理解与自然教学叙事 → ③ 跨章一致与生成物同步 → ④ 版式与局部润色**。

### 2.2 单一事实来源（SSOT）防重复铁律

- **模型、算法与基准唯一归口**：每个旗舰模型（如 `Mimi` 归第 3 章、`Qwen3/3.5-Omni` 归第 4 章、`Moshi/PersonaPlex/MiniCPM-o 4.5` 归第 9 章、`Gander` 归第 10 章、`Audio Flamingo 3/Step-Audio-R1` 归第 7 章、`Meta SAM Audio` 归第 8 章、`VibeVoice/VoxCPM2/DIFFA-2` 归第 15 章）、核心算法（如音频 RL 推导唯一归第 11 章与附录 C `§21.1`，第 6/7/9 章严禁抢先推导 RL 公式）与评测基准（唯一归第 13 章）**只在其主责章节做完整解剖**；其余章节仅允许 1～3 句对比与 `[详见第 X 章 §X.Y]` 反向链接。
- **零先用后定义（Zero-PUBD）**：第 3/5/8/9 章在首次提及评测指标时须配 5 行“最小操作指标盒”并指向第 13 章；不得把关卡 3 数学漏入第 0 章。
- **无占位符发布**：发布版 Markdown、HTML 与 PDF 严禁出现 `TODO`、`待补`、`链接待补` 等占位符。

## 3. 四条音频评测红线与八要素性能口径

凡正文或表格给出定量指标，须齐备八要素（数据集与划分、声学条件、算法与因果/前瞻配置、指标精确定义与优劣方向、同条件基线、统计聚合与种子、算力与延迟语境、一手出处），并严守四条音频领域红线：

1. **禁止跨听测面板直接比较绝对 MOS 分**（仅限同组盲听、CMOS、MUSHRA 或置信区间对比）；
2. **代理指标（UTMOS、FAD、Whisper/Audio-LLM 裁判）绝不等同于真人盲听**（同时区分 `SIM-o` 与 `SIM-r` 及 Whisper 文本归一化陷阱）；
3. **严格区分 `streaming`、`strictly causal` 与实测实时**（明确前瞻帧数、硬件 SKU、并发路数与按**新增帧移时长**归一化之 `RTF`）；
4. **伪影探针强制核查**（降噪、量化、低码率编解码均须同步检查副语言、声调与高频擦音畸变）。

## 4. 深度数学五步法、全局符号（`N1–N9`）与文风宪章

- **五步展开协议**：① 物理/信息论直觉（$\le 120$ 字，零未定义符号）→ ② 1D/2D 极小手算玩具例 → ③ 零跳步 `aligned` 推导与退化极限自检 → ④ 配套图示导读 → ⑤ 一句话可证伪失效边界。
- **全局符号基准 `N1–N9`**（详见附录 A `19_appendix-symbols-math.md`）：
  - `N1`：波形采样 $n$（$f_s$），STFT $[k,\ell]$，离散词元步 $t$（$f_r$），码本层 $q\in\{1,\dots,Q\}$，文本索引 $i$，RNN-T 标签 $u$；
  - `N2`：连续流时间 $\tau\in[0,1]$（两端 $\tau_{\mathrm{src}},\tau_{\mathrm{dst}}$），延迟偏移 $\Delta$；
  - `N3`：向量 $\mathbf{h}_t$、矩阵 $\mathbf{W}$、梅尔谱 $\mathbf{M}_{\mathrm{mel}}$、二值掩码 $\mathbf{m}_{\mathrm{bin}}$、码本 $\mathbf{e}_{q,k}$；
  - `N4`：双流上标 $^{(\mathrm{usr})}, ^{(\mathrm{sys})}$，双系统上标 $^{\mathrm{think}}, ^{\mathrm{talk}}$；
  - `N5`：引导强度 $w_{\mathrm{cfg}}$，温度 $T_{\mathrm{temp}}, T_g$，策略 $\pi_\theta$，组相对优势 $\hat{A}_j$；
  - `N6`：基频 $f_0$，FOA 压力 $W_{\mathrm{FOA}}$，判别器 $\mathcal{D}_\phi$ vs WER 删除数 $N_D$；
  - `N7`：十进制 `bps/kbps`，二进制 `MiB/GiB`，`RTF` 按帧移归一化；
  - `N8`：`\mathrm{j}`、`^\top`、`^H`、`\mathbb{E}[\cdot]`，仅用 `$`/`$$`，严禁公式内中文标点；
  - `N9`：跨仓张量轴序统一在附录 A 显式对照（如 `(B,T,Q)` vs `(B,Q,T)`）。
- **文风与三层分流**：正文平实克制，称“本书/本教程”；中文范围用全角“～”，小数带前导零；段落目标 120～260 字；杜绝嵌套括号、跳步速通词、严厉训斥与防御式免责刷屏；绝不将 Layer 2（SDK 样板与 GPU 命令）和 Layer 3（SHA、单测名、内部审计号）倒灌进 Layer 1 正文。

## 5. 双重许可与多轮对抗收敛

- **双重许可**：原创代码、脚本与测试采用 **MIT 许可证**（[`LICENSE`](LICENSE)）；原创正文、研究手册与教学插图采用 **CC BY-NC-SA 4.0**（[`LICENSE-DOCS`](LICENSE-DOCS)）；第三方源码（本地 `mathjax-3.2.2/`）、真实短语音锚点及 `_downloads/` 严格保留原许可，绝不重新许可。
- **多轮对抗收敛**：章节或全书级交付必须经独立只读对抗复查并返工至 **`0 P0 / 0 P1`** 收敛，且通过 `style_lint.py --strict`、`portable_figure_report_checks.py`、`quality_check.py`、`quality_check_en.py` 与 `run_portable_ci.py` 全部门禁。
