# AGENTS.md — 本仓库的长期协作规范

🌐 **简体中文** ｜ [English](AGENTS_EN.md)

> 每次修改本仓库前先通读本文件。本文件规定内容质量、数学与实验规范、四层半衰期分流、单一事实归属（SSOT）、工程边界及发布验证门禁。
> 规则发生冲突时，按第 2.1 节的优先级处理，不要机械执行低优先级条款。

## 1. 项目定位与文件地图

### 1.1 教程定位与 v3.0 资产基线

本项目是一套中英双语开源系统教材《全模态与语音语言模型教程：从底层原理到 Voice Agent 工程实践》（`omni-language-model-tutorial`），对标姊妹书《麦克风阵列信号处理》，服务于零基础学习者、算法研究者与实时语音系统工程师。

全书采用 **Thinker-first 体系**与 **`1 + 8` 九册精装（`Vol.0`–`Vol.8`）**架构，信息截止日期为 **`2026-12-25`**。必读主干 `Vol.1`–`Vol.5`（34 章）按纯 Talker 主章 `Ch17` 与显式专栏 `§24.6`/`§26.5` 计，非 Talker : Talker 实测约 **`25.3 : 1`**（中文 UTF-8 字节口径，Talker 仅占 `3.8%`；英文 `23.6 : 1` / `4.1%`）；若并入 `Vol.6` 选修生成章 `Ch35–36`，则 `Vol.1`–`Vol.6` 为 `10.4 : 1`（ZH）/ `9.2 : 1`（EN）。强化学习双章 `Ch25–26` 中 Thinker 占 **`97.0%`**（ZH；EN `97.1%`；`§26.5` Talker 专栏占双章 `3.0%` / `2.9%`，占 `Ch26` 单章 `6.1% <= 8%`），3 章选修卷 `Vol.6` 归口声学生成、音乐分离与空间具身。全局实测资产以 `schema/counts_ssot.json` 与 `scripts/book_manifest.json` 为唯一权威源：

- **双语文档全集**：**44 + 44 篇双语主文**（`Vol.0` 4 篇 + `Vol.1`–`Vol.5` 34 篇必读主干 + `Vol.6` 3 篇选修 + `Vol.7` 3 篇附录 A/B/C）、**38 + 38 册独立纯题解**（420 道 CLI 题；另有 82 项归档兼容 CLI 规格）、**16 + 16 道独立系统设计大题**（`exercises{,_en}/capstones.md`，`CAP-01`–`CAP-16`，分开计数）、**8 + 8 篇 Layer-2 源码实战研究手册**（`HB-00`–`HB-07`）、**1 + 1 篇网站延伸页**（`docs/extensions/clinical-neuro-scientific-acoustics{,_EN}.md`）与 **4 + 4 篇 Layer-4 生态看板**（`ecosystem/`）。
- **视觉与音频资产**：**145 对（290 张）双语 SVG**（98 对教学示意图 + 47 对原生双语架构图 `svg_arch_*.svg`；架构图鉴收录 59 件展品 / 12 大赛道）、**169 对双语自绘编号 PNG**（配 99 份定量 JSON 报告）、**87 张一手论文原图**（54 张 Tier-1 + 33 张 Tier-2）、**162 段随仓 WAV**（含 Audio Pack v2）与 **120 段真实基准 Opus 真声库**（20 共享增益组）。
- **代码、标本与生态**：**40 套独立纯 NumPy v3 核**（`codes/kernels/g01..g40`）+ **23 包 58 个既有 `core/*.py`**（零修改兼容）、**6 站 `codes/omni_mini/`**、**10 套云端/单卡配方 `codes/recipes/`**、**18 套 `< 120` 行微玩具**（`toy01`–`toy18`）、**5 座零 GPU 实战营**（`workshops/01..05/`，28 项冒烟测试：`6+5+5+6+6`）、**926 项非循环数值校验 + 40 核 155 项迁移探针 + 1,082 项单元测试**、**18 枚离线浏览器 HTML**（14 枚活跃工具：6 综合实验室 + 8 微仿真器，加 4 枚融合重定向壳 `sim02/14/18/19`）、`scripts/omni_lab.py` **8 顶层子命令**、**278 个锁定开源仓库**（210 默认启用 / 68 隔离）、**269 项有效语料与基准**（144 语料 + 125 有效基准 + `B46` 撤稿墓碑）、**898 条核验 arXiv 白名单**、**20 组（25 文件）HF Config 标本**、**21 类标注标本**（`SPEC-01`–`SPEC-21`）、**7 项法规**、**27 条 API 生命周期公告**、**29 条四层许可审计**，以及 **18 册正式 PDF/UA-1**，实测总计 `3,829 页 / 178.03 MiB`（9 卷中 `1,839 页 / 96.72 MiB` + 9 卷英 `1,990 页 / 81.31 MiB`），经 GitHub Releases 分发并由 `dist/PDF_MANIFEST.json` 与 `scripts/download_pdfs.py` 按需校验下载。

每章正文均同时交付四项内容：准确的定义与物理/信息论直觉（零先用后定义）；不跳关键步骤的完整推导；可纸笔复算并配有纯 NumPy 零 GPU 代码的数字算例；明确的适用前提、一句话可证伪失效边界与工程选型依据。

### 1.2 源文件与生成物分类表

修改前先判断文件属于**权威源文件**还是**衍生生成物**。生成物出现问题时，必须修改对应源文件或构建脚本并重新生成，不得直接手改 PNG、WAV、Opus、HTML 或 PDF。

| 资产类别 | 权威路径与产物 | 作用 | 修改与核验规则 |
|---|---|---|---|
| **全书清单与计数 SSOT** | `scripts/book_manifest.json`、`schema/counts_ssot.json`、`schema/datasets_benchmarks_ssot.json`、`schema/exercise_registry_v3.json`、`schema/arxiv_verified_allowlist.json` | 章节、九卷、手册、交互工具、24 项禁用 arXiv ID（21 manifest + 3 历史误引永久黑名单）、6 项退役简称、全局计数与语料/习题注册单一权威源 | 增删资产后同步更新清单并通过 `sync_counts_ssot.py --check` 与 `sync_ssot_artifacts.py --check` |
| **正文、题解与大题源** | `chapters/*.md`、`chapters_en/*.md`、`exercises/*.md`、`exercises_en/*.md` | 44 + 44 篇主文、38 + 38 册独立纯题解（420 题）与 16 + 16 道系统设计大题 `capstones.md` | 核对跨章链接、90 个互斥公式命名空间与中英 `1:1` 同序；参与 PDF 编译的正文不得硬编码当前 PDF 精确页数 |
| **纯 NumPy 内核、微玩具、实战营与配方** | `codes/kernels/`、`codes/omni_mini/`、`codes/chapters/`、`codes/toys/`、`workshops/01..05/`、`codes/recipes/`、`scripts/omni_lab.py` | 40 套 v3 独立核、6 站 `omni_mini`、23 包 58 个既有 `core/*.py` 零修改兼容、18 套微玩具、5 座零 GPU 实战营（28 项冒烟）、10 套 GPU/实机配方与 `omni_lab.py` 8 子命令 | `pyproject.toml` 核心仅依赖 `numpy>=1.26`（Python `>=3.10`），出版包在 `.[publish]`；GPU/麦脚本严格隔离在 `codes/recipes/`，不污染 `workshops/`；测试期望锚定独立真值 |
| **音频与真声基准资产** | `assets/audio/v2/MANIFEST_V2.json`、`assets/audio/audio_peaks.json`、`assets/audio/real_voice/`、`codes/chapters/*/audio/`、`assets/audio/real_bench/MANIFEST_REAL.json` | 162 段随仓 WAV（含 Audio Pack v2）+ 120 段真实基准 Opus（20 共享增益组）及波形峰值索引 | 同组共用显式导出增益，禁止逐文件峰值归一化；HTML `<audio>` 禁用自动播放并提示调低音量；须通过 `audit_audio_v2.py` 与 `audit_audio_real_bench.py` |
| **源码手册、标本、生态与证据锁** | `codes/chapters/ch00/research{,_en}/`、`codes/chapters/ch00/SOURCES.lock.json`、`assets/configs/specimens/`、`assets/annotations/specimens/`、`ecosystem/`、`docs/extensions/`、`reports/` | `HB-00`–`HB-07`、278 仓四层许可锁表、20 组 25 文件 HF Config 标本、21 类标注标本、4 篇生态看板、1 篇网站延伸页与 `reports/` 21 文件锁 | 仅记录一手官方源与四层许可；商业价格与生命周期隔离在 Layer-4 与日期快照；`reports/` 严格锁定 21 份文件，不得增删或写入过程评审 Markdown |
| **绘图脚本、双语插图与论文原图** | `scripts/make_quant_part{1,2}.py`、`scripts/concept_part{1..5}.py`、`scripts/make_figures_en.py`、`scripts/svg_kit/`、`scripts/make_svgs_en.py`、`figures/`、`figures_en/`、`figures/papers/MANIFEST.json` | 145 对双语 SVG（98 教学 + 47 架构）、169 对自绘编号 PNG（配 99 份定量 JSON）与 87 张一手论文原图（54 Tier-1 + 33 Tier-2） | 统一经 `quant_style.save_figure_png` 嵌入校验摘要；连续热力图保持 24-bit `RGB` 防色带；论文原图须通过 `audit_paper_figures.py --strict` 许可与来源审计 |
| **离线浏览器交互工具** | `assets/readme/lab/lab01..06_*.html`、`sim*.html`、`export-labs.mjs`、`check-labs-browser.mjs` | 18 枚离线浏览器 HTML：14 枚活跃交互工具（6 综合实验室 + 8 微仿真器）+ 4 枚融合重定向壳（`sim02/14/18/19`） | 每套活跃工具须配反例开关与共享增益合成，经 `export-labs.mjs` 与 `check-labs-browser.mjs` 验通；英文链接务必带 `?lang=en` |
| **构建脚本、守卫与门禁** | `scripts/build_{site,pdf}{,_en}.py`、`scripts/stage_pages.py`、`scripts/download_pdfs.py`、`scripts/run_portable_ci.py`、`scripts/style_lint.py`、`scripts/prose_lint_en.py`、`scripts/quality_check{,_en}.py`、`scripts/verify_arxiv_ids.py`、`scripts/sync_counts_ssot.py`、`scripts/audit_arithmetic_consistency.py`、`scripts/audit_paper_figures.py`、`scripts/audit_audio_real_bench.py` | 双语离线课程站、四大工作台、全站 9 档页面内容整体缩放（`70%～150%`、`Alt+-/=/0`、`localStorage.omni_content_zoom` 跨页记忆、便携首页同步与打印复位）、九卷 PDF/UA-1 构建与 S2/S3 `release-manifest` 分发、六大零幻觉守卫（`N-01`–`N-06`）与 3 档 CI Profile | `scripts/vendor/mathjax-3.2.2/` 保持原字节；`quality_check{,_en}.py` 默认启用 `--strict-deep-links`，`prose_lint_en.py` 默认启用 `--strict-fragments`；PDF 分卷须通过 `PDF_MANIFEST.json` 与各卷容量/CTM 门禁 |
| **工作区任务技能** | [`omni-figure-pipeline`](.agents/skills/omni-figure-pipeline/SKILL.md)、[`omni-chapter-evidence-sync`](.agents/skills/omni-chapter-evidence-sync/SKILL.md)、[`omni-release-and-ci`](.agents/skills/omni-release-and-ci/SKILL.md)、[`omni-audio-lab-authoring`](.agents/skills/omni-audio-lab-authoring/SKILL.md)、[`omni-exercises-and-kernels`](.agents/skills/omni-exercises-and-kernels/SKILL.md)、[`omni-upstream-and-benchmarks`](.agents/skills/omni-upstream-and-benchmarks/SKILL.md) | 6 套标准化工作流技能，覆盖制图审计、章节证据同步、发布 CI 门禁、音频与浏览器实验室、零 GPU 内核习题及上游锁表核验 | 涉及对应流程前先读对应 `SKILL.md`；变更脚本接口时同步更新技能说明 |
| **衍生编译产物** | `site/**`、`site_en/**`、`assets/readme/course-intro{,-en}.html`、`dist/PDF_MANIFEST.json`、18 册正式 PDF/UA-1 | 静态站、便携首页与 GitHub Releases 发布的九卷中英 PDF | 禁止手改生成物；`combined*.html` 不入 Git；18 册正式 PDF 经 GitHub Releases 分发，由 `dist/PDF_MANIFEST.json` 锚定 SHA-256 与元信息 |

### 1.3 高频构建、守卫与 S2/S3 发布核验命令

所有命令均在仓库根目录使用 `.venv` 执行：

```bash
# 1. 一键体检、微玩具、5 座实战营（28 项冒烟）与单元测试
.venv/bin/python scripts/omni_lab.py doctor
.venv/bin/python scripts/omni_lab.py toy 01
.venv/bin/python scripts/omni_lab.py workshop smoke
.venv/bin/python -m unittest discover -s tests -v

# 2. 六大零幻觉守卫（N-01..N-06）
.venv/bin/python scripts/verify_arxiv_ids.py --check                # N-01: arXiv 白名单与黑名单
.venv/bin/python scripts/sync_counts_ssot.py --check                # N-02: 全局计数、语料/习题注册与 reports/ 21 文件锁
.venv/bin/python scripts/audit_arithmetic_consistency.py --strict   # N-03: 算术与计数闭合审计
.venv/bin/python scripts/audit_paper_figures.py --strict            # N-04: 87 张一手论文原图合规审计
.venv/bin/python scripts/audit_audio_real_bench.py                  # N-05: 120 段真实基准 Opus 审计
.venv/bin/python scripts/download_pdfs.py --check-manifest          # N-06: PDF_MANIFEST.json 校验与完整性检查

# 3. 三档 CI Profile（zh-dev / ci-headless / full-release；另支持 auto）
.venv/bin/python scripts/run_portable_ci.py --profile zh-dev
.venv/bin/python scripts/run_portable_ci.py --profile ci-headless
.venv/bin/python scripts/run_portable_ci.py --profile full-release

# 4. 站点、便携首页与 S2/S3 release-manifest PDF 分发校验
.venv/bin/python scripts/build_site.py && .venv/bin/python scripts/build_site_en.py
.venv/bin/python scripts/course_home/export_portable.py --check
.venv/bin/python scripts/course_home_en/export_portable.py --check
# 本地九卷独立并行构建（--fast 仅限草稿，正式发布禁传）
.venv/bin/python scripts/build_pdf.py --volume all --build-date 2026-12-25 &
.venv/bin/python scripts/build_pdf_en.py --volume all --build-date 2026-12-25 &
wait
# S2/S3 release-manifest 远端验收与按需下载
.venv/bin/python scripts/quality_check.py --pdf-mode release-manifest
.venv/bin/python scripts/quality_check_en.py --pdf-mode release-manifest
.venv/bin/python scripts/download_pdfs.py --verify-remote --lang both
```

## 2. 规则优先级、单源归属与变更边界

### 2.1 三项不可妥协硬约束

- **遵守系统安全与数据完整边界**：不执行越权或破坏性操作，不覆写用户已有改动或破坏 Git 历史。
- **遵守任务范围与事实诚实边界**：不为填表或顺畅叙事编造事实、公式、基准分、页数、URL 或 arXiv 编号；未公开超参明确标注边界。
- **保证事实与引用准确**：每篇引用须对应核验通过的一手来源并登记于 `schema/arxiv_verified_allowlist.json`；不得写入 [`scripts/book_manifest.json`](scripts/book_manifest.json) 与 `scripts/verify_arxiv_ids.py` 登记的 **24 项禁用 arXiv ID（21 manifest + 3 历史误引永久黑名单）** 或 **6 项退役非规范简称**，完整治理总账见 `docs/maintainers/denylist-and-governance.md` 与 `HB-06`。

满足上述硬约束后，质量权衡按严格顺位：**① 原始来源可靠与结果可复现 → ② 读者可理解与自然教学叙事 → ③ 跨章一致与生成物同步 → ④ 版式与局部润色**。

### 2.2 单一事实来源（SSOT）与四层半衰期归口

- **模型、算法与专题唯一归口（v3.0 44 章编号）**：声学物理与时钟漂移归 `Ch02`，前端降噪/AEC/KWS/VAD 归 `Ch03`，连续编码器与八类 SSL 归 `Ch04–05`，流式/旗舰 ASR、强制对齐与说话人分离归 `Ch06–09`，通用音频/副语言归 `Ch10–11`，TMRoPE/混合注意力与全模态 Thinker 主干归 `Ch12–14`，声学推理与 AudioSAE/SARSteer 可解释性归 `Ch15–16`，可插拔流式语音输出与 Codec 归 `Ch17`，全双工 16 步与四大全双工架构归 `Ch18–20`，Voice Agent 工程归 `Ch21`，流式 Serving 与异构量化归 `Ch22`，双轨数据清洗/预训练/SFT 归 `Ch23–24`，在线音频 RL 六大优化器与 Thinker 四大战场唯一归 `Ch25–26`（其余章节不抢先推导 RL 公式），安全护栏/局部伪造定位/水印与 7 法规归 `Ch27–28`，144 语料/21 标注标本/四红线与 125 基准归 `Ch29–34` 与 `HB-06`，声学生成/音乐分离/空间具身归选修卷 `Ch35–37`，源码与实战落点归 `Vol.8`（`HB-00`–`HB-07` 与 `workshops/01..05/`），商业报价、API 生命周期与季度选型隔离在 Layer-4 `ecosystem/`。
- **零先用后定义（Zero-PUBD）**：正文中首次引入评测指标须给出简洁操作定义并指向 `Ch31`；不得将附录 C 关卡 3 高阶证明倒灌进 `Vol.0` 导引卷。
- **无占位符发布**：发布版 Markdown、HTML 与 PDF 不得残留未完成占位标记、退役旧 `.md` 链接或空白锚点。

## 3. 四条音频评测红线与八要素性能口径

凡正文或表格给出定量指标，须齐备八要素——数据集与划分、声学条件、算法与因果/前瞻配置、指标定义与优劣方向、同条件基线、统计聚合与种子、算力与延迟语境、一手出处——并遵守四条音频评测红线：

1. **禁止跨听测面板直接比较绝对 MOS 分**（仅限同组盲听、CMOS、MUSHRA 或置信区间对比）；
2. **代理指标（UTMOS、FAD、Whisper/Audio-LLM 裁判）绝不等同于真人盲听**（同时区分 `SIM-o` 与 `SIM-r` 及文本归一化陷阱）；
3. **严格区分 `streaming`、`strictly causal` 与实测实时**（明确前瞻帧数、硬件 SKU、并发路数与按**新增帧移时长**归一化之 `RTF`）；
4. **伪影探针强制核查**（降噪、量化与低码率编解码均须同步检查副语言、声调与高频擦音畸变）。

## 4. 深度数学五步法、全局符号（`N1–N9`）、90 命名空间与文风宪章

- **五步展开协议**：① 物理/信息论直觉（中文 $\le 120$ 字 / 英文 $\le 75$ 词，零未定义符号）→ ② 1D/2D 极小手算玩具例 → ③ 零跳步 `aligned` 推导与退化极限自检 → ④ 配套图示导读 → ⑤ 一句话可证伪失效边界。
- **全局符号基准 `N1–N9`**（详见附录 A `chapters/38_appendix-symbols-math.md`）：
  - `N1`：波形采样 $n$（$f_s$），STFT $[k,\ell]$，离散 token 步 $t$（$f_r$），码本层 $q\in\{1,\dots,Q\}$，文本索引 $i$，RNN-T 标签 $u$；
  - `N2`：连续流时间 $\tau\in[0,1]$（两端 $\tau_{\mathrm{src}},\tau_{\mathrm{dst}}$），延迟偏移 $\Delta$；
  - `N3`：向量 $\mathbf{h}_t$、矩阵 $\mathbf{W}$、梅尔谱 $\mathbf{M}_{\mathrm{mel}}$、二值掩码 $\mathbf{m}_{\mathrm{bin}}$、码本 $\mathbf{e}_{q,k}$；
  - `N4`：双流上标 $^{(\mathrm{usr})}, ^{(\mathrm{sys})}$，双系统上标 $^{\mathrm{think}}, ^{\mathrm{talk}}$；
  - `N5`：引导强度 $w_{\mathrm{cfg}}$，温度 $T_{\mathrm{temp}}, T_g$，策略 $\pi_\theta$，组相对优势 $\hat{A}_j$；
  - `N6`：基频 $f_0$，FOA 压力 $W_{\mathrm{FOA}}$，判别器 $\mathcal{D}_\phi$ vs WER 删除数 $N_D$；
  - `N7`：十进制 `bps/kbps`，二进制 `MiB/GiB`，`RTF` 按帧移归一化；
  - `N8`：`\mathrm{j}`、`^\top`、`^H`、`\mathbb{E}[\cdot]`，仅用 `$`/`$$`，公式内不得混入中文标点；
  - `N9`：跨仓张量轴序统一在附录 A 对照 11 旗舰模型（如 `(B,T,Q)` vs `(B,Q,T)`）。
- **90 个严格互斥公式前缀命名空间**（详见附录 A `§A.5`）：`Vol.0` 4 篇使用 `0-k` 与 `0a-k`～`0c-k`；`Vol.1`–`Vol.6` 37 章使用 `1-k`～`37-k`（禁前导零）；`Vol.7` 3 篇附录使用 `A-k`、`B-k`、`C-k`；`Vol.7` 38 册独立题解使用 `S1-k`～`S38-k`；`Vol.8` 8 篇研究手册使用 `H0-k`～`H7-k`。合计 `4 + 37 + 3 + 38 + 8 = 90` 个互斥前缀集合，中英 `1:1` 同序。
- **文风与四层分流**：正文平实克制，称“本书/本教程”；中文范围用全角“～”，小数带前导零；段落建议中文 200～520 字（软告警 `> 580` 字，硬上限 `1,200` 字）、英文 60～155 词（软告警 `> 175` 词，单句段软告警 `> 110` 词，硬上限 `360` 词），括号补充软告警 `> 120` 字（硬上限 `360` 字），文献堆砌按软告警 `survey_wall` 与硬阻断 `citation_dump_wall` 分层拦截；杜绝嵌套括号、跳步速通词、严厉训斥与防御式免责刷屏；不把 Layer 2（SDK 样板与多卡命令）、Layer 3（SHA 与内部审计号）和 Layer 4（易变商业价目）倒灌进 Layer 1 正文。

## 5. 双重许可、`reports/` 文件锁与多轮对抗收敛

- **双重许可**：原创代码、脚本与测试采用 **MIT 许可证**（[`LICENSE`](LICENSE)）；原创正文、研究手册与教学插图采用 **CC BY-NC-SA 4.0**（[`LICENSE-DOCS`](LICENSE-DOCS)）；第三方组件（本地 `scripts/vendor/mathjax-3.2.2/`）、随仓真实音频（`assets/audio/real_voice/` 与 `assets/audio/real_bench/`）、一手论文原图（`figures/papers/`）及 `_downloads/` 严格保留原许可，不重新许可，完整声明见 [`THIRD_PARTY.md`](THIRD_PARTY.md)。
- **`reports/` 21 文件硬锁**：`reports/` 目录仅保留 13 份核心证据台账与 8 份守恒基线 JSON，合计恰好 21 个文件，由 Guard `N-02` 强制守卫。
- **多轮对抗收敛**：多模块或全书级改稿与盲审默认按 **8 路并行独立子代理**（文件写入范围严格互斥）拆解派发；大规模修改完成后另派全新只读盲审子代理独立交叉复核，按严重度闭环修复直至连续一轮收敛至 **`0 P0 / 0 P1`**（重大版本终审清零全部可操作 **`P2`**），并全绿通过 6 大守卫（`N-01`–`N-06`）、`style_lint.py --strict`、`style_lint.py --strict --en`、`prose_lint_en.py --strict`、`quality_check.py`、`quality_check_en.py`、`run_portable_ci.py` 及独立命令 `omni_lab.py workshop smoke`。
