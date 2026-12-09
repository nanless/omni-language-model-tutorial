# 《全模态与语音语言模型教程》超级详细改进规划（三轮收敛主编终审版）

- **审查对象**：`omni-language-model-tutorial` 中英双语开源教材全仓（`chapters/`、`chapters_en/`、`codes/`、`scripts/`、`figures/`、`figures_en/`、`assets/`、`reports/`、`tests/`）
- **基准提交（Git HEAD）**：`8028379`（*Fix fact errors across 13 chapters; add parallel/fast PDF builds*）
- **教材信息截止锚点**：`2026-12-08`（审查收敛日期：`2026-12-09`）
- **规划定位**：经主编统筹 + 6 路并行分章子代理三轮全量逐行阅读、一手文献（arXiv / 官方文档 / 上游锁定源码）交叉核验及逆向挑刺自查后正式收敛的**可执行工程施工蓝图**。

## 目录结构

1. [第一部分：总纲、版本基准与核心编辑准则](#part-1)
   - 1.1 仓库 `HEAD 8028379` 实测基线数据总表
   - 1.2 四大核心编辑与教学准则
   - 1.3 三轮迭代审查收敛轨迹与净问题分布
2. [第二部分：跨资产污染拓扑、单一事实源治理与首日开箱闭环](#part-2)
   - 2.1 跨资产同源错误扩散拓扑诊断（为何修主章仍漏手册与图表）
   - 2.2 权威快照 `reports/snapshots/2026-12.json` 单一事实源绑定设计
   - 2.3 初学者第 1 天开箱即跑闭环修复方案
3. [第三部分：全量问题逐条修复施工单（19 项 P0 + 11 项 P1 + 6 项 P2）](#part-3)
   - 3.1 `P0` 阻断级事实、数学、API 契约、仿真与法规硬伤（`P0-01` ～ `P0-19`）
   - 3.2 `P1` 系统级结构、教学、图表、跨表一致性与门禁问题（`P1-01` ～ `P1-11`）
   - 3.3 `P2` 细节打磨、文献补引与体验增强项（`P2-01` ～ `P2-06`）
4. [第四部分：课程结构大改 —— 章级重排精确迁移账本（方案 A：保持 25 章）](#part-4)
   - 4.1 旧 25 章 → 新 25 章完整映射与体量演进表
   - 4.2 三大结构手术细则（第 0 章瘦身 60%、消除 `10a` 理顺生命周期、`§18.1` 前移融入第 3/5 章）
   - 4.3 公式 `\tag`、练习锚点、`book_manifest`、代码目录与全仓交叉引用精确迁移账本
   - 4.4 跨章 25%–35% 重复推导裁剪边界表
5. [第五部分：初学者 A/B/C 分档章节改造清单、朴实文风、符号铁律 N1–N9 与双语对齐](#part-5)
   - 5.1 全书 25 章 + 8 篇手册 + 6 座实验室 A/B/C 分档卡点破障表
   - 5.2 朴实平和文风治理：清除 60 处机械 `#### 第一步…第五步` 与提示词套话定位表
   - 5.3 全局符号铁律 `N1–N9` 跨章冲突细目与自动化 Lint 规则
   - 5.4 中英双语深度等价对齐修补清单
6. [第六部分：全书图表逐图审查与重构清单（158 张 PNG + 6 张 SVG + 6 座实验室）](#part-6)
   - 6.1 图表视觉重构四条铁律
   - 6.2 首页 6 张 SVG + 全书 `fig00`～`fig154`（含 `57b/80b/82b`）逐图问题与更简单替代画法全表
   - 6.3 6 座离线浏览器交互实验室（`Lab 1`～`Lab 6`）物理核与视觉对齐清单
7. [第七部分：工程门禁动态化、PDF 压缩至 30–35 MiB、CI 解绑与 339 道练习去重整改](#part-7)
   - 7.1 `quality_check` 与回归单测去硬编码动态契约化改法
   - 7.2 双语 PDF 从 `49.51 MiB` 压回 `30–35 MiB` 安全区的三步工程方案
   - 7.3 339 道练习去重改造准则、附录习题再平衡与 20 道完整重算样板
   - 7.4 单元测试与图表预言机（`_oracle_fig*`）反“自产自验”改造
8. [第八部分：分波次实施计划（W0–W4）、工时估算、风险与回滚点及终验清单](#part-8)
   - 8.1 五波次（`W0`～`W4`）施工计划与人日工时估算
   - 8.2 核心工程风险矩阵与原子回滚检查点
   - 8.3 终验发布十二项硬性验收标准（Definition of Done）

<a id="part-1"></a>

## 第一部分：总纲、版本基准与核心编辑准则

### 1.1 仓库 `HEAD 8028379` 实测基线数据总表

以下所有基线指标均由只读审计脚本在 `HEAD 8028379` 磁盘真实文件上直接清点，作为后续 `W0`～`W4` 施工与终验的精确参照系：

| 资产维度 | 中文版实测值 | 英文版实测值 | 门禁 / 磁盘现状诊断 |
| :--- | :--- | :--- | :--- |
| 主教材章节（`chapters*/*.md`） | `25` 篇（`28,618` 行 / `505,874` 汉字 / `3.00 MiB`） | `25` 篇（`28,348` 行 / `396,850` 词 / `2.94 MiB`） | `book_manifest.json:21-22` 软上限 `235 KiB`、硬上限 `250 KiB`；最大章 `00_math-foundations.md` 达 `166.4 KiB`（`1,575` 行），`11_sft-preference...` 达 `1,619` 行。 |
| 第二层研究手册（`HB-00`～`HB-07`） | `8` 篇（`4,682` 行 / `50,297` 汉字 / `426.9 KiB`） | `8` 篇（`4,711` 行 / `53,006` 词 / `426.0 KiB`） | `language_bars.py` 校验 `82` 份双语导航文档；`HB-02/04/05/06/07` 存在与主章失步的残余事实错误与偏移行号。 |
| 编号公式（`\tag{...}`） | `559` 个（`00_ov` 与 `00a` 为 `0`，`21` 章占 `60`） | `559` 个 | 被 `quality_check.py:63`、`quality_check_en.py:52` 与 `test_publication_regressions.py:339-340` 硬编码 `== 559` 锁死。 |
| 课后练习锚点（`<a id="eXX-YY">`） | `339` 道（分布在 22 章；`10a` 仅 `8` 道，`21` 章 `0` 道） | `339` 道 | 逾 65% 基础/进阶题直接复算正文已印答案或三章连环重题；同样被多处门禁硬编码 `== 339` 锁死。 |
| 图表与数值报告（`figures*/`） | `158` 张 PNG（`25.94 MiB`）+ `3` 张首页 SVG | `158` 张 PNG + `3` 张首页 SVG | `91` 张 160-DPI 24-bit RGB 定量图（配 `91` 份 JSON 报告、`600` 条路径、`41` 个预言机）+ `67` 张 256 色概念图。 |
| 试听音频与交互实验室 | `112` 段合成 WAV（站点 `153` 处 `<audio>`） | 同源共享 + `6` 座双语离线 HTML 实验室 | `Lab 2` 沿用旧 `40 ms` 规格，`Lab 3` 暗乘 `0.24` 阻尼致 `w=1` 报错，`Lab 6` 编造 `INT8` 点且与图 63 反号。 |
| 纯 NumPy 内核与 CLI 套件 | 磁盘物理文件 `56` 个 `core/*.py` + `23` 套 CLI | 双语输出（`--lang zh/en`） | `README.md:36` 与 `00_overview.md:347` 写“36 个纯 NumPy 内核”（36 个顶层门面拆为 56 个源码文件，口径未对齐）。 |
| 上游锁表与文献引用 | `247` 个锁定 40-hex SHA 仓库、`841` 个独立 arXiv ID | 同左 | 漏锁第 15 章 4 个离散扩散核心开源仓；根目录缺失 `THIRD_PARTY.md`；`21` 个禁用幻觉 ID 黑名单生效正常。 |
| 静态站点、PDF 与测试门禁 | `site/` `33` 页；`dist/omni-lm-tutorial.pdf` **`49.51 MiB`** | `site_en/` `33` 页；EN PDF **`45.57 MiB`** | 中文 PDF 距 `50.00 MiB` 红线仅剩 `0.49 MiB`（`99.02%`），图像流占 `27.02 MiB`；`dist/draft-*.pdf` 残留 `242.6 MiB`；`28` 个测试文件含 `341` 个用例。 |

### 1.2 四大核心编辑与教学准则

1. **事实与引文零容忍铁律**：凡引用论文架构、基准分数、商业 API 契约、硬件峰值算力、开源许可证与法律法规，必须 1:1 对齐一手原始出处（区分开源权重与闭源 API 变体、区分 `v1` 与 `v2` 修订版、区分法定最低义务与自愿行业准则）；无一手实测支撑的教学估算必须在正文与图题显式标注“机理仿真 / 受控教学示意”，严禁挂真实商业/开源模型名伪装成实测榜单。
2. **初学者零抢跑（Zero-PUBD）与按需即时教学**：任何缩写（如 `MTP`、`TMRoPE`、`NOLA`）、跨帧错位机制（如对角 `Delay Pattern`）及高阶偏微分方程（如流匹配连续性方程），严禁在未建立物理动机前提前抛出；基础章只讲全书通用的最小公共底座，专有数学工具一律下沉至对应机制首次登场的章节即时推导。
3. **文风朴实平和、去提示词脚手架**：教材叙述应像经验丰富的同行面对面把来龙去脉讲透，彻底清除外露的写作提示词标签（如全书 60 处 `#### 第一步：物理直觉` ～ `#### 第五步：失效边界` 机械刷屏，以及反复出现的“撞上的第 X 堵墙”“一句话可证伪”口号腔），用自然过渡句和贴切语义小标题承载教学五步逻辑。
4. **图表极简达意、练习真正迁移**：能用单面板几何对齐、双时间轴或哑铃落差一眼讲清的 insight，绝不堆砌六框流程图字墙；正文用一组经典参数示范手算后，课后练习必须切换至另一款真实模型配置、采样率或异常失效边界，杜绝“往上滚两屏照抄原表数字”。

### 1.3 三轮迭代审查收敛轨迹与净问题分布

- **第 1 轮（顶层架构抽检 + 6 路分章并行派发）**：确立全仓实测基线，揪出 `Qwen3-ASR-1.7B` 三套冲突 RTFx、Gemini Live `NON_BLOCKING` API 契约失实、`gpt-live-1.1` 漏算后端 LLM 账单与 `fig52` 同图异口径、`fig57b` 波形 REINFORCE“声码器反传”原理错误、`fig70(a)` 极坐标镜像反置等首批 10 项核心问题。
- **第 2 轮（6 路子代理全量收割 + `HEAD 8028379` 逐行校准 + 164 图全覆盖）**：修正第 1 轮偏移行号，完成 25 章初学者 `A/B/C` 评级与 158 PNG + 6 SVG 逐图替代设计，新增锁定 `Qwen3-Omni` 三大旧规格张冠李戴、`fig24` 闭源分数错贴开源权重、`Lab 3` `0.24` 暗箱缩放、`DuplexChat` 野生播客版权误导、加州 `AB 853` / `EBU R37` 法规标准错配、附录 B 图 141 六层错位、附录 C 2-bit 量化分母不等价等硬伤。
- **第 3 轮（逆向自查挑刺 + 剩余实验室/手册兜底 + 迁移账本量化 → 收敛）**：剔除 1 处已被 `8028379` 修妥的子项（`av_sync_sam_audio.py`），合并 5 处跨轮同源条目，查获 `HB-06 / HB-07` 手册层 6 处漏网同源残余副本，完成 `N1–N9` 九条符号冲突细目、20 道练习重算样板与 25 章结构重排影响面精确清点，确认**零新增独立机理类 `P0/P1`**，正式达到收敛标准。
- **去重合并后净施工总账**：**`19` 项 `P0`（阻断发布硬伤）** + **`11` 项 `P1`（高价值结构/教学/图表/门禁整改）** + **`6` 项 `P2`（规范化打磨与文献补强）** = **共 `36` 项具名整改工单**。

<a id="part-2"></a>

## 第二部分：跨资产污染拓扑、单一事实源治理与首日开箱闭环

### 2.1 跨资产同源错误扩散拓扑诊断

三轮审查暴露出一个关键工程规律：**同一处事实偏差平均在仓内 4～7 类异构资产中同时留有硬编码副本**。这也是提交 `8028379` 修了 13 章正文后，仍在配图、手册与交互实验室中留下大量“图文脑裂”的根本原因：

1. **链路 A（榜单快照 → 绘图脚本二次硬编码 → 多章正文表格 → 研究手册）**：例如 `Qwen3-Omni-30B-A3B-Thinking` 误填闭源 `Flash` 分数 `(77.6, 89.5)`，同时存在于 `reports/snapshots/2026-12.json:1508-1516`、`scripts/make_quant_part1.py:2300, 3414`（生成 `fig24`、`fig36`）、`scripts/make_quant_part2.py:2742`（生成 `fig67b`）、`chapters/04:637` 与 `chapters/13:390`。绘图脚本并未 `import` 读取 `2026-12.json`，而是把浮点数手抄了一遍。
2. **链路 B（主章修订 → `HB-01..07` 第二层手册孤岛遗漏）**：主章修复 `Step-Audio-R1.5`、`SAM Audio` 或 `DuplexChat` 时，常遗漏 `codes/chapters/ch00/research/02_*.md`、`03_*.md`、`06_*.md`、`07_*.md` 及其 `research_en/` 镜像文件。
3. **链路 C（纯 NumPy 核心库 → 浏览器实验室手写 JS 副本失步）**：例如 `ch06/core/ot_cfm_sway.py` 用精确无阻尼 CFG 公式，而 `lab03_flow_matching_ode.html:329` 在 JS 里私自写了 `1.0 + 0.24 * (w - 1.0)`；`fig63(a)` 画 4-bit `ΔchrF = -0.65`，而 `lab06_quantization_vram_spatial.html:1393` 硬编码为 `+1.15`。

### 2.2 权威快照 `reports/snapshots/2026-12.json` 单一事实源绑定设计

- **改造目标**：彻底消灭绘图脚本与手册中的二次手抄模型指标与价格常数。
- **具体实施**：
  1. 在 `reports/snapshots/2026-12.json` 中为每条模型记录强制区分 `"variant_open_weights": true/false`、`"benchmark_version"`（如 `"open_asr_8set"` vs `"open_asr_v1.18_9set_urgent24"`）与 `"primary_source_url"`。
  2. 新增轻量读取辅助模块 `scripts/snapshot_loader.py`，令 `scripts/make_quant_part1.py`（`fig13, 16, 23, 24, 27, 33, 36`）与 `scripts/make_quant_part2.py`（`fig49, 52, 63, 64, 67`）全部通过键值查询从 `2026-12.json` 拉取坐标点，禁止在绘图脚本内硬编码榜单浮点数。
  3. 扩展 `tests/test_publication_regressions.py` 中的 `verify_prose_claims` 扫描范围，把 `codes/chapters/ch00/research/*.md`、`research_en/*.md` 与 `assets/readme/lab/*.html` 全部纳入数值一致性回归扫描。

### 2.3 初学者第 1 天开箱即跑闭环修复方案

- **现状断链点**：`chapters/00_overview.md:374` 要求读者第 2 天执行 `first_omni_lab.py --save-wav`，但仓库内无此文件（仅有 `codes/chapters/ch00/quickstart_demo.py`，而 `chapters/00a_quickstart.md:122` 需读者手工新建复制 150 行代码）；同时根目录无 `pyproject.toml` 或 `requirements.txt`，读者在无预置 `.venv` 的新机器上直接敲全书统一的 `.venv/bin/python -m ...` 会立即报错失败。
- **三步闭环修复**：
  1. 在仓库根目录新增标准 `pyproject.toml`（声明核心零 GPU 依赖仅 `numpy>=1.26`，可选构建/测试依赖 `[project.optional-dependencies] dev = ["matplotlib>=3.8", "pillow>=10.0", "pypdf>=4.0"]`）与极简 `requirements.txt`（仅一行 `numpy>=1.26`），确保 `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt` 在任何笔记本上 15 秒内 100% 成功。
  2. 新增实体入口脚本 `codes/chapters/ch00/first_omni_lab.py`（与修正 `P0-02` 后的 `00a_quickstart.md` 代码逐行同源，支持 `python3 -m codes.chapters.ch00.first_omni_lab --save-wav` 直接运行并在终端打印 WAV 输出路径与单帧缓冲延迟）。
  3. 在 `README.md`、`README_EN.md`、`00_overview.md:374` 与 `00a_quickstart.md` 统一给出三条零歧义复制即跑命令（建环境 → 跑首日实验生成四元音 WAV → 双击打开离线 `Lab 1`）。

<a id="part-3"></a>

## 第三部分：全量问题逐条修复施工单（19 项 P0 + 11 项 P1 + 6 项 P2）

每一条均严格按 **编号、等级、文件:行号（对齐 `HEAD 8028379`）、原文摘录、一手来源、具体改法、验收标准** 七要素列出，工程师可直接按单逐项销账。

### 3.1 `P0` 阻断级硬伤（共 19 项，必须在 `W1` 波次 100% 清零）

#### `P0-01` · `Qwen3-ASR-1.7B` 吞吐指标张冠李戴且同章三套数字（`2000× / 836× / 320×`）自相矛盾，图 67 漏绘榜首
- **等级**：`P0`
- **文件:行号**：
  - `chapters/13_evaluation-benchmarks-selection.md:333, 442, 541, 1107`（及 `chapters_en/13_*:339, 448, 547, 1114`）
  - `scripts/make_quant_part2.py:2702`（生成 `figures/fig67_ch13_sota_pareto_2026_12.png` 及英文图）
  - `codes/chapters/ch13/core/license_and_selection.py:486`；`codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md:40`
- **原文摘录**：
  - `chapters/13:333`：`| **Qwen3-ASR-1.7B**（AuT+LLM） | **5.59** | 6.15 | 9.93 | 836（0.6B 2,000×） |`
  - `chapters/13:442`：`红点线标出精度冠军 Qwen3-ASR-1.7B（5.59%, 2000×）`（同见 `make_quant_part2.py:2702`）
  - `chapters/13:541`：`| **Qwen3-ASR-1.7B** | 通过（本地 + Apache-2.0） | **5.59%** | 320× |`（同见 `:1107` 与 `license_and_selection.py:486` `"rtfx": 320.0`）
- **一手来源**：
  - [Qwen3-ASR Technical Report (arXiv:2601.21337v1)](https://arxiv.org/html/2601.21337v1) / [HF 论文页](https://huggingface.co/papers/2601.21337)：`2,000×` 是 **`Qwen3-ASR-0.6B` 在 128 并发下**的异步吞吐，绝非 `1.7B`；`320×` 在一手文献中**未核实**（若取同章 `:333` 的 H200 实测 `836×`，`Canary-Qwen-2.5B` `5.63%, 418.28×` 将被严格支配，暴露出 `320×` 是为维持 `E13-13` S4 三模型前沿而人为填低的数字）。
  - 2026 公开英文 ASR 榜单前沿：[Cohere Transcribe 2 (`4.97%` 平均 WER, Apache-2.0)](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)、[NVIDIA Nemotron 3.5 Transcribe (`4.71%`)](https://research.nvidia.com/labs/nemotron/NVIDIA-Nemotron-3.5-Transcribe/)、[MOSS-Audio-Tokenizer (arXiv:2602.10934)](https://arxiv.org/abs/2602.10934)（`fig67d` 漏绘的正文矩阵 3 因果榜首 `2.00 kbps, PESQ 3.41`）。
- **具体改法**：
  1. 在 `chapters/13:442, 541, 1107` 与 `license_and_selection.py:486` 中废除未核实的 `320×` 与张冠李戴的 `2000×`，统一使用 H200 同口径实测 `836×`（并如实更新 `E13-13` S4 标准答案：`Qwen3-ASR-1.7B` 在精度 `5.59%` 与速度 `836×` 上双维支配 `Canary-Qwen-2.5B 5.63%/418×`，帕累托前沿收敛为 `{Qwen3-ASR-1.7B, Parakeet-TDT-0.6B-v2}` 双模型，或将 `Cohere Transcribe 2` 纳入 9-Set 选型池）。
  2. 更新 `scripts/make_quant_part2.py:2690-2790` 重绘 `fig67`：`(a)` 改为 2026 9-Set（含 `URGENT24`）同口径散点，绘入 `Cohere Transcribe 2 (4.97%, 8718×)`、`Qwen3-ASR-1.7B (6.15%, 836×)`、`Parakeet-TDT v3 (6.95%, 14320×)`、`Granite 5.0 TurboCTC (7.41%, 21435×)`；`(d)` 补绘 `MOSS-Audio-Tokenizer (2.00 kbps, 3.41)`。
- **验收标准**：`rg "320×|5\.59%, 2000×" chapters chapters_en scripts codes` 返回 `0` 命中；`pytest tests/test_codes_ch13.py` 与 `portable_figure_report_checks.py` 全绿。

#### `P0-02` · 官方 API 契约失实：`gemini-3.8-live` 与默认 `gemini-4-live` 并不强制要求 `NON_BLOCKING` 工具调用
- **等级**：`P0`
- **文件:行号**：`chapters/10_voice-agent-engineering.md:382-385, 1369`（及 `chapters_en/10_*:384-387, 1372`）；`reports/snapshots/2026-12.json:53, 2687`；`codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md:322`
- **原文摘录**：`10:382`：`在 gemini-3.8-live 及扩展思考模式中，工具声明强制要求 behavior: NON_BLOCKING，工具返回时按业务紧迫度选三档调度：1. INTERRUPT…… 2. WHEN_IDLE…… 3. SILENT`；`2026-12.json:53`：`"NON_BLOCKING function calling mandatory (blocking raises API error)"`。
- **一手来源**：[Gemini 3.8 Live 官方文档](https://aistudio.google.com/docs/models/gemini-3.8-live)、[Google Cloud Gemini 3.8 Live 指南](https://docs.cloud.google.com/gemini/platform/models/guides/gemini-3-8-live) 与 [Gemini 3.8 Live Extended Thinking 文档](https://aistudio.google.com/docs/models/gemini-3.8-live-extended-thinking)：标准 `gemini-3.8-live` 与默认 `MINIMAL` 思考档 `gemini-4-live` 同时支持 `BLOCKING` 与 `NON_BLOCKING` 及三档调度；**仅在启用扩展思考模式**时才强制 `NON_BLOCKING`，且该扩展思考模式下**不支持** `INTERRUPT / WHEN_IDLE / SILENT` 调度。
- **具体改法**：在 `10:382-388` 用一张 2 行对照小表拆清“标准 Live 模式（支持同步/异步工具 + 三档返回调度）”与“扩展思考 Live 模式（强制 `NON_BLOCKING`，禁用三档调度，由模型自主择机播报）”；同步更新 `10:1369`、`2026-12.json:53, 2687` 与 `HB-06:322`（中英双版）。
- **验收标准**：`rg -i "Mandatory NON_BLOCKING" chapters chapters_en reports codes` 返回 `0` 命中；正文对两模式的约束描述与 Google AI Studio 文档逐项一致。

#### `P0-03` · 商业实时计费三处一手失真：`gpt-live-1.1` 漏算后端 LLM 账单与误用待机价、图 52 同图异口径、Gemini 低清视频高估 `+42.9%`
- **等级**：`P0`
- **文件:行号**：
  - `chapters/10_voice-agent-engineering.md:608-609, 618, 1181, 1197, 1210, 1226`（及 `chapters_en/10_*` 同节）
  - `scripts/make_quant_part2.py:1111, 1130, 1147-1151`（生成 `figures/fig52_ch10_quadratic_billing_curves.png`）
  - `codes/chapters/ch10/chapter10_experiments.py:608, 632-633, 672`；`codes/chapters/ch13/core/license_and_selection.py:435`；`codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md:420`
- **原文摘录**：
  - `10:1197`：`gpt-live-1.1 混合单价 0.80 × 0.05 + 0.20 × 0.02 = $0.0440/min，免疫二次方膨胀`；`HB-06:420`：`消除多轮复利波动`
  - `make_quant_part2.py:1147, 1150`（横轴为 `10 轮参考负载单价`）：`("Gemini 4 Live", 0.021, 0.025)` vs `("Gemini 3.8 Live", 0.0423, 0.0423)`
  - `10:1210, 1226`：`每轮 3,000 视频 token…… 10 轮合计 165,000 token（$0.165），折合额外增加 +$0.0330/min`（同见 `chapter10_experiments.py:672` `video_tok_per_turn=3000.0`）
- **一手来源**：
  1. [Introducing GPT-Live-1 in the API](https://openai.com/index/introducing-gpt-live-1-in-the-api/) 与 [OpenAI GPT-Live-1.1 Docs](https://developers.openai.com/api/docs/models/gpt-live-1.1)：`\$0.05/min` 仅覆盖**前端语音交互层**，`Backend model and tool usage is billed separately`；且 `\$0.02/min` 待机价仅在 WebRTC `while inference is paused` 时生效，正常连续 10 轮对话不会切入待机。
  2. [Google AI Studio Pricing](https://aistudio.google.com/docs/pricing)：`gemini-4-live` 与 `gemini-3.8-live` 费率完全相同（音频 `\$3/\$12` 每百万 token）；`fig52(b)` 误把 `Gemini 4 Live` 的 1 轮无历史底价与 `3.8 Live` 的 10 轮无缓存累加价画在同一 10 轮横轴上。
  3. [Gemini API Media Resolution Docs](https://aistudio.google.com/docs/media-resolution)：`Video (General) low (or medium)` 固定为 **`70 tokens/frame`**（非 `100`），每 `30 s` 轮次 `1 FPS` 为 `2,100` token，10 轮无缓存视频税实为 **`+\$0.0231/min`**（非 `+\$0.0330/min`）。
- **具体改法**：
  1. 在 `10:604-628`、`E10-13`、`HB-06:420` 与 `fig52` 中将 `gpt-live-1.1` 拆解为“前端语音层 `\$0.0500/min`（长驻后台暂停态才折算 `\$0.02` 待机）+ 后端委派推理模型多轮 token 账单（有缓存 `+\$0.008/min` vs 无缓存随轮数线性上升）”。
  2. 在 `make_quant_part2.py:1147-1155` 将 `Gemini 4 Live` 与 `Gemini 3.8 Live` 统一对齐到 10 轮负载（无压缩 `\$0.0423/min` vs 滑窗压缩 `~\$0.028/min`）。
  3. 将 `10:1210, 1226`、`chapter10_experiments.py:672` 与 `tests/test_codes_ch10.py` 中的 `video_tok_per_turn` 更新为 `2100.0`（`70 tok/frame`），更新视频税断言为 `+\$0.0231/min`。
- **验收标准**：`pytest tests/test_codes_ch10.py` 通过；视觉检查重生成的双语 `fig52` 横轴口径完全对称。

#### `P0-04` · 强化学习原理硬伤：图 57b 误称“波形 REINFORCE 含声码解码反传”，且毫秒数与 WER 组数无原论文出处
- **等级**：`P0`
- **文件:行号**：`scripts/make_quant_part2.py:1735-1739, 1777, 1792`（生成 `figures/fig57b_ch11_diffro_skip_vocoder.png`）；`scripts/portable_figure_report_checks.py:870`（`_oracle_fig57b`）；`chapters/11_sft-preference-and-audio-rl.md:682-684`（及 `chapters_en/11_*`）
- **原文摘录**：`make_quant_part2.py:1777`：`("波形 REINFORCE\n(含声码解码反传)", 420.0, PALETTE["rust"])`，`:1792`：`"跳过声码器反传：17.5× 加速!\n(420 ms → 24 ms)"`。
- **一手来源**：[DiffRO (arXiv:2507.05911v1)](https://arxiv.org/html/2507.05911v1)：策略梯度 REINFORCE 从不对声码器做梯度反向传播（恰因声码器+外部 ASR 不可微才用对数导数采样，耗时瓶颈在**前向波形合成与外部 ASR 推理**）；DiffRO 才是通过 Gumbel-Softmax 对可微 token 奖励模型做反向传播。此外 `[2.42, 1.88, 1.62, 1.38]%` 与 `[18, 36, 420, 24] ms` 在原论文中**未核实**（原论文对比 SFT/DPO，`seed-test-zh` CER `0.87%`、`seed-test-en` WER `1.59%`）。
- **具体改法**：将 `fig57b(b)` 标签修正为 `波形级 RL（含前向声码合成 + 外部 ASR 打分）`，横轴标题改为 `单步奖励评估 + 策略更新总耗时（ms / step，受控教学基准估算）`；图 `(a)` 改绘 `arXiv:2507.05911` Table 1 真实 `seed-tts-eval` SFT vs DPO vs DiffRO WER/CER 数据，并同步更新 `_oracle_fig57b` 与 `11:682-684`。
- **验收标准**：`rg "声码解码反传|跳过声码器反传|vocoder backprop" scripts chapters chapters_en` 返回 `0` 命中。

#### `P0-05` · 空间声学坐标系左右镜像反置：图 70(a) 与图 153(b) 均将正左方位角 `+45°/+135°` 画在右侧，与双耳 WAV 及 `Lab 6` 左右颠倒
- **等级**：`P0`
- **文件:行号**：`scripts/make_quant_part2.py:3137`（生成 `figures/fig70_ch14_foa_spatial_collapse.png`）；`scripts/concept_part5.py`（生成 `figures/fig153_concept_binaural_itd_ild_cone.png` 子图 `b`）；`chapters/14_spatial-array-enhancement-bridge.md:394, 414, 494, 501, 507`
- **原文摘录**：`make_quant_part2.py:3137`：`ax_p.set_theta_direction(-1)`；`14:414`：`设定三维右手坐标系：正前 +x（方位角 \phi = 0°），正左 +y（\phi = +90°）`；`14:494`：`注：图 70(a) 极坐标按顺时针罗盘方位绘制三组角度`。
- **一手来源**：AmbiX 右手系国际约定（Nachbar et al., Ambisonics Symposium 2011）及本教材自身 `14:414` 定义、`:501` 双耳音频 `ch14_05_binaural_left_45deg_foa.wav`（`+45° 左前：左耳更响`）与 `Lab 6` 逆时针罗盘。
- **具体改法**：① 将 `scripts/make_quant_part2.py:3137` 改为 `ax_p.set_theta_direction(1)`（逆时针为正），使 `+45°/+135°` 落在左半平面、`-60°` 落在右上；② 将 `fig153(b)` 人头俯视图中的红色混淆锥与 `S_1 (+45°), S_2 (+135°)` 镜像移至左耳侧（与同子图右框 `Y 左+/右-` 一致）；③ 删除 `chapters/14:494`（及英文版）中的顺时针免责补丁。
- **验收标准**：视觉审查双语 `fig70(a)` 与 `fig153(b)` 确认 `+45°` 均位于画面左侧，与 `Lab 6` 罗盘及耳机左声道听感 100% 对齐。

#### `P0-06` · 首页封面 SVG 将首响 `320 ms` 误标为打断让话延迟（与紧邻 SVG 的 `150 ms` 冲突），且首屏抛出未定义缩写 `MTP`
- **等级**：`P0`
- **文件:行号**：`assets/readme/course-cover.svg:333, 374, 490`、`course-cover-en.svg:333, 374, 490`、`scripts/generate_readme_svgs.py` 对比 `assets/readme/duplex-compare.svg:58, 70` 与 `chapters/00_overview.md:276`
- **原文摘录**：`course-cover.svg:490`：`● 真实打断：回滚 KV 记忆，&lt;320 ms 让话`（`:333`：`Talker (嘴巴·MTP)`）；而 `duplex-compare.svg:58` 写：`首响 320 ms（快 3.59×）· 150 ms 让话`。
- **一手来源**：仓库自身权威时序定义 `chapters/00_overview.md:276`（`真实插话 150 ms 收声`）与 `duplex-compare.svg:89-90`。
- **具体改法**：修改 `scripts/generate_readme_svgs.py` 并重出全部封面 SVG：将 `<320 ms 让话` / `yield <320 ms` 改为 `150 ms 让话` / `150 ms yield`；将首屏 `MTP` 替换为零门槛中文 `多码本并行头` / 英文 `8-CB Parallel Head`。
- **验收标准**：`rg "320 ms 让话|yield &lt;320|\bMTP\b" assets/readme/*.svg` 返回 `0` 命中。

#### `P0-07` · 入门前哨 `00a` 物理归因错误：将下游自回归生成端的对角延迟 $(Q-1)/f_r$ 错安在零跨帧延迟的纯声学 RVQ 编码上
- **等级**：`P0`
- **文件:行号**：`chapters/00a_quickstart.md:105-110, 244-245, 302`（及 `chapters_en/00a_quickstart.md` 对应行）
- **原文摘录**：`00a:244-245`：`delay_ms = (q - 1) * 1000.0 / f_tok`；`00a:302`：`全阶梯延迟暴涨 4 倍（140.0 → 560.0 ms）`。
- **一手来源**：[MusicGen (arXiv:2306.05284)](https://arxiv.org/abs/2306.05284) 与 [kyutai-labs/moshi 官方文档](https://github.com/kyutai-labs/moshi)（Mimi 8 层 RVQ 流式编码延迟恒为单帧帧移 `80 ms`，帧内残差量化跨帧延迟为 `0`；$(Q-1)/f_r$ 仅在下游自回归 LM 使用对角交错排程且不用深度头时才产生）。
- **具体改法**：在 `00a_quickstart.md` 与新建的 `codes/chapters/ch00/first_omni_lab.py` 中，将循环打印项改为单帧固有积攒缓冲 `frame_buf_ms = 1000.0 / f_tok`（`50 Hz` 为 `20.0 ms`，实验 B `12.5 Hz` 涨至 `80.0 ms`），删去未定义抢跑的“每级错开 $\Delta=1$ 帧”，仅在第 4 段预算小结用一句话预告第 4 章对角生成排程开销。
- **验收标准**：运行 `python3 -m codes.chapters.ch00.first_omni_lab` 输出 `frame_buf=20.0 ms`（`50 Hz`）与 `80.0 ms`（`12.5 Hz`），不再随 $Q$ 虚增。

#### `P0-08` · STFT 逆变换混淆 NOLA 与严格 COLA，导致图 2 标题、60% 重叠机器零误差与练习 `hop=250` 动手提示三方冲突
- **等级**：`P0`
- **文件:行号**：`chapters/00_math-foundations.md:378-399`（及英文版）；`scripts/make_quant_part1.py:419, 456`（`figures/fig02_ch00_stft_cola_mel.png`）；`codes/chapters/ch00/chapter00_exercises.py:414-415`
- **原文摘录**：`00:378`：`严格证明式(0-9)第三行的加权重叠相加（WOLA）满足恒定重叠相加（COLA）完美重建`；`chapter00_exercises.py:414`：`对比 hop_length=160 (40% 步长) 与 hop_length=250，观察内部重建误差变化`。
- **一手来源**：[`scipy.signal.check_NOLA` 官方文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.check_NOLA.html)（含分母归一化 `/ W_2[n]` 的 WOLA 完美重建充要条件是 **NOLA $W_2[n] > 0$**；实测 `hop_length=250` 误差仍为 `4.44e-16` 机器零，直至 `hop_length=400` 端点触零才失效）。
- **具体改法**：正文 `00:378-398` 明确区分“带平方和除法的 WOLA 仅需 NOLA $W_2[n]>0$（60% 重叠即达机器零）”与“75% 重叠使 $W_2[n]\equiv 1.5$ 退化为免除法的平方窗常数 COLA 特例”；更新 `fig02(a)` 标题并绘出 75% 常数线与 60% NOLA 曲线对照；将 `chapter00_exercises.py:414` 提示改为 `对比 hop_length=160 与 hop_length=400 (零重叠端点触零违背 NOLA)`。
- **验收标准**：按练习提示运行 `hop_length=160` vs `400` 可清晰复现 `1e-16` 到边界失真的跳变；图 2 标题与图内数字不再矛盾。

#### `P0-09` · Mimi / EnCodec 卷积感受野拓扑颠倒且跨章打架（`4,944` vs `4,950`），FSQ 式 `(0-19)` 与 `NeuCodec` 官方 `16 kHz` 小端序源码不兼容
- **等级**：`P0`
- **文件:行号**：`chapters/00_math-foundations.md:504, 512, 790-796, 807`；`chapters/01_problem-definition.md:161, 599`；`chapters/03_neural-codecs-tokenizers.md:347-354`；`scripts/make_quant_part1.py:552-574`（`fig03`）、`:1155-1156`（`fig10`）
- **原文摘录**：`00:504, 512` 把 8 层因果 Transformer **之后**的 `(4,2,1)` 并入 SEANet 算出 `4944（206.00 ms）` 并在 `fig03(b)` 标为 `进入注意力前`；而 `make_quant_part1.py:1156`（`fig10`）多加首层 `(7,1,1)` 算出 `4950（206.25 ms）`。
- **一手来源**：[kyutai-labs/moshi `loaders.py`](https://github.com/kyutai-labs/moshi/blob/main/moshi/moshi/models/loaders.py)（Mimi 进入 Transformer 前的 25 Hz 纯 SEANet 含首尾 `k=7,3` 与 4 个 `k=3` 残差块，真实局部卷积感受野为 **`4,280` 点 = `178.33 ms`**）；[neuphonic/neucodec 模型卡](https://huggingface.co/neuphonic/neucodec)（固定 **`16 kHz` 输入 → `24 kHz` 解码**，压缩比 `320×`，底层 `vector-quantize-pytorch` 为偶数级预平移 + **小端序**基）。
- **具体改法**：① 统一全书（Ch00/Ch02 `fig10`/Ch03）对 Mimi 的感受野计算为真实的 25 Hz 10 层 SEANet 卷积链（`S=960, R=4,280 点 = 178.33 ms`），并说明其后接 8 层 `10 s` 滑窗因果注意力再 `s=2` 下采样至 `12.5 Hz`（同步修正 EnCodec-24k 残差卷积链）；② 在 `01:161`、`E01-05` 与 `03:284` 为 `NeuCodec` 补标 `16 kHz 输入（320× 压缩）` 及小端序跨仓对齐提示。
- **验收标准**：Ch00、Ch02 `fig10` JSON 报告与 Ch03 的 Mimi 采样点数 100% 一致，零 `4944 vs 4950` 分歧。

#### `P0-10` · `Voxtral Realtime` 适配器被误归为因果池化，且跳过 32 层因果注意力硬串出 `2,000 点 / 125.0 ms` 伪卷积感受野
- **等级**：`P0`
- **文件:行号**：`chapters/02_acoustic-frontends-ssl.md:331, 339, 744, 913, 927`（及英文版）；`codes/chapters/ch02/core/receptive_field.py:208-225`；`figures/fig97_concept_five_adapters.png`
- **原文摘录**：`02:339`：`| Voxtral Realtime | 100 Hz 128-Mel | 12.5 Hz / 80 ms | 2000 点（125.0 ms） |`；`02:927`：`谱域感受野 1 + 2·1 + 2·1 + 3·2 = 11 帧，折合波形 2000 点`。
- **一手来源**：[Voxtral Realtime (arXiv:2602.11298v1 Table 1 & §2)](https://arxiv.org/html/2602.11298v1)（入口 2 层因果卷积 Stem `[(3,1,1),(3,2,1)]` 降至 `50 Hz`、局部波形感受野 `1,040 点 = 65.0 ms`；中间隔着 **32 层 750 帧 `15.0 s` 因果滑窗自注意力**；出口采用 **`4×` 帧拼接 MLP `1280×4 → 3072`** 降至 `12.5 Hz`）。
- **具体改法**：将 `receptive_field.py:212`、`02:331-339` 与 `E02-07` 更正为计算入口 2 层因果 Stem 感受野（`R_mel = 5` 帧，`R_wav = 1,040` 点 = `65.0 ms`）+ `32 层 15 s 因果注意力` + `出口 4× 帧堆叠 MLP（80 ms 步长）`；在 `fig97` 中将 `Voxtral Realtime` 移回第 ① 列“帧堆叠 MLP”。
- **验收标准**：`rg "2000.*125" chapters chapters_en codes` 返回 `0` 命中；`pytest tests/test_codes_ch02.py` 全绿。

#### `P0-11` · `Qwen3-Omni` 三大核心架构被整体误写为 `Qwen2.5-Omni` 旧规格（横跨 7 处资产）
- **等级**：`P0`
- **文件:行号**：`chapters/04_multistream-omni-architectures.md:304, 318-319`；`chapters/02_acoustic-frontends-ssl.md:712`；`figures/fig102_concept_thinker_talker_qwen3.png`；`figures/fig21_ch04_tmrope_40ms_timeline.png`；`assets/readme/lab/lab02_delay_pattern_tmrope.html:288, 582, 930`；`scripts/concept_part4.py:1731`（`fig141`）；`codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md:1175`
- **原文摘录**：`04:304`：`Thinker–Talker（Qwen2.5-Omni / Qwen3-Omni）同步把 Thinker 顶层的连续隐状态 h_i^{think} 与文本嵌入 E_{txt}(w_i) 流式送入 Talker`；`04:318`：`①b 视频经 Qwen-ViT 动态分块……进入 ② 3D TMRoPE · 40 ms 时钟融合`；`04:477` 另漏标 `Qwen3.5-Omni` 的 `6.25 Hz` 帧率。
- **一手来源**：[Qwen3-Omni Technical Report (arXiv:2509.17765v1 §2.1–2.3 & Table 1)](https://arxiv.org/html/2509.17765v1)、[Qwen2.5-Omni (arXiv:2503.20215)](https://arxiv.org/abs/2503.20215) 与 [Qwen3.5-Omni (arXiv:2604.15804v1)](https://arxiv.org/html/2604.15804v1)：`Qwen3-Omni` ① 切断了 Talker 对 Thinker 顶层文本连续隐态的依赖，仅消费离散文本 token 并直连底层多模态特征；② 视觉编码器换用 **`SigLIP2-So400m`（约 `543M`）**；③ TM-RoPE 升级为交错 **`[24, 20, 20]`**、每时间单位 **`80 ms`**（废除固定 2 秒分块）；而 `Qwen3.5-Omni` 进一步以 4 层 Conv2D $16\times$ 下采样至 **`6.25 Hz`（`160 ms`）** 并采用单流 `ARIA`。
- **具体改法**：① 在 `04:304-325` 与 `04:477` 正面拉通 `Qwen2.5-Omni (40 ms, 隐态+文本双轨)` → `Qwen3-Omni (80 ms [24,20,20], SigLIP2, 仅离散文本+多模态特征直连 MoE Talker)` → `Qwen3.5-Omni (160 ms / 6.25 Hz, ARIA)` 三代演进；② 重绘 `fig102` 为 `Qwen3-Omni` 真实拓扑；③ 将 `fig21` 与 `Lab 2` 标题准确标定为 `Qwen2.5-Omni (40 ms)` 基准并在 `Lab 2` 增加 `Qwen3-Omni (80 ms)` 切换预设；④ 同步更新 `02:712`、`fig141` 与 `HB-07:1175`。
- **验收标准**：`rg "Qwen-ViT" chapters chapters_en scripts assets` 仅出现在 `Qwen2-VL / Qwen2.5-Omni` 语境，零 `Qwen3-Omni + Qwen-ViT` 混写。

#### `P0-12` · 图 24 / 图 36 / 图 67b 与第 13 章矩阵将闭源 `Qwen3-Omni-Flash` 分数错贴给开源 `30B-A3B-Thinking`，制造虚假“坐标重合”
- **等级**：`P0`
- **文件:行号**：`reports/snapshots/2026-12.json:1508-1516, 1542-1551, 2060-2068`；`scripts/make_quant_part1.py:2300-2302, 2335, 3414`；`scripts/make_quant_part2.py:2742`；`chapters/04_multistream-omni-architectures.md:637`；`chapters/13_evaluation-benchmarks-selection.md:390, 420`
- **原文摘录**：`04:637`：`开源权重 Qwen3-Omni-30B-Think 已直接与闭源 Gemini 2.5 Pro 重合`；`make_quant_part1.py:2300`：`("Qwen3-Omni-30B-Think", 77.6, 89.5, True, ...)`。
- **一手来源**：[Qwen3-Omni Technical Report (arXiv:2509.17765v1 Table 7 & Table 11–12)](https://arxiv.org/html/2509.17765v1)：开源 `Qwen3-Omni-30B-A3B-Thinking` 实为 **`MMAU = 75.4, VoiceBench = 88.8`**（开源 Instruct 为 `77.5, 85.5`）；`77.6` 出自闭源 `Flash-Instruct`、`89.5` 出自闭源 `Flash-Thinking`；且 `13:390` 把 Instruct 的 `MMAU-Pro 62.9` 混填进了 Thinking 行。
- **具体改法**：更正 `2026-12.json` 开源/闭源分列记录，重绘 `fig24`、`fig36`、`fig67(b)`；将 `04:637` 改写为真实洞察（开源 Thinking 在 `VoiceBench 88.8` 逼近 `Gemini 2.5 Pro 89.6`，但在声学感知 `MMAU` 因过度思考从 `77.5` 降至 `75.4`）；将 `13:390` Thinking 的 `MMAU-Pro` 改为 `N/A（Instruct 62.9）`。
- **验收标准**：`fig24`、`fig36`、`fig67` 对应 JSON 报告中 `Qwen3-Omni-30B-A3B-Thinking` 的 `MMAU` 均为 `75.4`、`VoiceBench` 均为 `88.8`。

#### `P0-13` · 英文版第 4 章将三模态 `Gemma 4` 致命误译为 `audio-only`，且 `E04-18` 将官方 `30 秒` 音频上限放大 60 倍写为 `0.50 h`
- **等级**：`P0`
- **文件:行号**：`chapters_en/04_multistream-omni-architectures.md:570`；`chapters/04_multistream-omni-architectures.md:1235`（及英文 `:1236`）；`codes/chapters/ch04/chapter04_experiments.py:461-462`
- **原文摘录**：`chapters_en/04:570`：`| **Gemma 4** (Edge) | Apache-2.0 | E2B/E4B/12B audio-only |`；`chapters/04:1235`：`| **Gemma-4-E4B** | 6.5 | 200 | 0.50 | 是 | 否 |`。
- **一手来源**：[Audio Understanding with Gemma 4 官方文档](https://gemma.ai/get-started/capabilities/audio/) 与 [Gemma 4 Technical Report (arXiv:2607.02770v1)](https://arxiv.org/html/2607.02770v1)：`E2B / E4B / 12B` 均为原生图文音三模态输入模型，且官方明确规定 `Clip length: Audio supports a maximum length of 30 seconds`（`0.0083 h`，而非 `0.50 h = 30 min`）；`Qwen3.5-Omni-Flash` 单并发 TTFP 为 `235 ms`（Plus `435 ms`），`:1234` 的 `350 ms` 未核实。
- **具体改法**：将 `chapters_en/04:570` 的 `audio-only` 更正为 `audio-enabled (tri-modal; 12B encoder-free)`；在 `E04-18` 与 `chapter04_experiments.py:461-462` 中将 `Gemma-4-E4B` 单段音频上限修正为 `0.0083 h (30 s)`（画像 4 约束同步设为短语音指令 `>= 0.005 h / 18 s`），将 `Qwen3.5-Omni-Flash-API` 的 TTFA 更新为实测 `235 ms`。
- **验收标准**：`rg "audio-only" chapters_en/04_*` 返回 `0` 命中；`pytest tests/test_codes_ch04.py` 全绿。

#### `P0-14` · 第 5 章与 `HB-02` 四处硬伤：`Qwen3-ASR` 编码器错标、滑窗 `Q-Former 64Q` 把 3.7× 膨胀写成压缩、`_dedup_zh_safe` 误删金额与叠词、`transformers>=4.57` 无法加载 `Granite 5.0`
- **等级**：`P0`
- **文件:行号**：`figures/fig104_concept_llm_asr_pipeline.png`（`scripts/concept_part2.py`）；`chapters/05_asr-translation-speaker.md:214, 241, 244`；`codes/chapters/ch00/research/02_asr_tts_and_omni_models.md:26, 88, 122-129, 154-161, 231`（及 `research_en/02_*`）
- **原文摘录**：`HB-02:154`：`# 3) QFormer 滑窗查询投影（0.333 s 窗 + Q_n=64 查询）：压缩率最高`；`HB-02:125`：`if out and out[-1] == ch and (out[-1] + ch) not in REDUPLICATION_WHITELIST: continue`；`HB-02:26`：`"transformers>=4.57"`。
- **一手来源**：① [Qwen3-ASR (arXiv:2601.21337v1 §2)](https://arxiv.org/html/2601.21337v1) 用 `128-Fbank` 经 `180M/300M` AuT **内部 `8×` 下采样直出 `12.5 Hz`**（非 `0.65B 50 Hz`）；② [SALMONN (arXiv:2310.13289v1 §3.1)](https://arxiv.org/html/2310.13289v1) 的 `0.33 s`（17 帧）局部窗每窗仅配 **`Q=1` 个查询**（`64Q` 会把 250 帧膨胀至 896 token）；③ `HB-02` 的 `_dedup_zh_safe("1000元")` 会把金额毁成 `"10元"`、`"爸爸"` 毁成 `"爸"` 且放行 `"看看看"`；④ [ibm-granite/granite-speech-5.0-470m-turboctc 模型卡](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc) 要求 **`transformers>=5.16.0`**，[原论文 arXiv:2609.20104v1 Table 3](https://arxiv.org/html/2609.20104v1) 7-Set 均值为 `5.72%`，且 `arXiv:2509.14128` 对应 [Parakeet-TDT-0.6B-v3](https://arxiv.org/abs/2509.14128) 而非 `v2`。
- **具体改法**：① `fig104` 框 ② 仅列 `50 Hz Whisper`，图注单列 `Qwen3-ASR 180M/300M AuT 直出 12.5 Hz`，框 ③ 与 `HB-02:154` 改为 `0.33 s 窗 × 1Q → ~3 Hz`；② 将 `HB-02:122-129` 对齐 `ch05/core/ctc_rnnt_beam.py:845` 的 CJK 专属游程上限逻辑（绝不触碰 ASCII 数字与英文）；③ `HB-02:26` 升级为 `"transformers>=5.16.0"` 并统一 `05:241, 244` 与 `HB-02:231` 的 Granite / Parakeet 口径。
- **验收标准**：对 `HB-02` 代码块提取执行单测断言 `_dedup_zh_safe("1000元看看看爸爸") == "1000元看看爸爸"` 且 `forward_qformer_projector` 输出帧数严格小于输入帧数。

#### `P0-15` · `Lab 3` 流匹配仿真暗乘 `0.24` 阻尼且锁死外推椭圆致 `w_cfg = 1.0` 误报漂移；`SAM Audio` 在正文/图 115/`HB-02` 残留 `PE-AV` 与伪 CFG
- **等级**：`P0`
- **文件:行号**：`assets/readme/lab/lab03_flow_matching_ode.html:265-316, 327-329, 353-357, 714, 975`；`chapters/08_music-sfx-av-generation.md:556, 565`；`scripts/concept_part2.py:1697`（`figures/fig115_concept_sam_audio_dual_stem.png`）；`codes/chapters/ch00/research/02_asr_tts_and_omni_models.md:203, 214`
- **原文摘录**：`lab03:329`：`: (1.0 + 0.24 * (w - 1.0))` 与 `:353`：`const idealX = XU[0] + 1.24 * (XC[0] - XU[0]);`；`08:556`：`Meta PE-AV（配 SAM 2 掩码）`；`concept_part2.py:1697`：`12 / 16 / 22 层 DiT（16 步 Midpoint ODE + CFG）`。
- **一手来源**：[Flow Matching (arXiv:2210.02747)](https://arxiv.org/abs/2210.02747)（$w_{\mathrm{cfg}}=1.0$ 必收敛至条件目标 `XC`）；[SAM Audio (arXiv:2512.18099v1 §3.1.3, §6.1 & Table 8)](https://arxiv.org/html/2512.18099v1)（主分离 DiT 视觉提示采用 **Perception Encoder `PE`**，`PE-AV` 仅用于裁判 `SAJ`；且推理 `without classifier-free guidance`）。
- **具体改法**：① 重构 `lab03` JS 积分器：移除 `0.24` 阻尼系数，直接采用与 `ch06/core/ot_cfm_sway.py` 同源的二维位置相关高斯混合边缘速度场，将绿色目标椭圆锚定在真实 `XC`，使 `w_cfg=1.0, N=32` 误差趋近 `0.00` 绿灯通过；② 将 `08:556, 565` 的 `PE-AV` 更正为 `PE`（并补入 Table 8 三档隐藏维 `1536/2048/2816`）；③ 删除 `concept_part2.py:1697`（`fig115`）中的 `+ CFG` 与 `HB-02:203` 中的 `/ SAM Audio`。
- **验收标准**：无头或脚本校验 `lab03` 在 `w=1.0, N=32` 时 `l2Err < 0.02`；`rg "Midpoint ODE \+ CFG" scripts` 返回 `0` 命中。

#### `P0-16` · 第 9–11 章文献失真：`PersonaPlex` 滑窗 `2048` 误作 `3000` 且混贴合成/开源指标、`SALMONN-omni` 误标 `L3`、`Gander` 虚构 `290 ms` 瀑布、`Step-Audio-R1.5` 纯文本模型误写语音播音腔
- **等级**：`P0`
- **文件:行号**：`chapters/09_full-duplex-dialogue.md:91, 441, 502, 569`；`scripts/make_quant_part2.py`（`fig48`）、`:839`（`fig50`）；`chapters/10_voice-agent-engineering.md:108, 291`；`chapters/11_sft-preference-and-audio-rl.md:882, 888-893`；`codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md:334`
- **原文摘录**：`09:502`：`对应真实配置滑窗 W = 3,000 帧…… 216 s`；`09:569`：`| SALMONN-omni | L3`；`10:291`：`Gander 双脑……跑进 290 ms 档位`；`11:890`：`冰冷播音腔、语速飞快`。
- **一手来源**：① [PersonaPlex (arXiv:2602.06053v1 §3.1/§4 & App. Table 6)](https://arxiv.org/html/2602.06053v1) 与 [NVIDIA/personaplex GitHub](https://github.com/NVIDIA/personaplex)：窗口为 **`2,048` 帧（`139.84 s` 断崖）**，超参 `LR=2e-6/4e-6` 已公开，Fisher 混训开源版延迟为 **`170 ms`**（`70 ms` 为纯合成实验版）；② [Lu et al. Survey (arXiv:2606.19453v1)](https://arxiv.org/html/2606.19453v1)：`SALMONN-omni` 属 **`L2`**，`L3` 尚无已发表系统；③ `Gander` 的 `290 ms` 五段瀑布在 [arXiv:2609.08977](https://arxiv.org/abs/2609.08977) 中**未核实**且与其 `1 s` 因果单元冲突；④ [Step-Audio-R1.5 (arXiv:2604.25719v1)](https://arxiv.org/html/2604.25719v1) 为纯文本输出 `AQTA` 模型，语音输出韵律 RLHF 归属 [StepAudio 2.5 (arXiv:2605.23463)](https://arxiv.org/abs/2605.23463)。
- **具体改法**：① `09:441, 502` 与 `fig48` 改为 $W=2048$（`139.84 s`），填入真实超参并分列纯合成版（`70 ms`）与开源混训版（`170 ms`）；② `09:91, 569` 与 `fig116` 将 `SALMONN-omni` 改回 `L2`；③ 从 `fig50(a)` 与 `10:291` 移除未核实的 `Gander 290 ms` 瀑布条；④ 在 `11:882-893` 与 `HB-06:334` 明确 `Step-Audio-R1.5` 优化的是共情文本回复，声学合成语速/停顿评分表归口 `StepAudio 2.5` Realtime 分支。
- **验收标准**：`fig48` JSON 报告断崖点精确为 `139.84 s`；`rg "论文未公开" chapters/09_*` 返回 `0` 命中。

#### `P0-17` · 数据合规与元数据硬伤：将不分发音频的野生播客指针集 `DuplexChat` 列入“100% 商用洁净栈”，且将 `Emilia2` `44.1 kHz` 错写为 `24 kHz`
- **等级**：`P0`
- **文件:行号**：`chapters/10a_data-engineering-and-multimodal-pretraining.md:134, 136, 204, 210-212`（及英文版）；`codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md:450`；`codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md:33, 103`
- **原文摘录**：`10a:136`：`| **DuplexChat**（2607.04941） | ... | **CC-BY-4.0**（署名可商用） |` 并在 `:210` 列入 `100% 商用洁净栈`；`10a:134`：`Emilia2…… 24 kHz`。
- **一手来源**：[sarulab-speech/DuplexChat 官方仓库](https://github.com/sarulab-speech/DuplexChat)（`distributed as metadata only... No audio is redistributed here`，仅时间戳清单为 MIT，底层野生 RSS 播客音频版权归各节目所有，与 `:204` 封禁 `AudioSet` 完全同理）；[Emilia2 (arXiv:2611.13614v1 §3.1)](https://arxiv.org/html/2611.13614v1)（丢弃 `<24 kHz` 源后统一解码为 **`44.1 kHz` mono float32**）。
- **具体改法**：将 `10a:136`、`HB-06:33, 103` 中 `DuplexChat` 许可更正为 `时间戳清单 MIT（不分发音频；底层播客音频须逐源核验商用授权）` 并移出 `:210`“100% 商用洁净栈”；将 `10a:134` 与 `HB-03:450` 中 `Emilia2` 采样率更正为 `44.1 kHz`。
- **验收标准**：`rg "DuplexChat.*CC-BY-4\.0" chapters chapters_en codes` 返回 `0` 命中。

#### `P0-18` · 第 12 章 `arXiv:2609.26823` 套用 `v2` 新题名却沿用 `v1` 已撤改结论且跨图/实验室正负号打架；硬件表虚高 `RTX 4090 / M4 Max` 算力
- **等级**：`P0`
- **文件:行号**：`chapters/12_streaming-serving-edge.md:359-367, 438, 676`；`chapters/13_evaluation-benchmarks-selection.md:128`；`codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md:375`；`codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md:1050`；`assets/readme/lab/lab06_quantization_vram_spatial.html:561-565, 1390-1394`；`figures/fig63_ch12_hetero_quant_tmimi.png`；`codes/chapters/ch12/core/kv_cache_vram.py:33-39`
- **原文摘录**：`12:359, 365-367` 引 `v2` 标题却写 6-bit `+2.36 chrF`、`-3.91 pp`、7-bit `"优于均匀 7-bit"`；`kv_cache_vram.py:37-38` 写 `"RTX_4090": {"peak_fp16_tflops": 330.0}`、`"M4_MAX": {"peak_fp16_tflops": 54.0, "peak_fp8_tflops": 54.0}`。
- **一手来源**：[Geng et al. (arXiv:2609.26823v2, 2026-10-06)](https://arxiv.org/abs/2609.26823)（6/7-bit FLEURS 差异置信区间**均含零**，6-bit RAVDESS 为 **`-3.71%`**，`Same-budget controls do not identify either selected allocation as best`）；*NVIDIA Ada GPU Whitepaper Appendix A*（`RTX 4090` 稠密 FP16/BF16 with FP32 Accumulate = **`165.2 TFLOPS`**）；Apple M4 Max `54.0 TFLOPS` 与原生 FP8 **未核实**（40 核 GPU FP16 约 `32.4 TFLOPS` 且无硬件 FP8）。
- **具体改法**：全仓（Ch12/Ch13/HB-04/HB-07/`fig63a`/`fig126`/`Lab 6`）统一对齐 `2609.26823v2`（`-3.71 pp`、FLEURS 区间含零、删去 `Lab 6` 虚构的 `INT8` 点与反号 `INT4 +1.15`）；将 `kv_cache_vram.py:37-38` 更正为 `RTX_4090: 165.2 / 330.3`（稠密 FP32 累加口径）与 `M4_MAX: 32.4, peak_fp8_tflops: None`。
- **验收标准**：`rg "3\.91 pp|\+2\.36" chapters chapters_en codes assets scripts` 返回 `0` 命中；`pytest tests/test_codes_ch12.py` 全绿。

#### `P0-19` · 法规标准、排障图与附录证明四处硬伤：加州 `AB 853` 延期与欧盟自愿准则混淆、`EBU R37` 误标 `ITU-R BT.1359`、图 141 六层错位、附录 C 2-bit 分母不等价与 `HB-05` 虚构陷阱
- **等级**：`P0`
- **文件:行号**：
  1. `chapters/16_safety-watermarking-privacy.md:636, 639`、`codes/chapters/ch16/core/privacy_fingerprint.py:430-439`
  2. `scripts/concept_part4.py:1104`（`fig136`）、`codes/chapters/appendix_b/core/cascade_triage.py:108`、`codes/chapters/ch17/core/multiclock_sync.py`、`codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md:1175`
  3. `scripts/concept_part4.py:1730-1752`（`fig141`）对比 `chapters/20_appendix-guide.md:243-288`
  4. `chapters/21_appendix-advanced-math.md:757, 763, 860`、`codes/chapters/appendix_c/verify_gate3.py:589-592`、`scripts/concept_part4.py:1842, 1861`（`fig142`）；`codes/chapters/ch00/research/05_exercises_audio_and_labs.md:109, 111`
- **原文摘录**：`16:639`：`SB 942 2026-01-01`；`concept_part4.py:1104`：`ITU-R BT.1359 容忍窗 [-60, +40] ms`；`concept_part4.py:1730` 把 `L1` 画成 `"前端与编解码"`（正文 `L1` 是声学采集）；`verify_gate3.py:589` 写 `qmax = (2 ** (bits - 1)) - 1` 算出 2-bit `-0.03 dB`；`HB-05:111` 虚构附录 A 含 `全掩码 NaN、非 PSD FAD 虚部漂移`。
- **一手来源**：[加州 AB 853 修正案分析](https://www.troutmanprivacy.com/2025/10/california-ai-transparency-act-amendments-signed-into-law/)（将 `SB 942` 推迟至 **`2026-08-02`**）；[欧盟 AI 透明度行为准则官方页](https://digital-strategy.ec.europa.eu/en/policies/code-practice-ai-generated-content)（双层水印为自愿准则示范路径）；[ITU-R BT.1359-1 官方标准 PDF](https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.1359-1-199811-I!!PDF-E.pdf)（可察觉窗 `[-125, +45] ms`；`[-60, +40] ms` 为 **EBU R37**）；[GPTQ (arXiv:2210.17323)](https://ar5iv.labs.arxiv.org/html/2210.17323) vs [HAWQ-V2 (arXiv:1911.03852)](https://www.alphaxiv.org/abs/1911.03852)。
- **具体改法**：① `16:639` 更正 `SB 942` 为 `2026-08-02 (AB 853)` 并在 `privacy_fingerprint.py` 补实现 `SB 942` 检查，将欧盟单层 C2PA 改判为 `HIGH_RISK_SINGLE_LAYER`；② 全仓将 `[-60, +40] ms` 正名为 `EBU R37`，并统一 `multiclock_sync.py` 正号为“音频超前画面”；③ 重写 `concept_part4.py:1728-1765` 使 `fig141` `L1–L6` 与 `20:243-288` 完全一致；④ `verify_gate3.py:589` 改为满 $2^B$ 电平量化消除 `-0.03 dB` 反常，补齐 HAWQ-V2 vs GPTQ 逆海森说明，修正 `fig142` 连线与 `HB-05:109, 111` 真实陷阱及模块文件名。
- **验收标准**：`pytest tests/test_codes_ch16.py tests/test_codes_ch17.py tests/test_codes_appendices.py` 全绿；`fig141` 与 `fig84` 的 `L1–L6` 名称逐字一致。

### 3.2 `P1` 系统级结构、教学、图表与门禁问题（共 11 项，在 `W0 / W2 / W3 / W4` 清零）

#### `P1-01` · CI 门禁四处硬编码死数字（`25 / 158 / 339 / 559`）与中文 PDF `49.51 MiB / 50.00 MiB` 悬崖锁死全部迭代空间
- **等级**：`P1`（基础设施先行阻断项，排入 **`W0` 第一优先级**）
- **文件:行号**：`scripts/quality_check.py:54-70, 637-786`；`scripts/quality_check_en.py:48-58, 76-193`；`scripts/portable_figure_report_checks.py:50-53, 1552`；`tests/test_build_site_and_pdf.py:620-626`；`tests/test_pedagogical_guardrails.py:76`；`tests/test_publication_regressions.py:337-340`；`tests/test_quality_gates_adversarial.py:71-74`；`scripts/pdf_optimize.py:131-190`；`dist/omni-lm-tutorial.pdf`
- **原文摘录**：`quality_check.py:62-63`：`EXPECTED_EXERCISES = 339`、`EXPECTED_EQUATIONS = 559`；`dist/omni-lm-tutorial.pdf` 实测 `51,914,935 B`（上限 `52,428,800 B`）。
- **一手来源**：仓库自身构建脚本与 PDF 对象流实测（192 个 `/Image` 流占 `27.02 MiB`）。
- **具体改法**：详见**第七部分 §7.1–§7.2**（改为 `book_manifest.json` 驱动 + 中英 `1:1` 镜像对等 + `quality_floors` 下限契约；通过定量图自适应 256 色量化 + PDF `/Indexed` 8-bit 索引色彩空间转换将 PDF 压回 `30–35 MiB`）。
- **验收标准**：增删 1 道练习或 1 个公式无需改任何 Python 门禁常量即可通过双语对等校验；`dist/omni-lm-tutorial.pdf` 体积稳定在 `30–35 MiB` 且通过全部 PDF/UA-1 无障碍结构树校验。

#### `P1-02` · 初学者首日踩空不存在的 `first_omni_lab.py`，紧接着撞上 `166.4 KiB` 第 0 章前置数学高墙（跨章重复率 25%–35%）
- **等级**：`P1`
- **文件:行号**：`chapters/00_overview.md:374`；`chapters/00_math-foundations.md:1-1575`（对比 `chapters/02, 03, 04, 05, 06, 12` 重复推导节）
- **原文摘录**：`00_overview.md:374`：`运行 first_omni_lab.py --save-wav`；`00_math-foundations.md` 含 `26` 公式，在第 1 章前推完 TMRoPE、VQ STE、CTC 前向后向梯度与流匹配连续性 PDE。
- **一手来源**：全仓文件核查与跨章公式比对。
- **具体改法**：按 §2.3 落地 `codes/chapters/ch00/first_omni_lab.py` 与根目录 `pyproject.toml`；按**第四部分 §4.2** 砍除第 0 章 `§0.2.4` 及 `§0.3–0.5` 已在后继章完整重推的高阶内容，将第 0 章瘦身 60% 至 `~65 KiB` 最小信号与注意力底座。
- **验收标准**：新克隆环境 3 条命令跑出 WAV；`chapters/00_math-foundations.md` 体积 `< 75 KiB`、行数 `< 700` 行。

#### `P1-03` · 章节动线存在补丁式逆序（`10a` 插在部署计费之后）与第 18 章五门跨界学科大杂烩拼盘（核心中文声调被流放终章）
- **等级**：`P1`
- **文件:行号**：`scripts/book_manifest.json:28-55`；`chapters/10a_data-engineering-and-multimodal-pretraining.md:257, 367`；`chapters/18_multilingual-clinical-bioacoustics.md:1-1110`
- **原文摘录**：`18:1, 18`：`# 第 18 章 扩展专题 Ⅴ：声调与多语、临床病理、神经语音及生物工业声学`、`§18.1 标为 [Track B 核心必读延伸]`。
- **一手来源**：课程教学法动线与仓内目录契约。
- **具体改法**：执行**第四部分方案 A**（保持总章数 25 章：取消 `10a` 字母补丁号，将“数据工程与预训练 → SFT 与音频 RL”前移为第 09–10 章，“全双工 → Voice Agent → 流式服务”顺次排为第 11–13 章；将原 `§18.1` 普通话四声坍塌与语码转换前移融入第 3 章 `§3.3` 与第 5 章 `§5.2`，原 `§18.2–18.4` 净收束为新第 19 章跨学科科学声学选修）。
- **验收标准**：`book_manifest.json` 25 章编号连续无字母补丁号，静态站点旧 URL 跳转桩 100% 可达。

#### `P1-04` · 全书逾 65% 课后练习直接照搬正文同组数字或三章连环重题，且部分单测/预言机存在“硬编码自产自验”
- **等级**：`P1`
- **文件:行号**：代表性撞车点见 `00:297 vs 1223 vs 19:534`、`00:489 vs 1321 vs 02:863`、`04:135 vs 706`、`07:45 vs 755`、`10a:197 vs 809`；单测/预言机见 `scripts/portable_figure_report_checks.py:870`、`tests/test_codes_ch16.py`。
- **原文摘录**：`10a:197`：`请看一起典型的商用权重传染审计案例（与练习 E10a-04 数值完全一致）`；`07:45`：`先用最简 B=2 场景把对称损失与温度的作用一次算清（严格对应实验 E07-01）`。
- **一手来源**：全书正文与习题逐章比对。
- **具体改法**：执行**第七部分 §7.3–§7.4** 去重规范（所有练习禁止复用正文锚点手算框的原组输入参数，按 20 道样板切换模型/采样率/失效边界；单测改为独立物理不变量与有限差分/渐近律断言）。
- **验收标准**：新增 `tests/test_pedagogical_guardrails.py` 习题参数去重扫描，零“与练习 EXX-YY 数值完全一致”字样。

#### `P1-05` · 机理玩具曲线直接挂真实模型名伪装成论文实测榜单（尤以 `fig44a` 给禁止用 SI-SDR 的 `SAM Audio` 画 `25 dB SI-SDR` 最矛盾）
- **等级**：`P1`
- **文件:行号**：`scripts/make_quant_part1.py:3490-3506`（`fig37`）、`:3572-3583`（`fig38a`）、`:3903-3911`（`fig42a`）、`:3988-3995`（`fig43a`）、`:4054-4081`（`fig44a`）对比 `chapters/08_music-sfx-av-generation.md:633`
- **原文摘录**：`08:633`：`生成式分离（如 SAM Audio）会微调波形相位与幅度，导致逐样点 SI-SDR 失真失效`；但 `make_quant_part1.py:4080` 用正弦波噪声凑出 `25.0 dB` 柱状图标为 `SAM Audio [tgt||res]`。
- **一手来源**：[SAM Audio (arXiv:2512.18099v1 §4 & Table 1)](https://arxiv.org/html/2512.18099v1) 与 [Step-Audio-R1 (arXiv:2511.15848v1 Table 1)](https://arxiv.org/html/2511.15848v1)。
- **具体改法**：`fig44(a)` 改绘 `arXiv:2512.18099` Table 1 真实的 `SAJ Overall` 主客观得分；凡由解析公式/合成正弦波生成的机理图（`fig25, 37, 38a, 39, 42a, 43a, 75, 82b`），一律移除具体商业/开源模型标签改为机制类别名，并在子图标题强制加注 `（机理仿真）`。
- **验收标准**：`portable_figure_report_checks.py` 为全部 91 份 JSON 报告校验 `"data_provenance": "empirical_paper" | "mechanistic_simulation"` 字段，仿真图图例禁现模型版本号。

#### `P1-06` · 主教材、手册与快照存在多处同模型数值/归因失步（`X-Codec 2.0 / XY-Tokenizer` PESQ、`vLLM-Omni 426 s` 归因、`T-Mimi` 三套分）
- **等级**：`P1`
- **文件:行号**：`chapters/03_neural-codecs-tokenizers.md:440` vs `codes/chapters/ch00/research/01_codecs_and_tokenizers.md:560` vs `scripts/make_quant_part1.py:1645` vs `2026-12.json:1126, 1290`；`chapters/12_streaming-serving-edge.md:231` & `scripts/concept_part3.py:1138-1141`（`fig125a`）；`assets/readme/lab/lab06_quantization_vram_spatial.html:574-578` vs `chapters/12:412-430`
- **原文摘录**：`concept_part3.py:1138-1141`：`"长 Prefill 独占 GPU (400 ms)" → "解耦后：TTFA 426 s → 1.16 s（TTS 64 ms）"`（`400 ms` Prefill 不可能阻塞出 7.1 分钟延迟，且 `64 ms` 来自另一模型 `Qwen3-TTS`）。
- **一手来源**：[XY-Tokenizer (arXiv:2506.23325)](https://arxiv.org/abs/2506.23325)（`PESQ-WB = 2.49`）；`vLLM-Omni` 官方性能基准文档（单并发 `426.1 s` 源于 HF 基线未开流式分块交接与 CUDA Graph 导致整段生成完才吐首包）。
- **具体改法**：按 §2.2 统一从 `2026-12.json` 读取 `XY-Tokenizer (2.49)`、`X-Codec 2.0`、`MOSS-Audio-Tokenizer (3.41)` 与 `T-Mimi` 数值；改写 `12:231` 与 `fig125(a)`，如实区分“单并发流式分块 + CUDA Graph 将首包从 `426 s` 压至 `1.16 s`”与“高并发下三池解耦消除 `400 ms` Prefill 对 `80 ms` 实时解码帧的队头阻塞”。
- **验收标准**：主章、`HB-01/04`、`fig16/63/125` 与 `Lab 6` 同模型数值零偏差。

#### `P1-07` · `HB-04` 标注 `[A-一手源码核验]` 的 `llama.cpp-omni` 行号与锁定 SHA 偏移 300–500 行，且 `SOURCES.lock.json` 漏锁第 15 章 4 座核心仓
- **等级**：`P1`
- **文件:行号**：`codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md:189, 193, 210`（对比 `SOURCES.lock.json` `C5-09` SHA `a64932ec615e1463158129feaf2f0752d0c07a2e`）；`codes/chapters/ch00/SOURCES.lock.json`；根目录缺失 `THIRD_PARTY.md`
- **原文摘录**：`HB-04:189, 193, 210` 写 `token2wav-impl.h（2,188 行）`、`omni.h（L38–L75）`、`omni.cpp L3222–L3385`（锁定提交实为 `2,322` 行、`L73–L105`、`L3525–L3806`）。
- **一手来源**：[OpenBMB/llama.cpp-omni @ `a64932ec61`](https://github.com/OpenBMB/llama.cpp-omni/tree/a64932ec615e1463158129feaf2f0752d0c07a2e)；第 15 章四大开源仓 [NKU-HLT/DIFFA](https://github.com/NKU-HLT/DIFFA)、[ML-GSAI/LLaDA](https://github.com/ML-GSAI/LLaDA)、[kuleshov-group/mdlm](https://github.com/kuleshov-group/mdlm)、[kuleshov-group/bd3lms](https://github.com/kuleshov-group/bd3lms)。
- **具体改法**：更新 `HB-04`（中英）行号至 `a64932ec61` 精确位置并采用 `函数符号名 @ 短SHA (L行号)` 双锚点格式；将上述 4 座离散扩散仓库补入 `SOURCES.lock.json`（更新锁仓总数 `247 → 251`）；在仓库根目录创建 `THIRD_PARTY.md` 汇总五级许可统计。
- **验收标准**：`python3 codes/chapters/ch00/upstream/fetch_upstreams.py --verify --report` 全部 `251` 仓通过；根目录 `THIRD_PARTY.md` 存在且非空。

#### `P1-08` · 图表排版存在中文标题词中断行、概念图裸露代码下划线、张量形状/模型归属错误及框线碰撞
- **等级**：`P1`
- **文件:行号**：`scripts/make_quant_part2.py:2677`（`fig67` `"帕\n累托"`）、`:3196`（`fig71` `"滤\n波"`）、`fig64`（`"内\n存"`）；`figures/fig103, fig138_en, fig141`（裸露 `p_t, f_s, α_aud, RTF_hop`）；`figures/fig99` & `chapters/03:378`（混淆 `(B,8,12.5T)` 索引与 `(B,512,12.5T)` 特征）；`figures/fig146`（把 `GLM-4-Voice 13:26` 标给 `Step-Audio-2`）；`scripts/concept_part4.py:1108`（`fig136` `"带源 PTS 注入"` 压框线）
- **原文摘录**：`03:378`：`其中 (B, 8, 12.5T) 表示 8 码本离散索引矩阵，相加后送入解码器的连续潜特征`（形状与连续维 `512` 混淆）。
- **一手来源**：[GLM-4-Voice (arXiv:2412.02612)](https://arxiv.org/abs/2412.02612)（`13:26` 固定交错出自 GLM-4-Voice）及全图视觉走查。
- **具体改法**：在 `scripts/quant_style.py` 的 `add_takeaway_suptitle` 中限制单行总标题 `<= 26` 汉字（禁止按固定字符数劈开双字词）；所有图内带下标符号统一走 `$...$` MathText；修正 `fig99`、`fig146`、`fig136` 坐标与标签；在 `scripts/make_figures_en.py` 中对英文概念图重新运行框内自适应字号协同缩放。
- **验收标准**：视觉复检 `fig64, 67, 71, 99, 103, 136, 138_en, 141, 146` 零断词、零裸下划线、零压线。

#### `P1-09` · 写作提示词脚手架外露（全书 60 处机械 `#### 第一步…第五步` 与“第 X 堵墙”套话）损伤朴实平和教材文风
- **等级**：`P1`
- **文件:行号**：共 **60 处 `#### 第[一二三四五]步` 标题**——分布在 `05_asr`（`7` 处）、`09_full-duplex`（`12` 处）、`10_voice-agent`（`8` 处）、`12_streaming-serving`（`8` 处）、`14_spatial-array`（`18` 处）、`17_embodied-av`（`15` 处，如 `17:47-111, 127-194, 512-557` 一字不差重复三轮）；外加 `02/03/04` 章 7 处“撞上的第 X 堵墙”口号腔。
- **原文摘录**：`chapters/17:47-111` 连续刷屏 `#### 第一步：物理直觉`、`#### 第二步：极小手算玩具例`、`#### 第三步：零跳步数学推导与退化极限`、`#### 第四步：配套图示导读`、`#### 第五步：失效边界`。
- **一手来源**：仓库全文本正则统计与**第五部分 §5.2** 文风基准。
- **具体改法**：保留五步内在教学逻辑，全部隐去机械的 `#### 第一步…第五步` 编号外壳，改为贴合该节物理对象的自然三级/粗体导引或连贯散文段落；在 `scripts/style_lint.py` 中加入 `^####\s*第[一二三四五]步` 软告警防止回潮。
- **验收标准**：`rg "^####\s*第[一二三四五]步" chapters` 与 `rg "^####\s*Step\s*[1-5]:" chapters_en` 均返回 `0` 命中。

#### `P1-10` · 附录 A 全局符号铁律 `N1–N9` 在 22 章未被统一遵守且无自动化校验；查阅型附录 A/B 与证明型附录 C 练习配置倒挂
- **等级**：`P1`
- **文件:行号**：`chapters/19_appendix-symbols-math.md:27-35` 对照全书冲突点（详见**第五部分 §5.3**）；`chapters/19`（`15` 题）、`chapters/20`（`12` 题）对比 `chapters/21_appendix-advanced-math.md`（`60` 公式、`0` 道题）。
- **原文摘录**：`14:410` 刚提醒 `全书用 W_{FOA} 表示全景声全向声压通道`，45 行后的 `14:455` 公式即写成 `\mathbf{b}(0^\circ) = [W, Y, Z, X]^\top`。
- **一手来源**：仓内附录 A 权威符号契约。
- **具体改法**：按 §5.3 逐处统一 `N1–N9` 符号并在 `style_lint.py` 新增数学块汉字拦截与裸温度/FOA 通道检测；为附录 C（新第 22 章）每个核心证明模块增补 1 道把 `verify_gate3.py` 6 个定理验证器包装为标准 `<a id="e22-01..06">` 的动手验证题，同时将附录 B 中与主章重复的算术题精简为实战排障演练卡。
- **验收标准**：`python3 scripts/style_lint.py --strict` 新增 `N1–N9` 规则后 50 篇中英章节 `0 HARD / 0 SOFT`。

#### `P1-11` · 中英双语实质内容失步与术语错译（英文第 0 章泄露内部代号 `global notation N3`、第 17 章少 223 行、`fig77/105/108/142` 错译或混拼音）
- **等级**：`P1`
- **文件:行号**：`chapters_en/00_math-foundations.md:776, 1200` vs `chapters/00_math-foundations.md:756, 1180`；`chapters_en/17_embodied-av-avatars-gui-agents.md`（`1,079` 行 vs 中文 `1,302` 行）；`figures_en/fig77`、`figures_en/fig105`、`figures_en/fig108`、`figures_en/fig142`（`scripts/figure_en_translations.json:2416`）
- **原文摘录**：`chapters_en/00:776`：`Following global notation N3`；`figure_en_translations.json:2416` 将 `Gate 3` 译为 `Stage-3 Toolbox`；`figures_en/fig77` 将重编码“轮”译为对话 `Turn`。
- **一手来源**：`chapters/00_overview.md:359` 双语逐节同步契约。
- **具体改法**：删除 `chapters_en/00:776` 的 `global notation N3`；将英文 `00:1200` 的 5 处精确小节链接同步补入中文 `00:1180`；补齐 `chapters_en/17` 被压缩省略的中间推导算式与空行排版；将 `fig77_en` 的 `Turn` 改为 `Re-encoding Passes`、`fig142_en` 的 `Stage-3` 改为 `Gate-3`，并将 `fig105_en / fig108_en` 中的中文拼音示例替换为地道英文语音/文本规整实例。
- **验收标准**：中英各章行数差异率控制在 `< 8%`；`rg "global notation N[0-9]|Stage-3 Toolbox" chapters_en scripts` 返回 `0` 命中。

### 3.3 `P2` 细节打磨、口径统一与文献补强项（共 6 项，随对应章节波次顺手清零）

#### `P2-01` · 文档宣称“36 个纯 NumPy 内核”与磁盘实际 `56` 个 `core/*.py` 物理源码文件口径不一
- **等级**：`P2`
- **文件:行号**：`README.md:36`、`README_EN.md`、`chapters/00_overview.md:347`
- **原文摘录**：`00_overview.md:347`：`36 个纯 NumPy 内核与 339 道可运行练习`（磁盘 `codes/chapters/*/core/` 除 `__init__.py` 外实有 `56` 个 `.py` 文件，因后半部将 6 个门面拆成了 20 个子模块）。
- **一手来源**：仓库目录实测清点。
- **具体改法**：统一表述为 `36 套纯 NumPy 算法内核模块（56 个源码文件、23 套 CLI）`。
- **验收标准**：`README*` 与 `00_overview*` 数字描述与磁盘 `find codes/chapters -path "*/core/*.py" ! -name "__init__.py" | wc -l` 完全吻合。

#### `P2-02` · 神经语音假体漏引 2023 *Nature* 两篇高语速里程碑奠基论文，DCASE Task 2 作者列表串名
- **等级**：`P2`
- **文件:行号**：`chapters/18_multilingual-clinical-bioacoustics.md:309-424, 1067-1110`（及英文版）
- **原文摘录**：神经语音节直接跳至 2025–2026 模型而未引 2023 双突破基石；DCASE Task 2 参考文献混入非该篇署名作者（对比 `HB-06:562` 自查勘误记录）。
- **一手来源**：[Willett et al., *A high-performance speech neuroprosthesis*, Nature 620, 1031–1036 (2023)](https://www.nature.com/articles/s41586-023-06377-x)（皮层内微电极 `62 words/min`）；[Metzger et al., *A high-performance neuroprosthesis for speech decoding and avatar control*, Nature 620, 1037–1046 (2023)](https://www.nature.com/articles/s41586-023-06443-4)（ECoG `78 words/min` + 多模态口型数字人）；[DCASE Task 2 (arXiv:2406.07250 / 2506.10097)](https://arxiv.org/abs/2406.07250)（一作 T. Nishida）。
- **具体改法**：在新第 19 章（原 `§18.3`）开篇补入 Willett (2023) 与 Metzger (2023) 作为微电极 vs ECoG 双路线坐标原点，并按 `HB-06:562` 校准 DCASE Task 2 作者署名。
- **验收标准**：参考文献列表作者与 DOI / arXiv 元数据逐字核对通过。

#### `P2-03` · 第 16 章 `ASVspoof 5` 混用两版报告参赛队数（`54` vs `53`）且漏讲 Track 1 核心校准敏感指标 `minDCF / actDCF / C_llr`
- **等级**：`P2`
- **文件:行号**：`chapters/16_safety-watermarking-privacy.md:300-395`（及英文版）
- **原文摘录**：仅以 `EER` 概括 `ASVspoof 5` 榜单，未展开官方主排名校准指标 `minDCF / actDCF / C_llr`。
- **一手来源**：[ASVspoof 5 Challenge Evaluation Plan & Overview (arXiv:2408.08739)](https://arxiv.org/abs/2408.08739)（Track 1 以 `minDCF` 为主指标，辅以 `actDCF`、`C_llr` 与 `EER`）。
- **具体改法**：在 `§16.2` 补充 6 行说明为何仅看阈值无关的 `EER` 会掩盖线上固定门限下的代价失衡（`actDCF` 与对数似然比校准损失 `C_llr` 的工程意义），统一挑战赛总结报告最终核定队数。
- **验收标准**：`§16.2` 同时阐明 `minDCF / actDCF / C_llr / EER` 四指标分工。

#### `P2-04` · 四组定量图在正文中的出场顺序倒置（先 `fig17` 后 `fig16`、先 `fig27` 后 `fig26`、先 `fig41` 后 `fig40`、先 `fig55` 后 `fig54`、先 `fig63` 后 `fig61/62`）
- **等级**：`P2`
- **文件:行号**：`chapters/03:396, 452`；`chapters/05:252, 355`；`chapters/08:175, 198`；`chapters/10a:257, 367`；`chapters/12:432, 518, 555`
- **原文摘录**：如 `chapters/12` 依次嵌入 `fig59 → fig60 → fig63 → fig61 → fig62 → fig64`，读者顺读时图号跳回。
- **一手来源**：全书 `![图...]` 出场序列静态扫描。
- **具体改法**：在 `W4` 图表重构波次，随 `book_manifest.json` 动态门禁启用后，将上述 5 处局部倒置图号按正文阅读顺序交换对齐（同步更新 JSON 报告文件名与 `_oracle_fig*` 映射）。
- **验收标准**：全书定量图 `fig00`～`fig87` 按章节出场顺序严格单调递增。

#### `P2-05` · `Lab 1` 采用指数衰减余弦波合成近似 RVQ 残差效果，但界面未披露其非真实码本最近邻查找
- **等级**：`P2`
- **文件:行号**：`assets/readme/lab/lab01_mel_rvq_codec.html:1-839`
- **原文摘录**：界面交互展示 $Q=1..8$ 级 RVQ 残差衰减与重建听感，底层 JS 为实时零延迟采用解析谐波残差衰减近似。
- **一手来源**：`lab01_mel_rvq_codec.html` 源码核查。
- **具体改法**：要么在 JS 中直接内置 `32 × 8` 极小真实预训练/K-means 码本在浏览器实时跑真实最近邻残差量化（4,000 点音频仅需 `< 2 ms` JS 耗时！），要么在面板显著标注“解析残差衰减声学模拟（真实码本查表见 `ch03/core/vq_rvq_fsq.py`）”。
- **验收标准**：`Lab 1` 切换为真实 JS `argmin` 残差查表量化，SNR 读数与 Python 核一致。

#### `P2-06` · 16 条 CC0/CC-BY 真实人声试听锚点处于规划未落盘状态，全书 112 段试听全为合成元音/谐波信号
- **等级**：`P2`
- **文件:行号**：`codes/chapters/*/audio/*.wav`（当前 `112` 段全由纯 NumPy 谐波/共振峰合成）
- **原文摘录**：合成共振峰在演示混叠、OLA 爆音、梳状滤波与双耳 ITD/ILD 时极干净，但在演示零样本音色克隆、口吃 VAD 误截与普通话四声坍塌时缺少真实语音质感。
- **一手来源**：仓内音频资产盘点。
- **具体改法**：从 `CC0`（Common Voice / LibriVox 公有领域短句）精选 `8～12` 条 `2–3 秒` 16/24 kHz 真实人声短切片（单条 `< 90 KB`，总增量 `< 1 MiB`，附完整 CC0 出处清单写入 `THIRD_PARTY.md`），作为第 3/5/6/11/19 章的关键真声对照锚点。
- **验收标准**：新增真声 WAV 全部具备 `CC0` 溯源记录且站点 `<audio preload="none" controls>` 零自动播放。

<a id="part-4"></a>

## 第四部分：课程结构大改 —— 章级重排精确迁移账本（方案 A：保持 25 章）

本部分落实经确认的**推荐方案 A**：在不膨胀总篇数（严格维持 **25 篇主文档**）的前提下，完成三项关键课程结构重整——① **第 0 章去重瘦身 60%**（卸下初学者首道高墙）；② **废除字母补丁章号 `10a`**，按真实大模型工程生命周期将“数据工程与多模态预训练 → SFT 与音频 RL → 全双工对话 → Voice Agent 生产工程 → 流式推理部署”理顺；③ **拆解原第 18 章五域拼盘**，将中文工程师核心必读的 `§18.1`（普通话四声 $f_0$ 坍塌与中英语码转换）前移归队至 **第 3 章与第 5 章主线**，其余跨界内容净收束为纯粹的 `[★★ 跨学科选修]` 科学声学章。

### 4.1 旧 25 章 → 新 25 章完整映射与体量演进表

| 顺位 | 旧物理文件名（`HEAD 8028379`） | 新物理文件名（方案 A 定稿） | 公式 `\tag` 演进 | 练习锚点演进 | 结构动作摘要 |
| :---: | :--- | :--- | :---: | :---: | :--- |
| 01 | `00_overview.md` | `00_overview.md`（不变） | `0` → `0` | `0` → `0` | 修首日 `first_omni_lab.py` 指引与 `56` 源码文件口径。 |
| 02 | `00a_quickstart.md` | `00a_quickstart.md`（保留前哨短名） | `0` → `0` | `0` → `0` | 修 RVQ 零跨帧延迟（`P0-07`），配 1 张最小闭环流向微图。 |
| 03 | `00_math-foundations.md`（`166 KiB`） | `00_math-foundations.md`（瘦身至 `~65 KiB`） | `0-1..26` → `0-1..12` | `e00-01..16` → `e00-01..08` | 砍除 `§0.2.4` 与 `§0.3–0.5` 重复抢跑节，仅留信号与最小注意力底座。 |
| 04 | `01_problem-definition.md` | `01_problem-definition.md`（不变） | `1-1..14`（不变） | `e01-01..12`（不变） | 补标 `NeuCodec 16 kHz` 口径，更新后半部章节引用号。 |
| 05 | `02_acoustic-frontends-ssl.md` | `02_acoustic-frontends-ssl.md`（不变） | `2-1..34`（不变） | `e02-01..16`（不变） | 修 `Voxtral Realtime`（`P0-10`），精简与第 0 章重叠的卷积前导。 |
| 06 | `03_neural-codecs-tokenizers.md` | `03_neural-codecs-tokenizers.md`（**融原 `§18.1a`**） | `3-1..30` → `3-1..33` | `e03-01..18` → `e03-01..20` | 在 `§3.3` 并入原 `§18.1` **声调语言 $f_0$ 坍塌与 `ToneUnit` 量化**（含 `fig80`、`E18-01/02`）。 |
| 07 | `04_multistream-omni-architectures.md` | `04_multistream-omni-architectures.md`（不变） | `4-1..33`（不变） | `e04-01..18`（不变） | 正本清源 `Qwen2.5 / 3 / 3.5-Omni` 三代架构与 `fig24` 开源分数。 |
| 08 | `05_asr-translation-speaker.md` | `05_asr-translation-speaker.md`（**融原 `§18.1b` + `fig144`**） | `5-1..23` → `5-1..25` | `e05-01..18` → `e05-01..20` | 在 `§5.2` 并入原 `§18.1` **中英语码转换 BPE/MER**（含 `fig80b`、`E18-03/04`）；承接第 0 章迁出的 `fig144`。 |
| 09 | `06_tts-speech-generation.md` | `06_tts-speech-generation.md`（承接 `fig92`） | `6-1..24`（不变） | `e06-01..18`（不变） | 承接第 0 章迁出的流匹配对比图 `fig92`，与修复后的 `Lab 3` 联动。 |
| 10 | `07_audio-understanding-reasoning.md` | `07_audio-understanding-reasoning.md`（不变） | `7-1..19`（不变） | `e07-01..16`（不变） | 隔离机理仿真图 `fig37/38a/39` 模型命名，统一温度符号 $T_{\mathrm{temp}}$。 |
| 11 | `08_music-sfx-av-generation.md` | `08_music-sfx-av-generation.md`（不变） | `8-1..22`（不变） | `e08-01..16`（不变） | 修 `SAM Audio PE` 与 `fig44a SAJ` 实测数据，调正 `fig40/41` 顺序。 |
| 12 | 原 `10a_data-engineering-and-multimodal-pretraining.md` | **`09_data-engineering-and-multimodal-pretraining.md`** | `10a-1..10` → **`9-1..10`** | `e10a-01..08` → **`e09-01..12`** | **消除 `10a` 补丁号**，前移至模型训练起点；补足 4 道去重/配比新题；正式接管 `fig54/55`。 |
| 13 | 原 `11_sft-preference-and-audio-rl.md` | **`10_sft-preference-and-audio-rl.md`** | `11-1..24` → **`10-1..24`** | `e11-01..18` → **`e10-01..18`** | 紧接新第 09 章预训练构成“预训练 → 后训练对齐”完整训练闭环；修 `fig57b` 与 `Step-Audio-R1.5`。 |
| 14 | 原 `09_full-duplex-dialogue.md` | **`11_full-duplex-dialogue.md`** | `9-1..25` → **`11-1..25`** | `e09-01..18` → **`e11-01..18`** | 在模型具备对齐与 `DuplexPO` 基础后进入全双工动力学；修 `PersonaPlex W=2048` 与 `SALMONN-omni L2`。 |
| 15 | 原 `10_voice-agent-engineering.md` | **`12_voice-agent-engineering.md`** | `10-1..21` → **`12-1..21`** | `e10-01..18` → **`e12-01..18`** | 紧接全双工对话进入 WebRTC、异步工具、计费与 OTel 生产工程，消除原 `10a` 拦腰切断。 |
| 16 | 原 `12_streaming-serving-edge.md` | **`13_streaming-serving-edge.md`** | `12-1..23` → **`13-1..23`** | `e12-01..18` → **`e13-01..18`** | 紧接 Voice Agent 进入高并发 Serving、异构量化与端侧部署；修 `2609.26823v2` 与 `RTX 4090` 算力。 |
| 17 | 原 `13_evaluation-benchmarks-selection.md` | **`14_evaluation-benchmarks-selection.md`** | `13-1..17` → **`14-1..17`** | `e13-01..16` → **`e14-01..16`** | 收束主干全栈后的统一评测红线、许可证传染与帕累托选型；修 `Qwen3-ASR` 与 `fig67`。 |
| 18 | 原 `14_spatial-array-enhancement-bridge.md` | **`15_spatial-array-enhancement-bridge.md`** | `14-1..29` → **`15-1..29`** | `e14-01..14` → **`e15-01..14`** | 扩展专题 Ⅰ（空间阵列桥接）：修 `fig70a / fig153b` 右手系反置，清除 18 处模板标题。 |
| 19 | 原 `15_continuous-and-diffusion-audio-lm.md` | **`16_continuous-and-diffusion-audio-lm.md`** | `15-1..27` → **`16-1..27`** | `e15-01..14` → **`e16-01..14`** | 扩展专题 Ⅱ（连续潜空间与离散扩散）：统一 $\tau_{\mathrm{mask}}$ 时间方向，锁表补齐 4 仓。 |
| 20 | 原 `16_safety-watermarking-privacy.md` | **`17_safety-watermarking-privacy.md`** | `16-1..29` → **`17-1..29`** | `e16-01..14` → **`e17-01..14`** | 扩展专题 Ⅲ（安全水印合规）：修加州 `AB 853 / SB 942` 与欧盟第 50(2) 条软法边界。 |
| 21 | 原 `17_embodied-av-avatars-gui-agents.md` | **`18_embodied-av-avatars-gui-agents.md`** | `17-1..22` → **`18-1..22`** | `e17-01..12` → **`e18-01..12`** | 扩展专题 Ⅳ（数字人与具身 VLA）：正名 `EBU R37`，统一正负号，补齐英文 223 行推导。 |
| 22 | 原 `18_multilingual-clinical-bioacoustics.md` | **`19_clinical-neuro-and-scientific-acoustics.md`** | `18-6..20` → **`19-1..15`** | `e18-05..14` → **`e19-01..10`** | **扩展专题 Ⅴ（`[★★ 跨学科选修]`）**：剥离 `§18.1` 后纯粹聚焦临床无障碍、神经 BCI 与生物/工业声学。 |
| 23 | 原 `19_appendix-symbols-math.md` | **`20_appendix-symbols-math.md`**（附录 A） | `19-1..19` → **`20-1..19`** | `e19-01..15` → **`e20-01..15`** | 权威全局符号基准与 15 道数值陷阱（去重 `E20-01`）。 |
| 24 | 原 `20_appendix-guide.md` | **`21_appendix-guide.md`**（附录 B） | `20-1..8` → **`21-1..8`** | `e20-01..12` → **`e21-01..08`** | 六层故障排障树与工程指南：重绘 `fig141` 对齐正文 `L1–L6`，精简 4 道重复算术题。 |
| 25 | 原 `21_appendix-advanced-math.md` | **`22_appendix-advanced-math.md`**（附录 C） | `21-1..60` → **`22-1..60`** | `0` → **`e22-01..06`** | Gate-3 高阶数学证明：修 2-bit 量化与 `fig142` 连线，将 6 个定理验证器纳为标准锚点题。 |

### 4.2 三大结构手术实施细则

1. **手术一：`00_math-foundations.md` 去重瘦身 60%（`1,575` 行 → `~620` 行）**
   - **保留区（`00:1-640`）**：`§0.1`（奈奎斯特混叠、PCM 位深 SQNR、dBFS/dB SPL、安全 Softmax/LogSumExp 与交叉熵/KL 散度）+ `§0.2.1–0.2.3`（STFT、NOLA/COLA、梅尔滤波器组、1D 因果空洞卷积感受野递推、最小缩放点积注意力与 1D RoPE 复平面旋转直觉）。
   - **裁撤区（目标章已有完整推导，零知识丢失）**：
     - 裁撤原 `§0.2.4`（`00:641-689`：三维 `TMRoPE` 与多模态时钟网格，式 `0-14..15`）→ 唯一归口 `04_multistream-omni-architectures.md` `§4.3.2`；
     - 裁撤原 `§0.3`（`00:690-838`：VQ-VAE、STE、EMA 死码重启、RVQ 与 FSQ/LFQ，式 `0-16..19`、`E00-09..12`）→ 唯一归口 `03_neural-codecs-tokenizers.md` `§3.1–3.2`；
     - 裁撤原 `§0.4`（`00:839-1010`：CTC 前向—后向对数几率梯度完整证明与多流 Delay Pattern，式 `0-20..23`、`E00-13..14`）→ 分别归口 `05` 章 `§5.1`（迁入 `fig144`）与 `04` 章 `§4.1`；
     - 裁撤原 `§0.5`（`00:1011-1157`：OT-CFM 流匹配连续性 PDE、Euler 离散积分与 CFG，式 `0-24..26`、`E00-15..16`）→ 唯一归口 `06_tts-speech-generation.md` `§6.2`（迁入 `fig92`，拆散拼盘图 `fig05`）。
   - **章末收束**：在 `§0.3` 放一张 15 行《后续章节专用数学工具即时索引表》，明确告诉初学者“读完本章前两节即可无障碍进入第 1 章”。

2. **手术二：取消 `10a` 补丁号，重组第 `09`～`14` 章核心训练与部署生命周期**
   - 原动线“下游任务（Ch05–08）→ 全双工与线上运营计费（Ch09–10）→ 突然倒退回洗数据预训练（Ch10a）→ SFT/RL（Ch11）→ 流式量化部署（Ch12）”打断了“先训练出模型、再构建实时双工智能体与高并发服务”的工程因果链。
   - 重排后形成黄金闭环：**表征与架构（Ch01–04）→ 四大核心能力（Ch05–08）→ 数据工程与多模态预训练（新 Ch09）→ SFT、偏好对齐与音频 RL（新 Ch10）→ 全双工对话（新 Ch11）→ Voice Agent 生产工程（新 Ch12）→ 流式推理部署与端侧量化（新 Ch13）→ 评测基准、许可与选型总决（新 Ch14）**。
   - 原 `fig54_ch11_multistage_curriculum_mix.png` 与 `fig55_ch11_emilia_data_funnel.png` 及其 JSON 报告从 `codes/chapters/ch11/reports/` 迁回新 `codes/chapters/ch09/reports/`，彻底消除跨章借图。

3. **手术三：原 `18_multilingual-clinical-bioacoustics.md` 核心剥离归队**
   - **块 A（原 `18:24-120` 声调 $f_0$ 坍塌、赵元任五度标调半音不变性与 `ToneUnit` 残差声调保护）**：迁入 `03_neural-codecs-tokenizers.md` 新增小节 `§3.3.4 声调语言的低码率基频坍塌与保调分词设计`，随迁 `fig80`、`E18-01/02` → `E03-19/20`、`codes/chapters/ch18/core/tonal_codeswitch.py` 前半部与普通话四声对比 WAV。
   - **块 B（原 `18:121-172` 中英句内语码转换 BPE 碎片化、语种切换熵峰与混合错误率 MER）**：迁入 `05_asr-translation-speaker.md` 新增小节 `§5.2.4 多语种句内语码转换（Code-Switching）与混合分词对齐`，随迁 `fig80b`、`E18-03/04` → `E05-19/20` 与 `tonal_codeswitch.py` 后半部。
   - **块 C（原 `18:173-1110` 临床口吃/构音障碍/听诊器混杂、侵入式脑电 ECoG/SPARC 神经假体、鸟鸣鲸歌生物声学、DCASE 工业轴承异响）**：独立成新第 19 章 `19_clinical-neuro-and-scientific-acoustics.md`，开篇明确标定 `[★★ 跨学科选修]`，重绘导览图 `fig138` 为“人类病理 → 神经电生理 → 超声生态与旋转机械频带跨度图（`1 Hz – 150 kHz`）”。

### 4.3 `book_manifest`、代码目录与全仓 `548` 处交叉引用精确迁移账本

实测全仓静态引用扫描统计与自动化迁移清单如下：

| 受影响层级 | 精确盘点数量与文件分布（`HEAD 8028379` 实测） | 原子迁移执行方式与防断链措施 |
| :--- | :--- | :--- |
| Markdown 跨章链接与锚点 | `00_math-foundations` 被引 `93` 处（`29` 文件）；`10a` 被引 `77` 处（`26` 文件）；原 `09` 被引 `60` 处（`25` 文件）；原 `10` 被引 `81` 处（`26` 文件）；原 `11` 被引 `61` 处（`27` 文件）；原 `12` 被引 `64` 处（`30` 文件）；原 `13` 被引 `69` 处（`33` 文件）；原 `18` 被引 `43` 处（`15` 文件）——合计 **`548` 处路径引用**（另含原 `14–17, 19–21` 顺延引用约 `210` 处）。 | 编写一次性确定性迁移脚本 `scripts/migrate_w2_reorg.py`：使用**两阶段临时前缀（`__tmp_chXX_`）**同时替换双语 Markdown 链接、章内 `\tag{c-k}`、`<a id="eXX-YY">` 与正文公式/习题引用（防止 `09→11` 与 `11→10` 顺序覆盖污染）。 |
| 代码包与单测目录（`codes/chapters/` & `tests/`） | `ch10a → ch09`、`ch11 → ch10`、`ch09 → ch11`、`ch10 → ch12`、`ch12..17 → ch13..18`、`ch18 → ch19`（拆出 `tonal_codeswitch.py` 函数并入 `ch03/ch05` 并保留重导出别名）、`appendix_a/b/c` 包名保持语义化不变！对应的 `tests/test_codes_ch*.py` 共 `11` 个测试文件同步重命名 `import` 路径。 | 在 `codes/chapters/` 下采用两阶段 `git mv`，保留 `appendix_a/b/c` 物理目录名免受数字顺延影响；所有 CLI 模块入口 `python3 -m codes.chapters.chXX...` 与正文代码块命令同步批量替换并跑全量 `pytest` 验证。 |
| 清单与导航栏（`scripts/`） | `scripts/book_manifest.json:28-115`（`chapters` 数组 25 项 `file` 与 `html` 映射）、`scripts/language_bars.py`（`82` 份双语头部切换链接）、`codes/chapters/ch00/research/00..07_*.md`（章节对照表）。 | 先改 `book_manifest.json` 单一事实源，再运行 `python3 scripts/language_bars.py --sync` 一键刷新全部 82 份双语导航条。 |
| 静态站点外部旧书签兼容（`site/` & `site_en/`） | 原 `10a_*.html` 及顺延前的 `09_*.html`～`21_*.html` 旧文件名。 | 在 `scripts/build_site.py` 新增 `LEGACY_HTML_REDIRECTS` 字典（仅需为彻底消失的 `10a_data-engineering-and-multimodal-pretraining.html` 与 `18_multilingual-clinical-bioacoustics.html` 生成 12 行 `<meta http-equiv="refresh" content="0; url=...">` 轻量重定向页），确保外部历史链接零 404。 |

### 4.4 跨章 25%–35% 重复推导裁剪边界表

为根治同一公式在 3～5 章反复从头推导的冗余，全书确立**“单一主讲章完整推导 + 后继章不超过 3 行结论回指”**边界：

| 高频重复知识点 | 现存重复章节分布 | 唯一主讲归口章节（完整推导） | 其余章节裁剪规范 |
| :--- | :--- | :--- | :--- |
| 1. HTK vs Slaney 梅尔滤波器组 | Ch00 `§0.2.2`、Ch02 `§2.1`、App A `§19.2.2` | **Ch02 `§2.1`**（App A 仅留 2 行换算式） | Ch00 `§0.2.2` 仅讲通用三角频带聚合直觉，不展开两派历史标度分歧。 |
| 2. 1D 因果卷积感受野递推 $R_l$ | Ch00 `§0.2.3`、Ch02 `§2.2`、Ch03 `§3.3`、App A | **Ch00 `§0.2.3`**（推导通用递推式 `0-11`） | Ch02 与 Ch03 直接引用式 `(0-11)` 代入具体编码器层表，不再重证归纳步。 |
| 3. GQA 注意力与 KV 缓存字节账本 | Ch00 `§0.2.4`、Ch04 `§4.4`、Ch12 `§12.1`、App A | **Ch04 `§4.4`**（双流 KV 结构）；**新 Ch13 `§13.1`**（HBM 并发上限） | Ch00 仅推标准缩放点积注意力；新 Ch13 直接调用 Ch04 单 token KV 公式算带宽。 |
| 4. VQ-VAE 直通估计 STE 与 RVQ | Ch00 `§0.3.1`、Ch03 `§3.1`、App A `§19.4` | **Ch03 `§3.1`** | 从 Ch00 完全移除。 |
| 5. FSQ / LFQ 无查表混合进制量化 | Ch00 `§0.3.2`、Ch03 `§3.2`、原 Ch18 `E18-02`、App A | **Ch03 `§3.2`**（App A `E20-04` 专考偶数预平移陷阱） | 从 Ch00 完全移除。 |
| 6. 多码本对角 Delay Pattern | `00a`、Ch00 `§0.4.2`、Ch04 `§4.1`、原 Ch09 `§9.3` | **Ch04 `§4.1`** | 从 `00a` 与 Ch00 移除；新 Ch11（全双工）仅以 2 行说明 Moshi $\Delta_{\mathrm{ac}}=1$ 特例。 |
| 7. 3D `TMRoPE` 物理时钟对齐 | Ch00 `§0.2.4`、Ch04 `§4.3.2`、原 Ch17 `§17.1` | **Ch04 `§4.3.2`** | 从 Ch00 移除；新 Ch18（数字人）仅讨论硬件摄像头晶振 PTS 漂移对齐。 |
| 8. CTC 路径折叠与前向后向梯度 | Ch00 `§0.4.1`、Ch05 `§5.1`、App A `E19-11` | **Ch05 `§5.1`** | 从 Ch00 完全移除（`fig144` 迁入 Ch05）。 |
| 9. OT-CFM 直线流匹配与 CFG | Ch00 `§0.5`、Ch06 `§6.2`、Ch08 `§8.1`、App A | **Ch06 `§6.2`** | 从 Ch00 完全移除；Ch08 仅讲音频/音乐双条件 `Dual-CFG` 与曲率泛函增量。 |
| 10. Emilia 六阶段野生音频清洗漏斗 | 原 Ch10a `§10a.3`、原 Ch11 `E11-04/05` | **新 Ch09 `§9.3`** | 从新 Ch10（原 Ch11）移除重复的 Emilia 漏斗练习，聚焦 SFT 指令质量过滤。 |
| 11. 温度缩放混合采样与文本回放防遗忘 | 原 Ch10a `§10a.5`、原 Ch11 `§11.1` | **新 Ch09 `§9.5`**（预训练配比）；**新 Ch10 `§10.1`**（微调 LoRA 防遗忘） | 新 Ch10 不再重复推导温度缩放采样幂次公式，仅讲 SFT 期 `MoLoRA` 与回放阈值。 |
| 12. 均匀量化步长与 SQNR 6.02 dB/bit | Ch00 `§0.1.2`、原 Ch12 `§12.3.1`、原 App C `§21.6` | **Ch00 `§0.1.2`**（PCM 信号级）；**新 Ch13 `§13.3.1`**（权重/激活每通道量化） | 新 Ch13 用 1 句回指 Ch00 $6.02\ \mathrm{dB/bit}$ 基线，直接切入离群值峰度与每通道缩放。 |

<a id="part-5"></a>

## 第五部分：初学者 A/B/C 分档章节改造清单、朴实文风、符号铁律 N1–N9 与双语对齐

### 5.1 全书 25 章 + 手册 + 实验室初学者友好度（A/B/C）逐章破障清单

评级标准：**`A` 可直接顺读** / **`B` 需前置补充或局部跳步** / **`C` 初学者会直接卡住**。改造目标是将全部 **`6` 个 `C` 档章清零**，全书达到 `A` 档为主、高阶选读章达标清晰 `B→A` 档。

| 新章序（旧章号） | 当前分档 → 目标分档 | 初学者具体卡点定位（基于 `HEAD 8028379` 文件:行号） | 针对性破障改造动作 |
| :--- | :---: | :--- | :--- |
| `00_overview` | `B → A` | `:374` 首日命令跑空不存在的 `first_omni_lab.py`；封面 SVG 首屏抛 `MTP` 且 `<320 ms 让话` 错。 | 落地 `first_omni_lab.py` 与 `pyproject.toml`；简化封面 SVG 为三步零缩写大图并修妥 `150 ms 让话`。 |
| `00a_quickstart` | **`C → A`** | `:105, 244, 302` 未讲自回归就抛“每级错开 $\Delta=1$ 帧”，把生成端阶梯延迟安在纯 RVQ 编码上；全篇无图。 | 改为打印单帧真实积攒缓冲 `20 ms → 80 ms`；增补 1 张“四元音合成 → Mel → RVQ 重建听感”单行微图。 |
| `00_math-foundations` | **`C → A`** | `1,575` 行前置高墙轰炸 CTC 梯度证明与流匹配 PDE；`:378` 混淆 NOLA 与 COLA 致练习 `hop=250` 失效；`:504` Mimi 拓扑颠倒。 | 砍除 60% 抢跑推导压至 `~620` 行；厘清带除法的 WOLA 仅需 NOLA $W_2[n]>0$，练习改对比 `hop=160 vs 400`。 |
| `01_problem-definition` | `A → A` | 叙事流畅；仅 `:161` 漏标 `NeuCodec 16 kHz` 输入采样率，`E01-05` 照抄正文表。 | 补标 `NeuCodec 16 kHz 输入 (320×)`；`E01-05` 换算 `MOSS-Audio-Tokenizer` 与 `WavTokenizer`。 |
| `02_acoustic-frontends-ssl` | `B → A` | `:331, 339` 跳过 32 层注意力硬拼 `Voxtral Realtime` `2,000 点` 伪感受野；`:712` 误写 `Qwen3-Omni` 用 `Qwen-ViT`；双反射旋转直觉略跳步。 | 修正 `Voxtral` 为 2 层 Stem `65 ms` + 32 层 `15 s` 注意力 + `4×` 帧拼接 MLP；补 3 行双反射得旋转几何直观。 |
| `03_neural-codecs-tokenizers` | `B → A` | `:347` Mimi `4,944` 与图 10 `4,950` 打架；`:378` 混淆索引与连续特征形状；融入原 `§18.1a` 前缺中文保调警示。 | 统一 Mimi 25 Hz 10 层 SEANet `4,280 点 (178.33 ms)`；分标 `ID:(B,8,12.5T)` 与 `ẑ:(B,512,12.5T)`；在 `§3.3.4` 无缝融入普通话四声 $f_0$ 坍塌试听。 |
| `04_multistream-omni-architectures` | **`C → A`** | `:304, 318`、`fig102`、`Lab 2` 把 `Qwen2.5-Omni` 全套旧规格安在 `Qwen3-Omni` 上；`:637` 错贴闭源分数；英文 `:570` 误译 `audio-only`。 | 正面拉通 `2.5 → 3 → 3.5-Omni` 三代时钟（`40 → 80 → 160 ms`）与桥接演进；重绘 `fig102/24`；修正英文 `tri-modal` 与 `E04-18` `30 s` 上限。 |
| `05_asr-translation-speaker` | `B → A` | `:214` 与 `fig104` 写错 `Qwen3-ASR` 编码器，滑窗 `Q-Former 64Q` 算成 3.7 倍膨胀；7 处 `#### 第X步` 刷屏。 | 修正 `fig104` 为 `0.33s 窗 × 1Q`；并入原 `§18.1b` 中英语码转换与第 0 章迁入的 `fig144`；隐去 7 处模板标题。 |
| `06_tts-speech-generation` | **`C → A`** | `:259` 引导初学者玩 `Lab 3` 建立直觉，但 `lab03:329` 暗乘 `0.24` 致 `w_cfg=1.0` 亮黄灯报错，纸笔算单步 Euler 对不上坐标。 | 彻底移除 `Lab 3` 暗箱缩放并锚定真实目标流形 `XC`；并入第 0 章迁入的 `fig92`，使正文手算与实验室像素级吻合。 |
| `07_audio-understanding-reasoning` | `A → A` | `:45, 56` 裸写温度 `T` 违反 `N5`；`fig37/38a/39` 玩具曲线挂真模型名未标示意；`E07-01` 照抄正文 `B=2` 原数。 | 统一记 $T_{\mathrm{temp}}$；仿真图加注 `（机理仿真）` 去真模型名；`E07-01` 升级为 $B=3$ 难负例对比。 |
| `08_music-sfx-av-generation` | `B → A` | `:556` 错写 `PE-AV`（应为 `PE`），`fig115` 残留 `+ CFG`；`:633` 刚禁 `SI-SDR` 紧接着 `fig44a` 画 `SAM Audio 25 dB SI-SDR`。 | 更正为 `PE` 并删 `fig115` `+ CFG`；`fig44a` 改绘原论文真实 `SAJ Overall` 评分；调正 `fig40/41` 图号。 |
| 新 `09_data-engineering...`（原 `10a`） | `B → A` | 原位置倒挂在部署计费之后；`:136, 210` 误导初学者把无音频版权的 `DuplexChat` 用于商用；`:134` `Emilia2` 采样率写反；仅 8 道题。 | 前移至模型训练起点；将 `DuplexChat` 移出商用洁净栈，修 `Emilia2 44.1 kHz`；补齐至 12 道非重复练习并接管 `fig54/55`。 |
| 新 `10_sft-preference-and-audio-rl`（原 `11`） | `B → A` | `1,619` 行过长；`:683` 与 `fig57b` 误称波形 REINFORCE“声码器反传”；`:890` 把纯文本 `Step-Audio-R1.5` 写成语音播音腔。 | 移走重复的 Emilia 清洗题为全章减重 ~120 行；修正 `fig57b` 前向采样瓶颈表述；拆清 `Step-Audio-R1.5` 文本共情与 `StepAudio 2.5` 语音韵律。 |
| 新 `11_full-duplex-dialogue`（原 `09`） | `B → A` | `:441, 502` 混淆 `PersonaPlex` 合成版 `70 ms` 与开源版 `170 ms`、错用 `W=3000`；`:569` 误标 `SALMONN-omni L3`；12 处 `#### 第X步`。 | 重绘 `fig48`（$W=2048 \to 139.84\ \mathrm{s}$），补齐真实超参；`SALMONN-omni` 归回 `L2`；消除 12 处模板标题。 |
| 新 `12_voice-agent-engineering`（原 `10`） | `B → A` | `:382` 混淆 Gemini Live 标准与扩展思考 `NON_BLOCKING`；`:608, 1210` 漏算 `gpt-live-1.1` 后端费、高估视频 token；`fig50a` 虚构 `Gander 290 ms`。 | 拆为 2 行 API 模式对照小表；修正 `fig52` 双层计费与 `70 tok/frame` 视频税；删去 `Gander 290 ms` 未核实瀑布；消除 8 处模板标题。 |
| 新 `13_streaming-serving-edge`（原 `12`） | `B → A` | `:359-367` 沿用 `2609.26823v1` 已撤改结论且 `fig63` 与 `Lab 6` 反号；`RTX 4090 / M4 Max` 算力虚标；`:231` `426 s` 归因失真。 | 全栈对齐 `2609.26823v2`（`-3.71 pp`）；修正 `kv_cache_vram.py` 稠密算力；厘清 `fig125a` 单并发流式 vs 高并发解耦；调正 `fig61-63` 顺序。 |
| 新 `14_evaluation-benchmarks...`（原 `13`） | `A → A` | `:333, 442, 541` `Qwen3-ASR-1.7B` 三套 RTFx 自相矛盾；`fig67` 标题劈词且漏绘 `Cohere Transcribe 2` 与 `MOSS`；`:390` 混填变体分数。 | 统一 H200 `836×` 口径并更新 `E14-13`；重绘 `fig67` 四象限最新同口径前沿；严守未测项 `N/A`。 |
| 新 `15_spatial-array...`（原 `14`） | **`C → A`** | `fig153b` 与 `fig70a` 把正左 `+45°` 画在右侧，与耳机试听左耳发声左右颠倒；18 处 `#### 第X步` 全书最密；`:455` 破戒裸写 `W`。 | 镜像修正 `fig70a`（`set_theta_direction(1)`）与 `fig153b`，删 `:494` 免责补丁；清除 18 处模板标题；全章统一写 $W_{\mathrm{FOA}}$。 |
| 新 `16_continuous-and-diffusion...`（原 `15`） | `B → A` | `:403` 用 $\tau=0$ 表示洁净 token 与全书 `N2` 相反；`§15.4` 连续时间 ELBO 对初学者坡度陡；锁表漏锁 4 仓。 | 显式改记 $\tau_{\mathrm{mask}} = 1-\tau$；在 `§16.4`（`★★` 选读）入口加 4 行直觉摘要框；`SOURCES.lock.json` 补锁 4 仓。 |
| 新 `17_safety-watermarking...`（原 `16`） | `A → A` | `:639` 漏加州 `AB 853` 延期修正案；代码漏 `SB 942` 分支且将欧盟自愿双层水印判为法定违法；`fig77_en` 错译 `Turn`。 | 修妥 `2026-08-02` 与 `privacy_fingerprint.py` 分级告警；补 `ASVspoof 5` `minDCF/C_llr` 说明；`fig77_en` 改 `Passes`。 |
| 新 `18_embodied-av-avatars...`（原 `17`） | `B → A` | `fig136` 把 `EBU R37 [-60,+40] ms` 错标为 `ITU-R BT.1359` 且压线；代码与正文正负号相反；15 处 `#### 第X步`；英文少 `223` 行。 | 正名 `EBU R37` 并统一正号为“音频超前”；清除 15 处模板标题；补齐英文版完整习题推导步骤。 |
| 新 `19_clinical-neuro...`（原 `18.2–18.4`） | **`C → B+`** | 原章硬塞五门学科且把中文声调流放终章；剥离 `§18.1` 后先修门槛仍跨医学/BCI/机械。 | 明确挂牌 `[★★ 跨学科选修]`，为每节配独立 5 行零背景物理导引卡（口吃阻塞 vs 换气、皮层运动区 → 声道肌肉、轴承外圈冲击频率），补引 2023 *Nature* 双奠基作。 |
| 新 `20_appendix-symbols-math`（原 `19`） | `A → A` | `E19-01` 与第 0 章第三次重题；`:992` 自身未守 `N6` 写了 `S=9, D=0, I=4`。 | `E20-01` 升级为 `log(softmax)` vs `log_softmax` 浮点下溢陷阱；统一 `N_S, N_D, N_I`。 |
| 新 `21_appendix-guide`（原 `20`） | **`C → A`** | 开篇 `fig141` `L1–L6` 层级与紧接着的正文 `:243-288` 及 `cascade_triage.py` 全部错位一位，按图查表必迷路。 | 完全重绘 `fig141` 严格对齐正文六层定义与 MathText 符号；将 4 道重复算术题改为线上故障日志归因题。 |
| 新 `22_appendix-advanced-math`（原 `21`） | `B → B+` | `:757` 分母 $2^B-1$ 与代码 $2^B-2$ 不一致致 2-bit `-0.03 dB` 反常；混淆 HAWQ-V2 与 GPTQ；`fig142` 连线错；`0` 道练习。 | 修满 $2^B$ 电平量化与 HAWQ-V2/GPTQ 对比；修 `fig142` 跨章路由；将 `verify_gate3.py` 6 个验证器封装为 `E22-01..06`。 |
| `HB-00..07` + `Lab 1..6` | `B/C → A` | `HB-02` 删金额/依赖报错、`HB-04` 行号偏 300+ 行、`HB-05` 虚构陷阱、`HB-06/07` 残留 6 项旧 `P0`、`Lab 2/3/6` 失真。 | 按 `P0-11, 14, 15, 17, 18, 19` 与 `P1-06, 07` 全量同步刷新，纳入 `verify_prose_claims` 自动门禁。 |

### 5.2 朴实平和文风治理：清除 60 处机械 `#### 第一步…第五步` 与提示词套话定位表

实查 `HEAD 8028379` 全书共残留 **68 处**（60 处四级标题 + 8 处粗体段首）生硬照搬 `AGENTS.md` 内部写作提示词的八股标签，逐章精确清理表如下：

| 章节文件（现行名） | 机械模板精确出现频次与代表行号 | 朴实平和改写示范（保留教学脉络，脱去口号外壳） |
| :--- | :--- | :--- |
| `02_acoustic-frontends-ssl.md` | `3` 处“撞上的第 X 堵墙”套话 | 改为平实技术转折，如将“撞上的第一堵墙：高频混叠”直接写为“直接降采样为何会引发高频混叠”。 |
| `03_neural-codecs-tokenizers.md` | `2` 处“撞上的第 X 堵墙” + 多处“一句话可证伪” | 将“一句话可证伪失效边界”改为平实的“适用前提与失效场景”。 |
| `04_multistream-omni-architectures.md` | `2` 处“撞上的第 X 堵墙” | 同上，直陈多码本自回归在序列长度与同帧条件相关性之间的矛盾。 |
| `05_asr-translation-speaker.md` | `7` 处 `#### 第[一二三四五]步` | 融为自然段落，仅在公式推导较长处保留具体语义小标题（如 `#### 前向—后向变量递推与对数几率梯度`）。 |
| `09_full-duplex-dialogue.md` | `12` 处 `#### 第[一二三四五]步` | 隐去步骤号，让物理动机 → 2 帧手算例 → 状态转移方程一气呵成连贯叙述。 |
| `10_voice-agent-engineering.md` | `8` 处 `#### 第[一二三四五]步`（如 `:277-321`） | 删去四级步骤头，图示导读直接紧贴 `![图50...]` 下方以简明列表呈现。 |
| `12_streaming-serving-edge.md` | `8` 处 `#### 第[一二三四五]步` | 改为贴合硬件物理的具体语义小标题（如 `#### 算术强度推导与 H100 并发上限手算`）。 |
| `14_spatial-array-enhancement-bridge.md` | **`18` 处** `#### 第[一二三四五]步`（全书密度最高，如 `:77-155`） | 全章三节连续三次机械复读五步标题，全部脱去“第 X 步”外壳，恢复流畅的声学物理叙事。 |
| `17_embodied-av-avatars-gui-agents.md` | **`15` 处** `#### 第[一二三四五]步`（`:47-111, 127-194, 512-557` 三轮一字不差刷屏） | 彻底合并过碎的四五行的“第二步/第四步/第五步”微型小节为连贯正文段落。 |

### 5.3 全局符号铁律 `N1–N9` 跨章冲突细目与自动化 Lint 规则

对照附录 A（`chapters/19_appendix-symbols-math.md:27-35`），全书 9 条铁律的具体违规位置、整改标准及拟加入 `scripts/style_lint.py` 的自动化守护规则汇总如下：

| 铁律 | 附录 A 规定（`19:27-35`） | 实测违规文件:行号与冲突原文 | 统一修法与 `style_lint.py` 自动检测规则 |
| :---: | :--- | :--- | :--- |
| `N1` | STFT 帧号用 $\ell$，**不得与网络层号 $\ell_{\mathrm{lyr}}$ 混写** | `02:261`（`第 \ell 层`）、`03:583`（`K_\ell, d_\ell 的第 \ell 层`）、`07:552`（`第 \ell 层 \mathbf{H}^{(\ell)}`）、`21:757`（`\Delta_\ell(B_\ell)`） | 网络层索引统一用 $l \in \{1,\dots,L_{\mathrm{lyr}}\}$；`style_lint` 检测 `第\s*\$\\ell\$\s*层`。 |
| `N2` | 流/扩散时间 $\tau\in[0,1]$ **默认 $\tau=0$ 噪声 → $\tau=1$ 数据** | `15:403`（`\tau = 0 是洁净 token，\tau = 1 是全掩码态`）、`21:239`（`记 \tau=0 为原始洁净 token`） | 离散扩散前向掩码时间统一改记为 $\tau_{\mathrm{mask}} = 1 - \tau$，守住全书 $\tau$ 方向唯一性。 |
| `N3` | 词表须带下标 $V_{\mathrm{txt}}, V_{\mathrm{aud}}, V_q$；二值掩码记 $\mathbf{m}_{\mathrm{bin}}$ | `00:806, 807, 826` & `03:284`（裸写 `隐式词表 V = 4^8`）；`concept_part3.py:1061`（`fig124` 裸写 `$m_t = 0$`） | 统一改为 $V_{\mathrm{FSQ}}$、$V_q$ 与窗口掩码 $m_{\mathrm{win},t}$。 |
| `N4` | 双流上标**统一用 $^{(\mathrm{usr})}, ^{(\mathrm{sys})}$，禁用 $u,s$** | `09:406`（`\tilde{c}^{(s)}_{t,q} ... s \in \{\mathrm{sys},\mathrm{usr}\}`，与 `02:389` K-means 步数 $z_t^{(s)}$ 撞车） | 角色占位符由 $(s)$ 改为 $(\mathrm{role})$。 |
| `N5` | **不得裸写无下标的 $T$ 表示温度**（须用 $T_{\mathrm{temp}}, T_g, T_{\mathrm{mix}}$） | `07:45, 56`（`温度对比（T = 0.07 vs T = 1.0）`） | 统一改为 $T_{\mathrm{temp}} = 0.07$ 与 $T_{\mathrm{temp}} = 1.0$；`style_lint` 扫描 `温度.*?\bT\s*=`。 |
| `N6` | 全景声压力通道**恒记 $W_{\mathrm{FOA}}$**；WER 编辑数记 $N_S, N_D, N_I$ | `14:455, 507, 976, 1093`（裸写 `[W, Y, Z, X]`）；`19:992`（裸写 `S=9, D=0, I=4`） | 全书公式与附录统一改为 $[W_{\mathrm{FOA}}, Y, Z, X]^\top$ 与 $N_S, N_D, N_I$；`style_lint` 拦截公式内 `\[W,\s*Y,\s*Z,\s*X\]`。 |
| `N7` | 显存/内存采用二进制 `KiB/MiB/GiB`，**禁混用十进制 `GB`** | `08:273`（`显存 <4 GB`）、`09:392`（端侧内存混写 `GB`） | 统一换算或并列标注二进制 `GiB`（如 `< 3.73 GiB (4 GB)`）。 |
| `N8` | **数学公式 `$...$` 内禁止任何中文汉字** | `01:793`（`$1 - \text{保留率}$`）、`02:10`（`$\xrightarrow{\text{轴转置}}$`）、`02:129`（`$\log(\text{声带细锯齿}...)$`） | 中文全部移出 `$...$` 定界符；在 `style_lint.py` 的 `_math_ranges` 检查中将公式内 `[\u4e00-\u9fff]` 升为 `HARD` 错误。 |
| `N9` | 离散音频 token 默认 `(B, T, Q)`，Log-Mel 默认 `(B, B_mel, L_stft)` | `03:378`（`(B, 8, 12.5T)`）、`05:214`（`[B, 500, 80]`） | 引述外部库码本优先/帧优先形状时必须显式标注轴名 `(B, Q=8, T)` 并在接入点注明 `swapaxes(1,2)`。 |

### 5.4 中英双语深度等价对齐修补清单

1. **清除英文版内部编纂脚手架代号**：删除 `chapters_en/00_math-foundations.md:776` 的 `Following global notation N3`，改为自包含数学定义；将英文 `:1200` 比中文 `:1180` 多出的 `Gated DeltaNet`、`Gumbel-Softmax` 与 5 个精确 `#sec-x-y` 超链接反向补齐至中文版。
2. **补齐英文第 17 章（新第 18 章）缺失的 `223` 行习题推导与空行排版**：逐题比对 `chapters/17`（`1,302` 行）与 `chapters_en/17`（`1,079` 行）的 `E17-01`～`E17-12` 折叠答案块，将英文版被简略跳过的中间代数代入步骤与表格空行完整补齐。
3. **英文配图专业译名纠偏与示例本地化**：
   - `scripts/figure_en_translations.json`：将 `fig77` 的对话轮次误译 `Turn` 更正为 `Re-encoding Passes`；将 `fig142` 的 `Stage-3 Toolbox` 更正为全书统一的 `Gate-3 Math Unification`。
   - `figures_en/fig105` 与 `figures_en/fig108`：将英文图中直接残留的中文汉字/拼音玩具例替换为英文母语读者熟悉的流式子词重排（`"recog..." → "recognize"`）与英文 TTS 文本归一化死穴（`"$12.50"`, `"Dr."`, `"read"` 过去式异读）。
   - `scripts/make_figures_en.py`：修复概念图翻译替换文本后跳过字号协同重算（`fit_box_fontsize`）的缺陷，消除英文概念图框内字号忽大忽小与混用字重问题。

<a id="part-6"></a>

## 第六部分：全书图表逐图审查与重构清单（158 张 PNG + 6 张 SVG + 6 座实验室）

### 6.1 图表视觉重构四条铁律

1. **单图单主旨、砍掉框内字墙**：概念图每个节点框最多不超过 `2` 行短词（`<= 14` 汉字），严禁把整段正文抄进圆角框；凡能用二维几何对齐、色块长度缩放或哑铃落差直接让眼睛“看见”机理的地方，一律替换多框文字流程图。
2. **禁止中文双字词跨行硬劈**：修改 `scripts/quant_style.py` 的 `add_takeaway_suptitle`，限定顶部主标题单行 `<= 26` 汉字（超出部分下沉为浅灰副标题或按逗号语义换行），彻底消灭 `"帕\n累托"`（`fig67`）、`"滤\n波"`（`fig71`）、`"内\n存"`（`fig64`）孤字断词。
3. **全量 MathText 渲染、零裸露代码下划线**：严禁在任何 PNG 图表标签中直接打印裸 ASCII 下划线（如 `p_t`、`f_s`、`α_aud`、`RTF_hop`、`w_cfg`），必须统一包裹 `$...$` 由 Matplotlib MathText 渲染，并与附录 A `N1–N9` 符号保持 100% 一致。
4. **实测榜单图与机理仿真图强制隔离**：100% 取自一手论文实验表的图统一标明 `（YYYY-MM 论文/榜单快照）` 并直连 `2026-12.json`；由解析公式或合成信号生成的机理图必须在标题显式标注 `（机理仿真）`，且图例严禁挂具体商业/开源模型版本号（防读者误引为论文实测分）。

### 6.2 首页 6 张 SVG + 全书 158 张 PNG 逐图问题诊断与替代画法清单

以下按模块完整覆盖全部 **6 张首页 SVG** 与 **158 张双语 PNG（`fig00`～`fig154` 含 `fig57b`、`fig80b`、`fig82b`）**：

#### （1）首页矢量架构图（`assets/readme/*.svg`，共 6 张）
| 图号 / 文件 | 位置 | 现存问题诊断 | 更简单清晰的替代画法（具体执行建议） |
| :--- | :--- | :--- | :--- |
| `course-cover` / `-en` / `-still`（4 张） | `README*` | **有误且过满**：右下 `<320 ms 让话` 错（应为 `150 ms`，见 `P0-06`），首屏抛未定义 `MTP`，三栏塞入 20+ 名词。 | 简化为单横轴**“连续声波 → 12.5 Hz 多码本主干 → 全双工实时声波”三步大图**，修为 `150 ms 让话` 与 `多码本并行头`。 |
| `duplex-compare` / `-en`（2 张） | `README*` | 上下时间轴对比级联 `1150 ms` 与原生全双工 `320 ms 首响 / 150 ms 让话` 直观有效，仅右侧小字略挤。 | 保留双时间轴构图，右侧精简为 `首响 320 ms` 与 `打断 150 ms` 两枚大字号胶囊标签。 |

#### （2）入门与问题定义模块（`00_overview`、`00_math-foundations`、`01_problem-definition`，共 19 张 PNG）
| 图号 | 现行章（新章去向） | 现存问题诊断 | 更简单清晰的替代画法（具体执行建议） |
| :--- | :--- | :--- | :--- |
| `fig00` | `00_ov` | 四象限知识地图清楚，但框内说明字偏密。 | 改为**左→右四阶段地铁线路图**（信号底座 → 架构与任务 → 训练对齐 → 双工与部署），每站只留新章号与 4 字主题。 |
| `fig143` | `00_ov` | A/B/C 三条学习路线分流清楚，副文本略碎。 | 保留三泳道，删去节点内文件 KB 数与题数副文本，更新为方案 A 新章号。 |
| `fig88` | `Ch00` | Gate 通关图未能缓解原 166 KB 正文压迫感。 | 随第 0 章瘦身改为**“20 分钟最小必读（实线）vs 按需回查锚点（虚线）”双层书签卡**。 |
| `fig01` | `Ch00` | 采样与混叠折叠频率对比清晰无误。 | 保留时频双子图，在 $f_{\mathrm{Nyq}}$ 处加一条醒目的红色镜面反射折线箭头。 |
| `fig89` | `Ch00` | 海森堡时频测不准矩形砖块直观。 | 保留单面板时频网格，去掉外围长句文字框，直接在宽窗/窄窗砖块上标 `25 ms × 40 Hz`。 |
| `fig02` | `Ch00` | **图文自相矛盾（`P0-08`）**：标题写 75% COLA，图 `(a)` 却画 60% 重叠波动曲线配 `5.3e-17` 误差。 | 左图同轴并排画 `75% 常数 1.5（COLA）` 与 `60% 波动 > 0（NOLA）` 两条线点明“分母不触零即完美重建”；右图保留稀疏 Mel 三角组。 |
| `fig145` | `Ch00` | 居中非因果 vs 左填充严格因果 1D 卷积直观。 | 保留双行时间格，用红色半透明遮罩高亮“偷看的未来帧（Lookahead）”。 |
| `fig03` | `Ch00` | **数据失实（`P0-09`）**：右图 `(b)` 把注意力后的下采样算进 Mimi“进入注意力前”感受野。 | 砍掉易跨章打架的模型对比横柱 `(b)`（归口第 2/3 章），单留一张**步长乘积 vs 空洞扩张感受野增长阶梯图**。 |
| `fig90` | `Ch00` | MHA / MQA / GQA 头分组连线清晰。 | 保留三列映射块，底部直接加一行 KV 显存比例条（`100% → 25% → 12.5%`）。 |
| `fig04` | `Ch00` | RoPE 旋转与长序列 KV 线性膨胀清楚，左半矩阵式略抽象。 | 左半改为纯几何**二维表盘双指针随位移保持夹角 $(n-m)\theta$ 不变**示意图，右半保留 KV 斜线。 |
| `fig91` | `Ch00 → 迁入 Ch03` | RVQ 逐级残差矢量逼近 vs FSQ 规则网格吸附对比极佳。 | 随 `§0.3` 去重迁入第 3 章开篇；在 FSQ 偶数级边界补标半宽预平移示意。 |
| `fig144` | `Ch00 → 迁入 Ch05` | CTC 网格多对一路径折叠（`"book"` 空白隔断）非常直观。 | 迁入第 5 章 `§5.1` CTC 首次登场处；仅高亮 `b-o-o-k` 与 `b-o-ε-o-k` 两条对比路径。 |
| `fig92` | `Ch00 → 迁入 Ch06` | 弯曲扩散轨迹 vs OT-CFM 直线速度场对比直观。 | 迁入第 6 章 `§6.2` 流匹配节开篇；删去图底重复公式小字。 |
| `fig05` | `Ch00 → 拆散裁撤` | 把毫不相干的 CTC 前向概率与 OT-CFM 二维积分硬拼在一张图里。 | **拆散消解**：左半并入第 5 章 CTC 数值验证，右半由修复后的第 6 章 `fig31 + Lab 3` 完整承接。 |
| `fig93` | `Ch01` | 五类语音/全模态系统边界清楚，嵌套框略绕。 | 改为极简 **5 行模型类别 × 4 模态（文/音/视/双工音频输出）打勾矩阵图**。 |
| `fig06` | `Ch01` | 速率阶梯与帧缓冲双曲线 $1/f_r$ 洞察深刻。 | 保留双子图，在 `(a)` 为 `NeuCodec` 补标 `16 kHz 输入` 口径（`P0-09`）。 |
| `fig07` | `Ch01` | 多模态上下文 token 爆炸曲线清晰。 | 保留曲线，加三条水平红虚线标出撞击 `32K / 128K / 1M` 上下文墙的对话分钟数。 |
| `fig94` | `Ch01` | A–F 六大范式拓扑全览，6 宫格文字偏挤。 | 统一用三色极简积木块（绿=编码器、蓝=LLM、橙=声码器）表达拓扑，删去框内整句描述。 |
| `fig08` | `Ch01` | 文本 vs 语音输入准确率断崖（“语音税”）清晰。 | 改为**水平哑铃落差图**：左点文本分、右点语音分，中间红线直标 `-68.7 pp` 落差，视觉冲击力翻倍。 |

#### （3）前端、编解码与全模态主干模块（`Ch02`～`Ch04`，共 27 张 PNG）
| 图号 | 所在章 | 现存问题诊断 | 更简单清晰的替代画法（具体执行建议） |
| :--- | :--- | :--- | :--- |
| `fig95` | `Ch02` | 波形 → Fbank → SSL → Adapter → LLM 张量流清晰。 | 在每级箭头上方画等比例缩短的时间色带直观体现 `16000 → 100 → 50 → 12.5` 压缩比。 |
| `fig09` | `Ch02` | HTK 与 Slaney 梅尔滤波器组差异清楚，左右双图略占版面。 | 合并为**单图双色半透明叠加**，低频斜率与高频等面积抬升一眼可辨。 |
| `fig10` | `Ch02` | **数据失实（`P0-09`）**：Mimi 画成 `206.25 ms`（与第 0/3 章 `206.0 ms` 打架且漏残差层）。 | 统一修正真实卷积链后，改用**水平时序甘特条**画“单帧步长（深色）+ 历史感受野（浅色左延）+ 未来前瞻（红色右探）”。 |
| `fig96` | `Ch02` | HuBERT 掩码预测聚类 vs BEATs 迭代声学分词器清楚。 | 保留双循环简图，外围说明收束为 `① 聚类产伪标签 → ② 掩码交叉熵` 两步序号。 |
| `fig11` | `Ch02` | SSL 各层对音素 vs 说话人 K-means 纯度分层曲线清晰。 | 保留双曲线，直接在峰值处标 `浅层留声纹（L3-4）` 与 `中高层聚语义（L9-11）`。 |
| `fig97` | `Ch02` | **归属有误且呈五列字墙（`P0-10`）**：`Voxtral Realtime` 与 `Qwen3-Omni` 被错放入第 ② 列池化。 | 将 `Voxtral` 移回第 ① 列帧拼接；删掉五列长段落，每列只画 **4 个输入帧小方块如何合并为 1 个输出方块** 的几何连线。 |
| `fig12` | `Ch02` | 投影器压缩比与 WER 权衡曲线清楚。 | 保留散点折线，高亮 `12.5 Hz` 收敛甜点区。 |
| `fig13` | `Ch02` | 编码器帧率与首帧等待分布直观。 | 在 `6.25 Hz (160 ms)` 处补入真实旗舰 `Qwen3.5-Omni AuT`（`P0-11`）。 |
| `fig98` | `Ch03` | VQ 最近邻不可导 + STE 直通复制讲清了核心，文字偏多。 | 简化为上下双轨：上轨黑实线“前向 `argmin` 查表”，下轨红虚桥“反向 `∂L/∂z_e ← ∂L/∂z_q` 架桥直通”。 |
| `fig14` | `Ch03` | RVQ 残差能量按级指数衰减清晰。 | 保留衰减主曲线 + `Q=1, 4, 8` 波形局部拟合小插图。 |
| `fig15` | `Ch03` | VQ 死码坍缩 vs FSQ 近 100% 均匀利用率对比鲜明。 | 仅保留左侧码本频率排序阶梯曲线（单图已完全讲透，省去右柱）。 |
| `fig99` | `Ch03` | **张量形状标错（`P1-08`）**：混淆离散索引 `(B, 8, 12.5T)` 与解码连续特征 `(B, 512, 12.5T)`。 | 量化出口标 `ID: (B, Q=8, T)`，码本求和出口标 `ẑ: (B, D=512, T)`，保持 Split `1+7` 双支路清晰构图。 |
| `fig16` | `Ch03` | 码率–PESQ 帕累托图清楚，但 `XY-Tokenizer (2.41)` 与论文 `2.49` 不一且原出场晚于 `fig17`。 | 调至 `fig17` 之前恢复正序；改为脚本直读 `2026-12.json`（`XY-Tokenizer 2.49`、`MOSS 3.41`），实心=因果流式、空心=离线。 |
| `fig17` | `Ch03` | Mimi 三档码率频谱高频恢复对比直观。 | 排在 `fig16` 之后；频谱图用白虚框圈出 `4–8 kHz` 擦音恢复带。 |
| `fig100` | `Ch03` | 因果流式 Code2Wav vs 块状双向 DiT 声码器对比清晰。 | 保留上下滑窗块时序对照图。 |
| `fig18` | `Ch03` | 无 OLA 块边界相位跳变爆音 vs 汉宁窗互补 OLA 平滑波形极直观。 | 原样保留（配试听 WAV 教学效果极佳）。 |
| `fig19` | `Ch03` | 因果声码器与多步 DiT 首包延迟 vs 音质权衡清楚。 | 改为单面板 `首包延迟 ms × UTMOS` 二维散点，比双柱状图更简洁。 |
| `fig20` | `Ch04` | 多码本 Delay Pattern 对角阶梯展开直观。 | 保留时间 × 码本棋盘格，斜对角同物理帧涂同色。 |
| `fig101` | `Ch04` | 展平、对角延迟、RQ 双塔、并行多头四范式 2×2 棋盘格极清晰。 | 保留 2×2 棋盘格，每格右上角仅留 `总步数` 与 `跨帧延迟` 两枚徽章。 |
| `fig146` | `Ch04` | **模型归属标错（`P1-08`）**：把 `GLM-4-Voice` 的 `13:26` 固定排程标给了 `Step-Audio-2`。 | 改为上下双条对比：上条 `GLM-4-Voice（固定 13 文 : 26 音块）`，下条 `Step-Audio-2 / Qwen3.5 ARIA（语义自适应动态交错）`。 |
| `fig102` | `Ch04` | **核心架构画错且呈流程图字墙（`P0-11`）**：把 `Qwen2.5-Omni` 全套旧特征画在 `Qwen3-Omni` 上。 | 重绘为极简两代演进图：左缩略框 `2.5-Omni（文本+顶层隐态双轨, 40 ms）` → 右主框 `3-Omni（SigLIP2 + 80 ms [24,20,20], 仅离散文本+多模态特征直连 MoE Talker + 5L MTP）`。 |
| `fig21` | `Ch04` | `40 ms` 物理时钟轴多模态对齐直观，但误冠名 `Qwen3-Omni`。 | 标题正名为 `Qwen2.5-Omni 40 ms 物理时钟网格（Qwen3-Omni 升级为 80 ms 1:1 网格）`，构图保留。 |
| `fig103` | `Ch04` | 3D `(t,h,w)` TMRoPE 立方体直观，但图内混排裸 `p_t` 与斜体 `$p_t$`。 | 全部改用 MathText `$p_t, p_h, p_w$`，砍掉右侧冗余旋转矩阵公式框。 |
| `fig152` | `Ch04` | 混合 Gated DeltaNet（3:1 全注意力）省 KV 缓存机理清楚。 | 简化为 **4 层一循环彩色积木柱**（3 层定长状态盒 + 1 层滑窗/全局 KV 盒），删框内密字。 |
| `fig22` | `Ch04` | 双流 GQA KV 显存增长账本清楚。 | 保留堆叠面积图，加一条 `24 GiB 单卡可用红线` 标出最大无压缩通话时长。 |
| `fig23` | `Ch04` | MoE 总参数 vs 激活参数（`30B-A3B`）带宽收益清晰。 | 合并为单张横条图（浅色总参条内嵌深色激活参条）。 |
| `fig24` | `Ch04` | **点位失实（`P0-12`）**：把闭源 `Flash` 分数绘成开源 `30B-Think` 制造假重合。 | 直读修正后的 `2026-12.json`：绘真实开源 `30B-Think (75.4, 88.8)`、`30B-Inst (77.5, 85.5)` 与闭源三角 `Flash (76.5, 89.5)`，用短箭头标出 `Inst → Think` 权衡。 |

#### （4）理解、生成与泛音频任务模块（`Ch05`～`Ch08`，共 33 张 PNG）
| 图号 | 所在章 | 现存问题诊断 | 更简单清晰的替代画法（具体执行建议） |
| :--- | :--- | :--- | :--- |
| `fig25` | `Ch05` | CTC 与 AED 不同信噪比错词特性清楚（合成仿真）。 | 标题加注 `（机理仿真）`，保留双曲线交叉图。 |
| `fig104` | `Ch05` | **两处硬伤（`P0-14`）**：`Qwen3-ASR` 错标 `0.65B 50Hz`；框 ③ `Window Q-Former (64Q)` 变成上采样。 | 框 ② 仅列 `50 Hz Whisper`（旁注 `Qwen3-ASR 180M/300M 直出 12.5 Hz`）；框 ③ 改为 `0.33s 窗 × 1Q → ~3 Hz`。 |
| `fig26` | `Ch05` | RNN-T / TDT 跳帧空白加速清楚（原出场与 `fig27` 倒置）。 | 调至 `fig27` 顺序对齐；在时间帧格上直接画绿色跨步跳帧弧线（一次跳过 3–4 静音帧）。 |
| `fig27` | `Ch05` | Open ASR 速度–精度散点清晰。 | 直连 `2026-12.json` 明确标注评测集版本（2026 9-Set `URGENT24`）。 |
| `fig28` | `Ch05` | LocalAgreement 流式前缀锁定率–延迟折中清晰。 | 保留单帕累托折线，标出 $n=2$ 甜点。 |
| `fig105` | `Ch05` | 流式稳定器前缀冻结清晰，但英文图 `fig105_en` 残留中文拼音。 | `fig105_en` 替换为英文流式子词重排示例（`"recog..." → "recognize"`）。 |
| `fig29` | `Ch05` | 同传 `wait-k` BLEU vs 平均滞后 AL 折中清晰。 | 保留单折线，标出 $k=3$ 工作点。 |
| `fig106` | `Ch05` | PIT 排列不变训练 vs SOT 按出场序串行转写对比极佳。 | 原样保留双声道重叠波形 + 输出序列对照构图。 |
| `fig30` | `Ch06` | 自回归 TTS 步级熵塌陷（复读）与熵爆炸（胡言）机理清楚。 | 保留单时间轴双分叉风险带。 |
| `fig107` | `Ch06` | AR 串行、OT-CFM 流匹配、MaskGCT 掩码并行三范式演化清晰。 | 保留三行时空演化格，右侧统一标出 NFE 步数。 |
| `fig147` | `Ch06` | F5-TTS Sway Sampling 偏置低 $\tau$ 时间步直觉好，流程图略繁。 | 改为一条 $[0,1]$ 时间轴上的**非均匀采样刻度尺（起点密、终点疏）**配轨迹曲率，一眼秒懂。 |
| `fig31` | `Ch06` | OT-CFM 积分步数 NFE（Euler vs Midpoint+Sway）权衡清楚。 | 保留双曲线，加一条 `16 步 Sway ≈ 32 步 Euler` 水平等质虚线。 |
| `fig32` | `Ch06` | CFG 过引导共振峰过冲削波频谱对比清晰（配 WAV 极佳）。 | 保留 $w_{\mathrm{cfg}} \in \{1.0, 2.0, 5.0\}$ 包络叠加单图。 |
| `fig33` | `Ch06` | `seed-tts-eval` WER vs SIM 散点前沿清晰。 | 直连 `2026-12.json`，统一注明 `SIM-o`（相对原声）或 `SIM-r` 口径。 |
| `fig108` | `Ch06` | TTS 前端文本清洗直观，但英文图 `fig108_en` 混有中文拼音例子。 | `fig108_en` 替换为 `"$12.50"`, `"St."`, `"read"` 英文规整示例。 |
| `fig109` | `Ch06` | 双人播客长对话换气笑声与跨句韵律衔接清楚。 | 精简为上下双说话人音轨 + 重叠笑声/呼吸色块，删外围长字框。 |
| `fig34` | `Ch06` | 发音检错 CAPT 的对数后验比 GOP 判决分布清晰。 | 保留正确发音与替音错误双密度交叉图。 |
| `fig35` | `Ch07` | CLAP 对称 InfoNCE 余弦相似度对角亮线矩阵直观。 | 保留热力矩阵，符号统一为 $T_{\mathrm{temp}}$（`N5`）。 |
| `fig110` | `Ch07` | LALM 音频描述与多轮问答管线清晰（与 `fig95` 略近）。 | 聚焦高亮“多音频片段时间戳锚点注入”差异模块。 |
| `fig36` | `Ch07` | MMAU × MMAR 推理榜单散点清楚，但 `Qwen3-Omni-30B-Think` 误用 `77.6`（`P0-12`）。 | 直读 `2026-12.json` 修正为 `75.4`。 |
| `fig37` | `Ch07` | **模拟伪装实测（`P1-05`）**：手写四类情感混淆矩阵未标出处。 | 标题显式加 `（机理示意混淆矩阵）`。 |
| `fig38` | `Ch07` | **模拟伪装实测（`P1-05`）**：左图手写 `<think>` 倒 U 曲线挂 `Step-Audio-R1: 83.6%` 并外推 `84.3%`。 | 左图改为 `无声学锚定 CoT vs MGRD 声学重锚定（机理仿真）` 去具体模型名；右图单画真实论文固定均分柱。 |
| `fig111` | `Ch07` | 纯文本长思考脱离声学证据 vs MGRD 回看声学帧对比极直观。 | 原样保留注意力回看热力连线构图。 |
| `fig39` | `Ch07` | 线性探针层间解码与稀疏自编码器（SAE）单义激活清晰。 | 标题加注 `（合成特征解耦仿真）`。 |
| `fig112` | `Ch07` | 音频激活打补丁（Activation Patching）因果定位关键层清晰。 | 保留干净流/污染流跨层替换三步简图。 |
| `fig113` | `Ch08` | 音频 DiT 块内 AdaLN-Zero 零初始化门控结构清楚。 | 保留单残差块纵向流，高亮初始化为 `0` 的 $\alpha$ 门控节点。 |
| `fig40` | `Ch08` | 直线 OT-CFM vs 高曲率轨迹少步截断误差（原排在 `fig41` 后倒置）。 | 调回 `fig41` 之前；聚焦画“音乐鼓点瞬态处高曲率导致 4 步 Euler 糊拍”。 |
| `fig41` | `Ch08` | 歌词清晰度与音乐美学 Dual-CFG 二维等高线直观。 | 排在 `fig40` 之后；等高线图上标一个甜点星号即可。 |
| `fig42` | `Ch08` | **模拟伪装实测（`P1-05`）**：解析指数曲线挂 `ACE-Step 1.5 / Stable Audio 2` 真名。 | 图例改为 `开环 AR / 8 小节段落锚点 / 全局流匹配（蒙特卡洛机理仿真）`。 |
| `fig43` | `Ch08` | **模拟伪装实测（`P1-05`）**：解析曲线标 `LTX-2 / Ovi`。 | 改为直接绘制 `ITU-R BT.1359-1 [-125, +45] ms` 非对称心理感知曲线与 `EBU R37 [-60, +40] ms` 阴影带。 |
| `fig114` | `Ch08` | 音视频双塔双向交叉注意力同步生成（LTX-2 / Ovi 范式）清晰。 | 保留上下音视双流 + 共享时间步双向桥，删框内过密维度小字。 |
| `fig115` | `Ch08` | **两处失实（`P0-15`）**：框 ① 漏 `PE` 视觉编码器，框 ② 残留 `+ CFG`。 | 框 ① 改为 `SAM 2 掩码 → PE → c_vis (25 Hz)`；框 ② 改为 `16 步 Midpoint ODE（无 CFG，32 NFE）`。 |
| `fig44` | `Ch08` | **自相矛盾（`P1-05`）**：正文禁 `SI-SDR`，图 `(a)` 却用正弦波画 `SAM Audio 25 dB SI-SDR`。 | 图 `(a)` 改绘 `arXiv:2512.18099` Table 1 真实 `SAM Audio` vs `AudioSep` vs `FlowSep` `SAJ Overall` 得分柱；图 `(b)` 保留 Best-of-$k$ 曲线（标 256 NFE）。 |

#### （5）数据预训练、后训练对齐、全双工与 Voice Agent 模块（新 `Ch09`～`Ch12`，共 28 张 PNG）
| 图号 | 新章归属（旧章） | 现存问题诊断 | 更简单清晰的替代画法（具体执行建议） |
| :--- | :--- | :--- | :--- |
| `fig55` | 新 `Ch09`（原 `10a`） | Emilia 六步清洗漏斗留存率直观（文件名曾挂 `ch11` 且排在 `fig54` 前）。 | 正式归口新 `Ch09` 并与 `fig54` 对齐顺序，保留水平收缩漏斗条。 |
| `fig148` | 新 `Ch09`（原 `10a`） | 变长序列 Packing 块对角注意力掩码防串音非常直观。 | 原样保留块对角彩色方阵 + 重置 `position_ids` 刻度条。 |
| `fig122` | 新 `Ch09`（原 `10a`） | 全模态五阶段预训练课程清楚，框内文字偏长。 | 用**冰晶（冻结）vs 火焰（训练）图标**在 `5 阶段 × 4 组件` 矩阵打标，砍掉框内句子。 |
| `fig54` | 新 `Ch09`（原 `10a`） | 多阶段课程语料配比与文本遗忘防线轨迹清晰。 | 正式归口新 `Ch09` 报告目录，保留配比面积条 + 文本保底曲线。 |
| `fig123` | 新 `Ch10`（原 `Ch11`） | 音频后训练谱系树状框图略平铺。 | 改为**“离线固定数据 vs 在线策略采样 × 波形级/Token 级/关键动力学窗奖励”二维分类矩阵**，脉络更深。 |
| `fig56` | 新 `Ch10`（原 `Ch11`） | GRPO 组零方差导致梯度归零（DAPO 动态重采样破局）清晰。 | 保留零方差塌缩率随训练步上升对比曲线。 |
| `fig151` | 新 `Ch10`（原 `Ch11`） | GRPO 逐 token 裁剪与 MoE 路由漂移冲突 vs GSPO 几何均值对比深刻，公式略挤。 | 用两行专家色块突出“MoE 前后步激活专家切换 → 逐 token 比值跳变 vs 序列几何平均平稳”，精简框内长式。 |
| `fig57` | 新 `Ch10`（原 `Ch11`） | DiffRO Gumbel-Softmax 温度在低偏差与低方差间的 U 型甜点清晰。 | 保留双轴温度扫描曲线，温度符号统一为 $T_g$（`N5`）。 |
| `fig57b` | 新 `Ch10`（原 `Ch11`） | **原理硬伤（`P0-04`）**：将波形 REINFORCE 标为“含声码解码反传”，且数字无论文出处。 | 标签改为 `波形级 RL（含前向声码合成+外部 ASR）`，横轴改为 `单步采样打分+更新总耗时（教学基准估算）`，左图改绘 `2507.05911` 真实 WER。 |
| `fig58` | 新 `Ch10`（原 `Ch11`） | 全局 RL 损智力 vs DuplexPO 关键窗掩码守帕累托前沿极直观。 | 保留二维演化向量图（基座 → 全局 RL 右下掉点 → DuplexPO 右上双赢）。 |
| `fig124` | 新 `Ch10`（原 `Ch11`） | DuplexPO 动力学窗口掩码（`concept_part3.py:1061` 裸写 `$m_t$`）清晰。 | 符号统一为 `$m_{\mathrm{win},t}$`（`N3`），保留单时间轴绿窗更新/灰区保护色带。 |
| `fig45` | 新 `Ch11`（原 `Ch09`） | Stivers 10 语言人类轮次间隙 `0–200 ms` 单峰分布极具说服力。 | 保留直方图 + 右侧传统级联 `>800 ms` 红区对照。 |
| `fig116` | 新 `Ch11`（原 `Ch09`） | **分类错误（`P0-16`）**：把 `SALMONN-omni` 拔高进 `L3`。 | 将 `SALMONN-omni` 移回 `L2`，`L3` 标明 `共享双人连续潜空间（截至 2026 尚无已发表系统）`。 |
| `fig46` | 新 `Ch11`（原 `Ch09`） | 五态全双工状态机时序轨迹清晰（与 `Lab 4` 对应）。 | 保留双声道能量包络 + 底部五色状态条。 |
| `fig118` | 新 `Ch11`（原 `Ch09`） | 简短附和（不打断）vs 真打断（立即收声）区分清楚。 | 精简为上下两条 `300 ms` 判定时间尺，去掉外围冗余判断菱形框。 |
| `fig47` | 新 `Ch11`（原 `Ch09`） | 纯能量 VAD 与语义韵律 EOT 抢话–迟钝 ROC 曲线清晰。 | 保留单 ROC 对比图。 |
| `fig150` | 新 `Ch11`（原 `Ch09`） | 端侧 AEC 参考环路 + VAP 256 态未来 2 秒热力图略挤。 | 左留极简“扬声器参考 → AEC → 净麦流”三节点环，右留双人未来 4 窗活动概率格。 |
| `fig48` | 新 `Ch11`（原 `Ch09`） | **窗口参数失实（`P0-16`）**：按 `W=3,000` 画 `216 s` 断崖，真实 `PersonaPlex` 为 `W=2,048`（`139.84 s`）。 | 修改 `make_quant_part2.py` 为 $W=2048$（`139.84 s` 断崖）vs Pinned KV 常驻水平线。 |
| `fig117` | 新 `Ch11`（原 `Ch09`） | Moshi 17 并行流 vs MiniCPM-o 时分复用 TDM 矩阵清晰。 | 保留帧 × 流二维色块矩阵。 |
| `fig49` | 新 `Ch11`（原 `Ch09`） | Full-Duplex-Bench 散点混用 PersonaPlex 纯合成实验版 `70 ms`。 | 同时绘出 `PersonaPlex（纯合成 70 ms）` 空心点与 `personaplex-7b-v1（开源混训 170 ms）` 实心点并连虚线。 |
| `fig119` | 新 `Ch12`（原 `Ch10`） | Gander 快小脑 + 慢大脑双环架构清楚，框内文字偏密。 | 简化为**左快环（1s 实时圆环）⇄ 中间 TaskLedger 代际白板 ⇄ 右慢环（异步工具箱）**三模块图。 |
| `fig149` | 新 `Ch12`（原 `Ch10`） | TCP 丢包队头阻塞全线停摆 vs WebRTC UDP + PLC 局部跨过极直观。 | 原样保留上下双流水线对照。 |
| `fig50` | 新 `Ch12`（原 `Ch10`） | **数据未核实（`P0-16`）**：为 `1 s` 时间片的 `Gander` 编造了 `290 ms` 瀑布条。 | 删去未核实的 `Gander 290 ms` 条，只保留 `传统级联 vs 流式投机级联 vs 原生 S2S` 三条实测瀑布与 P99 尾分布。 |
| `fig51` | 新 `Ch12`（原 `Ch10`） | 蓝牙 HFP `8 kHz` 窄带削掉 `4 kHz` 以上齿音频谱损失一目了然。 | 原样保留（配试听 WAV 极佳）。 |
| `fig120` | 新 `Ch12`（原 `Ch10`） | 打断时按客户端实际已播毫秒 `played_ms` 裁剪服务端未播预生成 KV 极关键。 | 保留播放指针与生成指针剪刀差构图，将裸 `played_ms` 改为等宽代码徽章或 `$t_{\mathrm{played}}$`。 |
| `fig52` | 新 `Ch12`（原 `Ch10`） | **两处严重失真（`P0-03`）**：`gpt-live-1.1` 漏算后端 LLM 费；右图同价 `Gemini 4` 与 `3.8` 用 1 轮比 10 轮。 | 左图将 `gpt-live-1.1` 画成“前端 `\$0.05` 底线 + 后端 LLM 斜率带”；右图统一对齐 **“10 轮有缓存 vs 10 轮无缓存/滑窗”同口径分组横条**。 |
| `fig53` | 新 `Ch12`（原 `Ch10`） | API 线性付费 vs 自建 H100 固定折旧运维盈亏平衡线清晰。 | 保留交叉线图，标出低并发亏损阴影区。 |
| `fig121` | 新 `Ch12`（原 `Ch10`） | Voice Agent 四层上线质量门禁清楚。 | 精简为四级阶梯漏斗，每级只写“拦截故障 + 放行阈值”。 |

#### （6）流式服务、评测选型与五大扩展专题/附录模块（新 `Ch13`～`Ch22`，共 57 张 PNG）
| 图号 | 新章归属（旧章） | 现存问题诊断 | 更简单清晰的替代画法（具体执行建议） |
| :--- | :--- | :--- | :--- |
| `fig59` | 新 `Ch13`（原 `Ch12`） | Prefill 算力受限 vs Decode 带宽受限 Roofline 清晰。 | 同步更新 `RTX 4090` 稠密 FP32 累加器拐点 `163.9 FLOP/B`（`P0-18`）。 |
| `fig125` | 新 `Ch13`（原 `Ch12`） | **因果归因失真（`P1-06`）**：把单并发未开流式的 `426 s` 归因于 `400 ms` Prefill 并混贴 `Qwen3-TTS 64 ms`。 | 改为“高并发下 `400 ms` Prefill 抢占 `80 ms` 解码帧 → Thinker/Talker/Code2Wav 三池解耦消除尾延迟抖动”，删跨模型混贴数字。 |
| `fig60` | 新 `Ch13`（原 `Ch12`） | VoxServe 单卡 SM 空间切分保实时声码帧不掉帧清晰。 | 保留 P99 帧延迟对比曲线。 |
| `fig126` | 新 `Ch13`（原 `Ch12`） | LLM/编码器/声码器三子系统异构量化交通灯铁律极清晰。 | 保留三色分层卡，更新 `2609.26823v2`（`-3.71 pp`）数字。 |
| `fig61` | 新 `Ch13`（原 `Ch12`） | 少步流匹配蒸馏 1–4 NFE 音质保持曲线清晰。 | 排在 `fig63` 调整后的正序位置，保留折线。 |
| `fig62` | 新 `Ch13`（原 `Ch12`） | 长音频动态 token 剪枝显存–精度帕累托曲线清晰。 | 保留拐点曲线。 |
| `fig63` | 新 `Ch13`（原 `Ch12`） | **沿用 `v1` 撤改数据且与 `Lab 6` 反号（`P0-18`）**，图号原早于 `61/62`。 | 左图更新为 `2609.26823v2`（6-bit FLEURS 区间含零 vs RAVDESS `-3.71 pp`），右图与 `Lab 6` 统一 `T-Mimi` 数值，调正图号顺序。 |
| `fig127` | 新 `Ch13`（原 `Ch12`） | `llama.cpp-omni` 三异步线程与双水位滑窗 KV + RoPE 平移清晰。 | 保留流水线 + `[Pinned Prefix | 4000→3500 滑窗]` 内存条示意。 |
| `fig64` | 新 `Ch13`（原 `Ch12`） | 端侧内存延迟全景与锯齿 KV 曲线直观，但标题 `"内\n存"` 孤字断行（`P1-08`）。 | 压缩总标题为单行 `"端侧全模态内存延迟全景与双水位滑窗 KV 控制"`。 |
| `fig128` | 新 `Ch14`（原 `Ch13`） | 四条音频评测红线警示卡清晰。 | 保留四象限红线卡，精简副文本。 |
| `fig65` | 新 `Ch14`（原 `Ch13`） | 文本规范化器带来的 WER 虚低偏差清晰。 | 保留配对差值横条。 |
| `fig66` | 新 `Ch14`（原 `Ch13`） | UTMOS 代理分在分布外失真上与真人 MOS 脱钩（Goodhart 定律）直观。 | 保留散点与高分低质离群阴影区。 |
| `fig67` | 新 `Ch14`（原 `Ch13`） | **三处硬伤 + `"帕\n累托"` 劈词（`P0-01/12`）**：`(a)` 误拼 `Qwen3-ASR-1.7B 2000×` 且漏 `Cohere Transcribe 2`；`(b)` 错贴闭源分；`(d)` 漏 `MOSS-Audio-Tokenizer`。 | 修单行标题；四子图全部直连修正后的 `2026-12.json`（`(a)` 9-Set 含 `Cohere 4.97%` 与 `Qwen3-ASR 836×`；`(b)` 开源 `75.4, 88.8`；`(d)` 补 `MOSS 2.0kbps, 3.41`）。 |
| `fig68` | 新 `Ch14`（原 `Ch13`） | 四层许可证木桶传染与锁表分布清晰。 | 同步更新锁表总仓数 `247 → 251`（`P1-07`）。 |
| `fig129` | 新 `Ch14`（原 `Ch13`） | 私有化/合规/延迟/预算四步选型决策树清晰实用。 | 保留二叉树构图。 |
| `fig130` | 新 `Ch15`（原 `Ch14`） | 麦克风阵列前端与全模态主干桥接清晰。 | 保留信号链，高亮线性波束形成 vs 非线性谱减伪影差异。 |
| `fig69` | 新 `Ch15`（原 `Ch14`） | 单通道强降噪刷高 SI-SDR 却恶化 ASR WER（OPD 门限）极深刻。 | 原样保留双轴背离曲线。 |
| `fig153` | 新 `Ch15`（原 `Ch14`） | **左右镜像画反（`P0-05`）**：图 `(b)` 人头俯视图把左前 `+45°` 画在右耳侧。 | 将图 `(b)` 混淆锥与 `S_1 (+45°), S_2 (+135°)` 镜像移回左耳侧。 |
| `fig70` | 新 `Ch15`（原 `Ch14`） | **极坐标顺逆反置（`P0-05`）**：`set_theta_direction(-1)` 把 `+45°` 画在右上，与耳机 WAV 左右颠倒。 | 改为 `set_theta_direction(1)` 逆时针右手系，与双耳试听和 `Lab 6` 100% 对齐。 |
| `fig131` | 新 `Ch15`（原 `Ch14`） | FOA 球谐方向图与 SO(3) 旋转等变几何清晰。 | 通道标签统一写 `$W_{\mathrm{FOA}}$`（`N6`）。 |
| `fig71` | 新 `Ch15`（原 `Ch14`） | 开放式助听器 `>5 ms` 密集梳状滤波非常直观，但标题 `"滤\n波"` 劈词（`P1-08`）。 | 调整主标题为单行 `"开放式耳道延迟超 5 ms 触发梳状滤波，80 ms 编解码禁入主路"`。 |
| `fig132` | 新 `Ch16`（原 `Ch15`） | 离散多码本 AR vs 无 Tokenizer 连续潜空间 + 单步流头（CALM/VibeVoice）清晰。 | 保留左右架构对照。 |
| `fig72` | 新 `Ch16`（原 `Ch15`） | 标准 VAE 暴露偏差发散 vs $\sigma$-VAE 噪声注入长稳收敛清晰。 | 保留 rollout 误差曲线。 |
| `fig133` | 新 `Ch16`（原 `Ch15`） | 吸收态 `[MASK]` 离散扩散并行置信度重掩码演化直观。 | 保留 4 步棋盘格解蔽图，时间符号统一标 `$\tau_{\mathrm{mask}}$`（`N2`）。 |
| `fig73` | 新 `Ch16`（原 `Ch15`） | 余弦掩码调度与并行解码步数–WER 折中清晰。 | 保留单面板折线。 |
| `fig74` | 新 `Ch16`（原 `Ch15`） | VRPO 对偶耦合采样消减梯度方差 + 块扩散流式 KV 清晰。 | 保留左方差缩减柱 + 右块因果三角掩码。 |
| `fig134` | 新 `Ch17`（原 `Ch16`） | 四层音频攻防对称栈清晰。 | 原样保留。 |
| `fig75` | 新 `Ch17`（原 `Ch16`） | 原生音频语速/情绪越狱 vs CADV 前景分离防御对比直观。 | 标注清楚数据来源/仿真口径，保留柱状与 PGD 曲线。 |
| `fig154` | 新 `Ch17`（原 `Ch16`） | 心理声学频域掩蔽曲线下藏匿对抗扰动 + t-DCF 门控略跨题拼图。 | 聚焦画左半**“强纯音掩蔽阈值曲线下方的不可闻对抗噪声带”**单主旨图，右半 t-DCF 公式移交正文小表。 |
| `fig76` | 新 `Ch17`（原 `Ch16`） | 局部篡改语音（Partial Spoof 0.4s 换词）帧级定位清晰。 | 保留波形拼接边界 + 帧置信度跳变图。 |
| `fig135` | 新 `Ch17`（原 `Ch16`） | 潜空间内生水印与法规台账图框内 `CA SB 942` 日期旧（`P0-19`）。 | 更正为 `CA SB 942 (2026-08-02, AB 853)`，欧盟双层标为《透明度行为准则》推荐标准。 |
| `fig77` | 新 `Ch17`（原 `Ch16`） | 水印多重编码存活率曲线清晰，英文图 `fig77_en` 错译 `Turn`（`P1-11`）。 | `fig77_en` 横轴改为 `Re-encoding Passes`。 |
| `fig136` | 新 `Ch18`（原 `Ch17`） | **标准错标 + 撞线（`P0-19 / P1-08`）**：把 `[-60,+40] ms` 标为 `ITU-R BT.1359`，`"带源 PTS 注入"` 压框线。 | 正名为 `EBU R37 播出窗 [-60,+40] ms（ITU-R BT.1359 可察觉 [-125,+45] ms）`，上移碰撞文本框 `0.18` 单位。 |
| `fig78` | 新 `Ch18`（原 `Ch17`） | 非对称唇音同步心理感知钟形曲线极直观。 | 保留双嵌套容忍窗带，统一正号恒代表“音频超前画面”。 |
| `fig137` | 新 `Ch18`（原 `Ch17`） | 语音 GUI 智能体 + AudioVLA 快急停（`<100 ms`）绕过慢规划双通路清晰。 | 保留双时钟通路，重跑英文版框内自适应字号。 |
| `fig79` | 新 `Ch18`（原 `Ch17`） | 机器人制动距离–延迟安全包络相图清晰。 | 原样保留。 |
| `fig80` | 原 `Ch18 → 迁入 Ch03` | 低码率单流语义 Tokenizer 抹平普通话四声 $f_0$ 轮廓对比极直观。 | 随方案 A 迁入 **第 3 章 `§3.3.4`**，让中文读者学 Codec 时第一时间看到并听到声调坍塌。 |
| `fig80b` | 原 `Ch18 → 迁入 Ch05` | 中英句内语码转换处 BPE 碎片化与语种切换熵峰清晰。 | 随方案 A 迁入 **第 5 章 `§5.2.4`** 多语 ASR 主线。 |
| `fig138` | 新 `Ch19`（原 `Ch18`） | **硬凑四轴拼盘 + 英文裸代码符 `f_s, f0`（`P1-08`）**。 | 剥离声调轴后，重绘为跨学科选修章专属的**“人类病理 → 皮层脑电 → 超声生态与旋转机械频带跨度尺（`1 Hz – 150 kHz`）”**，全用 MathText `$f_s, f_0$`。 |
| `fig81` | 新 `Ch19`（原 `Ch18`） | 传统窄 VAD 误截口吃阻塞停顿与听诊器频响混杂偏差直观。 | 保留口吃波形多刀误截 vs 临床自适应容忍窗对照。 |
| `fig139` | 新 `Ch19`（原 `Ch18`） | 皮层脑电 ECoG → SPARC 构音运动学 → 声码器神经语音假体链路清晰。 | 保留三段管线，补标 Willett / Metzger (2023) 双路线坐标（`P2-02`）。 |
| `fig82` | 新 `Ch19`（原 `Ch18`） | 超声波生物声学相对 `16 kHz` 语音编码器的频带截断失真清楚。 | 保留对数频带覆盖对比图。 |
| `fig82b` | 新 `Ch19`（原 `Ch18`） | 滚动轴承外圈故障频率 `BPFO` 冲击包络谱清晰。 | 标题加注 `（轴承包络机理仿真）`。 |
| `fig140` | 新 `Ch20`（原 `Ch19`） | 跨仓三维张量块 `.swapaxes()` 防 `.reshape()` 静默错位桥极实用。 | 原样保留（初学者防坑神图）。 |
| `fig83` | 新 `Ch20`（原 `Ch19`） | 15 项高频数值陷阱误差量级全景清楚，局部横条文字略紧。 | 纵向微增 `6%` 行距消除贴边，同步更新 `E20-01` 下溢标签。 |
| `fig141` | 新 `Ch21`（原 `Ch20`） | **严重脑裂 + 裸符号（`P0-19 / P1-08`）**：`L1–L6` 与正文及代码全部错位一位，印裸 `α_aud, RTF_hop`。 | 按正文 `L1 采集声学 → L2 前端编解码 → L3 主干 TMRoPE (80 ms) → L4 对齐 RL → L5 全双工回滚 → L6 流式服务量化` 彻底重绘六框，全用 MathText。 |
| `fig84` | 新 `Ch21`（原 `Ch20`） | 六层故障探针归因与延迟预算堆叠图清晰（与正文 `L1–L6` 一致）。 | 原样保留。 |
| `fig85` | 新 `Ch22`（原 `Ch21`） | 长序列下 GRPO 逐 token 比率方差指数爆炸 vs GSPO 几何均值有界清晰。 | 保留对数方差曲线。 |
| `fig86` | 新 `Ch22`（原 `Ch21`） | Kingman $G/G/1$ 排队尾延迟随利用率 $\rho \to 1$ 陡升曲线直观。 | 原样保留。 |
| `fig87` | 新 `Ch22`（原 `Ch21`） | **2-bit `-0.03 dB` 倒挂失真（`P0-19`）**：受 `verify_gate3.py` 3 电平 bug 污染。 | 修复满 $2^B$ 电平均匀量化后重跑重绘海森迹混合精度位宽收益曲线。 |
| `fig142` | 新 `Ch22`（原 `Ch21`） | **跨章连线画错 + 符号错译（`P0-19 / P1-11`）**：`§21.5` 错连第 12 章，写 `b_i^*`，英文译 `Stage-3`。 | 按章末总表修正连线（排队论 → 新 `Ch11/12`，海森量化 → 新 `Ch13`），统一 `$B_l^*$` 与 `Gate-3`。 |

### 6.3 6 座离线浏览器交互实验室（`Lab 1`～`Lab 6`）物理核与视觉对齐清单

| 实验室文件 | 审查结论 | 具体重构动作 |
| :--- | :--- | :--- |
| `lab01_mel_rvq_codec.html` | 无阻断错误，但用解析谐波衰减近似 RVQ 未明示（`P2-05`）。 | 在 JS 中内置轻量 `32 × 8` 真实码本执行 `argmin` 逐级残差查找（耗时 `< 2 ms`），使浏览器 SNR 与 `ch03` Python 核精确一致。 |
| `lab02_delay_pattern_tmrope.html` | **架构过时（`P0-11`）**：`:288, 582, 930` 把 `40 ms / 2s 分块` 硬标为 `Qwen3-Omni`。 | 增加顶部模型切换按钮：`Qwen2.5-Omni (40 ms, Δp_t=2)` vs **`Qwen3-Omni (80 ms, [24,20,20], Δp_t=1)`** vs **`Qwen3.5-Omni (160 ms, 6.25 Hz)`**。 |
| `lab03_flow_matching_ode.html` | **严重仿真硬伤（`P0-15`）**：`:329` 暗乘 `0.24` 阻尼，`:353` 锁死外推目标椭圆致 `w_cfg=1.0` 报错，背景箭头与积分场脱节。 | 删除 `0.24` 阻尼系数；改用位置相关的二维高斯混合闭式边缘速度场同时驱动背景矢量箭头与 Euler/Midpoint 轨迹；目标流形固定在真实 `XC`。 |
| `lab04_duplex_latency_bargein.html` | 五态 FSM 与 `played_ms` 打断裁剪逻辑自洽无硬伤。 | 仅随第四部分章序重排，将页眉归属章号从 `Ch 09–10` 更新为 `Ch 11–12`。 |
| `lab05_grpo_diffro_alignment.html` | GRPO 零方差、GSPO 几何均值裁剪与 DiffRO 温度逻辑自洽无硬伤。 | 页眉章号更新为 `Ch 10`，将界面温度符号统一为 `T_g`（`N5`），移除任何“跳过声码器反传”措辞。 |
| `lab06_quantization_vram_spatial.html` | **数据硬伤（`P0-18 / P1-06`）**：面板 A 编造 `2609.26823` 未测的 `INT8` 点，4-bit `+1.15` 与 `fig63a` `-0.65` 反号，`T-Mimi` 与正文不一；面板 B 罗盘本身是正确的逆时针左正右负！ | 面板 A 对齐 `2609.26823v2`（6-bit `-3.71 pp`、7-bit `-1.17 pp`、FLEURS 区间含零）与正文 `T-Mimi` 数值；页眉章号更新为 `Ch 13 & Ch 15`。 |

<a id="part-7"></a>

## 第七部分：工程门禁动态化、PDF 压缩至 30–35 MiB、CI 解绑与 339 道练习去重整改

### 7.1 `quality_check` 与回归单测去硬编码动态契约化改法（文件 + 行号 + 代码方案）

- **需解绑的全部硬编码文件与精确行号**：
  1. `scripts/quality_check.py:54-70`（定义 `EXPECTED_CHAPTERS = 25`、`EXPECTED_FIGURES = 158`、`EXPECTED_FIGURE_IDS`、`EXPECTED_EXERCISES = 339`、`EXPECTED_EQUATIONS = 559`、`EXPECTED_SITE_AUDIO_TAGS = 153`、`EXPECTED_LOCKFILE_TOTAL = 247`）及相等断言点 `:360, 485-498, 637-667, 699-706, 721-741, 779-786`；
  2. `scripts/quality_check_en.py:48-58`（重复定义同组魔法常数及 `EXPECTED_LANGUAGE_BAR_DOCS = 82`）及断言点 `:64, 76-105, 169-176, 193`；
  3. `scripts/portable_figure_report_checks.py:50-53`（硬编码 `158 / 91 / 67 / 91`）及断言点 `:1552, 1603-1605`；
  4. 4 处单测二次锁死：`tests/test_build_site_and_pdf.py:620-626`、`tests/test_pedagogical_guardrails.py:76`、`tests/test_publication_regressions.py:337-340`、`tests/test_quality_gates_adversarial.py:71-74`。
- **具体重构代码架构**：
  1. 在 `scripts/book_manifest.json` 顶层新增 `"quality_floors"` 非退化底线配置：
     ```json
     "quality_floors": {
       "min_chapters": 25,
       "min_research_handbooks": 8,
       "min_figures": 156,
       "min_exercises": 330,
       "min_equations": 520,
       "min_audio_wavs": 112,
       "min_lockfile_pinned": 251
     }
     ```
  2. 在 `scripts/manifest_utils.py` 中新增动态基准派生函数 `derive_manifest_contracts(manifest)`，将 `quality_check.py` 与 `quality_check_en.py` 的死数字 `!=` 判断升级为四条**结构不变量契约**：
     - **清单双向完备契约**：`set(disk_chapters) == {c["file"] for c in manifest["chapters"]}` 且 `set(disk_figures) == {Path(f["file"]).name for f in manifest["figures"]}`（防孤儿文件与漏登记）；
     - **章内严格连续单调契约**：每章公式 `\tag{c-1..N}` 与练习 `<a id="eXX-01..M">` 从 `1` 连续递增无跳号、全书零悬空 `#eq-*` / `#eXX-YY` / `#fig-*` 引用；
     - **中英逐章 1:1 严格镜像契约**：对每一章 `ch` 强制断言 `zh_tags[ch] == en_tags[ch]`、`zh_exercises[ch] == en_exercises[ch]`、`zh_figures[ch] == en_figures[ch]`、`zh_audio_players[ch] == en_audio_players[ch]`；
     - **全书规模非退化下限契约**：全书总公式数、总题数、总图数、锁定 SHA 数 `>= manifest["quality_floors"][...]`（既杜绝大段误删退化，又允许合法增删一题一式无需到处改魔法数字）。
  3. 将上述 4 个测试文件中的 `self.assertEqual(total_ex_zh, 339)` 统一替换为 `self.assertEqual(total_ex_zh, total_ex_en)` + `self.assertGreaterEqual(total_ex_zh, floors["min_exercises"])`。

### 7.2 双语 PDF 从 `49.51 MiB` 压回 `30–35 MiB` 安全区的三步工程方案

实测 `dist/omni-lm-tutorial.pdf`（`49.51 MiB` / 上限 `50.00 MiB`）中 `192` 个图像流独占 **`27.02 MiB`（`54.6%`）**。在不降低 160-DPI 印刷清晰度、不破坏 PDF/UA-1 无障碍标签树的前提下，通过以下三步稳态压回 **`30–35 MiB`**（预计实测落点 **`~31.5 MiB`**，腾出逾 `18 MiB` 安全裕度）：

1. **源头定量图自适应调色板无损/准无损量化（修改 `scripts/quant_style.py` 的 `save_quant_figure`，预计省 `13–15 MiB`）**：
   - 本书 91 张定量图除 5 张连续伪彩频谱热力图（`fig02, fig17, fig32, fig51, fig71`）外，其余 **86 张折线/柱状/散点图**仅使用 `PALETTE` 与 `TINTS` 中不到 48 种固定色加抗锯齿过渡色，当前却全以 24-bit RGB 保存（单张高达 `300–502 KB`，`figures/` 总计 `25.94 MiB`）。
   - 在 `save_quant_figure(..., allow_palette_quantize=True)` 中，对非连续频谱图调用 Pillow `img.quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)` 并以 `optimize=True, compress_level=9` 写出 PNG（5 张频谱图设 `allow_palette_quantize=False` 保留 24-bit RGB），同步更新 `portable_figure_report_checks.py` 允许定量图为 `RGB` 或 `P`（256 色调色板）模式。仅此一步即可将 `figures/` 磁盘体积从 `25.94 MiB` 压至 `~10.5 MiB`。
2. **PDF 写出阶段自动转 `/Indexed` 8-bit 索引色彩空间（修改 `scripts/pdf_optimize.py:131-190` `recompress_pdf_images_losslessly`，确保 PDF 内省 `14–16 MiB`）**：
   - Chrome Headless 打印 PDF 时会将 PNG 统一展开为 24-bit `/DeviceRGB`（3 字节/像素）。在 `recompress_pdf_images_losslessly(writer)` 中，当检测到某 `/Image` 对象的唯一 RGB 三元组数 `<= 256`（或启用快速八叉树色表映射且最大像素色差 $\Delta E_\infty \le 1$）时，直接封装为 PDF 标准 **`[/Indexed /DeviceRGB (N-1) <palette_bytes>]`** 1 字节/像素索引图像流再做 PNG Up 预测器 + `zlib(9)` 压缩，单图 PDF 流字节立降 `60%–72%`，将中文 PDF 从 `49.51 MiB` 稳压至 **`31–34 MiB`**、英文 PDF 从 `45.57 MiB` 压至 **`28–31 MiB`**。
3. **构建尾声自动清理未跟踪草稿膨胀（修改 `scripts/build_pdf_both.py` 与 `.gitignore`）**：
   - 在 `build_pdf.py` / `build_pdf_en.py` 成功产出终版 PDF 后自动执行 `unlink(missing_ok=True)` 清理 `dist/draft-zh.pdf`（`123.68 MiB`）、`dist/draft-en.pdf`（`118.92 MiB`）与临时 `combined*.html`，并在 `quality_check.py` 中校验 `dist/` 目录下不存在任何 `> 50 MiB` 残留文件。

### 7.3 339 道练习去重改造准则、附录习题再平衡与 20 道完整重算样板

- **全书练习去重三条硬规则**：
  1. **严禁同参复算**：正文“锚点手算框”或对比表已印出完整过程与结果的参数组，章末练习**一律更换模型架构、采样率、温度/位宽或边界失效输入**；删除正文中所有类似“（与练习 `EXX-YY` 数值完全一致）”的自白式撞车设计。
  2. **消灭跨章重题**：建立全书习题指纹表，根治 `Softmax [2,1,0]`（重 3 次）、`wav2vec 2.0 七层感受野`（重 4 次）、`Mimi 五层感受野`（重 3 次）、`NeuCodec [4]^8`（重 3 次）、`Emilia 六步清洗`（重 3 次）等跨章连环撞车。
  3. **附录习题再平衡**：瘦身第 0 章减 `8` 题（`16 → 8`），第 3/5 章承接声调与语码转换各加 `2` 题，新第 09 章（原 `10a`）从薄弱的 `8` 题补强至 `12` 题，附录 B 删 `4` 道重复算术题（`12 → 8`），附录 C（新第 22 章）将 `verify_gate3.py` 6 个高阶定理验证器正式挂载为 `E22-01`～`E22-06`（`0 → 6`），全书总题数稳定在 **`337` 道**高质量零重复练习。
- **20 道跨章抽样去重改造样板（原题撞车行号 → 具体新参数改法 → Python `float64` 实算新答案）**：

| # | 原题号（`HEAD` 文件:行号） | 撞车正文位置 | 去重改造新题设定 | 精确重算新标准答案 |
| :-: | :--- | :--- | :--- | :--- |
| 1 | `E00-02`（`00:1223`） | `00:297` & `19:534` | 改四分类或三分类大边距 $\mathbf{z}=[4.0, 1.0, 0.0]^\top$，对比 $T_{\mathrm{temp}}=1.0$ 与高温蒸馏 $T_{\mathrm{temp}}=2.0$（均加 `+80` 验 `fp16`）。 | $T_{\mathrm{temp}}=1$：$\mathbf{p}=[0.936240, 0.046613, 0.017148]$，$\mathcal{L}_{\mathrm{CE}}=0.065884\ \mathrm{nats}$；$T_{\mathrm{temp}}=2$：$\mathbf{p}=[0.736125, 0.164252, 0.099623]$，$\mathcal{L}_{\mathrm{CE}}=0.306356\ \mathrm{nats}$。 |
| 2 | `E00-06`（`00:1321`） | `00:489` & `02:863` | 改算音乐编解码器 **DAC `44.1 kHz`** 五层下采样骨架 `[(7,1),(4,2),(8,4),(16,8),(16,8)]`（$d_l=1$）。 | 总步幅 $S_5=\mathbf{512}$，帧率 **`86.1328 Hz`**（帧移 `11.61 ms`），骨架感受野 $R_5=\mathbf{1{,}104}$ 点（**`25.03 ms`**）。 |
| 3 | `E00-07`（`00:1343`） | `00:504` & `03:909` | 改算 **Mimi 进入 8 层 Transformer 前真实的 `25 Hz` 10 层因果 SEANet 链**（含首尾 `k=7,3` 与 4 个 `k=3` 残差层，`24 kHz`）。 | 累积步幅 $S=\mathbf{960}$（`25.0 Hz` / `40.00 ms`），进入注意力前真实卷积感受野 $R=\mathbf{4{,}280}$ 点（**`178.33 ms`**）。 |
| 4 | `E03-08`（原 `E00-12`, `00:1453`） | `00:806-807` | 改算 Mentzer 原论文混合奇偶刻度 **`[8, 5, 5, 5]` @ `25 Hz`** 与 **`[7, 5, 5, 5, 5]` @ `50 Hz`**。 | $V_1=\mathbf{1{,}000}$、码率 **`249.14 bps`**；$V_2=\mathbf{4{,}375}$、码率 **`604.75 bps`**。 |
| 5 | `E01-05`（`01:595`） | `01:159-163` | 改算 `24 kHz 16-bit`（`384 kbps`）下的 **`MOSS-Audio-Tokenizer` 16-cb**（`12.5 Hz`, $V_q=1024$）与 **`WavTokenizer`**（`40 Hz`, $V_1=4096$）。 | `MOSS`：**`2,000.0 bps`（压缩 `192.0×`）**；`WavTokenizer`：**`480.0 bps`（压缩 `800.0×`）**。 |
| 6 | `E02-01`（`02:768`） | `02:165` & `19:595` | 改考 `Qwen3-ASR / Whisper-v3` 的 **`16 kHz`、`B_mel=128`、$N_{\mathrm{fft}}=400$** 窄频带空滤波器边界效应。 | Slaney 低频线性频带步进收窄至 **`24.22 Hz` < DFT 频距 `40.0 Hz`**，揭示 `N_fft=400` 配 `128-Mel` 时首频带必现零权重空三角形陷阱。 |
| 7 | `E02-05`（`02:863`） | `00:489` & `02:326` | 改算 **`Qwen3.5-Omni AuT` 四级 `Conv2D (k=3, s=2)` $16\times$ 下采样前端**（输入 `100 Hz` 梅尔谱：$N_{\mathrm{win}}=400, H=160, 16\ \mathrm{kHz}$）。 | 谱域步幅 $S_4=\mathbf{16}$（**`6.25 Hz` / `160.0 ms`**），谱域感受野 $R_4=\mathbf{31}$ 帧，折合波形 **`5,200` 点（`325.0 ms`）**。 |
| 8 | `E03-09`（`03:886`） | `03:284` & `00:1453` | 改对比无查表量化器 **LFQ `16-bit` @ `12.5 Hz`** 与 **BSQ $L=18$ 球面二值量化 @ `25 Hz`** 的码率及最坏角量化弦距。 | LFQ-16：$V=\mathbf{65{,}536}$、**`200.0 bps`**；BSQ-18：$V=\mathbf{262{,}144}$、**`450.0 bps`**，同象限最坏余弦下界 $1/\sqrt{18}\approx\mathbf{0.2357}$（弦距 **`1.2364`**）。 |
| 9 | `E03-10`（`03:909`） | `03:349` & `00:504` | 改考 **Mimi 可变码率截断**：对比全量 `Q=32`、归档 `Q=16` 与 Moshi 实时 `Q=8`（`12.5 Hz`, $V_q=2048$）的十进制码率、字节流与语义流占比。 | 依次为 **`4.40 kbps`（`550.0 B/s`，语义占 `3.125%`）**、**`2.20 kbps`（`275.0 B/s`，`6.25%`）**、**`1.10 kbps`（`137.5 B/s`，`12.50%`）**。 |
| 10 | `E04-01`（`04:706`） | `04:135` | 改为 **$D=12\ \mathrm{s}, f_r=25\ \mathrm{Hz}$（$T_a=300$）、$Q=16$ 码本**，对比展平、并行、$\Delta_q=q-1$、$\Delta_q=2(q-1)$ 与 `1+15` MTP 双塔。 | 步数依次为 **`4,800`**、**`300`（`+0 ms`）**、**`315`（`+600 ms`）**、**`330`（`+1,200 ms`）**、主干 **`300` 步 + MTP 帧内 `15` 步（`+0 ms`）**。 |
| 11 | `E04-08`（`04:922`） | `04:258` | 改为文本 logits `[3.0, 1.5, 0.0]`（真值 `0`）与未校准高幅音频 logits `[3.0, 2.5, 2.0, 1.5]`。 | $\mathrm{NLL}_{\mathrm{sep}}=\mathbf{0.241311\ \mathrm{nats}}$，$\mathrm{NLL}_{\mathrm{uni}}=\mathbf{1.244286\ \mathrm{nats}}$，增量 $\ln(1+Z_{\mathrm{aud}}/Z_{\mathrm{txt}})=\mathbf{1.002975}$，音频泄漏率 **`63.3213%`**。 |
| 12 | `E05-01`（`05:712`） | `05:95` & `13:753` | 改设短参考 `"Dr. Smith paid $45 for 3 colour kits."`（`8` 词）与带口语插入展开假设 `"doctor smith uh paid forty five dollars for three color kits"`（`11` 词）。 | 未归一化：$N_S=6, N_D=0, N_I=3 \Rightarrow \mathrm{WER}=9/8=\mathbf{112.50\%}$（证明 WER 可突破 `100%`）；ITN + 拼写归一后（参考 `9` 词，仅剩 `"uh"` 1 插入）：**`11.11%`**。 |
| 13 | `E05-04`（`05:784`） | `05:345` | 改为 **`25 Hz` 下 $6.0\ \mathrm{s}$（$T=150$ 帧）、$U=20$ 子词**，设非空白同时推进 $d=1$ 帧、空白平均跳 $\bar{d}=3.0$ 帧，算 TDT 相对标准 RNN-T 加速比。 | 标准 RNN-T 需 **`170` 步**；TDT 需 $20 + \lceil 130/3 \rceil = \mathbf{64}$ 步，解码器调用加速 **`2.656×`**。 |
| 14 | `E06-01`（`06:773`） | `06:110` | 改为词表 $V_q=32$ 的三态步级熵监控：对比健康步（$p_{\max}=0.55$）、复读死循环步（$p_{\max}=0.97$）与白噪失控步（均匀 $1/32$）。 | 香农熵依次为 **`2.2334 nats`（`3.2222 bits`）**、**`0.2378 nats`（`0.3430 bits` < `0.5 bit` 触发惩罚）**、**`3.4657 nats`（`5.0000 bits`）**。 |
| 15 | `E07-01`（`07:755`） | `07:45`（明写同参） | 升级为 **$B=3$ 批内对称 InfoNCE**（对角正例 $S_{ii}=0.85$，每行 2 个难负例 $S_{ij}=0.55$，温度 $T_{\mathrm{temp}}=0.10$）。 | 正例匹配概率 $p_{\mathrm{pos}}=\mathbf{0.909443}$，$\mathcal{L}_{\mathrm{InfoNCE}}=\mathbf{0.094923\ \mathrm{nats}}$（较随机正交基线 $\ln 3=1.098612$ 净降 `1.0037 nats`）。 |
| 16 | 新 `E09-04`（原 `E10a-04`, `10a:809`） | `10a:197`（明写同数） | 换为 **2026 五源真实合规审计**（总 `741,000 h`）：`DuplexChat 415k h`、`Emilia2 229k h`、`YODAS2-CC-BY 50k h`（重叠 `1.2%`）、`MLS 44.5k h`（重叠 `0.8%`）、`CommonVoice-CC0 2.5k h`（重叠 `0.4%`）。 | `DuplexChat`（无音频分发权）与 `Emilia2`（NC）双双 **`BLOCK`**；商用洁净且去污后可用 **`96,034.0 h`（留存率 `12.96%`）**。 |
| 17 | 新 `E12-13`（原 `E10-13`, `10:1173`） | `10:608` | 改为 **10 分钟 20 轮对话**（每轮双方各 15s @ `25 tok/s`），对比 `Gemini 4 Live` 无缓存（`\$3/\$12`）与 `gpt-live-1.1` 全栈账单（前端 `\$0.05/min` + 后端每轮 `1000+550k` 无缓存输入 `@ \$2.50/M`、150 输出 `@ \$10/M`）。 | `Gemini 4 Live` 无缓存总计 **`\$0.5400`（`\$0.0540/min`）**；`gpt-live-1.1` 前端 `\$0.5000` + 后端 LLM `\$0.3413` = **`\$0.8413`（`\$0.0841/min`）**。 |
| 18 | 新 `E13-01`（原 `E12-01`, `12:719`） | `12:50` | 改算消费级与端侧主力在稠密 FP32 累加器下的 BF16/FP16 Roofline 拐点：**`RTX 4090`**（`165.2 TFLOPS / 1.008 TB/s`）与 **`Apple M4 Max`**（`32.4 TFLOPS / 0.546 TB/s`）。 | `RTX 4090` 真实拐点 **`163.89 FLOP/B`**；`M4 Max` 拐点 **`59.34 FLOP/B`**；`batch=1` 解码（`1.0 FLOP/B`）均深处带宽受限区。 |
| 19 | 新 `E15-09`（原 `E14-09`, `14:1024`） | `14:392` | 改算混淆锥对称角 **左前 `+30°` 与左后 `+150°`** 对比右前 **`-60°`**（$a=0.0875\ \mathrm{m}, c=343\ \mathrm{m/s}$），并核对 AmbiX `$X=\cos\phi$` 前后消歧符号。 | `+30°` 与 `+150°` 双耳 ITD 同为 **`+0.2611 ms`**；`-60°` 为 **`-0.4881 ms`**；FOA 的 $X$ 通道在 `+30°` 为 $+0.8660 > 0$、在 `+150°` 为 $-0.8660 < 0$。 |
| 20 | 新 `E20-01`（原 `E19-01`, `19:534`） | `00:297` & `00:1223` | 改考 **`log(softmax(z))` 分步下溢 vs 融合 `log_softmax(z)`**：设 $\mathbf{z}=[0.0, -105.0]^\top$、真值为类 `1`，在 IEEE-754 `float32` 下求交叉熵。 | 分步计算中 `float32(exp(-105.0)) == 0.0`（跌破最小非正规数 $1.4\times 10^{-45}$），`log(0.0)` 炸出 **`-inf`**；融合 `log_softmax` 输出精确 **`+105.0000 nats`**。 |

### 7.4 单元测试与图表预言机（`_oracle_fig*`）反“自产自验”改造

- **现状问题**：部分测试（如 `portable_figure_report_checks.py:870` `_oracle_fig57b`、`tests/test_codes_ch02.py:126`、`tests/test_codes_ch16.py`）直接把源码或绘图脚本里手写的同一组魔法常数或一行玩具公式复制粘贴进断言，只能验证“脚本没被改动”，无法发现公式本身写错或与物理定律违背。
- **三类硬核反自产自验升级标准**：
  1. **解析梯度必配中心有限差分盲测**：凡涉及梯度推导（CTC 对数几率梯度、DiffRO Gumbel-Softmax 雅可比、DPO/SimPO/VRPO 梯度），单测统一采用五点/中心有限差分 $(f(\theta+\varepsilon)-f(\theta-\varepsilon))/(2\varepsilon)$ 校验相对误差 `< 1e-7`。
  2. **退化极限与守恒不变量预言机**：在 `_oracle_fig*` 中改为检验物理定律——例如 NOLA 重建信号与原信号内点 $L_\infty < 10^{-12}$；双轨分离 $\hat{\mathbf{z}}_{\mathrm{tgt}} + \hat{\mathbf{z}}_{\mathrm{res}}$ 混音残差能量单调性；AmbiX $\mathrm{SO}(3)$ 旋转矩阵正交性 $\|\mathbf{D}^\top\mathbf{D}-\mathbf{I}\|_F < 10^{-12}$ 且 $\det(\mathbf{D}) = +1$；帕累托前沿集合 $\mathcal{P}^*$ 内任意两点严格互不支配。
  3. **榜单图预言机直连 `2026-12.json` 交叉对账**：榜单类图表的 `_oracle_fig*` 直接读取 `reports/snapshots/2026-12.json` 核验点坐标一致性，彻底斩断绘图脚本私自改数的可能。

<a id="part-8"></a>

## 第八部分：分波次实施计划（W0–W4）、工时估算、风险与回滚点及终验清单

### 8.1 五波次（`W0`～`W4`）施工计划与人日工时估算

必须严格遵循 **`W0 → W1 → W2 → W3 → W4` 拓扑依赖顺序**（若不先做 `W0` 解绑死数字门禁与压低 PDF 体积，后续任何改公式、增习题、重绘图都会直接撞断 CI 和 50 MiB 红线）：

| 波次 | 波次主题与包含工单 | 核心交付物 | 估算工时 | 波次准出检查点（Gate） |
| :---: | :--- | :--- | :---: | :--- |
| **`W0`** | **基础设施解绑、PDF 瘦身与首日闭环**（`P1-01`、`P1-02a`、`P2-01`） | `book_manifest.json` `quality_floors`、`quality_check*.py` 动态对等契约、`quant_style.py` + `pdf_optimize.py` `/Indexed` 8-bit 压缩、根目录 `pyproject.toml` + `first_omni_lab.py`、清理 `dist/draft-*.pdf`。 | **1.5 人日** | `run_portable_ci.py` 全绿；中文 PDF 降至 **`30–35 MiB`**；新虚拟环境 15 秒跑通 `first_omni_lab.py`。 |
| **`W1`** | **单一事实源绑定与 19 项 `P0` 硬伤全清零**（`P0-01` ～ `P0-19`、`P1-06, 07`） | 清洗 `2026-12.json` 并接入 `snapshot_loader.py`；修复全部 19 项事实/API/计费/空间坐标/法规/附录 `P0` 及其在 `HB-01..07`、`Lab 2/3/6` 中的全部同源副本；`SOURCES.lock.json` 补齐 `251` 仓与根目录 `THIRD_PARTY.md`。 | **3.5 人日** | 第三部分 `P0-01`～`P0-19` 的 19 条 `rg` / `pytest` 验收命令 100% 零违规通过。 |
| **`W2`** | **方案 A 课程结构大改与跨章去重**（`P1-02b`、`P1-03`） | 执行 `migrate_w2_reorg.py`：第 0 章瘦身至 `~620` 行；取消 `10a` 重排新 `Ch09–14`；原 `§18.1` 声调与语码转换前移融入 `Ch03/Ch05`、新 `Ch19` 净收束为跨学科选修；更新 `548+` 处交叉引用与静态站点防 404 跳转桩。 | **2.5 人日** | 25 章中英章节、82 份语言栏、全部相对链接与锚点校验零断链；全部 `pytest` 100% 通过。 |
| **`W3`** | **A/B/C 卡点破障、朴实文风、`N1–N9` 符号治理与双语对齐**（`P1-09, 10, 11`、`P2-02, 03`） | 清零 6 个 `C` 档章卡点；清除全书 60 处 `#### 第一步…第五步` 与口号套话；统一 `N1–N9` 符号并上线 `style_lint.py` 数学块汉字/符号硬门禁；补齐英文第 18 章（原 17 章）缺失 `223` 行推导。 | **2.5 人日** | `style_lint.py --strict` 在新 `N1–N9` + 禁步骤八股规则下 `0 HARD / 0 SOFT`；中英各章行数差 `< 8%`。 |
| **`W4`** | **164 图极简化重绘、339 题去重升级与终版双语发布**（`P1-04, 05, 08`、`P2-04, 05, 06`） | 按第六部分重绘错图/字墙图、隔离机理仿真标签、调正 5 组倒置图号、修复英文图字号与本地化；按 20 道样板完成全书重复练习改造与附录 C 6 道验证题挂载；重编译双语 `site*/` 与 PDF/UA-1 终版。 | **4.0 人日** | 全套 12 项终验发布标准（DoD）一次性全绿通过。 |
| **合计** | **全量 36 项工单 + 方案 A 重排 + 164 图 + 337 题闭环** | **双语教材 v2.0 零硬伤、初学者友好出版级交付** | **14.0 人日** | （双人或主代理+子代理并行可压缩至 **5～6 个自然日**完成） |

### 8.2 核心工程风险矩阵与原子回滚检查点

| 风险编号与场景 | 发生概率 / 严重度 | 预防措施与原子回滚点（Rollback Checkpoint） |
| :--- | :---: | :--- |
| **R1**：`W2` 批量重命名 `09 / 10 / 10a / 11` 时发生环形文件名覆盖或 `\tag` 串号 | 中 / 高 | **强制两阶段重命名**：所有移动先迁入临时前缀 `__w2tmp_XX_`，校验文件数无损后再落入目标名；`W1` 结束时打固定标签 `git tag pre-w2-reorg-clean`，一旦链接门禁报错可 `git reset --hard pre-w2-reorg-clean` 秒级无损回退。 |
| **R2**：`W0` 定量图 256 色调色板量化导致连续频谱热力图（如 `fig02/17/32/51/71`）出现色带伪影 | 中 / 中 | 在 `save_quant_figure` 中自动统计像素高频渐变度并对含 `imshow / pcolormesh` 的频谱图显式豁免调色板量化（保持 24-bit RGB）；`W0` 前打标签 `git tag pre-w0-baseline`。 |
| **R3**：更新习题参数与新答案后，正文中引用的实验输出摘要句与 CLI 实跑 JSON 失步 | 高 / 中 | 所有练习题答案中的关键数值优先由 `codes/chapters/chXX/chapterXX_experiments.py` 导出报告并在 `test_publication_regressions.py` 自动比对，改题必同步跑对应 `test_codes_chXX.py`。 |
| **R4**：中英双语同步修改时英文版漏改或误引入中文字符 | 中 / 中 | 每个波次准出前必跑 `python3 scripts/quality_check_en.py`（内置 `CJK_RE` 零残留汉字扫描与逐章 `\tag` / `eXX-YY` 1:1 序列相等校验）。 |

### 8.3 终验发布十二项硬性验收标准（Definition of Done）

全部五波次完工后，必须同时满足以下 12 条可量化终验指标方可合入主分支发布：

1. **P0 零残留**：第三部分 `P0-01`～`P0-19` 对应的 19 组全仓正则排查（含 `chapters*`、`codes/chapters/ch00/research*`、`scripts`、`assets/readme/lab`、`reports/snapshots`）全部返回 `0` 违规命中。
2. **单一事实源闭环**：所有榜单散点/帕累托图均由 `snapshot_loader.py` 从 `reports/snapshots/2026-12.json` 动态读取，零脚本内手抄榜单浮点数。
3. **首日 15 秒开箱即跑**：在全新无缓存目录执行 `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/python -m codes.chapters.ch00.first_omni_lab --save-wav` 退出码为 `0` 并成功产出可听 WAV。
4. **结构流畅零补丁号**：全书严格保持 `25` 篇主文档，无 `10a` 等字母补丁章号；`00_math-foundations.md` `< 75 KiB`（`< 700` 行）；普通话声调坍塌与语码转换已归位第 3/5 章主线。
5. **初学者零 `C` 档阻断**：原 6 个 `C` 档章（`00a, 00, 04, 06, 14, 18, 20`）的首屏 PUBD、左右镜像反置、实验室报错与排障层错位 100% 消除。
6. **文风朴实无八股**：全书 `^####\s*第[一二三四五]步` 与 `^####\s*Step\s*[1-5]:` 检出数为 `0`。
7. **全局符号 `N1–N9` 达标**：升级后的 `python3 scripts/style_lint.py --strict` 在全部 50 篇中英主章与 16 篇双语手册上达成 `0 HARD / 0 SOFT`（数学定界符 `$...$` 内零汉字）。
8. **图表极简无排版瑕疵**：158 张中英 PNG + 6 张 SVG 零标题双字词硬劈、零裸露 ASCII 下划线变量、机理仿真图 100% 显式标注 `（机理仿真）` 且零伪造商业模型标签，定量图号按出场严格递增。
9. **浏览器实验室物理保真**：`Lab 1`～`Lab 6` 零外部 CDN、零自动播放；`Lab 3` 在 `w_cfg=1.0` 时精确收敛目标流形；`Lab 6` 与第 13/15 新章数值及右手系罗盘 100% 同源。
10. **练习零原题复读**：全书 `~337` 道双语练习与正文手算框无同参复读、无跨章三连重题，附录 C 具备 `6` 道标准定理数值验证题。
11. **上游合规锁表完整**：`codes/chapters/ch00/SOURCES.lock.json` 全部 `251` 座仓库（含新增 4 座离散扩散核心仓）40-hex SHA 校验通过，根目录 `THIRD_PARTY.md` 完备。
12. **构建产物与 PDF 体积健康**：`python3 scripts/run_portable_ci.py` 全套单测与质量门禁一次全绿；`dist/omni-lm-tutorial.pdf` 与 `dist/omni-lm-tutorial-en.pdf` 均稳定落在 **`30–35 MiB`** 区间（满足 PDF/UA-1、`/Formula >= 15000`、`min_CTM >= 0.74`、零断链），`dist/` 目录零 `draft-*.pdf` 残留。


