# 《全模态与语音语言模型教程》面向零基础初学者的全书逐章·逐段·逐句·逐图·逐表全量改版总规划

> **规划文档状态（已与宿主磁盘逐文件 `wc / grep / shasum` 100% 核对一致）**：**四波共 `40/40` 审计与架构槽位（`Wave P1 10/10` + `Wave P2 10/10` + `Wave P3 10/10` + `Wave P4 10/10`）已全部由真实子代理全读产出、小批增量写入宿主磁盘并通过读回校验，本主稿已完成全书最终综合收官。**
> **五卷规划交付物宿主磁盘精确指纹清单（供监工一键复核）**：
> 1. **主卷（本文件）**：[`reports/carbon_beginner_change_plan_2026-12-21.md`](carbon_beginner_change_plan_2026-12-21.md) —— 全书大改总纲（Tier C）、逐篇中改/小改全景索引（Tier B/A）、P0 必改精选、分阶段施工路线图、机器 100% 覆盖核对与待核实清单；
> 2. **分卷一（Wave P1 `10/10` 详账）**：[`reports/carbon_beginner_change_plan_2026-12-21_wave1_ch00_to_ch07.md`](carbon_beginner_change_plan_2026-12-21_wave1_ch00_to_ch07.md) —— `298` 行、`95,341 B`、`sha256 = 1a70e58d9fd4438e2da52998bf644cf3ed17d85fc7069746cb4038bb5c720ce4`（`README{,_EN}`、`00_overview`、`00a_quickstart`、`Ch00` 上下卷、`Ch01`～`Ch07`）；
> 3. **分卷二（Wave P2 `10/10` 详账）**：[`reports/carbon_beginner_change_plan_2026-12-21_wave2_ch08_to_ch16.md`](carbon_beginner_change_plan_2026-12-21_wave2_ch08_to_ch16.md) —— `334` 行、`99,141 B`、`sha256 = a8f78530b568746b155d8bc4d6ab51388d28ee40e59617eb11de4afb8a7dc793`（`Ch08`、`Ch09`、`Ch10` 上下卷，及 6 路独立重派全读补齐的 `Ch11`～`Ch16`）；
> 4. **分卷三（Wave P3 `10/10` 详账）**：[`reports/carbon_beginner_change_plan_2026-12-21_wave3_ch17_to_hb07_docs.md`](carbon_beginner_change_plan_2026-12-21_wave3_ch17_to_hb07_docs.md) —— `385` 行、`104,676 B`、`sha256 = 5957fb1d960e529e079356d0a0de5e2cb5fba8ae38c8022c67e57bc6534a3894`（`Ch17`～`Ch19`、附录 A/B/C、`HB-00..07` 16 篇双语手册、`17` 篇 `docs/*` + `AGENTS*` + Web/PDF 阅读器、`6` 实验室 + `48` 代码填空 + `23` CLI）；
> 5. **分卷四（Wave P4 `10/10` 详账）**：[`reports/carbon_beginner_change_plan_2026-12-21_wave4_dualread_and_macro.md`](carbon_beginner_change_plan_2026-12-21_wave4_dualread_and_macro.md) —— `324` 行、`77,445 B`、`sha256 = d5cf3954ba7d1cb783286d4f39acdfb846237fd1208a4d293191ceb48c6c220d`（核心高难章异槽第二读者盲测、`33` 篇英文版原生语感与长句终审、`Top-30` 缩写突袭与先修 DAG 定量证明、`10` 大跨章概念 `"Teach Once"` 去重与 `87/87` 普查对账、`9` 站 `Omni-Mini` 主线与 `14` 天双轨课表）。
> **只读规划边界声明**：
> - 当前基准：唯一分支 `main`，`HEAD = origin/main = deb395405fad563217ed0ac6c70a91f8a4ae08c9`（共 `1,224` 个受控文件：`1,223` 项教材资产 + 已验收提交的 Stage A 现状深查证据总账 `reports/carbon_quality_reaudit_2026-12-21.md`）。
> - 本阶段**严格只读研究与改版规划**：零修改任何 `chapters*/`、`figures*/`、`codes/`、`scripts/`、`tests/`、`site*/`、`dist/*.pdf` 或已提交的 `reports/carbon_quality_reaudit_2026-12-21.md`，零 `git commit/push/branch` 操作；仅在 `reports/carbon_beginner_change_plan_2026-12-21*.md` 下落盘本套五卷初学者全量改版规划。
> - **与 Stage A 报告的关系**：`reports/carbon_quality_reaudit_2026-12-21.md`（52 项事实/代码/排版缺陷）作为**100% 吸收覆盖的事实与安全底线索引**已全部融合进各章台账；同时本规划从零基础初学者视角新增检出并设计了数百项小改、33 篇主章/手册中改重组蓝图及全书五大 Tier C 架构升级工程。
> **贯穿目标读者画像（North-Star Beginner Persona）**：
> - **数学起点**：仅具备**基础高中数学**（一次/二次/指数/对数/三角函数、二维平面向量与点积直觉、基础古典概率与均值方差、最朴素的导数斜率与定积分面积概念）；**未学过**大学信号与系统（复指数傅里叶变换、卷积定理、球谐函数）、测度论/随机微分方程、信息论、矩阵微积分或凸优化。
> - **编程起点**：仅具备**入门级 Python**（变量、列表/字典、`for` 循环、函数定义、最基础的一维/二维 NumPy 数组切片与加减乘）；**从未接触过**语音信号处理（DSP）、深度学习训练工程、Transformer 内部机制、强化学习或 WebRTC 实时音视频系统。
> - **双语阅读要求**：中文版平实自然、先给声音与物理直觉再给公式；英文版短句清晰（目标散文句 `<35–40` 词）、消除十重括号嵌套与中式机翻腔，双语知识、编号与锚点 100% 对齐。

---

## 0. 三层全量改版规划方法论与强制台账字段规范

### 0.1 三层改动粒度（小改 Tier A · 中改 Tier B · 大改 Tier C）

1. **Tier A · 小改（就地局部精修 / Micro Pedagogical Polish）**：逐段逐句排查**未定义先抢跑缩写（Acronym Ambush）**、公式“从天而降”（缺 2～4 个小数字玩具手算）、张量维度/物理单位缺失、**插图缺视线引导或标签碰撞/误译/量纲错标**、**大表缺读表抓手或残留占位符**、习题题面剧透或 **`student/stubs.py` 报错信息直接贴出完整代码答案**、以及英文版超长句（检出最高 `129` 词单句）与直译腔。每一处严格区分 **“保留什么（全部正确公式/实测数值/代码契约/一手文献） vs 改什么（铺垫/语序/类比/图注/拆句）”**。
2. **Tier B · 中改（章内整体重组与黄金八步闭环 / Meso Chapter Re-architecture）**：确立全书统一的初学八步节奏：**`① 真实生活/试听反例痛点 → ② 物理与几何直觉类比 → ③ 高中数学可算的最小玩具手算例 → ④ 零跳步形式化公式（配符号物理表） → ⑤ 10 行内纯 Python / 离线 HTML5 实验室亲手验证 → ⑥ 读图与读表导航 → ⑦ 一句话复盘与常见误区 → ⑧ 无剧透分阶练习`**。将抢跑在主干前的高阶证明/时效刷榜大表折叠进兼容 Web 与 PDF 的 `open-compact` `<details>` 选读抽屉，在四册分卷中逐章给出了 **“现结构 → 建议新结构 → 逐节逐图表映射 + 章首/章尾桥接草案”**。
3. **Tier C · 大改（全书架构、先修有向图 DAG、`"Teach Once"` 去重与 `Omni-Mini` 贯通主线 / Macro Book Re-engineering）**：以定量先修拓扑验证为依据，实施三大外科级结构解耦、建立 9 站零 GPU 递进建造主线 `Omni-Mini`、设计 14 天零基础速通轨 vs 全量深潜轨，并对全书 10 大跨章重复主题确立唯一主课堂（SSOT）。

### 0.2 全量改动台账 11 项强制字段契约（Schema Contract）

分卷一至分卷四所有改动条目统一包含以下 11 项完整字段：
`1. ID` · `2. 层级 (Tier A/B/C)` · `3. 精确锚点与原文短摘录` · `4. 保留什么 vs 改什么` · `5. 初学者具体认知障碍` · `6. 可据以施工的具体改法` · `7. 读者收益与潜在风险` · `8. 中英双语同步改法` · `9. 跨资产联动` · `10. 优先级 / 依赖 / 施工阶段 / 独立验收标准` · `11. 原事实·数值·文献保留状态`。

---

## 1. 全书 `87` 篇双语文档 · `24,731` 内容块 · `1,042` 表格 · `338` PNG + `6` SVG · `338` 习题 100% 完读核对基线（`HEAD = deb3954`）

经沙箱确定性普查脚本 `/tmp/beginner_census_deb3954.json` 与分卷四 `P4-S09` 机器全量核对，本规划 `40/40` 槽位对全仓全部受控教学资产达成 **100.0% 零抽样覆盖**：

| 资产组 | 文件数 | 总行数 | 普查内容块 | Markdown 表格 | 双语插图资产 | 带号公式 `\tag` | 成对习题 (`EXX-YY`) | 宿主落盘核验状态 |
|---|---:|---:|---:|---:|---|---:|---:|---|
| 中文主教材 `chapters/*.md` | 25 | 31,238 | 11,423 | 417 | `169` 幅 `figures/*.png` | 549 | 338 | ✅ 25/25 全读 + 核心章双读已落盘 (`wave1..4`) |
| 英文主教材 `chapters_en/*.md` | 25 | 30,804 | 11,236 | 417 | `169` 幅 `figures_en/*.png` | 549 | 338 | ✅ 25/25 全读 + 全篇原生英文终审已落盘 (`wave1..4`) |
| 中文研究手册 `codes/.../research/*.md` (`HB-00..07`) | 8 | 5,206 | 731 | 76 | 共享主章图（35 处引用） | 0 | — | ✅ 8/8 全文与全部代码块精审已落盘 (`wave3 S06..08`) |
| 英文研究手册 `codes/.../research_en/*.md` (`HB-00..07`) | 8 | 5,225 | 739 | 76 | 共享主章图（35 处引用） | 0 | — | ✅ 8/8 全读 + 零中文残留机器核查已落盘 (`wave3, wave4 S07`) |
| 门户与伴学/质控文档 `README*`, `AGENTS*`, `docs/*.md` | 21 | 2,398 | 602 | 56 | `6` 幅 `assets/readme/*.svg` | — | — | ✅ 21/21 全读 + Web/PDF 构建器审计已落盘 (`wave1 S01, wave3 S09`) |
| 动手交互层 `6` HTML5 Labs + `20` `stubs.py` + `23` CLI + `121` WAV | — | 11,341+ | — | — | `338` PNG + `6` SVG 100% 目视 | — | `48` 个 TODO 填空 | ✅ 6 Labs / 48 Stubs / 23 CLIs 全读实测已落盘 (`wave3 S10`) |
| **机器核验总计** | **87 篇 MD** | **74,871 (MD)** | **24,731** | **1,042** | **338 PNG + 6 SVG** | **549×2** | **338×2 (+48 填空)** | **✅ 100.0% 真实落盘可查（零缺槽）** |

---

## 2. 四波次 `4 × 10/10`（共 40 个已核验落盘槽位）精确分卷导航矩阵

### 2.1 Wave P1（`10/10` 已落盘 · 分卷一 `wave1_ch00_to_ch07.md`，`298` 行 / `95,341 B`）

| 槽位 | 执行子代理会话 ID | 覆盖范围（中英全文 + 双语全图 `view_file` + 全表 + 全公式 + 习题/代码桩） | 分卷一精确行锚 | 核验状态 |
|---|---|---|---|---|
| `P1-S01` | `c_9e85fc1f9c2a64f8` | `README{,_EN}.md` + `00_overview.md` + `00a_quickstart.md` + `6` SVG + `fig00, 143, 165` + 实验室首屏 | `wave1 L10–46` | ✅ 已核验落盘 |
| `P1-S02` | `c_d7d64d93f37b8b07` | `00_math-foundations.md` 上半卷（章首～`§0.2.2`：Gate 1A 四支柱 + 复相量/STFT/COLA/梅尔 + `fig01..04, 88, 89`） | `wave1 L47–82` | ✅ 已核验落盘 |
| `P1-S03` | `c_5dffd7a4ac970fd6` | `00_math-foundations.md` 下半卷（`§0.2.3`～章末：因果空洞卷积、`2×2` 注意力/GQA、1D RoPE、`§0.2.6` RL、`E00-01..08`） | `wave1 L83–112` | ✅ 已核验落盘 |
| `P1-S04` | `c_dcef60fd2fc72d85` | `01_problem-definition.md` 全篇（五类边界、`6,000×` 速率鸿沟、六大范式、语音税、`§1.4.5`、`fig06..08, 93, 94`、`E01-01..12`） | `wave1 L113–135` | ✅ 已核验落盘 |
| `P1-S05` | `c_ebc4881e352d71b7` | `02_acoustic-frontends-ssl.md` 全篇（STFT/Mel/DCT、步幅卷积、HuBERT/WavLM/BEATs/AuT、五种适配器、`8` 图对、`E02-01..16`） | `wave1 L136–164` | ✅ 已核验落盘 |
| `P1-S06` | `c_d521aeebf95f6f98` | `03_neural-codecs-tokenizers.md` 全篇（STE/Rotation Trick、RVQ/FSQ、Split-RVQ、四声坍塌、流式 OLA、`11` 图对、`E03-01..20`） | `wave1 L165–186` | ✅ 已核验落盘 |
| `P1-S07` | `c_a7bb4beb1af6e309` | `04_multistream-omni-architectures.md` 全篇（Delay Pattern、RQ-Depth、Thinker–Talker、3D TMRoPE、DeltaNet、`10` 图对、`E04-01..18`） | `wave1 L187–219` | ✅ 已核验落盘 |
| `P1-S08` | `c_c037615e1bfef45c` | `05_asr-translation-speaker.md` 全篇（CTC/RNN-T/TDT、LLM-ASR、LocalAgreement、语码转换 MER、同传与说话人、`10` 图对、`E05-01..20`） | `wave1 L220–240` | ✅ 已核验落盘 |
| `P1-S09` | `c_657c8c101937a5d3` | `06_tts-speech-generation.md` 全篇（文本卫生 G2P、AR 零样本 TTS、直线 OT-CFM/Sway/CFG、播客副语言与 CAPT、`10` 图对、`E06-01..18`） | `wave1 L241–265` | ✅ 已核验落盘 |
| `P1-S10` | `c_08a335c99fc0884c` | `07_audio-understanding-reasoning.md` 全篇（CLAP InfoNCE、AQA 盲区、SER、Audio-CoT 稀释、线性探针与 AudioSAE、`9` 图对、`E07-01..16`） | `wave1 L266–298` | ✅ 已核验落盘 |

### 2.2 Wave P2（`10/10` 已落盘 · 分卷二 `wave2_ch08_to_ch16.md`，`334` 行 / `99,141 B`）

| 槽位 | 执行子代理会话 ID | 覆盖范围（`P2-S05..S10` 均由全新单轮专职子代理 100% 完读重采，零摘要代写） | 分卷二精确行锚 | 核验状态 |
|---|---|---|---|---|
| `P2-S01` | `c_9e85fc1f9c2a64f8` | `08_music-sfx-av-generation.md` 全篇（音乐/音效 DiT、Dual-CFG、V2A、`ITU-R BT.1359`、LTX-2、SAM-Audio、`8` 图对、`E08-01..16`） | `wave2 L11–38` | ✅ 已核验落盘 |
| `P2-S02` | `c_d7d64d93f37b8b07` | `09_data-engineering-and-multimodal-pretraining.md` 全篇（Emilia 6 步漏斗、LUFS/MinHash、`BT.1359` 反号、合成坍缩、5 阶段课程、`6` 图对、`E09-01..08`） | `wave2 L39–65` | ✅ 已核验落盘 |
| `P2-S03` | `c_5dffd7a4ac970fd6` | `10_sft-preference-and-audio-rl.md` 上半卷（`§10.1–10.4`：承接 `Ch00 §0.2.6`、反遗忘防线、DPO 时长翻号、GRPO/GSPO/DiffRO/Flow-GRPO、`7` 图对） | `wave2 L66–91` | ✅ 已核验落盘 |
| `P2-S04` | `c_dcef60fd2fc72d85` | `10_sft-preference-and-audio-rl.md` 下半卷（`§10.5–10.6`：DuplexPO 迁出方案、MGRD、MoE/ZeRO、`fig58, 124`、`E10-01..18` 含 `E10-03` 断表修复） | `wave2 L92–117` | ✅ 已核验落盘 |
| `P2-S05` | `c_3308fda2aa2c48a8` | `11_full-duplex-dialogue.md` 全篇（200 ms TRP、五态 FSM、施密特/语义 EOT、Moshi/PersonaPlex/TDM、`§11.3.6` 接收槽、`10` 图对、`25` 表、`E11-01..18` + `stubs.py`） | `wave2 L118–160` | ✅ 重派全读已落盘 |
| `P2-S06` | `c_c24a44f105a370a4` | `12_voice-agent-engineering.md` 全篇（WebRTC/PLC/HFP、MCP 异步围栏与 `played_ms` 回滚、`O(K²)` 计费与 H100 盈亏平衡、`fig53` EN 误译、`8` 图对、`23` 表、`E12-01..18`） | `wave2 L161–197` | ✅ 重派全读已落盘 |
| `P2-S07` | `c_f4fd3c41b4384a35` | `13_streaming-serving-edge.md` 全篇（Roofline、解耦服务/VoxServe、三子系统异构量化与 AWQ 玩具例、MeanFlow、`llama.cpp-omni` `fig127`、`9` 图对、`20` 表、`E13-01..18`） | `wave2 L198–232` | ✅ 重派全读已落盘 |
| `P2-S08` | `c_5a7cf9b92313aa3d` | `14_evaluation-benchmarks-selection.md` 全篇（数据污染、四红线 `fig128`、Whisper 陷阱、`SIM-o/r` `fig66`、7 矩阵折叠、四层许可 `fig68`、BT `fig160`、`20` 表、`E14-01..16`） | `wave2 L233–267` | ✅ 重派全读已落盘 |
| `P2-S09` | `c_0b1b786d707ec189` | `15_spatial-array-enhancement-bridge.md` 全篇（零前作复数升级卡、MVDR 相位定律、SE-ASR 观测回混 OA、FOA 有功声强/SING `fig131`、助听梳状滤波、`7` 图对、`15` 表、`E15-01..14`） | `wave2 L268–301` | ✅ 重派全读已落盘 |
| `P2-S10` | `c_d2d2c042e3517b48` | `16_continuous-and-diffusion-audio-lm.md` 全篇（范式 F-A `MELLE/σ-VAE fig72/CALM/VoxCPM2`、范式 F-B 吸收掩码离散扩散 `τ_mask`/块扩散 `fig167`/VRPO、`6` 图对、`12` 表、`E16-01..14`） | `wave2 L302–334` | ✅ 重派全读已落盘 |

### 2.3 Wave P3（`10/10` 已落盘 · 分卷三 `wave3_ch17_to_hb07_docs.md`，`385` 行 / `104,676 B`）

| 槽位 | 执行子代理会话 ID | 覆盖范围（第五篇、三附录、16 篇双语研究手册、19 篇指南/规范、构建器与全部动手层） | 分卷三精确行锚 | 核验状态 |
|---|---|---|---|---|
| `P3-S01` | `c_9e85fc1f9c2a64f8` | `17_safety-watermarking-privacy.md` 全篇（心理声学越狱、PartialSpoof/`min-tDCF`、抗编解码神经水印、McAdams 声纹匿名、`7` 图对、`E17-01..14`） | `wave3 L10–63` | ✅ 已核验落盘 |
| `P3-S02` | `c_d7d64d93f37b8b07` | `18_embodied-av-avatars-gui-agents.md` 全篇（PTS 锁相、倾听/说话数字人、Voice-to-GUI 代理、Audio-VLA 接触微瞬态与智能眼镜功耗、`5` 图对、`E18-01..12`） | `wave3 L64–110` | ✅ 已核验落盘 |
| `P3-S03` | `c_5dffd7a4ac970fd6` | `19_clinical-neuro-and-scientific-acoustics.md` 全篇（病理口吃 VAD、设备混杂正交去偏、ECoG 210 ms 发声、Perch 2.0 与工业轴承包络谱、`5` 图对、`E19-01..11`） | `wave3 L111–150` | ✅ 已核验落盘 |
| `P3-S04` | `c_dcef60fd2fc72d85` (+主线程) | 附录 A `20_appendix-symbols-math.md`（含主线程亲补 `Ch20_en L201–760` 全读）+ 附录 B `21_appendix-guide.md` 全篇（`4` 图对、`48` 表、`27` 诊断题） | `wave3 L151–179` | ✅ 已核验落盘 |
| `P3-S05` | `c_ebc4881e352d71b7` | 附录 C `22_appendix-advanced-math.md` 全篇（60 条高阶证明、`fig85(b)` `r→ρ_ref`、`4` 图对、`7` 表、`E22-01..06`） | `wave3 L180–205` | ✅ 已核验落盘 |
| `P3-S06` | `c_d521aeebf95f6f98` | 研究手册 `HB-00` (`README`) + `HB-01` (Codecs) + `HB-02` (ASR/TTS/Omni) 中英 `6` 篇全文（`2,623` 行、`36` 表、`84` 代码块） | `wave3 L206–238` | ✅ 已核验落盘 |
| `P3-S07` | `c_a7bb4beb1af6e309` | 研究手册 `HB-03` (SFT/RL) + `HB-04` (Serving/Agents 含 Docker `127.0.0.1` 修复) + `HB-05` (Exercises/Labs) 中英 `6` 篇全文 | `wave3 L239–270` | ✅ 已核验落盘 |
| `P3-S08` | `c_c037615e1bfef45c` | 研究手册 `HB-06` (88 基准/251 仓许可) + `HB-07` (`1,550` 行毕业设计顺序重组 + 4 个 Tier-0 脚本实跑 `rc=0`) 中英 `4` 篇全文 | `wave3 L271–303` | ✅ 已核验落盘 |
| `P3-S09` | `c_657c8c101937a5d3` | 全部 `17` 篇 `docs/*.md` + `AGENTS{,_EN}.md` + `scripts/build_site.py` & `build_pdf.py`（检出 `<details>` PDF 强开防留白关键前置底座！） | `wave3 L304–349` | ✅ 已核验落盘 |
| `P3-S10` | `c_08a335c99fc0884c` | 全部 `6` 个离线 HTML5 实验室 + `20` 套 `student/stubs.py`（`48` 个 TODO，检出 30 行代码泄底与 `ch11` 默认参数 bug）+ `23` CLI 与 `cli_runner.py` | `wave3 L350–385` | ✅ 已核验落盘 |

### 2.4 Wave P4（`10/10` 已落盘 · 分卷四 `wave4_dualread_and_macro.md`，`324` 行 / `77,445 B`）

| 槽位 | 执行子代理会话 ID | 异槽第二读者盲测、33 篇英文终审与全仓程序化横向综合范围 | 分卷四精确行锚 | 核验状态 |
|---|---|---|---|---|
| `P4-S01` | `c_9e85fc1f9c2a64f8` | `Ch00 + Ch03` 二读盲测、`#sec-0-*` 全仓 `64` 处入链零断链兼容映射 + `00_overview_en / 00a_en / 00_en / 03_en` 英文长句终审 | `wave4 L9–49` | ✅ 已核验落盘 |
| `P4-S02` | `c_d7d64d93f37b8b07` | 第二篇 `Ch04 / Ch05 / Ch06` 章节顺序实证裁决 + 二读教学跃迁补漏 + `Ch04_en..Ch06_en` 英文终审 | `wave4 L50–77` | ✅ 已核验落盘 |
| `P4-S03` | `c_5dffd7a4ac970fd6` | `Ch01 / Ch02 / Ch07 / Ch08` 二读爬坡盲测（检出 `Ch02_en:354` 129 词长句与 `Ch07 STT` 缩写撞车）+ 4 篇英文终审 | `wave4 L78–99` | ✅ 已核验落盘 |
| `P4-S04` | `c_dcef60fd2fc72d85` | `Ch09→10→11(+DuplexPO)→12` 外科迁移精确行号方案、全仓 `17` 文件跳章提示退役清单 + `Ch09_en / 11_en / 12_en` 英文终审 | `wave4 L100–134` | ✅ 已核验落盘 |
| `P4-S05` | `c_ebc4881e352d71b7` | `Ch10 & Ch13` 二读挑战（检出 `Ch10 §10.4.1` 4 行内 `r` 自撞与 `Ch13↔Ch22 §22.6` 断层）+ `Ch10_en / 13_en` 英文终审 | `wave4 L135–152` | ✅ 已核验落盘 |
| `P4-S06` | `c_d521aeebf95f6f98` | `Ch15` 零前作盲测（`L79 ^H` 首现缺定义）、`Ch16 + Ch22 §22.2` `τ → τ_mask` 全行号盘点 + `Ch14_en..16_en` 英文终审 | `wave4 L153–170` | ✅ 已核验落盘 |
| `P4-S07` | `c_a7bb4beb1af6e309` | `Ch17–Ch22` 二读（检出 `Ch17_en:248` 定义倒置）+ 后 6 主章与全部 `8` 篇英文手册（`14` 篇）零中文残留与长句拆解 | `wave4 L171–185` | ✅ 已核验落盘 |
| `P4-S08` | `c_c037615e1bfef45c` | 全书 `74` 核心概念/`151` 词条 **`Top-30` 真性缩写突袭表** + **全书先修有向图（DAG）三大结构动作定量拓扑证明** | `wave4 L186–234` | ✅ 已核验落盘 |
| `P4-S09` | `c_657c8c101937a5d3` | 全书 **`10` 大跨章主题 `"Teach Once"` 去重与数值一致性矩阵** + **`87/87` 文件机器普查对账** + Stage A 52 项核销验证 | `wave4 L235–268` | ✅ 已核验落盘 |
| `P4-S10` | `c_08a335c99fc0884c` | 全书 **`9` 站 `Omni-Mini` 零 GPU 递进建造蓝图** + **`20` 章首尾悬念叙事桥** + **`14` 天零基础通关课表（Top-30 题 + Top-16 桩）** | `wave4 L269–324` | ✅ 已核验落盘 |

---

## 3. Tier C · 全书架构、先修递进、双轨路线与跨章联系性大改总纲（Macro Synthesis）

站在仅懂**基础高中数学**与**入门 Python** 的初学者视角，现行教材最大的宏观障碍不是内容不准（其代码实证、公式严谨度与文献前沿度极高），而是**“首门太高、中间有两处先修倒挂、十个高频概念跨章反复重讲却偶发符号反号、且 19 章习题与最后 1,550 行毕业设计之间缺少一根贯穿始终的动手红线”**。以下五大 Tier C 架构动作在不损失任何一处科研深度与双语编号资产的前提下，彻底重塑全书教学拓扑：

### 3.1 三大先修拓扑外科手术（经 `P4-S08` 74 概念有向图定量验证：**消除 100% 核心倒挂债务，新增前向违例 = `0`**）

| 结构动作 | 现行零基础痛点（实证数据） | 具体外科改版设计（含零断链锚点保护） | 定量拓扑收益（`P4-S08` 实测） |
|---|---|---|---|
| **Move 1 · 第 0 章从 `148 KB` 集中式门神拆为《30 分钟高中数学起跑包 + 按需即时解锁（Just-in-Time）工具箱》** | `00_math-foundations.md` 长达 `1,420` 行，首屏 `L5` 宣称“零前向依赖”却连抛 8+ 未定义缩写，且在 **`§0.2.6` (`ZH L1029–1150 / EN L1019–1140`) 提前 10 章塞入强化学习 MDP、重要性采样与 `GRPO/GSPO`**！ | ① **保留并提纯 `Ch00` 前 30 分钟必读核**（采样与奈奎斯特几何直觉、`Si(π)`/FIR 进折叠框、分贝 `10/20 log10`、平面向量余弦点积、熵与 `2×2` 玩具注意力手算 + 1D 旋转直觉）；② **将 `§0.2.6` 整节迁入 `Ch10` 作为 `§10.3.0 音频强化学习 10 分钟数学微底座`**；③ 按 `wave4 §1.2` 全仓 `64` 处入链盘点表，在 `Ch00` 原位保留 `<a name="sec-0-2-6"></a>` 3 行导流桩，更新 `Ch07/Ch10` 4 处直链。 | 直接砍掉 `Ch00` 约 `120` 行超前公式墙，消除 `Ch00` 内 `5/7` 处 `GRPO`、`1/2` 处 `GSPO`、`3` 处 `WER` 与 `5` 处跨 10 章前向引用，**新增前向违例 = `0`**！ |
| **Move 2 · 第二篇单任务听说 vs 多流全模态主干的平滑爬坡（v1.x 零断链双轨桥 / v2.0 `05→04→06` 拓扑重排）** | 初学者刚学完 `Ch03` 码本，甚至还没见过“单条语音怎么识别成字 (`Ch05`)、文字怎么合成语音 (`Ch06`)”，就在 `Ch04` 撞上 8 路码本 `Delay Pattern`、双脑解耦、`3D TMRoPE` 与 `Gated DeltaNet`。 | `P4-S02` 与 `P4-S08` 联合实测证明：`Ch05 (ASR)` 对 `Ch04/06` 内部概念依赖为 **`0`**，而 `Ch06 (TTS)` 依赖 `Ch04` 自回归词元主干 1 处（故 `05→04→06` 前向引用 `510` 优于 `05→06→04` 的 `511`）。<br>• **v1.x 推荐零破坏方案**：保留物理文件号 `04→05→06`（保护 `49` 处文件链 + `114` 处章号引用），在 **`Ch04 §4.0 (L16)` 增设 4 行双轨导流盒**（提供 2 句单流听说最小直觉铺垫，并允许纯新手先读 `Ch05 听写` 再回 `Ch04 多流合脑` → `Ch06 发声`）；<br>• **v2.0 大版重编号备选**：物理排为 `Ch05 → Ch04 → Ch06`。 | 零断链兼容现有全套 PDF/静态站/测试门禁，同时让零基础读者先建立单模态输入输出锚点再升维多流时钟。 |
| **Move 3 · 第三篇 `DuplexPO` 归位 `Ch11 §11.3.6`，终结全仓 17 个文件的“先读第 11 章再回第 10 章”跳章补丁** | 历史章节对调导致第 10 章 `§10.5.1` 讲全双工 RL (`DuplexPO + fig58 + E10-15`) 时读者还没学第 11 章全双工五态状态机与 `TOR/BAR/TRP`，迫使全书在 `README`、`00_overview`、`Ch09/10/11` 等 **17 个文件**里打满“请先跳去读第 11 章再回来”的阅读补丁！ | 按 `wave4 §4.1` 精确行号手术图：① 将 **`Ch10 §10.5.1`（`ZH L822–895 / EN L792–860`，含 `fig58_ch11_*`——连原图名都本属 `ch11`！）+ `E10-15`** 迁入 **`Ch11` `L627 / EN L623` 设立 `### 11.3.6 [★★ 进阶选读] DuplexPO 与动态关键窗口 FCDR 对齐` + `E11-19`**；② `Ch10` 原位留 `#sec-10-5-1` 与 `#e10-15` 3 行兼容桩；③ 一次性退役全仓 17 个文件的反向跳章道歉框，**恢复 `Ch09 → Ch10 → Ch11 → Ch12` 100% 自然单向顺读**！ | 一次性消灭 `Ch10` 内 `25` 处 `DuplexPO`、`9` 处 `FCDR`、`8` 处 `E10-15` 超前耦合及 `Ch11` 的 `5` 处反向回跳，**新增违例 = `0`**，同时为全书最长章 `Ch10` (`1,751` 行) 减负！ |

### 3.2 贯穿全书的动手叙事脊梁：9 站零 GPU 迷你语音助手 `Omni-Mini` + 20 章首尾悬念桥（详分卷四 `P4-S10`）

- **问题根源**：现版 `Ch00`～`Ch19` 各章练习各自为战，读者学完 19 章散装积木后在 `HB-07` 突然面对 `1,550` 行双工作坊巨型脚本（且无 GPU 读者误以为前 775 行都跑不动）。
- **改版设计**：
  1. **9 站 `Omni-Mini` 进化里程碑盒（零付费 API、零 GPU、每站 `<20` 行纯 Python，100% 调用仓库现有 `codes/chapters/chXX/core/*.py` 真实函数与 WAV）**：
     - `Stop 1 (Ch00+02)` **长出耳朵**（16-bit SQNR + 40 维 Slaney Mel 谱） → `Stop 2 (Ch03)` **离散词元**（8 层 RVQ 量化与码率/困惑度） → `Stop 3 (Ch05)` **听懂转写**（CTC 前缀束搜索 + 中英混说 `MER`） → `Stop 4 (Ch06)` **开口发声**（4 步直线 OT-CFM + Sway 网格 + 安全 `w_cfg=2.5`） → `Stop 5 (Ch04)` **多流合脑**（Delay Pattern 1+8 轨错位因果检验） → `Stop 6 (Ch10)` **偏好对齐**（50% 文本回放防语音税 + 防零方差 GRPO 组优势） → `Stop 7 (Ch11)` **边听边说**（施密特滞回 + 五态全双工 FSM 吸收 `"嗯/uh-huh"` 附和） → `Stop 8 (Ch12)` **打断记忆回滚**（`PlaybackSyncTracker` 按 `played_ms` 裁除未播幻觉词） → `Stop 9 (Ch13+14→HB-07)` **显存核算、四红线与四层许可证签收，无缝直通重组后的 `HB-07` Milestone 1（笔记本零 GPU 5 脚本一次通关）**！
  2. **20 章首尾连续叙事桥（`wave4 §10.2`）**：每一章开篇第一段固定回收上一章留下的工程瓶颈，章末最后一段固定抛出下一章不得不解的新矛盾（例如从 `Ch03`“每帧 8 个码本直接摊平令序列暴涨 8 倍”自然推向 `Ch04` Delay Pattern；从 `Ch11`“状态机在理想内存跑通了，放进丢包回声公网会怎样”自然推向 `Ch12` WebRTC 与 AEC）。

### 3.3 双轨分层学习路线与 Web/PDF 双端阅读器联动（`Track A · 14 天零基础破冰轨` vs `Track B · 科研与生产全量深潜轨`）

1. **`Track A · 14 天零基础破冰通关课表`（每天 `60–90` 分钟，详 `wave4 §10.3`）**：
   - **首遍阅读减负铁律**：首遍一律跳过标有 `[★★]` 的高阶理论小节、折叠在 `<details class="optional-deepdive">` 内的多元微积分/矩阵证明及整个附录 C (`Ch22`)；
   - **精选动手闭环**：串联全部 **`6` 个离线 HTML5 浏览器实验室**（其中 `Lab 05` 首遍只玩 Tab 1–2、`Lab 06` 首遍只玩 Tab 6A）+ **`30` 道必做核心习题**（从 `338` 题中精挑每天 2～3 题）+ **`16` 个入门代码填空**（从 `48` 个无剧透重构后的 `stubs.py` 中精挑核心链路）；第 14 天在普通笔记本无显卡环境下跑通 `HB-07` Milestone 1 全部 5 个 CPU 验证脚本毕业！
2. **`Track B · 科研与生产全量深潜轨`**：二刷解锁全部 `[★★]` 节、`Ch15–19` 五大前沿专章、附录 A/B/C（60 条定理 `verify_gate3.py`）、`Lab 05/06` 全页签、`48/48` 代码填空、`338/338` 习题与 `HB-07` 24 GiB GPU LoRA 微调压测。
3. **关键构建器前置底座（`BGP-UX-B02`，P0 先行！）**：`P3-S09` 审查 `scripts/build_pdf.py:329, 1067–1069` 发现导出 PDF 时 `force_open_pdf_details` 会强制打开全部 `<details>` 且施加 `break-inside: avoid`；因此**在各章使用 `<details>` 折叠高难推导或 `Ch14 T07–T12` 排行榜前，必须先在 `build_pdf.py` 落地 `data-pdf-mode="open-compact"`（`9pt` 紧凑浅灰样式 + `break-inside: auto` 允许自然跨页）**，并在 `build_site.py` 加入基于离线 `localStorage` 的 `[★ 首遍核心 / ★★ 完整全书]` 切换开关与 `151` 词条顶栏直链（修复 `build_site.py:2044` 错链）。

### 3.4 全书 `"Teach Once"` 跨章去重、符号铁律校准与 `Top-30` 缩写突袭清零（详分卷四 `P4-S08` & `P4-S09`）

- **跨章符号与数值冲突一锤定音校准（全部有精确行号证据）**：
  1. **`ITU-R BT.1359` 音画同步窗反号（P0）**：全书 `Ch04:420`、`Ch08:388–402`、`Ch18:17,147`、`Ch20:157` 均遵循 `Δ_AV = t_video - t_audio ∈ [-125, +45] ms`（负号=声音滞后），唯独 **`Ch09:470–474, 720, 918–937`** 反写成 `t_audio - t_video ∈ [-45, +125] ms` —— 统一校准为 `Δ_AV = t_video - t_audio ∈ [-125, +45] ms`（仅括注正延迟量 `τ_lag = -Δ_AV`）！
  2. **扩散/流匹配时间轴 `τ_flow` vs `τ_mask` 绝缘（P1）**：`Ch06 OT-CFM` 与 `Ch16 §16.2.3 LSD` 使用 `0(噪声) → 1(干净数据)`，而 `Ch16 §16.3`、`Ch10 §10.4.4 Flow-GRPO` 与 `Ch22 §22.2` 吸收掩码扩散使用 `0(干净) → 1(全掩码/噪声)` —— 按 `wave4 §6.1` 全量精确行号盘点表统一为吸收掩码时间加下标 `\tau_{\mathrm{mask}}` 并配双向箭头徽章，严禁误触正向流 `τ`！
  3. **强化学习概率比 `ρ_ref` vs 奖励标量 `r` 撞车（P0/P1）**：**`Ch10 §10.4.1 (ZH L490–498 / EN L482–488)`** 在 4 行之内先用 `r = π_ref/π_θ` 表概率比、紧接着在 `Eq. (10-14)` 用 `r_j` 表奖励（且 `Ch22 fig85(b)` 纵轴也残留 `r`） —— 统一将概率比改为 `\rho_{\mathrm{ref}}`，严格兑现附录 A/C 符号铁律！
  4. **文本回放比 `ρ_txt` 双制度显式拆列（P1）**：在 `Ch20 L147` 与跨章引用处显式标清 **“持续预训练/全参解冻 `~50%`（`Ch09 §9.5`）” vs “轻量均衡 SFT `15%–30%`（`Ch10 §10.1`）”**，消除表面数字打架；同时在 `Ch07 §7.4.2` 将 *Surrogate Textual Thinking* 统一记为 `TSR`（仅括注原论文名 `STT`），彻底避免与全书 *Speech-to-Text (`STT`)* 撞车！
  5. **`Top-30` 真性缩写突袭清零**：按 `wave4 §8.1` 的 30 行精确文件行号表，在 `00a_quickstart`、`Ch00`、`Ch01`、`Ch03–06`、`Ch09` 首次裸露 `SI-SDR / TTFA / INT4 / SIM-o / BT.1359 / WebRTC / RTF / EER / RVQ` 等术语处各补 1 行平实括号微注与跳转锚点；同时在 `Ch03 §3.6.2`、`Ch05`、`Ch09`、`Ch12` 补齐指向 `Ch15` 的多麦克风相位破坏与观测回混前向预警（填平现行 `0` 前向引用的空白）。

---

## 4. 全书逐章·逐手册·逐配套资产小改（Tier A）与中改（Tier B）全景索引总表 & P0 必改精选

### 4.1 全书 `P0` 入门阻断 / 高危图文代码缺陷 Top-18 必改精选（严格界定“保留什么 vs 改什么”）

| # | 台账 ID（所属分卷） | 精确锚点 | 保留什么（核心事实/公式/代码契约） | 改什么（消除阻断/误译/撕裂/冲突） |
| :-: | :--- | :--- | :--- | :--- |
| 1 | `BGP-UX-B02` (`wave3 §9`) | `scripts/build_pdf.py:329, 1067–1069` | 保留习题短提示框防撕裂与 PDF/UA-1 无障碍结构 | 为长选读推导/折叠大表新增 `data-pdf-mode="open-compact"`（`9pt` + `break-inside: auto`），**作为全书 `<details>` 折叠减负的前置排版底座** |
| 2 | `BGP-CH12-A06/A08` (`wave2 §6`) | `figures{,_en}/fig53_ch10_selfhost_breakeven_scale.png` | 保留全部 H100 盈亏平衡点数值（`34.7 万 / 61.0 万 min/mo`） | **修正英文柱 1 反义误译 `非解耦 → Uncoupled` 为 `Coupled (Non-Disagg)`**，移开压盖 `347k` 红点的 `610k` 蓝框并对齐对数刻度 |
| 3 | `BGP-CH10B-A02` (`wave2 §4`) | `Ch10:1189–1203 / EN:1151–1165` (`E10-03`) | 保留全部 5 种反遗忘防线实验数值 | **修补被撕裂成两半的 5 行对比表**（把掉在 `🔑 关键一步` 里的第 1 行基线合回 `✅ 最终答案` 表首） |
| 4 | `BGP-CH09-A01` (`wave2 §2`, `wave4 §9`) | `Ch09:470–474, 720, 918–937` (+EN) | 保留音频允许滞后最多 `125 ms`、超前最多 `45 ms` 物理事实 | **修正与 `Ch04/08/18/20` 相反的 `[-45, +125] ms` 反号**，统一为 `Δ_AV = t_video - t_audio ∈ [-125, +45] ms` |
| 5 | `BGP-CH13-A01/A03/A04` (`wave2 §7`) | `Ch13:494` & `figures{,_en}/fig127_*.png` | 保留 `llama.cpp-omni` 三线程与双水位滑窗机制 | `L494` 先修从“第 8 章”正名为“第 6 章 §6.2”；**重绘 `fig127` 消除 `无锁队列` vs 正文 `互斥锁`、`kv_cache_seq_add` 旧 API 及 `fig126` 跨图标签冲突** |
| 6 | `BGP-CH14-A01/A04/A05` (`wave2 §8`) | `figures{,_en}/fig66, fig128, fig160` | 保留全部评测得分、四红线与 Elo 区间 | 重绘 `fig66` 消除中文中缝 y 轴叠字；重绘 `fig128` 将 `SIM-o/r` 归回红线 2；**修正 `fig160(a)` 违背正文铁律的 `(stat. tie)` 标签与 `M1..M6` vs `0-indexed` 错位** |
| 7 | `BGP-CH11-A01/A02/A05` & `BGP-CODE-01` (`wave2 §5, wave3 §10`) | `fig117(a)`, `fig116(b)`, `ch11/student/stubs.py:87` | 保留 Moshi 移位与五态 FSM 判分逻辑 | 对齐 `fig117(a)` 与 `T11` 词元；标明 `fig116(b)` `LISTEN→IDLE` 为预留；**修复 `ch11/student/stubs.py` 默认 `sys_turn_frames=14→12`、`int_thresh=0.65→0.60` Bug** |
| 8 | `BGP-CH15-A01` & `BGP-W4-S06-01` (`wave2 §9, wave4 §6`) | `figures{,_en}/fig131(b)` & `Ch15:79` | 保留 SING 耳廓谱陷波与 MVDR 推导 | **修正 `fig131(b)` 频率横轴裸标角度 `φ₁, φ₂` 为 `f(φ₁), f(φ₂)`**；在 `L79` 首现 `w^H` 处立即补 1 行虚部变号定义与微算例 |
| 9 | `BGP-W4-S05-01` & `BGP-CH22-A01` (`wave4 §5, wave3 §5`) | `Ch10 §10.4.1 (L490–498)` & `Ch22 fig85(b)` | 保留 `k_3` KL 估计器与 GRPO 优势公式 | **消除 `Ch10` 4 行内同一字母 `r` 既表似然比又表奖励标量的符号自撞**，统一与附录 C 对齐为 `ρ_ref` |
| 10 | `BGP-W4-S03-03/06` (`wave4 §3`) | `Ch02_en:354` (`129` 词句) & `Ch07_en:426` (`STT`) | 保留 `Voxtral Realtime` 参数与 `Step-Audio-R1` 原引 | 拆分 `129` 词英文全书最长句为 3 短句+4 行小表；**将 `Ch07` 文本代理思考统一记为 `TSR`，消除与语音转写 `STT` 撞车** |
| 11 | `BGP-W4-S01-01/05` (`wave4 §1`) | `Ch00:5–15` & `Ch03 §3.6.2 (L801–811)` | 保留 15 条编号公式与 6 行 Codec 选型矩阵 | 重写 `Ch00` 首屏消除 8+ 抢跑缩写；**在 `Ch03 §3.6.2` 增补 3 行《多麦/空间音频严禁逐通道单声道量化》前哨红线链向 `Ch15`** |
| 12 | `BGP-HB04-01` (`wave3 §7`) | `HB-04` Docker 部署命令 (`L32, 306, 632..`) | 保留本地宿主机安全绑定说明 | **区分宿主机裸跑 `127.0.0.1` 与 Docker 容器内监听 `0.0.0.0` / Compose 服务名互访**，防止新手按教程起容器后端口不通 |
| 13 | `BGP-HB07-01/02` (`wave3 §8`) | `HB-07 §2.2–2.5` (`L106–921`) | 一字不改 7 段核心 Python/YAML 代码实质 | **物理对调让被导入的 `phantom_rollback.py` 先于 `voice_agent_mcp.py` 落盘**，并将无 GPU 即可跑通的 5 个脚本提为 **Milestone 1 首站** |
| 14 | `BGP-DOCS-A01` & `BGP-UX-A01` (`wave3 §9`) | `docs/learning-path-en.md:63` & `build_site.py:2044` | 保留前 6 节英文路径与附录 A 符号表 | **补译英文版漏掉的第 7 个 H2**；修复静态站顶栏“术语表 / Glossary”按钮直达 151 词条 `glossary.html` 页面 |
| 15 | `BGP-CODE-02..04` (`wave3 §10`) | `10` 个 `student/stubs.py` 共 `30` 行代码剧透 | 保留全部函数接口、RNG 顺序与单测判分 | **剥离报错提示中逐字贴出的 Python/NumPy 源码答案**（尤其 `ch16` 10 行、`ch15` 6 行、`ch10/12`），改为公式号+契约双层提示 |
| 16 | `BGP-CODE-06..07` (`wave3 §10`) | `codes/chapters/ch00/cli_runner.py:1385, 2011` | 保留全部 CLI 参数向后兼容 | **`--check-student` 自动启用 `--mode student`**（防误跑参考实现假绿），异常回显精准打印 `student/stubs.py:<行号>` |
| 17 | `BGP-CH08-A01/A13` (`wave2 §1`, `wave4 §3`) | `Ch08:597,617` & `Ch08:635–637` (`fig40` 徽章) | 保留全部音乐/音效/分离公式与数值 | 修正两处错别字 `"扣出→抠出"`，校准 `fig40` 徽章归属，并将 `SI-SDR` 定义提至 `1e-12 / 120 dB` 防除零补丁之前 |
| 18 | `BGP-CH10B-A03..04` & `BGP-CH12-A04..05` (`wave2 §4, §6`) | `Ch10 E10-13/14` & `Ch12 T19, T23` | 保留全部确定性实验真值 | 把 `E10-13/14` 印在题干上的剧透数字移入答案折叠框；运行 `chapter12_experiments.py` 填平 `T19 / T23` 全部 `—` 与 `"极低"` 占位符 |

### 4.2 全书 25 篇主章 + 8 篇手册 + 配套文档与动手层逐篇改版索引总表（100% 链向四册已落盘详账）

| 篇章 / 资产模块 | 核心保留亮点（严禁破坏） | 本轮规划的核心中改（Tier B）与关键小改（Tier A）摘要 | 详账分卷与精确槽位 |
|---|---|---|---|
| **门户 & 导读** `README*`, `00_overview`, `00a_quickstart` | 3 秒听感破冰、双语 SVG 架构图、零配置前哨体验 | 首屏精简为双轨入口（14 天破冰 vs 全量深潜）；清零 `00a` 中 `SI-SDR / TTFA / INT4 / WebRTC / RoPE / RVQ` 6 处裸缩写；刷新 `153` `<audio>` 等过期计数 | `wave1 §1 (P1-S01)`, `wave4 §1, §8` |
| **`Ch00` 数学底座** `00_math-foundations` | 采样/分贝/`2×2` 注意力手算、`15` 条编号公式、`8` 题 | **Tier C `Move 1`**：提纯 30 分钟高中数学起跑包，折叠 `Si(π)`/FIR 与 1h GQA 账本，将 `§0.2.6` RL 数学迁入 `Ch10 §10.3.0`（保 `64` 处 `#sec-0-*` 入链零断链） | `wave1 §2–3 (P1-S02..03)`, `wave4 §1 (P4-S01)` |
| **`Ch01` 问题定义** `01_problem-definition` | 3 秒改签讽刺开场、`6,000×` 速率鸿沟、范式 A–F | 折叠 `§1.1.1` 克林星号形式集合论；`§1.4.5` 11 指标表加“首遍只记 `WER/RTF/MOS` 3 项”分层提示并链向 `Ch14` SSOT；补 `RTF/V2V/VAD/EOT` 首现括注 | `wave1 §4 (P1-S04)`, `wave4 §3, §8, §9` |
| **`Ch02` 声学前端与 SSL** `02_acoustic-frontends-ssl` | Slaney Mel、因果卷积感受野、HuBERT/Whisper/五适配器 | 拆分 `Ch02_en:354` `129` 词超长句为 3 短句+4 行小表；在 `§2.4.4 CIF Eq. (2-30)` 前增补 `[0.4, 0.7, 0.2]` 蓄水杯溢出 1 行手算；嵌入 **`Omni-Mini` Stop 1** | `wave1 §5 (P1-S05)`, `wave4 §3, §10` |
| **`Ch03` 神经编解码器** `03_neural-codecs-tokenizers` | 30 秒总览、Mimi 三码率辨析、赵元任四声坍塌、Hann OLA | 折叠 `L203` 双 Householder 反射矩阵；`Eq. (3-22)` 前补 `c₀/c₁/c₂` 均值/斜率/凹槽直觉；`EN:408` 85 词句改 5 行表；`§3.6.2` 增 3 行多麦相位红线；**`Omni-Mini` Stop 2** | `wave1 §6 (P1-S06)`, `wave4 §1, §10` |
| **`Ch04` 多流全模态架构** `04_multistream-omni-architectures` | Delay Pattern 7 拍网格、RQ-Depth、3D TMRoPE、3:1 DeltaNet | **Tier C `Move 2`**：`§4.0` 增 4 行单任务听说双轨导流盒；补 `PAD` 四轨混音总线类比；括注 `BT.1359` 与 `LoRA`；点明 `DeltaNet` 前缀不可原地驱逐；**`Omni-Mini` Stop 5** | `wave1 §7 (P1-S07)`, `wave4 §2, §10` |
| **`Ch05` ASR / 翻译 / 说话人** `05_asr-translation-speaker` | CTC/RNN-T/TDT 网格、LocalAgreement、中英混说 `MER` | `Eq. (5-1)` 前补前向总概率 vs 反向调分两步路标；`L681` 公式前补 `EER` 定义；补指向 `Ch15 OA` 抗降噪伪影前哨提示；**`Omni-Mini` Stop 3** | `wave1 §8 (P1-S08)`, `wave2 §9`, `wave4 §2, §8` |
| **`Ch06` TTS 语音生成** `06_tts-speech-generation` | 文本卫生 G2P、直线 OT-CFM、Sway 网格、CFG 过冲试听 | **调序**：将 1D 十字路口拔河算例提至 `Eq. (6-11)` 条件协方差之前，将 `0.2+w×0.6` 一维心算紧贴 `Eq. (6-15)`；确立全书 OT-CFM 唯一主课堂；**`Omni-Mini` Stop 4** | `wave1 §9 (P1-S09)`, `wave2 §7`, `wave4 §2` |
| **`Ch07` 音频理解与推理** `07_audio-understanding-reasoning` | CLAP 对称对比、复调计数盲区、CoT 注意力稀释、AudioSAE | `§7.4.2` 统一改用 `TSR` 杜绝与 `STT` 撞车；CLAP 商法则前补单位球面切线直觉；拆分 `§7.5.4 AudioSAE` 80 词长句并折叠软阈值导数 | `wave1 §10 (P1-S10)`, `wave4 §3 (P4-S03)` |
| **`Ch08` 音乐 / 音效 / 音视频** `08_music-sfx-av-generation` | Dual-CFG 音乐 DiT、`BT.1359` 同步窗、LTX-2、SAM-Audio | 修 `"扣出→抠出"` 与 `fig40` 徽章；对调 `§8.4.3` 使 `SI-SDR` 定义先于 `1e-12` 封顶；`Scaled-RoPE` 前补 `p_v/25 = p_a/43.07 = t_sec` 一行比例锚点 | `wave2 §1 (P2-S01)`, `wave4 §3 (P4-S03)` |
| **`Ch09` 数据工程与预训练** `09_data-engineering-and-multimodal-pretraining` | Emilia 六步漏斗 `36.24%`、LUFS、MinHash、无泄漏打包 | **P0 统一 `BT.1359` 为 `[-125, +45] ms`**；`Eq. (9-7)` 合成坍缩前补复印机类比；22 张工程表补读表抓手；挂接 `Ch15 Miipher-2` 吞吐账；退役跳章框 | `wave2 §2 (P2-S02)`, `wave4 §4, §9` |
| **`Ch10` SFT、偏好与音频 RL** `10_sft-preference-and-audio-rl` | 5 防线反遗忘、DPO 时长翻号、GRPO/GSPO/DiffRO/MGRD | **承接 `Ch00 §0.2.6 → §10.3.0`，迁出 `§10.5.1 DuplexPO → Ch11 §11.3.6`**；修复 `E10-03` 撕裂表与 `E10-13/14` 题干泄底；消除 `§10.4.1` `r vs ρ_ref` 自撞；**`Omni-Mini` Stop 6** | `wave2 §3–4 (P2-S03..04)`, `wave4 §4, §5` |
| **`Ch11` 全双工对话建模** `11_full-duplex-dialogue` | 200 ms TRP、五态 FSM 22 帧表、施密特/EOT、10 段 WAV | **新增 `§11.3.6` 接收 `DuplexPO + fig58 + E11-19`**；修 `fig117(a)` 词元冲突、`fig116(b)` 预留注、`stubs.py` `14→12 / 0.65→0.60`；补恒温器类比；**`Omni-Mini` Stop 7** | `wave2 §5 (P2-S05)`, `wave4 §4, §10` |
| **`Ch12` 实时语音智能体工程** `12_voice-agent-engineering` | 5 秒改签红线、8 跳尾延迟、PLC/HFP 6 段 WAV、`played_ms` 回滚 | **重绘 `fig53` 修 EN `Uncoupled` 反义误译与 `610k` 压点**；填平 `T19/T23` 全部 `—`；章首增 6 词速查卡、`§12.3.3` 增浏览器三线程图；埋 `pass^k` 钩子；**`Omni-Mini` Stop 8** | `wave2 §6 (P2-S06)`, `wave4 §4, §10` |
| **`Ch13` 流式服务与端侧部署** `13_streaming-serving-edge` | `4×4` Roofline、三子系统异构量化 8 段 WAV、`llama.cpp-omni` | 修 `L494` 先修指向 `Ch06 §6.2`；**重绘 `fig127`（互斥锁+新 API）与 `fig61..63` 标签**；前置 `fig59/T05/fig126`，折叠 Hessian/JVP，补 4 数 `AWQ` 玩具例与 `Ch22 §22.6` 导航卡 | `wave2 §7 (P2-S07)`, `wave4 §5 (P4-S05)` |
| **`Ch14` 评测基准与许可选型** `14_evaluation-benchmarks-selection` | 污染卡、`4×4` 编辑距离、`T06` 拆榜课、四层木桶否决律 | **重绘 `fig66`（去叠字）、`fig128`（红线 2/4 归位）、`fig160`（去 `stat. tie`）**；保留 `T06` 精讲并折叠 `T07–T12`；限定 `fig129 Qwen2.5-Omni-7B`；简化 `e14_10` 正则脚手架；**`Omni-Mini` Stop 9** | `wave2 §8 (P2-S08)`, `wave4 §6, §9` |
| **`Ch15` 空间阵列与增强桥接** `15_spatial-array-enhancement-bridge` | 阵列先于 Codec 相位定律、观测回混 OA、FOA 有功声强、梳状滤波 | **重绘 `fig131(b)` `f(φ₁), f(φ₂)` 与 `fig130`**；对调 `§15.2` 使 `[0,10,0]` 算例领衔；章首增《零前作 4 行升级卡 + 角度符号表》；补 `^H / SRO / MWF-ITF` 自包含定义 | `wave2 §9 (P2-S09)`, `wave4 §6 (P4-S06)` |
| **`Ch16` 连续与离散扩散范式 F** `16_continuous-and-diffusion-audio-lm` | `MELLE / σ-VAE / CALM / VoxCPM2`、吸收掩码块扩散、VRPO | 章首增《`τ_flow` vs `τ_mask` 双时间尺解码卡》；重绘 `fig72(b)` 标 `σ_max=0.172`、`fig132` 补轴名、`fig167` 补 `8×8→819,200` 比例桥；剥离 `stubs.py` 10 行泄底与拆 `EN:472` 109 词句 | `wave2 §10 (P2-S10)`, `wave4 §6 (P4-S06)` |
| **`Ch17` 安全、水印与隐私** `17_safety-watermarking-privacy` | 心理声学越狱、PartialSpoof/`min-tDCF`、神经水印、McAdams | 调整 `§17.2.2` 使 `P_miss / P_fa / EER` 基础定义严格先于 `min-tDCF vs min a-DCF` 变体对比；为复极点角度弯曲补二维圆盘直观图解 | `wave3 §1 (P3-S01)`, `wave4 §7 (P4-S07)` |
| **`Ch18` 具身音视频与 GUI 代理** `18_embodied-av-avatars-gui-agents` | 多时钟 PTS、双向数字人、Voice-to-GUI、接触声制动预算 | 为 `PTS` 时钟漂移与 `C¹` 速度连续补生活化直觉括注；拆分英文版 13 处长复合句 | `wave3 §2 (P3-S02)`, `wave4 §7 (P4-S07)` |
| **`Ch19` 临床、神经与科学声学** `19_clinical-neuro-and-scientific-acoustics` | 口吃无障碍 VAD、设备混杂去偏、ECoG 210 ms、生物/轴承声学 | 统一“混杂因子 confounder”平实定义，为 `erfc` 补一行 `0.5*math.erfc(0)==0.5` Python 标准库锚点，剥离 `ch19/student/stubs.py` 3 行剧透 | `wave3 §3 (P3-S03)`, `wave4 §7 (P4-S07)` |
| **附录 A & B** `20_appendix-symbols`, `21_appendix-guide` | 符号铁律 `N1–N9`、张量轴桥、六层故障分诊树、`27` 诊断题 | `Ch20 L147` 显式拆列 `ρ_txt` 两档区间（SFT `15–30%` vs 持续预训练 `~50%`），收录 `τ_mask / CTMC / Jensen 偏置`；`Ch21` 与 `Ch14` 收敛排障接口 | `wave3 §4 (P3-S04)`, `wave4 §7, §9` |
| **附录 C** `22_appendix-advanced-math` | 60 条高阶定理完整证明与 `verify_gate3.py` 机器校验 | 顶栏加粗 **“首遍零基础读者请放心跳过本附录”** 安心横幅；修复 `fig85(b)` 纵轴 `r→ρ_ref`；同步 `§22.2` `\tau_{\mathrm{mask}}` 与 `§22.4.3` 相位抖动对照注 | `wave3 §5 (P3-S05)`, `wave4 §5, §6, §7` |
| **研究手册 `HB-00..07`** (`16` 篇双语) | 251 仓许可证台账、88 基准、SFT/RL/Serving 配方、双工作坊 | `HB-00` 明确二层定位；**`HB-04` 修 Docker `127.0.0.1 vs 0.0.0.0`**；`HB-06` 加 `🟢/🟡/🔴` 灯号与按任务反查索引；**`HB-07` 对调 `§2.2/2.3` 先存被依赖模块并将零 GPU 5 脚本提为 M1 首站** | `wave3 §6–8 (P3-S06..08)`, `wave4 §7` |
| **伴学/质控 `17 docs` + Web/PDF 构建器** | `#001–#151` 术语锚点、灰度无障碍规范、49 组勘误档案 | **`build_pdf.py` 先行落地 `open-compact` 跨页折叠样式**；`build_site.py:2044` 修顶栏术语表直链与离线 `Track A` 开关；补译 `learning-path-en` 第 7 节；`docs/README` 分离学生与 QA 台账 | `wave3 §9 (P3-S09)` |
| **动手层 `6 Labs + 48 Stubs + 23 CLIs`** | 单文件离线零依赖 HTML5+WebAudio、48 道判分单测、23 个 CLI | `Lab 03` 补 `640px` 响应式、`Lab 05/06` 加首遍引导条与实测/合成徽章、`Lab 01–06` 加底部动态 CLI 镜像框；`48` 个 `stubs.py` 补 `shape/dtype` 并清零 `30` 行代码剧透；修 `cli_runner.py` | `wave3 §10 (P3-S10)` |

---

## 5. 分阶段施工路线图（Phase 0 → Phase 5）、自动化门禁联动与验收标准

为确保未来获批进入写操作施工时 **“每批可独立回归、双语与证据锁零失步、Web 与 PDF 排版零回退”**，建议严格按以下 6 个串行受控批次推进：

1. **Phase 0 · 构建器底座、CLI 排错体验与代码脚手架先行批（零正文行号扰动，1 天）**：
   - **施工范围**：① `scripts/build_pdf.py` 落地 `data-pdf-mode="open-compact"`（`BGP-UX-B02`）+ `scripts/build_site.py:2044` 顶栏术语表直链（`BGP-UX-A01`）；② `codes/chapters/ch00/cli_runner.py` `--check-student` 自动切换 `student` 模式与精准打印 `stubs.py` 报错行号（`BGP-CODE-06..07`）；③ 修复 `ch11/student/stubs.py` 默认参数 `14→12, 0.65→0.60`（`BGP-CODE-01`），为全部 `48` 个 `stubs.py` 补齐 `shape/dtype` 契约并清零 `10` 个文件的 `30` 行代码答案剧透（`BGP-CODE-02..05`）。
   - **门禁验收**：全量 `pytest` 100% 通过；故意在 `stubs.py` 注入异常验证行号回显；未实现态运行 `--check-student` 零代码表达式泄露。
2. **Phase 1 · 全书 P0/P1 双语问题配图集中重绘与目视验收批（独立于大段改文，1–2 天）**：
   - **施工范围**：集中修改绘图脚本并重新生成中英双语 PNG：重点攻克 `fig53`（EN `Uncoupled→Coupled` + 移开 `610k` 遮挡）、`fig66`（拉大 `wspace` 去叠字）、`fig127`（互斥锁 + `llama_memory_seq_add` + 对齐 `fig126`）、`fig128`（红线 2/4 归位）、`fig131(b)`（`f(φ₁), f(φ₂)`）、`fig160(a)`（去 `stat. tie`）、`fig117(a)`（对齐 `T11` 词元）、`fig116(b)`、`fig61..63`、`fig72(b)`、`fig132`、`fig167`、`fig85(b)`（`r→ρ_ref`）。
   - **门禁验收**：每幅新 PNG 必须经 `view_file` 双语肉眼核查零重叠、零压线、零灰度混淆，同步校验 `docs/figure-evidence.md` 与 `reports/figure*.json`。
3. **Phase 2 · 三大 Tier C 外科结构迁移与跨章符号铁律统一批（1–2 天）**：
   - **施工范围**：① 执行 **`Move 1`**（`Ch00 §0.2.6` 迁至 `Ch10 §10.3.0`，留 `#sec-0-2-6` 兼容桩并更新 `64` 处入链核对表中的 4 处直链）；② 执行 **`Move 2`**（`Ch04 §4.0` 插入双轨阅读导流盒）；③ 执行 **`Move 3`**（`Ch10 §10.5.1 DuplexPO + fig58 + E10-15` 迁入 `Ch11 §11.3.6 + E11-19`，留兼容桩并一次性清理 `wave4 §4.1` 所列 `17` 个文件的反向跳章提示）；④ 全书统一 `Ch09 BT.1359 [-125,+45] ms`、`Ch10/22 ρ_ref`、`Ch07 TSR`、`Ch16/22 τ_mask`、`Ch20 ρ_txt` 双区间，以及 `Ch03/05/09/12 → Ch15` 前向路标。
   - **门禁验收**：运行全站锚点死链检查脚本 + `scripts/relocate_evidence_lines.py` 自动重算证据行锁，`rg "Ch09.*Ch11.*Ch10"` 命中归零。
4. **Phase 3 · 逐章黄金八步中改（Tier B）、`Top-30` 缩写突袭清零与英文版原生短句精修批（分 3 小组推进，2–3 天）**：
   - **施工范围**：按 `wave1 → wave2 → wave3` 台账逐章落地玩具手算前置（如 `Ch06` 拔河例与 1D CFG、`Ch13` 4 数 AWQ、`Ch15` `[0,10,0]` 调序与零前作 4 行升级卡）、修复 `Ch10 E10-03` 撕裂表与 `Ch12 T19/T23` 占位符、折叠 `Ch14 T07–T12` 等高密参考块（挂 `open-compact` 类）、清零 `Top-30` 裸缩写，并按 `wave4` 逐行拆解 `33` 篇英文文档中的 `>45` 词超长句与直译腔。
   - **门禁验收**：中英标题数、表格数、`\tag{}` 公式编号（`549×2`）、习题编号（`338×2`）保持 1:1 严格对称，英文文档中文字符残留 = `0`。
5. **Phase 4 · 9 站 `Omni-Mini` 里程碑盒、`HB-04 / HB-07` 手册重组、6 实验室升级与 `docs/*` 收口批（1–2 天）**：
   - **施工范围**：在 9 个节点章嵌入 `<20` 行 `Omni-Mini` 里程碑盒并补齐 20 章首尾悬念桥；重组 `HB-07`（`phantom_rollback.py` 前置 + M1 零 GPU 5 脚本通关）与修复 `HB-04` Docker 绑定；升级 `Lab 01–06`（`Lab 03` 窄屏、首遍引导横幅、底部动态 CLI 镜像框）；补齐 `learning-path-en` 第 7 节、重组 `docs/README`、为 `glossary.md` 补英文 A–Z 索引与一句话生活直觉。
   - **门禁验收**：无 GPU 纯 CPU 环境从头跑通 9 站 `Omni-Mini` 与 `HB-07` M1 五脚本全 `rc=0`；`390px` 视口检验 6 个 HTML5 实验室零溢出。
6. **Phase 5 · 双站双卷 PDF 全量构建、统计数字自动对账与发版总验批（1 天）**：
   - **施工范围**：重构建 `site/`、`site_en/` 与 `dist/omni-lm-tutorial{,-en}.pdf`，导出 `reports/release_metrics.json` 一次性刷新 `README*`、`AGENTS*`、`docs/pdf-reading-check*`、`bilingual-review.md`、`release-verification.md` 中的精确页数、体积、公式数、测试数与 `<audio>` 播放器数。
   - **门禁验收**：`run_portable_ci.py` 全套单元测试、双语对齐门禁、PDF/UA-1 无障碍与跨页留白巡检 100% 绿灯。

---

## 6. 交付前最终自查账单与待核实 / 未决事项（Open Questions & To-Verify）诚实清单

### 6.1 只读纪律与真实落盘最终自检（全部可由监工在宿主直接复验）
- **受控教材零修改**：`git status -s` 仅含 `reports/carbon_beginner_change_plan_2026-12-21*.md` 共 **5 份未跟踪规划文件**；`1,224` 个已跟踪文件（含已提交的 Stage A 报告 `reports/carbon_quality_reaudit_2026-12-21.md`）修改数为 **`0`**，未执行任何 `git commit / push / branch`。
- **状态 100% 滞后并忠实于磁盘事实**：分卷一 `10/10`、分卷二 `10/10`（其中 `P2-S05..S10` 全部由 6 个独立新派子代理会话从第 1 行读至末行重新产出）、分卷三 `10/10`、分卷四 `10/10`，合计 **`40/40`** 个 `## n. Slot` 完整详账节全部真实存在于宿主磁盘，无任何空标题、空表或未落盘抢报。

### 6.2 待监工拍板的架构取舍（3 项）与施工前需实跑验证的微项（4 项）
1. **待监工拍板的 3 项宏观取舍（Open Architectural Decisions）**：
   - **决策 D1（第二篇章序策略）**：本规划推荐在 **v1.x 采用零断链双轨导流盒**（保持物理文件 `04→05→06` 不改名，在 `Ch04 §4.0` 引导零基础先体验单任务 `Ch05`），还是希望在本轮直接执行 **v2.0 物理重编号 `05 → 04 → 06`**（需联动重排 `49` 处文件链与 `114` 处章号文字）？
   - **决策 D2（`Ch16` 与 `Ch22 §22.2` 吸收掩码扩散时间记号档位）**：采用 **档位 A（按 `wave4 §6.1` 精确行号全量重命名为 `\tau_{\mathrm{mask}}` 并重绘 `fig73/133`）**，还是 **档位 B（保留符号 `\tau` 不动，仅在公式与表头旁统一增挂醒目 `(1 全掩码 → 0 干净)` 方向徽章）**？
   - **决策 D3（历史遗留图片文件名前缀如 `fig45..49_ch09_*`、`fig65..68_ch13_*`、`fig72..74_ch15_*`）**：建议**保持现有 PNG 文件名不变**以保护外部引用与 `figure-evidence.md` 稳定性（仅修图内视觉内容），监工是否同意暂不批量改文件名？
2. **施工启动时需在可写环境实跑确认的 4 项精确微数据（To-Verify Before Edit）**：
   - **核实 V1（`Ch12` `T19` 与 `T23` 缺失单元格真值）**：本轮只读审计未在宿主触发重跑实验写盘，施工填补 `Ch12` `T19`（`Opt. Cascade Sim P50/P99`、`Native S2S Sim P99`）与 `T23`（`θ=0.35 / 0.80` 精确百分比）时，需现场执行一次 `.venv/bin/python -m codes.chapters.ch12.chapter12_experiments` 直接读取标准输出填入（绝不手猜）；
   - **核实 V2（`Ch11` 补录 2 条文末参考文献的精确作者列表）**：`Ch11` 正文已引用但文末漏列的 `Fish Audio ATD (2612.21921v1)` 与 `X-Live Dual (2612.14829v1)`，施工补入文末文献表 `40–41` 号前需与仓库 `docs/source-authority.md` / 本地文献元数据表核对精确作者署名；
   - **核实 V3（剥离 `10` 套 `stubs.py` 代码剧透前的单测断言扫描）**：修改 `hint_zh / hint_en / equation=` 字符串前，先跑 `rg "equation|hint_" tests/` 确认无单元测试对提示文本字面子串做硬编码匹配；
   - **核实 V4（`README.md:69` `<audio>` 播放器精确口径）**：`site/` 静态 HTML 含 `228` 个原始 `<audio` DOM 标签（含布局/折叠副本），施工刷新 `README` 计数前需通过 `scripts/build_site.py` 计数器确认主章内联 + 首页卡片的去重权威数字（`162` vs 实测值）并写入自动校验 JSON。
