# Phase 2 全书总体架构重评审与无损迁移施工蓝图（Planning ONLY）

- **项目与仓库**：《全模态与语音语言模型教程》（`omni-language-model-tutorial`）
- **宿主路径**：`/Users/francis7999/code/github_repos/omni-language-model-tutorial`
- **基线提交（Phase 1 已封版上线）**：`main = origin/main = HEAD = 462a4d3fbf1a439c8fbf0baa17b0a2b2190c9218`（763 tests PASS，双语 quality PASS，strict audit `169+169 = 0 error / 0 warning`，Pages 与双卷正式 PDF/UA-1 已发布）
- **评审时间与阶段状态**：`2026-12-21` · **Phase 2 Step 1（纯架构设计与迁移规划 / `Planning ONLY`）**
- **治理与替代声明**：本蓝图基于用户 `revision3` 扩权指令（*“重编号 甚至各个章节完全打乱重搞 甚至新增、删除、大改一些章节我也没意见。”*）及 10 路并行专项子代理（`(a)` 初学者认知旅程、`(b)` 先修 DAG 与交叉引用矩阵、`(c)` 数学与信号前端、`(d)` 听说主干与全双工/Agent、`(e)` 训练/RL/评测/前沿与挂账闭合、`(f)` 章节粒度与无损档案、`(g)` 资产编号与耦合清单、`(h)` 构建管线/重定向/证据锁与 CI 分批工程、`(i)` 双语对等与英文读者体验、`(j)` 架构红队反方挑战）的一手代码与文本实测综合而成。**本文件正式替代 `reports/carbon_beginner_change_plan_2026-12-21.md` 中旧的临时保守假设 `D1`（原章号不动 + 导流盒 + Move 1–3），在监工审阅拍板前不修改任何受控文件、不执行任何 git 操作。**
- **配套机器可读映射台账**：`reports/carbon_phase2_chapter_mapping_2026-12-21.json`（已通过程序化守恒断言校验：`549` 公式 tag、`338` 习题锚点、`48` 学生 TODO、`169` 双语配图、`99` 量化 JSON、`112+9` 音频 WAV、`251` 锁仓库、`1,131` 证据锁 **100% 零丢失**）。

---

## 0. 执行摘要与三路线（A / B / C）正面对比论证

### 0.1 零基础读者画像与全书现存五大结构病灶（`HEAD = 462a4d3` 实测）

目标首遍读者仅具备**高中数学（代数、指数对数、基础概率）与入门 Python**，零 DSP、零深度学习、零 Transformer、零强化学习、零 WebRTC 背景。在 `HEAD = 462a4d3` 上，10 路子代理实测定位出五大宏观结构病灶：

1. **冷启动过长且先修超载（`Ch00` 门神效应）**：进入 `Ch02` 听觉前端前需跨过 `3,306` 行（`README` `168 L` + `00_overview` `410 L/19 表` + `00a_quickstart` `368 L` + `00_math` `1,420 L` + `01_problem` `940 L`）。其中 `00_math-foundations.md` 在 `§0.2.6`（`ZH L1029–1140` / `EN L1019–1130`，`112 L`，`式 0-13..0-15`）提前 10 章塞入 `MDP / 重要性采样 / GRPO / GSPO`，全书仅 `Ch07:399` 与 `Ch10:253` 两处引用；同时 `Si(π)`、Bennett 积分、Gibbs 不等式、NOLA/COLA 四段重推导默认平铺，而入门 4 个文件重复叙述 `1,150 ms vs 320 ms` 达 `18` 次（全书 `22` 次）、重复粘贴 `Track A–D` 表 `4` 次。
2. **“多流合脑”早于“单流听/说”（`Ch04` vs `Ch05 / Ch06` 倒置）**：`04_multistream-omni-architectures.md` 在读者尚未见过单流语音识别（`Ch05`）和单流语音合成/流匹配（`Ch06`）之前，直接抛出 8 码本 `Delay Pattern`、`RQ-Transformer`、`Thinker–Talker` 双脑、`3D TMRoPE` 与 `Gated DeltaNet`。实测 `Ch04` 正文引用 ASR 概念 `12` 次（`Whisper`、级联反讽坍塌）、引用 TTS/流匹配概念 `16` 次（`CosyVoice`、`Step-Audio`、`BigVGAN/Code2Wav`、`DiT` 10 步 ODE）；反观 `Ch05` 对 `Ch04/06` 内部机制**零依赖**，`Ch06` 对 `Ch04` 内部机制（`Delay Pattern / RQ-Transformer / TMRoPE / Thinker-Talker`）**零命中**（仅 `L11` 模板导语提过 `Ch04`），却对 `Ch05` 有 **`6` 处实质衔接**（`Post-ITN ↔ Pre-TTS G2P` 互逆边界、`CTC-GOP` 发音评测）。
3. **“训练与 8 变体强化学习”早于“全双工对话与 Voice Agent”（`Ch09–10` vs `Ch11–12` 倒置）**：当前物理顺序逼迫全书在 **`18` 个读者可见文件（共 `52` 行，含 `README.md`、`README_EN.md`、双语 7 章导语与 `docs/learning-path*.md`）** 中贴满“建议按 `09 → 11 → 10 → 12` 逆序跳读”的道歉式补丁横幅。实测 `Ch11`（`L5, 14` 明文声明*“零依赖第 10 章强化学习公式”*）和 `Ch12`（`0` 处 RL/SFT 公式引用）对 `Ch09/Ch10` **零技术先修依赖**；相反，`Ch09` 数据清洗依赖 `Ch11` 的 `VAD/EOT`，`Ch10` 多流掩码与 `§10.5.1 DuplexPO` 强依赖 `Ch11` 的 `Moshi TDM`、五态状态机与 `TOR/BAR/TRP`。
4. **全书最大单章认知过载（`old Ch10` `175.6 KB / 1,751 L`）**：`10_sft-preference-and-audio-rl.md` 横跨多模态 SFT、语音税五大反遗忘防线、序列打包、离线偏好（`DPO` 时长翻号、`SimPO`、`KTO`）、在线 RLVR（`GRPO / Dr.GRPO / GSPO / DAPO / SAPO / CISPO`）、可微 token/连续流匹配 RL（`DiffRO / Flow-GRPO`）、全双工 RL（`DuplexPO`）、声学锚定蒸馏（`MGRD`）、Rubric RLHF 及 `MoE EP / ZeRO` 显存账本共 6 大异构范式；若再吸收 `Ch00 §0.2.6`（`+112 L`），总长将逼近 **`1,863` 行（`~187 KB`）**，远超零基础单章工作记忆极限。
5. **生产门禁与前沿扩展内部次序微倒置（`Ch15..19`）**：`18_embodied-av-avatars-gui-agents.md`（智能眼镜/具身机器人）与 `19_clinical-neuro-and-scientific-acoustics.md` 分别引用 `15_spatial-array-enhancement-bridge.md`（麦克风阵列波束形成）`5` 次与 `2` 次；而 `17_safety-watermarking-privacy.md` 直接承接 `14_evaluation-benchmarks-selection.md`（`3` 次引用）构成生产上线合规闭环，`16_continuous-and-diffusion-audio-lm.md`（范式 F）直接承接主线离散架构与 `13` 少步蒸馏（`4` 次引用）。

### 0.2 三套候选架构路线量化与工程对比矩阵

我们在 `96` 节点 / `101` 条有向因果先修边的全书先修 DAG、`76` 核心概念全书前向提及扫描、`151` 术语词典前向矩阵与仓库全量耦合扫描（`636+` 文本文件、`73` 测试套件）上对三套方案做了同口径量化评测：

| 评估维度 | **方案 A：保守 `v1.x`**（保旧章号 `00..22` + 导流盒 + `Move 1 & 3`） | **方案 B：纯物理重排重编号 `v2.0`**（`25` 章总数不变，不拆章，附录保 `20..22`） | **方案 C（明确推荐）：混合重构 `v2.5`**（物理重排重编号 + 拆解 `Ch10` 巨章为 `Ch12+Ch13` [`26` 章] + `Ch00` 瘦身折页 + 9 站 `Omni-Mini` + 内部资产解耦） |
|---|---|---|---|
| **核心结构动作** | 原物理顺序不动；仅搬移 `Ch00 §0.2.6 → Ch10`、`Ch10 DuplexPO → Ch11`；靠导流盒提示跳读 | 物理调序为 `00→01→02→03→ ASR(04)→TTS(05)→Omni(06)→07→08→ Duplex(09)→Agent(10)→Pretrain(11)→SFT+RL(12)→13→14→Safety(15)→Cont(16)→Spatial(17)→Avatar(18)→Clinical(19)→App(20..22)` | 在方案 B 零违例拓扑上，将 `old Ch10 + §0.2.6`（`1,863 L`）按天然离线/在线边界拆为 **`Ch12 多模态 SFT 与离线偏好`（`~850 L`）+ `Ch13 在线音频 RL 与全双工对齐`（`~1,025 L`）**；附录顺延为 `21..23`（显示名仍为 `附录 A/B/C`）；重推导与榜单墙折入 `open-compact` |
| **因果先修 DAG 违例数（`101` 条有向边）** | **`6 / 101`**（基线 `7/101`；仍残留 `05/06→04` 4 条与 `11→09/10` 2 条硬倒置） | **`0 / 101`（100% 零违例）** | **`0 / 101`（100% 零违例）** |
| **RL 数学预备到 `GRPO` 跨度** | `1` 章内（优于基线的 `12` 单元跨度） | `1` 章内 | **`0` 跨章（`Ch13 §13.1` 紧接 `§13.2 GRPO`）** |
| **76 概念正文前向提及总数** | `590`（基线 `582`） | `558` | **`509`**（`§10.6` 选型矩阵按 SFT/RL 拆开后进一步消除 `49` 次章内前向引用） |
| **逆序跳读道歉横幅文件数** | **`18` 个文件永久保留**（PDF 顺读与网页“下一章”按钮仍撞墙） | **`0` 个**（物理顺序即最佳因果学习顺序） | **`0` 个**（物理顺序即最佳因果学习顺序） |
| **全书最长单章行数 / 体积** | **`~1,784 L / ~180 KB`**（`Ch10` 仍严重过载） | **`~1,863 L / ~187 KB`**（`new Ch12` 吞并 `§0.2.6` 且保留 `DuplexPO` 后更重！） | **`1,502 L / 164.4 KB`**（全书无任何超过 `1,505 L` 的巨章，首遍主干正文每章 `≤ 950 L`） |
| **`DuplexPO` 归属与跨章手术** | 需从 `Ch10` 强行挖出塞进 `Ch11`，若读者先读 `Ch11` 反遭 RL 公式突袭 | 留在 `new Ch12 (SFT+RL)` 原位，因 `Full-Duplex (Ch09)` 已前置，零突袭 | **留在 `new Ch13 (在线音频 RL)` 原位**，既在 `Ch09` 五态机之后，又在 `§13.1–13.2` `GRPO` 之后，**零手术、零重复卡片** |
| **零基础 Track A 首次跑通完整 Voice Agent 时间点** | 第 11–12 天（被 `Ch04` 多流与 `Ch09–10` 预训练/RL 拦在中间） | **第 10 天**（`Ch00..06` → `Ch09 全双工` → `Ch10 Voice Agent + HB-07 Stage A`） | **第 10 天**，且第 12 天只需学完 `Ch12 (SFT/DPO)` + `Ch13 §13.1–13.2.1` 即可毕业，无需硬啃 10 种在线 RL 变体 |
| **内部资产耦合策略（`codes/chXX`、`figNN_*`、`WAV`）** | 零变更 | `book_manifest.json` 映射解耦（内部 `codes/chapters/ch00..19`、`figNN_*`、`chXX_*.wav` 冻结不动） | **完全相同的 `book_manifest.json` 映射解耦**（`ch10` Python 包同时服务 `Ch12` 与 `Ch13`，`CLI` 通过原生 `aliases` 双题号兼容） |
| **额外脚本/测试硬编码改动差额（C 相比 B）** | 最小 | 需更新章节链接、锚点重定向、证据行号迁移 | 仅比方案 B **多改 `8` 处硬编码 `25 / range(23) / 20..22_appendix` 的测试与词典同步常量**（已逐行定位，零弱化断言） |

### 0.3 明确推荐结论、反方挑战回应与翻转触发条件（Reversal Triggers）

#### 明确推荐：**采用方案 C（`v2.5` 混合重构：26 章清洁读者表面 + `book_manifest.json` 内部资产解耦）**

我们不把三个方案平铺推给监工，而是明确推荐 **方案 C**，并对四项核心红队反方挑战给出实证回应：

1. **反方挑战 1：“为什么不把 `Ch01 问题定义` 放到 `Ch00 数学基石` 前面来激发兴趣？”**
   - **实证否决原因**：子代理 `(b)` 与主线程 DAG 脚本实测发现，若把 `01_problem-definition.md` 移到 `00_math-foundations.md` 之前，会立刻制造 **`5` 条全新因果先修违例**（`Nyquist`、`PCM/SQNR`、`Shannon 熵与互信息 I(Y;\hat{W})`、`缩放点积注意力 O(N^2)`、`GQA KV-Cache` 在 `Ch01 式 (1-2)..(1-13)` 中被直接用于定量计算，前向概念提及暴增 **`+63` 次**，`151` 术语词典前向违例增加 **`+22` 次**）。
   - **更优解**：真正的“零公式第一小时动机钩子”应当放在本就位于 `Ch00` 之前的 **`00_overview.md`（精简至 6 张核心导航表）+ `00a_quickstart.md`（15 分钟零 GPU 听觉与延迟体验课）**；紧接着让读者通过**移除了 `§0.2.6` RL 且折叠了 4 段重积分推导的 `Ch00`（提供 45 分钟 Track A 直觉快速通道）**掌握 `PCM / 分贝 / 熵 / STFT / 注意力 KV` 五把尺子，再进入 `Ch01` 亲手算出 `256 kbps vs 60 bps` 速率墙与反讽互信息坍塌——**动机与严谨性双赢，且 `Ch00 → Ch01 → Ch02 → Ch03` 编号完全稳定**。
2. **反方挑战 2：“为什么把 `Full-Duplex (old Ch11) + Voice Agent (old Ch12)` 移到 `Pretraining (old Ch09) + SFT/RL (old Ch10)` 之前？先讲怎么用/怎么交互、后讲怎么训底座，会不会缺先修？”**
   - **实证检验**：逐行扫描 `11_full-duplex-dialogue.md`（`1,448 L`）与 `12_voice-agent-engineering.md`（`1,502 L`）确认，两章对 `Ch09`（MinHash 去重、LUFS 门禁、三阶段 CPT）与 `Ch10`（MoLoRA、varlen 打包、DPO/GRPO）**技术先修依赖严格为 `0`**（`Ch11` 中 `5/8` 处 `ch09` 命中实为历史遗留图片名 `fig45..49_ch09_*.png`，`Ch12` 中 `4/5` 处 `ch10` 命中实为 `fig50..53_ch10_*.png`！）。相反，`old Ch09` 数据切分依赖 `VAD/EOT`，`old Ch10` 多流掩码与 `DuplexPO` 依赖 `Moshi TDM` 与五态全双工状态机。将实时交互与 Agent 系统置于训练与 RL 之前，不仅使先修违例降为 **`0/101`**，还让零基础读者在第 9–10 天就能用开源权重/API 搭出全双工 Voice Agent，带着真实痛点（语音税、打断退让率 `FCDR`、时长偏置）进入第 11–13 天的预训练、SFT 与音频 RL！
3. **反方挑战 3：“既然拆了 `old Ch10`，为什么不顺手也把 `old Ch05 (ASR/S2ST/Speaker, 164 KB)` 和 `old Ch00 (145 KB)` 拆成两章？”**
   - **实证否决原因**：反对“为拆而拆”。`old Ch00` 移走 `§0.2.6`（`-112 L`）并折叠 4 段重证明后，活跃正文仅 `~900 L`，且 `Gate 1A / Gate 1B` 内聚度极高；`old Ch05` 的 `1,498` 行中有 `660` 行是 20 道渐进练习、`14 KB` 是文献列表，纯正文仅 `101.3 KB`（`L39–775`），若强行拆出 `S2ST + Speaker` 会产生一个仅 `~38 KB` 正文的偏瘦章节并撕裂共享编码器主线。对 `old Ch05` 将 `§4.3 同传` 与 `§4.4 说话人` 明确标为 `[★★ 二遍选读]` 即可；唯有 `old Ch10`（合并 `§0.2.6` 后达 `1,863 L / ~187 KB`）在拆分后形成 **`~850 L`（SFT + 离线偏好，`T1/T2` 练习 10 道）** 与 **`~1,025 L`（RL 数学起步 + 在线音频 RL + 全双工 RL，`T3/T4` 练习 8 道）** 两个体量与认知边界都极其均衡的标准章。
4. **反方挑战 4：“既然重编号了，为什么不同步重命名 `codes/chapters/ch00..19` Python 包目录、`fig45_ch09_*.png` 图片文件名和 `ch19_*.wav` 音频文件名？”**
   - **历史教训与爆炸半径实证**：仓库在早期 `b8e6827` 重排时已经证明——**内部资产文件名绝不应追随展示章号改名**。当前仓库已有 **`40 / 169` 张配图**（如 `Ch11` 内的 `fig45_ch09_*`、`Ch03` 内的 `fig80_ch18_*`）、**`38 / 99` 份量化报告 JSON**、**`6 / 112` 个 WAV 音频** 的内部 `_chYY_` 前缀与宿主章号不同，且全部稳定运行。若强行重命名 `codes/chapters/chXX`，将无谓波及 **`399` 个文件、`1,789` 处路径引用、`1,136` 处 Python import** 并击穿 `figure_dependencies.py` 对 `99` 份量化 JSON 的 AST SHA-256 哈希锁，读者在网页/PDF 上却**完全看不见**内部目录名或 PNG 文件名！因此，**读者可见层（章号、节号 `#sec-*`、公式 `(X-Y)`、习题 `EXX-YY`、目录、导航、PDF 书签）100% 严格统一单调重编号；内部代码包 `codes/chapters/ch00..19`、PNG/JSON 文件名与 WAV 文件名通过 `book_manifest.json` 映射保持 100% 稳定冻结**，是收益风险比最高的工程架构。

#### 决策翻转触发条件（Reversal Triggers）
- **何时从方案 C 退回方案 B（25 章不拆 `Ch10`，附录保 `20..22`）**：仅当监工明确倾向保持全书文件总数严格等于 `25` 且不希望附录文件名从 `20..22` 顺延至 `21..23`。此时只需将方案 C 的 `Ch12` 与 `Ch13` 合回单章 `Ch12`（内部用 `Part A / Part B` 分节 + `open-compact` 折叠），其余拓扑与 `0/101` 零先修违例收益完全保留。
- **何时启动 `codes/chapters/` 语义包名重构（如 `codes/chapters/full_duplex/`）**：仅当后续单独设立“纯工程包结构重构 PR”（与教材内容改写完全解耦，并保留 `chXX` `sys.modules` 兼容垫片一个大版本）时才执行，绝不与 Phase 2 教学架构迁移混做。

---

## ① 最终中英文全书目录顺序、职责边界、SSOT 与先修/输出总表（推荐方案 C：`26` 篇主文档 + `8` 本研究手册 + `6` 个交互实验室）

### 1.1 宏观六大部分 + 附录 + 双层伴随体系架构

全书由 **“主教材线性主干（Layer 1，`26` 篇 Markdown/HTML：2 篇零门槛前哨 + `Ch 00..Ch 20` 共 21 章正文 + `附录 A/B/C`）”** 与 **“工程与研究伴随卷（Layer 2，`HB-00..HB-07` 共 8 本研究手册 + `Lab 01..Lab 06` 共 6 个零安装浏览器交互实验室）”** 构成：

| 部分 | 最终编号与文件 (`chapters{,_en}/`) | 中文暂定名 / English Title | 职责边界与核心内容 | 主责 `"Teach Once"` SSOT | 严格先修 | 读者学完可交付输出 |
|---|---|---|---|---|---|---|
| **Part 0 零 GPU 前哨** | `Overview` `00_overview.md` (`index.html`) | **导读与全景导航** / *Overview & Panoramic Navigation* | 全书问题版图、6 大部分鸟瞰、唯一官方 `Track A（14 天零基础） / Track B（全量深入）` 双轨表、双层手册与实验室导航（由 19 表瘦身至 6 表） | 双轨学习路线唯一总表 | 无 | 选定个人学习轨道与环境自检 |
| **Part 0 零 GPU 前哨** | `Quickstart` `00a_quickstart.md` (`00a_quickstart.html`) | **入门前哨 · 15 分钟零 GPU 听觉与延迟体验** / *Quickstart: 15-Minute Zero-GPU Acoustic & Latency Lab* | 零微积分、纯耳朵与直觉的第一小时体验：亲耳听采样率/位深退化、RVQ 洋葱分层、级联反讽丢失与 `1,150 ms vs 320 ms` 对话体感 | 第一小时感性动机钩子（零公式） | 入门 Python 命令行 | `15` 分钟跑通本地音频对比并听懂“为何文本 LLM 接 ASR 不够” |
| **Part I 基石与表征** | **Ch 00** `00_math-foundations.md` | **第 0 章 · 声音信号、信息论与序列注意力按需基石** / *Chapter 0: Just-in-Time Signal, Information & Attention Foundations* | `§0.1` 采样/PCM/SQNR/分贝/Softmax/熵与 KL；`§0.2.1–0.2.5` 4 点 DFT/STFT/NOLA-COLA、Mel 滤波、1D 因果空洞卷积、缩放点积注意力/GQA KV 账本、1D RoPE；`§0.3` 按需索引与 `E00-01..08`（**移出原 `§0.2.6` RL 数学；折叠 4 段重证明为 `open-compact`**） | 采样混叠、PCM/dB、香农熵/KL、因果卷积感受野、SDPA/GQA KV 基础公式 | 高中代数、指数对数 | 手算 PCM 码率、STFT 帧长、因果卷积左填充与 KV 显存（`Omni-Mini 站 1a`） |
| **Part I 基石与表征** | **Ch 01** `01_problem-definition.md` | **第 1 章 · 从波形到全模态智能：速率失配、级联瓶颈与六大范式** / *Chapter 1: Problem Definition, Rate Mismatch & Six Paradigms* | 波形与文本数量级速率墙、级联互信息坍塌（4 行反讽真值表 + `式 1-13`）、模态遗忘“语音税”现象、架构范式 A–F 演进地图、`TTFA/RTF` 与评测许可证初识、`E01-01..12` | 速率失配定量账本、级联 `1,150 ms` 5 阶段基准模型、六大范式 A–F 分类定义、语音税现象定义 | `Ch 00` 核心直觉 | 定量诊断任一语音架构属于范式 A–F 哪一类及瓶颈所在 |
| **Part I 基石与表征** | **Ch 02** `02_acoustic-frontends-ssl.md` | **第 2 章 · 听觉前端、自监督编码器与跨模态投影** / *Chapter 2: Acoustic Front-Ends, SSL Encoders & Projectors* | `Slaney vs HTK` Mel 差异、自监督编码器（`HuBERT / WavLM / Whisper`）、下采样跨模态投影器（堆叠 MLP / `Q-Former`）、流式分块因果注意力与前瞻延迟权衡、`E02-01..16` | `Slaney vs HTK` Mel 滤波器标准、音频 SSL 表征分层、流式编码器 chunk-lookahead 延迟账本 | `Ch 00–01` | 实现无泄漏流式 Mel/编码器特征下采样投影器（`Omni-Mini 站 1b`） |
| **Part I 基石与表征** | **Ch 03** `03_neural-codecs-tokenizers.md` | **第 3 章 · 神经音频编解码器、离散 Tokenizer 与流式声码器** / *Chapter 3: Neural Audio Codecs, Tokenizers & Streaming Vocoders* | VQ/STE/EMA 防坍塌、`RVQ` 码率计算、`FSQ / LFQ / SimVQ`、语义-声学双轨解耦（`Mimi / SpeechTokenizer / X-Codec`）、单码本低帧率（`WavTokenizer / BiCodec`）、流式声码器（`BigVGAN / Vocos`）+ **新增多麦相位破坏前向警示盒（→ `Ch 18`）**、`E03-01..20` | `RVQ / FSQ / SimVQ` 离散化机制、码率与帧率折算、流式 GAN/iSTFT 声码器 | `Ch 00–02` | 实现 2 层教学版 RVQ 编解码与比特率审计（`Lab 01`；`Omni-Mini 站 2`） |
| **Part II 单流听说→多流合脑** | **Ch 04** *(原 Ch05)* `04_asr-translation-speaker.md` | **第 4 章 · 语音识别、后处理文本层、同声传译与说话人智能** / *Chapter 4: ASR, Post-ASR Text, Simultaneous Translation & Speaker Intelligence* | **先学“单流怎么听”**：`§4.1` `CTC → RNN-T → AED → LLM-ASR` 四大识别架构与 `WER/CER` 编辑距离；`§4.2` 流式端点、热词偏置与 `Post-ASR ITN`；`§4.3 [★★]` 同声传译 `wait-k / LAAL`；`§4.4 [★★]` 声纹 `ECAPA-TDNN` 与说话人日志 `DER / EEND`；`E04-01..20` | `CTC / RNN-T / LLM-ASR`、`WER/CER` 动态规划、`Post-ASR ITN`、`wait-k`、`DER` | `Ch 00–02`（`Ch 03` 可选） | 跑通贪心 `CTC` 解码与 `WER/CER` 对齐器（`Omni-Mini 站 3`） |
| **Part II 单流听说→多流合脑** | **Ch 05** *(原 Ch06)* `05_tts-speech-generation.md` | **第 5 章 · 语音合成、零样本克隆、流匹配与对话式发声** / *Chapter 5: Text-to-Speech, Voice Cloning, Flow Matching & Conversational Generation* | **再学“单流怎么说”**：`Pre-TTS G2P`（与 `Ch 04 ITN` 互逆缝合）、离散码本自回归 TTS（`VALL-E / CosyVoice / Step-Audio`）、**1D 条件流匹配 `OT-CFM` 与无分类器引导 `CFG` 首次精讲**（`F5-TTS / MaskGCT / DiT`）、零样本音色克隆与口语韵律控制、`E05-01..18` | **1D `OT-CFM` 常微分方程生成与 `CFG` 引导唯一教学主责**、零样本 TTS 范式、`Pre-TTS G2P` | `Ch 00–04` | 用 10 步欧拉积分实现 1D `OT-CFM` 声学轨迹生成（`Lab 03`；`Omni-Mini 站 4`） |
| **Part II 单流听说→多流合脑** | **Ch 06** *(原 Ch04)* `06_multistream-omni-architectures.md` | **第 6 章 · 多流自回归与统一全模态主干架构** / *Chapter 6: Multi-Stream Autoregressive & Unified Omni Architectures* | **水到渠成“听说合一”**：多码本时空展开（`Delay Pattern` vs `RQ-Transformer` 深度自回归）、文本-语音交错（`GLM-4-Voice / Spirit-LM`）、双脑解耦（`Qwen2.5/3-Omni Thinker–Talker`）、三维时间对齐旋转位置编码 `3D TMRoPE`、线性注意力混合主干 `Gated DeltaNet`、`E06-01..18` | 多流 `Delay Pattern`、`RQ-Transformer`、`Thinker–Talker` 双脑接口、`3D TMRoPE`、`Gated DeltaNet` | `Ch 03`（RVQ）、`Ch 04`（ASR）、`Ch 05`（TTS/OT-CFM） | 实现 `K` 层 RVQ `Delay Pattern` 调度与解交织状态机（`Lab 02`；`Omni-Mini 站 5`） |
| **Part II 单流听说→多流合脑** | **Ch 07** *(原 Ch07)* `07_audio-understanding-reasoning.md` | **第 7 章 · 通用音频理解、情感副语言、声学推理与机理可解释性** / *Chapter 7: General Audio Understanding, SER, Reasoning & Interpretability* | 环境声/副语言情感（`SER`）、**替代文本思维陷阱 `TSR`**、长思维链倒置扩展模型（含零公式 RL 黑盒微桥）、线性探针与注意力头机理可解释性、`E07-01..16` | `TSR` 替代文本陷阱、声学 CoT 倒置扩展动力学、音频线性探针可解释性 | `Ch 02, 04, 06` | 诊断模型是否靠转写文本猜答案并实现防漂移长度预算 |
| **Part II 单流听说→多流合脑** | **Ch 08** *(原 Ch08)* `08_music-sfx-av-generation.md` | **第 8 章 · 音乐、音效、原生音视频生成与指令分离** / *Chapter 8: Music, SFX, Native Audio-Video Generation & Prompted Separation* | 立体声音乐生成、视频配音 Foley（`MMAudio` 双重 CFG）、**`ITU-R BT.1359` 唇音同步窗口唯一基准**、原生联合音视频生成（`LTX-2 / Movie Gen Audio`）、指令音频分离（`SAM-Audio` / `SI-SDR`）、`E08-01..16` | **`ITU-R BT.1359` 同步公差 `Δ_AV = t_vid - t_aud ∈ [-125, +45] ms` 唯一 SSOT**、双重 CFG、指令分离 `SI-SDR` | `Ch 03, 05 (OT-CFM), 06 (TMRoPE)` | 审计音视频同步偏移与 `SI-SDR` 分离增益 |
| **Part III 全双工与 Agent** | **Ch 09** *(原 Ch11)* `09_full-duplex-dialogue.md` | **第 9 章 · 全双工对话、轮次预测与自然打断** / *Chapter 9: Full-Duplex Dialogue, Turn-Taking & Interruption* | 人类 `200 ms TRP` 统计规律、**全双工五态状态机与 `TOR/BAR` 指标**、迟滞 `VAD` 与语义 `EOT`、`Moshi Inner Monologue` 时分复用 `TDM`、`PersonaPlex` 神经自听免疫（`式 9-8`）、`Full-Duplex-Bench`、`E09-01..18` | **全双工五态状态机、迟滞 `VAD` / 语义 `EOT`、`TRP/TOR/BAR`、神经自听免疫唯一 SSOT** | `Ch 01, 04, 06`（**零 RL 公式依赖**） | 编写五态全双工轮次与自然打断控制器（`Lab 04`；`Omni-Mini 站 6`） |
| **Part III 全双工与 Agent** | **Ch 10** *(原 Ch12)* `10_voice-agent-engineering.md` | **第 10 章 · 端到端 Voice Agent 系统工程与成本经济学** / *Chapter 10: End-to-End Voice Agent Engineering & Economics* | Agent 架构选型、`WebRTC / Opus / Jitter Buffer`、**8 跳 V2V 延迟瀑布（`p50/p95`）**、异步工具调用、**`played_ms` 幻影 KV 记忆回滚**、**客户端 `AEC` 回声渗漏治理**、`<100 ms` 记忆检索、4 层发布 QA 与 API vs 自建成本盈亏平衡点、`E10-01..18` | **8 跳 V2V 延迟账本、`played_ms` 幻影 KV 回滚、客户端 WebRTC `AEC`、Agent 成本经济学唯一 SSOT** | `Ch 06, 09`（**零预训练/RL 依赖**） | 组装含打断回滚与异步工具的零 GPU Voice Agent（`Omni-Mini 站 7` → 直通 `HB-07 Stage A`） |
| **Part IV 数据、微调与音频 RL** | **Ch 11** *(原 Ch09)* `11_data-engineering-and-multimodal-pretraining.md` | **第 11 章 · 音频数据工程、数据集治理与多模态预训练** / *Chapter 11: Audio Data Engineering, Dataset Curation & Multimodal Pretraining* | 野生音频 6 级清洗（`Emilia-Pipe`）、`MinHash` 声学去重、`LUFS` 响度门禁、音视频对齐过滤（符号对齐 `Ch 08 BT.1359`）、三阶段持续预训练课程与 **`ρ_txt ≈ 50%` 预训练文本回放**、`E11-01..08` | 大规模音频清洗去重流水线、三阶段 CPT 课程与预训练期 `ρ_txt ≈ 50%` 配比 | `Ch 00–09`（自然使用 `Ch 09 VAD` 与 `Ch 08 BT.1359`） | 设计 TB 级多模态音频清洗漏斗与三阶段预训练配比 |
| **Part IV 数据、微调与音频 RL** | **Ch 12** *(原 Ch10 前半拆章)* `12_multimodal-sft-and-preference.md` | **第 12 章 · 多模态指令微调、反遗忘防线与离线偏好优化** / *Chapter 12: Multimodal SFT, Anti-Forgetting Defenses & Offline Preference Alignment* | `§12.1` 多模态 SFT 指令遵循、语音税五大反遗忘防线（`MoLoRA`、微调期 `ρ_txt = 15–30%`）与回放动力学；`§12.2` SFT 质量门禁、合成口语对话、多流交叉熵掩码（承接 `Ch 09 Moshi`）与 `varlen` 打包；`§12.3` 对齐统一六旋钮图谱、**`DPO` 音频时长偏差翻号陷阱、`SimPO` 长度不变性与 `KTO`**；`§12.4` 离线对齐选型与 `E12-01..10`（全 `T1/T2`） | 多模态 SFT 多流损失掩码、微调期反遗忘防线、离线偏好 `DPO / SimPO / KTO` 时长偏差理论 | `Ch 00, 06, 09, 11` | 手算并实现防语音税文本回放膝点与长度归一化 `DPO/SimPO` 损失（`Omni-Mini 站 8a`） |
| **Part IV 数据、微调与音频 RL** | **Ch 13** *(原 Ch00 §0.2.6 + 原 Ch10 后半拆章)* `13_audio-reinforcement-learning.md` | **第 13 章 · 在线音频强化学习、流匹配策略优化与全双工对齐** / *Chapter 13: Online Audio Reinforcement Learning, Flow-RL & Full-Duplex Alignment* | **`§13.1` 极简强化学习数学起步**（原 `Ch00 §0.2.6`：`MDP`、离策略重要性采样比率、`ddof=0` 组优势与 Schulman `k3` KL）；`§13.2` 在线 RLVR：`GRPO` 零方差坍塌与 WER 投机、`GSPO` 序列级几何均值稳 MoE、`DiffRO` 直通 Gumbel、`DAPO/Dr.GRPO/SAPO/CISPO`（补齐 `β_KL=0`）与 `Flow-GRPO`；`§13.3 [★★]` **`DuplexPO` 与关键窗口 `FCDR`（承接 `Ch 09` 零倒置！）**、`MGRD`（承接 `Ch 07`）、Rubric 音频 RLHF、`MoE EP / ZeRO` 显存总账；`§13.4` 选型矩阵与 `E13-01..08`（全 `T3/T4`） | **在线强化学习数学基础、`GRPO / GSPO / DiffRO / Flow-GRPO`、`DuplexPO`、`MGRD` 唯一 SSOT** | `Ch 05 (OT-CFM), 07 (TSR), 09 (五态机), 12 (DPO/六旋钮)` | 实现 `GRPO` 组相对优势、防零方差保护与 `DuplexPO` 窗口梯度掩码（`Lab 05`；`Omni-Mini 站 8b`） |
| **Part V 部署、评测与合规** | **Ch 14** *(原 Ch13)* `14_streaming-serving-edge.md` | **第 14 章 · 流式推理引擎、少步蒸馏、异构量化与端侧部署** / *Chapter 14: Streaming Serving, Distillation, Quantization & Edge* | `Roofline` 与 KV 显存物理、阶段解耦推理与 SM 分区、异构量化 `W4A8`（**新增 `QuaRot / SpinQuant / KIVI` 旋转消群值与非对称 KV 量化**）、5 族少步流蒸馏、端侧 `llama.cpp-omni` 5-GGUF 部署、`E14-01..18` | 流式阶段解耦推理、音频异构量化悬崖、少步流匹配蒸馏、端侧部署预算 | `Ch 00, 05, 06, 10` | 算出给定显卡/端侧芯片的并发上限、量化方案与 `TTFA`（`Lab 06`；`Omni-Mini 站 9a`） |
| **Part V 部署、评测与合规** | **Ch 15** *(原 Ch14)* `15_evaluation-benchmarks-selection.md` | **第 15 章 · 数据集、定量榜单、评测红线与系统选型验收** / *Chapter 15: Datasets, Benchmarks, Evaluation Red Lines & Selection* | 数据污染取证、4 条评测红线 + 8 要素协议（修复 `fig128` 卡片导读）、客观与主观指标（`SIM-o vs SIM-r`、**新增 `ITU-R BS.1534-3` MUSHRA 锚点筛查与 `B=10,000` Paired Bootstrap**）、7 赛道榜单精析（`T06` 展开示教，`T07–T12` 折入 `open-compact`）、**4 层开源商用许可证一票否决（`L01–L25`）**、帕累托选型树、`Bradley-Terry / FAD_∞ [★★]`、`E15-01..16` | **评测 4 红线 + 8 要素协议、`SIM-o/UTMOS/MUSHRA/FAD_∞`、4 层开源商用许可证一票否决唯一 SSOT** | `Ch 04, 05, 09, 10, 14` | 完成候选模型的防污染复核、统计显著性检验与商用许可证签收（`Omni-Mini 站 9b`） |
| **Part V 部署、评测与合规** | **Ch 16** *(原 Ch17)* `16_safety-watermarking-privacy.md` | **第 16 章 · 音频安全越狱、局部伪造定位、神经水印与合规治理** / *Chapter 16: Audio Safety, Forgery Localization, Watermarking & Privacy* | 声学对抗与原生音频越狱护栏、Deepfake 局部伪造时间定位（`TFL` / `min-tDCF`）、波形与码本潜空间神经水印（`AudioSeal / Redwing`）、声纹匿名化（`McAdams` / 神经重合成）与全球上线合规门禁、`E16-01..14` | 生产上线安全护栏、音频鉴伪 `min-tDCF`、神经水印与声纹隐私合规 | `Ch 03, 10, 15` | 为生产级 Voice Agent 补齐越狱拦截、神经水印与隐私脱敏门禁 |
| **Part VI 前沿与跨学科扩展** | **Ch 17** *(原 Ch16)* `17_continuous-and-diffusion-audio-lm.md` | **第 17 章 · 扩展专题 Ⅰ：无 Tokenizer 连续潜空间与离散扩散音频语言模型** / *Chapter 17: Extension I — Tokenizer-Free Continuous & Discrete Diffusion LMs* | 范式 F 连续自回归（`MELLE / CALM / VibeVoice / VoxCPM2`）、吸收态掩码离散扩散（`DIFFA-2 / LLaDA-TTS / Omni-Diffusion / VRPO`，**全书统一掩码时间 `τ_mask`**）、`ELBO` 与 `σ-VAE` 方差坍塌证明 `[★★]`、`E17-01..14` | 范式 F 无离散 Tokenizer 连续潜空间 LM、吸收态掩码离散扩散 `τ_mask` | `Ch 03, 05, 06, 13, 14` | 辨析何时放弃离散 RVQ 转向连续 `σ-VAE` 或掩码离散扩散 |
| **Part VI 前沿与跨学科扩展** | **Ch 18** *(原 Ch15)* `18_spatial-array-enhancement-bridge.md` | **第 18 章 · 扩展专题 Ⅱ：空间音频、麦克风阵列前端衔接与生成式语音增强** / *Chapter 18: Extension II — Spatial Audio, Mic-Array Bridge & Generative SE* | 多麦波束形成与单声道 Codec 相位坍塌桥接（承接 `Ch 03` 警示盒）、生成式语音增强（判别式 vs 流匹配失真-感知权衡）、`FOA/AmbiX` 空间音频 LM、`SO(3)` 等变与 `<5 ms` 助听器超低延迟链路、`E18-01..14` | 多麦阵列与神经前端相位衔接、`FOA/AmbiX` 空间声场表征、生成式 SE | `Ch 00, 02, 03, 05, 10 (AEC)` | 设计多麦远场硬件进入全模态模型前的保相位前端链路 |
| **Part VI 前沿与跨学科扩展** | **Ch 19** *(原 Ch18)* `19_embodied-av-avatars-gui-agents.md` | **第 19 章 · 扩展专题 Ⅲ：实时音视频交互、驱动数字人、Voice-to-GUI 与具身 Audio-VLA** / *Chapter 19: Extension III — Talking Avatars, Voice-to-GUI & Embodied Audio-VLA* | 多时钟音视频同步、实时音频驱动数字人、主动说话人检测 `ASD / AV-ASR [★★]`、`Voice-to-GUI` 屏幕代理、智能眼镜与具身机器人 `Audio-VLA`（自然承接 `Ch 18` 空间阵列！）、`E19-01..12` | 实时驱动数字人、`Voice-to-GUI` 代理、具身 `Audio-VLA` 多传感器融合 | `Ch 08 (BT.1359), 10 (Agent), 18 (空间阵列)` | 设计智能眼镜或数字人端到端音视频多时钟同步交互系统 |
| **Part VI 前沿与跨学科扩展** | **Ch 20** *(原 Ch19)* `20_clinical-neuro-and-scientific-acoustics.md` | **第 20 章 · 扩展专题 Ⅳ（跨学科选修）：无障碍临床病理、神经脑机语音与生物工业声学** / *Chapter 20: Extension IV (Elective) — Clinical Pathology, Neural Speech & Scientific Acoustics* | 构音障碍与临床声学生物标志物、侵入/非侵入神经脑机语音解码 `BCI [★★]`（补齐 *Nature* Willett/Metzger/Card 8 要素对照）、生物声学与工业异常声学监测 `[★★]`、`E20-01..11` | 临床病理语音、神经脑机接口 `BCI` 语音合成、非人类生物与工业科学声学 | `Ch 02, 04, 15, 18, 19` | 将音频大模型迁移至低资源临床无障碍或工业异常检测场景 |
| **Appendices 按需参考** | **Appendix A** *(原 20)* `21_appendix-symbols-math.md` | **附录 A · 全局符号基准、张量轴序桥接、术语词典与数值陷阱** / *Appendix A: Global Notation, Tensor Axis Bridge, Glossary & Traps* | 全书唯一符号命名表（含 `τ vs τ_mask`、`ρ_ref ≠ ρ_t ≠ r`、`ρ_txt` 阶段区分）、PyTorch/GGUF/WebAudio 张量轴序转换、双语核心术语表、半精度数值陷阱与 `E21-01..15` | 全书数学符号与张量轴序唯一宪法 | 按需随时查阅 | 消除跨论文符号冲突与半精度 `NaN` 隐患 |
| **Appendices 按需参考** | **Appendix B** *(原 21)* `22_appendix-guide.md` | **附录 B · 学习路线、领域地图、六级排障树与综合实战** / *Appendix B: Study Paths, Field Map, Fault Triage & Projects* | 分角色进阶路线、全书双延迟模型对账表（`Ch 01` 静态 `1,150 ms` vs `Ch 10` 8 跳 `802.8/927.6 ms`）、生产故障六级排障树、`E22-01..12`（**新增 `CLI 卡号 01..08` 显式映射列**） | 跨章生产故障六级排障决策树与双延迟模型对账总表 | 按需查阅 / 第 14 天总复盘 | 按故障现象在 5 分钟内定位声学前端、量化、KV 回滚或 AEC 根因 |
| **Appendices 按需参考** | **Appendix C** *(原 22)* `23_appendix-advanced-math.md` | **附录 C · 关卡 3 进阶数学工具箱（按需查阅）** / *Appendix C: Gate 3 Advanced Math Toolbox (On-Demand)* | `60` 条编号公式的严格数学证明金库：Schulman `k1/k3` KL 无偏方差压缩（`62.5×`）与 GSPO 序列比率方差压缩（`249.5×`，**统一符号 `ρ_ref`**）、吸收态离散扩散 ELBO（**统一符号 `τ_mask`**）、连续流匹配微分方程与 Hessian 量化误差界、`E23-01..06` | 关卡 3 严格数学定理证明唯一金库（保护正文不被长证明打断） | Track B 研究者按需查阅 | 独立复现论文级定理推导与蒙特卡洛数值验证（`verify_gate3.py`） |

### 1.2 8 本研究手册（`HB-00..HB-07`）与 6 个浏览器交互实验室（`Lab 01..06`）的编排定位

子代理 `(a)` 与 `(f)` 评估了“把 `HB-00..07` 拆散并入正文章节”与“保持独立 Layer-2 工程伴随卷 + 章末卡片精准挂载”两种方案，结论非常明确：**保持 `HB-00..HB-07` 作为独立 Layer-2 伴随卷（路径 `codes/chapters/ch00/research{,_en}/` 不变），绝不塞入正文打乱初学者阅读节奏，但在对应正文章末植入标准化「Layer-2 实践手册与零安装实验室卡片」（标注 `🟢 Tier-0 零 GPU 先行` 徽章）**：

| 伴随资产 ID | 文件路径（保持稳定） | 体量（ZH） | 挂载至新架构主章 | 首遍（Track A）与进阶（Track B）使用方式 |
|---|---|---:|---|---|
| **`HB-00`** | `research{,_en}/README.md` | `10.8 KB / 87 L` | `Overview` (`00_overview.md`) | Layer-2 伴随卷总索引与 `Tier-0 (0 GPU) → Tier-3 (多卡)` 硬件分级说明 |
| **`HB-01`** | `01_codecs_and_tokenizers.md` | `53.4 KB / 663 L` | **`Ch 02`、`Ch 03`**（配 **`Lab 01`** `lab01_mel_rvq_codec.html`） | `Ch 03` 读完先玩 `Lab 01` 浏览器听码本量化，再按需查 `HB-01` 开源 Codec 权重选型与推理命令 |
| **`HB-02`** | `02_asr_tts_and_omni_models.md` | `48.7 KB / 561 L` | **`Ch 04`、`Ch 05`、`Ch 06`**（配 **`Lab 02`** Delay/TMRoPE、**`Lab 03`** Flow ODE） | 单流听说与多流合脑每章末直达对应开源模型（Whisper / CosyVoice / Qwen2.5-Omni）零 GPU/单卡脚本 |
| **`HB-03`** | `03_training_sft_and_rl_recipes.md` | `58.6 KB / 628 L` | **`Ch 11`、`Ch 12`、`Ch 13`**（配 **`Lab 05`** `lab05_grpo_diffro_alignment.html`） | 先在浏览器玩 `Lab 05` 观察 GRPO 零方差坍塌，Track B 进场训练时查阅 `HB-03` 超参与防炸炉配方 |
| **`HB-04`** | `04_serving_edge_and_voice_agents.md` | `62.2 KB / 780 L` | **`Ch 09`、`Ch 10`、`Ch 14`**（配 **`Lab 04`** 全双工打断、**`Lab 06`** 量化显存/空间声学） | `Ch 09` 必玩 `Lab 04` 调 `VAD/TRP`；`Ch 14` 必玩 `Lab 06` 算 `W4A8` 显存；上线查 `HB-04` 部署清单 |
| **`HB-05`** | `05_exercises_audio_and_labs.md` | `41.7 KB / 301 L` | `Quickstart`、`Appendix B`（全局实验与 `112+9` 音频试听手册） | 零基础跑 `cli_runner.py --student` 填空工作台与自定义音频导出的速查卡 |
| **`HB-06`** | `06_benchmarks_errata_and_licenses.md` | `123.8 KB / 641 L` | **`Ch 15`**（承载 `274` 篇 arXiv 勘误与 `251` 仓库 4 层许可证总账） | 承接 `Ch 15` 折叠后的完整快照档案库，保护 `Ch 15` 正文不变成文献字典墙 |
| **`HB-07`** | `07_capstone_voice_agent_and_omni_sft.md` | `90.5 KB / 1,545 L` | **`Ch 10`（直通 `Stage A` 零 GPU 闭环）** & **`Ch 12–15`（`Stage B–D` 全栈进阶）** | **9 站 `Omni-Mini` 主线的终极汇合点**：第 10 天跑通 `Stage A` 6 个纯 CPU 脚本，Track B 续跑 `Stage B–D`（升级 `pipecat-ai==1.18.0`） |

---

## ② 完整旧 → 新映射矩阵与 100% 无损资产守恒总账

### 2.1 逐章完整旧 → 新映射矩阵（25 篇旧主文档 → 26 篇新主文档）

| 旧文件 (`HEAD = 462a4d3`) | 旧行数 / 体积 (ZH) | 处置类型 | 新文件 (`Option C`) | 新显示章号 | 公式 `\tag` (旧→新) | 习题锚点 (旧→新) | 配图数 / 学生 TODO | 具体拆分 / 移入移出 / 折叠与新增桥接说明 |
|---|---:|---|---|---|---:|---:|---:|---|
| `00_overview.md` | `410 L / 50.7 KB` | 保留原位 + 瘦身去重 | `00_overview.md` | `Overview` | `0 → 0` | `0 → 0` | `2 / 0` | 删减与 `00a/Ch01/App B` 重复的 13 张冗余表（保留 6 张核心导航表），更新全书 6 大部分新章号链接 |
| `00a_quickstart.md` | `368 L / 29.0 KB` | 保留原位 + 强化动机钩子 | `00a_quickstart.md` | `Quickstart` | `0 → 0` | `0 → 0` | `1 / 0` | 增补 1 页零公式视觉卡片（256 kbps vs 60 bps 速率直观对比 + 反讽语调听觉对比），承担第一小时破冰任务 |
| `00_math-foundations.md` | `1,420 L / 145.2 KB` | **保留 `Ch 00` + 移出 `§0.2.6` + 折页瘦身** | `00_math-foundations.md` | **`Ch 00`** | **`15 → 12`** (`0-1..12` 保留；`0-13..15` 迁入 `Ch 13 §13.1`) | `8 → 8` (`E00-01..08`) | `8 / 3` (`todo_e00_01, 04, 08`) | ① **`ZH L1029–1140` / `EN L1019–1130`（`§0.2.6` MDP 与重要性采样，`112 L`，`3` 公式，`0` 图，`0` 习题）整体迁入新 `Ch 13 §13.1`**；② 将 `Si(π)`/FIR、Bennett 积分、Gibbs 不等式、NOLA/COLA 四段重代数推导折入 `open-compact` `<details>`；③ 章首增补 Track A 45 分钟直觉通关指引与 `Omni-Mini 站 1a` |
| `01_problem-definition.md` | `940 L / 97.8 KB` | 保留原位 + SSOT 收敛 | `01_problem-definition.md` | **`Ch 01`** | `14 → 14` (`1-1..14`) | `12 → 12` (`E01-01..12`) | `5 / 2` | 补齐 `L885` `VERA` 文献与 8 要素口径；`式 (1-1)` Kleene 星号加口语旁注；作为 `1,150 ms` 5 阶段静态级联延迟的唯一入门基准 SSOT |
| `02_acoustic-frontends-ssl.md` | `1,287 L / 122.3 KB` | 保留原位 + 微修 | `02_acoustic-frontends-ssl.md` | **`Ch 02`** | `34 → 34` (`2-1..34`) | `16 → 16` (`E02-01..16`) | `8 / 2` | 拆分 `Ch02_en:354` 146 词长句；增补 `fig95` `WavLM` 原始波形输入注记与 `Omni-Mini 站 1b` |
| `03_neural-codecs-tokenizers.md` | `1,421 L / 136.3 KB` | 保留原位 + 增补相位警示桥 | `03_neural-codecs-tokenizers.md` | **`Ch 03`** | `33 → 33` (`3-1..33`) | `20 → 20` (`E03-01..20`) | `11 / 3` | `SimVQ` 与 `DAC` 球面证明折入 `open-compact`；**新增多麦远场相位坍塌警示框（指向新 `Ch 18`）**；植入 `Omni-Mini 站 2` |
| `05_asr-translation-speaker.md` | `1,498 L / 164.4 KB` | **物理前移 `05 → 04` + 分层 `[★★]`** | `04_asr-translation-speaker.md` | **`Ch 04`** | `25 → 25` (`4-1..25`) | `20 → 20` (`E04-01..20`，CLI 兼容 `E05-*`) | `10 / 3` | **前移至多流主干之前，承担“单流怎么听”**；`§4.3 同传` 与 `§4.4 说话人` 标为 `[★★ 二遍选读]`；修复 `Ch04_en:800` `E04-01` UTF-16 十六进制码点 CER 题面；植入 `Omni-Mini 站 3` |
| `06_tts-speech-generation.md` | `1,501 L / 154.2 KB` | **物理前移 `06 → 05`** | `05_tts-speech-generation.md` | **`Ch 05`** | `24 → 24` (`5-1..24`) | `18 → 18` (`E05-01..18`，CLI 兼容 `E06-*`) | `10 / 2` | **前移至多流主干之前，承担“单流怎么说 + 1D OT-CFM/CFG 唯一首次精讲”**；更新原 `L11` 模板导语（删除对旧 `Ch04` 的虚假先修声明，强化与 `Ch 04 Post-ITN` 的互逆衔接）；删除 `Ch05_en:78` `<details>` 重复首句；植入 `Omni-Mini 站 4` |
| `04_multistream-omni-architectures.md` | `1,429 L / 128.4 KB` | **物理后移 `04 → 06`（听说合脑）** | `06_multistream-omni-architectures.md` | **`Ch 06`** | `34 → 34` (`6-1..34`) | `18 → 18` (`E06-01..18`，CLI 兼容 `E04-*`) | `10 / 3` | **置于单流 ASR (`Ch 04`) 与单流 TTS (`Ch 05`) 之后**，消除全部 28 处 `Whisper / CosyVoice / Step-Audio / DiT` 前向突袭；增补承上启下导语（“从单流听与单流说走向双脑全模态主干”）；植入 `Omni-Mini 站 5` |
| `07_audio-understanding-reasoning.md` | `1,459 L / 152.2 KB` | 保留章号 `Ch 07` + 证明折页 | `07_audio-understanding-reasoning.md` | **`Ch 07`** | `19 → 19` (`7-1..19`) | `16 → 16` (`E07-01..16`) | `9 / 2` | 倒置扩展求导与闭式岭回归探针推导折入 `open-compact`；`L399–400` 黑盒 RL 微桥链接更新指向新 `Ch 13 §13.1 / §13.2.1 / §13.3.2`；英文版统一 `TSR` 缩写消歧 |
| `08_music-sfx-av-generation.md` | `1,400 L / 149.0 KB` | 保留章号 `Ch 08` + 错字微修 | `08_music-sfx-av-generation.md` | **`Ch 08`** | `22 → 22` (`8-1..22`) | `16 → 16` (`E08-01..16`) | `8 / 2` | 流匹配基础回指 `Ch 05 §5.3`（不重复讲 1D OT-CFM）；修复 `L597, L617` `扣出 → 抠出`（对齐 Phase 1 `fig115`）；确立 `ITU-R BT.1359` `[-125, +45] ms` 全书唯一 SSOT |
| `11_full-duplex-dialogue.md` | `1,448 L / 154.3 KB` | **物理前移 `11 → 09`（实时交互先行）** | `09_full-duplex-dialogue.md` | **`Ch 09`** | `25 → 25` (`9-1..25`) | `18 → 18` (`E09-01..18`，CLI 兼容 `E11-*`) | `10 / 3` | **前移至大规模训练/RL 之前**；清除全部“请从第 9 章跳来先读本章”的逆序补丁横幅；客户端 WebRTC `AEC` 细节收敛回指 `Ch 10 §10.3.3`；修复 `stubs.py` 默认参数防剧透；植入 `Omni-Mini 站 6` |
| `12_voice-agent-engineering.md` | `1,502 L / 160.7 KB` | **物理前移 `12 → 10`（系统闭环先行）** | `10_voice-agent-engineering.md` | **`Ch 10`** | `21 → 21` (`10-1..21`) | `18 → 18` (`E10-01..18`，CLI 兼容 `E12-*`) | `8 / 3` | **紧接 `Ch 09` 构成实时对话与 Voice Agent 完整闭环**；英文版与 `fig53_en` 统一 `Colocated vs Disaggregated` 术语；修正 `L16` `927.6 → 928 ms` 取整注记；植入 `Omni-Mini 站 7` 并直连 `HB-07 Stage A` |
| `09_data-engineering-and-multimodal-pretraining.md` | `1,084 L / 124.1 KB` | **物理后移 `09 → 11`（进入训练篇首章）** | `11_data-engineering-and-multimodal-pretraining.md` | **`Ch 11`** | `10 → 10` (`11-1..10`) | `8 → 8` (`E11-01..08`，CLI 兼容 `E09-*`) | `6 / 3` | 作为第四部分（训练与对齐）开篇，此时读者已懂全部模型架构与 `VAD/TDM`；**修复 `L470, 474, 476, 720, 918, 929` `BT.1359` 符号方向与 `Ch 08` 对齐** |
| `10_sft-preference-and-audio-rl.md` *(前半：`§10.1–10.3` + `E10-01..10`)* | *(原整章 `1,751 L / 175.6 KB`)* → **拆章 A：`~850 L / ~84 KB`** | **拆章前半 → `Ch 12`（SFT 与离线偏好）** | `12_multimodal-sft-and-preference.md` | **`Ch 12`** | **`12`** (`12-1..12` ← 原 `10-1..12`) | **`10`** (`E12-01..10` ← 原 `E10-01..10`) | **`3 / 2`** (`fig166, 123, 157`; `todo_e10_02, 08`) | 涵盖 `§12.1` 多模态 SFT 与五大反遗忘防线、`§12.2` SFT 门禁/多流掩码/`varlen` 打包、`§12.3` 对齐六旋钮与离线偏好 `DPO / SimPO / KTO`、`§12.4` 离线失效边界/选型表与 10 道 `T1/T2` 练习；修复 `E10-03` 撕裂表格；植入 `Omni-Mini 站 8a` |
| `00_math §0.2.6` + `10_sft-preference-and-audio-rl.md` *(后半：`§10.4–10.5` + `E10-11..18`)* | **拆章 B：`~1,025 L / ~104 KB`** (`112 L` + `~913 L`) | **吸收 `§0.2.6` + 拆章后半 → `Ch 13`（在线音频 RL 与全双工对齐）** | `13_audio-reinforcement-learning.md` | **`Ch 13`** | **`15`** (`13-1..3` ← 原 `0-13..15`; `13-4..15` ← 原 `10-13..24`) | **`8`** (`E13-01..08` ← 原 `E10-11..18`) | **`6 / 1`** (`fig56, 151, 57, 158, 58, 124`; `todo_e10_11`) | **`§13.1` 极简 RL 数学起步**（原 `Ch00 §0.2.6` 无缝落地）；`§13.2` `GRPO / GSPO / DiffRO / DAPO / CISPO / Flow-GRPO`（**同步 `r → ρ_ref` + `fig85` 重绘，补齐 `DAPO/CISPO β_KL=0`**）；`§13.3 [★★]` **`DuplexPO` 原位保留（因 `Ch 09` 已讲五态机，删去原 `L834–840` 冗余自包含卡片改为 1 行回指 `Ch 09`！）**、`MGRD`、Rubric RLHF、`MoE/ZeRO`（证明折页）；`§13.4` 在线 RL 选型表与 8 道 `T3/T4` 练习；删除 `Ch10_en:508` `<details>` 重复首句；植入 `Omni-Mini 站 8b` |
| `13_streaming-serving-edge.md` | `1,412 L / 159.0 KB` | 顺延 `13 → 14` + 补现代量化 | `14_streaming-serving-edge.md` | **`Ch 14`** | `23 → 23` (`14-1..23`) | `18 → 18` (`E14-01..18`，CLI 兼容 `E13-*`) | `9 / 2` | **在 `§14.3` 增补 `QuaRot / SpinQuant` Hadamard 消群值与 `KIVI` 非对称 KV 量化盒**；5 族少步蒸馏长推导折入 `open-compact`；拆分 `Ch13_en:625` 12 括号长句；植入 `Omni-Mini 站 9a` |
| `14_evaluation-benchmarks-selection.md` | `1,347 L / 129.4 KB` | 顺延 `14 → 15` + 榜单折页与统计补强 | `15_evaluation-benchmarks-selection.md` | **`Ch 15`** | `17 → 17` (`15-1..17`) | `16 → 16` (`E15-01..16`，CLI 兼容 `E14-*`) | `7 / 2` | 保留 `T06` 展开精讲，**将 `T07–T12`（`L388–479`）折入 `open-compact`**；修复 `fig128` 导读卡片号与 `L598` `Qwen2.5-Omni-7B` 命名；**新增 `BS.1534-3` MUSHRA 筛查与 `B=10,000` Paired Bootstrap**；拆分 `Ch14_en:548,707` 多括号句；植入 `Omni-Mini 站 9b` |
| `17_safety-watermarking-privacy.md` | `1,344 L / 152.0 KB` | **物理前移 `17 → 16`（生产合规收口）** | `16_safety-watermarking-privacy.md` | **`Ch 16`** | `29 → 29` (`16-1..29`) | `14 → 14` (`E16-01..14`，CLI 兼容 `E17-*`) | `7 / 2` | 紧接 `Ch 14 部署` 与 `Ch 15 评测/许可证`，组成完整的第五部分「部署、评测与安全合规上线门禁」 |
| `16_continuous-and-diffusion-audio-lm.md` | `1,379 L / 149.0 KB` | 调整为前沿首章 `16 → 17` + `D2` 统一 | `17_continuous-and-diffusion-audio-lm.md` | **`Ch 17`** | `27 → 27` (`17-1..27`) | `14 → 14` (`E17-01..14`，CLI 兼容 `E16-*`) | `6 / 2` | 作为第六部分前沿架构首章（范式 F）；**执行 `D2 Option A`：吸收态离散扩散时间统一改为 `τ_mask` 并重绘 `fig73 / fig133`**；拆分 `Ch16_en:472` 长句 |
| `15_spatial-array-enhancement-bridge.md` | `1,361 L / 148.8 KB` | 移至具身前 `15 → 18` | `18_spatial-array-enhancement-bridge.md` | **`Ch 18`** | `29 → 29` (`18-1..29`) | `14 → 14` (`E18-01..14`，CLI 兼容 `E15-*`) | `7 / 2` | 置于 `Ch 19 具身/智能眼镜` 与 `Ch 20 助听/科学声学` 之前，满足下游 `7` 处麦克风阵列空间声学先修引用 |
| `18_embodied-av-avatars-gui-agents.md` | `1,357 L / 136.4 KB` | 顺延 `18 → 19` | `19_embodied-av-avatars-gui-agents.md` | **`Ch 19`** | `22 → 22` (`19-1..22`) | `12 → 12` (`E19-01..12`，CLI 兼容 `E18-*`) | `5 / 2` | 自然承接 `Ch 08 BT.1359`、`Ch 10 Agent` 与 `Ch 18 空间阵列` |
| `19_clinical-neuro-and-scientific-acoustics.md` | `939 L / 103.1 KB` | 顺延 `19 → 20` | `20_clinical-neuro-and-scientific-acoustics.md` | **`Ch 20`** | `15 → 15` (`20-1..15`) | `11 → 11` (`E20-01..11`，CLI 兼容 `E19-*`) | `5 / 2` | 补齐 `§20.2` *Nature* Willett (2023) / Metzger (2023) / Card (2024) 脑机语音 8 要素对照框（词表规模、被试数 `n=1`、校准时长、WER/WPM） |
| `20_appendix-symbols-math.md` | `1,218 L / 118.6 KB` | 顺延 `20 → 21`（仍称 **附录 A**） | `21_appendix-symbols-math.md` | **`Appendix A`** | `19 → 19` (`21-1..18` + `c-k`) | `15 → 15` (`E21-01..15`，CLI 兼容 `E20-*`) | `2 / 0` | 同步全书新章号索引及 `τ_mask`、`ρ_ref`、`ρ_txt` 双阶段符号定界 |
| `21_appendix-guide.md` | `880 L / 90.8 KB` | 顺延 `21 → 22`（仍称 **附录 B**） | `22_appendix-guide.md` | **`Appendix B`** | `8 → 8` (`22-1..8`) | `12 → 12` (`E22-01..12`，CLI 兼容 `E21-*`) | `2 / 0` | 同步新章号路线图；在 `E22-01..12` 汇总表新增 **`CLI 卡号 (01..08)`** 映射列消除 `verify_appendix_b.py` 合并卡困惑 |
| `22_appendix-advanced-math.md` | `1,083 L / 112.2 KB` | 顺延 `22 → 23`（仍称 **附录 C**） | `23_appendix-advanced-math.md` | **`Appendix C`** | `60 → 60` (`23-1..60`) | `6 → 6` (`E23-01..06`，CLI 兼容 `E22-*`) | `4 / 0` | `§23.1.5` 同步 `r → ρ_ref`（锁死 `249.5× / 62.5×` 数值不变）；`§23.2` 同步 `τ → τ_mask` |

### 2.2 新增与重写内容边界清单（精确控制创作增量，零注水）

本次架构重构**不凭空捏造空洞水章**，全部新增文本均为高密度教学桥梁与挂账补强，总计净增正文约 **`~260–320` 行（双语同步）**，同时通过 10 项 `"Teach Once"` 去重与冗余导流盒清理净减约 **`~180` 行**，全书总字数基本持平：

1. **新拆章 `Ch 12` 章尾小结与 `Ch 13` 章首导语桥接**（双语各 `~35` 行）：清晰交代“为何离线 `DPO/SimPO/KTO` 在面对不可微黑盒指标（`WER`、时间戳 `IoU`、全双工打断退让 `FCDR`）时触及天花板，必须迈入 `Ch 13` 在线采样强化学习”，并在 `Ch 13 §13.1` 用 10 行日常直觉引入原 `Ch00 §0.2.6` 的 `MDP / 重要性采样比率 / 组内标准化`。
2. **9 站 `Omni-Mini` 零 GPU 渐进动手微盒**（每站 `<20` 行纯 Python/NumPy 调用或填空指引，共 `~160` 行，嵌入 `Ch 00/02, 03, 04, 05, 06, 09, 10, 12/13, 14/15`）：将原本孤立的各章脚本串成一条“从 `PCM` 帧 → `RVQ` 码本 → `CTC` 听写 → `OT-CFM` 发声 → `Delay Pattern` 多流 → 五态全双工 → 带 `played_ms` 回滚的 Voice Agent → `DPO/GRPO` 对齐 → `W4A8` 选型签收”的连续造物主线，终点直接汇入 `HB-07 Stage A`。
3. **跨章防踩坑微桥与 Stage A 技术补强**（共 `~110` 行）：`00a_quickstart` 1 页视觉速率/反讽钩子、`Ch 03 → Ch 18` 多麦相位坍塌警示框、`Ch 14` `QuaRot / SpinQuant / KIVI` 量化框、`Ch 15` `ITU-R BS.1534-3` MUSHRA 锚点筛查与 `B=10,000` Paired Bootstrap 框、`Ch 20` *Nature* BCI 8 要素对照表、`docs/learning-path-en.md` 缺失的 `## Combining Chapter Code with the Capstone` 章节与 `docs/glossary.md` 英文 A–Z 缩写速查索引。

### 2.3 10 项跨章 `"Teach Once"` 唯一主责（SSOT）去重总表

| # | 跨章高频重复主题 | 现存扩散范围 (`HEAD`) | 新架构唯一主责章（Primary SSOT） | 次要章节回指纪律（严禁重复展开公式/长表） |
|---:|---|---|---|---|
| 1 | `1,150 ms vs 320 ms` 级联与原生延迟对比 | `9` 章 `22` 次 | `Ch 01 §1.4.2`（5 阶段静态入门模型）+ `Ch 10 §10.2.2`（8 跳生产 `p50/p95`） | `Overview/Quickstart` 仅留 1 句体验钩子；`Appendix B` 保留唯一双模型对账表 |
| 2 | `STFT / Mel`（`HTK vs Slaney`） | `18` 章 | `Ch 00 §0.2.1–0.2.2`（数学定义）+ `Ch 02 §2.1`（`Slaney vs HTK` 工程标准） | `Ch 03/05/08/17/18` 统一直引 `Ch 02 §2.1`，不再重复贴梅尔三角权重式 |
| 3 | `RVQ / FSQ` 离散化与码率 | `16` 章 | `Ch 03 §3.1–3.2` | `Quickstart` 用 1 句洋葱比喻；`Ch 05/06/09/16/17` 直接引用 `Ch 03` 码率公式 |
| 4 | `1D OT-CFM` 条件流匹配与 `CFG` | `11` 章 | **`Ch 05 §5.3`**（单流 TTS 流匹配首次精讲） | `Ch 06` Talker、`Ch 08` 音乐/V2A（只讲双重 CFG 增量）、`Ch 14` 少步蒸馏、`Ch 17` 均回指 `Ch 05 §5.3` |
| 5 | `ITU-R BT.1359` 音视频同步公差窗 | `6` 章 | **`Ch 08 §8.3.1`**（`\Delta_{\mathrm{AV}} = t_{\mathrm{vid}} - t_{\mathrm{aud}} \in [-125, +45]\ \mathrm{ms}`） | **修正 `Ch 11`（原 `Ch09`）6 处反号**，全部回指 `Ch 08 §8.3.1` |
| 6 | “语音税（Voice Tax）”与文本回放 `ρ_txt` | `7` 章 | `Ch 01 §1.4`（现象）→ `Ch 11 §11.5`（CPT 期 `~50%`）→ `Ch 12 §12.1.2`（SFT 期 `15–30%`） | 每次提及 `ρ_txt` 必须带阶段限定词（预训练期 vs 微调期），杜绝数值混淆 |
| 7 | 迟滞 `VAD`、语义 `EOT` 与 `200 ms TRP` | `17` 章 | **`Ch 09 §9.1–9.2`** | `Ch 01` 仅留括号释义；`Ch 04/10/11/19` 回指 `Ch 09 §9.2` |
| 8 | 客户端 `WebRTC AEC` 回声消除 | `7` 章 | **`Ch 10 §10.3.3`**（客户端工程与 `ch12_aec_echo_bleed.wav`） | `Ch 09` 聚焦服务端神经自听免疫（`式 9-8`），客户端回声统一回指 `Ch 10 §10.3.3` |
| 9 | 打断后 `played_ms` 幻影 KV 记忆回滚 | `6` 章 | **`Ch 10 §10.3.2`**（`PlaybackSyncTracker` 协议与截断） | `Ch 09/17/19/App B` 保持 1 行锚点链接至 `Ch 10 §10.3.2` |
| 10 | 4 层开源商用许可证一票否决（`L01–L25`） | `15` 章 | **`Ch 15 §15.5`**（否决规则）+ **`HB-06 §3.3`**（251 仓库台账） | `Ch 01 §1.4.5` 保留 4 行概念卡；其余各章一律链接 `Ch 15 §15.5` |

### 2.4 严格无损守恒核验表（对标 `scripts/book_manifest.json` `quality_floors`）

| 质量底线指标 (`quality_floors`) | `book_manifest.json` 门禁下限 | `HEAD = 462a4d3` 实测值 | 推荐方案 C (`v2.5`) 迁移后目标值 | 守恒校验机制 |
|---|---:|---:|---:|---|
| `min_chapters` | `25` | `25` (ZH & EN) | **`26` (ZH & EN)** | `26 ≥ 25` 满足门禁（同步更新 3 处硬编码 `== 25` 单测） |
| `min_research_handbooks` | `8` | `8` (`HB-00..07`) | **`8` (`HB-00..07`)** | 100% 保留 |
| `min_browser_labs` | `6` | `6` (`Lab 01..06`) | **`6` (`Lab 01..06`)** | 100% 保留并同步章号/题号引用 |
| `min_equations` (`\tag{}`) | `520` | **`549`** (`548` 编号 + `1` `c-k`) | **`549`** (`Ch00:12` + `Ch12:12` + `Ch13:15` = `39`，其余不变) | `Batch 0` 公式 LaTeX 规范化多重集哈希比对：`0` 丢失 |
| `min_exercises` (`<a id="eXX-YY">`) | `330` | **`338`** (`48` 个 `stubs.py` TODO) | **`338`** (`Ch12:10` + `Ch13:8` = `18`；`48` 个 TODO 100% 保留) | 习题正文哈希 + `exercise_numeric_checks.py` 全量断言通过 |
| `min_figures` | `168` | **`169` 对** (`338` PNG) | **`169` 对** (`338` PNG) | 全量 strict figure audit `169+169 = 0 error / 0 warning` |
| `min_quant_reports` | `98` | **`99`** (`figure*.json`) | **`99`** | `portable_figure_report_checks.py` 99/99 绿灯 |
| `min_audio_wavs` / `recorded` | `112` | **`112` 合成 + `9` 真人 = `121`** | **`112` 合成 + `9` 真人 = `121`** | `audit_audio_inventory.py` `(18, 112, 9)` 零漂移 |
| `min_lockfile_pinned` | `251` | **`251`** (`SOURCES.lock.json` 40-hex SHA) | **`251`** | 100% 原样保留 |
| 证据锁 (`paper` + `catalog` + `claim`) | `1,131` | **`863 + 176 + 92 = 1,131`** | **`863 + 176 + 92 = 1,131`** | 扩展版 `relocate_evidence_lines.py --rename-map --cross-file` 闭环校验 |

---

## ③ 零基础学习路径设计：14 天快速通关轨（Track A）vs 全量研究轨（Track B）与 9 站 `Omni-Mini` 动手主线

### 3.1 新架构如何重塑零基础初学者的认知曲线

在旧结构下，零基础读者在前 4 章就连续遭遇“微积分重证明 + RL 重要性采样（`Ch00`）”与“8 码本多流 `Delay Pattern` + `3D TMRoPE`（`Ch04`）”，随后又在 `Ch09–10` 被 TB 级预训练和 10 种 RL 算法拦在实时语音对话系统之外。**新架构遵循人类习得语音系统的自然阶梯**：
1. **第 1 小时先用耳朵建立直觉**（`Overview` → `Quickstart`）；
2. **第 1–4 天掌握最小够用的信号/注意力尺子与声音数字化编码**（`Ch 00` 45 分钟直觉通道 → `Ch 01` 问题版图 → `Ch 02` 听觉编码器 → `Ch 03` 离散 Codec + `Lab 01`）；
3. **第 5–7 天先单任务体验“怎么听（`Ch 04 ASR`）”与“怎么说（`Ch 05 TTS + 流匹配` + `Lab 03`）”，再合成“听说一体双脑（`Ch 06 Multi-Stream Omni` + `Lab 02`）”**；
4. **第 8–10 天立刻进入最激动人心的实时全双工打断（`Ch 09` + `Lab 04`）与端到端 Voice Agent 系统搭建（`Ch 10` + `HB-07 Stage A`）**——无需任何一块 GPU，第 10 天即可在本地跑通带打断记忆回滚的完整语音智能体；
5. **第 11–14 天带着“模型为何会变笨（语音税）、为何会抢话、如何压到端侧上线”的真实工程问题，进入数据与微调偏好对齐（`Ch 11–12`）、30 分钟在线 RL 鸟瞰（`Ch 13 §13.1–13.2.1` + `Lab 05`）、流式量化部署（`Ch 14` + `Lab 06`）与评测/许可证/安全签收（`Ch 15–16`）**。

### 3.2 修订版 14 天零基础快速轨（Track A，全程 `0 GPU`）逐日课表

| 天数 | 必读章节与核心节次（折叠跳过项见右列） | 配套零 GPU 动手任务（`Omni-Mini` / `stubs.py` / `Lab`） | 首遍明确折叠跳过的选读内容（留给 Track B 二遍深挖） |
|---|---|---|---|
| **Day 1** | `Overview`、`Quickstart`、**`Ch 00`** 直觉主干（`§0.1.1–0.1.4`、`§0.2.1–0.2.5` 结论框） | 跑通 `00a` 音频体验；完成 **`Omni-Mini 站 1a`** 与 `todo_e00_01`（PCM SQNR/dB）、`todo_e00_08`（因果注意力） | 跳过 `Ch 00` 4 个 `open-compact` 证明抽屉（`Si(π)`、Bennett 积分、Gibbs、COLA 代数） |
| **Day 2** | **`Ch 01`** 全章（速率墙、级联反讽坍塌、六大范式 A–F、语音税） | 完成 `E01-01, E01-04` 与 `Ch 01` `stubs.py`（速率失配与级联延迟计算） | 跳过 `式 (1-1)` 形式语言记号细节抽屉 |
| **Day 3** | **`Ch 02`**（`§2.1–2.4`：Mel 标准、SSL 编码器、投影器、流式 chunk） | 完成 **`Omni-Mini 站 1b`**（流式帧堆叠投影器）与 `Ch 02` `stubs.py` | 跳过扩展编码器文献普查 `<details>` |
| **Day 4** | **`Ch 03`**（`§3.1–3.4`：VQ/RVQ、FSQ、语义-声学双轨、流式声码器） | 玩透 **`Lab 01`**（浏览器 Mel/RVQ 交互实验）；完成 **`Omni-Mini 站 2`** 与 `Ch 03` `stubs.py` | 跳过 `SimVQ` 正交旋转证明与 `DAC` 球面恒等式抽屉 |
| **Day 5** | **`Ch 04`**（`§4.1–4.2`：`CTC / RNN-T / AED / LLM-ASR`、`WER/CER`、`Post-ASR ITN`） | 完成 **`Omni-Mini 站 3`**（贪心 `CTC` 解码与编辑距离）与 `E04-01..05` | **整节跳过 `§4.3 [★★] 同声传译` 与 `§4.4 [★★] 说话人验证/日志`** |
| **Day 6** | **`Ch 05`**（`§5.1–5.4`：`Pre-TTS G2P`、码本 AR TTS、**1D `OT-CFM` 流匹配与 `CFG`**、零样本克隆） | 玩透 **`Lab 03`**（浏览器 Flow Matching ODE 轨迹实验）；完成 **`Omni-Mini 站 4`** | 跳过 `§5.5 [★★]` 进阶韵律解耦推导抽屉 |
| **Day 7** | **`Ch 06`**（`§6.1–6.4`：`Delay Pattern`、`RQ-Transformer`、`Thinker–Talker`、`3D TMRoPE`） | 玩透 **`Lab 02`**（`Delay Pattern` 与 `3D TMRoPE` 实验室）；完成 **`Omni-Mini 站 5`** | 跳过 `§6.5 [★★]` `Gated DeltaNet` 线性注意力矩阵推导细节 |
| **Day 8** | **`Ch 07`**（`§7.1–7.3`：通用音频理解、副语言 `SER`、`TSR` 替代文本陷阱）+ `Ch 08` 鸟瞰（`§8.3.1 BT.1359`） | 运行 `Ch 07` `TSR` 诊断练习（`E07-01, E07-04`） | 跳过 `Ch 07 §7.4–7.5` 长思维链求导/探针及 `Ch 08` 音乐/联合 DiT 详推 |
| **Day 9** | **`Ch 09`**（全章主干：`200 ms TRP`、五态状态机、迟滞 `VAD` + 语义 `EOT`、`Moshi TDM`、自听免疫） | 玩透 **`Lab 04`**（全双工延迟与打断实验室）；完成 **`Omni-Mini 站 6`**（五态轮次控制器） | 跳过神经自听免疫深层损失细节抽屉 |
| **Day 10** | **`Ch 10`**（全章主干：WebRTC、8 跳 V2V 瀑布、异步工具、**`played_ms` 幻影 KV 回滚**、客户端 `AEC`、成本账本） | 完成 **`Omni-Mini 站 7`** 并跑通 **`HB-07 Stage A`（6 个纯 CPU 脚本端到端 Voice Agent 闭环！）** | 跳过大规模集群运维附录细节 |
| **Day 11** | **`Ch 11`**（`§11.1–11.5`：6 级清洗漏斗、`MinHash` 去重、`LUFS`、三阶段 CPT 与 `ρ_txt ≈ 50%`） | 运行 `E11-01, E11-04` 数据清洗漏斗配比模拟 | 跳过分布式存储底层吞吐调优抽屉 |
| **Day 12** | **`Ch 12`**（全章主干：多模态 SFT、五大反遗忘防线、多流掩码、`DPO` 时长翻号与 `SimPO`）+ **`Ch 13` 30 分钟导览（`§13.1 + §13.2.1 GRPO` 直觉）** | 完成 **`Omni-Mini 站 8a`**（`todo_e10_02` 语音税回放膝点 + `todo_e10_08` DPO 梯度）+ 玩 **`Lab 05`** | **首遍跳过 `Ch 13 §13.2.2–13.3`（`GSPO/DiffRO/DAPO/Flow-GRPO/DuplexPO/MGRD/ZeRO` 全留给 Track B）** |
| **Day 13** | **`Ch 14`**（`§14.1–14.3, §14.5`：Roofline、阶段解耦、`W4A8` 异构量化、端侧 `llama.cpp-omni`） | 玩透 **`Lab 06`**（量化显存计算器）；完成 **`Omni-Mini 站 9a`** | 跳过 `§14.4 [★★]` 5 族少步流蒸馏统一证明 |
| **Day 14** | **`Ch 15`**（4 条评测红线、`T06` 榜单拆解、4 层商用许可证否决、选型树）+ **`Ch 16`**（`§16.1, §16.4` 越狱护栏与隐私门禁）+ `Appendix B` 排障树 | 完成 **`Omni-Mini 站 9b`**（模型选型与商用合规签收单）+ `Appendix B` CLI 排障演练 | 跳过 `Ch 15 T07–T12` 折叠榜单、`§15.7 [★★] Bradley-Terry/FAD_∞` 及 `Ch 17–20` 前沿扩展专题 |

- **深入研究轨（Track B，4–6 周全量通关）**：按 `Ch 00 → Ch 20` 物理顺序全量通读，打开全部 `[★★]` 节次（`Ch 04 §4.3–4.4`、`Ch 06 §6.5`、`Ch 07 §7.4–7.5`、`Ch 13 全章在线音频 RL 与 DuplexPO/MGRD`、`Ch 14 §14.4`、`Ch 15 §15.7`、`Ch 17–20` 四大前沿扩展），配合 `Appendix C`（关卡 3 证明金库 + `verify_gate3.py`）与 `HB-01..07`（含 `HB-07 Stage B–D` GPU 微调与 Pipecat 真机部署），完成全部 `338` 道练习与 `48` 个 `stubs.py` 实现。

---

## ④ 先修关系表与量化拓扑验证（101 边因果 DAG + 全书交叉引用矩阵）

### 4.1 关键跨章先修依赖表与旧病消除对照

| 新章号 | 核心新引入概念 | 严格上游先修章节与概念 | 旧结构 (`HEAD`) 下的病灶状态 | 方案 C (`v2.5`) 下的状态 |
|---|---|---|---|---|
| **`Ch 00`** | 奈奎斯特采样、PCM/SQNR/dB、香农熵/KL、STFT/Mel、因果空洞卷积、SDPA/GQA/1D RoPE | 高中数学 + `Quickstart` 听觉直觉 | **病灶 1**：混入 `§0.2.6` RL `MDP/IS/GRPO/GSPO`（提前 `12` 个教学单元），且 4 段积分证明无折页拦路 | **完全消除**：`§0.2.6` 迁至 `Ch 13 §13.1`；4 段重证明折入 `open-compact` |
| **`Ch 01`** | 速率失配墙（`式 1-2..5`）、注意力二次方墙（`式 1-6..8`）、级联互信息坍塌（`式 1-13`）、六大范式 A–F | `Ch 00`（PCM、香农熵/互信息、SDPA/GQA KV） | 若盲目将 `Ch01` 移到 `Ch00` 前会产生 `5` 条因果违例 / `+63` 次前向提及 | **完全消除**：`Quickstart` 给零公式动机，`Ch 00` 给最小工具，`Ch 01` 定量推导零违例 |
| **`Ch 04`** *(原 05)* | 单流 `CTC / RNN-T / AED / LLM-ASR`、`WER/CER` 编辑距离、`Post-ASR ITN` | `Ch 00`（交叉熵、注意力）、`Ch 02`（Mel/Whisper 编码器） | 被迫排在 `Ch04` 多流架构之后 | **完全消除**：单流“怎么听”紧接编码器/Codec 率先登场 |
| **`Ch 05`** *(原 06)* | `Pre-TTS G2P`、码本 AR TTS、**1D `OT-CFM` 流匹配与 `CFG`** | `Ch 03`（RVQ/声码器）、`Ch 04`（`Post-ITN ↔ Pre-G2P`、`CTC-GOP`） | 被迫排在 `Ch04` 之后，导致 `Ch04` 提前透支 `CosyVoice / DiT / Flow Matching` `16` 次 | **完全消除**：单流“怎么说 + 流匹配”在 `Ch 05` 完整建立 |
| **`Ch 06`** *(原 04)* | 8 码本 `Delay Pattern`、`RQ-Transformer`、`Thinker–Talker`、`3D TMRoPE`、`Gated DeltaNet` | `Ch 03`（RVQ）、**`Ch 04`（ASR）**、**`Ch 05`（TTS & OT-CFM）** | **病灶 2**：**`4` 条硬因果违例**（`12` 次 ASR + `16` 次 TTS 前向突袭） | **完全消除（`0` 违例）**：听说双脑合流建立在扎实的单流听说之上 |
| **`Ch 09–10`** *(原 11–12)* | `200 ms TRP`、五态状态机、迟滞 `VAD`/语义 `EOT`、`Moshi TDM`、WebRTC、8 跳 V2V、`played_ms` 回滚、`AEC` | `Ch 01`（TTFA/RTF）、`Ch 04`（流式端点）、`Ch 06`（多流主干） | 被 `Ch09–10` 3,000 行预训练/RL 挡在后面，全书贴满 `18` 份跳读补丁 | **完全消除**：零 RL 依赖直接进入实时交互与 Agent，18 份跳读补丁清零 |
| **`Ch 11–12`** *(原 09 + 10a)* | `MinHash` 去重、`LUFS`、`BT.1359` 过滤、3 阶段 CPT、多模态 SFT 掩码、`MoLoRA`、`DPO/SimPO/KTO` | `Ch 00`（dB/CE/KL）、`Ch 08`（`BT.1359`）、**`Ch 09`（`VAD/EOT`、`Moshi TDM`）** | **病灶 3**：`Ch09` 提前用 `Ch11 VAD`，`Ch10` 多流掩码提前用 `Ch11 Moshi TDM`（`2` 条硬违例） | **完全消除（`0` 违例）**：训练数据切分与多流掩码自然调用 `Ch 09` 已学机制 |
| **`Ch 13`** *(原 0.2.6 + 10b)* | `MDP / IS`、`GRPO / GSPO / DiffRO / DAPO / CISPO / Flow-GRPO`、**`DuplexPO & FCDR`**、`MGRD` | `Ch 05`（OT-CFM）、`Ch 07`（TSR）、**`Ch 09`（五态机/FCDR）**、`Ch 12`（DPO/六旋钮） | **病灶 4**：`DuplexPO` 在 `Ch11` 前（硬违例），且单章 `1,751 L` 严重过载 | **完全消除（`0` 违例）**：`§13.1` 即学即用 RL 数学，`DuplexPO` 原位零倒置，篇幅 `~1,025 L` |
| **`Ch 14–16`** *(原 13, 14, 17)* | 阶段解耦推理、`W4A8/QuaRot/KIVI`、少步蒸馏、评测 4 红线、4 层许可证、越狱护栏、鉴伪与神经水印 | `Ch 03–13` | `Ch17` 安全合规与 `Ch14` 评测上线门禁被 `Ch15/16` 隔开 | **凝聚为生产上线闭环三部曲（部署 → 评测/许可证 → 安全/水印/隐私）** |
| **`Ch 17–20`** *(原 16, 15, 18, 19)* | 连续潜空间/离散扩散 `τ_mask`、麦克风阵列/空间声场、数字人/`Voice-to-GUI`/`Audio-VLA`、临床/脑机 `BCI`/科学声学 | `Ch 03, 05, 08, 10, 13–15`；且 **`Ch 18` 空间阵列先于 `Ch 19/20`** | `Ch15` 排在 `Ch16` 前打断生成主线（若调序不当还会破坏 `18/19 → 15` 依赖） | **完全消除**：`Ch 17` 范式 F 领衔前沿，`Ch 18` 空间阵列先于 `Ch 19/20` 满足全部 `7` 处下游引用 |

### 4.2 多指标同口径量化验证汇总表

| 拓扑指标（均在 `/working_dir/phase2_repo_462a4d3` 实测） | 基线 `M0` (`HEAD = 462a4d3`) | 方案 A (`v1.x` 保守微调) | 备选测试 (`Ch01` 置于 `Ch00` 前) | 方案 B (`v2.0` 25 章重排) | **推荐方案 C (`v2.5` 26 章混合重构)** |
|---|---:|---:|---:|---:|---:|
| **`96` 节点 / `101` 边因果先修违例数** | `7` | `6` | `5`（新增 5 条数学基石违例） | **`0`** | **`0`** |
| **`RL` 数学预备（`§0.2.6`）到 `GRPO` 间隔教学单元数** | `12` | `1` | `1` | `1` | **`0`（同章 `§13.1 → §13.2`）** |
| **`76` 概念全书正文前向提及总次数** | `582` | `590` | `621` | `558` | **`509`（净降 `-73` 次 / `-12.5%`）** |
| **`{Full-Duplex, Agent}` 相对 `{Pretrain, RL}` 词典前向命中对 (`Track b`)** | `95` term×ch (`62` ch-pairs) | `95` (`62`) | `102+` | **`92` (`60`)** | **`90` (`58`)** |
| **Part V–VI 尾部（`13..19`）跨章前向提及数** | `8`（无逆序，但 `17` 远离 `14`） | `8` | `8` | **`8`（`18/19→15` 7 处全顺向）** | **`8`（`18/19→15` 7 处全顺向）** |
| **全书逆序跳读横幅文件数 / 行数** | `18` 文件 / `52` 行 | `18` 文件 / `52` 行 | `0` / `0` | **`0` / `0`** | **`0` / `0`** |
| **最长单章总行数 / 超过 `1,550 L` 的巨章数** | `1,751 L` / `1` 章 | `~1,784 L` / `1` 章 | `1,502 L` / `0` 章 | `~1,863 L` / `1` 章 | **`1,502 L` / `0` 章** |

---

## ⑤ 全书编号体系、内部资产解耦与跨发布永久兼容设计

### 5.1 核心设计原则：“读者可见层 100% 统一单调，内部代码/媒体层 Manifest 映射零抖动”

子代理 `(g)`、`(h)`、`(j)` 的全仓扫描证明：将标识符严格划分为 **“读者可见层（必须与新章号 100% 一致）”** 与 **“内部实现层（通过 `book_manifest.json` 映射保持稳定）”**，既能给读者呈现一本没有任何历史补丁痕迹的全新教科书，又能避免无谓触碰 `399` 个代码文件与 `99` 条图形哈希锁：

| 资产 / 标识符类别 | 全仓规模实测 | 是否读者可见 | 方案 C (`v2.5`) 编号与迁移规则 | 兼容性与防回归保障 |
|---|---:|:---:|---|---|
| **章节文件名与网页 URL** (`chapters{,_en}/XX_slug.md`, `site{,_en}/XX_slug.html`) | `25 → 26` 对文件（全仓 `7,389` 处引用） | **是** | 采用新物理序号前缀 `00_overview`, `00a_quickstart`, `00_math..20_clinical`, `21_appendix-symbols-math..23_appendix-advanced-math` | `scripts/legacy_redirects.json` 自动生成扁平 1 跳 HTML 重定向桩（详见 §5.2） |
| **章内标题与节锚点** (`## X.Y`, `### X.Y.Z`, `<a name="sec-X-Y-Z">`) | `549 × 2` 节锚点，`308 × 2` `#sec-` 链接 | **是** | 100% 按新章号重编为 `X.Y / X.Y.Z` 并由 `scripts/chapter_anchors.py --write` 自动同步 `<a name="sec-...">` | 重定向桩内置 `fragments` 哈希路由表，将旧 `file.html#sec-old` 精确跳转至 `new_file.html#sec-new`（含跨文件拆章跳转！） |
| **编号公式与正文引用** (`\tag{X-Y}`, `式 (X-Y)` / `Eq. (X-Y)`) | `548 + 1` 个 `\tag` × 2；正文引用 ZH `605` / EN `495`（其中跨章仅 ZH `8` / EN `6`！） | **是** | 每章统一使用新章号前缀 `\tag{X-1}..\tag{X-K}`（附录 A/B/C 沿用文件数字前缀 `21-* / 22-* / 23-*` + 1 个元示例 `\tag{c-k}`），通过 `validate_monotonic_equation_tags` 强校验 | 跨章公式引用仅 `8`（ZH）/`6`（EN）处，可逐处精确核验；全量 LaTeX AST 多重集比对确保 549 条公式零篡改 |
| **习题显示编号、HTML 锚点与 CLI 参数** (`EXX-YY`, `<a id="eXX-YY">`, `--exercise`) | `338 × 2` 锚点；全仓 `6,492` 处引用（跨章 `#eXX-YY` 链接仅 `6 × 2` 处！） | **是** | 正文与锚点按新章号单调重编（如原 `Ch05` `E05-01..20` → 新 `Ch04` `E04-01..20`；原 `Ch10` `E10-01..10` → `E12-01..10`，`E10-11..18` → `E13-01..08`），同步 `exercise_numeric_checks.py`、`exercise_transfer_checks.py` 与 `Lab 05/06` | **零破坏双题号兼容**：利用 `codes/chapters/ch00/cli_runner.py:1113,1315` **现成已实现的 `ExerciseSpec.aliases` 机制**，将新 ID 设为主 `id`，旧 v4 ID 写入 `aliases=("E05-01",)`，使 `--exercise E04-01` 与旧外部命令 `--exercise E05-01` 同时工作！ |
| **表格与全局图号** (`表 X-Y` / `图 0..167`) | 表引用 ZH `171` / EN `92`；图 `169 × 2` | **是** | 含章号前缀的 `表 X-Y`（ZH 仅 `13` 处 / EN `11` 处）同步为新章号；**正文中 `图 0` ～ `图 167` 本就是全局独立编号（与章号解耦），保持 `100%` 原号不变！** | 图号不变使全部外部图号引用、勘误记录与 `figure-evidence.md` 图号索引零冲击 |
| **Python 代码包目录、实验入口与学生存根函数名** (`codes/chapters/ch00..19, appendix_{a,b,c}/`, `todo_eXX_YY_*`) | `216` 个 `.py`，`399` 文件 / `2,925` 处路径与 import | **内部包路径（通过 README/卡片暴露命令）** | **物理目录 `codes/chapters/ch00..ch19, appendix_{a,b,c}` 保持 100% 冻结不重命名！** 在 `book_manifest.json` 每章条目新增 `"code_pkg"` 字段（如新 `Ch 04` 绑定 `"code_pkg": "ch05"`，新 `Ch 12` 与 `Ch 13` 共享 `"code_pkg": "ch10"`），并在正文章末命令卡与 `cli_runner.py` 顶层提供 `python -m codes.chapters --chapter 4` 便捷入口 | 保护 `58` 个测试套件、`216` 个 Python 模块与 `figure_dependencies.py` 对 `99` 份量化 JSON 的 AST 依赖哈希零无谓抖动；`stubs.py` 函数名保留兼容别名 |
| **配图 PNG 与量化报告 JSON 文件名** (`figures{,_en}/fig*.png`, `reports/figure*.json` —— **`D3` 重新评估结论**) | `169 × 2` PNG，`99` JSON（全仓 `982` 处引用） | **否（纯内部静态资源路径）** | **`D3` 最终确认：冻结现有全部 `169` 个 PNG 与 `99` 个 JSON 文件名不重命名！** 仓库已有 `40/169` 张图（`b8e6827` 遗留）文件名 `_chYY_` 与宿主章不同，证明文件名是稳定资产键而非章号 | 彻底避免 `99` 份 JSON 哈希重算、外部图片直链 404 与 Git 二进制体积膨胀；仅重绘有实质内容修复的图（`fig85, 73, 133` 及 Stage A 版面图） |
| **音频 WAV 文件名** (`chXX_*.wav`) | `112` 合成 + `9` 真人 | **否** | **冻结全部现有 WAV 文件名不重命名**（已有 `6` 个跨章 WAV 先例，如 `Ch03` 播放 `ch19_mandarin_4tones_*.wav`） | `audit_audio_inventory.py` `(18, 112, 9)` 与 `36` 增益组零改动绿灯 |
| **证据行号锁台账** (`paper_readings.tsv` `863`、`catalog_readings.tsv` `176`、`claim_readings.json` `92`) | 共 **`1,131`** 条 SHA-256 证据锁 | **否（CI 硬门禁）** | 升级 `scripts/relocate_evidence_lines.py` 支持 `--rename-map` 与 `--cross-file` 段落哈希追踪，在每次章节搬移/拆分后自动重定位文件列、`document` ID 与行号并校验原文 SHA-256 | 保持 `0` 匹配或 `≥2` 歧义匹配时 **fail-closed** 严格报错，绝不弱化任何一条证据锁 |
| **双语结构对等台账与外围文档** (`bilingual_readings.json`, `README{,_EN}.md`, `docs/*`, `HB-00..07`, `Lab 01..06`, PDF 书签) | `33` 对双语文档 + `18` `docs/` + `6` `Labs` | **是** | 每批次原子同步 `chapters/`、`chapters_en/`、`book_manifest.json`、`bilingual_readings.json`、语言切换栏（`language_bars.py --write`）、`docs/glossary.md`（`sync_glossary.py`）、`README{,_EN}.md`、`HB-00..07` 与 `Lab 01..06`；`bilingual_conditions.tsv` 作为 Phase 1 历史审计快照归档保留（不参与 CI 门禁） | `quality_check.py`、`quality_check_en.py`、`bilingual_triage.py` 与 PDF 书签树 1:1 严格对齐 |

### 5.2 永久跨版本 URL 与跨文件 `#anchor` 重定向机制（含三大反踩坑设计）

子代理 `(h)` 对 `scripts/build_site.py:2216-2265` 的源码审计发现了现存 `LEGACY_HTML_REDIRECTS` 的**三处关键局限与一个致命覆盖陷阱**，新设计将其一次性根治：

1. **致命陷阱规避（规范页复活冲突）**：在早期 `b8e6827` 留下的 14 个重定向键中，`09_full-duplex-dialogue.html`、`10_voice-agent-engineering.html` 与 `16_safety-watermarking-privacy.html` 这 **3 个文件名在方案 C 下重新变回真实正式章节 HTML**！生成重定向桩时必须**将这 3 个键从 `legacy_redirects` 字典中移除**（同时新增 `11_full-duplex-dialogue.html → 09_...`、`12_voice-agent-engineering.html → 10_...`、`17_safety-watermarking-privacy.html → 16_...`），否则重定向桩会覆盖真实章节页并触发 `tests/test_revision_publication.py:205`（`assertNotIn(new, LEGACY_HTML_REDIRECTS)`）失败。
2. **自动传递扁平化（`A → B → C` 折叠为 `A → C`）**：所有 `pre-b8e6827` 旧 URL（如 `10a_data-engineering-and-multimodal-pretraining.html`、`18_multilingual-clinical-bioacoustics.html`、`19..21_appendix-*.html`）与本次 `v4 (462a4d3)` 旧 URL（如 `04_multistream-...html`、`10_sft-preference-...html`、`20..22_appendix-*.html`）统一收敛至 `scripts/legacy_redirects.json`，构建器自动做闭包扁平化，确保任意历史版本外链均 **1 跳直达最新规范页**（共 **`28` 个扁平重定向桩**，完全覆盖 `pre-b8e6827` 与 `v4` 两代全部旧 URL）。
3. **支持跨文件拆章的细粒度 `#sec-*` 与 `#eXX-YY` 锚点路由**：将单目标 `_LEGACY_SECTIONS` 升级为完整片段映射表 `{old_html: {"default": target_html, "fragments": {"sec-0-2-6": "13_audio-reinforcement-learning.html#sec-13-1", "sec-10-4-1": "13_audio-reinforcement-learning.html#sec-13-2-1", "e10-15": "13_audio-reinforcement-learning.html#e13-05", ...}}}`。前端跳转脚本优先匹配 `fragments[hash]`（可直接跨文件跳到拆章后的 `Ch 13` 对应小节或习题！），未命中时回退至 `default`；同时扩展 `quality_check.py:check_legacy_redirects` 与 `stage_pages.py:check_bundle` 对每一条映射目标 `target_html#new_anchor` 做真实 DOM 存在性校验。

### 5.3 必须改为 Manifest 驱动的 `8` 处硬编码脚本/测试点（绝不弱化断言）

子代理 `(h)` 与 `(j)` 已穷尽扫描全部 `56` 个脚本与 `73` 个单测文件，定位出仅有的 **`8` 处硬编码了 `25` 章总数、`range(23)` 或 `20..22_appendix` 文件名**的检查点，在 `Batch 1` 统一重构为读取 `book_manifest.json` 动态精确断言（断言强度不变甚至更严）：

1. `scripts/sync_glossary.py:8-9, 396-397, 464-517`：将硬编码 `"chapters/20_appendix-symbols-math.md"` 改为通过 `manifest_by_id["appendix_a"]["file"]` 解析；
2. `scripts/relocate_evidence_lines.py:881-882`：将 `appendix_b` 正文上下文识别中的硬编码标题前缀 `"### 21.2.5 "` 改为正则匹配 `r"^### \d+\.2\.5 "`；
3. `scripts/style_lint.py:139`：`N5_META_EXEMPT_RE` 中豁免附录 A 习题号 `` `E20-07` `` 扩展兼容重编号后的附录 A 对应题号；
4. `tests/test_toolchain_and_manifest.py:54` & `tests/test_phase2_regressions.py:548-549`：将 `assertEqual(len(chapters), 25)` 更新为精确断言当前 manifest 声明章数（方案 C 为 `26`，且校验 `ZH == EN == len(manifest["chapters"])`）；
5. `tests/test_revision_handbooks.py:466`：将 `list(range(23))` 更新为从 `manifest["chapters"]` 提取所有含习题章节的预期前缀集合（方案 C 为 `list(range(24))`）；
6. `tests/test_revision_publication.py:58`：将 `len(LEGACY_HTML_REDIRECTS) == 14` 更新为校验所有历史归档 URL 集合 100% 受覆盖且目标无环无二级跳（方案 C 精确为 `28`）；
7. `tests/test_phase1a_regressions.py:168-265`、`tests/test_phase3_regressions.py:56, 183-184`、`tests/test_build_site_and_pdf.py:929`、`tests/test_skills_and_layout_guards.py:305,309`：将硬编码的章节文件名（如 `20_appendix-symbols-math.md`、`10_sft-...md`）改为通过稳定 `doc_id`（`"appendix_a"`, `"ch04"`, ...）向 `book_manifest.json` 查询路径与节号前缀；
8. `tests/test_student_stubs.py:40-44`：因 `codes/chapters/ch00..ch19` 保持 20 个代码包冻结不动，该测试套件原本的 `range(20)` **天然 100% 绿灯，无需弱化或跳过任何一行代码测试**！

---

## ⑥ 分批迁移施工计划（每批独立绿树 / CI 可发布边界 / 对账与回滚机制）

施工严格采用 **“先搭基础设施与重定向/对账护栏（Alias & Tooling First），再分批原子搬移双语章节，最后集中清偿内容/配图挂账并出正式双卷 PDF”** 的 7 批次（`Batch 0` – `Batch 6`）流水线。**每一批次结束时，工作树必须满足 `run_portable_ci.py` 全绿、`quality_check{,_en}.py` 全绿、`763+` 单测全绿**，并在每批前后打本地轻量校验快照以便秒级回滚。

| 批次 | 施工范围与先后动作 | 预计波及文件规模 | 独立绿树 / CI 验收门禁 | 对账手段与回滚边界 |
|---|---|---|---|---|
| **Batch 0：基线指纹冻结与 PDF `open-compact` 版面修复** | ① 生成 `HEAD (462a4d3)` 黄金守恒指纹 JSON（549 公式 AST、338 习题哈希、251 锁仓库、1,131 证据锁、169 图、121 WAV）与一键无损对账脚本 `scripts/verify_phase2_conservation.py`；② 先修 `scripts/build_pdf.py` `open-compact` `<details>` 分页留白缺陷（消除 Stage A 指出的长折叠块跨页空白页风险，为后续折页铺路），零正文改动 | `~3` 个脚本 + `1` 个单测 | `763+` tests PASS；`verify_phase2_conservation.py` 100% 基线自检通过 | 纯工具与样式增量；异常直接 `git checkout -- scripts/ tests/` |
| **Batch 1：重定向路由表、跨文件证据迁移器与 8 处硬编码解耦** | ① 落地 `scripts/legacy_redirects.json` 与支持跨文件 `#sec-* / #eXX-YY` 片段跳转 + 自动闭包扁平化的 `render_legacy_redirect_html()`；② 扩展 `scripts/relocate_evidence_lines.py` 支持 `--rename-map` 与 `--cross-file`（保持 0 或 ≥2 命中 fail-closed）；③ 在 `book_manifest.json` 增补 `"code_pkg"` 字段并将 §5.3 的 `8` 处脚本/测试文件名耦合重构为按 `doc_id` 查 manifest（不改任何章节编号） | `~6` 个脚本、`book_manifest.json`、`~8` 个测试文件 | `763+` tests PASS（新增跨文件证据迁移与片段重定向单测）；`site / site_en` 构建 digest 与锚点检查全绿 | 零章节移动；任何测试回归可单文件级精确定位修复 |
| **Batch 2：Part 0–II 重排重编号（入门瘦身 + `Ch00` 折页 + `04/05/06` 听说先于多流）** | ① `00_overview` 19→6 表瘦身、`00a_quickstart` 增补速率/反讽视觉钩子、`Ch00` 折叠 4 段重证明并加 Track A 45 分钟指引（`§0.2.6` 暂留至 Batch 3 原子迁入 `Ch13`）；② 原子执行双语 `old Ch05 → new Ch04 (ASR)`、`old Ch06 → new Ch05 (TTS/OT-CFM)`、`old Ch04 → new Ch06 (Multi-Stream Omni)` 重命名、节号/公式/习题重编号、`cli_runner.py` `aliases=("E05-*", ...)` 注册、`bilingual_readings.json`、`legacy_redirects.json` 与全仓链接/证据行号自动迁移 | 双语 `10` 篇章节、`book_manifest.json`、`bilingual_readings.json`、`paper_readings.tsv`、`claim_readings.json`、`ch04..06` 实验 `aliases`、`Lab 02/03` | `verify_phase2_conservation.py` 断言 `549` 公式 / `338` 习题 / `1,131` 证据锁 **0 丢失**；`quality_check{,_en}` + `run_portable_ci.py` 全绿 | 独立可发布里程碑 M1（Part I–II 先修违例清零）；回滚点 `batch-1` |
| **Batch 3：Part III–IV 重排与 `old Ch10` 拆章（全双工/Agent 前置 + `Ch12 SFT` / `Ch13 Audio RL` 拆分）** | ① 原子执行双语 `old Ch11 → new Ch09 (Full-Duplex)`、`old Ch12 → new Ch10 (Voice Agent)`、`old Ch09 → new Ch11 (Data & Pretrain)`；② 将 `Ch00 §0.2.6`（`式 0-13..15`）与 `old Ch10` 按 `L449/450` 及 `E10-10/11` 精确拆分为 **`new Ch12 (SFT & Offline Pref)`** 与 **`new Ch13 (Online Audio RL & DuplexPO)`**；③ 彻底清除全书 `18` 份逆序跳读道歉横幅；④ 注意从 `legacy_redirects.json` 移除复活的 `09_full-duplex` 与 `10_voice-agent` 键并写入 `11_full-duplex → 09`、`12_voice-agent → 10` 及 `10_sft → 12/13` 跨文件锚点映射；⑤ 运行 `--rename-map --cross-file` 迁移证据锁与 `aliases` | 双语 `12` 篇章节、`ch09..12` 实验 `aliases`、`Lab 04/05`、`README{,_EN}.md`、`docs/learning-path*.md`、证据台账 | `verify_phase2_conservation.py` 断言 `Ch00(12)+Ch12(12)+Ch13(15)=39` 公式与 `8+10+8=26` 习题 100% 守恒；`0/101` 先修违例达成；全量 CI 绿 | 独立可发布里程碑 M2（核心主干重构完成）；回滚点 `batch-2` |
| **Batch 4：Part V–VI 与附录顺延重编号（`Ch 14..20` + `Appendix A..C [21..23]`）及外围导航全同步** | ① 原子执行双语 `old Ch13 → Ch14`、`old Ch14 → Ch15`、`old Ch17 → Ch16 (Safety)`、`old Ch16 → Ch17 (Continuous/Diff)`、`old Ch15 → Ch18 (Spatial)`、`old Ch18 → Ch19 (Embodied)`、`old Ch19 → Ch20 (Clinical)` 及 `old 20..22 → 21..23 (Appendix A..C)`（注意移除复活的 `16_safety` 重定向键）；② 同步 `sync_glossary.py`、`HB-00..07`、`Lab 01..06`、`docs/*`、`README{,_EN}.md`、`AGENTS{,_EN}.md` | 双语 `20` 篇章节、`16` 篇手册、`6` 个 Lab、`18` 篇 `docs/`、`README*`、重定向与证据台账 | 全书 `26` 篇双语文档章号/节号/公式/习题 100% 单调一致；`28` 个历史重定向桩全部 DOM 锚点校验绿灯；`763+` 单测全绿 | 独立可发布里程碑 M3（全书宏观物理结构 100% 到位）；回滚点 `batch-3` |
| **Batch 5：全量挂账清偿、配图重绘、双语精修与 9 站 `Omni-Mini` 植入** | ① 闭环 Phase 1 延后图与符号：`fig85` + `Ch13/App C` `r → ρ_ref`；`D2` `fig73/133` + `Ch17/App C` `τ → τ_mask`；3 处红队正文微同步（`fig128`、`抠出`、`Qwen2.5-Omni-7B`）；② 闭环 Stage A 全部技术/双语/代码挂账（`Ch11 BT.1359`、`Ch13 β_KL=0`、`Ch14 QuaRot/SpinQuant/KIVI`、`Ch15 BS.1534-3 & Paired Bootstrap & T07-T12 折页`、`Ch20 Nature BCI`、`HB-07 pipecat==1.18.0`、`App B CLI 卡号列`、`Ch04_en:800` CER、`Ch09 stubs.py`、`fig53/66/127/131/160` 版面精修、`learning-path-en` & `glossary` 英文索引、`real_voice` 淡出）；③ 植入 9 站 `Omni-Mini` 微盒与 10 项 SSOT 去重 | 相关双语章节、绘图脚本 + 重绘 PNG、`HB-07`、`docs/`、`site_search.py` | `strict figure audit 169+169 = 0 error / 0 warning`；`portable_figure_report_checks` 99/99 绿；`relocate_evidence_lines.py` 对未改引文重定位绿灯 | 内容精修与结构搬移完全隔离，互不干扰；回滚点 `batch-4` |
| **Batch 6：双语全站 + 云端正式双卷 PDF/UA-1 构建与总验收** | ① 正规重建 `site/` 与 `site_en/`（含新全文搜索索引与 28 个重定向桩）；② 按 Phase 1 已验证官方云端路线（无 `--fast`、同源无康熙部首字体）生成中英双卷正式 PDF/UA-1 并原子回传宿主 `dist/`；③ 检验体积 `< 50 MiB`、`/SourceDigest`、书签树、留白不恶化，跑完 `quality_check{,_en}`、`stage_pages.py --check`、`verify_phase2_conservation.py` 与全量 `unittest` | `site/`、`site_en/`、`dist/omni-lm-tutorial{,-en}.pdf`、Phase 2 验收报告 | 双卷 PDF/UA-1 独立校验 PASS、全量测试 OK、`git diff` 干净可审计，交付监工验收提交 | 正式发布门禁闭环 |

---

## ⑦ 待清偿挂账全量吸收台账（Phase 1 延后项 + 红队微同步 + Stage A 52 项 + 新架构过渡桥）

本轮虽不施工，但已将全部历史挂账精确锚定至新架构目标章号与施工批次，确保 Phase 2 执行时**零遗漏、零二次返工**：

| 挂账编号与类别 | 当前精确位置 (`HEAD = 462a4d3`) | 新架构落点 (`Option C`) | 精确修复规格与耦合约束 | 归属批次 |
|---|---|---|---|---|
| **P1-H01：`fig85` 与 `ρ_ref` 符号冲突** | `Ch10:490,494,498,1473`；`Ch22:146-200`；`scripts/make_quant_part2.py:4991-5078`；`codes/chapters/appendix_c/verify_gate3.py:134-140` | **`Ch 13 §13.2.1` & `E13-01`** + **`Appendix C §23.1.5`** + **`fig85` (ZH/EN)** | 将 KL 似然比 `r = π_ref / π_θ` 在 `Ch 13`、`Appendix C` 与 `fig85(b)` 坐标轴同步重命名为 **`\rho_{\mathrm{ref}}`**，消除与 8 行后奖励 `r_j` 的撞车（对齐 `fig142` `\rho_{\mathrm{ref}} \neq \rho_t \neq r`）；**严禁改动 `verify_gate3.py` 数值逻辑，保持 `249.5×` 与 `62.5×` 蒙特卡洛比值一字不差** | Batch 5 |
| **P1-H02：`D2` 掩码时间符号重确认与 `fig73 / fig133`** | `Ch16:75,280,300,316,412-429`；`Ch10:765-785`；`Ch20:39,56,122,493-495`；`Ch22:285-370`；`make_quant_part2.py:3467-3496` (`fig73`)；`concept_part4.py:673-699` (`fig133`) | **`Ch 17 §17.3`** + **`Appendix A`** + **`Appendix C §23.2`** + **`fig73 / fig133`** | **新架构下重确认 `D2 Option A (\tau_{\mathrm{mask}})` 为唯一最优解**：裸 `\tau` 严格专用于前向 `OT-CFM / LSD`（`0` 噪声 → `1` 数据，`Ch 05/08/14`）；吸收态离散扩散掩码时间（`0` 干净 → `1` 全 `[M]`）在 `Ch 17`、`Appendix C §23.2`、`fig73` 与 `fig133` 同步改为 **`\tau_{\mathrm{mask}}`**（与 `Appendix A:493` 现行宪法完全闭合）；`Ch 13` `Flow-GRPO` 显式标注反向积分记号 `\tau = 1 - \tau_{\mathrm{OT}}` | Batch 5 |
| **P1-H03：红队微同步 #1 `fig128` 卡片导读错位** | `Ch14:108-109` (ZH) & `Ch14_en:112-113` (EN) vs `concept_part3.py:1475-1533` | **`Ch 15 §15.2.2`** (ZH & EN) | 正文导读误将 `SIM-o / SIM-r` 写成右下第 4 卡；按真实图面修正为**右上第 2 卡（Redline 2：代理天花板反转 & `SIM-o` 原始口径）**，右下第 4 卡为**上线前声学伪影三探针（Redline 4）** | Batch 5 |
| **P1-H04：红队微同步 #2 `Ch08` 错别字** | `Ch08:597` **及 `L617`**（`"扣出敲键盘声"`） | **`Ch 08 §8.4`** (ZH) | 两处 `"扣出"` 全部改为 `"抠出"`，与 Phase 1 已修好的 `fig115` 完全一致 | Batch 5 |
| **P1-H05：红队微同步 #3 `Ch14` 模型名简写** | `Ch14:598` (`Qwen2.5/3-Omni`) vs `concept_part3.py:1628` (`fig129`) | **`Ch 15 §15.6`** (ZH & EN) | 展开为 `Qwen2.5-Omni-7B / 3-Omni`，与 `fig129` 面板标签精确一致 | Batch 5 |
| **SA-01：`ITU-R BT.1359` 跨章反号（P0）** | `Ch09:470,474,476,720,918,929` (`[-45, +125] ms`) vs `Ch04/08/18/20` (`[-125, +45] ms`) | **`Ch 11`（原 `Ch09`）** + `codes/chapters/ch09` 校验 | 显式统一为 `\Delta_{\mathrm{AV}} = t_{\mathrm{vid}} - t_{\mathrm{aud}} \in [-125, +45]\ \mathrm{ms}`（或标注 `\Delta t_{\mathrm{lag}} = -\Delta_{\mathrm{AV}}` 互逆提示并同步测试），消除读者翻章正负号颠倒 | Batch 5 |
| **SA-02：`DAPO / CISPO` 省略 KL 惩罚未声明** | `Ch10:748-751` 对照表 | **`Ch 13 §13.2.4`** (ZH & EN) | 在 `DAPO`（`2503.14476`）与 `CISPO`（`2506.13585`）行显式补齐 **`\beta_{\mathrm{KL}} = 0`** 机制说明 | Batch 5 |
| **SA-03：现代旋转量化与非对称 KV 量化缺口** | `Ch13`（当前 `QuaRot / SpinQuant / KIVI` 命中为 `0`） | **`Ch 14 §14.3`** (ZH & EN) | 增补 `2×2` Hadamard 旋转消群值直觉框（`QuaRot / SpinQuant`）与 `KIVI` 按通道 Key / 按 token Value 非对称量化 3 行对照表 | Batch 5 |
| **SA-04：评测统计显著性与 MUSHRA `BS.1534-3` 细则** | `Ch14:116,656,700`（缺句级 Paired Bootstrap 与 MUSHRA 锚点剔除线） | **`Ch 15 §15.2–15.3`** (ZH & EN) | 补齐 `ITU-R BS.1534-3 (2015)` `3.5/7 kHz` 低通锚点与隐藏参考 `<90` 分被试后筛规则，以及 ASR 句级 `B=10,000` Paired Bootstrap / `MAPSSWE` 检验框 | Batch 5 |
| **SA-05：`Ch19` *Nature* 脑机语音 8 要素补齐** | `Ch19:193-194`（已有 `62/78 WPM` 与 DOI，缺词表/`n=1`/WER 完整 8 要素表） | **`Ch 20 §20.2`** (ZH & EN) | 为 Willett et al. (2023)、Metzger et al. (2023)、Card et al. (2024) 补齐词表大小、`n=1` 个体校准边界、WER/WPM 与硬件延迟 8 要素迷你表 | Batch 5 |
| **SA-06：`HB-07` Pipecat 版本升级核验** | `research{,_en}/07_capstone_voice_agent_and_omni_sft.md:92,137-156`（现锁 `0.0.68`） | **`HB-07`** (ZH & EN) | 实测核对 `pipecat-ai==1.18.0` 下 `LocalSmartTurnAnalyzerV3` / `TurnAnalyzerUserTurnStopStrategy` 导入路径与构造签名后原子升级版本锁与示例代码 | Batch 5 |
| **SA-07：英文版 P0/P1 阅读障碍与双语术语消歧** | `Ch05_en:800` 十六进制码点 CER；`Ch01:885` VERA；`Ch02_en:354`、`13_en:625`、`14_en:548,707`、`16_en:472` 超长多括号句；`06_en:78` & `10_en:508` 重复首句；`fig53_en` `Coupled` vs `Colocated`；`Ch07_en` `STT/TSR`；`learning-path-en.md` 缺节；`glossary.md` 缺英文 A–Z 索引 | **`Ch 01, 02, 04, 05, 07, 10, 13, 14, 15, 17` EN** + **`docs/`** + **`fig53_en`** | ① `Ch04_en` `E04-01` 换为英文/拼音可读的字符级 CER 算例（零 CJK 违规）；② 拆分 >100 词及 ≥11 括号长句并删去 `<details>` 重复导语；③ `fig53_en` 与 `Ch10_en` 统一为 `Colocated vs Disaggregated`；④ 补齐 `learning-path-en.md` 实战节与 `glossary.md` 英文 A–Z 索引 | Batch 5 |
| **SA-08：Stage A 其余版面图、音频淡出、学生存根与搜索索引** | `fig53, 66, 127, 131, 160` 局部标签拥挤；`Ch00 fig89` 窗参数注记；`Ch10 E10-03` 撕裂表；`Ch11 stubs.py` 默认参数防剧透；`Ch21` CLI 卡号列；`real_voice` 末尾淡出；`site_search.js` 索引 | 对应新章、绘图脚本、`stubs.py`、`Appendix B`、`site_search.py` | 在 Batch 5 一并完成重绘与双语校验，Batch 6 重建全站搜索索引与双卷正式 PDF（PDF `open-compact` 留白已在 Batch 0 前置根治） | Batch 0 / 5 / 6 |

---

## ⑧ 呈交监工拍板的 4 项关键架构决策点（Sign-Off Checklist）

在启动任何 Phase 2 实际施工前，请监工确认以下 4 项核心架构拍板（默认建议全部按 **推荐值** 执行）：

1. **总体方案选择（方案 C `v2.5` 26 章 vs 方案 B `v2.0` 25 章）**：
   - **推荐**：批准 **方案 C（`26` 篇主文档：`Overview + Quickstart + Ch 00..20 + Appendix A/B/C [21..23]`）**——物理调正“单流听说 (`Ch04–05`) → 多流合脑 (`Ch06`)”与“全双工/Agent (`Ch09–10`) → 数据/SFT (`Ch11–12`) → 在线音频 RL (`Ch13`)”，并将吸收 `§0.2.6` 后达 `1,863` 行的 `old Ch10` 拆为 `Ch 12`（SFT 与离线偏好，`~850 L`）与 `Ch 13`（在线音频 RL 与全双工对齐，`~1,025 L`），达成 **`0 / 101` 因果先修违例** 与 **`0` 巨章过载**。*(若倾向严守 25 篇总数与 `20..22` 附录文件名，则一键退回方案 B。)*
2. **入门次序（`Quickstart` 零公式破冰 → `Ch 00` 瘦身数学基石 → `Ch 01` 定量问题定义）**：
   - **推荐**：保持 `Ch 00` 在 `Ch 01` 之前（避免 `Ch 01` 提前调用香农互信息、PCM 与注意力 KV 制造 `+5` 条先修违例 / `+63` 次前向引用），把第一小时感性动机钩子强化在 `00a_quickstart.md`，同时移走 `Ch 00 §0.2.6` RL 数学并折叠 4 段重证明。
3. **编号与内部资产解耦策略（读者表面重编号 + 内部 `codes/chapters/ch00..19` / `figNN_*` / `WAV` 冻结）**：
   - **推荐**：所有读者可见章号、节锚点 `#sec-*`、公式 `(X-Y)`、习题 `EXX-YY` 100% 按新顺序单调重编（CLI 通过现成 `ExerciseSpec.aliases` 双题号兼容，网页通过 `legacy_redirects.json` 扁平 1 跳 + 跨文件 `#anchor` 路由永久兼容）；内部 `codes/chapters/ch00..19`、`169` 对 PNG 文件名（`D3`）与 `121` 个 WAV 文件名通过 `book_manifest.json` `"code_pkg"` 映射冻结不动。
4. **分批施工节奏（`Batch 0` → `Batch 6` 七批绿树推进）**：
   - **推荐**：批准按 §⑥ 的 `Batch 0–6` 顺序分批施工，每批保持 `763+` 单测、`quality_check{,_en}` 与 `verify_phase2_conservation.py` 无损守恒门禁全绿，直至 `Batch 6` 交付双语新站点与云端正式双卷 PDF/UA-1。
