# 附录 B · 学习路线、领域地图、六级排障树与综合实战

🌐 **简体中文** ｜ [English](../chapters_en/22_appendix-guide.md)

不管你是零基础跨行入门、做应用与系统的软件开发、从纯文本 NLP 转向语音，还是出身硬件与声学信号处理，面对千页教材从第一页逐页硬啃都很容易中途掉队。本指南帮你做两件事：开工前用 1 分钟挑出最短学习路径，系统上线后用 1 分钟定位到底是采集回声、编解码、模型主干还是推理服务出了问题。

本附录面向学习者、算法研究员与线上值班工程师，提供**按背景选路、领域速查、六级排障与毕业实战操作手册**：§22.1 给出四类背景精准选路矩阵、紧凑资产入口、`omni_lab.py` 统一命令与关卡口头自测；§22.2 绘制顶会期刊、评测生态、七年演进、五级许可与 37 篇必读论文地图；§22.3 构建**第一分钟本机快查卡与六级全链路排障归因表**，统一三档 V2V 时延与 ITU-R BT.1359 / EBU R37 音画口径；§22.4 给出 12 道跨章综合诊断题（`E22-01`～`E22-12`）与直连 `HB-07` 的 Layer-1 实战规格书及四红线验收量表。

> **零 GPU 排障引擎与解耦 CLI 入口**：本附录六级归因规则与 12 道跨章诊断题由纯 NumPy 核 [`cascade_triage.py`](../codes/chapters/appendix_b/core/cascade_triage.py) 实现，已通过 [`verify_appendix_b.py`](../codes/chapters/appendix_b/verify_appendix_b.py) 完全解耦为 **12 道正文诊断练习（`--exercise E22-01..E22-12`）** 与 **8 张值班排障卡（`--triage-card C01..C08`）**，并全部接入全书统一语义入口 [`scripts/omni_lab.py`](../scripts/omni_lab.py)（支持 `list / run / audio` 三个子命令，屏蔽底层包名差异）。

### 本章要点快速索引（要点 → 公式 / 配图 / 实验）

| 本章要点 | 对应公式 | 对应配图 / 实验室 | 对应实验 / 练习 |
|---|---|---|---|
| 四类背景选路矩阵、资产速览、`omni_lab.py` 及自测（[§22.1](#sec-22-1)） | — | — | `omni_lab.py list` |
| 2020–2026 顶会期刊、评测生态、五级许可与必读论文（[§22.2](#sec-22-2)） | — | [全景生态看板](../site/ecosystem.html) | [HB-06](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md) |
| 第一分钟快查卡与六级排障树（症状→根因→探针→修复，[§22.3](#sec-22-3)） | 式 (22-1) ～ 式 (22-8) | 图 141、图 84、Lab 4、Lab 5 | [`E22-01`](#e22-01) ～ [`E22-04`](#e22-04)、`--triage-card C01..C08` |
| 12 道跨章诊断题与毕业实战架构蓝图（[§22.4](#sec-22-4)） | 式 (22-1) ～ 式 (22-8) | 图 84、Lab 6 | `--exercise E22-01..12` |

---

<a name="sec-22-1"></a>

## 22.1 四类背景精准选路、紧凑资产索引、`omni_lab.py` 与关卡自测

全书 26 篇主文档的唯一权威分周路线维护于**[全书导读与导航地图](00_overview.md)**第 3 节（含 Track A–D 逐周表与 `关卡 1A → 1B → 2a → 2b → 关卡 3` 拓扑）。下表按读者真实背景给出 **1 分钟精准决策矩阵**，帮不同起点的读者直接锁定必读章节与可跳过模块：

| 读者背景画像 | 起手直通路径与核心必读 | 首遍可跳过 / 精准取舍 | 预计周期与目标产出 |
|---|---|---|---|
| **① 纯小白 / 零基础跨行** | 直连 14 天 [`Omni-Mini` 9 站最小主线](00_overview.md#omni-mini-14d) + 首页 [4 组精选 A/B 失效对照](../site/index.html#course-cases) + 概念体检（[入门前哨](00a_quickstart.md)与 `learning_path.py --quiz`） | 首遍跳过全部 `[★★]` 进阶节、折叠推导、第 17～20 章与附录 C（学深转 Track B） | `14 天` 贯通主干（Track B 完整约 `6 周`） |
| **② 软件 / 后端 / 全栈工程师** | **应用与系统直通轨**：`00a` → [第 1 章](01_problem-definition.md) → [第 9～10 章](09_full-duplex-dialogue.md) → [§14.2](14_streaming-serving-edge.md#sec-14-2) / [§14.5](14_streaming-serving-edge.md#sec-14-5) → [§15.5](15_evaluation-benchmarks-selection.md#sec-15-5) → 本附录 [§22.3](#sec-22-3) 排障树 → [HB-07 WS1](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md) | 跳过复杂编解码与 RL 证明细节；周末架构速览可走 Track A（`6～8 小时`） | `1～2 周` 上线亚 400 ms WebRTC Voice Agent 与线上值班排障 |
| **③ 纯文本 NLP / LLM 转语音** | **第 0 章必补**：`§0.1.1` 采样混叠、`§0.1.2` 分贝信噪比、`§0.2.1–0.2.2` 复相量与 STFT/梅尔谱；随后沿 Track C 主攻第 1～3、5～6、9～14 章与 `HB-07` | **第 0 章可跳**：`§0.1.3–0.1.4` 概率熵、`§0.2.4` 标准注意力；第 4 章按需选读 | `2～4 周` 补齐声学表征、音频对齐与推理部署盲区 |
| **④ 硬件 / 嵌入式 / 声学 DSP** | 扫读第 0 章 `§0.1.1–0.1.2`、`§0.2.1–0.2.2`，精补 `§0.2.3–0.2.5`（感受野/注意力/RoPE）；主攻 [第 3 章](03_neural-codecs-tokenizers.md)（声码器/OLA）、[§10.3](10_voice-agent-engineering.md#sec-10-3)（AEC/蓝牙）、[§14.3–14.5](14_streaming-serving-edge.md#sec-14-3)（异构量化/NPU）、[第 18 章](18_spatial-array-enhancement-bridge.md)（5 ms 助听器/阵列）与 [第 19 章](19_embodied-av-avatars-gui-agents.md)（眼镜功耗与 50 ms 急停） | 首遍跳过大规模语料抓取与纯文本偏好对齐细枝；深度科研可按需延伸 Track D（`10～14 周`） | `2～4 周` 打通端侧声学链路、NPU 异构量化与超低延迟硬件预算 |

> **NLP / LLM 转语音必防的四条跨界思维陷阱**（对照第 1、11～15 章与本附录 §22.3）：
>
> | 纯文本 NLP 习惯假设 | 语音与全模态真实物理陷阱 | 对应纠偏入口 |
> |---|---|---|
> | 以为 `WER` 像文本 BLEU/EM 一样可直接跨论文拼表比高低 | 文本归一化脚本差异可制造高达 `100 pp` 幽灵波动，且干净 WER 会彻底遮蔽情感与声调崩塌 | `E21-15`、第 15 章四红线 |
> | 把流式速度算成整段耗时或除以分析窗长 $D_{\mathrm{win}}$ | 真实实时率必须按**新增帧移时长** $D_{\mathrm{hop}}$ 归一化；除窗长会虚报 `3×` 以上实时率并触发队列积压 | `E21-08`、第 14 章 §14.1 |
> | 按文字每秒 4 token 估算上下文显存与 KV 压力 | 音频存在速率鸿沟（`12.5～50 Hz`），15 分钟 `50 Hz` 对话单路 KV 即达 `5.49 GiB` | `E22-06`、第 1 章 §1.2 |
> | 像纯文本 SFT 一样直接全量微调音频数据 | 不混入 `15%～50%` 纯文本回放或解耦主干，会诱发灾难性遗忘与严重“语音税”掉分 | 第 11 章 §11.5、第 12 章 §12.1 |

<a name="sec-22-1-1"></a>

### 22.1.1 全书资产紧凑速览、8 篇源码手册与统一入口 `scripts/omni_lab.py`

> **全仓核心基线（2026-12-25 定版；完整分章配图、音频套数与交付细账见 [导读 §2](00_overview.md#sec-2) 与 [`docs/pdf-reading-check.md`](../docs/pdf-reading-check.md)）**：全书覆盖 **26** 篇主文档、**8** 篇 Layer-2 源码手册（`HB-00`～`HB-07`）、**268** 个锁定上游开源仓、**485** 组标准编号公式（共 **488** 处真实 `\tag`）、**169** 张双语插图与 **39** 对教学 SVG、**139** 段随仓 WAV（含 **112** 段确定性对照音频）、**36** 套纯 NumPy 内核、**338** 道练习与 **14** 枚离线交互工具，并同步交付中英千页级标签化合订本 PDF。

**统一语义命令行入口（`scripts/omni_lab.py`）**：因历史演进部分章节与底层代码包号不同（如第 6 章对应 `ch04`、第 14 章对应 `ch13`），日常学习与排查推荐直接使用现行章号、题号或排障卡号调用 `omni_lab.py`：

```bash
.venv/bin/python scripts/omni_lab.py list                 # 列出 26 篇章节 ↔ 代码包 ↔ 练习前缀 ↔ 音频套数
.venv/bin/python scripts/omni_lab.py run ch14 --list      # 按现行章号列出第 14 章全部可运行练习
.venv/bin/python scripts/omni_lab.py run E22-09 --trace   # 按现行题号直跑附录 B 第 9 题（含步进追踪）
.venv/bin/python scripts/omni_lab.py run C01 --trace      # 直跑值班排障卡 C01（L1 回声与 3.4 kHz 擦音墙）
.venv/bin/python scripts/omni_lab.py audio all            # 列出全书 18 套 112 段 WAV；传 ch14 查看单章盲听导读
```

下表将 26 篇主文档按六大板块压缩为案头速览，并直接绑定 **8 篇 Layer-2 源码手册（`HB-00`～`HB-07`）** 与 **14 枚交互工具**（逐章详情直达 [导读 §2](00_overview.md#sec-2) 与 [交互工具总索引](../assets/readme/lab/README.md)）：

| 教学板块与章节范围 | 前置关卡与练习前缀 | 配套离线交互工具 | 联动源码手册（`HB-00`～`HB-07`） |
|---|---|---|---|
| **入门与数学基石**：[导读](00_overview.md)、[前哨](00a_quickstart.md)、[Ch 0–1](00_math-foundations.md) | 零门槛 → 关卡 1A–1B；`E00`–`E01` | [Sim-01](../assets/readme/lab/sim01_math_sampling_stft_rope.html) | **[HB-00](../codes/chapters/ch00/research/README.md)**（268 仓总目与环境）、**[HB-05](../codes/chapters/ch00/research/05_exercises_audio_and_labs.md)**（338 题与音频总映射） |
| **前端、编解码与多流主干**：[Ch 2](02_acoustic-frontends-ssl.md)、[Ch 3](03_neural-codecs-tokenizers.md)、[Ch 6](06_multistream-omni-architectures.md) | 关卡 1B → 2b；`E02`、`E03`、`E06` | [Sim-02](../assets/readme/lab/sim02_frontend_mel_rf.html)、[Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html)、[Lab 2](../assets/readme/lab/lab02_delay_pattern_tmrope.html) | **[HB-01](../codes/chapters/ch00/research/01_codecs_and_tokenizers.md)**（Mimi/S3/Qwen-TTS-12Hz/声码器轴序） |
| **核心语音与音视频任务**：[Ch 4–5](04_asr-translation-speaker.md)、[Ch 7–8](07_audio-understanding-reasoning.md) | 关卡 2b；`E04`–`E05`、`E07`–`E08` | [Sim-04](../assets/readme/lab/sim04_ctc_rnnt_lattice.html)、[Lab 3](../assets/readme/lab/lab03_flow_matching_ode.html) | **[HB-02](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md)**（Qwen3-ASR/Omni、CosyVoice 3、SAM Audio、LTX-2） |
| **全双工对话与语音智能体**：[Ch 9–10](09_full-duplex-dialogue.md) | 关卡 2b；`E09`–`E10` | [Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html) | **[HB-04](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md)**（Pipecat/LiveKit、`Gander` 与 Serving）、**[HB-07](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)**（WS1 实战） |
| **数据、对齐、Serving 与评测**：[Ch 11–15](11_data-engineering-and-multimodal-pretraining.md) | 关卡 2b + 3；`E11`–`E15` | [Sim-09](../assets/readme/lab/sim09_data_mix_replay.html)、[Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html)、[Lab 6](../assets/readme/lab/lab06_quantization_vram_spatial.html)、[Sim-12](../assets/readme/lab/sim12_wer_cer_mer_diff.html) | **[HB-03](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md)**（清洗/SFT/RL）、**[HB-06](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)**（7 大 SOTA 与 `L01–L29` 许可）、**[HB-07](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)**（WS2 实战） |
| **五大扩展专题与三篇附录**：[Ch 16–20](16_safety-watermarking-privacy.md)、[附录 A](21_appendix-symbols-math.md) / 本附录 / [附录 C](23_appendix-advanced-math.md) | 关卡 3 按需；`E16`–`E23`、`C01`–`C08` | [Sim-13](../assets/readme/lab/sim13_watermark_privacy.html)、[Sim-14](../assets/readme/lab/sim14_masked_diffusion_lm.html)、[Sim-16](../assets/readme/lab/sim16_av_lipsync_estop.html) | 按专题回查 `HB-00`～`HB-06` 与 268 仓锁表 |

<a name="sec-22-1-2"></a>

### 22.1.2 六条关卡晋级口头自测清单

进入下一阶段前，建议合上教材口述以下六题，再展开核对算式与物理要点：

1. **关卡 1A→1B**：口述 16 kHz 采样为何把 10 kHz 高频折叠为 6 kHz，以及 `float16` 对数几率超 11.1 为何必须最大值平移。
2. **关卡 1B→2a**：手算 32 层、8 KV 头、头维 128、FP16 单 token KV 占 `128 KiB`，并说明纯文本 3D TMRoPE 为何退化为 1D RoPE。
3. **关卡 2a→2b**：说明偶数级 FSQ 漏预平移在 `[4,4,4,4]` 下为何丢 68.36% 词表，以及 Mimi 为何将语义与声学码本分裂并联。
4. **关卡 2b→主线**：区分 3 帧 CTC 折叠中 `a ∅ a` 与 `a a`，并手算 OT-CFM 直线积分在 $w_{\mathrm{cfg}}=1$ 与 $w_{\mathrm{cfg}}=2$ 的外推落点。
5. **Part II→Part III**：解释单指标 WER 为何诱发机械拖腔、持续预训练为何需约 `50%` 文本回放，及五态机为何需 `WAIT/DUAL`。
6. **Part III→关卡 3 与实战**：说明 H100 单路解码算力利用率低于 0.5% 的根源，以及 6-bit 量化为何令翻译 chrF 持平却使情感大跌。

<details>
<summary>六条口头自测参考答案与核验要点（点击展开）</summary>

1. **关卡 1A→1B**：16 kHz 奈奎斯特上限为 8 kHz，10 kHz 镜像折叠至 $|10 - 16| = 6\ \mathrm{kHz}$；`float16` 最大有限数为 $65{,}504$，$\ln 65504 \approx 11.09$，先减最大值可彻底防上溢（`E21-01`）。
2. **关卡 1B→2a**：K 与 V 两份张量、FP16 每元素 2 B，单 token 占 $2 \times 32 \times 8 \times 128 \times 2 = 131{,}072\ \mathrm{B} = 128\ \mathrm{KiB}$；纯文本三维坐标 $(t,t,t)$ 同步递增，旋转角退化为 1D RoPE。
3. **关卡 2a→2b**：$L=4$ 半宽 $1.5$，$\tanh(z)\in(-1,1)$ 使 $1.5\tanh(z)\in(-1.5,1.5)$ 直接取整仅得 3 级，四维死码率 $1-(3/4)^4 = 68.36\%$（`E21-04`）；Split-RVQ 隔离梯度，防声学重建挤占语义。
4. **关卡 2b→主线**：CTC 先去重再删 $\varnothing$，故 `a ∅ a` 得 `"aa"`、`a a` 得 `"a"`（`E21-11`）；$w_{\mathrm{cfg}}=2$ 按 $\mathbf{v}_u + 2(\mathbf{v}_c - \mathbf{v}_u)$ 沿条件方向额外外推一倍差向量。
5. **Part II→Part III**：单指标 WER 诱发古德哈特捷径，拉平抑扬顿挫迎合冻结 ASR（`E22-08`）；约 `50%` 纯文本回放对冲持续预训练遗忘；`WAIT` 缓冲思考停顿、`DUAL` 过滤“嗯/好”防误抢话。
6. **Part III→关卡 3**：单路解码搬全量权重却只算 1 token，算术强度 $<1\ \mathrm{FLOP/B}$，相对 H100 拐点 $295\ \mathrm{FLOP/B}$ 利用率 $<0.4\%$；低比特噪声破坏高频韵律微差，制造词义盲点（红线 4）。

</details>

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab05_grpo_diffro_alignment.html?embed=1" data-sim-title="Lab 5 互动微模拟器：GRPO/GSPO 路由方差、DiffRO 温度与 WER 韵律对齐">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Lab 5 GRPO/GSPO 零方差坍塌与单指标 WER 刷分实验
      <span class="sim-embed-sub">直观体验第 13 章与排障卡 C04 中的题库难度偏斜坍塌率与单指标 reward hacking 剪刀差</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/lab05_grpo_diffro_alignment.html">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

---

<a name="sec-22-2"></a>

## 22.2 语音、音频与全模态领域全景地图（2020–2026）

<a name="sec-22-2-1"></a>

### 22.2.1 顶级学术会议与期刊导航地图

| 顶会 / 期刊 | 社群与节奏 | 本书覆盖核心板块 | 读论文关注重点 |
|---|---|---|---|
| **ICASSP** | IEEE SPS 年度旗舰（春开/秋截） | 编解码器（T-Mimi）、流式 ASR/TTS、阵列 AEC、量化、水印、临床声学 | 声学物理边界、低延迟因果约束与端侧算力预算 |
| **Interspeech** | 全球最大纯语音年会（夏开/春截） | 语音 SSL、低码率 Tokenizer、零样本克隆、副语言情感、全双工轮次 | 语音学细节、声调稳定性、盲听规范与真实信道 |
| **ASRU / SLT** | IEEE 两年交替（冬开） | 流式换能器、LLM-ASR、同声传译、大规模语音管线（YODAS） | 系统工程、开源工具链与竞赛统一基线 |
| **NeurIPS / ICML / ICLR** | 通用机器学习三大顶会 | 全模态主干、OT-CFM 少步蒸馏、离散扩散、音频 RL、AudioSAE、提示分离 | 范式与数学创新；须用“四红线”复核声学实验口径 |
| **ACL / EMNLP** | 计算语言学顶会（夏/冬） | 语音对话模型（SyncLLM）、VoiceBench、口语推理、语码转换、工具调用 | 指令遵循、“语音税”落差与长上下文逻辑评测 |
| **WASPAA / DCASE / ISMIR** | 声学、事件与音乐专项 | FOA 空间定位（SELD）、工业异常检测（DCASE）、音效与全曲音乐生成 | 非语音宽带音频、空间声场与音乐结构权威基准 |
| **IEEE/ACM TASLP** | 语音音频权威长文期刊 | 完整数学证明、跨代系统复现与临床声学混杂因素审计 | 篇幅充裕、推导严谨，适合建立理论底座 |

<a name="sec-22-2-2"></a>

### 22.2.2 权威基准测试与评测生态总图（同口径锚点）

完整 **7 大同口径 SOTA 矩阵**与许可边界见[第 15 章](15_evaluation-benchmarks-selection.md)与 [HB-06](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)：

| 任务域 | 代表基准与工具 | 核心指标与方向 | 必防陷阱（对应红线） |
|---|---|---|---|
| **神经编解码** | `Codec-SUPERB`、`VERSA` | PESQ / STOI / UTMOS↑、dWER↓、SIM-o↑ | 锁码本数与码率；禁混 `SIM-r`（红线 2） |
| **识别与说话人** | `Open ASR`、LibriSpeech、`MeetEval` | WER / CER↓、DER↓、cpWER↓、RTFx↑ | 锁死同版归一化脚本（`E21-15`） |
| **合成与克隆** | `Seed-TTS-Eval`、`TTSDS2` | WER↓、SIM-o↑、Elo↑、TTFA↓ | 高保真 UTMOS 逆序；禁跨面板比 MOS |
| **理解与推理** | `MMAU-Pro`、`MMAR`、`VoiceGiraffe` | 准确率↑、小时级记忆↑、WA/UA↑ | 防纯文本捷径与长 CoT 倒置（Ch 7） |
| **音乐与 AV** | `MusicCaps`、`VGGSound`、`fadtk` | $\mathrm{FAD}_\infty$↓、CLAP↑、DeSync↓、SI-SDRi↑ | 小样本 $1/n$ 外推与 PSD 安全（§23.3） |
| **全双工 Agent** | `Full-Duplex-Bench`、`VoiceBench`、`τ-Voice` | TOR / BC↑、Tool JSON 准确率↑ | 静态分与交互脱节；核 JSON 崩塌 |
| **音视频全模态** | `OmniBench`、`WorldSense`、`OVO-Bench` | 跨模态准确率↑、在线记忆↑ | 筛除仅看画面可猜的伪多模态题 |
| **安全与生物声学** | `ASVspoof 5`、`PartialSpoof`、`BEANS-Next` | EER↓、tIoU↑、ASR↓、水印 BER↓ | 局部篡改报 tIoU；测重编码水印存活 |

> **高频指标速译**：`PESQ/STOI/UTMOS` 测听感与可懂度，`dWER` 对照原音与重建音的转写差；`DER` 衡量说话人日志错率，[`cpWER`](04_asr-translation-speaker.md#sec-4-4-3) 按最优说话人配对拼接算词错率；`SIM-o` 测原声参考音色余弦相似；`TOR/BC` 测全双工抢话与短回馈穿越；`EER/tIoU/BER` 测伪造等错率、篡改定位交并比与水印误码率。

<a name="sec-22-2-3"></a>

### 22.2.3 2020–2026 技术演进时间线

| 演进浪潮 | 时间区间 | 核心范式突破 | 代表系统与论文 |
|---|---|---|---|
| **浪潮一：自监督与弱监督规模化** | `2020–2022` | 掩码预测摆脱强标注；68 万小时弱监督统一多语 ASR 编码器 | wav2vec 2.0、HuBERT、WavLM、BEATs、Whisper、EnCodec |
| **浪潮二：离散音频 LM 与流匹配** | `2023–2024` | 音频 Tokenization 接入自回归 LM；OT-CFM 直线路径替代百步扩散 | VALL-E、AudioLM、MusicGen、DAC、SALMONN、Qwen2-Audio、F5-TTS、Emilia |
| **浪潮三：原生全双工与 Thinker–Talker** | `2024.05–2025` | 端到端全双工破 300 ms 红线；3D TMRoPE 与解耦主干成为主流 | GPT-4o、Moshi/Mimi、SyncLLM、GLM-4-Voice、CosyVoice 2、Qwen2.5/3-Omni、SAM Audio |
| **浪潮四：超低帧率、音频 RL、无 token 与双脑 Agent** | `2025.11–2026.12` | 6.25–12.5 Hz 因果 token；音频 RL 对齐推理与对话时机；连续潜空间/离散扩散与小脑-大脑围栏工程化 | Step-Audio-R1、MiMo-Audio、Qwen-TTS-12Hz、ZipCodec、PersonaPlex-7B、MiniCPM-o 4.5、Qwen3.5/3.8-Omni、T-Mimi、VoxServe、VibeVoice、DIFFA-2、Gander、DuplexPO、`gemini-live-1/duplex-1`、`gemini-4-live`、`gpt-live-1.1/1.2`、Meta Muse Realtime Voice、Voxtral 3.1、ZONOS3-Small、`qwen3.8-omni-flash-realtime` |

<a name="sec-22-2-4"></a>

### 22.2.4 五级开源许可政策与商业 API 合规（单源索引）

商业上线前须查[第 15 章 §15.5.2](15_evaluation-benchmarks-selection.md#sec-15-5-2)与 [HB-06 §3](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md) 维护的**五级开源许可政策**（`permissive`、`weak_copyleft`、`strong_copyleft (GPL-3.0)`、`non_commercial`、`custom_commercial_terms`），叠加代码/权重/语料/内嵌依赖四层审计与合成水印法规（EU AI Act 第 50 条、国标 GB 45438-2025）。完整台账锁定 **9 大类别、268 个上游仓库**（`SOURCES.lock.json`）及 **29 条许可暗礁（`L01–L29`）**。

<a name="sec-22-2-5"></a>

### 22.2.5 精读必选一手文献清单（37 篇，按七大主题模块分轨）

初学者建议先精读 **`[入门 Top-5]`**（`HuBERT`、`FSQ`、`Mimi/Moshi`、`Qwen2.5-Omni`、`Gander`），再按七大板块对照对应纯 NumPy 内核深入：

| 主题板块 | 必读一手代表作与核验 arXiv 编号 | 对应章节 | 精读核心关注点 |
|---|---|---|---|
| **前端与表征** | wav2vec 2.0（`2006.11477`）、HuBERT（`2106.07447`）、WavLM（`2110.13900`） | Ch 2 | 离散伪标签迭代、掩码声学建模与去噪说话人解耦 |
| **编解码与量化** | FSQ（`2309.15505`）、Mimi/Moshi（`2410.00037`）、SimVQ（`2411.02038`）、Qwen-TTS-12Hz（`2601.15621`）、ZipCodec（`2609.11642`） | Ch 3 | 偶数级预平移 FSQ、Split-RVQ 语义蒸馏与 6.25～12.5 Hz 因果压缩 |
| **全模态主干** | Qwen2.5-Omni（`2503.20215`）、Phi-4-Multimodal（`2503.01743`）、Qwen3-Omni（`2509.17765`）、MiMo-Audio（`2512.23808`）、Qwen3.5-Omni（`2604.15804`） | Ch 6 | Thinker–Talker 解耦、3D TMRoPE 时钟、MoLoRA、Patch-ICL 与 3:1 混合注意力 |
| **识别、合成与生成** | CosyVoice 3（`2505.17589`）、Hibiki-Zero（`2602.11072`）、Audio Flamingo 3（`2507.08128`）、Step-Audio-R1（`2511.15848`）、Meta SAM Audio（`2512.18099`）、AudioSAE（`2602.05027`）、LTX-2（`2601.03233`） | Ch 4–8 | 同传无词级对齐、MGRD、双轨提示分离、AudioSAE 与音画联合扩散 |
| **全双工与智能体** | SyncLLM（`2409.15594`）、SALMONN-omni（`2505.17060`）、PersonaPlex-7B（`2602.06053`）、全双工 L0–L3 综述（`2606.19453`）、Gander（`2609.08977`） | Ch 9–10 | 440 Hz Prefill KV 钉住、五态交互本体论与小脑-大脑代际围栏 |
| **数据、音频 RL 与 Serving** | YODAS（`2406.00899`）、DiffRO（`2507.05911`）、GSPO（`2507.18071`）、T-Mimi（`2601.20094`）、VoxServe（`2602.00269`）、DuplexPO（`2607.07148`）、量化副语言退化实证（`2609.26823`） | Ch 11–14 | 百万小时清洗去重、直通 Gumbel-Softmax、序列级 MoE 稳定、SM 切分与异构量化 |
| **评测与前沿专题** | SELM（`2312.09747`）、*Mind the Gap!*（`2502.15919`）、AudioSafetyBench（`2604.08867`）、Redwing（`2609.33774`）、BEANS-Next（`2610.10663`） | Ch 15–20 | 交互式竞技场偏差、生成式增强衔接、token 内生水印与生物声学评测 |

---

<a name="sec-22-3"></a>

## 22.3 六级全链路语音与全模态系统排障树（Symptom → Root Cause → Probe → Fix）

语音系统是严格的因果物理管道：**上游第一层（回声参考断连、蓝牙窄带截断）注入的物理失真，必然沿管线向后层层伪装成“VAD 误打断”“ASR 漏字”“情感掉分”或“大模型答非所问”**。线上告警爆发时，先按下方快查卡在 60 秒内抓取原始探针数据，再沿**图 141** 自左向右逐级定界。

#### 第一分钟本机 1 行命令抓现象快查卡

| 线上突发异常现象 | 优先层 | 第一分钟本机 1 行命令（直接复现探针与阈值口径） | 红线判定阈值 |
|---|---|---|---|
| 刚开口 200 ms 自打断，或蓝牙/电话擦音全糊 | **L1** | `.venv/bin/python scripts/omni_lab.py run C01 --trace`（网关录音另用 `ffprobe -show_streams call.wav` 查采样率） | $\mathrm{ERLE}<10\ \mathrm{dB}$ 或有效带宽 $\le 4\ \mathrm{kHz}$ |
| 汉语四声平直串义，或流式播放规律“咔哒”爆音 | **L2** | `.venv/bin/python scripts/omni_lab.py run C02 --trace`（配合 `omni_lab.py audio ch03` 盲听对比） | $f_0\ \mathrm{RMSE}>80\ \mathrm{cents}$ 或 $\mathrm{Click}_{\mathrm{dB}}>-30\ \mathrm{dB}$ |
| 音视频对话 3 秒后口型漂移，或长通话 15 分钟错乱 | **L3** | `.venv/bin/python scripts/omni_lab.py run C03 --trace` | 偏移越出 EBU R37 `[-60,+40] ms` 或 RoPE 滞后错位 |
| 长 CoT 越想越错、GRPO 零收益，或 TTS 机械念经 | **L4** | `.venv/bin/python scripts/omni_lab.py run C04 --trace` | 零方差 $>35\%$、$\alpha_{\mathrm{aud}}<15\%$ 或 WER 降而 MOS 崩 |
| 打断后复读未播旧话、旧工具串台或冷场超 1.3 s | **L5** | `.venv/bin/python scripts/omni_lab.py run C05,C06 --trace` | $\rho_{\mathrm{phantom}}>15\%$、旧代际泄漏 $>0$ 或 $p95>800\ \mathrm{ms}$ |
| 离线 RTF 达标却积压、量化情感暴跌或账单翻 5 倍 | **L6** | `.venv/bin/python scripts/omni_lab.py run C07,C08 --trace` | $\mathrm{RTF}_{\mathrm{hop}}\ge 1.0$、SER 跌 $>3\ \mathrm{pp}$ 或缓存命中 $<40\%$ |

![图141 六级全链路语音与全模态智能体排障归因拓扑树](../figures/fig141_concept_six_layer_triage_map.png)

**三步读图 141（Z 型六级排障流程图）**：

1. **看左侧红框入口与排障铁律**：沿物理信号链自左向右逐级执行探针隔离，每级底部菱形 **`探针正常?`** 走绿箭 `通过` 才进下一级，走红箭 `异常` 立刻落底靶向修复。
2. **按 Z 型动线走通六级闸门**：上排 `L1 采集与回声` → `L2 前端与编解码` → `L3 主干与 TMRoPE`，折返下排 `L4 遗忘与 RL 对齐` → `L5 全双工与状态机` → `L6 服务与量化`，六关全绿即放行。
3. **核对 1:1 映射**：**图 141**、**图 84(a)**、[`cascade_triage.py`](../codes/chapters/appendix_b/core/cascade_triage.py) 与 §22.3.2 详表共享完全一致的 `L1–L6` 层级命名与因果顺序。

<a name="sec-22-3-1"></a>

### 22.3.1 排障归因核心定量判据方程（同步 Ch 18/19 符号口径）

以下八条判据构成自动化值班引擎 [`cascade_triage.py`](../codes/chapters/appendix_b/core/cascade_triage.py) 的数学门槛，每条附紧邻符号释义与 30 秒验算：

**（1）Layer 1 回声自激判据与高频擦音截断比**（同步 Ch 10 §10.3.3 与附录 A 的 ERLE 声学功率口径；阵列前端衔接见 Ch 18 §18.1）：

$$P_{\mathrm{echo}} = P_{\mathrm{ref}}\,10^{-\mathrm{ERLE}_{\mathrm{dB}}/10} \ge \theta_{\mathrm{vad}}, \qquad \eta_{\mathrm{fric}}(f_c) = \frac{\sum_{f_k \in [f_1, f_2],\, f_k \le f_c} |X[k]|^2}{\sum_{f_k \in [f_1, f_2]} |X[k]|^2} \tag{22-1}$$

式中：$P_{\mathrm{ref}}$ 为下行扬声器参考功率，$\mathrm{ERLE}_{\mathrm{dB}}$ 为回声返回损耗增强，$\theta_{\mathrm{vad}}$ 为上行 VAD 触发门限，$[f_1, f_2] = [4.0, 7.5]\ \mathrm{kHz}$ 为清擦音频带，$f_c$ 为链路截止频率，$|X[k]|^2$ 为频点功率谱。**30 秒验算**：取 $P_{\mathrm{ref}}=1.0,\ \theta_{\mathrm{vad}}=0.05$，健康 AEC（$24\ \mathrm{dB}$）得 $P_{\mathrm{echo}}=0.0040 < 0.05$；旁路（$3\ \mathrm{dB}$）骤升至 $0.5012$（超门限 `10×` 触发自打断）；PSTN 截止 $f_c = 3.4\ \mathrm{kHz} < 4.0\ \mathrm{kHz}$ 令 $\eta_{\mathrm{fric}} = 0$。

**（2）Layer 2 声调基频音分误差与流式块边界爆音分贝**（同步 N6 小写基频 $f_0$，功率比用 $10\log_{10}$、幅值差用 $20\log_{10}$）：

$$\mathrm{RMSE}_{\mathrm{cents}} = \sqrt{\frac{1}{N}\sum_{t=1}^{N}\left(1200\log_2\frac{\hat{f}_0[t]}{f_0[t]}\right)^2}, \qquad \mathrm{Click}_{\mathrm{dB}} = 20\log_{10}\!\big\lvert y[M] - y[M-1]\big\rvert \tag{22-2}$$

式中：$f_0[t]$ 与 $\hat{f}_0[t]$ 为第 $t$ 帧真实与重构基频（$\mathrm{Hz}$），$N$ 为有效浊音帧数，$1200\ \mathrm{cents} = 1$ 八度，$y[M], y[M-1]$ 为块拼接交界相邻波形采样。**30 秒验算**：相位反转台阶 $|\Delta y| = |(-0.85)-0.85| = 1.70 \implies \mathrm{Click}_{\mathrm{dB}} = +4.61\ \mathrm{dB}$，施加 10 ms 互补 Hann OLA 后超额步长压至 `-54.04 dB`。

**（3）Layer 3 3D TMRoPE 整数截断漂移与全书音画同步口径**（同步 Ch 8 式 `8-7`、Ch 11 §11.4.2 与 Ch 19 式 `19-4`）：

$$\Delta t_{\mathrm{skew}}(k) = \big\lvert k\cdot 500 - k\cdot \lfloor 500 / 40 \rfloor \cdot 40 \big\rvert = 20\,k\ \mathrm{ms} \tag{22-3}$$

式中：$k \in \mathbb{Z}_{\ge 0}$ 为 2 fps 视频帧序（周期 $500\ \mathrm{ms}$），$40\ \mathrm{ms}$ 为 3D TMRoPE 物理时钟格宽（精确间距 $12.5$ 格，向下取整为 $12$ 格则每帧亏 `20 ms`）。**30 秒验算**：5 秒视频第 $k=9$ 帧累计漂移 $20\times 9 = 180\ \mathrm{ms}$，达 EBU R37 窗宽 `60 ms` 的 3 倍；改用绝对墙钟四舍五入后最大偏差锁死在 `20 ms`。

> **全书 ITU-R BT.1359 vs. EBU R37 符号统一对照**：第 8 章、第 11 章、第 19 章式 `(19-4)` 及本附录均采用 **音频提前量口径** $\Delta_{\mathrm{AV}} = \Delta_{\mathrm{sync}} = t_{\mathrm{vid}} - t_{\mathrm{aud}}$（负值 = 声滞后、正值 = 声超前），对应 ITU-R BT.1359 可察觉带 `[-125, +45] ms`、EBU R37 数字人严窗 `[-60, +40] ms`；互相关滞后 $\tau_{\mathrm{lag}} = t_{\mathrm{aud}} - t_{\mathrm{vid}} = -\Delta_{\mathrm{AV}} \in [-45, +125]\ \mathrm{ms}$ 仅符号相反，刻画同一不对称窗。

**（4）Layer 4 GRPO 零方差坍塌率与声学思维链注意力稀释**（同步 Ch 7 §7.4 与 Ch 13 §13.2）：

$$P_{\mathrm{collapse}}(p, G) = p^G + (1 - p)^G, \qquad \alpha_{\mathrm{aud}}(L_{\mathrm{cot}}) = \frac{N_{\mathrm{aud}}}{N_{\mathrm{aud}} + L_{\mathrm{cot}}} \tag{22-4}$$

式中：$p$ 为二元题目单次采样通过率，$G$ 为每组采样条数，$N_{\mathrm{aud}}$ 为输入音频 token 数，$L_{\mathrm{cot}}$ 为文本思维链长度，$\alpha_{\mathrm{aud}}$ 为等权假设下的音频注意力基准占比（实际占比可更低）。**30 秒验算**：$G=8$ 时，$p=0.50 \implies P_{\mathrm{collapse}}=0.78\%$，过易题 $p=0.95 \implies 66.34\%$；$N_{\mathrm{aud}}=100$ 面对 $L_{\mathrm{cot}}=900$ 时，$\alpha_{\mathrm{aud}}$ 从短链 `71.43%` 跌至 `10.00%`。

**（5）Layer 5 快于实时合成幻影占比与代际围栏判定**（同步 Ch 10 式 `10-2` 与 §10.3）：

$$\begin{aligned}
\rho_{\mathrm{phantom}} &= \frac{t_{\mathrm{barge}} / \mathrm{RTF}_{\mathrm{tts}} - t_{\mathrm{barge}}}{t_{\mathrm{barge}} / \mathrm{RTF}_{\mathrm{tts}}} = 1 - \mathrm{RTF}_{\mathrm{tts}}, \\
\mathrm{Accept}(e) &\iff \bigl(\sigma_j \neq \mathrm{cancelled}\bigr) \land \Bigl(\bigl(b_{\mathrm{fork}} = 1\bigr) \lor \bigl(r = g_j\bigr)\Bigr)
\end{aligned} \tag{22-5}$$

式中：$\mathrm{RTF}_{\mathrm{tts}} < 1$ 为流式 TTS 实时率，$t_{\mathrm{barge}}$ 为用户打断挂钟时刻；事件 $e=(j,r,b_{\mathrm{fork}})$ 中 $\sigma_j$ 为任务状态，$b_{\mathrm{fork}}=1$ 标示只读旁路，$r$ 为回调携带代际，$g_j$ 为账本当前主执行代际。**30 秒验算**：$\mathrm{RTF}_{\mathrm{tts}}=0.15$ 时，打断于 $0.90\ \mathrm{s}$ 后台已生成 $6.00\ \mathrm{s}$，未播幻影高达 $\rho_{\mathrm{phantom}} = 85\%$；主目标改口令 $g_j=2$ 后，$r=1$ 主回调被精确拦截。

**（6）Layer 5 串联多阶段 V2V 方差分解**：独立串行总时延 $L_{\mathrm{V2V}}=\sum_{m=1}^M L_m$ 须先相加再取分位数，方差有限时总体方差可加。独立且右偏并不必然令总中位数严格大于各段中位数之和；例如两段各以 `90%` 取 1、否则取 10 时，两种算法均得 2。

$$\operatorname{Var}(L_{\mathrm{V2V}}) = \sum_{m=1}^{M}\operatorname{Var}(L_m), \qquad s_m^{\mathrm{var}} = \frac{\operatorname{Var}(L_m)}{\operatorname{Var}(L_{\mathrm{V2V}})} \tag{22-6}$$

式中：$L_m$ 为第 $m$ 阶段随机耗时，$M$ 为串行阶段数（级联取 `5`），$s_m^{\mathrm{var}}$ 为第 $m$ 阶段对端到端方差的贡献占比。**30 秒验算**：`E22-10` 级联 $p95=1{,}297.0\ \mathrm{ms}$ 中，LLM 占 `46.9%`、VAD 占 `35.6%`，两项合计占总方差 `82.5%`，网络 RTT 仅占 `1.9%`。

**（7）Layer 6 多轮前缀缓存失效的 $O(K^2)$ 二次方计费律**（同步 Ch 10 §10.4）：

$$\begin{aligned}
C_{\mathrm{miss}} &= \frac{K(K+1)}{2}\,\Delta N\, p_{\mathrm{in}} + K\, N_{\mathrm{out}}\, p_{\mathrm{out}}, \\
C_{\mathrm{hit}} &= K\,\Delta N\, p_{\mathrm{in}} + \frac{K(K-1)}{2}\,\Delta N\, p_{\mathrm{cache}} + K\, N_{\mathrm{out}}\, p_{\mathrm{out}}
\end{aligned} \tag{22-7}$$

式中：$K$ 为对话轮数，$\Delta N$ 与 $N_{\mathrm{out}}$ 为每轮新增音频输入与输出 token 数，$p_{\mathrm{in}}, p_{\mathrm{cache}}, p_{\mathrm{out}}$ 为新输入、缓存命中与输出单价。**30 秒验算**：$K=20$ 轮缓存失效重付 $20\times 21/2 = 210$ 份输入（新输入仅 20 份），单分钟成本从 `0.0921` 美元飙至 `0.5424` 美元（`5.89×`）。

**（8）Layer 6 商业 API 与自建 GPU 集群月度盈亏平衡通话量**（同步 Ch 10 §10.4）：

$$M^* = \frac{F_{\mathrm{mo}}}{c_{\mathrm{api}} - c_{\mathrm{self}}}\quad (\mathrm{min/month}) \tag{22-8}$$

式中：$F_{\mathrm{mo}}$ 为月度固定集群折旧与运维支出，$c_{\mathrm{api}}$ 为商业 API 单分钟均价，$c_{\mathrm{self}}$ 为自建单分钟边际算力成本。**30 秒验算**：$F_{\mathrm{mo}}=18{,}000\ \mathrm{USD},\ c_{\mathrm{api}}=0.045\ \mathrm{USD},\ c_{\mathrm{self}}=0.005\ \mathrm{USD} \implies M^* = 18{,}000/0.04 = 450{,}000\ \mathrm{min/month}$。

![图84 六级语音智能体故障归因延迟预算与方差分解对比](../figures/fig84_appb_fault_triage_latency_budget.png)

**三步读图 84**：

1. **用左图 `(a)` 六级热力图定位**：横轴为观测症状、纵轴为 `L1–L6`、色条为归因置信度（主对角线 `0.92–0.98`）；“自我打断回声”在 `L1` 为 `0.95`、在 `L5` 为 `0.75`，提醒值班工程师先排上游 `L1` 回声再调 `L5` 状态机。
2. **看右图 `(b)` 锈红级联柱（`E22-10`）**：五阶段级联 $p95 = 1{,}297.0\ \mathrm{ms}$，`82.5%` 总方差集中在 LLM 首字（`46.9%`）与静音 VAD（`35.6%`），网络 RTT 仅占 `1.9%`。
3. **破除青绿柱 `72.8%` 视觉误解**：原生全双工移除静音 VAD 等待后 $p95$ 骤降至 `363.3 ms`，总方差收缩逾一个数量级，绝对值未变的网络抖动才凸显为残余第一大项，并非网络变差。

下表统一全书**三档 V2V 时延基准口径**（与[导读](00_overview.md)及[第 10 章](10_voice-agent-engineering.md)一致）：

| 全书 V2V 基准工况 | 对应章节与实验 | 代表延迟数值 | 建模假设与工程适用场景 |
|---|---|---|---|
| **工况一：五段教学粗算基准** | [入门前哨](00a_quickstart.md)、[第 1 章](01_problem-definition.md) | 级联 `1,150 ms` vs. 全双工 `320 ms` | 无阶段重叠静态加和，建立代差直觉 |
| **工况二：八跳串行模拟** | [第 10 章](10_voice-agent-engineering.md) `E10-01/02` | 各段中位数和 `785.0 ms` | 6,000 次仿真端到端 `p50=802.8 ms`、`p95=927.6 ms` |
| **工况三：重尾抖动排障基准** | 本附录 `E22-10`、`cascade_triage.py` | 级联 `p50/p95 = 1025.7/1297.0 ms`；全双工 `322.8/363.3 ms` | 对数正态重尾（级联各段中位数和 `1001.8 ms`） |

<a name="sec-22-3-2"></a>

### 22.3.2 六级全链路语音与全模态排障总表（24 类高频线上故障）

#### Layer 1：声学环境、客户端采集、回声消除与传输带宽

| 线上可观测现象 | 真实根因 | 最小成本定位探针 | 工程修复动作 |
|---|---|---|---|
| 浏览器端智能体刚开口 200 ms 就频繁自我打断 | Chromium Bug 687574：WebAudio 直连 `audioContext.destination` 绕过浏览器 AEC 参考 | 录双声道算 $\mathrm{ERLE}_{\mathrm{dB}}$（正常 $>20\ \mathrm{dB}$，旁路跌至 $<5\ \mathrm{dB}$） | 经 `MediaStreamAudioDestinationNode` 绑定至 DOM `<audio>` 恢复 AEC |
| 戴蓝牙耳机后识别骤降，/s, f, sh/ 擦音消失 | 双向麦触发蓝牙 HFP/SCO，采样降至 8 kHz CVSD 或 16 kHz mSBC 且增 150 ms 延迟 | 抓 `AudioTrackSettings` 采样率并查 3.4 kHz 以上频谱能量 | 提示切机身麦 + A2DP，或对 8 kHz 窄带电话域专项微调 |
| PSTN 电话接入后数字、人名及情绪理解显著变差 | G.711 严格带限 $300\sim 3400\ \mathrm{Hz}$，擦音与高频泛音完全截断 | 算 4～7.5 kHz 保留比 $\eta_{\mathrm{fric}}$（PSTN 为 `0.0`） | 混入 8 kHz 电话带通与 $\mu$-law 增强；前端启用热词与确认回合 |
| iOS Safari 主线程卡顿致声音噼啪掉帧 | 沿用废弃主线程 `ScriptProcessorNode` 或未开硬件回声模式 `voiceChat` | 测采集回调抖动（$>30\ \mathrm{ms}$）与欠载计数 | 迁至独立线程 `AudioWorklet` + 无锁环形缓冲；iOS 启 `AVAudioSession` 通话模式 |

#### Layer 2：听觉前端、神经编解码器与流式声码器

| 线上可观测现象 | 真实根因 | 最小成本定位探针 | 工程修复动作 |
|---|---|---|---|
| 换外部预训练编码器后，干净识别与分类集体暴跌 | HTK 与 Slaney 标度混用，或对数梅尔静音下限 $\varepsilon$ 过小拉偏 CMVN | 跑 `E21-02/03` 比对特征 MAE 与低频 $F_1$ 峰位索引 | 按上游权重锁死梅尔标度、面积归一化开关与 `max(E, 1e-5)` 钳位 |
| 重构普通话清晰但声调平直、四声串义 | 超低码率单码本语义 Tokenizer 抹平基频 $f_0$ 轨迹 | 用四声合成探针测 $\mathrm{RMSE}_{\mathrm{cents}}$（坍塌 $>200\ \mathrm{cents}$） | 增加声学 RVQ 深度、改用 Split-RVQ 或显式声调条件 token（Ch 3 §3.3.4） |
| 流式播放每 80 ms 出现规律“咔哒”周期爆音 | 声码器无状态分块推理后直接拼接波形，块边界相位突变 | 检块边界一阶差分 $\mathrm{Click}_{\mathrm{dB}}$（无缓存可达 $>0\ \mathrm{dB}$） | 因果卷积维护跨块环形状态缓存，并加 10～20 ms 互补 Hann 窗 OLA |
| 编解码器训练数万步音质停滞、带高频金属杂音 | VQ 死码率 $>60\%$、偶数 FSQ 漏预平移，或转置卷积核宽非步幅整数倍 | 查活跃码本率（`E21-04`）与高频周期性尖峰 | 启用 EMA 死码重置 / 预平移 FSQ；上采样核宽设为步幅整数倍 |

#### Layer 3：全模态语言模型主干、多流调度、KV 缓存与 TMRoPE

| 线上可观测现象 | 真实根因 | 最小成本定位探针 | 工程修复动作 |
|---|---|---|---|
| 音视频对话超 3 秒口型与画面描述越走越偏 | 3D TMRoPE 时钟坐标向下取整累积漂移（如 2 fps 截断 12 格而非 12.5 格） | 校验 5 s+ 流偏移 $\Delta t_{\mathrm{skew}}$ 是否越出 EBU R37 `[-60,+40] ms` | 按共享挂钟精确四舍五入 `round(t_ms / 40)` 并端到端校验时间戳 |
| 长通话 10～15 分钟突然响应骤慢、错乱或 OOM | 50 Hz 双流 KV 膨胀（15 min 超 5 GiB），或滑窗淘汰漏做后缀 RoPE 平移 | 核 KV 字节占用与淘汰前后滞后点积不变性（`E22-06`） | 选 12.5 Hz 低帧率 + FP8 KV；滑窗淘汰同步执行后缀 RoPE 平移（`seq_add`） |
| 拼接 Mimi 与自定义多流 LM 后输出白噪 | `(B, Q, T)` 与 `(B, T, Q)` 错用 `reshape` 绞碎，或延迟偏移未对齐 | 单帧正弦码本端到端环回（`E21-05`），查解码 SNR | 全局强制 `np.swapaxes(codes, 1, 2)` 并在接口断言码本与步长维 |
| 端侧引擎加载 32k 长上下文音频后长程回忆失灵 | RoPE 基数沿用旧默认 $10^4$ 而非 $10^6$，或 GQA 错用 `tile` | 跑 `E21-13` 长滞后点积与 `E21-14` GQA 分组头单测 | 从配置文件读取锁死 `rope_theta`，改用 `repeat` 展开键值头 |

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab04_duplex_latency_bargein.html?embed=1" data-sim-title="Lab 4 互动微模拟器：五阶段级联 vs. 原生全双工 V2V 尾延迟与打断回滚">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Lab 4 五阶段 V2V 尾延迟分解与全双工打断回滚实验室
      <span class="sim-embed-sub">联动排障卡 C05/C06，实时对比级联与全双工 p95 分布、调整 TTS RTF 观察幻影上下文占比与代际围栏拦截</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/lab04_duplex_latency_bargein.html">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

#### Layer 4：预训练遗忘、音频对齐、强化学习与幻觉病理

| 线上可观测现象 | 真实根因 | 最小成本定位探针 | 工程修复动作 |
|---|---|---|---|
| 听写准确但语音问同等难度数学题掉分严重 | 持续预训练缺纯文本回放致灾难性遗忘与“语音税”错位 | 同题对比纯文本 vs. 语音准确率落差与困惑度漂移 | 混入 ~50% 纯文本回放、MoLoRA 冻结文本路径或 Thinker–Talker 解耦 |
| 开启长思维链后思考越长 MMAU/MMAR 反而掉分 | Audio-CoT 倒置扩展：陷入纯文本推理，音频注意力被稀释 | 测不同 CoT 长度下 $\alpha_{\mathrm{aud}}$ 与因果修补效应（Ch 7） | 限制冗余思考预算，采用模态锚定推理蒸馏（MGRD）筛选真声学推理链 |
| 在线音频 GRPO 数千步无收益，稀疏 MoE 发散 | 难度极端偏斜致二元零方差坍塌（$p=0.95$ 坍塌 `66.3%`），或路由抖动撑爆比率 | 监控零方差组比例、token 比率尖峰与硬裁剪比例 | 动态过滤保留 $0.15 < p < 0.85$ 与连续奖励；稀疏 MoE 改用序列级 GSPO |
| TTS RL 后离线 WER 大降，但听测像机械念经 | 单一 WER reward hacking：放慢吐字、压平语调迎合冻结 ASR | 并排绘 WER 与盲听 MOS / 情感剪刀差曲线（`E22-08`） | 加入韵律、说话人与情感复合奖励，收紧相对 $\pi_{\mathrm{ref}}$ 的 KL 锚定 |

#### Layer 5：全双工状态机、打断回滚、异步工具与实时传输

| 线上可观测现象 | 真实根因 | 最小成本定位探针 | 工程修复动作 |
|---|---|---|---|
| 停顿 300 ms 就被抢话；或附和“嗯、好”令助手戛然而止 | 纯能量二态 VAD 缺 `WAIT` 缓冲态与 `DUAL` 回馈观察态 | 统计 `Pause TOR` 与 `BC False Interruption Rate` | 升级五态全双工 FSM + 语义 EOT（`Smart-Turn`）与连续 $K_{\mathrm{int}}\ge 2$ 帧门控 |
| 打断后模型坚称已把第三点念完，与用户听到不符 | 快于实时 TTS（`RTF=0.15`）留下 `85%` 未播幻影文本在上下文中 | 比对服务端历史与客户端实播结束毫秒戳，算 $\rho_{\mathrm{phantom}}$ | 打断瞬间按客户端已播毫秒执行 `conversation.item.truncate` 并清播队 |
| 改口“周三直飞”后 3 秒，助手突报废弃的周二旧方案 | 异步慢速工具回调缺版本代际围栏，迟到响应污染对话流 | 查工具回调请求序号与当前任务最新修改时刻是否错位 | 引入 `TaskLedger` 代际围栏：改口原子递增 $g_j\leftarrow g_j+1$，静默拦截 $r\ne g_j$ |
| 单项指标都很快，但每聊几句就冷场超 1.3 秒 | 五阶段串联右偏长尾放大 $p95/p99$，且丢包未启 PLC 致重试 | 端到端双声道 OTel 追踪，按式 `(22-6)` 拆解五阶段方差份额 | 直击方差前二（LLM 断句与 VAD 等待），改语义 EOT、投机预生成或原生全双工 |

#### Layer 6：流式 Serving、异构量化、端侧部署与成本经济学

| 线上可观测现象 | 真实根因 | 最小成本定位探针 | 工程修复动作 |
|---|---|---|---|
| 离线 `RTF=0.31`，接真实持续流不断累积超时 | 误除重叠窗长而非帧移（`E21-08`），或单路解码卡死 HBM 带宽墙 | 按帧移重算 $\mathrm{RTF}_{\mathrm{hop}}$，查 HBM 利用率与 CUDA Graph | Thinker–Talker 解耦、SM 空间切分、CUDA Graph、FP8 与 12.5 Hz 编解码 |
| 量化至 6/4-bit 后翻译 chrF 不变但情感大跌、带金属杂音 | 触犯异构量化铁律：LLM 词义盲点（`2609.26823v2` 6-bit `-3.71 pp`），声码器 INT4 悬崖 | 跑情感探针与 4～7 kHz 擦音探针（红线 4），核海森敏感度 | LLM 用 FP8/INT8、编码器保 FP16/W4A8、声码器末两层与线性头锁 FP16/FP32 |
| 长通话商业 Realtime API 账单贵出 5～6 倍 | 每轮动态插秒级时间戳或变化工具表，击穿前缀缓存触发 $O(K^2)$ 计费 | 审计账单 `cached_tokens` 命中率与每轮输入增长曲线 | 冻结静态系统提示前缀、动态状态移队尾、启窗口压缩或算盈亏点 |
| 自建多台 H100 集群半年后核算反而更贵 | 忽略固定集群折旧与全职 MLOps 人力，月通话量低于 $M^*$ | 代入式 `(22-8)` 算全口径月度盈亏平衡分钟数：典型 34.7 万～111.9 万分钟（若跨业务分摊双卡保底，`h_ha_0` 口径为 27.8 万～107.1 万分钟） | 低中流量用缓存友好的商业 API；跨越 $M^*$ 后迁移至解耦 `vLLM-Omni / VoxServe` |

<a name="sec-22-3-3"></a>

### 22.3.3 线上值班四步急救协议与上游优先裁决门槛

真实线上告警风暴常同时弹出四五条关联红灯。生产值班应遵循以下**四步定界协议**（对应 [`cascade_triage.py`](../codes/chapters/appendix_b/core/cascade_triage.py) 的两级裁决：**`L1` 物理层硬抢占 `L2–L6`**；`L1` 正常时 `L2–L6` 按归一化严重度降序裁决）：

1. **第一步（锁 L1）**：边缘网关抓 30 秒双声道原始录音算 $\mathrm{ERLE}_{\mathrm{dB}}$ 与有效截止频率；凡 $\mathrm{ERLE}<10\ \mathrm{dB}$ 或带宽 $\le 4\ \mathrm{kHz}$，挂起下游调参先修物理链路。
2. **第二步（锁 L2–L3）**：跳过 LLM 做最小环回探针，注入正弦扫频、四声样本与块边界测试音，核查梅尔 MAE、四声 $\mathrm{RMSE}_{\mathrm{cents}}$、$\mathrm{Click}_{\mathrm{dB}}$、轴序 SNR 与 RoPE 平移误差。
3. **第三步（锁 L4–L5）**：查单通会话 OTel 瀑布图，按式 `(22-6)` 拆解五阶段方差，核对客户端实播结束戳与历史截断位点（$\rho_{\mathrm{phantom}}$）及工具回调代际 $r = g_j$。
4. **第四步（锁 L6）**：按新增帧移重算 $\mathrm{RTF}_{\mathrm{hop}}$ 与 HBM 并发上限 $C_{\max}$；量化前强制跑情感与擦音探针；按 `cached_tokens` 审计月账单拦截 $O(K^2)$ 失效。

| 层级 | `cascade_triage.py` 线上告警触发阈值 | §22.4.3 上线放行门禁 | 冲突裁决与探针口径 |
|---|---|---|---|
| **L1** | $\mathrm{ERLE} < 10\ \mathrm{dB}$ 或有效带宽 $\le 4.0\ \mathrm{kHz}$ | $\mathrm{ERLE} \ge 20\ \mathrm{dB}$ 且擦音完整 | 严格硬抢占 `L2–L6` |
| **L2** | $\mathrm{Click}_{\mathrm{dB}} > -30\ \mathrm{dB}$ 或 $f_0$ 误差 $> 80\ \mathrm{cents}$ | 无周期爆音且 $f_0 < 50\ \mathrm{cents}$ | 按严重度参与 `L2–L6` 排序；$>200$ 属重度坍塌 |
| **L3** | 音画偏移越出 `[-60, +40] ms`；KV $>0.85$ 或 RoPE 错位 | EBU R37 窗内且长程滞后误差近零 | 按严重度参与 `L2–L6` 排序 |
| **L4** | GRPO 零方差 $>0.35$；$\Delta\mathrm{WER} < -3\ \mathrm{pp}$ 且 MOS 跌 $>0.35$ | 文本掉分 $\le 1.5\ \mathrm{pp}$ 且盲听达标 | 音频 CoT $\alpha_{\mathrm{aud}} < 0.05$ 作离线 `L4` 探针 |
| **L5** | 幻影比 $>0.15$ 或旧工具 $>0$；误打断 $>25\%$；$p95 > 800\ \mathrm{ms}$ | 泄漏 $=0$；误打断 $<5\%$；$p95 \le 400\ \mathrm{ms}$ | 按严重度参与 `L2–L6` 排序 |
| **L6** | $\mathrm{RTF}_{\mathrm{hop}} \ge 1.0$；SER 跌 $>3\ \mathrm{pp}$ 且 $\lvert \Delta\mathrm{WER}\rvert <1.5$；缓存 $<40\%$ 且 $>0.12\ \mathrm{USD/min}$ | $\mathrm{RTF}_{\mathrm{hop}} < 0.70$；SER 跌 $\le 1.5\ \mathrm{pp}$；缓存 $\ge 80\%$ | 按严重度参与 `L2–L6` 排序 |

> **值班实录：一次由浏览器 AEC 旁路引发的四重告警风暴**
> 网页客服上线后同时爆出打断率 `60%`、ASR 识别出助手台词、上下文频繁截断、延迟超 `1.5 s` 四重红灯。值班工程师先按图 141 在 `L1` 抓 30 秒双声道录音，测得 $\mathrm{ERLE} = 3\ \mathrm{dB} < 10\ \mathrm{dB}$；排查发现 WebAudio 直连 `audioContext.destination` 绕过了 Chromium AEC3 参考，改经 `MediaStreamAudioDestinationNode` 绑定至 DOM `<audio>` 后，ERLE 恢复至 `24 dB`，四条告警同步归零。

---

<a name="sec-22-4"></a>

## 22.4 十二道跨章综合工程诊断题与毕业实战蓝图（E22-01～E22-12）

本节提供 12 道横跨全书第 0～20 章的综合工程诊断题（每级 2 题，覆盖 L1–L6），全部由 [`verify_appendix_b.py`](../codes/chapters/appendix_b/verify_appendix_b.py) 确定性核验并接入统一语义入口 [`scripts/omni_lab.py`](../scripts/omni_lab.py)：

- **按单题复现 12 道正文诊断题**：运行 `.venv/bin/python scripts/omni_lab.py run E22-01 --trace`，等价于直调 `.venv/bin/python -m codes.chapters.appendix_b.verify_appendix_b --exercise E22-01 --trace`，与 `E22-01..E22-12` 严格 1:1 解耦；
- **按值班排障卡联测 8 张复合卡**：运行 `.venv/bin/python scripts/omni_lab.py run C01 --trace`，等价于 `--triage-card C01 --trace`；8 张卡映射为 `C01→01/02`、`C02→03/04`、`C03→05/06`、`C04→07/08`、`C05→09`、`C06→10`、`C07→11`、`C08→12` 与 12 案排障总验；
- **清单索引说明**：直接运行 `omni_lab.py run appendix_b --list` 显示向后兼容的 8 卡索引（末尾附 8 卡→12 题映射），查看纯 `C01..C08` 清单可加 `--triage-card --list`。

| 练习阶梯 | 正文题号（`--exercise` 1:1） | 值班排障卡（`--triage-card`） | 核心排查主题与跨章串联 |
|---|---|---|---|
| **[T1 热身] 热身直觉** | [E22-01](#e22-01)、[E22-02](#e22-02)、[E22-08](#e22-08) | `C01`（`01/02`）、`C04`（`08`） | AEC 残余回声功率、蓝牙/PSTN 擦音墙、TTS 单指标剪刀差 |
| **[T2 推导] 手算推导** | [E22-04](#e22-04)、[E22-05](#e22-05)、[E22-07](#e22-07)、[E22-09](#e22-09)、[E22-12](#e22-12) | `C02`（`04`）、`C03`（`05`）、`C04`（`07`）、`C05`（`09`）、`C08`（`12`） | 互补 Hann OLA、TMRoPE 漂移、GRPO 坍塌与 CoT、幻影围栏、$O(K^2)$ 账单 |
| **[T3 实验] 代码实验** | [E22-03](#e22-03)、[E22-06](#e22-06)、[E22-10](#e22-10) | `C02`（`03`）、`C03`（`06`）、`C06`（`10`） | 声调音分 RMSE、15 min 滑窗 KV/RoPE 平移、五阶段尾延迟方差分解 |
| **[T4 系统] 系统设计** | [E22-11](#e22-11) | `C07`（`11`） | H100 带宽并发上限与三子系统异构混合精度分配 |

<a name="sec-22-4-1"></a>

### 22.4.1 Layer 1～Layer 3 跨章诊断题（E22-01～E22-06）

<a id="e22-01"></a>

#### E22-01：`[T1 热身]` Layer 1 · 客户端 AEC 旁路自我打断与上游优先归因

**题目**：下行播音参考功率 $P_{\mathrm{ref}} = 1.0$（$0\ \mathrm{dB}$），上行 VAD 门限 $\theta_{\mathrm{vad}} = 0.05$（$-13\ \mathrm{dB}$）。按式 `(22-1)` 比较健康 AEC（$\mathrm{ERLE}=24\ \mathrm{dB}$）与浏览器旁路（$\mathrm{ERLE}=3\ \mathrm{dB}$）的残余回声功率 $P_{\mathrm{echo}}$；若监控同时报 $60\%$ 回馈误打断率，归因引擎应锁定哪一层？

<details>
<summary>提示</summary>

- **解题要点**：功率衰减按 $10^{-\mathrm{ERLE}/10}$ 计算，每减 10 dB 缩 10 倍，3 dB 仅缩一半。
- **常见误区**：见 $60\%$ 误打断直奔 L5 调阈值——按图 84(a) 与 L1 硬抢占原则，须先修物理回声。

</details>

<details>
<summary>关键一步</summary>

健康 AEC：$P_{\mathrm{echo}} = 10^{-2.4} \approx 0.003981 < 0.05$（不触发 VAD）；AEC 旁路：$P_{\mathrm{echo}} = 10^{-0.3} \approx 0.501187 > 0.05$（超门限逾 10 倍持续自激）。

</details>

<details>
<summary>最终答案</summary>

上游物理硬抢占将根因锁定为 `L1_ACOUSTIC_CLIENT / AEC_REFERENCE_BYPASS`。运行 `omni_lab.py run E22-01 --trace` 或 `run C01 --trace` 验证。

</details>

<a id="e22-02"></a>

#### E22-02：`[T1 热身]` Layer 1 · 蓝牙 HFP 与 PSTN 3.4 kHz 擦音能量墙

**题目**：构造含 $400 / 1{,}200\ \mathrm{Hz}$ 元音峰与 $5{,}200 / 6{,}400\ \mathrm{Hz}$ 清擦音峰的 $24\ \mathrm{kHz}$ 测试语音，按式 `(22-1)` 计算 $4.0\sim 7.5\ \mathrm{kHz}$ 擦音带在 WebRTC（$24\ \mathrm{kHz}$）、mSBC（$16\ \mathrm{kHz}$）与 HFP/PSTN G.711（$3.4\ \mathrm{kHz}$）三种链路下的保留比 $\eta_{\mathrm{fric}}$。

<details>
<summary>提示</summary>

- **解题要点**：比较擦音带 $[4.0, 7.5]\ \mathrm{kHz}$ 与三种链路有效截止频率（12 / 7.0 / 3.4 kHz）。
- **常见误区**：把 8 kHz 采样率误当有效带宽 8 kHz——G.711 带通上限仅 3.4 kHz。

</details>

<details>
<summary>关键一步</summary>

| 音频传输链路 | 有效带宽上限 | $4.0\sim 7.5\ \mathrm{kHz}$ 擦音保留比 | 听感与 ASR 后果 |
|---|---|---|---|
| WebRTC 全宽带（$24\ \mathrm{kHz}$） | $12.0\ \mathrm{kHz}$ | $100.00\%$ | 清擦音完整无损 |
| 蓝牙 mSBC（$16\ \mathrm{kHz}$） | $7.0\sim 8.0\ \mathrm{kHz}$ | $99.94\%$ | 高频擦音几乎全保留 |
| 蓝牙 HFP / PSTN（$8\ \mathrm{kHz}$） | $3.4\ \mathrm{kHz}$ | $0.00\%$ | `/s, f, sh/` 彻底抹零 |

</details>

<details>
<summary>最终答案</summary>

$3.4\ \mathrm{kHz}$ 截断严格低于 $4.0\ \mathrm{kHz}$ 下界，令清擦音能量精确归零，引擎归因为 `L1_ACOUSTIC_CLIENT / HFP_OR_PSTN_NARROWBAND`。

</details>

<a id="e22-03"></a>

#### E22-03：`[T3 实验]` Layer 2 · 超低码率单码本声调基频坍塌诊断

**题目**：取 $u=n/19$（$n=0,\ldots,19$），普通话阴平（55）、阳平（35）、上声（214）、去声（51）四条 $f_0$ 轨迹（Hz）依次为 $220$、$150+85u$、$165-65\sin(\pi u)+15u$、$250-120u$（80 点均值 $\bar f_0\approx 183.9446\ \mathrm{Hz}$）。1 码本重构为 $0.85\bar f_0 + 0.15 f_0$。按式 `(22-2)` 对比 1 码本与 Split-RVQ 的 $\mathrm{RMSE}_{\mathrm{cents}}$、倍数与四声自匹配数（单题运行 `--exercise E22-03` 或 `omni_lab.py run E22-03 --trace`；联测 L2 值班卡用 `--triage-card C02`）。

<details>
<summary>提示</summary>

- **解题要点**：回顾[第 3 章 `E03-20`](03_neural-codecs-tokenizers.md#e03-20)。每半音 100 音分、每八度 1,200 音分；整体移调轮廓仍在，拉平曲线则丢走向信息。
- **常见误区**：只看英语 WER/UTMOS，漏检汉语四声混淆。

</details>

<details>
<summary>关键一步</summary>

| 编解码架构 | 基频音分误差 $\mathrm{RMSE}_{\mathrm{cents}}$ | 相对误差倍数 | 四声模板自匹配 |
|---|---|---|---|
| 1 码本纯语义瓶颈 | $357.96\ \mathrm{cents}$ | $16.80\times$ | $2 / 4$（严重混淆） |
| Split-RVQ 声学保真 | $21.31\ \mathrm{cents}$ | $1.00\times$ | $4 / 4$（精准辨识） |

</details>

<details>
<summary>最终答案</summary>

单码本误差 $357.96\ \mathrm{cents}$（约 3.6 个半音）致两声匹配错位，是 Split-RVQ（$21.31\ \mathrm{cents}$）的 $16.80\times$，触发 `L2_FRONTEND_CODEC_VOCODER / CODEC_TONAL_F0_COLLAPSE`（注：模板自匹配不等同人耳主观阈值）。

</details>

<a id="e22-04"></a>

#### E22-04：`[T2 推导]` Layer 2 · 流式声码器块边界爆音与互补 Hann OLA 消噪

**题目**：$24\ \mathrm{kHz}$ 流式声码器每块 $80\ \mathrm{ms}$（$1{,}920$ 采样）无状态拼接，交界处发生 $180^\circ$ 相位翻转（$+0.85 \to -0.85$）。按式 `(22-2)` 计算硬拼接跳变与 $\mathrm{Click}_{\mathrm{dB}}$，并对比施加 $10\ \mathrm{ms}$（$240$ 采样）互补 Hann 窗（$w_{\mathrm{in}}[n]=\sin^2(\frac{\pi n}{2L_{\mathrm{ola}}}),\ w_{\mathrm{out}}+w_{\mathrm{in}}\equiv 1$）后的最大步长、缩减倍数与超额台阶电平。

<details>
<summary>提示</summary>

- **解题要点**：直接跳变为 $1.70$，幅值分贝用 $20\log_{10}(1.70)$；互补 Hann 窗把一次突变平摊到 240 步。
- **常见误区**：幅值差误套 $10\log_{10}$ 算出错误的 $+2.30\ \mathrm{dB}$。

</details>

<details>
<summary>关键一步</summary>

硬拼接台阶 $|\Delta y_{\mathrm{naive}}| = 1.7000 \implies \mathrm{Click}_{\mathrm{dB}} = 20\log_{10}(1.70) \approx +4.61\ \mathrm{dB}$。

</details>

<details>
<summary>最终答案</summary>

施加 10 ms 互补 Hann OLA 后，过渡带最大相邻差降至 $0.04697$（缩减 $36.19\times$），相对连续正弦基线超额步长低至 $-54.04\ \mathrm{dB}$。引擎告警 `L2_FRONTEND_CODEC_VOCODER / VOCODER_CHUNK_BOUNDARY_CLICK`。

</details>

<a id="e22-05"></a>

#### E22-05：`[T2 推导]` Layer 3 · 多流延迟模式与 3D TMRoPE 音画时钟漂移预算

**题目**：（1）在 $f_r = 12.5\ \mathrm{Hz}$（$80\ \mathrm{ms}$/步）、$Q = 8$、$4.0\ \mathrm{s}$（50 帧）下，对比 MusicGen 阶梯延迟（$\Delta_q=q-1$）与 Moshi 单步延迟的附加延迟与总步数。（2）在 $40\ \mathrm{ms}$ 网格与 $2\ \mathrm{FPS}$ 视频（10 帧覆盖 5 s）上，按式 `(22-3)` 对比向下取整（12 格/帧）与四舍五入的最大漂移，对照 EBU R37（60 ms）归因。

<details>
<summary>提示</summary>

- **解题要点**：阶梯模式末层滞后 $Q-1=7$ 步；向下取整每帧单向亏 0.5 格（20 ms），9 个间隔线性累积 180 ms。
- **常见误区**：把每帧 20 ms 截断误差当成互不累积的小噪声。

</details>

<details>
<summary>关键一步</summary>

（1）MusicGen 附加延迟 $7\times 80 = 560.0\ \mathrm{ms}$（总 57 步）；Moshi 缩至 $80.0\ \mathrm{ms}$。（2）由式 `(22-3)` 得第 9 步累积漂移 $\Delta t_{\mathrm{skew}}(9) = 20 \times 9 = 180.0\ \mathrm{ms} > 60\ \mathrm{ms}$。

</details>

<details>
<summary>最终答案</summary>

向下取整 5 s 内击穿 EBU R37 窗口 3 倍；改按墙钟毫秒精确四舍五入后最大偏差锁死在半格 $20.0\ \mathrm{ms}$。引擎归因为 `L3_BACKBONE_KV_TMROPE / TMROPE_MULTICLOCK_DRIFT`。

</details>

<a id="e22-06"></a>

#### E22-06：`[T3 实验]` Layer 3 · 长对话双流 KV 显存核算与滑窗 RoPE 后缀平移

**题目**：7B GQA 主干（$L_{\mathrm{lyr}}=32,\ n_{\mathrm{kv}}=8,\ d_k=128$，FP16，单 token `128 KiB`）。（1）核算 $15\ \mathrm{min}$（$900\ \mathrm{s}$）在 $50\ \mathrm{Hz}$ 与 $12.5\ \mathrm{Hz}$ 下的 KV 显存（$\mathrm{GiB}$）。（2）$\theta_{\mathrm{base}}=10^6$、原键 3,600、查询 3,999（滞后 399），丢弃 500 个旧 token 后对比执行 `-500` 后缀 RoPE 平移与遗漏平移的点积误差。

<details>
<summary>提示</summary>

- **解题要点**：用 $1024^2\ \mathrm{KiB/GiB}$ 换算二进制显存；滑窗删 500 键后须同步左移 `-500` 保持相对滞后 399 不变。
- **常见误区**：误用 $10^6$ 换算 `GiB`，或删 KV 后忘调 `seq_add(-500)`。

</details>

<details>
<summary>关键一步</summary>

$$
\mathrm{KV}_{50\ \mathrm{Hz}} = \frac{900 \times 50 \times 128}{1024^2} \approx 5.4932\ \mathrm{GiB}, \qquad \mathrm{KV}_{12.5\ \mathrm{Hz}} = \frac{5.4932}{4} \approx 1.3733\ \mathrm{GiB}.
$$

</details>

<details>
<summary>最终答案</summary>

12.5 Hz 将长对话 KV 压低 $4\times$。滑窗淘汰后同步执行 `-500` 后缀平移（键移至 3,100、查移至 3,499），点积误差仅 $7.15 \times 10^{-14}$；漏平移则畸变高达 $1.9429$，触发 `L3_BACKBONE_KV_TMROPE / KV_PRESSURE_OR_ROPE_SHIFT_BUG`。

</details>

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab02_delay_pattern_tmrope.html?embed=1" data-sim-title="Lab 2 互动微模拟器：多流延迟模式与 3D TMRoPE 音画时钟漂移诊断">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Lab 2 排障卡 C03 联动——多流延迟模式与 3D TMRoPE 时钟漂移复现
      <span class="sim-embed-sub">对照 E22-05 与 E22-06，切换 MusicGen/Moshi 延迟偏移，观察 40 ms 物理网格整数截断如何击穿 EBU R37 口型窗</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/lab02_delay_pattern_tmrope.html">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<a name="sec-22-4-2"></a>

### 22.4.2 Layer 4～Layer 6 跨章诊断题（E22-07～E22-12）

<a id="e22-07"></a>

#### E22-07：`[T2 推导]` ★ Layer 4 · Audio-CoT 注意力稀释与 GRPO 零方差坍塌联合诊断

**题目**：（1）GRPO 组大小 $G=8$，按式 `(22-4)` 算均衡题（$p=0.50$）与偏斜题（$p=0.95$）的零方差坍塌率。（2）输入音频 $N_{\mathrm{aud}}=100$，按式 `(22-4)` 对比短链（$L_{\mathrm{cot}}=40$）与长链（$L_{\mathrm{cot}}=900$）下的音频注意力占比 $\alpha_{\mathrm{aud}}$ 及归因码。

<details>
<summary>提示</summary>

- **解题要点**：组内零方差当且仅当全对（$p^G$）或全错（$(1-p)^G$）；等权占比为 $N_{\mathrm{aud}}/(N_{\mathrm{aud}}+L_{\mathrm{cot}})$。
- **常见误区**：漏加全错项 $(1-p)^G$，在 $p=0.50$ 时少算一半。

</details>

<details>
<summary>关键一步</summary>

$P_{\mathrm{collapse}}(0.50, 8) = 2\times 0.5^8 \approx 0.78\%$；$P_{\mathrm{collapse}}(0.95, 8) = 0.95^8 + 0.05^8 \approx 66.34\%$。

</details>

<details>
<summary>最终答案</summary>

题库偏斜令近三分之二采样组优势归零；音频注意力从短链 $100/140 \approx 71.43\%$ 跌至长链 $100/1000 = 10.00\%$，触发 `L4_ALIGNMENT_RL_HALLUCINATION / GRPO_ZERO_VARIANCE_COLLAPSE`。

</details>

<a id="e22-08"></a>

#### E22-08：`[T1 热身]` ★ Layer 4 · TTS 单指标 reward hacking 与红线 2 复合告警

**题目**：某 TTS 强化学习实验仅以冻结 ASR 离线 WER 作单一奖励：WER 由 $17.73\%$ 降至 $2.87\%$，真人盲听韵律 MOS 却由 $4.15$ 跌至 $3.27$。计算两项差值并说明触发红线 2 告警的机理与根治手段。

<details>
<summary>提示</summary>

- **解题要点**：分别做减法观察代理分暴涨、盲听暴跌的反向剪刀差。
- **常见误区**：仅凭离线 WER 看板自动发版，把呆板念经模型当 SOTA 上线。

</details>

<details>
<summary>关键一步</summary>

$\Delta\mathrm{WER} = 2.87\% - 17.73\% = -14.86\ \mathrm{pp}$，但盲听 MOS 同时跌落 $\Delta\mathrm{MOS} = 0.88$ 分。

</details>

<details>
<summary>最终答案</summary>

满足 $\Delta\mathrm{WER} < -3.0\ \mathrm{pp}$ 且韵律跌幅 $> 0.35$，立即触发红线 2 告警 `L4_ALIGNMENT_RL_HALLUCINATION / REWARD_HACKING_PROSODY_COLLAPSE`。根治须接入多维韵律/情感复合奖励、收紧 KL 锚定并做盲听把关。

</details>

<a id="e22-09"></a>

#### E22-09：`[T2 推导]` ★ Layer 5 · 幻影上下文回滚与 `TaskLedger` 代际围栏

**题目**：（1）流式 TTS 以 $\mathrm{RTF}_{\mathrm{tts}}=0.15$ 预生成，用户在第 $t_{\mathrm{barge}}=0.90\ \mathrm{s}$ 打断，按式 `(22-5)` 算后台生成总时长与幻影占比 $\rho_{\mathrm{phantom}}$。（2）主目标改口令代际推进至 $g=2$，先后抵达旧主任务（$r=1$）、只读旁路 `"Baggage 23 kg"`（$b_{\mathrm{fork}}=1$）与新主任务 `"Wednesday nonstop"`（$r=2$），按式 `(22-5)` 判放行结果。

<details>
<summary>提示</summary>

- **解题要点**：播完 $0.90\ \mathrm{s}$ 时后台已生成 $0.90 / 0.15 = 6.0\ \mathrm{s}$；代际围栏按 $(b_{\mathrm{fork}}=1) \lor (r=g_j)$ 放行。
- **常见误区**：把只读旁路也随主目标改口误拦截。

</details>

<details>
<summary>关键一步</summary>

后台吐出 $6.00\ \mathrm{s}$ 而用户仅听 $0.90\ \mathrm{s}$，未播幻影占比 $\rho_{\mathrm{phantom}} = 1 - 0.15 = 85.00\%$（后 $5.10\ \mathrm{s}$ 必须按实播位点截断）。

</details>

<details>
<summary>最终答案</summary>

代际围栏拦截 $1$ 条过时主回调（$r=1$），放行合法旁路 `"Baggage 23 kg"` 与新代际 `"Wednesday nonstop"`。引擎归因为 `L5_DUPLEX_ROLLBACK_TRANSPORT / BARGEIN_ROLLBACK_OR_STALE_TOOL_RACE`。

</details>

<a id="e22-10"></a>

#### E22-10：`[T3 实验]` ★ Layer 5 · 五阶段级联 vs. 原生全双工 V2V 尾延迟蒙特卡洛归因

**题目**：$N=4{,}000$ 次固定种子对数正态仿真，五阶段中位数与对数标准差为 VAD（`380 ms, 0.22`）、ASR（`160 ms, 0.25`）、LLM（`260 ms, 0.35`）、TTS（`140 ms, 0.25`）、网络（`60 ms, 0.30`）。比较级联与原生全双工的 $p50/p95/p99$、按式 `(22-6)` 拆解的方差占比及 $p95$ 加速比。

<details>
<summary>提示</summary>

- **解题要点**：独立相加时方差可加、分位数不可加；对照图 84(b) 识别头号方差源。
- **常见误区**：见全双工网络方差占 72.8% 误以为网络更差——实为总方差骤降所致。

</details>

<details>
<summary>关键一步</summary>

| 语音交互架构 | 阶段 $p50$ 之和 | 端到端 $p50$ | 端到端 $p95$ | 端到端 $p99$ |
|---|---|---|---|---|
| 五阶段级联管线 | $1{,}001.8\ \mathrm{ms}$ | $1{,}025.7\ \mathrm{ms}$ | $1{,}297.0\ \mathrm{ms}$ | $1{,}445.3\ \mathrm{ms}$ |
| 原生全双工 S2S | — | $322.8\ \mathrm{ms}$ | $363.3\ \mathrm{ms}$ | $383.3\ \mathrm{ms}$ |

</details>

<details>
<summary>最终答案</summary>

级联方差占比：LLM `46.9%`（`46.88%`）、VAD `35.6%`（`35.63%`）、ASR `8.3%`（`8.35%`）、TTS `6.3%`（`6.27%`）、网络 `1.9%`（`1.85%`，五项和 `98.98%`，余差源于有限样本协方差），前两项占逾 `82.5%`。全双工将 $p95$ 压缩 $3.57\times$ 稳居 `400 ms` 以内，引擎归因为 `L5_DUPLEX_ROLLBACK_TRANSPORT / V2V_TAIL_LATENCY_AMPLIFICATION`。

</details>

<a id="e22-11"></a>

#### E22-11：`[T4 系统]` ★ Layer 6 · H100 带宽并发上限与三子系统异构混合精度分配

**题目**：（1）单卡 H100（$B_{\mathrm{HBM}}=3.35\ \mathrm{TB/s}$，利用率 `75%`）以 $f_r=12.5\ \mathrm{Hz}$ 服务 `8,192` token 对话，比较 7B FP16（权重 `14 GB`、KV `1.0 GiB`）与 30B-A3B MoE FP8（单请求激活 `3.3 GB`、KV `0.5 GiB`）的并发上限 $C_{\max}$。（2）三子系统海森敏感度 $\mathbf{h}=[1,20,2000]$，扰动按 $\sum h_l 4^{-b_l}$ 估算，比较均匀 4-bit 与异构 `[4,8,16]` 的总扰动降幅。

<details>
<summary>提示</summary>

- **解题要点**：单步 `80 ms` 预算 `201.0 GB`；注意将 `GiB` 换算为十进制 `GB` 保持同口径。
- **常见误区**：忽略大批量均匀路由会激活全部 `30 GB` MoE 权重。

</details>

<details>
<summary>关键一步</summary>

7B FP16：$C_{\max}=\lfloor (201.0-14.0)/1.07374 \rfloor = 174$ 路；3.3B 激活 MoE FP8：$C_{\max}=\lfloor (201.0-3.3)/0.53687 \rfloor = 368$ 路（大批量全专家激活约 `318` 路）。

</details>

<details>
<summary>最终答案</summary>

$\mathcal{D}_{\mathrm{unif}} = 2021/256 \approx 7.894531$，$\mathcal{D}_{\mathrm{hetero}} = 1\cdot 4^{-4}+20\cdot 4^{-8}+2000\cdot 4^{-16} \approx 0.004212$，异构量化将失真压降 $1{,}874.3\times$（防 `QUANT_LEXICAL_BLINDSPOT_OR_VOCODER_CLIFF`）。

</details>

<a id="e22-12"></a>

#### E22-12：`[T2 推导]` ★ Layer 6 · 前缀缓存失效 $O(K^2)$ 账单爆炸与自建 GPU 盈亏平衡点

**题目**：（1）$K=20$ 轮、总长 `10 min` 通话每轮新增 $\Delta N=750$ 音频输入与 $N_{\mathrm{out}}=300$ 输出，单价（每百万 token）新输入 `32`、缓存 `0.40`、输出 `64` 美元。按式 `(22-7)` 算命中与失效的分钟成本及倍数。（2）商业均价 `0.045`、自建边际 `0.005` 美元/分钟，月固定支出 `18,000` 美元，按式 `(22-8)` 求 $M^*$。

<details>
<summary>提示</summary>

- **解题要点**：20 轮总重放 $20\times 21/2 = 210$ 份（20 份新、190 份历史前缀），总额除以 $10^6$ 再除以 `10 min`。
- **常见误区**：系统提示里塞动态时间戳，看似只多 5 token 却击穿全部 190 份前缀缓存。

</details>

<details>
<summary>关键一步</summary>

缓存命中：`0.0921` 美元/分钟；缓存击穿：`0.5424` 美元/分钟，暴涨 `5.89×`（触发 `QUADRATIC_PREFIX_CACHE_MISS_BILL_SHOCK`）。

</details>

<details>
<summary>最终答案</summary>

由式 `(22-8)` 得自建盈亏平衡点 $M^* = 18{,}000 / (0.045 - 0.005) = 450{,}000.0\ \mathrm{min/month}$。此外，`verify_appendix_b.py` 在本题同步校验六级排障引擎 12 个标准故障快照，层级准确率与层级-故障码联合准确率均为 `12/12`（100%）。

</details>

下表汇总 12 道综合诊断题的定量核验锚点（全部章号与现行 26 篇目录一致）：

| 题号 | 归属层级 | 跨章范围 | 核心定量核验结果 | 归因故障码 |
|---|---|---|---|---|
| `E22-01` | Layer 1 | Ch 10, Ch 18 | 残余回声 `0.0040` vs. `0.5012`（越门限自打断） | `AEC_REFERENCE_BYPASS` |
| `E22-02` | Layer 1 | Ch 4, 7, 10 | 擦音保留比：WebRTC `100%` / mSBC `99.94%` / HFP `0%` | `HFP_OR_PSTN_NARROWBAND` |
| `E22-03` | Layer 2 | Ch 3 §3.3.4 | 四声 $f_0$ 误差：`357.96` vs. `21.31 cents`（`16.8×`） | `CODEC_TONAL_F0_COLLAPSE` |
| `E22-04` | Layer 2 | Ch 3, Ch 14 | 边界跳变 `1.70` → OLA `0.047`（降幅 `36.19×`） | `VOCODER_CHUNK_BOUNDARY_CLICK` |
| `E22-05` | Layer 3 | Ch 6, Ch 19 | TMRoPE 截断 5 s 漂移 `180 ms` vs. 四舍五入 `20 ms` | `TMROPE_MULTICLOCK_DRIFT` |
| `E22-06` | Layer 3 | Ch 6, Ch 14 | 15 min KV `5.49` vs. `1.37 GiB`；RoPE 平移误差 `7.15e-14` | `KV_PRESSURE_OR_ROPE_SHIFT_BUG` |
| `E22-07` | Layer 4 | Ch 7, Ch 13 | GRPO $p=0.95$ 坍塌 `66.34%`；长 CoT 音频注意力跌至 `10%` | `GRPO_ZERO_VARIANCE_COLLAPSE` |
| `E22-08` | Layer 4 | Ch 5, 13, 15 | WER 降 `14.86 pp` 但 MOS 崩 `-0.88`（红线 2 告警） | `REWARD_HACKING_PROSODY_COLLAPSE` |
| `E22-09` | Layer 5 | Ch 9, Ch 10 | 幻影 token 占比 `85.0%`；代际围栏拦截 `1` 条过时回调 | `BARGEIN_ROLLBACK_OR_STALE_TOOL_RACE` |
| `E22-10` | Layer 5 | Ch 9, Ch 10 | 级联 `p95=1297 ms`（LLM `46.9%` + VAD `35.6%`）vs. 全双工 `363 ms` | `V2V_TAIL_LATENCY_AMPLIFICATION` |
| `E22-11` | Layer 6 | Ch 3, Ch 14 | H100 并发 `174` → `368 路`；异构量化失真降 `1874.3×` | `QUANT_LEXICAL_BLINDSPOT_OR_VOCODER_CLIFF` |
| `E22-12` | Layer 6 | Ch 10, Ch 14 | 缓存失效致账单涨 `5.89×`；自建盈亏点 `45 万 min/mo` | `QUADRATIC_PREFIX_CACHE_MISS_BILL_SHOCK` |

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab06_quantization_vram_spatial.html?embed=1" data-sim-title="Lab 6 互动微模拟器：三子系统异构量化声码器试听与显存并发计算器">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Lab 6 H100 并发天花板与三子系统异构量化验证
      <span class="sim-embed-sub">联动排障卡 C07 与实战主线二，实时验证 7B FP16 vs. MoE FP8 并发路数与声码器末层精度护栏</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/lab06_quantization_vram_spatial.html">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<a name="sec-22-4-3"></a>

### 22.4.3 Layer-1 端到端综合实战架构蓝图与四红线验收量表（直连 `HB-07`）

本节提供硬件门槛、双主线 Layer-1 工程规格书、30 分钟冷启动清单与统一**四红线 Pass/Fail 验收量表**，完整 GPU 启动命令直连 **[HB-07 端到端综合实战](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)**：

| 实战硬件档位 | 适用主线 | 硬件与预算要求 | 预计工时（M1→M4） |
|---|---|---|---|
| **Tier 0 · 零 GPU 干跑** | 主线一干跑 + 全部 M1 基线 | 任意 CPU 笔记本，费用 `$0` | 2～4 小时 |
| **Tier 1 · 云端 API 全链路** | 主线一完整 WebRTC Voice Agent | CPU 笔记本 + 约 `$5` Realtime API 额度 | 1～2 天 |
| **Tier 2 · 单卡 GPU 微调** | 主线二 LoRA SFT + 量化部署 | 单卡 RTX 4090（24 GiB）或 A100（80 GiB） | 2～4 天 |

> **前 30 分钟冷启动 Checklist**：
>
> 1. 运行 `.venv/bin/python scripts/omni_lab.py run appendix_b`（或 `run C08 --trace`），确认 12 案排障快照全部命中；
> 2. 打开 **[HB-07](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)** 跑通 Workshop 1 的 Tier 0 零费用本地干跑（验证 `GenerationFence` 与 `PhantomRollbackController`）；
> 3. 按硬件二选一：配置麦克风与 API Key 拉起主线一 WebRTC 通话，或备齐 24 GiB 单卡启动主线二 10 条样本过拟合自检。

#### 实战主线一：亚 400 ms WebRTC 全双工语音智能体（直连 `HB-07 Workshop 1`）

浏览器端用 `AudioWorklet` 采集 PCM，下行经 `MediaStreamAudioDestinationNode` 绑定至 DOM `<audio>` 激活 AEC3；经 WebRTC SFU 接入 `Pipecat` 或 `LiveKit`，并行 `Silero VAD v5` 与 7.6 MiB ONNX `Smart-Turn v3`；慢速工具下沉至异步 **Remote MCP**（350 ms 过渡音 + 3.0 s 心跳 + `Gander` `GenerationFence` 代际围栏）；真实打断时回报已播毫秒戳执行 `conversation.item.truncate` 并清空播放队列。

| 分段链路与取证项 | 工程基线组件与核心防雷机制 | 硬性验收目标（Pass 门禁） | 定位探针与对应章节 |
|---|---|---|---|
| **边缘双声道 V2V 延迟** | WebRTC Opus + 静态前缀缓存 + 流式首包 | $p50 \le 320\ \mathrm{ms}$、**$p95 \le 400\ \mathrm{ms}$**、$p99 \le 550\ \mathrm{ms}$ | 双声道边缘波形打点（Ch 10） |
| **打断停播与回馈穿越** | 五态 FSM + `Smart-Turn v3` + 连续帧门控 | 打断停播 **$\le 250\ \mathrm{ms}$**；短回馈误打断 **$< 5\%$** | 注入 10 次“嗯/对”与 10 次插话（Ch 9） |
| **回声与幻影上下文** | DOM `<audio>` 恢复 AEC3 + 已播毫秒截断 | 单讲 **$\mathrm{ERLE} \ge 20\ \mathrm{dB}$**；幻影泄漏 **$= 0$** | 互相关 ERLE + 历史比对（`E22-01/09`） |
| **异步 MCP 与缓存经济** | `TaskLedger` 代际围栏 $g_j$ + 冻结静态前缀 | 5 次改口旧回调泄漏 **$= 0$**；缓存命中 **$\ge 80\%$** | 并发超时回调 + `cached_tokens` 审计（`E22-12`） |

#### 实战主线二：双语清洗 → `ms-swift` 全模态 LoRA SFT → 四红线审计 → 异构量化部署（直连 `HB-07 Workshop 2`）

1. **数据工程与合规门禁（Ch 11）**：构建 500 条中英双语对话；执行 SNR / DNSMOS 质检、声学 shingle MinHash 去重（清除 Jaccard $\ge 0.80$）及四层许可门禁，拦截 `NC` 与 `GPL-3.0` 污染样本。
2. **`ms-swift` 全模态 LoRA SFT（Ch 12–13）**：基于商用合规基座 `Qwen2.5-Omni-7B`（Apache-2.0，LoRA $r=16$，BF16）或 `Qwen3-ASR-1.7B`，按 **$\rho_{\mathrm{txt}}\approx 0.50$** 混回纯文本防遗忘；启用 DeepSpeed ZeRO-3 时显式设 `ENABLE_AUDIO_OUTPUT=0` 防 Talker 挂起。
3. **四红线与声调上线前审计（Ch 15、Ch 3 §3.3.4、Ch 4 §4.2.5）**：在隔离集与四声探针上联合验收双语 MER、文本退化上限、四声 $f_0$ 精度、配对 CMOS 盲听与原声参考 `SIM-o`。
4. **异构量化与双端 Serving（Ch 14）**：云端用 `vLLM-Omni / SGLang-Omni` 启 FP8 与 Thinker–Talker 解耦；端侧用 `llama.cpp-omni / sherpa-onnx` 降级运行，锁死声码器末两层为 FP16/FP32，并在 10 分钟连续流压测中核验 $\mathrm{RTF}_{\mathrm{hop}}$ 与情感不掉分。

> **可选专项分支（编解码与安全水印审计台）**：可将主线二微调替换为跨至少 3 款开源 Codec（Mimi、Qwen-TTS-12Hz、FSQ 系列）的声调 $f_0$、FOA 空间保真与神经重编码水印存活全维度审计（第 3、15、16、18 章与 `HB-01`/`HB-06`），适用同一验收量表。

#### 统一四红线 Pass/Fail 综合实战验收量表

| 评审维度（锚定红线） | 必测定量指标 | Pass 放行阈值 | Hard Fail 驳回红线 | 最低成本核验探针 |
|---|---|---|---|---|
| **红线 1 · 盲听与声调** | 配对 CMOS 95% 置信下界；四声 $f_0$ RMSE | CMOS 下界 **$\ge -0.10$**；$f_0$ **$< 50\ \mathrm{cents}$** | 仅报 UTMOS 或跨面板拼 MOS；四声漂移 $>100\ \mathrm{cents}$ | 响度对齐盲听 + 四声探针（`E22-03`） |
| **红线 2 · 识别与克隆** | 双语 MER；文本退化；`SIM-o` | MER 改善；文本掉分 **$\le 1.5\ \mathrm{pp}$**；**$\mathrm{SIM\text{-}o} \ge 0.70$** | 混用 `SIM-r` 或未锁单版本文本归一化脚本 | 单版本正规化器 + 原声嵌入（`E21-15`） |
| **红线 3 · 流式延迟** | 帧移 $\mathrm{RTF}_{\mathrm{hop}}$；边缘 $p95\ L_{\mathrm{V2V}}$ | **$\mathrm{RTF}_{\mathrm{hop}} < 0.70$**；Agent **$p95 \le 400\ \mathrm{ms}$** | 除窗长虚报 RTF；仅报均值回避 $p95/p99$ | 10 min 流式压测 + 双声道录音（`E21-08/E22-10`） |
| **红线 4 · 量化与副语言** | 量化 SER 漂移；4～7 kHz 擦音与爆音 | SER 降幅 **$\le 1.5\ \mathrm{pp}$**；无周期咔哒爆音 | 只测干净 WER/chrF 忽略情感掉分，或声码器全 INT4 | 情感探针 + 擦音谱与边界差分（`E22-04/11`） |
| **合规底线（`L01–L29`）** | 五级许可 SBOM；内生水印检出 | **0 个 `NC`/`GPL-3.0`** 污染；重编码水印可检出 | 混入非商用权重/语料/检测器，或缺失水印钩子 | `SOURCES.lock.json` 与 `HB-06` + 重编码检测 |

**四级里程碑交付阶梯**：**M1（零 GPU 基线）**跑通单章核与 `omni_lab.py run appendix_b` 提交架构预算书；**M2（单路原型）**按 `HB-07` 拉起真实推理或微调链路；**M3（反例压测）**注入至少 3 项反例压力（噪声+短回馈、蓝牙 8 kHz、10 min 滑窗淘汰或均匀 4-bit）量化防护收益；**M4（上线评审）**逐项签署上方验收量表、许可表与盈亏平衡测算（式 `(22-7)`～`(22-8)`）。

```bash
.venv/bin/python scripts/omni_lab.py run appendix_b
.venv/bin/python -m codes.chapters.appendix_b.verify_appendix_b --exercise E22-09 --trace
.venv/bin/python -m codes.chapters.appendix_b.verify_appendix_b --triage-card C01 --trace
```
