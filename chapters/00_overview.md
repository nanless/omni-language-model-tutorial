# 全模态与语音语言模型教程 · 导读与导航

🌐 **简体中文** ｜ [English](../chapters_en/00_overview.md)

对着手机轻声说一句“帮我查一下明天的航班”，屏幕尚未亮起，语音助手已经听出你的犹豫停顿，在不到半秒内开口回应。在更复杂的场景里，它还要同时看见摄像头画面、分辨厨房里的水壶鸣叫、听出焦急或反讽语气，并在你临时插话改口时立刻收声。本书从最基础的一维声波采样出发，按零先用后定义的物理因果顺序，讲清语音、通用音频与全模态语言模型的数学原理、训练与强化学习方法，以及实时语音智能体的系统工程。

> **前置与阅读指引**：信息截止日期：2026-12-25。全书 26 篇主文档、8 篇源码手册、268 个锁定上游开源仓、36 套纯 NumPy 内核、338 道练习、39 对章节教学 SVG + 169 张双语插图、18 段真实音频母源 + 9 段独立 LibriVox 切片 + 112 段确定性对照 WAV 与 14 枚离线交互工具（6 个综合实验室 + 8 枚章节微模拟器）均可在普通 CPU 笔记本上零 GPU 运行；模型接口状态、实验版本与实测日期分列标注，引用榜单或核算成本前请核对数据划分与输入条件。
>
> - **首次上手与听觉直觉**：先打开免安装的[实验室 1（压缩码率与失真）](../assets/readme/lab/lab01_mel_rvq_codec.html)与[实验室 4（全双工打断与延迟）](../assets/readme/lab/lab04_duplex_latency_bargein.html)（全部 14 枚离线交互工具见[交互工具总索引](../assets/readme/lab/README.md)），再花 15 分钟跑通[入门前哨](00a_quickstart.md)的第一个纯 NumPy 实验。
> - **零基础逐符号公式读法**：全书 483 组标准编号公式（另含第 15 章 3 组并列式号块，共 486 处真实 `\tag` 显示式）均按固定节奏展开——先讲物理直觉，再逐一列出符号含义与单位，随后用极小手算例代入验算并写明失效边界；配合 39 对教学 SVG 与 14 套浏览器工具，遇到推导卡壳时可先看图与手算数字再回头读式子。
> - **三大高频工具入口**：随读随查的[互动白话词典（glossary.html）](../site/glossary.html)（含源码版[151 词双语术语表](../docs/glossary.md)）；截至 2026-12-25 的[全景生态与三轨成本看板（ecosystem.html）](../site/ecosystem.html)，涵盖 268 仓许可体检、7 组同口径前沿基准（SOTA，当前公开最优水平）矩阵与停服/三轨计费；以及统一语义实验命令 `python3 scripts/omni_lab.py list`。

![全书知识接力全景图：从 16 kHz 声波到实时全双工 Voice Agent](../figures/svg/svg_overview_roadmap.svg)

读上方知识接力全景图时，按三个问题快速建立坐标：

- **看哪条线**：从左到右按实线箭头看直接前置依赖，虚线箭头表示按需联动；底部的青色提示条概括了 Track A（周末速览与工程选型）、Track B（零基础核心主线）、Track C（DSP / LLM 精准直通）与 Track D（前沿深研与全栈复现）四条典型路径，完整章节范围以[第 3 节](#sec-3)选轨表为准。
- **分层是什么**：顶栏五色图例区分五类主题（信号与表征、编解码与主干、理解与前沿、实时与部署、对齐与安全门禁），四列按物理因果依次推进；12 张章节卡片右下角的徽章分别标明数学关卡（`关卡 1A / 1B`、`关卡 2a`、`关卡 2b`、`关卡 3 扩展`）或章节主题定位（如 `入口导航`、`50 → 12.5 Hz`、`核心骨架`、`理解 + 生成`、`实时工程`、`对齐优化`、`低延迟上线`、`上线门禁`）。
- **帮你解决什么选课问题**：确认自己关心哪一列即可按轨切入——走 **Track A** 做语音智能体落地与选型时，按 `00a` → 第 0 章关卡 1A 直觉 → 第 1、9～10、`11.2`、`14.2～14.3`、15 章推进；做编解码或主干研发时沿 **Track B**（第 0～16 章）或 **Track C**（`2～4 周` 精准直通）推进，无需一开始硬啃前沿专题。

---

<a name="sec-1"></a>

## 1. 这是一份什么样的教程：三大底层矛盾与延迟口径

传统语音助手把“语音识别（ASR）→ 文本大模型（LLM）→ 语音合成（TTS）”三段串联，交互节奏像拿对讲机对话：你说完停住，系统听写、思考再念出来，既把语气、笑声、停顿和环境声压成纯文字，也叠加出超过一秒的串行等待。现代语音、音频与全模态语言模型的核心任务，是打通连续声波与离散语义推理之间的三道鸿沟。下方图 0 由仓库零 GPU 入门脚本按固定种子算得，把这三组底层矛盾画在同一画布上：

![图0 模态速率鸿沟、RVQ 比特率失真与全双工延迟对比](../figures/fig00_omni_overview.png)

从左到右读图 0，重点核对三处刻度与拐点：

- **（a）对数横轴上的 6,000 倍速率鸿沟**：每一大格代表 10 倍差距。图中自上而下依次压缩语音序列——24 kHz 原始脉冲编码调制波形（`PCM`，即麦克风按固定频率采下的数字序列）每秒 24,000 点；对数梅尔频谱（`Log-Mel`，按人耳听觉刻度压缩的时频图）压到 100 帧/秒（100 Hz）；自监督学习编码器（`SSL`，从海量无标注语音自学特征的编码器）为 50 帧/秒；神经编解码器（`Codec`，把声波压缩成离散编号再还原回声波的网络）降到 12.5 帧/秒（12.5 Hz），但仍约是人类口语（约 4 tok/s，即每秒生成的离散文本 token 数）的三倍。压缩这段落差是第 2～3 章的主题。
- **（b）残差向量量化（RVQ）的边际收益递减**：图中 `RVQ` 指残差向量量化，先用第一级有限码本粗略近似语音特征，再用后续层级逐级修补上一级剩下的误差；纵轴 `SNR` 为信噪比，单位分贝（`dB`），数值越高表示重建越接近原声、越保真；横轴 `bps` 为比特每秒。实验在同一段 2.56 秒四元音合成语音上以 25 Hz 帧率量化，每级码本大小 `K=4`（每个码字需 `log2(4) = 2` 比特编号），串联 `Q=1..4` 层；单层码率由 `25 Hz × 1 × log2(4) = 50 bps` 算得，每增一层叠加 50 bps。`Q=1`（50 bps）只留住粗轮廓，重建 SNR 仅 3.35 dB；升到 `Q=2`（100 bps）跃升 +2.97 dB 至 6.32 dB，`Q=3`（150 bps）达 7.98 dB，再升到 `Q=4`（200 bps）增幅收窄为 +1.45 dB（达 9.43 dB）。越往后每多一层越费算力、听感边际增幅越小。
- **（c）以 200 ms 人类自然停顿虚线为尺**：传统级联管线依次等待语音活动检测与说话结束判断（`VAD/EOT`，300 ms）、语音识别（`ASR`，200 ms）、大模型首词延迟（`TTFT`，发出输入到吐出首词的耗时，350 ms）、语音合成（`TTS`，220 ms）与网络缓冲（80 ms），分段之和达 `1,150 ms`（约 200 ms 停顿的 5.75 倍）；原生全双工端到端语音到语音（`S2S`，音频直进直出、不经过文字中转）按因果帧并行推进，总延迟压至 `320 ms`（快 3.59 倍），已贴近面对面交谈节奏。

> **失效边界**：图 0 曲线基于受控合成元音，仅用于隔离码率与误差关系；真实模型榜单与实测条件见[第 15 章](15_evaluation-benchmarks-selection.md)、[HB-06](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)和[全景生态看板](../site/ecosystem.html)，不宜直接替代真实选型。

全书端到端语音往返延迟（V2V）统一采用下表三档口径，P95（95% 的请求都能落在此耗时以内）长尾分析见[第 10 章](10_voice-agent-engineering.md#sec-10-1)与[附录 B](22_appendix-guide.md#sec-22-3)。图 0(c) 的 `1,150 ms` 比第 10 章串行分段中位数之和 `785 ms` 高 `365 ms`，因前者计入保守静音等待及网络/排队长尾预算，后者为单段中位数直接相加：

| 延迟档位 | 代表总延迟 | 直观体感与系统特征 | 主要引用章节 |
|---|---|---|---|
| **传统未优化级联** | `1,150 ms`（含网络/排队长尾预算；串行分段中位数之和 `785 ms`，相差 `365 ms`） | 类似对讲机：保守静音等待叠加串行转写与合成，停顿感明显 | 图 0、`00a`、第 1、10 章 |
| **优化投机级联** | `370～410 ms` | 借助语义端点预测、大模型抢跑生成与子句流式合成明显提速 | 第 1 章、第 10 章 |
| **原生全双工 S2S（端到端语音到语音）** | 机内 `240 ms`，含 `80 ms` 网络缓冲后 `320 ms` | 类似打电话：音频直进直出、因果双流边听边说，逼近人类约 `200 ms` 节拍 | 图 0、`00a`、第 1、9～10 章 |

---

<a name="sec-2"></a>

## 2. 全书 26 篇主文档、8 篇实战手册与工具体系

全书分两层：**26 篇主文档**聚焦原理、零跳步推导、手算例与失效边界，章号即零基础顺读顺序；**8 篇实战手册（`HB-00`–`HB-07`）**承载多卡 GPU 训练配方与工程落地，配套 36 套纯 NumPy 内核（58 个源码文件）与 18 段真实音频母源 + 9 段独立 LibriVox 切片 + 112 段确定性对照 WAV。

| 阶段与篇号 | 文档与前置要求 | 配图（169 编号图 + 39 SVG） | 读完能解决什么问题 |
|---|---|---|---|
| 阶段 0 · 导读 | [`00_overview.md`](00_overview.md)（无前置） | 2 张编号图 + 1 张教学 SVG | 看清三大底层矛盾、选定阅读轨道并直达词典、生态看板与实验入口 |
| 阶段 0 · 前哨 | [`00a_quickstart.md`](00a_quickstart.md)（无前置） | 1 张编号图 + 1 张教学 SVG | 15 分钟配好零 GPU 环境，亲耳试听反例并跑通四元音波形与延迟实验 |
| 阶段 0 · 第 0 章 | [`00_math-foundations.md`](00_math-foundations.md)（线性通关） | 8 张编号图 + 3 张教学 SVG | 补齐关卡 1A～1B 采样、分贝、熵、短时傅里叶与梅尔谱（STFT/Mel）、卷积感受野、分组注意力（GQA）与旋转位置编码（RoPE）基石 |
| 阶段 0 · 第 1 章 | [`01_problem-definition.md`](01_problem-definition.md)（关卡 1A） | 5 张编号图 + 1 张教学 SVG | 界定五类语音模型边界、算清 6,000 倍速率鸿沟与六大范式及“语音税” |
| 阶段 1 · 第 2 章 | [`02_acoustic-frontends-ssl.md`](02_acoustic-frontends-ssl.md)（关卡 1B） | 8 张编号图 + 1 张教学 SVG | 追踪波形到连续特征的张量变换，分辨语音/音频 SSL 分工与保序投影适配器 |
| 阶段 1 · 第 3 章 | [`03_neural-codecs-tokenizers.md`](03_neural-codecs-tokenizers.md)（关卡 2a） | 11 张编号图 + 2 张教学 SVG | 排查 VQ/RVQ/FSQ 码本坍塌、理解语义声学解耦并用 Hann OLA 消除流式爆音 |
| 阶段 2 · 第 4 章 | [`04_asr-translation-speaker.md`](04_asr-translation-speaker.md)（关卡 2b） | 10 张编号图 + 2 张教学 SVG | 打通单流听懂：对比 CTC/RNN-T 与语音大模型识别、治理中文文本规整（ITN），进阶涉同传与说话人日志 |
| 阶段 2 · 第 5 章 | [`05_tts-speech-generation.md`](05_tts-speech-generation.md)（关卡 2b） | 10 张编号图 + 2 张教学 SVG | 打通单流说出：推导一维流匹配（OT-CFM）与无分类器引导（CFG，调节清晰度与风格强度），掌握零样本音色克隆 |
| 阶段 2 · 第 6 章 | [`06_multistream-omni-architectures.md`](06_multistream-omni-architectures.md)（关卡 2b） | 10 张编号图 + 2 张教学 SVG | 解决多流合脑：对比 Delay Pattern、RQ、Thinker–Talker、DeltaNet 与 40 ms / 80 ms TMRoPE |
| 阶段 2 · 第 7 章 | [`07_audio-understanding-reasoning.md`](07_audio-understanding-reasoning.md)（关卡 2b） | 9 张编号图 + 1 张教学 SVG | 听懂潜台词与反讽，分析音频思维链倒置扩展并用探针定位声学幻觉 |
| 阶段 2 · 第 8 章 | [`08_music-sfx-av-generation.md`](08_music-sfx-av-generation.md)（关卡 2b） | 8 张编号图 + 2 张教学 SVG | 掌握音频 DiT 调制、长曲节拍防漂移、原生音视频同步生成与指令分离 |
| 阶段 3 · 第 9 章 | [`09_full-duplex-dialogue.md`](09_full-duplex-dialogue.md)（关卡 2b） | 10 张编号图 + 2 张教学 SVG | 设计 L0～L3 五态全双工对话机，用语义端点分辨附和词与真实插话 |
| 阶段 3 · 第 10 章 | [`10_voice-agent-engineering.md`](10_voice-agent-engineering.md)（关卡 1A+2b） | 8 张编号图 + 1 张教学 SVG | 落地 WebRTC/SIP 通话、按已播毫秒回滚历史、排查蓝牙窄带与核算单分钟成本 |
| 阶段 4 · 第 11 章 | [`11_data-engineering-and-multimodal-pretraining.md`](11_data-engineering-and-multimodal-pretraining.md)（关卡 2b） | 6 张编号图 + 1 张教学 SVG | 搭建野生音频清洗去重漏斗、执行许可门禁并设计文本回放与四模态预训练 |
| 阶段 4 · 第 12 章 | [`12_multimodal-sft-and-preference.md`](12_multimodal-sft-and-preference.md)（关卡 2b） | 2 张编号图 + 1 张教学 SVG | 部署五大反遗忘防线、实现 `varlen` 打包并化解 DPO 时长偏置（SimPO/KTO） |
| 阶段 4 · 第 13 章 | [`13_audio-reinforcement-learning.md`](13_audio-reinforcement-learning.md)（关卡 2b+3） | 7 张编号图 + 2 张教学 SVG | 从极简 MDP 攻克在线 GRPO/GSPO、Flow-GRPO、DiffRO 与全双工 DuplexPO |
| 阶段 5 · 第 14 章 | [`14_streaming-serving-edge.md`](14_streaming-serving-edge.md)（关卡 1B+2b+3） | 9 张编号图 + 1 张教学 SVG | 画清首段编码与逐帧解码（Prefill/Decode）算力带宽瓶颈，应用阶段解耦、少步蒸馏与三子系统异构量化 |
| 阶段 5 · 第 15 章 | [`15_evaluation-benchmarks-selection.md`](15_evaluation-benchmarks-selection.md)（关卡 1A+2b） | 7 张编号图 + 1 张教学 SVG | 用四条评测红线识别水分榜单，结合同口径矩阵与四层许可树完成商用选型 |
| 阶段 5 · 第 16 章 | [`16_safety-watermarking-privacy.md`](16_safety-watermarking-privacy.md)（关卡 2b+3） | 7 张编号图 + 2 张教学 SVG | 防御声学越狱与局部伪造，理解潜空间水印抗编解码机理与音频合规门禁 |
| 阶段 6 · 第 17 章 | [`17_continuous-and-diffusion-audio-lm.md`](17_continuous-and-diffusion-audio-lm.md)（关卡 3） | 6 张编号图 + 2 张教学 SVG | 前沿专题 Ⅰ：无 Tokenizer 连续潜空间稳态与离散掩码/块扩散音频语言模型 |
| 阶段 6 · 第 18 章 | [`18_spatial-array-enhancement-bridge.md`](18_spatial-array-enhancement-bridge.md)（关卡 3） | 7 张编号图 + 1 张教学 SVG | 前沿专题 Ⅱ：FOA 空间音频、阵列前端衔接与开放式助听器 5 ms 处理预算 |
| 阶段 6 · 第 19 章 | [`19_embodied-av-avatars-gui-agents.md`](19_embodied-av-avatars-gui-agents.md)（关卡 2b+3） | 5 张编号图 + 1 张教学 SVG | 前沿专题 Ⅲ：唇形同步容差、驱动数字人、Voice-to-GUI 与 50 ms 本地急停检测预算 |
| 阶段 6 · 第 20 章 | [`20_clinical-neuro-and-scientific-acoustics.md`](20_clinical-neuro-and-scientific-acoustics.md)（关卡 2b+3） | 5 张编号图 + 3 张教学 SVG | 前沿专题 Ⅳ（选修）：临床口吃与病理语音、脑机语音解码及生物工业声学边界 |
| 附录 A | [`21_appendix-symbols-math.md`](21_appendix-symbols-math.md)（查阅型） | 2 张编号图 | 全局符号表、跨仓张量轴序桥接、双语词典与 15 张约定核对卡 |
| 附录 B | [`22_appendix-guide.md`](22_appendix-guide.md)（查阅型） | 2 张编号图 | 领域地图、六级故障排障树、12 张值班诊断卡与综合实战验收规格 |
| 附录 C | [`23_appendix-advanced-math.md`](23_appendix-advanced-math.md)（关卡 3 证明型） | 4 张编号图 + 3 张教学 SVG | 高阶证明工具箱：6 组零跳步推导、边界自测 `E23-01..06` 与机器核验 |

8 篇源码与实战手册汇总在 [HB-00 总索引](../codes/chapters/ch00/research/README.md)：编解码源码（`HB-01`）、主流模型推理（`HB-02`）、多卡训练与 RL 配方（`HB-03`）、流式 Serving 与 Voice Agent（`HB-04`）、338 题与 139 段随仓 WAV 总表（`HB-05`）、榜单快照与许可审计（`HB-06`），以及 [HB-07 端到端全双工 Voice Agent 与全模态微调毕业实战](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)；全部 268 个上游开源仓入口见[上游仓库索引](../codes/chapters/ch00/upstream/README.md)。

<details>
<summary>扩展阅读：贯穿全书的十条核心概念主线</summary>

1. **三阶速率压缩主线**：原始波形（16～48 kHz）→ 梅尔谱（100 Hz）→ 编码器/编解码器（50～12.5 Hz）→ 自然文本语义（约 4 tok/s），贯穿第 1、2、3、14 章。
2. **因果约束与流式延迟主线**：凡需“边说边播”就不能偷看未来帧，从第 0 章因果卷积、第 3 章 Hann OLA 与因果声码器，一路穿到第 4 章流式字幕、第 9 章全双工与第 18 章 5 ms 助听器延迟红线。
3. **模态鸿沟与“语音税”防遗忘主线**：直接把语音接入纯文本模型会拉低推理能力；第 1 章定义语音税，第 6 章用 Thinker–Talker 解耦隔离，第 11～13 章用文本回放与关键窗掩码守住文本智力。
4. **量化误差与失真权衡主线**：从第 0 章 PCM 位深，到第 3 章 RVQ/FSQ 码本深度与声调基频坍塌，再到第 14 章三子系统异构量化保护声码器，核清省下的比特牺牲了哪类听感。
5. **多模态时空对齐主线**：第 6 章对比展平、并行、Delay Pattern、RQ-Transformer 与 3D TMRoPE，第 8、19 章进一步延伸至音画同步与多时钟锁相。
6. **生成范式演化主线**：语音与音频生成沿“离散自回归 → OT-CFM 直线流匹配 → 少步蒸馏 → 无 Tokenizer 连续与离散扩散”演进，贯穿第 5、8、14、17 章。
7. **全双工时序与状态回滚主线**：前端 AEC 压回声 → 语义端点判说完 → DUAL 态放行附和词 → 真实插话 150 ms 收声并按已播毫秒裁剪历史，四环紧扣（第 9～10 章）。
8. **数据治理与奖励对齐主线**：第 11 章用清洗去重定下模型上限，第 12～13 章治理离线时长偏置、GRPO 零方差坍塌、DiffRO 低温梯度方差放大与单一字错率（WER）投机刷分。
9. **评测红线与工程经济主线**：任何指标先过四条评测红线与四层许可审查（第 15 章），再代入每分钟通话成本、显存带宽与盈亏平衡点检验能否落地（第 10、14 章）。
10. **物理世界与长尾人群边界主线**：第 16、18、19、20 章把模型拉回混响房间、对抗伪造、物理机器人、口吃病理与自然界声景，补全真实落地的边界条件。

</details>

---

<a name="sec-3"></a>

## 3. 选轨导航：四条路线、四关卡数学阶梯与 14 天最小主线

本节是全书唯一权威阅读路线基准，[附录 B §22.1](22_appendix-guide.md#sec-22-1) 与[入门前哨](00a_quickstart.md)直接回链本节。挑路线前，先看懂本书按需解锁的**四关卡线性数学阶梯**：

- **关卡 1A（[第 0 章 §0.1](00_math-foundations.md#sec-0-1)）→ 解锁第 1 章**：仅用实数采样、分贝、点积与香农熵，零复数、零反向传播。
- **关卡 1B（[第 0 章 §0.2](00_math-foundations.md#sec-0-2)）→ 解锁第 2 章**：补齐复相量、STFT/梅尔谱、1D 卷积感受野、注意力与一维 RoPE。
- **关卡 2a / 2b（第 3～6 章主讲节就地推导，索引见[第 0 章 §0.3.1](00_math-foundations.md#sec-0-3-1)）→ 解锁第 3～16 章**：用时即推 VQ/RVQ/FSQ、CTC、一维 OT-CFM/CFG 与多流延迟模式，避免抢跑负担。
- **关卡 3（[附录 C](23_appendix-advanced-math.md)）→ 按需查阅**：强化学习方差证明、离散扩散 ELBO、FOA 球谐与海森量化独立归档，首遍直接跳过。

下表把不同读者目标与四条标准轨道（**Track A–D**）及 **14 天最小主线**统一在一张导航表里；正文中标有 `[★★]` 的小节表示进阶选读，首遍可直接跳过：

| 轨道与学习定位 | 适合人群 | 预计投入 | 核心必读范围 | 完成后能做什么 |
|---|---|---|---|---|
| **Track A · 周末速览与工程选型** | 产品架构师、技术负责人、工程选型者 | `6～8 小时` | `00a` → 第 0 章关卡 1A 直觉 → 第 1、9～10、`11.2`、`14.2～14.3`、15 章 | 区分六大范式，核算三档 V2V 延迟与每分钟成本，避开评测与许可陷阱 |
| **Track B · 零基础核心主线** | 零基础初学者、算法与语音系统工程师 | `约 6 周`（精简见下方 `14 天` 主线） | `00a` → 第 0～16 章（首遍跳过 `[★★]`、折叠证明、第 17～20 章与附录 C）→ `HB-07` | 零 GPU 贯通端到端原理并上线 WebRTC Voice Agent 与全模态微调 |
| **Track C · DSP / LLM 精准直通** | 有数字信号处理（DSP）或纯文本大模型（LLM）背景的工程师 | `2～4 周`（精准直通路线） | 跳过已熟入门，直攻第 3、5～6、9～14 章（DSP 补第 18 章，LLM 补第 1～2 章；第 4 章按需选读）→ `HB-07` | 快速填补声调坍塌、显存带宽墙、声码器量化或序列建模跨界盲区 |
| **Track D · 前沿深研与全栈复现** | 算法研究员、全栈技术主力 | `10～14 周` | Track B 全量 + `[★★]` 进阶节 + 高阶数学与四大专题（附录 C + 第 17～20 章）+ `HB-00`–`07` | 掌握高阶推导、四大前沿专题与多卡训练复现 |

![图143 全书四条阅读轨道与四关卡线性数学阶梯地铁图](../figures/fig143_concept_quickstart_tracks_map.png)

按三步读懂图 143 地铁图并敲定起步点：

1. **先看纵列五块背景色区**：左起四块依次对应关卡 1A、1B、2a/2b 与关卡 3（高阶数学与四大专题），每一色块支撑其框内的章节站点；最右一块橙黄色为无需关卡 3 的工程实战出口 `HB-07`。
2. **再看四条彩色线路与虚线拱桥**：实心彩圈表示必停精读，虚线拱桥表示首遍可跳过。Track A（红橙线）读完 `00a` 与第 1 章后跳至主停站第 9～10、`11.2`、`14.2～14.3` 与 15 章；Track B（深绿线）贯通第 0～16 章后首遍跳过第 17～20 章与附录 C，直达 `HB-07` 实战；Track C（蓝线）主线直通第 3、5～6、9～14 章直达 `HB-07`（DSP 补第 18 章，纯文本 LLM 补第 1～2 章，第 4 章按需选读）；Track D（紫线）全站精读。
3. **按时间预算选定一条轨道**：只需顺着沿线色块通关对应数学关卡，随时可用[全景生态看板](../site/ecosystem.html)对照模型与成本。

<a id="omni-mini-14d"></a>

> **直觉锚点**：零基础 14 天零 GPU 最小主线（9 站 `Omni-Mini` 造物路线）——适合希望两周内仅用普通 CPU/NumPy 亲手串起完整语音智能体主干的读者，首遍跳过折叠推导与 `[★★]` 选读节：
>
> - **Day 1–2（信号尺子与问题版图）**：导读 → [前哨](00a_quickstart.md) → [第 0 章 · 站 1a](00_math-foundations.md#omni-mini-1a)（PCM 量化、因果注意力与 `Sim-01`）→ [第 1 章](01_problem-definition.md)（速率鸿沟与反讽坍塌）。
> - **Day 3–4（听觉前端与离散码本）**：[第 2 章 · 站 1b](02_acoustic-frontends-ssl.md#omni-mini-1b)（梅尔谱、卷积感受野与 `Sim-02`）→ [第 3 章 · 站 2](03_neural-codecs-tokenizers.md#omni-mini-2)（RVQ 码本与 `Lab 01`）。
> - **Day 5–7（先单流听说，后多流合脑）**：[第 4 章 · 站 3](04_asr-translation-speaker.md#omni-mini-3)（单流 CTC 听写与 `Sim-04`）→ [第 5 章 · 站 4](05_tts-speech-generation.md#omni-mini-4)（1D OT-CFM 发声与 `Lab 03`）→ [第 6 章 · 站 5](06_multistream-omni-architectures.md#omni-mini-5)（Delay Pattern / 3D TMRoPE 与 `Lab 02`）。
> - **Day 8–10（声学推理、全双工与 Agent 落地）**：第 7～8 章核心节 → [第 9 章 · 站 6](09_full-duplex-dialogue.md#omni-mini-6)（五态全双工与 `Lab 04`）→ [第 10 章 · 站 7](10_voice-agent-engineering.md#omni-mini-7)（`played_ms` 回滚直通 `HB-07 Stage A`）。
> - **Day 11–12（清洗、防遗忘与音频 RL）**：第 11 章清洗漏斗 → [第 12 章 · 站 8a](12_multimodal-sft-and-preference.md#omni-mini-8a)（文本回放膝点、DPO 与 `Sim-09`）→ [第 13 章 · 站 8b](13_audio-reinforcement-learning.md#omni-mini-8b)（GRPO 直觉与 `Lab 05`）。
> - **Day 13–14（流式量化部署与上线合规签收）**：[第 14 章 · 站 9a](14_streaming-serving-edge.md#omni-mini-9a)（按帧移归一化的实时率 RTF、异构量化与 `Lab 06`；RTF 小于 1 才能实时）→ [第 15 章 · 站 9b](15_evaluation-benchmarks-selection.md#omni-mini-9b)（四条评测红线、四层许可签收与 `Sim-12`）+ 第 16 章护栏（配 `Sim-13`）与[附录 B](22_appendix-guide.md)排障树。

<details>
<summary>扩展阅读：Track A–D 分周详表与四组动手预测自检题</summary>

### 各轨执行要点

- **Track A · 周末速览与工程选型（6～8 小时）**：第 1 小时跑通[入门前哨](00a_quickstart.md)与 Lab 1/Lab 4；接下来 3 小时按[第 0 章 §0.1](00_math-foundations.md#sec-0-1)约 45 分钟直觉主线读完[第 1 章](01_problem-definition.md)；最后 3 小时精读[第 9 章 §9.1–§9.2](09_full-duplex-dialogue.md#sec-9-1)、[第 10 章 §10.1 与 §10.4](10_voice-agent-engineering.md#sec-10-1)、[第 11 章 §11.2](11_data-engineering-and-multimodal-pretraining.md#sec-11-2)、[第 14 章 §14.2–§14.3](14_streaming-serving-edge.md#sec-14-2)与[第 15 章](15_evaluation-benchmarks-selection.md)。
- **Track B · 零基础核心主线（约 6 周）**：第 1 周打底（前哨 → 关卡 1A → 第 1 章 → 关卡 1B → 第 2 章）；第 2～3 周攻克第 3～8 章核心节；第 4～5 周顺读第 9～16 章（首遍跳过 `[★★]`、折叠证明、第 17～20 章与附录 C），并联动研读[第 3 章 §3.3.4（中文声调）](03_neural-codecs-tokenizers.md#sec-3-3-4)、[第 4 章 §4.2.5（语码转换）](04_asr-translation-speaker.md#sec-4-2-5)与[§4.3（同声传译）](04_asr-translation-speaker.md#sec-4-3)；第 6 周配合[附录 A/B](21_appendix-symbols-math.md)完成 [HB-07 毕业实战](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)。
- **Track C · DSP / LLM 精准直通（2～4 周）**：面向已有数字信号处理（DSP）或纯文本大模型（LLM）背景的精准直通路线，核心主线均为第 3、5～6、9～14 章并衔接 HB-07。DSP/阵列背景可扫读第 0 章 §0.1.1–0.1.2 与 §0.2.1–0.2.2，精读卷积、注意力与 RoPE（§0.2.3～0.2.5），在主线外补读[第 18 章](18_spatial-array-enhancement-bridge.md)；纯文本 LLM 背景可扫读概率与标准注意力（§0.1.3–0.1.4、§0.2.4），精读采样混叠、STFT/Mel 与 RoPE，在主线外补读第 1～2 章（第 4 章按需选读）。
- **Track D · 前沿深研与全栈复现（10～14 周）**：在 Track B 基础上展开全部折叠证明与 `[★★]` 进阶节，通读[附录 C](23_appendix-advanced-math.md)与[第 17～20 章](17_continuous-and-diffusion-audio-lm.md)，结合全部 8 篇源码手册完成多卡复现。

### 四组动手预测自检题（配合 `learning_path.py --quiz`）

想检验自己更适合哪条起步线，先按题干给定参数心算预测，再展开下方答案核对，或运行 `.venv/bin/python scripts/learning_path.py --quiz` 交互验证（详解见[四站练习指南](../docs/learning-path.md)）：

1. **帧池化与首包跨度**（[前哨](00a_quickstart.md) + [§1.4](01_problem-definition.md#sec-1-4)）：分析窗长 `25 ms`，每隔 `10 ms` 开一新窗，不补零。每 `2` 帧合并为一组时，相邻 token 步进 `20 ms`，第一组需要 `35 ms` 音频。**请预测**：改为每 `8` 帧一组后，token 步进与第一组所需音频时长各是多少？离线拟合能否代替线上首包实测？
2. **打断与过期回调代际**（Lab 4 + [第 9 章](09_full-duplex-dialogue.md) + [§10.1](10_voice-agent-engineering.md#sec-10-1)）：两块合成语音分别在 `300 ms` 和 `500 ms` 结束，仅播完的整块返回回执；播放在 `350 ms` 处被打断，用户将主任务订单从 `42` 号改为 `99` 号，且 `99` 号查询先返回。**请预测**：按回执保留几块已听音频？迟到但查单成功的 `42` 号旧结果，主任务还能接收吗？
3. **反讽语音的纯文本上限**（关卡 1A + [§1.4.3](01_problem-definition.md#sec-1-4-3) + [第 7 章](07_audio-understanding-reasoning.md)）：字面正负各占 `50%`，反讽语调以概率 `p` 独立翻转真实意图，语音转写零差错且无其他线索。**请预测**：当 `p = 25%` 与 `p = 50%` 时，仅看文字的最优判断准确率与文字携带的互信息各是多少？
4. **欠采样混叠与录音混杂**（[采样](00_math-foundations.md#sec-0-1-1) + [§20.3](20_clinical-neuro-and-scientific-acoustics.md#sec-20-3)）：对 `6412 Hz` 单音不加抗混叠滤波，分别以 `8 kHz` 与 `16 kHz` 直接采样。**请预测**：两次频谱峰值依次落在多少 Hz？若野外实验换高采样率后识别率上升，能否直接归因于带宽？

<details>
<summary>展开核对四组预测题答案与原理解析</summary>

1. **帧池化与首包跨度**：`8` 帧一组时，token 步进为 `8 × 10 = 80 ms`，第一组跨度为 `25 + 7 × 10 = 95 ms`（不会在 `80 ms` 到达，且离线拟合不含网络与计算排队，无法替代线上首包实测；另若终端只见到 `63` 帧，需核对码本大小区分 `quickstart_demo` 与 4 帧池化的 `first_omni_lab`）。
2. **打断与过期回调代际**：按整块回执仅保留 `1` 块（`300 ms` 那块）；改为 `99` 号使主任务代际从 `1` 升至 `2`，迟到的 `42` 号旧结果即便查询成功也必须按代际号拦截丢弃。
3. **反讽语音的纯文本上限**：`p = 25%` 时仅看文字的最优准确率为 `75%`（照字面猜，互信息约 `0.1887 bit`）；`p = 50%` 时准确率跌至 `50%`，文字与真实意图的互信息归零（`0 bit`）。
4. **欠采样混叠与录音混杂**：`8 kHz` 采样折叠到 `|6412 - 8000| = 1588 Hz`，`16 kHz` 采样落在通带内保持 `6412 Hz`；野外比较不同带宽识别率前必须固定同一录音设备、地点与滤波条件，防止混杂因素干扰。

</details>

</details>

---

<a name="sec-4"></a>
<a name="sec-5"></a>

## 4. 动手复现、工具资产与第一周起手清单

按[入门前哨](00a_quickstart.md)配好 `.venv` 虚拟环境后，推荐使用统一语义入口 [`scripts/omni_lab.py`](../scripts/omni_lab.py) 按章号、题号（如 `E04-01`、`E22-09`）或排障卡（`C01`–`C08`）运行实验与试听导览，无需手记底层代码目录名，直接用统一入口命令即可；Windows PowerShell 将 `.venv/bin/python` 换成 `.\.venv\Scripts\python.exe`：

```bash
python3 scripts/omni_lab.py list
.venv/bin/python scripts/omni_lab.py run ch04 --list
.venv/bin/python scripts/omni_lab.py audio ch14
.venv/bin/python -m codes.chapters.ch00.first_omni_lab --save-wav
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises
.venv/bin/python -m unittest discover -s tests -v
```

全部 338 道零 GPU 练习入口另见[代码目录说明](../codes/chapters/README.md)与 [HB-05 练习与音频手册](../codes/chapters/ch00/research/05_exercises_audio_and_labs.md)。

> **听觉对照**：试听任意 `.wav` 文件前请先调低音量——纯音、爆音、高引导强度（CFG）削波、INT4 电流蜂鸣与工业异响的体感响度明显高于普通人声；双声道全双工（第 9 章）与双耳 3D 空间声场（第 18 章）建议佩戴耳机听辨。零门槛入门可直接打开课程首页的 [4 组精选 A/B 失效对照](#course-cases)，或在终端运行 `.venv/bin/python scripts/omni_lab.py audio all` 查看全部 18 套音频套件。

<details>
<summary>扩展阅读：全书 169 张编号插图与 39 对教学 SVG 视觉导航总表与三句读图心法</summary>

全书配有 39 对中英双语章节教学 SVG（含首屏矢量全局接力图）与 169 张中英双语编号图（99 张纯 NumPy 定量图 + 70 张架构与机理概念图）。三句读图心法：① 看架构图先找输入和输出，顺箭头看张量尺寸如何缩小；② 看定量图先扫横纵轴单位、是否对数刻度以及红线阈值；③ 看对比图先找拐点、交叉点与失效边界，再回正文看推导。

| 篇段范围 | 配图总数（编号图 + SVG） | 各章图号与教学 SVG 分布要点 |
|---|---:|---|
| **导读、前哨与第 0～1 章**（4 篇） | 16 + 6 SVG | 导读（图 0、143 + 1 SVG）、前哨（图 165 + 1 SVG）、第 0 章（图 1～4、88～90、145 + 3 SVG）、第 1 章（图 6～8、93～94 + 1 SVG）：速率对数轴、四轨地铁图、采样/STFT/GQA/RoPE 与六大范式拓扑 |
| **第 2～3 章：前端与编解码**（2 篇） | 19 + 3 SVG | 第 2 章（图 9～13、95～97，8 编号 + 1 SVG）、第 3 章（图 14～19、80、91、98～100，11 编号 + 2 SVG）：HTK/Slaney 梅尔、SSL 感受野、STE/RVQ/FSQ、普通话四声基频与因果声码延迟 |
| **第 4～8 章：听说、多流与生成**（5 篇） | 47 + 9 SVG | 第 4 章 ASR（10 编号 + 2 SVG）、第 5 章 TTS（10 编号 + 2 SVG）、第 6 章多流主干（10 编号 + 2 SVG）、第 7 章推理（9 编号 + 1 SVG）、第 8 章音乐音画（8 编号 + 2 SVG），涵盖图 20～44、80b、92、101～115、144、146、147、152、161 |
| **第 9～16 章：全双工、后训练、部署评测与安全**（8 篇） | 56 + 11 SVG | 第 9 章（10 + 2 SVG）、第 10 章（8 + 1 SVG）、第 11 章（6 + 1 SVG）、第 12 章（2 + 1 SVG）、第 13 章（7 + 2 SVG）、第 14 章（9 + 1 SVG）、第 15 章（7 + 1 SVG）、第 16 章（7 + 2 SVG） |
| **第 17～20 章与附录 A/B/C**（7 篇） | 31 + 10 SVG | 第 17 章（6 + 2 SVG）、第 18 章（7 + 1 SVG）、第 19 章（5 + 1 SVG）、第 20 章（5 + 3 SVG）、附录 A/B（图 83～84、140～141，各 2 编号）、附录 C（图 85～87、142，4 编号 + 3 SVG） |

</details>

<a id="audio-assets"></a>

<details>
<summary>扩展阅读：全书 18 章 139 段随仓试听音频总表（18 段母源 + 9 段 LibriVox + 112 段对照 WAV）</summary>

下表按可听见的失效现象汇总全书 18 个章节的音频资产：18 段真实音频母源 + 9 段独立 LibriVox 切片 + 112 段确定性对照 WAV。命令行直接用 `scripts/omni_lab.py audio <chXX>` 按章号访问全部音频套件，无需手记底层代码目录名：

| 章节 | 段数 | 你能听见的典型现象 | 对应正文与清单 |
|---|---:|---|---|
| 第 0 章 | 4 | 高频扫频折叠变低频（混叠）与 4-bit 沙哑量化颗粒声 | [第 0 章](00_math-foundations.md) · [`ch00 清单`](../codes/chapters/ch00/audio/MANIFEST.json) |
| 第 2 章 | 6 | 8 带粗梅尔发闷、12.5 Hz 过粗降采样抹糊爆破音 | [第 2 章](02_acoustic-frontends-ssl.md) · [`ch02 清单`](../codes/chapters/ch02/audio/MANIFEST.json) |
| 第 3 章 | 8 | RVQ/FSQ 深度对比；160 ms 硬切“咔哒”爆音 vs. Hann OLA 平滑 | [第 3 章](03_neural-codecs-tokenizers.md) · [`ch03 清单`](../codes/chapters/ch03/audio/MANIFEST.json) |
| 第 4 章 | 6 | 5 dB 噪声、双人重叠抢话与诱发幻觉的长段静音 | [第 4 章](04_asr-translation-speaker.md) · [`ch05 清单`](../codes/chapters/ch05/audio/MANIFEST.json) |
| 第 5 章 | 6 | CFG 过高金属削波破音（注意降音量）与喜怒平静三类韵律 | [第 5 章](05_tts-speech-generation.md) · [`ch06 清单`](../codes/chapters/ch06/audio/MANIFEST.json) |
| 第 6 章 | 2 | 多码本对齐发声 vs. 缺 1 帧（80 ms）错位导致的重影发糊 | [第 6 章](06_multistream-omni-architectures.md) · [`ch04 清单`](../codes/chapters/ch04/audio/MANIFEST.json) |
| 第 7 章 | 6 | 警报/雨声混合场景、前后时序翻转与犹豫/兴奋情绪线索 | [第 7 章](07_audio-understanding-reasoning.md) · [`ch07 清单`](../codes/chapters/ch07/audio/MANIFEST.json) |
| 第 8 章 | 6 | 和弦与打击乐混合音轨盲分离，以及音画同步对比 | [第 8 章](08_music-sfx-av-generation.md) · [`ch08 清单`](../codes/chapters/ch08/audio/MANIFEST.json) |
| 第 9 章 | 10 | 立体声全双工：1.2 s 冷场、犹豫误切、回馈词保流/误停与回声自打断 | [第 9 章](09_full-duplex-dialogue.md) · [`ch11 清单`](../codes/chapters/ch11/audio/MANIFEST.json) |
| 第 10 章 | 6 | 蓝牙 HFP / 电话窄带擦音消失、5% 丢包爆音修复与回声泄漏 | [第 10 章](10_voice-agent-engineering.md) · [`ch12 清单`](../codes/chapters/ch12/audio/MANIFEST.json) |
| 第 11 章 | 4 | 野生杂音削波 vs. Emilia 清洗对比；8 代合成数据递归塌缩成单调平声 | [第 11 章](11_data-engineering-and-multimodal-pretraining.md) · [`ch09 清单`](../codes/chapters/ch09/audio/MANIFEST.json) |
| 第 13 章 | 4 | 单 WER 投机刷分机械腔 vs. 韵律守卫；GRPO 路由抖动 vs. GSPO 平稳 | [第 13 章](13_audio-reinforcement-learning.md) · [`ch10 清单`](../codes/chapters/ch10/audio/MANIFEST.json) |
| 第 14 章 | 8 | 声码器 INT4 金属电流蜂鸣、W4A4 擦音发糊与 2 步扩散坍缩 | [第 14 章](14_streaming-serving-edge.md) · [`ch13 清单`](../codes/chapters/ch13/audio/MANIFEST.json) |
| 第 16 章 | 8 | 局部拼接伪造、高频对抗扰动、环境提示注入与不可察觉水印 | [第 16 章](16_safety-watermarking-privacy.md) · [`ch17 清单`](../codes/chapters/ch17/audio/MANIFEST.json) |
| 第 17 章 | 6 | 连续自回归无稳态后半段撕裂漂移 vs. 稳态，以及离散扩散少步伪影 | [第 17 章](17_continuous-and-diffusion-audio-lm.md) · [`ch16 清单`](../codes/chapters/ch16/audio/MANIFEST.json) |
| 第 18 章 | 8 | 过度降噪“水下冒泡”音乐噪声、双耳左右声像与单声道坍缩、助听器空罐梳状回声 | [第 18 章](18_spatial-array-enhancement-bridge.md) · [`ch15 清单`](../codes/chapters/ch15/audio/MANIFEST.json) |
| 第 19 章 | 4 | 视觉节拍驱动的唇形滞后 120 ms、机械臂接触滑移与车间语音急停 | [第 19 章](19_embodied-av-avatars-gui-agents.md) · [`ch18 清单`](../codes/chapters/ch18/audio/MANIFEST.json) |
| 第 20 章 | 10 | 普通话四声拉平坍塌、口吃阻塞、呼吸音、高频鸟鸣混叠与轴承故障异响 | [第 20 章](20_clinical-neuro-and-scientific-acoustics.md) · [`ch19 清单`](../codes/chapters/ch19/audio/MANIFEST.json) |

仓库另收录 9 段独立真人朗读切片（见[真人语音清单](../assets/audio/real_voice/MANIFEST.json)），完整信号核验与离线配对盲听协议见[试听资产核对指南](../docs/audio-listening.md)。

</details>

<details>
<summary>扩展阅读：初学者高频常见问题（FAQ）</summary>

- **只有普通 CPU 笔记本能否学完整本书？** 可以。26 篇主文档、14 枚离线交互工具（6 个综合实验室 + 8 枚章节微模拟器）、139 段随仓 WAV、36 套纯 NumPy 内核与 338 道练习全部在普通 CPU 上秒级运行；仅需微调几十亿参数大模型或高并发部署时，再按 [HB-01～HB-07](../codes/chapters/ch00/research/README.md) 租用云端 GPU。
- **数学或信号处理基础薄弱怎么起步？** 先听 4 组反例、跑通[入门前哨](00a_quickstart.md)，再只读[第 0 章关卡 1A（§0.1）](00_math-foundations.md#sec-0-1)直觉主线直接进[第 1 章](01_problem-definition.md)；准备学第 2 章再读关卡 1B，第 3～6 章就地学关卡 2a/2b，首遍直接跳过折叠证明与[附录 C](23_appendix-advanced-math.md)。正文 483 组标准编号公式（另含第 15 章 3 组并列式号块，共 486 处真实 `\tag`）都配齐物理直觉、逐符号释义与极小手算例，结合 39 对教学 SVG 与 14 套浏览器工具按需展开即可。
- **只关心工程选型与 Voice Agent 落地看哪些章？** 直接走 **Track A（周末速览与工程选型）**：`00a` → 第 0 章关卡 1A 直觉 → 第 1、9～10、`11.2`、`14.2～14.3`、15 章，随时配合[全景生态看板](../site/ecosystem.html)与[附录 B §22.3](22_appendix-guide.md#sec-22-3)排障树。
- **中英文版与术语词典怎样配合？** 每篇顶部均有中英一键切换，26 篇主文档、8 篇手册、169 张图与 14 枚交互工具编号严格同步；查缩写与符号消歧优先用[互动白话词典](../site/glossary.html)、[术语表原文](../docs/glossary.md)或[附录 A](21_appendix-symbols-math.md)。
- **不同论文的字错率（WER）、主观平均意见分（MOS）与自动音质代理分（UTMOS）能直接比高低吗？** 不能直接排高低。文本归一化规则不同会让同一模型字错率差出数个百分点，听众面板差异也会造成 MOS 漂移；横向对比前须按[第 15 章四条评测红线](15_evaluation-benchmarks-selection.md)对齐测试集与同口径预算。
- **本地阅读看不到图片、公式或音频无法拖动怎么办？** 请保持完整仓库目录结构，不要把单个 Markdown 文件单独拷出。本地浏览课程站推荐在仓库根目录运行 `.venv/bin/python scripts/serve_site.py` 启动本地 HTTP 206 预览服务，避免 `file://` 下音频进度条无法拖动及内嵌微模拟器受 iframe 限制，再打开 `http://127.0.0.1:8877/site/index.html`（英文版为 `/site_en/index.html`）。离线阅读也可打开本地静态入口 [`site/index.html`](../site/index.html) 或千页级双语合订本 PDF——中文版 [`dist/omni-lm-tutorial.pdf`](../dist/omni-lm-tutorial.pdf) 与英文版 [`dist/omni-lm-tutorial-en.pdf`](../dist/omni-lm-tutorial-en.pdf)（各含 `575` 级书签与离线矢量公式；当版精确页数、体积、`/SourceDigest` 与 SHA-256 见 [`README.md`](https://github.com/nanless/omni-language-model-tutorial/blob/main/README.md) 与 [`docs/pdf-reading-check.md`](https://github.com/nanless/omni-language-model-tutorial/blob/main/docs/pdf-reading-check.md)），无需联网即可完整显示。

</details>

### 第一周动手起手清单

- [ ] **第 1 天**：调低音量听完首页 4 组 A/B 反例，在 Lab 1 与 Lab 4 中亲手触发“普通话四声坍塌”与“咖啡馆误打断”。
- [ ] **第 2 天**：按[入门前哨（`00a`）](00a_quickstart.md)配好 `.venv`，运行 `first_omni_lab --save-wav` 试听自己合成的四元音波形。
- [ ] **第 3 天**：跑通 `python3 scripts/omni_lab.py list` 与前哨 4 个改参实验，并在[第 3 节](#sec-3)敲定 **Track A / B / C / D** 或 14 天最小主线。
- [ ] **第 4 天**：读完[第 0 章关卡 1A（§0.1）](00_math-foundations.md#sec-0-1)，运行 `chapter00_exercises` 核对数值输出。
- [ ] **第 5 天**：通读[第 1 章](01_problem-definition.md)，用自己的话讲清 6,000 倍速率鸿沟、六大范式边界与语音税。
- [ ] **第 6 天**：Track A 读者推进第 9～10、`11.2`、`14.2～14.3` 与第 15 章；Track B 读者推进[第 0 章关卡 1B（§0.2）](00_math-foundations.md#sec-0-2)与[第 2 章](02_acoustic-frontends-ssl.md)（首遍跳过第 17～20 章与附录 C）；Track C 读者按 DSP 或 LLM 背景直入第 3 或第 1～2 章盲区。
- [ ] **第 7 天**：收藏[互动白话词典](../site/glossary.html)、[全景生态看板](../site/ecosystem.html)与[附录 B 排障树](22_appendix-guide.md)，正式开启第二周。

---

> 本篇信息：配图 2 张编号图（图 0、图 143），另附 1 张全局知识接力矢量图 ｜ 下一篇：[入门前哨：15 分钟零 GPU 上手](00a_quickstart.md) ｜ [第 0 章：声音信号、信息论与序列注意力按需基石](00_math-foundations.md) ｜ [附录 C：高阶数学工具箱](23_appendix-advanced-math.md)
