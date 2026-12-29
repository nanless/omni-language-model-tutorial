# 卷七独立题解总目录（38 册分章题解与 16 道系统设计大题）

🌐 **简体中文** ｜ [English](../exercises_en/README.md)

本目录为《全模态与语音语言模型教程》卷七的独立题解总入口，完整收纳全书 **38 册分章与附录独立纯题解（`ex01`～`ex38`，精确 420 道零 GPU CLI 实操题）** 以及 **1 册综合系统设计大题全集（[`capstones.md`](capstones.md)，16 道 `CAP-01`～`CAP-16`）**。全部 420 道分章题均已在 `schema/exercise_registry_v3.json` 注册，公式统一采用独立题解命名空间 `\tag{S<c>-<k>}`，避免与正文式号冲突。

> **两套题库独立计数口径**：
> - **420 道分章与附录 CLI 实操题（`ex01`～`ex38`）**：覆盖全书卷一至卷六全部 37 章与卷七附录 C，均支持离线纯 NumPy 确定性复现（`omni_lab.py run`），其中 48 道题另配学生填空自动校验（`omni_lab.py check`）。
> - **16 道架构级系统设计大题（[`capstones.md`](capstones.md) · `CAP-01`～`CAP-16`）**：覆盖前端时钟、流式 ASR、全模态主干、可插拔 Codec、全双工网关、智能体回滚、流式 Serving、预训练与在线 RL、纵深安全、全栈评测及具身急停，每题配 100 分自评 Rubric，与 420 道 CLI 题分开计数。

## 常用命令行入口（`scripts/omni_lab.py`）

在仓库根目录激活轻量 `.venv` 后，可通过统一命令行路由查看映射、复现任意单题追踪、校验学生填空或运行全部零 GPU 实战营冒烟测试：

```bash
.venv/bin/python scripts/omni_lab.py list              # 查看章节、代码包与题号前缀映射
.venv/bin/python scripts/omni_lab.py run ch01 --list   # 列出指定章节全部可执行练习
.venv/bin/python scripts/omni_lab.py run E01-08 --trace # 查看单题分步演算与数值核验
.venv/bin/python scripts/omni_lab.py check ch01        # 核验指定章节的学生填空实现
.venv/bin/python scripts/omni_lab.py check --progress  # 查看全书 48 项学生填空通关进度
.venv/bin/python scripts/omni_lab.py workshop smoke    # 运行全部零 GPU 实战营冒烟测试
```

## 分卷题量总览（Vol.1–Vol.7）

| 所属分卷 | 覆盖范围 | 独立题册数 | 题号区间 | CLI 题数 | 关联系统设计大题 |
|---|---|---:|---|---:|---|
| **Vol.1 · 声学基础与语音识别** | 第 1～9 章 | 9 | `E01-01 ～ E09-12` | 104 | [`CAP-01`](capstones.md#cap-01) ～ [`CAP-03`](capstones.md#cap-03) |
| **Vol.2 · 音频理解与全模态主干** | 第 10～16 章 | 7 | `E10-01 ～ E16-11` | 78 | [`CAP-04`](capstones.md#cap-04) ～ [`CAP-05`](capstones.md#cap-05) |
| **Vol.3 · 语音输出、全双工与服务** | 第 17～22 章 | 6 | `E17-01 ～ E22-12` | 70 | [`CAP-06`](capstones.md#cap-06) ～ [`CAP-10`](capstones.md#cap-10) |
| **Vol.4 · 预训练、微调、RL 与安全** | 第 23～28 章 | 6 | `E23-01 ～ E28-11` | 67 | [`CAP-11`](capstones.md#cap-11) ～ [`CAP-13`](capstones.md#cap-13) |
| **Vol.5 · 语料体系、评测基准与难例** | 第 29～34 章 | 6 | `E29-01 ～ E34-10` | 61 | [`CAP-14`](capstones.md#cap-14) |
| **Vol.6 · 选修扩展（生成与空间具身）** | 第 35～37 章 | 3 | `E35-01 ～ E37-11` | 34 | [`CAP-15`](capstones.md#cap-15) ～ [`CAP-16`](capstones.md#cap-16) |
| **Vol.7 · 附录 C 高阶数学推导库** | 附录 C | 1 | `E38-01 ～ E38-06` | 6 | — |
| **合计（分章与附录 CLI 题库）** | **第 1～37 章 + 附录 C** | **38** | **`E01-01 ～ E38-06`** | **420** | **另配 [`16 道 CAP`](capstones.md)（独立计数）** |

---

## Vol.1 · 声学基础、前端门控、自监督表征、语音识别与多说话人处理（9 册 · 104 题）

| 序号 | 独立题解分册 | 题号区间 | 题数 |
|---:|---|---|---:|
| 1 | [第 1 章 · 问题定义、速率失配、级联信息瓶颈与六类全模态范式](ex01_problem-definition.md) | `E01-01 ～ E01-10` | 10 |
| 2 | [第 2 章 · 数字音频封装、硬件时钟漂移与经典声学特征](ex02_audio-io-physics-classical-features.md) | `E02-01 ～ E02-12` | 12 |
| 3 | [第 3 章 · 语音系统前端门控：降噪、回声消除双路分叉、唤醒与多级端点检测](ex03_front-end-enhancement-aec-kws-vad.md) | `E03-01 ～ E03-12` | 12 |
| 4 | [第 4 章 · 现代连续音频编码器主干与跨模态模长校准](ex04_continuous-audio-encoders-alignment.md) | `E04-01 ～ E04-11` | 11 |
| 5 | [第 5 章 · 八类自监督语音与通用音频表征学习](ex05_self-supervised-speech-audio-ssl.md) | `E05-01 ～ E05-11` | 11 |
| 6 | [第 6 章 · 流式语音识别核心算法与解码引擎](ex06_streaming-asr-core-algorithms.md) | `E06-01 ～ E06-12` | 12 |
| 7 | [第 7 章 · 主流语音识别架构剖析与前沿演进](ex07_flagship-asr-architectures.md) | `E07-01 ～ E07-12` | 12 |
| 8 | [第 8 章 · 语音识别工程实践、词级强制对齐、故障诊断与语音同声传译](ex08_asr-engineering-alignment-and-st.md) | `E08-01 ～ E08-12` | 12 |
| 9 | [第 9 章 · 说话人智能、鸡尾酒会语音分离与视听唇读抗噪](ex09_speaker-diarization-tse-avsr.md) | `E09-01 ～ E09-12` | 12 |

## Vol.2 · 通用音频理解、副语言、全模态主干架构、声学推理与可解释性（7 册 · 78 题）

| 序号 | 独立题解分册 | 题号区间 | 题数 |
|---:|---|---|---:|
| 10 | [第 10 章 · 通用声景、声音事件检测、音乐理解与音频语言模型演进](ex10_general-audio-sed-music-lalm.md) | `E10-01 ～ E10-11` | 11 |
| 11 | [第 11 章 · 副语言特征、情感与反讽识别、说话人去偏及听觉场景分析](ex11_paralinguistics-emotion-asa.md) | `E11-01 ～ E11-10` | 10 |
| 12 | [第 12 章 · 全模态主干底层机制：TMRoPE 与 DeltaNet](ex12_omni-backbone-tmrope-deltanet.md) | `E12-01 ～ E12-12` | 12 |
| 13 | [第 13 章 · 全模态理解主干剖析（上）：双脑稀疏专家与前沿旗舰](ex13_omni-thinker-architectures-part1.md) | `E13-01 ～ E13-11` | 11 |
| 14 | [第 14 章 · 全模态理解主干剖析（下）：端侧轻量、防遗忘隔离与单流演进](ex14_omni-thinker-architectures-part2.md) | `E14-01 ～ E14-11` | 11 |
| 15 | [第 15 章 · 声学多跳推理、长上下文记忆与听觉工具调用](ex15_acoustic-reasoning-long-memory.md) | `E15-01 ～ E15-12` | 12 |
| 16 | [第 16 章 · 音频大模型机械可解释性：AudioSAE 与 SARSteer 正交安全转向](ex16_mechanistic-interp-audiosae-steer.md) | `E16-01 ～ E16-11` | 11 |

## Vol.3 · 流式语音输出、全双工实时交互、语音智能体与流式推理服务（6 册 · 70 题）

| 序号 | 独立题解分册 | 题号区间 | 题数 |
|---:|---|---|---:|
| 17 | [第 17 章 · 可插拔流式语音输出接口与神经音频编解码基础](ex17_pluggable-speech-output-codecs.md) | `E17-01 ～ E17-12` | 12 |
| 18 | [第 18 章 · 全双工实时交互基础：进麦到回耳 16 步主链、WebRTC/AEC3 与轮次预测](ex18_full-duplex-16step-webrtc-svad.md) | `E18-01 ～ E18-12` | 12 |
| 19 | [第 19 章 · 全双工对话架构（上）：并行双流、时分复用与无编解码连续双流](ex19_full-duplex-parallel-tdm-continuous.md) | `E19-01 ～ E19-11` | 11 |
| 20 | [第 20 章 · 全双工对话架构（下）：冻结旁路、状态空间与原生前沿突破](ex20_full-duplex-bypass-ssm-architectures.md) | `E20-01 ～ E20-11` | 11 |
| 21 | [第 21 章 · 实时语音智能体架构、生产边界与系统选型](ex21_voice-agents-frameworks-edge-cases.md) | `E21-01 ～ E21-12` | 12 |
| 22 | [第 22 章 · 全模态流式推理服务、异构量化门禁与毫秒级回滚](ex22_streaming-serving-quant-rollback.md) | `E22-01 ～ E22-12` | 12 |

## Vol.4 · 多模态预训练、监督微调、在线强化学习与音频安全（6 册 · 67 题）

| 序号 | 独立题解分册 | 题号区间 | 题数 |
|---:|---|---|---:|
| 23 | [第 23 章 · 双轨音频数据清洗流水线与全模态预训练](ex23_data-pipelines-omni-pretraining.md) | `E23-01 ～ E23-11` | 11 |
| 24 | [第 24 章 · 多模态监督微调（SFT）、防遗忘与离线偏好优化](ex24_multimodal-sft-offline-preference.md) | `E24-01 ～ E24-11` | 11 |
| 25 | [第 25 章 · 音频在线强化学习（上）：策略梯度、KL 与六大 RLVR 优化器](ex25_audio-online-rl-optimizers.md) | `E25-01 ～ E25-12` | 12 |
| 26 | [第 26 章 · 音频在线强化学习（下）：Thinker 四大战场与可微奖励边界](ex26_audio-online-rl-domains.md) | `E26-01 ～ E26-11` | 11 |
| 27 | [第 27 章 · 全模态音频安全攻击面、纵深护栏与安全评测](ex27_audio-llm-safety-guardrails.md) | `E27-01 ～ E27-11` | 11 |
| 28 | [第 28 章 · 局部深度伪造定位、主动音频水印、声纹匿名化与全球法规合规](ex28_forgery-localization-watermarks.md) | `E28-01 ～ E28-11` | 11 |

## Vol.5 · 音频语料体系、评测基准与多模型难例剖析（6 册 · 61 题）

| 序号 | 独立题解分册 | 题号区间 | 题数 |
|---:|---|---|---:|
| 29 | [第 29 章 · 语音识别、中文方言、多说话人与视听语料及 9 类工业标注](ex29_corpora-asr-dialects-speaker.md) | `E29-01 ～ E29-10` | 10 |
| 30 | [第 30 章 · 声景、音乐、全双工与 12 类工业标注](ex30_corpora-understanding-annotations.md) | `E30-01 ～ E30-10` | 10 |
| 31 | [第 31 章 · 评测原则、四大红线与反刷分方法](ex31_eval-principles-anti-shortcuts.md) | `E31-01 ～ E31-11` | 11 |
| 32 | [第 32 章 · 赛道 1–2 评测基准与 20 道真题剖析](ex32_benchmarks-tracks-1-2-cases.md) | `E32-01 ～ E32-10` | 10 |
| 33 | [第 33 章 · 赛道 3–5 评测基准与 24 道真题剖析](ex33_benchmarks-tracks-3-5-cases.md) | `E33-01 ～ E33-10` | 10 |
| 34 | [第 34 章 · 赛道 6–7、五大难例零编造与选型](ex34_benchmarks-tracks-6-7-hardcases.md) | `E34-01 ～ E34-10` | 10 |

## Vol.6 · 选修扩展：声学生成模型、音乐分离与空间具身交互（3 册 · 34 题）

| 序号 | 独立题解分册 | 题号区间 | 题数 |
|---:|---|---|---:|
| 35 | [第 35 章 · 现代声学生成专题](ex35_elective-modern-acoustic-generation.md) | `E35-01 ～ E35-12` | 12 |
| 36 | [第 36 章 · 音乐生成、音效拟音与多模态声源分离专题](ex36_elective-music-sfx-av-separation.md) | `E36-01 ～ E36-11` | 11 |
| 37 | [第 37 章 · 空间声场、麦克风阵列与具身音视频交互专题](ex37_elective-spatial-arrays-avatars-embodied.md) | `E37-01 ～ E37-11` | 11 |

## Vol.7 · 附录 C 进阶数学推导题解与综合系统设计大题

### 附录 C 独立纯题解（1 册 · 6 题）

| 序号 | 独立题解分册 | 题号区间 | 题数 |
|---:|---|---|---:|
| 38 | [附录 C · 关卡 3 进阶数学推导库](ex38_appendix-advanced-math.md) | `E38-01 ～ E38-06` | 6 |

### 综合系统设计大题全集（1 册 · 16 道 `CAP-01`～`CAP-16`）

完整题目、五段式架构算账与 100 分自评 Rubric 统一收录于 [综合系统设计大题全集（`capstones.md`）](capstones.md)：

- **Vol.1 感知与识别**：[`CAP-01`](capstones.md#cap-01)（多硬件时钟漂移与 AEC 双路分叉）、[`CAP-02`](capstones.md#cap-02)（多方言码切流式 ASR 与热词偏置）、[`CAP-03`](capstones.md#cap-03)（多语会议 ASR、同传与日志/AVSR）。
- **Vol.2 理解与主干**：[`CAP-04`](capstones.md#cap-04)（多流交错与 Thinker–Talker 主干预算）、[`CAP-05`](capstones.md#cap-05)（反讽质检防 Audio-Blind 与 AudioSAE/SARSteer）。
- **Vol.3 发声、双工与服务**：[`CAP-06`](capstones.md#cap-06)（可插拔低码率 Codec）、[`CAP-07`](capstones.md#cap-07)（WebRTC/AEC3 + sVAD 16 步网关）、[`CAP-08`](capstones.md#cap-08)（200 ms 全双工外放架构）、[`CAP-09`](capstones.md#cap-09)（咖啡馆全双工回滚与幂等 MCP/SAGA）、[`CAP-10`](capstones.md#cap-10)（A800/H100 与端侧三池 Serving）。
- **Vol.4 训练、RL 与安全**：[`CAP-11`](capstones.md#cap-11)（百万小时双轨清洗与反遗忘 SFT）、[`CAP-12`](capstones.md#cap-12)（异步 Rollout 与六优化器在线 RL）、[`CAP-13`](capstones.md#cap-13)（Thinker 纵深护栏与全球合规）。
- **Vol.5 评测与选型**：[`CAP-14`](capstones.md#cap-14)（防污染、抗共偏与四层许可评测平台）。
- **Vol.6 生成与空间具身**：[`CAP-15`](capstones.md#cap-15)（高并发低 TTFA 流式声学生成）、[`CAP-16`](capstones.md#cap-16)（远场阵列桥接、声驱唇数字人与安全急停）。
