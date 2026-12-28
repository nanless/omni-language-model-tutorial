# 算法与领域覆盖矩阵（COVERAGE.md）

🌐 **简体中文** ｜ [English](COVERAGE_EN.md)

本表登记全书 26 篇主文档（2 篇导读与入门前哨、1 篇数学预备第 0 章、20 篇主体章节第 1～20 章与 3 篇附录）与 8 篇 Layer-2 研究手册中各项核心算法与工程主题的覆盖归类。每个条目从四类标签（`本仓库可运行基线`、`外部参考实现`、`原理与选型`、`明确排除`）中标定主覆盖状态，并在同时具备零 GPU 内核与上游参考或选型分析时叠加次级标签；`明确排除` 条目与其他三类严格互斥。

| 主题域 | 核心条目 | 主责章节 | 覆盖状态 | 零 GPU 内核 / 上游参考 |
|---|---|---|---|---|
| 数学与深度学习预备 | 采样/SQNR、dB、Softmax/CE/KL、STFT/Mel、Conv1D 感受野、自/交叉注意力与 GQA、1D RoPE（另索引第 3～6 章关卡 2a/2b） | 第 0 章 | `本仓库可运行基线` | `ch00/core/math_foundations.py`（`E00-01`～`E00-08`）+ Sim-01 + HB-05 |
| 问题定义、速率失配与六大范式 | 采样率→token 速率阶梯、$O(T^2)$ 算力膨胀、六范式架构与成本预算、语音税 | 第 1 章 | `本仓库可运行基线` + `原理与选型` | 已实现 `ch01/core/`（`E01-01`～`E01-12`）+ HB-05 |
| 听觉前端与 SSL | STFT/Mel、wav2vec 2.0、HuBERT、WavLM、Whisper 编码器、BEATs/EAT/Dasheng/AuT、5 类投影器 | 第 2 章 | `本仓库可运行基线` + `外部参考实现` | 已实现 `ch02/core/` + Lab 1 + Sim-02 + `SOURCES.lock.json` Cat 1 |
| 神经编解码器与声码器 | EnCodec、DAC、Mimi、SpeechTokenizer、X-Codec 2.0、NeuCodec、DualCodec、MOSS-Audio-Tokenizer、FocalCodec/ZipCodec、Qwen-TTS-12Hz、MingTok-Audio、Code2Wav | 第 3 章 | `本仓库可运行基线` + `外部参考实现` | 已实现 `ch03/core/` + Lab 1 + HB-01 + `SOURCES.lock.json` Cat 1（含 `C1-17`/`C1-33`） |
| 语音识别、同传与说话人 | CTC/RNN-T/TDT/AED/LLM-ASR、Granite 5.0 TurboCTC、Cohere Transcribe 2、Voxtral-Mini-4B-Realtime、后 ASR 文本层、Hibiki/Wait-k、ECAPA-TDNN/Pyannote/Sortformer v2.1 | 第 4 章 | `本仓库可运行基线` + `外部参考实现` | 已实现 `ch05/core/` + Sim-04 + HB-02 + `C2-50` |
| 语音合成、编辑变声与发声 | VALL-E、CosyVoice 2/3、Qwen3-TTS、Pocket-TTS、Higgs Audio、F5-TTS、Step-Audio-EditX、Seed-VC、前 TTS 文本卫生、CAPT 发音评测 | 第 5 章 | `本仓库可运行基线` + `外部参考实现` | 已实现 `ch06/core/` + Lab 3 + HB-02 + Cat 9 |
| 多流与全模态主干 | Delay Pattern、RQ-Transformer、Thinker–Talker、3D TMRoPE、Qwen2.5/3/3.5/3.8-Omni、Fun-Audio-Chat、MiMo-Audio、GLM-4-Voice、Gemma 4 | 第 6 章 | `本仓库可运行基线` + `外部参考实现` | 已实现 `ch04/core/` + Lab 2 + HB-02 |
| 通用音频理解、SER 与推理 | CLAP、SALMONN、Qwen2-Audio、Audio Flamingo 3/Next、MiDashengLM、Emotion2Vec、Step-Audio-R1/R1.5、音频机理可解释性（AudioSAE） | 第 7 章 | `本仓库可运行基线` + `外部参考实现` | 已实现 `ch07/core/` + HB-02 + `C7-32` |
| 音乐、音效、原生 AV 与分离 | AudioLDM 2、MusicGen、YuE/YuE2、ACE-Step 1.5、DiffRhythm 2、MMAudio、HunyuanVideo-Foley、LTX-2、Meta SAM Audio | 第 8 章 | `本仓库可运行基线` + `外部参考实现` | 已实现 `ch08/core/` + Lab 3 + HB-02 |
| 全双工对话与轮次控制 | L0–L3 分级、五态机、Moshi、PersonaPlex、MiniCPM-o 4.5、DuplexSLA/AdaptDuplex/Self-Listening、Smart-Turn v3/Deepgram Flux、回馈词分辨 | 第 9 章 | `本仓库可运行基线` + `外部参考实现` | 已实现 `ch11/core/` + Lab 4 + HB-04 |
| Voice Agent 系统工程 | WebRTC/SIP、V2V 延迟分解、异步工具与 MCP 协议、打断回滚、Gander 小脑-大脑、亚百毫秒记忆、客户端/蓝牙 HFP 陷阱、`$/min` 经济学、tau2-bench 评测 | 第 10 章 | `本仓库可运行基线` + `外部参考实现` | 已实现 `ch12/core/` + Lab 4 + HB-04 + HB-07 + `C7-34` |
| 音频数据工程与多模态预训练 | Emilia-Pipe/Emilia-YODAS/YODAS v3、去重与基准防污染、四模态联合预训练课程、Lhotse/WebDataset 打包、遗忘抑制 | 第 11 章 | `本仓库可运行基线` + `外部参考实现` | 已实现独立 `ch09/core/data_pretraining.py`（`E11-01`～`E11-08` + CLI `E11-09`～`E11-12`）+ Sim-09 + HB-03 + HB-07 + Cat 4 |
| 多模态微调、偏好与音频 RL | 阶段化多模态 SFT、DPO/SimPO/KTO、GRPO/Dr. GRPO/GSPO/DAPO、DiffRO、MGRD、Audio RLHF（Step-Audio-R1.5）、DuplexPO | 第 12～13 章 + 附录 C | `本仓库可运行基线` + `外部参考实现` | 已实现 `ch10/core/` + Lab 5 + Sim-09 + HB-03 + HB-07 + `C4-17`/`C4-18` |
| 流式推理、蒸馏与端侧 | vLLM-Omni/SGLang-Omni/VoxServe、Speculative Listening、少步 MeanFlow/LSD、动态剪枝、异构量化（T-Mimi）、llama.cpp-omni | 第 14 章 | `本仓库可运行基线` + `外部参考实现` | 已实现 `ch13/core/` + Lab 6 + HB-04 + HB-07 |
| 评测、榜单与选型 | 7 组同口径 SOTA 矩阵、88 语料与 88 基准、四条评测红线、Audio-LLM 裁判陷阱、L01–L29 四层许可与帕累托选型树 | 第 15 章 | `本仓库可运行基线` + `原理与选型` | 已实现 `ch14/core/` + Sim-12 + HB-06 + `2026-12.json` |
| 安全、局部伪造、水印与合规 | VoiceJailbreak/AdvWave、JALMBench、SACRED-Bench（SALMONN-Guard）、SARSteer、ASVspoof 5/PartialSpoof、AudioSeal/Redwing 内生水印、PeakNetFP、EU AI Act/GB 45438 | 第 16 章 | `本仓库可运行基线` + `外部参考实现` | 已实现 `ch17/core/` + Sim-13 + HB-06 + Cat 7/8（含 `C7-33`/`C7-35`/`C8-18`） |
| 连续潜空间与离散扩散 LM | MELLE、CALM/Pocket-TTS、VibeVoice、VoxCPM2、DIFFA-2、LLaDA-TTS、Omni-Diffusion + VRPO | 第 17 章 | `本仓库可运行基线` + `外部参考实现` | 已实现 `ch16/core/` + Sim-14 + 附录 C `§23.2` + `SOURCES.lock.json` Cat 2（`C2-44`～`C2-47`）+ Cat 3（`C3-15/16/42`） |
| 空间音频与阵列前端衔接 | 麦克风阵列前端-Codec 相位耦合、SE-ASR 失配、GTCRN/MossFormer2/AnyEnhance/LLaSE-G1/UniPASE、FOA 空间 LLM、助听器延迟墙 | 第 18 章 | `本仓库可运行基线` + `外部参考实现` | 已实现 `ch15/core/` + Lab 6 + Cat 9（含 `C9-18`）+ 姊妹书联动 |
| 数字人、GUI 与 Audio-VLA | LivePortrait/Ditto/Audio2Face-3D/Avatar Forcing 口型同步、Voice-to-GUI、VITA-E/Audio-VLA/ListenVLA/VoiceGuard | 第 19 章 | `本仓库可运行基线` + `外部参考实现` | 已实现 `ch18/core/` + Sim-16 + Cat 8 |
| 多语声调、临床、神经与生物 | 声调 $f_0$ 坍塌、语码转换、无障碍口吃、HeAR/OPERA、ECoG/sEMG/SPARC、Perch 2.0/BirdNET/NatureLM-audio | 第 20 章 | `本仓库可运行基线` + `外部参考实现` | 已实现 `ch19/core/` + Lab 1 声调预设 + Cat 9 |
| 全局符号、跨仓轴序与数值陷阱 | `N1`–`N9` 符号铁律、跨仓张量轴序桥接、15 项高频数值陷阱复算（`E21-01`～`E21-15`） | 附录 A | `本仓库可运行基线` + `原理与选型` | 已实现 `appendix_a/core/` + HB-05 |
| 选路卡与六级全链路排障树 | 分角色选路卡、六级 Voice Agent 全链路故障归因树、端到端验收打分（`E22-01`～`E22-12`，正文 12 题 / 8 张 CLI 卡）与双轨综合实战 | 附录 B + HB-07 | `本仓库可运行基线` + `外部参考实现` | 已实现 `appendix_b/core/` + HB-05 + HB-07 |
| 关卡 3 进阶数学工具箱 | `§23.1`～`§23.6`：GRPO/GSPO/SAPO/CISPO/DAPO、连续流/OT 与块扩散、InfoNCE/FAD、FOA/SO(3)、Kingman/CTMC、Hessian/KKT | 附录 C | `本仓库可运行基线` + `原理与选型` | 已实现 `codes/chapters/appendix_c/verify_gate3.py`（`23.1`～`23.6`）+ `23_appendix-advanced-math.md` |
| 经典多麦阵列底层 DSP 推导 | MVDR/GSC/WPE/NLMS/MUSIC 完整数学推导 | — | `明确排除` | 详见姊妹书 `microphone-array-signal-processing` |
| 纯文本 CUDA 算子与 3DGS 光栅化 | FlashAttention PTX、3DGS 光栅化内核、射频雷达声呐、侵入式神经外科手术 | — | `明确排除` | 超出音频/全模态语言模型范围 |
