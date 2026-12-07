# 算法与领域覆盖矩阵（COVERAGE.md）

🌐 **简体中文** ｜ [English](COVERAGE_EN.md)

本表登记全书 24 篇主文档与 7 篇 Layer-2 研究手册中各项核心算法与工程主题的唯一覆盖归类，每个条目仅落入四种互斥状态之一：`本仓库可运行基线`、`外部参考实现`、`原理与选型`、`明确排除`。

| 主题域 | 核心条目 | 主责章节 | 覆盖状态 | 零 GPU 内核 / 上游参考 |
|---|---|---|---|---|
| 数学与深度学习预备 | 采样/SQNR、dB、Softmax/CE/KL、STFT/Mel、Conv1D 感受野、自/交叉注意力与 GQA、RoPE/TMRoPE、VQ/RVQ/FSQ、CTC、Delay Pattern、OT-CFM/CFG | 第 0 章 | `本仓库可运行基线` | `ch00/core/math_foundations.py`（`E00-01`～`E00-16`） |
| 听觉前端与 SSL | STFT/Mel、wav2vec 2.0、HuBERT、WavLM、Whisper 编码器、BEATs/EAT/AuT、5 类投影器 | 第 2 章 | `本仓库可运行基线` + `外部参考实现` | 已实现 `ch02/core/` + `SOURCES.lock.json` C1 |
| 神经编解码器与声码器 | EnCodec、DAC、Mimi、SpeechTokenizer、X-Codec 2.0、S3Tokenizer、FocalCodec/ZipCodec、Qwen-TTS-12Hz、Code2Wav | 第 3 章 | `本仓库可运行基线` + `外部参考实现` | 已实现 `ch03/core/` + HB-01 |
| 多流与全模态主干 | Delay Pattern、RQ-Transformer、Thinker–Talker、3D TMRoPE、Qwen2.5/3/3.5/3.8-Omni、MiMo-Audio、GLM-4-Voice、Gemma 4 | 第 4 章 | `本仓库可运行基线` + `外部参考实现` | 已实现 `ch04/core/` + Lab 2 + HB-02 |
| 语音识别、同传与说话人 | CTC/RNN-T/TDT/AED/LLM-ASR、后 ASR 文本层（ITN/稳定器）、Hibiki/Wait-k、ECAPA-TDNN/Pyannote/Sortformer | 第 5 章 | `本仓库可运行基线` + `外部参考实现` | 已实现 `ch05/core/` + HB-02 |
| 语音合成与对话发声 | VALL-E、CosyVoice 2/3、Qwen3-TTS、F5-TTS、MaskGCT、前 TTS 文本卫生、多音字 G2P、CAPT 发音评测 | 第 6 章 | `本仓库可运行基线` + `外部参考实现` | 已实现 `ch06/core/` + Lab 3 + HB-02 |
| 通用音频理解、SER 与推理 | CLAP、SALMONN、Qwen2-Audio、Audio Flamingo 3、Emotion2Vec、Step-Audio-R1 倒置扩展、音频机理可解释性（AudioSAE） | 第 7 章 | `本仓库可运行基线` + `外部参考实现` | 已实现 `ch07/core/` + HB-02 |
| 音乐、音效、原生 AV 与分离 | AudioLDM 2、MusicGen、YuE、ACE-Step 1.5、MMAudio、LTX-2、Meta SAM Audio | 第 8 章 | `本仓库可运行基线` + `外部参考实现` | 已实现 `ch08/core/` + Lab 3 + HB-02 |
| 全双工对话与轮次控制 | L0–L3 分级、五态机、Moshi、PersonaPlex、MiniCPM-o 4.5、Smart-Turn v3/Deepgram Flux、回馈词分辨 | 第 9 章 | `本仓库可运行基线` + `外部参考实现` | 已实现 `ch09/core/` + Lab 4 + HB-04 |
| Voice Agent 系统工程 | WebRTC/SIP、V2V 延迟分解、异步工具与打断回滚、Gander 小脑-大脑、亚百毫秒记忆、客户端/蓝牙 HFP 陷阱、`$/min` 经济学 | 第 10 章 | `本仓库可运行基线` + `外部参考实现` | 已实现 `ch10/core/` + Lab 4 + HB-04 |
| 预训练、数据与音频 RL | Emilia/YODAS v3、遗忘抑制、DPO/SimPO/KTO、GRPO/GSPO、DiffRO、MGRD、DuplexPO | 第 11 章 + 附录 C | `本仓库可运行基线` + `外部参考实现` | 已实现 `ch11/core/` + Lab 5 + HB-03 |
| 流式推理、蒸馏与端侧 | vLLM-Omni/SGLang-Omni/VoxServe、少步 MeanFlow/LSD、动态剪枝、三子系统异构量化（T-Mimi）、llama.cpp-omni | 第 12 章 | `本仓库可运行基线` + `外部参考实现` | 已实现 `ch12/core/` + Lab 6 + HB-04 |
| 评测、榜单与选型 | 6 组同口径 SOTA 矩阵、四条评测红线、WER 归一化与 Audio-LLM 裁判陷阱、四层许可与帕累托选型树 | 第 13 章 | `本仓库可运行基线` + `原理与选型` | 已实现 `ch13/core/` + HB-06 + `2026-12.json` |
| 空间音频与阵列前端衔接 | 麦克风阵列前端-Codec 相位耦合、SE-ASR 失配、SELM/LLaSE-G1/UniSE、FOA 空间 LLM、助听器延迟墙 | 第 14 章 | `本仓库可运行基线` + `原理与选型` | 已实现 `ch14/core/` + 姊妹书联动 |
| 连续潜空间与离散扩散 LM | MELLE、CALM/Pocket-TTS、VibeVoice、VoxCPM2、DIFFA-2、LLaDA-TTS、Omni-Diffusion + VRPO | 第 15 章 | `本仓库可运行基线` + `原理与选型` | 已实现 `ch15/core/` + 附录 C `§21.2` |
| 安全、局部伪造、水印与合规 | VoiceJailbreak/AdvWave、ASVspoof 5/PartialSpoof、AudioSeal/Redwing 内生水印、PeakNetFP、EU AI Act/GB 45438 | 第 16 章 | `本仓库可运行基线` + `外部参考实现` | 已实现 `ch16/core/` + HB-06 |
| 数字人、GUI 与 Audio-VLA | LivePortrait/Ditto/Avatar Forcing 口型同步、Voice-to-GUI、VITA-E/Audio-VLA/ListenVLA/VoiceGuard | 第 17 章 | `本仓库可运行基线` + `原理与选型` | 已实现 `ch17/core/` |
| 多语声调、临床、神经与生物 | 声调 $f_0$ 坍塌、语码转换、无障碍口吃、HeAR/OPERA、ECoG/sEMG/SPARC、Perch 2.0/DCASE Task 2 | 第 18 章 | `本仓库可运行基线` + `原理与选型` | 已实现 `ch18/core/` + Lab 1 声调预设 |
| 经典多麦阵列底层 DSP 推导 | MVDR/GSC/WPE/NLMS/MUSIC 完整数学推导 | — | `明确排除` | 详见姊妹书 `microphone-array-signal-processing` |
| 纯文本 CUDA 算子与 3DGS 光栅化 | FlashAttention PTX、3DGS 光栅化内核、射频雷达声呐、侵入式神经外科手术 | — | `明确排除` | 超出音频/全模态语言模型范围 |
