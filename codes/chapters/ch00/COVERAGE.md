# 算法与领域覆盖矩阵（COVERAGE.md）

🌐 **简体中文** ｜ [English](COVERAGE_EN.md)

**[← 返回教学代码索引](../README.md)** · **[40 套 v3 独立核](../../kernels/README.md)** · **[18 套微玩具](../../toys/README.md)** · **[8 篇源码手册](research/README.md)** · **[278 仓上游锁表](upstream/README.md)**

本表登记全书 v3.0 **`1 + 8` 九册精装体系**全部 **44 篇主文**（`Vol.0` 导引卷 4 篇 + `Vol.1`–`Vol.5` 34 篇必读主干 + `Vol.6` 3 篇选修 + `Vol.7` 3 篇附录 A/B/C）、**1 篇网站延伸页**（[`docs/extensions/clinical-neuro-scientific-acoustics.md`](../../../docs/extensions/clinical-neuro-scientific-acoustics.md)）、**4 篇 Layer-4 活体生态看板**（[`ecosystem/`](../../../ecosystem/README.md)）与 **8 篇 Layer-2 源码研究手册**（`HB-00`–`HB-07`）的核心算法与工程覆盖归类。每个条目从四类标签（`本仓库可运行基线`、`外部参考实现`、`原理与选型`、`明确排除`）标定主覆盖状态；`明确排除` 与其他三类严格互斥。

| 主题域 | 核心条目 | 主责卷章（v3.0） | 覆盖状态 | 零 GPU 内核 / 交互工具 / 上游参考 |
|---|---|---|---|---|
| 导读、入门前哨与接口度量尺 | 适用人群与路线、10 分钟零 GPU 原型、五档硬件显存账、声音 I/O 与语谱图、音频进 LLM 接口与 20 问索引 | `Vol.0`（`00`、`00a`、`00b`、`00c`） | `本仓库可运行基线` + `原理与选型` | `ch00/quickstart_demo.py`、`ch00/first_omni_lab.py`、`toy01`、`Sim-01`、`HB-00` |
| 问题定义、速率失配与六类范式 | 采样率到 token 速率阶梯、$O(T^2)$ 算力膨胀、级联信息瓶颈、六范式预算与语音税 | `Vol.1 · Ch01` | `本仓库可运行基线` + `原理与选型` | `ch01/core/rate_mismatch.py` + `HB-05` |
| 数字音频物理、时钟漂移与经典特征 | PCM/WAV/Opus 封装、双晶振 SRO 漂移与 ASRC、STFT/COLA、HTK vs Slaney Mel、YIN 基频、倒谱/LPC/MFCC | `Vol.1 · Ch02` | `本仓库可运行基线` | `g01`–`g05` + `ch00/core/` + `toy01` + `Sim-01` + `Lab 1` |
| 前端门控：降噪、AEC3、唤醒与端点检测 | 谱减/Wiener 音乐噪声、Post-AEC 双路分叉、KWS、四态施密特滞回 VAD 与语义端点检测 | `Vol.1 · Ch03` | `本仓库可运行基线` + `外部参考实现` | `g06`–`g07` + `ch02/core/` + `omni_mini/s01` + `SOURCES.lock.json` Cat 6/9 |
| 连续音频编码器与八类 SSL 表征 | Whisper/FastConformer Cache-Aware 分块、AuT/BEATs/EAT/Dasheng、跨模态模长校准、wav2vec 2.0/HuBERT/WavLM 等八类 SSL | `Vol.1 · Ch04–05` | `本仓库可运行基线` + `外部参考实现` | `g08` + `ch02/core/` + `Lab 1` + `SOURCES.lock.json` Cat 1 |
| 流式 ASR、旗舰架构、对齐与说话人智能 | CTC/前缀束搜索/浅融合与 ILME、Pruned RNN-T/TDT、Whisper 30 s 滑窗、TCPGen 热词偏置、强制对齐、同传、AAM-Softmax/AS-Norm/EER、Powerset 分离与 AVSR | `Vol.1 · Ch06–09` | `本仓库可运行基线` + `外部参考实现` | `g09`–`g17` + `ch05/core/` + `toy04` + `Sim-04` + `r01`/`r04`/`r05` + `HB-02` + Cat 3/9 |
| 通用声景、音乐理解与副语言情感 | CLAP/Audio-LLM 声景事件、音乐结构、反讽与副语言情感、说话人去偏、Audio-Blind 捷径检测与听觉场景分析 | `Vol.2 · Ch10–11` | `本仓库可运行基线` + `外部参考实现` | `ch07/core/clap_infonce_ser.py` + `toy13` + `Sim-17` + `HB-02` |
| 全模态主干底层与 Thinker 旗舰剖析 | 多帧率前端、BBPE 词表偏移、3D 交错 TMRoPE、稀疏 MoE 模态均衡、Gated DeltaNet WY 分块并行、Qwen2.5/3/3.5/3.8-Omni、Fun-Audio-Chat、MiMo-Audio、Gemma 4 | `Vol.2 · Ch12–14` | `本仓库可运行基线` + `外部参考实现` | `g18`–`g21` + `ch04/core/` + `toy06`/`toy16`/`toy18` + `Lab 2` + `HB-02` + Cat 2 |
| 声学多跳推理、长记忆与机械可解释性 | RoPE 长 CoT 衰减与重注入、Audio-Zoom 12.5→100 Hz 复听、听觉工具调用、AudioSAE（L1/Top-K/JumpReLU）与 SARSteer SVD 正交安全转向 | `Vol.2 · Ch15–16` | `本仓库可运行基线` + `外部参考实现` | `g22`–`g23` + `ch07/core/interp_probing_patching.py` + `toy15`/`toy17` + `Sim-17` + `r07` + `omni_mini/s02`/`s05` |
| 可插拔流式语音输出与神经编解码基础 | VQ-STE/EMA 死码复活/RVQ/FSQ、普通话四声 $f_0$ 坍塌、Griffin-Lim 相位重建、Mimi/X-Codec 2.0/NeuCodec/MOSS-Audio-Tokenizer/Qwen-TTS-12Hz 与 OLA 声码器 | `Vol.3 · Ch17` | `本仓库可运行基线` + `外部参考实现` | `g24`–`g25` + `ch03/core/` + `toy02`/`toy03` + `Lab 1` + `HB-01` + Cat 1 |
| 全双工实时交互与四大全双工架构 | 进麦到回耳 16 步主链、WebRTC AEC3 PBFDAF、VAP 256 态轮次预测、回馈词 HOLD vs 抢话 YIELD、Moshi 80 ms 17 流并行、时分复用、无编解码连续双流、冻结旁路与 SSM 前沿 | `Vol.3 · Ch18–20` | `本仓库可运行基线` + `外部参考实现` | `g26`–`g28` + `ch11/core/` + `toy07`/`toy18` + `Lab 4` + `omni_mini/s03` + `HB-04` + Cat 6 |
| 实时 Voice Agent 工程与边界 | WebRTC/SIP 传输黑洞、V2V 延迟拆解、xgrammar 双集合 FSM 受限解码、异步工具/MCP、打断回滚、蓝牙 HFP/PSTN 陷阱与选型架构 | `Vol.3 · Ch21` | `本仓库可运行基线` + `外部参考实现` | `g29` + `ch12/core/` + `Lab 4` + `ws01` + `HB-04`/`HB-07` + Cat 6 |
| 全模态流式推理服务、量化与毫秒回滚 | FlashAttention 在线 Softmax、前缀哈希与 PagedAttention 异步 Prefill、投机采样/MTP、vLLM-Omni/SGLang-Omni、异构量化与 DeltaNet 8 快照回滚 | `Vol.3 · Ch22` | `本仓库可运行基线` + `外部参考实现` | `g30`–`g32` + `ch13/core/` + `toy10`/`toy18` + `Lab 6` + `r06`/`r08` + `ws04` + `HB-04` + Cat 5 |
| 双轨音频数据清洗与全模态预训练 | Emilia-Pipe/YODAS 去重防污染、多域温度采样、合成递归塌缩、Varlen `cu_seqlens` 打包与 3D TMRoPE 重置 | `Vol.4 · Ch23` | `本仓库可运行基线` + `外部参考实现` | `g33` + `ch09/core/data_pretraining.py` + `toy08` + `Sim-09`/`Sim-21` + `omni_mini/s04` + `ws03` + `HB-03` + Cat 4 |
| 多模态 SFT、防遗忘与离线偏好优化 | LoRA/MoLoRA 模态路由、`labels=-100` 梯度隔离、文本回放防遗忘、DPO/SimPO/KTO 偏好对齐 | `Vol.4 · Ch24` | `本仓库可运行基线` + `外部参考实现` | `g34` + `ch10/core/` + `Sim-09`/`Sim-21` + `r02` + `ws03`/`ws05` + `HB-03`/`HB-07` |
| 音频在线强化学习：六大优化器与四大战场 | 策略梯度直觉、KL $k_3$ 方向、GRPO/DAPO/Dr.GRPO/GSPO/CISPO/SAPO、MGRD 反事实遮音门控、ATAR、DuplexPO 关键窗掩码与 `§26.5` Talker 专栏 | `Vol.4 · Ch25–26` + 附录 C `§C.1` | `本仓库可运行基线` + `外部参考实现` | `g35`–`g36` + `ch10/core/grpo_dpo_diffro_toy.py` + `toy09`/`toy15` + `Lab 5` + `r03` + `ws05` + `HB-03` |
| 全模态音频安全、伪造定位、水印与合规 | 语音越狱/对抗攻击、JALMBench/SACRED-Bench、SARSteer 正交防御、ASVspoof 5/PartialSpoof `min-tDCF`、潜空间水印、McAdams 匿名化与 7 项全球法规 | `Vol.4 · Ch27–28` | `本仓库可运行基线` + `外部参考实现` | `g37` + `ch17/core/` + `toy12`/`toy17` + `Sim-13` + `r07` + `omni_mini/s05` + `ws04`/`ws05` + Cat 8 |
| 144 语料、21 类标注标本与 125 评测基准 | 269 项有效语料与基准（144 语料 + 125 基准 + `B46` 墓碑）、`SPEC-01`–`SPEC-21` 标注标本、四红线八要素、AR-01 遮音门禁、SI-SDR/STOI/LUFS、七赛道 65 基准与 60 真题 + 5 难例剖析 | `Vol.5 · Ch29–34` + `HB-06` | `本仓库可运行基线` + `原理与选型` | `g38` + `ch14/core/` + `toy14` + `Sim-12` + `eval_bench.py` + `omni_mini/s06` + `ws02` + `datasets_benchmarks_ssot.json` + Cat 7 |
| 选修：现代声学生成、连续潜空间与离散扩散 | 1D 双峰 OT-CFM（Euler vs Heun）、Sway Sampling、双条件 CFG、CosyVoice 3/Qwen3-TTS/Pocket-TTS、MELLE/$\sigma$-VAE、吸收态 MDLM 与 VRPO | `Vol.6 · Ch35` + 附录 C `§C.2` | `本仓库可运行基线` + `外部参考实现` | `g39` + `ch06/core/` + `ch16/core/` + `toy05` + `Lab 3` + Cat 3 |
| 选修：音乐、宽带音效、音画同步与开放分离 | AudioLDM 2、MusicGen、YuE/ACE-Step 1.5/DiffRhythm 2、MMAudio、HunyuanVideo-Foley、LTX-2、Meta SAM Audio 指令分离与音画同步 | `Vol.6 · Ch36` | `本仓库可运行基线` + `外部参考实现` | `ch08/core/` + `toy05` + `Lab 3` + Cat 3 |
| 选修：空间阵列前端、数字人与具身安全 | GCC-PHAT 符号约定、2 麦 MVDR、FOA $\mathrm{SO}(3)$ 旋转、SE-ASR 失配、助听器 2 ms 梳状延迟、实时数字人口型与 VoiceGuard 具身急停 | `Vol.6 · Ch37` + 附录 C `§C.5` | `本仓库可运行基线` + `外部参考实现` | `g40` + `ch15/core/` + `ch18/core/` + `toy11` + `Lab 6` + `Sim-16` + 姊妹书联动 + Cat 8/9 |
| 网站延伸：临床病理、神经脑机与生物工业声学 | 普通话四声坍塌、口吃/构音障碍、HeAR/OPERA 呼吸音、ECoG/sEMG/SPARC、Perch 2.0/BirdNET/NatureLM-audio 与轴承 BPFO 诊断 | [网站延伸页](../../../docs/extensions/clinical-neuro-scientific-acoustics.md) | `本仓库可运行基线` + `外部参考实现` | `ch19/core/` + `Lab 1` 声调预设 + Cat 9 |
| Layer-4 活体生态：计费 TCO、季度选型与退市日历 | 27 条 API 生命周期公告、实时 API 商业计费与 TCO 盈亏平衡、7 大赛道季度选型与 29 条四层许可陷阱 | [`ecosystem/`](../../../ecosystem/README.md)（4 篇） | `原理与选型` | `reports/snapshots/2026-12.json` + 站点 `ecosystem.html` 工作台 |
| 附录 A/B/C：符号轴序、全栈排障与六大新定理 | `N1`–`N9` 与 90 公式命名空间、11 旗舰张量轴序、8 类崩溃速查与 30 问评审、[`40_appendix-advanced-math.md`](../../../chapters/40_appendix-advanced-math.md) `§C.1`–`§C.6`（RL/扩散/TMRoPE-DeltaNet-SARSteer/InfoNCE-FAD/HOA-$\mathrm{SO}(3)$/Kingman-KKT） | `Vol.7 · 附录 A/B/C`（`38`–`40`） | `本仓库可运行基线` + `原理与选型` | `appendix_a/core/`、`appendix_b/core/`、`appendix_c/verify_gate3.py`（`23.1`–`23.6`）+ `ex01`–`ex38` + `CAP-01`–`CAP-16` |
| 卷八源码剖析与零 GPU 实战营 | 8 篇源码手册（`HB-00`–`HB-07`）、20 组（25 文件）HF Config 标本、5 座零 GPU 实战营（28 项冒烟）与 6 站 Omni-Mini | `Vol.8`（`HB-00`–`HB-07` + `workshops/01..05/`） | `本仓库可运行基线` + `外部参考实现` | `codes/omni_mini/`、`codes/recipes/`、`workshops/01..05/`、`assets/configs/specimens/` |
| 经典多麦阵列底层 DSP 完整推导 | MVDR/GSC/WPE/NLMS/MUSIC 完整数学与硬件推导 | — | `明确排除` | 详见姊妹书 `microphone-array-signal-processing` |
| 纯文本 CUDA 算子、3DGS 光栅化与侵入式手术 | FlashAttention PTX、3DGS 光栅化内核、射频雷达声呐、侵入式神经外科手术 | — | `明确排除` | 超出音频与全模态语言模型范围 |
