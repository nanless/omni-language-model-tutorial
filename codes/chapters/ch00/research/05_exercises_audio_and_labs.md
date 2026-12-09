# 手册 05 · 339 道零 GPU 练习、112 段音频与 6 个浏览器实验室指南（HB-05）

🌐 **简体中文** ｜ [English](../research_en/05_exercises_audio_and_labs.md)

> **手册定位**：本手册是全书 **25 篇双语主章节**（含独立代码与音频套件的 [第 10a 章](../../../../chapters/10a_data-engineering-and-multimodal-pretraining.md)）与 **8 篇 Layer-2 工程手册**（`HB-00`～`HB-07`）对应 Layer-1 零 GPU 教学资产的实操指南与验收总账，涵盖 **36 个纯 NumPy 核心模块**、**339 道稳定编号练习**（`E00-01`～`E20-12` 含 `E10a-01`～`E10a-08`）、**330+ 项单元测试**、**2 × 158 张双语插图**（91 份量化图 JSON 报告 + 67 张概念图）、附录 C 关卡 3 验证器、**18 章 112 段确定性 WAV 与 `--guide`/`--check` 契约**、**16 段 CC0 / CC-BY-4.0 真实短语音锚点规范**，以及 **6 个升级版免安装离线浏览器实验室**；完成零 GPU 实操后可直接衔接 [手册 07 · 端到端生产实战](07_capstone_voice_agent_and_omni_sft.md)。
>
> **证据徽章**：本页按 [`README.md`](README.md) 约定标注 **`[A-一手源码核验]`** 与 **`[C-隔离环境复现配方]`**；全部路径、练习编号、CLI 参数与音频清单均直接核验自本仓库当前代码树。

---

## 1. 学习者起步：统一 CLI 速查卡与 30 分钟实操路线（`[A-一手源码核验]`）

本教材在 Layer 1 严格执行“**零 GPU、零网络、纯 NumPy 确定性**”承诺：读者只需在任意 macOS、Linux 或 Windows 笔记本上安装根目录 [`requirements.txt`](../../../../requirements.txt) 锁定的基础包，即可离线运行全部 **339 道练习**、盲听 **112 段受控 WAV**，并在浏览器中双击体验 **6 个互动实验室**。

### 1.1 统一零 GPU 运行器 CLI 速查卡（Unified CLI Cheat Sheet）

共享无外部依赖运行框架 [`codes/chapters/ch00/cli_runner.py`](../cli_runner.py) 已在全书全部 **23/23** 套零 GPU 实验入口（`ch00`–`ch18` 含 `ch10a` 与 `appendix_a`–`appendix_c`）完整实装统一命令行接口，彻底告别运行单章即刷屏满页原始字典的困扰：

| 统一标志 | 参数写法与含义 | 初学者典型用法 |
| :--- | :--- | :--- |
| `--list` | 仅列出本章练习表（不执行计算），含难度徽章、认识论标签与公式号 | 动手前先看清本章有哪些 `[T1 热身]` 与 `[T2 推导]` 题 |
| `-e` / `--exercise` | 按稳定编号单跑或逗号多选（不区分大小写，输错提示相近题号） | `--exercise E10a-01` 或 `-e E10a-02,E10a-03` |
| `--tier` | 按难度分级筛选：`1`=`T1 热身`、`2`=`T2 推导`、`3`=`T3 实验`、`4`=`T4 系统` | `--tier 1` 先热身，或 `--tier 1,2` 连做热身与手算校验 |
| `--trace` | 开启分步教学追踪，逐行打印 `[Step 01]` 中间标量、物理单位与张量形状 | 配合单题使用，把纸笔推导每一步和数值对齐 |
| `--json` | 输出确定性 NumPy 安全 JSON（适合脚本比对或课堂自动批改） | `--exercise E10a-06 --json` |
| `--lang` | 终端输出语言切换：`zh`（默认中文）或 `en`（英文） | `--list --lang en` |
| `-q` / `--quiet` | 静默执行并返回结果字典，不向标准输出打印 | 供单元测试或二次教学脚本静默调用 |

```bash
# 0. 在仓库根目录创建并激活零 GPU 主环境
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. 先跑 15 分钟入门前哨与第 0 章基础数学练习
.venv/bin/python -m codes.chapters.ch00.quickstart_demo
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises

# 2. 统一 CLI 速查演示（以第 10a 章 8 道数据工程与预训练实验为例）
.venv/bin/python -m codes.chapters.ch10a.chapter10a_experiments --list
.venv/bin/python -m codes.chapters.ch10a.chapter10a_experiments --exercise E10a-01 --trace
.venv/bin/python -m codes.chapters.ch10a.chapter10a_experiments --tier 1 --trace
.venv/bin/python -m codes.chapters.ch10a.chapter10a_experiments --exercise E10a-03 --json
.venv/bin/python -m codes.chapters.ch10a.chapter10a_experiments --list --lang en

# 3. 音频盲听三步导览模式（--guide）与零写入完整性校验（--check）
.venv/bin/python -m codes.chapters.ch04.examples.generate_ch04_audio --guide
.venv/bin/python -m codes.chapters.ch10a.examples.generate_ch10a_audio --guide
.venv/bin/python -m codes.chapters.ch11.examples.generate_ch11_audio --guide
.venv/bin/python -m codes.chapters.ch04.examples.generate_ch04_audio --check
```

> **难度分级与认识论双徽章说明**：`--list` 会为每道题标出两类标签，帮助初学者分清“可直接搬进生产的真算法”与“教学机理演示”。
>
> - **难度四档（`--tier 1|2|3|4`）**：`[T1 热身]` 建立直观量级、`[T2 推导]` 纸笔公式对拍、`[T3 实验]` 改参数观察退化、`[T4 系统]` 跨模块工程预算。
> - **认识论三层**：`[精确算法]` 可直接迁移至 PyTorch/C++ 生产代码；`[机理仿真]` 用小维度真实信号或矩阵复现物理效应；`[现象学模型]` 用解析响应曲线刻画论文趋势，仅用于建立直觉。

### 1.2 只有 30 分钟？初学者三步听觉与实验起步路线

1. **第 0～10 分钟（免安装双实验室）**：浏览器双击打开 [Lab 1](../../../../assets/readme/lab/lab01_mel_rvq_codec.html) 拖动 `Q=1→8` 并勾选“普通话四声反例”；再打开 [Lab 4](../../../../assets/readme/lab/lab04_duplex_latency_bargein.html) 勾选“咖啡馆噪声回馈词”，亲眼看清级联 1150 ms 误切与全双工 320 ms 续说。
2. **第 10～20 分钟（`--guide` 盲听四组新旧典型失效）**：运行上方 `--guide` 命令，按提示依次盲听 `ch04` 多流错位 80 ms 幽灵双回声、`ch10a` 野外音频清洗与 Gen-8 递归塌缩、`ch11` 冻结 ASR 诱发的机器人慢速顿读，以及 `ch12` 声码器全 INT4 金属蜂鸣。
3. **第 20～30 分钟（单题 `--trace` 亲手对拍）**：执行 `chapter10a_experiments --exercise E10a-01 --trace` 与 `quickstart_demo`，把终端逐步打印的形状和分贝值与正文公式逐项对应。

---

## 2. 全书 25 章 339 道零 GPU 练习与 36 个纯 NumPy 内核映射表（`[A-一手源码核验]`）

全书 **25 篇双语章节**中，除导读（`00_overview.md`）与入门前哨（`00a_quickstart.md`，对应 `quickstart_demo.py`）外，第 0～18 章（含独立套件 **第 10a 章**）与附录 A、B 共编排 **339 道稳定编号练习**（`E00-01`～`E20-12` 与 `E10a-01`～`E10a-08`），附录 C 配有独立关卡 3 数值验证器 `verify_gate3.py`。

全套套件共包含 **1 个基础练习脚本 + 19 个章级实验脚本 + 3 个附录验证器**（合计 **23 套**），底层共享 **36 个唯一实现的纯 NumPy 算法核**（跨章仅引用不重复复制，其中 `ch13`–`ch18` 6 个门面模块拆分为 20 个 `<= 550` 行聚焦子模块）。

### 2.1 导读、数学预备与底层核心架构（第 0～4 章，共 80 题）

| 章节文件与主题 | 练习编号与题数 | 零 GPU 运行命令（`-m` 模块路径） | 底层纯 NumPy 算法核（`codes/chapters/...`） | 核心数值与机制验证要点 |
| :--- | :---: | :--- | :--- | :--- |
| `00a_quickstart.md`<br>15 分钟入门前哨 | 演示脚本 | `codes.chapters.ch00.quickstart_demo` | 复用 `ch00/core/math_foundations.py` | 4 步串联波形→Mel→RVQ→V2V 延迟直觉 |
| `00_math-foundations.md`<br>第 0 章 · 数学与深度学习预备 | `E00-01`～`E00-16`<br>**16 题** | `codes.chapters.ch00.chapter00_exercises` | `ch00/core/math_foundations.py` | 混叠折叠、PCM SQNR、稳健 Softmax、RoPE、CTC、1D OT-CFM；**`E00-12` 核验 NeuCodec 8D FSQ `[4]*8`（$4^8=65{,}536$）**与 S3 Tokenizer `[3]*8` |
| `01_problem-definition.md`<br>第 1 章 · 问题定义与六大范式 | `E01-01`～`E01-12`<br>**12 题** | `codes.chapters.ch01.chapter01_experiments` | `ch01/core/rate_mismatch.py` | 采样率→token 速率阶梯、$O(T^2)$ 算力膨胀、六范式预算与语音税剖析 |
| `02_acoustic-frontends-ssl.md`<br>第 2 章 · 听觉前端、SSL 与投影 | `E02-01`～`E02-16`<br>**16 题** | `codes.chapters.ch02.chapter02_experiments` | `ch02/core/stft_mel.py`<br>`ch02/core/receptive_field.py`<br>`ch02/core/ssl_kmeans_projector.py` | COLA 完美重建、HTK vs Slaney Mel、因果卷积感受野、k-means 离散单元与 5 类投影器 |
| `03_neural-codecs-tokenizers.md`<br>第 3 章 · 神经编解码器与声码器 | `E03-01`～`E03-18`<br>**18 题** | `codes.chapters.ch03.chapter03_experiments` | `ch03/core/vq_rvq_fsq.py`<br>`ch03/core/vocoder_gan_flow.py` | STE 有限差分梯度、EMA 死码复活、RVQ 残差衰减、**`E03-09` FSQ 满利用率与 NeuCodec 8D `[4]*8`（800 bps @ 50 Hz，`2509.09550`）**、棋盘格伪影与 OLA 消爆音 |
| `04_multistream-omni-architectures.md`<br>第 4 章 · 多流自回归与全模态主干 | `E04-01`～`E04-18`<br>**18 题** | `codes.chapters.ch04.chapter04_experiments` | `ch04/core/delay_pattern.py`<br>`ch04/core/rope_tmrope.py`<br>`ch04/core/attention_kv_cache.py` | 5 种多流调度打包/解包与因果锥核验、3D TMRoPE 40 ms 时钟、增量 GQA KV 缓存等价性 |

### 2.2 核心任务体系（第 5～8 章，共 68 题）

| 章节文件与主题 | 练习编号与题数 | 零 GPU 运行命令（`-m` 模块路径） | 底层纯 NumPy 算法核（`codes/chapters/...`） | 核心数值与机制验证要点 |
| :--- | :---: | :--- | :--- | :--- |
| `05_asr-translation-speaker.md`<br>第 5 章 · ASR、同传与说话人 | `E05-01`～`E05-18`<br>**18 题** | `codes.chapters.ch05.chapter05_experiments` | `ch05/core/ctc_rnnt_beam.py`<br>`ch05/core/s2st_waitk_diarize.py` | 对数域 CTC/RNN-T 前后向梯度、前缀束搜索反例、LCP 去闪烁稳定器、Wait-$k$ LAAL 与 DER/cpWER |
| `06_tts-speech-generation.md`<br>第 6 章 · 语音合成与对话发声 | `E06-01`～`E06-18`<br>**18 题** | `codes.chapters.ch06.chapter06_experiments` | `ch06/core/tts_align_prosody.py`<br>`ch06/core/tts_flow_g2p.py` | AR 重复/跳词熵警报、单调时长展开、块感知流匹配、前 TTS 清洗、G2P 与无切分 CTC-GOP |
| `07_audio-understanding-reasoning.md`<br>第 7 章 · 理解、情感、推理与可解释性 | `E07-01`～`E07-16`<br>**16 题** | `codes.chapters.ch07.chapter07_experiments` | `ch07/core/clap_infonce_ser.py`<br>`ch07/core/interp_probing_patching.py` | 对称 InfoNCE 梯度、声学韵律 SER 分类、倒置扩展模拟、逐层探针、因果激活修补与稀疏自编码器 |
| `08_music-sfx-av-generation.md`<br>第 8 章 · 音乐、音效、原生 AV 与分离 | `E08-01`～`E08-16`<br>**16 题** | `codes.chapters.ch08.chapter08_experiments` | `ch08/core/flow_matching_dit.py`<br>`ch08/core/av_sync_sam_audio.py` | OT-CFM 直线度 vs VP-SDE 曲率、双条件 CFG 过冲、音视频互相关偏置估计与 SAM Audio 双轨分离 |

### 2.3 实时对话、数据预训练、训练对齐、部署与评测（第 9～13 章含第 10a 章，共 96 题）

| 章节文件与主题 | 练习编号与题数 | 零 GPU 运行命令（`-m` 模块路径） | 底层纯 NumPy 算法核（`codes/chapters/...`） | 核心数值与机制验证要点 |
| :--- | :---: | :--- | :--- | :--- |
| `09_full-duplex-dialogue.md`<br>第 9 章 · 全双工对话与自然打断 | `E09-01`～`E09-18`<br>**18 题** | `codes.chapters.ch09.chapter09_experiments` | `ch09/core/duplex_state_machine.py`<br>`ch09/core/vad_eot_hangover.py` | 五态机全双工轨迹、回馈词与真打断判别、VAD 拖尾 ROC 曲线、440 Hz Prefill 锚定防抢话 |
| `10_voice-agent-engineering.md`<br>第 10 章 · Voice Agent 工程与经济学 | `E10-01`～`E10-18`<br>**18 题** | `codes.chapters.ch10.chapter10_experiments` | `ch10/core/latency_simulator.py`<br>`ch10/core/turn_rollback_memory.py` | 蒙特卡洛 5 级 $p95/p99$ 尾延迟、打断毫秒截断防幻影上下文、代际围栏、$O(K^2)$ 缓存失效计费与盈亏平衡 |
| `10a_data-engineering-and-multimodal-pretraining.md`<br>第 10a 章 · 音频数据工程与全模态预训练 | **`E10a-01`～`E10a-08`**<br>**8 题**（含 3 工作例题） | `codes.chapters.ch10a.chapter10a_experiments` | `ch10a/core/data_pretraining.py` | SALAD 缩放律与前向 KL、10 片段 Emilia `S1–S6` 清洗漏斗、4-gram MinHash LSH、六源四层许可防污、Synchformer 5 时延对齐、Gen 0→10 递归塌缩、四模态损失重加权与 ARIA/WebDataset 吞吐（支持全套统一 CLI） |
| `11_sft-preference-and-audio-rl.md`<br>第 11 章 · 多阶段对齐与音频 RL | `E11-01`～`E11-18`<br>**18 题** | `codes.chapters.ch11.chapter11_experiments` | `ch11/core/data_curriculum_mixer.py`<br>`ch11/core/grpo_dpo_diffro_toy.py` | 温度采样与文本回放遗忘曲线、DPO/SimPO 梯度、GRPO 零方差坍塌、GSPO 序列比率与 DiffRO Gumbel 梯度 |
| `12_streaming-serving-edge.md`<br>第 12 章 · 流式推理、蒸馏与端侧 | `E12-01`～`E12-18`<br>**18 题** | `codes.chapters.ch12.chapter12_experiments` | `ch12/core/kv_cache_vram.py`<br>`ch12/core/hetero_quantization.py`<br>`ch12/core/consistency_pruning_toy.py` | 多流 KV 显存与 Roofline 带宽模型、按帧移归一化 RTF、三子系统异构量化 SQNR 与少步 MeanFlow/动态剪枝 |
| `13_evaluation-benchmarks-selection.md`<br>第 13 章 · 数据集、榜单与选型验收 | `E13-01`～`E13-16`<br>**16 题** | `codes.chapters.ch13.chapter13_experiments` | `ch13/core/wer_normalizer_traps.py` | 编辑距离与插入幻觉 >100% WER、归一化器 4 pp 幻影漂移、cpWER 最小置换、裁判偏置与硬约束选型 |

### 2.4 前沿扩展专题与三大附录（第 14～21 章，共 95 题 + 关卡 3 验证器）

| 章节文件与主题 | 练习编号与题数 | 零 GPU 运行命令（`-m` 模块路径） | 底层纯 NumPy 算法核（`codes/chapters/...`） | 核心数值与机制验证要点 |
| :--- | :---: | :--- | :--- | :--- |
| `14_spatial-array-enhancement-bridge.md`<br>第 14 章 · 空间音频与阵列前端衔接 | `E14-01`～`E14-14`<br>**14 题** | `codes.chapters.ch14.chapter14_experiments` | `ch14/core/spatial_foa_bridge.py` | AmbiX FOA 主动声强 DOA 与扩散度、单声道 RVQ 空间坍缩、OPD 伪影观测叠加与助听器 <5 ms 梳状墙 |
| `15_continuous-and-diffusion-audio-lm.md`<br>第 15 章 · 连续潜空间与离散扩散 LM | `E15-01`～`E15-14`<br>**14 题** | `codes.chapters.ch15.chapter15_experiments` | `ch15/core/discrete_diffusion_toy.py` | $\sigma$-VAE 防连续漂移、吸收掩码前向转移、连续时间 ELBO 权重、置信度并行解掩与 VRPO 反向方差缩减 |
| `16_safety-watermarking-privacy.md`<br>第 16 章 · 安全、伪造定位、水印与合规 | `E16-01`～`E16-14`<br>**14 题** | `codes.chapters.ch16.chapter16_experiments` | `ch16/core/{adversarial_pgd, spoof_tdcf_hysteresis, latent_watermarks, privacy_fingerprint}.py` | 样本级/潜空间水印抗 RVQ 重编码、PartialSpoof 帧级定位、min-tDCF/EER、McAdams 匿名与 `SB 942 / AB 853` 合规审计 |
| `17_embodied-av-avatars-gui-agents.md`<br>第 17 章 · 数字人、GUI 与 Audio-VLA | `E17-01`～`E17-12`<br>**12 题** | `codes.chapters.ch17.chapter17_experiments` | `ch17/core/{multiclock_sync, avatar_rendering, gui_and_audiovla}.py` | 24 kHz 音频主时钟 × 25–30 fps 动作 × 10 Hz 机器人同步、EBU R37 `[-60,+40] ms` / ITU-R BT.1359-1 口型窗与 VoiceGuard <100 ms 急停 |
| `18_multilingual-clinical-bioacoustics.md`<br>第 18 章 · 声调、临床、神经与生物声学 | `E18-01`～`E18-14`<br>**14 题** | `codes.chapters.ch18.chapter18_experiments` | `ch18/core/tonal_clinical_bio_toy.py` | 普通话四声低码率 $f_0$ 坍塌、语码转换评估、口吃误截、临床混杂因素偏移、80 ms ECoG 解码与轴承 BPFO 故障频谱 |
| `19_appendix-symbols-math.md`<br>附录 A · 全局符号、轴序与数值陷阱 | `E19-01`～`E19-15`<br>**15 题** | `codes.chapters.appendix_a.verify_appendix_a` | `appendix_a/core/numerical_traps.py` | 15 项跨仓真实数值陷阱复现（Softmax 溢出、Log-Mel 下限欠流、HTK/Slaney 混用、偶数 FSQ 漏预平移、`(B,Q,T)` 轴序转置、帧移 RTF、CTC 空白折叠与 Whisper 归一化虚降 WER） |
| `20_appendix-guide.md`<br>附录 B · 学习路线、排障树与综合实战 | `E20-01`～`E20-12`<br>**12 题** | `codes.chapters.appendix_b.verify_appendix_b` | `appendix_b/core/cascade_triage.py` | 六级 Voice Agent 故障归因树（L1–L6 上游物理优先）、端到端系统验收打分与瓶颈根因定量定位 |
| `21_appendix-advanced-math.md`<br>附录 C · 关卡 3 进阶数学工具箱 | `§21.1`～`§21.6`<br>**6 组定理核验** | `codes.chapters.appendix_c.verify_gate3` | `appendix_c/verify_gate3.py`（含缩放平方 `expm` 与 PSD 安全 Bures FAD） | DPO 配分函数消去、CTMC 反幂等半群、InfoNCE 下界与秩亏 PSD FAD、FOA $\mathrm{SO}(3)$ Wigner-D、Kingman G/G/1 与满 $2^B$ 电平 KKT 位宽分配 |

---

## 3. 全书 18 套确定性合成音频（112 段 WAV）与 `--guide` 盲听导览（`[A-一手源码核验]`）

语音与全模态教材中的关键失效机制——如混叠折返、多流错位回声、数据清洗与递归塌缩、WER reward hacking、INT4 声码器蜂鸣、FOA 空间坍缩与普通话四声拉平——仅看曲线难以形成感官直觉。全书已完成 **18 章共 112 段确定性合成 WAV** 与对应 `MANIFEST.json` 的全量落地（较前期新增 **`ch04` 2 段、`ch10a` 4 段、`ch11` 4 段**），仅第 1、13 章、导读/前哨及三篇附录偏重理论或指标而不配独立合成音频。

下表列出全部 **18 套 / 112 段 WAV** 的清单、脚本路径与核心听觉对照；全部 **18/18** 套生成器均同时支持零写入 **`--check`** 只读校验与 **`--guide`** 三步盲听导览卡片：

| 章节目录 | 音频数量 | 生成与校验脚本路径（均支持 `--check` 与 `--guide`） | 核心听觉对照机制与典型文件名 |
| :--- | :---: | :--- | :--- |
| `ch00/audio/` | **4** | `ch00/examples/generate_ch00_audio.py`（`--check` / `--guide`） | 16 kHz 干净扫频 vs 4 kHz 混叠折返；16-bit vs 4-bit 均匀 PCM 量化噪声 |
| `ch02/audio/` | **6** | `ch02/examples/generate_ch02_audio.py`（`--check` / `--guide`） | 干净元音、STFT COLA 完美重建、40-bin vs 8-bin Mel 逆重建、50 Hz vs 12.5 Hz 步幅压缩 |
| `ch03/audio/` | **8** | `ch03/examples/generate_ch03_audio.py`（`--check` / `--guide`） | 参考音 vs RVQ `Q=1/2/4`（50～200 bps）渐进清晰、FSQ 3 级 vs 8 级网格、硬切块爆音 vs OLA 平滑拼接 |
| **`ch04/audio/`** | **2** | `ch04/examples/generate_ch04_audio.py`（`--check` / `--guide`） | **新增多流对齐对照**：`ch04_multistream_aligned.wav`（`q=1` 与 `q=2..8` 0 ms 融合）vs `ch04_multistream_misaligned.wav`（`+80 ms` 即 1 Mimi 帧错位诱发幽灵双回声金属涂抹） |
| `ch05/audio/` | **6** | `ch05/examples/generate_ch05_audio.py`（`--check` / `--guide`） | 干净语音、5 dB 低信噪比、静音幻觉诱发段、说话人 A/B 参考与双讲重叠混音 |
| `ch06/audio/` | **6** | `ch06/examples/generate_ch06_audio.py`（`--check` / `--guide`） | 中性/高兴高基频/低沉慢速韵律对照；CFG `w=1` 欠引导、`w=3` 均衡与 `w=8` 共振峰过冲失真 |
| `ch07/audio/` | **6** | `ch07/examples/generate_ch07_audio.py`（`--check` / `--guide`） | 兴奋/平静/迟疑副语言情绪、警报+人声与雨声+风铃声学场景、事件先后时序 `A→B` vs `B→A` |
| `ch08/audio/` | **6** | `ch08/examples/generate_ch08_audio.py`（`--check` / `--guide`） | 和弦目标轨 + 打击乐残差轨 → 混合轨 → SAM Audio 分离目标轨；音画同步 vs 120 ms 音画失步 |
| `ch09/audio/` | **10** | `ch09/examples/generate_ch09_audio.py`（`--check` / `--guide`） | 200 ms 平滑接话 vs 1200 ms 迟钝 VAD、迟疑误切 vs EOT 保持、回馈词续说 vs 误停、真打断退让、回声自打断循环 vs AEC 干净打断、440 Hz Prefill |
| `ch10/audio/` | **6** | `ch10/examples/generate_ch10_audio.py`（`--check` / `--guide`） | 16 kHz 宽带原声、5% 丢包零填充 vs 线性 PLC 补包、蓝牙 HFP CVSD 8 kHz、PSTN G.711 3.4 kHz 截断与 AEC 回声泄漏 |
| **`ch10a/audio/`** | **4** | `ch10a/examples/generate_ch10a_audio.py`（`--check` / `--guide`） | **新增数据清洗与塌缩对照**：`ch10a_wild_noisy_bgm_clipped.wav`（2.88 dB SNR + 60 Hz 嗡声 + 2.71% 削波）vs `ch10a_emilia_cleaned_speech.wav`（46.9 dB 清洗语音）；`ch10a_collapse_gen0_natural_prosody.wav`（$f_0$ 33.57 Hz）vs `ch10a_collapse_gen8_monotone.wav`（8 代塌缩至 1.44 Hz、方差降 99.82%） |
| **`ch11/audio/`** | **4** | `ch11/examples/generate_ch11_audio.py`（`--check` / `--guide`） | **新增音频 RL 对齐对照**：`ch11_wer_reward_hacking_robotic.wav`（3.20 s 机械平调 142 Hz + 240 ms 顿读）vs `ch11_prosody_kl_guarded_natural.wav`（2.20 s 自然韵律）；`ch11_grpo_collapse_high_temp_jitter.wav`（帧间跳变 63.31 Hz + 卡顿毛刺）vs `ch11_gspo_aligned_smooth_speech.wav`（3.50 Hz 顺滑基频） |
| `ch12/audio/` | **8** | `ch12/examples/generate_ch12_audio.py`（`--check` / `--guide`） | FP32 参考音、混合精度（INT8+FP32 尾层）vs 全 INT4 声码器蜂鸣、编码器 W4A8 vs W4A4 擦音退化、16 步 ODE vs 2 步朴素 Euler 坍缩 vs 2 步 MeanFlow |
| `ch14/audio/` | **8** | `ch14/examples/generate_ch14_audio.py`（`--check` / `--guide`） | 带噪混响输入、激进降噪音乐噪声、观测叠加平衡、生成式重建、FOA 左右 $\pm 45^\circ$ 双耳渲染 vs 单声道空间坍缩、助听器 12 ms vs 2 ms 梳状滤波 |
| `ch15/audio/` | **6** | `ch15/examples/generate_ch15_audio.py`（`--check` / `--guide`） | 参考短语、低码率离散蜂鸣、无 $\sigma$-VAE 连续自回归漂移 vs $\sigma$-VAE 稳定生成、离散扩散 2 步 vs 8 步并行解掩 |
| `ch16/audio/` | **8** | `ch16/examples/generate_ch16_audio.py`（`--check` / `--guide`） | 真实参考、局部拼接篡改、高频对抗扰动、环境音提示注入、波形水印洁净 vs RVQ 重编码被洗掉 vs 潜空间水印存活、McAdams 声纹匿名 |
| `ch17/audio/` | **4** | `ch17/examples/generate_ch17_audio.py`（`--check` / `--guide`） | 数字人口型同步锚点 vs 120 ms 滞后失步、机器人接触滑动撞击声、车间噪声下 VoiceGuard 急停指令 |
| `ch18/audio/` | **10** | `ch18/examples/generate_ch18_audio.py`（`--check` / `--guide`） | 普通话四声清晰 vs 低码率声调坍塌、口吃卡顿延长、构音障碍含糊、干咳与哮鸣呼吸音、鸟鸣调频啁啾与 8 kHz 混叠、健康轴承 vs 外圈故障 BPFO 冲击 |

> **听觉安全与盲听提示**：试听前请先调低设备音量并关闭系统自动响度均衡；多声道或双耳样本（如 `ch09`、`ch14`）建议佩戴耳机核对声像，同一实验组内所有文件均共享显式导出增益，确保响度变化忠实反映物理机制而非播放器自动增益。

---

## 4. 16 段 CC0 / CC-BY-4.0 真实短语音锚点治理规范（`[A-一手源码核验]`）

> **当前落地状态透明说明**：本仓库现已全量交付上述 **112 段确定性纯 NumPy 合成 WAV**；下列 **16 段真实短语音锚点**目前处于“**六字段治理规范已锁定、第三方原音按合规流程分批待入库**”状态，本地目录暂不含真实录音文件，便于初学者明确资产边界而不必在仓库内空搜。

按照 [`THIRD_PARTY.md`](../THIRD_PARTY.md) 确立的双轨听觉架构，每段真实短语音锚点（2～4 秒，覆盖干净朗读、普通话声调、中英混说、背景噪声、自然回馈词与轻微混响）在合入仓库前须同时满足六项准入契约：

1. **许可白名单**：音源仅限 **CC0 1.0**（如 Mozilla Common Voice 公域子集）或 **CC-BY-4.0**（如 LibriSpeech、FLEURS 及明确标注 CC-BY 的 AISHELL-3/VoxPopuli 摘录），不引入任何 **CC-BY-NC**（如 Emilia、WenetSpeech、Expresso）或受限机构协议语料（如 Fisher、Switchboard、IEMOCAP、CANDOR）。
2. **时长与体积上限**：裁切为 2～4 秒教学短片段，统一单声道 16 kHz / 24 kHz PCM16 编码，不存储完整长录音。
3. **保留原许可声明**：在 [`THIRD_PARTY.md`](../THIRD_PARTY.md) 中逐条保留原始许可文本与完整署名，不对第三方录音套用仓库自身的 MIT 或 CC BY-NC-SA 4.0 再许可。
4. **六字段溯源锁表**：在 `MANIFEST.json` 与 `THIRD_PARTY.md` 同步登记原始下载 URL、精确许可证标识、裁剪起止秒数（`start_s, end_s`）、WAV 文件 SHA-256、完整作者/语料署名与关联教学章节。
5. **共享增益与禁止二次修音**：真实锚点若与降噪/量化/编解码对照样本同组呈现，同样适用同组共享导出增益契约，不隐蔽施加响度最大化处理。
6. **只读完整性验证**：真实锚点一经锁入 `MANIFEST.json`，由质量门禁校验磁盘字节与登记哈希一致，防止无意覆盖或重编码失真。

---

## 5. 六个升级版免安装离线浏览器互动实验室与校验指南（`[A-一手源码核验]` / `[C-隔离环境复现配方]`）

`assets/readme/lab/` 目录已完整发布 **6 个单文件、零构建、零 CDN、可双击离线运行的双语浏览器互动实验室**：含 **5 个音频/WebAudio 实验室**（`lab01`、`lab03`、`lab04`、`lab05`、`lab06`）与 **1 个纯视觉多流调度实验室**（`lab02`），全部通过 `node assets/readme/lab/export-labs.mjs --check --verbose` 验证。

六个实验室共享四项工程约束：暖色高对比度无障碍配色、兼容 `file://` 的 `?lang=zh|en` 实时双语切换、全部含音频实验禁用自动播放并锁定固定导出增益（附音量安全提示），以及至少一个一键触发的**“关键反例”**开关。其中 **Lab 5** 与 **Lab 6** 进一步面向初学者采用聚焦分页组织：**Lab 5** 划分为 **4 个聚焦标签页**逐一拆解音频强化学习四大算法，**Lab 6** 划分为 **`6A / 6B` 2 个聚焦标签页**分别承载第 12 章异构量化显存与第 14 章 FOA 空间声场，避免多算法同屏堆叠造成过载。

### 5.1 六大浏览器实验室与“关键反例”全景对照表

| 编号与文件路径 | 难度与分页结构 | 关联章节 | 实装交互控件与可视化画布 | 一键“关键反例”开关（实测 / 规格） | 对应 Python 交叉验证核 |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **Lab 1**<br>[`lab01_mel_rvq_codec.html`](../../../../assets/readme/lab/lab01_mel_rvq_codec.html) | `★ 入门必做`<br>单页交互 | `00a`、第 2、3、18 章 | `原始参考 (PCM) / Q=1 / Q=2 / Q=4 / Q=8` 切换 + `toneToggle` 普通话四声复选框；固定增益 `0.28` 本地 16 kHz WAV 试听；$f_0$/$F_1$ 量化轨迹画布与码率 / SNR 指标 | **普通话四声轮廓反例**：在 `Q=1 (75 bps)` 极低码率下，连续上升/全降基频被压成 2 档粗糙阶梯（`F0=26.9%`），听感声调明显拉平 | `ch02/core/stft_mel.py`<br>`ch03/core/vq_rvq_fsq.py`<br>`ch18/core/tonal_clinical_bio_toy.py` |
| **Lab 2**<br>[`lab02_delay_pattern_tmrope.html`](../../../../assets/readme/lab/lab02_delay_pattern_tmrope.html) | `★★ 架构进阶`<br>单页可视化 | 第 4 章 | `Flatten / Parallel / MusicGen Delay / Moshi RQ-Depth / Qwen3 3D TMRoPE` 五模式 + 时长预设（`30 s / 120 s / 600 s`）+ 单步/自动步进；$T \times Q$ 因果锥网格与 40 ms 时钟画布（纯视觉无音频） | **10 min Flatten 爆炸反例**：75 Hz × 8 码本展平至 600 s，序列暴涨至 360,000 步（175.8 GiB MHA KV Cache，相对 30 s 膨胀 20×，注意力 FLOPs 增 400×） | `ch04/core/delay_pattern.py`<br>`ch04/core/rope_tmrope.py` |
| **Lab 3**<br>[`lab03_flow_matching_ode.html`](../../../../assets/readme/lab/lab03_flow_matching_ode.html) | `★★ 架构进阶`<br>单页交互 | 第 6、8、12 章 | `OT-CFM / VP-SDE / 2-step MeanFlow` 三范式 + NFE 滑块（`1–32`）+ CFG 滑块（`1.0–8.0`）+ Oracle 参考音开关；2D 共振峰 $(F_1, F_2)$ 轨线与频谱双画布 + 固定增益 `0.24` 试听 | **双反例**：A. **CFG $w_{\mathrm{cfg}}=8.0$ 过冲**诱发刺耳金属削波（`clip=42.0%`）；B. **2 步朴素 Euler 弯曲扩散坍缩**（切至 2 步 MeanFlow 即时对照） | `ch08/core/flow_matching_dit.py`<br>`ch12/core/consistency_pruning_toy.py` |
| **Lab 4**<br>[`lab04_duplex_latency_bargein.html`](../../../../assets/readme/lab/lab04_duplex_latency_bargein.html) | `★ 入门必做`<br>单页交互 | `00a`、第 9、10 章 | `级联管线 (1150 ms)` vs `原生全双工 (320 ms)` 架构切换 + `发送提问 / 立即打断 / 重置` + `cafeToggle`；五态机面板、V2V 延迟瀑布（标示 200 ms 人类轮次间隔）与回滚事件日志 | **咖啡馆回馈词误打断反例**：用户在背景噪中说“嗯/对”，级联能量 VAD 触发 `false_barge_in` 误切 620 ms，原生全双工保持 `DUAL` 平滑续说 | `ch09/core/duplex_state_machine.py`<br>`ch09/core/vad_eot_hangover.py`<br>`ch10/core/latency_simulator.py` |
| **Lab 5**<br>[`lab05_grpo_diffro_alignment.html`](../../../../assets/readme/lab/lab05_grpo_diffro_alignment.html) | `★★★ 算法深潜`<br>**4 个聚焦标签页** | 第 11 章、附录 C | 拆分为 **4 个聚焦标签页**：① **Tab 1** WER reward hacking 盲听与韵律护栏（`w_pro`）；② **Tab 2** GRPO 零方差坍塌与 GSPO 序列级 MoE 稳态（`G, p, σ_R`）；③ **Tab 3** DiffRO 温度旋钮（`T_g`）偏差–方差曲线；④ **Tab 4** DuplexPO 手术掩码（`λ_FCDR, W_i`）防语音税 | **双反例**：A. **全相同奖励组零方差坍塌**（$\sigma_R=0 \Rightarrow \hat{A}_j \equiv 0$）；B. **单指标 WER reward hacking**（实听平调机械腔） | `ch11/core/grpo_dpo_diffro_toy.py` |
| **Lab 6**<br>[`lab06_quantization_vram_spatial.html`](../../../../assets/readme/lab/lab06_quantization_vram_spatial.html) | `★★★ 部署深潜`<br>**2 个聚焦标签页（`6A / 6B`）** | 第 12、14 章 | 拆分为 **`6A / 6B` 双聚焦标签页**：**`6A`（第 12 章）** 7B / 30B-A3B 三子系统独立精度与 H100 显存并发计算器；**`6B`（第 14 章）** 可拖拽 2D 方位角罗盘、AmbiX FOA 有功声强与双耳试听 | **双反例**：A（`6A`）. **声码器全 INT4 量化**（PESQ 跌至 2.32 并实听金属电流底噪）；B（`6B`）. **FOA 单声道混缩**（有功声强归零、声像坍缩正中） | `ch12/core/kv_cache_vram.py`<br>`ch12/core/hetero_quantization.py`<br>`ch14/core/spatial_foa_bridge.py` |

### 5.2 自动化校验契约与 Node.js ↔ Python 数学内核交叉验证（`[A-一手源码核验]`）

全部 **6 个实验室（`lab01`～`lab06`）**均将纯数学与 DSP 逻辑完整隔离在 `<script id="lab-model">` 代码块中，分别导出确定性模型对象 **`Lab1`～`Lab6`**。零外部依赖验证脚本 [`assets/readme/lab/export-labs.mjs`](../../../../assets/readme/lab/export-labs.mjs) 在沙盒 `vm.Context` 与轻量级 DOM/Canvas/AudioContext 模拟环境中一次性完成三类验收：

1. **离线与听觉安全门禁**：校验 0 外链 CDN、0 自动播放或初始化期自动发声，且全部 5 个含音频实验室均展示音量安全提示并守住固定共享导出增益；
2. **数值与声学不变量**：直接执行 `Lab1`～`Lab6` 核验 RVQ SNR 阶梯、Delay Pattern 与 10 min Flatten 步数/KV 显存、OT-CFM/CFG 削波率、1150 ms vs 320 ms 打断状态机、GRPO 零方差与 GSPO 方差压缩、T-Mimi PESQ 与 FOA 单声道坍缩；
3. **双语零泄漏验收**：以 `?lang=en` 遍历全部模式与反例开关，断言标题、DOM、`aria-label` 与所有 Canvas `fillText/strokeText` 输出均为 **0 残留 CJK 字符**。

```bash
# 规范一键全量核验 6 个实验室（含详细数值与 ?lang=en 零 CJK 报告）
node assets/readme/lab/export-labs.mjs --check --verbose
```

如需针对单个纯数学核执行独立的 Node.js ↔ Python 跨语言逐项对拍，可直接抽取 `<script id="lab-model">` 中的 `Lab2` 并与 `ch04/core/delay_pattern.py` 中的 `generalized_delay_schedule` 实时比对：

```bash
# Node.js 抽取 Lab2 导出指标，并由 .venv/bin/python 与纯 NumPy 核断言精确一致
node --input-type=module -e '
import fs from "node:fs";
import vm from "node:vm";
const html = fs.readFileSync("assets/readme/lab/lab02_delay_pattern_tmrope.html", "utf8");
const m = html.match(/<script[^>]*id=["\x27]lab-model["\x27][^>]*>([\s\S]*?)<\/script>/);
if (!m) throw new Error("Missing <script id=lab-model>");
const ctx = vm.createContext({ Math, Float64Array, Int32Array, Uint8Array, ArrayBuffer, DataView });
vm.runInContext(`${m[1]}; globalThis.__MODEL = Lab2;`, ctx);
const res = {
  delay_30s: ctx.__MODEL.computeMetrics("delay", 30, false),
  steps_375_8: ctx.__MODEL.delayScheduleSteps(375, 8),
};
console.log(JSON.stringify(res));
' | .venv/bin/python -c '
import json, sys
from codes.chapters.ch04.core.delay_pattern import generalized_delay_schedule, make_delay_offsets
js = json.load(sys.stdin)
grid = generalized_delay_schedule(375, make_delay_offsets(8, mode="delay"))
assert js["steps_375_8"] == js["delay_30s"]["steps"] == grid.shape[0] == 382
print("Node Lab2 <-> Python generalized_delay_schedule parity OK:", grid.shape)
'
```

---

## 6. 维护者参考：`io_contracts.py` 安全契约与全仓 CI 校验（`[A-一手源码核验]`）

> **面向贡献者与审校人员**：普通学习者完成 §1～§5 即可覆盖全部学习与实验内容；仅在修改核心算法、重绘 158 张插图或新增 WAV 资产时，须按本节契约执行全量门禁。

### 6.1 同组共享导出增益与 `io_contracts.py` 五项铁律

直接核验 `codes/chapters/ch00/examples/generate_ch00_audio.py` 与 [`codes/chapters/ch00/io_contracts.py`](../io_contracts.py)，全仓音频与报告资产严格执行五项铁律：

1. **同组共享显式导出增益（`shared_group_gain_no_per_file_peak_norm`）**：同一对照实验组内所有 WAV 乘以相同 `export_gain`，不做逐文件峰值归一化；编码前校验 `peak_linear <= 0.999` 并施加 20 ms 平方正弦淡入淡出消除首尾爆音。
2. **bit 级确定性 PCM16 编码**：使用双精度 `float64` 合成，经 `np.rint(scaled * 32768.0)`（向偶舍入、无抖动）裁剪至 `[-32768, 32767]` 后写入小端 16-bit WAV，确保跨平台逐字节一致的 SHA-256 摘要。
3. **安全听觉前端规范**：所有 HTML `<audio>` 标签禁用自动播放并默认附音量安全提示。
4. **`io_contracts.py` 六大文件与 JSON 前置契约**：`validate_parent_chain` 阻断父路径穿越与符号链接异常；`validate_asset_directory` 校验目录成员完整集合；`strict_json_loads` 拒绝重复键及 `NaN`/`Infinity`；`same_metadata` 递归校验类型与值；`validate_report_destination` 与 `write_json_report` 经同目录临时文件 `os.replace` 原子落盘。
5. **只读 `--check` 校验协议**：运行 `generate_chXX_audio --check` 时在内存中重算全部 WAV，比对生成器 SHA-256、`MANIFEST.json` 与磁盘字节，全程零写入、零修改。

### 6.2 全仓非循环单元测试与便携 CI 门禁命令

单元测试遵循**非循环验证原则**：所有数值断言均来自纸笔闭式解析解（Nyquist 混叠频率、SQNR 理论值、CTC 6 路径穷举和）、中心有限差分梯度核对（STE、CTC、DPO、SimPO、GRPO、DiffRO 相对误差 `< 1e-6`）或物理守恒律（Parseval 能量守恒、CTMC 概率守恒与 $\mathrm{SO}(3)$ 等变性），不以被测函数自身的输出作为期望值。

```bash
# 1. 运行全书 330+ 项单元测试（覆盖 ch00-ch18 含 ch10a、三篇附录与对抗门禁）
.venv/bin/python -m unittest discover -s tests -v

# 2. 执行音频、91 份分图报告（158 张插图）、6 个实验室、语言栏、文风与双语质量门禁
.venv/bin/python -m codes.chapters.ch00.examples.generate_ch00_audio --check
.venv/bin/python scripts/portable_figure_report_checks.py
node assets/readme/lab/export-labs.mjs --check
.venv/bin/python scripts/language_bars.py --check
.venv/bin/python scripts/style_lint.py --strict
.venv/bin/python scripts/quality_check.py
.venv/bin/python scripts/quality_check_en.py
.venv/bin/python scripts/run_portable_ci.py
```

---

## 延伸与关联导航

- 从零 GPU 练习进阶到端到端生产实战（工作坊 1：亚 400 ms WebRTC + MCP 语音智能体；工作坊 2：双语 Omni LoRA 微调与量化部署）：详见 [手册 07 · 端到端 Voice Agent 与 Omni 微调综合实战](07_capstone_voice_agent_and_omni_sft.md)。
- 全书 25 章、8 篇手册、158 张双语插图与 91 份量化报告权威总清单：详见 [`scripts/book_manifest.json`](../../../../scripts/book_manifest.json) 与 [`COVERAGE.md`](../COVERAGE.md)。
- 第三方组件与真实短语音锚点许可登记：详见 [`THIRD_PARTY.md`](../THIRD_PARTY.md)。
- 评测红线、初学者 Top-10 速查卡、定量榜单快照与四层许可审计：详见 [手册 06 · 语料、榜单、许可与勘误总账](06_benchmarks_errata_and_licenses.md)。
