# 第 11 章 · 旗舰语音识别系统架构、多阶段训练配方与工业选型全景

🌐 **简体中文** ｜ [English](../chapters_en/11_flagship-asr-architectures.md)

> **阅读耗时预估**：零基础精读约 **50～60 分钟**；已掌握 CTC、RNN-T、TDT 与基础注意力机制的工程师，可直接对照各节的“3 秒骨架锚定卡”与真实配置字段剖析，在 **25 分钟**内完成架构选型定位。
>
> **前置衔接与实操入口**：本章承接第 6 章的语音识别算法基础（CTC 折叠、RNN-T/TDT 格点与混合解码），转向真实开源权重与生产级架构的逐层拆解。读者可随时对照仓库配置标本清单 [`CONFIGS_MANIFEST.json`](../assets/configs/specimens/CONFIGS_MANIFEST.json)（本章对比的 6 份原厂配置文件均位于 `assets/configs/specimens/`，可直接离线核验），并在 §11.5 联动已落盘的交互式格点微模拟器 [`sim04_ctc_rnnt_lattice.html?embed=1&tab=rnnt`](../assets/readme/lab/sim04_ctc_rnnt_lattice.html?embed=1&tab=rnnt)，核对 CTC、RNN-T 与 TDT 跳步解码及流式延迟权衡。

在掌握 CTC、RNN-T、TDT 与注意力编码器-解码器（AED）的核心方程之后，语音工程师进入实际项目时仍会遇到一个现实难题：同样标注为“开源语音识别模型”，为何 `Whisper-large-v3` 在单卡 H200 上的离线吞吐为 `471×`，`Parakeet-TDT-0.6B-v3` 能跑到 `14,320×`，而 `IBM Granite-Speech-5.0-470M-TurboCTC` 冲到 `21,435×`？为何 `FireRedASR2S` 与 `Qwen3-ASR` 在中文和方言场景占据明显优势，而 `Voxtral-Mini-4B-Realtime` 能在推理期无需重新训练就动态切换 `240 ms`、`480 ms` 或 `960 ms` 的实时延迟？

答案并不藏在抽象的论文口号里，而是写在每一家模型的张量下采样倍率、注意力感受野形状、多阶段训练配方、推理期延迟电路以及 `config.json` 关键字段之中。本章采用“**首席模型 6 步全展 + 同族模型 1 行‘3 秒骨架锚定卡’加差异主骨头**”的剖析方法，沿四大技术谱系系统拆解 10 款代表性 ASR 旗舰与前沿坐标，最后沉淀为可跨版本复用的 12 字段架构对比卡与工程选型决策树。

> **评测口径隔离提醒（防榜单混排）**：本章引用的公开英文 Open ASR 指标严格区分三套独立榜单口径，互不混排——① **Legacy 8-Set**（单卡 A100，含 AMI、Earnings22、GigaSpeech、LibriSpeech clean/other、SPGISpeech、TED-LIUM v3、VoxPopuli）；② **Paper 7-Set / 7-Set 无 TED-LIUM**（各论文或中期快照独立口径）；③ **Revised 9-Set（含 URGENT24 噪声轨）**（单卡 H200，含 7 个公开集加 2 个私有集，噪声比例显著更高）。中文 4 集统一采用 AISHELL-1、AISHELL-2 iOS、WenetSpeech-net 与 WenetSpeech-meeting 均值 CER 口径。

---

<a name="sec-11-1"></a>

## 11.1 现代 ASR 架构演进总图：四大路线与瓶颈转移

过去几年，语音识别的主流架构并非线性替代关系，而是围绕三个物理矛盾反复权衡：**声学帧率压缩与时间分辨率的矛盾**、**自回归语境纠错与流式低延迟的矛盾**，以及**海量弱监督通用性与细分语种精度的矛盾**。原始 `16 kHz` 波形经 `10 ms` 帧移提取梅尔谱后，每秒产生 `100` 帧特征；如果直接送进数十层的全局自注意力网络，一段 `30 s` 的录音就是 `3,000` 步，计算复杂度和显存占用会迅速膨胀。因此，几乎所有现代旗舰都在编码器前端引入了 `2×`、`4×`、`6×` 或 `8×` 卷积/帧拼接下采样，把送入深层网络的帧率分别压到 `50 Hz`、`25 Hz`、`16.7 Hz` 或 `12.5 Hz`。

![图 7-1 现代 ASR 四大架构路线演进总图：从 AED 到 TDT、非自回归 TurboCTC 与严格因果 LLM-ASR](../figures/svg/svg_v3_v1_08_flagship_asr_evolution.svg)

*图 7-1 展示现代语音识别的四条演化干线：上方为编码器-解码器（AED）与多任务协议分支；中上为工业极速流式（FastConformer + TDT）；中下为非自回归并行（SAN-M / 金字塔 Conformer + TurboCTC）；下方为大模型融合（AuT / 严格因果滑窗编码器 + 投影器 + LLM）。*

从吞吐与延迟的第一性原理出发，可以写出单句时长为 $D_{\mathrm{audio}}$ 秒、输出文本长度为 $U$ 个 token 时的推理总耗时分解式。系统总耗时由声学编码器前向耗时与解码器自回归步进耗时叠加而成，其中自回归步数 $N_{\mathrm{dec}}$ 决定了整体吞吐上限：

$$
T_{\mathrm{infer}}(D_{\mathrm{audio}}, U) = T_{\mathrm{enc}}\!\left(\frac{f_{\mathrm{mel}}\, D_{\mathrm{audio}}}{r_{\mathrm{sub}}}\right) + \sum_{u=1}^{N_{\mathrm{dec}}} T_{\mathrm{step}}(u), \qquad
\mathrm{RTFx} = \frac{D_{\mathrm{audio}}}{T_{\mathrm{infer}}(D_{\mathrm{audio}}, U)} \tag{11-1}
$$

其中，$f_{\mathrm{mel}} = 100\ \mathrm{Hz}$ 为标准 `10 ms` 帧移梅尔谱帧率，$r_{\mathrm{sub}}$ 为声学编码器综合下采样倍率（例如 `Whisper` 为 `2`，`FastConformer` 与 `AuT` 综合为 `8`，`SenseVoice` 的 LFR 为 `6`），$T_{\mathrm{enc}}(\cdot)$ 为编码器按降采样后帧数计算的前向耗时，$T_{\mathrm{step}}(u)$ 为解码器第 $u$ 步的自回归前向耗时，$N_{\mathrm{dec}}$ 为解码器实际执行的总步数。

观察式 (11-1) 即可一眼看清四大架构路线的数学分化。在非自回归 CTC（如 `SenseVoice`、`Granite-Speech-5.0-470M-TurboCTC`）中，解码阶段不存在串行自回归循环，$N_{\mathrm{dec}} = 1$（整句一次线性投影加贪心折叠即可完成），因此 $\mathrm{RTFx}$ 可以轻松突破上万倍。在 `Parakeet-TDT` 这类跳帧换能器中，编码器先做 `8×` 下采样将 `10 s` 语音压成 `125` 帧，再靠时长预测头跨帧跳跃，把 $N_{\mathrm{dec}}$ 压缩到传统 RNN-T 的约 `30%～40%`，同时用极轻的 `2` 层预测网络把单步耗时 $T_{\mathrm{step}}$ 压到微秒级。

反观 AED 与 LLM-ASR 路线，解码器往往拥有 `4` 层到 `32` 层以上的深层 Transformer，每吐一个子词都要执行一次串行矩阵乘与 KV Cache 读写。哪怕编码器把音频压到了 `12.5 Hz`，自回归步数 $N_{\mathrm{dec}} = U$ 依然构成了批量推理的显存带宽瓶颈。正因如此，业界在这条路上催生出三种工程进化：一是像 `Whisper-large-v3-turbo` 那样直接把解码器从 `32` 层剪枝蒸馏到 `4` 层；二是像 `Qwen3-ASR` 那样控制 LLM 基座规模在 `0.6B / 1.7B` 并配合动态注意力窗口兼顾流式与离线；三是像 `Voxtral-Mini-4B-Realtime` 那样让编码器采用严格因果滑窗注意力，并在解码层注入延迟条件归一化，在保持大模型纠错能力的同时把首字延迟压进数百毫秒。

| 架构路线 | 典型代表模型 | 编码后帧率与下采样 | 解码步数 $N_{\mathrm{dec}}$ 与并行度 | 静音幻觉风险 | 核心适用战场 |
|---|---|---|---|---|---|
| **1. 编码器-解码器（AED）** | Whisper-v3 / v3-Turbo、Canary-1B-v2、Cohere Transcribe 2.0 | `50 Hz`（`2×`）或 `12.5 Hz`（`8×`） | 串行 $U$ 步（整句全局交叉注意力） | 中～高（须配 VAD 与回退防线） | 多语离线听写、标点大小写、AST 语音翻译 |
| **2. 纯流式换能器（RNN-T / TDT）** | Parakeet-TDT-0.6B-v3 | `12.5 Hz`（`8×`） | 帧同步跳步，显著少于 $T+U$ | 极低（单调发射约束） | 工业级低延迟流式、高吞吐批量转写、自带词时间戳 |
| **3. 非自回归极速路线（NAR / CTC）** | SenseVoice、IBM Granite-Speech-5.0-470M-TurboCTC | `16.7 Hz`（LFR `6×`）或 `12.5 Hz`（金字塔 `8×`） | $N_{\mathrm{dec}} = 1$（整句一次并行输出） | 极低（无自回归复读回路） | 极速批处理、十毫秒级多任务标签与超低成本部署 |
| **4. 大模型融合（LLM-ASR）** | Qwen3-ASR、FireRedASR2-LLM、Voxtral-Realtime、Canary-Qwen-2.5B | `12.5 Hz`（`8×`）或 `16.7–25 Hz` | 串行 $U$ 步（大模型自回归 + KV 复用） | 中～高（依赖 VAD 或严格因果对齐） | 方言/歌唱/热词、长上下文语义纠错、实时对话底座 |

掌握这张演进地图后，下面按四个路线逐一解剖代表性旗舰，把抽象的范式名称还原为可核查的张量形状、训练阶段、延迟电路与真实配置参数。

---

<a name="sec-11-2"></a>

## 11.2 多语弱监督标杆：Whisper（Large-v3 与 v3-Turbo）

在现代开源语音识别历史上，`Whisper`（`arXiv:2212.04356`，代码与权重均为 **MIT** 许可）是真正意义上的“协议统一者”。在它之前，多语种语音识别通常需要把语种检测（LID）、语音端点检测、转写、标点恢复和语音翻译拆成五套独立模型串联；Whisper 证明了只要有足够规模的弱监督音文对，一个标准 Transformer 编码器-解码器配合统一的特殊控制 token 序列，就能把全部任务收进同一套参数中。

![图 7-2 Whisper 多任务编码器-解码器框架与特殊控制 token 协议示意（PF-01）](../figures/papers/tier1/PF-01.png)

*图 7-2 来自 OpenAI 官方开源仓库（PF-01，Radford 等人，MIT），直观呈现 Whisper 将 30 s 对数梅尔频谱送入卷积前端与双向 Transformer 编码器，再由解码器通过 `<|startoftranscript|>`、语种、任务与时间戳控制 token 统一完成转写、翻译与静音判定的多任务协议。*

<a name="sec-11-2-1"></a>

### 11.2.1 首席模型 6 步全展：Whisper-large-v3 与 v3-Turbo

**第一步：输入与编码流（固定 30 s 窗与 50 Hz 全向表示）**。Whisper 将所有输入波形统一重采样至 `16 kHz`，提取帧长 `25 ms`、帧移 `10 ms` 的对数梅尔谱（`large-v1/v2` 为 `80` 维梅尔频带，`large-v3` 与 `v3-Turbo` 升级为 `128` 维梅尔频带以保留更细腻的高频辅音与多语种谐波）。无论原音频只有 `2 s` 还是恰好 `30 s`，前端都会将其零填充或截断为固定长度 `3,000` 帧的张量 `(B, 128, 3000)`。接着经过两层一维卷积（第一层步长 `1`、卷积核 `3`，第二层步长 `2`、卷积核 `3`，激活函数 GELU），时间维减半为 `1,500` 帧（即 `50 Hz`、`20 ms/帧`），加上正弦绝对位置编码后送入 `32` 层标准 Pre-LN 双向 Transformer 编码器（隐藏维 `d_model = 1280`，`20` 个注意力头，前馈维 `5120`，总计约 `637M` 编码器参数）。需要特别注意，Whisper 编码器是纯 Transformer，内部不包含 Conformer 的深度可分离卷积模块。

**第二步：多任务控制 token 协议**。Whisper 解码器的精髓不在结构魔改，而在输入序列头部的确定性控制槽位。每次解码均以 `<|startoftranscript|>`（ID `50258`）起头，紧接语种标签（99 种语言之一，如 `<|zh|>` 或 `<|en|>`）、任务标签（`<|transcribe|>` 原语转写或 `<|translate|>` 译为英文），以及时间戳开关（开启则交替输出粒度为 `20 ms` 的离散时间 token `<|0.00|>`～`<|30.00|>`，关闭则插入 `<|notimestamps|>`）。若整段 `30 s` 窗内无人说话，目标序列直接预测 `<|nospeech|>` 结束，使静音检测与识别共享同一套解码词表。

**第三步：训练分阶段流程与 v3-Turbo 剪枝蒸馏**。初代 Whisper 基于 `680,000` 小时互联网弱监督音频训练；`large-v3` 将训练集扩充至约 `100` 万小时弱标音频与 `400` 万小时由 `large-v2` 生成的伪标签数据，同时将梅尔频带增至 `128` 维并把支持语种扩展至粤语在内的 `100` 个标签位（词表扩至 `51,866`）。然而 `large-v3` 拥有 `32` 层编码器加 `32` 层解码器（总计 `1.55B` 参数），线上每吐一个子词都要穿过 `32` 层自注意力与交叉注意力，延迟偏高。`Whisper-large-v3-turbo`（总参数 `809M`）给出了极为干脆的工程解法：**完整冻结或保留 `32` 层强声学编码器，把解码器从 `32` 层直接剪枝为 `4` 层**（从原 `32` 层中按均匀间隔抽取 `4` 层权重初始化，随后在相同规模多语数据上继续微调 `2` 轮）。由于声学表征已经由 `32` 层编码器充分提纯，`4` 层解码器足以完成文本拼写与跨注意力对齐，在几乎不损失常规英语精度（Legacy 8-Set 平均 WER 从 `7.44%` 温和移至 `7.83%`）的前提下，大幅压缩了解码器自回归步进耗时。

**第四步：推理流式与延迟电路（Seek 滑窗与三道防幻觉退火回路）**。原生 Whisper 的编码器是固定 `30 s` 双向全注意力，本身**不是严格因果流式模型**。面对超过 `30 s` 的长音频，官方推理管线维护一个时间游标 `seek`（以 `10 ms` 梅尔帧为单位，每窗最多推进 `3,000` 帧）：先解码当前 `30 s` 窗，读取解码输出里最后一个成对出现的结束时间戳，将游标 `seek` 推进到该时间戳位置再切下一个 `30 s` 窗（如果本窗未吐出成对结束时间戳，则硬推进整窗 `3,000` 帧，极易在窗边界把跨窗词拦腰切断）。为抑制弱监督模型在静音、音乐或低信噪比下陷入死循环复读，Whisper 在解码外围挂载了三道按优先级分段互斥的质量门阀电路，与[第 6 章 §6.5.2](10_streaming-asr-core-algorithms.md#sec-10-5-2)式 (10-12) 及教学核 `codes/kernels/g13_whisper_seek_window.py::evaluate_three_gates` 严格一致：

$$
\mathrm{Action}(w) = \begin{cases}
\mathrm{skip\text{-}silence}, & p_{\mathrm{no\_speech}}(w) > 0.6 \;\wedge\; \mathrm{avg\_lp}(\mathbf{y}_w) < -1.0, \\
\mathrm{fallback\text{-}temp}, & \mathrm{CR}_{\mathrm{zlib}}(\mathbf{y}_w) > 2.4 \;\vee\; \mathrm{avg\_lp}(\mathbf{y}_w) < -1.0, \\
\mathrm{accept}, & \text{otherwise}
\end{cases} \tag{11-2}
$$

其中，$\mathrm{CR}_{\mathrm{zlib}}(\mathbf{y}_w)$ 为窗口 $w$ 输出 UTF-8 字节长度与经 `zlib` 压缩后字节长度的比值（文本反复复读同一短句时压缩率急剧攀升，超过 `2.4` 即判为复读异常）；$\mathrm{avg\_lp}(\mathbf{y}_w)$ 为整窗输出 token 的平均对数概率（低于 `-1.0` 说明模型极度不自信）；$p_{\mathrm{no\_speech}}(w)$ 为首步预测 `<|nospeech|>` 的概率。

请务必留意前两支的**优先互斥逻辑**：当 $p_{\mathrm{no\_speech}}(w) > 0.6 \land \mathrm{avg\_lp}(\mathbf{y}_w) < -1.0$ 时，系统优先判定为 `skip-silence` 直接跳过该静音窗且**不触发温度回退**；仅当未命中静音分支、而满足 $\mathrm{CR}_{\mathrm{zlib}}(\mathbf{y}_w) > 2.4 \lor \mathrm{avg\_lp}(\mathbf{y}_w) < -1.0$ 时，才触发 `fallback-temp`，按温度阶梯 $T_{\mathrm{temp}} \in \{0.0, 0.2, 0.4, 0.6, 0.8, 1.0\}$ 逐级升温重跑。需要注意的是，当 `v3-Turbo` 被压缩至 `4` 层解码器后，其语音翻译任务（`translate`）的跨语重排容量显著下降，官方与社区实测均建议仅将其用于原语转写，不做跨语翻译。

**第五步：真实配置关键字段解剖**。对照仓库随仓标本 [`03_whisper_large_v3_turbo_config.json`](../assets/configs/specimens/03_whisper_large_v3_turbo_config.json)，可以逐项核对上述架构数字并非估算，而是直接锁死在推理配置里：

```json
{
  "architectures": ["WhisperForConditionalGeneration"],
  "num_mel_bins": 128,
  "max_source_positions": 1500,
  "max_target_positions": 448,
  "d_model": 1280,
  "encoder_layers": 32,
  "decoder_layers": 4,
  "encoder_attention_heads": 20,
  "decoder_attention_heads": 20,
  "encoder_ffn_dim": 5120,
  "decoder_ffn_dim": 5120,
  "decoder_start_token_id": 50258,
  "begin_suppress_tokens": [220, 50256],
  "median_filter_width": 7,
  "vocab_size": 51866
}
```

读懂这 `15` 个字段就抓住了 Whisper 工程调优的全部命门：`num_mel_bins: 128` 决定了绝不可误用旧版 `80` 维特征提取器；`max_source_positions: 1500` 锁死了 `30 s × 50 Hz` 的静态位置编码上限，无法直接塞入 `45 s` 音频；`max_target_positions: 448` 意味着单窗最多输出 `448` 个 token，快语速或密集汉字场景一旦触顶就会直接截断丢字；`encoder_layers: 32` 配 `decoder_layers: 4` 正是 `v3-Turbo` 剪枝蒸馏后的非对称骨架；`median_filter_width: 7` 则用于对交叉注意力权重做中值平滑，以支撑 DTW 词级时间戳提取。

**第六步：可证伪失效边界**。Whisper 系列存在三处可复现的硬边界：① **短句算力浪费与长静音幻觉**——对 `2 s` 短指令仍须补零算满 `30 s`（`1,500` 帧）编码器全注意力，且在 `> 10 s` 连续底噪下脱离 VAD 门控时极易吐出训练语料残留字幕（如“请不吝点赞订阅”）；② **中文远场会议精度短板**——在中文 4 集同口径基准中，`Whisper-large-v3` 均值 CER 为 `9.86%`（其中 WenetSpeech-meeting 远场高达 `18.87%`），大幅落后于中文专精底座；③ **非流式与 448 token 截断**——原生结构不支持零等待流式增量解码，用 `faster-whisper` 或滑窗强行改造时必须在外层自行维护 LCP 稳定器与 VAD 切分（详见第 8 章）。

> **随仓 3 联试听：干净语音、5 dB 噪声与静默幻觉触发器（共享导出增益 `1.005`，播放前请先调低音量）**

| 随仓对照音轨（`16 kHz` WAV） | 时长 | RMS（dBFS） | 声学构造与 Whisper 门阀诊断焦点 |
|---|---:|---:|---|
| [ch05_clean_speech_sim.wav](../codes/chapters/ch05/audio/ch05_clean_speech_sim.wav) | `2.56 s` | `-17.10` | 真实英语男声干净基准（`en_male_clean.wav`），高置信度直接触发 `accept` |
| [ch05_noisy_snr5_sim.wav](../codes/chapters/ch05/audio/ch05_noisy_snr5_sim.wav) | `2.56 s` | `-15.89` | 叠加真实咖啡馆人声底噪（整段 `5.0 dB` SNR），易拉低 `avg_lp` 触发 `fallback-temp` |
| [ch05_silence_halluc_trigger.wav](../codes/chapters/ch05/audio/ch05_silence_halluc_trigger.wav) | `2.56 s` | `-20.84` | 首段 `0.48 s` 语音后接 `2.00 s` 底噪（尾段 `-46.69 dBFS`），检验静音跳过与防复读门控 |

---

<a name="sec-11-3"></a>

## 11.3 工业极速流式与非自回归路线：Parakeet-TDT、SenseVoice 与 Granite TurboCTC

在真实生产线上，很多业务并不需要一个 `1.5B` 以上的通用自回归模型去逐字“写作文”。呼叫中心质检、直播字幕、全量会议归档和边缘端语音交互真正关心的是：**同等显卡预算下每秒能吞吐多少小时音频、流式首字延迟能否稳在几百毫秒内，以及在长时间无人说话时能不能保证零幻觉**。工业界为此演进出两条极速分支：一是以 NVIDIA `FastConformer + TDT` 为代表的**跳帧换能器路线**；二是以 `SenseVoice` 和 `IBM Granite-Speech-5.0-470M-TurboCTC` 为代表的**单遍并行非自回归路线**。

<a name="sec-11-3-1"></a>

### 11.3.1 首席模型 6 步全展：Parakeet-TDT-0.6B-v3 与同族 Canary-1B-v2

`Parakeet-TDT-0.6B-v3` 与 `Canary-1B-v2` 由 NVIDIA NeMo 团队在同一篇论文中联合发布（`arXiv:2509.14128`，权重采用商用友好的 **CC-BY-4.0** 许可，需注意与早期 CC-BY-NC-4.0 的初代 `Canary-1B-v1` 区分）。这一对“双子星”极好地展示了共享同一强编码器时，换能器（TDT）与编码器-解码器（AED）各自的边界。

> **原论文延伸架构图（站内查阅，不编入印刷 PDF）**：[图 7-3 FastConformer 8× 深度可分离下采样编码器与 Parakeet-TDT / Canary-v2 共享骨干示意（PF-27）](../figures/papers/tier2/PF-27.png)
*图 7-3 源自 Sekoyan 等人（arXiv:2509.14128，Fig. 1，CC BY-SA 4.0，PF-27），展示 8× 深度可分离卷积下采样前端与 24 层 FastConformer 骨干如何在不同解码头之间复用。*

![图 7-3b 流式换能器延迟拆解与块宽权衡](../figures/fig27_ch05_rnnt_streaming_latency.png)

*图 7-3b 左栏对照洁净语音与远场会议在流式分块前瞻下的延迟–精度权衡，右栏量化 TDT（$D_{\max}=4$）相对标准 RNN-T 削减逾 70% 联合网络评估步数的吞吐收益。*

**第一步：输入与编码流（8× 下采样 FastConformer，`12.5 Hz` 低帧率骨干）**。`Parakeet-TDT-0.6B-v3` 接收 `16 kHz` 单声道语音并提取 `128` 维对数梅尔谱（`10 ms` 帧移）。它没有沿用标准 Conformer 的 `4×` 普通二维卷积下采样（`25 Hz`），而是采用 **FastConformer**（`arXiv:2305.05084`）的三级步长 `2` 深度可分离卷积前端（卷积核 `3×3`，通道数 `256`），一次性完成 **$2 \times 2 \times 2 = 8\times$ 时间压缩**，把帧率压低到 **`12.5 Hz`（每帧 `80 ms`）**。随后送入 `24` 层 FastConformer 编码器（隐藏维 `1024`，`8` 头多头相对位置自注意力，前馈维 `4096`，局部卷积模块核宽 `conv_kernel_size = 9`，SwiGLU/SiLU 激活）。由于自注意力计算量与帧长平方成正比，`8×` 下采样相对 Whisper 的 `2×`（`50 Hz`）在同长度音频上将注意力矩阵面积缩小了 **`16×`**，这是 Parakeet 家族吞吐级数优势的物理来源。

**第二步：训练分阶段流程（多语均衡采样 + 动态时长跳步 + 伪标签精炼）**。`Parakeet-TDT-0.6B-v3` 覆盖 `25` 种欧洲语言，基于多语种公开语音语料与 NeMo 内部清洗数据（包括 `Granary` 多语语料管线）训练。其核心损失采用第 6 章推导的 **TDT（Token-and-Duration Transducer，`arXiv:2304.06795`）**联合目标，把输出头拆成条件独立的词表分布（`8,192` 个 SentencePiece BPE 子词加 `1` 个 `<blank>`，总 `vocab_size = 8193`）与离散时长分布 $d \in \{0, 1, 2, 3, 4\}$。训练阶段引入显式时长分布正则化与 `layerdrop = 0.1`，先在大规模多语数据上收敛声学与跳步分布，再通过长音频局部注意力微调扩展上下文，使模型自带精确标点、大小写与词级时间戳。

**第三步：推理流式与延迟电路（斜弧跳步 + 局部滑窗长音频扩展）**。推理期，预测网络仅由极轻量的 `2` 层 LSTM（隐藏维 `640`）构成。每当联合网络在时刻 $t$ 吐出一个子词或 `<blank>` 时，时长头同时给出跳跃步数 $d \in \{0,1,2,3,4\}$（空白符强制 $d \ge 1$ 防死循环）。在 `80 ms/帧` 的底层网格上，单步最大跳跃 `4` 帧等于直接跨越 `320 ms` 的稳态元音或静音，将联合网络评估次数压至传统 RNN-T 的约 `30%～40%`。同时，推理循环设置了 `max_symbols_per_step = 10` 护栏，防止极端噪声下在单帧反复垂直吐字卡死。配合 NeMo 缓存感知分块注意力或局部窗口注意力（`RelPos` 局部窗），单次可稳定转写长达 `24` 分钟甚至数小时的长录音而不会发生位置编码溢出；在单卡 H200 的 Revised 9-Set（含 URGENT24 噪声轨）评测上，`Parakeet-TDT-0.6B-v3` 达到 **`6.95%` 平均 WER** 与 **`14,320×` RTFx**（在 Legacy 8-Set 单卡 A100 口径上为 `6.32%` WER / `3,332.74×` RTFx）。

**第四步：真实配置关键字段解剖**。核验随仓真实标本 [`04_parakeet_tdt_0_6b_v3_config.json`](../assets/configs/specimens/04_parakeet_tdt_0_6b_v3_config.json)：

```json
{
  "architectures": ["ParakeetForTDT"],
  "model_type": "parakeet_tdt",
  "vocab_size": 8193,
  "blank_token_id": 8192,
  "durations": [0, 1, 2, 3, 4],
  "num_decoder_layers": 2,
  "decoder_hidden_size": 640,
  "max_symbols_per_step": 10,
  "encoder_config": {
    "num_hidden_layers": 24,
    "hidden_size": 1024,
    "num_attention_heads": 8,
    "conv_kernel_size": 9,
    "num_mel_bins": 128,
    "subsampling_factor": 8,
    "max_position_embeddings": 5000
  }
}
```

这些字段与公式一一对应：`durations: [0, 1, 2, 3, 4]` 锁死了 $D_{\max} = 4$ 的斜弧跳跃集合；`blank_token_id: 8192` 位于 `0..8191` 实词表之外的末位；`num_decoder_layers: 2` 和 `decoder_hidden_size: 640` 揭示了为何它的单步自回归代价远低于 `4` 层 `1280` 维的 Whisper-Turbo；`subsampling_factor: 8` 配 `max_position_embeddings: 5000` 意味着相对位置编码原生覆盖 `5,000 × 0.08 s = 400 s` 以上的单窗跨度。

**第五步：同族模型“3 秒骨架锚定卡”与差异主骨头——Canary-1B-v2**。

> **3 秒骨架锚定卡 · Canary-1B-v2（`arXiv:2509.14128`，CC-BY-4.0）**：`128-Mel → 8× FastConformer 32L 编码器（12.5 Hz）→ 8L Transformer AED 解码器 → 25 欧语 ASR + 双向 AST（约 1B 参数）`。

与兄弟模型 `Parakeet-TDT-0.6B-v3` 相比，`Canary-1B-v2` 的核心差异主骨头有三处：① **解码头由 TDT 换为轻量 8 层 AED**，借助交叉注意力获得跨语序重排能力，从而原生支持 `25` 种欧洲语言与英语之间的双向语音翻译（AST），这是单调帧同步 TDT 无法独立完成的任务；② **编码器加深至 `32` 层**，并在解码端支持提示控制槽位（源语种、目标语种、标点大小写与时间戳开关）；③ **代价是吞吐回落与长静音风险上升**——由于恢复了全序列交叉注意力自回归解码，其批量吞吐低于 TDT 同胞，且长音频推理同样需要配合 VAD 分段。

**第六步：可证伪失效边界**。`Parakeet-TDT-0.6B-v3` 与 `Canary-1B-v2` 的核心短板在于**语种覆盖边界**：两者当前均聚焦 `25` 种欧洲语言，**不支持中文、日文、韩文与东南亚语种**；此外，TDT 的 `2` 层轻量预测网络语义容量有限，面对罕见专名或需要强跨句语境推断的同音消歧时，必须外接浅融合或第 8 章的 TCPGen 前缀树热词偏置。

---

<a name="sec-11-3-2"></a>

### 11.3.2 极速非自回归多任务路线：SenseVoice（MIT）

如果说 Parakeet-TDT 是靠跳帧把自回归步数压到极致，那么阿里巴巴通义语音实验室的 **`SenseVoice`**（`arXiv:2407.04051`）则干脆彻底取消自回归解码器。这里必须特别标清一项常被误传的许可事实：**`FunAudioLLM/SenseVoice` 的代码仓库采用 `MIT` 许可（权重遵循 FunASR 模型开源许可协议，允许商用署名），并非 Apache-2.0，查阅合规台账时不可混淆**。

> **3 秒骨架锚定卡 · SenseVoice-Small（`arXiv:2407.04051`，代码 MIT）**：`80-Mel → LFR (m=7, n=6 → 16.7 Hz) → 50L SAN-M 编码器 + 20L TP 层（d=512, 4 头）→ 前置 4 任务查询槽 + 单遍并行 CTC（约 234M 参数）`。

![图 7-4 SenseVoice 非自回归多任务语音理解框架：ASR、LID、情感与音频事件联合并行预测（PF-28）](../figures/papers/tier1/PF-28.png)

*图 7-4 来自 FunAudioLLM 官方开源仓（PF-28，MIT），展示 SenseVoice 如何在声学特征序列最前端拼接语种（LID）、情感（SER）、音频事件（AED）与 ITN 控制四个查询嵌入，穿过非自回归编码器后一次并行吐出文本与副语言标签。*

**输入与编码流（LFR 帧堆叠与记忆增强自注意力 SAN-M）**。对照随仓真实配置 [`09_sensevoice_small_config.yaml`](../assets/configs/specimens/09_sensevoice_small_config.yaml)，`SenseVoice-Small` 的前端 `WavFrontend` 在 `16 kHz` 上取 `25 ms` 汉明窗、`10 ms` 帧移与 `80` 维梅尔谱。它不做二维卷积，而是采用对 CPU 与 NPU 高度友好的 **低帧率拼接（LFR：`lfr_m: 7, lfr_n: 6`）**——把连续 `7` 帧拼成 `560` 维向量、每隔 `6` 帧滑动一步，直接将帧率降为 $100 / 6 \approx \mathbf{16.7\ \mathrm{Hz}}$（`60 ms/帧`）。

特征经正弦位置编码进入 `num_blocks: 50` 层 `SAN-M` 编码器（隐藏维 `512`，`4` 个注意力头，前馈维 `2048`）以及 `tp_blocks: 20` 层前瞻精炼层。**SAN-M（Self-Attention with Memory）**的核心思想是在每个多头自注意力分支旁，并联一条卷积核宽 `kernel_size: 11` 的轻量深层前馈序列记忆网络（DFSMN），用极低算力显式捕获局部 `660 ms` 窗口内的协同发音特征，大幅减轻深层注意力负担。

**多任务联合机制与训练流程**。SenseVoice 能够在一次前向中同时输出语种、情感（开心、生气、悲伤、中性等）、事件（掌声、笑声、哭声、咳嗽、音乐等）与识别文本，靠的是**序列头部前置查询注入**：在输入声学帧序列 $\mathbf{X}$ 之前硬拼 `4` 个可学习任务嵌入 $[\mathbf{e}_{\mathrm{LID}}, \mathbf{e}_{\mathrm{SER}}, \mathbf{e}_{\mathrm{AED}}, \mathbf{e}_{\mathrm{ITN}}]$。这 `4` 个位置与所有声学帧在 `50` 层 SAN-M 中全程交互，编码器顶层的前 `4` 个输出向量直接分类出语种、情感、事件和逆文本规整开关，而后续声学帧位置则送入单一 CTC 分类头并行解码出 `SentencePiece` BPE 文本。

在训练规模与版本谱系上，论文报告其基于超 `40` 万小时多语种多任务数据训练。`SenseVoice-Small` 在中、英、粤、日、韩 `5` 语上达到十毫秒级推理延迟（处理 `10 s` 音频仅需约 `70 ms`，较 `Whisper-Large` 提速约 `15×`）；而同族大参数版本 `SenseVoice-Large`（`1.6B`）采用自回归架构换取更高精度，在中文 4 集平均 CER 达到 `4.47%`。

**可证伪失效边界**。`SenseVoice-Small` 的非自回归 CTC 头带来极致速度，也伴随两道清晰边界：① 缺乏内置自回归语言模型，遇到高度依赖上下文语义的中文生僻专名、复杂中英混说或长距离语法纠错时，错误率明显高于 `Qwen3-ASR` 与 `FireRedASR2S`；② 训练配置限定 `max_source_length: 2000`（LFR 后约 `120 s`），长音频必须在外围先经 FSMN-VAD 或 FireRedVAD 切句，否则前端记忆与全局自注意力会出现性能退化。

---

<a name="sec-11-3-3"></a>

### 11.3.3 首席模型 6 步全展：IBM Granite-Speech-5.0-470M-TurboCTC

长期以来，工程界普遍认为纯 CTC 模型虽然快，但因为帧间条件独立假设，永远追不上大模型或强 AED 的精度，更难原生输出高质量标点、大小写与抗噪表现。**`IBM Granite-Speech-5.0-470M-TurboCTC`**（`arXiv:2609.20104`，代码与权重均为 **Apache-2.0**，要求 `transformers>=5.16.0`）直接打破了这一固有认知，它把 LLM 级语音识别模型的语言知识蒸馏进一个仅 `470M` 参数、零自回归步的纯 CTC 编码器中，重新定义了开源非自回归 ASR 的吞吐-精度前沿。

**第一步：输入与编码流（16 层金字塔 Conformer + 大规模 BPE 并行输出）**。模型接收 `16 kHz` 单声道语音与对数梅尔特征，后端骨干为 **`16` 层金字塔 Conformer（Pyramidal Conformer）**。不同于传统编码器只在最底层做一次下采样，金字塔 Conformer 在网络前段与中段分级下采样，将特征时间分辨率逐级收敛至低帧率表示，同时逐级拓宽通道维度以增强高层语义聚合能力。其最反直觉的设计在输出层：普通 CTC 为了防止帧数不足（必须满足 $U \le T$）往往采用几百到 `1,024` 个小词表子词，而 `Granite 5.0 TurboCTC` 直接在低帧率顶层挂接了一个 **`16,384` 规模的大 BPE 词表**（含原生标点与大小写符号）。大词表把单个英文单词或高频短语压成极少数子词，既自然满足了低帧率下的 $U \le T$ 约束，又让非自回归模型在单帧内就能“整词发射”，大幅缓解了条件独立假设对拼写连贯性的破坏。

**第二步：训练分阶段流程（三阶段 LLM 知识蒸馏入非自回归 CTC）**。单靠普通标注数据直接训 `16,384` 词表的 CTC 极易因输出稀疏和过拟合而崩盘。`arXiv:2609.20104` 的核心突破是一套严密的**三阶段跨范式知识蒸馏配方**：

1. **阶段 1（强教师底座与大规模伪标数据生成）**：依托 `153,000` 小时公开语料与先前强自回归 LLM-ASR 教师模型（如 Granite Speech 3.3 系列 `arXiv:2505.08699` 等多语教师），生成带有统一规范标点、大小写和高质量对齐的序列级蒸馏目标，把教师大模型的上下文语言建模偏好提前固化进训练分布。
2. **阶段 2（金字塔 CTC 主体蒸馏与大词表收敛）**：在金字塔 Conformer 编码器上联合优化真值 CTC 损失与教师引导的序列/分布蒸馏目标，使 `470M` 编码器内部自注意力层学会在无显式解码器的情况下，仅靠双向声学上下文就完成跨词语义消歧与标点落点。
3. **阶段 3（抗噪鲁棒微调与多语扩展）**：引入强噪声与信道扰动增强（覆盖远场、混响与低信噪比条件）进行鲁棒微调，并在后续多语版本中扩展至 `7` 种主流语言，同时严格保留零自回归单遍发射结构。

用统一公式表达其推理期单遍并行发射与压缩比优势：给定下采样后长度 $T' = \lfloor f_{\mathrm{mel}} D_{\mathrm{audio}} / r_{\mathrm{pyr}} \rfloor$ 的金字塔顶层表示 $\mathbf{H}' \in \mathbb{R}^{T' \times d}$，模型仅做一次矩阵投影与贪心路径折叠 $\mathcal{B}(\cdot)$ 即可结束全句转写：

$$
\hat{\boldsymbol{\pi}} = \arg\max_{v \in \mathcal{V}_{\mathrm{16k}} \cup \{\varnothing\}} \left(\mathbf{H}' \mathbf{W}_{\mathrm{ctc}} + \mathbf{b}_{\mathrm{ctc}}\right), \qquad
\hat{\mathbf{y}} = \mathcal{B}\!\left(\hat{\boldsymbol{\pi}}\right) \tag{11-3}
$$

其中，$\mathcal{V}_{\mathrm{16k}}$ 为规模 `16,384` 的原生带标点与大小写 BPE 词表，$\varnothing$ 为 CTC 空白符，$\mathbf{W}_{\mathrm{ctc}} \in \mathbb{R}^{d \times (16384+1)}$ 为单层线性分类权重，$\mathcal{B}(\cdot)$ 为先合并相邻重复符号再删空白的两步折叠算子。

**第三步：推理流式与延迟电路（批处理极限吞吐与严格评测口径隔离）**。因为不存在解码器 KV Cache 与串行自回归循环，GPU 的张量核心可以在大 batch 下接近 100% 满载运算。按照一手论文与公开榜单的严格隔离口径：`arXiv:2609.20104` Table 3/6 报告的 **Paper 7-Set 抗噪微调版**在单卡 H100（`batch=128`）上达到 **`5.72%` 英文平均 WER** 与 **`13,715×` RTFx**；后续 `7` 语版本在对应公开英文测试集上进一步降至 **`5.51%` WER**（注意该版本未报告同口径 H100 `b=128` RTFx，不可直接挪用前述数字）；而在更具挑战性的 **Revised 9-Set（含 URGENT24 噪声轨）单卡 H200** 榜单上，早期 `EN-v1` 节点录得 **`7.41%` WER** 与惊人的 **`21,435×` RTFx**，成为当前开源全序列离线吞吐标杆。在无 VAD 门控的长静音测试下，由于没有自回归生成回路，其静音幻觉率同样天然压在 `< 3%`。

![图 7-5 四代语音识别旗舰架构对照：Whisper、Parakeet-TDT、Granite TurboCTC 与 Qwen3-ASR 核心链路](../figures/svg/svg_arch_ch04_whisper_parakeet_qwen3asr.svg)

*图 7-5 横向对照四条代表路线的数据流与帧率收敛：可直观看出 `Granite 5.0 TurboCTC` 取消解码循环后彻底消除自回归瓶颈，而 `Qwen3-ASR` 则通过 12.5 Hz AuT 与 LLM 换取更强的复杂语义与方言能力。*

**第四步：关键配置与接口契约**。部署 `ibm-granite/granite-speech-5.0-470m-turboctc` 时，须特别留意其 Hugging Face 生态契约：一是依赖 `transformers>=5.16.0` 的 `AutoModelForCTC` 新封装，直接通过 `model.generate(**inputs)` 执行内部 CTC 折叠（与传统 `Wav2Vec2ForCTC` 需手写 `argmax` 折叠不同）；二是模型以 `bfloat16` 加载仅需约 `1.2 GiB` 显存，单张消费级显卡即可轻松跑满千倍级吞吐。

**第五步：可证伪失效边界**。`Granite-Speech-5.0-470M-TurboCTC` 虽在速度与英文抗噪上极其出色，但仍有三处硬边界：① **非严格因果实时流式**——金字塔 Conformer 默认使用双向自注意力看全句，要用于低延迟流式字幕须额外改造成分块滑窗；② **语种与方言边界**——当前开源版覆盖英文及 `7` 种主要语言，面对中文 22 方言、歌唱人声或高度口语化的中英夹杂，表现不及 `FireRedASR2S` 与 `Qwen3-ASR`；③ **无指令跟随能力**——作为纯 CTC 编码器，无法像 LLM-ASR 那样通过文本提示词动态注入数百条上下文背景说明或指定输出格式。

---

<a name="sec-11-4"></a>

## 11.4 工业长音频融合与中文强底座：FireRedASR2S 与 Qwen3-ASR

面对中文场景——尤其是带有方言口音、远场会议混响、背景音乐歌唱以及大量中英专名混杂的真实音视频——欧美主导的通用模型往往水土不服。本节剖析两套代表中文与多语工业底座最高水准的开源系统：小红书团队的全栈一体化工程方案 **`FireRedASR2S`**（`arXiv:2603.10420`，Apache-2.0），以及阿里通义千问团队基于 `4,000` 万小时规模训练、兼顾流式与离线的多语多方言底座 **`Qwen3-ASR`**（`arXiv:2601.21337`，Apache-2.0）。

<a name="sec-11-4-1"></a>

### 11.4.1 全栈长音频一体系统：FireRedASR2S

很多研发团队把开源 ASR 权重接上线后立刻遇到落差：离线短句测试集 CER 只有 `2%`，可一旦放进 1 小时会议录音或带 BGM 的短视频，错误率瞬间飙到 `15%` 以上。原因在于生产系统从来不是“一个孤立的识别模型”，而是 **VAD 切分 → 语种判别 → 核心识别 → 标点恢复** 的串联管道；只要上游切句把词切碎、或者漏检长静音把背景音乐送进 LLM，后端识别模型再强也会雪崩。

> **原论文延伸架构图（站内查阅，不编入印刷 PDF）**：[图 7-6 FireRedASR2S 全栈工业级一体化 ASR 系统流水线（PF-29）](../figures/papers/tier2/PF-29.png)
*图 7-6 源自 Xu 等人（arXiv:2603.10420，Fig. 1，CC BY 4.0，PF-29），展示 FireRedASR2S 将 FireRedVAD、FireRedLID、双路 FireRedASR2（AED / LLM）与 FireRedPunc 耦合为端到端长音频工业流水线。*

> **3 秒骨架锚定卡 · FireRedASR2S（`arXiv:2603.10420`，Apache-2.0）**：`FireRedVAD（0.6M DFSMN，97.57% F1）→ FireRedLID → 双路核心（FireRedASR2-AED 或 编码器+适配器+LLM 的 FireRedASR2-LLM）→ FireRedPunc 标点模块`。

**输入与双路架构分工**。承接一代 `FireRedASR`（`arXiv:2501.14350`）的 AED 与 LLM 双轨传统，`FireRedASR2S` 在同一套工程框架下同时交付两个定位互补的识别引擎：
- **AED 轻快轨（FireRedASR2-AED）**：采用 Conformer 编码器加 Transformer 解码器，总参量级紧凑（一代 AED 为 `1.1B`），擅长高并发在线转写、短语音指令与无大模型依赖的轻量部署，且天然支持较低显存开销。
- **LLM 强语境轨（FireRedASR2-LLM）**：将高性能声学编码器经帧拼接线性适配器接入预训练中文强基座 LLM，充分利用大模型的世界知识与汉字同音消歧能力，应对远场会议、生僻专名、成语与复杂口语语法。

**全栈协同机制与实测精度**。在前端，配套开源的 **`FireRedVAD`**（仅 `0.6M` 参数的 DFSMN 轻量网络，支持流式与非流式双模式，并联合输出语音与音频事件标签）以 **`97.57%` F1** 在入口精准剔除纯静音、环境噪音与纯音乐伴奏，从源头切断 LLM 轨的静音幻觉；紧随其后的 `FireRedLID` 判定语种与方言归属，再送入核心识别并由 `FireRedPunc` 补齐符合中文阅读习惯的标点符号。在中文 4 集同口径基准（AISHELL-1 / AISHELL-2 iOS / WenetSpeech-net / WenetSpeech-meeting）上，`FireRedASR2-LLM` 将四集均值 CER 推至 **`2.89%`**（刷新一代 `FireRedASR-LLM` 的 `3.05%`、`FireRedASR-AED` 的 `3.18%` 与 `Seed-ASR` 的 `3.33%`，大幅领先 `Whisper-large-v3` 的 `9.86%`），并在覆盖 **`19` 种中文方言**的评测中录得 `11.55%` CER，验证了全栈协同在复杂中文长音频上的工程价值。

![图 7-7 中文远场会议同口径 CER 对照与长静音下 VAD 门控抑制幻觉实证](../figures/fig25_ch05_ctc_vs_aed_wer.png)

*图 7-7 左栏直观对照中文远场会议 CER（专精底座相对通用多语模型具有数倍误差优势），右栏量化验证了无 VAD 保护时自回归模型在长静音下的幻觉攀升曲线，印证 FireRedVAD 作为全栈入口的必要性。*

**可证伪失效边界**。`FireRedASR2S` 是典型的多模块级联全栈方案，其失效边界也恰恰源自级联耦合：① 若上游 `FireRedVAD` 在极低信噪比（如 `SNR ≤ 0 dB` 的强人声干扰）或极轻声耳语处发生漏检，切分阶段丢失的音节后端 LLM 无法凭空找回；② 其优势深度集中在中文普通话、中文方言与中英混说，若业务要求单模型覆盖数十种欧洲、中东或东南亚小语种，则应优先考察下文的多语大模型底座。

---

<a name="sec-11-4-2"></a>

### 11.4.2 首席模型 6 步全展：Qwen3-ASR（0.6B 与 1.7B）

如果说 `FireRedASR2S` 的思路是把“VAD + 语种 + 识别 + 标点”做成严丝合缝的工业装配线，那么 **`Qwen3-ASR`**（`arXiv:2601.21337`，Apache-2.0，含 `0.6B` 与 `1.7B` 双尺寸及配套 `Qwen3-ForcedAligner-0.6B`）则代表了另一条极致路线：**用超大规模多语数据与四阶段含强化学习的训练管线，把语种识别、52 语种与 22 种中文方言转写、带伴奏歌唱识别、流式与离线双模兼容，以及热词提示跟随，全部融进一个紧凑的 `AuT + Qwen3` 统一多模态架构中**。

> **原论文延伸架构图（站内查阅，不编入印刷 PDF）**：[图 7-8 Qwen3-ASR 动态注意力窗口 AuT 编码器与 Qwen3 LLM 融合架构（PF-30）](../figures/papers/tier2/PF-30.png)
*图 7-8 源自 Shi 等人（arXiv:2601.21337，Fig. 2，CC BY 4.0，PF-30），展示音频梅尔谱如何经过 3 层 2D 卷积 8× 下采样与动态闪存注意力窗口 AuT 编码器压至 12.5 Hz，再经投影器嵌入 Qwen3 文本基座完成流式或离线转写。*

**第一步：输入与编码流（`4,000` 万小时 AuT 编码器与 `12.5 Hz` 动态窗口注意力）**。`Qwen3-ASR` 的声学底座源自阿里通义自研的 **AuT（Audio Transformer）编码器**，该编码器在约 **`4,000` 万小时（40M h）**海量伪标与多语音频上进行了充分预训练。前端接收 `16 kHz` 单声道语音并提取 `128` 维对数梅尔频谱（`10 ms` 帧移），先通过三层步长 `2` 的二维卷积完成 **`8×` 时间下采样**（`downsample_hidden_size: 480`），将每秒 `100` 帧的频谱压缩为 **`12.5 Hz`（每 token 对应 `80 ms` 语音）**。随后进入 `24` 层（`1.7B` 版本）Transformer 编码器（隐藏维 `d_model: 1024`，`16` 个注意力头，前馈维 `4096`），最终经线性投影输出 `output_dim: 2048` 维向量，与 `Qwen3` 文本解码器（`28` 层，`hidden_size: 2048`，`16` 个查询头配 `8` 个 GQA 键值头，`vocab_size: 151936`）的嵌入维度严丝合缝对齐。

AuT 最具工程巧思的设计在于**动态块注意力窗口（Dynamic Window Attention）**。对照随仓原厂配置 [`16_qwen3_asr_1_7b_config.json`](../assets/configs/specimens/16_qwen3_asr_1_7b_config.json) 中的 `audio_config` 字段，配置直接定义了基础窗口参数 `n_window: 50`、离线推理窗口上限 `n_window_infer: 800` 以及卷积前端分块长度 `conv_chunksize: 500`。在训练阶段，模型随机采样不同尺度的块级注意力窗口（如 `1 s`、`2 s`、`4 s`、`8 s`），强迫同一个 AuT 编码器权重既能在窄窗口下独立完成局部声学编码以服务低延迟流式推理，又能在离线推理放大至 `n_window_infer` 窗口时捕获跨句长程韵律与背景噪声统计。

**第二步：训练分阶段流程（4 阶段全流程含 RL 难例纠错）**。`Qwen3-ASR` 之所以能在 `1.7B` 这样克制的参数量下覆盖 `30` 种主要语言（加细分支合计 `52` 语种/变体体系）与 `22` 种中文方言，并顶住带强烈背景音乐的歌唱识别，依靠的是一套清晰的 **4 阶段训练管线**：

1. **阶段 1（AuT 大规模音频预训练）**：在 `40M h` 级多语种、多领域伪标音频上独立预训练 AuT 编码器，使其表征空间覆盖噪声、混响、远场与非标准口音，奠定抗退化基石。
2. **阶段 2（多模态对齐预训练 Omni-Pretraining）**：将 AuT 与 Qwen3 基座通过投影器拼接，利用大规模音文对与跨模态交错数据做全链路预训练，建立 `<|audio_start|><|audio_pad|><|audio_end|>` 占位空间与多语文本词表的对齐，同时注入动态注意力窗口切换策略。
3. **阶段 3（多任务指令微调 SFT）**：混合高质量人工精标多语转写、22 种中文方言、带伴奏歌唱（BGM + 人声）、热词上下文提示（将背景术语、人名或前文塞入 `system` 提示词）以及纯语种识别任务，教会模型既能“零提示直接听写”，又能听从系统提示完成特定领域热词偏置。
4. **阶段 4（强化学习后训练 RL 纠错）**：针对传统交叉熵训练（MLE）在极端难例上容易遗漏关键字、或在重噪声下提前输出结束符 `<|im_end|>` 导致截断的顽疾，引入面向语音识别的强化学习阶段——直接以细粒度词/字错率（WER/CER）与格式完整性构造可验证奖励信号（如 GRPO 类组相对策略优化），专项打磨难例抗噪、长音频稳定度与复杂歌唱场景的歌词完整度。

**第三步：推理流式与延迟电路（双模原生兼容与模板拼接契约）**。离线模式下，`Qwen3-ASR` 可一次性吞吐长达 `20` 分钟的音频片段（依靠 `max_position_embeddings: 65536` 与交错多维旋转位置编码 `mrope_interleaved: true`）。流式模式下，服务端（如 `vLLM` 后端或 Apple Silicon 的 `MLX` 后端）既可采用原生小窗分块流式，也可采用外层 `FireRedStreamVad` 跳静音配合 `2–4 s` 滑窗与 LCP 前缀锁定的方案，把流式首字响应压进亚秒级。

在同口径多语评测与公开榜单中，`Qwen3-ASR-1.7B` 在 **Revised 9-Set（含 URGENT24，单卡 H200）**达到 **`6.15%` 平均 WER** 与 **`836×` RTFx**（在中期 7-Set 无 TED-LIUM 快照中为 `5.59%`）。在 `arXiv:2601.21337` Table 3 同框架中文评测上，`1.7B` 版录得 AISHELL-2 `2.71%` CER、SpeechIO `2.88%` CER、FLEURS 中文 `2.41%` CER；轻量的 `Qwen3-ASR-0.6B` 在高并发（`C = 128`）异步批处理下可实现 **`2,000×` RTFx**，兼顾极高吞吐与中文方言能力。

**第四步：真实配置与聊天模板字段解剖**。核对随仓标本 [`16_qwen3_asr_1_7b_config.json`](../assets/configs/specimens/16_qwen3_asr_1_7b_config.json) 与 [`16_qwen3_asr_chat_template.json`](../assets/configs/specimens/16_qwen3_asr_chat_template.json)：

```json
{
  "model_type": "qwen3_asr",
  "thinker_config": {
    "audio_start_token_id": 151669,
    "audio_end_token_id": 151670,
    "audio_token_id": 151676,
    "audio_config": {
      "model_type": "qwen3_asr_audio_encoder",
      "num_mel_bins": 128,
      "downsample_hidden_size": 480,
      "encoder_layers": 24,
      "d_model": 1024,
      "encoder_attention_heads": 16,
      "output_dim": 2048,
      "n_window": 50,
      "n_window_infer": 800,
      "conv_chunksize": 500
    },
    "text_config": {
      "model_type": "qwen3",
      "num_hidden_layers": 28,
      "hidden_size": 2048,
      "num_attention_heads": 16,
      "num_key_value_heads": 8,
      "max_position_embeddings": 65536,
      "rope_theta": 1000000,
      "rope_scaling": {
        "mrope_interleaved": true,
        "mrope_section": [24, 20, 20]
      }
    }
  }
}
```

配置细节直接回答了三个常见工程疑问：其一，聊天模板将系统热词提示放入 `<|im_start|>system\n...<|im_end|>`，将音频用 `<|audio_start|><|audio_pad|><|audio_end|>`（对应 ID `151669 / 151676 / 151670`）裹入 `user` 轮次，推理前按 `12.5 Hz` 帧数展开对应数量的 `<|audio_pad|>`；其二，`num_attention_heads: 16` 配 `num_key_value_heads: 8` 说明文本端采用了 `2:1` 分组查询注意力（GQA），单 token 的 KV Cache 占用减半，配合 `bfloat16` 加载整模型显存占用仅约 `3.5～4 GiB`；其三，`conv_chunksize: 500` 表示卷积前端按每 `500` 帧分块运行，避免超长音频一次做 2D 卷积爆显存。

**第五步：可证伪失效边界**。`Qwen3-ASR` 的工程边界清晰可见：① **无单调硬约束与静音门控依赖**——作为典型的 `Encoder-Projector-LLM`，模型本身不带 CTC 空白符单调护栏，在长纯静音或周期性背景噪声流式输入下，若前端不挂载 `FireRedVAD` / `Silero VAD`，依然会触发复读或幻觉；② **无原生词级时间戳**——主识别模型专注纯文本输出，需要毫秒级词对齐时必须旁挂同族非自回归模型 `Qwen3-ForcedAligner-0.6B`（第 8 章 §8.1 详拆）；③ **热词提示长度存在稀释拐点**——通过 `system` 提示注入数十条高频实体效果极佳，但若一次性塞入超过 `500` 条冷僻词表，注意力稀释会拉低召回并抬升无辜词被误改的概率。

---

<a name="sec-11-5"></a>

## 11.5 严格因果 LLM-ASR 与大规模多语前沿

前文剖析的 `Whisper`、`Parakeet`、`Granite TurboCTC` 和 `Qwen3-ASR` 各自攻克了通用性、吞吐和中文方言难关，但仍留下两道前沿考题：第一，**能不能让大模型（LLM-ASR）彻底摆脱“外挂 VAD 切句 + 滑窗重译”的补丁模式，从编码器第一层到解码器最后一层都做成原生严格因果流式，并且让运维团队在推理期按需一键调节延迟档位？**第二，**在不计较流式约束的离线高精度上限与全球上千种极低资源语种长尾覆盖上，最新开源前沿究竟推到了哪里？**本节以 **`Voxtral-Mini-4B-Realtime`** 为严格因果首席模型全展，并勾勒 `Canary-Qwen-2.5B` 及三座前沿坐标的差异主骨头。

<a name="sec-11-5-1"></a>

### 11.5.1 首席模型 6 步全展：Voxtral-Mini-4B-Realtime

Mistral AI 推出的 **`Voxtral-Mini-4B-Realtime`**（`arXiv:2602.11298`，Apache-2.0）是严格因果 LLM-ASR 路线的代表作，官方模型仓为 `mistralai/Voxtral-Mini-4B-Realtime-2602`，需注意与早期非流式 `Voxtral`（`arXiv:2507.13264`）区分。它不再把“流式”当成离线模型外围的工程拼装，而是把延迟预算写进了每一层 Transformer 的归一化电路里。

![图 7-9 Voxtral-Mini-4B-Realtime 严格因果滑窗音频编码器与延迟条件流式转写架构（PF-40）](../figures/papers/tier1/PF-40.jpg)

*图 7-9 源自 Mistral AI（arXiv:2602.11298，Fig. 2，CC BY 4.0，PF-40），展示严格因果滑窗声学编码器、4× 降采样适配层与带有延迟条件调制的自回归语言主干如何在时间轴上同步对齐推进。*

**第一步：输入与编码流（`~970M` 32 层严格因果滑窗编码器与 `4×` MLP 到 `12.5 Hz`）**。`Voxtral-Mini-4B-Realtime` 全模型总参数约 **`4.4B`**，拆分为两大核心组件：约 **`970M`** 参数的严格因果音频编码器与约 **`3.4B`** 参数的语言模型主干。声学前端提取 `128` 维对数梅尔谱（`10 ms` 帧移），先经步长 `2` 卷积降为 `50 Hz` 帧流，随后送入 **`32` 层严格因果滑窗 Transformer 编码器**（`hidden_size: 1280`，`32` 个注意力头，每头 `head_dim: 64`，前馈维 `5120`，RoPE 基底 `rope_theta: 1000000.0`）。

与 Whisper 的双向全关注完全不同，这里的每一帧只允许关注过去至多 **`sliding_window: 750` 帧**（在 `50 Hz` 网格上恰好对应 **`15 s` 历史声学记忆**），对未来帧施加严格上三角因果掩码，在物理上彻底杜绝了“偷看未来”。编码器顶层输出再经 **`downsample_factor: 4` 的 MLP 投影适配器**（`projector_hidden_act: gelu`）沿时间轴每 `4` 帧打包映射至语言模型隐藏维 `3072`，最终产出精确的 **`12.5 Hz`（每 token `80 ms`，对应 `audio_length_per_tok: 8` 帧 `10 ms` 梅尔谱）**严格因果声学表示。

**第二步：核心创新——延迟条件自适应归一化（Latency-Conditioned AdaRMSNorm）**。传统流式 ASR 若想同时提供“超低延迟 `240 ms`”和“高准度 `960 ms`”两档服务，往往需要分别训练并部署两套独立权重，显存和运维成本翻倍。`Voxtral-Mini-4B-Realtime` 借用了图像/音频扩散模型中常见的时间步调制思想，把用户指定的延迟 token 步数 $\tau_{\mathrm{delay}}$（在 `12.5 Hz` 下，每 `1` 个延迟 token 等于 `80 ms`，例如 `3` 步对应 `240 ms`、`6` 步对应 `480 ms`、`12` 步对应 `960 ms`）编码为正弦延迟嵌入 $\mathbf{e}_{\mathrm{delay}}(\tau_{\mathrm{delay}})$，并在解码器各层的归一化层中通过 **AdaRMSNorm** 动态缩放激活特征：

$$
\mathrm{AdaRMSNorm}\!\left(\mathbf{h},\, \tau_{\mathrm{delay}}\right) = \frac{\mathbf{h}}{\sqrt{\frac{1}{d}\sum_{j=1}^{d} h_j^2 + \epsilon}} \odot \Bigl(\mathbf{1} + \mathbf{W}_{\gamma}\,\phi\!\bigl(\mathbf{e}_{\mathrm{delay}}(\tau_{\mathrm{delay}})\bigr)\Bigr) \tag{11-4}
$$

其中，$\mathbf{h} \in \mathbb{R}^d$ 为解码器某层的隐状态向量（此处 $d = 3072$），$\epsilon = 10^{-5}$ 为数值稳定项，$\mathbf{e}_{\mathrm{delay}}(\tau_{\mathrm{delay}})$ 为目标延迟步数 $\tau_{\mathrm{delay}}$ 经正弦位置编码得到的条件向量，$\phi$ 为 SiLU/GELU 非线性激活，$\mathbf{W}_{\gamma}$ 为低秩投影矩阵，以零初始化残差形式 $\mathbf{1} + \Delta\boldsymbol{\gamma}$ 调制归一化后的每个特征通道。

这个电路的物理含义极为清晰：当线上把 $\tau_{\mathrm{delay}}$ 设为 `3`（`240 ms`）时，AdaRMSNorm 通知全部 `26` 层语言主干进入“果断早发”模式，依赖局部声学与语言先验尽快吐字；当线上把 $\tau_{\mathrm{delay}}$ 切为 `6`（`480 ms`，即配置默认值 `default_num_delay_tokens: 6`）或 `12`（`960 ms`）甚至更高档位（最高支持至 `2.4 s`）时，AdaRMSNorm 自动调整层间增益，让模型充分利用多等出来的几百毫秒右上下文做协同发音消歧与标点定稿。**单套权重在推理期零重训、零换模即可平滑滑动“延迟–WER”帕累托曲线**。

**第三步：训练分阶段流程（延迟流时间对齐 + 随机延迟采样）**。与 `Moshi` 等延迟流架构同源，`Voxtral-Mini-4B-Realtime` 在时间轴上采用同步对齐步进：在固定 `12.5 Hz` 节拍上，将音频流与延迟了 $\tau_{\mathrm{delay}}$ 步的文本流（缺失字的位置填充专用静音/等待占位符）同步打包训练。训练时对每条样本随机从允许档位集合（如 `80 ms` 整数倍覆盖 `240 ms` 到 `2,400 ms`）中采样 $\tau_{\mathrm{delay}}$ 并送入 AdaRMSNorm 条件支路，强迫单套参数在全延迟谱上协同收敛；同时利用精确时间对齐标签训练模型在静音段老实输出空白占位，显著缓解了常规 LLM-ASR 在长静音下的失锚乱讲问题。

**第四步：推理流式与延迟电路（恒定显存滑窗 KV Cache）**。推理端每收满 `80 ms` 新音频，音频编码器只增量计算新到的 `4` 帧（`50 Hz`）并维护长度为 `750` 帧的滚动 KV 缓存，经 `4×` MLP 产出 `1` 个 `3072` 维声学向量；与此同时，语言模型侧（`26` 层，`32` 个查询头配 `8` 个 GQA 键值头，滚动窗 `sliding_window: 8192` 步，在 `12.5 Hz` 下可连续覆盖超 **`10.9` 分钟**无需重编码）同步推进一步并输出当前延迟后的文本 token 或等待占位。由于编码器与语言主干均配备有界滑窗 KV Cache，理论上可以**无限时长不间断流式转写**，显存占用恒定不随通话时长线性爆炸。

**第五步：真实配置关键字段解剖**。核验随仓标本 [`18_voxtral_mini_4b_realtime_2602_config.json`](../assets/configs/specimens/18_voxtral_mini_4b_realtime_2602_config.json)：

```json
{
  "architectures": ["VoxtralRealtimeForConditionalGeneration"],
  "audio_length_per_tok": 8,
  "default_num_delay_tokens": 6,
  "downsample_factor": 4,
  "hidden_size": 3072,
  "audio_config": {
    "model_type": "voxtral_realtime_encoder",
    "num_mel_bins": 128,
    "num_hidden_layers": 32,
    "hidden_size": 1280,
    "num_attention_heads": 32,
    "head_dim": 64,
    "sliding_window": 750
  },
  "text_config": {
    "model_type": "voxtral_realtime_text",
    "num_hidden_layers": 26,
    "hidden_size": 3072,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "sliding_window": 8192,
    "vocab_size": 131072
  }
}
```

把这几个字段做一次心算验算：`audio_length_per_tok: 8` 乘以 `10 ms` 梅尔帧移正好等于 `80 ms/tok`（`12.5 Hz`）；`default_num_delay_tokens: 6` 乘以 `80 ms` 恰好等于默认 **`480 ms`** 流式延迟；`text_config` 的 `32` 查询头配 `8` 键值头是 `4:1` 激进 GQA，在 `bfloat16` 下极大压缩了 `8192` 滑窗的 KV 显存占用，使其能够在单张消费级 16～24 GiB 显卡上流畅跑满实时流式服务。

**第六步：可证伪失效边界**。`Voxtral-Mini-4B-Realtime` 的局限同样明确：① **固定节拍算力开销**——与 TDT 跨帧跳过静音不同，延迟流架构在 `12.5 Hz` 节拍上哪怕遇到静音也要推进时间步，因此离线大批量文件转写的 $\mathrm{RTFx}$ 远不及 `Parakeet-TDT` 或 `Granite TurboCTC`；② **极低延迟档位（`240 ms`）的跨语序/连读敏感性**——延迟压缩到 `3` 步以内时，遇到语速极快的长复合词或重口音连读，由于来不及等待完整音节收尾，错误率会明显抬升，生产推荐优先锚定 `480 ms` 甜点档。

---

<a name="sec-11-5-2"></a>

### 11.5.2 混合锚点与三座前沿坐标（差分主骨头法）

在严格因果实时模型之外，离线批处理的高精度上限与全球千语覆盖同样在快速演进。以下用“3 秒骨架锚定卡 + 差异主骨头”精炼拆解四款关键坐标，帮读者完整拼齐选型拼图。

**1. `Canary-Qwen-2.5B`（Legacy 8-Set 经典混合锚点）**

> **3 秒骨架锚定卡 · Canary-Qwen-2.5B（HF 模型卡 `nvidia/canary-qwen-2.5b`，权重 CC-BY-4.0）**：`FastConformer 编码器（源自 NVIDIA Canary 谱系）→ 线性投影适配器 → Qwen3-1.7B LLM（SALM 架构范式，总参 2.5B，英文 ASR + 问答摘要双模）`。

需要明确谱系归属：`Canary-Qwen-2.5B` 遵循 NVIDIA 的语音增强语言模型（SALM）架构路线与 Canary 声学编码器家族，其技术报告与仓库归口于官方模型卡 `nvidia/canary-qwen-2.5b`，**不同于 `arXiv:2509.14128` 报道的 `Canary-1B-v2` 与 `Parakeet-TDT-0.6B-v3`**，不可将两者论文编号张冠李戴。它在 **Legacy 8-Set（单卡 A100）**评测基准中以 **`5.63%` 平均 WER** 与 **`418.28×` RTFx** 长期担任开源 LLM-ASR 混合路线的帕累托精度锚点（同基准下 `Whisper-large-v3` 为 `7.44%` / `145.51×`）。其差异主骨头在于支持通过 LoRA 适配器在“纯转写模式”与“听写后摘要/问答模式”间轻量切换，但受限于英文定位与非流式编码器，不适合作为中文多方言或超低延迟实时流式底座。

![图 7-10 开源 ASR Legacy 8-Set 精度-吞吐帕累托前沿与 Revised 9-Set 新版口径隔离对照](../figures/fig26_ch05_open_asr_frontier.png)

*图 7-10 以 Legacy 8-Set（单卡 A100）为基底标出 `Canary-Qwen-2.5B` 与 `Parakeet-TDT-0.6B v2` 的双点帕累托前沿，并在左上独立灰框隔离 H200 Revised 9-Set 新版数据以防跨口径混排。*

**2. `Cohere Transcribe 2.0 [非流式]`（离线多语高精度领跑者）**

> **3 秒骨架锚定卡 · Cohere Transcribe 2.0（`arXiv:2612.19230`，HF 卡 `CohereLabs/cohere-transcribe-2.0`，Apache-2.0）**：`FastConformer 编码器 → 轻量 Transformer AED 解码器 + 原生词时间戳与对齐分词头（2.0B 主力版 + 450M Nano 版，14 语，[非流式]）`。

它的差异主骨头在于打破了“必须挂百亿 LLM 才能拿离线第一”的成见：凭深度优化的 FastConformer 编码器配精简 AED 解码器，在 **Revised 9-Set（含 URGENT24 噪声轨，单卡 H200）**公开榜单中，主力 `2.0B` 版拿下 **`4.97%` 平均 WER**（7 公开集均值 **`4.39%`**，URGENT24 噪声轨 **`6.77%`**）与 **`8,718×` RTFx**；轻量同胞 `cohere-transcribe-2.0-nano`（`450M`）更是以 **`5.77%` 9-Set WER** 跑出 **`20,472×` RTFx**，且原生附带词级时间戳与强制对齐能力。其明确边界是 **[非流式]** 整段解码架构与 `14` 语覆盖范围，实时通话场景仍须前端切片或改用流式架构。

**3. `NVIDIA Nemotron-3.5-Transcribe-30B-A4B [非流式]`（超长上下文 MoE 多任务旗舰）**

> **3 秒骨架锚定卡 · Nemotron-3.5-Transcribe-30B-A4B（HF 卡 `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`，OpenMDW-1.1 许可）**：`长上下文音频编码器 → 稀疏混合专家 MoE 语言主干（总参 30B / 每步激活 4B，单次最长达 1 小时上下文，40 语 ASR + 31 语 AST + 说话人日志，[非流式]）`。

它的差异主骨头是**把“长会议全流程”从多模型拼接压回单模型超长窗**。借助稀疏 MoE（每 token 仅激活 `4B` 参数）与长达 `1` 小时的上下文窗口，单次前向就能在全局语境下联合输出 `40` 语转写、`31` 语语音翻译与说话人角色区分；在 **Revised 9-Set（单卡 H200）**上录得 **`6.13%` 9-Set WER**（7 公开集 `5.51%`）与 **`473×` RTFx**。部署前须留意两道硬边界：一是 **[非流式]** 长窗定位且 `30B` 总权重需要较高显存承载（单卡需量化或双卡部署）；二是其权重采用 **OpenMDW License Agreement v1.1**，商业上架前须按合规条款逐项核验。

**4. `Meta Omnilingual ASR`（全球 1,600+ 语种长尾覆盖标杆）**

> **3 秒骨架锚定卡 · Meta Omnilingual ASR（`arXiv:2511.09690`，GitHub `facebookresearch/omnilingual-asr`，Apache-2.0）**：`自监督大规模多语音频编码器（基于 fairseq2）→ 双系列解码头（300M–7B CTC 与 LLM-ASR 家族）→ 覆盖 1,600+ 人类语言与零样本上下文语言适配`。

当常规主流模型只覆盖 `14` 到 `100` 种高资源语言时，`Meta Omnilingual ASR` 的差异主骨头直指全球语言长尾——将开源语音识别覆盖面一口气推向 **`1,600+` 种语言**，并提供从 `300M` 轻量 CTC 到 `7B` 强上下文 LLM-ASR 的完整梯队（含面向极低资源声调语言与上下文少样本适配机制）。对于仅做中英高频业务的系统而言，它的常规高资源词错率并非极致最优，但只要业务涉及非洲、南亚、拉美或少数民族长尾语种的零/少样本冷启动，它就是目前最稳固的开源基石。

> **原厂配置文件离线核验入口**：本章对比的 6 份原厂配置文件（含 `Whisper-v3-Turbo`、`Parakeet-TDT-0.6B-v3`、`SenseVoice-Small`、`Qwen3-ASR-1.7B` 配置及聊天模板、`Voxtral-Mini-4B-Realtime`）均存放于仓库 `assets/configs/specimens/` 目录，完整字段索引与 SHA-256 校验记录见 [`CONFIGS_MANIFEST.json`](../assets/configs/specimens/CONFIGS_MANIFEST.json)，可直接离线核验。同时可展开下方微模拟器联动核对 CTC、RNN-T 与 TDT 跳步解码差异。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim04_ctc_rnnt_lattice.html?embed=1&tab=rnnt" data-sim-title="Sim-04 真核实验室：CTC 路径折叠与 RNN-T / TDT 二维格点跳步解码">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Sim-04 真核实验室——CTC 路径折叠与 RNN-T / TDT 二维格点跳步解码
      <span class="sim-embed-sub">按需加载 · 实时对比非自回归 CTC 单遍并行、标准 RNN-T 逐帧推进与 Parakeet-TDT 斜弧跳步（d=0..4）的延迟与步数差异</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a href="../assets/readme/lab/sim04_ctc_rnnt_lattice.html?tab=rnnt" target="_blank" rel="noopener">新窗口打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

---

<a name="sec-11-6"></a>

## 11.6 12 字段核心架构对比卡与永恒架构选型决策树

把前面拆解的 10 强旗舰与前沿坐标放进同一坐标系，就能看清“没有全能第一，只有约束匹配”的工程真相。为了保证纸面与移动端阅读清晰，将 12 个核心评估字段拆分为两张结构紧凑的对比卡：表 A 锚定**物理骨架与许可边界**（6 字段），表 B 锚定**延迟电路、同口径指标与典型失效边界**（6 字段）。

<a name="sec-11-6-1"></a>

### 11.6.1 架构对比卡 A：骨干结构、帧率、词表与合规边界

| 代表模型（总参 / 激活） | 架构路线与编码器骨架 | 编码帧率与下采样 | 解码器 / 输出头结构 | 语种覆盖与多任务 | 代码与权重许可 |
|---|---|---|---|---|---|
| **Whisper-large-v3 / v3-Turbo**（1.55B / 809M） | AED；32L 纯 Transformer（128-Mel） | `50 Hz`（`2×` Conv） | 32L / 4L Transformer AED（`51,866` 词表） | 99 语（v3 含粤语 100 标签位）ASR + 译英（Turbo 仅建议 ASR） | MIT / MIT |
| **Parakeet-TDT-0.6B-v3**（0.6B） | TDT 换能器；24L FastConformer | `12.5 Hz`（`8×` 深度卷积） | 2L LSTM（640 维）+ TDT（`d=0..4`, `8,193` 词表） | 25 欧语 ASR + 标点/词时间戳 | Apache-2.0 / CC-BY-4.0 |
| **Canary-1B-v2**（~1B） | AED；32L FastConformer | `12.5 Hz`（`8×` 深度卷积） | 8L Transformer AED | 25 欧语 ASR + 双向 AST | Apache-2.0 / CC-BY-4.0 |
| **SenseVoice-Small**（~234M） | NAR CTC；50L SAN-M + 20L TP | `16.7 Hz`（LFR `m=7, n=6`） | 单遍并行 CTC + 4 头部任务查询槽 | 中英粤日韩 ASR + LID + SER + AED | **MIT** / FunASR 开源协议 |
| **Granite-5.0-470M-TurboCTC**（470M） | NAR CTC；16L 金字塔 Conformer | 低帧率金字塔下采样 | 单遍并行 CTC（`16,384` BPE 含标点大小写） | 7 语高精度极速 ASR（EN-v1 / 多语版） | Apache-2.0 / Apache-2.0 |
| **FireRedASR2S**（AED + LLM 全栈） | 全栈级联；FireRedVAD + Conformer + LLM | `12.5–25 Hz`（双路） | AED 轨与 LLM 轨双交付 + FireRedPunc | 中文普通话 + 19 方言 + 英语 | Apache-2.0 / Apache-2.0 |
| **Qwen3-ASR**（0.6B / 1.7B） | LLM-ASR；24L 动态窗 AuT 编码器 | `12.5 Hz`（`8×` 2D Conv） | 28L Qwen3 GQA（`16Q/8KV`，`151,936` 词表） | 30 主语（52 语体系）+ 22 方言 + 歌唱 | Apache-2.0 / Apache-2.0 |
| **Voxtral-Mini-4B-Realtime**（~4.4B） | 严格因果 LLM-ASR；32L 滑窗编码器 | `12.5 Hz`（`2×` Conv + `4×` MLP） | 26L 滑窗 LM（`32Q/8KV`）+ AdaRMSNorm | 多语原生实时流式 ASR | Apache-2.0 / Apache-2.0 |
| **Canary-Qwen-2.5B**（2.5B） | SALM 混合 LLM-ASR；FastConformer | `12.5 Hz`（`8×`） | Qwen3-1.7B + LoRA 双模适配器 | 英文 ASR + 问答摘要 | Apache-2.0 / CC-BY-4.0 |
| **Cohere Transcribe 2.0**（2.0B / 450M） | AED `[非流式]`；FastConformer | 低帧率编码 | 轻量 Transformer AED + 原生对齐头 | 14 语离线 ASR + 词级时间戳 | Apache-2.0 / Apache-2.0 |
| **Nemotron-3.5-Transcribe**（30B / A4B） | MoE LLM-ASR `[非流式]`；长窗编码器 | 长窗低帧率 | 30B-A4B 稀疏 MoE（支持 1 小时上下文） | 40 语 ASR + 31 语 AST + 日志 | OpenMDW-1.1 |
| **Meta Omnilingual ASR**（300M–7B） | 双系（CTC 与 LLM-ASR）；fairseq2 | 自监督多语帧率 | CTC 并行头或上下文 LLM 解码 | **1,600+** 全球语种与少样本适配 | Apache-2.0 / Apache-2.0 |

<a name="sec-11-6-2"></a>

### 11.6.2 架构对比卡 B：流式能力、严格口径指标与失效边界

| 代表模型 | 流式与延迟电路 | 权威测试口径与错误率（% $\downarrow$） | 实测吞吐 $\mathrm{RTFx}$ | 上下文 / 热词能力 | 典型可证伪失效边界 |
|---|---|---|---|---|---|
| **Whisper-large-v3 / v3-Turbo** | 非流式固定 30 s 窗 + 温度退火回退 | Legacy 8-Set：`7.44` / `7.83`<br>9-Set v3：`8.24`；中文 4 集：`9.86` | A100：`145.5×` / `200×`<br>H200 v3：`471×` | 仅支持 `initial_prompt` 短提示 | 短句补零浪费；无 VAD 长静音高幻觉；中文远场会议偏弱 |
| **Parakeet-TDT-0.6B-v3** | 原生流式/跳帧（`d=0..4`）；长音频滑窗 | Legacy 8-Set：`6.32`<br>9-Set：`6.95`（URGENT24 `11.50`） | A100：`3,333×`<br>H200：`14,320×` | 外接浅融合 / TCPGen | 仅限 25 欧语，不支持中日韩；弱语义消歧须靠外部偏置 |
| **Canary-1B-v2** | 非流式整句 AED（长音频需分段） | 25 欧语多语 ASR/AST 高精度 | 低于同编码器 TDT | 提示槽控制语种与标点 | 不支持亚洲语种；自回归长静音需配 VAD 防复读 |
| **SenseVoice-Small** | 超低延迟非自回归单遍（~70 ms/10 s） | 5 语高速基线（Large 中文 4 集 `4.47`） | 较 Whisper-Large 约 `15×` | 无内置 LLM 提示 | 缺内置语言模型，复杂专名与长句语义纠错弱于 LLM 轨 |
| **Granite-5.0-470M-TurboCTC** | 非自回归单遍并行（离线批处理极致） | Paper 7-Set：`5.72`（7 语版 `5.51`）<br>9-Set EN-v1：`7.41` | H100 b128：`13,715×`<br>H200：`21,435×` | 无指令提示 | 默认双向注意力非原生流式；无中文方言与指令跟随 |
| **FireRedASR2S** | 全栈 VAD 切句 + 双轨（AED 轻快 / LLM 强） | 中文 4 集均值 CER：**`2.89`**<br>19 中文方言：`11.55` | 视 AED / LLM 轨与并发而定 | LLM 轨支持上下文纠偏 | 强依赖上游 VAD 切分；优势集中在中英及中文方言 |
| **Qwen3-ASR**（0.6B / 1.7B） | 动态窗口 AuT 原生兼容流式与 20 min 离线 | 9-Set 1.7B：6.15（Dec 7 公开集 5.75；Mid-2026 7-Set 5.59）<br>AISHELL-2：`2.71` / SpeechIO：`2.88` | H200 1.7B：`836×`<br>0.6B C=128：`2,000×` | 原生 `system` 提示热词注入 | 无单调空白护栏，流式必挂 VAD；词时间戳须旁挂 Aligner |
| **Voxtral-Mini-4B-Realtime** | 严格因果滑窗 + AdaRMSNorm 动态切 `240/480/960 ms` | 多语实时流式强基线（随延迟平滑权衡） | 面向低延迟实时流式（恒定显存） | 滑动长文本历史上下文 | 固定 12.5 Hz 节拍推步，离线吞吐低于 TDT/CTC；`240 ms` 档对快语速敏感 |
| **Canary-Qwen-2.5B** | 非流式混合编码器-LLM | Legacy 8-Set：**`5.63`** | A100：`418.3×` | 强文本指令与摘要问答 | 专注英文离线；非流式且显存高于纯 TDT |
| **Cohere Transcribe 2.0** | `[非流式]` 离线高精度批转写 | 9-Set：**`4.97`**（7 公开集 **`4.39`**，URGENT24 `6.77`） | H200：`8,718×`<br>Nano：`20,472×` | 离线整句强编码 | 不支持原生严格因果流式；仅限 14 语 |
| **Nemotron-3.5-Transcribe** | `[非流式]` 1 小时超长窗单遍 | 9-Set：`6.13`（7 公开集 `5.51`） | H200：`473×` | 1 小时全局跨句上下文 | 30B 总权重显存门槛高；非流式；需审 OpenMDW-1.1 协议 |
| **Meta Omnilingual ASR** | CTC 极速 / LLM-ASR 离线双轨 | 1,600+ 语种长尾覆盖前沿 | 随 300M–7B 选型跨越 | 支持少样本上下文语言适配 | 面向全球长尾语种，中英单语商业吞吐不以极限速度见长 |

![图 7-11 Encoder-Adaptor-LLM 语音识别全链路与多类适配器结构回顾](../figures/fig104_concept_llm_asr_pipeline.png)

*图 7-11 汇总从 `16 kHz` 波形到 VAD 门控、低帧率编码器、跨模态适配器、LLM 解码与后置 ITN 的完整工程拓扑，可与下方选型决策树逐层对照。*

<a name="sec-11-6-3"></a>

### 11.6.3 永恒架构选型决策树（脱离具体版本号的物理判据）

模型名字每年都会更新，但支配架构选型的五个物理问题长期有效。工程团队立项时，可直接沿下方五步决策树收敛到唯一主力架构，再结合表 A/B 挑选当季合规权重：

```text
Q1. 是否存在硬实时首字延迟要求（例如语音通话 / 实时交互字幕 < 500 ms）？
 ├── 是 ──▶ Q2. 是否需要大模型级语境纠错与动态延迟调节？
 │           ├── 是 ──▶ 【严格因果滑窗 LLM-ASR】（代表：Voxtral-Mini-4B-Realtime）
 │           │          或【动态窗 AuT LLM-ASR + 前端流式 VAD + LCP 稳定器】（代表：Qwen3-ASR）
 │           └── 否 ──▶ 【8× 因果 FastConformer / Zipformer + TDT 跳帧换能器】（代表：Parakeet-TDT）
 │                      若算力极限受限且仅需短句+情感/事件标签 ──▶ 【非自回归 SAN-M + CTC】（代表：SenseVoice）
 └── 否（离线批处理 / 录音质检 / 会议归档）
      └──▶ Q3. 第一优先级是“极限单卡吞吐与最低单分钟成本”还是“最高精度 / 复杂中文方言 / 1h 全局语境”？
            ├── 极限吞吐与零幻觉 ──▶ 【金字塔非自回归大词表 TurboCTC】（代表：Granite-5.0-TurboCTC）
            │                       或【TDT 跳帧换能器】（代表：Parakeet-TDT-0.6B-v3）
            ├── 离线英文/多语极限精度 ──▶ 【FastConformer + 轻量 AED】（代表：Cohere Transcribe 2.0）
            ├── 中文普通话、方言与歌唱 ──▶ 【全栈 VAD+LLM】（FireRedASR2S）或【AuT+Qwen3】（Qwen3-ASR-1.7B）
            ├── 单遍 1 小时跨句多任务 ──▶ 【长上下文稀疏 MoE】（代表：Nemotron-3.5-Transcribe-30B-A4B）
            └── 极低资源小语种冷启动（> 100 语）──▶ 【千语自监督多语家族】（代表：Meta Omnilingual ASR）
```

选对主架构只完成了生产系统的一半。无论底层模型多强，只要一放进真实业务现场，立刻会遭遇五类绕不开的工程深水区：**毫秒级词级强制对齐、动态热词注入且不误伤普通词、流式字幕防闪烁与语义逆文本规整、14 类线上隐蔽故障排查，以及边听边译的同声传译**。这正是下一章[第 8 章 · 语音识别工程实践、词级强制对齐、故障诊断与语音同声传译](12_forced-alignment-hotwords-post-asr.md)将逐一拆解的硬核战场。

---

<a name="sec-11-7"></a>

## 11.7 本章配套思考与实践题

> 下方题干覆盖本章核心架构机制、配置字段反推、公式量级核算与工程选型决策，完整参考解答与核验脚本对应 Vol.7 独立习题卷 `ex07`。

- <a id="q-e07-01"></a>**`E07-01`（下采样倍率与注意力面积核算）**：已知一段 `24 s` 的 `16 kHz` 语音经 `10 ms` 帧移提取梅尔谱。分别计算 `Whisper-large-v3`（`2×` 下采样，补零至 `30 s` 固定窗）与 `Parakeet-TDT-0.6B-v3`（`8×` 下采样，按实际时长编码）送入自注意力编码器的序列长度 $T_{\mathrm{enc}}$，并计算两者单层全局自注意力得分矩阵元素数量之比。
- <a id="q-e07-02"></a>**`E07-02`（从真实 `config.json` 反推流式延迟与帧率）**：查阅 [`18_voxtral_mini_4b_realtime_2602_config.json`](../assets/configs/specimens/18_voxtral_mini_4b_realtime_2602_config.json)，结合 `audio_length_per_tok`、`downsample_factor`、`default_num_delay_tokens`、`sliding_window` 与 GQA 头数，推导：① 编码器层与投影器后的帧率分别是多少 Hz；② 默认流式延迟为多少毫秒，切换至 `240 ms` 与 `960 ms` 时对应的 $\tau_{\mathrm{delay}}$ 取值；③ 编码器与语言主干滚动 KV 缓存分别覆盖多少秒历史音频。
- <a id="q-e07-03"></a>**`E07-03`（Whisper 三道防幻觉电路边界判定）**：对某 `30 s` 音频窗的解码假设，测得原始文本 UTF-8 字节长为 `360` 字节、`zlib` 压缩后为 `120` 字节，平均对数概率 $\mathrm{avg\_lp} = -0.65$，$p_{\mathrm{no\_speech}} = 0.15$。代入式 (11-2) 判断该窗触发的分支动作，并说明为何命中 `skip-silence` 时不触发温度回退，以及纯靠 $p_{\mathrm{no\_speech}}$ 为何无法单独拦住短语复读。
- <a id="q-e07-04"></a>**`E07-04`（非自回归大词表 TurboCTC 的 $U \le T$ 物理边界）**：假设某说话人语速高达 `4.5` 英文词/秒，经 `8×` 下采样后帧率为 `12.5 Hz`。对比采用字符级词表（平均 `5.5` 字符/词）与 `16,384` 大 BPE 词表（平均 `1.15` 子词/词）时，每 `10 s` 语音所需的最小合法 CTC 帧数（暂按无连续重复子词估算），解释为何 `Granite-Speech-5.0-470M-TurboCTC` 必须搭配大 BPE 词表才能在低帧率金字塔上工作。
- <a id="q-e07-05"></a>**`E07-05`（跨评测口径排错与合规审计）**：某项目组在方案评审 PPT 中写下两句结论：① “`Qwen3-ASR-1.7B`（`5.59%` WER）大幅领先 `Parakeet-TDT-0.6B-v3`（`6.95%` WER），因此英文短句绝对精度高出 `1.36` 个百分点”；② “`SenseVoice` 与 `Nemotron-3.5-Transcribe-30B-A4B` 均为 Apache-2.0，可直接无审核商用”。请依据本章台账逐条指出其中的评测口径混排错误与许可协议事实错误，并给出严谨改写。
- <a id="q-e07-06"></a>**`E07-06`（综合架构选型设计）**：现需为两套完全不同的业务搭建私有化语音识别服务：场景 A 为“每日 `20,000` 小时英语客服录音离线质检，要求单卡 H200 成本最低、零静音幻觉且自带标点”；场景 B 为“中英混说加粤语、四川话直播实时辅助字幕，要求首字延迟 `< 600 ms` 且支持每场直播动态传入 `80` 个商品名热词”。按 §11.6.3 决策树分别给出主选架构、必配前端护栏及一条可证伪失效边界。

---

## 延伸阅读与核心文献

1. **AED 多语弱监督与剪枝蒸馏**：Radford, A. et al. (2022), *Robust Speech Recognition via Large-Scale Weak Supervision (Whisper)* (`arXiv:2212.04356`); Cohere Labs (2026), *cohere-transcribe-2.0: Robust speech recognition with timestamps* (`arXiv:2612.19230`).
2. **Conformer、FastConformer 与 TDT 换能器**：Gulati, A. et al. (2020), *Conformer* (`arXiv:2005.08100`); Rekesh, D. et al. (2023), *Fast Conformer with Linearly Scalable Attention for Efficient Speech Recognition* (`arXiv:2305.05084`); Graves, A. (2012), *Sequence Transduction with Recurrent Neural Networks* (`arXiv:1211.3711`); Xu, H. et al. (2023), *TDT* (`arXiv:2304.06795`); Sekoyan, M. et al. (2025), *Canary-1B-v2 & Parakeet-TDT-0.6B-v3* (`arXiv:2509.14128`).
3. **非自回归多任务与极速蒸馏 CTC**：An, K. et al. (2024), *FunAudioLLM: Voice Understanding and Generation Foundation Models (SenseVoice)* (`arXiv:2407.04051`); IBM Research (2025), *Granite-Speech* (`arXiv:2505.08699`); IBM Research (2026), *Design of the IBM Granite 5.0 TurboCTC ASR Model* (`arXiv:2609.20104`).
4. **中文工业全栈与多语大模型融合**：Xu, K. et al. (2025), *FireRedASR* (`arXiv:2501.14350`); Xu, K. et al. (2026), *FireRedASR2S* (`arXiv:2603.10420`); Shi, X. et al. (2026), *Qwen3-ASR Technical Report* (`arXiv:2601.21337`); Ma, Z. et al. (2024), *SLAM-ASR* (`arXiv:2402.08846`); Bai, Y. et al. (2024), *Seed-ASR* (`arXiv:2407.04675`).
5. **严格因果流式 LLM-ASR 与千语前沿**：Mistral AI (2025), *Voxtral* (`arXiv:2507.13264`); Mistral AI (2026), *Voxtral Realtime* (`arXiv:2602.11298`); Meta AI (2025), *Omnilingual ASR: Open-Source Multilingual Speech Recognition for 1600+ Languages* (`arXiv:2511.09690`); NVIDIA Model Cards: `nvidia/canary-qwen-2.5b`, `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`.
