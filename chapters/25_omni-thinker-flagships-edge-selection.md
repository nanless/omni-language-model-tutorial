# 第 25 章 · 全模态 Thinker 旗舰演化链（四）：端侧硬极限小模型与 21 家族终极选型总表

🌐 **简体中文** ｜ [English](../chapters_en/25_omni-thinker-flagships-edge-selection.md)

> **阅读耗时预估**：完整精读并核对 4 份真实端侧/流式配置标本与 15 强横向大表约 **60～70 分钟**；已读完第 13 章并急需落地单卡、手机端或零文本遗忘方案的工程师，可直接沿各节“3 秒骨架锚定卡”快速扫描，重点研读 §25.2（`MiniCPM-o 4.5` TDM）、§25.3（`Phi-4-Multimodal` 隔离 LoRA）、§25.7（`Voxtral` 因果滑窗）与 §25.8（全卷 15 强 12 字段总表与六大场景决策树），约 **28 分钟**即可完成选型定案。
>
> **双人群分流导航（`Skip-to-Delta`）**：
>
> - *移动端、笔记本与单卡 `24 GiB` 端侧部署工程师*：重点锁定 §25.2（`MiniCPM-o 4.5` `10 Hz + 1 Hz` TDM 音视频时分复用）、§25.4（`Gemma 3n/4` `6.25 tok/s + MatFormer + PLE` 与 `LFM2.5 → LFM3-Audio-2B`）及 §25.7（`Voxtral-Mini-4B-Realtime` `750` 帧滚动因果滑窗）。
> - *主营文本大语言模型、极度担心接入语音拖垮原有文本智力的算法工程师*：优先精读 §25.3（`Phi-4-Multimodal` 冻结主干加模态专属 `MoLoRA` 严格 `0%` 文本退化）、§25.6（`LLaMA-Omni` 在 `VoiceBench` 上的经典语音税警示）与 §25.7（`DeSTA2.5-Audio` 自生成对齐把遗忘压至 `-3.57%`）。
>
> **前置衔接与实操入口**：上一章剖析了以 `Qwen-Omni`、`LongCat-Flash-Omni` 和 `Ming-Flash-Omni` 为代表的双脑稀疏专家与超大规模前沿旗舰。然而现实生产中，大多数业务面临三道硬边界——**端侧内存不超过 `2–12 GiB`、纯文本推理能力不容半点滑坡、或希望用简洁单流统一语音与文本交互**。本章（下篇）沿着这三条主轴逐一拆解其余八大代表家族，实时对照仓内 4 份原厂配置文件——[`05_minicpm_o_4_5_config.json`](../assets/configs/specimens/05_minicpm_o_4_5_config.json)、[`06_phi4_multimodal_config.json`](../assets/configs/specimens/06_phi4_multimodal_config.json)、[`07_voxtral_mini_3b_2507_config.json`](../assets/configs/specimens/07_voxtral_mini_3b_2507_config.json) 与 [`18_voxtral_mini_4b_realtime_2602_config.json`](../assets/configs/specimens/18_voxtral_mini_4b_realtime_2602_config.json)，并在 §25.8 将第 13–14 章全卷 15 强汇入统一的 12 字段终极大表与六大工程场景决策树。

把一台 `560B` 稀疏巨无霸搬上 `8×H800` 集群固然震撼，但真正决定全模态语音智能能否飞入千家万户的，往往是另一类看似克制却极具巧思的工程设计：怎么把能同时“边看、边听、边主动插话”的音视频模型塞进单张消费卡？怎么在不改变原始文本模型哪怕一个权重的前提下安全接上 `12.5 Hz` 听觉？怎么让一部仅有 `2–3 GiB` 可用 NPU 显存的手机常驻本地音频多模态能力？又为什么同样是 `7B` 级模型，有的接上语音后指令遵循能力暴跌逾五十个百分点，有的却几乎零退化？

---

<a name="sec-25-1"></a>

## 25.1 端侧轻量、防遗忘隔离与单流演进总图

从工程约束第一性原理出发，本章剖析的端侧、防遗忘与单流架构全部围绕三个可量化硬指标展开博弈：**设备端常驻显存预算**、**多模态接入引起的文本语音税（Modality Tax）**，以及**端到端因果滑窗延迟下界**。我们可以把文本语音税与端侧总显存需求写成两条极简检验式：

$$
\Delta_{\mathrm{tax}} = \mathrm{Score}_{\mathrm{text}}(\theta_{\mathrm{omni}}) - \mathrm{Score}_{\mathrm{text}}(\theta_{\mathrm{base}}), \qquad M_{\mathrm{edge}} = M_{\mathrm{core}} + M_{\mathrm{enc}} + \mathrm{VRAM}_{\mathrm{KV}}(f_r, W_{\mathrm{win}}) \tag{25-1}
$$

其中，$\Delta_{\mathrm{tax}}$ 为同一纯文本基准上多模态化后模型 $\theta_{\mathrm{omni}}$ 相对原始文本底座 $\theta_{\mathrm{base}}$ 的得分差（负值越大说明遗忘越严重，物理冻结方案可严格锁定 $\Delta_{\mathrm{tax}} = 0$）；$M_{\mathrm{edge}}$ 为端侧常驻总显存，由语言主干常驻权重 $M_{\mathrm{core}}$、声学/视觉前端权重 $M_{\mathrm{enc}}$ 以及受帧率 $f_r$ 和滑窗长度 $W_{\mathrm{win}}$ 共同约束的滚动缓存 $\mathrm{VRAM}_{\mathrm{KV}}$ 三项构成。

![图 14-1 全模态理解主干十五强架构全景：部署体量与表征范式四象限技术版图](../figures/svg/svg_v3_v2_08_thinker_15_landscape.svg)

*图 14-1 整合第 13–14 章主流全模态 Thinker 家族：横轴标定从手机端侧 `<4 GiB` 到云端多卡百亿稀疏 MoE 的部署体量，纵轴区分连续投影/模态隔离 LoRA 与离散/单流交错两大表征范式，覆盖全卷 15 大核心 Thinker 旗舰（含 `ZONOS3-Small`）。*

围绕式 (25-1) 中的两个核心杠杆，本章其余七节按清晰的问题演化链推进：§25.2 看 `MiniCPM-o 4.5` 如何用 `10 Hz` 压帧加 `1 Hz` 时分复用在单卡端侧跑通全双工音视频；§25.3 看 `Phi-4-Multimodal` 如何用冻结主干加隔离式 `MoLoRA` 做到纯文本严格零退化；§25.4 看 `Gemma 3n/4` 与 `LFM2.5 → LFM3-Audio-2B` 如何攻克手机 `2–3 GiB` 常驻内存墙；§25.5 与 §25.6 梳理 `Baichuan-Omni-1.5`、`MOSS-Speech`、`GLM-4-Voice`、`LLaMA-Omni 1/2` 与 `VITA-1.5` 的单流/半双工演进与教训；§25.7 则把 `DeSTA2.5-Audio`、`Ultravox` 与 `Voxtral` 离线/实时双标本放到一起，完成从自生成防遗忘到严格因果无限流式代理的收官。

---

<a name="sec-25-2"></a>

## 25.2 端侧音视频时分全双工标杆：MiniCPM-o 4.5

> **3 秒骨架锚定卡 · MiniCPM-o 4.5（`arXiv:2604.27393`，Apache-2.0）**：`Whisper-medium (50 Hz) → audio_pool_step=5 压至 10 Hz + SigLIP2 (64 query) → 1 Hz (1,000 ms) TDM <unit> 时分切片 → Qwen3-8B (36L, d=4096, 32Q/8KV) → CosyVoice2 / s3tokenizer 流式发声`。

如果说第 13 章的 `Qwen3-Omni` 展示了双脑稀疏专家的上限，那么面壁智能与 OpenBMB 开源的 **`MiniCPM-o 4.5`**（`arXiv:2604.27393`，Apache-2.0）则是**端侧单卡音视频全双工交互**的教科书标杆。它直面的痛点非常具体：在单张 `16–24 GiB` 显卡甚至个人电脑上，怎么同时接住摄像头视频流、麦克风语音流与实时语音合成，还要让模型做到随时被用户打断，并在看到画面异动时无提示主动开口？

![图 14-2 MiniCPM-o 4.5 端侧音视频全双工与 1 Hz 时分复用整体架构原图（PF-116）](../figures/papers/tier1/PF-116.png)

*图 14-2 源自 OpenBMB / ModelBest Team（`OpenBMB/MiniCPM-o`，Apache-2.0，PF-116），呈现 MiniCPM-o 4.5 将 Whisper-medium 音频流、SigLIP2 视觉流经 1 Hz 时分复用切块送入端侧语言主干，并驱动流式声码器实现边看边听边说的闭环。*

<a name="sec-25-2-1"></a>

### 25.2.1 从 `v2.6` 到 `v4.5` 的跨代骨头与 `1 Hz` TDM 时分复用

作为本篇端侧路线的首席代表，我们完整拆解 `MiniCPM-o 4.5` 相对前代 `v2.6` 动手术的四处关键升级：

1. **声学帧率腰斩再腰斩（`25 Hz → 10 Hz`）**：前代 `MiniCPM-o 2.6` 沿用 `Whisper-medium (50 Hz)` 经 `2×` 池化输出 `25 Hz` 特征并接入 `Qwen2.5-7B` 加 `ChatTTS-200M`；到了 **`v4.5`**，前端保持轻量的 `24L` `Whisper-medium`（`80-mel, d=1024, 16H`），但将池化步幅直接扩大为 **`audio_pool_step = 5`**，通过 MLP 投影一口气把音频帧率压至 **`10 Hz`（每秒仅 `10` 个音频 Token）**，把语言主干同步升级为 `36L` `Qwen3-8B`（`hidden_size=4096, 32Q/8KV, max_position_embeddings=40960`），发声侧换装高自然度的 `CosyVoice2` 流式架构。
2. **`1 Hz (1,000 ms)` 音视频时分复用（TDM）与单秒预算**：全双工视频通话最大的显存杀手在于高频视觉帧与语音流混排。`v4.5` 以 `audio_chunk_length = 1.0` 秒为物理节拍，把连续时间切成标准 `1 Hz` `<unit>` 时分切片——每一秒内，固定先打包该秒抽帧的 `SigLIP2` 视觉压缩表示（`query_num = 64` 个视觉查询 Token）与该秒的 `10` 个音频 Token，紧随其后插入轻量全双工决策状态词（如 `<|listen|>` 继续倾听或 `<|speak|>` 立即开口）。单秒多模态输入预算满足：

$$
N_{\mathrm{tdm}} = f_a \cdot \Delta t_{\mathrm{unit}} + N_v + N_{\mathrm{ctrl}} = 10 \times 1 + 64 + N_{\mathrm{ctrl}} \approx 76\ \mathrm{tok/s} \tag{25-2}
$$

其中，$N_{\mathrm{tdm}}$ 为每个 `1 Hz` 时分切片消耗的上下文 Token 数，$f_a = 10\ \mathrm{Hz}$ 为压缩后的音频帧率，$\Delta t_{\mathrm{unit}} = 1.0\ \mathrm{s}$ 为切片时长，$N_v = 64$ 为单帧视觉经压缩后的固定 Token 数（`query_num`），$N_{\mathrm{ctrl}}$ 为切片起止与听/说状态控制符数（约 `2` 个）。算一笔 15 秒直观账：在 `40,960` 原生上下文窗下，每秒仅占 `~76` 个音视频 Token，单轮原生就能支撑近 `9` 分钟不间断边看边听！在公开音视频理解基准上，`v4.5` 取得了 **`WorldSense 55.7`** 与 **`Daily-Omni 80.2`** 的同量级领先表现。

![图 14-3 MiniCPM-o 4.5 1 Hz 时分复用切片、状态词路由与打断截断机制示意](../figures/svg/svg_arch_ch09_minicpmo45_tdm.svg)

*图 14-3 进一步放大 MiniCPM-o 4.5 在每一秒 `<unit>` 切片内部交错排布视觉查询 Token、10 帧音频特征与 `<|listen|>/<|speak|>` 决策槽的时序流转逻辑。*

3. **四阶段渐进训练流**：直接把视觉、音频与全双工主动打断协议混在一起训练，模型很容易在倾听状态不停误抢话。因此团队沿“单模态编码器对齐 → 音视频联合 Omni 预训 → `<unit>` 全双工监听/发声协议 SFT → RLAIF / GRPO 优化主动开口与打断时机”四步推进（官方未公开精确总预训 Token 数，按实录标注边界）。

| 跨代对比维度 | `MiniCPM-o 2.6`（前代基准） | `MiniCPM-o 4.5`（现役开源主力） | 端侧工程收益 |
| :--- | :--- | :--- | :--- |
| **音频前端与池化步幅** | `Whisper-medium` `2×` 池化（`25 Hz`） | `Whisper-medium` **`audio_pool_step = 5`（`10 Hz`）** | 音频 Token 密度直降 `2.5×`，显著省出端侧 KV |
| **音视频交互节拍** | 常规块流式交互 | **`1 Hz (1,000 ms)` TDM `<unit>`** + 听/说状态词 | 单秒固定 `~76 tok/s`，原生支持主动提醒与打断 |
| **语言主干与窗长** | `Qwen2.5-7B` | **`Qwen3-8B`**（`36L, d=4096, max_pos=40960`） | 强多模态推理与近 `9 min` 连续音视记忆窗 |
| **发声侧模块与前瞻** | `ChatTTS-200M` | `CosyVoice2` + `s3tokenizer`（`prelook=3`，`120 ms`） | 音色克隆与流式拟人韵律明显提升 |

<a name="sec-25-2-2"></a>

### 25.2.2 标本 `#05` 实测核对、失效边界与 `v5.5` 闭源坐标

直读仓内原厂标本 [`05_minicpm_o_4_5_config.json`](../assets/configs/specimens/05_minicpm_o_4_5_config.json)，可以逐字核对四条极为关键的底层实现证据：

- **精确压帧与主干规格**：顶层明确写出 `"version": "4.5"`、`"audio_chunk_length": 1.0`、`"audio_pool_step": 5`（验证 `50 / 5 = 10 Hz`）、`"query_num": 64`、`"hidden_size": 4096`、`"num_hidden_layers": 36`、`"num_attention_heads": 32`、`"num_key_value_heads": 8`、`"head_dim": 128`、`"max_position_embeddings": 40960`、`"vocab_size": 151748`、`"stream_input": true`；
- **显式声学前瞻与音频红线 3 对照**：翻开 `tts_config`，可见 `"audio_tokenizer_type": "s3tokenizer"`、`"num_audio_tokens": 6562`、`"s3_stream_chunk_size": 25`、`"s3_stream_n_timesteps": 10`（10 步流匹配），以及极其醒目的 **`"s3_stream_prelook_size": 3`**！这说明其流式声码器在 `25 Hz` 语义码节拍上需要显式预看未来 `3` 帧（即 **`120 ms`** 声学前瞻），正好呼应第 1 章的音频评测红线 3——`streaming` 不等于 `strictly causal` 零前瞻；
- **文本桥接解耦铁证**：`tts_config` 中明确设有 **`"use_llm_hidden_state": false`** 与 **`"use_text": true`**，证明其发声模块采用离散文本流驱动而非强耦合连续隐态直连，从而保留了极高的跨模块稳定性与易量化特性；
- **可证伪失效边界与 `v5.5` 闭源注记**：`v4.5` 全双工打断灵敏度强依赖 `listen_prob_scale` 阈值——在嘈杂外放环境下调小该参数易频繁误抢话，调大则响应发钝。另作精确坐标注记：同系列后续的 **`MiniCPM-o 5.5`** 仅以闭源 API 形式发布（宣称采用 `35B-A3B MoE`、`LES 2.0` 与 `OmniAgent-Flow`），官方仓库尚未开源权重与代码，故不纳入开源自托管主选清单。

---

<a name="sec-25-3"></a>

## 25.3 物理隔离零语音税范式：Phi-4-Multimodal

> **3 秒骨架锚定卡 · Phi-4-Multimodal（`arXiv:2503.01743`，MIT）**：`80-Mel (100 Hz) → 3-Conv (8×) + 24L 严格因果 Conformer (d=1024, left_chunk=18 → 12.5 Hz) + 2L MLP → 全程冻结 Phi-4-Mini (3.8B, 32L, d=3072) + 模态专属 MoLoRA (speech r=320 / vision r=256，总参 5.6B)`。

前文所有方案（从 `Qwen-Omni` 到 `MiniCPM-o 4.5`）都在全模态联合训练中解冻了主干语言模型参数。即便配以高比例纯文本回放，只要动了主干权重，企业最担心的“纯文本代码/数学/指令遵循掉分”风险就永远大于零。微软团队的 **`Phi-4-Multimodal`**（`arXiv:2503.01743`，MIT 许可）回答了一个极其干脆的架构拷问：**如果业务红线要求纯文本推理能力严格不许掉哪怕 `0.1` 分（$\Delta_{\mathrm{tax}} \equiv 0$），架构上该如何做到物理级绝对隔离？**

![图 14-4 Phi-4-Multimodal 冻结文本底座与隔离式 Mixture-of-LoRAs 多模态路由架构原图（PF-35）](../figures/papers/tier1/PF-35.png)

*图 14-4 源自 Microsoft 等人（`arXiv:2503.01743`，Fig. 1，CC BY 4.0，PF-35），清晰呈现视觉与语音支路各自经过独立编码器与投影器，再通过互不交叉的模态专属 LoRA 旁路挂载到完全冻结的 Phi-4-Mini 文本主干上。*

<a name="sec-25-3-1"></a>

### 25.3.1 隔离式 `MoLoRA` 方程与两阶段防污染训练铁律

如图 14-4 所示，`Phi-4-Multimodal` 对文本底座 `Phi-4-Mini`（`3.8B`，`32` 层、`d=3072`、`24Q/8KV`、`vocab_size=200064`）实行**全程 100% 物理冻结**。对于任意线性投影层 $\mathbf{W}_0$，前向传播依据输入请求的模态路由动态切换专属低秩增量：

$$
\mathbf{W}_{\mathrm{eff}}^{(m)} = \mathbf{W}_0 + \frac{\alpha_m}{r_m}\, \mathbf{B}_m \mathbf{A}_m, \qquad m \in \{\mathrm{text},\ \mathrm{audio},\ \mathrm{vision}\} \tag{25-3}
$$

其中，$\mathbf{W}_0$ 为永久冻结的 `Phi-4-Mini` 基础权重；当请求仅含纯文本时（$m = \mathrm{text}$）不挂任何 LoRA（增量项严格为零），保证纯文本数学、代码与逻辑推理精度 **`0.0%` 退化**；当输入包含语音时激活音频专属 $\text{LoRA}_A$（`r = 320, lora_alpha = 640`，约 `460M` 参数）；当输入包含图像或音视混合时按路由激活视觉专属 $\text{LoRA}_V$（`r = 256, lora_alpha = 512`），全机总参 `5.6B`。

这里有一个极易在复现时写错的训练顺序细节：**为什么不能在 Stage 1 一上来就把音频编码器、投影器和 $\text{LoRA}_A$ 一起放开训练？** 设想训练第一步，随机初始化的 `2L MLP` 投影器吐出的全是高方差噪声向量；如果此时就解冻大秩 $\text{LoRA}_A$（`r=320`），主干里的 LoRA 权重会为了抵消前端噪声而被迅速扭曲成“声学滤波补丁”，彻底丧失高层次语义组合能力。因此 `Phi-4-Multimodal` 严格执行**两阶段隔离解冻**：
1. **Stage 1（`~200 万小时` 8 语 ASR 预对齐）**：**冻结文本主干且保持 $\text{LoRA}_A$ 不参与更新**，只训练 `24L` 严格因果 Conformer 音频编码器与 `2L MLP` 投影器，先把原始声学特征稳妥映射进冻结文本模型的词嵌入语义空间；
2. **Stage 2（`~1 亿` 条精选音频指令与多任务 SFT）**：反过来**冻结已经收敛的音频编码器与文本底座**，仅放开投影器与音频专属 **$\text{LoRA}_A (r=320, \alpha=640)$**，在不破坏声学底层表征的前提下专心打磨语音问答、翻译、摘要与复杂指令遵循。

<a name="sec-25-3-2"></a>

### 25.3.2 标本 `#06` 实测解码：严格因果 Conformer 与 `8×` 缩放反差

直读仓内原厂标本 [`06_phi4_multimodal_config.json`](../assets/configs/specimens/06_phi4_multimodal_config.json)，可以一窥这套“严格因果声学前端 + 隔离式双模态 LoRA”的核心配置原貌：

```json
{
  "architectures": ["Phi4MMForCausalLM"],
  "hidden_size": 3072,
  "num_hidden_layers": 32,
  "num_attention_heads": 24,
  "num_key_value_heads": 8,
  "max_position_embeddings": 131072,
  "partial_rotary_factor": 0.75,
  "tie_word_embeddings": true,
  "vocab_size": 200064,
  "audio_processor": {
    "config": {
      "attention_dim": 1024,
      "attention_heads": 16,
      "causal": true,
      "left_chunk": 18,
      "chunk_size": -1,
      "linear_units": 1536,
      "num_blocks": 24,
      "time_reduction": 8
    }
  },
  "speech_lora": {"r": 320, "lora_alpha": 640, "dp": 0.01},
  "vision_lora": {"r": 256, "lora_alpha": 512, "dp": 0.0}
}
```

对照这份真实摘录，可以验证四条含金量极高的工程细节：

- **真·严格因果音频编码器**：`audio_processor.config` 明确列出 `"causal": true`、`"left_chunk": 18`、`"chunk_size": -1`、`"time_reduction": 8`、`"num_blocks": 24`、`"attention_dim": 1024`、`"attention_heads": 16`、`"linear_units": 1536`、`"input_size": 80`（`80-mel`）以及相对位置偏置 `"type": "t5", "t5_bias_max_distance": 500`。它不偷看未来帧，真正以 `12.5 Hz`（`8×` 下采样）满足严格因果流式约束；
- **跨章缩放因子对比洞见**：标本 `#06` 中 `speech_lora` 设 `r: 320, lora_alpha: 640`（$\alpha/r = 2.0$），`vision_lora` 设 `r: 256, lora_alpha: 512`（$\alpha/r = 2.0$），且同时注入全部层的 `qkv_proj / o_proj / gate_up_proj / down_proj`。把这组 `2.0` 缩放因子与第 13 章 `Audio Flamingo 3` `think/` LoRA 的 $\alpha/r = 16/64 = 0.25$ 并排一比，立刻悟透两者截然不同的设计意图：`Phi-4` 要靠大秩大步长（`2.0`）在冻结底座上强行开辟一条全新音频理解通道；而 `AF3` 只想轻推已训好的听觉模型开启慢思考，必须用 `0.25` 极保守步长护住已有听觉感知；
- **长上下文与词表细节**：主干启用 `"partial_rotary_factor": 0.75`（仅对 `75%` 注意力头维度施加旋转位置编码）与 `"rope_scaling": {"type": "longrope"}`，将原始 `4,096` 窗平滑扩展至 **`131,072`**，且启用 `"tie_word_embeddings": true` 复用 `200,064` 超大词表嵌入矩阵大幅节省端侧参数；
- **可证伪失效边界**：`Phi-4-Multimodal` 为纯理解与多任务推理模型，**不含内置语音合成 Talker**（需外接流式 TTS 组成语音助手）；且由于所有跨模态交互均受限于固定低秩子空间 `r=320`，在极端复杂的长视频跨模态多跳推理上天花板逊于全量联训的稀疏 MoE 大脑。

---

<a name="sec-25-4"></a>

## 25.4 手机端侧常驻与液态混合主干：Gemma 3n / 4 Audio 与 LFM2.5 至 LFM3-Audio-2B

当部署目标进一步下探到只有 **`2–3 GiB` 可用 NPU / GPU 显存**的旗舰智能手机或无独立显卡的轻薄本时，连 `5.6B` 的 `Phi-4-Multimodal` 与 `8B` 的 `MiniCPM-o 4.5` 都显得过于沉重。Google DeepMind 的 **`Gemma 3n / Gemma 4 Audio`** 与 Liquid AI 的 **`LFM2.5 → LFM3-Audio-2B`**，分别从“显存卸载+弹性子网”与“液态卷积混合主干”两条截然不同的路线，把本地全模态语音推理带入了真正的手机与单核 CPU 时代。

<a name="sec-25-4-1"></a>

### 25.4.1 Gemma 3n 与 Gemma 4 Audio：`6.25 tok/s` USM、MatFormer 与 PLE

> **3 秒骨架锚定卡 · Gemma 3n / Gemma 4 Audio（`google-deepmind/gemma`，`arXiv:2607.02770`）**：`精简 USM 音频编码器 (Gemma 3n: 6.25 tok/s / 160 ms; Gemma 4: 25 tok/s / 40 ms) → MatFormer 嵌套弹性主干 + PLE 逐层嵌入卸载 CPU 内存 → 手机端 2–3 GiB 常驻推理`。

为什么一个标称 `5B–8B` 总参数的多模态模型，能在智能手机上仅占用 **`2–3 GiB`** 设备显存流畅运行？`Gemma 3n`（以及升级至 Apache-2.0 协议的 `Gemma 4`）依靠三项环环相扣的端侧架构创新：

1. **极致低帧率 USM 音频编码器（`6.25 tok/s`）**：基于 Google 通用语音模型（USM）架构精简改造，在 `Gemma 3n` 中直接把音频压缩到每 `160 ms` 仅产出 **`1` 个音频 Token（`6.25 tok/s`）**——相较常见 `25 Hz` 前端直接把端侧 Prefill 算力与 KV 显存砍掉 `4×`，大幅减轻移动端发热与电池损耗；而在后续 **`Gemma 4`**（`arXiv:2607.02770`）中则提供更精细的 `40 ms`（`25 tok/s`）帧率档位以提升快语速与细粒度识别精度。
2. **`MatFormer`（俄罗斯套娃嵌套弹性子网）**：在训练阶段，同一个 Transformer FFN 内部嵌套训练了大、中、小多档有效宽度子网络（如 `E2B` 嵌套在 `E4B` 内部）。运行时设备无需下载两份权重，可以根据机身温度（如触及 `42°C` 热节流线）或电池电量，通过动态 Mix-and-Match 实时切入更轻的嵌套子网继续推理，保住实时流式不断音。
3. **`PLE`（Per-Layer Embeddings，逐层嵌入卸载）**：多语大词表（常超 `256K`）的嵌入矩阵往往吞掉小模型超过一半的参数体积。`Gemma 3n` 将海量逐层词表嵌入表拆解为按当前 Token ID 稀疏查表的 `PLE` 参数，**全部卸载常驻在手机大容量主机 CPU 内存（RAM）中**，每步仅把命中的极小向量搬入 GPU / NPU 参与计算。设备侧核心常驻显存可写作：

$$
M_{\mathrm{dev}} = M_{\mathrm{core}}^{\mathrm{quant}} + M_{\mathrm{usm}} + \mathrm{VRAM}_{\mathrm{KV}}(f_r) \ll M_{\mathrm{core}}^{\mathrm{quant}} + M_{\mathrm{ple}} \tag{25-4}
$$

其中，$M_{\mathrm{dev}}$ 为手机 GPU/NPU 实际占用的高速显存，$M_{\mathrm{core}}^{\mathrm{quant}}$ 为量化后的核心非嵌入计算权重（`E2B / E4B` 有效活跃参仅约 `2B / 4B`），$M_{\mathrm{usm}}$ 为轻量音频编码器权重，$M_{\mathrm{ple}}$ 为卸载至 CPU RAM 的巨型逐层嵌入表体积。

工程选型必须牢记两道硬边界：**一是模型变体筛选**——同仓库中 **`Gemma 4` 仅 `E2B`、`E4B` 与 `12B Unified` 变体包含原生音频编码器**，切不可误拿纯视觉/纯文本变体部署语音任务；**二是协议与门控差异**——`Gemma 3n` 权重遵循 `Gemma Terms of Use`（且在 Hugging Face 为手动审批门控仓，故不纳入匿名免登录标本包），而 `Gemma 4` 权重已切换为宽松的 **Apache-2.0** 许可。

<a name="sec-25-4-2"></a>

### 25.4.2 LFM2.5-Audio 到 LFM3-Audio-2B：全因果液态混合卷积与单核极速

> **3 秒骨架锚定卡 · LFM2.5-Audio (1.5B) → LFM3-Audio-2B（`arXiv:2511.23404` 底座演进，`LFM Open License v1.0`）**：`128-Mel → 全因果 LFM 滑窗编码器 (sliding_window=32 + 短卷积) → 混合卷积-注意力 LFM 主干 (6 text : 12 audio 交错) → LiquidCodec (80 ms / 12.5 Hz / 12 码本, maskgit_steps=3) → 24 kHz 语音`。

传统纯 Transformer 在端侧 CPU 上跑长音频交互时，注意力层的二次计算与庞大 KV 读写很快会撞上内存带宽墙。Liquid AI 在液态基础模型（`LFM2`，`arXiv:2511.23404`）基础上推出的两代超轻音频模型，展示了“**短卷积 + 局部滑窗注意力混合主干**”的端侧爆发力：

- **初代 `LFM2.5-Audio-1.5B`**：由 `1.2B` 混合卷积-注意力主干（`block_dim=2048, ff=12288, SwiGLU`）搭配源自 `canary-180m-flash` 的 `17L` 非因果 FastConformer（`115M`, `8×` 下采样）与 `8` 码本 RQ-Transformer 构成，在输出端采用 `6` 文本 : `12` 音频交错并设置 `semantic_codebook_factor=100`、`codebook_weight="log"` 强化首层语义对齐；
- **二代 `LFM3-Audio-2B` 的关键手术**：直接拆掉前代的非因果 FastConformer，换装自研**全因果 LFM 音频编码器**（右填充严格因果 STFT `n_fft=400, hop=160` + 滑窗注意力 `sliding_window=32` + 门控短卷积，`dim_in=128, dim_conv=256, dim_out=768`），同时把声码前端升级为自研 **`LiquidCodec`**（`80 ms / 12.5 Hz` 节拍、`12` 码本、`audio_vocab_size=2017`，解码采用 `maskgit_steps=3` 并行预测加速）。

这套“全因果短卷积编码 + 混合主干 + 3 步并行声码”组合在端侧实测表现极为惊人：**实时流式编码 Prefill 首字延迟（TTFT）压低至 `50 ms`，`LiquidCodec` 在 Apple M4 Max 单核 CPU 上即可跑到 `87×` 实时速度**，并且原生提供 `GGUF / ONNX / MLX` 三端量化生态。它的合规与能力边界需要提前标清：两代模型权重均遵循 **`LFM Open License v1.0`**（免费商用限年营收上限条款，超标须另签商业授权），且 `1.5B–2B` 级轻量主干在深奥世界知识与长程复杂多跳推理上天然不及 `7B–30B` 云端大脑，最适合端侧极速语音助手、离线翻译与本地隐私对话。

下表并排对比这两支手机与笔记本端侧核心家族，帮助终端研发团队按硬件形态快速拍板：

| 端侧对比维度 | `Gemma 3n / Gemma 4 Audio` | `LFM2.5-Audio (1.5B) → LFM3-Audio-2B` |
| :--- | :--- | :--- |
| **核心端侧减负技术** | `USM 6.25 tok/s`（G4 含 `25 tok/s`）+ `MatFormer` 嵌套子网 + **`PLE` 卸载 CPU 内存** | **全因果 LFM 滑窗短卷积编码器** + 混合卷积-注意力主干 + `3` 步并行 `LiquidCodec` |
| **端侧典型显存与运行形态** | 手机 GPU / NPU 常驻 **`2–3 GiB`**（大词表嵌入留主机 RAM）；适配 `LiteRT-LM` | 笔记本 CPU / 手机 **`< 3 GiB`**；原生提供 `GGUF / ONNX / MLX`；M4 Max 单核 `87×` 实时 |
| **原生发声与交互定位** | 纯多模态理解（无内置发声 Talker）；适合端侧隐私听写、翻译与视听问答 | 内置 `24 kHz` 流式语音合成（`TTFT ~50 ms`）；适合低延迟离线语音对话助手 |
| **许可与选型雷区** | `3n` 用 Gemma ToU 且门控；`4` 切 **Apache-2.0**，但**仅 `E2B/E4B/12B Unified` 含音频** | `LFM Open License v1.0`（年营收上限条件商用）；`2B` 级主干不宜承担复杂长程推理 |

端侧落地时还有一条容易被忽略的**异构量化与热节流守恒律**：当把 `Gemma 4 Audio` 或 `LFM3-Audio-2B` 压至 `4-bit` 放进手机或轻薄本时，可以对语言主干线性层启用 `Q4_K_M / W4A16` 大幅省显存，但声学前端编码器与 `LiquidCodec` 声码解码层应优先保留 `F16` 或 `Q8_0` 精度，以防量化噪声破坏 `4–8 kHz` 高频清擦音与中文四声基频曲线。在持续运行 `15 min` 以上的真实通话场景中，建议绑定设备温控探针，当机身温度越过 `42°C` 触发 SoC 降频时优先切换 `MatFormer` 轻档或降低视觉抽帧频率，守住语音流实时率 `RTF < 0.85` 不断音。

---

<a name="sec-25-5"></a>

## 25.5 单流原生演进三代表：Baichuan-Omni-1.5、MOSS-Speech 与 GLM-4-Voice

离开手机端侧，回到主流 `7B–9B` 单卡 `24 GiB` 主战场，还有一条极具生命力的技术路线：**放弃“外挂复杂 Talker 双脑”，探索用一条统一的单流语言主干同时承载语音理解、文本思考与语音生成**。本节把三条最具代表性的单流演进骨头并排剖开——从五步渐进四模态的 `Baichuan-Omni-1.5`、跳过文本引导直出语音的 `MOSS-Speech`，到奠定单码本监督语义 Tokenizer 标准的 `GLM-4-Voice`。

![图 14-5 GLM-4-Voice 单码本交错、Step-Audio 2 混合与 Kimi-Audio 双头单流架构横向对照](../figures/svg/svg_arch_ch06_glm4voice_stepaudio2_kimiaudio.svg)

*图 14-5 对比单流与准单流体系在前端表征（监督单码本 VQ vs 冻结连续 vs 连续加离散相加）与输出交错节拍上的关键结构差异。*

<a name="sec-25-5-1"></a>

### 25.5.1 Baichuan-Omni-1.5：五步渐进四模态解锁与“不望名生义”的配置实查

> **3 秒骨架锚定卡 · Baichuan-Omni-1.5（`baichuan-inc/Baichuan-Omni-1.5`，Apache-2.0）**：`Baichuan-Audio-Tokenizer (8-RVQ @ 12.5 Hz) + 视觉编码器 → 四模态 64k 单流交错 → 实查主干 Qwen2.5-7B (28L, d=3584, vocab=152,064) → 文本头 + 独立 Audio Head → Flow Matching`。

> **原图站内延伸查阅（Tier-2 网站缩放图，不编入印刷 PDF）**：[Baichuan-Omni-1.5 架构原图](../figures/papers/tier2/PF-36.png)（源自 `baichuan-inc/Baichuan-Omni-1.5`，Apache-2.0）。

`Baichuan-Omni-1.5` 对工程读者有两项极高价值的启发。**第一项启发来自真实配置核查**：尽管模型对外命名为 `Baichuan-Omni-1.5`，但直接核查其 Hugging Face 官方仓库 `baichuan-inc/Baichuan-Omni-1d5`（Hugging Face 仓名以 `1d5` 表示 `1.5`）的 `config.json` 可以确认，其底层语言主干实为 **`Qwen2.5-7B` 规格**（`hidden_size=3584`、`num_hidden_layers=28`、`intermediate_size=18944`、`vocab_size=152064`）——这再次印证了第 13 章开篇的铁律：读架构必须直读配置文件，绝不可望名生义。

**第二项启发是它教科书级的五步渐进四模态解锁训练流**。要在同一个 `7B` 单主干里塞进图像、视频、音频与文本四模态并扩到 `64K` 窗，团队没有一锅端全训，而是按严格顺序分五步解锁：① **Stage 1** 图文基础对齐；② **Stage 2** 接入 `Baichuan-Audio-Tokenizer`（基于 Whisper-large 加残差卷积构建 **`8-RVQ @ 12.5 Hz`** 音频离散码本）与独立音频嵌入层完成语音理解对齐；③ **Stage 3** 四模态单流联合持续预训练并同步扩展至 `64K` 长上下文；④ **Stage 4.1** 全模态理解指令微调；⑤ **Stage 4.2** 激活独立 `Audio Head` 与流式 Flow Matching 解码器完成双语实时语音对话微调。其工程边界在于，输入端依赖 `8-RVQ` 离散量化，面对极细腻的非人声环境纹理与微弱高频谐波时存在量化信息上限。

<a name="sec-25-5-2"></a>

### 25.5.2 MOSS-Speech：无显式文本引导的原生单流语音探索

> **3 秒骨架锚定卡 · MOSS-Speech（`arXiv:2510.00499`，Apache-2.0）**：`原生离散语音 Token 与文本 Token 同流交替 → 模态分裂层（Modality-Splitting Layers）解耦表征干扰 → 无需内部文本草稿直接完成语音到语音理解与生成`。

> **原图站内延伸查阅（Tier-2 网站缩放图，不编入印刷 PDF）**：[MOSS-Speech 架构原图](../figures/papers/tier2/PF-131.png)（源自复旦大学 OpenMOSS 团队 `OpenMOSS/MOSS-Speech`，Apache-2.0）。

无论是 `Qwen-Omni` 的 Thinker–Talker，还是下文 `GLM-4-Voice` 的文本-音频交错，主流方案几乎都默认一条“文本拐杖”：模型开口前先在内部吐出对应文字，再由文字引导生成语音。这种设计保住了逻辑智商，却也引入了文本与声学节拍之间的强制同步延迟，并且难以直接生成无法用文字转写的即兴哼唱、笑声连贯停顿或原生语音韵律变奏。

复旦大学 OpenMOSS 团队的 **`MOSS-Speech`**（`arXiv:2510.00499`，Apache-2.0）直击这一范式边界，提出**无显式文本引导（Without Text Guidance）的原生语音到语音单流架构**。它的核心差异骨头是在单一自回归语言主干内部引入**模态分裂层（Modality-Splitting Layers）**并配以从文本预训练模型平滑过渡的冻结/渐进对齐策略：在浅层与深层针对语音 Token 与文本 Token 分设独立路由或前馈参数，在中层共享语义推理主干，使模型既可以直接消费和输出原始语音 Token、保留纯文本底座的知识智力，又能根据任务需要无缝在纯语音原生对话与音文交替模式之间自由切换。

从训练工程看，把纯文本预训练主干改造成单流原生语音模型最大的隐患，是语音离散序列长达文本序列的 `3–5` 倍，若不加区分地共享全部注意力与前馈权重，高频声学局部预测会迅速覆盖浅层词法与深层语法表征。`MOSS-Speech` 通过在首尾关键层实施参数分裂、中间层保留共享语义推理通道，在单流架构内做出了类似“轻量级软隔离”的效果。它的物理边界在于，放弃文本拐杖后，超复杂长程数学或严密代码逻辑推理的稳定性仍弱于先生成显式文本草稿的 Thinker 架构。

<a name="sec-25-5-3"></a>

### 25.5.3 GLM-4-Voice：单码本监督语义 Tokenizer 奠基与 `13:26` 音文交错

> **3 秒骨架锚定卡 · GLM-4-Voice（`arXiv:2412.02612`，Apache-2.0）**：`Whisper 编码器 + 单层监督 VQ 瓶颈 (12.5 Hz / 16,384 单码本) → GLM-4-9B 单流交错 (13 文本 : 26 语音 Token) → 流式 Flow Matching + HiFi-GAN 声码器`。

> **原图站内延伸查阅（Tier-2 网站缩放图，不编入印刷 PDF）**：[GLM-4-Voice 架构原图](../figures/papers/tier2/PF-68.png)（源自 Zeng 等人 `arXiv:2412.02612`，Fig. 2，CC BY 4.0）。

智谱 AI 的 **`GLM-4-Voice`**（`arXiv:2412.02612`，Apache-2.0）虽然早于双脑稀疏大潮，却贡献了整个开源语音大模型生态复用率最高的一根核心骨头——**`12.5 Hz / 16,384` 单码本监督语义 Tokenizer**（包括第 13 章的 `Kimi-Audio` 也直接复用了这套离散码本）。

为什么它能仅凭**单层**码本就同时扛住语义与基础情绪韵律？秘诀在于它在 Whisper 语音编码器顶层插入一个向量量化（VQ）瓶颈层，并在大规模语音识别（ASR）监督目标下端到端联合训练：Whisper 的强抗噪编码器保证了底层声学韵律与副语言特征不流失，ASR 监督损失迫使 `16,384` 个离散码字精准对齐音素与词义边界，而 `12.5 Hz` 低帧率则让单层码流无需复杂多码本延迟调度，就能像普通外语单词一样直接并入 `GLM-4-9B` 的主干词表。

在生成端，`GLM-4-Voice` 采用极其简洁的 **`13:26` 文本-语音块交错协议**：主干先自回归生成 `13` 个文本 Token 确立语义骨架与语气指令，立刻切到音频子词表吐出 `26` 个对应语音 Token（约 `2.08 s` 语音，且流式声码器无需等满 `26` 个即可分批起播），如此往复循环。交错单流的首包与单块节拍耗时满足：

$$
T_{\mathrm{blk}} = \frac{N_{\mathrm{txt}}}{r_{\mathrm{txt}}} + \frac{N_{\mathrm{aud}}^{\mathrm{first}}}{r_{\mathrm{aud}}} + T_{\mathrm{fm}} \tag{25-5}
$$

其中，$T_{\mathrm{blk}}$ 为首个语音块可播出的等待耗时，$N_{\mathrm{txt}} = 13$ 为前置文本引导 Token 数，$r_{\mathrm{txt}}$ 与 $r_{\mathrm{aud}}$ 分别为语言主干的文本与音频 Token 生成速率（单位 `tok/s`），$N_{\mathrm{aud}}^{\mathrm{first}}$ 为流式 Flow Matching 起播所需的最小音频码数（如 `10` 个码对应 `0.8 s` 帧窗口内的首个流式块），$T_{\mathrm{fm}}$ 为声码器局部合成耗时。算一笔 15 秒直观账：若单卡解码速率为 `80 tok/s`，前置 `13` 个文本 Token 仅耗时 `162.5 ms`，起播 `10` 个音频 Token 耗时 `125 ms`，配合流式声码器可在半秒内平稳起播。其清晰边界在于单码本对复杂音乐、多乐器声景与极端音色保真度不及 `16` 层多码本方案，且纯音频主干不含原生视觉理解通道。

---

<a name="sec-25-6"></a>

## 25.6 半双工流式读写与免唤醒轻量端到端：LLaMA-Omni 1/2 与 VITA / VITA-1.5

并非所有团队都拥有数百万小时语音与千卡预训练预算。本节剖析两支极受中小团队与学术界欢迎的轻量端到端原型——**`LLaMA-Omni 1 & 2`** 与 **`VITA / VITA-1.5`**。除了梳理它们极低算力开销下的工程巧思，本节还承担两项重要的概念纠偏职责：明确界定 `LLaMA-Omni 2` 的**半双工流式读写**属性，并用实测数据敲响“未做防遗忘隔离就硬训”引发剧烈语音税的警钟。

<a name="sec-25-6-1"></a>

### 25.6.1 LLaMA-Omni 1 与 2：半双工 `R:W = 3:10` 交错与 `VoiceBench` 语音税铁证

> **3 秒骨架锚定卡 · LLaMA-Omni 1 / 2（`arXiv:2409.06666` / `arXiv:2505.02625`）**：`Whisper 编码器 → 轻量降采样适配器 → LLaMA-3.1-8B / Qwen2.5 → 并行 CTC 单元头 (v1) 或自回归流式读写解码器 (v2, R:W = 3:10 半双工)`。

![图 14-6 LLaMA-Omni 轻量编码器直连与流式语音解码器结构对比示意](../figures/svg/svg_arch_ch06_llama_omni_mini_omni.svg)

*图 14-6 呈现 LLaMA-Omni 系列以极低训练成本将 Whisper 编码器直连开源文本大模型并挂接同步/流式语音解码单元的极简原型结构。*

中科院计算所团队推出的 **`LLaMA-Omni`**（`arXiv:2409.06666`）仅用 `4` 张 GPU 在不到三天时间内，基于 `200K` 合成语音对话指令数据就打通了“Whisper 编码器 → 适配器 → `LLaMA-3.1-8B` → 非自回归流式语音单元解码器”的低延迟端到端交互；升级版 **`LLaMA-Omni 2`**（`arXiv:2505.02625`）将后端升级为自回归流式语音解码器，采用经典的 **`Read-Write (R:W = 3:10)` 流式读写交替策略**——解码器每从主干读取 `3` 个新生成的文本 Token，就连续写出 `10` 个离散语音单元送入流式声码器，大幅提升了语音自然度与韵律连贯性。

这里必须做一次严肃的架构归类界定：**`LLaMA-Omni 2` 的 `R:W = 3:10` 属于“半双工流式交替读写”**（模型在听完用户整轮发言后，边生成文字边流式吐音，以压缩首包等待时间），**绝不可与 `MiniCPM-o 4.5` 的全双工时分复用（边说边听、支持实时插话）混为一谈**。

更具警示意义的是 `LLaMA-Omni` 在全行业语音税评测中留下的量化铁证：在 **`VoiceBench`**（`arXiv:2410.17196`）实测中，同一颗 `LLaMA-3.1-8B` 底座在未加防遗忘隔离、直接以小规模语音指令集微调成 `LLaMA-Omni` 后，指令遵循基准 **IFEval 从 `69.53` 暴跌至 `14.87`（骤降 `-54.66` 个百分点）**，安全拒答基准 **AdvBench 从 `98.08` 坍塌至 `11.35`（骤降 `-86.73` 个百分点）**！无独有偶，在复杂推理基准 **`VERA`**（`arXiv:2509.26542`）的竞赛数学专项上，未做充分防退化隔离的语音化改造同样暴露了从 `74.8%` 跌至 `6.1%`（`-68.7` 个百分点）的断崖。这组触目惊心的实测数字，正是催生 `Phi-4` 隔离 `MoLoRA` 与 `DeSTA2.5` 自生成对齐的直接原因。

<a name="sec-25-6-2"></a>

### 25.6.2 VITA 与 VITA-1.5：仅凭 `1.4 万小时` 数据的三阶段防遗忘与免唤醒状态词

> **3 秒骨架锚定卡 · VITA / VITA-1.5（`arXiv:2408.05211` / `arXiv:2501.01957`）**：`Mel-fbank → 4× 卷积 + 24L Transformer (~350M) → 卷积适配器 (12.5 Hz) + 免唤醒状态词 → Qwen2.5-7B (v1.5) → 冻结 LLM 接内置语音解码器（端到端延迟约 1.5 s）`。

![图 14-7 VITA-1.5 免唤醒状态词路由与轻量端到端旁路交互结构示意](../figures/svg/svg_arch_ch09_sidecar_freezeomni_flexduo_vita.svg)

*图 14-7 展示以 VITA-1.5 为代表的轻量端到端交互旁路：通过内置状态词在进入生成前识别有效查询与环境杂音，并在最后阶段冻结语言主干训练语音解码器以守住文本底座能力。*

如果团队既没有百万小时级海量音频，又不想像 `LLaMA-Omni` 那样把文本底座训塌，南京大学与腾讯优图等团队提出的 **`VITA`**（`arXiv:2408.05211`，初代基于 Mixtral 8x7B 双实例热切实现准双工）与 **`VITA-1.5`**（`arXiv:2501.01957`，底座换为 `Qwen2.5-7B`）给出了一套高性价比的三阶段轻量范式：

- **免唤醒内置状态词机制**：面对真实房间里此起彼伏的闲聊与背景电视声，传统方案依赖外置唤醒词（如“你好小爱”）。`VITA` 在词表中引入专用状态控制词，在输入端同步判别当前音频究竟是“指向助手的有效提问”还是“无关环境人声/杂音”，命中杂音则直接输出静音跳过符终止回复，省去生硬唤醒步骤；
- **轻量 `14,000 h` 三阶段防遗忘训练**：Stage 1 完成视觉对齐；Stage 2.1 仅用约 **`11,000 h`** 数据通过 CTC 辅助对齐先把 `~350M` 声学编码器与 `12.5 Hz` 卷积适配器校准到位，再经 Stage 2.2 少量 Speech QA 指令微调；Stage 3 **彻底冻结 LLM 主干**，仅用 **`3,000 h`** 语音数据单独训练后端语音解码器。在如此克制的数据预算下，模型同时兼顾了视频、音频理解与端到端发声；
- **工程与合规边界**：`VITA-1.5` 端到端语音响应延迟约 **`1.5 s`**，显著高于 `Qwen3-Omni`（纯音 `C=1` `234 ms`）与原生全双工系统，更适合中低并发免唤醒原型验证；同时须严格留意其上游仓库遵循 **`VITA Research License` `[非商限制]`**，商用落地前须独立审慎评估授权范围。

---

<a name="sec-25-7"></a>

## 25.7 自生成防遗忘、极简开源脚手架与因果滑窗代理：DeSTA2.5-Audio、Ultravox 与 Voxtral

最后这一组三款开源模型，代表了音频理解工程化落地的三个极端实用切面：**最低标注成本防文本遗忘（`DeSTA2.5-Audio`）**、**最透明干净的开源接入脚手架（`Ultravox`）**，以及**商用级 40 分钟长窗函数调用与无限时长因果滑窗流式代理（`Voxtral` 离线与实时双杰）**。

<a name="sec-25-7-1"></a>

### 25.7.1 DeSTA2.5-Audio：用冻结底座自生成分布根治语音税

> **3 秒骨架锚定卡 · DeSTA2.5-Audio（`arXiv:2507.02768`，Apache-2.0）**：`Whisper 音频编码器 + 轻量 Q-Former / 适配器 → 冻结文本 LLM 自生成目标回答分布 → 零人工语音指令集跨模态对齐（Speech-IFEval 遗忘压低至 -3.57%）`。

![图 14-8 DeSTA2.5-Audio 基于冻结文本大模型自生成回答的跨模态防遗忘对齐架构原图（PF-69）](../figures/papers/tier1/PF-69.png)

*图 14-8 源自 Lu 等人（`arXiv:2507.02768`，Fig. 2，CC BY 4.0，PF-69），呈现 DeSTA2.5-Audio 不依赖人工重写语音指令，而是让同一文本底座先基于转写与声学描述自生成回答，再逼迫音频输入分支对齐自身原始输出分布的巧妙闭环。*

为何用外部合成的语音指令微调总会把文本模型训偏（如上节 `LLaMA-Omni` 惨跌 `-54.66 pp`）？核心根因在于**外部指令答案的措辞分布与目标 LLM 自身原有的输出分布存在剧烈偏移**——强行用交叉熵把底座拉向别人的回答风格，顺带就把底座原本的指令遵循能力扯散了。`DeSTA2.5-Audio`（`arXiv:2507.02768`，Apache-2.0）想出了一个极具洞察力的“解铃还须系铃人”方案：

先把每段音频的转写文字与声学属性标签（情绪、语速、环境声等）拼成纯文本描述 $\mathcal{T}(x)$，送入**原封不动的冻结文本底座 $p_{\theta_0}$**，让模型自己针对指令 $q$ 生成一份完全符合自身原本分布的参考回答 $\hat{y} \sim p_{\theta_0}(\cdot \mid \mathcal{T}(x), q)$；随后在训练音频适配器与轻微调阶段，直接以这份**自生成回答 $\hat{y}$** 作为音频输入 $x$ 的监督目标：

$$
\mathcal{L}_{\mathrm{self\text{-}align}}(\psi) = -\mathbb{E}_{(x, q)}\!\left[\sum_{u=1}^{|\hat{y}|} \log p_{\theta_0, \psi}\!\big(\hat{y}_u \mid x, q, \hat{y}_{<u}\big)\right], \qquad \hat{y} \sim p_{\theta_0}\!\big(\cdot \mid \mathcal{T}(x), q\big) \tag{25-6}
$$

其中，$\psi$ 为待优化的音频跨模态适配器参数，$p_{\theta_0}$ 为冻结文本基座，$\mathcal{T}(x)$ 为离线提取的音频内容与属性文本描述，$\hat{y}$ 为基座自身采样出的回答序列。因为目标分布原本就出自模型自己之手，优化过程几乎不需要扭曲语言模型的固有行为，仅需把音频特征稳稳映射到与 $\mathcal{T}(x)$ 等价的潜空间位置即可！最终，它在无需昂贵人工语音指令标注的前提下，将 `Speech-IFEval` 指令遗忘率硬生生压低至 **`-3.57%`**。其清晰边界在于该方案专注语音理解与指令保持，不含原生发声 Talker，且训练期自生成质量受限于离线属性描述器 $\mathcal{T}(x)$ 对极细微副语言的覆盖度。

<a name="sec-25-7-2"></a>

### 25.7.2 Ultravox：极简透明的开源语音接入脚手架

> **3 秒骨架锚定卡 · Ultravox（`fixie-ai/ultravox`，MIT）**：`Whisper 编码器 → 栈式帧堆叠降采样投影器（Stack-and-Project）→ 开源 Llama / Qwen 文本主干（原生低代码门槛教学与二次定制范本）`。

![图 14-9 Ultravox 极简开源音频编码器与栈式投影器直连文本大模型架构原图（PF-70）](../figures/papers/tier1/PF-70.svg)

*图 14-9 源自 Fixie.ai Ultravox Team（`fixie-ai/ultravox`，MIT，PF-70），展示仅靠 Whisper 音频编码器叠加栈式帧堆叠投影器即可把音频特征直接嵌入文本大语言模型词空间的极简开源范本。*

对于初次尝试把自有业务微调过的文本 LLM 升级为“听得见语音”的工程团队，Fixie.ai 开源的 **`Ultravox`**（MIT 许可）是最容易读懂并改造成生产脚手架的范本。如图 14-9 所示，它没有任何晦涩的多流路由或私有声码器：音频过标准 Whisper 编码器后，将相邻若干帧特征沿通道维直接堆叠（Stack）降采样，再经轻量 SwiGLU / 线性投影器映射到文本主干维度，替换提示词里的音频占位符即可完成端到端语音问答与工具调用。其工程边界同样透明——沿用标准 Whisper 编码器使其单窗天然受限于 `30 s` 声学切分边界，长录音需外层切段，且发声须外挂独立流式 TTS。

<a name="sec-25-7-3"></a>

### 25.7.3 Voxtral Mini 3B 与 Voxtral-Mini-4B-Realtime：40 分钟长窗与 `750` 帧因果滑窗双标本剖析

> **3 秒骨架锚定卡 · Voxtral 双代（`arXiv:2507.13264` / `arXiv:2602.11298`，Apache-2.0）**：
>
> - 离线版 `Voxtral Mini 3B`（含编码器总参 `~4.7B`）：`Whisper-v3 (50 Hz) → 4× GELU MLP (12.5 Hz) → 30L Llama-style LM (128K 窗，32K 吞 40 min + 原生语音 JSON 函数调用)`；
> - 实时版 `Voxtral-Mini-4B-Realtime`（总参 `~4.4B`）：`2L 因果卷积 + 32L 因果滑窗编码器 (sliding_window=750 帧 / 15 s) → 4× (12.5 Hz) → 26L 滑窗 LM (sliding_window=8192) + 推理期动态延迟调节`。

![图 14-10 Voxtral Realtime 严格因果滑窗音频编码器、动态延迟条件与滚动 KV 缓存流式架构原图（PF-40）](../figures/papers/tier1/PF-40.jpg)

*图 14-10 源自 Mistral AI（`arXiv:2602.11298`，Fig. 2，CC BY 4.0，PF-40），直观对比离线全段编码与 Voxtral Realtime 严格因果滑窗流式推理的帧级对齐与延迟调节机制。*

Mistral AI 开源的两代 **`Voxtral`**（均为商用极度友好的 **Apache-2.0** 许可；注意仅另行发布的 `Voxtral-4B-TTS` 因上游语料带非商限制，理解与实时转写版全为洁净 Apache-2.0），通过仓内两份极其清爽的原厂标本 [`07_voxtral_mini_3b_2507_config.json`](../assets/configs/specimens/07_voxtral_mini_3b_2507_config.json) 与 [`18_voxtral_mini_4b_realtime_2602_config.json`](../assets/configs/specimens/18_voxtral_mini_4b_realtime_2602_config.json)，生动展示了“**离线长窗音频代理**”与“**无限时长严格因果实时流**”在架构配置上的本质分水岭。

先把两份标本的真实关键字段并排对账：

| 关键配置字段 | 标本 `#07`：`Voxtral-Mini-3B-2507`（离线代理） | 标本 `#18`：`Voxtral-Mini-4B-Realtime-2602`（实时流） | 架构演化物理含义 |
| :--- | :--- | :--- | :--- |
| **整机总参量级** | **`~4.7B`**（`3B` LM + `~640M` 编码器 + 大词表） | **`~4.4B`**（`~3.4B` 26L LM + `~970M` 32L 因果编码器） | 不宜只看名字里的 `3B`/`4B` 漏算编码器权重 |
| **编码器注意力与窗长** | `voxtral_encoder`：`32L, 20H, head_dim=64`，`max_source_positions=1500`（非因果 30 s 块） | `voxtral_realtime_encoder`：`32L, 32H, head_dim=64`，**`sliding_window: 750`**（严格因果 `15 s`） | 弃非因果 Whisper，编码器升级为严格因果滚动滑窗 |
| **降采样与帧率** | `50 Hz → 4×` GELU MLP → **`12.5 Hz`** | `downsample_factor: 4`，`audio_length_per_tok: 8` → **`12.5 Hz`**（`80 ms/tok`） | 同享 `12.5 Hz` 黄金帧率，但步进由分块改为严格因果逐帧 |
| **语言主干与滚动滑窗** | `30L, d=3072, 32Q/8KV, intermediate=8192`，`sliding_window: null`，`rope_theta=1e8` | `26L, d=3072, 32Q/8KV, intermediate=9216`，**`sliding_window: 8192`**，`rope_theta=1e6` | LM 侧亦锁定 `8,192` 步滚动 KV，显存恒定支持无限时长流 |
| **专属控制与延迟字段** | `audio_token_id: 24`，`vocab_size: 131072`（全网最简 `1,361 B` 配置） | **`default_num_delay_tokens: 6`**，`tie_word_embeddings: true` | 实时版内置离散延迟步数控制（默认 `6 × 80 = 480 ms`） |

用两条 10 秒心算式即可把两代标本的物理界限算到毫厘不差：

$$
N_{\mathrm{vox}}^{\mathrm{40m}} = 40 \times 60\ \mathrm{s} \times 12.5\ \mathrm{Hz} = 30{,}000\ \mathrm{tok} < 32{,}768, \qquad D_{\mathrm{delay}} = \tau_{\mathrm{delay}} \cdot \frac{1{,}000}{f_r} = 6 \times 80\ \mathrm{ms} = 480\ \mathrm{ms} \tag{25-7}
$$

其中，$N_{\mathrm{vox}}^{\mathrm{40m}}$ 为 `40 min` 连续录音在 `12.5 Hz` 下产生的音频 Token 数，$D_{\mathrm{delay}}$ 为实时版 `Voxtral-Mini-4B-Realtime` 的默认声学前瞻延迟，$\tau_{\mathrm{delay}} = 6$ 读取自标本 `#18` 的 `default_num_delay_tokens`，$f_r = 12.5\ \mathrm{Hz}$（对应 `80 ms/tok`）。离线版 `30,000` Token 恰好稳稳装进 `32K` 常规上下文窗口（且主干本身支持 `128K`），这使得 `Voxtral Mini 3B` 与 `Small 24B` 能够直接跳过独立 ASR 管道，一口气听完 `40` 分钟会议录音并原生输出结构化 JSON 函数调用。

更具系统工程价值的是实时版 `Voxtral-Mini-4B-Realtime` 的**恒定显存滚动滑窗上界**。在编码器端它锁定 `sliding_window = 750` 帧（`50 Hz` 下覆盖 `15 s` 严格因果历史），在 `26` 层语言主干端（`8` 个 KV 头、`head_dim = 128`）锁定 `sliding_window = 8192`（`12.5 Hz` 下约 `10.9 min` 滚动声学记忆）。代入 BF16（`2 B`）即可精确算出单路无限时长音频流的语言主干 KV 显存封顶值：

$$
\mathrm{VRAM}_{\mathrm{KV}}^{\mathrm{vox\text{-}rt}} = 2 \times 26 \times 8 \times 128 \times 2\ \mathrm{B} \times 8{,}192 = 872{,}415{,}232\ \mathrm{B} = 832\ \mathrm{MiB} \tag{25-8}
$$

其中，$\mathrm{VRAM}_{\mathrm{KV}}^{\mathrm{vox\text{-}rt}}$ 为 `Voxtral-Mini-4B-Realtime` 语言主干满窗 `8,192` 步在 BF16 下的精确 KV 显存封顶值，因子 `2` 对应键和值两份张量，`26` 为 `num_hidden_layers`，`8` 为 `num_key_value_heads`，`128` 为 `head_dim`（单 Token 恰好占用 `104 KiB`）。即便会议连续进行 8 小时不停歇，单路主干 KV 显存也会稳稳锁死在 `832 MiB` 不再膨胀，同时支持推理期动态调节 $\tau_{\mathrm{delay}}$ 在 `240 ms / 480 ms / 960 ms` 之间无缝权衡延迟与精度！两代的共同失效边界在于专注理解、转写与函数调用代理，**无内置发声 Talker**，语音播报需外接流式 TTS。

下表对 §25.7 三套专注理解与工具调用的纯理解开源生态方案做横向落位总结：

| 对比维度 | `DeSTA2.5-Audio` | `Ultravox` | `Voxtral Mini 3B` / `4B-Realtime` |
| :--- | :--- | :--- | :--- |
| **核心工程定位** | 零人工语音指令集防文本遗忘对齐 | 极简透明开源脚手架与二次定制基线 | `40 min` 会议代理+JSON 调用 / 无限因果实时流 |
| **防遗忘或流式核心机制** | 冻结底座自生成回答分布（`-3.57%`） | Whisper + 栈式降采样投影器直连 | 离线 `128K` 长窗 / 实时 `750` 帧+`8192` 双滑窗 |
| **典型上下文与帧率** | `30 s` Whisper 窗对齐 | `30 s` Whisper 窗（按堆叠倍率压缩） | **`12.5 Hz`**（离线 `40 min`，实时无限流恒定 `832 MiB` KV） |
| **许可与发声边界** | Apache-2.0；无内置 Talker | MIT；无内置 Talker | Apache-2.0（仅 `Voxtral-4B-TTS` 为 NC）；无内置 Talker |

---

<a name="sec-25-8"></a>

## 25.8 全卷十五强横向终极 12 字段参数大表与六大工程场景选型决策树

把第 13 章（双脑稀疏专家与前沿旗舰）与第 14 章（端侧轻量、防遗忘与单流演进）合璧，我们就凑齐了现代全模态理解主干的完整“十五强图谱”。为了确保桌面端与印刷版均无横向表格溢出，我们将完整的 **12 项核心架构与工程字段** 拆为严格一一对应的 **总账 A（结构与能力 6 字段）** 与 **总账 B（训练、实坑、许可与边界 6 字段）** 两张对接大表。

<a name="sec-25-8-1"></a>

### 25.8.1 全卷十五强 12 字段参数大表 A：规模、前端、主干、上下文、防语音税与发声工具

| 编号与旗舰家族 | ① 总参 / 激活参 | ② 音频编码器与有效帧率 | ③ 主干结构与位置编码 | ④ 上下文窗与原生模态 | ⑤ 防语音税隔离机制 | ⑥ 内置发声与原生工具 |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **01 · `Qwen3 / 3.5 / 3.8-Omni`** | `30B/3.3B`（3）；`3.8` 跨源底座 `125B/6B` | `AuT 8× (12.5 Hz)` → `16× (6.25 Hz)` + `Spatial AuT` | 稀疏 MoE + `3:1` GDN；交错 3D TMRoPE `[24,20,20]` | `64K → 256K → 1M`；音/视/图/文全模态 | 双脑解耦 + `accept_hidden_layer=24` `detach()` + 文本回放 | 内置因果 `Code2Wav`（`24→48 kHz`）+ 工具调用 |
| **02 · `Audio Flamingo 3 / Next`** | `~8B` 稠密 | `AF-Whisper (50 Hz)` → `stride=2` (`25 Hz`) + MLP | `Qwen2.5-7B` (`28L, 28Q/4KV`)；1D RoPE `1e6` | `32K`（`10 min`）→ SP `30 min`；纯音+文 | 五阶段课程渐进解冻 + 独立 `think/` LoRA | 纯理解（无 Talker）；按需 `<think>` 慢思考 |
| **03 · `Step-Audio 2 / R1.5`** | `~8B`（mini）/ `~33B`（R1.5） | 冻结 `25 Hz` 连续编码器 → `2×` 适配器 (`12.5 Hz`) | `Qwen2.5-7B / 32B` 扩 `+6,656` 音频输出词表 | `16K`（mini）；纯音+文 | 冻编码器 + S2 `1:1`（`128B` 文+`128B` 音）+ Rubric RLHF | 内置离散流 + Flow Matching；原生 Web/Audio Search |
| **04 · `MiMo-Audio-7B`** | `~8.2B` 稠密（含 `1.2B` Tokenizer） | `25 Hz × 8-RVQ` → `6L` Patch Enc `32:1` (**`6.25 Hz`**) | `MiMo-7B` (`36L, d=4096, 32Q/8KV`)；RoPE `6.4e5` | 位置窗 `8,192`；纯音+文 | PT-S1 理解优先（仅算文本损失）→ PT-S2 亿小时联训 | `16L` Patch Dec 延迟展开还原；涌现 Audio ICL |
| **05 · `Kimi-Audio-7B`** | `~7B+` 稠密（含双前端） | 连续 Whisper `4×` + 离散 `GLM-4-Voice VQ` 同帧相加 (`12.5 Hz`) | `Qwen2.5-7B` 共享 `L0–L21` + `6L` 并行双头 (`delay=6`) | `8,192`；纯音+文 | 共享底层后分叉独立 Text/Audio 头避免词表竞争 | Chunk-wise Flow Matching（`~300 ms` 块流式） |
| **06 · `LongCat-Flash-Omni`** | **`560B / 27B`** 稀疏 MoE | 高效音视感知编码器 | `LongCat-Flash ScMoE`（含零计算专家） | 音/视/图/文全模态 | 六阶段渐进多模态课程 + 零计算专家分流 | 内置实时语音生成与多模态交互 |
| **07 · `Ming-Omni / Flash`** | `16.8B/2.8B` 或 `100B/6.1B` | Whisper 风格 (`~25 Hz`)；`MingTok-Audio` `50 Hz` | `Ling-lite` / `Ling-Flash-2.0` + 分模态专属路由器 | `24K`；音/视/图/文全模态 | **分模态专属 MoE 路由** + Stage 2 冻主干并训生成头 | 外挂 BPE 语音头 + DiT 图像头 |
| **08 · `ZONOS3-Small`** | `61B / 3.9B` Latent MoE | `16L` 上下文压缩编码器 (`2×` 参考 / `8×` 理解) | `48L`（`36L` GDN + `12L` Global Attn）+ `640d` 潜路由 | 长音频多任务；纯音+文 | `35%` 文本混训 + Latent MoE 专家分工 | `ZAC 1`（`15 fps / 10 cb / 44.1 kHz`）+ 工具调用 |
| **09 · `MiniCPM-o 4.5`** | `~9B` 稠密（`Qwen3-8B` 底座） | `Whisper-medium` `5×` 池化 (**`10 Hz`**) + `SigLIP2` | `36L, d=4096, 32Q/8KV` + **`1 Hz` TDM `<unit>`** | `40,960`；音/视/图/文全双工 | 文本桥接解耦（`use_llm_hidden_state: false`） | `CosyVoice2` 流式发声（`120 ms` 前瞻）+ 主动打断 |
| **10 · `Phi-4-Multimodal`** | **`5.6B`**（`3.8B` 冻结 + `MoLoRA`） | `3-Conv (8×)` + `24L` **严格因果 Conformer** (`12.5 Hz`) | 冻结 `Phi-4-Mini` (`32L, d=3072`)；`LongRoPE 0.75` | `131,072`；音/图/文 | **物理冻结主干 + 模态专属 `MoLoRA`（严格 `0%` 退化）** | 纯理解（无 Talker）；强多任务与指令遵循 |
| **11 · `Gemma 3n / 4 Audio`** | `E2B / E4B`（G4 含 `12B`） | 精简 USM：`6.25 tok/s`（3n） / `25 tok/s`（4） | **`MatFormer` 嵌套子网 + `PLE` 卸载 CPU 内存** | 端侧多模态；音/图/文 | 端侧多任务联合与嵌套子网隔离 | 纯理解（无 Talker）；手机端极轻常驻 |
| **12 · `LFM2.5 → LFM3-Audio-2B`** | `1.5B → ~2B` 混合主干 | 全因果 LFM 滑窗短卷积编码器 (`12.5 Hz`) | 液态混合卷积+局部注意力主干（`6:12` 交错） | 端侧实时流；纯音+文 | 语义首层高权（`factor=100`）与联合微调 | `LiquidCodec`（`12` 码本、`3` 步并行、`50 ms` TTFT） |
| **13 · `Baichuan-Omni-1.5 / MOSS / GLM-4-Voice`** | `~7B–9B` 稠密单流 | `8-RVQ 12.5 Hz` / 原生语音码 / `12.5 Hz` 监督单码本 | `Qwen2.5-7B`（Baichuan）/ 模态分裂层 / `GLM-4-9B` | `64K`（Baichuan）/ 单流对话 | 五步渐进解锁 / 模态分裂层 / 监督 VQ 语义对齐 | 单流交错（`13:26`）或独立 `Audio Head` + FM |
| **14 · `LLaMA-Omni 1/2` 与 `VITA-1.5`** | `~7B–8B` 稠密 | Whisper（LLaMA-Omni） / `~350M` 编码器（VITA-1.5） | `LLaMA-3.1-8B` / `Qwen2.5-7B` + 免唤醒状态词 | 常规对话窗；音 / 音视 | VITA 冻 LLM 训解码器；**LLaMA-Omni 为无隔离反面教材** | `R:W=3:10` 半双工流式 / `~1.5 s` 端到端发声 |
| **15 · `DeSTA2.5 / Ultravox / Voxtral`** | `~4.4B–8B`（Voxtral Small `24B`） | Whisper / `32L` 因果滑窗 (`750` 帧 → `12.5 Hz`) | Llama/Mistral 主干；Voxtral-RT 滚动 `8,192` 滑窗 | `128K`（`40 min`）/ 无限因果流 | `DeSTA2.5` 自生成分布（`-3.57%`）；Voxtral 长窗对齐 | 纯理解与原生语音 JSON Function Calling（无 Talker） |

<a name="sec-25-8-2"></a>

### 25.8.2 全卷十五强 12 字段参数大表 B：训练配方、公开基准、显存落位、标本实坑、许可与边界

![图 14-11 全模态理解主干十五强在参数规模、帧率与硬件档位上的全景分布](../figures/fig24_ch04_omni_model_landscape.png)

*图 14-11 将全卷十五大主流全模态理解家族映射至统一的工程坐标系中，串联上方总账 A 的结构特征与下方总账 B 的训练成本、实测硬件门槛与合规边界。*

| 编号与旗舰家族 | ⑦ 训练核心阶段与语料量级 | ⑧ 代表公开口径指标（严分口径） | ⑨ 实测部署硬件与显存落位 | ⑩ 随仓真实标本与关键排雷点 | ⑪ 开源许可与合规属性 | ⑫ 一句话可证伪失效边界 |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **01 · `Qwen3 / 3.5 / 3.8-Omni`** | `AuT 20M→40M h`；`2.5` S2 `~1.2T`；`3` `2T`+GSPO；`3.8` 多师蒸馏 | `3` 纯音 `C=1` `234 ms`；`3.8` `RTF 0.1538` | `3` BF16 `>70 GiB`；`W4A16` 约 `19.5 GiB`（`sm_80`） | `#01/#02`：`head_dim=128` 解耦；占位符更名防变聋 | `2.5/3`: **Apache-2.0**；`3.8`: 闭源 API | 高并发 `C=4/6` 延迟升至 `728/1,172 ms`；单卡 BF16 须卸 Talker |
| **02 · `Audio Flamingo 3 / Next`** | 五阶段课程：`AudioSkills-XL ~10M` + `LongAudio-XL` + SP | `AF-Next`: MMAU `75.76%` / MMAR `63.0%` / Pro `58.7%` | 单卡 `24 GiB`（BF16）；30 min 训练须多卡 SP | `#10`：**`use_cache: false`** + `float32` 必覆写 | **`NVIDIA OneWay NC`** `[非商限制]` | 无内置发声；不覆写 `use_cache` 推理骤慢 `5–10×` |
| **03 · `Step-Audio 2 / R1.5`** | `1.356T` 三阶段（S1 `100B`→S2 `256B`→S3 `>8M h`）+ Rubric RLHF | `R1.5`: MMAU `77.9%` / MMSU `79.03%` / BBA `98.3%` | `mini` 单卡 `24 GiB` 可跑；`R1.5` 权重闭源 | `#13`：`vocab=158,720`（`+6,656`），窗限 `16K` | `v2-mini`: **Apache-2.0**；`R1.5`: 闭源 | 冻编码器限制极端新声域底层适配；`mini` 窗长受限 |
| **04 · `MiMo-Audio-7B`** | `10M h` Tokenizer；**`>1 亿小时`** 两阶段预训 + `<think>` | MMAU `74.90%`；零微调 Few-Shot Audio ICL | 单卡 `24–40 GiB` 可跑（BF16） | `#15`：`max_pos=8192` vs Tokenizer 标 `131,072` | **MIT** | `160 ms` Patch 粗粒度对超短脉冲计数受限；原生窗短 |
| **05 · `Kimi-Audio-7B`** | **`>1,300 万小时`** 音文预训 + SFT + 独立 Detokenizer | 通用语音理解、副语言与流式语音对话均衡 | 单卡 `24 GiB` 可跑（双前端略增显存） | `#14`：**顶层缺失 `model_type`**，必传远程代码开关 | **MIT**（依 README 声明；衍生 Apache-2.0） | 纯音频无视觉；双前端增推理开销；原生窗 `8,192` |
| **06 · `LongCat-Flash-Omni`** | 六阶段渐进多模态课程（超参明细公开资料未全披露） | OmniBench `61.38%` / WorldSense `60.89%` / Video-MME `78.2%` | 多卡集群（BF16 `>1.1 TiB`，Q4 仍须 `8×80 GiB` EP） | 官方仓库权重卡片已核验（超大参数未入轻量标本包） | **MIT** | `560B` 静态权重集群门槛极高，单卡/双卡无法承载 |
| **07 · `Ming-Omni / Flash`** | S1 `8K→24K` + `D-GRPO/U-DPO` → S2 冻主干并训生成 | `MingTok`: Seed-EN PESQ `4.04` / SIM `0.96` / STOI `0.98` | `lite` `1–2` 卡可跑；`Flash 100B` 须多卡或重度量化 | 分模态门控参数隔离；接入 `vLLM-Omni / SGLang` | **MIT / Apache-2.0**（`MingTok`） | `24K` 原生窗逊于百万长窗；`100B` 总参部署门槛高 |
| **08 · `ZONOS3-Small`** | **`269k` 步 × `12M` tok（`~3.23T`）** Muon+AdamW WSD | 全宽带 `44.1 kHz` 生成与多语理解（`100+` 主语） | 多卡（`61B` 总参），端侧走同族 Mini | `Zyphra/ZONOS3-Small` 开源超参卡 | **Apache-2.0** | `61B` 静态权重难进消费卡；单卡实测延迟未单列 |
| **09 · `MiniCPM-o 4.5`** | 单模态对齐 → Omni 预训 → `<unit>` 全双工 SFT → RL | WorldSense `55.7` / Daily-Omni `80.2` | 单卡 `24 GiB` BF16 或 `12–16 GiB` 量化 / `llama.cpp` | `#05`：`audio_pool_step=5`、`s3_stream_prelook_size=3` | **Apache-2.0**（`v5.5` 为闭源 API） | `listen_prob_scale` 对外放底噪敏感，需按场景标定 |
| **10 · `Phi-4-Multimodal`** | **S1 `2M h` 仅训 Enc+Proj（不动 LoRA）→ S2 `100M` 训 Proj+LoRA** | 纯文本严格 `0%` 退化；强 8 语 ASR 与端侧多任务 | 单卡 `12–16 GiB` BF16 或量化至 `6–8 GiB` | `#06`：`causal=true, left_chunk=18`、`alpha/r=2.0` | **MIT** | 无内置发声；极端复杂长视频推理受 LoRA 秩上限约束 |
| **11 · `Gemma 3n / 4 Audio`** | 多模态联合训练 + `MatFormer` 嵌套子网联合优化 | 手机端本地离线语音/多模态理解与热节流稳态 | **手机端 `2–3 GiB` GPU/NPU**（`PLE` 留 CPU RAM） | `Gemma 3n` 门控拒匿名；**`G4` 仅 `E2B/E4B/12B` 含音** | `3n`: Gemma ToU；`4`: **Apache-2.0** | `6.25 tok/s` 粗帧率对细粒度声学瞬态弱于 `25 Hz` 档 |
| **12 · `LFM2.5 → LFM3-Audio-2B`** | 液态混合底座 + 全因果声学编码与 `LiquidCodec` 联训 | `LFM3`: **TTFT `~50 ms`**；M4 Max 单核 **`87×` 实时** | **笔记本单核 CPU / 手机端 `<3 GiB`**（GGUF/MLX） | `LFM2.5` 仓已明指升级 `LFM3-Audio-2B` | **`LFM Open v1.0`**（年营收限额条件商用） | `2B` 级轻量主干深层逻辑与长程世界知识受限于体量 |
| **13 · `Baichuan-Omni-1.5 / MOSS / GLM-4-Voice`** | 五步渐进解锁 / 无文本引导单流 / ASR 监督单码本交错 | 工业单流语音对话与监督单码本复用的奠基基线 | 单卡 `24 GiB`（`7B–9B` BF16） | `Baichuan-1.5` 实查主干为 **`Qwen2.5-7B`** | **Apache-2.0** | 离散输入存纹理量化天花板；无文本引导弱于显式思考 |
| **14 · `LLaMA-Omni 1/2` 与 `VITA-1.5`** | `200K` 合成对话（`4` 卡 `<3` 天） / `14,000 h` 轻量三阶段 | **VoiceBench**: LLaMA-Omni IFEval `-54.66 pp` / Adv `-86.73 pp` | 单卡 `16–24 GiB` | 明确归类 `LLaMA-Omni 2` 为半双工 `R:W=3:10` | LLaMA-Omni: Apache-2.0；**VITA: 非商研究** `[非商限制]` | LLaMA-Omni 文本退化剧烈；VITA-1.5 端到端延迟约 `1.5 s` |
| **15 · `DeSTA2.5 / Ultravox / Voxtral`** | 自生成分布对齐 / 栈式投影微调 / 长窗+原生函数调用 | `DeSTA2.5`: Speech-IFEval **`-3.57%`**；`Voxtral` 吞 `40 min` | 单卡 `12–16 GiB`（`~4.4–4.7B`）；Realtime 恒定 KV | `#07/#18`：离线 `4.7B` 30 s 块 vs 实时 `4.4B` `750` 帧滑窗 | **Apache-2.0** / **MIT**（Ultravox） | 均不含内置发声 Talker；Voxtral-4B-TTS 另带非商限制 |

<a name="sec-25-8-3"></a>

### 25.8.3 六大纯工程场景选型决策树（附首选、备选与一票淘汰失效警告）

面对真实立项评审，跳过所有营销榜单，直接按以下六大刚性硬件与业务场景对号入座：

```text
场景 1 · 手机 / 轻薄本端侧常驻（设备可用显存 < 4 GiB）
 ├── 首选：Gemma 4 Audio (E2B / E4B, Apache-2.0) —— USM + MatFormer 热节流 + PLE 卸载压入 2–3 GiB
 ├── 备选（需内置极速发声）：LFM3-Audio-2B —— 50 ms TTFT + M4 单核 87× 实时（须核对 LFM 年营收许可）
 └── 失效警告：严防误选 Gemma 4 非音频变体；2B 级主干勿直接承接高复杂度金融/法律多跳推理。

场景 2 · 单卡 24–80 GiB 私有化综合部署（要求纯文本绝对零退化或均衡全能）
 ├── 纯文本 0% 退化硬红线：Phi-4-Multimodal (MIT, 5.6B) —— 冻结主干 + 因果 Conformer + MoLoRA
 ├── 24 GiB 边看边听边说全双工：MiniCPM-o 4.5 (Apache-2.0) —— 10 Hz + 1 Hz TDM，标定 listen_prob_scale
 ├── 80 GiB (A800 sm_80) 双脑全能旗舰：Qwen3-Omni-30B-A3B —— 理解任务必开 disable_talker() 或 W4A16 Marlin
 └── 失效警告：A800 sm_80 勿强启原生 FP8；切勿拿未做隔离的小样本微调原型直接替换生产文本底座。

场景 3 · 多卡高吞吐并发服务（云端大集群，追求世界知识上限与低单 Token 算力）
 ├── 开源超大稀疏旗舰：LongCat-Flash-Omni (560B/27B, MIT) 或 Ming-Flash-Omni (100B/6.1B) 配 EP 并行
 ├── 开源混合线性长流：ZONOS3-Small (61B/3.9B, 3:1 GDN + Latent MoE)
 └── 失效警告：勿用单步激活参误判显存预算——静态总参决定买卡下限，且多路高并发必隔离 Encode 与 Decode 池。

场景 4 · 极低延迟实时交互（目标首声延迟 < 300–500 ms，无限时长流式监听）
 ├── 开源双脑流式发声：Qwen3-Omni (纯音 C=1 234 ms) 或 LFM3-Audio-2B (50 ms TTFT)
 ├── 开源无限流式代理 + 外接流式 TTS：Voxtral-Mini-4B-Realtime (750 帧因果滑窗，240/480 ms 可调)
 ├── 免运维商业基准：gpt-realtime-2.1 / Gemini 4 Live (0.39 s，须评估音频出境合规与多轮复利成本)
 └── 失效警告：勿将 LLaMA-Omni 2 (半双工 R:W=3:10) 或 VITA-1.5 (~1.5 s) 误当低延迟全双工上线。

场景 5 · 强中文副语言、方言感知与语音搜索/风格迁移
 ├── 综合中文双脑与方言：Qwen3-Omni / Qwen3.5-Omni（40M h AuT + 多中文方言）
 ├── 中文语音对话与原生搜索工具：Step-Audio-2-mini (Apache-2.0) 或 Kimi-Audio-7B (双路连续+离散相加)
 ├── 零微调音频风格上下文学习：MiMo-Audio-7B (MIT，亿小时预训涌现 Audio ICL)
 └── 失效警告：加载 Kimi-Audio 必开 trust_remote_code；MiMo-Audio 超过 8,192 步须防位置编码溢出。

场景 6 · 长音频理解（> 10 min 会议、课程、播客问答与事件溯源）
 ├── 开源 40 min 会议代理 + 原生 JSON 函数调用：Voxtral Mini 3B / Small 24B (Apache-2.0, 12.5 Hz)
 ├── 开源 10–30 min 声景与音乐深度慢思考：Audio Flamingo 3 / AF-Next（注意 NC 许可并覆写 use_cache=True）
 ├── 开源小时级原生容纳：Qwen3.5-Omni (6.25 Hz AuT + 256K 窗 >10 h) 或闭源 Gemini 1.5/2.5 (9.5 h)
 └── 失效警告：切勿把“上下文窗装得下”等同于“秒级定位准确”——小时级精确秒级定位仍需结合第 15 章工具回听与检索锚定。
```

拆解完全部十五大主流全模态大脑的“硬件骨架”之后，一个更深层、也更令人意外的问题马上浮出水面：即便给最强的多模态模型打开 `<think>` 慢思考链，为什么草稿写得越长，模型反而越容易“听而不闻”产生倒置缩放？面对长达一小时的真实播客，该如何用按需高帧率回听工具与分层记忆引擎打破秒级定位僵局？接下来的第 15 章将从“静态架构解剖”转向“动态声学推理与长程记忆”。

---

<a name="sec-25-9"></a>

## 25.9 本章配套思考与实践题

> 下方题干覆盖端侧时分复用算账、隔离式 LoRA 缩放原理、两代 Voxtral 配置对拍、语音税归因以及六大场景综合选型。完整分步参考解答对应 Vol.7 独立习题卷 `ex14`。

- <a id="q-e14-01"></a>**`E14-01`（`MiniCPM-o 4.5` TDM 预算与前瞻核查）**：查阅仓内标本 [`05_minicpm_o_4_5_config.json`](../assets/configs/specimens/05_minicpm_o_4_5_config.json)，结合 `audio_pool_step`、`query_num`、`max_position_embeddings` 与 `s3_stream_prelook_size`，计算：① 音频压缩后的帧率与 `1 Hz` 时分切片的单秒总 Token 数；② 原生上下文窗最多连续承载多少分钟音视频流；③ 说明为何不能将其发声模块称作“零前瞻严格因果流式”。
- <a id="q-e14-02"></a>**`E14-02`（`Phi-4-Multimodal` 两阶段防污染与 LoRA 步长辨析）**：查阅 [`06_phi4_multimodal_config.json`](../assets/configs/specimens/06_phi4_multimodal_config.json)，对比 `speech_lora`（`r=320, lora_alpha=640`）与第 13 章 `Audio Flamingo 3` `think/` LoRA（`r=64, lora_alpha=16`）的缩放因子 $\alpha/r$ 差异；并解释为何 `Phi-4` 在 Stage 1 必须冻结文本主干且不动 $\text{LoRA}_A$，直到 Stage 2 才反过来冻结音频编码器并训练 $\text{LoRA}_A$。
- <a id="q-e14-03"></a>**`E14-03`（`Voxtral` 离线与实时双标本精确对拍）**：并排核对 [`07_voxtral_mini_3b_2507_config.json`](../assets/configs/specimens/07_voxtral_mini_3b_2507_config.json) 与 [`18_voxtral_mini_4b_realtime_2602_config.json`](../assets/configs/specimens/18_voxtral_mini_4b_realtime_2602_config.json)，计算：① 离线版用 `32K` 窗口最多装入多少分钟音频；② 实时版在编码器端 `sliding_window=750` 与语言主干端 `sliding_window=8192` 各自对应的物理历史时长（秒）以及 BF16 下主干满窗 KV 显存上界（`MiB`）；③ 若需将实时延迟从默认 `480 ms` 压至 `240 ms`，`num_delay_tokens` 应设为多少。
- <a id="q-e14-04"></a>**`E14-04`（三条防语音税路线的代价与边界对照）**：面对同一个已经精调好的企业内部代码与法务文本底座，对比三种接入语音能力的方案——① 直接用 `200K` 语音问答对全参微调（参照 `LLaMA-Omni`）；② 冻结底座并挂模态专属 `MoLoRA`（参照 `Phi-4-Multimodal`）；③ 用冻结底座自生成分布做跨模态对齐（参照 `DeSTA2.5-Audio`）。从纯文本遗忘率、标注成本、显存与跨模态推理上限四个维度给出定量或定性权衡结论。
- <a id="q-e14-05"></a>**`E14-05`（手机端侧 `2–3 GiB` 内存架构拆账）**：某移动终端团队希望在仅有 `3 GiB` 可用 NPU 显存、但配有 `12 GiB` 主机 RAM 的手机上部署离线语音理解模型。解释 `Gemma 3n / 4` 的 USM `6.25 tok/s`、`MatFormer` 与 `PLE` 三项技术分别针对哪一处硬件瓶颈，并说明为何在连续运行 `15 min` 触发机身热节流时 `MatFormer` 优于多份独立静态权重方案。
- <a id="q-e14-06"></a>**`E14-06`（全卷十五强综合架构选型实战）**：请为以下三类真实项目分别从 §25.8 大表中给出首选开源架构、必配工程护栏及许可合规核查项：① 金融合规客服质检，要求单卡 `24 GiB` 私有化部署、每日听写并结构化抽取 `35 min` 电话录音里的违规条款 JSON，且零商业许可风险；② 跨国硬件团队开发便携智能翻译耳机，要求本地端侧 `< 3 GiB` 显存且首包延迟 `< 100 ms`；③ 汽车座舱单卡多模态助手，要求同时看懂舱内画面、听懂方言情绪并支持随时插话打断。

---

## 延伸阅读与核心文献

1. **端侧时分全双工与手机轻量常驻**：OpenBMB Team (2026), *MiniCPM-o 4.5: Towards Real-Time Full-Duplex Omni-Modal Interaction* (`arXiv:2604.27393`); Google DeepMind (2026), *Gemma 4 Technical Report* (`arXiv:2607.02770`); Liquid AI (2025), *LFM2 Technical Report* (`arXiv:2511.23404`) & `LiquidAI/LFM3-Audio-2B` Model Card.
2. **物理隔离防遗忘与自生成对齐**：Microsoft et al. (2025), *Phi-4-Mini Technical Report: Compact yet Powerful Multimodal Language Models via Mixture-of-LoRAs* (`arXiv:2503.01743`); Lu, K. et al. (2025), *DeSTA2.5-Audio: Toward General-Purpose Large Audio Language Model with Self-Generated Cross-Modal Alignment* (`arXiv:2507.02768`); Fixie.ai Ultravox (`fixie-ai/ultravox`).
3. **单流原生演进与监督语义码本**：Baichuan Inc. (2025), *Baichuan-Omni-1.5* (`baichuan-inc/Baichuan-Omni-1.5`); OpenMOSS Team (2025), *MOSS-Speech: Towards True Speech-to-Speech Models Without Text Guidance* (`arXiv:2510.00499`); Zeng, A. et al. (2024), *GLM-4-Voice: Towards Intelligent and Human-Like End-to-End Spoken Chatbot* (`arXiv:2412.02612`).
4. **半双工流式读写、免唤醒交互与语音税基准**：Fang, Q. et al. (2024), *LLaMA-Omni* (`arXiv:2409.06666`); Fang, Q. et al. (2025), *LLaMA-Omni2* (`arXiv:2505.02625`); Fu, C. et al. (2024), *VITA* (`arXiv:2408.05211`); Fu, C. et al. (2025), *VITA-1.5* (`arXiv:2501.01957`); Chen, Y. et al. (2024), *VoiceBench: Benchmarking LLM-Based Voice Assistants* (`arXiv:2410.17196`); VERA Team (2025), *Voice Evaluation of Reasoning Ability* (`arXiv:2509.26542`).
5. **长窗音频代理与严格因果滑窗实时流**：Mistral AI (2025), *Voxtral* (`arXiv:2507.13264`); Mistral AI (2026), *Voxtral Realtime* (`arXiv:2602.11298`).
