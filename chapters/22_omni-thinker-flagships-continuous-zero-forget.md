# 第 22 章 · 全模态 Thinker 旗舰演化链（一）：早期 LALM 与连续编码器零遗忘破局

🌐 **简体中文** ｜ [English](../chapters_en/22_omni-thinker-flagships-continuous-zero-forget.md)

> **阅读耗时预估**：完整精读并核对 7 份真实配置文件约 **65～75 分钟**；已掌握第 12 章核心机制并急需选型的架构师，可直接跳过 §22.1 常规字段解释，先看 §22.1 的三类配置实坑，再沿 §22.2–§22.8 的“3 秒骨架锚定卡”在 **30 分钟**内定位双脑稀疏专家与高倍压帧旗舰的工程边界。
>
> **双人群分流导航（`Skip-to-Delta`）**：
>
> - *准备落地私有化部署的算法与系统工程师*：先精读 §22.1《黄金七字段实战卡》，把 `hidden_size` 与 `head_dim` 解耦、占位符更名及 `use_cache: false` 三类隐蔽故障排清，再按业务需求查阅 §22.2（Qwen 四代双脑 MoE）与 §22.7（LongCat / Ming 百亿稀疏路由）。
> - *熟悉文本大模型与语音识别、想看清前沿全模态路线的读者*：重点抓住 §22.2 的首席 6 步全展作为参照标尺，随后只盯住 §22.3–§22.8 每一家族相较上一代动手术的那一根核心差异骨头（如 30 分钟长窗课程、冻结连续加搜索工具、32:1 离散折叠、双路逐帧相加与分模态路由）。
>
> **前置衔接与实操入口**：上一章拆解了全模态主干的六大底层零件（多帧率前端、词表拼接、交错掩码、三维位置编码、稀疏路由与混合线性注意力）。但在真实工程中，没有任何单一模型能在显存门槛、零语音税、超长上下文与毫秒级响应四个维度同时拿满。本章聚焦**双脑稀疏专家、长窗理解、冻结连续加工具调用、高倍离散折叠与百亿级稀疏路由**等前沿旗舰，配套核验仓内 7 份原厂配置文件——[`01_qwen3_omni_config.json`](../assets/configs/specimens/01_qwen3_omni_config.json)、[`02_qwen2_5_omni_config.json`](../assets/configs/specimens/02_qwen2_5_omni_config.json)、[`10_audio_flamingo_3_config.json`](../assets/configs/specimens/10_audio_flamingo_3_config.json)、[`13_step_audio_2_mini_config.json`](../assets/configs/specimens/13_step_audio_2_mini_config.json)、[`14_kimi_audio_7b_config.json`](../assets/configs/specimens/14_kimi_audio_7b_config.json)、[`15_mimo_audio_7b_config.json`](../assets/configs/specimens/15_mimo_audio_7b_config.json) 与 [`15_mimo_audio_7b_tokenizer_config.json`](../assets/configs/specimens/15_mimo_audio_7b_tokenizer_config.json)。下一章将切入端侧轻量、物理隔离防遗忘与单流原生演进，并汇总全卷 15 强 12 字段参数大表与六大工程场景选型树。

在真正动手部署一款全模态开源权重之前，很多团队会把大量时间耗在通读技术报告的宣传摘要上，却忽略了仓库根目录里那份只有几千字节的 `config.json`。可现实中的生产事故往往恰恰爆发在配置文件里：把 `Qwen2.5-Omni` 的音频占位符 `<|AUDIO|>` 直接拿去请求 `Qwen3-Omni`（期望 `<|audio_pad|>`），推理服务零报错照常运行，模型却因为未能把声学特征写进占位槽而瞬间彻底变聋；又或者拉起 `Audio Flamingo 3` 后忘记覆盖配置文件中残留的 `use_cache: false`，结果单条长句解码无声无息变慢了 5 到 10 倍。

因此，本章不急于堆砌模型名词，而是先用 3 分钟交给你一把“X 光透视尺”——教会你仅凭一份 Hugging Face `config.json` 里的七个黄金字段，就能在下载数十 GiB 权重之前，独立倒推出模型的真实显存单价、帧率时钟、上下文上限与常见工程实坑。

---

<a name="sec-22-1"></a>

## 22.1 3 分钟看懂 Hugging Face `config.json` 黄金七字段实战卡

拿到任意一款开源全模态模型的 `config.json`，不必被上百行序列化默认值吓住。真正决定模型“装不装得下、跑得快不快、听不听得见”的核心骨架，集中落在下表七个黄金字段之中。

| 编号 | 真实 JSON 字段名 | 一眼看懂的物理含义 | 从字段直接倒推的工程结论 |
| :---: | :--- | :--- | :--- |
| **1** | `hidden_size`（配合 `head_dim`） | 主干残差流宽度 $d_{\mathrm{model}}$（与单头注意力维 $d_k$） | 决定单层权重体量与投影器目标维；**必须同时核查是否显式存在 `head_dim`**，不可默认假设 $d_k = d_{\mathrm{model}} / n_h$ |
| **2** | `num_hidden_layers` | 主干 Transformer（或混合线性层）总层数 $L_{\mathrm{lyr}}$ | 线性决定 KV Cache 总量与串行解码最小延迟下界；双脑架构中 `accept_hidden_layer` 决定哪一层特征送给发声侧 |
| **3** | `num_key_value_heads` | 分组查询注意力（GQA）的 KV 头数 $n_{\mathrm{kv}}$ | 决定长音频上下文的显存生死线；从 MHA（$n_{\mathrm{kv}}=n_q$）压到 GQA（$n_{\mathrm{kv}}=4$）可直接把 KV 显存砍去 $7\times$ 到 $8\times$ |
| **4** | `vocab_size` | 文本（或音文共享）词表总大小 $V$ | 对比标准底座词表即可瞬间识破是否塞入了离散音频输出码本；直接决定 `lm_head` 权重体积与训练期 Logits 显存尖峰 |
| **5** | `audio_token_id`（或 `audio_token_index`） | 序列中音频特征替换占位符的整型 ID | 决定预处理模板与模型前向是否成功对接；**字段名或数值一旦跨代变动，静默错位就会让模型彻底变聋** |
| **6** | `rope_theta`（配合 `rope_scaling`） | 旋转位置编码基数 $\theta_{\mathrm{base}}$ 与多维分配方案 | 决定音频与视频时间轴在不发生相位折返的前提下能撑住几秒还是上百小时 |
| **7** | `use_cache` | 推理自回归阶段是否默认启用 KV Cache | 正常推理必须为 `true`；若训练脚本导出权重时残留 `false`，每生成 1 个新词都会全量重算前文，吞吐暴跌 |

<a name="sec-22-1-1"></a>

### 22.1.1 用两个手算公式把字段翻译成显存与时长

读懂七个字段后，只需套入两条最核心的物理换算式，就能在纸笔上完成部署可行性初审。第一条是全模态主干每个 Token 的 KV Cache 显存单价公式：

$$
\mathrm{VRAM}_{\mathrm{KV}} = 2\, L_{\mathrm{lyr}}\, n_{\mathrm{kv}}\, d_k\, b_{\mathrm{dtype}} \tag{22-1}
$$

其中，$\mathrm{VRAM}_{\mathrm{KV}}$ 为单个多模态 Token 占用的 KV Cache 字节数，因子 `2` 对应键（Key）与值（Value）两份张量，$L_{\mathrm{lyr}}$ 读取自 `num_hidden_layers`，$n_{\mathrm{kv}}$ 读取自 `num_key_value_heads`，$d_k$ 读取自显式 `head_dim`（仅当配置中省略 `head_dim` 时才按 `hidden_size / num_attention_heads` 推导），$b_{\mathrm{dtype}}$ 为单元素字节数（`bfloat16` 与 `float16` 取 `2` 字节，`float32` 取 `4` 字节）。

让我们立刻用真实标本 [`01_qwen3_omni_config.json`](../assets/configs/specimens/01_qwen3_omni_config.json) 做一次 20 秒手算，避开全行业最容易踩中的 **`hidden_size` 与 `head_dim` 解耦陷阱**。翻开该标本的 `thinker_config.text_config`，你会看到四个极具迷惑性的数字：`hidden_size = 2048`、`num_attention_heads = 32`、`num_key_value_heads = 4`、`num_hidden_layers = 48`，但在上方还静静躺着一行 `"head_dim": 128`！如果按传统习惯拿 `2048 / 32 = 64` 去估算单头维度，算出的单 Token KV 显存只有真实值的一半。实际上，Qwen3 MoE 主干在注意力投影层做了显式升维（$32 \times 128 = 4096$），代入式 (22-1) 得到 BF16 下真实单价为：

$$
\mathrm{VRAM}_{\mathrm{KV}}^{\mathrm{Qwen3}} = 2 \times 48 \times 4 \times 128 \times 2\ \mathrm{B} = 98{,}304\ \mathrm{B} = 96\ \mathrm{KiB/tok} \tag{22-2}
$$

其中，左侧 $\mathrm{VRAM}_{\mathrm{KV}}^{\mathrm{Qwen3}}$ 为 `Qwen3-Omni` Thinker 主干单 Token KV 占用，右侧 `98,304 B` 按二进制 `1 KiB = 1,024 B` 精确换算为 `96 KiB`。按这个单价一乘就心里有数：10 分钟（`600 s`）纯音频在 `12.5 Hz` 下产生 `7,500` 个音频 Token，仅占 `7,500 × 96 KiB ≈ 703.1 MiB` 显存，单卡极其轻松；但若同时叠加 `2 fps` 视频且每帧 `256` 视觉 Token，10 分钟视频本身就高达 `307,200` Token，单路 KV 瞬间飙升至 `28.13 GiB`，这就是为何长视频通话必须配合历史视觉 KV 驱逐协议。

第二条公式则用 `rope_theta` 与时间步长直接估算三维位置编码中时间轴的最长无折返物理周期：

$$
\lambda_{\max}^{\mathrm{sec}} = 2\pi\, \theta_{\mathrm{base}}^{\,2 j_{\max} / d_k}\, \Delta t_{\mathrm{tick}} \tag{22-3}
$$

其中，$\lambda_{\max}^{\mathrm{sec}}$ 为时间轴最慢旋转通道对应的物理时间周期（秒），$\theta_{\mathrm{base}}$ 读取自 `rope_theta`，$j_{\max} \in \{0, \dots, d_k/2 - 1\}$ 为分配给时间轴 $T$ 的最大通道索引，$d_k$ 为单头维度，$\Delta t_{\mathrm{tick}}$ 为单个时间位置格对应的物理秒数（由 `1 / position_id_per_seconds` 决定）。

用两份真实标本代入式 (22-3) 立即见效。在标本 `#02`（`Qwen2.5-Omni`）中，`mrope_section` 为 `[16, 24, 24]` 连续分块，时间轴最大索引仅到 $j_{\max}=15$，配合 $\theta_{\mathrm{base}}=10^6$ 与 `position_id_per_seconds=25`（即 `0.04 s/格`），算得最慢时间通道周期只有短短 `6.40 s`。而在标本 `#01`（`Qwen3-Omni`）中，`mrope_section` 改为 `[24, 20, 20]` 交错分块，时间轴拿到了最末尾四把慢速“公里尺”，最大索引跃升至 $j_{\max}=63$；配合 `position_id_per_seconds=13`（约 `76.9 ms/格`），最长周期拉长至 **`108.19` 小时**（理论 `80 ms` 步长下为 `112.52` 小时）。仅凭读取配置里的两行字段，就能在跑实验之前预判模型在小时级音画对齐上的表现。

下表将本章剖析的全部 6 份核心模型标本（含 `#15` 配套 Tokenizer）的黄金七字段并排对账，方便读者横向查验差异：

| 标本编号与模型 | `hidden_size` / `head_dim` | `L` / `n_kv`（BF16 KV） | `vocab_size` | 音频占位 / 起止 ID | `rope_theta` / `max_pos` | `use_cache` 与实测坑位 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`#01` Qwen3-Omni** | `2048` / **`128`** | `48` / `4`（**`96 KiB`**） | `152,064` | `audio_token_id: 151675` | `1e6` / `65,536` | `true`；占位符更名，须按 `head_dim=128` 算 KV |
| **`#02` Qwen2.5-Omni** | `3584` / `128` | `28` / `4`（`56 KiB`） | `152,064` | `audio_token_index: 151646` | `1e6` / `32,768` | `true`；连续 `[16,24,24]` 音画最慢波长 `6.40 s` |
| **`#10` Audio Flamingo 3** | `3584` / `128` | `28` / `4`（`56 KiB`） | `151,672` | `audio_token_id: 151669` | `1e6` / `32,768` | **`false`** + `float32`；推理不覆写降速 `5–10×` |
| **`#13` Step-Audio-2-mini** | `3584` / `128` | `28` / `4`（`56 KiB`） | **`158,720`** | 无独立占位键（自定义前向） | `1e6` / `16,384` | 依赖 `auto_map`；词表扩 `+6,656` 离散音频槽 |
| **`#14` Kimi-Audio-7B** | `3584` / `128` | `28` / `4`（`56 KiB`） | **`168,448`** | `media_begin/end: 151661/151663` | `1e6` / `8,192` | `true`；**顶层无 `model_type`** 必开远程代码 |
| **`#15` MiMo-Audio-7B** | `4096` / `128` | `36` / `8`（**`144 KiB`**） | `151,680` | `<\|sosp\|>/<\|eosp\|>: 151665/151666` | `6.4e5` / **`8,192`** | `true`；Tokenizer 标 `131,072` 但位置上限仅 `8,192` |

<a name="sec-22-1-2"></a>

### 22.1.2 真实标本三大高频工程实坑预警

在实际迁移代码与上线前，对照本仓标本可以提前拦住三类最隐蔽的线上事故：

1. **占位符字段与模板静默更名坑（标本 `#01` vs `#02`）**：核对 [`02_qwen2_5_omni_config.json`](../assets/configs/specimens/02_qwen2_5_omni_config.json) 与 [`01_qwen3_omni_config.json`](../assets/configs/specimens/01_qwen3_omni_config.json) 可见，`Qwen2.5-Omni` 的音频占位键名为 `audio_token_index: 151646`，起止符为 `151647 / 151648`；到了 `Qwen3-Omni`，不仅键名改为 `audio_token_id`，ID 也整体迁移到 `151675`，起止符同步变为 `151669 / 151670`，对话模板标签随之由 `<|AUDIO|>` 变为 `<|audio_pad|>`。若沿用旧版手动拼接的字符串模板，Tokenizer 不会抛异常，只会把 `<|AUDIO|>` 切碎成普通文本子词，前向路由找不到任何 `151675` 槽位，音频编码器输出被静默丢弃，模型看似正常吐字实则全靠猜题。
2. **训练残留 `use_cache: false` 隐形降速坑（标本 `#10`）**：打开 [`10_audio_flamingo_3_config.json`](../assets/configs/specimens/10_audio_flamingo_3_config.json) 第 78 行，可以看到原厂提交的 `text_config` 中明确写着 `"use_cache": false`（且顶层 `"dtype": "float32"`）。这是训练阶段开启梯度检查点（Gradient Checkpointing）后直接导出的历史残留。部署时如果不显式传入 `use_cache=True` 与 `torch_dtype=torch.bfloat16`，模型不仅显存翻倍，而且每吐出 1 个回答词都要重新对整段 10 分钟音频做全量前向，推理速度骤降 5 到 10 倍。
3. **顶层缺失 `model_type` 引发加载失败（标本 `#14`）**：翻看 [`14_kimi_audio_7b_config.json`](../assets/configs/specimens/14_kimi_audio_7b_config.json)，你会发现顶层只有 `architectures` 和 `auto_map`，根本没有标准 Hugging Face `model_type` 键。若直接调用默认的 `AutoConfig.from_pretrained()` 而不显式开启 `trust_remote_code=True`，加载器会当场抛出 `ValueError: Unrecognized model`。

掌握了这份“七字段透视卡”，接下来我们把第 13 章涵盖的八大前沿旗舰体系逐一推上解剖台。为了避免每款模型重复铺陈同质化流程，本章以 **Qwen-Omni 四代演进**作为首席模型完整走通六步解剖，随后各前沿家族均以一行“3 秒骨架锚定卡”锁定基本盘，把核心篇幅精准聚焦到它相较前代动手术的那一根关键差异骨头。

---

<a name="sec-22-2"></a>

## 22.2 双脑稀疏专家四代演进：Qwen2.5-Omni 至 Qwen3.8-Omni-Flash

在开源全模态主干的演进脉络中，阿里通义团队的 `Qwen-Omni` 系列是极少数连续四代系统性迭代并公开核心机理的工业标杆。理解它从早期纯音频理解先驱 `Qwen2-Audio`（Chu et al., 2024，`arXiv:2407.10759`）过渡到 `Qwen2.5-Omni`（`arXiv:2503.20215`）、`Qwen3-Omni`（`arXiv:2509.17765`）、`Qwen3.5-Omni`（`arXiv:2604.15804`）再到 `Qwen3.8-Omni-Flash`（`arXiv:2609.25611`）的每一次手术，基本就看清了现代双脑稀疏专家路线的全部底层逻辑。

> **早期连续编码器先驱原图（站内查阅）**：[图 PF-11：Qwen2-Audio 极简音频编码器、自然语言多任务预训练、双轨 SFT 与 DPO 架构原图（CC BY 4.0，源自 arXiv:2407.10759 Fig. 2）](../figures/papers/tier2/PF-11.png)
> *图 PF-11 导读（Chu et al., 2024，`arXiv:2407.10759` Fig. 2，CC BY 4.0）：中央仅保留 `Audio Encoder` 与 `QwenLM` 两块极简骨架，把音频与文本序列直接拼接执行 `Next Token Prediction`；左侧自上而下依次展示自然语言提示驱动的 `Multi-Task Pre-training`（ASR 与 AAC）、双轨 `SFT`（`Voice Chat` 情绪共情回复与 `Audio Analysis` 说话人情绪分析），以及依据偏好打分反馈优化的 `DPO` 阶段。*

![图 22-0：大型音频语言模型执行音频字幕与音频问答的典型架构流与感知瓶颈](../figures/fig110_concept_lalm_caption_aqa.png)

*图 22-0 以一条 10 秒录音为例，直观展示音频经统一单塔编码器（`50 Hz`、500 帧）与保序降采样投影器（压至 `12.5 Hz`、125 帧）保留精确先后顺序并汇入语言主干执行字幕与音频问答的典型管线。*

![图 13-1 Qwen-Omni 四代架构演进总图（2.5 至 3.8-Omni-Flash）：从 25 Hz 稠密双脑到 6.25 Hz 空间听觉与混合线性 MoE](../figures/svg/svg_v3_v2_07_qwen_omni_evolution.svg)

*图 13-1 串联四代核心架构变迁：音频前端由 Whisper 25 Hz 逐步演化为 12.5 Hz AuT、6.25 Hz 16× AuT 及并行 Spatial AuT；主干由 7B 稠密升级为 30B-A3B 稀疏 MoE 与 3:1 Gated DeltaNet 混合稀疏主干；Talker 侧逐步解耦为独立多码本流式声码器并演进至 48 kHz。*

<a name="sec-22-2-1"></a>

### 22.2.1 首席模型 6 步全展：Qwen3-Omni 及跨代架构差分

![图 13-2 Qwen3-Omni Thinker–Talker 双脑稀疏专家、AuT 音频编码器与多码本流式发声架构原图（PF-08）](../figures/papers/tier1/PF-08.png)

*图 13-2 源自 Xu 等人（`arXiv:2509.17765`，Fig. 2，CC BY 4.0，PF-08），完整呈现 Qwen3-Omni 将文本/视觉/音频送入统一 Thinker MoE 主干，再由中层隐态与离散文本旁路驱动独立 Talker 与 5 层 MTP 残差码本预测器的双脑拓扑。*

**第一步：输入与四代声学编码流（从 `25 Hz` 硬切块到 `6.25 Hz` 通用与空间双支路）**。四代演进的第一条主轴是持续打通“更低帧率、更强通用听觉、更低流式延迟”的三角约束：

- **`Qwen2.5-Omni`（`7B` 稠密）**：沿用修改版 Whisper-large-v3 编码器（`32L, d=1280, 20H, 128-mel`），把输入音频硬切为 `2 s` 块（`n_window=100`），经 2× 下采样输出 **`25 Hz`** 特征并投影至 `3584` 维。这套设计验证了音视频分块交错，但 `2 s` 硬块直接锁死了流式感知延迟下限，且 Whisper 偏重语音转写、在复杂环境声与音乐细节上存在原生天花板。
- **`Qwen3-Omni`（`30B-A3B` MoE）**：彻底告别 Whisper，从零在 **`2,000 万小时`** 有监督音频（语音、环境声、音乐全覆盖）上预训练全新 **AuT（Audio Transformer）** 编码器。前端改用 **3 层步长为 2 的二维卷积**（`8×` 下采样，通道 `downsample_hidden_size=480`），将 `100 Hz` 的 `128-mel` 谱直接压至 **`12.5 Hz`（`80 ms/帧`）**，输出 `2048` 维送入 Thinker。配合动态块注意力（训练块 `n_window=50`，推理动态覆盖 `1–8 s` 对应 `n_window_infer=800`），兼顾流式低延迟与离线长窗精度。
- **`Qwen3.5-Omni`**：将 AuT 预训练规模翻倍至 **`4,000 万小时`**（音视频联合预训练超 `1 亿小时`），并把前端二维卷积加深为 **4 层步长为 2（`16×` 下采样）**，直接把音频帧率再砍一半至 **`6.25 Hz`（`160 ms/帧`）**。如图 13-3 所示，这一倍压帧让单个 `256k` 上下文窗原生吞吐超过 **`10 小时`** 连续音频或 **`400 s`** 720P 1 FPS 音视频，同时支持 `10` 种语言语音生成。
- **`Qwen3.8-Omni-Flash`**：在 `6.25 Hz` 通用 AuT 之外，并列增设多通道空间音频编码器 **`Spatial AuT`**，通过注入通道间相位与强度线索同时理解声源方位，并配合显式时间戳对齐与升级至 **`48 kHz`** 采样的因果 `Code2Wav` 输出通路。需要严格区分出处：论文 `arXiv:2609.25611` 正文说明其 Thinker 继承自 `Qwen3.8-Next` 稀疏 MoE 混合架构（Gated DeltaNet + Qwen Sparse Attention，预训练 `256K` 窗、后训练扩展至 `1M`），并未在论文正文中直接打印具体参数总量；主仓快照台账跨源记录该底座为 `125B` 总参 / `6B` 激活加 `51.2B` 查表式 `Engram` 模块，工程引用时应对论文实录与底座跨源台账分别注明。

![图 13-3 Qwen3.5-Omni 4 层 16× 下采样 6.25 Hz AuT 音频编码器原图（PF-67）](../figures/papers/tier1/PF-67.png)

*图 13-3 源自 Qwen Team（`arXiv:2604.15804`，Fig. 3，CC BY 4.0，PF-67），展示 Qwen3.5-Omni 通过 4 层步长 2 的二维卷积把 100 Hz 梅尔谱压缩 16 倍至 6.25 Hz，显著扩展单窗长音频吞吐上限。*

**第二步：Thinker–Talker 双脑解耦、`detach()` 梯度防火墙与 `ARIA` 准确归属**。如果在单一稠密模型里同时预测文本子词与多码本离散音频，声学重建的局部高频梯度会剧烈干扰深层语义推理，引发严重的“语音税”（文本智商大幅滑坡）。Qwen-Omni 全系坚持 **Thinker 管思考与文本、Talker 管发声与韵律** 的双脑架构，并在四代之间不断收紧隔离防火墙：

- `Qwen2.5-Omni` 将 Thinker 顶层隐态直接送入 `24L` Talker，再经 `22L` DiT 扩散流匹配与 `BigVGAN` 声码器还原波形；
- `Qwen3-Omni` 将 Thinker 升级为 `48L` 稀疏 MoE（`128` 专家每 Token 激活 `8` 个，激活参数约 `3.3B`），通过标本 `#01` 中清晰写明的 **`accept_hidden_layer: 24`**（恰好位于 48 层正中）抽取既保留副语言语气、又不被末层词表投影挤压的中层多模态特征，叠加 Thinker 生成的离散文本 Token，并经梯度截断 `detach()` 旁路送入独立 `20L` 稀疏 MoE Talker（`128` 专家激活 `6` 个，`3B-A0.3B`）；Talker 主干预测第 1 层语义码本，外挂极轻量的 `5L` 多 Token 预测器（`Code Predictor`，`num_code_groups: 16`）在单帧内补齐剩余 15 层声学残差码本，最终送入全因果卷积+滑窗 Transformer 声码器 `Code2Wav` 直接出声，彻底取消耗时多步迭代的扩散 DiT；
- `Qwen3.5-Omni` 在 Thinker 侧引入 **`3:1` 混合 Gated DeltaNet + 全注意力稀疏 MoE**（每 4 层插 3 层定长状态线性注意力与 1 层全精度 GQA），把长通话 KV 膨胀压低约四分之三；同时须明确架构归属：**`ARIA`（自适应速率交错对齐机制）归属 Talker 流式合成对齐侧**，用于平滑调节文本步进与音频码本吐出节奏，而不改动 Thinker 理解端的输入编码器。

| 演进代际 | 音频编码器与帧率 | Thinker 主干与上下文窗 | 音画位置编码与 Talker 路径 | 发声采样率与代表公开边界 |
| :--- | :--- | :--- | :--- | :--- |
| **`Qwen2.5-Omni`** | Whisper 改版，`2 s` 硬块（`25 Hz`） | `7B` 稠密（`32K` 窗） | 连续 `[16,24,24]`；`24L` Talker + DiT + BigVGAN | `24 kHz`；开源 Apache-2.0 |
| **`Qwen3-Omni`** | `AuT` `20M h`、`8×` 3 层 Conv2D（`12.5 Hz`） | `30B-A3B` MoE（`64K` 窗） | 交错 `[24,20,20]`；`accept_hidden_layer=24` + `5L` MTP + Code2Wav | `24 kHz`；纯音 `C=1` 首包 `234 ms`，开源 Apache-2.0 |
| **`Qwen3.5-Omni`** | `AuT` `40M h`、`16×` 4 层 Conv2D（`6.25 Hz`） | `3:1` GDN 混合 MoE（`256K` 窗） | 交错三维位编；Talker 侧集成 `ARIA` 自适应交错对齐 | `24 kHz`（10 语种生成）；支持 `>10 h` 音频与 `400 s` 720P 视频 |
| **`Qwen3.8-Omni-Flash`** | `6.25 Hz` `AuT` + 并行多通道 `Spatial AuT` | `Qwen3.8-Next` 混合 MoE + GDN + QSA（扩至 `1M` 窗） | 显式时间戳注入；Talker 五阶段训练 + 因果 Code2Wav | **`48 kHz`** 波形；6 s/12 s/20 s 音频 `RTF 0.1538`，闭源 API |

![图 13-4 Qwen3.8-Omni-Flash-Realtime 与 Qwen-Live-Harness 实时交互流水线原图（PF-123）](../figures/papers/tier1/PF-123.png)

*图 13-4 源自 Qwen Team（`arXiv:2609.25611`，Fig. 3，CC BY 4.0，PF-123），展示 Qwen3.8-Omni-Flash-Realtime 结合 6.25 Hz AuT、Spatial AuT、混合稀疏主干与 48 kHz 因果 Code2Wav 构建实时音视频智能体的整体执行闭环。*

**第三步：多阶段训练流（为何不可一把端到端全训）**。如果一开始就把随机初始化的音频编码器、视觉投影器、文本主干与发声 Talker 一起放开端到端联合训练，刚起步时音频与视觉分支的巨大梯度范数会直接冲垮预训练语言模型精巧的残差流尺度，不仅文本指令能力断崖塌方，MoE 路由器还会被视觉高频 Token 瞬间挤兑坍缩。因此各代均执行严格的渐进解冻策略：

- `Qwen2.5-Omni` 分三阶段：Stage 1 冻结文本 LLM，仅训练音/视编码器与投影适配器完成表征对齐；Stage 2 解冻全量参数，在约 **`1.2T`** 多模态 Token（约 `800B` 图文、`300B` 音文、`100B` 音视频联合）上持续预训练；Stage 3 扩展至 `32k` 长上下文并进入指令 SFT 与 Talker 独立优化；
- `Qwen3-Omni` 在 `20M h` 预训练好 AuT 编码器后，采用早期约 `2T` 全模态均衡混训（同步注入文本回放与 MoE 负载均衡辅助损失 `router_aux_loss_coef: 0.001`），随后按业务定位分叉出 **`Instruct`（通用双脑对话）**、**`Thinking`（纯 Thinker 经 GSPO 强化学习做深度慢思考）** 与 **`Captioner`（细粒度音频描述专用）** 三套分支；
- `Qwen3.8-Omni-Flash` 在原生 `256K` 混合预训练后，引入两阶段后训练：先用 **Multi-Teacher Distillation（多领域专家教师轨迹蒸馏）** 汇集视觉、音频、推理与工具调用优势，再接统一多模态强化学习与 `1M` 长窗扩展，Talker 侧则单独走五阶段训练流水线（闭源技术报告未公开逐阶段具体学习率与批量超参，按实录标注边界）。

**第四步：流式延迟电路与 `234 ms` 严格口径拆解**。`Qwen3-Omni` 用因果 `Code2Wav` 替代扩散 DiT 后，端到端首包发声延迟大幅下降。根据原论文 Table 2 实测数据，纯音频输入、单并发（`C=1`）冷启动首包延迟总计 **`234 ms`**，由五段物理耗时串联组成：音频 AuT 编码 `72 ms` + Thinker 首 Token 生成 `88 ms` + Talker 首帧语义码生成 `57 ms` + `5L` Code Predictor 补齐 15 层残差码 `14 ms` + `Code2Wav` 合成首个音频包 `3 ms`。

这里必须打上一道醒目的工程口径护栏：**`234 ms` 严格限定为“纯音频输入 + 单并发 `C=1`”的基准成绩**。一旦并发升至 `C=4` 或 `C=6`，排队与显存带宽竞争会使首包延迟攀升至 **`728 ms`** 与 **`1,172 ms`**；若叠加多帧视频输入，还必须额外计入 ViT 视觉编码与视觉 Prefill 增量。对照新一代 `Qwen3.8-Omni-Flash`（Table 9/10），在 6 s / 12 s / 20 s 纯音频输入下实测 `TTFT 591–618 ms`、`TTFC 978–1,026 ms`、生成实时率 **`RTF 0.1538`**（远快于实时播放所需 `1.0`）。

**第五步：标本 `#01` vs `#02` 逐字段实测 Diff 与上采样算账**。直接比对仓内 [`02_qwen2_5_omni_config.json`](../assets/configs/specimens/02_qwen2_5_omni_config.json) 与 [`01_qwen3_omni_config.json`](../assets/configs/specimens/01_qwen3_omni_config.json)，可以验证每一项架构升级都精确落盘在 JSON 参数中：

| 配置维度 | 标本 `#02`：`Qwen2.5-Omni-7B` | 标本 `#01`：`Qwen3-Omni-30B-A3B-Instruct` | 工程影响解读 |
| :--- | :--- | :--- | :--- |
| **音频前端与帧率** | `qwen2_5_omni_audio_encoder`，`n_window=100`（`25 Hz`） | `qwen3_omni_moe_audio_encoder`，`n_window=50, n_window_infer=800`（`12.5 Hz`） | 帧率减半、注意力面积降 `4×`，支持流式动态窗口 |
| **Thinker 主干规模** | 稠密 `28L, d=3584, 28Q/4KV`，`intermediate=18944` | 稀疏 MoE `48L, d=2048, 32Q/4KV, head_dim=128`，`128` 专家激活 `8` | 每步激活约 `3.3B`，须按 `head_dim=128` 算 KV（`96 KiB/tok`） |
| **上下文与位置编码** | `max_pos=32768`，连续 `mrope_section=[16,24,24]`，`pos/s=25` | `max_pos=65536`，交错 `mrope_section=[24,20,20]`，`pos/s=13` | 音画最慢时间波长由 `6.40 s` 拉长至 `108.19 h` |
| **音频占位与起止符** | `audio_token_index=151646`，起止 `151647 / 151648` | `audio_token_id=151675`，起止 `151669 / 151670` | 键名与 ID 全部变更，混用旧模板直接导致模型静默变聋 |
| **Thinker→Talker 桥接** | 顶层隐态直连 `24L` 稠密 Talker（`vocab=8448`） | `accept_hidden_layer=24` 接 `20L` MoE Talker（`128E/top-6`）+ `5L` MTP | 中层隐态兼保语气与语义，隔离发声侧梯度污染 |
| **波形合成后端** | `token2wav`：`22L` DiT（`dim=1024`）+ `BigVGAN`（`80-mel`） | `code2wav`：`8L` 因果 Transformer（`sliding_window=72`）+ 卷积上采样 | 取消多步扩散迭代，声码器首包耗时压至 `3 ms` |

我们顺手用标本 `#01` 的 `code2wav_config` 验证一下它的音频输出采样率：`upsample_rates = [8, 5, 4, 3]` 与 `upsampling_ratios = [2, 2]`，按连乘公式可得：

$$
f_{\mathrm{wav}} = f_{\mathrm{codec}} \cdot \prod_{m} u_m \cdot \prod_{r} v_r = 12.5 \times (8 \times 5 \times 4 \times 3) \times (2 \times 2) = 12.5 \times 1{,}920 = 24{,}000\ \mathrm{Hz} \tag{22-4}
$$

其中，$f_{\mathrm{wav}}$ 为最终输出波形采样率，$f_{\mathrm{codec}} = 12.5\ \mathrm{Hz}$ 为 `16` 码本输入帧率，$u_m \in \{8,5,4,3\}$ 为四级转置卷积上采样倍率，$v_r \in \{2,2\}$ 为前置双级特征上采样倍率，二者总倍率 `1,920` 恰好将 `12.5 Hz` 离散码还原为标准 `24 kHz` 语音波形。

**第六步：可证伪失效边界与单卡 `1×A800-80GB` 实战护栏**。尽管 `Qwen3-Omni` 每步仅激活约 `3.3B` 参数，但全套 `30B` Thinker 加 `3B` Talker 与编码器在 BF16 精度下总静态权重已逼近甚至超过 **`70 GiB`**，在单卡 `1×A800-80GB` 上几乎没有富余空间容纳长视频 KV Cache 与并发批处理。用一条极简显存预算方程即可算清单卡装机上限：

$$
M_{\mathrm{a800}}^{\mathrm{rem}} = 80\ \mathrm{GiB} - M_{\mathrm{weights}}(\mathrm{quant}, \mathrm{talker}) - M_{\mathrm{act}} \tag{22-5}
$$

其中，$M_{\mathrm{a800}}^{\mathrm{rem}}$ 为单卡 `1×A800-80GB` 留给多路并发 KV Cache 的剩余可用显存，$M_{\mathrm{weights}}$ 为所选量化精度与是否加载 Talker 后的静态权重体积，$M_{\mathrm{act}}$ 为编码器与前向瞬态工作区开销（通常预留 `4–6 GiB`）。代入实测数字：BF16 全套加载时 $M_{\mathrm{weights}} \approx 70\ \mathrm{GiB}$，留给 KV 的余量不足 `6 GiB`，长视频或并发稍增便直接 OOM；而在纯理解任务下显式调用 `disable_talker()` 卸载发声侧权重可直接省出约 **`10 GiB`**；若进一步在 Ampere `sm_80` 架构上对 Thinker 主干启用 **`W4A16 Marlin`** 权重量化，主干权重压缩至约 **`19.5 GiB`**，剩余显存立刻跃升至 **`54 GiB`** 以上，足以稳定承载数十路并发长音频服务（注意 `sm_80` 硬件不支持原生 FP8 张量核，不应强启原生 FP8 量化）。

---

<a name="sec-22-3"></a>

## 22.3 30 分钟长窗理解与按需慢思考：Audio Flamingo 3 与 AF-Next

> **3 秒骨架锚定卡 · Audio Flamingo 3 / AF-Next（`arXiv:2507.08128` / `arXiv:2604.10905`）**：`128-Mel → AF-Whisper (32L, d=1280, 50 Hz) → stride=2 池化 (25 Hz) + GELU MLP → Qwen2.5-7B (28L, d=3584, 28Q/4KV) + 按需 think LoRA（AF3 达 10 min，AF-Next 借序列并行达 30 min）`。

`Qwen-Omni` 解决的是通用双脑实时交互，但在面对长达半小时的播客、访谈或复杂多事件声景推理时，NVIDIA ADLR 的 `Audio Flamingo` 家族给出了一条截然不同的演进路径。在前两代 `AF1 / AF2`（`arXiv:2402.01831` / `arXiv:2503.03983`）中，团队采用门控交叉注意力（Gated XATTN-Dense）把声学特征插入冻结语言模型；虽然保住了语言底座，但交叉注意力难以像前缀拼接那样让文本与细粒度声学帧在每一层自由交互，且受限于分段编码器难以覆盖复杂语音加环境混合长音频。

`Audio Flamingo 3`（`AF3`）与新一代 `Audio Flamingo Next`（`AF-Next`）动手术的那根核心骨头十分干脆：**彻底弃用门控交叉注意力，自研统一全音域编码器 `AF-Whisper` 直连主干，并以“短音对齐 → 全技能 → 10–30 分钟长窗序列并行 → 按需慢思考”的五阶段课程驯服长程音频推理**。

![图 13-5 Audio Flamingo 3 统一 AF-Whisper 编码器、滑窗长音频融合与多阶段训练架构原图（PF-12）](../figures/papers/tier1/PF-12.png)

*图 13-5 源自 Goel 等人（`arXiv:2507.08128`，Fig. 2，CC BY 4.0，PF-12），呈现 AF3 用统一音频编码器接替交叉注意力、经 2× 步长池化与 MLP 投影器直连 LLM，并通过外挂可选思考适配器实现快答与慢思考切换的设计。*

<a name="sec-22-3-1"></a>

### 22.3.1 统一编码、滑窗长记忆与五阶段课程机理

在推理前端，`AF3` 用 Whisper-large-v3 同规格骨干（`32` 层、`d=1280`、`20` 头、`128-mel`）在语音、环境声与音乐全量语料上重新联合对齐得到 **`AF-Whisper`**（输出 `50 Hz`），经 `stride=2` 时间池化降采样至 **`25 Hz`**（即每 `30 s` 音频窗输出 `750` 个 Token），再过两层 `GELU` 激活 MLP 投影器映射到 `Qwen2.5-7B` 的 `3584` 维空间（注意它采用 `stride=2` 池化接 MLP，而非四帧通道拼接）。

当音频超过 `30 s` 时，`AF3` 将其切为连续的 `30 s` 窗口并行送入 `AF-Whisper` 提取表征，再按确定性后池化替换规则拼回主干序列，将单次理解时长推至 `10 min`；而 `AF-Next`（如图 13-6 所示）进一步在训练与推理侧引入 **Sequence Parallelism（序列并行）** 分摊长序列激活显存，直接把单次音频理解窗口拉长至 **`30 min`**，并在推理链中嵌入显式时间戳锚定，防止长录音问答发生时段张冠李戴。单段长音频在 `25 Hz` 网格下消耗的音频 Token 数为：

$$
N_{\mathrm{af}}(D) = \left\lceil \frac{D}{30} \right\rceil \cdot 750 \approx 25\, D \tag{22-6}
$$

其中，$N_{\mathrm{af}}(D)$ 为时长 $D$ 秒的音频经 `30 s` 滑窗与 `25 Hz` 下采样后的总音频 Token 数量。代入检验非常直观：`10 min`（`600 s`）对应 `20 × 750 = 15,000` 个音频 Token，恰好轻松装入标本 `#10` 的 `max_position_embeddings = 32,768` 窗口；而 `AF-Next` 面对 `30 min`（`1,800 s`）时产生 `45,000` 个音频 Token，单卡 `80 GiB` 难以独自扛下完整前反向激活，这正是它必须引入序列并行的直接物理动因。在公开音频推理基准上，`AF-Next` 取得 **`MMAU 75.76%`**、**`MMAR 63.0%`** 与 **`MMAU-Pro 58.7%`** 的扎实成绩。

![图 13-6 Audio Flamingo Next 30 分钟超长音频序列并行与时间戳锚定慢思考架构原图（PF-41）](../figures/papers/tier1/PF-41.png)

*图 13-6 源自 Ghosh 等人（`arXiv:2604.10905`，Fig. 3，CC BY 4.0，PF-41），展示 AF-Next 面向 30 分钟长音频的多窗编码、序列并行扩展及带时间坐标锚定的混合快慢推理流程。*

为什么不能跳过短音频、直接拿 10 到 30 分钟长音频一把从零开训？因为长序列下单个样本的跨度高达数万 Token，反向传播时声学对齐梯度被稀释在数千个无关背景帧里，前期投影器根本无法收敛。因此 `AF3` 设计了极具教学价值的**五阶段课程训练**，把“先对齐、再扩能、后拉长、最后加思考”拆成了五级互不干扰的台阶：

| 训练阶段 | 核心训练目标与语料 | 可训练模块与冻结策略 | 解决的具体工程痛点 |
| :---: | :--- | :--- | :--- |
| **Stage 1** | 短音频基础对齐（语音/声景/音乐） | 仅训 MLP 投影器（冻结 `AF-Whisper` 与 `Qwen2.5-7B`） | 防止随机初始化投影器产生巨幅梯度冲毁底座残差流 |
| **Stage 2** | 统一全音域编码器与投影器磨合 | 解冻 `AF-Whisper` + MLP（LLM 保持冻结） | 把偏向语音转写的 Whisper 权重重塑为通用全音域表征 |
| **Stage 3** | 全技能听觉指令微调（`AudioSkills-XL ~10M`） | 联合放开适配器与 LLM 主干 | 建立覆盖语音、音乐与复杂环境事件的开放问答能力 |
| **Stage 4** | 长音频扩窗（`LongAudio-XL 10 min`）与 `AF-Think` | 扩窗微调 + 外挂轻量 `think/` LoRA（`50%` 空思考） | 突破 `30 s` 窗限，并以半数空思考样本防止简单题过度推理 |
| **Stage 5** | 多轮多音频对话（`AF-Chat`）与语音指令 | 多轮交互对齐微调 | 支撑连续多段音频输入与跨轮次声学上下文记忆 |

<a name="sec-22-3-2"></a>

### 22.3.2 标本 `#10` 实测解剖与非商许可边界

核查随仓真实配置 [`10_audio_flamingo_3_config.json`](../assets/configs/specimens/10_audio_flamingo_3_config.json)，可以确认四条关键工程事实：

- **底层参数核对**：`audio_config` 精确记录 `num_mel_bins: 128`、`max_source_positions: 1500`、`hidden_size: 1280`、`num_hidden_layers: 32`、`num_attention_heads: 20`；`text_config` 为 `model_type: "qwen2"`、`28L`、`hidden_size: 3584`、`28Q/4KV`、`rope_theta: 1000000.0`、`vocab_size: 151672`、`audio_token_id: 151669`；
- **必改两项默认配置**：顶层 `"dtype": "float32"` 且 `text_config` 内 `"use_cache": false`；线上加载脚本务必显式覆写为 BF16 并开启 `use_cache=True`；
- **保守缩放的思考 LoRA**：`AF3` 的独立 `think/` 适配器选用 `r=64, lora_alpha=16`，缩放因子 $\alpha/r = 0.25$。与第 14 章 `Phi-4-Multimodal` 从零接入新模态采用的 $\alpha/r = 2.0$ 相比整整保守了 `8` 倍——其物理用意在于“打开慢思考开关时只轻推推理路径，绝不冲垮已经练好的听觉感知底座”；
- **许可与功能边界**：`AF3` 为纯理解与多轮问答模型（不含内置实时发声 Talker），且其 Hugging Face 权重实测遵循 **`NVIDIA OneWay Noncommercial License` `[非商限制]`**，企业商业部署前须严格核查授权条款。

---

<a name="sec-22-4"></a>

## 22.4 冻结连续输入与原生语音搜索：Step-Audio 2 与 Step-Audio-R1.5

> **3 秒骨架锚定卡 · Step-Audio 2（`arXiv:2507.16632`，`v2-mini` Apache-2.0）**：`128-Mel → 冻结 25 Hz 连续编码器 (32L, d=1280) → 2× 卷积适配器 (12.5 Hz) → Qwen2.5-7B 底座扩 +6.6K 音频输出词表 (vocab=158,720) + 原生 Web/Audio Search 工具块 → Flow Matching 发声`。

很多读者在接触全模态架构时都会问一个核心问题：**音频输入端到底该用离散 Codec Token，还是保留连续声学特征？** 阶跃星辰的 `Step-Audio` 团队在半年时间内给出的路线急转弯，是全行业最具说服力的对照实验。

在初代 `Step-Audio`（`arXiv:2502.11946`）中，团队采用的是**纯双离散输入路线**：用 `16.7 Hz`（码本 `1024`）语义码本与 `25 Hz`（码本 `4096`）声学码本按 `2:3` 交错塞进 `130B` 大模型。但实战很快暴露了离散输入的两大硬伤：一是向量量化瓶颈在输入端就永久削薄了环境微弱声响与细腻副语言韵律；二是双离散码本让音频序列长度居高不下、词表空间拥挤。于是在 **`Step-Audio 2`**（`arXiv:2507.16632`）中，团队果断对输入端做了 180 度大手术：**彻底放弃离散音频输入，回归冻结的 `25 Hz` 连续音频编码器经 `2×` 步长卷积适配器压至 `12.5 Hz` 连续输入；只在输出端扩充约 `+6.6K` 离散语音输出 Token，并把外部 Web Search 与 Audio Search 原生编译进对话块中**。

<a name="sec-22-4-1"></a>

### 22.4.1 标本 `#13` 词表扩展账与 `1.356T` 三阶段训练流

打开随仓真实配置 [`13_step_audio_2_mini_config.json`](../assets/configs/specimens/13_step_audio_2_mini_config.json)，整个单主干“连续进、离散出”的骨架跃然纸上：

```json
{
  "model_type": "step_audio_2",
  "text_config": {
    "hidden_size": 3584,
    "intermediate_size": 18944,
    "num_attention_heads": 28,
    "num_key_value_heads": 4,
    "num_hidden_layers": 28,
    "max_position_embeddings": 16384,
    "vocab_size": 158720,
    "rope_theta": 1000000.0
  },
  "audio_encoder_config": {
    "n_mels": 128,
    "n_audio_ctx": 1500,
    "n_audio_state": 1280,
    "n_audio_head": 20,
    "n_audio_layer": 32,
    "n_codebook_size": 4096,
    "llm_dim": 3584,
    "kernel_size": 3,
    "adapter_stride": 2
  }
}
```

用第 13.1 节的黄金七字段一核对就能看出精妙之处：主干 `text_config` 是标准的 `Qwen2.5-7B` 规格（`28L, d=3584, 28Q/4KV`，原始底座词表 `152,064`），而此处 `vocab_size` 精确扩张到了 `158,720`，净增的离散槽位满足：

$$
\Delta V_{\mathrm{aud}} = V_{\mathrm{ext}} - V_{\mathrm{base}} = 158{,}720 - 152{,}064 = 6{,}656 \tag{22-7}
$$

其中，$V_{\mathrm{ext}}$ 为扩充后的音文统一输出词表规模，$V_{\mathrm{base}} = 152{,}064$ 为原文本主干词表大小，$\Delta V_{\mathrm{aud}} = 6{,}656$ 恰好容纳了新增的离散音频输出码本与语音控制符（与论文所述约 `+6.6K` 词表精确咬合）。输入侧 `audio_encoder_config` 明确写出 `n_mels=128, n_audio_layer=32, n_audio_state=1280` 接 `kernel_size=3, adapter_stride=2`，把 `25 Hz` 连续隐态稳定压至 `12.5 Hz` 送入 `llm_dim=3584`。同时配置中 `max_position_embeddings: 16384` 也提醒部署者：`v2-mini` 默认上下文窗为 `16K`，若按 `12.5 Hz` 算约覆盖 `20 min` 理论纯音输入，明显短于 `Qwen3-Omni` 的 `64K` 窗口。

为何单主干扩充 `+6.6K` 输出词表时不能一步全训？原因在于新扩的 `6,656` 个音频输出嵌入向量初始呈随机分布，若一开始就解冻全部参数同时优化音文输入与离散输出，新词表层的巨大交叉熵梯度会迅速污染原有文本嵌入空间。为此 `Step-Audio 2` 执行了精确计量的 **`1.356T` Token 三阶段预训练**加后训练流水线：

1. **Stage 1（`100B` Token · 纯适配器冷启动）**：严格冻结音频编码器与文本 LLM，仅用大规模 ASR 数据训练 `2×` 卷积适配器，先把连续声学特征稳稳对齐到文本语义空间；
2. **Stage 2（`256B` Token · 扩词表均衡联训）**：扩展 `+6.6K` 离散音频词表，保持音频编码器冻结，用严格 `1:1` 的 **`128B` 纯文本 + `128B` 语音数据**联合训练 LLM 主干与新词表，用足量文本回放稳住语言智力；
3. **Stage 3（补齐至 `1.356T` Token · 大规模全任务持续预训）**：融入超过 **`800 万小时`** 多样化语音与对话数据，系统拉通语音理解、交错对话生成与外部工具块预测；随后进入多任务 SFT 与 PPO/GRPO 强化学习，使模型在听懂用户口头询问实时新闻时自动触发 **Web Search**，在用户要求切换特定参考音色或模仿某种声音时自动调用 **Audio Search** 检索声学样本并交由后端 Flow Matching 声码器发声。

<a name="sec-22-4-2"></a>

### 22.4.2 推理演进差分：Step-Audio-R1.5 与可验证奖励陷阱

承接同一冻结连续前端路线，团队在深度声学推理分支上迭代出了 `Step-Audio-R1`（`arXiv:2511.15848`）与 **`Step-Audio-R1.5`**（`arXiv:2604.25719`，论文 CC BY 4.0，模型权重闭源）。`Step-Audio-R1.5` 采用全程冻结的 `Qwen2` 音频编码器（`25 Hz → 12.5 Hz` 经 `2×` 下采样）对接更大规模的 `Qwen2.5-32B` 底座，并在训练范式上点破了一项关键教训——**单纯依赖可验证选择题奖励（RLVR）容易把对话助手压成生硬的“刷题机器”**。

因此 `Step-Audio-R1.5` 在 Audio-Centric 中期训练与冷启动 SFT 之后，引入了细粒度 **Rubric-based RLHF（基于评分细则的强化学习）**，兼顾复杂声学多跳推理准确性与自然开放式对话体验；在论文公开测试口径下达到 `MMAU 77.9%`、`MMSU 79.03%` 与 `Big-Bench Audio S2T 98.3%`。需要客观记录这一路线的物理边界：全程冻结输入音频编码器虽然极大幅度节省了训练显存并降低了过拟合风险，但也限制了编码器底层对极端新声域（如特殊工业声学或罕见方言音素）的自适应能力。

---

<a name="sec-22-5"></a>

## 22.5 32:1 离散折叠与亿小时上下文学习：MiMo-Audio

> **3 秒骨架锚定卡 · MiMo-Audio-7B（`arXiv:2512.23808`，MIT）**：`24 kHz 波形 → MiMo-Audio-Tokenizer (1.2B, 25 Hz × 8-RVQ = 200 tok/s) → 6L Patch Encoder (4 帧 × 8 码 = 32:1 → 6.25 Hz) → MiMo-7B (36L, d=4096, 32Q/8KV) → 16L Patch Decoder 延迟展开还原`。

既然 `Step-Audio 2` 刚刚放弃了离散输入，那离散多码本路线是不是彻底退出历史舞台了？小米团队的 **`MiMo-Audio`**（`arXiv:2512.23808`，MIT 许可）给出了响亮的反击。离散多码本最大的工程痛点是“序列长度爆炸”：以 `25 Hz` 帧率、`8` 层残差向量量化（RVQ）为例，1 秒钟音频展平后就是 `200` 个离散 Token，1 分钟语音高达 `12,000` 步，直接把主干 Transformer 的二次注意力算力压垮。

`MiMo-Audio` 动手术的那根核心骨头是 **Patch-LLM 层级折叠架构**（图 13-7）：前端由在 `1,000 万小时` 音频上训练的 `1.2B` 专用编码器产出 `25 Hz × 8-RVQ` 离散流，送入一个轻量级 **`6` 层 Patch Encoder**（`local_dim=1024, local_ffn_dim=4096, local_attn_heads=64`），把连续 `4` 帧（`group_size=4`）内的 `4 × 8 = 32` 个离散音频码直接折叠合并为 **1 个 `6.25 Hz`（`160 ms`）音频 Patch 向量**，再单流交错送进 `36` 层的 `MiMo-7B` 主干；输出端则通过对称的 **`16` 层 Patch Decoder** 按 `0-1-2-3-4-5-6-7` 阶梯延迟模式逐层展开还原为 `25 Hz × 8-RVQ` 码流。

![图 13-7 MiMo-Audio 32:1 离散 Patch 折叠与 Patch Encoder / Main LLM / Patch Decoder 架构原图（PF-05）](../figures/papers/tier1/PF-05.png)

*图 13-7 源自 Core Team 等人（`arXiv:2512.23808`，Fig. 3，CC BY 4.0，PF-05），清晰展示 25 Hz 8-RVQ 音频流经 6 层 Patch Encoder 折叠为 6.25 Hz Patch 进入主干 LLM，再由 16 层 Patch Decoder 延迟展开的端到端路径。*

<a name="sec-22-5-1"></a>

### 22.5.1 纠正业内经典误读：`1,024×` 还是 `16×` 注意力缩减？

在技术博客与同行讨论中，经常能听到一句半真半假的流行说法：“`MiMo-Audio` 用 `32:1` Patch 折叠把主干注意力计算量降低了 `1,024` 倍。”这个数字如果不附带精确基线，极易误导工程算力预算。让我们用最基础的二次注意力复杂度写清两个完全不同的比较基线：

$$
R_{\mathrm{attn}}^{\mathrm{flat}} = (G \cdot Q)^2 = (4 \times 8)^2 = 1{,}024\times, \qquad R_{\mathrm{attn}}^{\mathrm{frame}} = G^2 = 4^2 = 16\times \tag{22-8}
$$

其中，$G = 4$ 为单个 Patch 合并的连续音频帧数（`group_size`），$Q = 8$ 为每帧并行的 RVQ 码本通道数（`audio_channels`），$R_{\mathrm{attn}}^{\mathrm{flat}}$ 为相对“把 8 层码本完全展平成 `200 tok/s` 一维单流序列”的主干自注意力面积缩减比，$R_{\mathrm{attn}}^{\mathrm{frame}}$ 为相对“同帧 8 码本嵌入相加形成的 `25 Hz` 帧序列”的主干自注意力面积缩减比。

式 (22-8) 一下子把争议说透了：**`1,024×` 仅相对 `200 tok/s` 的全展平 1D 序列成立**；如果拿它和常规 `25 Hz` 帧级连续/并行相加主干（如 `Qwen2.5-Omni` 或 `Audio Flamingo 3`）对比，主干步长实际是从 `25 Hz` 压到 `6.25 Hz`，自注意力缩减倍率为 **`16×`**（相对 `12.5 Hz` 主干则为 **`4×`**），同时别忘了还要计入 `6L` Patch Encoder 与 `16L` Patch Decoder 的局部计算开销。

<a name="sec-22-5-2"></a>

### 22.5.2 标本 `#15` 与 Tokenizer 实测剖析及亿小时 Audio ICL 涌现

核查随仓两份原厂文件 [`15_mimo_audio_7b_config.json`](../assets/configs/specimens/15_mimo_audio_7b_config.json) 与 [`15_mimo_audio_7b_tokenizer_config.json`](../assets/configs/specimens/15_mimo_audio_7b_tokenizer_config.json)，可以挖掘出四项极为硬核的实现细节：

- **非对称金字塔码本词表**：`config.json` 中 `"speech_vocab_size": "1025-1025-129-129-129-129-129-129"`，`"speech_zeroemb_idx": "1024-1024-128-128-128-128-128-128"`。这说明 8 个码本通道并非等宽，而是前 2 层语义主干各配 `1,024` 有效码加 `1` 个空槽（索引 `1024`），后 6 层残差声学细节各精简为 `128` 有效码加 `1` 个空槽（索引 `128`），外加 `"empty_loss_weight": 0.01` 防止大量填充空槽稀释有效声学梯度；
- **主干与延迟调度字段**：`model_type: "qwen2"` 但架构定制为 `36L, hidden_size: 4096, intermediate_size: 11008, 32Q/8KV, head_dim: 128, rope_theta: 640000, vocab_size: 151680`，明确开启 `add_input_local_transformer: true`、`input_full_attention: true`（块内双向全注意力）与 `delay_pattern: "0-1-2-3-4-5-6-7"`；
- **专属语音控制符与上下文配置反差**：核对 `#15` 的 `tokenizer_config.json` 可见，它在 `151665..151672` 连续注册了 8 个音频对话控制符：`<|sosp|>`（语音起）、`<|eosp|>`（语音止）、`<|empty|>`（空填充）、`<|Human|>`、`<|SpeechLM|>`、`<|sostm|>`、`<|eostm|>` 与 `<|eot|>`；更值得注意的是，**`tokenizer_config.json` 写着 `"model_max_length": 131072`，而 `config.json` 里的 `"max_position_embeddings"` 实为 `8192`**！部署时若误信 Tokenizer 的 `131K` 标称而塞入超长音频，在未配置 RoPE 外推的情况下超过 `8,192` 步位置编码会迅速崩坏；
- **亿小时预训练涌现 Audio ICL**：依托 `6.25 Hz` 的极高吞吐，`MiMo-Audio` 将预训练数据规模推破 **`1 亿小时`** 音频，采用两阶段预训——**PT-S1 理解优先**（音文交错序列仅对文本槽算交叉熵损失，防止初期音频离散预测把主干带偏）→ **PT-S2 音文联合预训**，再接指令微调与理解/生成双端显式 `<think>` 慢思考（公开基准 `MMAU 74.90%`）。这套暴力缩放首次在开源音频基座上稳定涌现了类似 GPT-3 的 **Audio In-Context Learning（音频上下文学习）**：`Base` 模型仅凭提示词里给的 1～2 对示范音频，零参数微调即可完成语音转换（Voice Conversion）与跨风格语音迁移。它的可证伪失效边界也同样清晰：`160 ms`（`6.25 Hz`）的粗粒度 Patch 折叠在面对超短声学瞬态（如密集连击计数或几十毫秒爆破音定位）时，时间分辨力受限于局部解码展开，且亿小时级预训练门槛使中小团队难以复现从零预训。

---

<a name="sec-22-6"></a>

## 22.6 连续与离散逐帧相加的双头主干：Kimi-Audio

> **3 秒骨架锚定卡 · Kimi-Audio-7B（`arXiv:2504.18425`，MIT）**：`[连续 Whisper-v3 4× 压至 12.5 Hz (input_dim=5120)] + [离散 GLM-4-Voice 12.5 Hz / 16,384 VQ 查表] 逐帧相加 → Qwen2.5-7B 共享底层 (L0–L21) → 并行双 Transformer 头 (Text 152,064 / Audio 16,896, 6L, delay=6) → Chunk-wise Flow Matching (~300 ms)`。

前两节展示了两种相反的取舍：`Step-Audio 2` 选用纯连续输入保住声学细节，却让输入和输出活在连续与离散两套不同表征空间；`MiMo-Audio` 走纯离散 Patch 折叠实现统一词表缩放，却在输入端承受量化损失。月之暗面团队的 **`Kimi-Audio`**（`arXiv:2504.18425`，代码与模型按仓内 `README.md#License` 声明：Qwen2.5 衍生部分遵循 Apache-2.0、其余核心代码遵循 MIT）提出了一个巧妙的“两全折中骨头”：**在输入端把连续声学特征与离散语义码本同帧逐元素相加，在主干高层一分为二并行挂出文本头与音频头**。

![图 13-8 Kimi-Audio 连续加离散双路融合输入、共享底层与并行双 Transformer 头架构原图（PF-115）](../figures/papers/tier1/PF-115.png)

*图 13-8 源自 Moonshot AI Kimi-Audio Team（`MoonshotAI/Kimi-Audio`，依 `README.md#License` MIT 声明引用，PF-115），展示连续 Whisper 特征与离散语义 Token 同帧相加后送入共享底层，再由并行 Text Head 与 Audio Head 分别预测文字与语音离散码流。*

<a name="sec-22-6-1"></a>

### 22.6.1 同帧相加融合机理与标本 `#14` 精确核验

把连续特征与离散语义码对齐到相同的 **`12.5 Hz`（`80 ms/帧`）** 节拍后，第 $t$ 帧送入语言主干的复合输入向量写作：

$$
\mathbf{x}_t = \mathrm{Proj}_{4\times}\!\big(\mathrm{Concat}(\mathbf{h}_{4t}^{\mathrm{whisp}}, \dots, \mathbf{h}_{4t+3}^{\mathrm{whisp}})\big) + \mathbf{E}_{\mathrm{vq}}\!\big[z_t^{\mathrm{sem}}\big] \in \mathbb{R}^{3584} \tag{22-9}
$$

其中，$\mathbf{h}_{4t..4t+3}^{\mathrm{whisp}} \in \mathbb{R}^{1280}$ 为 `50 Hz` `Whisper-large-v3` 编码器相邻 4 帧连续输出，拼接后的维度恰好为 `4 × 1280 = 5120`，经适配器 $\mathrm{Proj}_{4\times}$ 线性/非线性映射至 `3584` 维；$z_t^{\mathrm{sem}}$ 为复用的 `GLM-4-Voice`（`12.5 Hz / 16,384`）离散监督语义码，$\mathbf{E}_{\mathrm{vq}}[\cdot]$ 为其查表嵌入向量。同帧相加的最大收益是**完全不拉长序列长度**，既保留了 Whisper 连续隐态里的环境声、笑声与细腻韵律，又通过离散语义嵌入在输入层提前与输出端的 `12.5 Hz` 音频码本建立了锚点对齐。

对照随仓标本 [`14_kimi_audio_7b_config.json`](../assets/configs/specimens/14_kimi_audio_7b_config.json)，可以逐项印证上述每一处结构参数：

- **输入融合与双头分叉层号实锤**：配置中明确写出 `"use_whisper_feature": true`、`"kimia_adaptor_input_dim": 5120`（恰好等于 `4 × 1280`），主干为 `28` 层 `Qwen2.5-7B`（`hidden_size: 3584, intermediate_size: 18944, 28Q/4KV, rope_theta: 1e6`）；主干前段共享底层，自 **`kimia_mimo_transformer_from_layer_index: 21`** 起并行分叉出 **`kimia_mimo_layers: 6`** 层的独立音频解码支路，并设定 **`kimia_mimo_audiodelaytokens: 6`**（`6 × 80 ms = 480 ms` 文本领先音频延迟，让音频头在发声前先看清即将说出的文本语境）；
- **词表分域切分**：文本输出词表 `kimia_text_output_vocab: 152064`（对应 `kimia_token_offset: 152064`），音频输出词表 `kimia_audio_output_vocab: 16896`（含 `16,384` 有效声学语义码与 `num_audio_special_tokens: 512` 专属音频控制符），总嵌入表 `vocab_size: 168448`（即 `152,064 + 16,384`，音频输出头另含 `512` 个特殊控制槽构成 `16,896`），音频起止边界锁定在 `kimia_media_begin: 151661` 与 `kimia_media_end: 151663`；
- **三大工程实坑与边界**：① 如 §22.1.2 所述，标本 `#14` 顶层缺失 `model_type`，加载时必须指定 `trust_remote_code=True`；② `max_position_embeddings: 8192` 决定了单轮原生窗长约 `10 min` 纯音频，不适合小时级超长音频归档；③ 训练依赖超过 **`1,300 万小时`** 音文持续预训（含单模态、双向 ASR/TTS 与音文交错）→ 多任务 SFT → 独立 Chunk-wise Flow Matching（约 `300 ms` 分块流式发声），推理时维护连续 Whisper 与离散 VQ 双前端会增加额外前端显存与计算开销，且该模型为纯音频专用架构，不含原生视觉通道。

为了把本节与前两节的三类输入表征路线直观对齐，下表用同一段 **`4.0 s` 语音（`B=1`）** 走完四套代表架构进入 LLM 主干前的精确张量形态变化：

| 代表模型 | 原始特征 / 码本形态（`4.0 s`） | 前端变换与折叠机制 | 进入 LLM 主干的精确张量 `(B, T, D)` | 有效帧率 |
| :--- | :--- | :--- | :---: | :---: |
| **`Qwen3-Omni`** | `128-Mel` `(1, 128, 400)` @ `100 Hz` | `AuT` 3 层 Conv2D（`8×`）+ `32L` Transformer | `(1, 50, 2048)` | `12.5 Hz` |
| **`Step-Audio-2-mini`** | `128-Mel` `(1, 128, 400)` @ `100 Hz` | 冻结 `25 Hz` 连续编码器 + `stride=2` 卷积适配器 | `(1, 50, 3584)` | `12.5 Hz` |
| **`Kimi-Audio-7B`** | Whisper `50 Hz` `(1, 200, 1280)` + VQ `(1, 50)` | 连续 `4×` 拼维 `5120 → 3584` 与 VQ 嵌入逐帧相加 | `(1, 50, 3584)` | `12.5 Hz` |
| **`MiMo-Audio-7B`** | `8-RVQ` `(1, 100, 8)` @ `25 Hz`（展平 `800` 码） | `6L` Patch Encoder 折叠 `4` 帧 × `8` 码（`32:1`） | **`(1, 25, 4096)`** | **`6.25 Hz`** |

---

<a name="sec-22-7"></a>

## 22.7 超大规模稀疏专家旗舰：LongCat-Flash-Omni 与 Ming-Omni 家族

前面五节的模型激活参数多集中在 `3B` 到 `8B` 区间，已经能覆盖单卡到中小集群的主力需求。但如果把问题推向极限——**当团队拥有多卡算力，希望单一模型同时承接超大规模全模态世界知识、复杂跨模态推理与极低单 Token 推理算力，百亿乃至五千亿级稀疏混合专家（MoE）架构究竟是怎么设计的？** 本节对比国内两支极具代表性的开源稀疏专家旗舰：**`LongCat-Flash-Omni`**（`560B` 总参 / `27B` 激活，MIT）与 **`Ming-Omni / Ming-Flash-Omni`**（分模态专属 MoE 路由）。

<a name="sec-22-7-1"></a>

### 22.7.1 稀疏专家激活率与显存—算力不对称规律

在解读两大家族之前，先用一条极简算账公式标定稀疏 MoE 的物理本质：

$$
\eta_{\mathrm{act}} = \frac{P_{\mathrm{act}}}{P_{\mathrm{total}}}, \qquad M_{\mathrm{static}} \approx P_{\mathrm{total}} \cdot b_{\mathrm{dtype}} \tag{22-10}
$$

其中，$\eta_{\mathrm{act}}$ 为单 Token 前向计算激活率，$P_{\mathrm{act}}$ 为每步实际参与矩阵乘的参数量，$P_{\mathrm{total}}$ 为整机静态权重总参数量，$M_{\mathrm{static}}$ 为全部权重驻留显存的静态下界字节数（不含 KV Cache 与中间激活）。

![图 13-9 稀疏混合专家（MoE）全模态模型总参数量与单步激活参数量对比](../figures/fig23_ch04_moe_active_params.png)

*图 13-9 直观对照稀疏专家全模态模型的总权重体量与单步有效激活量：推理吞吐与算力主要由激活参数主导，但多卡显存采购门槛仍由静态总参数量锁死。*

这条公式与图 13-9 共同揭示了 MoE 全模态架构的核心两面性：**推理 FLOPs 只看 $P_{\mathrm{act}}$，但买卡门槛死死锁在 $P_{\mathrm{total}}$**。以 BF16 为例，`Qwen3-Omni` 激活率约 `11%`（`3.3B / 30B`），`Ming-Flash-Omni` 为 `6.1%`（`6.1B / 100B`），`ZONOS3-Small` 为 `6.4%`（`3.9B / 61B`），而 `LongCat-Flash-Omni` 更是把激活率压到了 **`4.8%`**（`27B / 560B`）——计算量近似一个 27B 稠密模型，却把 560B 的知识容量装进了专家库。

对于计划自建稀疏 MoE 集群的工程团队，还必须额外算清一层**专家并行（EP）跨卡通信税**：当静态权重跨越 `8` 张或 `16` 张卡切分后，同一批输入里音频帧与文本帧触发的 Top-$K$ 路由必须经由 All-to-All 集合通信把隐藏向量派发至对应专家卡再汇总回原卡。如果在高并发实时语音流里出现热门专家挤兑，单张卡的局部算力就会拖慢整条 All-to-All 同步栅栏，这正是下文 `LongCat-Flash-Omni` 引入零计算专家以及 `Ming-Omni` 引入分模态专属路由器的深层系统动因。

<a name="sec-22-7-2"></a>

### 22.7.2 LongCat-Flash-Omni：560B / 27B 零计算专家与六阶段课程

> **3 秒骨架锚定卡 · LongCat-Flash-Omni（`arXiv:2511.00279`，MIT）**：`音视高效感知编码器 → LongCat-Flash ScMoE (560B 总参 / 27B 激活，含零计算专家) → 六阶段渐进多模态课程 → 实时音视理解与语音对话`。

美团团队开源的 **`LongCat-Flash-Omni`**（`arXiv:2511.00279`，代码与权重均为 **MIT** 许可）是当前开源界总参数规模最庞大的全模态稀疏专家标杆之一。如图 13-10 所示，它在稀疏 MoE 上动了两根非常鲜明的工程骨头：

![图 13-10 LongCat-Flash-Omni 560B 总参 / 27B 激活快捷连接稀疏专家（ScMoE）全模态架构原图（PF-127）](../figures/papers/tier1/PF-127.png)

*图 13-10 源自 Meituan LongCat Team（`meituan-longcat/LongCat-Flash-Omni`，MIT，PF-127），展示其将音频与视觉感知编码流接入 560B/27B Shortcut-Connected MoE（ScMoE）主干，并同步衔接实时语音生成与多模态交互流水线的架构全貌。*

第一根骨头是 **`Shortcut-Connected MoE（ScMoE）` 叠加零计算专家（Zero-Computation Experts）**。常规 MoE 在每个 Transformer 块里强制所有 Token 都穿过固定数量 $K$ 个真实 FFN 专家；但在长达数分钟的音频流与视频流里，大量静音帧、稳态背景噪音与重复画面帧根本不需要消耗重型专家算力。`LongCat-Flash` 在专家池中专门预留了不执行 FFN 矩阵乘的“零计算专家”，路由器会把简单冗余的多模态 Token 自动分流给零计算专家直接走快捷连接跳过，把宝贵的 `27B` 激活算力集中砸在语义转折、说话人切换与复杂推理帧上，从而实现真正的跨模态动态算力分配。

第二根骨头是面向超大规模 MoE 的**六阶段渐进多模态课程训练**：从纯文本基座出发，分步完成感知对齐、模态扩充、长上下文扩展、联合全模态预训练、多任务指令微调与实时交互偏好对齐，避免 560B 路由网络在多模态初期失稳。在公开全模态基准上，`LongCat-Flash-Omni` 取得了 **`OmniBench 61.38%`**、**`WorldSense 60.89%`** 以及 **`Video-MME（含原生音频）78.2%`** 的强劲成绩。需按实录标明边界：其内部音视编码器逐层细粒度维度、各阶段具体学习率与精确单卡 SKU 延迟表在公开摘要中未完全披露；且 `560B` 总权重在 BF16 下静态占用超过 `1.1 TiB` 显存，即便经 4-bit 量化仍需多卡 `8×A800/H800` 集群配专家并行（EP）承载，属于典型云端大集群旗舰。

<a name="sec-22-7-3"></a>

### 22.7.3 Ming-Omni 与 Ming-Flash-Omni：分模态专属 MoE 路由与 MingTok

> **3 秒骨架锚定卡 · Ming-Omni / Ming-Flash-Omni（`arXiv:2506.09344` / `arXiv:2510.24821`）**：`Whisper 风格音频前端 (128-Mel → Conv1d+MLP ~25 Hz) + 动态视觉 → Ling-lite (16.8B/2.8B) 或 Ling-Flash-2.0 (100B/6.1B) 配分模态专属 MoE 路由器 → 冻结 Thinker 并行外挂音频与图像生成头`。

在通用稀疏 MoE 中，音频、文本与视频如果共用同一套线性路由器，极易出现**大流量模态压制小模态**的病灶——一条音视频流里视觉 Token 占比往往高达 `90%` 以上，共享路由器很快会被视觉分布主导，导致文本与语音专家路由偏移。蚂蚁集团 inclusionAI 团队的 **`Ming-Omni`**（`arXiv:2506.09344`）与升级版 **`Ming-Flash-Omni`**（`arXiv:2510.24821`）直接把手术刀落在了路由器上。

![图 13-11 Ming-Omni 分模态专属 MoE 路由器（Modality-Specific Routers）与冻结主干外挂生成头架构原图（PF-38）](../figures/papers/tier1/PF-38.png)

*图 13-11 源自 AI 等人（`arXiv:2506.09344`，Fig. 2，CC BY 4.0，PF-38），呈现 Ming-Omni 为文本、音频与视觉分别配置独立门控路由器以消除跨模态专家挤兑，并在第二阶段彻底冻结理解主干并行训练生成头的工程路线。*

如图 13-11 所示，Ming 家族的三项核心架构设计极为清晰：

1. **清晰的代际规模阶梯**：初代 **`Ming-Omni`** 依托 `Ling-lite` 底座（**`16.8B` 总参 / 约 `2.8B` 激活**），验证了单卡到双卡可运行的轻量稀疏全模态路线；二代 **`Ming-Flash-Omni`** 升级至 `Ling-Flash-2.0` 底座（**`100B` 总参 / `6.1B` 激活**），在保持低激活成本的同时大幅抬升多模态理解与复杂视觉语音推理天花板；
2. **分模态专属路由器（Modality-Specific Routers）**：各层共享底层的稀疏专家库，但为文本、音频与图像/视频分别配置独立的门控投影矩阵 $\mathbf{W}_g^{(m)}$ 与分模态负载均衡损失。如此一来，视觉大流量既不会挤占语音的路由权重，又能让跨模态相似概念在共享专家层实现知识迁移；
3. **两阶段冻结主干并行生成与 `MingTok` 统一表征延伸**：Stage 1 完成从 `8K` 到 `24K` 的多模态感知渐进预训练、指令微调与 `D-GRPO / U-DPO` 对齐；到了 Stage 2，**彻底冻结 Ling Thinker 全部权重**，并行且互不干扰地独立训练外部 BPE 语音生成头与 DiT 图像生成头，实现理解能力严格零回退。在此基础上，同系 **`Ming-UniAudio / MingTok-Audio`**（`arXiv:2511.05516`，代码 MIT / 权重 Apache-2.0）进一步探索了 **`50 Hz` 统一连续语音表征（`MingTok`）**，用一套高保真连续表征同时支撑语音理解、语音生成与语音编辑（论文报告 Seed-EN 重建 PESQ `4.04`、SIM `0.96`、STOI `0.98`，原表未单标宽/窄带后缀）。它的工程边界在于：`100B` 版本同样面临静态多卡权重门槛，且原版 `24K` 上下文窗口在超长小时级录音场景中逊于百万窗体系。

---

<a name="sec-22-8"></a>

## 22.8 混合线性音频 MoE 与闭源商业坐标：ZONOS3-Small、GPT-4o 与 Gemini Live

在合上上篇之前，我们补齐最后两块重要拼图：一是把 `Gated DeltaNet` 混合线性注意力与 `Latent MoE` 结合到开源音频大模型里的最新坐标 **`ZONOS3-Small`**；二是工程选型中避不开的商业闭源参照标尺 **`GPT-4o / gpt-realtime-2.1`** 与 **`Gemini 1.5 / 2.5 / 3.1·4 Live`**。

<a name="sec-22-8-1"></a>

### 22.8.1 ZONOS3-Small：开源 3:1 Gated DeltaNet + Latent MoE 坐标

> **3 秒骨架锚定卡 · ZONOS3-Small（`Zyphra/ZONOS3-Small`，Apache-2.0）**：`16L 上下文压缩编码器 (2× 参考 / 8× 理解) + ZAC 1 (15 fps, 10 cb, 44.1 kHz) → 48L (36L Gated DeltaNet + 12L Global Attn) Latent MoE (61B 总参 / 3.9B 激活，256 专家选 8) + 40,960 SuperBPE`。

Zyphra 开源的 **`ZONOS3-Small`**（Apache-2.0）为开源社区提供了一份极高透明度的“混合线性注意力 + 潜空间稀疏专家”参考坐标。它的四根差异骨头非常值得系统工程师关注：

![图 13-12 3:1 Gated DeltaNet 混合线性注意力与全注意力交错结构示意](../figures/svg/svg_ch06_gated_deltanet.svg)

*图 13-12 展示在 3:1 混合主干中，每 4 层以 3 层定长状态的 Gated DeltaNet 线性注意力承载常规长程记忆，再以 1 层全精度全局注意力充当跨模态高保真检索锚点的结构原理。*

- **潜空间路由 Latent MoE**：总参 `61B`、每步激活仅 **`3.9B`**（`256` 专家每步激活 `8` 个），但路由计算并非在全宽 `2560` 维执行，而是压缩到 **`640` 维潜空间**完成门控分发，显著降低了高频音频流下的路由访存开销；
- **`3:1` 混合 Gated DeltaNet 主干**：`48` 层主干由 **`36` 层 Gated DeltaNet**（`12` Q/K 头、`24` V 头）与 **`12` 层全注意力（Global Attention）**按 `3:1` 交错编排，叠加 Attention Residuals，在开源权重中实战落地了第 12 章推导的定长白板+全精度检索锚点混合范式；
- **全宽带 `44.1 kHz` 编解码与双倍率输入压缩**：输出采用 `Zyphra Audio Codec 1（ZAC 1）`（`15 fps`、`10` 码本、直接覆盖 `44.1 kHz` 全频带音质），输入则由 `16L` Transformer 编码器按任务切换压缩率——参考克隆音色用 `2×` 保留高保真声纹（支持最长 `240 s` 跨片段参考），ASR 与通用理解用 `8×` 提速 `1.29×`；
- **透明预训配方**：文本使用 `40,960` 词表 SuperBPE，基于 `Muon + AdamW` 混合优化器与 Warmup-Stable-Decay（WSD，末 `20%` 衰减）完成了 **`269,000` 步 × `12M` Token/步（总计约 `3.23T` Token）** 的大规模统一预训练（含 `35%` 文本与覆盖 `100+` 主语种的多语语音）。需按实录标明边界：单卡具体延迟与各损失通道权重在公开卡中未单列，端侧部署需转向同族轻量模型。

从显存缩放角度看，`3:1` 混合架构在长音频流下的渐近 KV 显存缩减率非常直观：

$$
\gamma_{\mathrm{kv}}^{\mathrm{hybrid}} = \frac{L_{\mathrm{attn}}}{L_{\mathrm{attn}} + L_{\mathrm{gdn}}} = \frac{12}{12 + 36} = \frac{1}{4} = 25\% \tag{22-11}
$$

其中，$\gamma_{\mathrm{kv}}^{\mathrm{hybrid}}$ 为混合架构相对同层数纯全注意力 Transformer 的随序列长度线性增长部分 KV 显存比例，$L_{\mathrm{attn}} = 12$ 为全注意力层数，$L_{\mathrm{gdn}} = 36$ 为定长状态矩阵的 Gated DeltaNet 层数。这意味着在长达数十分钟的连续音频流中，随时间线性膨胀的动态 KV 显存被直接压减了 **`75%`**，而那 `12` 层全注意力则继续兜住长程精确回指与跨说话人身份检索，避免纯线性模型在密集音频流中被新帧冲刷掉早期指令。

<a name="sec-22-8-2"></a>

### 22.8.2 闭源商业坐标：严守公开边界与可验证实测

工业选型时，开源自建集群常须与云端闭源实时 API 对照。为了防止技术文档沦为传闻拼凑，下表严格区分**官方一手公开实测事实**与**未公开内部结构边界**（实时商业定价与 API 退市日历因月度变动频繁，统一剥离至 Layer-4 生态台账，不写入正文）。

| 闭源商业体系与一手文献 | 官方公开实测能力与协议特征 | 严守边界：公开资料未披露项 | 公开实测天花板与工程使用边界 |
| :--- | :--- | :--- | :--- |
| **`GPT-4o`（`arXiv:2410.21276`）与现役 `gpt-realtime-2.1`** | 官方 System Card 确认单一端到端多模态网络（非 ASR+LLM+TTS 三段级联）；实测语音响应平均 **`320 ms`**、最低 **`232 ms`**；具备原生副语言感知、情绪韵律控制与实时函数调用；现役实时对话接口已迭代至 `gpt-realtime-2.1` | 音频编码器结构、内部音频帧率、是否采用 Thinker–Talker 双脑解耦、总参数与激活参数、完整训练语料与超参均**未公开** | 无法外挂私有声学热词树；原始音频出境受金融/医疗数据主权约束；高并发长通话面临多轮历史音频前缀复利计费压力 |
| **`Gemini 1.5`（`arXiv:2403.05530`）、`Gemini 2.5`（`arXiv:2507.06261`）与 `Gemini 3.1 / 4 Live`** | 稀疏 MoE 底座配 `1M–2M` 超长上下文；公开 API 音频计费/表征速率为 **`32 tok/s`**（Live 实时流常见基线 **`25 tok/s`**）；`1.5` 单次原生支持 **`9.5 h`** 音频；`Gemini 4 Live` 公开首声延迟约 **`0.39 s`**，且对话 Live 与同传 `translate` 为独立分立模型 | 声学编码器细节、多模态路由具体配比、内部音频生成声码器结构与完整后训练配方均**未公开** | 公开长音频基准 `BLAB`（`arXiv:2505.03054`）实测显示，在均长 `51 min` 录音的精确秒级定位子任务上 F1 仍仅 **`3.02`**，说明“窗够长”不等于“长程秒级精确定位已解决” |

用 10 秒心算就能验证 `Gemini 1.5` 的 `9.5 h` 音频上下文换算关系：

$$
N_{\mathrm{gem}} = 9.5 \times 3{,}600\ \mathrm{s} \times 32\ \mathrm{tok/s} = 1{,}094{,}400\ \mathrm{tok} \approx 1.09\mathrm{M}\ \mathrm{tok} \tag{22-12}
$$

其中，$N_{\mathrm{gem}}$ 为 9.5 小时连续音频按公开 `32 tok/s` 速率换算得到的上下文总 Token 数。这组直观换算再次印证了一个贯穿全书的物理法则：无论是开源的 `AuT 6.25 Hz`、`MiMo 32:1 Patch`，还是闭源的百万上下文体系，全模态理解架构进化的第一条硬轴始终是**在保住关键声学与副语言分辨率的前提下，用最克制的帧率换取最长的有效记忆与最低的推理延迟**。

在部署决策时，闭源接口与开源集群的工程分水岭不仅在于单次延迟数字，还体现在三个长期运维约束上：第一是**前缀可控性与热词注入**，开源 Thinker 可以直接在系统提示词或编码器浅融合层挂接企业私有专名词典，并自行锁定模型版本哈希防止静默行为漂移；第二是**音画隐私与合规边界**，金融客服、医疗问诊与政企会议录音往往要求音频不出机房，这是自托管 `Qwen3-Omni`、`Step-Audio 2`、`MiMo-Audio` 或 `LongCat-Flash-Omni` 的刚性前提；第三是**高并发成本曲线**，低并发原型期调用闭源 API 无需支付固定 GPU 保底租金，但当峰值并发突破百路、单通电话动辄十几分钟时，商业 API 按音频分钟叠加多轮历史前缀复利计费的账单会迅速反超自建集群。

下表汇总本章（上篇）全部八大前沿体系的核心差异骨头、硬件落位与边界，便于和下篇端侧轻量家族无缝拼接：

| 上篇前沿体系 | 架构路线与核心差异骨头 | 典型激活 / 总参 | 音频输入帧率 | 典型集群或单卡落位 |
| :--- | :--- | :---: | :---: | :--- |
| **`Qwen-Omni` 四代** | Thinker–Talker 双脑解耦 + `AuT` `12.5→6.25 Hz` + `Spatial AuT` + `3:1` GDN | `3.3B / 30B`（`3`）至稀疏混线 | `25 → 12.5 → 6.25 Hz` | 单卡 `A800`（`W4A16` 或 `disable_talker`）至多卡 |
| **`Audio Flamingo 3 / Next`** | 弃 XATTN 改 `AF-Whisper` + 30 min 序列并行 + 按需 `<think>` LoRA | `~8B` 稠密 | `25 Hz` | 单卡 `24–80 GiB`（30 min 须多卡 SP） |
| **`Step-Audio 2 / R1.5`** | 冻结连续输入 + `+6.6K` 离散输出 + 原生 Web/Audio Search + Rubric RLHF | `~8B`（mini） / `~33B`（R1.5） | `12.5 Hz` | 单卡 `24–80 GiB`（`R1.5` 权重闭源） |
| **`MiMo-Audio`** | `32:1` 离散 Patch 折叠 + 亿小时预训涌现零微调 Audio ICL | `~8.2B` 稠密 | `6.25 Hz` | 单卡 `24–80 GiB`（窗限 `8,192`） |
| **`Kimi-Audio`** | 连续 Whisper + 离散 VQ 同帧相加 + 共享底层（`L0–L21`）双并行头 | `~7B+` 稠密 | `12.5 Hz` | 单卡 `24–80 GiB`（纯音频，无视觉） |
| **`LongCat-Flash-Omni`** | `560B/27B` ScMoE 含零计算专家 + 六阶段渐进多模态课程 | `27B / 560B` | 音视多流 | 多卡 `8×A800/H800` 专家并行集群 |
| **`Ming-Omni / Flash`** | 分模态专属 MoE 路由器 + Stage 2 冻主干并训生成头 + `MingTok` | `2.8B/16.8B` 或 `6.1B/100B` | `~25 Hz`（`MingTok 50 Hz`） | 双卡至多卡集群（`24K` 原生窗） |
| **`ZONOS3-Small` & 闭源标尺** | `61B/3.9B` Latent MoE + `3:1` GDN；`GPT-4o / Gemini Live` 商业坐标 | `3.9B / 61B`（闭源未公开） | `15 fps` / `25–32 tok/s` | 多卡开源部署或云端实时 API |

到此，我们已经拆完了双脑稀疏专家、30 分钟长窗课程、冻结连续加搜索工具、32:1 离散折叠、双路逐帧相加与百亿稀疏路由等前沿重型旗舰。但在真实生产中，更多团队手里没有 `8×A800` 集群，而是只有一张 `24 GiB` 消费卡、一部仅有 `2–3 GiB` 可用显存的智能手机，或者一条绝对不容许纯文本智商掉半点的核心业务红线。接下来的[第 14 章 · 全模态理解主干剖析（下）：端侧轻量、防遗忘隔离与单流演进](25_omni-thinker-flagships-edge-selection.md)将带着同样严谨的标本核验尺，解剖另一半同等精彩的端侧轻量、隔离式 LoRA 与单流原生架构，并给出全卷 15 强的终极横向大表与工程选型决策树。

---

<a name="sec-22-9"></a>

## 22.9 本章配套思考与实践题

> 下方题干覆盖 `config.json` 黄金字段反推、KV 显存与帧率算账、注意力缩减基线辨析、多阶段训练防崩溃与稀疏专家选型。完整分步解答与数值核验对应 Vol.7 独立习题卷 `ex13`。

- <a id="q-e13-01"></a>**`E13-01`（`hidden_size` 与 `head_dim` 解耦 KV 算账）**：打开仓内标本 [`01_qwen3_omni_config.json`](../assets/configs/specimens/01_qwen3_omni_config.json) 与 [`02_qwen2_5_omni_config.json`](../assets/configs/specimens/02_qwen2_5_omni_config.json)。分别计算两代 Thinker 主干在 BF16 下单 Token 的 KV Cache 占用（单位 `KiB/tok`），并计算一段 `15 min` 纯音频（`Qwen2.5` 按 `25 Hz`、`Qwen3` 按 `12.5 Hz`）在两代模型中的纯音频 KV 总显存之比。
- <a id="q-e13-02"></a>**`E13-02`（三类真实配置文件排雷诊断）**：现有一段加载推理脚本，依次尝试加载 `Qwen3-Omni`、`Audio Flamingo 3` 与 `Kimi-Audio-7B` 三个模型，上线后分别出现三类现象：① `Qwen3-Omni` 无报错输出却完全答非所问；② `Audio Flamingo 3` 回答准确但吞吐比同规模 7B 慢 `7×`；③ `Kimi-Audio-7B` 在初始化阶段直接抛出 `Unrecognized model`。请结合标本 `#01/#02/#10/#14` 的精确字段名给出逐条根因定位与最小修复语句。
- <a id="q-e13-03"></a>**`E13-03`（`MiMo-Audio` 注意力缩减基线辨析与上下文风险）**：某技术评审报告称“`MiMo-Audio` 的 `32:1` 折叠使其相对 `Qwen2.5-Omni (25 Hz)` 降低了 `1,024×` 自注意力计算量，且因 Tokenizer 标注 `131,072` 长度可直接处理 5 小时单段录音”。请用式 (22-8) 与标本 `#15` 及其 `tokenizer_config.json` 的实测字段，逐条指出该评审报告中的两处错误，并给出正确数值。
- <a id="q-e13-04"></a>**`E13-04`（词表偏移与多阶段训练防污染推演）**：对照标本 [`13_step_audio_2_mini_config.json`](../assets/configs/specimens/13_step_audio_2_mini_config.json) 与 [`14_kimi_audio_7b_config.json`](../assets/configs/specimens/14_kimi_audio_7b_config.json)，分别计算两款模型在原有 `Qwen2.5-7B` 文本词表之外新增的音频相关槽位数，并解释为何 `Step-Audio 2` 必须在 Stage 2 用 `128B 文 + 128B 音` 保持 `1:1` 均衡联训且全程冻结输入音频编码器。
- <a id="q-e13-05"></a>**`E13-05`（单卡 `1×A800-80GB` 部署边界设计）**：某团队计划在单卡 `1×A800-80GB (sm_80)` 上部署 `Qwen3-Omni-30B-A3B-Instruct` 承担 12 路并发客服质检（每路含 `8 min` 录音，仅需输出结构化 JSON 质检文本，不发声）。请按 §22.1 与 §22.2 的显存账，说明为何默认 BF16 整机加载会触发 OOM，并给出两条必须同时启用的合规优化措施（明确指出为何在 `sm_80` 上不启用原生 FP8）。
- <a id="q-e13-06"></a>**`E13-06`（长录音定位与闭源/开源边界审题）**：业务需对每日上千条 `45 min` 播客执行“精确到秒级的广告插播时段定位与内容摘要”。请分别评估 `Audio Flamingo Next`、`Qwen3.5-Omni` 与闭源 `Gemini 1.5/2.5` 的上下文容纳能力与公开定位边界，并解释为何不能仅凭“上下文窗达百万 Token”就直接认定秒级定位任务已达标。

---

## 延伸阅读与核心文献

1. **Qwen-Omni 四代双脑稀疏专家演进**：Xu, J. et al. (2025), *Qwen2.5-Omni Technical Report* (`arXiv:2503.20215`); Xu, J. et al. (2025), *Qwen3-Omni Technical Report* (`arXiv:2509.17765`); Qwen Team (2026), *Qwen3.5-Omni Technical Report* (`arXiv:2604.15804`); Qwen Team (2026), *Qwen3.8-Omni: Towards Native Omni-Modal Agents* (`arXiv:2609.25611`).
2. **长音频理解与按需慢思考**：Kong, Z. et al. (2024), *Audio Flamingo* (`arXiv:2402.01831`); Ghosh, S. et al. (2025), *Audio Flamingo 2* (`arXiv:2503.03983`); Goel, A. et al. (2025), *Audio Flamingo 3: Advancing Audio Intelligence with Fully Open Large Audio Language Models* (`arXiv:2507.08128`); Ghosh, S. et al. (2026), *Audio Flamingo Next* (`arXiv:2604.10905`).
3. **连续/离散路线转折、Patch 折叠与双路融合**：Huang, A. et al. (2025), *Step-Audio* (`arXiv:2502.11946`); Wu, B. et al. (2025), *Step-Audio 2 Technical Report* (`arXiv:2507.16632`); StepFun Audio Team (2025), *Step-Audio-R1 Technical Report* (`arXiv:2511.15848`); StepFun Audio Team (2026), *Step-Audio-R1.5 Technical Report* (`arXiv:2604.25719`); Core Team et al. (2025), *MiMo-Audio: Audio Language Models are Few-Shot Learners* (`arXiv:2512.23808`); Ding, D. et al. (2025), *Kimi-Audio Technical Report* (`arXiv:2504.18425`).
4. **超大规模稀疏 MoE 与混合线性坐标**：Meituan LongCat Team (2025), *LongCat-Flash-Omni Technical Report* (`arXiv:2511.00279`); InclusionAI (2025), *Ming-Omni* (`arXiv:2506.09344`); InclusionAI (2025), *Ming-Flash-Omni* (`arXiv:2510.24821`); InclusionAI (2025), *Ming-UniAudio* (`arXiv:2511.05516`); Zyphra (2026), *ZONOS3-Small Model Card* (`Zyphra/ZONOS3-Small`).
5. **闭源商业坐标与长音频定位基准**：OpenAI (2024), *GPT-4o System Card* (`arXiv:2410.21276`); Gemini Team (2024), *Gemini 1.5* (`arXiv:2403.05530`); Gemini Team (2025), *Gemini 2.5* (`arXiv:2507.06261`); Ahia, O. et al. (2025), *BLAB: Brutally Long Audio Bench* (`arXiv:2505.03054`).
