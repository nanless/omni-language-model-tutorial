# 第 20 章 · 百万小时双轨音频清洗、多模态 Scaling Law 与分布式预训练引擎

🌐 **简体中文** ｜ [English](../chapters_en/20_data-pipelines-scaling-omni-pretraining.md)

> **卷四开篇定位与阅读导航**：卷三已经把实时语音助手的推理服务、异构量化与毫秒级打断回滚推到了硬件极限，但无论线上推理引擎多快，全模态大模型的听觉天花板早在原始录音进入训练集群之前就已经被锁定。本章系统打通双轨音频数据清洗与入库前 `JIT-17` 体检红线（§20.1）、八大旗舰全模态预训练课程全景对账与纯文本回放防遗忘动力学（§20.2），以及零黑盒多卡分布式预训练核心机理——`G33` 变长打包与 3D TMRoPE 边界复位、`FSDP2` 参数分片、`Ulysses` 与 `Ring Attention` 序列并行、混合精度主权重红线（§20.3）。
>
> - **双人群分流（`Skip-to-Delta`）**：熟悉纯文本大模型预训练、Lhotse 分桶与 `FlashAttention varlen` 的工程师，可速览 §20.1.1 的算力税核算，直奔 §20.1.2 的双轨清洗六维阈值、§20.1.3 的 `JIT-17` 防污染体检、§20.2.2 的八大旗舰解冻矩阵，以及 §20.3.2 的 `FSDP2` 与 `Ulysses / Ring` 音频 GQA 序列并行陷阱；零基础或偏算法读者建议按顺序精读全章，顺着真实录音从清洗、打包到多卡并行的全链条建立直觉。
> - **前置自检（3 问）**：① 为什么 12.5 Hz 与 50 Hz 音频帧率在长序列自注意力里相差 16 倍计算量？② 为什么 3D TMRoPE 把时间、高度、宽度三轴旋转位置绑定到每个多模态 Token（[第 12 章](18_omni-backbone-multicodebook-tmrope.md)）？③ 为什么纯语音流必须借助成熟纯文本语言底座热启动，而不是从随机权重开始硬训？
> - **时间预算**：速览双轨清洗阈值、八大旗舰矩阵与分布式选型表 **25 分钟** ｜ 完整精读全部公式推导、纯口算例与 `G33` 对拍 **70 分钟** ｜ 实跑 `g33_varlen_packing_tmrope_reset.py`、`toy08_data_collapse.py` 与 `Sim-09 / Sim-21` **30 分钟**。
> - **代码核与交互联动**：内置纯 NumPy 教学核 [`g33_varlen_packing_tmrope_reset.py`](../codes/kernels/g33_varlen_packing_tmrope_reset.py)（`G33`）与微玩具 [`toy08_data_collapse.py`](../codes/toys/toy08_data_collapse.py)（`Toy 08`），联动离线交互实验室 [Sim-09 多域温度混合与文本回放防遗忘实验室](../assets/readme/lab/sim09_data_mix_replay.html) 与 [Sim-21 变长打包掩码与格式沙盒](../assets/readme/lab/sim21_token_packing_mask_formats.html)。

某语音团队为了给 7B 全模态理解模型扩充十万小时中文数据，直接复用了公司语音合成部门打磨成熟的音频清洗管线：统一重采样至 `24 kHz`、先跑源分离剥离背景音乐、再按 `DNSMOS OVRL >= 3.0` 和“多人重叠超过 20% 即淘汰”两把硬刀层层筛净。训练收敛后，模型在安静播音室里的字错率确实漂亮地压进了 `2.5%`，但一上线真实业务便接连失灵：救护车警笛背景下的求助电话听不见警笛、多人会议里的插话抢答漏掉半数发言、`8 kHz` 窄带电话客服流识别率断崖下滑。

这桩一线工程事故暴露了音频数据工程的第一条分水岭：**用来训练发声与合成（TTS / Codec / Talker）的净音漏斗，和用来训练听觉理解（Thinker / ASR / 声景推理）的原声管线，在物理目标上恰好相反**。发声模型需要剥离一切干扰去学习纯净音色与稳定韵律，理解模型却必须在真实世界的警笛、伴奏、混响、电话窄带和多人交叠中保持听觉敏锐。把两者混在一条清洗流水线里，越干净的数据反而越容易把理解模型洗成“实验室耳聋”。本章从这道双轨分水岭出发，一路拆解到 8 大旗舰全模态预训练课程与多卡分布式训练的每一笔显存和通信细账。

> **最小操作指标盒（完整口径与四条音频评测红线见卷五评测专章）**
>
> - **数据规模与时长口径防重算**：不同语料子集常存在严格嵌套包含（例如 `WenetSpeech4TTS` 的 `Premium ⊂ Standard ⊂ Basic`），汇总总时长须按互斥分片相加，不可把嵌套档位直接求和；多版本语料（如 `YODAS v1` 与 `v3`）同样不可跨版累加。
> - **四层许可隔离与知情同意**：开源音频资产必须拆开核验“代码、权重、原始音频、衍生依赖”四层许可；标记 `[商用绿灯]` 表示允许商业闭源训练与部署，`[条件黄灯]` 表示须遵守署名、相同方式共享或来源条款，`[非商红灯]` 表示仅限非商研究或需额外商业授权。
> - **代理打分不等同于人工听测**：`DNSMOS` 与 `UTMOS` 仅作为粗筛代理分数，存在方差抖动与口音偏置；严苛门限会系统性误删轻声、耳语、儿童与低沉嗓音，清洗入库前必须抽听拒集。

### 本章核心符号速查

| 符号 | 含义与工程直觉 | 首次出现 |
|---|---|---|
| $f_r,\ f_{95},\ \mathrm{SNR}$ | 音频离散或连续特征帧率、95% 频谱能量截止频率与信噪比 | §20.1.1 |
| $\hat{q}_i,\ \tau_{\mathrm{dns}},\ \pi_c,\ \mathrm{Prec}$ | 含噪质量代理打分、质量放行门限、干净先验占比与入库纯度 | §20.1.2 |
| $s,\ b,\ r,\ s^*$ | 声学 4-gram Jaccard 相似度、LSH 分带数、每带行数与跃迁门限 | §20.1.3 |
| $\Delta\tau,\ \mathrm{SyncMargin},\ \rho_{\mathrm{real}},\ \sigma_\infty^2$ | 音画滞后时间、同步峰值边距、真人锚定占比与递归稳态方差 | §20.1.3 |
| $N_m,\ \gamma,\ \rho_{\mathrm{interleave}},\ T_{\mathrm{mix}}$ | 模态 $m$ 的 Token 数、长度衰减指数、ARIA 交错比与混合温度 | §20.2.1 |
| $\rho_{\mathrm{txt}},\ \Delta_\infty,\ H_{\mathrm{bi}}$ | 纯文本回放占比、稳态能力漂移上界与双模态调和均值 | §20.2.3 |
| $\mathrm{cu\_seqlens},\ \mathbf{M}_{\mathrm{pack}},\ (t, h, w)$ | 变长打包累计边界数组、块对角因果掩码与 3D TMRoPE 坐标 | §20.3.1 |
| $P,\ N_{\mathrm{gpu}},\ n_{\mathrm{kv}},\ B_{\mathrm{eff}}$ | 序列并行度或参数量、GPU 卡数、GQA 键值头数与有效全局批量 | §20.3.2 |

---

<a name="sec-20-1"></a>

## 20.1 帧率算力税、双轨音频清洗流水线与 `JIT-17` 体检红线

构建全模态底座的第一步，不是急着拉起百卡集群，而是先算清两笔源头账：一笔是音频序列长度压在 Transformer 自注意力上的算力账，另一笔是野生录音进入硬盘前的双轨质量与污染拦截账。

<a name="sec-20-1-1"></a>

### 20.1.1 帧率算力税与文本大模型热启动

自然语速下，人每秒大约说 `3～4` 个英文词或 `4～5` 个汉字，对应纯文本大语言模型（LLM）大约 `4～6` 个子词 Token。然而同样 1 秒声音经过神经编解码器或连续语音编码器后，往往变成 `12.5`、`25` 乃至 `50` 帧声学表示；若叠加 8 层残差向量量化（RVQ）并在时间维展平，单秒可膨胀到数百个 Token。设音频有效时长为 $D_{\mathrm{sec}}$（秒）、模型送入语言主干的音频帧率为 $f_r$（Hz），每个时间步包含 $Q_{\mathrm{eff}}$ 个展开后的音频 Token，则单条录音的序列长度 $L_{\mathrm{aud}}$ 与标准自注意力二次方计算量 $C_{\mathrm{attn}}$ 满足：

$$
L_{\mathrm{aud}} = Q_{\mathrm{eff}}\, f_r\, D_{\mathrm{sec}}, \qquad
C_{\mathrm{attn}}(L_{\mathrm{aud}}) \propto L_{\mathrm{aud}}^{2} = \left(Q_{\mathrm{eff}}\, f_r\, D_{\mathrm{sec}}\right)^{2}
\tag{20-1}
$$

式中 $D_{\mathrm{sec}}$ 为单条音频时长（单位秒），$f_r$ 为输入语言主干的音频帧率，$Q_{\mathrm{eff}}$ 为每帧展开的码本或并行槽位数，$L_{\mathrm{aud}}$ 为音频序列总长度，$C_{\mathrm{attn}}$ 为主干自注意力计算复杂度。

**15 秒心算帧率算力税**：面对一段 `60 s` 的客服录音（$Q_{\mathrm{eff}} = 1$），若帧率停在 `50 Hz`，序列长达 `3,000` Token；将帧率经步幅卷积压到 `12.5 Hz`（降为四分之一），序列缩短至 `750` Token，自注意力计算量直接缩减为 $(1/4)^2 = \mathbf{1/16}$；进一步采用 `6.25 Hz` 宏块折叠（如 `MiMo-Audio` 或 `Qwen3.5-Omni` 的 4 层步幅卷积下采样），序列压至 `375` Token，自注意力开销骤降 **`64×`**。

帧率膨胀不仅消耗算力，更带来严重的**语义信息密度稀释**。实证缩放律研究（`arXiv:2404.00685`）表明，用离散语音 Token 从零预训练语言模型时，每单位语义需要消耗远高于纯文本的计算量，在固定算力预算下，纯语音冷启动的最优模型参数量往往缩水数倍，且极难自发涌现复杂逻辑推理与代码能力。因此，现代全模态 Thinker 普遍放弃“纯语音从零硬训”，转向 **TWIST（`2305.13009`）与 AudioPaLM（`2306.12925`）奠定的热启动路线**：以已经消化数万亿纯文本 Token 的成熟语言主干作为语义大脑，通过低帧率音频编码器与轻投影器接入听觉，再辅以音文交错持续预训练。

![图 23-1：纯音频与纯文本预训练算力缩放税、固定预算下最优参数量缩水与文本初始化交错收益](../figures/fig155_ch09_scaling_laws_bit_penalty.png)

*图 23-1 直观对照了纯语音冷启动（红线）与纯文本热启动交错续训（青线）在相同算力下的损失斜率差距：把低帧率语义特征嫁接到成熟语言基座上，既绕过了早期算力缩放税，又保留了原生文本推理能力。*

<a name="sec-20-1-2"></a>

### 20.1.2 双轨音频清洗流水线：理解轨（Track-T）与净音轨（Track-S）六维分水岭

开篇“净音洗聋”事故的核心教训在于：**音频清洗从来不是单一流水线，而是按训练目标在入口就做物理分叉的双轨工程**。面向听觉理解、语音识别（ASR）、声景事件、音乐鉴赏与全双工感知的语料归入 **Track-T（理解原声轨）**；面向语音合成（TTS）、零样本音色克隆与神经声码器训练的语料归入 **Track-S（净音发声轨）**。两条轨道在六个核心技术维度上的工程门槛截然不同：

| 清洗维度 | Track-T（理解 / 声景 / 音乐 / 双工轨） | Track-S（Talker / TTS / 声码器净音轨） | 误将 Track-S 用于理解模型的实测后果 |
|---|---|---|---|
| **D1 · 采样率与有效带宽 $f_{95}$** | 主力 `16 kHz`（音乐与声景保留 `24/48 kHz`）；算 95% 能量截止频点 $f_{95}$，对电话窄带（$f_{95} < 3.8\ \mathrm{kHz}$）**打标保留**；剔除削波率 `> 1%`、直流偏置与反相坏档 | 源采样率门槛 `>= 24 kHz`（`Emilia2` 升至 `44.1 kHz`）；$f_{95} < 7.5\ \mathrm{kHz}$ 的假高清上采样直接淘汰；响度统一 `-23 LUFS` | 真实 `8 kHz` 电话客服与远场通话识别率大幅下滑 |
| **D2 · 背景音乐与环境事件** | **不经 `BS-RoFormer` / `UVR` 剥离伴奏**，完整保留警笛、哭声、掌声、车流与配乐；仅剔除纯静音或纯白噪（有效帧 RMS `< -50 dBFS` 占比 `> 85%`） | 强制经由源分离（`BS-RoFormer`，`2309.02612`）剥离背景配乐与环境底噪，确保纯人声干轨 | 警笛求助、环境事件定位与音乐理解能力遭到系统破坏 |
| **D3 · 多人重叠与说话人日志** | **刻意保留 `10%～45%` 重叠说话段**（会议、播客、插话），由 `pyannote`（`1911.01255`）或 `Sortformer`（`2507.18446`）生成毫秒级 `.rttm` 与多说话人转写 | 剔除多人重叠占比 `> 0%～20%` 的片段；按说话人聚类编号构建纯净单人音色克隆对 | 真实多人会议抢话与全双工用户插话场景识别失灵 |
| **D4 · VAD 切分与上下文窗口** | 经 Silero / FSMN-VAD 切分（`min_speech=250 ms`、`min_silence=400 ms`、`pad=150 ms`）；按连续语境拼接为 **`30 s～10 min` 长窗**并记全局时间偏移 | 严切 **`3～30 s` 单人完整韵律句**，保护句尾气口且不做跨句长窗拼接 | 模型患上 30 秒短时记忆受限症，失去跨分钟会议指代能力 |
| **D5 · 信噪比与质量代理门控** | **不做 `DNSMOS >= 3.0` 一刀切**；按估计 SNR 分层配比（高 `>= 15 dB` 占 `50%`、中 `5～15 dB` 占 `35%`、低 `< 5 dB` 占 `15%`），单列豁免高能量非语音事件 | 严格筛除 **`DNSMOS OVRL < 3.0`**（精品子集 `>= 4.0`）与 `SNR < 10 dB`，总时长留存常为 `20%～35%` | 漏斗一次性丢弃 `65%～80%` 真实野外声学分布与非语音事件 |
| **D6 · 伪标签过滤与幻觉硬阀** | **四道硬阀**：① Whisper 三阈值（`compression_ratio > 2.4`、`avg_logprob < -1.0`、`no_speech_prob > 0.6`）；② 物理语速（中文 `1.5～9.0` 字/s、英文 `1.0～6.0` 词/s）；③ 双 ASR 交叉核验（差异 `> 15%` 剔除）；④ 声景字幕核验（CLAP `< 0.22` 预警并拦截看图脑补伪字幕） | 采用 `WhisperX`（`2303.00747`）词级强对齐与标点韵律恢复；转写错配率 `> 3%` 直接剔除以防合成跳字复读 | 静音段复读套话（如“请点赞订阅”）被固化进理解主干权重 |

即便在需要严格筛净的 Track-S 净音轨中，质量代理门限也不能凭直觉一味拉高。`DNSMOS`（`2010.15258`）与 `UTMOS`（`2204.02152`）只是人类主观听感的含噪观测器：设一条音频的真实质量为 $q_i$，代理模型给出的打分为 $\hat{q}_i = q_i + \epsilon_i$（观测噪声 $\epsilon_i \sim \mathcal{N}(0, \sigma_q^2)$，典型抖动 $\sigma_q \approx 0.18$）。由正态分布对称性，单条样本跨过放行门限 $\tau_{\mathrm{dns}}$ 的概率等于标准正态累积分布函数 $\Phi\bigl((q_i - \tau_{\mathrm{dns}})/\sigma_q\bigr)$；结合进入质检前的真干净先验占比 $\pi_c$ 以及真干净（$y=1$）与噪声（$y=0$）两类的群体通过率 $\mu_1, \mu_0$，入库后的贝叶斯后验纯度为：

$$
\begin{aligned}
P(\hat{q}_i \ge \tau_{\mathrm{dns}} \mid q_i) &= \Phi\!\left(\frac{q_i - \tau_{\mathrm{dns}}}{\sigma_q}\right), \qquad
\mu_y(\tau_{\mathrm{dns}}) \triangleq \mathbb{E}\!\left[\Phi\!\left(\frac{q - \tau_{\mathrm{dns}}}{\sigma_q}\right) \;\middle|\; c = y\right], \\
\mathrm{Prec}(\tau_{\mathrm{dns}}) &= \frac{\pi_c\,\mu_1(\tau_{\mathrm{dns}})}{\pi_c\,\mu_1(\tau_{\mathrm{dns}}) + (1 - \pi_c)\,\mu_0(\tau_{\mathrm{dns}})}
\end{aligned}
\tag{20-2}
$$

式中 $\Phi(\cdot)$ 为标准正态累积分布函数，$\sigma_q$ 为代理打分器的随机测量抖动，$\tau_{\mathrm{dns}}$ 为放行阈值，$c \in \{0, 1\}$ 为真实干净标签，$\pi_c$ 为入闸前的干净先验比例，$\mathrm{Prec}(\tau_{\mathrm{dns}}) \in [0, 1]$ 为放行集里的真干净纯度。

**直观算账与退化极限**：一段真实质量 $q = 3.2$ 的温暖口语，在 $\sigma_q = 0.18$ 抖动下：门限守在 $\tau_{\mathrm{dns}} = 3.0$ 时，余量达 $+1.1\sigma_q$，过关率高达 **`87%`**；若强行将门限推高到 `3.5`，该样本跌至门限下方 $1.7\sigma_q$，过关率暴跌至不足 **`5%`**（超过九成半被误杀）。整批视角下（$\pi_c = 65\%$），门限从 `3.0` 提到 `3.5`，纯度仅微增 `3.5 pp`（`96.3% → 99.8%`），真干净召回却从 `95.1%` 断崖腰斩至 `56.0%`。检查退化极限：当 $\sigma_q \to 0^+$ 时式 `(23-2)` 退化为无误差硬门限；当 $\sigma_q \to \infty$ 时 $\mu_1 = \mu_0 = 0.5$，无论门限设多高都有 $\mathrm{Prec} \equiv \pi_c$，质量过滤彻底失效。

![图 23-2：双轨音频清洗漏斗与 DNSMOS 阈值误杀拐点示意图](../figures/svg/svg_ch11_data_funnel.svg)

*图 23-2 对比了进入清洗闸门后的逐级分流路径：Track-S 净音轨经源分离、说话人日志与 DNSMOS 筛净发声语料，而 Track-T 理解轨在源分离与高阈值质检前主动旁路分流，完整保留真实背景声与多人重叠段。*

![图 23-3：Emilia-Pipe 六阶段野生音频清洗漏斗存活率、残余噪声衰减与 DNSMOS 阈值扫描实测曲线](../figures/fig54_ch11_emilia_data_funnel.png)

*图 23-3（左）展示 `4,000` 条模拟野生音频经六级清洗后，SNR 从 `13.1 dB` 抬升至 `16.3 dB` 并稳态净留 `36.2%` 时长；（右）直观定位 $\tau_{\mathrm{dns}} = 3.0$ 的产出率-纯度甜点拐点（纯度达 `98.6%`），越过 `3.5` 后留存率断崖跌至 `4.2%`。*

**对比试听组 1：真实含噪削波与干净参考（试听前请调低音量）**。两轨共享导出增益 `1.46`（[清单](../codes/chapters/ch09/audio/MANIFEST.json)），直听削波配乐野生录音与清洗后单人净轨的质感反差：

| 试听链接（`16 kHz` 单声道） | 时长 | 听辨线索与声学实测 |
|---|---:|---|
| [ch09_wild_noisy_bgm_clipped.wav](../codes/chapters/ch09/audio/ch09_wild_noisy_bgm_clipped.wav) | `3.20 s` | `0.26–2.18 s` 人声受配乐与人群噪声掩蔽（SNR `-2.2 dB`，`0.92%` 削波）；`2.18–3.20 s` 纯背景噪 |
| [ch09_emilia_cleaned_speech.wav](../codes/chapters/ch09/audio/ch09_emilia_cleaned_speech.wav) | `1.92 s` | `0.00–1.92 s` 干净女声参考轨（SNR `44.5 dB`），对比辅音起音与共振峰清晰度 |

#### Case-03：双样本端到端闯关轨迹与双轨分流对照

将三类随仓真实录音送入双轨清洗流水线，可以清楚看到“净音轨淘汰的宝藏”如何被理解轨精准救回，以及真正无价值的纯噪与污染样本如何被双轨共同挡在库外：

| 闯关环节 | 样本 A · 配乐野生口语（双轨均救回） | 样本 B · 咖啡馆 `5 dB` 多人混音（双轨分叉） | 样本 C · 纯人群杂声 / 撞库搬运（双轨淘汰） |
|---|---|---|---|
| **原始输入资产** | [ch09_wild_noisy_bgm_clipped.wav](../codes/chapters/ch09/audio/ch09_wild_noisy_bgm_clipped.wav)（`3.20 s`，SNR `-2.2 dB`） | [hero_cafe_mix_snr5db.wav](../assets/audio/v2/hero/hero_cafe_mix_snr5db.wav)（`3.20 s`，真实咖啡馆多人混音） | [env_cafe_babble_real.wav](../assets/audio/real_voice/downloaded/env_cafe_babble_real.wav)（`4.00 s` 纯人群底噪）或疑似搬运评测集 |
| **Track-S 净音轨判定** | 经 `BS-RoFormer` 去配乐并切出单人净段（对照 [ch09_emilia_cleaned_speech.wav](../codes/chapters/ch09/audio/ch09_emilia_cleaned_speech.wav)），`DNSMOS >= 3.0` 放行入发声池 | 同类人声掩蔽无法靠源分离剥净，多人重叠超 `20%` 且 `DNSMOS < 3.0`，在 S4/S5 **直接淘汰** | 无主讲人声或命中声纹/13-gram 防污染黑名单，一票否决 |
| **Track-T 理解轨判定** | 原声轨保留配乐上下文并打标音乐+人声双事件，连同双 ASR 一致转写进入多模态理解池 | 旁路跳过源分离与高阈值 DNSMOS，保留原声并由说话人日志标注多说话人时间段，归入中低 SNR 抗噪理解池 | 纯无语义稳态白噪归入负样本限额抽样；命中评测集搬运黑名单的样本在两轨均作废 |
| **终态去向** | 写入顺序 `.tar` 分片并登记四层许可元数据 | Track-T 入库抗噪分片；Track-S 记入拒集日志备查 | 记入拒集审计清单，禁止进入任何训练分片 |

<a name="sec-20-1-3"></a>

### 20.1.3 声学去重、音画同步与入库前 `JIT-17` 数据体检红线

清洗完单条音频只是半程。百万小时互联网语料里潜伏着跨平台重编码搬运、同说话人跨训测泄露、音画口型错位以及许可传染四大暗礁。工业管线在写盘入库前，先用两套量化过滤算子扫雷，再用 **`JIT-17` 十七项入库体检表**逐条签收。

**（1）声学 MinHash LSH 去重与说话人互斥**：播客或短视频经 MP3/Opus 重编码或轻微掐头去尾后，文件字节哈希彻底失效。标准做法是将 `12.5～25 Hz` 首层语义 Token 切成重叠 4-gram 集合，计算 $K = b \cdot r$ 行独立 MinHash 签名，分成 $b$ 个频带、每带 $r$ 行：带内全部 $r$ 行同时碰撞（AND）的概率为 $s^r$，任意一带命中即判疑似重复（OR），由此得 S 形捕获概率与陡峭跃迁门限 $s^*$：

$$
P_{\mathrm{hit}}(s; b, r) = 1 - \left(1 - s^r\right)^b, \qquad
s^* \approx \left(\frac{1}{b}\right)^{1/r}
\tag{20-3}
$$

式中 $s \in [0, 1]$ 为两段音频语义 4-gram 集合的 Jaccard 相似度，$b$ 为 LSH 分带数，$r$ 为每带行数，$s^*$ 为捕获率跃迁至约 $1 - e^{-1} \approx 63\%$ 的门限。

**15 秒整数心算**：取 $r = 2, b = 4$。对相似音频（$s = 0.5$），带内 AND 将单带碰撞降为 $0.5^2 = 25\%$，4 带 OR 后全漏概率仅 $(3/4)^4 \approx 32\%$，总捕获率拉升至 **`68%`**；而对无关音频（$s = 0.1$），单带误撞仅 $1\%$，4 带 OR 后总误撞仍被压在约 **`4%`**。工业界常用总签名 $K = 128$ 的 **$b = 16, r = 8$**（$s^* \approx 0.71$），对近重复（$s = 0.80$）捕获率达 **`94.7%`**，对无关语音（$s = 0.30$）误删率仅 **`0.1%`**。但需注意：同一个人换一句新台词时 4-gram 重合度为 `0`，LSH 完全无法拦截，必须叠加声纹嵌入聚类（余弦相似度 $\ge 0.75$ 判定同人连边）执行**说话人互斥切分**，才能彻底阻断跨训测泄露。

**（2）音画时空同步过滤**：针对全模态视频语料，先用镜头切分工具拆开硬切，再以 `Synchformer`（`2401.16423`）在滞后搜索窗 $[-\tau_{\max}, \tau_{\max}]$ 内求视觉与音频特征的互相关均值及峰值显著度边距：

$$
\begin{aligned}
S(\Delta\tau) &= \frac{1}{T}\sum_{t=1}^{T} \frac{\langle \mathbf{v}_t, \mathbf{a}_{t+\Delta\tau}\rangle}{\|\mathbf{v}_t\|_2\,\|\mathbf{a}_{t+\Delta\tau}\|_2}, \\
\Delta\hat{\tau} &= \arg\max_{\Delta\tau \in [-\tau_{\max}, \tau_{\max}]} S(\Delta\tau), \qquad
\mathrm{SyncMargin} = S(\Delta\hat{\tau}) - \operatorname{median}_{\Delta\tau} S(\Delta\tau)
\end{aligned}
\tag{20-4}
$$

式中 $\Delta\tau = t_{\mathrm{audio}} - t_{\mathrm{video}}$ 为声音相对画面的滞后量（正值表示声音晚到），$\mathbf{v}_t, \mathbf{a}_{t+\Delta\tau}$ 为第 $t$ 帧视觉与平移后音频特征，$T$ 为有效重叠帧数，$\mathrm{SyncMargin}$ 为峰值相对全域中位数的显著度边距（常规门槛 $\ge 0.20$）。依据 ITU-R BT.1359 广播同步标准，合法强同步窗落在 $\Delta\tau \in [-45, +125]\ \mathrm{ms}$（声音早到超 `45 ms` 极易被察觉，晚到宽容至 `125 ms`）；离屏旁白即便偶发随机小峰，其 `SyncMargin < 0.20` 也会被准确分流至纯音频库。

**（3）入库前 `JIT-17` 十七项数据体检与去污染红线**：无论自采还是开源汇总，任何音频分片在写入 `.tar` 之前必须全部通过以下 17 项检查，避免训测泄露、合成捷径与许可污染：

| 检查分组（编号） | 必查项目与可量化放行门槛 | 失守后果与常见真实语料陷阱 |
|---|---|---|
| **A · 物理声学体检（`J01–J04`）** | `J01` 真实有效带宽 $f_{95}$ 核验；`J02` 削波率 `<= 1%` 与直流偏置清零；`J03` 双声道反相抵消检测；`J04` 时长与有效语音占比（纯静音 `> 85%` 剔除或限额留存） | 假高清上采样混入 Track-S 导致声码器高频发闷；反相双声道转单声道后人声近乎消失 |
| **B · 去重与防泄露（`J05–J08`）** | `J05` 声学 4-gram MinHash LSH 去重（`b=16, r=8`）；`J06` 文本 13-gram 与开源基准只读库查重（屏蔽 `LibriSpeech / GigaSpeech DEV·TEST / MMAU / VoiceBench`）；`J07` 声纹聚类互斥（余弦 `>= 0.75` 跨训测清零）；`J08` 说话人元信息切分核查 | 如直接训练 `Common Voice`（`1912.06670`）的 `validated.tsv` 会泄露 `dev/test` 说话人，须严格读取 `train.tsv`；`Clotho v2.1`（`1910.09387`）须先剔除跨划分重复 `sound_id` |
| **C · 伪标与防捷径（`J09–J13`）** | `J09` Whisper 三阈值拦截静音幻觉；`J10` 物理语速红线（中 `1.5～9.0` 字/s、英 `1.0～6.0` 词/s）；`J11` 双 ASR 交叉核验（差异 `> 15%` 剔除）；`J12` 声景字幕防看图脑补（CLAP + 声事件交叉）；`J13` **真实与合成声学可分性校验**（线性探针 AUC 过高时强制降权并加信道扰动） | `YODAS`（`2406.00899` / `2609.29448`）的 `manual` 字幕未经双 ASR 过滤不宜直入精调；若合成语音带有固定采样率滚降或统一静音头，模型会借合成声学捷径作弊 |
| **D · 账目与四层许可（`J14–J17`）** | `J14` 四层许可拆分审计（代码/权重/音频/依赖）；`J15` 子集互斥与嵌套算术对账；`J16` 音画 `SyncMargin >= 0.20` 与 ITU 同步窗检验；`J17` 拒集随机抽听 `>= 200` 条核验无口音/耳语系统误杀 | `WenetSpeech4TTS`（`2406.05763`）前三档严格嵌套（`Premium 945 h ⊂ Standard 4,056 h ⊂ Basic 7,226 h`），真实总计为 `Basic 7,226 h + Rest 5,574 h = 12,800 h` 不可四档相加；`Emilia`（`2407.05361`）原版含 `[非商红灯 · CC BY-NC]` 条款，商用须隔离选用 `Emilia-YODAS`（`2501.15907`，`[商用绿灯]`）；`AISHELL-4`（`2104.03603`）属 `[条件黄灯 · CC BY-SA 4.0]`；`VoxPopuli`（`2101.00390`）音频 `[商用绿灯 · CC0]` 而官方权重 `[非商红灯 · CC BY-NC]` |

<a name="sec-20-1-4"></a>

### 20.1.4 递归合成数据模型塌缩防线与 `Toy 08` 实跑对拍

大规模全模态预训练与口语对话补齐常常引入 TTS 合成语音。然而 Shumailov 等人（*Nature* 2024）证明的**递归合成模型塌缩（Model Collapse）**在声学韵律维度破坏力极强：低温或核采样每代都会削掉长尾抑扬（方差收缩系数 $\gamma_{\mathrm{dec}} < 1$），有限样本抽样均值又会向样本均值抱团（收缩系数 $1 - 1/n_{\mathrm{eff}}$），合并为单代衰减因子 $\alpha = \gamma_{\mathrm{dec}}(1 - 1/n_{\mathrm{eff}})$。如果每代数据池固定保留比例为 $\rho_{\mathrm{real}}$ 的原始真人锚定录音，其余 $1 - \rho_{\mathrm{real}}$ 由上一代模型合成，则第 $g$ 代韵律方差期望递推及稳态下界 $\sigma_\infty^2$ 为：

$$
\begin{aligned}
\mathbb{E}\!\left[\sigma_g^2\right] &= \rho_{\mathrm{real}}\,\sigma_0^2 + (1 - \rho_{\mathrm{real}})\,\gamma_{\mathrm{dec}}\!\left(1 - \frac{1}{n_{\mathrm{eff}}}\right)\mathbb{E}\!\left[\sigma_{g-1}^2\right], \\
\sigma_\infty^2 &= \frac{\rho_{\mathrm{real}}}{1 - (1 - \rho_{\mathrm{real}})\,\gamma_{\mathrm{dec}}\!\left(1 - 1/n_{\mathrm{eff}}\right)}\,\sigma_0^2
\end{aligned}
\tag{20-5}
$$

式中 $\sigma_0^2$ 为第 0 代真人语料的原始韵律方差（归一化取 `1`），$\rho_{\mathrm{real}} \in [0, 1]$ 为每代固定混入的真人锚定比例，$\gamma_{\mathrm{dec}} \in (0, 1)$ 为解码采样截断收缩率，$n_{\mathrm{eff}}$ 为有效独立采样规模，$\sigma_\infty^2$ 为迭代至无穷代后的稳态方差下界。

**15 秒整数心算**：设单代综合衰减 $\alpha = 0.80$（每代丢失 `20%` 韵律方差）。若完全不用真人锚点（$\rho_{\mathrm{real}} = 0$），第 1 代剩 `80%`，第 2 代剩 `64%`，**短短 3 代就跌到 $0.8^3 = 51.2\%$（直接腰斩）**，8 代跌至 `16.8%` 并最终归零；一旦每代固定混入 **`25%` 真人锚定录音**（$\rho_{\mathrm{real}} = 0.25$），稳态满足 $v = 0.25 + 0.75 \times 0.8\,v = 0.25 + 0.6\,v$，移项得 $0.4\,v = 0.25 \implies v = \mathbf{62.5\%}$，依靠凹曲线杠杆把韵律方差永久托在六成以上。

**实跑 `codes/toys/toy08_data_collapse.py` 精确对拍**：执行 `.venv/bin/python codes/toys/toy08_data_collapse.py --verify` 与 `--break pure_synth`，脚本在真实咖啡馆人声（`hero_zh_cafe_clean_3200ms.wav`，$\gamma_{\mathrm{dec}} = 0.85, n_{\mathrm{eff}} = 100$，综合单代衰减 $\alpha = 0.8415$）上完成 8 代短时谱递归重采样：
- **纯合成自喂（$\rho_{\mathrm{real}} = 0.00$）**：第 8 代理论方差跌至 **`25.14%`**，叠加高频滚降后的实测谱方差更是崩至仅剩 **`9.9%`**，听感彻底退化为沉闷单调的平直声；
- **`50%` 真人锚定（$\rho_{\mathrm{real}} = 0.50$）**：第 8 代理论稳态守住 **`86.33%`**，真实波形 8 代后的实测谱方差仍稳稳保持在 **`75.8%`**，完整保留高频辅音与抑扬起伏。

**对比试听组 2：真实语音 8 轮递归退化对照（试听前请调低音量）**。两轨源自同一真实英语语流，共享增益 `1.09`（[清单](../codes/chapters/ch09/audio/MANIFEST.json)）：

| 试听链接（`16 kHz` 单声道） | 时长 | 听辨线索与声学实测 |
|---|---:|---|
| [ch09_collapse_gen0_natural_prosody.wav](../codes/chapters/ch09/audio/ch09_collapse_gen0_natural_prosody.wav) | `2.56 s` | 第 0 代真实英语语流（$f_0$ 标准差 `44.2 Hz`），抑扬与高频辅音清晰 |
| [ch09_collapse_gen8_monotone.wav](../codes/chapters/ch09/audio/ch09_collapse_gen8_monotone.wav) | `2.56 s` | 8 轮无真人锚退化后音高塌缩发闷（$f_0$ 标准差跌至 `0.8 Hz`），`> 3 kHz` 高频近乎归零 |

![图 23-4：声学 MinHash LSH 碰撞 S 曲线阈值拐点与纯合成迭代 8 代基频方差塌缩及真人锚定稳态曲线](../figures/fig156_ch09_lsh_scurve_synthetic_collapse.png)

*图 23-4（左）标出 $b=16, r=8$ 在门限 $s^* \approx 0.71$ 处仍有约三分之一边缘重复漏网，工程需按目标召回率前移配置；（右）对照纯合成红实线 8 代跌至标准差 `50.1%`（对应方差 `25.1%`）与混入真人锚定后的稳态保护带。*

---

<a name="sec-20-2"></a>

## 20.2 八大旗舰全模态预训练课程全景与防遗忘回放动力学

洁净且通过 `JIT-17` 体检的双轨语料就位后，接下来要解决核心训练设计命题：为什么不能把音频编码器、投影器和 7B/30B 语言主干一把全解冻直接开训？全球主流八大旗舰各自采用了怎样的多阶段解冻配方与数据配比？

<a name="sec-20-2-1"></a>

### 20.2.1 为什么不能“一把全训”：模长冲击、模态淹没与自适应交错

如果把随机初始化的音频投影器直接接到已经收敛的纯文本大语言模型上，并从第 1 步就全参数解冻联合训练，现场通常会在几百步内遭遇两场雪崩。第一场是**投影器梯度冲击**：随机投影器输出的激活模长和方向与语言主干词嵌入完全失配，反向传播瞬间产生比常规文本训练大一个数量级的噪声梯度，迅速震碎主干原有的注意力键值几何结构。第二场是**阶段 1 纯 ASR 语义坍缩**：如果对齐阶段只塞入单一语音转写语料，投影器会把全部通道容量压成“语音到文字的直译器”，把笑声、叹气、背景警笛与音乐节拍统统滤掉。成熟的阶段 1 对齐必须固定冻结语言主干，仅以较高学习率（如 `1e-3` 至 `2e-4`）训练投影器，并采用类似 **`55%` ASR + `28%` 声景描述/事件 + `17%` 音乐与副语言**的多任务平衡配餐。

进入多模态联合续训后，还会面临**四模态 Token 数量极度失衡**的问题。一段 `10 s` 的有声视频里，文本转写仅约 `35` Token，`12.5 Hz` 音频占 `125` Token，而 `2 fps` 视频帧（每帧 `256` Token）独占 `5,120` Token——高达整条序列的 **`97%`**。按全局 Token 等权求交叉熵，静态背景图像块会瞬间淹没语音与文本。为此，先筛出当前批非空的活跃模态集 $\mathcal{M}_{\mathrm{act}}$，再对模态 $m$ 的每个 Token 乘以长度衰减权重 $N_m^{-\gamma}$，使该模态总话语权按 $N_m^{1-\gamma}$ 温和折中：

$$
\begin{aligned}
\mathcal{L}_{\mathrm{omni}}(\theta) &= \sum_{m \in \mathcal{M}_{\mathrm{act}}} \frac{\omega_m}{Z_{\mathrm{omni}}\, N_m^{\gamma}} \sum_{t \in \mathcal{I}_m}\bigl(-\ln \pi_\theta(x_t \mid x_{<t})\bigr), \\
\mathcal{M}_{\mathrm{act}} &= \{m \in \{\mathrm{txt}, \mathrm{img}, \mathrm{aud}, \mathrm{vid}\} : N_m > 0\}, \qquad
Z_{\mathrm{omni}} = \sum_{m \in \mathcal{M}_{\mathrm{act}}} \omega_m\, N_m^{1 - \gamma}
\end{aligned}
\tag{20-6}
$$

式中 $\mathcal{I}_m$ 与 $N_m = \lvert \mathcal{I}_m\rvert$ 分别为活跃模态 $m$ 的位置集合与 Token 数量，$\omega_m > 0$ 为任务先验权重（默认取 `1`），$\gamma \in [0, 1]$ 为长度衰减指数，$Z_{\mathrm{omni}}$ 为总权重归一化分母。

**直观算账**：在 `txt=35 / aud=125 / vid=5120` 的批次中，等权（$\gamma = 0$）时文本与音频合计话语权仅 `3%`；取工程主力 **$\gamma = 0.5$** 后，三者按 $\sqrt{N_m} \approx 6 : 11 : 72$ 分配权重，文本与音频话语权立刻抬升 **`6.4×`** 至 **`19.3%`**；而强行取 $\gamma = 1.0$ 时，一旦某批恰巧仅含 `2` 个带噪文本 Token，其单 Token 梯度会被放大上千倍引发震荡，因此生产首选 $\gamma = 0.5$。

此外，面向音文交错流式预训练，**Qwen3.5-Omni（`arXiv:2604.15804`）** 引入**自适应速率交错对齐（ARIA）**，按说话人瞬时语速 $r_{\mathrm{spk}}(k)$ 动态调整每段文本块对应的音频 Token 数量，并用截断上下界 $[\rho_{\min}, \rho_{\max}]$（典型 `[2.0, 6.0]`）同时防止快语速吞字与慢停顿卡死：

$$
\rho_{\mathrm{interleave}}(k) = \operatorname{clip}\!\left(\frac{f_r}{r_{\mathrm{spk}}(k)},\, \rho_{\min},\, \rho_{\max}\right), \qquad
n_{\mathrm{aud}}(k) = \left\lceil \rho_{\mathrm{interleave}}(k)\, n_{\mathrm{txt}}(k) \right\rceil
\tag{20-7}
$$

式中 $f_r$ 为音频帧率（如 `12.5 Hz`），$r_{\mathrm{spk}}(k)$ 为第 $k$ 个语块的瞬时语速（单位 Token/s），$n_{\mathrm{txt}}(k)$ 为该块文本子词数，$n_{\mathrm{aud}}(k)$ 为对应分配的音频 Token 数。快语速（`8 tok/s`）时下限 `2.0` 托底分辨率防吞字；极慢停顿（`1.5 tok/s`）时上限 `6.0` 截断等待窗，防止无限制阻塞。

<a name="sec-20-2-2"></a>

### 20.2.2 八大旗舰全模态预训练课程全景对账

纵观开源与工业界最具代表性的八大旗舰全模态系统，它们虽然共享“先稳桥接、再扩语料、守住文本”的底层规律，但在编码器是否冻结、交错粒度与发声隔离上分化出了鲜明的工程路线。我们先看 **Spirit LM（`arXiv:2402.05755`）** 奠定的词级交错预训练原型：它在同一条自回归序列中直接交替拼接文本词与对应语段的离散语音单元，让原本只认文字的语言主干借由上下文统计自然学会跨模态对齐与情感/韵律迁移。

![图 23-5：Spirit LM 词级音文交错预训练架构原图（出处：Nguyen et al., 2024, arXiv:2402.05755, Fig. 1(b)，许可协议：CC BY 4.0）](../figures/papers/tier1/PF-102.png)

*图 23-5 呈现了 Spirit LM 的连续交错训练范式：模型在共享词表与统一自回归损失下，顺着时间轴在文本词与离散语音单元（含 Expressive 变体的基频与风格单元）之间平滑切换，为后续大规模音文交错续训铺平了道路。*

在此基础上，现代旗舰沿三条极具反差的路径演进：

1. **Thinker–Talker 物理梯度隔离路线（`Qwen2.5/3-Omni`）**：独立从零预训练通用音频编码器 `AuT`（告别 Whisper `30 s` 固定窗束缚），在预训练全周期把 Thinker（语义理解）与 Talker（发声多码本）按阶段隔离——训练 Talker 时彻底冻结 Thinker，避免高频声学残差梯度反向冲刷核心语言权重；
2. **纯理解开源渐进解冻范本（`Audio Flamingo 3`）**：公开最透明的五阶段渐进解冻与扩窗路线——从仅训 MLP 投影器起步，依次解冻音频编码器、短窗全参联合、长窗扩展至 `10 min`，最后注入思维链与多轮对话，梯度曲线极其平稳；
3. **低帧率超大规模音文均衡涌现路线（`MiMo-Audio` 与 `Kimi-Audio`）**：`MiMo-Audio` 把 `25 Hz × 8` 码本折叠为 `6.25 Hz` 宏块，在 1 亿小时音频与 `52%` 纯文本回放的均衡续训中首次公开验证音频上下文学习（Audio ICL）涌现；`Kimi-Audio` 则在输入端把连续 Whisper 特征与 `12.5 Hz` 离散语义 Token 相加（既不拉长序列又保留副语言），在输出端拆出独立的文本头与音频头消除 Softmax 词表竞争。

下表将全部 **8 大旗舰**（`Qwen2.5/3-Omni`、`Step-Audio 2`、`MiMo-Audio`、`Kimi-Audio`、`Audio Flamingo 3`、`MiniCPM-o 4.5`、`Spirit LM`、`Moshi`）的预训练核心规格收束于同一口径下对账（未公开精确超参处如实标注，不做臆测）：

| 旗舰模型（一手出处） | 音频编码与帧率形态 | 多阶段冻结与解冻顺序 | 预训练核心损失 | 数据规模与纯文本回放 | 关键架构洞见与边界 |
|---|---|---|---|---|---|
| **`Qwen2.5 / 3-Omni`**（`2503.20215` / `2509.17765`） | `2.5` 为 `25 Hz` 编码器；`3` 启用独立 `AuT`（`20M h / 12.5 Hz`；注：`Qwen3-ASR 2601.21337` 升 `40M h / 12.5 Hz`，`Qwen3.5-Omni 2604.15804` 升 `40M h / 6.25 Hz`）+ 3D TMRoPE | `S0` 独立预训 `AuT` → `S1` 冻主干训编码与投影 → `S2` 全参四模态续训 → `S3` 长窗扩至 `32k`；**Talker 独立阶段冻结 Thinker** | Thinker 仅文本 CE（`3` 含 MoE 均衡辅损）；Talker 独立算多码本 CE 与声码重建 | `2.5` Stage 2 精确 `1.2T+` 多模态 Token（`800B` 图视 + `300B` 音 + `100B` 音视）+ 高比例纯文本回放；`3` 叠加 `20M h` AuT 预训与约 `2T` 全模态均衡混训 | 确立 Thinker 与 Talker 梯度防火墙的工业标配；MoE Thinker（`30B-A3B`）兼顾容量与低激活算力 |
| **`Step-Audio 2`**（`2507.16632`） | **永久冻结**音频编码器（`25 Hz` 经 `2×` 适配器压至 `12.5 Hz`）+ 语言主干 | 音频编码器全程冻结：`S1` 训适配器并渐进解冻主干 → `S2` 大规模音文交错续训 → `S3` 推理与检索工具微调 | 离散音频与文本混合自回归交叉熵（编码器声学空间零漂移） | 海量真实多域语音、合成交互与检索语料（报告总计 `1.356T` 级 Token，细项未全公开） | 证实永久冻结成熟音频编码器配合 `12.5 Hz` 适配器即可稳定支撑强对话与检索 |
| **`MiMo-Audio`**（`2512.23808`） | **Patch Encoder** 将 `25 Hz × 8` 码本 4 帧折叠为 **`6.25 Hz`** 宏步 + 统一主干 + Patch Decoder | `S1` Patch 压缩对齐 → `S2` 超大规模音文近 `1:1` 均衡全参续训（单步细目公开资料未披露） | 文本交叉熵 + Patch 级音频自回归预测联合损失 | **1 亿小时音频**（`2.6T` 文本 + `2.4T` 音频 Token，**纯文本回放 `52%`**） | 开源界首次以约半数纯文本回放实证亿小时预训练涌现 Audio ICL |
| **`Kimi-Audio`**（`2504.18425`） | **双输入相加**：连续 Whisper 特征 + `12.5 Hz` 离散语义 Token → `Qwen2.5-7B` → **输出并行双头** | `S1` 双路投影对齐 → `S2` 海量音文交错全参续训（主干 + 文/音双头）→ `S3` 并发流式生成微调 | 文本交叉熵 + 并行音频 Token 交叉熵（**独立双 Softmax 头**） | **`13,000,000 h`**（13M h）音频预训练语料 + 大规模纯文本回放 | 输入相加保副语言且不拉长序列，输出双头分离根除音文词表分母竞争 |
| **`Audio Flamingo 3`**（`2507.08128`） | `AF-Whisper`（语音/环境声/音乐联合）+ 2 层 MLP + `Qwen2.5-7B`（纯 Thinker） | 开源最透明 5 阶段：`S1` 仅 Proj（高 LR）→ `S2` 编码器+Proj → `S3` 短窗全参 `<= 30 s` → `S4` 长窗全参扩至 **`10 min`** → `S5` 思维链与多轮 | 全阶段统一自回归文本 Next-Token 交叉熵 | 千万级对齐语料 + `AudioSkills-XL (~10M)` + `LongAudio-XL`（细目以官方报告为准） | 渐进解冻与渐进扩窗教科书范本，跨阶段梯度平稳且纯理解聚焦度极高 |
| **`MiniCPM-o 4.5`**（`2604.27393`） | 视觉 `SigLIP2` + 听觉 `Whisper-medium`（`50 Hz` 经 `5×` 压缩至 **`10 Hz`**）+ `Qwen3-8B` + `25 Hz` 发声侧 | `S1` 视听编码与投影对齐 → `S2` 离线全参续训（编码器 `<= 0.1×` 差异化 LR）→ `S3` `1 Hz` TDM 全双工微调 | `1 Hz` TDM 交错序列文本 CE + 发声侧独立 TTS LM / 声码损 | 精选视听、图文、语音多模态 + 高比例纯文本与全双工切片语料 | 端侧 9B 全双工代表；须严格区分听觉输入 `10 Hz` 与发声侧 `25 Hz` 帧率 |
| **`Spirit LM`**（`2402.05755`） | `HuBERT` 离散语音单元（Expressive 变体追加基频与风格单元）+ `Llama-2-7B` 词级交错 | 从预训纯文本 `Llama-2-7B` 热启动，扩展语音词表后直接开展音文交错全参持续预训练 | 统一共享词表自回归 Next-Token 交叉熵 | 纯文本 + 纯语音 + 词级强制对齐音文交错语料三者混合 | 奠定词级音文交错预训练原型，验证文本主干热启动可大幅提速跨模态迁移 |
| **`Moshi`**（`2410.00037`） | `Mimi` `12.5 Hz × 8` 码本 + `Helium-7B` 主干 + 轻量 Depth Transformer 并行双流 | 先以 `2.1T` 纯文本预训 `Helium` → 阶段 1 `50%` 文本回放 + 无标语音续训 → 阶段 2 双轨全双工对话微调 | 内部独白文本 CE + 语义与声学码本加权 CE（`100:1` 语义提权，Stage 3，见第 19 章 §19.1.4） | **`7,000,000 h`**（7M h）音频 + **`50%` 纯文本回放** + 双轨合成与真实通话 | 验证内部独白文本先导与半数文本回放在原生全双工持续预训练中的关键作用 |

![图 23-6：五阶段全模态训练路线——六步数据清洗入口、模块逐级解冻矩阵与各阶段音文数据配比](../figures/fig122_concept_five_stage_training.png)

*图 23-6 汇总了现代全模态系统的五阶段渐进训练全景：上栏衔接六步清洗漏斗（留存约 `36%` 洁净语料与零跨句泄漏打包），下栏矩阵标明编码器、投影器、Thinker 与 Talker 在 `S1` 编码对齐、`S2` 半数文本回放交错续训、`S3` 发声预训、`S4` 多模态微调与 `S5` 偏好强化学习各阶段的冻结与解冻边界。*

<a name="sec-20-2-3"></a>

### 20.2.3 多语温度配比、`50%` 纯文本回放 ODE 与 `Sim-09` 交互联动

当 8 大旗舰进入阶段 2 全参续训时，数据调度的两个核心旋钮决定了最终上限：**多语/多域温度缩放 $T_{\mathrm{mix}}$** 与 **纯文本回放占比 $\rho_{\mathrm{txt}}$**。

**（1）温度缩放多域语料混合**：真实音频语料库极度长尾（例如中英文占据九成，稀缺方言或特殊声景不足 `2%`）。按自然比例抽样会让小语种始终欠拟合，强行各域均分又会把小池反复抽干导致死记硬背。温度缩放 $p_i \propto D_i^{1/T_{\mathrm{mix}}}$ 通过单一温度旋钮在“自然分布”与“均匀分布”间连续折中，并采用对数平移防万亿级规模溢出：

$$
p_i(T_{\mathrm{mix}}) = \frac{D_i^{1/T_{\mathrm{mix}}}}{\sum_{j=1}^{M} D_j^{1/T_{\mathrm{mix}}}} = \frac{\exp\!\left(\frac{1}{T_{\mathrm{mix}}}(\ln D_i - \ln D_{\max})\right)}{\sum_{j=1}^{M}\exp\!\left(\frac{1}{T_{\mathrm{mix}}}(\ln D_j - \ln D_{\max})\right)}, \qquad
\kappa_i(T_{\mathrm{mix}}) = \frac{p_i(T_{\mathrm{mix}})}{D_i / \sum_{j=1}^{M} D_j}
\tag{20-8}
$$

式中 $D_i > 0$ 为第 $i$ 个语料域的原始规模（$D_{\max} = \max_j D_j$），$M$ 为域总数，$T_{\mathrm{mix}} > 0$ 为混合温度（`1` 还原自然占比，工业常规 `1.5～3.0`），$\kappa_i$ 为相对自然占比的过采样倍率。

**30 秒完全四次方纯整数心算**：假设 4 个语种的小时数恰好为 **`[10000, 625, 16, 1]`**（分别为 $10^4, 5^4, 2^4, 1^4$）：
- 取 $T_{\mathrm{mix}} = 1$（自然采样）：比例为 `10000 : 625 : 16 : 1`，最小语种占比不足 `0.01%`，几乎完全学不到；
- 取 $T_{\mathrm{mix}} = 2$（开平方）：四项精确化为整数 **`100 : 25 : 4 : 1`**（总和 `130`），最小语种抬升至 `1/130 ≈ 0.77%`；
- 取 $T_{\mathrm{mix}} = 4$（开四次方）：四项精确化为整数 **`10 : 5 : 2 : 1`**（总和 `18`），最小语种占比一跃升至 `1/18 ≈ 5.6%`。在五域 `[50%, 25%, 15%, 8%, 2%]` 工业基准中，$T_{\mathrm{mix}} = 2.0$ 与 `3.0` 分别把 `2%` 稀缺域放大 `3.5×` 和 `5.1×`；一旦推高到 $T_{\mathrm{mix}} = 5.0$，过采样超过 `6.8×`、小池遍历破 5 轮，就会迅速转向背诵原句。

**（2）纯文本回放防遗忘动力学（全书唯一 SSOT）**：全参解冻续训期间，每批音频梯度（占比 $1 - \rho_{\mathrm{txt}}$）持续把共享参数拽离原始语言子空间，而混入同一批次的纯文本回放梯度（占比 $\rho_{\mathrm{txt}}$）则充当反向锚绳将参数拉回原语言低谷。把语言能力偏离原始基座的漂移量记作 $\Delta(t) \ge 0$，其演化可由一阶线性非齐次常微分方程刻画：

$$
\frac{d\Delta}{dt} = \eta_{\mathrm{aud}}(1 - \rho_{\mathrm{txt}}) - \eta_{\mathrm{txt}}\,\rho_{\mathrm{txt}}\,\Delta(t), \qquad
\Delta_\infty(\rho_{\mathrm{txt}}) = \frac{\eta_{\mathrm{aud}}(1 - \rho_{\mathrm{txt}})}{\eta_{\mathrm{txt}}\,\rho_{\mathrm{txt}}}
\tag{20-9}
$$

式中 $\Delta(t)$ 为第 $t$ 步时语言能力相对原纯文本底座的漂移量，$\rho_{\mathrm{txt}} \in (0, 1]$ 为每批纯文本回放占比，$\eta_{\mathrm{aud}} > 0$ 为单位音频占比带来的遗忘漂移速率，$\eta_{\mathrm{txt}} > 0$ 为单位纯文本回放带来的恢复锚定速率，$\Delta_\infty(\rho_{\mathrm{txt}})$ 为令 $d\Delta/dt = 0$ 解出的长期稳态漂移上界。

**20 秒纯心算**：取对称速率 $\eta_{\mathrm{aud}} = \eta_{\mathrm{txt}} = 1$，得稳态漂移 $\Delta_\infty = (1 - \rho_{\mathrm{txt}}) / \rho_{\mathrm{txt}}$。当回放仅留 `10%` 时，稳态漂移高达 **`9`**；拉到 `20%` 时降为 **`4`**；拉到 **`50%`** 时骤降至 **`1`**——相比 `10%` 方案把长期遗忘漂移硬生生压低 **`9×`**！而评估双模态平衡时，不应使用容忍单边归零的算术平均，而应采用严惩短板的**双模态调和均值** $H_{\mathrm{bi}}$：

$$
H_{\mathrm{bi}}(\rho_{\mathrm{txt}}) = \frac{2\,\mathrm{Acc}_{\mathrm{txt}}(\rho_{\mathrm{txt}})\,\mathrm{Acc}_{\mathrm{aud}}(\rho_{\mathrm{txt}})}{\mathrm{Acc}_{\mathrm{txt}}(\rho_{\mathrm{txt}}) + \mathrm{Acc}_{\mathrm{aud}}(\rho_{\mathrm{txt}})}, \qquad
\rho_{\mathrm{txt}}^{*} = \arg\max_{\rho_{\mathrm{txt}} \in [0, 1]} H_{\mathrm{bi}}(\rho_{\mathrm{txt}})
\tag{20-10}
$$

式中 $\mathrm{Acc}_{\mathrm{txt}}(\rho_{\mathrm{txt}})$ 与 $\mathrm{Acc}_{\mathrm{aud}}(\rho_{\mathrm{txt}})$ 分别为续训后的纯文本准确率与音频理解准确率，$\rho_{\mathrm{txt}}^{*}$ 为调和均值最优回放拐点。在 1,000 步标准回放仿真（纯文本基线 `78.0%`）中，零回放（$\rho_{\mathrm{txt}} = 0$）令文本暴跌 `43.7 pp` 至 `34.4%`（$H_{\mathrm{bi}} = 49.0\%$）；回放守在 **`50%～55%`** 时，文本稳在 `64.5%～66.3%`、音频达 `76.1%～78.2%`，调和均值在 **`70.7%～70.9%`** 形成宽阔高原——恰好与 `Moshi`（`50%`）和 `MiMo-Audio`（`52%`）的工业实测吻合。若业务要求纯文本绝对零退化，则不应靠全参拔河硬扛，而应切入第 24 章的 MoLoRA 参数隔离或自生成蒸馏。

![图 23-7：温度缩放多域语料混合比例、稀缺方言过采样倍率与纯文本回放防遗忘帕累托膝点曲线](../figures/fig55_ch11_multistage_curriculum_mix.png)

*图 23-7（左）展示五域在 $T_{\mathrm{mix}}$ 扫描下的重加权走势及稀缺域过采样倍率；（右）绘出双模态调和均值在 `0.45–0.60` 绿色阴影带隆起的平滑高原（峰值 $\rho_{\mathrm{txt}} = 0.55$ 处达 `70.9%`），顶部紫点线标出冻结主干的零漂移基线。*

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim09_data_mix_replay.html?embed=1" data-sim-title="Sim-09 互动微模拟器：温度缩放多域混合与纯文本回放防遗忘实验室">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Sim-09 多域温度混合与文本回放防遗忘 ODE 实验室
      <span class="sim-embed-sub">点击“反例 A：低温 T_mix=0.35 头部垄断”与“反例 B：零文本回放 ρ_txt=0”，拖动混合温度 T_mix、文本回放比例 ρ_txt 与步数 S 实测帕累托拐点</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/sim09_data_mix_replay.html">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

---

<a name="sec-20-3"></a>

## 20.3 无黑盒多卡预训练核心机理：`G33` 打包重置、`FSDP2` 与 `Ulysses / Ring` 序列并行

从十万小时数据盘走到多卡集群跑满有效算力，全模态预训练还会撞上三道绕不开的系统墙：散文件随机读盘与补零浪费、打包拼接后的跨样本串话与 3D 位置错乱，以及 30 分钟超长音频在单卡必然触发的显存爆炸。本节把每一项多卡训练机理彻底拆开算清。

<a name="sec-20-3-1"></a>

### 20.3.1 顺序分片与 `G33` Varlen Sequence Packing、块对角掩码与 3D TMRoPE 边界复位

把百万小时音频以散落 `.wav` 文件直接交给 `DataLoader`，磁盘会在元数据查找上立刻卡死。读 `10 万` 个平均 `256 KiB` 散文件（合计约 `24.4 GiB`），若每文件触发 3 次元数据查询、存储上限 `3,000 IOPS`，光寻址就要消耗 **`100 s`**，吞吐锁死在 `250 MiB/s`。采用 **WebDataset / Lhotse Shar（`2110.12561`）** 每 1,000 条打成一个顺序 `.tar` 分片（仅 100 片），元数据查找缩减 **3,000 倍**，读取耗时直降至 **`20.9 s`**，吞吐拉满 **`1,197 MiB/s`**（提速 **`4.8×`**）。

数据流进显存后，第二道浪费来自长短音频混批补零。设一个批次包含 $B$ 条长度各异的多模态样本 $L_1, \dots, L_B$（最长为 $L_{\max}$），朴素矩形批的补零浪费率 $W_{\mathrm{pad}}$ 与无填充打包后的二次方注意力算力加速比为：

$$
W_{\mathrm{pad}} = 1 - \frac{\sum_{i=1}^{B} L_i}{B \cdot L_{\max}}, \qquad
\mathrm{Speedup}_{\mathrm{attn}} = \frac{\sum_{b} B_b\, L_{\max, b}^{2}}{\sum_{i} L_i^{2}}
\tag{20-11}
$$

式中 $B$ 与 $L_{\max}$ 为当前批样本数与批内最长序列，$B_b, L_{\max, b}$ 为第 $b$ 批样本数与批内最大长度。

**15 秒心算补零浪费**：4 条音频时长为 **`[10, 10, 20, 100]`** 秒，总有效声音仅 `140` 秒；朴素补零必须全部对齐至 `100` 秒，矩形张量膨胀到 $4 \times 100 = 400$ 秒，**高达 `260 / 400 = 65%` 的计算都在空算 `<PAD>`**，二次方自注意力计算量更是虚耗近 **`3.8×`**！而采用 **FlashAttention `varlen` 无填充打包**，把四条紧致拼成一条一维长序列，有效利用率直接拉到接近 **`100%`**。

然而，**把多条独立音视频样本首尾拼成一条一维张量，会同时制造两枚致命暗雷**：一是后一条样本的 Query 会透过全局下三角因果掩码“偷看”前一条陌生录音的 Key/Value，引发跨样本音色与内容串话；二是 3D 位置编码（TMRoPE）若不按样本边界归零，第二条样本的起始时间戳就会错接在第一条样本的末尾，导致音画对齐与相对距离全部错位。

解决这两枚暗雷的唯一正解，是随打包张量同步传入一维累计边界数组 $\mathrm{cu\_seqlens} = [0, L_1, L_1+L_2, \dots, N]$，并严格执行**块对角因果注意力掩码**与**逐样本 3D TMRoPE 边界硬复位**。记第 $i$ 个 Token 所属样本编号为 $s(i) \in \{0, \dots, B-1\}$（满足 $\mathrm{cu\_seqlens}[s(i)] \le i < \mathrm{cu\_seqlens}[s(i)+1]$），块对角因果掩码 $\mathbf{M}_{\mathrm{pack}} \in \{0, 1\}^{N \times N}$ 定义为：

$$
M_{\mathrm{pack}}[i, j] = \mathbb{I}\!\left[s(i) = s(j) \;\land\; j \le i\right], \qquad
N_{\mathrm{valid}} = \sum_{s=0}^{B-1} \frac{L_s(L_s + 1)}{2}, \qquad
N_{\mathrm{leak}} = \frac{N(N+1)}{2} - N_{\mathrm{valid}}
\tag{20-12}
$$

式中 $M_{\mathrm{pack}}[i, j] = 1$ 表示允许第 $i$ 个 Query 关注第 $j$ 个 Key，$N = \sum_s L_s$ 为打包总长，$N_{\mathrm{valid}}$ 为块对角合法因果对总数，$N_{\mathrm{leak}}$ 为漏传 `cu_seqlens` 时额外泄露的跨样本非法注意力对数。与此同时，在每个样本切片 $[a_s, b_s) = [\mathrm{cu\_seqlens}[s], \mathrm{cu\_seqlens}[s+1])$ 内，时间游标 $t_{\mathrm{cur}}$ 必须强制归零，对 1D 文本/音频 Token 与 2D 网格视频块 $(H, W)$ 分别生成 3D 坐标 $(t, h, w)$ 并沿三轴分通道旋转：

$$
\mathbf{p}_i = \begin{cases}
(t_{\mathrm{cur}},\; t_{\mathrm{cur}},\; t_{\mathrm{cur}}), & m_i \in \{\mathrm{txt}, \mathrm{aud}\},\quad t_{\mathrm{cur}} \leftarrow t_{\mathrm{cur}} + 1, \\
\bigl(t_{\mathrm{cur}} + \lfloor k / (HW) \rfloor,\; \lfloor (k \bmod HW) / W \rfloor,\; k \bmod W\bigr), & m_i = \mathrm{vid}\ \text{(frame patch } k\text{)}
\end{cases}
\tag{20-13}
$$

式中 $\mathbf{p}_i = (t_i, h_i, w_i)$ 为第 $i$ 个 Token 的三维旋转位置坐标，$m_i$ 为模态类型，$H, W$ 为单帧视频空间网格高宽，每个样本起点 $i = \mathrm{cu\_seqlens}[s]$ 处强制复位 $t_{\mathrm{cur}} = 0$。

**实跑 `codes/kernels/g33_varlen_packing_tmrope_reset.py` 精确对拍**：运行 `.venv/bin/python codes/kernels/g33_varlen_packing_tmrope_reset.py`，脚本构造了两条多模态变长样本——样本 1 长 $L_1 = 4$（1 帧 `2×2` 视频块），样本 2 长 $L_2 = 6$（2 个音频 Token 加 1 帧 `2×2` 视频块），单头维度 $d_k = 12$（三轴各分 4 维、每轴 2 对旋转频率），累计边界 $\mathrm{cu\_seqlens} = [0, 4, 10]$：

- **注意力对精确核算**：全局下三角因果对总数 $10 \times 11 / 2 = \mathbf{55}$ 对；块对角合法对仅为 $4 \times 5 / 2 + 6 \times 7 / 2 = 10 + 21 = \mathbf{31}$ 对。一旦漏传 `cu_seqlens`，会产生整整 **`24`** 对跨样本非法串话注意力（占总注意力的 `43.6%`）；
- **3D TMRoPE 边界复位对拍**：样本 1 消耗完 1 帧视频后时间游标推至 `1`。正确复位时，样本 2 首个音频 Token（全局下标 `4`）坐标精确归零为 **`[0, 0, 0]`**，打包注意力输出与两条样本独立运行在双精度浮点下**完全一致**（零串话污染）；而未复位且漏传 `cu_seqlens` 的错误基线中，样本 2 起点坐标错漂为 **`[1, 1, 1]`**，注意力输出最大绝对偏差飙升至 **`1.947`**，严重破坏第二条样本的声学表征。

![图 23-8：无填充序列打包（Packing）与 cu_seqlens 块对角因果注意力掩码防串音原理图](../figures/fig148_concept_packing_block_diag_mask.png)

*图 23-8（左）直观对比补零批浪费与 `cu_seqlens` 紧凑打包；（右）标示块对角因果掩码如何把跨样本区域置为 $-\infty$ 彻底阻断串话污染。*

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim21_token_packing_mask_formats.html?embed=1&amp;tab=packing" data-sim-title="Sim-21 互动微模拟器：变长序列打包、cu_seqlens 块对角掩码与 3D TMRoPE 位置复位">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Sim-21 变长打包、块对角掩码与 3D TMRoPE 边界复位沙盒（默认 packing 页签）
      <span class="sim-embed-sub">动手开关 cu_seqlens 块对角隔离与 3D 位置复位，点选“2 条口算真值 (L=4, 6 → 24 泄露对)”预设即可复现正文 G33 的 24 对跨样本串话红区（默认 3 样本预设 L=5,7,3 对应 71 对），并可切换 labels / template / formats 页签</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/sim21_token_packing_mask_formats.html?tab=packing">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<a name="sec-20-3-2"></a>

### 20.3.2 多卡分布式预训练机理卡：`FSDP2`、`Ulysses / Ring` 序列并行与混合精度实战账

把多模态大模型从单卡 `1×A800-80GB` 扩到单机 `8×A800` 乃至多机集群时，很多团队把分布式框架当成黑盒 YAML 照抄，结果反复撞上 NCCL 死锁、30 分钟长音频 OOM 或训练百步后静默不收敛。下面拆清三块最核心的多卡机理。

**（1）参数与优化器分片：`FSDP2 (DTensor)` vs `DeepSpeed ZeRO-2 / ZeRO-3` 显存与通信账**

在 BF16 混合精度加 FP32 AdamW 训练中，每个可训练参数需要占 `2 B`（BF16 权重）+ `2 B`（BF16 梯度）+ `4 B`（FP32 主权重）+ `8 B`（FP32 一阶矩与二阶矩）= **`16 B`**（若用 FP32 梯度累加则为 `18 B`）。对总参数量为 $P$ 的模型，跨 $N_{\mathrm{gpu}}$ 张卡分片后，每卡静态模型状态显存 $M_{\mathrm{state}}$ 与单步总通信量 $V_{\mathrm{comm}}$（按 BF16 权重元素口径）分别为：

$$
M_{\mathrm{state}}^{\mathrm{Z2}} = 2P + \frac{14P}{N_{\mathrm{gpu}}},\quad V_{\mathrm{comm}}^{\mathrm{Z2}} = 2P;\qquad
M_{\mathrm{state}}^{\mathrm{Z3/FSDP2}} = \frac{16P}{N_{\mathrm{gpu}}},\quad V_{\mathrm{comm}}^{\mathrm{Z3/FSDP2}} = 3P
\tag{20-14}
$$

式中 $P$ 为模型总参数量，$N_{\mathrm{gpu}}$ 为数据并行卡数，$M_{\mathrm{state}}$ 为单卡权重、梯度与优化器态总字节数，$V_{\mathrm{comm}}$ 为单步反向加前向的集合通信参数元素总量（`2P` 对应一次 ReduceScatter 加一次 AllGather，`3P` 多出反向前的一次权重 AllGather）。

**全模态训练选 `FSDP2` 还是 `ZeRO-2 / ZeRO-3`？** 下表直接点破四种并行策略在音视频任务上的独有工程陷阱：

| 并行策略 | 显存分片对象（$N_{\mathrm{gpu}}$ 卡） | 单步通信量 | 音频与全模态训练独有陷阱及对策 | 推荐模型档位与硬件 |
|---|---|---|---|---|
| **`DeepSpeed ZeRO-2`** | 分片优化器与梯度；每卡留完整 BF16 权重 | `2P` | **阶段 1/2 混合冻解冻最省心**：只训投影器与部分层或冻结 Talker 时不会触发权重收集死锁；无高速互联时调小 `reduce_bucket_size` | `4×～8×A800` 下 `7B～14B` 全参续训与微调 |
| **`DeepSpeed ZeRO-3`** | 优化器、梯度、权重全分片 | `3P` | **全模态头号死锁源**：① `Qwen-Omni` 类模型须设 `ENABLE_AUDIO_OUTPUT=0`，否则未走前向的 Talker 参数在反向 `AllGather` 永久卡死；② 多卡同一步须走相同编码器分支（无音频样本须喂 1 帧虚拟静音并掩码），否则跨卡 NCCL 超时崩溃 | `8×～16×A800` 下 `30B+` 稠密全参 |
| **`PyTorch FSDP2`**（`fully_shard` `DTensor`） | **逐参数原生 `DTensor` 1D 分片**（设 `reshard_after_forward=False` 可按层退化为 ZeRO-2） | `2P` 或 `3P`（按层精控） | 取代旧版巨型 `FlatParameter` 拼接：① 混合冻结（冻视觉/音频编码器 + 训主干或 LoRA）零额外内存碎片；② **原生与序列并行（`CP`）和张量并行（`TP`）组合 2D/3D `DeviceMesh`**；③ 配异步分布式检查点（`DCP`）支持跨卡数（如 8 卡切 4 卡）直接 Reshard 续训 | 现代长音频预训练、2D 并行与异步 RL 首选 |
| **`Megatron-Core` (`TP + EP`)** | 张量切分 + 稀疏专家并行（`EP`） | 机内 NVLink AllReduce + 跨机 All-to-All | `Qwen3-Omni 30B-A3B` 等稀疏 MoE 必须用 `EP` 避免搬运全部非激活专家权重；须配 MoE 均衡辅损防单卡专家 OOM | 多机 `8×A800` 以上大规模 MoE 预训练 |

![图 23-9：双轨音频清洗、G33 变长块对角打包与 3D TMRoPE 边界复位及 FSDP2 多卡预训练全栈架构图](../figures/svg/svg_v3_v4_01_data_pipeline_packing_fsdp2.svg)

*图 23-9 贯通了全章预训练流水：左上将语料按 Track-T / Track-S 双轨清洗分流并过 `JIT-17` 体检，右上经 `cu_seqlens` 块对角打包与 3D TMRoPE 归零隔离跨样本串话，底部衔接 `FSDP2` 逐参数分片与 `Ulysses`（$n_{\mathrm{kv}} \ge P$）/ `Ring` 长序列并行。*

**（2）30 分钟超长音频为何单卡必 OOM：`Ulysses` vs `Ring Attention` 序列并行算账**

当预训练进入长音频扩窗阶段（例如 `Audio Flamingo 3` 扩至 `10 min`，或 `Audio Flamingo Next` 扩至 **`30 min`**），即便用 `FSDP2` 把模型权重切成碎片，单卡 `80 GiB` 依然会立刻 OOM。算一笔直白账：`30 min = 1,800 s` 在 `25 Hz` 下产生 **`45,000` 个音频 Token**（即使 `12.5 Hz` 也达 `22,500` Token）。对 7B 主干（`28` 层、$d = 3584, d_{\mathrm{ff}} = 18944$），即便开启梯度检查点，单卡仍须保存每层入口残差与当前层反向重算的 SwiGLU 和注意力中间激活，总激活显存随序列长 $L$ 线性冲破 `75～90 GiB`。这时必须启用**序列并行（Sequence Parallelism, SP）**沿序列长度维切给 $P_{\mathrm{sp}}$ 张卡：

1. **`DeepSpeed Ulysses`（头维切换 + 2 次 `All-to-All`）**：输入 `(B, L, d)` 先沿序列维切成每卡 `(B, L/P_sp, d)` 并本地算出局部 `Q, K, V`，形状为 `(B, L/P_sp, H, d_k)`；**第 1 次 `All-to-All`** 转置为 `(B, L, H/P_sp, d_k)`，每张卡拿全长序列、仅负责 $1/P_{\mathrm{sp}}$ 个注意力头，直接调用原版 `FlashAttention varlen` 零改内核；算完后再经**第 2 次 `All-to-All`** 换回 `(B, L/P_sp, H, d_k)` 过输出投影与前馈层。音频 GQA 必防约束在于 `Ulysses` 要求并行度满足 **$P_{\mathrm{sp}} \le n_{\mathrm{kv}}$**——例如 `Qwen2.5-Omni-7B` 仅有 `n_kv = 4` 个键值头，在单机 `8×A800` 上直接开 `Ulysses = 8` 会报错或被迫重复搬运 KV，因此 `Ulysses` 最适合机内 NVLink 跑满 $P_{\mathrm{sp}} = 4$。
2. **`Ring Attention`（序列环传 + 在线 Softmax 掩盖通信）**：$P_{\mathrm{sp}}$ 张卡连成逻辑环，每张卡固定持有局部查询 $\mathbf{Q}_r$ `(B, L/P_sp, H, d_k)`；第 $k$ 轮用安全在线 Softmax（与第 22 章 `G30` 同源）对当前块 $(\mathbf{K}_j, \mathbf{V}_j)$ 增量更新统计量 $(m, \ell, \mathbf{O})$，**同时在独立 CUDA 流异步将 $(\mathbf{K}_j, \mathbf{V}_j)$ 点对点传给环上下一张卡**。为避免顺序切分下卡 `0` 只算下三角 `1/8` 算力而卡 `7` 算满 `8/8` 的严重空转，工业实现必须采用 **Zig-Zag 折返配对**（卡 `0` 拿首尾块 `[0, 2P-1]`、卡 `1` 拿 `[1, 2P-2]`），使各卡非零因果格数严格相等。
3. **生产黄金组合 `USP`（机内 `Ulysses` × 机间 `Ring`）与音频位置编码铁律**：跨节点长音频训练用机内 NVLink 跑 `Ulysses`（$P_u \le n_{\mathrm{kv}}$）、机间网络跑 `Ring`（$P_r$），总序列并行度 $P_{\mathrm{sp}} = P_u \cdot P_r$。记单元素字节宽为 $b_a$（BF16 为 `2 B`），两者单卡单层前向通信量（Ulysses 项按经典 MHA $d$ 口径）与 `USP` 约束写为：

$$
V_{\mathrm{Ulysses}} = \frac{4\, b_a\, B\, L\, d}{P_u}\left(1 - \frac{1}{P_u}\right) \ \ (P_u \le n_{\mathrm{kv}}), \qquad
V_{\mathrm{Ring}} = 2\, b_a\, B\, L\, d_{\mathrm{kv}}\left(1 - \frac{1}{P_r}\right), \qquad
P_{\mathrm{sp}} = P_u \cdot P_r
\tag{20-15}
$$

式中 $B$ 为微批样本数，$L$ 为完整序列长度，$d$ 为模型隐藏维度，$d_{\mathrm{kv}} = n_{\mathrm{kv}} d_k$ 为键值投影总维度，$P_u, P_r$ 分别为机内 Ulysses 并行度与机间 Ring 并行度。**音频长窗工程细节**：30 分钟音频先按 `30 s` 窗口并行送入 `AF-Whisper` 编码（窗间独立，天然按卡均摊），拼出 `45,000` 帧后再按 Zig-Zag 切分进主干；**3D TMRoPE 或 1D RoPE 必须在切分前按全局真实时间下标计算旋转角**，不可在每张分片卡上重新从 `0` 编号。

**（3）BF16 混合精度主权重红线、梯度累积与动态批长负载均衡**

在 `1×A800-80GB (sm_80, CUDA 12.4)` 及多卡集群上，预训练默认采用 **`BF16` 混合精度**（`sm_80` 不支持硬件原生 `FP8` 张量核，也不得在 CUDA 12.4 宿主机强装 `cu130` 轮子）。BF16 拥有与 FP32 相同的 8 位指数（动态范围约 `1e-38 ～ 3.4e38`），因此省去了 FP16 繁琐的动态 `GradScaler`；但 BF16 仅有 7 位尾数，在数值 `1.0` 处的最小可表示步进为 $\mathrm{ulp}(1.0) = 2^{-7} \approx 0.0078$。如果偷懒用纯 BF16 原地存权重，当学习率 `lr = 1e-5` 时，单步更新量远小于半个 `ulp`，浮点加法 `1.0 + 1e-5` 会被直接舍入回 `1.0`，导致训练跑完一晚权重纹丝不动！因此必须守住四处 FP32 红线：① **AdamW 主权重与一/二阶矩强制 FP32**；② **RMSNorm / LayerNorm / Softmax 归约内部升 FP32**；③ **STFT / 梅尔滤波 / CTC LogSumExp 保持 FP32**；④ 多卡梯度归约建议启用 `fp32_reduce_scatter` 防长程漂移。

跨卡数扩展训练时，有效全局批量 $B_{\mathrm{eff}}$ 与学习率缩放、断点续训需同步守恒：

$$
B_{\mathrm{eff}} = N_{\mathrm{dp}} \times B_{\mathrm{micro}} \times A_{\mathrm{accum}}, \qquad
\eta_{\mathrm{new}} = \eta_{\mathrm{base}}\,\sqrt{\frac{B_{\mathrm{eff,new}}}{B_{\mathrm{eff,base}}}}
\tag{20-16}
$$

式中 $N_{\mathrm{dp}} = N_{\mathrm{gpu}} / P_{\mathrm{sp}}$ 为数据并行副本数，$B_{\mathrm{micro}}$ 为单卡微批样本数，$A_{\mathrm{accum}}$ 为梯度累积步数，$\eta_{\mathrm{base}}, \eta_{\mathrm{new}}$ 为扩容前后的基准与目标学习率。例如目标有效批为 `64` 条（或按 `varlen` 锁恒定 `262,144 tokens/step`）：单卡 `1×A800` 设 `micro=2, accum=32`，扩至 `8×A800` 设 `micro=2, accum=4` 且学习率保持不变；若将 $B_{\mathrm{eff}}$ 翻倍至 `128`，AdamW 学习率宜按平方根放大约 `1.41×` 并拉长 Warmup，而非直接线性翻倍冲击音频投影器。

同时，变长音频按“固定条数”分批会造成各卡步长悬殊、快卡干等慢卡；生产须改为**按 Token 总预算动态组批（Dynamic Token-Budget Bucketing）**，并在分布式断点续训时同步保存模型权重、FP32 优化器状态、学习率调度器、随机数种子与 `Lhotse / WebDataset` 分片游标，重启后核验 `global_step` 严格接续且首步损失偏差 `< 5%`。

---

<a name="sec-20-4"></a>

## 20.4 失效边界总表、复现命令与核心练习题干

<a name="sec-20-4-1"></a>

### 20.4.1 本章核心机制失效边界速查表

| 核心机制 | 一句话可证伪失效边界 | 工程补救或替代路径 |
|---|---|---|
| **用 Track-S 净音漏斗洗理解数据** | `BS-RoFormer` 剥背景 + `DNSMOS >= 3.0` 会丢弃 `65%～80%` 真实野外音频，令警笛、多人插话与 `8 kHz` 电话识别大幅退化 | 入口按 Track-T / Track-S 物理分轨，理解轨按 SNR `50%/35%/15%` 分层保留并附 `.rttm` |
| **盲目抬高 DNSMOS 代理门限** | $\tau_{\mathrm{dns}}$ 从 `3.0` 推至 `3.5～4.0` 使净留时长从 `36.2%` 崩至 `4.2%`，并系统误杀轻声与重口音 | Track-S 主线守 `3.0` 甜点，入库前抽听拒集 `>= 200` 条核验无群体偏置 |
| **只做文本或文件哈希去重** | 同人换台词 4-gram 重合为 `0`，LSH 完全漏放，造成严重跨训测说话人泄露 | 叠加 `b=16, r=8` 声学 LSH、评测集只读库与声纹聚类（余弦 `>= 0.75`）互斥切分 |
| **纯合成数据多代递归自喂** | `toy08` 实测 $\rho_{\mathrm{real}}=0$ 迭代 8 代后谱方差仅剩 `9.9%`，韵律塌缩发闷 | 每代固定混入 `25%～50%` 真人锚定语音，并执行 `JIT-17` 真实/合成可分性校验 |
| **打包漏传 `cu_seqlens` 与不复位 3D TMRoPE** | `G33` 实测 `[4, 6]` 样本产生 `24` 对跨样本串话、起点坐标错漂为 `[1, 1, 1]`、输出最大偏差达 `1.947` | 必传累计边界 `cu_seqlens` 构建块对角因果掩码，并在样本边界强制复位 $t_{\mathrm{cur}} = 0$ |
| **单机 `Ulysses` 超过 GQA 头数或顺序切分 `Ring`** | `P_u > n_kv` 直接报错或重复搬运 KV；顺序切分 Ring 令末卡承担首卡 `8×` 算力严重空转 | 机内严守 $P_u \le n_{\mathrm{kv}}$，跨机用 Zig-Zag 折返切分 `Ring`，切分前先算全局 RoPE |
| **纯 BF16 原地存权重更新** | `lr = 1e-5` 远小于 BF16 在 `1.0` 处的半 `ulp`（`0.0039`），梯度被舍入吞零导致静默不收敛 | 锁定 FP32 AdamW 主权重与一/二阶矩，Norm 与 STFT 归约内部升 FP32 |

<a name="sec-20-4-2"></a>

### 20.4.2 零 GPU 内核与微玩具一键复现剧本及核心练习题干（E23-01 ～ E23-08）

> **一键实跑核验（纯 CPU 秒级跑通，与本章正文数字 100% 对拍）**：
>
> ```bash
> # 1. 实跑 G33：验证 cu_seqlens=[0,4,10] 31 对合法因果注意力、拦截 24 对跨样本串话与 3D TMRoPE 起点 [0,0,0] 复位
> .venv/bin/python codes/kernels/g33_varlen_packing_tmrope_reset.py
>
> # 2. 实跑 Toy 08：验证 8 代纯合成塌缩（实测剩 9.9% / 理论 25.1%）vs 50% 真人锚定（实测 75.8% / 稳态 86.3%）
> .venv/bin/python codes/toys/toy08_data_collapse.py --verify
> .venv/bin/python codes/toys/toy08_data_collapse.py --break pure_synth
> ```
>
> 本章完整习题分步解析与非循环验证断言独立收编于配套独立习题册 `ex23`，多卡 YAML 与 `ms-swift / verl` 预训练脚本索引见 `HB-03`。

<div id="q-e23-01"></div>

1. **`E23-01`（帧率算力税与四模态长度衰减）**：按式 `(23-1)` 与 `(23-6)` 计算 `120 s` 音频在 `50 Hz`、`12.5 Hz` 与 `6.25 Hz` 下的自注意力相对算力比；对 `txt=40, aud=250, vid=4000` 的多模态批次，分别计算 $\gamma = 0, 0.5, 1.0$ 时三模态的话语权占比。

<div id="q-e23-02"></div>

2. **`E23-02`（含噪代理门限误杀拐点）**：给定真干净音频质量 $q = 3.2$ 与代理测量噪声 $\sigma_q = 0.18$，用式 `(23-2)` 对比门限 $\tau_{\mathrm{dns}} = 2.8, 3.0, 3.5$ 的单条通过率，并说明为何 Track-T 理解轨不应采用统一 `3.0` 硬门槛。

<div id="q-e23-03"></div>

3. **`E23-03`（MinHash LSH 捕获率与 `JIT-17` 排雷）**：用式 `(23-3)` 计算 $(b=16, r=8)$ 与 $(b=32, r=4)$ 在 $s = 0.80$ 与 $s = 0.30$ 时的碰撞概率；针对一份宣称包含 `WenetSpeech4TTS` 全部四档共 `17,801 h` 且含原版 `Emilia` 的商用训练清单，指出其中两处 `JIT-17` 红线违规。

<div id="q-e23-04"></div>

4. **`E23-04`（递归合成塌缩与 `Toy 08` 核验）**：取 $\gamma_{\mathrm{dec}} = 0.85, n_{\mathrm{eff}} = 100$，用式 `(23-5)` 分别计算 $\rho_{\mathrm{real}} = 0.0, 0.25, 0.50$ 的稳态方差下界与第 8 代方差，并与实跑 `toy08_data_collapse.py --verify` 输出交叉对拍。

<div id="q-e23-05"></div>

5. **`E23-05`（多语温度混合与 `50%` 纯文本回放 ODE）**：对 4 语种小时数 `[10000, 625, 16, 1]` 用式 `(23-8)` 手算 $T_{\mathrm{mix}} = 1, 2, 4$ 的精确采样比例；再用式 `(23-9)` 在 $\eta_{\mathrm{aud}} = 1.2, \eta_{\mathrm{txt}} = 1.0$ 下求稳态漂移 $\Delta_\infty \le 1.5$ 所需的最小纯文本回放占比 $\rho_{\mathrm{txt}}$。

<div id="q-e23-06"></div>

6. **`E23-06`（`G33` 变长打包与 3D TMRoPE 边界复位）**：设 3 条样本长度分别为 `[3, 5, 4]`，按式 `(23-11)` 与 `(23-12)` 计算矩形补零浪费率、块对角合法因果对数与漏传 `cu_seqlens` 时的跨样本泄露对数；参照 [`g33_varlen_packing_tmrope_reset.py`](../codes/kernels/g33_varlen_packing_tmrope_reset.py) 写出第 3 条样本（全为 `2×2` 视频块）复位后的精确 3D 坐标序列。

<div id="q-e23-07"></div>

7. **`E23-07`（`FSDP2` 显存账与 `Ulysses / Ring` 并行配置）**：对 `30B` 参数模型在 `8×A800-80GB` 上用式 `(23-14)` 核算 `ZeRO-2` 与 `FSDP2` 的单卡静态模型状态显存；若要对 `n_kv = 4` 的 7B 模型在 2 机 `16×A800` 上训练 `30 min`（`45,000` Token）长音频，设计合法的 `USP (P_u, P_r)` 切分方案并说明 Zig-Zag 负载均衡的必要性。

<div id="q-e23-08"></div>

8. **`E23-08`（跨卡有效批换算与 BF16 主权重边界）**：单卡 `1×A800` 上 `micro=2, accum=32, lr=1e-4` 扩到 `8×A800` 且将总有效批翻倍至 `128`，用式 `(23-16)` 计算新的 `accum` 与平方根缩放学习率；并解释为何 `lr = 1e-5` 遇到纯 BF16 权重会触发静默吞梯度。

> **接力棒 → 第 24 章（多模态监督微调、防遗忘与离线偏好优化）**：至此，我们交付了一套双轨物理隔离、通过 `JIT-17` 防污染体检、无跨样本串话且配好半数纯文本回放的全模态预训练流水线。然而，预训练底座刚走出阶段 2 仍不会遵循复杂多轮工具指令，一旦直接拿几百条业务录音粗暴微调，几百步内就会爆发“语音税”灾难遗忘——下一章，我们将用 `G34` MoLoRA 模态隔离、彻底澄清 `labels = -100` 掩码机理、闭合单卡 `1×A800` 精确显存账，并完整推导 `DPO / ORPO / SimPO / KTO` 四大离线偏好对齐算法。

---

## 原始资料与延伸阅读

1. **缩放律、热启动与音文交错预训练**：Cuervo, S. & Marxer, R. (2024), *Scaling Properties of Speech Language Models* ([arXiv:2404.00685](https://arxiv.org/abs/2404.00685)); Hassid, M. et al. (2023), *Textually Pretrained Speech Language Models (TWIST)* ([arXiv:2305.13009](https://arxiv.org/abs/2305.13009)); Rubenstein, P. K. et al. (2023), *AudioPaLM* ([arXiv:2306.12925](https://arxiv.org/abs/2306.12925)); Nguyen, T. A. et al. (2024), *Spirit LM: Interleaved Spoken and Written Language Model* ([arXiv:2402.05755](https://arxiv.org/abs/2402.05755)).
2. **双轨清洗、去重、同步与递归塌缩**：Bredin, H. et al. (2020), *pyannote.audio* ([arXiv:1911.01255](https://arxiv.org/abs/1911.01255)); Reddy, C. K. A. et al. (2021), *DNSMOS* ([arXiv:2010.15258](https://arxiv.org/abs/2010.15258)); Żelasko, P. et al. (2021), *Lhotse* ([arXiv:2110.12561](https://arxiv.org/abs/2110.12561)); Saeki, T. et al. (2022), *UTMOS* ([arXiv:2204.02152](https://arxiv.org/abs/2204.02152)); Bain, M. et al. (2023), *WhisperX* ([arXiv:2303.00747](https://arxiv.org/abs/2303.00747)); Lu, W.-T. et al. (2023), *BS-RoFormer* ([arXiv:2309.02612](https://arxiv.org/abs/2309.02612)); Iashin, V. et al. (2024), *Synchformer* ([arXiv:2401.16423](https://arxiv.org/abs/2401.16423)); Medennikov, I. et al. (2025), *Streaming Sortformer* ([arXiv:2507.18446](https://arxiv.org/abs/2507.18446)); Shumailov, I. et al. (2024), *AI Models Collapse When Trained on Recursively Generated Data* (*Nature*, DOI `10.1038/s41586-024-07566-y`).
3. **标杆开源语料与四层许可边界**：Ardila, R. et al. (2020), *Common Voice* ([arXiv:1912.06670](https://arxiv.org/abs/1912.06670)); Drossos, K. et al. (2020), *Clotho* ([arXiv:1910.09387](https://arxiv.org/abs/1910.09387)); Wang, C. et al. (2021), *VoxPopuli* ([arXiv:2101.00390](https://arxiv.org/abs/2101.00390)); Fu, Y. et al. (2021), *AISHELL-4* ([arXiv:2104.03603](https://arxiv.org/abs/2104.03603)); Galvez, D. et al. (2021), *The People's Speech* ([arXiv:2111.09344](https://arxiv.org/abs/2111.09344)); Kang, W. et al. (2023), *Libriheavy* ([arXiv:2309.08105](https://arxiv.org/abs/2309.08105)); Ma, L. et al. (2024), *WenetSpeech4TTS* ([arXiv:2406.05763](https://arxiv.org/abs/2406.05763)); Li, X. et al. (2024/2026), *YODAS v1 & v3* ([arXiv:2406.00899](https://arxiv.org/abs/2406.00899), [arXiv:2609.29448](https://arxiv.org/abs/2609.29448)); He, H. et al. (2024–2026), *Emilia, Emilia-YODAS & Emilia2* ([arXiv:2407.05361](https://arxiv.org/abs/2407.05361), [arXiv:2501.15907](https://arxiv.org/abs/2501.15907), [arXiv:2611.13614](https://arxiv.org/abs/2611.13614)).
4. **八大旗舰全模态预训练系统**：Défossez, A. et al. (2024), *Moshi* ([arXiv:2410.00037](https://arxiv.org/abs/2410.00037)); Xu, J. et al. (2025–2026), *Qwen2.5/3/3.5-Omni* & *Qwen3-ASR* ([arXiv:2503.20215](https://arxiv.org/abs/2503.20215), [arXiv:2509.17765](https://arxiv.org/abs/2509.17765), [arXiv:2601.21337](https://arxiv.org/abs/2601.21337), [arXiv:2604.15804](https://arxiv.org/abs/2604.15804)); KimiTeam (2025), *Kimi-Audio* ([arXiv:2504.18425](https://arxiv.org/abs/2504.18425)); Goel, A. et al. (2025), *Audio Flamingo 3* ([arXiv:2507.08128](https://arxiv.org/abs/2507.08128)); StepFun Audio Team (2025), *Step-Audio 2* ([arXiv:2507.16632](https://arxiv.org/abs/2507.16632)); MiMo-Audio Team (2025), *MiMo-Audio* ([arXiv:2512.23808](https://arxiv.org/abs/2512.23808)); OpenBMB (2026), *MiniCPM-o 4.5* ([arXiv:2604.27393](https://arxiv.org/abs/2604.27393)).
5. **分布式并行与序列并行底座**：Rajbhandari, S. et al. (2020), *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models* (SC 2020); PyTorch Team (2024), *PyTorch FSDP2 (`fully_shard` / DTensor) & Distributed Checkpoint*; Jacobs, S. A. et al. (2023), *DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models*; Liu, H. et al. (2024), *Ring Attention with Blockwise Transformers for Near-Infinite Context* (ICLR 2024); Fang, J. & Zhao, S. (2024), *USP: A Unified Sequence Parallelism Approach for Long Context Generative AI*.
