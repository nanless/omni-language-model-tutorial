# 第 56 章 · 选修专论 8A（一）：自回归与混合流式 Codec TTS、对齐稳定性与双向交错起播

🌐 **简体中文** ｜ [English](../chapters_en/56_elective-ar-hybrid-codec-tts.md)

> **卷六选修定位与唯一数学 SSOT 声明**：本章属 **《卷六 · 选修扩展卷》**，是全书现代声学生成（AR TTS、流匹配与少步蒸馏、无 Tokenizer 连续潜空间音频 LM、吸收态与块离散扩散）的**唯一数学单一事实来源（SSOT）**。专注 Thinker 主干的读者已可在[第 17 章](06_discrete-quantization-neural-codecs-part1.md)掌握六类可插拔流式接口与基础编解码，按需选修本章；自研高表现力 Talker、零样本克隆、长播客或原位语音编辑的工程师请以本章为完整推导与数值对拍基准。
>
> - **跨章衔接**：[第 17 章](06_discrete-quantization-neural-codecs-part1.md)已详述 Thinker→Talker 六接口、VQ/RVQ/FSQ、Griffin-Lim 与因果环形拼接，本章不重复展开；在线 RL 优化器归口[第 25 章](27_audio-online-rl-optimizers-engines.md)，Talker 侧 `DiffRO / DiffusionNFT` 边界见[第 26 章 §26.5](28_audio-online-rl-grounding-mgrd-selfsup.md#sec-28-5)，本章在 §56.2.4 补全 `FlowTTS-GRPO` 反向 SDE 推导与四维发声奖励接口以形成闭环。
> - **双人群分流（`Skip-to-Delta`）**：熟悉自回归与扩散基础的工程师可速览 §56.1.1 与 §56.2.1，精读 `RAS`、`G39` 等 NFE 对拍、`Sway` 单调域、`IntMeanFlow / LSD`、`FlowTTS-GRPO`、$\sigma$-VAE 走廊、`BD3-LM` 与 `VRPO`；初学者按节顺读并同步实跑 [`g39_otcfm_bimodal_euler_heun.py`](../codes/kernels/g39_otcfm_bimodal_euler_heun.py) 与 [`toy05_cfg_overshoot.py`](../codes/toys/toy05_cfg_overshoot.py)。
> - **参考阅读预算**：速览四条生成主线、选型总表与失效边界 `25 分钟` ｜ 精读 OT-CFM、Dual-CFG、$\sigma$-VAE 走廊与块扩散/VRPO 完整推导 `75 分钟` ｜ 实跑 `G39`、`toy05` 并操作 `Lab 3` / `Sim-14` `30 分钟`。
> - **配套零 GPU 资产**：算法核 `G39`、微玩具 `toy05`（`omni_lab.py toy 05`）、交互实验室 [**Lab 3**](../assets/readme/lab/lab03_flow_matching_ode.html) 与 [**Sim-14**](../assets/readme/lab/sim14_masked_diffusion_lm.html)。

一句普通中文“行啊，那你可真棒”，低沉拖腔念出是冷嘲热讽，清亮上扬则是真诚夸赞——字面未变，梅尔谱、基频轨迹与停顿节奏却天差地别。与“声波→文本”的多对一归约相反，现代声学生成直面**一对多逆问题**：仅凭 `3 s` 参考音与增量文本，合成听得清、像本人、起播快、少出错且可原地改词的连续人声。本章按四条主线展开：自回归与混合流式（§56.1）、OT-CFM 流匹配与少步蒸馏/声码/RL（§56.2）、无 Tokenizer 连续潜空间 LM（§56.3），以及吸收态与块离散扩散（§56.4）。

> **最小操作指标盒（四条音频评测红线与八要素口径）**
>
> 定量对比须交代数据集划分、声学条件、因果/前瞻配置、指标方向、同条件基线、统计聚合、算力延迟语境与出处八要素，并严守四红线：① **禁跨面板比绝对 MOS**，仅限同组盲听、CMOS、MUSHRA 或置信区间；② **代理指标不等同真人盲听**，`WER / CER` 锁定参考 ASR（`Whisper-large-v3` / `Paraformer-zh`），音色区分对照原音的 `SIM-o` 与对照编解码重建音的 `SIM-r`（后者易虚高），`UTMOS` / `TTSDS2`（`arXiv:2506.19441`）不替代盲听；③ **区分流式、严格因果与实测实时**，`RTF < 1` 须按**新增可播时长**归一化并标明前瞻帧、硬件与并发数；④ **强制核查伪影探针**，同步抽检四声 $f_0$、气声与 `4–8 kHz` 高频清擦音。

### 统一时间轴与核心符号速查

本章锁死三套物理语义清晰的时间变量以防跨文献撞车：**正向生成流时间 $\tau \in [0, 1]$**（`0` 纯噪 → `1` 干净语音，用于 OT-CFM、Euler/Heun、Sway 与 LSD）；**连续逆向加噪时间 $\tau_{\mathrm{rev}} \in [0, 1]$**（`0` 干净 → `1` 纯噪，推理沿 $1 \to 0$，用于 NTD 与 `FlowTTS-GRPO` SDE）；**离散吸收态掩码时间 $\tau_{\mathrm{mask}} \in (0, 1]$**（`0` 洁净 → `1` 全 `[M]`，与附录 C §C.2 严格统一，用于 §56.4 吸收态扩散与 VRPO）。

| 符号 | 含义与工程直觉 | 首次出现 |
|---|---|---|
| $H_t,\ \tilde{H}_t,\ \mu_t,\ \Delta\mu_t$ | 步级香农熵、归一化熵、交叉注意力文本光标质心与推进速度 | §56.1.2 |
| $M_{\max},\ \lambda_{\mathrm{rep}},\ \mathcal{W}_t$ | `RAS` 连吐硬上限、滑窗线性重复惩罚系数与历史滑窗 | §56.1.2 |
| $\psi_\tau,\ \mathbf{u}_\tau,\ u_\tau(x),\ f_{\mathrm{sway}}$ | OT-CFM 直线位置、条件速度、双峰闭式边缘速度与 Sway 映射 | §56.2.1 |
| $w_{\mathrm{cfg}},\ w_{\mathrm{txt}},\ w_{\mathrm{spk}}$ | 标准 CFG 引导倍率与 Dual-CFG 文本/音色解耦权重 | §56.2.3 |
| $m[n],\ S \mid K,\ \mathbf{u}(\cdot,\tau_{\mathrm{src}},\tau_{\mathrm{dst}})$ | 转置卷积覆盖重数、无棋盘伪影整除条件与区间平均弦速度 | §56.2.4 |
| $C_{\mathrm{frame}},\ \mathcal{L}_{\mathrm{flux}},\ \sigma_{\mathrm{inj}},\ \lambda_{\mathrm{cl}}$ | 连续帧香农容量、MELLE 频谱通量、$\sigma$-VAE 注入尺度与闭环谱半径 | §56.3.1 |
| $\bar{\alpha}_{\tau_{\mathrm{mask}}},\ B_{\mathrm{blk}},\ S_{\mathrm{blk}},\ N_{\mathrm{mc}},\ \rho$ | 吸收态留存率、块宽与块内步数、VRPO 预算与对偶相关系数 | §56.4.1 |

---

<a name="sec-56-1"></a>

## 56.1 自回归与混合流式 TTS：稳定性、防卡带与双向流式起播

非自回归模型先定整句拍子再并行雕琢声谱，工整却易显平淡；自回归语音语言模型像真人边念边听上一拍，能自然安排重读与停顿，却必须正面驯服**暴露偏差**与流式起播的**文本等待税**。

<a name="sec-56-1-1"></a>

### 56.1.1 物理直觉：暴露偏差为何分化为“卡带”与“漏字”

训练期教师强制喂入真实历史语音 Token，推理期却只能沿自身带偏采样续写。在 `25–75 Hz` 高帧率音频流中，相邻帧高度自相似，微小偏移会向两极分裂：若局部片段偶然与前文雷同，模型越听越像在循环，概率坍塌到单点并锁死在**低熵卡带复读**；若滑入训练未见的声学区域，词表概率摊平、交叉注意力光标失焦跳过实词，酿成**高熵漏字**。

![图 35-1：零样本语音合成三大架构并排对照——AR 暴露偏差、并行 OT-CFM 直线流与并行 MaskGCT](../figures/fig107_concept_ar_vs_cfm_maskgct.png)

*图 35-1 对照零样本合成三骨架：左栏 AR 逐帧依赖前步输出并传递暴露偏差，中栏 OT-CFM 沿直线速度场并行积分，右栏 MaskGCT 按余弦掩码率分轮解蔽离散码。*

![图 35-2：三代自回归与混合流式声学 TTS 旗舰架构对照（VALL-E / CosyVoice 2 与 3 / Qwen3-TTS-12Hz）](../figures/svg/svg_arch_ch05_cosyvoice3_qwen3tts_pipeline.svg)

*图 35-2 拆解三代流式演进：`VALL-E` 整句 AR+NAR 须等全句落定；`CosyVoice 2/3` 以 `25 Hz` FSQ 语义码配 `5:15` 双向交错与分块 CFM 将首包压至 `150 ms`；`Qwen3-TTS-12Hz` 以 `12.5 Hz` 双轨主干加 15 层残差预测与因果 `Code2Wav` 一步直出 `24 kHz` 波形，省去多步 ODE。*

工程上，自回归与混合流式收敛为**纯离散 Codec AR**（免 ODE、原生契合 `vLLM`）与**混合流式 AR + 因果 CFM** 两大路线；**Spark-TTS**（`arXiv:2503.01710`）则用单流双因子 `BiCodec` 同时打通零样本克隆与属性直控。下表汇总代表架构对比（全量快照与四层许可见 [`ecosystem.html#tab-sota`](../site/ecosystem.html#tab-sota)）：

| 代表体系与许可 | 路线与语音表示 | 核心机制 | 首包与精度锚点 |
|---|---|---|---|
| **Qwen3-TTS-12Hz**（`2601.15621`，Apache-2.0；另含 `25Hz` CFM 版） | 纯离散双轨 AR，`12.5 Hz`（1 语义 + 15 RVQ） | 因果 `Code2Wav` 一步直出波形，免多步 ODE | 单并发 `0.6B = 97 ms`，`1.7B = 101 ms` |
| **CosyVoice 3**（`2505.17589`，1.5B 闭源 / `0.5B-2512` Apache-2.0） | 混合流式，`25 Hz` FSQ + 分块因果 OT-CFM | `5:15` 双向交错输入 + `DiffRO` 可微奖励对齐 | CosyVoice 2 实测 `150 ms`；1.5B `ZH 0.71%` |
| **Spark-TTS**（`2503.01710`，Apache-2.0） | 单流离散 `BiCodec`（语义 + 全局属性双因子） | 纯 LLM 主干零样本克隆与性别/音高/语速直控 | 开源零样本多属性直控轻量基线 |
| **FireRedTTS-2**（`2509.02020`，Apache-2.0） | `12.5 Hz` 因果离散双 Transformer | 原生长对话上下文与跨轮音色锚定 | 首包约 `140 ms`；`ZH 1.14% / EN 1.95%` |
| **VALL-E / VALL-E 2**（`2301.02111`、`2406.05370`） | 整句级 AR（`CB1`）+ NAR（`CB2..8`） | `3 s` 续写范式；2 代首创 `RAS` 防卡带 | 离线整句出声，现代流式理论基准 |
| **VibeVoice-Realtime** / **Pocket-TTS** | 轻量连续流式 AR（`7.5 Hz` / `12.5 Hz` 潜流） | 无离散量化上限，面向纯 CPU 轻量端侧 | Pocket 100M 纯 CPU `6×` 实时（详析 §56.3） |

<a name="sec-56-1-2"></a>

### 56.1.2 核心推导：零样本续写、步级熵、光标推进与 `RAS` 防卡带

零样本续写将参考文本 $\mathbf{w}_p$、目标文本 $\mathbf{w}_y$ 与参考音频离散码 $\mathbf{a}_{1:T_p}^{(p)}$ 拼为前缀（$T_p = \mathrm{round}(D_p f_r),\ T_y = \mathrm{round}(D_y f_r)$），对照“参考字↔参考声”逐帧续写目标语音：

$$
P_{\theta}\!\left(\mathbf{a}_{1:T_y} \;\middle|\; \mathbf{w}_p, \mathbf{w}_y, \mathbf{a}_{1:T_p}^{(p)}\right) = \prod_{t=1}^{T_y} P_{\theta}\!\left(a_t \;\middle|\; \mathbf{w}_p, \mathbf{w}_y, \mathbf{a}_{1:T_p}^{(p)}, \mathbf{a}_{<t}\right) \tag{56-1}
$$

式中 $a_t$ 为第 $t$ 步待预测语音码，$\mathbf{a}_{<t}$ 为历史语音码，$\theta$ 为自回归参数。**15 秒心算**：取参考文本 `15` 词、目标 `20` 词，参考与目标各 `4 s`。`50 Hz` 下共 `435` 步（提示占 `49.4%`）；压至 `12.5 Hz` 后总步数直降 `135`（二次注意力缩约 `1/10`）；改用 `32` 步全局音色前缀仅剩 `102` 步，且阻断参考尾噪与错字泄漏。

实时捕捉卡带与漏字的最轻量探针是步级香农熵 $H_t$ 与归一化熵 $\tilde{H}_t$（单位 `nats`，均匀盲猜时取上限 $\ln V$）：

$$
H_t = -\sum_{k=1}^{V} p_{t,k}\ln p_{t,k} \in [0, \ln V], \qquad \tilde{H}_t = \frac{H_t}{\ln V} \in [0, 1] \tag{56-2}
$$

式中 $p_{t,k}$ 为第 $t$ 步词表索引 $k$ 的预测概率，$V$ 为离散码表规模。以 $V = 16$（最大熵 $\ln 16 \approx 2.77\ \mathrm{nats}$）心算：单点占 `96%` 时 $\tilde{H}_t \approx 10\%$ 触发低熵复读告警；最高码仅 `14%` 时 $\tilde{H}_t \approx 99\%$ 触发高熵失焦告警。

为避免误杀正常长元音，线上须联合行归一化交叉注意力 $\mathbf{A} \in \mathbb{R}^{T_y \times L_{\mathrm{txt}}}$ 的**文本光标质心 $\mu_t$**、**推进速度 $\Delta\mu_t$** 与**对角聚焦度 $F_{\mathrm{diag}}$**：

$$
\mu_t = \sum_{i=0}^{L_{\mathrm{txt}}-1} i \cdot A_{t,i}, \qquad \Delta\mu_t = \mu_t - \mu_{t-1}, \qquad F_{\mathrm{diag}} = \frac{1}{T_y}\sum_{t=0}^{T_y-1}\sum_{i=0}^{L_{\mathrm{txt}}-1} A_{t,i}\exp\!\left(-\frac{(\hat{t}-\hat{i})^2}{2\sigma_{\mathrm{diag}}^2}\right) \tag{56-3}
$$

式中 $A_{t,i}$ 为声学帧 $t$ 对文本位 $i$ 的注意力权重，$\hat{t} = t/(T_y-1)$ 与 $\hat{i} = i/(L_{\mathrm{txt}}-1)$ 为归一化进度，$\sigma_{\mathrm{diag}} = 0.18$。健康朗读时 $\Delta\mu_t$ 稳定为正、$F_{\mathrm{diag}} \approx 0.90$；卡带结巴时 $\Delta\mu_t$ 停滞或倒退、$F_{\mathrm{diag}}$ 跌至 `0.73` 以下；漏字则表现为 $\Delta\mu_t$ 骤跳。

一旦历史滑窗 $\mathcal{W}_t$ 显露复读，**VALL-E 2** 的**重复感知采样（RAS）**在 Softmax 前两步干预原始打分 $z_{t,k}$：连吐同一码字达 $M_{\max}$ 步直接置 $-\infty$ 硬清零，其余滑窗出现 $\mathrm{count}_{\mathcal{W}_t}(k)$ 次的码字按 $\lambda_{\mathrm{rep}} \ge 0$ 线性扣分，再经温度 $T_{\mathrm{temp}} > 0$ 重整概率：

$$
\tilde{z}_{t,k} = \begin{cases} -\infty, & \text{if } a_{t-M_{\max}:t-1} = (k,\dots,k), \\ z_{t,k} - \lambda_{\mathrm{rep}}\,\mathrm{count}_{\mathcal{W}_t}(k), & \text{otherwise}, \end{cases}
\qquad
\tilde{p}_{t,k} = \frac{\exp(\tilde{z}_{t,k}/T_{\mathrm{temp}})}{\sum_{j=1}^{V} \exp(\tilde{z}_{t,j}/T_{\mathrm{temp}})} \tag{56-4}
$$

式中 $z_{t,k}$ 与 $\tilde{z}_{t,k}$ 为干预前后对数几率，$M_{\max}$ 为连续同码硬上限，$\lambda_{\mathrm{rep}}$ 为重复惩罚系数，$T_{\mathrm{temp}}$ 为采样温度，$\tilde{p}_{t,k}$ 为重整采样概率。**手算验证**：设 $z_1 = 5,\ z_2 = 3$，滑窗内码字 `1` 已连吐 `2` 次，取 $\lambda_{\mathrm{rep}} = 2,\ T_{\mathrm{temp}} = 1$。软惩罚把码字 `1` 扣至 `5 - 4 = 1`，落后未出现的码字 `2`（`3` 分）整整 2 分，码字 `2` 概率反超至 `88.1%`；若兼设 $M_{\max} = 2$，码字 `1` 概率直接归零。注意 `75 Hz` 高帧率切忌取 $M_{\max} = 1$，以免折断正常长元音与笑声。

![图 35-3：AR 暴露偏差熵坍塌复读陷阱及温度与编解码帧率联合失稳曲线](../figures/fig30_ch06_ar_tts_entropy_loop.png)

*图 35-3 左栏显示贪婪解码在第 `46` 步跌破 `1.1–2.6 nats` 健康带并锁死在 `< 0.25 nats`，而 `RAS + Top-p` 全程稳定；右栏表明温度甜点为 $T_{\mathrm{temp}} \in [0.65, 0.95]$，且 $T_{\mathrm{temp}} = 0.8$ 时 `12.5 Hz` 失稳率（`0.70%`）远低于 `25 Hz`（`1.26%`）与 `75 Hz`（`2.09%`）。*

<a name="sec-56-1-3"></a>

### 56.1.3 流式 `TTFA` 预算、双向流式起播与前 TTS 卫生衔接

与[第 17 章 §17.4.3](06_discrete-quantization-neural-codecs-part1.md#sec-6-4-3)同口径，自回归与混合流式 TTS 的首包延迟（`TTFA`，单位 `ms`）由四段累加，进入第二包后的稳态实时率 $\mathrm{RTF}_{\mathrm{steady}}$ 按本块**新增可播时长** $N_{\mathrm{chunk}}/f_r$ 归一化：

$$
\mathrm{TTFA} = \underbrace{1000\cdot\frac{N_{\mathrm{txt}}^{\mathrm{wait}}}{R_{\mathrm{txt}}}}_{L_{\mathrm{txt\_wait}}} + \underbrace{(N_{\mathrm{chunk}} + N_{\mathrm{la}})\,t_{\mathrm{LM}}}_{L_{\mathrm{LM\_gen}}} + t_{\mathrm{dec}} + t_{\mathrm{ola}},
\qquad
\mathrm{RTF}_{\mathrm{steady}} = \frac{f_r\,(t_{\mathrm{LM}} + t_{\mathrm{dec}}/N_{\mathrm{chunk}})}{1000} < 1 \tag{56-5}
$$

式中 $N_{\mathrm{txt}}^{\mathrm{wait}}$ 为起播攒词数，$R_{\mathrm{txt}}$ 为上游吐字速率（`tok/s`），$N_{\mathrm{chunk}}$ 与 $N_{\mathrm{la}}$ 为首块帧数与前瞻帧数，$t_{\mathrm{LM}}, t_{\mathrm{dec}}, t_{\mathrm{ola}}$ 依次为单帧 LM、声学/声码解码与交叉淡化耗时（`ms`），$f_r$ 为帧率。

**实例账本（`CosyVoice 2` 读“你好世界”`200 ms` 首包）**：上游以 `40 tok/s` 吐字，双向流式交错收齐前 2 字 `"你好"`（`50 ms`）即产出首块 `3` 帧加 `2` 帧前瞻（单帧 `14 ms` 占 `70 ms`），经分块 CFM 与 HiFTNet 解码（`65 ms` + 淡化 `15 ms`）合计 `200 ms` 开口播首批 `120 ms` 声音，后台并发续算 `"世界"`。反之，若采用**句级标点切分单向 TTS**，仅等满 8–15 字逗号分句就会在 $L_{\mathrm{txt\_wait}}$ 吃掉 **`300–500 ms`**，直接击穿自然对话门槛。

![图 35-4：流式 TTS 首包延迟 TTFA 瀑布拆解——双向交错流式 vs 离线全句 NAR](../figures/svg/svg_ch05_ttfa_waterfall.svg)

*图 35-4 对比三类起播瀑布：前两行流式方案在 `100–150 ms` 开启绿色首包播放窗并后台续算，底行离线 NAR 暴露了整句等待瓶颈。*

前端输入同样须配前 TTS 文本卫生层：与[第 17 章 §17.1.3](06_discrete-quantization-neural-codecs-part1.md#sec-6-1-3)推导的 `forbidden_tokens` 屏蔽与 `g2pW`（`arXiv:2203.10430`）多音字掩码衔接，语音播报流必须与屏幕展示流硬隔离，避免在主干全局封禁 `{}` 或 `*` 导致前端 Markdown 渲染或 JSON 工具调用瘫痪。

在语音播报流内部，工程上串联上游口语对齐（`Ready to Speak`, `arXiv:2609.01246`）、解码禁词与非标准词规整（`PolyNorm`, `arXiv:2511.03080`；与 ASR 逆文本规整严格互逆），并配内联拼音覆写补充覆盖罕见姓氏与品牌名；若用户中途插话打断，上下文回滚须锚定客户端实播时钟（`AFTER`, `arXiv:2612.21839`）。

![图 35-5：前 TTS 文本卫生四级防线——口语对齐、forbidden_tokens 硬屏蔽、NSW 规整与多音字修补](../figures/fig108_concept_pre_tts_text_hygiene.png)

*图 35-5 呈现四级文本卫生管线，并标明其与上游 ASR 逆文本规整的互逆成对回归关系。*

---

<a name="sec-56-2"></a>

## 56.2 OT-CFM 唯一数学 SSOT：`G39`、求解器、Sway、Dual-CFG、声码器与少步流蒸馏

非自回归流匹配在连续梅尔谱或潜空间把整句或整块音频视作粒子 $\mathbf{x}_\tau$，沿平滑速度场并行把噪声 $\mathbf{x}_0$ 推向语音 $\mathbf{x}_1$，天然免疫复读死循环。本节完整推导全部核心公式，并与代码核 [`g39_otcfm_bimodal_euler_heun.py`](../codes/kernels/g39_otcfm_bimodal_euler_heun.py) 逐项对拍。

![图 35-6：现代声学生成唯一数学 SSOT 全景——OT-CFM 双峰速度场、Euler 与 Heun 对拍、Sway 单调域、Dual-CFG 过冲与 σ-VAE 双级走廊](../figures/svg/svg_v3_v6_01_acoustic_gen_ssot_otcfm_sigma_vae.svg)

*图 35-6 左栏 A 以 `G39` 一维双峰 `+8 / -8` 呈现 OT-CFM 速度场轨迹、等 NFE（`4/8/16`）下 Euler 与 Heun 误差对拍及 `Sway` 单调安全域 $s \in [-1, 1.7519]$；中栏 B 解析 B1 的 Dual-CFG（`c_txt / c_spk` 三次前向与 $w_1 + w_2 \le 9$ 红线）及 B2 的 `IntMeanFlow / Kyutai LSD` `1–4 NFE` 少步流蒸馏；右栏 C 衔接 §56.3 的 $\sigma$-VAE 双级香农走廊与 `VibeVoice` 120 步闭环谱半径稳定对比。*

<a name="sec-56-2-1"></a>

### 56.2.1 OT-CFM 直线路径与 `G39` 一维双峰 `+8 / -8` 闭式边缘速度场

**最优传输条件流匹配（OT-CFM，`arXiv:2210.02747`）**跳过弯曲扩散 SDE，把噪声 $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 与目标声谱 $\mathbf{x}_1 \in \mathbb{R}^{L \times D}$ 连成匀速直线（终点保留微残余标准差 $\sigma_{\min} = 10^{-4}$），并在帧级零样本克隆掩码 $\mathbf{m}_{\mathrm{bin}} \in \{0, 1\}^L$ 上仅对目标区计算速度均方误差：

$$
\begin{aligned}
\psi_\tau(\mathbf{x}_0 \mid \mathbf{x}_1) &= \bigl(1 - (1 - \sigma_{\min})\tau\bigr)\mathbf{x}_0 + \tau \mathbf{x}_1, \qquad
\mathbf{u}_\tau(\mathbf{x}_0 \mid \mathbf{x}_1) = \mathbf{x}_1 - (1 - \sigma_{\min})\mathbf{x}_0, \\
\mathcal{L}_{\mathrm{OT\text{-}CFM}}(\theta) &= \mathbb{E}_{\tau \sim \mathcal{U}[0,1],\, \mathbf{x}_0,\, (\mathbf{x}_1, \mathbf{c})}\!\left[\frac{1}{\|\mathbf{m}_{\mathrm{bin}}\|_1 D} \Bigl\| \mathbf{m}_{\mathrm{bin}} \odot \Bigl(\mathbf{v}_\theta\bigl(\psi_\tau, \tau, \mathbf{c}, (1-\mathbf{m}_{\mathrm{bin}})\odot\mathbf{x}_1\bigr) - \mathbf{u}_\tau\Bigr) \Bigr\|_F^2 \right]
\end{aligned} \tag{56-6}
$$

式中 $\tau \in [0, 1]$ 为正向流时间，$\psi_\tau$ 为插值状态，$\mathbf{u}_\tau$ 为恒定条件速度，$\mathbf{v}_\theta$ 为通常采用 AdaLN-Zero 调制 DiT 的速度场网络，$\mathbf{c}$ 为文本条件，$\mathbf{m}_{\mathrm{bin}}$ 的 `0/1` 位分别锁定参考音与目标区。取 $\sigma_{\min} \approx 0,\ x_0 = 2,\ x_1 = 6$ 即可心算：中点 $\tau = 0.5$ 处插值为 `4`，恒定速度为 `4`，参考半边零梯度泄漏。

![图 35-7：OT-CFM 直线路径与弯曲扩散路径对比及 CFG 引导矢量几何](../figures/fig92_concept_otcfm_vs_diffusion.png)

*图 35-7 对比传统扩散高曲率弯道、OT-CFM 直线条件路径与右栏 CFG 差矢量外推几何。*

![图 35-8：免显式音素时长对齐的非自回归与轻量 TTS 架构对照（F5-TTS / MaskGCT / ZipVoice-Distill / Kokoro-82M）](../figures/svg/svg_arch_ch05_f5tts_maskgct_kokoro.svg)

*图 35-8 对照四类并行拓扑：连续直线流 `F5-TTS`（`arXiv:2410.06885`）、两阶段离散掩码 `MaskGCT`（`arXiv:2409.00750`）、4 步蒸馏 `ZipVoice-Distill`（`arXiv:2506.13053`）与 82M 无扩散前馈 `Kokoro-82M`（Apache-2.0）。*

为何笔直的训练路径会在推理起点拐弯？考察代码核 `G39` 的一维对称双峰目标：源分布 $x_0 \sim \mathcal{N}(0, \sigma_0^2)$，目标为等权双峰 $\frac{1}{2}\mathcal{N}(+\mu, \sigma_1^2) + \frac{1}{2}\mathcal{N}(-\mu, \sigma_1^2)$（$\mu = 8.0,\ \sigma_0 = 1.0$），边际分量方差 $\sigma_\tau^2 = (1-\tau)^2\sigma_0^2 + \tau^2\sigma_1^2$。MSE 最优边缘速度场是所有路过 $(x, \tau)$ 的条件直线速度的后验均值，存在精确解析闭式：

$$
\begin{aligned}
m_{\mathrm{post}}(x, \tau) &= \mu \tanh\!\left(\frac{\tau \mu x}{\sigma_\tau^2}\right), \qquad
u_\tau(x) = m_{\mathrm{post}}(x, \tau) + \frac{\tau \sigma_1^2 - (1 - \tau)\sigma_0^2}{\sigma_\tau^2}\Bigl(x - \tau\, m_{\mathrm{post}}(x, \tau)\Bigr), \\
u_\tau(x)\big|_{\sigma_1 = 0} &= \frac{\mu \tanh\!\left(\frac{\tau \mu x}{(1 - \tau)^2 \sigma_0^2}\right) - x}{1 - \tau}
\end{aligned} \tag{56-7}
$$

式中 $m_{\mathrm{post}}(x, \tau)$ 为目标峰值后验均值，$\sigma_\tau^2$ 为分量边际方差，$u_\tau(x)$ 为闭式边缘速度场，末式给出双狄拉克尖峰（$\sigma_1 = 0$）退化形式。

**直觉剖析：为何 $\tau = 0,\ x = 0$ 处精确得 $u_0(0) = 0.0$？** 在原点路口，奔向 `+8` 与 `-8` 的条件直线权重严格 `50% : 50%` 对称，$\tanh(0) = 0$ 令左右拉力精确抵消，因此 **`u_0(0) = 0.0`**（`G39` 实测 `u0_at_zero = 0.0`）。只要时间微进且粒子略偏右，双曲正切迅速饱和，后验均值瞬间跳向 `+8`，速度场急弯并随后一路拉直——这正是“早期急弯、后期笔直”的几何根源。

用更小的对称双峰 $\mu = \pm 2$（$\sigma_1 = 0$）做一则 10 秒半程手算即可直观验证：在 $(\tau = 0.5,\ x = 0.5)$ 处，两峰中点分别落在 `-1` 与 `+1`，粒子距右峰仅 `0.5`、距左峰达 `1.5`，右峰后验权重骤跳至 $e^4 / (1 + e^4) \approx \mathbf{98\%}$，瞬时速度瞬间拐为 **`+2.86`** 直奔 `+2`，彻底告别早期拉锯。

<a name="sec-56-2-2"></a>

### 56.2.2 显式 Euler（1 NFE/步）vs 二阶 Heun（2 NFE/步）手算与 `G39` 等 NFE 实测

推理沿时间网格 $0 = \tau_0 < \dots < \tau_N = 1$（步长 $\Delta\tau_k$）积分速度场。**显式 Euler（`1 NFE/步`）**仅按起点斜率直冲（全局误差 $\mathcal{O}(1/N)$）；**二阶 Heun（`2 NFE/步`）**先试探终点再取起终点平均斜率校正（全局误差跃至 $\mathcal{O}(1/N^2)$）：

$$
\begin{aligned}
\mathrm{Euler:}\quad & \mathbf{x}_{k+1} = \mathbf{x}_k + \Delta\tau_k\,\tilde{\mathbf{v}}_\theta(\mathbf{x}_k, \tau_k), \\
\mathrm{Heun:}\quad & \mathbf{k}_1 = \tilde{\mathbf{v}}_\theta(\mathbf{x}_k, \tau_k), \quad \mathbf{k}_2 = \tilde{\mathbf{v}}_\theta(\mathbf{x}_k + \Delta\tau_k\,\mathbf{k}_1,\, \tau_{k+1}), \quad \mathbf{x}_{k+1} = \mathbf{x}_k + \frac{\Delta\tau_k}{2}(\mathbf{k}_1 + \mathbf{k}_2)
\end{aligned} \tag{56-8}
$$

式中 $\mathbf{x}_k$ 为当前状态，$\Delta\tau_k$ 为步长，$\mathbf{k}_1, \mathbf{k}_2$ 分别为起点与预测终点速度。**10 秒手算对拍**：检验 $x'(\tau) = 2\tau$（$x(0) = 0$，真解 $x(1) = 1.0$）走 1 步——Euler 仅看起点斜率 `0` 停在 `0.0`（**误差 `1.0`**）；Heun 取起点斜率 `0` 与终点斜率 `2` 平均得 `1.0`（**误差 `0.0`**）。在 `G39` 双峰 `+8 / -8` 场（$\sigma_1 = 0.5$，以 50 步 RK4 为参考）上做严格**等 NFE** 基准实测，Heun 在步数减半条件下仍全面大胜 Euler：

| 总前向预算（NFE） | 显式 Euler 步数 | 显式 Euler MAE | 二阶 Heun 步数 | 二阶 Heun MAE | 等 NFE 精度优势 |
|---:|---:|---:|---:|---:|---:|
| **`4 NFE`** | `4` 步 | `0.887` | `2` 步 | **`0.350`** | Heun 领先 **`2.54×`** |
| **`8 NFE`** | `8` 步 | `0.430` | `4` 步 | **`0.221`** | Heun 领先 **`1.94×`** |
| **`16 NFE`** | `16` 步 | `0.207` | `8` 步 | **`0.081`** | Heun 领先 **`2.54×`** |

![图 35-9：不同向量场与少步蒸馏的 ODE 步数—误差收敛曲线及去 CFG 蒸馏延迟压缩](../figures/fig31_ch06_otcfm_nfe_tradeoff.png)

*图 35-9 左栏验证一阶与二阶求解器的收敛斜率差，右栏展示去 CFG 叠加少步流蒸馏将声学积分压进 `31 ms`。*

<a name="sec-56-2-3"></a>

### 56.2.3 Sway Sampling 单调域、Dual-CFG 过冲与 `toy05` 实听验证

既然弯折集中在早期 $\tau \approx 0$，**F5-TTS**（`arXiv:2410.06885`）的 **Sway Sampling** 对均匀网格 $u \in [0, 1]$ 施加非线性重映射，并通过一阶导数非负锁死单调不倒流边界：

$$
f_{\mathrm{sway}}(u; s) = u + s\left(\cos\!\left(\frac{\pi}{2} u\right) - 1 + u\right),
\qquad
f'_{\mathrm{sway}}(u; s) = 1 + s\left(1 - \frac{\pi}{2}\sin\!\left(\frac{\pi}{2} u\right)\right) \ge 0 \tag{56-9}
$$

式中 $u \in [0, 1]$ 为均匀网格坐标，$s$ 为压密系数，$f_{\mathrm{sway}}(u; s)$ 为映射流时间刻度。

**单调合法域推导**：在 $u \in [0, 1]$ 上，因子 $g(u) = 1 - \frac{\pi}{2}\sin(\frac{\pi}{2}u)$ 单调递减，极值必落于两端点：$g(0) = 1$ 与 $g(1) = 1 - \frac{\pi}{2} \approx -0.5708$。由 $f'(0; s) = 1 + s \ge 0$ 得下界 $s \ge -1$，由 $f'(1; s) = 1 + s(1 - \frac{\pi}{2}) \ge 0$ 得上界 $s \le \frac{2}{\pi - 2} \approx 1.7519$。

故不发生时间倒流的充要单调域为 **$s \in [-1,\; 2/(\pi - 2) \approx 1.7519]$**。`G39` 实测确认：$s = 1.75$ 单调通过，越界取 $s = -1.2$ 或 $s = 1.80$ 立即倒流。默认 $s = -1$ 化简为 $1 - \cos(\frac{\pi}{2}u)$，零新增 NFE 将过半节点压入 $\tau < 0.30$ 早期分叉区。

![图 35-10：流匹配推理三步曲——掩码上下文条件、Sway 非均匀网格与 CFG 速度引导](../figures/fig147_concept_masked_otcfm_sway_cfg.png)

*图 35-10 串起掩码填空、`Sway (s=-1)` 早期压密与右栏 CFG 外推过冲警戒线。*

在条件锐化上，**CFG**（`arXiv:2207.12598`）沿条件差矢量外推 $w_{\mathrm{cfg}}$ 倍（脚本 `cfg_strength` $\alpha = w_{\mathrm{cfg}} - 1$）；**MegaTTS 3**（`arXiv:2502.18924`）的 **Dual-CFG** 进一步借望远镜相消拆分纯文本与纯音色方向：

$$
\begin{aligned}
\mathrm{CFG:}\quad & \tilde{\mathbf{v}}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c}) = \mathbf{v}_\theta(\varnothing) + w_{\mathrm{cfg}}\bigl(\mathbf{v}_\theta(\mathbf{c}) - \mathbf{v}_\theta(\varnothing)\bigr), \\
\mathrm{Dual\text{-}CFG:}\quad & \tilde{\mathbf{v}}_\theta = \mathbf{v}_\theta(\varnothing, \varnothing) + w_{\mathrm{txt}}\bigl(\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \varnothing) - \mathbf{v}_\theta(\varnothing, \varnothing)\bigr) + w_{\mathrm{spk}}\bigl(\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \mathbf{c}_{\mathrm{spk}}) - \mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \varnothing)\bigr)
\end{aligned} \tag{56-10}
$$

式中 $\mathbf{v}_\theta(\varnothing, \varnothing)$、$\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \varnothing)$ 与 $\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \mathbf{c}_{\mathrm{spk}})$ 分别为无条件、仅文本与联合条件速度，$w_{\mathrm{txt}}, w_{\mathrm{spk}}$ 为独立引导权重。每步需 **3 次前向**（比 CFG 多 `50%` 算力）；`G39` 样本 $\mathbf{v}_u = [0, 1],\ \mathbf{v}_a = [1, 2],\ \mathbf{v}_{ab} = [3, 5],\ w_{\mathrm{txt}} = 1.5,\ w_{\mathrm{spk}} = 2.0$ 精确得 **`[5.5, 8.5]`**。

**10 秒 CFG 过冲整数心算**：设目标元音位于 `10`，无条件速度 $v_u = 2$，偏模糊条件速度 $v_c = 6$（差值 `4`）。取 $w_{\mathrm{cfg}} = 1$ 停在 `6` 听感发闷；取 $w_{\mathrm{cfg}} = 2$ 精确命中 `2 + 2 × 4 = 10`；拉到 $w_{\mathrm{cfg}} = 8$ 则冲至 `2 + 8 × 4 = 34` 爆表过冲，在声学上把共振峰推出 `0 dBFS` 诱发刺耳硬削波。

![图 35-11：OT-CFM 十字路口拉锯弯曲与 Dual-CFG 望远镜矢量拉伸示意](../figures/svg/svg_ch05_flow_crossroads.svg)

*图 35-11 左栏呈现双峰早期拉锯与后期拉直，右栏演示 Dual-CFG 互不重复叠加的两路方向拉伸。*

![图 35-12：CFG 引导强度从 1 到 8 的共振峰包络过冲、高频纹波与失真—对齐权衡](../figures/fig32_ch06_cfg_formant_overshoot.png)

*图 35-12 显示 $w_{\mathrm{cfg}} = 2.0$ 稳守 `0 dBFS` 之下，而 $w_{\mathrm{cfg}} \ge 5.0$ 冲破满刻度并诱发 `3–8 kHz` 高频纹波（甜点 $w_{\mathrm{cfg}} \in [2.0, 3.0]$）。*

顺次试听下表仓内 `rb_add_03` 跨语种音色保持对照真声（共享导出增益 `0.866462`，源自 LibriVox Public Domain Mark 1.0，请调低音量），可直听检验零样本克隆与 Dual-CFG 解耦中“保中文源声纹包络、留英语自然韵律”的听觉目标：

| 跨语种音色保持对照（共享增益 `0.866462`） | 时长 / RMS | 声学构造与直听要点 |
|---|---:|---|
| [`rb_add_03_01_src_timbre_zh_female.ogg`](../assets/audio/real_bench/part2/rb_add_03_01_src_timbre_zh_female.ogg) | `3.77 s` / `-19.35 dBFS` | **中文源说话人参考音色**：真实中文女声（中位 $f_0 \approx 210\ \mathrm{Hz}$），作为跨语种音色迁移的源声纹包络锚点 |
| [`rb_add_03_02_crosslingual_en_matched.ogg`](../assets/audio/real_bench/part2/rb_add_03_02_crosslingual_en_matched.ogg) | `3.84 s` / `-19.25 dBFS` | **跨语种谱包络对齐英文目标**：同音域英文女声经 `70%` 长时谱包络倾斜对齐中文源音色，直听音色一致性与英语韵律保留 |

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab03_flow_matching_ode.html?embed=1" data-sim-title="Lab 3：OT-CFM 直线流、1–2 步蒸馏与 CFG 过冲">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Lab 3——OT-CFM 直线流、1–2 步蒸馏与 CFG 过冲听诊
      <span class="sim-embed-sub">按需加载 · 对比 OT-CFM 与 VP-SDE，体验 2 步 MeanFlow 并拉高 w_cfg 至 8.0 试听削波</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/lab03_flow_matching_ode.html" target="_blank" rel="noopener">新窗口打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **微玩具 `toy05` 与 Group B 真实女声 CFG 过冲实听（共享增益 `0.9565`，播放 `w8` 前请调低音量）**：运行 `.venv/bin/python scripts/omni_lab.py toy 05`（支持 `--in your_voice.wav`）复现三档对比；下表三轨基于真实女声母源调制，可对照 LibriVox 真人原声（[`rv_002_50.wav`](../assets/audio/real_voice/rv_002_50.wav)、[`rv_002_80.wav`](../assets/audio/real_voice/rv_002_80.wav)）：

| 试听音频（`2.40 s`） | $w_{\mathrm{cfg}}$ | RMS / Peak（`dBFS`） | 削波 / 高频（$\ge 2.4\ \mathrm{kHz}$） | 听辨焦点 |
|---|---:|---:|---:|---|
| [`ch06_cfg_w1_under.wav`](../codes/chapters/ch06/audio/ch06_cfg_w1_under.wav) | `1.0` | `-20.10` / `-3.74` | `0.00%` / `0.25%` | 高频滚降、发闷发糊 |
| [`ch06_cfg_w3_balanced.wav`](../codes/chapters/ch06/audio/ch06_cfg_w3_balanced.wav) | `3.0` | `-18.02` / `-1.90` | `0.00%` / `3.72%` | 清晰自然、零削波甜点 |
| [`ch06_cfg_w8_overshoot.wav`](../codes/chapters/ch06/audio/ch06_cfg_w8_overshoot.wav) | **`8.0`** | **`-5.60`** / `-1.11` | **`14.36%`** / **`17.14%`** | 响度飙 `+12.42 dB`，金属削波刺耳 |

![图 35-13：Seed-TTS-Eval 零样本克隆可懂度与说话人相似度帕累托前沿](../figures/fig33_ch06_seed_tts_frontier.png)

*图 35-13 提示两条评测边界：`SIM-o` 高于真人基准 `0.755` 可能是死贴静态参考底噪；洁净集已近饱和，选型须补看困难集与同面板盲听置信区间。*

<a name="sec-56-2-4"></a>

### 56.2.4 滑窗流匹配、声码器棋盘伪影对比、少步流蒸馏与流匹配 RL

流式落地还需翻越三道关：**块级有限前瞻**、**无伪影声码还原**与 **`1–4 NFE` 少步蒸馏及流匹配 RL**。

首先，为打破全句 DiT 的秒级首包，**Qwen2.5-Omni**（`arXiv:2503.20215`）的 Talker 流匹配解码器采用**滑窗分块有限前瞻注意力**：每个 `Current Block` 仅联动有限 `Past Block` 与固定 `Future Block`，把延迟锁在受控块窗内（图 35-14）；而 `Qwen3-TTS-12Hz` 进一步借 16 层码本加因果 `Code2Wav` 彻底取消未来前瞻块。

![图 35-14：Qwen2.5-Omni Talker 分块滑窗流匹配注意力掩码原图——Past、Current 与有限 Future Block](../figures/papers/tier1/PF-71.png)

*图 35-14（Tier-1 论文原图 `PF-71`）展示分块滑窗流匹配声学解码器的对角带掩码：每个当前块仅可见有限历史块与固定前瞻块，超出滑窗区域严格屏蔽，兼顾局部韵律衔接与首包上限。*

其次是**声码器棋盘伪影治理**。时域转置卷积（`HiFi-GAN` `arXiv:2010.05646`、`BigVGAN` `arXiv:2206.04658`）如用宽 $K$ 印章按步幅 $S$ 盖章，仅当 $S \mid K$ 时覆盖重数 $m[n]$ 处处齐平，否则在 $f_s/S$ 处爆出棋盘嗡鸣；频域复谱加固定 iSTFT（`Vocos` `arXiv:2306.00814`、`HiFTNet`）预测对数幅度与单位圆相位 $(\cos\hat{\phi}, \sin\hat{\phi})$，从架构上绕开转置卷积：

$$
m[n] = \sum_{t=0}^{N_{\mathrm{in}}-1}\mathbb{I}(tS \le n < tS + K) \ \text{uniform} \iff S \mid K,
\qquad
\hat{X}[k,\ell] = \exp(\hat{a}[k,\ell])\bigl(\cos\hat{\phi}[k,\ell] + \mathrm{j}\sin\hat{\phi}[k,\ell]\bigr), \quad L_{\mathrm{tail}} = N_{\mathrm{fft}} - H \tag{56-11}
$$

式中 $m[n]$ 为输出点 $n$ 的重叠覆盖重数，$S, K$ 为步幅与核宽，$\hat{X}[k,\ell]$ 为预测复谱，$L_{\mathrm{tail}}$ 为流式 iSTFT 尾缓存点数（`1024 - 256 = 768` 点）。心算验证：$S = 2$ 下，$K = 5$ 令内部点覆盖呈 **`3, 2, 3, 2, 3`** 锯齿，改为 $K = 4$ 则齐平为 **`2, 2, 2, 2, 2`**，棋盘嗡声归零（零咔哒因果环形缓存详衔接[第 17 章 §17.4.2](06_discrete-quantization-neural-codecs-part1.md#sec-6-4-2)）。

第三道关是把 16–32 NFE 压进 **`1–4 NFE` 少步流匹配蒸馏**。在弯曲速度场上硬砍 2 步 Euler 会冲出弯道崩塌（可试听：[`16 步参考`](../codes/chapters/ch13/audio/ch13_ode_16step_reference.wav) vs [`朴素 2 步 Euler`](../codes/chapters/ch13/audio/ch13_ode_2step_naive_euler_collapse.wav)〔`-19.7 dB`〕 vs [`2 步 MeanFlow`](../codes/chapters/ch13/audio/ch13_ode_2step_meanflow_clean.wav)〔`+18.9 dB`〕）。继早期一致性与 Shortcut 探索之后，前沿收敛为免 JVP 显存税的 **`IntMeanFlow`**（`arXiv:2510.07979`，演进自 `MeanFlow`, `arXiv:2505.13447`）与免教师的 **`Kyutai LSD`**（`arXiv:2505.18825`）：

$$
\begin{aligned}
\mathrm{IntMeanFlow:}\quad & \mathbf{u}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}) = \frac{1}{\tau_{\mathrm{dst}} - \tau_{\mathrm{src}}}\int_{\tau_{\mathrm{src}}}^{\tau_{\mathrm{dst}}}\mathbf{v}(\mathbf{z}_s, s)\,\mathrm{d}s = \mathbf{v} + (\tau_{\mathrm{dst}} - \tau_{\mathrm{src}})\!\left(\frac{\partial \mathbf{u}}{\partial \mathbf{z}}\mathbf{v} + \frac{\partial \mathbf{u}}{\partial \tau_{\mathrm{src}}}\right), \\
\mathrm{Kyutai\ LSD:}\quad & \frac{\partial}{\partial \tau_{\mathrm{dst}}}\, f_\phi(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}, \mathbf{h}_t) = \mathbf{b}_{\tau_{\mathrm{dst}}}\!\bigl(f_\phi(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}, \mathbf{h}_t),\; \mathbf{h}_t\bigr)
\end{aligned} \tag{56-12}
$$

式中 $\mathbf{u}$ 为区间 $[\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}]$ 平均弦速度，$\mathbf{v}$ 为瞬时速度，$f_\phi$ 为双时间流映射头，$\mathbf{b}_{\tau_{\mathrm{dst}}}$ 为终点瞬时速度场，$\mathbf{h}_t$ 为主干条件隐态。`IntMeanFlow` 用积分均速省去昂贵 JVP 反传并可同步吸收 CFG；`Kyutai LSD` 靠半群自洽与终点切速偏导练出 1 步直达隧道，但生产首选 **`2–4 NFE`** 以免擦音轻微发哑。

在预训练后的强化学习阶段，确定性 ODE 缺乏步级概率密度。除[第 26 章 §26.5](28_audio-online-rl-grounding-mgrd-selfsup.md#sec-28-5)介绍的前向正拉负推 **`DiffusionNFT`**（`arXiv:2509.16117`）与离散直通 **`DiffRO`**（`arXiv:2507.05911`）外，音频原生流匹配 RL **`FlowTTS-GRPO`**（`arXiv:2606.23190`，借鉴视觉 `Flow-GRPO`, `arXiv:2505.05470`）在逆向去噪时间 $\tau_{\mathrm{rev}} = 1 - \tau \in (0, 1)$ 下构建随机转移。

此处速度场 $\mathbf{v}_\theta$ 沿逆向加噪时间 $\tau_{\mathrm{rev}}$ 递增方向定义（$\boldsymbol{\epsilon} - \mathbf{x}_{\mathrm{data}}$，与式 `(35-6)` 正向流速度 $\mathbf{x}_1 - \mathbf{x}_0$ 反号）。据此可由 Tweedie 得分 $\nabla_{\mathbf{x}}\ln p_{\tau_{\mathrm{rev}}} = -[\mathbf{x}_{\tau_{\mathrm{rev}}} + (1-\tau_{\mathrm{rev}})\mathbf{v}_\theta]/\tau_{\mathrm{rev}}$ 构造同边际分布等价反向 SDE，并经 Euler–Maruyama 离散导出闭式步级高斯对数似然：

$$
\begin{aligned}
\mathrm{d}\mathbf{x}_{\tau_{\mathrm{rev}}} &= \left[\mathbf{v}_\theta(\mathbf{x}_{\tau_{\mathrm{rev}}}, \tau_{\mathrm{rev}}) - \frac{\sigma_{\tau_{\mathrm{rev}}}^2}{2}\,\nabla_{\mathbf{x}}\ln p_{\tau_{\mathrm{rev}}}(\mathbf{x}_{\tau_{\mathrm{rev}}})\right]\mathrm{d}\tau_{\mathrm{rev}} + \sigma_{\tau_{\mathrm{rev}}}\,\mathrm{d}\bar{\mathbf{w}}_{\tau_{\mathrm{rev}}}, \\
\boldsymbol{\mu}_\theta &= \mathbf{x}_{\tau_{\mathrm{rev}}} - \left[\mathbf{v}_\theta + \frac{\sigma_{\tau_{\mathrm{rev}}}^2}{2\tau_{\mathrm{rev}}}\bigl(\mathbf{x}_{\tau_{\mathrm{rev}}} + (1-\tau_{\mathrm{rev}})\mathbf{v}_\theta\bigr)\right]\Delta\tau_{\mathrm{rev}}, \\
\ln \pi_\theta(\mathbf{x}_{\tau_{\mathrm{rev}}-\Delta\tau_{\mathrm{rev}}} \mid \mathbf{x}_{\tau_{\mathrm{rev}}}) &= -\frac{\|\mathbf{x}_{\tau_{\mathrm{rev}}-\Delta\tau_{\mathrm{rev}}} - \boldsymbol{\mu}_\theta\|_2^2}{2\sigma_{\tau_{\mathrm{rev}}}^2 \Delta\tau_{\mathrm{rev}}} + \mathrm{const}
\end{aligned} \tag{56-13}
$$

式中 $\sigma_{\tau_{\mathrm{rev}}}$ 为步级注入噪声标准差，$\mathrm{d}\bar{\mathbf{w}}_{\tau_{\mathrm{rev}}}$ 为反向维纳增量，$\boldsymbol{\mu}_\theta$ 为单步转移均值，$\ln\pi_\theta$ 为可供第 25 章 GRPO/DAPO 消费的策略对数似然。注意双端奇异边界：$\tau_{\mathrm{rev}} \to 0^+$ 时 $1/\tau_{\mathrm{rev}}$ 发散、$\sigma_{\tau_{\mathrm{rev}}} \to 0^+$ 时分母趋零引爆比率，工程取 $\sigma_{\tau_{\mathrm{rev}}} = a\sqrt{\tau_{\mathrm{rev}}/(1-\tau_{\mathrm{rev}})}$ 跳过末步，且须重调音频高频噪声表。

无论下游采用何种对齐算法，TTS 向上游（第 26 章）暴露的奖励统一封装为**四维归一化接口** $R_{\mathrm{TTS}} = \sum_{j=1}^4 w_j r_j$ 并叠加最小值短板护栏（防 `WaveRL`, `arXiv:2612.18324` 揭露的单 WER 机械腔）：

| TTS 典型失效 | 归一化奖励接口 | 单指标刷分反例 |
|---|---|---|
| **漏字 / 吞音** | 可懂度 $r_{\mathrm{intel}} = \mathrm{clip}(1 - \mathrm{WER}, 0, 1)$ | 纯追低 WER 诱发机械拖慢播音腔 |
| **音色漂移** | 音色保真 $r_{\mathrm{sim}} = \mathrm{clip}(\mathrm{SIM\text{-}o}, 0, 1)$ | 纯追高 `SIM-o` 复读参考音底噪与平调 |
| **时长失控** | 时长贴合 $r_{\mathrm{dur}} = \exp(-2\lvert\ln(D_{\mathrm{gen}}/D_{\mathrm{ref}})\rvert)$ | 锁死时长吞掉换气停顿，显得急促窒息 |
| **复读 / 嗡鸣** | 稳定性 $r_{\mathrm{stab}} = \exp(-0.75\, N_{\mathrm{loop}})$ | 过度惩罚重复误伤叠词与自然笑声 |

<a name="sec-56-2-5"></a>

### 56.2.5 情感解耦、多人播客韵律、局部改词与无切分发音质检

属性解耦（`NaturalSpeech 3`, `arXiv:2403.03100`；`Vevo / Vevo2`, `arXiv:2502.07243`, `arXiv:2508.16332`）把内容、韵律与音色压入近似正交子空间，将跨属性线性泄漏方差 $R^2$ 压降逾 `95%`。试听下表本仓 Audio Pack v2 同人同句四情受控对照（锁定同一声线与文本“今天下午三点在会议室讨论新方案。”，共享增益 `1.004`，如实标注为离线受控合成，请调低音量），可亲耳验证时长严格 `悲伤 > 中性 > 开心 > 愤怒`，中位 $f_0$ 与 $f_0$ IQR 严格反向单调分离：

| 试听音轨（`16 kHz`，同人同句） | 时长 | 中位 $f_0$ / $f_0$ IQR | RMS（`dBFS`） | 听辨焦点 |
|---|---:|---:|---:|---|
| [`emo_same_text_sad.wav`](../assets/audio/v2/scenes/emo_same_text_sad.wav) | **`4.99 s`** | `148 Hz` / `71 Hz` | `-18.5` | 最慢最低沉、音调窄平 |
| [`emo_same_text_neutral.wav`](../assets/audio/v2/scenes/emo_same_text_neutral.wav) | `3.24 s` | `237 Hz` / `104 Hz` | `-18.1` | 平稳基准语速与基频 |
| [`emo_same_text_happy.wav`](../assets/audio/v2/scenes/emo_same_text_happy.wav) | `2.57 s` | `310 Hz` / `146 Hz` | `-17.8` | 轻快上扬、起伏活泼 |
| [`emo_same_text_angry.wav`](../assets/audio/v2/scenes/emo_same_text_angry.wav) | **`2.09 s`** | **`356 Hz` / `183 Hz`** | `-17.6` | 急促高耸、`4–8 kHz` 锐度飙升 |

多人播客拒绝生硬插静音，靠**非对称话轮偏移（FTO）**（换轮 `+150～250 ms`、附和抢话负 FTO 重叠）与**跨轮基频协同**（协同系数 $\alpha_{\mathrm{ent}} = 0.25$）还原自然互动（图 35-15）。在非自回归离散侧，**MaskGCT**（`arXiv:2409.00750`）按余弦掩码率 $\gamma(r/R) = \cos(\frac{\pi r}{2R})$ 经两阶段 `T2S / S2A` 迭代解蔽——$L = 100,\ R = 8$ 时前两轮仅揭 `8` 格锁定重读元音骨架，最后两轮加速填满 `38` 格细节，既防早期误判放大又为 §56.4 的连续时间吸收态离散扩散埋下伏笔。

![图 35-15：多人播客双平行声轨负 FTO 重叠调度与跨轮基频协同对照](../figures/fig109_concept_podcast_dialogue_prosody.png)

*图 35-15 展示总重叠 `11.6%` 的负 FTO 附和抢话带与柔和基频靠拢如何消除机械切音感。*

单向因果模型也能做到双向可见变长改词：**`VoiceCraft`**（`arXiv:2403.16973`）把本仓原音 [`hero_zh_cafe_clean_3200ms.wav`](../assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav) 中的 5 字旧段 `[三楼咖啡馆]` 拆为 `[L, E, R]`，丢弃 `E` 留 `<MASK>`、把右文 `R` 提前拼在中间并在末尾再加 `<MASK>` 构成 `[L, <MASK>, R, <MASK>]`，由因果解码器从末尾变长续写 7 字新词 `"四楼会议室大厅"` 至 `<END>` 后无损插回——因 `L` 与 `R` 全在当前点左侧，单向下三角掩码天然同时看见左右语境且不受原帧长限制（零训练换声另见 `kNN-VC`, `arXiv:2305.18975`；指令编辑见 `Step-Audio-EditX`, `arXiv:2511.03601`）。

上线前自动揪出多音字错读与吞音，可用**无切分 CTC 发音质检探针 `GOP-SF`**（`arXiv:2507.16838`）替代易被切分偏移误杀的强制对齐 `GOP-FA`：

$$
\mathrm{GOP}_{\mathrm{SF}}(u;\, \mathbf{y}, \mathbf{X}) = \ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X}) - \mathrm{logsumexp}_{q \in \mathcal{V}}\!\left(\ln P_{\mathrm{CTC}}(\mathbf{y}_{u \leftarrow q} \mid \mathbf{X})\right) \le 0 \tag{56-14}
$$

式中 $\mathbf{y}$ 为目标音素串，$\mathbf{y}_{u \leftarrow q}$ 为第 $u$ 槽换为候选音素 $q \in \mathcal{V}$ 的对照串，$\ln P_{\mathrm{CTC}}$ 为全路径边际对数似然。语速令 `/ae/` 右移 1 帧时，`GOP-FA` 误跌至 `-1.51`，而 `GOP-SF` 稳守 `-0.01`，仅真错读才罚至 `-4.76`（图 35-16）。

![图 35-16：强制对齐 GOP-FA 与无切分 GOP-SF 在切分漂移下的抗误报对比](../figures/fig34_ch06_capt_gop_scoring.png)

*图 35-16 显示旧窗错吃邻帧致 `GOP-FA` 误判，而 `GOP-SF` 经全路径边缘化稳守满分附近。*

---

<a name="sec-56-3"></a>

## 56.3 无 Tokenizer 连续潜空间音频语言模型：香农容量、MELLE、$\sigma$-VAE 与非对称 AudioVAE

把连续声波硬切成离散码本如同把油画转为马赛克，带来速率—失真上限、多码本序列膨胀 $(Q\times)$ 与延迟滞后 $(Q-1)$ 帧，以及 STE 梯度偏置。本节拆解彻底拆除离散码本的连续潜空间音频语言模型。

<a name="sec-56-3-1"></a>

### 56.3.1 连续香农容量账本与无 Tokenizer 双架构全景

在编码失真、VAE 注入噪声与预测不确定性构成的等效高斯底噪下，$D$ 维连续潜帧（线性信噪比 $\mathrm{SNR} = 10^{\mathrm{SNR}_{\mathrm{dB}}/10}$、帧率 $f_r$）的单帧有效香农容量 $C_{\mathrm{frame}}$ 与等效码率 $R_{\mathrm{cont}}$ 为：

$$
C_{\mathrm{frame}} = \frac{D}{2}\log_2\!\bigl(1 + \mathrm{SNR}\bigr), \qquad R_{\mathrm{cont}} = f_r\,C_{\mathrm{frame}} \tag{56-15}
$$

式中 $D$ 为潜向量维数，$\mathrm{SNR}$ 为线性信噪比，$f_r$ 为帧率。取 `12.5 Hz`（每帧 `80 ms`，`10 s` 共 `125` 帧），32 维 `20 dB`（$\mathrm{SNR}=100$）连续潜流单帧容量达 $16\log_2(101) \approx \mathbf{106.53\ \mathrm{bits/frame}}$、码率 **`1,331.6 bps`**，零序列膨胀、零码本滞后即超越 8 层 `Mimi` 离散流（`1.21×`）：

| 账本维度 | 8-RVQ 离散流（Mimi，$V_q=2{,}048$） | 32 维连续潜流（CALM，`20 dB` SNR） |
|---|---|---|
| **`10 s` 主干序列长** | 展平 `1,000` Token（膨胀 `8×`） | 仅 **`125` 帧**（每帧 1 槽） |
| **延迟模式固有滞后** | $(8 - 1) \times 80 = \mathbf{560\ \mathrm{ms}}$ | **`0 ms`** |
| **单帧有效容量 / 码率** | `88 bits/frame` / `1,100.0 bps` | **`106.53 bits/frame` / `1,331.6 bps`** |

![图 35-17：无 Tokenizer 连续潜空间双架构对照——Kyutai CALM / Pocket-TTS 与 Microsoft VibeVoice](../figures/fig132_concept_continuous_lm_calm_vibevoice.png)

*图 35-17 左栏 `(a)` 展示 `12.5 Hz` 连续 Mimi-VAE 配 1 步 LSD 流映射头；右栏 `(b)` 展示 `7.5 Hz` 双路 $\sigma$-VAE 将 90 分钟播客压入 `64K` 窗口并锁定稳态后验带。*

![图 35-18：无 Tokenizer 连续潜空间自回归与吸收态掩码离散扩散双路线全景](../figures/svg/svg_arch_ch17_continuous_diffusion_full_map.svg)

*图 35-18 上栏串联 `MELLE → VibeVoice → CALM → VoxCPM2` 连续演进，下栏对照 `DIFFA-2` 全句双向解蔽与 `BD3-LM` 分块因果 KV 缓存加速。*

<a name="sec-56-3-2"></a>

### 56.3.2 变分高斯连续自回归与 `MELLE` 频谱通量损失

确定性均方误差回归连续梅尔谱会在多峰音节取模糊均值，且因相邻 `10 ms` 帧高度自相关诱发机械复制停滞。**MELLE**（`arXiv:2407.08551`）用重参数化对角高斯头恢复随机性，把解析 KL 先验中心架在真值帧 $\mathcal{N}(\mathbf{y}_t^{\mathrm{gt}}, \mathbf{I})$ 上锁住方差，并叠带负号的**频谱通量损失** $\mathcal{L}_{\mathrm{flux}}$ 逼迫预测远离上一帧真值：

$$
\begin{aligned}
\bigl[\boldsymbol{\mu}_t,\; \ln\boldsymbol{\sigma}_t^2\bigr] &= \mathbf{W}_G \mathbf{h}_t + \mathbf{b}_G, \qquad \mathbf{z}_t = \boldsymbol{\mu}_t + \boldsymbol{\sigma}_t \odot \boldsymbol{\epsilon}, \qquad \mathcal{L}_{\mathrm{MELLE}} = \mathcal{L}_{\mathrm{reg}} + \lambda_{\mathrm{KL}}\mathcal{L}_{\mathrm{KL}} + \lambda_{\mathrm{flux}}\mathcal{L}_{\mathrm{flux}} + \lambda_{\mathrm{stop}}\mathcal{L}_{\mathrm{stop}}, \\
\mathcal{L}_{\mathrm{KL}} &= \frac{1}{2}\sum_{t=0}^{T-1}\sum_{d=1}^{D}\Bigl(\sigma_{t,d}^2 + (\mu_{t,d} - y_{t,d}^{\mathrm{gt}})^2 - 1 - \ln\sigma_{t,d}^2\Bigr), \qquad \mathcal{L}_{\mathrm{flux}} = -\sum_{t=1}^{T-1}\bigl\|\boldsymbol{\mu}_t - \mathbf{y}_{t-1}^{\mathrm{gt}}\bigr\|_1
\end{aligned} \tag{56-16}
$$

式中 $\boldsymbol{\mu}_t, \boldsymbol{\sigma}_t$ 为变分头均值与标准差，$\mathcal{L}_{\mathrm{reg}}$ 为预细化与 PostNet 的 $L_1+L_2$ 回归项，$\lambda_{\mathrm{KL}}, \lambda_{\mathrm{flux}}, \lambda_{\mathrm{stop}}$ 原文取 `0.1 / 0.5 / 1.0`。4 维对角高斯单步手算（$\sigma = 0.5$、残差平方和 `0.18`）得负对数似然 `1.26 nats`；在演化谱场中，抄写上一帧的通量为 `0.00`、总损达 **`8.28`**，动态跟随则将通量压至 **`-3.46`**、总损降至 **`0.62`**。

<a name="sec-56-3-3"></a>

### 56.3.3 $\sigma$-VAE 双级香农走廊、李雅普诺夫稳定下界与 `VibeVoice` 120 步闭环谱半径

连续自回归长句如同反复复印复印件：第 $t$ 步误差一旦被放大并喂回第 $t+1$ 步，数十秒即崩裂啸叫。**VibeVoice**（`arXiv:2508.19205`）用固定分布噪声注入 **$\sigma$-VAE** 剥夺编码器压零方差（左悬崖）的自由度，并以六级步幅链 `[8, 5, 5, 4, 2, 2]` 将 `24 kHz` 压至 `7.5 Hz`（`64k` 窗口留 `20%` 文本后承载 **`116.5 分钟`**，续航为 `50 Hz` 8-RVQ 的 `53×`）：

$$
\mathbf{z}_t = \boldsymbol{\mu}_\phi(\mathbf{x})_t + |\sigma_{\mathrm{inj}}| \odot \boldsymbol{\epsilon}_t \quad \bigl(\boldsymbol{\epsilon}_t \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{64})\bigr),
\qquad
R_{\mathrm{VibeVoice}} = 8 \times 5 \times 5 \times 4 \times 2 \times 2 = 3{,}200 \implies f_r = 7.5\ \mathrm{Hz} \tag{56-17}
$$

式中 $\boldsymbol{\mu}_\phi(\mathbf{x})_t \in \mathbb{R}^{64}$ 为声学编码器均值，$\sigma_{\mathrm{inj}} \sim \mathcal{N}(0, C_\sigma^2)$ 取绝对值作为注入噪声尺度（下述稳态分析直接以 $\sigma_{\mathrm{inj}}$ 记其等效尺度），$R_{\mathrm{VibeVoice}}$ 为总下采样倍率。

训练期注入噪声迫使预测器乘上维纳岭收缩阻尼因子 $\gamma(\sigma_{\mathrm{inj}}) = \sigma_z^2 / (\sigma_z^2 + \sigma_{\mathrm{inj}}^2)$。在平稳转移 $a$ 与开环扰动增益 $\eta$ 下，闭环谱半径 $\lambda_{\mathrm{cl}} = \gamma(\sigma_{\mathrm{inj}})(a + \eta)$。要求李雅普诺夫稳定 $|\lambda_{\mathrm{cl}}| < 1$ 导出**稳定下界 $\sigma_{\min}$**，要求 $D$ 维通道保住最低有效码率 $R_{\min}$ 导出**香农容量上界 $\sigma_{\max}$**（防过噪后验坍缩右悬崖）：

$$
\sigma_{\mathrm{inj}} > \sigma_{\min} \triangleq \sigma_z\sqrt{\max(a + \eta - 1,\; 0)},
\qquad
\sigma_{\mathrm{inj}} \le \sigma_{\max} \triangleq \frac{\sigma_z}{\sqrt{2^{2 R_{\min} / (D f_r)} - 1}} \tag{56-18}
$$

式中 $\sigma_z$ 为信号单维标准差，$a, \eta$ 为转移与扰动系数，$\sigma_{\min}$ 与 $\sigma_{\max}$ 共同划定安全走廊。**3 步心算**：初始偏移 `1.00`、开环放大 `1.1`，无正则 3 步膨胀至 `1.33`；开启 $\sigma$-VAE 得 $\gamma = 0.8$ 后谱半径跌至 `0.88`，3 步收束回 **`0.68`**。

代入 VibeVoice 参数 $a = 0.96,\ \eta = 0.08,\ \sigma_z^2 = 0.50,\ D = 64,\ f_r = 7.5\ \mathrm{Hz}$ 得 **$\sigma_{\min} = 0.1414$**：单路全频（`1,000 bps`）走廊窄至 `[0.1414, 0.172]`；并联语义支路令声学仅担 `500 bps` 残差，放宽至 `[0.172, 0.393]`（若窄潜维 $D = 16$，上界塌至 `0.0022 < 0.1414` 彻底无解）。下表保留 **VibeVoice 120 步闭环谱半径完整实测**：

| 噪声档位 $\sigma_{\mathrm{inj}}$ | 岭收缩 $\gamma$ | 闭环谱半径 $\lambda_{\mathrm{cl}}$ | 120 步误差与末帧 RMS | 有效声学码率 | 双级走廊判定 |
|---|---:|---:|---|---:|---|
| `0.00`（无噪） | `1.000` | `1.040 > 1` | 放大 `111×` / RMS **`12.62`** | 无注入瓶颈 | 左悬崖：指数发散 |
| `0.10`（欠噪） | `0.980` | `1.020 > 1` | 放大 `10.3×` / 持续抬头 | `1,361 bps` | 低于 `0.1414`，失稳 |
| **`0.35`（稳态）** | **`0.803`** | **`0.835 < 1`** | RMS 压至 **`0.094`**（降 **`134×`**） | **`563 bps`** | 稳落双路带 `[0.172, 0.393]` |
| `2.00`（过噪） | `0.111` | `0.116 < 1` | 收敛但信号淹没 | **`40.8 bps`** | 右悬崖：后验坍缩 |

![图 35-19：连续潜空间暴露偏差漂移与 σ-VAE 双级香农稳定走廊（120 步误差压缩 134 倍）](../figures/fig72_ch15_sigma_vae_posterior.png)

*图 35-19 左栏印证 $\sigma = 0.35$ 将 120 步末帧 RMS 从 `12.62` 压至 `0.094`；右栏标出单路严带 `[0.1414, 0.172]` 与双路宽带 `[0.172, 0.393]`。*

为建模单步多峰声学分布，VibeVoice 在 Qwen2.5 顶层外挂 4 层轻量扩散头，沿逆向时间 $\tau_{\mathrm{rev}} \in [0, 1]$ 优化逐 Token 扩散损失（NTD）：

$$
\mathcal{L}_{\mathrm{NTD}}(\theta, \psi) = \mathbb{E}_{t,\, \tau_{\mathrm{rev}},\, \boldsymbol{\epsilon}}\!\left[\Bigl\|\boldsymbol{\epsilon}_\psi\!\bigl(\sqrt{\bar{\alpha}_{\tau_{\mathrm{rev}}}}\,\mathbf{z}_t + \sqrt{1 - \bar{\alpha}_{\tau_{\mathrm{rev}}}}\,\boldsymbol{\epsilon},\; \tau_{\mathrm{rev}},\; \mathbf{h}_t\bigr) - \boldsymbol{\epsilon}\Bigr\|_2^2\right] \tag{56-19}
$$

式中 $\bar{\alpha}_{\tau_{\mathrm{rev}}}$ 为逆向信噪保留系数，$\boldsymbol{\epsilon}_\psi$ 为 4 层扩散头（`123M / 40M`），$\mathbf{h}_t$ 为主干隐态。GPU 端 10 步配 CFG（`20 NFE`）单帧约 `51 ms`（$\mathrm{RTF} \approx 0.38$），但搬上 CPU 仍会被多步 NFE 卡死。

<a name="sec-56-3-4"></a>

### 56.3.4 `Kyutai CALM / Pocket-TTS` 1 步 LSD 与 `VoxCPM2` 非对称 AudioVAE

为攻克纯 CPU 实时红线，**Kyutai CALM**（`arXiv:2509.06926`）与 100M **Pocket-TTS** 去掉 Mimi 的 RVQ 改为 `12.5 Hz`、32 维连续 Mimi-VAE，并在出口改用式 `(35-12)` 经 **LSD** 蒸馏收敛的 1 步 MLP 流映射头：推理仅按温度 $T_{\mathrm{temp}}$ 采一次高斯噪声 $\boldsymbol{\epsilon}' \sim \mathcal{N}(\mathbf{0}, T_{\mathrm{temp}}\mathbf{I})$，以 **`1 NFE`** 直出潜帧 $\hat{\mathbf{z}}_t = f_\phi(\boldsymbol{\epsilon}', 0, 1, \mathbf{h}_t)$。

在 `12.5 Hz`（`80 ms/帧`）笔记本 CPU 账本（主干 `11.0 ms`、流头单次 `2.0 ms`）下，16 步 CFG 流匹配（`32 NFE`）耗时 `75.0 ms`（$\mathrm{RTF} = 0.94$），而 **1 步 LSD** 仅耗 **`13.0 ms`**（$\mathrm{RTF} = 0.16$，达 **`6.15×` 实时**，提速 `5.77×`）；同向开源 `MingTok-Audio`（`arXiv:2511.05516`）进一步验证了 `50 Hz` 无 VQ 连续表征统一理解与生成的潜力。

为何普通流匹配不能直接硬砍成 1 步欧拉推理？考察二维旋转螺线流 $\mathbf{x}(\tau) = \mathbf{z}_t + (1 - \tau)\mathbf{R}(\omega\tau)(\mathbf{x}_0 - \mathbf{z}_t)$（目标 `[0, 0]`、起点 `[1, 0]`、转角 $\omega = \pi/2$）：起点切速为 `[-1, +1.57]`，1 步欧拉沿切线直飞至 `[0, +1.57]` 跑偏 `1.57`（四维强弯 $\omega = 2.4\ \mathrm{rad}$ 时更飙至 `8.08`），唯有 `LSD` 直接拟合起终点直达弦映射才能在 `1 NFE` 跨过弯道。

面向 `16 kHz` 输入到 `48 kHz` 录音室全频带输出的不对称需求，**VoxCPM2**（`arXiv:2606.06928`, Apache-2.0）提出**非对称 AudioVAE V2**：编码器以 `[2, 5, 8, 8]`（$R_{\mathrm{enc}} = 640$）压至 `25 Hz`、64 维潜帧，解码器以 `[8, 6, 5, 2, 2, 2]`（$R_{\mathrm{dec}} = 1{,}920$）原生输出 `48 kHz` 波形，深层语义主干嵌 512 维 9 级半离散 FSQ 抗漂移，再由 12 层局域块流匹配 `LocDiT` 恢复细节：

$$
\rho_{\mathrm{asym}} = \frac{R_{\mathrm{dec}}}{R_{\mathrm{enc}}} = \frac{1{,}920}{640} = 3.0,
\qquad
\Delta f_{\mathrm{Nyquist}} = \frac{f_{s,\mathrm{out}} - f_{s,\mathrm{in}}}{2} = 24.0 - 8.0 = +16.0\ \mathrm{kHz} \tag{56-20}
$$

式中 $\rho_{\mathrm{asym}}$ 为非对称超分倍率，$\Delta f_{\mathrm{Nyquist}}$ 为单边奈奎斯特带宽净增量。注意该超分属基于人声先验的生成式高频补全，不对分布外乐器泛音或工业测声高频指纹构成物理保真保证。

---

<a name="sec-56-4"></a>

## 56.4 吸收态掩码离散扩散、块扩散 KV 复用与 `VRPO` 对偶偏好对齐

双向离散扩散打破严格左到右打字限制，原生支持无缝原位改词与多槽并行解码；其工程落地依赖 **ELBO 失效率配平**、**`BD3-LM` 块扩散 KV 复用**与 **`VRPO` 对偶降方差**三大支柱。

![图 35-20：吸收态掩码离散扩散、BD3-LM 块扩散 KV 复用与 VRPO 对偶降方差全景](../figures/svg/svg_v3_v6_02_discrete_diff_vrpo_bd3lm.svg)

*图 35-20 左栏呈现 `Case-11` 八词句 4 步负熵锚定解蔽，中栏呈现 `BD3-LM` 块间固化 KV 将首包压至 `17.2 ms`（提速 `26.45×`），右栏上半部 C1 呈现 `VRPO` 对偶配对实现 `5.94×` 降噪与 `6.4×` 琴生消偏，右栏下半部 C2 呈现 AR `RAS` 步级香农熵 $H_t$ 防卡带回环（稳居 `1.1–2.6 nats` 走廊，防贪婪解码在第 `46` 步锁死）。*

<a name="sec-56-4-1"></a>

### 56.4.1 吸收态 `[M]` 前向加噪、ELBO 天平与 `Case-11` 走查及六段实听

吸收态离散扩散（`MDLM`, `arXiv:2406.07524`；`LLaDA`, `arXiv:2502.09992`）沿离散掩码时间 $\tau_{\mathrm{mask}} \in (0, 1]$ 以留存概率 $\bar{\alpha}_{\tau_{\mathrm{mask}}}$ 保留原词或永久涂黑为 `[M]`。在 SUBS 参数化下，连续时间负 ELBO 化简为带失效率配重 $w(\tau_{\mathrm{mask}}) = -\bar{\alpha}'_{\tau_{\mathrm{mask}}}/(1 - \bar{\alpha}_{\tau_{\mathrm{mask}}})$ 的掩码交叉熵：

$$
\begin{aligned}
q(x_{\tau_{\mathrm{mask}},i} \mid x_{0,i}) &= \bar{\alpha}_{\tau_{\mathrm{mask}}}\,\delta_{x_{\tau_{\mathrm{mask}},i},\, x_{0,i}} + (1 - \bar{\alpha}_{\tau_{\mathrm{mask}}})\,\delta_{x_{\tau_{\mathrm{mask}},i},\, [\mathrm{M}]}, \\
\mathcal{L}_{\mathrm{MDM}}(\theta) &= -\mathbb{E}_{\tau_{\mathrm{mask}} \sim \mathcal{U}(0,1],\, (\mathbf{p}_0, \mathbf{r}_0),\, \mathbf{r}_{\tau_{\mathrm{mask}}} \sim q}\!\left[\frac{-\bar{\alpha}'_{\tau_{\mathrm{mask}}}}{1 - \bar{\alpha}_{\tau_{\mathrm{mask}}}}\sum_{i=1}^{L'} \mathbb{I}\!\bigl[r_{\tau_{\mathrm{mask}},i} = [\mathrm{M}]\bigr]\,\ln p_\theta\!\bigl(r_{0,i} \mid \mathbf{p}_0, \mathbf{r}_{\tau_{\mathrm{mask}}}\bigr)\right]
\end{aligned} \tag{56-21}
$$

式中 $\mathbf{p}_0$ 为固定提示，$\mathbf{r}_0 \in \mathcal{V}^{L'}$ 为待生成目标，$\delta_{a,b}$ 为克罗内克指示符。在线性调度 $\bar{\alpha}_{\tau_{\mathrm{mask}}} = 1 - \tau_{\mathrm{mask}}$ 下，$w(\tau_{\mathrm{mask}}) = 1/\tau_{\mathrm{mask}}$ 精确拉平不同掩码率考分：4 字短语“今天下雨”（每字裸熵 `0.693 nats`）在 $\tau_{\mathrm{mask}} = 0.25$ 遮 1 字乘 `4.0` 与 $\tau_{\mathrm{mask}} = 0.75$ 遮 3 字乘 `1.333` 均精确等于 **`2.773 nats`**。

更深层的理论结论在于：在连续时间极限下，贝叶斯最优去噪器的负 ELBO 积分与掩码调度曲线完全无关，**零间隙精确等于真实序列联合熵** $H(X_1, \dots, X_L)$；余弦调度仅把梯度权重倾注至收尾精修。

![图 35-21：吸收态掩码扩散“今天下雨”蒙眼填空天平与正逆时间轴极性对照](../figures/svg/svg_ch17_masked_diff_balance.svg)

*图 35-21 展示轻重掩码两端 `2.773 nats` 天平配平、等面积守恒 $\tau_{\mathrm{mask}} \cdot (1/\tau_{\mathrm{mask}}) \equiv 1$ 及正逆时间轴反极性对照。*

反向解蔽若单步盲猜过多强耦合槽位，条件独立假设会招致 KL 拼缝撕裂。**ReMDM**（`arXiv:2503.00307`）按负香农熵优先锁定最笃定锚点（支持低置信重掩码）；全模态固定画布（`Omni-Diffusion`, `arXiv:2603.06577`）另对尾部 `[PAD]` 施加位置惩罚，防早期浪费在填空白：

$$
H_i = -\sum_{v \in \mathcal{V}} p_\theta(v \mid \mathbf{p}_0, \mathbf{x}_{\tau_{\mathrm{mask},s-1}})\ln p_\theta(v \mid \mathbf{p}_0, \mathbf{x}_{\tau_{\mathrm{mask},s-1}}),
\qquad
\mathrm{Score}_i^{\mathrm{ent}} = -H_i,
\qquad
\mathrm{Score}_i^{\mathrm{omni}} = -H_i - \mathbb{I}[i \ge 100]\,\gamma_p\,\frac{i}{L} \tag{56-22}
$$

式中 $H_i$ 为第 $i$ 掩码位预测香农熵，$\gamma_p = 0.5$ 为尾部惩罚系数，$L$ 为画布总长。笃定位 `(0.90, 0.10)` 熵仅 `0.325 nats`，自动先于犹豫位 `(0.50, 0.50)`（`0.693 nats`）解锁；有限步脱掩概率须取精确差分 $(\bar{\alpha}_{\tau_{\mathrm{mask}}-\Delta\tau_{\mathrm{mask}}} - \bar{\alpha}_{\tau_{\mathrm{mask}}})/(1 - \bar{\alpha}_{\tau_{\mathrm{mask}}})$ 防越界。

![图 35-22：吸收态离散扩散三阶演进——DIFFA-2、LLaDA-TTS 原位填空与块扩散 KV 缓存](../figures/fig133_concept_discrete_diffusion_diffa.png)

*图 35-22 串联 `DIFFA-2`（`arXiv:2601.23161`）全句解蔽配 `VRPO`、`LLaDA-TTS`（`arXiv:2603.26364`）原位无缝换词与块扩散流式缓存。*

![图 35-23：吸收掩码离散扩散步数相变与调度剖面——置信度解蔽 4 步跃达 99.1%](../figures/fig73_ch15_masked_diffusion_steps.png)

*图 35-23 左栏显示置信度解蔽在 $S = 1 \to 2 \to 4 \to 8$ 步准确率跃升为 **`47.8% → 72.4% → 99.1% → 99.6%`**，`4` 步即达拐点，大幅胜过 8 步随机解蔽（`69.0%`）；右栏凸显余弦调度在收尾区的高权重。*

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim14_masked_diffusion_lm.html?embed=1" data-sim-title="Sim-14 真核实验室：吸收态掩码并行解蔽与 σ-VAE 双级走廊检核台">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Sim-14 真核实验室——吸收态掩码并行解蔽与 σ-VAE 双级走廊检核台
      <span class="sim-embed-sub">按需加载 · Tab 1 演练吸收态解蔽与 1/τ 配平（2.773 nats）；Tab 2 检核 σ-VAE 单/双路走廊与 120 步展开</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/sim14_masked_diffusion_lm.html" target="_blank" rel="noopener">新窗口打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

#### `Case-11`：8 词句子 4 步吸收态去掩码走查与六段随仓音频实听总对照

以 8 词目标句 **`"今天 下午 三点 在 会议室 讨论 新 方案"`** 做 4 步负熵锚定去掩码走查，并与 `Step = 1` 盲猜反例对照：

| 去掩码步次（$\tau_{\mathrm{mask}}$） | 本步锁定策略（按 $-H_i$） | 当前 8 槽序列状态 | 物理与语义诊断 |
|---|---|---|---|
| **Step 0**（`1.00`） | 初始全吸收态画布 | `[M] [M] [M] [M] [M] [M] [M] [M]` | 8 槽全空，全局骨架尚未建立 |
| **Step 1**（`0.75`） | 锁最低熵 `"今天"`（槽 1）、`"方案"`（槽 8） | **`今天`** `[M] [M] [M] [M] [M] [M]` **`方案`** | 句首时间与句尾宾语率先搭起双侧边界 |
| **Step 2**（`0.50`） | 揭次低熵 `"下午"`（槽 2）、`"讨论"`（槽 6） | `今天` **`下午`** `[M] [M] [M]` **`讨论`** `[M] 方案` | 时间短语与核心动词定型，收窄修饰分布 |
| **Step 3**（`0.25`） | 锁定 `"在"`（槽 4）、`"会议室"`（槽 5） | `今天 下午 [M]` **`在 会议室`** `讨论 [M] 方案` | 动作与地点对齐，仅余两处局部修饰槽 |
| **Step 4**（`0.00`） | 精修 `"三点"`（槽 3）、`"新"`（槽 7） | **`今天 下午 三点 在 会议室 讨论 新 方案`** | 4 步零拼缝还原，契合图 35-23 `99.1%` 拐点 |
| **反例：`Step = 1`** | 全 `[M]` 一次并行独立盲猜 8 槽 | `今天 晚上 讨论 在 方案 三点 会议室 新` | 条件独立撕裂邻词共现，词序与声韵崩塌 |

顺次试听下表全部 6 段基于真实英文男声母源 `en_male_clean.wav` 衍生的 `16 kHz / 2.56 s` 音频（共享增益 `1.0752`，请调低音量），可一次性验收 §56.3 与 §56.4 的四类物理边界：

| 随仓音频（母源 `en_male_clean.wav`） | 对应机理与听觉定位 | 对数梅尔 RMSE | 核心诊断结论 |
|---|---|---:|---|
| [`ch16_ref_clean_phrase.wav`](../codes/chapters/ch16/audio/ch16_ref_clean_phrase.wav) | 干净连续原声（`0.00–2.56 s`） | `0.00` | 自然基频起伏与连续谱包络参考 |
| [`ch16_discrete_low_bitrate_buzz.wav`](../codes/chapters/ch16/audio/ch16_discrete_low_bitrate_buzz.wav) | 低码率离散粗量化（`0.58–2.02 s`） | `4.49` | `12.5 Hz` 四质心塌缩叠高频蜂鸣 |
| [`ch16_cont_ar_drift_no_sigma.wav`](../codes/chapters/ch16/audio/ch16_cont_ar_drift_no_sigma.wav) | 无 $\sigma$-VAE 漂移（`1.28–2.56 s`） | `2.60`（后半 **`3.48`**） | 谱半径 `1.07 > 1`，后半段爆发金属畸变 |
| [`ch16_cont_ar_sigma_vae_stable.wav`](../codes/chapters/ch16/audio/ch16_cont_ar_sigma_vae_stable.wav) | 开启 $\sigma$-VAE 稳态（`1.28–2.56 s`） | `0.29`（后半 **`0.32`**） | 谱半径 `0.92`，后半失真压缩 **`11.0×`** |
| [`ch16_discrete_diff_2step.wav`](../codes/chapters/ch16/audio/ch16_discrete_diff_2step.wav) | 离散扩散 2 步解蔽（`0.58–2.02 s`） | `1.81` | 准确率 `56.3%`，突兀音色跳帧拼缝 |
| [`ch16_discrete_diff_8step.wav`](../codes/chapters/ch16/audio/ch16_discrete_diff_8step.wav) | 离散扩散 8 步精修（全程） | **`0.027`** | 准确率 **`100%`**，零拼缝复原优于连续滚出 |

<a name="sec-56-4-2"></a>

### 56.4.2 块扩散流式 KV 缓存复用（`BD3-LM`）与工程路线

全序列双向扩散每步重算全句、**KV 缓存完全失效**且首包等同整句。**块扩散（`BD3-LM`，`arXiv:2503.09573`）**将目标长 $L = N_b B_{\mathrm{blk}}$ 切成定长块：**块间严格因果固化历史 KV，块内双向并行解蔽 $S_{\mathrm{blk}}$ 步**，首块定稿即开口。三类范式总注意力计算对数为：

$$
\mathcal{C}_{\mathrm{full}} = S_{\mathrm{full}}\,(L_p + L)^2,
\qquad
\mathcal{C}_{\mathrm{block}} = \sum_{b=0}^{N_b - 1} S_{\mathrm{blk}}\,B_{\mathrm{blk}}\,\bigl(L_p + (b + 1)B_{\mathrm{blk}}\bigr),
\qquad
\mathcal{C}_{\mathrm{AR}} = \sum_{t=0}^{L - 1} \bigl(L_p + t + 1\bigr) \tag{56-23}
$$

式中 $L_p, L$ 为提示长与目标长，$S_{\mathrm{full}}, S_{\mathrm{blk}}$ 为全句与块内步数，$B_{\mathrm{blk}}$ 为块宽（$B_{\mathrm{blk}} = S_{\mathrm{blk}} = 1$ 严格退化为纯 AR）。在 `12.5 Hz`、`10.24 s` 语音（$L_p = 32,\ L = 128$）下，全序列扩散（$S_{\mathrm{full}} = 32$）算 `819,200` 对注意力、首包 **`455.7 ms`**；**块扩散（$B_{\mathrm{blk}} = 16,\ S_{\mathrm{blk}} = 4$）**首块仅 **`3,072`** 对（缩 `267×`）、总对数 **`53,248`**（省 `15.4×`），首包恒定压至 **`17.2 ms`**（提速 **`26.45×`**）；`30 s` 长句仍稳守 `17.2 ms`（提速 **`130×`**）。落地代表另含 8 步流式块扩散 **Chatterbox-Flash**（`arXiv:2605.30748`, MIT）与多语单阶段 **OmniVoice**（`arXiv:2604.00688`）。

![图 35-24：AR、全序列离散扩散（DIFFA-2）与块扩散（BD3-LM）的 8×8 注意力掩码与 KV 缓存对照](../figures/fig167_concept_block_diffusion_kv_masks.png)

*图 35-24 对照下三角因果、全双向重算与分块阶梯掩码（推荐块宽 `8–16` 帧，块宽 $\le 2$ 时多步开销反逊纯 AR）。*

<a name="sec-56-4-3"></a>

### 56.4.3 `VRPO`：离散扩散对偶 ELBO 方差缩减偏好优化（`5.94×` 降噪与 `6.4×` 消偏）

双向离散扩散缺少精确总对数似然，只能靠蒙特卡洛 ELBO 估计胜败优势差 $\hat{\Delta}_{\mathrm{ELBO}} = (\hat{\mathcal{B}}_{\pi_\theta}(\mathbf{y}_w) - \hat{\mathcal{B}}_{\pi_{\mathrm{ref}}}(\mathbf{y}_w)) - (\hat{\mathcal{B}}_{\pi_\theta}(\mathbf{y}_l) - \hat{\mathcal{B}}_{\pi_{\mathrm{ref}}}(\mathbf{y}_l))$。但 DPO 损失 $f(z) = -\ln\operatorname{sigmoid}(z)$ 是严格向上弯曲的凸碗（$f''(z) \le 1/4$）；由**琴生不等式**，哪怕估计量无偏，方差也会系统性吹胖期望损失，且二阶偏差上界正比于 $\frac{1}{8}\beta_{\mathrm{DPO}}^2\mathrm{Var}(\hat{\Delta}_{\mathrm{ELBO}})$：

$$
\mathcal{L}_{\mathrm{DPO\text{-}E}}(\theta) = -\ln\operatorname{sigmoid}\!\bigl(\beta_{\mathrm{DPO}}\,\hat{\Delta}_{\mathrm{ELBO}}\bigr),
\qquad
\mathbb{E}\!\bigl[-\ln\operatorname{sigmoid}(\beta_{\mathrm{DPO}}\,\hat{\Delta}_{\mathrm{ELBO}})\bigr] - \Bigl(-\ln\operatorname{sigmoid}\!\bigl(\beta_{\mathrm{DPO}}\,\mathbb{E}[\hat{\Delta}_{\mathrm{ELBO}}]\bigr)\Bigr) \le \frac{1}{8}\beta_{\mathrm{DPO}}^2\,\mathrm{Var}(\hat{\Delta}_{\mathrm{ELBO}}) \tag{56-24}
$$

式中 $\beta_{\mathrm{DPO}} > 0$ 为偏好逆温系数，$\operatorname{sigmoid}(\cdot)$ 为 Sigmoid 函数。**10 秒琴生偏差手算**：真值 $\Delta = 0,\ \beta_{\mathrm{DPO}} = 1$ 时真损失为 $\ln 2 \approx \mathbf{0.6931}$；若无偏估计量等概率抖动至 $\pm 2$，凸碗均值为 $\frac{1}{2}[\ln(1+e^{-2}) + \ln(1+e^2)] \approx \mathbf{1.1269}$，凭空制造 **`+62.6%`** 虚假膨胀！采样区间须截断至 $[\epsilon_\tau, 1]$（如 `[0.02, 1]`）防 $1/\tau_{\mathrm{mask}}$ 二阶矩发散。

在固定前向预算 $N_{\mathrm{mc}} = n_{\tau_{\mathrm{mask}}}\,n_{\mathrm{mask}}$ 下，**LLaDA 1.5**（`arXiv:2505.19223`）与 **DIFFA-2**（`arXiv:2601.23161`）的 **VRPO** 靠两根零算力支柱斩断方差：① 按全方差分解，第二项在定预算下恒定，故取 **$n_{\mathrm{mask}} = 1$** 把预算全铺向不同时间步（$n_{\tau_{\mathrm{mask}}} = N_{\mathrm{mc}}$）使总方差最小；② 两两构造镜像互补时间 $\tau'_{\mathrm{mask},k} = 1 + \epsilon_\tau - \tau_{\mathrm{mask},k}$ 与互补掩码 $\mathbf{1} - \mathbf{u}_k$（并与参考模型共享种子），只要成对相关 $\rho < 0$，总方差即再乘 $(1 + \rho)$：

$$
\begin{aligned}
\mathrm{Var}\!\bigl(\bar{Z}_{n_{\tau_{\mathrm{mask}}}, n_{\mathrm{mask}}}\bigr) &= \frac{\mathrm{Var}_{\tau_{\mathrm{mask}}}\bigl(\mu(\tau_{\mathrm{mask}})\bigr)}{n_{\tau_{\mathrm{mask}}}} + \frac{\mathbb{E}_{\tau_{\mathrm{mask}}}\bigl[v(\tau_{\mathrm{mask}})\bigr]}{N_{\mathrm{mc}}}, \\
\tilde{\mathcal{B}}_{\pi_\theta}(\mathbf{y}) &= \frac{1}{N_{\mathrm{mc}}}\sum_{k=1}^{N_{\mathrm{mc}}/2}\Bigl[\hat{\mathcal{B}}_1(\mathbf{y};\, \tau_{\mathrm{mask},k}, \mathbf{u}_k) + \hat{\mathcal{B}}_1(\mathbf{y};\, \tau'_{\mathrm{mask},k}, \mathbf{1}-\mathbf{u}_k)\Bigr], \qquad
\mathrm{Var}\!\bigl(\tilde{\mathcal{B}}\bigr) = (1 + \rho)\,\mathrm{Var}\!\bigl(\hat{\mathcal{B}}_{N_{\mathrm{mc}}}^{\mathrm{iid}}\bigr)
\end{aligned} \tag{56-25}
$$

式中 $\mu(\tau_{\mathrm{mask}}), v(\tau_{\mathrm{mask}})$ 为条件均值与方差，$\hat{\mathcal{B}}_1$ 为单次 ELBO 估计，$\tilde{\mathcal{B}}_{\pi_\theta}$ 为对偶均值，$\rho$ 为成对相关系数。在固定 `8` 次前向预算下，VRPO 实现 **`5.94×` 降噪**与 **`6.4×` 琴生消偏**：

| 采样策略（固定 $N_{\mathrm{mc}} = 8$） | 前向分配 | 相关 $\rho$ | ELBO 方差 | 降噪倍率 | DPO 琴生偏差 |
|---|---|---:|---:|---:|---:|
| 朴素分配 | `1 × 8` | `0.00` | `3.42` | `1.00×` | `0.0230` |
| VRPO 最优分配 | `8 × 1` | `0.00` | `0.95` | **`3.60×`** | `0.0082` |
| **VRPO 互补对偶配对** | **4 对（8 次）** | **`-0.48`** | **`0.58`** | **`5.94×`** | **`0.0036`**（降 **`6.4×`**） |

*表注：表中 `-0.48` 为时间项/单分量实测对偶相关系数；叠加独立掩码噪声后，整项合并估计量对应的等价相关系数约为 `-0.39`（对应实测方差比 `0.5753 / 0.95 ≈ 0.606 = 1 - 0.394`），代回式 `(35-25)` 即可严格闭合。*

![图 35-25：VRPO 琴生凸碗膨胀机理与互补对偶配对降方差示意](../figures/svg/svg_ch17_vrpo_jensen_antithetic.svg)

*图 35-25 直观说明收窄估计弦端点如何令凸碗中点抬升（琴生偏差）随方差线性坍缩。*

![图 35-26：离散扩散 VRPO 对偶降噪与块扩散流式 TTFA 压缩实测对照](../figures/fig74_ch15_vrpo_block_diffusion.png)

*图 35-26 左图呈现固定 8 次前向下 `5.94×` 降噪与 `6.4×` 消偏；右图印证全序列扩散在 `3.44 s` 击穿 `200 ms` 实时线，而块扩散稳锁 `17.2 ms`（`10.24 s` 快 `26.45×`、`30 s` 快 `130×`）。*

> **VRPO 失效边界**：对偶配对仅在实测 $\rho < 0$ 时净降噪；若目标关于区间中点偶对称（如 $(\tau_{\mathrm{mask}} - 0.5)^2$ 令 $\rho = +1$），方差反而加倍，上线前务必核验实测 $\rho$ 符号。

---

<a name="sec-56-5"></a>

## 56.5 全章失效边界选型总表、动手实跑与精选习题

| 声学生成路线 | 最佳适用场景 | 一句话可证伪失效边界 | 工程补救 |
|---|---|---|---|
| **离散 AR / 混合流式** | 低首包交互、高并发 `vLLM` 复用与自然对话 | `75 Hz` 易低熵卡带；标点切分引入 `300–500 ms` 死等 | `12.5–25 Hz` + `RAS` 联合光标 + 双向交错起播 |
| **OT-CFM + Sway + Dual-CFG + 蒸馏** | 高表现力零样本克隆、音色与清晰度独立精调 | $s \notin [-1, 1.7519]$ 倒流；$w_{\mathrm{cfg}} > 3.5$ 削波；未蒸馏 2 步崩塌 | 用 Heun/RK2，锁 $s \in [-1,0]$、$w_{\mathrm{cfg}} \in [2,3]$，配 `2–4 NFE` 蒸馏 |
| **时域声码器 vs 频域 iSTFT** | 声学特征还原为 `24–48 kHz` 连续波形 | 转置卷积 $S \nmid K$ 注入 $f_s / S$ 棋盘嗡鸣；大重叠 OLA 翻倍算力 | 严守 $S \mid K$ 或切 `Vocos / iSTFT`；流式用因果环形缓存 |
| **连续潜空间 LM** | 超长播客、纯 CPU 实时端侧与 `48 kHz` 合成 | 无 $\sigma$-VAE 时 $\lambda_{\mathrm{cl}} > 1$ 发散；单路过噪跌穿容量 | 按单/双路走廊定 $\sigma_{\mathrm{inj}}$；端侧换 1 步 LSD |
| **吸收态与块离散扩散** | 原位无缝换词、双向理解生成与低延迟解码 | 全序列禁 KV 且首包等同整句；$S \le 2$ 撕裂；朴素 DPO 带琴生偏差 | 切 `BD3-LM`（$B_{\mathrm{blk}} = 8\text{–}16$）；对齐启用 `VRPO` 验 $\rho < 0$ |

### 零 GPU 本地动手实跑验收

```bash
# 1. 实跑 G39：核验 u_0(0)=0.0、x'=2*tau 1步对拍、等 NFE 4/8/16 Euler vs Heun、Sway 单调域与 Dual-CFG
.venv/bin/python codes/kernels/g39_otcfm_bimodal_euler_heun.py

# 2. 实跑 Toy 05：校验并生成 w=1 发闷 / w=3 甜点 / w=8 削波刺耳三段对比 WAV
.venv/bin/python codes/toys/toy05_cfg_overshoot.py --verify && .venv/bin/python scripts/omni_lab.py toy 05
```

### 本章精选习题（`E35-01` ～ `E35-12`，完整分步题解见《卷七》独立题解卷）

> 以下 12 道精选习题仅列全新数值参数的独立题干；完整推导、Python 验算与非循环测试断言收录于 **《卷七 · 独立题解与代码实验卷》** 对应第 35 章题解模块。

<a id="q-e35-01"></a>

1. **`E35-01`（零样本续写帧率与全局前缀账本）**：设参考文本 `12` 词、目标 `28` 词，参考音 `6 s`、目标音 `5 s`。分别计算 `50 Hz` 拼接、`12.5 Hz` 拼接与 `24` 步全局音色前缀的总步数及相对 `50 Hz` 的二次注意力节约率。

<a id="q-e35-02"></a>

2. **`E35-02`（步级香农熵与 `RAS` 联合核算）**：设 $V = 32$。① 最高码字占 `92%`、其余 31 码均分 `8%`，求 $H_t$ 与 $\tilde{H}_t$；② 设 $z_1 = 6.2,\ z_2 = 4.4$，码字 `1` 在滑窗出现 `3` 次且 $\lambda_{\mathrm{rep}} = 1.5,\ T_{\mathrm{temp}} = 0.8$，求软惩罚后概率比 $\tilde{p}_{t,2} / \tilde{p}_{t,1}$。

<a id="q-e35-03"></a>

3. **`E35-03`（双向交错起播与标点切分 `TTFA`）**：某 `20 Hz` TTS 单帧 LM 耗时 `12 ms`、首块 `3` 帧加 `1` 帧前瞻、解码 `35 ms`、淡化 `10 ms`，上游吐字 `30 tok/s`。对比攒 `3` 词双向流式与等 `12` 词标点切分的 `TTFA` 及稳态 $\mathrm{RTF}_{\mathrm{steady}}$。

<a id="q-e35-04"></a>

4. **`E35-04`（一维双峰 `±6` 闭式速度场验算）**：在式 `(35-7)` 中取 $\mu = 6.0,\ \sigma_0 = 1.0,\ \sigma_1 = 0$。① 证明任意 $\tau \in [0, 1)$ 均有 $u_\tau(0) = 0$；② 计算 $(\tau = 0.4,\ x = 0.5)$ 处的 $m_{\mathrm{post}}$ 与 $u_{0.4}(0.5)$，并说明早期加密步长原因。

<a id="q-e35-05"></a>

5. **`E35-05`（三次曲线上 Euler 与 Heun 等 NFE 对拍）**：考察 $x'(\tau) = 3\tau^2,\ x(0) = 0$（真解 `1.0`）。分别手算 `2` 步均匀 Euler 与 `1` 步 Heun（同为 `2 NFE`）的终点预测值与绝对误差，并结合 `G39` 解释二阶优势。

<a id="q-e35-06"></a>

6. **`E35-06`（Sway 节点分布与越界倒流定位）**：取 $N = 4$，按式 `(35-9)` 计算 $s = 0$、$s = -0.8$ 与 $s = 2.0$ 在 $u \in \{0, 0.25, 0.5, 0.75, 1\}$ 处的映射时刻与步长，定位 $s = 2.0$ 发生非法倒流的区间。

<a id="q-e35-07"></a>

7. **`E35-07`（Dual-CFG 望远镜抵消律验证）**：设 $\mathbf{v}_\theta(\varnothing,\varnothing) = [-0.5, 0.5]$、$\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}},\varnothing) = [1.5, 1.5]$、$\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}},\mathbf{c}_{\mathrm{spk}}) = [2.5, 4.0]$。求 $(w_{\mathrm{txt}}, w_{\mathrm{spk}}) = (2.0, 1.5)$ 合成速度，并证明第二项误减双无条件速度会导致文本双倍叠加。

<a id="q-e35-08"></a>

8. **`E35-08`（棋盘伪影整除判据与 iSTFT 尾缓存）**：① 对 $S = 3$ 分别算 $K = 7$ 与 $K = 6$ 在 `n = 6..11` 的覆盖重数 $m[n]$ 及 `24 kHz` 下的伪影基频；② 求 $N_{\mathrm{fft}} = 2{,}048,\ H = 512$ 的流式 iSTFT 尾缓存点数与时长（`ms`）。

<a id="q-e35-09"></a>

9. **`E35-09`（少步蒸馏差异与 `FlowTTS-GRPO` 奇异边界）**：① 对比 `IntMeanFlow` 与 `Kyutai LSD` 在 JVP 显存与教师依赖上的差异；② 验证式 `(35-13)` 取 $\sigma_{\tau_{\mathrm{rev}}} = a\sqrt{\tau_{\mathrm{rev}}/(1-\tau_{\mathrm{rev}})}$ 时 $\tau_{\mathrm{rev}} \to 0^+$ 漂移项极限并说明为何末步仍须截断。

<a id="q-e35-10"></a>

10. **`E35-10`（$\sigma$-VAE 稳定下界与双级走廊定界）**：设 $f_r = 10\ \mathrm{Hz},\ D = 48,\ \sigma_z^2 = 0.64,\ a = 0.95,\ \eta = 0.14$。计算 $\sigma_{\min}$ 以及 $R_{\min} = 1{,}200\ \mathrm{bps}$ 与 `600 bps` 对应的香农上界 $\sigma_{\max}$，判定走廊开关。

<a id="q-e35-11"></a>

11. **`E35-11`（余弦掩码配重与 `BD3-LM` 压缩比）**：① 推导 $\bar{\alpha}_{\tau_{\mathrm{mask}}} = \cos(\frac{\pi}{2}\tau_{\mathrm{mask}})$ 的配重 $w(\tau_{\mathrm{mask}})$ 并求 $\tau_{\mathrm{mask}} = 0.20$ 与 `0.80` 处比值；② 设 $L_p = 48,\ L = 192$，对比 $S_{\mathrm{full}} = 24$ 与块扩散（$B_{\mathrm{blk}} = 12,\ S_{\mathrm{blk}} = 4$）总注意力对数与首块压缩倍率。

<a id="q-e35-12"></a>

12. **`E35-12`（`VRPO` 琴生上界与偶对称失效）**：① 取 $\Delta = 0.5,\ \beta_{\mathrm{DPO}} = 0.5$，对比标准差 `2.0` 与降噪 `4×` 后的式 `(35-24)` 琴生上界；② 构造关于 $\tau_{\mathrm{mask}} = 0.5$ 偶对称的目标，证明镜像配对致 $\rho = +1$ 且方差翻倍。

> **跨章接力棒**：至此，本章完成了全书现代声学生成（AR TTS、OT-CFM、少步蒸馏、声码器、连续潜空间 LM 与块离散扩散）的唯一数学 SSOT 闭环。若需回查 Thinker→Talker 六类解耦接口与因果环形拼接细节，请回看[第 17 章](06_discrete-quantization-neural-codecs-part1.md)；若需将四维发声奖励与 `FlowTTS-GRPO` 接入大规模在线强化学习流水线，请衔接[第 25–26 章](28_audio-online-rl-grounding-mgrd-selfsup.md#sec-28-5)；若需查阅全书各声学生成模型的实时版本快照与四层许可矩阵，请检索课程站 [`ecosystem.html`](../site/ecosystem.html#tab-sota) 与 [`HB-06`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-3)。

## 延伸阅读与核心文献

1. **自回归、混合流式与文本卫生**：VALL-E & VALL-E 2 (`arXiv:2301.02111`, `arXiv:2406.05370`); CosyVoice 1–3 (`arXiv:2407.05407`, `arXiv:2412.10117`, `arXiv:2505.17589`); Qwen2.5-Omni & Qwen3-TTS (`arXiv:2503.20215`, `arXiv:2601.15621`); Spark-TTS (`arXiv:2503.01710`); FireRedTTS-2 (`arXiv:2509.02020`); AFTER (`arXiv:2612.21839`); Ready to Speak (`arXiv:2609.01246`); PolyNorm (`arXiv:2511.03080`); CPPF (`arXiv:2309.07413`); g2pW (`arXiv:2203.10430`).
2. **OT-CFM、少步蒸馏、声码器与流匹配 RL**：OT-CFM (`arXiv:2210.02747`); CFG (`arXiv:2207.12598`); F5-TTS (`arXiv:2410.06885`); MegaTTS 3 (`arXiv:2502.18924`); ZipVoice (`arXiv:2506.13053`); MaskGCT (`arXiv:2409.00750`); HiFi-GAN (`arXiv:2010.05646`); BigVGAN (`arXiv:2206.04658`); Vocos (`arXiv:2306.00814`); MeanFlow & IntMeanFlow (`arXiv:2505.13447`, `arXiv:2510.07979`); DiffRO (`arXiv:2507.05911`); Flow-GRPO (`arXiv:2505.05470`); DiffusionNFT (`arXiv:2509.16117`); FlowTTS-GRPO (`arXiv:2606.23190`); WaveRL (`arXiv:2612.18324`).
3. **解耦、语音编辑与发音质检**：NaturalSpeech 3 (`arXiv:2403.03100`); Vevo & Vevo2 (`arXiv:2502.07243`, `arXiv:2508.16332`); kNN-VC (`arXiv:2305.18975`); VoiceCraft (`arXiv:2403.16973`); Step-Audio-EditX (`arXiv:2511.03601`); GOP-SF (`arXiv:2507.16838`); TTSDS2 (`arXiv:2506.19441`).
4. **连续潜空间与离散扩散音频 LM**：MELLE (`arXiv:2407.08551`); LSD (`arXiv:2505.18825`); VibeVoice (`arXiv:2508.19205`); CALM / Pocket-TTS (`arXiv:2509.06926`); MingTok-Audio (`arXiv:2511.05516`); VoxCPM2 (`arXiv:2606.06928`); MDLM (`arXiv:2406.07524`); LLaDA (`arXiv:2502.09992`); ReMDM (`arXiv:2503.00307`); BD3-LM (`arXiv:2503.09573`); LLaDA 1.5 / VRPO (`arXiv:2505.19223`); DIFFA-2 (`arXiv:2601.23161`); LLaDA-TTS (`arXiv:2603.26364`); Omni-Diffusion (`arXiv:2603.06577`); OmniVoice (`arXiv:2604.00688`); Chatterbox-Flash (`arXiv:2605.30748`).
