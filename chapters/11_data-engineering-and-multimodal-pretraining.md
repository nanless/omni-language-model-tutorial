# 第 11 章 · 音频数据工程、数据集治理与多模态预训练

🌐 **简体中文** ｜ [English](../chapters_en/11_data-engineering-and-multimodal-pretraining.md)

> **预计阅读耗时**：首遍主干 **35 分钟**（顺读 §11.1～§11.5 与全部整数心算）；二遍深潜 **55 分钟**（展开折叠推导并实跑 `toy 08` 与 `Sim-09`）。
>
> **LLM 工程师快速差分通道**：如果你已熟悉纯文本预训练的 Chinchilla 缩放律、MinHash 去重与 `varlen` 打包，本章只需聚焦 **4 个音频独有增量**，其余基础概念可快速扫读：
>
> - **增量 1（§11.1）**：50 Hz 八码本让同样 10 秒口语膨胀出 **114 倍** token，冷启动语音模型会吃下百倍级算力税，必须靠**文本主干初始化 + 低帧率码本 + 前向 KL 蒸馏**破局；
> - **增量 2（§11.2）**：开源音频存在独特的**四层许可传染链**（代码 MIT 不等于教师权重与底层原始音频可商用），混入 1% 非商切片即污染全盘；
> - **增量 3（§11.3–§11.4）**：音频不仅要做 BGM 分离与过严 DNSMOS 防误杀，去重还必须叠加**声学 MinHash LSH + 声纹互斥切分**，合成语音必须常留 **`25%～50%` 真人锚点**防多代塌缩；
> - **增量 4（§11.5）**：四模态联训中视频可独占超九成 token 淹没文本与声音，需按 $\sqrt{N_m}$ 重加权，并在阶段 2 解冻全参时维持约 **`50%` 纯文本回放**拉住语言底盘。

前十章讲清了声波前端、离散编解码器、多流主干与实时交互架构。工业落地中，真正拉开全模态能力上限与商用合法性的首要分水岭，在于**数据工程、许可治理与多模态预训练调度**。以一段 30 秒野生播客为例（前 5 秒配乐、中段抢话、尾段静音、代码 `MIT` 而原音频 `CC-BY-NC-4.0`），直接入库会连撞五礁：码率膨胀百倍（§11.1）、非商污染（§11.2）、补零与杂音空转（§11.3）、搬运泄露与多代合成塌缩（§11.4），以及四模态失衡与文本遗忘（§11.5）。

> **资源导航**（**关卡 2b**，需第 0、2～3、6 章基础）：本章对应历史路径 `codes/chapters/ch09/`；88 项语料逐库明细见[全景生态看板](../site/ecosystem.html#tab-sota)与 [HB-06 §1](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-1)，脚本见 [HB-03 §4](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md#sec-4) 与 [HB-07 营 3](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md#ws-03)。

### 本章核心导航

| 本章要点 | 核心公式 | 配图与练习 |
|---|---|---|
| 缩放律与蒸馏（[§11.1](#sec-11-1)） | 式 (11-1) ～ (11-2) | 图 155、`E11-01` |
| 语料、许可与清洗打包（[§11.2–§11.3](#sec-11-2)） | 式 (11-3) ～ (11-4) | 图 11-SVG、图 54、图 148、`E11-02`/`04`/`08` |
| LSH、音画同步与防塌缩（[§11.4](#sec-11-4)） | 式 (11-5) ～ (11-7) | 图 156、`toy 08`、`E11-03`～`06` |
| 课程、均衡与温度回放（[§11.5](#sec-11-5)） | 式 (11-8) ～ (11-9)、(11-11) ～ (11-12) | 图 122、图 55、Sim-09、`E11-07`/`08` |

---

<a name="sec-11-1"></a>

## 11.1 语音与全模态预训练的缩放律与数据瓶颈

在纯文本大模型中，增加参数与数据量可按平滑幂律换取推理涌现。但一旦跳过文本、仅凭离散声学 token 从零预训练无文本语音语言模型（Textless Speech LM），算力效率就会出现悬殊断层。

<a name="sec-11-1-1"></a>

### 11.1.1 无文本语音模型要多花多少算力

10 秒日常英语大约对应 35 个文本子词；同样 10 秒录音经 50 Hz 八层残差量化编解码器离散化后，会瞬间膨胀为 `50 × 8 × 10 = 4,000` 个声学 token——整整比文本长出 **114 倍**。Cuervo 与 Marxer（`arXiv:2404.00685`）在 BLiMP 句法与 Topic/Story Cloze 语义理解上的曲线外推表明，达到相近语言表现时，无文本语音模型所需训练算力最高可达文本模型的约 1,000 倍（具体倍率随任务与目标分数而异）。

原因很直白：文本几乎只记录词义，而声学码还要额外编码音色、混响、停顿与音高。先算出声学码流中承载文本语义的有效比特占比 $\eta_{\mathrm{sem}}$，再把原始声学 token 预算 $D_{\mathrm{raw}}$ 折算成有效语义阅读量 $D_{\mathrm{sem}} = D_{\mathrm{raw}}\eta_{\mathrm{sem}}$，代进 Chinchilla 幂律即可得到固定算力近似对照的**等效信息折扣模型**：

$$
L_{\mathrm{speech}}(N, D_{\mathrm{raw}}) = E + A N^{-\alpha} + B \bigl(D_{\mathrm{raw}}\,\eta_{\mathrm{sem}}\bigr)^{-\beta}, \qquad
\eta_{\mathrm{sem}} = \frac{H_{\mathrm{text}}}{f_r \cdot Q_{\mathrm{eff}} \cdot \log_2 V}
\tag{11-1}
$$

其中 $N$ 是模型参数量，$E, A, B, \alpha, \beta$ 为 Chinchilla 底噪与缩放常数（典型取 $E=1.69, A=406.4, B=410.7, \alpha=0.34, \beta=0.28$）；$H_{\mathrm{text}}$ 是口语对应的文本语义熵率（英语典型约 `30 bit/s`），分母 $f_r \cdot Q_{\mathrm{eff}} \cdot \log_2 V$ 是编解码总码率（帧率 × 等效自回归码本数 × 单 token 比特数），其倒数 $\kappa = 1/\eta_{\mathrm{sem}}$ 即为稀释倍率。

> **15 秒整数心算**：记住口语文本语义大约是 **`30 bit/s`**，马上能口算各种编解码器的稀释税：
>
> - **50 Hz 八码本 RVQ**（词表 `1024`，每 token `10 bit`）：每秒总码率 $50 \times 8 \times 10 = \mathbf{4{,}000\ bit/s}$，语义占比仅 $30 / 4000 \approx \mathbf{0.75\%}$，稀释超 **133 倍**；
> - **12.5 Hz 八码本 Mimi**（词表 `2048`，每 token `11 bit`）：每秒 $12.5 \times 8 \times 11 = \mathbf{1{,}100\ bit/s}$，语义占比约 **`2.7%`**，稀释约 **37 倍**；
> - **12.5 Hz 单码本语义流**（词表 `2048`）：每秒仅 $12.5 \times 11 \approx \mathbf{138\ bit/s}$，语义占比跃升至 **`22%`**，稀释直降到不足 **5 倍**（比 50 Hz 八码本省了近 30 倍序列开销）。

在固定总算力 $C = 10^{21}\ \mathrm{FLOPs}$ 下（`E11-01`），高稀释率逼迫优化器把绝大部分预算砸进超长声学序列。好比**考前复习时间固定，课本被注水拉长了 133 倍，考生为了至少通读一遍，被迫把精读的脑容量砍掉九成**，结果模型最优参数量 $N^*$ 从纯文本的 **`1.82 B`** 缩水至 **`0.20 B`**（缩水约 **9 倍**），收敛损失仍停在 `3.04`（纯文本仅 `2.33`）。若系统改用独立轻量 Depth Transformer 并行预测残差码本，主干不再按 $6 N D_{\mathrm{raw}}$ 为全部展平码本计费，稀释税会明显减轻。

<details data-pdf-mode="open-compact">
<summary>展开推导：稀释系数下的 KKT 最优配比与退化极限检验（式 11-1）</summary>

令稀释倍率 $\kappa = 1/\eta_{\mathrm{sem}}$，有效语义数据量 $D_{\mathrm{sem}} = D_{\mathrm{raw}} / \kappa$。代入式 `(11-1)` 得等效数据系数 $B_{\mathrm{eff}} = B\kappa^\beta$。在固定总算力 $C = 6 N D_{\mathrm{raw}}$ 约束下，代入 $D_{\mathrm{raw}} = C / (6N)$ 并令 $\mathrm{d}L / \mathrm{d}N = 0$，得到平衡条件 $\alpha A (N^*)^{-\alpha} = \beta B_{\mathrm{eff}} (D_{\mathrm{raw}}^*)^{-\beta}$。

联立 $N^* D_{\mathrm{raw}}^* = C/6$ 解得 $N^* \propto \kappa^{-\beta / (\alpha + \beta)}$、$D_{\mathrm{raw}}^* \propto \kappa^{+\beta / (\alpha + \beta)}$。代入 $\alpha = 0.34, \beta = 0.28$（$\beta/(\alpha+\beta) \approx 0.45$），当 $\kappa = 133$ 时 $133^{-0.45} \approx 0.11$，参数缩水约 9 倍。退化极限：$\kappa = 1$ 精确还原纯文本 Chinchilla 律；$\kappa \to \infty$ 时 $N^* \to 0$。

</details>

<a name="sec-11-1-2"></a>

### 11.1.2 文本主干初始化、词级交错与高样本效率对齐

绕开无文本冷启动缩放税的通行路线，是用**预训练文本主干初始化**，叠加低帧率语义压缩与音文交错对齐。早期三项工作奠定了这条路径：**TWIST**（`arXiv:2305.13009`）证明文本热启动在同算力下稳定超越冷启动语音模型；**AudioPaLM**（`arXiv:2306.12925`）把文本与离散音频融进统一自回归主干以迁移多语翻译先验；**Spirit LM**（`arXiv:2402.05755`）按词级对齐交替拼入文本与语音片段（如 `[TXT: The] [AUD: u_41, u_19]`），让听说共享推理回路。

后续数据中心化与蒸馏研究进一步压缩了音频样本需求：**SpeLangy**（`arXiv:2510.20860`）在三项口语问答基准上用 3.8B 模型达到 `51.8%` 均值（高于 10.5B Kimi-Audio 的 `41.6%`）；**SALAD**（`arXiv:2510.13632`）融合主动样本筛选与跨模态教师蒸馏，以不足对照组十分之一的公开语音数据取得相近理解表现。

| 代表范式（1-2-1 紧凑卡） | 1 句核心机制 | 2 项关键收益 / 参数口径 | 1 条失效边界 |
|---|---|---|---|
| **AudioPaLM**（`2306.12925`） | 将文本与 w2v-BERT/AudioLM 声学 token 并入统一词表热启 PaLM-2 | 直接继承多语翻译先验；零样本跨语种语音翻译保持原说话人音色 | 25–50 Hz 高帧率序列仍拉高长音频显存开销 |
| **Spirit-LM**（`2402.05755`） | 沿词级时间边界交替拼入文本与 HuBERT 声学/韵律单元（`[TXT][AUD]`） | 听说共享同一推理回路；Expressive 变体兼顾音高与情感风格迁移 | 强依赖词级强制对齐，多人重叠抢话段易切错边界 |
| **SALAD**（`2510.13632`） | 按冻结文本教师熵主动筛高价值样本，再做前向 KL 软分布蒸馏 | 不足对照组 `1/10` 公开语音数据追平理解精度；梯度由软概率平顺驱动 | 若 $\lambda_{\mathrm{ce}}=0$ 仅靠转写蒸馏，会丢失反讽与环境声线索 |

为何跨模态前向 KL 蒸馏远比独热交叉熵省数据？面对 `"The capital of France is ___"`，独热标签只给 `1` 位硬指示 `[1, 0, 0, 0]`，冻结文本教师却输出软概率 `[0.92, 0.04, 0.02, 0.02]`，把候选词之间的远近关系全部传递下来。前向 KL 按教师概率 $p_{\mathrm{LLM}}(v)$ 给各词对数落差加权：老师看重的词若被学生给低分，罚分立刻拉高，逼着音频学生全面对齐文本老师：

$$
\mathcal{L}_{\mathrm{SALAD}}(\theta)
= \mathbb{E}_{(x_a, x_t, y) \sim \mathcal{B}_{\mathrm{active}}}\!\left[
D_{\mathrm{KL}}\!\left(p_{\mathrm{LLM}}(\cdot \mid x_t)\,\Big\|\,p_\theta(\cdot \mid x_a)\right)
+ \lambda_{\mathrm{ce}}\,\mathcal{L}_{\mathrm{CE}}(\theta; x_a, y)
\right]
\tag{11-2}
$$

其中 $\mathcal{B}_{\mathrm{active}}$ 是按文本教师不确定度筛选出的高信息量音文对批次，$x_a$、$x_t$、$y$ 分别为音频、对应转写与目标下词；$p_{\mathrm{LLM}}(\cdot \mid x_t)$ 为冻结文本教师的软概率分布，$p_\theta(\cdot \mid x_a)$ 为音频学生分布；$\lambda_{\mathrm{ce}} \ge 0$（典型 `0.25`）平衡蒸馏与常规监督交叉熵 $\mathcal{L}_{\mathrm{CE}}$。

> **15 秒直觉手算**：4 词表 `[Paris, Lyon, located, other]` 上，教师给 `[0.92, 0.04, 0.02, 0.02]`，学生给 `[0.60, 0.25, 0.10, 0.05]`。前向 KL 对对数几率的梯度极其干脆，就是 **`学生概率 − 教师概率`**（即 `[-0.32, +0.21, +0.08, +0.03]`）：它把 `Paris` 猛拉上去、把 `Lyon` 压回 `0.04` 即自动收手，不像硬标签那样把所有合理候选词一律压向零。需要注意：若取 $\lambda_{\mathrm{ce}} = 0$ 且转写 $x_t$ 抹去了反讽、重音或环境声线索，纯前向 KL 会迫使学生忠实复制“听不见声音”的文本教师，因此必须保留带音频真值的监督项。

<details data-pdf-mode="open-compact">
<summary>展开推导：前向 KL 对数几率梯度与为何不选反向 KL（式 11-2）</summary>

将前向 KL 展开为 $D_{\mathrm{KL}}(p_{\mathrm{LLM}} \| p_\theta) = \sum_v p_{\mathrm{LLM}}(v)\ln p_{\mathrm{LLM}}(v) - \sum_v p_{\mathrm{LLM}}(v)\ln p_\theta(v)$。首项不含学生对数几率 $\mathbf{z}_s$，对 $\mathbf{z}_s$ 求导得 $\nabla_{\mathbf{z}_s} D_{\mathrm{KL}} = \mathbf{p}_\theta - \mathbf{p}_{\mathrm{LLM}}$，与交叉熵梯度 $\mathbf{p}_\theta - \mathbf{e}_y$ 同构，只是把稀疏独热向量换成了稠密教师分布。工程上优先前向 KL 而非反向 KL $D_{\mathrm{KL}}(p_\theta \| p_{\mathrm{LLM}})$，因为前者覆盖教师全部高概率模式，而后者倾向寻峰坍缩并丢失合法续写。

</details>

![图155 纯音频与文本预训练算力缩放税（κ=1× 至 133.33×）、固定预算下最优参数量缩水与文本初始化交错收益](../figures/fig155_ch09_scaling_laws_bit_penalty.png)

**三步读懂图 155**：① 左栏 `(a)` 中稀释倍率 $\kappa$ 从纯文本 `1×` 攀升至 50 Hz 八码本的 `133×` 时，固定算力 $C = 10^{21}\ \mathrm{FLOPs}$ 下最优参数规模 $N^*$ 缩水至纯文本的 `0.11×`（`1.82 B → 0.20 B`），收敛损失抬升至 `3.04`；② 右栏 `(b)` 直观呈现冷启动音频的百倍算力税与文本初始化交错蒸馏的效率跃迁；③ 落地结论明确：避开无文本冷启动，标配“文本主干初始化 + 低帧率语义码本 + 跨模态前向 KL 蒸馏”。

---

<a name="sec-11-2"></a>

## 11.2 旗舰开源语料支柱与四层数据许可治理

决定全模态底座天花板与商用落地可行性的第一关，是按任务角色配齐洁净语料并守住四层许可红线。全书 **88 项开源语音与全模态语料的逐库时长、语言覆盖、最新版本及细粒度许可台账**统一托管于 **[全景生态看板](../site/ecosystem.html#tab-license)** 与实战研究手册 **[HB-06 §1](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-1)**，本节只提炼五大配餐支柱与高频合规暗礁。

<a name="sec-11-2-1"></a>

### 11.2.1 五大语料支柱配餐与高频入库暗礁

可以把全模态预训练语料栈想成一份**“五大营养配餐”**——主食底座撑起多语基本盘，朗读与口语塑造连贯语流与自然笑叹，环境声推理与对话思维链则打通跨模态理解：

| 语料支柱角色 | 核心能力贡献 | 代表开源生态（逐库时长与许可明细见[生态看板](../site/ecosystem.html#tab-license)） |
|---|---|---|
| **1. 多语众包与全频带底座** | 撑起数十至数百语种的声学覆盖与宽频带抗噪稳健性 | **YODAS v3**（`2609.29448`）、**Granary**（`2505.13404`）、**Common Voice**（`1912.06670`） |
| **2. 长上下文朗读与商用口语** | 提供带标点前文的长程连贯语流与商用安全口语底盘 | **LibriHeavy**（`2309.08105`）、**Emilia-YODAS**（`2501.15907`）、**The People's Speech**（`2111.09344`） |
| **3. 全双工、播客与副语言** | 习得自然抢话、笑声叹息与长窗双人对话节拍 | **Emilia2**（`2611.13614`）、**DuplexChat**（`2607.04941`）、**NonSpeech7k**（DOI `10.1049/sil2.12233`）、**SynParaSpeech**（`2509.14946`） |
| **4. 环境声与长音频推理** | 补齐 30 秒～10 分钟跨事件声学理解与环境音字幕 | **AudioSetCaps**（`2411.18953`）、**AudioSkills-XL** & **LongAudio-XL**（Audio Flamingo 3，`2507.08128`） |
| **5. 对话 CoT 与全模态指令** | 衔接阶段 4 指令遵循与对话韵律思维链 | **COT-TTS**（`2609.22697`）、**Audio-CoT**（`2501.07246`）、**OmniInstruct**（`2409.15272`）、**UltraVoice**（`2510.22588`） |

入库实务中最容易踩中三类隐蔽暗礁：

- **同仓混装非商分片**：`Emilia-YODAS`（`CC-BY-4.0`）与非商用原版 `Emilia`（`CC-BY-NC-4.0`）共享托管仓库，拉取须限定 `Emilia-YODAS/` 子目录；`The People's Speech` 混含 `CC-BY-SA-4.0` 须按条剥离。
- **混合源夹带与链接衰减**：`WavCaps` 混入 BBC Sound Effects 非商条目，须按 `source_license` 过滤；基于 YouTube 的 `AudioSet` / `AudioSetCaps` 链接衰减已超 `15%～25%`，需固定清单 SHA-256 并记录实收条数。
- **特种伦理与门控协议**：临床语料 **SAP**（`2507.22047`）、生物声学 **BirdSet**（`2403.10380`）与 **Seamless Interaction**（`2506.22554`）均须与通用商用主池物理隔离。

<a name="sec-11-2-2"></a>

### 11.2.2 四层许可治理与声音知情同意溯源门禁

开源语音项目最隐蔽的合规隐患，是**代码仓库标着 `MIT` 或 `Apache-2.0`，但上游音频分片或教师伪标权重却带非商用或强传染条款**。承接第 1 章 §1.4.5 与 [HB-06 §3](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-3)，入库前必须逐片通过四层硬门禁（任一层触发 `NC`、`ND`、`GPL-3.0`、`AGPL-3.0` 或未知即拦截）：

1. **L1 清洗与训练代码许可**：如 `Emilia-Pipe`（MIT）、`Lhotse`（Apache-2.0）——工具宽松绝不代表产出语料可商用。
2. **L2 教师伪标与预处理权重许可**：商用管线优先选用 `Streaming Sortformer v2`（`2507.18446`，`CC-BY-4.0`）或 `pyannote/speaker-diarization-3.1`（`MIT`），避开非商离线旧权重。
3. **L3 上游原始音频与标注分片许可**：原版 `Emilia` 与 Meta `EARS`（`2406.06185`，`CC-BY-NC-4.0`）都会向下游预训练权重传染非商约束；多源混训遵循“木桶最短板逻辑与”，只要混入一包非商音频，整颗权重的商用洁净度就会归零（完整合规清单与 `E11-04` 算例见[生态看板](../site/ecosystem.html#tab-license)）。
4. **L4 说话人知情同意与撤回溯源**：文件许可标签不等于说话人授权声音复刻，清单元数据须逐片绑定授权台账与撤回索引：

```json
{"license_layers": {"code": "Apache-2.0", "teacher_weights": "Apache-2.0", "raw_audio_split": "CC-BY-4.0", "consent_proof": "demo-consent-001"}}
```

商用洁净推荐起点（每分片仍须逐一核验）：基础朗读与长上下文选 `LibriHeavy` / `LibriSpeech`（`CC-BY-4.0`）；多语口语选隔离路径 `Emilia-YODAS/` + `Common Voice`（`CC0-1.0`）+ `Granary`；风格指令 SFT 选 `UltraVoice`（`MIT`）+ `VoiceAssistant-400K`（`Apache-2.0`）。

---

<a name="sec-11-3"></a>

## 11.3 工业级野生音频清洗漏斗与流式打包基础设施

> **最小操作指标盒（详见[第 15 章 §15.2](15_evaluation-benchmarks-selection.md#sec-15-2)）**
>
> - **削波率（$\downarrow$）**：触及波形幅值上下限的采样占比；**重叠率（$\downarrow$）**：多人同时发声时长占比。
> - **SNR（$\uparrow$）**：$10\log_{10}(P_{\mathrm{sig}}/P_{\mathrm{noise}})$（`dB`）——`10 dB` 为人声 `10×` 准入底线，`20 dB` 近安静室内，`30 dB+` 近棚录。
> - **DNSMOS / UTMOS（$\uparrow$）**：无参考感知质量代理分（`1～5`），仅限同版本横比，绝不等同真人盲听；**WER（$\downarrow$）**：归一化错词率。

<a name="sec-11-3-1"></a>

### 11.3.1 六阶段野生音频清洗架构

互联网播客与视频音轨混杂配乐、抢话、底噪、封装损坏与转写复读幻觉。**Emilia-Pipe**（`arXiv:2407.05361`）及其长音频演进版 **Emilia2**（`arXiv:2611.13614`）确立了工业级六阶段级联清洗漏斗：

1. **格式与响度标准化（`S1`）**：统一重采样解码（如 24 kHz 单声道或 44.1/48 kHz），归一化至 `-23 LUFS` 并淘汰损坏或削波率 $\ge 0.1\%$ 的文件。
2. **音乐与人声源分离（`S2`）**：用 **BS-RoFormer**（`arXiv:2309.02612`）剥离背景配乐（BGM），把大批被配乐拉低信噪比的优质播客口语救回可用池。
3. **说话人日志与去串音（`S3`）**：用商用洁净的 **`Streaming Sortformer v2`**（`2507.18446`）或 **`pyannote.audio 3.1`**（`1911.01255`）切分单人纯净段，剔除重叠率 `> 20%` 的抢话段。
4. **细粒度 VAD 切片（`S4`）**：沿自然停顿切为 **3～30 秒**训练窗（长程播客可扩至 1～5 分钟），剥离首尾长静音与碎片咳嗽。
5. **无参考声学质量门禁（`S5`）**：联合 **DNSMOS**（`2010.15258` / `2110.01763`）、**UTMOS**（`2204.02152`）与 SNR 过滤劣质段，预训练拐点为 $\mathrm{DNSMOS\ OVRL} \ge \tau_{\mathrm{dns}} = 3.0$ 与 $\mathrm{SNR} \ge 10\text{–}15\ \mathrm{dB}$。
6. **多 ASR 交叉验证与幻觉过滤（`S6`）**：用 **WhisperX**（`2303.00747`）做词级对齐，高价值集叠加双识别器比对分歧率，拦截静音复读幻觉与异常语速。

记原始总时长为 $H_0$，每阶段的条件通过时长比为 $r_k \in [0, 1]$，穿过全部六关的片段集合为 $\mathcal{S}_6$（$c_i \in \{0, 1\}$ 指示真实干净），最终洁净产出与残余污染率写作：

$$
H_{\mathrm{clean}} = H_0 \prod_{k=1}^{6} r_k, \qquad
\mathrm{Contam}_6 = 1 - \frac{1}{|\mathcal{S}_6|}\sum_{i \in \mathcal{S}_6} c_i
\tag{11-3}
$$

其中 $H_0$ 为原始入库总时长，$r_k \in [0, 1]$ 为第 $k$ 道关卡的条件时长通过比，$\mathcal{S}_6$ 为穿过全部六关的留存集合，$c_i \in \{0, 1\}$ 指示第 $i$ 条片段是否真实洁净。

> **15 秒整数心算（乘性漏水效应）**：假设有 5 道质检关卡，每一关都看似很客气地保留 **`80%`** 的音频（只淘汰两成），最后能留下来多少？一连乘就能秒出答案：
> $$0.8 \times 0.8 = 64\% \;\to\; 0.8^3 \approx 51\% \;\to\; 0.8^4 \approx 41\% \;\to\; 0.8^5 \approx \mathbf{33\%}$$
> **100 万小时原始抓取进漏斗，最后只剩约 33 万小时**！工程上跑满六关的真实留存也通常落在 `25%～36%`（`E11-02` 50 万小时预算产出约 `18 万小时`），因此采购原始语料时务必按 **3～4 倍冗余**打预算；同时生产部署常把轻量的声学质检放进重计算 ASR 之前，以省掉大批废音轨的 GPU 转写开销。

![图 11-SVG 六阶段音频清洗漏斗与 DNSMOS 误杀拐点](../figures/svg/svg_ch11_data_funnel.svg)

**三问读懂图 11-SVG**：
1. **上栏 `(a)` 如何体现级联缩水？** 图中展示了六阶段清洗加独立后置去重的完整漏斗：从 `100 万 h` 原始抓取经 `S1–S6` 级联清洗留存 **`36.1 万 h（36.1%）`**，再经独立后置 `S7` MinHash/LSH 去重（留存 `×80%`）最终入库 **`28.8 万 h（28.8%）`**。
2. **下栏 `(b)` 为什么把 $\tau_{\mathrm{dns}} = 3.5$ 标成误杀拐点？** 门限从 `3.0` 抬至 `3.5`，噪声残余仅再降约 `5.4 pp`，棚录朗读几乎无损，但情绪、笑声与自然换气等副语言留存率骤跌至 **`31%`（直降 `52 pp`）**。
3. **分轨处方是什么？** 通用预训练守在 `2.8～3.2`（默认 `3.0`）；面向情感、播客与全双工副语言专轨放宽至 `2.6` 并配 ASR 置信度与人工抽检。

**对比试听组 1：真实含噪削波与干净参考（试听前请调低音量）**。[生成脚本](../codes/chapters/ch09/examples/generate_ch09_audio.py)以真实女声为参考，另一路叠加咖啡馆噪声、钢琴配乐、60 Hz 嗡声并硬削波，共享增益 `1.46`（[`MANIFEST.json`](../codes/chapters/ch09/audio/MANIFEST.json)）：

| 试听链接（16 kHz 单声道） | 时长 | 听辨线索与声学实测 |
|---|---:|---|
| [ch09_wild_noisy_bgm_clipped.wav](../codes/chapters/ch09/audio/ch09_wild_noisy_bgm_clipped.wav) | `3.20 s` | `0.26–2.18 s` 人声受配乐与人群噪声掩蔽（SNR `-2.2 dB`，`0.92%` 削波）；`2.18–3.20 s` 纯背景噪 |
| [ch09_emilia_cleaned_speech.wav](../codes/chapters/ch09/audio/ch09_emilia_cleaned_speech.wav) | `1.92 s` | `0.00–1.92 s` 干净女声参考轨（SNR `44.5 dB`），对比辅音起音与共振峰 |

<a name="sec-11-3-2"></a>

### 11.3.2 含噪感知代理的产出率-纯度拐点

DNSMOS 与 UTMOS 只是人类听感的含噪代理预测器：设片段真实质量为 $q_i$，代理观测为 $\hat{q}_i = q_i + \epsilon_i$（$\epsilon_i \sim \mathcal{N}(0, \sigma_q^2)$，典型 $\sigma_q \approx 0.18$）。由标准正态分布的对称性，单条音频跨过门限 $\tau_{\mathrm{dns}}$（加下标以区别于全局流时间 $\tau\in[0,1]$）的概率即累积分布函数 $\Phi\bigl((q_i - \tau_{\mathrm{dns}})/\sigma_q\bigr)$；结合进入 `S5` 前的真干净先验占比 $\pi_c$ 与两类平均通过率 $\mu_1, \mu_0$，可得入库后的贝叶斯后验纯度：

$$
\begin{aligned}
P(\hat{q}_i \ge \tau_{\mathrm{dns}} \mid q_i) &= \Phi\!\left(\frac{q_i - \tau_{\mathrm{dns}}}{\sigma_q}\right), \quad
\mu_y(\tau_{\mathrm{dns}}) \triangleq \mathbb{E}\!\left[\Phi\!\left((q - \tau_{\mathrm{dns}})/\sigma_q\right) \mid c = y\right],\ y \in \{0, 1\}, \\
\mathrm{Prec}(\tau_{\mathrm{dns}}) &= \frac{\pi_c\,\mu_1(\tau_{\mathrm{dns}})}{\pi_c\,\mu_1(\tau_{\mathrm{dns}}) + (1 - \pi_c)\,\mu_0(\tau_{\mathrm{dns}})}
\end{aligned}
\tag{11-4}
$$

其中 $\Phi(\cdot)$ 为标准正态累积分布函数，$y=1$ 代表真干净、$y=0$ 代表噪声，$\mathrm{Prec}(\tau_{\mathrm{dns}}) \in [0, 1]$ 为放行集中的真干净占比。

**单条误杀直观算账**：一段真实质量 $q = 3.2$ 的富表现力温暖人声，在代理抖动 $\sigma_q \approx 0.18$ 下：守在门限 $\tau_{\mathrm{dns}} = 3.0$ 时，余量超过 $+1\sigma_q$，过关率高达 **`87%`**；一旦盲目把门限推高到 `3.5`，它瞬间跌到门限下方近 $1.7\sigma_q$，过关率暴跌至不足 **`5%`**（超过 `95%` 惨遭误删）。整批视角下（$\pi_c = 65\%$），从 `3.0` 抬到 `3.5` 纯度只从 `96.3%` 涨到 `99.8%`（仅 `+3.5 pp`），真干净召回率却从 `95.1%` 断崖腰斩至 `56.0%`（净丢 `39 pp`）——更危险的是，若打分器对耳语、低沉男声或重口音存在系统负偏置，总体纯度会直接掩盖特定人群的整片误杀。

<details data-pdf-mode="open-compact">
<summary>展开推导：高斯群体边际化闭式解与退化极限（式 11-4）</summary>

当真干净与噪声两类的真实质量分别服从 $\mathcal{N}(m_y, s_y^2)$ 且与代理抖动 $\epsilon \sim \mathcal{N}(0, \sigma_q^2)$ 独立时，两股方差按勾股合成为 $s_y^2 + \sigma_q^2$，故群体通过率闭式化为 $\mu_y(\tau_{\mathrm{dns}}) = \Phi\bigl((m_y - \tau_{\mathrm{dns}})/\sqrt{s_y^2 + \sigma_q^2}\bigr)$。退化极限：$\sigma_q \to 0^+$ 还原无误差硬门限；$\sigma_q \to \infty$ 时 $\mu_1 = \mu_0 = 0.5$，使 $\mathrm{Prec}(\tau_{\mathrm{dns}}) \equiv \pi_c$，提纯完全失效。

</details>

![图54 Emilia-Pipe 六阶段野生音频清洗漏斗存活率、残余噪声衰减与 DNSMOS 阈值扫描曲线](../figures/fig54_ch11_emilia_data_funnel.png)

**三步读懂图 54**（种子 `2026`，`4,000` 条模拟集；注：图 54 严格复现 Emilia-Pipe 原论文顺序，先 `S5` ASR 后 `S6` DNSMOS，与前文生产省算力顺序满足集合交换律，最终留存完全一致）：① 左栏 `(a)` 中 `S1 → S2` 留存微降（`95.4% → 92.5%`），平均 SNR 却从 `13.1 dB` 跃升至 `16.3 dB`；② 右栏 `(b)` 门限从 `2.5` 升至 `3.0` 时，留存仅缓降 `3.5 pp`（`39.8% → 36.2%`），纯度却冲上 `98.6%`；③ 越过 `3.5` 进入悬崖区，推至 `4.0` 时时长留存崩至 `4.2%`，实证 $\tau_{\mathrm{dns}} = 3.0$ 甜点拐点。

<a name="sec-11-3-3"></a>

### 11.3.3 顺序分片流式加载、动态分桶与无填充序列打包

百万小时清洗后音频体量动辄数十至数百 TiB，直接把散落 `.wav` 输入 `DataLoader` 会立刻撞上两道系统墙：**POSIX 随机元数据 IOPS 墙**与**长短语音混批补零浪费**。

- **顺序 `.tar` 分片打破 IOPS 墙（`E11-08`）**：读 `10 万` 个平均 `256 KiB` 散文件（共约 `24.4 GiB`），若每文件触发 3 次元数据查找、磁盘上限 `3,000 IOPS`，光找文件就要卡死 **`100 s`**，带宽锁死在 `250 MiB/s`。改用 **WebDataset / Lhotse Shar**（`arXiv:2110.12561`）把每 1,000 条打成一个顺序 `.tar` 分片（共 100 片），元数据查找锐减 **3,000 倍**，耗时跌至 **`20.9 s`**，吞吐拉满到 **`1,197 MiB/s`**（提速 **`4.8×`**）。分片过小（`< 10` 条）会退回 IOPS 墙，过大（数 GiB）又削弱多卡打散随机性。
- **15 秒整数心算补零浪费与 `varlen` 打包**：4 条语音时长分别为 **`[4 s, 6 s, 5 s, 40 s]`**。朴素补零必须全部对齐到最长的 `40 s`，总长变成 $4 \times 40 = \mathbf{160\ s}$，而有效声音只有 $4 + 6 + 5 + 40 = \mathbf{55\ s}$——高达 **`66%` 的 token 全是无效 `<PAD>`**，二次方自注意力计算量更是虚耗近 **`4×`**！改用 **FlashAttention `varlen` 无填充打包**，把四条紧致拼成一条 1D 序列，只传短整数边界数组 `cu_seqlens` 并分段重置 RoPE，即可在 `E11-08` 的 512 条重尾语料上把补零浪费从 `69.4%` 压到 **`2.2%`**，算力加速 **`6.6×`**。**红线警告**：若拼接时漏传 `cu_seqlens`，在 `[A(4), B(3), C(3)]` 拼接串中，`B0` 会把 **`4/5 = 80%`** 注意力错分给前一条陌生录音 `A`，`C0` 更达 **`7/8 = 87.5%`**，直接酿成严重的音色串味。

![图148 无填充序列打包（Packing）与 cu_seqlens 块对角因果注意力掩码防串音原理图](../figures/fig148_concept_packing_block_diag_mask.png)

读图 148 三步走：① 左上 `(a)` 看长尾批里灰色 `<PAD>` 吞噬近七成算力；② 左下 `(b)` 看三条语段紧致拼成 1D 序列，仅靠 `cu_seqlens = [0, 4, 7, 10]` 即可满载并分段重置 RoPE；③ 右栏 `(c)` 盯住 `10×10` 块对角掩码——绿色下三角放行同段历史，红色跨段区全置 $-\infty$，杜绝跨话语串味。

![图 11-ARCH-1：WebDataset 到 Lhotse varlen 动态打包与五阶段全模态预训练冻/训路由](../figures/svg/svg_arch_ch11_lhotse_varlen_5stage_pretrain.svg)

**与图 11-SVG 的清晰接力（零重复漏斗）**：前文图 11-SVG（`svg_ch11_data_funnel.svg`）专职管 `S1–S7` 野生音频清洗与去重；图 11-ARCH-1 无缝承接产出的洁净库，左半展开“WebDataset `.tar`（1,000 条/片，IOPS 降 `3,000×`，吞吐 `1.2 GiB/s`）→ Lhotse 8 桶动态采样 → FlashAttention `varlen` + `cu_seqlens` 将补零由 `69.4%` 压至 `2.2%`”，右半直通下文 §11.5 的五阶段冻/训路由（红虚线锁定 Stage 1 冻结文本主干、Stage 3 冻结 Thinker 防声学梯度回冲，Stage 2 同步混入 `50%` 纯文本回放流）。

#### Case-03：双样本（幸存 vs 淘汰）端到端闯关轨迹对照

把两条真实资产放进同一条 `S1–S7 → WebDataset .tar` 流水线逐关走查，能一眼看清哪些声音值得救回、哪些必须一票挡在库外（试听前请调低音量）：

| 闯关环节 | 样本 A · 幸存入库（含配乐野生口语） | 样本 B · 一票淘汰对照组（咖啡馆混噪 / 撞库搬运） |
|---|---|---|
| **原始输入资产** | [ch09_wild_noisy_bgm_clipped.wav](../codes/chapters/ch09/audio/ch09_wild_noisy_bgm_clipped.wav)（`3.20 s`，配乐+底噪导致 `SNR -2.2 dB`、`0.92%` 削波） | 噪底组：[env_cafe_babble_real.wav](../assets/audio/real_voice/downloaded/env_cafe_babble_real.wav)（`4.00 s` 纯人群杂声）；混音组：[hero_cafe_mix_snr5db.wav](../assets/audio/v2/hero/hero_cafe_mix_snr5db.wav)（`3.20 s`，`5 dB` 咖啡馆多人混音） |
| **S1–S2 格式与去配乐** | 重采样 `24 kHz / -23 LUFS` 并经 BS-RoFormer 剥离钢琴配乐，救回清晰主说话人 | `env_cafe_babble_real` 无主讲人声；`hero_cafe_mix_snr5db` 属同类人声掩蔽，去配乐无效 |
| **S3–S4 日志与 VAD 切片** | 切出 2 条单人净段（对照干净参考 [ch09_emilia_cleaned_speech.wav](../codes/chapters/ch09/audio/ch09_emilia_cleaned_speech.wav)，`1.92 s`，`SNR 44.5 dB`），丢弃尾段纯噪 | 连续多人重叠占比超 `20%` 红线或有效单人段不足 `3 s`，初步标红 |
| **S5 质检与防污染拦截** | `DNSMOS OVRL >= 3.0`、双 ASR 文本一致，且未命中评测集去重与声纹黑名单 | 在 **S4/S5 质量闸门（`DNSMOS < 3.0`）**直接淘汰；若疑似测试集搬运（13-gram 命中或声纹余弦 `cos > 0.85` 越线），同样在防污染关一票否决 |
| **终态去向** | 写入 `shard_0042.tar` 与 Lhotse Shar 索引，随 `cu_seqlens` 进 `varlen` 预训练批 | 记入拒集审计清单供人工抽听防误杀，绝不进入 `.tar` 分片与训练池 |

---

<a name="sec-11-4"></a>

## 11.4 声学去重、基准防污染、音画同步与合成退化防线

音频预训练有四类隐蔽的数据病理：跨站重编码搬运、同说话人跨训测泄露、音画错位污染，以及多代合成语音诱发的韵律塌缩。本节建立四条可计算的定量防线。

<a name="sec-11-4-1"></a>

### 11.4.1 大规模声学 MinHash LSH 去重与说话人互斥防污染

播客与短视频搬运经 MP3/Opus 重编码、轻微变速或掐头去尾后，文件 MD5 彻底失效。工业管线将 12.5～25 Hz 首层语义 token 切成重叠 4-gram 切片，再做 **MinHash 局部敏感哈希（LSH）** 分带索引。

**洗牌抽排头兵（为何单行碰撞概率恰好等于 Jaccard 相似度 $s$）**：把两段音频的 4-gram 切片印成扑克牌随机洗牌，翻牌时两段各自最先现身的“排头兵”撞成同一张牌，当且仅当并集 $A \cup B$ 中最靠前的那张牌正好落在交集 $A \cap B$ 里——概率不多不少，恰好就是 Jaccard 相似度 $s = \lvert A \cap B \rvert / \lvert A \cup B \rvert$。

把 $K = b \cdot r$ 行独立签名分成 $b$ 个频带、每带 $r$ 行：带内全部 $r$ 行都撞中（AND）概率为 $s^r$，全部 $b$ 个带都落空的概率为 $(1 - s^r)^b$，取补导出至少一带命中的 S 形捕获曲线（OR）：

$$
P_{\mathrm{hit}}(s; b, r) = 1 - \left(1 - s^r\right)^b, \qquad
s^* \approx \left(\frac{1}{b}\right)^{1/r}
\tag{11-5}
$$

其中 $s \in [0, 1]$ 为 4-gram 集合 Jaccard 相似度，$b$ 为分带数、$r$ 为每带行数，$s^*$ 为曲线陡峭跃迁门限（在该处捕获率接近 $1 - e^{-1} \approx 63\%$，非 `50%`）。

> **15 秒整数心算（`s = 0.5, r = 2` 吃透 AND/OR 放大器）**：
>
> - **第一步（带内 AND 降噪）**：设两段音频相似度 $s = 0.5$，每带捆 `r = 2` 行要求同时撞中，单带命中率降为 $0.5^2 = \mathbf{25\%}$（四分之一）；
> - **第二步（带间 OR 提召回）**：若并行开 `b = 4` 个带，只要任意一带撞中就算抓到重复，4 带全漏概率 $(1 - 0.25)^4 = (3/4)^4 \approx 32\%$，捕获率立刻跃升至 **`68%`**！
> - **反手看无关音频（$s = 0.1$）**：带内 AND 把单带误撞压扁到 $0.1^2 = 1\%$，4 带 OR 后的总误撞也仅约 **`4%`**！
>
> 生产常用总签名 `K = 128` 维的 **$b=16, r=8$**（$s^* \approx 0.71$）：常规近重复（$s=0.80$）捕获率达 **`94.7%`**，无关语音（$s=0.30$）误删率仅 **`0.1%`**；而激进的 $b=32, r=4$ 会把无关误删拉高到 **`22.9%`**。另外，跨平台剪辑若变速超 `5%` 且未先做 CTC 重复帧折叠，固定 4-gram 会系统错位漏检。

**基准防污染必须两级布防**：第一级把 `LibriSpeech`、`Seed-TTS-Eval`、`MMAU`、`VoiceBench` 等评测集写入只读 LSH 频带表拦截搬运；第二级必须做**说话人互斥切分**——同一个人换一句新台词时，4-gram 重合度为 `0`，LSH 完全拦不住，但声纹余弦高达 `0.99`。叠加 WavLM / ECAPA-TDNN 声纹聚类（余弦 $\ge 0.75$ 连边踢出，对应 `E11-04`）后，才能把同说话人泄露真正清零。

<a name="sec-11-4-2"></a>

### 11.4.2 音画时空同步过滤与通用音频再标注

网页视频常有口型错位、离屏画外旁白或跨镜头硬切。本小节用互相关滞后量 $\Delta\tau = t_{\mathrm{audio}} - t_{\mathrm{video}}$（正值表示声音晚到，等于 ITU 标准提前量 $-\Delta_{\mathrm{AV}}$）。管线先用 `PySceneDetect` 按镜头切分，再用 **SyncNet** 或 **Synchformer**（`arXiv:2401.16423`）在搜索窗 $[-\tau_{\max}, \tau_{\max}]$ 内计算逐时延余弦均值与峰值显著度边距：

$$
\begin{aligned}
S(\Delta\tau) &= \frac{1}{T}\sum_{t=1}^{T} \frac{\langle \mathbf{v}_t, \mathbf{a}_{t+\Delta\tau}\rangle}{\|\mathbf{v}_t\|_2\,\|\mathbf{a}_{t+\Delta\tau}\|_2}, \\
\Delta\hat{\tau} &= \arg\max_{\Delta\tau \in [-\tau_{\max}, \tau_{\max}]} S(\Delta\tau), \qquad
\mathrm{SyncMargin} = S(\Delta\hat{\tau}) - \operatorname{median}_{\Delta\tau} S(\Delta\tau)
\end{aligned}
\tag{11-6}
$$

其中 $\mathbf{v}_t, \mathbf{a}_{t+\Delta\tau}$ 为第 $t$ 帧视觉与平移后音频特征，$T$ 为有效重叠帧数，$\mathrm{SyncMargin}$ 用峰值减去全域中位数（抗周期旁瓣，常规门限 $\ge 0.20$）。

按 **ITU-R BT.1359-1** 广播标准，人脑因“光速瞬达、声速晚到”而天然宽容声音晚到 **`125 ms`**、反感声音早到超 **`45 ms`**，因此合法强同步窗为 $\Delta\tau \in [-45, +125]\ \mathrm{ms}$（25 fps 下仅对应帧移 `{-1, 0, +1, +2, +3}`）。在 `E11-05` 仿真中，滞后 `0 ms` 与 `+80 ms` 落入窗内入库强同步集，声音早到 `120 ms` 或晚到 `200 ms` 触发重对齐或剔除，而离屏画外旁白即便随机出现假峰，其 `SyncMargin ≈ 0.02 < 0.20` 也会被准确分流至纯音频库。环境声长录音再标注可接入 `AudioSetCaps` 与 [Qwen-Audio-3.1-Captioner](https://arxiv.org/html/2612.14740v1)（`160 ms` 刻度，跨窗事件仅归属结束所在窗，切忌把负局部起点截零）。

<a name="sec-11-4-3"></a>

### 11.4.3 递归合成数据模型塌缩与韵律同质化防线

由于真实世界缺乏海量多轮口语问答与对话韵律思维链（如 `COT-TTS`），后训练广泛引入 TTS 合成语音。但 Shumailov 等人（*Nature* 2024，DOI `10.1038/s41586-024-07566-y`）揭示的**递归合成模型塌缩（Model Collapse）**在声学韵律维度尤为剧烈：低温或核采样每代削掉罕见抑扬（收缩因子 $\gamma_{\mathrm{dec}} < 1$），有限样本抽样均值又向样本自身抱团（收缩因子 $1 - 1/n_{\mathrm{eff}}$），合并为单代衰减 $\alpha = \gamma_{\mathrm{dec}}(1 - 1/n_{\mathrm{eff}})$。

每代固定混入比例 $\rho_{\mathrm{real}}$ 的真人锚定语音（真人与合成均值相等前提下），令期望方差达到稳态 $\mathbb{E}[\sigma_g^2] = \mathbb{E}[\sigma_{g-1}^2] = \sigma_\infty^2$，一步移项即可解出渐近稳态下界：

$$
\begin{aligned}
\mathbb{E}\!\left[\sigma_g^2\right] &= \rho_{\mathrm{real}}\,\sigma_0^2 + (1 - \rho_{\mathrm{real}})\,\gamma_{\mathrm{dec}}\!\left(1 - \frac{1}{n_{\mathrm{eff}}}\right)\mathbb{E}\!\left[\sigma_{g-1}^2\right], \\
\sigma_\infty^2 &= \frac{\rho_{\mathrm{real}}}{1 - (1 - \rho_{\mathrm{real}})\,\gamma_{\mathrm{dec}}\!\left(1 - 1/n_{\mathrm{eff}}\right)}\,\sigma_0^2
\end{aligned}
\tag{11-7}
$$

其中 $\sigma_0^2$ 为原始真人韵律方差（归一化取 `1`），$\rho_{\mathrm{real}} \in [0, 1]$ 为真人锚定比例，$\sigma_\infty^2$ 为无限代递归后的稳态方差下界。

> **15 秒整数心算（每代缩 `20%` vs. 混 `25%` 真人保底）**：
>
> - **纯合成自循环（$\rho_{\mathrm{real}} = 0$，每代方差缩 `20%` 即留 `80%`）**：第 1 代剩 `80%`，第 2 代剩 `64%`，**3 代就只剩 $0.8^3 \approx \mathbf{51\%}$（直接腰斩）**，8 代跌破 `17%`，无限代彻底归零！
> - **混入 `25%` 真人语音保底（$\rho_{\mathrm{real}} = 0.25$）**：稳态满足 $v = 0.25 + 0.75 \times 0.8\,v = 0.25 + 0.6\,v \implies 0.4\,v = 0.25 \implies v = \mathbf{62.5\%}$！只需四分之一真人锚点，就能靠强凹杠杆把韵律方差稳稳托在六成以上永不归零（在 `E11-06` 的 $\alpha \approx 0.84$ 工况下，混 `25%` 与 `50%` 真人分别稳守 **`67.8%`** 与 **`86.3%`**）。
> - **10 秒亲耳验证（`toy 08`）**：立刻在终端运行 `.venv/bin/python scripts/omni_lab.py toy 08`（支持 `--in your_voice.wav` 传入自己录音），亲耳对比纯合成递归 8 代塌缩成单调闷声，与混入 `50%` 真人锚定保底后的抑扬保持！

<details data-pdf-mode="open-compact">
<summary>展开推导：第 g 代闭式几何级数解（式 11-7）</summary>

令 $q \triangleq (1 - \rho_{\mathrm{real}})\alpha$、差值 $\Delta_g \triangleq \mathbb{E}[\sigma_g^2] - \sigma_\infty^2$。将稳态等式 $\sigma_\infty^2 = \rho_{\mathrm{real}}\sigma_0^2 + q\sigma_\infty^2$ 从递推式两端相减，得 $\Delta_g = q\Delta_{g-1} = q^g\Delta_0$，故任意第 $g$ 代闭式解为 $\mathbb{E}[\sigma_g^2] = \sigma_\infty^2 + (\sigma_0^2 - \sigma_\infty^2)q^g$。注意：总体方差守正并不自动保证罕见方言或非言语叹息不被截断，仍需分域监测尾部多样性与真实/合成可分性。

</details>

**对比试听组 2：真实语音 8 轮递归退化对照（试听前请调低音量）**。两轨源自同一真实英语语流，共享增益 `1.09`（[`MANIFEST.json`](../codes/chapters/ch09/audio/MANIFEST.json)），经 8 轮确定性低通与时频涂抹直观呈现韵律与高频衰减：

| 试听链接（16 kHz 单声道） | 时长 | 听辨线索与声学实测 |
|---|---:|---|
| [ch09_collapse_gen0_natural_prosody.wav](../codes/chapters/ch09/audio/ch09_collapse_gen0_natural_prosody.wav) | `2.56 s` | 真实生动英语语流（$f_0$ 标准差 `44.2 Hz`），保留完整语调起伏与高频辅音 |
| [ch09_collapse_gen8_monotone.wav](../codes/chapters/ch09/audio/ch09_collapse_gen8_monotone.wav) | `2.56 s` | 8 轮退化后音高塌缩发闷（$f_0$ 标准差跌至 `0.8 Hz`），`> 3 kHz` 高频近乎归零 |

![图156 声学 MinHash LSH 碰撞 S 曲线阈值拐点与纯合成迭代 8 代基频方差塌缩及真人锚点稳态曲线](../figures/fig156_ch09_lsh_scurve_synthetic_collapse.png)

**三步读懂图 156**：① 左栏 `(a)` 中 $b=16, r=8$ 曲线在门限 $s^* \approx 0.71$ 处捕获率约 `64.4%`，仍会漏放超三分之一边缘重复，需按目标召回率前移配置；② 右栏 `(b)` 绘出 $f_0$ **标准差**（实线）与 $>2\sigma_0$ **高表现力尾部留存**（虚/点线）四条曲线：纯合成红实线 8 代跌至标准差 **`50.1%`**（对应方差 `25.1%`，尾部几乎清零），`20%` 真人锚定青绿实线稳守标准差 **`78.2%`**（对应方差不动点 `61.2%`），蓝虚线则代表 `20%` 真人下的 $>2\sigma_0$ 尾部留存（并非 `50%` 真人曲线；`50%` 真人方差不动点 `86.3%` 见 `E11-06`）；③ 两条数据防线合一：LSH 门限留足召回余量，合成池常留 `25%～50%` 真人锚点。

---

<a name="sec-11-5"></a>

## 11.5 四模态全模态联合预训练、温度混合与防遗忘调度

语料洁净合规入库后，最后一道核心命题是**五阶段冻/训课程、跨模态梯度平衡与数据配比调度**：如何让文本、图像、音频与视频四条速率相差两个数量级的流共存于同一主干，既涌现听觉与发声能力，又守住原生文本推理智商。

<a name="sec-11-5-1"></a>

### 11.5.1 五阶段渐进预训练课程与旗舰全模态蓝图

2024～2026 年的工业全模态训练普遍收敛为“逐级解冻、先理解后发声、先似然后对齐”的五阶段课程（阶段 4 多流 SFT 与反遗忘展开见[第 12 章](12_multimodal-sft-and-preference.md)）：

| 训练阶段 | 音/视编码器 | 跨模态投影器 | 文本主干（Thinker） | 语音发声头（Talker） | 纯文本回放与主力学习率 |
|---|---|---|---|---|---|
| **阶段 1：编码对齐** | 冻或低 LR | **全训**（`2e-4`） | **完全冻结** | 未接入 | 纯跨模态对齐（`0%` 文本） |
| **阶段 2：交错续训** | 低 LR 解冻 | 中 LR 解冻 | **解冻**（`3e-5`） | 未接入或仅语义 | **`45%～55%` 纯文本回放** |
| **阶段 3：发声预训** | 冻结 | 冻结 | **冻结**（防回冲） | **全训**（多码本/流匹配） | 保护 Thinker 零掉分 |
| **阶段 4：多模态 SFT** | 冻或 LoRA | 微调 | **LoRA / 轻量解冻** | 联合指令与节拍微调 | 混入 `20%～50%` 文本指令 |
| **阶段 5：偏好与 RL** | 冻结 | 冻结 | **DPO/GRPO/GSPO** | **DiffRO / Flow-GRPO** | KL 锚定 + 声学护栏 |

六类代表旗舰系统的核心预训练配方如下（详见[第 6 章](06_multistream-omni-architectures.md)与[生态看板](../site/ecosystem.html#tab-sota)）：

| 代表系统 | 阶段 1～3 预训练路线 | 多模态交错与防遗忘机制 |
|---|---|---|
| **Moshi / GLM-4-Voice**（`2410.00037` / `2412.02612`） | Moshi 700 万 h + `50%` 文本；GLM-4-Voice 1T token | 内部独白对齐文本前缀；轻合成器直出语音流 |
| **Phi-4-Multimodal**（`2503.01743`） | 冻 3.8B 文本主干，200 万 h ASR 训编码与投影器 | **MoLoRA** 按模态路由，纯文本零漂移 |
| **Kimi / MiMo-Audio**（`2504.18425` / `2512.23808`） | Kimi 1,300 万 h；MiMo 跨 **1 亿 h**（2.6T 文 / 2.4T 音） | 低帧率（5～12.5 Hz）跨越亿小时涌现音频 ICL |
| **Qwen2.5/3/3.5-Omni**（`2503.20215` / `2509.17765` / `2604.15804`） | 1.2T+ 多模态 token / 30B-A3B MoE / `3:1 DeltaNet` | Thinker–Talker 隔离与 **ARIA** 自适应交错 |
| **Gemini 1.5/2.5**（`2403.05530` / `2507.06261`） | 原生四模态稀疏 MoE，支持 **1M～2M** 长窗 | 端到端原生音频入出，长窗音频检索 `>99%` |
| **MiniCPM-o 4.5**（`2604.27393`） | 9B 端侧视听全双工联合训练 | `1 Hz` 视听时分复用分片（TDM）统一时钟 |

![图122 Emilia-Pipe 清洗输入到五阶段全模态训练冻/训状态矩阵与多模态数据配比概念图](../figures/fig122_concept_five_stage_training.png)

读图 122 三步走：① 顶栏 `(a)` 串联 `S1 → S6` 野生清洗漏斗；② 主区 `(b)` 沿左向右展开五阶段冻/训切换——阶段 1 冻主干只训投影器防初期大梯度震碎语言底盘，阶段 2 解冻主干并维持 `45%～55%` 纯文本回放，阶段 3 冻 Thinker 专训 Talker，再交棒第 12～13 章的阶段 4～5；③ 底部对照文本与音频数据配比演化。

<a name="sec-11-5-2"></a>

### 11.5.2 四模态 token 预算、损失重加权与 ARIA 自适应速率交错

一段 10 秒对话视频中，文本转写仅约 `35` token，12.5 Hz 音频占 `125` token，而 2 fps 视频（每帧 256 token）会独占 `5,120` token——高达总长的 **`97%`**。按全局 token 等权求平均交叉熵，静态背景 patch 会直接淹没文本与声音。

为此，先过滤出当前批的非空活跃模态 $\mathcal{M}_{\mathrm{act}}$（防缺失模态 `N_m = 0` 奇异），再给模态 $m$ 的每个 token 除以 $N_m^\gamma$。由于该模态共有 $N_m$ 个 token，整条模态合起来的话语权正好是 $N_m \cdot N_m^{-\gamma} = N_m^{1-\gamma}$：$\gamma = 0$ 按人头拼总量，$\gamma = 0.5$ 按 $\sqrt{N_m}$ 温和折中，$\gamma = 1$ 各模态完全平权：

$$
\begin{aligned}
\mathcal{L}_{\mathrm{omni}}(\theta) &= \sum_{m \in \mathcal{M}_{\mathrm{act}}} \frac{\omega_m}{Z_{\mathrm{omni}}\, N_m^{\gamma}} \sum_{t \in \mathcal{I}_m}\bigl(-\ln \pi_\theta(x_t \mid x_{<t})\bigr), \\
\mathcal{M}_{\mathrm{act}} &= \{m \in \{\mathrm{txt}, \mathrm{img}, \mathrm{aud}, \mathrm{vid}\} : N_m > 0\}, \quad
Z_{\mathrm{omni}} = \sum_{m \in \mathcal{M}_{\mathrm{act}}} \omega_m\, N_m^{1 - \gamma}
\end{aligned}
\tag{11-8}
$$

其中 $\mathcal{I}_m$ 与 $N_m = \lvert \mathcal{I}_m\rvert$ 为活跃模态 $m$ 的位置集与 token 数，$\omega_m > 0$ 为业务先验权重（默认 `1`），$\gamma \in [0, 1]$ 为长度衰减指数，$Z_{\mathrm{omni}}$ 确保各模态总权重和为 `1`。

**直观对照（批 `txt=35 / aud=125 / vid=5120`）**：$\gamma = 0$ 时视频独占 `97%`，文+音合计仅 **`3%`**；切到工程主力 **$\gamma = 0.5$** 后，三者按 $\sqrt{N_m} \approx 6 / 11 / 72$ 分权，文+音话语权立涨 **`6.4×`** 来到 **`19.3%`**；若强行取 $\gamma = 1.0$（三方各占 `33.3%`），一旦某批恰巧只有 `2` 个带噪文本 token，单 token 梯度会被放大 **2,560 倍**诱发训练震荡，因此生产首选 $\gamma = 0.5$。

在音文流式交错对齐上，**Qwen3.5-Omni**（`arXiv:2604.15804`）提出**自适应速率交错对齐（ARIA）**，按说话人瞬时语速 $r_{\mathrm{spk}}(k)$ 动态伸缩每块音频 token 数，并用上下界 $[\rho_{\min}, \rho_{\max}]$（典型 `[2.0, 6.0]`）同时防急促吞字与慢停顿卡顿：

$$
\begin{aligned}
\rho_{\mathrm{interleave}}(k) &= \operatorname{clip}\!\left(\frac{f_r}{r_{\mathrm{spk}}(k)},\, \rho_{\min},\, \rho_{\max}\right), \\
n_{\mathrm{aud}}(k) &= \left\lceil \rho_{\mathrm{interleave}}(k)\, n_{\mathrm{txt}}(k) \right\rceil, \qquad n_{\mathrm{txt}}(k) \triangleq \Delta w_k
\end{aligned}
\tag{11-9}
$$

其中 $f_r$ 为音频帧率（如 `12.5 Hz`，每 token `80 ms`），$n_{\mathrm{txt}}(k)$ 为第 $k$ 块文本子词数（如 `4` 词）。快语速（`8 tok/s`）时原始比 `1.56` 被下限 `2.0` 托底至 `8` 个音频 token 保底分辨率防吞字；极慢停顿（`1.5 tok/s`）时原始比 `8.33` 被上限 `6.0` 截顶至 `24` 个音频 token（`1.92 s`），免去无限制等待导致的 `2.72 s` 卡顿；遇长达数秒的无词沉思，仍需显式插入静音标记以防后续语块错位。

<a name="sec-11-5-3"></a>

### 11.5.3 温度缩放多域混合、双模态调和均值与文本回放防遗忘

进入阶段 2 全参数续训后，团队需要拍板三件事：**多域温度 $T_{\mathrm{mix}}$**、**为什么音频梯度会把原文本能力拽偏**，以及**纯文本回放占比 $\rho_{\mathrm{txt}}$ 的最优膝点**。

**（1）为什么解冻训音频会冲垮文本智商？（音频拽权重 vs. 50% 文本回放拉绳子）**：物理原因非常直接，并不需要借用牵强的力学弹簧类比。纯文本基座原本安稳停在文本损失的低谷里；阶段 2 一旦解冻全参、大比例喂入高频声学 token，音频更新梯度就会持续把共享注意力与前馈权重往声学特征方向拽，导致原本精细对齐的文本逻辑子空间发生漂移（即“语音税”遗忘）。解决手段就两条路：
- **全参续训路线**：每批混入约 **`50%` 纯文本回放**，相当于在音频梯度往外拽的同时，安排一股等量级的纯文本梯度反向“拉绳子”，再辅以 **DiVA**（`2410.02678`）或 **DeSTA2.5-Audio**（`2507.02768`）自生成蒸馏压低 KL 漂移，就能把共享权重稳稳锁在“既懂声音又保智力”的交集流域里；
- **严格零掉分路线**：若业务红线要求纯文本零退化，则直接跳过全参拔河，采用 **MoLoRA 冻结文本主干**（如 Phi-4-Multimodal）或 **Thinker–Talker 梯度隔离**（如 Qwen3-Omni），从架构上彻底切断音频梯度流向语言主干。

**（2）温度缩放多域语料混合（全书主讲）**：从五个大小悬殊的语料池（如英语占 `50%`、稀缺方言仅 `2%`）抽样时，按自然容积抽会让小语种学不到，强行五池均分又会把小池反复抽干导致死记硬背。温度缩放 $p_i \propto D_i^{1/T_{\mathrm{mix}}}$ 用单个旋钮在“自然占比”与“完全均匀”间连续折中，并借对数平移防万亿级规模溢出：

$$
p_i(T_{\mathrm{mix}}) = \frac{D_i^{1/T_{\mathrm{mix}}}}{\sum_{j=1}^{M} D_j^{1/T_{\mathrm{mix}}}} = \frac{\exp\!\left(\frac{1}{T_{\mathrm{mix}}}(\ln D_i - \ln D_{\max})\right)}{\sum_{j=1}^{M}\exp\!\left(\frac{1}{T_{\mathrm{mix}}}(\ln D_j - \ln D_{\max})\right)}, \qquad
\kappa_i(T_{\mathrm{mix}}) = \frac{p_i(T_{\mathrm{mix}})}{D_i / \sum_{j=1}^{M} D_j}
\tag{11-11}
$$

其中 $D_i$ 为第 $i$ 域原始规模（$D_{\max} = \max_j D_j$），$T_{\mathrm{mix}} > 0$ 为混合温度（`1` 为自然占比，工业常规 `1.5～3.0`），$\kappa_i$ 为相对自然占比的过采样倍率。

将五域 `[50%, 25%, 15%, 8%, 2%]` 代入式 `(11-11)`（`E11-07`，CLI 扩展 `E11-10`）：$T_{\mathrm{mix}} = 2.0$ 时稀缺方言占比从 `2.0%` 抬至 **`7.0%`**（过采样 `3.5×`）；$T_{\mathrm{mix}} = 3.0$ 时升至 **`10.2%`**（`5.1×`，遍历约 `3.8` 轮，守在 **4 轮过拟合红线**内）；一旦推至 $T_{\mathrm{mix}} = 5.0$，过采样飙至 `6.8×`、遍历破 **5.1 轮**，模型便转向死记小语料原句。

![图55 温度缩放多域语料混合比例、稀缺方言过采样倍率与文本回放防语音税帕累托膝点曲线](../figures/fig55_ch11_multistage_curriculum_mix.png)

读图 55 两栏联动：① 左栏 `(a)` 展示五域随 $T_{\mathrm{mix}}$ 的重加权，顶带红虚线标出稀缺方言倍率从 `1.0×` 依次抬至 `3.5×`（`T=2`）、`5.1×`（`T=3`）与 `6.8×`（`T=5`）；② 右栏 `(b)` 对应双模态回放曲线，深绿调和均值在 **`0.45–0.60`** 绿色阴影带隆起拱顶并在 **`ρ_txt = 0.55`** 达峰 **`70.9%`**，顶部紫点线对应冻结主干（`MoLoRA 78.0%`）的零漂移基线。

**（3）双模态调和均值与纯文本回放帕累托膝点**：评判回放比例 $\rho_{\mathrm{txt}} \in [0, 1]$ 不能用算术平均（否则“文本满分、音频归零”也能拿 50 分），必须用严惩短板的**调和均值**：

$$
H_{\mathrm{bi}}(\rho_{\mathrm{txt}}) = \frac{2\,\mathrm{Acc}_{\mathrm{txt}}(\rho_{\mathrm{txt}})\,\mathrm{Acc}_{\mathrm{aud}}(\rho_{\mathrm{txt}})}{\mathrm{Acc}_{\mathrm{txt}}(\rho_{\mathrm{txt}}) + \mathrm{Acc}_{\mathrm{aud}}(\rho_{\mathrm{txt}})}, \qquad
\rho_{\mathrm{txt}}^{*} = \arg\max_{\rho_{\mathrm{txt}} \in [0, 1]} H_{\mathrm{bi}}(\rho_{\mathrm{txt}})
\tag{11-12}
$$

其中 $\mathrm{Acc}_{\mathrm{txt}}, \mathrm{Acc}_{\mathrm{aud}}$ 分别为续训后的纯文本与音频准确率。在 `E11-07` 的 1,000 步轨迹（纯文本基线 `78.0%`）上：纯音频零回放（$\rho_{\mathrm{txt}}=0$）让文本暴跌 `43.7 pp` 至 `34.4%`（$H_{\mathrm{bi}} = 49.0\%$）；回放拉至 **`50%～55%`** 时，文本稳在 `64.5%～66.3%`、音频保持 `76.1%～78.2%`，调和均值拱起 **`70.7%～70.9%`** 的平滑高原——与 Moshi（`50%`）及 MiMo-Audio（`52%`）的工业实测高度吻合。若两项基准随机猜测底线悬殊，选型时须先归一化并附加纯文本掉分硬底线。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim09_data_mix_replay.html?embed=1" data-sim-title="Sim-09 互动微模拟器：温度缩放多域混合与纯文本回放防遗忘调度">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Sim-09 多域温度混合与纯文本回放防遗忘实验室
      <span class="sim-embed-sub">动手拖动混合温度 T_mix、低资源域规模与文本回放占比 ρ_txt，实时观察过采样倍率、双模态调和均值拱顶与冻结骨干零漂移对照</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/sim09_data_mix_replay.html">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Sim-09 反例动手剧本**：将混合温度推至 `5.0` 看稀缺域撞穿 4 轮过拟合红线；把纯文本回放拖到 `0.00` 看文本准确率暴跌 `43.7 pp`，再拉回 `0.50–0.55` 核验调和均值高原（`70.9%`）并与冻结骨干零漂移对照。

---

<a name="sec-11-6"></a>

## 11.6 失效边界总账与动手验证

<a name="sec-11-6-1"></a>

### 11.6.1 本章数据工程与预训练失效边界总账

| 失效模式 | 触发条件 | 核心后果与标准防御 |
|---|---|---|
| **纯语音冷启动税** | `> 25 Hz` 多码本从零预训 | 稀释 `133×`、参数缩水 `9×` → 文本初始化 + 低帧率语义流 + 前向 KL 蒸馏 |
| **混合仓 NC/SA 传染** | 整包加载未过滤仓库 | 商用权重遭污染 → 四层许可 CI 硬门禁，限定 `Emilia-YODAS/` 等洁净分片 |
| **DNSMOS 过严误杀** | $\tau_{\mathrm{dns}} \ge 3.5\text{–}4.0$ | 存活跌至 `4%～22%` 且副语言锐减 → 主线守 `3.0`，副语言轨放宽至 `2.6` |
| **近重复与声纹泄露** | 仅靠文件名或转写去重 | 评测虚高 → `b=16, r=8` MinHash + 声纹余弦 $\ge 0.75$ 互斥切分 |
| **音画错位与旁白** | 未按镜头与 ITU 窗过滤 | 视听模型口型漂移 → `PySceneDetect` + `Synchformer`（`SyncMargin >= 0.20`） |
| **递归合成塌缩** | 纯合成多代自循环 | 每代缩 `20%` 时 3 代腰斩 → 常留 `25%～50%` 真人锚点并监控尾部多样性 |
| **过热温度与遗忘** | $T_{\mathrm{mix}} \ge 5$ 或低回放 | 稀缺域死记、文本掉分超 `39 pp` → 温度守 `1.5～3.0`，全参配 `45%～55%` 回放 |

### 配套动手微玩具与独立习题册（E11-01 ～ E11-08，共 8 题，含 CAP-11）

> 为保持主干正文聚焦核心原理、避免题干下方直接剧透解答，本章全部 **8 道零 GPU 分阶练习（E11-01 ～ E11-08）**及独立系统设计大题 **`CAP-11`** 收录于《卷三》配套习题册。
>
> - **10 秒可听崩塌微玩具（`toy08`）**：运行 `.venv/bin/python scripts/omni_lab.py toy 08`，亲耳对比“8 代递归合成数据模型塌缩 vs 50% 真人锚定”（支持 `--in your_voice.wav` 与 `--student` 填坑验通）。
> - **打开本章完整习题与分步解析**：[第 11 章 · 音频数据工程、数据集治理与多模态预训练 · 配套习题册（8 题 + CAP-11）](../exercises/ex11_data-engineering-and-multimodal-pretraining.md) ｜ 直达 [CAP-11 系统设计大题](../exercises/ex11_data-engineering-and-multimodal-pretraining.md#cap-11)
> - **按题号一键校验学生填空**：`.venv/bin/python scripts/omni_lab.py check E11-01` 或 `check ch11`

> **三句接力棒（带进第 12 章）**
> 1. **本章已交付**：一条商用洁净、去重防污染、无填充打包且配好 `50%` 纯文本回放的预训练底座流水线。
> 2. **带去下一章的资产**：刚走出阶段 1～3 预训练的音频大模型已经“听得见、不断片”，也保住了原生语言底盘。
> 3. **第 12 章要解的悬念**：为什么同一类竞赛数学任务，打字答对 `75%`、换语音念出来却暴跌到 `6%`？下一章我们用多流 SFT 掩码、五大反遗忘防线与 SimPO 均值偏好优化，把这颗底座真正调教成听话好用的语音助手。

## 原始资料与延伸阅读

1. **缩放律与对齐**：*Scaling Speech LMs* ([2404.00685](https://arxiv.org/abs/2404.00685)); *TWIST* ([2305.13009](https://arxiv.org/abs/2305.13009)); *AudioPaLM* ([2306.12925](https://arxiv.org/abs/2306.12925)); *Spirit LM* ([2402.05755](https://arxiv.org/abs/2402.05755)); *SpeLangy* ([2510.20860](https://arxiv.org/abs/2510.20860)); *SALAD* ([2510.13632](https://arxiv.org/abs/2510.13632))。
2. **开源语料支柱**：*Common Voice* ([1912.06670](https://arxiv.org/abs/1912.06670)); *People's Speech* ([2111.09344](https://arxiv.org/abs/2111.09344)); *WavCaps* ([2303.17395](https://arxiv.org/abs/2303.17395)); *Libriheavy* ([2309.08105](https://arxiv.org/abs/2309.08105)); *Emilia / Emilia-YODAS* ([2407.05361](https://arxiv.org/abs/2407.05361), [2501.15907](https://arxiv.org/abs/2501.15907)); *Granary* ([2505.13404](https://arxiv.org/abs/2505.13404)); *Audio Flamingo 3* ([2507.08128](https://arxiv.org/abs/2507.08128)); *YODAS v3* ([2609.29448](https://arxiv.org/abs/2609.29448)); *Emilia2* ([2611.13614](https://arxiv.org/abs/2611.13614))；全量 88 语料见[生态看板](../site/ecosystem.html#tab-license)与 [HB-06 §1](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-1)。
3. **清洗、同步与塌缩**：*pyannote* ([1911.01255](https://arxiv.org/abs/1911.01255)); *DNSMOS* ([2010.15258](https://arxiv.org/abs/2010.15258), [2110.01763](https://arxiv.org/abs/2110.01763)); *Lhotse* ([2110.12561](https://arxiv.org/abs/2110.12561)); *UTMOS* ([2204.02152](https://arxiv.org/abs/2204.02152)); *WhisperX* ([2303.00747](https://arxiv.org/abs/2303.00747)); *BS-RoFormer* ([2309.02612](https://arxiv.org/abs/2309.02612)); *Synchformer* ([2401.16423](https://arxiv.org/abs/2401.16423)); *Model Collapse* ([DOI:10.1038/s41586-024-07566-y](https://doi.org/10.1038/s41586-024-07566-y)); *Sortformer* ([2507.18446](https://arxiv.org/abs/2507.18446)); *Qwen-Audio-3.1-Captioner* ([2612.14740](https://arxiv.org/abs/2612.14740))。
4. **联合预训练系统**：*Gemini 1.5/2.5* ([2403.05530](https://arxiv.org/abs/2403.05530), [2507.06261](https://arxiv.org/abs/2507.06261)); *Moshi* ([2410.00037](https://arxiv.org/abs/2410.00037)); *DiVA* ([2410.02678](https://arxiv.org/abs/2410.02678)); *GLM-4-Voice* ([2412.02612](https://arxiv.org/abs/2412.02612)); *Phi-4-Multimodal* ([2503.01743](https://arxiv.org/abs/2503.01743)); *Qwen2.5/3/3.5-Omni* ([2503.20215](https://arxiv.org/abs/2503.20215), [2509.17765](https://arxiv.org/abs/2509.17765), [2604.15804](https://arxiv.org/abs/2604.15804)); *Kimi-Audio* ([2504.18425](https://arxiv.org/abs/2504.18425)); *DeSTA2.5* ([2507.02768](https://arxiv.org/abs/2507.02768)); *MiMo-Audio* ([2512.23808](https://arxiv.org/abs/2512.23808)); *MiniCPM-o 4.5* ([2604.27393](https://arxiv.org/abs/2604.27393))。
