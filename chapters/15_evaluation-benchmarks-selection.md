# 第 15 章 · 数据集、定量榜单、评测红线与系统选型验收

🌐 **简体中文** ｜ [English](../chapters_en/15_evaluation-benchmarks-selection.md)

> **前置门槛与双轨阅读指引**：本章属于 **关卡 1A + 2b（Gate 1A+2b）**，默认读者已了解第 0 章的基础概率、线性代数与信息论概念，并熟悉第 3～14 章（含[第 11 章](11_data-engineering-and-multimodal-pretraining.md)数据工程）的核心流程。本章是一门面向工程落地与初学者的**评测与选型方法论课**，聚焦“如何识破失真榜单、如何手算核心指标、如何穿透四层开源许可、如何用硬约束帕累托选型”；全书 88 项语料/基准全谱、完整 SOTA 细表与 251 仓许可台账统一归档于 Layer-2 参考手册 [**`HB-06`**](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)、快照 [`2026-12.json`](../reports/snapshots/2026-12.json) 与证据复核清单 [`evidence-review.md`](../docs/evidence-review.md)。正文采用双轨编排：**§15.1～§15.6** 为工程必修主干，首遍阅读可跳过标有 `[★★ 进阶选读]` 的 **§15.7**。全部 16 道零 GPU 验证代码位于 [`chapter14_experiments.py`](../codes/chapters/ch14/chapter14_experiments.py)。

> **实战手册与互动实验联动**：配合 [HB-06](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md) 查验基准勘误与许可限制，在 [Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html) 分析端到端 V2V 时延瀑布图与咖啡馆误打断测试，并在 [Lab 6](../assets/readme/lab/lab06_quantization_vram_spatial.html) 评估 50k 步量化盲区及单 GPU 并发 Pareto 权衡。

在前十三章里（含第 11 章数据工程），我们依次拆解了听觉前端、神经编解码器、全模态主干、语音识别与合成、通用音频推理、全双工对话、强化学习与流式部署。当工程团队真正要把一套语音或全模态系统推向生产时，最棘手的问题往往不再是“能否跑通一次演示”，而是三个冷峻的现实追问：如何审计评测数据污染与分片泄漏、如何辨别真伪难分的榜单分数、以及怎样在延迟、成本、精度与法律合规的四重硬约束下做出经得起复盘的选型决策。

在语音与音频人工智能领域，失真的评测比没有评测更具误导性。一份忽略文本归一化口径的词错率表格，能凭空抹掉数个百分点的格式错误；一段跨听测面板拼凑的绝对平均意见分（MOS），可能仅仅反映听评员的参考锚点漂移；一款仓库首页写着宽松代码许可的零样本合成模型，其权重可能因训练语料条款而无法合法商用。

本章沿着“由点及面”的七步主线展开：先用一个真实污染案例切入数据审计（§15.1），再通过病态榜单实战掌握四红线与八要素（§15.2），接着手把手拆解编辑距离、归一化与 `SIM-o`/`SIM-r` 数学（§15.3），随后精拆 1 张完整榜单并提炼七赛道帕累托锚点（§15.4），演练 1 套模型栈的四层许可拒签与替换（§15.5），用硬约束决策树收束四大真实场景（§15.6），最后为进阶读者补齐竞技场统计与 $\mathrm{FAD}_\infty$（§15.7）。

### 本章要点快速索引（要点 → 公式 / 配图 / 实验）

| 本章要点 | 对应公式 | 对应配图 | 对应实验 / 练习 |
|---|---|---|---|
| 评测防污染审计、四条评测红线与八要素标准化报告口径（[§15.1–§15.2](#sec-15-1)） | 式 (15-1) | 图 128 | [`E15-05`](#e15-05)、[`E15-07`](#e15-07)、[`E15-09`](#e15-09) |
| 编辑距离 WER/MER/cpWER 归一化陷阱与 `SIM-o`/`SIM-r` 染色反超（[§15.3](#sec-15-3)） | 式 (15-2) ～ 式 (15-8) | 图 65、图 66 | [`E15-01`](#e15-01) ～ [`E15-06`](#e15-06) |
| 七赛道基准快照、四层许可证合规与硬约束帕累托选型树（[§15.4–§15.6](#sec-15-4)） | 式 (15-9) ～ 式 (15-10) | 图 67、图 68、图 129 | [`E15-08`](#e15-08) ～ [`E15-13`](#e15-13) |
| Bradley–Terry 置信区间、LLM 评审校准与减偏 $\mathrm{FAD}_\infty$ 外推（[§15.7](#sec-15-7)） | 式 (15-11) ～ 式 (15-17) | 图 160 | [`E15-14`](#e15-14) ～ [`E15-16`](#e15-16) |

---

<a name="sec-15-1"></a>

## 15.1 评测数据污染审计、分片防漏与双轨试听策略

<a name="sec-15-1-1"></a>

### 15.1.1 评测数据污染、分片泄漏与跨语料溯源审计

**先看一个真实工程事故故事**：某初创团队为上线一款商用语音助手，下载了热门开源多语语料原版 `Emilia` 微调零样本 TTS，又用 `VoiceBench`（拿 TTS 把纯文本知识题 MMLU 念成音频）验收自己的音频大模型。上线前法务与评测复盘却同时拉响警报：一边发现整库加载时把 `CC-BY-NC-4.0` 非商用分片混进了训练集，整套权重面临商业禁售风险；另一边把音频置零、只送文字提问，模型竟凭纯文本预训练记忆答对 `85%`，所谓“听觉推理高分”实为文本记忆泄漏！

大规模训练语料的清洗漏斗与去重算法已归口于 [**第 11 章**](11_data-engineering-and-multimodal-pretraining.md)，88 项单行权威语料的完整规模与许可边界归档于 [**`HB-06 §1A`**](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)。围绕上述两类事故，评测入库前必须逐一排查**五大污染与泄漏风险**：

1. **TTS 重配文本污染（“盲听高分”假象）**：直接用 TTS 把 MMLU、TriviaQA、BBH 等纯文本集念成音频（如 `VoiceBench`、`OpenAudioBench`、`Big-Bench Audio`、`VoxEval`），让大语言模型单凭文本记忆刷出高分。*审计动作*：同步跑“纯文本输入 vs. 原生音频输入”消融，核验音频信息真实增益。
2. **公开训练/测试集声学重叠**：经典评测集（`LibriSpeech`、`VoxPopuli`、`GigaSpeech`、`AMI`）易混入百万小时级聚合语料，如 `YODAS v3`（`2609.29448`）、`Granary`（`2505.13404`）与 `Common Voice v25.0`（`1912.06670`）。*审计动作*：按第 11 章在入库前强制跑 MinHash 离散 token 去重与声学指纹碰撞排查。
3. **外链失效与存活子集漂移**：依赖外部视频链接的基准（`AudioSet`、`AudioCaps`、`VGGSound`、`WorldSense`、`VoxConverse`）随年份自然失效 `15%～25%+`，不同年份下载的测试集早已失配。*审计动作*：披露实际存活样本数 $N$，并在同一本地冻结快照上重跑基线。
4. **复合分片与非商用遗传传染**：同一仓库常混装商用与非商用分片——例如洁净 `Emilia-YODAS`（CC-BY-4.0）与原版 `Emilia` / `Emilia2`（CC-BY-NC）、`People's Speech`（含 CC-BY-SA）、`DuplexChat`（仅时间戳清单 MIT，不分发底层播客音频）、`WavCaps`（含 BBC SFX NC）、`LibriMix`（含 WHAM! NC）及 `AudioSkills-XL`（OneWay NC）。*审计动作*：按分片粒度声明白名单，严格隔离 `Emilia-YODAS` 与无音频再分发权/NC 语料。
5. **声学域与人群盲区**：只测棚录健康成人英语（`LibriSpeech test-clean`、`LJSpeech`），会完全掩盖真实噪声、打断重叠、方言口音、构音障碍（`SAP`）与跨物种（`BirdSet`）域偏移。*审计动作*：强制采用“洁净基线 + 野生含噪/口音分片（如 `URGENT24`、`HumDial-FDBench`）”双轨验收。

将上述五类风险收束为一张 3 列极简入库速查卡（完整 88 项明细见 [`HB-06 §1A`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)）：

| 污染类型 | 典型症状 | 第一排查动作 |
|---|---|---|
| **1. TTS 文本污染** | 音频置零仍得高分 | 跑纯文本 vs. 音频消融 |
| **2. 训测声学重叠** | 公开集分奇高、私集崩 | MinHash + 声学指纹查重 |
| **3. 外链存活漂移** | 同名基准逐年缩水 20% | 锁本地快照并报实测 $N$ |
| **4. 混分片 NC 传染** | 一键整库带入 NC 权重 | 分片级白名单隔离入库 |
| **5. 棚录人群盲区** | 洁净满分、野外噪声崩 | 绑定 `URGENT24` 等野集 |

<a name="sec-15-1-2"></a>

### 15.1.2 112 段交付合成 WAV 与 16 段规划真实短语音锚点的双轨试听策略

本教程的零 GPU 代码仓库面向本地离线可复现设计，仓库现已随书交付 **112 段纯 NumPy 确定性合成 WAV**，并配套制定了 **16 段规划真实人声短语音锚点规范**，两条互补听觉资产线的许可登记与核验规则统一记录在 [`THIRD_PARTY.md`](../codes/chapters/ch00/THIRD_PARTY.md)。

合成音频线的优势在于**完全确定、字节级可复现且机制解耦**。我们在全书各实验章节中通过精确控制谐波、共振峰、相位截断、量化噪声或回声延迟，让读者用耳朵直接听见混叠、高频擦音损失、块边界爆音与全双工打断抢话的物理成因；同一组对比音频严格共用显式导出增益，避免逐文件峰值归一化掩盖响度与失真差异。

然而，纯数学合成信号无法覆盖真实人类声道的微细抖动、自然呼吸停顿、地域口音以及复杂汉英混读时的协同发音，因此不能单独作为感知自然度的终极参考。为此，仓库制定了**16 段规划真实短语音锚点规范**：每段锚点严格控制在 2～4 秒，只从许可清晰且允许再分发的 **CC0 或 CC-BY-4.0** 公开语料中裁取，涵盖男女多音色、清浊高频擦音（`/s/`、`/sh/`）、普通话四声变调、中英代码转换、自然笑声/叹气副语言以及轻度真实环境底噪。

在工程治理上，引入这 16 段真实锚点遵循三条透明原则：第一，不虚构或外链失效的第三方下载网址；第二，每一段入仓锚点都须在 [`THIRD_PARTY.md`](../codes/chapters/ch00/THIRD_PARTY.md) 中同步登记原始公开文件出处、裁剪起止秒数、校验摘要与完整原作者署名，并保留原许可；第三，验收时将真实锚点与合成探针配对盲听，确保模型既符合物理规律，也在真实人声上无金属感或韵律塌缩。

---

<a name="sec-15-2"></a>

## 15.2 四条音频评测红线与八要素性能报告口径

<a name="sec-15-2-1"></a>

### 15.2.1 八要素同口径性能报告协议与“30 秒病态榜单找茬”

为什么两篇同样宣称在“LibriSpeech 上测得 2.4% WER”或“在 MMAU 上拿到 72%”的论文，把它们的数字放进同一张对比表里往往毫无意义？根源在于缺失上下文口径。为了把不可比的数字泡沫挤干，本教程约定：凡正文、技术报告或上线评审单中给出任何定量指标，都须齐备以下**八要素**：

1. **数据集与精确划分**：写明语料版本与切分，例如 LibriSpeech `test-clean` 共 2,620 句，MMAU 原始 `test-mini` 与修订版 `v05.15.25` 不可混用。
2. **声学与任务条件**：注明零样本或微调、干净近讲或远场混响、纯音频或音视频联合、直接解码或开启思维链（`+Think`）。
3. **算法与因果配置**：写清精确 checkpoint、参数量、量化器层数 $Q$、码本大小 $V$、帧率（Hz）、码率（kbps）与前瞻帧数。
4. **指标精确定义与优劣方向**：明确是 `PESQ-WB` 还是 `PESQ-NB`、是 `SIM-o` 还是 `SIM-r`、文本归一化器版本、以及越高越好（$\uparrow$）或越低越好（$\downarrow$）。
5. **同条件基线**：提供人类/真值上限、随机下限或同一评测脚本下重跑的经典基线（如 Whisper-large-v3 或级联基线）。
6. **统计聚合与置信度**：注明微平均还是宏平均、样本量 $N$、随机种子或 95% 置信区间（CI），避免拿单次抖动当显著提升。
7. **硬件与延迟语境**：标明推理硬件型号（GPU SKU 或手机芯片）、并发路数 $C$、首包延迟（TTFA）与实时率（RTF / RTFx）。
8. **一手出处**：精确到论文 arXiv 编号与具体表格号、官方模型卡或带日期戳的公开榜单快照。

> **🔍 30 秒实战演练：给一张“藏了 4 个坑”的模拟论文表找茬**
>
> 假设某份上线评审材料贴出下表并宣称“新模型全面领先”，试着用上面的八要素与下节四红线当场揪出 4 处致命漏洞：
>
> | 宣称指标 | 新模型 X | 竞品基线 Y | 隐藏的评测陷阱（读完先想 5 秒再看） |
> |---|---:|---:|---|
> | **MMAU 音频推理** | `76.8%`（`v05.15.25`） | `71.4%`（原版） | **违背要素 1**：修订版与原版天然差 `5～6 pp`，不可跨版比 |
> | **说话人相似度** | `0.86`（`SIM-r`） | `0.79`（`SIM-o`） | **违背红线 2**：`SIM-r` 吃编解码染色红利，须统一测 `SIM-o` |
> | **Video-MME 视频理解** | `78.5%`（`w/ sub`） | `72.0%`（`w/o sub`） | **违背要素 2**：开字幕等于偷看文本捷径，与纯音画不可比 |
> | **6 路并发流式 RTF** | `0.28`（按 320 ms 窗） | `0.82`（按 80 ms 帧移） | **违背红线 3**：误除 4 倍窗长把真实 `RTF = 1.14` 伪装成实时 |

<a name="sec-15-2-2"></a>

### 15.2.2 四条不可妥协的音频评测红线

在八要素口径之上，音频与语音系统的物理特性和人类听觉心理决定了四条不可逾越的评测红线。

![图128 四条音频评测红线（视觉机理证明）与八要素同口径底座](../figures/fig128_concept_four_eval_redlines.png)

按“逐一扫过四个视觉证明框 → 落地底部八要素底座”读 **图 128**：

1. **先看上排红线 1 与红线 2（主观盲听与代理/声纹口径）**：左上第 1 卡画出同一音频在低质组 `3.82` 与高质组 `2.99` 之间差出 `+0.83 分` 虚差，右侧给出同组并排盲听 `CMOS [-3..+3]` + 95% CI 正解；右上第 2 卡左侧展示 `UTMOS` 代理分在真人天花板附近拐入淡红 `反转区`，右侧用绿实线 `SIM-o`（比对原始参考）与红虚线 `SIM-r`（比对 Codec 重构而虚高）区分声纹口径，并警示裁判换序翻转达 `52%`，须双序互换加真人锚点校准。
2. **再看下排红线 3 与红线 4（流式时延口径与声学三探针）**：左下第 3 卡画出 75% 重叠滑窗——窗长 $D_{\mathrm{win}} = 320\ \mathrm{ms}$、帧移 $D_{\mathrm{hop}} = 80\ \mathrm{ms}$、单步耗时 $T_{\mathrm{compute}} = 91\ \mathrm{ms}$ 时，误除窗长会把真实超时的 `RTF = 1.14` 虚压 4 倍成 `0.28`；右下第 4 卡并列三项上线前声学伪影探针——① 副语言情感（6-bit 翻译仅跌 `0.13` 而 `RAVDESS` 跌 `3.71 pp`）、② 声调基频 $f_0$ 轨迹连续性、③ `4–8 kHz` 高频擦音与 `INT4` 金属蜂鸣检查，钉死量化与低码率上线须三探针齐过、绝不可仅凭 `WER` 签字放行。
3. **最后落到底部八要素蓝条**：四条红线如同四道串联闸门，只要任意一道失守，线上听感或交互体验依然可能溃败。

下面逐条给出这四条红线的定量支撑：

**红线一：不可跨听测面板直接比较绝对 MOS 分**。依据 ITU-T P.800 / P.808 绝对等级评分（ACR，1～5 分），人类听评员的打分并非固定标尺，而是强烈的**上下文相对锚定行为**（范围均衡化偏置）。当同一套待测语音合成系统被放进一组较差基线中盲听时，听评员会把它推向接近 4 分；若将完全相同的音频放进一组接近真人录音的高质量面板里，听评员会把它压低至 3 分左右。

在实验 `E15-05` 中，我们将真实质量为 3.6 的同一系统同时放入低质量面板与高质量面板（各 30 名听评员），其绝对 MOS 分别录得 **`3.818`** 与 **`2.989`**，仅因面板组合不同就凭空产生 **`+0.830` 分**的虚假落差。相比之下，在同一面板内执行并排对比平均意见分（CMOS，$-3$～$+3$）或带隐藏参考与低通锚点的 **MUSHRA**（ITU-R BS.1534，0～100 连续标尺），能把配对 95% 置信区间半宽收紧至 **`0.091`**，稳健复原真实排位。

这背后有直接的方差抵消证明：设评委 $u$ 对系统 $s$ 的打分为 $Y_{u,s} = q_s + b_u + \epsilon_{u,s}$，其中 $b_u \sim (0, \sigma_b^2)$ 为评委与面板锚点偏移，$\epsilon_{u,s} \sim (0, \sigma_\epsilon^2)$ 为独立随机误差。

跨面板取两评委之差 $Y_{u,A} - Y_{v,B}$ 时，方差为 $2\sigma_b^2 + 2\sigma_\epsilon^2$ 且面板偏移不抵消；同面板由同一评委配对得 $Y_{u,A} - Y_{u,B} = (q_A - q_B) + (\epsilon_{u,A} - \epsilon_{u,B})$，消去 $b_u$ 并把方差压至 $2\sigma_\epsilon^2$。

执行国际电联 **[ITU-R BS.1534-3（2015）](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1534-3-201510-I!!PDF-E.pdf)** 标准 MUSHRA 盲听时，须在 `0～100` 连续质量标尺（每 20 分依次对应 `Bad / Poor / Fair / Good / Excellent`，单条刺激建议约 `10 s` 且不超过 `12 s`）上同屏并排放入**未处理隐藏参考（Hidden Reference）**、**`3.5 kHz` 低通标准锚点**与 **`7.0 kHz` 低通中等质量锚点**（§5.1），并严格执行两条**被试后筛剔除红线（§4.1.2）**：凡将隐藏参考打在 `< 90` 分的题项比例 `> 15%`，或将 `7.0 kHz` 中锚点打在 `> 90` 分的题项比例 `> 15%` 的评委，其整卷数据必须自动剔除；若多数待测系统得分已挤入 `80～100` 高分区，BS.1534-3 亦明确警示 MUSHRA 分辨力趋于饱和，应改用小损伤标准 ITU-R BS.1116 或并排 CMOS。

**红线二：代理指标与模型裁判不等同于真人盲听。** [VoiceJudge](https://arxiv.org/html/2612.18832v1) 把中文合成语音按相同文本和参考音配对。在该研究的内部自然度听测中，跨系统的一致率高于同系统。若上线时只给一个合成器的多个候选排序，应单列同系统内与听者一致的比例，并保留独立听测集。

- **UTMOS 天花板压缩**：当语音合成质量逼近真人（MOS $> 4.1$）时，UTMOS 倾向奖励过度平滑、语调平淡的合成声音，反而惩罚带有自然气声、笑声或强韵律起伏的真人参考（`E15-15` 将展示前 4 名高质量系统的 UTMOS 秩相关性可反转为 `-1.0`）。
- **VGGish-FAD 高频失聪与小样本正偏**：传统 FAD 依赖 16 kHz 单声道 VGGish 编码器，对 8 kHz 以上高频（齿音、镲片空气感）完全盲区；且样本数 $N$ 偏小时存在显著正偏（须改用 `fadtk` 的 CLAP/EnCodec 特征与 $\mathrm{FAD}_\infty$ 外推）。
- **`SIM-o` 与 `SIM-r` 不可混用**：将生成语音与经过自身编解码器重合成的提示音比较（`SIM-r`），会把编解码器的失真染色误算成“说话人相似”，导致高失真编解码器反而击败高保真编解码器（详见 §15.3.3 与 `E15-06`）。
- **音频模型裁判的可靠性**。DEAF（`2603.18048`）用冲突刺激检验模型是否偏向文字，AudioJudge（`2507.12705`）观察到位置偏差。ParaPairAudioBench（`2606.24648`）用 5,175 对音频评估副语言辨别能力，LALM-as-a-Judge（`2602.04796`）考察多轮对话的安全评判。教学模拟 `E15-07` 得到的文本劫持率为 84.0%，互换顺序后判决翻转率为 52.0%。实际评测需交换播放顺序，并对照人工判断。

**红线三：严格区分 `streaming`、`strictly causal` 与实测实时**。许多模型宣称支持“流式推理”，实际却在编码器或声码器里藏了数帧甚至数百毫秒的**未来前瞻（Lookahead）**，属于分块流式而非严格因果（前瞻帧数为 0）。更隐蔽的口径陷阱发生在实时率（Real-Time Factor，RTF）的分母选择上。

设流式滑窗处理的感受野窗长为 $D_{\mathrm{win}}$、每次前进的新增音频帧移时长为 $D_{\mathrm{hop}}$（沿用附录 A 式 `(21-5)` 与第 14 章的流式时延符号，避免与熵 $H$ 或排队等待时间 $W$ 混淆）、单次前向耗时为 $T_{\mathrm{compute}}$，则按**新增音频帧移时长**归一化的真实实时率应为：

$$
\mathrm{RTF}_{\mathrm{hop}} = \frac{T_{\mathrm{compute}}}{D_{\mathrm{hop}}}, \qquad
\mathrm{RTFx}_{\mathrm{hop}} = \frac{1}{\mathrm{RTF}_{\mathrm{hop}}}
\tag{15-1}
$$

若误将窗长 $D_{\mathrm{win}}$ 当作分母，计算出的虚假实时率 $\mathrm{RTF}_{\mathrm{win}} = T_{\mathrm{compute}} / D_{\mathrm{win}}$ 会被人为缩小 $D_{\mathrm{win}} / D_{\mathrm{hop}}$ 倍。在实验 `E15-09` 中，一段帧移 $D_{\mathrm{hop}} = 80\ \mathrm{ms}$、窗长 $D_{\mathrm{win}} = 320\ \mathrm{ms}$、前瞻 2 帧的非严格因果模型（算法延迟 $240\ \mathrm{ms}$）在 6 路并发下有效耗时升至 $91.0\ \mathrm{ms}$。

此时该模型真实 $\mathrm{RTF}_{\mathrm{hop}} = \mathbf{1.1375} > 1$（必然发生播放卡顿），但按窗长误算的 $\mathrm{RTF}_{\mathrm{win}}$ 仅为 `0.2844`，造成极具欺骗性的“虚假达标”。相比之下，Meta **T-Mimi**（`arXiv:2601.20094`）在手机端解码 80 ms 严格因果块仅耗 4.4 ms，真实 $\mathrm{RTF}_{\mathrm{hop}} = \mathbf{0.055}$，这才是站得住脚的实测实时。

从排队论看，分块流式模型的算法成帧延迟由当前块采集加前瞻构成：$L_{\mathrm{algo}} = D_{\mathrm{hop}}(1 + L_{\mathrm{la}})$，例如 $D_{\mathrm{hop}} = 80\ \mathrm{ms}$、$L_{\mathrm{la}} = 2$ 时即达 `240 ms`。

当 $T_{\mathrm{compute}} > D_{\mathrm{hop}}$ 时，每步净欠算力 $T_{\mathrm{compute}} - D_{\mathrm{hop}}$，单位实时时间内的队列积压增速为 $(\mathrm{RTF}_{\mathrm{hop}} - 1)$。代入 $91.0\ \mathrm{ms}$ 与 $80\ \mathrm{ms}$，每秒净增积压 $(91.0 - 80.0)/0.080 = \mathbf{+137.5\ \mathrm{ms/s}}$（每分钟滞后达 `8.25 s`），必然播放断流。

**红线四：伪影探针强制放行**。语音增强、量化和低码率编解码还要检查情感等副语言线索。Geng 等人（`arXiv:2609.26823v2`）以 FP16 为基线，Qwen2-Audio 精选 6 位配置的 FLEURS 翻译分差为 `-0.13 chrF`，95% 区间 `[-0.41, 0.10]` 包含零。RAVDESS 情感识别从 `70.12%` 降至 `66.41%`，相差 **`-3.71 pp`**，按说话人计算的 95% 区间为 `[-6.05, -1.37]` 个百分点，双侧符号翻转检验 $p=0.0148$。7 位配置的两项差值分别为 `-0.05 chrF` 和 `-1.17 pp`，后者的 95% 区间 `[-2.73, 0.20]` 包含零。

> **🎧 用耳朵验证红线四（跨章直连第 14 章探针音频）**：为何“转写 WER 没变”不等于“声音没坏”？直接点听第 14 章的两组反例——[声码器全 INT4 金属蜂鸣](../codes/chapters/ch13/audio/ch13_vocoder_full_int4_buzz.wav)（对照 [FP32 参考](../codes/chapters/ch13/audio/ch13_ref_fp32_speech.wav)）与 [编码器 W4A4 高频擦音糊化](../codes/chapters/ch13/audio/ch13_encoder_w4a4_fricative_degraded.wav)（对照 [W4A8 安全档](../codes/chapters/ch13/audio/ch13_encoder_w4a8_fricative_clean.wav)），几秒钟就能建立不可替代的听觉直觉。

T-Mimi 报告（`arXiv:2601.20094`，口径核验见 [`source-authority.md`](../docs/source-authority.md)）中，收敛后的全精度和混合精度 PESQ 分别为 3.21 和 3.16。训练 50k 步时，8 位和 4 位结果为 2.74 和 2.32。位宽效应应在同一训练阶段比较。声调语言还需核对基频轨迹（`arXiv:2604.07467`）、高频擦音和副语言线索。

---

<a name="sec-15-3"></a>

## 15.3 客观指标数学内核、WER 归一化陷阱与相似度失真剖析

<a name="sec-15-3-1"></a>

### 15.3.1 最小编辑距离 WER / CER / MER 与多说话人 cpWER

衡量机器转写与人工真值有多接近，不能只做逐位字符比对——只要机器漏掉开头一个词，后面整句就会错位成全错。最小编辑距离（Levenshtein Distance）把序列比对转化为寻找最少修改步数的动态规划路径，将一切差异精确拆解为替换、删除与插入三类原子错误，再除以参考序列长度得到可跨句比较的错误率。

**极小手算算例与 $4 \times 4$ 动态规划填格表**。先取一句极短的 3 词对照——参考 `["we", "train", "fast"]` 对假设 `["we", "serve", "fast"]`，亲手把 $4 \times 4$ 编辑距离表填一遍（每个格子只看左、上、左上三格取最小）：

| $D(i, j)$ | 空 $\varnothing$ | `we` | `serve` | `fast` |
|---|---:|---:|---:|---:|
| **空 $\varnothing$** | **0** | 1 | 2 | 3 |
| **`we`** | 1 | **0**（↘匹配） | 1 | 2 |
| **`train`** | 2 | 1 | **1**（↘替换） | 2 |
| **`fast`** | 3 | 2 | 2 | **1**（↘匹配） |

沿着加粗对角路径回溯，仅在 `(train → serve)` 处花去 1 步替换。再扩展到包含全部三类编辑操作的 6 词对照例：

- 参考序列 $R$：`["turn", "on", "living", "room", "warm", "lights"]`（长度 $N = 6$）；
- 假设序列 $H$：`["turn", "off", "living", "warm", "white", "lights"]`（长度 $M = 6$）。

逐段对齐可见：`"turn"`、`"living"`、`"warm"`、`"lights"` 共 4 词精确匹配（$N_C = 4$）；`"on"` 误识为 `"off"` 计 1 次替换（$N_S = 1$）；`"room"` 被漏识计 1 次删除（$N_D = 1$）；`"white"` 为多识词计 1 次插入（$N_I = 1$）。总编辑步数为 $1 + 1 + 1 = 3$，从而词错率：

$$
\mathrm{WER} = \frac{N_S + N_D + N_I}{N} = \frac{1 + 1 + 1}{6} = 0.5000 \quad (50.00\%)
\tag{15-2}
$$

**一般递推方程与多说话人扩展**：遵循全书全局符号规范 `N6`（以 $N_D$ 表示删除数，与第 3 章判别器 $\mathcal{D}_\phi$ 严格区分），记参考 token 序列 $R = (r_1, \dots, r_N)$、假设 token 序列 $H = (h_1, \dots, h_M)$。定义前缀最小编辑代价表 $D(i, j)$ 表示将前 $i$ 个参考 token 改写为前 $j$ 个假设 token 所需的最少操作次数。初始化边界条件 $D(i, 0) = i$（连续 $i$ 次删除）与 $D(0, j) = j$（连续 $j$ 次插入），对任意 $1 \le i \le N$、$1 \le j \le M$ 递推：

$$
D(i, j) = \min\!\Big\{
D(i-1, j-1) + \mathbb{I}[r_i \neq h_j],\;
D(i-1, j) + 1,\;
D(i, j-1) + 1
\Big\}
\tag{15-3}
$$

从终点 $(N, M)$ 沿取到最小值的转移分支回溯至 $(0, 0)$，分别统计对角匹配步数 $N_C$、对角失配替换步数 $N_S$、纵向删除步数 $N_D$ 与横向插入步数 $N_I$。由于参考序列的每一个 token 要么被匹配、要么被替换、要么被删除，而假设序列的每一个 token 要么匹配、要么替换、要么属于插入，必然满足两条严格守恒律：

$$
N_C + N_S + N_D = N, \qquad
N_C + N_S + N_I = M, \qquad
\mathrm{WER} = \frac{N_S + N_D + N_I}{N_C + N_S + N_D}
\tag{15-4}
$$

由式 `(15-4)` 两端同时减 1 可得 $\mathrm{WER} - 1 = \frac{N_S + N_D + N_I - (N_C + N_S + N_D)}{N} = \frac{N_I - N_C}{N}$。这给出一条简明代数判据：$\mathrm{WER} > 100\%$ 当且仅当 $N_I > N_C$；仅凭替换与删除永远无法令 WER 超过 `100%`，只有过量插入才能突破上限。此外，动态规划虽保证总编辑距离 $D(N, M)$ 唯一，但同代价回溯路径未必唯一，可能令 $N_S$ 与 $N_D + N_I$ 之间出现小幅分配差异，评测脚本须固定确定的平局回溯优先级以保证分项可复现。

将 token 粒度替换为单个字符即可得到**字错率（CER）**，它是汉语、日语、泰语等无空格分词文字的必选口径。例如在 `E15-01` 中，参考 `"今天天气非常好"` 与假设 `"今天气非常的好"` 共有 $N = 7$ 字，漏 `"天"`、插 `"的"`，精确 $\mathrm{CER} = 2/7 = 0.2857$。

针对中英混读（Code-Switching）语音，则采用**混合错误率（MER）**：汉字逐字切分、英文与数字串按词切分，防止一个 7 字母英文词的替换被 CER 放大成 6 次字符惩罚，同时防止整段中文在空格分词 WER 下被黏成单个巨型 token。

在多说话人会议转写中，由于聚类得到的说话人编号（`spk_0`, `spk_1`）与真实人名（`spk_A`, `spk_B`）不存在固定对应，直接逐轨算 WER 会因标签互换而崩溃。标准会议工具包 **MeetEval** 定义了**拼接最小置换词错率（cpWER）**：先将每位说话人的所有语段按时间顺序拼接为单条序列 $R_s$ 与 $H_s$（不足 $K$ 人的通道补空串），再遍历全部 $K!$ 种一一映射 $\pi \in \mathfrak{S}_K$ 寻优：

$$
\mathrm{cpWER} = \frac{\min_{\pi \in \mathfrak{S}_K} \sum_{s=1}^{K} \mathrm{Edit}\!\left(R_s,\, H_{\pi(s)}\right)}{\sum_{s=1}^{K} |R_s|}
\tag{15-5}
$$

工程求解式 `(15-5)` 并不需要穷举全部 $K!$ 种置换。以 $C_{s,r} = \mathrm{Edit}(R_s, H_r)$ 构造 $K \times K$ 二分图代价矩阵后，最优一一匹配属于线性指派问题，可用**匈牙利算法（Kuhn–Munkres）**在多项式时间 $O(K^3)$ 内精确求全局最优：当 $K = 15$ 时仅需 $15^3 = \mathbf{3{,}375}$ 次量级运算，远小于 $15! \approx 1.3 \times 10^{12}$。

与之相对的是 **ORC-WER（最优参考组合词错率）**：`cpWER` 强制整场会议共享同一说话人映射以惩罚跨句标签漂移，而 `ORC-WER` 允许逐条参考语段自由归入任意输出通道，用于在无说话人日志或通道数未知时单独评估转写内容。

**退化极限与数值自检**：第一，当模型在静音或强噪声段陷入重复幻觉（例如参考仅 2 词 `"hello world"`，假设在其后重复 4 遍 `"thank you"`），此时 $N_I = 8$、$N = 2$，得 $\mathrm{WER} = 4.00$（即 **400%**，`E15-01` 验证），说明 WER 上界无封顶，单条极端幻觉句即可拉爆整个语料库的微平均 WER；第二，在 `E15-04` 的 3 人 25 词会议样本中，仅因两位说话人标签互换且有 1 词替换，朴素未置换 WER 飙升至 **`72.00%`**，而按式 `(15-5)` 求得的 `cpWER` 精确回落至 **`4.00%`**（$1/25$）。

**ASR 统计显著性检验：配对自助法（$B = 10{,}000$）与 MAPSSWE**。当两套识别系统在同一测试集上的微平均 WER 仅相差 `0.2～0.4 pp` 时，既不能凭点估计直接宣称刷榜胜出，也不能对逐句 WER 做未加权配对 $t$ 检验——因为长短句词数不等且同一说话人的多条语段高度相关。工程标准做法是 **Bisani & Ney 配对自助重采样**（ICASSP 2004，`doi:10.1109/ICASSP.2004.1326009`）：以句子（或说话人分块以保留人内相关性）为单位有放回重抽 $M$ 条样本共 $B = 10{,}000$ 轮，在每轮重算**词数加权微平均差** $\Delta\mathrm{WER}^{(b)} = \bigl[\sum_{m=1}^{M}(e_{A,i_m^{(b)}} - e_{B,i_m^{(b)}})\bigr] / \sum_{m=1}^{M} N_{i_m^{(b)}}$，取 $2.5\%$ 与 $97.5\%$ 分位数构造 $95\%$ 置信区间，并以改进概率 $\mathrm{POI} = B^{-1}\sum_{b=1}^{B}\mathbb{I}[\Delta\mathrm{WER}^{(b)} < 0]$ 判定稳健性。

在此基础上，还可配合 NIST `sclite` 内置的 **MAPSSWE**（匹配对句段词错检验，Gillick & Cox，ICASSP 1989，`doi:10.1109/ICASSP.1989.266481`），在两系统共同对齐正确的词边界处切分出近似独立句段，检验配对句段错词差均值是否显著偏离零。

**本节失效边界**：单报语料级微平均 WER 会被极端静音循环插入与单边文本归一化偏差同时掩盖；工程评测应按语种固定选用 WER/CER/MER，多说话人会议固定改用 `cpWER`，并同步披露 $N_S / N_D / N_I$ 分项与中位数。

<a name="sec-15-3-2"></a>

### 15.3.2 Whisper 文本归一化器的五大实证陷阱与 5 句原文对照

Hugging Face Open ASR Leaderboard 默认在计算 WER 前先经过 OpenAI Whisper 英文文本归一化器，统一大小写、标点、英美拼写与数字表达。这一工具虽有助于剥离纯格式差异，却在工程评审中频繁诱发**五大陷阱**：

1. **逆文本归一化（ITN）数字与货币掩盖**：将 `"$500"` 改写为 `"500 dollars"` 或把 `"twenty twenty six"` 改写为 `"2026"`，能把跨格式 WER 凭空压低数个百分点；但在金融转账、医疗剂量或电话号码业务中，ITN 格式化错误恰恰是用户最敏感的线上故障。
2. **标点、连字符与缩略词失明**：剥离逗号、句号、连字符与展开缩略词（`don't` $\to$ `do not`、`thirty-five` $\to$ `35`）后，可读性、断句边界与下游分句质量在归一化 WER 里完全隐形。
3. **中英混读与全半角符号破坏**：把面向英文设计的空格分词和 ASCII 标点正则直接套用到中英混读句子上，会把整句无空格中文压成一个 token，或遗漏全角标点 `，`/`。` 造成大面积假错。
4. **单边归一化错配**：不慎仅对假设输出做归一化、却忘了以相同规则处理参考真值（或双方脚本版本不同），会令语义完全正确的句子凭空多出数十个百分点的幽灵错词率。
5. **静音循环插入主导微平均**：编解码器型模型在长静音处易反复吐出高频致谢词，单条长插入会严重扭曲语料库级微平均 WER，必须同时检查中位数与 $N_S / N_D / N_I$ 分项。

**先亲眼看看 `E15-02` 的 5 条真实对照句，弄清 WER 为何从 `62.50%` 骤降到 `3.03%` 又暴涨到 `71.88%`**：

| 陷阱类别 | 人工参考原文（Ref） | 模型输出假设（Hyp） | 语义是否真错？ |
|---|---|---|---|
| **1. 货币与年份** | `Please transfer $500 before twenty twenty six.` | `Please transfer five hundred dollars before 2026.` | 否（仅格式不同） |
| **2. 缩略与连字符** | `We don't have thirty-five tickets left!` | `We do not have thirty five tickets left` | 否（仅展开缩写） |
| **3. 英美拼写** | `The colour of the centre was recognised.` | `the color of the center was recognized` | 否（仅拼写地域） |
| **4. 百分号与千分位** | `Growth reached 15% with 1,200 users.` | `growth reached fifteen percent with 1200 users` | 否（仅数字符号） |
| **5. 唯一真实地名误识** | `Book a flight to Boston tomorrow.` | `Book a flight to Austin tomorrow.` | **是（1/33 词真错）** |

![图65 Whisper 文本归一化器五大陷阱与中英混读 MER 偏差实测](../figures/fig65_ch13_wer_normalizer_bias.png)

按“左看 5 句英文四档归一化 → 右看中英混读 CER vs. MER 校准 → 记住双边锁定铁律”三步读 **图 65**：

1. **先看左图 `(a)` 英文归一化四柱（`E15-02`，`↓ WER 越低越真实`）**：上表 5 句里其实只有 `Boston → Austin` 这 **1 处真错**（绿虚线 `1/33 = 3.03%`）。但不做归一化直接逐词比对会算出 **`62.50%`**，仅做小写去标点仍高达 **`44.12%`**；双边同步运行 Whisper 规则精准还原出 **`3.03%`**；而一旦粗心只归一化假设句、漏掉参考句（最右红柱），错配反而炸出 **`71.88%`**（凭空制造 **`+68.85 pp`** 幽灵误差，`E15-02` 未舍入精确差 `68.84 pp`）。
2. **图 65(b) 的混读例句（`E15-03`）**。蓝柱为等价句，红柱把“请打开 Whisper 模型”的 Whisper 换成 WavLM。按空格切分，参考是“请打开、whisper、模型”三个单元，WER 为 1/3（33.33%）。按字符计，CER 为 6/12（50.00%）。汉字按字、英文按词，MER 为 1/6（16.67%）。
3. **工程落地动作**：任何 ASR 报告都须锁定“参考与假设双边同一脚本”，中英混读一律改报 `MER`，并同时披露原始与归一化两套读数。

须区分合成探针与真实语料的量级差异：`E15-02` 在 33 词内密集塞入四类格式分歧以放大机理（`62.50%` 降至 `3.03%`）；在 Earnings22、SPGISpeech 等含大量数字与缩略语的真实英文基准上，开关 Whisper 归一化通常仍会带来 **`2～4 pp`** 的 WER 偏移，足以改写榜单名次。

从算子性质看，合格的归一化器 $\mathcal{N}$ 应满足**幂等性** $\mathcal{N}(\mathcal{N}(x)) = \mathcal{N}(x)$，但它是严格**有损不可逆**的多对一映射：一旦把 `"$500"` 折算为 `"500 dollars"` 或抹除大小写与标点，下游 ITN 格式错误与命名实体（NER）边界便无法从归一化文本中逆向复原。

<a name="sec-15-3-3"></a>

### 15.3.3 `SIM-o` 与 `SIM-r` 的超球面染色偏置与排名反转

评测零样本语音克隆时，说话人验证编码器（如 WavLM-Large TDNN）把语音映为单位超球面上的向量，用余弦相似度度量音色接近程度。初学者不妨在脑海里画两根互相垂直的箭头：**正北（$\mathbf{u}_s$）代表真实说话人音色，正东（$\mathbf{c}$）代表编解码器自带的“电子味”染色失真**。如果把提示音也送进待测编解码器过一遍再算相似度（即 `SIM-r`），原本只朝正北的提示音箭头也被强行向东掰弯；于是两段音频即使真实音色（正北分量）已经掉了一大半，仅靠共同朝东的电子味染色，点积反而刷出高分！

**三维正交子空间手算算例**。设单位超球面中存在三个相互正交的单位方向：真实说话人方向 $\mathbf{u}_s$、待合成新句子内容/韵律方向 $\mathbf{v}_1$、以及编解码器特有的频谱染色方向 $\mathbf{c}$。原始提示音嵌入 $\mathbf{e}_{\mathrm{ref}} = \mathbf{u}_s$；经编解码器重合成的提示音与生成的目标句嵌入分别建模为：

$$
\mathbf{e}_{\mathrm{resyn}} = \frac{\alpha \mathbf{u}_s + \beta_{\mathrm{col}} \mathbf{c}}{\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}}, \qquad
\mathbf{e}_{\mathrm{gen}} = \frac{\gamma \mathbf{u}_s + \eta \mathbf{v}_1 + \beta_{\mathrm{col}} \mathbf{c}}{\sqrt{\gamma^2 + \eta^2 + \beta_{\mathrm{col}}^2}}
\tag{15-6}
$$

其中 $\alpha, \gamma > 0$ 为重合成与生成语音保留的说话人权重，$\eta > 0$ 为文本内容差异权重，$\beta_{\mathrm{col}} \ge 0$ 为编解码器染色强度，采用显式下标以区别于偏好优化逆温度 $\beta_{\mathrm{DPO}}$ 与 §15.7.1 实力参数 $\beta_i$。比较两款编解码器：高保真编解码器 A 取 $\alpha = 0.96, \gamma = 0.80, \eta = 0.55, \beta_{\mathrm{col}} = 0.08$；强染色有损编解码器 B 取 $\alpha = 0.70, \gamma = 0.65, \eta = 0.50, \beta_{\mathrm{col}} = 0.72$。

先算对原始真值提示音的 `SIM-o`：对 A 有 $0.80 / \sqrt{0.80^2 + 0.55^2 + 0.08^2} = 0.80 / 0.9741 \approx \mathbf{0.8213}$；对 B 有 $0.65 / \sqrt{0.65^2 + 0.50^2 + 0.72^2} = 0.65 / 1.0913 \approx \mathbf{0.5956}$。可见 A 的真实音色保真度大幅领先 B 达 `0.226`。

再算对重合成提示音的 `SIM-r`：分子出现交叉项 $\alpha\gamma + \beta_{\mathrm{col}}^2$。对 A 有 $(0.96 \times 0.80 + 0.0064) / (0.9633 \times 0.9741) = 0.7744 / 0.9384 \approx \mathbf{0.8252}$；而对 B 有 $(0.70 \times 0.65 + 0.5184) / (1.0042 \times 1.0913) = 0.9734 / 1.0959 \approx \mathbf{0.8883}$。原本落后一大截的有损编解码器 B，在 `SIM-r` 上反超高质量编解码器 A 达 `+0.063`。

**闭式偏置推导**：直接取式 `(15-6)` 与 $\mathbf{e}_{\mathrm{ref}}$、$\mathbf{e}_{\mathrm{resyn}}$ 的内积，利用 $\mathbf{u}_s \perp \mathbf{v}_1 \perp \mathbf{c}$，得到 `SIM-o`、`SIM-r` 及其系统性膨胀偏置 $\Delta_{\mathrm{SIM}}$ 的闭式表达：

$$
\begin{aligned}
\mathrm{SIM\text{-}o} &= \mathbf{e}_{\mathrm{gen}}^\top \mathbf{e}_{\mathrm{ref}} = \frac{\gamma}{\sqrt{\gamma^2 + \eta^2 + \beta_{\mathrm{col}}^2}}, \\
\mathrm{SIM\text{-}r} &= \mathbf{e}_{\mathrm{gen}}^\top \mathbf{e}_{\mathrm{resyn}} = \frac{\alpha\gamma + \beta_{\mathrm{col}}^2}{\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}\,\sqrt{\gamma^2 + \eta^2 + \beta_{\mathrm{col}}^2}}, \\
\Delta_{\mathrm{SIM}} &= \mathrm{SIM\text{-}r} - \mathrm{SIM\text{-}o} = \frac{\beta_{\mathrm{col}}^2 - \gamma\!\left(\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2} - \alpha\right)}{\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}\,\sqrt{\gamma^2 + \eta^2 + \beta_{\mathrm{col}}^2}}
\end{aligned}
\tag{15-7}
$$

**退化极限与数值自检**：第一，当编解码器完全透明无染色（$\beta_{\mathrm{col}} \to 0$）时，$\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2} \to \alpha$，式 `(15-7)` 分子两项同时归零，得到 $\Delta_{\mathrm{SIM}} = 0$，`SIM-r` 精确退化为 `SIM-o`。

第二，对分子第二项做有理化，化为 $\sqrt{\alpha^2+\beta_{\mathrm{col}}^2} - \alpha = \frac{\beta_{\mathrm{col}}^2}{\sqrt{\alpha^2+\beta_{\mathrm{col}}^2}+\alpha}$，代回式 `(15-7)` 分子整理可得 $\beta_{\mathrm{col}}^2 \left(1 - \frac{\gamma}{\sqrt{\alpha^2+\beta_{\mathrm{col}}^2}+\alpha}\right)$。

只要满足自然能量界 $\gamma < \alpha + \sqrt{\alpha^2+\beta_{\mathrm{col}}^2}$，括号项恒正，从而证明只要存在非零染色（$\beta_{\mathrm{col}} > 0$），`SIM-r` 必然系统性高于 `SIM-o`。

第三，考虑灾难性退化极限：目标音色完全丧失（$\alpha, \gamma \to 0$），但编解码器仍保留非零染色（$\beta_{\mathrm{col}} > 0$）。此时式 `(15-7)` 给出 $\mathrm{SIM\text{-}o} \to 0$，但 $\mathrm{SIM\text{-}r} \to \frac{\beta_{\mathrm{col}}}{\sqrt{\eta^2 + \beta_{\mathrm{col}}^2}}$；例如取 $\beta_{\mathrm{col}} = 0.68, \eta = 0.55$ 时，`SIM-o` 归零而 `SIM-r` 仍高达 **`0.778`（`> 0.7`）**，把毫无目标音色的音频误判为高相似。

在 64 维超球面含噪实验 `E15-06`（120 句）中，脚本采用独立参数组：A 取 $\alpha = 0.95, \gamma = 0.78, \eta = 0.60, \beta_{\mathrm{col}} = 0.10$，B 取 $\alpha = 0.72, \gamma = 0.66, \eta = 0.55, \beta_{\mathrm{col}} = 0.68$。

该组参数下 B 的理论偏置为 `+0.2617`（区别于上文手算例的 `+0.2927`），实测 A 得 `SIM-o = 0.7867`、`SIM-r = 0.7911`，B 得 `SIM-o = 0.6019`、`SIM-r = 0.8609`，精准复现排名反转。跨模型对比**应当只采纳 `SIM-o`**，`SIM-r` 仅限同编解码器内部消融。



![图66 音频评测三大红线：跨面板 MOS 漂移、UTMOS 天花板压缩与 SIM-o/SIM-r 染色反转](../figures/fig66_ch13_proxy_vs_human_mos.png)

严格按从左到右 `(a) → (b) → (c)` 三步读 **图 66**，把主观与代理评测的三大陷阱一次钉牢：

1. **先看左图 `(a)` 红线一（跨面板 MOS 漂移 vs. 同面板 CMOS）**：中央竖虚线把两把独立标尺清晰隔开——左侧蓝刻度对应绝对 MOS（1～5），同一段音频在弱锚点面板拿 `3.818`、在强锚点面板骤降至 `2.989`，凭空造出 **`Δ = +0.83 分`** 的假落差；右侧青刻度对应配对 CMOS，以 `CMOS = 0 基线` 起步测得 **`+1.345 ± 0.091`**，彻底消除锚点漂移并大幅收窄置信区间。
2. **中图 (b)** 用七个示意点展示饱和效应。绿线严格递增，这七点的秩相关为 1。标注的 0.67 来自另一项评测。E15-15 使用八个观测值，需另算。
3. **最后看右图 `(c)` 红线二（代理指标 · SIM-o vs. SIM-r 染色排名反转）**：绿色实柱（规范 `SIM-o`）清楚显示高保真编解码器 A（`0.7867`）大胜强染色编解码器 B（`0.6019`）；但切换到红斜纹柱（`SIM-r`）后，B 借共同染色项 `+0.26` 暴涨至 **`0.8609`** 反超 A（`0.7911`），造成排名彻底反转。

> **跨语种时再换一次参照。** [跨语种音色保持评测](https://arxiv.org/html/2612.14337v2) 在中英双语 EMIME 上比较了同一对输出。源语言与目标语言不同，参照音的选择可能改变排序。先固定两条候选和评价器，再换同一说话人的参照语言。分别报告与听者偏好、与目标语参照评分一致的配对比例。后者是代理结果。

<a name="sec-15-3-4"></a>

### 15.3.4 全栈客观评测指标速查总览（附初学者体感刻度尺）

除上述编辑距离与说话人相似度外，音频与全模态评测体系还涵盖信号级、无参考感知、分布生成与全双工交互四大指标族。下表补充了初学者最需要的**体感刻度尺**（完整概率分布推导见 §15.7 与附录 C §23.3）：

| 指标族 | 核心代表指标与方向 | 初学者体感刻度尺 | 适用场景与主要局限 |
|---|---|---|---|
| **全参考信号级** | **SI-SDR**（$\uparrow$）、**PESQ-WB**（$\uparrow$）、**STOI**（$\uparrow$）、**ViSQOL v3**（$\uparrow$）、**MCD**（$\downarrow$） | `PESQ` 满 4.64 / `3.2` 广播清 / `2.3` 电话损；`STOI` `>0.90` 可懂；`SI-SDR` `>20 dB` 透明 / `<10 dB` 刺耳 | 编解码重构、降噪与分离；不直接适用于生成式 TTS（相位重采样），PESQ 限 16 kHz |
| **无参考感知打分** | **UTMOS/v2**、**DNSMOS P.835**、**NISQA**、**SCOREQ**、**Audiobox-Aesthetics**（均 $\uparrow$） | `UTMOS` `>4.1` 进入高分警戒压缩区；`Audiobox` CE/CU/PC/PQ 为 `1～10` 分（`>7.5` 偏优） | 合成语音、音效与音乐自动初筛；高保真区须配真人盲听防过平滑刷分 |
| **分布与同步指标** | **`fadtk` $\mathrm{FAD}_\infty$**（$\downarrow$）、**KLD**（$\downarrow$）、**CLAP**（$\uparrow$）、**TTSDS2**（$\uparrow$）、**DeSync**（$\downarrow$） | `DeSync` `<0.4 s` 音画紧锁；`TTSDS2` 跨五轴均 $\rho=0.67$ 稳健；$\mathrm{FAD}_\infty$ 须检查外推区间 | 音频/音乐生成逼真度、图文匹配与音画同步；CLAP 缺乏事件顺序感知 |
| **全双工与智能体** | **TOR / FIR / JSD**（$\downarrow$）、**止语延迟**（$\downarrow$）、**TS / PF**（$\uparrow$）、**$\mathrm{pass}^k$**（$\uparrow$） | 固定成功率 0.8 时，四次独立试验均成功的概率为 0.4096；须同时看 p50 与 p95/p99 尾延迟 | 实时对话与工具调用语音智能体；区分完整试验与通话内的轮次 |

[原始 $\tau$-bench 定义](https://arxiv.org/html/2406.12045v1)要求同一任务完整执行 $k$ 次，只有全部成功才记为通过。先看一个任务。若每次通话的成功概率固定为 $p$，且各次试验独立同分布，则把 $k$ 个概率相乘可得

$$
\mathrm{pass}^k = p^k
\tag{15-8}
$$

对 $N$ 个等权任务，记各自成功概率为 $p_i$。先按任务乘方，再取平均，得到 $\mathrm{pass}^k=N^{-1}\sum_{i=1}^N p_i^k$。若两个任务的成功概率分别为 $1$ 和 $0$，则 $\mathrm{pass}^4=1/2$。若先平均再乘方，会得到 $1/16$。仅凭榜单均值无法确定重复通过率。`E15-08` 采用假设的固定概率。

---

<a name="sec-15-4"></a>

## 15.4 从拆解 1 张榜到七赛道前沿锚点（2026-12 快照）

动态榜单与商业 API 定价每季度都会刷新，把十几张易过期的长榜单直接塞满正文只会让初学者精力耗尽。本节反其道而行之，采用**“先拿 1 张卡记牢 Top-10 → 再手把手解剖 1 张 Open ASR 榜 → 最后用紧致前沿表总览六大赛道”**的由点及面学法。全部 88 项基准全谱、完整七大明细表与季度更新记录统一归档于参考手册 [**`HB-06`（基准、勘误与许可总账）**](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)、快照 [`2026-12.json`](../reports/snapshots/2026-12.json) 与来源核对指南 [`benchmark-sources.md`](../docs/benchmark-sources.md)。

> **初学者 Top-10 核心基准与 2026-12 商用标杆速记卡（先把这 10 个锚点刻在脑中）**
>
> | 赛道 | 首选必跑基准（防饱和） | 开源商用标杆（Apache-2.0 / CC-BY） | 闭源参考上限 | 第一避坑提示 |
> |---|---|---|---|---|
> | **ASR 识别** | Open ASR（9 集含 `URGENT24`） | `Qwen3-ASR-1.7B` / `Parakeet-TDT v2/v3` / `Cohere Transcribe 2` | `Voxtral Transcribe 3` | 经典八集、6 月七集与 12 月九集分开比较 |
> | **零样本 TTS** | `Seed-TTS-Eval` + `CV3-Eval` + `TTSDS2` | `Qwen3-TTS-12Hz-1.7B` / `CosyVoice 3` | `MiniMax-Speech` | 避开 Emilia-NC 权重；只认 `SIM-o` |
> | **神经 Codec** | `LibriSpeech` + `MUSHRA` | `MOSS-Audio-Tokenizer` / `Qwen-TTS-12Hz` / `Mimi` | — | 锁定同码率与严格因果延迟 |
> | **音频理解** | `MMAU-Pro` + `MMAR` + `HalluAudio` | `Qwen3-Omni-30B-A3B` / `Fun-Audio-Chat` | `Qwen3.5-Omni-Plus` / `Gemini 3.1 Pro` | 必跑纯文本消融防 TTS 污染 |
> | **全双工 / Agent** | `Full-Duplex-Bench v3` + $\tau^3$-Voice | `MiniCPM-o 4.5` / `Moshi` / `vLLM-Omni` | `gpt-live-1.1` / `gemini-4-live` | 必测 $\mathrm{pass}^4$ 与 JSON 合法率 |

<a name="sec-15-4-1"></a>

### 15.4.1 榜单取证示范（矩阵 1）：手把手拆解 Open ASR 经典 8 集 vs. 2026 `URGENT24`

经典八集（`arXiv:2510.06961`）包括 AMI、Earnings22、GigaSpeech、LibriSpeech 的 clean 与 other、SPGISpeech、TED-LIUM v3 和 VoxPopuli。新版替换了部分集合，引入 URGENT24 与 Voice Arena Monsoon。

榜单于 [2026 年 5 月 20 日](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard/blob/main/init.py)移除 TED-LIUM v3。[Qwen3-ASR-1.7B-hf 模型卡](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf)中 6 月 26 日的 `5.59%` 是七集均值，不纳入经典八集或新版九集排名。12 月用于测速的七个公开集与 6 月的七集也不同。

[Open ASR v1.18.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) 的 WER 均值覆盖九个集合，其中两个不公开。单卡 H200 的 RTFx 只合并七个公开集计速。[IBM 表 6](https://arxiv.org/html/2609.20104v1) 另用单卡 H100、批量 128、贪心解码和第一阶段检查点。两条 Granite 速度记录的差异不能单独归因于硬件。

| 模型名称（参数） | 经典 8 集 $\downarrow$ | 2026 9 集 $\downarrow$ | `URGENT24` $\downarrow$ | RTFx $\uparrow$ | 许可与前沿定位 |
|---|---:|---:|---:|---:|---|
| **Cohere Transcribe 2**（2.0B / Nano） | N/A | **4.97** / 5.77 | **6.77** / 9.82 | H200 8,718 / **20,472** | Apache-2.0；2026 抗噪前沿 |
| **IBM Granite 5.0 TurboCTC**（470M） | N/A | 7.41（EN-v1） | 11.79 | H100 13,715 / H200 21,435 | Apache-2.0（`2609.20104`）；超快非自回归 |
| **Qwen3-ASR-1.7B**（AuT+LLM） | N/A | 6.15 | 9.93 | H200 836 | Apache-2.0；30 语 + 22 方言 |
| **NVIDIA Canary-Qwen-2.5B** | 5.63 | N/A | N/A | A100 418.28 | **CC-BY-4.0**；8 集高精度标杆 |
| **NVIDIA Parakeet-TDT-0.6B**（v2 / v3） | 6.05 / 6.32 | N/A / 6.95 | N/A / 11.50 | A100 v2 3,386.02、v3 3,332.74 / H200 v3 14,320 | **CC-BY-4.0**；高吞吐速度标杆 |
| **OpenAI Whisper-large-v3**（基线） | 7.44 | 8.24 | 13.73 | A100 145.51 / H200 471 | MIT；99 语种经典参照基线 |

**分四步核对这张表**：

1. **先看基线**。Whisper-large-v3 的平均 WER 从 `7.44%` 变到 `8.24%`，相差 0.80 个百分点。URGENT24 上的 `13.73%` 只是其中一项。其他集合也有调整，仅靠均值差无法分离噪声的影响。
2. **盯紧 `N/A` 防臆测**：表中 `N/A` 表示这里没有同口径测量值，必须回看同列可比基线，例如同在 9 集下对比 `Cohere 4.97%`、`Qwen3-ASR 6.15%` 与 `Whisper-v3 8.24%`。
3. **比较有成对观测的系统**。[经典八集实验](https://arxiv.org/html/2510.06961v1)使用 A100，显存允许时批量为 64。在图 67(a) 的六款模型中，Canary 的 WER 最低，Parakeet v2 的吞吐最高。这里缺少 Qwen3-ASR 同口径的两项数据。`836×` 只覆盖 12 月版的七个公开集。
4. **补看中文独立同口径分集**：中文转写不能套英文 Open ASR，须查 `Qwen3-ASR` 表 3——AISHELL-2 `2.71%`、SpeechIO `2.88%` 全面领先 `Whisper-v3`（`5.06% / 7.56%`）——以及中文 4 集标杆 **`FireRedASR2S`**（均 CER `2.89%`，`2603.10420`；详表见 [`HB-06 §2.3`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)）。

<a name="sec-15-4-2"></a>

### 15.4.2 矩阵 2：零样本 TTS 与前沿表现力锚点

下表基于 **Seed-TTS-Eval**（`2406.02430`）给出 5 列核心锚点：EN 采 `Whisper-large-v3`、ZH/Hard 采 `Paraformer-zh`、音色一律采原始提示 **`SIM-o`**（完整多语细表归 [`HB-06 §2.3`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)）：

| 模型名称（规模） | 核心路线 | EN（WER $\downarrow$ / SIM-o $\uparrow$） | ZH（CER $\downarrow$ / SIM-o $\uparrow$） | `test-hard` $\downarrow$ 与许可边界 |
|---|---|---:|---:|---|
| **Human（真值参考）** | 真实人声 | `2.14` / `0.734` | `1.26` / `0.755` | N/A；人类朗读含自然口误 |
| **Seed-TTS / MiniMax-Speech** | 闭源参照 | `2.25/0.762` · `1.65/0.692` | `1.12/0.796` · `0.83/0.783` | `7.59` / N/A。中文列沿用 [VoxCPM2 表 3](https://arxiv.org/html/2606.06928v1) 的 CER 标法，MiniMax 原表记作 WER |
| **Qwen3-TTS-12Hz-1.7B** | 12.5 Hz 双轨 | **`1.24`** / N/A | `0.77` / N/A | N/A；**Apache-2.0**，[101 ms](https://arxiv.org/html/2601.15621v1) 首包（单并发，97 + 4 ms），并发 3/6 时为 195/333 ms |
| **CosyVoice 3（RL, 1.5B）** | LLM+CFM+DiffRO | `1.45` / `0.695` | **`0.71`** / `0.775` | **`5.66`**；**Apache-2.0**（`2505.17589`） |
| **F5-TTS / Voxtral-4B-TTS** | NAR-CFM / AR+FM | `1.83/0.647` · **`1.23`**/`0.628` | `1.56/0.741` · N/A | `8.67` / N/A；**受 `L05/L03` NC 限制** |

洁净朗读已低于人类真值并趋饱和，验收须加跑四项进阶基准：**`CV3-Eval`**（9+ 语种与方言口音）、**`EmergentTTS-Eval`**（1,645 条情感与复杂句法压力题）、**`InstructTTSEval`**（指令可控）以及 **`TTSDS2`**（五轴分布相关 $\rho = 0.67$）与 **`Meta Audiobox-Aesthetics`**（CE/CU/PC/PQ 4 轴美学打分）。

<a name="sec-15-4-3"></a>

### 15.4.3 矩阵 3：神经音频编解码器重构同口径锚点

在 **LibriSpeech `test-clean`**（2,620 句）上锁死因果性与码率，同口径来源核对见 [`source-authority.md`](../docs/source-authority.md)，第 3 章图 17 比较 17 个配置，代表性结果另见 [`HB-06 §2.3`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)：

| 编解码器（因果帧长） | 帧率 / 码率 | PESQ-WB $\uparrow$ | STOI $\uparrow$ | UTMOS / SIM $\uparrow$ | 许可与适用定位 |
|---|---|---:|---:|---:|---|
| **Ground Truth（真值）** | — / — | `4.64` | `1.00` | `4.09` / `1.00` | [BigCodec 表 I](https://arxiv.org/html/2409.05377v1) 同组原音 MUSHRA 均值 `91.84 ± 1.31` |
| **MOSS-Audio-Tokenizer**（因果 80 ms） | `12.5 Hz` / `2.00 kbps` | **`3.41`** | **`0.96`** | N/A / **`0.95`** | **Apache-2.0**（`2602.10934`） |
| **Qwen-TTS-Tokenizer-12Hz**（因果 80 ms） | `12.5 Hz` / `2.20 kbps` | [3.21](https://arxiv.org/html/2601.15621v1) （自报） | **`0.96`** | **`4.16`** / **`0.95`** | **Apache-2.0** 因果标杆 |
| **Mimi（16 / 8 / 6 层）**（因果 80 ms） | `12.5 Hz` / `2.20 · 1.10 · 0.83 kbps` | `2.88 / 2.25 / 1.99` | `0.94 / 0.91 / 0.89` | `3.87 · 3.56 · 3.43` / `0.87 · 0.73 · —` | **CC-BY-4.0**。8 层取 [Llasa 表 1](https://arxiv.org/html/2502.04128v1)。图 17、67(d) 的 2.26 取 [SAC 表 1](https://aclanthology.org/2026.acl-long.138.pdf#page=6) |
| **DualCodec / X-Codec2**（非因果） | `12.5 / 50 Hz` · `0.93/0.80` | `2.54 / 2.43` | `0.92` | `4.11/N/A` · `4.13/0.82` | X-Codec2 受 `L05` NC 限制 |
| **ZipCodec / FocalCodec-S**（生成式因果） | `6.25 / 50 Hz` · **`0.80`** | N/A（免相位） | N/A | `3.89/0.98` · `3.85/0.97` | dWER `2.83% / 3.68%`；超低码率 |

同表比较应查 [MOSS 表 2](https://arxiv.org/pdf/2602.10934#page=8)。在英文测试上，16 级 MOSS 和 Qwen 的 PESQ-WB 分别为 3.41 与 3.19，差值为 0.22。中文测试对应为 2.96 与 2.62。

这里还有两个容易混淆的量。**Distill-NeuCodec**（`2509.09550`）的 `0.003` 是 42M 版本的编码 RTF，不能当作 635M 版本或完整重建链路的耗时。**TaDiCodec**（`2508.16790`）的 `87.5 bps` 描述文本感知扩散配置的码率。

<a name="sec-15-4-4"></a>

### 15.4.4 矩阵 4：通用音频理解、副语言与声学推理前沿

复核 MMAU 时，记录评分器版本，将覆盖率和已评正确率分列。预测缺键和空字符串对分母的影响不同，见 [HB-06 §1B.1](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md) 的两题示例。

聚焦 **MMAU**（原版与 `v05.15.25` 差 5–6 pp）、**MMAU-Pro**（49 技能）、**MMAR**（四层推理）与 **VoiceBench**（需防 TTS 文本污染），压缩至 6 列。十项细分推理与幻觉基准如 `SAKURA`、`HalluAudio`、`WildSpeech-Bench` 与 `IFEval-Audio` 的全谱详见 [`HB-06 §1B`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)：

| 模型名称（开源与规模） | MMAU $\uparrow$ | MMAU-Pro $\uparrow$ | MMAR $\uparrow$ | VoiceBench $\uparrow$ | 架构与合规要点 |
|---|---:|---:|---:|---:|---|
| **Qwen3.5-Omni-Plus**（闭源 API） | **`82.2`** | N/A | `80.0` | **`93.1`** | 混合注意力 MoE；MMSU `82.8` |
| **Gemini 3.1 Pro**（闭源 API） | `81.1` | **`72.2`** | **`83.7`** | `88.9` | 闭源深度声学推理前沿 |
| **Step-Audio-R1.5**（闭源 32B） | `77.9` | N/A | N/A | N/A | `2604.25719`；MMSU **`79.03`**；Big-Bench Audio **`98.30`** |
| **Fun-Audio-Chat-30B-A3B**（开源 MoE） | **`77.9`** | `59.9` | N/A | `85.6` | **Apache-2.0**（`2512.20156`） |
| **Qwen3-Omni-30B-A3B-Thinking**（开源） | `75.4`（Inst `77.5`） | N/A（Inst `62.9`） | **`66.4`** | **`88.8`**（Inst `85.5`） | **Apache-2.0** 开源标杆（闭源 Flash 报 `77.6 / 89.5`） |
| **Qwen2.5-Omni-7B**（开源基线） | `65.6`（`v05` `71+`） | `52.2` | `56.7` | `74.1` | **Apache-2.0**（3B 为 `L01` NC） |

<a name="sec-15-4-5"></a>

### 15.4.5 矩阵 5：全双工对话与 Voice Agent 工具调用锚点

[Full-Duplex-Bench v3](https://arxiv.org/html/2604.04847v1) 测试多步工具调用。[$\tau^3$-Voice 提交记录](https://github.com/sierra-research/tau2-bench/tree/d92229001ad574251e4696545abcae1e74c3edaf/web/leaderboard/public/submissions)按三个业务域求平均。两套测试的模型版本与级联组件不同，表中分行列出。比较策略得分时还要固定用户模拟器版本。其他协议见 [HB-06 §2.3](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)。

| 实时系统 | FDB-v3 Pass@1 $\uparrow$ | FDB-v3 任务耗时 / 误打断 $\downarrow$ | $\tau^3$-Voice 均分 $\uparrow$ | 测试条件 |
|---|---:|---:|---:|---|
| **GPT-Realtime** | `0.600` | `6.89 s` / `13.5%` | — | 工具参数准确率 `0.680` |
| **Gemini Live 3.1** | `0.540` | `4.25 s` / `19.2%` | — | 接话率 `78.0%` |
| **Whisper + GPT-4o + TTS** | `0.450` | `10.12 s` / `33.0%` | — | 首词 `8.78 s` |
| **Ava Zero** | — | — | `91.0%` | 模拟器 v1.1，英语 |
| **phonic-1.1** | — | — | `89.9%` | 模拟器 v1.1 |
| **gpt-live-1** | — | — | `81.7%` | 模拟器 v1.0 |
| **LiveKit 级联** | — | — | `31.2%` | 模拟器 v1.0，Nova-3 + GPT-4.1 + Aura |

在 [VoiceAgentBench 表 3](https://arxiv.org/html/2510.07978v1) 的单工具任务中，Qwen2.5-Omni 7B 选择工具的得分为 99.75%，填写参数的得分为 1.25%。后者还考查参数内容是否符合真值。跨三类任务的填参均值为 0.51%。要判断选对工具后能否填对参数，还需要同一批查询的联合结果。 [Cekura Bench](https://arxiv.org/html/2612.12131v1) 按来电者说到哪一句来安排干扰，三次通话均须通过结果、模拟工具实参和基础设施检查。

<a name="sec-15-4-6"></a>

### 15.4.6 矩阵 6：三模态音视频、超长音频与多轮口语记忆

下表浓缩 5 列全模态音视频前沿：**Video-MME** 必标 `w/ audio` 或 `w/o sub`，不与 `w/ sub` 混比；完整多集细表见 [`HB-06 §2.3`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)：

| 全模态模型（规模） | WorldSense $\uparrow$ | Daily-Omni $\uparrow$ | Video-MME $\uparrow$（标明模式） | 定位与互补长音频基准 |
|---|---:|---:|---|---|
| **Qwen3.5-Omni-Plus**（闭源） | `62.8` | `84.68` | **`83.7`**（`w/ audio`） | [Daily-Omni](https://lliar-liar.github.io/Daily-Omni/) 按 1,197 题中的 1,175 个有效回答计分，13 题受请求大小限制，9 题被内容过滤 |
| **Gemini 3.1 / 3 Pro**（闭源） | **`65.5`** | `82.79` | **`88.6`**（3 Pro `w/o sub`） | 原生音画理解闭源标杆 |
| **MiniCPM-o 4.5**（开源 9B） | `55.7` | **`80.2`** | [84.7](https://arxiv.org/html/2604.27393v1)（Short, simplex `w/ audio`） | 端侧 9B 级全双工高性价比标杆 |
| **Qwen3-Omni-30B-A3B**（开源） | Think —，Inst `54.0` | `73.60`（Inst `71.85`） | Think 69.7，Inst 70.5（w/o sub） | [表 11](https://arxiv.org/html/2509.17765v1) 中的 54.1 属于 Flash-Instruct |
| **LongCat-Flash-Omni**（560B/27B） | **`60.89`** | N/A | `78.2`（`w/ audio`） | OmniBench `61.38` 开源前沿 |

**按时长和任务选基准。** [AudioMarathon](https://arxiv.org/abs/2510.07293) 的输入为 90～300 s。要考查小时级录音的理解能力，可查阅 BLAB（`2505.03054`）和 VoiceGiraffe（`2605.27976`，平均时长 55.2 min）。要检查系统经过多轮口语对话能否记住指令，可用 Audio MultiChallenge（`2512.14865`）。

<a name="sec-15-4-7"></a>

### 15.4.7 矩阵 7：音效拟音、全曲音乐、指令分离与跨任务全景图

将 V2A 拟音、全曲音乐、分离增强及三大垂直挑战赛（`URGENT 2026`、`ASVspoof 5`、`BEANS-Next`）压缩为 4 列清晰选型锚点（详归 [`HB-06 §2.3`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)）：

| 赛道与权威基准 | 前沿标杆模型 | 核心同口径指标 | 关键许可与评测边界 |
|---|---|---|---|
| **V2A 视频拟音**（VGGSound / Kling） | `MMAudio-L` / `ThinkSound` / `HunyuanVideo-Foley` | `DeSync 0.44 s` / `FD 34.56` / `PQ 6.12` | Hunyuan 含 `L18` 地域禁令；前两者具 `L06/L19` NC |
| **全曲音乐生成**（WildSongBench） | `YuE2 (Bo8)` / `ACE-Step 1.5` / `DiffRhythm 2` | `SongBench 6.96` / `PQ 8.35`（`<2 s/首`） | **`ACE-Step 1.5` 为纯 MIT**；`SongBloom` 改 `L20` NC |
| **分离与通用增强**（URGENT 2026） | `SAM Audio` / `MossFormer2` / `UniPASE` | `MossFormer2` `24.1 dB` / `UniPASE` URGENT 第一 | 生成式分离相位重写，原始 SI-SDR 失效（改用 SAJ） |
| **防伪与生物声学** | `ASVspoof 5`（32 攻击）/ `BEANS-Next`（45 任务） | `EER / min-tDCF` / 四层音语推理 | 淘汰 `ASVspoof 2019` 静音偏置旧集 |

![图67 2026-12 跨任务 SOTA 帕累托前沿全景图（四图统一越右上越优）](../figures/fig67_ch13_sota_pareto_2026_12.png)

按**“四图统一 `↗ 右上更优` 肌肉记忆”**四步读 **图 67**：

1. **左上 (a)** 横轴为对数 RTFx，纵轴为反向 WER。只比较有同口径八集记录的六款模型。Canary 与 Parakeet v2 构成这六款的前沿。Qwen3-ASR 不参加这项比较。
2. **右上 `(b)` 通用音频理解与口语交互**：横轴 `MMAU`、纵轴 `VoiceBench`。闭源 `Qwen3.5-Omni-Plus` 与 `Gemini 3.1 Pro` 占据右上顶峰；开源 **`Qwen3-Omni-30B-A3B-Thinking`** 在 `VoiceBench` 达 `88.8` 紧逼闭源 `Gemini 2.5 Pro`（`89.6`），并与 `Instruct`（`77.5%, 85.5`）构成直觉听觉与多步交互的开源双锚点（闭源 `Flash` 报 `77.6% / 89.5`）。
3. **左下 (c) 对照 Seed-TTS-Eval 上的中英文识别错率。** 两轴均反向，越靠右上错率越低。Qwen3-TTS-12Hz-1.7B 和 CosyVoice 3 的两项错率都低于星标真人参考。这个结果只描述识别器转写的难度。自然度与说话人相似度需要另行评估。
4. **右下图 (d)** 的码率轴向右递减。Mimi 的三档结果来自不同论文。比较同一分数所需的带宽时，先核对重建协议。矩阵 3 另列 MOSS-Audio-Tokenizer 供查阅，图中没有该点。

> **七项已饱和基线速查盒（仅作健全性检查，勿作核心 SOTA 唯一依据；全 88 项见 [`HB-06 §1B/1C`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)）**
>
> `LibriSpeech test-clean`（`<1.5%` 饱和 → 换 Open ASR `URGENT24`/FLEURS）、`LJSpeech`（单人过小 → 换 `Emilia-YODAS`/`CV3-Eval`）、`ESC-50`（`>97%` → 换 `FSD50K`/`MMAU-Pro`）、`VoiceBank+DEMAND`（仅 2 说话人 → 换 `URGENT 2026`）、`ASVspoof 2019 LA`（静音偏置 → 换 `ASVspoof 5`）、`MSD`（无波形 → 换 `MTG-Jamendo`/`SongDescriber`）、`SUPERB v1` 与 `Seed-TTS-Eval` 洁净 EN/ZH（已超人声 → 换 `Dynamic-SUPERB-2`/`EmergentTTS-Eval`/`TTSDS2`）。

---

<a name="sec-15-5"></a>

## 15.5 开源四层许可证合规审计与生产雷区

<a name="sec-15-5-1"></a>

### 15.5.1 四层一票否决模型与“1 套商用语音栈拒签/解封”实战演练

在纯文本软件工程中，开发者看一眼代码仓根目录的 `LICENSE` 徽章就敢放行商用；但在语音与全模态栈里，同一款模型叠压着四道彼此独立的法律边界：**L1 代码许可 × L2 模型权重许可 × L3 训练数据遗传许可 × L4 内嵌第三方依赖/框架锁定许可**。

设一套生产系统由 $M$ 个组件构成，组件 $m$ 在四层上的合规风险记为 $r_{m,l} \in \{0:\mathrm{PASS},\; 1:\mathrm{WARN},\; 2:\mathrm{BLOCK}\}$。整套系统的发布判定服从**最严一票否决传播律**：

$$
R_{\mathrm{sys}} = \max_{m \in \{1,\dots,M\}} \; \max_{l \in \{\mathrm{code},\,\mathrm{weight},\,\mathrm{data},\,\mathrm{dep}\}} r_{m,l}
\tag{15-9}
$$

只要任意组件的任意一层触碰 `BLOCK`（$R_{\mathrm{sys}} = 2$），即使其余组件全是 Apache-2.0，整条流水线在替换前也无法合法商用。注意每格风险值 $r_{m,l} = r_{m,l}(\mathcal{P})$ 显式依赖于目标部署策略 $\mathcal{P}$（商用或学术、云端或端侧、年营收档位、运行框架与纯 OSI 约束），且必须遵循**默认阻断（Fail-Closed）**原则：凡缺失根目录 `LICENSE`、权重卡未标明条款或上游数据来源未核实的条目（如 `L24`），在版权法无默示商用授权的前提下默认判 `BLOCK`，绝不默认放行。

**实战演练：手把手四层审计一套商用语音栈（Pipecat 云端客服）**。假设团队选了热门组合 **`F5-TTS + LiveKit Turn-Detector`（运行在 Pipecat 框架上）**，按四步真实法务动作逐层查验：

| 审计步骤 | 检查对象与动作 | `F5-TTS` 实测判定 | `LiveKit Turn-Detector` 实测判定 | 替换洁净方案（`Qwen3-TTS + smart-turn-v3`） |
|---|---|---|---|---|
| **① 查 L1 代码** | 打开 GitHub `LICENSE` | MIT → `0 (PASS)` | Apache-2.0 → `0 (PASS)` | Apache-2.0 / BSD-2 → `0 (PASS)` |
| **② 查 L2 权重** | 翻 HF Model Card 许可栏 | **`CC-BY-NC-4.0` → `2 (BLOCK)`** | **限 LiveKit Agents 用 → `2 (BLOCK)`** | Apache-2.0 / BSD-2 → `0 (PASS)` |
| **③ 查 L3 数据** | 核论文数据集节溯源 | **继承原版 `Emilia` NC → `2 (BLOCK)`** | 洁净公开语料 → `0 (PASS)` | 洁净合规训练语料 → `0 (PASS)` |
| **④ 查 L4 依赖** | 扫 `requirements.txt` 插件 | 无违规第三方 → `0 (PASS)` | 脱离 LiveKit 接入 Pipecat → **`2 (BLOCK)`** | 纯 BSD-2 + MIT `silero-vad` → `0 (PASS)` |
| **式 `(15-9)` 结论** | **逐格取 $\max$** | **`R = 2 (BLOCK 拒签)`** | **`R = 2 (BLOCK 拒签)`** | **`R_sys = 0 (PASS 放行！)`** |

这一趟四步追踪直观揭示了核心教训：两个仓库首页都挂着极其友善的 MIT / Apache-2.0 徽章，却分别在 L2/L3（Emilia 数据遗传）和 L2/L4（框架排他条款）双双触发商业阻断；换成 `Qwen3-TTS + smart-turn-v3` 后四层全归零，才真正具备商业签发资格。

本教程已在 [`SOURCES.lock.json`](../codes/chapters/ch00/SOURCES.lock.json) 中为 **251 个已钉选提交的开源音频仓库**登记分层许可，按 **5 级策略**归类：`permissive`、`weak_copyleft`、`strong_copyleft`、`non_commercial_research`，以及不计入开源 251 仓的 `closed_api_metadata_only`。完整 251 仓与 `L01–L25` 逐仓台账归档于 [**`HB-06 §3`**](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)。

<a name="sec-15-5-2"></a>

### 15.5.2 四大许可风险原型总览（`L01–L25` 归类）与三项“误判非商用”纠偏

> **三项重大“误判非商用”纠偏（一手模型卡核验：商用洁净确认，详见 [`HB-06 §3.2`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)）**
>
> - **1. `NVIDIA Streaming Sortformer v2 / v2.1` 与 `Canary-Qwen-2.5B`**：`v2` 与 `Canary-Qwen-2.5B` 为 **`CC-BY-4.0`**，`v2.1` 为 **`NVIDIA Open Model License`**；仅早期离线 `v1` 为 CC-BY-NC-4.0。
> - **2. `pyannote/speaker-diarization-3.1` 与 `community-1`**：`3.1` 为 **`MIT`**，`community-1` 为 **`CC-BY-4.0`**；HF 门控与 `HF_TOKEN` 鉴权用于合规追踪，**不等同于非商用**（`Kyutai Pocket-TTS` 同理为门控 `CC-BY-4.0`）。
> - **3. `Emilia-YODAS`（`2501.15907`，114k+ h）**：该隔离清洗子集为 **`CC-BY-4.0`**，只要彻底隔离原版 `Emilia` NC 分片即可商用训练。

与其死记 25 行冗长法务条目，初学者只需掌握下表 **4 层 / 4 类高频许可陷阱原型**即可看穿全谱 `L01–L25`（逐项仓库编号、完整法律条款与替代清单统一查 [**`HB-06 §3.3`**](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md) 及 [`2026-12.json`](../reports/snapshots/2026-12.json)）：

| 许可风险原型（对应 `L` 编号） | 隐蔽触发机理 | 高频代表案例 | 通用排查与商用替换动作 |
|---|---|---|---|
| **① 同仓拆分与研究权重**（`L01–L04, L06, L12, L20–L22`） | 代码 MIT/Apache，但权重按参数量/代际/任务变 NC 或事后改签 | `Qwen2.5-Omni-3B`(NC vs 7B)、`Voxtral-4B-TTS`(NC)、`EnCodec/MMAudio`(NC)、`SongBloom`(改 MIT-NC 404)、`CrisperWhisper`(NC) | 逐个 checkpoint 查 HF 权重卡；换 `Qwen3-Omni`/`Qwen3-TTS`/`CosyVoice 3`/`Mimi`/`AudioSeal` |
| **② 训练数据遗传传染**（`L05, L14, L19, L24`） | 预训练混入非商用语料分片或缺失根目录 `LICENSE` | `F5-TTS/Spark-TTS/X-Codec2`(原版 Emilia NC)、`ThinkSound/AudioX`(WavCaps BBC NC)、`XTTS-v2`(CPML)、无根许可评测集 | 查论文数据表与上游 VAE；换隔离 `Emilia-YODAS` 训练的 `NeuCodec` 或全 Apache-2.0 TTS |
| **③ 依赖/框架/强传染锁定**（`L07–L09, L11, L23`） | 绑定排他框架、反竞业条款、内嵌 NC 检测器或 `GPL-3.0` | `livekit/turn-detector`(限 LK)、`TEN-VAD`(禁端侧+反竞业)、`LivePortrait`(InsightFace NC)、`unsloth Studio`(AGPL)、`Seed-VC`(GPL-3.0) | 扫描 `requirements.txt` 与二级依赖；换 `smart-turn`(BSD-2)、`silero-vad`(MIT)、MediaPipe |
| **④ 营收/DAU/地域与行业红线**（`L10, L13, L15–L18, L25`） | 超营收/MAU 即失效、排除特定国家或附带临床/AUP 审批 | `LTX-2`/`LFM2-Audio`(`≤$10M`)、`Stable Audio`(`<$1M`)、`Higgs v2/v3`、`HunyuanVideo-Foley`(禁欧英韩)、`Gemma 3n`(AUP)、`HeAR`(HAI-DEF) | 在 CI 写入营收与部署区域策略参数；纯 OSI 场景选 `Gemma 4` 音频子集、`BirdNET 3.0+` |

![图68 开源音频栈四层许可合规风险矩阵与 251 仓审计分布](../figures/fig68_ch13_license_4layer_risk.png)

按“左查 10 栈逐层红绿灯 → 右看全生态 251 仓底数 → 联动 CI 自动化闸门”三步读 **图 68**：

1. **先看左图 `(a)` 十大典型开源音频栈四层矩阵**：顶部色块图例一目了然——`绿 PASS = 商用放行`，`红 BLOCK = 任一层阻断即整栈禁商`。前 4 行（`Qwen3-Omni`、`Gemma 4`、`PersonaPlex-7B` 与 `Pipecat`）四格全绿放行；后 6 行清晰示范 L1–L4 一票否决：例如 `F5-TTS` 命中 L2+L3 `Emilia`，`LiveKit Turn-Det` 脱离框架命中 L2「限LK用」，`TEN-VAD`（商用端侧）命中 L1「非 OSI」与 L2「反竞业」，`LivePortrait` 命中 L4 `InsightFace`，`LTX-2` 超 `$10M` 命中 L2 营收限。
2. **右图 (b)** 的 251 条记录含宽松许可 184 条、弱著佐权 4 条、非商用研究 61 条、强著佐权 2 条与仅元数据 0 条。两条强著佐权为 `C4-07 unslothai/unsloth`（核心 Apache-2.0 / Studio AGPL-3.0，`L09`）与 `C9-08 Plachtaa/seed-vc`（代码与权重 GPL-3.0，`L23`），因其传染开源义务区别于 NC 而独立分档；拉取脚本默认仅选前两类 188 条，其余 63 条须显式传入 `--allow-copyleft` 等开关，实际使用仍须核对四层条件。
3. **对照自动化验证（`E15-10` 与 `E15-11`）**：在商用 Pipecat 测试中 8 组常见搭配有 5 组被精确拦截（注：`E15-10` 拦截的是旧离线 `Sortformer v1`，升级 `v2/v2.1` 即放行）。在 `LTX-2` 教学规则下，年营收取 300 万美元时返回 `WARN`，取 2,500 万美元时返回 `BLOCK`。

工程法务实务中还须分清三类常被混为一谈的限制条款：**`GPL-3.0`** 允许商用，但在对外分发二进制安装包、端侧应用或衍生权重时触发相同协议开源源码的义务，纯内部云端托管且不分发客户端通常不触发该分发条款；**`AGPL-3.0`** 补上了网络服务缺口，只要通过网络 SaaS API 向外部用户提供修改后的服务即触发开源义务；而 **`NC`（非商用）** 并非开源传染义务，而是直接禁止商业化变现，即便将自身全部代码开源也无法合规（具体落地边界须由法务按业务形态复核）。

---

<a name="sec-15-6"></a>

## 15.6 硬约束帕累托选型树与四大真实工程场景验收

<a name="sec-15-6-1"></a>

### 15.6.1 两步选型法：硬约束闸门 → 多目标帕累托前沿（含 4 候选手算示范）

工程评审中常见的失误，是用“精度 40% + 延迟 30% + 成本 30%”的主观加权打分表给模型排总分——主观加权会允许**致命短板被其他高分掩盖**（例如 6.5 GiB 模型在 3 GiB 手机上直接闪退，或非商用权重在法律上直接拒签）。

规范选型必须拆成严格先后两步：记候选集 $\mathcal{C}$，不可妥协的硬约束构成 $\mathcal{G}(x) = \{g_r(x) \le 0\}_{r=1}^R$，拟联合极小化的目标向量为 $\mathbf{f}(x) \in \mathbb{R}^K$（越大越好项取负号）。先筛出可行集 $\mathcal{F}$，再提取**帕累托非支配前沿** $\mathcal{P}^*$：

$$
\begin{aligned}
\mathcal{F} &= \left\{x \in \mathcal{C} \;\middle|\; \forall r \in \{1,\dots,R\},\; g_r(x) \le 0\right\}, \\
\mathcal{P}^* &= \left\{x \in \mathcal{F} \;\middle|\; \nexists\, y \in \mathcal{F}\ \text{s.t.}\ \mathbf{f}(y) \le \mathbf{f}(x)\ \land\ \mathbf{f}(y) \neq \mathbf{f}(x)\right\}
\end{aligned}
\tag{15-10}
$$

式 `(15-10)` 相比线性加权具备三项关键性质。第一是**正尺度不变性**：将任一目标乘以正常数 $c_k > 0$（如毫秒换秒），不改变偏序比较，前沿 $\mathcal{P}^*$ 严格不变，而线性加权会随量纲翻转排名。第二是**非凸前沿完整性**：正权线性加权 $\min_x \mathbf{w}^\top \mathbf{f}(x)$ 只命中下凸包顶点，会漏掉凹槽内的有效折中方案，而成对支配比较可无遗漏找回全部非凸帕累托点。

第三是**缺失值隔离规则（`None → pending`）**：当候选在硬约束或目标维度缺少同口径读数时，求解器既不放行也不填乐观猜测值，而是将其隔离进待测队列 `pending`，避免未测项误夺前沿或错误支配已测方案（如下表的 `Qwen3-ASR-1.7B`）。

**4 候选手算微型演练**：以场景 D 会议转写为例，硬约束为私有化 + 商用合规 + 八集 WER $\le 7.5\%$，目标为最小 WER + 最大 RTFx：

| 候选方案 | 硬约束门禁检查 | WER ($\downarrow$) | RTFx ($\uparrow$) | 两步淘汰与前沿判定 |
|---|---|---:|---:|---|
| `GPT-4o-Transcribe` | **未过门禁**（云端违背私有化） | 5.80% | 500× | **第一步划掉（不可行）** |
| `Whisper-large-v3` | 通过（本地 + MIT） | 7.44% | 145.51× | **第二步划掉**（被 `Parakeet-v2` 双指标严格压制） |
| **Qwen3-ASR-1.7B** | 八集 WER 待测 | N/A | N/A | 暂不判定通过，不参加两种排名 |
| **`Parakeet-TDT-0.6B v2`** | 通过（本地 + CC-BY-4.0） | 6.05% | **3,386.02×** | **保留入前沿 $\mathcal{P}^*$**（吞吐最优） |

![图129 语音与全模态开源系统选型决策树（硬约束过滤 → Yes/No 分支拍板）](../figures/fig129_concept_selection_decision_tree.png)

按“顶栏过门禁 → 沿 Yes/No 菱形 3 次提问 → 落入 5 类可行架构叶”三步读 **图 129**：

1. **先过顶部深灰硬约束门禁**：四层许可、时延红线、显存上限与预算任意一项不达标即一票否决，不进入后续比较。
2. **再沿左侧 `Yes` 支路（实时全双工 `TTFA < 350 ms`）下探**：问是否需要`端侧离线内存 < 8 GiB`？选 `Yes` 直接落入 **`Gemma 3n/4 Edge` / `MiniCPM-o + Mimi` 端侧实时方案**；选 `No` 再问`月呼量 > 30 万分是否自建`？选 `Yes` 走 **云端自建全双工（`Qwen2.5-Omni-7B / 3-Omni` 或 `Moshi + Mimi`，配 `vLLM-Omni` 解耦）**，选 `No` 走 **托管实时 API**（低量免运维起步，严查前缀缓存防 $O(K^2)$ 账单）。
3. **最后看右侧 `No` 支路（专用离线/单任务）**：问核心任务是否为`流式 TTS 合成`？选 `Yes` 紧接着过`严格商用许可 Apache/MIT` 菱形——通过则落入 **`CosyVoice 3 / Qwen3-TTS` 配 MIT 水印 `AudioSeal`（零 Emilia-NC 污染）**，未通过则直接打入红框警示区（NC / 学术模型不可直接商用）；若非 TTS（转写/日志），直接落入最右叶 **`Qwen3-ASR` / `Parakeet-TDT`/ `Whisper + pyannote` 私有化企业转写栈**。

<a name="sec-15-6-2"></a>

### 15.6.2 四大真实工程场景的帕累托选型与 2026-12 成本验收

在进入具体场景前，先摘取 2026 年 12 月生产级语音架构在 5 分钟 10 轮标准通话下的四档帕累托成本锚点。完整价目与 $O(K^2)$ 复利推导见[第 10 章 §10.4](10_voice-agent-engineering.md#sec-10-4)及 [`2026-12.json`](../reports/snapshots/2026-12.json)（Hume AI EVI/Octave 已于 2026-11-13 停服退出选型）：

| 成本梯队（2026-12 同口径锚点） | 代表方案与单分钟成本（美元/分） | 选型关键边界 |
|---|---|---|
| **级联语音栈** | 廉价 WebRTC `0.016～0.020`；标准 SIP/PSTN `0.035～0.046` | 串行延迟高；打断预合成浪费再增 15%～35% |
| **按量原生 S2S** | `gemini-4-live` / `3.8-live` 滑窗 `~0.029`、未压 `0.0423`（单轮底价 `~0.023`）；`Nova 2/2.5 Sonic` `0.025～0.042` | Live API 无前缀缓存，长通话须开滑窗压缩 |
| **高阶实时商用 API** | `gpt-live-1.1` 全栈缓存 `~0.058`（前端 `0.050` + 后端 token，暂停待机 `0.020`）；`gpt-realtime-2.1` 缓存 `0.043～0.110` / 失缓 `0.152+` | 历史预算示例。报价前逐项复核模型版本、缓存命中比例、输入与输出单价和适用日期。 |
| **自建 GPU 集群（H100）** | `vLLM-Omni` FP8 算力 `0.0033～0.0048`（含传输约 `0.006`）；`PersonaPlex-7B` `0.033～0.042` | 计入 MLOps 人力后需 **27.8 万～107.1 万分/月** 达盈亏平衡 |

结合图 129、[`HB-04`](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md)（`vLLM-Omni`、`Sherpa` 与 `llama.cpp-omni` 工程部署栈）与实验 `E15-12`、`E15-13` 的硬约束求解器，四大典型场景的门禁淘汰与帕累托胜出结果一眼对照如下：

| 场景（对应实验） | 不可妥协硬约束 | 闸门淘汰 / 被支配项 | 帕累托前沿胜出栈 $\mathcal{P}^*$ | 不可省略验收动作 |
|---|---|---|---|---|
| **A. 低延迟商业客服**（`E15-12` S1） | 商用合规、TTFA $\le 400\ \mathrm{ms}$、成本 $\le \$0.08$/分、任务 $\ge 70\%$ | 淘汰失缓 `gpt-realtime-2.1`、PSTN 级联、NC `Freeze-Omni` | **`gemini-4-live`** / **`gpt-live-1.1`** / **自建 FP8 `vLLM-Omni`**（高呼量） | FDB v3 + $\tau^3$-Voice + JSON 校验 + 双声道裁判 |
| **B. 离线手机端侧**（`E15-12` S2） | 商用合规、纯离线、内存 $\le 3.0\ \mathrm{GiB}$、单块 $\le 100\ \mathrm{ms}$ | 淘汰云端、6.5 GiB `MiniCPM-o 4.5`、NC `Qwen2.5-3B` | **`Sherpa(Parakeet+Kokoro)`** / **`Gemma 3n E2B`** / **`Gemma 4 Edge INT4`** | 手机热节流压测 + `T-Mimi` 末层 FP32 核查 |
| **C. 商用多语配音 TTS**（`E15-13` S3） | 商用洁净（零 Emilia NC）、EN $\le 2.20\%$、ZH $\le 1.30\%$ | 淘汰 NC `F5-TTS`/`Voxtral-4B-TTS`、`CosyVoice 2`；48 kHz 连续候选三维被支配 | **`Qwen3-TTS-12Hz-1.7B`**（101 ms）/ **`CosyVoice 3`**（ZH 0.71%, Hard 5.66%） | 同面板 CMOS + `SIM-o` + 末端挂 MIT **`AudioSeal`** 水印 |
| **D. 企业会议转写**（E15-13 S4） | 本地、满足授权条件、八集 WER ≤ 7.50% | 排除云端和不满足授权条件的方案。Qwen 缺同口径错率和速度，Whisper 被支配 | **Canary-Qwen-2.5B、Parakeet-TDT v2** | 同条件测速度，另测 cpWER 和 MER |

> 场景 C 可把原生 48 kHz 输出另列为第四目标。AudioSeal 仅作水印实验示例。实际发行前须另行核对适用范围、标识要求和验证材料，包括所引用的 GB 45438-2025。场景 D 采集录音前还要核对访问控制与说话人同意。

<a name="sec-15-6-3"></a>

### 15.6.3 实践者六类系统上线前最小必测清单

将上述基准、客观指标与盲听协议浓缩为六类系统的最小必测清单，便于团队直接贴入研发评审模板：

| 待交付系统类型 | 最小必跑基准栈（2026 标准） | 核心客观与自动指标 | 不可省略的人类与合规验收 |
|---|---|---|---|
| **ASR 语音识别** | Open ASR（9 集含 `URGENT24`）+ FLEURS + AMI/CHiME-8 + 中文 4 集 | 原始/归一化双套 **WER/CER/MER**、**cpWER**、**RTFx** | 金融/医疗 ITN 专词抽检 + 静音循环核查 |
| **零样本 / 表现力 TTS** | Seed-TTS-Eval + **CV3-Eval** + EmergentTTS + InstructTTSEval + TTSDS2 | WER/CER、**`SIM-o`**、TTSDS2、Audiobox（CE/PQ） | 同面板盲听 **CMOS** + 四层许可 + 水印核验 |
| **音频理解推理 LALM** | MMAU-Pro + MMAR + MMSU + SAKURA + HalluAudio + WildSpeech + DEAF | 多跳准确率、幻觉 F1、DEAF 声学忠实度 | 纯文本 vs 含音频消融 + 量化情感探针 |
| **实时全双工 Agent** | Full-Duplex-Bench v2/v3 + $\tau^3$-Voice + VoiceAgentBench + Audio2Tool | **TOR**、p50/p95 延迟、TS/PF、**$\mathrm{pass}^k$** | 双声道独立裁判 + 实时盲测（Talk Arena） |
| **全模态音视频与长音频** | OmniBench + WorldSense + Daily-Omni + Video-MME + OVO-Bench + VoiceGiraffe | 模态消融准确率、流式触发 F1、长音频多跳 | 显式标明 `w/ audio` 禁混 `w/ sub` |
| **音乐 / 音效 / 增强 / 防伪** | AudioCaps + MusicCaps + URGENT 2026 + ASVspoof 5 + BEANS-Next | **`fadtk` $\mathrm{FAD}_\infty$**、KLD、DeSync、EER / min-tDCF | **MUSHRA**（含隐藏参考与低通锚点）+ 许可审查 |

> **工程路线（Track B）收官与实战贯通 → Layer-2 毕业工坊 [`HB-07`](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)**
>
> 完成第 15 章标志着核心工程路线（Track B）的知识闭环。欲将第 9～14 章的全双工编排、数据清洗、`vLLM-Omni` / `llama.cpp` 量化服务、四层许可闸门与 SFT/RLAIF 串联为可运行工程，请进入双工坊实战手册 [`HB-07`](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)。

---

<a name="sec-15-7"></a>

## 15.7 [★★ 进阶选读] Bradley-Terry 极大似然置信区间、代理校准与非半正定 FAD

> 本节面向算法研究员与评测平台构建者，深入补全在线竞技场（TTS-Arena-V2、Speech Arena、Talk Arena）、代理指标校准以及高维分布指标 $\mathrm{FAD}_\infty$ 的底层数学推导与数值避坑细节。工程读者首遍可跳过，待自建内部盲听排行榜或生成评测管线时按需回查。

<a name="sec-15-7-1"></a>

### 15.7.1 Bradley-Terry 极大似然估计与自助法 95% 置信区间

国际象棋式的在线动态 Elo 排名存在一个致命弱点：同一批胜负记录如果打乱先后顺序输入，算出的分数就会不同。现代语音盲听竞技场（如 Talk Arena 与 Speech Arena）改用 **Bradley-Terry 成对比较模型**，将全部历史盲听投票一次性投入极大似然估计（MLE），求出顺序无关的全局最优隐含实力值，再通过自助法（Bootstrap）重采样给出 95% 置信区间，描述各模型评分的抽样波动。若要比较两个指定模型，需在每轮重采样中保留两者的分差。

考虑最简单的双模型盲听对决（$M = 2$）：模型 0 胜模型 1 计 $W_{01} = 30$ 场，模型 1 胜模型 0 计 $W_{10} = 10$ 场，总场次 $N_{01} = 40$。

设零和约束 $\beta_0 + \beta_1 = 0$，令预测胜率等于经验胜率 $\sigma(\beta_0 - \beta_1) = 30/40 = 0.75$，解得 $\beta_0 - \beta_1 = \ln 3 \approx 1.098612$，故 $\hat{\beta}_0 = +0.549306$、$\hat{\beta}_1 = -0.549306$。代入 400 分制 Elo 映射得 $\hat{R}_0 - \hat{R}_1 = \frac{400}{\ln 10}\ln 3 \approx \mathbf{190.85}$ 分（基准 1000 下为 `1095.4` 与 `904.6`）。

**对数似然推导与严格凹性证明**：设共有 $M$ 个待评模型，隐含实力向量为 $\boldsymbol{\beta} = (\beta_1, \dots, \beta_M)^\top \in \mathbb{R}^M$。模型 $i$ 在盲听中击败模型 $j$ 的概率由逻辑斯蒂函数定义，并与传统 400 分制 Elo $R_i$ 建立精确的一一线性映射：

$$
P(i \succ j) = \sigma(\beta_i - \beta_j) = \frac{1}{1 + \exp\!\big(-(\beta_i - \beta_j)\big)} = \frac{1}{1 + 10^{(R_j - R_i)/400}}
\tag{15-11}
$$

对比两式分母的指数项，直接由 $10^{(R_j - R_i)/400} = \exp\!\big(\frac{\ln 10}{400}(R_j - R_i)\big)$ 解出标准 Arena Elo 换算式（其中 $R_0 = 1000$ 为锚定均值）：

$$
R_i = R_0 + \frac{400}{\ln 10}\left(\beta_i - \frac{1}{M}\sum_{k=1}^{M}\beta_k\right)
\tag{15-12}
$$

记 $W_{ij}$ 为模型 $i$ 击败模型 $j$ 的次数，$N_{ij} = W_{ij} + W_{ji}$ 为二者总交手次数，$w_i = \sum_{j \neq i} W_{ij}$ 为模型 $i$ 的观测总胜场。加入可选的微小岭正则 $\lambda \ge 0$（防止全胜或全败导致参数发散至 $\pm\infty$），总对数似然函数为：

$$
\ell(\boldsymbol{\beta}) = \sum_{i=1}^{M}\sum_{j \neq i} W_{ij}\,\ln \sigma(\beta_i - \beta_j) - \frac{\lambda}{2}\|\boldsymbol{\beta}\|_2^2
\tag{15-13}
$$

利用 $\frac{\mathrm{d}}{\mathrm{d}z}\ln\sigma(z) = 1 - \sigma(z)$ 与 $\sigma(-z) = 1 - \sigma(z)$，对任意 $\beta_i$ 求一阶偏导与二阶海森矩阵 $\mathbf{H}$：

$$
\begin{aligned}
\frac{\partial \ell}{\partial \beta_i} &= \sum_{j \neq i}\Big[W_{ij}\big(1 - p_{ij}\big) - W_{ji}\,p_{ij}\Big] - \lambda \beta_i = w_i - \sum_{j \neq i} N_{ij}\,p_{ij} - \lambda \beta_i, \\
H_{ii} &= -\sum_{j \neq i} N_{ij}\,p_{ij}(1 - p_{ij}) - \lambda, \qquad
H_{ij} = N_{ij}\,p_{ij}(1 - p_{ij})\quad (i \neq j)
\end{aligned}
\tag{15-14}
$$

其中 $p_{ij} = \sigma(\beta_i - \beta_j)$。注意 $-\mathbf{H}$ 是一个边权非负的加权图拉普拉斯矩阵加上 $\lambda \mathbf{I}$：对任意非零向量 $\mathbf{v} \in \mathbb{R}^M$，有 $\mathbf{v}^\top(-\mathbf{H})\mathbf{v} = \frac{1}{2}\sum_{i \neq j} N_{ij} p_{ij}(1-p_{ij})(v_i - v_j)^2 + \lambda\|\mathbf{v}\|_2^2 \ge 0$。

因此 $\ell(\boldsymbol{\beta})$ 是**严格凹函数**（在零和约束与比较图强连通条件下存在唯一全局极大值）。令 $\lambda = 0$ 时一阶最优性条件 $\nabla \ell(\hat{\boldsymbol{\beta}}) = \mathbf{0}$ 给出优美的守恒解释：在 MLE 最优点，每个模型的预测总胜场 $\sum_{j \neq i} N_{ij}\hat{p}_{ij}$ 精确等于其历史观测总胜场 $w_i$。

**规范固定牛顿求解与自助法 95% 置信区间**：初学者常问：为什么 $-\mathbf{H}$ 在 $\lambda = 0$ 时多出一个全 1 向量 $\mathbf{1}$ 零空间，必须额外加秩一规范项 $\frac{1}{M}\mathbf{1}\mathbf{1}^\top$？答案像极了测海拔高度——胜率只取决于分差 $\beta_i - \beta_j$，把全体模型同时加 `100` 分，所有胜率纹丝不动；不先规定“全体均值等于 `1000`”（就像规定海平面海拔为 `0` 米），牛顿法就会在无穷多组平移解间漂移。加上秩一锚定后，阻尼牛顿法 5～8 步即可收敛至机器精度。

至于**非参数自助法（Bootstrap）95% 置信区间**，做法同样直白：把全部 $N_{\mathrm{match}} = 600$ 张历史胜负卡片放进帽子里，有放回地随机抽 600 次重算一遍 MLE 得分；把这轮“抽卡重算”重复 $B = 200$ 轮，把模型 $i$ 的 200 个得分从小到大排队，取第 `2.5%`（约第 5 名）和第 `97.5%`（约第 195 名）分位数作为 95% 置信区间：

$$
\mathrm{CI}_{1-\alpha}(R_i) = \left[Q_{\alpha/2}\!\left(\{\hat{R}_i^{(b)}\}_{b=1}^{B}\right),\;\; Q_{1-\alpha/2}\!\left(\{\hat{R}_i^{(b)}\}_{b=1}^{B}\right)\right]
\tag{15-15}
$$

**数值自检与连通性失效边界**：在实验 `E15-14` 的 6 模型 600 场模拟竞技场中，阻尼牛顿法将梯度无穷范数压至 **`1.18e-14`**；6 模型 Elo 分别为 `[1177.3, 1051.6, 1068.0, 980.9, 891.8, 830.4]`，200 次自助法 95% 置信区间宽度约 `84.8～92.8` 分。榜首（`1177.3`）与第二名（`1068.0`）的区间分离，第二、三名（`1068.0` 与 `1051.6`）的区间重叠。若从胜者向败者连边后图不强连通，全局无正则估计可能不唯一或发散。可用岭正则 $\lambda > 0$ 得到有限估计，但缺少交手的独立组之间仍缺比较证据。

**样本量标度律**：由式 `(15-14)` 二阶导可得，两款实力相近模型（$p_{ij} \approx 0.5$）直接交手 $n$ 场的费雪信息为 $I(\Delta\beta) = n\,p_{ij}(1-p_{ij}) = n/4$，渐近方差 $\mathrm{Var}(\widehat{\Delta\beta}) \approx 4/n$。乘以斜率 $400/\ln 10 \approx 173.72$，得标准误 $347.4/\sqrt{n}$，95% 置信区间全宽约 $\mathbf{1{,}362/\sqrt{n}}$ 分（半宽约 $681/\sqrt{n}$ 分）。

据此，以 95% 置信度分辨 `20` 分差距约需 **`1,160`** 场直接投票，分辨 `10` 分差距需翻四倍至约 **`4,640`** 场。此外，各模型自助法估计存在协方差 $\mathrm{Cov}(\hat{R}_i, \hat{R}_j)$，故分差方差 $\mathrm{Var}(\hat{R}_i) + \mathrm{Var}(\hat{R}_j) - 2\,\mathrm{Cov}(\hat{R}_i, \hat{R}_j)$ 与目视边缘区间不等价，显著性检验须基于逐轮配对分差 $\hat{R}_i^{(b)} - \hat{R}_j^{(b)}$ 的分布。

<a name="sec-15-7-2"></a>

### 15.7.2 代理指标的校准曲线与天花板失效诊断

即便离线研发阶段必须使用 UTMOS、SCOREQ 或 Audiobox Aesthetics 做快速迭代，也应当在大版本评审前，用一小批（100～200 条）真实盲听结果检验代理分数 $\hat{y}$ 与人类真值 $y$ 的**秩相关性**——包括斯皮尔曼等级相关 $\rho_S$ 与肯德尔和谐系数 $\tau_a$（直观理解：随机抽两套系统，代理指标和真人排对顺序的比例减去排反顺序的比例，完全一致为 `+1`、完全颠倒为 `-1`）。

`E15-15` 使用八个模拟系统和合成听评分。用全部八点拟合带截距的 UTMOS 到 MOS 直线，整体 Spearman 系数为 0.7619，校准 RMSE 为 0.2324。按模拟 MOS 取前四名，仍用同一直线计算子集误差。

| 高保真 Top-4 系统（按模拟听评分排序） | 模拟 MOS ($\uparrow$) | UTMOS 代理分（排序颠倒！） | TTSDS2 分布分（排序严格一致） |
|---|---:|---:|---:|
| **#1 真人参考（自然气声与韵律起伏）** | **`4.65`** | `4.18`（反排第 4！） | **最高（第 1）** |
| **#2 表现力前沿合成** | `4.48` | `4.24`（排第 3） | 第 2 |
| **#3 均衡流式合成** | `4.28` | `4.29`（排第 2） | 第 3 |
| **#4 过度平滑单调合成** | `4.06` | **`4.38`**（反排第 1！） | 第 4 |

前 4 名区间内 UTMOS 的 $\rho_S$ 与 $\tau_a$ 双双坍缩为 **`-1.0000`**（完全逆序），线性校准误差恶化至 **`0.3051`**；同期 `TTSDS2` 全局达 $\rho_S = \mathbf{0.9762}$，在前 4 名区间仍守住 **$\rho_S = +1.0000$**。对接近真人水准的系统做微调，只追 UTMOS 往往越调越“发闷发平”。

<a name="sec-15-7-3"></a>

### 15.7.3 减偏 $\mathrm{FAD}_\infty$ 外推与非半正定矩阵平方根陷阱

Fréchet 音频距离（FAD，`arXiv:1812.08466`）将参考集与生成集的音频嵌入分布近似为两个 $d$ 维多元高斯分布 $\mathcal{N}(\boldsymbol{\mu}_r, \boldsymbol{\Sigma}_r)$ 与 $\mathcal{N}(\boldsymbol{\mu}_g, \boldsymbol{\Sigma}_g)$，度量二者之间的平方 2-Wasserstein 距离。

**先看一维退化公式秒懂 FAD**：当嵌入退化为 1 维标量（均值 $\mu$、标准差 $\sigma$）时，矩阵迹瞬间化简为极其亲切的初等公式：

$$
\mathrm{FAD}_{1\mathrm{D}} = (\mu_r - \mu_g)^2 + (\sigma_r - \sigma_g)^2
$$

换句话说，FAD 测的就是**“中心位置差了多少（均值差平方）”加上“分布胖瘦差了多少（标准差差平方）”**！推广到 $d$ 维嵌入空间，便得到完整矩阵形式：

$$
\mathrm{FAD} = \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \operatorname{Tr}\!\left(\boldsymbol{\Sigma}_r + \boldsymbol{\Sigma}_g - 2\!\left(\boldsymbol{\Sigma}_r \boldsymbol{\Sigma}_g\right)^{1/2}\right)
\tag{15-16}
$$

实际计算式 `(15-16)` 时存在两项陷阱。第一项是**非半正定矩阵平方根复数污染**：当 $\boldsymbol{\Sigma}_r \succ \mathbf{0}$ 时，令 $\mathbf{M} = \boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}$，相似变换 $\boldsymbol{\Sigma}_r \boldsymbol{\Sigma}_g = \boldsymbol{\Sigma}_r^{1/2}\mathbf{M}\boldsymbol{\Sigma}_r^{-1/2}$ 保证二者特征值相同且非负（连续延拓至半正定阵）。

当 $n \le d$ 或受浮点舍入影响时，直接对非对称积 $\boldsymbol{\Sigma}_r \boldsymbol{\Sigma}_g$ 开平方仍会因 $-10^{-16}$ 级微负特征值吐出虚数。

稳健做法是先对称特征分解求 $\boldsymbol{\Sigma}_r^{1/2}$，构造 $\mathbf{A} = \boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}$ 与严格对称阵 $\mathbf{M} = \frac{1}{2}(\mathbf{A} + \mathbf{A}^\top)$，对特征值截断 $\lambda_k^+ = \max(\lambda_k, 0)$ 后以 $\sum_{k=1}^d \sqrt{\lambda_k^+}$ 取代朴素矩阵平方根迹（详见附录 C §23.3）。

第二项陷阱是**小样本 $+O(1/n)$ 正偏**，由均值与协方差两项共同造成。均值项满足 $\mathbb{E}[\|\hat{\boldsymbol{\mu}}_r - \hat{\boldsymbol{\mu}}_g\|_2^2] = \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \frac{1}{n}\operatorname{Tr}(\boldsymbol{\Sigma}_r + \boldsymbol{\Sigma}_g)$，贡献精确 $+O(d/n)$ 正偏。

在 `E15-16` 里，两组总体协方差矩阵的迹为 12 和 14.25。每组抽 40 个样本，均值项的**期望偏差**为 $(12+14.25)/40=0.65625$。单次抽样或有限次重复的均值未必等于这个期望。

协方差项也受有限样本影响。按同一批八组互不重叠的样本分别求平均，均值项为 1.630385，协方差项为 2.294795。减去各自总体值 1 与 0.25，得到 0.630385 和 2.044795，合计 2.675180。若从合计数中扣除理论期望 0.65625，就混用了实测与期望。

参照 `fadtk`（`arXiv:2311.01616`），在多个样本量上拟合 FAD 与 $1/n$ 的线性关系并用截距估计大样本极限，可显著减偏；但有限样本截距及其非负截断并不保证严格无偏：

$$
\widehat{\mathrm{FAD}}(n) \approx \mathrm{FAD}_\infty + \frac{c}{n}
\tag{15-17}
$$

在实验 `E15-16`（12 维高斯真值 $\mathrm{FAD} = \mathbf{1.2500}$）中，仅用 40 条小样本计算的朴素 FAD 高达 **`3.9252`**（正偏 **`+2.6752`**，误差超 200%）；样本扩至 800 条时回落至 `1.4647`。

参考和生成样本池各有 1,600 条。40 条一组的原始值取八个不重叠组的均值。外推时每档独立从两池无放回抽样，重复十次取均值。先拟合，再将负截距截为零。本例原截距与修正值均为 1.3058。若真值为零，仅报告绝对误差。

沿 $n \in \{100, 160, 250, 400, 800\}$ 执行式 `(15-17)` 外推（$R^2 = \mathbf{0.9975}$），$\mathrm{FAD}_\infty = \mathbf{1.3058}$ 将绝对误差压至 **`0.0558`**（降幅 98%）；在极端秩亏测试（$n = 8 < d = 12$）中，对称半正定截断吸收 `-8.08e-16` 浮点负特征值，稳定输出实数 `12.1162`。

![图160 Bradley-Terry Elo 95% 自助法置信区间重叠判定与有限样本 FAD(n) 按 1/n 线性外推至 FAD_∞](../figures/fig160_ch14_bt_elo_ci_fad_inf.png)

图 160 将 §15.7.1 与 §15.7.3 的两项统计防错工具合并呈现：左栏 `(a)` 展示 6 模型擂台的 Bradley–Terry Elo 95% 置信区间，榜首与第二名区间分离、但第二名（`1068.0`）与第三名（`1051.6`）显著重叠（要可靠分辨 20 / 10 Elo 差值须约 `1,160` / `4,640` 次投票）；右栏 `(b)` 沿 $1/n$ 轴拟合有限样本 $\mathrm{FAD}(n)$（$R^2 = 0.9975$），将 $n = 40$ 时高达 `3.9252` 的正偏稳健拉回至贴近真值 `1.25` 的外推截距 `1.3058`。

> **失效边界**。无正则 Bradley–Terry 模型中，不连通组之间的相对实力无法识别。FAD 对 1/n 的线性近似需检查拟合区间，样本不足可能使截距向任一方向偏移。

<a id="omni-mini-9b"></a>

> **🔧 Omni-Mini 零 GPU 贯通站 9b / 9（Day 14 收官 · 双边归一化 WER/MER 与四层商用许可证一票否决签收）**
> 承接 [站 9a](14_streaming-serving-edge.md#omni-mini-9a)，全书 9 站零 GPU 造物主线在此正式收官：对候选全模态系统执行双边一致编辑距离核验与“代码 × 权重 × 语料遗传 × 第三方依赖”四层商用许可证一票否决签收（代码包 `ch14`）。
>
> - **一键核验参考解**：`python3 -m codes.chapters.ch14.chapter14_experiments --exercise E15-01` 与 `--exercise E15-10`
> - **零泄露动手填空**：在 `codes/chapters/ch14/student/stubs.py` 中完成 `todo_e14_01_levenshtein_wer_cer` 与 `todo_e14_10_four_layer_license_audit`，运行 `--mode student --check-student`。
> - **全栈毕业延伸**：通关全部 9 站后，可继续挑战 [第 16 章安全与水印门禁](16_safety-watermarking-privacy.md)、[附录 B 六级排障树](22_appendix-guide.md) 以及 [HB-07 Stage B–D](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md) 真机部署。

---

<a name="sec-15-8"></a>

## 15.8 本章失效边界总账与 16 道零 GPU 动手练习（E15-01 ～ E15-16）

<a name="sec-15-8-1"></a>

### 15.8.1 本章核心机制的一句话可证伪失效边界总账

把任何数据集、评测榜单、打分脚本或选型结论写入上线评审报告前，请逐条核对以下八条可证伪判据：

1. **单边或不安全文本归一化污染 WER**：若参考与假设未按同一规则归一化、或把英文空格正则套用于中英混读，语义一致的转写也会产生超 40 pp 假 WER（须双边同步归一化并加报 MER）。
2. **说话人标签漂移毁坏多说话人 WER**：会议转写直接按输出通道编号比对而不做最小置换，仅标签互换即可令 4% 真实误差膨大至 70% 以上（须用 MeetEval `cpWER`）。
3. **跨听测面板直接拼贴绝对 MOS**：将同一音频放入不同质量分布的面板，范围均衡偏置会制造逾 0.5～0.8 分虚假漂移（跨系统比较须限于同面板盲听 CMOS / MUSHRA）。
4. **`SIM-r` 编解码染色引发排位反转**：用重合成提示音代替原始提示音计算相似度时，共享染色项 $\beta_{\mathrm{col}}^2$ 会让高失真编解码器反超高保真系统（跨模型对比只用 `SIM-o`）。
5. **高保真区 UTMOS 失真与裁判声学盲区**：MOS 跨过 4.1 逼近真人时 UTMOS 秩相关可翻负；文本主导的 Audio-LLM 裁判在冲突题上劫持率超 80%，且单向成对易受首位偏置扭曲。
6. **按窗长而非帧移归一化 RTF 制造虚假实时**：误用窗长 $D_{\mathrm{win}}$ 替代帧移 $D_{\mathrm{hop}}$ 作分母，会把真实负载低估 $D_{\mathrm{win}}/D_{\mathrm{hop}}$ 倍，掩盖高并发卡顿。
7. **仅审代码根许可遗漏四层阻断**：跳过权重、训练数据遗传（如 Emilia NC）或内嵌依赖（如 InsightFace NC、LiveKit 锁定、TEN 竞业）任一层检查，均会导致商用拒签。
8. **小样本 FAD 与硬约束**。本章 12 维实例的相对误差超过 100%，仅凭 $n<5d$ 无法推出这个界。取方差均为 1、均值相距 10 的一维正态分布，各抽 2 点。真值 100，均值差平方期望 101，样本标准差差平方期望 $2-4/\pi$，相对正偏仅约 1.73%。选型仍要先查硬约束再加权。

<a name="sec-15-8-2"></a>

### 15.8.2 本章 16 道零 GPU 动手练习（`E15-01` ～ `E15-16`）

在仓库根目录执行以下命令，可在普通笔记本 CPU 上约 `0.2 s` 内一次性复现全部 16 道确定性实验（固定随机种子 `seed=2026`）。核心算法分布于 `codes/chapters/ch14/core/` 下的四个模块：`text_normalization.py`、`proxy_mos_metrics.py`、`streaming_arena_fad.py` 与 `license_and_selection.py`（并保留兼容入口 `wer_normalizer_traps.py`）：

```bash
.venv/bin/python -m codes.chapters.ch14.chapter14_experiments
```

为便于初学者循序渐进，下表给出 **4 阶练习导览路线**（先看思考提示独立演练，再展开“提示 / 关键一步 / 最终答案”三级折叠）：

| 练习阶梯 | 推荐题号 | 题型与核心训练目标 |
|---|---|---|
| **① 热身直觉** | [E15-01](#e15-01)、[E15-03](#e15-03)、[E15-08](#e15-08)、[E15-09](#e15-09) | 纸笔手算 WER/CER/MER、重复试验 $\mathrm{pass}^k$ 指数衰减与红线三流式 RTF 陷阱 |
| **② 核心取证手算** | [E15-02](#e15-02)、[E15-04](#e15-04)、[E15-10](#e15-10)、[E15-11](#e15-11) | 排查 5 句 Whisper 归一化、3 人 `cpWER` 置换与四层开源许可策略扫参 |
| **③ 零 GPU 审计与选型** | [E15-05](#e15-05)、[E15-06](#e15-06)、[E15-07](#e15-07)、[E15-12](#e15-12)、[E15-13](#e15-13) | 复现跨面板 MOS 漂移、`SIM-r` 反转、裁判双偏置与四大真实场景帕累托选型 |
| **④ ★ 统计与校准进阶** | [E15-14](#e15-14)、[E15-15](#e15-15)、[E15-16](#e15-16) | 攻克 `[★★]` Bradley-Terry MLE + 自助法 CI、UTMOS 秩反转与 $\mathrm{FAD}_\infty$ 外推 |

<a id="e15-01"></a>

#### E15-01 `[热身 · 纸笔手算]`：最小编辑距离 WER / CER 与静音循环幻觉上界

*跨章螺旋复现：衔接第 4 章 [E04-01](04_asr-translation-speaker.md#e04-01) 单句手算，进一步推至 400% 静音幻觉极值与附录 A [E21-15](21_appendix-symbols-math.md#e21-15)。*

按式 `(15-2)`～`(15-4)` 比较参考句 `"we test clean speech models on real data"` 与假设句 `"we build clean speech on real audio data"`，求最优对齐下的 $N_{\mathrm{ref}}, N_C, N_S, N_D, N_I$ 及 WER。若 2 词参考 `"hello world"` 之后被模型循环插入 4 遍 `"thank you"`，其 WER 是多少？再对 7 字中文参考 `"今天天气非常好"` 与假设 `"今天气非常的好"` 求 CER。

<details>
<summary>💡 提示</summary>

1. 先核对守恒律 $N_C + N_S + N_D = N_{\mathrm{ref}}$ 与 $N_C + N_S + N_I = M_{\mathrm{hyp}}$，防数错增删方向。
2. 4 遍 `"thank you"` 共计 `8` 个插入词，分母仅 `2` 词，WER 毫无 `100%` 封顶！

</details>

<details>
<summary>🔑 关键一步</summary>

精确匹配 `we, clean, speech, on, real, data`（$N_C = 6$）；`test → build`（$N_S = 1$）；漏 `models`（$N_D = 1$）；插 `audio`（$N_I = 1$）。验证 $6+1+1 = 8 = N_{\mathrm{ref}}$，故 $\mathrm{WER} = (1+1+1)/8 = \mathbf{0.3750\ (37.50\%)}$。

</details>

<details>
<summary>✅ 最终答案</summary>

- 静音循环：$N_{\mathrm{ref}} = 2$，$N_I = 4 \times 2 = 8 \implies \mathrm{WER} = 8/2 = \mathbf{4.00\ (400\%)}$。
- 中文 7 字：漏 1 个 `"天"`（$N_D = 1$）、插 1 个 `"的"`（$N_I = 1$），$\mathrm{CER} = 2/7 \approx \mathbf{0.2857\ (28.57\%)}$。

**⚠️ 常见错误陷阱**：误把假设句长度 $M$ 当分母，或以为 WER 最大只能到 `100%`。

</details>

<a id="e15-02"></a>

#### E15-02 `[核心 · 零 GPU 实验]`：Whisper 文本归一化器五大陷阱与单边错配偏差

对 §15.3.2 表中所列全部 5 条英语句对（含 4 处格式差异与 1 处真错 `Boston → Austin`，规范后 33 词），运行 `chapter14_experiments.py` 复现 `E15-02`，对比原始未归一化、基础小写去标点、双边 Whisper 归一化与“仅归一化假设句”四种微平均 WER，并手算口径差。

<details>
<summary>💡 提示</summary>

先看 5 句规范化后总词数（共 33 词，仅 `Boston → Austin` 1 词错），双边 Whisper 归一化必然精确收敛到 $1/33 = 3.03\%$！而一旦单边只改假设句，连原本一样的大写和符号全错位。

</details>

<details>
<summary>🔑 关键一步</summary>

原始未归一化 **`62.50%`** → 基础去标点小写 **`44.12%`** → 双边 Whisper 归一化 **`3.03%`**（精确 $1/33$）→ 单边错配（仅假设归一） **`71.88%`**。

</details>

<details>
<summary>✅ 最终答案</summary>

原始与双边相差 $62.50 - 3.03 = \mathbf{59.47\ \mathrm{pp}}$；单边错配与双边相差 **`68.84 pp`**（四舍五入相减 `68.85 pp`，见图 65(a)）。

**⚠️ 常见错误陷阱**：将作者预先归一化过的假设句喂进使用不同参考归一化规则的本地脚本，凭空制造数十个百分点的幽灵 WER。

</details>

<a id="e15-03"></a>

#### E15-03 `[热身 · 纸笔手算]`：中英混读 MER 对比不安全英文正则与纯字符 CER

先评测语义完全一致的中英混读句 `"我们今天用 Python 跑一个 Transformer 模型，效果很好。"` 与 `"我们今天用 python 跑一个 Transformer 模型, 效果很好"`，对比仅处理 ASCII 标点的英文正则 WER、保留标点的原始 CER 与中英混读 MER。再纸笔手算仅错一个英文词的 `"请打开 Whisper 模型"` $\to$ `"请打开 WavLM 模型"` 的 CER 与 MER。

<details>
<summary>💡 提示</summary>

手算第二句最直观：去空格后 `"请打开Whisper模型"` 共 `5 汉字 + 7 字母 = 12` 字符，把 `Whisper`（7 字母）改成 `WavLM`（5 字母）需 6 步字符编辑；而 MER 下 `"请,打,开,Whisper,模,型"` 仅 `6` 个单元，只错 `1` 个英文词！

</details>

<details>
<summary>🔑 关键一步</summary>

等价句的空格 WER 为 2/5（40.00%）。去空格后 CER 保留大小写与标点，Python 的首字母大小写、全半角逗号、末尾句号缺失各算一次，共 3/33（9.09%）。MER 为 0/16。第二句按空格计为 1/3（33.33%）。

</details>

<details>
<summary>✅ 最终答案</summary>

- 纯字符 CER：总长 $5 + 7 = 12$ 字符，`Whisper → WavLM` 编辑距离为 6（保留首字母 `W`，其余 6 步替换/删除），$\mathrm{CER} = 6/12 = \mathbf{50.00\%}$。
- 标准 MER：总长 $5 + 1 = 6$ 单元，仅替换 1 词，$\mathrm{MER} = 1/6 \approx \mathbf{16.67\%}$。

**⚠️ 常见错误陷阱**：对中英混读语音直接跑 `jiwer` 默认空格 WER 或纯字符 CER，前者把整段汉字糊成 1 个词，后者把长英文词错惩罚 5–10 倍。

</details>

<a id="e15-04"></a>

#### E15-04 `[核心 · 纸笔 + 实验]`：多说话人会议 cpWER 的最小置换搜索

按式 `(15-5)` 评测一段 3 人、共 25 词的会议转写：参考为 `spk_A`: `"let us review the quarterly budget" + "we need faster latency"`（10 词）、`spk_B`: `"i agree with the timeline" + "let us ship on friday"`（10 词）、`spk_C`: `"please check the license audit"`（5 词）。

模型输出中 `spk_0` 实为 `spk_B` 全文、`spk_1` 为 `spk_A` 全文（仅 `"faster"` 误识为 `"lower"`）、`spk_2` 为 `spk_C` 全文。请比较未置换直接按序对齐的 WER（可运行 `E15-04` 验证）与纸笔最小置换 `cpWER`。

<details>
<summary>💡 提示</summary>

3 个说话人共有 $3! = 6$ 种一一对应关系；一眼看出把 `(A, B, C)` 映射到 `(1, 0, 2)` 后，三段拼接文字几乎完全相同，只差 `faster → lower` 这 1 词！

</details>

<details>
<summary>🔑 关键一步</summary>

`spk_A` 硬撞 `spk_0`（10 词几乎全错）、`spk_B` 硬撞 `spk_1`，朴素 WER 虚高至 **`72.00%`**（18/25）。

</details>

<details>
<summary>✅ 最终答案</summary>

最优置换 $\pi^*: \mathrm{spk\_A} \to \mathrm{spk\_1},\ \mathrm{spk\_B} \to \mathrm{spk\_0},\ \mathrm{spk\_C} \to \mathrm{spk\_2}$，总编辑数坍缩至 $N_S = 1, N_D = 0, N_I = 0$，精确得 $\mathrm{cpWER} = 1/25 = \mathbf{4.00\%}$。

**⚠️ 常见错误陷阱**：把说话人日志的聚类编号任意性与语音识别错误混为一谈，导致模型转写明明 96% 准确却被判失败。

</details>

<a id="e15-05"></a>

#### E15-05 `[零 GPU 实验]`：红线一 —— 跨听测面板 MOS 锚点漂移对比同面板配对 CMOS

运行 `chapter14_experiments.py` 复现 `E15-05`（种子 `2026`，`simulate_cross_panel_mos_shift`）：设 5 个语音系统真实质量依次为 $[1.8, 2.5, 3.6, 4.3, 4.7]$，其中 2 号系统（真值 3.6）同时出现在弱锚点面板 $\{0, 1, 2\}$ 与强锚点面板 $\{2, 3, 4\}$ 中，每面板 30 名评委。计算 2 号系统在两面板下的绝对 MOS 均值与跨面板虚幻漂移，并与强锚点面板内配对比较（4 号减 2 号）的 CMOS 均值及 95% 置信半宽对比。

<details>
<summary>💡 提示</summary>

在弱面板 `{1.8, 2.5, 3.6}` 中 2 号是全场冠军，评委会自觉往高处打；在强面板 `{3.6, 4.3, 4.7}` 中 2 号变成全场垫底，评委会自觉往低处打——这正是范围均衡偏置。

</details>

<details>
<summary>🔑 关键一步</summary>

- **绝对 MOS 跨面板漂移**：2 号系统在弱锚点面板录得 **`3.818`**，移入强锚点面板骤降至 **`2.989`**，同一音频凭空产生 **`+0.830` 分**的虚假落差。

</details>

<details>
<summary>✅ 最终答案</summary>

- **同面板配对 CMOS**：4 号减 2 号的配对 CMOS 均值为 **`+1.345`**，95% 置信区间半宽仅 **`±0.091`**，彻底剔除评委个体与面板锚点漂移。

**⚠️ 常见错误陷阱**：把论文 A 测出的 `MOS 4.21` 与论文 B 测出的 `MOS 3.95` 直接相减宣称领先 `0.26` 分。

</details>

<a id="e15-06"></a>

#### E15-06 `[核心 · 纸笔 + 实验]`：红线二 A —— `SIM-o` 与 `SIM-r` 染色膨胀及跨编解码器排位反转

先用式 `(15-6)`～`(15-7)` **纸笔手算**两款编解码器的理论 `SIM-o`、`SIM-r` 与偏置 $\Delta_{\mathrm{SIM}}$：编解码器 A 取 $\alpha = 0.95, \gamma = 0.78, \eta = 0.60, \beta_{\mathrm{col}} = 0.10$，强染色编解码器 B 取 $\alpha = 0.72, \gamma = 0.66, \eta = 0.55, \beta_{\mathrm{col}} = 0.68$。

再运行 `chapter14_experiments.py` 核对 64 维超球面含噪（$\sigma = 0.06$，120 句）实验 `E15-06` 的实测均值，判断是否发生排位反转。

<details>
<summary>💡 提示</summary>

看清式 `(15-7)` 中 `SIM-r` 分子的 **$+\beta_{\mathrm{col}}^2$** 项：编解码器 B 的 $\beta_{\mathrm{col}} = 0.68$，平方高达 **`0.4624`**，几乎与真实音色项 $\alpha\gamma = 0.4752$ 一样大！

</details>

<details>
<summary>🔑 关键一步</summary>

- 编解码器 A：$\mathrm{SIM\text{-}o} = 0.78 / \sqrt{0.78^2+0.60^2+0.10^2} = 0.78/0.9891 = \mathbf{0.7886}$；$\mathrm{SIM\text{-}r} = (0.741 + 0.01)/(0.9552 \times 0.9891) = \mathbf{0.7948}$。
- 编解码器 B：$\mathrm{SIM\text{-}o} = 0.66 / 1.0957 = \mathbf{0.6024}$；$\mathrm{SIM\text{-}r} = (0.4752 + 0.4624)/(0.9904 \times 1.0957) = \mathbf{0.8641}$，理论正偏 $\Delta_{\mathrm{SIM}} = 0.8641 - 0.6024 = \mathbf{+0.2617}$。

</details>

<details>
<summary>✅ 最终答案</summary>

A 实测 `SIM-o = 0.7867 / SIM-r = 0.7911`；B 实测 `SIM-o = 0.6019 / SIM-r = 0.8609`——**发生彻底排位反转（`SIM-r` 错判 B > A）**。

**⚠️ 常见错误陷阱**：做 TTS 竞品对比时直接抄原论文表里的 `SIM` 数值，没核对对方标的是 `SIM-o` 还是 `SIM-r`。

</details>

<a id="e15-07"></a>

#### E15-07 `[零 GPU 实验]`：红线二 B —— DEAF 声学盲区与 AudioJudge 顺序翻转偏置

运行 `chapter14_experiments.py` 复现 `E15-07`（种子 `2026`，200 对样本，`deaf_and_order_bias_audit`）：一是在 DEAF 声学-文本冲突题中设文本主导权重 $w_{\mathrm{text}} = 0.68$，求声学忠实率与文本劫持率；二是在成对质量比较中设首位先验偏置为 $0.42$，求单向评测的首位选中率与准确率，以及执行 $(A, B)$ 与 $(B, A)$ 互换后的翻转率和一致子集准确率。

<details>
<summary>💡 提示</summary>

这里 $w_{\mathrm{text}} = 0.68 > 0.5$，冲突时平均得分偏向文字。每对样本都交换顺序再评一次，只在两次选中同一候选时计入一致子集。即使两次一致，裁判也可能选错。

</details>

<details>
<summary>🔑 关键一步</summary>

- **DEAF 声学-文本冲突审计**：声学忠实率仅 **`16.0%`**（`0.16`），高达 **`84.0%`**（`0.84`）的样本被错误转写文字劫持。

</details>

<details>
<summary>✅ 最终答案</summary>

- **AudioJudge 顺序互换消偏**：单向提交 `(A, B)` 时首位选中率虚高至 **`74.0%`**，原始准确率仅 **`71.0%`**；互换 `(B, A)` 复评后有 **`52.0%`** 出现胜负翻转，将翻转样本记为平局后，双序一致子集的判决准确率跃升至 **`100.0%`**。

**⚠️ 常见错误陷阱**：不做双序互换复评也不跑声学-文本冲突检查，仅凭单向 Audio-LLM 裁判打分就直接放行上线模型。

</details>

<a id="e15-08"></a>

#### E15-08 `[热身 · 纸笔手算]` 重复执行任务的可靠性与填参得分的统计范围

按式 `(15-8)`，设三个任务的单次通话成功率分别固定为 $0.85$、$0.796$ 和 $0.38$。分别计算独立重复四次都成功的概率。再计算第二个任务独立重复八次都成功的概率。另给单工具、带检索和并行任务的填参得分 1.25%、0%、0.29%。求宏平均，并解释为何无法用单工具选择率 99.75% 推算条件成功率。

<details>
<summary>💡 提示</summary>

先把同一概率连乘四次。将结果平方，就得到独立重复八次都成功的概率。

</details>

<details>
<summary>🔑 关键一步</summary>

- 任务 A（$p=0.85$）：$\mathrm{pass}^4 = 0.85^4 = \mathbf{0.5220\ (52.20\%)}$。
- 任务 B（$p=0.796$）：$\mathrm{pass}^4 = 0.796^4 = \mathbf{0.4015\ (40.15\%)}$；独立重复八次得 $\mathrm{pass}^8 = 0.796^8 = \mathbf{0.1612\ (16.12\%)}$。
- 任务 C（$p=0.38$）：$\mathrm{pass}^4 = 0.38^4 = \mathbf{0.0209\ (2.09\%)}$。

</details>

<details>
<summary>✅ 最终答案</summary>

三类任务的填参均值是 $(1.25+0+0.29)/3=0.5133$，单位为百分数。单工具的选择率只覆盖一类任务。用跨任务均值除以它会混淆分母。若要估算条件概率，请在同一批选对工具的查询中，数出参数也填对的查询占比。

每次试验都重新发起一次完整通话。同一通话中的多个话轮共享历史，成功与否可能相互依赖。

</details>

<a id="e15-09"></a>

#### E15-09 `[热身 · 纸笔手算]`：红线三 —— 流式前瞻因果性与帧移归一化 RTF 审计

*跨章螺旋复现：衔接附录 A [E21-08](21_appendix-symbols-math.md#e21-08) 流式 RTF 符号陷阱。*

某滑窗模型帧移 $D_{\mathrm{hop}} = 80\,\mathrm{ms}$、窗长 $D_{\mathrm{win}} = 320\,\mathrm{ms}$（4 倍重叠），单路耗时 $65\,\mathrm{ms}$ 且含 $L_{\mathrm{la}} = 2$ 帧前瞻，多路并发等效单帧耗时按 $T(C) = 65 \times (1 + 0.08(C-1))$ 增长。

请按式 `(15-1)` 纸笔求单路（$C=1$）与 6 路并发（$C=6$）的真实 $\mathrm{RTF}_{\mathrm{hop}}$、算法延迟、是否严格因果及 6 路虚假 $\mathrm{RTF}_{\mathrm{win}}$，并与单帧 $4.4\,\mathrm{ms}$、零前瞻、$D_{\mathrm{hop}} = D_{\mathrm{win}} = 80\,\mathrm{ms}$ 的严格因果 T-Mimi 对比。

<details>
<summary>💡 提示</summary>

1. 算法延迟 $= D_{\mathrm{hop}} \times (1 + L_{\mathrm{la}})$（当前块采集 1 帧 + 未来前瞻 2 帧）。
2. $C=6$ 时多出 $6-1=5$ 路争用，先算 $T(6) = 65 \times (1 + 0.40) = 91.0\ \mathrm{ms}$，再分别除以 $80\ \mathrm{ms}$ 和 $320\ \mathrm{ms}$。

</details>

<details>
<summary>🔑 关键一步</summary>

- 真实 $\mathrm{RTF}_{\mathrm{hop}} = 65 / 80 = \mathbf{0.8125} < 1$；算法延迟 $= 80 \times (1 + 2) = \mathbf{240.0\ \mathrm{ms}}$；因 $L_{\mathrm{la}} = 2 > 0$，**非严格因果**（仅分块流式）。

</details>

<details>
<summary>✅ 最终答案</summary>

- 等效单帧耗时 $T(6) = 65 \times (1 + 0.08 \times 5) = 65 \times 1.4 = 91.0\ \mathrm{ms}$。
- 真实 $\mathrm{RTF}_{\mathrm{hop}} = 91.0 / 80.0 = \mathbf{1.1375} > 1$（必然积压卡顿！）；误除窗长所得虚假 $\mathrm{RTF}_{\mathrm{win}} = 91.0 / 320.0 = \mathbf{0.2844}$（虚压 $4\times$ 制造假达标）。
- 严格因果 `T-Mimi`：$L_{\mathrm{la}} = 0$，真实 $\mathrm{RTF}_{\mathrm{hop}} = 4.4 / 80.0 = \mathbf{0.055}$。

**⚠️ 常见错误陷阱**：算 6 路争用时把系数错写成 $0.08 \times 6$ 而非 $0.08 \times (6-1)$，或把前瞻算法延迟漏算当前块自身的 1 帧采集时长。

</details>

<a id="e15-10"></a>

#### E15-10 `[核心 · 纸笔 + 实验]`：四层开源许可商用闸门实测

设目标部署策略为“商业上线 + 云端 Pipecat 框架 + 年营收 200 万美元”。请依据式 `(15-9)` 的四层最严传播法则与 §15.5 风险原型表（可运行 `chapter14_experiments.py` 核验），逐一审计以下 8 组开源栈的放行（`PASS`）或阻断（`BLOCK`）结论并标出触发层：

`Qwen2.5-Omni-7B`、`Qwen2.5-Omni-3B`、`F5-TTS`、`Qwen3-TTS-12Hz + AudioSeal`、`livekit-turn-detector + silero-vad`、`pipecat-smart-turn-v3 + silero-vad`、`LivePortrait` 与 `NeMo-Parakeet-TDT-0.6B-v2 + NeMo-Sortformer (v1)`。

<details>
<summary>💡 提示</summary>

对每组组件逐一默念四道闸门：“① 代码许可？② 这个具体参数档/版本的权重卡？③ 训练语料有没有 Emilia-NC？④ 默认插件有没有绑定排他框架或 InsightFace？”只要有一格亮红灯就直接 `BLOCK`。

</details>

<details>
<summary>🔑 关键一步</summary>

共触发 **`5` 项阻断（`BLOCK`）**与 **`3` 项放行（`PASS`）**：

- **阻断（5 组）**：① `Qwen2.5-Omni-3B`（L2 权重为 Qwen Research NC）；② `F5-TTS`（L2+L3 继承原版 Emilia NC）；③ Pipecat 中的 `livekit-turn-detector`（L2/L4 限 LiveKit Agents 内使用）；④ `LivePortrait`（L4 内嵌 InsightFace NC）；⑤ 搭旧离线 `Sortformer v1`（L2 非商用，注：升级 `Streaming Sortformer v2/v2.1` 即放行）。

</details>

<details>
<summary>✅ 最终答案</summary>

- **放行（3 组）**：① `Qwen2.5-Omni-7B`（全 Apache-2.0）；② `Qwen3-TTS-12Hz + AudioSeal`（Apache-2.0 + MIT）；③ `pipecat-smart-turn-v3 + silero-vad`（BSD-2 + MIT）。

**⚠️ 常见错误陷阱**：看到 `Qwen2.5-Omni-7B` 可商用，便想当然以为同仓库的 `3B` 也可商用（命中 `L01` 拆分陷阱）。

</details>

<a id="e15-11"></a>

#### E15-11 `[核心 · 纸笔 + 实验]`：许可策略边界扫参 —— 端侧、营收阈值与严格 OSI

依据 §15.5 规则检验四组策略边界切换对合规判定的动态影响（可用 `chapter14_experiments.py` 核验）：（1）商业端侧离线部署下对比 `TEN-VAD` 与 `silero-vad`；（2）对比年营收 300 万美元初创公司与 2,500 万美元企业使用 `LTX-2`（1,000 万美元年营收上限）；（3）严格要求纯 OSI 许可且拒签自定义 AUP 的企业对比 `Gemma 3n` 与 `Gemma 4`；（4）将 `livekit-turn-detector` 移回 LiveKit 框架运行时的判定变化。

<details>
<summary>💡 提示</summary>

注意区分三种输出：`PASS`（零附带限制直接放行）、`WARN`（当前合法但须跟踪营收上限或框架锁定风险）、`BLOCK`（当前即违约禁止上线）。

</details>

<details>
<summary>🔑 关键一步</summary>

1. **端侧离线**：`TEN-VAD` 因禁止端侧部署与反竞业条款判 **`BLOCK`**；纯 MIT 的 `silero-vad` 判 **`PASS`**。

</details>

<details>
<summary>✅ 最终答案</summary>

1. **营收越线**：`LTX-2` 在 300 万美元时为 **`WARN`**（须监测营收红线），升至 2,500 万美元超千万上限立即翻为 **`BLOCK`**。
2. **纯 OSI 政策**：带自定义 AUP 的 `Gemma 3n` 判 **`BLOCK`**；全面 Apache-2.0 的 `Gemma 4`（音频子集）判 **`PASS`**。
3. **切回 LiveKit 运行时**：`livekit-turn-detector` 从跨框架 `BLOCK` 放宽为带框架锁定提示的 **`WARN`**。

**⚠️ 常见错误陷阱**：把许可合规当成一次性入库静态表格，忽视年营收跨过千万美元上限或部署从云端迁往端侧时，原合法组件会自动失效。

</details>

<a id="e15-12"></a>

#### E15-12 `[核心 · 纸笔 + 实验]`：硬约束帕累托选型 —— 实时客服（S1）与离线手机端侧（S2）

按式 `(15-10)` 对两大场景各 6 个候选执行两步选型：先过硬约束闸门，再划掉被严格支配项，最后列出帕累托前沿 $\mathcal{P}^*$（可用 `chapter14_experiments.py` 核验）：

场景 S1 和 S2 的数值与准入标记均为练习假设。只按题设练习筛选。各产品并未在同一批通话中取得这些分数，不能据此给产品排名。

- **场景 S1**：硬约束为商业合规、TTFA $\le 400\,\mathrm{ms}$、成本 $\le \$0.08$/分、任务 $\ge 70$；优化延迟 $\downarrow$、成本 $\downarrow$、任务 $\uparrow$。候选（本题假设的 10 轮输入）：① `gemini-4-live`（商、390 ms、0.029、79.6）；② `gpt-live-1.1`（商、320 ms、0.058、81.7）；③ `gpt-realtime-2.1-uncached`（商、340 ms、0.152、76.0）；④ `SelfHost-vLLM-Omni-FP8`（商、234 ms、0.006、74.0）；⑤ `Cascaded-PSTN`（商、580 ms、0.040、78.0）；⑥ `Freeze-Omni-Local`（非商、280 ms、0.010、68.0）。
- **场景 S2**：硬约束为商业合规、纯离线、内存 $\le 3.0\,\mathrm{GiB}$、单块 $\le 100\,\mathrm{ms}$；优化内存 $\downarrow$、单块 $\downarrow$、质量 $\uparrow$。候选：① `Gemma-3n-E2B-LiteRT`（商/离、2.0 GiB、49 ms、82）；② `Gemma-4-Edge-INT4`（商/离、2.6 GiB、55 ms、86）；③ `Sherpa-Parakeet+Kokoro82M`（商/离、0.9 GiB、28 ms、78）；④ `MiniCPM-o-4.5-Q4`（商/离、6.5 GiB、85 ms、89）；⑤ `Qwen2.5-Omni-3B-Mobile`（非商/离、2.4 GiB、60 ms、80）；⑥ `Cloud-Gemini-Live`（商/云、0.1 GiB、390 ms、92）。

<details>
<summary>💡 提示</summary>

先拿红笔划掉任意一条硬约束没过的候选（每组各划掉 3 个），然后两两对比剩下 3 个方案的三项指标，看有没有谁在所有三项上都输给另一个人。

</details>

<details>
<summary>🔑 关键一步</summary>

- **场景 S1**：第一步闸门淘汰 **`3` 项**——`gpt-realtime-2.1-uncached`（成本 `0.152 > 0.08`）、`Cascaded-PSTN`（延迟 `580 > 400`）、`Freeze-Omni-Local`（非商且任务 `68 < 70`）。SelfHost 最快且成本最低，GPT 任务分最高。Gemini 的成本低于 GPT，任务分高于 SelfHost。它没有单项第一，仍不被另两项支配，三者都进入前沿 $\mathcal{P}^*$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **场景 S2**：第一步闸门淘汰 **`3` 项**——`MiniCPM-o-4.5-Q4`（`6.5 > 3.0 GiB`）、`Qwen2.5-Omni-3B-Mobile`（非商）、`Cloud-Gemini-Live`（非离线且延迟超限）。剩余 3 项构成严格递增的内存-质量阶梯（`Sherpa 0.9G/78` → `Gemma-3n 2.0G/82` → `Gemma-4 2.6G/86`），全部进入前沿 $\mathcal{P}^*$。

**⚠️ 常见错误陷阱**：误把“虽然有一项最弱、但综合加权分高”的 `Cloud-Gemini-Live` 或 `MiniCPM-o 6.5 GiB` 放进 3 GiB 离线手机候选中。

</details>

<a id="e15-13"></a>

#### E15-13 `[核心 · 纸笔 + 实验]`：硬约束帕累托选型 —— 商用多语配音（S3）与私有会议转写（S4）

按式 `(15-10)` 审计以下两大场景各 6 个候选系统，区分硬约束淘汰项、被严格支配项与帕累托前沿 $\mathcal{P}^*$（可用 `chapter14_experiments.py` 核验）：

- **场景 S3**：硬约束为商用合规、EN WER $\le 2.20\%$、ZH CER $\le 1.30\%$；优化 EN $\downarrow$、ZH $\downarrow$、TTFA $\downarrow$。候选：① `Qwen3-TTS-12Hz-1.7B`（商、1.24%、0.77%、101 ms）；② `CosyVoice-3-RL`（商、1.45%、0.71%、150 ms）；③ `48 kHz 连续流匹配候选`（脚本中记作 `VoxCPM2-48kHz`；商、1.84%、0.97%、180 ms）；④ `F5-TTS-Emilia`（非商、1.83%、1.56%、320 ms）；⑤ `Voxtral-4B-TTS`（非商、1.60%、1.10%、140 ms）；⑥ `CosyVoice-2`（商、2.57%、1.45%、150 ms）。
- **场景 S4**：硬约束为商用合规、本地私有化、Open ASR 八集 WER $\le 7.50\%$；优化 WER $\downarrow$、RTFx $\uparrow$。候选：① `Qwen3-ASR-1.7B+Pyannote-MIT`（商/本地、八集 WER 与 RTFx 均待测）；② `Canary-Qwen-2.5B+Pyannote-MIT`（商/本地、5.63%、418.28×）；③ `Parakeet-TDT-0.6B-v2+Pyannote-MIT`（商/本地、6.05%、3386.02×）；④ `Whisper-large-v3+Pyannote-MIT`（商/本地、7.44%、145.51×）；⑤ `Parakeet-v2+Sortformer-NC`（非商/本地、6.05%、2800×）；⑥ `GPT-4o-Transcribe-Cloud`（商/云端、5.80%、500×）。

<details>
<summary>💡 提示</summary>

本题重点演练**第二步“严格支配淘汰”**：过了硬约束的方案仍可能因为“每一项指标都比某个对手差”而被划掉（看看 S3 的第 ③ 项，以及 S4 的第 ④ 项！）。

</details>

<details>
<summary>🔑 关键一步</summary>

- **场景 S3**：硬约束淘汰 **`3` 项**（`F5-TTS-Emilia` 与 `Voxtral-4B-TTS` 非商用，`CosyVoice-2` 英中双超限）。剩余 3 项中，第 ③ 项 48 kHz 连续流匹配候选（`1.84%, 0.97%, 180 ms`）在三个维度上全部劣于 `Qwen3-TTS-12Hz-1.7B`（`1.24%, 0.77%, 101 ms`）与 `CosyVoice-3-RL`（`1.45%, 0.71%, 150 ms`）而被严格支配淘汰，故三维帕累托前沿为 **`Qwen3-TTS-12Hz-1.7B` 与 `CosyVoice-3-RL`**（注：仅当业务显式追加“原生 48 kHz 带宽”作为第 4 维时，该候选方能入列）。

</details>

<details>
<summary>✅ 最终答案</summary>

- **场景 S4**。先排除云端与不满足题设授权要求的两项。Qwen3-ASR 缺少同口径的 WER 与 RTFx，无法确认是否满足八集错率约束。其余三项通过。Canary 和 Parakeet v2 都支配 Whisper，构成前沿。只比 WER 时，Canary 的 5.63% 最低。

**⚠️ 常见错误陷阱**：跳过两两严格支配检查，把所有通过硬约束闸门的可行候选都误当成帕累托最优前沿。

</details>

<a id="e15-14"></a>

#### E15-14 `[★ 进阶 · 零 GPU 实验]`：Bradley-Terry 极大似然与 200 次自助法 95% 置信区间

运行 `chapter14_experiments.py` 复现 `E15-14`（种子 `2026`）：在 6 模型、共 600 场（每对 40 场）的盲听竞技场数据上，设真实实力 $\boldsymbol{\beta} = [1.10, 0.42, 0.35, -0.15, -0.62, -1.10]$，其中模型 1 与模型 2 刻意接近。按式 `(15-11)`～`(15-15)` 以阻尼牛顿法求无正则 MLE 及其梯度无穷范数，再执行 200 次非参数自助法重采样，给出各模型 Elo 评分与 95% CI 宽度，比较第 1、2 名与第 2、3 名各自的区间，说明仅凭区间是否重叠能否判定分差显著。

<details>
<summary>💡 提示</summary>

先按式 `(15-12)` 心算真实 Elo 差距：$400 / \ln 10 \approx 173.72$，故榜首与次名真差 $(1.10 - 0.42)\times 173.72 \approx 118$ 分，而模型 1 与模型 2 真差仅 $0.07 \times 173.72 \approx 12$ 分。有限样本下，估计分差和区间端点都会随抽样改变。

</details>

<details>
<summary>🔑 关键一步</summary>

- **收敛精度**：阻尼牛顿法中心化梯度无穷范数达 **`1.18e-14`**，满足 KKT 一阶最优条件。

</details>

<details>
<summary>✅ 最终答案</summary>

- **6 模型 Elo 估值与 CI 宽度**：Elo 依次为 **`[1177.3, 1051.6, 1068.0, 980.9, 891.8, 830.4]`**（有限样本下模型 2 略反超模型 1）；200 次自助法 95% CI 宽度为 `[91.0, 84.8, 84.8, 92.8, 88.9, 89.2]`。
- **区间判读**。第 1、2 名（`1177.3`、`1068.0`）差 `109.3` 分，各自区间分离。第 2、3 名（`1068.0`、`1051.6`）差 `16.4` 分，各自区间重叠。仅凭重叠无法判定统计并列。对预先指定的一对模型，逐轮相减后看分差的 95% 区间是否包含零。

**⚠️ 常见错误陷阱**：看到竞技场榜单高出 10–15 分就宣称 SOTA 突破，无视两者的 95% CI 宽度高达 ~85 分。

</details>

<a id="e15-15"></a>

#### E15-15 `[★ 进阶 · 零 GPU 实验]`：代理指标校准曲线与近真人高保真天花板秩反转

运行 `chapter14_experiments.py` 复现 `E15-15`：在横跨低质声码器至真人参考（模拟 MOS `2.45～4.65`）的八个合成样本上，比较单轴预测器 UTMOS 与多轴分布指标 TTSDS2 与人类 MOS 的 Spearman $\rho_S$ 及 UTMOS 线性校准 RMSE；再将视野聚焦至 MOS 超过 `4.0` 的前 4 名高保真子集（见 §15.7.2 对照表），重算两者的 $\rho_S$ 与 Kendall $\tau_a$。

<details>
<summary>💡 提示</summary>

把全区间 8 系统看成一条先升后降的抛物线：低分段（2.45 → 4.0）单调上升把全局 $\rho_S$ 拉到了 `0.76`，但一放大右上角真正决胜的前 4 名，曲线向下掉头，秩相关瞬间翻成 `-1.0`！

</details>

<details>
<summary>🔑 关键一步</summary>

- **全 8 系统区间**：UTMOS 全局 $\rho_S = \mathbf{0.7619}$（线性校准 RMSE `0.2324`）；`TTSDS2` 高达 $\rho_S = \mathbf{0.9762}$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **Top-4 高保真区间（`4.06～4.65`）**：过度平滑合成在 UTMOS 拿 `4.38`（真人仅 `4.18`），导致 UTMOS 彻底逆序：$\rho_S = \mathbf{-1.0}$、$\tau_a = \mathbf{-1.0}$，校准 RMSE 恶化至 **`0.3051`**；同期 `TTSDS2` 维持 $\rho_S = \mathbf{+1.0}$。

**⚠️ 常见错误陷阱**：拿全局相关性 `0.76` 当免死金牌，把单轴 UTMOS 直接塞进高保真 TTS 的 RL 奖励函数，结果把模型越调越呆板。

</details>

<a id="e15-16"></a>

#### E15-16 `[★ 进阶 · 纸笔 + 实验]`：减偏 $\mathrm{FAD}_\infty$ 外推与秩亏协方差半正定截断

在 $d = 12$ 维高斯嵌入空间中，参考分布为 $\mathcal{N}(\mathbf{0}, \mathbf{I}_{12})$，生成分布在前 4 维施加均值偏移 $\Delta\mu = 0.5$ 与标准差 $\sigma_g = 1.25$（其余 8 维与参考一致）。先按式 `(15-16)` 与 1D 退化直觉**纸笔手算**理论真值 FAD；再运行 `chapter14_experiments.py` 复现 `E15-16`，比较 $n = 40$ 与 $n = 800$ 下的小样本 FAD、$1/n \to 0$ 外推 $\mathrm{FAD}_\infty$（式 `(15-17)`）及 $n = 8 < d$ 秩亏稳定值。

<details>
<summary>💡 提示</summary>

各维独立是对角协方差阵，因此 12 维 FAD 恰好就是 12 个一维公式 $(\mu_r - \mu_g)^2 + (\sigma_r - \sigma_g)^2$ 直接相加！后 8 维全相等贡献 `0`，只需算前 4 维乘以 `4`。

</details>

<details>
<summary>🔑 关键一步</summary>

前 4 维每维贡献 $0.5^2 + (1.0 - 1.25)^2 = 0.25 + 0.0625 = 0.3125$，4 维合计：

$$\mathrm{FAD}_{\mathrm{true}} = 4 \times 0.3125 = 1.00 + 0.25 = \mathbf{1.2500}$$

</details>

<details>
<summary>✅ 最终答案</summary>

- 朴素小样本：$n = 40$ 时虚高至 **`3.9252`**（正偏 `+2.6752`，误差超 200%）；$n = 800$ 仍残留 `1.4647`。
- $1/n$ 线性外推（$n \in \{100, 160, 250, 400, 800\}$）：拟合优度 $R^2 = \mathbf{0.9975}$，$\mathrm{FAD}_\infty = \mathbf{1.3058}$，将绝对误差压缩 98% 至仅 **`0.0558`**。
- 极端秩亏（$n = 8 < 12$）：对称化半正定截断吸收 `-8.08e-16` 浮点微负特征值，稳定输出实数 **`12.1162`**。

**⚠️ 常见错误陷阱**：误把标准差 `1.25` 当方差直接代进 `(1 - 1.25)^2` 而不核对题目给的是方差还是标准差——本题给的就是标准差 $\sigma_g = 1.25$（方差 $1.5625$）。

</details>

---

## 原始资料与延伸阅读

> 下方精选本章 20 篇核心基石文献供精读；全书 88 项语料/基准、完整 251 仓许可索引与 arXiv 勘误库统一归档于研究手册 [**`HB-06`**](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)。

1. Srivastav, V. et al. (2025). *Open ASR Leaderboard: Towards Reproducible and Transparent Multilingual and Long-Form Speech Recognition Evaluation*. [arXiv:2510.06961](https://arxiv.org/abs/2510.06961).
2. Shi, X. et al. (2026). *Qwen3-ASR Technical Report*. [arXiv:2601.21337](https://arxiv.org/abs/2601.21337); Kingsbury, B. et al. (2026). *IBM Granite 5.0 TurboCTC*. [arXiv:2609.20104](https://arxiv.org/abs/2609.20104).
3. Xu, K.-T. et al. (2026). *FireRedASR2S Technical Report*. [arXiv:2603.10420](https://arxiv.org/abs/2603.10420).
4. Anastassiou, P. et al. (2024). *Seed-TTS: A Family of High-Quality Versatile Speech Generation Models*. [arXiv:2406.02430](https://arxiv.org/abs/2406.02430).
5. Du, Z. et al. (2025). *CosyVoice 3 (CV3-Eval)*. [arXiv:2505.17589](https://arxiv.org/abs/2505.17589); Hu, H. et al. (2026). *Qwen3-TTS*. [arXiv:2601.15621](https://arxiv.org/abs/2601.15621).
6. Minixhofer, C. et al. (2025). *TTSDS2: Resources and Benchmark for Evaluating Text-to-Speech Systems*. [arXiv:2506.19441](https://arxiv.org/abs/2506.19441).
7. Manku, R. R. et al. (2025). *EmergentTTS-Eval*. [arXiv:2505.23009](https://arxiv.org/abs/2505.23009); Tjandra, A. et al. (2025). *Meta Audiobox Aesthetics*. [arXiv:2502.05139](https://arxiv.org/abs/2502.05139).
8. Défossez, A. et al. (2024). *Moshi & Mimi*. [arXiv:2410.00037](https://arxiv.org/abs/2410.00037); Gong, Y. et al. (2026). *MOSS-Audio-Tokenizer*. [arXiv:2602.10934](https://arxiv.org/abs/2602.10934).
9. Wu, H. et al. (Meta, 2026). *T-Mimi: A Transformer-based Mimi Decoder for Real-Time On-Phone TTS*. [arXiv:2601.20094](https://arxiv.org/abs/2601.20094).
10. He, H. et al. (2024/2025). *Emilia & Emilia-YODAS*. [arXiv:2407.05361](https://arxiv.org/abs/2407.05361), [arXiv:2501.15907](https://arxiv.org/abs/2501.15907).
11. Sakshi, S. et al. (2024). *MMAU*. [arXiv:2410.19168](https://arxiv.org/abs/2410.19168); Kumar, S. et al. (2025). *MMAU-Pro*. [arXiv:2508.13992](https://arxiv.org/abs/2508.13992); Ma, Z. et al. (2025). *MMAR*. [arXiv:2505.13032](https://arxiv.org/abs/2505.13032).
12. Yang, C.-K. et al. (2025). *SAKURA*. [arXiv:2505.13237](https://arxiv.org/abs/2505.13237); Zhao, F. et al. (2026). *HalluAudio*. [arXiv:2604.19300](https://arxiv.org/abs/2604.19300).
13. Lin, G.-T. et al. (2025/2026). *Full-Duplex-Bench v1–v3*. [arXiv:2503.04721](https://arxiv.org/abs/2503.04721), [arXiv:2510.07838](https://arxiv.org/abs/2510.07838), [arXiv:2604.04847](https://arxiv.org/abs/2604.04847).
14. Jain, D. et al. (2025). *VoiceAgentBench*. [arXiv:2510.07978](https://arxiv.org/abs/2510.07978); Ray, S. et al. (2026). *$\tau$-Voice*. [arXiv:2603.13686](https://arxiv.org/abs/2603.13686).
15. Ye, J. et al. (2026). *VoiceGiraffe*. [arXiv:2605.27976](https://arxiv.org/abs/2605.27976); Gosai, A. et al. (2025). *Audio MultiChallenge*. [arXiv:2512.14865](https://arxiv.org/abs/2512.14865).
16. Li, C. et al. (2026). *URGENT 2026 Speech Enhancement Challenge*. [arXiv:2601.13531](https://arxiv.org/abs/2601.13531); Wang, X. et al. (2026). *ASVspoof 5*. [arXiv:2601.03944](https://arxiv.org/abs/2601.03944).
17. Kilgour, K. et al. (2019). *Fréchet Audio Distance*. [arXiv:1812.08466](https://arxiv.org/abs/1812.08466); Gui, A. et al. (2024). *`fadtk`*. [arXiv:2311.01616](https://arxiv.org/abs/2311.01616).
18. Manakul, P. et al. (2025). *AudioJudge*. [arXiv:2507.12705](https://arxiv.org/abs/2507.12705); Xiong, J. et al. (2026). *DEAF*. [arXiv:2603.18048](https://arxiv.org/abs/2603.18048); Jeon, J. et al. (2026). *ParaPairAudioBench*. [arXiv:2606.24648](https://arxiv.org/abs/2606.24648).
19. Geng, M. et al. (2026). *Qwen2-Audio Quantization Case Study*. [arXiv:2609.26823](https://arxiv.org/abs/2609.26823); Osakuade, O. & King, S. (2026). *Lexical Tone is Hard to Quantize*. [arXiv:2604.07467](https://arxiv.org/abs/2604.07467).
20. Medennikov, I. et al. (2025). *Streaming Sortformer*. [arXiv:2507.18446](https://arxiv.org/abs/2507.18446); Plachouras, C. et al. (2026). *BEANS-Next*. [arXiv:2610.10663](https://arxiv.org/abs/2610.10663).
