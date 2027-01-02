# 第 44 章 · 音频数据工程全景、双轨清洗漏斗与多语大规模 ASR 语料库

🌐 **简体中文** ｜ [English](../chapters_en/44_corpora-multilingual-asr-translation.md)

> **卷五开篇专章定位**：作为《卷五 · 音频语料体系、评测基准与多模型难例剖析》的首章，本章承接卷一至卷四关于编码器、声纹分离、全模态骨干与后训练算法的系统推导，将视角拉回决定模型能力下限的物理源头——**音频语料工程与工业标注原件**。本章完整拆解 `schema/datasets_benchmarks_ssot.json` 中归口本篇的 **34 个核心精讲语料**（覆盖英语/多语 ASR、中文普通话与吴/粤/川/闽方言、码切、老幼/耳语特殊人群、声学前端增强、远场会议、说话人声纹与视听 AVSR），并就近逐字段剖析 **9 类真实工业标注标本**（`SPEC-01` 至 `SPEC-06`、`SPEC-08`、`SPEC-17` 与 `SPEC-18`）。
>
> - **双人群分流导读（`Skip-to-Delta`）**：已具备传统 Kaldi 或语音识别数据准备经验的工程师，可快速浏览 §44.1 的基础硬件阶梯，直奔 **§44.1.2（Track-T 与 Track-S 六维清洗分水岭）**、**§44.3（中文四大方言、双口径码切与老幼/耳语语料）** 及 **§44.4（远场会议 `SOT <sc>` 与 `RTTM` 互补边界）**；刚开始搭建首个语音实验环境的新手，建议按 §44.1.1 的 `Level 0` 至 `Level 4` 阶梯从 `AISHELL-1`、`LibriSpeech` 与 `ASCEND` 起步，边读边对照随仓原件检查字段含义。
> - **参考阅读预算**：速览数据体检方法论与 34 语料全景 `25 分钟` ｜ 精读 9 类工业标注逐字段解析与公式手算 `70 分钟` ｜ 在浏览器打开 `Sim-21` 标注透视镜并核对本地标本原件 `35 分钟`。
> - **跨章接力棒**：前端增强与多模态骨干架构决定了音频大模型的能力上限，但训练语料的声学分布、标注洁净度与许可边界决定了产品落地的真实下限。本章先攻克“听清人说话、辨别方言人群与分清多说话人”的 34 个核心语料与 9 类经典标注；下一章（[第 30 章](47_corpora-tts-paralinguistics-fullduplex.md)）将接续覆盖通用声景、音乐、副语言、全双工、偏好对齐与安全防伪的 26 个核心语料与剩余 12 类现代标注，合并闭环全书 60 个精讲语料、144 个全库有效语料索引与全部 21 类工业标注标本。
> - **配套零 GPU 资产**：全库 144 语料与 125 有效基准机读单源 [`schema/datasets_benchmarks_ssot.json`](../schema/datasets_benchmarks_ssot.json)，全部 21 份工业标注原件清单 [`assets/annotations/specimens/SPECIMENS_MANIFEST.json`](../assets/annotations/specimens/SPECIMENS_MANIFEST.json)，离线交互工具 [**Sim-21：Token 打包、损失掩码与 21 类标注格式透视镜**](../assets/readme/lab/sim21_token_packing_mask_formats.html)、[**Sim-09：多阶段数据配比与反遗忘仿真器**](../assets/readme/lab/sim09_data_mix_replay.html) 与 [**Sim-12：WER / CER / MER 文本归一化差分器**](../assets/readme/lab/sim12_wer_cer_mer_diff.html)。

在音频大模型工程一线，最容易耗费数周算力却毫无产出的失误，往往不是网络结构写错了哪一层，而是训练前没有打开原始标注文件看一眼。先看两处刚入门就能 30 秒感知的真实反差：第一处发生在多麦会议室——同样一句 `"So we should keep the budget under fifty thousand"`，在 `AMI` 会议语料的近讲耳麦通道里齿音清晰、底噪极低，而在距离发言人两米的桌面远场阵列通道里，早期混响和隔壁参会者的插话叠在一起；如果写数据加载脚本时，把 `RTTM` 日志第 5 列的**持续时长** `2.380` 误当成**结束时刻**去切音频，整段会议就会因为“结束时间早于起始时间 `354.750`”被静默切空。第二处发生在数据规模核算——某个公开语料首页写着标称 `1,000` 小时，等团队真正拉完链接、滤掉失效视频、踢除对齐低置信度样本、剔除多人重叠并跨库去重后，实际能送进模型更新梯度的有效语音往往只剩 `100` 小时左右，整整缩水了一个数量级。

> **最小操作指标盒（与全书评测基准及 `datasets_benchmarks_ssot.json` 同口径）**
>
> - **有效可训留存率（$\eta_{\mathrm{eff}} \uparrow$）**：清洗、对齐与去重后的实际有效小时数 $H_{\mathrm{eff}}$ 与标称小时数 $H_{\mathrm{nom}}$ 之比；凡涉及多子集或弱标抓取的语料，均须并列汇报标称时长与有效时长双口径。
> - **词错率 / 字错率 / 混合错误率（$\mathrm{WER} / \mathrm{CER} / \mathrm{MER} \downarrow$）**：英语等空格分词语言用 `WER`，中文/泰语等无空格语言用 `CER`，中英夹杂语码转换统一用 `MER`（汉字按字、英文按词计入同一分母）；同时须双报归一化版与保留标点大小写的正字法版。
> - **说话人日志错误率（$\mathrm{DER} \downarrow$）**：由漏检（Miss）、虚警（False Alarm）与说话人混淆（Confusion）三项时长之和除以参考总语音时长构成；对比不同系统时须明示容差带 `collar`（如 `0.0 s` 还是 `0.25 s`）以及是否计入重叠语音。
> - **四层许可纯文字分级**：每套语料均区分代码、权重、原始音频与标注条款四层归属，统一用 `[商用绿灯]`（Apache-2.0 / MIT / CC0 / CC BY 4.0 等明确可商）、`[条件黄灯]`（CC BY-SA 传染条款或数据源需逐条核权）与 `[非商红灯]`（CC BY-NC / LDC 付费门控 / 学术专用协议）三档纯文字标明。

### 本章核心符号速查

| 符号 | 含义与工程直觉 | 首次出现 |
|---|---|---|
| $H_{\mathrm{nom}}, H_{\mathrm{eff}}, \eta_{\mathrm{eff}}$ | 语料标称时长、有效可训时长与有效留存率 | §44.1.1 |
| $\eta_{\mathrm{alive}}, \eta_{\mathrm{align}}, \eta_{\mathrm{clean}}, \eta_{\mathrm{dedup}}$ | 链接存活率、对齐通过率、洁净过滤率与跨库去重留存率 | §44.1.1 |
| $\mathrm{MER}, N_S, N_D, N_I$ | 中英语码转换混合错误率及替换、删除、插入错误数 | §44.3.2 |
| $\Delta_{\mathrm{bias}}, \mathrm{FBR}$ | 热词偏置带来的实体词错降幅与正常词误触发率 | §44.3.4 |
| $T_{\mathrm{miss}}, T_{\mathrm{fa}}, T_{\mathrm{conf}}, T_{\mathrm{ref}}$ | 说话人日志漏检、虚警、混淆时长与参考总发言时长 | §44.4.1 |
| $f_{\mathrm{start}}, f_{\mathrm{end}}, h_{\mathrm{ms}}$ | 帧级 VAD 起止帧编号与帧移步长（常用 `20 ms`） | §44.4.2 |
| $f_s, f_{\mathrm{vid}}, N_{\mathrm{samp}}, \Delta t_{\mathrm{av}}$ | 音频采样率、视频帧率、每帧精确采样点数与音画时间偏移 | §44.4.4 |

---

<a name="sec-44-1"></a>

## 44.1 音频数据工程方法论、标称衰减账与双轨清洗分水岭

在把上万小时音频灌进 GPU 集群之前，成熟的语音工程团队都会先做一遍只需 10 分钟的“七维数据体检”，把潜在的采样率陷阱、标注单位错位、跨划分泄露与许可传染挡在预处理管线之外。

<a name="sec-44-1-1"></a>

### 44.1.1 七维体检框架、标称到有效衰减账与五级上手阶梯

面对任何一份陌生语料，先不要急着写训练循环，而是按七个固定问题依次抽查：① **一手溯源与固定版本**：核对论文官方页、OpenSLR 编号或 LDC 目录号，记录拉取日期与切分版本，避免把跨版本的统计表拼在一起；② **标称与有效双口径及声学规格**：确认采样率（`8 kHz` 电话窄带、`16 kHz` 标准语音还是 `24/48 kHz` 宽带）、声道数、有损编码类型（MP3/Opus 会削掉高频泛音）及有效语音占比；③ **采集工艺与对齐管线**：分清录音棚朗读、自然对话、众包手机还是视频硬字幕 OCR 抓取；④ **标注粒度光谱**：明确它停留在片段级弱标、全大写无标点句级转写、正字法带标点转写、词/音素级强制对齐还是帧级多说话人重叠日志；⑤ **原件字段解码**：随机抽读 20 行原始元数据，亲自验证时间列究竟是起止时刻 `(start, end)` 还是起点加时长 `(start, duration)`；⑥ **基因缺陷与泄露排查**：排查同说话人跨划分泄露、重复文件 ID 与背景乐污染；⑦ **四层许可核查**：分别查看采集脚本、官方权重、原始音源与人工标注的独立协议，防止因为某一层附带非商或传染条款导致整套商用模型返工。

![图 29-1（29-SVG-1）：语音识别、中文方言、多说话人与视听 34 核心语料及 9 类工业标注全景地图](../figures/svg/svg_v3_v5_01_corpora_dialects_9annos.svg)

*图 29-1（29-SVG-1）采用左右两栏纵览本章 34 个精选语料与 9 类工业标注标本：左栏 A 呈现多语通用 ASR、方言/老幼/耳语与远场会议/声纹/AVSR 三类主力语料族的四维菱形雷达图，以及 `T1=21 / T2=13` 分组与 `绿 14 / 黄 7 / 红 13` 许可速查；右栏 B 以 3×3 网格逐一解剖 `01/02/03/04/05/06/08/17/18` 共 9 类工业标注标本，并在底部总结 Collar 与重叠丢标、采样率舍入漂移、排序反转与延时漏计三大时间戳边界陷阱。*

很多初学者第一次看到公开语料页面写着“数万小时”时，容易直接按标称值估算自己的训练周期和磁盘配额。在真实的大规模音频管线里，有效可训时长 $H_{\mathrm{eff}}$ 与标称抓取时长 $H_{\mathrm{nom}}$ 之间隔着四道连乘衰减关卡：

$$
\eta_{\mathrm{eff}} = \frac{H_{\mathrm{eff}}}{H_{\mathrm{nom}}} = \eta_{\mathrm{alive}} \cdot \eta_{\mathrm{align}} \cdot \eta_{\mathrm{clean}} \cdot \eta_{\mathrm{dedup}}
\tag{44-1}
$$

式中 $H_{\mathrm{nom}}$ 为语料发布的标称总小时数，$H_{\mathrm{eff}}$ 为最终进入训练器的有效语音小时数，$\eta_{\mathrm{alive}} \in (0, 1]$ 为外部视频或音频链接的当前存活率，$\eta_{\mathrm{align}} \in (0, 1]$ 为强对齐置信度过关留存率，$\eta_{\mathrm{clean}} \in (0, 1]$ 为去除静音、重度背景乐或重叠人声后的洁净留存率，$\eta_{\mathrm{dedup}} \in (0, 1]$ 为声学指纹与文本跨库去重后的唯一留存率。

做一个 10 秒就能口算的极小算例：假设某网络视频爬取语料标称 $H_{\mathrm{nom}} = 1{,}000\ \mathrm{h}$，三年后外部链接存活率 $\eta_{\mathrm{alive}} = 0.8$（剩 `800 h`），强对齐置信度筛选通过率 $\eta_{\mathrm{align}} = 0.5$（剩 `400 h`），面向发声合成轨道切除背景乐与多人重叠后的洁净率 $\eta_{\mathrm{clean}} = 0.5$（剩 `200 h`），再与其他开源库做跨库去重留存 $\eta_{\mathrm{dedup}} = 0.5$，最终有效留存率 $\eta_{\mathrm{eff}} = 0.8 \times 0.5 \times 0.5 \times 0.5 = 0.10$，有效可训音频仅剩 **`100 h`**。退化边界检验也很直白：当语料属于自托管无损录音棚采集、全部人工精校且无跨库重复时，四项因子均趋近 `1.0`，$\eta_{\mathrm{eff}} \to 1.0$；只要其中任意一道关卡崩溃（例如外链全失效 $\eta_{\mathrm{alive}} \to 0$），有效时长便直接归零。

为了防止初学者一上来就被数 TB 的百万小时语料劝退，下表给出按个人算力与磁盘预算分层的 `Level 0` 至 `Level 4` 五级上手阶梯，方便读者对号入座：

| 阶梯档位 | 适用硬件与磁盘预算 | 本章推荐起步语料 | 典型训练/评测目标 | 工程劝退与边界提示 |
|---|---|---|---|---|
| **Level 0** | 零 GPU 笔记本 / `< 500 MiB` | `ASCEND`（10.62 h）、`AMI` 单场切分 | 跑通数据读取、`MER` 计算与 `RTTM` 解析 | 不可用 10 小时微库训练从头收敛的通用大模型 |
| **Level 1** | 消费级单卡 / `1–20 GiB` | `AISHELL-1`、`LibriSpeech-100`、`ChildMandarin`、`SeniorTalk` | 跑通端到端 ASR 微调、方言/老幼专项评测 | 棚录干净集指标饱和，不可直接外推真实噪声现场 |
| **Level 2** | 单卡 `1×A800-80GB` / `20–300 GiB` | `MUSAN` + `RIRS_NOISES` + `AMI` 全集 + `AISHELL-4/5` + `LibriMix` | 多麦会议分离、远场抗噪、唤醒词与 AVSR 融合 | 单卡已足够完成大多数科研复现与垂域 LoRA 微调 |
| **Level 3** | 8 卡团队节点 / `300 GiB–5 TiB` | `LibriHeavy`、`WenetSpeech`、`GigaSpeech v1`、`VoxCeleb2`、`KeSpeech` | 中大型多语/方言 ASR 基座与声纹大模型训练 | 须改用 `Lhotse` 或分片顺序读，避免百万小文件压垮 I/O |
| **Level 4** | 多机集群 / `> 5 TiB` | `YODAS v3`、`VoxPopuli`、`WenetSpeech-Yue/Wu/Chuan` 联合池 | 百万小时自监督或全模态多语底层预训练 | 跨库声学去重与四层许可隔离必须在入池前自动化完成 |

<a name="sec-44-1-2"></a>

### 44.1.2 Track-T（理解轨）与 Track-S（发声轨）的六维工程分水岭

在全模态语音大模型里，初学者最常犯的结构性错误，是用同一套预处理流水线清洗一份语料，然后同时拿去训练“听懂世界”的 Thinker 理解轨（**Track-T**）和“开口说话”的 Talker / TTS / Codec 发声轨（**Track-S**）。这两条轨道对声学物理属性的要求在六个维度上几乎完全相反：

![图 29-2（原图 SVG-11）：Track-T 理解轨与 Track-S 发声轨双路清洗漏斗与质量门控分流示意](../figures/svg/svg_ch11_data_funnel.svg)

*图 29-2（原图 SVG-11）直观展示同一批原始野外音频如何在入口处分岔：上方 Track-T 保留适度混响、背景噪与自然抢话重叠以锻造抗噪听力；下方 Track-S 则通过人声分离、重叠切除与 `DNSMOS` 严苛筛选，将原始时长压至高纯度单人清声，防止合成器学出金属底噪与双声鬼影。*

| 对比维度 | Track-T（ASR / 理解 / 日志轨） | Track-S（Talker / TTS / Codec 发声轨） | 跨轨混用的典型工程故障 |
|---|---|---|---|
| **有效带宽下限** | `16 kHz` 已覆盖核心语音频段（`8 kHz` 电话仅作窄带鲁棒增广） | 至少 `24 kHz`，高保真音乐/声码器要求 `44.1 / 48 kHz` | 把 `8 kHz` 电话语料直接混入 `24 kHz` 发声训练，模型会输出发闷截断的“罐头音” |
| **背景噪与混响** | 高价值资产，须主动保留并叠加 `MUSAN` / `RIRS` 增强 | 零容忍污染，须经人声去伴奏与混响抑制过滤 | 用干净棚录单训 ASR，上线实景会议 WER 暴涨数倍；反之用带剧集配乐的 `WenetSpeech` 训 TTS，发声自带背景乐杂音 |
| **多人语音重叠** | 关键训练目标，支撑会议转写与 `SOT <sc>` 分离 | 必须彻底切除，保证每条切片严格单人发声 | 残留 `5%` 重叠切片足以让零样本语音克隆在停顿处冒出第二人的幽灵人声 |
| **切片时长与边界** | 允许动态拼接至 `30 s–10 min` 锻造长上下文 | 严格控制在 `3–30 s` 完整呼吸句，保留句首句尾自然气口 | 硬切半个音节送进 TTS 会导致句首爆音和结尾呼吸截断 |
| **文本转写保真度** | 忠实逐字记录“嗯/啊”、重复口吃与方言口语词 | 要求错字率低于 `3%`、标点与停顿韵律高度对齐 | 强行用口吃漏标文本训发声模型，会产生异常卡顿与乱停顿 |
| **说话人聚类标签** | 仅在日志与声纹任务必需，通用 ASR 可选 | 零样本克隆与多说话人风格控制刚性必配 | 缺乏说话人 ID 会导致同一批参考音色在提示拼接时发生跨人漂移 |

![图 29-3（原图 54）：大规模野外音频 Track-S 六级清洗漏斗各阶段留存率实证曲线](../figures/fig54_ch11_emilia_data_funnel.png)

*图 29-3（原图 54）以真实工业级 Track-S 清洗流水线为例，量化了从原始抓取历经格式标准化、去伴奏、去重叠、VAD 切分、伪标对齐到声学评分过滤后的逐级衰减曲线，直观印证式 `(29-1)` 中有效留存率仅 `20%–35%` 的工程常态。*

为了在数据加载层优雅承接上述分流而不把磁盘撑爆，现代语音训练普遍从传统目录树演进到声明式数据表示层——例如 [Lhotse 数据表示框架原图](../figures/papers/tier2/PF-95.png)（Zelasko et al., Apache-2.0，站内原图导读）所确立的 `RecordingSet`、`SupervisionSet` 与 `CutSet` 三层解耦对象模型：原始音频文件保持只读不动，逻辑切片与动态混噪完全以轻量 JSONL 清单描述，并在 DataLoader 迭代瞬间按需解码。我们将在下一节拆解 `SPEC-02` 时结合原件逐行剖析这套机制。

---

<a name="sec-44-2"></a>

## 44.2 英语、多语大规模 ASR 与语音翻译核心语料（9 语料 + 4 类标注）

本节精讲 `schema/datasets_benchmarks_ssot.json` 中归口本篇的 **9 个英语、多语 ASR 与语音翻译语料**，并就近嵌入四类最核心的语音识别与字幕标注原件（`SPEC-01`、`SPEC-02`、`SPEC-05` 与 `SPEC-08`）。

<a name="sec-44-2-1"></a>

### 44.2.1 `LibriSpeech`（`D08`）与工业标注标本 #01：Kaldi 经典四件套

**`LibriSpeech`（`D08`，OpenSLR `SLR12`）** 是几乎所有语音学习者的第一套标准英语朗读语料。它采集自 LibriVox 公域有声书朗读，提供 `train-clean-100`、`train-clean-360` 与 `train-other-500` 三个标称训练包（合计约 `960` 小时，加上验证/测试集全库约千小时量级，`16 kHz` 单声道 FLAC）。它的制作工艺以 Smith-Waterman 长音频对齐为核心：先把整章有声书与电子书文本对齐，再按停顿切成十秒左右的短句，最后按基线声学模型打分划分为 `clean` 与 `other` 两档。

这套语料有两处天然基因局限必须提前看清：第一，所有音频均是字正腔圆的朗读英语，缺乏真实对话中的抢话、笑声、口吃和远场混响；第二，原始转写文本被统一转为**全大写且剥离全部标点符号**，因此无法直接教会大模型输出大小写与逗号句号（后续衍生版 `LibriSpeech-PC` 在恢复标点大小写后，三个训练集保留了 `449.10 + 333.13 + 91.61 = 873.84` 小时）。即便如此，它以 `Level 1` 门槛、`Track-T` 定位与 `[商用绿灯 · CC BY 4.0]` 许可，依然是检验任何新建 ASR 代码能否正常收敛的黄金基线。

传统与现代语音工程最经典的目录组织协议，正是伴随 `LibriSpeech` 与 `AMI` 普及的 **Kaldi 四件套**。下面逐字摘录仓内真实标注标本 [`01_kaldi_utt2spk_text.txt`](../assets/annotations/specimens/01_kaldi_utt2spk_text.txt) 第 7–27 行（涵盖 `wav.scp`、`segments` 与 `utt2spk`；完整原件第 29–48 行另含 `spk2utt`、`text` 全大写无标点转写与 `utt2dur`）：

```text
=== wav.scp (recording_id <space> extended_filename_or_pipe) ===
AMI_EN2002a_IHM_A sox -t wav /data/ami/EN2002a/audio/EN2002a.Headset-0.wav -r 16000 -c 1 -b 16 -t wav - |
AMI_EN2002a_IHM_B sox -t wav /data/ami/EN2002a/audio/EN2002a.Headset-1.wav -r 16000 -c 1 -b 16 -t wav - |
AMI_EN2002a_SDM01 ffmpeg -nostdin -loglevel error -i /data/ami/EN2002a/audio/EN2002a.Array1-01.wav -ar 16000 -ac 1 -f wav - |
LS_1089_134686_0000 /data/librispeech/test-clean/1089/134686/1089-134686-0000.flac

=== segments (utt_id recording_id start_sec end_sec) ===
AMI_EN2002a_SPKA-035475-035713 AMI_EN2002a_IHM_A 354.75 357.13
AMI_EN2002a_SPKA-035740-036085 AMI_EN2002a_IHM_A 357.40 360.85
AMI_EN2002a_SPKA-036110-036390 AMI_EN2002a_SDM01 361.10 363.90
AMI_EN2002a_SPKB-035680-035945 AMI_EN2002a_IHM_B 356.80 359.45
AMI_EN2002a_SPKB-036090-036320 AMI_EN2002a_IHM_B 360.90 363.20
LS_1089-134686-0000 LS_1089_134686_0000 0.00 10.43

=== utt2spk (utt_id spk_id; strictly LC_ALL=C sorted, spk_id prefix matches utt_id) ===
AMI_EN2002a_SPKA-035475-035713 AMI_EN2002a_SPKA
AMI_EN2002a_SPKA-035740-036085 AMI_EN2002a_SPKA
AMI_EN2002a_SPKA-036110-036390 AMI_EN2002a_SPKA
AMI_EN2002a_SPKB-035680-035945 AMI_EN2002a_SPKB
AMI_EN2002a_SPKB-036090-036320 AMI_EN2002a_SPKB
LS_1089-134686-0000 LS_1089
```

逐字段拆解这组标本里最容易写错的三个工程细节：第一，`wav.scp` 行尾的管道符 `|` 表示“不要把重采样后的 WAV 写回磁盘，而是用 `sox` 或 `ffmpeg` 在读取瞬间流式转成 `16 kHz` 单声道 16-bit PCM”，从而避免磁盘容量瞬间翻倍；第二，`segments` 的第 3、4 列是**逻辑起止秒数 `(start_sec, end_sec)`**，多小时会议录音无需物理切成数千个碎 WAV；第三，`utt2spk` 要求每条 `utt_id` 必须以 `spk_id` 为前缀，且目录内所有文件必须在 `LC_ALL=C` 字节序下排序（中文或 UTF-8 区域排序会破坏 Kaldi 分片逻辑，导致 `utils/validate_data_dir.sh` 直接报错退出），同时 `spk2utt` 应始终由工具脚本自动反推，不要手工维护造成失步。

<a name="sec-44-2-2"></a>

### 44.2.2 `LibriHeavy`（`D07`）与工业标注标本 #02：Lhotse `CutSet` 与动态混噪

当模型规模迈入千卡或长上下文阶段，`LibriSpeech` 不到千小时且剥离标点的局限很快见顶。**`LibriHeavy`（`D07`，`arXiv:2309.08105`）** 将同一公域有声书来源扩展至 **`50,000` 小时**英语朗读，核心升级有三点：完整保留原始大小写与标点符号、附带每句话之前的前文上下文文本 `pre_texts`（直接支撑带历史提示的长语音 ASR），以及原生采用 `Lhotse` JSONL 清单分发。使用它时须牢记一条算术红线：官方提供的 `small (500 h)`、`medium (5k h)` 与 `large (50k h)` 是**三个互斥规模档位**，绝不可把三者相加成 `55.5k` 小时。其档位为 `Level 2–3`、`Track-T`，许可为 `[商用绿灯 · Apache-2.0 清单 + 公域音频]`。

结合前文导读的 [Lhotse 数据表示框架原图](../figures/papers/tier2/PF-95.png)，下面逐字摘录仓内标本 [`02_lhotse_cutset.jsonl`](../assets/annotations/specimens/02_lhotse_cutset.jsonl) 第 1 行（普通 `MonoCut` 含相对偏移注释）与第 3 行（零磁盘开销 `MixedCut` 动态混噪；完整 4 行另含重叠记录与 `LibriHeavy` 长前文切片）：

```json
{"id":"ami-EN2002a-SPKA-035475","start":354.75,"duration":2.38,"channel":0,"supervisions":[{"id":"sup-EN2002a-SPKA-035475","recording_id":"AMI_EN2002a_IHM_A","start":0.0,"duration":2.38,"channel":0,"text":"So we should keep the budget under fifty thousand.","language":"English","speaker":"EN2002a_SPKA","custom":{"pre_texts":["We reviewed Q3 hardware expenditure earlier."],"pitfall_note":"supervisions[0].start=0.0 is relative to Cut.start (354.75s), NOT absolute recording time."}}],"recording":{"id":"AMI_EN2002a_IHM_A","sources":[{"type":"file","channels":[0],"source":"data/ami/EN2002a/audio/EN2002a.Headset-0.wav"}],"sampling_rate":16000,"num_samples":34240000,"duration":2140.0,"channel_ids":[0]},"type":"MonoCut"}
```

```json
{"id":"ami-EN2002a-mixed-musan-snr12","tracks":[{"cut":{"id":"ami-EN2002a-SPKA-035475","start":354.75,"duration":2.38,"channel":0,"supervisions":[{"id":"sup-EN2002a-SPKA-035475","recording_id":"AMI_EN2002a_IHM_A","start":0.0,"duration":2.38,"channel":0,"text":"So we should keep the budget under fifty thousand.","language":"English","speaker":"EN2002a_SPKA"}],"recording":{"id":"AMI_EN2002a_IHM_A","sources":[{"type":"file","channels":[0],"source":"data/ami/EN2002a/audio/EN2002a.Headset-0.wav"}],"sampling_rate":16000,"num_samples":34240000,"duration":2140.0,"channel_ids":[0]},"type":"MonoCut"},"offset":0.0,"snr":null,"type":"MixTrack"},{"cut":{"id":"musan-noise-free-sound-0042","start":1.2,"duration":2.38,"channel":0,"supervisions":[],"recording":{"id":"musan-noise-free-sound-0042","sources":[{"type":"file","channels":[0],"source":"data/musan/noise/free-sound/noise-free-sound-0042.wav"}],"sampling_rate":16000,"num_samples":480000,"duration":30.0,"channel_ids":[0]},"type":"MonoCut"},"offset":0.0,"snr":12.0,"type":"MixTrack"}],"custom":{"on_the_fly_mixing":true,"disk_overhead_bytes":0,"note":"MixedCut mixes MUSAN noise at +12 dB SNR lazily during DataLoader iteration with zero duplicated WAV storage."},"type":"MixedCut"}
```

这里最隐蔽的时间坐标错误藏在第一行里：外层 `Cut` 的 `start` 是 `354.75` 秒（原录音里的绝对起点），但嵌套在内层的 `supervisions[0].start` 却是 `0.0`——它是**相对于当前 Cut 起点 `354.75 s` 的局部偏移**，并非从录音 `0` 秒开始！若写自定义解析器把 `supervisions[0].start` 直接拿去索引原始 WAV，就会把发言人的话切到会议开头一片空白里。而第三行 `MixedCut` 则展示了 Lhotse 最受工业界青睐的特性：只需声明主轨与噪声轨（`snr: 12.0`），磁盘零增量存储即可在训练读取时动态混入 `MUSAN` 噪声。

![图 29-4（原图 29-ARCH）：Lhotse 声明式数据管线、变长动态分桶与多阶段全模态预训练流架构](../figures/svg/svg_arch_ch11_lhotse_varlen_5stage_pretrain.svg)

*图 29-4（原图 29-ARCH）承接 `SPEC-02` 的 `CutSet` 与 `MixedCut` 结构，说明声明式切片如何无缝衔接动态按秒分桶（Dynamic Bucketing）与后续多阶段预训练数据流，避免固定批长填充造成的算力空转。*

<a name="sec-44-2-3"></a>

### 44.2.3 `WenetSpeech`（`D14`）与工业标注标本 #05：NIST `STM` 参考与 `CTM` 置信度

**`WenetSpeech`（`D14`）** 是中文多域 ASR 研究最常用的大型底座之一，采集自 YouTube 与播客的影视、新闻、访谈、有声书与综艺节目，其核心工艺是通过视频硬字幕 OCR 提取候选文本，再经多轮声学置信度过滤，将整库显式拆分为**强标、弱标与无标**三层（其中强标子集约 `10,005` 小时，仅占总标称体量的不足一半，这也是式 `(29-1)` 衰减规律在中文场景的鲜活例证）。工程使用它时有两道必须守住的边界：第一，影视综艺切片普遍自带高能量背景配乐与音效，用于 Track-T 抗噪 ASR 非常宝贵，但**不可未经伴奏分离就直接送进 Track-S 发声模型**；第二，许可页虽附带 CC BY 4.0 链接，但同时附加了非商业下载条件并声明原音频权属仍归原作者，因此在本书四层许可体系中明确归入 `Level 3`、`Track-T`、`[非商红灯]`。

在多说话人会议或长音频 ASR 评测中，工程界普遍使用 NIST 标准的 **`STM`（参考真值）** 与 **`CTM`（词级识别假设及置信度）** 格式，搭配 `MeetEval` 计算时间约束最小置换词错率 `tcpWER`。下面逐字摘录仓内标本 [`05_stm_ctm_eval.txt`](../assets/annotations/specimens/05_stm_ctm_eval.txt) 第 7–24 行（跳过原件头 6 行头部说明注释并略去尾 6 行续词）：

```text
;; === SECTION 1: NIST STM REFERENCE (file channel speaker begin_time end_time <labels> transcript) ===
AMI_EN2002a 1 SPK_A 354.750 357.130 <o,f0,male> so we should keep the budget under fifty thousand
AMI_EN2002a 1 SPK_B 356.800 359.450 <o,f0,female> yeah thirty thousand makes more sense for q four
AMI_EN2002a 1 SPK_A 357.400 360.850 <o,f0,male> actually wait let us revise that to thirty thousand

;; === SECTION 2: NIST CTM HYPOTHESIS (file channel begin_time duration word confidence) ===
AMI_EN2002a 1 354.780 0.160 so 0.98
AMI_EN2002a 1 354.960 0.140 we 0.99
AMI_EN2002a 1 355.120 0.220 should 0.97
AMI_EN2002a 1 355.360 0.240 keep 0.98
AMI_EN2002a 1 355.620 0.120 the 0.99
AMI_EN2002a 1 355.760 0.340 budget 0.96
AMI_EN2002a 1 356.120 0.280 under 0.95
AMI_EN2002a 1 356.420 0.340 fifty 0.91
AMI_EN2002a 1 356.810 0.310 thousand 0.38
AMI_EN2002a 1 356.860 0.240 yeah 0.41
AMI_EN2002a 1 357.150 0.320 thirty 0.89
AMI_EN2002a 1 357.490 0.360 thousand 0.93
```

请紧盯两段文件里极易写反的列义：`STM` 第 4、5 列是 **`(begin_time, end_time)`**（`354.750` 到 `357.130`），而 `CTM` 第 3、4 列却是 **`(begin_time, duration)`**（例如单词 `so` 从 `354.780` 开始、持续 `0.160` 秒，结束于 `354.940`）！如果评测脚本把 `CTM` 第 4 列当成结束时刻送入 `MeetEval`，整个词级时间窗会瞬间崩坏。此外观察 `356.80–357.13 s` 的重叠抢话区：单词 `thousand` 与 `yeah` 的置信度从稳态 `0.97` 骤降至 `0.38` 与 `0.41`——在生产系统中，这种局部置信度断崖正是触发第二遍大模型重打分（Second-Pass Rescoring）的最佳探针。

<a name="sec-44-2-4"></a>

### 44.2.4 `CoVoST 2`（`D18`）与工业标注标本 #08：流式同传双语 WebVTT

**`CoVoST 2`（`D18`，`arXiv:2007.10310`）** 基于 `Common Voice` 构建了大规模多语语音到文本翻译语料，覆盖 **`21` 种源语言译向英语**以及**英语译向 `15` 种目标语言**（共 `36` 个翻译方向，注意方向数与语种数须分开计量）。它的核心痛点在于高低资源极度不均衡（法/德/西等大语种数百小时，长尾语种不足几小时），训练时必须采用温度重采样防止低资源方向被淹没；其档位为 `Level 2`、`Track-T`、`[商用绿灯 · CC0 / CC BY 4.0]`。

为了把离线语音翻译推进到真实流式同声传译（Simultaneous Speech Translation, SimulST），标注文件不能只记整句结束时间，还必须记录目标端每个短语实际吐出的时刻 `emit_ms` 与已读取源端词数 `read_src_idx`。下面逐字摘录仓内标本 [`08_simul_st_subtitles.vtt`](../assets/annotations/specimens/08_simul_st_subtitles.vtt) 第 23–37 行（覆盖日语 SOV、德语动词后置、中英码切与评测口径；原件第 1–22 行为 `WEBVTT` 头注释与英中首段）：

```text
00:00:06.450 --> 00:00:08.340 align:start position:10%
[SRC | ja->en SOV_reordering, read_idx=21..26] 彼は明日東京へ出発する予定です。
[TGT | emit_ms=7920, lag_ms=1470] He plans to depart for Tokyo tomorrow.

00:00:08.600 --> 00:00:11.420 align:start position:10%
[SRC | de->en verb_final, read_idx=27..35] Weil der Konferenzraum stark nachhallt, müssen wir das Richtmikrofon einschalten.
[TGT | emit_ms=10890, lag_ms=2290] Because the conference room reverberates strongly, we must switch on the directional microphone.

00:00:11.800 --> 00:00:14.250 align:start position:10%
[SRC | zh-en code_switching, read_idx=36..42] 我刚刚开始 record 这段 benchmark 测试，请确认一下 sample rate。
[TGT | emit_ms=13580, lag_ms=1780] I just started recording this benchmark test; please verify the sample rate.

00:00:14.600 --> 00:00:17.150 align:start position:10%
[SRC | read_idx=43..50] Report SacreBLEU with explicit zh/ja-mecab tokenizers alongside BLASER 2.0.
[TGT | emit_ms=16420, lag_ms=1820] 请在报告 BLASER 2.0 的同时明确标注 SacreBLEU 的 zh/ja-mecab 分词口径。
```

拆解这份 `WebVTT` 标本要防住三个高频失误：第一，格式符号差异——`WebVTT` 在秒和毫秒之间使用**英文句点 `.`**（`00:00:01.280`）且无需数字序号，而传统的 SubRip `.srt` 使用**英文逗号 `,`**（`00:00:01,280`），混用解析正则会让整批时间戳失效；第二，同传延迟指标 `AL / LAAL` 必须按目标词的 `emit_ms` 与 `read_src_idx` 逐词积分，不能拿字幕条结束时刻糊弄；第三，观察 `ja->en` 与 `de->en` 两段——日语和德语从句都是动词置后的 SOV 语序，如果模型采取激进的固定短 `Wait-k` 策略抢译，还没听到句尾动词就强行猜词，极易吐出语义相反的幻觉翻译。

<a name="sec-44-2-5"></a>

### 44.2.5 其余 5 个英语与多语大规模 ASR 核心语料精要

同线的另外 5 个大规模语音识别语料各据生态位，按“工艺基因、典型误用与许可档位”紧凑展开如下：

1. **`YODAS v3`（`D01`，`arXiv:2609.29448`）**：基于开放授权在线视频扩展至 **超过 `110 万` 小时、覆盖 `147` 语种、`48 kHz` 多通道** 的超大规模弱标语料（须与旧版 `YODAS v1/v2` 分开计数，不可累加）。最大误用在于轻信目录里的 `manual` 标签——它只代表字幕由视频上传者手动上传，并不等于人工逐字精校真值，训练前仍需强对齐清洗与下载快照留证；`Level 4`、`Track-T`、`[商用绿灯 · CC BY 3.0 需留存来源快照]`。
2. **`VoxPopuli`（`D04`）**：采集自欧洲议会官方会议录音，包含 **`40 万` 小时无标多语语音**与 **`17.3k` 小时多语口译数据**（不同模块分开计量，不可相加）。它是全书最经典的**四层许可裂口**教材：原始音频标注为 `[商用绿灯 · CC0]`，但官方仓库发布的代码与预训练权重另列 `CC BY-NC` 非商条款；商业团队只可使用其原始 CC0 音频自行重训，不得直接商用其官方预训练权重；`Level 3–4`、`Track-T`、`[商用绿灯 · 音频 CC0 / 权重另核]`。
3. **`Mozilla Common Voice`（`D11`）**：全球最大众包朗读语音库，按 `Scripted Speech Corpus 25.0` 口径含 **总时长 `41,792` 小时、核验通过 `28,377` 小时、覆盖 `290` 语种**（不同发布版本的统计不可混拼）。两处必避误用：其一，直接拿 `validated.tsv` 全表训练会把 `dev/test` 集说话人泄入训练集，必须严格使用官方互斥划分 `train.tsv`；其二，众包原始文件多为有损 MP3 且经浏览器自动增益控制（AGC），用于 Track-T 多语抗口音极佳，用于 Track-S 发声则会损伤高频气音；`Level 2–3`、`Track-T`、`[商用绿灯 · CC0 1.0]`。
4. **`GigaSpeech v1`（`D12`，`arXiv:2106.06909`）**：汇聚有声书、播客与 YouTube 多域英语音频，原始含转写语料约 `40,000` 小时，经严格对齐清洗后的高质量监督训练集为 **`10,000` 小时**（注意其余 `30,000` 小时仍带弱转写，不可按差额误称为完全无标语料）。转写中保留了 `<COMMA>`、`<PERIOD>` 等特殊标点标记，与现代自然标点语料混训前必须统一映射；`Level 3`、`Track-T`、`[非商红灯 · 学术非商条款]`。
5. **`AISHELL-1`（`D15`，OpenSLR `SLR33`）**：`400` 位中国说话人在安静室内录制的 **`178` 小时**标准普通话朗读语料，发布规格为 `16 kHz` 单声道 WAV。它体积小、结构规整、开箱即跑，是中文 ASR 教学与代码冒烟验证的首选入门基线，但因为声学环境过于纯净、句式偏新闻朗读，主流模型在其测试集上的 CER 早已压到极低区间，切不可拿 `AISHELL-1` 的漂亮指标代表真实方言、噪声或对话场景表现；`Level 1`、`Track-T`、`[商用绿灯 · Apache-2.0]`。

![图 29-5（原图 29-LIC）：四层许可（代码、权重、原始音频、标注条款）分层隔离与合规审查闸门](../figures/svg/svg_arch_hb06_eval_license_4layer_gate.svg)

*图 29-5（原图 29-LIC）结合 `VoxPopuli` 与 `WenetSpeech` 的真实许可差异，展示为什么语料准入必须拆成代码、权重、原始音频与人工标注四层独立核验，确保商业产品线在入库阶段就隔绝非商与传染风险。*

---

<a name="sec-44-3"></a>

## 44.3 中文方言、语码转换与老幼/耳语特殊人群语料（12 语料 + 标注标本 #17）

普通话安静朗读的识别难题在工业界已基本见底，真正拉开全模态语音产品落地代差的，是**非官话大方言、高频中英夹杂、低龄儿童高基频短声道、超高龄老人慢停顿颤音，以及专有名词热词偏置**。本节完整拆解归口本篇的 **12 个中文方言、码切与特殊人群核心语料**，并就近剖析热词偏置标本 `SPEC-17`。

<a name="sec-44-3-1"></a>

### 44.3.1 中文五大方言语料谱系：官话、粤语、吴语、川渝与闽南语（5 语料）

中文方言绝非“普通话加一点口音”，而是涉及声调系统重组、入声韵尾保留、特有词汇与口语/书面语正字法分歧的独立语言变体。下面五个语料构成了中文方言建模的核心底座：

1. **`KeSpeech`（`D110`）**：汇聚来自中国 `34` 座城市、**`27,237` 位说话人**的 **`1,542` 小时**语音，覆盖标准普通话与东北、北京、冀鲁、胶辽、中原、兰银、江淮、西南**八大官话次方言**。其独特工程价值在于同库齐备**转写文本、说话人 ID 与次方言标签**三套标注，天然适合多任务联合训练（ASR + 方言识别 + 声纹验证）；`Level 3`、`Track-T`、`[非商红灯 · 学术非商协议]`。
2. **`WenetSpeech-Yue`（`D136`，`arXiv:2509.03959`）**：高达 **`21,800` 小时**、横跨 `10` 大场景域的粤语多维标注巨型语料。粤语拥有经典的“九声六调”及大量 `-p/-t/-k` 入声闭塞韵尾，而且口语（如“唔该/咗/佢”）与书面粤文正字法存在显著差异；若将未统一正字法的口语字与标准书面字混标，评测 CER 会凭空虚高 `8–15` 个百分点。它是目前开源社区规模最大的粤语理解与多模态预训练底座；`Level 4`、`Track-T`、`[非商红灯 · CC BY-NC 4.0]`。
3. **`WenetSpeech-Wu`（`D137`，`arXiv:2601.11027`）**：约 **`8,000` 小时**的吴语大型语料，覆盖上海、苏州、杭州、宁波、温州等 **`8` 个次方言 × `11` 个真实领域**。吴语完整保留了全浊声母与复杂的连续变调（连读调型改写），普通话模型对其零样本识别几乎完全失灵；尤为难得的是，该语料以 **`[商用绿灯 · Apache-2.0]`** 开放，成为商业产品补齐华东非官话方言理解与合成能力的稀缺合规资产；`Level 3–4`、`Track-T / Track-S 清洗后可用`。
4. **`WenetSpeech-Chuan`（`D138`，`arXiv:2509.18004`）**：**`10,000` 小时**川渝西南官话语料，并附带多维情绪与场景标注，系统记录了西南官话平翘舌合一、前后鼻音合并及高频语气助词特征。在合规管理上它有一个极易看漏的双层许可切分：**大规模训练集受 `[非商红灯 · CC BY-NC-SA 4.0]` 约束，但配套的 `WSC-Eval` 评测集单独采用 `Apache-2.0` 许可**，因此商业团队可以放心地将 `WSC-Eval` 纳入内部评测门禁，同时把训练集隔离在学术研究区；`Level 3–4`、`Track-T`。
5. **`TAT / TAT-MOE`（`D139`）**：约 **`146` 小时**人工精校的台湾闽南语（台语）训练切分，核心难点在于**汉罗混写与白话字（Pe̍h-ōe-jī）正字法规范**，以及真实生活里极高频的闽南语、普通话、英语三语交错。训练时必须在词表与文本归一化层明确选定单一书写标准（纯汉字、汉罗混写或台罗拼音），避免同一读音对应多种拼写导致 CTC 损失震荡；`Level 1–2`、`Track-T`、`[非商红灯 · 研究许可约束]`。

<a name="sec-44-3-2"></a>

### 44.3.2 自然对话与高频中英语码转换语料（4 语料）

真实会议室与客服热线里，说话人很少按书面语朗读，而是频繁夹杂英文专业术语、随时抢话并吞并弱读音节。衡量中英混合转写质量时，不能分别孤立报告 WER 和 CER，工业界统一采用**混合错误率（Mixed Error Rate, MER）**：

$$
\mathrm{MER} = \frac{N_S + N_D + N_I}{N_{\mathrm{ref,zh}} + N_{\mathrm{ref,en}}}
\tag{44-2}
$$

式中 $N_S, N_D, N_I$ 分别为在“中文按单字切分、英文按空格单词切分”的混合序列上计算的替换、删除与插入操作数，$N_{\mathrm{ref,zh}}$ 为参考文本中的汉字总数，$N_{\mathrm{ref,en}}$ 为参考文本中的英文单词总数。以经典例句 `"我刚刚开始 record 这段 benchmark 测试"` 为例：参考序列含 `9` 个汉字（我/刚/刚/开/始/这/段/测/试）与 `2` 个英文词（`record`、`benchmark`），共 `11` 个计分单元；若模型把 `record` 误听成中文同音词 `"瑞科德"`（占 `3` 个字单元），就会触发 `1` 次替换加 `2` 次插入，单这一处码切失误就会令本句 MER 高达 `3 / 11 ≈ 27.3%`。读者可在离线交互工具 `微模拟器：Sim-12（WER/CER/MER 文本归一化差分器）` 中亲手输入不同码切句子观察分母与错误拆解。

1. **`MagicData-RAMC`（`D111`，`arXiv:2203.16844`，OpenSLR `SLR123`）**：**`180` 小时、`351` 场、`663` 位说话人**的中文手机双人自由闲聊对话，附带精确的说话人起止与重叠时间戳。相比 `AISHELL-1` 的朗读语调，它暴露了真实中文手机语音的快语速、吞音与短促插话；`Level 2`、`Track-T`、`[非商红灯 · CC BY-NC-ND 4.0]`。
2. **`ASCEND`（`D112`，`arXiv:2112.06223`）**：**`10.62` 小时**、约 `12,300` 句由 `23` 位香港双语者录制的自发中英语码转换对话，逐句标记 `zh`、`en` 或 `mixed` 语种属性，且在 Hugging Face 免审批直拉。它是零卡或单卡新手验证 MER 代码、诊断大模型中英切屏失灵的最佳 `Level 0` 入门库；`Track-T`、`[条件黄灯 · CC BY-SA 4.0]`。
3. **`SEAME`（`D113`，`LDC2015S04`）**：新加坡与马来西亚华裔高频**句内**中英语码转换的学术黄金标尺（一句内多次中英来回切换，远比句间切换更难）。使用该语料必须执行**强制双口径汇报**：LDC 原始总录音目录约 **`192` 小时**，而学界论文常用的去静音有效切分约为 **`99–115` 小时**，跨论文对比时务必核对测试集 `dev_man` 与 `dev_sge` 的切分一致性；`Level 2`、`Track-T`、`[非商红灯 · LDC 付费许可]`。
4. **`CALLHOME` 与 `Buckeye Speech Corpus`（`D117`）**：这对经典组合把英语自然口语的物理现实摊开在桌面。`CALLHOME` 提供物理隔离双轨的 `8 kHz` 国际长途电话录音（含 `500` 场多语说话人日志标尺，LDC 许可）；`Buckeye` 则对美国俄亥俄州受访者的自然访谈做了**逐音素人工精校**，同样须执行**强制双口径汇报**（总录音约 **`38` 小时** / 有效标音受访者语音约 **`21.8` 小时**，约 `29.7` 万词）。听一段 `Buckeye` 原音就会明白：口语里的 `"probably"` 常被吞成两拍 `"prah-ly"`，词典标准音标与真实自然连读之间存在巨大鸿沟；`Level 1–2`、`Track-T`、`[非商红灯 · 研究/LDC 许可]`。

<a name="sec-44-3-3"></a>

### 44.3.3 老幼人群语料：儿童高基频短声道与超高龄老人语音（3 语料）

成人标准语料训练出来的语音模型，一旦部署到早教机器人或养老陪护终端，错误率常常瞬间翻倍甚至崩盘。背后的声学机理截然不同：学龄前儿童声道长度只有成人的约 `60%`，共振峰整体显著上移且基频 $f_0$ 常超过 `300–400 Hz`，在常规梅尔滤波器组里高频区通道分辨率粗糙，叠加构音发育未完全，导致成人声学模型频频误识；而 `75` 岁以上超高龄老人则表现为声带萎缩引起的微颤沙哑、气息不足、句中慢停顿拉长，普通固定 `500 ms` 静音门限的 VAD 会把老人的一句完整诉求切得支离破碎。

1. **`MyST`（`My Science Tutor`，`D140`，`LDC2021S05`）**：约 **`393–400` 小时**美国小学 3 至 5 年级儿童与智能辅导系统开展科学问答的自然英语对话，是目前公开规模最大的儿童自发对话语音库，包含大量孩童思考停顿、自我纠错与非标准语序；`Level 2–3`、`Track-T`、`[非商红灯 · LDC2021S05 / CC BY-NC-SA 4.0]`。
2. **`ChildMandarin`（`D141`，`arXiv:2409.18584`）**：**`41.25` 小时**，采集自中国 `22` 个省份 **`397` 名 `3–5` 岁低龄幼童**的人工精标普通话语音。它精准填补了中文学龄前儿童高 $f_0$ 短声道 ASR 评测与微调的长期空白，适合与成人库按小比例混采做抗退化微调；`Level 1`、`Track-T`、`[非商红灯 · CC BY-NC-SA 4.0]`。
3. **`SeniorTalk`（`D142`，`arXiv:2503.16578`）**：智源研究院发布的 **`55.53` 小时、`101` 场、`202` 位 `75–85` 岁中国超高龄老人**自然中文对话，完整保留了老年群体的慢语速、长思考停顿、声带颤音与方言底色。拿它同时测试 ASR 与端到端语音助手的回合终点检测（EOT），能立刻暴露商用系统在适老化场景下的过早抢话故障；`Level 1`、`Track-T`、`[非商红灯 · CC BY-NC-SA 4.0]`。

![图 29-6（原图 156）：大规模多源语料局部敏感哈希去重 S 曲线与低质合成循环坍塌实证](../figures/fig156_ch09_lsh_scurve_synthetic_collapse.png)

*图 29-6（原图 156）提醒团队在扩充方言与长尾人群数据时必须警惕两件事：左栏展示跨库重复样本必须通过 LSH 声学/文本指纹阈值精准剔除，防止测试集隐形泄露；右栏量化过度依赖合成数据自循环训练会引发分布锐化坍塌，真实方言与老幼实录依然不可替代。*

<a name="sec-44-3-4"></a>

### 44.3.4 工业标注标本 #17：ASR 热词偏置 CTM Diff、过触发反例与标点反转

在医疗问诊、金融投研与企业专名场景下，仅靠通用语料微调很难记住不断涌现的新药名、财报缩写和员工姓名，因此工业界普遍引入**上下文热词偏置（Contextual Biasing）**。但偏置不是“把词典权重调高就完事”，必须同时度量**目标实体召回收益**与**正常词误触发代价（False Biasing Rate, FBR）**：

$$
\Delta_{\mathrm{bias}} = \mathrm{B\text{-}WER}_{\mathrm{base}} - \mathrm{B\text{-}WER}_{\mathrm{bias}}, \qquad
\mathrm{FBR} = \frac{N_{\mathrm{false\_hijack}}}{N_{\mathrm{normal\_words}}}
\tag{44-3}
$$

式中 $\mathrm{B\text{-}WER}_{\mathrm{base}}$ 与 $\mathrm{B\text{-}WER}_{\mathrm{bias}}$ 分别为启用热词偏置前后的热词偏置实体词错率（或字错率；与第 32 章式 `(32-2)` 标准 `ContextASR-Bench` 口径完全一致，$\mathrm{U\text{-}WER}$ 专指非热词常规词错率），$\Delta_{\mathrm{bias}}$ 为热词召回净降幅，$N_{\mathrm{false\_hijack}}$ 为原本识别正确、却因偏置权重过高被劫持替换成近音热词的普通词数量，$N_{\mathrm{normal\_words}}$ 为句子中非热词普通词总数。

下面逐字摘录仓内真实标本 [`17_hotword_bias_ctm_diff.txt`](../assets/annotations/specimens/17_hotword_bias_ctm_diff.txt) 第 7–39 行（跳过原件头 6 行头部说明注释，锚定 `ContextASR-Bench`，`arXiv:2507.05727`）：

```text
=== CASE A: POSITIVE HOTWORD RECOVERY (Medical + Financial Entities) ===
# BEFORE BIASING (CTM: file ch begin dur word conf)
CTX_001 1 0.120 0.420 阿斯匹灵 0.44
CTX_001 1 0.560 0.280 每日 0.96
CTX_001 1 0.860 0.340 一百毫克 0.91
CTX_002 1 0.150 0.480 non-gap 0.39
CTX_002 1 0.650 0.310 revenue 0.98
CTX_002 1 0.980 0.240 in 0.99
CTX_002 1 1.240 0.390 Emilia 0.42

# AFTER BIASING (boost=4.5)
CTX_001 1 0.120 0.420 阿司匹林 0.94   # +0.50 conf, entity fixed
CTX_001 1 0.560 0.280 每日 0.96
CTX_001 1 0.860 0.340 一百毫克 0.92
CTX_002 1 0.150 0.480 non-GAAP 0.93   # +0.54 conf, acronym fixed
CTX_002 1 0.650 0.310 revenue 0.98
CTX_002 1 0.980 0.240 in 0.99
CTX_002 1 1.240 0.390 EMEA 0.91       # +0.49 conf, region fixed

=== CASE B: FALSE BIASING OVER-TRIGGER COUNTEREXAMPLE (boost=4.5 too high!) ===
# Ground Truth: "请医生检查一下，病人张嘴呼吸困难。"
# BEFORE BIASING (correct):
CTX_003 1 1.420 0.360 张嘴 0.92
CTX_003 1 1.800 0.540 呼吸困难 0.95
# AFTER OVER-AGGRESSIVE BIASING (FALSE BIASING ERROR!):
CTX_003 1 1.420 0.360 张伟 0.79       # ERROR: normal word '张嘴' hijacked into hotword '张伟'!
CTX_003 1 1.800 0.540 呼吸困难 0.95

=== CASE C: PUNCTUATION & ITN MEANING REVERSAL (Normalized WER hides catastrophic flip) ===
REF_ORTHOGRAPHIC : 不要，给张伟转五万零三百元。
HYP_ORTHOGRAPHIC : 不要给张伟转五万零三百元。
NORMALIZED_WER   : 0.00%   # DANGEROUS ARTIFACT: stripping comma turns opposite financial intent into 0% WER!
ORTHOGRAPHIC_ERR : FAIL    # Mandatory dual-report per AR-05 (Normalized + Orthographic WER/CER + ITN exact match).
```

这三段对照把热词与逆文本正则化（ITN）工程讲透了：在 Case A 中，合理偏置把低置信度误识 `"阿斯匹灵" (0.44)`、`"non-gap" (0.39)` 与 `"Emilia" (0.42)` 一举纠回 `"阿司匹林" (0.94)`、`"non-GAAP" (0.93)` 与 `"EMEA" (0.91)`；但在 Case B 里，同样高达 `4.5` 的偏置权重直接把正常医学主诉 `"病人张嘴呼吸困难"` 里的 `"张嘴"` 劫持成了人名热词 `"张伟"`，引发严重医疗事故；而在 Case C 中，漏掉一个逗号令 `"不要，给张伟转五万零三百元"` 彻底反转为 `"不要给张伟转五万零三百元"`，激进去除标点的归一化 WER 却给出极具欺骗性的 **`0.00%`**！因此上线验收必须双报归一化与正字法错误率，并将 `FBR` 压入硬门禁。

---

<a name="sec-44-4"></a>

## 44.4 声学前端、多麦会议、说话人声纹与 AVSR 视听语料（13 语料 + 4 类标注）

走出安静单人麦克风后，真实语音交互还要面对会议室多人抢话、汽车座舱风噪回声、客厅电视背景音乐干扰以及强噪下声学失效等问题。本节完整拆解归口本篇的 **13 个前端、会议、声纹与视听核心语料**，并就近嵌入 `SPEC-03`（Praat TextGrid）、`SPEC-04`（NIST RTTM）、`SPEC-06`（AVA-Speech VAD）与 `SPEC-18`（SOT `<sc>` vs RTTM）四类工业标注原件。

<a name="sec-44-4-1"></a>

### 44.4.1 `AMI Meeting Corpus`（`D94`）与工业标注标本 #03、#04：`TextGrid` 与 `RTTM`

**`AMI Meeting Corpus`（`D94`）** 是全球会议语音识别与说话人日志研究无可替代的经典基石，包含约 **`100` 小时**真实的英语 `4` 人模拟产品设计会议录音。它最宝贵的采集工艺在于**物理多视角同步录制**：每场会议同时提供挂在嘴边的近讲耳麦通道（`IHM`，极高信噪比）、摆在桌面的远场单麦（`SDM`）以及 `8` 麦克风圆形阵列（`MDM`），并配有全人工精校的词级时间戳与说话人日志。初学者只需用 `Level 1` 门槛下载单场约 `300 MiB` 样本，对比同一秒钟的 `IHM` 与 `SDM` 音质，就能瞬间理解什么是真实房间混响与远场拾音衰减；`Track-T`、`[商用绿灯 · CC BY 4.0]`。

衡量多说话人日志系统时，核心指标为说话人日志错误率（DER）：

$$
\mathrm{DER} = \frac{T_{\mathrm{miss}} + T_{\mathrm{fa}} + T_{\mathrm{conf}}}{T_{\mathrm{ref}}}
\tag{44-4}
$$

式中 $T_{\mathrm{miss}}$ 为有人说话但系统漏检的时长，$T_{\mathrm{fa}}$ 为无人说话但系统误报的时长，$T_{\mathrm{conf}}$ 为检测到语音但归属错说话人的时长，$T_{\mathrm{ref}}$ 为参考日志中的总发言时长（重叠区按实际发言人数累加计入）。口算一个警示案例：若某 `100 s` 会议中共有 `12 s` 双人重叠抢话，一个不支持重叠检测的传统单标签聚类系统仅因漏掉重叠第二人，就会产生至少 `12 s` 漏检，在 `collar = 0.0 s` 严格口径下 DER 下限直接锁死在 `12%` 以上；反之若有人偷偷把容差带放宽到 `collar = 0.25 s` 并跳过重叠区打分，DER 纸面就能凭空好看 `10–15` 个百分点。

配合 `AMI` 会议语料，下面依次逐字摘录仓内两份语音学与日志标配原件——先看 [`03_praat.TextGrid`](../assets/annotations/specimens/03_praat.TextGrid) 第 1–26 行（`words` 层开头）与第 47–68 行（`phones` 层 ARPAbet 音素与重音标记，可原样拖入免费软件 Praat 叠加语谱图目检每个 `70 ms` 爆破音）：

```text
File type = "ooTextFile"
Object class = "TextGrid"

xmin = 0.000
xmax = 2.640
tiers? <exists>
size = 2
item []:
    item [1]:
        class = "IntervalTier"
        name = "words"
        xmin = 0.000
        xmax = 2.640
        intervals: size = 8
        intervals [1]:
            xmin = 0.000
            xmax = 0.140
            text = ""
        intervals [2]:
            xmin = 0.140
            xmax = 0.360
            text = "keep"
        intervals [3]:
            xmin = 0.360
            xmax = 0.480
            text = "the"
```

```text
    item [2]:
        class = "IntervalTier"
        name = "phones"
        xmin = 0.000
        xmax = 2.640
        intervals: size = 25
        intervals [1]:
            xmin = 0.000
            xmax = 0.140
            text = "sil"
        intervals [2]:
            xmin = 0.140
            xmax = 0.210
            text = "K"
        intervals [3]:
            xmin = 0.210
            xmax = 0.300
            text = "IY1"
        intervals [4]:
            xmin = 0.300
            xmax = 0.360
            text = "P"
```

编写 `TextGrid` 解析或导出脚本时最常踩中的边界约束只有两条：第一，每个 `IntervalTier` 内部的相邻区间必须**严丝合缝连续**，即前一格的 `xmax` 必须严格等于下一格的 `xmin`（且首格从 `0.000` 起、尾格到总时长 `2.640` 止，静音处显式填 `""` 或 `"sil"`），一旦留出 `1 ms` 缝隙或重迭，Praat 会直接拒载报错；第二，ARPAbet 元音音素末尾的数字 `1 / 2 / 0` 分别代表**主重音、次重音与非重音**（如 `IY1`、`AH0`），若用于强制对齐训练 TTS 韵律时粗暴删掉重音数字，模型会丢失英语轻重读节奏。

再看说话人日志领域的全球通用文本格式——逐字摘录 [`04_nist_diarization.rttm`](../assets/annotations/specimens/04_nist_diarization.rttm) 第 1–9 行（完整呈现 `AMI_EN2002a` 四人连续抢话日志；原件第 10–30 行另附 `AMI_ES2004a`、`AliMeeting` 与 `DIHARD-III` 样例）：

```text
SPEAKER AMI_EN2002a 1 354.750 2.380 <NA> <NA> SPK_A <NA> <NA>
SPEAKER AMI_EN2002a 1 356.800 2.650 <NA> <NA> SPK_B <NA> <NA>
SPEAKER AMI_EN2002a 1 357.400 3.450 <NA> <NA> SPK_A <NA> <NA>
SPEAKER AMI_EN2002a 1 359.850 1.420 <NA> <NA> SPK_C <NA> <NA>
SPEAKER AMI_EN2002a 1 360.900 2.300 <NA> <NA> SPK_B <NA> <NA>
SPEAKER AMI_EN2002a 1 361.100 2.800 <NA> <NA> SPK_A <NA> <NA>
SPEAKER AMI_EN2002a 1 364.200 1.950 <NA> <NA> SPK_C <NA> <NA>
SPEAKER AMI_EN2002a 1 365.900 2.750 <NA> <NA> SPK_D <NA> <NA>
SPEAKER AMI_EN2002a 1 368.100 3.200 <NA> <NA> SPK_A <NA> <NA>
```

NIST `RTTM` 固定为 **10 列空格分隔**：第 1 列恒为 `SPEAKER`，第 2 列为录音 ID，第 3 列为通道号（通常为 `1`），第 4 列 `tbeg` 为起始秒数，**第 5 列 `tdur` 为持续时长秒数（结束时刻必须算作 `end = tbeg + tdur`）**，第 6、7、9、10 列保留为 `<NA>`，第 8 列为说话人 ID。拿前两行心算即可看出重叠抢话：`SPK_A` 从 `354.750` 说到 `354.750 + 2.380 = 357.130 s`，而 `SPK_B` 在 `356.800 s` 就插话进来，两人在 `[356.800, 357.130] s` 形成整整 `330 ms` 的并发重叠。

![图 29-7（原图 29-SPK）：多说话人日志、声纹注册与目标说话人提取（TSE）完整工程栈](../figures/svg/svg_v3_v1_11_speaker_stack_tse.svg)

*图 29-7（原图 29-SPK）串联了从 `RTTM` 说话人日志、重叠检测、`VoxCeleb2` 声纹嵌入提取到目标说话人分离的完整流水线，展示多说话人语料如何分别支撑前端分轨与后端说话人归属。*

<a name="sec-44-4-2"></a>

### 44.4.2 `NOTSOFAR-1`（`D98`）、`AISHELL-4/5` 与工业标注标本 #18：`SOT <sc>` vs `RTTM`

在真实办公会议室与车厢中，单纯把说话人分开往往不够，下游会议纪要系统需要直接输出“谁在什么时候说了什么”。**`NOTSOFAR-1`（`D98`，`arXiv:2401.08887`）** 由微软采集了 **`315` 场真实办公会议**的单设备与多设备实录，并配套 **`1,000` 小时**仿真会议训练集，成为连接远场单麦分离与多说话人串行输出训练（Serialized Output Training, SOT）的核心基准；`Level 2`、`Track-T`、`[商用绿灯]`。

中文多麦会议与车载座舱则由 **`AISHELL-4`（`D17`，OpenSLR `SLR111`）** 与 **`AISHELL-5`（`D135`，`arXiv:2505.23036`，OpenSLR `SLR159`）** 组成黄金双部曲：`AISHELL-4` 录有 **`211` 场会议合计 `120` 小时**，`8` 通道圆形麦克风阵列覆盖 `14%–19%` 真实重叠比例，对比评测时必须严守通道口径（取单通道 `Channel 0` 与 `8` 麦波束成形绝不可混在同一行比高低）；`AISHELL-5` 将考场搬进真实行驶的混动汽车（HEV）座舱，采集超过 **`100` 小时** `4` 麦顶棚远场多人中文对话加约 **`40` 小时**多通道实测车噪（覆盖 `260` 人、`60+` 驾驶工况），完整暴露了车厢强早期反射、胎噪风噪与车机扬声器回声耦合难题。两者在许可上统一锁死 **`[条件黄灯 · CC BY-SA 4.0]`**（注意 ShareAlike 衍生传播边界）；均属 `Level 2`、`Track-T`。

当多说话人会议转写从传统的“先分离后识别”演进为端到端大模型直接生成时，标注格式就从 10 列 `RTTM` 切换到了 **SOT `<sc>` 串行序列**。下面逐字摘录仓内标本 [`18_sot_sc_vs_rttm.txt`](../assets/annotations/specimens/18_sot_sc_vs_rttm.txt) 第 7–21 行（跳过原件头 6 行头部说明注释）：

```text
=== PART 1: GROUND-TRUTH OVERLAPPING RTTM (10-COLUMN NIST FORMAT) ===
SPEAKER AMI_EN2002a 1 354.750 2.380 <NA> <NA> SPK_A <NA> <NA>
SPEAKER AMI_EN2002a 1 356.800 2.650 <NA> <NA> SPK_B <NA> <NA>
SPEAKER AMI_EN2002a 1 357.400 3.450 <NA> <NA> SPK_A <NA> <NA>
# Overlap 1: [356.800, 357.130] = 330 ms (SPK_A & SPK_B simultaneous)
# Overlap 2: [357.400, 359.450] = 2050 ms (SPK_B & SPK_A simultaneous retraction!)

=== PART 2: SERIALIZED OUTPUT TRAINING (SOT) TARGET SEQUENCE ===
UTT_ID: AMI_EN2002a_window_35475_36085
SOT_REF: so we should keep the budget under fifty thousand <sc> yeah thirty thousand makes more sense for q four <sc> actually wait let us revise that to thirty thousand

=== PART 3: FAILURE MODE OF NAIVE SINGLE-STREAM ASR (NO <sc> ATTRIBUTION) ===
NAIVE_ASR_HYP: so we should keep the budget under thirty thousand makes more sense for q four
FAILURE_DIAGNOSIS: Single-speaker ASR deletes the quieter overlapping voice and wrongly attributes the 30k proposal to SPK_A, reversing meeting ownership!
SCORING_REQUIREMENT: Evaluate multi-speaker meetings with MeetEval cpWER / tcpWER (collar=0.0s, overlaps included) rather than standard single-stream WER.
```

请留意 SOT 规则中最反直觉的一点：即便 `SPK_B` 在 `356.800 s` 就插进了 `SPK_A` 尚未说完的句子里，SOT 也**不会把两人的单词按时间穿插交错**，而是严格按每句话的**起始发言时刻**排序，先把先开口的 `SPK_A` 整句写完，插一个换人标记 `<sc>`，再把后开口的 `SPK_B` 整句完整跟在后面！这种展平让自回归解码器极易学习，但代价是丢失了绝对词级起止时间戳，因此在需要高亮回放定位的会议产品里，仍需与 `RTTM` 或带时间戳 Token 联合使用。

![图 29-8（原图 29-MIX）：鸡尾酒会多麦会议阵列拾音、波束成形空间滤波与重叠分轨机理](../figures/svg/svg_v3_v1_12_cocktail_table_filter.svg)

*图 29-8（原图 29-MIX）呼应 `AISHELL-4`、`AISHELL-5` 与 `NOTSOFAR-1` 的物理拾音场景，直观展示多通道麦克风阵列如何利用声波到达方向差异在空间上抑制侧面干扰发言人与车厢噪声。*

<a name="sec-44-4-3"></a>

### 44.4.3 `AVA-Speech`（`D104`）、声学增强地基与工业标注标本 #06：4 类密集 VAD

家庭客厅电视背景音乐、车载广播与开放式办公室噪声，是语音活动检测（VAD）虚警与漏切的重灾区。**`AVA-Speech`（`D104`，`arXiv:1808.00606`）** 对 **`45` 小时**电影片段做了人工密集帧级精标，最大贡献是把传统“有声/无声”二分类细分为 **`NO_SPEECH`、`CLEAN_SPEECH`、`SPEECH_WITH_MUSIC` 与 `SPEECH_WITH_NOISE`** 四类，专门拷打模型在强背景乐下“要么把纯音乐误当人声、要么把带配乐人声一刀切掉”的顽疾；`Level 1–2`、`Track-T`、`[条件黄灯 · 标注 CC BY 4.0 / 影视源另核]`。

将毫秒级或秒级连续 VAD 区间转换成帧级二元交叉熵训练标签时，在帧移步长 $h_{\mathrm{ms}}$（常规为 `20 ms`，即 `50 Hz`）下的帧索引换算公式为：

$$
f_{\mathrm{start}} = \left\lfloor \frac{t_{\mathrm{start,ms}}}{h_{\mathrm{ms}}} \right\rfloor, \qquad
f_{\mathrm{end}} = \left\lfloor \frac{t_{\mathrm{end,ms}}}{h_{\mathrm{ms}}} \right\rfloor
\tag{44-5}
$$

式中 $t_{\mathrm{start,ms}}, t_{\mathrm{end,ms}}$ 分别为音频片段内以毫秒为单位的相对起止时刻，$h_{\mathrm{ms}}$ 为声学帧移（`20 ms`），$f_{\mathrm{start}}, f_{\mathrm{end}}$ 为对应的整数帧索引。口算验证：当相对时刻从 `2180 ms` 到 `5670 ms` 时，$f_{\mathrm{start}} = \lfloor 2180 / 20 \rfloor = 109$，$f_{\mathrm{end}} = \lfloor 5670 / 20 \rfloor = 283$；工程代码里最常犯的低级失误，是把秒与毫秒混乘或者在边界 `5670 ms` 上出现差一错位（Off-by-One），导致整批帧级标签错偏一个静音段。

下面逐字摘录仓内标本 [`06_ava_vad_audacity.txt`](../assets/annotations/specimens/06_ava_vad_audacity.txt) 第 7–23 行（跳过原件头 6 行头部说明注释，同时包含原始 4 列 CSV 与可直接导入开源音频软件 Audacity 贴在波形下方目检的 3 列 Tab 分隔标签）：

```text
=== SECTION 1: AVA-SPEECH DENSE CSV (video_id,start_sec,end_sec,label) ===
5BDj0ow5hnA,900.00,902.18,NO_SPEECH
5BDj0ow5hnA,902.18,905.67,SPEECH_WITH_MUSIC
5BDj0ow5hnA,905.67,907.40,NO_SPEECH
5BDj0ow5hnA,907.40,911.82,CLEAN_SPEECH
5BDj0ow5hnA,911.82,915.26,SPEECH_WITH_NOISE
5BDj0ow5hnA,915.26,917.90,NO_SPEECH
5BDj0ow5hnA,917.90,922.44,SPEECH_WITH_MUSIC

=== SECTION 2: AUDACITY LABELS (TAB-SEPARATED, RELATIVE TO 900.00s CLIP START) ===
0.000000	2.180000	NO_SPEECH [frames 0..108]
2.180000	5.670000	SPEECH_WITH_MUSIC [frames 109..283]
5.670000	7.400000	NO_SPEECH [frames 283..369]
7.400000	11.820000	CLEAN_SPEECH [frames 370..590]
11.820000	15.260000	SPEECH_WITH_NOISE [frames 591..762]
15.260000	17.900000	NO_SPEECH [frames 763..894]
17.900000	22.440000	SPEECH_WITH_MUSIC [frames 895..1121]
```

![图 29-9（原图 159）：VAD 切分双门限施密特滞回与高背景乐下可行域坍塌分析](../figures/fig159_ch11_vad_schmitt_empty_feasible.png)

*图 29-9（原图 159）衔接 `AVA-Speech` 标本，直观展示在强配乐或嘈杂环境下单一能量门限为何会出现“调低就误检 BGM、调高就吞掉尾音”的空可行域陷阱，以及神经帧级 VAD 配合滞回后处理的必要性。*

与 `AVA-Speech` 协同撑起整个声学前端数据增广、回声消除、分离与唤醒词底座的，是下面五个不可或缺的工程语料：

1. **`MUSAN`（`D102`，`arXiv:1510.08484`，OpenSLR `SLR17`）**：约 **`109` 小时** `16 kHz` 数据增强常青树，分为**音乐 `42` 小时 + `12` 语干扰人声 Babble `60` 小时 + 环境噪声 `7` 小时**三目录。新手常犯的误用，是把 `speech/` 目录当成普通 ASR 训练集，实际上它是专门用来在线合成多人背景嘈杂声（Babble）的干扰源；`Level 2`、`Track-T 增广`、`[商用绿灯 · CC BY 4.0 与公域]`。
2. **`RIRS_NOISES`（`D103`，OpenSLR `SLR28`）**：包含约 **`60,000` 条仿真房间脉冲响应**（覆盖小/中/大房间多档混响时间 `RT60`）以及 **`325` 条实测 RIR** 与各向同性噪声。将纯净近场人声与 RIR 做时域线性卷积，就能零成本批量模拟客厅、走廊和大会议室的远场混响特征，是 `Lhotse` 动态增广的标准搭档；`Level 2`、`Track-T 增广`、`[商用绿灯 · Apache-2.0]`。
3. **`Microsoft AEC-Challenge`（`D105`，`arXiv:2009.04972`）**：包含 **`100+` 小时合成四元组**（近端人声 / 远端参考 / 非线性回声 / 麦克风混合）与数万段真实众包设备录音，完整覆盖远端单讲、近端单讲与**双讲（Double-Talk）**三态。它是训练全双工语音助手免提回声消除、阻止设备自言自语陷入打断死循环的生命线语料；`Level 2`、`Track-T / 全双工前端`、`[条件黄灯 · 微软研究与分源混合条款]`。
4. **`LibriMix`（`Libri2Mix / Libri3Mix`，`D108`，`arXiv:2005.11262`）**：基于 `LibriSpeech` 与 `WHAM!` 噪声构建的零 LDC 门槛开源语音分离语料（`Libri2Mix 270 h`、`Libri3Mix 186 h`），同时提供 `mix_clean`（纯两人混合）、`mix_both`（带噪混合）与 `mix_single` 三轨，彻底消除了旧代 `WSJ0-2mix` 的商业与 LDC 门控壁垒；`Level 2`、`Track-T 前端`、`[商用绿灯 · CC BY 4.0（纯 mix_clean 子集零非商依赖）]`。
5. **`MobvoiHotwords`（`D128`，OpenSLR `SLR87`）**：约 **`144+` 小时**中文双唤醒词（`"Hi xiaowen"` 与 `"Nihao Wenwen"`，`788` 人于 `1 m / 3 m / 5 m` 真实远场录制）加约 **`220` 小时**负样本。它给所有端侧唤醒工程上了最关键的一课：因为唤醒词在全天音频里属于极度稀疏正类，绝对不可用普通分类准确率汇报效果，而必须汇报不同每小时误唤醒次数（`FA/h`）下的漏唤醒率（`FRR`）DET 曲线；`Level 2`、`Track-T 端侧前端`、`[商用绿灯 · Apache-2.0]`。

<a name="sec-44-4-4"></a>

### 44.4.4 声纹底座 `VoxCeleb2`（`D92`）与视听唇读 `LRS3-TED`（`D123`）、`AISHELL-6-Whisper`（`D143`）

当音频信噪比跌到 `-5 dB` 以下，或者说话人因为隐私原因完全压低声音用无声带振动的**耳语（Whisper，$f_0 = 0$）**交流时，纯声学模型往往束手无策，此时需要借助说话人声纹身份锚点与 **25 fps 唇部视觉运动**联合解码。视频帧率与标准声学采样率之间存在一条精准的整数采样对齐关系，以及人耳与人眼对音画不同步的非对称心理容差带：

$$
N_{\mathrm{samp}} = \frac{f_s}{f_{\mathrm{vid}}} = \frac{16000}{25} = 640, \qquad
\Delta t_{\mathrm{av}} \in [-45,\; +125]\ \mathrm{ms}
\tag{44-6}
$$

式中 $f_s = 16{,}000\ \mathrm{Hz}$ 为标准语音采样率，$f_{\mathrm{vid}} = 25\ \mathrm{fps}$ 为 AVSR 语料统一重采样视频帧率（每帧精确对应 `40 ms`），$N_{\mathrm{samp}} = 640$ 为每帧视频画面严格对齐的音频采样点数，$\Delta t_{\mathrm{av}} = t_{\mathrm{aud}} - t_{\mathrm{vid}}$ 为音频相对视觉唇动的偏移量（负值表示声音早于嘴型，正值表示声音晚于嘴型；人眼对“声先于画”极其敏感，容忍下限仅 `-45 ms`，而对现实世界声速滞后形成的“画先于声”容忍上限达 `+125 ms`）。

![图 29-10（原图 29-AVSR）：25 fps 唇部 ROI 与 16 kHz 声学帧精确 640 采样点对齐及抗噪/耳语视觉融合架构](../figures/svg/svg_v3_v1_13_avsr_lip_fusion.svg)

*图 29-10（原图 29-AVSR）展示 `LRS3-TED` 与 `AISHELL-6-Whisper` 背后的物理对齐契约：唇部检测框每 `40 ms` 对齐 `640` 个音频采样点，既能在 `-5 dB` 强人声嘈杂下把纯音频识别错误压低数倍，也能在无基频耳语场景下替代失效的能量 VAD 救回指令。*

最后三个归口本篇的核心语料，恰好完整覆盖了声纹注册、英语视听唇读与中文音视频耳语三大方向：

1. **`VoxCeleb2`（`D92`，`arXiv:1806.05622`）**：通过全自动人脸跟踪与 `SyncNet` 唇音同步校验流水线，从公开访谈视频中汇聚 **`6,112` 位说话人、超过 `110 万` 条音视频片段（约 `2,400` 小时）**。它是全球开源声纹模型（如 `ECAPA-TDNN` 与 `ReDimNet`）及视听自监督预训练的头号训练底座；工程评测时须注意配合 `VoxCeleb1` 三协议（`Vox1-O / E / H`），警惕同一录制场次的信道背景偏置虚高同人相似度；`Level 3`、`Track-T / 声纹`、`[条件黄灯 · 元数据 CC BY 4.0 / 视频音源另核]`。
2. **`LRS3-TED`（`D123`，`arXiv:1809.00496`）**：采集自 TED 与 TEDx 英语演讲的 **`~438–475` 小时 `25 fps`** 高清音视频语料，是英语 AVSR 与视听自监督的核心标尺。对比论文指标时必须严格核对训练口径——区分 **`30 h` 低资源 `trainval` 微调**与 **`433 h` 全量微调**，并且不可只报干净测试集 WER，而必须在叠加 `MUSAN` Babble 噪声（`-5 / 0 / +5 / +10 dB`）曲线下验证视觉唇读的真实抗噪增益；`Level 2–3`、`Track-T / AVSR`、`[条件黄灯 · TED 协议与学术研究边界]`。
3. **`AISHELL-6-Whisper`（`D143`，`arXiv:2509.23833`）**：**`59.3` 小时**中文音视频平行耳语语料，由 **`29.8` 小时无 $f_0$ 声带振动的纯粹耳语**与 **`29.5` 小时同文本正常语音**配同步高清唇部画面组成。因为耳语缺乏基频谐波且整体能量常低至 `-28 dBFS` 左右，纯声学 VAD 极易直接将其当作环境底噪吞掉；这套平行语料首次让中文团队能够定量测量视觉唇部 ROI 在耳语失声条件下的救场增益；`Level 2`、`Track-T / AVSR`、`[非商红灯 · CC BY-NC-SA 4.0]`。（具体的 25 fps 唇部 ROI 与画外音冲突 JSON 标注原件 `SPEC-20`，将在下一章结合音视频理解与跨模态幻觉检测一并逐字段拆解。）

---

<a name="sec-44-5"></a>

## 44.5 本章 34 个核心语料与 9 类工业标注速查总账

下表按 `schema/datasets_benchmarks_ssot.json` 唯一主键汇总本章全部 **34 个精讲语料**的规模、许可红绿灯与对应工业标注锚点（全书 `60` 精讲语料中的前 `34` 项，剩余 `26` 项与全库 `144` 语料总索引见[第 30 章](47_corpora-tts-paralinguistics-fullduplex.md)）：

| SSOT 编号与语料名 | 赛道归属 | 核心规模与采集规格 | 许可红绿灯 | 典型工程注意事项 | 绑定标本 |
|---|---|---|---|---|---|
| `D01` YODAS v3 | T1 ASR | `>1.1M h` / 147 语 / 48 kHz | `[商用绿灯]` | `manual` 非人工精校，勿与 v1/v2 累加 | `SPEC-02` |
| `D04` VoxPopuli | T1 ASR | `400k h` 无标 + `17.3k h` 口译 | `[商用绿灯]` | 音频 CC0 vs 官方代码/权重 BY-NC 裂口 | `SPEC-01` |
| `D07` LibriHeavy | T1 ASR | `50k h`（500/5k/50k 互斥） | `[商用绿灯]` | 三档不可累加；保留标点大小写与前文 | `SPEC-02` |
| `D08` LibriSpeech | T1 ASR | `960 h`（100+360+500）/ 16 kHz | `[商用绿灯]` | 全大写无标点，棚录朗读缺真实噪声 | `SPEC-01` |
| `D11` Common Voice | T1 多语 | `41,792 h` / 核验 `28,377 h` | `[商用绿灯]` | 勿直接训 `validated.tsv` 防说话人泄露 | `SPEC-01` |
| `D12` GigaSpeech v1 | T1 多域 | `40k h` 原始 / `10k h` 强标 | `[非商红灯]` | 需映射 `<COMMA>` 等特殊标点标签 | `SPEC-05` |
| `D14` WenetSpeech | T1 中文 | 区分强标（~10k h）/ 弱 / 无标 | `[非商红灯]` | 剧集 BGM 勿直训 Talker；原音另有权属 | `SPEC-05` |
| `D15` AISHELL-1 | T1 中文 | `178 h` / 400 人 / 16 kHz | `[商用绿灯]` | 室内安静朗读已饱和，仅作入门基线 | `SPEC-01` |
| `D18` CoVoST 2 | T1 翻译 | 21→en + en→15（36 方向） | `[商用绿灯]` | 高低资源跨 3 量级，需温度重采样 | `SPEC-08` |
| `D110` KeSpeech | T1 方言 | `1,542 h` / 27,237 人 / 8 次方言 | `[非商红灯]` | 同库齐备转写、说话人 ID 与方言三标 | `SPEC-01` |
| `D111` MagicData-RAMC | T1 对话 | `180 h` / 351 场 / 663 人 | `[非商红灯]` | 手机自然双人对话，含精确重叠时间戳 | `SPEC-04` |
| `D112` ASCEND | T1 码切 | `10.62 h` / ~12,300 句 | `[条件黄灯]` | `Level 0` MER 评测与码切入门首选 | `SPEC-08` |
| `D113` SEAME | T1 码切 | 总录 `~192 h` / 有效 `~99–115 h` | `[非商红灯]` | 强制双口径报告；句内高频中英切换 | `SPEC-08` |
| `D117` CALLHOME & Buckeye | T1 口语 | CH 8 kHz；BK `~38 h / ~21.8 h` | `[非商红灯]` | Buckeye 逐音素精校揭示连读吞音鸿沟 | `SPEC-03` |
| `D136` WenetSpeech-Yue | T1 粤语 | `21,800 h` / 10 域多维标注 | `[非商红灯]` | 统一九声六调与口语/书面正字法 | `SPEC-05` |
| `D137` WenetSpeech-Wu | T1 吴语 | `~8,000 h` / 8 次方言 × 11 域 | `[商用绿灯]` | Apache-2.0 商业绿灯，覆盖全浊与连调 | `SPEC-02` |
| `D138` WenetSpeech-Chuan | T1 川渝 | `10,000 h` 含情绪场景标 | `[非商红灯]` | 训练集 BY-NC-SA；`WSC-Eval` Apache-2.0 | `SPEC-05` |
| `D139` TAT / TAT-MOE | T1 闽南 | `~146 h` 台湾闽南语精标 | `[非商红灯]` | 汉罗混写/白话字须锁死单一书写口径 | `SPEC-17` |
| `D140` MyST | T1 儿童 | `~393–400 h` 3–5 年级科学 | `[非商红灯]` | 高 $f_0$ 短声道与孩童自然自纠停顿 | `SPEC-03` |
| `D141` ChildMandarin | T1 幼童 | `41.25 h` / 397 名 3–5 岁 | `[非商红灯]` | 覆盖 22 省，填补低龄中文儿童空白 | `SPEC-17` |
| `D142` SeniorTalk | T1 老人 | `55.53 h` / 101 场 / 75–85 岁 | `[非商红灯]` | 慢停顿与颤音考验 EOT 防过早抢话 | `SPEC-04` |
| `D17` AISHELL-4 | T2 会议 | `120 h` / 211 场 / 8 麦圆阵 | `[条件黄灯]` | 14%–19% 重叠；单通道与 8 麦不可混比 | `SPEC-04` |
| `D92` VoxCeleb2 | T2 声纹 | `6,112` 人 / `>1.1M` 条 / `~2.4k h` | `[条件黄灯]` | 开源声纹头号底座；警惕同场信道偏置 | `SPEC-04` |
| `D94` AMI Meeting | T2 会议 | `~100 h` / 4 人 IHM+SDM+MDM | `[商用绿灯]` | 对比 `collar=0.0 s` 与 `0.25 s` 口径差 | `SPEC-03/04` |
| `D98` NOTSOFAR-1 | T2 会议 | `315` 实录场 + `1,000 h` 仿真 | `[商用绿灯]` | 直连多说话人 `SOT <sc>` 与单麦分离 | `SPEC-18` |
| `D102` MUSAN | T2 增广 | `~109 h`（乐 42 + 语 60 + 噪 7） | `[商用绿灯]` | `speech/` 用于造 Babble 干扰非 ASR | `SPEC-02` |
| `D103` RIRS_NOISES | T2 混响 | `~60k` 仿真 + `325` 实测 RIR | `[商用绿灯]` | 时域卷积造远场多档 `RT60` 混响 | `SPEC-02` |
| `D104` AVA-Speech | T2 VAD | `45 h` 影视 4 类帧级 VAD | `[条件黄灯]` | 拆分带乐/带噪人声专打 BGM 误检 | `SPEC-06` |
| `D105` AEC-Challenge | T2 回声 | `100+ h` 四元组 + 实录众包 | `[条件黄灯]` | 覆盖双讲回声消除，全双工必备前端 | `SPEC-06` |
| `D108` LibriMix | T2 分离 | Libri2Mix `270 h` / 3Mix `186 h` | `[商用绿灯]` | 零 LDC 门槛，提供三轨开源分离基线 | `SPEC-18` |
| `D123` LRS3-TED | T2 AVSR | `~438–475 h` / 25 fps 唇读 | `[条件黄灯]` | 区分 `30 h` 与 `433 h` 口径并报低 SNR | `SPEC-03` |
| `D128` MobvoiHotwords | T2 唤醒 | `~144+ h` 双词 + `~220 h` 负样 | `[商用绿灯]` | 远场 1/3/5 m，须用 `FRR vs FA/h` DET | `SPEC-17` |
| `D135` AISHELL-5 | T2 座舱 | `>100 h` 4 麦顶棚 + `~40 h` 车噪 | `[条件黄灯]` | 混动车 60+ 驾驶工况实路，SLR159 | `SPEC-04` |
| `D143` AISHELL-6-Whisper | T2 耳语 | `59.3 h`（29.8 耳语 + 29.5 正常） | `[非商红灯]` | 平行音视频唇读检验无 $f_0$ 救场增益 | `SPEC-06` |

本章覆盖的 **9 类工业标注原件**均已实体落盘，读者可直接点击核查原文或在离线课程站 `Sim-21` 中交互高亮：[`01_kaldi_utt2spk_text.txt`](../assets/annotations/specimens/01_kaldi_utt2spk_text.txt)、[`02_lhotse_cutset.jsonl`](../assets/annotations/specimens/02_lhotse_cutset.jsonl)、[`03_praat.TextGrid`](../assets/annotations/specimens/03_praat.TextGrid)、[`04_nist_diarization.rttm`](../assets/annotations/specimens/04_nist_diarization.rttm)、[`05_stm_ctm_eval.txt`](../assets/annotations/specimens/05_stm_ctm_eval.txt)、[`06_ava_vad_audacity.txt`](../assets/annotations/specimens/06_ava_vad_audacity.txt)、[`08_simul_st_subtitles.vtt`](../assets/annotations/specimens/08_simul_st_subtitles.vtt)、[`17_hotword_bias_ctm_diff.txt`](../assets/annotations/specimens/17_hotword_bias_ctm_diff.txt)、[`18_sot_sc_vs_rttm.txt`](../assets/annotations/specimens/18_sot_sc_vs_rttm.txt)。

---

## 本章核心思考题与系统设计

> **题解防剧透说明**：以下核心题干与系统设计大题不附贴脸答案；完整分步解析、参考脚本与非循环验证断言独立归档于《卷七 · 独立习题册》对应章节 `ex29`（`E29-01` 至 `E29-05` 与 `CAP-29`）。

<div id="q-e29-01"></div>

1. **`E29-01`（有效留存率与磁盘零膨胀核算）**：某团队计划从公开视频源抓取标称 `4,000 h` 语音构建商用 Track-S 发声库，抽样体检测得外链存活率 `0.75`、强对齐通过率 `0.60`、去除配乐与重叠后的洁净率 `0.40`、跨库去重留存率 `0.50`。依据式 `(29-1)` 计算最终有效可训时长与留存率；若同时需要叠加 `3` 档信噪比的 `MUSAN` 噪声做 Track-T 抗噪实验，说明为何用 `SPEC-02` 的 `MixedCut` 比提前落盘 WAV 更具工程优势。

<div id="q-e29-02"></div>

2. **`E29-02`（`RTTM` / `STM` / `CTM` 时间列排错）**：检查以下三段日志切片中的格式或逻辑缺陷并给出修正方案：① 某脚本直接将 `RTTM` 第 5 列 `2.380` 作为音频切片结束时间传给 `sox trim 354.750 2.380`（注意区分 `sox trim` 的参数语义与 `ffmpeg -to` 的差异）；② 某评测程序直接把 `CTM` 第 4 列当成结束时间送入 `MeetEval`；③ `TextGrid` 中第 3 格 `xmax = 0.480` 而第 4 格 `xmin = 0.485`。

<div id="q-e29-03"></div>

3. **`E29-03`（中英语码转换 `MER` 与热词误触发权衡）**：参考句为 `"我们需要测试 baseline 的 latency 表现"`，模型误识别为 `"我们需要测试 贝斯莱 的 latency 表现"`，依据式 `(29-2)` 手算本句 `MER`；再结合 `SPEC-17` 解释为什么仅报告归一化 `WER = 0.00%` 会掩盖金融转账指令中的标点语义反转，以及如何设定 `FBR` 上限压制“张嘴→张伟”类热词劫持。

<div id="q-e29-04"></div>

4. **`E29-04`（`AVA-Speech` 帧索引转换与 `SOT <sc>` 边界）**：在 `20 ms` 帧移下，按式 `(29-5)` 将 `SPEC-06` 中 `911.82–915.26 s`（相对 `900.00 s` 起点）换算为起止帧索引；随后对比 `SPEC-18` 中 `SPK_A`（`354.750–357.130 s`）与 `SPK_B`（`356.800–359.450 s`）的抢话重叠，说明为何 `SOT <sc>` 不做词级交错，以及在什么产品界面下必须回补 `RTTM`。

<div id="q-e29-05"></div>

5. **`E29-05`（四层许可商业隔离与跨划分泄露排查）**：一家商业语音公司希望训练同时支持英语、普通话、吴语与远场会议转写的产品模型，候选清单包含 `LibriHeavy`、`AISHELL-1`、`WenetSpeech`、`WenetSpeech-Wu`、`WenetSpeech-Chuan`、`VoxPopuli` 官方权重与 `Common Voice` `validated.tsv`。请逐一给出允许入池、剥离重训或必须物理隔离的合规裁定，并指出 `validated.tsv` 的泄露风险与替代文件。

<div id="cap-29"></div>

- **系统设计大题 `CAP-29`（面向多方言家庭与车载座舱的商业合规语音数据底座设计）**：某智能汽车与家庭中控厂商需要从零搭建一套面向中文普通话、粤语/吴语/川渝方言、老幼家庭成员与 4 麦车载座舱的商业 ASR 与远场交互数据底座，要求严格满足四层许可零非商传染红线，并同时支持 16 kHz Track-T 理解模型与 24 kHz Track-S 语音播报模型。请完整设计数据架构：① 明确划分商业绿灯训练主池、CC BY-SA 条件评估区与非商学术评测隔离区，从本章 34 语料中给出精确选型与替代理由；② 设计统一的 `Lhotse CutSet` + `MixedCut` 数据清单规范，兼容 `MUSAN` / `RIRS_NOISES` 动态增广、多麦 `AISHELL-5` 通道索引与 `25 fps` 唇部耳语同步校验；③ 制定面向 `SPEECH_WITH_MUSIC`、老幼慢停顿及热词过触发（`FBR`）的三重自动化质检门禁，杜绝归一化假满分与跨划分说话人泄露。

---

## 延伸阅读与核心文献

1. **英语与多语大规模 ASR 及语音翻译**：Kang, W. et al. (2024), *LibriHeavy: A 50,000 Hours ASR Corpus with Punctuation Casing and Context* (`arXiv:2309.08105`); Chen, G. et al. (2021), *GigaSpeech: An Evolving, Multi-domain ASR Corpus* (`arXiv:2106.06909`); Wang, C. et al. (2020), *CoVoST 2 and Massively Multilingual Speech-to-Text Translation* (`arXiv:2007.10310`); *YODAS v3* (`arXiv:2609.29448`); OpenSLR `SLR12` (`LibriSpeech`), `SLR33` (`AISHELL-1`), Mozilla Common Voice Corpus 25.0, Meta `VoxPopuli`.
2. **中文方言、语码转换、热词偏置与老幼人群**：Lovenia, H. et al. (2022), *ASCEND: A Spontaneous Chinese-English Dataset for Code-switching in Multi-turn Conversation* (`arXiv:2112.06223`); Yang, Z. et al. (2022), *Open Source MagicData-RAMC* (`arXiv:2203.16844`); *WenetSpeech-Yue* (`arXiv:2509.03959`); *WenetSpeech-Wu* (`arXiv:2601.11027`); *WenetSpeech-Chuan* (`arXiv:2509.18004`); *ChildMandarin* (`arXiv:2409.18584`); *SeniorTalk* (`arXiv:2503.16578`); *ContextASR-Bench* (`arXiv:2507.05727`).
3. **声学前端、多麦会议、声纹与 AVSR 视听**：Snyder, D. et al. (2015), *MUSAN: A Music, Speech, and Noise Corpus* (`arXiv:1510.08484`); Chung, J. S. et al. (2018), *VoxCeleb2: Deep Speaker Recognition* (`arXiv:1806.05622`); Chaudhuri, S. et al. (2018), *AVA-Speech: A Densely Labeled Dataset of Speech Activity in Movies* (`arXiv:1808.00606`); Afouras, T. et al. (2018), *LRS3-TED: A Large-Scale Dataset for Visual Speech Recognition* (`arXiv:1809.00496`); Cosentino, J. et al. (2020), *LibriMix* (`arXiv:2005.11262`); Sridhar, K. et al. (2020), *ICASSP 2021 Acoustic Echo Cancellation Challenge* (`arXiv:2009.04972`); Vinnikov, A. et al. (2024), *NOTSOFAR-1 Challenge* (`arXiv:2401.08887`); *AISHELL-5* (`arXiv:2505.23036`); *AISHELL-6-Whisper* (`arXiv:2509.23833`); OpenSLR `SLR28` (`RIRS_NOISES`), `SLR87` (`MobvoiHotwords`), `SLR111` (`AISHELL-4`), AMI Meeting Corpus.
