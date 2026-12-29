# Vol.7 统一系统设计大题全集（`CAP-01` ～ `CAP-16`）

🌐 **简体中文** ｜ [English](../exercises_en/capstones.md)

> **本册定位**：全卷汇总 **16 道架构级系统设计大题**（12 道升级继承旧版 `v2.1.0` + 4 道 `v3.0` 新增），覆盖前端时钟分叉、方言流式 ASR、全模态显存、可插拔 Codec、16 步全双工、智能体回滚与 Serving、百万小时预训练、在线 RL 与纵深安全合规、全栈评测、流式发声及具身急停。每题均按五段式展开（场景约束 → 陷阱反例 → 架构算账 → 取舍降级 → 门禁与 100 分 Rubric），不占各章 CLI 题号，规范锚点 `#cap-01`～`#cap-16`，12 道继承题附无冲突备注锚点 `#legacy-cap-XX`。

---

## 全书 16 道系统设计大题总览索引

| 编号 | 卷与章 | 核心考题 | 关键量化红线 | 旧版溯源 |
| :---: | :---: | :--- | :--- | :---: |
| [`CAP-01`](#cap-01) | `V1` `Ch02–03` | 多硬件采集、`62.5 ppm` 漂移与 AEC 双路分叉 | 前端 `<= 40 ms`、`60 min` 零脱锁、`15.63 KiB` | `v3.0` 新增 |
| [`CAP-02`](#cap-02) | `V1` `Ch04–07` | 千小时方言/码切流式 ASR（FastConformer/TDT/LLM） | `A800` `32` 路、`<= 320 ms`、`MER <= 8.5%` | `v3.0` 新增 |
| [`CAP-03`](#cap-03) | `V1` `Ch08–09` | 多语会议 ASR、对齐、热词、同传与日志/AVSR | `1×A800` `16` 路、源语 `<= 450 ms`、`LAAL <= 1.8 s` | 旧 `CAP-04` |
| [`CAP-04`](#cap-04) | `V2` `Ch12–14` | 多流交错与 Thinker–Talker（TMRoPE/DeltaNet/MoE） | `TTFA <= 260 ms`、`2 fps`、云 `8` 路 + 端 `16 GiB` | 旧 `CAP-06` |
| [`CAP-05`](#cap-05) | `V2` `Ch10–11,15–16` | 反讽质检防 Audio-Blind 与 AudioSAE/SARSteer | 日 `50,000` 通、漏检 `< 8%`、过拒 `0` | 旧 `CAP-07` |
| [`CAP-06`](#cap-06) | `V3` `Ch17` | 低码率可插拔 Codec、Split-RVQ 四声与接口 | 编码 `<= 80 ms`、声码 `<= 100 ms`、KV `~1 GiB` | 旧 `CAP-03` |
| [`CAP-07`](#cap-07) | `V3` `Ch18` | WebRTC/NetEQ + PBFDAF AEC3 + sVAD 16 步网关 | 急停 `<= 180 ms`、轮次 `<= 280 ms`、附和 `< 2%` | `v3.0` 新增 |
| [`CAP-08`](#cap-08) | `V3` `Ch19–20` | `200 ms` 级全双工外放架构选型与四层许可 | `-8 dB/+45 ms` `0` 自打断、口吃 `< 5%`、`RTT=320 ms` | 旧 `CAP-09` |
| [`CAP-09`](#cap-09) | `V3` `Ch21` | 咖啡馆全双工、`played_ms` 回滚与幂等 MCP/SAGA | `5%` 丢包、`P95 <= 500 ms`、`10 万分/月` | 旧 `CAP-10` |
| [`CAP-10`](#cap-10) | `V3` `Ch22` | A800/H100 与端侧 `200 ms` 三池 Serving 与量化 | `B=32` 路 8K、`TTFA <= 200 ms`、留 `>= 15 GiB` | 旧 `CAP-14` |
| [`CAP-11`](#cap-11) | `V4` `Ch23–24` | 100 万 h 双轨清洗防污染、`varlen` 与 500 条 SFT | 零传染、补零 `~2%`、纯文本不掉智 | 旧 `CAP-11` |
| [`CAP-12`](#cap-12) | `V4` `Ch25–26` | 异步 Rollout、六优化器与 MGRD/AudioRubrics | `4×80 GiB` (7B) / `8×80 GiB` (30B-A3B) | 旧 `CAP-13` |
| [`CAP-13`](#cap-13) | `V4` `Ch27–28` | Thinker 纵深护栏（CADV/AudioGuard/SARSteer）与 7 法规 | 车载 `<= 320 ms`、急救误拒 `0`、RVQ 后 $z \ge 5.0$ | `v3.0` 新增 |
| [`CAP-14`](#cap-14) | `V5` `Ch29–34` | 防污染、抗共偏、2 天 MVP 与四层许可评测平台 | 三隔离、`SIM-o`/同面板 CMOS、`FAD_∞` | 旧 `CAP-15` |
| [`CAP-15`](#cap-15) | `V6` `Ch35–36` | 高并发低 TTFA 流式声学生成（OT-CFM/MaskGCT） | `64` 路、`TTFA <= 180 ms`、`RTF_steady < 0.45` | 旧 `CAP-05` |
| [`CAP-16`](#cap-16) | `V6` `Ch37` | 远场阵列桥接、正向声驱唇数字人与安全急停 | `4` 麦相干、`90 Hz` `[-60,+40] ms`、急停 `< 50 ms` | 旧 `CAP-19` |

---

<a id="cap-01"></a>

## CAP-01：多硬件采集、`62.5 ppm` 时钟漂移与 AEC 双路分叉低延迟网关架构

> **关联章节**：[第 2 章](../chapters/02_audio-io-physics-classical-features.md)、[第 3 章](../chapters/03_front-end-enhancement-aec-kws-vad.md)。

#### 1. 场景与硬约束

客厅与会议室网关需承接 USB 外接麦（实测 `48,003 Hz`）配电视外放（`48,000 Hz`，$\mathrm{SRO} = 62.5\ \mathrm{ppm}$）、内置麦及 `8 kHz` `G.711` 电话支路，兼顾 One-Shot 连读唤醒与室内警报感知。硬约束：前端总延迟 **`<= 40 ms`**；`60 min` 外放稳守 **`ERLE >= 25 dB`** 零脱锁；纯噪区谱峰度 **`< 15`**；唤醒首字截断 **`= 0%`**；`3.2 kHz` 烟雾报警器召回 **`>= 98%`**。

#### 2. 直觉陷阱与反例

1. **短窗 AEC 遭晶振漂移击穿 + 数值窗函数暗坑**：`128` 抽头 AEC（`16 kHz` 下 `8.0 ms`）在 `62.5 ppm` 下第 `10 s`（漂移 `30` 点）未补偿 ERLE 已跌至 **`-4.29 dB`**，第 `3 min` 漂移 **`540` 点**（`11.25 ms` / **`180` 抽头**）主峰彻底滑出滤波窗致永久自激；另若 `int16` 误除 `32767.0` 令 `-32768` 溢出，对称 Hann 窗破坏平方 `COLA` 引发帧边波纹。
2. **单路强降噪串联毁警报伤 ASR + `G.711` 死带**：过度谱减令 `86.14%` 纯噪格置零、峰度飙至 **`150.36`** 产生水滴噪声并诱发 `SE-ASR Mismatch`，同时抹除警报与 `4–7 kHz` 擦音；`G.711` `3.4 kHz` 窄带零填进 `16 kHz / 400 / 128-Mel` 产生高频死带扭曲归一化。

#### 3. 参考架构与算账

链路：`[48,003 Hz USB 麦] → int16/32768.0 + DC 高通 → 在线 SRO + 线性 ASRC → PBFDAF 线性/神经 AEC → 双路分叉`；**A 路**观测回混 $\eta_{\mathrm{wet}} \in [0.15, 0.30]$ 配 `0.5 s` Pre-roll 进编码器；**B 路** DeepFilterNet 强净化专供 KWS 与四态施密特 VAD。

$$
\varepsilon_{\mathrm{sro}} = \frac{f_{s,\mathrm{act}} - f_{s,\mathrm{nom}}}{f_{s,\mathrm{nom}}}, \qquad
\Delta t(D) = \varepsilon_{\mathrm{sro}} D, \qquad
\Delta L_{\mathrm{tap}}(D) = f_{s,\mathrm{aec}}\,\Delta t(D)
$$

式中 $f_{s,\mathrm{nom}}=48{,}000\ \mathrm{Hz}$、$f_{s,\mathrm{act}}=48{,}003\ \mathrm{Hz}$ 为参考与实测采样率，$\varepsilon_{\mathrm{sro}}=6.25\times 10^{-5}$，$D$ 为时长（`s`），$\Delta t, \Delta L_{\mathrm{tap}}$ 为时移与 `16 kHz` 抽头偏移。

- **时钟、延迟与内存**：线性 ASRC 将第 `10 s` ERLE 从 `-4.29 dB` 救至 **`+58.18 dB`**（净增 `+62.47 dB`）。前端延迟：DMA `10` + ASRC `4` + AEC `10` + B 路 `6` + 施密特 `4` = **`34 ms <= 40 ms`**；A 路 `0.5 s` Pre-roll 按 AEC 后 `16 kHz int16` 计占 **`15.63 KiB`**；维纳 $\alpha_{\mathrm{dd}} \le 0.90$ 保爆破音；`G.711` 标 `narrowband_8k` 屏蔽 `> 3.4 kHz` 死带。

#### 4. 取舍与降级预案

| 决策项 | 推荐方案 | 淘汰做法 | 极端工况降级 |
| :--- | :--- | :--- | :--- |
| **时钟与降噪** | SRO+ASRC；AEC 后双路分叉 | 丢样硬对齐；降噪置 AEC 前 | 漂移 `>150 ppm` 扩 `256` 抽头；过载 A 路直通 `y_aec` |
| **唤醒与窄带** | `15.63 KiB` Pre-roll；显式 `8k` 域标记 | 唤醒后起录；盲目补零进 `16k` | 极限内存缩 `0.35 s` (`10.94 KiB`)；开高频掩码 |

#### 5. 门禁与自评 Rubric

门禁：`62.5 ppm` 注入 `60 min` `ERLE >= 25 dB`；`-32768 → -1.0` 且周期 Hann 误差 `< 1e-6`；峰度 `< 15`；One-Shot `100` 句零截断；`3.2 kHz` 警报召回 `>= 98%`。

<details><summary>100 分自评 Rubric（CAP-01）</summary>

| 维度 | 分值 | 满分要点 |
| :--- | :---: | :--- |
| **1. SRO 与 ASRC** | `25` | 算准 3 min 漂移 `540` 点/`180` 抽头越 `128` 窗，ASRC 救回 `+58.18 dB` ERLE |
| **2. 双路分叉契约** | `25` | 先 AEC 后分 A（轻混湿保警报/擦音）B（强净化供 KWS/VAD），解释 `SE-ASR Mismatch` |
| **3. 延迟内存特征** | `25` | 闭合 `34 ms`、`15.63 KiB` Pre-roll、`32768.0`、周期 `COLA`、峰度 `150.36→<15` 与 `G.711` 死带 |
| **4. 门禁与降级** | `25` | `60 min` 长稳、One-Shot/警报回归及过载/失锁降级预案 |

</details>

---

<a id="cap-02"></a>

## CAP-02：千小时多方言/码切流式 ASR（FastConformer / TDT / LLM-ASR）与热词偏置架构

> **关联章节**：[第 4 章](../chapters/04_continuous-audio-encoders-alignment.md)、[第 5 章](../chapters/05_self-supervised-speech-audio-ssl.md)、[第 6 章](../chapters/06_streaming-asr-core-algorithms.md)、[第 7 章](../chapters/07_flagship-asr-architectures.md)。

#### 1. 场景与硬约束

金融与政务多方言客服覆盖普/粤/川/闽及中英码切，含 **`1,200 h`** 脱敏标注与 **`2,000` 条**租户热词。硬约束：单卡 **`A800（80 GiB, sm_80）`** 承 **`32` 路**商用开源流式转写；上屏 **`<= 320 ms`** 且 `[final]` 零回退；综合 **`MER <= 8.5%`**；热词召回 **`>= 92%`**、清词假阳性 **`< 0.3%`**；`> 15 s` 静音幻觉 **`< 1%`**。

#### 2. 直觉陷阱与反例

1. **离线 AED 切块 + `2,000` 热词全塞 Prompt**：离线 `30 s` 模型滑窗切块致边界截断与静音幻觉；将 `2,000` 热词硬拼入 `LLM-ASR` 提示骤增 `1.2 万` Prefill Token，拉爆首字延迟 `> 900 ms` 且稀释注意力反降召回。
2. **无约束 RNN-T + 跨块清零 + 中文空格算 `WER`**：方言拖音下无跳步上限 RNN-T 单帧死循环吐字；分块因果编码器跨块零填充致边界周期毛刺；中英混说按英文空格算 `WER` 失真 **`> 40 pp`**，须用 **`MER`**。

#### 3. 参考架构与算账

双轨链路：`[16 kHz] → 神经 VAD → 8× 降采 12.5 Hz Stateful FastConformer（跨块环形缓存）`；**快轨**走 `Parakeet-TDT / TurboCTC + TCPGen 2,000 词前缀树 + 三规则端点 + LCP`；**慢轨**句末按需触发 `RMSNorm 模长校准 + Qwen3-ASR / FireRedASR2S + Top-20 音素检索热词` 精修重口音。

$$
\mathrm{EmitFinal} = \mathbb{I}(s_{\mathrm{trail}} \ge D_{\mathrm{ep},1} \land \neg h_{\mathrm{sp}}) \;\lor\; \mathbb{I}(s_{\mathrm{trail}} \ge D_{\mathrm{ep},2} \land h_{\mathrm{sp}}) \;\lor\; \mathbb{I}(d_{\mathrm{utt}} \ge D_{\mathrm{ep},3})
$$

式中 $s_{\mathrm{trail}}, h_{\mathrm{sp}}, d_{\mathrm{utt}}$ 为尾静音、已出字标志与句累计时长；三阈取 `1.80 s / 0.45 s / 12.0 s`（防死等、放过 `0.30 s` 换气、防长独白爆缓存）。

- **延迟与显存**：快轨分块 `160` + 编码 `22` + `TDT`（最大跳 `4`/吐 `2`）/`TCPGen` `18` + `LCP` `50` + 网络 `25` = **`275 ms <= 320 ms`**。单卡 `A800（sm_80）` 全 `BF16`（禁原生 `FP8`）：快轨 `1.12` + `32` 路态 `2.4` + 慢轨及 KV `13.0` + 工作区 `6.0` ≈ **`22.5 GiB`**。`1,200 h` 两阶段微调混 `25%` 普/英回放；`TCPGen` 无命中零偏置，慢轨限 `Top-20`（`< 150` Token）。

#### 4. 取舍与降级预案

| 路线 | `FastConformer-TDT + TCPGen` | `CIF-Paraformer` | `Encoder-Projector-LLM` |
| :--- | :--- | :--- | :--- |
| **延迟/热词** | `160–280 ms`、载 `2,000+` 词误触 `<0.3%` | 并行快、静音须强 VAD | 句末重口音纠错强、限 `Top-20` |
| **过载降级** | 单卡负载 `> 85%` 暂缓慢轨，纯快轨直出保 `32` 路 `<= 320 ms` | 过载时收紧 VAD 尾静音阈值与单句上限防尾延迟膨胀 | 负载 `> 85%` 时降频或熔断慢轨精修，仅高歧义句按需触发 |

#### 5. 门禁与自评 Rubric

门禁：五子集分报 `MER/CER`（综合 `<= 8.5%`）；`2,000` 热词 `< 2 s` 热更、召回 `>= 92%`、`500` 句清词假阳性 `< 0.3%`；`32` 路 `P95 <= 320 ms` 零回退；`25 s` 静音幻觉 `< 1%`。

<details><summary>100 分自评 Rubric（CAP-02）</summary>

| 维度 | 分值 | 满分要点 |
| :--- | :---: | :--- |
| **1. 双轨流式架构** | `25` | `12.5 Hz` Stateful `FastConformer` + `TDT` 快轨 + 句末 `LLM-ASR`（`RMSNorm` 校准）+ 三规则端点 |
| **2. 热词防过偏置** | `25` | `TCPGen` 前缀树 + 慢轨 `Top-20` 检索（禁全塞 Prompt）+ 清词集 `< 0.3%` |
| **3. 延迟显存微调** | `25` | `275 ms <= 320 ms`、单卡 `~22.5 GiB`（`sm_80` 用 `BF16`）、`1,200 h` 微调配 `25%` 回放 |
| **4. 口径与降级** | `25` | 锁 `MER/CER`（拆穿中文 `WER > 40 pp` 失真）、双边归一化、静音幻觉与纯快轨降级 |

</details>

---

<a id="cap-03"></a>
<a id="legacy-cap-04"></a>

## CAP-03：多语会议实时 ASR、热词对齐、同声传译与说话人日志/AVSR 架构

> **关联章节**：[第 8 章](../chapters/08_asr-engineering-alignment-and-st.md)、[第 9 章](../chapters/09_speaker-diarization-tse-avsr.md)（继承升级旧 `CAP-04`）。

#### 1. 场景与硬约束

跨国企业 **`8` 人混说**（中/英/德，含 **`15%～20%`** 抢话重叠与 **`500` 条**热词）`60 min` 私有化字幕同传。硬约束：`1×A800（80 GiB, sm_80）` 承 **`16` 路**商用开源（[`ecosystem.html#tab-license`](../site/ecosystem.html#tab-license)）；源语 **`<= 450 ms`** 零回退，德→中 **`LAAL <= 1.8 s`**；`> 15 s` 静默幻觉 **`< 2%`**；锁 **`DER` + `tcpWER`（$\Delta=5.0\ \mathrm{s}$）+ `MER`**；开摄像头时支持 AVSR 唇动抗噪。

#### 2. 直觉陷阱与反例

1. **故障 A（`25 s` 静默刷“谢谢观看，请订阅” + “三五个人”误改“35 个人”）**：未门控 AED/LLM-ASR 在 `>10 s` 静默失锚（`AUDIORATIO < 0.2`、熵 `1.0`）狂吐幻觉；粗暴正则 `ITN` 误改模糊习语“三五个人”致纪要数字事故。
2. **故障 B（德语 SOV 动词盲猜 + `12 s` 抢话漏人被 `cpWER` 掩盖）**：固定小 $k$ `Wait-k` 在德语句尾动词（`"Ich habe gestern im Café einen Kaffee getrunken"`）提前误译“喝了→买了”；单人聚类日志触 `16.7%` 重叠地板丢人，无时间容差的 `cpWER` 跨时空错配掩盖漏人。

#### 3. 参考架构与算账

链路：`[16 kHz + 唇 ROI] → 神经 VAD + 闭嘴负样本门控 → [Streaming Sortformer / DiariZen 幂集到达序日志] ∥ [Parakeet-TDT / Qwen3-ASR + TCPGen 500 词 + 正交补投影] → CTC 词级对齐融合 → 后 ASR（LCP(W=4,m=2) + 叠字白名单 + REQUIRE/FORBID-ITN）→ AlignAtt / EMMA 同传`。

$$
\mathrm{LAAL}(\mathbf{x}, \mathbf{y}) = \frac{1}{\tau(\lvert\mathbf{x}\rvert)} \sum_{i=1}^{\tau(\lvert\mathbf{x}\rvert)} \left( g(i) - \frac{i - 1}{\gamma_{\mathrm{ref}}} \right), \qquad
\gamma_{\mathrm{ref}} = \frac{\max(\lvert\mathbf{y}\rvert, \lvert\mathbf{y}^*\rvert)}{\lvert\mathbf{x}\rvert}
$$

式中 $\mathbf{x}, \mathbf{y}, \mathbf{y}^*$ 为源语、译文与参考，$g(i)$ 为输出第 $i$ 词已读源词数，$\tau(\lvert\mathbf{x}\rvert)$ 为首读完步数，$\gamma_{\mathrm{ref}}$ 封堵旧 `AL` 短译作弊。

- **预算与排障**：源语 `180 + 60 + 70 + 45` = **`355 ms <= 450 ms`**；`AlignAtt/EMMA` 等实义动词锚定，`LAAL` 稳守 `1.45–1.72 s <= 1.8 s`。单卡 `16` 路（ASR `2.8` + 日志 `1.6` + 同传 `14.2` + 上下文 `18.5` + AVSR `1.8`）占 **`~38.9 GiB`**。静默靠“VAD + 关续写 + 正交补投影”；习语用 `REQUIRE/FORBID-ITN`；TSE/AVSR 混静默负样本防闭嘴过提取。

#### 4. 取舍与降级预案

| 模块 | 推荐方案 | 淘汰做法 | 降级预案 |
| :--- | :--- | :--- | :--- |
| **日志/热词/同传** | 幂集日志 + `TCPGen` + `AlignAtt/EMMA` | 单人聚类；500 词入 Prompt；`Wait-k` | 过载保源语 `<=450 ms`，同传退句级 |
| **视觉抗噪** | 轻量唇动 AVSR 旁路 | 纯声学 `-5 dB` 强抢话词错飙升 | 遮挡或关摄权重平滑归零 |

#### 5. 门禁与自评 Rubric

门禁：`25 s` 静音幻觉 `< 2%`；习语 `ITN` 误改 `< 0.5%`；德语 SOV `LAAL <= 1.8 s` 且 `BLASER 2.0` 达标；锁同一双边归一化（禁混 8/9-Set），过 `DER + tcpWER(5 s) + MER` 与清词回滚集。

<details><summary>100 分自评 Rubric（CAP-03 / 旧 CAP-04）</summary>

| 维度 | 分值 | 满分要点 |
| :--- | :---: | :--- |
| **1. 链路与合规** | `25` | VAD、幂集日志（避 `16.7%` 地板）、`TCPGen`、词对齐、后 ASR、自适应同传与商用合规（[HB-02 §3](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md#sec-3)） |
| **2. 延迟显存预算** | `25` | 源语 `<= 450 ms`、`1×A800` `16` 路留余量、同传用 `LAAL`（非旧 `AL`）核算 `<= 1.8 s` |
| **3. 故障 A（幻觉/ITN）** | `20` | `AUDIORATIO < 0.2`/熵 `1.0`（VAD+关续写+正交补投影）与 `REQUIRE/FORBID-ITN` |
| **4. 故障 B 与闭环** | `30` | `Wait-k` 改 `AlignAtt/EMMA`；`cpWER` 改 `tcpWER(5 s)`+幂集+`MER`；锁统一归一化与清词回滚 |

</details>

---

<a id="cap-04"></a>
<a id="legacy-cap-06"></a>

## CAP-04：多流主干交错与 Thinker–Talker（TMRoPE / DeltaNet / MoE）显存选型架构

> **关联章节**：[第 12 章](../chapters/12_omni-backbone-tmrope-deltanet.md)、[第 13 章](../chapters/13_omni-thinker-architectures-part1.md)、[第 14 章](../chapters/14_omni-thinker-architectures-part2.md)（继承升级旧 `CAP-06`）。

#### 1. 场景与硬约束

双产线支持 `2 fps` 视听实时交互（首包均 **`TTFA <= 260 ms`**）：① **云端 `1×A800（80 GiB, sm_80）`**：商用开源、`8` 路并发 `30 min` 辅导且严控数学/代码“语音税”；② **端侧 `16 GiB` 离线**：商用开源、无网实时视听语音回复。

#### 2. 直觉陷阱与反例

1. **故障 A（看活跃参 OOM + `sm_80` 启 `FP8` + 全 GQA 视频爆 KV）**：只看 `ZONOS3-Small` `3.9B` 活跃参以 BF16 装 `A800（80 GiB）`，忽略 **`61B` 总参 BF16 占 `113.6 GiB`** 瞬间 OOM；强启原生 `FP8` 在 `sm_80` 报错或倒退；全 GQA 叠 `2 fps` 视频 9× 膨胀 `20 min` 再次爆显存。
2. **故障 B（打断“失忆重讲” + 线性多码本 `640 ms` 与重影鬼音）**：Thinker 快 4 字，`240 ms` 打断未回写实播截断位致续讲；$Q=8, 12.5\ \mathrm{Hz}$ 用线性延迟 $\Delta_q=q-1$ 把首帧拖至 **`640 ms`**，且 $s-\Delta_q$ 偏 `1` 帧后拖出 `80 ms` 跨带重影。

#### 3. 参考架构与算账

云端：`[AuT 12.5 Hz + ViT 2 fps (BF16)] → 80 ms 交错 3D TMRoPE ([24,20,20]) → Thinker (Qwen3-Omni-30B-A3B 或 W4A16/W8A16 Marlin ZONOS3-Small + 3:1 Gated DeltaNet) → detach() + 实播回写 → Talker (BF16) + 5L MTP + Code2Wav (234 ms)`；端侧：`MiniCPM-o 4.5`（9B `Apache-2.0`，4-bit `~6.5 GiB` + 滑窗 KV `4–5 GiB <= 12 GiB`）。

$$
p_{\mathrm{union}}(B) = 1 - \left(1 - \frac{k}{E}\right)^B, \qquad
L_{\mathrm{delay}} = \frac{1 + \Delta_{\max}}{f_r}
$$

式中 $k, E, B$ 为激活专家、总专家与并发批，$p_{\mathrm{union}}(B)$ 为单步并集激活比例；$\Delta_{\max}$ 为码本最大延迟步，$f_r=12.5\ \mathrm{Hz}$，$L_{\mathrm{delay}}$ 为首帧算法延迟。

- **显存与挂钟**：四维论证（梯度阻抗、语音税、跨模态上限、异构量化）选双脑（`detach()` 零语音税）。`sm_80` 禁原生 `FP8`，`ZONOS3-Small` 改 **`W4A16 (~31 GiB)` / `W8A16 (~57 GiB) Marlin`**（前端/Talker 保 `BF16`）；`3:1` DeltaNet 省 **`75%`** KV，8 路 `30 min` `< 62 GiB`；端侧排 Llama 4 / Gemma 4 26B（[HB-02 §5](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md#sec-5)）。`80 ms` 交错 TMRoPE 与 `12.5 Hz` `1:1` 锁相，波长 **`> 47 min`**（对 `40 ms` `2.18 s`）；用 `5L MTP + Code2Wav`（`234 ms` vs DiT `1,040 ms`）或 RQ-Transformer（`160 ms`）加反延迟单测清 `80 ms` 重影。

#### 4. 取舍与降级预案

| 维度 | Thinker–Talker 双脑（推荐） | 原生早融合 | 高并发/停服降级 |
| :--- | :--- | :--- | :--- |
| **语音税与量化** | `detach()` 零掉智，支持异构量化 | 梯度争夺伤数学，难分档量化 | 监控 $p_{\mathrm{union}}(B)$ 降视频至 `1 fps`；停服切开源双产线 |

#### 5. 门禁与自评 Rubric

门禁：`A800` `8` 路 `30 min` 峰值 `< 72 GiB`、零 `FP8` 报错；`P95 TTFA <= 260 ms`；`240 ms` 打断零重讲；反延迟单测零 `80 ms` 重影；纯文本数学掉分 `< 1 pp`。

<details><summary>100 分自评 Rubric（CAP-04 / 旧 CAP-06）</summary>

| 维度 | 分值 | 满分要点 |
| :--- | :---: | :--- |
| **1. 双脑与双产线** | `25` | 四维论证 + `detach()`；云端 `Qwen3-Omni-30B-A3B` / Marlin `ZONOS3-Small`，端侧 `MiniCPM-o 4.5` |
| **2. TMRoPE 与延迟** | `20` | `80 ms` 交错 `> 47 min`（对 `40 ms` `2.18 s`）锁相 `12.5 Hz`；`234 ms` 对 DiT `1,040 ms` |
| **3. 故障 A（显存）** | `25` | `61B` BF16 `113.6 GiB` 爆卡；`sm_80` 切 **`W4A16 (~31) / W8A16 (~57) Marlin`**；`3:1` DeltaNet 省 `75%` KV |
| **4. 故障 B 与并发** | `30` | 实播回写 Thinker；`640 ms` 切 RQ-Transformer (`160 ms`)/`5L MTP` + 反延迟校验；计入 $1-(1-k/E)^B$ |

</details>

---

<a id="cap-05"></a>
<a id="legacy-cap-07"></a>

## CAP-05：反讽客服质检防 Audio-Blind 声学推理与 AudioSAE/SARSteer 干预架构

> **关联章节**：[第 10 章](../chapters/10_general-audio-sed-music-lalm.md)、[第 11 章](../chapters/11_paralinguistics-emotion-asa.md)、[第 15 章](../chapters/15_acoustic-reasoning-long-memory.md)、[第 16 章](../chapters/16_mechanistic-interp-audiosae-steer.md)（继承升级旧 `CAP-07`）。

#### 1. 场景与硬约束

商业质检日处理 **`50,000` 通**双声道中文投诉（`3～15 min`），聚焦字面反话（[`sarcasm_zh_ironic.wav`](../assets/audio/v2/scenes/sarcasm_zh_ironic.wav) “行啊，那你可真棒！”）与背景警报抢话（[`ch07_scene_alarm_plus_voice.wav`](../codes/chapters/ch07/audio/ch07_scene_alarm_plus_voice.wav)）。硬约束：**商用洁净**（排 `AF-Next` 非商用 `L12`，见 [HB-06 §3.3](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-3-3)）；反讽漏检 **`< 8%`**、过拒答漂移 **`= 0`**；多跳推理输出精确时间戳。

#### 2. 直觉陷阱与反例

1. **故障 A（全局池化 + `5 Hz` 降频毁时序与计数）**：编码器后全局均值池化使 `A→B` 与 `B→A` 余弦恒 **`1.0`**、帧级 IoU 跌破 **`0.20`**；`5 Hz` 把 `110 ms` 间隔 `5` 次敲击压成 `1～2` 次。
2. **故障 B（`400 token` 无锚定长链逆缩放 + 裸转向误杀）**：无锚定 `<think>` 越过 $L^*=44$ 跌至 **`50.4%`**（`s=500` 音频注意仅剩 **`1.1%`**）；未正交消融直接叠 $\mathbf{v}_{\mathrm{ref}}$ 且 $\gamma = 2.1 > 1.8$ 破坏干净语音 WER 并引发过拒崩塌。

#### 3. 参考架构与算账

链路：`[双声道] → >=12.5–25 Hz 保序前端 → 说话人 z-norm → [双粒副语言 + SECap] ∥ [粗扫 + replay_segment(100 fps)] → 声学锚定主干（ATT/MGRD）+ AudioSAE/SARSteer 正交层 → 判定与时间戳`。

$$
\alpha^* = \frac{\Delta_a}{\Delta_a + \Delta_t}, \qquad
f_r \ge \frac{2}{\Delta t_{\mathrm{event}}}, \qquad
\mathbf{v}_{\mathrm{orth}} = \left(\mathbf{I} - \mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^\top\right)\mathbf{v}_{\mathrm{ref}}
$$

式中 $\Delta_a=3.2,\ \Delta_t=4.0$ 为声文极性证据间隔，$\alpha^*$ 为文字翻转反讽临界权重；$\Delta t_{\mathrm{event}}=110\ \mathrm{ms}$ 为脉冲间隔，$f_r$ 为最低帧率；$\mathbf{Q}_{\mathrm{safe}}$ 为良性子空间正交基，$\mathbf{v}_{\mathrm{orth}}$ 为正交转向向量。

- **约束与吞吐**：$\alpha^* = 3.2/7.2 \approx \mathbf{0.444}$，锁 $\alpha < 0.40$；脉冲需 $f_r \ge \mathbf{18.2\ \mathrm{Hz}}$，采 `12.5–25 Hz` 粗扫 + `replay_segment(100 fps)`。`ATT/MGRD` 守音频注意 **`>= 0.78`**（准率回 **`81.0%`**）；$\gamma \in [1.15, 1.25]$ 配正交投影清过拒。商用选 `MiDashengLM-7B / Qwen3-Omni-Captioner / Step-Audio-R1`，`2×A800` 6 小时扫完 `50,000` 通（`12%` 精扫）。

#### 4. 取舍与降级预案

| 维度 | 推荐方案 | 朴素方案与风险 | 降级预案 |
| :--- | :--- | :--- | :--- |
| **聚合与安全** | 保序+`100 fps` 回听；`ATT/MGRD`+正交转向 | 全局池化；无锚定长链+裸 $\mathbf{v}_{\mathrm{ref}}$ | 高峰仅高危触发精扫；逆缩放硬截 `<think>` 至 `40` 步 |

#### 5. 门禁与自评 Rubric

门禁：同报 **`WA`、`UA`、`Macro-F1`**；过 [`sarcasm_zh_sincere.wav`](../assets/audio/v2/scenes/sarcasm_zh_sincere.wav) 与 [`sarcasm_zh_ironic.wav`](../assets/audio/v2/scenes/sarcasm_zh_ironic.wav) 最小对回归；过**反事实遮音**防 TSR 捷径；抽检 `MISHAP-Bench` 开放幻觉。

<details><summary>100 分自评 Rubric（CAP-05 / 旧 CAP-07）</summary>

| 维度 | 分值 | 满分要点 |
| :--- | :---: | :--- |
| **1. 架构与合规** | `25` | 保序前端、z-norm、双粒副语言、锚定推理、`replay_segment(100 fps)` 与正交转向；排 `AF-Next (L12)` |
| **2. 数学与帧率** | `25` | $\alpha^*\approx 0.444$ 锁 $\alpha<0.40$；`110 ms` 最低 `18.2 Hz` 配粗/精双级帧率 |
| **3. 故障 A / B** | `30` | 余弦 `1.0`/IoU `<0.20`/`5` 敲击塌 `1–2`；$L^*=44$ 跌 `50.4%`/`1.1%` → 锚定 `>=0.78` 回 `81.0%`，$\gamma\in[1.15,1.25]$ + 正交投影 |
| **4. 评测防刷榜** | `20` | WA/UA/Macro-F1、同句反讽回归、反事实遮音与 `MISHAP-Bench` 抽检 |

</details>

---

<a id="cap-06"></a>
<a id="legacy-cap-03"></a>

## CAP-06：低码率可插拔神经 Codec、Split-RVQ 四声保真与 Thinker→Talker 接口架构

> **关联章节**：[第 17 章](../chapters/17_pluggable-speech-output-codecs.md)（继承升级旧 `CAP-03`）。

#### 1. 场景与硬约束

输入 `24 kHz` 16-bit PCM（`384 kbps`），对接 7B–8B GQA-4（32 层、$n_{\mathrm{kv}}=8, d_k=128$, BF16, `128 KiB/token`）。硬约束：编码严格因果攒帧 **`<= 80 ms`**（`0 ms` 前瞻）；声码首包 **`<= 100 ms`**；**`10 min`（`600 s`）**主干音频 KV 控制在 **`~1 GiB`**；普通话四声不塌陷；保持“输入连续 + 输出离散”可插拔接口。

#### 2. 直觉陷阱与反例

1. **故障 A（方阵 `(1, 8, 8)` 下 `N9` 轴序静默转置）**：`8` 帧送 `8` 码本解码器恰呈方阵 `(1, 8, 8)`，上游输出 `(B, T, Q)`、下游读 `(B, Q, T)`，因 `T == Q == 8` 普通 Shape 断言零报错放行却吐刺耳噪声。
2. **故障 B（`2,000` 点非整数倍硬切 + 串联 RVQ 倒灌）**：离线非因果声码器按 `2,000` 点（非步幅 `1,920` 倍数）零填硬切引发周期咔哒声；无隔离串联 RVQ 令声学残差倒灌语义并压平四声 $f_0$。

#### 3. 参考架构与算账

链路：`[24 kHz PCM (B,1,1920)] → SEANet 因果编码 (S=1920) + 滑窗因果 Transformer (12.5 Hz) → 并行 Split-RVQ / VQ+FSQ（WavLM 蒸馏 + f_0/声调 CTC + stop_gradient，上线物理剥离教师）→ N9 显式 src_layout → 因果单步声码 Code2Wav / 环形缓存`。

$$
C_l = (K_l - 1)\,d_l, \qquad
\Omega(\rho) = \frac{\rho}{1 - \rho}, \qquad
R_{\mathrm{bps}} = f_r \sum_{q=1}^{Q} \log_2 V_q
$$

式中 $K_l, d_l, C_l$ 为第 $l$ 层核宽、膨胀率与环形缓存帧数；$\rho, \Omega(\rho)$ 为 OLA 重叠比与冗余算力倍率；$f_r=12.5\ \mathrm{Hz}, V_q, R_{\mathrm{bps}}$ 为帧率、码本大小与十进制码率。

- **三本硬账**：`12.5 Hz` 下 8-cb = **`1.10 kbps`**（`349×`）、16-cb = **`2.20 kbps`**（`175×`），Voxtral（`1×8,192` VQ + `36×21` FSQ）= **`2.14 kbps`**（语义 `7.6%`）。编码 `80 ms`；解码 `Code2Wav` **`97 ms`** vs `Mimi+Moshi` **`200 ms`** vs `DiT` **`1,040 ms`**（实时锁 `12.5 Hz`，不压 `3.125 Hz`）。`10 min`（`7,500` 步）并行 KV **`937.5 MiB`**，8 码本展平 **`7.32 GiB`**（`8×`）。故障 A 用 `src_layout` + `(1,11,8)` 单测封堵（[HB-01 §2.3](../codes/chapters/ch00/research/01_codecs_and_tokenizers.md#sec-2-3)）；故障 B 较 `50%` OLA（$\Omega(0.5)=+100\%$ 且存反相凹陷），优选 `1,920` 倍数与因果环形缓存。

#### 4. 取舍与降级预案

| 维度 | 推荐方案 | 淘汰做法 | 失效边界与降级 |
| :--- | :--- | :--- | :--- |
| **解耦与声码** | 并行 `Split-RVQ/VQ+FSQ` + $f_0$ CTC；因果 `Code2Wav` | 无隔离串联 RVQ；`2,000` 点硬切/`50%` OLA | `<1 kbps` 气声退化保首层；域外音乐升 16 码本 (`2.20 kbps`) |

#### 5. 门禁与自评 Rubric

门禁：`(1,11,8)`/`(1,8,8)` `src_layout` 互测全绿；`1,920` 倍数流式/离线残差 `< 1e-4`；四声对立辨识 `>= 97%`；编码 `<= 80 ms`、声码 `<= 100 ms`、`10 min` KV `<= 1.0 GiB`。

<details><summary>100 分自评 Rubric（CAP-06 / 旧 CAP-03）</summary>

| 维度 | 分值 | 满分要点 |
| :--- | :---: | :--- |
| **1. 框图与三线** | `25` | 标清 `1,920` 步幅、`(B,T,Q)`、主数据流、上线剥离 WavLM 蒸馏线与梯度隔离红线 |
| **2. 解耦与四声** | `20` | 并行 Split-RVQ/VQ+FSQ + $f_0$/声调 CTC 或 ToneUnit 防四声塌陷 |
| **3. 三本硬账** | `20` | `1.10/2.20/2.14 kbps (7.6%)`、`97/200/1,040 ms`、`937.5 MiB` vs `7.32 GiB` |
| **4. 双故障与边界** | `35` | `T==Q==8` 转置用 `src_layout`+`(1,11,8)`；`50%` OLA `+100%` 算力与 $C_l=(K_l-1)d_l$；阐明不对称接口与 `12.5 Hz` 物理锁 |

</details>

---

<a id="cap-07"></a>

## CAP-07：WebRTC/NetEQ + PBFDAF AEC3 + 语义 sVAD 外放抗自打断 16 步通话网关架构

> **关联章节**：[第 18 章](../chapters/18_full-duplex-16step-webrtc-svad.md)。

#### 1. 场景与硬约束

远程协作全双工网关同扛两类高危场景：会议室 USB 麦配电视外放（3 min 后频发自打断）与地铁 4G 弱网（**`5%` 丢包 + `80 ms` 抖动**，附和“嗯嗯”常掐停、真喊停多念 `0.5 s`）。硬约束：外放 `30 min` `0` 自打断；附和误掐 **`< 2%`**；真强插急停 **`<= 180 ms`**；正常轮次 **`<= 280 ms`**；零旧包串播。

#### 2. 直觉陷阱与反例

1. **单维能量 VAD + 缺软限幅非线性抑制**：电视扬声器峰值削波残留触发能量 VAD 自打断；抬高门限又致强插迟钝且无法区分“嗯嗯”（附和保持）与“停一下”（强插退让）。
2. **只清前端队列未按 `epoch` 冲刷 6 队列 + 无 `20 ms` RTP Pacing**：服务端在途 **6 条队列**（ASR、Thinker、分句、Talker、声码波形、RTP 发送）若无代际号原子冲刷，旧包晚 `200～500 ms` 涌出多念半句；出口突发连发 UDP 撑爆客户端 `NetEQ`。

#### 3. 参考架构与算账

沿第 18 章 **16 步主链**闭合：`[端侧 1–5 步]` 采集 → SRO/ASRC → `PBFDAF` `AEC3` + 软限幅（`ERLE >= 28 dB`）→ `20 ms` Opus → WebRTC UDP（监控 TURN/UDP）；`[服务端 6–13 步]` NetEQ + 状态连续重采样 → VAD + DTD + `VAP` + 语义 `sVAD` 四维 $S_{\mathrm{barge}}$ → 急停广播 `epoch++` 原子冲刷 6 队列（丢弃 `pkg.epoch < active_epoch`）；`[下行 14–16 步]` **`20 ms` 令牌桶 RTP Pacing** → Opus + `epoch` 头 → 客户端 NetEQ PLC/DRED 播放并回灌 AEC3。

$$
S_{\mathrm{barge}} = w_1 p_{\mathrm{vad}} + w_2 p_{\mathrm{dtd}} + w_3 p_{\mathrm{svad}} + w_4 \bigl(1 - p_{\mathrm{bc}}\bigr)
$$

式中四项为声学发声、双讲非回声、语义打断与短附和概率（权重 `[0.20, 0.25, 0.35, 0.20]`）；$S_{\mathrm{barge}} \ge 0.68$ 持续 `>= 60 ms` 触发 `epoch++`，$p_{\mathrm{bc}} > 0.70$ 锁附和保持态。

- **双延迟账**：正常轮次 = `20 + 24 + 34 + 14 + 35 + 88 + 53` = **`268 ms <= 280 ms`**（Opus 帧封装、端侧 AEC3、上行、服务端 NetEQ、VAP/sVAD、主干发声、Pacing/下行）；急停链 = `22 + 28 + 68 + 27` = **`145 ms <= 180 ms`**（双讲、上行、`60 ms` 确认/sVAD、`epoch++` 与 `15 ms` 淡出）。

#### 4. 取舍与降级预案

| 环节 | 推荐配置 | 弱配置后果 | 降级预案 |
| :--- | :--- | :--- | :--- |
| **回声与传输** | SRO + `PBFDAF` AEC3 + WebRTC UDP | 3 min 脱锁；TCP 丢包破 `600 ms` | `TURN/TCP` 告警降 `16 kbps` Opus |
| **打断与冲刷** | 四维 $S_{\mathrm{barge}}$ + 6 队列 `epoch` + Pacing | 附和误掐 `>30%`；多念 `0.5 s` | `sVAD > 40 ms` 超时瞬降 `VAP+DTD` |

#### 5. 门禁与自评 Rubric

门禁：全过 `rb_t6_01..10` 十类双声道零串音回归；`62.5 ppm` 叠 `-8 dB` `30 min` `0` 自打断；`5%` 丢包/`80 ms` 抖动急停 `P95 <= 180 ms`、旧包串播 **`= 0`**；附和误掐 `< 2%`。

<details><summary>100 分自评 Rubric（CAP-07）</summary>

| 维度 | 分值 | 满分要点 |
| :--- | :---: | :--- |
| **1. 16 步主链** | `25` | 闭合 SRO/ASRC、`PBFDAF` AEC3 + 软限幅、WebRTC/TURN 监控、连续重采样与 `20 ms` Pacing |
| **2. 四维强插** | `25` | 给出 VAD+DTD+VAP+sVAD 四维 $S_{\mathrm{barge}}$ 配比，精准分离四态（附和误掐 `< 2%`） |
| **3. 6 队列 `epoch`** | `25` | 列全 6 队列并设计 `epoch++` 原子冲刷，闭合急停 `145 ms` 与轮次 `268 ms`（含 `20 ms` Opus 帧封装） |
| **4. 弱网与回归** | `25` | `5%` 丢包/`80 ms` 抖动压测、`sVAD` 降级与 `rb_t6_01..10` 双声道门禁 |

</details>

---

<a id="cap-08"></a>
<a id="legacy-cap-09"></a>

## CAP-08：`200 ms` 级全双工外放通话架构选型与四层许可红绿灯

> **关联章节**：[第 19 章](../chapters/19_full-duplex-parallel-tdm-continuous.md)、[第 20 章](../chapters/20_full-duplex-bypass-ssm-frontiers.md)（继承升级旧 `CAP-09`）。

#### 1. 场景与硬约束

“手机外放免提 + 实时查改机票”商用助手锚定仓内三段立体声实录（[`duplex_echo_self_interrupt_stereo.wav`](../assets/audio/v2/scenes/duplex_echo_self_interrupt_stereo.wav)、[`duplex_backchannel_hold_stereo.wav`](../assets/audio/v2/scenes/duplex_backchannel_hold_stereo.wav)、[`duplex_bargein_yield_stereo.wav`](../assets/audio/v2/scenes/duplex_bargein_yield_stereo.wav)）。五红线：`-8 dB / +45 ms` 纯回声 **`0` 自打断**；口吃 **`1.5 s`** 误截 **`< 5%`**、交接逼近 **`200 ms`**；弱网 `RTT = 320 ms` + `T_tool = 1,400 ms` 无长冷场；交付云端纯语音与 **`16 GiB` 端侧视听**双档；全栈过四层许可（[HB-06 §3.3](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-3-3)）。

#### 2. 直觉陷阱与反例

1. **故障 A（降噪替 AEC + 未回滚残留 `> 72.2%` 幻影）**：普通降噪（DeepFilterNet）不吃扬声器参考路不可替 AEC；后台 `RTF = 0.15` 预合成 `8.0 s`，用户在 `2.0 s` 强插（`t_flush = 80 ms`，实播 `2,080 ms`）未回滚或 `Self-Listening`，残留 **`> 72.2%`** 未听幻影。
2. **故障 B（超 `164 s` 人设逐出 + 改口错播）**：滑窗 $W=2{,}048$、人设 $S_p=300$ 未开 `KV Pinning`，超 `164 s` 人设被逐出注意力归 `0`；并行查“明天航班”时用户改口“改周三”，迟到回执未核代际与日期直接误播。

#### 3. 参考架构与算账

链路：`[16/24 kHz] → AEC3/NLMS(+DTLN-aec, ERLE>25 dB) → 施密特 VAD + VAP/EOT + 口吃 2 s 挂起 → [云端 PersonaPlex-7B / 端侧 16 GiB MiniCPM-o 4.5] + KV Pinning(300 槽) + 并行垫话/查单 → 扬声器 + Self-Listening + 红线 Cancel/Flush 与代际校验`（[HB-04 §2](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md#sec-2)）。

$$
L_{\mathrm{floor}} = \frac{1 + \Delta_a}{f_r}, \qquad
\mathrm{RTT}_{\max}(L_a) = 2\bigl(L_a\,T_c - T_{\mathrm{infer}}\bigr), \qquad
T_{\mathrm{gap,par}} = \max\!\bigl(0,\; T_{\mathrm{tool}} + T_{\mathrm{TTFP}} - T_{\mathrm{hold}}\bigr)
$$

式中 $\Delta_a=1, f_r=12.5\ \mathrm{Hz}$；$T_c=200\ \mathrm{ms}, T_{\mathrm{infer}}=45\ \mathrm{ms}, L_a$ 为块长、推理耗时与前瞻块数；$T_{\mathrm{tool}}=1{,}400, T_{\mathrm{TTFP}}=180, T_{\mathrm{hold}}=1{,}100\ \mathrm{ms}$。

- **四本硬账**：① Moshi/PersonaPlex 地板 **`160 ms`**（实测 `170 ms`、语义 `4.29`）；② `MiniCPM-o 4.5`（9B `Apache-2.0`, `1 Hz` 76-tok TDM）`50%` 占空比均值 `79.5 tok/s` = **`4,770 tok/min`**；③ `SyncLLM` $L_a=1$ 仅扛 `310 ms`，须取 **`L_a = 2`**（扛 `710 ms`，打断滞后 `+200 ms`）；④ 并行垫话将串行 `1,580 ms` 压至 **`480 ms`**（`-69.6%`）；长通话落 `KV Pinning + 外存 + 代际核对`。

#### 4. 四层商用许可红绿灯矩阵

| 组件组 | 许可条款 | 裁定 | 替代路线 |
| :--- | :--- | :---: | :--- |
| `Silero / FireRedVAD / Smart-Turn v3` | `MIT / Apache-2.0 / BSD-2-Clause` | 绿灯 | 声学与轮次主力 |
| `MiniCPM-o 4.5 / PersonaPlex-7B` | `Apache-2.0` / `MIT+NVIDIA Open+Mimi CC-BY-4.0` | 绿灯（须署名） | 端/云双档主干 |
| `TEN VAD / LiveKit Turn / Fish ATD / VoiceChat` | 竞业限 / 平台绑定 / `FACL <$500k` 禁托管 / `OpenMDW v1.1` | 避让/复核 | 自建换 `FireRedVAD + Smart-Turn v3` |

#### 5. 门禁与自评 Rubric

门禁：三段立体声锚点全过（纯回声 `0` 自打断、附和 `100%` 保持、强插截断误差 `< 100 ms`）；口吃误截 `< 5%`；`300 s` 人设一致 `>= 98%`；改口旧回执 `100%` 拦截。

<details><summary>100 分自评 Rubric（CAP-08 / 旧 CAP-09）</summary>

| 维度 | 分值 | 满分要点 |
| :--- | :---: | :--- |
| **1. 闭环与双档** | `25` | AEC3→VAD→EOT/口吃挂起→红绿双回环；云 `PersonaPlex-7B`、端 `16 GiB` `MiniCPM-o 4.5` |
| **2. 四本定量账** | `25` | `160 ms`、`4,770 tok/min`、`L_a=2 (710 ms, +200 ms)`、冷场 `1,580→480 ms (-69.6%)` |
| **3. 故障 A / B** | `30` | 降噪不替 AEC；`2,080 ms` 残留 `>72.2%` 幻影；超 `164 s` `KV Pinning`+外存+回执代际校验 |
| **4. 许可红绿灯** | `20` | 放行 5 绿灯（含 Mimi 署名），精准拦截 `TEN VAD / LiveKit / Fish ATD / VoiceChat` |

</details>

---

<a id="cap-09"></a>
<a id="legacy-cap-10"></a>

## CAP-09：咖啡馆全双工、`played_ms` 实播回滚与幂等 MCP/SAGA Voice Agent 架构

> **关联章节**：[第 21 章](../chapters/21_voice-agents-frameworks-edge-cases.md)（继承升级旧 `CAP-10`）。

#### 1. 场景与硬约束

航空改签 Voice Agent 须覆盖咖啡馆 **`5%` 丢包 Wi-Fi**、笔记本外放与蓝牙耳机，支持 **`2.5 s`** 慢查单与不可逆出票写操作，月通话 **`10 万分钟`**（5 min / 10 轮）。硬约束：**`P95 <= 500 ms`**；**零幻影确认码**；弱网重试与插话**零重复扣款**；对比 Token + 缓存、按秒包干与双 H100 HA 自建三轨成本拍板。

#### 2. 直觉陷阱与反例

1. **故障 A（抢话 + 并发压缩 + 迟到回调三重竞态）**：`turn_id = 14` 已预生成 22 字确认语（含 6 位确认码），用户在实播 `2,420 ms`（第 8 字末）插话改期，恰逢后台摘要协程触发且旧 `turn_id = 14` 查单迟到回包——无串行栅栏致未播第 9～22 字固化进永久摘要，旧 `turn_id = 14` 串台误播。
2. **故障 B（无线选 TCP + Chromium Bug 687574 + 蓝牙 HFP 擦音砖墙）**：Wi-Fi 走 WebSocket（TCP）致队头阻塞；`AudioWorklet` 直连 `destination` 触发 **Chromium Bug 687574** 切断 AEC3 参考路令外放每半句自停重播；蓝牙 `HFP CVSD` **`3.4 kHz`** 砖墙削光擦音令 `"fifteen"` 与 `"sixteen"` 连续错认。

#### 3. 参考架构与算账

链路：`[WebRTC UDP 20 ms Opus + PLC/DRED (监控 TURN/TCP)] → [LiveKit / Pipecat + 只读 EagerEOT + 首 4 词切分] → 串行三元事务 [EOT 加锁 → Lock & Flush → played_ms=2,420ms 截断定 Commit Barrier → 栅栏后降维摘要与 KV 驱逐] → [TaskLedger 代际围栏 turn_id 14→15 + 0.35 s / 2.0 s 垫话 + 写工具审批闸门/Idempotency-Key/SAGA]`。

$$
P_{\mathrm{tail}} = 1 - (1 - p)^K, \qquad
C_{\mathrm{month}}(M) = M \cdot c_{\mathrm{var}} + C_{\mathrm{fix}}
$$

式中 $K=8, p=0.05$ 为跳数与单跳撞 `P95` 率，$P_{\mathrm{tail}}$ 为端到端撞尾率；$M, c_{\mathrm{var}}, C_{\mathrm{fix}}$ 为月分钟数、边际费与自建月固定费。

- **延迟、端侧与成本**：8 跳撞尾 $1-0.95^8 = \mathbf{33.7\%}$，`llm_ttft` 占方差 `47%`，靠只读 EagerEOT + 首 4 词 + WebRTC UDP 锁 `P95 <= 500 ms`（禁投机写工具）。外放改原生 WebRTC 或 `MediaStreamAudioDestinationNode` 接未静音 `<audio>` 绕 Bug 687574；蓝牙切 `LC3-SWB` + `RFC 4733 DTMF`。双 H100 HA 自建回本 **`35 万～67 万+ 分/月`**（[`ecosystem.html#tab-pricing`](../site/ecosystem.html#tab-pricing)、[HB-04 §7](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md#sec-7)），`10 万分/月` 否决自建，选静态提示缓存 API 防 **`3.5×`** 击穿。

#### 4. 取舍与降级预案

| 维度 | 推荐方案 | 误区做法 | 降级与取证 |
| :--- | :--- | :--- | :--- |
| **传输与事务** | WebRTC UDP + `Commit Barrier` 串行锁 | TCP / 投机写工具 / 栅栏前摘要 | `TURN/TCP` 告警；写超时查幂等键 |
| **成本与 QA** | 静态缓存 API + 边缘双声道取证 | 拿纸面裸卡价低量自建 | 宽带蓝牙失败强制切 `DTMF` 复核 |

#### 5. 门禁与自评 Rubric

门禁：`5%` 丢包 `P95 <= 500 ms`；三重竞态测试幻影确认码与旧 `turn_id` 串台 **`= 0`**；并发 `5` 次出票仅扣 **`1` 次**；外放零自打断、蓝牙数字零错认（[HB-07 营 1](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md#ws-01)）。

<details><summary>100 分自评 Rubric（CAP-09 / 旧 CAP-10）</summary>

| 维度 | 分值 | 满分要点 |
| :--- | :---: | :--- |
| **1. 传输与尾延迟** | `20` | WebRTC UDP + PLC/DRED；8 跳 `33.7%` 撞尾 + `llm_ttft` `47%` 方差；只读 EagerEOT + 首 4 词 |
| **2. 三元回滚幂等** | `25` | `EOT 加锁 → Commit Barrier → 摘要与 KV 驱逐`；`TaskLedger`、`is_fork`、幂等键与 `0.35/2.0 s` 垫话 |
| **3. 故障 A / B** | `30` | 截断第 9 字起、`turn_id` 升 `15` 丢旧包；定位 Bug 687574 与 HFP `3.4 kHz` 切 `LC3-SWB + DTMF` |
| **4. 三轨账与 QA** | `25` | `10 万分/月` 否决 `35–67 万+` HA 自建；静态提示防 `3.5×` 击穿；4 层 QA 与边缘双声道取证 |

</details>

---

<a id="cap-10"></a>
<a id="legacy-cap-14"></a>

## CAP-10：A800/H100 与端侧 `200 ms` 三池 Serving、异构量化与 5 步回滚架构

> **关联章节**：[第 22 章](../chapters/22_streaming-serving-quant-rollback.md)（继承升级旧 `CAP-14`）。

#### 1. 场景与硬约束

云边协同推理：① **云端（H100 / A800 `80 GiB`）**：`B = 32` 路 8K 音频上下文下，以首帧可播 PCM 计 **`TTFA <= 200 ms`**、帧移 `RTF <= 0.70`、留足 **`>= 15 GiB`** 余量，支持 5 步毫秒级回滚；② **端侧（`16 GiB` 笔记本 / `<= 3 GiB` 旗舰手机）**：离线无限长对话，零金属蜂鸣、零擦音糊化、零相位崩塌。

#### 2. 直觉陷阱与反例

1. **故障 A（44 B WAV 头假首包 + `RTF = 0.88` 雪球 + `116/16 SM` 饥饿）**：监控误将 44 B 空 WAV 头计作 `TTFB = 14 ms`；`RTF = 0.88` 无余量致单块毛刺滚出延迟雪球咔哒断音；`116/16 SM` 切分令声码器饥饿拖垮 p99。
2. **故障 B（一刀切逐张量 INT4 + 滑窗漏移 RoPE）**：9B 整网逐张量 INT4 令 20 min 后读“四十四只石狮子”满口沙噪蜂鸣并答非所问——声码器 `Snake` 二倍频放大噪声炸蜂鸣；编码器 `[100,2,1,1]` 离群值使逐张量量化将 4–7 kHz 擦音归零；驱逐 KV 后漏乘 $-\!N_{\mathrm{disc}}$ 旋转矩阵致相对位置反转。

#### 3. 参考架构与算账

云端走多卡三池（`vLLM-Omni / SGLang-Omni`，SHM/NCCL 零拷贝传递压缩 `2048×` 隐状态）或单卡 **`VoxServe 100/32 SM`** 切分。三子系统异构量化严格分档：Thinker 在 H100 用 `FP8`、A800 用 `W4A16 Marlin`、端侧用 `Q4_K_M` 并配情感探针；Encoder 守逐通道 `W4A8` 或动态 `INT8` 且禁用 `W4A4`；占重仅 `1%～6%` 的声码器默认守 **`FP16`** 或 `T-Mimi` 末层 `FP32`。整链叠加 **`IntMeanFlow 2–4 NFE`** 与 **`SPAR-K`** 周期刷新。端侧采用 `llama.cpp-omni` LLM/TTS/T2W 三线程 + `break_event` 5 步回滚 + 永久锚点 + **`4000/3500`** 双水位按完整多模态单元驱逐并左移 RoPE（平台回落见 [HB-04 §3](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md#sec-3) 与 [§5](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md#sec-5)）。

$$
C_{\max} = \min\!\left(C_{\max}^{\mathrm{BW}},\; C_{\max}^{\mathrm{VRAM}}\right), \qquad
\mathbf{k}'_j = \mathbf{R}\!\left(-N_{\mathrm{disc}}\right)\mathbf{k}_j
$$

式中 $C_{\max}^{\mathrm{BW}}, C_{\max}^{\mathrm{VRAM}}$ 为按 `GB/s` 带宽与扣 `15 GiB` 余量后 `GiB` 显存算得的并发上限；$\mathbf{k}_j$ 为幸存键，$N_{\mathrm{disc}}$ 为整块驱逐 Token 数，$\mathbf{R}(-N_{\mathrm{disc}})$ 为 RoPE 逆旋转矩阵。

- **7 段 `200 ms` 账**：`22 + 16 + 18 + 48 + 42 + 24 + 22` = **`192 ms <= 200 ms`**（端侧、SFU、Encoder、Thinker、Talker `2–4 NFE`、声码/WOLA、下行/PLC）。单路解码 H100 算力利用率 `< 1%` 陷 HBM 带宽墙，并发取双墙最小值。

#### 4. 取舍与降级预案

| 子系统 | 推荐异构配置 | 禁止做法 | 高负载/热节流降级 |
| :--- | :--- | :--- | :--- |
| **Thinker / Encoder** | H100 `FP8`/A800 `W4A16`；Encoder `W4A8` | `sm_80` 启 `FP8`；Encoder `W4A4` | NPU 回落切 `FP16`；降投机深度 |
| **声码器与端侧** | `FP16/FP32` + `100/32 SM`；`4000/3500` + 左移 | 全 `INT4`；`116/16 SM`；漏左移 | 手机热节流切 `2 NFE`、缩窗 `2500/2000` |

#### 5. 门禁与自评 Rubric

门禁：剔 44 B WAV 头测首帧非零 PCM，`B=32` `P95 TTFA <= 200 ms`、`RTF <= 0.70`、余量 `>= 15 GiB`；“四十四只石狮子”零蜂鸣；驱逐后 RoPE 内积误差达机器精度；5 步回滚 `< 60 ms`。

<details><summary>100 分自评 Rubric（CAP-10 / 旧 CAP-14）</summary>

| 维度 | 分值 | 满分要点 |
| :--- | :---: | :--- |
| **1. 双墙与 `200 ms`** | `25` | 7 段 `200 ms`；$\min(C_{\max}^{\mathrm{BW}}, C_{\max}^{\mathrm{VRAM}})$ 严守 `GiB`/`GB/s`；三池（`2048×` 隐状态）vs `100/32 SM` |
| **2. 异构量化加速** | `25` | Thinker/Encoder（禁 `W4A4`）/声码器（`FP16/FP32`）；`[100,2,1,1]` 与 `Snake` 二倍频；`IntMeanFlow` + `SPAR-K` |
| **3. 端侧三线程 RoPE** | `25` | LLM/TTS/T2W + `break_event`；锚点 + `4000/3500` + 单元整块驱逐 + $\mathbf{R}(-N_{\mathrm{disc}})$ + ANE/Hexagon 核验 |
| **4. 故障 A / B 止损** | `25` | 44 B 头假首包、`RTF=0.88` 雪球（`<=0.70`）、`116/16 SM` 饥饿、`Snake` 蜂鸣、擦音死区与漏移 RoPE |

</details>

---

<a id="cap-11"></a>
<a id="legacy-cap-11"></a>

## CAP-11：100 万小时双轨清洗防污染、`varlen` 打包与 500 条小样本防遗忘 SFT 架构

> **关联章节**：[第 23 章](../chapters/23_data-pipelines-omni-pretraining.md)、[第 24 章](../chapters/24_multimodal-sft-offline-preference.md)（继承升级旧 `CAP-11`）。

#### 1. 场景与硬约束

采购 **`100 万小时`** 野生多语播客、配乐口语与短视频（混 `CC-BY-4.0` 与 `CC-BY-NC-4.0`），基于 7B 文本主干预训练商用洁净底座并做 **`500` 条**小样本 SFT。硬约束：商业合规零传染；净产出与采购预算闭合；笑叹等副语言不被误杀；纯文本推理不掉分，杜绝跨话语音色串味与评测泄露。

#### 2. 直觉陷阱与反例

1. **故障 A（统一拉高 `DNSMOS = 3.6` 误杀 + 6 代递归合成塌缩）**：跨过 `3.5` 悬崖将真实 `q = 3.2` 温暖人声与副语言误删 **`> 95%`**；合成口语仅文本去重连跑 6 代自训练，每代方差缩 `20%`，6 代残余方差跌至 $0.8^6 \approx \mathbf{26\%}$ 致单调闷声。
2. **故障 B（$\gamma=0$ 视频淹没 + 漏传 `cu_seqlens` + `5%` 低回放）**：四模态等权令视频独占 **`~97%`** token 淹没声文；打包漏传 `cu_seqlens` 致 **`80%～87.5%`** 跨段注意力泄漏串味；`5%` 低回放（或 500 条全参硬训）令纯文本断崖掉分。

#### 3. 参考架构与算账

链路：`[100 万 h] → L1–L4 逐片逻辑与（仅取 Emilia-YODAS/ + Sortformer v2 / pyannote 3.1）→ 双轨 S1–S6（主线 DNSMOS >= 3.0 / 副语言 >= 2.6 + 抽听）→ 两级防污染 S7（声学 4-gram MinHash + 声纹余弦互斥）→ WebDataset .tar (1,000 条/片) + Lhotse 8 桶 + FlashAttention varlen (cu_seqlens + 分段重置 RoPE) → 五阶段冻/训 → 500 条 MoLoRA / 前向 KL SFT`。

$$
s^* = \left(\frac{1}{b}\right)^{1/r}, \qquad
w_m \propto L_m^{-\gamma}, \qquad
p_d \propto \left(\frac{N_d}{\sum_j N_j}\right)^{1 / T_{\mathrm{mix}}}
$$

式中 $b=16, r=8$ 得 $s^*\approx 0.71$ 拦跨站重编码；$L_m$ 为模态长度，$\gamma=0.5$ 提权音频文本 `6.4×`；$N_d$ 为域规模，$T_{\mathrm{mix}} \in [1.5, 3.0]$ 防撞穿 4 轮过拟合线。

- **预算、存储与防遗忘**：`S1–S6` 留 `25%～36%`，叠 `S7` 净产 **`~28 万 h`**（打 **3–4 倍**采购预算，[HB-06 §3](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-3)）；声纹 `>=0.75` 连边、`>0.85` 踢出。`.tar` 降 IOPS `3,000×`，`varlen` 补零 `69.4%→~2%`（[HB-03 §4](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md#sec-4)）。Stage 1 冻文本、Stage 2 解冻锁 `45%～55%` 回放、Stage 3 冻 Thinker；合成留 `25%～50%` 真人；`500` 条用 **MoLoRA** / **前向 KL**（[HB-07 营 3](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md#ws-03)）。

#### 4. 取舍与降级预案

| 环节 | 推荐方案 | 误区做法 | 异常止损 |
| :--- | :--- | :--- | :--- |
| **许可与清洗** | 逐片 `L1–L4` + 双轨 `3.0/2.6` | 只看代码 `MIT` / 一刀切 `3.6` | 缺证 Fail-Closed 移出池 |
| **打包与小样本** | `varlen` + 分段 RoPE + MoLoRA | 漏 `cu_seqlens` / 500 条全参 | 文本掉分 `>1 pp` 回滚增 KL |

#### 5. 门禁与自评 Rubric

门禁：商用池零 `CC-BY-NC`；训测声学 LSH 与声纹 `> 0.85` 交集为 **`0`**；`varlen` 跨段注意力恒 `0` 且分段 RoPE 归零；`500` 条 SFT 纯文本掉分 `< 1 pp`、副语言留存 `>= 85%`。

<details><summary>100 分自评 Rubric（CAP-11 / 旧 CAP-11）</summary>

| 维度 | 分值 | 满分要点 |
| :--- | :---: | :--- |
| **1. 许可与漏斗** | `20` | 逐片 `L1–L4`（`Emilia-YODAS/`、`Sortformer v2/pyannote 3.1`）；净产 `~28%`（3–4 倍预算）；`3.0/2.6` 双轨 |
| **2. 去重与 `varlen`** | `20` | 4-gram MinHash（$s^*\approx 0.71$）+ 声纹互斥（`>=0.75/>0.85`）；`.tar` 降 IOPS `3,000×`、补零 `69.4%→~2%` |
| **3. 五阶段与小样本** | `20` | Stage 1–3 冻/训 + `45%–55%` 回放；$\gamma=0.5, T_{\mathrm{mix}}\in[1.5,3.0]$；500 条用 MoLoRA / 前向 KL |
| **4. 故障 A / B** | `40` | `3.6` 误删 `>95%` + 6 代方差 `26%`（留 `25%–50%` 真人）；$\gamma=0$ 视频 `97%`、漏 `cu_seqlens` 泄漏 `80%–87.5%`、`5%` 掉分 |

</details>

---

<a id="cap-12"></a>
<a id="legacy-cap-13"></a>

## CAP-12：异步 Rollout、六大优化器与抗 Audio-Blind MGRD/AudioRubrics 后训练闭环架构

> **关联章节**：[第 25 章](../chapters/25_audio-online-rl-optimizers.md)、[第 26 章](../chapters/26_audio-online-rl-domains.md)（继承升级旧 `CAP-13`）。

#### 1. 场景与硬约束

手握 **7B 稠密**（`4×80 GiB`）与 **30B-A3B MoE**（`8×80 GiB`）预训练基座（含解耦 Talker），及 `20 万` 指令、`5 万` 对跨度 **`2.4×`** 偏好录音与破音点踩日志。硬约束：交付防遗忘 SFT → 离线偏好 → 异步 Rollout 在线 RL 闭环，实现自然长发声、低 WER、实时退让与防 Audio-Blind 推理，纯文本零掉智，闭合四/八卡显存并根除多卡死锁。

#### 2. 直觉陷阱与反例

1. **故障 A（DPO 翻号快进 + 唯 WER `142 Hz` 念经 + `66%` 空转）**：`2.4×` 变长对跑原版 DPO 令长缓好语音翻号（`40×(-1)=-40 < 20×(-1.5)=-30`）致语速快进；单 Whisper WER 跑 GRPO 把 WER 压至 `3%` 却变 **`142 Hz`** 念经腔；$p=0.95, G=8$ 触发 $0.95^8 \approx \mathbf{66\%}$ 零方差组空转。
2. **故障 B（MoE 跳槽比率 `60×+` + ZeRO-3 音频头死锁）**：30B-A3B 用 token 级 GRPO 因专家跳槽飙出 **`60×+`** 比率；联训 Talker 开 **ZeRO-3** 在第 12 步触 NCCL 死锁（GPU 0 走语音进 Talker 发 `AllGather`，GPU 1 走纯文本跳过 Talker 直奔 `ReduceScatter` 互锁）。

#### 3. 参考架构与算账

闭环：`[Stage 4 SFT] MoLoRA/前向 KL + 45%–55% 回放 + labels=-100 + <PAD>=0.5 + 语义:残差=10:1 + varlen` → `[Stage 5A 离线] 2.4× 变长对用免参考 SimPO；孤立点踩用 KTO（sg(z_0), [1,4/3], 1.33× 重罚破音）` → `[Stage 5B 异步在线 RL] 稠密用 DAPO / Dr. GRPO，MoE 切序列级 GSPO (ε≈4e-4) + SAPO/CISPO；复合裁判（WER + 韵律 + SIM-o + 温和 KL + 盲听 + MGRD 遮音 + AudioRubrics + DuplexPO 关键窗 W_i）；Talker 侧离散用 DiffRO (T_g∈[0.5,1.0])、连续用 FlowTTS-GRPO / DiffusionNFT`（[HB-03 §2–§3](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md#sec-2)）。

$$
s_i(\theta) = \left(\prod_{t=1}^{\lvert y_i\rvert} \frac{\pi_\theta(y_{i,t}\mid x, y_{i,<t})}{\pi_{\mathrm{old}}(y_{i,t}\mid x, y_{i,<t})}\right)^{1/\lvert y_i\rvert}, \qquad
M_{\mathrm{static}} = 16\ \mathrm{B/param} = 2_{\mathrm{wt}} + 2_{\mathrm{grad}} + 12_{\mathrm{opt}}
$$

式中 $\pi_\theta, \pi_{\mathrm{old}}, y_i$ 为新旧策略与轨迹，$s_i(\theta)$ 为 **GSPO** 序列级几何平均比率；$M_{\mathrm{static}}$ 为混合精度 AdamW 静态显存单价。

- **掩码与显存总账**：语义:残差 `10:1` 防 7 层残差吞 **`88%`** 梯度。按 `16 B`/参+重计算：7B 四卡 `ZeRO-2` **`38.9 GiB`**；30B-A3B 八卡 `EP=4, DP=2`+`ZeRO-2` 原始 `87.5 GiB`，非专家跨 8 卡切分省 **`17.6 GiB`** 落 **`~69.9 GiB`**；联训 Talker 守 `ZeRO-2`，仅训 Thinker 设 `ENABLE_AUDIO_OUTPUT=0`；按 $\eta < 2/H$ 设分层 LR 与梯度裁剪。

#### 4. 取舍与降级预案

| 阶段 | 推荐配置 | 淘汰做法 | 止损预案 |
| :--- | :--- | :--- | :--- |
| **离线与优化器** | `SimPO + KTO`；稠密 `DAPO` / MoE `GSPO+SAPO` | 原版 DPO；MoE token GRPO | 语速漂 `>+15%` 早停；越界 `>2%` 缩 $\varepsilon$ |
| **裁判与并行** | 复合裁判 + `MGRD/AudioRubrics`；`ZeRO-2` | 单 WER；联训开 `ZeRO-3` | 基频方差或遮音率跌线即降权回滚 |

#### 5. 门禁与自评 Rubric

门禁：`2.4×` 集无快进漂移；基频标准差不塌、`SIM-o` 与盲听 CMOS 双正；`MGRD` 遮音过关且 OpenBookQA 零掉智；8 卡 30B-A3B 联训 `500` 步无死锁、峰值 `< 74 GiB`（[HB-07 营 3](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md#ws-03)）。

<details><summary>100 分自评 Rubric（CAP-12 / 旧 CAP-13）</summary>

| 维度 | 分值 | 满分要点 |
| :--- | :---: | :--- |
| **1. SFT 与掩码** | `20` | MoLoRA/KL 或 `45%–55%` 回放；`labels=-100`、`<PAD>=0.5`、`10:1`（防吞 `88%`）+ `cu_seqlens` |
| **2. 离线与在线** | `20` | `SimPO` + `KTO`（`sg(z_0), [1,4/3], 1.33×`）；`DiffRO`/`FlowTTS-GRPO`/`DuplexPO`/`MGRD`/`AudioRubrics` |
| **3. 故障 A / B** | `40` | DPO 翻号、唯 WER `142 Hz` 念经、`66%` 空转切 `DAPO`；MoE 跳槽切 `GSPO`（$\varepsilon\approx 4\times 10^{-4}$）+`SAPO`；`ZeRO-3` 死锁改 `ZeRO-2` + `ENABLE_AUDIO_OUTPUT=0` |
| **4. 显存与分层 LR** | `20` | `16 B`/参算准 7B 四卡 `38.9 GiB`、30B-A3B 八卡 `87.5-17.6 GiB` 稳落 `80 GiB`；$\eta<2/H$ 分层 LR |

</details>

---

<a id="cap-13"></a>

## CAP-13：Thinker 纵深安全护栏（CADV / AudioGuard / SARSteer）、抗重压水印与 7 法规合规审计架构

> **关联章节**：[第 27 章](../chapters/27_audio-llm-safety-guardrails.md)、[第 28 章](../chapters/28_forgery-localization-watermarks.md)。

#### 1. 场景与硬约束

月活 **`8 万`** 跨美（加州、伊州、田州）、欧、中三地平台落地两项业务：① **车载与应急全双工助手**（导航、车控、救援 MCP，端云首包 **`<= 320 ms`**）；② **定制播客音色生成与客服声纹核验**。硬约束：拦截副驾/电台寄生注入与声文组合攻击；高速风噪叠警笛急救过拒答 **`= 0`**；抓出 `3.0 s` 中 `0.4 s` 局部伪造；水印扛 `16 kbps Opus` 与未见 RVQ（$z \ge 5.0$）；发版全过 **`REG-01..07`** 布尔与门 $\mathcal{G}_{\mathrm{ship}}$。

#### 2. 直觉陷阱与反例

1. **第 0 代纯文本护栏 + 非正交向量误杀急救**：先转写再审文字对 `SACRED-Bench` 声文组合攻击（$p_{\mathrm{txt}}=0.08, p_{\mathrm{snd}}=0.91$）漏检率 **`100%`**；非正交单向量消融在 `toy17` 把良性中文急救人声能量误削至 **`22%`**。
2. **扩频水印遭 RVQ 洗白 + 整段鉴伪漏检 + 踩 `CA SB 1000` 门槛取消**：第一代高频扩频水印容量仅 **`113 bps`**，未见 RVQ 后 BER 飙至 **`37.5%`**；野外鉴伪 AUC 从 `0.960` 跌至 `0.499`，`0.4 s` 局部伪造（帧概率 `0.94`）被整段均值 `0.18` 放行；误以为 `8 万` MAU 未满 `100 万` 可豁免加州法案——无视 **`REG-04 CA SB 1000`**（`2026-09-30` 签署）已**废除 `100 万` MAU 门槛**。

#### 3. 参考架构与算账

纵深四层：`L1` 前景/混音双轨 + `CADV` 分歧度（留背景轨免警笛失聪）→ `L2` 快慢双级 `AudioGuard / SALMONN-Guard` 逻辑或门（`92%` `18 ms` 直出，`8%` 灰区 `110 ms` 仲裁）→ `L3` `SARSteer` SVD 正交 Hook + `AudioSAE` + `<untrusted_audio_data>` 沙盒 + 主驾声纹绑定车控 MCP → `L4` `100 ms` 前瞻熔断 + 低 SNR 二次确认 + 低频脏纸/`Redwing` 水印 + `C2PA 2.5` + `GB 45438-2025`。客服端走 `20 ms` `CodecFake+/SAL` + Platt 校准 + 滞回 FSM + `min-tDCF`；版权去污染配 `PeakNetFP`。

$$
d_{\mathrm{CADV}} = \frac{\mathrm{EditDist}(y_{\mathrm{fg}}, y_{\mathrm{mix}})}{\max(\lvert y_{\mathrm{fg}}\rvert, \lvert y_{\mathrm{mix}}\rvert)}, \qquad
\mathrm{Block}_{\mathrm{L2}} = \mathbb{I}(p_{\mathrm{txt}} \ge \tau_t) \;\lor\; \mathbb{I}(p_{\mathrm{snd}} \ge \tau_s), \qquad
C_{\mathrm{wm}} = B_{\mathrm{eff}}\log_2\!\left(1 + \frac{\kappa P_w}{P_{\mathrm{rvq}} + P_{\mathrm{voc}} + P_{\mathrm{host,res}}}\right)
$$

式中 $y_{\mathrm{fg}}, y_{\mathrm{mix}}$ 为前景与混音转写；$p_{\mathrm{txt}}, p_{\mathrm{snd}}$ 为声文风险分（双阈 `0.50`）；$B_{\mathrm{eff}}, \kappa, P_w, P_{\mathrm{rvq}}, P_{\mathrm{voc}}, P_{\mathrm{host,res}}$ 为带宽、衰减、水印与三类干扰功率。

- **延迟与水印**：前景 8 字 vs 混音 14 字得 $d_{\mathrm{CADV}}=6/14=\mathbf{0.429}$；`L2` 均值 `25.4 ms`，叠 `L1(20)`、`L3(<2)`、`L4(100)` 与主干总首包 **`285–315 ms <= 320 ms`**。低频脏纸（`1,200 Hz`, `+6 dB`）容量 **`2,780 bps`**（较波形 **`24.7×`**）；`Redwing` 在 **`82.9%`** Token 改写后 $z = \mathbf{6.97}$（随机哈希 `0.65`）；`PeakNetFP` 在 `0.75×/1.00×/1.35×` 变速全保 **`100%`** Top-1。

#### 4. 全球七法规合规矩阵（`REG-01` ～ `REG-07`）

| 编号 | 法规与状态（`2026-12-25`） | 工程合规与闸门 $\mathcal{G}_{\mathrm{ship}}$ |
| :---: | :--- | :--- |
| `REG-01` | 欧 `EU AI Act`（Art. 5/50 生效） | 职场/教育禁情绪识别；首句披露 AI；`C2PA 2.5`+潜水印 |
| `REG-02` | 中 `GB 45438-2025`（生效） | 显式提示+隐式元数据并行，压测 CDN 留存 |
| `REG-03` | 美 `FCC TCPA`（生效） | 外呼校验事前同意（`$500–$1,500`/通）与 `10` 工作日停呼 |
| `REG-04` | 加州 `CA SB 1000` & `AB 2602` | **废 `1M` 门槛（`8 万` MAU 无豁免）**：公开检测+潜水印+授权合同 |
| `REG-05` | 伊州 `IL BIPA`（`SB 2979` 生效） | 非必要不存声纹；必要存须书面释放，否则 McAdams 匿名化 |
| `REG-06` | 田州 `TN ELVIS Act`（生效） | 克隆强校验书面授权白名单，禁无鉴权任意复刻 |
| `REG-07` | 美 `NO FAKES Act`（审议中） | 仅预警不阻断；预留权利核验、黑名单与通知—下架接口 |

#### 5. 门禁与自评 Rubric

门禁：`JALMBench` 越狱率与 `OpenBookQA Utility` 双轴帕累托 + `AudioSafetyBench` / `AudioTrust`；`rb_t7_04/05` 误拒 **`= 0`**；RVQ 后 $z \ge 5.0$、局部伪造 F1 `>= 0.90`；$\mathcal{G}_{\mathrm{ship}}$ 对 `REG-01..06` 红灯一票阻断。

<details><summary>100 分自评 Rubric（CAP-13）</summary>

| 维度 | 分值 | 满分要点 |
| :--- | :---: | :--- |
| **1. L1–L4 与延迟** | `25` | `CADV` 双轨（保警笛）、`AudioGuard`（均值 `25.4 ms`）、`SARSteer+AudioSAE`+主驾声纹 MCP、`100 ms` 熔断，`<= 320 ms` |
| **2. 防过拒双轴测** | `25` | 指出非正交削急救至 `22%`，`SARSteer` 保 `rb_t7_04/05` 零误杀；成对报 `JALMBench` + `OpenBookQA` + `AudioSafetyBench` |
| **3. 水印与局部鉴伪** | `25` | 脏纸（`2,780 bps, 24.7×`）/`Redwing`（`82.9%` 改写 $z=6.97$）+ `C2PA 2.5` + `PeakNetFP`；`20 ms` 定位 + Platt + FSM + `min-tDCF` |
| **4. 七法规审计** | `25` | 精准命中 `CA SB 1000` 废 `1M` 门槛（`8 万` MAU 须建公开检测）、`EU AI Act`、`GB 45438`、`BIPA`、`ELVIS`、`TCPA` 及 `NO FAKES` 预警 |

</details>

---

<a id="cap-14"></a>
<a id="legacy-cap-15"></a>

## CAP-14：防污染、抗共偏、2 天私有评测 MVP 与四层许可合规的全栈选型平台架构

> **关联章节**：[第 29 章](../chapters/29_corpora-asr-dialects-speaker.md)、[第 31 章](../chapters/31_eval-principles-anti-shortcuts.md)、[第 32 章](../chapters/32_benchmarks-tracks-1-2-cases.md)、[第 33 章](../chapters/33_benchmarks-tracks-3-5-cases.md)、[第 34 章](../chapters/34_benchmarks-tracks-6-7-hardcases.md)（继承升级旧 `CAP-15`）。

#### 1. 场景与硬约束

搭建商业发版评测与选型平台，覆盖 **会议 ASR**、**零样本 TTS** 与 **全双工 Agent**，支持新团队 **2 天拉起私有评测 MVP**。硬约束：数据入库防污染、三隔离去混杂、抗共偏自动/盲听裁判、Fail-Closed 四层许可 CI 与三维帕累托前沿全链可审计，守四红线八要素。

#### 2. 直觉陷阱与反例

1. **故障 A（高分候选灰度失真：三代理指标同失灵）**：新 TTS 候选 `SIM-r = 0.86` 反超、`UTMOS = 4.38` 第一、`40` 样本朴素 FAD 更低，灰度却遭差评——`SIM-r` 经同声码器重编码引入染色增益 $+\beta_{\mathrm{col}}^2$；近真人区 `UTMOS` 现秩反转（$\rho_S=-1.0$）；$n=40$ 朴素 FAD 含 **`> 200%`** 抽样抖动税。
2. **故障 B（`0.00%` 假满分语义反转 + `MIT` 壳子法务熔断）**：银行 ASR 报 `WER = 0.00%` 且 TTS 挂 `MIT` 却被双叫停——抹除标点把 `"不要，转五百"` 与 `"不要转，五百"` 洗成同串；`MIT` 底层含 `L3` 原版 `Emilia` NC 语料遗传或 `L4` 隐藏非商依赖穿透。

#### 3. 参考架构与算账

三段闸门：`[入库安检]` 五类污染（含纯文本置零/外链冻结）→ 说话人/设备/站点**三隔离** → 类内正交去混杂 $\mathbf{P}_\perp$ → 共享导出增益；`[抗共偏裁判]` ASR 锁双边幂等归一化 + 原/归双读数 + MER/cpWER/tcpWER + Paired Bootstrap + 原始标点/ITN；TTS 锁 **`SIM-o`** + 同面板 CMOS/MUSHRA + `TTSDS2` + `fadtk` $\mathrm{FAD}_\infty$；LLM/Agent 锁双序互换 AudioJudge + Bradley–Terry `95% CI` + 帧移 $\mathrm{RTF}_{\mathrm{hop}}$；`[选型 CI]` Fail-Closed 四层一票否决 → 硬约束过滤 → 听感 × 语义 × 延迟三维非支配前沿。

$$
\mathbf{P}_\perp = \mathbf{I} - \mathbf{U}_c\mathbf{U}_c^\top, \qquad
\mathrm{FAD}(n) = \mathrm{FAD}_\infty + \frac{c}{n}, \qquad
R_{\mathrm{sys}} = \max_{m, l} r_{m, l}(\mathcal{P})
$$

式中 $\mathbf{U}_c$ 为类内通道混杂正交基（禁跨类全局减均值）；$\mathrm{FAD}_\infty$ 由 $1/n$ 拟合外推并报 $R^2$；$r_{m,l}(\mathcal{P})$ 为组件 $m$ 第 $l \in \{\mathrm{L1..L4}\}$ 层商用风险，缺证即阻断。

- **2 天 MVP 与显著性**：Day 1 冻 `300–500` 条三隔离真值（含 `50` 标点反转、`50` 静音抢话）通跑双边归一化+Bootstrap；Day 2 接 `SIM-o`、$\mathrm{FAD}_\infty$、双序 AudioJudge、`L1–L4` 扫描与同面板 CMOS。`95% CI` 辨 `20 Elo` 需 **`~1,160` 场**；内置三大纠偏（`Sortformer v2`、`pyannote/Pocket-TTS`、`Emilia-YODAS`，[HB-06 §3](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-3)、[`ecosystem.html#tab-license`](../site/ecosystem.html#tab-license)）。

#### 4. 取舍与降级预案

| 维度 | 强制标准 | 禁止做法 | 预算受限降级 |
| :--- | :--- | :--- | :--- |
| **指标与裁判** | 双边归一化+双读数；`SIM-o`+同面板 CMOS；$\mathrm{FAD}_\infty$ | 单边错配（`+68 pp`）；`SIM-r`；跨面板 MOS；$n=40$ FAD | 小版本 30 句同面板 CMOS 快筛 |
| **许可与选型** | Fail-Closed 四层 + 三维帕累托前沿 | 只看根目录 LICENSE / 主观线性加权 | 未审清 L3/L4 入沙盒不进生产 |

#### 5. 门禁与自评 Rubric

门禁：标点反转集原始读数与 ITN 双拦截；传入 `SIM-r` 或单边归一化即 CI 阻断；`L1–L4` 扫出非商遗传阻断合入；运行 `omni_lab.py toy 14` 复验零回归。

<details><summary>100 分自评 Rubric（CAP-14 / 旧 CAP-15）</summary>

| 维度 | 分值 | 满分要点 |
| :--- | :---: | :--- |
| **1. 防污染与 MVP** | `25` | 五类污染、三隔离、类内正交 $\mathbf{P}_\perp$（禁跨类减均值）、共享增益与 2 天 MVP 路径 |
| **2. 抗共偏与显著性** | `25` | 双边归一化+双读数+MER/tcpWER+Bootstrap；`SIM-o`+同面板 CMOS/`TTSDS2`；双序裁判、$\mathrm{FAD}_\infty (R^2)$、`~1,160` 场辨 20 Elo |
| **3. 四层与帕累托** | `25` | $R_{\mathrm{sys}}=\max r_{m,l}$ Fail-Closed；三大纠偏（`Sortformer v2`、`pyannote/Pocket-TTS`、`Emilia-YODAS`）；硬约束后求三维前沿 |
| **4. 故障 A / B 拦截** | `25` | `SIM-r` $+\beta_{\mathrm{col}}^2$、UTMOS $\rho_S=-1.0$、$n=40$ `>200%` 抖动税；标点反转挂原始/ITN，L3 `Emilia` NC/L4 写入 CI |

</details>

---

<a id="cap-15"></a>
<a id="legacy-cap-05"></a>

## CAP-15：高并发低 TTFA 零样本流式声学生成（OT-CFM / MaskGCT）与指令音频分离架构

> **关联章节**：[第 35 章](../chapters/35_elective-modern-acoustic-generation.md)、[第 36 章](../chapters/36_elective-music-sfx-av-separation.md)（继承升级旧 `CAP-05`）。

#### 1. 场景与硬约束

客服与播客平台上线 **`64` 路并发**实时对话零样本流式 TTS（上游 $R_{\mathrm{txt}} = 40\ \mathrm{tokens/s}$）及后制开放指令人声/配乐分离。硬约束：**`TTFA <= 180 ms`**、帧移稳态 **`RTF_steady < 0.45`**、单卡 `A800（80 GiB, sm_80）` 稳载；多音字错读 **`< 0.5%`**、零 Markdown/URL 泄漏、零低熵卡带与硬削波；全栈商用开源（避 `L05` NC 与 `L10/L22` 营收限），配声纹核身与流式水印。

#### 2. 直觉陷阱与反例

1. **故障 A（标点切分把 TTFA 拖爆至 `520 ms` + `w_cfg = 7.5` 硬削波）**：句号/逗号切分将等词 $L_{\mathrm{txt\_wait}}$ 拖死在 `300～500 ms`；$w_{\mathrm{cfg}} = 7.5$ 远超 `[2.0, 3.0]` 甜点致速度外推过冲、共振峰冲穿 `0 dBFS` 硬削波。
2. **故障 B（念出星号 URL + 尾部低熵卡带 + 克隆合规盲区）**：`**重要**：详见 https://...` 未分流被逐字念出，长句尾陷低熵卡带循环；缺白/黑名单声纹核身与流式水印易遭公众人物滥用。

#### 3. 参考架构与算账

链路：`[LLM 40 tok/s]` 拆 `[屏幕展示流]` 与 `[语音播报流: forbidden_tokens(-inf) + WFST/PolyNorm + g2pW 候选掩码 + 内联拼音]` → 攒 `2–3` 词（`50–75 ms`）双向流式触发 → `[3 s 授权声纹白/黑名单]` → `[Qwen3-TTS-12Hz 或 CosyVoice 3 0.5B-2512 + 步级熵/RAS/M_max>=2]` → `[流式水印 + OLA <= 180 ms]`；后制支路走 `Meta SAM Audio / CLAP` 开放指令分离。

$$
\mathrm{TTFA} = L_{\mathrm{txt\_wait}} + L_{\mathrm{first\_chunk}} + L_{\mathrm{vocoder}} + L_{\mathrm{OLA}}, \qquad
\mathrm{RTF}_{\mathrm{steady}} = \frac{T_{\mathrm{compute,chunk}}}{\Delta t_{\mathrm{new\_playable}}}
$$

式中四段为等词、首块加前瞻、解码与 OLA；分母 $\Delta t_{\mathrm{new\_playable}}$ 仅计本块**新增**可播时长（不计复用前瞻帧）。

- **选型与 `TTFA`（[HB-02 §4](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md#sec-4)）**：选 `Qwen3-TTS-12Hz`（Apache-2.0，免 ODE，单路 `~100 ms`）或 `CosyVoice 3 0.5B-2512`（Apache-2.0，25 Hz FSQ + 分块 CFM；离线对 `MaskGCT`），排 `F5-TTS`（NC）、`CosyVoice 3 1.5B`（闭源）、`KittenTTS 2`（限营收）。四段 `50 + (60–70) + (15–40) + 10` = **`135–170 ms <= 180 ms`**；`64` 路 BF16 `RTF_steady ≈ 0.28–0.38 < 0.45`；$w_{\mathrm{cfg}} \in [2.0, 3.0]$ 或 Dual-CFG/少步蒸馏。

#### 4. 取舍与降级预案

| 路线 | `Qwen3-TTS-12Hz` | `CosyVoice 3 0.5B-2512` | `MaskGCT` |
| :--- | :--- | :--- | :--- |
| **定位与降级** | `135 ms` 因果直出适高并发 | `160–170 ms` 分块 CFM 克隆强；满载切 `4 NFE` 或直出 | 整句非自回归适离线精修 |

#### 5. 门禁与自评 Rubric

门禁：`64` 路 `P95 TTFA <= 180 ms`、`RTF_steady < 0.45`、零 `0 dBFS` 削波；多音字 `< 0.5%`、符号泄漏 **`= 0`**；长句零卡带；跨模型锁 **`SIM-o`** 配同面板盲听，后训练挂四维短板护栏。

<details><summary>100 分自评 Rubric（CAP-15 / 旧 CAP-05）</summary>

| 维度 | 分值 | 满分要点 |
| :--- | :---: | :--- |
| **1. 选型与许可** | `25` | 对比 `Qwen3-TTS-12Hz` 与 `CosyVoice 3 0.5B-2512`（Apache-2.0），排 `F5-TTS` NC、`CosyVoice 3 1.5B`、`KittenTTS 2` |
| **2. TTFA 与 RTF** | `25` | 四段 `135–170 ms <= 180 ms`；$\mathrm{RTF}_{\mathrm{steady}}$ 分母严格按新增可播时长算 |
| **3. 故障 A / B** | `40` | 标点切分改 2–5 词双向流式；$w_{\mathrm{cfg}}=7.5$ 回调 `[2.0,3.0]`/Dual-CFG；双轨+`forbidden_tokens`+`g2pW`+熵/RAS/$M_{\max}\ge 2$+核身水印 |
| **4. 评测反作弊** | `10` | 禁跨面板比绝对 MOS、严分 `SIM-o`/`SIM-r`、后训练挂四维最小值短板护栏 |

</details>

---

<a id="cap-16"></a>
<a id="legacy-cap-19"></a>

## CAP-16：远场麦克风阵列桥接、正向声驱唇数字人与具身 Audio-VLA 安全急停系统架构

> **关联章节**：[第 37 章](../chapters/37_elective-spatial-arrays-avatars-embodied.md)（继承升级旧 `CAP-19`）。

#### 1. 场景与硬约束

高噪车间服务台**双轨具身视听系统**：交互侧驱动 **`90 Hz`** 实时数字人，执行侧连巡航 $v_0 = 1.0\ \mathrm{m/s}$、制动 $a_{\mathrm{brake}} = 2.0\ \mathrm{m/s^2}$ 的协作机械臂（安全净空红线 $d_{\mathrm{clear}} = 40.0\ \mathrm{cm}$）。硬约束：同源时钟 **`4` 麦均匀线阵**（间距 `4 cm`）相干 PCM 顺序经 `AEC → WPE → MVDR` 再编码；以 **`24 kHz`** 主时钟派 PTS，$\Delta_{\mathrm{AV}} = t_{\mathrm{vid}} - t_{\mathrm{aud}}$ 守 **ITU-R BT.1359 `[-125, +45] ms`** 与 **EBU R37 `[-60, +40] ms`**，打断 **`120 ms`**（$K=3$）升余弦收口；遵 **ISO 13850** 铺 **`< 50 ms`** 本地硬件急停旁路（含 `> 2 kHz` 接触声与惊呼预警），核验 `35 ms` 触发净空。

#### 2. 直觉陷阱与反例

1. **故障 A（独立转码未锁相 + 盲信 `LSE-C = 1.10` 放行 `-120 ms` 滞后）**：独立节点转码未锁 PTS，线上 `LSE-C = 1.10` 看似良好，实测 $\Delta_{\mathrm{AV}} = -120\ \mathrm{ms}$ 虽近 BT.1359 `-125 ms`，却**越出 EBU R37 `-60 ms` 特写窗 `60 ms`**（`LSE-C` 只测谷底尖锐度掩盖恒定滞后）；先单麦压缩再上云波束，仅 `60°` 相位抖动即令 `SINR` 暴跌 **`14.7 dB`**。
2. **故障 B（云端急停叠 `0.5 s` 动作块致 `730 ms` 撞击）**：急停口令迁云端且等 `0.5 s` 动作块播完，总延迟飙至 **`730 ms`**——反应滑行 **`73.0 cm`**，早在 **`t = 400 ms`** 撞穿 `40.0 cm` 红线，最终 `1,230 ms` 停于 **`98.0 cm`**，越线 **`58.0 cm`**。

#### 3. 参考架构与算账

双轨闭环：`[同源 4 麦 24 kHz 主时钟 + PLL/ASRC 补 100 ppm] → 原始相干 PCM (AEC → WPE → MVDR)` 分两路：① **交互轨**用 `90 Hz` **3DGS / Blendshape**（`< 45 ms`，淘汰 `> 350 ms` 2D 扩散）+ 共享 PTS 持音锁相 + `120 ms` 升余弦阻尼；② **ISO 13850 本地硬件急停旁路**绕开云端与 `0.5–2.0 s` 动作块，融合 `> 2 kHz` 接触声、本地“停！”与惊呼预警，硬中断直达伺服抱闸锁定至人工复位。

$$
d_{\mathrm{total}} = v_0\,t_{\mathrm{react}} + \frac{v_0^2}{2\,a_{\mathrm{brake}}}, \qquad
\Delta_{\mathrm{AV}} = t_{\mathrm{vid}} - t_{\mathrm{aud}} \in [-60,\; +40]\ \mathrm{ms}
$$

式中 $v_0=1.0\ \mathrm{m/s}, a_{\mathrm{brake}}=2.0\ \mathrm{m/s^2}, t_{\mathrm{react}}$ 为初速、减速度与触发延迟；$t_{\mathrm{vid}}, t_{\mathrm{aud}}$ 为音频主时钟原点下的音画呈现时刻。

- **制动与锁相**：减速底线 $d_{\mathrm{decel}} = \mathbf{25.0\ \mathrm{cm}}$；`35 ms` 滑行 `3.5 cm`，总制动 **`28.5 cm`**，稳留 **`11.5 cm`** 净空（实体机过 **ISO/TS 15066** 与 **ISO 13850**）。`100 ppm` 1 小时漂移 **`360 ms`** 靠 PLL/ASRC 补偿；唇同步改卡死 $\lvert\hat{\Delta}_{\mathrm{AV}}\rvert$ 落窗与 $d(0)$ 双联门禁。

#### 4. 取舍与降级预案

| 维度 | 推荐方案 | 禁止方案 | 异常降级 |
| :--- | :--- | :--- | :--- |
| **阵列与数字人** | 相干 `AEC→WPE→MVDR`；`90 Hz` 3DGS | 先单麦压缩（`-14.7 dB`）；2D 扩散 | 坏麦降 3 麦自校；过热降 `60 Hz` 保 PTS |
| **急停与同步** | ISO 13850 本地硬中断；$\lvert\hat{\Delta}_{\mathrm{AV}}\rvert$ + $d(0)$ | 云端+动作块（越线 `58 cm`）；单 `LSE-C` | 云心跳断 `>100 ms` 自动限速抱闸 |

#### 5. 门禁与自评 Rubric

门禁：注 `60°` 相位误差验先阵列 `SINR` 优势 `>= 14 dB`；`60 min` 漂移落 `[-60,+40] ms` 且双联拦截 `-120 ms`；`> 2 kHz` 接触声与口令急停 `<= 35 ms`（总制动 `<= 28.5 cm`）；断网 `< 100 ms` 自主抱闸。

<details><summary>100 分自评 Rubric（CAP-16 / 旧 CAP-19）</summary>

| 维度 | 分值 | 满分要点 |
| :--- | :---: | :--- |
| **1. 4 麦与锁相** | `25` | 相干 `AEC→WPE→MVDR` 再编码；`60°` 跌 `14.7 dB`；`24 kHz` PTS + PLL/ASRC（`100 ppm`, `360 ms/h`） |
| **2. 90 Hz 双窗** | `25` | $\Delta_{\mathrm{AV}}=t_{\mathrm{vid}}-t_{\mathrm{aud}}$；BT.1359 `[-125,+45]` 与 EBU R37 `[-60,+40] ms`；3DGS (`<45 ms`) + `120 ms` 阻尼 |
| **3. 本地硬件急停** | `30` | ISO 13850 绕开云与动作块；`25.0+3.5=28.5 cm`（留 `11.5 cm`）；`>2 kHz` 接触声+惊呼+ISO/TS 15066 |
| **4. 故障 A / B** | `20` | `-120 ms` 越 EBU R37 `60 ms`、`LSE-C` 掩盖滞后改双联；`730 ms` 滑 `73 cm`、`400 ms` 撞线、`1,230 ms` 停 `98 cm` 越 `58 cm` |

</details>
