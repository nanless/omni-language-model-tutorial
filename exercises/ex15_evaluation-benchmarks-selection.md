# 配套习题册 · 第 15 章 · 数据集、定量榜单、评测红线与系统选型验收

🌐 **简体中文** ｜ [English](../exercises_en/ex15_evaluation-benchmarks-selection.md)

> 本分册为 [第 15 章 · 数据集、定量榜单、评测红线与系统选型验收](../chapters/15_evaluation-benchmarks-selection.md) 的独立配套习题册，收录本章全部 **16** 道零 GPU 练习与分层解析（`E15-01`–`E15-16`），归入《卷三：习题解析、微玩具与速查手册》，与主干正文分册编排便于对照查验。
>
> - **返回主干正文**：[第 15 章 · 数据集、定量榜单、评测红线与系统选型验收](../chapters/15_evaluation-benchmarks-selection.md)
> - **一键核验填空**：`.venv/bin/python scripts/omni_lab.py check ch15`
> - **运行全章实验核**：`.venv/bin/python scripts/omni_lab.py run ch15 --list`

---

### 15.8.2 本章 16 道零 GPU 动手练习（`E15-01` ～ `E15-16`）

在仓库根目录执行统一教学入口 `scripts/omni_lab.py`，可在普通 CPU 上按题号带分步追踪（`--trace`）复现全部 16 道确定性实验（默认种子 `seed=2026`）；底层模块位于 `codes/chapters/ch14/core/`，也可等效直调 `.venv/bin/python -m codes.chapters.ch14.chapter14_experiments` 在约 `0.2 s` 内一次性跑完全部题目：

```bash
.venv/bin/python scripts/omni_lab.py run E15-01 --trace
.venv/bin/python scripts/omni_lab.py run ch15 --list
```

正文先精选 **5 道核心必做题**（覆盖编辑距离、归一化、`SIM-r` 反转、四层许可与帕累托选型），其余 **11 道拓展练习**完整折叠于下方以保持正文清爽。

<a id="e15-01"></a>

#### E15-01 `[热身 · 纸笔手算]`：最小编辑距离 WER / CER 与静音循环幻觉上界

*跨章螺旋复现：衔接第 4 章 [E04-01](ex04_asr-translation-speaker.md#e04-01) 与附录 A [E21-15](ex21_appendix-symbols-math.md#e21-15)。*

按式 `(15-2)`～`(15-4)` 比较参考 `"we test clean speech models on real data"` 与假设 `"we build clean speech on real audio data"`，求 $N_{\mathrm{ref}}, N_C, N_S, N_D, N_I$ 及 WER；再求 `"hello world"` 后循环插入 4 遍 `"thank you"` 的 WER，以及 7 字中文 `"今天天气非常好"` 对 `"今天气非常的好"` 的 CER。

<details><summary>提示</summary>

先核对守恒律 $N_C + N_S + N_D = N_{\mathrm{ref}}$ 防数错方向；4 遍 `"thank you"` 计 8 个插入词，分母仅 2 词，WER 没有 `100%` 上限。

</details>
<details><summary>关键一步</summary>

精确匹配 `we, clean, speech, on, real, data`（$N_C = 6$），`test → build`（$N_S = 1$），漏 `models`（$N_D = 1$），插 `audio`（$N_I = 1$），故 $\mathrm{WER} = 3/8 = \mathbf{0.3750\ (37.50\%)}$。

</details>
<details><summary>最终答案</summary>

- 英文主句：$N_{\mathrm{ref}}=8,\ N_C=6,\ N_S=1,\ N_D=1,\ N_I=1,\ \mathrm{WER}=\mathbf{37.50\%}$。
- 静音循环：$N_{\mathrm{ref}}=2,\ N_I=8 \implies \mathrm{WER}=8/2=\mathbf{4.00\ (400\%)}$。
- 中文 7 字：漏 `"天"`（$N_D=1$）、插 `"的"`（$N_I=1$），$\mathrm{CER}=2/7\approx\mathbf{0.2857\ (28.57\%)}$。

</details>

<a id="e15-02"></a>

#### E15-02 `[核心 · 零 GPU 实验]`：Whisper 文本归一化器五大陷阱与单边错配偏差

对 §15.3.2 表中 5 条英语句对（规范后 33 词，仅 `Boston → Austin` 1 词真错），运行 `E15-02` 对比原始未归一化、基础小写去标点、双边 Whisper 归一化与仅归一化假设句四种微平均 WER 并手算口径差。

<details><summary>提示</summary>

双边 Whisper 归一化必然精确收敛到 $1/33 = 3.03\%$；单边只改假设句会让大小写和数字符号全部错位。

</details>
<details><summary>最终答案</summary>

原始未归一化 **`62.50%`** → 基础去标点小写 **`44.12%`** → 双边 Whisper 归一化 **`3.03%`** → 单边错配 **`71.88%`**。原始与双边差 **`59.47 pp`**；单边错配与双边差 **`68.84 pp`**（四舍五入相减 `68.85 pp`，见图 65a）。

</details>

<a id="e15-06"></a>

#### E15-06 `[核心 · 纸笔 + 实验]`：红线二 A —— `SIM-o` 与 `SIM-r` 染色膨胀及跨编解码器排位反转

按式 `(15-6)`～`(15-7)` 手算编解码器 A（$\alpha=0.95, \gamma=0.78, \eta=0.60, \beta_{\mathrm{col}}=0.10$）与强染色编解码器 B（$\alpha=0.72, \gamma=0.66, \eta=0.55, \beta_{\mathrm{col}}=0.68$）的理论 `SIM-o`、`SIM-r` 与偏置 $\Delta_{\mathrm{SIM}}$，再运行 `E15-06` 核对 64 维含噪（$\sigma=0.06$，120 句）实测均值。

<details><summary>提示</summary>

留意 `SIM-r` 分子中的 $+\beta_{\mathrm{col}}^2$ 项：B 的 $\beta_{\mathrm{col}}^2 = 0.4624$ 几乎与真实音色项 $\alpha\gamma = 0.4752$ 等量。

</details>
<details><summary>最终答案</summary>

- 理论值：A 得 `SIM-o = 0.7886`、`SIM-r = 0.7948`；B 得 `SIM-o = 0.6024`、`SIM-r = 0.8641`（理论正偏 **`+0.2617`**）。
- 64 维实测：A 得 `SIM-o = 0.7867 / SIM-r = 0.7911`；B 得 `SIM-o = 0.6019 / SIM-r = 0.8609`，**`SIM-r` 下发生排位反转（误判 B > A）**。

</details>

<a id="e15-10"></a>

#### E15-10 `[核心 · 纸笔 + 实验]`：四层开源许可商用闸门实测

设策略为“商业上线 + 云端 Pipecat 框架 + 年营收 `2M USD`”，按式 `(15-9)` 与 §15.5 审计 8 组栈的 `PASS / BLOCK` 结论：`Qwen2.5-Omni-7B`、`Qwen2.5-Omni-3B`、`F5-TTS`、`Qwen3-TTS-12Hz + AudioSeal`、`livekit-turn-detector + silero-vad`、`pipecat-smart-turn-v3 + silero-vad`、`LivePortrait` 与 `NeMo-Parakeet-TDT-0.6B-v2 + NeMo-Sortformer (v1)`。

<details><summary>最终答案</summary>

共触发 **`5` 项阻断（`BLOCK`）**与 **`3` 项放行（`PASS`）**：阻断项为 `Qwen2.5-Omni-3B`（L2 NC）、`F5-TTS`（L2+L3 Emilia NC）、Pipecat 下 `livekit-turn-detector`（L2/L4 限框架）、`LivePortrait`（L4 InsightFace NC）及旧离线 `Sortformer v1`（L2 NC，升级 `v2/v2.1` 即放行）；放行项为 `Qwen2.5-Omni-7B`、`Qwen3-TTS-12Hz + AudioSeal` 与 `pipecat-smart-turn-v3 + silero-vad`。

</details>

<a id="e15-12"></a>

#### E15-12 `[核心 · 纸笔 + 实验]`：硬约束帕累托选型 —— 实时客服（S1）与离线手机端侧（S2）

按式 `(15-10)` 对练习假设的两组各 6 候选先过硬约束闸门、再剔除被严格支配项求前沿 $\mathcal{P}^*$（题设数值仅供算法练习，不作产品跨测排名）：

- **场景 S1**（商用、TTFA $\le 400\ \mathrm{ms}$、成本 $\le 0.08\ \mathrm{USD}$/分、任务 $\ge 70$；优化延迟 $\downarrow$、成本 $\downarrow$、任务 $\uparrow$）：① `gemini-live-1`（商、390 ms、0.029、79.6）；② `gpt-live-1.1`（商、320 ms、0.058、81.7）；③ `gpt-realtime-2.1-uncached`（商、340 ms、0.152、76.0）；④ `SelfHost-vLLM-Omni-FP8`（商、234 ms、0.006、74.0）；⑤ `Cascaded-PSTN`（商、580 ms、0.040、78.0）；⑥ `Freeze-Omni-Local`（非商、280 ms、0.010、68.0）。
- **场景 S2**（商用、纯离线、内存 $\le 3.0\ \mathrm{GiB}$、单块 $\le 100\ \mathrm{ms}$；优化内存 $\downarrow$、单块 $\downarrow$、质量 $\uparrow$）：① `Gemma-3n-E2B-LiteRT`（商/离、2.0 GiB、49 ms、82）；② `Gemma-4-Edge-INT4`（商/离、2.6 GiB、55 ms、86）；③ `Sherpa-Parakeet+Kokoro82M`（商/离、0.9 GiB、28 ms、78）；④ `MiniCPM-o-4.5-Q4`（商/离、6.5 GiB、85 ms、89）；⑤ `Qwen2.5-Omni-3B-Mobile`（非商/离、2.4 GiB、60 ms、80）；⑥ `Cloud-Gemini-Live`（商/云、0.1 GiB、390 ms、92）。

<details><summary>最终答案</summary>

- **场景 S1**：闸门淘汰 **`3` 项**（`gpt-realtime-2.1-uncached` 成本超限、`Cascaded-PSTN` 延迟超限、`Freeze-Omni-Local` 非商且任务不达标）；剩余 3 项互不支配，前沿 $\mathcal{P}^* = \{\text{gemini-live-1},\ \text{gpt-live-1.1},\ \text{SelfHost-vLLM-Omni-FP8}\}$。
- **场景 S2**：闸门淘汰 **`3` 项**（`MiniCPM-o-4.5-Q4` 超 `3.0 GiB`、`Qwen2.5-Omni-3B-Mobile` 非商、`Cloud-Gemini-Live` 非离线且超时）；剩余 3 项构成递增阶梯（`Sherpa 0.9G/78` → `Gemma-3n 2.0G/82` → `Gemma-4 2.6G/86`），全部进入前沿 $\mathcal{P}^*$。

</details>

<details><summary>拓展练习：其余 11 道分阶审计、选型与统计实验（E15-03～05、07～09、11、13～16）</summary>

<a id="e15-03"></a>

#### E15-03 `[热身 · 纸笔手算]`：中英混读 MER 对比不安全英文正则与纯字符 CER

对比语义等价句 `"我们今天用 Python 跑一个 Transformer 模型，效果很好。"` 与 `"我们今天用 python 跑一个 Transformer 模型, 效果很好"` 的不安全英文正则 WER、保留标点原始 CER 与标准 MER；再手算 `"请打开 Whisper 模型"` → `"请打开 WavLM 模型"` 的空格 WER、CER 与 MER。

<details><summary>最终答案</summary>

等价句：空格 WER `2/5 = 40.00%`，保留大小写与标点 CER `3/33 = 9.09%`，标准 MER `0/16 = 0.00%`。错换英文词句：空格 WER `1/3 = 33.33%`，纯字符 CER `6/12 = 50.00%`，标准 MER `1/6 = 16.67%`。

</details>

<a id="e15-04"></a>

#### E15-04 `[核心 · 纸笔 + 实验]`：多说话人会议 cpWER 的最小置换搜索

3 人 25 词会议中参考 `spk_A`（10 词）、`spk_B`（10 词）、`spk_C`（5 词）；预测中 `spk_0` 为 `spk_B` 全文、`spk_1` 为 `spk_A` 全文（仅 `faster → lower` 错 1 词）、`spk_2` 为 `spk_C` 全文。按式 `(15-5)` 比较未置换 WER 与 `cpWER`。

<details><summary>最终答案</summary>

未置换直接对齐 WER 高达 **`72.00%`**（18/25）；最优置换 $\pi^*: (\mathrm{A}\to 1,\ \mathrm{B}\to 0,\ \mathrm{C}\to 2)$ 下 $N_S=1, N_D=0, N_I=0$，精确得 $\mathrm{cpWER} = 1/25 = \mathbf{4.00\%}$。

</details>

<a id="e15-05"></a>

#### E15-05 `[零 GPU 实验]`：红线一 —— 跨听测面板 MOS 锚点漂移对比同面板配对 CMOS

运行 `E15-05`（种子 `2026`）：5 系统真值 `[1.8, 2.5, 3.6, 4.3, 4.7]`，2 号系统分置弱面板 `{0, 1, 2}` 与强面板 `{2, 3, 4}`（每面板 30 名评委），对比绝对 MOS 漂移与强面板内 4 号减 2 号配对 CMOS。

<details><summary>最终答案</summary>

2 号系统弱面板得 **`3.818`**、强面板骤降至 **`2.989`**，跨面板虚差 **`+0.830` 分**；同面板配对 CMOS 均值 **`+1.345`**，95% 置信区间半宽仅 **`±0.091`**。

</details>

<a id="e15-07"></a>

#### E15-07 `[零 GPU 实验]`：红线二 B —— DEAF 声学盲区与 AudioJudge 顺序翻转偏置

运行 `E15-07`（种子 `2026`，200 对）：在 DEAF 声学-文本冲突（文本权重 `0.68`）与成对顺序偏置（首位偏置 `0.42`）下，比较声学忠实率、文本劫持率、单向首位选中率/准确率及双序互换翻转率与一致子集准确率。

<details><summary>最终答案</summary>

DEAF 声学忠实率仅 **`16.0%`**，文本劫持率高达 **`84.0%`**；成对单向首位选中率 **`74.0%`**、原始准确率 **`71.0%`**，互换复评翻转率 **`52.0%`**，双序一致子集准确率升至 **`100.0%`**。

</details>

<a id="e15-08"></a>

#### E15-08 `[热身 · 纸笔手算]`：重复执行任务的可靠性与填参得分的统计范围

按式 `(15-8)` 求单次成功率 `0.85`、`0.796`、`0.38` 的 $\mathrm{pass}^4$ 与第二项的 $\mathrm{pass}^8$；另给三类任务填参得分 `1.25%`、`0%`、`0.29%`，求宏平均并解释为何不可用单工具选择率 `99.75%` 推算条件成功率。

<details><summary>最终答案</summary>

$\mathrm{pass}^4$ 依次为 **`52.20%`**、`0.796^4 = ` **`40.15%`**（$\mathrm{pass}^8 =$ **`16.12%`**）与 **`2.09%`**；三类填参宏平均 `0.5133%`；跨任务均值与单工具选择率分母不同，条件成功率须在同一批选对工具的查询中直接统计。

</details>

<a id="e15-09"></a>

#### E15-09 `[热身 · 纸笔手算]`：红线三 —— 流式前瞻因果性与帧移归一化 RTF 审计

*跨章螺旋复现：衔接附录 A [E21-08](ex21_appendix-symbols-math.md#e21-08)。*

滑窗帧移 $D_{\mathrm{hop}}=80\ \mathrm{ms}$、窗长 $D_{\mathrm{win}}=320\ \mathrm{ms}$、单路耗时 `65 ms`、前瞻 $L_{\mathrm{la}}=2$ 帧，并发耗时 $T(C)=65(1+0.08(C-1))$。按式 `(15-1)` 求 $C=1$ 与 $C=6$ 的真实 $\mathrm{RTF}_{\mathrm{hop}}$、算法延迟、虚假 $\mathrm{RTF}_{\mathrm{win}}$，并与 4.4 ms 零前瞻 `T-Mimi` 对比。

<details><summary>最终答案</summary>

$C=1$ 得 $\mathrm{RTF}_{\mathrm{hop}} = \mathbf{0.8125}$，算法延迟 **`240.0 ms`**（非严格因果）；$C=6$ 时 $T(6)=91.0\ \mathrm{ms}$，真实 $\mathrm{RTF}_{\mathrm{hop}} = \mathbf{1.1375} > 1$（必积压），虚假 $\mathrm{RTF}_{\mathrm{win}} = \mathbf{0.2844}$ 虚压 4 倍；严格因果 `T-Mimi` 为 **`0.055`**。

</details>

<a id="e15-11"></a>

#### E15-11 `[核心 · 纸笔 + 实验]`：许可策略边界扫参 —— 端侧、营收阈值与严格 OSI

检验四组策略边界切换：（1）商业端侧离线 `TEN-VAD` vs `silero-vad`；（2）`LTX-2`（含 2026-08 升级版 `LTX-2.5`，同适用 `<10M USD` 合并年营收门槛）在年营收 `3M USD` vs `25M USD`；（3）纯 OSI 政策 `Gemma 3n` vs `Gemma 4`；（4）`livekit-turn-detector` 移回 LiveKit 运行时。

<details><summary>最终答案</summary>

（1）端侧 `TEN-VAD` 判 **`BLOCK`**，`silero-vad` 判 **`PASS`**；（2）`LTX-2`（含 2026-08 升级版 `LTX-2.5`，同适用 `<10M USD` 合并年营收门槛）在 `3M USD` 判 **`WARN`**，`25M USD` 越线翻为 **`BLOCK`**；（3）纯 OSI 下 `Gemma 3n`（AUP）判 **`BLOCK`**，`Gemma 4` 音频子集判 **`PASS`**；（4）切回 LiveKit 后 `livekit-turn-detector` 放宽为 **`WARN`**。

</details>

<a id="e15-13"></a>

#### E15-13 `[核心 · 纸笔 + 实验]`：硬约束帕累托选型 —— 商用多语配音（S3）与私有会议转写（S4）

按式 `(15-10)` 审计以下两大场景各 6 个候选，区分硬约束淘汰、待测隔离、严格被支配项与帕累托前沿 $\mathcal{P}^*$：

- **场景 S3**（商用、EN $\le 2.20\%$、ZH $\le 1.30\%$；优化 EN $\downarrow$、ZH $\downarrow$、TTFA $\downarrow$）：① `Qwen3-TTS-12Hz-1.7B`（商、1.24%、0.77%、101 ms）；② `CosyVoice-3-RL`（商、1.45%、0.71%、150 ms）；③ `48 kHz 连续流匹配候选`（脚本记 `VoxCPM2-48kHz`；商、1.84%、0.97%、180 ms）；④ `F5-TTS-Emilia`（非商、1.83%、1.56%、320 ms）；⑤ `Voxtral-4B-TTS`（非商、1.60%、1.10%、140 ms）；⑥ `CosyVoice-2`（商、2.57%、1.45%、150 ms）。
- **场景 S4**（商用、本地、8 集 WER $\le 7.50\%$；优化 WER $\downarrow$、RTFx $\uparrow$）：① `Qwen3-ASR-1.7B+Pyannote-MIT`（商/本地、8 集 WER 与 RTFx 待测）；② `Canary-Qwen-2.5B+Pyannote-MIT`（商/本地、5.63%、418.28×）；③ `Parakeet-TDT-0.6B-v2+Pyannote-MIT`（商/本地、6.05%、3386.02×）；④ `Whisper-large-v3+Pyannote-MIT`（商/本地、7.44%、145.51×）；⑤ `Parakeet-v2+Sortformer-NC`（非商/本地、6.05%、2800×）；⑥ `GPT-4o-Transcribe-Cloud`（商/云端、5.80%、500×）。

<details><summary>最终答案</summary>

- **场景 S3**：硬约束淘汰 **`3` 项**（`F5-TTS-Emilia`、`Voxtral-4B-TTS`、`CosyVoice-2`）；第 ③ 项在三维指标均劣于前两项被严格支配，前沿为 **`Qwen3-TTS-12Hz-1.7B` 与 `CosyVoice-3-RL`**（仅追加 48 kHz 为第 4 维时第 ③ 项方可入列）。
- **场景 S4**：淘汰云端与非商 **`2` 项**；`Qwen3-ASR` 缺同口径 8 集数据隔离入 `pending`；`Whisper-large-v3` 被支配，前沿为 **`Canary-Qwen-2.5B`（WER 最低 `5.63%`）与 `Parakeet-TDT-0.6B v2`**。

</details>

<a id="e15-14"></a>

#### E15-14 `[★ 进阶 · 零 GPU 实验]`：Bradley-Terry 极大似然与 200 次自助法 95% 置信区间

运行 `E15-14`（种子 `2026`，6 模型 600 场，真值 $\boldsymbol{\beta}=[1.10, 0.42, 0.35, -0.15, -0.62, -1.10]$），按式 `(15-11)`、`(15-12)`、`(15-15)` 求牛顿 MLE 梯度无穷范数、6 模型 Elo 与 200 轮自助法 95% CI 宽度，并评判第 1/2 名与第 2/3 名区间关系。

<details><summary>最终答案</summary>

梯度无穷范数收敛至零（机器精度级）；6 模型 Elo 为 **`[1177.3, 1051.6, 1068.0, 980.9, 891.8, 830.4]`**，95% CI 宽 `[91.0, 84.8, 84.8, 92.8, 88.9, 89.2]`；第 1、2 名（差 `109.3`）区间分离，第 2、3 名（差 `16.4`）区间重叠，对指定模型对须看逐轮配对分差的 95% 区间是否含零。

</details>

<a id="e15-15"></a>

#### E15-15 `[★ 进阶 · 零 GPU 实验]`：代理指标校准曲线与近真人高保真天花板秩反转

运行 `E15-15` 对比 8 个合成系统（模拟 MOS `2.45～4.65`）全集与 Top-4（`4.06～4.65`）子集上 UTMOS 与 TTSDS2 的 Spearman $\rho_S$、Kendall $\tau_a$ 及 UTMOS 线性校准 RMSE。

<details><summary>最终答案</summary>

全 8 系统：UTMOS $\rho_S = \mathbf{0.7619}$（RMSE `0.2324`），`TTSDS2` $\rho_S = \mathbf{0.9762}$；Top-4 高保真区：过平滑合成 UTMOS 拿 `4.38` 反超真人 `4.18`，UTMOS 彻底逆序 $\rho_S = \mathbf{-1.0}$、$\tau_a = \mathbf{-1.0}$（RMSE 恶化至 **`0.3051`**），`TTSDS2` 仍维持 $\rho_S = \mathbf{+1.0}$。

</details>

<a id="e15-16"></a>

#### E15-16 `[★ 进阶 · 纸笔 + 实验]`：减偏 $\mathrm{FAD}_\infty$ 外推与秩亏协方差半正定截断

12 维高斯中参考 $\mathcal{N}(\mathbf{0}, \mathbf{I}_{12})$，生成在前 4 维偏移 $\Delta\mu=0.5$、标准差 $\sigma_g=1.25$。按式 `(15-16)`～`(15-17)` 手算理论真值 FAD，再运行 `E15-16` 对比 $n=40$、$n=800$、$1/n$ 外推 $\mathrm{FAD}_\infty$ 及 $n=8<12$ 秩亏值。

<details><summary>最终答案</summary>

理论真值 $\mathrm{FAD}_{\mathrm{true}} = 4 \times (0.5^2 + (1-1.25)^2) = \mathbf{1.2500}$；$n=40$ 朴素值虚高至 **`3.9252`**（正偏 `+2.6752`），$n=800$ 残留 `1.4647`；线性外推（$R^2=\mathbf{0.9975}$）得 $\mathrm{FAD}_\infty = \mathbf{1.3058}$（误差压低 98% 至 **`0.0558`**）；$n=8$ 秩亏截断将机器精度级微小负特征值安全归零，稳定输出 **`12.1162`**。

</details>

</details>

<a id="cap-15"></a>

#### CAP-15 `[综合架构设计 · Capstone]`：防污染、抗共偏、四层许可合规的全栈音频评测与选型平台设计

> **回溯主章核心原理**：结合 [第 15 章 §15.2（四条音频评测红线）](../chapters/15_evaluation-benchmarks-selection.md#sec-15-2) 与 [§15.5（开源四层许可证一票否决审计）](../chapters/15_evaluation-benchmarks-selection.md#sec-15-5) 完成架构权衡与指标核算。

**工程情境**：你需要为一家面向商业落地的语音与全模态团队搭建自动化发版评测与选型闸门平台，同时覆盖三条产品线——**多语种企业会议 ASR**、**商用零样本配音 TTS** 与 **实时全双工客服 Agent**。平台必须从数据入库、自动指标与盲听裁判、四层开源许可 CI 扫描到三维帕累托选型实现全流程可审计闭环。

**设计交付要求**：
1. 设计测试集入库安检流水线：覆盖五类评测污染排查、说话人/设备/站点**三隔离划分**与**类内正交去混杂投影** $\mathbf{P}_\perp$，并规定音频对比组的共享导出增益纪律；
2. 设计混合裁判内核：明确双边幂等归一化（原/归一双读数 + 中英 MER + Paired Bootstrap）、跨模型 `SIM-o` 与同面板 CMOS/MUSHRA、双序互换 AudioJudge、`fadtk` $\mathrm{FAD}_\infty$ 外推与 Bradley–Terry 95% 置信区间样本量门禁；
3. 设计 Fail-Closed 四层开源许可（代码 × 权重 × 语料遗传 × 隐藏依赖与营收门槛）自动化 CI 闸门与“硬约束过滤 → 三维（听感 × 语义 × 交互延迟）帕累托前沿”选型看板（口径对齐 [HB-06 §1](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-1)、[HB-06 §3](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-3) 与 [`ecosystem.html#tab-license`](../site/ecosystem.html#tab-license)）。

**两项生产故障推演（必答）**：
- **故障推演 A（高分候选灰度失真）**：一款新型零样本 TTS 候选在内部自动评审中 `SIM-r = 0.86` 反超现网冠军、`UTMOS = 4.38` 排名第一，仅在 40 条测试样本上的朴素 FAD 比对手低，团队据此推上灰度却遭遇真人听众大量差评（音色失真、语调单调机械）。请逐项拆解三套代理指标同时失灵的数学根因并给出重构方案。
- **故障推演 B（`0.00%` 假满分与 MIT 许可熔断）**：某商用银行语音助手的 ASR 模块在内部测试集拿到 `WER = 0.00%`，且上游选用的 TTS 仓库根目录挂着 MIT 许可证，但在临上线联合评审中被风控与法务同时叫停。请复盘导致“语义反转零报错”与“MIT 壳子被一票否决”的具体机理，并写出 CI 自动化拦截规则。

<details>
<summary>100 分自评 Rubric 与参考要点（展开核对）</summary>

| 评分维度 | 满分 | 满分达成标准（缺少对应定量证据按项扣分） |
|---|---:|---|
| **1. 防污染、三隔离与去混杂安检** | `25` | 完整落地五类污染检查（含纯文本置零消融与外链冻结快照）；落实说话人/设备/站点三轴互斥划分；写出类内正交消除 $\mathbf{P}_\perp$ 并阐明为何禁止跨类全局均值相减；强制同组共享导出增益。 |
| **2. 抗共偏指标栈与统计显著性** | `25` | 锁死双边幂等归一化 + 原始/归一双读数 + MER/cpWER/tcpWER + Paired Bootstrap；跨模型禁 `SIM-r` 改 `SIM-o`；近真人区停信单指标 UTMOS 改同面板 CMOS/MUSHRA 与 `TTSDS2`；配置双序互换裁判、`FAD_∞`（$1/n$ 拟合报 $R^2$）及 `~1,160` 场辨 20 Elo 样本量门槛。 |
| **3. 四层许可 CI 与三维帕累托选型** | `25` | 落实 $R_{\mathrm{sys}} = \max_{m,l} r_{m,l}(\mathcal{P})$ 四层一票否决与缺证即阻断（Fail-Closed），准确区分三项洁净误判纠偏（`Sortformer v2`、`pyannote/Pocket-TTS`、`Emilia-YODAS`）；先过硬约束闸门（含帧移 $\mathrm{RTF}_{\mathrm{hop}}$）再求三维非支配前沿，拒绝线性加权与缺失值臆填。 |
| **4. 两项故障推演根因与 CI 拦截** | `25` | **故障 A**：准确指出 `SIM-r` 编解码染色项 $+\beta_{\mathrm{col}}^2$ 反超、近真人区 UTMOS 过平滑秩反转（$\rho_S=-1.0$）与 $n=40$ 朴素 FAD `>200%` 抽样抖动税，并给出替换组合；**故障 B**：准确指出标点抹除令 `"不要，转五百"` vs `"不要转，五百"` 洗出 `0%` 假满分（需挂原始标点与 ITN 专项校验，同步防范单边错配）以及 L3 原版 `Emilia` NC 语料遗传 / L4 隐藏非商依赖穿透 MIT 外壳（写入 L1–L4 强制清单校验）。 |

- **自评档位**：`90–100` 达标上线；`75–89` 需补齐统计显著性样本量或四层依赖回溯规则；`< 75` 建议回读[第 15 章 §15.2–§15.7](../chapters/15_evaluation-benchmarks-selection.md#sec-15-2)并运行 `omni_lab.py toy 14` 复验评测陷阱。

</details>

> **本章如果只记住 3 件事 & 下一章阅读导航**
> 1. **死守四条评测红线与八要素同口径**：不跨面板拼绝对 MOS（换同组 CMOS/MUSHRA + 95% CI）、不把 UTMOS/`SIM-r`/单向模型裁判当真值、不拿滑窗总长冒充帧移 `RTF_hop`、不用单一 WER 掩盖量化情感与擦音劣化。
> 2. **把指标背后的数学漏洞算清再签字**：转写锁定双边幂等归一化 + 中英 MER + Paired Bootstrap；会议看 `cpWER/tcpWER`；克隆跨模型只认 `SIM-o`；生成分布用 $1/n$ 外推剥离小样本抽样抖动税（$\mathrm{FAD}_\infty$）。
> 3. **先四层许可一票否决，再求硬约束帕累托前沿**：逐组件扫清 L1 代码 × L2 权重 × L3 数据遗传 × L4 依赖框架（遇未知默认阻断），淘汰不达标项后在可行域内用逐维非支配筛选拍板，不拿主观线性加权拍脑袋。
>
> **下一章阅读导航**：指标全部过线、开源四层许可也签字放行，但一套能 3 秒克隆任意人声的全模态系统一旦上线公网，立刻会面对最后一道生死底线——**深度伪造语音诈骗、声纹隐私越权、提示注入越狱以及合规音频水印溯源（如 GB 45438-2025 与 EU AI Act Art. 50）**。下一章进入 **[第 16 章：音频安全、深度伪造检测、神经水印与隐私合规](../chapters/16_safety-watermarking-privacy.md)**，为生产系统补齐最后一道安全护城河。

---
