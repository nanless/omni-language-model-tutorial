# 配套纯题解 · 第 29 章 · 语音识别、中文方言、多说话人与视听语料及 9 类工业标注

🌐 **简体中文** ｜ [English](../exercises_en/ex29_corpora-asr-dialects-speaker.md)

> [第 29 章](../chapters/44_corpora-multilingual-asr-translation.md)独立纯题解（《卷七》），收录全部 **10** 题（`E29-01` ～ `E29-10`），同步覆盖正文章尾 `q-e29-01` ～ `q-e29-05` 核验。统一复现：`python3 scripts/omni_lab.py run <cli_spec_id> --trace`。

| 题号 | CLI 规格 | 题型与难度 | 核心主题与正文对照 |
|---|---|---|---|
| [E29-01](#e29-01) | `E20-03` | `[T3 实验]` | 设备混杂正交去偏与语料许可/泄露 · [`q-e29-05`](../chapters/44_corpora-multilingual-asr-translation.md#sec-44-1) |
| [E29-02](#e29-02) | `E20-07` | `[T2 推导]` | SPARC（50 Hz）vs. Sylber 2.0（4.5 Hz）码率账本 |
| [E29-03](#e29-03) | `V3-E29-03` | `[T2 推导]` | SPEC-01 Kaldi 四件套流式管道与 `LC_ALL=C` 排序 |
| [E29-04](#e29-04) | `V3-E29-04` | `[T2 推导]` | SPEC-02 Lhotse 相对偏移与 MixedCut · [`q-e29-01`](../chapters/44_corpora-multilingual-asr-translation.md#sec-44-1) |
| [E29-05](#e29-05) | `V3-E29-05` | `[T2 推导]` | SPEC-03 Praat TextGrid 无缝拼接与 ARPAbet 重音 · [`q-e29-02`](../chapters/44_corpora-multilingual-asr-translation.md#sec-44-1) |
| [E29-06](#e29-06) | `V3-E29-06` | `[T2 推导]` | SPEC-04 NIST 10 列 RTTM 扫描线重叠 · [`q-e29-02`](../chapters/44_corpora-multilingual-asr-translation.md#sec-44-1) |
| [E29-07](#e29-07) | `V3-E29-07` | `[T2 推导]` | SPEC-05 STM/CTM 列语义与 SPEC-18 SOT 话轮 · [`q-e29-02`](../chapters/44_corpora-multilingual-asr-translation.md#sec-44-1) / [`q-e29-04`](../chapters/44_corpora-multilingual-asr-translation.md#sec-44-1) |
| [E29-08](#e29-08) | `V3-E29-08` | `[T2 推导]` | SPEC-06 AVA-Speech 四类 VAD 与 20 ms 帧移 · [`q-e29-04`](../chapters/44_corpora-multilingual-asr-translation.md#sec-44-1) |
| [E29-09](#e29-09) | `V3-E29-09` | `[T2 推导]` | SPEC-08 WebVTT 句点毫秒与 SPEC-09 全双工止语 |
| [E29-10](#e29-10) | `V3-E29-10` | `[T3 实验]` | 五级清洗瀑布、热词 B-WER 与常规词 U-WER · [`q-e29-01`](../chapters/44_corpora-multilingual-asr-translation.md#sec-44-1) / [`q-e29-03`](../chapters/44_corpora-multilingual-asr-translation.md#sec-44-1) |

<a id="e29-01"></a>

### E29-01：`[T3 实验 · 零 GPU 仿真]` 临床设备混杂模拟与正交去混杂

- **CLI**：`python3 scripts/omni_lab.py run E20-03 --trace`
- **题干**：400 训 / 400 测声学仿真中设备与阳性标签绑定 `0.90`（偏移 `3.2`），对比朴素岭分类器与类内正交投影在随机、均衡与反转医院集上的 AUC；并裁定 `q-e29-05` 语料商用合规与 `validated.tsv` 泄露风险。

$$
\mathbf{u}_{\mathrm{dev}} = \frac{\boldsymbol{\mu}_{y,d=1} - \boldsymbol{\mu}_{y,d=0}}{\lVert \boldsymbol{\mu}_{y,d=1} - \boldsymbol{\mu}_{y,d=0} \rVert_2},
\qquad
\mathbf{x}_{\perp} = \bigl(\mathbf{I} - \mathbf{u}_{\mathrm{dev}}\mathbf{u}_{\mathrm{dev}}^{\top}\bigr)\mathbf{x}
\tag{S29-1}
$$

式中 $\boldsymbol{\mu}_{y,d}$ 为同类 $y$ 下设备 $d$ 的类内均值，$\mathbf{u}_{\mathrm{dev}}$ 为归一化类内设备方向，$\mathbf{x}_\perp$ 为去混杂特征。

<details><summary>参考详解与数值验算</summary>

1. 朴素岭分类器随机切分虚高 `0.8646`（设备泄漏 `0.9850`），但均衡集跌 `0.4786`、反转院区崩至 `0.1067`；类内正交去偏后设备泄漏压至 `0.5763`，均衡与反转院区回升至 `0.5879 / 0.5559`。
2. `q-e29-05`：`LibriHeavy` 与 `AISHELL-1` 商用绿灯入池；`VoxPopuli` 须剥离 CC BY-NC 权重仅取 CC0 语音重训；`WenetSpeech` 及吴语/川渝子库受非商限制须物理隔离。`Common Voice` `validated.tsv` 跨切分混杂同说话人，须换用官方 `train.tsv / dev.tsv / test.tsv`。

</details>

- **一句话易错点**：跨类减全局均值会抹掉真实类别信号，设备方向必须在同一类别内部估计。

<a id="e29-02"></a>

### E29-02：`[T2 推导 · 码率账本]` SPARC（50 Hz）vs. Sylber 2.0（4.5 Hz）60 秒序列长度与信息率账本

- **CLI**：`python3 scripts/omni_lab.py run E20-07 --trace`
- **题干**：对比 `60 s` 口语在 `50 Hz` HuBERT（`9 bits/帧`）、`50 Hz` SPARC（14ch / 17ch 各 `8 bits`）、`12.5 Hz` Mimi（`1.10 kbps`）与 `4.5 Hz` Sylber 2.0（`12 bits/单元`）的步数、压缩比与码率。

<details><summary>参考详解与数值验算</summary>

1. `50 Hz` HuBERT 与 SPARC 均 `3,000` 步，码率 `450.0 bps` 与 `5,600.0 bps`（17ch `6,800.0 bps`）；`12.5 Hz` Mimi `750` 步（`4.00×`, `1,100.0 bps`）；`4.5 Hz` Sylber 2.0 仅 `270` 单元，较 50 Hz 压缩 **`11.11×`**、码率 **`54.0 bps`**。
2. 推至 10 分钟播客，音节级仅 `2,700` 步对帧级 `30,000` 步，大幅压低注意力二次方开销。

</details>

- **一句话易错点**：SPARC 须区分 14 通道标准版（`5,600 bps`）与 17 通道扩展版（`6,800 bps`）。

<a id="e29-03"></a>

### E29-03：`[T2 推导 · 标本校验]` SPEC-01 Kaldi 四件套流式管道、`LC_ALL=C` 排序与时长闭合校验

- **CLI**：`python3 scripts/omni_lab.py run V3-E29-03 --trace`
- **题干**：解析 `SPEC-01` 核对 `wav.scp` 流式管道 `|` 条数、`utt2spk` 的 `LC_ALL=C` 排序与 `spk_id` 前缀约束，及 `segments` 与 `utt2dur` 时长最大偏差和总时长。

<details><summary>参考详解与数值验算</summary>

1. `wav.scp` 共 `4` 条，其中 `3` 条以 `|` 结尾按需流式重采样；`6` 条语段全满足 `LC_ALL=C` 升序及 `spk_id` 前缀一致。
2. `segments` 差值与 `utt2dur` 最大偏差 **`0.0 s`**，语段总长 **`24.01 s`**。

</details>

- **一句话易错点**：在 UTF-8 本地化环境漏设 `LC_ALL=C` 排序会直接触发 Kaldi 目录校验失败。

<a id="e29-04"></a>

### E29-04：`[T2 推导 · 标本校验]` SPEC-02 Lhotse `CutSet` 相对偏移与 `MixedCut` 零磁盘膨胀校验

- **CLI**：`python3 scripts/omni_lab.py run V3-E29-04 --trace`
- **题干**：解析 `SPEC-02` 核对 `MonoCut / MixedCut` 计数、`supervisions[0].start == 0.0 s` 相对偏移、`MixedCut` 额外磁盘字节与混噪 SNR，并答 `q-e29-01` 多档 SNR 混噪优势。

<details><summary>参考详解与数值验算</summary>

1. 共 `4` 条 Cut（`3` 单轨 + `1` 混合），全部单轨监督起点均为相对偏移 `0.0 s`；`MixedCut` 磁盘膨胀 **`0` 字节**、混噪 SNR **`12.0 dB`**。
2. `q-e29-01`：`3` 档 `MUSAN` 噪声预落盘令磁盘膨胀 4 倍且固化相位，`MixedCut` 在内存按需动态叠加既零冗余又支持跨轮随机偏移。

</details>

- **一句话易错点**：将长录音绝对起点重复填入 `supervisions[0].start` 会切出全静音错位片段。

<a id="e29-05"></a>

### E29-05：`[T2 推导 · 标本校验]` SPEC-03 Praat `TextGrid` 双层区间无缝拼接与 ARPAbet 重音审计

- **CLI**：`python3 scripts/omni_lab.py run V3-E29-05 --trace`
- **题干**：解析 `SPEC-03` 统计 `words / phones` 区间数、边界最大缝隙与 ARPAbet 重音分布，并修复 `q-e29-02` ③ 中 `xmax = 0.480` 对 `xmin = 0.485` 缺陷。

<details><summary>参考详解与数值验算</summary>

1. 双层含 `words` `8` 区间、`phones` `25` 区间，最大缝隙均为 `0.0 s`；主重音 `1` 计 `5` 个、非重读 `0` 计 `4` 个。
2. `q-e29-02` ③ 出现 `5 ms` 空洞违反 IntervalTier 连续性，须对齐边界或显式补空文本 `""` 静音格。

</details>

- **一句话易错点**：IntervalTier 首尾须严格无缝衔接，微小 `5 ms` 缝隙即会打断强对齐解析器。

<a id="e29-06"></a>

### E29-06：`[T2 推导 · 标本校验]` SPEC-04 NIST 10 列 `RTTM` 校验与扫描线精确重叠时长计算

- **CLI**：`python3 scripts/omni_lab.py run V3-E29-06 --trace`
- **题干**：解析 `SPEC-04` 核对 10 列 `SPEAKER` 合法行，用扫描线算 4 场会议并发重叠时长；并辨析 `q-e29-02` ① 中 `sox trim 354.750 2.380` 与 `ffmpeg -to` 的列语义差异。

$$
T_{\mathrm{ov}} = \sum_{k:\, c_k \ge 2} \bigl(\tau_{k+1} - \tau_k\bigr),
\qquad
\mathrm{DER} = \frac{T_{\mathrm{miss}} + T_{\mathrm{fa}} + T_{\mathrm{conf}}}{T_{\mathrm{ref}}}
\tag{S29-2}
$$

式中 $\tau_k$ 为排序事件时间戳，$c_k$ 为该段并发说话人数，$T_{\mathrm{miss}}, T_{\mathrm{fa}}, T_{\mathrm{conf}}, T_{\mathrm{ref}}$ 分别为漏检、虚警、混淆与参考总时长。

<details><summary>参考详解与数值验算</summary>

1. 合法 10 列共 `30` 行、4 场会议：`AMI_EN2002a = 6.48 s`、`AMI_ES2004a = 2.23 s`、`ALIMEETING_R8001_M8004 = 5.90 s`、`DIHARD3_DH_DEV_0018 = 2.54 s`，合计 **`17.15 s`**。
2. `q-e29-02` ①：RTTM 第 5 列 `2.380` 是持续时长而非结束时间；`sox trim` 第二参本就是时长故恰好可用，但若换 `ffmpeg` 必须用 `-t 2.380` 或 `-to 357.130`。

</details>

- **一句话易错点**：重叠时长须用扫描线统计 $c_k \ge 2$，两两相加会在三人齐说时重复计数。

<a id="e29-07"></a>

### E29-07：`[T2 推导 · 标本校验]` SPEC-05 `STM/CTM` 列语义核验与 SPEC-18 `SOT <sc>` 串行话轮对照

- **CLI**：`python3 scripts/omni_lab.py run V3-E29-07 --trace`
- **题干**：核验 `SPEC-05` 中 `STM`（`begin, end`）与 `CTM`（`begin, dur`）列语义、抢话低置信词（`< 0.50`）与 `SPEC-18` `SOT <sc>` 话轮数，并答 `q-e29-02` ② 及 `q-e29-04` 回补场景。

<details><summary>参考详解与数值验算</summary>

1. `STM` `3` 段（均 `end > begin`）、`CTM` `18` 词（均 `dur < begin`）；重叠区低置信词 `2` 个（`['thousand', 'yeah']`），最低 `0.38`；`SOT <sc>` 串行 `3` 话轮。
2. `CTM` 第 4 列误作结束时间送入 `MeetEval` 会倒挂词窗污染 `tcpWER`；`SOT <sc>` 整句串行保上下文连贯，但需逐词高亮或声纹定位回放时须回补 `RTTM`。

</details>

- **一句话易错点**：`STM` 为 `(begin, end)` 而 `CTM / RTTM` 为 `(begin, duration)`，混写必毁会议评测。

<a id="e29-08"></a>

### E29-08：`[T2 推导 · 标本校验]` SPEC-06 `AVA-Speech` 四类 VAD 时长分布与 20 ms 帧移索引核验

- **CLI**：`python3 scripts/omni_lab.py run V3-E29-08 --trace`
- **题干**：解析 `SPEC-06` 统计四类 VAD 时长与总语音时长，算 `20 ms` 帧移下 `5,670 ms` 帧号，并按 `q-e29-04` 将 `911.82–915.26 s`（相对 `900.00 s`）换算为起止帧索引。

$$
f_{\mathrm{start}} = \left\lfloor \frac{t_{\mathrm{start,ms}}}{h_{\mathrm{ms}}} \right\rfloor,
\qquad
f_{\mathrm{end}} = \left\lfloor \frac{t_{\mathrm{end,ms}}}{h_{\mathrm{ms}}} \right\rfloor
\tag{S29-3}
$$

式中 $t_{\mathrm{start,ms}}, t_{\mathrm{end,ms}}$ 为相对起点毫秒时间，$h_{\mathrm{ms}} = 20\ \mathrm{ms}$ 为帧移，$f_{\mathrm{start}}, f_{\mathrm{end}}$ 为离散帧号。

<details><summary>参考详解与数值验算</summary>

1. `7` 段覆盖 `4` 类总长 `22.44 s`：含语音 `15.89 s`（`SPEECH_WITH_MUSIC = 8.03 s`、`CLEAN_SPEECH = 4.42 s`、`SPEECH_WITH_NOISE = 3.44 s`），`NO_SPEECH = 6.55 s`。
2. `5,670 ms` 得 $\lfloor 5670/20 \rfloor = \mathbf{283}$；`q-e29-04` 相对时间 `11,820–15,260 ms` 得起止帧 **`591`** 与 **`763`**。

</details>

- **一句话易错点**：换算帧号前漏减片段起点偏移（`900.00 s`）会导致全段帧索引越界。

<a id="e29-09"></a>

### E29-09：`[T2 推导 · 标本校验]` SPEC-08 同传 `WebVTT` 句点毫秒与 SPEC-09 全双工四态止语校验

- **CLI**：`python3 scripts/omni_lab.py run V3-E29-09 --trace`
- **题干**：核对 `SPEC-08` WebVTT 字幕条数、SRT 逗号违规数及同传延迟，并核验 `SPEC-09` 全双工 4 类事件止语数及打断确认时延是否满足 `<= 160 ms` SLA。

<details><summary>参考详解与数值验算</summary>

1. `SPEC-08` 含 `7` 条标准句点毫秒字幕、`0` 处 SRT 逗号违规，平均同传延迟 **`1,577.14 ms`**、最大 `2,290 ms`。
2. `SPEC-09` 4 类事件中仅 `1` 类（`user_barge_in`）触发止语，思考停顿与 `uh-huh` 回馈均不冲刷队列；打断确认时延 **`140 ms <= 160 ms`** 达标。

</details>

- **一句话易错点**：WebVTT 毫秒分隔符须为英文句点 `.`，误用 SRT 逗号 `,` 会使字幕被静默丢弃。

<a id="e29-10"></a>

### E29-10：`[T3 实验 · 零 GPU 审计]` 五级清洗有效可训练率 η_eff 瀑布与热词 B-WER 与常规词 U-WER 权衡审计

- **CLI**：`python3 scripts/omni_lab.py run V3-E29-10 --trace`
- **题干**：（1）算五级留存 `0.72 / 0.90 / 0.85 / 0.80 / 0.95` 的 $\eta_{\mathrm{eff}}$ 与 `100,000 h` 有效时长，并解析 `SPEC-17` 算偏置前后热词 `B-WER` 与常规词 `U-WER`；（2）算 `q-e29-01`（`4,000 h` 四级留存）与 `q-e29-03` 中英 `MER` 及标点反转风险。

$$
\eta_{\mathrm{eff}} = \prod_{k=1}^{K}\eta_k,
\qquad
\mathrm{B\text{-}WER} = \frac{E_{\mathrm{hot}}}{N_{\mathrm{hot}}},
\qquad
\mathrm{U\text{-}WER} = \frac{E_{\mathrm{unbiased}}}{N_{\mathrm{unbiased}}}
\tag{S29-4}
$$

式中 $\eta_k$ 为各级留存率，$E_{\mathrm{hot}}, N_{\mathrm{hot}}$ 为热词错误数与总数，$E_{\mathrm{unbiased}}, N_{\mathrm{unbiased}}$ 为非偏置常规词错误数与总数。

$$
\mathrm{MER} = \frac{N_S + N_D + N_I}{N_{\mathrm{ref,zh}} + N_{\mathrm{ref,en}}}
\tag{S29-5}
$$

式中 $N_S, N_D, N_I$ 为混合切分替换、删除与插入数，$N_{\mathrm{ref,zh}}, N_{\mathrm{ref,en}}$ 为参考汉字数与英文词数。

<details><summary>参考详解与数值验算</summary>

1. 五级连乘 $\eta_{\mathrm{eff}} = \mathbf{0.418608}$，`100,000 h` 实得 **`41,860.8 h`**；`q-e29-01` 四级连乘 `0.75×0.60×0.40×0.50 = 0.0900`，`4,000 h` 仅余 **`360.0 h`**。
2. `SPEC-17`（`boost = 4.5`）修复全部 `3` 个热词使热词 **`B-WER`** 由 `1.00` 降至 **`0.00`**，但把常规词 `"张嘴"` 误劫持成 `"张伟"`（`1` 次过触发），使常规词 **`U-WER`** 由 `0.000` 升至 **`0.1667`**（`1/6`），须设 `FBR` 上限遏制过触发。
3. `q-e29-03`：参考 9 汉字 + 2 英文词共 11 单元，`"baseline" → "贝斯莱"` 计 3 编辑，得 `MER = 3/11 = 27.27%`。`"不要，给张伟转"` vs `"不要给张伟转"` 归一化 WER 为 `0.00%` 却语义反转，必须并行报告原始标点与 ITN 指标。

</details>

- **一句话易错点**：不可把热词错误率 `B-WER` 与常规词错误率 `U-WER` 写反，上线须双指标协同把关。
