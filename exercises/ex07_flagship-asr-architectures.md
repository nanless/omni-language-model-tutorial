# 配套习题册 · 第 7 章 · 主流语音识别架构剖析与前沿演进

🌐 **简体中文** ｜ [English](../exercises_en/ex07_flagship-asr-architectures.md)

> 本册为 [第 7 章 · 主流语音识别架构剖析与前沿演进](../chapters/11_flagship-asr-architectures.md) 的独立纯题解（《卷七》），收录全部 **12 道零 GPU 习题**（`E07-01`～`E07-12`），全部数值经纯 NumPy 与仓内标本实跑核验。

## 本章 12 题速查表

| 题号 | 难度 | CLI 规格 ID | 核心考点 |
| :---: | :---: | :--- | :--- |
| [`E07-01`](#e07-01) | T1 | `E04-10` | 流式分块叠字清洗与白名单 |
| [`E07-02`](#e07-02) | T2 | `E04-11` | 语义感知 ITN 正反护栏 |
| [`E07-03`](#e07-03) | T3 | `E04-19` | 语码转换生育率、CMI 与 LAL 翻转 |
| [`E07-04`](#e07-04) | T3 | `E04-20` | 中英混说 MER 对比空格 WER 失真 |
| [`E07-05`](#e07-05) | T1 | `V3-E07-05` | `Whisper-large-v3-turbo` 32/4 层核验 |
| [`E07-06`](#e07-06) | T1 | `V3-E07-06` | `Parakeet-TDT-0.6B-v3` 持续时间集合 |
| [`E07-07`](#e07-07) | T2 | `V3-E07-07` | `Qwen3-ASR-1.7B` AuT 与 Thinker GQA |
| [`E07-08`](#e07-08) | T2 | `V3-E07-08` | `Voxtral-Mini-4B-Realtime` 延迟算账 |
| [`E07-09`](#e07-09) | T2 | `V3-E07-09` | `SenseVoice-Small` 与四范式标本对照 |
| [`E07-10`](#e07-10) | T3 | `V3-E07-10` | `Voxtral-Realtime` 三档步进映射 |
| [`E07-11`](#e07-11) | T3 | `V3-E07-11` | 纯 NAR 单步并行解码对比 AR 扩展 |
| [`E07-12`](#e07-12) | T4 | `V3-E07-12` | 10 强 ASR 三轴 Pareto 前沿提取 |

### 正文章尾思考题 ↔ 本册 CLI 题解双向导航

| 正文章尾题号 | 正文核心题干 | 本册对应 CLI 题解 | 覆盖说明 |
|---|---|---|---|
| [`q-e07-01`](../chapters/11_flagship-asr-architectures.md#sec-11-1) | `24 s` 语音 Whisper 固定窗 vs Parakeet 注意力面积 | 见文末补充点拨 | 独立于 CLI 题（可参 [`E07-05`](#e07-05)、[`E07-06`](#e07-06)），文末精确算术 |
| [`q-e07-02`](../chapters/11_flagship-asr-architectures.md#sec-11-1) | `Voxtral-Realtime` 配置反推帧率、延迟与 KV 时长 | [`E07-08`](#e07-08)、[`E07-10`](#e07-10) | 文末补充 `sliding_window` `15.0 s / 655.36 s` 核算 |
| [`q-e07-03`](../chapters/11_flagship-asr-architectures.md#sec-11-1) | Whisper 三道防幻觉电路式 `(7-2)` 边界判定 | 见文末补充点拨 | 独立于 CLI 题，文末给出互斥分支判定与机理 |
| [`q-e07-04`](../chapters/11_flagship-asr-architectures.md#sec-11-1) | 非自回归大词表 TurboCTC 的 $U \le T$ 物理边界 | [`E07-11`](#e07-11) | 文末按 `4.5` 词/秒与 `10 s` 补算字符 vs 大 BPE 帧数 |
| [`q-e07-05`](../chapters/11_flagship-asr-architectures.md#sec-11-1) | 跨评测口径排错与合规审计 | 见文末补充点拨 | 独立于 CLI 题（可参 [`E07-07`](#e07-07)、[`E07-09`](#e07-09)），文末逐条纠错 |
| [`q-e07-06`](../chapters/11_flagship-asr-architectures.md#sec-11-1) | 英语 20,000 h 质检与多方言直播双场景架构选型 | 见文末补充点拨 | 独立于 CLI 题（可参 [`E07-12`](#e07-12)），文末给出双场景方案 |

---

<a id="e07-01"></a>

### E07-01：中文流式分块叠字清洗器与合法重叠词白名单

**题型**：T1 热身 · 精确算法 ｜ **CLI**：`python3 scripts/omni_lab.py run E04-10 --trace`

**题干**：按白名单 `{"想","看","爸","妈","慢","谢",...}`（连字压至 2 字，其余压至 1 字）清洗 `"我我我想想查查电电脑，看看看爸爸妈妈慢慢走，谢谢！"`，写出结果与统计。

<details><summary>参考解答与数值验算</summary>

`"我我我"→"我"`、`"查查"→"查"`、`"电电"→"电"`、`"看看看"→"看看"`，其余合法叠词保留。输出 **`"我想想查电脑，看看爸爸妈妈慢慢走，谢谢！"`**（留 **`6`** 组合法叠词，清 **`4`** 处口吃）。

</details>

**易错点**：全局单字去重会误删“爸爸”“慢慢”“谢谢”，流式去重须配白名单并锁游程上限为 `2`。

---

<a id="e07-02"></a>

### E07-02：后 ASR 语义感知逆文本归一化（`REQUIRE-ITN` vs. `FORBID-ITN`）

**题型**：T2 推导 · 机理仿真 ｜ **CLI**：`python3 scripts/omni_lab.py run E04-11 --trace`

**题干**：对句 1 `"二零二六年十二月七日下午三点半，三五个人花了三百五十元。"` 与句 2 `"他一心一意把错误率压低了百分之十二点五，万一失败还能重来。"`，比较语义护栏 ITN 与朴素全局数字转换器在 `REQUIRE-ITN`（4 处）和 `FORBID-ITN`（3 处）上的准确率。

<details><summary>参考解答与数值验算</summary>

语义护栏法将日期、时刻、金额、百分比全部规范转换，并保护 `"三五"`、`"一心一意"`、`"万一"`，两项准确率均 **`100.0%`**，句 1 输出 **`"2026年12月7日下午3:30，三五个人花了350元。"`**；朴素法 `FORBID-ITN` 跌至 **`0.0%`**，错改 **`3`** 处。

</details>

**易错点**：忽视 `FORBID-ITN` 保护率会把“三五个人”错改为“35 个人”。

---

<a id="e07-03"></a>

### E07-03：语码转换 BPE 生育率膨胀、CMI 与帧级 LAL 边际翻转

**题型**：T3 实验 · 机理仿真 ｜ **CLI**：`python3 scripts/omni_lab.py run E04-19 --trace`

**题干**：`4.0 s` 12 词口语经 `12.5 Hz` 编码得 `50` 帧，英/中英/约鲁巴语生育率 $\Phi = 1.25, 1.95, 3.80$：（1）求约鲁巴膨胀倍数、三者声文比及 5 中 3 英句的 `CMI`；（2）嵌入词 `sync` 声学 `-1.2` 对谐音 `-2.6`（权重 $\gamma = 0.65$），比较单语中文先验（`-5.4` 对 `-1.4`）与帧级 LAL（`-2.1` 对 `-2.4`）的得分边际。

$$
\mathrm{CMI} = 100\left(1 - \frac{\max_j n_j}{N_{\mathrm{tok}}}\right), \qquad R_{\mathrm{a/t}} = \frac{T_{\mathrm{enc}}}{N_{\mathrm{word}}\,\Phi}, \qquad \Delta S = (\ell_{\mathrm{ac}}^{+}-\ell_{\mathrm{ac}}^{-}) + \gamma(\ell_{\mathrm{lm}}^{+}-\ell_{\mathrm{lm}}^{-}) \tag{S7-1}
$$

其中，$n_j$ 为第 $j$ 语种词数，$N_{\mathrm{tok}}$ 为总词数，$T_{\mathrm{enc}}$ 为编码帧数，$N_{\mathrm{word}}$ 为口语词数，$\Phi$ 为子词生育率，$\ell_{\mathrm{ac}}, \ell_{\mathrm{lm}}$ 分别为声学与语言对数似然，$\gamma$ 为浅融合权重。

<details><summary>参考解答与数值验算</summary>

1. 约鲁巴语相对英语膨胀 $3.80/1.25 = \mathbf{3.04\times}$；三者子词数为 `15.0 / 23.4 / 45.6`，声文比依次为 **`3.3333 / 2.1368 / 1.0965`**；5 中 3 英句 $\mathrm{CMI} = 100\times(1-5/8) = \mathbf{37.5\%}$。
2. 声学优势 `+1.400`。单语中文先验拖累 `0.65 × (-4.0) = -2.600`，净边际 **`-1.200`**（误出谐音）；帧级 LAL 贡献 `0.65 × (+0.3) = +0.195`，边际翻正为 **`+1.595`**（净增 **`+2.795`**）。

</details>

**易错点**：低资源语种在英文主导词表下生育率暴涨 3 倍以上，声文比逼近 `1.0` 时低帧率 CTC 会触碰 $U \le T$ 合法路径下限。

---

<a id="e07-04"></a>

### E07-04：中英混说混合错误率（MER）对比粗糙空格 WER 失真审计

**题型**：T3 实验 · 精确算法 ｜ **CLI**：`python3 scripts/omni_lab.py run E04-20 --trace`

**题干**：参考句 `"请帮我 review 这份 latency 报告"`（7 汉字 + 2 英文词）对假设 `"请帮我瑞维这份 latency 报告"`，对比标准 MER（汉字按字、英文按词）与粗糙纯空格切词 WER。

$$
\mathrm{MER} = \frac{S_{\mathrm{mix}} + D_{\mathrm{mix}} + I_{\mathrm{mix}}}{N_{\mathrm{zh\_char}} + N_{\mathrm{en\_word}}} \tag{S7-2}
$$

其中，$S_{\mathrm{mix}}, D_{\mathrm{mix}}, I_{\mathrm{mix}}$ 为混合切分下的替换、删除与插入数，$N_{\mathrm{zh\_char}}$ 与 $N_{\mathrm{en\_word}}$ 为参考汉字数和英文词数。

<details><summary>参考解答与数值验算</summary>

标准 MER 切为 `9` 单元，仅 `review → 瑞 + 维` 计 1 替换 + 1 插入，得 **`MER = 2/9 = 22.22%`**；纯空格切分将参考切为 `5` 块、假设前段粘连为 `"请帮我瑞维这份"`（1 替换 + 2 删除），虚高至 **`WER = 3/5 = 60.00%`**，失真 **`2.70×`**。

</details>

**易错点**：中英混说直接按空格算 WER，只要一个英文词转成中文谐音就会吞并左右相邻汉字块，把单处错误放大近 3 倍。

---

<a id="e07-05"></a>

### E07-05：`Whisper-large-v3-turbo` 仓内配置 32/4 层非对称核验

**题型**：T1 热身 · 配置标本核验 ｜ **CLI**：`python3 scripts/omni_lab.py run V3-E07-05 --trace`

**题干**：核验 [`03_whisper_large_v3_turbo_config.json`](../assets/configs/specimens/03_whisper_large_v3_turbo_config.json) 的编解码层数、`d_model`、梅尔维数与词表，计算相对 `large-v3`（32 层解码）的压缩倍率。

$$
R_{\mathrm{dec}} = \frac{L_{\mathrm{dec}}^{\mathrm{v3}}}{L_{\mathrm{dec}}^{\mathrm{turbo}}} \tag{S7-3}
$$

其中，$L_{\mathrm{dec}}^{\mathrm{v3}}$ 与 $L_{\mathrm{dec}}^{\mathrm{turbo}}$ 分别为原版与蒸馏版的解码层数，$R_{\mathrm{dec}}$ 为压缩比。

<details><summary>参考解答与数值验算</summary>

`encoder_layers = 32`、`decoder_layers = 4`、`d_model = 1280`、`num_mel_bins = 128`、`vocab_size = 51866`，解码器压缩倍率 $R_{\mathrm{dec}} = 32 / 4 = \mathbf{8.0\times}$。保留 32 层编码维持声学鲁棒性，裁剪 8 倍自回归解码层可大幅缓解显存带宽瓶颈。

</details>

**易错点**：Turbo 版仍是 `30 s` 固定窗（`1,500` 帧）离线 AED，仍须配 `zlib`、`avg_lp` 与 `no_speech` 防幻觉电路。

---

<a id="e07-06"></a>

### E07-06：`Parakeet-TDT-0.6B-v3` 仓内配置持续时间集合与跳帧校验

**题型**：T1 热身 · 配置标本核验 ｜ **CLI**：`python3 scripts/omni_lab.py run V3-E07-06 --trace`

**题干**：核验仓内 [`04_parakeet_tdt_0_6b_v3_config.json`](../assets/configs/specimens/04_parakeet_tdt_0_6b_v3_config.json) 的 `durations` 集合、最大跳帧数、词表规模、编码器层数、梅尔维数及零时长转移合法性。

<details><summary>参考解答与数值验算</summary>

实读标本得 `durations = [0, 1, 2, 3, 4]`、`max_duration_skip = 4`（`8×` 下采样 `80 ms`/帧下单步最多跨 `320 ms`）、`vocab_size = 8193`、`encoder_layers = 24`、`num_mel_bins = 128`，且 `has_zero_duration_for_nonblank = True`（非空白可取 $d = 0$ 同帧连发子词，空白必须 $d \ge 1$）。

</details>

**易错点**：实现 TDT 解码时若未屏蔽空白符的 $d = 0$ 分支，时间指针将停滞不前导致推理死循环。

---

<a id="e07-07"></a>

### E07-07：`Qwen3-ASR-1.7B` 仓内配置 AuT 编码器与 Thinker GQA 核验

**题型**：T2 推导 · 配置标本核验 ｜ **CLI**：`python3 scripts/omni_lab.py run V3-E07-07 --trace`

**题干**：核验 [`16_qwen3_asr_1_7b_config.json`](../assets/configs/specimens/16_qwen3_asr_1_7b_config.json) 中 AuT 音频编码器层数与维度、Thinker LLM 层数与词表规模、声明支持语种数及 GQA 组倍率 $G_{\mathrm{GQA}} = n_h / n_{\mathrm{kv}}$。

<details><summary>参考解答与数值验算</summary>

AuT：`audio_encoder_layers = 24`、`audio_d_model = 1024`、`num_mel_bins = 128`、`audio_output_dim = 2048`。Thinker：`llm_layers = 28`、`llm_hidden_size = 2048`、`vocab_size = 151936`、`llm_gqa_ratio = 2`，支持 **`30`** 语种。

</details>

**易错点**：不要把 `Qwen3-ASR-1.7B`（`7-Set`）与 `Parakeet-TDT`（`8-Set`）公开 WER 跨口径直接作差。

---

<a id="e07-08"></a>

### E07-08：`Voxtral-Mini-4B-Realtime` 仓内配置流式延迟 token 算账

**题型**：T2 推导 · 配置标本核验 ｜ **CLI**：`python3 scripts/omni_lab.py run V3-E07-08 --trace`

**题干**：读取 [`18_voxtral_mini_4b_realtime_2602_config.json`](../assets/configs/specimens/18_voxtral_mini_4b_realtime_2602_config.json)，由 `audio_length_per_tok`、`downsample_factor` 与 `default_num_delay_tokens` 推导单 token 物理时长、音频帧率与默认流式延迟。

$$
T_{\mathrm{tok}} = 10.0 \cdot L_{\mathrm{tok}}, \qquad f_r = \frac{1000}{T_{\mathrm{tok}}}, \qquad \Delta t_{\mathrm{delay}} = N_{\mathrm{delay}}\,T_{\mathrm{tok}} \tag{S7-4}
$$

其中，$L_{\mathrm{tok}}$ 为 `audio_length_per_tok`（对应 `10 ms` 梅尔帧倍数），$T_{\mathrm{tok}}$ 为单音频 token 时长（`ms`），$f_r$ 为音频 token 帧率（`Hz`），$N_{\mathrm{delay}}$ 为默认延迟 token 数。

<details><summary>参考解答与数值验算</summary>

标本参数为 `audio_length_per_tok = 8`、`downsample_factor = 4`、`default_num_delay_tokens = 6`。代入式 `(S7-4)` 得 $T_{\mathrm{tok}} = \mathbf{80.0\ \mathrm{ms}}$、音频帧率 $f_r = \mathbf{12.5\ \mathrm{Hz}}$、默认流式延迟 $\Delta t_{\mathrm{delay}} = 6 \times 80.0 = \mathbf{480.0\ \mathrm{ms}}$。

</details>

**易错点**：不要把投影器 `downsample_factor = 4` 误当总下采样倍率，算上前端 `2×` 卷积总倍率是 `8×`（即每音频 token 对应 `80 ms`）。

---

<a id="e07-09"></a>

### E07-09：`SenseVoice-Small` 与多款 ASR 标本跨范式配置对照

**题型**：T2 推导 · 跨范式对照 ｜ **CLI**：`python3 scripts/omni_lab.py run V3-E07-09 --trace`

**题干**：联合核验 `09_sensevoice_small_config.yaml` 与前述三款 JSON 标本，汇总四范式的编码结构、梅尔一致性与词表跨度。

<details><summary>参考解答与数值验算</summary>

| 模型 | 范式 | 编码器 / 前端 | 词表 |
| :--- | :---: | :--- | :---: |
| `SenseVoice-Small` | `nar_ctc` | SANM `50` 块 + `20` `tp_blocks` | 独立多任务 |
| `Whisper-v3-turbo` | `aed` | `32/4` 层 / `128-Mel` | `51,866` |
| `Parakeet-TDT-0.6B` | `tdt` | `24` 层 FastConformer / `128-Mel` | `8,193` |
| `Qwen3-ASR-1.7B` | `llm_asr` | `24` AuT + `28` Thinker / `128-Mel` | `151,936` |

三款 JSON 标本一致采用 **`128-Mel`**（`all_json_specimens_128mel = True`），词表由 `8,193` 跨至 `151,936`。

</details>

**易错点**：词表从 `8K` 扩至 `152K` 会令嵌入表与输出头显存骤增，端侧预算不可漏算词表层。

---

<a id="e07-10"></a>

### E07-10：`Voxtral-Realtime` 延迟条件化步进映射（`240 / 480 / 960 ms`）

**题型**：T3 实验 · 延迟条件化 ｜ **CLI**：`python3 scripts/omni_lab.py run V3-E07-10 --trace`

**题干**：在 `step_ms = 80.0 ms` 下计算 `240 / 480 / 960 ms` 三档延迟对应的步数，并用 `d_emb = 8` 正弦时间延迟嵌入核验 `240 ms` 与 `480 ms` 嵌入向量的余弦相似度。

$$
\tau_{\mathrm{delay}} = \frac{\Delta t_{\mathrm{delay}}}{T_{\mathrm{tok}}}, \qquad \mathbf{e}(\tau) = \left[\sin(\tau\omega_0),\dots,\sin(\tau\omega_3),\cos(\tau\omega_0),\dots,\cos(\tau\omega_3)\right]^\top \tag{S7-5}
$$

其中，$\tau_{\mathrm{delay}}$ 为延迟步数，$\omega_j = 10000^{-2j/8}$ 为正弦频率基，$\mathbf{e}(\tau)$ 为延迟条件向量。

<details><summary>参考解答与数值验算</summary>

三档延迟分别映射为 `delay_token_steps = [3, 6, 12]` 步；`240 ms`（3 步）与 `480 ms`（6 步）的正弦条件嵌入余弦相似度为 **`0.491222`**（`< 0.99`，`distinct_delay_embeddings = True`），确保单权重模型按条件向量区分不同前瞻窗口。

</details>

**易错点**：流式目标延迟须取 `80 ms` 的整数倍并与推理期条件向量同步切换，否则模型内部前瞻预期会与实际缓冲脱节。

---

<a id="e07-11"></a>

### E07-11：Granite / 纯 NAR 单步并行解码与 AR 长度延迟对比

**题型**：T3 实验 · 延迟算账 ｜ **CLI**：`python3 scripts/omni_lab.py run V3-E07-11 --trace`

**题干**：设编码器固定耗时 $t_{\mathrm{enc}} = 18.0\ \mathrm{ms}$、单解码步 $t_{\mathrm{step}} = 6.0\ \mathrm{ms}$。计算输出长度 $L \in \{10, 30, 60\}$ 时纯 NAR（固定 1 步）与 AR（$L$ 步）的端到端耗时及加速比。

$$
t_{\mathrm{NAR}} = t_{\mathrm{enc}} + t_{\mathrm{step}}, \qquad t_{\mathrm{AR}}(L) = t_{\mathrm{enc}} + L\,t_{\mathrm{step}}, \qquad S(L) = \frac{t_{\mathrm{AR}}(L)}{t_{\mathrm{NAR}}} \tag{S7-6}
$$

其中，$t_{\mathrm{enc}}$ 为编码器耗时，$t_{\mathrm{step}}$ 为单步解码耗时，$L$ 为输出 token 数，$S(L)$ 为端到端加速比。

<details><summary>参考解答与数值验算</summary>

NAR 耗时恒为 **`24.0 ms`**；AR 在 `L = 10 / 30 / 60` 下耗时依次为 **`78.0 / 198.0 / 378.0 ms`**，端到端加速比依次为 **`3.25× / 8.25× / 15.75×`**。呼应主章 `q-e07-04`：`12.5 Hz` 低帧率单步 TurboCTC 须配 `16,384` 类大 BPE 词表确保 $U \le T$，字符级词表会直接超帧数上限。

</details>

**易错点**：受阿姆达尔定律和固定编码耗时 $t_{\mathrm{enc}}$ 制约，$L = 60$ 时的真实端到端提速是 `15.75×` 而非按解码步数直除得到的 `60×`。

---

<a id="e07-12"></a>

### E07-12：主流 10 强 ASR 错词率-延迟-显存 Pareto 前沿提取

**题型**：T4 系统 · 多目标选型 ｜ **CLI**：`python3 scripts/omni_lab.py run V3-E07-12 --trace`

**题干**：在脚本给出的 10 个三轴 ASR 候选配置 `(WER%, 延迟 ms, 显存)`（三轴均越小越优）中，提取非支配 Pareto 前沿集合与严格被支配淘汰集合。

$$
A \prec B \iff \left(w_A \le w_B \land l_A \le l_B \land m_A \le m_B\right) \land \left(w_A < w_B \lor l_A < l_B \lor m_A < m_B\right) \tag{S7-7}
$$

其中，$w, l, m$ 分别代表错词率、推理延迟与显存占用，$A \prec B$ 表示方案 $A$ 严格支配方案 $B$。

<details><summary>参考解答与数值验算</summary>

非支配 **Pareto 前沿（5 款）**：`sensevoice_small`、`parakeet_tdt_0_6b`、`fastconformer_ctc`、`qwen3_asr_1_7b`、`canary_1b`；**严格被支配（5 款）**：`whisper_v3_turbo`、`voxtral_4b_rt`、`whisper_large_v3`、`dominated_legacy_a`、`dominated_legacy_b`。

</details>

**易错点**：静态三轴前沿未纳入严格因果流式、动态热词与许可合规约束，选型须先按业务硬红线过滤。

---

## 正文章尾思考题补充点拨

本节面向 [第 7 章 §7.7](../chapters/11_flagship-asr-architectures.md#sec-11-7) 中独立于 CLI 题或存在扩展问项的 6 道思考题，给出逐项精确验算与合规核查结论。

- **[`q-e07-01`](../chapters/11_flagship-asr-architectures.md#sec-11-1)（`24 s` 语音 Whisper 固定窗 vs Parakeet-TDT 注意力面积）**：
  <details><summary>展开补充点拨与数值验算</summary>

  `10 ms` 帧移对应 `100 Hz` 梅尔帧。`Whisper-large-v3` 强行补零至 `30 s`（`3,000` 帧）后经 `2×` 下采样得 $T_{\mathrm{enc}} = \mathbf{1{,}500}$；`Parakeet-TDT-0.6B-v3` 按实际 `24 s`（`2,400` 帧）经 `8×` 下采样得 $T_{\mathrm{enc}} = \mathbf{300}$。两者单层全局自注意力得分矩阵元素数量之比为 $(1{,}500 / 300)^2 = \mathbf{25.0\times}$。

  </details>

- **[`q-e07-02`](../chapters/11_flagship-asr-architectures.md#sec-11-1)（`Voxtral-Mini-4B-Realtime` 滚动 KV 缓存时长补充）**：
  <details><summary>展开补充点拨与数值验算</summary>

  由标本 `18_voxtral_mini_4b_realtime_2602_config.json`：① 入口 `2×` 卷积后编码器帧率为 **`50.0 Hz`**（`20 ms`/帧），经 `downsample_factor = 4` 投影后为 **`12.5 Hz`**（`80 ms`/token）；② 默认 `default_num_delay_tokens = 6` 对应 **`480.0 ms`**，`240 ms / 960 ms` 分别对应 $\tau_{\mathrm{delay}} = \mathbf{3}$ 与 **`12`** 步；③ 编码器 `sliding_window = 750` 覆盖 $750 / 50 = \mathbf{15.0\ \mathrm{s}}$ 历史音频，语言主干 `sliding_window = 8,192`（GQA `32/8` 头）按纯音频 `12.5 Hz` 计理论可覆盖 $8{,}192 / 12.5 = \mathbf{655.36\ \mathrm{s}}$（约 `10.9 min`，实际需与已生成文本 token 共享窗口）。

  </details>

- **[`q-e07-03`](../chapters/11_flagship-asr-architectures.md#sec-11-1)（Whisper 三道防幻觉电路边界判定）**：
  <details><summary>展开补充点拨与数值验算</summary>

  压缩比 $\mathrm{CR}_{\mathrm{zlib}} = 360 / 120 = \mathbf{3.0} > 2.4$，而 $p_{\mathrm{no\_speech}} = 0.15 \le 0.6$ 且 $\mathrm{avg\_lp} = -0.65 \ge -1.0$。代入式 `(7-2)`：不满足首支静音条件，命中第二支 **`fallback-temp`**，启动温度退火重跑。命中 `skip-silence` 时本窗确认为无人静音，直接跳过可防浪费算力并避免高温抽样在静音里编造乱词；而短语复读常在低噪声或音乐背景中发生，首步 `<|nospeech|>` 概率仍很低且自回归模型对自身复读极其自信（$\mathrm{avg\_lp}$ 较高），故必须由 $\mathrm{CR}_{\mathrm{zlib}} > 2.4$ 独立拦截。

  </details>

- **[`q-e07-04`](../chapters/11_flagship-asr-architectures.md#sec-11-1)（TurboCTC 的 $U \le T$ 物理边界核算）**：
  <details><summary>展开补充点拨与数值验算</summary>

  `10 s` 语音在 `12.5 Hz` 下仅有 $T = \mathbf{125}$ 个编码帧，而 `4.5` 词/秒共说出 `45` 词。若用字符级词表，需 $45 \times 5.5 = \mathbf{247.5}$ 帧（约 `248 > 125`），严重突破 CTC 的 $U \le T$ 上限致物理无法对齐；切换 `16,384` 大 BPE 词表后，仅需 $45 \times 1.15 = \mathbf{51.75}$ 帧（约 `52 <= 125`），预留逾一倍帧裕量以容纳重复分隔空白与快语速脉冲。

  </details>

- **[`q-e07-05`](../chapters/11_flagship-asr-architectures.md#sec-11-1)（跨评测口径排错与许可协议合规纠错）**：
  <details><summary>展开补充点拨</summary>

  1. **评测口径混排错误**：`5.59%` 是 `Qwen3-ASR-1.7B` 在 Mid-2026 7-Set 的口径，而 `6.95%` 是 `Parakeet-TDT-0.6B-v3` 在 H200 9-Set 的口径，跨集相减毫无意义。**严谨改写**：在统一 H200 9-Set 口径下，`Qwen3-ASR-1.7B`（`6.15%` WER）领先 `Parakeet-TDT-0.6B-v3`（`6.95%` WER）`0.80` 个百分点（统一 7 公开集口径为 `5.75%` 对 `6.38%`，差 `0.63` 个百分点）。
  2. **许可协议事实错误**：`SenseVoice` 为代码 MIT + 权重 FunASR 协议，`Nemotron-3.5-Transcribe-30B-A4B` 为 `OpenMDW-1.1` 协议，二者均非纯 `Apache-2.0`。**严谨改写**：商业私有化上线前须按各自权重协议（FunASR 协议与 `OpenMDW-1.1`）完成法务审核，不可按无限制 Apache-2.0 径直发布。

  </details>

- **[`q-e07-06`](../chapters/11_flagship-asr-architectures.md#sec-11-1)（双场景私有化 ASR 架构选型设计）**：
  <details><summary>展开补充点拨</summary>

  - **场景 A（每日 `20,000` h 英语客服离线质检）**：主选 **`Parakeet-TDT-0.6B-v3`**（H200 吞吐 `14,320×`、原生带标点与词时间戳、`CC-BY-4.0` 友好）或 **`Granite-5.0-TurboCTC`**（`21,435×` 单遍零幻觉，补轻量标点模块）；必配前端为 `8 kHz -> 16 kHz` 多相抗混叠重采样 + 批处理 `FSMN-VAD / FireRedVAD` 切段；可证伪失效边界：若在真实 `8 kHz` 电话窄带录音上未做窄带适配直接评测，清擦音漏听致 WER 较宽带恶化超 `3 pp`，即须补电话域微调。
  - **场景 B（中英粤川直播实时字幕 + `80` 动态热词）**：主选 **`Qwen3-ASR-1.7B`**（流式分块或上下文 Prompt 注入 `80` 热词，原生覆盖普通话与 22 方言，首字 `< 600 ms`）或 **`FireRedASR2S` 流式路 + `G14` TCPGen 热词偏置**；必配前端为 `FireRedVAD`（mVAD 滤除直播间背景配乐歌声）+ LCP 稳定器 + 语义感知 ITN；可证伪失效边界：在含 `80` 商品热词与近音日常词的盲测集上，若非热词普通词误改写率超过 `1%`，说明热词偏置过重须收紧 `<OOB>` 逃生门或降低偏置权重。

  </details>
